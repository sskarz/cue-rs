//! Cross-platform Agent Client Protocol (ACP) discovery and JSON-RPC 2.0 stdio client.
//!
//! Enables Aere Cue to run using a user's existing subscription CLI agents — **Claude Code**,
//! **Codex**, **Antigravity (AGY)**, and **OpenCode** — with no API key required.
//!
//! Supported transports (mirroring Aere Browser's `AgentDetector` / `AgentPaneLauncher` /
//! `ACPClient` / `CodexAppServerClient`):
//! - **ACP over stdio (`AcpStdio`)**: newline-delimited JSON-RPC 2.0 (`initialize` → `session/new`
//!   → `session/prompt`, streaming `session/update` chunks, auto-denying `session/request_permission`
//!   since Cue executes its own desktop actions through `SafetyGate`, plus `session/cancel`).
//!   Used by `opencode acp`, `agy acp`, `claude-agent-acp` / `claude-code-acp`, and `codex-acp`.
//! - **Codex app-server (`CodexAppServer`)**: `codex app-server` JSON-RPC over stdio without the
//!   `"jsonrpc"` member (`initialize` → `initialized` → `account/read` → `thread/start` →
//!   `turn/start`, streaming `item/agentMessage/delta` until `turn/completed`, auto-declining
//!   approval requests).
//! - **Claude Code CLI print fallback (`ClaudeCliPrint`)**: when `claude` is installed without
//!   `claude-agent-acp`, runs `claude -p --output-format json --no-session-persistence --tools ""`
//!   so Claude Code subscription users still work out of the box.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::Mutex as AsyncMutex;
use tokio::time::timeout;
use tracing::{debug, warn};

use crate::config::resolve_codex_fast_mode_active;
#[cfg(unix)]
use crate::config::resolve_env_var;
use crate::diagnostics;
use crate::llm::{ImageAttachment, LlmMessage, LlmRole};

/// ACP protocol version negotiated during `initialize`.
pub const ACP_PROTOCOL_VERSION: u32 = 1;
/// Default timeout for `initialize` handshakes.
pub const DEFAULT_INIT_TIMEOUT: Duration = Duration::from_secs(20);
/// Default timeout for `session/new` / `thread/start` control requests.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Default timeout for a single `session/prompt` / `turn/start` planning turn.
pub const DEFAULT_PROMPT_TIMEOUT: Duration = Duration::from_secs(90);
/// Maximum number of stderr bytes retained for diagnostics.
const MAX_STDERR_TAIL_BYTES: usize = 16 * 1024;
/// Maximum single JSON-RPC line size accepted from an agent (8 MiB).
const MAX_RPC_LINE_BYTES: usize = 8 * 1024 * 1024;
/// Maximum stdout size read from `opencode models` discovery (1 MiB).
const MAX_DISCOVERY_STDOUT_BYTES: usize = 1024 * 1024;
/// Maximum allowed length of a model identifier.
const MAX_MODEL_ID_BYTES: usize = 256;

/// Validates an ACP/CLI model identifier before passing it to a subprocess or protocol request.
///
/// Rejects empty strings, leading `-` (which would inject CLI flags such as
/// `--dangerously-skip-permissions`), whitespace, control characters, and any characters outside
/// ASCII alphanumerics plus `.`, `_`, `-`, `/`, `:`, `@`, and `+`.
pub fn is_valid_model_id(model: &str) -> bool {
    if model.is_empty() || model.len() > MAX_MODEL_ID_BYTES || model.starts_with('-') {
        return false;
    }
    model.bytes().all(|b| {
        b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'/' | b':' | b'@' | b'+')
    })
}

/// Validates that a launch spec does not carry a flag-injecting or malformed `--model` value.
fn validate_launch_spec(spec: &AcpLaunchSpec) -> Result<(), AcpError> {
    if let Some(model) = spec.model.as_deref()
        && !is_valid_model_id(model)
    {
        return Err(AcpError::LaunchFailed {
            agent: spec.agent.display_name(),
            detail: "invalid model identifier rejected".to_string(),
        });
    }
    let mut iter = spec.arguments.iter();
    while let Some(arg) = iter.next() {
        if arg == "--model" {
            let Some(value) = iter.next() else {
                return Err(AcpError::LaunchFailed {
                    agent: spec.agent.display_name(),
                    detail: "missing value for --model flag".to_string(),
                });
            };
            if !is_valid_model_id(value) {
                return Err(AcpError::LaunchFailed {
                    agent: spec.agent.display_name(),
                    detail: "invalid model identifier rejected".to_string(),
                });
            }
        } else if let Some(value) = arg.strip_prefix("--model=")
            && !is_valid_model_id(value)
        {
            return Err(AcpError::LaunchFailed {
                agent: spec.agent.display_name(),
                detail: "invalid model identifier rejected".to_string(),
            });
        }
    }
    Ok(())
}

/// Subscription coding-agent CLIs supported via ACP / JSON-RPC stdio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcpAgentKind {
    ClaudeCode,
    Codex,
    Antigravity,
    OpenCode,
}

impl AcpAgentKind {
    /// All supported ACP subscription agents in display order.
    pub const ALL: [Self; 4] = [
        Self::ClaudeCode,
        Self::Codex,
        Self::Antigravity,
        Self::OpenCode,
    ];

    /// Stable machine identifier (used in logs, env overrides, and `LlmProvider::label`).
    pub const fn id(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claude_code",
            Self::Codex => "codex",
            Self::Antigravity => "antigravity",
            Self::OpenCode => "opencode",
        }
    }

    /// Human-readable display name for UI labels and status messages.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Claude Code",
            Self::Codex => "Codex",
            Self::Antigravity => "Antigravity",
            Self::OpenCode => "OpenCode",
        }
    }

    /// Short chip label for compact provider strips.
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Claude Code",
            Self::Codex => "Codex",
            Self::Antigravity => "Antigravity",
            Self::OpenCode => "OpenCode",
        }
    }

    /// Default synthetic model identifier stored in `selected_model` for this ACP agent.
    pub const fn default_model_id(self) -> &'static str {
        match self {
            Self::ClaudeCode => "acp/claude-code",
            Self::Codex => "acp/codex",
            Self::Antigravity => "acp/antigravity",
            Self::OpenCode => "acp/opencode",
        }
    }

    /// Returns `true` when `model` is empty or matches any synthetic `acp/*` default ID.
    pub fn is_default_model_id(self, model: &str) -> bool {
        let trimmed = model.trim();
        trimmed.is_empty()
            || trimmed == self.default_model_id()
            || trimmed
                .get(..4)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("acp/"))
    }

    /// Extracts a validated explicit model override for this agent, returning `None` for the
    /// agent default, any stale synthetic `acp/*` placeholder ID, or any invalid / flag-injecting
    /// model string.
    pub fn resolve_model_override(self, model: &str) -> Option<&str> {
        let trimmed = model.trim();
        if self.is_default_model_id(trimmed) || !is_valid_model_id(trimmed) {
            None
        } else {
            Some(trimmed)
        }
    }

    /// Up-to-date fallback `(model_id, display_name)` list shown before live discovery completes.
    pub const fn fallback_models(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::ClaudeCode => &[
                ("claude-opus-5-6", "Claude Opus 5.6"),
                ("claude-sonnet-5-6", "Claude Sonnet 5.6"),
                ("claude-haiku-5-5", "Claude Haiku 5.5"),
            ],
            Self::Codex => &[
                ("gpt-6.3-astra", "GPT-6.3-Astra"),
                ("gpt-6.2-sol", "GPT-6.2-Sol"),
                ("gpt-6.2-astra", "GPT-6.2-Astra"),
            ],
            Self::Antigravity => &[
                ("gemini-4-neon-high", "Gemini Neon (High)"),
                ("gemini-4-neon-medium", "Gemini Neon (Medium)"),
                ("gemini-4-carbon-medium", "Gemini Carbon (Medium)"),
                ("claude-opus-5-5-high", "Claude Opus 5.5 (High)"),
            ],
            Self::OpenCode => &[
                ("opencode-go/claude-haiku-5-5", "Claude Haiku 5.5"),
                ("opencode-go/deepseek-v4.1-flash", "DeepSeek V4.1 Flash"),
                ("opencode-go/gpt-6-luna", "GPT-6 Luna"),
            ],
        }
    }

    /// User-facing subscription summary (shown instead of an API key prompt).
    pub const fn subscription_note(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Uses your Claude Code subscription",
            Self::Codex => "Uses your Codex subscription",
            Self::Antigravity => "Uses your Antigravity subscription",
            Self::OpenCode => "Uses your OpenCode subscription",
        }
    }

    /// Actionable installation / sign-in guidance when the binary isn't found.
    pub const fn install_hint(self) -> &'static str {
        match self {
            Self::ClaudeCode => {
                "Install Claude Code (`claude` or `claude-agent-acp`) and sign in with your Claude account."
            }
            Self::Codex => {
                "Install Codex CLI (`codex` or `codex-acp`) and run `codex login` in a terminal."
            }
            Self::Antigravity => {
                "Install Antigravity CLI (`agy`) and run `agy login` in a terminal."
            }
            Self::OpenCode => {
                "Install OpenCode (`opencode`) from opencode.ai and run `opencode auth login`."
            }
        }
    }

    /// Parses loose user/env strings such as `"claude-code"`, `"claude"`, `"codex"`,
    /// `"antigravity"`, `"agy"`, or `"opencode"`.
    pub fn from_str_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "claude_code" | "claude-code" | "claudecode" | "claude" | "claude-agent-acp" => {
                Some(Self::ClaudeCode)
            }
            "codex" | "codex-acp" | "codex_acp" => Some(Self::Codex),
            "antigravity" | "agy" => Some(Self::Antigravity),
            "opencode" | "open_code" | "open-code" => Some(Self::OpenCode),
            _ => None,
        }
    }
}

/// Wire protocol spoken by a discovered agent executable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcpTransportKind {
    /// Standard Agent Client Protocol (JSON-RPC 2.0 over newline-delimited stdio).
    AcpStdio,
    /// OpenAI Codex `codex app-server` JSON-RPC over newline-delimited stdio (no `jsonrpc` key).
    CodexAppServer,
    /// Persistent streaming JSON transport for `claude` CLI
    /// (`claude -p --input-format stream-json --output-format stream-json --verbose --no-session-persistence --tools ""`).
    ClaudeStreamJson,
    /// Fallback for `claude` CLI without `claude-agent-acp` or `stream-json` support
    /// (`claude -p --output-format json`).
    ClaudeCliPrint,
}

/// Metadata for a single model exposed by an ACP subscription agent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcpModelInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

/// Live-discovered model catalog for an ACP subscription agent.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcpModelCatalog {
    pub models: Vec<AcpModelInfo>,
    pub current_model_id: Option<String>,
}

/// Concrete executable + arguments + protocol used to launch an ACP agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcpLaunchSpec {
    pub agent: AcpAgentKind,
    pub transport: AcpTransportKind,
    pub executable: PathBuf,
    pub arguments: Vec<String>,
    pub model: Option<String>,
}

impl AcpLaunchSpec {
    /// Sets or clears an explicit model override on this launch spec.
    ///
    /// For `ClaudeStreamJson` and `ClaudeCliPrint`, also updates the `--model <id>`
    /// CLI flag idempotently so spawned processes use the chosen model.
    pub fn with_model(mut self, model: Option<&str>) -> Self {
        let resolved = model
            .and_then(|raw| self.agent.resolve_model_override(raw))
            .map(ToString::to_string);
        self.model = resolved.clone();

        if matches!(
            self.transport,
            AcpTransportKind::ClaudeStreamJson | AcpTransportKind::ClaudeCliPrint
        ) {
            let mut cleaned = Vec::with_capacity(self.arguments.len() + 2);
            let mut iter = self.arguments.into_iter().peekable();
            while let Some(arg) = iter.next() {
                if arg == "--model" {
                    let _ = iter.next();
                    continue;
                }
                cleaned.push(arg);
            }
            if let Some(model_id) = resolved {
                cleaned.push("--model".to_string());
                cleaned.push(model_id);
            }
            self.arguments = cleaned;
        }
        self
    }
    /// Enables or disables Codex Fast mode (`--enable fast_mode -c service_tier="fast"`)
    /// for this launch spec without modifying global Codex configuration.
    pub fn with_codex_fast_mode(mut self, enabled: bool) -> Self {
        if self.agent != AcpAgentKind::Codex || self.transport != AcpTransportKind::CodexAppServer {
            return self;
        }
        // Strip any prior fast-mode flags so toggling is idempotent.
        let mut cleaned = Vec::with_capacity(self.arguments.len());
        let mut iter = self.arguments.into_iter().peekable();
        while let Some(arg) = iter.next() {
            if arg == "--enable" && iter.peek().map(String::as_str) == Some("fast_mode") {
                let _ = iter.next();
                continue;
            }
            if arg == "-c"
                && iter
                    .peek()
                    .is_some_and(|v| v == "service_tier=\"fast\"" || v == "service_tier=fast")
            {
                let _ = iter.next();
                continue;
            }
            cleaned.push(arg);
        }
        if enabled {
            cleaned.push("--enable".to_string());
            cleaned.push("fast_mode".to_string());
            cleaned.push("-c".to_string());
            cleaned.push("service_tier=\"fast\"".to_string());
        }
        self.arguments = cleaned;
        self
    }

    /// Returns `true` when Codex Fast mode flags are active on this launch spec.
    pub fn is_codex_fast_mode(&self) -> bool {
        self.agent == AcpAgentKind::Codex
            && self.transport == AcpTransportKind::CodexAppServer
            && self
                .arguments
                .windows(2)
                .any(|w| w[0] == "--enable" && w[1] == "fast_mode")
    }
}

/// Discovery result for a single [`AcpAgentKind`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcpDetectionStatus {
    pub agent: AcpAgentKind,
    pub installed: bool,
    pub executable_path: Option<PathBuf>,
    pub transport: Option<AcpTransportKind>,
    pub install_hint: &'static str,
}

impl AcpDetectionStatus {
    /// Converts a detected status into a concrete [`AcpLaunchSpec`] when installed.
    pub fn launch_spec(&self) -> Option<AcpLaunchSpec> {
        let executable = self.executable_path.clone()?;
        let transport = self.transport?;
        let arguments = launch_arguments_for(self.agent, transport);
        Some(AcpLaunchSpec {
            agent: self.agent,
            transport,
            executable,
            arguments,
            model: None,
        })
    }
}

/// Capabilities reported by the agent during `initialize`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AcpCapabilities {
    pub agent_name: String,
    pub agent_version: Option<String>,
    pub accepts_images: bool,
    pub accepts_embedded_context: bool,
}

/// Input for a single ACP prompt turn.
#[derive(Debug, Clone, Default)]
pub struct AcpPromptInput {
    pub text: String,
    pub images: Vec<ImageAttachment>,
}

/// Output from a completed ACP prompt turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcpPromptOutput {
    pub text: String,
    pub stop_reason: Option<String>,
}

/// Errors returned by ACP discovery and session operations.
#[derive(Debug, Error)]
pub enum AcpError {
    #[error("{agent} CLI is not installed. {hint}")]
    NotInstalled {
        agent: &'static str,
        hint: &'static str,
    },
    #[error("{agent} is not signed in: {detail}")]
    NotSignedIn { agent: &'static str, detail: String },
    #[error("failed to launch {agent}: {detail}")]
    LaunchFailed { agent: &'static str, detail: String },
    #[error("{agent} timed out during {stage} after {timeout_ms}ms")]
    Timeout {
        agent: &'static str,
        stage: &'static str,
        timeout_ms: u128,
    },
    #[error("{agent} request was cancelled")]
    Cancelled { agent: &'static str },
    #[error("{agent} process exited unexpectedly{detail}")]
    Closed { agent: &'static str, detail: String },
    #[error("{agent} protocol error: {detail}")]
    ProtocolError { agent: &'static str, detail: String },
    #[error("{agent} JSON-RPC error ({code}): {message}")]
    RpcError {
        agent: &'static str,
        code: i64,
        message: String,
    },
    #[error("ACP I/O error: {0}")]
    Io(#[from] std::io::Error),
}

// ---------------------------------------------------------------------------
// Cross-platform binary discovery
// ---------------------------------------------------------------------------

struct CandidateBinary {
    name: &'static str,
    transport: AcpTransportKind,
}

fn candidates_for(agent: AcpAgentKind) -> &'static [CandidateBinary] {
    match agent {
        AcpAgentKind::ClaudeCode => &[
            CandidateBinary {
                name: "claude-agent-acp",
                transport: AcpTransportKind::AcpStdio,
            },
            CandidateBinary {
                name: "claude-code-acp",
                transport: AcpTransportKind::AcpStdio,
            },
            CandidateBinary {
                name: "claude",
                transport: AcpTransportKind::ClaudeStreamJson,
            },
        ],
        AcpAgentKind::Codex => &[
            CandidateBinary {
                name: "codex-acp",
                transport: AcpTransportKind::AcpStdio,
            },
            CandidateBinary {
                name: "codex",
                transport: AcpTransportKind::CodexAppServer,
            },
        ],
        AcpAgentKind::Antigravity => &[
            CandidateBinary {
                name: "agy",
                transport: AcpTransportKind::AcpStdio,
            },
            CandidateBinary {
                name: "antigravity",
                transport: AcpTransportKind::AcpStdio,
            },
        ],
        AcpAgentKind::OpenCode => &[CandidateBinary {
            name: "opencode",
            transport: AcpTransportKind::AcpStdio,
        }],
    }
}

fn launch_arguments_for(agent: AcpAgentKind, transport: AcpTransportKind) -> Vec<String> {
    match (agent, transport) {
        (AcpAgentKind::OpenCode, AcpTransportKind::AcpStdio) => vec!["acp".to_string()],
        (AcpAgentKind::Antigravity, AcpTransportKind::AcpStdio) => vec!["acp".to_string()],
        (AcpAgentKind::ClaudeCode, AcpTransportKind::AcpStdio) => Vec::new(),
        (AcpAgentKind::Codex, AcpTransportKind::AcpStdio) => Vec::new(),
        (AcpAgentKind::Codex, AcpTransportKind::CodexAppServer) => vec!["app-server".to_string()],
        (AcpAgentKind::ClaudeCode, AcpTransportKind::ClaudeStreamJson) => vec![
            "-p".to_string(),
            "--input-format".to_string(),
            "stream-json".to_string(),
            "--output-format".to_string(),
            "stream-json".to_string(),
            "--verbose".to_string(),
            "--no-session-persistence".to_string(),
            "--tools".to_string(),
            String::new(),
            "--strict-mcp-config".to_string(),
            "--disable-slash-commands".to_string(),
        ],
        (AcpAgentKind::ClaudeCode, AcpTransportKind::ClaudeCliPrint) => vec![
            "-p".to_string(),
            "--output-format".to_string(),
            "json".to_string(),
            "--no-session-persistence".to_string(),
            "--tools".to_string(),
            String::new(),
            "--strict-mcp-config".to_string(),
            "--disable-slash-commands".to_string(),
        ],
        _ => Vec::new(),
    }
}

/// Collects cross-platform binary search directories (process `PATH`, Unix shell startup
/// `PATH` fallback including `~/.zshenv`, and common macOS/Linux/Windows install locations).
pub fn common_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = HashSet::new();

    let mut push_dir = |dir: PathBuf| {
        if !dir.as_os_str().is_empty() && seen.insert(dir.clone()) {
            dirs.push(dir);
        }
    };

    if let Some(path_os) = std::env::var_os("PATH") {
        for entry in std::env::split_paths(&path_os) {
            push_dir(entry);
        }
    }

    // GUI bundles on macOS/Linux (Finder/LaunchServices) have a minimal launchd PATH;
    // also merge PATH from `~/.zshenv` / shell profiles via `config::resolve_env_var`.
    #[cfg(unix)]
    if let Some(shell_path) = resolve_env_var("PATH") {
        for entry in std::env::split_paths(&shell_path) {
            push_dir(entry);
        }
    }

    #[cfg(unix)]
    {
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            let home = PathBuf::from(home);
            for rel in [
                ".local/bin",
                ".opencode/bin",
                ".npm-global/bin",
                ".cargo/bin",
                ".bun/bin",
                ".volta/bin",
                ".asdf/shims",
                ".mise/shims",
                ".nvm/current/bin",
                "bin",
            ] {
                push_dir(home.join(rel));
            }
        }
        for sys in [
            "/opt/homebrew/bin",
            "/opt/homebrew/sbin",
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
        ] {
            push_dir(PathBuf::from(sys));
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Some(appdata) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
            push_dir(PathBuf::from(appdata).join("npm"));
        }
        if let Some(local_appdata) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
            let local = PathBuf::from(local_appdata);
            push_dir(local.join("Microsoft").join("WinGet").join("Links"));
            push_dir(local.join("Programs").join("opencode"));
            push_dir(local.join("Programs").join("claude"));
            push_dir(local.join("Programs").join("codex"));
            push_dir(local.join("Programs").join("Antigravity"));
        }
        if let Some(profile) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
            let home = PathBuf::from(profile);
            push_dir(home.join(".local").join("bin"));
            push_dir(home.join(".opencode").join("bin"));
            push_dir(home.join(".cargo").join("bin"));
            push_dir(home.join(".bun").join("bin"));
            push_dir(home.join(".volta").join("bin"));
            push_dir(home.join("scoop").join("shims"));
        }
    }

    dirs
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        if !meta.is_file() {
            return false;
        }
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

fn resolve_binary_in_dirs(name: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    let extensions: Vec<String> = {
        let mut exts = vec![
            "".to_string(),
            ".exe".to_string(),
            ".cmd".to_string(),
            ".bat".to_string(),
        ];
        if let Ok(pathext) = std::env::var("PATHEXT") {
            for ext in pathext.split(';') {
                let lower = ext.trim().to_ascii_lowercase();
                if !lower.is_empty() && !exts.contains(&lower) {
                    exts.push(lower);
                }
            }
        }
        exts
    };

    for dir in dirs {
        #[cfg(target_os = "windows")]
        {
            for ext in &extensions {
                let candidate = dir.join(format!("{name}{ext}"));
                if is_executable_file(&candidate) {
                    return Some(candidate);
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            let candidate = dir.join(name);
            if is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Discovers `agent` by searching only the provided `dirs` (deterministic for tests).
pub fn discover_agent_in_dirs(agent: AcpAgentKind, dirs: &[PathBuf]) -> AcpDetectionStatus {
    for candidate in candidates_for(agent) {
        if let Some(path) = resolve_binary_in_dirs(candidate.name, dirs) {
            return AcpDetectionStatus {
                agent,
                installed: true,
                executable_path: Some(path),
                transport: Some(candidate.transport),
                install_hint: agent.install_hint(),
            };
        }
    }
    AcpDetectionStatus {
        agent,
        installed: false,
        executable_path: None,
        transport: None,
        install_hint: agent.install_hint(),
    }
}

/// Discovers a single ACP agent across the platform's PATH and standard install directories.
pub fn discover_agent(agent: AcpAgentKind) -> AcpDetectionStatus {
    let dirs = common_search_dirs();
    discover_agent_in_dirs(agent, &dirs)
}

/// Discovers all four supported ACP agents in display order.
pub fn discover_all_agents() -> Vec<AcpDetectionStatus> {
    let dirs = common_search_dirs();
    AcpAgentKind::ALL
        .into_iter()
        .map(|agent| discover_agent_in_dirs(agent, &dirs))
        .collect()
}

/// Resolves a concrete [`AcpLaunchSpec`] for `agent` if installed, applying
/// Codex Fast mode when active via config or `CUE_CODEX_FAST_MODE`.
pub fn resolve_launch_spec(agent: AcpAgentKind) -> Option<AcpLaunchSpec> {
    let codex_fast = agent == AcpAgentKind::Codex && resolve_codex_fast_mode_active();
    resolve_launch_spec_with_fast_mode(agent, codex_fast)
}

/// Resolves a concrete [`AcpLaunchSpec`] for `agent` with explicit Codex Fast mode control.
pub fn resolve_launch_spec_with_fast_mode(
    agent: AcpAgentKind,
    codex_fast_mode: bool,
) -> Option<AcpLaunchSpec> {
    let spec = discover_agent(agent).launch_spec()?;
    Some(if codex_fast_mode {
        spec.with_codex_fast_mode(true)
    } else {
        spec
    })
}

// ---------------------------------------------------------------------------
// Stderr diagnostics & sign-in detection
// ---------------------------------------------------------------------------

fn looks_signed_out(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("not signed in")
        || lower.contains("not logged in")
        || lower.contains("authentication required")
        || lower.contains("auth_required")
        || lower.contains("unauthorized")
        || lower.contains("please login")
        || lower.contains("run `codex login`")
        || lower.contains("run codex login")
        || lower.contains("run `agy login`")
        || lower.contains("opencode auth login")
        || lower.contains("invalid api key")
}

/// Redacts common bearer tokens, API keys, and key=value secrets from diagnostic text.
fn redact_sensitive_tokens(text: &str) -> String {
    static SECRET_RE: OnceLock<regex::Regex> = OnceLock::new();
    let re = SECRET_RE.get_or_init(|| {
        regex::Regex::new(
            r"(?i)(?:bearer\s+[A-Za-z0-9._~+/=-]{8,}|(?:sk-ant-|sk-proj-|sk-|ghp_|gho_|github_pat_|AIza)[A-Za-z0-9_\-]{10,}|(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|authorization)\s*[:=]\s*[^\s,;]+)",
        )
        .expect("valid secret redaction regex")
    });
    re.replace_all(text, "[REDACTED]").into_owned()
}

fn last_non_empty_line(text: &str) -> String {
    let raw = text
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    redact_sensitive_tokens(raw).chars().take(240).collect()
}

fn append_stderr_tail(buf: &StdMutex<String>, chunk: &str) {
    if let Ok(mut guard) = buf.lock() {
        guard.push_str(chunk);
        if guard.len() > MAX_STDERR_TAIL_BYTES {
            let cut = guard.len() - MAX_STDERR_TAIL_BYTES;
            // Align to char boundary.
            let mut boundary = cut;
            while boundary < guard.len() && !guard.is_char_boundary(boundary) {
                boundary += 1;
            }
            guard.drain(..boundary);
        }
    }
}

fn read_stderr_tail(buf: &StdMutex<String>) -> String {
    buf.lock().map(|g| g.clone()).unwrap_or_default()
}

fn merged_path_env() -> Option<String> {
    let dirs = common_search_dirs();
    std::env::join_paths(dirs)
        .ok()
        .map(|os| os.to_string_lossy().into_owned())
}

// ---------------------------------------------------------------------------
// ACP / Codex stdio persistent session
// ---------------------------------------------------------------------------

struct LiveProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<tokio::process::ChildStdout>,
    stderr_tail: Arc<StdMutex<String>>,
    next_id: u64,
}

enum AsyncLineRead {
    Eof,
    Line(Vec<u8>),
    TooLong,
}

/// Reads a single `\n`-terminated line from `reader` without ever buffering more than
/// `max_bytes` bytes in memory. Overlong lines are drained through their newline and
/// reported as [`AsyncLineRead::TooLong`].
async fn read_bounded_line_async<R: AsyncRead + Unpin>(
    reader: &mut BufReader<R>,
    max_bytes: usize,
) -> std::io::Result<AsyncLineRead> {
    let mut buf = Vec::new();
    let mut too_long = false;

    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if too_long {
                return Ok(AsyncLineRead::TooLong);
            }
            if buf.is_empty() {
                return Ok(AsyncLineRead::Eof);
            }
            return Ok(AsyncLineRead::Line(buf));
        }

        let (chunk_len, found_newline) = match available.iter().position(|&b| b == b'\n') {
            Some(pos) => (pos + 1, true),
            None => (available.len(), false),
        };

        if !too_long {
            if buf.len().saturating_add(chunk_len) > max_bytes {
                too_long = true;
                buf.clear();
                buf.shrink_to_fit();
            } else {
                buf.extend_from_slice(&available[..chunk_len]);
            }
        }
        reader.consume(chunk_len);

        if found_newline {
            return Ok(if too_long {
                AsyncLineRead::TooLong
            } else {
                AsyncLineRead::Line(buf)
            });
        }
    }
}

/// Reads at most `max_bytes` from `reader`, draining any excess bytes so a noisy child
/// process never blocks on a full pipe or causes unbounded memory growth.
async fn read_bounded_bytes_async<R: AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = reader.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        if out.len() < max_bytes {
            let take = n.min(max_bytes - out.len());
            out.extend_from_slice(&chunk[..take]);
        }
    }
    Ok(out)
}

impl LiveProcess {
    fn spawn(spec: &AcpLaunchSpec, cwd: &Path) -> Result<Self, AcpError> {
        validate_launch_spec(spec)?;
        let mut cmd = Command::new(&spec.executable);
        cmd.args(&spec.arguments)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        if let Some(path) = merged_path_env() {
            cmd.env("PATH", path);
        }
        cmd.env("TERM", "dumb");

        let mut child = cmd.spawn().map_err(|err| AcpError::LaunchFailed {
            agent: spec.agent.display_name(),
            detail: err.to_string(),
        })?;

        let stdin = child.stdin.take().ok_or_else(|| AcpError::LaunchFailed {
            agent: spec.agent.display_name(),
            detail: "failed to capture stdin".to_string(),
        })?;
        let stdout = child.stdout.take().ok_or_else(|| AcpError::LaunchFailed {
            agent: spec.agent.display_name(),
            detail: "failed to capture stdout".to_string(),
        })?;
        let stderr = child.stderr.take();

        let stderr_tail = Arc::new(StdMutex::new(String::new()));
        if let Some(mut stderr) = stderr {
            let tail = Arc::clone(&stderr_tail);
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                while let Ok(n) = stderr.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let text = String::from_utf8_lossy(&buf[..n]);
                    append_stderr_tail(&tail, &text);
                }
            });
        }

        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            stderr_tail,
            next_id: 1,
        })
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        id
    }

    async fn write_json(&mut self, value: &Value) -> Result<(), AcpError> {
        let mut line = serde_json::to_string(value).map_err(|err| AcpError::ProtocolError {
            agent: "ACP",
            detail: format!("failed to serialize JSON-RPC message: {err}"),
        })?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn read_json_line(&mut self, agent: &'static str) -> Result<Option<Value>, AcpError> {
        loop {
            let raw = match read_bounded_line_async(&mut self.stdout, MAX_RPC_LINE_BYTES).await? {
                AsyncLineRead::Eof => return Ok(None),
                AsyncLineRead::TooLong => {
                    warn!(
                        agent,
                        limit = MAX_RPC_LINE_BYTES,
                        "Dropping oversized JSON-RPC line"
                    );
                    continue;
                }
                AsyncLineRead::Line(bytes) => bytes,
            };
            let text = String::from_utf8_lossy(&raw);
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(val) if val.is_object() => return Ok(Some(val)),
                Ok(_) => {
                    debug!(agent, "Ignoring non-object JSON line from agent");
                    continue;
                }
                Err(_) => {
                    debug!(agent, line = %trimmed.chars().take(120).collect::<String>(), "Ignoring non-JSON stdout line from agent");
                    continue;
                }
            }
        }
    }

    fn closed_error(&self, agent: &'static str) -> AcpError {
        let tail = read_stderr_tail(&self.stderr_tail);
        let summary = last_non_empty_line(&tail);
        if looks_signed_out(&tail) {
            return AcpError::NotSignedIn {
                agent,
                detail: if summary.is_empty() {
                    "Sign in via the agent CLI in a terminal.".to_string()
                } else {
                    summary
                },
            };
        }
        AcpError::Closed {
            agent,
            detail: if summary.is_empty() {
                String::new()
            } else {
                format!(": {summary}")
            },
        }
    }

    fn kill_now(&mut self) {
        let _ = self.child.start_kill();
    }
}

impl Drop for LiveProcess {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// A warm, reusable ACP / Codex / Claude-CLI session.
///
/// For `AcpStdio` and `CodexAppServer`, keeps a single child process alive across
/// multiple `prompt()` calls so multi-step computer-use turns pay zero cold-spawn
/// latency after turn 1. Cleanly terminates the child process on [`AcpSession::close`]
/// or `Drop`.
pub struct AcpSession {
    spec: AcpLaunchSpec,
    cwd: PathBuf,
    capabilities: AcpCapabilities,
    session_id: String,
    model_catalog: AcpModelCatalog,
    process: Option<LiveProcess>,
    request_timeout: Duration,
}

impl AcpSession {
    /// Connects to an ACP agent using default timeouts.
    pub async fn connect(spec: AcpLaunchSpec, cwd: Option<PathBuf>) -> Result<Self, AcpError> {
        Self::connect_with_timeouts(spec, cwd, DEFAULT_INIT_TIMEOUT, DEFAULT_REQUEST_TIMEOUT).await
    }

    /// Connects to an ACP agent with explicit `initialize` and control-request timeouts.
    pub async fn connect_with_timeouts(
        spec: AcpLaunchSpec,
        cwd: Option<PathBuf>,
        init_timeout: Duration,
        request_timeout: Duration,
    ) -> Result<Self, AcpError> {
        let cwd = cwd.unwrap_or_else(std::env::temp_dir);
        match spec.transport {
            AcpTransportKind::AcpStdio => {
                Self::connect_acp_stdio(spec, cwd, init_timeout, request_timeout).await
            }
            AcpTransportKind::CodexAppServer => {
                Self::connect_codex_app_server(spec, cwd, init_timeout, request_timeout).await
            }
            AcpTransportKind::ClaudeStreamJson => {
                Self::connect_claude_stream_json(spec, cwd, request_timeout).await
            }
            AcpTransportKind::ClaudeCliPrint => Ok(Self {
                capabilities: AcpCapabilities {
                    agent_name: spec.agent.display_name().to_string(),
                    agent_version: None,
                    accepts_images: false,
                    accepts_embedded_context: false,
                },
                session_id: "claude-cli-print".to_string(),
                model_catalog: AcpModelCatalog::default(),
                spec,
                cwd,
                process: None,
                request_timeout,
            }),
        }
    }

    /// Capabilities negotiated with the agent.
    pub fn capabilities(&self) -> &AcpCapabilities {
        &self.capabilities
    }

    /// Session / thread identifier returned by the agent.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Models reported by this session during handshake (if any).
    pub fn model_catalog(&self) -> &AcpModelCatalog {
        &self.model_catalog
    }

    /// Launch spec used by this session.
    pub fn spec(&self) -> &AcpLaunchSpec {
        &self.spec
    }

    /// Returns `true` if this session is backed by a live child process (or is stateless print mode).
    pub fn is_alive(&mut self) -> bool {
        match &mut self.process {
            Some(proc) => matches!(proc.child.try_wait(), Ok(None)),
            None => self.spec.transport == AcpTransportKind::ClaudeCliPrint,
        }
    }

    /// Sends a prompt and returns the accumulated assistant text once the turn completes.
    pub async fn prompt(
        &mut self,
        input: AcpPromptInput,
        turn_timeout: Duration,
    ) -> Result<AcpPromptOutput, AcpError> {
        self.prompt_streaming(input, turn_timeout, |_| {}).await
    }

    /// Sends a prompt, invoking `on_chunk` for each streamed text delta until turn completion.
    pub async fn prompt_streaming<F>(
        &mut self,
        input: AcpPromptInput,
        turn_timeout: Duration,
        on_chunk: F,
    ) -> Result<AcpPromptOutput, AcpError>
    where
        F: FnMut(&str),
    {
        match self.spec.transport {
            AcpTransportKind::AcpStdio => {
                self.prompt_acp_stdio(input, turn_timeout, on_chunk).await
            }
            AcpTransportKind::CodexAppServer => {
                self.prompt_codex_app_server(input, turn_timeout, on_chunk)
                    .await
            }
            AcpTransportKind::ClaudeStreamJson => {
                self.prompt_claude_stream_json(input, turn_timeout, on_chunk)
                    .await
            }
            AcpTransportKind::ClaudeCliPrint => {
                self.prompt_claude_cli_print(input, turn_timeout, on_chunk)
                    .await
            }
        }
    }

    /// Sends a protocol-level cancellation notification if a session is active.
    pub async fn cancel(&mut self) {
        let Some(proc) = self.process.as_mut() else {
            return;
        };
        if self.spec.transport == AcpTransportKind::AcpStdio && !self.session_id.is_empty() {
            let msg = json!({
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": { "sessionId": self.session_id }
            });
            let _ = proc.write_json(&msg).await;
        }
    }

    /// Closes the session and terminates the underlying child process cleanly.
    pub async fn close(&mut self) {
        self.cancel().await;
        if let Some(mut proc) = self.process.take() {
            proc.kill_now();
            let _ = timeout(Duration::from_secs(2), proc.child.wait()).await;
        }
    }

    // -----------------------------------------------------------------------
    // Standard ACP JSON-RPC 2.0 over stdio
    // -----------------------------------------------------------------------

    async fn connect_acp_stdio(
        spec: AcpLaunchSpec,
        cwd: PathBuf,
        init_timeout: Duration,
        request_timeout: Duration,
    ) -> Result<Self, AcpError> {
        let agent_name = spec.agent.display_name();
        let mut proc = LiveProcess::spawn(&spec, &cwd)?;

        // 1. initialize
        let init_id = proc.alloc_id();
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": init_id,
            "method": "initialize",
            "params": {
                "protocolVersion": ACP_PROTOCOL_VERSION,
                "clientCapabilities": {
                    "terminal": false
                },
                "clientInfo": {
                    "name": "aere-cue",
                    "title": "Aere Cue",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        });
        proc.write_json(&init_req).await?;

        let init_result = Self::wait_for_response(
            &mut proc,
            agent_name,
            init_id,
            true,
            init_timeout,
            "initialize",
            |_| {},
        )
        .await?;

        let agent_info = init_result.get("agentInfo").and_then(Value::as_object);
        let prompt_caps = init_result
            .get("agentCapabilities")
            .and_then(|c| c.get("promptCapabilities"))
            .and_then(Value::as_object);

        let capabilities = AcpCapabilities {
            agent_name: agent_info
                .and_then(|o| o.get("title").or_else(|| o.get("name")))
                .and_then(Value::as_str)
                .unwrap_or(agent_name)
                .to_string(),
            agent_version: agent_info
                .and_then(|o| o.get("version"))
                .and_then(Value::as_str)
                .map(ToString::to_string),
            accepts_images: prompt_caps
                .and_then(|o| o.get("image"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            accepts_embedded_context: prompt_caps
                .and_then(|o| o.get("embeddedContext"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
        };

        // 2. session/new
        let session_id_req = proc.alloc_id();
        let new_session = json!({
            "jsonrpc": "2.0",
            "id": session_id_req,
            "method": "session/new",
            "params": {
                "cwd": cwd.to_string_lossy(),
                "mcpServers": []
            }
        });
        proc.write_json(&new_session).await?;

        let session_result = Self::wait_for_response(
            &mut proc,
            agent_name,
            session_id_req,
            true,
            request_timeout,
            "session/new",
            |_| {},
        )
        .await?;

        let session_id = session_result
            .get("sessionId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| AcpError::ProtocolError {
                agent: agent_name,
                detail: "agent did not return a sessionId".to_string(),
            })?
            .to_string();

        let (model_catalog, has_models_block, has_config_model) =
            parse_acp_models_from_session_new(&session_result);
        if !model_catalog.models.is_empty() {
            cache_agent_models(spec.agent, model_catalog.clone());
        }

        // 3. Apply explicit model override when requested.
        if let Some(requested_model) = spec.model.as_deref()
            && model_catalog.current_model_id.as_deref() != Some(requested_model)
        {
            Self::apply_acp_stdio_model(
                &mut proc,
                agent_name,
                &session_id,
                requested_model,
                has_models_block,
                has_config_model,
                request_timeout,
            )
            .await?;
        }

        Ok(Self {
            spec,
            cwd,
            capabilities,
            session_id,
            model_catalog,
            process: Some(proc),
            request_timeout,
        })
    }

    async fn apply_acp_stdio_model(
        proc: &mut LiveProcess,
        agent_name: &'static str,
        session_id: &str,
        model_id: &str,
        has_models_block: bool,
        has_config_model: bool,
        request_timeout: Duration,
    ) -> Result<(), AcpError> {
        let prefer_config_option = !has_models_block && has_config_model;
        if prefer_config_option {
            let req_id = proc.alloc_id();
            proc.write_json(&json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/set_config_option",
                "params": {
                    "sessionId": session_id,
                    "configId": "model",
                    "value": model_id
                }
            }))
            .await?;
            match Self::wait_for_response(
                proc,
                agent_name,
                req_id,
                true,
                request_timeout,
                "session/set_config_option",
                |_| {},
            )
            .await
            {
                Ok(_) => return Ok(()),
                Err(AcpError::RpcError { code: -32601, .. }) => {}
                Err(err) => return Err(err),
            }
        }

        let req_id = proc.alloc_id();
        proc.write_json(&json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/set_model",
            "params": {
                "sessionId": session_id,
                "modelId": model_id
            }
        }))
        .await?;
        match Self::wait_for_response(
            proc,
            agent_name,
            req_id,
            true,
            request_timeout,
            "session/set_model",
            |_| {},
        )
        .await
        {
            Ok(_) => Ok(()),
            Err(AcpError::RpcError { code: -32601, .. }) if !prefer_config_option => {
                let fallback_id = proc.alloc_id();
                proc.write_json(&json!({
                    "jsonrpc": "2.0",
                    "id": fallback_id,
                    "method": "session/set_config_option",
                    "params": {
                        "sessionId": session_id,
                        "configId": "model",
                        "value": model_id
                    }
                }))
                .await?;
                Self::wait_for_response(
                    proc,
                    agent_name,
                    fallback_id,
                    true,
                    request_timeout,
                    "session/set_config_option",
                    |_| {},
                )
                .await?;
                Ok(())
            }
            Err(err) => Err(err),
        }
    }

    async fn prompt_acp_stdio<F>(
        &mut self,
        input: AcpPromptInput,
        turn_timeout: Duration,
        mut on_chunk: F,
    ) -> Result<AcpPromptOutput, AcpError>
    where
        F: FnMut(&str),
    {
        let agent_name = self.spec.agent.display_name();
        let mut blocks = vec![json!({
            "type": "text",
            "text": input.text
        })];
        if self.capabilities.accepts_images {
            for img in &input.images {
                blocks.push(json!({
                    "type": "image",
                    "data": img.base64_data,
                    "mimeType": img.media_type
                }));
            }
        } else if !input.images.is_empty() {
            diagnostics::log_warn(
                "acp",
                format!(
                    "images_dropped agent={agent_name} transport=acp_stdio count={} reason=agent_did_not_advertise_image_capability",
                    input.images.len()
                ),
            );
        }

        let proc = self.process.as_mut().ok_or_else(|| AcpError::Closed {
            agent: agent_name,
            detail: " (session closed)".to_string(),
        })?;
        let req_id = proc.alloc_id();
        let req = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/prompt",
            "params": {
                "sessionId": self.session_id,
                "prompt": blocks
            }
        });
        proc.write_json(&req).await?;

        let mut accumulated = String::new();
        let response = Self::wait_for_response(
            proc,
            agent_name,
            req_id,
            true,
            turn_timeout,
            "session/prompt",
            |msg| {
                if let Some(delta) = extract_acp_message_chunk(msg, &self.session_id) {
                    accumulated.push_str(&delta);
                    on_chunk(&delta);
                }
            },
        )
        .await;

        match response {
            Ok(result) => {
                let stop_reason = result
                    .get("stopReason")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                if stop_reason.as_deref() == Some("cancelled") {
                    return Err(AcpError::Cancelled { agent: agent_name });
                }
                Ok(AcpPromptOutput {
                    text: accumulated,
                    stop_reason,
                })
            }
            Err(err @ AcpError::Timeout { .. }) => {
                // Notify cancellation and tear down so a wedged turn never leaks a child process.
                self.close().await;
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    /// Reads JSON-RPC messages until the response matching `expected_id` arrives, handling
    /// streaming notifications via `on_notification` and auto-denying server requests
    /// (such as `session/request_permission`, `fs/*`, or Codex approval requests).
    async fn wait_for_response<F>(
        proc: &mut LiveProcess,
        agent_name: &'static str,
        expected_id: u64,
        sends_jsonrpc_version: bool,
        deadline_duration: Duration,
        stage: &'static str,
        mut on_notification: F,
    ) -> Result<Value, AcpError>
    where
        F: FnMut(&Value),
    {
        let fut = async {
            loop {
                let Some(msg) = proc.read_json_line(agent_name).await? else {
                    return Err(proc.closed_error(agent_name));
                };

                // Server-initiated request (has both `id` and `method`).
                if msg.get("method").is_some() && msg.get("id").is_some() {
                    Self::handle_server_request(proc, &msg, sends_jsonrpc_version).await?;
                    continue;
                }

                // Server notification (has `method`, no `id`).
                if msg.get("method").is_some() {
                    on_notification(&msg);
                    continue;
                }

                // Response to our request.
                if let Some(id) = msg.get("id").and_then(Value::as_u64)
                    && id == expected_id
                {
                    if let Some(err) = msg.get("error")
                        && !err.is_null()
                    {
                        let code = err.get("code").and_then(Value::as_i64).unwrap_or(-32000);
                        let message = redact_sensitive_tokens(
                            err.get("message")
                                .and_then(Value::as_str)
                                .unwrap_or("unknown JSON-RPC error"),
                        );
                        if code == -32000 || looks_signed_out(&message) {
                            return Err(AcpError::NotSignedIn {
                                agent: agent_name,
                                detail: message,
                            });
                        }
                        return Err(AcpError::RpcError {
                            agent: agent_name,
                            code,
                            message,
                        });
                    }
                    return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
                }
            }
        };

        timeout(deadline_duration, fut)
            .await
            .map_err(|_| AcpError::Timeout {
                agent: agent_name,
                stage,
                timeout_ms: deadline_duration.as_millis(),
            })?
    }

    async fn handle_server_request(
        proc: &mut LiveProcess,
        msg: &Value,
        sends_jsonrpc_version: bool,
    ) -> Result<(), AcpError> {
        let id = msg.get("id").cloned().unwrap_or(Value::Null);
        let method = msg.get("method").and_then(Value::as_str).unwrap_or("");

        let mut reply = match method {
            // ACP permission request: always auto-deny (cancelled) because Aere Cue executes
            // its own desktop actions through SafetyGate and never lets the planner run tools.
            "session/request_permission" => json!({
                "id": id,
                "result": {
                    "outcome": {
                        "outcome": "cancelled"
                    }
                }
            }),
            // Codex app-server approval requests: always decline.
            "item/commandExecution/requestApproval" | "item/fileChange/requestApproval" => json!({
                "id": id,
                "result": { "decision": "decline" }
            }),
            "mcpServer/elicitation/request" => json!({
                "id": id,
                "result": { "action": "decline" }
            }),
            "item/permissions/requestApproval" => json!({
                "id": id,
                "result": { "permissions": {}, "scope": "turn" }
            }),
            "item/tool/requestUserInput" => json!({
                "id": id,
                "result": { "answers": {} }
            }),
            "applyPatchApproval" | "execCommandApproval" => json!({
                "id": id,
                "result": { "decision": "denied" }
            }),
            _ => json!({
                "id": id,
                "error": {
                    "code": -32601,
                    "message": format!("Method not found: {method}")
                }
            }),
        };

        if sends_jsonrpc_version && let Some(obj) = reply.as_object_mut() {
            obj.insert("jsonrpc".to_string(), json!("2.0"));
        }
        proc.write_json(&reply).await
    }

    // -----------------------------------------------------------------------
    // Codex app-server (`codex app-server`, JSON-RPC without "jsonrpc" key)
    // -----------------------------------------------------------------------

    async fn connect_codex_app_server(
        spec: AcpLaunchSpec,
        cwd: PathBuf,
        init_timeout: Duration,
        request_timeout: Duration,
    ) -> Result<Self, AcpError> {
        let agent_name = spec.agent.display_name();
        let mut proc = LiveProcess::spawn(&spec, &cwd)?;

        // 1. initialize
        let init_id = proc.alloc_id();
        proc.write_json(&json!({
            "id": init_id,
            "method": "initialize",
            "params": {
                "clientInfo": {
                    "name": "aere-cue",
                    "title": "Aere Cue",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "capabilities": {
                    "experimentalApi": false
                }
            }
        }))
        .await?;

        let init_result = Self::wait_for_response(
            &mut proc,
            agent_name,
            init_id,
            false,
            init_timeout,
            "initialize",
            |_| {},
        )
        .await?;

        // 2. initialized notification
        proc.write_json(&json!({ "method": "initialized" })).await?;

        let version = init_result
            .get("userAgent")
            .and_then(Value::as_str)
            .and_then(|ua| ua.split_whitespace().next())
            .and_then(|first| first.split('/').nth(1))
            .map(ToString::to_string);

        // 3. account/read check (no account → NotSignedIn)
        let acct_id = proc.alloc_id();
        proc.write_json(&json!({
            "id": acct_id,
            "method": "account/read",
            "params": {}
        }))
        .await?;
        if let Ok(acct) = Self::wait_for_response(
            &mut proc,
            agent_name,
            acct_id,
            false,
            request_timeout,
            "account/read",
            |_| {},
        )
        .await
            && acct.get("account").is_none_or(Value::is_null)
        {
            return Err(AcpError::NotSignedIn {
                agent: agent_name,
                detail: "Codex isn't signed in. Run `codex login` in a terminal.".to_string(),
            });
        }

        // 4. thread/start (ephemeral, read-only sandbox, on-request approvals)
        let thread_req_id = proc.alloc_id();
        let mut thread_params = json!({
            "approvalPolicy": "on-request",
            "sandbox": "read-only",
            "ephemeral": true,
            "cwd": cwd.to_string_lossy()
        });
        if let Some(model) = spec.model.as_deref()
            && let Some(obj) = thread_params.as_object_mut()
        {
            obj.insert("model".to_string(), json!(model));
        }
        proc.write_json(&json!({
            "id": thread_req_id,
            "method": "thread/start",
            "params": thread_params
        }))
        .await?;

        let thread_result = Self::wait_for_response(
            &mut proc,
            agent_name,
            thread_req_id,
            false,
            request_timeout,
            "thread/start",
            |_| {},
        )
        .await?;

        let thread_id = thread_result
            .get("thread")
            .and_then(|t| t.get("id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| AcpError::ProtocolError {
                agent: agent_name,
                detail: "codex did not return a thread id".to_string(),
            })?
            .to_string();

        Ok(Self {
            spec,
            cwd,
            capabilities: AcpCapabilities {
                agent_name: "Codex".to_string(),
                agent_version: version,
                accepts_images: true,
                accepts_embedded_context: false,
            },
            session_id: thread_id,
            model_catalog: AcpModelCatalog::default(),
            process: Some(proc),
            request_timeout,
        })
    }

    async fn prompt_codex_app_server<F>(
        &mut self,
        input: AcpPromptInput,
        turn_timeout: Duration,
        mut on_chunk: F,
    ) -> Result<AcpPromptOutput, AcpError>
    where
        F: FnMut(&str),
    {
        let agent_name = self.spec.agent.display_name();
        let thread_id = self.session_id.clone();
        let req_timeout = self.request_timeout;

        let proc = self.process.as_mut().ok_or_else(|| AcpError::Closed {
            agent: agent_name,
            detail: " (session closed)".to_string(),
        })?;

        let mut input_items = vec![json!({
            "type": "text",
            "text": input.text,
            "text_elements": []
        })];
        for img in &input.images {
            input_items.push(json!({
                "type": "image",
                "url": format!("data:{};base64,{}", img.media_type, img.base64_data)
            }));
        }

        let req_id = proc.alloc_id();
        let mut turn_params = json!({
            "threadId": thread_id,
            "input": input_items
        });
        if let Some(obj) = turn_params.as_object_mut() {
            if let Some(model) = self.spec.model.as_deref() {
                obj.insert("model".to_string(), json!(model));
            }
            if let Some(effort) = resolve_codex_turn_effort() {
                obj.insert("effort".to_string(), json!(effort));
            }
        }
        proc.write_json(&json!({
            "id": req_id,
            "method": "turn/start",
            "params": turn_params
        }))
        .await?;

        let mut accumulated = String::new();
        let mut early_done: Option<(String, Option<String>)> = None;

        let start_res = Self::wait_for_response(
            proc,
            agent_name,
            req_id,
            false,
            req_timeout,
            "turn/start",
            |msg| {
                handle_codex_notification(msg, &mut accumulated, &mut early_done, &mut on_chunk);
            },
        )
        .await?;

        let turn_id = start_res
            .get("turn")
            .and_then(|t| t.get("id"))
            .and_then(Value::as_str)
            .map(ToString::to_string);

        if let Some((status, err_msg)) = early_done {
            return finish_codex_turn(agent_name, &status, err_msg, accumulated);
        }

        let wait_fut = async {
            loop {
                let Some(msg) = proc.read_json_line(agent_name).await? else {
                    return Err(proc.closed_error(agent_name));
                };
                if msg.get("method").is_some() && msg.get("id").is_some() {
                    Self::handle_server_request(proc, &msg, false).await?;
                    continue;
                }
                let mut done: Option<(String, Option<String>)> = None;
                handle_codex_notification(&msg, &mut accumulated, &mut done, &mut on_chunk);
                if let Some((status, err_msg)) = done {
                    return finish_codex_turn(agent_name, &status, err_msg, accumulated);
                }
            }
        };

        match timeout(turn_timeout, wait_fut).await {
            Ok(res) => res,
            Err(_) => {
                if let Some(tid) = turn_id {
                    let interrupt_id = proc.alloc_id();
                    let _ = proc
                        .write_json(&json!({
                            "id": interrupt_id,
                            "method": "turn/interrupt",
                            "params": { "threadId": thread_id, "turnId": tid }
                        }))
                        .await;
                }
                self.close().await;
                Err(AcpError::Timeout {
                    agent: agent_name,
                    stage: "turn/completed",
                    timeout_ms: turn_timeout.as_millis(),
                })
            }
        }
    }

    // -----------------------------------------------------------------------
    // Claude Code persistent stream-json transport (with print fallback)
    // -----------------------------------------------------------------------

    async fn connect_claude_stream_json(
        spec: AcpLaunchSpec,
        cwd: PathBuf,
        request_timeout: Duration,
    ) -> Result<Self, AcpError> {
        let proc = LiveProcess::spawn(&spec, &cwd)?;
        Ok(Self {
            capabilities: AcpCapabilities {
                agent_name: spec.agent.display_name().to_string(),
                agent_version: None,
                accepts_images: true,
                accepts_embedded_context: false,
            },
            session_id: "claude-stream-json".to_string(),
            model_catalog: AcpModelCatalog::default(),
            spec,
            cwd,
            process: Some(proc),
            request_timeout,
        })
    }

    async fn prompt_claude_stream_json<F>(
        &mut self,
        input: AcpPromptInput,
        turn_timeout: Duration,
        mut on_chunk: F,
    ) -> Result<AcpPromptOutput, AcpError>
    where
        F: FnMut(&str),
    {
        let agent_name = self.spec.agent.display_name();

        let content_value = if input.images.is_empty() {
            Value::String(input.text.clone())
        } else {
            let mut blocks = vec![json!({
                "type": "text",
                "text": input.text
            })];
            for img in &input.images {
                blocks.push(json!({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": img.media_type,
                        "data": img.base64_data
                    }
                }));
            }
            Value::Array(blocks)
        };

        let user_msg = json!({
            "type": "user",
            "message": {
                "role": "user",
                "content": content_value
            }
        });

        let proc = self.process.as_mut().ok_or_else(|| AcpError::Closed {
            agent: agent_name,
            detail: " (session closed)".to_string(),
        })?;

        if let Err(err) = proc.write_json(&user_msg).await {
            let stderr_tail = read_stderr_tail(&proc.stderr_tail);
            if claude_stream_json_unsupported(&stderr_tail) {
                warn!(
                    agent = agent_name,
                    "Claude CLI does not support stream-json; falling back to single-shot claude -p"
                );
                self.downgrade_to_claude_cli_print().await;
                return self
                    .prompt_claude_cli_print(input, turn_timeout, on_chunk)
                    .await;
            }
            return Err(err);
        }

        let mut streamed_text = String::new();
        let mut assistant_text = String::new();
        let mut new_session_id: Option<String> = None;

        let read_fut = async {
            loop {
                let Some(msg) = proc.read_json_line(agent_name).await? else {
                    let stderr_tail = read_stderr_tail(&proc.stderr_tail);
                    if claude_stream_json_unsupported(&stderr_tail) {
                        return Ok(None);
                    }
                    return Err(proc.closed_error(agent_name));
                };

                let msg_type = msg.get("type").and_then(Value::as_str).unwrap_or("");
                if let Some(sid) = msg
                    .get("session_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    new_session_id = Some(sid.to_string());
                }

                match msg_type {
                    "stream_event" => {
                        if let Some(delta) = extract_claude_stream_delta(&msg) {
                            streamed_text.push_str(&delta);
                            on_chunk(&delta);
                        }
                    }
                    "assistant" => {
                        if streamed_text.is_empty()
                            && let Some(text) = extract_claude_assistant_text(&msg)
                        {
                            assistant_text.push_str(&text);
                            on_chunk(&text);
                        }
                    }
                    "result" => {
                        if msg.get("is_error").and_then(Value::as_bool) == Some(true) {
                            let err_msg = msg
                                .get("result")
                                .or_else(|| msg.get("error"))
                                .and_then(Value::as_str)
                                .unwrap_or("Claude Code returned an error")
                                .to_string();
                            if looks_signed_out(&err_msg) {
                                return Err(AcpError::NotSignedIn {
                                    agent: agent_name,
                                    detail: err_msg,
                                });
                            }
                            return Err(AcpError::ProtocolError {
                                agent: agent_name,
                                detail: err_msg,
                            });
                        }

                        let final_text = if !streamed_text.is_empty() {
                            streamed_text.clone()
                        } else if !assistant_text.is_empty() {
                            assistant_text.clone()
                        } else {
                            let res_text = msg
                                .get("result")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            if !res_text.is_empty() {
                                on_chunk(&res_text);
                            }
                            res_text
                        };

                        let stop_reason = msg
                            .get("stop_reason")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                            .or_else(|| Some("end_turn".to_string()));

                        return Ok(Some(AcpPromptOutput {
                            text: final_text,
                            stop_reason,
                        }));
                    }
                    _ => {}
                }
            }
        };

        let result = timeout(turn_timeout, read_fut).await;
        if let Some(sid) = new_session_id {
            self.session_id = sid;
        }

        match result {
            Ok(Ok(Some(out))) => Ok(out),
            Ok(Ok(None)) => {
                warn!(
                    agent = agent_name,
                    "Claude CLI exited with unsupported stream-json flags; falling back to single-shot claude -p"
                );
                self.downgrade_to_claude_cli_print().await;
                self.prompt_claude_cli_print(input, turn_timeout, on_chunk)
                    .await
            }
            Ok(Err(err)) => Err(err),
            Err(_) => {
                self.close().await;
                Err(AcpError::Timeout {
                    agent: agent_name,
                    stage: "claude stream-json",
                    timeout_ms: turn_timeout.as_millis(),
                })
            }
        }
    }

    async fn downgrade_to_claude_cli_print(&mut self) {
        if let Some(mut proc) = self.process.take() {
            proc.kill_now();
            let _ = timeout(Duration::from_secs(1), proc.child.wait()).await;
        }
        let model = self.spec.model.clone();
        self.spec.transport = AcpTransportKind::ClaudeCliPrint;
        self.spec.arguments =
            launch_arguments_for(AcpAgentKind::ClaudeCode, AcpTransportKind::ClaudeCliPrint);
        self.spec = self.spec.clone().with_model(model.as_deref());
        self.session_id = "claude-cli-print".to_string();
    }

    // -----------------------------------------------------------------------
    // Claude Code CLI print fallback (`claude -p --output-format json`)
    // -----------------------------------------------------------------------

    async fn prompt_claude_cli_print<F>(
        &mut self,
        input: AcpPromptInput,
        turn_timeout: Duration,
        mut on_chunk: F,
    ) -> Result<AcpPromptOutput, AcpError>
    where
        F: FnMut(&str),
    {
        validate_launch_spec(&self.spec)?;
        let agent_name = self.spec.agent.display_name();
        let mut cmd = Command::new(&self.spec.executable);
        cmd.args(&self.spec.arguments)
            .current_dir(&self.cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(path) = merged_path_env() {
            cmd.env("PATH", path);
        }

        let mut child = cmd.spawn().map_err(|err| AcpError::LaunchFailed {
            agent: agent_name,
            detail: err.to_string(),
        })?;
        let stdout_pipe = child.stdout.take().ok_or_else(|| AcpError::LaunchFailed {
            agent: agent_name,
            detail: "failed to capture stdout".to_string(),
        })?;
        let stderr_pipe = child.stderr.take().ok_or_else(|| AcpError::LaunchFailed {
            agent: agent_name,
            detail: "failed to capture stderr".to_string(),
        })?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(input.text.as_bytes()).await?;
            stdin.shutdown().await?;
        }

        let wait_fut = async {
            let (status, stdout_bytes, stderr_bytes) = tokio::try_join!(
                child.wait(),
                read_bounded_bytes_async(stdout_pipe, MAX_RPC_LINE_BYTES),
                read_bounded_bytes_async(stderr_pipe, MAX_STDERR_TAIL_BYTES),
            )?;
            Ok::<_, std::io::Error>((status, stdout_bytes, stderr_bytes))
        };

        let (status, stdout_bytes, stderr_bytes) = match timeout(turn_timeout, wait_fut).await {
            Ok(res) => res?,
            Err(_) => {
                let _ = child.start_kill();
                let _ = timeout(Duration::from_secs(1), child.wait()).await;
                return Err(AcpError::Timeout {
                    agent: agent_name,
                    stage: "claude -p",
                    timeout_ms: turn_timeout.as_millis(),
                });
            }
        };

        let stdout = String::from_utf8_lossy(&stdout_bytes).trim().to_string();
        let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();

        if !status.success() {
            let detail = if !stderr.is_empty() {
                last_non_empty_line(&stderr)
            } else {
                last_non_empty_line(&stdout)
            };
            if looks_signed_out(&stderr) || looks_signed_out(&stdout) {
                return Err(AcpError::NotSignedIn {
                    agent: agent_name,
                    detail,
                });
            }
            return Err(AcpError::ProtocolError {
                agent: agent_name,
                detail: if detail.is_empty() {
                    format!("exited with status {status}")
                } else {
                    detail
                },
            });
        }

        let text = if let Ok(val) = serde_json::from_str::<Value>(&stdout) {
            if val.get("is_error").and_then(Value::as_bool) == Some(true) {
                let err_msg = val
                    .get("result")
                    .and_then(Value::as_str)
                    .unwrap_or("Claude Code returned an error")
                    .to_string();
                if looks_signed_out(&err_msg) {
                    return Err(AcpError::NotSignedIn {
                        agent: agent_name,
                        detail: err_msg,
                    });
                }
                return Err(AcpError::ProtocolError {
                    agent: agent_name,
                    detail: err_msg,
                });
            }
            val.get("result")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or(stdout)
        } else {
            stdout
        };

        if !text.is_empty() {
            on_chunk(&text);
        }
        Ok(AcpPromptOutput {
            text,
            stop_reason: Some("end_turn".to_string()),
        })
    }
}

fn claude_stream_json_unsupported(stderr_tail: &str) -> bool {
    let lower = stderr_tail.to_ascii_lowercase();
    lower.contains("unknown option")
        || lower.contains("unrecognized option")
        || lower.contains("invalid option")
        || lower.contains("unknown flag")
        || lower.contains("unexpected argument")
        || lower.contains("input-format")
        || lower.contains("stream-json")
}

fn extract_claude_stream_delta(msg: &Value) -> Option<String> {
    let event = msg.get("event")?.as_object()?;
    if event.get("type").and_then(Value::as_str) != Some("content_block_delta") {
        return None;
    }
    let delta = event.get("delta")?.as_object()?;
    if delta.get("type").and_then(Value::as_str) != Some("text_delta") {
        return None;
    }
    let text = delta.get("text").and_then(Value::as_str)?;
    (!text.is_empty()).then(|| text.to_string())
}

fn extract_claude_assistant_text(msg: &Value) -> Option<String> {
    let blocks = msg.get("message")?.get("content")?.as_array()?;
    let mut out = String::new();
    for block in blocks {
        if block.get("type").and_then(Value::as_str) == Some("text")
            && let Some(text) = block.get("text").and_then(Value::as_str)
        {
            out.push_str(text);
        }
    }
    (!out.is_empty()).then_some(out)
}

fn extract_acp_message_chunk(msg: &Value, expected_session_id: &str) -> Option<String> {
    if msg.get("method").and_then(Value::as_str) != Some("session/update") {
        return None;
    }
    let params = msg.get("params")?.as_object()?;
    if let Some(sid) = params.get("sessionId").and_then(Value::as_str)
        && !expected_session_id.is_empty()
        && sid != expected_session_id
    {
        return None;
    }
    let update = params.get("update")?.as_object()?;
    if update.get("sessionUpdate").and_then(Value::as_str) != Some("agent_message_chunk") {
        return None;
    }
    let content = update.get("content")?.as_object()?;
    if content.get("type").and_then(Value::as_str) != Some("text") {
        return None;
    }
    let text = content.get("text").and_then(Value::as_str)?;
    (!text.is_empty()).then(|| text.to_string())
}

fn handle_codex_notification<F>(
    msg: &Value,
    accumulated: &mut String,
    done: &mut Option<(String, Option<String>)>,
    on_chunk: &mut F,
) where
    F: FnMut(&str),
{
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").and_then(Value::as_object);
    match method {
        "item/agentMessage/delta" => {
            if let Some(delta) = params
                .and_then(|p| p.get("delta"))
                .and_then(Value::as_str)
                .filter(|d| !d.is_empty())
            {
                accumulated.push_str(delta);
                on_chunk(delta);
            }
        }
        "turn/completed" => {
            if let Some(turn) = params
                .and_then(|p| p.get("turn"))
                .and_then(Value::as_object)
            {
                let status = turn
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("completed")
                    .to_string();
                let err_msg = turn
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                *done = Some((status, err_msg));
            }
        }
        _ => {}
    }
}

fn finish_codex_turn(
    agent_name: &'static str,
    status: &str,
    err_msg: Option<String>,
    accumulated: String,
) -> Result<AcpPromptOutput, AcpError> {
    match status {
        "interrupted" => Err(AcpError::Cancelled { agent: agent_name }),
        "failed" => {
            let detail = err_msg.unwrap_or_else(|| "Codex turn failed.".to_string());
            if looks_signed_out(&detail) {
                Err(AcpError::NotSignedIn {
                    agent: agent_name,
                    detail,
                })
            } else {
                Err(AcpError::ProtocolError {
                    agent: agent_name,
                    detail,
                })
            }
        }
        _ => Ok(AcpPromptOutput {
            text: accumulated,
            stop_reason: Some("end_turn".to_string()),
        }),
    }
}

// ---------------------------------------------------------------------------
// Dynamic ACP Model Discovery & Caching
// ---------------------------------------------------------------------------

static GLOBAL_ACP_MODEL_CACHE: OnceLock<StdMutex<HashMap<AcpAgentKind, AcpModelCatalog>>> =
    OnceLock::new();

fn model_cache() -> &'static StdMutex<HashMap<AcpAgentKind, AcpModelCatalog>> {
    GLOBAL_ACP_MODEL_CACHE.get_or_init(|| StdMutex::new(HashMap::new()))
}

fn cache_agent_models(agent: AcpAgentKind, catalog: AcpModelCatalog) {
    if let Ok(mut guard) = model_cache().lock() {
        guard.insert(agent, catalog);
    }
}

/// Returns the cached live-discovered model catalog for `agent`, if already probed.
/// Non-blocking and safe to call from the UI thread.
pub fn cached_agent_models(agent: AcpAgentKind) -> Option<AcpModelCatalog> {
    model_cache().lock().ok()?.get(&agent).cloned()
}

/// Discovers available models for `agent`, returning the cached catalog when already probed
/// or probing the live installed CLI when not yet cached.
pub async fn discover_agent_models(agent: AcpAgentKind) -> Result<AcpModelCatalog, AcpError> {
    if let Some(cached) = cached_agent_models(agent)
        && !cached.models.is_empty()
    {
        return Ok(cached);
    }
    refresh_agent_models(agent).await
}

/// Forces a fresh live model discovery probe for `agent` and updates the process-wide cache.
pub async fn refresh_agent_models(agent: AcpAgentKind) -> Result<AcpModelCatalog, AcpError> {
    let spec = resolve_launch_spec(agent).ok_or_else(|| AcpError::NotInstalled {
        agent: agent.display_name(),
        hint: agent.install_hint(),
    })?;
    let catalog = discover_models_for_spec(&spec, None).await?;
    if !catalog.models.is_empty() {
        cache_agent_models(agent, catalog.clone());
    }
    Ok(catalog)
}

/// Probes available models from a concrete [`AcpLaunchSpec`] (also useful for tests).
pub async fn discover_models_for_spec(
    spec: &AcpLaunchSpec,
    cwd: Option<PathBuf>,
) -> Result<AcpModelCatalog, AcpError> {
    let resolved_cwd = cwd.unwrap_or_else(std::env::temp_dir);
    match spec.transport {
        AcpTransportKind::AcpStdio => {
            let mut probe_spec = spec.clone();
            probe_spec.model = None;
            let mut session = AcpSession::connect_with_timeouts(
                probe_spec,
                Some(resolved_cwd.clone()),
                DEFAULT_INIT_TIMEOUT,
                DEFAULT_REQUEST_TIMEOUT,
            )
            .await?;
            let catalog = session.model_catalog().clone();
            session.close().await;
            if !catalog.models.is_empty() {
                return Ok(catalog);
            }
            if spec.agent == AcpAgentKind::OpenCode
                && let Ok(cli_catalog) =
                    discover_opencode_models_cli(&spec.executable, &resolved_cwd).await
                && !cli_catalog.models.is_empty()
            {
                return Ok(cli_catalog);
            }
            Ok(catalog)
        }
        AcpTransportKind::CodexAppServer => {
            discover_codex_app_server_models(spec, &resolved_cwd).await
        }
        AcpTransportKind::ClaudeStreamJson | AcpTransportKind::ClaudeCliPrint => {
            Ok(discover_claude_cli_models())
        }
    }
}

/// Parses ACP `session/new` models from either `models.availableModels` or
/// `configOptions[category="model"]` (used by `opencode acp`).
///
/// Returns `(catalog, has_models_block, has_config_model)`.
pub(crate) fn parse_acp_models_from_session_new(
    session_result: &Value,
) -> (AcpModelCatalog, bool, bool) {
    let mut has_models_block = false;
    let mut has_config_model = false;

    // 1. Standard ACP `models: { availableModels: [...], currentModelId: "..." }`
    if let Some(models_obj) = session_result.get("models").and_then(Value::as_object) {
        let current = models_obj
            .get("currentModelId")
            .and_then(Value::as_str)
            .filter(|s| is_valid_model_id(s))
            .map(ToString::to_string);
        let mut models = Vec::new();
        if let Some(list) = models_obj.get("availableModels").and_then(Value::as_array) {
            for item in list {
                let Some(id) = item
                    .get("modelId")
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                    .filter(|s| is_valid_model_id(s))
                else {
                    continue;
                };
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(id)
                    .to_string();
                let is_default = current.as_deref() == Some(id);
                models.push(AcpModelInfo {
                    id: id.to_string(),
                    name,
                    is_default,
                });
            }
        }
        if !models.is_empty() {
            has_models_block = true;
            if let Some(config_opts) = session_result
                .get("configOptions")
                .and_then(Value::as_array)
            {
                has_config_model = config_opts.iter().any(|opt| {
                    opt.get("category").and_then(Value::as_str) == Some("model")
                        || opt.get("id").and_then(Value::as_str) == Some("model")
                });
            }
            return (
                AcpModelCatalog {
                    models,
                    current_model_id: current,
                },
                has_models_block,
                has_config_model,
            );
        }
    }

    // 2. ACP `configOptions` with `category == "model"` or `id == "model"` (e.g. `opencode acp`)
    if let Some(config_opts) = session_result
        .get("configOptions")
        .and_then(Value::as_array)
        && let Some(model_opt) = config_opts.iter().find(|opt| {
            opt.get("category").and_then(Value::as_str) == Some("model")
                || opt.get("id").and_then(Value::as_str) == Some("model")
        })
    {
        has_config_model = true;
        let current = model_opt
            .get("currentValue")
            .and_then(Value::as_str)
            .filter(|s| is_valid_model_id(s))
            .map(ToString::to_string);
        let mut models = Vec::new();
        if let Some(options) = model_opt.get("options").and_then(Value::as_array) {
            for item in options {
                let Some(id) = item
                    .get("value")
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                    .filter(|s| is_valid_model_id(s))
                else {
                    continue;
                };
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(id)
                    .to_string();
                let is_default = current.as_deref() == Some(id);
                models.push(AcpModelInfo {
                    id: id.to_string(),
                    name,
                    is_default,
                });
            }
        }
        return (
            AcpModelCatalog {
                models,
                current_model_id: current,
            },
            has_models_block,
            has_config_model,
        );
    }

    (
        AcpModelCatalog::default(),
        has_models_block,
        has_config_model,
    )
}

async fn discover_codex_app_server_models(
    spec: &AcpLaunchSpec,
    cwd: &Path,
) -> Result<AcpModelCatalog, AcpError> {
    let agent_name = spec.agent.display_name();
    let mut proc = LiveProcess::spawn(spec, cwd)?;

    let init_id = proc.alloc_id();
    proc.write_json(&json!({
        "id": init_id,
        "method": "initialize",
        "params": {
            "clientInfo": {
                "name": "aere-cue",
                "title": "Aere Cue",
                "version": env!("CARGO_PKG_VERSION")
            },
            "capabilities": {
                "experimentalApi": false
            }
        }
    }))
    .await?;
    AcpSession::wait_for_response(
        &mut proc,
        agent_name,
        init_id,
        false,
        DEFAULT_INIT_TIMEOUT,
        "initialize",
        |_| {},
    )
    .await?;
    proc.write_json(&json!({ "method": "initialized" })).await?;

    let list_id = proc.alloc_id();
    proc.write_json(&json!({
        "id": list_id,
        "method": "model/list",
        "params": {}
    }))
    .await?;
    let list_result = AcpSession::wait_for_response(
        &mut proc,
        agent_name,
        list_id,
        false,
        DEFAULT_REQUEST_TIMEOUT,
        "model/list",
        |_| {},
    )
    .await?;

    proc.kill_now();
    let _ = timeout(Duration::from_secs(1), proc.child.wait()).await;

    Ok(parse_codex_models_from_list(&list_result))
}

pub(crate) fn parse_codex_models_from_list(result: &Value) -> AcpModelCatalog {
    let mut models = Vec::new();
    let mut current_model_id = None;
    if let Some(items) = result.get("data").and_then(Value::as_array) {
        for item in items {
            if item.get("hidden").and_then(Value::as_bool) == Some(true) {
                continue;
            }
            let Some(id) = item
                .get("id")
                .or_else(|| item.get("model"))
                .and_then(Value::as_str)
                .filter(|s| is_valid_model_id(s))
            else {
                continue;
            };
            let name = item
                .get("displayName")
                .or_else(|| item.get("name"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(id)
                .to_string();
            let is_default = item
                .get("isDefault")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if is_default && current_model_id.is_none() {
                current_model_id = Some(id.to_string());
            }
            models.push(AcpModelInfo {
                id: id.to_string(),
                name,
                is_default,
            });
        }
    }
    if current_model_id.is_none()
        && let Some(first) = models.first()
    {
        current_model_id = Some(first.id.clone());
    }
    AcpModelCatalog {
        models,
        current_model_id,
    }
}

async fn discover_opencode_models_cli(
    executable: &Path,
    cwd: &Path,
) -> Result<AcpModelCatalog, AcpError> {
    let mut cmd = Command::new(executable);
    cmd.arg("models")
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(path) = merged_path_env() {
        cmd.env("PATH", path);
    }
    let mut child = cmd.spawn().map_err(|err| AcpError::LaunchFailed {
        agent: AcpAgentKind::OpenCode.display_name(),
        detail: err.to_string(),
    })?;
    let stdout_pipe = child.stdout.take().ok_or_else(|| AcpError::LaunchFailed {
        agent: AcpAgentKind::OpenCode.display_name(),
        detail: "failed to capture stdout".to_string(),
    })?;
    let stderr_pipe = child.stderr.take().ok_or_else(|| AcpError::LaunchFailed {
        agent: AcpAgentKind::OpenCode.display_name(),
        detail: "failed to capture stderr".to_string(),
    })?;

    let wait_fut = async {
        let (status, stdout_bytes, _stderr_bytes) = tokio::try_join!(
            child.wait(),
            read_bounded_bytes_async(stdout_pipe, MAX_DISCOVERY_STDOUT_BYTES),
            read_bounded_bytes_async(stderr_pipe, MAX_STDERR_TAIL_BYTES),
        )?;
        Ok::<_, std::io::Error>((status, stdout_bytes))
    };

    let (status, stdout_bytes) = match timeout(Duration::from_secs(10), wait_fut).await {
        Ok(res) => res?,
        Err(_) => {
            let _ = child.start_kill();
            let _ = timeout(Duration::from_secs(1), child.wait()).await;
            return Err(AcpError::Timeout {
                agent: AcpAgentKind::OpenCode.display_name(),
                stage: "opencode models",
                timeout_ms: 10_000,
            });
        }
    };
    if !status.success() {
        return Ok(AcpModelCatalog::default());
    }
    let stdout = String::from_utf8_lossy(&stdout_bytes);
    let mut models = Vec::new();
    for line in stdout.lines() {
        let id = line.trim();
        if !is_valid_model_id(id) || !id.contains('/') {
            continue;
        }
        models.push(AcpModelInfo {
            id: id.to_string(),
            name: id.to_string(),
            is_default: models.is_empty(),
        });
    }
    let current_model_id = models.first().map(|m| m.id.clone());
    Ok(AcpModelCatalog {
        models,
        current_model_id,
    })
}

fn discover_claude_cli_models() -> AcpModelCatalog {
    let configured_default = std::env::var_os("HOME")
        .map(PathBuf::from)
        .and_then(|home| std::fs::read_to_string(home.join(".claude").join("settings.json")).ok())
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|val| {
            val.get("model")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_string())
        })
        .filter(|s| is_valid_model_id(s));

    let mut models: Vec<AcpModelInfo> = AcpAgentKind::ClaudeCode
        .fallback_models()
        .iter()
        .enumerate()
        .map(|(idx, (id, name))| AcpModelInfo {
            id: (*id).to_string(),
            name: (*name).to_string(),
            is_default: configured_default
                .as_deref()
                .map(|c| c == *id)
                .unwrap_or(idx == 0),
        })
        .collect();

    if let Some(ref custom) = configured_default
        && !models.iter().any(|m| m.id == *custom)
    {
        for m in &mut models {
            m.is_default = false;
        }
        models.insert(
            0,
            AcpModelInfo {
                id: custom.clone(),
                name: custom.clone(),
                is_default: true,
            },
        );
    }

    let current_model_id = models
        .iter()
        .find(|m| m.is_default)
        .or_else(|| models.first())
        .map(|m| m.id.clone());

    AcpModelCatalog {
        models,
        current_model_id,
    }
}

// ---------------------------------------------------------------------------
// Persistent Warm ACP Session Pool
// ---------------------------------------------------------------------------

/// Default maximum idle warm sessions retained per [`AcpAgentKind`].
///
/// Capacity of 2 allows keeping a primary warm session plus 1 pre-warmed standby
/// session (used by zero-stall background pre-compaction at turn 7 of 10).
const DEFAULT_MAX_POOLED_PER_AGENT: usize = 2;

/// Timing and reuse telemetry for a single ACP prompt turn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcpTurnMetrics {
    /// `true` when an already-initialized live session was reused from the pool.
    pub was_warm: bool,
    /// Time spent acquiring/spawning the session before sending the prompt (ms).
    pub acquire_ms: f64,
    /// Total end-to-end turn latency including acquire + prompt (ms).
    pub total_ms: f64,
}

/// Process-wide and isolated pool of warm, pre-initialized [`AcpSession`] instances
/// keyed by [`AcpAgentKind`].
///
/// Eliminates cold-spawn + `initialize` + `session/new` / `thread/start` latency across
/// both subsequent turns AND subsequent tasks.
pub struct AcpSessionPool {
    sessions: AsyncMutex<HashMap<AcpAgentKind, VecDeque<AcpSession>>>,
    max_per_agent: usize,
}

impl Default for AcpSessionPool {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for AcpSessionPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcpSessionPool")
            .field("max_per_agent", &self.max_per_agent)
            .finish()
    }
}

static GLOBAL_ACP_SESSION_POOL: OnceLock<Arc<AcpSessionPool>> = OnceLock::new();

impl AcpSessionPool {
    /// Returns the process-wide shared warm session pool used by [`AcpClient::for_agent`]
    /// and [`prewarm`].
    pub fn global() -> Arc<Self> {
        Arc::clone(GLOBAL_ACP_SESSION_POOL.get_or_init(|| Arc::new(Self::new())))
    }

    /// Creates an isolated warm session pool (ideal for tests or custom lifecycles).
    pub fn new() -> Self {
        Self::with_capacity_per_agent(DEFAULT_MAX_POOLED_PER_AGENT)
    }

    /// Creates an isolated warm session pool with an explicit per-agent capacity.
    pub fn with_capacity_per_agent(max_per_agent: usize) -> Self {
        Self {
            sessions: AsyncMutex::new(HashMap::new()),
            max_per_agent: max_per_agent.max(1),
        }
    }

    /// Acquires a warm, live [`AcpSession`] matching `spec` and `cwd` if available,
    /// otherwise connects a fresh session. Returns `(session, was_warm)`.
    pub async fn acquire(
        &self,
        spec: &AcpLaunchSpec,
        cwd: Option<PathBuf>,
    ) -> Result<(AcpSession, bool), AcpError> {
        let resolved_cwd = cwd.unwrap_or_else(std::env::temp_dir);

        // 1. Check pool for a compatible live warm session.
        let mut stale_sessions = Vec::new();
        let warm_candidate = {
            let mut map = self.sessions.lock().await;
            let mut found = None;
            if let Some(queue) = map.get_mut(&spec.agent) {
                let mut kept = VecDeque::with_capacity(queue.len());
                while let Some(mut sess) = queue.pop_front() {
                    if found.is_none()
                        && sess.spec() == spec
                        && sess.cwd == resolved_cwd
                        && sess.is_alive()
                    {
                        found = Some(sess);
                    } else if sess.is_alive() {
                        kept.push_back(sess);
                    } else {
                        stale_sessions.push(sess);
                    }
                }
                *queue = kept;
            }
            found
        };

        for mut dead in stale_sessions {
            dead.close().await;
        }

        if let Some(sess) = warm_candidate {
            debug!(
                agent = spec.agent.display_name(),
                session_id = %sess.session_id(),
                "Reusing warm ACP session from pool (0 ms spawn)"
            );
            return Ok((sess, true));
        }

        // 2. Cold connect when no warm session is available.
        let sess = AcpSession::connect(spec.clone(), Some(resolved_cwd)).await?;
        Ok((sess, false))
    }

    /// Returns a live [`AcpSession`] back to the warm pool for reuse by future turns/tasks.
    ///
    /// Dead sessions or stateless print sessions are closed and discarded.
    pub async fn release(&self, mut session: AcpSession) {
        if session.spec().transport == AcpTransportKind::ClaudeCliPrint || !session.is_alive() {
            session.close().await;
            return;
        }

        let overflow = {
            let mut map = self.sessions.lock().await;
            let queue = map.entry(session.spec().agent).or_default();
            // Push to front so the hottest session is reused first.
            queue.push_front(session);
            if queue.len() > self.max_per_agent {
                queue.pop_back()
            } else {
                None
            }
        };

        if let Some(mut evicted) = overflow {
            evicted.close().await;
        }
    }

    /// Pre-warms a session for `agent` if none is currently warm in the pool.
    ///
    /// Returns `Ok(true)` if a new session was spawned and initialized, or `Ok(false)`
    /// if a compatible live session was already warm.
    pub async fn prewarm(
        &self,
        agent: AcpAgentKind,
        cwd: Option<PathBuf>,
    ) -> Result<bool, AcpError> {
        let spec = resolve_launch_spec(agent).ok_or_else(|| AcpError::NotInstalled {
            agent: agent.display_name(),
            hint: agent.install_hint(),
        })?;
        self.prewarm_spec(spec, cwd).await
    }

    /// Pre-warms a session for an explicit [`AcpLaunchSpec`] if none matching is already warm.
    pub async fn prewarm_spec(
        &self,
        spec: AcpLaunchSpec,
        cwd: Option<PathBuf>,
    ) -> Result<bool, AcpError> {
        if spec.transport == AcpTransportKind::ClaudeCliPrint {
            return Ok(false);
        }
        let resolved_cwd = cwd.unwrap_or_else(std::env::temp_dir);
        let already_warm = {
            let mut map = self.sessions.lock().await;
            if let Some(queue) = map.get_mut(&spec.agent) {
                queue
                    .iter_mut()
                    .any(|s| s.spec() == &spec && s.cwd == resolved_cwd && s.is_alive())
            } else {
                false
            }
        };
        if already_warm {
            return Ok(false);
        }

        let sess = AcpSession::connect(spec, Some(resolved_cwd)).await?;
        self.release(sess).await;
        Ok(true)
    }

    /// Spawns a non-blocking background task to pre-warm `agent` in this pool.
    pub fn spawn_prewarm(
        self: &Arc<Self>,
        agent: AcpAgentKind,
        cwd: Option<PathBuf>,
    ) -> tokio::task::JoinHandle<Result<bool, AcpError>> {
        let pool = Arc::clone(self);
        tokio::spawn(async move { pool.prewarm(agent, cwd).await })
    }

    /// Returns `true` if at least one live warm session is currently pooled for `agent`.
    pub async fn has_warm_session(&self, agent: AcpAgentKind) -> bool {
        self.warm_session_count(agent).await > 0
    }

    /// Returns the number of live warm sessions currently pooled for `agent`.
    pub async fn warm_session_count(&self, agent: AcpAgentKind) -> usize {
        let mut map = self.sessions.lock().await;
        match map.get_mut(&agent) {
            Some(queue) => {
                let mut count = 0;
                for sess in queue.iter_mut() {
                    if sess.is_alive() {
                        count += 1;
                    }
                }
                count
            }
            None => 0,
        }
    }

    /// Closes and removes all warm sessions for `agent`.
    pub async fn close_agent(&self, agent: AcpAgentKind) {
        let drained: Vec<AcpSession> = {
            let mut map = self.sessions.lock().await;
            map.remove(&agent)
                .map(|q| q.into_iter().collect())
                .unwrap_or_default()
        };
        for mut sess in drained {
            sess.close().await;
        }
    }

    /// Closes and removes all warm sessions across all agents.
    pub async fn close_all(&self) {
        let drained: Vec<AcpSession> = {
            let mut map = self.sessions.lock().await;
            map.drain().flat_map(|(_, q)| q.into_iter()).collect()
        };
        for mut sess in drained {
            sess.close().await;
        }
    }
}

/// Non-blocking background pre-warm hook for app startup or idle periods.
///
/// Spawns a background task that initializes `agent` into [`AcpSessionPool::global`]
/// so the first user turn hits an already-warm process (~0 ms spawn overhead).
pub fn prewarm(agent: AcpAgentKind) -> tokio::task::JoinHandle<Result<bool, AcpError>> {
    AcpSessionPool::global().spawn_prewarm(agent, None)
}

// ---------------------------------------------------------------------------
// High-level reusable warm AcpClient
// ---------------------------------------------------------------------------

/// High-level ACP client that manages warm reusable [`AcpSession`]s across turns and tasks
/// via [`AcpSessionPool`].
#[derive(Clone)]
pub struct AcpClient {
    spec: AcpLaunchSpec,
    cwd: Option<PathBuf>,
    pool: Arc<AcpSessionPool>,
}

impl std::fmt::Debug for AcpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcpClient")
            .field("agent", &self.spec.agent)
            .field("transport", &self.spec.transport)
            .field("executable", &self.spec.executable)
            .finish()
    }
}

impl AcpClient {
    /// Creates an [`AcpClient`] by discovering the installed binary for `agent` and
    /// attaching to the process-wide [`AcpSessionPool::global`] so warm sessions are
    /// reused across both turns and tasks.
    pub fn for_agent(agent: AcpAgentKind) -> Result<Self, AcpError> {
        let spec = resolve_launch_spec(agent).ok_or_else(|| AcpError::NotInstalled {
            agent: agent.display_name(),
            hint: agent.install_hint(),
        })?;
        Ok(Self {
            spec,
            cwd: None,
            pool: AcpSessionPool::global(),
        })
    }

    /// Creates an [`AcpClient`] from an explicit [`AcpLaunchSpec`] with its own isolated
    /// [`AcpSessionPool`]. Use [`Self::with_pool`] to share a pool across multiple clients/tasks.
    pub fn from_launch_spec(spec: AcpLaunchSpec) -> Self {
        Self {
            spec,
            cwd: None,
            pool: Arc::new(AcpSessionPool::new()),
        }
    }

    /// Attaches this client to a shared [`AcpSessionPool`].
    pub fn with_pool(mut self, pool: Arc<AcpSessionPool>) -> Self {
        self.pool = pool;
        self
    }

    /// Enables or disables Codex Fast mode on this client's launch spec without touching
    /// global Codex config.
    pub fn with_codex_fast_mode(mut self, enabled: bool) -> Self {
        self.spec = self.spec.with_codex_fast_mode(enabled);
        self
    }

    /// Sets or clears an explicit model override on this client's launch spec.
    pub fn with_model(mut self, model: Option<&str>) -> Self {
        self.spec = self.spec.with_model(model);
        self
    }

    /// Sets the working directory used when spawning the agent process.
    pub fn with_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// Returns the agent kind for this client.
    pub fn agent(&self) -> AcpAgentKind {
        self.spec.agent
    }

    /// Returns the launch spec for this client.
    pub fn spec(&self) -> &AcpLaunchSpec {
        &self.spec
    }

    /// Returns the warm session pool backing this client.
    pub fn pool(&self) -> &Arc<AcpSessionPool> {
        &self.pool
    }

    /// Pre-warms a live session for this client's spec into its pool.
    pub async fn prewarm(&self) -> Result<bool, AcpError> {
        self.pool
            .prewarm_spec(self.spec.clone(), self.cwd.clone())
            .await
    }

    /// Formats `LlmMessage`s into an [`AcpPromptInput`] and runs a turn on a warm session.
    pub async fn prompt_messages(
        &self,
        messages: &[LlmMessage],
        turn_timeout: Duration,
    ) -> Result<AcpPromptOutput, AcpError> {
        let (out, _metrics) = self
            .prompt_messages_with_model_and_metrics(messages, None, turn_timeout)
            .await?;
        Ok(out)
    }

    /// Formats `LlmMessage`s into an [`AcpPromptInput`] and runs a turn using an optional
    /// per-request model override (pass `None` or the synthetic default ID for agent default).
    pub async fn prompt_messages_with_model(
        &self,
        messages: &[LlmMessage],
        model: Option<&str>,
        turn_timeout: Duration,
    ) -> Result<AcpPromptOutput, AcpError> {
        let (out, _metrics) = self
            .prompt_messages_with_model_and_metrics(messages, model, turn_timeout)
            .await?;
        Ok(out)
    }

    /// Runs a turn on a warm session and returns both the output and acquire/turn timing metrics.
    pub async fn prompt_messages_with_metrics(
        &self,
        messages: &[LlmMessage],
        turn_timeout: Duration,
    ) -> Result<(AcpPromptOutput, AcpTurnMetrics), AcpError> {
        self.prompt_messages_with_model_and_metrics(messages, None, turn_timeout)
            .await
    }

    /// Runs a turn on a warm session with an optional model override and returns timing metrics.
    pub async fn prompt_messages_with_model_and_metrics(
        &self,
        messages: &[LlmMessage],
        model: Option<&str>,
        turn_timeout: Duration,
    ) -> Result<(AcpPromptOutput, AcpTurnMetrics), AcpError> {
        let started = Instant::now();
        let input = format_messages_for_acp(messages);
        let image_count = input.images.len();
        let effective_spec = match model {
            Some(m) => self.spec.clone().with_model(Some(m)),
            None => self.spec.clone(),
        };
        let (mut sess, was_warm) = match self.pool.acquire(&effective_spec, self.cwd.clone()).await
        {
            Ok(acquired) => acquired,
            Err(err) => {
                diagnostics::log_error(
                    "acp",
                    format!(
                        "acquire_failed agent={} transport={:?} model={:?} elapsed_ms={} error={err}",
                        effective_spec.agent.id(),
                        effective_spec.transport,
                        effective_spec.model,
                        started.elapsed().as_millis()
                    ),
                );
                return Err(err);
            }
        };
        let acquire_ms = started.elapsed().as_secs_f64() * 1000.0;

        match sess.prompt(input, turn_timeout).await {
            Ok(out) => {
                let accepts_images = sess.capabilities().accepts_images;
                self.pool.release(sess).await;
                let total_ms = started.elapsed().as_secs_f64() * 1000.0;
                diagnostics::log_info(
                    "acp",
                    format!(
                        "turn_ok agent={} transport={:?} model={:?} warm={was_warm} images={image_count} accepts_images={accepts_images} acquire_ms={acquire_ms:.1} total_ms={total_ms:.1} out_chars={}",
                        effective_spec.agent.id(),
                        effective_spec.transport,
                        effective_spec.model,
                        out.text.len()
                    ),
                );
                Ok((
                    out,
                    AcpTurnMetrics {
                        was_warm,
                        acquire_ms,
                        total_ms,
                    },
                ))
            }
            Err(err) => {
                let total_ms = started.elapsed().as_secs_f64() * 1000.0;
                diagnostics::log_error(
                    "acp",
                    format!(
                        "turn_err agent={} transport={:?} model={:?} warm={was_warm} images={image_count} acquire_ms={acquire_ms:.1} total_ms={total_ms:.1} error={err}",
                        effective_spec.agent.id(),
                        effective_spec.transport,
                        effective_spec.model
                    ),
                );
                if matches!(
                    err,
                    AcpError::Closed { .. } | AcpError::Timeout { .. } | AcpError::Io(_)
                ) {
                    sess.close().await;
                } else {
                    // Protocol/RPC errors don't necessarily kill the process; return if alive.
                    self.pool.release(sess).await;
                }
                Err(err)
            }
        }
    }

    /// Closes any warm sessions for this client's agent in its pool.
    pub async fn close(&self) {
        self.pool.close_agent(self.spec.agent).await;
    }
}

/// Resolves the reasoning effort sent on `codex app-server` `turn/start` calls.
///
/// Defaults to `"low"` for crisp, low-latency computer-use action planning.
/// Set `CUE_CODEX_EFFORT=default` (or `inherit`) to defer to Codex's own config,
/// or specify an explicit effort (`minimal`, `low`, `medium`, `high`).
fn resolve_codex_turn_effort() -> Option<String> {
    match std::env::var("CUE_CODEX_EFFORT") {
        Ok(raw) => {
            let trimmed = raw.trim().to_ascii_lowercase();
            if trimmed.is_empty() || trimmed == "default" || trimmed == "inherit" {
                None
            } else {
                Some(trimmed)
            }
        }
        Err(_) => Some("low".to_string()),
    }
}

/// Flattens `LlmMessage` conversation turns into a single structured prompt string
/// plus any attached images from the latest user message.
pub fn format_messages_for_acp(messages: &[LlmMessage]) -> AcpPromptInput {
    let mut parts = Vec::new();
    let mut images = Vec::new();

    for msg in messages {
        let trimmed = msg.content.trim();
        if !trimmed.is_empty() {
            match msg.role {
                LlmRole::System => parts.push(format!("[System instructions]\n{trimmed}")),
                LlmRole::User => parts.push(trimmed.to_string()),
                LlmRole::Assistant => parts.push(format!("[Previous assistant reply]\n{trimmed}")),
                LlmRole::Tool => parts.push(format!("[Tool output]\n{trimmed}")),
            }
        }
        if msg.role == LlmRole::User && !msg.images.is_empty() {
            images = msg.images.clone();
        }
    }

    AcpPromptInput {
        text: parts.join("\n\n"),
        images,
    }
}

// ---------------------------------------------------------------------------
// Unit tests (mock stdio ACP + Codex servers, discovery, timeouts, cancel)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::slice::from_ref;
    use uuid::Uuid;

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!("cue-acp-{label}-{}", Uuid::new_v4()));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn write_executable(dir: &Path, name: &str, content: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, content).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&path).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&path, perms).unwrap();
        }
        path
    }

    #[test]
    fn agent_kind_metadata_and_loose_parsing() {
        for kind in AcpAgentKind::ALL {
            assert!(!kind.id().is_empty());
            assert!(!kind.display_name().is_empty());
            assert!(!kind.install_hint().is_empty());
            assert!(kind.subscription_note().contains("subscription"));
            assert_eq!(AcpAgentKind::from_str_loose(kind.id()), Some(kind));
        }
        assert_eq!(
            AcpAgentKind::from_str_loose("claude"),
            Some(AcpAgentKind::ClaudeCode)
        );
        assert_eq!(
            AcpAgentKind::from_str_loose("agy"),
            Some(AcpAgentKind::Antigravity)
        );
        assert_eq!(
            AcpAgentKind::from_str_loose("open-code"),
            Some(AcpAgentKind::OpenCode)
        );
        assert_eq!(AcpAgentKind::from_str_loose("unknown"), None);
    }

    #[test]
    fn discovery_prefers_native_acp_adapters_and_falls_back_cleanly() {
        let dir = TempDirGuard::new("discover");

        // Empty dir → nothing installed.
        for kind in AcpAgentKind::ALL {
            let status = discover_agent_in_dirs(kind, from_ref(&dir.path));
            assert!(!status.installed);
            assert!(status.launch_spec().is_none());
        }

        // Install `claude` + `codex` + `agy` + `opencode`.
        write_executable(&dir.path, "claude", "#!/bin/sh\necho ok\n");
        write_executable(&dir.path, "codex", "#!/bin/sh\necho ok\n");
        write_executable(&dir.path, "agy", "#!/bin/sh\necho ok\n");
        write_executable(&dir.path, "opencode", "#!/bin/sh\necho ok\n");

        let claude = discover_agent_in_dirs(AcpAgentKind::ClaudeCode, from_ref(&dir.path));
        assert!(claude.installed);
        assert_eq!(claude.transport, Some(AcpTransportKind::ClaudeStreamJson));
        let claude_args = claude.launch_spec().unwrap().arguments;
        assert!(claude_args.contains(&"--input-format".to_string()));
        assert!(claude_args.contains(&"stream-json".to_string()));
        assert!(claude_args.contains(&"--output-format".to_string()));

        let codex = discover_agent_in_dirs(AcpAgentKind::Codex, from_ref(&dir.path));
        assert!(codex.installed);
        assert_eq!(codex.transport, Some(AcpTransportKind::CodexAppServer));
        assert_eq!(
            codex.launch_spec().unwrap().arguments,
            vec!["app-server".to_string()]
        );

        let agy = discover_agent_in_dirs(AcpAgentKind::Antigravity, from_ref(&dir.path));
        assert!(agy.installed);
        assert_eq!(agy.transport, Some(AcpTransportKind::AcpStdio));
        assert_eq!(
            agy.launch_spec().unwrap().arguments,
            vec!["acp".to_string()]
        );

        let opencode = discover_agent_in_dirs(AcpAgentKind::OpenCode, from_ref(&dir.path));
        assert!(opencode.installed);
        assert_eq!(opencode.transport, Some(AcpTransportKind::AcpStdio));
        assert_eq!(
            opencode.launch_spec().unwrap().arguments,
            vec!["acp".to_string()]
        );

        // Adding `claude-agent-acp` and `codex-acp` upgrades both to native AcpStdio.
        write_executable(&dir.path, "claude-agent-acp", "#!/bin/sh\necho ok\n");
        write_executable(&dir.path, "codex-acp", "#!/bin/sh\necho ok\n");

        let claude_acp = discover_agent_in_dirs(AcpAgentKind::ClaudeCode, from_ref(&dir.path));
        assert_eq!(claude_acp.transport, Some(AcpTransportKind::AcpStdio));
        assert!(claude_acp.launch_spec().unwrap().arguments.is_empty());

        let codex_acp = discover_agent_in_dirs(AcpAgentKind::Codex, from_ref(&dir.path));
        assert_eq!(codex_acp.transport, Some(AcpTransportKind::AcpStdio));
        assert!(codex_acp.launch_spec().unwrap().arguments.is_empty());
    }

    #[cfg(unix)]
    fn python3_available() -> bool {
        std::process::Command::new("python3")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    #[cfg(unix)]
    fn write_mock_acp_script(dir: &Path) -> PathBuf {
        let script = r#"#!/usr/bin/env python3
import json, sys, time

mode = sys.argv[1] if len(sys.argv) > 1 else "acp"
turn_count = 0

def send(obj):
    if mode == "acp":
        obj = dict(obj, jsonrpc="2.0")
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    rid = msg.get("id")
    params = msg.get("params") or {}

    if mode == "acp":
        if method == "initialize":
            send({"id": rid, "result": {
                "protocolVersion": 1,
                "agentCapabilities": {"promptCapabilities": {"image": True, "embeddedContext": True}},
                "agentInfo": {"name": "mock-acp", "title": "Mock ACP", "version": "1.0.0"}
            }})
        elif method == "session/new":
            send({"id": rid, "result": {"sessionId": "sess-mock-1"}})
        elif method == "session/prompt":
            turn_count += 1
            blocks = params.get("prompt") or []
            text = " ".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            has_img = any(b.get("type") == "image" for b in blocks)
            if "hang" in text:
                time.sleep(5)
            elif "permission" in text:
                # Ask client for tool permission; expect auto-deny (cancelled)
                send({"id": 999, "method": "session/request_permission", "params": {
                    "sessionId": "sess-mock-1",
                    "toolCall": {"toolCallId": "tc1", "title": "rm -rf"},
                    "options": [{"optionId": "allow", "name": "Allow", "kind": "allow_once"}]
                }})
                reply = json.loads(sys.stdin.readline())
                outcome = reply.get("result", {}).get("outcome", {}).get("outcome", "missing")
                send({"method": "session/update", "params": {
                    "sessionId": "sess-mock-1",
                    "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"perm:{outcome}"}}
                }})
                send({"id": rid, "result": {"stopReason": "end_turn"}})
            else:
                for chunk in [f"turn={turn_count} ", f"img={has_img} ", f"echo={text}"]:
                    send({"method": "session/update", "params": {
                        "sessionId": "sess-mock-1",
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": chunk}}
                    }})
                send({"id": rid, "result": {"stopReason": "end_turn"}})
    elif mode == "codex":
        if method == "initialize":
            send({"id": rid, "result": {"userAgent": "aere-cue/0.180.0"}})
        elif method == "account/read":
            send({"id": rid, "result": {"account": {"type": "chatgpt", "email": "u@example.com"}}})
        elif method == "thread/start":
            send({"id": rid, "result": {"thread": {"id": "thr-mock-1"}}})
        elif method == "turn/start":
            turn_count += 1
            text = " ".join(i.get("text", "") for i in params.get("input", []) if i.get("type") == "text")
            send({"id": rid, "result": {"turn": {"id": f"t-{turn_count}", "status": "inProgress"}}})
            send({"method": "item/agentMessage/delta", "params": {"delta": f"codex-turn={turn_count}:"}})
            send({"method": "item/agentMessage/delta", "params": {"delta": text}})
            send({"method": "turn/completed", "params": {"turn": {"id": f"t-{turn_count}", "status": "completed"}}})
"#;
        write_executable(dir, "mock_acp.py", script)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn acp_stdio_full_lifecycle_streaming_permission_denial_and_warm_reuse() {
        if !python3_available() {
            return;
        }
        let dir = TempDirGuard::new("mock-acp");
        let script = write_mock_acp_script(&dir.path);

        let spec = AcpLaunchSpec {
            agent: AcpAgentKind::OpenCode,
            transport: AcpTransportKind::AcpStdio,
            executable: script,
            arguments: vec!["acp".to_string()],
            model: None,
        };
        let mut session = AcpSession::connect(spec, Some(dir.path.clone()))
            .await
            .unwrap();
        assert_eq!(session.capabilities().agent_name, "Mock ACP");
        assert!(session.capabilities().accepts_images);
        assert_eq!(session.session_id(), "sess-mock-1");

        // Turn 1: streaming chunks + image block.
        let mut chunks = Vec::new();
        let out1 = session
            .prompt_streaming(
                AcpPromptInput {
                    text: "hello".to_string(),
                    images: vec![ImageAttachment::from_bytes("image/png", b"fake")],
                },
                Duration::from_secs(5),
                |c| chunks.push(c.to_string()),
            )
            .await
            .unwrap();
        assert_eq!(chunks.len(), 3);
        assert_eq!(out1.text, "turn=1 img=True echo=hello");
        assert_eq!(out1.stop_reason.as_deref(), Some("end_turn"));

        // Turn 2: warm session reuse (turn=2 on same process) + permission auto-denial.
        let out2 = session
            .prompt(
                AcpPromptInput {
                    text: "permission".to_string(),
                    images: Vec::new(),
                },
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert_eq!(out2.text, "perm:cancelled");

        session.close().await;
        assert!(!session.is_alive());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn acp_stdio_timeout_cancels_and_cleans_up_process() {
        if !python3_available() {
            return;
        }
        let dir = TempDirGuard::new("mock-timeout");
        let script = write_mock_acp_script(&dir.path);

        let spec = AcpLaunchSpec {
            agent: AcpAgentKind::Antigravity,
            transport: AcpTransportKind::AcpStdio,
            executable: script,
            arguments: vec!["acp".to_string()],
            model: None,
        };
        let mut session = AcpSession::connect(spec, Some(dir.path.clone()))
            .await
            .unwrap();
        let err = session
            .prompt(
                AcpPromptInput {
                    text: "hang".to_string(),
                    images: Vec::new(),
                },
                Duration::from_millis(150),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, AcpError::Timeout { .. }));
        assert!(!session.is_alive());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_app_server_lifecycle_and_warm_reuse() {
        if !python3_available() {
            return;
        }
        let dir = TempDirGuard::new("mock-codex");
        let script = write_mock_acp_script(&dir.path);

        let client = AcpClient::from_launch_spec(AcpLaunchSpec {
            agent: AcpAgentKind::Codex,
            transport: AcpTransportKind::CodexAppServer,
            executable: script,
            arguments: vec!["codex".to_string()],
            model: None,
        })
        .with_cwd(dir.path.clone());

        let r1 = client
            .prompt_messages(&[LlmMessage::user("first")], Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(r1.text, "codex-turn=1:first");

        let r2 = client
            .prompt_messages(&[LlmMessage::user("second")], Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(r2.text, "codex-turn=2:second");

        client.close().await;
    }

    #[test]
    fn codex_fast_mode_toggles_per_process_flags_idempotently() {
        let base = AcpLaunchSpec {
            agent: AcpAgentKind::Codex,
            transport: AcpTransportKind::CodexAppServer,
            executable: PathBuf::from("/usr/local/bin/codex"),
            arguments: vec!["app-server".to_string()],
            model: None,
        };
        assert!(!base.is_codex_fast_mode());

        let fast = base.clone().with_codex_fast_mode(true);
        assert!(fast.is_codex_fast_mode());
        assert_eq!(
            fast.arguments,
            vec![
                "app-server",
                "--enable",
                "fast_mode",
                "-c",
                "service_tier=\"fast\"",
            ]
        );

        // Idempotent when applied twice.
        let fast_again = fast.clone().with_codex_fast_mode(true);
        assert_eq!(fast_again.arguments, fast.arguments);

        // Cleanly stripped when disabled.
        let standard = fast.with_codex_fast_mode(false);
        assert!(!standard.is_codex_fast_mode());
        assert_eq!(standard.arguments, vec!["app-server"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn warm_pool_reuses_session_across_turns_and_tasks_with_zero_spawn_overhead() {
        if !python3_available() {
            return;
        }
        let dir = TempDirGuard::new("warm-pool-bench");
        // Mock ACP server with a realistic 120ms cold startup delay (simulating CLI boot + handshake).
        let script = write_executable(
            &dir.path,
            "mock_slow_boot_acp.py",
            r#"#!/usr/bin/env python3
import json, os, sys, time

# Simulate realistic CLI cold-start latency
time.sleep(0.12)
pid = os.getpid()
turn = 0

def send(obj):
    sys.stdout.write(json.dumps(dict(obj, jsonrpc="2.0")) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    rid = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        send({"id": rid, "result": {
            "protocolVersion": 1,
            "agentCapabilities": {"promptCapabilities": {"image": False}},
            "agentInfo": {"name": "mock-slow-acp", "version": "1.0"}
        }})
    elif method == "session/new":
        send({"id": rid, "result": {"sessionId": f"sess-{pid}"}})
    elif method == "session/prompt":
        turn += 1
        blocks = params.get("prompt") or []
        text = " ".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        send({"method": "session/update", "params": {
            "sessionId": f"sess-{pid}",
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"pid={pid} turn={turn} {text}"}}
        }})
        send({"id": rid, "result": {"stopReason": "end_turn"}})
"#,
        );

        let pool = Arc::new(AcpSessionPool::new());
        let spec = AcpLaunchSpec {
            agent: AcpAgentKind::Antigravity,
            transport: AcpTransportKind::AcpStdio,
            executable: script,
            arguments: vec!["acp".to_string()],
            model: None,
        };

        // Task 1, Turn 1 (cold start)
        let client_task1 = AcpClient::from_launch_spec(spec.clone())
            .with_cwd(dir.path.clone())
            .with_pool(Arc::clone(&pool));
        let (out1, m1) = client_task1
            .prompt_messages_with_metrics(
                &[LlmMessage::user("task1-turn1")],
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert!(!m1.was_warm, "Turn 1 should be cold");
        assert!(
            m1.acquire_ms >= 100.0,
            "Cold acquire should include startup latency, got {:.2}ms",
            m1.acquire_ms
        );

        // Task 1, Turn 2 (warm reuse)
        let (out2, m2) = client_task1
            .prompt_messages_with_metrics(
                &[LlmMessage::user("task1-turn2")],
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert!(m2.was_warm, "Turn 2 should reuse warm session");
        assert!(
            m2.acquire_ms < 5.0,
            "Warm acquire should be ~0ms, got {:.2}ms",
            m2.acquire_ms
        );

        // Task 2: brand new AcpClient sharing the pool -> STILL reuses the exact same live PID!
        let client_task2 = AcpClient::from_launch_spec(spec.clone())
            .with_cwd(dir.path.clone())
            .with_pool(Arc::clone(&pool));
        let (out3, m3) = client_task2
            .prompt_messages_with_metrics(
                &[LlmMessage::user("task2-turn1")],
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert!(m3.was_warm, "Task 2 should reuse warm pooled session");
        assert!(
            m3.acquire_ms < 5.0,
            "Cross-task warm acquire should be ~0ms, got {:.2}ms",
            m3.acquire_ms
        );

        // Confirm all 3 turns hit the exact same process PID and incremented turn counter.
        let pid1 = out1.text.split_whitespace().next().unwrap();
        let pid2 = out2.text.split_whitespace().next().unwrap();
        let pid3 = out3.text.split_whitespace().next().unwrap();
        assert_eq!(pid1, pid2);
        assert_eq!(pid2, pid3);
        assert!(out1.text.contains("turn=1"));
        assert!(out2.text.contains("turn=2"));
        assert!(out3.text.contains("turn=3"));
        assert!(
            m1.acquire_ms > m2.acquire_ms * 10.0,
            "Expected >10x acquire speedup: cold={:.2}ms vs warm={:.2}ms",
            m1.acquire_ms,
            m2.acquire_ms
        );

        pool.close_all().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn prewarm_eliminates_turn_one_cold_start() {
        if !python3_available() {
            return;
        }
        let dir = TempDirGuard::new("prewarm-hook");
        let script = write_mock_acp_script(&dir.path);
        let pool = Arc::new(AcpSessionPool::new());
        let spec = AcpLaunchSpec {
            agent: AcpAgentKind::OpenCode,
            transport: AcpTransportKind::AcpStdio,
            executable: script,
            arguments: vec!["acp".to_string()],
            model: None,
        };

        assert!(!pool.has_warm_session(AcpAgentKind::OpenCode).await);
        assert!(
            pool.prewarm_spec(spec.clone(), Some(dir.path.clone()))
                .await
                .unwrap()
        );
        // Calling prewarm again is a no-op when already warm.
        assert!(
            !pool
                .prewarm_spec(spec.clone(), Some(dir.path.clone()))
                .await
                .unwrap()
        );
        assert!(pool.has_warm_session(AcpAgentKind::OpenCode).await);

        let client = AcpClient::from_launch_spec(spec)
            .with_cwd(dir.path.clone())
            .with_pool(Arc::clone(&pool));
        let (out, metrics) = client
            .prompt_messages_with_metrics(
                &[LlmMessage::user("first-after-prewarm")],
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert!(metrics.was_warm, "Turn 1 after prewarm should be warm");
        assert!(metrics.acquire_ms < 5.0);
        assert!(out.text.contains("turn=1"));

        pool.close_all().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn claude_stream_json_persistent_transport_and_print_fallback() {
        if !python3_available() {
            return;
        }
        let dir = TempDirGuard::new("claude-stream-json");

        // 1. Mock `claude` supporting persistent stream-json across multiple turns.
        let stream_script = write_executable(
            &dir.path,
            "mock_claude_stream.py",
            r#"#!/usr/bin/env python3
import json, os, sys

pid = os.getpid()
turn = 0
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    turn += 1
    content = msg.get("message", {}).get("content", "")
    if turn == 1:
        sys.stdout.write(json.dumps({"type": "system", "subtype": "init", "session_id": f"claude-sess-{pid}"}) + "\n")
    reply = f"claude-pid={pid} turn={turn} msg={content}"
    sys.stdout.write(json.dumps({
        "type": "assistant",
        "session_id": f"claude-sess-{pid}",
        "message": {"role": "assistant", "content": [{"type": "text", "text": reply}]}
    }) + "\n")
    sys.stdout.write(json.dumps({
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "session_id": f"claude-sess-{pid}",
        "stop_reason": "end_turn",
        "result": reply
    }) + "\n")
    sys.stdout.flush()
"#,
        );

        let client = AcpClient::from_launch_spec(AcpLaunchSpec {
            agent: AcpAgentKind::ClaudeCode,
            transport: AcpTransportKind::ClaudeStreamJson,
            executable: stream_script,
            arguments: launch_arguments_for(
                AcpAgentKind::ClaudeCode,
                AcpTransportKind::ClaudeStreamJson,
            ),
            model: None,
        })
        .with_cwd(dir.path.clone());

        let (r1, m1) = client
            .prompt_messages_with_metrics(&[LlmMessage::user("hello")], Duration::from_secs(5))
            .await
            .unwrap();
        let (r2, m2) = client
            .prompt_messages_with_metrics(&[LlmMessage::user("again")], Duration::from_secs(5))
            .await
            .unwrap();

        assert!(!m1.was_warm);
        assert!(
            m2.was_warm,
            "Claude stream-json turn 2 should reuse live process"
        );
        assert_eq!(
            r1.text.split_whitespace().next(),
            r2.text.split_whitespace().next(),
            "Both turns must execute on the same persistent Claude process"
        );
        assert!(r1.text.contains("turn=1 msg=hello"));
        assert!(r2.text.contains("turn=2 msg=again"));
        client.close().await;

        // 2. Mock legacy `claude` that rejects `--input-format stream-json` -> auto fallback to `claude -p`.
        let legacy_script = write_executable(
            &dir.path,
            "mock_claude_legacy.py",
            r#"#!/usr/bin/env python3
import json, sys

if "--input-format" in sys.argv:
    sys.stderr.write("error: unknown option '--input-format'\n")
    sys.exit(1)

prompt = sys.stdin.read().strip()
sys.stdout.write(json.dumps({"is_error": False, "result": f"fallback-print:{prompt}"}) + "\n")
"#,
        );

        let mut legacy_session = AcpSession::connect(
            AcpLaunchSpec {
                agent: AcpAgentKind::ClaudeCode,
                transport: AcpTransportKind::ClaudeStreamJson,
                executable: legacy_script,
                arguments: launch_arguments_for(
                    AcpAgentKind::ClaudeCode,
                    AcpTransportKind::ClaudeStreamJson,
                ),
                model: None,
            },
            Some(dir.path.clone()),
        )
        .await
        .unwrap();

        let out = legacy_session
            .prompt(
                AcpPromptInput {
                    text: "ping".to_string(),
                    images: Vec::new(),
                },
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert_eq!(out.text, "fallback-print:ping");
        assert_eq!(
            legacy_session.spec().transport,
            AcpTransportKind::ClaudeCliPrint
        );
    }

    #[tokio::test]
    #[ignore = "live smoke test against locally installed ACP CLI agents"]
    async fn live_smoke_test_installed_agents() {
        let detected = discover_all_agents();
        for status in detected {
            if !status.installed {
                println!(
                    "[SKIP] {} not installed ({})",
                    status.agent.display_name(),
                    status.install_hint
                );
                continue;
            }
            println!(
                "[LIVE] Testing {} via {:?} ({})",
                status.agent.display_name(),
                status.transport,
                status.executable_path.as_ref().unwrap().display()
            );
            // Use an isolated pool so we cleanly measure cold turn 1 vs warm turn 2 (even across new AcpClient).
            let pool = Arc::new(AcpSessionPool::new());
            let spec = status.launch_spec().expect("launch spec");
            let client1 = AcpClient::from_launch_spec(spec.clone()).with_pool(Arc::clone(&pool));
            match client1
                .prompt_messages_with_metrics(
                    &[LlmMessage::user(
                        "What is 2 + 2? Reply with just the number.",
                    )],
                    Duration::from_secs(45),
                )
                .await
            {
                Ok((out1, m1)) => {
                    println!(
                        "[PASS T1 COLD] {} replied={:?} was_warm={} acquire_ms={:.2} total_ms={:.2}",
                        status.agent.display_name(),
                        out1.text.trim(),
                        m1.was_warm,
                        m1.acquire_ms,
                        m1.total_ms
                    );
                    assert!(
                        out1.text.contains('4'),
                        "{} reply did not contain 4: {:?}",
                        status.agent.display_name(),
                        out1.text
                    );

                    // Turn 2 via a fresh AcpClient sharing the same pool (cross-task warm reuse!).
                    let client2 = AcpClient::from_launch_spec(spec).with_pool(Arc::clone(&pool));
                    match client2
                        .prompt_messages_with_metrics(
                            &[LlmMessage::user(
                                "What is 3 + 3? Reply with just the number.",
                            )],
                            Duration::from_secs(45),
                        )
                        .await
                    {
                        Ok((out2, m2)) => {
                            println!(
                                "[PASS T2 WARM] {} replied={:?} was_warm={} acquire_ms={:.2} total_ms={:.2} (acquire_saved={:.2}ms, total_saved={:.2}ms)",
                                status.agent.display_name(),
                                out2.text.trim(),
                                m2.was_warm,
                                m2.acquire_ms,
                                m2.total_ms,
                                m1.acquire_ms - m2.acquire_ms,
                                m1.total_ms - m2.total_ms
                            );
                            assert!(
                                m2.was_warm,
                                "{} turn 2 should reuse warm session",
                                status.agent.display_name()
                            );
                            assert!(
                                out2.text.contains('6'),
                                "{} reply did not contain 6: {:?}",
                                status.agent.display_name(),
                                out2.text
                            );
                        }
                        Err(err) => {
                            println!(
                                "[NOTE T2] {} returned error on warm turn: {err}",
                                status.agent.display_name()
                            );
                        }
                    }
                }
                Err(err) => {
                    println!(
                        "[NOTE] {} returned error (e.g. not signed in or model unavailable): {err}",
                        status.agent.display_name()
                    );
                }
            }
            pool.close_all().await;
        }
    }

    #[test]
    fn parse_acp_models_supports_both_models_block_and_config_options() {
        let agy_like = json!({
            "sessionId": "s1",
            "models": {
                "currentModelId": "gemini-4-neon-high",
                "availableModels": [
                    {"modelId": "gemini-4-neon-high", "name": "Gemini Neon (High)"},
                    {"modelId": "gemini-4-neon-low", "name": "Gemini Neon (Low)"}
                ]
            }
        });
        let (cat, has_models, has_cfg) = parse_acp_models_from_session_new(&agy_like);
        assert!(has_models);
        assert!(!has_cfg);
        assert_eq!(cat.current_model_id.as_deref(), Some("gemini-4-neon-high"));
        assert_eq!(cat.models.len(), 2);
        assert!(cat.models[0].is_default);
        assert!(!cat.models[1].is_default);

        let opencode_like = json!({
            "sessionId": "s2",
            "configOptions": [
                {
                    "id": "model",
                    "category": "model",
                    "currentValue": "opencode-go/claude-haiku-5-5",
                    "options": [
                        {"value": "opencode-go/claude-haiku-5-5", "name": "OpenCode Go / Claude Haiku 5.5"},
                        {"value": "opencode-go/gpt-6-luna", "name": "OpenCode Go / GPT-6 Luna"}
                    ]
                }
            ]
        });
        let (cat2, has_models2, has_cfg2) = parse_acp_models_from_session_new(&opencode_like);
        assert!(!has_models2);
        assert!(has_cfg2);
        assert_eq!(
            cat2.current_model_id.as_deref(),
            Some("opencode-go/claude-haiku-5-5")
        );
        assert_eq!(cat2.models.len(), 2);
        assert!(cat2.models[0].is_default);
    }

    #[test]
    fn parse_codex_models_skips_hidden_and_tracks_default() {
        let payload = json!({
            "data": [
                {"id": "gpt-6.3-astra", "displayName": "GPT-6.3-Astra", "hidden": false, "isDefault": true},
                {"id": "internal-test", "displayName": "Internal", "hidden": true, "isDefault": false},
                {"id": "gpt-6.2-sol", "displayName": "GPT-6.2-Sol", "hidden": false, "isDefault": false}
            ]
        });
        let cat = parse_codex_models_from_list(&payload);
        assert_eq!(cat.current_model_id.as_deref(), Some("gpt-6.3-astra"));
        assert_eq!(cat.models.len(), 2);
        assert_eq!(cat.models[0].id, "gpt-6.3-astra");
        assert_eq!(cat.models[1].id, "gpt-6.2-sol");
    }

    #[test]
    fn launch_spec_with_model_updates_claude_flags_idempotently() {
        let base = AcpLaunchSpec {
            agent: AcpAgentKind::ClaudeCode,
            transport: AcpTransportKind::ClaudeStreamJson,
            executable: PathBuf::from("/usr/local/bin/claude"),
            arguments: launch_arguments_for(
                AcpAgentKind::ClaudeCode,
                AcpTransportKind::ClaudeStreamJson,
            ),
            model: None,
        };
        let with_sonnet = base.clone().with_model(Some("claude-sonnet-5-6"));
        assert_eq!(with_sonnet.model.as_deref(), Some("claude-sonnet-5-6"));
        assert_eq!(
            with_sonnet
                .arguments
                .iter()
                .filter(|a| *a == "--model")
                .count(),
            1
        );
        assert!(
            with_sonnet
                .arguments
                .contains(&"claude-sonnet-5-6".to_string())
        );

        // Switching to another model replaces the previous flag.
        let with_haiku = with_sonnet.with_model(Some("claude-haiku-5-5"));
        assert_eq!(with_haiku.model.as_deref(), Some("claude-haiku-5-5"));
        assert_eq!(
            with_haiku
                .arguments
                .iter()
                .filter(|a| *a == "--model")
                .count(),
            1
        );
        assert!(
            !with_haiku
                .arguments
                .contains(&"claude-sonnet-5-6".to_string())
        );

        // Resetting to synthetic default clears `--model`.
        let reset = with_haiku.with_model(Some("acp/claude-code"));
        assert_eq!(reset.model, None);
        assert!(!reset.arguments.contains(&"--model".to_string()));
    }

    #[tokio::test]
    #[ignore = "live end-to-end test against all installed ACP CLI agents"]
    async fn live_e2e_all_acp_harnesses() {
        use crate::llm::{
            LlmClient, LlmProvider, LlmRequest, StreamAccumulator, extract_json_object,
        };
        use futures::StreamExt;

        let planner_system = concat!(
            "You are Aere Cue, a fast, careful desktop & browser assistant. ",
            "Reply with ONE raw JSON object only (no prose, no markdown fences, no tool or function calls). ",
            "Shapes:\n",
            "1) {\"status\":\"done\",\"summary\":\"concise result for the user\"}\n",
            "2) {\"status\":\"steps\",\"steps\":[{\"op\":\"open_app\",\"target\":\"Calculator\"}]}\n",
            "Allowed ops: press, type_text, key, open_app, open_url, wait_for, wait_gone."
        );

        let statuses = discover_all_agents();
        for status in statuses {
            let agent = status.agent;
            if !status.installed {
                println!("[SKIP] {} not installed", agent.display_name());
                continue;
            }

            println!("\n============================================================");
            println!(
                "[LIVE E2E] {} ({:?} @ {})",
                agent.display_name(),
                status.transport,
                status.executable_path.as_ref().unwrap().display()
            );

            // 1. Live model discovery
            let t0 = Instant::now();
            let catalog = refresh_agent_models(agent)
                .await
                .unwrap_or_else(|e| panic!("{} model discovery failed: {e}", agent.display_name()));
            let disc_ms = t0.elapsed().as_millis();
            assert!(
                !catalog.models.is_empty(),
                "{} discovered 0 models",
                agent.display_name()
            );
            let preview: Vec<String> = catalog
                .models
                .iter()
                .take(5)
                .map(|m| m.id.clone())
                .collect();
            println!(
                "  [1/4 DISCOVERY] {}ms | count={} | default={:?} | sample={:?}",
                disc_ms,
                catalog.models.len(),
                catalog.current_model_id,
                preview
            );

            let client = LlmClient::new(LlmProvider::Acp { agent }, "")
                .unwrap_or_else(|e| panic!("{} LlmClient::new failed: {e}", agent.display_name()));

            // Helper to run a request through real LlmClient::stream_chat
            async fn run_chat(client: &LlmClient, req: &LlmRequest) -> (String, u128) {
                let start = Instant::now();
                let mut stream = client.stream_chat(req).await.expect("stream_chat failed");
                let mut acc = StreamAccumulator::new();
                while let Some(ev) = stream.next().await {
                    acc.push(ev.expect("stream event error"));
                }
                (acc.text, start.elapsed().as_millis())
            }

            // 2. Text Q&A turn (using a reliable subscription model for OpenCode if default is local gguf)
            let qa_model = if agent == AcpAgentKind::OpenCode
                && catalog
                    .current_model_id
                    .as_deref()
                    .is_some_and(|m| m.starts_with("local/"))
            {
                "opencode-go/claude-haiku-5-5".to_string()
            } else {
                agent.default_model_id().to_string()
            };
            let qa_req = LlmRequest::new(
                qa_model.clone(),
                vec![LlmMessage::user(
                    "Reply with only the number: what is 2 + 2?",
                )],
            );
            let (qa_text, qa_ms) = run_chat(&client, &qa_req).await;
            println!(
                "  [2/4 Q&A] model={} | {}ms | reply={:?}",
                qa_model,
                qa_ms,
                qa_text.trim()
            );
            assert!(
                qa_text.contains('4'),
                "{} Q&A did not contain '4': {:?}",
                agent.display_name(),
                qa_text
            );

            // 3. Computer-use tool-call turn
            let cu_req = LlmRequest::new(
                qa_model.clone(),
                vec![
                    LlmMessage::system(planner_system),
                    LlmMessage::user(
                        "Goal: Open Calculator\nFrontmost app: Finder\nWindow: Desktop\nVisible controls: [Menu: Apple, Menu: Finder, Button: Desktop]\nHistory: None\nReply with the next JSON action.",
                    ),
                ],
            );
            let (cu_text, cu_ms) = run_chat(&client, &cu_req).await;
            let parsed = extract_json_object(&cu_text).unwrap_or_else(|e| {
                panic!(
                    "{} computer-use reply was not valid JSON ({e}): {:?}",
                    agent.display_name(),
                    cu_text
                )
            });
            let status_field = parsed.get("status").and_then(Value::as_str).unwrap_or("");
            let steps = parsed.get("steps").and_then(Value::as_array);
            println!(
                "  [3/4 TOOL-CALL] {}ms | status={:?} | json={}",
                cu_ms, status_field, parsed
            );
            assert_eq!(
                status_field,
                "steps",
                "{} expected status='steps', got: {}",
                agent.display_name(),
                parsed
            );
            assert!(
                steps.is_some_and(|s| !s.is_empty()),
                "{} expected non-empty steps array, got: {}",
                agent.display_name(),
                parsed
            );

            // 4. Explicit non-default model selection test
            let explicit_model = match agent {
                AcpAgentKind::ClaudeCode => "claude-sonnet-5-6".to_string(),
                AcpAgentKind::Codex => "gpt-6.2-sol".to_string(),
                AcpAgentKind::Antigravity => "gemini-4-neon-low".to_string(),
                AcpAgentKind::OpenCode => "opencode-go/deepseek-v4.1-flash".to_string(),
            };
            let sw_req = LlmRequest::new(
                explicit_model.clone(),
                vec![LlmMessage::user(
                    "Reply with only the number: what is 3 + 3?",
                )],
            );
            let (sw_text, sw_ms) = run_chat(&client, &sw_req).await;
            println!(
                "  [4/4 MODEL-SWITCH] model={} | {}ms | reply={:?}",
                explicit_model,
                sw_ms,
                sw_text.trim()
            );
            assert!(
                sw_text.contains('6'),
                "{} explicit model {} reply did not contain '6': {:?}",
                agent.display_name(),
                explicit_model,
                sw_text
            );
        }

        AcpSessionPool::global().close_all().await;
    }

    #[test]
    fn model_id_validation_blocks_cli_flag_injection() {
        for bad in [
            "",
            "-p",
            "--dangerously-skip-permissions",
            "--model=foo",
            "claude sonnet",
            "claude\nsonnet",
            "claude;rm",
            "claude\0null",
        ] {
            assert!(!is_valid_model_id(bad), "should reject model id {bad:?}");
            assert!(
                AcpAgentKind::ClaudeCode
                    .resolve_model_override(bad)
                    .is_none(),
                "resolve_model_override should reject {bad:?}"
            );
        }

        let long = "a".repeat(MAX_MODEL_ID_BYTES + 1);
        assert!(!is_valid_model_id(&long));

        for good in [
            "claude-sonnet-5-6",
            "gpt-6.3-astra",
            "opencode-go/deepseek-v4.1-flash",
            "openrouter/anthropic/claude-3.5-sonnet:beta",
            "gemini-4-neon@2026+exp",
        ] {
            assert!(is_valid_model_id(good), "should accept model id {good:?}");
        }

        let spec = AcpLaunchSpec {
            agent: AcpAgentKind::ClaudeCode,
            transport: AcpTransportKind::ClaudeStreamJson,
            executable: PathBuf::from("/usr/bin/claude"),
            arguments: launch_arguments_for(
                AcpAgentKind::ClaudeCode,
                AcpTransportKind::ClaudeStreamJson,
            ),
            model: None,
        }
        .with_model(Some("--dangerously-skip-permissions"));
        assert!(spec.model.is_none());
        assert!(!spec.arguments.iter().any(|a| a == "--model"));
        assert!(
            !spec
                .arguments
                .iter()
                .any(|a| a == "--dangerously-skip-permissions")
        );

        // Direct construction with a malicious --model value is also rejected by validate_launch_spec.
        let tampered = AcpLaunchSpec {
            agent: AcpAgentKind::ClaudeCode,
            transport: AcpTransportKind::ClaudeCliPrint,
            executable: PathBuf::from("/usr/bin/claude"),
            arguments: vec!["--model".into(), "--dangerously-skip-permissions".into()],
            model: None,
        };
        assert!(validate_launch_spec(&tampered).is_err());

        // Discovered catalogs filter out flag-injecting model IDs.
        let raw_catalog = json!({
            "models": {
                "currentModelId": "--evil",
                "availableModels": [
                    { "modelId": "--evil", "name": "Evil" },
                    { "modelId": "claude-sonnet-5-6", "name": "Sonnet" }
                ]
            }
        });
        let (catalog, _, _) = parse_acp_models_from_session_new(&raw_catalog);
        assert_eq!(catalog.models.len(), 1);
        assert_eq!(catalog.models[0].id, "claude-sonnet-5-6");
        assert!(catalog.current_model_id.is_none());
    }

    #[tokio::test]
    async fn bounded_async_line_reader_discards_overlong_lines_without_oom() {
        let mut payload = vec![b'x'; 200];
        payload.push(b'\n');
        payload.extend_from_slice(b"{\"ok\":true}\n");
        let mut reader = BufReader::new(std::io::Cursor::new(payload));

        let first = read_bounded_line_async(&mut reader, 64).await.unwrap();
        assert!(matches!(first, AsyncLineRead::TooLong));

        let second = read_bounded_line_async(&mut reader, 64).await.unwrap();
        match second {
            AsyncLineRead::Line(bytes) => assert_eq!(bytes, b"{\"ok\":true}\n"),
            _ => panic!("expected aligned second line"),
        }

        let eof = read_bounded_line_async(&mut reader, 64).await.unwrap();
        assert!(matches!(eof, AsyncLineRead::Eof));
    }

    #[test]
    fn redact_sensitive_tokens_strips_api_keys_and_bearer_tokens() {
        let sample = "Auth failed: Bearer eyJhbGciOiJIUzI1NiJ9.secret.sig key=sk-ant-api03-1234567890abcdef api_key=my_secret_value";
        let redacted = last_non_empty_line(sample);
        assert!(!redacted.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(!redacted.contains("sk-ant-api03-1234567890abcdef"));
        assert!(!redacted.contains("my_secret_value"));
        assert!(redacted.contains("[REDACTED]"));
    }

    #[test]
    fn stale_cross_agent_acp_model_ids_resolve_to_agent_default() {
        for agent in AcpAgentKind::ALL {
            for stale in [
                "acp/codex",
                "acp/claude-code",
                "acp/antigravity",
                "acp/opencode",
                "ACP/default",
                "",
            ] {
                assert!(
                    agent.is_default_model_id(stale),
                    "{agent:?} should treat {stale:?} as default"
                );
                assert_eq!(
                    agent.resolve_model_override(stale),
                    None,
                    "{agent:?} must not pass stale {stale:?} as literal model override"
                );
            }
            assert_eq!(
                agent.resolve_model_override("gpt-5.3-codex"),
                Some("gpt-5.3-codex")
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_app_server_sends_images_and_low_effort() {
        if !python3_available() {
            return;
        }
        let dir = TempDirGuard::new("codex-vision");
        let script = r#"#!/usr/bin/env python3
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    rid = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        sys.stdout.write(json.dumps({"id": rid, "result": {"userAgent": "codex/0.180.0"}}) + "\n")
    elif method == "account/read":
        sys.stdout.write(json.dumps({"id": rid, "result": {"account": {"email": "test@example.com"}}}) + "\n")
    elif method == "thread/start":
        sys.stdout.write(json.dumps({"id": rid, "result": {"thread": {"id": "thr-vision"}}}) + "\n")
    elif method == "turn/start":
        items = params.get("input") or []
        effort = params.get("effort")
        img_urls = [it.get("url", "") for it in items if it.get("type") == "image"]
        sys.stdout.write(json.dumps({"id": rid, "result": {"turn": {"id": "turn-1"}}}) + "\n")
        reply = json.dumps({"img_count": len(img_urls), "has_data_url": any(u.startswith("data:image/png;base64,") for u in img_urls), "effort": effort})
        sys.stdout.write(json.dumps({"method": "item/agentMessage/delta", "params": {"delta": reply}}) + "\n")
        sys.stdout.write(json.dumps({"method": "turn/completed", "params": {"turn": {"status": "completed"}}}) + "\n")
    sys.stdout.flush()
"#;
        let bin = write_executable(&dir.path, "mock-codex-vision", script);
        let spec = AcpLaunchSpec {
            agent: AcpAgentKind::Codex,
            transport: AcpTransportKind::CodexAppServer,
            executable: bin,
            arguments: Vec::new(),
            model: None,
        };
        let mut session = AcpSession::connect(spec, Some(dir.path.clone()))
            .await
            .unwrap();
        assert!(session.capabilities().accepts_images);

        let img = ImageAttachment {
            media_type: "image/png".to_string(),
            base64_data: "AAAA".to_string(),
        };
        let out = session
            .prompt(
                AcpPromptInput {
                    text: "Describe".to_string(),
                    images: vec![img],
                },
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        let parsed: Value = serde_json::from_str(&out.text).unwrap();
        assert_eq!(parsed["img_count"], 1);
        assert_eq!(parsed["has_data_url"], true);
        assert_eq!(parsed["effort"], "low");
        session.close().await;
    }
}
