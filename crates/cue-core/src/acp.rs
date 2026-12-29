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

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::Mutex as AsyncMutex;
use tokio::time::timeout;
use tracing::{debug, warn};

#[cfg(unix)]
use crate::config::resolve_env_var;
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
    /// Fallback for `claude` CLI without `claude-agent-acp` (`claude -p --output-format json`).
    ClaudeCliPrint,
}

/// Concrete executable + arguments + protocol used to launch an ACP agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcpLaunchSpec {
    pub agent: AcpAgentKind,
    pub transport: AcpTransportKind,
    pub executable: PathBuf,
    pub arguments: Vec<String>,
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
                transport: AcpTransportKind::ClaudeCliPrint,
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
        (AcpAgentKind::ClaudeCode, AcpTransportKind::ClaudeCliPrint) => vec![
            "-p".to_string(),
            "--output-format".to_string(),
            "json".to_string(),
            "--no-session-persistence".to_string(),
            "--tools".to_string(),
            String::new(),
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

/// Resolves a concrete [`AcpLaunchSpec`] for `agent` if installed.
pub fn resolve_launch_spec(agent: AcpAgentKind) -> Option<AcpLaunchSpec> {
    discover_agent(agent).launch_spec()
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

fn last_non_empty_line(text: &str) -> String {
    text.lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("")
        .chars()
        .take(240)
        .collect()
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

impl LiveProcess {
    fn spawn(spec: &AcpLaunchSpec, cwd: &Path) -> Result<Self, AcpError> {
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
        if let Some(stderr) = stderr {
            let tail = Arc::clone(&stderr_tail);
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr);
                let mut line = String::new();
                while let Ok(n) = reader.read_line(&mut line).await {
                    if n == 0 {
                        break;
                    }
                    append_stderr_tail(&tail, &line);
                    line.clear();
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
            let mut raw = Vec::new();
            let n = self.stdout.read_until(b'\n', &mut raw).await?;
            if n == 0 {
                return Ok(None);
            }
            if raw.len() > MAX_RPC_LINE_BYTES {
                warn!(agent, bytes = raw.len(), "Dropping oversized JSON-RPC line");
                continue;
            }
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
            AcpTransportKind::ClaudeCliPrint => Ok(Self {
                capabilities: AcpCapabilities {
                    agent_name: spec.agent.display_name().to_string(),
                    agent_version: None,
                    accepts_images: false,
                    accepts_embedded_context: false,
                },
                session_id: "claude-cli-print".to_string(),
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

        Ok(Self {
            spec,
            cwd,
            capabilities,
            session_id,
            process: Some(proc),
            request_timeout,
        })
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
                        let message = err
                            .get("message")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown JSON-RPC error")
                            .to_string();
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
        proc.write_json(&json!({
            "id": thread_req_id,
            "method": "thread/start",
            "params": {
                "approvalPolicy": "on-request",
                "sandbox": "read-only",
                "ephemeral": true,
                "cwd": cwd.to_string_lossy()
            }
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
                accepts_images: false,
                accepts_embedded_context: false,
            },
            session_id: thread_id,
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

        let req_id = proc.alloc_id();
        proc.write_json(&json!({
            "id": req_id,
            "method": "turn/start",
            "params": {
                "threadId": thread_id,
                "input": [{
                    "type": "text",
                    "text": input.text,
                    "text_elements": []
                }]
            }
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
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(input.text.as_bytes()).await?;
            stdin.shutdown().await?;
        }

        let output = timeout(turn_timeout, child.wait_with_output())
            .await
            .map_err(|_| AcpError::Timeout {
                agent: agent_name,
                stage: "claude -p",
                timeout_ms: turn_timeout.as_millis(),
            })??;

        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();

        if !output.status.success() {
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
                    format!("exited with status {}", output.status)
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
// High-level reusable warm AcpClient
// ---------------------------------------------------------------------------

/// High-level ACP client that manages a warm reusable [`AcpSession`] across turns.
#[derive(Clone)]
pub struct AcpClient {
    spec: AcpLaunchSpec,
    cwd: Option<PathBuf>,
    session: Arc<AsyncMutex<Option<AcpSession>>>,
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
    /// Creates an [`AcpClient`] by discovering the installed binary for `agent`.
    pub fn for_agent(agent: AcpAgentKind) -> Result<Self, AcpError> {
        let spec = resolve_launch_spec(agent).ok_or_else(|| AcpError::NotInstalled {
            agent: agent.display_name(),
            hint: agent.install_hint(),
        })?;
        Ok(Self::from_launch_spec(spec))
    }

    /// Creates an [`AcpClient`] from an explicit [`AcpLaunchSpec`].
    pub fn from_launch_spec(spec: AcpLaunchSpec) -> Self {
        Self {
            spec,
            cwd: None,
            session: Arc::new(AsyncMutex::new(None)),
        }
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

    /// Formats `LlmMessage`s into an [`AcpPromptInput`] and runs a turn on the warm session.
    pub async fn prompt_messages(
        &self,
        messages: &[LlmMessage],
        turn_timeout: Duration,
    ) -> Result<AcpPromptOutput, AcpError> {
        let input = format_messages_for_acp(messages);
        let mut guard = self.session.lock().await;

        let needs_connect = match guard.as_mut() {
            Some(sess) => !sess.is_alive(),
            None => true,
        };
        if needs_connect {
            let sess = AcpSession::connect(self.spec.clone(), self.cwd.clone()).await?;
            *guard = Some(sess);
        }

        let sess = guard.as_mut().expect("session initialized above");
        match sess.prompt(input, turn_timeout).await {
            Ok(out) => Ok(out),
            Err(err) => {
                // Drop broken session so next turn reconnects cleanly.
                if matches!(err, AcpError::Closed { .. } | AcpError::Timeout { .. })
                    && let Some(mut dead) = guard.take()
                {
                    dead.close().await;
                }
                Err(err)
            }
        }
    }

    /// Closes any warm session and terminates its child process.
    pub async fn close(&self) {
        if let Some(mut sess) = self.session.lock().await.take() {
            sess.close().await;
        }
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
        assert_eq!(claude.transport, Some(AcpTransportKind::ClaudeCliPrint));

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
            let client = AcpClient::for_agent(status.agent).expect("launch spec");
            match client
                .prompt_messages(
                    &[LlmMessage::user(
                        "What is 2 + 2? Reply with just the number.",
                    )],
                    Duration::from_secs(30),
                )
                .await
            {
                Ok(out) => {
                    println!(
                        "[PASS] {} replied: {:?}",
                        status.agent.display_name(),
                        out.text.trim()
                    );
                    assert!(
                        out.text.contains('4'),
                        "{} reply did not contain 4: {:?}",
                        status.agent.display_name(),
                        out.text
                    );
                }
                Err(err) => {
                    println!(
                        "[NOTE] {} returned error (e.g. not signed in or model unavailable): {err}",
                        status.agent.display_name()
                    );
                }
            }
            client.close().await;
        }
    }
}
