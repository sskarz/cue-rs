//! Pure-Rust view-model state and transitions for the Aere Cue Scribble GPUI application.
//!
//! Kept independent of GPUI window handles so all transitions can be thoroughly unit-tested
//! with `cargo test -p cue-gpui`.

use std::cell::Cell;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use cue_audio::parakeet::ParakeetModelChoice;
use cue_audio::tts::{CueVoiceChoice, ReplyVoiceSpeed};
use cue_core::{
    AcpAgentKind, AcpDetectionStatus, ActionKind, ActionStep, AppSettings, ConfigStore, CuePose,
    ReleaseInfo, SafetyDecision, SafetyGate, SafetyOutboundContext, SafetyRisk, ThemeMode,
    UpdateCenter, UpdatePhase, UpdateSnapshot, discover_agent, discover_all_agents,
};
use serde::{Deserialize, Serialize};

use crate::motion::{CueAnimation, TransitionProgress};
use crate::runtime::{LocalSttStatus, PersistedEffort, UiPreferences};

/// File name of the tiny first-run marker persisted next to `ConfigStore::default_settings_path()`.
pub const ONBOARDING_MARKER_FILE: &str = "onboarding_completed";

/// Transient error banners and toasts auto-dismiss after 5.5 seconds so an error never lingers
/// permanently on screen.
pub const ERROR_AUTO_DISMISS_AFTER: Duration = Duration::from_millis(5_500);

/// Returns the `onboarding_completed` marker path in the same directory as `settings.json`.
pub fn onboarding_marker_path() -> Option<PathBuf> {
    ConfigStore::default_settings_path()
        .ok()
        .map(|settings_path| settings_path.with_file_name(ONBOARDING_MARKER_FILE))
}

/// Returns `true` when first-run onboarding has already been completed on this machine.
pub fn onboarding_completed_on_disk() -> bool {
    onboarding_marker_path().is_some_and(|path| path.is_file())
}

/// Persists the `onboarding_completed` marker file. Returns `true` when the file was written.
pub fn persist_onboarding_completed() -> bool {
    let Some(path) = onboarding_marker_path() else {
        return false;
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(path, "completed\n").is_ok()
}

/// Status of the OS-global hotkey listener (`Option+Space` / double-`Esc`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum HotkeyStatus {
    /// Listener has not been started yet.
    #[default]
    Unknown,
    /// Event tap is live and delivering global shortcuts.
    Active,
    /// The OS refused to create the event tap (usually a missing permission).
    Unavailable(String),
}

impl HotkeyStatus {
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Active)
    }

    pub fn unavailable_reason(&self) -> Option<&str> {
        match self {
            Self::Unavailable(reason) => Some(reason.as_str()),
            _ => None,
        }
    }

    /// Short badge label shown in Settings → Voice & Audio.
    pub fn badge_label(&self) -> &'static str {
        match self {
            Self::Unknown => "Starting…",
            Self::Active => "Active",
            Self::Unavailable(_) => "Permission needed",
        }
    }
}

/// Which text input field currently has keyboard focus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputField {
    HudPrompt,
    SettingsApiKey,
}

/// Top-level workspace view inside the Scribble GPUI window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppView {
    Hud,
    ConfirmCard,
    Settings,
    Onboarding,
}

impl AppView {
    pub const ALL: [Self; 4] = [
        Self::Hud,
        Self::ConfirmCard,
        Self::Settings,
        Self::Onboarding,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Hud => "Scribble HUD",
            Self::ConfirmCard => "Confirm Card",
            Self::Settings => "Settings",
            Self::Onboarding => "Onboarding",
        }
    }

    pub const fn shortcut_hint(self) -> &'static str {
        match self {
            Self::Hud => "⌘1",
            Self::ConfirmCard => "⌘2",
            Self::Settings => "⌘3",
            Self::Onboarding => "⌘4",
        }
    }
}

/// Sub-tabs inside the Scribble Settings view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsTab {
    PrivacyAndSafety,
    General,
    VoiceAndAudio,
    McpAndShortcuts,
}

impl SettingsTab {
    pub const ALL: [Self; 4] = [
        Self::PrivacyAndSafety,
        Self::General,
        Self::VoiceAndAudio,
        Self::McpAndShortcuts,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::PrivacyAndSafety => "Privacy & Safety",
            Self::General => "General",
            Self::VoiceAndAudio => "Voice & Audio",
            Self::McpAndShortcuts => "MCP & Shortcuts",
        }
    }
}

/// How hard the model thinks before acting, 1:1 with Swift's `SimpleEffortLevel`:
/// `Fast` | `Balanced` | `Thorough`, with the same display names and captions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EffortLevel {
    Fast,
    Balanced,
    Thorough,
}

impl EffortLevel {
    /// The three effort levels in left-to-right order.
    pub const ALL: [EffortLevel; 3] = [
        EffortLevel::Fast,
        EffortLevel::Balanced,
        EffortLevel::Thorough,
    ];

    /// The level everyone starts on (`SimpleEffortLevel.standard`).
    pub const STANDARD: EffortLevel = EffortLevel::Balanced;

    /// Button label (`Fast` / `Balanced` / `Thorough`).
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fast => "Fast",
            Self::Balanced => "Balanced",
            Self::Thorough => "Thorough",
        }
    }

    /// Caption shown beneath the three segmented pills, copied 1:1 from Swift.
    pub const fn detail(self) -> &'static str {
        match self {
            Self::Fast => "Acts right away. Thinks first only when you ask for a lot at once.",
            Self::Balanced => "Thinks a little before every step.",
            Self::Thorough => {
                "Thinks carefully before every step. Best for hard tasks, but slower and costs more."
            }
        }
    }

    /// Stable seed suffix used by the Scribble button style (`menubar.effort.<label>`).
    pub const fn seed_key(self) -> &'static str {
        match self {
            Self::Fast => "menubar.effort.Fast",
            Self::Balanced => "menubar.effort.Balanced",
            Self::Thorough => "menubar.effort.Thorough",
        }
    }

    /// Moves left (`-1`) or right (`+1`), stopping at the ends (`stepped(by:)`).
    pub fn stepped(self, step: i32) -> Self {
        let index = Self::ALL
            .iter()
            .position(|level| *level == self)
            .unwrap_or(0) as i32;
        let next = (index + step).clamp(0, Self::ALL.len() as i32 - 1) as usize;
        Self::ALL[next]
    }
}

impl Default for EffortLevel {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// Deep-link destinations the menu bar popover can ask the Settings window to open on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SettingsDestination {
    /// The Settings root (current / General page).
    General,
    /// Settings -> Model & Keys (model row in the popover).
    ModelKeys,
    /// Settings -> Activity (Activity row in the popover).
    Activity,
    /// Settings -> Voice & Keys (clicking a voice error in the HUD).
    Voice,
    /// Settings -> Safety & Permissions (clicking a mic/speech permission error in the HUD).
    Safety,
}

/// Three-step Scribble onboarding flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnboardingStep {
    Welcome,
    PermissionsAndApi,
    Ready,
}

impl OnboardingStep {
    pub const ALL: [Self; 3] = [Self::Welcome, Self::PermissionsAndApi, Self::Ready];

    pub const fn index(self) -> usize {
        match self {
            Self::Welcome => 0,
            Self::PermissionsAndApi => 1,
            Self::Ready => 2,
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::Welcome => "Welcome to Aere Cue",
            Self::PermissionsAndApi => "Permissions & API Key",
            Self::Ready => "Ready to Scribble",
        }
    }
}

/// Built-in interactive SafetyGate demo scenarios.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemoAction {
    NormalRiskyShell,
    StripePlaceOrder,
    StripePayButton,
    KeychainHardBlock,
}

impl DemoAction {
    pub const ALL: [Self; 4] = [
        Self::NormalRiskyShell,
        Self::StripePlaceOrder,
        Self::StripePayButton,
        Self::KeychainHardBlock,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::NormalRiskyShell => "Run Shell (`ls -la`)",
            Self::StripePlaceOrder => "Place order (checkout.stripe.com)",
            Self::StripePayButton => "Click \"Pay $49.99\"",
            Self::KeychainHardBlock => "Read Keychain (Hard Block)",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::NormalRiskyShell => "Test Normal Risky Action",
            Self::StripePlaceOrder => "Test Checkout (\"Place order\")",
            Self::StripePayButton => "Test Pay Button",
            Self::KeychainHardBlock => "Test Hard Block",
        }
    }

    /// Evaluates this scenario through the real `cue_core::SafetyGate`.
    pub fn evaluate(self, settings: &AppSettings) -> SafetyDecision {
        match self {
            Self::NormalRiskyShell => {
                let step = ActionStep::new(ActionKind::RunShell, "ls -la");
                SafetyGate::evaluate_decision(&step, &SafetyOutboundContext::default(), settings)
            }
            Self::StripePlaceOrder => {
                let step =
                    ActionStep::new(ActionKind::Click, "Place order").with_label("Place order");
                let ctx = SafetyOutboundContext {
                    frontmost_app: "Aere Browser".into(),
                    window_title: "Checkout: Stripe".into(),
                    page_host: "checkout.stripe.com".into(),
                    page_url: "https://checkout.stripe.com/c/pay/cs_live_demo".into(),
                    dialog_text: None,
                };
                SafetyGate::evaluate_decision(&step, &ctx, settings)
            }
            Self::StripePayButton => {
                let step = ActionStep::new(ActionKind::Click, "Pay $49.99");
                let ctx = SafetyOutboundContext {
                    frontmost_app: "Aere Browser".into(),
                    window_title: "Order Summary: Checkout".into(),
                    page_host: "checkout.stripe.com".into(),
                    page_url: "https://checkout.stripe.com/c/pay/cs_live_4999".into(),
                    dialog_text: None,
                };
                SafetyGate::evaluate_decision(&step, &ctx, settings)
            }
            Self::KeychainHardBlock => {
                let step = ActionStep::new(
                    ActionKind::RunShell,
                    "security find-generic-password -ga wifi",
                );
                SafetyGate::evaluate_decision(&step, &SafetyOutboundContext::default(), settings)
            }
        }
    }
}

/// Model provider presets for the General settings panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelProvider {
    OpenRouter,
    Anthropic,
    OpenAi,
    Google,
    LocalOllama,
    ClaudeCode,
    Codex,
    Antigravity,
    OpenCode,
}

impl ModelProvider {
    /// API / local provider tabs shown in Cue's primary row, in Swift's onboarding / settings order.
    pub const ALL: [Self; 4] = [
        Self::OpenRouter,
        Self::Anthropic,
        Self::OpenAi,
        Self::LocalOllama,
    ];

    /// Subscription CLI agents powered by Agent Client Protocol (ACP) — no API key required.
    pub const ACP_PROVIDERS: [Self; 4] = [
        Self::ClaudeCode,
        Self::Codex,
        Self::Antigravity,
        Self::OpenCode,
    ];

    /// All providers selectable in Settings and Onboarding (API/local + ACP subscription agents).
    pub const ALL_WITH_ACP: [Self; 8] = [
        Self::OpenRouter,
        Self::Anthropic,
        Self::OpenAi,
        Self::LocalOllama,
        Self::ClaudeCode,
        Self::Codex,
        Self::Antigravity,
        Self::OpenCode,
    ];

    /// Returns `true` when this provider runs via a local ACP subscription CLI agent.
    pub const fn is_acp(self) -> bool {
        self.acp_agent().is_some()
    }

    /// Returns the corresponding [`AcpAgentKind`] for ACP subscription providers.
    pub const fn acp_agent(self) -> Option<AcpAgentKind> {
        match self {
            Self::ClaudeCode => Some(AcpAgentKind::ClaudeCode),
            Self::Codex => Some(AcpAgentKind::Codex),
            Self::Antigravity => Some(AcpAgentKind::Antigravity),
            Self::OpenCode => Some(AcpAgentKind::OpenCode),
            _ => None,
        }
    }

    /// Converts an [`AcpAgentKind`] to its UI [`ModelProvider`] variant.
    pub const fn from_acp_agent(agent: AcpAgentKind) -> Self {
        match agent {
            AcpAgentKind::ClaudeCode => Self::ClaudeCode,
            AcpAgentKind::Codex => Self::Codex,
            AcpAgentKind::Antigravity => Self::Antigravity,
            AcpAgentKind::OpenCode => Self::OpenCode,
        }
    }

    /// Returns `true` when this provider requires an API key in Keychain or environment.
    pub const fn requires_api_key(self) -> bool {
        !matches!(
            self,
            Self::LocalOllama | Self::ClaudeCode | Self::Codex | Self::Antigravity | Self::OpenCode
        )
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::OpenRouter => "OpenRouter",
            Self::Anthropic => "Anthropic",
            Self::OpenAi => "OpenAI",
            Self::Google => "Google Gemini",
            Self::LocalOllama => "Local (Ollama)",
            Self::ClaudeCode => "Claude Code",
            Self::Codex => "Codex",
            Self::Antigravity => "Antigravity",
            Self::OpenCode => "OpenCode",
        }
    }

    pub const fn models(self) -> &'static [&'static str] {
        match self {
            Self::OpenRouter => &[
                "deepseek/deepseek-v4.1-flash-1214",
                "anthropic/claude-sonnet-5.6",
                "anthropic/claude-opus-5.6",
                "openai/gpt-6.3-astra",
                "google/gemini-4-neon",
            ],
            Self::Anthropic => &["claude-sonnet-5-6", "claude-opus-5-6", "claude-haiku-5-5"],
            Self::OpenAi => &["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra"],
            Self::Google => &["gemini-4-neon", "gemini-4-carbon", "gemini-4-argon"],
            Self::LocalOllama => &["qwen3.6-vl:8b", "qwen2.5-vl:7b", "llama3.2-vision:11b"],
            Self::ClaudeCode => &[
                "acp/claude-code",
                "claude-opus-5-6",
                "claude-sonnet-5-6",
                "claude-haiku-5-5",
            ],
            Self::Codex => &["acp/codex", "gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.2-astra"],
            Self::Antigravity => &[
                "acp/antigravity",
                "gemini-4-neon-high",
                "gemini-4-neon-medium",
                "gemini-4-carbon-medium",
                "claude-opus-5-5-high",
            ],
            Self::OpenCode => &[
                "acp/opencode",
                "opencode-go/claude-haiku-5-5",
                "opencode-go/deepseek-v4.1-flash",
                "opencode-go/gpt-6-luna",
            ],
        }
    }
}

/// Origin of an active SafetyGate confirmation or hard-block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuardSource {
    Demo(DemoAction),
    LiveTask { request_id: u64, label: String },
}

/// Active SafetyGate confirmation or hard-block awaiting user action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingGuard {
    pub source: GuardSource,
    pub risk: SafetyRisk,
}

impl PendingGuard {
    pub fn label(&self) -> String {
        match &self.source {
            GuardSource::Demo(action) => action.label().to_string(),
            GuardSource::LiveTask { label, .. } => label.clone(),
        }
    }

    pub fn live_request_id(&self) -> Option<u64> {
        match &self.source {
            GuardSource::Demo(_) => None,
            GuardSource::LiveTask { request_id, .. } => Some(*request_id),
        }
    }
}

/// Recorded state entry enabling Undo in the HUD.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionHistoryEntry {
    pub description: String,
    pub previous_pose: CuePose,
}

/// Installed Cue version (marketing version from `Cargo.toml`).
pub const CURRENT_APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Human-readable status badge label for the updater phase (Settings → Updates / About).
pub fn update_badge_label(snapshot: &UpdateSnapshot) -> String {
    match &snapshot.phase {
        UpdatePhase::Idle => format!("v{CURRENT_APP_VERSION}"),
        UpdatePhase::Checking => "Checking…".to_string(),
        UpdatePhase::UpToDate { .. } => format!("Up to date (v{CURRENT_APP_VERSION})"),
        UpdatePhase::Available { release } => format!("Update available: {}", release.tag_name),
        UpdatePhase::Downloading { progress, .. } => match progress {
            Some(fraction) => format!("Downloading {}%", percent_label(*fraction)),
            None => "Downloading…".to_string(),
        },
        UpdatePhase::Verifying { .. } => "Verifying…".to_string(),
        UpdatePhase::ReadyToInstall { release, .. } => {
            format!("Ready to install: {}", release.tag_name)
        }
        UpdatePhase::Installing => "Installing…".to_string(),
        UpdatePhase::Error(_) => "Update failed".to_string(),
    }
}

/// Rounds a `0.0..=1.0` fraction to a whole percentage (`0..=100`).
pub fn percent_label(fraction: f32) -> u32 {
    if !fraction.is_finite() {
        return 0;
    }
    (fraction.clamp(0.0, 1.0) * 100.0).round() as u32
}

/// One day's estimated model spend in the privacy-safe rolling ledger (no prompts or
/// transcripts are stored — only the UTC day index, USD total, and event count).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UsageBucket {
    /// Days since the Unix epoch (UTC).
    pub day: i64,
    /// Estimated USD spent on model calls that day.
    pub cost_usd: f64,
    /// Number of usage events recorded that day.
    pub events: u32,
}

/// Pure rolling 30-day spend ledger, matching Swift's `RollingUsageLedger` semantics:
/// buckets older than the 30-day window (today − 29 … today inclusive) are pruned.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RollingUsageLedger {
    buckets: Vec<UsageBucket>,
}

impl RollingUsageLedger {
    /// Records one usage event on UTC day `day`. Non-finite or negative costs clamp to `0.0`.
    pub fn record(&mut self, day: i64, cost_usd: f64) {
        self.record_with_tokens(day, cost_usd, 0);
    }

    /// Records one usage event with explicit token totals (kept for callers that parse
    /// `Tokens: N input, M output` runtime logs; zero tokens is valid).
    pub fn record_with_tokens(&mut self, day: i64, cost_usd: f64, _tokens: u64) {
        let cost = if cost_usd.is_finite() && cost_usd > 0.0 {
            cost_usd
        } else {
            0.0
        };
        if let Some(bucket) = self.buckets.iter_mut().find(|bucket| bucket.day == day) {
            bucket.cost_usd += cost;
            bucket.events = bucket.events.saturating_add(1);
        } else {
            self.buckets.push(UsageBucket {
                day,
                cost_usd: cost,
                events: 1,
            });
            self.buckets.sort_by_key(|bucket| bucket.day);
        }
        self.prune(day, 30);
    }

    /// Drops buckets outside the inclusive `[today - (days - 1), today]` window.
    pub fn prune(&mut self, today: i64, days: i64) {
        let days = days.max(1);
        let cutoff = today.saturating_sub(days - 1);
        self.buckets
            .retain(|bucket| bucket.day >= cutoff && bucket.day <= today);
    }

    /// Aggregates `(total_usd, total_events)` for the inclusive last `days` days ending `today`.
    pub fn aggregate_last_days(&self, today: i64, days: i64) -> (f64, u32) {
        let days = days.max(1);
        let cutoff = today.saturating_sub(days - 1);
        let mut total_usd = 0.0_f64;
        let mut events = 0_u32;
        for bucket in &self.buckets {
            if bucket.day >= cutoff && bucket.day <= today {
                total_usd += bucket.cost_usd;
                events = events.saturating_add(bucket.events);
            }
        }
        (total_usd, events)
    }

    /// The buckets currently stored, oldest first.
    pub fn buckets(&self) -> &[UsageBucket] {
        &self.buckets
    }
}

/// Current UTC day index (days since the Unix epoch).
pub fn current_utc_day_index() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| (duration.as_secs() / 86_400) as i64)
        .unwrap_or(0)
}

/// Parses the runtime's `Estimated model cost: $0.010000` log line (the per-task cost emitted
/// when a task finishes) into USD.
pub fn parse_estimated_model_cost(message: &str) -> Option<f64> {
    let rest = message.trim().strip_prefix("Estimated model cost:")?.trim();
    let digits = rest.strip_prefix('$')?;
    digits
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite() && *value >= 0.0)
}

/// Formats USD like Swift's `MenuBarPanelContent.dollars(_:)`: `"$0.62"`, `"$0.00"`, or
/// `"<$0.01"` for tiny non-zero amounts.
pub fn format_dollars(usd: f64) -> String {
    if !usd.is_finite() || usd <= 0.0 {
        return "$0.00".to_string();
    }
    if usd < 0.005 {
        return "<$0.01".to_string();
    }
    format!("${usd:.2}")
}

/// Readable model name from a model ID, ported 1:1 from Swift
/// `MenuBarPanelContent.displayName(forModelID:)`:
/// `"deepseek/deepseek-v4.1-flash-1214"` → `"Deepseek V4.1 Flash 1214"`.
pub fn display_model_name(raw: &str) -> String {
    let mut id = raw.trim();
    if id.starts_with("acp/") {
        return "Agent default".to_string();
    }
    if let Some(slash) = id.rfind('/') {
        id = &id[slash + 1..];
    }
    if let Some(colon) = id.find(':') {
        id = &id[..colon];
    }
    if id.is_empty() {
        return raw.to_string();
    }
    let tokens: Vec<&str> = id
        .split(['-', '_', ' '])
        .filter(|token| !token.is_empty())
        .collect();
    let mut words: Vec<String> = Vec::new();
    for token in tokens {
        let is_number = token.chars().all(|c| c.is_ascii_digit() || c == '.')
            && token.chars().next().is_some_and(|c| c.is_ascii_digit());
        // Dated snapshots ("20250929") say nothing to a person.
        if token.len() >= 6 && token.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        if let Some(last) = words.last()
            && last == "GPT"
            && token.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            let replaced = format!("GPT-{token}");
            words.pop();
            words.push(replaced);
            continue;
        }
        if is_number
            && let Some(last) = words.last()
            && last.chars().all(|c| c.is_ascii_digit() || c == '.')
            && !last.contains('.')
            && token.len() <= 2
            && last.len() <= 2
        {
            let merged = format!("{last}.{token}");
            words.pop();
            words.push(merged);
            continue;
        }
        let first = token.chars().next().unwrap_or(' ');
        if token.eq_ignore_ascii_case("gpt") {
            words.push("GPT".to_string());
        } else if first.is_ascii_digit() && token.to_ascii_lowercase().ends_with('b') {
            // Parameter counts: "72b" → "72B".
            words.push(token.to_ascii_uppercase());
        } else if first.is_ascii_digit() {
            words.push(token.to_string());
        } else {
            let mut chars = token.chars();
            let head = chars
                .next()
                .map(|c| c.to_ascii_uppercase())
                .unwrap_or_default();
            words.push(format!("{head}{}", chars.as_str()));
        }
    }
    if words.is_empty() {
        raw.to_string()
    } else {
        words.join(" ")
    }
}

/// Complete view-model state for the Scribble GPUI application.
#[derive(Debug, Clone)]
pub struct CueAppState {
    pub settings: AppSettings,
    pub active_view: AppView,
    pub hud_expanded: bool,
    pub status_message: String,
    pub pending_guard: Option<PendingGuard>,
    pub last_decision_summary: Option<String>,
    pub history: Vec<ActionHistoryEntry>,
    pub settings_tab: SettingsTab,
    pub provider: ModelProvider,
    pub selected_model: String,
    pub daily_spending_limit_usd: u32,
    pub wake_word_enabled: bool,
    pub wake_word: String,
    pub push_to_talk_shortcut: String,
    pub tactile_cues_enabled: bool,
    pub parakeet_model: ParakeetModelChoice,
    pub silero_vad_enabled: bool,
    pub reply_voice: CueVoiceChoice,
    pub reply_voice_speed: ReplyVoiceSpeed,
    pub always_on_top_hud: bool,
    pub stt_status: LocalSttStatus,
    /// Full updater snapshot (phase, progress, auto-check preference, last check, celebration).
    pub update: UpdateSnapshot,
    pub prompt_input: String,
    /// Character index (0..=`prompt_input.chars().count()`) of the typing caret in the HUD prompt.
    pub prompt_cursor: usize,
    /// `true` after `Cmd+A` selects the entire HUD prompt text.
    pub prompt_selected_all: bool,
    /// Last character length observed by cursor-aware prompt edits so direct external mutations
    /// (e.g. `prompt_input.push(...)`) automatically keep the caret at the end of the text.
    pub(crate) prompt_last_len: usize,
    pub api_key_input: String,
    pub show_api_key: bool,
    pub api_key_status: Option<String>,
    pub focused_input: Option<InputField>,
    pub task_running: bool,
    pub live_log: Vec<String>,
    pub onboarding_step: OnboardingStep,
    pub perm_screen_recording: bool,
    pub perm_accessibility: bool,
    pub perm_microphone: bool,
    pub api_key_configured: bool,
    pub onboarding_completed: bool,
    /// Whether the ambient floating pill window is currently shown.
    pub hud_visible: bool,
    /// Whether the OS cursor is currently inside the notch / HUD hover zone.
    pub notch_hovered: bool,
    /// `true` when the idle Dynamic Island pill is tucked/retracted flush into the top notch.
    pub hud_retracted: bool,
    /// Timestamp when the pointer entered the tucked notch (80 ms hover dwell before expanding).
    pub(crate) notch_hover_entered_at: Option<Instant>,
    /// Timestamp when the pointer left or active work ended (350 ms hold before retracting).
    pub(crate) notch_collapse_scheduled_at: Option<Instant>,
    /// Whether active work held the HUD expanded on the previous retract tick.
    pub(crate) was_hud_active_expanded: bool,
    /// Push-to-talk / voice-command capture is active (`Option+Space`).
    pub voice_ptt_active: bool,
    /// Set when voice capture took over from an inline typing session, so the drawer
    /// collapses back to the pill when the microphone closes instead of lingering unfocused.
    pub voice_collapse_after_listen: bool,
    /// Background wake-word monitoring (`Cue`) is active.
    pub voice_wake_active: bool,
    /// Live partial transcript while listening.
    pub voice_partial: String,
    /// Most recent voice/microphone error surfaced to the user.
    pub voice_error: Option<String>,
    /// Timestamp when the current transient error (`voice_error` or `CuePose::Error`) was shown,
    /// used to auto-dismiss stale error banners after [`ERROR_AUTO_DISMISS_AFTER`].
    pub(crate) error_shown_at: Option<Instant>,
    /// Global hotkey event-tap status.
    pub hotkey_status: HotkeyStatus,
    /// Selected effort pill in the menu bar popover (`Fast` | `Balanced` | `Thorough`).
    pub effort: EffortLevel,
    /// Tasks completed in the current conversation session.
    pub session_turns: u32,
    /// Whether a fresh session would still remember the previous conversation.
    pub remembers_earlier_conversation: bool,
    /// Rolling 30-day model spend ledger backing the popover's `Activity…` row.
    pub usage_ledger: RollingUsageLedger,
    /// Estimated USD spent during the current session.
    pub session_spend_usd: f64,
    /// Cached cross-platform binary discovery status for ACP subscription agents.
    pub acp_agents: Vec<AcpDetectionStatus>,
}

impl Default for CueAppState {
    fn default() -> Self {
        let provider = ModelProvider::OpenRouter;
        Self {
            settings: AppSettings::default(),
            active_view: AppView::Hud,
            // The ambient pill launches collapsed and expands on demand.
            hud_expanded: false,
            status_message: CuePose::Resting.status_line().to_string(),
            pending_guard: None,
            last_decision_summary: None,
            history: Vec::new(),
            settings_tab: SettingsTab::PrivacyAndSafety,
            provider,
            selected_model: provider.models()[0].to_string(),
            daily_spending_limit_usd: 25,
            wake_word_enabled: true,
            wake_word: "Cue".to_string(),
            push_to_talk_shortcut: "⌥ Space".to_string(),
            tactile_cues_enabled: true,
            parakeet_model: ParakeetModelChoice::EnglishV2,
            silero_vad_enabled: true,
            reply_voice: CueVoiceChoice::System,
            reply_voice_speed: ReplyVoiceSpeed::Normal,
            always_on_top_hud: false,
            stt_status: LocalSttStatus::default(),
            update: UpdateSnapshot::default(),
            prompt_input: String::new(),
            prompt_cursor: 0,
            prompt_selected_all: false,
            prompt_last_len: 0,
            api_key_input: String::new(),
            show_api_key: false,
            api_key_status: None,
            focused_input: None,
            task_running: false,
            live_log: Vec::new(),
            onboarding_step: OnboardingStep::Welcome,
            perm_screen_recording: true,
            perm_accessibility: true,
            perm_microphone: false,
            api_key_configured: false,
            onboarding_completed: false,
            hud_visible: true,
            notch_hovered: false,
            hud_retracted: true,
            notch_hover_entered_at: None,
            notch_collapse_scheduled_at: None,
            was_hud_active_expanded: false,
            voice_ptt_active: false,
            voice_collapse_after_listen: false,
            voice_wake_active: false,
            voice_partial: String::new(),
            voice_error: None,
            error_shown_at: None,
            hotkey_status: HotkeyStatus::Unknown,
            effort: EffortLevel::default(),
            session_turns: 0,
            remembers_earlier_conversation: true,
            usage_ledger: RollingUsageLedger::default(),
            session_spend_usd: 0.0,
            acp_agents: Vec::new(),
        }
    }
}

impl CueAppState {
    pub fn ui_preferences(&self) -> UiPreferences {
        UiPreferences {
            provider: self.provider,
            selected_model: self.selected_model.clone(),
            daily_spending_limit_usd: self.daily_spending_limit_usd,
            wake_word_enabled: self.wake_word_enabled,
            wake_word: self.wake_word.clone(),
            push_to_talk_shortcut: self.push_to_talk_shortcut.clone(),
            tactile_cues_enabled: self.tactile_cues_enabled,
            parakeet_model: self.parakeet_model,
            silero_vad_enabled: self.silero_vad_enabled,
            reply_voice: self.reply_voice,
            reply_voice_speed: self.reply_voice_speed,
            always_on_top_hud: self.always_on_top_hud,
            effort: match self.effort {
                EffortLevel::Fast => PersistedEffort::Fast,
                EffortLevel::Balanced => PersistedEffort::Balanced,
                EffortLevel::Thorough => PersistedEffort::Thorough,
            },
            auto_check_updates: self.update.auto_check_updates,
            last_checked_at: self.update.last_checked_at,
        }
    }

    pub fn set_parakeet_model(&mut self, choice: ParakeetModelChoice) {
        self.parakeet_model = choice;
    }

    pub fn toggle_silero_vad(&mut self) -> bool {
        self.silero_vad_enabled = !self.silero_vad_enabled;
        self.silero_vad_enabled
    }

    pub fn set_reply_voice(&mut self, choice: CueVoiceChoice) {
        self.reply_voice = choice;
    }

    pub fn set_reply_voice_speed(&mut self, speed: ReplyVoiceSpeed) {
        self.reply_voice_speed = speed;
    }

    pub fn apply_loaded_config(
        &mut self,
        settings: AppSettings,
        prefs: UiPreferences,
        api_key_configured: bool,
        has_accessibility: bool,
        stt_status: LocalSttStatus,
    ) {
        self.settings = settings;
        self.provider = prefs.provider;
        self.selected_model = prefs.selected_model;
        self.daily_spending_limit_usd = prefs.daily_spending_limit_usd;
        self.wake_word_enabled = prefs.wake_word_enabled;
        self.wake_word = prefs.wake_word;
        self.push_to_talk_shortcut = prefs.push_to_talk_shortcut;
        self.tactile_cues_enabled = prefs.tactile_cues_enabled;
        self.parakeet_model = prefs.parakeet_model;
        self.silero_vad_enabled = prefs.silero_vad_enabled;
        self.reply_voice = prefs.reply_voice;
        self.reply_voice_speed = prefs.reply_voice_speed;
        self.always_on_top_hud = prefs.always_on_top_hud;
        self.effort = match prefs.effort {
            PersistedEffort::Fast => EffortLevel::Fast,
            PersistedEffort::Balanced => EffortLevel::Balanced,
            PersistedEffort::Thorough => EffortLevel::Thorough,
        };
        self.api_key_configured = api_key_configured;
        self.perm_accessibility = has_accessibility;
        self.stt_status = stt_status;
        self.update.auto_check_updates = prefs.auto_check_updates;
        self.update.last_checked_at = prefs.last_checked_at;
        self.status_message = self.settings.pose.status_line().to_string();
    }

    /// Applies a snapshot pushed by the background updater service.
    pub fn apply_update_snapshot(&mut self, snapshot: UpdateSnapshot) {
        self.update = snapshot;
    }

    /// Status badge shown in Settings → Updates, the About page and the popover banner.
    pub fn update_badge_label(&self) -> String {
        update_badge_label(&self.update)
    }

    /// The release the user can act on now: the current phase's release, or the last one seen
    /// (kept across errors so "Open release page" stays available).
    pub fn update_release(&self) -> Option<&ReleaseInfo> {
        self.update
            .phase
            .release()
            .or(self.update.last_release.as_ref())
    }

    /// Replays a click optimistically on the UI copy of the state machine and returns the
    /// resulting snapshot (the runtime confirms with the authoritative snapshot right after).
    pub fn replay_update_action(&mut self, action: impl FnOnce(&mut UpdateCenter) -> bool) -> bool {
        let mut center = UpdateCenter::from_snapshot(&self.update);
        if action(&mut center) {
            self.update = center.snapshot();
            true
        } else {
            false
        }
    }

    pub fn push_log(&mut self, msg: impl Into<String>) {
        let entry = msg.into();
        self.live_log.push(entry);
        if self.live_log.len() > 20 {
            let drain_count = self.live_log.len() - 20;
            self.live_log.drain(0..drain_count);
        }
    }

    pub fn set_focused_input(&mut self, field: Option<InputField>) {
        if field == Some(InputField::HudPrompt) {
            // Focusing the inline prompt always opens the typing drawer, even from a Done reply
            // whose expanded surface is only implicit — otherwise keystrokes go into a hidden field.
            self.hud_expanded = true;
            self.hud_retracted = false;
            self.notch_collapse_scheduled_at = None;
            let len = self.prompt_input.chars().count();
            self.prompt_cursor = self.effective_prompt_cursor().min(len);
            self.prompt_last_len = len;
        } else {
            self.prompt_selected_all = false;
        }
        self.focused_input = field;
    }

    pub fn paste_into_focused_input(&mut self, text: &str) -> bool {
        match self.focused_input {
            Some(InputField::HudPrompt) => {
                self.insert_prompt_text(text);
                true
            }
            Some(InputField::SettingsApiKey) => {
                let cleaned = text.replace(['\r', '\n'], " ");
                self.api_key_input.push_str(cleaned.trim());
                true
            }
            None => false,
        }
    }

    // -----------------------------------------------------------------------
    // HUD prompt cursor & editing helpers (typing + steering fields)
    // -----------------------------------------------------------------------

    /// Current caret character index in `prompt_input`, safely clamped to `0..=char_len`.
    /// If external code mutated `prompt_input` directly (without calling cursor-aware helpers),
    /// the caret tracks the end of the text automatically.
    pub fn effective_prompt_cursor(&self) -> usize {
        let len = self.prompt_input.chars().count();
        if len != self.prompt_last_len {
            len
        } else {
            self.prompt_cursor.min(len)
        }
    }

    /// Byte index in `prompt_input` corresponding to `effective_prompt_cursor()`.
    fn prompt_cursor_byte_index(&self) -> usize {
        let char_idx = self.effective_prompt_cursor();
        self.prompt_input
            .char_indices()
            .nth(char_idx)
            .map(|(byte_idx, _)| byte_idx)
            .unwrap_or(self.prompt_input.len())
    }

    /// Splits `prompt_input` at the exact caret position into `(before_caret, after_caret)`.
    #[allow(dead_code)] // Consumed by unit tests and single-line callers.
    pub fn prompt_text_parts(&self) -> (&str, &str) {
        let byte_idx = self.prompt_cursor_byte_index();
        self.prompt_input.split_at(byte_idx)
    }

    /// Inserts `text` at the current caret position (replacing all text when `prompt_selected_all`
    /// is set). Normalizes CRLF/CR to `\n` and tabs to spaces so multiline messages wrap cleanly.
    pub fn insert_prompt_text(&mut self, text: &str) {
        let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
        let mut cleaned = String::with_capacity(normalized.len());
        for ch in normalized.chars() {
            if ch == '\t' {
                cleaned.push(' ');
            } else if ch == '\n' || !ch.is_control() {
                cleaned.push(ch);
            }
        }
        if cleaned.is_empty() {
            return;
        }
        if self.prompt_selected_all {
            self.prompt_input.clear();
            self.prompt_cursor = 0;
            self.prompt_last_len = 0;
            self.prompt_selected_all = false;
        }
        let cursor = self.effective_prompt_cursor();
        let byte_idx = self
            .prompt_input
            .char_indices()
            .nth(cursor)
            .map(|(idx, _)| idx)
            .unwrap_or(self.prompt_input.len());
        self.prompt_input.insert_str(byte_idx, &cleaned);
        self.prompt_cursor = cursor + cleaned.chars().count();
        self.prompt_last_len = self.prompt_input.chars().count();
    }

    /// Inserts a newline (`Shift+Enter`) at the current caret position.
    pub fn insert_prompt_newline(&mut self) {
        self.insert_prompt_text("\n");
    }

    /// Deletes the character immediately before the caret (or clears all text when
    /// `prompt_selected_all` is active). Returns `true` if `prompt_input` changed.
    pub fn backspace_prompt(&mut self) -> bool {
        if self.prompt_selected_all {
            let had_text = !self.prompt_input.is_empty();
            self.clear_prompt();
            return had_text;
        }
        let cursor = self.effective_prompt_cursor();
        if cursor == 0 {
            self.prompt_cursor = 0;
            self.prompt_last_len = self.prompt_input.chars().count();
            return false;
        }
        let prev_char_idx = cursor - 1;
        if let Some((start_byte, ch)) = self.prompt_input.char_indices().nth(prev_char_idx) {
            self.prompt_input
                .replace_range(start_byte..start_byte + ch.len_utf8(), "");
            self.prompt_cursor = prev_char_idx;
            self.prompt_last_len = self.prompt_input.chars().count();
            true
        } else {
            false
        }
    }

    /// Deletes the character immediately after the caret (`Delete` / `Fn+Backspace`), or clears
    /// all text when `prompt_selected_all` is active. Returns `true` if `prompt_input` changed.
    pub fn delete_prompt(&mut self) -> bool {
        if self.prompt_selected_all {
            let had_text = !self.prompt_input.is_empty();
            self.clear_prompt();
            return had_text;
        }
        let cursor = self.effective_prompt_cursor();
        let len = self.prompt_input.chars().count();
        if cursor >= len {
            self.prompt_cursor = len;
            self.prompt_last_len = len;
            return false;
        }
        if let Some((start_byte, ch)) = self.prompt_input.char_indices().nth(cursor) {
            self.prompt_input
                .replace_range(start_byte..start_byte + ch.len_utf8(), "");
            self.prompt_cursor = cursor;
            self.prompt_last_len = self.prompt_input.chars().count();
            true
        } else {
            false
        }
    }

    /// Moves the caret one character left (or collapses a select-all to index `0`).
    /// Returns `true` if cursor or selection changed.
    pub fn move_prompt_cursor_left(&mut self) -> bool {
        let len = self.prompt_input.chars().count();
        if self.prompt_selected_all {
            self.prompt_selected_all = false;
            self.prompt_cursor = 0;
            self.prompt_last_len = len;
            return true;
        }
        let cursor = self.effective_prompt_cursor();
        if cursor > 0 {
            self.prompt_cursor = cursor - 1;
            self.prompt_last_len = len;
            true
        } else {
            self.prompt_cursor = 0;
            self.prompt_last_len = len;
            false
        }
    }

    /// Moves the caret one character right (or collapses a select-all to the end of the text).
    /// Returns `true` if cursor or selection changed.
    pub fn move_prompt_cursor_right(&mut self) -> bool {
        let len = self.prompt_input.chars().count();
        if self.prompt_selected_all {
            self.prompt_selected_all = false;
            self.prompt_cursor = len;
            self.prompt_last_len = len;
            return true;
        }
        let cursor = self.effective_prompt_cursor();
        if cursor < len {
            self.prompt_cursor = cursor + 1;
            self.prompt_last_len = len;
            true
        } else {
            self.prompt_cursor = len;
            self.prompt_last_len = len;
            false
        }
    }

    /// Moves the caret to the start of `prompt_input` (`Home` / `Cmd+Left`).
    pub fn move_prompt_cursor_home(&mut self) -> bool {
        let len = self.prompt_input.chars().count();
        let changed = self.prompt_selected_all || self.effective_prompt_cursor() != 0;
        self.prompt_selected_all = false;
        self.prompt_cursor = 0;
        self.prompt_last_len = len;
        changed
    }

    /// Moves the caret to the end of `prompt_input` (`End` / `Cmd+Right`).
    pub fn move_prompt_cursor_end(&mut self) -> bool {
        let len = self.prompt_input.chars().count();
        let changed = self.prompt_selected_all || self.effective_prompt_cursor() != len;
        self.prompt_selected_all = false;
        self.prompt_cursor = len;
        self.prompt_last_len = len;
        changed
    }

    /// Selects the entire prompt text (`Cmd+A`) and places the caret at the end.
    /// Returns `true` when there is non-empty text to select.
    pub fn select_all_prompt(&mut self) -> bool {
        let len = self.prompt_input.chars().count();
        self.prompt_cursor = len;
        self.prompt_last_len = len;
        if len > 0 {
            self.prompt_selected_all = true;
            true
        } else {
            self.prompt_selected_all = false;
            false
        }
    }

    /// Returns the currently selected prompt text for `Cmd+C` (only when `prompt_selected_all`
    /// is active and the prompt is non-empty).
    pub fn selected_prompt_text(&self) -> Option<&str> {
        if self.prompt_selected_all && !self.prompt_input.is_empty() {
            Some(self.prompt_input.as_str())
        } else {
            None
        }
    }

    /// Cuts the currently selected prompt text (`Cmd+X`), clearing the field and resetting the
    /// caret to `0`.
    pub fn cut_selected_prompt(&mut self) -> Option<String> {
        if self.prompt_selected_all && !self.prompt_input.is_empty() {
            let cut = std::mem::take(&mut self.prompt_input);
            self.prompt_cursor = 0;
            self.prompt_selected_all = false;
            self.prompt_last_len = 0;
            Some(cut)
        } else {
            None
        }
    }

    /// Clears `prompt_input`, resets the caret to `0`, and clears any selection.
    pub fn clear_prompt(&mut self) {
        self.prompt_input.clear();
        self.prompt_cursor = 0;
        self.prompt_selected_all = false;
        self.prompt_last_len = 0;
    }

    /// Cancels inline typing/steering (`Escape`): releases focus and collapses the HUD cleanly
    /// in a single glide (retracting directly into the notch when idle and not hovered).
    #[allow(dead_code)] // Consumed by main.rs keyboard handler (AG-4 integration) + unit tests.
    pub fn cancel_prompt_input(&mut self) {
        self.set_focused_input(None);
        self.collapse_hud_if_idle();
        if !self.hud_needs_expanded() && !self.notch_hovered {
            self.hud_retracted = true;
            self.was_hud_active_expanded = false;
            self.notch_hover_entered_at = None;
            self.notch_collapse_scheduled_at = None;
        }
    }

    /// Submits the current prompt (`Enter`): trims `prompt_input`, clears the field and focus,
    /// and returns `Some(trimmed)` if non-empty.
    #[allow(dead_code)] // Consumed by main.rs keyboard handler (AG-4 integration) + unit tests.
    pub fn submit_prompt_input(&mut self) -> Option<String> {
        let trimmed = self.prompt_input.trim().to_string();
        self.clear_prompt();
        self.set_focused_input(None);
        if trimmed.is_empty() {
            self.collapse_hud_if_idle();
            None
        } else {
            Some(trimmed)
        }
    }

    // -----------------------------------------------------------------------
    // Dynamic Island notch retract / hover-peek state machine (Swift 1:1)
    // -----------------------------------------------------------------------

    /// True when `status_message` carries a finished-task reply while in `CuePose::Done`.
    fn has_done_reply(&self) -> bool {
        if self.settings.pose != CuePose::Done || self.voice_error.is_some() {
            return false;
        }
        let msg = self.status_message.trim();
        if msg.is_empty() {
            return false;
        }
        !(msg == "Ready when you are"
            || msg == "All set!"
            || msg.starts_with("Ready:")
            || msg.starts_with("Voice unavailable")
            || msg.starts_with("Stopped.")
            || msg.starts_with("Type a task")
            || msg.starts_with("Listening")
            || msg.starts_with("Resumed"))
    }

    /// True when an actionable Undo chip owns the resting bar.
    fn has_undo_chip(&self) -> bool {
        if self.pending_guard.is_some()
            || self.task_running
            || self.voice_ptt_active
            || self.voice_error.is_some()
            || self.settings.pose != CuePose::Resting
        {
            return false;
        }
        self.history.last().is_some_and(|entry| {
            let d = entry.description.as_str();
            !d.starts_with("Pose changed to ") && !d.starts_with("Denied ")
        })
    }

    /// True when any active state requires the HUD to stay expanded out of the notch
    /// (`Listening`, `Thinking`, `Acting`, `Confirming`, `Typing`, `Done` with reply, `Error`,
    /// `Paused`, open-mic follow-up listening, or an active Undo chip).
    pub fn hud_needs_expanded(&self) -> bool {
        !matches!(self.settings.pose, CuePose::Resting | CuePose::Done)
            || self.has_done_reply()
            || self.has_undo_chip()
            || self.hud_expanded
            || self.focused_input == Some(InputField::HudPrompt)
            || self.voice_ptt_active
            || (self.voice_wake_active && self.wake_word_enabled)
            || self.task_running
            || self.pending_guard.is_some()
            || self.voice_error.is_some()
    }

    /// Updates cursor hover state over the notch / HUD hover zone (`80 ms` dwell to expand from
    /// tucked, `350 ms` hold before retracting when idle).
    ///
    /// Returns `true` when hover state, retract state, or a pending dwell/collapse timer changed.
    #[allow(dead_code)] // Consumed by main.rs cursor-hover poller (AG-4 integration) + unit tests.
    pub fn set_notch_hovered(&mut self, hovered: bool, now: Instant) -> bool {
        let prev_hovered = self.notch_hovered;
        let prev_retracted = self.hud_retracted;
        let prev_enter = self.notch_hover_entered_at;
        let prev_collapse = self.notch_collapse_scheduled_at;

        self.notch_hovered = hovered;
        if hovered {
            self.notch_collapse_scheduled_at = None;
            if self.hud_retracted && !self.hud_needs_expanded() {
                self.notch_hover_entered_at.get_or_insert(now);
            } else {
                self.notch_hover_entered_at = None;
            }
        } else {
            self.notch_hover_entered_at = None;
            if !self.hud_retracted && !self.hud_needs_expanded() {
                self.notch_collapse_scheduled_at.get_or_insert(now);
            }
        }

        self.notch_hovered != prev_hovered
            || self.hud_retracted != prev_retracted
            || self.notch_hover_entered_at != prev_enter
            || self.notch_collapse_scheduled_at != prev_collapse
    }

    /// Advances the 80 ms hover-dwell and 350 ms collapse-hold timers at `now`.
    /// Returns `true` when `hud_retracted` toggled.
    pub fn tick_notch_retract(&mut self, now: Instant) -> bool {
        let prev_retracted = self.hud_retracted;
        let active = self.hud_needs_expanded();

        if active {
            self.was_hud_active_expanded = true;
            self.notch_hover_entered_at = None;
            self.notch_collapse_scheduled_at = None;
            self.hud_retracted = false;
            return self.hud_retracted != prev_retracted;
        }

        // Transitioning from active work back to idle starts the 350 ms collapse hold
        // (exact Swift `wasActiveExpanded` behavior in `StatusPillController`).
        if self.was_hud_active_expanded {
            self.was_hud_active_expanded = false;
            if !self.notch_hovered && !self.hud_retracted {
                self.notch_collapse_scheduled_at.get_or_insert(now);
            }
        }

        if self.hud_retracted {
            if self.notch_hovered {
                let entered = *self.notch_hover_entered_at.get_or_insert(now);
                if now.saturating_duration_since(entered)
                    >= Duration::from_millis(HUD_HOVER_DWELL_MS)
                {
                    self.hud_retracted = false;
                    self.notch_hover_entered_at = None;
                }
            } else {
                self.notch_hover_entered_at = None;
            }
        } else if self.notch_hovered {
            self.notch_collapse_scheduled_at = None;
        } else {
            let scheduled = *self.notch_collapse_scheduled_at.get_or_insert(now);
            if now.saturating_duration_since(scheduled)
                >= Duration::from_millis(HUD_COLLAPSE_DELAY_MS)
            {
                self.hud_retracted = true;
                self.notch_collapse_scheduled_at = None;
            }
        }

        self.hud_retracted != prev_retracted
    }

    /// True while an 80 ms hover-dwell or 350 ms collapse-hold timer is pending (keeps the
    /// animation ticker awake until the timer fires and the retract curve settles).
    pub fn has_pending_notch_timer(&self) -> bool {
        self.notch_hover_entered_at.is_some() || self.notch_collapse_scheduled_at.is_some()
    }

    /// Immediately snaps `hud_retracted` without waiting for dwell/collapse timers.
    #[allow(dead_code)] // Consumed by tests and AG-4 integration.
    pub fn set_hud_retracted_immediately(&mut self, retracted: bool) {
        self.hud_retracted = retracted;
        self.notch_hover_entered_at = None;
        self.notch_collapse_scheduled_at = None;
    }

    pub fn toggle_always_on_top_hud(&mut self) -> bool {
        self.always_on_top_hud = !self.always_on_top_hud;
        self.always_on_top_hud
    }

    pub fn set_live_pending_guard(&mut self, request_id: u64, step: ActionStep, risk: SafetyRisk) {
        let label = format!("{:?}: {}", step.kind, step.target);
        self.pending_guard = Some(PendingGuard {
            source: GuardSource::LiveTask { request_id, label },
            risk: risk.clone(),
        });
        self.hud_retracted = false;
        self.notch_collapse_scheduled_at = None;
        self.settings.pose = CuePose::Confirming;
        let tag = if risk.is_absolute_checkout_safeguard {
            "ABSOLUTE CHECKOUT SAFEGUARD"
        } else {
            "LIVE CONFIRMATION REQUIRED"
        };
        let summary = format!("{tag}: {}", risk.summary);
        self.status_message = summary.clone();
        self.last_decision_summary = Some(summary);
        self.active_view = AppView::ConfirmCard;
    }

    pub fn set_view(&mut self, view: AppView) {
        self.active_view = view;
        if view != AppView::Hud && self.focused_input == Some(InputField::HudPrompt) {
            self.focused_input = None;
        }
        if view != AppView::Settings && self.focused_input == Some(InputField::SettingsApiKey) {
            self.focused_input = None;
        }
    }

    pub fn set_settings_tab(&mut self, tab: SettingsTab) {
        self.settings_tab = tab;
    }

    // -----------------------------------------------------------------------
    // Menu bar popover view-model helpers
    // -----------------------------------------------------------------------

    /// Mascot pose shown in the popover header: sleeping (`Paused`) while listening is off,
    /// otherwise the live pose (`Resting` when idle).
    pub fn popover_mascot_pose(&self) -> CuePose {
        if !self.wake_word_enabled || self.settings.pose == CuePose::Paused {
            CuePose::Paused
        } else {
            self.settings.pose
        }
    }

    /// Live status subtitle under the bold italic "Cue" title.
    pub fn popover_status_line(&self) -> String {
        if !self.wake_word_enabled {
            return "Listening is off".to_string();
        }
        match self.settings.pose {
            CuePose::Listening => "Listening…".to_string(),
            CuePose::Thinking | CuePose::Acting => "Working…".to_string(),
            CuePose::Confirming => "Waiting for you to confirm".to_string(),
            CuePose::Done => "Done".to_string(),
            CuePose::Error => "Something went wrong".to_string(),
            CuePose::Paused => "Paused".to_string(),
            CuePose::Resting => {
                if self.voice_ptt_active {
                    "Listening…".to_string()
                } else if self.voice_wake_active {
                    "Listening for follow-ups".to_string()
                } else {
                    "Ready".to_string()
                }
            }
        }
    }

    /// Session row label: `"1 turn"` / `"3 turns"` after real work, otherwise
    /// `"Remembers last time"` (default) or `"Fresh session"` right after New Session.
    pub fn session_state_label(&self) -> String {
        if self.session_turns > 0 {
            let turns = self.session_turns;
            if turns == 1 {
                "1 turn".to_string()
            } else {
                format!("{turns} turns")
            }
        } else if self.remembers_earlier_conversation {
            "Remembers last time".to_string()
        } else {
            "Fresh session".to_string()
        }
    }

    /// Clears the current conversation session (popover "New Session").
    pub fn start_new_session(&mut self) {
        self.session_turns = 0;
        self.remembers_earlier_conversation = false;
        self.last_decision_summary = None;
        self.push_log("New session started.");
    }

    /// Records one completed task turn in the current session.
    pub fn record_session_turn(&mut self) {
        self.session_turns = self.session_turns.saturating_add(1);
    }

    /// Sets the popover effort pill.
    pub fn set_effort(&mut self, effort: EffortLevel) {
        self.effort = effort;
    }

    /// Steps the effort pill left (`-1`) / right (`+1`), clamping at the ends.
    pub fn step_effort(&mut self, step: i32) -> bool {
        let next = self.effort.stepped(step);
        if next != self.effort {
            self.effort = next;
            true
        } else {
            false
        }
    }

    /// Records model usage with an explicit UTC day index (used by tests).
    pub fn record_usage(&mut self, cost_usd: f64, day: i64) {
        let cost = if cost_usd.is_finite() && cost_usd > 0.0 {
            cost_usd
        } else {
            0.0
        };
        self.usage_ledger.record(day, cost);
        self.session_spend_usd += cost;
    }

    /// Records model usage attributed to the current UTC day.
    pub fn record_usage_now(&mut self, cost_usd: f64) {
        self.record_usage(cost_usd, current_utc_day_index());
    }

    /// Estimated USD spent in the inclusive rolling 30-day window ending `today`.
    pub fn monthly_spend_usd(&self, today: i64) -> f64 {
        self.usage_ledger.aggregate_last_days(today, 30).0
    }

    /// Estimated USD spent in the rolling 30-day window ending today (UTC).
    pub fn monthly_spend_usd_now(&self) -> f64 {
        self.monthly_spend_usd(current_utc_day_index())
    }

    /// Whether any model usage was recorded in the 30-day window ending `today`.
    pub fn has_monthly_usage(&self, today: i64) -> bool {
        self.usage_ledger.aggregate_last_days(today, 30).1 > 0
    }

    /// Whether any model usage was recorded in the current 30-day window.
    pub fn has_monthly_usage_now(&self) -> bool {
        self.has_monthly_usage(current_utc_day_index())
    }

    /// Trailing metadata for the popover's `Activity…` row, e.g. `"$0.62 in 30 days"`.
    pub fn popover_spend_label(&self) -> String {
        format!(
            "{} in 30 days",
            format_dollars(self.monthly_spend_usd_now())
        )
    }

    /// Refreshes the cached ACP agent detection statuses on demand.
    pub fn refresh_acp_agents(&mut self) {
        self.acp_agents = discover_all_agents();
    }

    /// Returns the detected status for `agent` (reading from cache when available).
    pub fn acp_status(&self, agent: AcpAgentKind) -> AcpDetectionStatus {
        if let Some(found) = self.acp_agents.iter().find(|s| s.agent == agent) {
            return found.clone();
        }
        discover_agent(agent)
    }

    /// Provider label shown after the middle dot in the popover model row.
    pub fn model_place_label(&self) -> &'static str {
        match self.provider {
            ModelProvider::OpenRouter => "OpenRouter",
            ModelProvider::Anthropic => "Anthropic",
            ModelProvider::OpenAi => "OpenAI",
            ModelProvider::Google => "Google",
            ModelProvider::LocalOllama => "Local",
            ModelProvider::ClaudeCode => "Claude Code",
            ModelProvider::Codex => "Codex",
            ModelProvider::Antigravity => "Antigravity",
            ModelProvider::OpenCode => "OpenCode",
        }
    }

    /// Readable model name derived from `selected_model` (e.g. `"Deepseek V4.1 Flash 1214"`).
    pub fn model_display_name(&self) -> String {
        if self.provider.is_acp() {
            return "Subscription".to_string();
        }
        display_model_name(&self.selected_model)
    }

    /// Full model row title: `"<name> · <provider>"`.
    pub fn model_title(&self) -> String {
        format!(
            "{} · {}",
            self.model_display_name(),
            self.model_place_label()
        )
    }

    pub fn toggle_hud_expanded(&mut self) {
        self.hud_expanded = !self.hud_expanded;
    }

    /// Expands the ambient HUD to its full prompt + live step panel.
    pub fn expand_hud(&mut self) {
        self.hud_expanded = true;
        self.hud_retracted = false;
        self.notch_collapse_scheduled_at = None;
    }

    /// Collapses the ambient HUD back to the compact pill (unless a task, guard, or live
    /// microphone capture still needs it).
    pub fn collapse_hud_if_idle(&mut self) {
        if !self.task_running
            && !self.voice_ptt_active
            && self.pending_guard.is_none()
            && self.focused_input.is_none()
        {
            self.hud_expanded = false;
        }
    }

    /// True when a transient error banner/toast (`voice_error` or `CuePose::Error` without a
    /// pending Confirm Card) is currently active and eligible for dismissal.
    pub fn has_transient_error(&self) -> bool {
        self.voice_error.is_some()
            || (self.settings.pose == CuePose::Error && self.pending_guard.is_none())
    }

    /// Records the timestamp when a transient error became visible so it auto-dismisses after
    /// [`ERROR_AUTO_DISMISS_AFTER`].
    pub fn mark_error_shown(&mut self, now: Instant) {
        self.error_shown_at = Some(now);
    }

    /// Clears any transient error (`voice_error`, `error_shown_at`, stale error `status_message`,
    /// and `CuePose::Error` -> `CuePose::Resting`), preserving `CuePose::Paused` if paused and
    /// leaving an active Confirm Card untouched. Returns `true` when any error state was cleared.
    pub fn clear_error(&mut self) -> bool {
        let had_voice_error = self.voice_error.take().is_some();
        let had_error_pose = self.settings.pose == CuePose::Error && self.pending_guard.is_none();
        let had_timestamp = self.error_shown_at.take().is_some();
        if !had_voice_error && !had_error_pose && !had_timestamp {
            return false;
        }
        if had_error_pose {
            self.settings.pose = CuePose::Resting;
        }
        if had_error_pose
            || (had_voice_error && self.status_message.starts_with("Voice unavailable"))
        {
            self.status_message = self.settings.pose.status_line().to_string();
        }
        if !self.task_running && self.pending_guard.is_none() && self.focused_input.is_none() {
            self.hud_expanded = false;
        }
        true
    }

    /// Remaining duration before the active transient error auto-dismisses, or `None` when no
    /// transient error is eligible for auto-dismiss.
    pub fn error_dismiss_remaining(&self, now: Instant) -> Option<Duration> {
        if !self.has_transient_error() || self.pending_guard.is_some() {
            return None;
        }
        let started = self.error_shown_at.unwrap_or(now);
        Some(ERROR_AUTO_DISMISS_AFTER.saturating_sub(now.saturating_duration_since(started)))
    }

    /// Auto-dismisses a transient error once [`ERROR_AUTO_DISMISS_AFTER`] has elapsed.
    /// Returns `true` when the error was cleared on this tick.
    pub fn tick_error_auto_dismiss(&mut self, now: Instant) -> bool {
        if !self.has_transient_error() {
            self.error_shown_at = None;
            return false;
        }
        if self.pending_guard.is_some() {
            return false;
        }
        let started = *self.error_shown_at.get_or_insert(now);
        if now.saturating_duration_since(started) < ERROR_AUTO_DISMISS_AFTER {
            return false;
        }
        let cleared = self.clear_error();
        if cleared && !self.hud_needs_expanded() && !self.notch_hovered {
            self.notch_collapse_scheduled_at = Some(now);
        }
        cleared
    }

    /// Dismisses the ambient HUD typing bar or any transient error when its window loses
    /// activation (user clicked into another app, the desktop, or another Cue window such as
    /// Settings).
    ///
    /// Preserves active tasks, live push-to-talk capture, and pending Confirm Cards. Returns
    /// `true` when HUD focus/expansion/error/retract state changed.
    pub fn dismiss_hud_prompt_on_deactivate(&mut self) -> bool {
        if self.task_running || self.pending_guard.is_some() || self.voice_ptt_active {
            return false;
        }
        let had_prompt_focus = self.focused_input == Some(InputField::HudPrompt);
        let cleared_error = self.clear_error();
        if !had_prompt_focus && !cleared_error {
            return false;
        }
        if had_prompt_focus {
            self.set_focused_input(None);
        }
        self.collapse_hud_if_idle();
        if !self.hud_needs_expanded() && !self.notch_hovered {
            self.hud_retracted = true;
            self.was_hud_active_expanded = false;
            self.notch_hover_entered_at = None;
            self.notch_collapse_scheduled_at = None;
        }
        true
    }

    /// Opens typed command mode: expands the HUD and focuses the prompt bar.
    pub fn prepare_type_mode(&mut self) {
        // Typing always takes over from push-to-talk; leaving the capture flag set would keep the
        // listening row/mascot overriding the newly focused prompt.
        self.voice_ptt_active = false;
        self.voice_partial.clear();
        self.voice_error = None;
        self.error_shown_at = None;
        if self.settings.pose == CuePose::Error && self.pending_guard.is_none() {
            self.settings.pose = CuePose::Resting;
            self.status_message = CuePose::Resting.status_line().to_string();
        }
        self.set_focused_input(Some(InputField::HudPrompt));
        // Deliberately keep `status_message`: a Done reply must return after cancelling typing.
    }

    /// Enters push-to-talk listening mode (single `Option+Space`, tray Listen, or mic tap).
    pub fn begin_voice_listen(&mut self) {
        if self.focused_input == Some(InputField::HudPrompt) {
            // Switching from typed input to voice releases the prompt focus so the listening row
            // owns the bar and no stale caret/focus survives after the microphone closes.
            self.focused_input = None;
            self.voice_collapse_after_listen = true;
        } else {
            self.voice_collapse_after_listen = false;
        }
        self.voice_ptt_active = true;
        self.voice_wake_active = false;
        self.voice_error = None;
        self.error_shown_at = None;
        self.voice_partial.clear();
        self.hud_expanded = true;
        self.hud_retracted = false;
        self.notch_collapse_scheduled_at = None;
        self.settings.pose = CuePose::Listening;
        self.status_message = "Listening… speak now".to_string();
    }

    /// Ends push-to-talk capture without dispatching a task.
    pub fn end_voice_listen(&mut self, collapse_if_idle: bool) {
        self.voice_ptt_active = false;
        self.voice_partial.clear();
        let collapse_after_typing = std::mem::take(&mut self.voice_collapse_after_listen);
        if self.settings.pose == CuePose::Listening {
            self.settings.pose = CuePose::Resting;
        }
        if (collapse_if_idle || collapse_after_typing)
            && !self.task_running
            && self.pending_guard.is_none()
            && self.focused_input.is_none()
        {
            self.hud_expanded = false;
        }
        if self.settings.pose == CuePose::Resting
            && !self.task_running
            && !self.status_message.starts_with("Cue didn't catch")
        {
            self.status_message = CuePose::Resting.status_line().to_string();
        }
    }

    /// Stores a live partial transcript while listening.
    pub fn set_voice_partial(&mut self, text: String) {
        self.voice_partial = text;
        if self.voice_ptt_active {
            self.status_message = if self.voice_partial.is_empty() {
                "Listening… speak now".to_string()
            } else {
                format!("“{}”", self.voice_partial)
            };
        }
    }

    /// Single-line status shown inside the compact pill.
    pub fn pill_status_line(&self) -> String {
        if self.voice_ptt_active {
            return if self.voice_partial.is_empty() {
                "Listening… speak now".to_string()
            } else {
                format!("“{}”", self.voice_partial)
            };
        }
        self.status_message.clone()
    }

    /// Records a voice pipeline error and returns `true` when it interrupted an active listen.
    pub fn record_voice_error(&mut self, message: String, during_listen: bool) -> bool {
        self.record_voice_error_at(message, during_listen, Instant::now())
    }

    /// Deterministic timestamp variant of [`record_voice_error`](Self::record_voice_error) so
    /// auto-dismiss timeouts can be unit-tested without sleeping.
    pub fn record_voice_error_at(
        &mut self,
        message: String,
        during_listen: bool,
        now: Instant,
    ) -> bool {
        self.voice_error = Some(message);
        self.error_shown_at = Some(now);
        if during_listen {
            self.voice_ptt_active = false;
            self.voice_collapse_after_listen = false;
            self.voice_partial.clear();
            self.settings.pose = CuePose::Error;
            self.status_message = "Voice unavailable: see Settings".to_string();
            if !self.task_running && self.pending_guard.is_none() && self.focused_input.is_none() {
                self.hud_expanded = false;
            }
            true
        } else {
            false
        }
    }

    /// Marks first-run onboarding complete (also used by Skip) in memory.
    pub fn skip_onboarding(&mut self) {
        self.onboarding_completed = true;
        self.active_view = AppView::Hud;
        self.status_message = "Ready: press ⌥Space to talk".to_string();
    }

    pub fn toggle_theme(&mut self) {
        self.settings.theme = self.settings.theme.toggle();
    }

    pub fn set_theme(&mut self, mode: ThemeMode) {
        self.settings.theme = mode;
    }

    pub fn toggle_confirm_risky_actions(&mut self) {
        self.settings.confirm_risky_actions = !self.settings.confirm_risky_actions;
    }

    pub fn toggle_live_dangerously(&mut self) {
        self.settings.live_dangerously = !self.settings.live_dangerously;
        self.status_message = if self.settings.live_dangerously {
            "Live Dangerously ON: routine prompts bypassed; checkout safeguard stays LOCKED."
                .to_string()
        } else {
            "Standard SafetyGate active: routine & checkout confirmations ON.".to_string()
        };
    }

    pub fn set_pose(&mut self, pose: CuePose) {
        if self.settings.pose != pose {
            self.history.push(ActionHistoryEntry {
                description: format!("Pose changed to {}", pose.label()),
                previous_pose: self.settings.pose,
            });
            self.settings.pose = pose;
        }
        if pose == CuePose::Error && self.pending_guard.is_none() {
            self.error_shown_at = Some(Instant::now());
        } else if pose != CuePose::Error {
            self.error_shown_at = None;
            if pose == CuePose::Paused {
                self.voice_error = None;
            }
        }
        self.status_message = pose.status_line().to_string();
    }

    /// Selects a pose using 1-based index (`1..=8`).
    pub fn set_pose_by_number(&mut self, num: usize) -> bool {
        if (1..=CuePose::ALL.len()).contains(&num) {
            self.set_pose(CuePose::ALL[num - 1]);
            true
        } else {
            false
        }
    }

    pub fn stop_action(&mut self) {
        let had_active_work = self.task_running
            || self.voice_ptt_active
            || self.pending_guard.is_some()
            || matches!(
                self.settings.pose,
                CuePose::Listening
                    | CuePose::Thinking
                    | CuePose::Acting
                    | CuePose::Confirming
                    | CuePose::Paused
            );
        self.pending_guard = None;
        self.voice_error = None;
        self.error_shown_at = None;
        if had_active_work {
            self.history.push(ActionHistoryEntry {
                description: "Stopped active task".to_string(),
                previous_pose: self.settings.pose,
            });
        }
        self.settings.pose = CuePose::Resting;
        self.status_message = if had_active_work {
            "Stopped. Cue is ready.".to_string()
        } else {
            CuePose::Resting.status_line().to_string()
        };
    }

    pub fn toggle_pause(&mut self) {
        self.voice_error = None;
        self.error_shown_at = None;
        if self.settings.pose == CuePose::Paused {
            self.set_pose(CuePose::Resting);
            self.status_message = "Resumed: ready when you are.".to_string();
        } else {
            self.set_pose(CuePose::Paused);
        }
    }

    pub fn undo_last_action(&mut self) -> bool {
        if let Some(entry) = self.history.pop() {
            // Undoing a stop must not resurrect a working pose with no live task behind it
            // (that left an endless "Working" animation with a dead Stop button). Explicit pose
            // previews still restore their previous pose.
            let stopped_phantom_pose = entry.description == "Stopped active task"
                && self.pending_guard.is_none()
                && !self.voice_ptt_active
                && !self.task_running
                && matches!(
                    entry.previous_pose,
                    CuePose::Listening
                        | CuePose::Thinking
                        | CuePose::Acting
                        | CuePose::Confirming
                        | CuePose::Paused
                );
            self.settings.pose = if stopped_phantom_pose {
                CuePose::Resting
            } else {
                entry.previous_pose
            };
            self.status_message = format!("Undid: {}", entry.description);
            true
        } else {
            self.status_message = "Nothing to undo yet.".to_string();
            false
        }
    }

    /// Evaluates a [`DemoAction`] with the real [`SafetyGate`] and transitions UI state accordingly.
    pub fn trigger_demo_action(
        &mut self,
        action: DemoAction,
        open_confirm_view: bool,
    ) -> SafetyDecision {
        let decision = action.evaluate(&self.settings);
        match &decision {
            SafetyDecision::Allow => {
                self.pending_guard = None;
                self.history.push(ActionHistoryEntry {
                    description: format!("Allowed {}", action.label()),
                    previous_pose: self.settings.pose,
                });
                self.settings.pose = CuePose::Done;
                let summary = format!(
                    "ALLOWED automatically: {} (Live Dangerously = {})",
                    action.label(),
                    if self.settings.live_dangerously {
                        "ON"
                    } else {
                        "OFF"
                    }
                );
                self.status_message = summary.clone();
                self.last_decision_summary = Some(summary);
            }
            SafetyDecision::RequireConfirmation(risk) => {
                self.pending_guard = Some(PendingGuard {
                    source: GuardSource::Demo(action),
                    risk: risk.clone(),
                });
                self.settings.pose = CuePose::Confirming;
                let tag = if risk.is_absolute_checkout_safeguard {
                    "ABSOLUTE CHECKOUT SAFEGUARD"
                } else {
                    "CONFIRMATION REQUIRED"
                };
                let summary = format!("{tag}: {}", risk.summary);
                self.status_message = summary.clone();
                self.last_decision_summary = Some(summary);
                if open_confirm_view {
                    self.active_view = AppView::ConfirmCard;
                }
            }
            SafetyDecision::HardBlock(risk) => {
                self.pending_guard = Some(PendingGuard {
                    source: GuardSource::Demo(action),
                    risk: risk.clone(),
                });
                self.settings.pose = CuePose::Error;
                let summary = format!("HARD BLOCKED: {}", risk.refusal());
                self.status_message = summary.clone();
                self.last_decision_summary = Some(summary);
                if open_confirm_view {
                    self.active_view = AppView::ConfirmCard;
                }
            }
        }
        decision
    }

    /// Approves the currently pending confirmation (refuses if hard-blocked), returning
    /// `(handled, live_request_id)`.
    pub fn allow_pending_with_request_id(&mut self) -> (bool, Option<u64>) {
        let Some(pending) = self.pending_guard.clone() else {
            return (false, None);
        };
        if pending.risk.hard_blocked {
            self.status_message =
                format!("Cannot allow hard-blocked action: {}", pending.risk.reason);
            return (false, None);
        }
        let req_id = pending.live_request_id();
        self.pending_guard = None;
        self.history.push(ActionHistoryEntry {
            description: format!("Approved {}", pending.label()),
            previous_pose: CuePose::Confirming,
        });
        self.settings.pose = if req_id.is_some() {
            CuePose::Acting
        } else {
            CuePose::Done
        };
        let summary = format!("User ALLOWED: {}", pending.risk.summary);
        self.status_message = summary.clone();
        self.last_decision_summary = Some(summary);
        if req_id.is_some() {
            self.active_view = AppView::Hud;
        }
        (true, req_id)
    }

    /// Approves the currently pending confirmation (refuses if hard-blocked).
    pub fn allow_pending(&mut self) -> bool {
        self.allow_pending_with_request_id().0
    }

    /// Denies or dismisses the currently pending confirmation or hard block, returning
    /// `(handled, live_request_id)`.
    pub fn deny_pending_with_request_id(&mut self) -> (bool, Option<u64>) {
        let Some(pending) = self.pending_guard.take() else {
            return (false, None);
        };
        let req_id = pending.live_request_id();
        self.history.push(ActionHistoryEntry {
            description: format!("Denied {}", pending.label()),
            previous_pose: self.settings.pose,
        });
        self.settings.pose = CuePose::Resting;
        let summary = format!("User DENIED: {}", pending.risk.summary);
        self.status_message = summary.clone();
        self.last_decision_summary = Some(summary);
        if req_id.is_some() {
            // A live confirmation always resolves back to the ambient HUD, just like Allow.
            self.active_view = AppView::Hud;
        }
        (true, req_id)
    }

    /// Denies or dismisses the currently pending confirmation or hard block.
    pub fn deny_pending(&mut self) -> bool {
        self.deny_pending_with_request_id().0
    }

    pub fn select_provider(&mut self, provider: ModelProvider) {
        self.provider = provider;
        self.selected_model = provider.models()[0].to_string();
    }

    pub fn select_model(&mut self, model: impl Into<String>) {
        self.selected_model = model.into();
    }

    pub fn adjust_daily_limit(&mut self, delta: i32) {
        let next = (self.daily_spending_limit_usd as i32 + delta).clamp(5, 500);
        self.daily_spending_limit_usd = next as u32;
    }

    pub fn cycle_push_to_talk_shortcut(&mut self) {
        self.push_to_talk_shortcut = match self.push_to_talk_shortcut.as_str() {
            "⌥ Space" => "⌃⇧ Space".to_string(),
            "⌃⇧ Space" => "⌘⇧ C".to_string(),
            _ => "⌥ Space".to_string(),
        };
    }

    pub fn next_onboarding_step(&mut self) {
        self.onboarding_step = match self.onboarding_step {
            OnboardingStep::Welcome => OnboardingStep::PermissionsAndApi,
            OnboardingStep::PermissionsAndApi => OnboardingStep::Ready,
            OnboardingStep::Ready => {
                self.finish_onboarding();
                OnboardingStep::Ready
            }
        };
    }

    pub fn prev_onboarding_step(&mut self) {
        self.onboarding_step = match self.onboarding_step {
            OnboardingStep::Welcome => OnboardingStep::Welcome,
            OnboardingStep::PermissionsAndApi => OnboardingStep::Welcome,
            OnboardingStep::Ready => OnboardingStep::PermissionsAndApi,
        };
    }

    pub fn finish_onboarding(&mut self) {
        self.onboarding_completed = true;
        self.settings.pose = CuePose::Done;
        self.status_message = "Onboarding complete. Aere Cue is ready!".to_string();
        self.active_view = AppView::Hud;
    }

    /// Handles keyboard shortcuts from the root window. Returns `true` if handled.
    pub fn handle_key_shortcut(&mut self, key: &str, platform_modifier: bool) -> bool {
        if platform_modifier {
            match key {
                "1" => {
                    self.set_view(AppView::Hud);
                    return true;
                }
                "2" => {
                    self.set_view(AppView::ConfirmCard);
                    return true;
                }
                "3" => {
                    self.set_view(AppView::Settings);
                    return true;
                }
                "4" => {
                    self.set_view(AppView::Onboarding);
                    return true;
                }
                "t" => {
                    self.toggle_theme();
                    return true;
                }
                _ => {}
            }
        }

        match key {
            "1" => self.set_pose_by_number(1),
            "2" => self.set_pose_by_number(2),
            "3" => self.set_pose_by_number(3),
            "4" => self.set_pose_by_number(4),
            "5" => self.set_pose_by_number(5),
            "6" => self.set_pose_by_number(6),
            "7" => self.set_pose_by_number(7),
            "8" => self.set_pose_by_number(8),
            "t" => {
                self.toggle_theme();
                true
            }
            "d" => {
                self.toggle_live_dangerously();
                true
            }
            "space" => {
                if self.active_view == AppView::Hud {
                    self.toggle_hud_expanded();
                    true
                } else {
                    false
                }
            }
            "escape" => {
                if self.pending_guard.is_some() {
                    self.deny_pending()
                } else {
                    self.stop_action();
                    true
                }
            }
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Live 60 fps animation clock + CueMotion transitions (motion.rs)
// ---------------------------------------------------------------------------

/// Low-CPU housekeeping cadence (ms) for the GPUI runtime / tray / voice / hotkey poll loop
/// while the menu popover or a Settings / Onboarding window is open.
pub const IDLE_POLL_INTERVAL_MS: u64 = 33;
/// Safety-net idle wait (ms) when nothing on screen needs housekeeping. Runtime, tray and voice
/// events wake the poll loop immediately through `UiWake`, so a fully idle, resting HUD sleeps
/// here with ≈4 wakeups/s instead of spinning at the 30 Hz poll / 60 fps animation cadence.
pub const IDLE_WAIT_INTERVAL_MS: u64 = 250;
/// Legacy 60 fps animation tick cadence (ms). Live HUD rendering now uses GPUI's display-synced
/// `window.request_animation_frame()` (120Hz on ProMotion Macs, 60Hz on 60Hz displays).
#[allow(dead_code)]
pub const ANIMATION_TICK_INTERVAL_MS: u64 = 16;
/// Hover dwell before a tucked notch expands on pointer entry (Swift `hoverDwellNanos = 80ms`).
pub const HUD_HOVER_DWELL_MS: u64 = 80;
/// Collapse hold after pointer exit or finishing active work (Swift `collapseDelayNanos = 350ms`).
pub const HUD_COLLAPSE_DELAY_MS: u64 = 350;
/// Largest frame delta (s) fed into the animation clock (`1 / 30 s` = 33.3 ms); longer stalls
/// (sleep/wake or OS hitches) are clamped so a transition never snaps or skips most of its curve.
pub const MAX_ANIMATION_DT: f32 = 1.0 / 30.0;

/// Whether `pose` carries a live looping mascot animation. `Resting` and `Paused` are settled/idle
/// states that render their canonical static frame and never keep the 60 fps clock awake alone.
pub const fn pose_is_live(pose: CuePose) -> bool {
    matches!(
        pose,
        CuePose::Listening
            | CuePose::Thinking
            | CuePose::Acting
            | CuePose::Confirming
            | CuePose::Done
            | CuePose::Error
    )
}

/// Live animation clock + `motion::CueMotion` curve transitions for the Seamless Ink Notch
/// expand/retract and the attached Confirm Card slide-in/slide-out.
///
/// The caller drives it with real frame deltas (`dt`, seconds) at ~60 fps (`16 ms`) while a
/// transition or live pose is running, and simply stops ticking when [`wants_animation_clock`]
/// is `false` so the HUD rests at zero animation CPU.
///
/// [`wants_animation_clock`]: Self::wants_animation_clock
#[derive(Debug, Clone, Copy, PartialEq)]
struct BarTransition {
    from_w: f32,
    from_h: f32,
    to_w: f32,
    to_h: f32,
    progress: TransitionProgress,
    generation: u64,
}

impl BarTransition {
    fn settled(width: f32, height: f32) -> Self {
        Self {
            from_w: width,
            from_h: height,
            to_w: width,
            to_h: height,
            progress: TransitionProgress::settled(1.0),
            generation: 0,
        }
    }

    fn is_active(&self) -> bool {
        self.progress.is_active()
    }

    fn value(&self) -> (f32, f32) {
        let p = self.progress.value().clamp(0.0, 1.0);
        if self.is_active() {
            (
                self.from_w + (self.to_w - self.from_w) * p,
                self.from_h + (self.to_h - self.from_h) * p,
            )
        } else {
            (self.to_w, self.to_h)
        }
    }
}

#[derive(Debug, Clone)]
pub struct HudAnimationState {
    /// Seconds elapsed on the live 60 fps clock (reset to `0.0` once the HUD returns to rest).
    pub elapsed_secs: f32,
    /// Seamless Ink Notch drawer progress `0.0` (compact pill) → `1.0` (expanded surface):
    /// `fastStart` 0.20 s expanding (`CueAnimation::notch_expand`), `exit` 0.15 s retracting
    /// (`CueAnimation::notch_retract`).
    pub notch: TransitionProgress,
    /// Dynamic Island tuck/retract progress `0.0` (tucked flush into the notch) → `1.0`
    /// (expanded out of the notch): `fastStart` 0.20 s expanding, `exit` 0.15 s retracting.
    pub retract: TransitionProgress,
    /// Attached Confirm Card progress `0.0` (hidden) → `1.0` (in place): `fastStart` 180 ms in
    /// (`CueAnimation::confirm_card_in`), `exit` 140 ms out (`CueAnimation::confirm_card_out`).
    pub card: TransitionProgress,
    /// Confirm Card risk retained while its slide-out animates after `pending_guard` clears.
    pub card_risk: Option<SafetyRisk>,
    /// Held Confirm Card height (pt) reserved in the window geometry while the card is attached
    /// or still sliding out.
    pub card_height: f32,
    /// Last reply overlay copy, retained while the reply fades out so it can animate cleanly.
    pub reply_hold: Option<String>,
    /// Reply overlay opacity/slide progress `0.0` (hidden) → `1.0` (shown):
    /// `fastStart` 140 ms in (`CueAnimation::reply_in`), `exit` 100 ms out.
    pub reply: TransitionProgress,
    /// Pose the mascot is morphing away from and the current pose it is morphing to.
    pub pose_from: CuePose,
    pub pose: CuePose,
    /// Pose tilt/accessory morph progress `0.0` (previous pose) → `1.0` (current pose), 150 ms
    /// `fastStart` (`CueAnimation::morph`).
    pub pose_blend: TransitionProgress,
    /// Whether the 60 fps clock is running right now.
    running: bool,
    /// Last requested notch (expanded surface), retract (tucked), Confirm Card (visible) and reply (shown) targets.
    notch_target: bool,
    retract_target: bool,
    card_target: bool,
    reply_target: bool,
    /// OS Reduce Motion preference captured on the last sync/tick (used by bar resizing).
    reduce_motion: bool,
    /// Last bar size painted by `hud::render_ambient_hud` (start state for the next pill glide).
    rendered_bar_w: f32,
    rendered_bar_h: f32,
    /// Pill `(width, height)` transition; replaces hard snaps when the row mode changes inside a
    /// settled notch (typing ↔ working, working ↔ paused).
    bar: Cell<BarTransition>,
    /// True while `bar` has frozen its expanded endpoint during a notch retract so `retract`
    /// alone drives a single fluid glide from the expanded bar directly into the tucked notch.
    bar_frozen_for_retract: Cell<bool>,
}

impl Default for HudAnimationState {
    fn default() -> Self {
        Self::new()
    }
}

impl HudAnimationState {
    /// A settled, idle HUD: compact pill at notch progress `0.0`, no attached card, clock stopped.
    pub fn new() -> Self {
        let w = crate::hud::HUD_COLLAPSED_W;
        let h = crate::hud::HUD_COLLAPSED_H;
        Self {
            elapsed_secs: 0.0,
            notch: TransitionProgress::settled(0.0),
            retract: TransitionProgress::settled(0.0),
            card: TransitionProgress::settled(0.0),
            card_risk: None,
            card_height: 0.0,
            reply_hold: None,
            reply: TransitionProgress::settled(0.0),
            pose_from: CuePose::Resting,
            pose: CuePose::Resting,
            pose_blend: TransitionProgress::settled(1.0),
            running: false,
            notch_target: false,
            retract_target: true,
            card_target: false,
            reply_target: false,
            reduce_motion: false,
            rendered_bar_w: w,
            rendered_bar_h: h,
            bar: Cell::new(BarTransition::settled(w, h)),
            bar_frozen_for_retract: Cell::new(false),
        }
    }

    /// Whether any HUD geometry/visibility transition is actively animating (notch expand/retract,
    /// Dynamic Island tuck/retract, Confirm Card slide, reply fade, or bar mode morph).
    pub fn is_animating(&self) -> bool {
        self.notch.is_active()
            || self.retract.is_active()
            || self.card.is_active()
            || self.reply.is_active()
            || self.bar.get().is_active()
    }

    /// Whether the display-synced animation loop should keep requesting frames: a transition is in
    /// flight or settled mid-change, the clock was running on the previous frame, or a live pose
    /// is on screen.
    pub fn wants_animation_clock(&self, live_pose: bool) -> bool {
        self.running || live_pose || self.is_animating() || self.pose_blend.is_active()
    }

    /// Current bar render generation (bumped whenever the pill retargets its size).
    #[allow(dead_code)]
    pub fn bar_generation(&self) -> u64 {
        self.bar.get().generation
    }

    /// Whether the pill is currently interpolating between two row sizes.
    #[allow(dead_code)]
    pub fn bar_is_animating(&self) -> bool {
        self.bar.get().is_active()
    }

    /// Animation (curve + duration) of the active pill resize, if any.
    #[allow(dead_code)]
    pub fn bar_animation(&self) -> CueAnimation {
        self.bar.get().progress.animation()
    }

    /// Reply copy to paint while its fade-in/out transition has visible progress.
    pub fn visible_reply(&self) -> Option<&str> {
        if self.reply_hold.is_some()
            && (self.reply_target || self.reply.is_active() || self.reply.value() > 0.001)
        {
            self.reply_hold.as_deref()
        } else {
            None
        }
    }

    /// Immediately clears any held reply/error card and settles its fade transition to hidden.
    pub fn clear_reply_hold(&mut self) {
        self.reply_hold = None;
        self.reply_target = false;
        self.reply = TransitionProgress::settled(0.0);
    }

    /// Seamless Ink Notch progress `0.0..=1.0` (`0.0` compact pill, `1.0` expanded drawer).
    pub fn notch_progress(&self) -> f32 {
        self.notch.value().clamp(0.0, 1.0)
    }

    /// Dynamic Island tuck/retract progress `0.0..=1.0` (`0.0` tucked flush in notch, `1.0`
    /// expanded out of the notch).
    #[allow(dead_code)] // Consumed by AG-4 integration + unit tests.
    pub fn retract_progress(&self) -> f32 {
        self.retract.value().clamp(0.0, 1.0)
    }

    /// Retargets the Dynamic Island tuck/retract transition (`retracted = true` → `0.0` via
    /// `CueAnimation::notch_retract`, `retracted = false` → `1.0` via `CueAnimation::notch_expand`).
    /// Returns `true` when the target changed.
    pub fn sync_retract(&mut self, retracted: bool, reduce_motion: bool) -> bool {
        self.reduce_motion = reduce_motion;
        let mut changed = false;
        if retracted != self.retract_target {
            self.retract_target = retracted;
            self.retract.retarget_notch(!retracted, reduce_motion);
            changed = true;
        }
        if reduce_motion {
            let fade = CueAnimation::reduce_motion_fade();
            if self.retract.is_active() && self.retract.animation() != fade {
                self.retract.retime_animation(fade);
                changed = true;
            }
        }
        changed
    }

    /// Convenience wrapper synchronizing [`sync_retract`](Self::sync_retract) directly from
    /// [`CueAppState`]. Active states always keep the pill expanded (`retracted = false`).
    pub fn sync_retract_from_state(&mut self, state: &CueAppState, reduce_motion: bool) -> bool {
        let retracted = state.hud_retracted && !state.hud_needs_expanded();
        self.sync_retract(retracted, reduce_motion)
    }

    /// Aligns the CueMotion transitions with the HUD's desired notch / card / reply targets.
    ///
    /// * `expanded`: the surface wants the expanded drawer canvas (`hud::ambient_expanded`).
    /// * `card_risk` / `card_height`: the pending Confirm Card risk and its reserved height.
    /// * `reply_text`: the reply overlay copy currently on screen (remembered for its fade-out).
    ///
    /// Returns `true` when a target changed (a transition started or reversed).
    pub fn sync_targets(
        &mut self,
        expanded: bool,
        card_risk: Option<&SafetyRisk>,
        card_height: Option<f32>,
        reply_text: Option<String>,
        reduce_motion: bool,
    ) -> bool {
        self.reduce_motion = reduce_motion;
        let mut changed = false;
        if expanded != self.notch_target {
            self.notch_target = expanded;
            self.notch.retarget_notch(expanded, reduce_motion);
            changed = true;
        }
        if let Some(risk) = card_risk {
            self.card_risk = Some(risk.clone());
            if let Some(height) = card_height.filter(|h| h.is_finite() && *h > 0.0) {
                self.card_height = height;
            }
        }
        let card_visible = card_risk.is_some();
        if card_visible != self.card_target {
            self.card_target = card_visible;
            self.card.retarget_confirm_card(card_visible, reduce_motion);
            changed = true;
        }
        let reply_visible = reply_text
            .as_deref()
            .is_some_and(|text| !text.trim().is_empty());
        if reply_visible {
            self.reply_hold = reply_text;
        }
        if reply_visible != self.reply_target {
            self.reply_target = reply_visible;
            if reply_visible {
                self.reply
                    .retarget(1.0, CueAnimation::reply_in(reduce_motion));
            } else {
                self.reply
                    .retarget(0.0, CueAnimation::reply_out(reduce_motion));
            }
            changed = true;
        }
        // Turning Reduce Motion on mid-flight shortens any active motion to the 0.10 s linear fade
        // from its current value instead of letting the full curve finish.
        if reduce_motion {
            let fade = CueAnimation::reduce_motion_fade();
            if self.notch.is_active() && self.notch.animation() != fade {
                self.notch.retime_animation(fade);
                changed = true;
            }
            if self.retract.is_active() && self.retract.animation() != fade {
                self.retract.retime_animation(fade);
                changed = true;
            }
            if self.card.is_active() && self.card.animation() != fade {
                self.card.retime_animation(fade);
                changed = true;
            }
            if self.reply.is_active() && self.reply.animation() != fade {
                self.reply.retime_animation(fade);
                changed = true;
            }
            if self.pose_blend.is_active() && self.pose_blend.animation() != fade {
                self.pose_blend.retime_animation(fade);
                changed = true;
            }
            let mut bar = self.bar.get();
            if bar.is_active() && bar.progress.animation() != fade {
                bar.progress.retime_animation(fade);
                self.bar.set(bar);
                changed = true;
            }
        }
        changed
    }

    /// Advances the live clock and any in-flight transitions by `dt` seconds (clamped to
    /// [`MAX_ANIMATION_DT`]). Returns `true` when the HUD needs a redraw.
    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        dt: f32,
        expanded: bool,
        card_risk: Option<&SafetyRisk>,
        card_height: Option<f32>,
        reply_text: Option<String>,
        live_pose: bool,
        reduce_motion: bool,
    ) -> bool {
        let target_changed =
            self.sync_targets(expanded, card_risk, card_height, reply_text, reduce_motion);
        let transition_active = self.notch.is_active()
            || self.retract.is_active()
            || self.card.is_active()
            || self.reply.is_active()
            || self.pose_blend.is_active()
            || self.bar.get().is_active();
        if !(transition_active || live_pose) {
            // Idle rest: settle any exit-animation holds, stop the clock and zero the mascot phase.
            let was_running = self.running;
            let holds_changed = self.settle_holds();
            self.running = false;
            let reset_clock = self.elapsed_secs != 0.0;
            self.elapsed_secs = 0.0;
            return was_running || holds_changed || reset_clock || target_changed;
        }
        let dt = if dt.is_finite() && dt > 0.0 {
            dt.min(MAX_ANIMATION_DT)
        } else {
            0.0
        };
        self.elapsed_secs += dt;
        if self.elapsed_secs >= 86_400.0 {
            self.elapsed_secs %= 86_400.0;
        }
        if self.notch.is_active() {
            self.notch.advance(dt);
        }
        if self.retract.is_active() {
            self.retract.advance(dt);
        }
        if self.card.is_active() {
            self.card.advance(dt);
        }
        if self.reply.is_active() {
            self.reply.advance(dt);
        }
        if self.pose_blend.is_active() {
            self.pose_blend.advance(dt);
        }
        let mut bar = self.bar.get();
        if bar.is_active() {
            bar.progress.advance(dt);
            self.bar.set(bar);
        }
        if !self.reply_target && !self.reply.is_active() && self.reply_hold.is_some() {
            self.reply_hold = None;
        }
        let still_transitioning = self.notch.is_active()
            || self.retract.is_active()
            || self.card.is_active()
            || self.reply.is_active()
            || self.pose_blend.is_active()
            || self.bar.get().is_active();
        if !still_transitioning {
            // Clear card/reply exit holds as soon as their slide/fade finishes even while a live
            // mascot pose (e.g. Done with a reply) keeps the 60 fps clock running — otherwise a
            // task that finishes Done right after a Confirm Card keeps reserving the dismissed
            // card's height as a transparent strip below the reply.
            self.settle_holds();
        }
        if !still_transitioning && !live_pose {
            // The last transition just settled and the HUD is back at idle rest: zero the mascot
            // clock on this same final frame so no ticker is needed again.
            self.elapsed_secs = 0.0;
            self.running = false;
            return true;
        }
        self.running = still_transitioning || live_pose;
        true
    }

    /// Synchronizes the mascot's pose morph so tilt and newly revealed accessories blend in over
    /// the 150 ms `morph` curve instead of snapping. Returns `(from_pose, eased_blend 0..=1)`.
    ///
    /// When the HUD clock is not going to tick (settled idle / OS Reduce Motion), the new pose
    /// snaps to its canonical frame so the blend can never stall halfway.
    pub fn sync_pose(
        &mut self,
        pose: CuePose,
        reduce_motion: bool,
        clock_awake: bool,
    ) -> (CuePose, f32) {
        if pose != self.pose {
            self.pose_from = self.pose;
            self.pose = pose;
            if reduce_motion || !clock_awake {
                self.pose_blend = TransitionProgress::settled(1.0);
            } else {
                self.pose_blend =
                    TransitionProgress::transition(0.0, 1.0, CueAnimation::morph(reduce_motion));
            }
        }
        let blend = if self.pose_blend.is_active() {
            self.pose_blend.value().clamp(0.0, 1.0)
        } else {
            1.0
        };
        (self.pose_from, blend)
    }

    /// Clears exit-animation holds once their transitions have settled. Returns `true` when held
    /// state changed (so the window geometry shrinks back to the compact pill on that frame).
    fn settle_holds(&mut self) -> bool {
        let mut changed = false;
        if !self.card_target && !self.card.is_active() {
            if self.card_risk.is_some() {
                self.card_risk = None;
                changed = true;
            }
            if self.card_height != 0.0 {
                self.card_height = 0.0;
                changed = true;
            }
        }
        if !self.reply_target && !self.reply.is_active() && self.reply_hold.is_some() {
            self.reply_hold = None;
            changed = true;
        }
        changed
    }

    /// Starts/retargets the pill's own size transition when the requested `(width, height)`
    /// changes. While the notch is actively retracting (`retract` heading to `0.0`), the bar
    /// freezes its expanded endpoint so `retract` drives a single fluid, strictly monotonic glide
    /// directly into the tucked notch with zero competing double-transforms. Similarly, when
    /// expanding directly from tucked (`retract` starting from `0.0` -> `1.0`), the bar adopts
    /// the target immediately so `retract` alone drives the expand curve without squared-curve
    /// compounding.
    fn sync_bar_target(&self, target_w: f32, target_h: f32) {
        if !target_w.is_finite() || !target_h.is_finite() {
            return;
        }
        let mut bar = self.bar.get();
        if self.retract.is_active() && self.retract.target() < 0.5 {
            // Freeze expanded endpoint at current visible size while retracting into the notch.
            if bar.is_active() {
                let (cur_w, cur_h) = bar.value();
                bar = BarTransition::settled(cur_w, cur_h);
                self.bar.set(bar);
            }
            self.bar_frozen_for_retract.set(true);
            return;
        }
        if self.bar_frozen_for_retract.get() {
            self.bar_frozen_for_retract.set(false);
            if !self.retract.is_active() && self.retract.value() < 0.05 {
                // Retract just settled at tucked (0.0): reset bar silently to target with zero
                // visual jump since `notch_retract_transform` renders tucked_size at p == 0.0.
                bar.from_w = target_w;
                bar.from_h = target_h;
                bar.to_w = target_w;
                bar.to_h = target_h;
                bar.progress = TransitionProgress::settled(1.0);
                bar.generation = bar.generation.wrapping_add(1);
                self.bar.set(bar);
                return;
            }
        }
        if (bar.to_w - target_w).abs() < 0.001 && (bar.to_h - target_h).abs() < 0.001 {
            return;
        }
        let expanding_from_tucked = self.retract.is_active()
            && self.retract.target() > 0.5
            && self.retract.start() < 0.05
            && self.retract.value() < 0.05;
        if expanding_from_tucked {
            // Starting an expand directly from tucked (p == 0.0): adopt target immediately so
            // `retract` alone drives one clean silky glide from tucked -> expanded.
            bar.from_w = target_w;
            bar.from_h = target_h;
            bar.to_w = target_w;
            bar.to_h = target_h;
            bar.progress = TransitionProgress::settled(1.0);
            bar.generation = bar.generation.wrapping_add(1);
            self.bar.set(bar);
            return;
        }
        let from_w = self.rendered_bar_w;
        let from_h = self.rendered_bar_h;
        let is_typing = target_w >= crate::hud::HUD_TYPING_W - 0.5;
        let animation = CueAnimation::state_switch(is_typing, self.reduce_motion);
        let clock_awake = self.running
            || self.notch.is_active()
            || self.retract.is_active()
            || self.card.is_active()
            || self.reply.is_active()
            || self.pose_blend.is_active();
        // Under Reduce Motion with no clock running (no live pose, no notch/card update) there is
        // nothing to drive a frame loop, so settle immediately instead of stalling mid-resize.
        let snap = (self.reduce_motion && !clock_awake)
            || animation.duration <= 0.0
            || ((from_w - target_w).abs() < 0.001 && (from_h - target_h).abs() < 0.001);
        let progress = if snap {
            TransitionProgress::settled(1.0)
        } else {
            TransitionProgress::transition(0.0, 1.0, animation)
        };
        bar.from_w = from_w;
        bar.from_h = from_h;
        bar.to_w = target_w;
        bar.to_h = target_h;
        bar.progress = progress;
        bar.generation = bar.generation.wrapping_add(1);
        self.bar.set(bar);
    }

    /// Bar `(width, height)` for this frame: glides from the last painted bar to `target` with
    /// the CueMotion mode animation while a resize is in flight, otherwise returns `target`.
    pub fn bar_size(&self, target_w: f32, target_h: f32) -> (f32, f32) {
        self.sync_bar_target(target_w, target_h);
        self.bar.get().value()
    }

    /// Records the bar size painted this frame (captured as the start state of the next glide).
    pub fn record_rendered_bar(&mut self, width: f32, height: f32) {
        if width.is_finite() && height.is_finite() {
            self.rendered_bar_w = width;
            self.rendered_bar_h = height;
        }
    }
}

impl CueAppState {
    /// Whether the HUD is showing a live animated pose or an active interaction surface:
    /// one of the six live mascot poses (Listening, Thinking, Acting, Confirming, Done, Error),
    /// the expanded typing / steering bar, push-to-talk, a running task, or a pending Confirm Card.
    ///
    /// `Resting` (or `Paused`) on the collapsed pill with no pending work is the low-CPU idle
    /// state: the animation clock stops completely.
    pub fn live_animation_active(&self) -> bool {
        // A voice failure on the resting pill is rendered with the live Error mascot (`error_label`).
        let resting_voice_error = self.settings.pose == CuePose::Resting
            && self.voice_error.is_some()
            && !self.voice_ptt_active
            && !self.task_running
            && self.pending_guard.is_none();
        pose_is_live(self.settings.pose)
            || resting_voice_error
            || self.hud_expanded
            || self.focused_input == Some(InputField::HudPrompt)
            || self.voice_ptt_active
            || self.task_running
            || self.pending_guard.is_some()
            || self.has_pending_notch_timer()
    }
}

#[cfg(test)]
mod animation_tests {
    use super::*;
    use crate::motion::{CubicBezier, EXIT_MS, FRAME_60FPS_DT, Timing};

    fn sample_risk() -> SafetyRisk {
        SafetyRisk::new(
            "Submitting a checkout, payment, or financial form requires explicit confirmation.",
            "Submit checkout form",
            "Pay now",
        )
    }

    #[test]
    fn idle_resting_state_stops_the_60fps_clock() {
        let state = CueAppState::default();
        assert!(!state.live_animation_active());

        let mut anim = HudAnimationState::default();
        assert!(!anim.wants_animation_clock(false));
        assert!(!anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false));
        assert_eq!(anim.elapsed_secs, 0.0);
        assert!(!anim.wants_animation_clock(false));
    }

    #[test]
    fn repeated_idle_ticks_after_settling_request_no_redraw_and_keep_clock_stopped() {
        let mut anim = HudAnimationState::default();
        // Expand then retract the notch until both transitions settle back at rest.
        anim.tick(0.0, true, None, None, None, false, false);
        for _ in 0..19 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        anim.tick(0.0, false, None, None, None, false, false);
        for _ in 0..16 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        assert!(!anim.wants_animation_clock(false));

        // Every subsequent idle tick is a pure no-op: no redraw, zeroed phase, clock stays off.
        for _ in 0..120 {
            assert!(!anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false));
            assert_eq!(anim.elapsed_secs, 0.0);
            assert!(!anim.wants_animation_clock(false));
        }
    }

    #[test]
    fn active_poses_drive_the_60fps_clock_and_resting_paused_do_not() {
        let mut state = CueAppState::default();
        for pose in [CuePose::Resting, CuePose::Paused] {
            state.settings.pose = pose;
            assert!(!state.live_animation_active(), "{pose:?} must be idle");
        }
        for pose in [
            CuePose::Listening,
            CuePose::Thinking,
            CuePose::Acting,
            CuePose::Confirming,
            CuePose::Done,
            CuePose::Error,
        ] {
            assert!(pose_is_live(pose));
            state.settings.pose = pose;
            assert!(state.live_animation_active(), "{pose:?} must animate");
        }
        // Expanded typing bar / push-to-talk / running task / pending card also keep it live.
        state.settings.pose = CuePose::Resting;
        state.hud_expanded = true;
        assert!(state.live_animation_active());
        state.hud_expanded = false;
        state.voice_ptt_active = true;
        assert!(state.live_animation_active());
        state.voice_ptt_active = false;
        state.task_running = true;
        assert!(state.live_animation_active());
        state.task_running = false;
        state.pending_guard = Some(PendingGuard {
            source: GuardSource::Demo(DemoAction::StripePlaceOrder),
            risk: sample_risk(),
        });
        assert!(state.live_animation_active());

        let mut anim = HudAnimationState::default();
        assert!(anim.tick(FRAME_60FPS_DT, false, None, None, None, true, false));
        assert!(anim.wants_animation_clock(true));
        assert!((anim.elapsed_secs - FRAME_60FPS_DT).abs() < 1e-6);
        // Frame deltas are clamped so a sleep/wake hitch cannot jump the mascot phase.
        anim.tick(5.0, false, None, None, None, true, false);
        assert!((anim.elapsed_secs - (FRAME_60FPS_DT + MAX_ANIMATION_DT)).abs() < 1e-5);
    }

    #[test]
    fn notch_expands_in_200ms_and_retracts_in_150ms_at_60fps() {
        let mut anim = HudAnimationState::default();
        assert_eq!(anim.notch_progress(), 0.0);

        // Expand: Weighted Silk 0.30 s (Timing::NOTCH_EXPAND).
        assert!(anim.tick(0.0, true, None, None, None, false, false));
        assert!(anim.notch.is_active());
        assert_eq!(anim.notch.animation().duration, Timing::NOTCH_EXPAND);
        assert_eq!(anim.notch.animation().curve, CubicBezier::SILK_OUT);
        for _ in 0..9 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        let mid = anim.notch_progress();
        assert!(mid > 0.4 && mid < 1.0, "mid-expand progress was {mid}");
        for _ in 0..10 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        assert_eq!(anim.notch_progress(), 1.0);
        assert!(!anim.notch.is_active());

        // Retract: Weighted Silk 0.24 s (Timing::NOTCH_RETRACT).
        assert!(anim.tick(0.0, false, None, None, None, false, false));
        assert!(anim.notch.is_active());
        assert_eq!(anim.notch.animation().duration, Timing::NOTCH_RETRACT);
        assert_eq!(anim.notch.animation().curve, CubicBezier::SILK_RETRACT);
        for _ in 0..14 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        assert!(anim.notch_progress() > 0.0);
        anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        assert_eq!(anim.notch_progress(), 0.0);
        assert!(!anim.notch.is_active());
        // The settling frame zeroes the mascot clock and stops the 60 fps ticker: next tick is quiet.
        assert_eq!(anim.elapsed_secs, 0.0);
        assert!(!anim.wants_animation_clock(false));
        assert!(!anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false));
    }

    #[test]
    fn confirm_card_slides_in_in_180ms_and_holds_geometry_until_slide_out_ends() {
        let risk = sample_risk();
        let card_h = 212.0;
        let mut anim = HudAnimationState::default();

        // Slide-in: fastStart 180 ms.
        assert!(anim.tick(0.0, false, Some(&risk), Some(card_h), None, false, false));
        assert!(anim.card.is_active());
        assert_eq!(anim.card.animation().duration, Timing::PANEL);
        assert_eq!(anim.card.animation().curve, CubicBezier::FAST_START);
        assert_eq!(anim.card_height, card_h);
        assert!(anim.card_risk.is_some());
        assert_eq!(anim.card.value(), 0.0);
        for _ in 0..11 {
            anim.tick(
                FRAME_60FPS_DT,
                false,
                Some(&risk),
                Some(card_h),
                None,
                false,
                false,
            );
        }
        assert_eq!(anim.card.value(), 1.0);
        assert!(!anim.card.is_active());

        // Dismissal: pending guard gone → slide-out 140 ms; the risk + height are held meanwhile so
        // the window never clips the outgoing card.
        anim.tick(0.0, false, None, None, None, false, false);
        assert!(anim.card.is_active());
        assert_eq!(anim.card.animation().duration, EXIT_MS / 1000.0);
        assert_eq!(anim.card.animation().curve, CubicBezier::EXIT);
        assert!(anim.card_risk.is_some());
        assert_eq!(anim.card_height, card_h);
        for _ in 0..8 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        assert!(anim.card.value() > 0.0);
        assert!(anim.card_risk.is_some());
        anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        assert_eq!(anim.card.value(), 0.0);
        assert!(!anim.card.is_active());
        assert!(anim.card_risk.is_none());
        assert_eq!(anim.card_height, 0.0);
    }

    #[test]
    fn confirm_card_height_clears_when_live_done_pose_keeps_clock_running() {
        let risk = sample_risk();
        let card_h = 212.0;
        let mut anim = HudAnimationState::default();
        let reply = Some("Closed the Untitled document.".to_string());

        // Confirming: the card is fully slid in while the live Confirming pose runs the clock.
        anim.tick(0.0, true, Some(&risk), Some(card_h), None, true, false);
        for _ in 0..12 {
            anim.tick(
                FRAME_60FPS_DT,
                true,
                Some(&risk),
                Some(card_h),
                None,
                true,
                false,
            );
        }
        assert!(anim.card_risk.is_some());
        assert_eq!(anim.card_height, card_h);
        assert!(!anim.card.is_active());

        // Allow → guard clears and the task finishes Done with a reply. The Done mascot is a live
        // pose, so the ticker keeps running; the dismissed card's held height must still clear.
        anim.tick(0.0, true, None, None, reply.clone(), true, false);
        for _ in 0..12 {
            anim.tick(FRAME_60FPS_DT, true, None, None, reply.clone(), true, false);
        }
        assert!(!anim.card.is_active());
        assert!(
            anim.card_risk.is_none(),
            "dismissed card risk must clear even while the Done pose animates"
        );
        assert_eq!(
            anim.card_height, 0.0,
            "dismissed card height must not stay reserved under the reply"
        );

        // The settled ambient window is the reply canvas (456 × 224), not reply + stale card.
        let mut state = CueAppState::default();
        state.settings.pose = CuePose::Done;
        state.status_message = "Closed the Untitled document.".to_string();
        let window = crate::hud::ambient_window_size_animated(&state, &anim);
        assert_eq!(window, crate::hud::ambient_window_size(&state));
        assert_eq!(
            window.1,
            crate::hud::hud_top_inset()
                + crate::hud::HUD_EXPANDED_H
                + crate::hud::HUD_SHADOW_PAD_BOTTOM
        );
    }

    #[test]
    fn bar_glides_from_rendered_size_to_target_and_back() {
        let mut anim = HudAnimationState::default();
        anim.record_rendered_bar(264.0, 40.0);

        // A target change starts the silky mode transition from the painted bar (220 ms
        // notchExpand SILK_OUT when opening typing) instead of snapping to 456 × 48.
        assert_eq!(anim.bar_size(456.0, 48.0), (264.0, 40.0));
        assert!(anim.bar_is_animating());
        assert_eq!(anim.bar_animation().duration, Timing::NOTCH_EXPAND);
        assert_eq!(anim.bar_animation().curve, CubicBezier::SILK_OUT);

        for _ in 0..9 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
            let (w, h) = anim.bar_size(456.0, 48.0);
            anim.record_rendered_bar(w, h);
        }
        let (w, h) = anim.bar_size(456.0, 48.0);
        assert!(w > 264.0 && w < 456.0, "mid-expand width was {w}");
        assert!(h > 40.0 && h < 48.0, "mid-expand height was {h}");
        for _ in 0..10 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        assert_eq!(anim.bar_size(456.0, 48.0), (456.0, 48.0));
        assert!(!anim.bar_is_animating());

        // Retract: starts from the last painted bar (456 × 48) with the 150 ms morph curve and
        // lands on the compact pill.
        anim.record_rendered_bar(456.0, 48.0);
        assert_eq!(anim.bar_size(264.0, 40.0), (456.0, 48.0));
        assert_eq!(anim.bar_animation().duration, Timing::MORPH);
        for _ in 0..4 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        let (w, h) = anim.bar_size(264.0, 40.0);
        assert!(w > 264.0 && w < 456.0, "mid-retract width was {w}");
        assert!(h > 40.0 && h < 48.0, "mid-retract height was {h}");
        for _ in 0..6 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        assert_eq!(anim.bar_size(264.0, 40.0), (264.0, 40.0));
        assert!(!anim.bar_is_animating());
    }

    #[test]
    fn bar_resize_animates_mode_changes_even_when_notch_is_settled() {
        // Typing ↔ Working inside an expanded HUD: notch is already at 1.0, only the bar changes.
        let mut anim = HudAnimationState::default();
        anim.tick(0.0, true, None, None, None, false, false);
        for _ in 0..19 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        assert_eq!(anim.notch_progress(), 1.0);
        assert_eq!(anim.bar_size(456.0, 80.0), (185.0, 72.0));
        for _ in 0..5 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        let (w, h) = anim.bar_size(456.0, 80.0);
        assert!(w > 185.0 && w < 456.0, "mid typing resize width {w}");
        assert!(h > 72.0 && h < 80.0, "mid typing resize height {h}");

        // Retargeting back to Working mid-flight continues from the painted size, no jump.
        anim.record_rendered_bar(w, h);
        assert_eq!(anim.bar_size(185.0, 72.0), (w, h));
        for _ in 0..3 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        let (w2, h2) = anim.bar_size(185.0, 72.0);
        assert!(w2 <= w && h2 <= h, "retarget jumped forward: {w2}×{h2}");
        for _ in 0..10 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        assert_eq!(anim.bar_size(185.0, 72.0), (185.0, 72.0));
    }

    #[test]
    fn paused_bar_width_animates_between_working_and_paused() {
        let mut anim = HudAnimationState::default();
        assert_eq!(anim.bar_size(185.0, 72.0), (185.0, 72.0));
        assert!(!anim.bar_is_animating());
        assert_eq!(anim.bar_size(344.0, 72.0), (185.0, 72.0));
        assert!(anim.bar_is_animating());
        assert_eq!(anim.bar_animation().duration, Timing::MORPH);
        for _ in 0..4 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        let (w, _) = anim.bar_size(344.0, 72.0);
        assert!(w > 185.0 && w < 344.0, "mid pause resize width {w}");
        for _ in 0..6 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        assert_eq!(anim.bar_size(344.0, 72.0), (344.0, 72.0));
        assert!(
            !anim.wants_animation_clock(false),
            "the clock stops once the resize settles"
        );
    }

    #[test]
    fn reduce_motion_uses_short_linear_fades() {
        let mut anim = HudAnimationState::default();
        anim.tick(0.0, true, None, None, None, false, true);
        let notch = anim.notch.animation();
        assert_eq!(notch.duration, Timing::REDUCE_MOTION_FADE);
        assert_eq!(notch.curve, CubicBezier::LINEAR);
        let _ = anim.notch_progress();
    }

    #[test]
    fn reduce_motion_retimes_an_in_flight_transition_from_its_current_value() {
        let mut anim = HudAnimationState::default();
        anim.tick(0.0, true, None, None, None, false, false);
        for _ in 0..6 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        let mid = anim.notch_progress();
        assert!(mid > 0.5 && mid < 1.0);

        // OS Reduce Motion flips on mid-flight: same value, retimed to 100 ms linear fade.
        anim.tick(0.0, true, None, None, None, false, true);
        assert_eq!(anim.notch.animation(), CueAnimation::reduce_motion_fade());
        assert!(anim.notch.is_active());
        assert!((anim.notch_progress() - mid).abs() < 1e-6, "retime jumped");
        for _ in 0..6 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, true);
        }
        assert_eq!(anim.notch_progress(), 1.0);
        assert!(!anim.notch.is_active());
    }

    #[test]
    fn reply_fades_in_with_140ms_fast_start_and_out_with_100ms_exit() {
        let mut anim = HudAnimationState::default();
        let text = Some("Opened YouTube and searched for lofi beats.".to_string());
        assert!(anim.tick(0.0, true, None, None, text.clone(), true, false));
        assert!(anim.reply.is_active());
        assert_eq!(anim.reply.animation().duration, Timing::OVERLAY_IN);
        assert_eq!(anim.reply.animation().curve, CubicBezier::FAST_START);
        assert_eq!(
            anim.visible_reply(),
            Some("Opened YouTube and searched for lofi beats.")
        );
        assert_eq!(anim.reply.value(), 0.0);
        for _ in 0..5 {
            anim.tick(FRAME_60FPS_DT, true, None, None, text.clone(), true, false);
        }
        let mid = anim.reply.value();
        assert!(mid > 0.5 && mid < 1.0, "reply mid opacity {mid}");
        for _ in 0..5 {
            anim.tick(FRAME_60FPS_DT, true, None, None, text.clone(), true, false);
        }
        assert_eq!(anim.reply.value(), 1.0);
        assert!(!anim.reply.is_active());

        // Typing hides the reply: fade out with the 100 ms exit curve while keeping the copy.
        anim.tick(0.0, true, None, None, None, true, false);
        assert!(anim.reply.is_active());
        assert_eq!(anim.reply.animation().duration, Timing::OVERLAY_OUT);
        assert_eq!(anim.reply.animation().curve, CubicBezier::EXIT);
        assert!(anim.visible_reply().is_some());
        for _ in 0..7 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, true, false);
        }
        assert_eq!(anim.reply.value(), 0.0);
        assert!(!anim.reply.is_active());
        assert_eq!(anim.visible_reply(), None);
        assert!(anim.reply_hold.is_none());
    }

    #[test]
    fn pose_morph_blends_tilt_from_previous_pose_and_honors_clock_and_reduce_motion() {
        let mut anim = HudAnimationState::default();
        let (from, blend) = anim.sync_pose(CuePose::Listening, false, true);
        assert_eq!(from, CuePose::Resting);
        assert_eq!(blend, 0.0);
        assert!(anim.pose_blend.is_active());
        assert!(anim.wants_animation_clock(false));
        for _ in 0..5 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        let (from, blend) = anim.sync_pose(CuePose::Listening, false, true);
        assert_eq!(from, CuePose::Resting);
        assert!(blend > 0.5 && blend < 1.0);
        for _ in 0..6 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        assert!(!anim.pose_blend.is_active());
        let (_, blend) = anim.sync_pose(CuePose::Listening, false, true);
        assert_eq!(blend, 1.0);

        // Without a running clock (settled idle) or under Reduce Motion the pose snaps.
        let mut idle = HudAnimationState::default();
        let (from, blend) = idle.sync_pose(CuePose::Paused, true, false);
        assert_eq!(from, CuePose::Resting);
        assert_eq!(blend, 1.0);
        assert!(!idle.pose_blend.is_active());
    }

    #[test]
    fn resting_voice_error_keeps_the_error_mascot_clock_running() {
        let mut state = CueAppState::default();
        assert!(!state.live_animation_active());
        state.voice_error = Some("Microphone unavailable".to_string());
        assert!(state.live_animation_active());
        // A stale wake-monitor error never animates while a task is already live elsewhere.
        state.task_running = true;
        assert!(state.live_animation_active());
        state.task_running = false;
        state.voice_ptt_active = true;
        assert!(state.live_animation_active());
        state.voice_ptt_active = false;
        state.voice_error = None;
        assert!(!state.live_animation_active());
    }
}

#[cfg(test)]
mod popover_state_tests {
    use super::*;

    #[test]
    fn effort_levels_match_swift_names_details_and_stepping() {
        assert_eq!(
            EffortLevel::ALL.map(EffortLevel::label),
            ["Fast", "Balanced", "Thorough"]
        );
        assert_eq!(
            EffortLevel::default(),
            EffortLevel::Balanced,
            "Swift standard effort is Balanced"
        );
        assert_eq!(
            EffortLevel::Balanced.detail(),
            "Thinks a little before every step."
        );
        assert_eq!(
            EffortLevel::ALL.map(EffortLevel::seed_key),
            [
                "menubar.effort.Fast",
                "menubar.effort.Balanced",
                "menubar.effort.Thorough"
            ]
        );
        assert_eq!(EffortLevel::Fast.stepped(-1), EffortLevel::Fast);
        assert_eq!(EffortLevel::Fast.stepped(1), EffortLevel::Balanced);
        assert_eq!(EffortLevel::Balanced.stepped(1), EffortLevel::Thorough);
        assert_eq!(EffortLevel::Thorough.stepped(1), EffortLevel::Thorough);

        let mut state = CueAppState::default();
        assert_eq!(state.effort, EffortLevel::Balanced);
        assert!(state.step_effort(-5));
        assert_eq!(state.effort, EffortLevel::Fast);
        assert!(!state.step_effort(-5));
        assert!(state.step_effort(1));
        assert_eq!(state.effort, EffortLevel::Balanced);
        state.set_effort(EffortLevel::Thorough);
        assert_eq!(state.effort, EffortLevel::Thorough);
        let prefs = state.ui_preferences();
        assert_eq!(prefs.effort, PersistedEffort::Thorough);
        let mut reloaded = CueAppState::default();
        reloaded.apply_loaded_config(
            cue_core::AppSettings::default(),
            prefs,
            false,
            false,
            LocalSttStatus::default(),
        );
        assert_eq!(reloaded.effort, EffortLevel::Thorough);
    }

    #[test]
    fn popover_header_pose_and_status_line_track_listening_and_pose() {
        let mut state = CueAppState::default();
        // Listening enabled + resting → awake mascot and "Ready".
        assert!(state.wake_word_enabled);
        assert_eq!(state.popover_mascot_pose(), CuePose::Resting);
        assert_eq!(state.popover_status_line(), "Ready");

        // Listening off → sleeping mascot + "Listening is off".
        state.wake_word_enabled = false;
        assert_eq!(state.popover_mascot_pose(), CuePose::Paused);
        assert_eq!(state.popover_status_line(), "Listening is off");

        state.wake_word_enabled = true;
        state.set_pose(CuePose::Listening);
        assert_eq!(state.popover_mascot_pose(), CuePose::Listening);
        assert_eq!(state.popover_status_line(), "Listening…");

        state.set_pose(CuePose::Thinking);
        assert_eq!(state.popover_status_line(), "Working…");
        state.set_pose(CuePose::Acting);
        assert_eq!(state.popover_status_line(), "Working…");
        state.set_pose(CuePose::Confirming);
        assert_eq!(state.popover_status_line(), "Waiting for you to confirm");
        state.set_pose(CuePose::Done);
        assert_eq!(state.popover_status_line(), "Done");
        state.set_pose(CuePose::Error);
        assert_eq!(state.popover_status_line(), "Something went wrong");
        state.set_pose(CuePose::Paused);
        assert_eq!(state.popover_mascot_pose(), CuePose::Paused);
        assert_eq!(state.popover_status_line(), "Paused");
    }

    #[test]
    fn session_row_remembers_last_time_then_new_session_resets() {
        let mut state = CueAppState::default();
        assert_eq!(state.session_state_label(), "Remembers last time");
        state.record_session_turn();
        assert_eq!(state.session_state_label(), "1 turn");
        state.record_session_turn();
        assert_eq!(state.session_state_label(), "2 turns");
        state.start_new_session();
        assert_eq!(state.session_state_label(), "Fresh session");
        assert_eq!(state.session_turns, 0);
        assert!(
            state
                .live_log
                .iter()
                .any(|line| line.contains("New session"))
        );
    }

    #[test]
    fn rolling_usage_ledger_aggregates_thirty_days_and_formats_dollars() {
        let mut ledger = RollingUsageLedger::default();
        ledger.record(100, 0.20);
        ledger.record(100, 0.12);
        ledger.record(129, 0.30);
        // Inclusive window 100..=129: day 100 (twice) + day 129 → $0.62 over 3 events.
        assert!((ledger.aggregate_last_days(129, 30).0 - 0.62).abs() < 1e-9);
        assert_eq!(ledger.aggregate_last_days(129, 30).1, 3);
        ledger.record(130, 0.50); // recording today prunes day 100 (window 101..=130)
        assert!((ledger.aggregate_last_days(130, 30).0 - 0.80).abs() < 1e-9);
        assert_eq!(ledger.aggregate_last_days(130, 30).1, 2);
        // Day 129 falls out once today reaches day 159 (inclusive window starts at day 130).
        assert!((ledger.aggregate_last_days(158, 30).0 - 0.80).abs() < 1e-9);
        assert!((ledger.aggregate_last_days(159, 30).0 - 0.50).abs() < 1e-9);
        // Recording on a new day prunes buckets older than 30 days.
        ledger.record(200, 0.25);
        assert_eq!(ledger.buckets().len(), 1);
        assert_eq!(ledger.buckets()[0].day, 200);

        assert_eq!(format_dollars(0.0), "$0.00");
        assert_eq!(format_dollars(-1.0), "$0.00");
        assert_eq!(format_dollars(f64::NAN), "$0.00");
        assert_eq!(format_dollars(0.001), "<$0.01");
        assert_eq!(format_dollars(0.62), "$0.62");
        assert_eq!(format_dollars(1.239), "$1.24");

        assert_eq!(
            parse_estimated_model_cost("Estimated model cost: $0.010000"),
            Some(0.01)
        );
        assert_eq!(parse_estimated_model_cost("Tokens: 10 input"), None);
        assert_eq!(
            parse_estimated_model_cost("Estimated model cost: oops"),
            None
        );
    }

    #[test]
    fn popover_spend_label_and_model_title_match_swift_copy() {
        let mut state = CueAppState::default();
        assert_eq!(state.popover_spend_label(), "$0.00 in 30 days");
        let today = current_utc_day_index();
        state.record_usage(0.62, today);
        assert!(state.has_monthly_usage(today));
        assert_eq!(state.popover_spend_label(), "$0.62 in 30 days");
        assert!((state.monthly_spend_usd(today) - 0.62).abs() < 1e-9);
        assert!(state.session_spend_usd > 0.61);

        assert_eq!(
            display_model_name("deepseek/deepseek-v4.1-flash-1214"),
            "Deepseek V4.1 Flash 1214"
        );
        assert_eq!(display_model_name("claude-haiku-5-5"), "Claude Haiku 5.5");
        assert_eq!(
            display_model_name("anthropic/claude-haiku-4.5"),
            "Claude Haiku 4.5"
        );
        assert_eq!(display_model_name("openai/gpt-6.1-terra"), "GPT-6.1 Terra");
        assert_eq!(display_model_name("gpt-6-luna"), "GPT-6 Luna");
        assert_eq!(
            display_model_name("claude-sonnet-4-20250929"),
            "Claude Sonnet 4"
        );
        assert_eq!(display_model_name(""), "");

        assert_eq!(state.model_title(), "Deepseek V4.1 Flash 1214 · OpenRouter");
        state.select_provider(ModelProvider::Anthropic);
        assert_eq!(state.model_title(), "Claude Sonnet 5.6 · Anthropic");
    }
}

#[cfg(test)]
mod hud_state_tests {
    use super::*;

    fn sample_risk() -> SafetyRisk {
        SafetyRisk::new(
            "Submitting a checkout, payment, or financial form requires explicit confirmation.",
            "Submit checkout form",
            "Pay now",
        )
    }

    #[test]
    fn focusing_the_hud_prompt_always_expands_the_typing_drawer() {
        let mut state = CueAppState::default();
        assert!(!state.hud_expanded);
        state.set_focused_input(Some(InputField::HudPrompt));
        assert!(state.hud_expanded);
        assert_eq!(state.focused_input, Some(InputField::HudPrompt));

        // Settings focus never forces the HUD open.
        let mut settings = CueAppState::default();
        settings.set_focused_input(Some(InputField::SettingsApiKey));
        assert!(!settings.hud_expanded);
    }

    #[test]
    fn prepare_type_mode_preserves_done_reply_and_clears_voice_capture() {
        let mut state = CueAppState::default();
        state.settings.pose = CuePose::Done;
        state.status_message = "Opened YouTube and searched for lofi beats.".to_string();
        state.voice_ptt_active = true;
        state.voice_partial = "hello".to_string();

        state.prepare_type_mode();
        assert!(state.hud_expanded);
        assert_eq!(state.focused_input, Some(InputField::HudPrompt));
        assert!(!state.voice_ptt_active);
        assert!(state.voice_partial.is_empty());
        assert_eq!(
            state.status_message, "Opened YouTube and searched for lofi beats.",
            "cancelling typing must not destroy the finished reply copy"
        );

        // Escape path: clear focus + collapse brings the Done reply back.
        state.set_focused_input(None);
        state.collapse_hud_if_idle();
        assert!(!state.hud_expanded);
        assert_eq!(state.settings.pose, CuePose::Done);
        assert_eq!(
            state.status_message,
            "Opened YouTube and searched for lofi beats."
        );
    }

    #[test]
    fn beginning_voice_listen_releases_stale_prompt_focus_and_defers_collapse() {
        let mut state = CueAppState::default();
        state.prepare_type_mode();
        state.begin_voice_listen();
        assert_eq!(state.focused_input, None);
        assert!(state.voice_ptt_active);
        assert!(state.hud_expanded);
        state.set_focused_input(None);
        state.collapse_hud_if_idle();
        assert!(
            state.hud_expanded,
            "active push-to-talk must keep the listening surface open"
        );
        state.end_voice_listen(true);
        assert!(!state.hud_expanded);
        assert_eq!(state.settings.pose, CuePose::Resting);

        // Typing → mic → voice end: even if the caller passes collapse_if_idle=false (HUD was
        // already expanded), taking over from a focused prompt still collapses the unfocused
        // drawer when the microphone closes.
        let mut from_typing = CueAppState::default();
        from_typing.prepare_type_mode();
        from_typing.begin_voice_listen();
        assert!(from_typing.voice_collapse_after_listen);
        from_typing.end_voice_listen(false);
        assert!(!from_typing.hud_expanded);
        assert_eq!(from_typing.focused_input, None);
    }

    #[test]
    fn stop_action_is_a_noop_on_idle_and_clears_stale_voice_errors() {
        let mut state = CueAppState {
            voice_error: Some("Microphone unavailable".to_string()),
            status_message: "Voice unavailable: see Settings".to_string(),
            ..CueAppState::default()
        };
        state.stop_action();
        assert!(
            state.history.is_empty(),
            "idle stop must not add an undo chip"
        );
        assert!(state.voice_error.is_none());
        assert_eq!(state.settings.pose, CuePose::Resting);
        assert_eq!(state.status_message, CuePose::Resting.status_line());

        // Real active work still records the stop for the Undo chip.
        state.set_pose(CuePose::Acting);
        state.stop_action();
        assert_eq!(state.history.len(), 2); // Pose changed + Stopped active task
        assert_eq!(
            state.history.last().unwrap().description,
            "Stopped active task"
        );
        assert_eq!(state.status_message, "Stopped. Cue is ready.");
    }

    #[test]
    fn undoing_a_stop_never_resurrects_a_phantom_working_pose() {
        let mut state = CueAppState::default();
        state.set_pose(CuePose::Acting);
        state.stop_action();
        assert_eq!(state.settings.pose, CuePose::Resting);
        assert!(state.undo_last_action());
        assert_eq!(
            state.settings.pose,
            CuePose::Resting,
            "no live task exists behind an Undo of Stop"
        );
        assert!(!state.live_animation_active());

        // Explicit pose previews (dev shortcuts) still undo to their previous pose.
        let mut preview = CueAppState::default();
        preview.set_pose(CuePose::Error);
        assert!(preview.undo_last_action());
        assert_eq!(preview.settings.pose, CuePose::Resting);
    }

    #[test]
    fn denying_a_live_confirmation_returns_to_the_hud_view() {
        let mut state = CueAppState::default();
        state.set_live_pending_guard(
            42,
            ActionStep::new(ActionKind::Click, "Pay now"),
            sample_risk(),
        );
        assert_eq!(state.active_view, AppView::ConfirmCard);
        assert_eq!(state.settings.pose, CuePose::Confirming);
        let (handled, request_id) = state.deny_pending_with_request_id();
        assert!(handled);
        assert_eq!(request_id, Some(42));
        assert_eq!(state.active_view, AppView::Hud);
        assert_eq!(state.settings.pose, CuePose::Resting);
        assert!(state.pending_guard.is_none());
    }

    #[test]
    fn end_voice_listen_does_not_erase_didnt_catch_message() {
        let mut state = CueAppState::default();
        state.begin_voice_listen();
        state.voice_ptt_active = false;
        state.settings.pose = CuePose::Resting;
        state.status_message = "Cue didn't catch that, try again.".to_string();
        state.end_voice_listen(true);
        assert_eq!(state.status_message, "Cue didn't catch that, try again.");
    }

    #[test]
    fn notch_hover_dwell_80ms_and_collapse_hold_350ms() {
        let t0 = Instant::now();
        let mut state = CueAppState::default();
        assert!(state.hud_retracted, "idle HUD starts retracted in notch");
        assert!(!state.notch_hovered);
        assert!(!state.has_pending_notch_timer());

        // Sweeping across the notch for < 80 ms never opens it.
        assert!(state.set_notch_hovered(true, t0));
        assert!(state.has_pending_notch_timer());
        assert!(!state.tick_notch_retract(t0 + Duration::from_millis(50)));
        assert!(state.hud_retracted);
        assert!(state.set_notch_hovered(false, t0 + Duration::from_millis(60)));
        assert!(!state.has_pending_notch_timer());
        assert!(!state.tick_notch_retract(t0 + Duration::from_millis(200)));
        assert!(state.hud_retracted);

        // Dwelling on the notch for >= 80 ms expands it.
        let t1 = t0 + Duration::from_millis(300);
        assert!(state.set_notch_hovered(true, t1));
        assert!(!state.tick_notch_retract(t1 + Duration::from_millis(79)));
        assert!(state.hud_retracted);
        assert!(state.tick_notch_retract(t1 + Duration::from_millis(80)));
        assert!(!state.hud_retracted);
        assert!(!state.has_pending_notch_timer());

        // Pointer leaves: holds open for 350 ms; re-entering before 350 ms cancels collapse.
        let t2 = t1 + Duration::from_millis(200);
        assert!(state.set_notch_hovered(false, t2));
        assert!(state.has_pending_notch_timer());
        assert!(!state.tick_notch_retract(t2 + Duration::from_millis(200)));
        assert!(!state.hud_retracted);
        assert!(state.set_notch_hovered(true, t2 + Duration::from_millis(250)));
        assert!(!state.has_pending_notch_timer());
        assert!(!state.tick_notch_retract(t2 + Duration::from_millis(800)));
        assert!(!state.hud_retracted);

        // Leaving again and waiting >= 350 ms retracts cleanly back into the notch.
        let t3 = t2 + Duration::from_millis(900);
        assert!(state.set_notch_hovered(false, t3));
        assert!(!state.tick_notch_retract(t3 + Duration::from_millis(349)));
        assert!(!state.hud_retracted);
        assert!(state.tick_notch_retract(t3 + Duration::from_millis(350)));
        assert!(state.hud_retracted);
        assert!(!state.has_pending_notch_timer());
    }

    #[test]
    fn active_states_hold_hud_expanded_then_retract_after_350ms_when_idle() {
        let t0 = Instant::now();
        let mut state = CueAppState::default();
        assert!(state.hud_retracted);

        // Active poses immediately expand out of the notch without waiting for hover.
        for pose in [
            CuePose::Listening,
            CuePose::Thinking,
            CuePose::Acting,
            CuePose::Confirming,
            CuePose::Error,
            CuePose::Paused,
        ] {
            state.set_hud_retracted_immediately(true);
            state.settings.pose = pose;
            assert!(state.hud_needs_expanded(), "{pose:?} must hold expanded");
            assert!(state.tick_notch_retract(t0));
            assert!(!state.hud_retracted, "{pose:?} must expand immediately");
        }

        // Done with a reply holds expanded.
        state.set_hud_retracted_immediately(true);
        state.settings.pose = CuePose::Done;
        state.status_message = "Opened Calculator.".to_string();
        assert!(state.hud_needs_expanded());
        assert!(state.tick_notch_retract(t0));
        assert!(!state.hud_retracted);

        // Returning to idle Resting starts the 350 ms hold, then retracts.
        state.settings.pose = CuePose::Resting;
        state.status_message = CuePose::Resting.status_line().to_string();
        assert!(!state.hud_needs_expanded());
        assert!(!state.tick_notch_retract(t0 + Duration::from_millis(10)));
        assert!(
            !state.hud_retracted,
            "must hold open for 350 ms after active work"
        );
        assert!(state.has_pending_notch_timer());
        assert!(!state.tick_notch_retract(t0 + Duration::from_millis(359)));
        assert!(!state.hud_retracted);
        assert!(state.tick_notch_retract(t0 + Duration::from_millis(360)));
        assert!(state.hud_retracted);
        assert!(!state.has_pending_notch_timer());

        // Typing mode holds expanded even when not hovered.
        state.prepare_type_mode();
        assert!(!state.hud_retracted);
        assert!(state.hud_needs_expanded());
        assert!(
            state.live_animation_active(),
            "focused typing keeps caret blink clock alive"
        );
        state.cancel_prompt_input();
        assert!(!state.hud_needs_expanded());
        assert!(
            !state.live_animation_active(),
            "idle clock stops once unfocused"
        );
    }

    #[test]
    fn hud_animation_retract_uses_notch_expand_and_retract_curves_and_respects_reduce_motion() {
        use crate::motion::{CubicBezier, FRAME_60FPS_DT, Timing};

        let mut anim = HudAnimationState::default();
        assert_eq!(anim.retract_progress(), 0.0);
        assert!(!anim.wants_animation_clock(false));

        // Expand out of notch: Weighted Silk 0.30 s.
        assert!(anim.sync_retract(false, false));
        assert!(anim.retract.is_active());
        assert_eq!(anim.retract.animation().curve, CubicBezier::SILK_OUT);
        assert_eq!(anim.retract.animation().duration, Timing::NOTCH_EXPAND);
        assert!(anim.wants_animation_clock(false));
        for _ in 0..19 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        assert_eq!(anim.retract_progress(), 1.0);
        assert!(!anim.retract.is_active());

        // Retract back into notch: Weighted Silk 0.24 s.
        assert!(anim.sync_retract(true, false));
        assert!(anim.retract.is_active());
        assert_eq!(anim.retract.animation().curve, CubicBezier::SILK_RETRACT);
        assert_eq!(anim.retract.animation().duration, Timing::NOTCH_RETRACT);
        for _ in 0..16 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        assert_eq!(anim.retract_progress(), 0.0);
        assert!(!anim.retract.is_active());
        assert!(!anim.wants_animation_clock(false));

        // Reduce Motion uses linear 0.10 s fade.
        assert!(anim.sync_retract(false, true));
        assert_eq!(anim.retract.animation().curve, CubicBezier::LINEAR);
        assert_eq!(
            anim.retract.animation().duration,
            Timing::REDUCE_MOTION_FADE
        );
    }

    #[test]
    fn prompt_cursor_editing_supports_arrows_backspace_paste_select_all_submit_and_cancel() {
        let mut state = CueAppState::default();
        state.prepare_type_mode();
        assert_eq!(state.focused_input, Some(InputField::HudPrompt));
        assert_eq!(state.effective_prompt_cursor(), 0);
        assert_eq!(state.prompt_text_parts(), ("", ""));

        // Type text and move cursor left/right.
        state.insert_prompt_text("Open Safari");
        assert_eq!(state.prompt_input, "Open Safari");
        assert_eq!(state.effective_prompt_cursor(), 11);
        assert_eq!(state.prompt_text_parts(), ("Open Safari", ""));

        for _ in 0..6 {
            assert!(state.move_prompt_cursor_left());
        }
        assert_eq!(state.effective_prompt_cursor(), 5);
        assert_eq!(state.prompt_text_parts(), ("Open ", "Safari"));

        // Insert mid-string and backspace mid-string.
        state.insert_prompt_text("my ");
        assert_eq!(state.prompt_input, "Open my Safari");
        assert_eq!(state.prompt_text_parts(), ("Open my ", "Safari"));
        assert!(state.backspace_prompt());
        assert_eq!(state.prompt_input, "Open mySafari");
        assert_eq!(state.prompt_text_parts(), ("Open my", "Safari"));

        // Paste (Cmd+V) inserts at cursor and preserves normalized newlines for multiline input.
        assert!(state.paste_into_focused_input(" new\r\n"));
        assert_eq!(state.prompt_input, "Open my new\nSafari");
        assert_eq!(state.prompt_text_parts(), ("Open my new\n", "Safari"));

        // Backspace removes the newline cleanly; insert space to continue on one line.
        assert!(state.backspace_prompt());
        state.insert_prompt_text(" ");
        assert_eq!(state.prompt_input, "Open my new Safari");
        assert_eq!(state.prompt_text_parts(), ("Open my new ", "Safari"));

        // Move right to end; moving past end returns false.
        for _ in 0..6 {
            assert!(state.move_prompt_cursor_right());
        }
        assert!(!state.move_prompt_cursor_right());
        assert_eq!(state.effective_prompt_cursor(), 18);

        // Forward Delete (Delete key) removes character after caret.
        assert!(state.move_prompt_cursor_home());
        assert_eq!(state.effective_prompt_cursor(), 0);
        assert!(state.delete_prompt());
        assert_eq!(state.prompt_input, "pen my new Safari");
        state.insert_prompt_text("O");
        assert_eq!(state.prompt_input, "Open my new Safari");
        assert!(state.move_prompt_cursor_end());
        assert!(!state.delete_prompt(), "delete at end is a no-op");

        // Cmd+A + Cmd+C / Cmd+X copy and cut the full selection.
        assert_eq!(state.selected_prompt_text(), None);
        assert!(state.select_all_prompt());
        assert_eq!(state.selected_prompt_text(), Some("Open my new Safari"));
        let cut = state.cut_selected_prompt();
        assert_eq!(cut.as_deref(), Some("Open my new Safari"));
        assert!(state.prompt_input.is_empty());
        assert_eq!(state.effective_prompt_cursor(), 0);
        assert!(!state.prompt_selected_all);
        assert!(state.paste_into_focused_input("Open my new Safari"));

        // Cmd+A select all + left arrow collapses to 0.
        assert!(state.select_all_prompt());
        assert!(state.prompt_selected_all);
        assert!(state.move_prompt_cursor_left());
        assert!(!state.prompt_selected_all);
        assert_eq!(state.effective_prompt_cursor(), 0);
        assert!(!state.backspace_prompt(), "backspace at start is a no-op");

        // Shift+Enter inserts a newline at caret.
        assert!(state.move_prompt_cursor_end());
        state.insert_prompt_newline();
        state.insert_prompt_text("second line");
        assert_eq!(state.prompt_input, "Open my new Safari\nsecond line");

        // Cmd+A + typing replaces all text; UTF-8 multi-byte characters stay safe.
        assert!(state.select_all_prompt());
        state.insert_prompt_text("Café ☕");
        assert_eq!(state.prompt_input, "Café ☕");
        assert!(!state.prompt_selected_all);
        assert!(state.move_prompt_cursor_left());
        assert_eq!(state.prompt_text_parts(), ("Café ", "☕"));
        assert!(state.backspace_prompt());
        assert_eq!(state.prompt_input, "Café☕");

        // Cmd+A + Backspace clears everything.
        assert!(state.select_all_prompt());
        assert!(state.backspace_prompt());
        assert!(state.prompt_input.is_empty());
        assert_eq!(state.effective_prompt_cursor(), 0);

        // External direct push (compatibility with callers mutating `prompt_input`) tracks end.
        state.prompt_input.push_str("Quick note");
        assert_eq!(state.effective_prompt_cursor(), 10);
        assert_eq!(state.prompt_text_parts(), ("Quick note", ""));

        // Enter submits trimmed text and clears prompt + focus.
        let submitted = state.submit_prompt_input();
        assert_eq!(submitted.as_deref(), Some("Quick note"));
        assert!(state.prompt_input.is_empty());
        assert_eq!(state.focused_input, None);

        // Escape cancels and collapses idle HUD.
        state.prepare_type_mode();
        state.insert_prompt_text("draft");
        state.cancel_prompt_input();
        assert_eq!(state.focused_input, None);
        assert!(!state.hud_expanded);
    }

    #[test]
    fn acp_model_providers_serde_roundtrip_and_no_api_key() {
        for provider in ModelProvider::ACP_PROVIDERS {
            assert!(provider.is_acp());
            assert!(!provider.requires_api_key());
            let agent = provider.acp_agent().expect("ACP agent");
            assert_eq!(ModelProvider::from_acp_agent(agent), provider);

            let json = serde_json::to_string(&provider).unwrap();
            let decoded: ModelProvider = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, provider);

            let mut state = CueAppState::default();
            state.select_provider(provider);
            assert_eq!(state.model_display_name(), "Subscription");
            assert_eq!(state.model_place_label(), provider.label());
            assert_eq!(
                state.model_title(),
                format!("Subscription · {}", provider.label())
            );
        }

        // Legacy providers still deserialize identically (backwards-compatible ui_prefs.json).
        let legacy: ModelProvider = serde_json::from_str("\"OpenRouter\"").unwrap();
        assert_eq!(legacy, ModelProvider::OpenRouter);
        assert!(!legacy.is_acp());
        assert!(legacy.requires_api_key());
    }

    #[test]
    fn hud_window_deactivation_dismisses_idle_prompt_and_preserves_active_work() {
        // 1. Idle typing bar with cursor outside notch: clicking outside clears HudPrompt,
        //    collapses hud_expanded, and triggers clean retract into the notch.
        let mut state = CueAppState::default();
        state.prepare_type_mode();
        assert_eq!(state.focused_input, Some(InputField::HudPrompt));
        assert!(state.hud_expanded);
        assert!(!state.hud_retracted);

        assert!(state.dismiss_hud_prompt_on_deactivate());
        assert_eq!(state.focused_input, None);
        assert!(!state.hud_expanded);
        assert!(state.hud_retracted);

        // Second deactivation while already dismissed is a no-op.
        assert!(!state.dismiss_hud_prompt_on_deactivate());

        // 2. Idle typing bar while cursor is hovering the notch: collapses typing bar to Ready
        //    without retracting while hovered.
        let mut hovered = CueAppState::default();
        hovered.prepare_type_mode();
        hovered.notch_hovered = true;
        assert!(hovered.dismiss_hud_prompt_on_deactivate());
        assert_eq!(hovered.focused_input, None);
        assert!(!hovered.hud_expanded);
        assert!(!hovered.hud_retracted);

        // 3. Active task (steering): deactivation preserves the running task & HUD state.
        let mut running = CueAppState {
            task_running: true,
            ..CueAppState::default()
        };
        running.prepare_type_mode();
        assert!(!running.dismiss_hud_prompt_on_deactivate());
        assert_eq!(running.focused_input, Some(InputField::HudPrompt));
        assert!(running.hud_expanded);
        assert!(running.task_running);

        // 4. Pending Confirm Card: deactivation preserves the Confirm Card.
        let mut confirming = CueAppState::default();
        confirming.trigger_demo_action(DemoAction::NormalRiskyShell, false);
        confirming.focused_input = Some(InputField::HudPrompt);
        confirming.hud_expanded = true;
        assert!(!confirming.dismiss_hud_prompt_on_deactivate());
        assert!(confirming.pending_guard.is_some());
        assert!(confirming.hud_expanded);

        // 5. Active push-to-talk capture: deactivation preserves voice capture.
        let mut voice = CueAppState::default();
        voice.begin_voice_listen();
        voice.focused_input = Some(InputField::HudPrompt);
        assert!(!voice.dismiss_hud_prompt_on_deactivate());
        assert!(voice.voice_ptt_active);
        assert!(voice.hud_expanded);
    }

    #[test]
    fn voice_pack_and_reply_voice_state_round_trips_through_ui_preferences() {
        let mut state = CueAppState::default();
        assert_eq!(state.parakeet_model, ParakeetModelChoice::EnglishV2);
        assert!(state.silero_vad_enabled);
        assert_eq!(state.reply_voice, CueVoiceChoice::System);
        assert_eq!(state.reply_voice_speed, ReplyVoiceSpeed::Normal);

        state.set_parakeet_model(ParakeetModelChoice::MultilingualUltra);
        assert!(!state.toggle_silero_vad());
        state.set_reply_voice(CueVoiceChoice::ParadeeHeart);
        state.set_reply_voice_speed(ReplyVoiceSpeed::Faster);

        let prefs = state.ui_preferences();
        assert_eq!(prefs.parakeet_model, ParakeetModelChoice::MultilingualUltra);
        assert!(!prefs.silero_vad_enabled);
        assert_eq!(prefs.reply_voice, CueVoiceChoice::ParadeeHeart);
        assert_eq!(prefs.reply_voice_speed, ReplyVoiceSpeed::Faster);

        let mut restored = CueAppState::default();
        restored.apply_loaded_config(
            AppSettings::default(),
            prefs,
            true,
            true,
            LocalSttStatus::default(),
        );
        assert_eq!(
            restored.parakeet_model,
            ParakeetModelChoice::MultilingualUltra
        );
        assert!(!restored.silero_vad_enabled);
        assert_eq!(restored.reply_voice, CueVoiceChoice::ParadeeHeart);
        assert_eq!(restored.reply_voice_speed, ReplyVoiceSpeed::Faster);
    }

    #[test]
    fn error_auto_dismisses_after_timeout_and_preserves_paused_and_confirm_cards() {
        let t0 = Instant::now();
        let mut state = CueAppState::default();
        assert!(state.record_voice_error_at("Microphone unavailable".to_string(), true, t0));
        assert_eq!(state.settings.pose, CuePose::Error);
        assert_eq!(state.status_message, "Voice unavailable: see Settings");
        assert!(state.has_transient_error());
        assert!(state.error_dismiss_remaining(t0).is_some());

        // Still visible just before the 5.5 s timeout.
        assert!(!state.tick_error_auto_dismiss(t0 + Duration::from_millis(5_499)));
        assert_eq!(state.settings.pose, CuePose::Error);
        assert!(state.voice_error.is_some());

        // Auto-dismisses at 5.5 s: clears voice_error, resets pose to Resting, clears status.
        assert!(state.tick_error_auto_dismiss(t0 + ERROR_AUTO_DISMISS_AFTER));
        assert_eq!(state.settings.pose, CuePose::Resting);
        assert!(state.voice_error.is_none());
        assert_eq!(state.status_message, CuePose::Resting.status_line());
        assert!(!state.has_transient_error());
        assert!(
            state
                .error_dismiss_remaining(t0 + ERROR_AUTO_DISMISS_AFTER)
                .is_none()
        );

        // Preserves Paused if a background voice error occurred while paused.
        let mut paused = CueAppState::default();
        paused.set_pose(CuePose::Paused);
        assert!(!paused.record_voice_error_at("Wake word unavailable".to_string(), false, t0));
        assert!(paused.tick_error_auto_dismiss(t0 + ERROR_AUTO_DISMISS_AFTER));
        assert_eq!(paused.settings.pose, CuePose::Paused);
        assert!(paused.voice_error.is_none());

        // Never auto-dismisses while a HardBlock Confirm Card is pending user review.
        let mut blocked = CueAppState::default();
        let _ = blocked.trigger_demo_action(DemoAction::KeychainHardBlock, false);
        blocked.mark_error_shown(t0);
        assert!(!blocked.tick_error_auto_dismiss(t0 + Duration::from_secs(30)));
        assert!(blocked.pending_guard.is_some());
    }

    #[test]
    fn error_dismisses_on_click_deactivate_pause_and_new_prompt() {
        // 1. Click-to-dismiss (`clear_error` + `clear_reply_hold`).
        let mut state = CueAppState::default();
        let mut anim = HudAnimationState::new();
        anim.reply_hold = Some("Voice unavailable: see Settings".to_string());
        state.record_voice_error("Microphone unavailable".to_string(), true);
        assert!(state.clear_error());
        anim.clear_reply_hold();
        assert_eq!(state.settings.pose, CuePose::Resting);
        assert!(state.voice_error.is_none());
        assert!(anim.reply_hold.is_none());

        // 2. Outside-click / window deactivation clears a transient error even without prompt focus.
        let mut outside = CueAppState::default();
        outside.record_voice_error("Microphone unavailable".to_string(), true);
        assert_eq!(outside.focused_input, None);
        assert!(outside.dismiss_hud_prompt_on_deactivate());
        assert_eq!(outside.settings.pose, CuePose::Resting);
        assert!(outside.voice_error.is_none());
        assert!(outside.hud_retracted);

        // 3. Pausing clears any stale voice error and switches cleanly to Paused.
        let mut pausing = CueAppState::default();
        pausing.record_voice_error("Microphone unavailable".to_string(), true);
        pausing.toggle_pause();
        assert_eq!(pausing.settings.pose, CuePose::Paused);
        assert!(pausing.voice_error.is_none());

        // 4. Starting typed mode or voice listen clears stale error pose and voice_error.
        let mut typing = CueAppState::default();
        typing.record_voice_error("Microphone unavailable".to_string(), true);
        typing.prepare_type_mode();
        assert_eq!(typing.settings.pose, CuePose::Resting);
        assert!(typing.voice_error.is_none());

        let mut listening = CueAppState::default();
        listening.record_voice_error("Microphone unavailable".to_string(), true);
        listening.begin_voice_listen();
        assert_eq!(listening.settings.pose, CuePose::Listening);
        assert!(listening.voice_error.is_none());
    }
}
