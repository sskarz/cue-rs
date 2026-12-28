//! Pure-Rust view-model state and transitions for the Aere Cue Scribble GPUI application.
//!
//! Kept independent of GPUI window handles so all transitions can be thoroughly unit-tested
//! with `cargo test -p cue-gpui`.

use std::fs;
use std::path::PathBuf;

use cue_core::{
    ActionKind, ActionStep, AppSettings, ConfigStore, CuePose, SafetyDecision, SafetyGate,
    SafetyOutboundContext, SafetyRisk, ThemeMode,
};
use serde::{Deserialize, Serialize};

use crate::motion::TransitionProgress;
use crate::runtime::{LocalSttStatus, UiPreferences, UpdateCheckResult};

/// File name of the tiny first-run marker persisted next to `ConfigStore::default_settings_path()`.
pub const ONBOARDING_MARKER_FILE: &str = "onboarding_completed";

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
    /// Settings → Model & Keys (model row in the popover).
    ModelKeys,
    /// Settings → Activity (Activity… row in the popover).
    Activity,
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
                    window_title: "Checkout — Stripe".into(),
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
                    window_title: "Order Summary — Checkout".into(),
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
}

impl ModelProvider {
    /// Provider tabs shown in Cue's UI, in Swift's onboarding / settings order.
    pub const ALL: [Self; 4] = [
        Self::OpenRouter,
        Self::Anthropic,
        Self::OpenAi,
        Self::LocalOllama,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::OpenRouter => "OpenRouter",
            Self::Anthropic => "Anthropic",
            Self::OpenAi => "OpenAI",
            Self::Google => "Google Gemini",
            Self::LocalOllama => "Local (Ollama)",
        }
    }

    pub const fn models(self) -> &'static [&'static str] {
        match self {
            Self::OpenRouter => &[
                "deepseek/deepseek-v4.1-flash-1214",
                "anthropic/claude-haiku-4.5",
                "openai/gpt-5-mini",
            ],
            Self::Anthropic => &["claude-sonnet-4-5", "claude-opus-4-1", "claude-haiku-3-5"],
            Self::OpenAi => &["gpt-4.1", "o4-mini", "gpt-4o"],
            Self::Google => &["gemini-2.5-pro", "gemini-2.5-flash"],
            Self::LocalOllama => &["qwen2.5-vl:7b", "llama3.2-vision:11b"],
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

/// Status of the asynchronous GitHub Releases update check.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum UpdateCheckState {
    #[default]
    Idle,
    Checking,
    UpToDate {
        current_version: String,
    },
    UpdateAvailable {
        tag_name: String,
        release_url: String,
        asset_name: String,
    },
    Error(String),
}

impl UpdateCheckState {
    /// Human-readable status badge label shown in Settings → General.
    pub fn badge_label(&self) -> String {
        match self {
            Self::Idle => format!("v{}", env!("CARGO_PKG_VERSION")),
            Self::Checking => "Checking…".to_string(),
            Self::UpToDate { current_version } => format!("Up to date (v{current_version})"),
            Self::UpdateAvailable { tag_name, .. } => format!("Update available: {tag_name}"),
            Self::Error(_) => "Update check failed".to_string(),
        }
    }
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
    pub always_on_top_hud: bool,
    pub stt_status: LocalSttStatus,
    pub update_state: UpdateCheckState,
    pub prompt_input: String,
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
    /// Push-to-talk / voice-command capture is active (`Option+Space`).
    pub voice_ptt_active: bool,
    /// Background wake-word monitoring (`Cue`) is active.
    pub voice_wake_active: bool,
    /// Live partial transcript while listening.
    pub voice_partial: String,
    /// Most recent voice/microphone error surfaced to the user.
    pub voice_error: Option<String>,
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
            always_on_top_hud: false,
            stt_status: LocalSttStatus::default(),
            update_state: UpdateCheckState::Idle,
            prompt_input: String::new(),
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
            voice_ptt_active: false,
            voice_wake_active: false,
            voice_partial: String::new(),
            voice_error: None,
            hotkey_status: HotkeyStatus::Unknown,
            effort: EffortLevel::default(),
            session_turns: 0,
            remembers_earlier_conversation: true,
            usage_ledger: RollingUsageLedger::default(),
            session_spend_usd: 0.0,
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
            always_on_top_hud: self.always_on_top_hud,
        }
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
        self.always_on_top_hud = prefs.always_on_top_hud;
        self.api_key_configured = api_key_configured;
        self.perm_accessibility = has_accessibility;
        self.stt_status = stt_status;
        self.status_message = self.settings.pose.status_line().to_string();
    }

    pub fn apply_update_result(&mut self, result: UpdateCheckResult) {
        self.update_state = match result {
            UpdateCheckResult::UpToDate { current_version } => {
                UpdateCheckState::UpToDate { current_version }
            }
            UpdateCheckResult::UpdateAvailable {
                tag_name,
                release_url,
                asset_name,
            } => UpdateCheckState::UpdateAvailable {
                tag_name,
                release_url,
                asset_name,
            },
            UpdateCheckResult::Error(msg) => UpdateCheckState::Error(msg),
        };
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
        self.focused_input = field;
    }

    pub fn paste_into_focused_input(&mut self, text: &str) -> bool {
        let cleaned = text.replace(['\r', '\n'], " ");
        match self.focused_input {
            Some(InputField::HudPrompt) => {
                self.prompt_input.push_str(&cleaned);
                true
            }
            Some(InputField::SettingsApiKey) => {
                self.api_key_input.push_str(cleaned.trim());
                true
            }
            None => false,
        }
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

    /// Provider label shown after the middle dot in the popover model row.
    pub fn model_place_label(&self) -> &'static str {
        match self.provider {
            ModelProvider::OpenRouter => "OpenRouter",
            ModelProvider::Anthropic => "Anthropic",
            ModelProvider::OpenAi => "OpenAI",
            ModelProvider::Google => "Google",
            ModelProvider::LocalOllama => "Local",
        }
    }

    /// Readable model name derived from `selected_model` (e.g. `"Deepseek V4.1 Flash 1214"`).
    pub fn model_display_name(&self) -> String {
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
    }

    /// Collapses the ambient HUD back to the compact pill (unless a task or guard still needs it).
    pub fn collapse_hud_if_idle(&mut self) {
        if !self.task_running && self.pending_guard.is_none() && self.focused_input.is_none() {
            self.hud_expanded = false;
        }
    }

    /// Opens typed command mode: expands the HUD and focuses the prompt bar.
    pub fn prepare_type_mode(&mut self) {
        self.hud_expanded = true;
        self.voice_error = None;
        self.focused_input = Some(InputField::HudPrompt);
        self.status_message = "Type a task for Cue… (Enter to run · Esc to cancel)".to_string();
    }

    /// Enters push-to-talk listening mode (single `Option+Space`, tray Listen, or mic tap).
    pub fn begin_voice_listen(&mut self) {
        self.voice_ptt_active = true;
        self.voice_wake_active = false;
        self.voice_error = None;
        self.voice_partial.clear();
        self.hud_expanded = true;
        self.settings.pose = CuePose::Listening;
        self.status_message = "Listening… speak now".to_string();
    }

    /// Ends push-to-talk capture without dispatching a task.
    pub fn end_voice_listen(&mut self, collapse_if_idle: bool) {
        self.voice_ptt_active = false;
        self.voice_partial.clear();
        if self.settings.pose == CuePose::Listening {
            self.settings.pose = CuePose::Resting;
        }
        if collapse_if_idle
            && !self.task_running
            && self.pending_guard.is_none()
            && self.focused_input.is_none()
        {
            self.hud_expanded = false;
        }
        if self.settings.pose == CuePose::Resting && !self.task_running {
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
        self.voice_error = Some(message.clone());
        if during_listen {
            self.voice_ptt_active = false;
            self.voice_partial.clear();
            if self.settings.pose == CuePose::Listening {
                self.settings.pose = CuePose::Resting;
            }
            self.status_message = "Voice unavailable — see Settings".to_string();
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
        self.status_message = "Ready — press ⌥Space to talk".to_string();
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
            "Live Dangerously ON — routine prompts bypassed; checkout safeguard stays LOCKED."
                .to_string()
        } else {
            "Standard SafetyGate active — routine & checkout confirmations ON.".to_string()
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
        self.pending_guard = None;
        self.history.push(ActionHistoryEntry {
            description: "Stopped active task".to_string(),
            previous_pose: self.settings.pose,
        });
        self.settings.pose = CuePose::Resting;
        self.status_message = "Stopped. Cue is ready.".to_string();
    }

    pub fn toggle_pause(&mut self) {
        if self.settings.pose == CuePose::Paused {
            self.set_pose(CuePose::Resting);
            self.status_message = "Resumed — ready when you are.".to_string();
        } else {
            self.set_pose(CuePose::Paused);
        }
    }

    pub fn undo_last_action(&mut self) -> bool {
        if let Some(entry) = self.history.pop() {
            self.settings.pose = entry.previous_pose;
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
        self.status_message = "Onboarding complete — Aere Cue is ready!".to_string();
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

/// Low-CPU idle poll cadence (ms) for the GPUI runtime / tray / voice / hotkey poll loop.
pub const IDLE_POLL_INTERVAL_MS: u64 = 33;
/// 60 fps animation tick cadence (ms) while a pose, notch, or Confirm Card transition is live.
pub const ANIMATION_TICK_INTERVAL_MS: u64 = 16;
/// Largest frame delta (s) fed into the animation clock; longer stalls (sleep/wake) are clamped.
pub const MAX_ANIMATION_DT: f32 = 0.05;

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
#[derive(Debug, Clone)]
pub struct HudAnimationState {
    /// Seconds elapsed on the live 60 fps clock (reset to `0.0` once the HUD returns to rest).
    pub elapsed_secs: f32,
    /// Seamless Ink Notch drawer progress `0.0` (compact pill) → `1.0` (expanded surface):
    /// `fastStart` 0.20 s expanding (`CueAnimation::notch_expand`), `exit` 0.15 s retracting
    /// (`CueAnimation::notch_retract`).
    pub notch: TransitionProgress,
    /// Attached Confirm Card progress `0.0` (hidden) → `1.0` (in place): `fastStart` 180 ms in
    /// (`CueAnimation::confirm_card_in`), `exit` 140 ms out (`CueAnimation::confirm_card_out`).
    pub card: TransitionProgress,
    /// Confirm Card risk retained while its slide-out animates after `pending_guard` clears.
    pub card_risk: Option<SafetyRisk>,
    /// Held Confirm Card height (pt) reserved in the window geometry while the card is attached
    /// or still sliding out.
    pub card_height: f32,
    /// Last reply overlay copy, retained while the notch retracts so it can fade out cleanly.
    pub reply_hold: Option<String>,
    /// Whether the 60 fps clock is running right now.
    running: bool,
    /// Last requested notch (expanded surface) and Confirm Card (visible) targets.
    notch_target: bool,
    card_target: bool,
    /// Last bar size painted by `hud::render_ambient_hud` (start state for the next notch glide).
    rendered_bar_w: f32,
    rendered_bar_h: f32,
    /// Bar size captured when the notch transition was retargeted.
    bar_from_w: f32,
    bar_from_h: f32,
}

impl Default for HudAnimationState {
    fn default() -> Self {
        Self::new()
    }
}

impl HudAnimationState {
    /// A settled, idle HUD: compact pill at notch progress `0.0`, no attached card, clock stopped.
    pub fn new() -> Self {
        Self {
            elapsed_secs: 0.0,
            notch: TransitionProgress::settled(0.0),
            card: TransitionProgress::settled(0.0),
            card_risk: None,
            card_height: 0.0,
            reply_hold: None,
            running: false,
            notch_target: false,
            card_target: false,
            rendered_bar_w: crate::hud::HUD_COLLAPSED_W,
            rendered_bar_h: crate::hud::HUD_COLLAPSED_H,
            bar_from_w: crate::hud::HUD_COLLAPSED_W,
            bar_from_h: crate::hud::HUD_COLLAPSED_H,
        }
    }

    /// Whether the 60 fps clock should be ticking right now: a transition is in flight or settled
    /// mid-change, the clock was running on the previous frame, or a live pose is on screen.
    pub fn wants_animation_clock(&self, live_pose: bool) -> bool {
        self.running || live_pose || self.notch.is_active() || self.card.is_active()
    }

    /// Seamless Ink Notch progress `0.0..=1.0` (`0.0` compact pill, `1.0` expanded drawer).
    pub fn notch_progress(&self) -> f32 {
        self.notch.value().clamp(0.0, 1.0)
    }

    /// Aligns the CueMotion transitions with the HUD's desired notch / card targets.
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
        let mut changed = false;
        if expanded != self.notch_target {
            self.notch_target = expanded;
            // Capture the bar size that was on screen so the pill glides from it instead of snapping.
            self.bar_from_w = self.rendered_bar_w;
            self.bar_from_h = self.rendered_bar_h;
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
        if let Some(text) = reply_text.filter(|text| !text.trim().is_empty()) {
            self.reply_hold = Some(text);
        } else if self.notch_target {
            // Stable expanded surface without a reply overlay (typing / working): drop stale copy.
            self.reply_hold = None;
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
        let transition_active = self.notch.is_active() || self.card.is_active();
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
        if self.card.is_active() {
            self.card.advance(dt);
        }
        let still_transitioning = self.notch.is_active() || self.card.is_active();
        if !still_transitioning && !live_pose {
            // The last transition just settled and the HUD is back at idle rest: clear exit holds
            // and zero the mascot clock on this same final frame so no ticker is needed again.
            self.settle_holds();
            self.elapsed_secs = 0.0;
            self.running = false;
            return true;
        }
        self.running = still_transitioning || live_pose;
        true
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
        if !self.notch_target && !self.notch.is_active() && self.reply_hold.is_some() {
            self.reply_hold = None;
            changed = true;
        }
        changed
    }

    /// Bar `(width, height)` for this frame: glides from the pre-transition rendered bar to
    /// `target` along the CueMotion notch curve while a transition is in flight, otherwise `target`.
    pub fn bar_size(&self, target_w: f32, target_h: f32) -> (f32, f32) {
        if self.notch.is_active() {
            let t = self.notch.eased().clamp(0.0, 1.0);
            (
                self.bar_from_w + (target_w - self.bar_from_w) * t,
                self.bar_from_h + (target_h - self.bar_from_h) * t,
            )
        } else {
            (target_w, target_h)
        }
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
        pose_is_live(self.settings.pose)
            || self.hud_expanded
            || self.focused_input == Some(InputField::HudPrompt)
            || self.voice_ptt_active
            || self.task_running
            || self.pending_guard.is_some()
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

        // Expand: fastStart 0.20 s (Timing::NOTCH_EXPAND).
        assert!(anim.tick(0.0, true, None, None, None, false, false));
        assert!(anim.notch.is_active());
        assert_eq!(anim.notch.animation().duration, Timing::NOTCH_EXPAND);
        assert_eq!(anim.notch.animation().curve, CubicBezier::FAST_START);
        for _ in 0..6 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        let mid = anim.notch_progress();
        assert!(mid > 0.4 && mid < 1.0, "mid-expand progress was {mid}");
        for _ in 0..6 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        assert_eq!(anim.notch_progress(), 1.0);
        assert!(!anim.notch.is_active());

        // Retract: exit 0.15 s (Timing::NOTCH_RETRACT).
        assert!(anim.tick(0.0, false, None, None, None, false, false));
        assert!(anim.notch.is_active());
        assert_eq!(anim.notch.animation().duration, Timing::NOTCH_RETRACT);
        assert_eq!(anim.notch.animation().curve, CubicBezier::EXIT);
        for _ in 0..8 {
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
    fn bar_glides_from_rendered_size_to_target_and_back() {
        let mut anim = HudAnimationState::default();
        anim.record_rendered_bar(264.0, 40.0);
        // Stable expanded bar: no transition → target size directly.
        assert_eq!(anim.bar_size(456.0, 48.0), (456.0, 48.0));

        // Expand: the pill glides from the painted compact bar (264 × 40) to the typing bar (456 × 48).
        anim.tick(0.0, true, None, None, None, false, false);
        assert_eq!(anim.bar_size(456.0, 48.0), (264.0, 40.0));
        for _ in 0..4 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
            let (w, h) = anim.bar_size(456.0, 48.0);
            anim.record_rendered_bar(w, h);
        }
        let (w, h) = anim.bar_size(456.0, 48.0);
        assert!(w > 264.0 && w < 456.0, "mid-expand width was {w}");
        assert!(h > 40.0 && h < 48.0, "mid-expand height was {h}");
        for _ in 0..8 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        assert_eq!(anim.bar_size(456.0, 48.0), (456.0, 48.0));

        // Retract: starts from the last painted bar (456 × 48) and lands on the compact pill.
        anim.record_rendered_bar(456.0, 48.0);
        anim.tick(0.0, false, None, None, None, false, false);
        assert_eq!(anim.bar_size(264.0, 40.0), (456.0, 48.0));
        for _ in 0..4 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        let (w, h) = anim.bar_size(264.0, 40.0);
        assert!(w > 264.0 && w < 456.0, "mid-retract width was {w}");
        assert!(h > 40.0 && h < 48.0, "mid-retract height was {h}");
        for _ in 0..9 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        assert_eq!(anim.bar_size(264.0, 40.0), (264.0, 40.0));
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
        assert_eq!(state.model_title(), "Claude Sonnet 4.5 · Anthropic");
    }
}
