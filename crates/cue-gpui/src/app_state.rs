//! Pure-Rust view-model state and transitions for the Aere Cue Scribble GPUI application.
//!
//! Kept independent of GPUI window handles so all transitions can be thoroughly unit-tested
//! with `cargo test -p cue-gpui`.

use cue_core::{
    ActionKind, ActionStep, AppSettings, CuePose, SafetyDecision, SafetyGate,
    SafetyOutboundContext, SafetyRisk, ThemeMode,
};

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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelProvider {
    Anthropic,
    OpenAi,
    Google,
    LocalOllama,
}

impl ModelProvider {
    pub const ALL: [Self; 4] = [
        Self::Anthropic,
        Self::OpenAi,
        Self::Google,
        Self::LocalOllama,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Anthropic => "Anthropic",
            Self::OpenAi => "OpenAI",
            Self::Google => "Google Gemini",
            Self::LocalOllama => "Local (Ollama)",
        }
    }

    pub const fn models(self) -> &'static [&'static str] {
        match self {
            Self::Anthropic => &["claude-sonnet-4-5", "claude-opus-4-1", "claude-haiku-3-5"],
            Self::OpenAi => &["gpt-4.1", "o4-mini", "gpt-4o"],
            Self::Google => &["gemini-2.5-pro", "gemini-2.5-flash"],
            Self::LocalOllama => &["qwen2.5-vl:7b", "llama3.2-vision:11b"],
        }
    }
}

/// Active SafetyGate confirmation or hard-block awaiting user action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingGuard {
    pub action: DemoAction,
    pub risk: SafetyRisk,
}

/// Recorded state entry enabling Undo in the HUD.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionHistoryEntry {
    pub description: String,
    pub previous_pose: CuePose,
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
    pub onboarding_step: OnboardingStep,
    pub perm_screen_recording: bool,
    pub perm_accessibility: bool,
    pub perm_microphone: bool,
    pub api_key_configured: bool,
    pub onboarding_completed: bool,
}

impl Default for CueAppState {
    fn default() -> Self {
        let provider = ModelProvider::Anthropic;
        Self {
            settings: AppSettings::default(),
            active_view: AppView::Hud,
            hud_expanded: true,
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
            onboarding_step: OnboardingStep::Welcome,
            perm_screen_recording: true,
            perm_accessibility: true,
            perm_microphone: false,
            api_key_configured: true,
            onboarding_completed: false,
        }
    }
}

impl CueAppState {
    pub fn set_view(&mut self, view: AppView) {
        self.active_view = view;
    }

    pub fn set_settings_tab(&mut self, tab: SettingsTab) {
        self.settings_tab = tab;
    }

    pub fn toggle_hud_expanded(&mut self) {
        self.hud_expanded = !self.hud_expanded;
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
                    action,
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
                    action,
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

    /// Approves the currently pending confirmation (refuses if hard-blocked).
    pub fn allow_pending(&mut self) -> bool {
        let Some(pending) = self.pending_guard.clone() else {
            return false;
        };
        if pending.risk.hard_blocked {
            self.status_message =
                format!("Cannot allow hard-blocked action: {}", pending.risk.reason);
            return false;
        }
        self.pending_guard = None;
        self.history.push(ActionHistoryEntry {
            description: format!("Approved {}", pending.action.label()),
            previous_pose: CuePose::Confirming,
        });
        self.settings.pose = CuePose::Done;
        let summary = format!("User ALLOWED: {}", pending.risk.summary);
        self.status_message = summary.clone();
        self.last_decision_summary = Some(summary);
        true
    }

    /// Denies or dismisses the currently pending confirmation or hard block.
    pub fn deny_pending(&mut self) -> bool {
        let Some(pending) = self.pending_guard.take() else {
            return false;
        };
        self.history.push(ActionHistoryEntry {
            description: format!("Denied {}", pending.action.label()),
            previous_pose: self.settings.pose,
        });
        self.settings.pose = CuePose::Resting;
        let summary = format!("User DENIED: {}", pending.risk.summary);
        self.status_message = summary.clone();
        self.last_decision_summary = Some(summary);
        true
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
