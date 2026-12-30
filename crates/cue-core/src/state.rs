//! Canonical Cue mascot poses and application settings shared across all platforms.

use serde::{Deserialize, Serialize};

/// In-memory interruptible task stack (LIFO agenda) for mid-flight steering and nested interrupts.
#[path = "agenda.rs"]
pub mod agenda;

pub use agenda::{
    AgendaTask, CancelAllOutcome, CompleteOutcome, DEFAULT_DOUBLE_ESCAPE_WINDOW,
    DoubleEscapeDetector, ScratchOutcome, StartOutcome, TaskAgenda, TaskContext, TaskId,
    TaskStatus,
};

/// The 8 canonical visual & behavioral poses of the Aere Cue mascot.
///
/// Design invariants (Aere Browser canonical Cue):
/// - `Resting` is ALWAYS awake and friendly (never sleeping by default).
/// - `Paused` is the only dormant/sleeping pose (closed eyes + `z z`).
/// - Cue NEVER has a mouth and NEVER has feet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CuePose {
    /// Awake, friendly default ready state (open vertical oval eyes + paper highlight).
    #[default]
    Resting,
    /// Actively listening to voice input (attentive eyes + pulsing sound arcs).
    Listening,
    /// Planning or waiting on the model (eyes glancing up-right toward thought cloud).
    Thinking,
    /// Executing a desktop or browser action (friendly eager eyes + zippy lean + motion ticks).
    Acting,
    /// Waiting for explicit user approval on a Confirm Card (wide attentive eyes + red badge).
    Confirming,
    /// Task completed successfully (`^ ^` happy eyes + small red checkmark on cheek).
    Done,
    /// Recoverable error or confusion (confused eyes + red `?` Scribble mark).
    Error,
    /// Explicitly paused / dormant state (closed eyes + `z z`).
    Paused,
}

impl CuePose {
    /// Ordered slice of all 8 canonical poses for UI switchers and tests.
    pub const ALL: [CuePose; 8] = [
        CuePose::Resting,
        CuePose::Listening,
        CuePose::Thinking,
        CuePose::Acting,
        CuePose::Confirming,
        CuePose::Done,
        CuePose::Error,
        CuePose::Paused,
    ];

    /// Short human-readable label for the HUD and pose switcher.
    pub const fn label(self) -> &'static str {
        match self {
            CuePose::Resting => "Resting",
            CuePose::Listening => "Listening",
            CuePose::Thinking => "Thinking",
            CuePose::Acting => "Acting",
            CuePose::Confirming => "Confirming",
            CuePose::Done => "Done",
            CuePose::Error => "Error",
            CuePose::Paused => "Paused",
        }
    }

    /// Concise Scribble status line shown in the HUD pill.
    pub const fn status_line(self) -> &'static str {
        match self {
            CuePose::Resting => "Ready when you are",
            CuePose::Listening => "Listening…",
            CuePose::Thinking => "Thinking through next step…",
            CuePose::Acting => "Acting on screen…",
            CuePose::Confirming => "Waiting for your OK",
            CuePose::Done => "All set!",
            CuePose::Error => "Hit a snag — check details",
            CuePose::Paused => "Paused (sleeping)",
        }
    }
}

/// Visual theme mode for the Aere Scribble HUD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    /// Warm Paper (`#FAF8F5`) with marker ink (`#151515`) and cursor red (`#C92A2A`).
    #[default]
    WarmPaper,
    /// Chalk on Slate (`#1C1B19`) with chalk ink (`#F2F0E8`) and bright red (`#FF6B6B`).
    ChalkOnSlate,
}

impl ThemeMode {
    pub const fn label(self) -> &'static str {
        match self {
            ThemeMode::WarmPaper => "Warm Paper",
            ThemeMode::ChalkOnSlate => "Chalk on Slate",
        }
    }

    pub const fn toggle(self) -> Self {
        match self {
            ThemeMode::WarmPaper => ThemeMode::ChalkOnSlate,
            ThemeMode::ChalkOnSlate => ThemeMode::WarmPaper,
        }
    }
}

/// Shared application settings persisted across platforms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppSettings {
    /// Ask for confirmation before routine risky actions (shell commands, deletes, sends).
    /// Defaults to `true`.
    pub confirm_risky_actions: bool,

    /// Opt-in **"I like to live dangerously"** mode (defaults to `false`).
    ///
    /// When enabled, bypasses routine confirmation safeguards and non-checkout prompt-injection
    /// guards. **Checkout, payment, purchase, billing, and financial transactions remain an
    /// absolute, unbypassable safeguard** even when this is `true`.
    pub live_dangerously: bool,

    /// Active Scribble visual theme.
    pub theme: ThemeMode,

    /// Active HUD pose (for UI preview / state synchronization).
    pub pose: CuePose,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            confirm_risky_actions: true,
            live_dangerously: false,
            theme: ThemeMode::WarmPaper,
            pose: CuePose::Resting,
        }
    }
}

/// Distinct reasons why the post-action completion gate can request one
/// verification/correction turn before accepting `PlannerOutput::Done`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompletionGateReason {
    /// A new commit/confirmation button (`Confirm`, `Save`, `Send`, `Submit`, `OK`, `Delete`)
    /// or dialog appeared after the final step and was never pressed.
    UnpressedConfirmationDialog,
    /// The last attempted step failed before the planner declared done.
    LastStepFailed,
    /// The last attempted step produced zero observable screen/AX/URL change.
    NoObservableChange,
}

/// Configuration for the orchestrator's post-action completion verification gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionGateConfig {
    /// Master switch for the post-action verification gate.
    pub enabled: bool,
    /// Trigger once when a new commit/confirmation button or dialog appeared after the final step.
    pub check_unpressed_confirmation: bool,
    /// Trigger once when the last attempted step failed.
    pub check_last_step_failed: bool,
    /// Trigger once when the last attempted step produced zero observable screen/AX/URL change.
    pub check_no_observable_change: bool,
}

impl Default for CompletionGateConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            check_unpressed_confirmation: true,
            check_last_step_failed: true,
            check_no_observable_change: false,
        }
    }
}

impl CompletionGateConfig {
    /// Full post-action verification gate for live desktop runs (all checks enabled).
    pub const fn full() -> Self {
        Self {
            enabled: true,
            check_unpressed_confirmation: true,
            check_last_step_failed: true,
            check_no_observable_change: true,
        }
    }

    /// Disables the post-action verification gate.
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            check_unpressed_confirmation: false,
            check_last_step_failed: false,
            check_no_observable_change: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_settings_are_safe() {
        let settings = AppSettings::default();
        assert!(settings.confirm_risky_actions);
        assert!(!settings.live_dangerously);
        assert_eq!(settings.pose, CuePose::Resting);
        assert_eq!(settings.theme, ThemeMode::WarmPaper);
    }

    #[test]
    fn all_eight_poses_are_distinct() {
        assert_eq!(CuePose::ALL.len(), 8);
        let serialized = serde_json::to_string(&CuePose::ALL).unwrap();
        let deserialized: Vec<CuePose> = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized, CuePose::ALL);
    }

    #[test]
    fn completion_gate_config_presets_and_reason_roundtrip() {
        let full = CompletionGateConfig::full();
        assert!(full.enabled);
        assert!(full.check_unpressed_confirmation);
        assert!(full.check_last_step_failed);
        assert!(full.check_no_observable_change);

        let disabled = CompletionGateConfig::disabled();
        assert!(!disabled.enabled);

        let reasons = [
            CompletionGateReason::UnpressedConfirmationDialog,
            CompletionGateReason::LastStepFailed,
            CompletionGateReason::NoObservableChange,
        ];
        let json = serde_json::to_string(&reasons).unwrap();
        let back: Vec<CompletionGateReason> = serde_json::from_str(&json).unwrap();
        assert_eq!(back, reasons);
    }
}
