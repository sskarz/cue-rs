//! 1:1 Swift-to-GPUI port of `OnboardingWindowController.swift` + `UpdateQuestionView.swift`.
//!
//! Six possible screens (5 when the conditional Updates screen is skipped):
//! 0 **Welcome** (Meet Cue) → 1 **Connect a model** → 2 **Allow permissions**
//! → 3 **Keep Cue up to date** → 4 **Set up your voice** → 5 **You're all set**.
//!
//! Shell: GPUI's onboarding content view is 492×556 (the 492×588 outer frame minus the 32 pt
//! native title bar; Swift's 492×560 content box minus its 24 pt title bar). Inside: horizontal
//! padding 26, top 12, bottom 24 → 440 pt wide, then a 20 pt top bar so the step body gets
//! exactly 500 pt of height (matching Swift's 560 − 12 − 24 − 24 = 500 pt body box). Every
//! step keeps its footer pinned below a bounded, independently scrollable body, so the Back /
//! primary footer buttons are never clipped at 492×556 even when copy wraps or an error line
//! appears. Every step uses the exact Swift typography, `CueScribbleCard` spacing and mascot
//! pose for the step.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::Duration;

use cue_core::CuePose;
use gpui::{
    Animation, AnimationExt, ClipboardItem, Context, Div, ElementId, FocusHandle, FontWeight,
    InteractiveElement, KeyDownEvent, ParentElement, ScrollHandle, SharedString,
    StatefulInteractiveElement, Styled, TextAlign, Window, div, point, prelude::FluentBuilder, px,
};

use crate::app_state::{InputField, ModelProvider, OnboardingStep, onboarding_marker_path};
use crate::mascot::render_cue_mascot_at;
use crate::settings::{
    ApiKeySource, Icon, PermissionSnapshot, TextCursorState, TextFieldSpec, TextTarget,
    api_key_source_for, api_key_source_label, apply_text_key_event, blur_text_targets, dot_grid,
    ensure_caret_blink_timer, icon, launch_at_login_enabled, normalize_api_key_status_message,
    permission_snapshot, render_editable_text, reset_caret_blink, scribble_button, scribble_card,
    serif_title, set_launch_at_login, status_badge, text_field, text_is_active, text_value,
    title_underline, toggle_box,
};
#[cfg(target_os = "macos")]
use crate::settings::{
    MACOS_ACCESSIBILITY_SETTINGS_URL, MACOS_MICROPHONE_SETTINGS_URL,
    MACOS_SCREEN_RECORDING_SETTINGS_URL,
};
use crate::theme::{ScribbleMetrics, ScribblePalette};
use crate::{AppActions, ScribbleApp};

// ---------------------------------------------------------------------------
// Step model
// ---------------------------------------------------------------------------

const STEP_WELCOME: usize = 0;
const STEP_CONNECT: usize = 1;
const STEP_PERMISSIONS: usize = 2;
const STEP_UPDATES: usize = 3;
const STEP_VOICE: usize = 4;
const STEP_DONE: usize = 5;

/// Fixed onboarding content box (the GPUI viewport below the 32 pt native title bar).
const ONBOARDING_CONTENT_WIDTH: f32 = 492.0;
const ONBOARDING_CONTENT_HEIGHT: f32 = 556.0;
const ONBOARDING_PAD_X: f32 = 26.0;
const ONBOARDING_PAD_TOP: f32 = 12.0;
const ONBOARDING_PAD_BOTTOM: f32 = 24.0;
const ONBOARDING_TOP_BAR_HEIGHT: f32 = 20.0;
/// Height available to a step below the top bar. Every step must fit its pinned footer inside
/// this box; the step body scrolls when its content is taller.
const ONBOARDING_STEP_HEIGHT: f32 = ONBOARDING_CONTENT_HEIGHT
    - ONBOARDING_PAD_TOP
    - ONBOARDING_PAD_BOTTOM
    - ONBOARDING_TOP_BAR_HEIGHT;
const ONBOARDING_STEP_WIDTH: f32 = ONBOARDING_CONTENT_WIDTH - 2.0 * ONBOARDING_PAD_X;

/// Voice pack the Rust app can actually run locally: whisper.cpp GGML `base.en`, discovered by
/// `cue_audio::discover_default_model()` in the default models directory.
const VOICE_PACK_TITLE: &str = "Voice pack (Whisper base.en)";
const VOICE_MODEL_FILENAME: &str = "ggml-base.en.bin";
const VOICE_MODEL_URL: &str =
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin";
/// Published size of `ggml-base.en.bin` (used for the download progress readout).
const VOICE_MODEL_EXPECTED_BYTES: u64 = 147_964_211;
const VOICE_MODEL_MIN_BYTES: u64 = 1_000_000;
const API_KEY_MAX_CHARS: usize = 260;

/// Steps that show the pill progress bar. Swift shows four pills while the conditional
/// Updates question is still open (Connect → Permissions → Updates → Voice) and drops back
/// to three pills (Connect → Permissions → Voice) once it has been asked or updates are on.
const DOTTED_STEPS: [usize; 3] = [STEP_CONNECT, STEP_PERMISSIONS, STEP_VOICE];
const DOTTED_STEPS_WITH_UPDATES: [usize; 4] =
    [STEP_CONNECT, STEP_PERMISSIONS, STEP_UPDATES, STEP_VOICE];

fn dotted_steps(asks_about_updates: bool) -> &'static [usize] {
    if asks_about_updates {
        &DOTTED_STEPS_WITH_UPDATES
    } else {
        &DOTTED_STEPS
    }
}

/// The screen reached by pressing the primary Continue button on `step`. Every screen is
/// visited in order — Connect (1), Permissions (2), the conditional Updates question (3) and
/// Voice (4) — so no step is skipped on a first-run setup.
fn next_step(step: usize, ask_about_updates: bool) -> usize {
    match step {
        STEP_WELCOME => STEP_CONNECT,
        STEP_CONNECT => STEP_PERMISSIONS,
        STEP_PERMISSIONS => {
            if ask_about_updates {
                STEP_UPDATES
            } else {
                STEP_VOICE
            }
        }
        STEP_UPDATES => STEP_VOICE,
        STEP_VOICE => STEP_DONE,
        _ => STEP_DONE,
    }
}

fn asks_about_updates_question(update_question_asked: bool, updates_preference_on: bool) -> bool {
    !update_question_asked && !updates_preference_on
}

/// Destination of the footer Back button on `step`. Mirrors Swift's `backStep` values:
/// Connect → Welcome, Permissions → Connect, Voice → Permissions (even when the conditional
/// Updates screen was visited; Swift hard-codes `backStep: initialStep == 0 ? 2 : nil`).
fn back_target_for_step(step: usize) -> Option<usize> {
    match step {
        STEP_CONNECT => Some(STEP_WELCOME),
        STEP_PERMISSIONS => Some(STEP_CONNECT),
        STEP_VOICE => Some(STEP_PERMISSIONS),
        _ => None,
    }
}

// The app-state enum keeps its three stable variants (owned by `app_state.rs`); the local
// wizard tracks the full six-screen flow, and external navigation can address every screen
// directly through `set_onboarding_step_index`.
fn state_step_for(step: usize) -> OnboardingStep {
    match step {
        STEP_WELCOME | STEP_CONNECT => OnboardingStep::Welcome,
        STEP_PERMISSIONS | STEP_UPDATES | STEP_VOICE => OnboardingStep::PermissionsAndApi,
        _ => OnboardingStep::Ready,
    }
}

fn local_step_for(state_step: OnboardingStep) -> usize {
    match state_step {
        OnboardingStep::Welcome => STEP_WELCOME,
        OnboardingStep::PermissionsAndApi => STEP_PERMISSIONS,
        OnboardingStep::Ready => STEP_DONE,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreviewStage {
    Idle,
    Listening,
    Thinking,
    Opening,
    Replied,
}

struct OnboardingUi {
    step: usize,
    /// Last `CueAppState.onboarding_step` value observed on render (not what we wrote back).
    last_observed_state_step: Option<OnboardingStep>,
    /// Set by `set_onboarding_step_index` so the next render keeps the addressed screen.
    explicit_step: bool,
    started_at_welcome: bool,
    provider: ModelProvider,
    key_error: Option<String>,
    /// `true` while the SaveApiKey command is in flight (primary shows "Saving key…").
    saving_key: bool,
    /// Generation guard so a stale save/validation task never navigates or mutates a later screen.
    key_save_generation: u64,
    preview: PreviewStage,
    preview_generation: u64,
    /// Switch shown on the Updates question (Swift `@State isOn = true`).
    updates_automatically: bool,
    /// Persisted preference (`AppState.updatesAutomatically`, false until answered).
    updates_preference_on: bool,
    update_question_asked: bool,
    voice_id_beta: bool,
    /// Launch-at-login value when the Voice step first opened, so Finish only applies a change.
    launch_at_login_baseline: Option<bool>,
    download_error: Option<String>,
    downloading_voice_model: bool,
    download_percent: Option<u8>,
    download_rx: Option<Receiver<Result<PathBuf, String>>>,
    last_perms: Option<PermissionSnapshot>,
    /// True while the one-second permission refresh loop is running.
    perm_poll_running: bool,
    /// Dedicated focus handle for the onboarding root, used by the API-key field and keyboard
    /// navigation so typing keeps working after a shared text field (Local / Call me) was used.
    focus: Option<FocusHandle>,
    /// Cursor and selection state for the cloud API-key field.
    api_key_cursor: TextCursorState,
    /// Tracked scroll handle shared by each step's body; reset to top on every step change.
    scroll_handle: ScrollHandle,
}

impl Default for OnboardingUi {
    fn default() -> Self {
        Self {
            step: STEP_WELCOME,
            last_observed_state_step: None,
            explicit_step: false,
            started_at_welcome: true,
            provider: ModelProvider::OpenRouter,
            key_error: None,
            saving_key: false,
            key_save_generation: 0,
            preview: PreviewStage::Idle,
            preview_generation: 0,
            updates_automatically: true,
            updates_preference_on: false,
            update_question_asked: false,
            voice_id_beta: false,
            launch_at_login_baseline: None,
            download_error: None,
            downloading_voice_model: false,
            download_percent: None,
            download_rx: None,
            last_perms: None,
            perm_poll_running: false,
            focus: None,
            api_key_cursor: TextCursorState::default(),
            scroll_handle: ScrollHandle::new(),
        }
    }
}

impl OnboardingUi {
    fn asks_about_updates(&self) -> bool {
        asks_about_updates_question(self.update_question_asked, self.updates_preference_on)
    }
}

/// Keeps the dedicated onboarding focus handle alive across renders and focuses the window on
/// it. Called from every onboarding button/field click so keyboard input (API key typing, Enter)
/// always reaches [`onboarding_key_down`] rather than the unmounted shared text-field listener.
fn focus_onboarding(this: &mut ScribbleApp, window: &mut Window, cx: &mut Context<ScribbleApp>) {
    if this.dev_mode {
        // The `--dev` harness renders onboarding inside ScribbleApp's own window, whose root
        // already tracks `ScribbleApp.focus_handle`; keep focus there so harness shortcuts and
        // `ScribbleApp::on_key_down` keep working when switching views.
        let handle = this.focus_handle.clone();
        window.focus(&handle, cx);
        return;
    }
    let handle = ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.focus.get_or_insert_with(|| cx.focus_handle()).clone()
    });
    window.focus(&handle, cx);
}

/// True while one of the shared `text_field` inputs (Local endpoint/model/key, Call me) owns the
/// keyboard. Those fields have their own key listener, so onboarding's root handler must stay
/// out of the way (and must not treat Enter as the primary action).
fn onboarding_text_field_active() -> bool {
    text_is_active(TextTarget::OnboardingCallMe)
        || text_is_active(TextTarget::OnboardingLocalModel)
        || text_is_active(TextTarget::OnboardingLocalUrl)
        || text_is_active(TextTarget::OnboardingLocalKey)
}

fn clear_key_error() {
    ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.key_error = None;
    });
}

thread_local! {
    static ONBOARDING_UI: RefCell<OnboardingUi> = RefCell::new(OnboardingUi::default());
}

/// Directly addresses any of the six onboarding screens from outside the module
/// (`0` Welcome, `1` Connect a model, `2` Allow permissions, `3` Keep Cue up to date,
/// `4` Set up your voice, `5` You're all set) without collapsing through the 3-variant
/// `OnboardingStep` state enum. Used by external navigation and capture harnesses.
#[allow(dead_code)] // Public hook for external navigation / capture without touching app_state.rs.
pub fn set_onboarding_step_index(step: usize) {
    ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.step = step.min(STEP_DONE);
        ui.explicit_step = true;
        ui.started_at_welcome = ui.step == STEP_WELCOME;
        ui.preview = PreviewStage::Idle;
        ui.preview_generation = ui.preview_generation.wrapping_add(1);
        ui.key_error = None;
        ui.saving_key = false;
        ui.key_save_generation = ui.key_save_generation.wrapping_add(1);
        ui.scroll_handle.set_offset(point(px(0.0), px(0.0)));
    });
}

/// The currently addressed onboarding screen (`0..=5`).
#[allow(dead_code)] // Public hook paired with `set_onboarding_step_index`.
pub fn onboarding_step_index() -> usize {
    ONBOARDING_UI.with(|u| u.borrow().step)
}

/// Keeps the local 6-screen wizard in sync with `state.onboarding_step` when external code
/// (tests, the dev harness, "Run setup again") changes it. Sync is one-way: our own collapsed
/// writes for sub-steps (Connect shares `Welcome`; Permissions / Updates / Voice share
/// `PermissionsAndApi`) never bounce the local wizard backwards or skip a screen.
fn sync_step_from_state(ui: &mut OnboardingUi, state_step: OnboardingStep) {
    let first_sync = ui.last_observed_state_step.is_none();
    let changed = ui.last_observed_state_step != Some(state_step);
    let external_change = changed && state_step_for(ui.step) != state_step;
    if !ui.explicit_step && (first_sync || external_change) {
        ui.step = local_step_for(state_step);
        ui.started_at_welcome = state_step == OnboardingStep::Welcome;
        ui.preview = PreviewStage::Idle;
        ui.scroll_handle.set_offset(point(px(0.0), px(0.0)));
    }
    ui.explicit_step = false;
    ui.last_observed_state_step = Some(state_step);
}

fn go_to_step(step: usize, this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    let step = step.min(STEP_DONE);
    let state_step = state_step_for(step);
    ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.step = step;
        ui.explicit_step = false;
        ui.preview = PreviewStage::Idle;
        ui.preview_generation = ui.preview_generation.wrapping_add(1);
        ui.key_error = None;
        ui.saving_key = false;
        ui.key_save_generation = ui.key_save_generation.wrapping_add(1);
        ui.api_key_cursor = TextCursorState::default();
        ui.scroll_handle.set_offset(point(px(0.0), px(0.0)));
    });
    this.state.onboarding_step = state_step;
    this.state.set_focused_input(None);
    this.state.show_api_key = false;
    blur_text_targets();
    if step == STEP_PERMISSIONS {
        start_permission_poll(cx);
    }
    cx.notify();
}

/// Re-reads the live macOS permissions once a second while step 2 is showing (Swift `.task(id: step)`).
/// Idempotent: only one poll task runs at a time; it exits when the wizard leaves Permissions.
fn start_permission_poll(cx: &mut Context<ScribbleApp>) {
    let already_running = ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        if ui.perm_poll_running {
            true
        } else {
            ui.perm_poll_running = true;
            false
        }
    });
    if already_running {
        return;
    }
    cx.spawn(async move |this, cx| {
        loop {
            cx.background_executor()
                .timer(Duration::from_millis(1000))
                .await;
            let on_step = ONBOARDING_UI.with(|u| u.borrow().step == STEP_PERMISSIONS);
            if !on_step {
                break;
            }
            let keep_going = this.update(cx, |this, cx| {
                let perms = permission_snapshot(&this.state);
                let previous = ONBOARDING_UI.with(|u| u.borrow().last_perms);
                if previous != Some(perms) {
                    ONBOARDING_UI.with(|u| u.borrow_mut().last_perms = Some(perms));
                    if perms.accessibility && !previous.is_some_and(|p| p.accessibility) {
                        // Accessibility just turned on: pick it up without needing a relaunch.
                        this.retry_hotkeys();
                        this.sync_system_tray();
                    }
                    cx.notify();
                }
                ONBOARDING_UI.with(|u| u.borrow().step == STEP_PERMISSIONS)
            });
            if !keep_going.unwrap_or(false) {
                break;
            }
        }
        ONBOARDING_UI.with(|u| {
            u.borrow_mut().perm_poll_running = false;
        });
    })
    .detach();
}

fn start_mini_preview(cx: &mut Context<ScribbleApp>) {
    let generation = ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.preview_generation = ui.preview_generation.wrapping_add(1);
        ui.preview = PreviewStage::Listening;
        ui.preview_generation
    });
    cx.notify();
    cx.spawn(async move |this, cx| {
        let stages: [(PreviewStage, u64); 4] = [
            (PreviewStage::Listening, 950),
            (PreviewStage::Thinking, 650),
            (PreviewStage::Opening, 650),
            (PreviewStage::Replied, 0),
        ];
        for (index, (stage, wait_ms)) in stages.into_iter().enumerate() {
            if ONBOARDING_UI.with(|u| u.borrow().preview_generation) != generation {
                break;
            }
            if index > 0 {
                ONBOARDING_UI.with(|u| u.borrow_mut().preview = stage);
                let _ = this.update(cx, |_, cx| cx.notify());
            }
            if wait_ms > 0 {
                cx.background_executor()
                    .timer(Duration::from_millis(wait_ms))
                    .await;
            }
        }
    })
    .detach();
}

// ---------------------------------------------------------------------------
// Pure copy helpers (covered by unit tests)
// ---------------------------------------------------------------------------

fn wake_display(wake_word: &str) -> String {
    let raw = wake_word.trim();
    let normalized = if raw.is_empty() { "Cue" } else { raw };
    normalized
        .split_whitespace()
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                Some(first) => {
                    first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase()
                }
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn wake_choices() -> [&'static str; 2] {
    ["Cue", "Hey Cue"]
}

fn cloud_key_details(provider: ModelProvider, selected_model: &str) -> (&'static str, String) {
    match provider {
        ModelProvider::OpenRouter => (
            "sk-or-v1-…",
            format!("Uses {selected_model}. You can switch models here or later in Settings."),
        ),
        ModelProvider::Anthropic => (
            "sk-ant-api03-...",
            "Cue is tuned for Claude Haiku 5.5.".to_string(),
        ),
        ModelProvider::OpenAi => (
            "sk-proj-...",
            format!("Uses {selected_model}. Cue is tuned best for Claude Haiku 5.5."),
        ),
        ModelProvider::Google => (
            "AIza...",
            "Uses Gemini for vision and commands. Cue is tuned best for Claude Haiku 5.5."
                .to_string(),
        ),
        ModelProvider::LocalOllama => (
            "Only if your server requires one",
            "Runs on this Mac.".to_string(),
        ),
        ModelProvider::ClaudeCode
        | ModelProvider::Codex
        | ModelProvider::Antigravity
        | ModelProvider::OpenCode => (
            "No API key required",
            provider
                .acp_agent()
                .map(|a| a.subscription_note().to_string())
                .unwrap_or_default(),
        ),
    }
}

fn local_model_note(is_gemini: bool) -> &'static str {
    if is_gemini {
        "Experimental. Gemini uses 0-1000 click coordinates automatically. Cue is tuned best for Claude Haiku 5.5."
    } else {
        "Experimental. Ollama, LM Studio and MLX need no key. Smaller local models miss clicks more often than Haiku 5.5."
    }
}

fn looks_like_gemini(endpoint: &str, model: &str) -> bool {
    let host = endpoint.to_lowercase();
    let model = model.to_lowercase();
    host.contains("googleapis.com") || host.contains("gemini") || model.contains("gemini")
}

fn connect_primary_title(has_key_or_local_ready: bool, rejected_same: bool) -> &'static str {
    if rejected_same {
        "Continue anyway"
    } else if has_key_or_local_ready {
        "Continue"
    } else {
        "Skip for now"
    }
}

fn connect_primary_label(
    has_key_or_local_ready: bool,
    rejected_same: bool,
    saving: bool,
) -> &'static str {
    if saving {
        "Saving key…"
    } else {
        connect_primary_title(has_key_or_local_ready, rejected_same)
    }
}

/// Removes whitespace and control characters from pasted/typed API key text. Provider keys
/// never contain whitespace; clipboard newlines and stray spaces are the usual paste accidents.
fn sanitize_api_key(raw: &str) -> String {
    raw.chars()
        .filter(|ch| !ch.is_control() && !ch.is_whitespace())
        .collect()
}

/// Appends sanitized text while keeping the key within the same 260-character cap as the shared
/// text fields. Existing content is never rewritten.
#[cfg(test)]
fn append_api_key(existing: &str, addition: &str) -> String {
    let cleaned = sanitize_api_key(addition);
    if cleaned.is_empty() {
        return existing.to_string();
    }
    let mut out = existing.to_string();
    let existing_count = existing.chars().count();
    if existing_count >= API_KEY_MAX_CHARS {
        return out;
    }
    let room = API_KEY_MAX_CHARS - existing_count;
    out.extend(cleaned.chars().take(room));
    out
}

/// Local format check shown inline before anything is written to the Keychain. Returns `None`
/// for an empty key (Skip for now) or a plausible key.
fn api_key_problem(key: &str) -> Option<&'static str> {
    if key.is_empty() {
        return None;
    }
    if key.chars().any(|ch| ch.is_whitespace() || ch.is_control()) {
        return Some("That key has spaces or line breaks in it. Paste only the key.");
    }
    let count = key.chars().count();
    if count < 6 {
        return Some("That key looks too short. Check that you copied all of it.");
    }
    if count > API_KEY_MAX_CHARS {
        return Some("That key is too long. Check that you pasted only the API key.");
    }
    if !key.is_ascii() {
        return Some("That key has unexpected characters. API keys use plain ASCII.");
    }
    None
}

/// Text shown inside the cloud API key field. Masked input never reveals the key length past 48
/// bullets; focused fields get a trailing caret like the shared Scribble text fields.
#[cfg(test)]
fn api_key_display(input: &str, placeholder: &str, show: bool, focused: bool) -> String {
    if input.is_empty() {
        return if focused {
            "│".to_string()
        } else {
            placeholder.to_string()
        };
    }
    let body = if show {
        input.to_string()
    } else {
        "•".repeat(input.chars().count().min(48))
    };
    if focused { format!("{body}│") } else { body }
}

/// Whether the Local tab has enough valid-looking configuration to save and continue.
fn local_endpoint_ready(url: &str) -> bool {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or("");
    !rest.is_empty()
        && !rest.starts_with('/')
        && !trimmed
            .chars()
            .any(|ch| ch.is_whitespace() || ch.is_control())
}

fn local_config_problem(url: &str, model: &str) -> Option<&'static str> {
    if model.trim().is_empty() {
        return Some("Enter a model ID, like qwen3.5:9b.");
    }
    if !local_endpoint_ready(url) {
        return Some("Enter an http:// or https:// endpoint URL.");
    }
    None
}

fn permissions_primary_title(all_granted: bool) -> &'static str {
    if all_granted {
        "Continue"
    } else {
        "Continue anyway"
    }
}

/// What clicking the trailing button on a permission card should do. Mirrors Swift's
/// `requestMicPermission` / `PermissionQuestion.ask`: ask macOS directly when it can show its
/// own question, otherwise open the matching Privacy & Security pane.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PermissionGrantPlan {
    AlreadyGranted,
    RequestSystemPrompt,
    OpenSettings,
}

/// `AVAuthorizationStatus`: 0 not determined, 1 restricted, 2 denied, 3 authorized.
#[cfg(any(target_os = "macos", test))]
fn microphone_grant_plan(status: i64) -> PermissionGrantPlan {
    match status {
        3 => PermissionGrantPlan::AlreadyGranted,
        0 => PermissionGrantPlan::RequestSystemPrompt,
        _ => PermissionGrantPlan::OpenSettings,
    }
}

fn permission_allow_label(granted: bool, denied: bool) -> &'static str {
    if granted {
        "Allowed"
    } else if denied {
        "Open Settings"
    } else {
        "Allow"
    }
}

fn voice_pack_detail(local_available: bool) -> &'static str {
    if local_available {
        "Installed. Runs on this Mac ($0, offline)."
    } else {
        "Downloads (~148 MB, $0) once, then runs offline on this Mac."
    }
}

fn voice_pack_download_detail(percent: Option<u8>) -> String {
    match percent {
        Some(pct) => format!("Downloading Whisper base.en… {pct}%. You can finish setup now."),
        None => "Downloading Whisper base.en… You can finish setup now.".to_string(),
    }
}

fn download_percent_from_bytes(downloaded: u64, total: u64) -> u8 {
    if total == 0 {
        return 0;
    }
    (((downloaded as f64 / total as f64) * 100.0).round() as i64).clamp(0, 100) as u8
}

/// True when any GGML Whisper model `whisper.cpp` can use sits in `dir` (the same discovery the
/// voice worker's `LocalWhisperStt::auto_discover` uses).
fn voice_model_installed_in(dir: &Path) -> bool {
    cue_audio::discover_model_in_dir(dir).is_some()
}

/// Writes the tiny `onboarding_completed` marker (same file name and contents as
/// `app_state::persist_onboarding_completed`, but path-injectable for tests).
fn write_marker_file(path: &Path) -> bool {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && std::fs::create_dir_all(parent).is_err()
    {
        return false;
    }
    std::fs::write(path, "completed\n").is_ok()
}

fn persist_completion_marker() -> bool {
    match onboarding_marker_path() {
        Some(path) => write_marker_file(&path),
        None => false,
    }
}

struct TipRow {
    icon: Icon,
    headline: String,
    detail: &'static str,
}

fn done_tips(wake_word: &str, command_shortcut: &str) -> Vec<TipRow> {
    let wake = wake_display(wake_word);
    let shortcut = command_shortcut.trim();
    vec![
        TipRow {
            icon: Icon::Waveform,
            headline: format!("\"{wake}, open YouTube\""),
            detail: "Say it once, then keep talking naturally",
        },
        TipRow {
            icon: Icon::Hand,
            headline: "\"What is this?\"".to_string(),
            detail: "Explains what is under your cursor",
        },
        TipRow {
            icon: Icon::Repeat,
            headline: "\"Save that as a skill\"".to_string(),
            detail: "After a task, so you can run it again by name",
        },
        TipRow {
            icon: Icon::Command,
            headline: if shortcut.is_empty() {
                "Type to Cue from its menu".to_string()
            } else {
                shortcut.to_string()
            },
            detail: if shortcut.is_empty() {
                "When you would rather not talk"
            } else {
                "Press to talk without its name, twice to type"
            },
        },
        TipRow {
            icon: Icon::Stop,
            headline: "To stop Cue".to_string(),
            detail: "Press Esc twice, say \"stop\", or click the square on the pill",
        },
    ]
}

// ---------------------------------------------------------------------------
// Small shared pieces for this surface
// ---------------------------------------------------------------------------

fn check_circle(palette: ScribblePalette, size: f32) -> Div {
    div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .w(px(size))
        .h(px(size))
        .rounded(px(size * 0.5))
        .bg(palette.vermilion)
        .child(icon(Icon::Check, size * 0.58, palette.on_ink))
}

fn step_header(
    title: &str,
    subtitle: &str,
    pose: CuePose,
    seed_key: &str,
    palette: ScribblePalette,
) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(14.0))
        .w_full()
        .child(render_cue_mascot_at(pose, palette, 56.0))
        .child(
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(px(4.0))
                .flex_1()
                .min_w_0()
                .child(serif_title(title, 22.0, palette.ink))
                .child(title_underline(
                    palette,
                    180.0,
                    6.0,
                    &format!("{seed_key}.underline"),
                ))
                .child(
                    div()
                        .text_size(px(12.5))
                        .line_height(px(17.0))
                        .text_color(palette.muted_ink)
                        .child(subtitle.to_string()),
                ),
        )
}

#[allow(clippy::too_many_arguments)]
fn footer_nav(
    palette: ScribblePalette,
    actions: &AppActions,
    back_disabled: bool,
    primary_title: &str,
    primary_highlighted: bool,
    primary_disabled: bool,
    on_primary: impl Fn(&mut ScribbleApp, &mut Window, &mut Context<ScribbleApp>) + 'static,
) -> Div {
    let mut row = div()
        .flex()
        .flex_row()
        .flex_shrink_0()
        .items_center()
        .gap(px(10.0))
        .w_full()
        .pt(px(8.0));
    let back_step = ONBOARDING_UI.with(|u| back_target_for_step(u.borrow().step));
    if let Some(back_step) = back_step {
        row = row.child(scribble_button(
            "onboarding-back",
            "Back",
            palette,
            false,
            false,
            false,
            back_disabled,
            false,
            actions.click(move |this, window, cx| {
                focus_onboarding(this, window, cx);
                go_to_step(back_step, this, cx);
            }),
        ));
    }
    row = row.child(div().flex_1().min_w_0().child(scribble_button(
        "onboarding-next",
        primary_title,
        palette,
        primary_highlighted,
        false,
        false,
        primary_disabled,
        true,
        actions.click(on_primary),
    )));
    row
}

/// Backed key-entry field for onboarding (38 pt tall, radius 8, mono 12.5) with a working
/// Show / Hide toggle. Clicking the field focuses the dedicated onboarding root handle so
/// [`onboarding_key_down`] receives paste/typing even if a shared text field was used earlier.
fn onboarding_key_field(
    app: &ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
    placeholder: &str,
) -> Div {
    let state = &app.state;
    let is_focused = state.focused_input == Some(InputField::SettingsApiKey);
    let has_input = !state.api_key_input.is_empty();
    let cursor_state = ONBOARDING_UI.with(|u| u.borrow().api_key_cursor);
    let display_text = if state.show_api_key {
        state.api_key_input.clone()
    } else {
        "•".repeat(state.api_key_input.chars().count().min(48))
    };
    let visibility_label = if state.show_api_key { "Hide" } else { "Show" };
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(6.0))
        .w_full()
        .h(px(38.0))
        .px(px(12.0))
        .rounded(px(8.0))
        .bg(palette.paper)
        .border(px(if is_focused {
            1.5
        } else {
            ScribbleMetrics::HAIRLINE
        }))
        .border_color(if is_focused {
            palette.vermilion
        } else {
            palette.ink
        })
        .overflow_hidden()
        .child(
            div()
                .id("onboarding-key-input")
                .cursor_text()
                .flex()
                .items_center()
                .flex_1()
                .min_w_0()
                .h_full()
                .overflow_hidden()
                .font_family("Menlo")
                .text_size(px(12.5))
                .line_height(px(36.0))
                .on_click(actions.click(|this, window, cx| {
                    blur_text_targets();
                    focus_onboarding(this, window, cx);
                    this.state
                        .set_focused_input(Some(InputField::SettingsApiKey));
                    let len = this.state.api_key_input.chars().count();
                    ONBOARDING_UI.with(|u| {
                        u.borrow_mut().api_key_cursor = TextCursorState {
                            cursor: len,
                            selection_anchor: None,
                        };
                    });
                    ensure_caret_blink_timer(cx);
                    cx.notify();
                }))
                .child(render_editable_text(
                    &display_text,
                    placeholder,
                    is_focused,
                    cursor_state,
                    12.5,
                    palette,
                )),
        )
        .when(has_input, |row| {
            row.child(
                div()
                    .id("onboarding-key-visibility")
                    .cursor_pointer()
                    .flex_shrink_0()
                    .px(px(4.0))
                    .py(px(2.0))
                    .rounded(px(5.0))
                    .text_size(px(11.0))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(palette.vermilion)
                    .hover(move |style| style.opacity(0.75))
                    .on_click(actions.click(|this, window, cx| {
                        focus_onboarding(this, window, cx);
                        this.state.show_api_key = !this.state.show_api_key;
                        if this.state.focused_input.is_none() {
                            this.state
                                .set_focused_input(Some(InputField::SettingsApiKey));
                            ensure_caret_blink_timer(cx);
                        }
                        cx.notify();
                    }))
                    .child(visibility_label),
            )
        })
}

fn input_field_row(
    label: &str,
    id: &'static str,
    target: TextTarget,
    placeholder: &str,
    actions: &AppActions,
    palette: ScribblePalette,
) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(5.0))
        .w_full()
        .child(
            div()
                .text_size(px(12.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette.muted_ink)
                .child(label.to_string()),
        )
        .child(text_field(
            id,
            target,
            placeholder,
            actions,
            palette,
            TextFieldSpec {
                height: 36.0,
                px: 12.0,
                font_size: 12.5,
                mono: true,
                width: None,
                radius: 8.0,
            },
        ))
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Renders the 1:1 Scribble onboarding wizard (`OnboardingRootView`).
pub fn render_onboarding_view(app: &ScribbleApp, actions: &AppActions) -> Div {
    let palette = ScribblePalette::for_mode(app.state.settings.theme);
    let (step, started_at_welcome, asks_about_updates, preview_stage, focus_handle) = ONBOARDING_UI
        .with(|u| {
            let mut ui = u.borrow_mut();
            sync_step_from_state(&mut ui, app.state.onboarding_step);
            // The persisted provider is the single source of truth for the selected tab.
            ui.provider = app.state.provider;
            (
                ui.step,
                ui.started_at_welcome,
                ui.asks_about_updates(),
                ui.preview,
                ui.focus.clone(),
            )
        });

    let content = match step {
        STEP_WELCOME => welcome_step(preview_stage, palette, actions),
        STEP_CONNECT => connect_step(app, palette, actions),
        STEP_PERMISSIONS => permissions_step(app, palette, actions),
        STEP_UPDATES => updates_step(palette, actions),
        STEP_VOICE => voice_step(app, palette, actions),
        _ => done_step(app, palette, actions),
    };

    // Swift shows the pill progress only when setup began at Welcome (`initialStep == 0`).
    let shows_progress = started_at_welcome && dotted_steps(asks_about_updates).contains(&step);
    let fade_id = ElementId::Name(format!("onboarding-step-{step}").into());

    let mut card = div()
        .id("onboarding-root")
        .relative()
        .w(px(ONBOARDING_CONTENT_WIDTH))
        .max_w_full()
        // Fixed content height (not min-height): 556 pt leaves exactly 500 pt for the step
        // body after the 12/24 padding and 20 pt progress bar, so nothing ever overflows the
        // window and the pinned footers stay inside the viewport.
        .h(px(ONBOARDING_CONTENT_HEIGHT))
        .flex()
        .flex_col()
        .bg(palette.paper)
        .overflow_hidden()
        .child(dot_grid(palette))
        .child(
            div()
                .relative()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .px(px(ONBOARDING_PAD_X))
                .pt(px(ONBOARDING_PAD_TOP))
                .pb(px(ONBOARDING_PAD_BOTTOM))
                // 20 pt top bar with pill progress (steps 1–4 only)
                .child(top_bar(step, shows_progress, asks_about_updates, palette))
                // Current step, clipped to the 440×500 content box
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .w(px(ONBOARDING_STEP_WIDTH))
                        .h(px(ONBOARDING_STEP_HEIGHT))
                        .min_h_0()
                        .overflow_hidden()
                        .child(
                            content.h_full().min_h(px(0.0)).with_animation(
                                fade_id,
                                Animation::new(Duration::from_millis(180))
                                    .with_easing(gpui::ease_out_quint()),
                                |this, delta| this.opacity(delta),
                            ),
                        ),
                ),
        );
    if let Some(handle) = focus_handle {
        let key_actions = actions.clone();
        card = card
            .track_focus(&handle)
            .on_key_down(move |event, window, cx| {
                let app = key_actions.app.clone();
                app.update(cx, |this, cx| {
                    onboarding_key_down(this, event, window, cx);
                });
            });
    }
    div().w_full().flex().justify_center().child(card)
}

fn top_bar(
    step: usize,
    shows_progress: bool,
    asks_about_updates: bool,
    palette: ScribblePalette,
) -> Div {
    let mut bar = div()
        .flex()
        .flex_row()
        .items_center()
        .h(px(ONBOARDING_TOP_BAR_HEIGHT))
        .w_full();
    if !shows_progress {
        return bar;
    }
    bar = bar.child(div().w(px(44.0)));
    let dots = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(8.0))
        .children(dotted_steps(asks_about_updates).iter().map(|&index| {
            let active = index == step;
            let done = index < step;
            div()
                .w(px(if active { 18.0 } else { 7.0 }))
                .h(px(6.0))
                .rounded(px(3.0))
                .bg(if active {
                    palette.vermilion
                } else if done {
                    palette.ink
                } else {
                    palette.ink_faint
                })
                .border(px(if active || done { 1.1 } else { 0.7 }))
                .border_color(palette.ink)
        }));
    bar.child(div().flex_1().flex().justify_center().child(dots))
        .child(div().w(px(44.0)))
}

// ---------------------------------------------------------------------------
// Step 0 — Welcome (Meet Cue)
// ---------------------------------------------------------------------------

fn welcome_pose(stage: PreviewStage) -> CuePose {
    match stage {
        PreviewStage::Idle => CuePose::Resting,
        PreviewStage::Listening => CuePose::Listening,
        PreviewStage::Thinking => CuePose::Thinking,
        PreviewStage::Opening => CuePose::Acting,
        PreviewStage::Replied => CuePose::Done,
    }
}

fn mini_preview_card(stage: PreviewStage, palette: ScribblePalette) -> Div {
    match stage {
        PreviewStage::Idle => div(),
        PreviewStage::Listening | PreviewStage::Thinking | PreviewStage::Opening => {
            let label = match stage {
                PreviewStage::Listening => "Listening",
                PreviewStage::Thinking => "Thinking",
                _ => "Opening",
            };
            let caption = if stage == PreviewStage::Listening {
                "\"Hey Cue, open YouTube\""
            } else {
                "Handled locally"
            };
            div()
                .flex()
                .flex_col()
                .items_center()
                .gap(px(8.0))
                .child(scribble_card(
                    palette,
                    10.0,
                    3.0,
                    ScribbleMetrics::LINE,
                    8.0,
                    "onboarding.preview.pill",
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .px(px(6.0))
                        .child(
                            div()
                                .w(px(7.0))
                                .h(px(7.0))
                                .rounded(px(3.5))
                                .bg(palette.vermilion),
                        )
                        .child(
                            div()
                                .text_size(px(12.5))
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child(label),
                        )
                        .child(div().w(px(8.0)).h(px(8.0)).rounded(px(2.0)).bg(palette.ink)),
                ))
                .child(
                    div()
                        .font_family("Menlo")
                        .text_size(px(11.0))
                        .text_color(palette.muted_ink)
                        .child(caption),
                )
        }
        PreviewStage::Replied => scribble_card(
            palette,
            12.0,
            3.0,
            ScribbleMetrics::LINE,
            12.0,
            "onboarding.preview.reply",
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(px(3.0))
                .max_w(px(320.0))
                .child(serif_title("Cue", 13.0, palette.vermilion))
                .child(
                    div()
                        .text_size(px(12.5))
                        .line_height(px(17.5))
                        .text_color(palette.ink)
                        .child("Opened YouTube. Replies stream into a small index card like this."),
                ),
        ),
    }
}

fn welcome_step(preview: PreviewStage, palette: ScribblePalette, actions: &AppActions) -> Div {
    let preview_label = if preview == PreviewStage::Idle {
        "Play preview"
    } else {
        "Replay preview"
    };
    let preview_icon = if preview == PreviewStage::Idle {
        Icon::Play
    } else {
        Icon::Refresh
    };
    let scroll_handle = ONBOARDING_UI.with(|u| u.borrow().scroll_handle.clone());

    let body = div()
        .id("onboarding-welcome-scroll")
        .flex()
        .flex_col()
        .flex_1()
        .min_h(px(0.0))
        .w_full()
        .overflow_y_scroll()
        .track_scroll(&scroll_handle)
        .child(
            div()
                .flex()
                .flex_col()
                .items_center()
                .flex_shrink_0()
                .min_h_full()
                .w_full()
                .child(div().flex_1())
                .child(render_cue_mascot_at(welcome_pose(preview), palette, 98.0))
                .child(div().pb(px(18.0)))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(4.0))
                        .child(serif_title("Meet Cue", 30.0, palette.ink))
                        .child(title_underline(
                            palette,
                            140.0,
                            7.0,
                            "onboarding.welcome.underline",
                        )),
                )
                .child(
                    div()
                        .pt(px(10.0))
                        .px(px(12.0))
                        .text_align(TextAlign::Center)
                        .text_size(px(14.0))
                        .line_height(px(21.0))
                        .text_color(palette.muted_ink)
                        .child(
                            "Hands-free voice control for your Mac.\nLocal speech, your own API key.",
                        ),
                )
                // Preview stage: 20 pt tall idle, 96 pt while a preview is showing (+ 18 pt top padding)
                .child(
                    div()
                        .pt(px(18.0))
                        .h(px(if preview == PreviewStage::Idle {
                            38.0
                        } else {
                            114.0
                        }))
                        .flex()
                        .items_center()
                        .justify_center()
                        .when(preview != PreviewStage::Idle, |d| {
                            d.child(mini_preview_card(preview, palette))
                        }),
                )
                .child(div().flex_1()),
        );

    div()
        .flex()
        .flex_col()
        .items_center()
        .flex_1()
        .min_h(px(0.0))
        .w_full()
        .child(body)
        .child(
            div()
                .flex()
                .flex_col()
                .flex_shrink_0()
                .gap(px(10.0))
                .w_full()
                .pt(px(8.0))
                .child(scribble_button(
                    "onboarding-get-started",
                    "Get Started",
                    palette,
                    true,
                    false,
                    false,
                    false,
                    true,
                    actions.click(|this, window, cx| {
                        focus_onboarding(this, window, cx);
                        go_to_step(STEP_CONNECT, this, cx);
                    }),
                ))
                .child(
                    div()
                        .id("onboarding-play-preview")
                        .cursor_pointer()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_center()
                        .gap(px(6.0))
                        .h(px(28.0))
                        .w_full()
                        .rounded(px(8.0))
                        .hover(move |style| style.opacity(0.75))
                        .on_click(actions.click(|this, window, cx| {
                            focus_onboarding(this, window, cx);
                            start_mini_preview(cx);
                        }))
                        .child(icon(preview_icon, 11.0, palette.muted_ink))
                        .child(
                            div()
                                .text_size(px(12.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(palette.muted_ink)
                                .child(preview_label),
                        ),
                ),
        )
}

// ---------------------------------------------------------------------------
// Step 1 — Connect a model
// ---------------------------------------------------------------------------

fn provider_tab_label(provider: ModelProvider) -> &'static str {
    match provider {
        ModelProvider::OpenRouter => "OpenRouter",
        ModelProvider::Anthropic => "Anthropic",
        ModelProvider::OpenAi => "OpenAI",
        ModelProvider::Google => "Gemini",
        ModelProvider::LocalOllama => "Local",
        ModelProvider::ClaudeCode => "Claude Code",
        ModelProvider::Codex => "Codex",
        ModelProvider::Antigravity => "Antigravity",
        ModelProvider::OpenCode => "OpenCode",
    }
}

/// Compact model chips for the selected cloud provider. Selecting a chip calls
/// `select_model`, which updates `CueAppState.selected_model` and persists `ui_prefs.json`.
fn model_picker_row(
    provider: ModelProvider,
    selected_model: &str,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let models = provider.models();
    div()
        .flex()
        .flex_col()
        .items_start()
        .gap(px(5.0))
        .w_full()
        .child(
            div()
                .text_size(px(12.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette.muted_ink)
                .child("Model"),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap(px(5.0))
                .w_full()
                .children(models.iter().map(|model| {
                    let model = *model;
                    let selected = selected_model == model;
                    scribble_button(
                        SharedString::from(format!("onboarding-model-{model}")),
                        model,
                        palette,
                        selected,
                        true,
                        selected,
                        false,
                        false,
                        actions.click(move |this, window, cx| {
                            focus_onboarding(this, window, cx);
                            this.select_model(model);
                            cx.notify();
                        }),
                    )
                })),
        )
}

fn connect_step(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let (key_error, saving_key, scroll_handle) = ONBOARDING_UI.with(|u| {
        let ui = u.borrow();
        (
            ui.key_error.clone(),
            ui.saving_key,
            ui.scroll_handle.clone(),
        )
    });
    let provider = state.provider;
    let key_source = api_key_source_for(provider, state.api_key_configured);
    let selected_key_saved = key_source != ApiKeySource::None;
    let showing_saved = selected_key_saved && state.api_key_input.is_empty();
    let local_url = text_value(TextTarget::OnboardingLocalUrl);
    let local_model = text_value(TextTarget::OnboardingLocalModel);
    let local_ready = provider == ModelProvider::LocalOllama
        && local_config_problem(&local_url, &local_model).is_none();
    let trimmed = state.api_key_input.trim();
    let key_plausible = !trimmed.is_empty() && api_key_problem(trimmed).is_none();
    let acp_detected = provider.acp_agent().map(|agent| {
        if cfg!(test) {
            cue_core::AcpDetectionStatus {
                agent,
                installed: false,
                executable_path: None,
                transport: None,
                install_hint: agent.install_hint(),
            }
        } else {
            state.acp_status(agent)
        }
    });
    let has_key_or_local_ready = if let Some(ref detected) = acp_detected {
        detected.installed
    } else if provider == ModelProvider::LocalOllama {
        local_ready
    } else {
        selected_key_saved || key_plausible
    };
    let rejected_same = key_error.is_some();

    // Provider strip: 4 equal-width compact Scribble buttons (selected = bold + primary + circled)
    let strip = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(6.0))
        .w_full()
        .pt(px(18.0))
        .children(ModelProvider::ALL.into_iter().map(|item| {
            let selected = item == provider;
            let label = provider_tab_label(item);
            div().flex_1().min_w(px(0.0)).child(scribble_button(
                SharedString::from(format!("onboarding-provider-{label}")),
                label,
                palette,
                selected,
                true,
                selected,
                saving_key,
                true,
                actions.click(move |this, window, cx| {
                    focus_onboarding(this, window, cx);
                    blur_text_targets();
                    // Clicking the already-selected tab must not wipe what was typed.
                    if this.state.provider == item {
                        return;
                    }
                    this.state.api_key_input.clear();
                    this.state.show_api_key = false;
                    this.state.api_key_status = None;
                    this.select_provider(item);
                    ONBOARDING_UI.with(|u| {
                        let mut ui = u.borrow_mut();
                        ui.provider = item;
                        ui.key_error = None;
                        ui.saving_key = false;
                        ui.key_save_generation = ui.key_save_generation.wrapping_add(1);
                    });
                    cx.notify();
                }),
            ))
        }));

    // Subscription CLI strip (ACP — no API key required)
    let acp_strip = div()
        .flex()
        .flex_col()
        .items_start()
        .gap(px(6.0))
        .w_full()
        .pt(px(10.0))
        .child(
            div()
                .text_size(px(11.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette.muted_ink)
                .child("Or use your agent subscription (no API key)"),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(6.0))
                .w_full()
                .children(ModelProvider::ACP_PROVIDERS.into_iter().map(|item| {
                    let selected = item == provider;
                    let label = provider_tab_label(item);
                    let installed = !cfg!(test)
                        && item
                            .acp_agent()
                            .is_some_and(|agent| state.acp_status(agent).installed);
                    let button_label = if installed {
                        format!("{label} ✓")
                    } else {
                        label.to_string()
                    };
                    div().flex_1().min_w(px(0.0)).child(scribble_button(
                        SharedString::from(format!("onboarding-provider-{label}")),
                        button_label,
                        palette,
                        selected,
                        true,
                        selected,
                        saving_key,
                        true,
                        actions.click(move |this, window, cx| {
                            focus_onboarding(this, window, cx);
                            blur_text_targets();
                            if this.state.provider == item {
                                return;
                            }
                            this.state.api_key_input.clear();
                            this.state.show_api_key = false;
                            this.state.api_key_status = None;
                            this.select_provider(item);
                            ONBOARDING_UI.with(|u| {
                                let mut ui = u.borrow_mut();
                                ui.provider = item;
                                ui.key_error = None;
                                ui.saving_key = false;
                                ui.key_save_generation = ui.key_save_generation.wrapping_add(1);
                            });
                            cx.notify();
                        }),
                    ))
                })),
        );

    // Provider card
    let card = if let Some(ref detected) = acp_detected {
        let agent = detected.agent;
        let status_row = if let Some(path) = &detected.executable_path {
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .w_full()
                .min_h(px(38.0))
                .px(px(12.0))
                .py(px(8.0))
                .rounded(px(8.0))
                .bg(palette.paper)
                .border(px(ScribbleMetrics::HAIRLINE))
                .border_color(palette.ink)
                .child(check_circle(palette, 15.0))
                .child(
                    div()
                        .text_size(px(12.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.ink)
                        .child(format!("Detected at {}", path.display())),
                )
        } else {
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .w_full()
                .min_h(px(38.0))
                .px(px(12.0))
                .py(px(8.0))
                .rounded(px(8.0))
                .bg(palette.paper)
                .border(px(ScribbleMetrics::HAIRLINE))
                .border_color(palette.amber)
                .child(status_badge(
                    "Not found",
                    Some(Icon::Info),
                    palette.amber,
                    palette,
                ))
                .child(
                    div()
                        .text_size(px(12.0))
                        .text_color(palette.muted_ink)
                        .child(agent.install_hint()),
                )
        };
        div().pt(px(14.0)).w_full().child(scribble_card(
            palette,
            12.0,
            3.0,
            ScribbleMetrics::LINE,
            14.0,
            "onboarding.acp.card",
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(px(8.0))
                .w_full()
                .child(
                    div()
                        .text_size(px(13.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.ink)
                        .child(agent.subscription_note()),
                )
                .child(status_row)
                .child(
                    div()
                        .pt(px(2.0))
                        .text_size(px(11.5))
                        .line_height(px(16.0))
                        .text_color(palette.muted_ink)
                        .child("No API key required. Cue communicates locally over ACP stdio and keeps all desktop actions behind SafetyGate."),
                ),
        ))
    } else if provider == ModelProvider::LocalOllama {
        let endpoint = text_value(TextTarget::OnboardingLocalUrl);
        let is_gemini = looks_like_gemini(&endpoint, &local_model);
        div().pt(px(14.0)).w_full().child(scribble_card(
            palette,
            12.0,
            3.0,
            ScribbleMetrics::LINE,
            14.0,
            "onboarding.local.card",
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(px(11.0))
                .w_full()
                .child(input_field_row(
                    "Endpoint URL",
                    "onboarding-local-url",
                    TextTarget::OnboardingLocalUrl,
                    "http://localhost:11434/v1",
                    actions,
                    palette,
                ))
                .child(input_field_row(
                    "Model ID",
                    "onboarding-local-model",
                    TextTarget::OnboardingLocalModel,
                    "qwen3.5:9b",
                    actions,
                    palette,
                ))
                .child(input_field_row(
                    "API Key (optional)",
                    "onboarding-local-key",
                    TextTarget::OnboardingLocalKey,
                    "Only if your server requires one",
                    actions,
                    palette,
                ))
                .when(key_error.is_none(), |d| {
                    d.child(
                        div()
                            .text_size(px(11.5))
                            .line_height(px(16.0))
                            .text_color(palette.muted_ink)
                            .child(local_model_note(is_gemini)),
                    )
                }),
        ))
    } else {
        let (placeholder, hint) = cloud_key_details(provider, state.selected_model.as_str());
        let provider_label = provider_tab_label(provider);
        let body = if showing_saved {
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .w_full()
                .h(px(38.0))
                .px(px(12.0))
                .rounded(px(8.0))
                .bg(palette.paper)
                .border(px(ScribbleMetrics::HAIRLINE))
                .border_color(palette.ink)
                .child(check_circle(palette, 15.0))
                .child(
                    div()
                        .text_size(px(13.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.ink)
                        .child(api_key_source_label(key_source, true)),
                )
        } else {
            div()
                .w_full()
                .child(onboarding_key_field(app, palette, actions, placeholder))
        };
        div().pt(px(16.0)).w_full().child(scribble_card(
            palette,
            12.0,
            3.0,
            ScribbleMetrics::LINE,
            14.0,
            "onboarding.cloud.card",
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(px(8.0))
                .w_full()
                .child(model_picker_row(
                    provider,
                    state.selected_model.as_str(),
                    palette,
                    actions,
                ))
                .child(
                    div()
                        .text_size(px(12.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.muted_ink)
                        .child(format!("{provider_label} API key")),
                )
                .child(body)
                .child(
                    div()
                        .pt(px(2.0))
                        .text_size(px(11.5))
                        .line_height(px(16.0))
                        .text_color(palette.muted_ink)
                        .child(hint),
                ),
        ))
    };

    // The step body (header + provider strip + card + inline feedback) scrolls inside the 500 pt
    // body box; the Keychain note and Back / primary footer stay pinned and can never be clipped.
    let mut body = div()
        .id("onboarding-connect-scroll")
        .flex()
        .flex_col()
        .flex_1()
        .min_h(px(0.0))
        .w_full()
        .overflow_y_scroll()
        .track_scroll(&scroll_handle)
        .child(div().pt(px(14.0)).w_full().child(step_header(
            "Connect a model",
            "Tuned best for Claude Haiku 5.5. Local models are experimental.",
            CuePose::Listening,
            "onboarding.model",
            palette,
        )))
        .child(strip)
        .child(acp_strip)
        .child(card);

    if let Some(error) = key_error.as_deref() {
        body = body.child(
            div()
                .pt(px(8.0))
                .text_size(px(12.0))
                .line_height(px(16.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette.amber)
                .child(error.to_string()),
        );
    } else if saving_key {
        body = body.child(
            div()
                .pt(px(8.0))
                .text_size(px(12.0))
                .line_height(px(16.0))
                .text_color(palette.muted_ink)
                .child("Saving to macOS Keychain…"),
        );
    } else if let Some(status) = state
        .api_key_status
        .as_deref()
        .filter(|status| !status.is_empty() && !status.starts_with("No "))
    {
        let normalized = normalize_api_key_status_message(provider, status, key_source);
        body = body.child(
            div()
                .pt(px(8.0))
                .text_size(px(12.0))
                .line_height(px(16.0))
                .text_color(palette.muted_ink)
                .child(normalized),
        );
    }
    body = body.child(div().min_h(px(8.0)).flex_1());

    let footer_lock = div()
        .flex()
        .flex_row()
        .items_center()
        .flex_shrink_0()
        .gap(px(6.0))
        .pb(px(12.0))
        .pt(px(8.0))
        .child(icon(Icon::Lock, 11.0, palette.muted_ink))
        .child(
            div()
                .text_size(px(11.0))
                .text_color(palette.muted_ink)
                .child("Stored in macOS Keychain. Sent only to your chosen provider."),
        );

    let primary_title = connect_primary_label(has_key_or_local_ready, rejected_same, saving_key);
    let primary_highlighted = (has_key_or_local_ready || rejected_same) && !saving_key;
    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .w_full()
        .child(body)
        .child(footer_lock)
        .child(footer_nav(
            palette,
            actions,
            saving_key,
            primary_title,
            primary_highlighted,
            saving_key,
            move |this, window, cx| {
                focus_onboarding(this, window, cx);
                connect_primary(this, cx);
            },
        ))
}

/// Primary action on the Connect step: local validation, Keychain save with runtime feedback,
/// and navigation to Permissions on success (or Skip for now when no key was entered).
fn connect_primary(this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    let (key_error, saving_key) = ONBOARDING_UI.with(|u| {
        let ui = u.borrow();
        (ui.key_error.clone(), ui.saving_key)
    });
    if saving_key {
        return;
    }
    blur_text_targets();
    let provider = this.state.provider;

    if provider.is_acp() {
        this.state.set_focused_input(None);
        go_to_step(STEP_PERMISSIONS, this, cx);
        return;
    }

    if provider == ModelProvider::LocalOllama {
        let url = text_value(TextTarget::OnboardingLocalUrl);
        let model = text_value(TextTarget::OnboardingLocalModel)
            .trim()
            .to_string();
        let local_key = sanitize_api_key(&text_value(TextTarget::OnboardingLocalKey));
        if let Some(problem) = local_config_problem(&url, &model) {
            if key_error.is_some() {
                // Continue anyway: leave the incomplete local config untouched.
                this.state.set_focused_input(None);
                go_to_step(STEP_PERMISSIONS, this, cx);
            } else {
                ONBOARDING_UI.with(|u| {
                    u.borrow_mut().key_error = Some(problem.to_string());
                });
                cx.notify();
            }
            return;
        }
        if this.state.selected_model != model {
            this.select_model(model);
        }
        if !local_key.is_empty() {
            this.state.api_key_input = local_key;
            this.state.show_api_key = false;
            this.save_api_key();
        }
        this.state.set_focused_input(None);
        go_to_step(STEP_PERMISSIONS, this, cx);
        return;
    }

    let key = this.state.api_key_input.trim().to_string();
    let configured = this.state.provider == provider && this.state.api_key_configured;
    if key.is_empty() {
        // "Skip for now" (no key) or "Continue" (already saved): never writes a bogus key.
        this.state.set_focused_input(None);
        go_to_step(STEP_PERMISSIONS, this, cx);
        return;
    }
    if let Some(problem) = api_key_problem(&key) {
        if key_error.is_some() {
            // Second press ("Continue anyway") proceeds without saving the malformed key.
            this.state.api_key_input.clear();
            this.state.set_focused_input(None);
            go_to_step(STEP_PERMISSIONS, this, cx);
        } else {
            ONBOARDING_UI.with(|u| {
                u.borrow_mut().key_error = Some(problem.to_string());
            });
            cx.notify();
        }
        return;
    }
    if key_error.is_some() {
        // Continue anyway after a previous Keychain save problem.
        this.state.api_key_input.clear();
        this.state.set_focused_input(None);
        go_to_step(STEP_PERMISSIONS, this, cx);
        return;
    }

    // Save to the OS Keychain (service `com.aere.cue`) and wait for the runtime confirmation
    // before moving on, so a failed save is reported inline instead of silently lost.
    let was_configured = configured;
    let generation = ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.saving_key = true;
        ui.key_error = None;
        ui.key_save_generation = ui.key_save_generation.wrapping_add(1);
        ui.key_save_generation
    });
    this.state.api_key_input = key.clone();
    this.state.show_api_key = false;
    this.state.api_key_status = None;
    this.save_api_key();
    cx.notify();
    spawn_key_save_wait(cx, provider, key, generation, was_configured);
}

fn spawn_key_save_wait(
    cx: &mut Context<ScribbleApp>,
    provider: ModelProvider,
    key: String,
    generation: u64,
    was_configured: bool,
) {
    cx.spawn(async move |this, cx| {
        for _ in 0..50 {
            cx.background_executor()
                .timer(Duration::from_millis(100))
                .await;
            let keep_waiting = this
                .update(cx, |this, cx| {
                    let still_current = ONBOARDING_UI.with(|u| {
                        let ui = u.borrow();
                        ui.key_save_generation == generation
                            && ui.saving_key
                            && ui.step == STEP_CONNECT
                            && this.state.provider == provider
                    });
                    if !still_current {
                        return false;
                    }
                    let status = this.state.api_key_status.clone().unwrap_or_default();
                    let saved = this.state.api_key_configured
                        && this.state.provider == provider
                        && (!was_configured || status.starts_with("Saved"));
                    if saved {
                        ONBOARDING_UI.with(|u| {
                            let mut ui = u.borrow_mut();
                            ui.saving_key = false;
                        });
                        this.state.set_focused_input(None);
                        go_to_step(STEP_PERMISSIONS, this, cx);
                        return false;
                    }
                    if status.starts_with("Failed") || status.starts_with("Could not") {
                        if this.state.api_key_input.is_empty() {
                            this.state.api_key_input = key.clone();
                        }
                        ONBOARDING_UI.with(|u| {
                            let mut ui = u.borrow_mut();
                            ui.saving_key = false;
                            ui.key_error = Some(status.clone());
                            ui.key_save_generation = ui.key_save_generation.wrapping_add(1);
                        });
                        cx.notify();
                        return false;
                    }
                    true
                })
                .unwrap_or(false);
            if !keep_waiting {
                return;
            }
        }
        let _ = this.update(cx, |this, cx| {
            let timed_out = ONBOARDING_UI.with(|u| {
                let mut ui = u.borrow_mut();
                if ui.key_save_generation == generation && ui.saving_key {
                    ui.saving_key = false;
                    ui.key_error =
                        Some("Saving the key to Keychain timed out. Try again.".to_string());
                    ui.key_save_generation = ui.key_save_generation.wrapping_add(1);
                    true
                } else {
                    false
                }
            });
            if timed_out {
                if this.state.api_key_input.is_empty() {
                    this.state.api_key_input = key.clone();
                }
                cx.notify();
            }
        });
    })
    .detach();
}

// ---------------------------------------------------------------------------
// Step 2 — Allow permissions
// ---------------------------------------------------------------------------

fn all_permissions_granted(perms: &PermissionSnapshot) -> bool {
    perms.microphone && perms.accessibility && perms.screen_recording
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PermissionKind {
    Microphone,
    Accessibility,
    ScreenRecording,
}

#[allow(clippy::too_many_arguments)]
fn permission_card(
    icon_kind: Icon,
    title: &str,
    detail: &str,
    granted: bool,
    id: &'static str,
    allow_label: &'static str,
    palette: ScribblePalette,
    actions: &AppActions,
    on_allow: impl Fn(&mut ScribbleApp, &mut Window, &mut Context<ScribbleApp>) + 'static,
) -> Div {
    let tile_tint = if granted {
        palette.vermilion
    } else {
        palette.ink
    };
    let trailing = if granted {
        check_circle(palette, 18.0)
    } else {
        scribble_button(
            SharedString::from(format!("onboarding-allow-{id}")),
            allow_label,
            palette,
            false,
            true,
            false,
            false,
            false,
            actions.click(move |this, window, cx| {
                focus_onboarding(this, window, cx);
                on_allow(this, window, cx);
            }),
        )
    };
    scribble_card(
        palette,
        12.0,
        3.0,
        ScribbleMetrics::LINE,
        12.0,
        &format!("onboarding.perm.{id}"),
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(12.0))
            .w_full()
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .w(px(34.0))
                    .h(px(34.0))
                    .rounded(px(8.0))
                    .bg(palette.paper)
                    .border(px(ScribbleMetrics::HAIRLINE))
                    .border_color(palette.ink)
                    .child(icon(icon_kind, 15.0, tile_tint)),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(13.5))
                            .font_weight(FontWeight::BOLD)
                            .line_height(px(18.0))
                            .text_color(palette.ink)
                            .child(title.to_string()),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .line_height(px(16.0))
                            .text_color(palette.muted_ink)
                            .child(detail.to_string()),
                    ),
            )
            .child(div().flex_shrink_0().child(trailing)),
    )
}

/// Asks macOS for a permission the same way Swift's onboarding does: the system's own prompt
/// when macOS can still show one, otherwise (or when it declines to show one) System Settings.
#[cfg(target_os = "macos")]
fn grant_permission(kind: PermissionKind, this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    match kind {
        PermissionKind::Microphone => {
            match microphone_grant_plan(mac_permissions::microphone_status()) {
                PermissionGrantPlan::AlreadyGranted => {}
                PermissionGrantPlan::RequestSystemPrompt => {
                    mac_permissions::request_microphone_access();
                }
                PermissionGrantPlan::OpenSettings => {
                    this.open_external_url(MACOS_MICROPHONE_SETTINGS_URL.to_string());
                }
            }
        }
        PermissionKind::Accessibility => {
            if !mac_permissions::accessibility_granted() {
                // AXIsProcessTrustedWithOptions(prompt) shows macOS's prompt once; if it does
                // not appear (already answered before), open the Accessibility pane.
                mac_permissions::accessibility_prompt();
                open_settings_if_no_auth_prompt(MACOS_ACCESSIBILITY_SETTINGS_URL, cx);
            }
        }
        PermissionKind::ScreenRecording => {
            if !mac_permissions::screen_recording_granted() {
                let _ = mac_permissions::request_screen_recording();
                open_settings_if_no_auth_prompt(MACOS_SCREEN_RECORDING_SETTINGS_URL, cx);
            }
        }
    }
    this.state.set_focused_input(None);
    // Force the next poll tick (or render) to treat the snapshot as new.
    ONBOARDING_UI.with(|u| {
        u.borrow_mut().last_perms = None;
    });
    start_permission_poll(cx);
    cx.notify();
}

/// Off macOS the settings layer falls back to the app-state permission flags; the Allow buttons
/// flip those flags so the onboarding flow behaves the same on every platform.
#[cfg(not(target_os = "macos"))]
fn grant_permission(kind: PermissionKind, this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    match kind {
        PermissionKind::Microphone => this.state.perm_microphone = true,
        PermissionKind::Accessibility => this.state.perm_accessibility = true,
        PermissionKind::ScreenRecording => this.state.perm_screen_recording = true,
    }
    this.state.set_focused_input(None);
    ONBOARDING_UI.with(|u| {
        u.borrow_mut().last_perms = None;
    });
    start_permission_poll(cx);
    cx.notify();
}

/// Swift's `PermissionQuestion`: watch briefly for macOS's own permission alert
/// (`universalAccessAuthWarn`); only when none appeared do we open System Settings ourselves.
#[cfg(target_os = "macos")]
fn open_settings_if_no_auth_prompt(url: &'static str, cx: &mut Context<ScribbleApp>) {
    cx.spawn(async move |this, cx| {
        cx.background_executor()
            .timer(Duration::from_millis(1400))
            .await;
        if mac_permissions::auth_prompt_visible() {
            return;
        }
        let _ = this.update(cx, |this, cx| {
            let still_on_permissions = ONBOARDING_UI.with(|u| u.borrow().step == STEP_PERMISSIONS);
            if still_on_permissions {
                this.open_external_url(url.to_string());
                cx.notify();
            }
        });
    })
    .detach();
}

fn permissions_primary(this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    // Swift asks the conditional Updates question once while it is still open; otherwise it
    // goes straight to the Voice step.
    let ask = ONBOARDING_UI.with(|u| u.borrow().asks_about_updates());
    go_to_step(next_step(STEP_PERMISSIONS, ask), this, cx);
}

fn permissions_step(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let perms = permission_snapshot(&app.state);
    let all_granted = all_permissions_granted(&perms);
    let scroll_handle = ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.last_perms = Some(perms);
        ui.scroll_handle.clone()
    });
    let mic_label = permission_allow_label(perms.microphone, perms.microphone_denied);

    // The header and cards scroll inside the 500 pt body; the privacy note and footer stay pinned.
    let body = div()
        .id("onboarding-permissions-scroll")
        .flex()
        .flex_col()
        .flex_1()
        .min_h(px(0.0))
        .w_full()
        .overflow_y_scroll()
        .track_scroll(&scroll_handle)
        .child(
            div().pt(px(14.0)).w_full().child(step_header(
                "Allow permissions",
                "Cue runs locally and uses three macOS permissions.",
                CuePose::Confirming,
                "onboarding.permissions",
                palette,
            )),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(10.0))
                .w_full()
                .pt(px(18.0))
                .child(permission_card(
                    Icon::Mic,
                    "Microphone",
                    "Listen for your wake word and voice commands locally",
                    perms.microphone,
                    "microphone",
                    mic_label,
                    palette,
                    actions,
                    |this, _window, cx| {
                        grant_permission(PermissionKind::Microphone, this, cx);
                    },
                ))
                .child(permission_card(
                    Icon::Hand,
                    "Control your Mac",
                    "Lets Cue click and type for you. macOS calls this System & App Protection Override and shows five strong warnings. Every app that needs it gets them.",
                    perms.accessibility,
                    "accessibility",
                    "Allow",
                    palette,
                    actions,
                    |this, _window, cx| {
                        grant_permission(PermissionKind::Accessibility, this, cx);
                    },
                ))
                .child(permission_card(
                    Icon::Screen,
                    "Screen Recording",
                    "View your screen only when a task needs it",
                    perms.screen_recording,
                    "screen-recording",
                    "Allow",
                    palette,
                    actions,
                    |this, _window, cx| {
                        grant_permission(PermissionKind::ScreenRecording, this, cx);
                    },
                )),
        )
        .child(div().min_h(px(8.0)).flex_1());

    let privacy_footer = div()
        .flex()
        .flex_row()
        .flex_shrink_0()
        .items_center()
        .gap(px(6.0))
        .pb(px(12.0))
        .pt(px(8.0))
        .child(icon(Icon::Shield, 12.0, palette.muted_ink))
        .child(
            div()
                .text_size(px(11.0))
                .text_color(palette.muted_ink)
                .child("Privacy Shield masks password managers, keys, and cards before upload."),
        );

    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .w_full()
        .child(body)
        .child(privacy_footer)
        .child(footer_nav(
            palette,
            actions,
            false,
            permissions_primary_title(all_granted),
            all_granted,
            false,
            |this, window, cx| {
                focus_onboarding(this, window, cx);
                permissions_primary(this, cx);
            },
        ))
}

// ---------------------------------------------------------------------------
// Step 3 — Keep Cue up to date (UpdateQuestionView)
// ---------------------------------------------------------------------------

fn updates_primary(this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    let desired = ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.update_question_asked = true;
        ui.updates_preference_on = ui.updates_automatically;
        ui.updates_automatically
    });
    if this.state.update.auto_check_updates != desired {
        this.toggle_auto_check_updates();
    }
    go_to_step(next_step(STEP_UPDATES, false), this, cx);
}

fn updates_step(palette: ScribblePalette, actions: &AppActions) -> Div {
    let (updates_auto, scroll_handle) = ONBOARDING_UI.with(|u| {
        let ui = u.borrow();
        (ui.updates_automatically, ui.scroll_handle.clone())
    });
    let body = div()
        .id("onboarding-updates-scroll")
        .flex()
        .flex_col()
        .flex_1()
        .min_h(px(0.0))
        .w_full()
        .overflow_y_scroll()
        .track_scroll(&scroll_handle)
        .child(
            div()
                .flex()
                .flex_col()
                .items_center()
                .flex_shrink_0()
                .min_h_full()
                .w_full()
                .child(div().flex_1())
                .child(render_cue_mascot_at(CuePose::Resting, palette, 88.0))
                .child(div().pb(px(17.6)))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(4.0))
                        .w_full()
                        .child(div().w_full().flex().justify_center().child(serif_title(
                            "Keep Cue up to date",
                            22.0,
                            palette.ink,
                        )))
                        .child(title_underline(
                            palette,
                            210.0,
                            6.0,
                            "update.title.underline",
                        ))
                        .child(
                            div()
                                .pt(px(10.0))
                                .text_align(TextAlign::Center)
                                .text_size(px(13.5))
                                .line_height(px(18.5))
                                .text_color(palette.muted_ink)
                                .child("Updates are signed and install when you're not using it."),
                        ),
                )
                .child(div().min_h(px(20.0)))
                .child(scribble_card(
                    palette,
                    12.0,
                    3.0,
                    ScribbleMetrics::LINE,
                    12.0,
                    "onboarding.updates.card",
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .gap(px(10.0))
                        .w_full()
                        .child(
                            div()
                                .text_size(px(13.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(palette.ink)
                                .child("Update automatically"),
                        )
                        .child(toggle_box(
                            "update-auto-toggle",
                            updates_auto,
                            palette,
                            actions.click(|this, window, cx| {
                                focus_onboarding(this, window, cx);
                                ONBOARDING_UI.with(|u| {
                                    let mut ui = u.borrow_mut();
                                    ui.updates_automatically = !ui.updates_automatically;
                                });
                                cx.notify();
                            }),
                        )),
                ))
                .child(div().min_h(px(12.0))),
        );
    div()
        .flex()
        .flex_col()
        .items_center()
        .flex_1()
        .min_h(px(0.0))
        .w_full()
        .child(body)
        .child(
            div()
                .flex_shrink_0()
                .w_full()
                .pt(px(8.0))
                .child(scribble_button(
                    "update-continue",
                    "Continue",
                    palette,
                    true,
                    false,
                    false,
                    false,
                    true,
                    actions.click(|this, window, cx| {
                        focus_onboarding(this, window, cx);
                        updates_primary(this, cx);
                    }),
                )),
        )
}

// ---------------------------------------------------------------------------
// Step 4 — Set up your voice
// ---------------------------------------------------------------------------

fn beta_row(
    palette: ScribblePalette,
    title: &str,
    detail: &str,
    toggle_id: &'static str,
    on: bool,
    actions: &AppActions,
    on_toggle: impl Fn(&mut ScribbleApp, &mut Window, &mut Context<ScribbleApp>) + 'static,
) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(10.0))
        .w_full()
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .text_size(px(13.0))
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .child(title.to_string()),
                )
                .child(
                    div()
                        .text_size(px(11.5))
                        .line_height(px(15.5))
                        .text_color(palette.muted_ink)
                        .child(detail.to_string()),
                ),
        )
        .child(toggle_box(toggle_id, on, palette, actions.click(on_toggle)))
}

fn preference_card(palette: ScribblePalette, seed_key: &str, body: Div) -> Div {
    scribble_card(
        palette,
        12.0,
        3.0,
        ScribbleMetrics::LINE,
        11.0,
        seed_key,
        body,
    )
}

fn voice_step(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let (voice_id_beta, download_error, downloading_voice_model, download_percent) = ONBOARDING_UI
        .with(|u| {
            let ui = u.borrow();
            (
                ui.voice_id_beta,
                ui.download_error.clone(),
                ui.downloading_voice_model,
                ui.download_percent,
            )
        });
    let launch_at_login = launch_at_login_enabled();
    // Remember what the switch showed when the Voice step first opened; Finish Setup only
    // registers/unregisters the login item when the user actually changed it.
    ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        if ui.launch_at_login_baseline.is_none() {
            ui.launch_at_login_baseline = Some(launch_at_login);
        }
    });

    // A local voice pack is ready when the whisper.cpp model exists on disk (what the download
    // button fetches) or when the runtime already reports local STT. Only whisper.cpp packs
    // count: Swift's FluidAudio/Parakeet caches are not a backend of this Rust app.
    let default_models_dir = cue_audio::default_models_dir();
    let model_on_disk = default_models_dir
        .as_deref()
        .is_some_and(voice_model_installed_in)
        || state
            .stt_status
            .models_dir
            .as_deref()
            .map(Path::new)
            .is_some_and(voice_model_installed_in);
    let local_stt = state.stt_status.local_available || model_on_disk;

    // 1. Voice pack card
    let pack_trailing = if local_stt {
        check_circle(palette, 18.0)
    } else if downloading_voice_model {
        let label = download_percent
            .map(|pct| format!("{pct}%"))
            .unwrap_or_else(|| "Downloading…".to_string());
        status_badge(label, None, palette.vermilion, palette)
    } else {
        scribble_button(
            "onboarding-download-voice",
            if download_error.is_some() {
                "Retry"
            } else {
                "Download"
            },
            palette,
            false,
            true,
            false,
            false,
            false,
            actions.click(|this, window, cx| {
                focus_onboarding(this, window, cx);
                start_voice_model_download(this, cx);
            }),
        )
    };
    let pack_detail = if local_stt {
        voice_pack_detail(true).to_string()
    } else if downloading_voice_model {
        voice_pack_download_detail(download_percent)
    } else {
        voice_pack_detail(false).to_string()
    };
    let voice_pack_card = scribble_card(
        palette,
        12.0,
        3.0,
        ScribbleMetrics::LINE,
        12.0,
        "onboarding.voice.pack",
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(12.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(13.5))
                            .font_weight(FontWeight::BOLD)
                            .text_color(palette.ink)
                            .child(VOICE_PACK_TITLE),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .line_height(px(15.5))
                            .text_color(palette.muted_ink)
                            .child(pack_detail),
                    ),
            )
            .child(div().flex_shrink_0().child(pack_trailing)),
    );

    // 2. Wake phrase card
    let wake_buttons = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(5.0))
        .children(wake_choices().into_iter().map(|choice| {
            let selected = state.wake_word == choice;
            scribble_button(
                SharedString::from(format!("onboarding-wake-{choice}")),
                choice,
                palette,
                selected,
                true,
                selected,
                false,
                false,
                actions.click(move |this, window, cx| {
                    focus_onboarding(this, window, cx);
                    this.state.wake_word = choice.to_string();
                    this.persist_config();
                    cx.notify();
                }),
            )
        }));
    let wake_card = preference_card(
        palette,
        "onboarding.voice.wake",
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(10.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(13.0))
                            .font_weight(FontWeight::BOLD)
                            .text_color(palette.ink)
                            .child("Wake phrase"),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(palette.muted_ink)
                            .child("\"Hey Cue\" is harder to trigger by accident"),
                    ),
            )
            .child(wake_buttons),
    );

    // 3. Call me card
    let call_me_card = preference_card(
        palette,
        "onboarding.voice.callme",
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(10.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(13.0))
                            .font_weight(FontWeight::BOLD)
                            .text_color(palette.ink)
                            .child("What should I call you?"),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(palette.muted_ink)
                            .child("Your name, \"sir\", \"boss\", or leave it empty"),
                    ),
            )
            .child(text_field(
                "onboarding-call-me",
                TextTarget::OnboardingCallMe,
                "Optional",
                actions,
                palette,
                TextFieldSpec {
                    height: 30.0,
                    px: 10.0,
                    font_size: 12.5,
                    mono: false,
                    width: Some(124.0),
                    radius: 8.0,
                },
            )),
    );

    // 4. Launch at login card (first-run only)
    let launch_card = preference_card(
        palette,
        "onboarding.voice.login",
        beta_row(
            palette,
            "Launch at login",
            "Opens Cue when your Mac starts, so it is always ready.",
            "onboarding-launch-login",
            launch_at_login,
            actions,
            |this, window, cx| {
                focus_onboarding(this, window, cx);
                let next = !launch_at_login_enabled();
                set_launch_at_login(next);
                cx.notify();
            },
        ),
    );

    // 5. Optional (Beta) card
    let optional_card = preference_card(
        palette,
        "onboarding.voice.safety",
        div()
            .flex()
            .flex_col()
            .items_start()
            .gap(px(6.0))
            .w_full()
            .child(
                div()
                    .font_family("Menlo")
                    .font_weight(FontWeight::BOLD)
                    .text_size(px(10.5))
                    .text_color(palette.vermilion)
                    .child("Optional (Beta)"),
            )
            .child(beta_row(
                palette,
                "Voice ID",
                "Only act on your voice (~8 MB). Record three short phrases in Settings to finish.",
                "onboarding-voice-id",
                voice_id_beta,
                actions,
                |this, window, cx| {
                    focus_onboarding(this, window, cx);
                    ONBOARDING_UI.with(|u| {
                        let mut ui = u.borrow_mut();
                        ui.voice_id_beta = !ui.voice_id_beta;
                    });
                    cx.notify();
                },
            )),
    );

    let voice_scroll = ONBOARDING_UI.with(|u| u.borrow().scroll_handle.clone());
    let mut column = div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h(px(0.0))
        .w_full()
        .child(
            div().w_full().pt(px(12.0)).child(step_header(
                "Set up your voice",
                "Cue uses a one-time offline voice pack (Whisper base.en, $0) for fast, accurate speech.",
                CuePose::Thinking,
                "onboarding.voice",
                palette,
            )),
        )
        .child(
            div()
                .id("onboarding-voice-scroll")
                .flex()
                .flex_col()
                .flex_1()
                .min_h(px(0.0))
                .overflow_y_scroll()
                .track_scroll(&voice_scroll)
                .gap(px(10.0))
                .w_full()
                .pt(px(12.0))
                .pb(px(8.0))
                .child(div().w_full().child(voice_pack_card))
                .child(div().w_full().child(wake_card))
                .child(div().w_full().child(call_me_card))
                .child(div().w_full().child(launch_card))
                .child(div().w_full().child(optional_card)),
        );
    if let Some(error) = download_error.as_deref() {
        column = column.child(
            div()
                .flex_shrink_0()
                .pb(px(6.0))
                .text_size(px(11.5))
                .line_height(px(16.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette.amber)
                .child(error.to_string()),
        );
    }
    column.child(footer_nav(
        palette,
        actions,
        false,
        "Finish Setup",
        true,
        false,
        |this, window, cx| {
            focus_onboarding(this, window, cx);
            voice_finish(this, cx);
        },
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoiceDownloadPoll {
    Pending,
    Finished,
}

fn voice_model_part_path(dir: &Path) -> PathBuf {
    dir.join(format!("{VOICE_MODEL_FILENAME}.download"))
}

/// Blocking download of the Whisper GGML model into `dir`, run on a dedicated thread.
/// Uses `curl` (present on macOS, Windows 10+ and most Linux systems), writes to a `.download`
/// temp file, validates the size, then renames it into place atomically.
fn download_voice_model_blocking(dir: &Path, url: &str, filename: &str) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir)
        .map_err(|err| format!("Could not create the voice models folder: {err}"))?;
    let final_path = dir.join(filename);
    if std::fs::metadata(&final_path)
        .map(|meta| meta.len() >= VOICE_MODEL_MIN_BYTES)
        .unwrap_or(false)
    {
        return Ok(final_path);
    }
    let part_path = dir.join(format!("{filename}.download"));
    let _ = std::fs::remove_file(&part_path);
    let output = Command::new("curl")
        .arg("-fL")
        .arg("--retry")
        .arg("2")
        .arg("--connect-timeout")
        .arg("15")
        .arg("-o")
        .arg(&part_path)
        .arg(url)
        .stdin(Stdio::null())
        .output()
        .map_err(|err| format!("Could not start curl to download the voice model: {err}"))?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&part_path);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .map(|line| line.trim().to_string())
            .unwrap_or_else(|| format!("curl exited with {}", output.status));
        return Err(format!("Voice model download failed: {detail}"));
    }
    let size = std::fs::metadata(&part_path)
        .map(|meta| meta.len())
        .unwrap_or(0);
    if size < VOICE_MODEL_MIN_BYTES {
        let _ = std::fs::remove_file(&part_path);
        return Err("Voice model download was incomplete. Try again.".to_string());
    }
    std::fs::rename(&part_path, &final_path)
        .map_err(|err| format!("Could not finish saving the voice model: {err}"))?;
    Ok(final_path)
}

fn start_voice_model_download(this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    let already = ONBOARDING_UI.with(|u| {
        let ui = u.borrow();
        ui.downloading_voice_model || ui.download_rx.is_some()
    });
    if already {
        return;
    }
    let Some(dir) = cue_audio::default_models_dir() else {
        ONBOARDING_UI.with(|u| {
            u.borrow_mut().download_error =
                Some("Could not find a voice models folder for this account.".to_string());
        });
        cx.notify();
        return;
    };
    if voice_model_installed_in(&dir) {
        this.refresh_stt_status();
        cx.notify();
        return;
    }
    let (tx, rx) = mpsc::channel();
    ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.downloading_voice_model = true;
        ui.download_percent = Some(0);
        ui.download_error = None;
        ui.download_rx = Some(rx);
    });
    std::thread::spawn(move || {
        let result = download_voice_model_blocking(&dir, VOICE_MODEL_URL, VOICE_MODEL_FILENAME);
        let _ = tx.send(result);
    });
    cx.notify();
    spawn_voice_download_monitor(cx);
}

fn spawn_voice_download_monitor(cx: &mut Context<ScribbleApp>) {
    cx.spawn(async move |this, cx| {
        loop {
            cx.background_executor()
                .timer(Duration::from_millis(200))
                .await;
            let keep_going = this
                .update(cx, |this, cx| {
                    let poll = ONBOARDING_UI.with(|u| {
                        let mut ui = u.borrow_mut();
                        if !ui.downloading_voice_model {
                            return VoiceDownloadPoll::Finished;
                        }
                        let Some(rx) = ui.download_rx.as_ref() else {
                            ui.downloading_voice_model = false;
                            ui.download_percent = None;
                            let err = "The voice model download stopped unexpectedly.".to_string();
                            ui.download_error = Some(err);
                            return VoiceDownloadPoll::Finished;
                        };
                        match rx.try_recv() {
                            Ok(Ok(_path)) => {
                                ui.download_rx = None;
                                ui.downloading_voice_model = false;
                                ui.download_percent = None;
                                ui.download_error = None;
                                VoiceDownloadPoll::Finished
                            }
                            Ok(Err(err)) => {
                                ui.download_rx = None;
                                ui.downloading_voice_model = false;
                                ui.download_percent = None;
                                ui.download_error = Some(err);
                                VoiceDownloadPoll::Finished
                            }
                            Err(TryRecvError::Empty) => {
                                if let Some(dir) = cue_audio::default_models_dir()
                                    && let Ok(meta) = std::fs::metadata(voice_model_part_path(&dir))
                                {
                                    ui.download_percent = Some(download_percent_from_bytes(
                                        meta.len(),
                                        VOICE_MODEL_EXPECTED_BYTES,
                                    ));
                                }
                                VoiceDownloadPoll::Pending
                            }
                            Err(TryRecvError::Disconnected) => {
                                ui.download_rx = None;
                                ui.downloading_voice_model = false;
                                ui.download_percent = None;
                                ui.download_error = Some(
                                    "The voice model download stopped unexpectedly.".to_string(),
                                );
                                VoiceDownloadPoll::Finished
                            }
                        }
                    });
                    match poll {
                        VoiceDownloadPoll::Pending => {
                            cx.notify();
                            true
                        }
                        VoiceDownloadPoll::Finished => {
                            // Re-detect local STT so the card flips to Installed and the voice
                            // worker rebuilds with the newly downloaded model.
                            this.refresh_stt_status();
                            cx.notify();
                            false
                        }
                    }
                })
                .unwrap_or(false);
            if !keep_going {
                break;
            }
        }
    })
    .detach();
}

#[cfg(target_os = "macos")]
fn apply_launch_at_login(enabled: bool) -> Result<(), String> {
    mac_permissions::set_launch_at_login(enabled)
}

#[cfg(not(target_os = "macos"))]
fn apply_launch_at_login(enabled: bool) -> Result<(), String> {
    let _ = enabled;
    Ok(())
}

/// Finish Setup: apply a changed Launch at login switch, write the `onboarding_completed`
/// marker, mark the app state complete, arm wake-word monitoring when it is enabled, and move
/// to the Done screen. The window stays open until "Start Using Cue" closes it cleanly.
fn voice_finish(this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    let current = launch_at_login_enabled();
    let baseline = ONBOARDING_UI.with(|u| u.borrow().launch_at_login_baseline);
    if let Some(base) = baseline
        && base != current
    {
        match apply_launch_at_login(current) {
            Ok(()) => {
                ONBOARDING_UI.with(|u| {
                    u.borrow_mut().launch_at_login_baseline = Some(current);
                });
            }
            Err(err) => {
                this.state
                    .push_log(format!("Launch at login could not be changed: {err}"));
            }
        }
    }
    ONBOARDING_UI.with(|u| {
        u.borrow_mut().download_error = None;
    });
    let written = persist_completion_marker();
    if !written {
        this.state
            .push_log("Could not write the onboarding_completed marker.");
    }
    this.state.onboarding_completed = true;
    // Finishing setup switches Cue on, like Swift arming the wake phrase at the end. Only arm
    // the worker when a speech engine can actually start (whisper.cpp model + binary, or an
    // OpenAI key for cloud STT); otherwise the idle HUD would immediately show "Voice
    // unavailable". The wake preference stays enabled so it arms as soon as a backend exists.
    if this.state.wake_word_enabled {
        if wake_engine_ready(this) {
            let _ = this.voice_tx.send(crate::VoiceCmd::SetWakeEnabled(true));
        } else {
            this.state.push_log(
                "Wake word armed once a speech engine is available (download the voice pack or add an OpenAI key).",
            );
        }
    }
    this.state.set_focused_input(None);
    blur_text_targets();
    go_to_step(STEP_DONE, this, cx);
}

/// Whether the voice worker can start a wake-word monitor right now: a local whisper.cpp
/// setup (binary + model, as reported by `LocalSttStatus`) or the OpenAI key cloud STT uses.
fn wake_engine_ready(this: &ScribbleApp) -> bool {
    this.state.stt_status.local_available || crate::resolve_cloud_stt_key().is_some()
}

/// Primary action used by both the footer/primary buttons and the Return key.
fn trigger_primary(this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    let step = ONBOARDING_UI.with(|u| u.borrow().step);
    match step {
        STEP_WELCOME => go_to_step(STEP_CONNECT, this, cx),
        STEP_CONNECT => connect_primary(this, cx),
        STEP_PERMISSIONS => permissions_primary(this, cx),
        STEP_UPDATES => updates_primary(this, cx),
        STEP_VOICE => voice_finish(this, cx),
        _ => done_start(this, cx),
    }
}

/// Root keyboard handler for the onboarding screen (bound to the dedicated onboarding focus
/// handle). Handles API key typing / paste / backspace / Enter / Escape directly so it does not
/// depend on which focus handle the auxiliary window used, then falls back to Enter = primary
/// button when no text field is active.
fn onboarding_key_down(
    this: &mut ScribbleApp,
    event: &KeyDownEvent,
    _window: &mut Window,
    cx: &mut Context<ScribbleApp>,
) {
    if onboarding_text_field_active() {
        return;
    }
    let key = event.keystroke.key.as_str();
    let platform_mod = event.keystroke.modifiers.platform || event.keystroke.modifiers.control;

    if this.state.focused_input == Some(InputField::SettingsApiKey) {
        let saving = ONBOARDING_UI.with(|u| u.borrow().saving_key);
        reset_caret_blink();
        match key {
            "escape" => {
                this.state.set_focused_input(None);
                ONBOARDING_UI.with(|u| u.borrow_mut().api_key_cursor.selection_anchor = None);
                clear_key_error();
                cx.notify();
                cx.stop_propagation();
                return;
            }
            "enter" => {
                connect_primary(this, cx);
                cx.stop_propagation();
                return;
            }
            _ => {}
        }
        if saving {
            cx.stop_propagation();
            return;
        }
        let clipboard = if platform_mod && key.eq_ignore_ascii_case("v") {
            cx.read_from_clipboard().and_then(|item| item.text())
        } else {
            None
        };
        let mut cursor = ONBOARDING_UI.with(|u| u.borrow().api_key_cursor);
        let (handled, text_changed, copy_out) = apply_text_key_event(
            &mut this.state.api_key_input,
            &mut cursor,
            event,
            clipboard.as_deref(),
            true,
            API_KEY_MAX_CHARS,
        );
        ONBOARDING_UI.with(|u| u.borrow_mut().api_key_cursor = cursor);
        if let Some(copied) = copy_out {
            cx.write_to_clipboard(ClipboardItem::new_string(copied));
        }
        if text_changed {
            clear_key_error();
        }
        if handled {
            cx.notify();
        }
        cx.stop_propagation();
        return;
    }

    // No text input owns the keyboard: Escape is inert on onboarding, Return activates the
    // primary button of the current step (Get Started, Continue, Finish Setup, Start Using Cue).
    if key == "escape" {
        cx.stop_propagation();
        return;
    }
    if key == "enter" && !platform_mod && !event.keystroke.modifiers.alt {
        trigger_primary(this, cx);
        cx.stop_propagation();
    }
}

// ---------------------------------------------------------------------------
// Step 5 — You're all set
// ---------------------------------------------------------------------------

fn tip_row(tip: &TipRow, palette: ScribblePalette) -> Div {
    scribble_card(
        palette,
        ScribbleMetrics::COMPACT_CORNER_RADIUS,
        ScribbleMetrics::TOGGLE_SHADOW_OFFSET,
        ScribbleMetrics::HAIRLINE,
        9.0,
        "onboarding.tip",
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(10.0))
            .w_full()
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .w(px(28.0))
                    .h(px(28.0))
                    .rounded(px(7.0))
                    .bg(palette.paper)
                    .border(px(1.0))
                    .border_color(palette.ink)
                    .child(icon(tip.icon, 14.0, palette.vermilion)),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(1.0))
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(12.5))
                            .font_weight(FontWeight::BOLD)
                            .text_color(palette.ink)
                            .child(tip.headline.clone()),
                    )
                    .child(
                        div()
                            .text_size(px(11.0))
                            .line_height(px(15.0))
                            .text_color(palette.muted_ink)
                            .child(tip.detail),
                    ),
            ),
    )
}

fn done_step(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let tips = done_tips(&state.wake_word, &state.push_to_talk_shortcut);
    // Header stays fixed; the tip list scrolls in the remaining body height; the primary
    // "Start Using Cue" button is pinned at the bottom and can never be clipped.
    let header = div()
        .flex()
        .flex_col()
        .items_center()
        .flex_shrink_0()
        .w_full()
        .child(div().pt(px(4.0)))
        .child(render_cue_mascot_at(CuePose::Done, palette, 82.0))
        .child(div().pb(px(6.0)))
        .child(
            div()
                .flex()
                .flex_col()
                .items_center()
                .gap(px(3.0))
                .child(serif_title("You're all set", 26.0, palette.ink))
                .child(title_underline(
                    palette,
                    150.0,
                    6.0,
                    "onboarding.done.underline",
                )),
        )
        .child(
            div()
                .pt(px(6.0))
                .text_align(TextAlign::Center)
                .text_size(px(13.0))
                .line_height(px(18.0))
                .text_color(palette.muted_ink)
                .child("Cue lives in your menu bar. Things to try:"),
        );
    let done_scroll = ONBOARDING_UI.with(|u| u.borrow().scroll_handle.clone());
    let tips_scroll = div()
        .id("onboarding-done-scroll")
        .flex()
        .flex_col()
        .flex_1()
        .min_h(px(0.0))
        .w_full()
        .overflow_y_scroll()
        .track_scroll(&done_scroll)
        .gap(px(7.0))
        .pt(px(10.0))
        .children(tips.iter().map(|tip| tip_row(tip, palette)))
        .child(div().min_h(px(8.0)));
    let start_button = div()
        .flex_shrink_0()
        .w_full()
        .pt(px(8.0))
        .child(scribble_button(
            "onboarding-done-start",
            "Start Using Cue",
            palette,
            true,
            false,
            false,
            false,
            true,
            actions.click(|this, window, cx| {
                focus_onboarding(this, window, cx);
                done_start(this, cx);
            }),
        ));
    div()
        .flex()
        .flex_col()
        .items_center()
        .flex_1()
        .min_h_0()
        .w_full()
        .child(header)
        .child(tips_scroll)
        .child(start_button)
}

/// Start Using Cue: complete onboarding in state (writes the marker, plays the done cue and
/// arms the wake word if enabled), defer closing the Onboarding window to the poll loop, and
/// bring the ambient HUD to the front so setup lands on the live pill.
fn done_start(this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.step = STEP_DONE;
        ui.last_observed_state_step = Some(OnboardingStep::Ready);
        ui.explicit_step = false;
        ui.preview = PreviewStage::Idle;
        ui.saving_key = false;
        ui.key_save_generation = ui.key_save_generation.wrapping_add(1);
    });
    this.state.onboarding_step = OnboardingStep::Ready;
    // Same completion effects as `ScribbleApp::complete_onboarding` (marker, done cue, deferred
    // window close, wake arming when a speech engine is ready) plus HUD promotion so setup
    // lands on the live ambient pill.
    this.state.skip_onboarding();
    let written = persist_completion_marker();
    if !written {
        this.state
            .push_log("Could not write the onboarding_completed marker.");
    }
    this.pending_close_onboarding = true;
    this.runtime.send(crate::runtime::RuntimeCommand::PlayCue(
        cue_audio::cues::TactileCue::Done,
    ));
    if this.state.wake_word_enabled && wake_engine_ready(this) {
        let _ = this.voice_tx.send(crate::VoiceCmd::SetWakeEnabled(true));
    }
    this.sync_system_tray();
    if !this.state.hud_visible {
        this.set_hud_visible(true, cx);
    }
    // sync_ambient_window_geometry re-promotes the HUD once the onboarding window is gone.
    this.pending_hud_placement = true;
    cx.notify();
}

// ---------------------------------------------------------------------------
// Native macOS permission prompts + launch-at-login registration
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod mac_permissions {
    use std::ffi::{CStr, c_char, c_void};

    type Id = *mut c_void;

    #[link(name = "objc", kind = "dylib")]
    unsafe extern "C" {
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
        fn objc_getClass(name: *const c_char) -> Id;
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn AXIsProcessTrusted() -> bool;
        fn AXIsProcessTrustedWithOptions(options: *const c_void) -> bool;
        static kAXTrustedCheckOptionPrompt: *const c_void;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGPreflightScreenCaptureAccess() -> bool;
        fn CGRequestScreenCaptureAccess() -> bool;
        fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> *const c_void;
        static kCGWindowOwnerName: *const c_void;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFArrayGetCount(array: *const c_void) -> isize;
        fn CFArrayGetValueAtIndex(array: *const c_void, idx: isize) -> *const c_void;
        fn CFDictionaryGetValue(dict: *const c_void, key: *const c_void) -> *const c_void;
        fn CFDictionaryCreate(
            allocator: *const c_void,
            keys: *const *const c_void,
            values: *const *const c_void,
            num_values: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> *const c_void;
        fn CFStringGetCString(
            string: *const c_void,
            buffer: *mut c_char,
            buffer_size: isize,
            encoding: u32,
        ) -> bool;
        fn CFRelease(cf: *const c_void);
        static kCFBooleanTrue: *const c_void;
        static kCFTypeDictionaryKeyCallBacks: u8;
        static kCFTypeDictionaryValueCallBacks: u8;
    }

    #[link(name = "AVFoundation", kind = "framework")]
    unsafe extern "C" {
        static AVMediaTypeAudio: Id;
    }

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
        static _NSConcreteGlobalBlock: BlockClass;
    }

    /// Opaque storage matching the size/alignment of an Objective-C block class object.
    #[repr(C)]
    struct BlockClass {
        _private: [usize; 8],
    }

    /// `struct Block_descriptor_3` as emitted by clang for a block taking `BOOL` and returning
    /// `void` (signature `v12@?0B8`).
    #[repr(C)]
    struct BlockDescriptor {
        reserved: usize,
        size: usize,
        signature: *const c_char,
        _pad: usize,
    }

    /// `struct Block_layout` for a global block (same layout clang emits for `^{ ... }`).
    #[repr(C)]
    struct BlockLiteral {
        isa: *const c_void,
        flags: i32,
        reserved: i32,
        invoke: unsafe extern "C" fn(*mut c_void, bool),
        descriptor: *const BlockDescriptor,
    }

    // The block is immutable global data; sharing it across threads is what `_NSConcreteGlobalBlock`
    // already guarantees.
    unsafe impl Sync for BlockDescriptor {}
    unsafe impl Sync for BlockLiteral {}

    static MIC_BLOCK_DESCRIPTOR: BlockDescriptor = BlockDescriptor {
        reserved: 0,
        size: 32,
        signature: c"v12@?0B8".as_ptr(),
        _pad: 0,
    };

    static MIC_REQUEST_BLOCK: BlockLiteral = BlockLiteral {
        isa: std::ptr::addr_of!(_NSConcreteGlobalBlock) as *const c_void,
        // BLOCK_IS_GLOBAL | BLOCK_HAS_SIGNATURE, matching clang's 0x50000000 for global blocks.
        flags: 0x5000_0000,
        reserved: 0,
        invoke: mic_request_complete,
        descriptor: &MIC_BLOCK_DESCRIPTOR,
    };

    unsafe extern "C" fn mic_request_complete(_block: *mut c_void, _granted: bool) {}

    /// `AVAuthorizationStatus`: 0 not determined, 1 restricted, 2 denied, 3 authorized.
    pub fn microphone_status() -> i64 {
        unsafe {
            let cls = objc_getClass(c"AVCaptureDevice".as_ptr());
            if cls.is_null() {
                return 0;
            }
            let sel = sel_registerName(c"authorizationStatusForMediaType:".as_ptr());
            let send: unsafe extern "C" fn(Id, *mut c_void, Id) -> i64 =
                std::mem::transmute(objc_msgSend as *const ());
            send(cls, sel, AVMediaTypeAudio)
        }
    }

    /// Shows macOS's own microphone permission question (`requestAccessForMediaType:`).
    pub fn request_microphone_access() {
        unsafe {
            let cls = objc_getClass(c"AVCaptureDevice".as_ptr());
            if cls.is_null() {
                return;
            }
            let sel = sel_registerName(c"requestAccessForMediaType:completionHandler:".as_ptr());
            let send: unsafe extern "C" fn(Id, *mut c_void, Id, *const c_void) =
                std::mem::transmute(objc_msgSend as *const ());
            send(
                cls,
                sel,
                AVMediaTypeAudio,
                std::ptr::addr_of!(MIC_REQUEST_BLOCK).cast::<c_void>(),
            );
        }
    }

    pub fn accessibility_granted() -> bool {
        unsafe { AXIsProcessTrusted() }
    }

    /// `AXIsProcessTrustedWithOptions` with the prompt option set, matching Swift's
    /// `AccessibilityEngine.isTrusted(prompt: true)`.
    pub fn accessibility_prompt() -> bool {
        unsafe {
            let keys = [kAXTrustedCheckOptionPrompt];
            let values = [kCFBooleanTrue];
            let dict = CFDictionaryCreate(
                std::ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                1,
                (&raw const kCFTypeDictionaryKeyCallBacks).cast::<c_void>(),
                (&raw const kCFTypeDictionaryValueCallBacks).cast::<c_void>(),
            );
            if dict.is_null() {
                return AXIsProcessTrusted();
            }
            let trusted = AXIsProcessTrustedWithOptions(dict);
            CFRelease(dict);
            trusted
        }
    }

    pub fn screen_recording_granted() -> bool {
        unsafe { CGPreflightScreenCaptureAccess() }
    }

    pub fn request_screen_recording() -> bool {
        unsafe { CGRequestScreenCaptureAccess() }
    }

    /// True when macOS's `universalAccessAuthWarn` permission alert is on screen (the window
    /// Swift's `PermissionQuestion` watches for).
    pub fn auth_prompt_visible() -> bool {
        unsafe {
            // kCGWindowListOptionOnScreenOnly = 1, kCGNullWindowID = 0.
            let list = CGWindowListCopyWindowInfo(1, 0);
            if list.is_null() {
                return false;
            }
            let count = CFArrayGetCount(list);
            let mut found = false;
            for index in 0..count {
                let dict = CFArrayGetValueAtIndex(list, index);
                if dict.is_null() {
                    continue;
                }
                let owner = CFDictionaryGetValue(dict, kCGWindowOwnerName);
                if owner.is_null() {
                    continue;
                }
                let mut buffer = [0 as c_char; 128];
                if CFStringGetCString(
                    owner,
                    buffer.as_mut_ptr(),
                    buffer.len() as isize,
                    0x0800_0100,
                ) {
                    let name = CStr::from_ptr(buffer.as_ptr()).to_string_lossy();
                    if name == "universalAccessAuthWarn" {
                        found = true;
                        break;
                    }
                }
            }
            CFRelease(list);
            found
        }
    }

    unsafe fn describe_ns_error(error: Id) -> String {
        if error.is_null() {
            return "Unknown error.".to_string();
        }
        unsafe {
            let sel_desc = sel_registerName(c"localizedDescription".as_ptr());
            let send_desc: unsafe extern "C" fn(Id, *mut c_void) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let description = send_desc(error, sel_desc);
            if description.is_null() {
                return "Unknown error.".to_string();
            }
            let sel_utf8 = sel_registerName(c"UTF8String".as_ptr());
            let send_utf8: unsafe extern "C" fn(Id, *mut c_void) -> *const c_char =
                std::mem::transmute(objc_msgSend as *const ());
            let ptr = send_utf8(description, sel_utf8);
            if ptr.is_null() {
                "Unknown error.".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        }
    }

    /// Registers or unregisters the main app with `SMAppService.mainApp` (macOS 13+), the modern
    /// equivalent of Swift's `SMAppService.mainApp.register()/unregister()`.
    pub fn set_launch_at_login(enabled: bool) -> Result<(), String> {
        unsafe {
            // Ensure the ServiceManagement framework is loaded before looking up its class.
            let _ = dlopen(
                c"/System/Library/Frameworks/ServiceManagement.framework/ServiceManagement"
                    .as_ptr(),
                2,
            );
            let cls = objc_getClass(c"SMAppService".as_ptr());
            if cls.is_null() {
                return Err("Launch at login needs macOS 13 or later.".to_string());
            }
            let sel_main = sel_registerName(c"mainApp".as_ptr());
            let send_main: unsafe extern "C" fn(Id, *mut c_void) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let service = send_main(cls, sel_main);
            if service.is_null() {
                return Err("Launch at login is unavailable.".to_string());
            }
            let mut error: Id = std::ptr::null_mut();
            let selector = if enabled {
                c"registerAndReturnError:".as_ptr()
            } else {
                c"unregisterAndReturnError:".as_ptr()
            };
            let sel = sel_registerName(selector);
            // BOOL is one byte on every macOS ABI; read it as i8.
            let send: unsafe extern "C" fn(Id, *mut c_void, *mut Id) -> i8 =
                std::mem::transmute(objc_msgSend as *const ());
            let ok = send(service, sel, &mut error);
            if ok != 0 {
                Ok(())
            } else {
                Err(describe_ns_error(error))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_pills_cover_the_three_unconditional_steps() {
        // With the conditional Updates question already answered (or updates on), Swift shows
        // three progress pills: Connect → Permissions → Voice. While the question is still
        // open it shows four: Connect → Permissions → Updates → Voice.
        assert_eq!(
            dotted_steps(false),
            &[STEP_CONNECT, STEP_PERMISSIONS, STEP_VOICE]
        );
        assert!(!dotted_steps(false).contains(&STEP_WELCOME));
        assert!(!dotted_steps(false).contains(&STEP_UPDATES));
        assert!(!dotted_steps(false).contains(&STEP_DONE));
        assert_eq!(
            dotted_steps(true),
            &[STEP_CONNECT, STEP_PERMISSIONS, STEP_UPDATES, STEP_VOICE]
        );
    }

    #[test]
    fn full_setup_flow_routes_through_every_screen_in_order() {
        let asks = asks_about_updates_question(false, false);
        assert!(asks, "a first run with updates off still asks once");
        let mut step = STEP_WELCOME;
        let mut visited = vec![step];
        while step != STEP_DONE {
            step = next_step(step, asks);
            visited.push(step);
        }
        assert_eq!(
            visited,
            vec![
                STEP_WELCOME,
                STEP_CONNECT,
                STEP_PERMISSIONS,
                STEP_UPDATES,
                STEP_VOICE,
                STEP_DONE
            ]
        );

        // Once the update question is answered or updates are already on, Permissions goes
        // straight to Voice like Swift's dottedSteps.
        assert_eq!(next_step(STEP_PERMISSIONS, false), STEP_VOICE);
        assert!(!asks_about_updates_question(true, false));
        assert!(!asks_about_updates_question(false, true));
    }

    #[test]
    fn step_index_setter_addresses_every_screen() {
        for step in [
            STEP_WELCOME,
            STEP_CONNECT,
            STEP_PERMISSIONS,
            STEP_UPDATES,
            STEP_VOICE,
            STEP_DONE,
        ] {
            set_onboarding_step_index(step);
            assert_eq!(onboarding_step_index(), step);
            ONBOARDING_UI.with(|u| {
                let mut ui = u.borrow_mut();
                // A render-time sync with the collapsed app state must keep the addressed screen.
                sync_step_from_state(&mut ui, OnboardingStep::Welcome);
                assert_eq!(ui.step, step);
            });
        }
        set_onboarding_step_index(STEP_WELCOME);
        set_onboarding_step_index(99);
        assert_eq!(onboarding_step_index(), STEP_DONE);
        set_onboarding_step_index(STEP_WELCOME);
    }

    #[test]
    fn step_structure_has_six_screens() {
        assert_eq!(STEP_WELCOME, 0);
        assert_eq!(STEP_CONNECT, 1);
        assert_eq!(STEP_PERMISSIONS, 2);
        assert_eq!(STEP_UPDATES, 3);
        assert_eq!(STEP_VOICE, 4);
        assert_eq!(STEP_DONE, 5);
    }

    #[test]
    fn local_and_app_state_steps_stay_in_sync() {
        for step in [
            STEP_WELCOME,
            STEP_CONNECT,
            STEP_PERMISSIONS,
            STEP_UPDATES,
            STEP_VOICE,
            STEP_DONE,
        ] {
            let state_step = state_step_for(step);
            assert_eq!(
                state_step,
                match step {
                    0 | 1 => OnboardingStep::Welcome,
                    2..=4 => OnboardingStep::PermissionsAndApi,
                    _ => OnboardingStep::Ready,
                }
            );
        }
        assert_eq!(local_step_for(OnboardingStep::Welcome), STEP_WELCOME);
        assert_eq!(
            local_step_for(OnboardingStep::PermissionsAndApi),
            STEP_PERMISSIONS
        );
        assert_eq!(local_step_for(OnboardingStep::Ready), STEP_DONE);
    }

    #[test]
    fn connect_footer_titles_match_swift_logic() {
        assert_eq!(connect_primary_title(false, false), "Skip for now");
        assert_eq!(connect_primary_title(true, false), "Continue");
        assert_eq!(connect_primary_title(true, true), "Continue anyway");
        assert_eq!(connect_primary_title(false, true), "Continue anyway");
    }

    #[test]
    fn permissions_footer_title_depends_on_all_granted() {
        let none = PermissionSnapshot::default();
        assert!(!all_permissions_granted(&none));
        assert_eq!(permissions_primary_title(false), "Continue anyway");

        let all = PermissionSnapshot {
            accessibility: true,
            screen_recording: true,
            microphone: true,
            microphone_denied: false,
            input_monitoring: true,
        };
        assert!(all_permissions_granted(&all));
        assert_eq!(permissions_primary_title(true), "Continue");
    }

    #[test]
    fn cloud_key_details_match_provider_copy() {
        let (placeholder, hint) = cloud_key_details(ModelProvider::Anthropic, "claude-sonnet-4-5");
        assert_eq!(placeholder, "sk-ant-api03-...");
        assert_eq!(hint, "Cue is tuned for Claude Haiku 5.5.");

        let (placeholder, hint) = cloud_key_details(ModelProvider::OpenAi, "gpt-4.1");
        assert_eq!(placeholder, "sk-proj-...");
        assert!(hint.contains("Uses gpt-4.1."));
        assert!(hint.contains("Cue is tuned best for Claude Haiku 5.5."));

        let (placeholder, hint) = cloud_key_details(ModelProvider::Google, "gemini-2.5-pro");
        assert_eq!(placeholder, "AIza...");
        assert!(hint.contains("Gemini"));
        for provider in ModelProvider::ALL {
            let (placeholder, hint) = cloud_key_details(provider, "model");
            assert!(!placeholder.is_empty());
            assert!(!hint.is_empty());
        }
    }

    #[test]
    fn local_model_note_mentions_gemini_coordinates() {
        assert!(local_model_note(true).contains("0-1000 click coordinates"));
        assert!(local_model_note(false).contains("Ollama, LM Studio and MLX need no key"));
        assert!(looks_like_gemini(
            "https://generativelanguage.googleapis.com/v1",
            ""
        ));
        assert!(looks_like_gemini(
            "http://localhost:11434/v1",
            "gemini-2.5-flash"
        ));
        assert!(!looks_like_gemini(
            "http://localhost:11434/v1",
            "qwen2.5-vl:7b"
        ));
    }

    #[test]
    fn voice_pack_detail_and_optional_beta_copy() {
        assert_eq!(
            voice_pack_detail(true),
            "Installed. Runs on this Mac ($0, offline)."
        );
        assert!(voice_pack_detail(false).contains("148 MB, $0"));
        assert!(voice_pack_detail(false).contains("offline"));
        assert!(!voice_pack_detail(false).contains("You can finish setup now"));
        let downloading = voice_pack_download_detail(Some(42));
        assert!(downloading.contains("42%"));
        assert!(downloading.contains("You can finish setup now"));
        assert!(voice_pack_download_detail(None).contains("Downloading Whisper base.en"));
        assert_eq!(wake_choices(), ["Cue", "Hey Cue"]);
    }

    #[test]
    fn wake_display_capitalizes_and_normalizes() {
        assert_eq!(wake_display("cue"), "Cue");
        assert_eq!(wake_display("hey cue"), "Hey Cue");
        assert_eq!(wake_display("Cue"), "Cue");
        assert_eq!(wake_display("  "), "Cue");
        assert_eq!(wake_display("claude"), "Claude");
    }

    #[test]
    fn done_tips_match_swift_copy() {
        let tips = done_tips("Cue", "⌥ Space");
        assert_eq!(tips.len(), 5);
        assert_eq!(tips[0].headline, "\"Cue, open YouTube\"");
        assert_eq!(tips[0].detail, "Say it once, then keep talking naturally");
        assert_eq!(tips[1].headline, "\"What is this?\"");
        assert_eq!(tips[1].detail, "Explains what is under your cursor");
        assert_eq!(tips[2].headline, "\"Save that as a skill\"");
        assert_eq!(
            tips[2].detail,
            "After a task, so you can run it again by name"
        );
        assert_eq!(tips[3].headline, "⌥ Space");
        assert_eq!(
            tips[3].detail,
            "Press to talk without its name, twice to type"
        );
        assert_eq!(tips[4].headline, "To stop Cue");
        assert_eq!(
            tips[4].detail,
            "Press Esc twice, say \"stop\", or click the square on the pill"
        );

        let no_shortcut = done_tips("hey cue", "");
        assert_eq!(no_shortcut[0].headline, "\"Hey Cue, open YouTube\"");
        assert_eq!(no_shortcut[3].headline, "Type to Cue from its menu");
        assert_eq!(no_shortcut[3].detail, "When you would rather not talk");
        for tip in &tips {
            assert!(!tip.headline.is_empty());
            assert!(!tip.detail.is_empty());
        }
    }

    #[test]
    fn sync_step_from_state_maps_three_step_enum_into_wizard() {
        let mut ui = OnboardingUi::default();
        sync_step_from_state(&mut ui, OnboardingStep::Welcome);
        assert_eq!(ui.step, STEP_WELCOME);
        sync_step_from_state(&mut ui, OnboardingStep::PermissionsAndApi);
        assert_eq!(ui.step, STEP_PERMISSIONS);
        sync_step_from_state(&mut ui, OnboardingStep::Ready);
        assert_eq!(ui.step, STEP_DONE);
        // Re-syncing the collapsed state that matches a local sub-step keeps that sub-step
        // (Updates / Voice / Connect), so our own writes never bounce the wizard backwards.
        ui.step = STEP_VOICE;
        ui.last_observed_state_step = Some(OnboardingStep::PermissionsAndApi);
        sync_step_from_state(&mut ui, OnboardingStep::PermissionsAndApi);
        assert_eq!(ui.step, STEP_VOICE);
        // An explicit step setter is honoured by the next render-time sync.
        ui.explicit_step = true;
        ui.step = STEP_UPDATES;
        sync_step_from_state(&mut ui, OnboardingStep::Welcome);
        assert_eq!(ui.step, STEP_UPDATES);
    }

    #[test]
    fn back_buttons_route_the_wizard_correctly() {
        assert_eq!(back_target_for_step(STEP_CONNECT), Some(STEP_WELCOME));
        assert_eq!(back_target_for_step(STEP_PERMISSIONS), Some(STEP_CONNECT));
        // Voice always goes back to Permissions, even when the Updates question was visited.
        assert_eq!(back_target_for_step(STEP_VOICE), Some(STEP_PERMISSIONS));
        assert_eq!(back_target_for_step(STEP_WELCOME), None);
        assert_eq!(back_target_for_step(STEP_UPDATES), None);
        assert_eq!(back_target_for_step(STEP_DONE), None);
    }

    #[test]
    fn connect_footer_saving_state_and_validation_labels() {
        assert_eq!(connect_primary_label(false, false, false), "Skip for now");
        assert_eq!(connect_primary_label(true, false, false), "Continue");
        assert_eq!(connect_primary_label(true, true, false), "Continue anyway");
        assert_eq!(connect_primary_label(false, true, false), "Continue anyway");
        assert_eq!(connect_primary_label(true, false, true), "Saving key…");
        assert_eq!(connect_primary_label(false, true, true), "Saving key…");
    }

    #[test]
    fn api_key_validation_rejects_short_whitespace_and_non_ascii() {
        assert_eq!(api_key_problem(""), None, "empty key means Skip for now");
        assert!(api_key_problem("abc").is_some());
        assert!(api_key_problem("sk-or-v1-abc def").is_some());
        assert!(api_key_problem("sk-or-v1-abc\ndef").is_some());
        assert!(api_key_problem("sk-or-v1-ü").is_some());
        assert_eq!(api_key_problem("sk-or-v1-0123456789abcdef"), None);
        let too_long = "a".repeat(API_KEY_MAX_CHARS + 1);
        assert!(api_key_problem(&too_long).is_some());
    }

    #[test]
    fn api_key_paste_sanitizes_whitespace_and_controls_and_caps_length() {
        assert_eq!(
            sanitize_api_key("  sk-proj-abc\r\n\tsk-123  "),
            "sk-proj-abcsk-123"
        );
        assert_eq!(append_api_key("sk-", "or-v1-abc\n"), "sk-or-v1-abc");
        assert_eq!(append_api_key("sk-exists", "   \n"), "sk-exists");
        let long = "x".repeat(API_KEY_MAX_CHARS + 50);
        let capped = append_api_key("", &long);
        assert_eq!(capped.chars().count(), API_KEY_MAX_CHARS);
        assert_eq!(append_api_key(&capped, "more"), capped);
    }

    #[test]
    fn api_key_display_masks_toggles_visibility_and_shows_caret() {
        assert_eq!(
            api_key_display("", "sk-or-v1-…", false, false),
            "sk-or-v1-…"
        );
        assert_eq!(api_key_display("", "sk-or-v1-…", false, true), "│");
        let secret = "sk-or-v1-123456";
        let masked = "•".repeat(secret.chars().count());
        assert_eq!(api_key_display(secret, "", false, false), masked);
        assert_eq!(
            api_key_display(secret, "", false, true),
            format!("{masked}│")
        );
        assert_eq!(api_key_display(secret, "", true, false), secret);
        assert_eq!(api_key_display(secret, "", true, true), "sk-or-v1-123456│");
        let long = "k".repeat(60);
        assert_eq!(api_key_display(&long, "", false, false).chars().count(), 48);
    }

    #[test]
    fn local_connect_validation_requires_model_and_http_endpoint() {
        assert_eq!(
            local_config_problem("http://localhost:11434/v1", "qwen3.5:9b"),
            None
        );
        assert!(local_config_problem("http://localhost:11434/v1", "  ").is_some());
        assert!(local_config_problem("", "qwen3.5:9b").is_some());
        assert!(local_config_problem("localhost:11434", "qwen3.5:9b").is_some());
        assert!(local_config_problem("ftp://localhost/v1", "qwen3.5:9b").is_some());
        assert!(local_config_problem("http://", "qwen3.5:9b").is_some());
        assert!(local_config_problem("http://local host/v1", "qwen3.5:9b").is_some());
        assert!(local_endpoint_ready(
            "https://generativelanguage.googleapis.com/v1beta/openai"
        ));
        assert!(!looks_like_gemini(
            "http://localhost:11434/v1",
            "qwen3.5:9b"
        ));
    }

    #[test]
    fn provider_tabs_and_model_choices_cover_every_tab_provider() {
        // The onboarding strip shows exactly four tabs: OpenRouter, Anthropic, OpenAI, Local.
        let labels: Vec<&str> = ModelProvider::ALL
            .into_iter()
            .map(provider_tab_label)
            .collect();
        assert_eq!(labels, vec!["OpenRouter", "Anthropic", "OpenAI", "Local"]);
        assert!(!ModelProvider::ALL.contains(&ModelProvider::Google));

        let mut state = crate::app_state::CueAppState::default();
        for provider in ModelProvider::ALL {
            state.select_provider(provider);
            assert_eq!(state.provider, provider);
            let models = provider.models();
            assert!(!models.is_empty());
            assert_eq!(state.selected_model, models[0]);
            // Every model chip is selectable and updates the persisted model id.
            for model in models {
                state.select_model(*model);
                assert_eq!(state.selected_model, *model);
            }
        }
    }

    #[test]
    fn microphone_grant_plan_matches_authorization_status() {
        assert_eq!(
            microphone_grant_plan(0),
            PermissionGrantPlan::RequestSystemPrompt
        );
        assert_eq!(
            microphone_grant_plan(1),
            PermissionGrantPlan::OpenSettings,
            "restricted opens Settings"
        );
        assert_eq!(
            microphone_grant_plan(2),
            PermissionGrantPlan::OpenSettings,
            "denied opens Settings"
        );
        assert_eq!(
            microphone_grant_plan(3),
            PermissionGrantPlan::AlreadyGranted
        );
    }

    #[test]
    fn permission_allow_labels_reflect_granted_and_denied_state() {
        assert_eq!(permission_allow_label(false, false), "Allow");
        assert_eq!(permission_allow_label(false, true), "Open Settings");
        assert_eq!(permission_allow_label(true, false), "Allowed");
        assert_eq!(permission_allow_label(true, true), "Allowed");
    }

    #[test]
    fn onboarding_geometry_fits_the_492x556_content_view() {
        assert_eq!(ONBOARDING_CONTENT_WIDTH, 492.0);
        assert_eq!(ONBOARDING_CONTENT_HEIGHT, 556.0);
        assert_eq!(ONBOARDING_PAD_X, 26.0);
        assert_eq!(ONBOARDING_PAD_TOP + ONBOARDING_PAD_BOTTOM, 36.0);
        assert_eq!(ONBOARDING_STEP_WIDTH, 440.0);
        // 556 - 12 (top) - 24 (bottom) - 20 (progress bar) = the 500 pt step body box.
        assert_eq!(ONBOARDING_TOP_BAR_HEIGHT, 20.0);
        assert_eq!(ONBOARDING_STEP_HEIGHT, 500.0);
    }

    #[test]
    fn completion_marker_is_written_with_expected_contents() {
        let base = std::env::temp_dir().join(format!(
            "cue-onboarding-marker-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let marker = base.join("config").join("onboarding_completed");
        assert!(!marker.exists());
        assert!(write_marker_file(&marker));
        assert!(marker.is_file());
        assert_eq!(std::fs::read_to_string(&marker).unwrap(), "completed\n");
        // Overwriting an existing marker still succeeds (Finish then Start Using Cue).
        assert!(write_marker_file(&marker));
        let _ = std::fs::remove_dir_all(&base);

        let default_path = onboarding_marker_path().expect("default config dir");
        assert_eq!(
            default_path.file_name().and_then(|name| name.to_str()),
            Some("onboarding_completed")
        );
    }

    #[test]
    fn voice_model_detection_and_download_short_circuit_when_installed() {
        let base = std::env::temp_dir().join(format!(
            "cue-onboarding-voice-model-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        assert!(!voice_model_installed_in(&base));

        let model = base.join(VOICE_MODEL_FILENAME);
        let file = std::fs::File::create(&model).unwrap();
        file.set_len(VOICE_MODEL_MIN_BYTES + 1).unwrap();
        assert!(voice_model_installed_in(&base));
        assert_eq!(
            voice_model_part_path(&base),
            base.join(format!("{VOICE_MODEL_FILENAME}.download"))
        );

        // An already-installed model short-circuits before curl is ever spawned, even with an
        // unreachable URL.
        let result = download_voice_model_blocking(
            &base,
            "http://127.0.0.1:9/never-reached",
            VOICE_MODEL_FILENAME,
        );
        assert_eq!(result.unwrap(), model);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn download_progress_percentages_are_clamped() {
        assert_eq!(download_percent_from_bytes(0, 100), 0);
        assert_eq!(download_percent_from_bytes(50, 100), 50);
        assert_eq!(download_percent_from_bytes(100, 100), 100);
        assert_eq!(download_percent_from_bytes(250, 100), 100);
        assert_eq!(download_percent_from_bytes(10, 0), 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn mac_permission_probes_agree_with_permission_snapshot() {
        let status = mac_permissions::microphone_status();
        assert!((0..=3).contains(&status), "AVAuthorizationStatus {status}");
        // Read-only probes only: no prompt/registration API is invoked from tests.
        let accessibility = mac_permissions::accessibility_granted();
        let screen_recording = mac_permissions::screen_recording_granted();
        let _ = mac_permissions::auth_prompt_visible();
        let snapshot = permission_snapshot(&crate::app_state::CueAppState::default());
        assert_eq!(snapshot.microphone, status == 3);
        assert_eq!(snapshot.microphone_denied, status == 1 || status == 2);
        assert_eq!(snapshot.accessibility, accessibility);
        assert_eq!(snapshot.screen_recording, screen_recording);
    }

    #[test]
    fn onboarding_step_switch_resets_scroll_handle_to_top() {
        ONBOARDING_UI.with(|u| {
            u.borrow()
                .scroll_handle
                .set_offset(point(px(0.0), px(-140.0)));
        });
        set_onboarding_step_index(STEP_VOICE);
        let offset = ONBOARDING_UI.with(|u| u.borrow().scroll_handle.offset());
        assert_eq!(offset, point(px(0.0), px(0.0)));
    }
}
