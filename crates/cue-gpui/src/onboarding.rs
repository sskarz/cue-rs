//! Approved a31 (v2) 4-step Animated Mascot Guide Onboarding flow in GPUI.
//!
//! Four guided steps inside an editorial 840x640 stage:
//! - Step 0 (`STEP_WELCOME`): **Meet Cue** (MacBook notch peek & spring hop, animated speech
//!   bubble with curved tail, clickable Cue celebration, editorial CTA).
//! - Step 1 (`STEP_CONNECT`): **Connect Your Brain** (live radar scan wired to real
//!   `cue_core::acp::discover_all_agents()`, 60fps elliptical ACP orbit for Claude Code, Codex,
//!   Antigravity, and OpenCode with authentic vector brand marks, Cue eye-tracking on hover,
//!   snap-connect with happy celebration, plus collapsible API key / Local model drawer with
//!   blinking vermilion caret inputs and `~/.zshenv` env detection).
//! - Step 2 (`STEP_PERMISSIONS`): **Guided Permissions with Cue Coach** (4 live macOS/OS
//!   permission pills for Accessibility, Screen Recording, Microphone, and Input Monitoring,
//!   stylized System Settings preview with pulsing vermilion spotlight, and Cue Coach callout).
//! - Step 3 (`STEP_PLAYGROUND`): **Try Your Notch** (interactive miniature desktop with Mini
//!   Calculator & Scratchpad Note below a live Seamless Ink Notch, Lockstep vermilion AI cursor
//!   demos, Option+Space keycap trigger, wake-word toggle, and Start using Cue launch).
//!
//! Design invariants:
//! - Zero em/en dashes anywhere in UI copy.
//! - Theme-matched Cue polarity (Dark Cue in Chalk on Slate, Light Cue in Warm Paper).
//! - Animated speech bubbles with curved tails (no generic red-dot pills).
//! - No emojis, no neon-glow CTA buttons.
//! - 60fps animation clock runs ONLY while the Onboarding window is open and Reduce Motion is off.

use std::cell::RefCell;
use std::f32::consts::{PI, TAU};
use std::path::Path;
use std::time::{Duration, Instant};

use cue_core::{AcpAgentKind, AcpDetectionStatus, CuePose, ThemeMode};
use gpui::{
    App, ClipboardItem, Context, Div, ElementId, FillOptions, FocusHandle, FontWeight, Hsla,
    InteractiveElement, IntoElement, KeyDownEvent, LineCap, LineJoin, ParentElement, PathBuilder,
    PathStyle, ScrollHandle, SharedString, Stateful, StatefulInteractiveElement, StrokeOptions,
    Styled, TextAlign, Window, canvas, div, point, prelude::FluentBuilder, px, rgb, rgba,
};

use crate::app_state::{InputField, ModelProvider, OnboardingStep, onboarding_marker_path};
use crate::mascot::{pose_cycle_seconds, render_cue_mascot_at_gaze};
use crate::settings::{
    ApiKeySource, Icon, PermissionSnapshot, TextCursorState, TextFieldSpec, TextTarget,
    api_key_source_for, api_key_source_label, apply_text_key_event, blur_text_targets, dot_grid,
    ensure_caret_blink_timer, icon, normalize_api_key_status_message, permission_snapshot,
    render_editable_text, reset_caret_blink, scribble_button, scribble_card, serif_title,
    text_field, text_is_active, text_value, toggle_box,
};
#[cfg(target_os = "macos")]
use crate::settings::{
    MACOS_ACCESSIBILITY_SETTINGS_URL, MACOS_MICROPHONE_SETTINGS_URL,
    MACOS_SCREEN_RECORDING_SETTINGS_URL,
};
use crate::theme::ScribblePalette;
use crate::{AppActions, ScribbleApp};

#[cfg(target_os = "macos")]
const MACOS_INPUT_MONITORING_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent";

// ---------------------------------------------------------------------------
// Step model & geometry constants
// ---------------------------------------------------------------------------

pub(crate) const STEP_WELCOME: usize = 0;
pub(crate) const STEP_CONNECT: usize = 1;
pub(crate) const STEP_PERMISSIONS: usize = 2;
pub(crate) const STEP_PLAYGROUND: usize = 3;
const STEP_COUNT: usize = 4;

const ONBOARDING_CONTENT_WIDTH: f32 = 840.0;
const ONBOARDING_CONTENT_HEIGHT: f32 = 640.0;

const ORBIT_ARENA_W: f32 = 760.0;
const ORBIT_ARENA_H: f32 = 292.0;
const ORBIT_CX: f32 = ORBIT_ARENA_W * 0.5;
const ORBIT_CY: f32 = ORBIT_ARENA_H * 0.5;
const ORBIT_RX: f32 = 258.0;
const ORBIT_RY: f32 = 100.0;
const HARNESS_CARD_W: f32 = 178.0;
const HARNESS_CARD_H: f32 = 54.0;
const SCAN_DURATION_SECS: f32 = 1.35;
const API_KEY_MAX_CHARS: usize = 260;

const STEP_LABELS: [&str; STEP_COUNT] = ["Meet Cue", "Connect Brain", "Permissions", "Try Notch"];

fn state_step_for(step: usize) -> OnboardingStep {
    match step {
        STEP_WELCOME => OnboardingStep::Welcome,
        STEP_CONNECT | STEP_PERMISSIONS => OnboardingStep::PermissionsAndApi,
        _ => OnboardingStep::Ready,
    }
}

fn local_step_for(state_step: OnboardingStep) -> usize {
    match state_step {
        OnboardingStep::Welcome => STEP_WELCOME,
        OnboardingStep::PermissionsAndApi => STEP_PERMISSIONS,
        OnboardingStep::Ready => STEP_PLAYGROUND,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrawerTab {
    ApiKey,
    LocalModel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PermissionKind {
    Accessibility,
    ScreenRecording,
    Microphone,
    InputMonitoring,
}

impl PermissionKind {
    const ALL: [Self; 4] = [
        Self::Accessibility,
        Self::ScreenRecording,
        Self::Microphone,
        Self::InputMonitoring,
    ];

    fn title(self) -> &'static str {
        match self {
            Self::Accessibility => "Accessibility",
            Self::ScreenRecording => "Screen Recording",
            Self::Microphone => "Microphone",
            Self::InputMonitoring => "Input Monitoring",
        }
    }

    fn short_desc(self) -> &'static str {
        match self {
            Self::Accessibility => "Click and type",
            Self::ScreenRecording => "See on screen",
            Self::Microphone => "Voice commands",
            Self::InputMonitoring => "Global shortcuts",
        }
    }

    fn pane_subtitle(self) -> &'static str {
        match self {
            Self::Accessibility => "Allow the applications below to control your computer.",
            Self::ScreenRecording => {
                "Allow the applications below to record the contents of your screen."
            }
            Self::Microphone => "Allow the applications below to access your microphone.",
            Self::InputMonitoring => {
                "Allow the applications below to monitor input from your keyboard."
            }
        }
    }

    fn coach_step_one(self) -> &'static str {
        match self {
            Self::Accessibility => "Open Privacy & Security > Accessibility",
            Self::ScreenRecording => "Open Privacy & Security > Screen Recording",
            Self::Microphone => "Open Privacy & Security > Microphone",
            Self::InputMonitoring => "Open Privacy & Security > Input Monitoring",
        }
    }

    fn is_granted(self, perms: &PermissionSnapshot) -> bool {
        match self {
            Self::Accessibility => perms.accessibility,
            Self::ScreenRecording => perms.screen_recording,
            Self::Microphone => perms.microphone,
            Self::InputMonitoring => perms.input_monitoring,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlaygroundDemo {
    Calculate,
    DraftNote,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TailDir {
    BottomLeft,
    BottomCenter,
    TopCenter,
}

// ---------------------------------------------------------------------------
// Thread-local Onboarding UI state + 60fps clock
// ---------------------------------------------------------------------------

struct OnboardingUi {
    step: usize,
    last_observed_state_step: Option<OnboardingStep>,
    explicit_step: bool,
    scroll_handle: ScrollHandle,
    focus: Option<FocusHandle>,

    // 60fps animation clock (runs only while Onboarding window is open & !reduce_motion)
    clock_running: bool,
    elapsed_secs: f32,
    intro_start_at: f32,
    cue_happy_until: f32,

    // Step 2: Connect Your Brain (ACP Orbit + API/Local fallback drawer)
    scan_start_at: f32,
    orbit_angle: f32,
    hovered_harness: Option<ModelProvider>,
    connected_provider: Option<ModelProvider>,
    acp_cache: Option<Vec<AcpDetectionStatus>>,
    api_drawer_open: bool,
    drawer_tab: DrawerTab,
    key_error: Option<String>,
    saving_key: bool,
    key_save_generation: u64,
    api_key_cursor: TextCursorState,

    // Step 3: Guided Permissions with Cue Coach
    active_perm: PermissionKind,
    last_perms: Option<PermissionSnapshot>,
    perm_poll_running: bool,

    // Step 4: Try Your Notch (Interactive Mini-Desktop Playground)
    notch_hovered: bool,
    notch_awake: bool,
    active_demo: Option<PlaygroundDemo>,
    demo_started_at: f32,
    calc_expr: String,
    calc_val: String,
    calc_pressed_key: Option<&'static str>,
    note_text: String,
    cursor_active: bool,
    cursor_pos: (f32, f32),
    cursor_clicking: bool,
    cursor_label: &'static str,
}

impl Default for OnboardingUi {
    fn default() -> Self {
        Self {
            step: STEP_WELCOME,
            last_observed_state_step: None,
            explicit_step: false,
            scroll_handle: ScrollHandle::new(),
            focus: None,

            clock_running: false,
            elapsed_secs: 0.0,
            intro_start_at: 0.0,
            cue_happy_until: -1.0,

            scan_start_at: 0.0,
            orbit_angle: -0.35,
            hovered_harness: None,
            connected_provider: None,
            acp_cache: None,
            api_drawer_open: false,
            drawer_tab: DrawerTab::ApiKey,
            key_error: None,
            saving_key: false,
            key_save_generation: 0,
            api_key_cursor: TextCursorState::default(),

            active_perm: PermissionKind::Accessibility,
            last_perms: None,
            perm_poll_running: false,

            notch_hovered: false,
            notch_awake: false,
            active_demo: None,
            demo_started_at: 0.0,
            calc_expr: String::new(),
            calc_val: "0".to_string(),
            calc_pressed_key: None,
            note_text: "Ready for Cue...".to_string(),
            cursor_active: false,
            cursor_pos: (390.0, 20.0),
            cursor_clicking: false,
            cursor_label: "Cue",
        }
    }
}

thread_local! {
    static ONBOARDING_UI: RefCell<OnboardingUi> = RefCell::new(OnboardingUi::default());
}

/// Directly addresses any of the 4 onboarding screens (`0` Welcome, `1` Connect Brain,
/// `2` Permissions, `3` Try Notch).
#[allow(dead_code)]
pub fn set_onboarding_step_index(step: usize) {
    ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.step = step.min(STEP_PLAYGROUND);
        ui.explicit_step = true;
        ui.key_error = None;
        ui.saving_key = false;
        ui.key_save_generation = ui.key_save_generation.wrapping_add(1);
        ui.scroll_handle.set_offset(point(px(0.0), px(0.0)));
        if ui.step == STEP_WELCOME {
            ui.intro_start_at = ui.elapsed_secs;
        } else if ui.step == STEP_CONNECT {
            ui.scan_start_at = ui.elapsed_secs;
        }
    });
}

/// Returns the currently addressed onboarding screen (`0..=3`).
#[allow(dead_code)]
pub fn onboarding_step_index() -> usize {
    ONBOARDING_UI.with(|u| u.borrow().step)
}

/// Starts the 60fps onboarding animation ticker when the Onboarding window opens.
/// The ticker automatically stops the moment `onboarding_window_open()` becomes false
/// or `reduce_motion` is enabled, keeping idle CPU at zero.
pub fn start_onboarding_clock(cx: &mut Context<ScribbleApp>) {
    ensure_onboarding_clock(cx);
}

fn ensure_onboarding_clock(cx: &mut Context<ScribbleApp>) {
    let already = ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        if ui.clock_running {
            true
        } else {
            ui.clock_running = true;
            false
        }
    });
    if already {
        return;
    }
    cx.spawn(async move |this, cx| {
        let mut last = Instant::now();
        loop {
            cx.background_executor()
                .timer(Duration::from_millis(16))
                .await;
            let now = Instant::now();
            let dt = now.saturating_duration_since(last).as_secs_f32().min(0.05);
            last = now;
            let keep_going = this.update(cx, |app, cx| {
                if !app.onboarding_window_open(cx) {
                    return false;
                }
                if app.reduce_motion {
                    // Keep checking gently? No: stop the 60fps clock cleanly in Reduce Motion.
                    return false;
                }
                ONBOARDING_UI.with(|u| {
                    let mut ui = u.borrow_mut();
                    advance_onboarding_animation(&mut ui, dt);
                });
                cx.notify();
                true
            });
            if !keep_going.unwrap_or(false) {
                break;
            }
        }
        ONBOARDING_UI.with(|u| {
            u.borrow_mut().clock_running = false;
        });
    })
    .detach();
}

/// Pure deterministic frame step for onboarding animations (60fps).
fn advance_onboarding_animation(ui: &mut OnboardingUi, dt: f32) {
    ui.elapsed_secs += dt;
    // Step 2: smooth elliptical orbit, slowing gently when hovering a harness.
    if ui.step == STEP_CONNECT {
        let speed = if ui.hovered_harness.is_some() {
            0.09
        } else {
            0.42
        };
        ui.orbit_angle = (ui.orbit_angle + dt * speed).rem_euclid(TAU);
    }
    // Step 4: interactive Lockstep cursor demo timeline.
    if ui.step == STEP_PLAYGROUND
        && let Some(demo) = ui.active_demo
    {
        let t = (ui.elapsed_secs - ui.demo_started_at).max(0.0);
        update_playground_demo_frame(ui, demo, t);
    }
}

fn update_playground_demo_frame(ui: &mut OnboardingUi, demo: PlaygroundDemo, t: f32) {
    match demo {
        PlaygroundDemo::Calculate => {
            ui.cursor_active = true;
            ui.cursor_label = "Calculating 18 x 24";
            if t < 0.45 {
                let p = ease_out_cubic(t / 0.45);
                ui.cursor_pos = lerp_pt((380.0, 18.0), (148.0, 152.0), p);
                ui.cursor_clicking = false;
                ui.calc_pressed_key = None;
            } else if t < 0.90 {
                ui.cursor_pos = (148.0, 152.0);
                ui.cursor_clicking = t < 0.65;
                ui.calc_pressed_key = Some("8");
                ui.calc_expr = "18".to_string();
                ui.calc_val = "18".to_string();
            } else if t < 1.35 {
                let p = ease_out_cubic((t - 0.90) / 0.45);
                ui.cursor_pos = lerp_pt((148.0, 152.0), (236.0, 152.0), p);
                ui.cursor_clicking = t > 1.15;
                ui.calc_pressed_key = Some("x");
                ui.calc_expr = "18 x".to_string();
            } else if t < 1.85 {
                let p = ease_out_cubic((t - 1.35) / 0.50);
                ui.cursor_pos = lerp_pt((236.0, 152.0), (112.0, 190.0), p);
                ui.cursor_clicking = t > 1.62;
                ui.calc_pressed_key = Some("4");
                ui.calc_expr = "18 x 24".to_string();
                ui.calc_val = "24".to_string();
            } else if t < 2.35 {
                let p = ease_out_cubic((t - 1.85) / 0.50);
                ui.cursor_pos = lerp_pt((112.0, 190.0), (236.0, 226.0), p);
                ui.cursor_clicking = t > 2.10;
                ui.calc_pressed_key = Some("=");
                ui.calc_expr = "18 x 24 =".to_string();
                ui.calc_val = "432".to_string();
            } else {
                ui.cursor_active = false;
                ui.cursor_clicking = false;
                ui.calc_pressed_key = None;
                ui.active_demo = None;
                ui.cue_happy_until = ui.elapsed_secs + 1.2;
            }
        }
        PlaygroundDemo::DraftNote => {
            ui.cursor_active = true;
            ui.cursor_label = "Typing note";
            let full =
                "1. Review Q3 roadmap\n2. Ship Aere Cue onboarding\n3. Celebrate with the team";
            if t < 0.45 {
                let p = ease_out_cubic(t / 0.45);
                ui.cursor_pos = lerp_pt((380.0, 18.0), (470.0, 140.0), p);
                ui.cursor_clicking = false;
            } else if t < 2.25 {
                let progress = ((t - 0.45) / 1.80).clamp(0.0, 1.0);
                let chars = ((full.chars().count() as f32) * progress).round() as usize;
                ui.note_text = full.chars().take(chars).collect();
                ui.cursor_pos = (470.0 + progress * 110.0, 140.0 + progress * 44.0);
                ui.cursor_clicking = t < 0.65;
            } else {
                ui.note_text = full.to_string();
                ui.cursor_active = false;
                ui.cursor_clicking = false;
                ui.active_demo = None;
                ui.cue_happy_until = ui.elapsed_secs + 1.2;
            }
        }
    }
}

fn ease_out_cubic(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    1.0 - (1.0 - t).powi(3)
}

fn lerp_pt(a: (f32, f32), b: (f32, f32), t: f32) -> (f32, f32) {
    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
}

// ---------------------------------------------------------------------------
// Pure geometry, copy, and state helpers (covered by unit tests)
// ---------------------------------------------------------------------------

/// Step 1 notch peek-and-hop vertical offset and speech bubble copy.
fn intro_hop_state(elapsed_since_intro: f32, reduce_motion: bool) -> (f32, &'static str, bool) {
    if reduce_motion {
        return (0.0, "Hi! I'm Cue. Ready when you are.", true);
    }
    let t = elapsed_since_intro.max(0.0);
    if t < 0.55 {
        // Peeking down from the MacBook notch
        (-74.0, "Peeking down from your notch...", false)
    } else if t < 1.15 {
        // Spring hop down onto the stage
        let p = (t - 0.55) / 0.60;
        let overshoot = (p * PI).sin() * 14.0;
        let y = -74.0 * (1.0 - ease_out_cubic(p)) - overshoot * 0.35;
        (y, "Hopping right down!", false)
    } else {
        (0.0, "Hi! I'm Cue. Ready when you are.", true)
    }
}

/// Computes `(cx, cy)` center of the `idx`-th orbiting ACP harness (0..4) inside the orbit arena.
/// When `reduce_motion` is true, places the 4 harnesses in a balanced static ring.
fn orbit_harness_center(idx: usize, base_angle: f32, reduce_motion: bool) -> (f32, f32) {
    let angle = if reduce_motion {
        -PI * 0.75 + (idx as f32) * (TAU / 4.0)
    } else {
        base_angle + (idx as f32) * (TAU / 4.0)
    };
    let x = ORBIT_CX + angle.cos() * ORBIT_RX;
    let y = ORBIT_CY + angle.sin() * ORBIT_RY;
    (x, y)
}

/// Normalized Cue eye gaze `(-1..=1, -1..=1)` pointing from the center of the orbit arena toward
/// a target point `(tx, ty)`.
fn orbit_eye_gaze(target: Option<(f32, f32)>) -> (f32, f32) {
    match target {
        Some((tx, ty)) => (
            ((tx - ORBIT_CX) / ORBIT_RX).clamp(-1.0, 1.0),
            ((ty - ORBIT_CY) / ORBIT_RY).clamp(-1.0, 1.0),
        ),
        None => (0.0, 0.0),
    }
}

fn acp_harness_subtitle(provider: ModelProvider) -> &'static str {
    match provider {
        ModelProvider::ClaudeCode => "Anthropic · Max / Pro",
        ModelProvider::Codex => "OpenAI · Plus / Pro",
        ModelProvider::Antigravity => "Google · Workspace",
        ModelProvider::OpenCode => "Open Source · Multi-model",
        _ => "",
    }
}

fn acp_harness_label(provider: ModelProvider) -> &'static str {
    match provider {
        ModelProvider::ClaudeCode => "Claude Code",
        ModelProvider::Codex => "Codex",
        ModelProvider::Antigravity => "Antigravity",
        ModelProvider::OpenCode => "OpenCode",
        ModelProvider::OpenRouter => "OpenRouter",
        ModelProvider::Anthropic => "Anthropic",
        ModelProvider::OpenAi => "OpenAI",
        ModelProvider::Google => "Google Gemini",
        ModelProvider::LocalOllama => "Local Model",
    }
}

fn step2_speech_text(
    is_scanning: bool,
    hovered: Option<ModelProvider>,
    connected: Option<ModelProvider>,
    installed_count: usize,
) -> String {
    if is_scanning {
        return "Scanning your Mac for installed AI agents...".to_string();
    }
    if let Some(h) = hovered {
        return format!("Click to plug directly into {}.", acp_harness_label(h));
    }
    if let Some(c) = connected {
        return format!("Connected to {}! Ready to roll.", acp_harness_label(c));
    }
    if installed_count > 0 {
        format!(
            "Found {} agent{} on your Mac. Pick one to connect!",
            installed_count,
            if installed_count == 1 { "" } else { "s" }
        )
    } else {
        "Pick an agent below or expand API key / Local model.".to_string()
    }
}

fn step4_speech_text(
    notch_awake: bool,
    active_demo: Option<PlaygroundDemo>,
    calc_val: &str,
) -> &'static str {
    match active_demo {
        Some(PlaygroundDemo::Calculate) => "Watch my Lockstep cursor tap the keys.",
        Some(PlaygroundDemo::DraftNote) => "Drafting directly into your scratchpad.",
        None if notch_awake => "Listening! Try a demo below or press Option+Space.",
        None if calc_val == "432" => "18 x 24 = 432. Clean and hands-free!",
        None => "Hover the notch above or run a quick action below.",
    }
}

fn cloud_key_placeholder(provider: ModelProvider) -> &'static str {
    match provider {
        ModelProvider::OpenRouter => "sk-or-v1-...",
        ModelProvider::Anthropic => "sk-ant-api03-...",
        ModelProvider::OpenAi => "sk-proj-...",
        ModelProvider::Google => "AIza...",
        _ => "Paste API key...",
    }
}

fn sanitize_api_key(raw: &str) -> String {
    raw.chars()
        .filter(|ch| !ch.is_control() && !ch.is_whitespace())
        .collect()
}

fn api_key_problem(key: &str) -> Option<&'static str> {
    if key.is_empty() {
        return None;
    }
    if key.chars().any(|ch| ch.is_whitespace() || ch.is_control()) {
        return Some("That key has spaces or line breaks. Paste only the key.");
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

fn all_permissions_granted(perms: &PermissionSnapshot) -> bool {
    perms.accessibility && perms.screen_recording && perms.microphone && perms.input_monitoring
}

fn next_ungranted_permission(perms: &PermissionSnapshot) -> Option<PermissionKind> {
    PermissionKind::ALL
        .into_iter()
        .find(|kind| !kind.is_granted(perms))
}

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

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PermissionGrantPlan {
    AlreadyGranted,
    RequestSystemPrompt,
    OpenSettings,
}

#[cfg(any(target_os = "macos", test))]
fn microphone_grant_plan(status: i64) -> PermissionGrantPlan {
    match status {
        3 => PermissionGrantPlan::AlreadyGranted,
        0 => PermissionGrantPlan::RequestSystemPrompt,
        _ => PermissionGrantPlan::OpenSettings,
    }
}

// ---------------------------------------------------------------------------
// Focus, navigation, ACP cache, and permission polling
// ---------------------------------------------------------------------------

fn focus_onboarding(this: &mut ScribbleApp, window: &mut Window, cx: &mut Context<ScribbleApp>) {
    if this.dev_mode {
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

fn onboarding_text_field_active() -> bool {
    text_is_active(TextTarget::OnboardingCallMe)
        || text_is_active(TextTarget::OnboardingLocalModel)
        || text_is_active(TextTarget::OnboardingLocalUrl)
        || text_is_active(TextTarget::OnboardingLocalKey)
}

fn clear_key_error() {
    ONBOARDING_UI.with(|u| {
        u.borrow_mut().key_error = None;
    });
}

fn cached_acp_statuses() -> Vec<AcpDetectionStatus> {
    if cfg!(test) {
        return AcpAgentKind::ALL
            .into_iter()
            .map(|agent| AcpDetectionStatus {
                agent,
                installed: false,
                executable_path: None,
                transport: None,
                install_hint: agent.install_hint(),
            })
            .collect();
    }
    ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.acp_cache
            .get_or_insert_with(cue_core::acp::discover_all_agents)
            .clone()
    })
}

fn acp_status_for(
    statuses: &[AcpDetectionStatus],
    provider: ModelProvider,
) -> Option<&AcpDetectionStatus> {
    let agent = provider.acp_agent()?;
    statuses.iter().find(|s| s.agent == agent)
}

fn sync_step_from_state(ui: &mut OnboardingUi, state_step: OnboardingStep) {
    let first_sync = ui.last_observed_state_step.is_none();
    let changed = ui.last_observed_state_step != Some(state_step);
    let external_change = changed && state_step_for(ui.step) != state_step;
    if !ui.explicit_step && (first_sync || external_change) {
        ui.step = local_step_for(state_step);
        ui.scroll_handle.set_offset(point(px(0.0), px(0.0)));
    }
    ui.explicit_step = false;
    ui.last_observed_state_step = Some(state_step);
}

fn go_to_step(step: usize, this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    let step = step.min(STEP_PLAYGROUND);
    let state_step = state_step_for(step);
    ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.step = step;
        ui.explicit_step = false;
        ui.key_error = None;
        ui.saving_key = false;
        ui.key_save_generation = ui.key_save_generation.wrapping_add(1);
        ui.api_key_cursor = TextCursorState::default();
        ui.scroll_handle.set_offset(point(px(0.0), px(0.0)));
        if step == STEP_WELCOME {
            ui.intro_start_at = ui.elapsed_secs;
        } else if step == STEP_CONNECT {
            ui.scan_start_at = ui.elapsed_secs;
            ui.acp_cache = None;
        } else if step == STEP_PERMISSIONS {
            let perms = permission_snapshot(&this.state);
            ui.last_perms = Some(perms);
            if let Some(next) = next_ungranted_permission(&perms) {
                ui.active_perm = next;
            }
        }
    });
    this.state.onboarding_step = state_step;
    this.state.set_focused_input(None);
    this.state.show_api_key = false;
    blur_text_targets();
    if step == STEP_CONNECT {
        this.state.refresh_acp_agents();
    } else if step == STEP_PERMISSIONS {
        start_permission_poll(cx);
    }
    if !this.reduce_motion {
        ensure_onboarding_clock(cx);
    }
    cx.notify();
}

fn should_continue_permission_poll(window_open: bool, step: usize) -> bool {
    window_open && step == STEP_PERMISSIONS
}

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
                let step = ONBOARDING_UI.with(|u| u.borrow().step);
                if !should_continue_permission_poll(this.onboarding_window_open(cx), step) {
                    return false;
                }
                let perms = permission_snapshot(&this.state);
                let previous = ONBOARDING_UI.with(|u| u.borrow().last_perms);
                if previous != Some(perms) {
                    ONBOARDING_UI.with(|u| {
                        let mut ui = u.borrow_mut();
                        ui.last_perms = Some(perms);
                        if ui.active_perm.is_granted(&perms)
                            && let Some(next) = next_ungranted_permission(&perms)
                        {
                            ui.active_perm = next;
                        }
                    });
                    if perms.accessibility && !previous.is_some_and(|p| p.accessibility) {
                        this.retry_hotkeys();
                        this.sync_system_tray();
                    }
                    cx.notify();
                }
                let step_after = ONBOARDING_UI.with(|u| u.borrow().step);
                should_continue_permission_poll(this.onboarding_window_open(cx), step_after)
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

// ---------------------------------------------------------------------------
// Vector UI primitives: Speech Bubble, Brand Icons, Editorial Buttons, Mini Cue
// ---------------------------------------------------------------------------

fn speech_bubble(text: impl Into<SharedString>, tail: TailDir, palette: ScribblePalette) -> Div {
    let bg = palette.card;
    let border = palette.border;
    let tail_canvas = canvas(
        |_bounds, _window, _cx| {},
        move |bounds, (), window, _cx| {
            let ox = f32::from(bounds.origin.x);
            let oy = f32::from(bounds.origin.y);
            let fill_style = PathStyle::Fill(FillOptions::default());
            let stroke_style = PathStyle::Stroke(StrokeOptions {
                line_width: 1.5,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                miter_limit: 4.0,
            });
            let build_tail = |style: PathStyle| {
                let mut b = PathBuilder::fill().with_style(style);
                match tail {
                    TailDir::BottomLeft => {
                        b.move_to(point(px(ox + 2.0), px(oy)));
                        b.curve_to(
                            point(px(ox), px(oy + 10.0)),
                            point(px(ox + 3.0), px(oy + 7.0)),
                        );
                        b.curve_to(
                            point(px(ox + 15.0), px(oy)),
                            point(px(ox + 8.0), px(oy + 9.0)),
                        );
                    }
                    TailDir::BottomCenter => {
                        b.move_to(point(px(ox + 2.0), px(oy)));
                        b.curve_to(
                            point(px(ox + 9.0), px(oy + 10.0)),
                            point(px(ox + 5.0), px(oy + 6.0)),
                        );
                        b.curve_to(
                            point(px(ox + 16.0), px(oy)),
                            point(px(ox + 13.0), px(oy + 6.0)),
                        );
                    }
                    TailDir::TopCenter => {
                        b.move_to(point(px(ox + 2.0), px(oy + 10.0)));
                        b.curve_to(
                            point(px(ox + 9.0), px(oy)),
                            point(px(ox + 5.0), px(oy + 4.0)),
                        );
                        b.curve_to(
                            point(px(ox + 16.0), px(oy + 10.0)),
                            point(px(ox + 13.0), px(oy + 4.0)),
                        );
                    }
                }
                b.build().ok()
            };
            if let Some(p) = build_tail(fill_style) {
                window.paint_path(p, bg);
            }
            if let Some(p) = build_tail(stroke_style) {
                window.paint_path(p, border);
            }
        },
    )
    .w(px(18.0))
    .h(px(11.0));

    let bubble_box = div()
        .relative()
        .px(px(14.0))
        .py(px(8.0))
        .rounded(px(14.0))
        .bg(palette.card)
        .border(px(1.5))
        .border_color(palette.border)
        .shadow(palette.hard_shadow(2.0))
        .text_size(px(12.5))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(palette.ink)
        .child(text.into());

    match tail {
        TailDir::BottomLeft => div()
            .flex()
            .flex_col()
            .items_start()
            .child(bubble_box)
            .child(div().pl(px(20.0)).mt(px(-1.5)).child(tail_canvas)),
        TailDir::BottomCenter => div()
            .flex()
            .flex_col()
            .items_center()
            .child(bubble_box)
            .child(div().mt(px(-1.5)).child(tail_canvas)),
        TailDir::TopCenter => div()
            .flex()
            .flex_col()
            .items_center()
            .child(div().mb(px(-1.5)).child(tail_canvas))
            .child(bubble_box),
    }
}

/// Authentic vector brand icons painted via GPUI `PathBuilder` for Claude Code, Codex,
/// Antigravity, and OpenCode.
fn brand_icon(provider: ModelProvider, size: f32, palette: ScribblePalette) -> Div {
    let color: Hsla = match provider {
        ModelProvider::ClaudeCode => rgb(0xD97757).into(),
        ModelProvider::Antigravity => rgb(0x4F7DFF).into(),
        _ => palette.ink,
    };
    let bg_inner = palette.surface_muted;
    div().w(px(size)).h(px(size)).flex_shrink_0().child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                let ox = f32::from(bounds.origin.x);
                let oy = f32::from(bounds.origin.y);
                let s = f32::from(bounds.size.width).min(f32::from(bounds.size.height));
                let cx = ox + s * 0.5;
                let cy = oy + s * 0.5;
                let stroke = |w: f32| {
                    PathStyle::Stroke(StrokeOptions {
                        line_width: w,
                        line_cap: LineCap::Round,
                        line_join: LineJoin::Round,
                        miter_limit: 4.0,
                    })
                };
                let fill = || PathStyle::Fill(FillOptions::default());

                match provider {
                    ModelProvider::ClaudeCode => {
                        // Authentic Anthropic / Claude 8-ray radiating starburst
                        let r_out = s * 0.44;
                        let r_in = s * 0.14;
                        let mut b = PathBuilder::fill().with_style(stroke((s * 0.105).max(1.5)));
                        for i in 0..8 {
                            let a = (i as f32) * (PI / 4.0);
                            b.move_to(point(px(cx + a.cos() * r_in), px(cy + a.sin() * r_in)));
                            b.line_to(point(px(cx + a.cos() * r_out), px(cy + a.sin() * r_out)));
                        }
                        if let Ok(path) = b.build() {
                            window.paint_path(path, color);
                        }
                        // Central hub dot
                        let mut hub = PathBuilder::fill().with_style(fill());
                        let hr = s * 0.14;
                        hub.move_to(point(px(cx + hr), px(cy)));
                        for k in 1..=12 {
                            let a = (k as f32) * (TAU / 12.0);
                            hub.line_to(point(px(cx + a.cos() * hr), px(cy + a.sin() * hr)));
                        }
                        hub.close();
                        if let Ok(path) = hub.build() {
                            window.paint_path(path, color);
                        }
                    }
                    ModelProvider::Codex => {
                        // Authentic OpenAI 6-petal interlocking hexagonal blossom
                        let r_ring = s * 0.22;
                        let r_hex = s * 0.19;
                        let mut b = PathBuilder::fill().with_style(stroke((s * 0.082).max(1.3)));
                        for i in 0..6 {
                            let a = (i as f32) * (TAU / 6.0) - PI / 6.0;
                            let px_c = cx + a.cos() * r_ring;
                            let py_c = cy + a.sin() * r_ring;
                            for v in 0..=6 {
                                let va = a + (v as f32) * (TAU / 6.0);
                                let pt =
                                    point(px(px_c + va.cos() * r_hex), px(py_c + va.sin() * r_hex));
                                if v == 0 {
                                    b.move_to(pt);
                                } else {
                                    b.line_to(pt);
                                }
                            }
                        }
                        if let Ok(path) = b.build() {
                            window.paint_path(path, color);
                        }
                    }
                    ModelProvider::Antigravity => {
                        // Authentic Antigravity levitating A-arch + orbital crest
                        let mut arch = PathBuilder::fill().with_style(stroke((s * 0.115).max(1.6)));
                        arch.move_to(point(px(ox + s * 0.18), px(oy + s * 0.82)));
                        arch.curve_to(
                            point(px(cx), px(oy + s * 0.26)),
                            point(px(ox + s * 0.34), px(oy + s * 0.28)),
                        );
                        arch.curve_to(
                            point(px(ox + s * 0.82), px(oy + s * 0.82)),
                            point(px(ox + s * 0.66), px(oy + s * 0.28)),
                        );
                        if let Ok(path) = arch.build() {
                            window.paint_path(path, color);
                        }
                        let mut bar = PathBuilder::fill().with_style(stroke((s * 0.095).max(1.4)));
                        bar.move_to(point(px(ox + s * 0.32), px(oy + s * 0.66)));
                        bar.curve_to(
                            point(px(ox + s * 0.68), px(oy + s * 0.66)),
                            point(px(cx), px(oy + s * 0.56)),
                        );
                        if let Ok(path) = bar.build() {
                            window.paint_path(path, color);
                        }
                        // Floating orbital crest dot
                        let dot_r = s * 0.085;
                        let dot_y = oy + s * 0.14;
                        let mut dot = PathBuilder::fill().with_style(fill());
                        dot.move_to(point(px(cx + dot_r), px(dot_y)));
                        for k in 1..=12 {
                            let a = (k as f32) * (TAU / 12.0);
                            dot.line_to(point(
                                px(cx + a.cos() * dot_r),
                                px(dot_y + a.sin() * dot_r),
                            ));
                        }
                        dot.close();
                        if let Ok(path) = dot.build() {
                            window.paint_path(path, color);
                        }
                    }
                    ModelProvider::OpenCode => {
                        // Authentic OpenCode geometric nested frame mark
                        let m1 = s * 0.14;
                        let mut outer = PathBuilder::fill().with_style(stroke((s * 0.11).max(1.5)));
                        outer.move_to(point(px(ox + m1), px(oy + m1)));
                        outer.line_to(point(px(ox + s - m1), px(oy + m1)));
                        outer.line_to(point(px(ox + s - m1), px(oy + s - m1)));
                        outer.line_to(point(px(ox + m1), px(oy + s - m1)));
                        outer.close();
                        if let Ok(path) = outer.build() {
                            window.paint_path(path, color);
                        }
                        let m2 = s * 0.34;
                        let mut mid = PathBuilder::fill().with_style(fill());
                        mid.move_to(point(px(ox + m2), px(oy + m2)));
                        mid.line_to(point(px(ox + s - m2), px(oy + m2)));
                        mid.line_to(point(px(ox + s - m2), px(oy + s - m2)));
                        mid.line_to(point(px(ox + m2), px(oy + s - m2)));
                        mid.close();
                        if let Ok(path) = mid.build() {
                            window.paint_path(path, color);
                        }
                        let m3 = s * 0.43;
                        let mut core = PathBuilder::fill().with_style(fill());
                        core.move_to(point(px(ox + m3), px(oy + m3)));
                        core.line_to(point(px(ox + s - m3), px(oy + m3)));
                        core.line_to(point(px(ox + s - m3), px(oy + s - m3)));
                        core.line_to(point(px(ox + m3), px(oy + s - m3)));
                        core.close();
                        if let Ok(path) = core.build() {
                            window.paint_path(path, bg_inner);
                        }
                    }
                    _ => {}
                }
            },
        )
        .w(px(size))
        .h(px(size)),
    )
}

/// Tiny theme-matched Cue card mark for the header and Lockstep cursor badge.
fn mini_cue_brand_mark(palette: ScribblePalette) -> Div {
    div()
        .relative()
        .w(px(20.0))
        .h(px(24.0))
        .rounded(px(4.5))
        .bg(palette.card)
        .border(px(1.5))
        .border_color(palette.border)
        .shadow(palette.hard_shadow(1.5))
        .overflow_hidden()
        .flex_shrink_0()
        .child(
            div()
                .absolute()
                .top(px(3.5))
                .left(px(0.0))
                .right(px(0.0))
                .h(px(2.2))
                .bg(palette.vermilion),
        )
        .child(
            div()
                .absolute()
                .top(px(9.5))
                .left(px(3.5))
                .right(px(3.5))
                .flex()
                .flex_row()
                .justify_between()
                .child(
                    div()
                        .w(px(3.5))
                        .h(px(5.0))
                        .rounded(px(99.0))
                        .bg(palette.ink),
                )
                .child(
                    div()
                        .w(px(3.5))
                        .h(px(5.0))
                        .rounded(px(99.0))
                        .bg(palette.ink),
                ),
        )
}

/// Refined Aere editorial primary CTA button (high-contrast ink fill, subtle hard offset shadow,
/// zero neon glow).
fn editorial_primary_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    show_arrow: bool,
    disabled: bool,
    palette: ScribblePalette,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .cursor(if disabled {
            gpui::CursorStyle::Arrow
        } else {
            gpui::CursorStyle::PointingHand
        })
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px(8.0))
        .px(px(18.0))
        .h(px(38.0))
        .rounded(px(10.0))
        .bg(palette.ink)
        .border(px(1.0))
        .border_color(palette.ink)
        .shadow(palette.hard_shadow(2.0))
        .text_size(px(13.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(palette.on_ink)
        .when(disabled, |d| d.opacity(0.55))
        .when(!disabled, |d| {
            d.hover(move |s| s.opacity(0.92)).on_click(on_click)
        })
        .child(label.into())
        .when(show_arrow, |d| {
            d.child(
                div()
                    .text_size(px(13.0))
                    .font_weight(FontWeight::BOLD)
                    .text_color(palette.vermilion)
                    .child("->"),
            )
        })
}

fn editorial_ghost_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    compact: bool,
    palette: ScribblePalette,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .cursor_pointer()
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px(6.0))
        .px(px(if compact { 11.0 } else { 15.0 }))
        .h(px(if compact { 29.0 } else { 36.0 }))
        .rounded(px(if compact { 8.0 } else { 10.0 }))
        .bg(palette.card)
        .border(px(1.0))
        .border_color(palette.subtle_border)
        .text_size(px(if compact { 11.5 } else { 12.5 }))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(palette.muted_ink)
        .hover(move |s| s.border_color(palette.ink).text_color(palette.ink))
        .on_click(on_click)
        .child(label.into())
}

// ---------------------------------------------------------------------------
// Top Stepper Bar
// ---------------------------------------------------------------------------

fn render_top_stepper(
    step: usize,
    theme: ThemeMode,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let theme_label = if theme == ThemeMode::ChalkOnSlate {
        "Chalk on Slate"
    } else {
        "Warm Paper"
    };

    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .px(px(18.0))
        .h(px(50.0))
        .w_full()
        .flex_shrink_0()
        .bg(palette.card)
        .border_b(px(1.0))
        .border_color(palette.card_hairline)
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(9.0))
                .child(mini_cue_brand_mark(palette))
                .child(
                    div()
                        .text_size(px(13.5))
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .child("Aere Cue"),
                ),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(4.0))
                .children((0..STEP_COUNT).map(|idx| {
                    let active = idx == step;
                    let completed = idx < step;
                    let badge_bg = if active {
                        palette.vermilion
                    } else if completed {
                        palette.emerald
                    } else {
                        palette.card_hairline
                    };
                    let badge_fg = if active || completed {
                        palette.on_accent
                    } else {
                        palette.muted_ink
                    };
                    let badge_text = if completed {
                        "ok".to_string()
                    } else {
                        (idx + 1).to_string()
                    };
                    div()
                        .id(SharedString::from(format!("onboarding-step-pill-{idx}")))
                        .cursor_pointer()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .px(px(10.0))
                        .py(px(5.0))
                        .rounded(px(999.0))
                        .bg(if active {
                            palette.surface_muted
                        } else {
                            palette.card
                        })
                        .border(px(1.0))
                        .border_color(if active {
                            palette.subtle_border
                        } else {
                            palette.card
                        })
                        .hover(move |s| s.bg(palette.surface_muted))
                        .on_click(actions.click(move |this, window, cx| {
                            focus_onboarding(this, window, cx);
                            go_to_step(idx, this, cx);
                        }))
                        .child(
                            div()
                                .w(px(18.0))
                                .h(px(18.0))
                                .rounded(px(999.0))
                                .bg(badge_bg)
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_size(px(9.5))
                                .font_weight(FontWeight::BOLD)
                                .text_color(badge_fg)
                                .child(if completed {
                                    div()
                                        .child(icon(Icon::Check, 10.0, badge_fg))
                                        .into_any_element()
                                } else {
                                    div().child(badge_text).into_any_element()
                                }),
                        )
                        .child(
                            div()
                                .text_size(px(11.5))
                                .font_weight(if active {
                                    FontWeight::SEMIBOLD
                                } else {
                                    FontWeight::MEDIUM
                                })
                                .text_color(if active {
                                    palette.ink
                                } else {
                                    palette.muted_ink
                                })
                                .child(STEP_LABELS[idx]),
                        )
                })),
        )
        .child(editorial_ghost_button(
            "onboarding-theme-toggle",
            theme_label,
            true,
            palette,
            actions.click(|this, window, cx| {
                focus_onboarding(this, window, cx);
                this.toggle_theme();
                cx.notify();
            }),
        ))
}

// ---------------------------------------------------------------------------
// Step 1: Meet Cue (Welcome + Notch Peek & Hop)
// ---------------------------------------------------------------------------

fn render_step_welcome(
    elapsed: f32,
    intro_start: f32,
    happy: bool,
    reduce_motion: bool,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let (hop_y, bubble_copy, landed) = intro_hop_state(elapsed - intro_start, reduce_motion);
    let pose = if happy {
        CuePose::Done
    } else if !landed {
        CuePose::Acting
    } else {
        CuePose::Resting
    };
    let phase = if reduce_motion {
        0.0
    } else {
        (elapsed / pose_cycle_seconds(pose)).fract()
    };

    div()
        .relative()
        .flex()
        .flex_col()
        .items_center()
        .justify_between()
        .flex_1()
        .w_full()
        .pb(px(30.0))
        // Stylized MacBook Notch at top center
        .child(
            div()
                .relative()
                .w_full()
                .h(px(44.0))
                .flex()
                .items_start()
                .justify_center()
                .child(
                    div()
                        .w(px(210.0))
                        .h(px(32.0))
                        .bg(rgb(0x0D0D0F))
                        .rounded_b(px(16.0))
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .gap(px(5.0))
                        .child(
                            div()
                                .w(px(8.0))
                                .h(px(8.0))
                                .rounded(px(99.0))
                                .bg(rgb(0x1C2430)),
                        )
                        .child(
                            div()
                                .w(px(48.0))
                                .h(px(2.0))
                                .rounded(px(99.0))
                                .bg(palette.vermilion),
                        ),
                )
                .child(
                    div()
                        .absolute()
                        .top(px(10.0))
                        .right(px(20.0))
                        .child(scribble_button(
                            "onboarding-replay-hop",
                            "Replay hop",
                            palette,
                            false,
                            true,
                            false,
                            false,
                            false,
                            actions.click(|this, window, cx| {
                                focus_onboarding(this, window, cx);
                                ONBOARDING_UI.with(|u| {
                                    let mut ui = u.borrow_mut();
                                    ui.intro_start_at = ui.elapsed_secs;
                                    ui.cue_happy_until = -1.0;
                                });
                                if !this.reduce_motion {
                                    ensure_onboarding_clock(cx);
                                }
                                cx.notify();
                            }),
                        )),
                ),
        )
        // Cue Stage + Speech Bubble
        .child(
            div()
                .relative()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .w(px(520.0))
                .h(px(230.0))
                .child(
                    div()
                        .absolute()
                        .top(px(8.0))
                        .right(px(16.0))
                        .child(speech_bubble(
                            if happy {
                                "Nice to meet you!"
                            } else {
                                bubble_copy
                            },
                            TailDir::BottomLeft,
                            palette,
                        )),
                )
                .child(
                    div()
                        .id("onboarding-welcome-cue")
                        .cursor_pointer()
                        .mt(px(hop_y + 28.0))
                        .on_click(actions.click(|this, window, cx| {
                            focus_onboarding(this, window, cx);
                            ONBOARDING_UI.with(|u| {
                                let mut ui = u.borrow_mut();
                                ui.cue_happy_until = ui.elapsed_secs + 1.3;
                            });
                            if !this.reduce_motion {
                                ensure_onboarding_clock(cx);
                            }
                            cx.notify();
                        }))
                        .child(render_cue_mascot_at_gaze(pose, palette, 134.0, phase, 0.0, 0.0)),
                )
                .child(
                    div()
                        .mt(px(8.0))
                        .w(px(if landed { 84.0 } else { 36.0 }))
                        .h(px(8.0))
                        .rounded(px(99.0))
                        .bg(if palette.is_dark {
                            rgba(0x00000055)
                        } else {
                            rgba(0x1515151F)
                        }),
                ),
        )
        // Hero Editorial Copy + Primary CTA
        .child(
            div()
                .flex()
                .flex_col()
                .items_center()
                .gap(px(12.0))
                .max_w(px(490.0))
                .px(px(24.0))
                .child(serif_title("Meet Cue.", 36.0, palette.ink))
                .child(
                    div()
                        .text_align(TextAlign::Center)
                        .text_size(px(14.5))
                        .line_height(px(21.5))
                        .text_color(palette.muted_ink)
                        .child(
                            "Your hands-free Mac companion that lives in the notch, sees what's on screen, and acts with your own AI.",
                        ),
                )
                .child(
                    div()
                        .pt(px(8.0))
                        .child(editorial_primary_button(
                            "onboarding-start-btn",
                            "Let's set you up",
                            true,
                            false,
                            palette,
                            actions.click(|this, window, cx| {
                                focus_onboarding(this, window, cx);
                                go_to_step(STEP_CONNECT, this, cx);
                            }),
                        )),
                ),
        )
}

// ---------------------------------------------------------------------------
// Step 2: Connect Your Brain (ACP Orbit + Collapsible API / Local Drawer)
// ---------------------------------------------------------------------------

fn render_step_connect(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let reduce_motion = app.reduce_motion;
    let statuses = cached_acp_statuses();
    let installed_count = statuses.iter().filter(|s| s.installed).count();

    let (
        elapsed,
        scan_start,
        orbit_angle,
        hovered,
        connected,
        happy,
        drawer_open,
        drawer_tab,
        key_error,
        saving_key,
        scroll_handle,
    ) = ONBOARDING_UI.with(|u| {
        let ui = u.borrow();
        let conn = ui.connected_provider.or_else(|| {
            if state.provider.is_acp() {
                Some(state.provider)
            } else {
                None
            }
        });
        (
            ui.elapsed_secs,
            ui.scan_start_at,
            ui.orbit_angle,
            ui.hovered_harness,
            conn,
            ui.elapsed_secs < ui.cue_happy_until,
            ui.api_drawer_open,
            ui.drawer_tab,
            ui.key_error.clone(),
            ui.saving_key,
            ui.scroll_handle.clone(),
        )
    });

    let scan_elapsed = (elapsed - scan_start).max(0.0);
    let is_scanning = !reduce_motion && scan_elapsed < SCAN_DURATION_SECS;

    // Compute 4 orbiting harness coordinates
    let harnesses = ModelProvider::ACP_PROVIDERS;
    let positions: Vec<(ModelProvider, f32, f32)> = harnesses
        .iter()
        .enumerate()
        .map(|(idx, &prov)| {
            let (cx, cy) = orbit_harness_center(idx, orbit_angle, reduce_motion);
            (prov, cx, cy)
        })
        .collect();

    // Eye tracking toward hovered or connected harness
    let gaze_target = hovered
        .or(connected)
        .and_then(|target| positions.iter().find(|(p, _, _)| *p == target))
        .map(|(_, x, y)| (*x, *y));
    let (gx, gy) = orbit_eye_gaze(gaze_target);

    let beam_target = connected
        .and_then(|target| positions.iter().find(|(p, _, _)| *p == target))
        .map(|(_, x, y)| (*x, *y));

    let cue_pose = if happy {
        CuePose::Done
    } else if is_scanning {
        CuePose::Thinking
    } else {
        CuePose::Resting
    };
    let cue_phase = if reduce_motion {
        0.0
    } else {
        (elapsed / pose_cycle_seconds(cue_pose)).fract()
    };

    let speech = step2_speech_text(is_scanning, hovered, connected, installed_count);

    // Orbit canvas: dashed ellipse, expanding radar rings during scan, vermilion beam to connected
    let track_color = palette.subtle_border;
    let accent_color = palette.vermilion;
    let orbit_canvas = canvas(
        |_bounds, _window, _cx| {},
        move |bounds, (), window, _cx| {
            let ox = f32::from(bounds.origin.x);
            let oy = f32::from(bounds.origin.y);
            let cx = ox + ORBIT_CX;
            let cy = oy + ORBIT_CY;

            // Dashed elliptical orbit track (36 subtle dashes)
            let dash_count = 36usize;
            let mut track = PathBuilder::fill().with_style(PathStyle::Stroke(StrokeOptions {
                line_width: 1.25,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                miter_limit: 4.0,
            }));
            for i in 0..dash_count {
                let a0 = (i as f32) * (TAU / dash_count as f32);
                let a1 = a0 + (TAU / dash_count as f32) * 0.45;
                track.move_to(point(
                    px(cx + a0.cos() * ORBIT_RX),
                    px(cy + a0.sin() * ORBIT_RY),
                ));
                track.line_to(point(
                    px(cx + a1.cos() * ORBIT_RX),
                    px(cy + a1.sin() * ORBIT_RY),
                ));
            }
            if let Ok(path) = track.build() {
                window.paint_path(path, track_color.opacity(0.65));
            }

            // Live radar scanning pulses
            if is_scanning {
                for ring_i in 0..3 {
                    let p = ((scan_elapsed / 0.9) + (ring_i as f32) * 0.33).fract();
                    let r = 34.0 + p * 185.0;
                    let alpha = (1.0 - p) * 0.65;
                    let mut ring =
                        PathBuilder::fill().with_style(PathStyle::Stroke(StrokeOptions {
                            line_width: 1.8,
                            line_cap: LineCap::Round,
                            line_join: LineJoin::Round,
                            miter_limit: 4.0,
                        }));
                    for s in 0..=48 {
                        let a = (s as f32) * (TAU / 48.0);
                        let pt = point(px(cx + a.cos() * r), px(cy + a.sin() * r * 0.52));
                        if s == 0 {
                            ring.move_to(pt);
                        } else {
                            ring.line_to(pt);
                        }
                    }
                    if let Ok(path) = ring.build() {
                        window.paint_path(path, accent_color.opacity(alpha));
                    }
                }
            }

            // Connection beam from Cue center to connected harness
            if let Some((tx, ty)) = beam_target {
                let mut beam = PathBuilder::fill().with_style(PathStyle::Stroke(StrokeOptions {
                    line_width: 2.2,
                    line_cap: LineCap::Round,
                    line_join: LineJoin::Round,
                    miter_limit: 4.0,
                }));
                beam.move_to(point(px(cx), px(cy)));
                beam.line_to(point(px(ox + tx), px(oy + ty)));
                if let Ok(path) = beam.build() {
                    window.paint_path(path, accent_color.opacity(0.85));
                }
            }
        },
    )
    .absolute()
    .inset_0();

    // Orbit arena with centered Cue + 4 orbiting harness nodes
    let mut arena = div()
        .relative()
        .w(px(ORBIT_ARENA_W))
        .h(px(ORBIT_ARENA_H))
        .flex_shrink_0()
        .child(orbit_canvas)
        .child(
            div()
                .absolute()
                .left(px(ORBIT_CX - 54.0))
                .top(px(ORBIT_CY - 54.0))
                .flex()
                .flex_col()
                .items_center()
                .gap(px(4.0))
                .child(render_cue_mascot_at_gaze(
                    cue_pose, palette, 102.0, cue_phase, gx, gy,
                ))
                .when_some(connected, |d, prov| {
                    d.child(
                        div()
                            .px(px(9.0))
                            .py(px(3.0))
                            .rounded(px(999.0))
                            .bg(palette.emerald_soft)
                            .border(px(1.0))
                            .border_color(palette.emerald)
                            .text_size(px(10.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(palette.emerald)
                            .child(format!("{} ready", acp_harness_label(prov))),
                    )
                }),
        );

    for (prov, hx, hy) in positions {
        let is_selected = connected == Some(prov);
        let is_installed = acp_status_for(&statuses, prov).is_some_and(|s| s.installed);
        let left = (hx - HARNESS_CARD_W * 0.5).clamp(4.0, ORBIT_ARENA_W - HARNESS_CARD_W - 4.0);
        let top = (hy - HARNESS_CARD_H * 0.5).clamp(4.0, ORBIT_ARENA_H - HARNESS_CARD_H - 4.0);
        let hover_actions = actions.clone();

        arena = arena.child(
            div()
                .id(SharedString::from(format!(
                    "onboarding-orbit-{}",
                    acp_harness_label(prov)
                )))
                .absolute()
                .left(px(left))
                .top(px(top))
                .w(px(HARNESS_CARD_W))
                .h(px(HARNESS_CARD_H))
                .px(px(10.0))
                .rounded(px(13.0))
                .bg(palette.card)
                .border(px(if is_selected { 1.75 } else { 1.0 }))
                .border_color(if is_selected {
                    palette.vermilion
                } else {
                    palette.subtle_border
                })
                .shadow(palette.hard_shadow(if is_selected { 3.0 } else { 2.0 }))
                .cursor_pointer()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(9.0))
                .hover(move |s| s.border_color(palette.vermilion))
                .on_hover(move |is_hovered, _window, cx| {
                    let app = hover_actions.app.clone();
                    let hovered_now = *is_hovered;
                    app.update(cx, |_, cx| {
                        ONBOARDING_UI.with(|u| {
                            let mut ui = u.borrow_mut();
                            if hovered_now {
                                ui.hovered_harness = Some(prov);
                            } else if ui.hovered_harness == Some(prov) {
                                ui.hovered_harness = None;
                            }
                        });
                        cx.notify();
                    });
                })
                .on_click(actions.click(move |this, window, cx| {
                    focus_onboarding(this, window, cx);
                    blur_text_targets();
                    this.select_provider(prov);
                    ONBOARDING_UI.with(|u| {
                        let mut ui = u.borrow_mut();
                        ui.connected_provider = Some(prov);
                        ui.cue_happy_until = ui.elapsed_secs + 1.35;
                        ui.key_error = None;
                    });
                    if !this.reduce_motion {
                        ensure_onboarding_clock(cx);
                    }
                    cx.notify();
                }))
                .child(
                    div()
                        .w(px(34.0))
                        .h(px(34.0))
                        .rounded(px(8.0))
                        .bg(if is_selected {
                            palette.vermilion_soft
                        } else {
                            palette.surface_muted
                        })
                        .border(px(1.0))
                        .border_color(if is_selected {
                            palette.vermilion
                        } else {
                            palette.card_hairline
                        })
                        .flex()
                        .items_center()
                        .justify_center()
                        .flex_shrink_0()
                        .child(brand_icon(prov, 20.0, palette)),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .min_w_0()
                        .flex_1()
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(5.0))
                                .child(
                                    div()
                                        .text_size(px(12.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(palette.ink)
                                        .child(acp_harness_label(prov)),
                                )
                                .child(div().w(px(6.0)).h(px(6.0)).rounded(px(99.0)).bg(
                                    if is_installed {
                                        palette.emerald
                                    } else {
                                        palette.ink_faint
                                    },
                                )),
                        )
                        .child(
                            div()
                                .text_size(px(10.0))
                                .text_color(palette.muted_ink)
                                .child(if is_installed {
                                    acp_harness_subtitle(prov)
                                } else {
                                    "Not installed yet"
                                }),
                        ),
                ),
        );
    }

    // Collapsible API key / Local model drawer
    let drawer = render_api_local_drawer(
        app,
        drawer_open,
        drawer_tab,
        key_error.as_deref(),
        saving_key,
        palette,
        actions,
    );

    let has_provider = connected.is_some()
        || api_key_source_for(state.provider, state.api_key_configured) != ApiKeySource::None
        || !state.api_key_input.trim().is_empty();
    let next_label = if saving_key {
        "Saving key..."
    } else if has_provider {
        "Continue to Permissions"
    } else {
        "Skip for now"
    };

    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .w_full()
        .child(
            div()
                .id("onboarding-connect-scroll")
                .flex()
                .flex_col()
                .items_center()
                .flex_1()
                .min_h_0()
                .w_full()
                .overflow_y_scroll()
                .track_scroll(&scroll_handle)
                .px(px(28.0))
                .pt(px(14.0))
                .pb(px(12.0))
                .gap(px(6.0))
                // Header row
                .child(
                    div()
                        .w_full()
                        .flex()
                        .flex_row()
                        .items_start()
                        .justify_between()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(3.0))
                                .child(serif_title("Connect your brain", 22.0, palette.ink))
                                .child(
                                    div()
                                        .text_size(px(12.5))
                                        .text_color(palette.muted_ink)
                                        .child("Cue plugs right into the AI coding agents already on your Mac, with no extra billing."),
                                ),
                        )
                        .child(editorial_ghost_button(
                            "onboarding-rescan-btn",
                            "Re-scan",
                            true,
                            palette,
                            actions.click(|this, window, cx| {
                                focus_onboarding(this, window, cx);
                                this.state.refresh_acp_agents();
                                ONBOARDING_UI.with(|u| {
                                    let mut ui = u.borrow_mut();
                                    ui.acp_cache = None;
                                    ui.scan_start_at = ui.elapsed_secs;
                                });
                                if !this.reduce_motion {
                                    ensure_onboarding_clock(cx);
                                }
                                cx.notify();
                            }),
                        )),
                )
                // Speech bubble cleanly above orbit track (zero overlap!)
                .child(
                    div()
                        .pt(px(2.0))
                        .child(speech_bubble(speech, TailDir::BottomCenter, palette)),
                )
                // Orbit arena
                .child(arena)
                // Collapsible API / Local drawer
                .child(drawer),
        )
        // Pinned Footer
        .child(render_step_footer(
            "onboarding-s2-back",
            "Back",
            actions.click(|this, window, cx| {
                focus_onboarding(this, window, cx);
                go_to_step(STEP_WELCOME, this, cx);
            }),
            "onboarding-s2-next",
            next_label,
            saving_key,
            palette,
            actions.click(|this, window, cx| {
                focus_onboarding(this, window, cx);
                connect_primary(this, cx);
            }),
        ))
}

fn render_api_local_drawer(
    app: &ScribbleApp,
    open: bool,
    tab: DrawerTab,
    key_error: Option<&str>,
    saving_key: bool,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let state = &app.state;
    let active_cloud = if state.provider.is_acp() || state.provider == ModelProvider::LocalOllama {
        ModelProvider::Anthropic
    } else {
        state.provider
    };
    let key_source = api_key_source_for(active_cloud, state.api_key_configured);
    let source_label = api_key_source_label(key_source, cfg!(target_os = "macos"));
    let api_focused = state.focused_input == Some(InputField::SettingsApiKey);
    let api_cursor = ONBOARDING_UI.with(|u| u.borrow().api_key_cursor);

    let toggle_label = if open {
        "Hide API key / Local model options"
    } else {
        "Or use an API key / Local model instead"
    };

    div()
        .w(px(640.0))
        .max_w_full()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(6.0))
        .child(
            div()
                .id("onboarding-api-drawer-toggle")
                .cursor_pointer()
                .px(px(10.0))
                .py(px(4.0))
                .rounded(px(8.0))
                .text_size(px(12.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette.muted_ink)
                .hover(move |s| s.text_color(palette.ink).bg(palette.surface_muted))
                .on_click(actions.click(|this, window, cx| {
                    focus_onboarding(this, window, cx);
                    ONBOARDING_UI.with(|u| {
                        let mut ui = u.borrow_mut();
                        ui.api_drawer_open = !ui.api_drawer_open;
                    });
                    cx.notify();
                }))
                .child(toggle_label),
        )
        .when(open, |wrap| {
            let api_tab_active = tab == DrawerTab::ApiKey;
            let cloud_providers = [
                ModelProvider::Anthropic,
                ModelProvider::OpenAi,
                ModelProvider::OpenRouter,
                ModelProvider::Google,
            ];
            let form_body = if api_tab_active {
                div()
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .w_full()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(div().flex().flex_row().gap(px(5.0)).children(
                                cloud_providers.into_iter().map(|prov| {
                                    let sel = active_cloud == prov;
                                    div()
                                        .id(SharedString::from(format!(
                                            "onboarding-cloud-{}",
                                            acp_harness_label(prov)
                                        )))
                                        .cursor_pointer()
                                        .px(px(9.0))
                                        .py(px(4.0))
                                        .rounded(px(7.0))
                                        .bg(if sel { palette.ink } else { palette.card })
                                        .border(px(1.0))
                                        .border_color(if sel {
                                            palette.ink
                                        } else {
                                            palette.subtle_border
                                        })
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(if sel {
                                            palette.on_ink
                                        } else {
                                            palette.muted_ink
                                        })
                                        .on_click(actions.click(move |this, window, cx| {
                                            focus_onboarding(this, window, cx);
                                            this.select_provider(prov);
                                            ONBOARDING_UI.with(|u| {
                                                let mut ui = u.borrow_mut();
                                                ui.connected_provider = None;
                                                ui.key_error = None;
                                            });
                                            cx.notify();
                                        }))
                                        .child(acp_harness_label(prov))
                                }),
                            ))
                            .when(key_source != ApiKeySource::None, |row| {
                                row.child(
                                    div()
                                        .px(px(8.0))
                                        .py(px(2.5))
                                        .rounded(px(999.0))
                                        .bg(palette.emerald_soft)
                                        .text_size(px(10.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(palette.emerald)
                                        .child(source_label),
                                )
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(8.0))
                            .w_full()
                            .child(
                                div()
                                    .id("onboarding-api-key-input")
                                    .cursor_text()
                                    .flex_1()
                                    .min_w_0()
                                    .h(px(34.0))
                                    .px(px(10.0))
                                    .rounded(px(8.0))
                                    .bg(palette.card)
                                    .border(px(if api_focused { 1.5 } else { 1.0 }))
                                    .border_color(if api_focused {
                                        palette.vermilion
                                    } else {
                                        palette.subtle_border
                                    })
                                    .flex()
                                    .items_center()
                                    .on_click(actions.click(move |this, window, cx| {
                                        blur_text_targets();
                                        focus_onboarding(this, window, cx);
                                        if this.state.provider != active_cloud {
                                            this.select_provider(active_cloud);
                                        }
                                        this.state
                                            .set_focused_input(Some(InputField::SettingsApiKey));
                                        reset_caret_blink();
                                        ensure_caret_blink_timer(cx);
                                        cx.notify();
                                    }))
                                    .child({
                                        let display_key = if state.show_api_key
                                            || state.api_key_input.is_empty()
                                        {
                                            state.api_key_input.clone()
                                        } else {
                                            "•".repeat(state.api_key_input.chars().count().min(48))
                                        };
                                        render_editable_text(
                                            &display_key,
                                            cloud_key_placeholder(active_cloud),
                                            api_focused,
                                            api_cursor,
                                            12.0,
                                            palette,
                                        )
                                        .font_family("Menlo")
                                    }),
                            )
                            .child(editorial_primary_button(
                                "onboarding-api-connect-btn",
                                if saving_key { "Saving..." } else { "Save key" },
                                false,
                                saving_key,
                                palette,
                                actions.click(move |this, window, cx| {
                                    focus_onboarding(this, window, cx);
                                    if this.state.provider != active_cloud {
                                        this.select_provider(active_cloud);
                                    }
                                    connect_primary(this, cx);
                                }),
                            )),
                    )
            } else {
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .w_full()
                    .child(div().flex_1().min_w_0().child(text_field(
                        "onboarding-local-url",
                        TextTarget::OnboardingLocalUrl,
                        "http://127.0.0.1:11434/v1",
                        actions,
                        palette,
                        TextFieldSpec {
                            height: 34.0,
                            px: 10.0,
                            font_size: 12.0,
                            mono: true,
                            width: None,
                            radius: 8.0,
                        },
                    )))
                    .child(div().w(px(160.0)).child(text_field(
                        "onboarding-local-model",
                        TextTarget::OnboardingLocalModel,
                        "qwen3.5:9b",
                        actions,
                        palette,
                        TextFieldSpec {
                            height: 34.0,
                            px: 10.0,
                            font_size: 12.0,
                            mono: true,
                            width: Some(160.0),
                            radius: 8.0,
                        },
                    )))
                    .child(editorial_primary_button(
                        "onboarding-local-connect-btn",
                        "Use Local",
                        false,
                        false,
                        palette,
                        actions.click(|this, window, cx| {
                            focus_onboarding(this, window, cx);
                            this.select_provider(ModelProvider::LocalOllama);
                            connect_primary(this, cx);
                        }),
                    ))
            };

            wrap.child(
                div()
                    .w_full()
                    .p(px(12.0))
                    .rounded(px(12.0))
                    .bg(palette.surface_muted)
                    .border(px(1.0))
                    .border_color(palette.card_hairline)
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .gap(px(6.0))
                            .child(drawer_tab_button(
                                "onboarding-drawer-tab-api",
                                "API Key",
                                api_tab_active,
                                palette,
                                actions.click(|this, window, cx| {
                                    focus_onboarding(this, window, cx);
                                    ONBOARDING_UI.with(|u| {
                                        let mut ui = u.borrow_mut();
                                        ui.drawer_tab = DrawerTab::ApiKey;
                                        ui.key_error = None;
                                    });
                                    cx.notify();
                                }),
                            ))
                            .child(drawer_tab_button(
                                "onboarding-drawer-tab-local",
                                "Local Model (Ollama / MLX)",
                                !api_tab_active,
                                palette,
                                actions.click(|this, window, cx| {
                                    focus_onboarding(this, window, cx);
                                    this.select_provider(ModelProvider::LocalOllama);
                                    ONBOARDING_UI.with(|u| {
                                        let mut ui = u.borrow_mut();
                                        ui.drawer_tab = DrawerTab::LocalModel;
                                        ui.connected_provider = None;
                                        ui.key_error = None;
                                    });
                                    cx.notify();
                                }),
                            )),
                    )
                    .child(form_body)
                    .when_some(key_error, |d, err| {
                        d.child(
                            div()
                                .text_size(px(11.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(palette.vermilion)
                                .child(err.to_string()),
                        )
                    }),
            )
        })
}

fn drawer_tab_button(
    id: &'static str,
    label: &'static str,
    active: bool,
    palette: ScribblePalette,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .cursor_pointer()
        .px(px(10.0))
        .py(px(4.0))
        .rounded(px(7.0))
        .bg(if active { palette.ink } else { palette.card })
        .border(px(1.0))
        .border_color(if active {
            palette.ink
        } else {
            palette.card_hairline
        })
        .text_size(px(11.5))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(if active {
            palette.on_ink
        } else {
            palette.muted_ink
        })
        .on_click(on_click)
        .child(label)
}

fn connect_primary(this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    let (key_error, saving_key, drawer_open, drawer_tab) = ONBOARDING_UI.with(|u| {
        let ui = u.borrow();
        (
            ui.key_error.clone(),
            ui.saving_key,
            ui.api_drawer_open,
            ui.drawer_tab,
        )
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

    if provider == ModelProvider::LocalOllama && drawer_open && drawer_tab == DrawerTab::LocalModel
    {
        let url = text_value(TextTarget::OnboardingLocalUrl);
        let model = text_value(TextTarget::OnboardingLocalModel)
            .trim()
            .to_string();
        if let Some(problem) = local_config_problem(&url, &model) {
            if key_error.is_some() {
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
        this.state.set_focused_input(None);
        go_to_step(STEP_PERMISSIONS, this, cx);
        return;
    }

    let key = sanitize_api_key(&this.state.api_key_input);
    let configured = this.state.provider == provider && this.state.api_key_configured;
    if key.is_empty() {
        this.state.set_focused_input(None);
        go_to_step(STEP_PERMISSIONS, this, cx);
        return;
    }
    if let Some(problem) = api_key_problem(&key) {
        if key_error.is_some() {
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
        this.state.api_key_input.clear();
        this.state.set_focused_input(None);
        go_to_step(STEP_PERMISSIONS, this, cx);
        return;
    }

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
    spawn_key_save_wait(cx, provider, key, generation, configured);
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
            let keep_waiting = this.update(cx, |this, cx| {
                if !this.onboarding_window_open(cx) {
                    ONBOARDING_UI.with(|u| {
                        let mut ui = u.borrow_mut();
                        if ui.key_save_generation == generation {
                            ui.saving_key = false;
                        }
                    });
                    return false;
                }
                let still_current = ONBOARDING_UI.with(|u| {
                    u.borrow().key_save_generation == generation && u.borrow().saving_key
                });
                if !still_current {
                    return false;
                }
                if this.state.provider != provider {
                    ONBOARDING_UI.with(|u| u.borrow_mut().saving_key = false);
                    cx.notify();
                    return false;
                }
                let saved_now = this.state.api_key_configured
                    && (!was_configured || this.state.api_key_status.is_some());
                if saved_now {
                    ONBOARDING_UI.with(|u| {
                        let mut ui = u.borrow_mut();
                        ui.saving_key = false;
                        ui.key_error = None;
                        ui.cue_happy_until = ui.elapsed_secs + 1.2;
                    });
                    go_to_step(STEP_PERMISSIONS, this, cx);
                    return false;
                }
                if let Some(status) = &this.state.api_key_status {
                    let source = api_key_source_for(provider, this.state.api_key_configured);
                    let normalized = normalize_api_key_status_message(provider, status, source);
                    ONBOARDING_UI.with(|u| {
                        let mut ui = u.borrow_mut();
                        ui.saving_key = false;
                        ui.key_error = Some(normalized);
                    });
                    this.state.api_key_input = key.clone();
                    cx.notify();
                    return false;
                }
                true
            });
            if !keep_waiting.unwrap_or(false) {
                return;
            }
        }
        let _ = this.update(cx, |this, cx| {
            let still_current = ONBOARDING_UI
                .with(|u| u.borrow().key_save_generation == generation && u.borrow().saving_key);
            if still_current {
                ONBOARDING_UI.with(|u| {
                    let mut ui = u.borrow_mut();
                    ui.saving_key = false;
                    ui.key_error =
                        Some("Saving the key timed out. Try again or continue anyway.".to_string());
                });
                this.state.api_key_input = key;
                cx.notify();
            }
        });
    })
    .detach();
}

// ---------------------------------------------------------------------------
// Step 3: Guided Permissions with Cue Coach
// ---------------------------------------------------------------------------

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
        PermissionKind::InputMonitoring => {
            this.open_external_url(MACOS_INPUT_MONITORING_SETTINGS_URL.to_string());
        }
    }
    ONBOARDING_UI.with(|u| u.borrow_mut().last_perms = None);
    start_permission_poll(cx);
    cx.notify();
}

#[cfg(not(target_os = "macos"))]
fn grant_permission(kind: PermissionKind, this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    match kind {
        PermissionKind::Microphone => this.state.perm_microphone = true,
        PermissionKind::Accessibility => this.state.perm_accessibility = true,
        PermissionKind::ScreenRecording => this.state.perm_screen_recording = true,
        PermissionKind::InputMonitoring => {}
    }
    ONBOARDING_UI.with(|u| u.borrow_mut().last_perms = None);
    start_permission_poll(cx);
    cx.notify();
}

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
            let step = ONBOARDING_UI.with(|u| u.borrow().step);
            if should_continue_permission_poll(this.onboarding_window_open(cx), step) {
                this.open_external_url(url.to_string());
                cx.notify();
            }
        });
    })
    .detach();
}

fn render_step_permissions(
    app: &ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let perms = permission_snapshot(&app.state);
    let all_granted = all_permissions_granted(&perms);
    let reduce_motion = app.reduce_motion;
    let (active_perm, elapsed) = ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.last_perms = Some(perms);
        (ui.active_perm, ui.elapsed_secs)
    });
    let active_granted = active_perm.is_granted(&perms);
    let spotlight_pulse = if reduce_motion {
        1.0
    } else {
        0.55 + 0.45 * (elapsed * 4.5).sin().abs()
    };
    let coach_pose = if all_granted || active_granted {
        CuePose::Done
    } else {
        CuePose::Confirming
    };
    let coach_phase = if reduce_motion {
        0.0
    } else {
        (elapsed / pose_cycle_seconds(coach_pose)).fract()
    };

    // 4-permission pills row
    let pills_row = div().w_full().flex().flex_row().gap(px(10.0)).children(
        PermissionKind::ALL.into_iter().map(|kind| {
            let granted = kind.is_granted(&perms);
            let active = kind == active_perm;
            div()
                .id(SharedString::from(format!(
                    "onboarding-perm-pill-{}",
                    kind.title()
                )))
                .flex_1()
                .min_w_0()
                .cursor_pointer()
                .px(px(12.0))
                .py(px(10.0))
                .rounded(px(12.0))
                .bg(if granted {
                    palette.emerald_soft
                } else if active {
                    palette.card
                } else {
                    palette.surface_muted
                })
                .border(px(if active { 1.5 } else { 1.0 }))
                .border_color(if granted {
                    palette.emerald
                } else if active {
                    palette.vermilion
                } else {
                    palette.card_hairline
                })
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .on_click(actions.click(move |this, window, cx| {
                    focus_onboarding(this, window, cx);
                    ONBOARDING_UI.with(|u| u.borrow_mut().active_perm = kind);
                    cx.notify();
                }))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .min_w_0()
                        .child(
                            div()
                                .text_size(px(12.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(palette.ink)
                                .child(kind.title()),
                        )
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(palette.muted_ink)
                                .child(kind.short_desc()),
                        ),
                )
                .child(
                    div()
                        .w(px(20.0))
                        .h(px(20.0))
                        .rounded(px(99.0))
                        .flex_shrink_0()
                        .bg(if granted {
                            palette.emerald
                        } else {
                            palette.card
                        })
                        .border(px(1.5))
                        .border_color(if granted {
                            palette.emerald
                        } else if active {
                            palette.vermilion
                        } else {
                            palette.subtle_border
                        })
                        .flex()
                        .items_center()
                        .justify_center()
                        .when(granted, |d| {
                            d.child(icon(Icon::Check, 11.0, palette.on_accent))
                        }),
                )
        }),
    );

    // Stylized System Settings guided preview + Cue Coach overlay
    let preview_area = div()
        .relative()
        .w_full()
        .flex_1()
        .min_h(px(274.0))
        .flex()
        .flex_row()
        .items_center()
        .gap(px(16.0))
        // Left: Stylized macOS System Settings window
        .child(
            div()
                .flex_1()
                .h(px(266.0))
                .rounded(px(14.0))
                .bg(palette.card)
                .border(px(1.0))
                .border_color(palette.subtle_border)
                .shadow(palette.hard_shadow(3.0))
                .overflow_hidden()
                .flex()
                .flex_row()
                // Sidebar
                .child(
                    div()
                        .w(px(154.0))
                        .h_full()
                        .bg(palette.surface_muted)
                        .border_r(px(1.0))
                        .border_color(palette.card_hairline)
                        .p(px(12.0))
                        .flex()
                        .flex_col()
                        .gap(px(5.0))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .gap(px(6.0))
                                .pb(px(8.0))
                                .child(
                                    div()
                                        .w(px(9.0))
                                        .h(px(9.0))
                                        .rounded(px(99.0))
                                        .bg(rgb(0xFF5F57)),
                                )
                                .child(
                                    div()
                                        .w(px(9.0))
                                        .h(px(9.0))
                                        .rounded(px(99.0))
                                        .bg(rgb(0xFEBC2E)),
                                )
                                .child(
                                    div()
                                        .w(px(9.0))
                                        .h(px(9.0))
                                        .rounded(px(99.0))
                                        .bg(rgb(0x28C840)),
                                ),
                        )
                        .child(sidebar_mock_item("General", false, palette))
                        .child(sidebar_mock_item("Appearance", false, palette))
                        .child(sidebar_mock_item("Privacy & Security", true, palette))
                        .child(sidebar_mock_item("Keyboard", false, palette)),
                )
                // Main System Settings pane
                .child(
                    div()
                        .flex_1()
                        .h_full()
                        .p(px(16.0))
                        .flex()
                        .flex_col()
                        .gap(px(10.0))
                        .child(
                            div()
                                .text_size(px(10.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(palette.muted_ink)
                                .child(format!("Privacy & Security > {}", active_perm.title())),
                        )
                        .child(
                            div()
                                .text_size(px(15.0))
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child(active_perm.title()),
                        )
                        .child(
                            div()
                                .text_size(px(11.0))
                                .text_color(palette.muted_ink)
                                .child(active_perm.pane_subtitle()),
                        )
                        // App list with highlighted Aere Cue row + pulsing vermilion spotlight
                        .child(
                            div()
                                .w_full()
                                .rounded(px(10.0))
                                .border(px(1.0))
                                .border_color(palette.card_hairline)
                                .overflow_hidden()
                                .flex()
                                .flex_col()
                                .child(
                                    div()
                                        .id("onboarding-mac-preview-target-row")
                                        .cursor_pointer()
                                        .px(px(12.0))
                                        .py(px(10.0))
                                        .bg(if active_granted {
                                            palette.emerald_soft
                                        } else {
                                            palette.vermilion_soft
                                        })
                                        .border_b(px(1.0))
                                        .border_color(palette.card_hairline)
                                        .flex()
                                        .flex_row()
                                        .items_center()
                                        .justify_between()
                                        .on_click(actions.click(move |this, window, cx| {
                                            focus_onboarding(this, window, cx);
                                            grant_permission(active_perm, this, cx);
                                        }))
                                        .child(
                                            div()
                                                .flex()
                                                .flex_row()
                                                .items_center()
                                                .gap(px(9.0))
                                                .child(mini_cue_brand_mark(palette))
                                                .child(
                                                    div()
                                                        .text_size(px(12.5))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(palette.ink)
                                                        .child("Aere Cue"),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .relative()
                                                .p(px(4.0))
                                                .rounded(px(99.0))
                                                .border(px(if active_granted { 0.0 } else { 2.0 }))
                                                .border_color(
                                                    palette.vermilion.opacity(spotlight_pulse),
                                                )
                                                .child(
                                                    div()
                                                        .w(px(36.0))
                                                        .h(px(20.0))
                                                        .rounded(px(99.0))
                                                        .bg(if active_granted {
                                                            palette.emerald
                                                        } else {
                                                            palette.subtle_border
                                                        })
                                                        .flex()
                                                        .items_center()
                                                        .px(px(2.0))
                                                        .justify_end()
                                                        .when(!active_granted, |d| {
                                                            d.justify_start()
                                                        })
                                                        .child(
                                                            div()
                                                                .w(px(16.0))
                                                                .h(px(16.0))
                                                                .rounded(px(99.0))
                                                                .bg(rgb(0xFFFFFF)),
                                                        ),
                                                ),
                                        ),
                                )
                                .child(
                                    div()
                                        .px(px(12.0))
                                        .py(px(8.0))
                                        .bg(palette.card)
                                        .flex()
                                        .flex_row()
                                        .items_center()
                                        .justify_between()
                                        .child(
                                            div()
                                                .text_size(px(12.0))
                                                .text_color(palette.muted_ink)
                                                .child("Terminal"),
                                        )
                                        .child(
                                            div()
                                                .w(px(32.0))
                                                .h(px(18.0))
                                                .rounded(px(99.0))
                                                .bg(palette.card_hairline),
                                        ),
                                ),
                        ),
                ),
        )
        // Right: Cue Coach floating callout card
        .child(
            div().w(px(258.0)).flex_shrink_0().child(scribble_card(
                palette,
                14.0,
                3.0,
                1.5,
                14.0,
                "onboarding.coach",
                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(10.0))
                            .child(render_cue_mascot_at_gaze(
                                coach_pose,
                                palette,
                                56.0,
                                coach_phase,
                                -0.65,
                                0.0,
                            ))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(2.0))
                                    .child(
                                        div()
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(if all_granted {
                                                palette.emerald
                                            } else {
                                                palette.vermilion
                                            })
                                            .child(if all_granted {
                                                "ALL READY"
                                            } else {
                                                "CUE COACH"
                                            }),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(13.0))
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(palette.ink)
                                            .child(if all_granted {
                                                "Permissions granted!"
                                            } else {
                                                active_perm.title()
                                            }),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .p(px(10.0))
                            .rounded(px(10.0))
                            .bg(palette.surface_muted)
                            .border(px(1.0))
                            .border_color(palette.card_hairline)
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(coach_step_row("1", active_perm.coach_step_one(), palette))
                            .child(coach_step_row(
                                "2",
                                "Toggle the highlighted Aere Cue switch on",
                                palette,
                            )),
                    )
                    .child(editorial_primary_button(
                        "onboarding-open-perm-settings",
                        if active_granted {
                            "Granted"
                        } else {
                            "Open System Settings"
                        },
                        !active_granted,
                        active_granted,
                        palette,
                        actions.click(move |this, window, cx| {
                            focus_onboarding(this, window, cx);
                            grant_permission(active_perm, this, cx);
                        }),
                    )),
            )),
        );

    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .w_full()
        .child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .w_full()
                .px(px(28.0))
                .pt(px(16.0))
                .pb(px(14.0))
                .gap(px(14.0))
                .child(
                    div()
                        .w_full()
                        .flex()
                        .flex_row()
                        .items_start()
                        .justify_between()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(3.0))
                                .child(serif_title("Grant macOS permissions", 22.0, palette.ink))
                                .child(
                                    div()
                                        .text_size(px(12.5))
                                        .text_color(palette.muted_ink)
                                        .child("Cue updates live as soon as you flip each switch in System Settings."),
                                ),
                        )
                        .child(editorial_ghost_button(
                            "onboarding-refresh-perms",
                            "Check again",
                            true,
                            palette,
                            actions.click(|this, window, cx| {
                                focus_onboarding(this, window, cx);
                                this.retry_hotkeys();
                                ONBOARDING_UI.with(|u| u.borrow_mut().last_perms = None);
                                cx.notify();
                            }),
                        )),
                )
                .child(pills_row)
                .child(preview_area),
        )
        .child(render_step_footer(
            "onboarding-s3-back",
            "Back",
            actions.click(|this, window, cx| {
                focus_onboarding(this, window, cx);
                go_to_step(STEP_CONNECT, this, cx);
            }),
            "onboarding-s3-next",
            if all_granted {
                "Continue to Playground"
            } else {
                "Continue anyway"
            },
            false,
            palette,
            actions.click(|this, window, cx| {
                focus_onboarding(this, window, cx);
                go_to_step(STEP_PLAYGROUND, this, cx);
            }),
        ))
}

fn sidebar_mock_item(label: &'static str, selected: bool, palette: ScribblePalette) -> Div {
    div()
        .px(px(8.0))
        .py(px(5.0))
        .rounded(px(6.0))
        .bg(if selected {
            rgb(0x2563EB).into()
        } else {
            palette.surface_muted
        })
        .text_size(px(11.0))
        .font_weight(if selected {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .text_color(if selected {
            rgb(0xFFFFFF).into()
        } else {
            palette.muted_ink
        })
        .child(label)
}

fn coach_step_row(num: &'static str, text: &'static str, palette: ScribblePalette) -> Div {
    div()
        .flex()
        .flex_row()
        .items_start()
        .gap(px(7.0))
        .child(
            div()
                .w(px(16.0))
                .h(px(16.0))
                .rounded(px(99.0))
                .bg(palette.vermilion)
                .flex_shrink_0()
                .flex()
                .items_center()
                .justify_center()
                .text_size(px(9.5))
                .font_weight(FontWeight::BOLD)
                .text_color(palette.on_accent)
                .child(num),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .text_size(px(11.5))
                .line_height(px(15.5))
                .text_color(palette.ink)
                .child(text),
        )
}

// ---------------------------------------------------------------------------
// Step 4: Try Your Notch (Interactive Mini-Desktop Playground)
// ---------------------------------------------------------------------------

fn trigger_playground_demo(
    demo: PlaygroundDemo,
    this: &mut ScribbleApp,
    cx: &mut Context<ScribbleApp>,
) {
    ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.notch_awake = true;
        if this.reduce_motion {
            // Apply final state cleanly without animation when Reduce Motion is on.
            ui.active_demo = None;
            ui.cursor_active = false;
            match demo {
                PlaygroundDemo::Calculate => {
                    ui.calc_expr = "18 x 24 =".to_string();
                    ui.calc_val = "432".to_string();
                }
                PlaygroundDemo::DraftNote => {
                    ui.note_text =
                        "1. Review Q3 roadmap\n2. Ship Aere Cue onboarding\n3. Celebrate with the team"
                            .to_string();
                }
            }
        } else {
            ui.active_demo = Some(demo);
            ui.demo_started_at = ui.elapsed_secs;
            ui.cursor_active = true;
            if demo == PlaygroundDemo::Calculate {
                ui.calc_expr.clear();
                ui.calc_val = "0".to_string();
            } else {
                ui.note_text.clear();
            }
        }
    });
    if !this.reduce_motion {
        ensure_onboarding_clock(cx);
    }
    cx.notify();
}

fn render_step_playground(
    app: &ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let reduce_motion = app.reduce_motion;
    let wake_enabled = app.state.wake_word_enabled;
    let (
        elapsed,
        notch_hovered,
        notch_awake,
        active_demo,
        calc_expr,
        calc_val,
        calc_pressed_key,
        note_text,
        cursor_active,
        cursor_pos,
        cursor_clicking,
        cursor_label,
        happy,
    ) = ONBOARDING_UI.with(|u| {
        let ui = u.borrow();
        (
            ui.elapsed_secs,
            ui.notch_hovered,
            ui.notch_awake,
            ui.active_demo,
            ui.calc_expr.clone(),
            ui.calc_val.clone(),
            ui.calc_pressed_key,
            ui.note_text.clone(),
            ui.cursor_active,
            ui.cursor_pos,
            ui.cursor_clicking,
            ui.cursor_label,
            ui.elapsed_secs < ui.cue_happy_until,
        )
    });

    let notch_expanded = notch_hovered || notch_awake;
    let notch_w = if notch_awake {
        440.0
    } else if notch_hovered {
        340.0
    } else {
        204.0
    };
    let notch_h = if notch_awake {
        76.0
    } else if notch_hovered {
        56.0
    } else {
        34.0
    };
    let notch_pose = if active_demo.is_some() {
        CuePose::Acting
    } else if happy {
        CuePose::Done
    } else if notch_awake {
        CuePose::Listening
    } else {
        CuePose::Resting
    };
    let notch_phase = if reduce_motion {
        0.0
    } else {
        (elapsed / pose_cycle_seconds(notch_pose)).fract()
    };

    let speech = step4_speech_text(notch_awake, active_demo, &calc_val);
    let hover_actions = actions.clone();

    // Simulated macOS menu bar + Seamless Ink Notch
    let menubar = div()
        .relative()
        .w_full()
        .h(px(34.0))
        .bg(palette.card)
        .border_b(px(1.0))
        .border_color(palette.card_hairline)
        .px(px(18.0))
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .child(
            div()
                .flex()
                .flex_row()
                .gap(px(12.0))
                .text_size(px(11.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette.muted_ink)
                .child("Finder")
                .child("File")
                .child("Edit")
                .child("View"),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .gap(px(12.0))
                .text_size(px(11.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette.muted_ink)
                .child("Wi-Fi")
                .child("100%"),
        );

    let notch_overlay = div()
        .id("onboarding-live-notch")
        .cursor_pointer()
        .w(px(notch_w))
        .h(px(notch_h))
        .bg(rgb(0x0D0D0F))
        .rounded_b(px(if notch_expanded { 20.0 } else { 15.0 }))
        .border_x(px(1.0))
        .border_b(px(1.0))
        .border_color(rgba(0xFFFFFF22))
        .px(px(14.0))
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px(12.0))
        .on_hover(move |is_hovered, _window, cx| {
            let app = hover_actions.app.clone();
            let h = *is_hovered;
            app.update(cx, |_, cx| {
                ONBOARDING_UI.with(|u| u.borrow_mut().notch_hovered = h);
                cx.notify();
            });
        })
        .on_click(actions.click(|this, window, cx| {
            focus_onboarding(this, window, cx);
            ONBOARDING_UI.with(|u| {
                let mut ui = u.borrow_mut();
                ui.notch_awake = !ui.notch_awake;
            });
            if !this.reduce_motion {
                ensure_onboarding_clock(cx);
            }
            cx.notify();
        }))
        .when(!notch_expanded, |d| {
            d.flex_col()
                .gap(px(5.0))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .gap(px(9.0))
                        .child(
                            div()
                                .w(px(5.5))
                                .h(px(7.5))
                                .rounded(px(99.0))
                                .bg(rgb(0xF5F2EB)),
                        )
                        .child(
                            div()
                                .w(px(5.5))
                                .h(px(7.5))
                                .rounded(px(99.0))
                                .bg(rgb(0xF5F2EB)),
                        ),
                )
                .child(
                    div()
                        .w(px(52.0))
                        .h(px(2.0))
                        .rounded(px(99.0))
                        .bg(palette.vermilion),
                )
        })
        .when(notch_expanded, |d| {
            let dark_palette = ScribblePalette::for_mode(ThemeMode::ChalkOnSlate);
            d.justify_between()
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(10.0))
                        .child(render_cue_mascot_at_gaze(
                            notch_pose,
                            dark_palette,
                            38.0,
                            notch_phase,
                            0.0,
                            0.25,
                        ))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.0))
                                .child(
                                    div()
                                        .text_size(px(12.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(0xF5F2EB))
                                        .child(if active_demo.is_some() {
                                            "Cue is acting on your desktop..."
                                        } else if notch_awake {
                                            "Cue is awake and listening"
                                        } else {
                                            "Click or press Option+Space to wake Cue"
                                        }),
                                )
                                .when(notch_awake, |col| {
                                    col.child(
                                        div().text_size(px(10.5)).text_color(rgb(0xA6A29A)).child(
                                            "Try \"Calculate 18 x 24\" or \"Draft quick note\"",
                                        ),
                                    )
                                }),
                        ),
                )
                .child(
                    div()
                        .px(px(7.0))
                        .py(px(3.0))
                        .rounded(px(6.0))
                        .bg(rgba(0xFFFFFF18))
                        .text_size(px(10.5))
                        .font_family("Menlo")
                        .text_color(rgb(0xF5F2EB))
                        .child("Opt+Space"),
                )
        });

    // Mini Calculator window
    let calc_keys: [[&'static str; 4]; 3] = [
        ["7", "8", "9", "x"],
        ["4", "5", "6", "+"],
        ["1", "2", "3", "="],
    ];
    let mini_calc = div()
        .w(px(236.0))
        .rounded(px(13.0))
        .bg(palette.card)
        .border(px(1.0))
        .border_color(palette.subtle_border)
        .shadow(palette.hard_shadow(2.5))
        .overflow_hidden()
        .flex()
        .flex_col()
        .child(mini_win_titlebar("Calculator", palette))
        .child(
            div()
                .p(px(10.0))
                .flex()
                .flex_col()
                .gap(px(8.0))
                .child(
                    div()
                        .h(px(42.0))
                        .px(px(10.0))
                        .rounded(px(8.0))
                        .bg(palette.surface_muted)
                        .border(px(1.0))
                        .border_color(palette.card_hairline)
                        .flex()
                        .flex_col()
                        .items_end()
                        .justify_center()
                        .child(
                            div()
                                .text_size(px(9.5))
                                .font_family("Menlo")
                                .text_color(palette.muted_ink)
                                .child(calc_expr),
                        )
                        .child(
                            div()
                                .text_size(px(18.0))
                                .font_family("Menlo")
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child(calc_val),
                        ),
                )
                .children(calc_keys.into_iter().map(|row| {
                    div()
                        .flex()
                        .flex_row()
                        .gap(px(5.0))
                        .children(row.into_iter().map(|k| {
                            let pressed = calc_pressed_key == Some(k);
                            let is_eq = k == "=";
                            div()
                                .id(SharedString::from(format!("onboarding-calc-{k}")))
                                .flex_1()
                                .h(px(26.0))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(if pressed {
                                    palette.vermilion_soft
                                } else if is_eq {
                                    palette.ink
                                } else {
                                    palette.surface_muted
                                })
                                .border(px(1.0))
                                .border_color(if pressed {
                                    palette.vermilion
                                } else if is_eq {
                                    palette.ink
                                } else {
                                    palette.card_hairline
                                })
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_size(px(11.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(if pressed {
                                    palette.vermilion
                                } else if is_eq {
                                    palette.on_ink
                                } else {
                                    palette.ink
                                })
                                .on_click(actions.click(move |this, window, cx| {
                                    focus_onboarding(this, window, cx);
                                    ONBOARDING_UI.with(|u| {
                                        let mut ui = u.borrow_mut();
                                        if k == "=" {
                                            ui.calc_val = "432".to_string();
                                        } else if ui.calc_val == "0" {
                                            ui.calc_val = k.to_string();
                                        } else {
                                            ui.calc_val.push_str(k);
                                        }
                                    });
                                    cx.notify();
                                }))
                                .child(k)
                        }))
                })),
        );

    // Mini Note window
    let mini_note = div()
        .flex_1()
        .min_w_0()
        .rounded(px(13.0))
        .bg(palette.card)
        .border(px(1.0))
        .border_color(palette.subtle_border)
        .shadow(palette.hard_shadow(2.5))
        .overflow_hidden()
        .flex()
        .flex_col()
        .child(mini_win_titlebar("Scratchpad", palette))
        .child(
            div()
                .p(px(12.0))
                .flex()
                .flex_col()
                .gap(px(8.0))
                .flex_1()
                .child(
                    div()
                        .pb(px(6.0))
                        .border_b(px(1.5))
                        .border_color(palette.vermilion)
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(13.5))
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child("Today's Plan"),
                        )
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(palette.muted_ink)
                                .child("Live preview"),
                        ),
                )
                .child(
                    div()
                        .text_size(px(12.5))
                        .line_height(px(20.0))
                        .text_color(palette.ink)
                        .child(note_text),
                ),
        );

    // Command Dock Strip (Option+Space keycaps, 2 clean non-emoji demos, Wake-word toggle)
    let command_strip = div()
        .w_full()
        .px(px(14.0))
        .py(px(10.0))
        .rounded(px(12.0))
        .bg(palette.card)
        .border(px(1.0))
        .border_color(palette.subtle_border)
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(10.0))
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .child(
                    div()
                        .id("onboarding-keycap-trigger")
                        .cursor_pointer()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(4.0))
                        .on_click(actions.click(|this, window, cx| {
                            focus_onboarding(this, window, cx);
                            ONBOARDING_UI.with(|u| {
                                let mut ui = u.borrow_mut();
                                ui.notch_awake = !ui.notch_awake;
                            });
                            cx.notify();
                        }))
                        .child(mech_keycap("Option", palette))
                        .child(mech_keycap("Space", palette)),
                )
                .child(editorial_ghost_button(
                    "onboarding-demo-calc",
                    "Calculate 18 x 24",
                    true,
                    palette,
                    actions.click(|this, window, cx| {
                        focus_onboarding(this, window, cx);
                        trigger_playground_demo(PlaygroundDemo::Calculate, this, cx);
                    }),
                ))
                .child(editorial_ghost_button(
                    "onboarding-demo-note",
                    "Draft quick note",
                    true,
                    palette,
                    actions.click(|this, window, cx| {
                        focus_onboarding(this, window, cx);
                        trigger_playground_demo(PlaygroundDemo::DraftNote, this, cx);
                    }),
                )),
        )
        // Wake-word toggle
        .child(
            div()
                .id("onboarding-wake-toggle")
                .cursor_pointer()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .on_click(actions.click(|this, window, cx| {
                    focus_onboarding(this, window, cx);
                    this.toggle_wake_word();
                    cx.notify();
                }))
                .child(
                    div()
                        .text_size(px(11.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.ink)
                        .child("Wake word (\"Hey Cue\")"),
                )
                .child(toggle_box(
                    "onboarding-wake-box",
                    wake_enabled,
                    palette,
                    actions.click(|this, window, cx| {
                        focus_onboarding(this, window, cx);
                        this.toggle_wake_word();
                        cx.notify();
                    }),
                )),
        );

    // Desktop body with optional Lockstep vermilion AI cursor overlay
    let mut desktop = div()
        .relative()
        .flex_1()
        .w_full()
        .px(px(28.0))
        .pt(px(if notch_awake {
            54.0
        } else if notch_hovered {
            34.0
        } else {
            14.0
        }))
        .pb(px(14.0))
        .flex()
        .flex_col()
        .justify_between()
        .gap(px(12.0))
        .child(div().w_full().flex().justify_center().child(speech_bubble(
            speech,
            TailDir::TopCenter,
            palette,
        )))
        .child(
            div()
                .w_full()
                .flex_1()
                .flex()
                .flex_row()
                .gap(px(18.0))
                .items_stretch()
                .child(mini_calc)
                .child(mini_note),
        )
        .child(command_strip);

    if cursor_active {
        desktop = desktop.child(
            div()
                .absolute()
                .left(px(cursor_pos.0))
                .top(px(cursor_pos.1))
                .flex()
                .flex_row()
                .items_center()
                .gap(px(6.0))
                .child(
                    div()
                        .w(px(16.0))
                        .h(px(16.0))
                        .rounded(px(99.0))
                        .bg(palette.vermilion)
                        .border(px(if cursor_clicking { 3.0 } else { 1.5 }))
                        .border_color(palette.on_accent),
                )
                .child(
                    div()
                        .px(px(9.0))
                        .py(px(4.0))
                        .rounded(px(99.0))
                        .bg(palette.card)
                        .border(px(1.5))
                        .border_color(palette.border)
                        .shadow(palette.hard_shadow(2.0))
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            div()
                                .text_size(px(10.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(palette.ink)
                                .child(cursor_label),
                        ),
                ),
        );
    }

    div()
        .relative()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .w_full()
        .child(
            div()
                .relative()
                .w_full()
                .flex_1()
                .min_h_0()
                .flex()
                .flex_col()
                .child(menubar)
                .child(desktop)
                // Floating Seamless Ink Notch anchored at top center of the mini-desktop
                .child(
                    div()
                        .absolute()
                        .top(px(0.0))
                        .left(px(0.0))
                        .right(px(0.0))
                        .flex()
                        .justify_center()
                        .child(notch_overlay),
                ),
        )
        .child(render_step_footer(
            "onboarding-s4-back",
            "Back",
            actions.click(|this, window, cx| {
                focus_onboarding(this, window, cx);
                go_to_step(STEP_PERMISSIONS, this, cx);
            }),
            "onboarding-finish-btn",
            "Start using Cue",
            false,
            palette,
            actions.click(|this, window, cx| {
                focus_onboarding(this, window, cx);
                done_start(this, cx);
            }),
        ))
}

fn mini_win_titlebar(title: &'static str, palette: ScribblePalette) -> Div {
    div()
        .h(px(26.0))
        .px(px(10.0))
        .bg(palette.surface_muted)
        .border_b(px(1.0))
        .border_color(palette.card_hairline)
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .child(
            div()
                .flex()
                .flex_row()
                .gap(px(4.5))
                .child(
                    div()
                        .w(px(7.0))
                        .h(px(7.0))
                        .rounded(px(99.0))
                        .bg(palette.subtle_border),
                )
                .child(
                    div()
                        .w(px(7.0))
                        .h(px(7.0))
                        .rounded(px(99.0))
                        .bg(palette.subtle_border),
                )
                .child(
                    div()
                        .w(px(7.0))
                        .h(px(7.0))
                        .rounded(px(99.0))
                        .bg(palette.subtle_border),
                ),
        )
        .child(
            div()
                .text_size(px(10.5))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette.muted_ink)
                .child(title),
        )
        .child(div().w(px(24.0)))
}

fn mech_keycap(label: &'static str, palette: ScribblePalette) -> Div {
    div()
        .h(px(27.0))
        .px(px(8.0))
        .rounded(px(6.5))
        .bg(palette.surface_muted)
        .border(px(1.0))
        .border_color(palette.subtle_border)
        .shadow(palette.hard_shadow(1.5))
        .flex()
        .items_center()
        .justify_center()
        .font_family("Menlo")
        .text_size(px(11.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(palette.ink)
        .child(label)
}

#[allow(clippy::too_many_arguments)]
fn render_step_footer(
    back_id: &'static str,
    back_label: &'static str,
    on_back: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
    next_id: &'static str,
    next_label: &'static str,
    next_disabled: bool,
    palette: ScribblePalette,
    on_next: impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static,
) -> Div {
    div()
        .w_full()
        .h(px(60.0))
        .flex_shrink_0()
        .px(px(28.0))
        .bg(palette.card)
        .border_t(px(1.0))
        .border_color(palette.card_hairline)
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .child(editorial_ghost_button(
            back_id, back_label, false, palette, on_back,
        ))
        .child(editorial_primary_button(
            next_id,
            next_label,
            true,
            next_disabled,
            palette,
            on_next,
        ))
}

// ---------------------------------------------------------------------------
// Root Render + Keyboard Handling + Finish Flow
// ---------------------------------------------------------------------------

pub fn render_onboarding_view(app: &ScribbleApp, actions: &AppActions) -> Div {
    let palette = ScribblePalette::for_mode(app.state.settings.theme);
    let (step, elapsed, intro_start, happy, focus_handle) = ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        sync_step_from_state(&mut ui, app.state.onboarding_step);
        (
            ui.step,
            ui.elapsed_secs,
            ui.intro_start_at,
            ui.elapsed_secs < ui.cue_happy_until,
            ui.focus.clone(),
        )
    });

    let body = match step {
        STEP_WELCOME => render_step_welcome(
            elapsed,
            intro_start,
            happy,
            app.reduce_motion,
            palette,
            actions,
        ),
        STEP_CONNECT => render_step_connect(app, palette, actions),
        STEP_PERMISSIONS => render_step_permissions(app, palette, actions),
        _ => render_step_playground(app, palette, actions),
    };

    let mut root = div()
        .id("onboarding-root")
        .relative()
        .w(px(ONBOARDING_CONTENT_WIDTH))
        .max_w_full()
        .h(px(ONBOARDING_CONTENT_HEIGHT))
        .flex()
        .flex_col()
        .bg(palette.paper)
        .overflow_hidden()
        .child(dot_grid(palette))
        .child(render_top_stepper(
            step,
            app.state.settings.theme,
            palette,
            actions,
        ))
        .child(
            div()
                .relative()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .w_full()
                .overflow_hidden()
                .child(body),
        );

    if let Some(handle) = focus_handle {
        let key_actions = actions.clone();
        root = root
            .track_focus(&handle)
            .on_key_down(move |event, window, cx| {
                let app = key_actions.app.clone();
                app.update(cx, |this, cx| {
                    onboarding_key_down(this, event, window, cx);
                });
            });
    }

    div().w_full().flex().justify_center().child(root)
}

fn wake_engine_ready(this: &ScribbleApp) -> bool {
    cue_audio::discover_default_model().is_some()
        || (this.state.provider == ModelProvider::OpenAi && this.state.api_key_configured)
}

fn done_start(this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        ui.step = STEP_PLAYGROUND;
        ui.last_observed_state_step = Some(OnboardingStep::Ready);
        ui.explicit_step = false;
        ui.saving_key = false;
        ui.active_demo = None;
        ui.cursor_active = false;
        ui.key_save_generation = ui.key_save_generation.wrapping_add(1);
    });
    this.state.onboarding_step = OnboardingStep::Ready;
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
    this.pending_hud_placement = true;
    cx.notify();
}

fn trigger_primary(this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    let step = ONBOARDING_UI.with(|u| u.borrow().step);
    match step {
        STEP_WELCOME => go_to_step(STEP_CONNECT, this, cx),
        STEP_CONNECT => connect_primary(this, cx),
        STEP_PERMISSIONS => go_to_step(STEP_PLAYGROUND, this, cx),
        _ => done_start(this, cx),
    }
}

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

    // Step 4 Option+Space toggles the live playground notch
    let step = ONBOARDING_UI.with(|u| u.borrow().step);
    if step == STEP_PLAYGROUND && event.keystroke.modifiers.alt && key == "space" {
        ONBOARDING_UI.with(|u| {
            let mut ui = u.borrow_mut();
            ui.notch_awake = !ui.notch_awake;
        });
        if !this.reduce_motion {
            ensure_onboarding_clock(cx);
        }
        cx.notify();
        cx.stop_propagation();
        return;
    }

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
// Native macOS permission prompts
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
        static _NSConcreteGlobalBlock: BlockClass;
    }

    #[repr(C)]
    struct BlockClass {
        _private: [usize; 8],
    }

    #[repr(C)]
    struct BlockDescriptor {
        reserved: usize,
        size: usize,
        signature: *const c_char,
        _pad: usize,
    }

    #[repr(C)]
    struct BlockLiteral {
        isa: *const c_void,
        flags: i32,
        reserved: i32,
        invoke: unsafe extern "C" fn(*mut c_void, bool),
        descriptor: *const BlockDescriptor,
    }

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
        flags: 0x5000_0000,
        reserved: 0,
        invoke: mic_request_complete,
        descriptor: &MIC_BLOCK_DESCRIPTOR,
    };

    unsafe extern "C" fn mic_request_complete(_block: *mut c_void, _granted: bool) {}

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

    pub fn auth_prompt_visible() -> bool {
        const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: u32 = 1;
        const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
        unsafe {
            let list = CGWindowListCopyWindowInfo(K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY, 0);
            if list.is_null() {
                return false;
            }
            let mut found = false;
            let count = CFArrayGetCount(list);
            let mut buf = [0_i8; 256];
            for idx in 0..count {
                let dict = CFArrayGetValueAtIndex(list, idx);
                if dict.is_null() {
                    continue;
                }
                let owner = CFDictionaryGetValue(dict, kCGWindowOwnerName);
                if owner.is_null() {
                    continue;
                }
                if CFStringGetCString(
                    owner,
                    buf.as_mut_ptr(),
                    buf.len() as isize,
                    K_CF_STRING_ENCODING_UTF8,
                ) && let Ok(name) = CStr::from_ptr(buf.as_ptr()).to_str()
                    && (name == "universalAccessAuthWarn" || name == "UserNotificationCenter")
                {
                    found = true;
                    break;
                }
            }
            CFRelease(list);
            found
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permission_coach_copy_wraps_without_em_or_en_dashes() {
        for kind in PermissionKind::ALL {
            for text in [kind.title(), kind.short_desc(), kind.coach_step_one()] {
                assert!(!text.trim().is_empty());
                assert!(
                    !text.contains('\u{2014}') && !text.contains('\u{2013}'),
                    "permission copy must not contain em or en dashes: {text:?}"
                );
            }
        }
        assert_eq!(
            PermissionKind::InputMonitoring.coach_step_one(),
            "Open Privacy & Security > Input Monitoring"
        );
    }

    #[test]
    fn four_step_navigation_and_state_mapping_work() {
        set_onboarding_step_index(STEP_WELCOME);
        assert_eq!(onboarding_step_index(), STEP_WELCOME);
        assert_eq!(state_step_for(STEP_WELCOME), OnboardingStep::Welcome);

        set_onboarding_step_index(STEP_CONNECT);
        assert_eq!(onboarding_step_index(), STEP_CONNECT);
        assert_eq!(
            state_step_for(STEP_CONNECT),
            OnboardingStep::PermissionsAndApi
        );

        set_onboarding_step_index(STEP_PERMISSIONS);
        assert_eq!(onboarding_step_index(), STEP_PERMISSIONS);
        assert_eq!(
            state_step_for(STEP_PERMISSIONS),
            OnboardingStep::PermissionsAndApi
        );

        set_onboarding_step_index(STEP_PLAYGROUND);
        assert_eq!(onboarding_step_index(), STEP_PLAYGROUND);
        assert_eq!(state_step_for(STEP_PLAYGROUND), OnboardingStep::Ready);

        // Out-of-bounds clamps safely to the last step.
        set_onboarding_step_index(99);
        assert_eq!(onboarding_step_index(), STEP_PLAYGROUND);
    }

    #[test]
    fn intro_hop_timeline_and_reduce_motion_behave_cleanly() {
        let (y_peek, copy_peek, landed_peek) = intro_hop_state(0.1, false);
        assert!(y_peek < -50.0);
        assert!(!landed_peek);
        assert!(copy_peek.contains("Peeking"));

        let (_y_hop, _copy_hop, landed_hop) = intro_hop_state(0.8, false);
        assert!(!landed_hop);

        let (y_land, copy_land, landed) = intro_hop_state(1.5, false);
        assert_eq!(y_land, 0.0);
        assert!(landed);
        assert!(copy_land.contains("Cue"));

        // Reduce motion lands immediately at t = 0.
        let (y_rm, _copy_rm, landed_rm) = intro_hop_state(0.0, true);
        assert_eq!(y_rm, 0.0);
        assert!(landed_rm);
    }

    #[test]
    fn acp_orbit_positions_advance_at_60fps_and_freeze_in_reduce_motion() {
        let p0_a = orbit_harness_center(0, 0.0, false);
        let p0_b = orbit_harness_center(0, 0.8, false);
        assert_ne!(p0_a, p0_b);

        // Reduce Motion keeps all 4 harnesses in a deterministic static ring regardless of angle.
        let rm_a = orbit_harness_center(1, 0.0, true);
        let rm_b = orbit_harness_center(1, 2.3, true);
        assert_eq!(rm_a, rm_b);

        // All 4 harnesses occupy distinct quadrants in the static ring.
        let pts: Vec<(f32, f32)> = (0..4).map(|i| orbit_harness_center(i, 0.0, true)).collect();
        for i in 0..4 {
            for j in (i + 1)..4 {
                let dist = (pts[i].0 - pts[j].0).hypot(pts[i].1 - pts[j].1);
                assert!(dist > 100.0, "harnesses {i} and {j} overlap: dist={dist}");
            }
        }
    }

    #[test]
    fn orbit_eye_gaze_tracks_target_and_clamps_to_unit_square() {
        assert_eq!(orbit_eye_gaze(None), (0.0, 0.0));
        let (gx, gy) = orbit_eye_gaze(Some((ORBIT_CX + ORBIT_RX, ORBIT_CY - ORBIT_RY)));
        assert!((gx - 1.0).abs() < 1e-4);
        assert!((gy + 1.0).abs() < 1e-4);

        let (gx_far, gy_far) = orbit_eye_gaze(Some((9999.0, -9999.0)));
        assert_eq!(gx_far, 1.0);
        assert_eq!(gy_far, -1.0);
    }

    #[test]
    fn api_key_and_local_fallback_validation() {
        assert_eq!(sanitize_api_key(" sk-ant-123 \n"), "sk-ant-123");
        assert!(api_key_problem("").is_none());
        assert!(api_key_problem("short").is_some());
        assert!(api_key_problem("sk-ant-api03-validkey123").is_none());
        assert!(api_key_problem("sk-ant with space").is_some());

        assert!(local_config_problem("http://127.0.0.1:11434/v1", "qwen3.5:9b").is_none());
        assert!(local_config_problem("localhost:11434", "qwen3.5:9b").is_some());
        assert!(local_config_problem("http://127.0.0.1:11434/v1", "   ").is_some());
    }

    #[test]
    fn permission_transitions_and_next_ungranted_selection() {
        let mut perms = PermissionSnapshot::default();
        assert!(!all_permissions_granted(&perms));
        assert_eq!(
            next_ungranted_permission(&perms),
            Some(PermissionKind::Accessibility)
        );

        perms.accessibility = true;
        assert_eq!(
            next_ungranted_permission(&perms),
            Some(PermissionKind::ScreenRecording)
        );

        perms.screen_recording = true;
        assert_eq!(
            next_ungranted_permission(&perms),
            Some(PermissionKind::Microphone)
        );

        perms.microphone = true;
        assert_eq!(
            next_ungranted_permission(&perms),
            Some(PermissionKind::InputMonitoring)
        );

        perms.input_monitoring = true;
        assert!(all_permissions_granted(&perms));
        assert_eq!(next_ungranted_permission(&perms), None);

        assert_eq!(
            microphone_grant_plan(0),
            PermissionGrantPlan::RequestSystemPrompt
        );
        assert_eq!(microphone_grant_plan(2), PermissionGrantPlan::OpenSettings);
        assert_eq!(
            microphone_grant_plan(3),
            PermissionGrantPlan::AlreadyGranted
        );
    }

    #[test]
    fn playground_lockstep_demos_complete_cleanly() {
        let mut ui = OnboardingUi {
            step: STEP_PLAYGROUND,
            active_demo: Some(PlaygroundDemo::Calculate),
            demo_started_at: 0.0,
            ..Default::default()
        };
        for _ in 0..160 {
            advance_onboarding_animation(&mut ui, 0.016);
        }
        assert_eq!(ui.calc_val, "432");
        assert_eq!(ui.active_demo, None);
        assert!(!ui.cursor_active);

        ui.active_demo = Some(PlaygroundDemo::DraftNote);
        ui.demo_started_at = ui.elapsed_secs;
        for _ in 0..160 {
            advance_onboarding_animation(&mut ui, 0.016);
        }
        assert!(ui.note_text.contains("Ship Aere Cue onboarding"));
        assert_eq!(ui.active_demo, None);
    }

    #[test]
    fn onboarding_copy_contains_zero_em_or_en_dashes() {
        let mut samples: Vec<String> = Vec::new();
        for label in STEP_LABELS {
            samples.push(label.to_string());
        }
        for t in [0.1, 0.8, 1.5] {
            samples.push(intro_hop_state(t, false).1.to_string());
        }
        for prov in ModelProvider::ACP_PROVIDERS {
            samples.push(acp_harness_label(prov).to_string());
            samples.push(acp_harness_subtitle(prov).to_string());
            samples.push(step2_speech_text(false, Some(prov), None, 2));
            samples.push(step2_speech_text(false, None, Some(prov), 2));
        }
        samples.push(step2_speech_text(true, None, None, 0));
        samples.push(step2_speech_text(false, None, None, 0));
        for kind in PermissionKind::ALL {
            samples.push(kind.title().to_string());
            samples.push(kind.short_desc().to_string());
            samples.push(kind.pane_subtitle().to_string());
            samples.push(kind.coach_step_one().to_string());
        }
        samples.push(step4_speech_text(false, None, "0").to_string());
        samples.push(step4_speech_text(true, None, "0").to_string());
        samples.push(step4_speech_text(true, Some(PlaygroundDemo::Calculate), "0").to_string());
        samples.push(step4_speech_text(true, Some(PlaygroundDemo::DraftNote), "0").to_string());
        samples.push(step4_speech_text(false, None, "432").to_string());

        for text in samples {
            assert!(
                !text.contains('\u{2014}') && !text.contains('\u{2013}'),
                "Found forbidden em/en dash in onboarding copy: {text:?}"
            );
        }
    }

    #[test]
    fn cue_polarity_matches_active_theme() {
        let light = ScribblePalette::for_mode(ThemeMode::WarmPaper);
        let dark = ScribblePalette::for_mode(ThemeMode::ChalkOnSlate);
        assert!(!light.is_dark);
        assert!(dark.is_dark);
        // Light mode: warm paper card, dark ink eyes.
        assert_ne!(light.card, dark.card);
        assert_ne!(light.ink, dark.ink);
    }

    #[test]
    fn completion_marker_writes_cleanly() {
        let dir =
            std::env::temp_dir().join(format!("cue-onboarding-v2-test-{}", std::process::id()));
        let marker = dir.join("onboarding_completed");
        assert!(write_marker_file(&marker));
        assert_eq!(std::fs::read_to_string(&marker).unwrap(), "completed\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn permission_poll_stops_when_onboarding_window_closes() {
        assert!(should_continue_permission_poll(true, STEP_PERMISSIONS));
        assert!(!should_continue_permission_poll(false, STEP_PERMISSIONS));
        assert!(!should_continue_permission_poll(true, STEP_CONNECT));
        assert!(!should_continue_permission_poll(false, STEP_PLAYGROUND));
    }
}
