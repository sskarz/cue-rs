//! 1:1 Swift-to-GPUI port of `OnboardingWindowController.swift` + `UpdateQuestionView.swift`.
//!
//! Six possible screens (5 when the conditional Updates screen is skipped):
//! 0 **Welcome** (Meet Cue) → 1 **Connect a model** → 2 **Allow permissions**
//! → 3 **Keep Cue up to date** → 4 **Set up your voice** → 5 **You're all set**.
//!
//! Shell: 492×560 fixed content box → horizontal padding 26, top 12, bottom 24 (440×524),
//! 24 pt top progress bar (progress pills cover steps 1–4; absent on Welcome/Done) over the
//! Warm Paper / Chalk on Slate dot-grid canvas. Every step uses the exact Swift copy,
//! typography (New York Bold Italic headers with cursor-red `CueTitleUnderline`, rounded body),
//! `CueScribbleCard` spacing and mascot pose for the step.

use std::cell::RefCell;
use std::time::Duration;

use cue_core::CuePose;
use gpui::{
    Animation, AnimationExt, Context, Div, ElementId, FontWeight, InteractiveElement,
    ParentElement, SharedString, StatefulInteractiveElement, Styled, TextAlign, Window, div,
    prelude::FluentBuilder, px,
};

use crate::app_state::{ModelProvider, OnboardingStep};
use crate::mascot::render_cue_mascot_at;
use crate::settings::{
    Icon, MACOS_ACCESSIBILITY_SETTINGS_URL, MACOS_MICROPHONE_SETTINGS_URL,
    MACOS_SCREEN_RECORDING_SETTINGS_URL, PermissionSnapshot, TextFieldSpec, TextTarget,
    blur_text_targets, dot_grid, icon, launch_at_login_enabled, permission_snapshot,
    scribble_button, scribble_card, serif_title, set_launch_at_login, status_badge, text_field,
    text_value, title_underline, toggle_box,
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
    preview: PreviewStage,
    preview_generation: u64,
    /// Switch shown on the Updates question (Swift `@State isOn = true`).
    updates_automatically: bool,
    /// Persisted preference (`AppState.updatesAutomatically`, false until answered).
    updates_preference_on: bool,
    update_question_asked: bool,
    voice_id_beta: bool,
    download_error: Option<String>,
    last_perms: Option<PermissionSnapshot>,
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
            preview: PreviewStage::Idle,
            preview_generation: 0,
            updates_automatically: true,
            updates_preference_on: false,
            update_question_asked: false,
            voice_id_beta: false,
            download_error: None,
            last_perms: None,
        }
    }
}

impl OnboardingUi {
    fn asks_about_updates(&self) -> bool {
        asks_about_updates_question(self.update_question_asked, self.updates_preference_on)
    }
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
    });
    this.state.onboarding_step = state_step;
    this.state.set_focused_input(None);
    blur_text_targets();
    if step == STEP_PERMISSIONS {
        start_permission_poll(cx);
    }
    cx.notify();
}

/// Re-reads the live macOS permissions once a second while step 2 is showing (Swift `.task(id: step)`).
fn start_permission_poll(cx: &mut Context<ScribbleApp>) {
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
                    cx.notify();
                }
                ONBOARDING_UI.with(|u| u.borrow().step == STEP_PERMISSIONS)
            });
            if !keep_going.unwrap_or(false) {
                break;
            }
        }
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
            format!("Uses {selected_model}. Change models from the Cue menu."),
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

fn permissions_primary_title(all_granted: bool) -> &'static str {
    if all_granted {
        "Continue"
    } else {
        "Continue anyway"
    }
}

fn voice_pack_detail(local_available: bool) -> &'static str {
    if local_available {
        "Installed. Runs on the Apple Neural Engine ($0, offline)."
    } else {
        "Downloads (~630 MB, $0) after setup."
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
    back_step: Option<usize>,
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
            actions.click(move |this, _window, cx| {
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

/// Backed key-entry field for onboarding (38 pt tall, radius 8, mono 12.5).
fn onboarding_key_field(
    app: &ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
    placeholder: &str,
) -> gpui::Stateful<Div> {
    let state = &app.state;
    let is_focused = state.focused_input == Some(crate::app_state::InputField::SettingsApiKey);
    let shown = if state.api_key_input.is_empty() {
        if is_focused {
            "│".to_string()
        } else {
            placeholder.to_string()
        }
    } else if state.show_api_key {
        if is_focused {
            format!("{}│", state.api_key_input)
        } else {
            state.api_key_input.clone()
        }
    } else {
        let masked = "•".repeat(state.api_key_input.chars().count().min(48));
        if is_focused {
            format!("{masked}│")
        } else {
            masked
        }
    };
    let text_color = if state.api_key_input.is_empty() && !is_focused {
        palette.muted_ink
    } else {
        palette.ink
    };
    div()
        .id("onboarding-key-input")
        .cursor_text()
        .flex()
        .flex_row()
        .items_center()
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
        .font_family("Menlo")
        .text_size(px(12.5))
        .line_height(px(36.0))
        .text_color(text_color)
        .on_click(actions.click(|this, _window, cx| {
            blur_text_targets();
            this.state
                .set_focused_input(Some(crate::app_state::InputField::SettingsApiKey));
            cx.notify();
        }))
        .child(shown)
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
    let (step, started_at_welcome, asks_about_updates, preview_stage) = ONBOARDING_UI.with(|u| {
        let mut ui = u.borrow_mut();
        sync_step_from_state(&mut ui, app.state.onboarding_step);
        (
            ui.step,
            ui.started_at_welcome,
            ui.asks_about_updates(),
            ui.preview,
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

    div().w_full().flex().justify_center().child(
        div()
            .relative()
            .w(px(492.0))
            .max_w_full()
            .min_h(px(560.0))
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
                    .px(px(26.0))
                    .pt(px(12.0))
                    .pb(px(24.0))
                    // 24 pt top bar with pill progress (steps 1–4 only)
                    .child(top_bar(step, shows_progress, asks_about_updates, palette))
                    // Current step, clipped to the 440×524 content box
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_h_0()
                            .overflow_hidden()
                            .child(
                                content.with_animation(
                                    fade_id,
                                    Animation::new(Duration::from_millis(180))
                                        .with_easing(gpui::ease_out_quint()),
                                    |this, delta| this.opacity(delta),
                                ),
                            ),
                    ),
            ),
    )
}

fn top_bar(
    step: usize,
    shows_progress: bool,
    asks_about_updates: bool,
    palette: ScribblePalette,
) -> Div {
    let mut bar = div().flex().flex_row().items_center().h(px(20.0)).w_full();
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

    div()
        .flex()
        .flex_col()
        .items_center()
        .flex_1()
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
                .child("Hands-free voice control for your Mac.\nLocal speech, your own API key."),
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
        .child(div().flex_1())
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(10.0))
                .w_full()
                .child(scribble_button(
                    "onboarding-get-started",
                    "Get Started",
                    palette,
                    true,
                    false,
                    false,
                    false,
                    true,
                    actions.click(|this, _window, cx| {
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
                        .on_click(actions.click(|_this, _window, cx| {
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

fn connect_step(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let (provider, key_error) = ONBOARDING_UI.with(|u| {
        let ui = u.borrow();
        (ui.provider, ui.key_error.clone())
    });
    let selected_key_saved = state.provider == provider && state.api_key_configured;
    let showing_saved = selected_key_saved && state.api_key_input.is_empty();
    let local_model = text_value(TextTarget::OnboardingLocalModel);
    let local_ready = provider == ModelProvider::LocalOllama && !local_model.trim().is_empty();
    let trimmed = state.api_key_input.trim();
    let has_key_or_local_ready = selected_key_saved
        || local_ready
        || (provider != ModelProvider::LocalOllama && trimmed.chars().count() >= 6);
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
            let label = match item {
                ModelProvider::OpenRouter => "OpenRouter",
                ModelProvider::Anthropic => "Anthropic",
                ModelProvider::OpenAi => "OpenAI",
                ModelProvider::Google => "Gemini",
                ModelProvider::LocalOllama => "Local",
            };
            div().flex_1().min_w_0().child(scribble_button(
                SharedString::from(format!("onboarding-provider-{label}")),
                label,
                palette,
                selected,
                true,
                selected,
                false,
                true,
                actions.click(move |this, _window, cx| {
                    blur_text_targets();
                    this.state.api_key_input.clear();
                    this.select_provider(item);
                    ONBOARDING_UI.with(|u| {
                        let mut ui = u.borrow_mut();
                        ui.provider = item;
                        ui.key_error = None;
                    });
                    cx.notify();
                }),
            ))
        }));

    // Provider card
    let card = if provider == ModelProvider::LocalOllama {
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
        let provider_label = match provider {
            ModelProvider::OpenRouter => "OpenRouter",
            ModelProvider::Anthropic => "Anthropic",
            ModelProvider::OpenAi => "OpenAI",
            ModelProvider::Google => "Gemini",
            ModelProvider::LocalOllama => "Local",
        };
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
                        .child("Saved in macOS Keychain"),
                )
        } else {
            div().child(onboarding_key_field(app, palette, actions, placeholder))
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

    let mut column = div()
        .flex()
        .flex_col()
        .flex_1()
        .w_full()
        .child(div().pt(px(14.0)).w_full().child(step_header(
            "Connect a model",
            "Tuned best for Claude Haiku 5.5. Local models are experimental.",
            CuePose::Listening,
            "onboarding.model",
            palette,
        )))
        .child(strip)
        .child(card);

    if let Some(error) = key_error.as_deref() {
        column = column.child(
            div()
                .pt(px(8.0))
                .text_size(px(12.0))
                .line_height(px(16.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette.amber)
                .child(error.to_string()),
        );
    }

    // Lock footer: stored in macOS Keychain
    column = column.child(div().flex_1()).child(
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(6.0))
            .pb(px(12.0))
            .pt(px(8.0))
            .child(icon(Icon::Lock, 11.0, palette.muted_ink))
            .child(
                div()
                    .text_size(px(11.0))
                    .text_color(palette.muted_ink)
                    .child("Stored in macOS Keychain. Sent only to your chosen provider."),
            ),
    );

    let primary_title = connect_primary_title(has_key_or_local_ready, rejected_same);
    let primary_highlighted = has_key_or_local_ready || rejected_same;
    column.child(footer_nav(
        palette,
        actions,
        Some(STEP_WELCOME),
        false,
        primary_title,
        primary_highlighted,
        false,
        move |this, _window, cx| {
            let provider = ONBOARDING_UI.with(|u| u.borrow().provider);
            blur_text_targets();
            if provider != ModelProvider::LocalOllama {
                let key = this.state.api_key_input.trim().to_string();
                if !key.is_empty() && !this.state.api_key_configured {
                    this.save_api_key();
                }
            }
            this.state.set_focused_input(None);
            go_to_step(STEP_PERMISSIONS, this, cx);
        },
    ))
}

// ---------------------------------------------------------------------------
// Step 2 — Allow permissions
// ---------------------------------------------------------------------------

fn all_permissions_granted(perms: &PermissionSnapshot) -> bool {
    perms.microphone && perms.accessibility && perms.screen_recording
}

#[allow(clippy::too_many_arguments)]
fn permission_card(
    icon_kind: Icon,
    title: &str,
    detail: &str,
    granted: bool,
    id: &'static str,
    pane_url: &'static str,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let tile_tint = if granted {
        palette.vermilion
    } else {
        palette.ink
    };
    let trailing = if granted {
        check_circle(palette, 18.0)
    } else {
        let url = pane_url.to_string();
        scribble_button(
            SharedString::from(format!("onboarding-allow-{id}")),
            "Allow",
            palette,
            false,
            true,
            false,
            false,
            false,
            actions.click(move |this, _window, _cx| {
                this.open_external_url(url.clone());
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

fn permissions_step(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let perms = permission_snapshot(&app.state);
    let all_granted = all_permissions_granted(&perms);
    ONBOARDING_UI.with(|u| u.borrow_mut().last_perms = Some(perms));

    div()
        .flex()
        .flex_col()
        .flex_1()
        .w_full()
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
                    MACOS_MICROPHONE_SETTINGS_URL,
                    palette,
                    actions,
                ))
                .child(permission_card(
                    Icon::Hand,
                    "Control your Mac",
                    "Lets Cue click and type for you. macOS calls this System & App Protection Override and shows five strong warnings. Every app that needs it gets them.",
                    perms.accessibility,
                    "accessibility",
                    MACOS_ACCESSIBILITY_SETTINGS_URL,
                    palette,
                    actions,
                ))
                .child(permission_card(
                    Icon::Screen,
                    "Screen Recording",
                    "View your screen only when a task needs it",
                    perms.screen_recording,
                    "screen-recording",
                    MACOS_SCREEN_RECORDING_SETTINGS_URL,
                    palette,
                    actions,
                )),
        )
        .child(div().flex_1())
        // Privacy footer
        .child(
            div()
                .flex()
                .flex_row()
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
                ),
        )
        .child(footer_nav(
            palette,
            actions,
            Some(STEP_CONNECT),
            false,
            permissions_primary_title(all_granted),
            all_granted,
            false,
            |this, _window, cx| {
                // Swift asks the conditional Updates question once while it is still open;
                // otherwise it goes straight to the Voice step. Default first-run asks it,
                // so Welcome → Connect → Permissions → Updates → Voice never skips a screen.
                let ask = ONBOARDING_UI.with(|u| u.borrow().asks_about_updates());
                go_to_step(next_step(STEP_PERMISSIONS, ask), this, cx);
            },
        ))
}

// ---------------------------------------------------------------------------
// Step 3 — Keep Cue up to date (UpdateQuestionView)
// ---------------------------------------------------------------------------

fn updates_step(palette: ScribblePalette, actions: &AppActions) -> Div {
    let updates_auto = ONBOARDING_UI.with(|u| u.borrow().updates_automatically);
    div()
        .flex()
        .flex_col()
        .items_center()
        .flex_1()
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
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(12.0))
                .w_full()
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
                            actions.click(|_this, _window, _cx| {
                                ONBOARDING_UI.with(|u| {
                                    let mut ui = u.borrow_mut();
                                    ui.updates_automatically = !ui.updates_automatically;
                                });
                            }),
                        )),
                ))
                .child(scribble_button(
                    "update-continue",
                    "Continue",
                    palette,
                    true,
                    false,
                    false,
                    false,
                    true,
                    actions.click(|this, _window, cx| {
                        ONBOARDING_UI.with(|u| {
                            let mut ui = u.borrow_mut();
                            ui.update_question_asked = true;
                            ui.updates_preference_on = ui.updates_automatically;
                        });
                        go_to_step(next_step(STEP_UPDATES, false), this, cx);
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

/// Returns `true` when any root holds a cached Parakeet v2 CoreML voice pack
/// (`parakeet-tdt-0.6b-v2`, as downloaded by Swift Cue via FluidAudio).
fn voice_pack_installed_in(roots: &[std::path::PathBuf]) -> bool {
    for root in roots {
        let Ok(entries) = std::fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_lowercase();
            if !(name.contains("parakeet") && (name.contains("v2") || name.contains("0.6b"))) {
                continue;
            }
            let path = entry.path();
            if path.is_file() {
                return true;
            }
            if let Ok(inner) = std::fs::read_dir(&path) {
                for item in inner.flatten() {
                    let item_name = item.file_name().to_string_lossy().to_lowercase();
                    if item_name.ends_with(".mlmodelc")
                        || item_name.ends_with(".mlpackage")
                        || item_name == "config.json"
                        || item_name.ends_with(".safetensors")
                        || item_name.ends_with(".bin")
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Probes the local voice-pack locations Swift Cue uses (`FluidAudio/Models`,
/// `Aere Cue/models`, Hugging Face caches) for an installed Parakeet v2 pack.
fn parakeet_voice_pack_installed(models_dir: Option<&str>) -> bool {
    let mut roots: Vec<std::path::PathBuf> = Vec::new();
    if let Some(dir) = models_dir.filter(|d| !d.is_empty()) {
        roots.push(std::path::PathBuf::from(dir));
    }
    if let Some(home) = std::env::var_os("HOME") {
        let home = std::path::PathBuf::from(home);
        roots.push(home.join("Library/Application Support/FluidAudio/Models"));
        roots.push(home.join("Library/Application Support/Aere Cue/models"));
        roots.push(home.join("Library/Caches/FluidAudio/Models"));
        roots.push(home.join("Documents/huggingface"));
        roots.push(home.join(".cache/huggingface/hub"));
    }
    voice_pack_installed_in(&roots)
}

fn voice_step(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let (voice_id_beta, download_error) = ONBOARDING_UI.with(|u| {
        let ui = u.borrow();
        (ui.voice_id_beta, ui.download_error.clone())
    });
    let launch_at_login = launch_at_login_enabled();
    // Swift `OnboardingWindowController.needsVoicePack` checks whether the Parakeet v2
    // CoreML voice pack is on disk; detect it the same way instead of falling back to
    // "Downloads (~630 MB, $0) after setup." on machines where Voice is already installed.
    let local_stt = state.stt_status.local_available
        || parakeet_voice_pack_installed(state.stt_status.models_dir.as_deref());

    // 1. Voice pack card
    let pack_trailing = if local_stt {
        check_circle(palette, 18.0)
    } else {
        status_badge("~630 MB", None, palette.muted_ink, palette)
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
                            .child("Voice pack (Parakeet v2)"),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .line_height(px(15.5))
                            .text_color(palette.muted_ink)
                            .child(voice_pack_detail(local_stt)),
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
                actions.click(move |this, _window, _cx| {
                    this.state.wake_word = choice.to_string();
                    this.persist_config();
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
            |_this, _window, _cx| {
                let next = !launch_at_login_enabled();
                set_launch_at_login(next);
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
                |_this, _window, _cx| {
                    ONBOARDING_UI.with(|u| {
                        let mut ui = u.borrow_mut();
                        ui.voice_id_beta = !ui.voice_id_beta;
                    });
                },
            )),
    );

    let mut column = div()
        .flex()
        .flex_col()
        .flex_1()
        .w_full()
        .child(
            div().w_full().pt(px(12.0)).child(step_header(
                "Set up your voice",
                "Cue uses a one-time offline voice pack (Silero VAD + Parakeet, $0) for fast, accurate speech.",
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
                .min_h_0()
                .overflow_y_scroll()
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
        Some(STEP_PERMISSIONS),
        false,
        "Finish Setup",
        true,
        false,
        |this, _window, cx| {
            ONBOARDING_UI.with(|u| {
                let mut ui = u.borrow_mut();
                ui.download_error = None;
            });
            go_to_step(STEP_DONE, this, cx);
        },
    ))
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
    let mut column = div()
        .flex()
        .flex_col()
        .items_center()
        .flex_1()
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
        )
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(7.0))
                .w_full()
                .pt(px(10.0))
                .children(tips.iter().map(|tip| tip_row(tip, palette))),
        )
        .child(div().min_h(px(8.0)).flex_1());
    column = column.child(scribble_button(
        "onboarding-done-start",
        "Start Using Cue",
        palette,
        true,
        false,
        false,
        false,
        true,
        actions.click(|this, _window, cx| {
            ONBOARDING_UI.with(|u| {
                let mut ui = u.borrow_mut();
                ui.step = STEP_DONE;
                ui.last_observed_state_step = Some(OnboardingStep::Ready);
                ui.explicit_step = false;
                ui.preview = PreviewStage::Idle;
            });
            this.state.onboarding_step = OnboardingStep::Ready;
            this.skip_onboarding(cx);
        }),
    ));
    column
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
    fn voice_pack_detection_finds_parakeet_v2_bundle() {
        let base =
            std::env::temp_dir().join(format!("cue-onboarding-voice-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let empty = base.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(!voice_pack_installed_in(std::slice::from_ref(&empty)));
        let pack = base.join("parakeet-tdt-0.6b-v2");
        std::fs::create_dir_all(pack.join("Encoder.mlmodelc")).unwrap();
        std::fs::write(pack.join("config.json"), b"{}").unwrap();
        assert!(voice_pack_installed_in(std::slice::from_ref(&base)));
        let _ = std::fs::remove_dir_all(&base);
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
            "Installed. Runs on the Apple Neural Engine ($0, offline)."
        );
        assert!(voice_pack_detail(false).contains("630 MB, $0"));
        assert!(!voice_pack_detail(false).contains("You can finish setup now"));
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
}
