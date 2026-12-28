//! **Seamless Ink Notch HUD** — 1:1 GPUI port of Swift `StatusPillController.swift`
//! (Concept A, commit 3fe9749) plus `HUDOverlayController`'s reply card.
//!
//! Production (`cue-gpui` without `--dev`):
//! - The top bar is ONE unified morphing shell docked under the hardware notch: hardware-black /
//!   `seamlessSlate` (`#141413`) fill, **top corners 0**, smooth **bottom corners 15**, and an
//!   **open-top U-shaped** Scribble border on the sides + bottom only (`1.5 pt`, `#F2F0E8 @ 0.36`
//!   normally, cursor-red `#FF6B6B` for open mic / error, warning `#FFA94D` while paused). No
//!   card chrome, no outer margin box, no blurred shadow, no checker shadow.
//! - Exactly the Swift rows, nothing else:
//!   - **Ready** (idle / open-mic): `264 × 40`, `CueMark` 30 at leading inset 5, “Ask Cue
//!     anything…”, the `⌥ Space` keycap capsule, trailing 10.
//!   - **Typing / Steering**: `456 × 48`, leading inset 9, trailing 10, spacing 10, `CueMark` 30
//!     (confirming / acting while steering), plain inline field 13.5 medium, 28×28 mic circle,
//!     28×28 send-arrow circle (disabled `inkFaint` fill while empty).
//!   - **Working** (listening / thinking / acting / confirming / error / paused): `264 × 40`
//!     (paused `344 × 40`), leading inset 5, trailing 5.5, spacing 8, `CueMark` 30 with the
//!     canonical pose, concise 12.5 semibold status title (“Listening”, “Thinking”, “Working”,
//!     “Waiting for you”, trimmed error label…), live caption while listening, Resume capsule
//!     when paused, a subtle Pause circle during active tasks, and the 20×20 Stop circle
//!     (or the error dismiss circle).
//!   - **Undo chip**: `264 × 40`, `CueMark` 24 happy, “↩ Undo · <summary>”.
//! - **Reply overlay** (`TypewriterReplyCardView`): `CueScribbleCard` radius 12, shadow +4,
//!   border 1.75, padding 10 (compact single line ≤ 44 chars) or 12, width 264, `CueMark` 26/30
//!   + 13.5 medium ink text with 2.5 line spacing, 10 pt below the bar, hidden while a
//!     confirmation is pending.
//! - **Confirm Card** attaches 6 pt underneath the bar (`HUD_CARD_GAP = 6`).
//! - **Confirmation-gated live mode** (`live_dangerously`): only a whisper-quiet cursor-red
//!   dot (5.5 pt inside an 11 pt soft halo) — never a debug pill or border skin.
//!
//! Developer harness (`cue-gpui --dev`): the same 1:1 HUD surface previewed on paper, followed by
//! compact pose-preview and SafetyGate demo controls. Logs live only in Settings → Activity.

use cue_core::{CuePose, ThemeMode};
use gpui::{
    AnyElement, App, Bounds, Div, FontWeight, Hsla, InteractiveElement, IntoElement, LineCap,
    LineJoin, ParentElement, PathStyle, Pixels, Point, SharedString, Stateful,
    StatefulInteractiveElement, StrokeOptions, Styled, Window, canvas, div, point,
    prelude::FluentBuilder, px, rgb,
};

use crate::app_state::{CueAppState, DemoAction, InputField};
use crate::confirm_card::{
    WobblyRect, attached_confirm_card_height, render_attached_confirm_card,
    render_cue_mark_clocked, scribble_surface, wobbly_outline_canvas,
};
use crate::theme::{ScribbleMetrics, ScribblePalette, scribble_seed};
use crate::{AppActions, ScribbleApp};

// ---------------------------------------------------------------------------
// Public geometry contract (also consumed by `main.rs` window sizing + tests)
// ---------------------------------------------------------------------------

/// Hardware notch width on the built-in MacBook display at 1728 pt logical width
/// (`NSScreen.frame.width - auxiliaryTopLeftArea.width - auxiliaryTopRightArea.width`).
/// Swift `fullBarWidth` uses the notch width itself for Ready / Working bars tucked into it.
pub const HUD_NOTCH_W: f32 = 185.0;
/// Hardware notch height (`NSScreen.safeAreaInsets.top`).
pub const HUD_NOTCH_H: f32 = 32.0;
/// Resting / working notch-docked bar width (Swift `fullBarWidth(... isNotchWide: true)`).
pub const HUD_COLLAPSED_W: f32 = HUD_NOTCH_W;
/// Expanded HUD canvas width — Swift `NotchBarLayout.barWidth = 456` (typing bar width).
pub const HUD_EXPANDED_W: f32 = 456.0;
/// Collapsed docked surface height: hardware notch (32) + 40 pt content row below it.
pub const HUD_COLLAPSED_H: f32 = HUD_NOTCH_H + HUD_ROW_H;
/// Expanded surface height: bar + reply overlay (Swift reply card max 360, capped here to fit
/// the ambient window contract; `main.rs` requires expanded > collapsed + 150).
pub const HUD_EXPANDED_H: f32 = 224.0;
/// Horizontal transparent margin inside the ambient window so shadows are never clipped.
pub const HUD_SHADOW_PAD_X: f32 = 20.0;
/// Vertical transparent margin below the ambient surface.
pub const HUD_SHADOW_PAD_BOTTOM: f32 = 22.0;
/// Gap between the HUD bar and an attached Confirm Card — Swift host VStack spacing = 6.
pub const HUD_CARD_GAP: f32 = 6.0;
/// Gap between the HUD bar and a reply overlay card — Swift `barAnchoredReplyCenter` gap = 10.
pub const HUD_REPLY_GAP: f32 = 10.0;

/// Swift `NotchBarLayout.barWidth` — the typing / steering row width.
pub const HUD_TYPING_W: f32 = 456.0;
/// Swift paused working-row width.
pub const HUD_PAUSED_W: f32 = 344.0;
/// Docked full-row height (ready / working / undo).
pub const HUD_ROW_H: f32 = 40.0;
/// Typing / steering row height.
pub const HUD_TYPING_ROW_H: f32 = 48.0;
/// Smooth bottom corner radius of the notch-docked shell (`expandedNotchCornerRadius = 15`).
pub const HUD_NOTCH_BOTTOM_RADIUS: f32 = 15.0;
/// Open-top U border width (`NotchBarLayout.notchExpandedStrokeWidth = 1.5`).
pub const HUD_NOTCH_STROKE_W: f32 = 1.5;
/// Swipe/hover wobble of the docked border.
pub const HUD_NOTCH_WOBBLE: f32 = 0.35;
/// Main HUD mark size in full rows (Swift `UnifiedTopBarView.markSize = 30`).
pub const HUD_MARK_SIZE: f32 = 30.0;
/// Reply card width (`TypewriterReplyCardView` outer container width = 264).
pub const HUD_REPLY_W: f32 = 264.0;

/// Top inset inside the ambient window. The notch-docked bar hangs flush from the very top
/// of the macOS screen (Swift Concept A), so there is no gap above it on macOS.
pub fn hud_top_inset() -> f32 {
    if cfg!(target_os = "macos") { 0.0 } else { 16.0 }
}

/// The notch-docked HUD always uses the Chalk-on-Slate (dark) shell tokens so it melts into the
/// physical black notch in both system appearances (`usesDarkShellTokens = isDark || isNotchDocked`).
fn hud_shell_palette() -> ScribblePalette {
    ScribblePalette::for_mode(ThemeMode::ChalkOnSlate)
}

// ---------------------------------------------------------------------------
// State resolver — adapted 1:1 from `UnifiedBarDisplayMode` / `resolvedStatusTitle`
// ---------------------------------------------------------------------------

/// The five unified bar rows (`UnifiedBarDisplayMode`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HudMode {
    Ready { open_mic: bool },
    Typing { steering: bool },
    Working,
    UndoChip { summary: String },
}

/// Swift `resolvedStatusTitle` error label: trimmed status text, max 24 chars, fallback `Error`.
fn error_label(state: &CueAppState) -> Option<String> {
    let pose = state.settings.pose;
    // A voice pipeline failure only tints the resting (sleeping) bar; it must never hijack a
    // confirming / working / done state (`isErrorState = errorLabel != nil && phase is error|sleeping`).
    if pose == CuePose::Resting
        && state.voice_error.is_some()
        && !state.voice_ptt_active
        && !state.task_running
        && state.pending_guard.is_none()
    {
        return Some("Voice unavailable".to_string());
    }
    if pose == CuePose::Error {
        let trimmed = state.status_message.trim();
        if trimmed.is_empty() || trimmed == CuePose::Error.status_line() {
            return Some("Error".to_string());
        }
        if trimmed.to_uppercase().starts_with("HARD BLOCKED") {
            return Some("Blocked".to_string());
        }
        let label: String = trimmed.chars().take(24).collect();
        let label = label.trim();
        return Some(if label.is_empty() {
            "Error".to_string()
        } else {
            label.to_string()
        });
    }
    None
}

/// Swift `allowedActingLabels`.
const ALLOWED_ACTING_LABELS: [&str; 12] = [
    "Opening",
    "Closing",
    "Clicking",
    "Typing",
    "Scrolling",
    "Searching",
    "Reading",
    "Waiting",
    "Working",
    "Noted",
    "Loaded",
    "Paused",
];

/// Swift `sanitizedPillTarget`: trim, length 2…=24, only letters / numbers / space / dot / hyphen.
fn sanitized_target(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let count = trimmed.chars().count();
    if !(2..=24).contains(&count) {
        return None;
    }
    let valid = trimmed
        .chars()
        .all(|ch| ch.is_alphanumeric() || ch == ' ' || ch == '.' || ch == '-' || ch == '_');
    valid.then(|| trimmed.to_string())
}

/// Acting-row title: an allowed live status label (with a sanitized target for Opening / Loaded),
/// otherwise `Working`.
fn acting_status_title(live_status: &str) -> String {
    let text = live_status.trim();
    if let Some((verb, rest)) = text.split_once(' ')
        && matches!(verb, "Opening" | "Loaded")
        && let Some(target) = sanitized_target(rest)
    {
        return format!("{verb} {target}");
    }
    if ALLOWED_ACTING_LABELS.contains(&text) {
        return text.to_string();
    }
    "Working".to_string()
}

/// Concise working-row title (`resolvedStatusTitle` vocabulary, transcription-free).
fn resolved_status_title(state: &CueAppState) -> String {
    let pose = state.settings.pose;
    if let Some(label) = error_label(state)
        && (pose == CuePose::Error || pose == CuePose::Resting)
    {
        return label;
    }
    if state.voice_ptt_active && matches!(pose, CuePose::Thinking | CuePose::Acting) {
        return "Listening".to_string();
    }
    match pose {
        CuePose::Listening => "Listening".to_string(),
        CuePose::Thinking => "Thinking".to_string(),
        CuePose::Acting => acting_status_title(&state.status_message),
        CuePose::Confirming => "Waiting for you".to_string(),
        CuePose::Error => error_label(state).unwrap_or_else(|| "Error".to_string()),
        CuePose::Paused => "Paused".to_string(),
        CuePose::Done => "Done".to_string(),
        CuePose::Resting => {
            if state.pending_guard.is_some() {
                "Waiting for you".to_string()
            } else if state.task_running {
                acting_status_title(&state.status_message)
            } else {
                "Working".to_string()
            }
        }
    }
}

/// True while the bar owns the working row (listening / thinking / acting / confirming / error /
/// paused / pending confirmation / active task).
fn is_working_state(state: &CueAppState) -> bool {
    let pose = state.settings.pose;
    state.task_running
        || state.voice_ptt_active
        || state.pending_guard.is_some()
        || error_label(state).is_some()
        || !matches!(pose, CuePose::Resting | CuePose::Done)
}

/// Last-task undo summary shown in the Undo chip (only for task/action history entries, never for
/// plain pose previews or denials).
fn undo_summary(state: &CueAppState) -> Option<String> {
    if state.pending_guard.is_some()
        || state.task_running
        || state.voice_ptt_active
        || error_label(state).is_some()
        || state.settings.pose != CuePose::Resting
    {
        return None;
    }
    let last = state.history.last()?;
    let d = last.description.as_str();
    if d.starts_with("Pose changed to ") || d.starts_with("Denied ") {
        return None;
    }
    Some(d.to_string())
}

/// Reply overlay text (`TypewriterReplyCardView`): the finished answer, hidden while working,
/// listening, erroring, or while a confirmation is pending.
fn reply_text(state: &CueAppState) -> Option<String> {
    if state.pending_guard.is_some()
        || state.task_running
        || state.voice_ptt_active
        || error_label(state).is_some()
    {
        return None;
    }
    let msg = state.status_message.trim();
    if msg.is_empty() {
        return None;
    }
    let idle_message = msg == "Ready when you are"
        || msg == "All set!"
        || msg.starts_with("Ready —")
        || msg.starts_with("Stopped.")
        || msg.starts_with("Type a task")
        || msg.starts_with("Listening")
        || msg.starts_with("Resumed");
    if idle_message {
        return None;
    }
    if state.settings.pose == CuePose::Done {
        Some(msg.to_string())
    } else {
        None
    }
}

/// Whether the ambient HUD surface is in its expanded (reply-overlay sized) form: either opened
/// by click / hotkey / typing / working, or showing a finished-task reply card.
pub fn ambient_expanded(state: &CueAppState) -> bool {
    state.hud_expanded
        || (state.focused_input == Some(InputField::HudPrompt))
        || (state.settings.pose == CuePose::Done && reply_text(state).is_some())
}

/// Reply overlay copy currently on screen for the ambient HUD (hidden while typing / steering).
pub fn ambient_reply_display(state: &CueAppState) -> Option<String> {
    let mode = resolve_hud_mode(state);
    if ambient_expanded(state) && !matches!(mode, HudMode::Typing { .. }) {
        reply_text(state)
    } else {
        None
    }
}

/// Resolves the visible row from state (`resolvedUnifiedBarMode` adaption for the Rust state).
pub fn resolve_hud_mode(state: &CueAppState) -> HudMode {
    let pose = state.settings.pose;
    if state.focused_input == Some(InputField::HudPrompt) && state.hud_expanded {
        return HudMode::Typing {
            steering: state.task_running,
        };
    }
    if is_working_state(state) {
        return HudMode::Working;
    }
    if pose == CuePose::Done && reply_text(state).is_some() {
        return HudMode::Ready { open_mic: false };
    }
    if let Some(summary) = undo_summary(state) {
        return HudMode::UndoChip { summary };
    }
    if ambient_expanded(state) {
        // Clicked / hotkey-opened resting bar → inline typing row (Swift `showCommandBar`).
        return HudMode::Typing { steering: false };
    }
    HudMode::Ready {
        open_mic: state.voice_wake_active && state.wake_word_enabled,
    }
}

/// Visible size `(width, height)` of the HUD surface (collapsed resting surface or expanded
/// bar + reply-overlay surface).
pub fn ambient_surface_size(state: &CueAppState) -> (f32, f32) {
    if ambient_expanded(state) {
        (HUD_EXPANDED_W, HUD_EXPANDED_H)
    } else {
        (HUD_COLLAPSED_W, HUD_COLLAPSED_H)
    }
}

/// Exact logical size of the ambient floating HUD window: tightly sized to the HUD surface and any
/// Confirm Card attached directly underneath.
pub fn ambient_window_size(state: &CueAppState) -> (f32, f32) {
    let (surface_w, surface_h) = ambient_surface_size(state);
    let card_h = state
        .pending_guard
        .as_ref()
        .map(|guard| attached_confirm_card_height(&guard.risk));
    let target_bar_w = bar_dimensions(state, &resolve_hud_mode(state)).0;
    let visible_w = if card_h.is_some() {
        surface_w.max(HUD_EXPANDED_W)
    } else {
        surface_w.max(target_bar_w)
    };
    let visible_h = surface_h + card_h.map(|height| HUD_CARD_GAP + height).unwrap_or(0.0);
    (
        visible_w + HUD_SHADOW_PAD_X * 2.0,
        hud_top_inset() + visible_h + HUD_SHADOW_PAD_BOTTOM,
    )
}

/// Animated visible surface `(width, height)` for the Seamless Ink Notch drawer:
/// `notch_p = 0.0` is the compact pill canvas (`264 × 58`), `notch_p = 1.0` the expanded drawer
/// canvas (`456 × 212`), with intermediate frames interpolated along the CueMotion curve.
pub fn ambient_surface_size_animated(state: &CueAppState, notch_p: f32) -> (f32, f32) {
    let p = if notch_p.is_finite() {
        notch_p.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let target_bar_w = bar_dimensions(state, &resolve_hud_mode(state)).0;
    let base_w = if ambient_expanded(state) {
        HUD_COLLAPSED_W
    } else {
        HUD_COLLAPSED_W.max(target_bar_w)
    };
    let w = base_w + (HUD_EXPANDED_W - base_w) * p;
    let h = HUD_COLLAPSED_H + (HUD_EXPANDED_H - HUD_COLLAPSED_H) * p;
    (w, h)
}

/// Animated logical size of the ambient floating HUD window for the current CueMotion transition
/// progress: tightly wraps the interpolated Seamless Ink Notch surface plus any attached /
/// sliding-out Confirm Card (full width/height held until the card's exit animation finishes),
/// framed by the transparent shadow padding. Re-centered flush against the top notch by
/// `cue_platform::apply_to_front_app_windows(true)` after every resize.
pub fn ambient_window_size_animated(
    state: &CueAppState,
    anim: &crate::app_state::HudAnimationState,
) -> (f32, f32) {
    let (surface_w, surface_h) = ambient_surface_size_animated(state, anim.notch_progress());
    let card_h = anim.card_height.max(0.0);
    let visible_w = if card_h > 0.0 {
        surface_w.max(HUD_EXPANDED_W)
    } else {
        surface_w
    };
    let visible_h = surface_h
        + if card_h > 0.0 {
            HUD_CARD_GAP + card_h
        } else {
            0.0
        };
    (
        visible_w + HUD_SHADOW_PAD_X * 2.0,
        hud_top_inset() + visible_h + HUD_SHADOW_PAD_BOTTOM,
    )
}

/// Bar `(width, height)` for a given mode — Swift `fullBarWidth` plus the notch-docked
/// `topBleed + notchHeight + rowHeight` full shell height.
fn bar_dimensions(state: &CueAppState, mode: &HudMode) -> (f32, f32) {
    let docked = |row_h: f32| HUD_NOTCH_H + row_h;
    match mode {
        HudMode::Typing { .. } => (HUD_TYPING_W, docked(HUD_TYPING_ROW_H)),
        HudMode::Working => {
            if state.settings.pose == CuePose::Paused {
                (HUD_PAUSED_W, docked(HUD_ROW_H))
            } else {
                (HUD_COLLAPSED_W, docked(HUD_ROW_H))
            }
        }
        HudMode::UndoChip { .. } | HudMode::Ready { .. } => (HUD_COLLAPSED_W, docked(HUD_ROW_H)),
    }
}

// ---------------------------------------------------------------------------
// Production ambient HUD
// ---------------------------------------------------------------------------

/// Renders the Seamless Ink Notch HUD bar, its reply overlay and any attached Confirm Card,
/// animated by `app.animation` (CueMotion notch expand/retract, reply fade, Confirm Card
/// slide-in/slide-out) with the live 60 fps mascot phase.
pub fn render_ambient_hud(
    app: &mut ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let mode = resolve_hud_mode(&app.state);
    let (target_w, target_h) = bar_dimensions(&app.state, &mode);
    let (bar_w, bar_h) = app.animation.bar_size(target_w, target_h);
    let notch_presentation = app.animation.notch.presentation(false);
    let card_height = app.animation.card_height.max(1.0);
    let card_slide = app.animation.card.confirm_card_slide(card_height, false);
    let card_risk = app
        .state
        .pending_guard
        .as_ref()
        .map(|pending| pending.risk.clone())
        .or_else(|| app.animation.card_risk.clone());
    let live_elapsed = Some(if app.reduce_motion {
        0.0
    } else {
        app.animation.elapsed_secs
    });
    app.animation.record_rendered_bar(bar_w, bar_h);

    let expanded = ambient_expanded(&app.state);
    let card_showing = card_risk.is_some();
    let reply = if expanded && !matches!(mode, HudMode::Typing { .. }) {
        reply_text(&app.state)
    } else if !expanded
        && card_showing
        && app.state.pending_guard.is_none()
        && app.animation.notch.is_active()
    {
        // Retracting to make room for an attached Confirm Card: do not also carry a faded reply.
        None
    } else if !expanded && !card_showing && app.animation.notch.is_active() {
        app.animation.reply_hold.clone()
    } else {
        None
    };

    let shell_palette = hud_shell_palette();
    let state = &app.state;
    div()
        .flex()
        .flex_col()
        .items_center()
        .flex_shrink_0()
        .child(render_hud_bar(
            state,
            shell_palette,
            actions,
            &mode,
            bar_w,
            bar_h,
            live_elapsed,
        ))
        .when_some(reply, |this, text| {
            this.child(
                div()
                    .relative()
                    .top(px(notch_presentation.offset_y))
                    .opacity(notch_presentation.opacity)
                    .mt(px(HUD_REPLY_GAP))
                    .child(render_reply_card(&text, palette, live_elapsed)),
            )
        })
        .when_some(card_risk, |this, risk| {
            // Clip the sliding card to its own slot directly under the bar so it rises out from
            // behind the pill edge (`Confirm Card slide-in` fastStart 180 ms / exit 140 ms) instead
            // of painting over the Seamless Ink Notch bar.
            this.child(
                div()
                    .relative()
                    .overflow_hidden()
                    .w_full()
                    .h(px(HUD_CARD_GAP + card_height))
                    .child(
                        div()
                            .absolute()
                            .left(px(0.0))
                            .right(px(0.0))
                            .top(px(HUD_CARD_GAP + card_slide.offset_y))
                            .flex()
                            .justify_center()
                            .opacity(card_slide.opacity)
                            .child(render_attached_confirm_card(&risk, app, palette, actions)),
                    ),
            )
        })
}

/// The single morphing Seamless Ink Notch shell: slate fill, square top, 15 pt bottom corners,
/// open-top wobbly U border (sides + bottom only).
fn render_hud_bar(
    state: &CueAppState,
    palette: ScribblePalette,
    actions: &AppActions,
    mode: &HudMode,
    bar_w: f32,
    bar_h: f32,
    live_elapsed: Option<f32>,
) -> Div {
    let pose = state.settings.pose;
    let error = error_label(state).is_some();
    let paused = pose == CuePose::Paused;
    let border_color = if matches!(mode, HudMode::Ready { open_mic: false }) || error {
        palette.vermilion
    } else if paused {
        palette.amber
    } else {
        palette.ink.opacity(0.36)
    };

    let row: AnyElement = match mode {
        HudMode::Ready { open_mic } => {
            render_ready_row(state, &palette, actions, *open_mic, live_elapsed).into_any_element()
        }
        HudMode::Typing { steering } => {
            render_typing_row(state, &palette, actions, *steering, live_elapsed).into_any_element()
        }
        HudMode::Working => {
            render_working_row(state, &palette, actions, live_elapsed).into_any_element()
        }
        HudMode::UndoChip { summary } => {
            render_undo_row(state, &palette, actions, summary, live_elapsed).into_any_element()
        }
    };

    let inset = HUD_NOTCH_STROKE_W / 2.0;
    let border_rect = WobblyRect {
        x: inset,
        y: 0.0,
        w: bar_w - HUD_NOTCH_STROKE_W,
        h: bar_h - inset,
        top_radius: 0.0,
        bottom_radius: HUD_NOTCH_BOTTOM_RADIUS - inset,
    };

    div()
        .relative()
        .flex()
        .flex_col()
        .flex_shrink_0()
        .w(px(bar_w))
        .h(px(bar_h))
        // seamlessSlate fill (#141413) clipped to top-square / bottom-15-rounded shell.
        .child(
            div()
                .absolute()
                .inset_0()
                .flex()
                .flex_col()
                .rounded_b(px(HUD_NOTCH_BOTTOM_RADIUS))
                .overflow_hidden()
                .bg(palette.paper)
                // The first 32 pt sit inside the physical notch; the live row occupies the
                // 40 / 48 pt below it exactly like Swift's notch-docked full bar.
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .flex_1()
                        .min_h_0()
                        .pt(px(HUD_NOTCH_H))
                        .child(row),
                ),
        )
        // Open-top U-shaped Scribble outline: sides + bottom only, wobble 0.35, seed cue.hud.bar.
        .child(wobbly_outline_canvas(
            border_rect,
            HUD_NOTCH_WOBBLE,
            true,
            scribble_seed("cue.hud.bar"),
            HUD_NOTCH_STROKE_W,
            border_color,
        ))
}

/// Whisper-quiet cursor-red indicator for `live_dangerously` (5.5 pt dot in an 11 pt soft halo).
fn live_dangerously_dot(palette: &ScribblePalette) -> Div {
    div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .w(px(11.0))
        .h(px(11.0))
        .rounded(px(999.0))
        .bg(palette.vermilion.opacity(0.18))
        .child(
            div()
                .w(px(5.5))
                .h(px(5.5))
                .rounded(px(999.0))
                .bg(palette.vermilion),
        )
}

/// `⌥ Space` keycap capsule (mono 10 semibold, H 6.5 / V 2.5, paper capsule + inkFaint hairline).
fn keycap_chip(label: String, palette: &ScribblePalette) -> Div {
    div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .px(px(6.5))
        .py(px(2.5))
        .rounded(px(999.0))
        .bg(palette.paper)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(palette.ink_faint)
        .font_family("Menlo")
        .text_size(px(10.0))
        .line_height(px(11.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(palette.muted_ink)
        .whitespace_nowrap()
        .child(label)
}

// ---- Mode 1: Ready / Open-Mic row (264 × 40) -------------------------------------------

fn render_ready_row(
    state: &CueAppState,
    palette: &ScribblePalette,
    actions: &AppActions,
    open_mic: bool,
    live_elapsed: Option<f32>,
) -> impl IntoElement {
    let pose = if open_mic {
        CuePose::Listening
    } else if !state.wake_word_enabled {
        CuePose::Paused
    } else {
        CuePose::Resting
    };
    let partial = state.voice_partial.trim();
    let text = if open_mic && !partial.is_empty() {
        format!("“{partial}”")
    } else if open_mic {
        "Listening".to_string()
    } else {
        "Ask Cue…".to_string()
    };
    let hotkey = state.push_to_talk_shortcut.trim().to_string();
    let text_color = if open_mic {
        palette.ink
    } else {
        palette.muted_ink
    };
    let text_weight = if open_mic {
        FontWeight::SEMIBOLD
    } else {
        FontWeight::MEDIUM
    };

    div()
        .id("hud-ready-row")
        .cursor_pointer()
        .flex()
        .flex_row()
        .items_center()
        .w_full()
        .h_full()
        .pl(px(5.0))
        .pr(px(10.0))
        .gap(px(8.0))
        .on_click(actions.click(|this, window, cx| {
            if this.state.focused_input == Some(InputField::HudPrompt) {
                return;
            }
            // A finished-task reply already expands the surface; clicking the resting bar
            // opens inline typing directly. Otherwise the first click reveals the typing row.
            let reply_showing = this.state.settings.pose == CuePose::Done
                && !this.state.status_message.trim().is_empty();
            if this.state.hud_expanded || reply_showing {
                this.focus_prompt_input(window, cx);
            } else {
                this.expand_hud();
            }
            cx.notify();
        }))
        .child(
            div()
                .flex_shrink_0()
                .pr(px(1.0))
                .child(render_cue_mark_clocked(
                    pose,
                    *palette,
                    HUD_MARK_SIZE,
                    live_elapsed,
                )),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .flex_1()
                .min_w_0()
                .h_full()
                .gap(px(6.0))
                .child(
                    div()
                        .min_w_0()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .text_ellipsis()
                        .text_size(px(12.5))
                        .font_weight(text_weight)
                        .text_color(text_color)
                        .child(text),
                )
                .child(div().flex_1())
                .when(state.settings.live_dangerously, |this| {
                    this.child(live_dangerously_dot(palette))
                })
                .when(open_mic, |this| {
                    this.child(stop_circle_button(palette, actions))
                })
                .when(
                    !open_mic && !cfg!(target_os = "macos") && !hotkey.is_empty(),
                    |this| this.child(keycap_chip(hotkey, palette)),
                ),
        )
}

// ---- Mode 2: Typing / Steering row (456 × 48) ------------------------------------------

fn render_typing_row(
    state: &CueAppState,
    palette: &ScribblePalette,
    actions: &AppActions,
    steering: bool,
    live_elapsed: Option<f32>,
) -> impl IntoElement {
    let focused = state.focused_input == Some(InputField::HudPrompt);
    let empty = state.prompt_input.trim().is_empty();
    let placeholder = if steering {
        "Steer Cue…"
    } else {
        "Ask Cue anything…"
    };
    let display_text = if state.prompt_input.is_empty() {
        placeholder.to_string()
    } else if focused {
        format!("{}│", state.prompt_input)
    } else {
        state.prompt_input.clone()
    };
    let text_color = if state.prompt_input.is_empty() {
        palette.muted_ink
    } else {
        palette.ink
    };

    div()
        .id("hud-typing-row")
        .flex()
        .flex_row()
        .items_center()
        .w_full()
        .h_full()
        .pl(px(9.0))
        .pr(px(10.0))
        .gap(px(10.0))
        .child(render_cue_mark_clocked(
            if steering {
                CuePose::Acting
            } else {
                CuePose::Confirming
            },
            *palette,
            HUD_MARK_SIZE,
            live_elapsed,
        ))
        .child(
            div()
                .id("hud-prompt-input")
                .cursor_text()
                .flex()
                .flex_row()
                .items_center()
                .flex_1()
                .min_w_0()
                .h_full()
                .overflow_hidden()
                .text_size(px(13.5))
                .font_weight(FontWeight::MEDIUM)
                .text_color(text_color)
                .on_click(actions.click(|this, window, cx| {
                    this.focus_prompt_input(window, cx);
                    cx.notify();
                }))
                .child(
                    div()
                        .min_w_0()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .text_ellipsis()
                        .child(display_text),
                ),
        )
        .when(state.settings.live_dangerously, |this| {
            this.child(live_dangerously_dot(palette))
        })
        .child(typing_mic_button(palette, actions))
        .child(typing_send_button(empty, palette, actions))
}

fn typing_mic_button(palette: &ScribblePalette, actions: &AppActions) -> impl IntoElement {
    div()
        .id("hud-typing-mic-btn")
        .cursor_pointer()
        .flex()
        .items_center()
        .justify_center()
        .flex_shrink_0()
        .w(px(28.0))
        .h(px(28.0))
        .rounded(px(999.0))
        .bg(palette.paper)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(palette.ink)
        .hover(|s| s.opacity(0.85))
        .on_click(actions.click(|this, _window, _cx| {
            this.toggle_voice_listening();
        }))
        .child(mic_glyph_canvas(palette.ink))
}

fn typing_send_button(
    empty: bool,
    palette: &ScribblePalette,
    actions: &AppActions,
) -> Stateful<Div> {
    let fill = if empty {
        palette.subtle_border
    } else {
        palette.ink
    };
    let base = div()
        .id("hud-typing-send-btn")
        .flex()
        .items_center()
        .justify_center()
        .flex_shrink_0()
        .w(px(28.0))
        .h(px(28.0))
        .rounded(px(999.0))
        .bg(fill)
        .child(arrow_up_canvas(palette.on_ink));
    if empty {
        base.cursor_default()
    } else {
        base.cursor_pointer()
            .hover(|s| s.opacity(0.9))
            .on_click(actions.click(|this, _window, _cx| {
                this.submit_prompt();
            }))
    }
}

// ---- Mode 3: Working row (264 × 40, paused 344 × 40) -----------------------------------

fn render_working_row(
    state: &CueAppState,
    palette: &ScribblePalette,
    actions: &AppActions,
    live_elapsed: Option<f32>,
) -> Div {
    let pose = state.settings.pose;
    let paused = pose == CuePose::Paused;
    let is_error = error_label(state).is_some();
    let title = resolved_status_title(state);
    let listening = !is_error
        && (pose == CuePose::Listening
            || state.voice_ptt_active
            || state.task_running && state.voice_ptt_active);
    let caption = if listening {
        let partial = state.voice_partial.trim();
        (!partial.is_empty()).then(|| format!("“{partial}”"))
    } else {
        None
    };

    let mark_pose = if is_error {
        CuePose::Error
    } else if paused {
        CuePose::Paused
    } else if pose == CuePose::Listening || state.voice_ptt_active {
        CuePose::Listening
    } else if pose == CuePose::Thinking {
        CuePose::Thinking
    } else if pose == CuePose::Confirming || state.pending_guard.is_some() {
        CuePose::Confirming
    } else if pose == CuePose::Acting || state.task_running {
        CuePose::Acting
    } else {
        CuePose::Resting
    };

    let text_color = if is_error {
        palette.vermilion
    } else {
        palette.ink
    };
    let (text, size, weight) = match caption {
        Some(caption) => (caption, 12.0, FontWeight::MEDIUM),
        None => (title, 12.5, FontWeight::SEMIBOLD),
    };

    let show_pause = state.task_running && !paused && !is_error && state.pending_guard.is_none();

    div()
        .flex()
        .flex_row()
        .items_center()
        .w_full()
        .h_full()
        .pl(px(5.0))
        .pr(px(5.5))
        .gap(px(8.0))
        .child(
            div()
                .flex_shrink_0()
                .pr(px(1.0))
                .child(render_cue_mark_clocked(
                    mark_pose,
                    *palette,
                    HUD_MARK_SIZE,
                    live_elapsed,
                )),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .flex_1()
                .min_w_0()
                .h_full()
                .gap(px(6.0))
                .child(
                    div()
                        .min_w_0()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .text_ellipsis()
                        .text_size(px(size))
                        .font_weight(weight)
                        .text_color(text_color)
                        .child(text),
                )
                .child(div().flex_1())
                .when(state.settings.live_dangerously, |this| {
                    this.child(live_dangerously_dot(palette))
                }),
        )
        .when(paused, |this| this.child(resume_capsule(actions)))
        .when(show_pause, |this| {
            this.child(pause_circle_button(palette, actions))
        })
        .child(if is_error {
            error_dismiss_button(palette, actions).into_any_element()
        } else {
            stop_circle_button(palette, actions).into_any_element()
        })
}

/// Swift `PauseResumeButton` paused state: white capsule, 11.5 semibold dark ink.
fn resume_capsule(actions: &AppActions) -> impl IntoElement {
    let dark_ink: Hsla = rgb(0x0F1217).into();
    let pill: Hsla = Hsla::from(rgb(0xFFFFFF)).opacity(0.94);
    div()
        .id("hud-resume-btn")
        .cursor_pointer()
        .flex()
        .items_center()
        .flex_shrink_0()
        .h(px(28.0))
        .px(px(10.0))
        .py(px(4.0))
        .rounded(px(999.0))
        .bg(pill)
        .text_size(px(11.5))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(dark_ink)
        .hover(|s| s.opacity(0.92))
        .on_click(actions.click(|this, _window, _cx| {
            this.toggle_pause();
        }))
        .child("Resume")
}

/// Subtle 28×28 hit Pause circle shown only while a task is actively running.
fn pause_circle_button(palette: &ScribblePalette, actions: &AppActions) -> impl IntoElement {
    div()
        .id("hud-pause-btn")
        .cursor_pointer()
        .flex()
        .items_center()
        .justify_center()
        .flex_shrink_0()
        .w(px(28.0))
        .h(px(28.0))
        .rounded(px(999.0))
        .hover(|s| s.bg(palette.paper))
        .on_click(actions.click(|this, _window, _cx| {
            this.toggle_pause();
        }))
        .child(pause_bars_canvas(palette.muted_ink))
}

/// Swift working-row Stop button: 20×20 ink circle with a 7×7 rounded-2 onInk square in a 28 hit.
fn stop_circle_button(palette: &ScribblePalette, actions: &AppActions) -> impl IntoElement {
    div()
        .id("hud-stop-btn")
        .cursor_pointer()
        .flex()
        .items_center()
        .justify_center()
        .flex_shrink_0()
        .w(px(28.0))
        .h(px(28.0))
        .hover(|s| s.opacity(0.88))
        .on_click(actions.click(|this, _window, _cx| {
            this.stop_task();
        }))
        .child(
            div()
                .flex()
                .items_center()
                .justify_center()
                .w(px(20.0))
                .h(px(20.0))
                .rounded(px(999.0))
                .bg(palette.ink)
                .child(
                    div()
                        .w(px(7.0))
                        .h(px(7.0))
                        .rounded(px(2.0))
                        .bg(palette.on_ink),
                ),
        )
}

/// Error-state dismiss button: 20×20 paper circle, ink hairline, bold 9 pt xmark in a 28 hit.
fn error_dismiss_button(palette: &ScribblePalette, actions: &AppActions) -> impl IntoElement {
    div()
        .id("hud-error-dismiss-btn")
        .cursor_pointer()
        .flex()
        .items_center()
        .justify_center()
        .flex_shrink_0()
        .w(px(28.0))
        .h(px(28.0))
        .hover(|s| s.opacity(0.85))
        .on_click(actions.click(|this, _window, _cx| {
            this.state.voice_error = None;
            this.stop_task();
            // Dismissing an error returns to the clean resting bar rather than an Undo chip.
            if this
                .state
                .history
                .last()
                .is_some_and(|entry| entry.description == "Stopped active task")
            {
                this.state.history.pop();
            }
        }))
        .child(
            div()
                .flex()
                .items_center()
                .justify_center()
                .w(px(20.0))
                .h(px(20.0))
                .rounded(px(999.0))
                .bg(palette.paper)
                .border(px(ScribbleMetrics::HAIRLINE))
                .border_color(palette.ink)
                .child(xmark_canvas(palette.ink)),
        )
}

// ---- Mode 4: Undo chip (264 × 40) ------------------------------------------------------

fn render_undo_row(
    state: &CueAppState,
    palette: &ScribblePalette,
    actions: &AppActions,
    summary: &str,
    live_elapsed: Option<f32>,
) -> impl IntoElement {
    div()
        .id("hud-undo-btn")
        .cursor_pointer()
        .flex()
        .flex_row()
        .items_center()
        .w_full()
        .h_full()
        .pl(px(12.0))
        .pr(px(12.0))
        .gap(px(6.0))
        .hover(|s| s.bg(palette.paper))
        .on_click(actions.click(|this, _window, _cx| {
            this.undo_last_action();
        }))
        .child(render_cue_mark_clocked(
            CuePose::Done,
            *palette,
            24.0,
            live_elapsed,
        ))
        .child(
            div()
                .flex_shrink_0()
                .text_size(px(12.5))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette.ink)
                .child("↩ Undo"),
        )
        .when(!summary.is_empty(), |this| {
            this.child(
                div()
                    .flex_shrink_0()
                    .text_size(px(12.5))
                    .text_color(palette.subtle_border)
                    .child("·"),
            )
            .child(
                div()
                    .min_w_0()
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .text_ellipsis()
                    .text_size(px(11.5))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(palette.muted_ink)
                    .child(summary.to_string()),
            )
        })
        .child(div().flex_1())
        .when(state.settings.live_dangerously, |this| {
            this.child(live_dangerously_dot(palette))
        })
}

// ---------------------------------------------------------------------------
// Reply overlay (`TypewriterReplyCardView`)
// ---------------------------------------------------------------------------

/// Swift reply card: `CueScribbleCard(radius 12, shadow +4, line 1.75, padding 10 single-line /
/// 12 multiline)`, fixed outer width 264, `CueMark` 26 single-line / 30 multiline, rounded
/// 13.5 medium ink text with 2.5 line spacing, leading aligned, scrollable after ~5 lines.
pub fn render_reply_card(text: &str, palette: ScribblePalette, live_elapsed: Option<f32>) -> Div {
    let compact = text.chars().count() <= 44 && !text.contains('\n');
    let padding = if compact { 10.0 } else { 12.0 };
    let mark_size = if compact { 26.0 } else { 30.0 };

    let mut row = div()
        .flex()
        .flex_row()
        .gap(px(8.0))
        .w_full()
        .child(render_cue_mark_clocked(
            CuePose::Done,
            palette,
            mark_size,
            live_elapsed,
        ))
        .child(
            div().flex().flex_col().flex_1().min_w_0().child(
                div()
                    .id("hud-reply-text")
                    .w_full()
                    .max_h(px(112.0))
                    .overflow_y_scroll()
                    .text_size(px(13.5))
                    .line_height(px(20.5))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(palette.ink)
                    .child(text.to_string()),
            ),
        );
    row = if compact {
        row.items_center()
    } else {
        row.items_start()
    };

    scribble_surface(
        12.0,
        ScribbleMetrics::SHADOW_OFFSET,
        ScribbleMetrics::LINE,
        padding,
        "reply.card",
        palette.card,
        palette.ink,
        palette.ink,
        Some(HUD_REPLY_W),
        None,
        row,
    )
}

// ---------------------------------------------------------------------------
// Crisp vector glyphs for the HUD rows
// ---------------------------------------------------------------------------

fn hud_ap(origin: Point<Pixels>, x: f32, y: f32) -> Point<Pixels> {
    origin + point(px(x), px(y))
}

fn hud_stroke_path(width: f32) -> gpui::PathBuilder {
    gpui::PathBuilder::fill().with_style(PathStyle::Stroke(StrokeOptions {
        line_width: width.max(0.05),
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        miter_limit: 4.0,
    }))
}

fn hud_fill_path() -> gpui::PathBuilder {
    gpui::PathBuilder::fill().with_style(PathStyle::Fill(gpui::FillOptions::default()))
}

fn push_hud_round_rect(
    b: &mut gpui::PathBuilder,
    o: Point<Pixels>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
) {
    let r = r.min(w * 0.5).min(h * 0.5);
    b.move_to(hud_ap(o, x + r, y));
    b.line_to(hud_ap(o, x + w - r, y));
    b.curve_to(hud_ap(o, x + w, y + r), hud_ap(o, x + w, y));
    b.line_to(hud_ap(o, x + w, y + h - r));
    b.curve_to(hud_ap(o, x + w - r, y + h), hud_ap(o, x + w, y + h));
    b.line_to(hud_ap(o, x + r, y + h));
    b.curve_to(hud_ap(o, x, y + h - r), hud_ap(o, x, y + h));
    b.line_to(hud_ap(o, x, y + r));
    b.curve_to(hud_ap(o, x + r, y), hud_ap(o, x, y));
    b.close();
}

/// `mic.fill` 11.5 medium in a 14×18 canvas.
fn mic_glyph_canvas(color: Hsla) -> Div {
    div().flex_shrink_0().w(px(14.0)).h(px(18.0)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds: Bounds<Pixels>, (), window: &mut Window, _cx: &mut App| {
                let o = bounds.origin;
                let mut body = hud_fill_path();
                push_hud_round_rect(&mut body, o, 4.1, 0.6, 5.8, 9.4, 2.9);
                if let Ok(path) = body.build() {
                    window.paint_path(path, color);
                }
                let mut cradle = hud_stroke_path(1.35);
                cradle.move_to(hud_ap(o, 1.9, 7.0));
                cradle.cubic_bezier_to(
                    hud_ap(o, 7.0, 13.8),
                    hud_ap(o, 1.9, 11.2),
                    hud_ap(o, 3.6, 13.8),
                );
                cradle.cubic_bezier_to(
                    hud_ap(o, 12.1, 7.0),
                    hud_ap(o, 10.4, 13.8),
                    hud_ap(o, 12.1, 11.2),
                );
                cradle.move_to(hud_ap(o, 7.0, 13.8));
                cradle.line_to(hud_ap(o, 7.0, 16.6));
                cradle.move_to(hud_ap(o, 4.1, 16.8));
                cradle.line_to(hud_ap(o, 9.9, 16.8));
                if let Ok(path) = cradle.build() {
                    window.paint_path(path, color);
                }
            },
        )
        .size_full(),
    )
}

/// `arrow.up` 12 bold in a 12×12 canvas.
fn arrow_up_canvas(color: Hsla) -> Div {
    div().flex_shrink_0().w(px(12.0)).h(px(12.0)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds: Bounds<Pixels>, (), window: &mut Window, _cx: &mut App| {
                let o = bounds.origin;
                let mut arrow = hud_stroke_path(2.0);
                arrow.move_to(hud_ap(o, 6.0, 10.4));
                arrow.line_to(hud_ap(o, 6.0, 1.8));
                arrow.move_to(hud_ap(o, 1.8, 6.0));
                arrow.line_to(hud_ap(o, 6.0, 1.8));
                arrow.line_to(hud_ap(o, 10.2, 6.0));
                if let Ok(path) = arrow.build() {
                    window.paint_path(path, color);
                }
            },
        )
        .size_full(),
    )
}

/// Two rounded pause bars in a 12×12 canvas.
fn pause_bars_canvas(color: Hsla) -> Div {
    div().flex_shrink_0().w(px(12.0)).h(px(12.0)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds: Bounds<Pixels>, (), window: &mut Window, _cx: &mut App| {
                let o = bounds.origin;
                let mut bars = hud_fill_path();
                push_hud_round_rect(&mut bars, o, 2.4, 1.8, 2.6, 8.4, 1.3);
                push_hud_round_rect(&mut bars, o, 7.0, 1.8, 2.6, 8.4, 1.3);
                if let Ok(path) = bars.build() {
                    window.paint_path(path, color);
                }
            },
        )
        .size_full(),
    )
}

/// Bold 9 pt xmark in a 10×10 canvas.
fn xmark_canvas(color: Hsla) -> Div {
    div().flex_shrink_0().w(px(10.0)).h(px(10.0)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds: Bounds<Pixels>, (), window: &mut Window, _cx: &mut App| {
                let o = bounds.origin;
                let mut mark = hud_stroke_path(1.8);
                mark.move_to(hud_ap(o, 1.6, 1.6));
                mark.line_to(hud_ap(o, 8.4, 8.4));
                mark.move_to(hud_ap(o, 8.4, 1.6));
                mark.line_to(hud_ap(o, 1.6, 8.4));
                if let Ok(path) = mark.build() {
                    window.paint_path(path, color);
                }
            },
        )
        .size_full(),
    )
}

// ---------------------------------------------------------------------------
// Developer harness (`--dev`): same 1:1 HUD preview + dev-only test controls
// ---------------------------------------------------------------------------

/// Renders the canonical HUD preview inside the `--dev` harness, followed by compact pose-preview
/// and SafetyGate demo controls. No logs, no headers, no debug badges inside the HUD itself.
pub fn render_hud_view(app: &ScribbleApp, actions: &AppActions) -> Div {
    let state = &app.state;
    let palette = ScribblePalette::for_mode(state.settings.theme);
    let shell_palette = hud_shell_palette();
    let mode = resolve_hud_mode(state);
    let (bar_w, bar_h) = bar_dimensions(state, &mode);
    let reply = if ambient_expanded(state) && !matches!(mode, HudMode::Typing { .. }) {
        reply_text(state)
    } else {
        None
    };

    div()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(18.0))
        .w_full()
        // 1:1 HUD preview (notch-docked Seamless Ink Notch bar + reply + attached card).
        .child(
            div()
                .flex()
                .flex_col()
                .items_center()
                .w_full()
                .pt(px(4.0))
                .pb(px(8.0))
                .child(render_hud_bar(
                    state,
                    shell_palette,
                    actions,
                    &mode,
                    bar_w,
                    bar_h,
                    None,
                ))
                .when_some(reply, |this, text| {
                    this.child(
                        div()
                            .mt(px(HUD_REPLY_GAP))
                            .child(render_reply_card(&text, palette, None)),
                    )
                })
                .when_some(state.pending_guard.as_ref(), |this, pending| {
                    this.child(
                        div()
                            .mt(px(HUD_CARD_GAP))
                            .child(render_attached_confirm_card(
                                &pending.risk,
                                app,
                                palette,
                                actions,
                            )),
                    )
                }),
        )
        .child(render_pose_pills(state.settings.pose, palette, actions))
        .child(render_hud_safety_demo(app, palette, actions))
}

fn render_pose_pills(current_pose: CuePose, palette: ScribblePalette, actions: &AppActions) -> Div {
    let pills = CuePose::ALL.into_iter().enumerate().map(|(idx, pose)| {
        let selected = pose == current_pose;
        let num = idx + 1;
        div()
            .id(SharedString::from(format!("hud-pose-{}", pose.label())))
            .cursor_pointer()
            .px(px(10.0))
            .py(px(5.0))
            .rounded(px(10.0))
            .bg(if selected { palette.ink } else { palette.card })
            .text_color(if selected {
                palette.on_ink
            } else {
                palette.ink
            })
            .border(px(if selected {
                ScribbleMetrics::LINE
            } else {
                ScribbleMetrics::HAIRLINE
            }))
            .border_color(if selected {
                palette.ink
            } else {
                palette.subtle_border
            })
            .text_size(px(11.5))
            .font_weight(FontWeight::SEMIBOLD)
            .on_click(actions.click(move |this, _window, _cx| {
                this.set_pose_live(pose);
            }))
            .child(format!("{num} · {}", pose.label()))
    });

    div()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(8.0))
        .w_full()
        .child(
            div()
                .text_size(px(9.5))
                .font_weight(FontWeight::BOLD)
                .text_color(palette.muted_ink)
                .child("DEV · POSE PREVIEW (1–8)"),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .flex_wrap()
                .justify_center()
                .gap(px(6.0))
                .children(pills),
        )
}

fn render_hud_safety_demo(
    app: &ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let live_dangerously = app.state.settings.live_dangerously;

    div()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .p(px(14.0))
        .rounded(px(12.0))
        .bg(palette.card)
        .border(px(ScribbleMetrics::LINE))
        .border_color(palette.border)
        .shadow(palette.hard_shadow(ScribbleMetrics::COMPACT_SHADOW_OFFSET))
        .child(
            div()
                .flex()
                .flex_row()
                .flex_wrap()
                .items_center()
                .justify_between()
                .w_full()
                .gap(px(8.0))
                .child(
                    div()
                        .text_size(px(10.5))
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.muted_ink)
                        .child("DEV · TEST-FIRE SAFETYGATE"),
                )
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(palette.muted_ink)
                        .child(if live_dangerously {
                            "Routine risks bypass · checkout ALWAYS guards"
                        } else {
                            "Routine & checkout risks prompt Confirm Card"
                        }),
                ),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .flex_wrap()
                .gap(px(8.0))
                .child(
                    div()
                        .id("hud-demo-normal-risky")
                        .cursor_pointer()
                        .px(px(11.0))
                        .py(px(6.0))
                        .rounded(px(10.0))
                        .bg(palette.card)
                        .border(px(ScribbleMetrics::LINE))
                        .border_color(palette.border)
                        .text_size(px(11.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.ink)
                        .on_click(actions.click(|this, _window, _cx| {
                            this.trigger_demo_action(DemoAction::NormalRiskyShell, true);
                        }))
                        .child("Test Normal Risky (`ls -la`)"),
                )
                .child(
                    div()
                        .id("hud-demo-stripe-checkout")
                        .cursor_pointer()
                        .px(px(11.0))
                        .py(px(6.0))
                        .rounded(px(10.0))
                        .bg(palette.vermilion_soft)
                        .border(px(ScribbleMetrics::LINE))
                        .border_color(palette.vermilion)
                        .text_size(px(11.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.vermilion)
                        .on_click(actions.click(|this, _window, _cx| {
                            this.trigger_demo_action(DemoAction::StripePlaceOrder, true);
                        }))
                        .child("Test Checkout: \"Place order\" on checkout.stripe.com"),
                )
                .child(
                    div()
                        .id("hud-demo-hard-block")
                        .cursor_pointer()
                        .px(px(11.0))
                        .py(px(6.0))
                        .rounded(px(10.0))
                        .bg(palette.card)
                        .border(px(ScribbleMetrics::HAIRLINE))
                        .border_color(palette.subtle_border)
                        .text_size(px(11.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(palette.muted_ink)
                        .on_click(actions.click(|this, _window, _cx| {
                            this.trigger_demo_action(DemoAction::KeychainHardBlock, true);
                        }))
                        .child("Test Keychain Hard Block"),
                ),
        )
        .when_some(app.state.last_decision_summary.as_ref(), |this, summary| {
            this.child(
                div()
                    .px(px(10.0))
                    .py(px(6.0))
                    .rounded(px(8.0))
                    .bg(palette.paper)
                    .border(px(ScribbleMetrics::HAIRLINE))
                    .border_color(palette.subtle_border)
                    .text_size(px(11.5))
                    .text_color(palette.ink)
                    .child(format!("Last verdict: {summary}")),
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cue_core::SafetyRisk;

    fn sample_risk() -> SafetyRisk {
        SafetyRisk::new(
            "Submitting a checkout, payment, or financial form requires explicit confirmation.",
            "Submit checkout form",
            "Pay now",
        )
    }

    #[test]
    fn resting_mode_is_ready_and_surface_is_collapsed() {
        let state = CueAppState::default();
        assert_eq!(resolve_hud_mode(&state), HudMode::Ready { open_mic: false });
        assert_eq!(
            ambient_surface_size(&state),
            (HUD_COLLAPSED_W, HUD_COLLAPSED_H)
        );
        assert_eq!(HUD_NOTCH_W, 185.0);
        assert_eq!(HUD_NOTCH_H, 32.0);
        assert_eq!(HUD_COLLAPSED_W, 185.0);
        assert_eq!(HUD_COLLAPSED_H, 72.0);
        assert_eq!(HUD_TYPING_W, 456.0);
        assert_eq!(HUD_PAUSED_W, 344.0);
        assert_eq!(HUD_CARD_GAP, 6.0);
        assert_eq!(HUD_NOTCH_BOTTOM_RADIUS, 15.0);
        assert_eq!(HUD_NOTCH_STROKE_W, 1.5);
        assert_eq!(
            hud_top_inset(),
            if cfg!(target_os = "macos") { 0.0 } else { 16.0 }
        );
    }

    #[test]
    fn typing_row_appears_when_expanded_or_focused() {
        let mut state = CueAppState::default();
        state.expand_hud();
        assert_eq!(
            resolve_hud_mode(&state),
            HudMode::Typing { steering: false }
        );
        let (w, h) = ambient_surface_size(&state);
        assert_eq!((w, h), (HUD_EXPANDED_W, HUD_EXPANDED_H));

        state.prepare_type_mode();
        assert_eq!(
            resolve_hud_mode(&state),
            HudMode::Typing { steering: false }
        );

        state.task_running = true;
        state.hud_expanded = true;
        state.focused_input = Some(InputField::HudPrompt);
        assert_eq!(resolve_hud_mode(&state), HudMode::Typing { steering: true });
    }

    #[test]
    fn listening_thinking_acting_paused_and_error_map_to_working_row() {
        let mut state = CueAppState::default();
        state.begin_voice_listen();
        assert_eq!(resolve_hud_mode(&state), HudMode::Working);
        assert_eq!(resolved_status_title(&state), "Listening");

        state.voice_ptt_active = false;
        state.settings.pose = CuePose::Thinking;
        assert_eq!(resolved_status_title(&state), "Thinking");

        state.settings.pose = CuePose::Acting;
        state.status_message = "Working on: open YouTube".to_string();
        assert_eq!(resolved_status_title(&state), "Working");
        state.status_message = "Opening".to_string();
        assert_eq!(resolved_status_title(&state), "Opening");
        state.status_message = "Opening YouTube".to_string();
        assert_eq!(resolved_status_title(&state), "Opening YouTube");
        state.status_message = "Opening a very long target name here".to_string();
        assert_eq!(resolved_status_title(&state), "Working");

        state.settings.pose = CuePose::Paused;
        assert_eq!(resolve_hud_mode(&state), HudMode::Working);
        assert_eq!(resolved_status_title(&state), "Paused");
        assert_eq!(
            bar_dimensions(&state, &HudMode::Working),
            (HUD_PAUSED_W, HUD_COLLAPSED_H)
        );
        assert_eq!(
            bar_dimensions(&state, &HudMode::Typing { steering: false }),
            (HUD_TYPING_W, HUD_NOTCH_H + HUD_TYPING_ROW_H)
        );

        state.settings.pose = CuePose::Error;
        state.status_message =
            "A very long error label that exceeds twenty four characters".to_string();
        assert_eq!(resolved_status_title(&state), "A very long error label");

        state.status_message = "HARD BLOCKED: Forbidden shell command".to_string();
        assert_eq!(resolved_status_title(&state), "Blocked");
    }

    #[test]
    fn pending_confirmation_shows_waiting_for_you_and_attaches_card() {
        let state = CueAppState {
            pending_guard: Some(crate::app_state::PendingGuard {
                source: crate::app_state::GuardSource::Demo(DemoAction::StripePlaceOrder),
                risk: sample_risk(),
            }),
            settings: cue_core::AppSettings {
                pose: CuePose::Confirming,
                ..Default::default()
            },
            // A stale voice error from startup must not hijack the confirming bar.
            voice_error: Some("Microphone unavailable".to_string()),
            ..CueAppState::default()
        };
        assert_eq!(error_label(&state), None);
        assert_eq!(resolve_hud_mode(&state), HudMode::Working);
        assert_eq!(resolved_status_title(&state), "Waiting for you");
        // Collapsed surface + attached confirm card in the ambient window contract.
        assert_eq!(
            ambient_surface_size(&state),
            (HUD_COLLAPSED_W, HUD_COLLAPSED_H)
        );
        let (w, h) = ambient_window_size(&state);
        let card_h = attached_confirm_card_height(&sample_risk());
        assert_eq!(w, HUD_EXPANDED_W + HUD_SHADOW_PAD_X * 2.0);
        assert_eq!(
            h,
            hud_top_inset() + HUD_COLLAPSED_H + HUD_CARD_GAP + card_h + HUD_SHADOW_PAD_BOTTOM
        );
    }

    #[test]
    fn undo_chip_shows_after_stop_and_hides_after_deny() {
        let mut state = CueAppState::default();
        state.set_pose(CuePose::Acting);
        state.stop_action();
        match resolve_hud_mode(&state) {
            HudMode::UndoChip { summary } => assert_eq!(summary, "Stopped active task"),
            other => panic!("expected UndoChip, got {other:?}"),
        }

        let mut denied = CueAppState {
            pending_guard: Some(crate::app_state::PendingGuard {
                source: crate::app_state::GuardSource::Demo(DemoAction::StripePlaceOrder),
                risk: sample_risk(),
            }),
            settings: cue_core::AppSettings {
                pose: CuePose::Confirming,
                ..Default::default()
            },
            ..CueAppState::default()
        };
        assert!(denied.deny_pending());
        assert_eq!(
            resolve_hud_mode(&denied),
            HudMode::Ready { open_mic: false }
        );
    }

    #[test]
    fn finished_task_reply_expands_surface_and_renders_reply_overlay() {
        let mut state = CueAppState::default();
        state.settings.pose = CuePose::Done;
        state.status_message = "Opened YouTube and searched for lofi beats.".to_string();
        assert_eq!(
            reply_text(&state).as_deref(),
            Some("Opened YouTube and searched for lofi beats.")
        );
        assert_eq!(
            ambient_surface_size(&state),
            (HUD_EXPANDED_W, HUD_EXPANDED_H)
        );
        assert_eq!(resolve_hud_mode(&state), HudMode::Ready { open_mic: false });

        // A pending confirmation hides the reply immediately.
        state.pending_guard = Some(crate::app_state::PendingGuard {
            source: crate::app_state::GuardSource::Demo(DemoAction::StripePlaceOrder),
            risk: sample_risk(),
        });
        assert_eq!(reply_text(&state), None);
    }

    #[test]
    fn voice_error_shows_trimmed_single_line_error_in_working_row() {
        let mut state = CueAppState::default();
        state.begin_voice_listen();
        assert!(state.record_voice_error("Microphone unavailable".to_string(), true));
        assert_eq!(resolve_hud_mode(&state), HudMode::Working);
        assert_eq!(resolved_status_title(&state), "Voice unavailable");
        assert_eq!(error_label(&state).as_deref(), Some("Voice unavailable"));
    }

    #[test]
    fn expanded_window_passes_main_contract_height() {
        let mut state = CueAppState::default();
        let (collapsed_w, collapsed_h) = ambient_window_size(&state);
        assert_eq!(collapsed_w, HUD_COLLAPSED_W + HUD_SHADOW_PAD_X * 2.0);
        assert_eq!(
            collapsed_h,
            hud_top_inset() + HUD_COLLAPSED_H + HUD_SHADOW_PAD_BOTTOM
        );

        state.expand_hud();
        let (expanded_w, expanded_h) = ambient_window_size(&state);
        assert_eq!(expanded_w, HUD_EXPANDED_W + HUD_SHADOW_PAD_X * 2.0);
        assert!(expanded_h > collapsed_h + 150.0);
    }

    #[test]
    fn animated_surface_size_interpolates_notch_expand_and_retract() {
        let collapsed = CueAppState::default();
        assert_eq!(
            ambient_surface_size_animated(&collapsed, 0.0),
            (HUD_COLLAPSED_W, HUD_COLLAPSED_H)
        );
        assert_eq!(
            ambient_surface_size_animated(&collapsed, 1.0),
            (HUD_EXPANDED_W, HUD_EXPANDED_H)
        );
        let mid = ambient_surface_size_animated(&collapsed, 0.5);
        assert!((mid.0 - 320.5).abs() < 0.01);
        assert!((mid.1 - 148.0).abs() < 0.01);

        let mut expanded = CueAppState::default();
        expanded.expand_hud();
        assert_eq!(
            ambient_surface_size_animated(&expanded, 0.0),
            (HUD_COLLAPSED_W, HUD_COLLAPSED_H)
        );
        assert_eq!(
            ambient_surface_size_animated(&expanded, 1.0),
            (HUD_EXPANDED_W, HUD_EXPANDED_H)
        );
        // Retracting (expanded state still requested while progress falls): same glide curve.
        assert_eq!(
            ambient_surface_size_animated(&expanded, 0.25),
            (
                HUD_COLLAPSED_W + (HUD_EXPANDED_W - HUD_COLLAPSED_W) * 0.25,
                HUD_COLLAPSED_H + (HUD_EXPANDED_H - HUD_COLLAPSED_H) * 0.25
            )
        );
    }

    #[test]
    fn animated_window_size_matches_static_contract_at_every_settled_target() {
        use crate::app_state::HudAnimationState;
        use crate::motion::FRAME_60FPS_DT;

        // 1. Collapsed resting pill.
        let mut state = CueAppState::default();
        let mut anim = HudAnimationState::default();
        assert_eq!(
            ambient_window_size_animated(&state, &anim),
            ambient_window_size(&state)
        );
        assert_eq!(
            ambient_window_size_animated(&state, &anim),
            (
                HUD_COLLAPSED_W + HUD_SHADOW_PAD_X * 2.0,
                hud_top_inset() + HUD_COLLAPSED_H + HUD_SHADOW_PAD_BOTTOM
            )
        );

        // 2. Expanded bare pill canvas.
        state.expand_hud();
        anim.tick(
            0.0,
            ambient_expanded(&state),
            None,
            None,
            None,
            false,
            false,
        );
        for _ in 0..14 {
            anim.tick(
                FRAME_60FPS_DT,
                ambient_expanded(&state),
                None,
                None,
                None,
                false,
                false,
            );
        }
        assert_eq!(anim.notch_progress(), 1.0);
        assert_eq!(
            ambient_window_size_animated(&state, &anim),
            ambient_window_size(&state)
        );

        // 3. Collapsed pill + attached Confirm Card (card height is held on attach).
        state.hud_expanded = false;
        let risk = sample_risk();
        state.pending_guard = Some(crate::app_state::PendingGuard {
            source: crate::app_state::GuardSource::Demo(DemoAction::StripePlaceOrder),
            risk: risk.clone(),
        });
        let card_h = attached_confirm_card_height(&risk);
        let mut anim = HudAnimationState::default();
        anim.tick(
            0.0,
            ambient_expanded(&state),
            Some(&risk),
            Some(card_h),
            None,
            false,
            false,
        );
        let animated = ambient_window_size_animated(&state, &anim);
        assert_eq!(animated, ambient_window_size(&state));
        assert_eq!(
            animated,
            (
                HUD_EXPANDED_W + HUD_SHADOW_PAD_X * 2.0,
                hud_top_inset() + HUD_COLLAPSED_H + HUD_CARD_GAP + card_h + HUD_SHADOW_PAD_BOTTOM
            )
        );

        // 4. Mid-animation the window is strictly between the two settled sizes (never clips).
        let mut anim = HudAnimationState::default();
        anim.tick(0.0, true, None, None, None, false, false);
        for _ in 0..5 {
            anim.tick(FRAME_60FPS_DT, true, None, None, None, false, false);
        }
        let (mid_w, mid_h) = ambient_window_size_animated(
            &CueAppState {
                hud_expanded: true,
                ..CueAppState::default()
            },
            &anim,
        );
        assert!(mid_w > HUD_COLLAPSED_W + HUD_SHADOW_PAD_X * 2.0);
        assert!(mid_w < HUD_EXPANDED_W + HUD_SHADOW_PAD_X * 2.0);
        assert!(mid_h > hud_top_inset() + HUD_COLLAPSED_H + HUD_SHADOW_PAD_BOTTOM);
        assert!(mid_h < hud_top_inset() + HUD_EXPANDED_H + HUD_SHADOW_PAD_BOTTOM);
    }

    #[test]
    fn ambient_reply_display_hides_reply_while_typing_and_shows_done_copy() {
        let mut state = CueAppState::default();
        state.settings.pose = CuePose::Done;
        state.status_message = "Opened YouTube and searched for lofi beats.".to_string();
        assert_eq!(
            ambient_reply_display(&state).as_deref(),
            Some("Opened YouTube and searched for lofi beats.")
        );
        assert!(ambient_expanded(&state));
        state.expand_hud();
        state.prepare_type_mode();
        assert_eq!(ambient_reply_display(&state), None);
    }
}
