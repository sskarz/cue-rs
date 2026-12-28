//! 1:1 Swift-to-GPUI port of the Scribble **Menu Bar Popover** (`MenuBarPanelView.swift`).
//!
//! Visual anatomy (all values mirror the Swift original and its Warm Paper / Chalk on Slate
//! theme tokens):
//! - Card: `312 pt` wide `card` surface, radius `12`, `1.75 pt` anchored wobbly `ink` outline,
//!   hard `+3 pt` 50% checkerboard offset shadow, and a small upward pointer caret touching the
//!   status item icon.
//! - Header: `36 pt` Cue mascot (sleeping while listening is off + `zZz`), bold italic serif
//!   `Cue`, live status subtitle (including the active task while working), an optional
//!   clickable `⚡ LIVE` Live Dangerously badge, and the right-aligned `16 pt` Scribble power
//!   checkbox.
//! - `SESSION`: while a task is working, a `Stop` row; a dark speech-bubble icon tile,
//!   `Remembers last time` / `N turns` / `Fresh session`, right-aligned `New Session` action.
//! - `EFFORT`: three compact Scribble pills (`Fast` | `Balanced` | `Thorough`) with hard checker
//!   shadows, ink selected state, hand-drawn red marker arcs around the selected pill, and the
//!   explanatory caption underneath.
//! - `MODEL`: dark chip icon tile, `Deepseek V4.1 Flash 1214 · OpenRouter` (ellipsized by GPUI),
//!   `⌃/⌄` pop-up chevrons; clicking opens Settings → Model & Keys.
//! - Action rows: `Command Bar` (`⌥Space`), `Activity…` (`$0.62 in 30 days`),
//!   `Settings…` (`⌘,`), `Quit Cue` (`⌘Q`).

use std::f32::consts::{FRAC_PI_2, PI};

use gpui::{
    App, Bounds, ClickEvent, Div, FontWeight, Hsla, InteractiveElement, LineCap, LineJoin,
    ParentElement, PathBuilder, PathStyle, Pixels, Point, SharedString, StatefulInteractiveElement,
    StrokeOptions, Styled, Window, canvas, div, point, prelude::FluentBuilder, px,
};

use cue_core::CuePose;

use crate::app_state::{CueAppState, EffortLevel};
use crate::confirm_card::{
    WobblyRect, checker_shadow_canvas, render_cue_mark, scribble_surface, wobbly_outline_canvas,
};
use crate::theme::{ScribbleMetrics, ScribblePalette, scribble_pen, scribble_seed};
use crate::update_card::{popover_update_banner_extra_height, render_update_banner};
use crate::{AppActions, PopoverCommand, ScribbleApp};

// ---------------------------------------------------------------------------
// Geometry (logical points, 1:1 with Swift `MenuBarPanelView`)
// ---------------------------------------------------------------------------

/// Card face width (`MenuBarPanelView.width == 312`).
pub const POPOVER_WIDTH: f32 = 312.0;
/// Hard checkerboard shadow offset (`CueTheme.Metrics.compactShadowOffset == 3`).
pub const POPOVER_SHADOW: f32 = 3.0;
/// Total window width including the hard shadow strip on the trailing edge.
pub const POPOVER_OUTER_WIDTH: f32 = POPOVER_WIDTH + POPOVER_SHADOW;
/// Height of the transparent pointer caret strip above the card.
pub const POPOVER_CARET_HEIGHT: f32 = 10.0;
/// Width of the upward pointer caret at its base.
pub const POPOVER_CARET_WIDTH: f32 = 17.0;
/// Card corner radius (`CueTheme.Metrics.cornerRadius`).
pub const POPOVER_RADIUS: f32 = 12.0;

/// Horizontal inset of text / rows from the card edge (`PanelMetrics.contentInset`).
const CONTENT_INSET: f32 = 14.0;
const HIGHLIGHT_INSET: f32 = 5.0;
const CARD_PAD_TOP: f32 = 10.0;
const CARD_PAD_BOTTOM: f32 = 7.0;
const HEADER_H: f32 = 36.0;
const SEPARATOR_H: f32 = 13.0;
const SECTION_HEADER_H: f32 = 16.0;
const ICON_ROW_H: f32 = 27.0;
const EFFORT_ROW_H: f32 = 29.0;
const EFFORT_DETAIL_LINE_H: f32 = 18.0;
/// `EFFORT` header (16) + gap (4) + pills (29) + gap (6) + one caption line (14) + bottom (3).
/// Extra wrapped lines each add `EFFORT_DETAIL_LINE_H` (GPUI's 11 pt line box is ~18 pt).
const EFFORT_SECTION_BASE_H: f32 = 72.0;
const PLAIN_ROW_H: f32 = 24.0;
const EFFORT_GAP: f32 = 5.0;

/// Number of caption lines the selected effort level needs at the 284 pt content width
/// (`Fast` and `Thorough` wrap to two lines; `Balanced` is one line).
pub fn detail_line_count(effort: EffortLevel) -> usize {
    match effort {
        EffortLevel::Balanced => 1,
        EffortLevel::Fast | EffortLevel::Thorough => 2,
    }
}

/// Whether the popover's `SESSION` section shows the `Stop` row: whenever a task is running
/// or the live pose is thinking/acting (matches Swift's `Session.showsStop`).
pub fn popover_shows_stop(state: &CueAppState) -> bool {
    state.task_running || matches!(state.settings.pose, CuePose::Thinking | CuePose::Acting)
}

/// Card face height for `effort` with an optional `Stop` row (excludes the shadow and caret).
pub fn popover_face_height_for(effort: EffortLevel, show_stop: bool) -> f32 {
    let extra_lines = detail_line_count(effort).saturating_sub(1) as f32;
    let stop_row = if show_stop { PLAIN_ROW_H } else { 0.0 };
    CARD_PAD_TOP
        + HEADER_H
        + SEPARATOR_H
        + (SECTION_HEADER_H + ICON_ROW_H)
        + stop_row
        + SEPARATOR_H
        + (EFFORT_SECTION_BASE_H + extra_lines * EFFORT_DETAIL_LINE_H)
        + SEPARATOR_H
        + (SECTION_HEADER_H + ICON_ROW_H)
        + SEPARATOR_H
        + PLAIN_ROW_H * 4.0
        + CARD_PAD_BOTTOM
}

/// Card face height for `effort` when no task is working (excludes the shadow/caret strips).
#[allow(dead_code)]
pub fn popover_face_height(effort: EffortLevel) -> f32 {
    popover_face_height_for(effort, false)
}

/// Full borderless GPUI window size `(width, height)` for `effort` with an optional `Stop` row.
pub fn popover_window_size_for(effort: EffortLevel, show_stop: bool) -> (f32, f32) {
    (
        POPOVER_OUTER_WIDTH,
        POPOVER_CARET_HEIGHT + popover_face_height_for(effort, show_stop) + POPOVER_SHADOW,
    )
}

/// Full borderless GPUI window size `(width, height)` for the idle popover at `effort`.
#[allow(dead_code)]
pub fn popover_window_size(effort: EffortLevel) -> (f32, f32) {
    popover_window_size_for(effort, false)
}

/// Card face height including the update banner for `state.update.phase` (excludes shadow/caret).
pub fn popover_face_height_for_state(state: &CueAppState) -> f32 {
    popover_face_height_for(state.effort, popover_shows_stop(state))
        + popover_update_banner_extra_height(&state.update.phase)
}

/// Full borderless GPUI window size `(width, height)` for `state`, including the update banner
/// when an update is being checked, offered, downloaded, verified, staged, installed or reported.
pub fn popover_window_size_for_state(state: &CueAppState) -> (f32, f32) {
    (
        POPOVER_OUTER_WIDTH,
        POPOVER_CARET_HEIGHT + popover_face_height_for_state(state) + POPOVER_SHADOW,
    )
}

/// Shortens a task command for the header subtitle the same way Swift's `shortTask` does:
/// newlines collapse to spaces, commands over `max_len` characters are cut at a word boundary
/// (or hard-cut when no word break exists) and end with an ellipsis. Empty commands return
/// `None` so the caller can fall back to the plain pose status.
pub fn short_task(command: &str, max_len: usize) -> Option<String> {
    let clean = command.replace(['\r', '\n'], " ");
    let clean = clean.trim();
    if clean.is_empty() {
        return None;
    }
    if clean.chars().count() <= max_len {
        return Some(clean.to_string());
    }
    let cut: String = clean.chars().take(max_len).collect();
    let word_end = cut.rfind(' ').map(|index| &cut[..index]).unwrap_or(&cut);
    let trimmed = word_end
        .trim_matches(|c: char| c.is_whitespace() || c.is_ascii_punctuation())
        .to_string();
    let head = if trimmed.is_empty() { cut } else { trimmed };
    Some(format!("{head}…"))
}

/// Live popover header subtitle. While a task is working (pose `Thinking`/`Acting`, or
/// `task_running` on an otherwise idle pose) and listening is enabled, shows
/// `Working: <short task>`; more urgent poses (`Confirming`, `Paused`, `Error`, `Listening`)
/// and listening-off keep their canonical `popover_status_line`.
pub fn popover_status_text(state: &CueAppState, active_task: Option<&str>) -> String {
    let pose = state.settings.pose;
    let working = state.task_running || matches!(pose, CuePose::Thinking | CuePose::Acting);
    let task_pose = matches!(pose, CuePose::Thinking | CuePose::Acting | CuePose::Resting);
    if state.wake_word_enabled && working && task_pose {
        if let Some(task) = active_task.and_then(|task| short_task(task, 34)) {
            return format!("Working: {task}");
        }
        return "Working…".to_string();
    }
    state.popover_status_line()
}

/// Where the borderless popover window should sit, in the display's local top-left points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PopoverPlacement {
    /// Left edge of the popover window (includes the hard shadow strip).
    pub origin_x: f32,
    /// Top edge of the popover window; the caret tip touches the menu bar item's bottom.
    pub origin_y: f32,
    /// Horizontal center of the upward pointer caret inside the window.
    pub caret_x: f32,
}

/// Pure placement solver: anchors the popover directly beneath the status item icon
/// (`anchor_x`, `anchor_y` = bottom-center of the button in display-local top-left points),
/// clamped inside `display` `(x, y, width, height)` so the card never leaves the screen.
pub fn popover_placement(
    anchor_x: f64,
    anchor_y: f64,
    size: (f32, f32),
    display: (f64, f64, f64, f64),
) -> PopoverPlacement {
    let (win_w, win_h) = (size.0 as f64, size.1 as f64);
    let (disp_x, disp_y, disp_w, disp_h) = display;
    let edge = 6.0_f64;
    let min_x = disp_x + edge;
    let max_x = (disp_x + disp_w - win_w - edge).max(min_x);
    let origin_x = (anchor_x - win_w * 0.5).clamp(min_x, max_x);
    let min_y = disp_y + edge;
    let max_y = (disp_y + disp_h - win_h - edge).max(min_y);
    let origin_y = (anchor_y - 1.0).clamp(min_y, max_y);
    let caret_min =
        POPOVER_RADIUS as f64 + POPOVER_CARET_WIDTH as f64 * 0.5 + HIGHLIGHT_INSET as f64;
    let caret_max = POPOVER_OUTER_WIDTH as f64
        - POPOVER_SHADOW as f64
        - POPOVER_RADIUS as f64
        - POPOVER_CARET_WIDTH as f64 * 0.5
        - HIGHLIGHT_INSET as f64;
    let caret_x = (anchor_x - origin_x).clamp(caret_min, caret_max) as f32;
    PopoverPlacement {
        origin_x: origin_x as f32,
        origin_y: origin_y as f32,
        caret_x,
    }
}

// ---------------------------------------------------------------------------
// Render entry point
// ---------------------------------------------------------------------------

/// Renders the full Scribble menu bar popover card (transparent background outside the card,
/// hard checker shadow, wobbly ink border, upward pointer caret at `caret_x`).
pub fn render_menu_popover(
    app: &ScribbleApp,
    actions: &AppActions,
    caret_x: f32,
) -> gpui::Stateful<Div> {
    let state = &app.state;
    let palette = ScribblePalette::for_mode(state.settings.theme);
    let show_stop = popover_shows_stop(state);
    let face_h = popover_face_height_for_state(state);
    let outer_h = face_h + POPOVER_SHADOW;
    let status = popover_status_text(state, app.popover_active_task());

    let mut body = div()
        .w_full()
        .h_full()
        .flex()
        .flex_col()
        .px(px(CONTENT_INSET))
        .pt(px(CARD_PAD_TOP))
        .pb(px(CARD_PAD_BOTTOM))
        .child(header_row(state, palette, actions, &status))
        .child(separator(palette))
        .child(section_header("SESSION", palette));
    if show_stop {
        body = body.child(stop_row(palette, actions));
    }
    let body = body
        .child(session_row(state, palette, actions))
        .child(separator(palette))
        .child(effort_section(state, palette, actions))
        .child(separator(palette))
        .child(section_header("MODEL", palette))
        .child(model_row(state, palette, actions))
        .child(separator(palette));
    // Update banner (Aere Browser's sidebar update card, in the menu bar popover): shown between
    // MODEL and the action rows whenever the updater has something to say.
    let body = match render_update_banner(state, palette, app.reduce_motion, actions) {
        Some(banner) => body
            .child(banner)
            .child(separator(palette))
            .child(action_rows(state, palette, actions)),
        None => body.child(action_rows(state, palette, actions)),
    };

    let card = div()
        .absolute()
        .left(px(0.0))
        .top(px(POPOVER_CARET_HEIGHT))
        .w(px(POPOVER_OUTER_WIDTH))
        .h(px(outer_h))
        .child(scribble_surface(
            POPOVER_RADIUS,
            POPOVER_SHADOW,
            ScribbleMetrics::LINE,
            0.0,
            "cue.menubar.panel",
            palette.card,
            palette.ink,
            palette.ink,
            Some(POPOVER_OUTER_WIDTH),
            Some(outer_h),
            body,
        ));

    div()
        .id("cue-menu-popover")
        .relative()
        .w(px(POPOVER_OUTER_WIDTH))
        .h(px(POPOVER_CARET_HEIGHT + outer_h))
        .text_color(palette.ink)
        .child(card)
        .child(caret_layer(caret_x, palette))
}

// ---------------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------------

fn header_row(
    state: &CueAppState,
    palette: ScribblePalette,
    actions: &AppActions,
    status: &str,
) -> Div {
    let pose = state.popover_mascot_pose();
    let mut row = div()
        .w_full()
        .h(px(HEADER_H))
        .flex()
        .flex_row()
        .items_center()
        .gap(px(10.0))
        .child(render_cue_mark(pose, palette, 36.0))
        .child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_w_0()
                .justify_center()
                .child(
                    div()
                        .font_family("Georgia")
                        .font_weight(FontWeight::BOLD)
                        .italic()
                        .text_size(px(16.0))
                        .text_color(palette.ink)
                        .child("Cue"),
                )
                .child(
                    div()
                        .w_full()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .text_ellipsis()
                        .text_size(px(11.0))
                        .text_color(palette.muted_ink)
                        .child(SharedString::from(status.to_string())),
                ),
        );
    if state.settings.live_dangerously {
        row = row.child(live_dangerously_badge(palette, actions));
    }
    row.child(power_checkbox(state.wake_word_enabled, palette, actions))
}

/// Clickable `⚡ LIVE` chip shown while "I like to live dangerously" is enabled. Toggling it
/// goes through the same persisted + tray-synced path as the Settings switch.
fn live_dangerously_badge(palette: ScribblePalette, actions: &AppActions) -> gpui::Stateful<Div> {
    div()
        .id("cue-popover-live-dangerously")
        .cursor_pointer()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .h(px(18.0))
        .px(px(6.0))
        .rounded(px(4.0))
        .border(px(1.0))
        .border_color(palette.vermilion)
        .bg(palette.vermilion_soft)
        .font_family("Menlo")
        .font_weight(FontWeight::BOLD)
        .text_size(px(9.5))
        .text_color(palette.vermilion)
        .child("⚡ LIVE")
        .on_click(actions.click(|this, _window, cx| {
            this.toggle_live_dangerously();
            cx.notify();
        }))
}

/// `CueScribbleToggleStyle`: a 16×16 wobbly checkbox inside a 24×24 hit target.
/// Off: `paper` fill + `1.1 pt` wobbly ink box. On: `ink` fill, `2 pt` checker shadow,
/// `1.75 pt` wobbly ink box, and a hand-drawn `onInk` checkmark.
fn power_checkbox(on: bool, palette: ScribblePalette, actions: &AppActions) -> gpui::Stateful<Div> {
    let seed = scribble_seed("cue.toggle");
    let box_shape =
        WobblyRect::uniform(0.0, 0.0, 16.0, 16.0, ScribbleMetrics::TOGGLE_CORNER_RADIUS);
    div()
        .id("cue-popover-power")
        .cursor_pointer()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .w(px(24.0))
        .h(px(24.0))
        .rounded(px(6.0))
        .on_click(actions.click(|this, _window, cx| this.menu_popover_toggle_power(cx)))
        .child(
            div()
                .relative()
                .w(px(18.0))
                .h(px(18.0))
                .when(on, |d| {
                    d.child(div().absolute().inset_0().child(checker_shadow_canvas(
                        4.0,
                        ScribbleMetrics::TOGGLE_SHADOW_OFFSET,
                        palette.ink,
                    )))
                })
                .child(
                    div()
                        .absolute()
                        .top(px(0.0))
                        .left(px(0.0))
                        .w(px(16.0))
                        .h(px(16.0))
                        .rounded(px(4.0))
                        .bg(if on { palette.ink } else { palette.paper }),
                )
                .child(div().absolute().inset_0().child(wobbly_outline_canvas(
                    box_shape,
                    ScribbleMetrics::TOGGLE_WOBBLE,
                    false,
                    seed,
                    if on {
                        ScribbleMetrics::LINE
                    } else {
                        ScribbleMetrics::HAIRLINE
                    },
                    palette.ink,
                )))
                .when(on, |d| {
                    d.child(
                        div()
                            .absolute()
                            .top(px(2.0))
                            .left(px(2.0))
                            .w(px(12.0))
                            .h(px(12.0))
                            .child(checkmark_canvas(palette.on_ink, seed.wrapping_add(3))),
                    )
                }),
        )
}

fn checkmark_canvas(color: Hsla, seed: u64) -> Div {
    div().size_full().child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                let pts = scribble_pen::checkmark((0.0, 0.0, 12.0, 12.0), 0.25, seed);
                let mut builder = PathBuilder::fill().with_style(stroke_style(
                    2.0,
                    LineCap::Round,
                    LineJoin::Round,
                ));
                if let Some(first) = pts.first() {
                    builder.move_to(bounds.origin + point(px(first.0), px(first.1)));
                    for p in pts.iter().skip(1) {
                        builder.line_to(bounds.origin + point(px(p.0), px(p.1)));
                    }
                }
                if let Ok(path) = builder.build() {
                    window.paint_path(path, color);
                }
            },
        )
        .size_full(),
    )
}

// ---------------------------------------------------------------------------
// Sections, separators and rows
// ---------------------------------------------------------------------------

fn separator(palette: ScribblePalette) -> Div {
    div()
        .w_full()
        .h(px(SEPARATOR_H))
        .flex()
        .items_center()
        .child(div().w_full().h(px(1.0)).bg(palette.ink_faint))
}

fn section_header(title: &'static str, palette: ScribblePalette) -> Div {
    div()
        .w_full()
        .h(px(SECTION_HEADER_H))
        .flex()
        .items_center()
        .child(
            div()
                .font_family("Menlo")
                .font_weight(FontWeight::BOLD)
                .text_size(px(10.0))
                .text_color(palette.muted_ink)
                .child(SharedString::from(title.to_ascii_uppercase())),
        )
}

/// Shared hover-able row container: extends `5 pt` into the card padding on both sides
/// (`PanelMetrics.highlightInset`), matching Swift's hand-drawn `PanelHighlight`.
fn highlight_row(id: &'static str, palette: ScribblePalette) -> gpui::Stateful<Div> {
    div()
        .id(id)
        .cursor_pointer()
        .mx(px(-HIGHLIGHT_INSET))
        .px(px(HIGHLIGHT_INSET))
        .rounded(px(6.0))
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(palette.ink.opacity(0.0))
        .hover(move |style| style.bg(palette.paper).border_color(palette.ink))
}

/// `Stop` row shown above `New Session` while Cue is working (Swift `row: .stop`).
fn stop_row(palette: ScribblePalette, actions: &AppActions) -> gpui::Stateful<Div> {
    highlight_row("cue-popover-stop", palette)
        .h(px(PLAIN_ROW_H))
        .flex()
        .flex_row()
        .items_center()
        .gap(px(8.0))
        .on_click(actions.click(|this, _window, cx| this.menu_popover_stop_task(cx)))
        .child(
            div()
                .relative()
                .flex_shrink_0()
                .w(px(22.0))
                .h(px(22.0))
                .child(
                    div()
                        .absolute()
                        .left(px(5.0))
                        .top(px(5.0))
                        .w(px(12.0))
                        .h(px(12.0))
                        .rounded(px(6.0))
                        .bg(palette.vermilion),
                )
                .child(
                    div()
                        .absolute()
                        .left(px(8.5))
                        .top(px(8.5))
                        .w(px(5.0))
                        .h(px(5.0))
                        .rounded(px(1.0))
                        .bg(palette.on_accent),
                ),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .text_size(px(12.5))
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette.ink)
                .child("Stop"),
        )
        .child(
            div()
                .flex_shrink_0()
                .font_family("Menlo")
                .text_size(px(11.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette.muted_ink)
                .child("Esc Esc"),
        )
}

fn session_row(
    state: &CueAppState,
    palette: ScribblePalette,
    actions: &AppActions,
) -> gpui::Stateful<Div> {
    let label = state.session_state_label();
    highlight_row("cue-popover-session", palette)
        .h(px(ICON_ROW_H))
        .flex()
        .flex_row()
        .items_center()
        .gap(px(8.0))
        .on_click(actions.click(|this, _window, cx| this.menu_popover_start_new_session(cx)))
        .child(icon_tile(PopoverIcon::Chat, palette))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .whitespace_nowrap()
                .text_ellipsis()
                .text_size(px(12.5))
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette.ink)
                .child(SharedString::from(label)),
        )
        .child(
            div()
                .flex_shrink_0()
                .text_size(px(11.5))
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette.muted_ink)
                .child("New Session"),
        )
}

fn effort_section(state: &CueAppState, palette: ScribblePalette, actions: &AppActions) -> Div {
    let selected = state.effort;
    let lines = detail_line_count(selected);
    let section_h = EFFORT_SECTION_BASE_H + (lines.saturating_sub(1) as f32) * EFFORT_DETAIL_LINE_H;

    let mut pills = div()
        .relative()
        .w_full()
        .h(px(EFFORT_ROW_H))
        .flex()
        .flex_row()
        .gap(px(EFFORT_GAP));

    for level in EffortLevel::ALL {
        let is_selected = level == selected;
        let label = div()
            .flex()
            .items_center()
            .justify_center()
            .w_full()
            .h_full()
            .text_size(px(12.0))
            .font_weight(if is_selected {
                FontWeight::BOLD
            } else {
                FontWeight::MEDIUM
            })
            .text_color(if is_selected {
                palette.on_ink
            } else {
                palette.ink
            })
            .child(level.label());
        let pill = scribble_surface(
            ScribbleMetrics::COMPACT_CORNER_RADIUS,
            ScribbleMetrics::COMPACT_SHADOW_OFFSET,
            ScribbleMetrics::LINE,
            0.0,
            level.seed_key(),
            if is_selected {
                palette.ink
            } else {
                palette.card
            },
            palette.ink,
            palette.ink,
            None,
            Some(EFFORT_ROW_H),
            label,
        );
        pills = pills.child(
            div()
                .id(level_id(level))
                .cursor_pointer()
                .flex_1()
                .min_w_0()
                .h(px(EFFORT_ROW_H))
                .on_click(
                    actions.click(move |this, _window, cx| this.menu_popover_set_effort(level, cx)),
                )
                .child(pill),
        );
    }

    // Hand-drawn red marker arcs around the selected pill (drawn over the pills row and
    // allowed to poke 5 pt outside it, exactly like Swift's overflowed `CueScribblePen.loop`).
    pills = pills.child(
        div()
            .absolute()
            .inset_0()
            .child(
                canvas(
                    |_bounds, _window, _cx| {},
                    move |bounds, (), window, _cx| {
                        paint_effort_loop(bounds, selected, palette, window);
                    },
                )
                .size_full(),
            )
            .id("cue-popover-effort-loop"),
    );

    div()
        .w_full()
        .h(px(section_h))
        .flex()
        .flex_col()
        .child(section_header("EFFORT", palette))
        .child(div().w_full().h(px(4.0)))
        .child(pills)
        .child(div().w_full().h(px(6.0)))
        .child(
            div()
                .w_full()
                .h(px(lines as f32 * EFFORT_DETAIL_LINE_H))
                .overflow_hidden()
                .text_size(px(11.0))
                .text_color(palette.muted_ink)
                .child(selected.detail()),
        )
}

fn level_id(level: EffortLevel) -> &'static str {
    match level {
        EffortLevel::Fast => "cue-popover-effort-fast",
        EffortLevel::Balanced => "cue-popover-effort-balanced",
        EffortLevel::Thorough => "cue-popover-effort-thorough",
    }
}

fn paint_effort_loop(
    bounds: Bounds<Pixels>,
    selected: EffortLevel,
    palette: ScribblePalette,
    window: &mut Window,
) {
    let total_w = bounds.size.width.as_f32();
    let total_h = bounds.size.height.as_f32();
    if total_w < 30.0 || total_h < 10.0 {
        return;
    }
    let pill_w = (total_w - EFFORT_GAP * 2.0) / 3.0;
    let index = EffortLevel::ALL
        .iter()
        .position(|level| *level == selected)
        .unwrap_or(1) as f32;
    let cx = index * (pill_w + EFFORT_GAP) + pill_w * 0.5;
    let cy = total_h * 0.5;
    let rx = pill_w * 0.5 + 5.5;
    let ry = total_h * 0.5 + 5.0;
    let seed = scribble_seed(selected.seed_key()).wrapping_add(77);
    let gap_angle = 0.16_f32 * PI;
    let origin = bounds.origin;

    let mut builder = PathBuilder::fill().with_style(stroke_style(
        ScribbleMetrics::MARKER,
        LineCap::Round,
        LineJoin::Round,
    ));
    // Two broken arcs (gaps centered at top and bottom), like Swift's overshooting marker loop.
    for (start, end) in [
        (-FRAC_PI_2 + gap_angle, FRAC_PI_2 - gap_angle),
        (FRAC_PI_2 + gap_angle, 3.0 * FRAC_PI_2 - gap_angle),
    ] {
        let steps = 26usize;
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let angle = start + (end - start) * t;
            let wobble = 1.0 + scribble_pen::noise(t * 7.5, seed) * (0.9 / rx.min(ry).max(10.0));
            let x = cx + angle.cos() * rx * wobble;
            let y = cy + angle.sin() * ry * wobble;
            if i == 0 {
                builder.move_to(origin + point(px(x), px(y)));
            } else {
                builder.line_to(origin + point(px(x), px(y)));
            }
        }
    }
    if let Ok(path) = builder.build() {
        window.paint_path(path, palette.vermilion);
    }
}

fn model_row(
    state: &CueAppState,
    palette: ScribblePalette,
    actions: &AppActions,
) -> gpui::Stateful<Div> {
    let title = state.model_title();
    highlight_row("cue-popover-model", palette)
        .h(px(ICON_ROW_H))
        .flex()
        .flex_row()
        .items_center()
        .gap(px(8.0))
        .on_click(
            actions.click(|this, _window, cx| {
                this.menu_popover_command(PopoverCommand::ModelKeys, cx)
            }),
        )
        .child(icon_tile(PopoverIcon::Chip, palette))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .whitespace_nowrap()
                .text_ellipsis()
                .text_size(px(12.5))
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette.ink)
                .child(SharedString::from(title)),
        )
        .child(chevron_up_down_canvas(palette.muted_ink))
}

fn action_rows(state: &CueAppState, palette: ScribblePalette, actions: &AppActions) -> Div {
    let spend = state.popover_spend_label();
    div()
        .w_full()
        .flex()
        .flex_col()
        .child(action_row(
            "cue-popover-command-bar",
            "Command Bar",
            Some("⌥Space".to_string()),
            true,
            palette,
            actions.click(|this, _window, cx| {
                this.menu_popover_command(PopoverCommand::CommandBar, cx)
            }),
        ))
        .child(action_row(
            "cue-popover-activity",
            "Activity…",
            Some(spend),
            false,
            palette,
            actions
                .click(|this, _window, cx| this.menu_popover_command(PopoverCommand::Activity, cx)),
        ))
        .child(action_row(
            "cue-popover-settings",
            "Settings…",
            Some("⌘,".to_string()),
            true,
            palette,
            actions
                .click(|this, _window, cx| this.menu_popover_command(PopoverCommand::Settings, cx)),
        ))
        .child(action_row(
            "cue-popover-quit",
            "Quit Cue",
            Some("⌘Q".to_string()),
            true,
            palette,
            actions.click(|this, _window, cx| this.menu_popover_command(PopoverCommand::Quit, cx)),
        ))
}

fn action_row(
    id: &'static str,
    title: &'static str,
    trailing: Option<String>,
    is_shortcut: bool,
    palette: ScribblePalette,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> gpui::Stateful<Div> {
    let mut row = highlight_row(id, palette)
        .h(px(PLAIN_ROW_H))
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(8.0))
        .on_click(on_click)
        .child(
            div()
                .text_size(px(12.5))
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette.ink)
                .child(title),
        );
    if let Some(trailing) = trailing {
        let mut label = div()
            .flex_shrink_0()
            .text_size(px(if is_shortcut { 11.0 } else { 11.5 }))
            .font_weight(FontWeight::MEDIUM)
            .text_color(palette.muted_ink)
            .child(trailing);
        if is_shortcut {
            label = label.font_family("Menlo");
        }
        row = row.child(label);
    }
    row
}

// ---------------------------------------------------------------------------
// Pointer caret
// ---------------------------------------------------------------------------

fn caret_layer(caret_x: f32, palette: ScribblePalette) -> Div {
    div().absolute().inset_0().child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                let origin = bounds.origin;
                let apex = (caret_x, 1.0_f32);
                let half = POPOVER_CARET_WIDTH * 0.5;
                let base_y = POPOVER_CARET_HEIGHT + 1.2;
                let left = (caret_x - half, base_y);
                let right = (caret_x + half, base_y);

                // Paper fill; the 1.2 pt overlap hides the card's top border under the caret.
                let mut fill = PathBuilder::fill();
                fill.move_to(origin + point(px(apex.0), px(apex.1)));
                fill.line_to(origin + point(px(left.0), px(left.1)));
                fill.line_to(origin + point(px(right.0), px(right.1)));
                fill.close();
                if let Ok(path) = fill.build() {
                    window.paint_path(path, palette.card);
                }

                // Wobbly ink strokes along both caret edges.
                let mut stroke = PathBuilder::fill().with_style(stroke_style(
                    ScribbleMetrics::LINE,
                    LineCap::Round,
                    LineJoin::Round,
                ));
                for (from, to, seed_key) in [
                    (left, apex, "cue.menubar.caret.l"),
                    (apex, right, "cue.menubar.caret.r"),
                ] {
                    let pts =
                        scribble_pen::line_points(from, to, 0.25, scribble_seed(seed_key), 6.0);
                    if let Some(first) = pts.first() {
                        stroke.move_to(origin + point(px(first.0), px(first.1)));
                        for p in pts.iter().skip(1) {
                            stroke.line_to(origin + point(px(p.0), px(p.1)));
                        }
                    }
                }
                if let Ok(path) = stroke.build() {
                    window.paint_path(path, palette.ink);
                }
            },
        )
        .size_full(),
    )
}

// ---------------------------------------------------------------------------
// Icon tiles (22×22 dark rounded squares with onInk glyphs)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PopoverIcon {
    /// Two overlapping speech bubbles (`SESSION`).
    Chat,
    /// CPU chip (`MODEL`).
    Chip,
}

fn icon_tile(kind: PopoverIcon, palette: ScribblePalette) -> Div {
    div().flex_shrink_0().w(px(22.0)).h(px(22.0)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                paint_icon_tile(bounds, kind, palette, window);
            },
        )
        .size_full(),
    )
}

fn paint_icon_tile(
    bounds: Bounds<Pixels>,
    kind: PopoverIcon,
    palette: ScribblePalette,
    window: &mut Window,
) {
    let origin = bounds.origin;
    let abs = |x: f32, y: f32| origin + point(px(x), px(y));

    // Ink tile (radius 6, 22×22).
    let mut tile = PathBuilder::fill();
    push_rounded_rect(&mut tile, origin, 0.0, 0.0, 22.0, 22.0, 6.0);
    if let Ok(path) = tile.build() {
        window.paint_path(path, palette.ink);
    }

    match kind {
        PopoverIcon::Chat => {
            // Back bubble (top-right), slightly recessed.
            let mut back = PathBuilder::fill();
            push_rounded_rect(&mut back, origin, 8.4, 4.2, 9.8, 7.2, 2.3);
            if let Ok(path) = back.build() {
                window.paint_path(path, palette.on_ink.opacity(0.62));
            }
            // Front bubble (bottom-left) with a small speech tail.
            let mut front = PathBuilder::fill();
            push_rounded_rect(&mut front, origin, 3.4, 7.4, 10.8, 8.0, 2.5);
            front.move_to(abs(5.3, 14.8));
            front.line_to(abs(4.2, 18.2));
            front.line_to(abs(8.4, 15.2));
            front.close();
            if let Ok(path) = front.build() {
                window.paint_path(path, palette.on_ink);
            }
        }
        PopoverIcon::Chip => {
            // Outer chip body outline.
            let mut body =
                PathBuilder::fill().with_style(stroke_style(1.5, LineCap::Round, LineJoin::Round));
            push_rounded_rect_stroke(&mut body, origin, 6.2, 6.2, 9.6, 9.6, 2.0);
            if let Ok(path) = body.build() {
                window.paint_path(path, palette.on_ink);
            }
            // Inner die.
            let mut die = PathBuilder::fill();
            push_rounded_rect(&mut die, origin, 9.3, 9.3, 3.4, 3.4, 0.9);
            if let Ok(path) = die.build() {
                window.paint_path(path, palette.on_ink);
            }
            // Pins on all four sides.
            let mut pins =
                PathBuilder::fill().with_style(stroke_style(1.5, LineCap::Round, LineJoin::Round));
            for offset in [8.4_f32, 13.6_f32] {
                pins.move_to(abs(4.0, offset));
                pins.line_to(abs(6.2, offset));
                pins.move_to(abs(15.8, offset));
                pins.line_to(abs(18.0, offset));
                pins.move_to(abs(offset, 4.0));
                pins.line_to(abs(offset, 6.2));
                pins.move_to(abs(offset, 15.8));
                pins.line_to(abs(offset, 18.0));
            }
            if let Ok(path) = pins.build() {
                window.paint_path(path, palette.on_ink);
            }
        }
    }
}

fn chevron_up_down_canvas(color: Hsla) -> Div {
    div().flex_shrink_0().w(px(12.0)).h(px(14.0)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                let origin = bounds.origin;
                let abs = |x: f32, y: f32| origin + point(px(x), px(y));
                let mut builder = PathBuilder::fill().with_style(stroke_style(
                    1.6,
                    LineCap::Round,
                    LineJoin::Round,
                ));
                for (top_y, mid_y) in [(4.0_f32, 1.0_f32), (10.0_f32, 13.0_f32)] {
                    builder.move_to(abs(1.8, top_y));
                    builder.line_to(abs(6.0, mid_y));
                    builder.line_to(abs(10.2, top_y));
                }
                if let Ok(path) = builder.build() {
                    window.paint_path(path, color);
                }
            },
        )
        .size_full(),
    )
}

// ---------------------------------------------------------------------------
// Path helpers
// ---------------------------------------------------------------------------

fn stroke_style(width: f32, cap: LineCap, join: LineJoin) -> PathStyle {
    PathStyle::Stroke(StrokeOptions {
        line_width: width.max(0.05),
        line_cap: cap,
        line_join: join,
        miter_limit: 4.0,
    })
}

/// Appends a clockwise rounded-rectangle sub-path to `builder`.
fn push_rounded_rect(
    builder: &mut PathBuilder,
    origin: Point<Pixels>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
) {
    let r = r.min(w * 0.5).min(h * 0.5);
    let p = |px_: f32, py_: f32| origin + point(px(px_), px(py_));
    builder.move_to(p(x + r, y));
    builder.line_to(p(x + w - r, y));
    builder.curve_to(p(x + w, y + r), p(x + w, y));
    builder.line_to(p(x + w, y + h - r));
    builder.curve_to(p(x + w - r, y + h), p(x + w, y + h));
    builder.line_to(p(x + r, y + h));
    builder.curve_to(p(x, y + h - r), p(x, y + h));
    builder.line_to(p(x, y + r));
    builder.curve_to(p(x + r, y), p(x, y));
    builder.close();
}

/// Appends an open rounded-rectangle outline (stroked by `builder`'s style).
fn push_rounded_rect_stroke(
    builder: &mut PathBuilder,
    origin: Point<Pixels>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
) {
    let r = r.min(w * 0.5).min(h * 0.5);
    let p = |px_: f32, py_: f32| origin + point(px(px_), px(py_));
    builder.move_to(p(x + r, y));
    builder.line_to(p(x + w - r, y));
    builder.curve_to(p(x + w, y + r), p(x + w, y));
    builder.line_to(p(x + w, y + h - r));
    builder.curve_to(p(x + w - r, y + h), p(x + w, y + h));
    builder.line_to(p(x + r, y + h));
    builder.curve_to(p(x, y + h - r), p(x, y + h));
    builder.line_to(p(x, y + r));
    builder.curve_to(p(x + r, y), p(x, y));
    builder.close();
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn popover_geometry_matches_swift_panel_metrics() {
        assert_eq!(POPOVER_WIDTH, 312.0);
        assert_eq!(POPOVER_OUTER_WIDTH, 315.0);
        assert_eq!(POPOVER_SHADOW, 3.0);
        assert_eq!(POPOVER_CARET_HEIGHT, 10.0);
        assert_eq!(POPOVER_RADIUS, 12.0);

        // Balanced (one caption line) — 359 pt face + 3 pt shadow + 10 pt caret = 372 pt window.
        assert_eq!(detail_line_count(EffortLevel::Balanced), 1);
        assert_eq!(popover_face_height(EffortLevel::Balanced), 359.0);
        assert_eq!(popover_window_size(EffortLevel::Balanced), (315.0, 372.0));
        // Fast / Thorough wrap to two caption lines (+18 pt for GPUI's 11 pt line box).
        assert_eq!(detail_line_count(EffortLevel::Fast), 2);
        assert_eq!(detail_line_count(EffortLevel::Thorough), 2);
        assert_eq!(popover_face_height(EffortLevel::Fast), 377.0);
        assert_eq!(popover_window_size(EffortLevel::Thorough), (315.0, 390.0));
    }

    #[test]
    fn update_banner_grows_the_popover_only_while_an_update_is_showing() {
        use crate::update_card::{
            UPDATE_BANNER_PAD_BOTTOM, UPDATE_BANNER_PAD_TOP, UPDATE_BANNER_PROGRESS_H,
            UPDATE_BANNER_ROW_H, UPDATE_BANNER_SEPARATOR_H, popover_update_banner_extra_height,
        };
        use cue_core::{AppVersion, ReleaseInfo, UpdatePhase};

        let mut state = CueAppState::default();
        // Idle: banner height is zero and the popover keeps its canonical geometry.
        assert_eq!(state.effort, EffortLevel::Balanced);
        assert_eq!(popover_window_size_for_state(&state), (315.0, 372.0));
        assert_eq!(popover_face_height_for_state(&state), 359.0);

        let release = ReleaseInfo {
            version: AppVersion::parse("v0.2.0").unwrap(),
            tag_name: "v0.2.0".to_string(),
            name: "Aere Cue v0.2.0".to_string(),
            notes: "Faster ink.".to_string(),
            html_url: "https://example.test/tag".to_string(),
            published_at: None,
            prerelease: false,
            asset_name: "Cue-v0.2.0-macos-arm64.dmg".to_string(),
            asset_download_url: "https://example.test/Cue.dmg".to_string(),
            asset_size: 10,
            sha256sums_download_url: None,
        };

        // Text-only phases add separator + paddings + one row = 45 pt.
        state.update.phase = UpdatePhase::Available {
            release: release.clone(),
        };
        assert_eq!(
            popover_update_banner_extra_height(&state.update.phase),
            45.0
        );
        assert_eq!(
            45.0,
            UPDATE_BANNER_SEPARATOR_H
                + UPDATE_BANNER_PAD_TOP
                + UPDATE_BANNER_ROW_H
                + UPDATE_BANNER_PAD_BOTTOM
        );
        assert_eq!(popover_face_height_for_state(&state), 404.0);
        assert_eq!(popover_window_size_for_state(&state), (315.0, 417.0));

        // Downloading adds the inked progress line (+9 pt).
        state.update.phase = UpdatePhase::Downloading {
            release,
            progress: Some(0.25),
        };
        assert_eq!(
            popover_update_banner_extra_height(&state.update.phase),
            54.0
        );
        assert_eq!(54.0, 45.0 + UPDATE_BANNER_PROGRESS_H);
        assert_eq!(popover_face_height_for_state(&state), 413.0);
        assert_eq!(popover_window_size_for_state(&state), (315.0, 426.0));

        // The Stop row and the banner stack additively.
        state.task_running = true;
        assert_eq!(popover_face_height_for_state(&state), 413.0 + 24.0);
        state.update.phase = UpdatePhase::Idle;
        assert_eq!(
            popover_window_size_for_state(&state),
            popover_window_size_for(EffortLevel::Balanced, true)
        );
        // Window width never changes.
        assert_eq!(popover_window_size_for_state(&state).0, 315.0);
    }

    #[test]
    fn placement_anchors_card_beneath_icon_and_clamps_to_display() {
        let size = popover_window_size(EffortLevel::Balanced);
        let display = (0.0, 0.0, 1512.0, 982.0);

        // Icon bottom-center at x=1208, y=37 (notched menu bar).
        let place = popover_placement(1208.0, 37.0, size, display);
        assert_eq!(place.origin_x, 1208.0 - 315.0 / 2.0);
        assert_eq!(place.origin_y, 36.0);
        assert_eq!(place.caret_x, 315.0 / 2.0);

        // Far right: card clamps inside the display and the caret slides toward the icon.
        let right = popover_placement(1495.0, 37.0, size, display);
        assert_eq!(right.origin_x, 1512.0 - 315.0 - 6.0);
        assert!(right.caret_x > 315.0 / 2.0);
        assert!(right.caret_x <= 315.0 - 3.0 - 12.0 - 8.5 - 5.0 + 1e-4);

        // Far left: card clamps to the left margin and the caret stays inside the rounded corner.
        let left = popover_placement(5.0, 37.0, size, display);
        assert_eq!(left.origin_x, 6.0);
        assert!(left.caret_x >= 12.0 + 8.5 + 5.0 - 1e-4);

        // Secondary display left of the primary (negative local origin is handled by the caller,
        // here display-local coordinates still clamp inside the given display rect).
        let off_display = popover_placement(40.0, 30.0, size, (-1920.0, 0.0, 1920.0, 1080.0));
        assert!(off_display.origin_x >= -1920.0 + 6.0);
        assert!(off_display.origin_y >= 6.0);
    }

    #[test]
    fn stop_row_adds_one_plain_row_and_only_shows_while_working() {
        // Idle geometry is unchanged.
        assert_eq!(popover_face_height_for(EffortLevel::Balanced, false), 359.0);
        assert_eq!(popover_face_height_for(EffortLevel::Fast, false), 377.0);
        // Stop row adds exactly one 24 pt plain row.
        assert_eq!(popover_face_height_for(EffortLevel::Balanced, true), 383.0);
        assert_eq!(popover_face_height_for(EffortLevel::Thorough, true), 401.0);
        assert_eq!(
            popover_window_size_for(EffortLevel::Balanced, true),
            (315.0, 396.0)
        );
        assert_eq!(
            popover_window_size_for(EffortLevel::Fast, true),
            (315.0, 414.0)
        );

        let mut state = CueAppState::default();
        assert!(!popover_shows_stop(&state));
        state.task_running = true;
        assert!(popover_shows_stop(&state));
        state.task_running = false;
        state.set_pose(CuePose::Thinking);
        assert!(popover_shows_stop(&state));
        state.set_pose(CuePose::Acting);
        assert!(popover_shows_stop(&state));
        state.set_pose(CuePose::Paused);
        assert!(!popover_shows_stop(&state));
        state.set_pose(CuePose::Confirming);
        assert!(!popover_shows_stop(&state));
        state.set_pose(CuePose::Resting);
        assert!(!popover_shows_stop(&state));
    }

    #[test]
    fn short_task_shortens_like_swift_and_rejects_empty_commands() {
        assert_eq!(short_task("", 34), None);
        assert_eq!(short_task("  \n\t ", 34), None);
        assert_eq!(
            short_task("summarize this page", 34).as_deref(),
            Some("summarize this page")
        );
        assert_eq!(
            short_task("summarize\nthis page and tell me what changed", 20).as_deref(),
            Some("summarize this page…")
        );
        // Hard cut when there is no word boundary in the first max_len characters.
        assert_eq!(
            short_task("supercalifragilisticexpialidocious", 10).as_deref(),
            Some("supercalif…")
        );
        // Punctuation at the break is trimmed before appending the ellipsis.
        assert_eq!(
            short_task("alpha beta, gamma delta", 12).as_deref(),
            Some("alpha beta…")
        );
    }

    #[test]
    fn popover_status_text_shows_active_task_and_respects_urgent_poses() {
        let mut state = CueAppState::default();
        assert_eq!(popover_status_text(&state, None), "Ready");

        // Working pose with an active task shows the shortened command.
        state.set_pose(CuePose::Thinking);
        state.task_running = true;
        assert_eq!(
            popover_status_text(&state, Some("book a flight to Tokyo")),
            "Working: book a flight to Tokyo"
        );
        assert_eq!(popover_status_text(&state, None), "Working…");

        // task_running on a Resting pose still reads Working.
        state.set_pose(CuePose::Resting);
        state.task_running = true;
        assert_eq!(
            popover_status_text(&state, Some("open the invoice")),
            "Working: open the invoice"
        );

        // Confirming / Paused / Listening-off take precedence over the task label.
        state.set_pose(CuePose::Confirming);
        assert_eq!(
            popover_status_text(&state, Some("open the invoice")),
            "Waiting for you to confirm"
        );
        state.set_pose(CuePose::Paused);
        assert_eq!(
            popover_status_text(&state, Some("open the invoice")),
            "Paused"
        );
        state.set_pose(CuePose::Thinking);
        state.wake_word_enabled = false;
        assert_eq!(
            popover_status_text(&state, Some("open the invoice")),
            "Listening is off"
        );
        state.wake_word_enabled = true;
        state.task_running = false;
        state.set_pose(CuePose::Done);
        assert_eq!(
            popover_status_text(&state, Some("open the invoice")),
            "Done"
        );
        state.set_pose(CuePose::Error);
        assert_eq!(
            popover_status_text(&state, Some("open the invoice")),
            "Something went wrong"
        );

        // Long commands are cut to a 34-character word boundary.
        state.task_running = true;
        state.set_pose(CuePose::Acting);
        let status = popover_status_text(
            &state,
            Some("summarize every open pull request in this repository and list the risky ones"),
        );
        assert!(status.starts_with("Working: "));
        assert!(status.ends_with('…'));
        assert!(status.chars().count() <= "Working: ".len() + 35);
    }
}
