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

use std::time::Instant;

use cue_core::{CuePose, ThemeMode};
use gpui::{
    AnyElement, App, Bounds, Div, FontWeight, Hsla, InteractiveElement, IntoElement, LineCap,
    LineJoin, MouseButton, ParentElement, PathStyle, Pixels, Point, ScrollHandle, SharedString,
    Stateful, StatefulInteractiveElement, StrokeOptions, Styled, Window, canvas, div, point,
    prelude::FluentBuilder, px, rgb,
};

use crate::app_state::{CueAppState, DemoAction, InputField};
use crate::confirm_card::{
    WobblyRect, attached_confirm_card_height, render_attached_confirm_card,
    render_cue_mark_clocked, scribble_surface, wobbly_outline_canvas,
};
use crate::motion::{NotchRetractTransform, TransitionProgress, caret_blink_visible};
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
/// Visible strip of the tucked notch-width bar below the hardware notch (Swift `TopBarFormPolicy.notchLip = 4`).
pub const HUD_NOTCH_LIP: f32 = 4.0;
/// Tucked/retracted resting height on a notched display: hardware notch (32) + 4 pt lip.
pub const HUD_TUCKED_H: f32 = HUD_NOTCH_H + HUD_NOTCH_LIP;
/// Bottom corner radius when tucked flush into the hardware notch (Swift `tuckedNotchCornerRadius = 13`).
pub const HUD_TUCKED_BOTTOM_RADIUS: f32 = 13.0;
/// Compact resting pill width on non-notched displays (Windows/Linux/external, Swift `compactSize.width = 96`).
pub const HUD_COMPACT_W: f32 = 96.0;
/// Compact resting pill height on non-notched displays (Swift `compactSize.height = 24`).
pub const HUD_COMPACT_H: f32 = 24.0;
/// Resting / working notch-docked bar width (Swift `fullBarWidth(... isNotchWide: true)`).
pub const HUD_COLLAPSED_W: f32 = HUD_NOTCH_W;
/// Expanded HUD canvas width — Swift `NotchBarLayout.barWidth = 456` (typing bar width).
pub const HUD_EXPANDED_W: f32 = 456.0;
/// Collapsed docked surface height: hardware notch (32) + 40 pt content row below it.
pub const HUD_COLLAPSED_H: f32 = HUD_NOTCH_H + HUD_ROW_H;
/// Expanded reply-overlay surface height: Ready bar + reply card canvas (`456 × 224`). The
/// visible typing / steering row is shorter (`HUD_TYPING_H`); its window only reaches this
/// height while the reply overlay is on screen.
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
/// Width for error states in the working row so messages like "Voice unavailable" and
/// "Mic permission denied" render cleanly without truncating to "Voice unavail...".
pub const HUD_ERROR_W: f32 = 248.0;
/// Docked full-row height (ready / working / undo).
pub const HUD_ROW_H: f32 = 40.0;
/// Typing / steering single-line row height.
pub const HUD_TYPING_ROW_H: f32 = 48.0;
/// Line height for each wrapped line in the multiline typing input (13.5 pt medium text).
pub const HUD_TYPING_LINE_H: f32 = 20.0;
/// Vertical padding above and below the typing text viewport (`20 + 14 * 2 = 48 == HUD_TYPING_ROW_H`).
pub const HUD_TYPING_PAD_Y: f32 = 14.0;
/// Maximum visible wrapped lines before the typing input caps its height and scrolls vertically.
pub const HUD_TYPING_MAX_LINES: usize = 5;
/// Maximum scrollable text viewport height (`5 * 20 = 100 pt`).
pub const HUD_TYPING_MAX_TEXT_H: f32 = HUD_TYPING_LINE_H * HUD_TYPING_MAX_LINES as f32;
/// Maximum multiline typing row height (`100 + 28 = 128 pt`).
pub const HUD_TYPING_MAX_ROW_H: f32 = HUD_TYPING_MAX_TEXT_H + HUD_TYPING_PAD_Y * 2.0;
/// Docked single-line typing / steering surface height: hardware notch (32) + 48 pt typing row.
/// The ambient window hugs this height (growing smoothly up to `HUD_TYPING_MAX_H` as lines wrap)
/// so no transparent strip below the bar intercepts clicks on the app underneath.
pub const HUD_TYPING_H: f32 = HUD_NOTCH_H + HUD_TYPING_ROW_H;
/// Maximum docked multiline typing / steering surface height (`32 + 128 = 160 pt`).
pub const HUD_TYPING_MAX_H: f32 = HUD_NOTCH_H + HUD_TYPING_MAX_ROW_H;
/// Safe inner wrap width (pt) for the 13.5 pt typing field inside the 456 pt bar
/// (`456 - 9 - 30 - 10 - 10 - 28 - 10 - 28 - 10 = 321 pt` available; 17 pt right safety margin).
pub const HUD_TYPING_INPUT_MAX_W: f32 = 304.0;
/// Safe inner wrap width (pt) when the `live_dangerously` indicator dot is also shown.
pub const HUD_TYPING_INPUT_MAX_W_LIVE_DOT: f32 = 284.0;

// ---------------------------------------------------------------------------
// Multiline typing wrap, caret positioning & auto-scroll math (pure Rust)
// ---------------------------------------------------------------------------

/// One wrapped visual line inside the notch typing / steering field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrappedPromptLine {
    /// Text rendered on this visual line (never contains `'\n'`).
    pub text: String,
    /// Inclusive starting character index in the original `prompt_input`.
    pub start_char: usize,
    /// Exclusive ending character index in the original `prompt_input` (excluding any `'\n'`).
    pub end_char: usize,
}

/// Complete wrapped line layout plus the exact `(caret_line, caret_col)` for `prompt_cursor`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptLayout {
    pub lines: Vec<WrappedPromptLine>,
    /// 0-based visual line index containing the caret.
    pub caret_line: usize,
    /// 0-based character column within `lines[caret_line].text`.
    pub caret_col: usize,
}

/// Conservative horizontal advance (pt) for a single character at `13.5 pt` Medium sans-serif.
/// Slightly conservative so proportional font kerning variance never clips a line horizontally.
fn char_advance_pt(ch: char) -> f32 {
    match ch {
        ' ' => 3.8,
        'i' | 'l' | 'I' | 'j' | '!' | '|' | '.' | ',' | ':' | ';' | '\'' | '`' | '1' => 4.2,
        'f' | 'r' | 't' | '(' | ')' | '[' | ']' | '/' | '\\' | '-' => 5.2,
        'M' | 'W' | 'Q' | 'O' | 'G' | 'D' | '@' | '%' | '&' => 10.5,
        'A'..='Z' => 8.8,
        'm' | 'w' => 11.0,
        'a'..='z' | '0'..='9' => 7.4,
        _ if (ch as u32) > 0x2E80 => 13.5,
        _ if !ch.is_ascii() => 8.0,
        _ => 7.5,
    }
}

/// Wraps `text` into visual lines fitting within `max_width_pt`, respecting explicit `'\n'`
/// line breaks, breaking at whitespace boundaries when possible, and breaking overly long
/// unbroken tokens (such as URLs) mid-word so text never clips horizontally.
pub fn wrap_prompt_lines(text: &str, max_width_pt: f32) -> Vec<WrappedPromptLine> {
    let max_w = max_width_pt.max(24.0);
    if text.is_empty() {
        return vec![WrappedPromptLine {
            text: String::new(),
            start_char: 0,
            end_char: 0,
        }];
    }

    let mut lines = Vec::new();
    let mut para_start_char = 0usize;

    for para in text.split('\n') {
        let para_char_len = para.chars().count();
        if para.is_empty() {
            lines.push(WrappedPromptLine {
                text: String::new(),
                start_char: para_start_char,
                end_char: para_start_char,
            });
            para_start_char += 1; // account for '\n'
            continue;
        }

        let mut line_start_byte = 0usize;
        let mut line_start_char = para_start_char;
        let mut line_width = 0.0f32;
        // Byte/char position immediately after the most recent whitespace on the current line.
        let mut last_break: Option<(usize, usize)> = None;

        for (i, (byte_idx, ch)) in para.char_indices().enumerate() {
            let global_char = para_start_char + i;
            let adv = char_advance_pt(ch);

            if line_width + adv > max_w && byte_idx > line_start_byte {
                if let Some((brk_byte, brk_char)) = last_break
                    && brk_byte > line_start_byte
                    && brk_byte <= byte_idx
                {
                    // Word-boundary wrap: emit up to (and including) the whitespace.
                    lines.push(WrappedPromptLine {
                        text: para[line_start_byte..brk_byte].to_string(),
                        start_char: line_start_char,
                        end_char: brk_char,
                    });
                    line_start_byte = brk_byte;
                    line_start_char = brk_char;
                    // Recompute width of the carried-over word before `ch`.
                    line_width = para[line_start_byte..byte_idx]
                        .chars()
                        .map(char_advance_pt)
                        .sum();
                    last_break = None;

                    // If the carried-over word + `ch` STILL exceeds `max_w`, break before `ch`.
                    if line_width + adv > max_w && byte_idx > line_start_byte {
                        lines.push(WrappedPromptLine {
                            text: para[line_start_byte..byte_idx].to_string(),
                            start_char: line_start_char,
                            end_char: global_char,
                        });
                        line_start_byte = byte_idx;
                        line_start_char = global_char;
                        line_width = adv;
                    } else {
                        line_width += adv;
                    }
                } else {
                    // Single unbroken token exceeds `max_w`: hard-wrap before `ch`.
                    lines.push(WrappedPromptLine {
                        text: para[line_start_byte..byte_idx].to_string(),
                        start_char: line_start_char,
                        end_char: global_char,
                    });
                    line_start_byte = byte_idx;
                    line_start_char = global_char;
                    line_width = adv;
                    last_break = None;
                }
            } else {
                line_width += adv;
            }

            if ch.is_whitespace() {
                last_break = Some((byte_idx + ch.len_utf8(), global_char + 1));
            }
        }

        let para_end_char = para_start_char + para_char_len;
        lines.push(WrappedPromptLine {
            text: para[line_start_byte..].to_string(),
            start_char: line_start_char,
            end_char: para_end_char,
        });

        para_start_char = para_end_char + 1; // +1 for the '\n' delimiter
    }

    lines
}

/// Wraps `text` and resolves the exact `(caret_line, caret_col)` for `cursor_char`.
pub fn layout_prompt_text(text: &str, cursor_char: usize, max_width_pt: f32) -> PromptLayout {
    let lines = wrap_prompt_lines(text, max_width_pt);
    let total_chars = text.chars().count();
    let clamped_cursor = cursor_char.min(total_chars);

    let mut caret_line = lines.len().saturating_sub(1);
    let mut caret_col = lines
        .last()
        .map(|line| line.text.chars().count())
        .unwrap_or(0);

    // Search backwards so a cursor sitting on a soft-wrap boundary (`line_i.end == line_{i+1}.start`)
    // lands naturally at column 0 of the next visual line, while a cursor before a hard `'\n'`
    // (`line_i.end < line_{i+1}.start`) stays at the end of `line_i`.
    for (idx, line) in lines.iter().enumerate().rev() {
        if clamped_cursor >= line.start_char && clamped_cursor <= line.end_char {
            caret_line = idx;
            caret_col = clamped_cursor - line.start_char;
            break;
        }
    }

    PromptLayout {
        lines,
        caret_line,
        caret_col,
    }
}

/// Safe wrap width (pt) for the typing field given current indicator state.
pub fn typing_input_max_width(state: &CueAppState) -> f32 {
    if state.settings.live_dangerously {
        HUD_TYPING_INPUT_MAX_W_LIVE_DOT
    } else {
        HUD_TYPING_INPUT_MAX_W
    }
}

/// Number of visible lines (`1..=HUD_TYPING_MAX_LINES`) currently needed by `state.prompt_input`.
pub fn typing_visible_lines(state: &CueAppState) -> usize {
    let lines = wrap_prompt_lines(&state.prompt_input, typing_input_max_width(state));
    lines.len().clamp(1, HUD_TYPING_MAX_LINES)
}

/// Scrollable text viewport height (pt): grows from `20 pt` (1 line) up to `100 pt` (5 lines).
pub fn typing_text_viewport_height(state: &CueAppState) -> f32 {
    typing_visible_lines(state) as f32 * HUD_TYPING_LINE_H
}

/// Dynamic typing row height (pt): `48 pt` (1 line) up to `128 pt` (5+ lines, capped + scrollable).
pub fn typing_row_height(state: &CueAppState) -> f32 {
    (typing_text_viewport_height(state) + HUD_TYPING_PAD_Y * 2.0)
        .clamp(HUD_TYPING_ROW_H, HUD_TYPING_MAX_ROW_H)
}

/// Dynamic docked typing surface height (pt): `HUD_NOTCH_H + typing_row_height(state)` (`80..=160 pt`).
pub fn typing_surface_height(state: &CueAppState) -> f32 {
    (HUD_NOTCH_H + typing_row_height(state)).clamp(HUD_TYPING_H, HUD_TYPING_MAX_H)
}

/// Computes the non-negative vertical scroll offset (pt from top) required to keep `caret_line`
/// visible inside the `max_visible_lines` viewport.
pub fn compute_typing_scroll_offset(
    current_scroll_top: f32,
    caret_line: usize,
    total_lines: usize,
    max_visible_lines: usize,
    line_height: f32,
) -> f32 {
    if !line_height.is_finite() || line_height <= 0.0 || max_visible_lines == 0 {
        return 0.0;
    }
    let max_scroll = total_lines.saturating_sub(max_visible_lines) as f32 * line_height;
    if max_scroll <= 0.0 {
        return 0.0;
    }
    let visible_h = max_visible_lines as f32 * line_height;
    let caret_top = caret_line as f32 * line_height;
    let caret_bottom = caret_top + line_height;

    let mut scroll_top = if current_scroll_top.is_finite() {
        current_scroll_top.clamp(0.0, max_scroll)
    } else {
        0.0
    };
    if caret_top < scroll_top {
        scroll_top = caret_top;
    } else if caret_bottom > scroll_top + visible_h {
        scroll_top = caret_bottom - visible_h;
    }
    scroll_top.clamp(0.0, max_scroll)
}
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
/// Small upward slide paired with the reply card's 140 ms opacity fade-in.
pub const HUD_REPLY_ENTRY_OFFSET: f32 = 4.0;

/// Top inset inside the ambient window. The notch-docked bar hangs flush from the very top
/// of the macOS screen (Swift Concept A), so there is no gap above it on macOS.
pub fn hud_top_inset() -> f32 {
    if cfg!(target_os = "macos") { 0.0 } else { 16.0 }
}

/// Whether the current host platform docks the resting HUD into a hardware top notch.
pub const fn hud_has_notch_display() -> bool {
    cfg!(target_os = "macos")
}

/// Resting / expanded form of the Dynamic Island HUD (1:1 with Swift `TopBarForm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] // Public HUD geometry API consumed by AG-4 integration + unit tests.
pub enum HudForm {
    /// Tucked flush into the hardware MacBook notch (`185 × 36`, pure black, cursor-red whisper).
    Notch,
    /// Compact resting pill on non-notched displays (`96 × 24`).
    Compact,
    /// Full expanded bar (`Ready`, `Typing`, `Working`, `UndoChip`).
    Full,
}

/// Resolves the resting/expanded [`HudForm`] from [`CueAppState`] (1:1 with Swift `TopBarFormPolicy`).
#[allow(dead_code)] // Public HUD geometry API consumed by AG-4 integration + unit tests.
pub fn resolve_hud_form(state: &CueAppState, has_notch: bool) -> HudForm {
    if !state.hud_retracted || state.hud_needs_expanded() {
        HudForm::Full
    } else if has_notch {
        HudForm::Notch
    } else {
        HudForm::Compact
    }
}

/// Smoothly interpolated visible pill shell `(width, height)` between the tucked resting form
/// (`Notch` or `Compact`) and the expanded row (`Ready`, `Typing`, `Working`, `UndoChip`).
#[allow(dead_code)] // Public HUD geometry API consumed by AG-4 integration + unit tests.
pub fn visible_bar_size(
    state: &CueAppState,
    anim: &crate::app_state::HudAnimationState,
    has_notch: bool,
) -> (f32, f32) {
    let mode = resolve_hud_mode(state);
    let (target_w, target_h) = bar_dimensions(state, &mode);
    let (bar_w, bar_h) = anim.bar_size(target_w, target_h);
    let tucked_size = if has_notch {
        (HUD_NOTCH_W, HUD_TUCKED_H)
    } else {
        (HUD_COMPACT_W, HUD_COMPACT_H)
    };
    let tucked_radius = if has_notch {
        HUD_TUCKED_BOTTOM_RADIUS
    } else {
        HUD_COMPACT_H * 0.5
    };
    let xform = anim.retract.notch_retract_transform(
        tucked_size,
        (bar_w, bar_h),
        tucked_radius,
        HUD_NOTCH_BOTTOM_RADIUS,
        false,
    );
    (xform.width, xform.height)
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

/// Returns `true` when `text` is error/failure copy that must NEVER be paired with `CuePose::Done`.
pub fn is_error_message_text(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    lower.starts_with("voice unavailable")
        || lower.starts_with("something went wrong")
        || lower.starts_with("hard blocked")
        || lower.starts_with("error:")
        || lower.starts_with("failed:")
        || lower.starts_with("microphone unavailable")
        || lower.starts_with("cannot allow")
        || lower.contains("voice unavailable")
}

/// Resolves the mascot pose for a floating reply/toast card. Error copy or error state ALWAYS
/// maps to `CuePose::Error` and NEVER to `CuePose::Done`.
pub fn reply_card_pose(text: &str, state_pose: CuePose, has_voice_error: bool) -> CuePose {
    if state_pose == CuePose::Error || has_voice_error || is_error_message_text(text) {
        CuePose::Error
    } else {
        CuePose::Done
    }
}

/// Human-readable short error title for a voice error string (no em dashes, fits inside
/// `HUD_ERROR_W` without truncation).
fn voice_error_label(voice_error: Option<&str>) -> String {
    if let Some(msg) = voice_error {
        let lower = msg.to_ascii_lowercase();
        if lower.contains("speech recognition")
            && (lower.contains("permission") || lower.contains("denied"))
        {
            return "Speech access denied".to_string();
        }
        if lower.contains("permission") || lower.contains("denied") {
            return "Mic permission denied".to_string();
        }
        if lower.contains("no default os audio input") || lower.contains("no supported audio input")
        {
            return "No microphone found".to_string();
        }
    }
    "Voice unavailable".to_string()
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
        return Some(voice_error_label(state.voice_error.as_deref()));
    }
    if pose == CuePose::Error {
        // Collapse newlines/tabs so a multi-line failure can never break the single-line pill.
        let collapsed = state
            .status_message
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let trimmed = collapsed.trim();
        if state.voice_error.is_some() || trimmed.starts_with("Voice unavailable") {
            return Some(voice_error_label(state.voice_error.as_deref()));
        }
        if trimmed.is_empty() || trimmed == CuePose::Error.status_line() {
            return Some("Error".to_string());
        }
        return Some(short_error_label(trimmed));
    }
    None
}

/// Maximum glyph width of the single-line HUD error label (fits `HUD_ERROR_W`).
const ERROR_LABEL_MAX_CHARS: usize = 24;

/// Converts a verbose failure message into a calm, human-readable HUD label.
///
/// Known safety outcomes use dedicated short labels ("Blocked", "Action denied",
/// "Confirmation needed") instead of leaking mid-word prefixes such as
/// "Task failed: action hard". Everything else is clipped with a single ellipsis so the label
/// always reads as intentional copy and never as a broken sentence.
fn short_error_label(message: &str) -> String {
    let trimmed = message.trim();
    if trimmed.is_empty() {
        return "Error".to_string();
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("hard blocked") || (lower.contains("hard") && lower.contains("block")) {
        return "Blocked".to_string();
    }
    if lower.starts_with("action denied") || lower.starts_with("denied") {
        return "Action denied".to_string();
    }
    let detail = if trimmed.len() > 11
        && trimmed.is_char_boundary(11)
        && trimmed[..11].eq_ignore_ascii_case("task failed")
        && trimmed.as_bytes().get(11) == Some(&b':')
    {
        let rest = trimmed[12..].trim();
        if rest.is_empty() { trimmed } else { rest }
    } else {
        trimmed
    };
    let detail_lower = detail.to_ascii_lowercase();
    if detail_lower.contains("hard") && detail_lower.contains("block") {
        return "Blocked".to_string();
    }
    if detail_lower.starts_with("action requires confirmation") {
        return "Confirmation needed".to_string();
    }
    if detail.chars().count() <= ERROR_LABEL_MAX_CHARS {
        return detail.to_string();
    }
    let clipped: String = detail.chars().take(ERROR_LABEL_MAX_CHARS - 1).collect();
    let mut out = clipped.trim_end().to_string();
    if out.is_empty() {
        "Error".to_string()
    } else {
        out.push('…');
        out
    }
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
/// listening, paused, erroring, or while a confirmation is pending.
fn reply_text(state: &CueAppState) -> Option<String> {
    if state.pending_guard.is_some()
        || state.task_running
        || state.voice_ptt_active
        || state.voice_error.is_some()
        || state.settings.pose == CuePose::Paused
        || state.settings.pose == CuePose::Error
        || error_label(state).is_some()
    {
        return None;
    }
    let msg = state.status_message.trim();
    if msg.is_empty() || is_error_message_text(msg) {
        return None;
    }
    let idle_message = msg == "Ready when you are"
        || msg == "All set!"
        || msg.starts_with("Ready:")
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

/// Whether the ambient HUD surface is in its expanded (456 × 224 drawer) form:
/// * inline typing / steering (focused prompt, or resting drawer opened by click / hotkey), or
/// * a finished-task reply card (`Done` with reply copy).
///
/// Working/listening/paused/confirming/error rows stay notch-docked at their bar size even when
/// `hud_expanded` was left set from the task launch (a 185 × 72 bar must not hold open a
/// 456 × 224 transparent hit-target).
pub fn ambient_expanded(state: &CueAppState) -> bool {
    let typing_focus = state.focused_input == Some(InputField::HudPrompt)
        && !state.voice_ptt_active
        && state.hud_expanded;
    if typing_focus {
        return true;
    }
    if is_working_state(state) {
        return false;
    }
    state.hud_expanded
        || state.focused_input == Some(InputField::HudPrompt)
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
    // Push-to-talk always owns the bar while the microphone is capturing; a still-focused prompt
    // from a previous typing session must not mask the live listening row.
    if state.focused_input == Some(InputField::HudPrompt)
        && state.hud_expanded
        && !state.voice_ptt_active
    {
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

/// Target height of the visible ambient surface for `state`:
/// * `HUD_COLLAPSED_H` (72) for the notch-docked Ready / Working / Paused / confirming bars,
/// * `typing_surface_height(state)` (80..=160) for the inline typing / steering row,
/// * `HUD_EXPANDED_H` (224) while the finished-task reply overlay is on screen.
pub fn ambient_surface_height_target(state: &CueAppState) -> f32 {
    if ambient_reply_display(state).is_some() {
        HUD_EXPANDED_H
    } else if ambient_expanded(state) {
        typing_surface_height(state)
    } else {
        HUD_COLLAPSED_H
    }
}

/// Visible size `(width, height)` of the HUD surface (tucked notch/compact pill when idle
/// and retracted, collapsed 185 × 72 bar when hovered/working, 456 × 80 typing / steering bar,
/// or 456 × 224 expanded reply overlay).
pub fn ambient_surface_size(state: &CueAppState) -> (f32, f32) {
    if ambient_expanded(state) {
        (HUD_EXPANDED_W, ambient_surface_height_target(state))
    } else {
        match resolve_hud_form(state, hud_has_notch_display()) {
            HudForm::Notch => (HUD_NOTCH_W, HUD_TUCKED_H),
            HudForm::Compact => (HUD_COMPACT_W, HUD_COMPACT_H),
            HudForm::Full => (HUD_COLLAPSED_W, HUD_COLLAPSED_H),
        }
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
    let is_tucked =
        card_h.is_none() && resolve_hud_form(state, hud_has_notch_display()) != HudForm::Full;
    let visible_w = if card_h.is_some() {
        surface_w.max(HUD_EXPANDED_W)
    } else if is_tucked {
        surface_w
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
    let target_h = if ambient_reply_display(state).is_some() {
        HUD_EXPANDED_H
    } else {
        typing_surface_height(state)
    };
    let h = HUD_COLLAPSED_H + (target_h - HUD_COLLAPSED_H) * p;
    (w, h)
}

/// Visible drawn surface `(width, height)` of the ambient HUD (excluding transparent shadow
/// padding) for the current CueMotion animation progress — used both to size the ambient window
/// and to compute the tight notch hover zone so retracted idle mode never blocks clicks or
/// triggers hover-peek below the hardware notch.
pub fn ambient_hover_surface_size(
    state: &CueAppState,
    anim: &crate::app_state::HudAnimationState,
) -> (f32, f32) {
    let p = anim.notch_progress();
    let mode = resolve_hud_mode(state);
    let (target_bar_w, target_bar_h) = bar_dimensions(state, &mode);
    let (vis_bar_w, vis_bar_h) = if state.hud_needs_expanded() && anim.retract.target() < 0.5 {
        anim.bar_size(target_bar_w, target_bar_h)
    } else {
        visible_bar_size(state, anim, hud_has_notch_display())
    };
    let surface_w = if ambient_expanded(state) {
        ambient_surface_size_animated(state, p).0
    } else if anim.notch.is_active() {
        let base_w = vis_bar_w.max(target_bar_w);
        base_w + (HUD_EXPANDED_W - base_w) * p
    } else {
        vis_bar_w
    };
    // The notch transition grows to the dynamic typing row height (80..=160 pt); any extra reply
    // canvas up to 224 pt is added in step with the reply card's own fade so inline typing never
    // holds open a transparent click-blocking strip below the bar.
    let typing_h = typing_surface_height(state);
    let reply_p = if state.settings.pose == CuePose::Paused {
        0.0
    } else {
        anim.reply.value().clamp(0.0, 1.0)
    };
    let typing_extra = (typing_h - vis_bar_h).max(0.0) * p;
    let reply_extra = (HUD_EXPANDED_H - (vis_bar_h + typing_extra)).max(0.0) * reply_p;
    let surface_h = vis_bar_h + typing_extra + reply_extra;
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
    (visible_w, visible_h)
}

/// Animated logical size of the ambient floating HUD window for the current CueMotion transition
/// progress: tightly wraps the interpolated Seamless Ink Notch surface plus any attached /
/// sliding-out Confirm Card (full width/height held until the card's exit animation finishes),
/// framed by the transparent shadow padding.
pub fn ambient_window_size_animated(
    state: &CueAppState,
    anim: &crate::app_state::HudAnimationState,
) -> (f32, f32) {
    let (visible_w, visible_h) = ambient_hover_surface_size(state, anim);
    (
        visible_w + HUD_SHADOW_PAD_X * 2.0,
        hud_top_inset() + visible_h + HUD_SHADOW_PAD_BOTTOM,
    )
}

/// Computes the envelope size `max(current, settled_target)` so the transparent HUD `NSWindow`
/// expands ONCE at transition start without ever calling `window.resize` mid-animation.
pub fn window_envelope_size(current: (f32, f32), settled_target: (f32, f32)) -> (f32, f32) {
    (
        current.0.max(settled_target.0),
        current.1.max(settled_target.1),
    )
}

/// Decides the ambient HUD window size `(width, height)` for the current frame:
/// - While `is_animating` is `true`, holds the envelope `max(current, settled_target, animated)`
///   so the Metal swapchain is never reallocated mid-transition (zero mid-animation resizes).
/// - Once `is_animating` is `false`, shrinks/resizes ONCE to the exact `settled_target`
///   (`ambient_window_size`), leaving zero invisible click-blocking strip when tucked (`225×58`).
pub fn resolve_ambient_window_size(
    current_window_size: Option<(f32, f32)>,
    settled_target: (f32, f32),
    animated_size: (f32, f32),
    is_animating: bool,
) -> (f32, f32) {
    if is_animating {
        let base = current_window_size.unwrap_or(settled_target);
        window_envelope_size(window_envelope_size(base, settled_target), animated_size)
    } else {
        settled_target
    }
}

/// Target bar `(width, height)` for the current HUD mode (used to start bar morph transitions
/// before window geometry sizing runs).
pub fn bar_target_size(state: &CueAppState) -> (f32, f32) {
    bar_dimensions(state, &resolve_hud_mode(state))
}

/// Bar `(width, height)` for a given mode — Swift `fullBarWidth` plus the notch-docked
/// `topBleed + notchHeight + rowHeight` full shell height.
fn bar_dimensions(state: &CueAppState, mode: &HudMode) -> (f32, f32) {
    let docked = |row_h: f32| HUD_NOTCH_H + row_h;
    match mode {
        HudMode::Typing { .. } => (HUD_TYPING_W, typing_surface_height(state)),
        HudMode::Working => {
            if state.settings.pose == CuePose::Paused {
                (HUD_PAUSED_W, docked(HUD_ROW_H))
            } else if error_label(state).is_some() {
                (HUD_ERROR_W, docked(HUD_ROW_H))
            } else {
                (HUD_COLLAPSED_W, docked(HUD_ROW_H))
            }
        }
        HudMode::UndoChip { .. } | HudMode::Ready { .. } => (HUD_COLLAPSED_W, docked(HUD_ROW_H)),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HudBorderTone {
    /// Muted ink open-top U outline at 36% (`normal` notch-docked shell).
    Normal,
    /// Cursor-red accent: open microphone or an active error.
    Accent,
    /// Amber warning while paused.
    Warning,
}

fn hud_border_tone(state: &CueAppState, mode: &HudMode) -> HudBorderTone {
    if matches!(mode, HudMode::Ready { open_mic: true }) || error_label(state).is_some() {
        HudBorderTone::Accent
    } else if state.settings.pose == CuePose::Paused {
        HudBorderTone::Warning
    } else {
        HudBorderTone::Normal
    }
}

fn hud_border_color(tone: HudBorderTone, palette: &ScribblePalette) -> Hsla {
    match tone {
        HudBorderTone::Accent => palette.vermilion,
        HudBorderTone::Warning => palette.amber,
        HudBorderTone::Normal => palette.ink.opacity(0.36),
    }
}

/// Mascot pose blend metadata captured once per bar render (`from → current` over 150 ms).
#[derive(Debug, Clone, Copy)]
struct BarMark {
    from: CuePose,
    blend: f32,
}

impl BarMark {
    const fn settled(pose: CuePose) -> Self {
        Self {
            from: pose,
            blend: 1.0,
        }
    }
}

fn ready_mark_pose(state: &CueAppState, open_mic: bool) -> CuePose {
    if open_mic {
        CuePose::Listening
    } else if !state.wake_word_enabled {
        CuePose::Paused
    } else {
        CuePose::Resting
    }
}

fn typing_mark_pose(steering: bool) -> CuePose {
    if steering {
        CuePose::Acting
    } else {
        CuePose::Confirming
    }
}

fn working_mark_pose(state: &CueAppState) -> CuePose {
    let pose = state.settings.pose;
    if error_label(state).is_some() {
        CuePose::Error
    } else if pose == CuePose::Paused {
        CuePose::Paused
    } else if pose == CuePose::Listening || state.voice_ptt_active {
        CuePose::Listening
    } else if pose == CuePose::Thinking {
        CuePose::Thinking
    } else if pose == CuePose::Confirming || state.pending_guard.is_some() {
        CuePose::Confirming
    } else if pose == CuePose::Done {
        CuePose::Done
    } else if pose == CuePose::Acting || state.task_running {
        CuePose::Acting
    } else {
        CuePose::Resting
    }
}

fn bar_mark_pose(state: &CueAppState, mode: &HudMode) -> CuePose {
    match mode {
        HudMode::Ready { open_mic } => ready_mark_pose(state, *open_mic),
        HudMode::Typing { steering } => typing_mark_pose(*steering),
        HudMode::Working => working_mark_pose(state),
        HudMode::UndoChip { .. } => CuePose::Done,
    }
}

fn render_bar_mark(
    pose: CuePose,
    palette: &ScribblePalette,
    size: f32,
    live_elapsed: Option<f32>,
    mark: BarMark,
) -> Div {
    match live_elapsed {
        Some(elapsed) => {
            let cycle = crate::mascot::pose_cycle_seconds(pose);
            let phase = if cycle.is_finite() && cycle > 0.0 && elapsed.is_finite() {
                (elapsed / cycle).fract()
            } else {
                0.0
            };
            crate::mascot::render_cue_mascot_at_transition(
                pose, mark.from, mark.blend, *palette, size, phase,
            )
        }
        None => render_cue_mark_clocked(pose, *palette, size, None),
    }
}

// ---------------------------------------------------------------------------
// Production ambient HUD
// ---------------------------------------------------------------------------

/// Renders the Seamless Ink Notch HUD bar, its reply overlay and any attached Confirm Card,
/// animated by `app.animation` (CueMotion notch expand/retract, reply fade, Confirm Card
/// slide-in/slide-out, pill resize, pose morph) with the live 60 fps mascot phase.
pub fn render_ambient_hud(
    app: &mut ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let now = Instant::now();
    if app.state.tick_error_auto_dismiss(now) {
        app.animation.clear_reply_hold();
    }
    let _ = app.state.tick_notch_retract(now);
    let _ = app
        .animation
        .sync_retract_from_state(&app.state, app.reduce_motion);

    let mode = resolve_hud_mode(&app.state);
    let (target_w, target_h) = bar_dimensions(&app.state, &mode);
    let (bar_w, bar_h) = app.animation.bar_size(target_w, target_h);
    let has_notch = hud_has_notch_display();
    let tucked_size = if has_notch {
        (HUD_NOTCH_W, HUD_TUCKED_H)
    } else {
        (HUD_COMPACT_W, HUD_COMPACT_H)
    };
    let tucked_radius = if has_notch {
        HUD_TUCKED_BOTTOM_RADIUS
    } else {
        HUD_COMPACT_H * 0.5
    };
    let retract_xform = app.animation.retract.notch_retract_transform(
        tucked_size,
        (bar_w, bar_h),
        tucked_radius,
        HUD_NOTCH_BOTTOM_RADIUS,
        app.reduce_motion,
    );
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

    let mark_pose = bar_mark_pose(&app.state, &mode);
    let clock_awake = app
        .animation
        .wants_animation_clock(!app.reduce_motion && app.state.live_animation_active());
    let (pose_from, pose_blend) =
        app.animation
            .sync_pose(mark_pose, app.reduce_motion, clock_awake);
    let bar_mark = BarMark {
        from: pose_from,
        blend: pose_blend,
    };
    let reply_p = app.animation.reply.value().clamp(0.0, 1.0);
    // Reply fades/slides independently from the notch; hide immediately under a Confirm Card
    // or whenever Cue is Paused.
    let reply = if app.state.pending_guard.is_none() && app.state.settings.pose != CuePose::Paused {
        app.animation.visible_reply().map(str::to_string)
    } else {
        None
    };
    let reply_pose = reply
        .as_deref()
        .map(|text| {
            reply_card_pose(
                text,
                app.state.settings.pose,
                app.state.voice_error.is_some(),
            )
        })
        .unwrap_or(CuePose::Done);

    let shell_palette = hud_shell_palette();
    let reduce_motion = app.reduce_motion;
    let state = &app.state;
    let bar: AnyElement = render_hud_bar(
        state,
        shell_palette,
        actions,
        &mode,
        retract_xform,
        has_notch,
        reduce_motion,
        live_elapsed,
        bar_mark,
        &app.prompt_scroll_handle,
    )
    .into_any_element();
    div()
        // Span the full ambient window width so an attached 340 pt Confirm Card (and the reply
        // canvas) are laid out inside the 456 pt visible surface instead of being clipped to the
        // 185 pt notch-docked bar's intrinsic width.
        .w_full()
        .flex()
        .flex_col()
        .items_center()
        .flex_shrink_0()
        .child(bar)
        .when_some(reply, |this, text| {
            this.child(
                div()
                    .relative()
                    .top(px(
                        notch_presentation.offset_y - (1.0 - reply_p) * HUD_REPLY_ENTRY_OFFSET
                    ))
                    .opacity(notch_presentation.opacity * reply_p)
                    .mt(px(HUD_REPLY_GAP))
                    .child(render_reply_card(
                        &text,
                        reply_pose,
                        palette,
                        live_elapsed,
                        Some(actions),
                    )),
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

/// Whether clicking the `HUD_NOTCH_H` (32 pt) hardware-notch header strip above the expanded
/// HUD row should open and focus the typing prompt.
///
/// When hover-peek expands the tucked notch to `HudMode::Ready` ("Ask Cue…"), the pointer is
/// already resting inside the top 32 pt notch strip. Keeping that strip interactive ensures
/// clicking the notch never hits a dead zone and snaps shut when the pointer moves away.
pub const fn hud_notch_cap_opens_typing(mode: &HudMode) -> bool {
    matches!(mode, HudMode::Ready { .. })
}

/// The single morphing Seamless Ink Notch shell:
/// - Tucked into the notch (`retract_xform.border_opacity < 0.05` on notched displays): pure
///   hardware black (`#000000`), zero border, bottom radius 13, showing Cue's razor-thin
///   cursor-red rule whisper (`32×2`, widening to `42×2` on hover).
/// - Expanded (`retract_xform.border_opacity → 1.0`): seamlessSlate (`#141413`), square top,
///   15 pt bottom corners, open-top wobbly U border (sides + bottom only).
#[allow(clippy::too_many_arguments)]
fn render_hud_bar(
    state: &CueAppState,
    palette: ScribblePalette,
    actions: &AppActions,
    mode: &HudMode,
    retract_xform: NotchRetractTransform,
    has_notch: bool,
    reduce_motion: bool,
    live_elapsed: Option<f32>,
    mark: BarMark,
    prompt_scroll_handle: &ScrollHandle,
) -> Div {
    let bar_w = retract_xform.width;
    let bar_h = retract_xform.height;
    let bottom_radius = retract_xform.bottom_radius;
    let border_opacity = retract_xform.border_opacity;
    let is_tucked_visual =
        retract_xform.content_opacity < 0.5 && retract_xform.whisper_opacity > 0.01;
    let border_color =
        hud_border_color(hud_border_tone(state, mode), &palette).opacity(border_opacity);
    let shell_bg: Hsla = if has_notch && border_opacity < 0.05 {
        rgb(0x000000).into()
    } else {
        palette.paper
    };

    let content: AnyElement = if is_tucked_visual {
        render_tucked_resting_content(
            state,
            &palette,
            actions,
            has_notch,
            reduce_motion,
            retract_xform.whisper_opacity,
            live_elapsed,
            mark,
        )
        .into_any_element()
    } else {
        let row: AnyElement = match mode {
            HudMode::Ready { open_mic } => {
                render_ready_row(state, &palette, actions, *open_mic, live_elapsed, mark)
                    .into_any_element()
            }
            HudMode::Typing { steering } => render_typing_row(
                state,
                &palette,
                actions,
                *steering,
                reduce_motion,
                live_elapsed,
                mark,
                prompt_scroll_handle,
            )
            .into_any_element(),
            HudMode::Working => {
                render_working_row(state, &palette, actions, live_elapsed, mark).into_any_element()
            }
            HudMode::UndoChip { summary } => {
                render_undo_row(state, &palette, actions, summary, live_elapsed, mark)
                    .into_any_element()
            }
        };
        let notch_cap = if hud_notch_cap_opens_typing(mode) {
            div()
                .id("hud-notch-cap")
                .w_full()
                .h(px(HUD_NOTCH_H))
                .flex_shrink_0()
                .cursor_pointer()
                .on_mouse_down(
                    MouseButton::Left,
                    actions.mouse_down(|this, window, cx| {
                        this.expand_hud();
                        this.focus_prompt_input(window, cx);
                        cx.notify();
                    }),
                )
                .into_any_element()
        } else {
            div()
                .w_full()
                .h(px(HUD_NOTCH_H))
                .flex_shrink_0()
                .into_any_element()
        };
        div()
            .relative()
            .top(px(retract_xform.offset_y))
            .opacity(retract_xform.content_opacity)
            .flex()
            .flex_col()
            .flex_1()
            .min_h_0()
            .child(notch_cap)
            .child(div().flex_1().min_h_0().w_full().child(row))
            .into_any_element()
    };

    let inset = HUD_NOTCH_STROKE_W / 2.0;
    let border_rect = WobblyRect {
        x: inset,
        y: 0.0,
        w: (bar_w - HUD_NOTCH_STROKE_W).max(1.0),
        h: (bar_h - inset).max(1.0),
        top_radius: if has_notch {
            0.0
        } else {
            bottom_radius - inset
        },
        bottom_radius: (bottom_radius - inset).max(0.0),
    };

    div()
        .relative()
        .flex()
        .flex_col()
        .flex_shrink_0()
        .w(px(bar_w))
        .h(px(bar_h))
        // seamlessSlate fill (#141413) or hardware black (#000000) when tucked in the notch.
        .child(
            div()
                .absolute()
                .inset_0()
                .flex()
                .flex_col()
                .rounded_b(px(bottom_radius))
                .when(!has_notch, |this| this.rounded_t(px(bottom_radius)))
                .overflow_hidden()
                .bg(shell_bg)
                .child(content),
        )
        // Open-top U-shaped Scribble outline: sides + bottom only, faded to 0 while tucked.
        .when(border_opacity > 0.001, |this| {
            this.child(wobbly_outline_canvas(
                border_rect,
                HUD_NOTCH_WOBBLE,
                has_notch,
                scribble_seed("cue.hud.bar"),
                HUD_NOTCH_STROKE_W,
                border_color,
            ))
        })
}

/// Concept A tucked resting content:
/// - On a notched display: razor-thin cursor-red rule whisper (`32×2` pt, widening to `42×2` pt
///   when hovered) tucked cleanly inside the hardware-black notch seam.
/// - On a non-notched display: compact `20×20` CueMark centered in the `96×24` resting pill.
#[allow(clippy::too_many_arguments)]
fn render_tucked_resting_content(
    state: &CueAppState,
    palette: &ScribblePalette,
    actions: &AppActions,
    has_notch: bool,
    reduce_motion: bool,
    whisper_opacity: f32,
    live_elapsed: Option<f32>,
    mark: BarMark,
) -> impl IntoElement {
    let dormant = !state.wake_word_enabled;
    let base = div()
        .id("hud-tucked-notch")
        .cursor_pointer()
        .flex()
        .flex_col()
        .items_center()
        .w_full()
        .h_full()
        .opacity(whisper_opacity)
        .on_mouse_down(
            MouseButton::Left,
            actions.mouse_down(|this, window, cx| {
                this.expand_hud();
                this.focus_prompt_input(window, cx);
                cx.notify();
            }),
        );

    if has_notch {
        let whisper_w = if state.notch_hovered && !reduce_motion {
            42.0
        } else {
            32.0
        };
        let accent_alpha = if dormant {
            0.35
        } else if state.notch_hovered {
            1.0
        } else {
            0.85
        };
        base.pt(px(HUD_NOTCH_H + 1.0)).child(
            div()
                .w(px(whisper_w))
                .h(px(2.0))
                .rounded(px(999.0))
                .bg(palette.vermilion.opacity(accent_alpha)),
        )
    } else {
        let pose = if state.notch_hovered {
            CuePose::Confirming
        } else if dormant {
            CuePose::Paused
        } else {
            CuePose::Resting
        };
        base.justify_center()
            .child(render_bar_mark(pose, palette, 20.0, live_elapsed, mark))
    }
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
    mark: BarMark,
) -> impl IntoElement {
    let pose = ready_mark_pose(state, open_mic);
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
        .flex()
        .flex_row()
        .items_center()
        .w_full()
        .h_full()
        .pl(px(5.0))
        .when(open_mic, |this| this.pr(px(10.0)))
        // The mascot is the voice button (Swift `UnifiedVoiceIndicatorButton`), kept as a sibling
        // of the text/typing target and the open-mic Stop button so no click bubbles into another
        // handler.
        .child(
            div()
                .id("hud-ready-voice-btn")
                .cursor_pointer()
                .flex_shrink_0()
                .pr(px(1.0))
                .hover(|s| s.opacity(0.85))
                .on_click(actions.click(|this, _window, _cx| {
                    if !this.state.wake_word_enabled {
                        // Re-arm the wake-word setting before speaking, matching Swift's voice
                        // button turning listening back on when it was off.
                        this.toggle_wake_word();
                    }
                    this.toggle_voice_listening();
                }))
                .child(render_bar_mark(
                    pose,
                    palette,
                    HUD_MARK_SIZE,
                    live_elapsed,
                    mark,
                )),
        )
        .child(
            div()
                .id("hud-ready-row")
                .cursor_pointer()
                .flex()
                .flex_row()
                .items_center()
                .flex_1()
                .min_w_0()
                .h_full()
                .pl(px(8.0))
                .when(!open_mic, |this| this.pr(px(10.0)))
                .when(open_mic, |this| this.pr(px(8.0)))
                .gap(px(6.0))
                .on_mouse_down(
                    MouseButton::Left,
                    actions.mouse_down(|this, window, cx| {
                        // One click opens the typing drawer *and* puts the caret in it, including from
                        // an implicit Done-reply surface where `hud_expanded` was still false.
                        this.expand_hud();
                        this.focus_prompt_input(window, cx);
                        cx.notify();
                    }),
                )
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
                .when(
                    !open_mic && !cfg!(target_os = "macos") && !hotkey.is_empty(),
                    |this| this.child(keycap_chip(hotkey, palette)),
                ),
        )
        .when(open_mic, |this| {
            this.child(listen_stop_circle_button(palette, actions))
        })
}

// ---- Mode 2: Typing / Steering row (456 × 48..=128 multiline auto-grow + scroll) --------

/// Crisp vertical typing caret (`2 × 16` pt cursor-red bar) that blinks at ~530 ms cadence
/// without shifting layout when toggling off.
fn render_typing_caret(visible: bool, palette: &ScribblePalette) -> Stateful<Div> {
    let color = if visible {
        palette.vermilion
    } else {
        Hsla::transparent_black()
    };
    div()
        .id("hud-typing-caret")
        .flex_shrink_0()
        .w(px(2.0))
        .h(px(16.0))
        .rounded(px(1.0))
        .bg(color)
}

/// Splits `s` at a character index (`0..=s.chars().count()`) safely on UTF-8 boundaries.
fn split_at_char_index(s: &str, char_idx: usize) -> (&str, &str) {
    let byte_idx = s
        .char_indices()
        .nth(char_idx)
        .map(|(idx, _)| idx)
        .unwrap_or(s.len());
    s.split_at(byte_idx)
}

#[allow(clippy::too_many_arguments)]
fn render_typing_row(
    state: &CueAppState,
    palette: &ScribblePalette,
    actions: &AppActions,
    steering: bool,
    reduce_motion: bool,
    live_elapsed: Option<f32>,
    mark: BarMark,
    prompt_scroll_handle: &ScrollHandle,
) -> impl IntoElement {
    let focused = state.focused_input == Some(InputField::HudPrompt);
    let empty = state.prompt_input.trim().is_empty();
    let placeholder = if steering {
        "Steer Cue…"
    } else {
        "Ask Cue anything…"
    };
    let caret_visible = focused && caret_blink_visible(live_elapsed.unwrap_or(0.0), reduce_motion);
    let max_w = typing_input_max_width(state);
    let layout = layout_prompt_text(&state.prompt_input, state.effective_prompt_cursor(), max_w);
    let viewport_h = layout.lines.len().clamp(1, HUD_TYPING_MAX_LINES) as f32 * HUD_TYPING_LINE_H;

    let field_content: AnyElement = if state.prompt_input.is_empty() {
        div()
            .flex()
            .flex_row()
            .items_center()
            .w_full()
            .h(px(HUD_TYPING_LINE_H))
            .overflow_hidden()
            .gap(px(1.0))
            .when(focused, |this| {
                this.child(render_typing_caret(caret_visible, palette))
            })
            .child(
                div()
                    .min_w_0()
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .text_ellipsis()
                    .text_color(palette.muted_ink)
                    .child(placeholder),
            )
            .into_any_element()
    } else if focused && state.prompt_selected_all {
        let last_idx = layout.lines.len().saturating_sub(1);
        let mut col = div().flex().flex_col().w_full();
        for (idx, line) in layout.lines.iter().enumerate() {
            let line_div = div()
                .flex()
                .flex_row()
                .items_center()
                .w_full()
                .h(px(HUD_TYPING_LINE_H))
                .when(!line.text.is_empty(), |this| {
                    this.child(
                        div()
                            .whitespace_nowrap()
                            .px(px(2.0))
                            .rounded(px(3.0))
                            .bg(palette.vermilion.opacity(0.26))
                            .text_color(palette.ink)
                            .child(line.text.clone()),
                    )
                })
                .when(idx == last_idx, |this| {
                    this.child(render_typing_caret(caret_visible, palette))
                });
            col = col.child(line_div);
        }
        col.into_any_element()
    } else {
        let mut col = div().flex().flex_col().w_full();
        for (idx, line) in layout.lines.iter().enumerate() {
            let line_div = if focused && idx == layout.caret_line {
                let (before, after) = split_at_char_index(&line.text, layout.caret_col);
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .w_full()
                    .h(px(HUD_TYPING_LINE_H))
                    .when(!before.is_empty(), |this| {
                        this.child(
                            div()
                                .flex_shrink_0()
                                .whitespace_nowrap()
                                .text_color(palette.ink)
                                .child(before.to_string()),
                        )
                    })
                    .child(render_typing_caret(caret_visible, palette))
                    .when(!after.is_empty(), |this| {
                        this.child(
                            div()
                                .flex_shrink_0()
                                .whitespace_nowrap()
                                .text_color(palette.ink)
                                .child(after.to_string()),
                        )
                    })
            } else {
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .w_full()
                    .h(px(HUD_TYPING_LINE_H))
                    .when(!line.text.is_empty(), |this| {
                        this.child(
                            div()
                                .whitespace_nowrap()
                                .text_color(palette.ink)
                                .child(line.text.clone()),
                        )
                    })
            };
            col = col.child(line_div);
        }
        col.into_any_element()
    };

    div()
        .id("hud-typing-row")
        .flex()
        .flex_row()
        .items_end()
        .w_full()
        .h_full()
        .pl(px(9.0))
        .pr(px(10.0))
        .gap(px(10.0))
        // Mascot anchored cleanly at 9 pt from bottom (exact vertical center on 1-line 48 pt row,
        // neatly aligned with the active bottom baseline on 2–5 line multiline messages).
        .child(div().flex_shrink_0().pb(px(9.0)).child(render_bar_mark(
            typing_mark_pose(steering),
            palette,
            HUD_MARK_SIZE,
            live_elapsed,
            mark,
        )))
        .child(
            div()
                .id("hud-prompt-input")
                .cursor_text()
                .flex()
                .flex_col()
                .justify_center()
                .flex_1()
                .min_w_0()
                .h_full()
                .py(px(HUD_TYPING_PAD_Y))
                .text_size(px(13.5))
                .line_height(px(HUD_TYPING_LINE_H))
                .font_weight(FontWeight::MEDIUM)
                .on_click(actions.click(|this, window, cx| {
                    this.focus_prompt_input(window, cx);
                    cx.notify();
                }))
                .child(
                    div()
                        .id("hud-prompt-scroll")
                        .w_full()
                        .h(px(viewport_h))
                        .overflow_y_scroll()
                        .track_scroll(prompt_scroll_handle)
                        .child(field_content),
                ),
        )
        .when(state.settings.live_dangerously, |this| {
            this.child(
                div()
                    .flex_shrink_0()
                    .pb(px(18.5))
                    .child(live_dangerously_dot(palette)),
            )
        })
        .child(
            div()
                .flex_shrink_0()
                .pb(px(10.0))
                .child(typing_mic_button(palette, actions)),
        )
        .child(
            div()
                .flex_shrink_0()
                .pb(px(10.0))
                .child(typing_send_button(empty, palette, actions)),
        )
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
            if !this.state.wake_word_enabled {
                this.toggle_wake_word();
            }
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

/// Whether clicking the working-row status text opens the steering prompt (Swift `canSteer`).
fn working_status_opens_steering(state: &CueAppState) -> bool {
    state.task_running
        && state.settings.pose != CuePose::Paused
        && error_label(state).is_none()
        && state.pending_guard.is_none()
        && !state.voice_ptt_active
        && state.focused_input.is_none()
}

fn render_working_row(
    state: &CueAppState,
    palette: &ScribblePalette,
    actions: &AppActions,
    live_elapsed: Option<f32>,
    mark: BarMark,
) -> Div {
    let pose = state.settings.pose;
    let paused = pose == CuePose::Paused;
    let is_error = error_label(state).is_some();
    let title = resolved_status_title(state);
    let listening = !is_error && !paused && (pose == CuePose::Listening || state.voice_ptt_active);
    let caption = if listening {
        let partial = state.voice_partial.trim();
        (!partial.is_empty()).then(|| format!("“{partial}”"))
    } else {
        None
    };
    let mark_pose = working_mark_pose(state);
    // Swift lets the user click the status text during thinking/acting to open the steering
    // command bar. Errors open Settings instead and paused/confirming rows stay inert.
    let can_steer = working_status_opens_steering(state);

    let text_color = if is_error {
        palette.vermilion
    } else {
        palette.ink
    };
    let (text, size, weight) = match caption {
        Some(caption) => (caption, 12.0, FontWeight::MEDIUM),
        None => (title, 12.5, FontWeight::SEMIBOLD),
    };

    let show_pause = state.task_running
        && !paused
        && !is_error
        && state.pending_guard.is_none()
        && !state.voice_ptt_active;

    div()
        .flex()
        .flex_row()
        .items_center()
        .w_full()
        .h_full()
        .pl(px(5.0))
        .pr(px(5.5))
        .gap(px(8.0))
        .child(div().flex_shrink_0().pr(px(1.0)).child(render_bar_mark(
            mark_pose,
            palette,
            HUD_MARK_SIZE,
            live_elapsed,
            mark,
        )))
        .child(
            div()
                .id("hud-working-status")
                .flex()
                .flex_row()
                .items_center()
                .flex_1()
                .min_w_0()
                .h_full()
                .gap(px(6.0))
                .when(can_steer, |this| {
                    this.cursor_pointer()
                        .on_click(actions.click(|this, window, cx| {
                            this.expand_hud();
                            this.focus_prompt_input(window, cx);
                            cx.notify();
                        }))
                })
                .when(is_error, |this| {
                    this.cursor_pointer()
                        .on_click(actions.click(|this, _window, cx| {
                            this.open_settings_for_error(cx);
                            cx.notify();
                        }))
                })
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

/// Ready-row open-mic Stop button: stops continuous wake listening and returns the mascot to its
/// dormant Paused pose (the old version called `stop_task`, which left wake monitoring running).
fn listen_stop_circle_button(palette: &ScribblePalette, actions: &AppActions) -> impl IntoElement {
    div()
        .id("hud-ready-stop-btn")
        .cursor_pointer()
        .flex()
        .items_center()
        .justify_center()
        .flex_shrink_0()
        .w(px(28.0))
        .h(px(28.0))
        .hover(|s| s.opacity(0.88))
        .on_click(actions.click(|this, _window, _cx| {
            if this.state.wake_word_enabled {
                this.toggle_wake_word();
            }
            if this.state.voice_ptt_active {
                this.stop_task();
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
            this.dismiss_error();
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
    mark: BarMark,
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
        .child(render_bar_mark(
            CuePose::Done,
            palette,
            24.0,
            live_elapsed,
            mark,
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
///
/// Error copy or `CuePose::Error` ALWAYS renders with `CuePose::Error` (never `CuePose::Done`)
/// and dismisses immediately on click when `actions` is provided.
pub fn render_reply_card(
    text: &str,
    pose: CuePose,
    palette: ScribblePalette,
    live_elapsed: Option<f32>,
    actions: Option<&AppActions>,
) -> Div {
    let effective_pose = reply_card_pose(text, pose, false);
    let is_error = effective_pose == CuePose::Error;
    let compact = text.chars().count() <= 44 && !text.contains('\n');
    let padding = if compact { 10.0 } else { 12.0 };
    let mark_size = if compact { 26.0 } else { 30.0 };

    let mut row = div()
        .flex()
        .flex_row()
        .gap(px(8.0))
        .w_full()
        .child(render_cue_mark_clocked(
            effective_pose,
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
                    .text_color(if is_error {
                        palette.vermilion
                    } else {
                        palette.ink
                    })
                    .child(text.to_string()),
            ),
        );
    row = if compact {
        row.items_center()
    } else {
        row.items_start()
    };

    let border_color = if is_error {
        palette.vermilion
    } else {
        palette.ink
    };
    let card = scribble_surface(
        12.0,
        ScribbleMetrics::SHADOW_OFFSET,
        ScribbleMetrics::LINE,
        padding,
        if is_error {
            "reply.error_card"
        } else {
            "reply.card"
        },
        palette.card,
        border_color,
        palette.ink,
        Some(HUD_REPLY_W),
        None,
        row,
    );
    if is_error && let Some(actions) = actions {
        div().child(
            div()
                .id("hud-error-reply-card")
                .cursor_pointer()
                .on_click(actions.click(|this, _window, _cx| {
                    this.dismiss_error();
                }))
                .child(card),
        )
    } else {
        card
    }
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
                    TransitionProgress::settled(1.0).notch_retract_transform(
                        (HUD_NOTCH_W, HUD_TUCKED_H),
                        (bar_w, bar_h),
                        HUD_TUCKED_BOTTOM_RADIUS,
                        HUD_NOTCH_BOTTOM_RADIUS,
                        app.reduce_motion,
                    ),
                    true,
                    app.reduce_motion,
                    None,
                    BarMark::settled(bar_mark_pose(state, &mode)),
                    &app.prompt_scroll_handle,
                ))
                .when_some(reply, |this, text| {
                    let pose =
                        reply_card_pose(&text, state.settings.pose, state.voice_error.is_some());
                    this.child(div().mt(px(HUD_REPLY_GAP)).child(render_reply_card(
                        &text,
                        pose,
                        palette,
                        None,
                        Some(actions),
                    )))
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
                .child("DEV · POSE PREVIEW (1-8)"),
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
    use crate::app_state::HudAnimationState;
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
        let mut state = CueAppState::default();
        assert_eq!(resolve_hud_mode(&state), HudMode::Ready { open_mic: false });
        let expected_tucked = if hud_has_notch_display() {
            (HUD_NOTCH_W, HUD_TUCKED_H)
        } else {
            (HUD_COMPACT_W, HUD_COMPACT_H)
        };
        assert_eq!(ambient_surface_size(&state), expected_tucked);
        state.hud_retracted = false;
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
        assert_eq!((w, h), (HUD_EXPANDED_W, HUD_TYPING_H));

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
        assert_eq!(resolved_status_title(&state), "A very long error label…");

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
        // Error bar widens to HUD_ERROR_W so "Voice unavailable" never truncates.
        assert_eq!(bar_target_size(&state).0, HUD_ERROR_W);
        const { assert!(HUD_ERROR_W > HUD_COLLAPSED_W) };

        // Specific actionable labels for permission and missing-device errors.
        state.record_voice_error(
            "Microphone permission denied: Enable Aere Cue in System Settings".to_string(),
            true,
        );
        assert_eq!(
            error_label(&state).as_deref(),
            Some("Mic permission denied")
        );

        state.record_voice_error(
            "Speech Recognition permission denied in System Settings".to_string(),
            true,
        );
        assert_eq!(error_label(&state).as_deref(), Some("Speech access denied"));

        state.record_voice_error(
            "Microphone unavailable: no default OS audio input device available".to_string(),
            true,
        );
        assert_eq!(error_label(&state).as_deref(), Some("No microphone found"));
    }

    #[test]
    fn expanded_typing_window_hugs_the_typing_row_and_reply_keeps_drawer_height() {
        let mut state = CueAppState::default();
        // Idle retracted at launch: window hugs the tucked notch/compact pill so no
        // transparent click-blocking strip hangs below the hardware notch.
        let (tucked_w, tucked_h) = ambient_window_size(&state);
        let (expected_tucked_w, expected_tucked_h) = if hud_has_notch_display() {
            (HUD_NOTCH_W, HUD_TUCKED_H)
        } else {
            (HUD_COMPACT_W, HUD_COMPACT_H)
        };
        assert_eq!(tucked_w, expected_tucked_w + HUD_SHADOW_PAD_X * 2.0);
        assert_eq!(
            tucked_h,
            hud_top_inset() + expected_tucked_h + HUD_SHADOW_PAD_BOTTOM
        );

        // Hover-peeked collapsed bar: 185 × 72.
        state.hud_retracted = false;
        let (collapsed_w, collapsed_h) = ambient_window_size(&state);
        assert_eq!(collapsed_w, HUD_COLLAPSED_W + HUD_SHADOW_PAD_X * 2.0);
        assert_eq!(
            collapsed_h,
            hud_top_inset() + HUD_COLLAPSED_H + HUD_SHADOW_PAD_BOTTOM
        );

        // Typing: the window hugs the 456 × 80 bar (+ shadow margin) instead of reserving the
        // 224 pt reply drawer as a transparent click-blocking hit-target.
        state.expand_hud();
        let (expanded_w, expanded_h) = ambient_window_size(&state);
        assert_eq!(expanded_w, HUD_EXPANDED_W + HUD_SHADOW_PAD_X * 2.0);
        assert_eq!(
            expanded_h,
            hud_top_inset() + HUD_TYPING_H + HUD_SHADOW_PAD_BOTTOM
        );
        assert_eq!(expanded_h - collapsed_h, 8.0);
        assert_eq!(ambient_surface_size(&state), (HUD_EXPANDED_W, HUD_TYPING_H));

        // A finished-task reply overlay still expands to the full 456 × 224 drawer.
        let mut reply = CueAppState::default();
        reply.settings.pose = CuePose::Done;
        reply.status_message = "Opened Calculator.".to_string();
        let (reply_w, reply_h) = ambient_window_size(&reply);
        assert_eq!(reply_w, HUD_EXPANDED_W + HUD_SHADOW_PAD_X * 2.0);
        assert_eq!(
            reply_h,
            hud_top_inset() + HUD_EXPANDED_H + HUD_SHADOW_PAD_BOTTOM
        );
        assert_eq!(
            ambient_surface_size(&reply),
            (HUD_EXPANDED_W, HUD_EXPANDED_H)
        );
    }

    #[test]
    fn animated_surface_size_interpolates_notch_expand_and_retract() {
        let collapsed = CueAppState::default();
        assert_eq!(
            ambient_surface_size_animated(&collapsed, 0.0),
            (HUD_COLLAPSED_W, HUD_COLLAPSED_H)
        );
        // Without reply copy the drawer only grows to the 80 pt typing row.
        assert_eq!(
            ambient_surface_size_animated(&collapsed, 1.0),
            (HUD_EXPANDED_W, HUD_TYPING_H)
        );
        let mid = ambient_surface_size_animated(&collapsed, 0.5);
        assert!((mid.0 - 320.5).abs() < 0.01);
        assert!((mid.1 - 76.0).abs() < 0.01);

        let mut expanded = CueAppState::default();
        expanded.expand_hud();
        assert_eq!(
            ambient_surface_size_animated(&expanded, 0.0),
            (HUD_COLLAPSED_W, HUD_COLLAPSED_H)
        );
        assert_eq!(
            ambient_surface_size_animated(&expanded, 1.0),
            (HUD_EXPANDED_W, HUD_TYPING_H)
        );
        // Retracting (expanded state still requested while progress falls): same glide curve.
        assert_eq!(
            ambient_surface_size_animated(&expanded, 0.25),
            (
                HUD_COLLAPSED_W + (HUD_EXPANDED_W - HUD_COLLAPSED_W) * 0.25,
                HUD_COLLAPSED_H + (HUD_TYPING_H - HUD_COLLAPSED_H) * 0.25
            )
        );

        // Done reply: the drawer reaches the full 456 × 224 reply canvas.
        let mut reply = CueAppState::default();
        reply.settings.pose = CuePose::Done;
        reply.status_message = "Opened Calculator.".to_string();
        assert_eq!(
            ambient_surface_size_animated(&reply, 0.0),
            (HUD_COLLAPSED_W, HUD_COLLAPSED_H)
        );
        assert_eq!(
            ambient_surface_size_animated(&reply, 1.0),
            (HUD_EXPANDED_W, HUD_EXPANDED_H)
        );
        let mid_reply = ambient_surface_size_animated(&reply, 0.5);
        assert!((mid_reply.0 - 320.5).abs() < 0.01);
        assert!((mid_reply.1 - 148.0).abs() < 0.01);
    }

    #[test]
    fn typing_window_stays_hugged_and_reply_canvas_tracks_reply_fade() {
        use crate::motion::FRAME_60FPS_DT;

        // Settled typing window: 456 × 80 surface (+ shadow margins), never 456 × 224.
        let mut typing = CueAppState::default();
        typing.prepare_type_mode();
        let mut anim = HudAnimationState::default();
        anim.tick(
            0.0,
            ambient_expanded(&typing),
            None,
            None,
            None,
            false,
            false,
        );
        for _ in 0..20 {
            anim.tick(
                FRAME_60FPS_DT,
                ambient_expanded(&typing),
                None,
                None,
                None,
                false,
                false,
            );
        }
        let settled_typing = ambient_window_size_animated(&typing, &anim);
        assert_eq!(settled_typing, ambient_window_size(&typing));
        assert_eq!(
            settled_typing.1,
            hud_top_inset() + HUD_TYPING_H + HUD_SHADOW_PAD_BOTTOM
        );

        // Mid-expand the typing window stays bounded by the 80 pt row (no early ballooning).
        let mut mid_anim = HudAnimationState::default();
        for _ in 0..4 {
            mid_anim.tick(
                FRAME_60FPS_DT,
                ambient_expanded(&typing),
                None,
                None,
                None,
                false,
                false,
            );
        }
        let (_, mid_h) = ambient_window_size_animated(&typing, &mid_anim);
        assert!(mid_h > hud_top_inset() + HUD_COLLAPSED_H + HUD_SHADOW_PAD_BOTTOM);
        assert!(mid_h <= hud_top_inset() + HUD_TYPING_H + HUD_SHADOW_PAD_BOTTOM);

        // Done reply: the reply card fade grows the window to the full 224 pt drawer.
        let reply_copy = "Opened Calculator.".to_string();
        let mut reply = CueAppState::default();
        reply.settings.pose = CuePose::Done;
        reply.status_message = reply_copy.clone();
        let mut anim = HudAnimationState::default();
        anim.tick(
            0.0,
            ambient_expanded(&reply),
            None,
            None,
            Some(reply_copy.clone()),
            false,
            false,
        );
        for _ in 0..20 {
            anim.tick(
                FRAME_60FPS_DT,
                ambient_expanded(&reply),
                None,
                None,
                Some(reply_copy.clone()),
                false,
                false,
            );
        }
        assert_eq!(
            ambient_window_size_animated(&reply, &anim),
            ambient_window_size(&reply)
        );
        assert_eq!(
            ambient_window_size_animated(&reply, &anim).1,
            hud_top_inset() + HUD_EXPANDED_H + HUD_SHADOW_PAD_BOTTOM
        );

        // Clicking into typing fades the reply away: the window shrinks monotonically from the
        // 224 pt drawer to the 80 pt typing row and never blocks a larger transparent strip.
        reply.prepare_type_mode();
        let mut heights = vec![ambient_window_size_animated(&reply, &anim).1];
        anim.tick(
            0.0,
            ambient_expanded(&reply),
            None,
            None,
            None,
            false,
            false,
        );
        for _ in 0..20 {
            anim.tick(
                FRAME_60FPS_DT,
                ambient_expanded(&reply),
                None,
                None,
                None,
                false,
                false,
            );
            heights.push(ambient_window_size_animated(&reply, &anim).1);
        }
        let typing_floor = hud_top_inset() + HUD_TYPING_H + HUD_SHADOW_PAD_BOTTOM;
        assert!(
            heights.iter().all(|h| *h >= typing_floor - 0.01),
            "reply fade-out must never undershoot the typing row: {heights:?}"
        );
        assert!(
            heights.windows(2).all(|pair| pair[1] <= pair[0] + 0.01),
            "reply fade-out heights must shrink monotonically: {heights:?}"
        );
        assert_eq!(*heights.last().unwrap(), typing_floor);
        assert_eq!(
            ambient_window_size_animated(&reply, &anim),
            ambient_window_size(&reply)
        );
    }

    #[test]
    fn animated_window_size_matches_static_contract_at_every_settled_target() {
        use crate::app_state::HudAnimationState;
        use crate::motion::FRAME_60FPS_DT;

        // 1. Tucked resting pill (default idle state).
        let mut state = CueAppState::default();
        let mut anim = HudAnimationState::default();
        assert_eq!(
            ambient_window_size_animated(&state, &anim),
            ambient_window_size(&state)
        );
        let (expected_tucked_w, expected_tucked_h) = if hud_has_notch_display() {
            (HUD_NOTCH_W, HUD_TUCKED_H)
        } else {
            (HUD_COMPACT_W, HUD_COMPACT_H)
        };
        assert_eq!(
            ambient_window_size_animated(&state, &anim),
            (
                expected_tucked_w + HUD_SHADOW_PAD_X * 2.0,
                hud_top_inset() + expected_tucked_h + HUD_SHADOW_PAD_BOTTOM
            )
        );
        assert_eq!(
            ambient_hover_surface_size(&state, &anim),
            (expected_tucked_w, expected_tucked_h)
        );

        // 1b. Hover-peeked collapsed resting pill.
        state.hud_retracted = false;
        let _ = anim.sync_retract_from_state(&state, false);
        for _ in 0..20 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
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
        for _ in 0..20 {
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

    #[test]
    fn border_tone_is_muted_for_resting_and_accent_only_for_open_mic_or_error() {
        let mut state = CueAppState::default();
        assert_eq!(
            hud_border_tone(&state, &resolve_hud_mode(&state)),
            HudBorderTone::Normal
        );

        // Open-mic ready pulses cursor red; regular resting must never be red.
        state.wake_word_enabled = true;
        state.voice_wake_active = true;
        assert_eq!(resolve_hud_mode(&state), HudMode::Ready { open_mic: true });
        assert_eq!(
            hud_border_tone(&state, &resolve_hud_mode(&state)),
            HudBorderTone::Accent
        );

        // Paused uses the amber warning tone.
        state.voice_wake_active = false;
        state.settings.pose = CuePose::Paused;
        assert_eq!(
            hud_border_tone(&state, &resolve_hud_mode(&state)),
            HudBorderTone::Warning
        );

        // Errors override everything with the accent; typing uses the neutral U stroke.
        state.settings.pose = CuePose::Error;
        state.status_message = "Network unavailable".to_string();
        assert_eq!(
            hud_border_tone(&state, &resolve_hud_mode(&state)),
            HudBorderTone::Accent
        );
        state.settings.pose = CuePose::Resting;
        state.status_message.clear();
        state.prepare_type_mode();
        assert_eq!(
            hud_border_tone(&state, &resolve_hud_mode(&state)),
            HudBorderTone::Normal
        );

        let palette = hud_shell_palette();
        assert_eq!(
            hud_border_color(HudBorderTone::Accent, &palette),
            palette.vermilion
        );
        assert_eq!(
            hud_border_color(HudBorderTone::Warning, &palette),
            palette.amber
        );
        assert_eq!(
            hud_border_color(HudBorderTone::Normal, &palette),
            palette.ink.opacity(0.36)
        );
    }

    #[test]
    fn every_hud_state_resolves_expected_mode_and_surface() {
        // 1. Idle resting pill (tucked by default, collapsed Ready bar on hover-peek).
        let mut state = CueAppState::default();
        assert_eq!(resolve_hud_mode(&state), HudMode::Ready { open_mic: false });
        let expected_tucked = if hud_has_notch_display() {
            (HUD_NOTCH_W, HUD_TUCKED_H)
        } else {
            (HUD_COMPACT_W, HUD_COMPACT_H)
        };
        assert_eq!(ambient_surface_size(&state), expected_tucked);
        state.hud_retracted = false;
        assert_eq!(
            ambient_surface_size(&state),
            (HUD_COLLAPSED_W, HUD_COLLAPSED_H)
        );
        assert_eq!(working_mark_pose(&state), CuePose::Resting);

        // 2. Typing (single click expands + focuses; mode is Typing and reply is suppressed).
        state.prepare_type_mode();
        assert!(state.hud_expanded);
        assert_eq!(state.focused_input, Some(InputField::HudPrompt));
        assert_eq!(
            resolve_hud_mode(&state),
            HudMode::Typing { steering: false }
        );
        assert_eq!(typing_mark_pose(false), CuePose::Confirming);

        // 3. Push-to-talk listening clears the prompt focus and owns the working row.
        state.begin_voice_listen();
        assert_eq!(state.focused_input, None);
        assert_eq!(resolve_hud_mode(&state), HudMode::Working);
        assert_eq!(resolved_status_title(&state), "Listening");
        assert_eq!(working_mark_pose(&state), CuePose::Listening);
        state.end_voice_listen(true);

        // 4. Running task: Thinking → Working (Acting live status) → steering Typing.
        state.task_running = true;
        state.hud_expanded = true;
        state.settings.pose = CuePose::Thinking;
        state.status_message = "Thinking".to_string();
        assert_eq!(resolve_hud_mode(&state), HudMode::Working);
        assert_eq!(resolved_status_title(&state), "Thinking");
        assert_eq!(working_mark_pose(&state), CuePose::Thinking);
        // The working row stays notch-docked even though task launch left `hud_expanded` true.
        assert!(!ambient_expanded(&state));
        assert_eq!(
            ambient_surface_size(&state),
            (HUD_COLLAPSED_W, HUD_COLLAPSED_H)
        );

        state.settings.pose = CuePose::Acting;
        state.status_message = "Opening YouTube".to_string();
        assert_eq!(resolved_status_title(&state), "Opening YouTube");
        assert_eq!(working_mark_pose(&state), CuePose::Acting);

        state.prepare_type_mode();
        assert_eq!(resolve_hud_mode(&state), HudMode::Typing { steering: true });
        assert_eq!(typing_mark_pose(true), CuePose::Acting);

        // 5. Paused: wider 344 bar, amber warning, Resume button row.
        state.settings.pose = CuePose::Paused;
        state.focused_input = None;
        assert_eq!(resolve_hud_mode(&state), HudMode::Working);
        assert_eq!(resolved_status_title(&state), "Paused");
        assert_eq!(
            bar_dimensions(&state, &HudMode::Working),
            (HUD_PAUSED_W, HUD_COLLAPSED_H)
        );
        assert_eq!(working_mark_pose(&state), CuePose::Paused);
        assert!(!ambient_expanded(&state));

        // 6. Confirming: waiting title + attached card + confirming mascot.
        state.settings.pose = CuePose::Confirming;
        state.pending_guard = Some(crate::app_state::PendingGuard {
            source: crate::app_state::GuardSource::Demo(DemoAction::StripePlaceOrder),
            risk: sample_risk(),
        });
        assert_eq!(resolve_hud_mode(&state), HudMode::Working);
        assert_eq!(resolved_status_title(&state), "Waiting for you");
        assert_eq!(working_mark_pose(&state), CuePose::Confirming);

        // 7. Error: trimmed single-line label, red tone, Error mascot.
        state.pending_guard = None;
        state.settings.pose = CuePose::Error;
        state.status_message = "Network\nunavailable while opening YouTube".to_string();
        assert_eq!(
            error_label(&state).as_deref(),
            Some("Network unavailable whi…")
        );
        assert_eq!(resolved_status_title(&state), "Network unavailable whi…");

        // Safety outcomes read as intentional short labels, never mid-word prefixes.
        state.status_message =
            "Task failed: action hard-blocked: security find-generic-password".to_string();
        assert_eq!(error_label(&state).as_deref(), Some("Blocked"));
        state.status_message = "Task failed: action requires confirmation: echo hi".to_string();
        assert_eq!(error_label(&state).as_deref(), Some("Confirmation needed"));
        state.status_message = "Action denied: Denied by user on Confirm Card".to_string();
        assert_eq!(error_label(&state).as_deref(), Some("Action denied"));

        // 8. Done with reply: expands automatically, Ready row + reply overlay.
        state.task_running = false;
        state.hud_expanded = false;
        state.settings.pose = CuePose::Done;
        state.status_message = "Opened YouTube and searched for lofi beats.".to_string();
        assert_eq!(resolve_hud_mode(&state), HudMode::Ready { open_mic: false });
        assert_eq!(
            ambient_surface_size(&state),
            (HUD_EXPANDED_W, HUD_EXPANDED_H)
        );
        assert_eq!(
            ambient_reply_display(&state).as_deref(),
            Some("Opened YouTube and searched for lofi beats.")
        );

        // 9. Stopped task shows the Undo chip; undo no longer resurrects a phantom Working pose.
        state.settings.pose = CuePose::Acting;
        state.task_running = true;
        state.stop_action();
        state.task_running = false;
        state.settings.pose = CuePose::Resting;
        assert!(matches!(
            resolve_hud_mode(&state),
            HudMode::UndoChip { ref summary } if summary == "Stopped active task"
        ));
        assert!(state.undo_last_action());
        assert_eq!(state.settings.pose, CuePose::Resting);
        assert_eq!(resolve_hud_mode(&state), HudMode::Ready { open_mic: false });
    }

    #[test]
    fn done_reply_click_opens_focused_typing_and_escape_restores_reply() {
        let mut state = CueAppState::default();
        state.settings.pose = CuePose::Done;
        state.status_message = "Opened YouTube and searched for lofi beats.".to_string();
        assert_eq!(resolve_hud_mode(&state), HudMode::Ready { open_mic: false });
        assert!(ambient_expanded(&state));

        // What the ready-row / reply click handler does (and what `focus_prompt_input` calls):
        state.expand_hud();
        state.set_focused_input(Some(InputField::HudPrompt));
        assert_eq!(
            resolve_hud_mode(&state),
            HudMode::Typing { steering: false }
        );
        assert_eq!(ambient_reply_display(&state), None);
        assert_eq!(typing_mark_pose(false), CuePose::Confirming);

        // Escape: clear focus and collapse; the Done reply comes back exactly as before.
        state.set_focused_input(None);
        state.collapse_hud_if_idle();
        assert_eq!(resolve_hud_mode(&state), HudMode::Ready { open_mic: false });
        assert_eq!(
            ambient_reply_display(&state).as_deref(),
            Some("Opened YouTube and searched for lofi beats.")
        );
    }

    #[test]
    fn typing_mode_and_voice_capture_cannot_both_own_the_bar() {
        let mut state = CueAppState::default();
        state.prepare_type_mode();
        assert_eq!(state.focused_input, Some(InputField::HudPrompt));
        // Even if a caller leaves the prompt focused, an active capture wins the row.
        state.voice_ptt_active = true;
        state.settings.pose = CuePose::Listening;
        assert_eq!(resolve_hud_mode(&state), HudMode::Working);
        assert_eq!(resolved_status_title(&state), "Listening");

        // Normal voice entry clears the stale prompt focus outright.
        state.voice_ptt_active = false;
        state.settings.pose = CuePose::Resting;
        state.focused_input = Some(InputField::HudPrompt);
        state.hud_expanded = true;
        state.begin_voice_listen();
        assert_eq!(state.focused_input, None);
        assert_eq!(resolve_hud_mode(&state), HudMode::Working);

        // Collapse is deferred while push-to-talk is still capturing.
        state.set_focused_input(None);
        state.collapse_hud_if_idle();
        assert!(state.hud_expanded);
        state.end_voice_listen(true);
        assert!(!state.hud_expanded);
    }

    #[test]
    fn working_status_opens_steering_only_during_live_task_work() {
        let mut state = CueAppState::default();
        assert!(!working_status_opens_steering(&state));

        state.task_running = true;
        state.settings.pose = CuePose::Thinking;
        state.hud_expanded = true;
        assert!(working_status_opens_steering(&state));
        state.settings.pose = CuePose::Acting;
        assert!(working_status_opens_steering(&state));

        state.settings.pose = CuePose::Paused;
        assert!(!working_status_opens_steering(&state));
        state.settings.pose = CuePose::Acting;
        state.pending_guard = Some(crate::app_state::PendingGuard {
            source: crate::app_state::GuardSource::Demo(DemoAction::StripePlaceOrder),
            risk: sample_risk(),
        });
        assert!(!working_status_opens_steering(&state));
        state.pending_guard = None;
        state.voice_ptt_active = true;
        assert!(!working_status_opens_steering(&state));
        state.voice_ptt_active = false;
        state.focused_input = Some(InputField::HudPrompt);
        assert!(!working_status_opens_steering(&state));
        state.focused_input = None;
        state.settings.pose = CuePose::Error;
        state.status_message = "boom".to_string();
        assert!(!working_status_opens_steering(&state));
    }

    #[test]
    fn stop_on_idle_or_error_leaves_no_spurious_undo_chip() {
        // Idle Escape / stop with a stale voice error: clears the error, keeps Ready, no history.
        let mut state = CueAppState {
            voice_error: Some("Microphone unavailable".to_string()),
            ..CueAppState::default()
        };
        assert_eq!(resolve_hud_mode(&state), HudMode::Working);
        state.stop_action();
        assert!(state.voice_error.is_none());
        assert!(state.history.is_empty());
        assert_eq!(resolve_hud_mode(&state), HudMode::Ready { open_mic: false });

        // Error dismiss from an actual Error pose is also clean once the transient stop entry
        // is removed (the handler still pops defensively).
        state.settings.pose = CuePose::Acting;
        state.task_running = true;
        state.stop_action();
        state.task_running = false;
        assert_eq!(state.history.len(), 1);
        if state
            .history
            .last()
            .is_some_and(|entry| entry.description == "Stopped active task")
        {
            state.history.pop();
        }
        assert_eq!(resolve_hud_mode(&state), HudMode::Ready { open_mic: false });
    }

    #[test]
    fn paused_window_width_interpolates_smoothly_between_185_and_344() {
        use crate::motion::FRAME_60FPS_DT;

        let mut state = CueAppState::default();
        state.settings.pose = CuePose::Paused;
        state.task_running = true;
        let settled = ambient_window_size(&state);
        assert_eq!(
            settled.0,
            HUD_PAUSED_W + HUD_SHADOW_PAD_X * 2.0,
            "paused static width"
        );

        let mut anim = HudAnimationState::default();
        let start = ambient_window_size_animated(&state, &anim);
        assert_eq!(start.0, HUD_COLLAPSED_W + HUD_SHADOW_PAD_X * 2.0);
        assert!(anim.bar_is_animating());
        let mut mid_w = start.0;
        for _ in 0..4 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, true, false);
            mid_w = ambient_window_size_animated(&state, &anim).0;
        }
        assert!(
            mid_w > HUD_COLLAPSED_W + HUD_SHADOW_PAD_X * 2.0
                && mid_w < HUD_PAUSED_W + HUD_SHADOW_PAD_X * 2.0,
            "mid paused width {mid_w}"
        );
        for _ in 0..8 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, true, false);
        }
        assert_eq!(ambient_window_size_animated(&state, &anim), settled);
    }

    #[test]
    fn hud_form_and_visible_bar_size_retract_into_notch_and_expand_on_hover_or_activity() {
        use crate::motion::FRAME_60FPS_DT;

        let mut state = CueAppState::default();
        let mut anim = HudAnimationState::default();

        // Idle default: tucked into the hardware notch on macOS, compact pill on non-notch.
        assert_eq!(resolve_hud_form(&state, true), HudForm::Notch);
        assert_eq!(resolve_hud_form(&state, false), HudForm::Compact);
        assert_eq!(
            visible_bar_size(&state, &anim, true),
            (HUD_NOTCH_W, HUD_TUCKED_H)
        );
        assert_eq!(
            visible_bar_size(&state, &anim, false),
            (HUD_COMPACT_W, HUD_COMPACT_H)
        );

        // Hover-peek expands smoothly from HUD_TUCKED_H (36) -> HUD_COLLAPSED_H (72).
        state.set_hud_retracted_immediately(false);
        assert_eq!(resolve_hud_form(&state, true), HudForm::Full);
        assert!(anim.sync_retract_from_state(&state, false));
        for _ in 0..4 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        let (_, mid_h) = visible_bar_size(&state, &anim, true);
        assert!(
            mid_h > HUD_TUCKED_H && mid_h < HUD_COLLAPSED_H,
            "mid-expand height should be between 36 and 72, got {mid_h}"
        );
        for _ in 0..16 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        assert_eq!(
            visible_bar_size(&state, &anim, true),
            (HUD_COLLAPSED_W, HUD_COLLAPSED_H)
        );

        // Returning to tucked retracts smoothly back to 36 pt (Weighted Silk 240 ms = 15 frames at 60 fps).
        state.set_hud_retracted_immediately(true);
        assert!(anim.sync_retract_from_state(&state, false));
        for _ in 0..16 {
            anim.tick(FRAME_60FPS_DT, false, None, None, None, false, false);
        }
        assert_eq!(
            visible_bar_size(&state, &anim, true),
            (HUD_NOTCH_W, HUD_TUCKED_H)
        );
    }

    #[test]
    fn multiline_typing_grows_smoothly_from_one_line_to_five_lines_and_caps_with_scroll() {
        use crate::motion::FRAME_60FPS_DT;

        let mut state = CueAppState::default();
        state.prepare_type_mode();

        // 1. Empty / short single-line message stays at exact HUD_TYPING_ROW_H (48) / HUD_TYPING_H (80).
        assert_eq!(typing_visible_lines(&state), 1);
        assert_eq!(typing_row_height(&state), HUD_TYPING_ROW_H);
        assert_eq!(typing_surface_height(&state), HUD_TYPING_H);
        assert_eq!(
            ambient_window_size(&state),
            (
                HUD_EXPANDED_W + HUD_SHADOW_PAD_X * 2.0,
                hud_top_inset() + HUD_TYPING_H + HUD_SHADOW_PAD_BOTTOM
            )
        );

        // 2. Real-world long Discord prompt wraps cleanly onto 2+ lines instead of clipping.
        state.insert_prompt_text(
            "open discord go to #san-tics chat and type, i used the new notch typing bar",
        );
        let lines_2 = typing_visible_lines(&state);
        assert!(
            (2..=3).contains(&lines_2),
            "expected 2-3 wrapped lines, got {lines_2}"
        );
        let expected_row_h = lines_2 as f32 * HUD_TYPING_LINE_H + HUD_TYPING_PAD_Y * 2.0;
        assert_eq!(typing_row_height(&state), expected_row_h);
        assert_eq!(typing_surface_height(&state), HUD_NOTCH_H + expected_row_h);
        assert_eq!(
            ambient_window_size(&state).1,
            hud_top_inset() + HUD_NOTCH_H + expected_row_h + HUD_SHADOW_PAD_BOTTOM
        );

        // 3. Explicit Shift+Enter newlines grow line-by-line up to HUD_TYPING_MAX_LINES (5).
        state.clear_prompt();
        for expected_lines in 1..=HUD_TYPING_MAX_LINES {
            if expected_lines > 1 {
                state.insert_prompt_newline();
            }
            state.insert_prompt_text(&format!("line {expected_lines}"));
            assert_eq!(typing_visible_lines(&state), expected_lines);
            assert_eq!(
                typing_surface_height(&state),
                HUD_NOTCH_H + expected_lines as f32 * HUD_TYPING_LINE_H + HUD_TYPING_PAD_Y * 2.0
            );
        }
        assert_eq!(typing_surface_height(&state), HUD_TYPING_MAX_H);

        // 4. Beyond 5 lines, visible height caps cleanly at HUD_TYPING_MAX_H (160 pt) and scrolls.
        for extra in 6..=9 {
            state.insert_prompt_newline();
            state.insert_prompt_text(&format!("line {extra}"));
        }
        assert_eq!(typing_visible_lines(&state), HUD_TYPING_MAX_LINES);
        assert_eq!(typing_row_height(&state), HUD_TYPING_MAX_ROW_H);
        assert_eq!(typing_surface_height(&state), HUD_TYPING_MAX_H);

        // 5. Animated window size tracks the multiline typing height smoothly without clipping.
        let mut anim = HudAnimationState::default();
        anim.tick(0.0, ambient_expanded(&state), None, None, None, true, false);
        for _ in 0..20 {
            anim.tick(
                FRAME_60FPS_DT,
                ambient_expanded(&state),
                None,
                None,
                None,
                true,
                false,
            );
        }
        assert_eq!(
            ambient_window_size_animated(&state, &anim),
            ambient_window_size(&state)
        );
        assert_eq!(
            ambient_window_size_animated(&state, &anim).1,
            hud_top_inset() + HUD_TYPING_MAX_H + HUD_SHADOW_PAD_BOTTOM
        );

        // 6. Steering mode while a task is running also grows cleanly with multiline input.
        state.task_running = true;
        assert_eq!(resolve_hud_mode(&state), HudMode::Typing { steering: true });
        assert_eq!(
            bar_dimensions(&state, &HudMode::Typing { steering: true }),
            (HUD_TYPING_W, HUD_TYPING_MAX_H)
        );
    }

    #[test]
    fn long_300_char_paste_and_unbroken_url_wrap_and_auto_scroll_caret_into_view() {
        let mut state = CueAppState::default();
        state.prepare_type_mode();

        let paragraph = "Please open Discord, navigate to the #san-tics channel, scroll through the latest design feedback thread, summarize the three main action items in a crisp bulleted reply, and then double-check that the release notes mention multiline auto-grow, smooth vertical scrolling, and full keyboard editing support across macOS, Windows, and Linux.";
        assert!(
            paragraph.chars().count() > 300,
            "fixture must exceed 300 chars"
        );
        assert!(state.paste_into_focused_input(paragraph));
        assert_eq!(state.prompt_input, paragraph);

        let max_w = typing_input_max_width(&state);
        let layout =
            layout_prompt_text(&state.prompt_input, state.effective_prompt_cursor(), max_w);
        assert!(
            layout.lines.len() > HUD_TYPING_MAX_LINES,
            "300+ char paragraph should wrap past {} lines, got {}",
            HUD_TYPING_MAX_LINES,
            layout.lines.len()
        );
        // Every wrapped line fits within max_w (no horizontal clipping behind the mic button).
        for line in &layout.lines {
            let line_w: f32 = line.text.chars().map(char_advance_pt).sum();
            assert!(
                line_w <= max_w + 15.0,
                "wrapped line exceeded width budget ({line_w} > {max_w}): {:?}",
                line.text
            );
        }
        // Caret sits at the very end of the last wrapped line.
        let last_idx = layout.lines.len() - 1;
        assert_eq!(layout.caret_line, last_idx);
        assert_eq!(
            layout.caret_col,
            layout.lines[last_idx].text.chars().count()
        );

        // Auto-scroll moves viewport down so the bottom caret line is visible.
        let scrolled_bottom = compute_typing_scroll_offset(
            0.0,
            layout.caret_line,
            layout.lines.len(),
            HUD_TYPING_MAX_LINES,
            HUD_TYPING_LINE_H,
        );
        let expected_max_scroll =
            (layout.lines.len() - HUD_TYPING_MAX_LINES) as f32 * HUD_TYPING_LINE_H;
        assert_eq!(scrolled_bottom, expected_max_scroll);
        assert!(scrolled_bottom > 0.0);

        // Moving caret back to Home (line 0) scrolls viewport right back to the top (0.0).
        assert!(state.move_prompt_cursor_home());
        let top_layout =
            layout_prompt_text(&state.prompt_input, state.effective_prompt_cursor(), max_w);
        assert_eq!(top_layout.caret_line, 0);
        assert_eq!(top_layout.caret_col, 0);
        let scrolled_top = compute_typing_scroll_offset(
            scrolled_bottom,
            top_layout.caret_line,
            top_layout.lines.len(),
            HUD_TYPING_MAX_LINES,
            HUD_TYPING_LINE_H,
        );
        assert_eq!(scrolled_top, 0.0);

        // Unbroken 140-char URL with zero spaces still hard-wraps cleanly across multiple lines.
        state.clear_prompt();
        let url = "https://example.com/very/long/unbroken/path/segment/with/no/spaces/at/all/for/testing/horizontal/clipping/prevention/in/notch/bar/1234567890";
        state.insert_prompt_text(url);
        let url_lines = wrap_prompt_lines(&state.prompt_input, max_w);
        assert!(
            url_lines.len() >= 3,
            "unbroken URL must hard-wrap across lines, got {}",
            url_lines.len()
        );
        let rejoined: String = url_lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(rejoined, url);
    }

    #[test]
    fn caret_positioning_across_wrapped_lines_and_hard_newlines_is_exact() {
        // Explicit newlines: caret before '\n' stays on line 0; caret after '\n' moves to line 1 col 0.
        let text = "first\nsecond\n";
        let before_nl = layout_prompt_text(text, 5, HUD_TYPING_INPUT_MAX_W);
        assert_eq!(before_nl.lines.len(), 3);
        assert_eq!((before_nl.caret_line, before_nl.caret_col), (0, 5));

        let after_nl = layout_prompt_text(text, 6, HUD_TYPING_INPUT_MAX_W);
        assert_eq!((after_nl.caret_line, after_nl.caret_col), (1, 0));

        let trailing_empty = layout_prompt_text(text, text.chars().count(), HUD_TYPING_INPUT_MAX_W);
        assert_eq!(
            (trailing_empty.caret_line, trailing_empty.caret_col),
            (2, 0)
        );

        // Soft-wrapped boundary: caret at start of wrapped word lands at (1, 0).
        let soft = "hello world";
        let layout = layout_prompt_text(soft, 6, 50.0);
        assert_eq!(layout.lines.len(), 2);
        assert_eq!(layout.lines[0].text, "hello ");
        assert_eq!(layout.lines[1].text, "world");
        assert_eq!((layout.caret_line, layout.caret_col), (1, 0));

        // Mid-second-line caret splits the exact UTF-8 slice cleanly.
        let mid = layout_prompt_text(soft, 9, 50.0);
        assert_eq!((mid.caret_line, mid.caret_col), (1, 3));
        assert_eq!(
            split_at_char_index(&mid.lines[1].text, mid.caret_col),
            ("wor", "ld")
        );
    }

    #[test]
    fn envelope_window_sizing_emits_zero_mid_animation_resizes_and_shrinks_when_settled() {
        use crate::app_state::HudAnimationState;
        use crate::motion::FRAME_120FPS_DT;

        // Start tucked at idle rest.
        let mut state = CueAppState::default();
        let mut anim = HudAnimationState::new();
        let tucked_size = ambient_window_size(&state);
        if hud_has_notch_display() {
            assert_eq!(tucked_size, (225.0, 58.0));
        }

        // Expand into typing mode (496x102 on macOS).
        state.prepare_type_mode();
        let typing_size = ambient_window_size(&state);
        assert_eq!(typing_size.0, HUD_TYPING_W + HUD_SHADOW_PAD_X * 2.0);
        assert_eq!(
            typing_size.1,
            hud_top_inset() + HUD_TYPING_H + HUD_SHADOW_PAD_BOTTOM
        );

        let _ = anim.sync_retract_from_state(&state, false);
        let _ = anim.sync_targets(ambient_expanded(&state), None, None, None, false);
        let (bw, bh) = bar_target_size(&state);
        let _ = anim.bar_size(bw, bh);
        assert!(anim.is_animating());

        // Frame 0 grows ONCE to the envelope max(tucked, typing) == typing_size.
        let mut requested = tucked_size;
        let frame0 = resolve_ambient_window_size(
            Some(requested),
            typing_size,
            ambient_window_size_animated(&state, &anim),
            anim.is_animating(),
        );
        assert_eq!(frame0, window_envelope_size(tucked_size, typing_size));
        assert_eq!(frame0, typing_size);
        requested = frame0;

        // Step every 120Hz frame during the 200ms expand: ZERO mid-animation resizes!
        let mut mid_expand_resizes = 0usize;
        for _ in 0..40 {
            let _ = anim.tick(
                FRAME_120FPS_DT,
                ambient_expanded(&state),
                None,
                None,
                None,
                false,
                false,
            );
            let next = resolve_ambient_window_size(
                Some(requested),
                typing_size,
                ambient_window_size_animated(&state, &anim),
                anim.is_animating(),
            );
            if anim.is_animating() && next != requested {
                mid_expand_resizes += 1;
            }
            requested = next;
            if !anim.is_animating() {
                break;
            }
        }
        assert!(
            !anim.is_animating(),
            "expand must settle within 40 120Hz frames"
        );
        assert_eq!(
            mid_expand_resizes, 0,
            "expand must emit 0 mid-animation resizes"
        );
        assert_eq!(requested, typing_size);

        // Now dismiss typing bar (click outside) → smooth retract back to tucked_size.
        assert!(state.dismiss_hud_prompt_on_deactivate());
        let _ = anim.sync_retract_from_state(&state, false);
        let _ = anim.sync_targets(ambient_expanded(&state), None, None, None, false);
        let (bw, bh) = bar_target_size(&state);
        let _ = anim.bar_size(bw, bh);
        assert!(anim.is_animating());

        // Step every 120Hz frame during the 150ms retract: ZERO resizes while animating, then
        // ONE shrink to exact tucked_size once settled.
        let mut mid_retract_resizes = 0usize;
        let mut settled_shrinks = 0usize;
        for _ in 0..40 {
            let _ = anim.tick(
                FRAME_120FPS_DT,
                ambient_expanded(&state),
                None,
                None,
                None,
                false,
                false,
            );
            let next = resolve_ambient_window_size(
                Some(requested),
                ambient_window_size(&state),
                ambient_window_size_animated(&state, &anim),
                anim.is_animating(),
            );
            if anim.is_animating() {
                if next != requested {
                    mid_retract_resizes += 1;
                }
            } else if next != requested {
                settled_shrinks += 1;
            }
            requested = next;
            if !anim.is_animating() {
                break;
            }
        }
        assert!(
            !anim.is_animating(),
            "retract must settle within 40 120Hz frames"
        );
        assert_eq!(
            mid_retract_resizes, 0,
            "retract must emit 0 mid-animation resizes"
        );
        assert_eq!(
            settled_shrinks, 1,
            "retract must shrink ONCE to exact tucked size upon settling"
        );
        assert_eq!(requested, tucked_size);
    }

    #[test]
    fn voice_unavailable_and_error_copy_never_render_with_done_pose() {
        assert_eq!(
            reply_card_pose("Voice unavailable: see Settings", CuePose::Done, false),
            CuePose::Error
        );
        assert_eq!(
            reply_card_pose("Something went wrong", CuePose::Done, false),
            CuePose::Error
        );
        assert_eq!(
            reply_card_pose("Anything", CuePose::Error, false),
            CuePose::Error
        );
        assert_eq!(
            reply_card_pose("Anything", CuePose::Done, true),
            CuePose::Error
        );
        assert_eq!(
            reply_card_pose("Opened Safari and checked your tabs.", CuePose::Done, false),
            CuePose::Done
        );

        // Even if Cue was in `CuePose::Done` right before a voice error during listen,
        // `record_voice_error` must switch to `CuePose::Error`, strip em dashes, hide any
        // floating Done reply, and route the HUD mascot to `CuePose::Error`.
        let mut state = CueAppState::default();
        state.settings.pose = CuePose::Done;
        state.status_message = "Sent the message.".to_string();
        assert!(state.record_voice_error("Microphone unavailable".to_string(), true));
        assert_eq!(state.settings.pose, CuePose::Error);
        assert_eq!(state.status_message, "Voice unavailable: see Settings");
        assert!(!state.status_message.contains('—'));
        assert_eq!(ambient_reply_display(&state), None);
        let mode = resolve_hud_mode(&state);
        assert_eq!(mode, HudMode::Working);
        assert_eq!(bar_mark_pose(&state, &mode), CuePose::Error);
        assert_eq!(resolved_status_title(&state), "Voice unavailable");
    }

    #[test]
    fn paused_pose_suppresses_lingering_reply_hold_in_layout_and_display() {
        let mut state = CueAppState::default();
        state.settings.pose = CuePose::Done;
        state.status_message = "Finished the task.".to_string();

        let mut anim = HudAnimationState::new();
        let _ = anim.sync_targets(
            ambient_expanded(&state),
            None,
            None,
            ambient_reply_display(&state),
            false,
        );
        for _ in 0..20 {
            let _ = anim.tick(
                crate::motion::FRAME_60FPS_DT,
                ambient_expanded(&state),
                None,
                None,
                ambient_reply_display(&state),
                true,
                false,
            );
        }
        assert!(anim.visible_reply().is_some());

        // Switching to Paused must never show a floating reply/error card or reserve its height,
        // even if `reply_hold` was still populated from the prior frame.
        state.toggle_pause();
        assert_eq!(state.settings.pose, CuePose::Paused);
        assert_eq!(ambient_reply_display(&state), None);
        let paused_surface = ambient_hover_surface_size(&state, &anim);
        assert!(
            paused_surface.1 < HUD_EXPANDED_H - 40.0,
            "Paused notch must not reserve floating reply card height: {paused_surface:?}"
        );
        anim.clear_reply_hold();
        assert_eq!(anim.visible_reply(), None);
    }

    #[test]
    fn regress_from_typing_bar_to_tucked_notch_is_monotonic_single_glide_with_zero_mid_resizes() {
        use crate::app_state::HudAnimationState;
        use crate::motion::FRAME_120FPS_DT;

        let mut state = CueAppState::default();
        let mut anim = HudAnimationState::new();
        let tucked_size = ambient_window_size(&state);

        // 1. Click notch -> expand from tucked (185x36) into typing (456x80) along one curve.
        state.prepare_type_mode();
        let _ = anim.sync_retract_from_state(&state, false);
        let _ = anim.sync_targets(ambient_expanded(&state), None, None, None, false);
        let (bw, bh) = bar_target_size(&state);
        let _ = anim.bar_size(bw, bh);
        // Expanding from tucked adopts the target bar size so `bar` does not compete with `retract`.
        assert!(!anim.bar_is_animating());

        let mut prev_w = HUD_NOTCH_W;
        let mut prev_h = HUD_TUCKED_H;
        let mut requested = resolve_ambient_window_size(
            Some(tucked_size),
            ambient_window_size(&state),
            ambient_window_size_animated(&state, &anim),
            anim.is_animating() || state.has_pending_notch_timer(),
        );
        let mut expand_mid_resizes = 0usize;
        for _ in 0..40 {
            let _ = anim.tick(
                FRAME_120FPS_DT,
                ambient_expanded(&state),
                None,
                None,
                None,
                false,
                false,
            );
            let (w, h) = visible_bar_size(&state, &anim, true);
            assert!(
                w >= prev_w - 1e-4 && w <= HUD_TYPING_W + 1e-4,
                "expand width must be strictly monotonic without overshoot: prev={prev_w}, cur={w}"
            );
            assert!(
                h >= prev_h - 1e-4 && h <= HUD_TYPING_H + 1e-4,
                "expand height must be strictly monotonic without overshoot: prev={prev_h}, cur={h}"
            );
            prev_w = w;
            prev_h = h;
            let (cur_bw, cur_bh) = anim.bar_size(bw, bh);
            anim.record_rendered_bar(cur_bw, cur_bh);
            let hold = anim.is_animating() || state.has_pending_notch_timer();
            let next = resolve_ambient_window_size(
                Some(requested),
                ambient_window_size(&state),
                ambient_window_size_animated(&state, &anim),
                hold,
            );
            if hold && next != requested {
                expand_mid_resizes += 1;
            }
            requested = next;
            if !anim.is_animating() {
                break;
            }
        }
        assert!(!anim.is_animating());
        assert_eq!(expand_mid_resizes, 0);
        assert!((prev_w - HUD_TYPING_W).abs() < 1e-3);
        assert!((prev_h - HUD_TYPING_H).abs() < 1e-3);

        // 2. Click outside -> single fluid retract glide directly from 456x80 -> 185x36.
        assert!(state.dismiss_hud_prompt_on_deactivate());
        assert!(state.hud_retracted);
        let _ = anim.sync_retract_from_state(&state, false);
        let _ = anim.sync_targets(ambient_expanded(&state), None, None, None, false);
        let (target_bw, target_bh) = bar_target_size(&state);
        let _ = anim.bar_size(target_bw, target_bh);
        assert!(
            !anim.bar_is_animating(),
            "bar must freeze its expanded endpoint during retract to avoid competing double-transforms"
        );

        let mut prev_w = HUD_TYPING_W;
        let mut prev_h = HUD_TYPING_H;
        let mut retract_mid_resizes = 0usize;
        let mut settled_shrinks = 0usize;
        let mut frames = 0usize;
        for _ in 0..40 {
            frames += 1;
            let _ = anim.tick(
                FRAME_120FPS_DT,
                ambient_expanded(&state),
                None,
                None,
                None,
                false,
                false,
            );
            let (w, h) = visible_bar_size(&state, &anim, true);
            assert!(
                w <= prev_w + 1e-4 && w >= HUD_NOTCH_W - 1e-4,
                "retract width must be strictly monotonic without bounce/overshoot: prev={prev_w}, cur={w}"
            );
            assert!(
                h <= prev_h + 1e-4 && h >= HUD_TUCKED_H - 1e-4,
                "retract height must be strictly monotonic without bounce/overshoot: prev={prev_h}, cur={h}"
            );
            prev_w = w;
            prev_h = h;
            let hold = anim.is_animating() || state.has_pending_notch_timer();
            let next = resolve_ambient_window_size(
                Some(requested),
                ambient_window_size(&state),
                ambient_window_size_animated(&state, &anim),
                hold,
            );
            if hold {
                if next != requested {
                    retract_mid_resizes += 1;
                }
            } else if next != requested {
                settled_shrinks += 1;
            }
            requested = next;
            if !anim.is_animating() {
                break;
            }
        }
        assert!(
            (20..=30).contains(&frames),
            "200ms silky retract at 120Hz should step smoothly in ~24 frames, got {frames}"
        );
        assert_eq!(retract_mid_resizes, 0);
        assert_eq!(settled_shrinks, 1);
        assert_eq!(requested, tucked_size);
        assert!((prev_w - HUD_NOTCH_W).abs() < 1e-3);
        assert!((prev_h - HUD_TUCKED_H).abs() < 1e-3);

        // 3. Pending collapse-hold timer (e.g. Escape/dismiss while hovered, then leaving hover)
        //    must also keep the window envelope completely stable until retract finishes.
        let t0 = Instant::now();
        state.prepare_type_mode();
        state.notch_hovered = true;
        let _ = anim.sync_retract_from_state(&state, false);
        let _ = anim.sync_targets(ambient_expanded(&state), None, None, None, false);
        for _ in 0..35 {
            let _ = anim.tick(
                FRAME_120FPS_DT,
                ambient_expanded(&state),
                None,
                None,
                None,
                false,
                false,
            );
        }
        let typing_win = ambient_window_size(&state);
        assert!(state.dismiss_hud_prompt_on_deactivate());
        assert!(!state.hud_retracted);
        // Cursor leaves hover -> 350ms collapse timer starts.
        assert!(state.set_notch_hovered(false, t0));
        assert!(state.has_pending_notch_timer());
        let (rw, rh) = bar_target_size(&state);
        let _ = anim.bar_size(rw, rh);
        // Even after bar morph settles while the 350ms collapse timer is still pending,
        // `hold_envelope` keeps the window at `typing_win` with ZERO mid-collapse resizes.
        for _ in 0..30 {
            let _ = anim.tick(
                FRAME_120FPS_DT,
                ambient_expanded(&state),
                None,
                None,
                None,
                false,
                false,
            );
        }
        assert!(!anim.is_animating());
        assert!(state.has_pending_notch_timer());
        let held = resolve_ambient_window_size(
            Some(typing_win),
            ambient_window_size(&state),
            ambient_window_size_animated(&state, &anim),
            anim.is_animating() || state.has_pending_notch_timer(),
        );
        assert_eq!(
            held, typing_win,
            "window must not shrink mid-collapse while retract timer is pending"
        );
    }

    #[test]
    fn notch_cap_opens_typing_in_ready_mode_only() {
        assert!(hud_notch_cap_opens_typing(&HudMode::Ready {
            open_mic: false
        }));
        assert!(hud_notch_cap_opens_typing(&HudMode::Ready {
            open_mic: true
        }));
        assert!(!hud_notch_cap_opens_typing(&HudMode::Typing {
            steering: false
        }));
        assert!(!hud_notch_cap_opens_typing(&HudMode::Typing {
            steering: true
        }));
        assert!(!hud_notch_cap_opens_typing(&HudMode::Working));
        assert!(!hud_notch_cap_opens_typing(&HudMode::UndoChip {
            summary: "Opened Notes".to_string()
        }));
    }

    #[test]
    fn hover_peek_then_notch_cap_click_keeps_typing_open_after_cursor_leaves() {
        use std::time::{Duration, Instant};

        let mut state = CueAppState::default();
        let t0 = Instant::now();

        // 1. Cursor hovers tucked notch and dwells past 80 ms -> peeks open to Ready ("Ask Cue…").
        assert!(state.hud_retracted);
        assert!(state.set_notch_hovered(true, t0));
        assert!(state.tick_notch_retract(t0 + Duration::from_millis(90)));
        assert!(!state.hud_retracted);
        let peeked_mode = resolve_hud_mode(&state);
        assert_eq!(peeked_mode, HudMode::Ready { open_mic: false });
        assert!(
            hud_notch_cap_opens_typing(&peeked_mode),
            "top 32 pt notch cap must stay clickable after hover-peek so clicks never hit a dead zone"
        );

        // 2. Clicking the notch cap expands and focuses the typing bar.
        state.expand_hud();
        state.set_focused_input(Some(InputField::HudPrompt));
        assert_eq!(
            resolve_hud_mode(&state),
            HudMode::Typing { steering: false }
        );
        assert!(ambient_expanded(&state));
        assert!(!state.hud_retracted);

        // 3. Moving the cursor away from the notch must NOT snap the typing bar shut.
        let t_leave = t0 + Duration::from_millis(200);
        let _ = state.set_notch_hovered(false, t_leave);
        for step_ms in [100_u64, 350, 500, 1_000] {
            assert!(
                !state.tick_notch_retract(t_leave + Duration::from_millis(step_ms)),
                "focused typing bar must not retract after cursor leaves"
            );
            assert!(!state.hud_retracted);
            assert_eq!(
                resolve_hud_mode(&state),
                HudMode::Typing { steering: false }
            );
        }

        // 4. Clicking outside deactivates and cleanly retracts to tucked.
        assert!(state.dismiss_hud_prompt_on_deactivate());
        assert!(state.hud_retracted);
        assert!(!state.hud_expanded);
        assert_eq!(state.focused_input, None);
    }
}
