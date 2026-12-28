//! **SafetyGate Confirm Card** — 1:1 GPUI port of Swift `ConfirmCard.swift` + `CueScribbleCard`.
//!
//! Two presentations share one card body:
//! - [`render_attached_confirm_card`]: production card rendered directly underneath the ambient
//!   Seamless Ink Notch HUD bar (6 pt gap, 340 pt standard width per `ConfirmCard.width`).
//! - [`render_confirm_card_view`]: the `--dev` harness view (empty state, demo launchers, and the
//!   standalone card).
//!
//! Visual parity with Swift main (`ConfirmCard.swift`, commit 3fe9749):
//! - Standard card width **340 pt** (`ConfirmCard.width`), radius **14**, hard checker shadow
//!   **+4**, Scribble marker border **1.75 pt**, padding **18**, seed `confirm.card`.
//! - Floating `CueMark` peeking over the top-right edge (trailing 24, y offset −4), card top
//!   padding **32**.
//! - Serif Bold Italic **17 pt** title, red marker underline (height 6, line 2.6, top 3),
//!   rounded **13 pt** secondary message (top 8), plain-English detail box (radius 8, `paper`
//!   fill, `inkFaint` hairline 1.1, padding 12×10, top 12, max height 104), buttons (top 16).
//! - Equal-width Deny (secondary) / Allow (primary) regular buttons (height 36, radius 12,
//!   shadow +4, H padding 16), then a full-width compact secondary **“Always allow”** (lowercase
//!   `a`, height 30, radius 10, shadow +3, H padding 12). The “Always allow” row is omitted
//!   whenever `always_allow_enabled(risk)` is false (not repeatable, absolute checkout safeguard,
//!   or hard-blocked), matching Swift `onAlwaysAllow == nil`. Hard blocks show only a single
//!   full-width Dismiss button and never show Allow, Always allow, or spoken guidance.
//! - `ConfirmCopy` plain-English wording engine ported 1:1 (question mapping + reason
//!   explanations + code detection).
//!
//! Product-requested additions layered on top of the Swift layout (driven by real Rust
//! `SafetyRisk` fields that Swift main drops before the UI):
//! - Cursor-red **Absolute Checkout Safeguard** shield header when
//!   `risk.is_absolute_checkout_safeguard` is `true` (and a hard-block header when
//!   `risk.hard_blocked`).
//! - Subtle countdown indicator when `risk.auto_proceed_ms` is set (never for checkout or hard
//!   blocks, per `cue_core::SafetyGate` invariant).
//!
//! The file also hosts the shared Scribble paint primitives (wobbly rounded rect stroke, hard
//! 1.5 pt checkerboard shadow, red marker title underline, shield glyph, countdown ring) that
//! `hud.rs` reuses for its cards and buttons.

use cue_core::{CuePose, SafetyRisk};
use gpui::{
    Bounds, Div, FillOptions, FontWeight, Hsla, InteractiveElement, LineCap, LineJoin,
    ParentElement, PathStyle, Pixels, Point, SharedString, StatefulInteractiveElement,
    StrokeOptions, Styled, Window, canvas, div, point, prelude::FluentBuilder, px, rgb,
};

use crate::app_state::DemoAction;
use crate::mascot::{pose_cycle_seconds, render_cue_mascot_at, render_cue_mascot_at_animated};
use crate::theme::{ScribbleMetrics, ScribblePalette, scribble_pen, scribble_seed};
use crate::{AppActions, ScribbleApp};

// ---------------------------------------------------------------------------
// Geometry — 1:1 with Swift `ConfirmCard.swift`
// ---------------------------------------------------------------------------

/// Standard Confirm Card width (`ConfirmCard.width = 340`).
pub const CONFIRM_CARD_W: f32 = 340.0;
/// Light ordinary-message card width (`ConfirmCard.lightWidth = 264`). Rust `SafetyRisk` has no
/// ordinary-message flag yet, so this documents the Swift light-layout width for parity.
#[allow(dead_code)]
pub const CONFIRM_LIGHT_W: f32 = 264.0;
/// Host transparent panel base width (`StatusPillController.confirmPanelWidth = 468`).
#[allow(dead_code)]
pub const CONFIRM_HOST_PANEL_W: f32 = 468.0;
/// Card corner radius (`CueTheme.Metrics.floatingCornerRadius`).
pub const CONFIRM_CARD_RADIUS: f32 = 14.0;
/// Hard checker shadow offset (`CueTheme.Metrics.shadowOffset = 4`).
pub const CONFIRM_CARD_SHADOW: f32 = 4.0;
/// Scribble marker outline (`CueTheme.Metrics.line = 1.75`).
pub const CONFIRM_CARD_LINE: f32 = 1.75;
/// CueScribbleCard content padding.
pub const CONFIRM_CARD_PAD: f32 = 18.0;
/// Top inset reserved for the floating mascot peeking over the card.
pub const CONFIRM_CARD_TOP_INSET: f32 = 32.0;
/// Size of the floating confirming `CueMark` above the card.
pub const CONFIRM_CARD_MARK_SIZE: f32 = 48.0;
/// Regular Scribble button height (13 pt text, V padding 8, radius 12, shadow +4).
pub const CONFIRM_BUTTON_H: f32 = 36.0;
/// Compact Scribble button height (12 pt text, V padding 6, radius 10, shadow +3).
pub const CONFIRM_COMPACT_BUTTON_H: f32 = 30.0;
/// Height of the cursor-red Absolute Checkout Safeguard / hard-block shield header.
pub const CONFIRM_SHIELD_HEADER_H: f32 = 48.0;
/// Vertical gap between the shield header and the card title.
pub const CONFIRM_SHIELD_HEADER_GAP: f32 = 14.0;
/// Detail box maximum height (`ConfirmCard.detail(maxHeight: 104)`).
pub const CONFIRM_DETAIL_MAX_H: f32 = 104.0;

const TITLE_LINE_H: f32 = 22.0;
const MESSAGE_LINE_H: f32 = 18.0;
const DETAIL_LINE_H: f32 = 17.5;
const DETAIL_PAD_V: f32 = 10.0;
const DETAIL_PAD_H: f32 = 12.0;
const UNDERLINE_H: f32 = 6.0;
const UNDERLINE_TOP: f32 = 3.0;
const MESSAGE_TOP: f32 = 8.0;
const DETAIL_TOP: f32 = 12.0;
const COUNTDOWN_TOP: f32 = 12.0;
const COUNTDOWN_H: f32 = 20.0;
const BUTTONS_TOP: f32 = 16.0;
const BUTTON_GAP: f32 = 10.0;
const BUTTON_ROW_GAP: f32 = 8.0;
const GUIDANCE_TOP: f32 = 12.0;
const GUIDANCE_LINE_H: f32 = 16.0;
const TITLE_MAX_LINES: usize = 4;
const MESSAGE_MAX_LINES: usize = 5;
const DETAIL_MAX_LINES: usize = 12;
const DETAIL_MIN_H: f32 = 37.5;
const CONFIRM_GUIDANCE_MESSAGE: &str = "Say “yes”, or tell me what to change.";
const CONFIRM_GUIDANCE_ACTION: &str = "Say “allow” or “go ahead”, or ask me about it.";

/// Width used for a given risk: the Rust `SafetyRisk` has no ordinary-message flag, so every
/// confirmation uses the standard 340 pt card (absolute checkout included, matching Swift main).
pub fn confirm_card_width(_risk: &SafetyRisk) -> f32 {
    CONFIRM_CARD_W
}

/// Whether the “Always allow” row is interactive for this risk.
pub fn always_allow_enabled(risk: &SafetyRisk) -> bool {
    risk.can_always_allow && !risk.is_absolute_checkout_safeguard && !risk.hard_blocked
}

/// Whole-second countdown shown when `auto_proceed_ms` is set (never for checkout / hard blocks).
pub fn countdown_seconds(risk: &SafetyRisk) -> Option<u64> {
    if risk.is_absolute_checkout_safeguard || risk.hard_blocked {
        return None;
    }
    risk.auto_proceed_ms
        .filter(|ms| *ms > 0)
        .map(|ms| ms.div_ceil(1000))
}

/// Conservative line-count estimate (word-wrapped, capped) used to size the attached card.
fn wrap_line_count(text: &str, max_chars: usize, max_lines: usize) -> usize {
    if text.trim().is_empty() {
        return 0;
    }
    let max_chars = max_chars.max(1);
    let mut lines = 0usize;
    for para in text.split('\n') {
        if para.trim().is_empty() {
            lines += 1;
            continue;
        }
        let mut line_len = 0usize;
        for word in para.split_whitespace() {
            let wlen = word.chars().count();
            if line_len == 0 {
                if wlen > max_chars {
                    lines += (wlen - 1) / max_chars;
                    line_len = wlen - ((wlen - 1) / max_chars) * max_chars;
                } else {
                    line_len = wlen;
                }
            } else if line_len + 1 + wlen > max_chars {
                lines += 1;
                if wlen > max_chars {
                    lines += (wlen - 1) / max_chars;
                    line_len = wlen - ((wlen - 1) / max_chars) * max_chars;
                } else {
                    line_len = wlen;
                }
            } else {
                line_len += 1 + wlen;
            }
        }
        lines += 1;
    }
    lines.clamp(1, max_lines.max(1))
}

/// Estimated rendered height of the standard Confirm Card for `risk` (the card is rendered
/// naturally; this is the height the ambient host window reserves underneath the HUD bar).
pub fn confirm_card_height_for(risk: &SafetyRisk) -> f32 {
    let copy = ConfirmCopy::from_risk(risk);
    let mut content = 0.0f32;
    if risk.is_absolute_checkout_safeguard || risk.hard_blocked {
        content += CONFIRM_SHIELD_HEADER_H + CONFIRM_SHIELD_HEADER_GAP;
    }
    // Conservative chars-per-line estimates + matching `line_clamp` limits guarantee the window
    // never clips wrapped text.
    content += wrap_line_count(&copy.title, 26, TITLE_MAX_LINES) as f32 * TITLE_LINE_H;
    content += UNDERLINE_TOP + UNDERLINE_H;
    if !copy.message.is_empty() {
        content += MESSAGE_TOP
            + wrap_line_count(&copy.message, 36, MESSAGE_MAX_LINES) as f32 * MESSAGE_LINE_H;
    }
    if !copy.detail.is_empty() {
        let lines = wrap_line_count(&copy.detail, 32, DETAIL_MAX_LINES) as f32;
        let box_h =
            (DETAIL_PAD_V * 2.0 + lines * DETAIL_LINE_H).clamp(DETAIL_MIN_H, CONFIRM_DETAIL_MAX_H);
        content += DETAIL_TOP + box_h;
    }
    if countdown_seconds(risk).is_some() {
        content += COUNTDOWN_TOP + COUNTDOWN_H;
    }
    content += BUTTONS_TOP + CONFIRM_BUTTON_H;
    if always_allow_enabled(risk) {
        content += BUTTON_ROW_GAP + CONFIRM_COMPACT_BUTTON_H;
    }
    if !risk.hard_blocked {
        content += GUIDANCE_TOP + GUIDANCE_LINE_H;
    }
    let body_h = CONFIRM_CARD_PAD * 2.0 + content;
    (CONFIRM_CARD_TOP_INSET + body_h + CONFIRM_CARD_SHADOW).ceil()
}

/// Exact height reserved for the attached Confirm Card of `risk`.
pub fn attached_confirm_card_height(risk: &SafetyRisk) -> f32 {
    confirm_card_height_for(risk)
}

// ---------------------------------------------------------------------------
// ConfirmCopy — plain-English wording engine (ported 1:1 from Swift `ConfirmCopy`)
// ---------------------------------------------------------------------------

/// Plain-English words shown on the Confirm Card (`ConfirmCopy` in `ConfirmCard.swift`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfirmCopy {
    pub title: String,
    pub message: String,
    /// Plain-English preview/detail (never a raw code command).
    pub detail: String,
    pub spoken: String,
    pub allow: String,
    pub deny: String,
    pub is_message: bool,
    pub is_light: bool,
}

impl ConfirmCopy {
    /// Builds the copy for a Rust [`SafetyRisk`] (non-message question path).
    pub fn from_risk(risk: &SafetyRisk) -> Self {
        Self::new(
            &risk.summary,
            &risk.reason,
            &risk.preview,
            false,
            false,
            None,
        )
    }

    /// Ported from `ConfirmCopy.init(summary:reason:preview:isMessage:isSensitive:plain:question:)`.
    pub fn new(
        summary: &str,
        reason: &str,
        preview: &str,
        is_message: bool,
        is_sensitive: bool,
        question: Option<&str>,
    ) -> Self {
        let summary = summary.trim();
        let preview = preview.trim();
        let mut copy = Self {
            title: String::new(),
            message: String::new(),
            detail: String::new(),
            spoken: String::new(),
            allow: "Allow".to_string(),
            deny: "Deny".to_string(),
            is_message,
            is_light: false,
        };
        if is_message {
            let low = summary.to_lowercase();
            let is_post = low.starts_with("post");
            let place = summary
                .find(" in ")
                .map(|i| summary[i + 4..].to_string())
                .or_else(|| summary.find(" to ").map(|i| summary[i + 4..].to_string()))
                .unwrap_or_default();
            copy.detail = preview.to_string();
            copy.spoken = "How does that look?".to_string();
            copy.is_light = !is_sensitive;
            if is_sensitive {
                copy.title = if is_post { "Post this?" } else { "Send this?" }.to_string();
                copy.message = [place, explanation(reason)]
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
            } else {
                copy.title = Self::own_question(question)
                    .unwrap_or_else(|| "How does that look?".to_string());
                copy.message = place;
                copy.allow = if is_post { "Post" } else { "Send" }.to_string();
                copy.deny = "Not now".to_string();
            }
            return copy;
        }
        let asked = question_for(summary, !preview.is_empty());
        copy.title = asked.text.clone();
        copy.spoken = asked.text.clone();
        if asked.shows_detail && !asked.text.contains(preview) && !looks_like_code(preview) {
            copy.detail = preview.to_string();
        }
        copy.message = explanation(reason);
        copy
    }

    /// One short question said by the model about a message it is about to send.
    pub fn own_question(say: Option<&str>) -> Option<String> {
        let text = say
            .unwrap_or("")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        (text.ends_with('?') && text.chars().count() <= 120).then_some(text)
    }
}

struct Asked {
    text: String,
    shows_detail: bool,
}

fn rest<'a>(summary: &'a str, low: &str, prefix: &str) -> Option<&'a str> {
    if !low.starts_with(prefix) {
        return None;
    }
    let tail = summary
        .char_indices()
        .nth(prefix.chars().count())
        .map(|(idx, _)| &summary[idx..])
        .unwrap_or("");
    let tail = tail.trim();
    (!tail.is_empty()).then_some(tail)
}

/// Straight quotes around a name become curly ones (`ConfirmCopy.curly`).
fn curly(text: &str) -> String {
    let mut open = false;
    text.chars()
        .map(|ch| {
            if ch == '"' {
                open = !open;
                if open { '“' } else { '”' }
            } else {
                ch
            }
        })
        .collect()
}

/// Ported from `ConfirmCopy.question(_:hasPreview:plain:)` with `plain == nil`.
fn question_for(summary: &str, has_preview: bool) -> Asked {
    let low = summary.to_lowercase();
    let ask = |text: String| Asked {
        text,
        shows_detail: false,
    };
    let ask_detail = |text: String| Asked {
        text,
        shows_detail: true,
    };

    if low == "run applescript action" {
        return ask("Let Cue do this on your Mac?".to_string());
    }
    if low == "run browser script" {
        return ask("Let Cue work on this page?".to_string());
    }
    if low == "watch screen" {
        return ask_detail("Keep watching your screen?".to_string());
    }
    if low == "schedule a reminder" {
        return ask_detail("Set this reminder?".to_string());
    }
    if low == "search contacts" {
        return ask("Search your contacts?".to_string());
    }
    if low == "read calendar events" {
        return ask("Read your calendar?".to_string());
    }
    if has_preview
        && low.starts_with("run ")
        && !low.starts_with("run shortcut")
        && let Some(colon) = summary.find(':')
    {
        let place = summary[..colon].strip_prefix("run ").unwrap_or("");
        if let Some(idx) = place.find(" input") {
            return ask(format!("Run what Cue types in {}?", &place[..idx]));
        }
        if place.to_lowercase().starts_with("in ") {
            return ask(format!("Run what Cue types in {}?", &place[3..]));
        }
        return ask("Let Cue do this on your Mac?".to_string());
    }
    if has_preview
        && let Some(tail) = rest(summary, &low, "open ")
        && let Some(end) = tail.find(" and run:")
    {
        let before = &tail[..end];
        return ask(format!("Open {before} and start something there?"));
    }
    if has_preview && rest(summary, &low, "schedule:").is_some() {
        return ask_detail("Do this later, by itself?".to_string());
    }
    if has_preview
        && let Some(tail) = rest(summary, &low, "type into ")
        && let Some(colon) = tail.find(':')
    {
        return ask(format!("Let Cue type into {}?", &tail[..colon]));
    }
    if has_preview
        && let Some(tail) = rest(summary, &low, "send to ")
        && let Some(colon) = tail.find(':')
    {
        return ask_detail(format!("Send this to {}?", &tail[..colon]));
    }
    if let Some(app) =
        rest(summary, &low, "press return in ").or_else(|| rest(summary, &low, "press enter in "))
    {
        return ask(format!("Run what is typed in {app}?"));
    }
    if low.starts_with("press ")
        && let Some(keys) = rest(summary, &low, "press ")
        && let Some(in_idx) = keys.find(" in ")
    {
        let app = &keys[in_idx + 4..];
        if low.starts_with("press cmd+delete in finder") {
            return ask("Move this to the Trash?".to_string());
        }
        let before = keys[..in_idx].to_lowercase();
        return ask(if before.ends_with("+v") {
            format!("Paste into {app}?")
        } else {
            format!("Run what is typed in {app}?")
        });
    }
    if let Some(place) = rest(summary, &low, "send in ") {
        return ask_detail(format!("Send this in {place}?"));
    }
    if let Some(host) =
        rest(summary, &low, "open url on ").or_else(|| rest(summary, &low, "open local url "))
    {
        return ask(format!("Open {host}?"));
    }
    // Rust SafetyGate checkout-page summary: "Open checkout page on <host>".
    if let Some(host) = rest(summary, &low, "open checkout page on ") {
        return ask(format!("Open checkout page on {host}?"));
    }
    if let Some(host) = rest(summary, &low, "fetch ") {
        return ask(format!("Read {host}?"));
    }
    if let Some(file) = rest(summary, &low, "read ") {
        return ask(format!("Read “{file}”?"));
    }
    if let Some(item) = rest(summary, &low, "menu ") {
        return ask(format!("Choose {}?", curly(item)));
    }
    if let Some(tail) = rest(summary, &low, "mcp ")
        && let Some(colon) = tail.find(':')
    {
        let tool = spaced(tail[colon + 1..].trim());
        let server = spaced(&tail[..colon]);
        return ask_detail(format!("Use “{tool}” from {server}?"));
    }
    if let Some(name) = rest(summary, &low, "run shortcut ") {
        return ask(format!("Run the {} shortcut?", curly(name)));
    }
    if low == "press cmd+shift+delete" {
        return ask("Clear or delete everything here?".to_string());
    }
    if low == "press cmd+q" {
        return ask("Quit this app?".to_string());
    }
    let Some(last) = summary.chars().last() else {
        return ask("Go ahead?".to_string());
    };
    let suffix = if last == '?' || last == '!' { "" } else { "?" };
    ask_detail(format!("{}{}", curly(summary), suffix))
}

/// The more serious a warning, the earlier it is matched (`ConfirmCopy.explanations`).
const EXPLANATIONS: &[(&[&str], &str)] = &[
    (
        &["submits a form"],
        "This sends the form. You may not be able to take it back.",
    ),
    (
        &["agrees to a dialog"],
        "That is what the window says. You may not be able to take it back.",
    ),
    (
        &["url data exfiltration"],
        "This link may carry your information to another site.",
    ),
    (
        &["encoded-looking subdomain"],
        "This link looks suspicious, and you didn’t ask for it.",
    ),
    (
        &["unrequested", "did not ask for"],
        "You didn’t ask for this site. It came up while Cue was reading a page.",
    ),
    (
        &["cookies/storage"],
        "It can read or send information from this page.",
    ),
    (
        &["private-network"],
        "This address may be on your own network. It came up while Cue was reading a page.",
    ),
    (
        &[
            "after web",
            "web-tainted",
            "after viewing",
            "after reading web",
            "web or message content",
        ],
        "Cue was just reading a page or message, so it’s checking that this is really what you want.",
    ),
    (&["irreversible delete"], "This can’t be undone."),
    (&["to trash"], "You can still get it back from the Trash."),
    (
        &["moving or renaming"],
        "This moves or renames a file on your computer.",
    ),
    (
        &["apple shortcut"],
        "A shortcut can do anything it was built to do.",
    ),
    (&["mcp tool"], "This uses a tool outside Cue."),
    (
        &["run later by itself"],
        "Cue will run it later without asking again.",
    ),
    (
        &["follow-up command"],
        "When it sees what you described, Cue will act on it.",
    ),
    (
        &["ui action", "menu item"],
        "This might send, delete or pay for something.",
    ),
    (
        &["data-exfiltrating"],
        "This could delete something, change your computer or send your information elsewhere.",
    ),
    (
        &["destructive", "applescript"],
        "This could delete or change something on your computer.",
    ),
    (
        &["metacharacters", "non-read-only", "buffered command"],
        "This could change something on your computer.",
    ),
];

fn explanation(reason: &str) -> String {
    let low = reason.to_lowercase();
    EXPLANATIONS
        .iter()
        .find(|(matches, _)| matches.iter().any(|m| low.contains(m)))
        .map(|(_, text)| (*text).to_string())
        .unwrap_or_else(|| reason.trim().to_string())
}

/// Signs that are in commands and scripts and not in sentences (`CommandFacts.looksLikeCode`).
pub(crate) fn looks_like_code(text: &str) -> bool {
    const SIGNS: [&str; 16] = [
        "$(", "${", "&&", "||", "();", "()", "=>", "==", "{", "}", "`", " | ", "://", "/dev/",
        " --", " -rf",
    ];
    if SIGNS.iter().any(|s| text.contains(s)) || text.starts_with('/') || text.starts_with("~/") {
        return true;
    }
    text.find(" /")
        .map(|idx| text[idx + 2..].contains('/'))
        .unwrap_or(false)
}

/// `"get_issue"`, `"searchFiles"` as words: `"Get issue"`, `"Search files"` (`CommandFacts.spaced`).
fn spaced(name: &str) -> String {
    let mut words = String::new();
    let mut last: Option<char> = None;
    for ch in name.chars() {
        if ch == '_' || ch == '-' || ch == '.' {
            words.push(' ');
        } else if ch.is_uppercase() && last.is_some_and(|c| c.is_lowercase()) {
            words.push(' ');
            words.push(ch.to_lowercase().next().unwrap_or(ch));
        } else {
            words.push(ch);
        }
        last = Some(ch);
    }
    let text = words.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
        None => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Shared Scribble paint primitives
// ---------------------------------------------------------------------------

fn fill_style() -> PathStyle {
    PathStyle::Fill(FillOptions::default())
}

fn stroke_style(width: f32, cap: LineCap, join: LineJoin) -> PathStyle {
    PathStyle::Stroke(StrokeOptions {
        line_width: width.max(0.05),
        line_cap: cap,
        line_join: join,
        miter_limit: 4.0,
    })
}

fn abs_point(origin: Point<Pixels>, x: f32, y: f32) -> Point<Pixels> {
    origin + point(px(x), px(y))
}

/// Local rect for a wobbly rounded rectangle.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WobblyRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub top_radius: f32,
    pub bottom_radius: f32,
}

impl WobblyRect {
    pub(crate) fn uniform(x: f32, y: f32, w: f32, h: f32, radius: f32) -> Self {
        Self {
            x,
            y,
            w,
            h,
            top_radius: radius,
            bottom_radius: radius,
        }
    }
}

struct EdgeWriter<'a, 'b> {
    builder: &'a mut gpui::PathBuilder,
    origin: Point<Pixels>,
    wobble: f32,
    _marker: std::marker::PhantomData<&'b ()>,
}

impl EdgeWriter<'_, '_> {
    fn start(&mut self, x: f32, y: f32) {
        self.builder.move_to(abs_point(self.origin, x, y));
    }

    /// Ported 1:1 from `CueScribblePen.roundedRect.addEdge` (`anchored: true`).
    fn add_edge(&mut self, from: (f32, f32), to: (f32, f32), edge_seed: u64) {
        let (ax, ay) = from;
        let (bx, by) = to;
        let dx = bx - ax;
        let dy = by - ay;
        let length = dx.hypot(dy);
        if length <= 0.5 || self.wobble <= 0.001 {
            self.builder.line_to(abs_point(self.origin, bx, by));
            return;
        }
        let nx = -dy / length;
        let ny = dx / length;
        let count = ((length / 16.0).ceil() as usize).max(2);
        for i in 1..=count {
            let t = i as f32 / count as f32;
            let dist = t * length;
            let taper = (t * std::f32::consts::PI).sin();
            let off = scribble_pen::noise(dist / 22.0, edge_seed) * self.wobble * taper;
            self.builder.line_to(abs_point(
                self.origin,
                ax + dx * t + nx * off,
                ay + dy * t + ny * off,
            ));
        }
    }

    fn quad_to(&mut self, ctrl: (f32, f32), to: (f32, f32)) {
        self.builder.curve_to(
            abs_point(self.origin, to.0, to.1),
            abs_point(self.origin, ctrl.0, ctrl.1),
        );
    }
}

/// Invisible full-bleed canvas that strokes a wobbly rounded-rect outline over its parent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wobbly_outline_canvas(
    rect: WobblyRect,
    wobble: f32,
    open_top: bool,
    seed: u64,
    stroke_width: f32,
    color: Hsla,
) -> Div {
    div().absolute().inset_0().child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                paint_wobbly_outline(
                    bounds,
                    rect,
                    wobble,
                    open_top,
                    seed,
                    stroke_width,
                    color,
                    window,
                );
            },
        )
        .size_full(),
    )
}

#[allow(clippy::too_many_arguments)]
fn paint_wobbly_outline(
    bounds: Bounds<Pixels>,
    rect: WobblyRect,
    wobble: f32,
    open_top: bool,
    seed: u64,
    stroke_width: f32,
    color: Hsla,
    window: &mut Window,
) {
    if let Some(path) =
        build_wobbly_stroke(bounds.origin, rect, wobble, open_top, seed, stroke_width)
    {
        window.paint_path(path, color);
    }
}

/// Builds the deterministic wobbly rounded-rect stroke path (`CueScribblePen.roundedRect`,
/// anchored, and the open-top U-shaped variant from `AnimatableNotchBorderShape`).
fn build_wobbly_stroke(
    origin: Point<Pixels>,
    rect: WobblyRect,
    wobble: f32,
    open_top: bool,
    seed: u64,
    stroke_width: f32,
) -> Option<gpui::Path> {
    if rect.w <= 0.5 || rect.h <= 0.5 {
        return None;
    }
    let max_r = rect.w.min(rect.h) / 2.0;
    let tr = if open_top {
        0.0
    } else {
        rect.top_radius.clamp(0.0, max_r)
    };
    let br = rect.bottom_radius.clamp(0.0, max_r);
    let (x0, y0, x1, y1) = (rect.x, rect.y, rect.x + rect.w, rect.y + rect.h);
    let mut builder = gpui::PathBuilder::fill().with_style(stroke_style(
        stroke_width,
        LineCap::Round,
        LineJoin::Round,
    ));
    {
        let mut edge = EdgeWriter {
            builder: &mut builder,
            origin,
            wobble,
            _marker: std::marker::PhantomData,
        };
        if open_top {
            edge.start(x0, y0);
            edge.add_edge((x0, y0), (x0, y1 - br), seed.wrapping_add(4));
            if br > 0.01 {
                edge.quad_to((x0, y1), (x0 + br, y1));
            }
            edge.add_edge((x0 + br, y1), (x1 - br, y1), seed.wrapping_add(3));
            if br > 0.01 {
                // Continue from the end of the bottom edge around the bottom-right corner
                // up to the right edge (a reverse quad here left a diagonal slash across it).
                edge.quad_to((x1, y1), (x1, y1 - br));
            }
            edge.add_edge((x1, y1 - br), (x1, y0), seed.wrapping_add(2));
        } else {
            edge.start(x0 + tr, y0);
            edge.add_edge((x0 + tr, y0), (x1 - tr, y0), seed.wrapping_add(1));
            if tr > 0.01 {
                edge.quad_to((x1, y0), (x1, y0 + tr));
            }
            edge.add_edge((x1, y0 + tr), (x1, y1 - br), seed.wrapping_add(2));
            if br > 0.01 {
                edge.quad_to((x1, y1), (x1 - br, y1));
            }
            edge.add_edge((x1 - br, y1), (x0 + br, y1), seed.wrapping_add(3));
            if br > 0.01 {
                edge.quad_to((x0, y1), (x0, y1 - br));
            }
            edge.add_edge((x0, y1 - br), (x0, y0 + tr), seed.wrapping_add(4));
            if tr > 0.01 {
                edge.quad_to((x0, y0), (x0 + tr, y0));
            }
            builder.close();
        }
    }
    builder.build().ok()
}

// ---- Hard checkerboard shadow ------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct V2 {
    x: f32,
    y: f32,
}

fn rounded_rect_polygon(
    rect: (f32, f32, f32, f32),
    radius: f32,
    segments_per_corner: usize,
) -> Vec<V2> {
    let (x, y, w, h) = rect;
    let r = radius.clamp(0.0, w.min(h) * 0.5);
    let corners = [
        (
            V2 {
                x: x + w - r,
                y: y + r,
            },
            -std::f32::consts::FRAC_PI_2,
            0.0,
        ),
        (
            V2 {
                x: x + w - r,
                y: y + h - r,
            },
            0.0,
            std::f32::consts::FRAC_PI_2,
        ),
        (
            V2 {
                x: x + r,
                y: y + h - r,
            },
            std::f32::consts::FRAC_PI_2,
            std::f32::consts::PI,
        ),
        (
            V2 { x: x + r, y: y + r },
            std::f32::consts::PI,
            std::f32::consts::PI * 1.5,
        ),
    ];
    let mut pts = Vec::with_capacity(4 * (segments_per_corner + 1));
    for (c, a0, a1) in corners {
        for i in 0..=segments_per_corner {
            let a = a0 + (a1 - a0) * (i as f32 / segments_per_corner as f32);
            pts.push(V2 {
                x: c.x + a.cos() * r,
                y: c.y + a.sin() * r,
            });
        }
    }
    pts
}

fn line_intersect(p: V2, q: V2, a: V2, b: V2) -> Option<V2> {
    let (rx, ry) = (q.x - p.x, q.y - p.y);
    let (sx, sy) = (b.x - a.x, b.y - a.y);
    let denom = rx * sy - ry * sx;
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = ((a.x - p.x) * sy - (a.y - p.y) * sx) / denom;
    Some(V2 {
        x: p.x + rx * t,
        y: p.y + ry * t,
    })
}

fn clip_convex(subject: &[V2], clip: &[V2]) -> Vec<V2> {
    let mut output: Vec<V2> = subject.to_vec();
    for i in 0..clip.len() {
        if output.is_empty() {
            break;
        }
        let a = clip[i];
        let b = clip[(i + 1) % clip.len()];
        let edge_x = b.x - a.x;
        let edge_y = b.y - a.y;
        let inside = |p: V2| edge_x * (p.y - a.y) - edge_y * (p.x - a.x) >= 0.0;
        let input = std::mem::take(&mut output);
        let n = input.len();
        for j in 0..n {
            let cur = input[j];
            let prev = input[(j + n - 1) % n];
            let cur_in = inside(cur);
            let prev_in = inside(prev);
            if cur_in != prev_in
                && let Some(ip) = line_intersect(prev, cur, a, b)
            {
                output.push(ip);
            }
            if cur_in {
                output.push(cur);
            }
        }
    }
    output
}

/// Hard 50% checkerboard offset shadow (`CueCheckerShadow`): 1.5 pt cells of `ink` clipped to
/// the rounded rect offset `(+d, +d)`; row `r` starts at column `r & 1`.
pub(crate) fn checker_shadow_canvas(radius: f32, offset: f32, ink: Hsla) -> Div {
    div().absolute().inset_0().child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                paint_checker_shadow(bounds, radius, offset, ink, window);
            },
        )
        .size_full(),
    )
}

fn paint_checker_shadow(
    bounds: Bounds<Pixels>,
    radius: f32,
    offset: f32,
    ink: Hsla,
    window: &mut Window,
) {
    let total_w = bounds.size.width.as_f32();
    let total_h = bounds.size.height.as_f32();
    let body_w = total_w - offset;
    let body_h = total_h - offset;
    if body_w < 1.0 || body_h < 1.0 {
        return;
    }
    let cell = ScribbleMetrics::CHECKER_CELL;
    let rect = (offset, offset, total_w - offset, total_h - offset);
    let clip_poly = rounded_rect_polygon(rect, radius, 8);
    let rows = (rect.3 / cell).ceil() as i32;
    let cols = (rect.2 / cell).ceil() as i32;
    let origin = bounds.origin;
    let mut builder = gpui::PathBuilder::fill().with_style(fill_style());
    let mut any = false;
    for row in 0..rows {
        let y0 = rect.1 + row as f32 * cell;
        let y1 = y0 + cell;
        let mut col = row & 1;
        while col < cols {
            let x0 = rect.0 + col as f32 * cell;
            let x1 = x0 + cell;
            col += 2;
            // Skip cells completely hidden behind the opaque card face (the visible shadow is
            // only the thin right/bottom strips and the corner notches), keeping painting cheap.
            let near_corner = (x1 <= radius && y1 <= radius)
                || (x0 >= body_w - radius && y1 <= radius)
                || (x1 <= radius && y0 >= body_h - radius)
                || (x0 >= body_w - radius && y0 >= body_h - radius);
            if !near_corner && x0 >= 0.0 && y0 >= 0.0 && x1 <= body_w && y1 <= body_h {
                continue;
            }
            let quad = [
                V2 { x: x0, y: y0 },
                V2 { x: x1, y: y0 },
                V2 { x: x1, y: y1 },
                V2 { x: x0, y: y1 },
            ];
            let clipped = clip_convex(&quad, &clip_poly);
            if clipped.len() < 3 {
                continue;
            }
            any = true;
            builder.move_to(abs_point(origin, clipped[0].x, clipped[0].y));
            for p in &clipped[1..] {
                builder.line_to(abs_point(origin, p.x, p.y));
            }
            builder.close();
        }
    }
    if any && let Ok(path) = builder.build() {
        window.paint_path(path, ink);
    }
}

// ---- Red marker title underline ---------------------------------------------------------

/// `CueTitleUnderline`: full-width wobbly marker line (wobble 0.75, step 8, round caps).
pub(crate) fn title_underline_canvas(seed_key: &'static str, line_width: f32, color: Hsla) -> Div {
    let seed = scribble_seed(seed_key);
    div().w_full().h(px(UNDERLINE_H)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                let w = bounds.size.width.as_f32();
                let h = bounds.size.height.as_f32();
                let start = line_width / 2.0;
                let end = (w - line_width / 2.0).max(start);
                let y = h / 2.0;
                let pts = scribble_pen::line_points((start, y), (end, y), 0.75, seed, 8.0);
                let mut builder = gpui::PathBuilder::fill().with_style(stroke_style(
                    line_width,
                    LineCap::Round,
                    LineJoin::Round,
                ));
                if let Some(first) = pts.first() {
                    builder.move_to(abs_point(bounds.origin, first.0, first.1));
                    for p in pts.iter().skip(1) {
                        builder.line_to(abs_point(bounds.origin, p.0, p.1));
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

// ---- Shield glyph (cursor-red Absolute Checkout Safeguard header) ------------------------

/// Crisp 16×18 Scribble shield with a check mark inside.
pub(crate) fn shield_canvas(color: Hsla) -> Div {
    div().flex_shrink_0().w(px(16.0)).h(px(18.0)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                let o = bounds.origin;
                let mut fill = gpui::PathBuilder::fill().with_style(fill_style());
                // Shield silhouette (top shoulders, tapered sides, bottom tip).
                fill.move_to(abs_point(o, 8.0, 0.8));
                fill.line_to(abs_point(o, 14.4, 3.0));
                fill.line_to(abs_point(o, 14.4, 8.4));
                fill.curve_to(abs_point(o, 8.0, 17.0), abs_point(o, 14.4, 13.2));
                fill.curve_to(abs_point(o, 1.6, 3.0), abs_point(o, 1.6, 13.2));
                fill.line_to(abs_point(o, 1.6, 8.4));
                fill.close();
                if let Ok(path) = fill.build() {
                    window.paint_path(path, color.opacity(0.22));
                }
                let mut stroke = gpui::PathBuilder::fill().with_style(stroke_style(
                    1.6,
                    LineCap::Round,
                    LineJoin::Round,
                ));
                stroke.move_to(abs_point(o, 8.0, 0.8));
                stroke.line_to(abs_point(o, 14.4, 3.0));
                stroke.line_to(abs_point(o, 14.4, 8.4));
                stroke.curve_to(abs_point(o, 8.0, 17.0), abs_point(o, 14.4, 13.2));
                stroke.curve_to(abs_point(o, 1.6, 3.0), abs_point(o, 1.6, 13.2));
                stroke.line_to(abs_point(o, 1.6, 8.4));
                stroke.close();
                if let Ok(path) = stroke.build() {
                    window.paint_path(path, color);
                }
                // Check mark.
                let pts = scribble_pen::checkmark(
                    (3.4, 5.0, 9.2, 8.4),
                    0.18,
                    scribble_seed("confirm.shield.check"),
                );
                let mut check = gpui::PathBuilder::fill().with_style(stroke_style(
                    1.7,
                    LineCap::Round,
                    LineJoin::Round,
                ));
                if let Some(first) = pts.first() {
                    check.move_to(abs_point(o, first.0, first.1));
                    for p in pts.iter().skip(1) {
                        check.line_to(abs_point(o, p.0, p.1));
                    }
                }
                if let Ok(path) = check.build() {
                    window.paint_path(path, color);
                }
            },
        )
        .size_full(),
    )
}

/// Crisp 16×16 hard-block (circle with diagonal slash).
pub(crate) fn blocked_canvas(color: Hsla) -> Div {
    div().flex_shrink_0().w(px(16.0)).h(px(16.0)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                const K: f32 = 0.552_284_8;
                let o = bounds.origin;
                let mut circle = gpui::PathBuilder::fill().with_style(stroke_style(
                    1.7,
                    LineCap::Round,
                    LineJoin::Round,
                ));
                let (cx, cy, r) = (8.0f32, 8.0f32, 6.4f32);
                circle.move_to(abs_point(o, cx + r, cy));
                circle.cubic_bezier_to(
                    abs_point(o, cx, cy + r),
                    abs_point(o, cx + r, cy + r * K),
                    abs_point(o, cx + r * K, cy + r),
                );
                circle.cubic_bezier_to(
                    abs_point(o, cx - r, cy),
                    abs_point(o, cx - r * K, cy + r),
                    abs_point(o, cx - r, cy + r * K),
                );
                circle.cubic_bezier_to(
                    abs_point(o, cx, cy - r),
                    abs_point(o, cx - r, cy - r * K),
                    abs_point(o, cx - r * K, cy - r),
                );
                circle.cubic_bezier_to(
                    abs_point(o, cx + r, cy),
                    abs_point(o, cx + r * K, cy - r),
                    abs_point(o, cx + r, cy - r * K),
                );
                circle.close();
                if let Ok(path) = circle.build() {
                    window.paint_path(path, color);
                }
                let mut slash = gpui::PathBuilder::fill().with_style(stroke_style(
                    1.8,
                    LineCap::Round,
                    LineJoin::Round,
                ));
                slash.move_to(abs_point(o, 3.8, 3.8));
                slash.line_to(abs_point(o, 12.2, 12.2));
                if let Ok(path) = slash.build() {
                    window.paint_path(path, color);
                }
            },
        )
        .size_full(),
    )
}

/// 18×18 countdown ring: `inkFaint` track + `accent` progress arc.
pub(crate) fn countdown_ring_canvas(fraction: f32, color: Hsla, track: Hsla) -> Div {
    let fraction = fraction.clamp(0.06, 1.0);
    div().flex_shrink_0().w(px(18.0)).h(px(18.0)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                const K: f32 = 0.552_284_8;
                let o = bounds.origin;
                let (cx, cy, r) = (9.0f32, 9.0f32, 6.6f32);
                let mut full = gpui::PathBuilder::fill().with_style(stroke_style(
                    2.0,
                    LineCap::Round,
                    LineJoin::Round,
                ));
                full.move_to(abs_point(o, cx + r, cy));
                full.cubic_bezier_to(
                    abs_point(o, cx, cy + r),
                    abs_point(o, cx + r, cy + r * K),
                    abs_point(o, cx + r * K, cy + r),
                );
                full.cubic_bezier_to(
                    abs_point(o, cx - r, cy),
                    abs_point(o, cx - r * K, cy + r),
                    abs_point(o, cx - r, cy + r * K),
                );
                full.cubic_bezier_to(
                    abs_point(o, cx, cy - r),
                    abs_point(o, cx - r, cy - r * K),
                    abs_point(o, cx - r * K, cy - r),
                );
                full.cubic_bezier_to(
                    abs_point(o, cx + r, cy),
                    abs_point(o, cx + r * K, cy - r),
                    abs_point(o, cx + r, cy - r * K),
                );
                full.close();
                if let Ok(path) = full.build() {
                    window.paint_path(path, track);
                }
                let mut arc = gpui::PathBuilder::fill().with_style(stroke_style(
                    2.0,
                    LineCap::Round,
                    LineJoin::Round,
                ));
                let start = -std::f32::consts::FRAC_PI_2;
                let steps = 20usize;
                for i in 0..=steps {
                    let t = i as f32 / steps as f32;
                    let a = start + t * fraction * std::f32::consts::TAU;
                    let p = (cx + a.cos() * r, cy + a.sin() * r);
                    if i == 0 {
                        arc.move_to(abs_point(o, p.0, p.1));
                    } else {
                        arc.line_to(abs_point(o, p.0, p.1));
                    }
                }
                if let Ok(path) = arc.build() {
                    window.paint_path(path, color);
                }
            },
        )
        .size_full(),
    )
}

// ---- Scribble surface (CueScribbleCard / Scribble button) --------------------------------

/// Builds a hard checker-shadowed Scribble surface: `card` fill, anchored wobbly `ink` outline
/// (`line` pt), radius, checker shadow offset `shadow`, padding. When `width` is `None`, the
/// surface stretches to its container (`w_full`); cards pass an explicit outer width that
/// includes the shadow margin.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scribble_surface(
    radius: f32,
    shadow: f32,
    line: f32,
    padding: f32,
    seed_key: &'static str,
    fill: Hsla,
    border: Hsla,
    ink: Hsla,
    width: Option<f32>,
    height: Option<f32>,
    body: Div,
) -> Div {
    let seed = scribble_seed(seed_key);
    let mut outer = div().relative().flex().flex_col().flex_shrink_0();
    outer = match width {
        Some(w) => outer.w(px(w)),
        None => outer.w_full(),
    };
    if let Some(h) = height {
        outer = outer.h(px(h));
    }
    if shadow > 0.0 {
        outer = outer.child(checker_shadow_canvas(radius, shadow, ink));
    }
    let mut face = div()
        .flex()
        .flex_col()
        .p(px(padding))
        .rounded(px(radius))
        .bg(fill)
        .child(body);
    if shadow > 0.0 {
        face = face.mr(px(shadow)).mb(px(shadow));
    }
    if let Some(h) = height {
        // `height` is the outer height including the hard shadow offset.
        face = face.h(px((h - shadow).max(0.0)));
    }
    outer = outer.child(face);
    // Wobbly marker outline covering the face (excludes the shadow margin).
    let outline = div().absolute().inset_0().child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                let total_w = bounds.size.width.as_f32();
                let total_h = bounds.size.height.as_f32();
                let rect =
                    WobblyRect::uniform(0.0, 0.0, total_w - shadow, total_h - shadow, radius);
                if let Some(path) = build_wobbly_stroke(bounds.origin, rect, 0.6, false, seed, line)
                {
                    window.paint_path(path, border);
                }
            },
        )
        .size_full(),
    );
    outer.child(outline)
}

/// Renders Cue's index-card mascot at an exact Swift logical mark size (20 / 24 / 26 / 30 / 36 /
/// 48) via `render_cue_mascot_at`, matching Swift's `CueMark(size:)` API 1:1.
pub(crate) fn render_cue_mark(pose: CuePose, palette: ScribblePalette, size: f32) -> Div {
    render_cue_mascot_at(pose, palette, size)
}

/// Renders Cue's index-card mascot at `size` for `pose`, driven by the live 60 fps animation clock.
///
/// * `live_elapsed = Some(secs)` → deterministic frame via `render_cue_mascot_at_animated` with
///   `phase = (elapsed_secs / pose_cycle_seconds(pose)).fract()` (the app's own ticker: 60 fps
///   only while a pose / transition is live, static canonical frame at idle rest).
/// * `live_elapsed = None` → GPUI's shared auto-animation clock (`render_cue_mascot_at`), used by
///   the `--dev` harness previews and Settings / Onboarding hero art.
pub(crate) fn render_cue_mark_clocked(
    pose: CuePose,
    palette: ScribblePalette,
    size: f32,
    live_elapsed: Option<f32>,
) -> Div {
    match live_elapsed {
        Some(elapsed) => {
            let cycle = pose_cycle_seconds(pose);
            let phase = if cycle.is_finite() && cycle > 0.0 && elapsed.is_finite() {
                (elapsed / cycle).fract()
            } else {
                0.0
            };
            render_cue_mascot_at_animated(pose, palette, size, phase)
        }
        None => render_cue_mark(pose, palette, size),
    }
}

// ---------------------------------------------------------------------------
// Confirm Card renderer
// ---------------------------------------------------------------------------

fn button_body(
    label: impl Into<SharedString>,
    color: Hsla,
    font_size: f32,
    weight: FontWeight,
) -> Div {
    div()
        .flex()
        .flex_row()
        .flex_1()
        .items_center()
        .justify_center()
        .w_full()
        .min_w_0()
        .overflow_hidden()
        .whitespace_nowrap()
        .text_ellipsis()
        .text_size(px(font_size))
        .font_weight(weight)
        .text_color(color)
        .child(label.into())
}

fn shield_header(
    title: &'static str,
    subtitle: &'static str,
    palette: ScribblePalette,
    blocked: bool,
) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .flex_shrink_0()
        .gap(px(8.0))
        .w_full()
        .h(px(CONFIRM_SHIELD_HEADER_H))
        .px(px(10.0))
        .rounded(px(10.0))
        .bg(palette.vermilion)
        .shadow(palette.hard_shadow(2.0))
        .child(if blocked {
            blocked_canvas(palette.on_accent)
        } else {
            shield_canvas(palette.on_accent)
        })
        .child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_w_0()
                .justify_center()
                .gap(px(1.0))
                .child(
                    div()
                        .w_full()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .text_ellipsis()
                        .text_size(px(12.5))
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.on_accent)
                        .child(title),
                )
                .child(
                    div()
                        .w_full()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .text_ellipsis()
                        .text_size(px(10.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(palette.on_accent.opacity(0.92))
                        .child(subtitle),
                ),
        )
}

fn render_confirm_card_surface(
    risk: &SafetyRisk,
    live_dangerously: bool,
    palette: ScribblePalette,
    actions: &AppActions,
    id_prefix: &str,
    mascot_elapsed: Option<f32>,
) -> Div {
    let copy = ConfirmCopy::from_risk(risk);
    let card_w = confirm_card_width(risk);
    let is_checkout = risk.is_absolute_checkout_safeguard;
    let is_hard_block = risk.hard_blocked;
    let always_enabled = always_allow_enabled(risk);
    let countdown = countdown_seconds(risk);

    // --- Content column (VStack alignment .leading, spacing 0) ---
    let mut content = div().flex().flex_col().items_start().w_full();

    if is_checkout {
        let subtitle = if live_dangerously {
            "Live Dangerously can’t skip checkout."
        } else {
            "Checkout & payments always need your OK."
        };
        content = content.child(div().w_full().mb(px(CONFIRM_SHIELD_HEADER_GAP)).child(
            shield_header("ABSOLUTE CHECKOUT SAFEGUARD", subtitle, palette, false),
        ));
    } else if is_hard_block {
        content = content.child(div().w_full().mb(px(CONFIRM_SHIELD_HEADER_GAP)).child(
            shield_header(
                "HARD-BLOCKED BY SAFETYGATE",
                "This action is strictly forbidden.",
                palette,
                true,
            ),
        ));
    }

    // 1. Title — serif bold italic 17, ink, max 4 lines.
    content = content.child(
        div()
            .w_full()
            .line_clamp(TITLE_MAX_LINES)
            .overflow_hidden()
            .text_size(px(17.0))
            .line_height(px(TITLE_LINE_H))
            .font_family("Georgia")
            .font_weight(FontWeight::BOLD)
            .italic()
            .text_color(palette.ink)
            .child(copy.title.clone()),
    );

    // 2. CueTitleUnderline — height 6, marker 2.6, top 3, seed `confirm.title.underline`.
    content = content.child(
        div()
            .w_full()
            .mt(px(UNDERLINE_TOP))
            .child(title_underline_canvas(
                "confirm.title.underline",
                ScribbleMetrics::MARKER,
                palette.vermilion,
            )),
    );

    // 3. Plain-English message — rounded 13 regular, inkSecondary, top 8, max 5 lines.
    if !copy.message.is_empty() {
        content = content.child(
            div()
                .w_full()
                .mt(px(MESSAGE_TOP))
                .line_clamp(MESSAGE_MAX_LINES)
                .overflow_hidden()
                .text_size(px(13.0))
                .line_height(px(MESSAGE_LINE_H))
                .font_weight(FontWeight::NORMAL)
                .text_color(palette.muted_ink)
                .child(copy.message.clone()),
        );
    }

    // 4. Detail box — paper fill, inkFaint hairline 1.1, radius 8, padding 12×10, max height 104.
    if !copy.detail.is_empty() {
        content = content.child(
            div()
                .w_full()
                .mt(px(DETAIL_TOP))
                .rounded(px(ScribbleMetrics::INPUT_CORNER_RADIUS))
                .bg(palette.paper)
                .border(px(ScribbleMetrics::HAIRLINE))
                .border_color(palette.ink_faint)
                .child(
                    div()
                        .id(SharedString::from(format!("{id_prefix}-detail")))
                        .w_full()
                        .max_h(px(CONFIRM_DETAIL_MAX_H))
                        .overflow_y_scroll()
                        .px(px(DETAIL_PAD_H))
                        .py(px(DETAIL_PAD_V))
                        .text_size(px(12.5))
                        .line_height(px(DETAIL_LINE_H))
                        .font_weight(FontWeight::NORMAL)
                        .text_color(palette.ink)
                        .child(copy.detail.clone()),
                ),
        );
    }

    // 4b. Countdown indicator when `auto_proceed_ms` is set (never for checkout / hard blocks).
    if let Some(secs) = countdown {
        let fraction = (secs as f32 / 15.0).clamp(0.08, 1.0);
        content = content.child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(6.0))
                .h(px(COUNTDOWN_H))
                .mt(px(COUNTDOWN_TOP))
                .child(countdown_ring_canvas(
                    fraction,
                    palette.vermilion,
                    palette.ink_faint.opacity(0.55),
                ))
                .child(
                    div()
                        .text_size(px(11.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(palette.muted_ink)
                        .child(format!("Auto-proceeds in {secs}s")),
                ),
        );
    }

    // 5. Buttons — top 16.
    // Row 1: Deny (secondary regular) + Allow (primary regular), equal halves, spacing 10.
    let deny_label: &str = if is_hard_block { "Dismiss" } else { &copy.deny };
    let deny = scribble_surface(
        12.0,
        ScribbleMetrics::SHADOW_OFFSET,
        ScribbleMetrics::LINE,
        0.0,
        "confirm.deny",
        palette.card,
        palette.ink,
        palette.ink,
        None,
        Some(CONFIRM_BUTTON_H),
        button_body(
            deny_label.to_string(),
            palette.ink,
            13.0,
            FontWeight::MEDIUM,
        ),
    )
    .id(SharedString::from(format!("{id_prefix}-deny-btn")))
    .cursor_pointer()
    .hover(|s| s.opacity(0.88))
    .on_click(actions.click(|this, _window, cx| {
        this.deny_pending();
        cx.notify();
    }));

    let mut row1 = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(BUTTON_GAP))
        .w_full();
    row1 = row1.child(div().flex_1().min_w_0().child(deny));

    if !is_hard_block {
        let allow = scribble_surface(
            12.0,
            ScribbleMetrics::SHADOW_OFFSET,
            ScribbleMetrics::LINE,
            0.0,
            "confirm.allow",
            palette.ink,
            palette.ink,
            palette.ink,
            None,
            Some(CONFIRM_BUTTON_H),
            button_body(
                copy.allow.clone(),
                palette.on_ink,
                13.0,
                FontWeight::SEMIBOLD,
            ),
        )
        .id(SharedString::from(format!("{id_prefix}-allow-btn")))
        .cursor_pointer()
        .hover(|s| s.opacity(0.9))
        .on_click(actions.click(|this, _window, cx| {
            this.allow_pending();
            cx.notify();
        }));
        row1 = row1.child(div().flex_1().min_w_0().child(allow));
    }

    let mut buttons = div()
        .flex()
        .flex_col()
        .w_full()
        .mt(px(BUTTONS_TOP))
        .gap(px(BUTTON_ROW_GAP))
        .child(row1);

    // Row 2: “Always allow” — compact secondary, lowercase `a`. Swift only renders this row
    // when `onAlwaysAllow != nil`, i.e. when always-allow is actually offered; it is absent for
    // routine prompts that cannot be remembered and always absent on checkout / hard blocks.
    if always_enabled {
        let always_label = button_body(
            "Always allow".to_string(),
            palette.ink,
            12.0,
            FontWeight::MEDIUM,
        );
        let always = scribble_surface(
            10.0,
            ScribbleMetrics::COMPACT_SHADOW_OFFSET,
            ScribbleMetrics::LINE,
            0.0,
            "confirm.always",
            palette.card,
            palette.ink,
            palette.ink,
            None,
            Some(CONFIRM_COMPACT_BUTTON_H),
            always_label,
        );
        buttons = buttons.child(
            div().w_full().child(
                always
                    .id(SharedString::from(format!("{id_prefix}-always-btn")))
                    .cursor_pointer()
                    .hover(|s| s.opacity(0.88))
                    .on_click(actions.click(|this, _window, cx| {
                        // The Rust core currently has no persisted always-allow ledger; approve the
                        // pending action through the same guarded path.
                        this.allow_pending();
                        cx.notify();
                    })),
            ),
        );
    }
    content = content.child(buttons);

    // Spoken-answer guidance under the buttons (`canSay` in Swift ConfirmCard).
    if !is_hard_block {
        let guidance = if copy.is_message {
            CONFIRM_GUIDANCE_MESSAGE
        } else {
            CONFIRM_GUIDANCE_ACTION
        };
        content = content.child(
            div()
                .w_full()
                .mt(px(GUIDANCE_TOP))
                .h(px(GUIDANCE_LINE_H))
                .overflow_hidden()
                .whitespace_nowrap()
                .text_ellipsis()
                .text_align(gpui::TextAlign::Center)
                .text_size(px(11.5))
                .line_height(px(GUIDANCE_LINE_H))
                .text_color(palette.muted_ink)
                .child(guidance),
        );
    }

    // --- Card body inside CueScribbleCard(radius 14, shadow +4, line 1.75, padding 18) ---
    let card_face = scribble_surface(
        CONFIRM_CARD_RADIUS,
        CONFIRM_CARD_SHADOW,
        CONFIRM_CARD_LINE,
        CONFIRM_CARD_PAD,
        "confirm.card",
        palette.card,
        palette.ink,
        palette.ink,
        Some(card_w),
        None,
        content,
    );

    // --- ZStack(alignment: .topTrailing): floating CueMark(size 48) trailing 24, y −4 ---
    div()
        .relative()
        .flex()
        .flex_col()
        .flex_shrink_0()
        .w(px(card_w))
        .child(
            div()
                .absolute()
                .top(px(-4.0))
                .right(px(24.0))
                .child(render_cue_mark_clocked(
                    CuePose::Confirming,
                    palette,
                    CONFIRM_CARD_MARK_SIZE,
                    mascot_elapsed,
                )),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .w_full()
                .pt(px(CONFIRM_CARD_TOP_INSET))
                .child(card_face),
        )
}

/// Production Confirm Card rendered directly underneath the ambient Seamless Ink Notch HUD bar.
pub fn render_attached_confirm_card(
    risk: &SafetyRisk,
    app: &ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let live_dangerously = app.state.settings.live_dangerously;
    // Drive the peeking mascot from the app's own 60 fps ticker (frozen at phase 0 for Reduce
    // Motion) so it stays in lockstep with the HUD's mark and card slide animation.
    let mascot_elapsed = Some(if app.reduce_motion {
        0.0
    } else {
        app.animation.elapsed_secs
    });
    div()
        .flex()
        .flex_col()
        .items_center()
        .flex_shrink_0()
        .child(render_confirm_card_surface(
            risk,
            live_dangerously,
            palette,
            actions,
            "attached-confirm",
            mascot_elapsed,
        ))
}

/// Renders the `--dev` SafetyGate Confirm Card tab (active card or empty-state test launcher).
pub fn render_confirm_card_view(app: &ScribbleApp, actions: &AppActions) -> Div {
    let palette = ScribblePalette::for_mode(app.state.settings.theme);
    let live_dangerously = app.state.settings.live_dangerously;
    let mascot_elapsed = Some(if app.reduce_motion {
        0.0
    } else {
        app.animation.elapsed_secs
    });

    div()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(16.0))
        .w_full()
        .child(match app.state.pending_guard.as_ref() {
            Some(pending) => div()
                .pt(px(8.0))
                .pb(px(6.0))
                .child(render_confirm_card_surface(
                    &pending.risk,
                    live_dangerously,
                    palette,
                    actions,
                    "confirm",
                    mascot_elapsed,
                )),
            None => render_empty_confirm_state(app, palette),
        })
        .child(render_confirm_demo_bar(app, palette, actions))
}

fn render_empty_confirm_state(app: &ScribbleApp, palette: ScribblePalette) -> Div {
    let body = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(14.0))
        .w_full()
        .child(render_cue_mark(app.state.settings.pose, palette, 48.0))
        .child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_w_0()
                .gap(px(4.0))
                .child(
                    div()
                        .text_size(px(17.0))
                        .line_height(px(22.0))
                        .font_family("Georgia")
                        .font_weight(FontWeight::BOLD)
                        .italic()
                        .text_color(palette.ink)
                        .child("Nothing to confirm"),
                )
                .child(
                    div()
                        .w_full()
                        .child(title_underline_canvas(
                            "confirm.empty.underline",
                            ScribbleMetrics::MARKER,
                            palette.vermilion,
                        )),
                )
                .child(
                    div()
                        .mt(px(6.0))
                        .text_size(px(12.5))
                        .line_height(px(17.5))
                        .text_color(palette.muted_ink)
                        .child(
                            "When Cue needs your OK, its plain-English question appears here and under the top bar.",
                        ),
                ),
        );
    let card = scribble_surface(
        CONFIRM_CARD_RADIUS,
        CONFIRM_CARD_SHADOW,
        CONFIRM_CARD_LINE,
        CONFIRM_CARD_PAD,
        "confirm.empty",
        palette.card,
        palette.ink,
        palette.ink,
        Some(CONFIRM_CARD_W),
        None,
        body,
    );
    div()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(10.0))
        .child(card)
        .when_some(app.state.last_decision_summary.as_ref(), |this, summary| {
            this.child(
                div()
                    .max_w(px(CONFIRM_CARD_W))
                    .px(px(10.0))
                    .py(px(6.0))
                    .rounded(px(8.0))
                    .bg(palette.card)
                    .border(px(ScribbleMetrics::HAIRLINE))
                    .border_color(palette.subtle_border)
                    .text_size(px(11.5))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(palette.muted_ink)
                    .child(summary.clone()),
            )
        })
}

fn render_confirm_demo_bar(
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
                .items_center()
                .justify_between()
                .w_full()
                .child(
                    div()
                        .text_size(px(10.5))
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.muted_ink)
                        .child("DEV · TEST-FIRE SAFETYGATE SCENARIOS"),
                )
                .child(
                    div()
                        .id("confirm-toggle-live-dangerously")
                        .cursor_pointer()
                        .px(px(10.0))
                        .py(px(4.0))
                        .rounded(px(999.0))
                        .bg(if live_dangerously {
                            palette.vermilion
                        } else {
                            palette.paper
                        })
                        .text_color(if live_dangerously {
                            palette.on_accent
                        } else {
                            palette.ink
                        })
                        .border(px(ScribbleMetrics::HAIRLINE))
                        .border_color(if live_dangerously {
                            palette.vermilion
                        } else {
                            palette.subtle_border
                        })
                        .text_size(px(10.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .on_click(actions.click(|this, _window, cx| {
                            this.toggle_live_dangerously();
                            cx.notify();
                        }))
                        .child(if live_dangerously {
                            "Live Dangerously: ON"
                        } else {
                            "Live Dangerously: OFF"
                        }),
                ),
        )
        .child(div().flex().flex_row().flex_wrap().gap(px(8.0)).children(
            DemoAction::ALL.into_iter().map(|action| {
                let is_checkout = matches!(
                    action,
                    DemoAction::StripePlaceOrder | DemoAction::StripePayButton
                );
                div()
                    .id(SharedString::from(format!(
                        "confirm-fire-{}",
                        action.label()
                    )))
                    .cursor_pointer()
                    .px(px(11.0))
                    .py(px(6.0))
                    .rounded(px(10.0))
                    .bg(if is_checkout {
                        palette.vermilion_soft
                    } else {
                        palette.card
                    })
                    .border(px(ScribbleMetrics::LINE))
                    .border_color(if is_checkout {
                        palette.vermilion
                    } else {
                        palette.border
                    })
                    .text_size(px(11.5))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(if is_checkout {
                        palette.vermilion
                    } else {
                        palette.ink
                    })
                    .on_click(actions.click(move |this, _window, cx| {
                        this.trigger_demo_action(action, true);
                        cx.notify();
                    }))
                    .child(action.short_label())
            }),
        ))
}

// keep `rgb` import used for future palette overrides in tests
#[allow(dead_code)]
fn _resume_ink() -> Hsla {
    rgb(0x0F1217).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn risk(summary: &str, reason: &str, preview: &str) -> SafetyRisk {
        SafetyRisk::new(reason, summary, preview)
    }

    #[test]
    fn confirm_copy_matches_swift_wording_examples() {
        let c = ConfirmCopy::from_risk(&risk("watch screen", "keeps watching", ""));
        assert_eq!(c.title, "Keep watching your screen?");
        assert_eq!(c.detail, "");

        let c = ConfirmCopy::from_risk(&risk(
            "run browser script",
            "Running a JavaScript snippet in the browser.",
            "document.title",
        ));
        assert_eq!(c.title, "Let Cue work on this page?");
        assert_eq!(c.message, "Running a JavaScript snippet in the browser.");

        let c = ConfirmCopy::from_risk(&risk(
            "open url on example.com",
            "url data exfiltration risk",
            "https://example.com",
        ));
        assert_eq!(c.title, "Open example.com?");
        assert_eq!(
            c.message,
            "This link may carry your information to another site."
        );
        assert_eq!(c.detail, ""); // URLs look like code and are never shown as detail

        let c = ConfirmCopy::from_risk(&risk("menu \"Save as…\"", "ui action from menu item", ""));
        assert_eq!(c.title, "Choose “Save as…”?");
        assert_eq!(c.message, "This might send, delete or pay for something.");

        let c = ConfirmCopy::from_risk(&risk("run shortcut Morning", "", ""));
        assert_eq!(c.title, "Run the Morning shortcut?");
        let c = ConfirmCopy::from_risk(&risk("run shortcut \"Morning\"", "", ""));
        assert_eq!(c.title, "Run the “Morning” shortcut?");

        let c = ConfirmCopy::from_risk(&risk("", "", ""));
        assert_eq!(c.title, "Go ahead?");
    }

    #[test]
    fn confirm_copy_handles_rust_safety_gate_summaries() {
        let c = ConfirmCopy::from_risk(&risk(
            "Run shell command",
            "Running a shell command on this machine.",
            "ls -la",
        ));
        assert_eq!(c.title, "Run shell command?");
        assert_eq!(c.detail, "ls -la");
        assert_eq!(c.message, "Running a shell command on this machine.");

        let c = ConfirmCopy::from_risk(&risk(
            "Run shell command",
            "Running a shell command on this machine.",
            "rm -rf /tmp/x && echo done",
        ));
        assert_eq!(c.title, "Run shell command?");
        assert_eq!(c.detail, ""); // code previews are never shown

        let c = ConfirmCopy::from_risk(&risk(
            "Open checkout page on checkout.stripe.com",
            "Opening a checkout, payment, or financial transaction page requires explicit confirmation.",
            "https://checkout.stripe.com/pay",
        ));
        assert_eq!(c.title, "Open checkout page on checkout.stripe.com?");
        assert_eq!(c.detail, "");
        assert_eq!(
            c.message,
            "Opening a checkout, payment, or financial transaction page requires explicit confirmation."
        );

        let c = ConfirmCopy::from_risk(&risk(
            "Delete file",
            "Deleting a file or folder.",
            "~/notes.txt",
        ));
        assert_eq!(c.title, "Delete file?");
        assert_eq!(c.detail, ""); // paths starting with ~/ look like code

        let c = ConfirmCopy::from_risk(&risk(
            "Send message",
            "Sending an outbound message or email.",
            "hello there",
        ));
        assert_eq!(c.title, "Send message?");
        assert_eq!(c.detail, "hello there");
    }

    #[test]
    fn confirm_copy_message_light_and_sensitive_paths() {
        let c = ConfirmCopy::new(
            "Send to Alice",
            "Sending a message.",
            "Hi Alice",
            true,
            false,
            None,
        );
        assert!(c.is_light);
        assert_eq!(c.title, "How does that look?");
        assert_eq!(c.message, "Alice");
        assert_eq!(c.detail, "Hi Alice");
        assert_eq!(c.allow, "Send");
        assert_eq!(c.deny, "Not now");

        let c = ConfirmCopy::new(
            "Post to team",
            "Sending a message.",
            "Hello team",
            true,
            true,
            None,
        );
        assert!(!c.is_light);
        assert_eq!(c.title, "Post this?");
        assert_eq!(c.message, "team\nSending a message.");
        assert_eq!(c.allow, "Allow");
        assert_eq!(c.deny, "Deny");
    }

    #[test]
    fn confirmation_guards_disable_always_allow_and_countdown() {
        let mut r = risk(
            "Send message",
            "Sending an outbound message or email.",
            "hi",
        );
        assert!(!always_allow_enabled(&r));
        assert_eq!(countdown_seconds(&r), None);

        r.can_always_allow = true;
        assert!(always_allow_enabled(&r));

        r.auto_proceed_ms = Some(4_100);
        assert_eq!(countdown_seconds(&r), Some(5));

        let checkout = SafetyRisk::absolute_checkout(
            "Submitting a checkout form requires explicit confirmation.",
            "Submit checkout form",
            "Pay now",
            Some("Pay now".to_string()),
        );
        assert!(!always_allow_enabled(&checkout));
        assert_eq!(countdown_seconds(&checkout), None);
        assert_eq!(confirm_card_width(&checkout), 340.0);
        assert_eq!(CONFIRM_LIGHT_W, 264.0);
        assert_eq!(CONFIRM_HOST_PANEL_W, 468.0);
    }

    #[test]
    fn card_height_grows_with_content_and_checkout_header() {
        let plain = risk(
            "Send message",
            "Sending an outbound message or email.",
            "hi",
        );
        let with_detail = risk(
            "Send message",
            "Sending an outbound message or email.",
            "A much longer preview line that wraps onto several lines inside the detail box so the card must grow taller to fit it comfortably.",
        );
        let checkout = SafetyRisk::absolute_checkout(
            "Submitting a checkout, payment, or financial form requires explicit confirmation.",
            "Submit checkout form (cmd+return)",
            "Pay $42.00",
            None,
        );
        let h_plain = attached_confirm_card_height(&plain);
        let h_detail = attached_confirm_card_height(&with_detail);
        let h_checkout = attached_confirm_card_height(&checkout);
        assert!(h_plain > 200.0);
        assert!(h_detail > h_plain);
        assert!(h_checkout > h_plain + CONFIRM_SHIELD_HEADER_H);
    }

    #[test]
    fn looks_like_code_matches_swift_signs() {
        assert!(looks_like_code("rm -rf /tmp/x"));
        assert!(looks_like_code("echo $(whoami)"));
        assert!(looks_like_code("/usr/bin/env"));
        assert!(looks_like_code("curl https://example.com"));
        assert!(!looks_like_code("ls -la"));
        assert!(!looks_like_code("Pay $42.00"));
        assert!(!looks_like_code(""));
    }

    #[test]
    fn spaced_and_curly_helpers_match_swift() {
        assert_eq!(spaced("get_issue"), "Get issue");
        assert_eq!(spaced("searchFiles"), "Search files");
        assert_eq!(spaced("my-server.tool"), "My server tool");
        assert_eq!(curly("Say \"hi\" now"), "Say “hi” now");
        assert_eq!(
            ConfirmCopy::own_question(Some("  How   does that look? ")),
            Some("How does that look?".to_string())
        );
        assert_eq!(ConfirmCopy::own_question(Some("not a question")), None);
    }

    fn single_line_risk() -> SafetyRisk {
        SafetyRisk::new(
            "Deleting a file or folder.",
            "Delete file",
            "/tmp/notes.txt",
        )
    }

    #[test]
    fn card_height_accounts_for_guidance_and_optional_always_row() {
        let base_risk = single_line_risk();
        assert!(ConfirmCopy::from_risk(&base_risk).detail.is_empty());
        let base = confirm_card_height_for(&base_risk);
        // Exact stacked height for one title line, one message line, buttons, guidance, reset.
        assert_eq!(base, 209.0);
        assert_eq!(attached_confirm_card_height(&base_risk), base);

        // The Always allow row adds its own height only when it is actually offered.
        let mut always = base_risk.clone();
        always.can_always_allow = true;
        assert!(always_allow_enabled(&always));
        assert_eq!(
            confirm_card_height_for(&always),
            base + BUTTON_ROW_GAP + CONFIRM_COMPACT_BUTTON_H
        );

        // Hard blocks show the shield header, drop Allow/Always allow and drop spoken guidance.
        let mut blocked = base_risk.clone();
        blocked.hard_blocked = true;
        blocked.can_always_allow = true;
        assert!(!always_allow_enabled(&blocked));
        assert_eq!(
            confirm_card_height_for(&blocked),
            base + CONFIRM_SHIELD_HEADER_H + CONFIRM_SHIELD_HEADER_GAP
                - GUIDANCE_TOP
                - GUIDANCE_LINE_H
        );

        // Absolute checkout always reserves the shield header and never the Always allow row,
        // even if someone hand-corrupts can_always_allow.
        let checkout = SafetyRisk::absolute_checkout(
            "Deleting a file or folder.",
            "Delete file",
            "/tmp/notes.txt",
            None,
        );
        let checkout_h = confirm_card_height_for(&checkout);
        assert_eq!(
            checkout_h,
            base + CONFIRM_SHIELD_HEADER_H + CONFIRM_SHIELD_HEADER_GAP
        );
        let mut corrupted = checkout.clone();
        corrupted.can_always_allow = true;
        corrupted.auto_proceed_ms = Some(5_000);
        assert!(!always_allow_enabled(&corrupted));
        assert_eq!(countdown_seconds(&corrupted), None);
        assert_eq!(confirm_card_height_for(&corrupted), checkout_h);

        // Detail box and countdown each grow the card predictably.
        let with_detail = SafetyRisk::new(
            "Deleting a file or folder.",
            "Delete file",
            "a plain preview that is not code and wraps",
        );
        let detail_h = confirm_card_height_for(&with_detail);
        assert!(detail_h > base);
        let mut with_countdown = base_risk.clone();
        with_countdown.auto_proceed_ms = Some(5_000);
        assert_eq!(countdown_seconds(&with_countdown), Some(5));
        assert_eq!(
            confirm_card_height_for(&with_countdown),
            base + COUNTDOWN_TOP + COUNTDOWN_H
        );
    }

    #[test]
    fn always_allow_is_never_offered_for_checkout_or_hard_blocks() {
        let routine = single_line_risk();
        assert!(!always_allow_enabled(&routine));
        assert!(always_allow_enabled(
            &routine.clone().with_always_allow(true)
        ));

        let checkout = SafetyRisk::absolute_checkout("Pay $1", "Pay now", "Pay $1", None);
        assert!(!always_allow_enabled(&checkout));
        assert!(!always_allow_enabled(
            &checkout.clone().with_always_allow(true)
        ));

        let mut corrupted_checkout = checkout.clone();
        corrupted_checkout.can_always_allow = true;
        assert!(!always_allow_enabled(&corrupted_checkout));

        let blocked = SafetyRisk::hard_block("Blocked", "Blocked action", "cmd");
        assert!(!always_allow_enabled(&blocked));
        assert!(!always_allow_enabled(
            &blocked.clone().with_always_allow(true)
        ));
    }

    #[test]
    fn countdown_seconds_rounds_up_and_respects_guard_invariants() {
        let mut routine = single_line_risk();
        assert_eq!(countdown_seconds(&routine), None);
        routine.auto_proceed_ms = Some(0);
        assert_eq!(countdown_seconds(&routine), None);
        routine.auto_proceed_ms = Some(1);
        assert_eq!(countdown_seconds(&routine), Some(1));
        routine.auto_proceed_ms = Some(1_001);
        assert_eq!(countdown_seconds(&routine), Some(2));

        let checkout = SafetyRisk::absolute_checkout("r", "s", "p", None);
        assert_eq!(countdown_seconds(&checkout), None);
        let blocked = SafetyRisk::hard_block("r", "s", "p");
        assert_eq!(countdown_seconds(&blocked), None);
        assert_eq!(
            routine
                .clone()
                .with_auto_proceed_ms(Some(2_500))
                .auto_proceed_ms,
            Some(2_500)
        );
    }

    #[test]
    fn spoken_guidance_copy_matches_swift() {
        assert_eq!(
            CONFIRM_GUIDANCE_MESSAGE,
            "Say “yes”, or tell me what to change."
        );
        assert_eq!(
            CONFIRM_GUIDANCE_ACTION,
            "Say “allow” or “go ahead”, or ask me about it."
        );
    }

    #[test]
    fn wrap_line_count_caps_lines_and_handles_long_words() {
        assert_eq!(wrap_line_count("", 10, 3), 0);
        assert_eq!(wrap_line_count("one two three", 7, 5), 2);
        assert_eq!(wrap_line_count("a\n\nb", 10, 5), 3);
        assert_eq!(wrap_line_count(&"word ".repeat(40), 20, 4), TITLE_MAX_LINES);
        assert_eq!(wrap_line_count("abcdefghij", 4, 5), 3);
        // Zero/unknown width is clamped to 1 char per line, still bounded by max_lines.
        assert_eq!(wrap_line_count("hello", 0, 2), 2);
    }

    #[test]
    fn attachment_geometry_reserves_top_inset_shadow_and_six_point_gap() {
        assert_eq!(crate::hud::HUD_CARD_GAP, 6.0);
        assert_eq!(CONFIRM_CARD_W, 340.0);
        assert_eq!(CONFIRM_CARD_TOP_INSET, 32.0);
        assert_eq!(CONFIRM_CARD_SHADOW, 4.0);
        let risk = single_line_risk();
        let h = attached_confirm_card_height(&risk);
        // Height is always whole pixels and strictly includes mark overhang + hard shadow.
        assert_eq!(h.fract(), 0.0);
        assert!(h > CONFIRM_CARD_TOP_INSET + CONFIRM_CARD_SHADOW);
        // A very long title/message must clamp (not grow unbounded) and never exceed the clamp.
        let huge = SafetyRisk::new(
            "word ".repeat(200).trim(),
            "word ".repeat(100).trim(),
            "word ".repeat(400).trim(),
        );
        let huge_h = confirm_card_height_for(&huge);
        assert!(huge_h.is_finite());
        assert!(huge_h > h);
        let max_reasonable = CONFIRM_CARD_TOP_INSET
            + CONFIRM_CARD_PAD * 2.0
            + CONFIRM_SHIELD_HEADER_H
            + CONFIRM_SHIELD_HEADER_GAP
            + TITLE_MAX_LINES as f32 * TITLE_LINE_H
            + UNDERLINE_TOP
            + UNDERLINE_H
            + MESSAGE_TOP
            + MESSAGE_MAX_LINES as f32 * MESSAGE_LINE_H
            + DETAIL_TOP
            + CONFIRM_DETAIL_MAX_H
            + COUNTDOWN_TOP
            + COUNTDOWN_H
            + BUTTONS_TOP
            + CONFIRM_BUTTON_H
            + BUTTON_ROW_GAP
            + CONFIRM_COMPACT_BUTTON_H
            + GUIDANCE_TOP
            + GUIDANCE_LINE_H
            + CONFIRM_CARD_SHADOW;
        assert!(huge_h <= max_reasonable.ceil() + 1.0);
    }

    #[test]
    fn allow_and_always_buttons_resolve_live_channel_exactly_once() {
        use crate::app_state::CueAppState;
        use cue_core::{ActionKind, ActionStep};

        for (button, approve) in [("Allow", true), ("Always allow", true), ("Deny", false)] {
            let mut state = CueAppState::default();
            let step = ActionStep::new(ActionKind::SendMessage, "Hello");
            let risk = single_line_risk().with_always_allow(true);
            state.set_live_pending_guard(42, step, risk);
            assert!(state.pending_guard.is_some(), "{button} setup");

            // Every button dispatches through the same with_request_id state path that sends
            // RuntimeCommand::ResolveConfirmation from ScribbleApp.
            let first = if approve {
                state.allow_pending_with_request_id()
            } else {
                state.deny_pending_with_request_id()
            };
            assert_eq!(
                first,
                (true, Some(42)),
                "{button} first click resolves request"
            );
            assert!(
                state.pending_guard.is_none(),
                "{button} clears pending state"
            );
            let second = if approve {
                state.allow_pending_with_request_id()
            } else {
                state.deny_pending_with_request_id()
            };
            assert_eq!(
                second,
                (false, None),
                "{button} second click is ignored (never double-fires)"
            );
            if approve {
                assert_eq!(state.settings.pose, CuePose::Acting);
                assert!(
                    state
                        .last_decision_summary
                        .as_deref()
                        .is_some_and(|s| s.contains("ALLOWED"))
                );
            } else {
                assert_eq!(state.settings.pose, CuePose::Resting);
                assert!(
                    state
                        .last_decision_summary
                        .as_deref()
                        .is_some_and(|s| s.contains("DENIED"))
                );
            }
        }
    }

    #[test]
    fn hard_block_card_only_dismiss_resolves_and_allow_is_refused() {
        use crate::app_state::CueAppState;
        use cue_core::{
            ActionKind, ActionStep, AppSettings, SafetyDecision, SafetyGate, SafetyOutboundContext,
        };

        let mut state = CueAppState::default();
        let step = ActionStep::new(ActionKind::RunShell, "security dump-keychain");
        let SafetyDecision::HardBlock(risk) = SafetyGate::evaluate_decision(
            &step,
            &SafetyOutboundContext::default(),
            &AppSettings::default(),
        ) else {
            panic!("expected hard block");
        };
        assert!(!always_allow_enabled(&risk));
        state.set_live_pending_guard(7, step, risk);

        // Allow is not offered on the card, and even a forced allow cannot approve a hard block.
        assert_eq!(state.allow_pending_with_request_id(), (false, None));
        assert!(state.pending_guard.is_some());
        // Dismiss (the deny button) resolves the live request exactly once.
        assert_eq!(state.deny_pending_with_request_id(), (true, Some(7)));
        assert!(state.pending_guard.is_none());
        assert_eq!(state.deny_pending_with_request_id(), (false, None));
    }

    #[test]
    fn demo_buttons_and_escape_shortcut_clear_pending_state_without_sticking() {
        use crate::app_state::{CueAppState, DemoAction};
        use cue_core::SafetyDecision;

        let mut allowed = CueAppState::default();
        assert!(matches!(
            allowed.trigger_demo_action(DemoAction::NormalRiskyShell, true),
            SafetyDecision::RequireConfirmation(_)
        ));
        assert_eq!(allowed.allow_pending_with_request_id(), (true, None));
        assert!(allowed.pending_guard.is_none());
        assert_eq!(allowed.settings.pose, CuePose::Done);
        // Idempotent when nothing is pending.
        assert_eq!(allowed.allow_pending_with_request_id(), (false, None));

        let mut denied = CueAppState::default();
        assert!(matches!(
            denied.trigger_demo_action(DemoAction::StripePayButton, true),
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));
        assert!(denied.handle_key_shortcut("escape", false));
        assert!(denied.pending_guard.is_none());
        assert_eq!(denied.settings.pose, CuePose::Resting);
        // Escape again with no pending guard stops cleanly rather than firing a stale deny.
        assert!(denied.handle_key_shortcut("escape", false));
        assert!(denied.pending_guard.is_none());
    }
}
