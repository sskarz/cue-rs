//! Scribble update card, Settings rows and menu-bar popover banner.
//!
//! Mirrors Aere Browser's `UpdateCardView` / `AereUpdateCenter` phases in Cue's Warm Paper
//! Scribble style:
//!
//! | Phase | Card title | Buttons |
//! |---|---|---|
//! | `checking` | "Looking for updates…" (working dots) | × |
//! | `available` | "A fresh Cue is here" + version + first notes line | Download & Install / Later |
//! | `downloading` | "Fetching fresh ink…" + inked progress line + "NN %" | × |
//! | `verifying` | "Verifying the download…" + progress line | — |
//! | `ready_to_install` | "Ready when you are" | Install & Restart / Later |
//! | `installing` | "Updating Cue…" (working dots) | — |
//! | `up_to_date` | "You're up to date" + version | × (auto-hides after 4 s) |
//! | `error` | "Couldn't update" + one-line reason | Try Again / Release Page / × |
//!
//! Everything in this module is a pure function of the [`UpdateSnapshot`]; clicks go through
//! `AppActions::click` (`Window::defer`) into [`ScribbleApp::perform_update_action`], so no
//! window is ever touched inside a raw GPUI callback. Motion (working dots, the celebration
//! bloom when an offer arrives) is skipped under Reduce Motion.

use std::time::Duration;

use cue_core::{ReleaseInfo, UpdatePhase, UpdateSnapshot};
use gpui::{
    Animation, AnimationExt as _, Div, ElementId, FontWeight, Hsla, InteractiveElement,
    IntoElement as _, LineCap, LineJoin, ParentElement, PathBuilder, SharedString,
    StatefulInteractiveElement, Styled, Window, canvas, div, prelude::FluentBuilder, px,
};

use crate::AppActions;
use crate::app_state::{CURRENT_APP_VERSION, CueAppState, percent_label};
use crate::settings::{Icon, icon};
use crate::theme::{ScribbleMetrics, ScribblePalette, scribble_pen, scribble_seed};

/// How long the "You're up to date" / offer celebration bloom lasts.
pub const UPDATE_CELEBRATION_MS: u64 = 1500;

// ---------------------------------------------------------------------------
// Popover banner geometry
// ---------------------------------------------------------------------------

/// Leading separator inserted before the banner (the popover adds the trailing one).
pub const UPDATE_BANNER_SEPARATOR_H: f32 = 13.0;
/// Height of the banner's single text/button row.
pub const UPDATE_BANNER_ROW_H: f32 = 26.0;
/// Top padding inside the banner content.
pub const UPDATE_BANNER_PAD_TOP: f32 = 4.0;
/// Bottom padding inside the banner content.
pub const UPDATE_BANNER_PAD_BOTTOM: f32 = 2.0;
/// Height of the inked progress line and its gap below the row.
pub const UPDATE_BANNER_PROGRESS_H: f32 = 9.0;

/// Whether `phase` shows the inked progress line (downloading / verifying).
pub const fn phase_shows_progress(phase: &UpdatePhase) -> bool {
    matches!(
        phase,
        UpdatePhase::Downloading { .. } | UpdatePhase::Verifying { .. }
    )
}

/// Extra popover face height needed for the update banner in `phase` (0 when `Idle`).
///
/// The banner sits between the MODEL section and the action rows as
/// `separator + banner content + separator`, so the extra height is the leading separator (the
/// trailing one is already counted for the action rows) plus the banner content.
pub fn popover_update_banner_extra_height(phase: &UpdatePhase) -> f32 {
    if matches!(phase, UpdatePhase::Idle) {
        return 0.0;
    }
    let progress = if phase_shows_progress(phase) {
        UPDATE_BANNER_PROGRESS_H
    } else {
        0.0
    };
    UPDATE_BANNER_SEPARATOR_H
        + UPDATE_BANNER_PAD_TOP
        + UPDATE_BANNER_ROW_H
        + progress
        + UPDATE_BANNER_PAD_BOTTOM
}

// ---------------------------------------------------------------------------
// Pure view model
// ---------------------------------------------------------------------------

/// Actions dispatched by the update card, the Settings rows and the popover banner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateCardAction {
    /// "Check for Updates" / "Check Again" / "Try Again".
    CheckNow,
    /// "Download & Install" — stream, verify and stage the offered release.
    DownloadAndInstall,
    /// "Install & Restart" — launch the platform helper and relaunch into the new version.
    InstallAndRestart,
    /// "Later" / close/"×" on a finished result.
    Dismiss,
    /// "×" while checking, downloading or verifying.
    Cancel,
    /// "Release Page" — open the GitHub release in the default browser.
    OpenReleasePage(String),
}

impl UpdateCardAction {
    /// Short stable identifier used in element ids and tests.
    pub fn slug(&self) -> &'static str {
        match self {
            Self::CheckNow => "check",
            Self::DownloadAndInstall => "download",
            Self::InstallAndRestart => "install",
            Self::Dismiss => "dismiss",
            Self::Cancel => "cancel",
            Self::OpenReleasePage(_) => "release",
        }
    }
}

/// Pure presentation model for one updater phase (the card equivalent of `UpdateCardView.apply`).
#[derive(Debug, Clone, PartialEq)]
pub struct UpdateCardCopy {
    /// Phase identifier (`idle`, `checking`, `available`, …).
    pub phase_id: &'static str,
    /// Card heading.
    pub title: String,
    /// Supporting one- or two-line note.
    pub note: String,
    /// Inked progress line fraction (`0.0..=1.0`) when a line is shown.
    pub progress: Option<f32>,
    /// Percentage / status label shown beside the progress line.
    pub percent_label: Option<String>,
    /// Primary action button: `(action, label)`.
    pub primary: Option<(UpdateCardAction, &'static str)>,
    /// Secondary "Later" / "Release Page" button.
    pub secondary: Option<(UpdateCardAction, &'static str)>,
    /// Corner close / cancel button.
    pub close: Option<(UpdateCardAction, &'static str)>,
    /// Whether the working (pulsing dots) indicator is shown.
    pub working: bool,
    /// Whether the phase invites the user to update (red title underline + celebration).
    pub celebrates: bool,
    /// Whether the phase has anything to show in a banner (false for `Idle`).
    pub visible: bool,
}

impl UpdateCardCopy {
    fn hidden(phase_id: &'static str) -> Self {
        Self {
            phase_id,
            title: String::new(),
            note: String::new(),
            progress: None,
            percent_label: None,
            primary: None,
            secondary: None,
            close: None,
            working: false,
            celebrates: false,
            visible: false,
        }
    }
}

/// Returns `true` only when `url` is a clean `https://` release page URL safe to hand to
/// the OS browser launcher (rejects `file://`, `javascript:`, `smb://`, whitespace, and
/// control characters from untrusted release metadata).
pub fn is_safe_release_url(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('-')
        || trimmed
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return false;
    }
    let Some(rest) = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("HTTPS://"))
    else {
        return false;
    };
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    !host.is_empty() && !host.starts_with('.') && !host.contains('@')
}

/// "v0.2.0-beta.1" from the release's semantic version.
pub fn release_display_name(release: &ReleaseInfo) -> String {
    format!("v{}", release.version)
}

/// "v0.2.0 · First line of the release notes", or "v0.2.0 is ready to download." when empty.
pub fn release_offer_line(release: &ReleaseInfo) -> String {
    let first = first_line_of_notes(&release.notes);
    let name = release_display_name(release);
    if first.is_empty() {
        format!("{name} is ready to download.")
    } else {
        format!("{name} · {first}")
    }
}

/// First non-empty line of Markdown release notes as plain text: HTML tags, emphasis marks and
/// heading/bullet markers removed, a leading "Beta 6:" / "v1.2.3:" label stripped, whitespace
/// collapsed, first letter capitalised, and clipped to 110 characters
/// (mirrors Aere Browser's `AereUpdateCenter.Offer.firstLine(of:)`).
pub fn first_line_of_notes(notes: &str) -> String {
    // Strip simple HTML tags (anything between '<' and '>').
    let mut stripped = String::with_capacity(notes.len());
    let mut in_tag = false;
    for ch in notes.chars() {
        match ch {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => stripped.push(ch),
            _ => {}
        }
    }
    let line = stripped
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    if line.is_empty() {
        return String::new();
    }
    let mut text = line.to_string();
    for mark in ["**", "__", "`"] {
        text = text.replace(mark, "");
    }
    let trimmed = text.trim();
    let without_marker = if let Some(rest) = trimmed.strip_prefix('#') {
        rest.trim_start_matches('#').trim_start()
    } else if let Some(rest) = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("• "))
    {
        rest.trim_start()
    } else {
        trimmed
    };
    let without_label = match without_marker.split_once(':') {
        Some((prefix, rest)) if is_release_label(prefix.trim()) && !rest.trim().is_empty() => {
            rest.trim()
        }
        _ => without_marker,
    };
    let mut collapsed = without_label
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if let Some(first) = collapsed.chars().next()
        && first.is_lowercase()
    {
        let upper: String = first.to_uppercase().collect();
        collapsed = format!("{upper}{}", &collapsed[first.len_utf8()..]);
    }
    if collapsed.chars().count() > 110 {
        let mut clipped: String = collapsed.chars().take(109).collect();
        clipped = clipped.trim_end().to_string();
        clipped.push('…');
        clipped
    } else {
        collapsed
    }
}

/// Whether `prefix` looks like a release label ("Beta 6", "v1.2.3", "0.2.0", "Alpha 2", "RC 1").
fn is_release_label(prefix: &str) -> bool {
    let lower = prefix.to_ascii_lowercase();
    for channel in ["beta", "alpha", "rc"] {
        if let Some(rest) = lower.strip_prefix(channel) {
            let rest = rest.trim();
            if rest.is_empty()
                || rest
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.' || c == ' ')
            {
                return true;
            }
        }
    }
    let version = lower.strip_prefix('v').unwrap_or(&lower);
    !version.is_empty()
        && version.chars().next().is_some_and(|c| c.is_ascii_digit())
        && version.chars().all(|c| c.is_ascii_digit() || c == '.')
}

/// Builds the presentation model for `snapshot.phase` (pure; unit-tested for every phase).
pub fn update_card_copy(snapshot: &UpdateSnapshot) -> UpdateCardCopy {
    match &snapshot.phase {
        UpdatePhase::Idle => UpdateCardCopy::hidden("idle"),
        UpdatePhase::Checking => UpdateCardCopy {
            phase_id: "checking",
            title: "Looking for updates…".to_string(),
            note: "Asking GitHub Releases for a newer Cue.".to_string(),
            progress: None,
            percent_label: None,
            primary: None,
            secondary: None,
            close: Some((UpdateCardAction::Cancel, "Cancel")),
            working: true,
            celebrates: false,
            visible: true,
        },
        UpdatePhase::Available { release } => UpdateCardCopy {
            phase_id: "available",
            title: "A fresh Cue is here".to_string(),
            note: release_offer_line(release),
            progress: None,
            percent_label: None,
            primary: Some((UpdateCardAction::DownloadAndInstall, "Download & Install")),
            secondary: Some((UpdateCardAction::Dismiss, "Later")),
            close: None,
            working: false,
            celebrates: true,
            visible: true,
        },
        UpdatePhase::Downloading { release, progress } => UpdateCardCopy {
            phase_id: "downloading",
            title: "Fetching fresh ink…".to_string(),
            note: format!(
                "{} is downloading. Cue checks it against SHA256SUMS.txt before it can run.",
                release_display_name(release)
            ),
            progress: Some(
                progress
                    .map(|fraction| fraction.clamp(0.0, 1.0))
                    .unwrap_or(0.0),
            ),
            percent_label: Some(match progress {
                Some(fraction) => format!("{} %", percent_label(*fraction)),
                None => "Starting…".to_string(),
            }),
            primary: None,
            secondary: None,
            close: Some((UpdateCardAction::Cancel, "Cancel")),
            working: false,
            celebrates: false,
            visible: true,
        },
        UpdatePhase::Verifying { release } => UpdateCardCopy {
            phase_id: "verifying",
            title: "Verifying the download…".to_string(),
            note: format!(
                "Checking the SHA-256 digest and unpacking {}.",
                release_display_name(release)
            ),
            progress: Some(1.0),
            percent_label: Some("Verifying…".to_string()),
            primary: None,
            secondary: None,
            close: None,
            working: false,
            celebrates: false,
            visible: true,
        },
        UpdatePhase::ReadyToInstall { release, .. } => UpdateCardCopy {
            phase_id: "ready_to_install",
            title: "Ready when you are".to_string(),
            note: format!(
                "Restart to finish {}. Cue reopens in a moment.",
                release_display_name(release)
            ),
            progress: None,
            percent_label: None,
            primary: Some((UpdateCardAction::InstallAndRestart, "Install & Restart")),
            secondary: Some((UpdateCardAction::Dismiss, "Later")),
            close: None,
            working: false,
            celebrates: true,
            visible: true,
        },
        UpdatePhase::Installing => UpdateCardCopy {
            phase_id: "installing",
            title: "Updating Cue…".to_string(),
            note: "Cue reopens in a moment.".to_string(),
            progress: None,
            percent_label: None,
            primary: None,
            secondary: None,
            close: None,
            working: true,
            celebrates: false,
            visible: true,
        },
        UpdatePhase::UpToDate { .. } => UpdateCardCopy {
            phase_id: "up_to_date",
            title: "You're up to date".to_string(),
            note: format!("Version {CURRENT_APP_VERSION} is the newest release."),
            progress: None,
            percent_label: None,
            primary: None,
            secondary: None,
            close: Some((UpdateCardAction::Dismiss, "Close")),
            working: false,
            celebrates: false,
            visible: true,
        },
        UpdatePhase::Error(message) => UpdateCardCopy {
            phase_id: "error",
            title: "Couldn't update".to_string(),
            note: message.clone(),
            progress: None,
            percent_label: None,
            primary: Some((UpdateCardAction::CheckNow, "Try Again")),
            secondary: snapshot
                .last_release
                .as_ref()
                .filter(|release| is_safe_release_url(&release.html_url))
                .map(|release| {
                    (
                        UpdateCardAction::OpenReleasePage(release.html_url.clone()),
                        "Release Page",
                    )
                }),
            close: Some((UpdateCardAction::Dismiss, "Close")),
            working: false,
            celebrates: false,
            visible: true,
        },
    }
}

// ---------------------------------------------------------------------------
// Shared Scribble widgets
// ---------------------------------------------------------------------------

/// Round-capped, round-joined marker stroke for hand-drawn canvas paths.
fn stroke_style(width: f32, cap: LineCap, join: LineJoin) -> gpui::PathStyle {
    gpui::PathStyle::Stroke(gpui::StrokeOptions {
        line_width: width.max(0.05),
        line_cap: cap,
        line_join: join,
        miter_limit: 4.0,
    })
}

/// Filled marker tile holding the phase glyph (refresh / tick / cross) or working dots.
fn mark_tile(copy: &UpdateCardCopy, palette: ScribblePalette, reduce_motion: bool) -> Div {
    let tile = div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .w(px(36.0))
        .h(px(30.0))
        .rounded(px(7.0))
        .bg(palette.paper)
        .border(px(1.0))
        .border_color(palette.card_hairline);
    if copy.working {
        tile.child(working_dots(palette, reduce_motion))
    } else {
        let (kind, tint) = match copy.phase_id {
            "up_to_date" => (Icon::Check, palette.emerald),
            "error" => (Icon::X, palette.vermilion),
            _ => (Icon::Refresh, palette.ink),
        };
        tile.child(icon(kind, 16.0, tint))
    }
}

/// Three ink dots that pulse in sequence while Cue is checking or installing
/// (static under Reduce Motion).
fn working_dots(palette: ScribblePalette, reduce_motion: bool) -> gpui::AnyElement {
    let frame = move |phase: f32| -> Div {
        let mut row = div().flex().flex_row().items_center().gap(px(3.0));
        for index in 0..3 {
            let wave = if reduce_motion {
                0.55
            } else {
                let angle = phase * std::f32::consts::TAU - index as f32 * 0.9;
                (angle.sin() * 0.5 + 0.5) * 0.7 + 0.3
            };
            row = row.child(
                div()
                    .w(px(4.0))
                    .h(px(4.0))
                    .rounded(px(2.0))
                    .bg(palette.ink.opacity(wave)),
            );
        }
        row
    };
    if reduce_motion {
        return frame(0.0).into_any_element();
    }
    div()
        .with_animation(
            ElementId::Name(SharedString::from("cue-update-working-dots")),
            Animation::new(Duration::from_millis(1100)).repeat(),
            move |_, delta| frame(delta),
        )
        .into_any_element()
}

/// Hand-drawn inked progress line on a pale ink track (`scribble_pen::line_points`, 3 pt round).
fn progress_line(fraction: f32, palette: ScribblePalette) -> Div {
    let fraction = fraction.clamp(0.0, 1.0);
    let ink = palette.ink;
    let seed = scribble_seed("cue.update.progress");
    div().w_full().h(px(4.0)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, _cx| {
                let width = bounds.size.width.as_f32();
                let y = bounds.size.height.as_f32() * 0.5;
                if width < 8.0 {
                    return;
                }
                let origin = bounds.origin;
                let points = scribble_pen::line_points((2.0, y), (width - 2.0, y), 0.5, seed, 4.0);
                let stroke = |slice: &[(f32, f32)], color: Hsla, window: &mut Window| {
                    if slice.len() < 2 {
                        return;
                    }
                    let mut builder = PathBuilder::fill().with_style(stroke_style(
                        3.0,
                        LineCap::Round,
                        LineJoin::Round,
                    ));
                    builder.move_to(origin + gpui::point(px(slice[0].0), px(slice[0].1)));
                    for point in slice.iter().skip(1) {
                        builder.line_to(origin + gpui::point(px(point.0), px(point.1)));
                    }
                    if let Ok(path) = builder.build() {
                        window.paint_path(path, color);
                    }
                };
                stroke(&points, ink.opacity(0.18), window);
                if fraction > 0.0 {
                    let count = ((points.len() as f32) * fraction).ceil() as usize;
                    let count = count.clamp(2, points.len());
                    stroke(&points[..count], ink, window);
                }
            },
        )
        .size_full(),
    )
}

/// Native Settings-style button (filled ink when primary, hairline card otherwise).
fn row_button(
    id: String,
    label: &'static str,
    primary: bool,
    palette: ScribblePalette,
    actions: &AppActions,
    action: UpdateCardAction,
) -> Div {
    div().flex_shrink_0().child(
        div()
            .id(SharedString::from(id))
            .cursor_pointer()
            .flex()
            .flex_row()
            .items_center()
            .justify_center()
            .px(px(11.0))
            .py(px(5.0))
            .rounded(px(7.0))
            .bg(if primary { palette.ink } else { palette.card })
            .when(!primary, |button| {
                button
                    .border(px(ScribbleMetrics::HAIRLINE))
                    .border_color(palette.ink_faint.opacity(0.6))
            })
            .text_size(px(12.0))
            .font_weight(if primary {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::MEDIUM
            })
            .text_color(if primary { palette.on_ink } else { palette.ink })
            .hover(move |style| style.opacity(0.85))
            .on_click(actions.click(move |this, _window, _cx| {
                this.perform_update_action(action.clone());
            }))
            .child(label),
    )
}

/// Compact Scribble pill button for the popover banner.
fn chip_button(
    id: String,
    label: &'static str,
    primary: bool,
    palette: ScribblePalette,
    actions: &AppActions,
    action: UpdateCardAction,
) -> Div {
    div().flex_shrink_0().child(
        div()
            .id(SharedString::from(id))
            .cursor_pointer()
            .flex()
            .items_center()
            .justify_center()
            .h(px(20.0))
            .px(px(8.0))
            .rounded(px(6.0))
            .bg(if primary { palette.ink } else { palette.card })
            .border(px(ScribbleMetrics::HAIRLINE))
            .border_color(if primary {
                palette.ink
            } else {
                palette.ink_faint
            })
            .text_size(px(10.5))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(if primary { palette.on_ink } else { palette.ink })
            .hover(move |style| style.opacity(0.85))
            .on_click(actions.click(move |this, _window, _cx| {
                this.perform_update_action(action.clone());
            }))
            .child(label),
    )
}

/// Quiet text link ("Later", ×) for the popover banner.
fn quiet_button(
    id: String,
    label: &'static str,
    palette: ScribblePalette,
    actions: &AppActions,
    action: UpdateCardAction,
) -> Div {
    div().flex_shrink_0().child(
        div()
            .id(SharedString::from(id))
            .cursor_pointer()
            .flex()
            .items_center()
            .justify_center()
            .h(px(20.0))
            .px(px(5.0))
            .rounded(px(5.0))
            .text_size(px(10.5))
            .font_weight(FontWeight::MEDIUM)
            .text_color(palette.muted_ink)
            .hover(move |style| style.bg(palette.paper))
            .on_click(actions.click(move |this, _window, _cx| {
                this.perform_update_action(action.clone());
            }))
            .child(label),
    )
}

/// Applies the offer celebration (a short ink bloom when a new offer or staged update arrives)
/// keyed by `celebration_request`; skipped entirely under Reduce Motion.
fn celebrate(content: Div, request: u64, reduce_motion: bool, seed: &'static str) -> Div {
    if reduce_motion || request == 0 {
        return content;
    }
    let id = ElementId::Name(SharedString::from(format!("{seed}-celebrate-{request}")));
    div().child(
        content.with_animation(
            id,
            Animation::new(Duration::from_millis(UPDATE_CELEBRATION_MS))
                .with_easing(gpui::ease_out_quint()),
            move |this, delta| this.opacity(0.45 + 0.55 * delta),
        ),
    )
}

// ---------------------------------------------------------------------------
// Settings → Updates status row (grouped-form style)
// ---------------------------------------------------------------------------

/// Native Settings row (plus inline progress line while downloading / verifying) for the
/// Updates section.
#[allow(dead_code)]
pub fn render_update_settings_row(
    snapshot: &UpdateSnapshot,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let copy = update_card_copy(snapshot);
    let (title, detail, detail_tint, badge_text, badge_tint): (String, String, Option<Hsla>, String, Hsla) =
        match &snapshot.phase {
            UpdatePhase::Idle => (
                "Updates".to_string(),
                "Cue checks GitHub Releases for a newer version and verifies every download against SHA256SUMS.txt before installing."
                    .to_string(),
                None,
                format!("Version {CURRENT_APP_VERSION}"),
                palette.muted_ink,
            ),
            UpdatePhase::Checking => (
                "Looking for updates…".to_string(),
                "Asking GitHub Releases for a newer Cue. You can keep using Cue.".to_string(),
                None,
                "Checking…".to_string(),
                palette.amber,
            ),
            UpdatePhase::UpToDate { .. } => (
                "Cue is up to date".to_string(),
                format!("Version {CURRENT_APP_VERSION} is the newest release."),
                None,
                "Up to date".to_string(),
                palette.emerald,
            ),
            UpdatePhase::Available { release } => (
                format!("Update available: {}", release_display_name(release)),
                release_offer_line(release),
                None,
                "New release".to_string(),
                palette.vermilion,
            ),
            UpdatePhase::Downloading { progress, .. } => (
                "Downloading update".to_string(),
                "Streaming the release and hashing every chunk. Cue verifies it before anything is staged."
                    .to_string(),
                None,
                match progress {
                    Some(fraction) => format!("{}%", percent_label(*fraction)),
                    None => "Starting…".to_string(),
                },
                palette.amber,
            ),
            UpdatePhase::Verifying { .. } => (
                "Verifying update".to_string(),
                "Checking the SHA-256 digest and unpacking the archive.".to_string(),
                None,
                "Verifying…".to_string(),
                palette.amber,
            ),
            UpdatePhase::ReadyToInstall { release, .. } => (
                format!("Ready to install: {}", release_display_name(release)),
                "The update is verified and staged. Restart Cue to finish.".to_string(),
                None,
                "Ready".to_string(),
                palette.emerald,
            ),
            UpdatePhase::Installing => (
                "Updating Cue…".to_string(),
                "Cue reopens in a moment.".to_string(),
                None,
                "Installing…".to_string(),
                palette.amber,
            ),
            UpdatePhase::Error(message) => (
                "Couldn't update".to_string(),
                message.clone(),
                Some(palette.amber),
                "Needs attention".to_string(),
                palette.amber,
            ),
        };

    let mut trailing = Vec::new();
    if let Some((action, label)) = copy.primary.clone() {
        trailing.push(row_button(
            format!("settings-update-{}", action.slug()),
            label,
            true,
            palette,
            actions,
            action,
        ));
    }
    if let Some((action, label)) = copy.secondary.clone() {
        let primary = copy.primary.is_none();
        trailing.push(row_button(
            format!("settings-update-{}", action.slug()),
            label,
            primary,
            palette,
            actions,
            action,
        ));
    }
    if matches!(snapshot.phase, UpdatePhase::Idle) {
        trailing.push(row_button(
            "settings-update-check".to_string(),
            "Check for Updates",
            true,
            palette,
            actions,
            UpdateCardAction::CheckNow,
        ));
    }
    // × on checking/downloading cancels the work; on up-to-date/error it just closes the row.
    if let Some((action, label)) = copy.close.clone() {
        trailing.push(row_button(
            format!("settings-update-{}", action.slug()),
            label,
            false,
            palette,
            actions,
            action,
        ));
    }
    trailing.push(status_badge(badge_text, badge_tint, palette));

    let mut row = div()
        .flex()
        .flex_col()
        .px(px(16.0))
        .py(px(13.0))
        .gap(px(8.0))
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(14.0))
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
                                .font_weight(FontWeight::MEDIUM)
                                .line_height(px(17.0))
                                .text_color(palette.ink)
                                .child(title),
                        )
                        .when(!detail.is_empty(), |label| {
                            label.child(
                                div()
                                    .text_size(px(11.5))
                                    .line_height(px(16.0))
                                    .text_color(detail_tint.unwrap_or(palette.muted_ink))
                                    .child(detail),
                            )
                        }),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_end()
                        .flex_wrap()
                        .gap(px(8.0))
                        .flex_shrink_0()
                        .children(trailing),
                ),
        );
    if phase_shows_progress(&snapshot.phase) || matches!(snapshot.phase, UpdatePhase::Installing) {
        let fraction = copy.progress.unwrap_or(0.0);
        row = row.child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(10.0))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(progress_line(fraction, palette)),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .font_family("Menlo")
                        .text_size(px(10.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.muted_ink)
                        .child(
                            copy.percent_label
                                .clone()
                                .unwrap_or_else(|| "Installing…".to_string()),
                        ),
                ),
        );
    }
    row
}

/// Mono status badge matching `SettingsStatusBadge` (paper fill, hairline tinted border).
pub fn status_badge(text: impl Into<SharedString>, tint: Hsla, palette: ScribblePalette) -> Div {
    div()
        .flex_shrink_0()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(4.0))
        .px(px(8.0))
        .py(px(3.0))
        .rounded(px(6.0))
        .bg(palette.paper)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(tint)
        .text_size(px(10.5))
        .font_family("Menlo")
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(tint)
        .child(text.into())
}

// ---------------------------------------------------------------------------
// Freestanding Scribble update card (Settings → About)
// ---------------------------------------------------------------------------

/// The full Warm Paper Scribble update card: hard checker shadow, wobbly ink outline, red
/// underline on "a fresh Cue is here" / "ready when you are", working dots, inked progress line
/// and the phase's buttons. `Idle` shows the calm "Updates" card with **Check for Updates**.
pub fn render_update_card(
    snapshot: &UpdateSnapshot,
    palette: ScribblePalette,
    reduce_motion: bool,
    actions: &AppActions,
) -> Div {
    let is_idle = matches!(snapshot.phase, UpdatePhase::Idle);
    let copy = if is_idle {
        UpdateCardCopy {
            phase_id: "idle",
            title: "Updates".to_string(),
            note: format!(
                "Cue {CURRENT_APP_VERSION} is installed. Check GitHub Releases for a newer version. Cue verifies every download against SHA256SUMS.txt before installing."
            ),
            progress: None,
            percent_label: None,
            primary: Some((UpdateCardAction::CheckNow, "Check for Updates")),
            secondary: None,
            close: None,
            working: false,
            celebrates: false,
            visible: true,
        }
    } else {
        update_card_copy(snapshot)
    };

    let mut text = div()
        .flex()
        .flex_col()
        .flex_1()
        .min_w_0()
        .gap(px(2.0))
        .child(
            div()
                .relative()
                .text_size(px(15.0))
                .font_weight(FontWeight::BOLD)
                .line_height(px(20.0))
                .text_color(palette.ink)
                .child(copy.title.clone()),
        );
    if copy.celebrates || matches!(snapshot.phase, UpdatePhase::UpToDate { .. }) {
        text = text.child(
            div().w(px(150.0)).h(px(5.0)).child(
                canvas(
                    |_bounds, _window, _cx| {},
                    move |bounds, (), window, _cx| {
                        let width = bounds.size.width.as_f32();
                        let height = bounds.size.height.as_f32();
                        let origin = bounds.origin;
                        let points = scribble_pen::line_points(
                            (2.0, height * 0.5),
                            (width - 2.0, height * 0.5),
                            0.6,
                            scribble_seed("cue.update.card.underline"),
                            5.0,
                        );
                        if points.len() < 2 {
                            return;
                        }
                        let mut builder = PathBuilder::fill().with_style(stroke_style(
                            ScribbleMetrics::MARKER,
                            LineCap::Round,
                            LineJoin::Round,
                        ));
                        builder.move_to(origin + gpui::point(px(points[0].0), px(points[0].1)));
                        for point in points.iter().skip(1) {
                            builder.line_to(origin + gpui::point(px(point.0), px(point.1)));
                        }
                        if let Ok(path) = builder.build() {
                            window.paint_path(path, palette.vermilion);
                        }
                    },
                )
                .size_full(),
            ),
        );
    }
    if !copy.note.is_empty() {
        text = text.child(
            div()
                .text_size(px(11.5))
                .line_height(px(16.0))
                .text_color(palette.muted_ink)
                .child(copy.note.clone()),
        );
    }

    let mut top = div()
        .flex()
        .flex_row()
        .items_start()
        .gap(px(12.0))
        .child(mark_tile(&copy, palette, reduce_motion))
        .child(text);
    if let Some((_, label)) = copy.close.clone() {
        top = top.child(quiet_close(palette, actions, label));
    }

    let mut body = div().flex().flex_col().gap(px(8.0)).w_full().child(top);

    if phase_shows_progress(&snapshot.phase) || matches!(snapshot.phase, UpdatePhase::Installing) {
        body = body.child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(10.0))
                .pl(px(48.0))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(progress_line(copy.progress.unwrap_or(0.0), palette)),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .font_family("Menlo")
                        .text_size(px(10.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.muted_ink)
                        .child(
                            copy.percent_label
                                .clone()
                                .unwrap_or_else(|| "Installing…".to_string()),
                        ),
                ),
        );
    }

    if copy.primary.is_some() || copy.secondary.is_some() {
        let mut buttons = div()
            .flex()
            .flex_row()
            .items_center()
            .flex_wrap()
            .gap(px(8.0))
            .pl(px(48.0));
        if let Some((action, label)) = copy.primary.clone() {
            buttons = buttons.child(row_button(
                format!("update-card-{}", action.slug()),
                label,
                true,
                palette,
                actions,
                action,
            ));
        }
        if let Some((action, label)) = copy.secondary.clone() {
            buttons = buttons.child(row_button(
                format!("update-card-{}", action.slug()),
                label,
                false,
                palette,
                actions,
                action,
            ));
        }
        body = body.child(buttons);
    }

    let animated = if copy.celebrates {
        celebrate(
            body,
            snapshot.celebration_request,
            reduce_motion,
            "cue.update.card",
        )
    } else {
        body
    };
    div()
        .w_full()
        .px(px(16.0))
        .py(px(13.0))
        .bg(palette.card)
        .child(animated)
}

/// × in the card's top-right corner (cancels while checking/downloading, closes a result).
fn quiet_close(palette: ScribblePalette, actions: &AppActions, label: &'static str) -> Div {
    let action = if label == "Cancel" {
        UpdateCardAction::Cancel
    } else {
        UpdateCardAction::Dismiss
    };
    div().flex_shrink_0().child(
        div()
            .id("update-card-close")
            .cursor_pointer()
            .flex()
            .items_center()
            .justify_center()
            .w(px(24.0))
            .h(px(24.0))
            .rounded(px(6.0))
            .hover(move |style| style.bg(palette.paper))
            .on_click(actions.click(move |this, _window, _cx| {
                this.perform_update_action(action.clone());
            }))
            .child(icon(Icon::X, 12.0, palette.muted_ink)),
    )
}

// ---------------------------------------------------------------------------
// Menu bar popover banner
// ---------------------------------------------------------------------------

/// Compact update banner for the menu bar popover (returns `None` while `Idle`).
///
/// Content height matches [`popover_update_banner_extra_height`] minus the leading separator.
pub fn render_update_banner(
    state: &CueAppState,
    palette: ScribblePalette,
    reduce_motion: bool,
    actions: &AppActions,
) -> Option<Div> {
    let snapshot = &state.update;
    if matches!(snapshot.phase, UpdatePhase::Idle) {
        return None;
    }
    let copy = update_card_copy(snapshot);

    let primary_label: &'static str = match &snapshot.phase {
        UpdatePhase::Available { .. } => "Download & Install",
        UpdatePhase::ReadyToInstall { .. } => "Install & Restart",
        UpdatePhase::Error(_) => "Try Again",
        _ => "",
    };
    let mut row = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(6.0))
        .w_full()
        .h(px(UPDATE_BANNER_ROW_H))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .whitespace_nowrap()
                .text_ellipsis()
                .text_size(px(12.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette.ink)
                .child(copy.title.clone()),
        );
    if let Some(percent) = copy.percent_label.clone() {
        row = row.child(
            div()
                .flex_shrink_0()
                .font_family("Menlo")
                .text_size(px(10.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette.muted_ink)
                .child(percent),
        );
    }
    if let Some((action, _)) = copy.primary.clone() {
        row = row.child(chip_button(
            "popover-update-primary".to_string(),
            primary_label,
            true,
            palette,
            actions,
            action,
        ));
    }
    if matches!(
        snapshot.phase,
        UpdatePhase::Available { .. } | UpdatePhase::ReadyToInstall { .. }
    ) {
        row = row.child(quiet_button(
            "popover-update-later".to_string(),
            "Later",
            palette,
            actions,
            UpdateCardAction::Dismiss,
        ));
    }
    if copy.close.is_some() && copy.primary.is_none() {
        let cancel = matches!(
            snapshot.phase,
            UpdatePhase::Checking | UpdatePhase::Downloading { .. } | UpdatePhase::Verifying { .. }
        );
        row = row.child(quiet_button(
            "popover-update-close".to_string(),
            "×",
            palette,
            actions,
            if cancel {
                UpdateCardAction::Cancel
            } else {
                UpdateCardAction::Dismiss
            },
        ));
    }

    let mut content = div()
        .flex()
        .flex_col()
        .w_full()
        .pt(px(UPDATE_BANNER_PAD_TOP))
        .pb(px(UPDATE_BANNER_PAD_BOTTOM))
        .child(row);
    if phase_shows_progress(&snapshot.phase) {
        content = content.child(
            div()
                .w_full()
                .h(px(UPDATE_BANNER_PROGRESS_H))
                .pt(px(5.0))
                .child(progress_line(copy.progress.unwrap_or(0.0), palette)),
        );
    }
    let animated = if copy.celebrates {
        celebrate(
            content,
            snapshot.celebration_request,
            reduce_motion,
            "cue.update.banner",
        )
    } else {
        content
    };
    Some(div().w_full().child(animated))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cue_core::{AppVersion, UpdatePhase};

    fn release(tag: &str, notes: &str) -> ReleaseInfo {
        ReleaseInfo {
            version: AppVersion::parse(tag).unwrap(),
            tag_name: tag.to_string(),
            name: format!("Aere Cue {tag}"),
            notes: notes.to_string(),
            html_url: format!("https://github.com/sskarz/cue-rs/releases/tag/{tag}"),
            published_at: None,
            prerelease: tag.contains('-'),
            asset_name: format!("Cue-{tag}-macos-arm64.dmg"),
            asset_download_url: format!("https://example.test/{tag}/Cue.dmg"),
            asset_size: 1024,
            sha256sums_download_url: Some(format!("https://example.test/{tag}/SHA256SUMS.txt")),
        }
    }

    fn snapshot_with(phase: UpdatePhase) -> UpdateSnapshot {
        UpdateSnapshot {
            phase,
            auto_check_updates: true,
            last_checked_at: Some(1_700_000_000),
            user_initiated: true,
            celebration_request: 1,
            last_release: None,
        }
    }

    #[test]
    fn every_phase_maps_to_the_expected_card_copy_and_buttons() {
        let rel = release("v0.2.0", "Faster ink, calmer cards.");

        let idle = update_card_copy(&snapshot_with(UpdatePhase::Idle));
        assert!(!idle.visible);
        assert_eq!(idle.phase_id, "idle");
        assert!(idle.primary.is_none());

        let checking = update_card_copy(&snapshot_with(UpdatePhase::Checking));
        assert_eq!(checking.phase_id, "checking");
        assert_eq!(checking.title, "Looking for updates…");
        assert!(checking.working);
        assert_eq!(checking.close, Some((UpdateCardAction::Cancel, "Cancel")));
        assert!(checking.primary.is_none());
        assert!(!checking.celebrates);

        let available = update_card_copy(&snapshot_with(UpdatePhase::Available {
            release: rel.clone(),
        }));
        assert_eq!(available.phase_id, "available");
        assert_eq!(available.title, "A fresh Cue is here");
        assert_eq!(available.note, "v0.2.0 · Faster ink, calmer cards.");
        assert_eq!(
            available.primary,
            Some((UpdateCardAction::DownloadAndInstall, "Download & Install"))
        );
        assert_eq!(
            available.secondary,
            Some((UpdateCardAction::Dismiss, "Later"))
        );
        assert!(available.close.is_none());
        assert!(available.celebrates);
        assert!(available.visible);

        let downloading = update_card_copy(&snapshot_with(UpdatePhase::Downloading {
            release: rel.clone(),
            progress: Some(0.42),
        }));
        assert_eq!(downloading.phase_id, "downloading");
        assert_eq!(downloading.title, "Fetching fresh ink…");
        assert_eq!(downloading.progress, Some(0.42));
        assert_eq!(downloading.percent_label.as_deref(), Some("42 %"));
        assert!(downloading.note.contains("SHA256SUMS.txt"));
        assert_eq!(
            downloading.close,
            Some((UpdateCardAction::Cancel, "Cancel"))
        );
        assert!(downloading.primary.is_none());
        assert!(downloading.secondary.is_none());

        let starting = update_card_copy(&snapshot_with(UpdatePhase::Downloading {
            release: rel.clone(),
            progress: None,
        }));
        assert_eq!(starting.progress, Some(0.0));
        assert_eq!(starting.percent_label.as_deref(), Some("Starting…"));

        let verifying = update_card_copy(&snapshot_with(UpdatePhase::Verifying {
            release: rel.clone(),
        }));
        assert_eq!(verifying.phase_id, "verifying");
        assert_eq!(verifying.title, "Verifying the download…");
        assert_eq!(verifying.progress, Some(1.0));
        assert_eq!(verifying.percent_label.as_deref(), Some("Verifying…"));
        assert!(verifying.close.is_none());
        assert!(verifying.primary.is_none());

        let ready = update_card_copy(&snapshot_with(UpdatePhase::ReadyToInstall {
            release: rel.clone(),
            staged_path: "/tmp/Cue.dmg".into(),
        }));
        assert_eq!(ready.phase_id, "ready_to_install");
        assert_eq!(ready.title, "Ready when you are");
        assert!(ready.note.contains("v0.2.0"));
        assert_eq!(
            ready.primary,
            Some((UpdateCardAction::InstallAndRestart, "Install & Restart"))
        );
        assert_eq!(ready.secondary, Some((UpdateCardAction::Dismiss, "Later")));
        assert!(ready.celebrates);

        let installing = update_card_copy(&snapshot_with(UpdatePhase::Installing));
        assert_eq!(installing.phase_id, "installing");
        assert_eq!(installing.title, "Updating Cue…");
        assert!(installing.working);
        assert!(installing.primary.is_none() && installing.close.is_none());

        let up_to_date =
            update_card_copy(&snapshot_with(UpdatePhase::UpToDate { checked_at: 123 }));
        assert_eq!(up_to_date.phase_id, "up_to_date");
        assert_eq!(up_to_date.title, "You're up to date");
        assert!(up_to_date.note.contains(CURRENT_APP_VERSION));
        assert_eq!(up_to_date.close, Some((UpdateCardAction::Dismiss, "Close")));

        let mut failed = snapshot_with(UpdatePhase::Error(
            "Cue couldn't reach the update server. Check your connection.".to_string(),
        ));
        let error = update_card_copy(&failed);
        assert_eq!(error.phase_id, "error");
        assert_eq!(error.title, "Couldn't update");
        assert_eq!(
            error.note,
            "Cue couldn't reach the update server. Check your connection."
        );
        assert_eq!(
            error.primary,
            Some((UpdateCardAction::CheckNow, "Try Again"))
        );
        assert!(error.secondary.is_none(), "no release known yet");
        assert_eq!(error.close, Some((UpdateCardAction::Dismiss, "Close")));

        // Once a release has been seen, the error card offers its release page.
        failed.last_release = Some(rel.clone());
        let error = update_card_copy(&failed);
        assert_eq!(
            error.secondary,
            Some((
                UpdateCardAction::OpenReleasePage(rel.html_url.clone()),
                "Release Page"
            ))
        );
    }

    #[test]
    fn release_offer_line_falls_back_when_notes_are_empty() {
        let mut rel = release("v0.3.0-beta.1", "");
        assert_eq!(release_display_name(&rel), "v0.3.0-beta.1");
        assert_eq!(
            release_offer_line(&rel),
            "v0.3.0-beta.1 is ready to download."
        );
        rel.notes = "   \n\n  ".to_string();
        assert_eq!(
            release_offer_line(&rel),
            "v0.3.0-beta.1 is ready to download."
        );
        rel.notes = "# Beta 2: Snappier cards".to_string();
        assert_eq!(release_offer_line(&rel), "v0.3.0-beta.1 · Snappier cards");
    }

    #[test]
    fn first_line_of_notes_mirrors_aere_browser_plain_text_rules() {
        assert_eq!(first_line_of_notes(""), "");
        assert_eq!(first_line_of_notes("   \n\t\n"), "");
        assert_eq!(
            first_line_of_notes("\n\n**Fresh ink** for the update card\nSecond line"),
            "Fresh ink for the update card"
        );
        assert_eq!(
            first_line_of_notes("<p>Updates now arrive in <b>ink</b>.</p>\n<p>More</p>"),
            "Updates now arrive in ink."
        );
        assert_eq!(first_line_of_notes("- Fixed the thing"), "Fixed the thing");
        assert_eq!(first_line_of_notes("* Another item"), "Another item");
        assert_eq!(first_line_of_notes("• Bullet point"), "Bullet point");
        assert_eq!(first_line_of_notes("## Heading here"), "Heading here");
        assert_eq!(
            first_line_of_notes("Beta 6: Updates arrive in ink"),
            "Updates arrive in ink"
        );
        assert_eq!(
            first_line_of_notes("v1.2.3: Fixed the updater"),
            "Fixed the updater"
        );
        assert_eq!(
            first_line_of_notes("0.4.0: Stable channel"),
            "Stable channel"
        );
        assert_eq!(
            first_line_of_notes("Note: this label stays"),
            "Note: this label stays"
        );
        assert_eq!(
            first_line_of_notes("`cue update` now streams progress"),
            "Cue update now streams progress"
        );
        // Whitespace collapses to one line, only the first line is kept, and the first letter is
        // capitalised.
        assert_eq!(
            first_line_of_notes("   streams   progress\t\tto the card  \nsecond line"),
            "Streams progress to the card"
        );
        assert_eq!(
            first_line_of_notes("   streams   progress\t\tto\n the card  "),
            "Streams progress to"
        );
        // Long first lines are clipped to 110 characters ending in an ellipsis.
        let long = "a".repeat(200);
        let clipped = first_line_of_notes(&long);
        assert_eq!(clipped.chars().count(), 110);
        assert!(clipped.ends_with('…'));
        assert!(!clipped.ends_with(" …"));
    }

    #[test]
    fn popover_banner_height_matches_phase_needs() {
        let rel = release("v0.2.0", "notes");
        assert_eq!(popover_update_banner_extra_height(&UpdatePhase::Idle), 0.0);
        // separator (13) + top (4) + row (26) + bottom (2) = 45 for text-only phases.
        for phase in [
            UpdatePhase::Checking,
            UpdatePhase::Available {
                release: rel.clone(),
            },
            UpdatePhase::ReadyToInstall {
                release: rel.clone(),
                staged_path: "/tmp/Cue.dmg".into(),
            },
            UpdatePhase::Installing,
            UpdatePhase::UpToDate { checked_at: 1 },
            UpdatePhase::Error("offline".to_string()),
        ] {
            assert!(!phase_shows_progress(&phase));
            assert_eq!(
                popover_update_banner_extra_height(&phase),
                45.0,
                "{phase:?}"
            );
        }
        // Downloading and verifying add the 9 pt progress line.
        assert_eq!(
            popover_update_banner_extra_height(&UpdatePhase::Downloading {
                release: rel.clone(),
                progress: Some(0.5),
            }),
            54.0
        );
        assert!(phase_shows_progress(&UpdatePhase::Downloading {
            release: rel.clone(),
            progress: None,
        }));
        assert_eq!(
            popover_update_banner_extra_height(&UpdatePhase::Verifying { release: rel }),
            54.0
        );
        assert!(phase_shows_progress(&UpdatePhase::Verifying {
            release: release("v0.2.0", "")
        }));
        assert!(!phase_shows_progress(&UpdatePhase::Available {
            release: release("v0.2.0", "")
        }));
    }

    #[test]
    fn action_slugs_are_unique_per_action_kind() {
        let actions = [
            UpdateCardAction::CheckNow,
            UpdateCardAction::DownloadAndInstall,
            UpdateCardAction::InstallAndRestart,
            UpdateCardAction::Dismiss,
            UpdateCardAction::Cancel,
            UpdateCardAction::OpenReleasePage("https://example.test".to_string()),
        ];
        let slugs: Vec<&str> = actions.iter().map(UpdateCardAction::slug).collect();
        assert_eq!(
            slugs,
            vec![
                "check", "download", "install", "dismiss", "cancel", "release"
            ]
        );
    }

    #[test]
    fn unsafe_release_urls_are_rejected_and_hidden_from_error_card() {
        assert!(is_safe_release_url(
            "https://github.com/sskarz/cue-rs/releases/tag/v0.6.0"
        ));
        for bad in [
            "",
            "http://example.test/release",
            "file:///System/Applications/Calculator.app",
            "javascript:alert(1)",
            "smb://evil.example/share",
            "https://github.com/tag\n--flag",
            "https://user:pass@github.com/tag",
            "https://",
            "-a https://github.com/tag",
        ] {
            assert!(!is_safe_release_url(bad), "expected rejection for {bad:?}");
        }

        let mut bad_release = release("v0.9.0", "Notes");
        bad_release.html_url = "file:///Applications/Calculator.app".to_string();
        let snapshot = UpdateSnapshot {
            phase: UpdatePhase::Error("checksum mismatch".to_string()),
            last_release: Some(bad_release),
            ..UpdateSnapshot::default()
        };
        let copy = update_card_copy(&snapshot);
        assert!(
            copy.secondary.is_none(),
            "unsafe html_url must not be exposed as Release Page button"
        );
    }
}
