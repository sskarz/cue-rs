//! Expressive, mouthless Aere Cue vertical index-card mascot rendered natively in GPUI
//! across all 8 canonical [`CuePose`] states.
//!
//! Visual invariants:
//! - Tall vertical rounded index card (~5:6 portrait ratio) with bold ink outline and hard offset shadow.
//! - Subtle corner ear/tab accent and vermilion top index-card rule.
//! - State-specific eye expressions with paper highlight (NO mouth, NO feet).
//! - Status tint and pose-specific Scribble prop (`)))`, `••☁`, `⚡`, `OK?`, `✓`, `?`, `z z`).

use cue_core::CuePose;
use gpui::{Div, FontWeight, ParentElement, Styled, div, prelude::FluentBuilder, px};

use crate::theme::ScribblePalette;

/// Sizing preset for rendering Cue in either the compact HUD pill or expanded cards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MascotSize {
    Compact,
    Standard,
}

/// Renders the standard-sized vertical Cue index-card mascot for the requested [`CuePose`].
pub fn render_cue_mascot(pose: CuePose, palette: ScribblePalette) -> Div {
    render_cue_mascot_sized(pose, palette, MascotSize::Standard)
}

/// Renders Cue at the requested [`MascotSize`].
pub fn render_cue_mascot_sized(pose: CuePose, palette: ScribblePalette, size: MascotSize) -> Div {
    let status_tint = palette.pose_tint(pose);

    match size {
        MascotSize::Compact => render_compact_mascot(pose, palette, status_tint),
        MascotSize::Standard => render_standard_mascot(pose, palette, status_tint),
    }
}

fn render_compact_mascot(pose: CuePose, palette: ScribblePalette, status_tint: gpui::Hsla) -> Div {
    div()
        .relative()
        .flex()
        .items_center()
        .justify_center()
        .w(px(36.0))
        .h(px(40.0))
        .child(
            div()
                .relative()
                .flex()
                .flex_col()
                .w(px(30.0))
                .h(px(36.0))
                .rounded(px(7.0))
                .bg(palette.card)
                .border_2()
                .border_color(palette.border)
                .shadow(palette.hard_shadow(2.0))
                .overflow_hidden()
                // Corner ear/tab accent
                .child(
                    div()
                        .absolute()
                        .top(px(0.0))
                        .right(px(0.0))
                        .w(px(7.0))
                        .h(px(7.0))
                        .bg(palette.pose_soft_bg(pose))
                        .border_l_1()
                        .border_b_1()
                        .border_color(palette.subtle_border),
                )
                .child(div().h(px(6.0)).w_full())
                .child(div().h(px(2.0)).w_full().bg(palette.vermilion))
                .child(
                    div()
                        .flex_1()
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(render_compact_eyes(pose, palette)),
                ),
        )
        // Live status indicator dot on bottom-right corner
        .child(
            div()
                .absolute()
                .bottom(px(1.0))
                .right(px(1.0))
                .w(px(9.0))
                .h(px(9.0))
                .rounded(px(5.0))
                .bg(status_tint)
                .border_2()
                .border_color(palette.card),
        )
}

fn render_standard_mascot(pose: CuePose, palette: ScribblePalette, status_tint: gpui::Hsla) -> Div {
    let eyes = render_eyes(pose, palette);
    let badge = render_pose_prop(pose, palette, status_tint);

    div()
        .relative()
        .flex()
        .items_center()
        .justify_center()
        .w(px(110.0))
        .h(px(120.0))
        // Floating vertical index card (5:6 tall portrait, NO feet, NO mouth)
        .child(
            div()
                .relative()
                .flex()
                .flex_col()
                .w(px(82.0))
                .h(px(98.0))
                .rounded(px(14.0))
                .bg(palette.card)
                .border_2()
                .border_color(palette.border)
                .shadow(palette.hard_shadow(4.0))
                .overflow_hidden()
                // Subtle index-card dog-ear / ear tab accent in top-right
                .child(
                    div()
                        .absolute()
                        .top(px(0.0))
                        .right(px(0.0))
                        .w(px(15.0))
                        .h(px(15.0))
                        .bg(palette.pose_soft_bg(pose))
                        .border_l_1()
                        .border_b_1()
                        .border_color(palette.subtle_border),
                )
                // Top margin above vermilion index-card rule
                .child(
                    div()
                        .h(px(17.0))
                        .w_full()
                        .flex()
                        .items_center()
                        .pl(px(9.0))
                        .child(
                            // Small state-tinted status dot on the header strip
                            div().w(px(6.0)).h(px(6.0)).rounded(px(3.0)).bg(status_tint),
                        ),
                )
                // Bold vermilion top index-card rule
                .child(div().h(px(3.0)).w_full().bg(palette.vermilion))
                // Ruled paper area + expressive eyes (no mouth)
                .child(
                    div()
                        .relative()
                        .flex_1()
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .px(px(10.0))
                        // Subtle ruled index-card lines
                        .child(
                            div()
                                .absolute()
                                .top(px(22.0))
                                .left(px(0.0))
                                .right(px(0.0))
                                .h(px(1.0))
                                .bg(palette.subtle_border),
                        )
                        .child(
                            div()
                                .absolute()
                                .top(px(46.0))
                                .left(px(0.0))
                                .right(px(0.0))
                                .h(px(1.0))
                                .bg(palette.subtle_border),
                        )
                        .child(eyes),
                ),
        )
        // Pose-specific Scribble prop
        .when_some(badge, |this, prop| this.child(prop))
}

fn render_compact_eyes(pose: CuePose, palette: ScribblePalette) -> Div {
    match pose {
        CuePose::Done => div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(3.0))
            .text_color(palette.ink)
            .text_xs()
            .font_weight(FontWeight::BOLD)
            .child("^")
            .child("^"),
        CuePose::Paused => div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(4.0))
            .child(div().w(px(6.0)).h(px(2.0)).rounded(px(1.0)).bg(palette.ink))
            .child(div().w(px(6.0)).h(px(2.0)).rounded(px(1.0)).bg(palette.ink)),
        CuePose::Error => div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(4.0))
            .child(
                div()
                    .w(px(6.0))
                    .h(px(7.0))
                    .rounded(px(3.0))
                    .bg(palette.vermilion),
            )
            .child(
                div()
                    .w(px(6.0))
                    .h(px(10.0))
                    .rounded(px(3.0))
                    .bg(palette.ink),
            ),
        _ => {
            let eye_h = match pose {
                CuePose::Confirming | CuePose::Listening => 11.0,
                _ => 9.0,
            };
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(4.0))
                .child(
                    div()
                        .w(px(6.0))
                        .h(px(eye_h))
                        .rounded(px(3.0))
                        .bg(palette.ink),
                )
                .child(
                    div()
                        .w(px(6.0))
                        .h(px(eye_h))
                        .rounded(px(3.0))
                        .bg(palette.ink),
                )
        }
    }
}

fn render_eyes(pose: CuePose, palette: ScribblePalette) -> Div {
    match pose {
        // Happy `^ ^` eyes for Done
        CuePose::Done => div()
            .flex()
            .flex_row()
            .items_center()
            .justify_center()
            .gap(px(12.0))
            .text_color(palette.ink)
            .text_xl()
            .font_weight(FontWeight::BOLD)
            .child("^")
            .child("^"),

        // Closed peaceful eyes strictly for Paused (dormant)
        CuePose::Paused => div()
            .flex()
            .flex_row()
            .items_center()
            .justify_center()
            .gap(px(10.0))
            .child(
                div()
                    .w(px(16.0))
                    .h(px(3.0))
                    .rounded(px(2.0))
                    .bg(palette.ink),
            )
            .child(
                div()
                    .w(px(16.0))
                    .h(px(3.0))
                    .rounded(px(2.0))
                    .bg(palette.ink),
            ),

        // Confused asymmetric eyes for Error
        CuePose::Error => {
            let left_eye = div()
                .relative()
                .w(px(17.0))
                .h(px(20.0))
                .rounded(px(8.5))
                .bg(palette.ink)
                .child(
                    div()
                        .absolute()
                        .top(px(5.0))
                        .left(px(4.0))
                        .w(px(6.5))
                        .h(px(6.5))
                        .rounded(px(3.5))
                        .bg(palette.card),
                );
            let right_eye = div()
                .relative()
                .w(px(18.0))
                .h(px(27.0))
                .rounded(px(9.0))
                .bg(palette.ink)
                .child(
                    div()
                        .absolute()
                        .top(px(4.0))
                        .left(px(5.0))
                        .w(px(7.5))
                        .h(px(7.5))
                        .rounded(px(4.0))
                        .bg(palette.card),
                );

            div()
                .flex()
                .flex_row()
                .items_end()
                .justify_center()
                .gap(px(10.0))
                .child(left_eye)
                .child(right_eye)
        }

        // Canonical vertical oval eyes with ONE large crisp paper highlight
        _ => {
            let (hl_top, hl_left, eye_h) = match pose {
                CuePose::Resting => (4.0, 4.0, 26.0),
                CuePose::Listening => (3.0, 5.0, 28.0),
                CuePose::Thinking => (2.0, 8.0, 25.0),
                CuePose::Acting => (4.0, 8.0, 27.0),
                CuePose::Confirming => (3.0, 4.0, 30.0),
                CuePose::Done | CuePose::Paused | CuePose::Error => unreachable!(),
            };

            let make_eye = || {
                div()
                    .relative()
                    .w(px(18.0))
                    .h(px(eye_h))
                    .rounded(px(9.0))
                    .bg(palette.ink)
                    // Single crisp paper circle highlight (canonical — NO second sparkle)
                    .child(
                        div()
                            .absolute()
                            .top(px(hl_top))
                            .left(px(hl_left))
                            .w(px(7.5))
                            .h(px(7.5))
                            .rounded(px(4.0))
                            .bg(palette.card),
                    )
            };

            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_center()
                .gap(px(10.0))
                .child(make_eye())
                .child(make_eye())
        }
    }
}

fn render_pose_prop(
    pose: CuePose,
    palette: ScribblePalette,
    status_tint: gpui::Hsla,
) -> Option<Div> {
    let pill = |label: &'static str, filled: bool| {
        div()
            .absolute()
            .top(px(2.0))
            .right(px(0.0))
            .px(px(6.0))
            .py(px(2.0))
            .rounded(px(8.0))
            .bg(if filled { status_tint } else { palette.card })
            .border_2()
            .border_color(palette.border)
            .text_xs()
            .font_weight(FontWeight::BOLD)
            .text_color(if filled {
                palette.on_accent
            } else {
                palette.ink
            })
            .child(label)
    };

    match pose {
        CuePose::Resting => None,
        CuePose::Listening => Some(pill(")))", false)),
        CuePose::Thinking => Some(pill("••☁", false)),
        CuePose::Acting => Some(pill("⚡", true)),
        CuePose::Confirming => Some(pill("OK?", true)),
        CuePose::Done => Some(
            // Small emerald/vermilion checkmark tucked near Cue's cheek
            div()
                .absolute()
                .bottom(px(14.0))
                .right(px(4.0))
                .px(px(6.0))
                .py(px(1.0))
                .rounded(px(6.0))
                .bg(palette.emerald)
                .border_2()
                .border_color(palette.border)
                .text_xs()
                .font_weight(FontWeight::BOLD)
                .text_color(palette.on_accent)
                .child("✓"),
        ),
        CuePose::Error => Some(pill("?", true)),
        CuePose::Paused => Some(pill("z z", false)),
    }
}
