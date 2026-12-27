//! Canonical Aere Cue vertical index-card mascot rendered natively in GPUI across all 8 poses.
//!
//! Visual invariants:
//! - Tall vertical rounded index card (~5:6 portrait ratio) with bold ink outline and hard offset shadow.
//! - Bold cursor-red top rule (`#C92A2A` / `#FF6B6B`).
//! - Option 1 eyes: expressive vertical ink ovals with ONE large crisp paper highlight (no second sparkle).
//! - NO MOUTH and NO FEET — all emotion comes from eyes and Scribble props.

use cue_core::CuePose;
use gpui::{Div, FontWeight, ParentElement, Styled, div, prelude::FluentBuilder, px};

use crate::theme::ScribblePalette;

/// Renders the vertical Cue index-card mascot for the requested [`CuePose`].
pub fn render_cue_mascot(pose: CuePose, palette: ScribblePalette) -> Div {
    let eyes = render_eyes(pose, palette);
    let badge = render_pose_prop(pose, palette);

    div()
        .relative()
        .flex()
        .items_center()
        .justify_center()
        .w(px(108.0))
        .h(px(122.0))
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
                .border_color(palette.ink)
                .shadow(palette.hard_shadow(4.0))
                .overflow_hidden()
                // Top margin above red index-card rule
                .child(div().h(px(18.0)).w_full())
                // Bold red top rule
                .child(div().h(px(3.0)).w_full().bg(palette.accent))
                // Subtle index-card paper rules + eyes area
                .child(
                    div()
                        .flex_1()
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .px(px(10.0))
                        .child(eyes),
                ),
        )
        // Pose-specific Scribble prop (thought cloud, sound arcs, red check, `?`, `z z`, etc.)
        .when_some(badge, |this, prop| this.child(prop))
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
            .child(div().w(px(16.0)).h(px(3.0)).rounded(px(2.0)).bg(palette.ink))
            .child(div().w(px(16.0)).h(px(3.0)).rounded(px(2.0)).bg(palette.ink)),

        // Option 1 canonical vertical oval eyes with ONE large crisp paper highlight
        _ => {
            let (hl_top, hl_left, eye_h) = match pose {
                CuePose::Resting => (4.0, 4.0, 26.0),
                CuePose::Listening => (3.0, 5.0, 28.0),
                CuePose::Thinking => (2.0, 7.0, 26.0),
                CuePose::Acting => (4.0, 8.0, 27.0),
                CuePose::Confirming => (3.0, 4.0, 29.0),
                CuePose::Error => (6.0, 3.0, 24.0),
                CuePose::Done | CuePose::Paused => unreachable!(),
            };

            let make_eye = || {
                div()
                    .relative()
                    .w(px(18.0))
                    .h(px(eye_h))
                    .rounded(px(9.0))
                    .bg(palette.ink)
                    // Single crisp paper circle highlight (Option 1 canonical — NO second sparkle)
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

fn render_pose_prop(pose: CuePose, palette: ScribblePalette) -> Option<Div> {
    let pill = |label: &'static str, bg_accent: bool| {
        div()
            .absolute()
            .top(px(2.0))
            .right(px(0.0))
            .px(px(6.0))
            .py(px(2.0))
            .rounded(px(8.0))
            .bg(if bg_accent {
                palette.accent
            } else {
                palette.card
            })
            .border_2()
            .border_color(palette.ink)
            .text_xs()
            .font_weight(FontWeight::BOLD)
            .text_color(if bg_accent {
                palette.on_ink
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
            // Small red checkmark tucked near Cue's cheek (never covering his face)
            div()
                .absolute()
                .bottom(px(16.0))
                .right(px(6.0))
                .px(px(5.0))
                .py(px(1.0))
                .rounded(px(6.0))
                .bg(palette.accent)
                .border_2()
                .border_color(palette.ink)
                .text_xs()
                .font_weight(FontWeight::BOLD)
                .text_color(palette.on_ink)
                .child("✓"),
        ),
        CuePose::Error => Some(pill("?", true)),
        CuePose::Paused => Some(pill("z z", false)),
    }
}
