//! **SafetyGate Confirm Card** component.
//!
//! Displays an evaluated [`cue_core::SafetyRisk`] with:
//! - Unmistakable red **"Absolute Checkout Safeguard"** shield banner when
//!   `risk.is_absolute_checkout_safeguard` is `true`
//! - Hard-block refusal banner when `risk.hard_blocked` is `true`
//! - Risk summary, preview, control badge, and Allow / Deny buttons
//! - Interactive demo launcher to test-fire both normal risky actions and Stripe checkout

use cue_core::{CuePose, SafetyRisk};
use gpui::{
    Context, Div, FontWeight, InteractiveElement, ParentElement, StatefulInteractiveElement,
    Styled, div, prelude::FluentBuilder, px,
};

use crate::ScribbleApp;
use crate::app_state::DemoAction;
use crate::mascot::render_cue_mascot;
use crate::theme::{ScribblePalette, ScribbleType};

/// Renders the SafetyGate Confirm Card view (active risk card or empty-state test launcher).
pub fn render_confirm_card_view(app: &ScribbleApp, cx: &mut Context<ScribbleApp>) -> Div {
    let palette = ScribblePalette::for_mode(app.state.settings.theme);

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .w_full()
        .child(match app.state.pending_guard.as_ref() {
            Some(pending) => render_active_confirm_card(&pending.risk, app, palette, cx),
            None => render_empty_confirm_state(app, palette, cx),
        })
        .child(render_confirm_demo_bar(app, palette, cx))
}

fn render_active_confirm_card(
    risk: &SafetyRisk,
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let is_checkout = risk.is_absolute_checkout_safeguard;
    let is_hard_block = risk.hard_blocked;
    let mascot_pose = if is_hard_block {
        CuePose::Error
    } else {
        CuePose::Confirming
    };
    let live_dangerously = app.state.settings.live_dangerously;

    div()
        .flex()
        .flex_col()
        .gap(px(14.0))
        .p(px(18.0))
        .rounded(ScribbleType::RADIUS_CARD)
        .bg(palette.card)
        .border_2()
        .border_color(if is_checkout || is_hard_block {
            palette.vermilion
        } else {
            palette.border
        })
        .shadow(palette.hard_shadow(4.0))
        // Unmistakable red Absolute Checkout Safeguard banner
        .when(is_checkout, |this| {
            this.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .px(px(14.0))
                    .py(px(10.0))
                    .rounded(ScribbleType::RADIUS_CONTROL)
                    .bg(palette.vermilion)
                    .text_color(palette.on_accent)
                    .border_2()
                    .border_color(palette.border)
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_w_0()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .text_size(ScribbleType::HEADING)
                                    .font_weight(FontWeight::BOLD)
                                    .child("🛡 ABSOLUTE CHECKOUT SAFEGUARD"),
                            )
                            .child(
                                div()
                                    .text_size(ScribbleType::CAPTION)
                                    .child(if live_dangerously {
                                        "Live Dangerously is ON, but checkout, payment & financial actions ALWAYS require your explicit OK."
                                    } else {
                                        "Checkout, payment, billing & financial actions can never be bypassed or auto-allowed."
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .px(px(8.0))
                            .py(px(4.0))
                            .rounded(ScribbleType::RADIUS_BADGE)
                            .bg(palette.card)
                            .text_color(palette.vermilion)
                            .text_size(ScribbleType::MICRO)
                            .font_weight(FontWeight::BOLD)
                            .child("LOCKED ON"),
                    ),
            )
        })
        // Hard-block refusal banner
        .when(is_hard_block, |this| {
            this.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .px(px(14.0))
                    .py(px(10.0))
                    .rounded(ScribbleType::RADIUS_CONTROL)
                    .bg(palette.vermilion)
                    .text_color(palette.on_accent)
                    .border_2()
                    .border_color(palette.border)
                    .child(
                        div()
                            .text_size(ScribbleType::HEADING)
                            .font_weight(FontWeight::BOLD)
                            .child("⛔ HARD-BLOCKED BY SAFETYGATE"),
                    )
                    .child(
                        div()
                            .text_size(ScribbleType::CAPTION)
                            .child("This action is strictly forbidden and cannot be allowed."),
                    ),
            )
        })
        // Main card body: Cue mascot + risk metadata
        .child(
            div()
                .flex()
                .flex_row()
                .items_start()
                .gap(px(16.0))
                .child(render_cue_mascot(mascot_pose, palette))
                .child(
                    div()
                        .flex_1()
                        .flex()
                        .flex_col()
                        .gap(px(8.0))
                        .child(
                            div()
                                .text_size(ScribbleType::TITLE)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child(risk.summary.clone()),
                        )
                        .child(
                            div()
                                .text_size(ScribbleType::BODY)
                                .text_color(palette.muted_ink)
                                .child(risk.reason.clone()),
                        )
                        // Action preview box
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(4.0))
                                .p(px(10.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(palette.surface_muted)
                                .border_1()
                                .border_color(palette.subtle_border)
                                .child(
                                    div()
                                        .text_size(ScribbleType::MICRO)
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(palette.muted_ink)
                                        .child("ACTION PREVIEW"),
                                )
                                .child(
                                    div()
                                        .text_size(ScribbleType::BODY)
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(palette.ink)
                                        .child(risk.preview.clone()),
                                )
                                .when_some(risk.control.as_ref(), |this, control| {
                                    this.child(
                                        div()
                                            .text_size(ScribbleType::MICRO)
                                            .text_color(palette.vermilion)
                                            .font_weight(FontWeight::BOLD)
                                            .child(format!("Target control: \"{control}\"")),
                                    )
                                }),
                        ),
                ),
        )
        // Action buttons: Deny + Allow (Allow hidden for hard blocks)
        .child(
            div()
                .flex()
                .flex_row()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(10.0))
                .pt(px(4.0))
                .child(
                    div()
                        .text_size(ScribbleType::MICRO)
                        .text_color(palette.muted_ink)
                        .child(if is_checkout {
                            "Always-Allow disabled · Auto-proceed disabled"
                        } else if is_hard_block {
                            "Hard blocks require dismissal"
                        } else {
                            "Press Esc to deny immediately"
                        }),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(10.0))
                        .child(
                            div()
                                .id("confirm-deny-btn")
                                .cursor_pointer()
                                .px(px(16.0))
                                .py(px(8.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(palette.card)
                                .text_color(palette.ink)
                                .border_2()
                                .border_color(palette.border)
                                .shadow(palette.hard_shadow(2.0))
                                .text_size(ScribbleType::BODY)
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.deny_pending();
                                    cx.notify();
                                }))
                                .child(if is_hard_block { "Dismiss" } else { "Deny" }),
                        )
                        .when(!is_hard_block, |this| {
                            this.child(
                                div()
                                    .id("confirm-allow-btn")
                                    .cursor_pointer()
                                    .px(px(16.0))
                                    .py(px(8.0))
                                    .rounded(ScribbleType::RADIUS_CONTROL)
                                    .bg(if is_checkout {
                                        palette.vermilion
                                    } else {
                                        palette.emerald
                                    })
                                    .text_color(palette.on_accent)
                                    .border_2()
                                    .border_color(palette.border)
                                    .shadow(palette.hard_shadow(2.0))
                                    .text_size(ScribbleType::BODY)
                                    .font_weight(FontWeight::BOLD)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.allow_pending();
                                        cx.notify();
                                    }))
                                    .child(if is_checkout {
                                        "Allow Checkout Action"
                                    } else {
                                        "Allow Once"
                                    }),
                            )
                        }),
                ),
        )
}

fn render_empty_confirm_state(
    app: &ScribbleApp,
    palette: ScribblePalette,
    _cx: &mut Context<ScribbleApp>,
) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(16.0))
        .p(px(18.0))
        .rounded(ScribbleType::RADIUS_CARD)
        .bg(palette.card)
        .border_2()
        .border_color(palette.border)
        .shadow(palette.hard_shadow(3.0))
        .child(render_cue_mascot(app.state.settings.pose, palette))
        .child(
            div()
                .flex_1()
                .flex()
                .flex_col()
                .gap(px(6.0))
                .child(
                    div()
                        .text_size(ScribbleType::TITLE)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .child("No confirmation pending"),
                )
                .child(
                    div()
                        .text_size(ScribbleType::BODY)
                        .text_color(palette.muted_ink)
                        .child(
                            "Use the test buttons below to fire a real cue_core::SafetyGate evaluation. Toggle \"I like to live dangerously\" to watch normal risky actions bypass while Stripe checkout remains guarded.",
                        ),
                )
                .when_some(app.state.last_decision_summary.as_ref(), |this, summary| {
                    this.child(
                        div()
                            .mt(px(4.0))
                            .px(px(10.0))
                            .py(px(6.0))
                            .rounded(ScribbleType::RADIUS_CONTROL)
                            .bg(palette.emerald_soft)
                            .border_1()
                            .border_color(palette.emerald)
                            .text_size(ScribbleType::CAPTION)
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(palette.emerald)
                            .child(summary.clone()),
                    )
                }),
        )
}

fn render_confirm_demo_bar(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let live_dangerously = app.state.settings.live_dangerously;

    div()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .p(px(14.0))
        .rounded(ScribbleType::RADIUS_CARD)
        .bg(palette.surface_muted)
        .border_2()
        .border_color(palette.subtle_border)
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .child("TEST-FIRE SAFETYGATE SCENARIOS"),
                )
                .child(
                    div()
                        .id("confirm-toggle-live-dangerously")
                        .cursor_pointer()
                        .px(px(10.0))
                        .py(px(4.0))
                        .rounded(ScribbleType::RADIUS_PILL)
                        .bg(if live_dangerously {
                            palette.vermilion
                        } else {
                            palette.card
                        })
                        .text_color(if live_dangerously {
                            palette.on_accent
                        } else {
                            palette.ink
                        })
                        .border_2()
                        .border_color(palette.border)
                        .text_size(ScribbleType::MICRO)
                        .font_weight(FontWeight::BOLD)
                        .on_click(cx.listener(|this, _, _, cx| {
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
                    .id(gpui::SharedString::from(format!(
                        "confirm-fire-{}",
                        action.label()
                    )))
                    .cursor_pointer()
                    .px(px(11.0))
                    .py(px(6.0))
                    .rounded(ScribbleType::RADIUS_CONTROL)
                    .bg(if is_checkout {
                        palette.vermilion_soft
                    } else {
                        palette.card
                    })
                    .border_2()
                    .border_color(if is_checkout {
                        palette.vermilion
                    } else {
                        palette.border
                    })
                    .text_size(ScribbleType::CAPTION)
                    .font_weight(FontWeight::BOLD)
                    .text_color(if is_checkout {
                        palette.vermilion
                    } else {
                        palette.ink
                    })
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.trigger_demo_action(action, true);
                        cx.notify();
                    }))
                    .child(action.short_label())
            }),
        ))
}
