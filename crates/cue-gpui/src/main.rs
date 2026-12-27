//! `cue-gpui`: Cross-platform Aere Cue Scribble HUD powered by Zed's GPUI.
//!
//! Phase 1 interactive prototype showcasing:
//! - Warm Paper (`#FAF8F5`) / Chalk on Slate (`#1C1B19`) Scribble theme switcher
//! - Canonical vertical index-card Cue mascot across all 8 poses
//! - Live **"I like to live dangerously"** toggle with the unbypassable Checkout Safeguard badge
//! - Interactive `SafetyGate` preview demonstrating routine bypass vs. absolute checkout protection

mod mascot;
mod theme;

use cue_core::{
    ActionKind, ActionStep, AppSettings, CuePose, SafetyDecision, SafetyGate,
    SafetyOutboundContext,
};
use gpui::{
    App, Application, Bounds, Context, FontWeight, InteractiveElement, IntoElement, ParentElement,
    Render, SharedString, StatefulInteractiveElement, Styled, Window, WindowBounds, WindowOptions,
    div, prelude::*, px, size,
};

use crate::mascot::render_cue_mascot;
use crate::theme::ScribblePalette;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreviewScenario {
    RoutineShell,
    StripeCheckout,
    PayButton,
    KeychainHardBlock,
}

impl PreviewScenario {
    const ALL: [Self; 4] = [
        Self::RoutineShell,
        Self::StripeCheckout,
        Self::PayButton,
        Self::KeychainHardBlock,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::RoutineShell => "Run `ls -la`",
            Self::StripeCheckout => "Open Stripe Checkout",
            Self::PayButton => "Click \"Pay $49.99\"",
            Self::KeychainHardBlock => "Read Keychain (Hard Block)",
        }
    }

    fn evaluate(self, settings: &AppSettings) -> SafetyDecision {
        match self {
            Self::RoutineShell => {
                let step = ActionStep::new(ActionKind::RunShell, "ls -la");
                SafetyGate::evaluate_decision(&step, &SafetyOutboundContext::default(), settings)
            }
            Self::StripeCheckout => {
                let step = ActionStep::new(
                    ActionKind::OpenUrl,
                    "https://checkout.stripe.com/c/pay/cs_live_demo",
                );
                SafetyGate::evaluate_decision(&step, &SafetyOutboundContext::default(), settings)
            }
            Self::PayButton => {
                let step = ActionStep::new(ActionKind::Click, "Pay $49.99");
                let ctx = SafetyOutboundContext {
                    window_title: "Order Summary — Checkout".into(),
                    ..Default::default()
                };
                SafetyGate::evaluate_decision(&step, &ctx, settings)
            }
            Self::KeychainHardBlock => {
                let step = ActionStep::new(
                    ActionKind::RunShell,
                    "security find-generic-password -ga wifi",
                );
                SafetyGate::evaluate_decision(&step, &SafetyOutboundContext::default(), settings)
            }
        }
    }
}

struct ScribbleHud {
    settings: AppSettings,
    scenario: PreviewScenario,
}

impl ScribbleHud {
    fn new(_cx: &mut Context<Self>) -> Self {
        Self {
            settings: AppSettings::default(),
            scenario: PreviewScenario::PayButton,
        }
    }

    fn decision_summary(&self) -> (SharedString, SharedString, bool) {
        match self.scenario.evaluate(&self.settings) {
            SafetyDecision::Allow => (
                "ALLOWED".into(),
                "Proceeds automatically without interrupting you.".into(),
                false,
            ),
            SafetyDecision::RequireConfirmation(risk) if risk.is_absolute_checkout_safeguard => (
                "CHECKOUT SAFEGUARD (LOCKED)".into(),
                format!("{} — Always requires your explicit OK.", risk.summary).into(),
                true,
            ),
            SafetyDecision::RequireConfirmation(risk) => (
                "CONFIRMATION REQUIRED".into(),
                risk.summary.into(),
                false,
            ),
            SafetyDecision::HardBlock(risk) => (
                "HARD BLOCKED".into(),
                risk.refusal().into(),
                true,
            ),
        }
    }
}

impl Render for ScribbleHud {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let palette = ScribblePalette::for_mode(self.settings.theme);
        let (verdict_badge, verdict_detail, is_locked) = self.decision_summary();
        let live_dangerously = self.settings.live_dangerously;
        let current_pose = self.settings.pose;

        div()
            .size_full()
            .flex()
            .flex_col()
            .gap(px(16.0))
            .p(px(22.0))
            .bg(palette.paper)
            .text_color(palette.ink)
            // Top bar: brand + platform badge + theme switcher
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .text_lg()
                                    .font_weight(FontWeight::BOLD)
                                    .child("Aere Cue · Scribble HUD (GPUI)"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(palette.ink_secondary)
                                    .child(format!(
                                        "Shared cue-core + GPUI · Target OS: {}",
                                        cue_platform::current_os_name()
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .id("theme-toggle")
                            .cursor_pointer()
                            .px(px(12.0))
                            .py(px(6.0))
                            .rounded(px(8.0))
                            .bg(palette.card)
                            .border_2()
                            .border_color(palette.ink)
                            .shadow(palette.hard_shadow(2.0))
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings.theme = this.settings.theme.toggle();
                                cx.notify();
                            }))
                            .child(format!("Theme: {}", self.settings.theme.label())),
                    ),
            )
            // Main Scribble HUD card: Cue mascot + live status
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(18.0))
                    .p(px(16.0))
                    .rounded(px(14.0))
                    .bg(palette.card)
                    .border_2()
                    .border_color(palette.ink)
                    .shadow(palette.hard_shadow(4.0))
                    .child(render_cue_mascot(current_pose, palette))
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(palette.accent)
                                    .child(format!("POSE · {}", current_pose.label().to_uppercase())),
                            )
                            .child(
                                div()
                                    .text_lg()
                                    .font_weight(FontWeight::BOLD)
                                    .child(current_pose.status_line()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(palette.ink_secondary)
                                    .child("Canonical vertical index-card Cue · Option 1 eyes · No mouth · No feet"),
                            ),
                    ),
            )
            // 8-pose interactive switcher
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(palette.ink_secondary)
                            .child("MASCOT POSE PREVIEW (ALL 8 CANONICAL STATES)"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .gap(px(8.0))
                            .children(CuePose::ALL.into_iter().map(|pose| {
                                let selected = pose == current_pose;
                                div()
                                    .id(SharedString::from(format!("pose-{}", pose.label())))
                                    .cursor_pointer()
                                    .px(px(10.0))
                                    .py(px(6.0))
                                    .rounded(px(8.0))
                                    .bg(if selected { palette.ink } else { palette.card })
                                    .text_color(if selected {
                                        palette.on_ink
                                    } else {
                                        palette.ink
                                    })
                                    .border_2()
                                    .border_color(palette.ink)
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.settings.pose = pose;
                                        cx.notify();
                                    }))
                                    .child(pose.label())
                            })),
                    ),
            )
            // Live "I like to live dangerously" toggle + Absolute Checkout Safeguard badge
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .p(px(14.0))
                    .rounded(px(12.0))
                    .bg(palette.card)
                    .border_2()
                    .border_color(palette.ink)
                    .shadow(palette.hard_shadow(3.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(12.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(2.0))
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::BOLD)
                                            .child("I like to live dangerously"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(palette.ink_secondary)
                                            .child("Bypasses routine confirmations. Checkout & payment protection stays locked ON."),
                                    ),
                            )
                            .child(
                                div()
                                    .id("live-dangerously-toggle")
                                    .cursor_pointer()
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded(px(8.0))
                                    .bg(if live_dangerously {
                                        palette.accent
                                    } else {
                                        palette.paper
                                    })
                                    .text_color(if live_dangerously {
                                        palette.on_ink
                                    } else {
                                        palette.ink
                                    })
                                    .border_2()
                                    .border_color(palette.ink)
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.settings.live_dangerously =
                                            !this.settings.live_dangerously;
                                        cx.notify();
                                    }))
                                    .child(if live_dangerously { "ON" } else { "OFF" }),
                            ),
                    )
                    // Unbypassable Checkout Safeguard badge
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(8.0))
                            .px(px(10.0))
                            .py(px(6.0))
                            .rounded(px(8.0))
                            .bg(palette.paper)
                            .border_2()
                            .border_color(palette.accent)
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(palette.accent)
                                    .child("ABSOLUTE SAFEGUARD ACTIVE:"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(palette.ink)
                                    .child("Checkout, payment, billing & financial actions ALWAYS confirm."),
                            ),
                    ),
            )
            // Interactive SafetyGate scenario preview
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(palette.ink_secondary)
                            .child("SAFETYGATE LIVE EVALUATION"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .gap(px(8.0))
                            .children(PreviewScenario::ALL.into_iter().map(|scenario| {
                                let selected = scenario == self.scenario;
                                div()
                                    .id(SharedString::from(format!("scenario-{}", scenario.label())))
                                    .cursor_pointer()
                                    .px(px(10.0))
                                    .py(px(5.0))
                                    .rounded(px(8.0))
                                    .bg(if selected { palette.ink } else { palette.card })
                                    .text_color(if selected {
                                        palette.on_ink
                                    } else {
                                        palette.ink
                                    })
                                    .border_2()
                                    .border_color(palette.ink)
                                    .text_xs()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.scenario = scenario;
                                        cx.notify();
                                    }))
                                    .child(scenario.label())
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .p(px(10.0))
                            .rounded(px(10.0))
                            .bg(palette.card)
                            .border_2()
                            .border_color(if is_locked {
                                palette.accent
                            } else {
                                palette.ink
                            })
                            .child(div().text_xs().child(verdict_detail))
                            .child(
                                div()
                                    .px(px(8.0))
                                    .py(px(3.0))
                                    .rounded(px(6.0))
                                    .bg(if is_locked {
                                        palette.accent
                                    } else {
                                        palette.ink
                                    })
                                    .text_color(palette.on_ink)
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .child(verdict_badge),
                            ),
                    ),
            )
    }
}

fn main() {
    Application::with_platform(gpui_platform::current_platform(false)).run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(680.0), px(620.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |_, cx| cx.new(ScribbleHud::new),
        )
        .detach();
    });
}
