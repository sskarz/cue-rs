//! Dynamic Island / Notch-inspired floating **Scribble HUD Bar**.
//!
//! Features:
//! - Compact pill ↔ expanded panel toggle
//! - Live Cue index-card mascot (compact in pill, full in expanded panel)
//! - Status text, clickable `1–8` pose pills, Stop / Pause / Undo controls
//! - Live **"Live Dangerously"** indicator badge + always-ON **Checkout Safeguard** shield badge
//! - Interactive demo buttons to test-fire both a normal risky action and Stripe checkout `"Place order"`

use cue_core::CuePose;
use gpui::{
    Context, Div, FontWeight, InteractiveElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, div, prelude::FluentBuilder, px,
};

use crate::ScribbleApp;
use crate::app_state::{AppView, DemoAction, InputField};
use crate::mascot::{MascotSize, render_cue_mascot, render_cue_mascot_sized};
use crate::theme::{ScribblePalette, ScribbleType};

/// Renders the floating Scribble HUD Bar (compact pill or expanded Dynamic Island panel).
pub fn render_hud_view(app: &ScribbleApp, cx: &mut Context<ScribbleApp>) -> Div {
    let state = &app.state;
    let palette = ScribblePalette::for_mode(state.settings.theme);
    let pose = state.settings.pose;
    let live_dangerously = state.settings.live_dangerously;
    let expanded = state.hud_expanded;

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .w_full()
        // Floating Dynamic Island / Notch-inspired Scribble HUD container
        .child(
            div().flex().flex_col().items_center().w_full().child(
                div()
                    .flex()
                    .flex_col()
                    .w_full()
                    .max_w(if expanded { px(760.0) } else { px(520.0) })
                    .rounded(if expanded {
                        px(22.0)
                    } else {
                        ScribbleType::RADIUS_PILL
                    })
                    .bg(palette.card)
                    .border_2()
                    .border_color(if live_dangerously {
                        palette.vermilion
                    } else {
                        palette.border
                    })
                    .shadow(palette.pill_shadow())
                    .px(px(16.0))
                    .py(px(12.0))
                    .gap(px(14.0))
                    // Top notch bar (always visible in both compact pill & expanded panel)
                    .child(render_notch_header(app, palette, cx))
                    // Expanded panel body
                    .when(expanded, |this| {
                        this.child(div().h(px(1.0)).w_full().bg(palette.subtle_border))
                            .child(render_expanded_hero(app, palette, cx))
                            .child(render_prompt_bar(app, palette, cx))
                            .child(render_pose_pills(pose, palette, cx))
                            .child(render_action_controls(app, palette, cx))
                    }),
            ),
        )
        // Live activity log (when tasks or runtime events have emitted entries)
        .when(!state.live_log.is_empty(), |this| {
            this.child(render_live_log_card(app, palette))
        })
        // SafetyGate quick demo triggers (normal risky action vs. Stripe checkout)
        .child(render_hud_safety_demo(app, palette, cx))
        // Pending confirmation jump banner if a guard is active
        .when_some(state.pending_guard.as_ref(), |this, pending| {
            let is_checkout = pending.risk.is_absolute_checkout_safeguard;
            let summary = pending.risk.summary.clone();
            this.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .p(px(12.0))
                    .rounded(ScribbleType::RADIUS_CARD)
                    .bg(palette.vermilion_soft)
                    .border_2()
                    .border_color(palette.vermilion)
                    .shadow(palette.hard_shadow(3.0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .text_size(ScribbleType::CAPTION)
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(palette.vermilion)
                                    .child(if is_checkout {
                                        "🛡 ABSOLUTE CHECKOUT SAFEGUARD PENDING"
                                    } else {
                                        "SAFETYGATE CONFIRMATION PENDING"
                                    }),
                            )
                            .child(
                                div()
                                    .text_size(ScribbleType::BODY)
                                    .text_color(palette.ink)
                                    .child(summary),
                            ),
                    )
                    .child(
                        div()
                            .id("hud-open-confirm-card")
                            .cursor_pointer()
                            .px(px(12.0))
                            .py(px(6.0))
                            .rounded(ScribbleType::RADIUS_CONTROL)
                            .bg(palette.vermilion)
                            .text_color(palette.on_accent)
                            .border_2()
                            .border_color(palette.border)
                            .text_size(ScribbleType::CAPTION)
                            .font_weight(FontWeight::BOLD)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.state.set_view(AppView::ConfirmCard);
                                cx.notify();
                            }))
                            .child("Review Card →"),
                    ),
            )
        })
}

fn render_notch_header(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let state = &app.state;
    let pose = state.settings.pose;
    let expanded = state.hud_expanded;
    let live_dangerously = state.settings.live_dangerously;

    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        // Left: compact mascot + live status line
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(10.0))
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .child(
                    div()
                        .flex_shrink_0()
                        .child(render_cue_mascot_sized(pose, palette, MascotSize::Compact)),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .flex_1()
                        .min_w_0()
                        .gap(px(2.0))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .flex_wrap()
                                .items_center()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(ScribbleType::CAPTION)
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(palette.pose_tint(pose))
                                        .child(format!("CUE · {}", pose.label().to_uppercase())),
                                )
                                .when(live_dangerously, |this| {
                                    this.child(
                                        div()
                                            .px(px(6.0))
                                            .py(px(1.0))
                                            .rounded(ScribbleType::RADIUS_BADGE)
                                            .bg(palette.vermilion)
                                            .text_color(palette.on_accent)
                                            .text_size(ScribbleType::MICRO)
                                            .font_weight(FontWeight::BOLD)
                                            .child("⚡ LIVE DANGEROUSLY"),
                                    )
                                }),
                        )
                        .child(
                            div()
                                .text_size(ScribbleType::BODY)
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(palette.ink)
                                .child(state.status_message.clone()),
                        ),
                ),
        )
        // Right: always-ON checkout shield pill + compact/expanded toggle button
        .child(
            div()
                .flex()
                .flex_row()
                .flex_shrink_0()
                .items_center()
                .gap(px(8.0))
                .child(
                    div()
                        .px(px(8.0))
                        .py(px(4.0))
                        .rounded(ScribbleType::RADIUS_PILL)
                        .bg(palette.emerald_soft)
                        .border_1()
                        .border_color(palette.emerald)
                        .text_size(ScribbleType::MICRO)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.emerald)
                        .child("🛡 Checkout Shield ON"),
                )
                .child(
                    div()
                        .id("hud-expand-toggle")
                        .cursor_pointer()
                        .px(px(10.0))
                        .py(px(5.0))
                        .rounded(ScribbleType::RADIUS_PILL)
                        .bg(palette.surface_muted)
                        .border_2()
                        .border_color(palette.border)
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.state.toggle_hud_expanded();
                            cx.notify();
                        }))
                        .child(if expanded {
                            "Collapse ▴"
                        } else {
                            "Expand ▾"
                        }),
                ),
        )
}

fn render_expanded_hero(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let state = &app.state;
    let pose = state.settings.pose;
    let live_dangerously = state.settings.live_dangerously;

    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(18.0))
        .child(render_cue_mascot(pose, palette))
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
                        .child(pose.status_line()),
                )
                .child(
                    div()
                        .text_size(ScribbleType::CAPTION)
                        .text_color(palette.muted_ink)
                        .child(
                            "Press keys 1–8 to preview Cue poses, Space to toggle pill/panel, or Esc to stop.",
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .flex_wrap()
                        .items_center()
                        .gap(px(8.0))
                        .child(
                            div()
                                .id("hud-live-dangerously-pill")
                                .cursor_pointer()
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(if live_dangerously {
                                    palette.vermilion
                                } else {
                                    palette.surface_muted
                                })
                                .text_color(if live_dangerously {
                                    palette.on_accent
                                } else {
                                    palette.ink
                                })
                                .border_2()
                                .border_color(palette.border)
                                .text_size(ScribbleType::CAPTION)
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.toggle_live_dangerously();
                                    cx.notify();
                                }))
                                .child(if live_dangerously {
                                    "Live Dangerously: ON (click to disable)"
                                } else {
                                    "Live Dangerously: OFF"
                                }),
                        )
                        .child(
                            div()
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(palette.vermilion_soft)
                                .border_1()
                                .border_color(palette.vermilion)
                                .text_size(ScribbleType::CAPTION)
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(palette.vermilion)
                                .child("Checkout & Payment Protection: ALWAYS ON"),
                        ),
                ),
        )
}

fn render_pose_pills(
    current_pose: CuePose,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(6.0))
        .child(
            div()
                .text_size(ScribbleType::MICRO)
                .font_weight(FontWeight::BOLD)
                .text_color(palette.muted_ink)
                .child("POSE PREVIEW (CLICK OR PRESS 1–8)"),
        )
        .child(div().flex().flex_row().flex_wrap().gap(px(6.0)).children(
            CuePose::ALL.into_iter().enumerate().map(|(idx, pose)| {
                let selected = pose == current_pose;
                let num = idx + 1;
                div()
                    .id(SharedString::from(format!("hud-pose-{}", pose.label())))
                    .cursor_pointer()
                    .px(px(10.0))
                    .py(px(5.0))
                    .rounded(ScribbleType::RADIUS_PILL)
                    .bg(if selected {
                        palette.ink
                    } else {
                        palette.surface_muted
                    })
                    .text_color(if selected {
                        palette.on_ink
                    } else {
                        palette.ink
                    })
                    .border_2()
                    .border_color(if selected {
                        palette.border
                    } else {
                        palette.subtle_border
                    })
                    .text_size(ScribbleType::CAPTION)
                    .font_weight(FontWeight::BOLD)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.set_pose_live(pose);
                        cx.notify();
                    }))
                    .child(format!("{num} · {}", pose.label()))
            }),
        ))
}

fn render_action_controls(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let is_paused = app.state.settings.pose == CuePose::Paused;
    let undo_count = app.state.history.len();

    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(10.0))
        .pt(px(4.0))
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .child(
                    div()
                        .id("hud-stop-btn")
                        .cursor_pointer()
                        .px(px(12.0))
                        .py(px(6.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.vermilion)
                        .text_color(palette.on_accent)
                        .border_2()
                        .border_color(palette.border)
                        .shadow(palette.hard_shadow(2.0))
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.stop_task();
                            cx.notify();
                        }))
                        .child("■ Stop"),
                )
                .child(
                    div()
                        .id("hud-pause-btn")
                        .cursor_pointer()
                        .px(px(12.0))
                        .py(px(6.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(if is_paused {
                            palette.amber_soft
                        } else {
                            palette.card
                        })
                        .text_color(palette.ink)
                        .border_2()
                        .border_color(palette.border)
                        .shadow(palette.hard_shadow(2.0))
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.toggle_pause();
                            cx.notify();
                        }))
                        .child(if is_paused {
                            "▶ Resume"
                        } else {
                            "❚❚ Pause"
                        }),
                )
                .child(
                    div()
                        .id("hud-undo-btn")
                        .cursor_pointer()
                        .px(px(12.0))
                        .py(px(6.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.card)
                        .text_color(if undo_count > 0 {
                            palette.ink
                        } else {
                            palette.muted_ink
                        })
                        .border_2()
                        .border_color(if undo_count > 0 {
                            palette.border
                        } else {
                            palette.subtle_border
                        })
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.state.undo_last_action();
                            cx.notify();
                        }))
                        .child(format!("↺ Undo ({undo_count})")),
                ),
        )
        .child(
            div()
                .text_size(ScribbleType::MICRO)
                .text_color(palette.muted_ink)
                .child(format!("OS: {}", cue_platform::current_os_name())),
        )
}

fn render_hud_safety_demo(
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
        .bg(palette.card)
        .border_2()
        .border_color(palette.border)
        .shadow(palette.hard_shadow(3.0))
        .child(
            div()
                .flex()
                .flex_row()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    div()
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .child("INTERACTIVE SAFETYGATE DEMO (REAL cue_core::SafetyGate)"),
                )
                .child(
                    div()
                        .text_size(ScribbleType::MICRO)
                        .text_color(palette.muted_ink)
                        .child(if live_dangerously {
                            "Normal risky actions bypass · Checkout ALWAYS guards"
                        } else {
                            "Both normal risky & checkout actions prompt Confirm Card"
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
                        .px(px(12.0))
                        .py(px(7.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.surface_muted)
                        .border_2()
                        .border_color(palette.border)
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.trigger_demo_action(DemoAction::NormalRiskyShell, true);
                            cx.notify();
                        }))
                        .child("Test Normal Risky (`ls -la`)"),
                )
                .child(
                    div()
                        .id("hud-demo-stripe-checkout")
                        .cursor_pointer()
                        .px(px(12.0))
                        .py(px(7.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.vermilion_soft)
                        .border_2()
                        .border_color(palette.vermilion)
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.vermilion)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.trigger_demo_action(DemoAction::StripePlaceOrder, true);
                            cx.notify();
                        }))
                        .child("🛡 Test Checkout: \"Place order\" on checkout.stripe.com"),
                )
                .child(
                    div()
                        .id("hud-demo-hard-block")
                        .cursor_pointer()
                        .px(px(12.0))
                        .py(px(7.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.card)
                        .border_2()
                        .border_color(palette.subtle_border)
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.muted_ink)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.trigger_demo_action(DemoAction::KeychainHardBlock, true);
                            cx.notify();
                        }))
                        .child("Test Keychain Hard Block"),
                ),
        )
        .when_some(app.state.last_decision_summary.as_ref(), |this, summary| {
            this.child(
                div()
                    .px(px(10.0))
                    .py(px(6.0))
                    .rounded(ScribbleType::RADIUS_CONTROL)
                    .bg(palette.paper)
                    .border_1()
                    .border_color(palette.subtle_border)
                    .text_size(ScribbleType::CAPTION)
                    .text_color(palette.ink)
                    .child(format!("Last verdict: {summary}")),
            )
        })
}

fn render_prompt_bar(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let state = &app.state;
    let is_focused = state.focused_input == Some(InputField::HudPrompt);
    let is_running = state.task_running;
    let display_text = if state.prompt_input.is_empty() {
        if is_focused {
            "│".to_string()
        } else {
            "Ask Cue anything… (click here to type, Enter to run)".to_string()
        }
    } else if is_focused {
        format!("{}│", state.prompt_input)
    } else {
        state.prompt_input.clone()
    };

    div()
        .flex()
        .flex_col()
        .gap(px(6.0))
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(ScribbleType::MICRO)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.muted_ink)
                        .child("LIVE TASK PROMPT"),
                )
                .child(
                    div()
                        .text_size(ScribbleType::MICRO)
                        .text_color(if state.api_key_configured {
                            palette.emerald
                        } else {
                            palette.vermilion
                        })
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(if state.api_key_configured {
                            format!("● {} ({})", state.provider.label(), state.selected_model)
                        } else {
                            format!(
                                "○ {} API key needed (Settings → General)",
                                state.provider.label()
                            )
                        }),
                ),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .child(
                    div()
                        .id("hud-prompt-input")
                        .cursor_text()
                        .flex_1()
                        .min_w_0()
                        .overflow_hidden()
                        .px(px(12.0))
                        .py(px(8.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.paper)
                        .border_2()
                        .border_color(if is_focused {
                            palette.vermilion
                        } else {
                            palette.border
                        })
                        .text_size(ScribbleType::BODY)
                        .text_color(if state.prompt_input.is_empty() && !is_focused {
                            palette.muted_ink
                        } else {
                            palette.ink
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.state.set_focused_input(Some(InputField::HudPrompt));
                            cx.notify();
                        }))
                        .child(display_text),
                )
                .child(
                    div()
                        .id("hud-prompt-run-btn")
                        .cursor_pointer()
                        .flex_shrink_0()
                        .px(px(14.0))
                        .py(px(8.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(if is_running {
                            palette.vermilion
                        } else {
                            palette.ink
                        })
                        .text_color(if is_running {
                            palette.on_accent
                        } else {
                            palette.on_ink
                        })
                        .border_2()
                        .border_color(palette.border)
                        .shadow(palette.hard_shadow(2.0))
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .on_click(cx.listener(|this, _, _, cx| {
                            if this.state.task_running {
                                this.stop_task();
                            } else {
                                this.submit_prompt();
                            }
                            cx.notify();
                        }))
                        .child(if is_running { "■ Stop" } else { "▶ Run" }),
                ),
        )
}

fn render_live_log_card(app: &ScribbleApp, palette: ScribblePalette) -> Div {
    let recent: Vec<String> = app
        .state
        .live_log
        .iter()
        .rev()
        .take(6)
        .cloned()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    div()
        .flex()
        .flex_col()
        .gap(px(6.0))
        .p(px(12.0))
        .rounded(ScribbleType::RADIUS_CARD)
        .bg(palette.card)
        .border_2()
        .border_color(palette.border)
        .shadow(palette.hard_shadow(2.0))
        .child(
            div()
                .text_size(ScribbleType::MICRO)
                .font_weight(FontWeight::BOLD)
                .text_color(palette.muted_ink)
                .child("LIVE RUNTIME LOG"),
        )
        .children(recent.into_iter().map(|line| {
            div()
                .text_size(ScribbleType::CAPTION)
                .text_color(palette.ink)
                .child(format!("• {line}"))
        }))
}
