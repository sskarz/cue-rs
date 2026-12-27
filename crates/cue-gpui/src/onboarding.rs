//! Clean 3-step Scribble onboarding view:
//! 1. **Welcome to Aere Cue**
//! 2. **Permissions & API Key**
//! 3. **Ready**

use cue_core::CuePose;
use gpui::{
    Context, Div, FontWeight, InteractiveElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, div, px,
};

use crate::ScribbleApp;
use crate::app_state::{AppView, InputField, OnboardingStep, SettingsTab};
use crate::mascot::render_cue_mascot;
use crate::theme::{ScribblePalette, ScribbleType};

/// Renders the 3-step Scribble onboarding wizard.
pub fn render_onboarding_view(app: &ScribbleApp, cx: &mut Context<ScribbleApp>) -> Div {
    let palette = ScribblePalette::for_mode(app.state.settings.theme);
    let step = app.state.onboarding_step;

    div()
        .flex()
        .flex_col()
        .gap(px(16.0))
        .w_full()
        // Stepper bar
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .children(OnboardingStep::ALL.into_iter().map(|s| {
                    let active = s == step;
                    let completed = s.index() < step.index();
                    div()
                        .id(SharedString::from(format!("onboard-step-{}", s.index())))
                        .cursor_pointer()
                        .flex_1()
                        .px(px(10.0))
                        .py(px(7.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(if active {
                            palette.ink
                        } else if completed {
                            palette.emerald_soft
                        } else {
                            palette.card
                        })
                        .text_color(if active {
                            palette.on_ink
                        } else if completed {
                            palette.emerald
                        } else {
                            palette.muted_ink
                        })
                        .border_2()
                        .border_color(if active {
                            palette.border
                        } else if completed {
                            palette.emerald
                        } else {
                            palette.subtle_border
                        })
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.state.onboarding_step = s;
                            cx.notify();
                        }))
                        .child(format!("{}. {}", s.index() + 1, s.title()))
                })),
        )
        // Step content card
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(16.0))
                .p(px(20.0))
                .rounded(ScribbleType::RADIUS_CARD)
                .bg(palette.card)
                .border_2()
                .border_color(palette.border)
                .shadow(palette.hard_shadow(4.0))
                .child(match step {
                    OnboardingStep::Welcome => render_welcome_step(palette),
                    OnboardingStep::PermissionsAndApi => render_permissions_step(app, palette, cx),
                    OnboardingStep::Ready => render_ready_step(app, palette),
                })
                // Navigation footer
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .pt(px(8.0))
                        .border_t_1()
                        .border_color(palette.subtle_border)
                        .child(
                            div()
                                .id("onboard-back-btn")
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
                                    if this.state.onboarding_step == OnboardingStep::Welcome {
                                        this.state.set_view(AppView::Hud);
                                    } else {
                                        this.state.prev_onboarding_step();
                                    }
                                    cx.notify();
                                }))
                                .child(if step == OnboardingStep::Welcome {
                                    "Skip to HUD"
                                } else {
                                    "← Back"
                                }),
                        )
                        .child(
                            div()
                                .id("onboard-next-btn")
                                .cursor_pointer()
                                .px(px(16.0))
                                .py(px(7.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(if step == OnboardingStep::Ready {
                                    palette.emerald
                                } else {
                                    palette.vermilion
                                })
                                .text_color(palette.on_accent)
                                .border_2()
                                .border_color(palette.border)
                                .shadow(palette.hard_shadow(2.0))
                                .text_size(ScribbleType::CAPTION)
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.state.next_onboarding_step();
                                    cx.notify();
                                }))
                                .child(if step == OnboardingStep::Ready {
                                    "Launch Scribble HUD →"
                                } else {
                                    "Continue →"
                                }),
                        ),
                ),
        )
}

fn render_welcome_step(palette: ScribblePalette) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(20.0))
        .child(render_cue_mascot(CuePose::Resting, palette))
        .child(
            div()
                .flex_1()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .child(
                    div()
                        .text_size(ScribbleType::DISPLAY)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .child("Welcome to Aere Cue"),
                )
                .child(
                    div()
                        .text_size(ScribbleType::BODY)
                        .text_color(palette.muted_ink)
                        .child(
                            "Your calm, GPU-accelerated desktop & browser assistant in Aere Scribble ink.",
                        ),
                )
                .child(
                    div()
                        .p(px(10.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.vermilion_soft)
                        .border_1()
                        .border_color(palette.vermilion)
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.vermilion)
                        .child(
                            "🛡 SafetyGate built-in: Checkout, payment & financial actions ALWAYS ask for your explicit approval.",
                        ),
                ),
        )
}

fn render_permissions_step(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let state = &app.state;

    type ClickHandler = Box<dyn Fn(&gpui::ClickEvent, &mut gpui::Window, &mut gpui::App)>;

    let perm_row = |id: &'static str,
                    title: &'static str,
                    desc: &'static str,
                    granted: bool,
                    on_click: ClickHandler| {
        div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .p(px(10.0))
            .rounded(ScribbleType::RADIUS_CONTROL)
            .bg(palette.surface_muted)
            .border_1()
            .border_color(palette.subtle_border)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .child(
                        div()
                            .text_size(ScribbleType::BODY)
                            .font_weight(FontWeight::BOLD)
                            .text_color(palette.ink)
                            .child(title),
                    )
                    .child(
                        div()
                            .text_size(ScribbleType::CAPTION)
                            .text_color(palette.muted_ink)
                            .child(desc),
                    ),
            )
            .child(
                div()
                    .id(id)
                    .cursor_pointer()
                    .px(px(10.0))
                    .py(px(5.0))
                    .rounded(ScribbleType::RADIUS_PILL)
                    .bg(if granted {
                        palette.emerald
                    } else {
                        palette.card
                    })
                    .text_color(if granted {
                        palette.on_accent
                    } else {
                        palette.ink
                    })
                    .border_2()
                    .border_color(palette.border)
                    .text_size(ScribbleType::MICRO)
                    .font_weight(FontWeight::BOLD)
                    .on_click(move |ev, win, app_cx| on_click(ev, win, app_cx))
                    .child(if granted { "✓ Ready" } else { "Grant" }),
            )
    };

    div()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .child(
            div()
                .text_size(ScribbleType::TITLE)
                .font_weight(FontWeight::BOLD)
                .text_color(palette.ink)
                .child("Permissions & API Key"),
        )
        .child(perm_row(
            "perm-screen",
            "Screen Recording",
            "Lets Cue see the active window for vision grounding.",
            state.perm_screen_recording,
            Box::new(cx.listener(|this, _, _, cx| {
                this.state.perm_screen_recording = !this.state.perm_screen_recording;
                cx.notify();
            })),
        ))
        .child(perm_row(
            "perm-ax",
            "Accessibility",
            "Enables precise UI element targeting and click synthesis.",
            state.perm_accessibility,
            Box::new(cx.listener(|this, _, _, cx| {
                this.state.perm_accessibility = !this.state.perm_accessibility;
                cx.notify();
            })),
        ))
        .child(perm_row(
            "perm-mic",
            "Microphone (Optional)",
            "Required only for \"Cue\" wake word and push-to-talk.",
            state.perm_microphone,
            Box::new(cx.listener(|this, _, _, cx| {
                this.state.perm_microphone = !this.state.perm_microphone;
                cx.notify();
            })),
        ))
        .child(perm_row(
            "perm-api-key",
            "Model API Key",
            "Stored locally in your OS keychain — click to configure in Settings → General.",
            state.api_key_configured,
            Box::new(cx.listener(|this, _, _, cx| {
                this.state.set_view(AppView::Settings);
                this.state.set_settings_tab(SettingsTab::General);
                this.state
                    .set_focused_input(Some(InputField::SettingsApiKey));
                cx.notify();
            })),
        ))
}

fn render_ready_step(app: &ScribbleApp, palette: ScribblePalette) -> Div {
    let state = &app.state;

    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(20.0))
        .child(render_cue_mascot(CuePose::Done, palette))
        .child(
            div()
                .flex_1()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .child(
                    div()
                        .text_size(ScribbleType::DISPLAY)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .child("You're all set!"),
                )
                .child(
                    div()
                        .text_size(ScribbleType::BODY)
                        .text_color(palette.muted_ink)
                        .child(format!(
                            "Theme: {} · Provider: {} ({}) · Daily Limit: ${}/day",
                            state.settings.theme.label(),
                            state.provider.label(),
                            state.selected_model,
                            state.daily_spending_limit_usd
                        )),
                )
                .child(
                    div()
                        .px(px(10.0))
                        .py(px(6.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.emerald_soft)
                        .border_1()
                        .border_color(palette.emerald)
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.emerald)
                        .child("✓ Checkout & payment protection is locked ON. Click Launch Scribble HUD to begin."),
                ),
        )
}
