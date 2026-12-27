//! Tabbed **Scribble Settings** view:
//! - **Privacy & Safety**: Confirm before risky actions, **"I like to live dangerously"** toggle
//!   with red-ink Absolute Checkout Safeguard notice, and live `SafetyGate` test simulator
//! - **General**: Theme toggle (Warm Paper / Chalk on Slate), provider & model selector, daily spending limit
//! - **Voice & Audio**: Wake word ("Cue"), push-to-talk shortcut, tactile cues toggle
//! - **MCP & Shortcuts**: MCP stdio server command & keyboard shortcuts reference

use cue_audio::cues::TactileCue;
use cue_core::{MCP_PROTOCOL_VERSION, SafetyDecision, ThemeMode};
use gpui::{
    Context, Div, FontWeight, InteractiveElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, div, prelude::FluentBuilder, px,
};

use crate::ScribbleApp;
use crate::app_state::{DemoAction, InputField, ModelProvider, SettingsTab, UpdateCheckState};
use crate::theme::{ScribblePalette, ScribbleType};

/// Renders the tabbed Scribble Settings view.
pub fn render_settings_view(app: &ScribbleApp, cx: &mut Context<ScribbleApp>) -> Div {
    let palette = ScribblePalette::for_mode(app.state.settings.theme);
    let active_tab = app.state.settings_tab;

    div()
        .flex()
        .flex_col()
        .gap(px(14.0))
        .w_full()
        // Settings tab bar
        .child(div().flex().flex_row().flex_wrap().gap(px(8.0)).children(
            SettingsTab::ALL.into_iter().map(|tab| {
                let selected = tab == active_tab;
                div()
                    .id(SharedString::from(format!("settings-tab-{}", tab.label())))
                    .cursor_pointer()
                    .px(px(12.0))
                    .py(px(7.0))
                    .rounded(ScribbleType::RADIUS_CONTROL)
                    .bg(if selected { palette.ink } else { palette.card })
                    .text_color(if selected {
                        palette.on_ink
                    } else {
                        palette.ink
                    })
                    .border_2()
                    .border_color(palette.border)
                    .shadow(palette.hard_shadow(if selected { 3.0 } else { 1.5 }))
                    .text_size(ScribbleType::CAPTION)
                    .font_weight(FontWeight::BOLD)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.state.set_settings_tab(tab);
                        cx.notify();
                    }))
                    .child(tab.label())
            }),
        ))
        // Active tab body
        .child(match active_tab {
            SettingsTab::PrivacyAndSafety => render_privacy_tab(app, palette, cx),
            SettingsTab::General => render_general_tab(app, palette, cx),
            SettingsTab::VoiceAndAudio => render_voice_tab(app, palette, cx),
            SettingsTab::McpAndShortcuts => render_mcp_tab(palette),
        })
}

fn render_privacy_tab(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let settings = &app.state.settings;
    let confirm_risky = settings.confirm_risky_actions;
    let live_dangerously = settings.live_dangerously;

    div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        // Confirm before risky actions toggle
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .p(px(14.0))
                .rounded(ScribbleType::RADIUS_CARD)
                .bg(palette.card)
                .border_2()
                .border_color(palette.border)
                .shadow(palette.hard_shadow(3.0))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(3.0))
                        .child(
                            div()
                                .text_size(ScribbleType::HEADING)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child("Confirm before risky actions"),
                        )
                        .child(
                            div()
                                .text_size(ScribbleType::CAPTION)
                                .text_color(palette.muted_ink)
                                .child("Ask before running shell commands, deleting files, or sending messages."),
                        ),
                )
                .child(render_toggle_pill(
                    "settings-confirm-risky",
                    confirm_risky,
                    false,
                    palette,
                    cx.listener(|this, _, _, cx| {
                        this.toggle_confirm_risky_actions();
                        cx.notify();
                    }),
                )),
        )
        // "I like to live dangerously" toggle with red-ink description
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(10.0))
                .p(px(14.0))
                .rounded(ScribbleType::RADIUS_CARD)
                .bg(if live_dangerously {
                    palette.vermilion_soft
                } else {
                    palette.card
                })
                .border_2()
                .border_color(if live_dangerously {
                    palette.vermilion
                } else {
                    palette.border
                })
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
                                .gap(px(4.0))
                                .flex_1()
                                .min_w_0()
                                .child(
                                    div()
                                        .text_size(ScribbleType::HEADING)
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(palette.ink)
                                        .child("I like to live dangerously"),
                                )
                                .child(
                                    div()
                                        .text_size(ScribbleType::CAPTION)
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(palette.vermilion)
                                        .child(
                                            "Bypasses routine confirmations and non-checkout prompt-injection guards. Checkout, payment, purchase, billing, and financial actions ALWAYS remain an absolute safeguard and will still ask for your explicit OK.",
                                        ),
                                ),
                        )
                        .child(render_toggle_pill(
                            "settings-live-dangerously",
                            live_dangerously,
                            true,
                            palette,
                            cx.listener(|this, _, _, cx| {
                                this.toggle_live_dangerously();
                                cx.notify();
                            }),
                        )),
                ),
        )
        // Live SafetyGate test simulator
        .child(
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
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .child("LIVE SAFETYGATE TEST SIMULATOR"),
                )
                .children(DemoAction::ALL.into_iter().map(|action| {
                    let decision = action.evaluate(settings);
                    let (badge_text, badge_bg, badge_fg) = match &decision {
                        SafetyDecision::Allow => ("ALLOWED", palette.emerald, palette.on_accent),
                        SafetyDecision::RequireConfirmation(r)
                            if r.is_absolute_checkout_safeguard =>
                        {
                            ("CHECKOUT SAFEGUARD", palette.vermilion, palette.on_accent)
                        }
                        SafetyDecision::RequireConfirmation(_) => {
                            ("CONFIRM", palette.amber, palette.on_accent)
                        }
                        SafetyDecision::HardBlock(_) => {
                            ("HARD BLOCKED", palette.vermilion, palette.on_accent)
                        }
                    };

                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .gap(px(10.0))
                        .px(px(10.0))
                        .py(px(8.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.surface_muted)
                        .border_1()
                        .border_color(palette.subtle_border)
                        .child(
                            div()
                                .text_size(ScribbleType::CAPTION)
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(palette.ink)
                                .child(action.label()),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(8.0))
                                .child(
                                    div()
                                        .px(px(8.0))
                                        .py(px(3.0))
                                        .rounded(ScribbleType::RADIUS_BADGE)
                                        .bg(badge_bg)
                                        .text_color(badge_fg)
                                        .text_size(ScribbleType::MICRO)
                                        .font_weight(FontWeight::BOLD)
                                        .child(badge_text),
                                )
                                .child(
                                    div()
                                        .id(SharedString::from(format!(
                                            "settings-fire-{}",
                                            action.label()
                                        )))
                                        .cursor_pointer()
                                        .px(px(8.0))
                                        .py(px(3.0))
                                        .rounded(ScribbleType::RADIUS_BADGE)
                                        .bg(palette.card)
                                        .border_1()
                                        .border_color(palette.border)
                                        .text_size(ScribbleType::MICRO)
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(palette.ink)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.trigger_demo_action(action, true);
                                            cx.notify();
                                        }))
                                        .child("Fire →"),
                                ),
                        )
                })),
        )
}

fn render_general_tab(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let state = &app.state;

    div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        // Theme toggle (Warm Paper / Chalk on Slate)
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .p(px(14.0))
                .rounded(ScribbleType::RADIUS_CARD)
                .bg(palette.card)
                .border_2()
                .border_color(palette.border)
                .shadow(palette.hard_shadow(3.0))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(ScribbleType::HEADING)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child("Scribble Theme"),
                        )
                        .child(
                            div()
                                .text_size(ScribbleType::CAPTION)
                                .text_color(palette.muted_ink)
                                .child("Warm Paper (#FAF8F5) or Chalk on Slate (#1C1B19)."),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .gap(px(6.0))
                        .children([ThemeMode::WarmPaper, ThemeMode::ChalkOnSlate].into_iter().map(
                            |mode| {
                                let selected = state.settings.theme == mode;
                                div()
                                    .id(SharedString::from(format!("general-theme-{}", mode.label())))
                                    .cursor_pointer()
                                    .px(px(10.0))
                                    .py(px(6.0))
                                    .rounded(ScribbleType::RADIUS_CONTROL)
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
                                    .border_color(palette.border)
                                    .text_size(ScribbleType::CAPTION)
                                    .font_weight(FontWeight::BOLD)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.set_theme(mode);
                                        cx.notify();
                                    }))
                                    .child(mode.label())
                            },
                        )),
                ),
        )
        // Provider & model selector
        .child(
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
                        .text_size(ScribbleType::HEADING)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .child("Provider & Model"),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .flex_wrap()
                        .gap(px(6.0))
                        .children(ModelProvider::ALL.into_iter().map(|provider| {
                            let selected = state.provider == provider;
                            div()
                                .id(SharedString::from(format!(
                                    "provider-{}",
                                    provider.label()
                                )))
                                .cursor_pointer()
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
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
                                .border_color(palette.border)
                                .text_size(ScribbleType::CAPTION)
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.select_provider(provider);
                                    cx.notify();
                                }))
                                .child(provider.label())
                        })),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .flex_wrap()
                        .gap(px(6.0))
                        .children(state.provider.models().iter().copied().map(|model| {
                            let selected = state.selected_model == model;
                            div()
                                .id(SharedString::from(format!("model-{model}")))
                                .cursor_pointer()
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(ScribbleType::RADIUS_PILL)
                                .bg(if selected {
                                    palette.vermilion
                                } else {
                                    palette.paper
                                })
                                .text_color(if selected {
                                    palette.on_accent
                                } else {
                                    palette.ink
                                })
                                .border_1()
                                .border_color(if selected {
                                    palette.vermilion
                                } else {
                                    palette.subtle_border
                                })
                                .text_size(ScribbleType::CAPTION)
                                .font_weight(FontWeight::SEMIBOLD)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.select_model(model);
                                    cx.notify();
                                }))
                                .child(model)
                        })),
                ),
        )
        // Secure API Key input + Save to Keychain
        .child(render_api_key_card(app, palette, cx))
        // Always-on-top Floating HUD mode toggle
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .p(px(14.0))
                .rounded(ScribbleType::RADIUS_CARD)
                .bg(palette.card)
                .border_2()
                .border_color(palette.border)
                .shadow(palette.hard_shadow(3.0))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(ScribbleType::HEADING)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child("Always-on-Top Floating HUD"),
                        )
                        .child(
                            div()
                                .text_size(ScribbleType::CAPTION)
                                .text_color(palette.muted_ink)
                                .child("Promotes Cue to a non-activating Dynamic Island / Notch floating HUD across all Spaces."),
                        ),
                )
                .child(render_toggle_pill(
                    "general-always-on-top",
                    state.always_on_top_hud,
                    false,
                    palette,
                    cx.listener(|this, _, _, cx| {
                        this.toggle_always_on_top();
                        cx.notify();
                    }),
                )),
        )
        // Daily spending limit display
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .p(px(14.0))
                .rounded(ScribbleType::RADIUS_CARD)
                .bg(palette.card)
                .border_2()
                .border_color(palette.border)
                .shadow(palette.hard_shadow(3.0))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(ScribbleType::HEADING)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child("Daily API Spending Limit"),
                        )
                        .child(
                            div()
                                .text_size(ScribbleType::CAPTION)
                                .text_color(palette.muted_ink)
                                .child("Caps model usage per day. Checkout transactions remain independently guarded."),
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
                                .id("limit-minus")
                                .cursor_pointer()
                                .px(px(10.0))
                                .py(px(4.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(palette.surface_muted)
                                .border_2()
                                .border_color(palette.border)
                                .text_size(ScribbleType::BODY)
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.adjust_daily_limit(-5);
                                    cx.notify();
                                }))
                                .child("−"),
                        )
                        .child(
                            div()
                                .px(px(12.0))
                                .py(px(5.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(palette.emerald_soft)
                                .border_1()
                                .border_color(palette.emerald)
                                .text_size(ScribbleType::HEADING)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.emerald)
                                .child(format!("${}.00 / day", state.daily_spending_limit_usd)),
                        )
                        .child(
                            div()
                                .id("limit-plus")
                                .cursor_pointer()
                                .px(px(10.0))
                                .py(px(4.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(palette.surface_muted)
                                .border_2()
                                .border_color(palette.border)
                                .text_size(ScribbleType::BODY)
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.adjust_daily_limit(5);
                                    cx.notify();
                                }))
                                .child("+"),
                        ),
                ),
        )
        // About & GitHub Releases Auto-Updater
        .child(render_updates_card(app, palette, cx))
}

fn render_voice_tab(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let state = &app.state;

    div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        // Speech-to-Text Engine status (Local On-Device Whisper vs Cloud Whisper API)
        .child(render_stt_engine_card(app, palette, cx))
        // Wake word ("Cue")
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .p(px(14.0))
                .rounded(ScribbleType::RADIUS_CARD)
                .bg(palette.card)
                .border_2()
                .border_color(palette.border)
                .shadow(palette.hard_shadow(3.0))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(ScribbleType::HEADING)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child(format!("Wake Word: \"{}\"", state.wake_word)),
                        )
                        .child(
                            div()
                                .text_size(ScribbleType::CAPTION)
                                .text_color(palette.muted_ink)
                                .child("On-device local VAD listens for \"Cue\" without streaming idle audio."),
                        ),
                )
                .child(render_toggle_pill(
                    "voice-wake-word",
                    state.wake_word_enabled,
                    false,
                    palette,
                    cx.listener(|this, _, _, cx| {
                        this.toggle_wake_word();
                        cx.notify();
                    }),
                )),
        )
        // Push-to-talk shortcut
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .p(px(14.0))
                .rounded(ScribbleType::RADIUS_CARD)
                .bg(palette.card)
                .border_2()
                .border_color(palette.border)
                .shadow(palette.hard_shadow(3.0))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(ScribbleType::HEADING)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child("Push-to-Talk Shortcut"),
                        )
                        .child(
                            div()
                                .text_size(ScribbleType::CAPTION)
                                .text_color(palette.muted_ink)
                                .child("Hold to speak directly to Cue from any app. Click to cycle bindings."),
                        ),
                )
                .child(
                    div()
                        .id("voice-ptt-shortcut")
                        .cursor_pointer()
                        .px(px(12.0))
                        .py(px(6.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.surface_muted)
                        .border_2()
                        .border_color(palette.border)
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.cycle_push_to_talk_shortcut();
                            cx.notify();
                        }))
                        .child(state.push_to_talk_shortcut.clone()),
                ),
        )
        // Tactile cues toggle + live audio test buttons
        .child(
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
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.0))
                                .child(
                                    div()
                                        .text_size(ScribbleType::HEADING)
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(palette.ink)
                                        .child("Tactile Audio Cues"),
                                )
                                .child(
                                    div()
                                        .text_size(ScribbleType::CAPTION)
                                        .text_color(palette.muted_ink)
                                        .child("Subtle paper-tap WAV chimes on Wake, Listening, Confirming, and Done transitions."),
                                ),
                        )
                        .child(render_toggle_pill(
                            "voice-tactile-cues",
                            state.tactile_cues_enabled,
                            false,
                            palette,
                            cx.listener(|this, _, _, cx| {
                                this.toggle_tactile_cues();
                                cx.notify();
                            }),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .flex_wrap()
                        .gap(px(8.0))
                        .child(
                            div()
                                .id("voice-test-wake-wav")
                                .cursor_pointer()
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(palette.surface_muted)
                                .border_2()
                                .border_color(palette.border)
                                .text_size(ScribbleType::CAPTION)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.play_tactile_cue(TactileCue::Wake);
                                    cx.notify();
                                }))
                                .child("▶ Test wake.wav"),
                        )
                        .child(
                            div()
                                .id("voice-test-done-wav")
                                .cursor_pointer()
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(palette.surface_muted)
                                .border_2()
                                .border_color(palette.border)
                                .text_size(ScribbleType::CAPTION)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.play_tactile_cue(TactileCue::Done);
                                    cx.notify();
                                }))
                                .child("▶ Test done.wav"),
                        ),
                ),
        )
}

fn render_mcp_tab(palette: ScribblePalette) -> Div {
    let shortcuts = [
        ("1 – 8", "Preview Cue poses (Resting → Paused)"),
        ("Space", "Toggle HUD compact pill ↔ expanded panel"),
        (
            "⌘1 – ⌘4",
            "Switch views (HUD / Confirm / Settings / Onboarding)",
        ),
        ("T / ⌘T", "Toggle Warm Paper / Chalk on Slate theme"),
        ("D", "Toggle \"I like to live dangerously\" mode"),
        ("Esc", "Deny pending Confirm Card or stop active task"),
    ];

    div()
        .flex()
        .flex_col()
        .gap(px(12.0))
        // MCP stdio server command
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(8.0))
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
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(ScribbleType::HEADING)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child("MCP Stdio Server"),
                        )
                        .child(
                            div()
                                .px(px(8.0))
                                .py(px(3.0))
                                .rounded(ScribbleType::RADIUS_BADGE)
                                .bg(palette.emerald_soft)
                                .text_color(palette.emerald)
                                .text_size(ScribbleType::MICRO)
                                .font_weight(FontWeight::BOLD)
                                .child(format!("JSON-RPC 2.0 · MCP {MCP_PROTOCOL_VERSION}")),
                        ),
                )
                .child(
                    div()
                        .p(px(10.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.surface_muted)
                        .border_1()
                        .border_color(palette.subtle_border)
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.ink)
                        .child("cue-gpui --mcp   (4 MB line cap · SafetyGate enforced)"),
                ),
        )
        // Keyboard shortcuts reference
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .p(px(14.0))
                .rounded(ScribbleType::RADIUS_CARD)
                .bg(palette.card)
                .border_2()
                .border_color(palette.border)
                .shadow(palette.hard_shadow(3.0))
                .child(
                    div()
                        .text_size(ScribbleType::HEADING)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .child("Keyboard Shortcuts Reference"),
                )
                .children(shortcuts.into_iter().map(|(keys, desc)| {
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .py(px(4.0))
                        .border_b_1()
                        .border_color(palette.subtle_border)
                        .child(
                            div()
                                .text_size(ScribbleType::CAPTION)
                                .text_color(palette.ink)
                                .child(desc),
                        )
                        .child(
                            div()
                                .px(px(8.0))
                                .py(px(2.0))
                                .rounded(ScribbleType::RADIUS_BADGE)
                                .bg(palette.surface_muted)
                                .border_1()
                                .border_color(palette.border)
                                .text_size(ScribbleType::MICRO)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child(keys),
                        )
                })),
        )
}

fn render_toggle_pill(
    id: &'static str,
    enabled: bool,
    danger: bool,
    palette: ScribblePalette,
    on_click: impl Fn(&gpui::ClickEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> gpui::Stateful<Div> {
    let active_bg = if danger {
        palette.vermilion
    } else {
        palette.emerald
    };

    div()
        .id(id)
        .cursor_pointer()
        .flex_shrink_0()
        .px(px(12.0))
        .py(px(6.0))
        .rounded(ScribbleType::RADIUS_PILL)
        .bg(if enabled {
            active_bg
        } else {
            palette.surface_muted
        })
        .text_color(if enabled {
            palette.on_accent
        } else {
            palette.ink
        })
        .border_2()
        .border_color(palette.border)
        .text_size(ScribbleType::CAPTION)
        .font_weight(FontWeight::BOLD)
        .on_click(on_click)
        .child(if enabled { "ON" } else { "OFF" })
}

fn render_api_key_card(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let state = &app.state;
    let is_focused = state.focused_input == Some(InputField::SettingsApiKey);
    let provider_label = state.provider.label();

    let display_key = if state.api_key_input.is_empty() {
        if is_focused {
            "│".to_string()
        } else {
            format!("Paste {provider_label} API key (click to focus, ⌘V to paste, Enter to save)")
        }
    } else if state.show_api_key {
        if is_focused {
            format!("{}│", state.api_key_input)
        } else {
            state.api_key_input.clone()
        }
    } else {
        let len = state.api_key_input.chars().count();
        let masked = "•".repeat(len.min(32));
        if is_focused {
            format!("{masked}│")
        } else {
            masked
        }
    };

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
                .items_center()
                .justify_between()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(ScribbleType::HEADING)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child(format!("{provider_label} API Key (OS Keychain)")),
                        )
                        .child(
                            div()
                                .text_size(ScribbleType::CAPTION)
                                .text_color(palette.muted_ink)
                                .child("Stored securely via OS Keychain / SecretStore — never written to settings.json."),
                        ),
                )
                .child(
                    div()
                        .px(px(8.0))
                        .py(px(3.0))
                        .rounded(ScribbleType::RADIUS_BADGE)
                        .bg(if state.api_key_configured {
                            palette.emerald_soft
                        } else {
                            palette.vermilion_soft
                        })
                        .text_color(if state.api_key_configured {
                            palette.emerald
                        } else {
                            palette.vermilion
                        })
                        .text_size(ScribbleType::MICRO)
                        .font_weight(FontWeight::BOLD)
                        .child(if state.api_key_configured {
                            "✓ Stored"
                        } else {
                            "Not Set"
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
                        .id("settings-api-key-input")
                        .cursor_text()
                        .flex_1()
                        .min_w_0()
                        .overflow_hidden()
                        .px(px(10.0))
                        .py(px(7.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.paper)
                        .border_2()
                        .border_color(if is_focused {
                            palette.vermilion
                        } else {
                            palette.border
                        })
                        .text_size(ScribbleType::CAPTION)
                        .text_color(if state.api_key_input.is_empty() && !is_focused {
                            palette.muted_ink
                        } else {
                            palette.ink
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.state.set_focused_input(Some(InputField::SettingsApiKey));
                            cx.notify();
                        }))
                        .child(display_key),
                )
                .child(
                    div()
                        .id("settings-api-key-toggle-show")
                        .cursor_pointer()
                        .flex_shrink_0()
                        .px(px(9.0))
                        .py(px(7.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.surface_muted)
                        .border_2()
                        .border_color(palette.border)
                        .text_size(ScribbleType::MICRO)
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.ink)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.state.show_api_key = !this.state.show_api_key;
                            cx.notify();
                        }))
                        .child(if state.show_api_key { "Hide" } else { "Show" }),
                )
                .child(
                    div()
                        .id("settings-api-key-save")
                        .cursor_pointer()
                        .flex_shrink_0()
                        .px(px(12.0))
                        .py(px(7.0))
                        .rounded(ScribbleType::RADIUS_CONTROL)
                        .bg(palette.emerald)
                        .text_color(palette.on_accent)
                        .border_2()
                        .border_color(palette.border)
                        .shadow(palette.hard_shadow(2.0))
                        .text_size(ScribbleType::CAPTION)
                        .font_weight(FontWeight::BOLD)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.save_api_key();
                            cx.notify();
                        }))
                        .child("Save to Keychain"),
                )
                .when(state.api_key_configured, |this| {
                    this.child(
                        div()
                            .id("settings-api-key-delete")
                            .cursor_pointer()
                            .flex_shrink_0()
                            .px(px(9.0))
                            .py(px(7.0))
                            .rounded(ScribbleType::RADIUS_CONTROL)
                            .bg(palette.card)
                            .border_2()
                            .border_color(palette.vermilion)
                            .text_size(ScribbleType::MICRO)
                            .font_weight(FontWeight::BOLD)
                            .text_color(palette.vermilion)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.delete_api_key();
                                cx.notify();
                            }))
                            .child("Remove"),
                    )
                }),
        )
        .when_some(state.api_key_status.as_ref(), |this, status| {
            this.child(
                div()
                    .text_size(ScribbleType::MICRO)
                    .text_color(palette.muted_ink)
                    .child(status.clone()),
            )
        })
}

fn render_stt_engine_card(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let stt = &app.state.stt_status;
    let is_local = stt.local_available;

    let detail_line = if is_local {
        let model_name = stt
            .model_path
            .as_deref()
            .and_then(|p| std::path::Path::new(p).file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("ggml model");
        let bin_path = stt.binary_path.as_deref().unwrap_or("whisper-cli");
        format!(
            "Using on-device {bin_path} with {model_name} (zero cloud cost, automatic cloud fallback)."
        )
    } else {
        let dir_hint = stt
            .models_dir
            .as_deref()
            .unwrap_or("~/Library/Application Support/Aere Cue/models");
        format!(
            "HybridSttProvider is using Cloud Whisper API. Install whisper-cli + a GGML model in {dir_hint} for offline local STT."
        )
    };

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
                .items_center()
                .justify_between()
                .gap(px(10.0))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .flex_1()
                        .min_w_0()
                        .child(
                            div()
                                .text_size(ScribbleType::HEADING)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child("Speech-to-Text Engine (HybridSttProvider)"),
                        )
                        .child(
                            div()
                                .text_size(ScribbleType::CAPTION)
                                .text_color(palette.muted_ink)
                                .child(detail_line),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .flex_shrink_0()
                        .child(
                            div()
                                .px(px(9.0))
                                .py(px(4.0))
                                .rounded(ScribbleType::RADIUS_BADGE)
                                .bg(if is_local {
                                    palette.emerald_soft
                                } else {
                                    palette.amber_soft
                                })
                                .border_1()
                                .border_color(if is_local {
                                    palette.emerald
                                } else {
                                    palette.amber
                                })
                                .text_size(ScribbleType::MICRO)
                                .font_weight(FontWeight::BOLD)
                                .text_color(if is_local {
                                    palette.emerald
                                } else {
                                    palette.amber
                                })
                                .child(if is_local {
                                    "✓ Local On-Device Whisper"
                                } else {
                                    "☁ Cloud Whisper API"
                                }),
                        )
                        .child(
                            div()
                                .id("voice-stt-rescan")
                                .cursor_pointer()
                                .px(px(9.0))
                                .py(px(4.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(palette.surface_muted)
                                .border_2()
                                .border_color(palette.border)
                                .text_size(ScribbleType::MICRO)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.refresh_stt_status();
                                    cx.notify();
                                }))
                                .child("Re-scan"),
                        ),
                ),
        )
}

fn render_updates_card(
    app: &ScribbleApp,
    palette: ScribblePalette,
    cx: &mut Context<ScribbleApp>,
) -> Div {
    let update_state = &app.state.update_state;
    let is_checking = matches!(update_state, UpdateCheckState::Checking);
    let badge_label = update_state.badge_label();

    let (badge_bg, badge_border, badge_fg) = match update_state {
        UpdateCheckState::UpToDate { .. } => {
            (palette.emerald_soft, palette.emerald, palette.emerald)
        }
        UpdateCheckState::UpdateAvailable { .. } => {
            (palette.vermilion, palette.border, palette.on_accent)
        }
        UpdateCheckState::Error(_) => {
            (palette.vermilion_soft, palette.vermilion, palette.vermilion)
        }
        UpdateCheckState::Checking => (palette.amber_soft, palette.amber, palette.amber),
        UpdateCheckState::Idle => (palette.surface_muted, palette.subtle_border, palette.ink),
    };

    let release_info = match update_state {
        UpdateCheckState::UpdateAvailable {
            release_url,
            asset_name,
            ..
        } => Some((release_url.clone(), asset_name.clone())),
        _ => None,
    };

    let error_detail = match update_state {
        UpdateCheckState::Error(msg) => Some(msg.clone()),
        _ => None,
    };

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
                .items_center()
                .justify_between()
                .gap(px(10.0))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .flex_1()
                        .min_w_0()
                        .child(
                            div()
                                .text_size(ScribbleType::HEADING)
                                .font_weight(FontWeight::BOLD)
                                .text_color(palette.ink)
                                .child("About & Updates"),
                        )
                        .child(
                            div()
                                .text_size(ScribbleType::CAPTION)
                                .text_color(palette.muted_ink)
                                .child(format!(
                                    "Aere Cue v{} · Checks GitHub Releases (sskarz/cue-rs).",
                                    env!("CARGO_PKG_VERSION")
                                )),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .flex_shrink_0()
                        .child(
                            div()
                                .px(px(9.0))
                                .py(px(4.0))
                                .rounded(ScribbleType::RADIUS_BADGE)
                                .bg(badge_bg)
                                .border_1()
                                .border_color(badge_border)
                                .text_size(ScribbleType::MICRO)
                                .font_weight(FontWeight::BOLD)
                                .text_color(badge_fg)
                                .child(badge_label),
                        )
                        .child(
                            div()
                                .id("general-check-updates")
                                .cursor_pointer()
                                .px(px(11.0))
                                .py(px(6.0))
                                .rounded(ScribbleType::RADIUS_CONTROL)
                                .bg(if is_checking {
                                    palette.surface_muted
                                } else {
                                    palette.ink
                                })
                                .text_color(if is_checking {
                                    palette.muted_ink
                                } else {
                                    palette.on_ink
                                })
                                .border_2()
                                .border_color(palette.border)
                                .shadow(palette.hard_shadow(2.0))
                                .text_size(ScribbleType::CAPTION)
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.check_for_updates();
                                    cx.notify();
                                }))
                                .child(if is_checking {
                                    "Checking…"
                                } else {
                                    "Check for Updates"
                                }),
                        ),
                ),
        )
        .when_some(release_info, |this, (release_url, asset_name)| {
            let url_to_open = release_url.clone();
            this.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .px(px(10.0))
                    .py(px(8.0))
                    .rounded(ScribbleType::RADIUS_CONTROL)
                    .bg(palette.vermilion_soft)
                    .border_1()
                    .border_color(palette.vermilion)
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .text_size(ScribbleType::CAPTION)
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(palette.ink)
                                    .child(format!("Package: {asset_name}")),
                            )
                            .child(
                                div()
                                    .text_size(ScribbleType::MICRO)
                                    .text_color(palette.vermilion)
                                    .child(release_url),
                            ),
                    )
                    .child(
                        div()
                            .id("general-open-release-url")
                            .cursor_pointer()
                            .flex_shrink_0()
                            .px(px(10.0))
                            .py(px(5.0))
                            .rounded(ScribbleType::RADIUS_CONTROL)
                            .bg(palette.vermilion)
                            .text_color(palette.on_accent)
                            .border_2()
                            .border_color(palette.border)
                            .text_size(ScribbleType::MICRO)
                            .font_weight(FontWeight::BOLD)
                            .on_click(cx.listener(move |this, _, _, _| {
                                this.open_external_url(url_to_open.clone());
                            }))
                            .child("Open Release →"),
                    ),
            )
        })
        .when_some(error_detail, |this, err| {
            this.child(
                div()
                    .text_size(ScribbleType::MICRO)
                    .text_color(palette.vermilion)
                    .child(err),
            )
        })
}
