//! `cue-gpui`: Cross-platform GPU-accelerated Aere Cue Scribble application powered by GPUI 0.3.0.
//!
//! Wires together:
//! - [`theme`]: Warm Paper (`#FAF8F5`) & Chalk on Slate (`#1C1B19`) Scribble token system
//! - [`mascot`]: Expressive, mouthless Cue vertical index-card mascot across all 8 [`cue_core::CuePose`] states
//! - [`hud`]: Dynamic Island / Notch-inspired floating Scribble HUD Bar (compact pill ↔ expanded panel)
//! - [`confirm_card`]: SafetyGate Confirm Card with unmistakable red Absolute Checkout Safeguard banner
//! - [`settings`]: Tabbed Scribble Settings (Privacy & Safety, General, Voice & Audio, MCP & Shortcuts)
//! - [`onboarding`]: 3-step Scribble onboarding wizard

mod app_state;
mod confirm_card;
mod hud;
mod mascot;
mod onboarding;
mod settings;
mod theme;

use gpui::{
    App, Application, Bounds, Context, FocusHandle, FontWeight, InteractiveElement, IntoElement,
    KeyDownEvent, ParentElement, Render, SharedString, StatefulInteractiveElement, Styled, Window,
    WindowBounds, WindowOptions, div, prelude::*, px, size,
};

use crate::app_state::{AppView, CueAppState};
use crate::confirm_card::render_confirm_card_view;
use crate::hud::render_hud_view;
use crate::onboarding::render_onboarding_view;
use crate::settings::render_settings_view;
use crate::theme::{ScribblePalette, ScribbleType};

/// Root GPUI view entity hosting the Aere Cue Scribble application.
pub struct ScribbleApp {
    pub state: CueAppState,
    focus_handle: FocusHandle,
}

impl ScribbleApp {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        Self {
            state: CueAppState::default(),
            focus_handle,
        }
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        let platform_mod = event.keystroke.modifiers.platform || event.keystroke.modifiers.control;
        if self.state.handle_key_shortcut(key, platform_mod) {
            cx.notify();
        }
    }
}

impl Render for ScribbleApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let palette = ScribblePalette::for_mode(self.state.settings.theme);
        let active_view = self.state.active_view;
        let has_pending_guard = self.state.pending_guard.is_some();

        div()
            .id("scribble-root")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_key_down))
            .size_full()
            .flex()
            .flex_col()
            .bg(palette.paper)
            .text_color(palette.ink)
            // Top chrome bar: Brand + view switcher tabs + theme toggle
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .px(px(20.0))
                    .py(px(14.0))
                    .bg(palette.card)
                    .border_b_2()
                    .border_color(palette.border)
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(1.0))
                            .child(
                                div()
                                    .text_size(ScribbleType::TITLE)
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(palette.ink)
                                    .child("Aere Cue · Scribble"),
                            )
                            .child(
                                div()
                                    .text_size(ScribbleType::MICRO)
                                    .text_color(palette.muted_ink)
                                    .child(format!(
                                        "GPUI 0.3 · cue-core SafetyGate · {}",
                                        cue_platform::current_os_name()
                                    )),
                            ),
                    )
                    // View switcher tabs
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .flex_wrap()
                            .items_center()
                            .gap(px(6.0))
                            .children(AppView::ALL.into_iter().map(|view| {
                                let selected = view == active_view;
                                let show_dot = view == AppView::ConfirmCard && has_pending_guard;
                                div()
                                    .id(SharedString::from(format!("nav-{}", view.label())))
                                    .cursor_pointer()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(6.0))
                                    .px(px(11.0))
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
                                    .border_color(if selected {
                                        palette.border
                                    } else {
                                        palette.subtle_border
                                    })
                                    .text_size(ScribbleType::CAPTION)
                                    .font_weight(FontWeight::BOLD)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.state.set_view(view);
                                        cx.notify();
                                    }))
                                    .child(view.label())
                                    .child(
                                        div()
                                            .text_size(ScribbleType::MICRO)
                                            .text_color(if selected {
                                                palette.on_ink
                                            } else {
                                                palette.muted_ink
                                            })
                                            .child(view.shortcut_hint()),
                                    )
                                    .when(show_dot, |this| {
                                        this.child(
                                            div()
                                                .w(px(7.0))
                                                .h(px(7.0))
                                                .rounded(px(4.0))
                                                .bg(palette.vermilion),
                                        )
                                    })
                            })),
                    )
                    // Quick theme toggle
                    .child(
                        div()
                            .id("top-theme-toggle")
                            .cursor_pointer()
                            .px(px(11.0))
                            .py(px(6.0))
                            .rounded(ScribbleType::RADIUS_CONTROL)
                            .bg(palette.surface_muted)
                            .border_2()
                            .border_color(palette.border)
                            .shadow(palette.hard_shadow(2.0))
                            .text_size(ScribbleType::CAPTION)
                            .font_weight(FontWeight::BOLD)
                            .text_color(palette.ink)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.state.toggle_theme();
                                cx.notify();
                            }))
                            .child(self.state.settings.theme.label()),
                    ),
            )
            // Main responsive view container
            .child(
                div()
                    .id("scribble-scroll-body")
                    .flex_1()
                    .overflow_y_scroll()
                    .px(px(22.0))
                    .py(px(18.0))
                    .child(
                        div()
                            .mx_auto()
                            .w_full()
                            .max_w(px(820.0))
                            .child(match active_view {
                                AppView::Hud => render_hud_view(self, cx),
                                AppView::ConfirmCard => render_confirm_card_view(self, cx),
                                AppView::Settings => render_settings_view(self, cx),
                                AppView::Onboarding => render_onboarding_view(self, cx),
                            }),
                    ),
            )
    }
}

fn main() {
    Application::with_platform(gpui_platform::current_platform(false)).run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(900.0), px(720.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |window, cx| cx.new(|cx| ScribbleApp::new(window, cx)),
        )
        .detach();
    });
}

#[cfg(test)]
mod tests {
    use cue_core::{CuePose, SafetyDecision, ThemeMode};

    use crate::app_state::{
        AppView, CueAppState, DemoAction, ModelProvider, OnboardingStep, SettingsTab,
    };

    #[test]
    fn pose_shortcuts_and_undo_work_across_all_eight_poses() {
        let mut state = CueAppState::default();
        assert_eq!(state.settings.pose, CuePose::Resting);

        for (i, expected_pose) in CuePose::ALL.into_iter().enumerate() {
            assert!(state.set_pose_by_number(i + 1));
            assert_eq!(state.settings.pose, expected_pose);
        }
        assert!(!state.set_pose_by_number(0));
        assert!(!state.set_pose_by_number(9));

        // Undo reverts Paused -> Error
        assert!(state.undo_last_action());
        assert_eq!(state.settings.pose, CuePose::Error);
    }

    #[test]
    fn hud_compact_toggle_pause_and_stop_transitions() {
        let mut state = CueAppState::default();
        assert!(state.hud_expanded);

        // Space toggles compact pill <-> expanded panel on HUD view
        assert!(state.handle_key_shortcut("space", false));
        assert!(!state.hud_expanded);
        assert!(state.handle_key_shortcut("space", false));
        assert!(state.hud_expanded);

        // Pause and Resume
        state.toggle_pause();
        assert_eq!(state.settings.pose, CuePose::Paused);
        state.toggle_pause();
        assert_eq!(state.settings.pose, CuePose::Resting);

        // Stop clears active pose and pending guard
        state.set_pose(CuePose::Acting);
        state.stop_action();
        assert_eq!(state.settings.pose, CuePose::Resting);
        assert!(state.pending_guard.is_none());
    }

    #[test]
    fn live_dangerously_bypasses_normal_risky_action_but_never_stripe_checkout() {
        let mut state = CueAppState::default();

        // Default safe mode: normal risky shell requires confirmation
        let normal_default = state.trigger_demo_action(DemoAction::NormalRiskyShell, true);
        assert!(matches!(
            normal_default,
            SafetyDecision::RequireConfirmation(r) if !r.is_absolute_checkout_safeguard
        ));
        assert_eq!(state.active_view, AppView::ConfirmCard);
        assert_eq!(state.settings.pose, CuePose::Confirming);

        // Deny via Escape shortcut
        assert!(state.handle_key_shortcut("escape", false));
        assert!(state.pending_guard.is_none());
        assert_eq!(state.settings.pose, CuePose::Resting);

        // Enable "I like to live dangerously" and disable confirm_risky_actions
        state.toggle_live_dangerously();
        state.toggle_confirm_risky_actions();
        assert!(state.settings.live_dangerously);
        assert!(!state.settings.confirm_risky_actions);

        // Normal risky shell is now BYPASSED (Allow)
        let normal_dangerous = state.trigger_demo_action(DemoAction::NormalRiskyShell, true);
        assert_eq!(normal_dangerous, SafetyDecision::Allow);
        assert!(state.pending_guard.is_none());
        assert_eq!(state.settings.pose, CuePose::Done);

        // Stripe checkout "Place order" is STILL ALWAYS GUARDED!
        let checkout_decision = state.trigger_demo_action(DemoAction::StripePlaceOrder, true);
        assert!(matches!(
            checkout_decision,
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));
        assert_eq!(state.active_view, AppView::ConfirmCard);
        assert_eq!(state.settings.pose, CuePose::Confirming);
        assert!(
            state
                .pending_guard
                .as_ref()
                .expect("pending checkout guard")
                .risk
                .is_absolute_checkout_safeguard
        );

        // User explicitly allows the checkout action
        assert!(state.allow_pending());
        assert!(state.pending_guard.is_none());
        assert_eq!(state.settings.pose, CuePose::Done);
    }

    #[test]
    fn hard_block_cannot_be_allowed_only_dismissed() {
        let mut state = CueAppState::default();
        state.toggle_live_dangerously();

        let decision = state.trigger_demo_action(DemoAction::KeychainHardBlock, true);
        assert!(matches!(decision, SafetyDecision::HardBlock(r) if r.hard_blocked));
        assert_eq!(state.settings.pose, CuePose::Error);

        // Cannot allow a hard-blocked action
        assert!(!state.allow_pending());
        assert!(state.pending_guard.is_some());

        // Dismiss via deny_pending clears it
        assert!(state.deny_pending());
        assert!(state.pending_guard.is_none());
        assert_eq!(state.settings.pose, CuePose::Resting);
    }

    #[test]
    fn settings_and_onboarding_state_transitions() {
        let mut state = CueAppState::default();

        // Settings tabs & General controls
        state.set_settings_tab(SettingsTab::General);
        assert_eq!(state.settings_tab, SettingsTab::General);

        state.toggle_theme();
        assert_eq!(state.settings.theme, ThemeMode::ChalkOnSlate);

        state.select_provider(ModelProvider::Google);
        assert_eq!(state.provider, ModelProvider::Google);
        assert_eq!(state.selected_model, "gemini-2.5-pro");

        state.adjust_daily_limit(10);
        assert_eq!(state.daily_spending_limit_usd, 35);
        state.adjust_daily_limit(-1000);
        assert_eq!(state.daily_spending_limit_usd, 5);

        // Onboarding 3-step progression
        state.set_view(AppView::Onboarding);
        assert_eq!(state.onboarding_step, OnboardingStep::Welcome);
        state.next_onboarding_step();
        assert_eq!(state.onboarding_step, OnboardingStep::PermissionsAndApi);
        state.next_onboarding_step();
        assert_eq!(state.onboarding_step, OnboardingStep::Ready);
        state.next_onboarding_step();
        assert!(state.onboarding_completed);
        assert_eq!(state.active_view, AppView::Hud);
        assert_eq!(state.settings.pose, CuePose::Done);

        // View shortcuts
        assert!(state.handle_key_shortcut("3", true));
        assert_eq!(state.active_view, AppView::Settings);
        assert!(state.handle_key_shortcut("t", true));
        assert_eq!(state.settings.theme, ThemeMode::WarmPaper);
    }
}
