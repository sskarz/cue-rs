//! `cue-gpui`: Cross-platform GPU-accelerated Aere Cue Scribble application powered by GPUI 0.3.0.
//!
//! CLI modes:
//! - `cue-gpui --mcp`: Runs `cue_core::mcp::McpServer` over stdin/stdout with persisted `ConfigStore` settings
//! - `cue-gpui --version`: Prints `Aere Cue <version> (cue-rs)` and exits 0
//! - `cue-gpui` (default): Launches the GPUI Scribble window wired to the live Tokio runtime
//!
//! Wires together:
//! - [`runtime`]: Live Tokio runtime bridge (`ConfigStore`, OS Keychain, `CueAudioPlayer`, `Orchestrator`)
//! - [`theme`]: Warm Paper (`#FAF8F5`) & Chalk on Slate (`#1C1B19`) Scribble token system
//! - [`mascot`]: Expressive, mouthless Cue vertical index-card mascot across all 8 [`cue_core::CuePose`] states
//! - [`hud`]: Dynamic Island / Notch-inspired floating Scribble HUD Bar with live task prompt & log
//! - [`confirm_card`]: SafetyGate Confirm Card with unmistakable red Absolute Checkout Safeguard banner
//! - [`settings`]: Tabbed Scribble Settings (Privacy & Safety, General + Keychain API Key, Voice & Audio, MCP)
//! - [`onboarding`]: 3-step Scribble onboarding wizard

mod app_state;
mod confirm_card;
mod hud;
mod mascot;
mod onboarding;
mod runtime;
mod settings;
mod theme;

use std::io;
use std::sync::mpsc;
use std::time::Duration;

use cue_audio::cues::TactileCue;
use cue_core::{ConfigStore, CuePose, McpServer, SafetyDecision, ThemeMode};
use cue_platform::{
    SystemTrayController, TrayCommand, TrayState, apply_to_front_app_windows, default_system_tray,
    tray_pose_label,
};
use gpui::{
    App, Application, Bounds, Context, FocusHandle, FontWeight, InteractiveElement, IntoElement,
    KeyDownEvent, ParentElement, Render, SharedString, StatefulInteractiveElement, Styled,
    TitlebarOptions, Window, WindowBounds, WindowOptions, div, prelude::*, px, size,
};

use crate::app_state::{
    AppView, CueAppState, DemoAction, InputField, ModelProvider, UpdateCheckState,
};
use crate::confirm_card::render_confirm_card_view;
use crate::hud::render_hud_view;
use crate::onboarding::render_onboarding_view;
use crate::runtime::{RuntimeBridge, RuntimeCommand, RuntimeEvent, UpdateCheckResult};
use crate::settings::render_settings_view;
use crate::theme::{ScribblePalette, ScribbleType};

const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Builds the canonical [`TrayState`] for the OS menu bar / system tray from [`CueAppState`].
pub fn tray_state_from_app(state: &CueAppState) -> TrayState {
    let pose = state.settings.pose;
    TrayState {
        pose,
        live_dangerously: state.settings.live_dangerously,
        tooltip: format!("Aere Cue — {}", tray_pose_label(pose)),
    }
}

/// Root GPUI view entity hosting the Aere Cue Scribble application.
pub struct ScribbleApp {
    pub state: CueAppState,
    runtime: RuntimeBridge,
    system_tray: Box<dyn SystemTrayController>,
    tray_rx: mpsc::Receiver<TrayCommand>,
    focus_handle: FocusHandle,
}

impl ScribbleApp {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        let runtime = RuntimeBridge::spawn_default();
        let state = CueAppState::default();

        // Install native OS menu bar / system tray controller on the main UI thread.
        let system_tray = default_system_tray();
        let (tray_tx, tray_rx) = mpsc::channel();
        let _ = system_tray.start(Box::new(move |cmd| {
            let _ = tray_tx.send(cmd);
        }));
        let _ = system_tray.update_state(tray_state_from_app(&state));

        // Poll RuntimeEvents & TrayCommands on a light 33ms cadence.
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(33))
                    .await;
                let keep_going = this
                    .update(cx, |app, cx| {
                        let mut changed = false;
                        let events = app.runtime.drain_events();
                        if !events.is_empty() {
                            for ev in events {
                                app.apply_runtime_event(ev);
                            }
                            changed = true;
                        }
                        let mut tray_cmds = Vec::new();
                        while let Ok(cmd) = app.tray_rx.try_recv() {
                            tray_cmds.push(cmd);
                        }
                        if !tray_cmds.is_empty() {
                            for cmd in tray_cmds {
                                app.handle_tray_command(cmd, cx);
                            }
                            changed = true;
                        }
                        if changed {
                            cx.notify();
                        }
                    })
                    .is_ok();
                if !keep_going {
                    break;
                }
            }
        })
        .detach();

        Self {
            state,
            runtime,
            system_tray,
            tray_rx,
            focus_handle,
        }
    }

    fn sync_system_tray(&self) {
        let next = tray_state_from_app(&self.state);
        if self.system_tray.state() != next {
            let _ = self.system_tray.update_state(next);
        }
    }

    fn handle_tray_command(&mut self, command: TrayCommand, cx: &mut Context<Self>) {
        match command {
            TrayCommand::ShowHud => {
                self.state.set_view(AppView::Hud);
                cx.activate(true);
            }
            TrayCommand::ToggleHud => {
                self.state.toggle_hud_expanded();
                cx.activate(true);
            }
            TrayCommand::ToggleListen => {
                let next_pose = if self.state.settings.pose == CuePose::Listening {
                    CuePose::Resting
                } else {
                    CuePose::Listening
                };
                self.set_pose_live(next_pose);
            }
            TrayCommand::ToggleLiveDangerously => {
                self.toggle_live_dangerously();
            }
            TrayCommand::OpenSettings => {
                self.state.set_view(AppView::Settings);
                cx.activate(true);
            }
            TrayCommand::Quit => {
                let _ = self.system_tray.stop();
                cx.quit();
            }
        }
    }

    fn apply_runtime_event(&mut self, event: RuntimeEvent) {
        match event {
            RuntimeEvent::ConfigLoaded {
                settings,
                prefs,
                api_key_configured,
                has_accessibility,
                stt_status,
            } => {
                self.state.apply_loaded_config(
                    settings,
                    prefs,
                    api_key_configured,
                    has_accessibility,
                    stt_status,
                );
                self.sync_system_tray();
                if self.state.always_on_top_hud {
                    let _ = apply_to_front_app_windows(true);
                }
                self.state.push_log(format!(
                    "Loaded settings · {} ({})",
                    self.state.provider.label(),
                    self.state.selected_model
                ));
            }
            RuntimeEvent::SttStatus(stt_status) => {
                self.state.stt_status = stt_status;
            }
            RuntimeEvent::UpdateCheckFinished(result) => {
                let log_msg = match &result {
                    UpdateCheckResult::UpToDate { current_version } => {
                        format!("Updates: Up to date (v{current_version})")
                    }
                    UpdateCheckResult::UpdateAvailable {
                        tag_name,
                        release_url,
                        ..
                    } => format!("Updates: Update available: {tag_name} ({release_url})"),
                    UpdateCheckResult::Error(err) => format!("Update check failed: {err}"),
                };
                self.state.apply_update_result(result);
                self.state.push_log(log_msg);
            }
            RuntimeEvent::ApiKeyStatus {
                provider,
                configured,
                message,
            } => {
                if provider == self.state.provider {
                    self.state.api_key_configured = configured;
                }
                self.state.api_key_status = Some(message.clone());
                self.state.push_log(message);
            }
            RuntimeEvent::PoseChanged(pose) => {
                self.state.settings.pose = pose;
                if !self.state.task_running {
                    self.state.status_message = pose.status_line().to_string();
                }
                self.sync_system_tray();
            }
            RuntimeEvent::Log { message } => {
                self.state.status_message = message.clone();
                self.state.push_log(message);
            }
            RuntimeEvent::ConfirmationRequired {
                request_id,
                step,
                risk,
            } => {
                self.state.set_live_pending_guard(request_id, step, risk);
                self.sync_system_tray();
            }
            RuntimeEvent::TaskStarted { prompt } => {
                self.state.task_running = true;
                self.state.status_message = format!("Working on: {prompt}");
                self.state.push_log(format!("Prompt: {prompt}"));
            }
            RuntimeEvent::TaskFinished { ok, summary } => {
                self.state.task_running = false;
                self.state.status_message = summary.clone();
                self.state.last_decision_summary = Some(summary);
                if ok {
                    self.state.settings.pose = CuePose::Done;
                }
                self.sync_system_tray();
            }
        }
    }

    pub fn persist_config(&self) {
        self.runtime.send(RuntimeCommand::SaveConfig {
            settings: self.state.settings.clone(),
            prefs: self.state.ui_preferences(),
        });
    }

    pub fn set_pose_live(&mut self, pose: CuePose) {
        self.state.set_pose(pose);
        self.sync_system_tray();
        self.runtime.send(RuntimeCommand::PlayPoseCue(pose));
        self.persist_config();
    }

    pub fn toggle_theme(&mut self) {
        self.state.toggle_theme();
        self.persist_config();
    }

    pub fn set_theme(&mut self, mode: ThemeMode) {
        self.state.set_theme(mode);
        self.persist_config();
    }

    pub fn toggle_confirm_risky_actions(&mut self) {
        self.state.toggle_confirm_risky_actions();
        self.persist_config();
    }

    pub fn toggle_live_dangerously(&mut self) {
        self.state.toggle_live_dangerously();
        self.sync_system_tray();
        self.persist_config();
    }

    pub fn toggle_pause(&mut self) {
        self.state.toggle_pause();
        self.sync_system_tray();
        self.runtime
            .send(RuntimeCommand::PlayPoseCue(self.state.settings.pose));
        self.persist_config();
    }

    pub fn undo_last_action(&mut self) {
        if self.state.undo_last_action() {
            self.sync_system_tray();
        }
    }

    pub fn next_onboarding_step(&mut self) {
        self.state.next_onboarding_step();
        self.sync_system_tray();
    }

    pub fn select_provider(&mut self, provider: ModelProvider) {
        self.state.select_provider(provider);
        self.persist_config();
        self.runtime.send(RuntimeCommand::CheckApiKey { provider });
    }

    pub fn select_model(&mut self, model: impl Into<String>) {
        self.state.select_model(model);
        self.persist_config();
    }

    pub fn adjust_daily_limit(&mut self, delta: i32) {
        self.state.adjust_daily_limit(delta);
        self.persist_config();
    }

    pub fn toggle_wake_word(&mut self) {
        self.state.wake_word_enabled = !self.state.wake_word_enabled;
        self.persist_config();
    }

    pub fn cycle_push_to_talk_shortcut(&mut self) {
        self.state.cycle_push_to_talk_shortcut();
        self.persist_config();
    }

    pub fn toggle_tactile_cues(&mut self) {
        self.state.tactile_cues_enabled = !self.state.tactile_cues_enabled;
        self.persist_config();
    }

    pub fn play_tactile_cue(&self, cue: TactileCue) {
        self.runtime.send(RuntimeCommand::PlayCue(cue));
    }

    pub fn toggle_always_on_top(&mut self) {
        let enabled = self.state.toggle_always_on_top_hud();
        // Promote or restore the live macOS GPUI NSWindow on the main UI thread.
        if let Err(err) = apply_to_front_app_windows(enabled) {
            self.state.push_log(format!("Floating HUD warning: {err}"));
        }
        self.runtime.send(RuntimeCommand::SetAlwaysOnTop(enabled));
        self.persist_config();
    }

    pub fn refresh_stt_status(&self) {
        self.runtime.send(RuntimeCommand::RefreshSttStatus);
    }

    pub fn check_for_updates(&mut self) {
        self.state.update_state = UpdateCheckState::Checking;
        self.runtime.send(RuntimeCommand::CheckForUpdates);
    }

    pub fn open_external_url(&self, url: String) {
        self.runtime.send(RuntimeCommand::OpenUrl(url));
    }

    pub fn save_api_key(&mut self) {
        let key = std::mem::take(&mut self.state.api_key_input);
        self.state.set_focused_input(None);
        self.runtime.send(RuntimeCommand::SaveApiKey {
            provider: self.state.provider,
            api_key: key,
        });
    }

    pub fn delete_api_key(&mut self) {
        self.runtime.send(RuntimeCommand::DeleteApiKey {
            provider: self.state.provider,
        });
    }

    pub fn submit_prompt(&mut self) {
        let prompt = self.state.prompt_input.trim().to_string();
        if prompt.is_empty() {
            self.state.status_message = "Type a task in the prompt bar first.".to_string();
            return;
        }
        self.state.prompt_input.clear();
        self.state.set_focused_input(None);
        self.state.task_running = true;
        self.runtime.send(RuntimeCommand::RunTask {
            prompt,
            settings: self.state.settings.clone(),
            prefs: self.state.ui_preferences(),
        });
    }

    pub fn stop_task(&mut self) {
        self.state.task_running = false;
        self.state.stop_action();
        self.sync_system_tray();
        self.runtime.send(RuntimeCommand::StopTask);
    }

    pub fn trigger_demo_action(&mut self, action: DemoAction, open_confirm_view: bool) {
        let decision = self.state.trigger_demo_action(action, open_confirm_view);
        self.sync_system_tray();
        match decision {
            SafetyDecision::Allow => self.runtime.send(RuntimeCommand::PlayCue(TactileCue::Done)),
            SafetyDecision::RequireConfirmation(_) => self
                .runtime
                .send(RuntimeCommand::PlayCue(TactileCue::Confirm)),
            SafetyDecision::HardBlock(_) => self
                .runtime
                .send(RuntimeCommand::PlayCue(TactileCue::Error)),
        }
    }

    pub fn allow_pending(&mut self) {
        let (handled, req_id) = self.state.allow_pending_with_request_id();
        if !handled {
            return;
        }
        self.sync_system_tray();
        if let Some(request_id) = req_id {
            self.runtime.send(RuntimeCommand::ResolveConfirmation {
                request_id,
                approved: true,
                reason: None,
            });
        } else {
            self.runtime.send(RuntimeCommand::PlayCue(TactileCue::Done));
        }
    }

    pub fn deny_pending(&mut self) {
        let (handled, req_id) = self.state.deny_pending_with_request_id();
        if !handled {
            return;
        }
        self.sync_system_tray();
        self.runtime
            .send(RuntimeCommand::PlayCue(TactileCue::Abort));
        if let Some(request_id) = req_id {
            self.runtime.send(RuntimeCommand::ResolveConfirmation {
                request_id,
                approved: false,
                reason: Some("Denied by user on Confirm Card".to_string()),
            });
        }
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        let platform_mod = event.keystroke.modifiers.platform || event.keystroke.modifiers.control;

        // If a text input is focused, route typing, paste, backspace, enter, and escape there first.
        if let Some(field) = self.state.focused_input {
            if platform_mod && key.eq_ignore_ascii_case("v") {
                if let Some(item) = cx.read_from_clipboard()
                    && let Some(text) = item.text()
                    && self.state.paste_into_focused_input(&text)
                {
                    cx.notify();
                }
                return;
            }
            match key {
                "escape" => {
                    self.state.set_focused_input(None);
                    cx.notify();
                    return;
                }
                "enter" => {
                    match field {
                        InputField::HudPrompt => self.submit_prompt(),
                        InputField::SettingsApiKey => self.save_api_key(),
                    }
                    cx.notify();
                    return;
                }
                "backspace" => {
                    let target = match field {
                        InputField::HudPrompt => &mut self.state.prompt_input,
                        InputField::SettingsApiKey => &mut self.state.api_key_input,
                    };
                    target.pop();
                    cx.notify();
                    return;
                }
                "space" if !platform_mod => {
                    if field == InputField::HudPrompt {
                        self.state.prompt_input.push(' ');
                        cx.notify();
                    }
                    return;
                }
                _ if !platform_mod && !event.keystroke.modifiers.alt => {
                    if let Some(ch) = event.keystroke.key_char.as_deref() {
                        if !ch.is_empty() && !ch.chars().all(char::is_control) {
                            match field {
                                InputField::HudPrompt => self.state.prompt_input.push_str(ch),
                                InputField::SettingsApiKey => {
                                    self.state.api_key_input.push_str(ch.trim())
                                }
                            }
                            cx.notify();
                            return;
                        }
                    } else if key.chars().count() == 1 {
                        let ch = key.chars().next().unwrap();
                        if !ch.is_control() {
                            match field {
                                InputField::HudPrompt => self.state.prompt_input.push(ch),
                                InputField::SettingsApiKey => self.state.api_key_input.push(ch),
                            }
                            cx.notify();
                            return;
                        }
                    }
                }
                _ => {}
            }
        }

        if key == "escape" {
            if self.state.pending_guard.is_some() {
                self.deny_pending();
            } else {
                self.stop_task();
            }
            cx.notify();
            return;
        }

        let prev_pose = self.state.settings.pose;
        let prev_theme = self.state.settings.theme;
        let prev_live_dangerously = self.state.settings.live_dangerously;
        if self.state.handle_key_shortcut(key, platform_mod) {
            if self.state.settings.pose != prev_pose {
                self.runtime
                    .send(RuntimeCommand::PlayPoseCue(self.state.settings.pose));
            }
            if self.state.settings.pose != prev_pose
                || self.state.settings.live_dangerously != prev_live_dangerously
            {
                self.sync_system_tray();
            }
            if self.state.settings.theme != prev_theme
                || self.state.settings.live_dangerously != prev_live_dangerously
            {
                self.persist_config();
            }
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
                                        "GPUI 0.3 · Live Runtime · {}",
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
                                this.toggle_theme();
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

/// CLI launch mode parsed from process arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CliMode {
    Gui,
    Mcp,
    Version,
}

fn parse_cli_mode<I, S>(args: I) -> CliMode
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    for arg in args.into_iter().skip(1) {
        match arg.as_ref() {
            "--mcp" => return CliMode::Mcp,
            "--version" | "-V" => return CliMode::Version,
            _ => {}
        }
    }
    CliMode::Gui
}

fn run_mcp_stdio() -> io::Result<()> {
    let settings = ConfigStore::for_default_location()
        .map(|store| store.load_or_default())
        .unwrap_or_default();
    let mut server = McpServer::new(settings);
    let stdin = io::stdin();
    let stdout = io::stdout();
    server.run_stdio(stdin.lock(), stdout.lock())
}

fn main() {
    match parse_cli_mode(std::env::args()) {
        CliMode::Version => {
            println!("Aere Cue {APP_VERSION} (cue-rs)");
        }
        CliMode::Mcp => {
            if let Err(err) = run_mcp_stdio() {
                eprintln!("cue-gpui --mcp error: {err}");
                std::process::exit(1);
            }
        }
        CliMode::Gui => {
            Application::with_platform(gpui_platform::current_platform(false)).run(
                |cx: &mut App| {
                    cx.activate(true);
                    let bounds = Bounds::centered(None, size(px(900.0), px(740.0)), cx);
                    cx.open_window(
                        WindowOptions {
                            window_bounds: Some(WindowBounds::Windowed(bounds)),
                            titlebar: Some(TitlebarOptions {
                                title: Some("Aere Cue".into()),
                                ..Default::default()
                            }),
                            focus: true,
                            ..Default::default()
                        },
                        |window, cx| cx.new(|cx| ScribbleApp::new(window, cx)),
                    )
                    .detach();
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use cue_core::{CuePose, SafetyDecision, ThemeMode};

    use super::{CliMode, parse_cli_mode};
    use crate::app_state::{
        AppView, CueAppState, DemoAction, InputField, ModelProvider, OnboardingStep, SettingsTab,
    };

    #[test]
    fn cli_mode_parses_mcp_version_and_gui() {
        assert_eq!(parse_cli_mode(["cue-gpui"]), CliMode::Gui);
        assert_eq!(parse_cli_mode(["cue-gpui", "--mcp"]), CliMode::Mcp);
        assert_eq!(parse_cli_mode(["cue-gpui", "--version"]), CliMode::Version);
        assert_eq!(parse_cli_mode(["cue-gpui", "-V"]), CliMode::Version);
    }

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
    fn settings_input_paste_and_onboarding_state_transitions() {
        let mut state = CueAppState::default();

        // Focused prompt & API key paste helpers
        state.set_focused_input(Some(InputField::HudPrompt));
        assert!(state.paste_into_focused_input("Summarize\nmy screen"));
        assert_eq!(state.prompt_input, "Summarize my screen");

        state.set_focused_input(Some(InputField::SettingsApiKey));
        assert!(state.paste_into_focused_input("  sk-ant-demo-123  "));
        assert_eq!(state.api_key_input, "sk-ant-demo-123");

        // Always-on-top toggle
        assert!(!state.always_on_top_hud);
        assert!(state.toggle_always_on_top_hud());
        assert!(state.always_on_top_hud);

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

        // View & quick shortcuts (Cmd+3, Cmd+T, plain T, plain D)
        assert!(state.handle_key_shortcut("3", true));
        assert_eq!(state.active_view, AppView::Settings);
        assert!(state.handle_key_shortcut("t", true));
        assert_eq!(state.settings.theme, ThemeMode::WarmPaper);
        assert!(state.handle_key_shortcut("t", false));
        assert_eq!(state.settings.theme, ThemeMode::ChalkOnSlate);
        assert!(!state.settings.live_dangerously);
        assert!(state.handle_key_shortcut("d", false));
        assert!(state.settings.live_dangerously);
    }

    #[test]
    fn tray_state_syncs_pose_and_live_dangerously_with_controller() {
        use cue_platform::{MockSystemTray, SystemTrayController, format_tray_title};

        let mut state = CueAppState::default();
        let tray = MockSystemTray::new();
        tray.start(Box::new(|_| {})).unwrap();

        let initial = super::tray_state_from_app(&state);
        tray.update_state(initial).unwrap();
        assert_eq!(tray.state().pose, CuePose::Resting);
        assert!(!tray.state().live_dangerously);
        assert_eq!(format_tray_title(&tray.state()), "Cue ◦");

        state.set_pose(CuePose::Acting);
        state.toggle_live_dangerously();
        tray.update_state(super::tray_state_from_app(&state))
            .unwrap();
        assert_eq!(tray.state().pose, CuePose::Acting);
        assert!(tray.state().live_dangerously);
        assert_eq!(format_tray_title(&tray.state()), "Cue ▸⚡");
    }

    #[test]
    fn update_check_state_formats_up_to_date_and_available_badges() {
        use crate::app_state::UpdateCheckState;
        use crate::runtime::UpdateCheckResult;

        let mut state = CueAppState::default();
        assert_eq!(
            state.update_state.badge_label(),
            format!("v{}", env!("CARGO_PKG_VERSION"))
        );

        state.apply_update_result(UpdateCheckResult::UpToDate {
            current_version: "0.1.0-alpha".to_string(),
        });
        assert_eq!(
            state.update_state.badge_label(),
            "Up to date (v0.1.0-alpha)"
        );

        state.apply_update_result(UpdateCheckResult::UpdateAvailable {
            tag_name: "v0.2.0".to_string(),
            release_url: "https://github.com/sskarz/cue-rs/releases/tag/v0.2.0".to_string(),
            asset_name: "Cue-v0.2.0-macos-arm64.dmg".to_string(),
        });
        assert_eq!(state.update_state.badge_label(), "Update available: v0.2.0");
        assert!(matches!(
            state.update_state,
            UpdateCheckState::UpdateAvailable { ref release_url, .. }
                if release_url == "https://github.com/sskarz/cue-rs/releases/tag/v0.2.0"
        ));
    }
}
