//! `cue-gpui`: Cross-platform GPU-accelerated Aere Cue Scribble application powered by GPUI 0.3.0.
//!
//! Launch modes:
//! - `cue-gpui` (default): **Aere Cue ambient mode** — a menu-bar-only (`LSUIElement`) app that opens
//!   a compact, borderless, always-on-top, non-activating floating Scribble pill centered under the
//!   macOS notch / menu bar. It resizes tightly as it expands, attaches Confirm Cards directly
//!   underneath, and hosts Settings / first-run Onboarding in their own standard windows.
//! - `cue-gpui --dev`: developer harness (tabbed HUD / Confirm Card / Settings / Onboarding views,
//!   `1–8` pose preview, Interactive SafetyGate Demo, live runtime log).
//! - `cue-gpui --mcp`: Runs `cue_core::mcp::McpServer` over stdin/stdout with persisted `ConfigStore` settings
//! - `cue-gpui --version`: Prints `Aere Cue <version> (cue-rs)` and exits 0

mod app_state;
mod confirm_card;
mod hud;
mod mascot;
mod menu_popover;
mod motion;
mod onboarding;
mod runtime;
mod settings;
mod theme;
mod update_card;

use std::io;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use cue_audio::cues::TactileCue;
use cue_audio::{
    ControllerEvent, CpalAudioCapture, FallbackSttProvider, HybridSttProvider, ListeningMode,
    LocalWhisperStt, NativeOsStt, ParakeetHybridStt, ParakeetLocalStt, ParakeetModelChoice,
    SileroVadController, VoiceActivityDetector, VoiceController, WhisperApiStt,
};
use cue_core::{
    ConfigStore, CuePose, McpServer, SafetyDecision, ThemeMode, UpdatePhase, UpdateSnapshot,
};
use cue_platform::hotkeys::{HotkeyEvent, HotkeyListener, default_hotkey_listener};
use cue_platform::{
    NotchGeometry, RectF, SystemTrayController, TrayCommand, TrayState, apply_to_front_app_windows,
    apply_window_titlebar_theme, default_backend, default_system_tray, mouse_location,
    notch_geometry, position_hud_window_by_title, sync_window_titlebar_themes, tray_pose_label,
};
use futures::StreamExt;
use gpui::{
    App, Application, Bounds, ClipboardItem, Context, DisplayId, Entity, FocusHandle, FontWeight,
    InteractiveElement, IntoElement, KeyDownEvent, MouseDownEvent, ParentElement, Render,
    ScrollHandle, SharedString, StatefulInteractiveElement, Styled, Subscription, TitlebarOptions,
    Window, WindowBackgroundAppearance, WindowBounds, WindowKind, WindowOptions, div, point,
    prelude::*, px, size,
};
use tokio::sync::mpsc as tokio_mpsc;

use crate::app_state::{
    AppView, CueAppState, DemoAction, EffortLevel, HotkeyStatus, HudAnimationState,
    IDLE_POLL_INTERVAL_MS, IDLE_WAIT_INTERVAL_MS, InputField, MAX_ANIMATION_DT, ModelProvider,
    SettingsDestination, onboarding_completed_on_disk, parse_estimated_model_cost,
    persist_onboarding_completed,
};
use crate::confirm_card::{attached_confirm_card_height, render_confirm_card_view};
use crate::hud::{
    HUD_SHADOW_PAD_BOTTOM, ambient_expanded, ambient_hover_surface_size, ambient_reply_display,
    ambient_surface_size, ambient_window_size, ambient_window_size_animated, bar_target_size,
    hud_top_inset, render_ambient_hud, render_hud_view, resolve_ambient_window_size,
};
use crate::menu_popover::{popover_placement, popover_window_size_for_state, render_menu_popover};
use crate::onboarding::render_onboarding_view;
use crate::runtime::{RuntimeBridge, RuntimeCommand, RuntimeEvent, UiWake};
use crate::settings::render_settings_view;
use crate::theme::{ScribblePalette, ScribbleType};
use crate::update_card::UpdateCardAction;

const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Native window title of the floating ambient pill (also used to locate its `NSWindow`).
pub const HUD_WINDOW_TITLE: &str = "Aere Cue HUD";
/// Native window title of the borderless Scribble menu bar popover window.
pub const POPOVER_WINDOW_TITLE: &str = "Aere Cue Menu";
/// Native window title of the `--dev` developer harness window.
pub const DEV_WINDOW_TITLE: &str = "Aere Cue: Developer Harness";

/// Standard auxiliary and developer window titles that receive native titlebar theming.
/// The borderless floating HUD (`HUD_WINDOW_TITLE`) and menu bar popover (`POPOVER_WINDOW_TITLE`)
/// are intentionally excluded so HUD chrome is never touched.
pub(crate) const THEMED_TITLEBAR_WINDOWS: &[&str] =
    &["Cue Settings", "Welcome to Cue", DEV_WINDOW_TITLE];

/// Returns `(is_dark, paper_rgb_u24)` for native OS titlebar theming matching [`ScribblePalette`].
pub(crate) const fn titlebar_theme_for_mode(mode: ThemeMode) -> (bool, u32) {
    match mode {
        ThemeMode::WarmPaper => (false, 0xF7_F5_EF),
        ThemeMode::ChalkOnSlate => (true, 0x14_14_13),
    }
}

fn apply_titlebar_theme_for_title(title: &str, mode: ThemeMode) {
    let (is_dark, bg_rgb) = titlebar_theme_for_mode(mode);
    let _ = apply_window_titlebar_theme(title, is_dark, bg_rgb);
}

fn sync_all_themed_titlebars(mode: ThemeMode) {
    let (is_dark, bg_rgb) = titlebar_theme_for_mode(mode);
    let _ = sync_window_titlebar_themes(THEMED_TITLEBAR_WINDOWS, is_dark, bg_rgb);
}

/// Validates that an external URL opened from Cue UI uses an allowlisted scheme
/// (`https://`, `http://`, macOS System Settings `x-apple.systempreferences:`, or Windows
/// `ms-settings:`) with no control characters, whitespace, or leading-dash flags.
pub(crate) fn is_safe_external_url(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('-')
        || trimmed
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if let Some(rest) = lower
        .strip_prefix("https://")
        .or_else(|| lower.strip_prefix("http://"))
    {
        let host = rest.split(['/', '?', '#']).next().unwrap_or("");
        return !host.is_empty() && !host.starts_with('.') && !host.contains('@');
    }
    lower.starts_with("x-apple.systempreferences:") || lower.starts_with("ms-settings:")
}

/// Builds the canonical [`TrayState`] for the OS menu bar / system tray from [`CueAppState`].
pub fn tray_state_from_app(state: &CueAppState) -> TrayState {
    // Mirror the popover's live mascot pose: listening off or Paused shows the sleeping icon.
    let pose = state.popover_mascot_pose();
    TrayState {
        pose,
        live_dangerously: state.settings.live_dangerously,
        tooltip: format!("Aere Cue - {}", tray_pose_label(pose)),
    }
}

/// One HUD activity-log line when the updater moves to a different phase (progress updates and
/// identical snapshots produce no line, so the log stays quiet while a download streams).
fn update_log_line(previous_phase_id: &str, next: &UpdateSnapshot) -> Option<String> {
    if next.phase.id() == previous_phase_id {
        return None;
    }
    Some(match &next.phase {
        UpdatePhase::Idle => "Updates: dismissed".to_string(),
        UpdatePhase::Checking => "Updates: Looking for a newer release…".to_string(),
        UpdatePhase::UpToDate { .. } => format!(
            "Updates: Up to date (v{})",
            crate::app_state::CURRENT_APP_VERSION
        ),
        UpdatePhase::Available { release } => format!(
            "Updates: {} is available ({})",
            update_card::release_display_name(release),
            release.html_url
        ),
        UpdatePhase::Downloading { release, .. } => format!(
            "Updates: Downloading {}",
            update_card::release_display_name(release)
        ),
        UpdatePhase::Verifying { release } => format!(
            "Updates: Verifying {}",
            update_card::release_display_name(release)
        ),
        UpdatePhase::ReadyToInstall { release, .. } => format!(
            "Updates: {} is ready. Install & Restart when you're ready.",
            update_card::release_display_name(release)
        ),
        UpdatePhase::Installing => "Updates: Installing and restarting Cue…".to_string(),
        UpdatePhase::Error(message) => format!("Update failed: {message}"),
    })
}

// ---------------------------------------------------------------------------
// Voice worker (cue-audio VoiceController) + global hotkeys (cue-platform)
// ---------------------------------------------------------------------------

/// Commands sent from the UI / global-hotkey callback to the serialized voice worker thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoiceCmd {
    /// Wake-word monitoring should follow the `Wake word` preference.
    SetWakeEnabled(bool),
    /// Single `Option+Space` (or tray Listen / mic tap): start or finish push-to-talk.
    ToggleListen,
    /// Double `Option+Space`: cancel capture and open typed input mode.
    TypeMode,
    /// Double `Esc`: cancel capture and abort the active task.
    EmergencyStop,
    /// Typing/steering finished: resume background wake-word monitoring when enabled.
    ResumeWake,
    /// Speech-to-text configuration changed (API key saved/removed).
    SttChanged,
}

/// Where a voice error happened (so background wake-word failures never hijack the HUD).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoiceErrorContext {
    WakeMonitor,
    Listen,
}

/// Events sent from the voice worker back to the GPUI UI thread.
#[derive(Debug, Clone, PartialEq, Eq)]
enum VoiceUiEvent {
    Listening {
        wake: bool,
    },
    PartialTranscript(String),
    FinalTranscript {
        text: String,
        via_wake_word: bool,
    },
    Stopped {
        wake: bool,
    },
    Error {
        message: String,
        context: VoiceErrorContext,
    },
    TypeModeRequested,
    EmergencyStop,
}

type LiveSttChain =
    ParakeetHybridStt<HybridSttProvider<FallbackSttProvider<NativeOsStt, WhisperApiStt>>>;
type LiveVoiceController = VoiceController<CpalAudioCapture, LiveSttChain>;

fn resolve_cloud_stt_key() -> Option<String> {
    let secret_key = runtime::provider_secret_key(ModelProvider::OpenAi);
    if let Ok(Some(secret)) = default_backend().get_secret(secret_key)
        && !secret.trim().is_empty()
    {
        return Some(secret);
    }
    std::env::var("OPENAI_API_KEY")
        .ok()
        .filter(|key| !key.trim().is_empty())
}

fn build_voice_controller() -> Result<LiveVoiceController, String> {
    let parakeet = ParakeetLocalStt::auto_discover(ParakeetModelChoice::EnglishV2);
    let local_whisper = LocalWhisperStt::auto_discover();
    let native_os = NativeOsStt::new();
    let cloud_key = resolve_cloud_stt_key();
    if !parakeet.is_available()
        && !local_whisper.is_available()
        && !native_os.is_available()
        && cloud_key.is_none()
    {
        if native_os.is_permission_denied() {
            return Err(
                "Speech Recognition permission denied. Enable Aere Cue in System Settings > Privacy & Security > Speech Recognition."
                    .to_string(),
            );
        }
        return Err(
            "Voice needs on-device speech recognition, Whisper, or an OpenAI API key in Settings > Voice."
                .to_string(),
        );
    }
    let cloud = WhisperApiStt::new(cloud_key.unwrap_or_default());
    let native_and_cloud = FallbackSttProvider::new(native_os, cloud);
    let whisper_and_rest = HybridSttProvider::new(local_whisper, native_and_cloud);
    let stt = ParakeetHybridStt::new(parakeet, whisper_and_rest);
    let silero = Arc::new(SileroVadController::new());
    let silero_ready = silero.warm_load_if_cached();
    let silero_neural = silero.uses_neural_backend();
    let vad = VoiceActivityDetector::with_default_config().with_silero(silero);
    cue_core::diagnostics::log_info(
        "stt",
        format!(
            "initialized voice controller active_stt={} parakeet_backend={} parakeet_available={} silero_ready={} silero_neural={}",
            cue_audio::SttProvider::name(&stt),
            stt.parakeet().backend_label(),
            stt.parakeet().is_available(),
            silero_ready,
            silero_neural,
        ),
    );
    Ok(VoiceController::new(CpalAudioCapture::new(), vad, stt))
}

/// Pre-warms cached CoreML Parakeet models on a detached background thread so the first voice
/// utterance transcribes at warm-cache speed (~45 ms). Strictly cache-only: never downloads.
fn spawn_parakeet_warm_load_if_cached() {
    let parakeet = ParakeetLocalStt::auto_discover(ParakeetModelChoice::EnglishV2);
    if !parakeet.is_available() {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("cue-parakeet-warm".to_string())
        .spawn(move || {
            let started = Instant::now();
            match parakeet.warm_load() {
                Ok(()) => cue_core::diagnostics::log_info(
                    "stt",
                    format!(
                        "parakeet warm_load complete backend={} elapsed_ms={}",
                        parakeet.backend_label(),
                        started.elapsed().as_millis()
                    ),
                ),
                Err(err) => cue_core::diagnostics::log_info(
                    "stt",
                    format!("parakeet warm_load skipped: {err}"),
                ),
            }
        });
}

/// Serialized owner of the [`VoiceController`]. Lives on a dedicated worker thread so capture
/// polling and transcription never block the GPUI thread or the global event tap.
struct VoiceWorker {
    events: mpsc::Sender<VoiceUiEvent>,
    /// Wakes the GPUI poll loop as soon as an event is queued so voice updates are picked up
    /// immediately even while the idle loop is sleeping between safety-net timeouts.
    wake: UiWake,
    wake_enabled: bool,
    mode: Option<ListeningMode>,
    controller: Option<LiveVoiceController>,
}

impl VoiceWorker {
    fn send(&self, event: VoiceUiEvent) {
        let _ = self.events.send(event);
        self.wake.signal();
    }

    /// Starts wake-word monitoring when enabled and idle.
    fn ensure_wake(&mut self) {
        if !self.wake_enabled || self.mode.is_some() {
            return;
        }
        if self.controller.is_none() {
            match build_voice_controller() {
                Ok(controller) => self.controller = Some(controller),
                Err(message) => {
                    self.send(VoiceUiEvent::Error {
                        message,
                        context: VoiceErrorContext::WakeMonitor,
                    });
                    return;
                }
            }
        }
        let Some(controller) = self.controller.as_mut() else {
            return;
        };
        match controller.start(ListeningMode::WakeWord) {
            ControllerEvent::Listening => {
                self.mode = Some(ListeningMode::WakeWord);
                self.send(VoiceUiEvent::Listening { wake: true });
            }
            ControllerEvent::Error(message) => {
                self.send(VoiceUiEvent::Error {
                    message: format!("Wake word monitor unavailable: {message}"),
                    context: VoiceErrorContext::WakeMonitor,
                });
            }
            _ => {}
        }
    }

    /// Cancels any active capture without dispatching a transcript, returning the previous mode.
    fn cancel_capture(&mut self) -> Option<ListeningMode> {
        let mode = self.mode.take()?;
        if let Some(controller) = self.controller.as_mut() {
            let _ = controller.cancel();
        }
        Some(mode)
    }

    fn start_push_to_talk(&mut self) {
        if self.mode == Some(ListeningMode::WakeWord) {
            let _ = self.cancel_capture();
            self.send(VoiceUiEvent::Stopped { wake: true });
        }
        if self.mode == Some(ListeningMode::PushToTalk) {
            return;
        }
        if self.controller.is_none() {
            match build_voice_controller() {
                Ok(controller) => self.controller = Some(controller),
                Err(message) => {
                    self.send(VoiceUiEvent::Error {
                        message,
                        context: VoiceErrorContext::Listen,
                    });
                    return;
                }
            }
        }
        let Some(controller) = self.controller.as_mut() else {
            return;
        };
        match controller.start(ListeningMode::PushToTalk) {
            ControllerEvent::Listening => {
                self.mode = Some(ListeningMode::PushToTalk);
                self.send(VoiceUiEvent::Listening { wake: false });
            }
            ControllerEvent::Error(message) => {
                self.send(VoiceUiEvent::Error {
                    message: format!("Microphone unavailable: {message}"),
                    context: VoiceErrorContext::Listen,
                });
                self.ensure_wake();
            }
            _ => {}
        }
    }

    /// Ends push-to-talk capture, awaits transcription, and forwards its events to the UI.
    async fn finalize_push_to_talk(&mut self) {
        let Some(controller) = self.controller.as_mut() else {
            self.mode = None;
            return;
        };
        self.mode = None;
        let events = controller.stop().await;
        for event in events {
            match event {
                ControllerEvent::FinalTranscript {
                    text,
                    via_wake_word,
                } => self.send(VoiceUiEvent::FinalTranscript {
                    text,
                    via_wake_word,
                }),
                ControllerEvent::PartialTranscript(text) => {
                    self.send(VoiceUiEvent::PartialTranscript(text));
                }
                ControllerEvent::Error(message) => self.send(VoiceUiEvent::Error {
                    message: format!("Transcription failed: {message}"),
                    context: VoiceErrorContext::Listen,
                }),
                ControllerEvent::Stopped => self.send(VoiceUiEvent::Stopped { wake: false }),
                ControllerEvent::Listening => {}
            }
        }
        self.ensure_wake();
    }

    async fn handle_cmd(&mut self, cmd: VoiceCmd) {
        match cmd {
            VoiceCmd::SetWakeEnabled(enabled) => {
                self.wake_enabled = enabled;
                if enabled {
                    self.ensure_wake();
                } else if self.mode == Some(ListeningMode::WakeWord) {
                    let _ = self.cancel_capture();
                    self.send(VoiceUiEvent::Stopped { wake: true });
                }
            }
            VoiceCmd::ToggleListen => {
                // First explicit listen turns Cue "on": afterwards wake-word monitoring
                // resumes when push-to-talk ends, matching Swift's on/off toggle.
                self.wake_enabled = true;
                match self.mode {
                    Some(ListeningMode::PushToTalk) => self.finalize_push_to_talk().await,
                    _ => self.start_push_to_talk(),
                }
            }
            VoiceCmd::TypeMode => {
                if let Some(previous) = self.cancel_capture() {
                    self.send(VoiceUiEvent::Stopped {
                        wake: previous == ListeningMode::WakeWord,
                    });
                }
                self.send(VoiceUiEvent::TypeModeRequested);
            }
            VoiceCmd::EmergencyStop => {
                if let Some(previous) = self.cancel_capture() {
                    self.send(VoiceUiEvent::Stopped {
                        wake: previous == ListeningMode::WakeWord,
                    });
                }
                self.send(VoiceUiEvent::EmergencyStop);
                self.ensure_wake();
            }
            VoiceCmd::ResumeWake => self.ensure_wake(),
            VoiceCmd::SttChanged => {
                if let Some(previous) = self.cancel_capture() {
                    self.send(VoiceUiEvent::Stopped {
                        wake: previous == ListeningMode::WakeWord,
                    });
                }
                self.controller = None;
                self.ensure_wake();
            }
        }
    }

    /// Handles a single `VoiceController::step()` result.
    fn handle_step_event(&mut self, event: Option<ControllerEvent>) {
        match event {
            Some(ControllerEvent::FinalTranscript {
                text,
                via_wake_word,
            }) => self.send(VoiceUiEvent::FinalTranscript {
                text,
                via_wake_word,
            }),
            Some(ControllerEvent::PartialTranscript(text)) => {
                self.send(VoiceUiEvent::PartialTranscript(text));
            }
            Some(ControllerEvent::Error(message)) => {
                if self.mode == Some(ListeningMode::PushToTalk) {
                    let _ = self.cancel_capture();
                    self.send(VoiceUiEvent::Error {
                        message: format!("Microphone error: {message}"),
                        context: VoiceErrorContext::Listen,
                    });
                    self.send(VoiceUiEvent::Stopped { wake: false });
                    self.ensure_wake();
                } else {
                    self.send(VoiceUiEvent::Error {
                        message: format!("Wake word monitor error: {message}"),
                        context: VoiceErrorContext::WakeMonitor,
                    });
                }
            }
            _ => {}
        }
    }
}

/// Poll-driven worker loop: serializes every [`VoiceController`] operation on one thread.
async fn run_voice_worker(
    mut cmd_rx: tokio_mpsc::UnboundedReceiver<VoiceCmd>,
    event_tx: mpsc::Sender<VoiceUiEvent>,
    wake: UiWake,
    wake_enabled: bool,
) {
    let mut worker = VoiceWorker {
        events: event_tx,
        wake,
        wake_enabled,
        mode: None,
        controller: None,
    };
    spawn_parakeet_warm_load_if_cached();
    worker.ensure_wake();

    loop {
        // 1. Drain queued commands without blocking the capture poll.
        loop {
            match cmd_rx.try_recv() {
                Ok(cmd) => worker.handle_cmd(cmd).await,
                Err(tokio_mpsc::error::TryRecvError::Empty) => break,
                Err(tokio_mpsc::error::TryRecvError::Disconnected) => return,
            }
        }
        if worker.mode.is_some() {
            // 2. Poll one frame while capture is active, then idle briefly.
            let step_event = match worker.controller.as_mut() {
                Some(controller) => controller.step().await,
                None => None,
            };
            worker.handle_step_event(step_event);
            tokio::time::sleep(Duration::from_millis(8)).await;
        } else {
            // 3. Dormant: wait for the next hotkey/tray/UI command.
            match cmd_rx.recv().await {
                Some(cmd) => worker.handle_cmd(cmd).await,
                None => return,
            }
        }
    }
}

fn spawn_voice_worker(
    wake_enabled: bool,
    wake: UiWake,
) -> (
    tokio_mpsc::UnboundedSender<VoiceCmd>,
    mpsc::Receiver<VoiceUiEvent>,
) {
    let (cmd_tx, cmd_rx) = tokio_mpsc::unbounded_channel();
    let (event_tx, event_rx) = mpsc::channel();
    let _ = std::thread::Builder::new()
        .name("cue-voice-worker".to_string())
        .spawn(move || {
            let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                let _ = event_tx.send(VoiceUiEvent::Error {
                    message: "Could not start the voice worker runtime.".to_string(),
                    context: VoiceErrorContext::WakeMonitor,
                });
                wake.signal();
                return;
            };
            runtime.block_on(run_voice_worker(cmd_rx, event_tx, wake, wake_enabled));
        });
    (cmd_tx, event_rx)
}

fn hotkey_command(event: HotkeyEvent) -> VoiceCmd {
    match event {
        HotkeyEvent::ToggleListen => VoiceCmd::ToggleListen,
        HotkeyEvent::TypeMode => VoiceCmd::TypeMode,
        HotkeyEvent::EmergencyStop => VoiceCmd::EmergencyStop,
    }
}

/// Starts the global event-tap listener; the callback only forwards a tiny command (never
/// transcribes on the event-tap thread). Permission failures bubble up as `Err` for display.
fn start_hotkey_listener(
    listener: &dyn HotkeyListener,
    voice_tx: tokio_mpsc::UnboundedSender<VoiceCmd>,
) -> Result<(), String> {
    let tx = voice_tx.clone();
    listener
        .start(Box::new(move |event| {
            let _ = tx.send(hotkey_command(event));
        }))
        .map_err(|err| err.to_string())
}

// ---------------------------------------------------------------------------
// Host-agnostic UI action bridge
// ---------------------------------------------------------------------------

/// Click bridge that lets the shared views render in the HUD window or in their own standard
/// window (Settings / Onboarding) while always dispatching into the single [`ScribbleApp`] entity.
#[derive(Clone)]
pub struct AppActions {
    app: Entity<ScribbleApp>,
}

impl AppActions {
    pub fn new(app: Entity<ScribbleApp>) -> Self {
        Self { app }
    }

    /// Every click handler is deferred to the end of the current effect cycle (`Window::defer`)
    /// so handlers never run re-entrantly inside AppKit's event dispatch. Opening/removing
    /// windows, resizing, or focusing from inside a raw `on_click` callback would otherwise
    /// update a window that is still on GPUI's update stack and panic across the C FFI boundary.
    pub fn click<F>(
        &self,
        handler: F,
    ) -> impl Fn(&gpui::ClickEvent, &mut Window, &mut App) + 'static
    where
        F: Fn(&mut ScribbleApp, &mut Window, &mut Context<ScribbleApp>) + 'static,
    {
        let app = self.app.clone();
        let handler = std::rc::Rc::new(handler);
        move |_event, window, cx| {
            let app = app.clone();
            let handler = handler.clone();
            window.defer(cx, move |window, cx| {
                app.update(cx, |this, cx| {
                    handler(this, window, cx);
                    cx.notify();
                });
            });
        }
    }

    /// Deferred left-mouse-down variant of [`Self::click`]. Used by the morphing notch shell so
    /// pressing down while tucked and releasing after hover-expand swaps out the tucked child
    /// never drops the click.
    pub fn mouse_down<F>(
        &self,
        handler: F,
    ) -> impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static
    where
        F: Fn(&mut ScribbleApp, &mut Window, &mut Context<ScribbleApp>) + 'static,
    {
        let app = self.app.clone();
        let handler = std::rc::Rc::new(handler);
        move |_event, window, cx| {
            let app = app.clone();
            let handler = handler.clone();
            window.defer(cx, move |window, cx| {
                app.update(cx, |this, cx| {
                    handler(this, window, cx);
                    cx.notify();
                });
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Standard auxiliary windows: Settings + first-run Onboarding
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuxRole {
    Settings,
    Onboarding,
}

impl AuxRole {
    fn title(self) -> &'static str {
        match self {
            Self::Settings => "Cue Settings",
            Self::Onboarding => "Welcome to Cue",
        }
    }

    fn size(self) -> gpui::Size<gpui::Pixels> {
        match self {
            // GPUI adds its 32 pt native title bar to the requested content height; 672×620
            // matches the approved a29 v2 5-tab top-icon Settings layout and 840×640 matches
            // the approved a31 v2 4-step Animated Mascot Guide Onboarding stage.
            Self::Settings => size(px(672.0), px(620.0)),
            Self::Onboarding => size(px(840.0), px(640.0)),
        }
    }
}

/// Shared content backing the separate standard Settings and Onboarding windows. The two
/// window roles are distinct root view types ([`SettingsWindow`] / [`OnboardingWindow`]) so the
/// app can tell which auxiliary windows are open without reading a window that is mid-update.
pub struct AuxWindow {
    app: Entity<ScribbleApp>,
    role: AuxRole,
    focus_handle: FocusHandle,
    _observe_app: Subscription,
}

/// Implemented by the distinct auxiliary window root views so they can share one layout.
pub trait AuxRoot: 'static {
    fn aux(&self) -> &AuxWindow;
    fn aux_mut(&mut self) -> &mut AuxWindow;
}

impl AuxWindow {
    fn new<T: 'static>(
        role: AuxRole,
        app: Entity<ScribbleApp>,
        window: &mut Window,
        cx: &mut Context<T>,
    ) -> Self {
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        let theme = app.read(cx).state.settings.theme;
        apply_titlebar_theme_for_title(role.title(), theme);
        let _observe_app = cx.observe(&app, |_, _, cx| cx.notify());
        Self {
            app,
            role,
            focus_handle,
            _observe_app,
        }
    }

    fn render_aux<T: AuxRoot>(&mut self, cx: &mut Context<T>) -> gpui::AnyElement {
        let role = self.role;
        let actions = AppActions::new(self.app.clone());
        let app_entity = self.app.clone();
        let app = app_entity.read(cx);
        let palette = ScribblePalette::for_mode(app.state.settings.theme);

        div()
            .id("aux-window-root")
            .track_focus(&self.focus_handle)
            .on_key_down(
                cx.listener(|this: &mut T, event: &KeyDownEvent, window, cx| {
                    let app = this.aux().app.clone();
                    app.update(cx, |app, cx| {
                        app.on_key_down(event, window, cx);
                    });
                }),
            )
            .size_full()
            .flex()
            .flex_col()
            .bg(palette.paper)
            .text_color(palette.ink)
            // Swift uses a native macOS title bar with no custom in-window chrome; the
            // Scribble surface fills the content view edge to edge below it.
            .child(
                div()
                    .id("aux-scroll-body")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .child(match role {
                        AuxRole::Settings => render_settings_view(app, &actions),
                        AuxRole::Onboarding => render_onboarding_view(app, &actions),
                    }),
            )
            .into_any_element()
    }
}

/// Root view of the separate standard **Settings** window.
pub struct SettingsWindow(AuxWindow);

impl AuxRoot for SettingsWindow {
    fn aux(&self) -> &AuxWindow {
        &self.0
    }

    fn aux_mut(&mut self) -> &mut AuxWindow {
        &mut self.0
    }
}

impl Render for SettingsWindow {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.aux_mut().render_aux(cx)
    }
}

/// Root view of the separate standard **Onboarding** window (first run only).
pub struct OnboardingWindow(AuxWindow);

impl AuxRoot for OnboardingWindow {
    fn aux(&self) -> &AuxWindow {
        &self.0
    }

    fn aux_mut(&mut self) -> &mut AuxWindow {
        &mut self.0
    }
}

impl Render for OnboardingWindow {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.aux_mut().render_aux(cx)
    }
}

// ---------------------------------------------------------------------------
// Borderless Scribble menu bar popover window
// ---------------------------------------------------------------------------

/// Deferred action requested by a click inside the menu bar popover. Commands run in the
/// 33 ms poll loop so the popover window is removed cleanly outside its own effect cycle
/// before any Settings / HUD window is opened or focused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopoverCommand {
    /// Open / expand the HUD in command-bar mode.
    CommandBar,
    /// Open Settings → Activity.
    Activity,
    /// Open Settings.
    Settings,
    /// Open Settings → Model & Keys.
    ModelKeys,
    /// Quit Cue cleanly.
    Quit,
    /// Close the popover without running anything else (Esc).
    Close,
}

/// Root view of the borderless, transparent, `NSStatusWindowLevel` GPUI popover window.
pub struct MenuPopoverWindow {
    app: Entity<ScribbleApp>,
    focus_handle: FocusHandle,
    /// `true` once the popover has actually become the key window, so the initial "not yet
    /// active" state during creation never dismisses it.
    was_active: bool,
    _observe_app: Subscription,
    _observe_activation: Subscription,
}

impl MenuPopoverWindow {
    fn new(app: Entity<ScribbleApp>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        // The native helpers (`configure_popover_window`, `reposition_popover_window`) locate
        // this window in `NSApp.windows` by title, so the title must be set before they run.
        window.set_window_title(POPOVER_WINDOW_TITLE);
        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle, cx);
        let _observe_app = cx.observe(&app, |_, _, cx| cx.notify());
        let _observe_activation = cx.observe_window_activation(window, |this, window, cx| {
            if window.is_window_active() {
                this.was_active = true;
            } else if this.was_active {
                // Click-outside dismissal: never remove the window inside this activation
                // observer; the 33 ms poll loop closes it cleanly outside the ObjC callback.
                this.was_active = false;
                let app = this.app.clone();
                app.update(cx, |app, cx| app.menu_popover_deactivated(cx));
            }
        });
        Self {
            app,
            focus_handle,
            was_active: false,
            _observe_app,
            _observe_activation,
        }
    }
}

impl Render for MenuPopoverWindow {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let app_entity = self.app.clone();
        let app = app_entity.read(cx);
        let actions = AppActions::new(self.app.clone());
        let caret_x = app.popover_caret_x;

        div()
            .id("cue-menu-popover-window")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(
                |this: &mut MenuPopoverWindow, event: &KeyDownEvent, window, cx| {
                    let key = event.keystroke.key.as_str();
                    let command = if key == "escape" {
                        Some(PopoverCommand::Close)
                    } else if event.keystroke.modifiers.platform && key == "," {
                        Some(PopoverCommand::Settings)
                    } else if event.keystroke.modifiers.platform && key.eq_ignore_ascii_case("q") {
                        Some(PopoverCommand::Quit)
                    } else {
                        None
                    };
                    if let Some(command) = command {
                        let app = this.app.clone();
                        // Defer to the poll loop exactly like mouse clicks so key handling
                        // never mutates windows re-entrantly inside AppKit's event dispatch.
                        window.defer(cx, move |_window, cx| {
                            app.update(cx, |app, cx| app.menu_popover_command(command, cx));
                        });
                    }
                },
            ))
            .size_full()
            .flex()
            .flex_col()
            .child(render_menu_popover(app, &actions, caret_x))
            .into_any_element()
    }
}

// ---------------------------------------------------------------------------
// ScribbleApp
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Global hover-zone state machine for Dynamic Island retract / expand
// ---------------------------------------------------------------------------

/// How long the pointer must rest inside the top notch / pill hover zone before the
/// tucked HUD expands (1:1 with Swift `StatusPillController.hoverDwellNanos = 80 ms`).
const HUD_HOVER_DWELL: Duration = Duration::from_millis(80);
/// How long the expanded HUD stays open after the pointer leaves the hover zone
/// (1:1 with Swift `StatusPillController.collapseDelayNanos = 350 ms`).
const HUD_HOVER_COLLAPSE_DELAY: Duration = Duration::from_millis(350);
/// Maximum idle gap (seconds) before a stale `animation_last_tick` timestamp is treated as a
/// fresh animation start (`dt = 0.0`) so frame 1 after resting idle never jumps or skips curves.
const ANIMATION_IDLE_GAP_SECS: f32 = 0.15;

/// Computes the clamped per-frame delta `dt` for the display-synced animation clock.
///
/// * On frame 0 (`last_tick == None`) or after an idle gap (`elapsed > ANIMATION_IDLE_GAP_SECS`),
///   returns `0.0` so transitions always start cleanly at their initial value.
/// * On every active frame, clamps `dt` to [`MAX_ANIMATION_DT`] (`1 / 30 s`) so an OS hitch or
///   window-activation stall never jumps or skips most of the curve.
pub(crate) fn compute_animation_frame_dt(last_tick: &mut Option<Instant>, now: Instant) -> f32 {
    let dt = match *last_tick {
        None => 0.0,
        Some(last) => {
            let elapsed = now.saturating_duration_since(last).as_secs_f32();
            if !elapsed.is_finite() || elapsed <= 0.0 || elapsed > ANIMATION_IDLE_GAP_SECS {
                0.0
            } else {
                elapsed.min(MAX_ANIMATION_DT)
            }
        }
    };
    *last_tick = Some(now);
    dt
}

/// Surface `(width, height)` used to compute the notch / pill hover hit zone.
///
/// When the HUD is tucked or actively retracting back into the notch (`hud_retracted &&
/// !hud_needs_expanded()`), always use the tight settled tucked surface (`185×36` on notched
/// Macs) instead of the shrinking `456×80` animated surface so cursor position near the
/// shrinking boundary cannot bounce or retarget the collapse.
pub(crate) fn hud_hover_zone_surface_size(
    state: &CueAppState,
    anim: &HudAnimationState,
) -> (f32, f32) {
    if state.hud_retracted && !state.hud_needs_expanded() {
        ambient_surface_size(state)
    } else {
        ambient_hover_surface_size(state, anim)
    }
}

/// Returns `true` while an active retract-into-notch animation is in flight and hover-dwell
/// re-expansion must be suppressed so cursor jitter near the shrinking pill never causes
/// expand/retract oscillation.
pub(crate) fn should_suppress_hover_reexpand(anim: &HudAnimationState) -> bool {
    anim.retract.is_active() && anim.retract.target() < 0.5
}

/// Extra hit-zone margin around the notch / pill so hovering the edge never flickers
/// (1:1 with Swift `hoverZone.insetBy(dx: -6, dy: -6)`).
const HUD_HOVER_ZONE_PADDING: f32 = 6.0;

/// Transition produced by one tick of [`HudHoverState::update`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HudHoverTransition {
    /// No state change (pointer stayed outside or stayed hovered).
    Unchanged,
    /// Pointer entered the zone and is waiting out the 80 ms dwell.
    Dwelling,
    /// Pointer dwelled for 80 ms — expand the Dynamic Island HUD.
    Entered,
    /// Pointer left the zone and is waiting out the 350 ms collapse hold.
    HoldingCollapse,
    /// Collapse hold elapsed — retract the Dynamic Island HUD if idle.
    Exited,
}

/// Global pointer hover tracker for the tucked / expanded Dynamic Island HUD.
///
/// Kept cleanly separated from `CueAppState` / `hud.rs` so it integrates cleanly with
/// any HUD view changes.
#[derive(Debug, Clone, Default)]
pub(crate) struct HudHoverState {
    /// `true` while the pointer has dwelled over the notch / HUD (including the 350 ms hold).
    pub is_hovered: bool,
    /// `true` when hover itself expanded the HUD (so leaving collapses it only if no typing,
    /// voice, task, or confirmation card took ownership).
    pub expanded_by_hover: bool,
    dwell_started_at: Option<Instant>,
    left_at: Option<Instant>,
}

impl HudHoverState {
    /// `true` while a dwell timer, active hover, or collapse-hold timer needs 33 ms polling.
    pub fn needs_fast_poll(&self) -> bool {
        self.is_hovered || self.dwell_started_at.is_some() || self.left_at.is_some()
    }

    /// Resets all hover timers (used when the HUD is hidden).
    pub fn reset(&mut self) {
        self.is_hovered = false;
        self.expanded_by_hover = false;
        self.dwell_started_at = None;
        self.left_at = None;
    }

    /// Advances the hover state machine given the current global top-left mouse coordinate
    /// and the HUD's top-left `hover_zone`.
    pub fn update(
        &mut self,
        mouse: Option<(f64, f64)>,
        hover_zone: RectF,
        now: Instant,
    ) -> HudHoverTransition {
        let inside = mouse.is_some_and(|(x, y)| {
            x.is_finite() && y.is_finite() && hover_zone.contains(x as f32, y as f32)
        });

        if inside {
            self.left_at = None;
            if self.is_hovered {
                return HudHoverTransition::Unchanged;
            }
            match self.dwell_started_at {
                None => {
                    self.dwell_started_at = Some(now);
                    HudHoverTransition::Dwelling
                }
                Some(started) if now.saturating_duration_since(started) >= HUD_HOVER_DWELL => {
                    self.dwell_started_at = None;
                    self.is_hovered = true;
                    HudHoverTransition::Entered
                }
                Some(_) => HudHoverTransition::Dwelling,
            }
        } else {
            self.dwell_started_at = None;
            if !self.is_hovered {
                self.left_at = None;
                return HudHoverTransition::Unchanged;
            }
            match self.left_at {
                None => {
                    self.left_at = Some(now);
                    HudHoverTransition::HoldingCollapse
                }
                Some(left) if now.saturating_duration_since(left) >= HUD_HOVER_COLLAPSE_DELAY => {
                    self.left_at = None;
                    self.is_hovered = false;
                    HudHoverTransition::Exited
                }
                Some(_) => HudHoverTransition::HoldingCollapse,
            }
        }
    }
}

/// Computes the top-left screen-space hover zone covering the hardware notch (if present) and
/// the currently drawn HUD pill, padded by [`HUD_HOVER_ZONE_PADDING`] (`6 pt`) on the sides
/// and bottom so the pointer resting on the notch never accidentally collapses the bar.
pub(crate) fn compute_hud_hover_zone(
    display_bounds: RectF,
    notch: Option<NotchGeometry>,
    panel_width: f32,
    panel_height: f32,
    top_inset: f32,
) -> RectF {
    let notch_w = notch.map_or(0.0, |n| n.width.max(0.0));
    let notch_h = notch.map_or(0.0, |n| n.height.max(0.0));
    let effective_w = panel_width.max(notch_w).max(1.0);
    let effective_h = (top_inset.max(0.0) + panel_height.max(0.0))
        .max(notch_h)
        .max(1.0);
    let center_x = display_bounds.x + display_bounds.width * 0.5;
    let x = (center_x - effective_w * 0.5 - HUD_HOVER_ZONE_PADDING).max(display_bounds.x);
    let right = (center_x + effective_w * 0.5 + HUD_HOVER_ZONE_PADDING).min(display_bounds.right());
    let y = display_bounds.y;
    let height = (effective_h + HUD_HOVER_ZONE_PADDING).min(display_bounds.height.max(1.0));
    RectF::new(x, y, (right - x).max(1.0), height)
}

/// Root GPUI view entity hosting the Aere Cue Scribble application.
pub struct ScribbleApp {
    pub state: CueAppState,
    runtime: RuntimeBridge,
    system_tray: Box<dyn SystemTrayController>,
    tray_rx: mpsc::Receiver<TrayCommand>,
    focus_handle: FocusHandle,
    /// `true` when launched with `--dev` (tabbed developer harness window).
    dev_mode: bool,
    hud_placed: bool,
    pending_hud_placement: bool,
    requested_hud_size: Option<(i32, i32)>,
    hud_size_retries: u8,
    aux_was_open: bool,
    pending_close_onboarding: bool,
    onboarding_checked: bool,
    hotkey_listener: Box<dyn HotkeyListener>,
    voice_tx: tokio_mpsc::UnboundedSender<VoiceCmd>,
    voice_rx: mpsc::Receiver<VoiceUiEvent>,
    last_wake_enabled_sent: Option<bool>,
    expanded_for_voice: bool,
    pending_prompt_focus: bool,
    /// Live display-synced animation clock + CueMotion transitions for the Seamless Ink Notch and
    /// attached Confirm Card (driven natively via `window.request_animation_frame()` at 120Hz
    /// ProMotion / 60Hz only while a transition or live pose is active).
    pub(crate) animation: HudAnimationState,
    /// Wall-clock instant of the previous display-synced animation frame (delta `dt`).
    animation_last_tick: Option<Instant>,
    /// OS Reduce Motion preference (queried from GPUI each render).
    pub(crate) reduce_motion: bool,
    /// `true` once the ambient HUD window has become active (e.g. clicking the notch to type),
    /// so clicking outside into another app, desktop, or Settings cleanly dismisses the typing bar.
    hud_window_was_active: bool,
    /// Window activation observer for the ambient HUD window (click-outside dismissal).
    _observe_hud_activation: Option<Subscription>,
    /// Global mouse-hover state for Dynamic Island retract/expand (polled even when tucked).
    pub(crate) hud_hover: HudHoverState,
    /// Deferred popover action to run in the poll loop (outside the popover's effect cycle).
    pending_popover: Option<PopoverCommand>,
    /// Deferred click-outside dismissal requested by the popover's activation observer.
    pending_popover_dismiss: bool,
    /// `true` while the foreground `open_window` task for the popover is still in flight.
    popover_opening: bool,
    /// Generation counter so a superseded open task removes its window instead of leaking it.
    popover_generation: u64,
    /// `true` when the open popover must be resized for effort captions / the Stop row.
    pending_popover_resize: bool,
    /// Window size `(width, height)` the open popover currently requests.
    popover_layout_size: (f32, f32),
    /// Top-left global position of the open popover window (kept when resizing).
    popover_global_origin: (f32, f32),
    /// Global top-left bottom-center of the status item button that opened the popover.
    popover_anchor: (f64, f64),
    /// Horizontal center of the popover's upward pointer caret inside its window.
    popover_caret_x: f32,
    /// Short window after a deactivation close caused by clicking the status icon itself
    /// during which the matching `TogglePopover` command is ignored (prevents a reopen).
    suppress_popover_toggle_until: Option<Instant>,
    /// Prompt of the task currently dispatched to the runtime, shown in the popover header.
    active_task_prompt: Option<String>,
    /// Tracked vertical scroll handle for the multiline notch typing / steering field.
    pub(crate) prompt_scroll_handle: ScrollHandle,
}

/// Display geometry resolved for placing the menu bar popover beneath its status item.
#[derive(Debug, Clone, Copy)]
struct PopoverDisplayContext {
    display_id: Option<DisplayId>,
    /// Display-local rect `(x, y, width, height)` used for clamping.
    local_rect: (f64, f64, f64, f64),
    /// Display-local anchor `(x, y)` of the status item button's bottom-center.
    local_anchor: (f64, f64),
    /// Global top-left origin of the display in CoreGraphics points.
    display_origin: (f64, f64),
}

/// Resolves the display that contains the global top-left anchor point.
#[cfg(target_os = "macos")]
fn popover_display_context(anchor_x: f64, anchor_y: f64, cx: &App) -> PopoverDisplayContext {
    if let Some(display) = mac_hud_window::display_containing(anchor_x, anchor_y) {
        return PopoverDisplayContext {
            display_id: Some(DisplayId::new(display.id)),
            local_rect: (0.0, 0.0, display.width, display.height),
            local_anchor: (anchor_x - display.x, anchor_y - display.y),
            display_origin: (display.x, display.y),
        };
    }
    popover_primary_display_context(anchor_x, anchor_y, cx)
}

#[cfg(not(target_os = "macos"))]
fn popover_display_context(anchor_x: f64, anchor_y: f64, cx: &App) -> PopoverDisplayContext {
    popover_primary_display_context(anchor_x, anchor_y, cx)
}

fn popover_primary_display_context(
    anchor_x: f64,
    anchor_y: f64,
    cx: &App,
) -> PopoverDisplayContext {
    match cx.primary_display().map(|display| display.bounds()) {
        Some(display) => PopoverDisplayContext {
            display_id: None,
            local_rect: (
                0.0,
                0.0,
                f64::from(display.size.width.as_f32()),
                f64::from(display.size.height.as_f32()),
            ),
            local_anchor: (anchor_x, anchor_y),
            display_origin: (0.0, 0.0),
        },
        None => PopoverDisplayContext {
            display_id: None,
            local_rect: (0.0, 0.0, 1440.0, 900.0),
            local_anchor: (anchor_x, anchor_y),
            display_origin: (0.0, 0.0),
        },
    }
}

/// Maps a popover command to the Settings page it deep-links to (if any).
fn popover_settings_destination(command: PopoverCommand) -> Option<SettingsDestination> {
    match command {
        PopoverCommand::Activity => Some(SettingsDestination::Activity),
        PopoverCommand::Settings => Some(SettingsDestination::General),
        PopoverCommand::ModelKeys => Some(SettingsDestination::ModelKeys),
        PopoverCommand::Close | PopoverCommand::CommandBar | PopoverCommand::Quit => None,
    }
}

/// Whether a global top-left mouse position is within the menu bar status item hit area
/// around `anchor` (the icon's global bottom-center). Only macOS resolves the global mouse
/// position (used for the popover's click-outside guard), but unit tests cover it everywhere.
#[cfg(any(target_os = "macos", test))]
fn mouse_near_status_anchor(mouse: (f64, f64), anchor: (f64, f64)) -> bool {
    (mouse.0 - anchor.0).abs() <= 42.0 && mouse.1 >= anchor.1 - 44.0 && mouse.1 <= anchor.1 + 16.0
}

/// Whether the mouse is currently over the status item that opened the popover.
fn popover_anchor_points_at_status_item(anchor: (f64, f64)) -> bool {
    if anchor == (0.0, 0.0) {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(mouse) = mouse_location() {
            return mouse_near_status_anchor(mouse, anchor);
        }
    }
    let _ = anchor;
    false
}

/// Next wait (ms) between poll-loop passes: the 33 ms housekeeping cadence while the popover or
/// an auxiliary window is open, otherwise the 250 ms wake-driven idle safety timeout.
fn poll_wait_ms(fast_housekeeping: bool) -> u64 {
    if fast_housekeeping {
        IDLE_POLL_INTERVAL_MS
    } else {
        IDLE_WAIT_INTERVAL_MS
    }
}

impl ScribbleApp {
    fn new(window: &mut Window, cx: &mut Context<Self>, dev_mode: bool) -> Self {
        let focus_handle = cx.focus_handle();
        if dev_mode {
            window.focus(&focus_handle, cx);
        }
        window.set_window_title(if dev_mode {
            DEV_WINDOW_TITLE
        } else {
            HUD_WINDOW_TITLE
        });

        let mut runtime = RuntimeBridge::spawn_default();
        let wake_rx = runtime.take_wake_receiver();
        let wake = runtime.wake_signal();
        let mut state = CueAppState {
            onboarding_completed: onboarding_completed_on_disk(),
            ..CueAppState::default()
        };
        if dev_mode {
            apply_titlebar_theme_for_title(DEV_WINDOW_TITLE, state.settings.theme);
        }

        // Install native OS menu bar / system tray controller on the main UI thread.
        let system_tray = default_system_tray();
        let (tray_tx, tray_rx) = mpsc::channel();
        let tray_wake = wake.clone();
        let _ = system_tray.start(Box::new(move |cmd| {
            let _ = tray_tx.send(cmd);
            tray_wake.signal();
        }));
        let _ = system_tray.update_state(tray_state_from_app(&state));

        // Voice worker (cue-audio VoiceController) + global hotkeys (Option+Space / double-Esc).
        // Like Swift, Cue starts with listening switched off: the wake-word monitor is only
        // armed once the user turns Cue on (listen hotkey / tray) or completes onboarding.
        let (voice_tx, voice_rx) = spawn_voice_worker(false, wake.clone());
        let hotkey_listener = default_hotkey_listener();
        state.hotkey_status =
            match start_hotkey_listener(hotkey_listener.as_ref(), voice_tx.clone()) {
                Ok(()) => HotkeyStatus::Active,
                Err(reason) => HotkeyStatus::Unavailable(reason),
            };

        // Event-driven poll loop. Runtime events, tray commands and voice events all signal the
        // shared `UiWake` channel, which wakes this task immediately (no busy-wait, no latency
        // penalty). While the popover / an auxiliary window is open or first-run onboarding is
        // still placed, the loop re-checks its housekeeping at the light 33 ms cadence; once the
        // app is completely idle it sleeps at `IDLE_WAIT_INTERVAL_MS` as a safety net only.
        // The dedicated 60 fps animation ticker (`ensure_animation_ticker`) wakes only while a
        // pose / notch / Confirm Card transition is live, so idle CPU stays near zero.
        cx.spawn(async move |this, cx| {
            let Some(mut wake_rx) = wake_rx else {
                return;
            };
            let mut wake_open = true;
            let mut wait_ms = IDLE_POLL_INTERVAL_MS;
            loop {
                // Sleep until a producer signals `wake_rx` or the current cadence timeout elapses.
                {
                    let timer = cx
                        .background_executor()
                        .timer(Duration::from_millis(wait_ms));
                    futures::pin_mut!(timer);
                    if wake_open {
                        let next = wake_rx.next();
                        futures::pin_mut!(next);
                        match futures::future::select(next, timer).await {
                            futures::future::Either::Left((None, _)) => {
                                // Every wake sender is gone; fall back to timer-only polling.
                                wake_open = false;
                            }
                            futures::future::Either::Left((Some(()), _)) => {}
                            futures::future::Either::Right(_) => {}
                        }
                    } else {
                        timer.await;
                    }
                }
                if wake_open {
                    // Coalesce a burst of signals into this single poll pass.
                    while wake_rx.try_recv().is_ok() {}
                }
                let next = this
                    .update(cx, |app, cx| {
                        let mut changed = false;
                        // Track the user's active app continuously while Cue is running (ignored
                        // whenever Cue itself is frontmost) so yielding activation after Esc /
                        // task submission always returns to the right app, even on the first
                        // interaction after launch.
                        #[cfg(target_os = "macos")]
                        if !app.dev_mode {
                            mac_hud_window::remember_previous_app();
                        }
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
                        // Voice pipeline events (listening, transcripts, errors, emergency stop)
                        let mut voice_events = Vec::new();
                        while let Ok(ev) = app.voice_rx.try_recv() {
                            voice_events.push(ev);
                        }
                        if !voice_events.is_empty() {
                            for ev in voice_events {
                                app.apply_voice_event(ev, cx);
                            }
                            changed = true;
                        }
                        // Menu bar popover actions: close the popover window cleanly before
                        // opening any Settings / HUD window or quitting.
                        if let Some(command) = app.pending_popover.take() {
                            app.pending_popover_dismiss = false;
                            app.close_menu_popover(cx);
                            app.perform_popover_command(command, cx);
                            changed = true;
                        } else if app.pending_popover_dismiss {
                            // Click-outside dismissal requested by the activation observer:
                            // remove the popover here, outside the popover's update stack.
                            app.pending_popover_dismiss = false;
                            let was_open = app.menu_popover_open(cx);
                            app.close_menu_popover(cx);
                            if was_open {
                                app.note_popover_closed_by_deactivation();
                            }
                            changed = true;
                        }
                        // Keep the open popover's height in sync as the Stop row appears or
                        // disappears with the live task / pose state.
                        if app.menu_popover_open(cx) && !app.pending_popover_resize {
                            let desired = popover_window_size_for_state(&app.state);
                            if app.popover_layout_size != desired {
                                app.pending_popover_resize = true;
                            }
                        }
                        if app.pending_popover_resize {
                            app.pending_popover_resize = false;
                            app.resize_menu_popover(cx);
                            changed = true;
                        }
                        // First-run onboarding: open its own standard window once the pill is placed.
                        if !app.dev_mode && app.hud_placed && !app.onboarding_checked {
                            app.onboarding_checked = true;
                            if !app.state.onboarding_completed {
                                app.open_aux_window(AuxRole::Onboarding, cx);
                                changed = true;
                            }
                        }
                        // Deferred removal of the Onboarding window once setup is complete.
                        if app.pending_close_onboarding {
                            app.pending_close_onboarding = false;
                            app.close_aux_window(AuxRole::Onboarding, cx);
                            changed = true;
                        }
                        // Re-center the pill as soon as the last Settings/Onboarding window closes.
                        let aux_open = app.aux_window_open(cx);
                        if app.aux_was_open && !aux_open {
                            changed = true;
                        }
                        app.aux_was_open = aux_open;
                        // Global notch / pill hover polling (retract/expand even when tucked).
                        if !app.dev_mode
                            && app.state.hud_visible
                            && !app.popover_present(cx)
                            && app.poll_hud_hover(cx)
                        {
                            changed = true;
                        }
                        // Auto-dismiss transient error banners/toasts after ~5.5 s even when idle.
                        let now = Instant::now();
                        if app.state.tick_error_auto_dismiss(now) {
                            app.animation.clear_reply_hold();
                            app.sync_system_tray();
                            changed = true;
                        }
                        if changed {
                            cx.notify();
                        }
                        let mut next_wait = poll_wait_ms(app.poll_housekeeping_needed(cx));
                        if let Some(remaining) = app.state.error_dismiss_remaining(now) {
                            let rem_ms = u64::try_from(remaining.as_millis()).unwrap_or(u64::MAX);
                            next_wait = next_wait.min(rem_ms.max(16));
                        }
                        next_wait
                    })
                    .ok();
                let Some(next_wait_ms) = next else {
                    break;
                };
                wait_ms = next_wait_ms;
            }
        })
        .detach();

        let _observe_hud_activation = (!dev_mode).then(|| {
            cx.observe_window_activation(window, |this, window, cx| {
                if window.is_window_active() {
                    this.hud_window_was_active = true;
                } else if this.hud_window_was_active {
                    this.hud_window_was_active = false;
                    // Refresh hover against the tight tucked notch zone immediately on
                    // deactivation so a click outside does not see a stale `notch_hovered == true`
                    // from the 33 ms hover poller and fall into a two-stage Ready -> pause ->
                    // Retract collapse.
                    let display_bounds = match cx.primary_display().map(|d| d.bounds()) {
                        Some(b) => RectF::new(
                            b.origin.x.as_f32(),
                            b.origin.y.as_f32(),
                            b.size.width.as_f32(),
                            b.size.height.as_f32(),
                        ),
                        None => RectF::new(0.0, 0.0, 1440.0, 900.0),
                    };
                    let (tucked_w, tucked_h) = if crate::hud::hud_has_notch_display() {
                        (crate::hud::HUD_NOTCH_W, crate::hud::HUD_TUCKED_H)
                    } else {
                        (crate::hud::HUD_COMPACT_W, crate::hud::HUD_COMPACT_H)
                    };
                    let tucked_zone = compute_hud_hover_zone(
                        display_bounds,
                        notch_geometry(),
                        tucked_w,
                        tucked_h,
                        hud_top_inset(),
                    );
                    let in_tucked = mouse_location().is_some_and(|(mx, my)| {
                        mx >= f64::from(tucked_zone.x)
                            && mx <= f64::from(tucked_zone.x + tucked_zone.width)
                            && my >= f64::from(tucked_zone.y)
                            && my <= f64::from(tucked_zone.y + tucked_zone.height)
                    });
                    if !in_tucked {
                        this.state.notch_hovered = false;
                    }
                    if this.dismiss_hud_on_window_deactivate() {
                        cx.notify();
                    }
                }
            })
        });

        let wake_pref = state.wake_word_enabled;
        Self {
            state,
            runtime,
            system_tray,
            tray_rx,
            focus_handle,
            dev_mode,
            hud_placed: false,
            pending_hud_placement: false,
            requested_hud_size: None,
            hud_size_retries: 0,
            aux_was_open: false,
            pending_close_onboarding: false,
            onboarding_checked: false,
            hotkey_listener,
            voice_tx,
            voice_rx,
            // The worker starts with wake monitoring disarmed (Cue "off"); only an explicit
            // listen / onboarding completion arms it, so the initial load event must not
            // re-enable it here.
            last_wake_enabled_sent: Some(wake_pref),
            expanded_for_voice: false,
            pending_prompt_focus: false,
            animation: HudAnimationState::new(),
            animation_last_tick: None,
            reduce_motion: false,
            hud_window_was_active: false,
            _observe_hud_activation,
            hud_hover: HudHoverState::default(),
            pending_popover: None,
            pending_popover_dismiss: false,
            popover_opening: false,
            popover_generation: 0,
            pending_popover_resize: false,
            popover_layout_size: (0.0, 0.0),
            popover_global_origin: (0.0, 0.0),
            popover_anchor: (0.0, 0.0),
            popover_caret_x: menu_popover::POPOVER_OUTER_WIDTH / 2.0,
            suppress_popover_toggle_until: None,
            active_task_prompt: None,
            prompt_scroll_handle: ScrollHandle::new(),
        }
    }

    fn sync_system_tray(&self) {
        let next = tray_state_from_app(&self.state);
        if self.system_tray.state() != next {
            let _ = self.system_tray.update_state(next);
        }
    }

    fn sync_voice_settings(&mut self) {
        if self.last_wake_enabled_sent != Some(self.state.wake_word_enabled) {
            self.last_wake_enabled_sent = Some(self.state.wake_word_enabled);
            let _ = self
                .voice_tx
                .send(VoiceCmd::SetWakeEnabled(self.state.wake_word_enabled));
        }
    }

    fn aux_window_open(&self, cx: &App) -> bool {
        cx.windows().iter().any(|handle| {
            handle.downcast::<SettingsWindow>().is_some()
                || handle.downcast::<OnboardingWindow>().is_some()
        })
    }

    pub(crate) fn onboarding_window_open(&self, cx: &App) -> bool {
        (self.dev_mode && self.state.active_view == AppView::Onboarding)
            || cx
                .windows()
                .iter()
                .any(|handle| handle.downcast::<OnboardingWindow>().is_some())
    }

    fn open_aux_window(&mut self, role: AuxRole, cx: &mut Context<Self>) {
        let app = cx.entity();
        let bounds = Bounds::centered(None, role.size(), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some(role.title().into()),
                appears_transparent: false,
                traffic_light_position: None,
            }),
            focus: true,
            kind: WindowKind::Normal,
            is_movable: true,
            is_resizable: true,
            is_minimizable: true,
            ..Default::default()
        };
        // Bring Cue forward so the new or already-open auxiliary window actually takes key
        // focus (and the deep-linked Settings page is visible immediately).
        cx.activate(true);
        let initial_theme = self.state.settings.theme;
        match role {
            AuxRole::Settings => {
                // Focus the already-open Settings window instead of opening a duplicate.
                for any in cx.windows() {
                    if let Some(handle) = any.downcast::<SettingsWindow>() {
                        let _ = handle.update(cx, |view, window, cx| {
                            window.focus(&view.aux().focus_handle, cx);
                            window.activate_window();
                        });
                        apply_titlebar_theme_for_title(role.title(), initial_theme);
                        #[cfg(target_os = "macos")]
                        mac_hud_window::activate_window_by_title(role.title());
                        return;
                    }
                }
                let opened = cx.open_window(options, move |window, cx| {
                    cx.new(|cx| SettingsWindow(AuxWindow::new(AuxRole::Settings, app, window, cx)))
                });
                cx.spawn(async move |this, cx| {
                    if let Ok(handle) = opened.await {
                        let _ = handle.update(cx, |view, window, cx| {
                            window.focus(&view.aux().focus_handle, cx);
                            window.activate_window();
                        });
                        let theme = this
                            .read_with(cx, |app, _| app.state.settings.theme)
                            .unwrap_or(initial_theme);
                        apply_titlebar_theme_for_title(AuxRole::Settings.title(), theme);
                        #[cfg(target_os = "macos")]
                        mac_hud_window::activate_window_by_title(AuxRole::Settings.title());
                    }
                })
                .detach();
            }
            AuxRole::Onboarding => {
                for any in cx.windows() {
                    if let Some(handle) = any.downcast::<OnboardingWindow>() {
                        let _ = handle.update(cx, |view, window, cx| {
                            window.focus(&view.aux().focus_handle, cx);
                            window.activate_window();
                        });
                        apply_titlebar_theme_for_title(role.title(), initial_theme);
                        #[cfg(target_os = "macos")]
                        mac_hud_window::activate_window_by_title(role.title());
                        if !self.reduce_motion {
                            crate::onboarding::start_onboarding_clock(cx);
                        }
                        return;
                    }
                }
                let opened = cx.open_window(options, move |window, cx| {
                    cx.new(|cx| {
                        OnboardingWindow(AuxWindow::new(AuxRole::Onboarding, app, window, cx))
                    })
                });
                if !self.reduce_motion {
                    crate::onboarding::start_onboarding_clock(cx);
                }
                cx.spawn(async move |this, cx| {
                    if let Ok(handle) = opened.await {
                        let _ = handle.update(cx, |view, window, cx| {
                            window.focus(&view.aux().focus_handle, cx);
                            window.activate_window();
                        });
                        let theme = this
                            .read_with(cx, |app, _| app.state.settings.theme)
                            .unwrap_or(initial_theme);
                        apply_titlebar_theme_for_title(AuxRole::Onboarding.title(), theme);
                        #[cfg(target_os = "macos")]
                        mac_hud_window::activate_window_by_title(AuxRole::Onboarding.title());
                    }
                })
                .detach();
            }
        }
    }

    /// Removes the auxiliary window for `role` (must run outside that window's own update stack).
    fn close_aux_window(&mut self, role: AuxRole, cx: &mut Context<Self>) {
        for any in cx.windows() {
            match role {
                AuxRole::Settings => {
                    if let Some(handle) = any.downcast::<SettingsWindow>() {
                        let _ = handle.update(cx, |_, window, _| {
                            window.remove_window();
                        });
                    }
                }
                AuxRole::Onboarding => {
                    if let Some(handle) = any.downcast::<OnboardingWindow>() {
                        let _ = handle.update(cx, |_, window, _| {
                            window.remove_window();
                        });
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Scribble menu bar popover window
    // -----------------------------------------------------------------------

    fn menu_popover_open(&self, cx: &App) -> bool {
        cx.windows()
            .iter()
            .any(|handle| handle.downcast::<MenuPopoverWindow>().is_some())
    }

    /// `true` while the popover is on screen or its async open task has not resolved yet.
    fn popover_present(&self, cx: &App) -> bool {
        self.popover_opening || self.menu_popover_open(cx)
    }

    /// Whether the poll loop must keep re-checking its housekeeping at the light 33 ms cadence:
    /// an open popover, a pending deferred popover action/resize/dismissal, an open auxiliary
    /// window (Settings / Onboarding), or first-run onboarding placement not yet resolved.
    /// Everything else is event-driven through `UiWake` and needs no fast polling.
    fn poll_housekeeping_needed(&self, cx: &App) -> bool {
        self.popover_present(cx)
            || self.pending_popover.is_some()
            || self.pending_popover_dismiss
            || self.pending_popover_resize
            || self.pending_close_onboarding
            || self.aux_was_open
            || self.aux_window_open(cx)
            || !self.onboarding_checked
            || (!self.dev_mode && !self.hud_placed)
            || (!self.dev_mode && self.state.hud_visible && self.hud_hover.needs_fast_poll())
    }

    /// Polls global mouse coordinates against the top notch / pill hover zone so the tucked
    /// Dynamic Island expands smoothly on hover (after 80 ms dwell) and retracts cleanly
    /// when idle (after 350 ms hold). Returns `true` if HUD expansion state changed.
    fn poll_hud_hover(&mut self, cx: &App) -> bool {
        let display_bounds = match cx.primary_display().map(|d| d.bounds()) {
            Some(b) => RectF::new(
                b.origin.x.as_f32(),
                b.origin.y.as_f32(),
                b.size.width.as_f32(),
                b.size.height.as_f32(),
            ),
            None => RectF::new(0.0, 0.0, 1440.0, 900.0),
        };
        let (panel_w, panel_h) = hud_hover_zone_surface_size(&self.state, &self.animation);
        let hover_zone = compute_hud_hover_zone(
            display_bounds,
            notch_geometry(),
            panel_w,
            panel_h,
            hud_top_inset(),
        );
        let now = Instant::now();
        let cursor = mouse_location();
        let in_zone = cursor.is_some_and(|(mx, my)| {
            mx >= f64::from(hover_zone.x)
                && mx <= f64::from(hover_zone.x + hover_zone.width)
                && my >= f64::from(hover_zone.y)
                && my <= f64::from(hover_zone.y + hover_zone.height)
        });
        let effective_in_zone = if should_suppress_hover_reexpand(&self.animation) {
            false
        } else {
            in_zone
        };
        let _ = self.hud_hover.update(
            effective_in_zone.then_some(cursor).flatten(),
            hover_zone,
            now,
        );
        let hover_changed = self.state.set_notch_hovered(effective_in_zone, now);
        let retract_changed = self.state.tick_notch_retract(now);
        hover_changed || retract_changed
    }

    pub(crate) fn popover_active_task(&self) -> Option<&str> {
        self.active_task_prompt.as_deref()
    }

    /// Opens the borderless Scribble popover anchored directly beneath the menu bar Cue
    /// icon, or closes it cleanly when the icon is clicked a second time.
    fn toggle_menu_popover(&mut self, anchor_x: f64, anchor_y: f64, cx: &mut Context<Self>) {
        if self.popover_present(cx) {
            self.close_menu_popover(cx);
            return;
        }
        self.open_menu_popover(anchor_x, anchor_y, cx);
    }

    fn open_menu_popover(&mut self, anchor_x: f64, anchor_y: f64, cx: &mut Context<Self>) {
        let (width, height) = popover_window_size_for_state(&self.state);

        // `(0.0, 0.0)` = no anchor available (programmatic toggle): fall back beneath the menu
        // bar near the trailing edge of the primary display.
        let (global_anchor_x, global_anchor_y) = if anchor_x == 0.0 && anchor_y == 0.0 {
            match cx.primary_display().map(|display| display.bounds()) {
                Some(display) => (
                    f64::from(display.origin.x.as_f32() + display.size.width.as_f32())
                        - f64::from(width)
                        - 18.0,
                    24.0,
                ),
                None => (1200.0, 24.0),
            }
        } else {
            (anchor_x, anchor_y)
        };

        let context = popover_display_context(global_anchor_x, global_anchor_y, cx);
        let placement = popover_placement(
            context.local_anchor.0,
            context.local_anchor.1,
            (width, height),
            context.local_rect,
        );
        self.popover_caret_x = placement.caret_x;
        self.popover_global_origin = (
            (context.display_origin.0 + f64::from(placement.origin_x)) as f32,
            (context.display_origin.1 + f64::from(placement.origin_y)) as f32,
        );
        self.popover_anchor = (global_anchor_x, global_anchor_y);
        self.popover_layout_size = (width, height);
        self.pending_popover_dismiss = false;
        self.suppress_popover_toggle_until = None;

        let bounds = Bounds {
            origin: point(px(placement.origin_x), px(placement.origin_y)),
            size: size(px(width), px(height)),
        };
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: None,
            focus: true,
            show: true,
            kind: WindowKind::PopUp,
            is_movable: false,
            is_resizable: false,
            is_minimizable: false,
            window_background: WindowBackgroundAppearance::Transparent,
            display_id: context.display_id,
            ..Default::default()
        };

        #[cfg(target_os = "macos")]
        mac_hud_window::remember_previous_app();
        cx.activate(true);
        self.popover_generation = self.popover_generation.wrapping_add(1);
        let generation = self.popover_generation;
        self.popover_opening = true;
        let app = cx.entity();
        let opened = cx.open_window(options, move |window, cx| {
            cx.new(|cx| MenuPopoverWindow::new(app, window, cx))
        });
        cx.spawn(async move |this, cx| {
            let Ok(handle) = opened.await else {
                let _ = this.update(cx, |app, _cx| {
                    if app.popover_generation == generation {
                        app.popover_opening = false;
                    }
                });
                return;
            };
            // A fast second click (or any newer toggle) supersedes this open request: remove
            // the just-created window instead of leaking a second popover on screen.
            let is_current = this
                .update(cx, |app, _cx| {
                    if app.popover_generation == generation {
                        app.popover_opening = false;
                        true
                    } else {
                        false
                    }
                })
                .unwrap_or(false);
            if !is_current {
                let _ = handle.update(cx, |_, window, _| window.remove_window());
                return;
            }
            let _ = handle.update(cx, |view, window, cx| {
                window.focus(&view.focus_handle, cx);
                window.activate_window();
            });
            #[cfg(target_os = "macos")]
            {
                mac_hud_window::configure_popover_window(POPOVER_WINDOW_TITLE);
                cx.spawn(async move |_cx| {
                    // Second pass so the NSStatusWindowLevel / borderless / shadowless
                    // chrome sticks after GPUI has finished showing the panel.
                    mac_hud_window::configure_popover_window(POPOVER_WINDOW_TITLE);
                })
                .detach();
            }
        })
        .detach();
        self.state.push_log("Cue menu opened.");
        cx.notify();
    }

    /// Removes the popover window if open (always safe to call; runs outside its update stack).
    fn close_menu_popover(&mut self, cx: &mut Context<Self>) {
        self.popover_opening = false;
        self.popover_generation = self.popover_generation.wrapping_add(1);
        self.pending_popover_dismiss = false;
        for any in cx.windows() {
            if let Some(handle) = any.downcast::<MenuPopoverWindow>() {
                let _ = handle.update(cx, |_, window, _| {
                    window.remove_window();
                });
            }
        }
    }

    /// Activation observer callback (click-outside): only records a deferred dismissal for
    /// the poll loop; the popover window is never removed from inside its own callback.
    pub fn menu_popover_deactivated(&mut self, cx: &mut Context<Self>) {
        if self.pending_popover.is_none() && self.popover_present(cx) {
            self.pending_popover_dismiss = true;
            self.runtime.wake_signal().signal();
            cx.notify();
        }
    }

    /// If the deactivation was caused by clicking the status icon itself (which also emits a
    /// `TogglePopover`), briefly ignore that toggle so the next tick does not reopen the popup.
    fn note_popover_closed_by_deactivation(&mut self) {
        if popover_anchor_points_at_status_item(self.popover_anchor) {
            self.suppress_popover_toggle_until = Some(Instant::now() + Duration::from_millis(350));
        }
    }

    /// Resizes the open popover when switching effort captions or when the `Stop` row appears
    /// or disappears, keeping its top-left anchored beneath the icon.
    fn resize_menu_popover(&mut self, cx: &mut Context<Self>) {
        let (width, height) = popover_window_size_for_state(&self.state);
        self.popover_layout_size = (width, height);
        let mut resized = false;
        for any in cx.windows() {
            if let Some(handle) = any.downcast::<MenuPopoverWindow>() {
                let _ = handle.update(cx, |_, window, _| {
                    window.resize(size(px(width), px(height)));
                });
                resized = true;
            }
        }
        if resized {
            #[cfg(target_os = "macos")]
            {
                let (origin_x, origin_y) = self.popover_global_origin;
                cx.spawn(async move |_this, _cx| {
                    mac_hud_window::reposition_popover_window(
                        POPOVER_WINDOW_TITLE,
                        f64::from(origin_x),
                        f64::from(origin_y),
                        width,
                        height,
                    );
                })
                .detach();
            }
            #[cfg(not(target_os = "macos"))]
            let _ = (width, height);
        }
    }

    /// Popover `New Session`: clears the conversation session.
    pub fn menu_popover_start_new_session(&mut self, cx: &mut Context<Self>) {
        self.state.start_new_session();
        cx.notify();
    }

    /// Popover `Stop`: aborts the active task (and any pending confirmation) from the menu.
    pub fn menu_popover_stop_task(&mut self, cx: &mut Context<Self>) {
        self.stop_task();
        cx.notify();
    }

    /// Sets the reasoning effort from Settings or the popover and persists it across launches.
    pub fn set_effort(&mut self, effort: EffortLevel) {
        if self.state.effort == effort {
            return;
        }
        self.state.set_effort(effort);
        self.persist_config();
    }

    /// Popover effort pill click (`Fast` | `Balanced` | `Thorough`).
    pub fn menu_popover_set_effort(&mut self, effort: EffortLevel, cx: &mut Context<Self>) {
        if self.state.effort == effort {
            return;
        }
        let before = popover_window_size_for_state(&self.state);
        self.set_effort(effort);
        let after = popover_window_size_for_state(&self.state);
        if (before.1 - after.1).abs() > 0.5 {
            self.pending_popover_resize = true;
        }
        cx.notify();
    }

    /// Popover power checkbox: turns the microphone + wake word on or off.
    pub fn menu_popover_toggle_power(&mut self, cx: &mut Context<Self>) {
        self.toggle_wake_word();
        cx.notify();
    }

    /// Defers a popover action to the poll loop so the window closes cleanly first.
    pub fn menu_popover_command(&mut self, command: PopoverCommand, cx: &mut Context<Self>) {
        self.pending_popover = Some(command);
        self.runtime.wake_signal().signal();
        cx.notify();
    }

    fn perform_popover_command(&mut self, command: PopoverCommand, cx: &mut Context<Self>) {
        if let Some(destination) = popover_settings_destination(command) {
            self.open_settings_destination(destination, cx);
            return;
        }
        match command {
            PopoverCommand::Close => {
                // Esc returns focus to the previously active app, like Swift's
                // `closePopoverAndYieldFocus`.
                #[cfg(target_os = "macos")]
                mac_hud_window::deactivate_app();
            }
            PopoverCommand::CommandBar => {
                self.hud_hover.expanded_by_hover = false;
                if self.dev_mode {
                    self.state.set_view(AppView::Hud);
                    self.state.prepare_type_mode();
                    self.pending_prompt_focus = true;
                    cx.activate(true);
                } else {
                    self.set_hud_visible(true, cx);
                    self.state.prepare_type_mode();
                    self.pending_prompt_focus = true;
                }
                cx.notify();
            }
            PopoverCommand::Quit => {
                let _ = self.system_tray.stop();
                let _ = self.hotkey_listener.stop();
                cx.quit();
            }
            PopoverCommand::Activity | PopoverCommand::Settings | PopoverCommand::ModelKeys => {}
        }
    }

    fn open_settings_destination(
        &mut self,
        destination: SettingsDestination,
        cx: &mut Context<Self>,
    ) {
        crate::settings::open_settings_destination(&mut self.state, destination);
        self.persist_config();
        self.open_settings_window(cx);
    }

    /// Opens (or focuses) the standard Settings window.
    pub fn open_settings_window(&mut self, cx: &mut Context<Self>) {
        if self.dev_mode {
            self.state.set_view(AppView::Settings);
            cx.activate(true);
            return;
        }
        self.open_aux_window(AuxRole::Settings, cx);
    }

    /// Opens the relevant Settings page for the current HUD error (Safety for permission errors,
    /// Voice for speech/microphone issues) and clears the transient error pill.
    pub fn open_settings_for_error(&mut self, cx: &mut Context<Self>) {
        let destination = self
            .state
            .voice_error
            .as_deref()
            .map(|msg| {
                let lower = msg.to_ascii_lowercase();
                if lower.contains("permission") || lower.contains("denied") {
                    SettingsDestination::Safety
                } else {
                    SettingsDestination::Voice
                }
            })
            .unwrap_or(SettingsDestination::General);
        self.dismiss_error();
        self.open_settings_destination(destination, cx);
    }

    /// Opens Settings → General and focuses the API key field (from Onboarding).
    pub fn open_settings_for_api_key(&mut self, cx: &mut Context<Self>) {
        self.state.set_settings_tab(app_state::SettingsTab::General);
        self.state
            .set_focused_input(Some(InputField::SettingsApiKey));
        if self.dev_mode {
            self.state.set_view(AppView::Settings);
            cx.activate(true);
            return;
        }
        self.open_aux_window(AuxRole::Settings, cx);
    }

    fn handle_tray_command(&mut self, command: TrayCommand, cx: &mut Context<Self>) {
        if let TrayCommand::TogglePopover { anchor_x, anchor_y } = command {
            // If clicking the status icon just deactivated the popover, the matching toggle
            // arrives right after the click-outside dismissal — consume it instead of reopening.
            if let Some(until) = self.suppress_popover_toggle_until.take()
                && Instant::now() <= until
            {
                return;
            }
            self.toggle_menu_popover(anchor_x, anchor_y, cx);
            return;
        }
        // Any other tray action dismisses an open popover before acting.
        if self.popover_present(cx) {
            self.close_menu_popover(cx);
        }
        match command {
            TrayCommand::ShowHud => {
                if self.dev_mode {
                    self.state.set_view(AppView::Hud);
                    self.state.expand_hud();
                    cx.activate(true);
                } else {
                    self.set_hud_visible(true, cx);
                    self.state.expand_hud();
                }
            }
            TrayCommand::ToggleHud => {
                if self.dev_mode {
                    self.state.toggle_hud_expanded();
                    cx.activate(true);
                } else {
                    let next = !self.state.hud_visible;
                    self.set_hud_visible(next, cx);
                }
            }
            TrayCommand::ToggleListen => {
                self.toggle_voice_listening();
            }
            TrayCommand::ToggleLiveDangerously => {
                self.toggle_live_dangerously();
            }
            TrayCommand::OpenSettings => {
                self.open_settings_window(cx);
            }
            TrayCommand::Quit => {
                let _ = self.system_tray.stop();
                let _ = self.hotkey_listener.stop();
                cx.quit();
            }
            TrayCommand::TogglePopover { .. } => {}
        }
    }

    /// Shows or hides the ambient pill window (menu bar `Show / Hide Cue HUD`).
    fn set_hud_visible(&mut self, visible: bool, cx: &mut Context<Self>) {
        self.state.hud_visible = visible;
        if self.dev_mode {
            cx.notify();
            return;
        }
        if visible {
            self.pending_hud_placement = true;
        } else {
            self.hud_hover.reset();
        }
        #[cfg(target_os = "macos")]
        {
            let _ = cx;
            mac_hud_window::set_hud_window_visible(HUD_WINDOW_TITLE, visible);
        }
        #[cfg(not(target_os = "macos"))]
        {
            for any in cx.windows() {
                if let Some(handle) = any.downcast::<ScribbleApp>() {
                    let _ = handle.update(cx, |_, window, _| {
                        if visible {
                            window.activate_window();
                        } else {
                            window.minimize_window();
                        }
                    });
                }
            }
        }
        self.state.push_log(if visible {
            "Cue HUD shown."
        } else {
            "Cue HUD hidden. Use the menu bar icon to show it again."
        });
        cx.notify();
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
                self.sync_voice_settings();
                sync_all_themed_titlebars(self.state.settings.theme);
                self.state.push_log(format!(
                    "Loaded settings · {} ({})",
                    self.state.provider.label(),
                    self.state.selected_model
                ));
            }
            RuntimeEvent::SttStatus(stt_status) => {
                self.state.stt_status = stt_status;
            }
            RuntimeEvent::UpdateStateChanged(snapshot) => {
                let previous_phase = self.state.update.phase.id();
                let previous_celebration = self.state.update.celebration_request;
                let log_msg = update_log_line(previous_phase, &snapshot);
                let celebrates = snapshot.phase.celebrates()
                    && snapshot.celebration_request != previous_celebration;
                self.state.apply_update_snapshot(*snapshot);
                if let Some(message) = log_msg {
                    self.state.push_log(message);
                }
                if celebrates {
                    self.runtime.send(RuntimeCommand::PlayCue(TactileCue::Done));
                }
            }
            RuntimeEvent::ApiKeyStatus {
                provider,
                configured,
                message,
            } => {
                if provider == self.state.provider {
                    self.state.api_key_configured = configured;
                }
                if message.starts_with("Saved") || message.starts_with("Removed") {
                    // Rebuild the voice controller so HybridSttProvider picks up the new key.
                    let _ = self.voice_tx.send(VoiceCmd::SttChanged);
                }
                self.state.api_key_status = Some(message.clone());
                self.state.push_log(message);
            }
            RuntimeEvent::PoseChanged(pose) => {
                self.state.settings.pose = pose;
                if pose == CuePose::Error && self.state.pending_guard.is_none() {
                    self.state.mark_error_shown(Instant::now());
                } else if pose != CuePose::Error {
                    self.state.error_shown_at = None;
                    if pose == CuePose::Paused {
                        self.state.voice_error = None;
                        self.animation.clear_reply_hold();
                    }
                }
                if !self.state.task_running {
                    self.state.status_message = pose.status_line().to_string();
                }
                self.sync_system_tray();
            }
            RuntimeEvent::Log { message } => {
                self.state.status_message = message.clone();
                // Feed the popover's 30-day spend ledger from runtime usage reports.
                if let Some(cost_usd) = parse_estimated_model_cost(&message) {
                    self.state.record_usage_now(cost_usd);
                } else if message.trim_start().starts_with("Tokens: ") {
                    self.state.record_usage_now(0.0);
                }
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
                self.state.hud_expanded = true;
                self.state.status_message = format!("Working on: {prompt}");
                self.state.push_log(format!("Prompt: {prompt}"));
                self.active_task_prompt = Some(prompt);
                self.sync_system_tray();
            }
            RuntimeEvent::TaskFinished { ok, summary } => {
                self.state.task_running = false;
                self.active_task_prompt = None;
                self.state.status_message = summary.clone();
                self.state.last_decision_summary = Some(summary);
                if ok {
                    self.state.settings.pose = CuePose::Done;
                    self.state.error_shown_at = None;
                    self.state.record_session_turn();
                } else {
                    self.state.settings.pose = CuePose::Error;
                    self.state.mark_error_shown(Instant::now());
                    self.animation.clear_reply_hold();
                }
                // Collapse back to the compact pill when idle (unless a Confirm Card is attached).
                if self.state.pending_guard.is_none() && !self.state.voice_ptt_active {
                    self.state.hud_expanded = false;
                }
                self.sync_system_tray();
            }
        }
    }

    /// Applies an event from the serialized voice worker to the UI state.
    fn apply_voice_event(&mut self, event: VoiceUiEvent, cx: &mut Context<Self>) {
        match event {
            VoiceUiEvent::Listening { wake } => {
                if wake {
                    self.state.voice_wake_active = true;
                    self.state.voice_error = None;
                } else {
                    self.state.voice_wake_active = false;
                    self.expanded_for_voice = !self.state.hud_expanded;
                    self.state.begin_voice_listen();
                    self.runtime
                        .send(RuntimeCommand::PlayPoseCue(CuePose::Listening));
                    self.sync_system_tray();
                }
            }
            VoiceUiEvent::Stopped { wake } => {
                if wake {
                    self.state.voice_wake_active = false;
                } else {
                    let collapse = self.expanded_for_voice;
                    self.expanded_for_voice = false;
                    self.state.end_voice_listen(collapse);
                    self.sync_system_tray();
                }
            }
            VoiceUiEvent::PartialTranscript(text) => {
                self.state.set_voice_partial(text);
            }
            VoiceUiEvent::FinalTranscript {
                text,
                via_wake_word,
            } => {
                let prompt = text.trim().to_string();
                self.state.voice_partial.clear();
                self.state.voice_error = None;
                self.state.error_shown_at = None;
                if !via_wake_word {
                    self.state.voice_ptt_active = false;
                    self.expanded_for_voice = false;
                    if self.state.settings.pose == CuePose::Listening {
                        self.state.settings.pose = CuePose::Resting;
                    }
                }
                if prompt.is_empty() {
                    self.state.status_message = "Cue didn't catch that, try again.".to_string();
                    self.sync_system_tray();
                } else {
                    self.state.push_log(format!("Voice command: {prompt}"));
                    self.start_task_with_prompt(prompt);
                }
            }
            VoiceUiEvent::Error { message, context } => {
                let during_listen = context == VoiceErrorContext::Listen;
                if during_listen {
                    self.expanded_for_voice = false;
                    self.animation.clear_reply_hold();
                }
                let interrupted = self
                    .state
                    .record_voice_error(message.clone(), during_listen);
                if !interrupted
                    && self.state.voice_error.as_deref() == Some(message.as_str())
                    && during_listen
                {
                    self.runtime
                        .send(RuntimeCommand::PlayCue(TactileCue::Error));
                }
                self.state.push_log(format!("Voice: {message}"));
                self.sync_system_tray();
            }
            VoiceUiEvent::TypeModeRequested => {
                self.state.voice_ptt_active = false;
                self.state.voice_wake_active = false;
                self.expanded_for_voice = false;
                self.state.voice_partial.clear();
                self.state.prepare_type_mode();
                if !self.dev_mode {
                    if !self.state.hud_visible {
                        self.set_hud_visible(true, cx);
                    }
                    self.pending_prompt_focus = true;
                } else {
                    self.state.set_view(AppView::Hud);
                    self.pending_prompt_focus = true;
                }
                self.sync_system_tray();
            }
            VoiceUiEvent::EmergencyStop => {
                self.state.voice_ptt_active = false;
                self.state.voice_partial.clear();
                self.expanded_for_voice = false;
                self.stop_task();
            }
        }
    }

    /// Expands the ambient HUD (click on the compact pill).
    pub fn expand_hud(&mut self) {
        self.hud_hover.expanded_by_hover = false;
        self.state.expand_hud();
    }

    /// Collapses the expanded panel back to the compact pill when nothing is running.
    pub fn collapse_hud(&mut self) {
        self.state.set_focused_input(None);
        self.state.collapse_hud_if_idle();
        if !self.state.hud_expanded {
            let _ = self.voice_tx.send(VoiceCmd::ResumeWake);
        }
    }

    /// Global hotkey / tray / mic button entry point: toggles push-to-talk listening.
    pub fn toggle_voice_listening(&mut self) {
        let _ = self.voice_tx.send(VoiceCmd::ToggleListen);
    }

    /// Retries creating the global event tap (e.g. after granting Accessibility / Input Monitoring).
    pub fn retry_hotkeys(&mut self) {
        match start_hotkey_listener(self.hotkey_listener.as_ref(), self.voice_tx.clone()) {
            Ok(()) => {
                let recovered = !self.state.hotkey_status.is_active();
                self.state.hotkey_status = HotkeyStatus::Active;
                if recovered {
                    self.state
                        .push_log("Global hotkeys active · ⌥Space talk · Esc Esc stop.");
                }
            }
            Err(reason) => {
                self.state.hotkey_status = HotkeyStatus::Unavailable(reason.clone());
                self.state.push_log(format!("Global hotkeys: {reason}"));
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
        sync_all_themed_titlebars(self.state.settings.theme);
        self.persist_config();
    }

    pub fn set_theme(&mut self, mode: ThemeMode) {
        self.state.set_theme(mode);
        sync_all_themed_titlebars(self.state.settings.theme);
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
        self.animation.clear_reply_hold();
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

    pub fn next_onboarding_step(&mut self, cx: &mut Context<Self>) {
        self.state.next_onboarding_step();
        if self.state.onboarding_completed {
            self.complete_onboarding(cx);
        }
        self.sync_system_tray();
    }

    /// User skipped first-run onboarding from the Welcome step.
    pub fn skip_onboarding(&mut self, cx: &mut Context<Self>) {
        self.state.skip_onboarding();
        self.complete_onboarding(cx);
        self.sync_system_tray();
    }

    fn complete_onboarding(&mut self, _cx: &mut Context<Self>) {
        let _ = persist_onboarding_completed();
        // Closing is deferred to the poll loop: removing a window from inside its own
        // click listener would update a window that is still on GPUI's update stack.
        self.pending_close_onboarding = true;
        self.runtime.send(RuntimeCommand::PlayCue(TactileCue::Done));
        // Finishing setup switches Cue on, just like Swift arming the wake phrase at the end.
        if self.state.wake_word_enabled {
            let _ = self.voice_tx.send(VoiceCmd::SetWakeEnabled(true));
        }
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
        self.sync_voice_settings();
        self.sync_system_tray();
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
        if let Err(err) = apply_to_front_app_windows(enabled) {
            self.state.push_log(format!("Floating HUD warning: {err}"));
        }
        self.runtime.send(RuntimeCommand::SetAlwaysOnTop(enabled));
        self.persist_config();
    }

    pub fn refresh_stt_status(&self) {
        self.runtime.send(RuntimeCommand::RefreshSttStatus);
        let _ = self.voice_tx.send(VoiceCmd::SttChanged);
    }

    /// "Check for Updates" (Settings → General / About, popover banner, error retry).
    pub fn check_for_updates(&mut self) {
        if self
            .state
            .replay_update_action(|center| center.begin_check(true))
        {
            self.runtime.send(RuntimeCommand::CheckForUpdates {
                user_initiated: true,
            });
        }
    }

    /// "Download & Install": stream the offered release, verify SHA256SUMS.txt, and stage it.
    pub fn download_update(&mut self) {
        if self
            .state
            .replay_update_action(|center| center.begin_download())
        {
            self.runtime.send(RuntimeCommand::DownloadUpdate);
        }
    }

    /// "Install & Restart": the runtime launches the platform helper and exits so it can swap
    /// Cue and relaunch it (development builds report the guard error instead).
    pub fn install_update(&mut self) {
        self.runtime.send(RuntimeCommand::InstallUpdate);
    }

    /// "Later" / "×" on a finished result.
    pub fn dismiss_update(&mut self) {
        if self.state.replay_update_action(|center| center.dismiss()) {
            self.runtime.send(RuntimeCommand::DismissUpdate);
        }
    }

    /// "×" while checking, downloading or verifying.
    pub fn cancel_update(&mut self) {
        if self.state.replay_update_action(|center| center.cancel()) {
            self.runtime.send(RuntimeCommand::CancelUpdateDownload);
        }
    }

    /// Settings → Updates: "Check for updates automatically".
    pub fn toggle_auto_check_updates(&mut self) {
        let enabled = !self.state.update.auto_check_updates;
        self.state.update.auto_check_updates = enabled;
        self.runtime
            .send(RuntimeCommand::SetAutoCheckUpdates(enabled));
        self.persist_config();
    }

    /// Single dispatch point for every update card / row / banner button
    /// (always invoked through `AppActions::click`, i.e. deferred via `Window::defer`).
    pub fn perform_update_action(&mut self, action: UpdateCardAction) {
        match action {
            UpdateCardAction::CheckNow => self.check_for_updates(),
            UpdateCardAction::DownloadAndInstall => self.download_update(),
            UpdateCardAction::InstallAndRestart => self.install_update(),
            UpdateCardAction::Dismiss => self.dismiss_update(),
            UpdateCardAction::Cancel => self.cancel_update(),
            UpdateCardAction::OpenReleasePage(url) => self.open_external_url(url),
        }
    }

    pub fn open_external_url(&self, url: String) {
        if !is_safe_external_url(&url) {
            return;
        }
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

    /// Keeps the multiline typing viewport scrolled so the caret line is always visible.
    fn sync_prompt_scroll_to_caret(&self) {
        let layout = hud::layout_prompt_text(
            &self.state.prompt_input,
            self.state.effective_prompt_cursor(),
            hud::typing_input_max_width(&self.state),
        );
        let current_top = (-self.prompt_scroll_handle.offset().y.as_f32()).max(0.0);
        let next_top = hud::compute_typing_scroll_offset(
            current_top,
            layout.caret_line,
            layout.lines.len(),
            hud::HUD_TYPING_MAX_LINES,
            hud::HUD_TYPING_LINE_H,
        );
        self.prompt_scroll_handle
            .set_offset(point(px(0.0), px(-next_top)));
    }

    /// Focuses the HUD window and places the text caret in the prompt bar.
    pub fn focus_prompt_input(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.hud_hover.expanded_by_hover = false;
        self.state.set_focused_input(Some(InputField::HudPrompt));
        self.sync_prompt_scroll_to_caret();
        #[cfg(target_os = "macos")]
        if !self.dev_mode {
            mac_hud_window::remember_previous_app();
        }
        window.activate_window();
        window.focus(&self.focus_handle, cx);
        cx.activate(true);
        #[cfg(target_os = "macos")]
        if !self.dev_mode {
            mac_hud_window::activate_window_by_title(HUD_WINDOW_TITLE);
        }
        if window.is_window_active() {
            self.hud_window_was_active = true;
        }
    }

    /// Dismisses the ambient HUD typing bar or any transient error when its window loses
    /// activation (clicking outside into another app, the desktop, or another Cue window such as
    /// Settings). Preserves active tasks, live voice capture, and pending Confirm Cards.
    pub(crate) fn dismiss_hud_on_window_deactivate(&mut self) -> bool {
        if !self.state.dismiss_hud_prompt_on_deactivate() {
            return false;
        }
        self.hud_hover.expanded_by_hover = false;
        if ambient_reply_display(&self.state).is_none() {
            self.animation.clear_reply_hold();
        }
        self.sync_system_tray();
        true
    }

    /// Immediately dismisses any active error banner/toast (`voice_error`, `CuePose::Error`,
    /// stale error `reply_hold` / `status_message`) and returns Cue cleanly to `Resting`
    /// (preserving `Paused` if paused).
    pub fn dismiss_error(&mut self) {
        let cleared = self.state.clear_error();
        self.animation.clear_reply_hold();
        if self.state.history.last().is_some_and(|entry| {
            entry.description == "Stopped active task" && entry.previous_pose == CuePose::Error
        }) {
            self.state.history.pop();
        }
        if cleared {
            self.sync_system_tray();
        }
    }

    pub fn submit_prompt(&mut self) {
        let prompt = self.state.prompt_input.trim().to_string();
        if prompt.is_empty() {
            self.state.status_message = "Type a task in the prompt bar first.".to_string();
            return;
        }
        self.state.clear_prompt();
        self.prompt_scroll_handle
            .set_offset(point(px(0.0), px(0.0)));
        self.state.set_focused_input(None);
        let _ = self.voice_tx.send(VoiceCmd::ResumeWake);
        self.start_task_with_prompt(prompt);
    }

    /// Dispatches a task prompt (typed or transcribed by voice) straight to the live runtime.
    pub fn start_task_with_prompt(&mut self, prompt: String) {
        self.hud_hover.expanded_by_hover = false;
        self.state.voice_error = None;
        self.state.error_shown_at = None;
        self.animation.clear_reply_hold();
        self.state.task_running = true;
        self.state.hud_expanded = true;
        self.state.status_message = format!("Working on: {prompt}");
        self.active_task_prompt = Some(prompt.clone());
        self.state.push_log(format!("Prompt: {prompt}"));
        self.sync_system_tray();
        self.runtime.send(RuntimeCommand::RunTask {
            prompt,
            settings: self.state.settings.clone(),
            prefs: self.state.ui_preferences(),
        });
        // The ambient HUD is a non-activating panel, but focusing its inline prompt calls
        // `cx.activate(true)`. Yield activation back to the user's previous app before the
        // computer-use loop snapshots the screen, otherwise `frontmost_app` resolves to our own
        // "Aere Cue HUD" window and the agent cannot see or click the app the user was using.
        #[cfg(target_os = "macos")]
        if !self.dev_mode {
            mac_hud_window::deactivate_app();
        }
    }

    pub fn stop_task(&mut self) {
        self.state.task_running = false;
        self.active_task_prompt = None;
        self.state.stop_action();
        self.animation.clear_reply_hold();
        self.state.hud_expanded = false;
        self.state.set_focused_input(None);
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
        } else if !self.state.task_running {
            self.state.hud_expanded = false;
        }
    }

    fn on_key_down(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        // Every ambient/dev/aux keydown is handled manually against `CueAppState`; mark it
        // handled so AppKit's key-equivalent pass never replays the same keyDown a second time
        // (macOS delivers borderless non-activating HUD panels through both `performKeyEquivalent:`
        // and `keyDown:`, which doubled every typed character without this).
        cx.stop_propagation();
        let key = event.keystroke.key.as_str();
        let platform_mod = event.keystroke.modifiers.platform || event.keystroke.modifiers.control;

        // If a text input is focused, route typing, clipboard, cursor navigation, editing,
        // enter / shift+enter, and escape there first.
        if let Some(field) = self.state.focused_input {
            if platform_mod && key.eq_ignore_ascii_case("v") {
                if let Some(item) = cx.read_from_clipboard()
                    && let Some(text) = item.text()
                    && self.state.paste_into_focused_input(&text)
                {
                    if field == InputField::HudPrompt {
                        self.sync_prompt_scroll_to_caret();
                    }
                    cx.notify();
                }
                return;
            }
            if field == InputField::HudPrompt && platform_mod {
                if key.eq_ignore_ascii_case("a") {
                    if self.state.select_all_prompt() {
                        self.sync_prompt_scroll_to_caret();
                        cx.notify();
                    }
                    return;
                }
                if key.eq_ignore_ascii_case("c") {
                    if let Some(text) = self.state.selected_prompt_text() {
                        cx.write_to_clipboard(ClipboardItem::new_string(text.to_string()));
                    }
                    return;
                }
                if key.eq_ignore_ascii_case("x") {
                    if let Some(text) = self.state.cut_selected_prompt() {
                        cx.write_to_clipboard(ClipboardItem::new_string(text));
                        self.sync_prompt_scroll_to_caret();
                        cx.notify();
                    }
                    return;
                }
            }
            match key {
                "escape" => {
                    if self.state.clear_error() {
                        self.animation.clear_reply_hold();
                        self.sync_system_tray();
                    }
                    let _ = self.voice_tx.send(VoiceCmd::ResumeWake);
                    if !self.dev_mode {
                        self.state.cancel_prompt_input();
                    } else {
                        self.state.set_focused_input(None);
                    }
                    cx.notify();
                    return;
                }
                "enter" => {
                    match field {
                        InputField::HudPrompt => {
                            if event.keystroke.modifiers.shift {
                                self.state.insert_prompt_newline();
                                self.sync_prompt_scroll_to_caret();
                            } else {
                                self.submit_prompt();
                            }
                        }
                        InputField::SettingsApiKey => self.save_api_key(),
                    }
                    cx.notify();
                    return;
                }
                "left" if field == InputField::HudPrompt => {
                    let moved = if platform_mod {
                        self.state.move_prompt_cursor_home()
                    } else {
                        self.state.move_prompt_cursor_left()
                    };
                    if moved {
                        self.sync_prompt_scroll_to_caret();
                        cx.notify();
                    }
                    return;
                }
                "right" if field == InputField::HudPrompt => {
                    let moved = if platform_mod {
                        self.state.move_prompt_cursor_end()
                    } else {
                        self.state.move_prompt_cursor_right()
                    };
                    if moved {
                        self.sync_prompt_scroll_to_caret();
                        cx.notify();
                    }
                    return;
                }
                "home" if field == InputField::HudPrompt => {
                    if self.state.move_prompt_cursor_home() {
                        self.sync_prompt_scroll_to_caret();
                        cx.notify();
                    }
                    return;
                }
                "end" if field == InputField::HudPrompt => {
                    if self.state.move_prompt_cursor_end() {
                        self.sync_prompt_scroll_to_caret();
                        cx.notify();
                    }
                    return;
                }
                "backspace" => {
                    match field {
                        InputField::HudPrompt => {
                            if self.state.backspace_prompt() {
                                self.sync_prompt_scroll_to_caret();
                                cx.notify();
                            }
                        }
                        InputField::SettingsApiKey => {
                            self.state.api_key_input.pop();
                            cx.notify();
                        }
                    }
                    return;
                }
                "delete" if field == InputField::HudPrompt => {
                    if self.state.delete_prompt() {
                        self.sync_prompt_scroll_to_caret();
                        cx.notify();
                    }
                    return;
                }
                "space" if !platform_mod => {
                    if field == InputField::HudPrompt {
                        self.state.insert_prompt_text(" ");
                        self.sync_prompt_scroll_to_caret();
                        cx.notify();
                    }
                    return;
                }
                _ if !platform_mod && !event.keystroke.modifiers.alt => {
                    if let Some(ch) = event.keystroke.key_char.as_deref() {
                        if !ch.is_empty() && !ch.chars().all(char::is_control) {
                            match field {
                                InputField::HudPrompt => {
                                    self.state.insert_prompt_text(ch);
                                    self.sync_prompt_scroll_to_caret();
                                }
                                InputField::SettingsApiKey => {
                                    self.state.api_key_input.push_str(ch.trim())
                                }
                            }
                            cx.notify();
                            return;
                        }
                    } else if key.chars().count() == 1
                        && let Some(ch) = key.chars().next()
                        && !ch.is_control()
                    {
                        match field {
                            InputField::HudPrompt => {
                                let mut buf = [0u8; 4];
                                self.state.insert_prompt_text(ch.encode_utf8(&mut buf));
                                self.sync_prompt_scroll_to_caret();
                            }
                            InputField::SettingsApiKey => self.state.api_key_input.push(ch),
                        }
                        cx.notify();
                        return;
                    }
                }
                _ => {}
            }
        }

        if key == "escape" {
            if self.state.pending_guard.is_some() {
                self.deny_pending();
            } else if self.state.has_transient_error() {
                self.dismiss_error();
            } else {
                self.stop_task();
            }
            cx.notify();
            return;
        }

        // Ambient mode ignores bare-key developer shortcuts (pose preview 1–8, Space, T, D).
        if !self.dev_mode {
            let _ = (window, key, platform_mod);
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
            if self.state.settings.theme != prev_theme {
                sync_all_themed_titlebars(self.state.settings.theme);
            }
            if self.state.settings.theme != prev_theme
                || self.state.settings.live_dangerously != prev_live_dangerously
            {
                self.persist_config();
            }
            cx.notify();
        }
    }

    // -----------------------------------------------------------------------
    // Display-synced 120Hz ProMotion animation clock + CueMotion transitions
    // -----------------------------------------------------------------------

    /// Whether a live (non-idle) mascot pose or active interaction surface is on screen right
    /// now. OS Reduce Motion freezes the mascot at its canonical static frame.
    fn live_pose_active(&self) -> bool {
        !self.reduce_motion && self.state.live_animation_active()
    }

    /// Whether the display-synced animation loop should keep requesting frames: a CueMotion
    /// transition is in flight, a notch dwell/collapse timer is pending, or a live pose is
    /// showing. `Resting` & settled → `false`.
    fn should_animate(&self) -> bool {
        self.animation
            .wants_animation_clock(self.live_pose_active())
            || self.state.has_pending_notch_timer()
    }

    /// Aligns all CueMotion transitions (notch expand/retract, Dynamic Island tuck/retract,
    /// Confirm Card attach/dismiss, reply overlay copy, and bar mode morph) with the current
    /// state. Called at the top of `render` so every transition starts on frame 0 before window
    /// envelope sizing runs.
    fn sync_animation_targets(&mut self) {
        let now = Instant::now();
        if self.state.tick_error_auto_dismiss(now) {
            self.animation.clear_reply_hold();
            self.sync_system_tray();
        }
        let _ = self.state.tick_notch_retract(now);
        let _ = self
            .animation
            .sync_retract_from_state(&self.state, self.reduce_motion);
        let expanded = ambient_expanded(&self.state);
        let card_risk = self.state.pending_guard.as_ref().map(|guard| &guard.risk);
        let card_height = card_risk.map(attached_confirm_card_height);
        let reply = ambient_reply_display(&self.state);
        let _ = self.animation.sync_targets(
            expanded,
            card_risk,
            card_height,
            reply,
            self.reduce_motion,
        );
        let (bar_w, bar_h) = bar_target_size(&self.state);
        let _ = self.animation.bar_size(bar_w, bar_h);
    }

    /// Advances the live animation clock + CueMotion transitions by the real elapsed frame delta
    /// (native 120Hz ProMotion / 60Hz CVDisplayLink cadence, zero `hud_resize_in_flight` stalls).
    /// Returns `true` when the HUD must be redrawn.
    fn tick_animation(&mut self) -> bool {
        let now = Instant::now();
        if self.state.tick_error_auto_dismiss(now) {
            self.animation.clear_reply_hold();
            self.sync_system_tray();
        }
        let dt = compute_animation_frame_dt(&mut self.animation_last_tick, now);
        let expanded = ambient_expanded(&self.state);
        let card_risk = self.state.pending_guard.as_ref().map(|guard| &guard.risk);
        let card_height = card_risk.map(attached_confirm_card_height);
        let reply = ambient_reply_display(&self.state);
        let live_pose = self.live_pose_active();
        self.animation.tick(
            dt,
            expanded,
            card_risk,
            card_height,
            reply,
            live_pose,
            self.reduce_motion,
        )
    }

    /// Keeps the ambient floating window sized using envelope-once geometry:
    /// - While any HUD transition is animating (`self.animation.is_animating()`), sizes the
    ///   transparent `NSWindow` ONCE at transition start to `max(current, settled_target)` so
    ///   the Metal swapchain is never reallocated mid-animation (true 120Hz ProMotion!).
    /// - Only ONCE the animation has fully settled (`!self.animation.is_animating()`), shrinks
    ///   the transparent `NSWindow` ONCE down to the exact settled `ambient_window_size`, leaving
    ///   zero invisible click-blocking strip below the tucked notch (`225×58`).
    fn sync_ambient_window_geometry(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.dev_mode {
            return;
        }
        let viewport = window.viewport_size();
        let current_size = self
            .requested_hud_size
            .map(|(w, h)| (w as f32, h as f32))
            .or_else(|| Some((viewport.width.as_f32(), viewport.height.as_f32())));
        let settled_target = ambient_window_size(&self.state);
        let animated_size = ambient_window_size_animated(&self.state, &self.animation);
        // Hold the window envelope stable while ANY animation OR pending notch dwell/collapse
        // timer is active so the `NSWindow` never shrinks mid-collapse and resizes ONCE after
        // the notch has completely settled in its final tucked state.
        let hold_envelope = self.animation.is_animating() || self.state.has_pending_notch_timer();
        let (width, height) =
            resolve_ambient_window_size(current_size, settled_target, animated_size, hold_envelope);
        let key = (width.round() as i32, height.round() as i32);
        let size_matches = |(req_w, req_h): (i32, i32)| {
            (viewport.width.as_f32() - req_w as f32).abs() <= 1.5
                && (viewport.height.as_f32() - req_h as f32).abs() <= 1.5
        };

        if self.requested_hud_size != Some(key) {
            self.requested_hud_size = Some(key);
            if !size_matches(key) {
                window.resize(size(px(width), px(height)));
                self.pending_hud_placement = true;
                self.hud_size_retries = 0;
                // GPUI applies `setContentSize:` on the foreground executor. Queue a follow-up
                // foreground task right behind it that re-centers ONLY the HUD window flush at
                // `y = 0` under the hardware notch without touching Settings / Onboarding / Popover.
                cx.spawn(async move |_this, _cx| {
                    if !matches!(
                        position_hud_window_by_title(HUD_WINDOW_TITLE, width, height, true),
                        Ok(true)
                    ) {
                        let _ = apply_to_front_app_windows(true);
                    }
                })
                .detach();
            }
        }

        let Some(requested) = self.requested_hud_size else {
            return;
        };
        if !size_matches(requested) && self.hud_size_retries < 24 {
            self.hud_size_retries += 1;
            // AppKit applies `setContentSize:` asynchronously; confirm placement on the next
            // display frame without stalling CueMotion.
            window.request_animation_frame();
            return;
        }

        if !(self.pending_hud_placement || !self.hud_placed) {
            return;
        }
        if self.state.hud_visible
            && !matches!(
                position_hud_window_by_title(HUD_WINDOW_TITLE, width, height, true),
                Ok(true)
            )
            && !self.aux_window_open(cx)
            && !self.popover_present(cx)
        {
            let _ = apply_to_front_app_windows(true);
        }
        self.hud_placed = true;
        self.pending_hud_placement = false;
        self.hud_size_retries = 0;
    }

    fn render_ambient(&mut self, window: &mut Window, cx: &mut Context<Self>) -> gpui::AnyElement {
        let palette = ScribblePalette::for_mode(self.state.settings.theme);
        let actions = AppActions::new(cx.entity());
        if self.pending_prompt_focus {
            self.pending_prompt_focus = false;
            self.focus_prompt_input(window, cx);
        }
        div()
            .id("ambient-root")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::on_key_down))
            .size_full()
            .flex()
            .flex_col()
            .items_center()
            .pt(px(hud_top_inset()))
            .pb(px(HUD_SHADOW_PAD_BOTTOM))
            .child(render_ambient_hud(self, palette, &actions))
            .into_any_element()
    }

    fn render_dev_harness(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        let palette = ScribblePalette::for_mode(self.state.settings.theme);
        let actions = AppActions::new(cx.entity());
        if self.pending_prompt_focus {
            self.pending_prompt_focus = false;
            self.focus_prompt_input(window, cx);
        }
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
            // Top chrome bar: Brand + view switcher tabs + theme toggle (--dev harness only)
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
                                    .child("Aere Cue · Developer Harness"),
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
                                    .on_click(actions.click(move |this, _window, _cx| {
                                        this.state.set_view(view);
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
                            .on_click(actions.click(|this, _window, _cx| {
                                this.toggle_theme();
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
                                AppView::Hud => render_hud_view(self, &actions),
                                AppView::ConfirmCard => render_confirm_card_view(self, &actions),
                                AppView::Settings => render_settings_view(self, &actions),
                                AppView::Onboarding => render_onboarding_view(self, &actions),
                            }),
                    ),
            )
            .into_any_element()
    }
}

impl Render for ScribbleApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.reduce_motion = cx.reduce_motion();
        self.sync_animation_targets();
        if self.should_animate() {
            let _ = self.tick_animation();
        } else {
            self.animation_last_tick = None;
        }
        self.sync_ambient_window_geometry(window, cx);
        let element = if self.dev_mode {
            self.render_dev_harness(window, cx)
        } else {
            self.render_ambient(window, cx)
        };
        // Drive animations via GPUI's native display-synced CVDisplayLink callback (120Hz on
        // ProMotion Macs, 60Hz on 60Hz displays) rather than a 16 ms sleep timer.
        if self.should_animate() {
            window.request_animation_frame();
        } else {
            self.animation_last_tick = None;
        }
        element
    }
}

// ---------------------------------------------------------------------------
// Native macOS show/hide for the floating HUD panel (menu bar Show / Hide Cue HUD)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod mac_hud_window {
    use std::ffi::{CStr, c_char, c_void};
    use std::sync::atomic::{AtomicI32, Ordering};

    type Id = *mut c_void;

    /// PID of the most recent non-Cue frontmost application captured before Cue activates itself
    /// from the ambient HUD or menu bar popover. `deactivate_app` hands activation back to it
    /// (macOS 14+ cooperative activation) so Esc / task submission returns focus to the user's
    /// app instead of leaving Cue frontmost.
    static PREVIOUS_APP_PID: AtomicI32 = AtomicI32::new(0);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    #[link(name = "objc", kind = "dylib")]
    unsafe extern "C" {
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
        fn objc_getClass(name: *const c_char) -> Id;
    }

    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {
        static NSApp: Id;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGMainDisplayID() -> u32;
        fn CGDisplayBounds(display: u32) -> CGRect;
        fn CGGetActiveDisplayList(
            max_displays: u32,
            active_displays: *mut u32,
            display_count: *mut u32,
        ) -> i32;
        fn CGColorCreateGenericRGB(red: f64, green: f64, blue: f64, alpha: f64) -> *const c_void;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    /// AppKit constants (duplicated locally so this module stays self-contained).
    const NS_STATUS_WINDOW_LEVEL: isize = 25;
    const NS_WINDOW_STYLE_MASK_BORDERLESS: usize = 0;
    const NS_WINDOW_STYLE_MASK_NONACTIVATING_PANEL: usize = 1 << 7;
    /// `CanJoinAllSpaces | FullScreenAuxiliary | Stationary` — the popover follows every Space.
    const POPOVER_COLLECTION_BEHAVIOR: usize = (1 << 0) | (1 << 4) | (1 << 8);

    /// One active display in global top-left CoreGraphics points.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct GlobalDisplayRect {
        pub id: u64,
        pub x: f64,
        pub y: f64,
        pub width: f64,
        pub height: f64,
    }

    /// Returns the active display whose global bounds contain `(x, y)`, falling back to the
    /// first active display or the primary display.
    pub fn display_containing(x: f64, y: f64) -> Option<GlobalDisplayRect> {
        let mut ids = [0_u32; 16];
        let mut count = 0_u32;
        let result = unsafe { CGGetActiveDisplayList(16, ids.as_mut_ptr(), &mut count) };
        let mut first: Option<GlobalDisplayRect> = None;
        if result == 0 {
            for id in ids.iter().take(count as usize) {
                let bounds = unsafe { CGDisplayBounds(*id) };
                let rect = GlobalDisplayRect {
                    id: u64::from(*id),
                    x: bounds.origin.x,
                    y: bounds.origin.y,
                    width: bounds.size.width,
                    height: bounds.size.height,
                };
                if first.is_none() {
                    first = Some(rect);
                }
                if x >= rect.x && x < rect.x + rect.width && y >= rect.y && y < rect.y + rect.height
                {
                    return Some(rect);
                }
            }
        }
        if first.is_some() {
            return first;
        }
        let primary_bounds = unsafe { CGDisplayBounds(CGMainDisplayID()) };
        Some(GlobalDisplayRect {
            id: u64::from(unsafe { CGMainDisplayID() }),
            x: primary_bounds.origin.x,
            y: primary_bounds.origin.y,
            width: primary_bounds.size.width,
            height: primary_bounds.size.height,
        })
    }

    /// Brings the standard window matched by `title` (Settings, Onboarding, or inline HUD
    /// typing bar) to the front, activates Cue, and assigns first responder to its `contentView`
    /// so scroll and keyboard events work immediately.
    pub fn activate_window_by_title(title: &str) {
        if title.is_empty() || unsafe { NSApp.is_null() } {
            return;
        }
        let expected = title.as_bytes();
        unsafe {
            msg_send_void_bool(NSApp, c"activateIgnoringOtherApps:", true);
            let windows = msg_send_id0(NSApp, c"windows");
            if windows.is_null() {
                return;
            }
            let count = msg_send_usize0(windows, c"count");
            for index in 0..count {
                let window = msg_send_id_usize(windows, c"objectAtIndex:", index);
                if window.is_null() || !window_matches_title(window, expected) {
                    continue;
                }
                msg_send_void_id(window, c"makeKeyAndOrderFront:", std::ptr::null_mut());
                let content_view = msg_send_id0(window, c"contentView");
                if !content_view.is_null() {
                    msg_send_void_id(window, c"makeFirstResponder:", content_view);
                }
                msg_send_void0(window, c"orderFrontRegardless");
            }
        }
    }

    /// Records the currently frontmost non-Cue application before Cue activates itself. Safe to
    /// call when Cue is already frontmost (keeps the last other app) or when AppKit is absent.
    pub fn remember_previous_app() {
        unsafe {
            let workspace_cls = objc_getClass(c"NSWorkspace".as_ptr());
            if workspace_cls.is_null() {
                return;
            }
            let workspace = msg_send_id0(workspace_cls, c"sharedWorkspace");
            if workspace.is_null() {
                return;
            }
            let app = msg_send_id0(workspace, c"frontmostApplication");
            if app.is_null() {
                return;
            }
            let pid = msg_send_i32_0(app, c"processIdentifier");
            if pid > 0 && pid != std::process::id() as i32 {
                PREVIOUS_APP_PID.store(pid, Ordering::Relaxed);
            }
        }
    }

    /// Deactivates Cue so focus returns to the previously active app after closing the popover
    /// or submitting an ambient task. Uses macOS 14+ cooperative activation
    /// (`yieldActivationToApplication:` + the target's `activateWithOptions:`) because plain
    /// `-[NSApplication deactivate]` alone leaves Cue frontmost on current macOS.
    pub fn deactivate_app() {
        unsafe {
            let app = NSApp;
            let pid = PREVIOUS_APP_PID.load(Ordering::Relaxed);
            if !app.is_null() && pid > 0 {
                let running_cls = objc_getClass(c"NSRunningApplication".as_ptr());
                if !running_cls.is_null() {
                    let previous = msg_send_id_i32(
                        running_cls,
                        c"runningApplicationWithProcessIdentifier:",
                        pid,
                    );
                    if !previous.is_null() {
                        msg_send_void_id(app, c"yieldActivationToApplication:", previous);
                        if msg_send_i8_usize(previous, c"activateWithOptions:", 0) != 0 {
                            return;
                        }
                    }
                }
            }
            if !app.is_null() {
                msg_send_void0(app, c"deactivate");
            }
        }
    }

    /// Configures the GPUI popover window matched by `title` as a borderless, transparent,
    /// shadowless, `NSStatusWindowLevel` floating panel that can become key for `Esc`.
    pub fn configure_popover_window(title: &str) {
        if title.is_empty() || unsafe { NSApp.is_null() } {
            return;
        }
        let expected = title.as_bytes();
        unsafe {
            let windows = msg_send_id0(NSApp, c"windows");
            if windows.is_null() {
                return;
            }
            let count = msg_send_usize0(windows, c"count");
            for index in 0..count {
                let window = msg_send_id_usize(windows, c"objectAtIndex:", index);
                if window.is_null() || !window_matches_title(window, expected) {
                    continue;
                }
                let target_mask =
                    NS_WINDOW_STYLE_MASK_BORDERLESS | NS_WINDOW_STYLE_MASK_NONACTIVATING_PANEL;
                let current_mask = msg_send_usize0(window, c"styleMask");
                if current_mask != target_mask {
                    msg_send_void_usize(window, c"setStyleMask:", target_mask);
                }
                msg_send_void_isize(window, c"setLevel:", NS_STATUS_WINDOW_LEVEL);
                msg_send_void_bool(window, c"setOpaque:", false);
                msg_send_void_bool(window, c"setHasShadow:", false);
                msg_send_void_bool(window, c"setHidesOnDeactivate:", false);
                msg_send_void_bool(window, c"setMovableByWindowBackground:", false);
                msg_send_void_bool(window, c"setIgnoresMouseEvents:", false);
                msg_send_void_bool(window, c"setTitlebarAppearsTransparent:", true);
                msg_send_void_isize(window, c"setTitleVisibility:", 1);
                msg_send_void_usize(
                    window,
                    c"setCollectionBehavior:",
                    POPOVER_COLLECTION_BEHAVIOR,
                );
                msg_send_void_isize(window, c"setAnimationBehavior:", 0);

                let color_cls = objc_getClass(c"NSColor".as_ptr());
                if !color_cls.is_null() {
                    let clear = msg_send_id0(color_cls, c"clearColor");
                    if !clear.is_null() {
                        msg_send_void_id(window, c"setBackgroundColor:", clear);
                    }
                }
                let content_view = msg_send_id0(window, c"contentView");
                if !content_view.is_null() {
                    msg_send_void_bool(content_view, c"setWantsLayer:", true);
                    let layer = msg_send_id0(content_view, c"layer");
                    if !layer.is_null() {
                        let clear_cg = CGColorCreateGenericRGB(0.0, 0.0, 0.0, 0.0);
                        if !clear_cg.is_null() {
                            msg_send_void_id(layer, c"setBackgroundColor:", clear_cg as Id);
                            CFRelease(clear_cg);
                        }
                        msg_send_void_bool(layer, c"setOpaque:", false);
                    }
                }
                // Changing the style mask resigns key status / first responder; restore both so
                // `Esc` reaches the GPUI popover root immediately.
                msg_send_void_id(window, c"makeKeyAndOrderFront:", std::ptr::null_mut());
                if !content_view.is_null() {
                    msg_send_void_id(window, c"makeFirstResponder:", content_view);
                }
                msg_send_void0(window, c"orderFrontRegardless");
            }
        }
    }

    /// Moves/resizes the popover window matched by `title` to a global top-left frame
    /// `(global_x, global_y, width, height)` — used when the effort caption wraps to two lines.
    pub fn reposition_popover_window(
        title: &str,
        global_x: f64,
        global_y: f64,
        width: f32,
        height: f32,
    ) {
        if title.is_empty() || unsafe { NSApp.is_null() } {
            return;
        }
        let expected = title.as_bytes();
        unsafe {
            let windows = msg_send_id0(NSApp, c"windows");
            if windows.is_null() {
                return;
            }
            let primary_height = CGDisplayBounds(CGMainDisplayID()).size.height;
            let rect = CGRect {
                origin: CGPoint {
                    x: global_x,
                    y: primary_height - global_y - f64::from(height),
                },
                size: CGSize {
                    width: f64::from(width),
                    height: f64::from(height),
                },
            };
            let count = msg_send_usize0(windows, c"count");
            for index in 0..count {
                let window = msg_send_id_usize(windows, c"objectAtIndex:", index);
                if window.is_null() || !window_matches_title(window, expected) {
                    continue;
                }
                msg_send_void_rect_bool(window, c"setFrame:display:", rect, true);
            }
        }
    }

    fn window_matches_title(window: Id, expected: &[u8]) -> bool {
        unsafe {
            let ns_title = msg_send_id0(window, c"title");
            if ns_title.is_null() {
                return false;
            }
            let utf8 = msg_send_id0(ns_title, c"UTF8String");
            if utf8.is_null() {
                return false;
            }
            CStr::from_ptr(utf8.cast::<c_char>()).to_bytes() == expected
        }
    }

    unsafe fn msg_send_void_isize(obj: Id, selector: &CStr, arg: isize) {
        let send: unsafe extern "C" fn(Id, *mut c_void, isize) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { send(obj, sel_registerName(selector.as_ptr()), arg) }
    }

    unsafe fn msg_send_void_usize(obj: Id, selector: &CStr, arg: usize) {
        let send: unsafe extern "C" fn(Id, *mut c_void, usize) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { send(obj, sel_registerName(selector.as_ptr()), arg) }
    }

    unsafe fn msg_send_void_bool(obj: Id, selector: &CStr, arg: bool) {
        let send: unsafe extern "C" fn(Id, *mut c_void, i8) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { send(obj, sel_registerName(selector.as_ptr()), i8::from(arg)) }
    }

    unsafe fn msg_send_void_rect_bool(obj: Id, selector: &CStr, rect: CGRect, flag: bool) {
        let send: unsafe extern "C" fn(Id, *mut c_void, CGRect, i8) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe {
            send(
                obj,
                sel_registerName(selector.as_ptr()),
                rect,
                i8::from(flag),
            )
        }
    }

    /// Orders the floating HUD `NSWindow` (matched by its title) in front without activating the
    /// app, or removes it from screen entirely — the same effect as clicking the menu bar item.
    pub fn set_hud_window_visible(title: &str, visible: bool) {
        if title.is_empty() {
            return;
        }
        let expected = title.as_bytes();
        unsafe {
            if NSApp.is_null() {
                return;
            }
            let windows = msg_send_id0(NSApp, c"windows");
            if windows.is_null() {
                return;
            }
            let count = msg_send_usize0(windows, c"count");
            for index in 0..count {
                let window = msg_send_id_usize(windows, c"objectAtIndex:", index);
                if window.is_null() {
                    continue;
                }
                let ns_title = msg_send_id0(window, c"title");
                if ns_title.is_null() {
                    continue;
                }
                let utf8 = msg_send_id0(ns_title, c"UTF8String");
                if utf8.is_null() {
                    continue;
                }
                if CStr::from_ptr(utf8.cast::<c_char>()).to_bytes() == expected {
                    if visible {
                        msg_send_void0(window, c"orderFrontRegardless");
                    } else {
                        msg_send_void_id(window, c"orderOut:", std::ptr::null_mut());
                    }
                }
            }
        }
    }

    unsafe fn msg_send_id0(obj: Id, selector: &CStr) -> Id {
        let send: unsafe extern "C" fn(Id, *mut c_void) -> Id =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { send(obj, sel_registerName(selector.as_ptr())) }
    }

    unsafe fn msg_send_usize0(obj: Id, selector: &CStr) -> usize {
        let send: unsafe extern "C" fn(Id, *mut c_void) -> usize =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { send(obj, sel_registerName(selector.as_ptr())) }
    }

    unsafe fn msg_send_id_usize(obj: Id, selector: &CStr, arg: usize) -> Id {
        let send: unsafe extern "C" fn(Id, *mut c_void, usize) -> Id =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { send(obj, sel_registerName(selector.as_ptr()), arg) }
    }

    unsafe fn msg_send_void0(obj: Id, selector: &CStr) {
        let send: unsafe extern "C" fn(Id, *mut c_void) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { send(obj, sel_registerName(selector.as_ptr())) }
    }

    unsafe fn msg_send_void_id(obj: Id, selector: &CStr, arg: Id) {
        let send: unsafe extern "C" fn(Id, *mut c_void, Id) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { send(obj, sel_registerName(selector.as_ptr()), arg) }
    }

    unsafe fn msg_send_i32_0(obj: Id, selector: &CStr) -> i32 {
        let send: unsafe extern "C" fn(Id, *mut c_void) -> i32 =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { send(obj, sel_registerName(selector.as_ptr())) }
    }

    unsafe fn msg_send_i8_usize(obj: Id, selector: &CStr, arg: usize) -> i8 {
        let send: unsafe extern "C" fn(Id, *mut c_void, usize) -> i8 =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { send(obj, sel_registerName(selector.as_ptr()), arg) }
    }

    unsafe fn msg_send_id_i32(obj: Id, selector: &CStr, arg: i32) -> Id {
        let send: unsafe extern "C" fn(Id, *mut c_void, i32) -> Id =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { send(obj, sel_registerName(selector.as_ptr()), arg) }
    }
}

// ---------------------------------------------------------------------------
// CLI entry point
// ---------------------------------------------------------------------------

/// CLI launch mode parsed from process arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CliMode {
    /// Production ambient launch: floating menu-bar pill.
    Gui,
    /// Developer harness launch (`--dev`): tabbed test window.
    GuiDev,
    Mcp,
    Version,
}

fn parse_cli_mode<I, S>(args: I) -> CliMode
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut dev = false;
    for arg in args.into_iter().skip(1) {
        match arg.as_ref() {
            "--mcp" => return CliMode::Mcp,
            "--version" | "-V" => return CliMode::Version,
            "--dev" => dev = true,
            _ => {}
        }
    }
    if dev { CliMode::GuiDev } else { CliMode::Gui }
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

fn primary_display_bounds(cx: &mut App) -> Option<Bounds<gpui::Pixels>> {
    cx.primary_display().map(|display| display.bounds())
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
                    // Ambient production launch: compact, borderless, always-on-top,
                    // non-activating floating pill centered under the top notch / menu bar.
                    let (width, height) = ambient_window_size(&CueAppState::default());
                    let origin = match primary_display_bounds(cx) {
                        Some(display) => point(
                            display.origin.x + px((display.size.width.as_f32() - width) / 2.0),
                            display.origin.y,
                        ),
                        None => point(px(0.0), px(0.0)),
                    };
                    let bounds = Bounds {
                        origin,
                        size: size(px(width), px(height)),
                    };
                    cx.open_window(
                        WindowOptions {
                            window_bounds: Some(WindowBounds::Windowed(bounds)),
                            titlebar: None,
                            focus: false,
                            show: true,
                            kind: WindowKind::PopUp,
                            is_movable: false,
                            is_resizable: false,
                            is_minimizable: false,
                            window_background: WindowBackgroundAppearance::Transparent,
                            ..Default::default()
                        },
                        |window, cx| cx.new(|cx| ScribbleApp::new(window, cx, false)),
                    )
                    .detach();
                },
            );
        }
        CliMode::GuiDev => {
            Application::with_platform(gpui_platform::current_platform(false)).run(
                |cx: &mut App| {
                    cx.activate(true);
                    let bounds = Bounds::centered(None, size(px(980.0), px(800.0)), cx);
                    cx.open_window(
                        WindowOptions {
                            window_bounds: Some(WindowBounds::Windowed(bounds)),
                            titlebar: Some(TitlebarOptions {
                                title: Some(DEV_WINDOW_TITLE.into()),
                                ..Default::default()
                            }),
                            focus: true,
                            is_resizable: true,
                            ..Default::default()
                        },
                        |window, cx| cx.new(|cx| ScribbleApp::new(window, cx, true)),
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

    use super::{
        CliMode, DEV_WINDOW_TITLE, HUD_WINDOW_TITLE, POPOVER_WINDOW_TITLE, PopoverCommand,
        THEMED_TITLEBAR_WINDOWS, mouse_near_status_anchor, parse_cli_mode, poll_wait_ms,
        popover_settings_destination, titlebar_theme_for_mode,
    };
    use crate::app_state::{
        AppView, CueAppState, DemoAction, HotkeyStatus, IDLE_POLL_INTERVAL_MS,
        IDLE_WAIT_INTERVAL_MS, InputField, ModelProvider, OnboardingStep, SettingsDestination,
        SettingsTab, onboarding_marker_path,
    };
    use crate::confirm_card::attached_confirm_card_height;
    use crate::hud::{
        HUD_COLLAPSED_W, HUD_EXPANDED_W, HUD_SHADOW_PAD_BOTTOM, HUD_SHADOW_PAD_X, HUD_TYPING_H,
        ambient_surface_size, ambient_window_size, hud_top_inset,
    };

    #[test]
    fn cli_mode_parses_mcp_version_and_gui() {
        assert_eq!(parse_cli_mode(["cue-gpui"]), CliMode::Gui);
        assert_eq!(parse_cli_mode(["cue-gpui", "--dev"]), CliMode::GuiDev);
        assert_eq!(parse_cli_mode(["cue-gpui", "--mcp"]), CliMode::Mcp);
        assert_eq!(parse_cli_mode(["cue-gpui", "--version"]), CliMode::Version);
        assert_eq!(parse_cli_mode(["cue-gpui", "-V"]), CliMode::Version);
    }

    #[test]
    fn titlebar_theme_mapping_matches_scribble_modes_and_excludes_hud() {
        assert_eq!(
            titlebar_theme_for_mode(ThemeMode::WarmPaper),
            (false, 0xF7_F5_EF)
        );
        assert_eq!(
            titlebar_theme_for_mode(ThemeMode::ChalkOnSlate),
            (true, 0x14_14_13)
        );
        assert!(!DEV_WINDOW_TITLE.contains('—'));
        assert!(THEMED_TITLEBAR_WINDOWS.contains(&"Cue Settings"));
        assert!(THEMED_TITLEBAR_WINDOWS.contains(&"Welcome to Cue"));
        assert!(THEMED_TITLEBAR_WINDOWS.contains(&DEV_WINDOW_TITLE));
        assert!(!THEMED_TITLEBAR_WINDOWS.contains(&HUD_WINDOW_TITLE));
        assert!(!THEMED_TITLEBAR_WINDOWS.contains(&POPOVER_WINDOW_TITLE));
    }

    #[test]
    fn idle_poll_uses_low_frequency_safety_net_and_keeps_fast_housekeeping_cadence() {
        // Idle + resting: the wake-driven loop sleeps at the low-frequency safety timeout
        // (≈4 wakeups/s instead of the 30 Hz housekeeping poll or 60 fps animation cadence).
        let idle_wait = poll_wait_ms(false);
        let fast_wait = poll_wait_ms(true);
        assert_eq!(idle_wait, IDLE_WAIT_INTERVAL_MS);
        assert!(idle_wait >= 200, "idle safety timeout was {idle_wait} ms");
        // Popover / auxiliary window / onboarding placement housekeeping stays on 33 ms.
        assert_eq!(fast_wait, IDLE_POLL_INTERVAL_MS);
        assert!(
            fast_wait * 4 < idle_wait,
            "fast cadence {fast_wait} ms must stay much shorter than idle {idle_wait} ms"
        );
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
    fn hud_starts_collapsed_and_toggles_expand_pause_stop() {
        let mut state = CueAppState::default();
        // Ambient pill launches collapsed.
        assert!(!state.hud_expanded);

        // Space toggles compact pill <-> expanded panel on HUD view
        assert!(state.handle_key_shortcut("space", false));
        assert!(state.hud_expanded);
        assert!(state.handle_key_shortcut("space", false));
        assert!(!state.hud_expanded);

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
    fn ambient_window_size_tracks_pill_expanded_and_attached_confirm_card() {
        let mut state = CueAppState::default();

        // Tucked resting pill at idle launch: hugs the notch/compact pill.
        let (tucked_w, tucked_h) = ambient_window_size(&state);
        assert!(tucked_h < hud_top_inset() + crate::hud::HUD_COLLAPSED_H + HUD_SHADOW_PAD_BOTTOM);

        // Hover-peeked collapsed pill: tightly sized around the pill plus shadow margins.
        state.hud_retracted = false;
        let (collapsed_w, collapsed_h) = ambient_window_size(&state);
        assert_eq!(
            ambient_surface_size(&state),
            (HUD_COLLAPSED_W, crate::hud::HUD_COLLAPSED_H)
        );
        assert_eq!(collapsed_w, HUD_COLLAPSED_W + HUD_SHADOW_PAD_X * 2.0);
        assert_eq!(
            collapsed_h,
            hud_top_inset() + crate::hud::HUD_COLLAPSED_H + HUD_SHADOW_PAD_BOTTOM
        );

        // Expanded typing: wider 456 × 80 row, window height hugs the bar (+ shadow margins)
        // so no transparent strip below the typing row blocks clicks on apps underneath.
        state.expand_hud();
        let (expanded_w, expanded_h) = ambient_window_size(&state);
        assert_eq!(expanded_w, HUD_EXPANDED_W + HUD_SHADOW_PAD_X * 2.0);
        assert_eq!(
            expanded_h,
            hud_top_inset() + HUD_TYPING_H + HUD_SHADOW_PAD_BOTTOM
        );
        assert_eq!(expanded_h, collapsed_h + 8.0);

        // Collapsed pill + attached Stripe checkout Confirm Card: window widens and grows.
        state.hud_expanded = false;
        let decision = state.trigger_demo_action(DemoAction::StripePlaceOrder, true);
        assert!(matches!(
            decision,
            SafetyDecision::RequireConfirmation(ref risk) if risk.is_absolute_checkout_safeguard
        ));
        let pending = state.pending_guard.as_ref().expect("pending guard");
        let card_h = attached_confirm_card_height(&pending.risk);
        let (card_w, card_h_window) = ambient_window_size(&state);
        assert_eq!(card_w, HUD_EXPANDED_W + HUD_SHADOW_PAD_X * 2.0);
        assert_eq!(
            card_h_window,
            hud_top_inset()
                + crate::hud::HUD_COLLAPSED_H
                + crate::hud::HUD_CARD_GAP
                + card_h
                + HUD_SHADOW_PAD_BOTTOM
        );

        // Denying removes the attached card and returns to the resting window size.
        assert!(state.deny_pending());
        let (after_w, after_h) = ambient_window_size(&state);
        assert_eq!((after_w, after_h), (collapsed_w, collapsed_h));
        let _ = tucked_w;
    }

    #[test]
    fn tucked_hover_zone_stays_flush_with_notch_and_ignores_cursor_below_it() {
        let state = CueAppState::default();
        let anim = super::HudAnimationState::default();
        let (panel_w, panel_h) = super::ambient_hover_surface_size(&state, &anim);
        let display = super::RectF::new(0.0, 0.0, 1728.0, 1117.0);
        let notch = Some(super::NotchGeometry {
            width: 185.0,
            height: 32.0,
            menu_bar_height: 32.0,
        });
        let zone = super::compute_hud_hover_zone(display, notch, panel_w, panel_h, hud_top_inset());
        assert!(
            zone.contains(864.0, 16.0),
            "cursor inside the hardware notch must trigger hover-peek: {zone:?}"
        );
        assert!(
            !zone.contains(864.0, 65.0),
            "cursor 30 pt below the tucked notch must not trigger hover-peek: {zone:?}"
        );
    }

    #[test]
    fn voice_listen_state_expands_and_collapses_microphone_error_surfaces() {
        let mut state = CueAppState::default();
        assert_eq!(state.hotkey_status, HotkeyStatus::Unknown);

        // Single Option+Space begins push-to-talk: HUD expands, mascot listens.
        state.begin_voice_listen();
        assert!(state.voice_ptt_active);
        assert!(state.hud_expanded);
        assert_eq!(state.settings.pose, CuePose::Listening);
        assert_eq!(state.pill_status_line(), "Listening… speak now");

        state.set_voice_partial("open my calendar".to_string());
        assert_eq!(state.pill_status_line(), "“open my calendar”");

        // Empty push-to-talk stop falls back to the compact pill.
        state.end_voice_listen(true);
        assert!(!state.voice_ptt_active);
        assert!(!state.hud_expanded);
        assert_eq!(state.settings.pose, CuePose::Resting);
        assert_eq!(state.pill_status_line(), "Ready when you are");

        // Microphone / permission error during listening surfaces a hint instead of crashing.
        state.begin_voice_listen();
        assert!(state.record_voice_error("Microphone unavailable".to_string(), true));
        assert_eq!(state.voice_error.as_deref(), Some("Microphone unavailable"));
        assert!(!state.voice_ptt_active);
        assert!(!state.hud_expanded);
        assert_eq!(state.settings.pose, CuePose::Error);
        assert_eq!(state.pill_status_line(), "Voice unavailable: see Settings");

        // Background wake-monitor errors never interrupt the HUD pose.
        state.expand_hud();
        assert!(!state.record_voice_error("Wake word monitor unavailable".to_string(), false));
        assert!(state.hud_expanded);

        // Hotkey status badges for missing permissions.
        assert_eq!(HotkeyStatus::Unknown.badge_label(), "Starting…");
        assert_eq!(HotkeyStatus::Active.badge_label(), "Active");
        let denied = HotkeyStatus::Unavailable("event tap failed".to_string());
        assert!(!denied.is_active());
        assert_eq!(denied.badge_label(), "Permission needed");
        assert_eq!(denied.unavailable_reason(), Some("event tap failed"));
    }

    #[test]
    fn type_mode_expands_hud_and_focuses_prompt() {
        let mut state = CueAppState::default();
        assert!(!state.hud_expanded);
        state.prepare_type_mode();
        assert!(state.hud_expanded);
        assert_eq!(state.focused_input, Some(InputField::HudPrompt));
        state.expand_hud();
        state.collapse_hud_if_idle();
        // Collapse is deferred while the prompt still owns keyboard focus.
        assert!(state.hud_expanded);
        state.set_focused_input(None);
        state.collapse_hud_if_idle();
        assert!(!state.hud_expanded);
    }

    #[test]
    fn onboarding_marker_is_persisted_next_to_settings_json() {
        let path = onboarding_marker_path().expect("default config dir");
        assert_eq!(
            path.file_name().and_then(|name| name.to_str()),
            Some("onboarding_completed")
        );
        assert_eq!(
            path.parent(),
            cue_core::ConfigStore::default_settings_path()
                .ok()
                .as_deref()
                .and_then(|settings| settings.parent())
        );

        let mut state = CueAppState::default();
        assert!(!state.onboarding_completed);
        state.skip_onboarding();
        assert!(state.onboarding_completed);
        assert_eq!(state.active_view, AppView::Hud);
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

        // Focused prompt & API key paste helpers (prompt preserves multiline newlines; API key strips/trims)
        state.set_focused_input(Some(InputField::HudPrompt));
        assert!(state.paste_into_focused_input("Summarize\nmy screen"));
        assert_eq!(state.prompt_input, "Summarize\nmy screen");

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
        assert_eq!(state.selected_model, "gemini-4-neon");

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
    fn update_badges_and_activity_log_lines_follow_the_updater_phases() {
        use super::update_log_line;
        use crate::app_state::{CURRENT_APP_VERSION, update_badge_label};
        use cue_core::{AppVersion, ReleaseInfo, UpdateCenter, UpdatePhase, UpdateStatus};

        let release = ReleaseInfo {
            version: AppVersion::parse("v0.2.0").unwrap(),
            tag_name: "v0.2.0".to_string(),
            name: "Aere Cue v0.2.0".to_string(),
            notes: "Faster ink.".to_string(),
            html_url: "https://github.com/sskarz/cue-rs/releases/tag/v0.2.0".to_string(),
            published_at: None,
            prerelease: false,
            asset_name: "Cue-v0.2.0-macos-arm64.dmg".to_string(),
            asset_download_url: "https://example.test/Cue.dmg".to_string(),
            asset_size: 10,
            sha256sums_download_url: Some("https://example.test/SHA256SUMS.txt".to_string()),
        };

        let mut state = CueAppState::default();
        assert_eq!(
            update_badge_label(&state.update),
            format!("v{CURRENT_APP_VERSION}")
        );

        let mut center = UpdateCenter::new(true, None);
        let mut previous_phase = state.update.phase.id().to_string();
        let mut apply = |center: &UpdateCenter, state: &mut CueAppState| -> Option<String> {
            let snapshot = center.snapshot();
            let line = update_log_line(&previous_phase, &snapshot);
            previous_phase = snapshot.phase.id().to_string();
            state.apply_update_snapshot(snapshot);
            line
        };

        assert!(center.begin_check(true));
        assert_eq!(
            apply(&center, &mut state).as_deref(),
            Some("Updates: Looking for a newer release…")
        );
        assert_eq!(update_badge_label(&state.update), "Checking…");

        center.apply_check_outcome(Ok(UpdateStatus::UpToDate), 10);
        assert_eq!(
            apply(&center, &mut state),
            Some(format!("Updates: Up to date (v{CURRENT_APP_VERSION})"))
        );
        assert_eq!(
            update_badge_label(&state.update),
            format!("Up to date (v{CURRENT_APP_VERSION})")
        );

        assert!(center.begin_check(true));
        let _ = apply(&center, &mut state);
        center.apply_check_outcome(Ok(UpdateStatus::UpdateAvailable(release.clone())), 20);
        let line = apply(&center, &mut state).expect("offer logged");
        assert!(line.contains("v0.2.0 is available"), "{line}");
        assert!(line.contains("releases/tag/v0.2.0"), "{line}");
        assert_eq!(
            update_badge_label(&state.update),
            "Update available: v0.2.0"
        );
        assert_eq!(
            state.update.phase,
            UpdatePhase::Available {
                release: release.clone()
            }
        );

        // Download progress updates the badge but does not spam the activity log.
        assert!(center.begin_download());
        assert!(
            apply(&center, &mut state)
                .unwrap()
                .contains("Downloading v0.2.0")
        );
        assert!(center.download_progress(Some(0.5)));
        assert_eq!(apply(&center, &mut state), None, "progress is not logged");
        assert_eq!(update_badge_label(&state.update), "Downloading 50%");

        assert!(center.begin_verifying());
        assert!(
            apply(&center, &mut state)
                .unwrap()
                .contains("Verifying v0.2.0")
        );
        assert_eq!(update_badge_label(&state.update), "Verifying…");

        assert!(center.mark_ready("/tmp/Cue.dmg".into()));
        assert!(
            apply(&center, &mut state)
                .unwrap()
                .contains("Install & Restart")
        );
        assert_eq!(
            update_badge_label(&state.update),
            "Ready to install: v0.2.0"
        );

        assert!(center.begin_installing());
        assert!(
            apply(&center, &mut state)
                .unwrap()
                .contains("Installing and restarting")
        );
        assert_eq!(update_badge_label(&state.update), "Installing…");
        // Installing is terminal: late failures/checks change nothing and log nothing.
        center.fail("too late");
        assert_eq!(apply(&center, &mut state), None);
        assert_eq!(state.update.phase, UpdatePhase::Installing);

        let mut failing = UpdateCenter::new(true, None);
        assert!(failing.begin_check(true));
        failing.apply_check_outcome(Err("offline".to_string()), 30);
        let line = update_log_line("checking", &failing.snapshot()).unwrap();
        assert_eq!(line, "Update failed: offline");
        assert_eq!(update_badge_label(&failing.snapshot()), "Update failed");
    }

    #[test]
    fn tray_state_from_app_tracks_popover_pose_and_live_dangerously() {
        let mut state = CueAppState::default();
        let resting = super::tray_state_from_app(&state);
        assert_eq!(resting.pose, CuePose::Resting);
        assert_eq!(resting.tooltip, "Aere Cue - Resting");
        assert!(!resting.tooltip.contains('—'));
        assert!(!resting.live_dangerously);

        // Listening off mirrors the popover's sleeping mascot pose on the tray icon/tooltip.
        state.wake_word_enabled = false;
        let sleeping = super::tray_state_from_app(&state);
        assert_eq!(sleeping.pose, CuePose::Paused);
        assert_eq!(sleeping.tooltip, "Aere Cue - Paused");
        assert!(!sleeping.tooltip.contains('—'));

        // Explicit Paused pose also syncs as Paused; live mode adds the ⚡ badge.
        state.wake_word_enabled = true;
        state.set_pose(CuePose::Paused);
        assert_eq!(super::tray_state_from_app(&state).pose, CuePose::Paused);

        state.set_pose(CuePose::Thinking);
        state.toggle_live_dangerously();
        let live = super::tray_state_from_app(&state);
        assert_eq!(live.pose, CuePose::Thinking);
        assert!(live.live_dangerously);
        assert_eq!(cue_platform::format_tray_title(&live), "Cue ◔⚡");
        assert!(cue_platform::format_tray_tooltip(&live).contains("[Live Dangerously]"));
    }

    #[test]
    fn external_url_validation_allows_safe_schemes_and_blocks_dangerous_ones() {
        for good in [
            "https://github.com/sskarz/cue-rs/releases/tag/v0.6.0",
            "http://localhost:8080/docs",
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
            "ms-settings:privacy-microphone",
        ] {
            assert!(
                super::is_safe_external_url(good),
                "expected allowed URL {good:?}"
            );
        }
        for bad in [
            "",
            "file:///System/Applications/Calculator.app",
            "javascript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "smb://attacker.invalid/share",
            "-a https://example.com",
            "https://example.com\nfoo",
            "https://user:secret@example.com",
            "https://",
        ] {
            assert!(
                !super::is_safe_external_url(bad),
                "expected blocked URL {bad:?}"
            );
        }
    }

    #[test]
    fn popover_settings_commands_deep_link_to_their_pages() {
        use crate::settings::open_settings_destination;

        assert_eq!(
            popover_settings_destination(PopoverCommand::Settings),
            Some(SettingsDestination::General)
        );
        assert_eq!(
            popover_settings_destination(PopoverCommand::ModelKeys),
            Some(SettingsDestination::ModelKeys)
        );
        assert_eq!(
            popover_settings_destination(PopoverCommand::Activity),
            Some(SettingsDestination::Activity)
        );
        for command in [
            PopoverCommand::Close,
            PopoverCommand::CommandBar,
            PopoverCommand::Quit,
        ] {
            assert_eq!(popover_settings_destination(command), None);
        }

        let cases = [
            (
                PopoverCommand::Settings,
                SettingsDestination::General,
                SettingsTab::General,
            ),
            (
                PopoverCommand::ModelKeys,
                SettingsDestination::ModelKeys,
                SettingsTab::McpAndShortcuts,
            ),
            (
                PopoverCommand::Activity,
                SettingsDestination::Activity,
                SettingsTab::McpAndShortcuts,
            ),
        ];
        for (command, destination, expected_tab) in cases {
            let mut state = CueAppState::default();
            let resolved = popover_settings_destination(command).expect("settings command");
            assert_eq!(resolved, destination);
            open_settings_destination(&mut state, resolved);
            assert_eq!(state.settings_tab, expected_tab);
        }
    }

    #[test]
    fn status_anchor_hit_test_matches_icon_and_rejects_clicks_elsewhere() {
        let anchor = (1400.0, 37.0);
        // Typical click on the status icon (icon spans ~18 pt above its bottom edge,
        // and " Cue ⚡" extends up to ~36 pt from the button center).
        assert!(mouse_near_status_anchor((1400.0, 24.0), anchor));
        assert!(mouse_near_status_anchor((1375.0, 37.0), anchor));
        assert!(mouse_near_status_anchor((1436.0, 24.0), anchor));
        // A click elsewhere in the menu bar or in the content area is not the status icon.
        assert!(!mouse_near_status_anchor((1330.0, 24.0), anchor));
        assert!(!mouse_near_status_anchor((1400.0, 90.0), anchor));
        assert!(!mouse_near_status_anchor((1400.0, -20.0), anchor));
    }

    #[test]
    fn compute_hud_hover_zone_covers_notch_and_panel_with_padding() {
        use super::compute_hud_hover_zone;
        use cue_platform::{NotchGeometry, RectF};

        let display = RectF::new(0.0, 0.0, 1512.0, 982.0);
        let notch = NotchGeometry::new(200.0, 32.0, 37.0);

        // Tucked pill narrower than notch still covers the full hardware notch width + 6 pt pad.
        let tucked = compute_hud_hover_zone(display, Some(notch), 185.0, 32.0, 0.0);
        assert_eq!(tucked.y, 0.0);
        assert!((tucked.x - (756.0 - 100.0 - 6.0)).abs() < 0.01);
        assert!((tucked.width - 212.0).abs() < 0.01);
        assert!((tucked.height - 38.0).abs() < 0.01);
        assert!(tucked.contains(756.0, 16.0));
        assert!(tucked.contains(652.0, 35.0));
        assert!(!tucked.contains(600.0, 16.0));
        assert!(!tucked.contains(756.0, 60.0));

        // Expanded typing bar wider than notch widens the hover zone to match.
        let expanded = compute_hud_hover_zone(display, Some(notch), 456.0, 80.0, 0.0);
        assert!((expanded.width - 468.0).abs() < 0.01);
        assert!((expanded.height - 86.0).abs() < 0.01);
        assert!(expanded.contains(756.0, 82.0));

        // Non-notched display uses the panel dimensions + top inset cleanly.
        let flat =
            compute_hud_hover_zone(RectF::new(0.0, 0.0, 1920.0, 1080.0), None, 225.0, 72.0, 0.0);
        assert_eq!(flat.y, 0.0);
        assert!((flat.x - (960.0 - 112.5 - 6.0)).abs() < 0.01);
        assert!((flat.width - 237.0).abs() < 0.01);
        assert!((flat.height - 78.0).abs() < 0.01);
    }

    #[test]
    fn hud_hover_state_enforces_dwell_and_collapse_hold_timings() {
        use super::{HUD_HOVER_COLLAPSE_DELAY, HUD_HOVER_DWELL, HudHoverState, HudHoverTransition};
        use cue_platform::RectF;
        use std::time::{Duration, Instant};

        let zone = RectF::new(650.0, 0.0, 212.0, 44.0);
        let inside = Some((756.0, 18.0));
        let outside = Some((756.0, 240.0));
        let t0 = Instant::now();

        let mut hover = HudHoverState::default();
        assert!(!hover.is_hovered);
        assert!(!hover.needs_fast_poll());

        // Sweeping briefly through the notch (< 80 ms) must not expand the bar.
        assert_eq!(hover.update(inside, zone, t0), HudHoverTransition::Dwelling);
        assert!(hover.needs_fast_poll());
        assert_eq!(
            hover.update(inside, zone, t0 + Duration::from_millis(40)),
            HudHoverTransition::Dwelling
        );
        assert_eq!(
            hover.update(outside, zone, t0 + Duration::from_millis(50)),
            HudHoverTransition::Unchanged
        );
        assert!(!hover.is_hovered);
        assert!(!hover.needs_fast_poll());

        // Resting inside for >= 80 ms transitions to Entered.
        let t1 = t0 + Duration::from_millis(100);
        assert_eq!(hover.update(inside, zone, t1), HudHoverTransition::Dwelling);
        assert_eq!(
            hover.update(inside, zone, t1 + HUD_HOVER_DWELL),
            HudHoverTransition::Entered
        );
        assert!(hover.is_hovered);
        assert_eq!(
            hover.update(
                inside,
                zone,
                t1 + HUD_HOVER_DWELL + Duration::from_millis(50)
            ),
            HudHoverTransition::Unchanged
        );

        // Leaving starts the 350 ms collapse hold; re-entering before 350 ms cancels collapse.
        let t_leave = t1 + Duration::from_millis(200);
        assert_eq!(
            hover.update(outside, zone, t_leave),
            HudHoverTransition::HoldingCollapse
        );
        assert!(hover.is_hovered);
        assert_eq!(
            hover.update(inside, zone, t_leave + Duration::from_millis(150)),
            HudHoverTransition::Unchanged
        );
        assert!(hover.is_hovered);

        // Leaving and staying outside for >= 350 ms transitions to Exited.
        let t_leave2 = t_leave + Duration::from_millis(300);
        assert_eq!(
            hover.update(outside, zone, t_leave2),
            HudHoverTransition::HoldingCollapse
        );
        assert_eq!(
            hover.update(outside, zone, t_leave2 + HUD_HOVER_COLLAPSE_DELAY),
            HudHoverTransition::Exited
        );
        assert!(!hover.is_hovered);
        assert!(!hover.needs_fast_poll());

        // Non-finite or None mouse coordinates are treated as outside cleanly.
        assert_eq!(
            hover.update(
                Some((f64::NAN, 10.0)),
                zone,
                t_leave2 + Duration::from_secs(1)
            ),
            HudHoverTransition::Unchanged
        );
        assert_eq!(
            hover.update(None, zone, t_leave2 + Duration::from_secs(2)),
            HudHoverTransition::Unchanged
        );

        // Reset clears active hover state immediately.
        hover.is_hovered = true;
        hover.expanded_by_hover = true;
        hover.reset();
        assert!(!hover.is_hovered);
        assert!(!hover.expanded_by_hover);
        assert!(!hover.needs_fast_poll());
    }

    #[test]
    fn animation_frame_dt_never_spikes_after_long_idle_gap_and_steps_smoothly_at_120hz() {
        use crate::app_state::{HudAnimationState, MAX_ANIMATION_DT};
        use crate::motion::FRAME_120FPS_DT;
        use std::time::{Duration, Instant};

        let t0 = Instant::now();
        let mut last_tick = Some(t0);

        // Simulate a 5-second idle gap (e.g. HUD sitting resting or typing bar idle) before
        // clicking outside to retract: frame 0 must yield dt == 0.0 (never a huge dt spike!).
        let t_start = t0 + Duration::from_secs(5);
        let dt0 = super::compute_animation_frame_dt(&mut last_tick, t_start);
        assert_eq!(
            dt0, 0.0,
            "stale animation_last_tick after 5s idle gap must reset to 0.0 on frame 0"
        );

        let mut anim = HudAnimationState::new();
        assert!(anim.sync_retract(false, false));
        // Frame 0 stays cleanly at 0.0 (no frame-1 jump).
        let _ = anim.tick(dt0, true, None, None, None, false, false);
        assert_eq!(anim.retract_progress(), 0.0);

        // Step at native 120Hz (8.33 ms) cadence and confirm smooth, strictly monotonic progress.
        let mut now = t_start;
        let mut prev = 0.0_f32;
        let mut frames = 0usize;
        while anim.retract.is_active() && frames < 40 {
            now += Duration::from_secs_f32(FRAME_120FPS_DT);
            let dt = super::compute_animation_frame_dt(&mut last_tick, now);
            assert!(
                (dt - FRAME_120FPS_DT).abs() < 1e-4,
                "120Hz frame delta should be ~8.33ms, got {dt}"
            );
            let _ = anim.tick(dt, true, None, None, None, false, false);
            let cur = anim.retract_progress();
            assert!(
                cur >= prev && cur <= 1.0,
                "progress must be strictly monotonic: prev={prev}, cur={cur}"
            );
            prev = cur;
            frames += 1;
        }
        assert!(!anim.retract.is_active());
        assert_eq!(anim.retract_progress(), 1.0);
        assert!(
            (33..=39).contains(&frames),
            "300ms Weighted Silk expand at 120Hz should take ~36 frames, got {frames}"
        );

        // An OS hitch (90 ms < 150 ms idle gap) is clamped to MAX_ANIMATION_DT (33.3 ms).
        let hitch_dt =
            super::compute_animation_frame_dt(&mut last_tick, now + Duration::from_millis(90));
        assert!((hitch_dt - MAX_ANIMATION_DT).abs() < 1e-6);
    }

    #[test]
    fn hover_jitter_near_shrinking_pill_does_not_oscillate_retract() {
        use crate::app_state::HudAnimationState;
        use crate::hud::ambient_expanded;
        use crate::motion::FRAME_120FPS_DT;
        use std::time::{Duration, Instant};

        let mut state = CueAppState::default();
        let mut anim = HudAnimationState::new();
        let t0 = Instant::now();

        // Expand typing bar to settled 456x80.
        state.prepare_type_mode();
        let _ = anim.sync_retract_from_state(&state, false);
        let _ = anim.sync_targets(ambient_expanded(&state), None, None, None, false);
        for _ in 0..40 {
            let _ = anim.tick(
                FRAME_120FPS_DT,
                ambient_expanded(&state),
                None,
                None,
                None,
                false,
                false,
            );
        }
        assert_eq!(anim.retract_progress(), 1.0);

        // Dismiss typing bar -> actively retracting into tucked notch.
        assert!(state.dismiss_hud_prompt_on_deactivate());
        assert!(state.hud_retracted);
        let _ = anim.sync_retract_from_state(&state, false);
        let _ = anim.sync_targets(ambient_expanded(&state), None, None, None, false);
        assert!(super::should_suppress_hover_reexpand(&anim));

        // Hover zone surface size immediately snaps to the tight tucked notch, NOT the wide
        // shrinking 456x80 bar, so a cursor resting near the old typing bar boundary is outside.
        assert_eq!(
            super::hud_hover_zone_surface_size(&state, &anim),
            ambient_surface_size(&state)
        );

        // Even if cursor jitters near the shrinking pill for >80ms during the 240ms retract,
        // suppression prevents `hud_retracted` from bouncing back to false mid-collapse.
        let mut now = t0;
        for _ in 0..32 {
            now += Duration::from_secs_f32(FRAME_120FPS_DT);
            let effective_in_zone = !super::should_suppress_hover_reexpand(&anim);
            let _ = state.set_notch_hovered(effective_in_zone, now);
            let _ = state.tick_notch_retract(now);
            let _ = anim.tick(
                FRAME_120FPS_DT,
                ambient_expanded(&state),
                None,
                None,
                None,
                false,
                false,
            );
            if anim.retract.is_active() {
                assert!(
                    state.hud_retracted,
                    "retract must not bounce back open mid-collapse"
                );
            }
        }
        assert!(!anim.retract.is_active());
        assert_eq!(anim.retract_progress(), 0.0);
        assert!(!super::should_suppress_hover_reexpand(&anim));

        // Once settled tucked, deliberate hover inside the tucked notch expands after 80 ms dwell.
        let t_hover = now + Duration::from_millis(10);
        let _ = state.set_notch_hovered(true, t_hover);
        let _ = state.tick_notch_retract(t_hover + Duration::from_millis(85));
        assert!(!state.hud_retracted);
    }
}
