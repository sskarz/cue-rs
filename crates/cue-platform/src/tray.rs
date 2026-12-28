//! Cross-platform menu bar / system tray types, controller trait, mock backend, and OS adapters.
//!
//! Provides:
//! - [`TrayCommand`]: semantic actions triggered from the OS menu bar / system tray menu.
//! - [`TrayState`]: current [`CuePose`], `live_dangerously` badge flag, and tooltip string.
//! - [`SystemTrayController`]: lifecycle + state update trait with command callback dispatch.
//! - [`MockSystemTray`]: deterministic in-memory controller for unit/integration tests.
//! - Native [`MacOsSystemTray`] (on macOS) plus [`WindowsSystemTray`] and [`LinuxSystemTray`] stubs.

use std::sync::{Arc, Mutex};

use cue_core::CuePose;
use serde::{Deserialize, Serialize};

use crate::{PlatformResult, SystemTray};

/// Semantic actions emitted when the user interacts with the OS menu bar / system tray.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum TrayCommand {
    /// Bring the floating Cue HUD into view.
    ShowHud,
    /// Toggle visibility of the floating Cue HUD.
    ToggleHud,
    /// Start or stop voice listening.
    ToggleListen,
    /// Toggle opt-in "Live Dangerously" mode (checkout/payment safeguards always remain active).
    ToggleLiveDangerously,
    /// Open the Aere Cue settings panel.
    OpenSettings,
    /// Gracefully quit Aere Cue.
    Quit,
    /// Direct click on the menu bar icon: open (or close, on a second click) the anchored
    /// GPUI Scribble popover. `anchor_x` / `anchor_y` are the status item button's bottom-center
    /// in global top-left screen points (primary display origin `(0, 0)`), so the popover can
    /// sit directly beneath the icon. `(0.0, 0.0)` means "no anchor available".
    TogglePopover {
        /// Screen-space x of the status item button's bottom-center.
        anchor_x: f64,
        /// Screen-space y of the status item button's bottom edge (top-left origin).
        anchor_y: f64,
    },
}

// `TogglePopover` carries `f64` screen anchors, so `Eq` / `Hash` are implemented by hand
// (bitwise for the anchors) to keep the trait surface of the original unit-only enum.
impl Eq for TrayCommand {}

impl std::hash::Hash for TrayCommand {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&std::mem::discriminant(self), state);
        if let TrayCommand::TogglePopover { anchor_x, anchor_y } = self {
            std::hash::Hash::hash(&anchor_x.to_bits(), state);
            std::hash::Hash::hash(&anchor_y.to_bits(), state);
        }
    }
}

impl TrayCommand {
    /// Ordered list of all canonical tray menu commands for menu construction and tests.
    pub const ALL: [TrayCommand; 6] = [
        TrayCommand::ShowHud,
        TrayCommand::ToggleHud,
        TrayCommand::ToggleListen,
        TrayCommand::ToggleLiveDangerously,
        TrayCommand::OpenSettings,
        TrayCommand::Quit,
    ];

    /// Human-readable menu item label for this command.
    pub const fn menu_label(self) -> &'static str {
        match self {
            TrayCommand::ShowHud => "Show Cue HUD",
            TrayCommand::ToggleHud => "Toggle Cue HUD",
            TrayCommand::ToggleListen => "Toggle Voice Listening",
            TrayCommand::ToggleLiveDangerously => "Live Dangerously Mode",
            TrayCommand::OpenSettings => "Settings…",
            TrayCommand::Quit => "Quit Aere Cue",
            TrayCommand::TogglePopover { .. } => "Open Cue Menu",
        }
    }

    /// Returns `true` for the menu bar icon's direct popover-toggle click.
    pub const fn is_popover_toggle(self) -> bool {
        matches!(self, TrayCommand::TogglePopover { .. })
    }
}

/// Visual state synchronized to the OS menu bar / system tray item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrayState {
    pub pose: CuePose,
    pub live_dangerously: bool,
    pub tooltip: String,
}

impl Default for TrayState {
    fn default() -> Self {
        Self {
            pose: CuePose::Resting,
            live_dangerously: false,
            tooltip: "Aere Cue".to_string(),
        }
    }
}

impl TrayState {
    /// Creates a new [`TrayState`] for the given pose with default tooltip and safe mode.
    pub fn new(pose: CuePose) -> Self {
        Self {
            pose,
            live_dangerously: false,
            tooltip: format!("Aere Cue — {}", tray_pose_label(pose)),
        }
    }
}

/// Callback invoked when the user activates a menu bar / system tray command.
pub type TrayCommandCallback = Box<dyn Fn(TrayCommand) + Send + Sync + 'static>;

/// Compact menu bar / tray indicator symbol for each of the 8 canonical [`CuePose`] states.
pub const fn tray_pose_indicator(pose: CuePose) -> &'static str {
    match pose {
        CuePose::Resting => "◦",
        CuePose::Listening => "◉",
        CuePose::Thinking => "◔",
        CuePose::Acting => "▸",
        CuePose::Confirming => "?",
        CuePose::Done => "✓",
        CuePose::Error => "!",
        CuePose::Paused => "⏸",
    }
}

/// Human-readable status label for each of the 8 canonical [`CuePose`] states.
pub const fn tray_pose_label(pose: CuePose) -> &'static str {
    match pose {
        CuePose::Resting => "Resting",
        CuePose::Listening => "Listening",
        CuePose::Thinking => "Thinking",
        CuePose::Acting => "Acting",
        CuePose::Confirming => "Confirming",
        CuePose::Done => "Done",
        CuePose::Error => "Error",
        CuePose::Paused => "Paused",
    }
}

/// Formats the compact menu bar title string for a [`TrayState`].
pub fn format_tray_title(state: &TrayState) -> String {
    let icon = tray_pose_indicator(state.pose);
    if state.live_dangerously {
        format!("Cue {icon}⚡")
    } else {
        format!("Cue {icon}")
    }
}

/// Formats the hover tooltip string for a [`TrayState`].
pub fn format_tray_tooltip(state: &TrayState) -> String {
    let base = if state.tooltip.trim().is_empty() {
        format!("Aere Cue — {}", tray_pose_label(state.pose))
    } else {
        state.tooltip.clone()
    };
    if state.live_dangerously && !base.contains("Live Dangerously") {
        format!("{base} [Live Dangerously]")
    } else {
        base
    }
}

/// Cross-platform system tray / menu bar controller trait.
pub trait SystemTrayController: Send + Sync {
    /// Installs/shows the OS tray item and registers the command dispatch callback.
    fn start(&self, callback: TrayCommandCallback) -> PlatformResult<()>;

    /// Removes/hides the OS tray item and clears any registered callback.
    fn stop(&self) -> PlatformResult<()>;

    /// Returns `true` while the tray item is active.
    fn is_running(&self) -> bool;

    /// Synchronizes the full [`TrayState`] to the OS tray item.
    fn update_state(&self, state: TrayState) -> PlatformResult<()>;

    /// Returns the most recently applied [`TrayState`].
    fn state(&self) -> TrayState;

    /// Convenience helper to update only the [`CuePose`].
    fn update_pose(&self, pose: CuePose) -> PlatformResult<()> {
        let mut next = self.state();
        next.pose = pose;
        self.update_state(next)
    }

    /// Convenience helper to update only the `live_dangerously` indicator flag.
    fn update_live_dangerously(&self, enabled: bool) -> PlatformResult<()> {
        let mut next = self.state();
        next.live_dangerously = enabled;
        self.update_state(next)
    }

    /// Convenience helper to update only the hover tooltip text.
    fn update_tooltip(&self, tooltip: &str) -> PlatformResult<()> {
        let mut next = self.state();
        next.tooltip = tooltip.to_string();
        self.update_state(next)
    }
}

struct MockTrayInner {
    running: bool,
    state: TrayState,
    history: Vec<TrayState>,
    commands: Vec<TrayCommand>,
    callback: Option<Arc<dyn Fn(TrayCommand) + Send + Sync + 'static>>,
}

/// Deterministic in-memory [`SystemTrayController`] and [`SystemTray`] for headless tests.
pub struct MockSystemTray {
    inner: Mutex<MockTrayInner>,
}

impl Default for MockSystemTray {
    fn default() -> Self {
        Self::new()
    }
}

impl MockSystemTray {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(MockTrayInner {
                running: false,
                state: TrayState::default(),
                history: Vec::new(),
                commands: Vec::new(),
                callback: None,
            }),
        }
    }

    /// Simulates a user clicking a tray menu item, recording the command and invoking the
    /// registered callback when the tray is running.
    pub fn emit_command(&self, command: TrayCommand) {
        let cb = {
            let mut guard = self.inner.lock().unwrap();
            guard.commands.push(command);
            if guard.running {
                guard.callback.clone()
            } else {
                None
            }
        };
        if let Some(callback) = cb {
            callback(command);
        }
    }

    /// Returns all [`TrayState`] updates applied since creation.
    pub fn state_history(&self) -> Vec<TrayState> {
        self.inner.lock().unwrap().history.clone()
    }

    /// Returns all [`TrayCommand`] values emitted via [`Self::emit_command`].
    pub fn recorded_commands(&self) -> Vec<TrayCommand> {
        self.inner.lock().unwrap().commands.clone()
    }
}

impl SystemTrayController for MockSystemTray {
    fn start(&self, callback: TrayCommandCallback) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        guard.running = true;
        guard.callback = Some(Arc::from(callback));
        Ok(())
    }

    fn stop(&self) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        guard.running = false;
        guard.callback = None;
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.inner.lock().unwrap().running
    }

    fn update_state(&self, state: TrayState) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        guard.history.push(state.clone());
        guard.state = state;
        Ok(())
    }

    fn state(&self) -> TrayState {
        self.inner.lock().unwrap().state.clone()
    }
}

impl SystemTray for MockSystemTray {
    fn set_pose(&self, pose: CuePose) -> PlatformResult<()> {
        self.update_pose(pose)
    }

    fn set_tooltip(&self, text: &str) -> PlatformResult<()> {
        self.update_tooltip(text)
    }

    fn current_pose(&self) -> CuePose {
        self.state().pose
    }
}

#[derive(Default)]
struct StubTrayInner {
    running: bool,
    state: TrayState,
    callback: Option<Arc<dyn Fn(TrayCommand) + Send + Sync + 'static>>,
}

/// Windows system tray controller stub (keeps Windows CI clippy-clean without native shell crates).
pub struct WindowsSystemTray {
    inner: Mutex<StubTrayInner>,
}

impl Default for WindowsSystemTray {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsSystemTray {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(StubTrayInner::default()),
        }
    }

    /// Dispatches a tray command into the registered callback when running.
    pub fn dispatch_command(&self, command: TrayCommand) {
        let cb = {
            let guard = self.inner.lock().unwrap();
            if guard.running {
                guard.callback.clone()
            } else {
                None
            }
        };
        if let Some(callback) = cb {
            callback(command);
        }
    }
}

impl SystemTrayController for WindowsSystemTray {
    fn start(&self, callback: TrayCommandCallback) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        guard.running = true;
        guard.callback = Some(Arc::from(callback));
        Ok(())
    }

    fn stop(&self) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        guard.running = false;
        guard.callback = None;
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.inner.lock().unwrap().running
    }

    fn update_state(&self, state: TrayState) -> PlatformResult<()> {
        self.inner.lock().unwrap().state = state;
        Ok(())
    }

    fn state(&self) -> TrayState {
        self.inner.lock().unwrap().state.clone()
    }
}

impl SystemTray for WindowsSystemTray {
    fn set_pose(&self, pose: CuePose) -> PlatformResult<()> {
        self.update_pose(pose)
    }

    fn set_tooltip(&self, text: &str) -> PlatformResult<()> {
        self.update_tooltip(text)
    }

    fn current_pose(&self) -> CuePose {
        self.state().pose
    }
}

/// Linux system tray controller stub (StatusNotifierItem / AppIndicator placeholder).
pub struct LinuxSystemTray {
    inner: Mutex<StubTrayInner>,
}

impl Default for LinuxSystemTray {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxSystemTray {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(StubTrayInner::default()),
        }
    }

    /// Dispatches a tray command into the registered callback when running.
    pub fn dispatch_command(&self, command: TrayCommand) {
        let cb = {
            let guard = self.inner.lock().unwrap();
            if guard.running {
                guard.callback.clone()
            } else {
                None
            }
        };
        if let Some(callback) = cb {
            callback(command);
        }
    }
}

impl SystemTrayController for LinuxSystemTray {
    fn start(&self, callback: TrayCommandCallback) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        guard.running = true;
        guard.callback = Some(Arc::from(callback));
        Ok(())
    }

    fn stop(&self) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        guard.running = false;
        guard.callback = None;
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.inner.lock().unwrap().running
    }

    fn update_state(&self, state: TrayState) -> PlatformResult<()> {
        self.inner.lock().unwrap().state = state;
        Ok(())
    }

    fn state(&self) -> TrayState {
        self.inner.lock().unwrap().state.clone()
    }
}

impl SystemTray for LinuxSystemTray {
    fn set_pose(&self, pose: CuePose) -> PlatformResult<()> {
        self.update_pose(pose)
    }

    fn set_tooltip(&self, text: &str) -> PlatformResult<()> {
        self.update_tooltip(text)
    }

    fn current_pose(&self) -> CuePose {
        self.state().pose
    }
}

/// Native macOS menu bar controller backed by `NSStatusBar.systemStatusBar`.
#[cfg(target_os = "macos")]
pub struct MacOsSystemTray {
    inner: Mutex<MacOsTrayInner>,
}

#[cfg(target_os = "macos")]
struct MacOsTrayInner {
    running: bool,
    state: TrayState,
    callback: Option<Arc<dyn Fn(TrayCommand) + Send + Sync + 'static>>,
    status_item: Option<crate::macos::MacOsStatusItem>,
}

#[cfg(target_os = "macos")]
impl Default for MacOsSystemTray {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "macos")]
impl MacOsSystemTray {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(MacOsTrayInner {
                running: false,
                state: TrayState::default(),
                callback: None,
                status_item: None,
            }),
        }
    }

    /// Dispatches a [`TrayCommand`] to the registered callback when running.
    pub fn dispatch_command(&self, command: TrayCommand) {
        let cb = {
            let guard = self.inner.lock().unwrap();
            if guard.running {
                guard.callback.clone()
            } else {
                None
            }
        };
        if let Some(callback) = cb {
            callback(command);
        }
    }
}

#[cfg(target_os = "macos")]
impl SystemTrayController for MacOsSystemTray {
    fn start(&self, callback: TrayCommandCallback) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        let cb: Arc<dyn Fn(TrayCommand) + Send + Sync + 'static> = Arc::from(callback);
        guard.running = true;
        guard.callback = Some(Arc::clone(&cb));
        if let Some(ref item) = guard.status_item {
            item.set_callback(Some(cb));
            item.apply_state(&guard.state)?;
        } else {
            let item = crate::macos::MacOsStatusItem::with_callback(Some(cb))?;
            item.apply_state(&guard.state)?;
            guard.status_item = Some(item);
        }
        Ok(())
    }

    fn stop(&self) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        guard.running = false;
        guard.callback = None;
        if let Some(ref item) = guard.status_item {
            item.set_callback(None);
        }
        guard.status_item = None;
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.inner.lock().unwrap().running
    }

    fn update_state(&self, state: TrayState) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        if let Some(ref item) = guard.status_item {
            item.apply_state(&state)?;
        }
        guard.state = state;
        Ok(())
    }

    fn state(&self) -> TrayState {
        self.inner.lock().unwrap().state.clone()
    }
}

#[cfg(target_os = "macos")]
impl SystemTray for MacOsSystemTray {
    fn set_pose(&self, pose: CuePose) -> PlatformResult<()> {
        self.update_pose(pose)
    }

    fn set_tooltip(&self, text: &str) -> PlatformResult<()> {
        self.update_tooltip(text)
    }

    fn current_pose(&self) -> CuePose {
        self.state().pose
    }
}

/// Instantiates the default [`SystemTrayController`] for the current target OS.
pub fn default_system_tray() -> Box<dyn SystemTrayController> {
    #[cfg(target_os = "macos")]
    {
        Box::new(MacOsSystemTray::new())
    }
    #[cfg(target_os = "windows")]
    {
        Box::new(WindowsSystemTray::new())
    }
    #[cfg(target_os = "linux")]
    {
        Box::new(LinuxSystemTray::new())
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        Box::new(MockSystemTray::new())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};

    use super::*;

    #[test]
    fn all_eight_poses_have_unique_indicators_and_labels() {
        let mut indicators = HashSet::new();
        let mut labels = HashSet::new();
        for pose in CuePose::ALL {
            let ind = tray_pose_indicator(pose);
            let lbl = tray_pose_label(pose);
            assert!(!ind.is_empty());
            assert!(!lbl.is_empty());
            assert!(
                indicators.insert(ind),
                "duplicate tray indicator '{ind}' for {pose:?}"
            );
            assert!(
                labels.insert(lbl),
                "duplicate tray label '{lbl}' for {pose:?}"
            );
        }
        assert_eq!(indicators.len(), 8);
        assert_eq!(labels.len(), 8);
    }

    #[test]
    fn format_tray_title_and_tooltip_reflect_live_dangerously() {
        let safe = TrayState {
            pose: CuePose::Listening,
            live_dangerously: false,
            tooltip: "Aere Cue — Listening".into(),
        };
        assert_eq!(format_tray_title(&safe), "Cue ◉");
        assert_eq!(format_tray_tooltip(&safe), "Aere Cue — Listening");

        let live = TrayState {
            pose: CuePose::Acting,
            live_dangerously: true,
            tooltip: "Aere Cue — Acting".into(),
        };
        assert_eq!(format_tray_title(&live), "Cue ▸⚡");
        assert_eq!(
            format_tray_tooltip(&live),
            "Aere Cue — Acting [Live Dangerously]"
        );

        let empty_tooltip = TrayState {
            pose: CuePose::Confirming,
            live_dangerously: false,
            tooltip: "   ".into(),
        };
        assert_eq!(format_tray_tooltip(&empty_tooltip), "Aere Cue — Confirming");
    }

    #[test]
    fn tray_command_all_covers_every_variant_with_labels() {
        assert_eq!(TrayCommand::ALL.len(), 6);
        for cmd in TrayCommand::ALL {
            assert!(!cmd.menu_label().is_empty());
        }
    }

    #[test]
    fn mock_system_tray_lifecycle_state_and_commands() {
        let tray = MockSystemTray::new();
        assert!(!tray.is_running());
        assert_eq!(tray.current_pose(), CuePose::Resting);

        let received = Arc::new(Mutex::new(Vec::new()));
        let received_clone = Arc::clone(&received);
        tray.start(Box::new(move |cmd| {
            received_clone.lock().unwrap().push(cmd);
        }))
        .unwrap();
        assert!(tray.is_running());

        tray.update_pose(CuePose::Thinking).unwrap();
        tray.update_live_dangerously(true).unwrap();
        tray.update_tooltip("Planning action").unwrap();

        let state = tray.state();
        assert_eq!(state.pose, CuePose::Thinking);
        assert!(state.live_dangerously);
        assert_eq!(state.tooltip, "Planning action");
        assert_eq!(tray.state_history().len(), 3);

        tray.emit_command(TrayCommand::ToggleHud);
        tray.emit_command(TrayCommand::ToggleListen);
        tray.emit_command(TrayCommand::ToggleLiveDangerously);
        tray.emit_command(TrayCommand::OpenSettings);
        tray.emit_command(TrayCommand::ShowHud);
        tray.emit_command(TrayCommand::Quit);

        assert_eq!(received.lock().unwrap().len(), 6);
        assert_eq!(tray.recorded_commands().len(), 6);

        tray.stop().unwrap();
        assert!(!tray.is_running());

        // Commands emitted while stopped are recorded but do not invoke the cleared callback.
        tray.emit_command(TrayCommand::ShowHud);
        assert_eq!(received.lock().unwrap().len(), 6);
        assert_eq!(tray.recorded_commands().len(), 7);
    }

    #[test]
    fn windows_and_linux_stub_trays_work_cleanly() {
        let win = WindowsSystemTray::new();
        let lin = LinuxSystemTray::new();

        let seen = Arc::new(Mutex::new(Vec::new()));
        let s1 = Arc::clone(&seen);
        win.start(Box::new(move |c| s1.lock().unwrap().push(c)))
            .unwrap();
        win.set_pose(CuePose::Done).unwrap();
        win.set_tooltip("Windows Cue").unwrap();
        assert_eq!(win.current_pose(), CuePose::Done);
        win.dispatch_command(TrayCommand::ToggleHud);
        win.stop().unwrap();

        let s2 = Arc::clone(&seen);
        lin.start(Box::new(move |c| s2.lock().unwrap().push(c)))
            .unwrap();
        lin.set_pose(CuePose::Paused).unwrap();
        lin.set_tooltip("Linux Cue").unwrap();
        assert_eq!(lin.current_pose(), CuePose::Paused);
        lin.dispatch_command(TrayCommand::Quit);
        lin.stop().unwrap();

        assert_eq!(
            *seen.lock().unwrap(),
            vec![TrayCommand::ToggleHud, TrayCommand::Quit]
        );
    }

    #[test]
    fn default_system_tray_starts_updates_and_stops_safely() {
        let tray = default_system_tray();
        tray.start(Box::new(|_| {})).unwrap();
        assert!(tray.is_running());
        for pose in CuePose::ALL {
            tray.update_state(TrayState {
                pose,
                live_dangerously: pose == CuePose::Acting,
                tooltip: format!("Cue — {}", tray_pose_label(pose)),
            })
            .unwrap();
            assert_eq!(tray.state().pose, pose);
        }
        tray.stop().unwrap();
        assert!(!tray.is_running());
    }
}

#[cfg(test)]
mod popover_command_tests {
    use super::*;

    #[test]
    fn toggle_popover_keeps_existing_variants_and_carries_anchor() {
        let cmd = TrayCommand::TogglePopover {
            anchor_x: 912.5,
            anchor_y: 37.0,
        };
        assert_eq!(
            cmd,
            TrayCommand::TogglePopover {
                anchor_x: 912.5,
                anchor_y: 37.0
            }
        );
        assert_ne!(cmd, TrayCommand::ShowHud);
        assert!(cmd.is_popover_toggle());
        assert!(!TrayCommand::OpenSettings.is_popover_toggle());
        assert_eq!(cmd.menu_label(), "Open Cue Menu");

        // Backward-compatible unit variants stay untouched in ALL.
        assert_eq!(TrayCommand::ALL.len(), 6);
        assert!(
            TrayCommand::ALL
                .iter()
                .all(|command| !command.is_popover_toggle())
        );

        // Mock tray forwards the popover toggle to the registered callback.
        let tray = MockSystemTray::new();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen);
        tray.start(Box::new(move |command| {
            seen_clone.lock().unwrap().push(command);
        }))
        .unwrap();
        tray.emit_command(cmd);
        assert_eq!(*seen.lock().unwrap(), vec![cmd]);
    }
}
