//! Cross-platform menu bar / system tray types, controller trait, mock backend, and OS adapters.
//!
//! Provides:
//! - [`TrayCommand`]: semantic actions triggered from the OS menu bar / system tray menu.
//! - [`TrayState`]: current [`CuePose`], `live_dangerously` badge flag, and tooltip string.
//! - [`SystemTrayController`]: lifecycle + state update trait with command callback dispatch.
//! - [`MockSystemTray`]: deterministic in-memory controller for unit/integration tests.
//! - Native [`MacOsSystemTray`] (macOS) and [`WindowsSystemTray`] (`Shell_NotifyIconW`).
//! - [`LinuxSystemTray`]: a state file for panel widgets plus `notify-send` alerts. It draws no
//!   clickable tray icon.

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

/// Windows notification-area controller. Left click opens the popover, right click the menu.
/// Off Windows it only tracks state.
pub struct WindowsSystemTray {
    inner: Arc<Mutex<StubTrayInner>>,
    #[cfg(target_os = "windows")]
    native: Mutex<Option<win32_tray::Icon>>,
}

impl Default for WindowsSystemTray {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsSystemTray {
    pub fn new() -> Self {
        Self {
            inner: Arc::default(),
            #[cfg(target_os = "windows")]
            native: Mutex::new(None),
        }
    }

    /// Dispatches a tray command into the registered callback when running.
    pub fn dispatch_command(&self, command: TrayCommand) {
        dispatch(&self.inner, command);
    }
}

fn dispatch(inner: &Mutex<StubTrayInner>, command: TrayCommand) {
    let callback = {
        let guard = inner.lock().unwrap();
        if guard.running {
            guard.callback.clone()
        } else {
            None
        }
    };
    if let Some(callback) = callback {
        callback(command);
    }
}

impl SystemTrayController for WindowsSystemTray {
    fn start(&self, callback: TrayCommandCallback) -> PlatformResult<()> {
        {
            let mut guard = self.inner.lock().unwrap();
            guard.running = true;
            guard.callback = Some(Arc::from(callback));
        }
        #[cfg(target_os = "windows")]
        {
            let mut native = self.native.lock().unwrap();
            if native.is_none() {
                *native = Some(win32_tray::Icon::show(Arc::clone(&self.inner))?);
            }
        }
        Ok(())
    }

    fn stop(&self) -> PlatformResult<()> {
        {
            let mut guard = self.inner.lock().unwrap();
            guard.running = false;
            guard.callback = None;
        }
        #[cfg(target_os = "windows")]
        {
            // Released before joining so the tray thread is never waited on while locked.
            let icon = self.native.lock().unwrap().take();
            drop(icon);
        }
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.inner.lock().unwrap().running
    }

    fn update_state(&self, state: TrayState) -> PlatformResult<()> {
        self.inner.lock().unwrap().state = state;
        #[cfg(target_os = "windows")]
        if let Some(icon) = self.native.lock().unwrap().as_ref() {
            icon.refresh();
        }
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

/// Linux tray bridge. While running, mirrors [`TrayState`] to
/// `$XDG_RUNTIME_DIR/aere-cue/tray-state.json` and raises a desktop notification when Cue needs
/// attention. It draws no tray icon, so commands arrive only through `dispatch_command`.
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
        #[cfg(target_os = "linux")]
        linux_bridge::publish(&guard.state);
        Ok(())
    }

    fn stop(&self) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        guard.running = false;
        guard.callback = None;
        #[cfg(target_os = "linux")]
        linux_bridge::remove();
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.inner.lock().unwrap().running
    }

    fn update_state(&self, state: TrayState) -> PlatformResult<()> {
        let mut guard = self.inner.lock().unwrap();
        #[cfg(target_os = "linux")]
        if guard.running {
            linux_bridge::publish(&state);
            if let Some(body) = linux_tray_notification(&guard.state, &state) {
                linux_bridge::notify(body);
            }
        }
        guard.state = state;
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

#[cfg(any(target_os = "windows", test))]
const TRAY_ICON_SIZE: usize = 32;

/// Draws the Cue index card for the Windows notification area as top-down `0xAARRGGBB` pixels:
/// open eyes (closed when paused) over a pose-colored stripe, red-bordered in Live Dangerously.
#[cfg(any(target_os = "windows", test))]
fn tray_icon_pixels(pose: CuePose, live_dangerously: bool) -> Vec<u32> {
    const PAPER: u32 = 0xFFFD_F8EC;
    const INK: u32 = 0xFF26_2420;
    const DANGER: u32 = 0xFFD9_3025;
    let stripe = match pose {
        CuePose::Resting => 0xFF9A_958A,
        CuePose::Listening => 0xFF2F_80ED,
        CuePose::Thinking => 0xFF8E_5CD9,
        CuePose::Acting => 0xFFF2_8C28,
        CuePose::Confirming => 0xFFF2_C94C,
        CuePose::Done => 0xFF27_AE60,
        CuePose::Error => 0xFFEB_5757,
        CuePose::Paused => 0xFF4F_4A43,
    };
    let border = if live_dangerously { DANGER } else { INK };
    let eye_rows = if pose == CuePose::Paused {
        13..15
    } else {
        10..16
    };
    let mut pixels = vec![0; TRAY_ICON_SIZE * TRAY_ICON_SIZE];
    for y in 4..28 {
        for x in 1..31 {
            let edge = !(3..29).contains(&x) || !(6..26).contains(&y);
            let eye = eye_rows.contains(&y) && ((9..13).contains(&x) || (19..23).contains(&x));
            pixels[y * TRAY_ICON_SIZE + x] = if edge {
                border
            } else if eye {
                INK
            } else if y >= 20 {
                stripe
            } else {
                PAPER
            };
        }
    }
    pixels
}

/// Notification text for a change worth interrupting the user about.
#[cfg(any(target_os = "linux", test))]
fn linux_tray_notification(previous: &TrayState, next: &TrayState) -> Option<&'static str> {
    if next.live_dangerously && !previous.live_dangerously {
        return Some("Live Dangerously mode is on");
    }
    if next.pose == previous.pose {
        return None;
    }
    match next.pose {
        CuePose::Confirming => Some("Cue is waiting for your confirmation"),
        CuePose::Error => Some("Cue hit an error"),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
mod linux_bridge {
    use std::path::PathBuf;
    use std::process::{Command, Stdio};

    use super::{TrayState, format_tray_title, format_tray_tooltip};

    fn state_path() -> Option<PathBuf> {
        // Unit tests must not touch the developer's session.
        if cfg!(test) {
            return None;
        }
        let runtime = std::env::var_os("XDG_RUNTIME_DIR")?;
        Some(PathBuf::from(runtime).join("aere-cue/tray-state.json"))
    }

    /// Best effort: a missing runtime directory must not break tray state tracking.
    pub(super) fn publish(state: &TrayState) {
        let Some(path) = state_path() else { return };
        let json = serde_json::json!({
            "pose": state.pose,
            "live_dangerously": state.live_dangerously,
            "title": format_tray_title(state),
            "tooltip": format_tray_tooltip(state),
        });
        let staged = path.with_extension("tmp");
        if let Some(dir) = path.parent()
            && std::fs::create_dir_all(dir).is_ok()
            && std::fs::write(&staged, json.to_string()).is_ok()
        {
            let _ = std::fs::rename(staged, path);
        }
    }

    pub(super) fn remove() {
        if let Some(path) = state_path() {
            let _ = std::fs::remove_file(path);
        }
    }

    pub(super) fn notify(body: &str) {
        if cfg!(test) {
            return;
        }
        let child = Command::new("notify-send")
            .args(["--app-name=Aere Cue", "--", "Aere Cue", body])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        if let Ok(mut child) = child {
            // Reaped off-thread so a slow notification daemon never stalls the UI.
            std::thread::spawn(move || child.wait());
        }
    }
}

#[cfg(target_os = "windows")]
mod win32_tray {
    use std::cell::RefCell;
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread::JoinHandle;

    use super::{
        StubTrayInner, TRAY_ICON_SIZE, TrayCommand, dispatch, format_tray_tooltip, tray_icon_pixels,
    };
    use crate::{PlatformError, PlatformResult};

    type Handle = *mut c_void;
    type WindowProc = unsafe extern "system" fn(Handle, u32, usize, isize) -> isize;

    const WM_NULL: u32 = 0x0000;
    const WM_DESTROY: u32 = 0x0002;
    const WM_CLOSE: u32 = 0x0010;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_RBUTTONUP: u32 = 0x0205;
    const WM_TRAY: u32 = 0x8001;
    const WM_REFRESH: u32 = 0x8002;
    const NIM_ADD: u32 = 0;
    const NIM_MODIFY: u32 = 1;
    const NIM_DELETE: u32 = 2;
    const NIF_MESSAGE: u32 = 1;
    const NIF_ICON: u32 = 2;
    const NIF_TIP: u32 = 4;
    const MF_CHECKED: u32 = 0x0008;
    const TPM_RIGHTBUTTON: u32 = 0x0002;
    const TPM_RETURNCMD: u32 = 0x0100;

    #[repr(C)]
    struct NotifyIconData {
        size: u32,
        window: Handle,
        id: u32,
        flags: u32,
        callback_message: u32,
        icon: Handle,
        tip: [u16; 128],
        state: u32,
        state_mask: u32,
        info: [u16; 256],
        version: u32,
        info_title: [u16; 64],
        info_flags: u32,
        guid: [u8; 16],
        balloon_icon: Handle,
    }

    #[repr(C)]
    struct WndClass {
        style: u32,
        proc: WindowProc,
        class_extra: i32,
        window_extra: i32,
        instance: Handle,
        icon: Handle,
        cursor: Handle,
        background: Handle,
        menu_name: *const u16,
        class_name: *const u16,
    }

    #[repr(C)]
    struct Msg {
        window: Handle,
        message: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn Shell_NotifyIconW(message: u32, data: *mut NotifyIconData) -> i32;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassW(class: *const WndClass) -> u16;
        fn RegisterWindowMessageW(name: *const u16) -> u32;
        fn CreateWindowExW(
            ex_style: u32,
            class_name: *const u16,
            title: *const u16,
            style: u32,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            parent: Handle,
            menu: Handle,
            instance: Handle,
            param: Handle,
        ) -> Handle;
        fn DefWindowProcW(window: Handle, message: u32, wparam: usize, lparam: isize) -> isize;
        fn DestroyWindow(window: Handle) -> i32;
        fn GetMessageW(msg: *mut Msg, window: Handle, min: u32, max: u32) -> i32;
        fn TranslateMessage(msg: *const Msg) -> i32;
        fn DispatchMessageW(msg: *const Msg) -> isize;
        fn PostMessageW(window: Handle, message: u32, wparam: usize, lparam: isize) -> i32;
        fn PostQuitMessage(code: i32);
        fn CreateIcon(
            instance: Handle,
            width: i32,
            height: i32,
            planes: u8,
            bits_per_pixel: u8,
            and_bits: *const u8,
            xor_bits: *const u8,
        ) -> Handle;
        fn DestroyIcon(icon: Handle) -> i32;
        fn CreatePopupMenu() -> Handle;
        fn AppendMenuW(menu: Handle, flags: u32, id: usize, text: *const u16) -> i32;
        fn TrackPopupMenu(
            menu: Handle,
            flags: u32,
            x: i32,
            y: i32,
            reserved: i32,
            window: Handle,
            rect: Handle,
        ) -> i32;
        fn DestroyMenu(menu: Handle) -> i32;
        fn GetCursorPos(point: *mut Point) -> i32;
        fn SetForegroundWindow(window: Handle) -> i32;
        fn GetDpiForSystem() -> u32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> Handle;
    }

    struct TrayWindow {
        inner: Arc<Mutex<StubTrayInner>>,
        /// Broadcast by Explorer after it restarts; the icon must then be added again.
        taskbar_created: u32,
        icon: Handle,
    }

    thread_local! {
        static TRAY: RefCell<Option<TrayWindow>> = const { RefCell::new(None) };
    }

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain([0]).collect()
    }

    fn icon_data(window: Handle) -> NotifyIconData {
        let mut data: NotifyIconData = unsafe { std::mem::zeroed() };
        data.size = std::mem::size_of::<NotifyIconData>() as u32;
        data.window = window;
        data.id = 1;
        data
    }

    /// Adds or refreshes the icon from the shared state.
    fn draw(window: Handle, message: u32) {
        // No thread-local borrow is held across the shell call, which can re-enter the proc.
        let Some(inner) = shared() else { return };
        let state = inner.lock().unwrap().state.clone();
        let pixels = tray_icon_pixels(state.pose, state.live_dangerously);
        let bytes: Vec<u8> = pixels.iter().flat_map(|p| p.to_le_bytes()).collect();
        let and_mask = [0u8; TRAY_ICON_SIZE * TRAY_ICON_SIZE / 8];
        let size = TRAY_ICON_SIZE as i32;
        let icon = unsafe {
            CreateIcon(
                GetModuleHandleW(std::ptr::null()),
                size,
                size,
                1,
                32,
                and_mask.as_ptr(),
                bytes.as_ptr(),
            )
        };
        let mut data = icon_data(window);
        data.flags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        data.callback_message = WM_TRAY;
        data.icon = icon;
        let tip = wide(&format_tray_tooltip(&state));
        let len = tip.len().min(data.tip.len() - 1);
        data.tip[..len].copy_from_slice(&tip[..len]);
        unsafe {
            // Fails while no shell is running; TaskbarCreated retries.
            Shell_NotifyIconW(message, &mut data);
        }
        let previous = TRAY.with_borrow_mut(|slot| {
            slot.as_mut()
                .map(|tray| std::mem::replace(&mut tray.icon, icon))
        });
        if let Some(previous) = previous.filter(|icon| !icon.is_null()) {
            unsafe { DestroyIcon(previous) };
        }
    }

    fn shared() -> Option<Arc<Mutex<StubTrayInner>>> {
        TRAY.with_borrow(|slot| slot.as_ref().map(|tray| Arc::clone(&tray.inner)))
    }

    fn show_menu(window: Handle, inner: &Mutex<StubTrayInner>) {
        let live = inner.lock().unwrap().state.live_dangerously;
        let mut cursor = Point::default();
        let choice = unsafe {
            let menu = CreatePopupMenu();
            for (index, command) in TrayCommand::ALL.iter().enumerate() {
                let checked = *command == TrayCommand::ToggleLiveDangerously && live;
                let label = wide(command.menu_label());
                let flags = if checked { MF_CHECKED } else { 0 };
                AppendMenuW(menu, flags, index + 1, label.as_ptr());
            }
            GetCursorPos(&mut cursor);
            // Without foreground the menu would not close on an outside click.
            SetForegroundWindow(window);
            let choice = TrackPopupMenu(
                menu,
                TPM_RETURNCMD | TPM_RIGHTBUTTON,
                cursor.x,
                cursor.y,
                0,
                window,
                std::ptr::null_mut(),
            );
            DestroyMenu(menu);
            PostMessageW(window, WM_NULL, 0, 0);
            choice
        };
        if let Some(command) = usize::try_from(choice)
            .ok()
            .and_then(|id| id.checked_sub(1))
            .and_then(|index| TrayCommand::ALL.get(index))
        {
            dispatch(inner, *command);
        }
    }

    unsafe extern "system" fn window_proc(
        window: Handle,
        message: u32,
        wparam: usize,
        lparam: isize,
    ) -> isize {
        match message {
            WM_TRAY => {
                let Some(inner) = shared() else { return 0 };
                match lparam as u32 {
                    WM_LBUTTONUP => {
                        let mut cursor = Point::default();
                        let scale = unsafe {
                            GetCursorPos(&mut cursor);
                            f64::from(GetDpiForSystem().max(96)) / 96.0
                        };
                        dispatch(
                            &inner,
                            TrayCommand::TogglePopover {
                                anchor_x: f64::from(cursor.x) / scale,
                                anchor_y: f64::from(cursor.y) / scale,
                            },
                        );
                    }
                    WM_RBUTTONUP => show_menu(window, &inner),
                    _ => {}
                }
                0
            }
            WM_REFRESH => {
                draw(window, NIM_MODIFY);
                0
            }
            WM_CLOSE => {
                unsafe {
                    Shell_NotifyIconW(NIM_DELETE, &mut icon_data(window));
                    DestroyWindow(window);
                }
                0
            }
            WM_DESTROY => {
                unsafe { PostQuitMessage(0) };
                0
            }
            _ => {
                let restarted = TRAY.with_borrow(|slot| {
                    slot.as_ref()
                        .is_some_and(|tray| tray.taskbar_created == message)
                });
                if restarted {
                    draw(window, NIM_ADD);
                }
                unsafe { DefWindowProcW(window, message, wparam, lparam) }
            }
        }
    }

    /// The hidden window and message loop behind one notification icon.
    pub(super) struct Icon {
        window: usize,
        thread: Option<JoinHandle<()>>,
    }

    impl Icon {
        pub(super) fn show(inner: Arc<Mutex<StubTrayInner>>) -> PlatformResult<Self> {
            let (ready_tx, ready_rx) = mpsc::channel();
            let thread = std::thread::Builder::new()
                .name("cue-windows-tray".into())
                .spawn(move || unsafe {
                    let class_name = wide("AereCueTray");
                    let instance = GetModuleHandleW(std::ptr::null());
                    let class = WndClass {
                        style: 0,
                        proc: window_proc,
                        class_extra: 0,
                        window_extra: 0,
                        instance,
                        icon: std::ptr::null_mut(),
                        cursor: std::ptr::null_mut(),
                        background: std::ptr::null_mut(),
                        menu_name: std::ptr::null(),
                        class_name: class_name.as_ptr(),
                    };
                    // Fails harmlessly when an earlier tray already registered the class.
                    RegisterClassW(&class);
                    TRAY.set(Some(TrayWindow {
                        inner,
                        taskbar_created: RegisterWindowMessageW(wide("TaskbarCreated").as_ptr()),
                        icon: std::ptr::null_mut(),
                    }));
                    let window = CreateWindowExW(
                        0,
                        class_name.as_ptr(),
                        class_name.as_ptr(),
                        0,
                        0,
                        0,
                        0,
                        0,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        instance,
                        std::ptr::null_mut(),
                    );
                    if window.is_null() {
                        return;
                    }
                    draw(window, NIM_ADD);
                    let _ = ready_tx.send(window as usize);
                    let mut msg: Msg = std::mem::zeroed();
                    while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                        TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                    if let Some(tray) = TRAY.take()
                        && !tray.icon.is_null()
                    {
                        DestroyIcon(tray.icon);
                    }
                })?;
            let window = ready_rx.recv().map_err(|_| {
                PlatformError::Backend("Unable to create the Windows tray window".into())
            })?;
            Ok(Self {
                window,
                thread: Some(thread),
            })
        }

        pub(super) fn refresh(&self) {
            unsafe { PostMessageW(self.window as Handle, WM_REFRESH, 0, 0) };
        }
    }

    impl Drop for Icon {
        fn drop(&mut self) {
            unsafe { PostMessageW(self.window as Handle, WM_CLOSE, 0, 0) };
            // A tray callback may stop the tray; that thread cannot join itself.
            if let Some(thread) = self.thread.take()
                && thread.thread().id() != std::thread::current().id()
            {
                let _ = thread.join();
            }
        }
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
    fn tray_icons_differ_per_pose_and_mode() {
        let mut seen = HashSet::new();
        for pose in CuePose::ALL {
            for live in [false, true] {
                let pixels = tray_icon_pixels(pose, live);
                assert_eq!(pixels.len(), TRAY_ICON_SIZE * TRAY_ICON_SIZE);
                assert!(seen.insert(pixels), "duplicate icon for {pose:?} {live}");
            }
        }
    }

    #[test]
    fn linux_notifies_only_on_new_attention_states() {
        let resting = TrayState::new(CuePose::Resting);
        let confirming = TrayState::new(CuePose::Confirming);
        assert!(linux_tray_notification(&resting, &confirming).is_some());
        assert!(linux_tray_notification(&confirming, &confirming).is_none());
        assert!(linux_tray_notification(&confirming, &resting).is_none());

        let live = TrayState {
            live_dangerously: true,
            ..resting.clone()
        };
        assert!(linux_tray_notification(&resting, &live).is_some());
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
