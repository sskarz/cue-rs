//! Global hotkey listener trait, double-tap state machine, and platform backends.
//!
//! Supports Aere Cue's core global shortcuts:
//! - `Option+Space` -> [`HotkeyEvent::ToggleListen`]
//! - Double `Option+Space` (within 400ms) -> [`HotkeyEvent::TypeMode`]
//! - Double `Esc` (within 400ms) -> [`HotkeyEvent::EmergencyStop`]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::{PlatformError, PlatformResult};

/// Default maximum interval between two taps to trigger a double-tap hotkey.
pub const DEFAULT_DOUBLE_TAP_WINDOW: Duration = Duration::from_millis(400);

/// High-level semantic hotkey events emitted by a [`HotkeyListener`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HotkeyEvent {
    /// Single `Option+Space`: start or stop voice listening.
    ToggleListen,
    /// Double `Option+Space` within the tap window: open typed command mode.
    TypeMode,
    /// Double `Esc` within the tap window: immediately abort active agent execution.
    EmergencyStop,
}

/// Platform-neutral identity of a pressed key, as far as Cue's shortcuts care.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Space,
    Escape,
    /// Shift, Control, Alt/Option or Super/Command on its own. Never cancels a double-tap.
    Modifier,
    Other,
}

/// Modifiers held while a [`Key`] goes down. Shift is deliberately ignored by all shortcuts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeyModifiers {
    /// Alt / Option.
    pub alt: bool,
    pub ctrl: bool,
    /// Command / Windows / Super.
    pub meta: bool,
}

/// Callback invoked whenever a global hotkey event is detected.
pub type HotkeyCallback = Box<dyn Fn(HotkeyEvent) + Send + Sync + 'static>;

/// OS-abstract global hotkey listener.
pub trait HotkeyListener: Send + Sync {
    /// Starts listening for global hotkeys and dispatches matches to `callback`.
    fn start(&self, callback: HotkeyCallback) -> PlatformResult<()>;

    /// Stops listening and releases any underlying OS hook/thread.
    fn stop(&self) -> PlatformResult<()>;

    /// Returns `true` while the listener is actively running.
    fn is_running(&self) -> bool;
}

/// Pure-Rust state machine detecting double-`Esc` and double-`Option+Space` taps
/// within a configurable time window (default 400ms).
#[derive(Debug, Clone)]
pub struct DoubleTapDetector {
    window: Duration,
    last_escape: Option<Instant>,
    last_option_space: Option<Instant>,
}

impl Default for DoubleTapDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl DoubleTapDetector {
    /// Creates a detector with the default 400ms double-tap window.
    pub fn new() -> Self {
        Self::with_window(DEFAULT_DOUBLE_TAP_WINDOW)
    }

    /// Creates a detector with a custom double-tap window.
    pub fn with_window(window: Duration) -> Self {
        Self {
            window,
            last_escape: None,
            last_option_space: None,
        }
    }

    /// Returns the configured double-tap window.
    pub fn window(&self) -> Duration {
        self.window
    }

    /// Clears any pending first-tap timestamps.
    pub fn reset(&mut self) {
        self.last_escape = None;
        self.last_option_space = None;
    }

    /// Records an `Esc` key press at `now`.
    ///
    /// Returns `Some(HotkeyEvent::EmergencyStop)` on the second `Esc` within the window,
    /// resetting state so a third tap starts a fresh sequence.
    pub fn on_escape(&mut self, now: Instant) -> Option<HotkeyEvent> {
        self.last_option_space = None;
        if let Some(prev) = self.last_escape
            && now.saturating_duration_since(prev) <= self.window
        {
            self.last_escape = None;
            return Some(HotkeyEvent::EmergencyStop);
        }
        self.last_escape = Some(now);
        None
    }

    /// Records an `Option+Space` key press at `now`.
    ///
    /// Returns [`HotkeyEvent::ToggleListen`] on the first tap and [`HotkeyEvent::TypeMode`]
    /// if a second tap arrives within the double-tap window.
    pub fn on_option_space(&mut self, now: Instant) -> HotkeyEvent {
        self.last_escape = None;
        if let Some(prev) = self.last_option_space
            && now.saturating_duration_since(prev) <= self.window
        {
            self.last_option_space = None;
            return HotkeyEvent::TypeMode;
        }
        self.last_option_space = Some(now);
        HotkeyEvent::ToggleListen
    }

    /// Records any unrelated key press, cancelling pending double-tap sequences.
    pub fn on_other_key(&mut self) {
        self.reset();
    }

    /// Shared key-down entry point used by the macOS, Windows and Linux listeners.
    ///
    /// `Alt+Space` talks (twice: type mode), `Esc Esc` stops, other keys cancel a pending
    /// double-tap.
    pub fn on_key_down(
        &mut self,
        key: Key,
        modifiers: KeyModifiers,
        now: Instant,
    ) -> Option<HotkeyEvent> {
        let KeyModifiers { alt, ctrl, meta } = modifiers;
        match key {
            Key::Modifier => None,
            Key::Escape if !alt && !ctrl && !meta => self.on_escape(now),
            Key::Space if alt && !ctrl && !meta => Some(self.on_option_space(now)),
            _ => {
                self.on_other_key();
                None
            }
        }
    }

    /// Translates a raw macOS `CGEvent` key-down (`keycode` + `CGEventFlags`) into a
    /// [`HotkeyEvent`] using this detector.
    pub fn on_macos_key_down(
        &mut self,
        keycode: u16,
        flags: u64,
        now: Instant,
    ) -> Option<HotkeyEvent> {
        const KEYCODE_SPACE: u16 = 0x31;
        const KEYCODE_ESCAPE: u16 = 0x35;
        const MASK_CONTROL: u64 = 0x0004_0000;
        const MASK_ALTERNATE: u64 = 0x0008_0000;
        const MASK_COMMAND: u64 = 0x0010_0000;

        let key = match keycode {
            KEYCODE_SPACE => Key::Space,
            KEYCODE_ESCAPE => Key::Escape,
            _ => Key::Other,
        };
        let modifiers = KeyModifiers {
            alt: (flags & MASK_ALTERNATE) != 0,
            ctrl: (flags & MASK_CONTROL) != 0,
            meta: (flags & MASK_COMMAND) != 0,
        };
        self.on_key_down(key, modifiers, now)
    }
}

/// Down/up bookkeeping for the Windows and Linux listeners: drops auto-repeat and remembers
/// whether an `Alt+Space` press belongs to Cue, so it can be kept from the focused app.
#[cfg(any(target_os = "windows", target_os = "linux", test))]
#[derive(Debug, Default)]
struct KeyTracker {
    detector: DoubleTapDetector,
    /// `Some(consumed)` while Space is held.
    space: Option<bool>,
    escape_held: bool,
}

#[cfg(any(target_os = "windows", target_os = "linux", test))]
impl KeyTracker {
    /// Returns the detected hotkey and whether this key press should be swallowed.
    fn key_down(
        &mut self,
        key: Key,
        modifiers: KeyModifiers,
        now: Instant,
    ) -> (Option<HotkeyEvent>, bool) {
        match key {
            Key::Space => {
                if let Some(consumed) = self.space {
                    return (None, consumed);
                }
                let ours = modifiers.alt && !modifiers.ctrl && !modifiers.meta;
                self.space = Some(ours);
                (self.detector.on_key_down(key, modifiers, now), ours)
            }
            Key::Escape => {
                if std::mem::replace(&mut self.escape_held, true) {
                    return (None, false);
                }
                (self.detector.on_key_down(key, modifiers, now), false)
            }
            _ => (self.detector.on_key_down(key, modifiers, now), false),
        }
    }

    /// Returns whether this key release should be swallowed.
    fn key_up(&mut self, key: Key) -> bool {
        match key {
            Key::Space => self.space.take().unwrap_or(false),
            Key::Escape => {
                self.escape_held = false;
                false
            }
            _ => false,
        }
    }
}

/// Deterministic in-memory [`HotkeyListener`] for unit tests and headless harnesses.
pub struct MockHotkeyListener {
    state: Mutex<MockHotkeyState>,
}

struct MockHotkeyState {
    running: bool,
    callback: Option<Arc<dyn Fn(HotkeyEvent) + Send + Sync>>,
    detector: DoubleTapDetector,
    emitted: Vec<HotkeyEvent>,
}

impl Default for MockHotkeyListener {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for MockHotkeyListener {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.state.lock().unwrap();
        f.debug_struct("MockHotkeyListener")
            .field("running", &guard.running)
            .field("emitted", &guard.emitted)
            .finish()
    }
}

impl MockHotkeyListener {
    pub fn new() -> Self {
        Self::with_window(DEFAULT_DOUBLE_TAP_WINDOW)
    }

    pub fn with_window(window: Duration) -> Self {
        Self {
            state: Mutex::new(MockHotkeyState {
                running: false,
                callback: None,
                detector: DoubleTapDetector::with_window(window),
                emitted: Vec::new(),
            }),
        }
    }

    /// Directly dispatches a [`HotkeyEvent`] if the listener is currently running.
    pub fn emit(&self, event: HotkeyEvent) {
        let cb = {
            let mut guard = self.state.lock().unwrap();
            if !guard.running {
                return;
            }
            guard.emitted.push(event);
            guard.callback.clone()
        };
        if let Some(cb) = cb {
            cb(event);
        }
    }

    /// Feeds a simulated `Esc` key press at `now` through the internal [`DoubleTapDetector`].
    pub fn press_escape(&self, now: Instant) -> Option<HotkeyEvent> {
        let (event, cb) = {
            let mut guard = self.state.lock().unwrap();
            if !guard.running {
                return None;
            }
            let event = guard.detector.on_escape(now);
            if let Some(ev) = event {
                guard.emitted.push(ev);
            }
            (event, guard.callback.clone())
        };
        if let (Some(ev), Some(cb)) = (event, cb) {
            cb(ev);
        }
        event
    }

    /// Feeds a simulated `Option+Space` key press at `now` through the internal [`DoubleTapDetector`].
    pub fn press_option_space(&self, now: Instant) -> Option<HotkeyEvent> {
        let (event, cb) = {
            let mut guard = self.state.lock().unwrap();
            if !guard.running {
                return None;
            }
            let event = guard.detector.on_option_space(now);
            guard.emitted.push(event);
            (event, guard.callback.clone())
        };
        if let Some(cb) = cb {
            cb(event);
        }
        Some(event)
    }

    /// Returns a snapshot of all events emitted since creation or last clear.
    pub fn emitted_events(&self) -> Vec<HotkeyEvent> {
        self.state.lock().unwrap().emitted.clone()
    }

    /// Clears recorded emitted events.
    pub fn clear_events(&self) {
        self.state.lock().unwrap().emitted.clear();
    }
}

impl HotkeyListener for MockHotkeyListener {
    fn start(&self, callback: HotkeyCallback) -> PlatformResult<()> {
        let mut guard = self.state.lock().unwrap();
        guard.running = true;
        guard.callback = Some(Arc::from(callback));
        guard.detector.reset();
        Ok(())
    }

    fn stop(&self) -> PlatformResult<()> {
        let mut guard = self.state.lock().unwrap();
        guard.running = false;
        guard.callback = None;
        guard.detector.reset();
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.state.lock().unwrap().running
    }
}

/// Windows global hotkey listener: a `WH_KEYBOARD_LL` hook on a dedicated message-loop thread.
///
/// `Alt+Space` is swallowed so it does not also open the focused window's system menu; `Esc` is
/// only observed. Keys typed into elevated windows are not delivered to a non-elevated process.
/// On other operating systems `start` reports [`PlatformError::NotImplemented`].
#[derive(Debug, Default)]
pub struct WindowsHotkeyListener {
    running: Arc<AtomicBool>,
    #[cfg(target_os = "windows")]
    worker: Mutex<Option<(u32, std::thread::JoinHandle<()>)>>,
}

impl WindowsHotkeyListener {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Linux global hotkey listener for X11 (`libX11` + `libXi`, loaded at runtime).
///
/// `Alt+Space` is grabbed on the root window; keys, including `Esc`, are observed through XInput2
/// raw events. Under XWayland only keys typed into X11 windows are visible. Without `DISPLAY`
/// `start` fails with an explanation; on other operating systems it reports
/// [`PlatformError::NotImplemented`].
#[derive(Debug, Default)]
pub struct LinuxHotkeyListener {
    running: Arc<AtomicBool>,
    #[cfg(target_os = "linux")]
    worker: Mutex<Option<linux_hotkeys::Worker>>,
}

impl LinuxHotkeyListener {
    pub fn new() -> Self {
        Self::default()
    }
}

#[cfg(not(target_os = "windows"))]
impl HotkeyListener for WindowsHotkeyListener {
    fn start(&self, _callback: HotkeyCallback) -> PlatformResult<()> {
        Err(PlatformError::NotImplemented {
            os: "windows",
            capability: "global_hotkeys",
        })
    }

    fn stop(&self) -> PlatformResult<()> {
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }
}

#[cfg(not(target_os = "linux"))]
impl HotkeyListener for LinuxHotkeyListener {
    fn start(&self, _callback: HotkeyCallback) -> PlatformResult<()> {
        Err(PlatformError::NotImplemented {
            os: "linux",
            capability: "global_hotkeys",
        })
    }

    fn stop(&self) -> PlatformResult<()> {
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }
}

#[cfg(target_os = "windows")]
mod windows_hotkeys {
    use std::cell::RefCell;
    use std::ffi::c_void;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, mpsc};
    use std::time::Instant;

    use super::{
        HotkeyCallback, HotkeyEvent, HotkeyListener, Key, KeyModifiers, KeyTracker,
        WindowsHotkeyListener,
    };
    use crate::{PlatformError, PlatformResult};

    const WH_KEYBOARD_LL: i32 = 13;
    const WM_QUIT: u32 = 0x0012;
    const WM_KEYDOWN: usize = 0x0100;
    const WM_KEYUP: usize = 0x0101;
    const WM_SYSKEYDOWN: usize = 0x0104;
    const WM_SYSKEYUP: usize = 0x0105;
    const VK_SHIFT: u32 = 0x10;
    const VK_CONTROL: u32 = 0x11;
    const VK_MENU: u32 = 0x12;
    const VK_ESCAPE: u32 = 0x1B;
    const VK_SPACE: u32 = 0x20;
    const VK_LWIN: u32 = 0x5B;
    const VK_RWIN: u32 = 0x5C;
    /// Unassigned virtual key, tapped so that releasing Alt alone does not focus the menu bar.
    const VK_MENU_MASK: u8 = 0xE8;
    const KEYEVENTF_KEYUP: u32 = 0x0002;
    /// `dwExtraInfo` tag on our own synthesized events.
    const OWN_EVENT: usize = 0x4355_4531;

    #[repr(C)]
    struct KbdLlHookStruct {
        vk_code: u32,
        scan_code: u32,
        flags: u32,
        time: u32,
        extra_info: usize,
    }

    #[repr(C)]
    struct Msg {
        hwnd: *mut c_void,
        message: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        x: i32,
        y: i32,
    }

    type HookProc = unsafe extern "system" fn(i32, usize, isize) -> isize;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetWindowsHookExW(
            id: i32,
            proc: HookProc,
            module: *mut c_void,
            thread: u32,
        ) -> *mut c_void;
        fn UnhookWindowsHookEx(hook: *mut c_void) -> i32;
        fn CallNextHookEx(hook: *mut c_void, code: i32, wparam: usize, lparam: isize) -> isize;
        fn GetMessageW(msg: *mut Msg, hwnd: *mut c_void, min: u32, max: u32) -> i32;
        fn PeekMessageW(msg: *mut Msg, hwnd: *mut c_void, min: u32, max: u32, remove: u32) -> i32;
        fn PostThreadMessageW(thread: u32, message: u32, wparam: usize, lparam: isize) -> i32;
        fn GetAsyncKeyState(vk: i32) -> i16;
        fn keybd_event(vk: u8, scan: u8, flags: u32, extra_info: usize);
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    }

    struct HookState {
        tracker: KeyTracker,
        callback: Arc<dyn Fn(HotkeyEvent) + Send + Sync>,
    }

    thread_local! {
        // Low-level hooks carry no user pointer but always run on the installing thread.
        static HOOK_STATE: RefCell<Option<HookState>> = const { RefCell::new(None) };
    }

    fn key_for(vk: u32) -> Key {
        match vk {
            VK_SPACE => Key::Space,
            VK_ESCAPE => Key::Escape,
            VK_SHIFT | VK_CONTROL | VK_MENU | VK_LWIN | VK_RWIN | 0xA0..=0xA5 => Key::Modifier,
            _ => Key::Other,
        }
    }

    fn is_down(vk: u32) -> bool {
        unsafe { GetAsyncKeyState(vk as i32) < 0 }
    }

    /// Handles one key message; returns `true` when it must not reach the focused app.
    fn handle_key(message: usize, vk: u32) -> bool {
        let key = key_for(vk);
        let (event, consume, callback) = HOOK_STATE.with_borrow_mut(|slot| {
            let Some(state) = slot.as_mut() else {
                return (None, false, None);
            };
            match message {
                WM_KEYDOWN | WM_SYSKEYDOWN => {
                    let modifiers = KeyModifiers {
                        alt: is_down(VK_MENU),
                        ctrl: is_down(VK_CONTROL),
                        meta: is_down(VK_LWIN) || is_down(VK_RWIN),
                    };
                    let (event, consume) = state.tracker.key_down(key, modifiers, Instant::now());
                    (event, consume, Some(Arc::clone(&state.callback)))
                }
                WM_KEYUP | WM_SYSKEYUP => (None, state.tracker.key_up(key), None),
                _ => (None, false, None),
            }
        });
        // The borrow is released first: synthesized input can re-enter the hook.
        if let (Some(event), Some(callback)) = (event, callback) {
            if event != HotkeyEvent::EmergencyStop {
                unsafe {
                    keybd_event(VK_MENU_MASK, 0, 0, OWN_EVENT);
                    keybd_event(VK_MENU_MASK, 0, KEYEVENTF_KEYUP, OWN_EVENT);
                }
            }
            callback(event);
        }
        consume
    }

    unsafe extern "system" fn hook_proc(code: i32, wparam: usize, lparam: isize) -> isize {
        if code >= 0 && lparam != 0 {
            let info = unsafe { &*(lparam as *const KbdLlHookStruct) };
            if info.extra_info != OWN_EVENT && handle_key(wparam, info.vk_code) {
                return 1;
            }
        }
        unsafe { CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam) }
    }

    impl HotkeyListener for WindowsHotkeyListener {
        fn start(&self, callback: HotkeyCallback) -> PlatformResult<()> {
            let mut worker = self.worker.lock().unwrap();
            if worker.is_some() {
                return Err(PlatformError::InvalidInput(
                    "Windows hotkey listener is already running".into(),
                ));
            }
            let callback: Arc<dyn Fn(HotkeyEvent) + Send + Sync> = Arc::from(callback);
            let running = Arc::clone(&self.running);
            let (ready_tx, ready_rx) = mpsc::channel();
            let thread = std::thread::Builder::new()
                .name("cue-windows-hotkeys".into())
                .spawn(move || unsafe {
                    let mut msg: Msg = std::mem::zeroed();
                    // Creates the thread's message queue so `stop` can always post WM_QUIT.
                    PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, 0);
                    HOOK_STATE.set(Some(HookState {
                        tracker: KeyTracker::default(),
                        callback,
                    }));
                    let hook = SetWindowsHookExW(
                        WH_KEYBOARD_LL,
                        hook_proc,
                        GetModuleHandleW(std::ptr::null()),
                        0,
                    );
                    if hook.is_null() {
                        let _ = ready_tx.send(Err(std::io::Error::last_os_error()));
                        return;
                    }
                    running.store(true, Ordering::SeqCst);
                    let _ = ready_tx.send(Ok(GetCurrentThreadId()));
                    while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {}
                    UnhookWindowsHookEx(hook);
                    HOOK_STATE.set(None);
                    running.store(false, Ordering::SeqCst);
                })?;
            match ready_rx.recv() {
                Ok(Ok(thread_id)) => {
                    *worker = Some((thread_id, thread));
                    Ok(())
                }
                Ok(Err(err)) => {
                    let _ = thread.join();
                    Err(PlatformError::Backend(format!(
                        "Unable to install the Windows keyboard hook: {err}"
                    )))
                }
                Err(_) => Err(PlatformError::Backend(
                    "Windows hotkey thread exited during startup".into(),
                )),
            }
        }

        fn stop(&self) -> PlatformResult<()> {
            let worker = self.worker.lock().unwrap().take();
            if let Some((thread_id, thread)) = worker {
                unsafe { PostThreadMessageW(thread_id, WM_QUIT, 0, 0) };
                // A callback may stop its own listener; that thread cannot join itself.
                if thread.thread().id() != std::thread::current().id() {
                    let _ = thread.join();
                }
            }
            self.running.store(false, Ordering::SeqCst);
            Ok(())
        }

        fn is_running(&self) -> bool {
            self.running.load(Ordering::SeqCst)
        }
    }

    impl Drop for WindowsHotkeyListener {
        fn drop(&mut self) {
            let _ = self.stop();
        }
    }
}

#[cfg(target_os = "linux")]
mod linux_hotkeys {
    use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::thread::JoinHandle;
    use std::time::Instant;

    use super::{
        HotkeyCallback, HotkeyEvent, HotkeyListener, Key, KeyModifiers, KeyTracker,
        LinuxHotkeyListener,
    };
    use crate::{PlatformError, PlatformResult};

    type Display = *mut c_void;
    type Window = c_ulong;

    const GENERIC_EVENT: c_int = 35;
    const XI_ALL_MASTER_DEVICES: c_int = 1;
    const XI_RAW_KEY_PRESS: c_int = 13;
    const XI_RAW_KEY_RELEASE: c_int = 14;
    const GRAB_MODE_ASYNC: c_int = 1;
    const LOCK_MASK: c_uint = 1 << 1;
    const MOD1_MASK: c_uint = 1 << 3;
    const MOD2_MASK: c_uint = 1 << 4;
    const POLLIN: i16 = 1;
    const RTLD_NOW: c_int = 2;

    const XK_SPACE: c_ulong = 0x0020;
    const XK_ESCAPE: c_ulong = 0xff1b;
    const XK_SHIFT_L: c_ulong = 0xffe1;
    const XK_SHIFT_R: c_ulong = 0xffe2;
    const XK_CONTROL_L: c_ulong = 0xffe3;
    const XK_CONTROL_R: c_ulong = 0xffe4;
    const XK_ALT_L: c_ulong = 0xffe9;
    const XK_ALT_R: c_ulong = 0xffea;
    const XK_SUPER_L: c_ulong = 0xffeb;
    const XK_SUPER_R: c_ulong = 0xffec;

    /// Xlib's `XEvent` union is `long pad[24]`.
    #[repr(C)]
    union XEvent {
        kind: c_int,
        cookie: std::mem::ManuallyDrop<GenericEventCookie>,
        pad: [c_long; 24],
    }

    #[repr(C)]
    struct GenericEventCookie {
        kind: c_int,
        serial: c_ulong,
        send_event: c_int,
        display: Display,
        extension: c_int,
        evtype: c_int,
        cookie: c_uint,
        data: *mut c_void,
    }

    /// Leading fields of `XIRawEvent`.
    #[repr(C)]
    struct XiRawEvent {
        kind: c_int,
        serial: c_ulong,
        send_event: c_int,
        display: Display,
        extension: c_int,
        evtype: c_int,
        time: c_ulong,
        deviceid: c_int,
        sourceid: c_int,
        detail: c_int,
    }

    #[repr(C)]
    struct XiEventMask {
        deviceid: c_int,
        mask_len: c_int,
        mask: *mut u8,
    }

    #[repr(C)]
    struct PollFd {
        fd: c_int,
        events: i16,
        revents: i16,
    }

    type ErrorHandler = Option<unsafe extern "C" fn(Display, *mut c_void) -> c_int>;

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn poll(fds: *mut PollFd, count: c_ulong, timeout: c_int) -> c_int;
    }

    macro_rules! x_library {
        ($name:ident, $soname:literal, { $($field:ident = $symbol:literal: $ty:ty,)* }) => {
            struct $name { $($field: $ty,)* }

            impl $name {
                fn load() -> Result<Self, String> {
                    unsafe {
                        let lib = dlopen($soname.as_ptr(), RTLD_NOW);
                        if lib.is_null() {
                            return Err(format!(
                                "Global hotkeys need {}; install it with your package manager",
                                $soname.to_string_lossy()
                            ));
                        }
                        Ok(Self {
                            $($field: {
                                let symbol = dlsym(lib, $symbol.as_ptr());
                                if symbol.is_null() {
                                    return Err(format!("{:?} is missing from {:?}", $symbol, $soname));
                                }
                                std::mem::transmute::<*mut c_void, $ty>(symbol)
                            },)*
                        })
                    }
                }
            }
        };
    }

    x_library!(Xlib, c"libX11.so.6", {
        open_display = c"XOpenDisplay": unsafe extern "C" fn(*const c_char) -> Display,
        close_display = c"XCloseDisplay": unsafe extern "C" fn(Display) -> c_int,
        default_root = c"XDefaultRootWindow": unsafe extern "C" fn(Display) -> Window,
        keycode = c"XKeysymToKeycode": unsafe extern "C" fn(Display, c_ulong) -> u8,
        grab_key = c"XGrabKey":
            unsafe extern "C" fn(Display, c_int, c_uint, Window, c_int, c_int, c_int) -> c_int,
        query_extension = c"XQueryExtension":
            unsafe extern "C" fn(Display, *const c_char, *mut c_int, *mut c_int, *mut c_int) -> c_int,
        set_error_handler = c"XSetErrorHandler":
            unsafe extern "C" fn(ErrorHandler) -> ErrorHandler,
        sync = c"XSync": unsafe extern "C" fn(Display, c_int) -> c_int,
        pending = c"XPending": unsafe extern "C" fn(Display) -> c_int,
        next_event = c"XNextEvent": unsafe extern "C" fn(Display, *mut XEvent) -> c_int,
        event_data = c"XGetEventData":
            unsafe extern "C" fn(Display, *mut GenericEventCookie) -> c_int,
        free_event_data = c"XFreeEventData":
            unsafe extern "C" fn(Display, *mut GenericEventCookie),
        connection_fd = c"XConnectionNumber": unsafe extern "C" fn(Display) -> c_int,
    });

    x_library!(XInput, c"libXi.so.6", {
        query_version = c"XIQueryVersion":
            unsafe extern "C" fn(Display, *mut c_int, *mut c_int) -> c_int,
        select_events = c"XISelectEvents":
            unsafe extern "C" fn(Display, Window, *mut XiEventMask, c_int) -> c_int,
    });

    static GRAB_REFUSED: AtomicBool = AtomicBool::new(false);
    /// Xlib's error handler is process-wide.
    static GRAB_LOCK: Mutex<()> = Mutex::new(());

    unsafe extern "C" fn record_grab_error(_display: Display, _event: *mut c_void) -> c_int {
        GRAB_REFUSED.store(true, Ordering::SeqCst);
        0
    }

    struct Session {
        x: Xlib,
        display: Display,
        xi_opcode: c_int,
        space: c_int,
        escape: c_int,
        /// Keycodes for Alt, Control, Super and Shift (0 when unmapped).
        alt: [c_int; 2],
        ctrl: [c_int; 2],
        meta: [c_int; 2],
        shift: [c_int; 2],
    }

    impl Drop for Session {
        fn drop(&mut self) {
            // Closing the connection also releases the key grabs.
            unsafe { (self.x.close_display)(self.display) };
        }
    }

    impl Session {
        fn open() -> Result<Self, String> {
            if std::env::var_os("DISPLAY").is_none_or(|d| d.is_empty()) {
                return Err("Global hotkeys need an X11 server, but DISPLAY is not set \
                            (pure Wayland or headless session). Enable XWayland or log in to an \
                            X11 session."
                    .into());
            }
            if std::env::var_os("WAYLAND_DISPLAY").is_some() {
                eprintln!(
                    "cue: on Wayland, global hotkeys (including Esc Esc) only see keys typed into \
                     XWayland windows"
                );
            }
            let x = Xlib::load()?;
            let xi = XInput::load()?;
            let display = unsafe { (x.open_display)(std::ptr::null()) };
            if display.is_null() {
                return Err("Unable to open the X11 display named by DISPLAY".into());
            }
            let code = |keysym| unsafe { c_int::from((x.keycode)(display, keysym)) };
            let mut session = Session {
                space: code(XK_SPACE),
                escape: code(XK_ESCAPE),
                alt: [code(XK_ALT_L), code(XK_ALT_R)],
                ctrl: [code(XK_CONTROL_L), code(XK_CONTROL_R)],
                meta: [code(XK_SUPER_L), code(XK_SUPER_R)],
                shift: [code(XK_SHIFT_L), code(XK_SHIFT_R)],
                xi_opcode: 0,
                display,
                x,
            };

            let (mut event, mut error) = (0, 0);
            let found = unsafe {
                (session.x.query_extension)(
                    display,
                    c"XInputExtension".as_ptr(),
                    &mut session.xi_opcode,
                    &mut event,
                    &mut error,
                )
            };
            let (mut major, mut minor) = (2, 2);
            if found == 0 || unsafe { (xi.query_version)(display, &mut major, &mut minor) } != 0 {
                return Err("Global hotkeys need the XInput 2 extension on the X server".into());
            }

            let root = unsafe { (session.x.default_root)(display) };
            let mut bits = [0u8; 2];
            for event in [XI_RAW_KEY_PRESS, XI_RAW_KEY_RELEASE] {
                bits[(event >> 3) as usize] |= 1 << (event & 7);
            }
            let mut mask = XiEventMask {
                deviceid: XI_ALL_MASTER_DEVICES,
                mask_len: bits.len() as c_int,
                mask: bits.as_mut_ptr(),
            };
            if unsafe { (xi.select_events)(display, root, &mut mask, 1) } != 0 {
                return Err("Unable to subscribe to XInput 2 raw key events".into());
            }
            session.grab_alt_space(root);
            Ok(session)
        }

        /// Keeps `Alt+Space` from the focused app, with and without Caps/Num Lock.
        fn grab_alt_space(&self, root: Window) {
            let _guard = GRAB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            GRAB_REFUSED.store(false, Ordering::SeqCst);
            unsafe {
                (self.x.sync)(self.display, 0);
                let previous = (self.x.set_error_handler)(Some(record_grab_error));
                for locks in [0, LOCK_MASK, MOD2_MASK, LOCK_MASK | MOD2_MASK] {
                    (self.x.grab_key)(
                        self.display,
                        self.space,
                        MOD1_MASK | locks,
                        root,
                        0,
                        GRAB_MODE_ASYNC,
                        GRAB_MODE_ASYNC,
                    );
                }
                (self.x.sync)(self.display, 0);
                (self.x.set_error_handler)(previous);
            }
            // Raw events still report the shortcut, so keep running (and keep Esc Esc alive).
            if GRAB_REFUSED.load(Ordering::SeqCst) {
                eprintln!(
                    "cue: Alt+Space is already bound by the desktop or another app; it will \
                     trigger both. Unbind it in your keyboard settings."
                );
            }
        }

        fn modifiers(&self, held: &[c_int]) -> KeyModifiers {
            let any = |codes: [c_int; 2]| codes.iter().any(|c| *c != 0 && held.contains(c));
            KeyModifiers {
                alt: any(self.alt),
                ctrl: any(self.ctrl),
                meta: any(self.meta),
            }
        }

        fn key(&self, code: c_int) -> Key {
            if code == self.space {
                Key::Space
            } else if code == self.escape {
                Key::Escape
            } else if [self.alt, self.ctrl, self.meta, self.shift]
                .iter()
                .any(|pair| pair.contains(&code))
            {
                Key::Modifier
            } else {
                Key::Other
            }
        }

        /// Dispatches events until `stop` becomes readable or the X connection drops.
        fn run(&self, stop: &UnixStream, callback: &(dyn Fn(HotkeyEvent) + Send + Sync)) {
            let mut tracker = KeyTracker::default();
            let mut held_modifiers: Vec<c_int> = Vec::new();
            let mut fds = [
                PollFd {
                    fd: unsafe { (self.x.connection_fd)(self.display) },
                    events: POLLIN,
                    revents: 0,
                },
                PollFd {
                    fd: stop.as_raw_fd(),
                    events: POLLIN,
                    revents: 0,
                },
            ];
            loop {
                while unsafe { (self.x.pending)(self.display) } > 0 {
                    let mut event = XEvent { pad: [0; 24] };
                    unsafe { (self.x.next_event)(self.display, &mut event) };
                    let Some((evtype, code)) = self.raw_key(&mut event) else {
                        continue;
                    };
                    let key = self.key(code);
                    if evtype == XI_RAW_KEY_RELEASE {
                        held_modifiers.retain(|c| *c != code);
                        tracker.key_up(key);
                        continue;
                    }
                    if key == Key::Modifier && !held_modifiers.contains(&code) {
                        held_modifiers.push(code);
                    }
                    let modifiers = self.modifiers(&held_modifiers);
                    if let (Some(hotkey), _) = tracker.key_down(key, modifiers, Instant::now()) {
                        callback(hotkey);
                    }
                }
                if unsafe { poll(fds.as_mut_ptr(), fds.len() as c_ulong, -1) } < 0 {
                    if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return;
                }
                // Anything on the stop socket, or an error on the X socket, ends the loop.
                if fds[1].revents != 0 || fds[0].revents & !POLLIN != 0 {
                    return;
                }
            }
        }

        /// Extracts `(evtype, keycode)` from an XInput 2 raw key event.
        fn raw_key(&self, event: &mut XEvent) -> Option<(c_int, c_int)> {
            unsafe {
                if event.kind != GENERIC_EVENT || event.cookie.extension != self.xi_opcode {
                    return None;
                }
                let cookie: &mut GenericEventCookie = &mut event.cookie;
                if (self.x.event_data)(self.display, cookie) == 0 {
                    return None;
                }
                let key = matches!(cookie.evtype, XI_RAW_KEY_PRESS | XI_RAW_KEY_RELEASE)
                    .then(|| (cookie.evtype, (*(cookie.data as *const XiRawEvent)).detail));
                (self.x.free_event_data)(self.display, cookie);
                key
            }
        }
    }

    #[derive(Debug)]
    pub(super) struct Worker {
        stop: UnixStream,
        thread: JoinHandle<()>,
    }

    impl HotkeyListener for LinuxHotkeyListener {
        fn start(&self, callback: HotkeyCallback) -> PlatformResult<()> {
            let mut worker = self.worker.lock().unwrap();
            if worker.is_some() {
                return Err(PlatformError::InvalidInput(
                    "Linux hotkey listener is already running".into(),
                ));
            }
            let (stop, stop_rx) = UnixStream::pair()?;
            let callback: Arc<dyn Fn(HotkeyEvent) + Send + Sync> = Arc::from(callback);
            let running = Arc::clone(&self.running);
            let (ready_tx, ready_rx) = mpsc::channel();
            let thread = std::thread::Builder::new()
                .name("cue-linux-hotkeys".into())
                .spawn(move || match Session::open() {
                    Ok(session) => {
                        running.store(true, Ordering::SeqCst);
                        let _ = ready_tx.send(Ok(()));
                        session.run(&stop_rx, &*callback);
                        running.store(false, Ordering::SeqCst);
                    }
                    Err(reason) => {
                        let _ = ready_tx.send(Err(reason));
                    }
                })?;
            match ready_rx.recv() {
                Ok(Ok(())) => {
                    *worker = Some(Worker { stop, thread });
                    Ok(())
                }
                Ok(Err(reason)) => {
                    let _ = thread.join();
                    Err(PlatformError::Backend(reason))
                }
                Err(_) => Err(PlatformError::Backend(
                    "Linux hotkey thread exited during startup".into(),
                )),
            }
        }

        fn stop(&self) -> PlatformResult<()> {
            let worker = self.worker.lock().unwrap().take();
            if let Some(Worker { mut stop, thread }) = worker {
                let _ = stop.write_all(b"q");
                // A callback may stop its own listener; that thread cannot join itself.
                if thread.thread().id() != std::thread::current().id() {
                    let _ = thread.join();
                }
            }
            self.running.store(false, Ordering::SeqCst);
            Ok(())
        }

        fn is_running(&self) -> bool {
            self.running.load(Ordering::SeqCst)
        }
    }

    impl Drop for LinuxHotkeyListener {
        fn drop(&mut self) {
            let _ = self.stop();
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_hotkeys {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    use super::{DoubleTapDetector, HotkeyCallback, HotkeyEvent, HotkeyListener};
    use crate::{PlatformError, PlatformResult};

    type CFMachPortRef = *mut c_void;
    type CFRunLoopRef = *mut c_void;
    type CFRunLoopSourceRef = *mut c_void;
    type CFStringRef = *const c_void;
    type CGEventTapProxy = *mut c_void;
    type CGEventRef = *mut c_void;
    type CGEventType = u32;
    type CGEventFlags = u64;
    type CGEventMask = u64;
    type CGEventField = u32;

    const K_CG_SESSION_EVENT_TAP: u32 = 1;
    const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
    const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 1;

    const K_CG_EVENT_KEY_DOWN: CGEventType = 10;
    const K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT: CGEventType = 0xFFFF_FFFE;
    const K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT: CGEventType = 0xFFFF_FFFF;
    const K_CG_KEYBOARD_EVENT_KEYCODE: CGEventField = 9;

    type CGEventTapCallBack = unsafe extern "C" fn(
        proxy: CGEventTapProxy,
        event_type: CGEventType,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef;

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventTapCreate(
            tap: u32,
            place: u32,
            options: u32,
            events_of_interest: CGEventMask,
            callback: CGEventTapCallBack,
            user_info: *mut c_void,
        ) -> CFMachPortRef;
        fn CGEventTapEnable(tap: CFMachPortRef, enable: bool);
        fn CGEventGetIntegerValueField(event: CGEventRef, field: CGEventField) -> i64;
        fn CGEventGetFlags(event: CGEventRef) -> CGEventFlags;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFRunLoopCommonModes: CFStringRef;
        fn CFMachPortCreateRunLoopSource(
            allocator: *const c_void,
            port: CFMachPortRef,
            order: isize,
        ) -> CFRunLoopSourceRef;
        fn CFRunLoopGetCurrent() -> CFRunLoopRef;
        fn CFRunLoopAddSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFStringRef);
        fn CFRunLoopRemoveSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFStringRef);
        fn CFRunLoopRun();
        fn CFRunLoopStop(rl: CFRunLoopRef);
        fn CFRelease(cf: *const c_void);
    }

    struct TapContext {
        tap: AtomicPtr<c_void>,
        detector: Mutex<DoubleTapDetector>,
        callback: Arc<dyn Fn(HotkeyEvent) + Send + Sync>,
    }

    unsafe extern "C" fn event_tap_callback(
        _proxy: CGEventTapProxy,
        event_type: CGEventType,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef {
        if user_info.is_null() {
            return event;
        }
        let ctx = unsafe { &*(user_info as *const TapContext) };

        if event_type == K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT
            || event_type == K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT
        {
            let tap = ctx.tap.load(Ordering::Acquire);
            if !tap.is_null() {
                unsafe {
                    CGEventTapEnable(tap, true);
                }
            }
            return event;
        }

        if event_type == K_CG_EVENT_KEY_DOWN && !event.is_null() {
            let keycode =
                unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) } as u16;
            let flags = unsafe { CGEventGetFlags(event) };
            let maybe_event = {
                if let Ok(mut det) = ctx.detector.lock() {
                    det.on_macos_key_down(keycode, flags, Instant::now())
                } else {
                    None
                }
            };
            if let Some(hotkey_event) = maybe_event {
                (ctx.callback)(hotkey_event);
            }
        }

        event
    }

    struct RunningHandle {
        run_loop: Arc<AtomicPtr<c_void>>,
        stop_pair: Arc<(Mutex<bool>, Condvar)>,
        thread: Option<JoinHandle<()>>,
    }

    /// Native macOS global hotkey listener using a `CGEventTap` on a dedicated `CFRunLoop`
    /// thread. Startup returns an error when the tap cannot be created; check Accessibility
    /// and Input Monitoring permissions.
    pub struct MacOsHotkeyListener {
        window: Duration,
        running: Arc<AtomicBool>,
        event_tap_active: Arc<AtomicBool>,
        handle: Mutex<Option<RunningHandle>>,
        #[cfg(test)]
        force_tap_failure: bool,
    }

    impl Default for MacOsHotkeyListener {
        fn default() -> Self {
            Self::new()
        }
    }

    impl std::fmt::Debug for MacOsHotkeyListener {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MacOsHotkeyListener")
                .field("window", &self.window)
                .field("running", &self.running.load(Ordering::Relaxed))
                .field(
                    "event_tap_active",
                    &self.event_tap_active.load(Ordering::Relaxed),
                )
                .finish()
        }
    }

    impl MacOsHotkeyListener {
        pub fn new() -> Self {
            Self::with_window(super::DEFAULT_DOUBLE_TAP_WINDOW)
        }

        pub fn with_window(window: Duration) -> Self {
            Self {
                window,
                running: Arc::new(AtomicBool::new(false)),
                event_tap_active: Arc::new(AtomicBool::new(false)),
                handle: Mutex::new(None),
                #[cfg(test)]
                force_tap_failure: false,
            }
        }

        /// Returns `true` if the native `CGEventTap` is currently attached and receiving events
        /// after successful startup.
        pub fn is_event_tap_active(&self) -> bool {
            self.event_tap_active.load(Ordering::Acquire)
        }
    }

    impl HotkeyListener for MacOsHotkeyListener {
        fn start(&self, callback: HotkeyCallback) -> PlatformResult<()> {
            let mut slot = self.handle.lock().unwrap();
            if slot.is_some() {
                return Err(PlatformError::InvalidInput(
                    "macOS hotkey listener is already running".into(),
                ));
            }

            let running = Arc::clone(&self.running);
            let event_tap_active = Arc::clone(&self.event_tap_active);
            let run_loop = Arc::new(AtomicPtr::new(std::ptr::null_mut()));
            let stop_pair = Arc::new((Mutex::new(false), Condvar::new()));
            let ready_pair = Arc::new((Mutex::new(false), Condvar::new()));

            let run_loop_bg = Arc::clone(&run_loop);
            let stop_pair_bg = Arc::clone(&stop_pair);
            let ready_pair_bg = Arc::clone(&ready_pair);
            let window = self.window;
            #[cfg(test)]
            let force_tap_failure = self.force_tap_failure;
            #[cfg(not(test))]
            let force_tap_failure = false;
            let callback_arc: Arc<dyn Fn(HotkeyEvent) + Send + Sync> = Arc::from(callback);

            running.store(true, Ordering::Release);

            let thread = std::thread::Builder::new()
                .name("cue-macos-hotkeys".to_string())
                .spawn(move || {
                    let ctx_ptr = Box::into_raw(Box::new(TapContext {
                        tap: AtomicPtr::new(std::ptr::null_mut()),
                        detector: Mutex::new(DoubleTapDetector::with_window(window)),
                        callback: callback_arc,
                    }));

                    let mask: CGEventMask = 1u64 << K_CG_EVENT_KEY_DOWN;
                    let tap = if force_tap_failure {
                        std::ptr::null_mut()
                    } else {
                        unsafe {
                            CGEventTapCreate(
                                K_CG_SESSION_EVENT_TAP,
                                K_CG_HEAD_INSERT_EVENT_TAP,
                                K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                                mask,
                                event_tap_callback,
                                ctx_ptr as *mut c_void,
                            )
                        }
                    };

                    if !tap.is_null() {
                        unsafe {
                            (*ctx_ptr).tap.store(tap, Ordering::Release);
                            let source = CFMachPortCreateRunLoopSource(std::ptr::null(), tap, 0);
                            if !source.is_null() {
                                let rl = CFRunLoopGetCurrent();
                                run_loop_bg.store(rl, Ordering::Release);
                                CFRunLoopAddSource(rl, source, kCFRunLoopCommonModes);
                                CGEventTapEnable(tap, true);
                                event_tap_active.store(true, Ordering::Release);

                                // Signal `start()` that initialization finished.
                                {
                                    let (lock, cvar) = &*ready_pair_bg;
                                    let mut ready = lock.lock().unwrap();
                                    *ready = true;
                                    cvar.notify_all();
                                }

                                // Only enter the run loop if `stop()` hasn't already fired.
                                if !*stop_pair_bg.0.lock().unwrap() {
                                    CFRunLoopRun();
                                }

                                event_tap_active.store(false, Ordering::Release);
                                run_loop_bg.store(std::ptr::null_mut(), Ordering::Release);
                                CGEventTapEnable(tap, false);
                                CFRunLoopRemoveSource(rl, source, kCFRunLoopCommonModes);
                                CFRelease(source as *const c_void);
                                CFRelease(tap as *const c_void);
                                drop(Box::from_raw(ctx_ptr));
                                running.store(false, Ordering::Release);
                                return;
                            }
                            CFRelease(tap as *const c_void);
                        }
                    }

                    // Failure can indicate missing permissions or another OS setup error.
                    unsafe {
                        drop(Box::from_raw(ctx_ptr));
                    }
                    event_tap_active.store(false, Ordering::Release);
                    running.store(false, Ordering::Release);
                    let (lock, cvar) = &*ready_pair_bg;
                    *lock.lock().unwrap() = true;
                    cvar.notify_all();
                })
                .map_err(|e| {
                    self.running.store(false, Ordering::Release);
                    PlatformError::Io(e)
                })?;

            // Wait for the worker thread to report whether tap setup succeeded.
            {
                let (lock, cvar) = &*ready_pair;
                let mut ready = lock.lock().unwrap();
                while !*ready {
                    ready = cvar.wait(ready).unwrap();
                }
            }

            if !self.event_tap_active.load(Ordering::Acquire) {
                let _ = thread.join();
                return Err(PlatformError::Backend("Unable to create macOS event tap; check Accessibility and Input Monitoring permissions".into()));
            }

            *slot = Some(RunningHandle {
                run_loop,
                stop_pair,
                thread: Some(thread),
            });
            Ok(())
        }

        fn stop(&self) -> PlatformResult<()> {
            let mut handle = self.handle.lock().unwrap().take();
            if let Some(ref mut running_handle) = handle {
                {
                    let (lock, cvar) = &*running_handle.stop_pair;
                    let mut stopped = lock.lock().unwrap();
                    *stopped = true;
                    cvar.notify_all();
                }
                let rl = running_handle.run_loop.load(Ordering::Acquire);
                if !rl.is_null() {
                    unsafe {
                        CFRunLoopStop(rl);
                    }
                }
                if let Some(thread) = running_handle.thread.take() {
                    let _ = thread.join();
                }
            }
            self.event_tap_active.store(false, Ordering::Release);
            self.running.store(false, Ordering::Release);
            Ok(())
        }

        fn is_running(&self) -> bool {
            self.running.load(Ordering::Acquire)
        }
    }

    impl Drop for MacOsHotkeyListener {
        fn drop(&mut self) {
            let _ = self.stop();
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn failed_tap_reports_error_and_can_retry() {
            let mut listener = MacOsHotkeyListener::new();
            listener.force_tap_failure = true;
            for _ in 0..2 {
                let error = listener.start(Box::new(|_| {})).unwrap_err();
                assert!(error.to_string().contains("Input Monitoring"));
                assert!(!listener.is_running());
                assert!(!listener.is_event_tap_active());
                assert!(listener.stop().is_ok());
            }
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_hotkeys::MacOsHotkeyListener;

/// Instantiates the default [`HotkeyListener`] for the current target OS.
pub fn default_hotkey_listener() -> Box<dyn HotkeyListener> {
    #[cfg(target_os = "macos")]
    {
        Box::new(MacOsHotkeyListener::new())
    }
    #[cfg(target_os = "windows")]
    {
        Box::new(WindowsHotkeyListener::new())
    }
    #[cfg(target_os = "linux")]
    {
        Box::new(LinuxHotkeyListener::new())
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        Box::new(MockHotkeyListener::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_escape_within_400ms_triggers_emergency_stop() {
        let mut det = DoubleTapDetector::new();
        let t0 = Instant::now();

        assert_eq!(det.on_escape(t0), None);
        assert_eq!(
            det.on_escape(t0 + Duration::from_millis(250)),
            Some(HotkeyEvent::EmergencyStop)
        );

        // Third tap immediately after must start a fresh pair, not re-trigger.
        assert_eq!(det.on_escape(t0 + Duration::from_millis(300)), None);
        assert_eq!(
            det.on_escape(t0 + Duration::from_millis(500)),
            Some(HotkeyEvent::EmergencyStop)
        );
    }

    #[test]
    fn double_escape_boundary_at_exact_400ms_and_over_400ms() {
        let mut det = DoubleTapDetector::new();
        let t0 = Instant::now();

        // Exactly at 400ms counts as a double-tap.
        assert_eq!(det.on_escape(t0), None);
        assert_eq!(
            det.on_escape(t0 + Duration::from_millis(400)),
            Some(HotkeyEvent::EmergencyStop)
        );

        // 401ms expires the first tap and treats the second tap as a new first tap.
        let t1 = t0 + Duration::from_secs(2);
        assert_eq!(det.on_escape(t1), None);
        assert_eq!(det.on_escape(t1 + Duration::from_millis(401)), None);
        // Tapping again 200ms after the second tap DOES trigger.
        assert_eq!(
            det.on_escape(t1 + Duration::from_millis(601)),
            Some(HotkeyEvent::EmergencyStop)
        );
    }

    #[test]
    fn option_space_single_vs_double_tap_triggers_toggle_listen_and_type_mode() {
        let mut det = DoubleTapDetector::new();
        let t0 = Instant::now();

        assert_eq!(det.on_option_space(t0), HotkeyEvent::ToggleListen);
        assert_eq!(
            det.on_option_space(t0 + Duration::from_millis(220)),
            HotkeyEvent::TypeMode
        );

        // Next tap starts fresh as ToggleListen even if quick.
        assert_eq!(
            det.on_option_space(t0 + Duration::from_millis(350)),
            HotkeyEvent::ToggleListen
        );

        // Tap after >400ms is again ToggleListen.
        assert_eq!(
            det.on_option_space(t0 + Duration::from_millis(900)),
            HotkeyEvent::ToggleListen
        );
    }

    #[test]
    fn interleaved_keys_cancel_pending_double_tap() {
        let mut det = DoubleTapDetector::new();
        let t0 = Instant::now();

        assert_eq!(det.on_escape(t0), None);
        det.on_other_key();
        assert_eq!(det.on_escape(t0 + Duration::from_millis(100)), None);

        // Option+Space clears pending Escape and vice versa.
        assert_eq!(
            det.on_option_space(t0 + Duration::from_millis(150)),
            HotkeyEvent::ToggleListen
        );
        assert_eq!(det.on_escape(t0 + Duration::from_millis(200)), None);
        assert_eq!(
            det.on_option_space(t0 + Duration::from_millis(250)),
            HotkeyEvent::ToggleListen
        );
    }

    #[test]
    fn macos_raw_key_down_translation_handles_modifiers_and_keys() {
        let mut det = DoubleTapDetector::new();
        let t0 = Instant::now();
        const KEY_SPACE: u16 = 0x31;
        const KEY_ESC: u16 = 0x35;
        const MASK_ALT: u64 = 0x0008_0000;
        const MASK_CMD: u64 = 0x0010_0000;

        // Plain Space does not trigger Option+Space.
        assert_eq!(det.on_macos_key_down(KEY_SPACE, 0, t0), None);
        // Cmd+Option+Space does not trigger Option+Space.
        assert_eq!(
            det.on_macos_key_down(KEY_SPACE, MASK_ALT | MASK_CMD, t0),
            None
        );
        // Option+Space twice -> ToggleListen, then TypeMode.
        assert_eq!(
            det.on_macos_key_down(KEY_SPACE, MASK_ALT, t0),
            Some(HotkeyEvent::ToggleListen)
        );
        assert_eq!(
            det.on_macos_key_down(KEY_SPACE, MASK_ALT, t0 + Duration::from_millis(180)),
            Some(HotkeyEvent::TypeMode)
        );

        // Cmd+Esc does not trigger EmergencyStop.
        assert_eq!(
            det.on_macos_key_down(KEY_ESC, MASK_CMD, t0 + Duration::from_secs(1)),
            None
        );
        // Plain Esc twice -> EmergencyStop.
        assert_eq!(
            det.on_macos_key_down(KEY_ESC, 0, t0 + Duration::from_secs(2)),
            None
        );
        assert_eq!(
            det.on_macos_key_down(KEY_ESC, 0, t0 + Duration::from_millis(2200)),
            Some(HotkeyEvent::EmergencyStop)
        );
    }

    #[test]
    fn mock_hotkey_listener_lifecycle_and_dispatch() {
        let listener = MockHotkeyListener::new();
        assert!(!listener.is_running());

        let received = Arc::new(Mutex::new(Vec::new()));
        let rx = Arc::clone(&received);
        listener
            .start(Box::new(move |ev| {
                rx.lock().unwrap().push(ev);
            }))
            .unwrap();
        assert!(listener.is_running());

        let t0 = Instant::now();
        assert_eq!(
            listener.press_option_space(t0),
            Some(HotkeyEvent::ToggleListen)
        );
        assert_eq!(
            listener.press_option_space(t0 + Duration::from_millis(150)),
            Some(HotkeyEvent::TypeMode)
        );
        assert_eq!(listener.press_escape(t0 + Duration::from_secs(1)), None);
        assert_eq!(
            listener.press_escape(t0 + Duration::from_millis(1200)),
            Some(HotkeyEvent::EmergencyStop)
        );

        let expected = vec![
            HotkeyEvent::ToggleListen,
            HotkeyEvent::TypeMode,
            HotkeyEvent::EmergencyStop,
        ];
        assert_eq!(*received.lock().unwrap(), expected);
        assert_eq!(listener.emitted_events(), expected);

        listener.stop().unwrap();
        assert!(!listener.is_running());

        // Events emitted after stop are ignored.
        listener.emit(HotkeyEvent::ToggleListen);
        assert_eq!(listener.emitted_events().len(), 3);
    }

    const ALT: KeyModifiers = KeyModifiers {
        alt: true,
        ctrl: false,
        meta: false,
    };
    const NONE: KeyModifiers = KeyModifiers {
        alt: false,
        ctrl: false,
        meta: false,
    };

    #[test]
    fn modifier_keys_do_not_cancel_a_double_tap() {
        let mut det = DoubleTapDetector::new();
        let t0 = Instant::now();
        assert_eq!(
            det.on_key_down(Key::Space, ALT, t0),
            Some(HotkeyEvent::ToggleListen)
        );
        // Releasing and pressing Alt again between taps arrives as a key-down on Windows/Linux.
        assert_eq!(det.on_key_down(Key::Modifier, ALT, t0), None);
        assert_eq!(
            det.on_key_down(Key::Space, ALT, t0 + Duration::from_millis(100)),
            Some(HotkeyEvent::TypeMode)
        );
    }

    #[test]
    fn key_tracker_ignores_auto_repeat_and_swallows_only_alt_space() {
        let mut tracker = KeyTracker::default();
        let t0 = Instant::now();

        assert_eq!(
            tracker.key_down(Key::Space, ALT, t0),
            (Some(HotkeyEvent::ToggleListen), true)
        );
        assert_eq!(tracker.key_down(Key::Space, ALT, t0), (None, true));
        assert!(tracker.key_up(Key::Space));
        assert_eq!(
            tracker.key_down(Key::Space, ALT, t0 + Duration::from_millis(100)),
            (Some(HotkeyEvent::TypeMode), true)
        );
        assert!(tracker.key_up(Key::Space));

        assert_eq!(tracker.key_down(Key::Space, NONE, t0), (None, false));
        assert!(!tracker.key_up(Key::Space));

        assert_eq!(tracker.key_down(Key::Escape, NONE, t0), (None, false));
        assert_eq!(tracker.key_down(Key::Escape, NONE, t0), (None, false));
        assert!(!tracker.key_up(Key::Escape));
        assert_eq!(
            tracker.key_down(Key::Escape, NONE, t0 + Duration::from_millis(100)),
            (Some(HotkeyEvent::EmergencyStop), false)
        );
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn windows_listener_is_unavailable_off_windows() {
        let listener = WindowsHotkeyListener::new();
        assert!(matches!(
            listener.start(Box::new(|_| {})),
            Err(PlatformError::NotImplemented { os: "windows", .. })
        ));
        assert!(!listener.is_running());
        assert!(listener.stop().is_ok());
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn linux_listener_is_unavailable_off_linux() {
        let listener = LinuxHotkeyListener::new();
        assert!(matches!(
            listener.start(Box::new(|_| {})),
            Err(PlatformError::NotImplemented { os: "linux", .. })
        ));
        assert!(!listener.is_running());
        assert!(listener.stop().is_ok());
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[test]
    fn native_listener_lifecycle() {
        let listener = default_hotkey_listener();
        // Headless runners may have no display or desktop to attach to.
        if listener.start(Box::new(|_| {})).is_err() {
            assert!(!listener.is_running());
            assert!(listener.stop().is_ok());
            return;
        }
        assert!(listener.is_running());
        assert!(listener.start(Box::new(|_| {})).is_err());
        listener.stop().unwrap();
        assert!(!listener.is_running());
        listener.stop().unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_hotkey_listener_starts_and_stops_cleanly() {
        let listener = MacOsHotkeyListener::new();
        assert!(!listener.is_running());
        if let Err(err) = listener.start(Box::new(|_| {})) {
            assert!(err.to_string().contains("event tap"));
            assert!(!listener.is_running());
            assert!(!listener.is_event_tap_active());
            assert!(listener.stop().is_ok());
            return;
        }
        assert!(listener.is_running());
        // Starting twice returns an error instead of leaking a second thread.
        assert!(listener.start(Box::new(|_| {})).is_err());
        listener.stop().unwrap();
        assert!(!listener.is_running());
        // Idempotent stop.
        listener.stop().unwrap();
    }
}
