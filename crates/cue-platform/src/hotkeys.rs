//! Global hotkey listener trait, double-tap state machine, and platform backends.
//!
//! Supports Aere Cue's core global shortcuts:
//! - `Option+Space` -> [`HotkeyEvent::ToggleListen`]
//! - Double `Option+Space` (within 400ms) -> [`HotkeyEvent::TypeMode`]
//! - Double `Esc` (within 400ms) -> [`HotkeyEvent::EmergencyStop`]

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

        let has_cmd = (flags & MASK_COMMAND) != 0;
        let has_ctrl = (flags & MASK_CONTROL) != 0;
        let has_alt = (flags & MASK_ALTERNATE) != 0;

        if keycode == KEYCODE_ESCAPE && !has_cmd && !has_ctrl && !has_alt {
            return self.on_escape(now);
        }
        if keycode == KEYCODE_SPACE && has_alt && !has_cmd && !has_ctrl {
            return Some(self.on_option_space(now));
        }

        self.on_other_key();
        None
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

/// Windows global hotkey listener stub (planned: `RegisterHotKey` / `WH_KEYBOARD_LL`).
#[derive(Debug, Default)]
pub struct WindowsHotkeyListener {
    running: std::sync::atomic::AtomicBool,
}

impl WindowsHotkeyListener {
    pub fn new() -> Self {
        Self::default()
    }
}

impl HotkeyListener for WindowsHotkeyListener {
    fn start(&self, _callback: HotkeyCallback) -> PlatformResult<()> {
        Err(PlatformError::NotImplemented {
            os: "windows",
            capability: "global_hotkeys",
        })
    }

    fn stop(&self) -> PlatformResult<()> {
        self.running
            .store(false, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.running.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// Linux global hotkey listener stub (planned: X11 `XGrabKey` / Wayland GlobalShortcuts portal).
#[derive(Debug, Default)]
pub struct LinuxHotkeyListener {
    running: std::sync::atomic::AtomicBool,
}

impl LinuxHotkeyListener {
    pub fn new() -> Self {
        Self::default()
    }
}

impl HotkeyListener for LinuxHotkeyListener {
    fn start(&self, _callback: HotkeyCallback) -> PlatformResult<()> {
        Err(PlatformError::NotImplemented {
            os: "linux",
            capability: "global_hotkeys",
        })
    }

    fn stop(&self) -> PlatformResult<()> {
        self.running
            .store(false, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.running.load(std::sync::atomic::Ordering::SeqCst)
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

    #[test]
    fn windows_and_linux_hotkey_stubs_report_not_implemented() {
        let win = WindowsHotkeyListener::new();
        assert!(!win.is_running());
        assert!(matches!(
            win.start(Box::new(|_| {})),
            Err(PlatformError::NotImplemented { os: "windows", .. })
        ));
        assert!(win.stop().is_ok());

        let lin = LinuxHotkeyListener::new();
        assert!(!lin.is_running());
        assert!(matches!(
            lin.start(Box::new(|_| {})),
            Err(PlatformError::NotImplemented { os: "linux", .. })
        ));
        assert!(lin.stop().is_ok());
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
