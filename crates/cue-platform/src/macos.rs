//! macOS platform backend using native CoreGraphics / ApplicationServices FFI
//! plus `screencapture`, `osascript`, and `security` (Keychain) helpers.

use std::ffi::c_void;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use cue_core::CuePose;

use crate::{
    AccessibilityProvider, AppInfo, AxNode, AxSnapshot, DisplayBounds, InputInjector, MouseButton,
    OverlayHints, OverlayPlacement, PlatformBackend, PlatformError, PlatformResult, PngFrame,
    RectF, ScreenCapture, SecretStore, SystemTray, WindowOverlay, compute_overlay_placement,
    parse_key_chord, parse_png_dimensions,
};

/// Default macOS Keychain service name for Aere Cue secrets.
pub const KEYCHAIN_SERVICE: &str = "com.aere.cue";

static CAPTURE_COUNTER: AtomicU64 = AtomicU64::new(1);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CGPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CGSize {
    width: f64,
    height: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

type CGDirectDisplayID = u32;
type CGEventRef = *mut c_void;
type CGEventSourceRef = *const c_void;
type CGEventType = u32;
type CGMouseButton = u32;
type CGEventTapLocation = u32;
type CGEventField = u32;
type CGEventFlags = u64;
type CGScrollEventUnit = u32;
type CGKeyCode = u16;

const K_CG_EVENT_LEFT_MOUSE_DOWN: CGEventType = 1;
const K_CG_EVENT_LEFT_MOUSE_UP: CGEventType = 2;
const K_CG_EVENT_RIGHT_MOUSE_DOWN: CGEventType = 3;
const K_CG_EVENT_RIGHT_MOUSE_UP: CGEventType = 4;
const K_CG_EVENT_MOUSE_MOVED: CGEventType = 5;
const K_CG_EVENT_OTHER_MOUSE_DOWN: CGEventType = 25;
const K_CG_EVENT_OTHER_MOUSE_UP: CGEventType = 26;

const K_CG_MOUSE_BUTTON_LEFT: CGMouseButton = 0;
const K_CG_MOUSE_BUTTON_RIGHT: CGMouseButton = 1;
const K_CG_MOUSE_BUTTON_CENTER: CGMouseButton = 2;

const K_CG_HID_EVENT_TAP: CGEventTapLocation = 0;
const K_CG_MOUSE_EVENT_CLICK_STATE: CGEventField = 1;
const K_CG_SCROLL_EVENT_UNIT_LINE: CGScrollEventUnit = 1;

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXIsProcessTrusted() -> bool;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGMainDisplayID() -> CGDirectDisplayID;
    fn CGDisplayBounds(display: CGDirectDisplayID) -> CGRect;
    fn CGDisplayPixelsWide(display: CGDirectDisplayID) -> usize;
    fn CGDisplayPixelsHigh(display: CGDirectDisplayID) -> usize;

    fn CGEventCreateMouseEvent(
        source: CGEventSourceRef,
        mouse_type: CGEventType,
        mouse_cursor_position: CGPoint,
        mouse_button: CGMouseButton,
    ) -> CGEventRef;
    fn CGEventCreateKeyboardEvent(
        source: CGEventSourceRef,
        virtual_key: CGKeyCode,
        key_down: bool,
    ) -> CGEventRef;
    fn CGEventCreateScrollWheelEvent2(
        source: CGEventSourceRef,
        units: CGScrollEventUnit,
        wheel_count: u32,
        wheel1: i32,
        wheel2: i32,
        wheel3: i32,
    ) -> CGEventRef;
    fn CGEventSetIntegerValueField(event: CGEventRef, field: CGEventField, value: i64);
    fn CGEventSetFlags(event: CGEventRef, flags: CGEventFlags);
    fn CGEventKeyboardSetUnicodeString(
        event: CGEventRef,
        string_length: usize,
        unicode_string: *const u16,
    );
    fn CGEventPost(tap: CGEventTapLocation, event: CGEventRef);
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(cf: *const c_void);
}

#[derive(Debug)]
struct MacState {
    pose: CuePose,
    tooltip: String,
    overlay_hints: OverlayHints,
}

impl Default for MacState {
    fn default() -> Self {
        Self {
            pose: CuePose::Resting,
            tooltip: "Aere Cue".to_string(),
            overlay_hints: OverlayHints::default(),
        }
    }
}

/// Native macOS implementation of [`PlatformBackend`].
#[derive(Debug)]
pub struct MacOsPlatform {
    keychain_service: String,
    state: Mutex<MacState>,
}

impl Default for MacOsPlatform {
    fn default() -> Self {
        Self::new()
    }
}

impl MacOsPlatform {
    pub fn new() -> Self {
        Self::with_keychain_service(KEYCHAIN_SERVICE)
    }

    pub fn with_keychain_service(service: impl Into<String>) -> Self {
        Self {
            keychain_service: service.into(),
            state: Mutex::new(MacState::default()),
        }
    }

    fn ensure_accessibility(&self) -> PlatformResult<()> {
        if self.has_accessibility_permission() {
            Ok(())
        } else {
            Err(PlatformError::PermissionDenied(
                "macOS Accessibility permission is required (System Settings > Privacy & Security > Accessibility)".into(),
            ))
        }
    }

    fn run_osascript(script: &str) -> PlatformResult<String> {
        let output = Command::new("/usr/bin/osascript")
            .arg("-e")
            .arg(script)
            .output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(PlatformError::CommandFailed {
                command: "osascript".into(),
                details: stderr,
            });
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }

    fn post_mouse_event(
        event_type: CGEventType,
        point: CGPoint,
        button: CGMouseButton,
        click_state: Option<i64>,
    ) -> PlatformResult<()> {
        unsafe {
            let event = CGEventCreateMouseEvent(std::ptr::null(), event_type, point, button);
            if event.is_null() {
                return Err(PlatformError::Backend(
                    "CGEventCreateMouseEvent returned null".into(),
                ));
            }
            if let Some(count) = click_state {
                CGEventSetIntegerValueField(event, K_CG_MOUSE_EVENT_CLICK_STATE, count);
            }
            CGEventPost(K_CG_HID_EVENT_TAP, event);
            CFRelease(event as *const c_void);
        }
        Ok(())
    }

    fn mouse_event_pair(button: MouseButton) -> (CGEventType, CGEventType, CGMouseButton) {
        match button {
            MouseButton::Left => (
                K_CG_EVENT_LEFT_MOUSE_DOWN,
                K_CG_EVENT_LEFT_MOUSE_UP,
                K_CG_MOUSE_BUTTON_LEFT,
            ),
            MouseButton::Right => (
                K_CG_EVENT_RIGHT_MOUSE_DOWN,
                K_CG_EVENT_RIGHT_MOUSE_UP,
                K_CG_MOUSE_BUTTON_RIGHT,
            ),
            MouseButton::Middle => (
                K_CG_EVENT_OTHER_MOUSE_DOWN,
                K_CG_EVENT_OTHER_MOUSE_UP,
                K_CG_MOUSE_BUTTON_CENTER,
            ),
        }
    }
}

impl ScreenCapture for MacOsPlatform {
    fn capture_primary_png(&self) -> PlatformResult<PngFrame> {
        let seq = CAPTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_path: PathBuf =
            std::env::temp_dir().join(format!("aere-cue-capture-{}-{seq}.png", std::process::id()));

        let output = Command::new("/usr/sbin/screencapture")
            .args(["-x", "-m", "-t", "png"])
            .arg(&temp_path)
            .output()?;

        if !output.status.success() {
            let _ = std::fs::remove_file(&temp_path);
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(PlatformError::CommandFailed {
                command: "screencapture".into(),
                details: stderr,
            });
        }

        let png_bytes = std::fs::read(&temp_path)?;
        let _ = std::fs::remove_file(&temp_path);

        let display = self.display_bounds()?;
        let (width, height) = parse_png_dimensions(&png_bytes).unwrap_or((
            (display.bounds.width * display.scale_factor) as u32,
            (display.bounds.height * display.scale_factor) as u32,
        ));

        Ok(PngFrame {
            width,
            height,
            scale_factor: display.scale_factor,
            png_bytes,
        })
    }

    fn display_bounds(&self) -> PlatformResult<DisplayBounds> {
        unsafe {
            let display_id = CGMainDisplayID();
            let rect = CGDisplayBounds(display_id);
            let pixels_w = CGDisplayPixelsWide(display_id);
            let _pixels_h = CGDisplayPixelsHigh(display_id);

            let logical_w = rect.size.width as f32;
            let logical_h = rect.size.height as f32;
            let scale_factor = if logical_w > 0.0 && pixels_w > 0 {
                (pixels_w as f32 / logical_w).max(1.0)
            } else {
                1.0
            };

            Ok(DisplayBounds::new(
                RectF::new(
                    rect.origin.x as f32,
                    rect.origin.y as f32,
                    logical_w,
                    logical_h,
                ),
                scale_factor,
            ))
        }
    }
}

impl AccessibilityProvider for MacOsPlatform {
    fn frontmost_app(&self) -> PlatformResult<AppInfo> {
        let script = r#"
tell application "System Events"
    set fp to first application process whose frontmost is true
    set appName to name of fp
    set appBid to ""
    try
        set appBid to bundle identifier of fp
    end try
    set appPid to unix id of fp
    return appName & linefeed & appBid & linefeed & (appPid as text)
end tell
"#;
        let out = Self::run_osascript(script)?;
        let mut lines = out.lines();
        let name = lines.next().unwrap_or_default().trim().to_string();
        let bundle_id = lines
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "missing value")
            .map(ToString::to_string);
        let pid = lines.next().and_then(|s| s.trim().parse::<u32>().ok());

        if name.is_empty() {
            return Err(PlatformError::Backend(
                "could not determine frontmost macOS application".into(),
            ));
        }

        Ok(AppInfo {
            name,
            bundle_id,
            pid,
        })
    }

    fn focused_window_title(&self) -> PlatformResult<String> {
        self.ensure_accessibility()?;
        let script = r#"
tell application "System Events"
    set fp to first application process whose frontmost is true
    if (count of windows of fp) > 0 then
        return name of front window of fp
    else
        return ""
    end if
end tell
"#;
        Self::run_osascript(script)
    }

    fn focused_browser_url(&self) -> PlatformResult<Option<String>> {
        let app = self.frontmost_app()?;
        let lower = app.name.to_ascii_lowercase();
        let script = if lower == "safari" || lower == "safari technology preview" {
            format!(
                r#"tell application "{}" to if (count of windows) > 0 then return URL of current tab of front window"#,
                app.name
            )
        } else if matches!(
            lower.as_str(),
            "google chrome"
                | "google chrome canary"
                | "chromium"
                | "brave browser"
                | "microsoft edge"
                | "arc"
                | "vivaldi"
                | "opera"
                | "aere"
                | "aere browser"
        ) {
            format!(
                r#"tell application "{}" to if (count of windows) > 0 then return URL of active tab of front window"#,
                app.name
            )
        } else {
            return Ok(None);
        };

        match Self::run_osascript(&script) {
            Ok(url) if !url.is_empty() && url != "missing value" => Ok(Some(url)),
            _ => Ok(None),
        }
    }

    fn snapshot_tree(&self, max_depth: usize) -> PlatformResult<AxSnapshot> {
        self.ensure_accessibility()?;
        let app = self.frontmost_app()?;
        let window_title = self.focused_window_title().unwrap_or_default();
        let browser_url = self.focused_browser_url().ok().flatten();

        if max_depth == 0 {
            return Ok(AxSnapshot {
                app,
                window_title,
                browser_url,
                nodes: Vec::new(),
            });
        }

        let script = r#"
tell application "System Events"
    set fp to first application process whose frontmost is true
    if (count of windows of fp) is 0 then return ""
    set w to front window of fp
    set outLines to {}
    set elems to UI elements of w
    set maxCount to 40
    if (count of elems) < maxCount then set maxCount to (count of elems)
    repeat with i from 1 to maxCount
        set el to item i of elems
        set r to ""
        set t to ""
        set px to 0
        set py to 0
        set sx to 0
        set sy to 0
        try
            set r to role of el as text
        end try
        try
            set t to title of el as text
        end try
        if t is "" or t is "missing value" then
            try
                set t to description of el as text
            end try
        end if
        try
            set p to position of el
            set px to item 1 of p
            set py to item 2 of p
        end try
        try
            set s to size of el
            set sx to item 1 of s
            set sy to item 2 of s
        end try
        set end of outLines to (r & tab & t & tab & px & tab & py & tab & sx & tab & sy)
    end repeat
    set AppleScript's text item delimiters to linefeed
    return outLines as text
end tell
"#;

        let mut nodes = Vec::new();
        if let Ok(raw) = Self::run_osascript(script) {
            for line in raw.lines() {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() >= 6 {
                    let role = cols[0].trim().to_string();
                    let title = cols[1].trim().to_string();
                    let x = cols[2].trim().parse::<f32>().unwrap_or(0.0);
                    let y = cols[3].trim().parse::<f32>().unwrap_or(0.0);
                    let w = cols[4].trim().parse::<f32>().unwrap_or(0.0);
                    let h = cols[5].trim().parse::<f32>().unwrap_or(0.0);
                    if !role.is_empty() {
                        nodes.push(AxNode {
                            role,
                            title: if title == "missing value" {
                                String::new()
                            } else {
                                title
                            },
                            value: None,
                            bounds: RectF::new(x, y, w, h),
                            enabled: true,
                            focused: false,
                            children: Vec::new(),
                        });
                    }
                }
            }
        }

        Ok(AxSnapshot {
            app,
            window_title,
            browser_url,
            nodes,
        })
    }

    fn has_accessibility_permission(&self) -> bool {
        unsafe { AXIsProcessTrusted() }
    }
}

impl InputInjector for MacOsPlatform {
    fn click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        let pt = CGPoint {
            x: x as f64,
            y: y as f64,
        };
        let (down_type, up_type, cg_button) = Self::mouse_event_pair(button);
        Self::post_mouse_event(down_type, pt, cg_button, Some(1))?;
        Self::post_mouse_event(up_type, pt, cg_button, Some(1))?;
        Ok(())
    }

    fn double_click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        let pt = CGPoint {
            x: x as f64,
            y: y as f64,
        };
        let (down_type, up_type, cg_button) = Self::mouse_event_pair(button);
        Self::post_mouse_event(down_type, pt, cg_button, Some(1))?;
        Self::post_mouse_event(up_type, pt, cg_button, Some(1))?;
        Self::post_mouse_event(down_type, pt, cg_button, Some(2))?;
        Self::post_mouse_event(up_type, pt, cg_button, Some(2))?;
        Ok(())
    }

    fn move_mouse(&self, x: f32, y: f32) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        let pt = CGPoint {
            x: x as f64,
            y: y as f64,
        };
        Self::post_mouse_event(K_CG_EVENT_MOUSE_MOVED, pt, K_CG_MOUSE_BUTTON_LEFT, None)
    }

    fn type_text(&self, text: &str) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        let utf16: Vec<u16> = text.encode_utf16().collect();
        // Post in small UTF-16 chunks (CGEventKeyboardSetUnicodeString supports up to 20 UniChars).
        for chunk in utf16.chunks(20) {
            unsafe {
                let down = CGEventCreateKeyboardEvent(std::ptr::null(), 0, true);
                let up = CGEventCreateKeyboardEvent(std::ptr::null(), 0, false);
                if down.is_null() || up.is_null() {
                    if !down.is_null() {
                        CFRelease(down as *const c_void);
                    }
                    if !up.is_null() {
                        CFRelease(up as *const c_void);
                    }
                    return Err(PlatformError::Backend(
                        "CGEventCreateKeyboardEvent returned null".into(),
                    ));
                }
                CGEventKeyboardSetUnicodeString(down, chunk.len(), chunk.as_ptr());
                CGEventKeyboardSetUnicodeString(up, chunk.len(), chunk.as_ptr());
                CGEventPost(K_CG_HID_EVENT_TAP, down);
                CGEventPost(K_CG_HID_EVENT_TAP, up);
                CFRelease(down as *const c_void);
                CFRelease(up as *const c_void);
            }
        }
        Ok(())
    }

    fn press_keys(&self, chord: &str) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        let parsed = parse_key_chord(chord)?;
        let keycode = parsed.macos_virtual_keycode().ok_or_else(|| {
            PlatformError::InvalidInput(format!("unsupported macOS key in chord '{chord}'"))
        })?;
        let flags = parsed.macos_event_flags();

        unsafe {
            let down = CGEventCreateKeyboardEvent(std::ptr::null(), keycode, true);
            let up = CGEventCreateKeyboardEvent(std::ptr::null(), keycode, false);
            if down.is_null() || up.is_null() {
                if !down.is_null() {
                    CFRelease(down as *const c_void);
                }
                if !up.is_null() {
                    CFRelease(up as *const c_void);
                }
                return Err(PlatformError::Backend(
                    "CGEventCreateKeyboardEvent returned null".into(),
                ));
            }
            if flags != 0 {
                CGEventSetFlags(down, flags);
                CGEventSetFlags(up, flags);
            }
            CGEventPost(K_CG_HID_EVENT_TAP, down);
            CGEventPost(K_CG_HID_EVENT_TAP, up);
            CFRelease(down as *const c_void);
            CFRelease(up as *const c_void);
        }
        Ok(())
    }

    fn scroll(&self, x: f32, y: f32, delta_x: i32, delta_y: i32) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        self.move_mouse(x, y)?;
        unsafe {
            let event = CGEventCreateScrollWheelEvent2(
                std::ptr::null(),
                K_CG_SCROLL_EVENT_UNIT_LINE,
                2,
                delta_y,
                delta_x,
                0,
            );
            if event.is_null() {
                return Err(PlatformError::Backend(
                    "CGEventCreateScrollWheelEvent2 returned null".into(),
                ));
            }
            CGEventPost(K_CG_HID_EVENT_TAP, event);
            CFRelease(event as *const c_void);
        }
        Ok(())
    }
}

impl SecretStore for MacOsPlatform {
    fn get_secret(&self, key: &str) -> PlatformResult<Option<String>> {
        if key.trim().is_empty() {
            return Err(PlatformError::InvalidInput(
                "secret key cannot be empty".into(),
            ));
        }
        let output = Command::new("/usr/bin/security")
            .args([
                "find-generic-password",
                "-s",
                &self.keychain_service,
                "-a",
                key,
                "-w",
            ])
            .output()?;

        if output.status.success() {
            let value = String::from_utf8_lossy(&output.stdout)
                .trim_end_matches(['\r', '\n'])
                .to_string();
            return Ok(Some(value));
        }

        // macOS `security` exits with code 44 (`errSecItemNotFound`) when key does not exist.
        if output.status.code() == Some(44) {
            return Ok(None);
        }

        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        Err(PlatformError::CommandFailed {
            command: "security find-generic-password".into(),
            details: stderr,
        })
    }

    fn set_secret(&self, key: &str, value: &str) -> PlatformResult<()> {
        if key.trim().is_empty() {
            return Err(PlatformError::InvalidInput(
                "secret key cannot be empty".into(),
            ));
        }
        let output = Command::new("/usr/bin/security")
            .args([
                "add-generic-password",
                "-U",
                "-s",
                &self.keychain_service,
                "-a",
                key,
                "-w",
                value,
            ])
            .output()?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(PlatformError::CommandFailed {
                command: "security add-generic-password".into(),
                details: stderr,
            });
        }
        Ok(())
    }

    fn delete_secret(&self, key: &str) -> PlatformResult<()> {
        if key.trim().is_empty() {
            return Err(PlatformError::InvalidInput(
                "secret key cannot be empty".into(),
            ));
        }
        let output = Command::new("/usr/bin/security")
            .args([
                "delete-generic-password",
                "-s",
                &self.keychain_service,
                "-a",
                key,
            ])
            .output()?;

        if output.status.success() || output.status.code() == Some(44) {
            return Ok(());
        }

        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        Err(PlatformError::CommandFailed {
            command: "security delete-generic-password".into(),
            details: stderr,
        })
    }
}

impl SystemTray for MacOsPlatform {
    fn set_pose(&self, pose: CuePose) -> PlatformResult<()> {
        self.state.lock().unwrap().pose = pose;
        Ok(())
    }

    fn set_tooltip(&self, text: &str) -> PlatformResult<()> {
        self.state.lock().unwrap().tooltip = text.to_string();
        Ok(())
    }

    fn current_pose(&self) -> CuePose {
        self.state.lock().unwrap().pose
    }
}

impl WindowOverlay for MacOsPlatform {
    fn apply_hints(&self, hints: OverlayHints) -> PlatformResult<()> {
        self.state.lock().unwrap().overlay_hints = hints;
        Ok(())
    }

    fn compute_placement(
        &self,
        panel_width: f32,
        panel_height: f32,
        hints: &OverlayHints,
    ) -> PlatformResult<OverlayPlacement> {
        let display = self.display_bounds()?;
        Ok(compute_overlay_placement(
            &display,
            panel_width,
            panel_height,
            hints,
        ))
    }
}

impl PlatformBackend for MacOsPlatform {
    fn os_name(&self) -> &'static str {
        "macos"
    }
}
