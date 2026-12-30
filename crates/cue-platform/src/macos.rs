//! macOS platform backend using native CoreGraphics / ApplicationServices FFI
//! plus `screencapture`, `osascript`, and `security` (Keychain) helpers.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_void};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use cue_core::CuePose;

use crate::{
    ACTIVE_WINDOW_CAPTURE_MAX_WIDTH, AccessibilityProvider, AppInfo, AxAction, AxNode, AxSnapshot,
    AxSnapshotCache, DEFAULT_AX_SNAPSHOT_CACHE_TTL, DEFAULT_CAPTURE_MAX_WIDTH, DisplayBounds,
    InputInjector, KeyChord, KeyCode, MouseButton, NotchGeometry, OverlayHints, OverlayPlacement,
    PlatformBackend, PlatformError, PlatformResult, PngFrame, RectF, ScreenCapture, SecretStore,
    SystemTray, TrayCommand, TrayState, WindowCandidate, WindowOverlay, appkit_point_to_top_left,
    browser_ax_unlock_attribute, compute_capture_scale_factor, compute_notch_geometry,
    compute_overlay_placement, compute_rect_scale_factor, format_tray_title, format_tray_tooltip,
    is_transparent_container_node, normalize_browser_url, parse_key_chord, parse_png_dimensions,
    select_active_window_crop_rect, tray_pose_label,
};

/// Default macOS Keychain service name for Aere Cue secrets.
pub const KEYCHAIN_SERVICE: &str = "com.aere.cue";

static CAPTURE_COUNTER: AtomicU64 = AtomicU64::new(1);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CGPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CGSize {
    width: f64,
    height: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CGRect {
    origin: CGPoint,
    size: CGSize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct NSEdgeInsets {
    top: f64,
    left: f64,
    bottom: f64,
    right: f64,
}

type CGDirectDisplayID = u32;
type CGWindowListOption = u32;
type CGWindowID = u32;
type CGEventRef = *mut c_void;
type CGEventSourceRef = *const c_void;
type CGEventType = u32;
type CGMouseButton = u32;
type CGEventTapLocation = u32;
type CGEventField = u32;
type CGEventFlags = u64;
type CGScrollEventUnit = u32;
type CGKeyCode = u16;

type CFTypeRef = *const c_void;
type CFTypeID = usize;
type CFIndex = isize;
type CFStringEncoding = u32;
type AXUIElementRef = *const c_void;
type AXValueRef = *const c_void;
type AXError = i32;
type AXValueType = u32;

const K_CF_STRING_ENCODING_UTF8: CFStringEncoding = 0x0800_0100;
const K_CF_NUMBER_SINT64_TYPE: i32 = 4;
const K_CF_NUMBER_DOUBLE_TYPE: i32 = 13;
const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: CGWindowListOption = 1 << 0;
const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: CGWindowListOption = 1 << 4;
const K_CG_NULL_WINDOW_ID: CGWindowID = 0;
const K_AX_ERROR_SUCCESS: AXError = 0;
/// `kAXErrorInvalidUIElement` (-25202): element is no longer valid / detached.
const K_AX_ERROR_INVALID_UI_ELEMENT: AXError = -25202;
/// `kAXErrorCannotComplete` (-25204): IPC messaging timeout or unresponsive target app.
const K_AX_ERROR_CANNOT_COMPLETE: AXError = -25204;
/// `kAXErrorAPIDisabled` (-25211): Accessibility API disabled for process.
const K_AX_ERROR_API_DISABLED: AXError = -25211;
const K_AX_VALUE_TYPE_CG_POINT: AXValueType = 1;
const K_AX_VALUE_TYPE_CG_SIZE: AXValueType = 2;

/// `CGEventFlags` shift mask (`kCGEventFlagMaskShift`).
const K_CG_EVENT_FLAG_MASK_SHIFT: u64 = 0x0002_0000;
/// `CGEventSourceStateID::kCGEventSourceStatePrivate` (-1): isolates synthetic keyboard events
/// from stale physical HID modifier flags.
const K_CG_EVENT_SOURCE_STATE_PRIVATE: i32 = -1;
/// `CGEventKeyboardSetUnicodeString` accepts at most 20 UTF-16 code units per event.
const MAX_UNICODE_CHUNK_UNITS: usize = 20;
/// Smaller UTF-16 chunk cap for terminal emulators so `NSTextInputClient` / PTY buffers never
/// drop or reorder bursts.
const TERMINAL_UNICODE_CHUNK_UNITS: usize = 8;
/// Bounded pause between the two clicks of a synthesized double-click.
const DOUBLE_CLICK_GAP: std::time::Duration = std::time::Duration::from_millis(12);
/// Upper bound on remembered unlocked browser PIDs before the cache is reset.
const MAX_UNLOCKED_BROWSER_PIDS: usize = 2048;

/// Hard caps on AX tree traversal so huge browser/Electron trees (e.g. Discord, Chrome)
/// never stall `observe()` snapshots.
const MAX_AX_DEPTH: usize = 16;
const MAX_RAW_AX_DEPTH: usize = 32;
const MAX_AX_NODES: usize = 250;
const MAX_AX_RAW_VISITS: usize = 800;
const MAX_AX_CHILDREN_PER_NODE: usize = 64;
/// Larger per-node child cap for table/outline/list containers so visible rows remain reachable
/// even when the list is scrolled far down (offscreen rows are pruned cheaply before descending).
const MAX_AX_TABLE_CHILDREN_PER_NODE: usize = 200;
const MAX_AX_VALUE_CHARS: usize = 512;
const AX_SNAPSHOT_TIME_BUDGET: Duration = Duration::from_millis(150);
const AX_BROWSER_URL_TIME_BUDGET: Duration = Duration::from_millis(25);
/// Per-element AX IPC messaging timeout (80ms instead of macOS's default 6s timeout).
/// Applied to every `AXUIElementRef` (windows, overlays, and children) so a busy browser or
/// Electron main thread can never stall `observe()` for seconds.
const AX_MESSAGING_TIMEOUT_SECS: f32 = 0.08;
/// Abort an AX walk early after this many consecutive IPC timeouts (`kAXErrorCannotComplete`)
/// while preserving all controls already collected.
const MAX_AX_CONSECUTIVE_TIMEOUTS: usize = 2;
/// Hard wall-clock timeout for AppleScript metadata fallbacks (`window_title`, `browser_url`)
/// so a busy browser Apple Event never blocks `observe()` for 1-2 seconds.
const OSASCRIPT_FALLBACK_TIMEOUT: Duration = Duration::from_millis(250);
/// Slack (logical points) around the focused window bounds when pruning offscreen list rows.
const AX_OFFSCREEN_ROW_MARGIN: f32 = 4.0;
/// Short strings are posted one character per event so apps that handle `keyDown:` per character
/// (e.g. Calculator) receive every keystroke; longer strings use paced UTF-16 chunks.
const SHORT_TEXT_PER_CHAR_LIMIT: usize = 64;
/// Short hold between synthetic `keyDown` and `keyUp` so WindowServer and `NSTextInputClient`
/// always observe distinct timestamps and never coalesce or drop events.
const KEY_DOWN_UP_GAP: Duration = Duration::from_millis(1);
/// Pacing between per-character events for short strings in standard apps.
const PER_CHAR_TYPE_GAP: Duration = Duration::from_millis(4);
/// Slightly wider per-character pacing for terminal emulators.
const TERMINAL_PER_CHAR_TYPE_GAP: Duration = Duration::from_millis(6);
/// Pacing between multi-character UTF-16 chunks for long strings in standard apps.
const CHUNK_TYPE_GAP: Duration = Duration::from_millis(8);
/// Pacing between UTF-16 chunks in terminal emulators.
const TERMINAL_CHUNK_TYPE_GAP: Duration = Duration::from_millis(10);
/// Pacing after synthesized Return key presses so shells and multiline editors flush the line.
const RETURN_KEY_GAP: Duration = Duration::from_millis(15);
/// Final settle after `type_text` so an immediate follow-up `press_keys("Return")` never races
/// ahead of the last posted characters in the HID event queue.
const POST_TYPE_SETTLE_GAP: Duration = Duration::from_millis(12);
/// Settle pause between focus click, `Cmd+A`, and typing in `AxAction::SetValue` fallback.
const SET_VALUE_FOCUS_SETTLE: Duration = Duration::from_millis(25);
/// Settle pause after `mouseMoved` before `mouseDown` on a click so hover states warm up.
const CLICK_HOVER_SETTLE: Duration = Duration::from_millis(12);
/// Hold duration between `mouseDown` and `mouseUp` on a click so web/app hit-testing registers it.
const CLICK_PRESS_HOLD: Duration = Duration::from_millis(22);
/// Settle pause after `mouseMoved` before `mouseDown` on drag/stroke.
const DRAG_HOVER_SETTLE: Duration = Duration::from_millis(15);
/// Grab hold duration after `mouseDown` before moving on drag/stroke.
const DRAG_GRAB_HOLD: Duration = Duration::from_millis(20);
/// Dwell duration at destination before `mouseUp` on drag/stroke.
const DRAG_END_DWELL: Duration = Duration::from_millis(20);
/// Default drag duration when the caller passes `0`.
const DEFAULT_DRAG_DURATION_MS: u64 = 240;
/// Character length threshold above which non-terminal `type_text` uses guarded clipboard paste.
const CLIPBOARD_PASTE_CHAR_THRESHOLD: usize = 48;
/// Pause after posting `Cmd+V` so the target app reads the pasteboard before restore.
const CLIPBOARD_PASTE_SETTLE: Duration = Duration::from_millis(100);

/// Native in-memory screen capture JPEG quality (`0.0..=1.0`).
const MACOS_CAPTURE_JPEG_QUALITY: f64 = 0.65;
/// CoreGraphics opaque 32-bit little-endian BGRX pixel format (no alpha channel for JPEG).
const K_CG_IMAGE_ALPHA_NONE_SKIP_FIRST: u32 = 6;
const K_CG_BITMAP_BYTE_ORDER_32_LITTLE: u32 = 2 << 12;
/// `CGInterpolationQuality::kCGInterpolationMedium` — crisp UI text with fast downscaling.
const K_CG_INTERPOLATION_MEDIUM: i32 = 4;

const K_CG_EVENT_LEFT_MOUSE_DOWN: CGEventType = 1;
const K_CG_EVENT_LEFT_MOUSE_UP: CGEventType = 2;
const K_CG_EVENT_RIGHT_MOUSE_DOWN: CGEventType = 3;
const K_CG_EVENT_RIGHT_MOUSE_UP: CGEventType = 4;
const K_CG_EVENT_MOUSE_MOVED: CGEventType = 5;
const K_CG_EVENT_LEFT_MOUSE_DRAGGED: CGEventType = 6;
const K_CG_EVENT_OTHER_MOUSE_DOWN: CGEventType = 25;
const K_CG_EVENT_OTHER_MOUSE_UP: CGEventType = 26;

const K_CG_MOUSE_BUTTON_LEFT: CGMouseButton = 0;
const K_CG_MOUSE_BUTTON_RIGHT: CGMouseButton = 1;
const K_CG_MOUSE_BUTTON_CENTER: CGMouseButton = 2;

const K_CG_HID_EVENT_TAP: CGEventTapLocation = 0;
const K_CG_MOUSE_EVENT_CLICK_STATE: CGEventField = 1;
const K_CG_SCROLL_EVENT_UNIT_LINE: CGScrollEventUnit = 1;

/// AppKit window level constants (`NSWindowLevel`).
pub const NS_NORMAL_WINDOW_LEVEL: isize = 0;
pub const NS_FLOATING_WINDOW_LEVEL: isize = 3;
pub const NS_STATUS_WINDOW_LEVEL: isize = 25;

/// AppKit `NSWindowCollectionBehavior` bitflags.
pub const NS_WINDOW_COLLECTION_BEHAVIOR_DEFAULT: usize = 0;
pub const NS_WINDOW_COLLECTION_BEHAVIOR_CAN_JOIN_ALL_SPACES: usize = 1 << 0;
pub const NS_WINDOW_COLLECTION_BEHAVIOR_STATIONARY: usize = 1 << 4;
pub const NS_WINDOW_COLLECTION_BEHAVIOR_IGNORES_CYCLE: usize = 1 << 6;
pub const NS_WINDOW_COLLECTION_BEHAVIOR_FULL_SCREEN_AUXILIARY: usize = 1 << 8;

/// Combined collection behavior for a floating non-activating Dynamic Island / Notch HUD.
pub const FLOATING_HUD_COLLECTION_BEHAVIOR: usize =
    NS_WINDOW_COLLECTION_BEHAVIOR_CAN_JOIN_ALL_SPACES
        | NS_WINDOW_COLLECTION_BEHAVIOR_FULL_SCREEN_AUXILIARY
        | NS_WINDOW_COLLECTION_BEHAVIOR_STATIONARY;

const NS_VARIABLE_STATUS_ITEM_LENGTH: f64 = -1.0;
/// `NSImagePosition.imageLeading` — matches Swift's `button.imagePosition = .imageLeading`.
const NS_IMAGE_LEADING: usize = 7;
/// `NSEventMask` bits passed to `NSControl.sendActionOn:` (leftMouseUp | rightMouseUp),
/// mirroring Swift's `button.sendAction(on: [.leftMouseUp, .rightMouseUp])`.
const NS_EVENT_MASK_LEFT_MOUSE_UP: usize = 1 << 1;
const NS_EVENT_MASK_RIGHT_MOUSE_UP: usize = 1 << 3;
const NS_WINDOW_TITLE_VISIBLE: isize = 0;
const NS_WINDOW_TITLE_HIDDEN: isize = 1;
const NS_WINDOW_CLOSE_BUTTON: usize = 0;
const NS_WINDOW_MINIATURIZE_BUTTON: usize = 1;
const NS_WINDOW_ZOOM_BUTTON: usize = 2;

/// `NSWindowStyleMask` bits (`NSWindow.h`) used for seamless borderless HUD chrome.
const NS_WINDOW_STYLE_MASK_BORDERLESS: usize = 0;
const NS_WINDOW_STYLE_MASK_TITLED: usize = 1 << 0;
const NS_WINDOW_STYLE_MASK_CLOSABLE: usize = 1 << 1;
const NS_WINDOW_STYLE_MASK_MINIATURIZABLE: usize = 1 << 2;
const NS_WINDOW_STYLE_MASK_RESIZABLE: usize = 1 << 3;
const NS_WINDOW_STYLE_MASK_NONACTIVATING_PANEL: usize = 1 << 7;
const NS_WINDOW_STYLE_MASK_FULL_SIZE_CONTENT_VIEW: usize = 1 << 15;

/// CoreGraphics pixel-format / path constants for native Cue glyph drawing.
const K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST: u32 = 1;
const K_CG_LINE_CAP_ROUND: i32 = 1;
const K_CG_LINE_JOIN_ROUND: i32 = 1;

const MENU_TAG_SHOW_HUD: isize = 1;
const MENU_TAG_TOGGLE_HUD: isize = 2;
const MENU_TAG_TOGGLE_LISTEN: isize = 3;
const MENU_TAG_TOGGLE_LIVE_DANGEROUSLY: isize = 4;
const MENU_TAG_OPEN_SETTINGS: isize = 5;
const MENU_TAG_QUIT: isize = 6;

type ObjcId = *mut c_void;
type ObjcClass = *mut c_void;
type ObjcSel = *mut c_void;

#[link(name = "objc", kind = "dylib")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> ObjcClass;
    fn objc_allocateClassPair(
        superclass: ObjcClass,
        name: *const c_char,
        extra_bytes: usize,
    ) -> ObjcClass;
    fn objc_registerClassPair(cls: ObjcClass);
    fn class_addMethod(
        cls: ObjcClass,
        name: ObjcSel,
        imp: *const c_void,
        types: *const c_char,
    ) -> i8;
    fn sel_registerName(name: *const c_char) -> ObjcSel;
    fn objc_msgSend();
    #[cfg(target_arch = "x86_64")]
    fn objc_msgSend_stret();
}

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: std::ffi::c_int) -> *mut c_void;
}

#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {
    static NSApp: ObjcId;
}

unsafe extern "C" {
    fn pthread_main_np() -> i32;
    static _dispatch_main_q: c_void;
    fn dispatch_async_f(
        queue: *const c_void,
        context: *mut c_void,
        work: unsafe extern "C" fn(*mut c_void),
    );
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[link(name = "ApplicationServices", kind = "framework")]
unsafe extern "C" {
    fn AXIsProcessTrusted() -> bool;
    fn AXUIElementCreateApplication(pid: i32) -> AXUIElementRef;
    fn AXUIElementCopyAttributeValue(
        element: AXUIElementRef,
        attribute: CFTypeRef,
        value: *mut CFTypeRef,
    ) -> AXError;
    fn AXUIElementSetAttributeValue(
        element: AXUIElementRef,
        attribute: CFTypeRef,
        value: CFTypeRef,
    ) -> AXError;
    fn AXUIElementIsAttributeSettable(
        element: AXUIElementRef,
        attribute: CFTypeRef,
        settable: *mut u8,
    ) -> AXError;
    fn AXUIElementCopyActionNames(element: AXUIElementRef, names: *mut CFTypeRef) -> AXError;
    fn AXUIElementCreateSystemWide() -> AXUIElementRef;
    fn AXUIElementGetPid(element: AXUIElementRef, pid: *mut i32) -> AXError;
    fn AXUIElementPerformAction(element: AXUIElementRef, action: CFTypeRef) -> AXError;
    fn AXUIElementSetMessagingTimeout(element: AXUIElementRef, timeout_in_seconds: f32) -> AXError;
    fn AXUIElementCopyMultipleAttributeValues(
        element: AXUIElementRef,
        attributes: CFTypeRef,
        options: u32,
        values: *mut CFTypeRef,
    ) -> AXError;
    fn AXUIElementGetTypeID() -> CFTypeID;
    fn AXValueGetTypeID() -> CFTypeID;
    fn AXValueGetValue(value: AXValueRef, value_type: AXValueType, value_ptr: *mut c_void) -> bool;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    static kCGWindowOwnerPID: CFTypeRef;
    static kCGWindowOwnerName: CFTypeRef;
    static kCGWindowLayer: CFTypeRef;
    static kCGWindowBounds: CFTypeRef;
    static kCGWindowAlpha: CFTypeRef;
    static kCGWindowIsOnscreen: CFTypeRef;

    fn CGMainDisplayID() -> CGDirectDisplayID;
    fn CGDisplayBounds(display: CGDirectDisplayID) -> CGRect;
    fn CGDisplayPixelsWide(display: CGDirectDisplayID) -> usize;
    fn CGDisplayPixelsHigh(display: CGDirectDisplayID) -> usize;
    fn CGDisplayCreateImage(display: CGDirectDisplayID) -> CFTypeRef;
    fn CGDisplayCreateImageForRect(display: CGDirectDisplayID, rect: CGRect) -> CFTypeRef;
    fn CGDisplayCopyDisplayMode(display: CGDirectDisplayID) -> CFTypeRef;
    fn CGDisplayModeGetWidth(mode: CFTypeRef) -> usize;
    fn CGDisplayModeGetHeight(mode: CFTypeRef) -> usize;
    fn CGDisplayModeGetPixelWidth(mode: CFTypeRef) -> usize;
    fn CGDisplayModeGetPixelHeight(mode: CFTypeRef) -> usize;
    fn CGWindowListCopyWindowInfo(
        option: CGWindowListOption,
        relative_to_window: CGWindowID,
    ) -> CFTypeRef;
    fn CGRectMakeWithDictionaryRepresentation(dict: CFTypeRef, rect: *mut CGRect) -> bool;
    fn CGImageGetWidth(image: CFTypeRef) -> usize;
    fn CGImageGetHeight(image: CFTypeRef) -> usize;
    /// Returns whether this process already holds Screen Recording permission.
    fn CGPreflightScreenCaptureAccess() -> bool;

    fn CGEventSourceCreate(state_id: i32) -> CGEventSourceRef;
    fn CGEventCreate(source: CGEventSourceRef) -> CGEventRef;
    fn CGEventGetLocation(event: CGEventRef) -> CGPoint;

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

    // Bitmap contexts, paths, and colors used to draw the canonical Cue menu bar glyph
    // and to clear the hosting `contentView.layer.backgroundColor`.
    fn CGColorCreateGenericRGB(red: f64, green: f64, blue: f64, alpha: f64) -> CFTypeRef;
    fn CGColorSpaceCreateDeviceRGB() -> CFTypeRef;
    fn CGColorSpaceRelease(space: CFTypeRef);
    fn CGBitmapContextCreate(
        data: *mut c_void,
        width: usize,
        height: usize,
        bits_per_component: usize,
        bytes_per_row: usize,
        space: CFTypeRef,
        bitmap_info: u32,
    ) -> *mut c_void;
    fn CGBitmapContextCreateImage(context: *mut c_void) -> CFTypeRef;
    fn CGContextRelease(context: *mut c_void);
    fn CGContextDrawImage(context: *mut c_void, rect: CGRect, image: CFTypeRef);
    fn CGContextSetInterpolationQuality(context: *mut c_void, quality: i32);
    fn CGContextScaleCTM(context: *mut c_void, sx: f64, sy: f64);
    fn CGContextTranslateCTM(context: *mut c_void, tx: f64, ty: f64);
    fn CGContextSetRGBStrokeColor(
        context: *mut c_void,
        red: f64,
        green: f64,
        blue: f64,
        alpha: f64,
    );
    fn CGContextSetRGBFillColor(context: *mut c_void, red: f64, green: f64, blue: f64, alpha: f64);
    fn CGContextSetLineWidth(context: *mut c_void, width: f64);
    fn CGContextSetLineCap(context: *mut c_void, cap: i32);
    fn CGContextSetLineJoin(context: *mut c_void, join: i32);
    fn CGContextAddPath(context: *mut c_void, path: *mut c_void);
    fn CGContextStrokePath(context: *mut c_void);
    fn CGContextFillPath(context: *mut c_void);
    fn CGPathCreateMutable() -> *mut c_void;
    fn CGPathRelease(path: *mut c_void);
    fn CGPathMoveToPoint(path: *mut c_void, transform: *const c_void, x: f64, y: f64);
    fn CGPathAddLineToPoint(path: *mut c_void, transform: *const c_void, x: f64, y: f64);
    fn CGPathAddQuadCurveToPoint(
        path: *mut c_void,
        transform: *const c_void,
        cpx: f64,
        cpy: f64,
        x: f64,
        y: f64,
    );
    fn CGPathAddRoundedRect(
        path: *mut c_void,
        transform: *const c_void,
        rect: CGRect,
        corner_width: f64,
        corner_height: f64,
    );
    fn CGPathAddEllipseInRect(path: *mut c_void, transform: *const c_void, rect: CGRect);
    fn CGImageRelease(image: CFTypeRef);
}

#[link(name = "ImageIO", kind = "framework")]
unsafe extern "C" {
    static kCGImageDestinationLossyCompressionQuality: CFTypeRef;
    fn CGImageDestinationCreateWithData(
        data: *mut c_void,
        uti: CFTypeRef,
        count: usize,
        options: CFTypeRef,
    ) -> CFTypeRef;
    fn CGImageDestinationAddImage(idst: CFTypeRef, image: CFTypeRef, properties: CFTypeRef);
    fn CGImageDestinationFinalize(idst: CFTypeRef) -> bool;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFBooleanTrue: CFTypeRef;
    static kCFBooleanFalse: CFTypeRef;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;
    static kCFTypeArrayCallBacks: c_void;
    fn CFRelease(cf: CFTypeRef);
    fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
    fn CFEqual(cf1: CFTypeRef, cf2: CFTypeRef) -> bool;
    fn CFGetTypeID(cf: CFTypeRef) -> CFTypeID;
    fn CFStringGetTypeID() -> CFTypeID;
    fn CFStringCreateWithBytes(
        alloc: CFTypeRef,
        bytes: *const u8,
        num_bytes: CFIndex,
        encoding: CFStringEncoding,
        is_external_representation: bool,
    ) -> CFTypeRef;
    fn CFStringGetLength(the_string: CFTypeRef) -> CFIndex;
    fn CFStringGetMaximumSizeForEncoding(length: CFIndex, encoding: CFStringEncoding) -> CFIndex;
    fn CFStringGetCString(
        the_string: CFTypeRef,
        buffer: *mut c_char,
        buffer_size: CFIndex,
        encoding: CFStringEncoding,
    ) -> bool;
    fn CFBooleanGetTypeID() -> CFTypeID;
    fn CFBooleanGetValue(boolean: CFTypeRef) -> bool;
    fn CFNumberGetTypeID() -> CFTypeID;
    fn CFNumberCreate(allocator: CFTypeRef, the_type: i32, value_ptr: *const c_void) -> CFTypeRef;
    fn CFNumberGetValue(number: CFTypeRef, the_type: i32, value_ptr: *mut c_void) -> bool;
    fn CFArrayGetTypeID() -> CFTypeID;
    fn CFArrayCreate(
        allocator: CFTypeRef,
        values: *const CFTypeRef,
        num_values: CFIndex,
        call_backs: *const c_void,
    ) -> CFTypeRef;
    fn CFArrayGetCount(the_array: CFTypeRef) -> CFIndex;
    fn CFArrayGetValueAtIndex(the_array: CFTypeRef, idx: CFIndex) -> CFTypeRef;
    fn CFURLGetTypeID() -> CFTypeID;
    fn CFURLGetString(an_url: CFTypeRef) -> CFTypeRef;
    fn CFDataCreateMutable(allocator: CFTypeRef, capacity: CFIndex) -> *mut c_void;
    fn CFDataGetLength(the_data: CFTypeRef) -> CFIndex;
    fn CFDataGetBytePtr(the_data: CFTypeRef) -> *const u8;
    fn CFDictionaryGetTypeID() -> CFTypeID;
    fn CFDictionaryGetValue(the_dict: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
    fn CFDictionaryCreate(
        allocator: CFTypeRef,
        keys: *const CFTypeRef,
        values: *const CFTypeRef,
        num_values: CFIndex,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> CFTypeRef;
}

/// RAII wrapper around an owned CoreFoundation / AXUIElement reference.
/// Guarantees `CFRelease` is called on every exit path.
#[derive(Debug)]
struct CfRef(CFTypeRef);

// SAFETY: CoreFoundation `AXUIElementRef` objects are thread-safe to retain, release, and query
// across threads via ApplicationServices IPC.
unsafe impl Send for CfRef {}

impl CfRef {
    unsafe fn from_owned(ptr: CFTypeRef) -> Option<Self> {
        if ptr.is_null() { None } else { Some(Self(ptr)) }
    }

    unsafe fn from_borrowed(ptr: CFTypeRef) -> Option<Self> {
        if ptr.is_null() {
            None
        } else {
            unsafe { CFRetain(ptr) };
            Some(Self(ptr))
        }
    }

    fn try_clone(&self) -> Option<Self> {
        unsafe { Self::from_borrowed(self.0) }
    }

    fn as_ptr(&self) -> CFTypeRef {
        self.0
    }
}

#[derive(Debug)]
struct CachedAxElement {
    element: CfRef,
    bounds: RectF,
}

impl Drop for CfRef {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                CFRelease(self.0);
            }
        }
    }
}

fn cf_string_from_str(s: &str) -> Option<CfRef> {
    unsafe {
        let ptr = CFStringCreateWithBytes(
            std::ptr::null(),
            s.as_ptr(),
            s.len() as CFIndex,
            K_CF_STRING_ENCODING_UTF8,
            false,
        );
        CfRef::from_owned(ptr)
    }
}

fn cf_string_to_rust(cf: CFTypeRef) -> Option<String> {
    if cf.is_null() {
        return None;
    }
    unsafe {
        if CFGetTypeID(cf) != CFStringGetTypeID() {
            return None;
        }
        let len = CFStringGetLength(cf);
        let max_size = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8) + 1;
        if max_size <= 0 {
            return None;
        }
        let mut buf: Vec<u8> = vec![0; max_size as usize];
        if !CFStringGetCString(
            cf,
            buf.as_mut_ptr() as *mut c_char,
            max_size,
            K_CF_STRING_ENCODING_UTF8,
        ) {
            return None;
        }
        CStr::from_ptr(buf.as_ptr() as *const c_char)
            .to_str()
            .ok()
            .map(ToString::to_string)
    }
}

fn cf_string_or_url_to_rust(cf: CFTypeRef) -> Option<String> {
    if cf.is_null() {
        return None;
    }
    unsafe {
        let tid = CFGetTypeID(cf);
        if tid == CFStringGetTypeID() {
            return cf_string_to_rust(cf);
        }
        if tid == CFURLGetTypeID() {
            let url_str = CFURLGetString(cf);
            return cf_string_to_rust(url_str);
        }
    }
    None
}

fn cf_number_to_i64(cf: CFTypeRef) -> Option<i64> {
    if cf.is_null() {
        return None;
    }
    unsafe {
        if CFGetTypeID(cf) != CFNumberGetTypeID() {
            return None;
        }
        let mut value: i64 = 0;
        CFNumberGetValue(
            cf,
            K_CF_NUMBER_SINT64_TYPE,
            (&mut value as *mut i64).cast::<c_void>(),
        )
        .then_some(value)
    }
}

fn cf_number_to_f64(cf: CFTypeRef) -> Option<f64> {
    if cf.is_null() {
        return None;
    }
    unsafe {
        if CFGetTypeID(cf) != CFNumberGetTypeID() {
            return None;
        }
        let mut value: f64 = 0.0;
        (CFNumberGetValue(
            cf,
            K_CF_NUMBER_DOUBLE_TYPE,
            (&mut value as *mut f64).cast::<c_void>(),
        ) && value.is_finite())
        .then_some(value)
    }
}

fn cf_number_to_string(cf: CFTypeRef) -> Option<String> {
    if cf.is_null() {
        return None;
    }
    unsafe {
        if CFGetTypeID(cf) != CFNumberGetTypeID() {
            return None;
        }
        let mut value: f64 = 0.0;
        if !CFNumberGetValue(
            cf,
            K_CF_NUMBER_DOUBLE_TYPE,
            (&mut value as *mut f64).cast::<c_void>(),
        ) {
            return None;
        }
        if !value.is_finite() {
            return None;
        }
        if value.fract() == 0.0 && value.abs() < 1.0e15 {
            Some(format!("{}", value as i64))
        } else {
            Some(format!("{value}"))
        }
    }
}

/// Returns the interned CoreFoundation string for an AX attribute name.
///
/// Attribute names are looked up for every node visited, so caching the CFString avoids
/// thousands of allocations/releases per snapshot. Cached strings live for the process.
fn ax_attr_name_cf(attr: &'static str) -> Option<CFTypeRef> {
    static AX_ATTR_NAMES: OnceLock<Mutex<HashMap<&'static str, usize>>> = OnceLock::new();
    let cache = AX_ATTR_NAMES.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(&raw) = guard.get(attr) {
            return Some(raw as CFTypeRef);
        }
    }
    let cf = cf_string_from_str(attr)?;
    let raw = cf.as_ptr() as usize;
    std::mem::forget(cf);
    let mut guard = cache.lock().unwrap_or_else(|p| p.into_inner());
    Some(*guard.entry(attr).or_insert(raw) as CFTypeRef)
}

fn ax_copy_attr(elem: AXUIElementRef, attr: &'static str) -> Option<CfRef> {
    if elem.is_null() {
        return None;
    }
    let attr_cf = ax_attr_name_cf(attr)?;
    let mut out: CFTypeRef = std::ptr::null();
    let err = unsafe { AXUIElementCopyAttributeValue(elem, attr_cf, &mut out) };
    if err != K_AX_ERROR_SUCCESS || out.is_null() {
        return None;
    }
    unsafe { CfRef::from_owned(out) }
}

fn ax_attr_string(elem: AXUIElementRef, attr: &'static str) -> Option<String> {
    let val = ax_copy_attr(elem, attr)?;
    cf_string_or_url_to_rust(val.as_ptr())
}

/// Like [`ax_attr_string`] but also stringifies numeric `AXValue` payloads (sliders,
/// steppers, checkboxes, progress indicators) so numeric controls stay visible in snapshots.
fn ax_attr_value_text(elem: AXUIElementRef, attr: &'static str) -> Option<String> {
    let val = ax_copy_attr(elem, attr)?;
    cf_string_or_url_to_rust(val.as_ptr()).or_else(|| cf_number_to_string(val.as_ptr()))
}

/// Reads a toggle control's `AXValue` as a normalized string (`"0"`/`"1"`, etc.), handling
/// `CFString`, `CFNumber`, and `CFBoolean` payloads.
fn ax_attr_toggle_value(elem: AXUIElementRef) -> Option<String> {
    ax_attr_value_text(elem, "AXValue").or_else(|| {
        ax_attr_bool(elem, "AXValue").map(|b| if b { "1".to_string() } else { "0".to_string() })
    })
}

/// Applies our tight per-element AX IPC messaging timeout so child elements returned by
/// `AXChildren` / `AXFocusedWindow` / `AXSheets` never inherit macOS's default 6-second timeout.
fn ax_apply_messaging_timeout(elem: AXUIElementRef) {
    if !elem.is_null() {
        unsafe {
            AXUIElementSetMessagingTimeout(elem, AX_MESSAGING_TIMEOUT_SECS);
        }
    }
}

/// Returns `true` when `err` indicates an AX IPC timeout or unresponsive target app
/// (`kAXErrorCannotComplete`).
fn ax_error_is_timeout(err: AXError) -> bool {
    err == K_AX_ERROR_CANNOT_COMPLETE
}

/// Returns `true` when a failed batched `AXUIElementCopyMultipleAttributeValues` call must NOT
/// fall back to 14 sequential individual `AXUIElementCopyAttributeValue` IPC calls.
fn ax_error_should_skip_individual_fallback(err: AXError) -> bool {
    matches!(
        err,
        K_AX_ERROR_CANNOT_COMPLETE | K_AX_ERROR_INVALID_UI_ELEMENT | K_AX_ERROR_API_DISABLED
    )
}

/// Live (<1 ms) check for whether the currently focused macOS UI element is a secure text /
/// password input field (`AXSecureTextField` or a secure/password role description).
fn focused_element_is_secure_text_via_ax() -> bool {
    unsafe {
        if !AXIsProcessTrusted() {
            return false;
        }
        let sys_raw = AXUIElementCreateSystemWide();
        let Some(sys) = CfRef::from_owned(sys_raw) else {
            return false;
        };
        ax_apply_messaging_timeout(sys.as_ptr());
        let focused = ax_copy_attr(sys.as_ptr(), "AXFocusedUIElement").or_else(|| {
            let app = ax_copy_attr(sys.as_ptr(), "AXFocusedApplication")?;
            let app_el = app.as_ptr() as AXUIElementRef;
            ax_apply_messaging_timeout(app_el);
            ax_copy_attr(app_el, "AXFocusedUIElement")
        });
        let Some(focused) = focused else {
            return false;
        };
        let el = focused.as_ptr() as AXUIElementRef;
        ax_apply_messaging_timeout(el);
        let role = ax_attr_string(el, "AXRole");
        let subrole = ax_attr_string(el, "AXSubrole");
        let role_description = ax_attr_string(el, "AXRoleDescription");
        crate::is_secure_text_ax_element(
            role.as_deref(),
            subrole.as_deref(),
            role_description.as_deref(),
        )
    }
}

/// Reads live logical bounds `(AXPosition, AXSize)` from an `AXUIElementRef`, returning `None`
/// if either attribute is missing or non-positive.
fn ax_live_bounds(elem: AXUIElementRef) -> Option<RectF> {
    let pos = ax_attr_cgpoint(elem, "AXPosition")?;
    let size = ax_attr_cgsize(elem, "AXSize")?;
    let rect = RectF::new(
        pos.x as f32,
        pos.y as f32,
        size.width as f32,
        size.height as f32,
    );
    (!rect.is_empty()).then_some(rect)
}

fn ax_attr_bool(elem: AXUIElementRef, attr: &'static str) -> Option<bool> {
    let val = ax_copy_attr(elem, attr)?;
    unsafe {
        if CFGetTypeID(val.as_ptr()) == CFBooleanGetTypeID() {
            Some(CFBooleanGetValue(val.as_ptr()))
        } else {
            None
        }
    }
}

fn ax_attr_cgpoint(elem: AXUIElementRef, attr: &'static str) -> Option<CGPoint> {
    let val = ax_copy_attr(elem, attr)?;
    unsafe {
        if CFGetTypeID(val.as_ptr()) != AXValueGetTypeID() {
            return None;
        }
        let mut pt = CGPoint { x: 0.0, y: 0.0 };
        if AXValueGetValue(
            val.as_ptr(),
            K_AX_VALUE_TYPE_CG_POINT,
            (&mut pt as *mut CGPoint).cast::<c_void>(),
        ) {
            Some(pt)
        } else {
            None
        }
    }
}

fn ax_attr_cgsize(elem: AXUIElementRef, attr: &'static str) -> Option<CGSize> {
    let val = ax_copy_attr(elem, attr)?;
    unsafe {
        if CFGetTypeID(val.as_ptr()) != AXValueGetTypeID() {
            return None;
        }
        let mut sz = CGSize {
            width: 0.0,
            height: 0.0,
        };
        if AXValueGetValue(
            val.as_ptr(),
            K_AX_VALUE_TYPE_CG_SIZE,
            (&mut sz as *mut CGSize).cast::<c_void>(),
        ) {
            Some(sz)
        } else {
            None
        }
    }
}

fn ax_attr_is_settable(elem: AXUIElementRef, attr: &'static str) -> bool {
    if elem.is_null() {
        return false;
    }
    let Some(attr_cf) = ax_attr_name_cf(attr) else {
        return false;
    };
    let mut settable: u8 = 0;
    let err = unsafe { AXUIElementIsAttributeSettable(elem, attr_cf, &mut settable) };
    err == K_AX_ERROR_SUCCESS && settable != 0
}

/// Accessibility attributes read for every visited node (order matters for the batched fetch).
const AX_NODE_ATTRIBUTES: [&str; 14] = [
    "AXRole",
    "AXSubrole",
    "AXTitle",
    "AXDescription",
    "AXValue",
    "AXPlaceholderValue",
    "AXURL",
    "AXDocument",
    "AXDOMIdentifier",
    "AXEnabled",
    "AXFocused",
    "AXPosition",
    "AXSize",
    "AXHelp",
];

/// Raw accessibility attributes for a single element, already converted into plain Rust values.
#[derive(Debug, Clone, PartialEq)]
struct AxElementAttrs {
    role: String,
    subrole: Option<String>,
    title: String,
    help: Option<String>,
    value: Option<String>,
    placeholder: Option<String>,
    url: Option<String>,
    dom_id: Option<String>,
    enabled: bool,
    focused: bool,
    pos: CGPoint,
    size: CGSize,
}

impl PartialEq for CGPoint {
    fn eq(&self, other: &Self) -> bool {
        self.x == other.x && self.y == other.y
    }
}

impl PartialEq for CGSize {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width && self.height == other.height
    }
}

fn ax_attr_point_value(value: CFTypeRef) -> Option<CGPoint> {
    unsafe {
        if value.is_null() || CFGetTypeID(value) != AXValueGetTypeID() {
            return None;
        }
        let mut pt = CGPoint { x: 0.0, y: 0.0 };
        AXValueGetValue(
            value,
            K_AX_VALUE_TYPE_CG_POINT,
            (&mut pt as *mut CGPoint).cast::<c_void>(),
        )
        .then_some(pt)
    }
}

fn ax_attr_size_value(value: CFTypeRef) -> Option<CGSize> {
    unsafe {
        if value.is_null() || CFGetTypeID(value) != AXValueGetTypeID() {
            return None;
        }
        let mut sz = CGSize {
            width: 0.0,
            height: 0.0,
        };
        AXValueGetValue(
            value,
            K_AX_VALUE_TYPE_CG_SIZE,
            (&mut sz as *mut CGSize).cast::<c_void>(),
        )
        .then_some(sz)
    }
}

fn ax_attrs_from_values(f: impl Fn(usize) -> CFTypeRef) -> AxElementAttrs {
    let role = cf_string_or_url_to_rust(f(0)).unwrap_or_default();
    let subrole = cf_string_or_url_to_rust(f(1)).filter(|s| !s.is_empty());
    let raw_title = cf_string_or_url_to_rust(f(2))
        .map(|s| crate::sanitize_ax_label_text(&s))
        .unwrap_or_default();
    let raw_desc = cf_string_or_url_to_rust(f(3))
        .map(|s| crate::sanitize_ax_label_text(&s))
        .unwrap_or_default();
    let value = cf_number_to_string(f(4))
        .or_else(|| cf_string_or_url_to_rust(f(4)))
        .filter(|v| !v.is_empty())
        .map(|v| truncate_chars(v, MAX_AX_VALUE_CHARS));
    // For AXPopUpButton, AppKit often mirrors the selected menu item in AXTitle while placing
    // the semantic control label (e.g. "Repeat" or "Priority") in AXDescription.
    let title = if raw_title.is_empty()
        || (role == "AXPopUpButton"
            && !raw_desc.is_empty()
            && value.as_deref() == Some(raw_title.as_str()))
    {
        raw_desc
    } else {
        raw_title
    };
    let placeholder = cf_string_or_url_to_rust(f(5))
        .map(|s| crate::sanitize_ax_label_text(&s))
        .filter(|v| !v.is_empty())
        .map(|v| truncate_chars(v, MAX_AX_VALUE_CHARS));
    let url = cf_string_or_url_to_rust(f(6))
        .and_then(|u| normalize_browser_url(&u))
        .or_else(|| {
            if role == "AXWebArea" {
                cf_string_or_url_to_rust(f(7)).and_then(|u| normalize_browser_url(&u))
            } else {
                None
            }
        });
    let dom_id = cf_string_or_url_to_rust(f(8)).filter(|v| !v.is_empty());
    let enabled = unsafe {
        let raw = f(9);
        raw.is_null() || CFGetTypeID(raw) != CFBooleanGetTypeID() || CFBooleanGetValue(raw)
    };
    let focused = unsafe {
        let raw = f(10);
        !raw.is_null() && CFGetTypeID(raw) == CFBooleanGetTypeID() && CFBooleanGetValue(raw)
    };
    let pos = ax_attr_point_value(f(11)).unwrap_or(CGPoint { x: 0.0, y: 0.0 });
    let size = ax_attr_size_value(f(12)).unwrap_or(CGSize {
        width: 0.0,
        height: 0.0,
    });
    let help = cf_string_or_url_to_rust(f(13))
        .map(|s| crate::sanitize_ax_label_text(&s))
        .filter(|v| !v.is_empty())
        .map(|v| truncate_chars(v, MAX_AX_VALUE_CHARS));
    AxElementAttrs {
        role,
        subrole,
        title,
        help,
        value,
        placeholder,
        url,
        dom_id,
        enabled,
        focused,
        pos,
        size,
    }
}

/// Reads every accessibility attribute for a node in one IPC using
/// `AXUIElementCopyMultipleAttributeValues`, falling back to individual reads only when the
/// batched call is unsupported by the element (never on IPC timeout / invalid element).
/// This cuts per-node AX round trips from ~14 to 1 and prevents a single stalled WebKit/Electron
/// element from triggering 14 sequential IPC timeouts.
fn ax_read_element_attrs(
    elem: AXUIElementRef,
    budget: &mut AxWalkBudget,
) -> Option<AxElementAttrs> {
    if elem.is_null() || budget.is_time_or_ipc_exhausted() {
        return None;
    }
    ax_apply_messaging_timeout(elem);
    unsafe {
        let mut names: [CFTypeRef; AX_NODE_ATTRIBUTES.len()] =
            [std::ptr::null(); AX_NODE_ATTRIBUTES.len()];
        let mut all_interned = true;
        for (slot, name) in names.iter_mut().zip(AX_NODE_ATTRIBUTES.iter()) {
            match ax_attr_name_cf(name) {
                Some(cf) => *slot = cf,
                None => {
                    all_interned = false;
                    break;
                }
            }
        }
        if all_interned
            && let Some(attr_array) = CfRef::from_owned(CFArrayCreate(
                std::ptr::null(),
                names.as_ptr(),
                names.len() as CFIndex,
                &raw const kCFTypeArrayCallBacks,
            ))
        {
            let mut out: CFTypeRef = std::ptr::null();
            let err =
                AXUIElementCopyMultipleAttributeValues(elem, attr_array.as_ptr(), 0, &mut out);
            let values = CfRef::from_owned(out);
            if err == K_AX_ERROR_SUCCESS
                && let Some(values) = values
                && CFGetTypeID(values.as_ptr()) == CFArrayGetTypeID()
                && CFArrayGetCount(values.as_ptr()) as usize == AX_NODE_ATTRIBUTES.len()
            {
                budget.record_ipc_success();
                return Some(ax_attrs_from_values(|i| {
                    CFArrayGetValueAtIndex(values.as_ptr(), i as CFIndex)
                }));
            }
            if ax_error_is_timeout(err) {
                budget.record_ipc_timeout();
                return None;
            }
            if ax_error_should_skip_individual_fallback(err) {
                return None;
            }
        }
    }
    if budget.is_time_or_ipc_exhausted() {
        return None;
    }
    Some(ax_read_element_attrs_individual(elem, budget))
}

/// Reads each accessibility attribute individually (used only when the batched call is
/// unsupported by an element, stopping immediately if the wall-clock deadline expires between
/// individual IPC reads).
fn ax_read_element_attrs_individual(elem: AXUIElementRef, budget: &AxWalkBudget) -> AxElementAttrs {
    let mut attrs = ax_attrs_from_values(|_| std::ptr::null());
    if elem.is_null() || budget.is_time_or_ipc_exhausted() {
        return attrs;
    }
    ax_apply_messaging_timeout(elem);
    attrs.role = ax_attr_string(elem, "AXRole").unwrap_or_default();
    if budget.is_time_or_ipc_exhausted() {
        return attrs;
    }
    attrs.subrole = ax_attr_string(elem, "AXSubrole").filter(|s| !s.is_empty());
    if budget.is_time_or_ipc_exhausted() {
        return attrs;
    }
    let raw_title = ax_attr_string(elem, "AXTitle")
        .map(|s| crate::sanitize_ax_label_text(&s))
        .unwrap_or_default();
    if budget.is_time_or_ipc_exhausted() {
        attrs.title = raw_title;
        return attrs;
    }
    let raw_desc = ax_attr_string(elem, "AXDescription")
        .map(|s| crate::sanitize_ax_label_text(&s))
        .unwrap_or_default();
    if budget.is_time_or_ipc_exhausted() {
        attrs.title = if raw_title.is_empty() {
            raw_desc
        } else {
            raw_title
        };
        return attrs;
    }
    let value = ax_attr_value_text(elem, "AXValue")
        .filter(|v| !v.is_empty())
        .map(|v| truncate_chars(v, MAX_AX_VALUE_CHARS));
    attrs.title = if raw_title.is_empty()
        || (attrs.role == "AXPopUpButton"
            && !raw_desc.is_empty()
            && value.as_deref() == Some(raw_title.as_str()))
    {
        raw_desc
    } else {
        raw_title
    };
    attrs.value = value;
    if budget.is_time_or_ipc_exhausted() {
        return attrs;
    }
    attrs.placeholder = ax_attr_string(elem, "AXPlaceholderValue")
        .map(|s| crate::sanitize_ax_label_text(&s))
        .filter(|v| !v.is_empty())
        .map(|v| truncate_chars(v, MAX_AX_VALUE_CHARS));
    if budget.is_time_or_ipc_exhausted() {
        return attrs;
    }
    attrs.url = ax_attr_string(elem, "AXURL").and_then(|u| normalize_browser_url(&u));
    if attrs.url.is_none() && attrs.role == "AXWebArea" && !budget.is_time_or_ipc_exhausted() {
        attrs.url = ax_attr_string(elem, "AXDocument").and_then(|u| normalize_browser_url(&u));
    }
    if budget.is_time_or_ipc_exhausted() {
        return attrs;
    }
    attrs.dom_id = ax_attr_string(elem, "AXDOMIdentifier").filter(|v| !v.is_empty());
    if budget.is_time_or_ipc_exhausted() {
        return attrs;
    }
    attrs.enabled = ax_attr_bool(elem, "AXEnabled").unwrap_or(true);
    if budget.is_time_or_ipc_exhausted() {
        return attrs;
    }
    attrs.focused = ax_attr_bool(elem, "AXFocused").unwrap_or(false);
    if budget.is_time_or_ipc_exhausted() {
        return attrs;
    }
    attrs.pos = ax_attr_cgpoint(elem, "AXPosition").unwrap_or(CGPoint { x: 0.0, y: 0.0 });
    if budget.is_time_or_ipc_exhausted() {
        return attrs;
    }
    attrs.size = ax_attr_cgsize(elem, "AXSize").unwrap_or(CGSize {
        width: 0.0,
        height: 0.0,
    });
    if budget.is_time_or_ipc_exhausted() {
        return attrs;
    }
    attrs.help = ax_attr_string(elem, "AXHelp")
        .map(|s| crate::sanitize_ax_label_text(&s))
        .filter(|v| !v.is_empty())
        .map(|v| truncate_chars(v, MAX_AX_VALUE_CHARS));
    attrs
}

fn ax_children(elem: AXUIElementRef, max_children: usize) -> Vec<CfRef> {
    let Some(arr) = ax_copy_attr(elem, "AXChildren") else {
        return Vec::new();
    };
    unsafe {
        if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID() {
            return Vec::new();
        }
        let count = CFArrayGetCount(arr.as_ptr()).max(0) as usize;
        let limit = count.min(max_children);
        let ax_tid = AXUIElementGetTypeID();
        let mut out = Vec::with_capacity(limit);
        for i in 0..limit {
            let item = CFArrayGetValueAtIndex(arr.as_ptr(), i as CFIndex);
            if !item.is_null()
                && CFGetTypeID(item) == ax_tid
                && let Some(retained) = CfRef::from_borrowed(item)
            {
                ax_apply_messaging_timeout(retained.as_ptr());
                out.push(retained);
            }
        }
        out
    }
}

fn ax_action_names(elem: AXUIElementRef) -> Vec<String> {
    if elem.is_null() {
        return Vec::new();
    }
    let mut out_cf: CFTypeRef = std::ptr::null();
    let err = unsafe { AXUIElementCopyActionNames(elem, &mut out_cf) };
    if err != K_AX_ERROR_SUCCESS || out_cf.is_null() {
        return Vec::new();
    }
    let Some(arr) = (unsafe { CfRef::from_owned(out_cf) }) else {
        return Vec::new();
    };
    unsafe {
        if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID() {
            return Vec::new();
        }
        let count = CFArrayGetCount(arr.as_ptr()).max(0) as usize;
        let mut actions = Vec::new();
        for i in 0..count.min(16) {
            let item = CFArrayGetValueAtIndex(arr.as_ptr(), i as CFIndex);
            if let Some(name) = cf_string_to_rust(item)
                && matches!(
                    name.as_str(),
                    "AXPress"
                        | "AXShowMenu"
                        | "AXScrollToVisible"
                        | "AXConfirm"
                        | "AXCancel"
                        | "AXIncrement"
                        | "AXDecrement"
                )
            {
                actions.push(name);
            }
        }
        actions
    }
}

/// Unlocks the live web DOM accessibility tree for Chromium/Electron (`AXManualAccessibility`)
/// and WebKit/Gecko (`AXEnhancedUserInterface`) browsers once per process PID.
fn unlock_browser_ax_tree(
    pid: u32,
    app_elem: AXUIElementRef,
    app_name: &str,
    bundle_id: Option<&str>,
    unlocked_pids: &Mutex<HashSet<u32>>,
) {
    let Some(unlock_attr) = browser_ax_unlock_attribute(app_name, bundle_id) else {
        return;
    };
    {
        let guard = unlocked_pids.lock().unwrap_or_else(|p| p.into_inner());
        if guard.contains(&pid) {
            return;
        }
    }
    // Only remember the PID after the attribute actually took effect. Chromium-based apps
    // frequently reject the first request while the web process is still starting up; caching
    // the PID on failure would permanently leave the browser's DOM tree inaccessible.
    let applied = match ax_attr_name_cf(unlock_attr.as_ax_attribute()) {
        Some(attr) => {
            let err = unsafe { AXUIElementSetAttributeValue(app_elem, attr, kCFBooleanTrue) };
            err == K_AX_ERROR_SUCCESS
        }
        None => false,
    };
    if !applied {
        return;
    }
    let mut guard = unlocked_pids.lock().unwrap_or_else(|p| p.into_inner());
    if guard.len() >= MAX_UNLOCKED_BROWSER_PIDS {
        guard.clear();
    }
    guard.insert(pid);
}

fn ax_app_element_for_pid(
    pid: u32,
    app_name: &str,
    bundle_id: Option<&str>,
    unlocked_pids: &Mutex<HashSet<u32>>,
) -> Option<CfRef> {
    let app_elem = unsafe { CfRef::from_owned(AXUIElementCreateApplication(pid as i32)) }?;
    ax_apply_messaging_timeout(app_elem.as_ptr());
    unlock_browser_ax_tree(pid, app_elem.as_ptr(), app_name, bundle_id, unlocked_pids);
    Some(app_elem)
}

fn ax_focused_window_from_app(app_elem: AXUIElementRef) -> Option<CfRef> {
    if let Some(win) = ax_copy_attr(app_elem, "AXFocusedWindow") {
        ax_apply_messaging_timeout(win.as_ptr());
        return Some(win);
    }
    if let Some(win) = ax_copy_attr(app_elem, "AXMainWindow") {
        ax_apply_messaging_timeout(win.as_ptr());
        return Some(win);
    }
    if let Some(windows) = ax_copy_attr(app_elem, "AXWindows") {
        unsafe {
            if CFGetTypeID(windows.as_ptr()) == CFArrayGetTypeID()
                && CFArrayGetCount(windows.as_ptr()) > 0
            {
                let first = CFArrayGetValueAtIndex(windows.as_ptr(), 0);
                if let Some(retained) = CfRef::from_borrowed(first) {
                    ax_apply_messaging_timeout(retained.as_ptr());
                    return Some(retained);
                }
            }
        }
    }
    None
}

fn ax_focused_window_for_pid(
    pid: u32,
    app_name: &str,
    bundle_id: Option<&str>,
    unlocked_pids: &Mutex<HashSet<u32>>,
) -> Option<CfRef> {
    let app_elem = ax_app_element_for_pid(pid, app_name, bundle_id, unlocked_pids)?;
    ax_focused_window_from_app(app_elem.as_ptr())
}

/// Reads a `CFArray` attribute (such as `AXSheets`, `AXWindows`, or `AXChildren`) as retained
/// `AXUIElement` references, capped at `max_items`.
fn ax_elements_from_array_attr(
    elem: AXUIElementRef,
    attr: &'static str,
    max_items: usize,
) -> Vec<CfRef> {
    let Some(arr) = ax_copy_attr(elem, attr) else {
        return Vec::new();
    };
    unsafe {
        if CFGetTypeID(arr.as_ptr()) != CFArrayGetTypeID() {
            return Vec::new();
        }
        let count = CFArrayGetCount(arr.as_ptr()).max(0) as usize;
        let limit = count.min(max_items);
        let ax_tid = AXUIElementGetTypeID();
        let mut out = Vec::with_capacity(limit);
        for i in 0..limit {
            let item = CFArrayGetValueAtIndex(arr.as_ptr(), i as CFIndex);
            if !item.is_null()
                && CFGetTypeID(item) == ax_tid
                && let Some(retained) = CfRef::from_borrowed(item)
            {
                ax_apply_messaging_timeout(retained.as_ptr());
                out.push(retained);
            }
        }
        out
    }
}

/// Queries `kAXSheetsAttribute` (`"AXSheets"`) on a window or overlay element so attached
/// modal sheets (such as recurrence, Save, or Print sheets) are discovered directly.
fn ax_sheets_for_element(elem: AXUIElementRef) -> Vec<CfRef> {
    ax_elements_from_array_attr(elem, "AXSheets", 8)
}

/// Discovers open modal sheets and overlay roots (`AXSheet`, `AXPopover`, `AXDialog`, `AXMenu`,
/// `AXSystemDialog`, `AXFloatingWindow`) in priority order, bounded by `deadline`:
/// 1. Modal sheets attached to `main_window` via `kAXSheetsAttribute` (`AXSheets`).
/// 2. Direct `AXSheet` / `AXPopover` / `AXDialog` / `AXMenu` children of `main_window` (plus any
///    nested `AXSheets` attached to them).
/// 3. App-level overlay windows in `AXWindows` (and their `AXSheets`), excluding `main_window`.
/// 4. Direct overlay children of `AXApplication`.
fn ax_overlay_roots_for_app(
    app_elem: AXUIElementRef,
    main_window: Option<AXUIElementRef>,
    deadline: Instant,
) -> Vec<CfRef> {
    let mut overlays: Vec<CfRef> = Vec::new();
    if Instant::now() >= deadline {
        return overlays;
    }
    ax_apply_messaging_timeout(app_elem);
    if let Some(main) = main_window {
        ax_apply_messaging_timeout(main);
    }
    let push_unique = |overlays: &mut Vec<CfRef>, cand: CfRef| {
        if let Some(main) = main_window
            && unsafe { CFEqual(cand.as_ptr(), main) }
        {
            return;
        }
        if overlays
            .iter()
            .any(|seen| unsafe { CFEqual(cand.as_ptr(), seen.as_ptr()) })
        {
            return;
        }
        ax_apply_messaging_timeout(cand.as_ptr());
        overlays.push(cand);
    };

    if let Some(main) = main_window {
        // Priority 1: explicit AXSheets attached to the focused window.
        for sheet in ax_sheets_for_element(main) {
            if Instant::now() >= deadline {
                return overlays;
            }
            ax_apply_messaging_timeout(sheet.as_ptr());
            for nested in ax_sheets_for_element(sheet.as_ptr()) {
                if Instant::now() >= deadline {
                    return overlays;
                }
                ax_apply_messaging_timeout(nested.as_ptr());
                push_unique(&mut overlays, nested);
            }
            push_unique(&mut overlays, sheet);
        }

        if Instant::now() >= deadline {
            return overlays;
        }

        // Priority 2: direct overlay children (AXSheet, AXPopover, AXDialog, AXMenu) on the
        // focused window, which AppKit often appends after the main window content view.
        for child in ax_elements_from_array_attr(main, "AXChildren", 64) {
            if Instant::now() >= deadline {
                return overlays;
            }
            ax_apply_messaging_timeout(child.as_ptr());
            let role = ax_attr_string(child.as_ptr(), "AXRole").unwrap_or_default();
            if Instant::now() >= deadline {
                return overlays;
            }
            let subrole = ax_attr_string(child.as_ptr(), "AXSubrole").filter(|s| !s.is_empty());
            if crate::is_popup_container_role(&role, subrole.as_deref()) {
                if Instant::now() >= deadline {
                    push_unique(&mut overlays, child);
                    return overlays;
                }
                for nested in ax_sheets_for_element(child.as_ptr()) {
                    ax_apply_messaging_timeout(nested.as_ptr());
                    push_unique(&mut overlays, nested);
                }
                push_unique(&mut overlays, child);
            }
        }
    }

    if Instant::now() >= deadline {
        return overlays;
    }

    // Priority 3: app-level overlay windows in AXWindows (and any AXSheets attached to them).
    for item in ax_elements_from_array_attr(app_elem, "AXWindows", 8) {
        if Instant::now() >= deadline {
            return overlays;
        }
        if let Some(main) = main_window
            && unsafe { CFEqual(item.as_ptr(), main) }
        {
            continue;
        }
        ax_apply_messaging_timeout(item.as_ptr());
        for sheet in ax_sheets_for_element(item.as_ptr()) {
            ax_apply_messaging_timeout(sheet.as_ptr());
            push_unique(&mut overlays, sheet);
        }
        if Instant::now() >= deadline {
            return overlays;
        }
        let role = ax_attr_string(item.as_ptr(), "AXRole").unwrap_or_default();
        if Instant::now() >= deadline {
            return overlays;
        }
        let subrole = ax_attr_string(item.as_ptr(), "AXSubrole").filter(|s| !s.is_empty());
        if crate::is_popup_container_role(&role, subrole.as_deref()) {
            push_unique(&mut overlays, item);
        }
    }

    if Instant::now() >= deadline {
        return overlays;
    }

    // Priority 4: direct overlay children of AXApplication (e.g. open AXMenu).
    for item in ax_elements_from_array_attr(app_elem, "AXChildren", 12) {
        if Instant::now() >= deadline {
            return overlays;
        }
        ax_apply_messaging_timeout(item.as_ptr());
        let role = ax_attr_string(item.as_ptr(), "AXRole").unwrap_or_default();
        if matches!(
            role.as_str(),
            "AXMenu" | "AXPopover" | "AXSheet" | "AXDialog"
        ) {
            push_unique(&mut overlays, item);
        }
    }

    overlays
}

fn ax_set_bool_attr(elem: AXUIElementRef, attr: &'static str, value: bool) -> bool {
    let Some(attr_cf) = ax_attr_name_cf(attr) else {
        return false;
    };
    let cf_val = unsafe {
        if value {
            kCFBooleanTrue
        } else {
            kCFBooleanFalse
        }
    };
    unsafe { AXUIElementSetAttributeValue(elem, attr_cf, cf_val) == K_AX_ERROR_SUCCESS }
}

fn ax_first_window_for_app(app_elem: AXUIElementRef) -> Option<CfRef> {
    if let Some(win) = ax_copy_attr(app_elem, "AXMainWindow") {
        return Some(win);
    }
    let windows = ax_copy_attr(app_elem, "AXWindows")?;
    unsafe {
        if CFGetTypeID(windows.as_ptr()) != CFArrayGetTypeID() {
            return None;
        }
        let count = CFArrayGetCount(windows.as_ptr()).max(0) as usize;
        let mut fallback: Option<CfRef> = None;
        for i in 0..count {
            let item = CFArrayGetValueAtIndex(windows.as_ptr(), i as CFIndex);
            if let Some(retained) = CfRef::from_borrowed(item) {
                if ax_attr_bool(retained.as_ptr(), "AXMinimized") != Some(true) {
                    return Some(retained);
                }
                if fallback.is_none() {
                    fallback = Some(retained);
                }
            }
        }
        fallback
    }
}

/// Verifies that `pid` has a non-minimized, raised, keyboard-focused window.
///
/// Returns `(has_focused_window, did_raise_or_focus)` so callers can add a brief settle pause
/// only when recovery actually had to raise or unminimize a window.
fn ensure_frontmost_window_focused_for_pid(pid: u32) -> (bool, bool) {
    let Some(app_elem) = (unsafe { CfRef::from_owned(AXUIElementCreateApplication(pid as i32)) })
    else {
        return (false, false);
    };
    unsafe {
        AXUIElementSetMessagingTimeout(app_elem.as_ptr(), AX_MESSAGING_TIMEOUT_SECS);
    }

    if let Some(focused_win) = ax_copy_attr(app_elem.as_ptr(), "AXFocusedWindow") {
        let minimized = ax_attr_bool(focused_win.as_ptr(), "AXMinimized") == Some(true);
        let not_main = ax_attr_bool(focused_win.as_ptr(), "AXMain") == Some(false);
        if !minimized && !not_main {
            return (true, false);
        }
        if minimized {
            let _ = ax_set_bool_attr(focused_win.as_ptr(), "AXMinimized", false);
        }
        let _ = ax_set_bool_attr(app_elem.as_ptr(), "AXFrontmost", true);
        let _ = ax_set_bool_attr(focused_win.as_ptr(), "AXMain", true);
        if let Some(raise_cf) = cf_string_from_str("AXRaise") {
            let _ = unsafe { AXUIElementPerformAction(focused_win.as_ptr(), raise_cf.as_ptr()) };
        }
        return (true, true);
    }

    let Some(win) = ax_first_window_for_app(app_elem.as_ptr()) else {
        return (false, false);
    };
    if ax_attr_bool(win.as_ptr(), "AXMinimized") == Some(true) {
        let _ = ax_set_bool_attr(win.as_ptr(), "AXMinimized", false);
    }
    let _ = ax_set_bool_attr(app_elem.as_ptr(), "AXFrontmost", true);
    let _ = ax_set_bool_attr(win.as_ptr(), "AXMain", true);
    if let Some(raise_cf) = cf_string_from_str("AXRaise") {
        let _ = unsafe { AXUIElementPerformAction(win.as_ptr(), raise_cf.as_ptr()) };
    }
    if let Some(attr_cf) = ax_attr_name_cf("AXFocusedWindow") {
        let _ = unsafe { AXUIElementSetAttributeValue(app_elem.as_ptr(), attr_cf, win.as_ptr()) };
    }
    let _ = ax_set_bool_attr(win.as_ptr(), "AXFocused", true);
    (true, true)
}

/// Ensures the frontmost macOS application has a raised, non-minimized, keyboard-focused window.
pub fn ensure_frontmost_window_focused() -> PlatformResult<bool> {
    if !unsafe { AXIsProcessTrusted() } {
        return Err(PlatformError::PermissionDenied(
            "macOS Accessibility permission is required (System Settings > Privacy & Security > Accessibility)".into(),
        ));
    }
    let Some(app) = frontmost_app_via_ax()
        .or_else(frontmost_app_via_window_list)
        .or_else(frontmost_app_via_workspace)
    else {
        return Ok(false);
    };
    let Some(pid) = app.pid else {
        return Ok(false);
    };
    let (focused, _) = ensure_frontmost_window_focused_for_pid(pid);
    Ok(focused)
}

fn truncate_chars(s: String, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s
    } else {
        s.chars().take(max_chars).collect()
    }
}

/// Bounded node, raw-visit, IPC-timeout, and wall-clock time budget for AX tree traversal so
/// huge or busy Electron/web trees never stall `snapshot_tree` or discard partial controls.
#[derive(Debug, Clone, Copy)]
struct AxWalkBudget {
    remaining_nodes: usize,
    remaining_raw_visits: usize,
    deadline: Instant,
    /// Nodes held back for siblings that have not been visited yet, so one huge early child
    /// (for example a long note/file table) can never starve later siblings such as an editor.
    reserved_nodes: usize,
    consecutive_timeouts: usize,
    max_consecutive_timeouts: usize,
    hit_deadline_or_timeout: bool,
}

impl AxWalkBudget {
    #[cfg_attr(not(test), allow(dead_code))]
    fn new(max_nodes: usize, max_raw_visits: usize, time_budget: Duration) -> Self {
        Self::new_with_deadline(max_nodes, max_raw_visits, Instant::now() + time_budget)
    }

    fn new_with_deadline(max_nodes: usize, max_raw_visits: usize, deadline: Instant) -> Self {
        Self {
            remaining_nodes: max_nodes,
            remaining_raw_visits: max_raw_visits,
            deadline,
            reserved_nodes: 0,
            consecutive_timeouts: 0,
            max_consecutive_timeouts: MAX_AX_CONSECUTIVE_TIMEOUTS,
            hit_deadline_or_timeout: false,
        }
    }

    fn deadline(&self) -> Instant {
        self.deadline
    }

    fn is_time_or_ipc_exhausted(&self) -> bool {
        self.consecutive_timeouts >= self.max_consecutive_timeouts
            || Instant::now() >= self.deadline
    }

    fn is_exhausted(&self) -> bool {
        self.remaining_nodes <= self.reserved_nodes
            || self.remaining_raw_visits == 0
            || self.is_time_or_ipc_exhausted()
    }

    fn try_consume_raw(&mut self) -> bool {
        if self.is_exhausted() {
            if self.is_time_or_ipc_exhausted() {
                self.hit_deadline_or_timeout = true;
            }
            return false;
        }
        self.remaining_raw_visits -= 1;
        true
    }

    fn consume_node(&mut self) {
        self.remaining_nodes = self.remaining_nodes.saturating_sub(1);
    }

    fn record_ipc_timeout(&mut self) {
        self.consecutive_timeouts = self.consecutive_timeouts.saturating_add(1);
        self.hit_deadline_or_timeout = true;
    }

    fn record_ipc_success(&mut self) {
        self.consecutive_timeouts = 0;
    }

    fn hit_deadline(&self) -> bool {
        self.hit_deadline_or_timeout || self.is_time_or_ipc_exhausted()
    }
}

struct AxWalkContext<'a> {
    max_depth: usize,
    budget: AxWalkBudget,
    next_id: u32,
    /// Bounds of the root window being walked, used to prune offscreen list rows.
    window_bounds: Option<RectF>,
    /// Overlay roots already walked at higher priority (e.g. `AXSheet`, `AXPopover`), skipped
    /// when later walking parent windows or popovers to avoid duplicate subtrees.
    skip_elements: &'a [CfRef],
    skip_count: usize,
    cache: &'a mut HashMap<u32, CachedAxElement>,
}

impl AxWalkContext<'_> {
    fn should_skip(&self, elem: AXUIElementRef) -> bool {
        self.skip_elements[..self.skip_count]
            .iter()
            .any(|seen| unsafe { CFEqual(elem, seen.as_ptr()) })
    }
}

/// Roles that represent a row/cell inside a list, table, or outline.
fn ax_is_row_like_role(role: &str) -> bool {
    matches!(role, "AXRow" | "AXCell" | "AXOutlineRow" | "AXTableRow")
}

fn ax_rects_intersect(a: RectF, b: RectF) -> bool {
    a.x < b.right() && a.right() > b.x && a.y < b.bottom() && a.bottom() > b.y
}

/// Returns `true` when a list/table row lies completely outside the visible window bounds, so
/// descending into it would only burn node/time budget on content the user cannot see.
fn ax_row_is_offscreen(
    role: &str,
    bounds: RectF,
    focused: bool,
    window_bounds: Option<RectF>,
) -> bool {
    if focused || !ax_is_row_like_role(role) {
        return false;
    }
    let Some(win) = window_bounds else {
        return false;
    };
    let valid = |r: RectF| {
        r.x.is_finite()
            && r.y.is_finite()
            && r.width.is_finite()
            && r.height.is_finite()
            && r.width > 0.0
            && r.height > 0.0
    };
    if !valid(win) || !valid(bounds) {
        return false;
    }
    let expanded = RectF::new(
        win.x - AX_OFFSCREEN_ROW_MARGIN,
        win.y - AX_OFFSCREEN_ROW_MARGIN,
        win.width + AX_OFFSCREEN_ROW_MARGIN * 2.0,
        win.height + AX_OFFSCREEN_ROW_MARGIN * 2.0,
    );
    !ax_rects_intersect(bounds, expanded)
}

/// Clamps `bounds` to the visible portion inside `window_bounds`.
///
/// AppKit reports document-sized frames for views hosted in a scroll area (for example a multi-page
/// `AXTextArea` in TextEdit), so the raw bounds center can sit far offscreen. When a node partially
/// intersects the window, returning the intersection keeps its center clickable; nodes wholly
/// outside the window keep their raw bounds so offscreen scrolling targets remain identifiable.
fn clamp_bounds_to_window(bounds: RectF, window_bounds: Option<RectF>) -> RectF {
    let valid = |r: RectF| {
        r.x.is_finite()
            && r.y.is_finite()
            && r.width.is_finite()
            && r.height.is_finite()
            && r.width > 0.0
            && r.height > 0.0
    };
    let Some(window) = window_bounds.filter(|w| valid(*w)) else {
        return bounds;
    };
    if !valid(bounds) {
        return bounds;
    }
    let min_x = bounds.x.max(window.x);
    let min_y = bounds.y.max(window.y);
    let max_x = bounds.right().min(window.right());
    let max_y = bounds.bottom().min(window.bottom());
    let width = max_x - min_x;
    let height = max_y - min_y;
    if width > 0.0 && height > 0.0 {
        RectF::new(min_x, min_y, width, height)
    } else {
        bounds
    }
}

/// Child fetch cap per container role. Table/outline/list containers may hold hundreds of rows;
/// the larger cap keeps visible rows reachable when the list is scrolled down.
fn ax_child_limit_for_role(role: &str) -> usize {
    match role {
        "AXTable" | "AXOutline" | "AXList" => MAX_AX_TABLE_CHILDREN_PER_NODE,
        _ => MAX_AX_CHILDREN_PER_NODE,
    }
}

/// Picks the most specific human-readable label for a segment child inside an `AXDateTimeArea`
/// (e.g. `"month"`, `"day"`, `"year"`, `"hour"`, `"minute"`, `"AM/PM"`), ignoring generic
/// fallback descriptions when a more specific role description, help string, or subrole exists.
fn resolve_datetime_segment_title(
    role_desc: Option<&str>,
    help: Option<&str>,
    subrole: Option<&str>,
) -> Option<String> {
    let is_generic = |s: &str| {
        matches!(
            s.to_ascii_lowercase().as_str(),
            "text field" | "group" | "unknown" | "static text"
        )
    };
    let clean_role_desc = role_desc
        .map(crate::sanitize_ax_label_text)
        .filter(|s| !s.is_empty());
    if let Some(desc) = clean_role_desc.as_ref().filter(|s| !is_generic(s)) {
        return Some(desc.clone());
    }
    if let Some(h) = help
        .map(crate::sanitize_ax_label_text)
        .filter(|s| !s.is_empty() && !is_generic(s))
    {
        return Some(h);
    }
    if let Some(sr) = subrole
        .map(crate::sanitize_ax_label_text)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("AXTextField"))
    {
        return Some(sr.strip_prefix("AX").unwrap_or(&sr).to_string());
    }
    clean_role_desc
}

/// Returns `true` when an `AXDateTimeArea` child segment's current title is missing, generic,
/// or simply duplicates its numeric/meridiem value so enriching it with a semantic segment label
/// (`month`, `day`, `year`, `hour`, `minute`, `AM/PM`) improves targetability.
fn should_enrich_datetime_segment_title(title: &str, value: Option<&str>) -> bool {
    let trimmed = title.trim();
    if trimmed.is_empty() {
        return true;
    }
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "text field" | "group" | "unknown" | "static text"
    ) {
        return true;
    }
    value.is_some_and(|v| trimmed.eq_ignore_ascii_case(v.trim()))
}

fn is_generic_datetime_segment_label(label: &str) -> bool {
    matches!(
        label.trim().to_ascii_lowercase().as_str(),
        "text field" | "group" | "unknown" | "static text"
    )
}

/// Walks every child of `elem`, holding back one node per not-yet-visited sibling so a deep or
/// wide early subtree cannot consume the whole budget before later siblings are reached.
/// For window/overlay containers, any attached `AXSheets` are prepended ahead of `AXChildren`.
fn ax_walk_children(
    elem: AXUIElementRef,
    parent_role: &str,
    child_semantic_depth: usize,
    raw_depth: usize,
    in_popup: bool,
    in_datetime_area: bool,
    ctx: &mut AxWalkContext<'_>,
) -> Vec<AxNode> {
    let mut children = if matches!(
        parent_role,
        "AXWindow" | "AXPopover" | "AXSheet" | "AXDialog"
    ) {
        ax_sheets_for_element(elem)
    } else {
        Vec::new()
    };
    let regular_children = ax_children(elem, ax_child_limit_for_role(parent_role));
    if children.is_empty() {
        children = regular_children;
    } else {
        for child in regular_children {
            let dup = children
                .iter()
                .any(|seen| unsafe { CFEqual(child.as_ptr(), seen.as_ptr()) });
            if !dup {
                children.push(child);
            }
        }
    }
    let total = children.len();
    let mut out = Vec::new();
    for (index, child) in children.iter().enumerate() {
        if ctx.budget.is_exhausted() {
            break;
        }
        let later_siblings = total - index - 1;
        let saved_reserve = ctx.budget.reserved_nodes;
        ctx.budget.reserved_nodes = saved_reserve.saturating_add(later_siblings);
        let walked = walk_ax_element(
            child.as_ptr(),
            child_semantic_depth,
            raw_depth + 1,
            in_popup,
            in_datetime_area,
            ctx,
        );
        ctx.budget.reserved_nodes = saved_reserve;
        out.extend(walked);
    }
    out
}

fn walk_ax_element(
    elem: AXUIElementRef,
    semantic_depth: usize,
    raw_depth: usize,
    in_popup: bool,
    in_datetime_area: bool,
    ctx: &mut AxWalkContext<'_>,
) -> Vec<AxNode> {
    if ctx.should_skip(elem) || raw_depth > MAX_RAW_AX_DEPTH || !ctx.budget.try_consume_raw() {
        return Vec::new();
    }

    let Some(attrs) = ax_read_element_attrs(elem, &mut ctx.budget) else {
        return Vec::new();
    };
    let node_in_popup =
        in_popup || crate::is_popup_container_role(&attrs.role, attrs.subrole.as_deref());
    let raw_bounds = RectF::new(
        attrs.pos.x as f32,
        attrs.pos.y as f32,
        attrs.size.width as f32,
        attrs.size.height as f32,
    );
    if !node_in_popup
        && ax_row_is_offscreen(&attrs.role, raw_bounds, attrs.focused, ctx.window_bounds)
    {
        return Vec::new();
    }
    // Keep reported bounds clickable: views inside a scroll area (e.g. long `AXTextArea`) can
    // extend far past the window; clamp them to the visible window region. Popups, sheets, and
    // open menus are independent overlays that may extend past the main window, so keep their
    // exact screen bounds unclamped.
    let bounds = if node_in_popup {
        raw_bounds
    } else {
        clamp_bounds_to_window(raw_bounds, ctx.window_bounds)
    };
    let actions = if ctx.budget.is_time_or_ipc_exhausted() {
        Vec::new()
    } else {
        ax_action_names(elem)
    };

    let sanitized_value = attrs
        .value
        .map(|v| crate::sanitize_ax_label_text(&v))
        .filter(|v| !v.is_empty());

    let mut candidate = AxNode {
        id: 0,
        role: attrs.role,
        subrole: attrs.subrole,
        title: attrs.title,
        value: sanitized_value,
        placeholder: attrs.placeholder,
        url: attrs.url,
        dom_id: attrs.dom_id,
        bounds,
        enabled: attrs.enabled,
        focused: attrs.focused,
        in_popup: node_in_popup,
        actions,
        children: Vec::new(),
    };

    if candidate.role == "AXSlider" {
        let min_val = ax_attr_value_text(elem, "AXMinValue");
        let max_val = ax_attr_value_text(elem, "AXMaxValue");
        if let Some(formatted) = crate::format_slider_value(
            candidate.value.as_deref(),
            min_val.as_deref(),
            max_val.as_deref(),
        ) {
            candidate.value = Some(formatted);
        }
    }

    // Enrich date/time segment children directly from their own AX element so month/day/year/
    // hour/minute/AM-PM sub-segments always carry their semantic title alongside their exact
    // individual bounding rect and value (even when wrapped inside transparent AXGroups).
    if in_datetime_area
        && !crate::is_transparent_container_role(&candidate.role)
        && should_enrich_datetime_segment_title(&candidate.title, candidate.value.as_deref())
    {
        let role_desc = ax_attr_string(elem, "AXRoleDescription");
        let resolved = resolve_datetime_segment_title(
            role_desc.as_deref(),
            attrs.help.as_deref(),
            candidate.subrole.as_deref(),
        );
        if let Some(seg_title) = resolved
            .as_ref()
            .filter(|s| !is_generic_datetime_segment_label(s))
        {
            candidate.title = truncate_chars(seg_title.clone(), MAX_AX_VALUE_CHARS);
        } else if candidate
            .value
            .as_deref()
            .is_some_and(|v| v.eq_ignore_ascii_case("am") || v.eq_ignore_ascii_case("pm"))
        {
            candidate.title = "AM/PM".to_string();
        } else if candidate.title.is_empty()
            && let Some(seg_title) = resolved
        {
            candidate.title = truncate_chars(seg_title, MAX_AX_VALUE_CHARS);
        }
    }

    // Retain unlabeled interactive controls (buttons, links, menu/pop-up buttons, checkboxes,
    // radio buttons, switches, text fields, sliders, date/time areas) when they have valid
    // on-screen bounds (w >= 8 && h >= 8, or major axis >= 8 for sliders), resolving AXHelp /
    // AXRoleDescription or a clean role fallback when AXTitle and AXDescription are empty.
    if crate::is_unlabeled_interactive_input_role(&candidate.role) && candidate.title.is_empty() {
        if let Some(help) = attrs.help.as_ref().filter(|s| !s.is_empty()) {
            candidate.title = help.clone();
        } else {
            let has_other_metadata = candidate.placeholder.is_some()
                || candidate.value.is_some()
                || candidate.url.is_some()
                || candidate.dom_id.is_some()
                || candidate.focused;
            let visible_window = (!node_in_popup).then_some(ctx.window_bounds).flatten();
            let retain_unlabeled = crate::should_retain_unlabeled_interactive_node_in_bounds(
                &candidate,
                visible_window,
            );
            if !has_other_metadata {
                if !retain_unlabeled {
                    return Vec::new();
                }
                if let Some(desc) = ax_attr_string(elem, "AXRoleDescription")
                    .map(|s| crate::sanitize_ax_label_text(&s))
                    .filter(|s| !s.is_empty())
                {
                    candidate.title = truncate_chars(desc, MAX_AX_VALUE_CHARS);
                } else if let Some(fallback) =
                    crate::unlabeled_interactive_fallback_label(&candidate.role)
                {
                    candidate.title = fallback.to_string();
                }
            }
        }
    }

    // Pass-through prune empty layout containers (AXGroup, AXGenericElement, AXScrollArea, etc.)
    // without consuming the semantic node budget or incrementing semantic depth.
    if is_transparent_container_node(&candidate) {
        if semantic_depth >= ctx.max_depth
            || raw_depth >= MAX_RAW_AX_DEPTH
            || ctx.budget.is_exhausted()
        {
            return Vec::new();
        }
        let parent_role = candidate.role.clone();
        return ax_walk_children(
            elem,
            &parent_role,
            semantic_depth,
            raw_depth,
            node_in_popup,
            in_datetime_area,
            ctx,
        );
    }

    ctx.budget.consume_node();
    let id = ctx.next_id;
    ctx.next_id = ctx.next_id.saturating_add(1);
    if let Some(retained) = unsafe { CfRef::from_borrowed(elem) } {
        ctx.cache.insert(
            id,
            CachedAxElement {
                element: retained,
                bounds,
            },
        );
    }

    let is_datetime_area = candidate.role == "AXDateTimeArea";
    let child_in_datetime_area = in_datetime_area || is_datetime_area;
    let mut children = Vec::new();
    let can_descend =
        semantic_depth < ctx.max_depth || (is_datetime_area && raw_depth < MAX_RAW_AX_DEPTH);
    if can_descend && !ctx.budget.is_exhausted() {
        let parent_role = candidate.role.clone();
        children = ax_walk_children(
            elem,
            &parent_role,
            semantic_depth + 1,
            raw_depth,
            node_in_popup,
            child_in_datetime_area,
            ctx,
        );
    }

    let mut node = candidate;
    node.id = id;
    if is_datetime_area
        && !children.is_empty()
        && let Some(summary) = crate::format_datetime_area_summary(&children)
    {
        node.value = Some(summary);
    }
    node.children = children;
    vec![node]
}

fn find_ax_browser_url_recursive(
    elem: AXUIElementRef,
    depth: usize,
    max_depth: usize,
    remaining: &mut usize,
    deadline: Instant,
) -> Option<String> {
    if *remaining == 0 || Instant::now() >= deadline {
        return None;
    }
    *remaining -= 1;

    let role = ax_attr_string(elem, "AXRole").unwrap_or_default();

    // Only read page-level AXURL/AXDocument from web areas or window containers (never AXLink hrefs).
    if matches!(role.as_str(), "AXWebArea" | "AXWindow" | "AXScrollArea") {
        if let Some(url) = ax_attr_string(elem, "AXURL").and_then(|u| normalize_browser_url(&u)) {
            return Some(url);
        }
        if let Some(doc) =
            ax_attr_string(elem, "AXDocument").and_then(|u| normalize_browser_url(&u))
        {
            return Some(doc);
        }
    }

    if matches!(role.as_str(), "AXTextField" | "AXComboBox")
        && let Some(val) = ax_attr_string(elem, "AXValue").and_then(|u| normalize_browser_url(&u))
    {
        return Some(val);
    }

    if depth >= max_depth || *remaining == 0 || Instant::now() >= deadline {
        return None;
    }

    for child in ax_children(elem, MAX_AX_CHILDREN_PER_NODE.min(*remaining)) {
        if *remaining == 0 || Instant::now() >= deadline {
            break;
        }
        if let Some(found) =
            find_ax_browser_url_recursive(child.as_ptr(), depth + 1, max_depth, remaining, deadline)
        {
            return Some(found);
        }
    }
    None
}

/// Returns `true` only when the frontmost application is a known web browser whose active tab
/// URL can meaningfully be queried (never matches Finder, Terminal, Discord, Slack, VS Code, etc.).
/// Recursively searches an already-walked AX tree for a page-level `AXWebArea` URL so
/// `snapshot_tree` avoids a redundant second AX traversal when the main walk already found it.
fn find_web_area_url_in_nodes(nodes: &[AxNode]) -> Option<String> {
    for node in nodes {
        if node.role == "AXWebArea"
            && let Some(url) = &node.url
        {
            return Some(url.clone());
        }
        if let Some(found) = find_web_area_url_in_nodes(&node.children) {
            return Some(found);
        }
    }
    None
}

/// Remembers browser app keys whose AppleScript URL query failed (e.g. non-scriptable browser)
/// so subsequent snapshots do not repeatedly spawn a ~70ms failing `osascript` subprocess.
fn unsupported_browser_applescript_apps() -> &'static Mutex<HashSet<String>> {
    static CACHE: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashSet::new()))
}

fn browser_applescript_cache_key(app: &AppInfo) -> String {
    format!(
        "{}|{}",
        app.name.trim().to_ascii_lowercase(),
        app.bundle_id
            .as_deref()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
    )
}

fn is_known_browser(app_name: &str, bundle_id: Option<&str>) -> bool {
    let lower_name = app_name.trim().to_ascii_lowercase();
    let lower_bid = bundle_id.map(|b| b.trim().to_ascii_lowercase());

    matches!(
        lower_name.as_str(),
        "safari"
            | "safari technology preview"
            | "google chrome"
            | "google chrome canary"
            | "google chrome beta"
            | "chromium"
            | "arc"
            | "dia"
            | "brave"
            | "brave browser"
            | "microsoft edge"
            | "vivaldi"
            | "opera"
            | "firefox"
            | "firefox developer edition"
            | "firefox nightly"
            | "zen"
            | "zen browser"
            | "waterfox"
            | "librewolf"
            | "floorp"
            | "tor browser"
            | "orion"
            | "aere"
            | "aere browser"
    ) || lower_bid.as_deref().is_some_and(|b| {
        b.starts_with("com.apple.safari")
            || b.starts_with("com.google.chrome")
            || b.starts_with("org.chromium.chromium")
            || b.starts_with("company.thebrowser.")
            || b.starts_with("com.brave.browser")
            || b.starts_with("com.microsoft.edgemac")
            || b.starts_with("com.vivaldi.vivaldi")
            || b.starts_with("com.operasoftware.opera")
            || b.starts_with("org.mozilla.firefox")
            || b.starts_with("org.mozilla.nightly")
            || b.contains("zen-browser")
            || b.contains("waterfox")
            || b.contains("librewolf")
            || b.contains("floorp")
            || b.starts_with("org.torproject.torbrowser")
            || b.starts_with("com.kagi.kagimacos")
            || b.starts_with("com.aere.browser")
            || b.starts_with("dev.aere.browser")
            || b.starts_with("ai.aere.browser")
    })
}

fn escape_applescript_string(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn browser_applescript_for_app(app_name: &str, bundle_id: Option<&str>) -> Option<String> {
    let lower_name = app_name.to_ascii_lowercase();
    let lower_bid = bundle_id.map(str::to_ascii_lowercase);
    let escaped = escape_applescript_string(app_name);

    let is_safari = lower_name == "safari"
        || lower_name == "safari technology preview"
        || lower_bid
            .as_deref()
            .is_some_and(|b| b.starts_with("com.apple.safari"));

    if is_safari {
        return Some(format!(
            r#"tell application "{escaped}" to if (count of windows) > 0 then return URL of current tab of front window"#
        ));
    }

    let is_chromium_or_aere = matches!(
        lower_name.as_str(),
        "google chrome"
            | "google chrome canary"
            | "chromium"
            | "brave browser"
            | "brave"
            | "microsoft edge"
            | "arc"
            | "vivaldi"
            | "opera"
            | "aere"
            | "aere browser"
    ) || lower_bid.as_deref().is_some_and(|b| {
        b.starts_with("com.google.chrome")
            || b.starts_with("company.thebrowser.browser")
            || b.starts_with("com.brave.browser")
            || b.starts_with("com.microsoft.edgemac")
            || b.starts_with("com.aere.browser")
            || b.starts_with("dev.aere.browser")
            || b.starts_with("ai.aere.browser")
    });

    if is_chromium_or_aere {
        return Some(format!(
            r#"tell application "{escaped}" to if (count of windows) > 0 then return URL of active tab of front window"#
        ));
    }

    None
}

/// Returns `true` only when executing on the macOS main thread with an initialized `NSApplication`.
///
/// Guards AppKit UI FFI calls so headless unit tests on worker threads never trigger
/// Main Thread Checker aborts or uninitialized WindowServer crashes.
fn is_appkit_main_thread_ready() -> bool {
    unsafe { pthread_main_np() != 0 && !NSApp.is_null() }
}

/// Live frontmost-app lookup via `AXUIElementCreateSystemWide()` + `AXFocusedApplication`.
///
/// Unlike `NSWorkspace.sharedWorkspace.frontmostApplication` (which is cached in-process and
/// only refreshes when the main `NSRunLoop` pumps activation notifications), querying the
/// system-wide AX focused application always returns the live frontmost PID from any thread
/// (including headless CLI / MCP / background Tokio runtime threads) in <1 ms with zero
/// Automation prompts.
fn frontmost_app_via_ax() -> Option<AppInfo> {
    unsafe {
        if !AXIsProcessTrusted() {
            return None;
        }
        let sys_raw = AXUIElementCreateSystemWide();
        let sys = CfRef::from_owned(sys_raw)?;
        ax_apply_messaging_timeout(sys.as_ptr());
        let focused = ax_copy_attr(sys.as_ptr(), "AXFocusedApplication")?;
        let app_el = focused.as_ptr() as AXUIElementRef;
        ax_apply_messaging_timeout(app_el);
        let mut pid: i32 = 0;
        if AXUIElementGetPid(app_el, &mut pid) != K_AX_ERROR_SUCCESS || pid <= 0 {
            return None;
        }

        let pool = objc_autoreleasePoolPush();
        let (mut name, bundle_id) = (|| {
            let cls = objc_class(c"NSRunningApplication");
            if cls.is_null() {
                return (None, None);
            }
            let app = msg_send_id_i32(
                cls,
                objc_sel(c"runningApplicationWithProcessIdentifier:"),
                pid,
            );
            if app.is_null() {
                return (None, None);
            }
            let name = {
                let raw = msg_send_id0(app, objc_sel(c"localizedName"));
                if raw.is_null() {
                    None
                } else {
                    cf_string_to_rust(raw as CFTypeRef)
                }
            }
            .map(|n| n.trim().to_string())
            .filter(|n| !n.is_empty());
            let bundle_id = {
                let raw = msg_send_id0(app, objc_sel(c"bundleIdentifier"));
                if raw.is_null() {
                    None
                } else {
                    cf_string_to_rust(raw as CFTypeRef)
                }
            }
            .filter(|b| !b.trim().is_empty());
            (name, bundle_id)
        })();
        objc_autoreleasePoolPop(pool);

        if name.is_none() {
            name = ax_attr_string(app_el, "AXTitle")
                .map(|n| n.trim().to_string())
                .filter(|n| !n.is_empty());
        }

        let name = name?;
        Some(AppInfo {
            name,
            bundle_id,
            pid: Some(pid as u32),
        })
    }
}

/// Live frontmost-app lookup via `CGWindowListCopyWindowInfo` (front-to-back on-screen windows).
///
/// Queries WindowServer directly on every call from any thread in ~1 ms with zero Automation
/// prompts and no stale AppKit cache (unlike `NSWorkspace.frontmostApplication`, which freezes on
/// background threads when the main `NSRunLoop` is not pumping).
fn frontmost_app_via_window_list() -> Option<AppInfo> {
    let list = unsafe {
        CfRef::from_owned(CGWindowListCopyWindowInfo(
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
            K_CG_NULL_WINDOW_ID,
        ))
    }?;

    unsafe {
        if CFGetTypeID(list.as_ptr()) != CFArrayGetTypeID() {
            return None;
        }
        let count = CFArrayGetCount(list.as_ptr()).max(0) as usize;
        let dict_tid = CFDictionaryGetTypeID();
        let bool_tid = CFBooleanGetTypeID();

        for i in 0..count {
            let entry = CFArrayGetValueAtIndex(list.as_ptr(), i as CFIndex);
            if entry.is_null() || CFGetTypeID(entry) != dict_tid {
                continue;
            }
            let layer_val = CFDictionaryGetValue(entry, kCGWindowLayer);
            let layer = cf_number_to_i64(layer_val).unwrap_or(-1);
            if layer != 0 {
                continue;
            }
            let onscreen_val = CFDictionaryGetValue(entry, kCGWindowIsOnscreen);
            if !onscreen_val.is_null()
                && CFGetTypeID(onscreen_val) == bool_tid
                && !CFBooleanGetValue(onscreen_val)
            {
                continue;
            }
            let alpha_val = CFDictionaryGetValue(entry, kCGWindowAlpha);
            if let Some(alpha) = cf_number_to_f64(alpha_val)
                && alpha <= 0.01
            {
                continue;
            }
            let bounds_val = CFDictionaryGetValue(entry, kCGWindowBounds);
            if !bounds_val.is_null() && CFGetTypeID(bounds_val) == dict_tid {
                let mut rect = CGRect {
                    origin: CGPoint { x: 0.0, y: 0.0 },
                    size: CGSize {
                        width: 0.0,
                        height: 0.0,
                    },
                };
                if CGRectMakeWithDictionaryRepresentation(bounds_val, &mut rect)
                    && (rect.size.width < 16.0 || rect.size.height < 16.0)
                {
                    continue;
                }
            }
            let pid_val = CFDictionaryGetValue(entry, kCGWindowOwnerPID);
            let Some(pid_i64) = cf_number_to_i64(pid_val) else {
                continue;
            };
            let Ok(pid_i32) = i32::try_from(pid_i64) else {
                continue;
            };
            if pid_i32 <= 0 {
                continue;
            }
            let owner_name = {
                let raw = CFDictionaryGetValue(entry, kCGWindowOwnerName);
                if raw.is_null() {
                    None
                } else {
                    cf_string_to_rust(raw)
                }
            }
            .map(|n| n.trim().to_string())
            .filter(|n| !n.is_empty());

            let pool = objc_autoreleasePoolPush();
            let (localized_name, bundle_id) = (|| {
                let cls = objc_class(c"NSRunningApplication");
                if cls.is_null() {
                    return (None, None);
                }
                let app = msg_send_id_i32(
                    cls,
                    objc_sel(c"runningApplicationWithProcessIdentifier:"),
                    pid_i32,
                );
                if app.is_null() {
                    return (None, None);
                }
                let name = {
                    let raw = msg_send_id0(app, objc_sel(c"localizedName"));
                    if raw.is_null() {
                        None
                    } else {
                        cf_string_to_rust(raw as CFTypeRef)
                    }
                }
                .map(|n| n.trim().to_string())
                .filter(|n| !n.is_empty());
                let bundle_id = {
                    let raw = msg_send_id0(app, objc_sel(c"bundleIdentifier"));
                    if raw.is_null() {
                        None
                    } else {
                        cf_string_to_rust(raw as CFTypeRef)
                    }
                }
                .filter(|b| !b.trim().is_empty());
                (name, bundle_id)
            })();
            objc_autoreleasePoolPop(pool);

            let Some(name) = localized_name.or(owner_name) else {
                continue;
            };
            return Some(AppInfo {
                name,
                bundle_id,
                pid: Some(pid_i32 as u32),
            });
        }
        None
    }
}

/// Fast, permission-free frontmost-app lookup via `NSWorkspace.sharedWorkspace.frontmostApplication`.
/// Avoids spawning `osascript` (and triggering the System Events Automation consent prompt) for
/// every snapshot; callers fall back to System Events only when this returns `None`.
fn frontmost_app_via_workspace() -> Option<AppInfo> {
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let result = (|| {
            let workspace_cls = objc_class(c"NSWorkspace");
            if workspace_cls.is_null() {
                return None;
            }
            let workspace = msg_send_id0(workspace_cls, objc_sel(c"sharedWorkspace"));
            if workspace.is_null() {
                return None;
            }
            let app = msg_send_id0(workspace, objc_sel(c"frontmostApplication"));
            if app.is_null() {
                return None;
            }
            let name = {
                let raw = msg_send_id0(app, objc_sel(c"localizedName"));
                if raw.is_null() {
                    None
                } else {
                    cf_string_to_rust(raw as CFTypeRef)
                }
            }
            .map(|n| n.trim().to_string())
            .filter(|n| !n.is_empty())?;
            let bundle_id = {
                let raw = msg_send_id0(app, objc_sel(c"bundleIdentifier"));
                if raw.is_null() {
                    None
                } else {
                    cf_string_to_rust(raw as CFTypeRef)
                }
            }
            .filter(|b| !b.trim().is_empty());
            let pid = u32::try_from(msg_send_i320(app, objc_sel(c"processIdentifier"))).ok();
            Some(AppInfo {
                name,
                bundle_id,
                pid,
            })
        })();
        objc_autoreleasePoolPop(pool);
        result
    }
}

unsafe fn objc_class(name: &CStr) -> ObjcClass {
    unsafe { objc_getClass(name.as_ptr()) }
}

unsafe fn objc_sel(name: &CStr) -> ObjcSel {
    unsafe { sel_registerName(name.as_ptr()) }
}

unsafe fn msg_send_id0(receiver: ObjcId, sel: ObjcSel) -> ObjcId {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> ObjcId =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel) }
}

unsafe fn msg_send_id_i32(receiver: ObjcId, sel: ObjcSel, arg: i32) -> ObjcId {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, i32) -> ObjcId =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg) }
}

unsafe fn msg_send_id_f64(receiver: ObjcId, sel: ObjcSel, arg: f64) -> ObjcId {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, f64) -> ObjcId =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg) }
}

unsafe fn msg_send_id_usize(receiver: ObjcId, sel: ObjcSel, arg: usize) -> ObjcId {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, usize) -> ObjcId =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg) }
}

unsafe fn msg_send_id_id(receiver: ObjcId, sel: ObjcSel, arg: ObjcId) -> ObjcId {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId) -> ObjcId =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg) }
}

unsafe fn msg_send_id_f64x4(
    receiver: ObjcId,
    sel: ObjcSel,
    a: f64,
    b: f64,
    c: f64,
    d: f64,
) -> ObjcId {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, f64, f64, f64, f64) -> ObjcId =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, a, b, c, d) }
}

unsafe fn msg_send_id_id_id(receiver: ObjcId, sel: ObjcSel, arg1: ObjcId, arg2: ObjcId) -> ObjcId {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId, ObjcId) -> ObjcId =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg1, arg2) }
}

unsafe fn msg_send_bool_sel(receiver: ObjcId, sel: ObjcSel, arg: ObjcSel) -> bool {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcSel) -> i8 =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg) != 0 }
}

unsafe fn msg_send_bool_id(receiver: ObjcId, sel: ObjcSel, arg: ObjcId) -> bool {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId) -> i8 =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg) != 0 }
}

unsafe fn msg_send_id_id_size(receiver: ObjcId, sel: ObjcSel, arg: ObjcId, size: CGSize) -> ObjcId {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId, CGSize) -> ObjcId =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg, size) }
}

unsafe fn msg_send_i320(receiver: ObjcId, sel: ObjcSel) -> i32 {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> i32 =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel) }
}

unsafe fn msg_send_isize0(receiver: ObjcId, sel: ObjcSel) -> isize {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> isize =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel) }
}

unsafe fn msg_send_usize0(receiver: ObjcId, sel: ObjcSel) -> usize {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> usize =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel) }
}

/// Calls a zero-argument ObjC method returning `BOOL` (`isOpaque`, `hasShadow`, …).
unsafe fn msg_send_bool0(receiver: ObjcId, sel: ObjcSel) -> bool {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> i8 =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel) != 0 }
}

unsafe fn msg_send_void0(receiver: ObjcId, sel: ObjcSel) {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel) =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel) }
}

unsafe fn msg_send_void_id(receiver: ObjcId, sel: ObjcSel, arg: ObjcId) {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId) =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg) }
}

unsafe fn msg_send_void_isize(receiver: ObjcId, sel: ObjcSel, arg: isize) {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, isize) =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg) }
}

unsafe fn msg_send_void_usize(receiver: ObjcId, sel: ObjcSel, arg: usize) {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, usize) =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg) }
}

unsafe fn msg_send_void_bool(receiver: ObjcId, sel: ObjcSel, arg: bool) {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, i8) =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, i8::from(arg)) }
}

unsafe fn msg_send_void_rect_bool(receiver: ObjcId, sel: ObjcSel, rect: CGRect, display: bool) {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, CGRect, i8) =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, rect, i8::from(display)) }
}

unsafe fn objc_window_frame(window: ObjcId) -> CGRect {
    let sel = unsafe { objc_sel(c"frame") };
    #[cfg(target_arch = "x86_64")]
    {
        let f: unsafe extern "C" fn(*mut CGRect, ObjcId, ObjcSel) =
            unsafe { std::mem::transmute(objc_msgSend_stret as *const c_void) };
        let mut out = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: 0.0,
                height: 0.0,
            },
        };
        unsafe { f(&mut out, window, sel) };
        out
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> CGRect =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(window, sel) }
    }
}

/// Calls a zero-argument ObjC method returning an `NSRect` (`bounds`).
unsafe fn objc_view_bounds(view: ObjcId) -> CGRect {
    let sel = unsafe { objc_sel(c"bounds") };
    #[cfg(target_arch = "x86_64")]
    {
        let f: unsafe extern "C" fn(*mut CGRect, ObjcId, ObjcSel) =
            unsafe { std::mem::transmute(objc_msgSend_stret as *const c_void) };
        let mut out = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: 0.0,
                height: 0.0,
            },
        };
        unsafe { f(&mut out, view, sel) };
        out
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> CGRect =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(view, sel) }
    }
}

/// Calls `convertRect:toView:` (`NSRect` + `id` → `NSRect`), used to map the status button's
/// bounds into its window's base coordinate system (`nil` view).
unsafe fn objc_convert_rect_to_view(view: ObjcId, rect: CGRect, target: ObjcId) -> CGRect {
    let sel = unsafe { objc_sel(c"convertRect:toView:") };
    #[cfg(target_arch = "x86_64")]
    {
        let f: unsafe extern "C" fn(*mut CGRect, ObjcId, ObjcSel, CGRect, ObjcId) =
            unsafe { std::mem::transmute(objc_msgSend_stret as *const c_void) };
        let mut out = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: 0.0,
                height: 0.0,
            },
        };
        unsafe { f(&mut out, view, sel, rect, target) };
        out
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, CGRect, ObjcId) -> CGRect =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(view, sel, rect, target) }
    }
}

unsafe fn msg_send_usize_usize(receiver: ObjcId, sel: ObjcSel, arg: usize) -> usize {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, usize) -> usize =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg) }
}

/// Converts a top-left logical [`RectF`] into an AppKit bottom-left [`CGRect`].
fn top_left_to_appkit_rect(display_height: f32, frame: RectF) -> CGRect {
    CGRect {
        origin: CGPoint {
            x: frame.x as f64,
            y: (display_height - frame.y - frame.height) as f64,
        },
        size: CGSize {
            width: frame.width as f64,
            height: frame.height as f64,
        },
    }
}

/// Calls a zero-argument ObjC method returning an `NSRect` (`frame`, `visibleFrame`,
/// `auxiliaryTopLeftArea`, `auxiliaryTopRightArea`).
unsafe fn objc_rect0(receiver: ObjcId, sel: ObjcSel) -> CGRect {
    #[cfg(target_arch = "x86_64")]
    {
        let f: unsafe extern "C" fn(*mut CGRect, ObjcId, ObjcSel) =
            unsafe { std::mem::transmute(objc_msgSend_stret as *const c_void) };
        let mut out = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: 0.0,
                height: 0.0,
            },
        };
        unsafe { f(&mut out, receiver, sel) };
        out
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> CGRect =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel) }
    }
}

/// Calls a zero-argument ObjC method returning `NSEdgeInsets` (`safeAreaInsets`).
unsafe fn objc_edge_insets0(receiver: ObjcId, sel: ObjcSel) -> NSEdgeInsets {
    #[cfg(target_arch = "x86_64")]
    {
        let f: unsafe extern "C" fn(*mut NSEdgeInsets, ObjcId, ObjcSel) =
            unsafe { std::mem::transmute(objc_msgSend_stret as *const c_void) };
        let mut out = NSEdgeInsets {
            top: 0.0,
            left: 0.0,
            bottom: 0.0,
            right: 0.0,
        };
        unsafe { f(&mut out, receiver, sel) };
        out
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> NSEdgeInsets =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel) }
    }
}

/// Calls a zero-argument ObjC method returning `NSPoint` (`+[NSEvent mouseLocation]`).
/// `CGPoint` is 16 bytes (2 × `f64`), which returns in registers on both `aarch64` and `x86_64`.
unsafe fn objc_point0(receiver: ObjcId, sel: ObjcSel) -> CGPoint {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> CGPoint =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel) }
}

/// Last hardware notch geometry observed on the AppKit main thread so off-main-thread callers
/// (e.g. background tasks reading `display_bounds`) receive real notch metrics safely.
fn cached_notch_geometry() -> &'static Mutex<Option<Option<NotchGeometry>>> {
    static CACHED: OnceLock<Mutex<Option<Option<NotchGeometry>>>> = OnceLock::new();
    CACHED.get_or_init(|| Mutex::new(None))
}

/// Reads the hardware notch geometry of a specific `NSScreen` via `safeAreaInsets.top`,
/// `auxiliaryTopLeftArea`, and `auxiliaryTopRightArea` (macOS 12+). Must run on the main thread.
unsafe fn notch_geometry_for_nsscreen(screen: ObjcId) -> Option<NotchGeometry> {
    if screen.is_null() {
        return None;
    }
    unsafe {
        let sel_responds = objc_sel(c"respondsToSelector:");
        let sel_safe_area = objc_sel(c"safeAreaInsets");
        let sel_aux_left = objc_sel(c"auxiliaryTopLeftArea");
        let sel_aux_right = objc_sel(c"auxiliaryTopRightArea");
        if !msg_send_bool_sel(screen, sel_responds, sel_safe_area)
            || !msg_send_bool_sel(screen, sel_responds, sel_aux_left)
            || !msg_send_bool_sel(screen, sel_responds, sel_aux_right)
        {
            return None;
        }

        let frame = objc_rect0(screen, objc_sel(c"frame"));
        let visible = objc_rect0(screen, objc_sel(c"visibleFrame"));
        let safe_area = objc_edge_insets0(screen, sel_safe_area);
        let aux_left = objc_rect0(screen, sel_aux_left);
        let aux_right = objc_rect0(screen, sel_aux_right);

        let left_width = (aux_left.size.width > 0.0 && aux_left.size.height > 0.0)
            .then_some(aux_left.size.width);
        let right_width = (aux_right.size.width > 0.0 && aux_right.size.height > 0.0)
            .then_some(aux_right.size.width);

        let frame_max_y = frame.origin.y + frame.size.height;
        let visible_max_y = visible.origin.y + visible.size.height;
        let menu_bar_height = (frame_max_y - visible_max_y).max(safe_area.top);

        compute_notch_geometry(
            frame.size.width,
            safe_area.top,
            left_width,
            right_width,
            menu_bar_height,
        )
    }
}

/// Queries the real hardware notch width & height from `NSScreen.mainScreen` (falling back to
/// `NSScreen.screens.firstObject`), using `safeAreaInsets.top`, `auxiliaryTopLeftArea`, and
/// `auxiliaryTopRightArea`.
///
/// Safe to call from any thread: off the main thread (or in headless tests without `NSApp`) it
/// returns the last cached main-thread reading (or `None`).
pub fn notch_geometry() -> Option<NotchGeometry> {
    if !is_appkit_main_thread_ready() {
        return cached_notch_geometry()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .flatten();
    }

    let detected = unsafe {
        let pool = objc_autoreleasePoolPush();
        let result = (|| {
            let screen_cls = objc_class(c"NSScreen");
            if screen_cls.is_null() {
                return None;
            }
            let mut screen = msg_send_id0(screen_cls, objc_sel(c"mainScreen"));
            if screen.is_null() {
                let screens = msg_send_id0(screen_cls, objc_sel(c"screens"));
                if !screens.is_null() && msg_send_usize0(screens, objc_sel(c"count")) > 0 {
                    screen = msg_send_id_usize(screens, objc_sel(c"objectAtIndex:"), 0);
                }
            }
            notch_geometry_for_nsscreen(screen)
        })();
        objc_autoreleasePoolPop(pool);
        result
    };

    *cached_notch_geometry()
        .lock()
        .unwrap_or_else(|p| p.into_inner()) = Some(detected);
    detected
}

/// Returns the hardware notch geometry of the primary display (`NSScreen.screens[0]`, matching
/// `CGMainDisplayID()`), falling back to `NSScreen.mainScreen` or the cached value off-thread.
fn primary_screen_notch_geometry() -> Option<NotchGeometry> {
    if !is_appkit_main_thread_ready() {
        return cached_notch_geometry()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .flatten();
    }

    let detected = unsafe {
        let pool = objc_autoreleasePoolPush();
        let result = (|| {
            let screen_cls = objc_class(c"NSScreen");
            if screen_cls.is_null() {
                return None;
            }
            let screens = msg_send_id0(screen_cls, objc_sel(c"screens"));
            let mut screen =
                if !screens.is_null() && msg_send_usize0(screens, objc_sel(c"count")) > 0 {
                    msg_send_id_usize(screens, objc_sel(c"objectAtIndex:"), 0)
                } else {
                    std::ptr::null_mut()
                };
            if screen.is_null() {
                screen = msg_send_id0(screen_cls, objc_sel(c"mainScreen"));
            }
            notch_geometry_for_nsscreen(screen)
        })();
        objc_autoreleasePoolPop(pool);
        result
    };

    *cached_notch_geometry()
        .lock()
        .unwrap_or_else(|p| p.into_inner()) = Some(detected);
    detected
}

/// Returns the current global mouse location `(x, y)` in top-left screen coordinates.
///
/// Uses `NSEvent.mouseLocation` converted via `appkit_point_to_top_left` on the AppKit main
/// thread, and falls back to the thread-safe `CGEventCreate` + `CGEventGetLocation` off-thread.
pub fn mouse_location() -> Option<(f64, f64)> {
    if is_appkit_main_thread_ready() {
        let primary_height = unsafe { CGDisplayBounds(CGMainDisplayID()).size.height };
        if primary_height.is_finite() && primary_height > 0.0 {
            let event_cls = unsafe { objc_class(c"NSEvent") };
            if !event_cls.is_null() {
                let pt = unsafe { objc_point0(event_cls, objc_sel(c"mouseLocation")) };
                if pt.x.is_finite() && pt.y.is_finite() {
                    return Some(appkit_point_to_top_left(pt.x, pt.y, primary_height));
                }
            }
        }
    }

    unsafe {
        let event = CGEventCreate(std::ptr::null());
        if event.is_null() {
            return None;
        }
        let loc = CGEventGetLocation(event);
        CFRelease(event as CFTypeRef);
        if loc.x.is_finite() && loc.y.is_finite() {
            Some((loc.x, loc.y))
        } else {
            None
        }
    }
}

type TrayCallbackFn = Arc<dyn Fn(TrayCommand) + Send + Sync + 'static>;

static TRAY_CALLBACKS: OnceLock<Mutex<HashMap<usize, TrayCallbackFn>>> = OnceLock::new();
static TRAY_TARGET_CLASS: OnceLock<usize> = OnceLock::new();

fn tray_callbacks() -> &'static Mutex<HashMap<usize, TrayCallbackFn>> {
    TRAY_CALLBACKS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Maps a [`TrayCommand`] to its stable macOS `NSMenuItem` integer tag.
/// The direct menu bar click ([`TrayCommand::TogglePopover`]) is dispatched by the status
/// button's action, not by an `NSMenuItem`, so it has no menu tag (`0`).
pub const fn tray_command_to_menu_tag(command: TrayCommand) -> isize {
    match command {
        TrayCommand::ShowHud => MENU_TAG_SHOW_HUD,
        TrayCommand::ToggleHud => MENU_TAG_TOGGLE_HUD,
        TrayCommand::ToggleListen => MENU_TAG_TOGGLE_LISTEN,
        TrayCommand::ToggleLiveDangerously => MENU_TAG_TOGGLE_LIVE_DANGEROUSLY,
        TrayCommand::OpenSettings => MENU_TAG_OPEN_SETTINGS,
        TrayCommand::Quit => MENU_TAG_QUIT,
        TrayCommand::TogglePopover { .. } => 0,
    }
}

/// Maps a macOS `NSMenuItem` integer tag back to its [`TrayCommand`].
pub const fn tray_command_from_menu_tag(tag: isize) -> Option<TrayCommand> {
    match tag {
        MENU_TAG_SHOW_HUD => Some(TrayCommand::ShowHud),
        MENU_TAG_TOGGLE_HUD => Some(TrayCommand::ToggleHud),
        MENU_TAG_TOGGLE_LISTEN => Some(TrayCommand::ToggleListen),
        MENU_TAG_TOGGLE_LIVE_DANGEROUSLY => Some(TrayCommand::ToggleLiveDangerously),
        MENU_TAG_OPEN_SETTINGS => Some(TrayCommand::OpenSettings),
        MENU_TAG_QUIT => Some(TrayCommand::Quit),
        _ => None,
    }
}

/// Formats the disabled status header shown at the top of the macOS menu bar dropdown.
pub fn format_menu_status_header(state: &TrayState) -> String {
    let status = match state.pose {
        CuePose::Resting => "Ready",
        other => tray_pose_label(other),
    };
    if state.live_dangerously {
        format!("Aere Cue · {status} ⚡")
    } else {
        format!("Aere Cue · {status}")
    }
}

/// Returns the dynamic menu item title for toggling voice listening.
pub const fn tray_listen_menu_label(pose: CuePose) -> &'static str {
    match pose {
        CuePose::Listening => "Stop Listening (⌥Space)",
        _ => "Start Listening (⌥Space)",
    }
}

/// Returns the SF Symbol name for the macOS menu bar icon corresponding to `pose`.
pub const fn tray_pose_sf_symbol(pose: CuePose, live_dangerously: bool) -> &'static str {
    match pose {
        CuePose::Resting if live_dangerously => "bolt.circle.fill",
        CuePose::Resting => "sparkles",
        CuePose::Listening => "waveform.circle.fill",
        CuePose::Thinking => "ellipsis.circle",
        CuePose::Acting if live_dangerously => "bolt.circle.fill",
        CuePose::Acting => "play.circle.fill",
        CuePose::Confirming => "questionmark.circle",
        CuePose::Done => "checkmark.circle.fill",
        CuePose::Error => "exclamationmark.triangle.fill",
        CuePose::Paused => "pause.circle",
    }
}

// ---------------------------------------------------------------------------
// Canonical 1:1 Cue menu bar glyph (CoreGraphics-drawn 18×18 pt template NSImage)
// ---------------------------------------------------------------------------

/// Canonical menu bar glyph canvas in points — matches the Swift 18×18 pt
/// `NSImage(size: NSSize(width: 18, height: 18), flipped: true)` drawing canvas.
const CUE_TRAY_ICON_POINTS: f64 = 18.0;
/// Raster scale for the menu bar glyph: 36×36 px for crisp @2x Retina rendering.
const CUE_TRAY_ICON_SCALE: f64 = 2.0;

/// One vector drawing operation of the canonical Cue menu bar glyph, expressed in the exact
/// 18×18 pt top-left (y-down) coordinates used by Swift's `cueMenuBarImage(_:frame:)`.
#[derive(Debug, Clone, PartialEq)]
enum CueIconOp {
    /// Rounded-rectangle outline stroke (the vertical index card).
    StrokeRoundedRect {
        rect: (f64, f64, f64, f64),
        radius: f64,
        line_width: f64,
    },
    /// Straight round-capped line stroke.
    StrokeLine {
        from: (f64, f64),
        to: (f64, f64),
        line_width: f64,
    },
    /// Open round-joined polyline stroke (sound arcs, `?` zigzag).
    StrokePolyline {
        points: Vec<(f64, f64)>,
        line_width: f64,
    },
    /// Quadratic curve stroke (happy `^ ^` eyes).
    StrokeQuad {
        from: (f64, f64),
        control: (f64, f64),
        to: (f64, f64),
        line_width: f64,
    },
    /// Filled oval (awake vertical oval eyes, thought dots, confirmation dot).
    FillOval { rect: (f64, f64, f64, f64) },
    /// Stroked oval ring (acting tap-pulse ring).
    StrokeOval {
        rect: (f64, f64, f64, f64),
        line_width: f64,
    },
}

/// Builds the exact vector drawing operations for the 18×18 pt Cue vertical index-card menu bar
/// glyph in `pose`, mirroring the Swift `cueMenuBarImage` card silhouette, top index-card rule,
/// and per-pose expressive eyes/accessories:
///
/// - Card: rounded rect `(3, 2, 11, 14)` r=2, stroke 1.4; top rule `(3.6, 5) → (13.4, 5)` w=1.3.
/// - Resting: awake vertical oval eyes `(5.4, 8, 2.2, 3.3)` + `(9.3, 8, 2.2, 3.3)`.
/// - Listening: awake ovals + two `) )` sound arcs beside the card.
/// - Thinking: awake ovals + two rising thought dots at top-right.
/// - Acting: awake ovals + tap-pulse ring at bottom-right + left motion tick.
/// - Confirming: awake ovals + upright `!` perk mark at top-right.
/// - Done: joyful `^ ^` eyes (no mouth).
/// - Error: puzzled asymmetric eyes + `?` zigzag mark.
/// - Paused: soft closed-eye lines `— —`.
fn cue_tray_icon_ops(pose: CuePose) -> Vec<CueIconOp> {
    use CueIconOp::{
        FillOval, StrokeLine, StrokeOval, StrokePolyline, StrokeQuad, StrokeRoundedRect,
    };

    let mut ops = vec![
        // Vertical rounded Cue index card silhouette.
        StrokeRoundedRect {
            rect: (3.0, 2.0, 11.0, 14.0),
            radius: 2.0,
            line_width: 1.4,
        },
        // Top index-card rule.
        StrokeLine {
            from: (3.6, 5.0),
            to: (13.4, 5.0),
            line_width: 1.3,
        },
    ];

    // Eyes (mouthless — all expression comes from the eyes).
    match pose {
        CuePose::Resting
        | CuePose::Listening
        | CuePose::Thinking
        | CuePose::Acting
        | CuePose::Confirming => {
            ops.push(FillOval {
                rect: (5.4, 8.0, 2.2, 3.3),
            });
            ops.push(FillOval {
                rect: (9.3, 8.0, 2.2, 3.3),
            });
        }
        CuePose::Done => {
            // Happy upward arches `^ ^` matching CueMark's happy eyes (eyeW 2.2, eyeH 3.3).
            for center_x in [6.5, 10.4] {
                ops.push(StrokeQuad {
                    from: (center_x - 0.925, 9.915),
                    control: (center_x, 8.66),
                    to: (center_x + 0.925, 9.915),
                    line_width: 1.3,
                });
            }
        }
        CuePose::Paused => {
            // Soft closed sleepy eyes `— —` from the Swift sleeping menu bar glyph.
            ops.push(StrokeLine {
                from: (5.2, 10.0),
                to: (7.7, 10.0),
                line_width: 1.3,
            });
            ops.push(StrokeLine {
                from: (9.1, 10.0),
                to: (11.6, 10.0),
                line_width: 1.3,
            });
        }
        CuePose::Error => {
            // Puzzled asymmetric eyes: left eye wide, right eye slightly smaller.
            ops.push(FillOval {
                rect: (5.25, 7.85, 2.35, 3.55),
            });
            ops.push(FillOval {
                rect: (9.4, 8.15, 1.95, 2.95),
            });
        }
    }

    // Pose-specific accessory marks from the Swift menu bar icon.
    match pose {
        CuePose::Listening => {
            ops.push(StrokePolyline {
                points: vec![(15.0, 7.0), (16.0, 9.0), (15.0, 11.0)],
                line_width: 1.3,
            });
            ops.push(StrokePolyline {
                points: vec![(16.7, 5.5), (17.7, 9.0), (16.7, 12.5)],
                line_width: 1.0,
            });
        }
        CuePose::Thinking => {
            ops.push(FillOval {
                rect: (14.0, 4.0, 1.5, 1.5),
            });
            ops.push(FillOval {
                rect: (16.0, 2.0, 2.0, 2.0),
            });
        }
        CuePose::Acting => {
            ops.push(StrokeOval {
                rect: (14.0, 12.0, 3.0, 3.0),
                line_width: 1.2,
            });
            ops.push(StrokeLine {
                from: (0.6, 9.0),
                to: (2.0, 9.0),
                line_width: 1.3,
            });
        }
        CuePose::Confirming => {
            // Upright perk mark `!` (alert confirmation cue).
            ops.push(StrokeLine {
                from: (16.0, 3.0),
                to: (16.0, 6.0),
                line_width: 1.3,
            });
            ops.push(FillOval {
                rect: (15.3, 7.0, 1.4, 1.4),
            });
        }
        CuePose::Error => {
            // Hand-drawn `?`-style Scribble zigzag + dot.
            ops.push(StrokePolyline {
                points: vec![(15.0, 4.0), (16.5, 3.0), (17.0, 5.0), (15.8, 6.0)],
                line_width: 1.3,
            });
            ops.push(FillOval {
                rect: (15.2, 7.0, 1.3, 1.3),
            });
        }
        CuePose::Resting | CuePose::Done | CuePose::Paused => {}
    }

    ops
}

fn cg_rect(rect: (f64, f64, f64, f64)) -> CGRect {
    CGRect {
        origin: CGPoint {
            x: rect.0,
            y: rect.1,
        },
        size: CGSize {
            width: rect.2,
            height: rect.3,
        },
    }
}

unsafe fn draw_cue_stroke_polyline(ctx: *mut c_void, points: &[(f64, f64)], line_width: f64) {
    if points.len() < 2 {
        return;
    }
    unsafe {
        let path = CGPathCreateMutable();
        if path.is_null() {
            return;
        }
        CGPathMoveToPoint(path, std::ptr::null(), points[0].0, points[0].1);
        for &(x, y) in &points[1..] {
            CGPathAddLineToPoint(path, std::ptr::null(), x, y);
        }
        CGContextSetLineWidth(ctx, line_width);
        CGContextSetLineCap(ctx, K_CG_LINE_CAP_ROUND);
        CGContextSetLineJoin(ctx, K_CG_LINE_JOIN_ROUND);
        CGContextAddPath(ctx, path);
        CGContextStrokePath(ctx);
        CGPathRelease(path);
    }
}

/// Executes `cue_tray_icon_ops(pose)` in an 18×18 pt CoreGraphics context whose origin is the
/// top-left corner with y increasing downward (matching Swift's flipped `NSImage` drawing).
unsafe fn draw_cue_tray_icon(ctx: *mut c_void, pose: CuePose) {
    unsafe {
        for op in cue_tray_icon_ops(pose) {
            match op {
                CueIconOp::StrokeRoundedRect {
                    rect,
                    radius,
                    line_width,
                } => {
                    let path = CGPathCreateMutable();
                    if path.is_null() {
                        continue;
                    }
                    CGPathAddRoundedRect(path, std::ptr::null(), cg_rect(rect), radius, radius);
                    CGContextSetLineWidth(ctx, line_width);
                    CGContextSetLineCap(ctx, K_CG_LINE_CAP_ROUND);
                    CGContextSetLineJoin(ctx, K_CG_LINE_JOIN_ROUND);
                    CGContextAddPath(ctx, path);
                    CGContextStrokePath(ctx);
                    CGPathRelease(path);
                }
                CueIconOp::StrokeLine {
                    from,
                    to,
                    line_width,
                } => {
                    draw_cue_stroke_polyline(ctx, &[from, to], line_width);
                }
                CueIconOp::StrokePolyline { points, line_width } => {
                    draw_cue_stroke_polyline(ctx, &points, line_width);
                }
                CueIconOp::StrokeQuad {
                    from,
                    control,
                    to,
                    line_width,
                } => {
                    let path = CGPathCreateMutable();
                    if path.is_null() {
                        continue;
                    }
                    CGPathMoveToPoint(path, std::ptr::null(), from.0, from.1);
                    CGPathAddQuadCurveToPoint(
                        path,
                        std::ptr::null(),
                        control.0,
                        control.1,
                        to.0,
                        to.1,
                    );
                    CGContextSetLineWidth(ctx, line_width);
                    CGContextSetLineCap(ctx, K_CG_LINE_CAP_ROUND);
                    CGContextSetLineJoin(ctx, K_CG_LINE_JOIN_ROUND);
                    CGContextAddPath(ctx, path);
                    CGContextStrokePath(ctx);
                    CGPathRelease(path);
                }
                CueIconOp::FillOval { rect } => {
                    let path = CGPathCreateMutable();
                    if path.is_null() {
                        continue;
                    }
                    CGPathAddEllipseInRect(path, std::ptr::null(), cg_rect(rect));
                    CGContextAddPath(ctx, path);
                    CGContextFillPath(ctx);
                    CGPathRelease(path);
                }
                CueIconOp::StrokeOval { rect, line_width } => {
                    let path = CGPathCreateMutable();
                    if path.is_null() {
                        continue;
                    }
                    CGPathAddEllipseInRect(path, std::ptr::null(), cg_rect(rect));
                    CGContextSetLineWidth(ctx, line_width);
                    CGContextAddPath(ctx, path);
                    CGContextStrokePath(ctx);
                    CGPathRelease(path);
                }
            }
        }
    }
}

/// Rasterizes the canonical Cue menu bar glyph for `pose` into a fresh 36×36 px @2x RGBA
/// CoreGraphics bitmap and returns its `CGImageRef` (+1 retained), or null on failure.
unsafe fn render_cue_tray_cgimage(pose: CuePose) -> CFTypeRef {
    let width_px = (CUE_TRAY_ICON_POINTS * CUE_TRAY_ICON_SCALE) as usize;
    let height_px = width_px;
    unsafe {
        let color_space = CGColorSpaceCreateDeviceRGB();
        if color_space.is_null() {
            return std::ptr::null();
        }
        let ctx = CGBitmapContextCreate(
            std::ptr::null_mut(),
            width_px,
            height_px,
            8,
            width_px * 4,
            color_space,
            K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST,
        );
        CGColorSpaceRelease(color_space);
        if ctx.is_null() {
            return std::ptr::null();
        }

        // Flip into an 18×18 pt top-left origin (y down) user space at 2× scale, matching the
        // Swift `NSImage(size: 18×18, flipped: true)` drawing coordinates exactly. The translate
        // is in device pixels (the context is 36×36 px), so it shifts by the full device height.
        CGContextTranslateCTM(ctx, 0.0, CUE_TRAY_ICON_POINTS * CUE_TRAY_ICON_SCALE);
        CGContextScaleCTM(ctx, CUE_TRAY_ICON_SCALE, -CUE_TRAY_ICON_SCALE);
        // Template glyphs are pure black with alpha; AppKit recolors them for the menu bar.
        CGContextSetRGBStrokeColor(ctx, 0.0, 0.0, 0.0, 1.0);
        CGContextSetRGBFillColor(ctx, 0.0, 0.0, 0.0, 1.0);

        draw_cue_tray_icon(ctx, pose);

        let image = CGBitmapContextCreateImage(ctx);
        CGContextRelease(ctx);
        image
    }
}

/// Creates the 18×18 pt template `NSImage` for the Cue menu bar icon in `pose` from the
/// CoreGraphics-rasterized 36×36 px @2x bitmap. Returns a +1 retained `ObjcId`, or null on failure.
unsafe fn create_cue_tray_nsimage(pose: CuePose) -> ObjcId {
    unsafe {
        let cg_image = render_cue_tray_cgimage(pose);
        if cg_image.is_null() {
            return std::ptr::null_mut();
        }
        let image_cls = objc_class(c"NSImage");
        if image_cls.is_null() {
            CGImageRelease(cg_image);
            return std::ptr::null_mut();
        }
        let alloc = msg_send_id0(image_cls, objc_sel(c"alloc"));
        if alloc.is_null() {
            CGImageRelease(cg_image);
            return std::ptr::null_mut();
        }
        let image = msg_send_id_id_size(
            alloc,
            objc_sel(c"initWithCGImage:size:"),
            cg_image as ObjcId,
            CGSize {
                width: CUE_TRAY_ICON_POINTS,
                height: CUE_TRAY_ICON_POINTS,
            },
        );
        CGImageRelease(cg_image);
        if image.is_null() {
            return std::ptr::null_mut();
        }
        msg_send_void_bool(image, objc_sel(c"setTemplate:"), true);
        if let Some(desc_cf) = cf_string_from_str("Cue") {
            msg_send_void_id(
                image,
                objc_sel(c"setAccessibilityDescription:"),
                desc_cf.as_ptr() as ObjcId,
            );
        }
        image
    }
}

unsafe fn activate_app_ignoring_other_apps() {
    let app_cls = unsafe { objc_class(c"NSApplication") };
    if app_cls.is_null() {
        return;
    }
    let app = unsafe { msg_send_id0(app_cls, objc_sel(c"sharedApplication")) };
    if !app.is_null() {
        unsafe { msg_send_void_bool(app, objc_sel(c"activateIgnoringOtherApps:"), true) };
    }
}

unsafe fn terminate_app() {
    let app_cls = unsafe { objc_class(c"NSApplication") };
    if app_cls.is_null() {
        return;
    }
    let app = unsafe { msg_send_id0(app_cls, objc_sel(c"sharedApplication")) };
    if !app.is_null() {
        unsafe { msg_send_void_id(app, objc_sel(c"terminate:"), std::ptr::null_mut()) };
    }
}

unsafe extern "C" fn on_cue_tray_menu_item(this: ObjcId, _cmd: ObjcSel, sender: ObjcId) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if sender.is_null() {
            return;
        }
        let tag = unsafe { msg_send_isize0(sender, objc_sel(c"tag")) };
        let Some(command) = tray_command_from_menu_tag(tag) else {
            return;
        };

        if matches!(
            command,
            TrayCommand::ShowHud | TrayCommand::ToggleHud | TrayCommand::OpenSettings
        ) {
            unsafe { activate_app_ignoring_other_apps() };
        }

        let callback = {
            let guard = tray_callbacks().lock().unwrap();
            guard.get(&(this as usize)).cloned()
        };

        if let Some(cb) = callback {
            cb(command);
        } else if command == TrayCommand::Quit {
            unsafe { terminate_app() };
        }
    }));
}

/// Pure conversion of the status item button's rect (in its window's base coordinates) and that
/// window's AppKit screen frame into the global top-left screen-space bottom-center anchor
/// carried by [`TrayCommand::TogglePopover`].
pub(crate) fn appkit_button_rect_to_anchor(
    button_rect_in_window: CGRect,
    window_frame: CGRect,
    primary_screen_height: f64,
) -> (f64, f64) {
    let anchor_x = window_frame.origin.x
        + button_rect_in_window.origin.x
        + button_rect_in_window.size.width * 0.5;
    let bottom_appkit_y = window_frame.origin.y + button_rect_in_window.origin.y;
    let anchor_y = primary_screen_height - bottom_appkit_y;
    (anchor_x, anchor_y)
}

/// Computes the screen-space bottom-center of `button` via `button.window.frame` (AppKit
/// screen coordinates) plus the button's rect converted into that window's base coordinates.
unsafe fn status_button_popover_anchor(button: ObjcId) -> (f64, f64) {
    if button.is_null() {
        return (0.0, 0.0);
    }
    let window = unsafe { msg_send_id0(button, objc_sel(c"window")) };
    if window.is_null() {
        return (0.0, 0.0);
    }
    let window_frame = unsafe { objc_window_frame(window) };
    if window_frame.size.width <= 0.0 || window_frame.size.height <= 0.0 {
        return (0.0, 0.0);
    }
    let bounds = unsafe { objc_view_bounds(button) };
    let rect_in_window = unsafe { objc_convert_rect_to_view(button, bounds, std::ptr::null_mut()) };
    let primary_height = unsafe { CGDisplayBounds(CGMainDisplayID()) }.size.height;
    appkit_button_rect_to_anchor(rect_in_window, window_frame, primary_height)
}

/// Status item button action: dispatches [`TrayCommand::TogglePopover`] with the button's
/// screen-space bottom-center anchor. No stock `NSMenu` is ever attached or opened.
unsafe extern "C" fn on_cue_tray_button_clicked(this: ObjcId, _cmd: ObjcSel, sender: ObjcId) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (anchor_x, anchor_y) = unsafe { status_button_popover_anchor(sender) };
        let command = TrayCommand::TogglePopover { anchor_x, anchor_y };
        let callback = {
            let guard = tray_callbacks().lock().unwrap();
            guard.get(&(this as usize)).cloned()
        };
        if let Some(cb) = callback {
            cb(command);
        }
    }));
}

fn register_tray_target_class() -> ObjcClass {
    let ptr = *TRAY_TARGET_CLASS.get_or_init(|| unsafe {
        let class_name = c"CueTrayMenuTarget";
        let existing = objc_getClass(class_name.as_ptr());
        if !existing.is_null() {
            return existing as usize;
        }
        let superclass = objc_class(c"NSObject");
        if superclass.is_null() {
            return 0;
        }
        let cls = objc_allocateClassPair(superclass, class_name.as_ptr(), 0);
        if cls.is_null() {
            return 0;
        }
        let sel_click = objc_sel(c"onCueTrayButtonClicked:");
        let imp_click = on_cue_tray_button_clicked as *const c_void;
        let _ = class_addMethod(cls, sel_click, imp_click, c"v@:@".as_ptr());
        let sel = objc_sel(c"onCueTrayMenuItem:");
        let imp = on_cue_tray_menu_item as *const c_void;
        let _ = class_addMethod(cls, sel, imp, c"v@:@".as_ptr());
        objc_registerClassPair(cls);
        cls as usize
    });
    ptr as ObjcClass
}

struct MainThreadTrayUpdate {
    status_item: ObjcId,
    title: String,
    tooltip: String,
    pose: CuePose,
    live_dangerously: bool,
}

unsafe fn apply_tray_ui_on_main_thread(update: &MainThreadTrayUpdate) {
    let title_cf = cf_string_from_str(&update.title);
    let tooltip_cf = cf_string_from_str(&update.tooltip);
    let symbol_cf = cf_string_from_str(tray_pose_sf_symbol(update.pose, update.live_dangerously));

    let button = unsafe { msg_send_id0(update.status_item, objc_sel(c"button")) };
    if !button.is_null() {
        let mut applied_icon = false;

        // 1:1 canonical Cue menu bar glyph: 18×18 pt template NSImage (36×36 px @2x) drawn with
        // CoreGraphics in the active pose — replaces generic SF Symbols / bare text icons.
        let cue_image = unsafe { create_cue_tray_nsimage(update.pose) };
        if !cue_image.is_null() {
            unsafe {
                msg_send_void_id(button, objc_sel(c"setImage:"), cue_image);
                msg_send_void_usize(button, objc_sel(c"setImagePosition:"), NS_IMAGE_LEADING);
                // The button retains the image; drop our +1 create reference.
                msg_send_void0(cue_image, objc_sel(c"release"));
            }
            // Swift parity: `button.title = " Cue"` (with a small bolt suffix in Live Dangerously).
            let compact_title = if update.live_dangerously {
                " Cue ⚡"
            } else {
                " Cue"
            };
            if let Some(compact_cf) = cf_string_from_str(compact_title) {
                unsafe {
                    msg_send_void_id(
                        button,
                        objc_sel(c"setTitle:"),
                        compact_cf.as_ptr() as ObjcId,
                    );
                }
            }
            applied_icon = true;
        }

        // Fallback (only if CoreGraphics/NSImage creation failed): previous SF Symbol path.
        if !applied_icon {
            let image_cls = unsafe { objc_class(c"NSImage") };
            let sym_sel =
                unsafe { objc_sel(c"imageWithSystemSymbolName:accessibilityDescription:") };
            if !image_cls.is_null()
                && unsafe {
                    msg_send_bool_sel(image_cls, objc_sel(c"respondsToSelector:"), sym_sel)
                }
                && let Some(ref sym_name) = symbol_cf
            {
                let desc_ptr = tooltip_cf
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |c| c.as_ptr() as ObjcId);
                let image = unsafe {
                    msg_send_id_id_id(image_cls, sym_sel, sym_name.as_ptr() as ObjcId, desc_ptr)
                };
                if !image.is_null() {
                    unsafe {
                        msg_send_void_bool(image, objc_sel(c"setTemplate:"), true);
                        msg_send_void_id(button, objc_sel(c"setImage:"), image);
                        msg_send_void_usize(
                            button,
                            objc_sel(c"setImagePosition:"),
                            NS_IMAGE_LEADING,
                        );
                    }
                    let compact_title = if update.live_dangerously {
                        " Cue ⚡"
                    } else {
                        " Cue"
                    };
                    if let Some(compact_cf) = cf_string_from_str(compact_title) {
                        unsafe {
                            msg_send_void_id(
                                button,
                                objc_sel(c"setTitle:"),
                                compact_cf.as_ptr() as ObjcId,
                            );
                        }
                    }
                    applied_icon = true;
                }
            }
        }

        if !applied_icon {
            unsafe {
                msg_send_void_id(button, objc_sel(c"setImage:"), std::ptr::null_mut());
            }
            if let Some(ref t) = title_cf {
                unsafe {
                    msg_send_void_id(button, objc_sel(c"setTitle:"), t.as_ptr() as ObjcId);
                }
            }
        }

        if let Some(ref tip) = tooltip_cf {
            unsafe {
                msg_send_void_id(button, objc_sel(c"setToolTip:"), tip.as_ptr() as ObjcId);
            }
        }
    } else if let Some(ref t) = title_cf {
        unsafe {
            msg_send_void_id(
                update.status_item,
                objc_sel(c"setTitle:"),
                t.as_ptr() as ObjcId,
            );
        }
    }
}

unsafe extern "C" fn apply_tray_update_trampoline(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let update = unsafe { Box::from_raw(ctx.cast::<MainThreadTrayUpdate>()) };
    unsafe {
        apply_tray_ui_on_main_thread(&update);
        if !update.status_item.is_null() {
            msg_send_void0(update.status_item, objc_sel(c"release"));
        }
    }
}

struct MainThreadTrayCleanup {
    status_item: ObjcId,
    button_target: ObjcId,
}

unsafe fn cleanup_tray_on_main_thread(cleanup: &MainThreadTrayCleanup) {
    unsafe {
        let sel_release = objc_sel(c"release");
        if !cleanup.status_item.is_null() {
            let button = msg_send_id0(cleanup.status_item, objc_sel(c"button"));
            if !button.is_null() {
                msg_send_void_id(button, objc_sel(c"setTarget:"), std::ptr::null_mut());
                msg_send_void_id(button, objc_sel(c"setAction:"), std::ptr::null_mut());
            }
            let status_bar_cls = objc_class(c"NSStatusBar");
            if !status_bar_cls.is_null() {
                let bar = msg_send_id0(status_bar_cls, objc_sel(c"systemStatusBar"));
                if !bar.is_null() {
                    msg_send_void_id(bar, objc_sel(c"removeStatusItem:"), cleanup.status_item);
                }
            }
            msg_send_void0(cleanup.status_item, sel_release);
        }
        if !cleanup.button_target.is_null() {
            msg_send_void0(cleanup.button_target, sel_release);
        }
    }
}

unsafe extern "C" fn cleanup_tray_trampoline(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let cleanup = unsafe { Box::from_raw(ctx.cast::<MainThreadTrayCleanup>()) };
    unsafe { cleanup_tray_on_main_thread(&cleanup) };
}

/// Native macOS menu bar item backed by `NSStatusBar.systemStatusBar`.
///
/// Clicking the Cue icon dispatches [`TrayCommand::TogglePopover`] with the button's
/// screen-space bottom-center anchor instead of opening a stock `NSMenu`.
///
/// Safely degrades to a tracked no-op when invoked off the main thread or without an active
/// `NSApplication` (for example in headless unit tests).
#[derive(Debug)]
pub struct MacOsStatusItem {
    status_item: ObjcId,
    button_target: ObjcId,
    last_title: Mutex<String>,
    last_tooltip: Mutex<String>,
    last_status_header: Mutex<String>,
    last_live_dangerously: Mutex<bool>,
}

// SAFETY: AppKit handles are only dereferenced on the macOS main thread (directly when
// `is_appkit_main_thread_ready()`, or via `dispatch_async_f` onto `_dispatch_main_q`).
unsafe impl Send for MacOsStatusItem {}
unsafe impl Sync for MacOsStatusItem {}

impl MacOsStatusItem {
    /// Creates a new variable-length menu bar status item via `NSStatusBar.systemStatusBar`.
    pub fn new() -> PlatformResult<Self> {
        Self::with_callback(None)
    }

    /// Creates a new variable-length menu bar status item whose button action dispatches
    /// [`TrayCommand::TogglePopover`] into `callback` through `CueTrayMenuTarget`.
    pub fn with_callback(callback: Option<TrayCallbackFn>) -> PlatformResult<Self> {
        let mut status_item = std::ptr::null_mut();
        let mut button_target = std::ptr::null_mut();

        if is_appkit_main_thread_ready() {
            unsafe {
                let status_bar_cls = objc_class(c"NSStatusBar");
                if !status_bar_cls.is_null() {
                    let bar = msg_send_id0(status_bar_cls, objc_sel(c"systemStatusBar"));
                    if !bar.is_null() {
                        let item = msg_send_id_f64(
                            bar,
                            objc_sel(c"statusItemWithLength:"),
                            NS_VARIABLE_STATUS_ITEM_LENGTH,
                        );
                        if !item.is_null() {
                            let _ = msg_send_id0(item, objc_sel(c"retain"));
                            status_item = item;
                        }
                    }
                }

                if !status_item.is_null() {
                    let target_cls = register_tray_target_class();
                    if !target_cls.is_null() {
                        let alloc = msg_send_id0(target_cls, objc_sel(c"alloc"));
                        if !alloc.is_null() {
                            button_target = msg_send_id0(alloc, objc_sel(c"init"));
                        }
                    }

                    if !button_target.is_null() {
                        if let Some(cb) = callback {
                            tray_callbacks()
                                .lock()
                                .unwrap()
                                .insert(button_target as usize, cb);
                        }
                        let button = msg_send_id0(status_item, objc_sel(c"button"));
                        if !button.is_null() {
                            let sel_action = objc_sel(c"onCueTrayButtonClicked:");
                            msg_send_void_id(button, objc_sel(c"setTarget:"), button_target);
                            msg_send_void_id(button, objc_sel(c"setAction:"), sel_action as ObjcId);
                            let mask = NS_EVENT_MASK_LEFT_MOUSE_UP | NS_EVENT_MASK_RIGHT_MOUSE_UP;
                            let _ = msg_send_usize_usize(button, objc_sel(c"sendActionOn:"), mask);
                        }
                    }
                }
            }
        }

        let default_state = TrayState::default();
        Ok(Self {
            status_item,
            button_target,
            last_title: Mutex::new(String::new()),
            last_tooltip: Mutex::new(String::new()),
            last_status_header: Mutex::new(format_menu_status_header(&default_state)),
            last_live_dangerously: Mutex::new(false),
        })
    }

    /// Replaces or clears the command callback invoked when the menu bar icon is clicked.
    pub fn set_callback(&self, callback: Option<TrayCallbackFn>) {
        if self.button_target.is_null() {
            return;
        }
        let mut guard = tray_callbacks().lock().unwrap();
        if let Some(cb) = callback {
            guard.insert(self.button_target as usize, cb);
        } else {
            guard.remove(&(self.button_target as usize));
        }
    }

    /// Updates the menu bar item's button icon/title, tooltip, and tracked pose state.
    pub fn apply_state(&self, state: &TrayState) -> PlatformResult<()> {
        let title = format_tray_title(state);
        let tooltip = format_tray_tooltip(state);
        let status_header = format_menu_status_header(state);
        *self.last_title.lock().unwrap() = title.clone();
        *self.last_tooltip.lock().unwrap() = tooltip.clone();
        *self.last_status_header.lock().unwrap() = status_header;
        *self.last_live_dangerously.lock().unwrap() = state.live_dangerously;

        if !self.status_item.is_null() {
            let update = MainThreadTrayUpdate {
                status_item: self.status_item,
                title,
                tooltip,
                pose: state.pose,
                live_dangerously: state.live_dangerously,
            };

            if is_appkit_main_thread_ready() {
                unsafe { apply_tray_ui_on_main_thread(&update) };
            } else if unsafe { !NSApp.is_null() } {
                unsafe {
                    let sel_retain = objc_sel(c"retain");
                    let _ = msg_send_id0(update.status_item, sel_retain);
                    let ctx = Box::into_raw(Box::new(update)).cast::<c_void>();
                    dispatch_async_f(
                        &raw const _dispatch_main_q,
                        ctx,
                        apply_tray_update_trampoline,
                    );
                }
            }
        }

        Ok(())
    }

    /// Returns the most recently formatted menu bar title string.
    pub fn last_title(&self) -> String {
        self.last_title.lock().unwrap().clone()
    }

    /// Returns the most recently formatted hover tooltip string.
    pub fn last_tooltip(&self) -> String {
        self.last_tooltip.lock().unwrap().clone()
    }

    /// Returns the most recently formatted menu status header string.
    pub fn last_status_header(&self) -> String {
        self.last_status_header.lock().unwrap().clone()
    }

    /// Returns the most recently applied `live_dangerously` checkmark state.
    pub fn last_live_dangerously(&self) -> bool {
        *self.last_live_dangerously.lock().unwrap()
    }
}

impl Drop for MacOsStatusItem {
    fn drop(&mut self) {
        if !self.button_target.is_null() {
            tray_callbacks()
                .lock()
                .unwrap()
                .remove(&(self.button_target as usize));
        }

        let has_native_handles = !self.status_item.is_null() || !self.button_target.is_null();

        if has_native_handles {
            let cleanup = MainThreadTrayCleanup {
                status_item: self.status_item,
                button_target: self.button_target,
            };

            if is_appkit_main_thread_ready() {
                unsafe { cleanup_tray_on_main_thread(&cleanup) };
            } else if unsafe { !NSApp.is_null() } {
                unsafe {
                    let ctx = Box::into_raw(Box::new(cleanup)).cast::<c_void>();
                    dispatch_async_f(&raw const _dispatch_main_q, ctx, cleanup_tray_trampoline);
                }
            }
        }

        self.status_item = std::ptr::null_mut();
        self.button_target = std::ptr::null_mut();
    }
}

/// Auxiliary / non-HUD window titles that must NEVER be stripped of their titlebar or moved
/// to the top notch by `apply_to_front_app_windows`.
const NON_HUD_WINDOW_TITLES: &[&str] = &["Aere Cue Menu", "Cue Settings", "Welcome to Cue"];

unsafe fn ns_window_title_bytes<'a>(win: ObjcId) -> Option<&'a [u8]> {
    unsafe {
        let ns_title = msg_send_id0(win, objc_sel(c"title"));
        if ns_title.is_null() {
            return None;
        }
        let utf8 = msg_send_id0(ns_title, objc_sel(c"UTF8String"));
        if utf8.is_null() {
            return None;
        }
        Some(CStr::from_ptr(utf8.cast::<c_char>()).to_bytes())
    }
}

/// Styles and positions ONLY the floating HUD `NSWindow` matching `title`, flush against `y = 0`
/// centered under the hardware notch (or top-center menu bar on non-notched displays) without
/// activating the app or stealing keyboard focus.
pub fn position_hud_window_by_title(
    title: &str,
    width: f32,
    height: f32,
    notch_attached: bool,
) -> PlatformResult<bool> {
    if title.is_empty() || !is_appkit_main_thread_ready() {
        return Ok(false);
    }
    let platform = MacOsPlatform::new();
    let display = platform.display_bounds()?;
    let hints = OverlayHints {
        always_on_top: true,
        non_activating: true,
        notch_attached,
        ..OverlayHints::default()
    };
    let placement = compute_overlay_placement(&display, width, height, &hints);
    let appkit_rect = top_left_to_appkit_rect(display.bounds.height, placement.frame);
    let expected = title.as_bytes();

    unsafe {
        let app_cls = objc_class(c"NSApplication");
        if app_cls.is_null() {
            return Ok(false);
        }
        let app = msg_send_id0(app_cls, objc_sel(c"sharedApplication"));
        if app.is_null() {
            return Ok(false);
        }
        let windows = msg_send_id0(app, objc_sel(c"windows"));
        if windows.is_null() {
            return Ok(false);
        }

        let count = msg_send_usize0(windows, objc_sel(c"count"));
        let sel_object_at = objc_sel(c"objectAtIndex:");
        let sel_is_kind = objc_sel(c"isKindOfClass:");
        let sel_style_mask = objc_sel(c"styleMask");
        let sel_set_style_mask = objc_sel(c"setStyleMask:");
        let sel_set_level = objc_sel(c"setLevel:");
        let sel_set_behavior = objc_sel(c"setCollectionBehavior:");
        let sel_set_opaque = objc_sel(c"setOpaque:");
        let sel_set_background_color = objc_sel(c"setBackgroundColor:");
        let sel_set_has_shadow = objc_sel(c"setHasShadow:");
        let sel_set_hides_on_deactivate = objc_sel(c"setHidesOnDeactivate:");
        let sel_set_title_vis = objc_sel(c"setTitleVisibility:");
        let sel_set_titlebar_transparent = objc_sel(c"setTitlebarAppearsTransparent:");
        let sel_set_movable_bg = objc_sel(c"setMovableByWindowBackground:");
        let sel_set_ignores_mouse = objc_sel(c"setIgnoresMouseEvents:");
        let sel_content_view = objc_sel(c"contentView");
        let sel_set_wants_layer = objc_sel(c"setWantsLayer:");
        let sel_layer = objc_sel(c"layer");
        let sel_std_btn = objc_sel(c"standardWindowButton:");
        let sel_set_hidden = objc_sel(c"setHidden:");
        let sel_set_frame = objc_sel(c"setFrame:display:");

        let panel_cls = objc_class(c"NSPanel");
        let color_cls = objc_class(c"NSColor");
        let clear_ns_color = if color_cls.is_null() {
            std::ptr::null_mut()
        } else {
            msg_send_id0(color_cls, objc_sel(c"clearColor"))
        };

        let mut matched = false;
        for idx in 0..count {
            let win = msg_send_id_usize(windows, sel_object_at, idx);
            if win.is_null() || ns_window_title_bytes(win) != Some(expected) {
                continue;
            }
            let is_panel = !panel_cls.is_null() && msg_send_bool_id(win, sel_is_kind, panel_cls);
            let target_mask = hud_borderless_style_mask(is_panel);
            if msg_send_usize0(win, sel_style_mask) != target_mask {
                msg_send_void_usize(win, sel_set_style_mask, target_mask);
            }

            msg_send_void_bool(win, sel_set_opaque, false);
            if !clear_ns_color.is_null() {
                msg_send_void_id(win, sel_set_background_color, clear_ns_color);
            }
            msg_send_void_bool(win, sel_set_has_shadow, false);
            msg_send_void_bool(win, sel_set_hides_on_deactivate, false);
            msg_send_void_bool(win, sel_set_movable_bg, false);
            msg_send_void_bool(win, sel_set_ignores_mouse, false);
            msg_send_void_isize(win, sel_set_title_vis, NS_WINDOW_TITLE_HIDDEN);
            msg_send_void_bool(win, sel_set_titlebar_transparent, true);

            let content_view = msg_send_id0(win, sel_content_view);
            if !content_view.is_null() {
                msg_send_void_bool(content_view, sel_set_wants_layer, true);
                let layer = msg_send_id0(content_view, sel_layer);
                if !layer.is_null() {
                    let clear_cg = CGColorCreateGenericRGB(0.0, 0.0, 0.0, 0.0);
                    if !clear_cg.is_null() {
                        msg_send_void_id(layer, sel_set_background_color, clear_cg as ObjcId);
                        CFRelease(clear_cg);
                    }
                    msg_send_void_bool(layer, sel_set_opaque, false);
                }
            }

            // Mirror Swift `StatusPillController`: `NSWindow.Level.statusBar + 1` while resting/working.
            let target_level = if notch_attached {
                NS_STATUS_WINDOW_LEVEL + 1
            } else {
                NS_FLOATING_WINDOW_LEVEL
            };
            msg_send_void_isize(win, sel_set_level, target_level);
            msg_send_void_usize(
                win,
                sel_set_behavior,
                FLOATING_HUD_COLLECTION_BEHAVIOR | NS_WINDOW_COLLECTION_BEHAVIOR_IGNORES_CYCLE,
            );

            for btn_kind in [
                NS_WINDOW_CLOSE_BUTTON,
                NS_WINDOW_MINIATURIZE_BUTTON,
                NS_WINDOW_ZOOM_BUTTON,
            ] {
                let btn = msg_send_id_usize(win, sel_std_btn, btn_kind);
                if !btn.is_null() {
                    msg_send_void_bool(btn, sel_set_hidden, true);
                }
            }

            let current_frame = objc_window_frame(win);
            let frame_differs = (current_frame.origin.x - appkit_rect.origin.x).abs() > 0.5
                || (current_frame.origin.y - appkit_rect.origin.y).abs() > 0.5
                || (current_frame.size.width - appkit_rect.size.width).abs() > 0.5
                || (current_frame.size.height - appkit_rect.size.height).abs() > 0.5;
            if frame_differs {
                msg_send_void_rect_bool(win, sel_set_frame, appkit_rect, true);
            }
            matched = true;
        }
        Ok(matched)
    }
}

/// Returns the AppKit `NSAppearanceName` identifier matching Cue's light/dark theme.
pub(crate) const fn ns_appearance_name(is_dark: bool) -> &'static str {
    if is_dark {
        "NSAppearanceNameDarkAqua"
    } else {
        "NSAppearanceNameAqua"
    }
}

/// Applies the native macOS window appearance, transparent titlebar, and sRGB background color
/// to every open `NSWindow` in `[NSApp windows]` whose title matches `title`.
///
/// Leaves `styleMask` untouched so the standard titlebar strip (traffic lights + title text)
/// stays cleanly above the GPUI content view without overlapping the top tab bar.
pub fn apply_window_titlebar_theme(
    title: &str,
    is_dark: bool,
    bg_rgb: u32,
) -> PlatformResult<bool> {
    if title.is_empty() || !is_appkit_main_thread_ready() {
        return Ok(false);
    }
    let expected = title.as_bytes();
    let (r, g, b) = crate::rgb_u24_to_srgb_components(bg_rgb);
    let Some(appearance_name_cf) = cf_string_from_str(ns_appearance_name(is_dark)) else {
        return Ok(false);
    };

    unsafe {
        let pool = objc_autoreleasePoolPush();
        let matched = (|| {
            let app_cls = objc_class(c"NSApplication");
            if app_cls.is_null() {
                return false;
            }
            let app = msg_send_id0(app_cls, objc_sel(c"sharedApplication"));
            if app.is_null() {
                return false;
            }
            let windows = msg_send_id0(app, objc_sel(c"windows"));
            if windows.is_null() {
                return false;
            }

            let appearance_cls = objc_class(c"NSAppearance");
            let appearance = if appearance_cls.is_null() {
                std::ptr::null_mut()
            } else {
                msg_send_id_id(
                    appearance_cls,
                    objc_sel(c"appearanceNamed:"),
                    appearance_name_cf.as_ptr() as ObjcId,
                )
            };

            let color_cls = objc_class(c"NSColor");
            let bg_color = if color_cls.is_null() {
                std::ptr::null_mut()
            } else {
                msg_send_id_f64x4(
                    color_cls,
                    objc_sel(c"colorWithSRGBRed:green:blue:alpha:"),
                    r,
                    g,
                    b,
                    1.0,
                )
            };

            let count = msg_send_usize0(windows, objc_sel(c"count"));
            let sel_object_at = objc_sel(c"objectAtIndex:");
            let sel_set_appearance = objc_sel(c"setAppearance:");
            let sel_set_titlebar_transparent = objc_sel(c"setTitlebarAppearsTransparent:");
            let sel_set_background_color = objc_sel(c"setBackgroundColor:");

            let mut matched = false;
            for idx in 0..count {
                let win = msg_send_id_usize(windows, sel_object_at, idx);
                if win.is_null() || ns_window_title_bytes(win) != Some(expected) {
                    continue;
                }
                if !appearance.is_null() {
                    msg_send_void_id(win, sel_set_appearance, appearance);
                }
                msg_send_void_bool(win, sel_set_titlebar_transparent, true);
                if !bg_color.is_null() {
                    msg_send_void_id(win, sel_set_background_color, bg_color);
                }
                matched = true;
            }
            matched
        })();
        objc_autoreleasePoolPop(pool);
        Ok(matched)
    }
}

/// Promotes or restores all windows owned by the current macOS application (`NSApplication.sharedApplication.windows`)
/// for floating non-activating Dynamic Island / Notch HUD presentation.
pub fn apply_to_front_app_windows(enabled: bool) -> PlatformResult<()> {
    let platform = MacOsPlatform::new();
    let hints = OverlayHints {
        always_on_top: enabled,
        non_activating: enabled,
        notch_attached: enabled,
        ..OverlayHints::default()
    };
    let _ = apply_to_front_app_windows_with_hints(enabled, &hints, &platform)?;
    Ok(())
}

/// Style mask for a seamless borderless floating HUD window, mirroring Swift's
/// `StatusPillPanel(styleMask: [.borderless, .nonactivatingPanel])`:
/// `NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel` for panels and plain
/// borderless (`0`) for regular windows. Zero titled/closable/miniaturizable/resizable bits remain.
fn hud_borderless_style_mask(is_panel: bool) -> usize {
    if is_panel {
        NS_WINDOW_STYLE_MASK_BORDERLESS | NS_WINDOW_STYLE_MASK_NONACTIVATING_PANEL
    } else {
        NS_WINDOW_STYLE_MASK_BORDERLESS
    }
}

/// Fallback titled style mask restored when disabling floating HUD mode for a window that was
/// never promoted by us: a titled panel regains `Titled | FullSizeContentView | NonactivatingPanel`
/// and a standard window regains `Titled | Closable | Miniaturizable | Resizable`.
fn restored_titled_style_mask(is_panel: bool) -> usize {
    if is_panel {
        NS_WINDOW_STYLE_MASK_TITLED
            | NS_WINDOW_STYLE_MASK_FULL_SIZE_CONTENT_VIEW
            | NS_WINDOW_STYLE_MASK_NONACTIVATING_PANEL
    } else {
        NS_WINDOW_STYLE_MASK_TITLED
            | NS_WINDOW_STYLE_MASK_CLOSABLE
            | NS_WINDOW_STYLE_MASK_MINIATURIZABLE
            | NS_WINDOW_STYLE_MASK_RESIZABLE
    }
}

/// Complete pre-HUD chrome of an `NSWindow`, captured the first time the window is promoted so
/// disabling HUD mode restores its exact appearance (style mask, level, shadow, opacity, …).
#[derive(Debug, Clone, Copy, PartialEq)]
struct HudWindowChrome {
    style_mask: usize,
    level: isize,
    collection_behavior: usize,
    opaque: bool,
    has_shadow: bool,
    hides_on_deactivate: bool,
    movable_by_background: bool,
    ignores_mouse: bool,
    title_visibility: isize,
    titlebar_transparent: bool,
}

impl HudWindowChrome {
    /// Sensible titled-window defaults for a window that was never promoted by us.
    fn titled_default(is_panel: bool) -> Self {
        Self {
            style_mask: restored_titled_style_mask(is_panel),
            level: NS_NORMAL_WINDOW_LEVEL,
            collection_behavior: NS_WINDOW_COLLECTION_BEHAVIOR_DEFAULT,
            opaque: true,
            has_shadow: true,
            hides_on_deactivate: false,
            movable_by_background: false,
            ignores_mouse: false,
            title_visibility: NS_WINDOW_TITLE_VISIBLE,
            titlebar_transparent: false,
        }
    }
}

/// Retained ObjC object (e.g. `NSColor` / `CGColor`) owned by [`SavedHudChrome`].
#[derive(Debug)]
struct OwnedObjc(ObjcId);

// SAFETY: CoreFoundation colours and immutable NSColor objects may be retained/released from
// any thread.
unsafe impl Send for OwnedObjc {}

impl Drop for OwnedObjc {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { msg_send_void0(self.0, objc_sel(c"release")) };
            self.0 = std::ptr::null_mut();
        }
    }
}

struct SavedHudChrome {
    chrome: HudWindowChrome,
    /// `NSWindow.backgroundColor` (`NSColor*`, an Objective-C object).
    background_color: Option<OwnedObjc>,
    /// `contentView.layer.backgroundColor` (`CGColorRef`, a CoreFoundation object).
    layer_background_color: Option<CfRef>,
}

/// Pre-HUD chrome saved per promoted window pointer. Entries are pruned whenever a window
/// disappears so a recycled pointer can never inherit stale chrome.
fn saved_hud_chrome() -> &'static Mutex<HashMap<usize, SavedHudChrome>> {
    static SAVED: OnceLock<Mutex<HashMap<usize, SavedHudChrome>>> = OnceLock::new();
    SAVED.get_or_init(|| Mutex::new(HashMap::new()))
}

fn retain_objc(ptr: ObjcId) -> Option<OwnedObjc> {
    if ptr.is_null() {
        None
    } else {
        let retained = unsafe { msg_send_id0(ptr, objc_sel(c"retain")) };
        if retained.is_null() {
            None
        } else {
            Some(OwnedObjc(retained))
        }
    }
}

/// Reads the full current chrome of `win` (must run on the main thread).
unsafe fn read_hud_chrome(win: ObjcId) -> SavedHudChrome {
    unsafe {
        let chrome = HudWindowChrome {
            style_mask: msg_send_usize0(win, objc_sel(c"styleMask")),
            level: msg_send_isize0(win, objc_sel(c"level")),
            collection_behavior: msg_send_usize0(win, objc_sel(c"collectionBehavior")),
            opaque: msg_send_bool0(win, objc_sel(c"isOpaque")),
            has_shadow: msg_send_bool0(win, objc_sel(c"hasShadow")),
            hides_on_deactivate: msg_send_bool0(win, objc_sel(c"hidesOnDeactivate")),
            movable_by_background: msg_send_bool0(win, objc_sel(c"isMovableByWindowBackground")),
            ignores_mouse: msg_send_bool0(win, objc_sel(c"ignoresMouseEvents")),
            title_visibility: msg_send_isize0(win, objc_sel(c"titleVisibility")),
            titlebar_transparent: msg_send_bool0(win, objc_sel(c"titlebarAppearsTransparent")),
        };
        let background_color = retain_objc(msg_send_id0(win, objc_sel(c"backgroundColor")));
        let content_view = msg_send_id0(win, objc_sel(c"contentView"));
        let layer_background_color = if content_view.is_null() {
            None
        } else {
            let layer = msg_send_id0(content_view, objc_sel(c"layer"));
            if layer.is_null() {
                None
            } else {
                // `CALayer.backgroundColor` is a CGColorRef (CoreFoundation), so retain it with
                // CFRetain rather than Objective-C messaging.
                CfRef::from_borrowed(msg_send_id0(layer, objc_sel(c"backgroundColor")))
            }
        };
        SavedHudChrome {
            chrome,
            background_color,
            layer_background_color,
        }
    }
}

struct HudStyleRequest {
    enabled: bool,
    hints: OverlayHints,
    display: DisplayBounds,
}

// SAFETY: the payload is plain copy data consumed on the AppKit main queue.
unsafe impl Send for HudStyleRequest {}

unsafe extern "C" fn apply_hud_style_trampoline(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let request = unsafe { Box::from_raw(ctx.cast::<HudStyleRequest>()) };
    if !is_appkit_main_thread_ready() {
        return;
    }
    let _ = unsafe { apply_hud_style_on_main(request.enabled, &request.hints, &request.display) };
}

fn apply_to_front_app_windows_with_hints(
    enabled: bool,
    hints: &OverlayHints,
    platform: &MacOsPlatform,
) -> PlatformResult<usize> {
    // Headless (no NSApplication) or pre-launch: nothing to restyle.
    if unsafe { NSApp.is_null() } {
        return Ok(0);
    }
    let display = platform.display_bounds()?;
    if is_appkit_main_thread_ready() {
        return Ok(unsafe { apply_hud_style_on_main(enabled, hints, &display) });
    }
    // AppKit window mutation must run on the main thread; marshal the request instead of
    // silently dropping it when callers invoke this from a worker/runtime thread.
    unsafe {
        let request = Box::new(HudStyleRequest {
            enabled,
            hints: *hints,
            display,
        });
        let ctx = Box::into_raw(request).cast::<c_void>();
        dispatch_async_f(&raw const _dispatch_main_q, ctx, apply_hud_style_trampoline);
    }
    Ok(0)
}

/// Applies HUD chrome to every non-status-bar window of the shared `NSApplication`.
/// Must be called on the AppKit main thread with a live `NSApplication`.
unsafe fn apply_hud_style_on_main(
    enabled: bool,
    hints: &OverlayHints,
    display: &DisplayBounds,
) -> usize {
    let mut updated = 0usize;

    unsafe {
        let app_cls = objc_class(c"NSApplication");
        if app_cls.is_null() {
            return 0;
        }
        let app = msg_send_id0(app_cls, objc_sel(c"sharedApplication"));
        if app.is_null() {
            return 0;
        }
        let windows = msg_send_id0(app, objc_sel(c"windows"));
        if windows.is_null() {
            return 0;
        }

        let count = msg_send_usize0(windows, objc_sel(c"count"));
        let sel_object_at = objc_sel(c"objectAtIndex:");
        let sel_is_kind = objc_sel(c"isKindOfClass:");
        let sel_style_mask = objc_sel(c"styleMask");
        let sel_set_style_mask = objc_sel(c"setStyleMask:");
        let sel_set_level = objc_sel(c"setLevel:");
        let sel_set_behavior = objc_sel(c"setCollectionBehavior:");
        let sel_set_opaque = objc_sel(c"setOpaque:");
        let sel_set_background_color = objc_sel(c"setBackgroundColor:");
        let sel_set_has_shadow = objc_sel(c"setHasShadow:");
        let sel_set_hides_on_deactivate = objc_sel(c"setHidesOnDeactivate:");
        let sel_set_title_vis = objc_sel(c"setTitleVisibility:");
        let sel_set_titlebar_transparent = objc_sel(c"setTitlebarAppearsTransparent:");
        let sel_set_movable_bg = objc_sel(c"setMovableByWindowBackground:");
        let sel_set_ignores_mouse = objc_sel(c"setIgnoresMouseEvents:");
        let sel_content_view = objc_sel(c"contentView");
        let sel_set_wants_layer = objc_sel(c"setWantsLayer:");
        let sel_layer = objc_sel(c"layer");
        let sel_std_btn = objc_sel(c"standardWindowButton:");
        let sel_set_hidden = objc_sel(c"setHidden:");
        let sel_set_frame = objc_sel(c"setFrame:display:");

        let panel_cls = objc_class(c"NSPanel");
        let status_bar_window_cls = objc_class(c"NSStatusBarWindow");
        let color_cls = objc_class(c"NSColor");
        let clear_ns_color = if color_cls.is_null() {
            std::ptr::null_mut()
        } else {
            msg_send_id0(color_cls, objc_sel(c"clearColor"))
        };

        let mut alive_windows: HashSet<usize> = HashSet::with_capacity(count);

        for idx in 0..count {
            let win = msg_send_id_usize(windows, sel_object_at, idx);
            if win.is_null() {
                continue;
            }
            // Never touch the menu bar host window (`NSStatusBarWindow`) backing our NSStatusItem:
            // it is not app content, and restyling or moving it would erase the Cue menu bar glyph.
            if !status_bar_window_cls.is_null()
                && msg_send_bool_id(win, sel_is_kind, status_bar_window_cls)
            {
                continue;
            }
            // Never strip chrome from Settings, Onboarding, or the Menu Bar Popover windows.
            if let Some(title_bytes) = ns_window_title_bytes(win)
                && NON_HUD_WINDOW_TITLES
                    .iter()
                    .any(|excluded| excluded.as_bytes() == title_bytes)
            {
                continue;
            }
            alive_windows.insert(win as usize);

            let is_panel = !panel_cls.is_null() && msg_send_bool_id(win, sel_is_kind, panel_cls);

            if enabled {
                let current_frame = objc_window_frame(win);
                let panel_w = if current_frame.size.width > 1.0 {
                    current_frame.size.width as f32
                } else {
                    420.0
                };
                let panel_h = if current_frame.size.height > 1.0 {
                    current_frame.size.height as f32
                } else {
                    88.0
                };

                // Capture the full pre-HUD chrome once so disabling restores it exactly.
                {
                    let mut saved = saved_hud_chrome()
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    saved
                        .entry(win as usize)
                        .or_insert_with(|| read_hud_chrome(win));
                }

                // 1. Strip titled / closable / miniaturizable / resizable / full-size-content bits
                //    down to Swift's exact `StatusPillPanel` mask: [.borderless, .nonactivatingPanel].
                //    Only rewrite when the mask actually differs, so repeated HUD placements never
                //    resign key focus / first responder from GPUI's inline prompt editor.
                let target_mask = hud_borderless_style_mask(is_panel);
                let current_mask = msg_send_usize0(win, sel_style_mask);
                if current_mask != target_mask {
                    msg_send_void_usize(win, sel_set_style_mask, target_mask);
                }

                // 2. Zero host window chrome: transparent, shadowless, clear background so NO
                //    AppKit rounded-rect window border/shadow bleeds around the Scribble pill.
                msg_send_void_bool(win, sel_set_opaque, false);
                if !clear_ns_color.is_null() {
                    msg_send_void_id(win, sel_set_background_color, clear_ns_color);
                }
                msg_send_void_bool(win, sel_set_has_shadow, false);
                msg_send_void_bool(win, sel_set_hides_on_deactivate, false);
                msg_send_void_bool(win, sel_set_movable_bg, true);
                msg_send_void_bool(win, sel_set_ignores_mouse, hints.click_through);
                msg_send_void_isize(win, sel_set_title_vis, NS_WINDOW_TITLE_HIDDEN);
                msg_send_void_bool(win, sel_set_titlebar_transparent, true);

                // 3. Clear the hosting contentView's layer backdrop (Swift: `host.layer?.backgroundColor = .clear`)
                //    so nothing paints behind GPUI's transparent Scribble pill surface.
                let content_view = msg_send_id0(win, sel_content_view);
                if !content_view.is_null() {
                    msg_send_void_bool(content_view, sel_set_wants_layer, true);
                    let layer = msg_send_id0(content_view, sel_layer);
                    if !layer.is_null() {
                        let clear_cg = CGColorCreateGenericRGB(0.0, 0.0, 0.0, 0.0);
                        if !clear_cg.is_null() {
                            msg_send_void_id(layer, sel_set_background_color, clear_cg as ObjcId);
                            CFRelease(clear_cg);
                        }
                        msg_send_void_bool(layer, sel_set_opaque, false);
                    }
                }

                // 4. Status-bar-level floating panel on every Space, including full screen.
                let target_level = if hints.notch_attached {
                    NS_STATUS_WINDOW_LEVEL
                } else {
                    NS_FLOATING_WINDOW_LEVEL
                };
                msg_send_void_isize(win, sel_set_level, target_level);
                msg_send_void_usize(win, sel_set_behavior, FLOATING_HUD_COLLECTION_BEHAVIOR);

                for btn_kind in [
                    NS_WINDOW_CLOSE_BUTTON,
                    NS_WINDOW_MINIATURIZE_BUTTON,
                    NS_WINDOW_ZOOM_BUTTON,
                ] {
                    let btn = msg_send_id_usize(win, sel_std_btn, btn_kind);
                    if !btn.is_null() {
                        msg_send_void_bool(btn, sel_set_hidden, true);
                    }
                }

                // 5. Hug the top notch / menu bar flush and centered.
                let placement = compute_overlay_placement(display, panel_w, panel_h, hints);
                let appkit_rect = top_left_to_appkit_rect(display.bounds.height, placement.frame);
                msg_send_void_rect_bool(win, sel_set_frame, appkit_rect, true);
            } else {
                // Restore the window's saved chrome (or legacy titled defaults for windows that
                // were never promoted by us, leaving their opacity/background untouched).
                let saved = saved_hud_chrome()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .remove(&(win as usize));
                let chrome = saved
                    .as_ref()
                    .map_or_else(|| HudWindowChrome::titled_default(is_panel), |s| s.chrome);
                if msg_send_usize0(win, sel_style_mask) != chrome.style_mask {
                    msg_send_void_usize(win, sel_set_style_mask, chrome.style_mask);
                }
                msg_send_void_bool(win, sel_set_has_shadow, chrome.has_shadow);
                msg_send_void_isize(win, sel_set_level, chrome.level);
                msg_send_void_usize(win, sel_set_behavior, chrome.collection_behavior);
                msg_send_void_isize(win, sel_set_title_vis, chrome.title_visibility);
                msg_send_void_bool(
                    win,
                    sel_set_titlebar_transparent,
                    chrome.titlebar_transparent,
                );
                msg_send_void_bool(win, sel_set_movable_bg, chrome.movable_by_background);
                msg_send_void_bool(win, sel_set_ignores_mouse, chrome.ignores_mouse);
                if let Some(saved) = &saved {
                    msg_send_void_bool(win, sel_set_opaque, saved.chrome.opaque);
                    msg_send_void_bool(
                        win,
                        sel_set_hides_on_deactivate,
                        saved.chrome.hides_on_deactivate,
                    );
                    let bg = saved
                        .background_color
                        .as_ref()
                        .map_or(std::ptr::null_mut(), |c| c.0);
                    msg_send_void_id(win, sel_set_background_color, bg);
                    let content_view = msg_send_id0(win, sel_content_view);
                    if !content_view.is_null() {
                        let layer = msg_send_id0(content_view, sel_layer);
                        if !layer.is_null() {
                            let layer_bg = saved
                                .layer_background_color
                                .as_ref()
                                .map_or(std::ptr::null(), |c| c.as_ptr());
                            msg_send_void_id(layer, sel_set_background_color, layer_bg as ObjcId);
                        }
                    }
                }

                for btn_kind in [
                    NS_WINDOW_CLOSE_BUTTON,
                    NS_WINDOW_MINIATURIZE_BUTTON,
                    NS_WINDOW_ZOOM_BUTTON,
                ] {
                    let btn = msg_send_id_usize(win, sel_std_btn, btn_kind);
                    if !btn.is_null() {
                        msg_send_void_bool(btn, sel_set_hidden, false);
                    }
                }
            }

            updated += 1;
        }

        // Prune saved chrome for windows that no longer exist (pointer reuse safety).
        saved_hud_chrome()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .retain(|key, _| alive_windows.contains(key));
    }

    updated
}

#[derive(Debug)]
struct MacState {
    pose: CuePose,
    tooltip: String,
    overlay_hints: OverlayHints,
    floating_hud_enabled: bool,
}

impl Default for MacState {
    fn default() -> Self {
        Self {
            pose: CuePose::Resting,
            tooltip: "Aere Cue".to_string(),
            overlay_hints: OverlayHints::default(),
            floating_hud_enabled: false,
        }
    }
}

/// Native macOS implementation of [`PlatformBackend`].
#[derive(Debug)]
pub struct MacOsPlatform {
    keychain_service: String,
    state: Mutex<MacState>,
    unlocked_browser_pids: Mutex<HashSet<u32>>,
    snapshot_elements: Mutex<HashMap<u32, CachedAxElement>>,
    ax_snapshot_cache: Mutex<AxSnapshotCache>,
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
            unlocked_browser_pids: Mutex::new(HashSet::new()),
            snapshot_elements: Mutex::new(HashMap::new()),
            ax_snapshot_cache: Mutex::new(AxSnapshotCache::default()),
        }
    }

    fn invalidate_ax_cache(&self) {
        self.ax_snapshot_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .invalidate();
    }

    /// Returns whether floating Dynamic Island / Notch HUD mode is currently enabled.
    pub fn is_floating_hud_enabled(&self) -> bool {
        self.state.lock().unwrap().floating_hud_enabled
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

    /// Runs `/usr/bin/osascript` bounded by `timeout`, killing the subprocess if an unresponsive
    /// target application stalls Apple Event delivery.
    fn run_osascript_with_timeout(script: &str, timeout: Duration) -> PlatformResult<String> {
        if timeout.is_zero() {
            return Err(PlatformError::CommandFailed {
                command: "osascript".into(),
                details: "timed out after 0ms".into(),
            });
        }
        let mut child = Command::new("/usr/bin/osascript")
            .arg("-e")
            .arg(script)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let deadline = Instant::now() + timeout;
        let status = loop {
            match child.try_wait()? {
                Some(status) => break status,
                None if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(PlatformError::CommandFailed {
                        command: "osascript".into(),
                        details: format!("timed out after {}ms", timeout.as_millis()),
                    });
                }
                None => std::thread::sleep(Duration::from_millis(5)),
            }
        };

        let mut stdout = Vec::new();
        if let Some(mut out) = child.stdout.take() {
            let _ = out.read_to_end(&mut stdout);
        }
        let mut stderr = Vec::new();
        if let Some(mut err) = child.stderr.take() {
            let _ = err.read_to_end(&mut stderr);
        }
        if !status.success() {
            return Err(PlatformError::CommandFailed {
                command: "osascript".into(),
                details: String::from_utf8_lossy(&stderr).trim().to_string(),
            });
        }
        Ok(String::from_utf8_lossy(&stdout).trim().to_string())
    }

    /// Validates finite pointer coordinates and converts them to a Quartz point.
    fn validated_point(x: f32, y: f32) -> PlatformResult<CGPoint> {
        if !x.is_finite() || !y.is_finite() {
            return Err(PlatformError::InvalidInput(format!(
                "non-finite pointer coordinates ({x}, {y})"
            )));
        }
        Ok(CGPoint {
            x: f64::from(x),
            y: f64::from(y),
        })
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
            // Synthetic pointer events must not inherit whatever physical modifier keys the user
            // happens to be holding (e.g. a held Cmd turning a click into Cmd-click).
            CGEventSetFlags(event, 0);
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

    /// Returns the AX focused window for `app`, unlocking browser DOM accessibility once per PID.
    fn focused_window_for_app(&self, app: &AppInfo) -> Option<CfRef> {
        let pid = app.pid?;
        ax_focused_window_for_pid(
            pid,
            &app.name,
            app.bundle_id.as_deref(),
            &self.unlocked_browser_pids,
        )
    }

    /// Resolves the focused window title, falling back to System Events only when AX exposes no
    /// title for the already-resolved window.
    fn window_title_for_app(&self, window: Option<&CfRef>) -> PlatformResult<String> {
        if let Some(win) = window
            && let Some(title) = ax_attr_string(win.as_ptr(), "AXTitle")
            && !title.trim().is_empty()
        {
            return Ok(title);
        }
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
        Self::run_osascript_with_timeout(script, OSASCRIPT_FALLBACK_TIMEOUT)
    }

    /// Resolves the frontmost browser page URL from AX first (zero Automation prompts), then
    /// falls back to AppleScript only for known scriptable browsers. Returns `None` immediately
    /// (zero AX walk, zero subprocess) whenever the frontmost app is not a known browser.
    fn browser_url_for_app(&self, app: &AppInfo, window: Option<&CfRef>) -> Option<String> {
        if !is_known_browser(&app.name, app.bundle_id.as_deref()) {
            return None;
        }
        if self.has_accessibility_permission()
            && let Some(win) = window
        {
            let mut budget = 128usize;
            let deadline = Instant::now() + AX_BROWSER_URL_TIME_BUDGET;
            if let Some(url) =
                find_ax_browser_url_recursive(win.as_ptr(), 0, 10, &mut budget, deadline)
            {
                return Some(url);
            }
        }
        if let Some(script) = browser_applescript_for_app(&app.name, app.bundle_id.as_deref()) {
            let cache_key = browser_applescript_cache_key(app);
            let skip_applescript = unsupported_browser_applescript_apps()
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .contains(&cache_key);
            if !skip_applescript {
                match Self::run_osascript_with_timeout(&script, OSASCRIPT_FALLBACK_TIMEOUT) {
                    Ok(raw) => {
                        if let Some(url) = normalize_browser_url(&raw) {
                            return Some(url);
                        }
                    }
                    Err(_) => {
                        let mut guard = unsupported_browser_applescript_apps()
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        if guard.len() < 64 {
                            guard.insert(cache_key);
                        }
                    }
                }
            }
        }
        None
    }
}

/// Removes a capture scratch file on every exit path (command failure, read error, success).
struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Computes the actual image-pixels-per-logical-point scale of a captured frame, accurately
/// supporting downscaled frames (`scale_factor < 1.0`) as well as Retina (`2.0`) captures.
fn resolve_capture_scale(display: &DisplayBounds, width: u32, height: u32) -> f32 {
    compute_capture_scale_factor(display, width, height)
}

/// Dimensions reported by the active `CGDisplayMode` (points and backing pixels).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct DisplayModeMetrics {
    width: usize,
    height: usize,
    pixel_width: usize,
    pixel_height: usize,
}

/// Resolves a display's backing scale factor (pixels per logical point).
///
/// Prefers the active display mode's pixel dimensions (`CGDisplayModeGetPixelWidth/Height`), then
/// falls back to `CGDisplayPixelsWide/High` against the logical bounds, and finally to `1.0`.
fn resolve_display_scale_factor(
    logical_w: f32,
    logical_h: f32,
    pixels_w: usize,
    pixels_h: usize,
    mode: DisplayModeMetrics,
) -> f32 {
    let ratio = |w: f32, h: f32, px_w: usize, px_h: usize| -> Option<f32> {
        let from_w = (w > 0.0 && w.is_finite() && px_w > 0).then_some(px_w as f32 / w);
        let from_h = (h > 0.0 && h.is_finite() && px_h > 0).then_some(px_h as f32 / h);
        match (from_w, from_h) {
            (Some(a), Some(b)) => Some(((a + b) * 0.5).max(1.0)),
            (Some(s), None) | (None, Some(s)) => Some(s.max(1.0)),
            (None, None) => None,
        }
    };
    ratio(
        mode.width as f32,
        mode.height as f32,
        mode.pixel_width,
        mode.pixel_height,
    )
    .or_else(|| ratio(logical_w, logical_h, pixels_w, pixels_h))
    .unwrap_or(1.0)
}

fn last_macos_luma_thumb() -> &'static Mutex<Option<Vec<u8>>> {
    static THUMB: OnceLock<Mutex<Option<Vec<u8>>>> = OnceLock::new();
    THUMB.get_or_init(|| Mutex::new(None))
}

fn store_last_macos_luma_thumb(thumb: Option<Vec<u8>>) {
    if let Ok(mut guard) = last_macos_luma_thumb().lock() {
        *guard = thumb;
    }
}

/// Renders `src_image` into an owned `(dst_w, dst_h)` BGRA bitmap context, computes the pre-JPEG
/// `96x54` luma thumbnail from the raw pixels, optionally composites a visual red calibration
/// crosshair at `marker_px`, and returns the resulting `CGImage` plus the luma thumbnail.
fn render_cg_image_with_luma_and_marker(
    src_image: CFTypeRef,
    dst_w: u32,
    dst_h: u32,
    marker_px: Option<(i32, i32)>,
) -> Option<(CfRef, Option<Vec<u8>>)> {
    if src_image.is_null() || dst_w == 0 || dst_h == 0 {
        return None;
    }
    let byte_len = (dst_w as usize)
        .checked_mul(dst_h as usize)?
        .checked_mul(4)?;
    let mut bgra = vec![0u8; byte_len];
    unsafe {
        let color_space = CfRef::from_owned(CGColorSpaceCreateDeviceRGB())?;
        let ctx = CGBitmapContextCreate(
            bgra.as_mut_ptr().cast::<c_void>(),
            dst_w as usize,
            dst_h as usize,
            8,
            (dst_w as usize) * 4,
            color_space.as_ptr(),
            K_CG_IMAGE_ALPHA_NONE_SKIP_FIRST | K_CG_BITMAP_BYTE_ORDER_32_LITTLE,
        );
        if ctx.is_null() {
            return None;
        }
        CGContextSetInterpolationQuality(ctx, K_CG_INTERPOLATION_MEDIUM);
        let draw_rect = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: dst_w as f64,
                height: dst_h as f64,
            },
        };
        CGContextDrawImage(ctx, draw_rect, src_image);

        // Compute the 96x54 luma thumbnail from raw decoded pixels BEFORE compositing any marker
        // or JPEG encoding so frame diffing is unaffected by compression or crosshair overlays.
        let luma_thumb = crate::compute_luma_thumb_96x54(&bgra, dst_w as usize, dst_h as usize);

        if let Some((px, py)) = marker_px {
            crate::draw_red_crosshair_bgra(&mut bgra, dst_w as usize, dst_h as usize, px, py);
        }

        let image = CfRef::from_owned(CGBitmapContextCreateImage(ctx));
        CGContextRelease(ctx);
        image.map(|img| (img, luma_thumb))
    }
}

/// Encodes a `CGImageRef` to JPEG bytes entirely in memory via ImageIO (`public.jpeg`).
fn encode_cg_image_to_jpeg(image: CFTypeRef, quality: f64) -> Option<Vec<u8>> {
    if image.is_null() {
        return None;
    }
    unsafe {
        let mutable_data =
            CfRef::from_owned(CFDataCreateMutable(std::ptr::null(), 0) as CFTypeRef)?;
        let uti = cf_string_from_str("public.jpeg")?;
        let dest = CfRef::from_owned(CGImageDestinationCreateWithData(
            mutable_data.as_ptr() as *mut c_void,
            uti.as_ptr(),
            1,
            std::ptr::null(),
        ))?;

        let clamped_quality = quality.clamp(0.1, 1.0);
        let quality_num = CfRef::from_owned(CFNumberCreate(
            std::ptr::null(),
            K_CF_NUMBER_DOUBLE_TYPE,
            (&clamped_quality as *const f64).cast::<c_void>(),
        ))?;
        let keys = [kCGImageDestinationLossyCompressionQuality];
        let values = [quality_num.as_ptr()];
        let props = CfRef::from_owned(CFDictionaryCreate(
            std::ptr::null(),
            keys.as_ptr(),
            values.as_ptr(),
            1,
            &raw const kCFTypeDictionaryKeyCallBacks,
            &raw const kCFTypeDictionaryValueCallBacks,
        ))?;

        CGImageDestinationAddImage(dest.as_ptr(), image, props.as_ptr());
        if !CGImageDestinationFinalize(dest.as_ptr()) {
            return None;
        }

        let len = CFDataGetLength(mutable_data.as_ptr());
        if len <= 0 {
            return None;
        }
        let ptr = CFDataGetBytePtr(mutable_data.as_ptr());
        if ptr.is_null() {
            return None;
        }
        Some(std::slice::from_raw_parts(ptr, len as usize).to_vec())
    }
}

/// Queries `CGWindowListCopyWindowInfo` for all visible normal/popover/sheet windows owned by
/// `frontmost_pid`, returning a display-clamped union crop rect or `None` when full-screen
/// capture should be used instead.
fn active_window_crop_rect_for_pid(frontmost_pid: u32, display: &DisplayBounds) -> Option<RectF> {
    let list = unsafe {
        CfRef::from_owned(CGWindowListCopyWindowInfo(
            K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
            K_CG_NULL_WINDOW_ID,
        ))
    }?;

    let mut candidates = Vec::new();
    unsafe {
        if CFGetTypeID(list.as_ptr()) != CFArrayGetTypeID() {
            return None;
        }
        let count = CFArrayGetCount(list.as_ptr()).max(0) as usize;
        let dict_tid = CFDictionaryGetTypeID();
        let bool_tid = CFBooleanGetTypeID();

        for i in 0..count {
            let entry = CFArrayGetValueAtIndex(list.as_ptr(), i as CFIndex);
            if entry.is_null() || CFGetTypeID(entry) != dict_tid {
                continue;
            }
            let pid_val = CFDictionaryGetValue(entry, kCGWindowOwnerPID);
            let Some(pid) = cf_number_to_i64(pid_val) else {
                continue;
            };
            if pid != i64::from(frontmost_pid) {
                continue;
            }

            let onscreen_val = CFDictionaryGetValue(entry, kCGWindowIsOnscreen);
            if !onscreen_val.is_null()
                && CFGetTypeID(onscreen_val) == bool_tid
                && !CFBooleanGetValue(onscreen_val)
            {
                continue;
            }

            let alpha_val = CFDictionaryGetValue(entry, kCGWindowAlpha);
            if let Some(alpha) = cf_number_to_f64(alpha_val)
                && alpha <= 0.01
            {
                continue;
            }

            let layer_val = CFDictionaryGetValue(entry, kCGWindowLayer);
            let layer = cf_number_to_i64(layer_val).unwrap_or(0);
            if !(0..=101).contains(&layer) {
                continue;
            }

            let bounds_val = CFDictionaryGetValue(entry, kCGWindowBounds);
            if bounds_val.is_null() || CFGetTypeID(bounds_val) != dict_tid {
                continue;
            }
            let mut rect = CGRect {
                origin: CGPoint { x: 0.0, y: 0.0 },
                size: CGSize {
                    width: 0.0,
                    height: 0.0,
                },
            };
            if !CGRectMakeWithDictionaryRepresentation(bounds_val, &mut rect) {
                continue;
            }
            if !rect.origin.x.is_finite()
                || !rect.origin.y.is_finite()
                || !rect.size.width.is_finite()
                || !rect.size.height.is_finite()
                || rect.size.width < 16.0
                || rect.size.height < 16.0
            {
                continue;
            }

            candidates.push(WindowCandidate {
                rect: RectF::new(
                    rect.origin.x as f32,
                    rect.origin.y as f32,
                    rect.size.width as f32,
                    rect.size.height as f32,
                ),
                layer: layer as i32,
            });
        }
    }

    select_active_window_crop_rect(&candidates, display.bounds)
}

/// Captures either the primary macOS display (`crop_rect == None`) or a display-local
/// active-window crop (`crop_rect == Some(rect)`) directly in memory via CoreGraphics + ImageIO
/// JPEG with zero disk I/O and zero subprocess spawns, optionally compositing a red calibration
/// crosshair at `marker_logical` before JPEG encoding.
fn capture_rect_cg_jpeg_with_options_and_marker(
    display: &DisplayBounds,
    crop_rect: Option<RectF>,
    max_dim: u32,
    jpeg_quality: f64,
    marker_logical: Option<(f32, f32)>,
) -> Option<PngFrame> {
    let display_id = unsafe { CGMainDisplayID() };
    let (raw_image, logical_rect) = match crop_rect {
        Some(crop) => {
            let local_rect = CGRect {
                origin: CGPoint {
                    x: f64::from(crop.x - display.bounds.x),
                    y: f64::from(crop.y - display.bounds.y),
                },
                size: CGSize {
                    width: f64::from(crop.width),
                    height: f64::from(crop.height),
                },
            };
            let img =
                unsafe { CfRef::from_owned(CGDisplayCreateImageForRect(display_id, local_rect)) }?;
            (img, crop)
        }
        None => {
            let img = unsafe { CfRef::from_owned(CGDisplayCreateImage(display_id)) }?;
            (img, display.bounds)
        }
    };

    let src_w = unsafe { CGImageGetWidth(raw_image.as_ptr()) } as u32;
    let src_h = unsafe { CGImageGetHeight(raw_image.as_ptr()) } as u32;
    if src_w == 0 || src_h == 0 {
        return None;
    }

    let (dst_w, dst_h) = crate::compute_downscaled_dimensions_max_dim(src_w, src_h, max_dim);
    let marker_px = marker_logical.and_then(|(lx, ly)| {
        if lx.is_finite() && ly.is_finite() && logical_rect.width > 0.0 && logical_rect.height > 0.0
        {
            let px = ((lx - logical_rect.x) / logical_rect.width * dst_w as f32).round() as i32;
            let py = ((ly - logical_rect.y) / logical_rect.height * dst_h as f32).round() as i32;
            Some((px, py))
        } else {
            None
        }
    });

    let (rendered_image, luma_thumb) =
        render_cg_image_with_luma_and_marker(raw_image.as_ptr(), dst_w, dst_h, marker_px)?;
    store_last_macos_luma_thumb(luma_thumb);

    let clamped_quality = if jpeg_quality.is_finite() {
        jpeg_quality.clamp(0.1, 1.0)
    } else {
        MACOS_CAPTURE_JPEG_QUALITY
    };
    let jpeg_bytes = encode_cg_image_to_jpeg(rendered_image.as_ptr(), clamped_quality)?;
    if jpeg_bytes.is_empty() {
        return None;
    }

    let (width, height) = parse_png_dimensions(&jpeg_bytes).unwrap_or((dst_w, dst_h));
    let scale_factor = compute_rect_scale_factor(logical_rect, width, height, display.scale_factor);

    Some(
        PngFrame::new(width, height, scale_factor, jpeg_bytes)
            .with_origin(logical_rect.x, logical_rect.y),
    )
}

fn capture_rect_cg_jpeg_with_options(
    display: &DisplayBounds,
    crop_rect: Option<RectF>,
    max_dim: u32,
    jpeg_quality: f64,
) -> Option<PngFrame> {
    capture_rect_cg_jpeg_with_options_and_marker(display, crop_rect, max_dim, jpeg_quality, None)
}

fn capture_rect_cg_jpeg(display: &DisplayBounds, crop_rect: Option<RectF>) -> Option<PngFrame> {
    let max_dim = if crop_rect.is_some() {
        ACTIVE_WINDOW_CAPTURE_MAX_WIDTH
    } else {
        DEFAULT_CAPTURE_MAX_WIDTH
    };
    capture_rect_cg_jpeg_with_options(display, crop_rect, max_dim, MACOS_CAPTURE_JPEG_QUALITY)
}

static VISION_FRAMEWORK_ONCE: std::sync::Once = std::sync::Once::new();

fn ensure_vision_framework_loaded() {
    VISION_FRAMEWORK_ONCE.call_once(|| {
        const RTLD_LAZY: std::ffi::c_int = 0x1;
        unsafe {
            let _ = dlopen(
                c"/System/Library/Frameworks/Vision.framework/Vision".as_ptr(),
                RTLD_LAZY,
            );
        }
    });
}

unsafe fn objc_bounding_box(observation: ObjcId) -> CGRect {
    let sel = unsafe { objc_sel(c"boundingBox") };
    #[cfg(target_arch = "x86_64")]
    {
        let f: unsafe extern "C" fn(*mut CGRect, ObjcId, ObjcSel) =
            unsafe { std::mem::transmute(objc_msgSend_stret as *const c_void) };
        let mut out = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: 0.0,
                height: 0.0,
            },
        };
        unsafe { f(&mut out, observation, sel) };
        out
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> CGRect =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(observation, sel) }
    }
}

unsafe fn msg_send_f320(receiver: ObjcId, sel: ObjcSel) -> f32 {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> f32 =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel) }
}

/// Runs native macOS `Vision.framework` (`VNRecognizeTextRequest`) directly on `frame.png_bytes`
/// (JPEG or PNG) and returns all recognized text labels with exact top-left logical screen bounds.
pub fn ocr_all_labels(frame: &PngFrame) -> Vec<crate::OcrLabel> {
    if frame.png_bytes.is_empty() || frame.width == 0 || frame.height == 0 {
        return Vec::new();
    }
    ensure_vision_framework_loaded();

    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut out = Vec::new();

        let ns_data_cls = objc_getClass(c"NSData".as_ptr());
        let ns_dict_cls = objc_getClass(c"NSDictionary".as_ptr());
        let ns_array_cls = objc_getClass(c"NSArray".as_ptr());
        let handler_cls = objc_getClass(c"VNImageRequestHandler".as_ptr());
        let request_cls = objc_getClass(c"VNRecognizeTextRequest".as_ptr());

        if ns_data_cls.is_null()
            || ns_dict_cls.is_null()
            || ns_array_cls.is_null()
            || handler_cls.is_null()
            || request_cls.is_null()
        {
            objc_autoreleasePoolPop(pool);
            return out;
        }

        let data_with_bytes: unsafe extern "C" fn(ObjcId, ObjcSel, *const c_void, usize) -> ObjcId =
            std::mem::transmute(objc_msgSend as *const c_void);
        let ns_data = data_with_bytes(
            ns_data_cls,
            objc_sel(c"dataWithBytes:length:"),
            frame.png_bytes.as_ptr().cast::<c_void>(),
            frame.png_bytes.len(),
        );
        if ns_data.is_null() {
            objc_autoreleasePoolPop(pool);
            return out;
        }

        let empty_dict = msg_send_id0(ns_dict_cls, objc_sel(c"dictionary"));
        let handler_alloc = msg_send_id0(handler_cls, objc_sel(c"alloc"));
        let handler = msg_send_id_id_id(
            handler_alloc,
            objc_sel(c"initWithData:options:"),
            ns_data,
            empty_dict,
        );
        if handler.is_null() {
            objc_autoreleasePoolPop(pool);
            return out;
        }

        let req_alloc = msg_send_id0(request_cls, objc_sel(c"alloc"));
        let req = msg_send_id0(req_alloc, objc_sel(c"init"));
        if req.is_null() {
            msg_send_void0(handler, objc_sel(c"release"));
            objc_autoreleasePoolPop(pool);
            return out;
        }

        // VNRequestTextRecognitionLevelAccurate = 0; disable language correction so UI labels,
        // numbers, acronyms, and button names are never rewritten.
        msg_send_void_isize(req, objc_sel(c"setRecognitionLevel:"), 0);
        msg_send_void_bool(req, objc_sel(c"setUsesLanguageCorrection:"), false);

        let requests = msg_send_id_id(ns_array_cls, objc_sel(c"arrayWithObject:"), req);
        let perform_fn: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId, *mut ObjcId) -> i8 =
            std::mem::transmute(objc_msgSend as *const c_void);
        let mut error: ObjcId = std::ptr::null_mut();
        let ok = perform_fn(
            handler,
            objc_sel(c"performRequests:error:"),
            requests,
            &mut error,
        );

        if ok != 0 {
            let results = msg_send_id0(req, objc_sel(c"results"));
            if !results.is_null() {
                let count = msg_send_usize0(results, objc_sel(c"count"));
                out.reserve(count);
                for i in 0..count {
                    let obs = msg_send_id_usize(results, objc_sel(c"objectAtIndex:"), i);
                    if obs.is_null() {
                        continue;
                    }
                    let top = msg_send_id_usize(obs, objc_sel(c"topCandidates:"), 1);
                    if top.is_null() || msg_send_usize0(top, objc_sel(c"count")) == 0 {
                        continue;
                    }
                    let cand = msg_send_id_usize(top, objc_sel(c"objectAtIndex:"), 0);
                    if cand.is_null() {
                        continue;
                    }
                    let ns_str = msg_send_id0(cand, objc_sel(c"string"));
                    if ns_str.is_null() {
                        continue;
                    }
                    let utf8 = msg_send_id0(ns_str, objc_sel(c"UTF8String"));
                    if utf8.is_null() {
                        continue;
                    }
                    let text = CStr::from_ptr(utf8.cast::<c_char>())
                        .to_string_lossy()
                        .into_owned();
                    let cleaned = crate::sanitize_ax_label_text(&text);
                    if cleaned.is_empty() {
                        continue;
                    }
                    let confidence = msg_send_f320(cand, objc_sel(c"confidence")).clamp(0.0, 1.0);
                    let bbox = objc_bounding_box(obs);
                    let bounds = crate::vision_normalized_bbox_to_logical(
                        bbox.origin.x,
                        bbox.origin.y,
                        bbox.size.width,
                        bbox.size.height,
                        frame,
                    );
                    if !bounds.is_empty() {
                        out.push(crate::OcrLabel {
                            text: cleaned,
                            bounds,
                            confidence,
                        });
                    }
                }
            }
        }

        msg_send_void0(req, objc_sel(c"release"));
        msg_send_void0(handler, objc_sel(c"release"));
        objc_autoreleasePoolPop(pool);
        out
    }
}

impl ScreenCapture for MacOsPlatform {
    fn capture_screen_with_marker(
        &self,
        marker_logical: Option<(f32, f32)>,
    ) -> PlatformResult<PngFrame> {
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            return Err(PlatformError::PermissionDenied(
                "macOS Screen Recording permission is required (System Settings > Privacy & Security > Screen & System Audio Recording)".into(),
            ));
        }

        let display = self.display_bounds()?;
        if let Some(frame) = capture_rect_cg_jpeg_with_options_and_marker(
            &display,
            None,
            DEFAULT_CAPTURE_MAX_WIDTH,
            MACOS_CAPTURE_JPEG_QUALITY,
            marker_logical,
        ) {
            return Ok(frame);
        }

        self.capture_primary_png()
    }

    fn capture_sharp_with_marker(
        &self,
        marker_logical: Option<(f32, f32)>,
    ) -> PlatformResult<PngFrame> {
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            return Err(PlatformError::PermissionDenied(
                "macOS Screen Recording permission is required (System Settings > Privacy & Security > Screen & System Audio Recording)".into(),
            ));
        }

        let display = self.display_bounds()?;
        if let Some(frame) = capture_rect_cg_jpeg_with_options_and_marker(
            &display,
            None,
            crate::SHARP_CAPTURE_MAX_DIM,
            f64::from(crate::SHARP_CAPTURE_JPEG_QUALITY),
            marker_logical,
        ) {
            return Ok(frame);
        }

        self.capture_sharp_png()
    }

    fn latest_luma_thumb_96x54(&self) -> Option<Vec<u8>> {
        last_macos_luma_thumb()
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
    }

    fn capture_primary_with_max_dim(&self, max_dim: u32, quality: f32) -> PlatformResult<PngFrame> {
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            return Err(PlatformError::PermissionDenied(
                "macOS Screen Recording permission is required (System Settings > Privacy & Security > Screen & System Audio Recording)".into(),
            ));
        }

        let display = self.display_bounds()?;
        if let Some(frame) =
            capture_rect_cg_jpeg_with_options(&display, None, max_dim, f64::from(quality))
        {
            return Ok(frame);
        }

        self.capture_primary_png()
    }
    fn capture_primary_png(&self) -> PlatformResult<PngFrame> {
        // Without Screen Recording permission `screencapture` still exits 0 but silently
        // produces a wallpaper-only/blank image. Surface the real problem instead.
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            return Err(PlatformError::PermissionDenied(
                "macOS Screen Recording permission is required (System Settings > Privacy & Security > Screen & System Audio Recording)".into(),
            ));
        }

        let display = self.display_bounds()?;

        // Fast path: native in-memory CoreGraphics capture + 1280px downscale + ImageIO JPEG.
        if let Some(frame) = capture_rect_cg_jpeg(&display, None) {
            return Ok(frame);
        }

        // Fallback path if `CGDisplayCreateImage` fails: `screencapture` subprocess.
        let seq = CAPTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_path: PathBuf =
            std::env::temp_dir().join(format!("aere-cue-capture-{}-{seq}.jpg", std::process::id()));
        let _guard = TempFileGuard(temp_path.clone());

        let output = Command::new("/usr/sbin/screencapture")
            .args(["-x", "-m", "-t", "jpg"])
            .arg(&temp_path)
            .output()?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(PlatformError::CommandFailed {
                command: "screencapture".into(),
                details: stderr,
            });
        }

        let image_bytes = std::fs::read(&temp_path)?;
        if image_bytes.is_empty() {
            return Err(PlatformError::Backend(
                "screencapture produced an empty image file".into(),
            ));
        }

        let (width, height) = parse_png_dimensions(&image_bytes).unwrap_or((
            (display.bounds.width * display.scale_factor)
                .round()
                .max(1.0) as u32,
            (display.bounds.height * display.scale_factor)
                .round()
                .max(1.0) as u32,
        ));
        let scale_factor = resolve_capture_scale(&display, width, height);

        Ok(PngFrame::new(width, height, scale_factor, image_bytes)
            .with_origin(display.bounds.x, display.bounds.y))
    }

    fn capture_active_window_or_primary(&self) -> PlatformResult<PngFrame> {
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            return Err(PlatformError::PermissionDenied(
                "macOS Screen Recording permission is required (System Settings > Privacy & Security > Screen & System Audio Recording)".into(),
            ));
        }

        let display = self.display_bounds()?;
        let frontmost_pid = frontmost_app_via_ax()
            .or_else(frontmost_app_via_workspace)
            .and_then(|app| app.pid)
            .filter(|&pid| pid != std::process::id());

        if let Some(pid) = frontmost_pid
            && let Some(crop_rect) = active_window_crop_rect_for_pid(pid, &display)
            && let Some(frame) = capture_rect_cg_jpeg(&display, Some(crop_rect))
        {
            return Ok(frame);
        }

        if let Some(frame) = capture_rect_cg_jpeg(&display, None) {
            return Ok(frame);
        }

        self.capture_primary_png()
    }

    fn display_bounds(&self) -> PlatformResult<DisplayBounds> {
        unsafe {
            let display_id = CGMainDisplayID();
            let rect = CGDisplayBounds(display_id);
            let pixels_w = CGDisplayPixelsWide(display_id);
            let pixels_h = CGDisplayPixelsHigh(display_id);
            let logical_w = rect.size.width as f32;
            let logical_h = rect.size.height as f32;

            // `CGDisplayPixelsWide/High` report logical points on recent macOS versions running
            // scaled HiDPI modes; the active `CGDisplayMode` exposes the true backing pixel size.
            let mode = CfRef::from_owned(CGDisplayCopyDisplayMode(display_id));
            let mode_metrics = match mode.as_ref() {
                Some(mode) => DisplayModeMetrics {
                    width: CGDisplayModeGetWidth(mode.as_ptr()),
                    height: CGDisplayModeGetHeight(mode.as_ptr()),
                    pixel_width: CGDisplayModeGetPixelWidth(mode.as_ptr()),
                    pixel_height: CGDisplayModeGetPixelHeight(mode.as_ptr()),
                },
                None => DisplayModeMetrics::default(),
            };
            let scale_factor = resolve_display_scale_factor(
                logical_w,
                logical_h,
                pixels_w,
                pixels_h,
                mode_metrics,
            );

            let mut bounds = DisplayBounds::new(
                RectF::new(
                    rect.origin.x as f32,
                    rect.origin.y as f32,
                    logical_w,
                    logical_h,
                ),
                scale_factor,
            );
            if let Some(notch) = primary_screen_notch_geometry() {
                bounds = bounds.with_notch(notch);
            }
            Ok(bounds)
        }
    }
}

impl AccessibilityProvider for MacOsPlatform {
    fn frontmost_app(&self) -> PlatformResult<AppInfo> {
        // Query the live system-wide AX focused application first so background threads and
        // headless / MCP runtimes never read a stale cached NSWorkspace.frontmostApplication.
        if let Some(app) = frontmost_app_via_ax() {
            return Ok(app);
        }
        // When AXFocusedApplication is unavailable (e.g. headless CLI / background worker threads),
        // WindowServer's front-to-back window list is live, thread-safe, and ~1 ms.
        if let Some(app) = frontmost_app_via_window_list() {
            return Ok(app);
        }
        // NSWorkspace answers in microseconds and needs no Automation permission; osascript is
        // only a fallback for environments where AppKit is unavailable.
        if let Some(app) = frontmost_app_via_workspace() {
            return Ok(app);
        }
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
        let app = self.frontmost_app()?;
        let window = self.focused_window_for_app(&app);
        self.window_title_for_app(window.as_ref())
    }

    fn focused_browser_url(&self) -> PlatformResult<Option<String>> {
        let app = self.frontmost_app()?;
        if !is_known_browser(&app.name, app.bundle_id.as_deref()) {
            return Ok(None);
        }
        let window = self.focused_window_for_app(&app);
        let window_title = window
            .as_ref()
            .and_then(|win| ax_attr_string(win.as_ptr(), "AXTitle"))
            .unwrap_or_default();
        if let Some(cached_url) = self
            .ax_snapshot_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get_cached_browser_url(
                &app,
                &window_title,
                DEFAULT_AX_SNAPSHOT_CACHE_TTL,
                Instant::now(),
            )
        {
            return Ok(Some(cached_url));
        }
        Ok(self.browser_url_for_app(&app, window.as_ref()))
    }

    fn snapshot_tree(&self, max_depth: usize) -> PlatformResult<AxSnapshot> {
        self.snapshot_tree_with_budget(max_depth, AX_SNAPSHOT_TIME_BUDGET)
    }

    fn snapshot_tree_with_budget(
        &self,
        max_depth: usize,
        time_budget: Duration,
    ) -> PlatformResult<AxSnapshot> {
        self.ensure_accessibility()?;
        // Start the shared walk deadline BEFORE focused-window/overlay discovery so setup,
        // overlay discovery, and the main tree walk all share the same bounded 150ms budget.
        let effective_budget = time_budget.min(AX_SNAPSHOT_TIME_BUDGET);
        let shared_deadline = Instant::now() + effective_budget;

        // Resolve the frontmost app and its focused AX window exactly once and reuse them for the
        // title, page URL and tree walk (previously each was fetched separately via osascript).
        let app = self.frontmost_app()?;
        let app_elem = app.pid.and_then(|pid| {
            ax_app_element_for_pid(
                pid,
                &app.name,
                app.bundle_id.as_deref(),
                &self.unlocked_browser_pids,
            )
        });
        let window = if Instant::now() < shared_deadline {
            app_elem
                .as_ref()
                .and_then(|ae| ax_focused_window_from_app(ae.as_ptr()))
        } else {
            None
        };
        let window_title = if Instant::now() < shared_deadline {
            self.window_title_for_app(window.as_ref())
                .unwrap_or_default()
        } else {
            String::new()
        };

        if max_depth == 0 {
            let browser_url = if Instant::now() < shared_deadline {
                self.browser_url_for_app(&app, window.as_ref())
            } else {
                None
            };
            self.snapshot_elements
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clear();
            return Ok(AxSnapshot {
                app,
                window_title,
                browser_url,
                nodes: Vec::new(),
            });
        }

        // Reuse a fresh cached snapshot on rapid back-to-back observes of an unchanged window
        // (fresh cache is invalidated on every input injection or AX mutation).
        let now = Instant::now();
        if let Some(cached) = self
            .ax_snapshot_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get_fresh(&app, &window_title, max_depth, now)
        {
            return Ok(cached);
        }

        let bounded_depth = max_depth.min(MAX_AX_DEPTH);
        let budget =
            AxWalkBudget::new_with_deadline(MAX_AX_NODES, MAX_AX_RAW_VISITS, shared_deadline);
        let mut new_cache = HashMap::new();
        let mut nodes = Vec::new();

        // Discover active modal sheets and overlays first, strictly bounded by the same walk
        // wall-clock deadline so modal dialogs are prioritized without exceeding the budget.
        let overlay_roots = app_elem
            .as_ref()
            .map(|ae| {
                ax_overlay_roots_for_app(
                    ae.as_ptr(),
                    window.as_ref().map(|w| w.as_ptr()),
                    budget.deadline(),
                )
            })
            .unwrap_or_default();

        let mut ctx = AxWalkContext {
            max_depth: bounded_depth,
            budget,
            next_id: 1,
            window_bounds: None,
            skip_elements: &overlay_roots,
            skip_count: 0,
            cache: &mut new_cache,
        };

        // Walk active modal sheets and overlays (AXSheet, AXPopover, AXDialog, AXMenu) first with
        // `in_popup = true` and unclamped bounds so modal dialogs and popup/menu items are never
        // starved by a large main window.
        for (idx, overlay) in overlay_roots.iter().enumerate() {
            if ctx.budget.is_exhausted() {
                break;
            }
            ctx.skip_count = idx;
            nodes.extend(walk_ax_element(
                overlay.as_ptr(),
                0,
                0,
                true,
                false,
                &mut ctx,
            ));
        }

        if let Some(root) = window.as_ref()
            && !ctx.budget.is_exhausted()
        {
            ctx.skip_count = overlay_roots.len();
            ctx.window_bounds = ax_attr_cgpoint(root.as_ptr(), "AXPosition").and_then(|pos| {
                if ctx.budget.is_time_or_ipc_exhausted() {
                    return None;
                }
                ax_attr_cgsize(root.as_ptr(), "AXSize").map(|size| {
                    RectF::new(
                        pos.x as f32,
                        pos.y as f32,
                        size.width as f32,
                        size.height as f32,
                    )
                })
            });
            if !ctx.budget.is_exhausted() {
                nodes.extend(walk_ax_element(root.as_ptr(), 0, 0, false, false, &mut ctx));
            }
        }

        // If the walk hit the soft deadline / IPC timeout with zero collected nodes, recover the
        // last-known window-matched stale fallback (explicitly logged as stale) rather than
        // collapsing to `controls=0`.
        if nodes.is_empty()
            && ctx.budget.hit_deadline()
            && let Some((fallback, age)) = self
                .ax_snapshot_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get_stale_fallback_with_age(&app, &window_title, Instant::now())
        {
            eprintln!(
                "[cue-platform] macOS AX walk timed out on '{}' ({}); returning stale fallback ({} nodes, age={}ms)",
                app.name,
                window_title,
                fallback.nodes.len(),
                age.as_millis()
            );
            return Ok(fallback);
        }

        // Never launch a second AX walk or AppleScript query when the main walk already hit its
        // deadline/IPC timeout on a busy browser; reuse the stale cached URL if available.
        let browser_url = if is_known_browser(&app.name, app.bundle_id.as_deref()) {
            find_web_area_url_in_nodes(&nodes).or_else(|| {
                if ctx.budget.hit_deadline() {
                    self.ax_snapshot_cache
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .get_stale_browser_url_fallback(
                            &app,
                            &window_title,
                            crate::DEFAULT_AX_STALE_FALLBACK_TTL,
                            Instant::now(),
                        )
                } else {
                    self.browser_url_for_app(&app, window.as_ref())
                }
            })
        } else {
            None
        };

        *self
            .snapshot_elements
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = new_cache;

        let snapshot = AxSnapshot {
            app,
            window_title,
            browser_url,
            nodes,
        };
        self.ax_snapshot_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .store(snapshot.clone(), max_depth, Instant::now());
        Ok(snapshot)
    }

    fn has_accessibility_permission(&self) -> bool {
        unsafe { AXIsProcessTrusted() }
    }

    fn focused_element_is_secure_text(&self) -> bool {
        focused_element_is_secure_text_via_ax()
    }

    fn ensure_frontmost_window_focused(&self) -> PlatformResult<bool> {
        ensure_frontmost_window_focused()
    }

    fn perform_ax_action(&self, node_id: u32, action: AxAction) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        self.invalidate_ax_cache();

        let (elem, bounds) = {
            let guard = self.snapshot_elements.lock().unwrap();
            let Some(cached) = guard.get(&node_id) else {
                return Err(PlatformError::InvalidInput(format!(
                    "unknown macOS AX node id {node_id}"
                )));
            };
            let Some(cloned) = cached.element.try_clone() else {
                return Err(PlatformError::Backend(format!(
                    "failed to retain AX element for node id {node_id}"
                )));
            };
            (cloned, cached.bounds)
        };

        match action {
            AxAction::Press => {
                let role = ax_attr_string(elem.as_ptr(), "AXRole");
                let before_value = ax_attr_toggle_value(elem.as_ptr());
                let click_bounds = if !bounds.is_empty() {
                    Some(bounds)
                } else {
                    ax_live_bounds(elem.as_ptr())
                };
                if let Some(act_cf) = cf_string_from_str("AXPress") {
                    let err = unsafe { AXUIElementPerformAction(elem.as_ptr(), act_cf.as_ptr()) };
                    if err == K_AX_ERROR_SUCCESS {
                        let mut after_value = ax_attr_toggle_value(elem.as_ptr());
                        if crate::should_fallback_click_after_ax_press(
                            role.as_deref(),
                            before_value.as_deref(),
                            after_value.as_deref(),
                        ) {
                            // Brief settle re-check so async UI updates are never double-toggled.
                            std::thread::sleep(Duration::from_millis(30));
                            after_value = ax_attr_toggle_value(elem.as_ptr());
                        }
                        if crate::should_fallback_click_after_ax_press(
                            role.as_deref(),
                            before_value.as_deref(),
                            after_value.as_deref(),
                        ) && let Some(rect) = click_bounds
                        {
                            let (cx, cy) = rect.center();
                            return self.click(cx, cy, MouseButton::Left);
                        }
                        return Ok(());
                    }
                }
                if let Some(rect) = click_bounds {
                    let (cx, cy) = rect.center();
                    return self.click(cx, cy, MouseButton::Left);
                }
                Err(PlatformError::Backend(format!(
                    "AXPress failed for node id {node_id} and element has empty bounds"
                )))
            }
            AxAction::Focus => {
                if let Some(attr_cf) = cf_string_from_str("AXFocused") {
                    let err = unsafe {
                        AXUIElementSetAttributeValue(
                            elem.as_ptr(),
                            attr_cf.as_ptr(),
                            kCFBooleanTrue,
                        )
                    };
                    if err == K_AX_ERROR_SUCCESS {
                        return Ok(());
                    }
                }
                if !bounds.is_empty() {
                    let (cx, cy) = bounds.center();
                    return self.click(cx, cy, MouseButton::Left);
                }
                Err(PlatformError::Backend(format!(
                    "AXFocused failed for node id {node_id} and element has empty bounds"
                )))
            }
            AxAction::ScrollToVisible => {
                if let Some(act_cf) = cf_string_from_str("AXScrollToVisible") {
                    let err = unsafe { AXUIElementPerformAction(elem.as_ptr(), act_cf.as_ptr()) };
                    if err == K_AX_ERROR_SUCCESS {
                        return Ok(());
                    }
                }
                Err(PlatformError::Backend(format!(
                    "AXScrollToVisible not supported for node id {node_id}"
                )))
            }
            AxAction::SetValue(value) => {
                if let Some(focus_cf) = cf_string_from_str("AXFocused") {
                    let _ = unsafe {
                        AXUIElementSetAttributeValue(
                            elem.as_ptr(),
                            focus_cf.as_ptr(),
                            kCFBooleanTrue,
                        )
                    };
                }
                if ax_attr_is_settable(elem.as_ptr(), "AXValue")
                    && let (Some(attr_cf), Some(val_cf)) =
                        (cf_string_from_str("AXValue"), cf_string_from_str(&value))
                {
                    let err = unsafe {
                        AXUIElementSetAttributeValue(
                            elem.as_ptr(),
                            attr_cf.as_ptr(),
                            val_cf.as_ptr(),
                        )
                    };
                    if err == K_AX_ERROR_SUCCESS {
                        let role = ax_attr_string(elem.as_ptr(), "AXRole");
                        let subrole = ax_attr_string(elem.as_ptr(), "AXSubrole");
                        let readback = ax_attr_value_text(elem.as_ptr(), "AXValue");
                        if crate::verify_ax_set_value_readback(
                            &value,
                            readback.as_deref(),
                            role.as_deref(),
                            subrole.as_deref(),
                        ) {
                            return Ok(());
                        }
                    }
                }
                // SetValue replaces the field; the fallback must do the same.
                if bounds.is_empty() {
                    return Err(PlatformError::Backend(format!(
                        "Cannot focus AX node {node_id} for value replacement"
                    )));
                }
                let (cx, cy) = bounds.center();
                self.click(cx, cy, MouseButton::Left)?;
                std::thread::sleep(SET_VALUE_FOCUS_SETTLE);
                self.press_keys("Cmd+A")?;
                std::thread::sleep(SET_VALUE_FOCUS_SETTLE);
                self.type_text(&value)
            }
            AxAction::ShowMenu => {
                if let Some(act_cf) = cf_string_from_str("AXShowMenu") {
                    let err = unsafe { AXUIElementPerformAction(elem.as_ptr(), act_cf.as_ptr()) };
                    if err == K_AX_ERROR_SUCCESS {
                        return Ok(());
                    }
                }
                if !bounds.is_empty() {
                    let (cx, cy) = bounds.center();
                    return self.click(cx, cy, MouseButton::Right);
                }
                Err(PlatformError::Backend(format!(
                    "AXShowMenu failed for node id {node_id} and element has empty bounds"
                )))
            }
        }
    }
}

/// macOS virtual keycode for the Return key.
const MACOS_VIRTUAL_KEY_RETURN: u16 = 0x24;

/// Number of interpolated `mouseDragged` events used for a drag lasting `duration`.
fn drag_step_count(duration: Duration) -> usize {
    ((duration.as_millis() / 12) as usize).clamp(4, 60)
}

/// One synthesized event produced by [`plan_type_text_events`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum TextEvent {
    /// A `CGEventKeyboardSetUnicodeString` payload (at most `MAX_UNICODE_CHUNK_UNITS` units).
    Unicode(Vec<u16>),
    /// A physical key press (down + up) identified by macOS virtual keycode.
    Key(u16),
}

/// Returns `true` when the frontmost application is a macOS terminal emulator that benefits from
/// smaller UTF-16 chunks and slightly wider inter-event pacing.
fn is_terminal_app(app_name: &str, bundle_id: Option<&str>) -> bool {
    let lower_name = app_name.trim().to_ascii_lowercase();
    let lower_bid = bundle_id.map(|b| b.trim().to_ascii_lowercase());
    matches!(
        lower_name.as_str(),
        "terminal"
            | "iterm"
            | "iterm2"
            | "ghostty"
            | "warp"
            | "kitty"
            | "alacritty"
            | "wezterm"
            | "hyper"
    ) || lower_bid.as_deref().is_some_and(|b| {
        b == "com.apple.terminal"
            || b.starts_with("com.googlecode.iterm2")
            || b.starts_with("com.mitchellh.ghostty")
            || b.starts_with("dev.warp.warp")
            || b.starts_with("net.kovidgoyal.kitty")
            || b.starts_with("org.alacritty")
            || b.starts_with("com.github.wez.wezterm")
            || b.starts_with("co.zeit.hyper")
    })
}

/// Creates a private `CGEventSource` so synthetic keystrokes never inherit stale physical HID
/// modifier flags.
fn private_event_source() -> Option<CfRef> {
    unsafe { CfRef::from_owned(CGEventSourceCreate(K_CG_EVENT_SOURCE_STATE_PRIVATE)) }
}

/// Plans the event sequence for long text typed via [`InputInjector::type_text`].
///
/// * Line breaks (`\n`, `\r`, `\r\n`) become real Return key presses so Terminal, editors, and
///   web inputs treat them exactly like pressing Return.
/// * Every other control character (tab, etc.) is posted as its own isolated one-character event.
///   AppKit treats an event whose unicode string *starts* with a control character (for example
///   `"\nLine two is here now"`) as that single key and silently drops the rest of the string, so
///   chunking must never place a control character at the start of a multi-character payload.
/// * Plain text is packed into chunks of at most `max_chunk_units` UTF-16 code units (clamped to
///   `2..=MAX_UNICODE_CHUNK_UNITS`, never splitting surrogate pairs).
fn plan_type_text_events_with_chunk_limit(text: &str, max_chunk_units: usize) -> Vec<TextEvent> {
    let chunk_limit = max_chunk_units.clamp(2, MAX_UNICODE_CHUNK_UNITS);
    let mut events = Vec::new();
    let mut current: Vec<u16> = Vec::new();
    fn flush(current: &mut Vec<u16>, events: &mut Vec<TextEvent>) {
        if !current.is_empty() {
            events.push(TextEvent::Unicode(std::mem::take(current)));
        }
    }
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                flush(&mut current, &mut events);
                events.push(TextEvent::Key(MACOS_VIRTUAL_KEY_RETURN));
            }
            '\n' => {
                flush(&mut current, &mut events);
                events.push(TextEvent::Key(MACOS_VIRTUAL_KEY_RETURN));
            }
            _ if ch.is_control() => {
                flush(&mut current, &mut events);
                let mut buf = [0u16; 2];
                let units = ch.encode_utf16(&mut buf);
                events.push(TextEvent::Unicode(units.to_vec()));
            }
            _ => {
                let mut buf = [0u16; 2];
                let encoded = ch.encode_utf16(&mut buf);
                if !current.is_empty() && current.len() + encoded.len() > chunk_limit {
                    flush(&mut current, &mut events);
                }
                current.extend_from_slice(encoded);
                if current.len() >= chunk_limit {
                    flush(&mut current, &mut events);
                }
            }
        }
    }
    flush(&mut current, &mut events);
    events
}

#[cfg(test)]
fn plan_type_text_events(text: &str) -> Vec<TextEvent> {
    plan_type_text_events_with_chunk_limit(text, MAX_UNICODE_CHUNK_UNITS)
}

/// Splits `text` into UTF-16 chunks of at most `max_units` code units without ever splitting a
/// surrogate pair (emoji / other non-BMP scalars).
#[cfg(test)]
fn utf16_chunks(text: &str, max_units: usize) -> Vec<Vec<u16>> {
    let max_units = max_units.max(2);
    let mut chunks = Vec::new();
    let mut current: Vec<u16> = Vec::new();
    for ch in text.chars() {
        let mut buf = [0u16; 2];
        let encoded = ch.encode_utf16(&mut buf);
        if !current.is_empty() && current.len() + encoded.len() > max_units {
            chunks.push(std::mem::take(&mut current));
        }
        current.extend_from_slice(encoded);
        if current.len() >= max_units {
            chunks.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// US-layout symbol produced by holding Shift + `base`.
fn shifted_symbol_base(c: char) -> Option<char> {
    Some(match c {
        '!' => '1',
        '@' => '2',
        '#' => '3',
        '$' => '4',
        '%' => '5',
        '^' => '6',
        '&' => '7',
        '*' => '8',
        '(' => '9',
        ')' => '0',
        '_' => '-',
        '+' => '=',
        '{' => '[',
        '}' => ']',
        '|' => '\\',
        ':' => ';',
        '"' => '\'',
        '<' => ',',
        '>' => '.',
        '?' => '/',
        '~' => '`',
        _ => return None,
    })
}

fn parse_macos_chord(chord: &str) -> PlatformResult<(u16, u64)> {
    let parsed = parse_key_chord(chord)?;
    let flags = parsed.macos_event_flags();
    if let Some(code) = parsed.macos_virtual_keycode() {
        return Ok((code, flags));
    }
    // Shifted punctuation (`?`, `!`, `@`, `+`, …) is typed with the base key plus Shift.
    if let KeyCode::Char(c) = parsed.key
        && let Some(base) = shifted_symbol_base(c)
        && let Some(code) = (KeyChord {
            modifiers: Vec::new(),
            key: KeyCode::Char(base),
        })
        .macos_virtual_keycode()
    {
        return Ok((code, flags | K_CG_EVENT_FLAG_MASK_SHIFT));
    }
    Err(PlatformError::InvalidInput(format!(
        "unsupported macOS key in chord '{chord}'"
    )))
}

/// Resolves a human-readable chord into a macOS virtual keycode and `CGEventFlags`.
///
/// Friendly punctuation names (`Cmd+Plus`, `Alt+Period`, ...) are normalized by the shared
/// [`parse_key_chord`] parser so every OS backend resolves them identically.
fn resolve_macos_key_chord(chord: &str) -> PlatformResult<(u16, u64)> {
    parse_macos_chord(chord)
}

/// Smoothstep easing curve `t^2 * (3 - 2t)` for natural pointer acceleration and deceleration.
fn smoothstep(t: f64) -> f64 {
    let clamped = t.clamp(0.0, 1.0);
    clamped * clamped * (3.0 - 2.0 * clamped)
}

/// Samples a smooth Catmull-Rom spline through `points` (with clamped endpoints) so multi-point
/// canvas strokes follow natural curves while passing through every control point.
fn sample_catmull_rom_polyline(
    points: &[(f32, f32)],
    samples_per_segment: usize,
) -> Vec<(f32, f32)> {
    if points.len() < 2 {
        return points.to_vec();
    }
    let steps = samples_per_segment.max(1);
    let n = points.len();
    let mut out = Vec::with_capacity((n - 1) * steps + 1);
    out.push(points[0]);

    for i in 0..(n - 1) {
        let p0 = if i == 0 { points[0] } else { points[i - 1] };
        let p1 = points[i];
        let p2 = points[i + 1];
        let p3 = if i + 2 < n {
            points[i + 2]
        } else {
            points[n - 1]
        };

        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let x = 0.5
                * ((2.0 * p1.0)
                    + (-p0.0 + p2.0) * t
                    + (2.0 * p0.0 - 5.0 * p1.0 + 4.0 * p2.0 - p3.0) * t2
                    + (-p0.0 + 3.0 * p1.0 - 3.0 * p2.0 + p3.0) * t3);
            let y = 0.5
                * ((2.0 * p1.1)
                    + (-p0.1 + p2.1) * t
                    + (2.0 * p0.1 - 5.0 * p1.1 + 4.0 * p2.1 - p3.1) * t2
                    + (-p0.1 + 3.0 * p1.1 - 3.0 * p2.1 + p3.1) * t3);
            out.push((x, y));
        }
    }
    // Pin the final sample strictly to the requested endpoint.
    if let Some(last) = out.last_mut() {
        *last = points[n - 1];
    }
    out
}

/// Returns `true` when `type_text` should use the guarded clipboard paste+restore fast path:
/// non-ASCII (CJK/emoji), multiline, or `> 48` char strings outside terminal emulators.
fn should_use_clipboard_paste(text: &str, is_terminal: bool) -> bool {
    if is_terminal || text.is_empty() {
        return false;
    }
    !text.is_ascii()
        || text.contains('\n')
        || text.contains('\r')
        || text.chars().count() > CLIPBOARD_PASTE_CHAR_THRESHOLD
}

unsafe fn msg_send_bool_id_id(receiver: ObjcId, sel: ObjcSel, arg1: ObjcId, arg2: ObjcId) -> bool {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId, ObjcId) -> bool =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg1, arg2) }
}

/// Returns `true` when a macOS pasteboard UTI represents plain text that can be faithfully
/// round-tripped via `NSPasteboard` `public.utf8-plain-text` without losing formatting or binary
/// payloads.
fn is_plain_text_pasteboard_type(uti: &str) -> bool {
    matches!(
        uti,
        "public.utf8-plain-text"
            | "public.plain-text"
            | "public.text"
            | "public.utf16-plain-text"
            | "public.utf16-external-plain-text"
            | "com.apple.traditional-mac-plain-text"
            | "NSStringPboardType"
            | "NeXT plain ascii pasteboard type"
            | "CorePasteboardFlavorType 0x75743136"
            | "CorePasteboardFlavorType 0x75746638"
            | "CorePasteboardFlavorType 0x54455854"
    )
}

/// Fail-closed guard for the clipboard paste fast path: returns `true` only when the general
/// pasteboard is empty (`item_count == 0`) or holds a single item whose representations are all
/// standard plain-text UTIs.
///
/// Multi-item clipboards, images, file URLs, RTF, HTML, custom app payloads, and concealed/
/// transient password-manager entries return `false` so `type_text` bypasses the clipboard fast
/// path and uses normal Unicode keystroke injection without ever destroying user clipboard data.
fn pasteboard_is_safe_plain_text_only(item_count: usize, types: &[String]) -> bool {
    match item_count {
        0 => types.is_empty(),
        1 => !types.is_empty() && types.iter().all(|t| is_plain_text_pasteboard_type(t)),
        _ => false,
    }
}

impl MacOsPlatform {
    /// Pastes `text` via `NSPasteboard` + `Cmd+V` and restores the previous string clipboard
    /// entry only if `changeCount` still matches our write (never clobbering user copies).
    ///
    /// Bypasses the clipboard fast path (`Ok(false)`) whenever the general pasteboard contains
    /// non-plain-text items (multiple items, images, file URLs, RTF, HTML, or concealed data)
    /// that cannot be faithfully restored as plain text.
    fn paste_text_via_clipboard(&self, text: &str) -> PlatformResult<bool> {
        let Some(uti) = cf_string_from_str("public.utf8-plain-text") else {
            return Ok(false);
        };
        let Some(new_ns_str) = cf_string_from_str(text) else {
            return Ok(false);
        };

        let (prev_text, our_change_count) = unsafe {
            let pool = objc_autoreleasePoolPush();
            let pb_cls = objc_getClass(c"NSPasteboard".as_ptr());
            if pb_cls.is_null() {
                objc_autoreleasePoolPop(pool);
                return Ok(false);
            }
            let pb = msg_send_id0(pb_cls, objc_sel(c"generalPasteboard"));
            if pb.is_null() {
                objc_autoreleasePoolPop(pool);
                return Ok(false);
            }

            // Inspect all pasteboard items and their declared UTIs before touching the clipboard.
            let items = msg_send_id0(pb, objc_sel(c"pasteboardItems"));
            if items.is_null() {
                objc_autoreleasePoolPop(pool);
                return Ok(false);
            }
            let item_count = msg_send_usize0(items, objc_sel(c"count"));
            if item_count > 1 {
                objc_autoreleasePoolPop(pool);
                return Ok(false);
            }
            let mut item_types: Vec<String> = Vec::new();
            if item_count == 1 {
                let item0 = msg_send_id_usize(items, objc_sel(c"objectAtIndex:"), 0);
                if item0.is_null() {
                    objc_autoreleasePoolPop(pool);
                    return Ok(false);
                }
                let ns_types = msg_send_id0(item0, objc_sel(c"types"));
                if ns_types.is_null() {
                    objc_autoreleasePoolPop(pool);
                    return Ok(false);
                }
                let type_count = msg_send_usize0(ns_types, objc_sel(c"count"));
                item_types.reserve(type_count);
                for i in 0..type_count {
                    let ns_t = msg_send_id_usize(ns_types, objc_sel(c"objectAtIndex:"), i);
                    if ns_t.is_null() {
                        objc_autoreleasePoolPop(pool);
                        return Ok(false);
                    }
                    let utf8 = msg_send_id0(ns_t, objc_sel(c"UTF8String"));
                    if utf8.is_null() {
                        objc_autoreleasePoolPop(pool);
                        return Ok(false);
                    }
                    item_types.push(
                        CStr::from_ptr(utf8.cast::<c_char>())
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
            }
            if !pasteboard_is_safe_plain_text_only(item_count, &item_types) {
                objc_autoreleasePoolPop(pool);
                return Ok(false);
            }

            let prev_obj = msg_send_id_id(pb, objc_sel(c"stringForType:"), uti.as_ptr() as ObjcId);
            let prev_text = if !prev_obj.is_null() {
                let utf8 = msg_send_id0(prev_obj, objc_sel(c"UTF8String"));
                if !utf8.is_null() {
                    Some(
                        CStr::from_ptr(utf8.cast::<c_char>())
                            .to_string_lossy()
                            .into_owned(),
                    )
                } else {
                    None
                }
            } else {
                None
            };
            // If an item existed on the pasteboard but we could not read its plain-text string,
            // fail closed and bypass the clipboard fast path rather than discarding it.
            if item_count == 1 && prev_text.is_none() {
                objc_autoreleasePoolPop(pool);
                return Ok(false);
            }

            let _ = msg_send_isize0(pb, objc_sel(c"clearContents"));
            let ok = msg_send_bool_id_id(
                pb,
                objc_sel(c"setString:forType:"),
                new_ns_str.as_ptr() as ObjcId,
                uti.as_ptr() as ObjcId,
            );
            if !ok {
                if let Some(prev) = prev_text.as_deref()
                    && let Some(prev_cf) = cf_string_from_str(prev)
                {
                    let _ = msg_send_isize0(pb, objc_sel(c"clearContents"));
                    let _ = msg_send_bool_id_id(
                        pb,
                        objc_sel(c"setString:forType:"),
                        prev_cf.as_ptr() as ObjcId,
                        uti.as_ptr() as ObjcId,
                    );
                }
                objc_autoreleasePoolPop(pool);
                return Ok(false);
            }
            let change_count = msg_send_isize0(pb, objc_sel(c"changeCount"));
            objc_autoreleasePoolPop(pool);
            (prev_text, change_count)
        };

        let paste_res = self.press_keys("Cmd+V");
        std::thread::sleep(CLIPBOARD_PASTE_SETTLE);

        // Restore previous clipboard string ONLY if nothing else wrote to the pasteboard.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let pb_cls = objc_getClass(c"NSPasteboard".as_ptr());
            if !pb_cls.is_null() {
                let pb = msg_send_id0(pb_cls, objc_sel(c"generalPasteboard"));
                if !pb.is_null() {
                    let current_count = msg_send_isize0(pb, objc_sel(c"changeCount"));
                    if current_count == our_change_count {
                        let _ = msg_send_isize0(pb, objc_sel(c"clearContents"));
                        if let Some(prev) = prev_text.as_deref()
                            && let Some(prev_cf) = cf_string_from_str(prev)
                        {
                            let _ = msg_send_bool_id_id(
                                pb,
                                objc_sel(c"setString:forType:"),
                                prev_cf.as_ptr() as ObjcId,
                                uti.as_ptr() as ObjcId,
                            );
                        }
                    }
                }
            }
            objc_autoreleasePoolPop(pool);
        }

        paste_res?;
        Ok(true)
    }
}

impl InputInjector for MacOsPlatform {
    fn click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        self.invalidate_ax_cache();
        let pt = Self::validated_point(x, y)?;
        let (down_type, up_type, cg_button) = Self::mouse_event_pair(button);
        // Move first and settle 12ms so hover/first-mouse tracking state is warm before press.
        Self::post_mouse_event(K_CG_EVENT_MOUSE_MOVED, pt, K_CG_MOUSE_BUTTON_LEFT, None)?;
        std::thread::sleep(CLICK_HOVER_SETTLE);
        Self::post_mouse_event(down_type, pt, cg_button, Some(1))?;
        std::thread::sleep(CLICK_PRESS_HOLD);
        Self::post_mouse_event(up_type, pt, cg_button, Some(1))
    }

    fn double_click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        self.invalidate_ax_cache();
        let pt = Self::validated_point(x, y)?;
        let (down_type, up_type, cg_button) = Self::mouse_event_pair(button);
        Self::post_mouse_event(K_CG_EVENT_MOUSE_MOVED, pt, K_CG_MOUSE_BUTTON_LEFT, None)?;
        std::thread::sleep(CLICK_HOVER_SETTLE);
        Self::post_mouse_event(down_type, pt, cg_button, Some(1))?;
        std::thread::sleep(CLICK_PRESS_HOLD);
        Self::post_mouse_event(up_type, pt, cg_button, Some(1))?;
        // A short gap lets AppKit/Chromium advance click-count state before the second click.
        std::thread::sleep(DOUBLE_CLICK_GAP);
        Self::post_mouse_event(down_type, pt, cg_button, Some(2))?;
        std::thread::sleep(CLICK_PRESS_HOLD);
        Self::post_mouse_event(up_type, pt, cg_button, Some(2))
    }

    fn move_mouse(&self, x: f32, y: f32) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        let pt = Self::validated_point(x, y)?;
        Self::post_mouse_event(K_CG_EVENT_MOUSE_MOVED, pt, K_CG_MOUSE_BUTTON_LEFT, None)
    }

    fn drag(
        &self,
        from_x: f32,
        from_y: f32,
        to_x: f32,
        to_y: f32,
        duration_ms: u64,
    ) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        self.invalidate_ax_cache();
        let from = Self::validated_point(from_x, from_y)?;
        let to = Self::validated_point(to_x, to_y)?;
        let duration = Duration::from_millis(if duration_ms == 0 {
            DEFAULT_DRAG_DURATION_MS
        } else {
            duration_ms.min(10_000)
        });
        let steps = drag_step_count(duration).max(1);
        // Warm hover/first-mouse state (15ms), press, and hold (20ms) so canvas/drag handlers grab.
        Self::post_mouse_event(K_CG_EVENT_MOUSE_MOVED, from, K_CG_MOUSE_BUTTON_LEFT, None)?;
        std::thread::sleep(DRAG_HOVER_SETTLE);
        Self::post_mouse_event(
            K_CG_EVENT_LEFT_MOUSE_DOWN,
            from,
            K_CG_MOUSE_BUTTON_LEFT,
            Some(1),
        )?;
        std::thread::sleep(DRAG_GRAB_HOLD);
        let started = Instant::now();
        for step in 1..=steps {
            let progress = step as f64 / steps as f64;
            let eased = smoothstep(progress);
            // Pace each dragged event against absolute elapsed time so timer coalescing on
            // `sleep` does not stretch the drag far past the requested duration.
            let target = duration.mul_f64(progress);
            let elapsed = started.elapsed();
            if target > elapsed {
                std::thread::sleep(target - elapsed);
            }
            let pt = CGPoint {
                x: from.x + (to.x - from.x) * eased,
                y: from.y + (to.y - from.y) * eased,
            };
            Self::post_mouse_event(
                K_CG_EVENT_LEFT_MOUSE_DRAGGED,
                pt,
                K_CG_MOUSE_BUTTON_LEFT,
                None,
            )?;
        }
        // Dwell at destination (20ms) before release so drop targets settle cleanly.
        std::thread::sleep(DRAG_END_DWELL);
        Self::post_mouse_event(
            K_CG_EVENT_LEFT_MOUSE_UP,
            to,
            K_CG_MOUSE_BUTTON_LEFT,
            Some(1),
        )
    }

    fn stroke(&self, points: &[(f32, f32)], duration_ms: u64) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        self.invalidate_ax_cache();
        if points.len() < 2 {
            return Err(PlatformError::InvalidInput(
                "stroke requires at least 2 points".into(),
            ));
        }
        for &(x, y) in points {
            let _ = Self::validated_point(x, y)?;
        }
        let sampled = sample_catmull_rom_polyline(points, 8);
        let first = Self::validated_point(sampled[0].0, sampled[0].1)?;
        let last_pt = sampled[sampled.len() - 1];
        let last = Self::validated_point(last_pt.0, last_pt.1)?;
        let duration = Duration::from_millis(if duration_ms == 0 {
            DEFAULT_DRAG_DURATION_MS
        } else {
            duration_ms.min(10_000)
        });

        Self::post_mouse_event(K_CG_EVENT_MOUSE_MOVED, first, K_CG_MOUSE_BUTTON_LEFT, None)?;
        std::thread::sleep(DRAG_HOVER_SETTLE);
        Self::post_mouse_event(
            K_CG_EVENT_LEFT_MOUSE_DOWN,
            first,
            K_CG_MOUSE_BUTTON_LEFT,
            Some(1),
        )?;
        std::thread::sleep(DRAG_GRAB_HOLD);

        let total_steps = (sampled.len() - 1).max(1);
        let started = Instant::now();
        for (idx, &(sx, sy)) in sampled.iter().enumerate().skip(1) {
            let progress = idx as f64 / total_steps as f64;
            let target = duration.mul_f64(progress);
            let elapsed = started.elapsed();
            if target > elapsed {
                std::thread::sleep(target - elapsed);
            }
            let pt = Self::validated_point(sx, sy)?;
            Self::post_mouse_event(
                K_CG_EVENT_LEFT_MOUSE_DRAGGED,
                pt,
                K_CG_MOUSE_BUTTON_LEFT,
                None,
            )?;
        }

        std::thread::sleep(DRAG_END_DWELL);
        Self::post_mouse_event(
            K_CG_EVENT_LEFT_MOUSE_UP,
            last,
            K_CG_MOUSE_BUTTON_LEFT,
            Some(1),
        )
    }

    fn type_text(&self, text: &str) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        if text.is_empty() {
            return Ok(());
        }
        self.invalidate_ax_cache();
        let frontmost = self.frontmost_app().ok();
        if let Some(pid) = frontmost.as_ref().and_then(|app| app.pid) {
            let (_, did_raise) = ensure_frontmost_window_focused_for_pid(pid);
            if did_raise {
                std::thread::sleep(Duration::from_millis(25));
            }
        }
        let is_terminal = frontmost
            .as_ref()
            .is_some_and(|app| is_terminal_app(&app.name, app.bundle_id.as_deref()));

        // Guarded clipboard paste+restore fast path for non-ASCII (CJK/emoji), multiline, or
        // long (> 48 char) text outside terminal emulators.
        if should_use_clipboard_paste(text, is_terminal)
            && self.paste_text_via_clipboard(text).unwrap_or(false)
        {
            std::thread::sleep(POST_TYPE_SETTLE_GAP);
            return Ok(());
        }
        let source_guard = private_event_source();
        let source = source_guard
            .as_ref()
            .map_or(std::ptr::null(), CfRef::as_ptr);

        let post_key = |keycode: u16| -> PlatformResult<()> {
            unsafe {
                let down = CGEventCreateKeyboardEvent(source, keycode, true);
                let up = CGEventCreateKeyboardEvent(source, keycode, false);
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
                CGEventSetFlags(down, 0);
                CGEventSetFlags(up, 0);
                CGEventPost(K_CG_HID_EVENT_TAP, down);
                std::thread::sleep(KEY_DOWN_UP_GAP);
                CGEventPost(K_CG_HID_EVENT_TAP, up);
                CFRelease(down as *const c_void);
                CFRelease(up as *const c_void);
            }
            Ok(())
        };
        let post_utf16 = |units: &[u16]| -> PlatformResult<()> {
            unsafe {
                let down = CGEventCreateKeyboardEvent(source, 0, true);
                let up = CGEventCreateKeyboardEvent(source, 0, false);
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
                // Clear any physically held modifier flags so typed text is never read as shortcuts.
                CGEventSetFlags(down, 0);
                CGEventSetFlags(up, 0);
                CGEventKeyboardSetUnicodeString(down, units.len(), units.as_ptr());
                CGEventKeyboardSetUnicodeString(up, units.len(), units.as_ptr());
                CGEventPost(K_CG_HID_EVENT_TAP, down);
                std::thread::sleep(KEY_DOWN_UP_GAP);
                CGEventPost(K_CG_HID_EVENT_TAP, up);
                CFRelease(down as *const c_void);
                CFRelease(up as *const c_void);
            }
            Ok(())
        };

        // Short inputs (<= 64 chars, e.g. shell commands, Calculator expressions, search queries)
        // are posted one character per CGEvent with explicit down/up and inter-event pacing so
        // Terminal and AppKit apps receive every keystroke losslessly.
        if text.chars().count() <= SHORT_TEXT_PER_CHAR_LIMIT {
            let char_gap = if is_terminal {
                TERMINAL_PER_CHAR_TYPE_GAP
            } else {
                PER_CHAR_TYPE_GAP
            };
            let mut buf = [0u16; 2];
            let mut chars = text.chars().peekable();
            while let Some(ch) = chars.next() {
                match ch {
                    '\r' => {
                        if chars.peek() == Some(&'\n') {
                            chars.next();
                        }
                        post_key(MACOS_VIRTUAL_KEY_RETURN)?;
                        std::thread::sleep(RETURN_KEY_GAP);
                    }
                    '\n' => {
                        post_key(MACOS_VIRTUAL_KEY_RETURN)?;
                        std::thread::sleep(RETURN_KEY_GAP);
                    }
                    _ => {
                        post_utf16(ch.encode_utf16(&mut buf))?;
                        std::thread::sleep(char_gap);
                    }
                }
            }
        } else {
            // Longer bulk text is packed into paced UTF-16 chunks (smaller in terminal emulators),
            // with line breaks sent as real Return presses and control characters isolated into
            // their own events.
            let chunk_limit = if is_terminal {
                TERMINAL_UNICODE_CHUNK_UNITS
            } else {
                MAX_UNICODE_CHUNK_UNITS
            };
            let chunk_gap = if is_terminal {
                TERMINAL_CHUNK_TYPE_GAP
            } else {
                CHUNK_TYPE_GAP
            };
            for event in plan_type_text_events_with_chunk_limit(text, chunk_limit) {
                match event {
                    TextEvent::Unicode(units) => {
                        post_utf16(&units)?;
                        std::thread::sleep(chunk_gap);
                    }
                    TextEvent::Key(keycode) => {
                        post_key(keycode)?;
                        std::thread::sleep(RETURN_KEY_GAP);
                    }
                }
            }
        }
        std::thread::sleep(POST_TYPE_SETTLE_GAP);
        Ok(())
    }

    fn press_keys(&self, chord: &str) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        self.invalidate_ax_cache();
        let (keycode, flags) = resolve_macos_key_chord(chord)?;
        let source_guard = private_event_source();
        let source = source_guard
            .as_ref()
            .map_or(std::ptr::null(), CfRef::as_ptr);

        unsafe {
            let down = CGEventCreateKeyboardEvent(source, keycode, true);
            let up = CGEventCreateKeyboardEvent(source, keycode, false);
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
            // Always set flags explicitly (including 0) so physically held modifiers do not leak.
            CGEventSetFlags(down, flags);
            CGEventSetFlags(up, flags);
            CGEventPost(K_CG_HID_EVENT_TAP, down);
            std::thread::sleep(KEY_DOWN_UP_GAP);
            CGEventPost(K_CG_HID_EVENT_TAP, up);
            CFRelease(down as *const c_void);
            CFRelease(up as *const c_void);
        }
        Ok(())
    }

    fn scroll(&self, x: f32, y: f32, delta_x: i32, delta_y: i32) -> PlatformResult<()> {
        self.ensure_accessibility()?;
        self.invalidate_ax_cache();
        let pt = Self::validated_point(x, y)?;
        Self::post_mouse_event(K_CG_EVENT_MOUSE_MOVED, pt, K_CG_MOUSE_BUTTON_LEFT, None)?;
        if delta_x == 0 && delta_y == 0 {
            return Ok(());
        }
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
            CGEventSetFlags(event, 0);
            CGEventPost(K_CG_HID_EVENT_TAP, event);
            CFRelease(event as *const c_void);
        }
        Ok(())
    }
}

fn quote_security_interactive_arg(label: &str, value: &str) -> PlatformResult<String> {
    if value.chars().any(|c| matches!(c, '\r' | '\n' | '\0')) {
        return Err(PlatformError::InvalidInput(format!(
            "{label} cannot contain control characters"
        )));
    }
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        if matches!(ch, '"' | '\\') {
            out.push('\\');
        }
        out.push(ch);
    }
    out.push('"');
    Ok(out)
}

fn build_security_set_secret_stdin(
    service: &str,
    key: &str,
    value: &str,
) -> PlatformResult<String> {
    if key.trim().is_empty() {
        return Err(PlatformError::InvalidInput(
            "secret key cannot be empty".into(),
        ));
    }
    let service_quoted = quote_security_interactive_arg("keychain service", service)?;
    let key_quoted = quote_security_interactive_arg("secret key", key)?;
    if value.is_empty() {
        return Ok(format!(
            "add-generic-password -U -s {service_quoted} -a {key_quoted} -w \"\"\n"
        ));
    }
    let mut hex = String::with_capacity(value.len() * 2);
    for byte in value.as_bytes() {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(format!(
        "add-generic-password -U -s {service_quoted} -a {key_quoted} -X {hex}\n"
    ))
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
        let stdin_script = build_security_set_secret_stdin(&self.keychain_service, key, value)?;
        let mut child = Command::new("/usr/bin/security")
            .arg("-i")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(stdin_script.as_bytes())?;
        }

        let output = child.wait_with_output()?;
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

    fn apply_floating_hud_style(&self, enabled: bool) -> PlatformResult<()> {
        let hints = {
            let mut guard = self.state.lock().unwrap();
            guard.floating_hud_enabled = enabled;
            guard.overlay_hints
        };
        let _ = apply_to_front_app_windows_with_hints(enabled, &hints, self)?;
        Ok(())
    }
}

impl PlatformBackend for MacOsPlatform {
    fn os_name(&self) -> &'static str {
        "macos"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cf_string_roundtrip_and_release() {
        let cf = cf_string_from_str("AXFocusedWindow — Cue 日本語").unwrap();
        let roundtrip = cf_string_to_rust(cf.as_ptr()).unwrap();
        assert_eq!(roundtrip, "AXFocusedWindow — Cue 日本語");
    }

    #[test]
    fn browser_applescript_supports_all_target_browsers() {
        let safari = browser_applescript_for_app("Safari", Some("com.apple.Safari")).unwrap();
        assert!(safari.contains("current tab"));

        let chrome =
            browser_applescript_for_app("Google Chrome", Some("com.google.Chrome")).unwrap();
        assert!(chrome.contains("active tab"));

        let arc = browser_applescript_for_app("Arc", Some("company.thebrowser.Browser")).unwrap();
        assert!(arc.contains("active tab"));

        let brave =
            browser_applescript_for_app("Brave Browser", Some("com.brave.Browser")).unwrap();
        assert!(brave.contains("active tab"));

        let aere = browser_applescript_for_app("Aere Browser", Some("com.aere.browser")).unwrap();
        assert!(aere.contains("active tab"));

        assert!(browser_applescript_for_app("Finder", Some("com.apple.finder")).is_none());
    }

    #[test]
    fn normalize_browser_url_filters_invalid_values() {
        assert_eq!(
            normalize_browser_url("  https://aere.dev/cue \n").as_deref(),
            Some("https://aere.dev/cue")
        );
        assert_eq!(
            normalize_browser_url("http://localhost:3000").as_deref(),
            Some("http://localhost:3000")
        );
        assert_eq!(normalize_browser_url("missing value"), None);
        assert_eq!(normalize_browser_url(""), None);
        assert_eq!(normalize_browser_url("not a url"), None);
    }

    #[test]
    fn top_left_to_appkit_rect_converts_y_origin_accurately() {
        // Top-edge notch overlay on a 982pt tall display sits at AppKit y = 982 - 0 - 88 = 894.
        let top_left = RectF::new(546.0, 0.0, 420.0, 88.0);
        let appkit = top_left_to_appkit_rect(982.0, top_left);
        assert!((appkit.origin.x - 546.0).abs() < 0.01);
        assert!((appkit.origin.y - 894.0).abs() < 0.01);
        assert!((appkit.size.width - 420.0).abs() < 0.01);
        assert!((appkit.size.height - 88.0).abs() < 0.01);
    }

    #[test]
    fn floating_hud_collection_behavior_and_levels_match_appkit_constants() {
        assert_eq!(NS_NORMAL_WINDOW_LEVEL, 0);
        assert_eq!(NS_FLOATING_WINDOW_LEVEL, 3);
        assert_eq!(NS_STATUS_WINDOW_LEVEL, 25);
        assert_eq!(FLOATING_HUD_COLLECTION_BEHAVIOR, 0x111);
    }

    #[test]
    fn tray_menu_tag_roundtrip_covers_all_commands() {
        let mut seen_tags = HashSet::new();
        for cmd in TrayCommand::ALL {
            let tag = tray_command_to_menu_tag(cmd);
            assert!(tag > 0, "menu tag must be positive for {cmd:?}");
            assert!(
                seen_tags.insert(tag),
                "duplicate menu tag {tag} for {cmd:?}"
            );
            assert_eq!(tray_command_from_menu_tag(tag), Some(cmd));
        }
        assert_eq!(tray_command_from_menu_tag(0), None);
        assert_eq!(tray_command_from_menu_tag(-1), None);
        assert_eq!(tray_command_from_menu_tag(999), None);
    }

    #[test]
    fn menu_status_header_and_labels_format_all_poses() {
        let ready = TrayState {
            pose: CuePose::Resting,
            live_dangerously: false,
            tooltip: String::new(),
        };
        assert_eq!(format_menu_status_header(&ready), "Aere Cue · Ready");
        assert_eq!(
            tray_listen_menu_label(CuePose::Resting),
            "Start Listening (⌥Space)"
        );

        let listening = TrayState {
            pose: CuePose::Listening,
            live_dangerously: false,
            tooltip: String::new(),
        };
        assert_eq!(
            format_menu_status_header(&listening),
            "Aere Cue · Listening"
        );
        assert_eq!(
            tray_listen_menu_label(CuePose::Listening),
            "Stop Listening (⌥Space)"
        );

        let acting_live = TrayState {
            pose: CuePose::Acting,
            live_dangerously: true,
            tooltip: String::new(),
        };
        assert_eq!(
            format_menu_status_header(&acting_live),
            "Aere Cue · Acting ⚡"
        );

        for pose in CuePose::ALL {
            let safe_sym = tray_pose_sf_symbol(pose, false);
            let live_sym = tray_pose_sf_symbol(pose, true);
            assert!(!safe_sym.is_empty());
            assert!(!live_sym.is_empty());
        }
    }

    #[test]
    fn tray_target_objc_class_registers_idempotently() {
        let cls1 = register_tray_target_class();
        let cls2 = register_tray_target_class();
        assert!(!cls1.is_null());
        assert_eq!(cls1, cls2);
    }

    #[test]
    fn macos_status_item_and_floating_hud_are_safe_in_headless_tests() {
        let received = Arc::new(Mutex::new(Vec::new()));
        let received_clone = Arc::clone(&received);
        let item = MacOsStatusItem::with_callback(Some(Arc::new(move |cmd| {
            received_clone.lock().unwrap().push(cmd);
        })))
        .unwrap();

        for pose in CuePose::ALL {
            let live = pose == CuePose::Error || pose == CuePose::Acting;
            let state = TrayState {
                pose,
                live_dangerously: live,
                tooltip: format!("Cue — {pose:?}"),
            };
            item.apply_state(&state).unwrap();
            assert!(!item.last_title().is_empty());
            assert!(item.last_tooltip().contains("Cue"));
            assert!(item.last_status_header().starts_with("Aere Cue · "));
            assert_eq!(item.last_live_dangerously(), live);
        }

        item.set_callback(None);
        drop(item);

        let default_item = MacOsStatusItem::new().unwrap();
        assert_eq!(default_item.last_status_header(), "Aere Cue · Ready");
        assert!(!default_item.last_live_dangerously());

        let platform = MacOsPlatform::new();
        assert!(!platform.is_floating_hud_enabled());
        platform.apply_floating_hud_style(true).unwrap();
        assert!(platform.is_floating_hud_enabled());
        platform.apply_floating_hud_style(false).unwrap();
        assert!(!platform.is_floating_hud_enabled());

        apply_to_front_app_windows(true).unwrap();
        apply_to_front_app_windows(false).unwrap();
    }

    #[test]
    fn hud_seamless_chrome_masks_match_swift_status_pill_panel() {
        // Swift: StatusPillPanel(styleMask: [.borderless, .nonactivatingPanel]) == 0x80.
        assert_eq!(hud_borderless_style_mask(true), 0x80);
        assert_eq!(hud_borderless_style_mask(false), 0);

        // The seamless mask strips every titled/closable/miniaturizable/resizable/full-size bit.
        let panel_hud = hud_borderless_style_mask(true);
        for stripped in [
            NS_WINDOW_STYLE_MASK_TITLED,
            NS_WINDOW_STYLE_MASK_CLOSABLE,
            NS_WINDOW_STYLE_MASK_MINIATURIZABLE,
            NS_WINDOW_STYLE_MASK_RESIZABLE,
            NS_WINDOW_STYLE_MASK_FULL_SIZE_CONTENT_VIEW,
        ] {
            assert_eq!(panel_hud & stripped, 0);
        }

        // Restoring brings back the titled mask (GPUI panel: Titled | FullSizeContentView |
        // NonactivatingPanel; regular window: Titled | Closable | Miniaturizable | Resizable).
        assert_eq!(restored_titled_style_mask(true), 0x8081);
        assert_eq!(restored_titled_style_mask(false), 0x0f);
        assert_eq!(NS_WINDOW_TITLE_HIDDEN, 1);
        assert_eq!(NS_IMAGE_LEADING, 7);

        // Promoted windows remember their original mask so restore is exact & idempotent.
        let mut saved = HashMap::new();
        let original = restored_titled_style_mask(true);
        saved.entry(0x1000usize).or_insert(original);
        saved.entry(0x1000usize).or_insert(0);
        assert_eq!(saved.remove(&0x1000), Some(original));
        assert_eq!(saved.remove(&0x1000), None);
    }

    #[test]
    fn tray_icon_ops_cover_every_cue_pose_with_expressive_eyes() {
        let mut rendered = HashSet::new();
        for pose in CuePose::ALL {
            let ops = cue_tray_icon_ops(pose);
            // Every glyph carries the identical canonical vertical index card + top rule.
            assert_eq!(
                ops[0],
                CueIconOp::StrokeRoundedRect {
                    rect: (3.0, 2.0, 11.0, 14.0),
                    radius: 2.0,
                    line_width: 1.4,
                },
                "{pose:?}"
            );
            assert_eq!(
                ops[1],
                CueIconOp::StrokeLine {
                    from: (3.6, 5.0),
                    to: (13.4, 5.0),
                    line_width: 1.3,
                },
                "{pose:?}"
            );

            // All geometry stays on the 18×18 pt canvas (allowing half stroke-width overhang).
            let check = |x: f64, y: f64| {
                assert!(
                    (-0.5..=18.5).contains(&x) && (-0.5..=18.5).contains(&y),
                    "{pose:?} draws outside the 18×18 pt canvas at ({x}, {y})"
                );
            };
            for op in &ops {
                match op {
                    CueIconOp::StrokeRoundedRect { rect, .. }
                    | CueIconOp::FillOval { rect }
                    | CueIconOp::StrokeOval { rect, .. } => {
                        check(rect.0, rect.1);
                        check(rect.0 + rect.2, rect.1 + rect.3);
                    }
                    CueIconOp::StrokeLine { from, to, .. } => {
                        check(from.0, from.1);
                        check(to.0, to.1);
                    }
                    CueIconOp::StrokePolyline { points, .. } => {
                        for &(x, y) in points {
                            check(x, y);
                        }
                    }
                    CueIconOp::StrokeQuad {
                        from, control, to, ..
                    } => {
                        check(from.0, from.1);
                        check(control.0, control.1);
                        check(to.0, to.1);
                    }
                }
            }

            assert!(
                rendered.insert(format!("{ops:?}")),
                "duplicate glyph for {pose:?}"
            );
        }
        assert_eq!(
            rendered.len(),
            8,
            "every CuePose must render a distinct glyph"
        );

        let count = |pose: CuePose, f: fn(&CueIconOp) -> bool| {
            cue_tray_icon_ops(pose).iter().filter(|op| f(op)).count()
        };

        // Resting: awake vertical oval eyes only.
        assert_eq!(cue_tray_icon_ops(CuePose::Resting).len(), 4);
        assert_eq!(
            count(CuePose::Resting, |op| matches!(
                op,
                CueIconOp::FillOval { .. }
            )),
            2
        );
        // Paused: closed eyes (two round-capped lines), zero oval eyes.
        assert_eq!(
            count(CuePose::Paused, |op| matches!(
                op,
                CueIconOp::FillOval { .. }
            )),
            0
        );
        assert_eq!(
            count(CuePose::Paused, |op| matches!(
                op,
                CueIconOp::StrokeLine { line_width, .. } if (*line_width - 1.3).abs() < 1e-9
            )),
            3 // top rule + two closed-eye lids
        );
        // Done: happy `^ ^` quadratic arcs, zero oval eyes.
        assert_eq!(
            count(CuePose::Done, |op| matches!(
                op,
                CueIconOp::StrokeQuad { .. }
            )),
            2
        );
        assert_eq!(
            count(CuePose::Done, |op| matches!(op, CueIconOp::FillOval { .. })),
            0
        );
        // Listening: two `) )` sound arcs + awake eyes.
        assert_eq!(
            count(CuePose::Listening, |op| matches!(
                op,
                CueIconOp::StrokePolyline { .. }
            )),
            2
        );
        assert_eq!(
            count(CuePose::Listening, |op| matches!(
                op,
                CueIconOp::FillOval { .. }
            )),
            2
        );
        // Thinking: two thought dots + awake eyes.
        assert_eq!(
            count(CuePose::Thinking, |op| matches!(
                op,
                CueIconOp::FillOval { .. }
            )),
            4
        );
        // Acting: tap ring + motion tick + awake eyes.
        assert_eq!(
            count(CuePose::Acting, |op| matches!(
                op,
                CueIconOp::StrokeOval { .. }
            )),
            1
        );
        assert_eq!(
            count(CuePose::Acting, |op| matches!(
                op,
                CueIconOp::FillOval { .. }
            )),
            2
        );
        // Confirming: upright `!` perk mark + awake eyes.
        assert_eq!(
            count(CuePose::Confirming, |op| matches!(
                op,
                CueIconOp::FillOval { .. }
            )),
            3
        );
        assert_eq!(
            count(CuePose::Confirming, |op| matches!(
                op,
                CueIconOp::StrokeLine { .. }
            )),
            2
        );
        // Error: puzzled `?` zigzag + dot + asymmetric eyes.
        assert_eq!(
            count(CuePose::Error, |op| matches!(
                op,
                CueIconOp::StrokePolyline { .. }
            )),
            1
        );
        assert_eq!(
            count(CuePose::Error, |op| matches!(
                op,
                CueIconOp::FillOval { .. }
            )),
            3
        );
    }

    fn rasterize_cue_tray_pixels(pose: CuePose) -> (usize, usize, Vec<u8>) {
        let width_px = (CUE_TRAY_ICON_POINTS * CUE_TRAY_ICON_SCALE) as usize;
        let height_px = width_px;
        let mut pixels = vec![0u8; width_px * height_px * 4];
        unsafe {
            let color_space = CGColorSpaceCreateDeviceRGB();
            assert!(!color_space.is_null());
            let ctx = CGBitmapContextCreate(
                pixels.as_mut_ptr().cast::<c_void>(),
                width_px,
                height_px,
                8,
                width_px * 4,
                color_space,
                K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST,
            );
            CGColorSpaceRelease(color_space);
            assert!(!ctx.is_null());
            CGContextTranslateCTM(ctx, 0.0, CUE_TRAY_ICON_POINTS * CUE_TRAY_ICON_SCALE);
            CGContextScaleCTM(ctx, CUE_TRAY_ICON_SCALE, -CUE_TRAY_ICON_SCALE);
            CGContextSetRGBStrokeColor(ctx, 0.0, 0.0, 0.0, 1.0);
            CGContextSetRGBFillColor(ctx, 0.0, 0.0, 0.0, 1.0);
            draw_cue_tray_icon(ctx, pose);
            CGContextRelease(ctx);
        }
        (width_px, height_px, pixels)
    }

    #[test]
    fn tray_icon_rasterizes_crisp_36px_template_glyphs_for_every_pose() {
        let mut bitmaps = Vec::new();
        for pose in CuePose::ALL {
            let (w, h, pixels) = rasterize_cue_tray_pixels(pose);
            assert_eq!((w, h), (36, 36), "{pose:?}");
            let alpha_at = |x: usize, y: usize| pixels[(y * w + x) * 4 + 3];

            // Transparent margins on all four corners — no full-bleed background rectangle.
            for (x, y) in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)] {
                assert_eq!(
                    alpha_at(x, y),
                    0,
                    "{pose:?} corner ({x},{y}) must stay transparent"
                );
            }

            let inked = pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[3] > 0)
                .count();
            assert!(
                (200..900).contains(&inked),
                "{pose:?} rendered {inked} inked px out of 1296"
            );

            // Card stroke + top rule + card body between them.
            assert!(alpha_at(6, 24) > 0, "{pose:?} left card stroke missing");
            assert_eq!(alpha_at(17, 10), 255, "{pose:?} top rule missing");
            assert_eq!(
                alpha_at(17, 13),
                0,
                "{pose:?} card body should stay clear paper"
            );

            if pose == CuePose::Resting {
                // Awake vertical oval eye ink at the left-eye center (6.5pt, 9.65pt).
                assert_eq!(alpha_at(13, 19), 255, "resting oval eye ink missing");
            }
            if pose == CuePose::Paused {
                // Closed eyes: lid line inked at y=10pt, eye area above it clear.
                assert_eq!(
                    alpha_at(13, 17),
                    0,
                    "paused eye area should be closed/clear"
                );
                assert!(alpha_at(13, 20) > 0, "paused closed-eyelid line missing");
            }

            bitmaps.push((pose, pixels));
        }

        // Every pose renders a visually distinct template glyph.
        for (i, (pose_a, a)) in bitmaps.iter().enumerate() {
            for (pose_b, b) in &bitmaps[i + 1..] {
                assert_ne!(
                    a, b,
                    "{pose_a:?} and {pose_b:?} must render distinct glyphs"
                );
            }
        }
    }

    #[test]
    fn utf16_chunks_split_on_scalar_boundaries_and_stay_within_limit() {
        // ASCII strings split at the 20-unit boundary.
        let ascii = "abcdefghijklmnopqrstuvwxy"; // 25 chars
        let chunks = utf16_chunks(ascii, MAX_UNICODE_CHUNK_UNITS);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 20);
        assert_eq!(chunks[1].len(), 5);

        // Empty text posts no events.
        assert!(utf16_chunks("", MAX_UNICODE_CHUNK_UNITS).is_empty());

        // 10 emoji = 20 UTF-16 units exactly → a single full chunk.
        let ten_emoji = "😀".repeat(10);
        let chunks = utf16_chunks(&ten_emoji, MAX_UNICODE_CHUNK_UNITS);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 20);

        // 11 emoji: the 11th emoji must not be split across chunks.
        let eleven_emoji = "😀".repeat(11);
        let chunks = utf16_chunks(&eleven_emoji, MAX_UNICODE_CHUNK_UNITS);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].len(), 20);
        assert_eq!(chunks[1].len(), 2);

        // Mixed ASCII, CJK and non-BMP scalars always round-trip to valid UTF-16 chunks.
        let mixed = "Type 日本語 😀 café 🚀🎉 and more text with emoji 👍🏽 tail";
        let chunks = utf16_chunks(mixed, MAX_UNICODE_CHUNK_UNITS);
        let mut reassembled = Vec::new();
        for chunk in &chunks {
            assert!(chunk.len() <= MAX_UNICODE_CHUNK_UNITS, "{chunk:?}");
            assert!(
                String::from_utf16(chunk).is_ok(),
                "chunk split a surrogate pair: {chunk:?}"
            );
            reassembled.extend_from_slice(chunk);
        }
        assert_eq!(reassembled, mixed.encode_utf16().collect::<Vec<_>>());
    }

    #[test]
    fn shifted_symbols_and_named_keys_resolve_to_macos_keycodes() {
        const MASK_CMD: u64 = 0x0010_0000;
        const MASK_ALT: u64 = 0x0008_0000;

        // Plain and modifier chords behave exactly like the shared chord parser.
        assert_eq!(resolve_macos_key_chord("Return").unwrap(), (0x24, 0));
        assert_eq!(
            resolve_macos_key_chord("Shift + Cmd + k").unwrap(),
            (0x28, K_CG_EVENT_FLAG_MASK_SHIFT | MASK_CMD)
        );

        // Shifted punctuation resolves to its base physical key + Shift.
        assert_eq!(
            resolve_macos_key_chord("Cmd+?").unwrap(),
            (0x2C, MASK_CMD | K_CG_EVENT_FLAG_MASK_SHIFT)
        );
        assert_eq!(
            resolve_macos_key_chord("Cmd+!").unwrap(),
            (0x12, MASK_CMD | K_CG_EVENT_FLAG_MASK_SHIFT)
        );
        // Explicit Shift is never duplicated / confused.
        assert_eq!(
            resolve_macos_key_chord("Cmd+Shift+?").unwrap(),
            (0x2C, MASK_CMD | K_CG_EVENT_FLAG_MASK_SHIFT)
        );

        // Friendly names map to US-layout keys (Plus needs Shift, Minus does not).
        assert_eq!(
            resolve_macos_key_chord("Cmd+Plus").unwrap(),
            (0x18, MASK_CMD | K_CG_EVENT_FLAG_MASK_SHIFT)
        );
        assert_eq!(
            resolve_macos_key_chord("Cmd+Minus").unwrap(),
            (0x1B, MASK_CMD)
        );
        assert_eq!(
            resolve_macos_key_chord("Alt+Period").unwrap(),
            (0x2F, MASK_ALT)
        );

        // Unsupported / malformed chords still fail cleanly.
        assert!(resolve_macos_key_chord("Cmd+NotAKey").is_err());
        assert!(resolve_macos_key_chord("Cmd+Shift").is_err());
        assert!(resolve_macos_key_chord("Cmd++").is_err());
        assert!(resolve_macos_key_chord("").is_err());
    }

    #[test]
    fn capture_scale_uses_actual_png_pixels_and_falls_back_gracefully() {
        let retina = DisplayBounds::new(RectF::new(0.0, 0.0, 1512.0, 982.0), 2.0);
        // Native 2× Retina capture.
        let s = resolve_capture_scale(&retina, 3024, 1964);
        assert!((s - 2.0).abs() < 1e-4, "scale = {s}");
        // A 1× capture of the same display (e.g. a virtual display / screenshot tool).
        let s = resolve_capture_scale(&retina, 1512, 982);
        assert!((s - 1.0).abs() < 1e-4, "scale = {s}");
        // Scaled "More Space" mode: logical 1728×1117, still 2× backing pixels.
        let scaled = DisplayBounds::new(RectF::new(0.0, 0.0, 1728.0, 1117.0), 2.0);
        let s = resolve_capture_scale(&scaled, 3456, 2234);
        assert!((s - 2.0).abs() < 1e-4, "scale = {s}");
        // Missing PNG dimensions fall back to the display's declared factor.
        assert_eq!(resolve_capture_scale(&retina, 0, 0), 2.0);
        // Zero-sized display never divides by zero.
        let empty = DisplayBounds::new(RectF::new(0.0, 0.0, 0.0, 0.0), 1.0);
        assert_eq!(resolve_capture_scale(&empty, 0, 0), 1.0);
    }

    #[test]
    fn temp_file_guard_always_removes_scratch_file() {
        let path = std::env::temp_dir().join(format!(
            "aere-cue-temp-guard-test-{}-{}.png",
            std::process::id(),
            CAPTURE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, b"scratch").unwrap();
        assert!(path.exists());
        {
            let _guard = TempFileGuard(path.clone());
            assert!(path.exists());
        }
        assert!(!path.exists());
    }

    #[test]
    fn validated_point_rejects_non_finite_coordinates() {
        let pt = MacOsPlatform::validated_point(12.5, -3.0).unwrap();
        assert_eq!(pt.x, 12.5);
        assert_eq!(pt.y, -3.0);
        assert!(matches!(
            MacOsPlatform::validated_point(f32::NAN, 10.0),
            Err(PlatformError::InvalidInput(_))
        ));
        assert!(matches!(
            MacOsPlatform::validated_point(10.0, f32::INFINITY),
            Err(PlatformError::InvalidInput(_))
        ));
    }

    #[test]
    fn mouse_event_pairs_cover_left_right_and_middle() {
        assert_eq!(
            MacOsPlatform::mouse_event_pair(MouseButton::Left),
            (
                K_CG_EVENT_LEFT_MOUSE_DOWN,
                K_CG_EVENT_LEFT_MOUSE_UP,
                K_CG_MOUSE_BUTTON_LEFT
            )
        );
        assert_eq!(
            MacOsPlatform::mouse_event_pair(MouseButton::Right),
            (
                K_CG_EVENT_RIGHT_MOUSE_DOWN,
                K_CG_EVENT_RIGHT_MOUSE_UP,
                K_CG_MOUSE_BUTTON_RIGHT
            )
        );
        assert_eq!(
            MacOsPlatform::mouse_event_pair(MouseButton::Middle),
            (
                K_CG_EVENT_OTHER_MOUSE_DOWN,
                K_CG_EVENT_OTHER_MOUSE_UP,
                K_CG_MOUSE_BUTTON_CENTER
            )
        );
    }

    #[test]
    fn ax_attribute_names_are_interned_and_cacheable() {
        let title_a = ax_attr_name_cf("AXTitle").unwrap();
        let title_b = ax_attr_name_cf("AXTitle").unwrap();
        assert_eq!(title_a, title_b, "AX attribute names must be interned");
        let role = ax_attr_name_cf("AXRole").unwrap();
        assert_ne!(title_a, role);
        assert_eq!(cf_string_to_rust(title_a).as_deref(), Some("AXTitle"));
        assert_eq!(cf_string_to_rust(role).as_deref(), Some("AXRole"));
    }

    #[test]
    fn hud_window_chrome_defaults_match_titled_presentation() {
        let panel = HudWindowChrome::titled_default(true);
        assert_eq!(panel.style_mask, 0x8081);
        assert_eq!(panel.level, NS_NORMAL_WINDOW_LEVEL);
        assert_eq!(
            panel.collection_behavior,
            NS_WINDOW_COLLECTION_BEHAVIOR_DEFAULT
        );
        assert!(panel.opaque);
        assert!(panel.has_shadow);
        assert!(!panel.hides_on_deactivate);
        assert!(!panel.movable_by_background);
        assert!(!panel.ignores_mouse);
        assert_eq!(panel.title_visibility, NS_WINDOW_TITLE_VISIBLE);
        assert!(!panel.titlebar_transparent);

        let window = HudWindowChrome::titled_default(false);
        assert_eq!(window.style_mask, 0x0f);
    }

    #[test]
    fn workspace_frontmost_app_lookup_is_safe_off_main_thread() {
        // NSWorkspace is invoked from the accessibility/snapshot worker thread in production.
        // Headless sessions may report no frontmost app; either way this must not crash.
        let result = std::thread::spawn(frontmost_app_via_workspace)
            .join()
            .expect("frontmost_app_via_workspace must not crash off-main");
        if let Some(app) = result {
            assert!(!app.name.trim().is_empty());
            if let Some(pid) = app.pid {
                assert!(pid > 0);
            }
        }
    }

    #[test]
    fn ax_frontmost_app_lookup_is_safe_off_main_thread() {
        // Environments without Accessibility permission return None; either way must not crash.
        let result = std::thread::spawn(frontmost_app_via_ax)
            .join()
            .expect("frontmost_app_via_ax must not crash off-main");
        if let Some(app) = result {
            assert!(!app.name.trim().is_empty());
            assert!(app.pid.is_some());
        }
    }

    #[test]
    fn escape_applescript_string_escapes_quotes_and_backslashes() {
        assert_eq!(
            escape_applescript_string(r#"Safari "Tech" \ Preview"#),
            r#"Safari \"Tech\" \\ Preview"#
        );
    }

    #[test]
    fn is_known_browser_excludes_non_browsers_and_electron_apps() {
        assert!(is_known_browser("Safari", Some("com.apple.Safari")));
        assert!(is_known_browser("Google Chrome", Some("com.google.Chrome")));
        assert!(is_known_browser("Arc", Some("company.thebrowser.Browser")));
        assert!(is_known_browser("Firefox", Some("org.mozilla.firefox")));
        assert!(is_known_browser("Aere Browser", Some("com.aere.browser")));
        assert!(is_known_browser("Zen", Some("app.zen-browser.zen")));

        // Non-browser native and Electron apps must skip AX URL walk & osascript completely.
        assert!(!is_known_browser("Finder", Some("com.apple.finder")));
        assert!(!is_known_browser("Terminal", Some("com.apple.Terminal")));
        assert!(!is_known_browser("Discord", Some("com.hnc.Discord")));
        assert!(!is_known_browser(
            "Slack",
            Some("com.tinyspeck.slackmacgap")
        ));
        assert!(!is_known_browser("Code", Some("com.microsoft.VSCode")));
        assert!(!is_known_browser("Notes", Some("com.apple.Notes")));
    }

    #[test]
    fn resolve_capture_scale_handles_downscaled_1280px_frames() {
        let mbp14 = DisplayBounds::new(RectF::new(0.0, 0.0, 1512.0, 982.0), 2.0);
        let s14 = resolve_capture_scale(&mbp14, 1280, 831);
        assert!((s14 - (1280.0 / 1512.0)).abs() < 1e-6, "s14 = {s14}");

        let mbp16 = DisplayBounds::new(RectF::new(0.0, 0.0, 1728.0, 1117.0), 2.0);
        let s16 = resolve_capture_scale(&mbp16, 1280, 827);
        assert!((s16 - (1280.0 / 1728.0)).abs() < 1e-6, "s16 = {s16}");
    }

    #[test]
    fn ax_walk_budget_enforces_node_raw_visit_and_time_caps() {
        // Node cap.
        let mut node_budget = AxWalkBudget::new(2, 100, Duration::from_secs(5));
        assert!(node_budget.try_consume_raw());
        node_budget.consume_node();
        assert!(!node_budget.is_exhausted());
        assert!(node_budget.try_consume_raw());
        node_budget.consume_node();
        assert!(node_budget.is_exhausted());
        assert!(!node_budget.try_consume_raw());

        // Raw-visit cap (prevents spinning on thousands of transparent Electron wrappers).
        let mut raw_budget = AxWalkBudget::new(250, 3, Duration::from_secs(5));
        assert!(raw_budget.try_consume_raw());
        assert!(raw_budget.try_consume_raw());
        assert!(raw_budget.try_consume_raw());
        assert!(raw_budget.is_exhausted());
        assert!(!raw_budget.try_consume_raw());

        // Wall-clock time cap.
        let expired_budget = AxWalkBudget::new(250, 800, Duration::ZERO);
        assert!(expired_budget.is_exhausted());
    }

    #[test]
    fn ax_walk_budget_reserves_nodes_for_unvisited_siblings() {
        let mut budget = AxWalkBudget::new(5, 100, Duration::from_secs(5));
        budget.reserved_nodes = 2;
        assert!(!budget.is_exhausted());
        budget.consume_node();
        budget.consume_node();
        budget.consume_node();
        // Two nodes remain but both are reserved for later siblings, so descent must stop.
        assert!(budget.is_exhausted());
        assert!(!budget.try_consume_raw());
        budget.reserved_nodes = 0;
        assert!(!budget.is_exhausted());
    }

    #[test]
    fn ax_row_is_offscreen_prunes_only_unfocused_rows_outside_window() {
        let window = RectF::new(864.0, 33.0, 864.0, 542.0); // bottom = 575
        let visible_row = RectF::new(864.0, 135.0, 238.0, 56.0);
        let far_row = RectF::new(864.0, 4391.0, 238.0, 56.0);
        let margin_row = RectF::new(864.0, 577.0, 238.0, 40.0); // starts within 4pt margin

        assert!(ax_row_is_offscreen("AXRow", far_row, false, Some(window)));
        assert!(ax_row_is_offscreen("AXCell", far_row, false, Some(window)));
        assert!(ax_row_is_offscreen(
            "AXOutlineRow",
            far_row,
            false,
            Some(window)
        ));
        assert!(!ax_row_is_offscreen(
            "AXRow",
            visible_row,
            false,
            Some(window)
        ));
        assert!(!ax_row_is_offscreen(
            "AXRow",
            margin_row,
            false,
            Some(window)
        ));
        // Focused rows, non-row roles, unknown bounds, and missing window context are kept.
        assert!(!ax_row_is_offscreen("AXRow", far_row, true, Some(window)));
        assert!(!ax_row_is_offscreen(
            "AXStaticText",
            far_row,
            false,
            Some(window)
        ));
        assert!(!ax_row_is_offscreen(
            "AXRow",
            RectF::new(0.0, 0.0, 0.0, 0.0),
            false,
            Some(window)
        ));
        assert!(!ax_row_is_offscreen("AXRow", far_row, false, None));
    }

    #[test]
    fn ax_child_limit_gives_tables_a_larger_cap_than_generic_containers() {
        assert_eq!(
            ax_child_limit_for_role("AXWindow"),
            MAX_AX_CHILDREN_PER_NODE
        );
        assert_eq!(ax_child_limit_for_role("AXGroup"), MAX_AX_CHILDREN_PER_NODE);
        assert_eq!(
            ax_child_limit_for_role("AXTable"),
            MAX_AX_TABLE_CHILDREN_PER_NODE
        );
        assert_eq!(
            ax_child_limit_for_role("AXOutline"),
            MAX_AX_TABLE_CHILDREN_PER_NODE
        );
        assert_eq!(
            ax_child_limit_for_role("AXList"),
            MAX_AX_TABLE_CHILDREN_PER_NODE
        );
        const { assert!(MAX_AX_TABLE_CHILDREN_PER_NODE > MAX_AX_CHILDREN_PER_NODE) };
    }

    #[test]
    fn plan_type_text_events_sends_newlines_as_return_and_never_leads_a_chunk_with_a_control() {
        let line20 = "Line one is here now\nLine two is here now\nLine three is here now";
        let events = plan_type_text_events(line20);
        assert_eq!(
            events,
            vec![
                TextEvent::Unicode("Line one is here now".encode_utf16().collect()),
                TextEvent::Key(MACOS_VIRTUAL_KEY_RETURN),
                TextEvent::Unicode("Line two is here now".encode_utf16().collect()),
                TextEvent::Key(MACOS_VIRTUAL_KEY_RETURN),
                TextEvent::Unicode("Line three is here n".encode_utf16().collect()),
                TextEvent::Unicode("ow".encode_utf16().collect()),
            ]
        );

        // A newline at a 20-unit chunk boundary used to produce an event "\nLine two ..." whose
        // trailing text AppKit discarded. It must now be a standalone Return key press.
        let boundary = "abcdefghijklmnopqrst\nLine two is here now";
        let events = plan_type_text_events(boundary);
        assert_eq!(
            events,
            vec![
                TextEvent::Unicode("abcdefghijklmnopqrst".encode_utf16().collect()),
                TextEvent::Key(MACOS_VIRTUAL_KEY_RETURN),
                TextEvent::Unicode("Line two is here now".encode_utf16().collect()),
            ]
        );

        // CRLF and lone CR collapse into a single Return.
        assert_eq!(
            plan_type_text_events("a\r\nb\rc"),
            vec![
                TextEvent::Unicode(vec![u16::from(b'a')]),
                TextEvent::Key(MACOS_VIRTUAL_KEY_RETURN),
                TextEvent::Unicode(vec![u16::from(b'b')]),
                TextEvent::Key(MACOS_VIRTUAL_KEY_RETURN),
                TextEvent::Unicode(vec![u16::from(b'c')]),
            ]
        );

        // Leading and embedded tabs are isolated into their own one-character events.
        assert_eq!(
            plan_type_text_events("\tab"),
            vec![
                TextEvent::Unicode(vec![9]),
                TextEvent::Unicode(vec![97, 98])
            ]
        );
        let tabbed = "alpha beta\tsecond column here\tthird";
        let events = plan_type_text_events(tabbed);
        assert_eq!(
            events.first(),
            Some(&TextEvent::Unicode("alpha beta".encode_utf16().collect()))
        );
        assert_eq!(events.get(1), Some(&TextEvent::Unicode(vec![9])));
        assert_eq!(
            events.get(2),
            Some(&TextEvent::Unicode(
                "second column here".encode_utf16().collect()
            ))
        );
        assert_eq!(events.get(3), Some(&TextEvent::Unicode(vec![9])));
        assert_eq!(
            events.get(4),
            Some(&TextEvent::Unicode("third".encode_utf16().collect()))
        );
    }

    #[test]
    fn plan_type_text_events_chunks_at_20_utf16_units_without_splitting_surrogates() {
        let text = format!("{}😀{}", "a".repeat(19), "b".repeat(15));
        let events = plan_type_text_events(&text);
        for event in &events {
            if let TextEvent::Unicode(units) = event {
                assert!(!units.is_empty());
                assert!(units.len() <= MAX_UNICODE_CHUNK_UNITS, "{units:?}");
                assert_ne!(units.first().copied(), Some(u16::from(b'\n')));
                assert!(String::from_utf16(units).is_ok(), "surrogate pair split");
            }
        }
        let mut reassembled: Vec<u16> = Vec::new();
        for event in &events {
            if let TextEvent::Unicode(units) = event {
                reassembled.extend_from_slice(units);
            }
        }
        assert_eq!(reassembled, text.encode_utf16().collect::<Vec<_>>());
        // 19 ASCII + 2-unit emoji exceed 20 units, so the emoji starts a fresh chunk.
        match &events[0] {
            TextEvent::Unicode(units) => assert_eq!(units.len(), 19),
            other => panic!("expected unicode chunk, got {other:?}"),
        }
    }

    #[test]
    fn clamp_bounds_to_window_keeps_scroll_view_children_clickable() {
        let window = Some(RectF::new(649.0, 547.0, 656.0, 422.0));
        // Multi-page AXTextArea extending below the window keeps only its visible portion.
        let tall = RectF::new(656.0, 578.0, 649.0, 2400.0);
        let clamped = clamp_bounds_to_window(tall, window);
        assert_eq!(clamped, RectF::new(656.0, 578.0, 649.0, 391.0));
        let (_cx, cy) = clamped.center();
        assert!(
            cy < 969.0 && cy > 578.0,
            "center {cy} must fall inside the visible window"
        );
        // Nodes wholly inside are untouched.
        let inside = RectF::new(700.0, 600.0, 100.0, 40.0);
        assert_eq!(clamp_bounds_to_window(inside, window), inside);
        // Nodes wholly outside keep their raw bounds (offscreen scroll targets stay addressable).
        let far = RectF::new(656.0, 3000.0, 649.0, 100.0);
        assert_eq!(clamp_bounds_to_window(far, window), far);
        // Degenerate inputs are returned unchanged.
        assert_eq!(clamp_bounds_to_window(inside, None), inside);
        let zero = RectF::new(0.0, 0.0, 0.0, 0.0);
        assert_eq!(clamp_bounds_to_window(zero, window), zero);
    }

    #[test]
    fn drag_step_count_stays_smooth_and_bounded() {
        assert_eq!(drag_step_count(Duration::from_millis(0)), 4);
        assert_eq!(drag_step_count(Duration::from_millis(180)), 15);
        assert_eq!(drag_step_count(Duration::from_millis(1200)), 60);
        assert_eq!(drag_step_count(Duration::from_secs(10)), 60);
    }

    #[test]
    fn display_scale_factor_prefers_display_mode_pixels_over_logical_pixel_getters() {
        // This Mac reports CGDisplayPixelsWide == 1728 (logical) while the active mode is 3456 px.
        let retina_mode = DisplayModeMetrics {
            width: 1728,
            height: 1117,
            pixel_width: 3456,
            pixel_height: 2234,
        };
        assert_eq!(
            resolve_display_scale_factor(1728.0, 1117.0, 1728, 1117, retina_mode),
            2.0
        );
        // Falls back to CGDisplayPixelsWide/High when no display mode is available.
        assert_eq!(
            resolve_display_scale_factor(1728.0, 1117.0, 3456, 2234, DisplayModeMetrics::default()),
            2.0
        );
        // Degenerate inputs fall back to 1.0 instead of dividing by zero.
        assert_eq!(
            resolve_display_scale_factor(0.0, 0.0, 0, 0, DisplayModeMetrics::default()),
            1.0
        );
        assert_eq!(
            resolve_display_scale_factor(f32::NAN, 0.0, 100, 100, DisplayModeMetrics::default()),
            1.0
        );
        // Non-Retina 1x display mode.
        assert_eq!(
            resolve_display_scale_factor(
                1920.0,
                1080.0,
                1920,
                1080,
                DisplayModeMetrics {
                    width: 1920,
                    height: 1080,
                    pixel_width: 1920,
                    pixel_height: 1080,
                }
            ),
            1.0
        );
    }

    #[test]
    #[ignore = "live macOS benchmark requiring Screen Recording and Accessibility permissions"]
    fn benchmark_macos_capture_and_snapshot() {
        let backend = MacOsPlatform::new();

        // Warm up once, then average 5 captures.
        let _ = backend.capture_primary_png();
        let mut capture_ms = Vec::new();
        let mut last_frame = None;
        for _ in 0..5 {
            let t0 = Instant::now();
            let frame = backend.capture_primary_png().expect("capture_primary_png");
            capture_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_frame = Some(frame);
        }
        let frame = last_frame.unwrap();
        let avg_cap = capture_ms.iter().sum::<f64>() / capture_ms.len() as f64;
        eprintln!(
            "BENCH capture_primary_png: avg={avg_cap:.1}ms runs={capture_ms:.1?} size={:.1}KB ({} bytes) dims={}x{} origin=({:.1},{:.1}) mime={} scale={:.4}",
            frame.png_bytes.len() as f64 / 1024.0,
            frame.png_bytes.len(),
            frame.width,
            frame.height,
            frame.origin_x,
            frame.origin_y,
            frame.mime_type(),
            frame.scale_factor
        );
        assert_eq!(frame.mime_type(), "image/jpeg");
        assert!(frame.width <= DEFAULT_CAPTURE_MAX_WIDTH);

        // Warm up once, then average 5 active-window captures.
        let display = backend.display_bounds().expect("display_bounds");
        let front_pid = frontmost_app_via_ax()
            .or_else(frontmost_app_via_workspace)
            .and_then(|a| a.pid);
        let detected_crop =
            front_pid.and_then(|pid| active_window_crop_rect_for_pid(pid, &display));
        let _ = backend.capture_active_window_or_primary();
        let mut active_ms = Vec::new();
        let mut last_active = None;
        for _ in 0..5 {
            let t0 = Instant::now();
            let active_frame = backend
                .capture_active_window_or_primary()
                .expect("capture_active_window_or_primary");
            active_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_active = Some(active_frame);
        }
        let active_frame = last_active.unwrap();
        let avg_active = active_ms.iter().sum::<f64>() / active_ms.len() as f64;
        eprintln!(
            "BENCH capture_active_window_or_primary: avg={avg_active:.1}ms runs={active_ms:.1?} size={:.1}KB ({} bytes) dims={}x{} origin=({:.1},{:.1}) mime={} scale={:.4} detected_crop={detected_crop:?}",
            active_frame.png_bytes.len() as f64 / 1024.0,
            active_frame.png_bytes.len(),
            active_frame.width,
            active_frame.height,
            active_frame.origin_x,
            active_frame.origin_y,
            active_frame.mime_type(),
            active_frame.scale_factor
        );
        assert_eq!(active_frame.mime_type(), "image/jpeg");
        assert!(active_frame.width <= DEFAULT_CAPTURE_MAX_WIDTH);

        // Also benchmark a guaranteed sub-display active-window crop (60% of primary display)
        // via `capture_rect_cg_jpeg` so we always measure cropped 1024px JPEG latency & size
        // even when the frontmost window is maximized (>90% fallback).
        let sample_crop = RectF::new(
            display.bounds.x + (display.bounds.width * 0.15).round(),
            display.bounds.y + (display.bounds.height * 0.10).round(),
            (display.bounds.width * 0.65).round(),
            (display.bounds.height * 0.72).round(),
        );
        let _ = capture_rect_cg_jpeg(&display, Some(sample_crop));
        let mut crop_ms = Vec::new();
        let mut last_crop = None;
        for _ in 0..5 {
            let t0 = Instant::now();
            let cropped = capture_rect_cg_jpeg(&display, Some(sample_crop))
                .expect("capture_rect_cg_jpeg(Some(sample_crop))");
            crop_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_crop = Some(cropped);
        }
        let cropped = last_crop.unwrap();
        let avg_crop = crop_ms.iter().sum::<f64>() / crop_ms.len() as f64;
        eprintln!(
            "BENCH active_window_crop_1024: avg={avg_crop:.1}ms runs={crop_ms:.1?} size={:.1}KB ({} bytes) dims={}x{} origin=({:.1},{:.1}) mime={} scale={:.4}",
            cropped.png_bytes.len() as f64 / 1024.0,
            cropped.png_bytes.len(),
            cropped.width,
            cropped.height,
            cropped.origin_x,
            cropped.origin_y,
            cropped.mime_type(),
            cropped.scale_factor
        );
        assert_eq!(cropped.mime_type(), "image/jpeg");
        assert!(cropped.width <= ACTIVE_WINDOW_CAPTURE_MAX_WIDTH);
        assert!((cropped.origin_x - sample_crop.x).abs() < 1e-3);
        assert!((cropped.origin_y - sample_crop.y).abs() < 1e-3);

        let mut snap_ms = Vec::new();
        let mut last_snap = None;
        for _ in 0..5 {
            let t0 = Instant::now();
            let snap = backend.snapshot_tree(8).expect("snapshot_tree");
            snap_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_snap = Some(snap);
        }
        let snap = last_snap.unwrap();
        let avg_snap = snap_ms.iter().sum::<f64>() / snap_ms.len() as f64;
        eprintln!(
            "BENCH snapshot_tree: avg={avg_snap:.1}ms runs={snap_ms:.1?} app={:?} url={:?} root_nodes={}",
            snap.app.name,
            snap.browser_url,
            snap.nodes.len()
        );
    }
}

#[cfg(test)]
mod popover_anchor_tests {
    use super::*;

    #[test]
    fn button_window_frame_maps_to_screen_space_bottom_center_anchor() {
        // Menu bar status window on a 982 pt tall display: AppKit window frame sits at the top
        // (y = 982 - 37 = 945), full screen width. The Cue button sits at x = 1180..1236.
        let window_frame = CGRect {
            origin: CGPoint { x: 0.0, y: 945.0 },
            size: CGSize {
                width: 1512.0,
                height: 37.0,
            },
        };
        let button_rect = CGRect {
            origin: CGPoint { x: 1180.0, y: 6.0 },
            size: CGSize {
                width: 56.0,
                height: 24.0,
            },
        };
        let (anchor_x, anchor_y) = appkit_button_rect_to_anchor(button_rect, window_frame, 982.0);
        // Bottom-center of the button: x = 1180 + 28 = 1208; bottom edge in top-left coords:
        // 982 - (945 + 6) = 31.
        assert!((anchor_x - 1208.0).abs() < 1e-6);
        assert!((anchor_y - 31.0).abs() < 1e-6);

        // Zero frame (no status window) stays at the neutral (0, 0) anchor.
        let zero = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: 0.0,
                height: 0.0,
            },
        };
        assert_eq!(
            appkit_button_rect_to_anchor(zero, zero, 982.0),
            (0.0, 982.0)
        );
    }

    #[test]
    fn toggle_popover_is_not_a_menu_item_tag() {
        let cmd = TrayCommand::TogglePopover {
            anchor_x: 1208.0,
            anchor_y: 31.0,
        };
        assert_eq!(tray_command_to_menu_tag(cmd), 0);
        assert_eq!(tray_command_from_menu_tag(0), None);
    }

    #[test]
    fn titlebar_appearance_name_matches_theme_mode() {
        assert_eq!(ns_appearance_name(true), "NSAppearanceNameDarkAqua");
        assert_eq!(ns_appearance_name(false), "NSAppearanceNameAqua");
        assert!(!apply_window_titlebar_theme("Cue Settings", true, 0x14_14_13).unwrap());
    }

    #[test]
    fn security_set_secret_stdin_uses_hex_and_rejects_control_chars() {
        let cmd = build_security_set_secret_stdin("com.aere.cue", "api_key", "sk-secret\n123")
            .expect("valid service and key");
        assert!(cmd.starts_with("add-generic-password -U -s \"com.aere.cue\" -a \"api_key\" -X "));
        assert!(!cmd.contains("sk-secret"));
        assert!(cmd.ends_with('\n'));

        let empty = build_security_set_secret_stdin("com.aere.cue", "empty_key", "")
            .expect("empty secret allowed");
        assert_eq!(
            empty,
            "add-generic-password -U -s \"com.aere.cue\" -a \"empty_key\" -w \"\"\n"
        );

        assert!(build_security_set_secret_stdin("com.aere.cue", "   ", "val").is_err());
        assert!(build_security_set_secret_stdin("com.aere.cue", "bad\nkey", "val").is_err());
        assert!(build_security_set_secret_stdin("bad\rservice", "key", "val").is_err());
    }

    #[test]
    fn is_terminal_app_detects_macos_terminals_and_excludes_other_apps() {
        assert!(is_terminal_app("Terminal", Some("com.apple.Terminal")));
        assert!(is_terminal_app("iTerm2", Some("com.googlecode.iterm2")));
        assert!(is_terminal_app("Ghostty", Some("com.mitchellh.ghostty")));
        assert!(is_terminal_app("Warp", Some("dev.warp.Warp-Stable")));
        assert!(is_terminal_app("kitty", Some("net.kovidgoyal.kitty")));
        assert!(is_terminal_app("Alacritty", Some("org.alacritty")));
        assert!(is_terminal_app("WezTerm", Some("com.github.wez.wezterm")));
        assert!(!is_terminal_app("Safari", Some("com.apple.Safari")));
        assert!(!is_terminal_app("TextEdit", Some("com.apple.TextEdit")));
        assert!(!is_terminal_app("Calculator", Some("com.apple.calculator")));
    }

    #[test]
    fn plan_type_text_events_with_terminal_chunk_limit_preserves_shell_syntax_and_newlines() {
        let cmd = "printf '%s\\n' \"alpha\" \"beta\" | tr 'a-z' 'A-Z' > /Users/Shared/out.txt\necho done\r\n";
        let events = plan_type_text_events_with_chunk_limit(cmd, TERMINAL_UNICODE_CHUNK_UNITS);
        let mut rebuilt = String::new();
        let mut returns = 0usize;
        for event in &events {
            match event {
                TextEvent::Unicode(units) => {
                    assert!(!units.is_empty());
                    assert!(units.len() <= TERMINAL_UNICODE_CHUNK_UNITS, "{units:?}");
                    rebuilt.push_str(&String::from_utf16(units).expect("valid utf-16"));
                }
                TextEvent::Key(code) => {
                    assert_eq!(*code, MACOS_VIRTUAL_KEY_RETURN);
                    returns += 1;
                    rebuilt.push('\n');
                }
            }
        }
        assert_eq!(returns, 2);
        assert_eq!(
            rebuilt,
            "printf '%s\\n' \"alpha\" \"beta\" | tr 'a-z' 'A-Z' > /Users/Shared/out.txt\necho done\n"
        );
    }

    #[test]
    #[ignore = "live macOS Terminal typing verification requiring Accessibility permission"]
    fn live_terminal_type_text_five_commands() {
        use std::path::Path;
        use std::process::Command;

        let quit_terminal_if_running = || {
            let running = Command::new("pgrep")
                .args(["-x", "Terminal"])
                .status()
                .is_ok_and(|s| s.success());
            if running {
                let _ = Command::new("osascript")
                    .args([
                        "-e",
                        "tell application \"Terminal\" to close every window saving no",
                    ])
                    .status();
                let _ = Command::new("osascript")
                    .args(["-e", "tell application \"Terminal\" to quit"])
                    .status();
                std::thread::sleep(Duration::from_millis(400));
            }
        };

        let cleanup = || {
            for i in 1..=5 {
                let _ = std::fs::remove_file(format!("/Users/Shared/cue_test_{i}.txt"));
            }
            let _ = std::fs::remove_file("/Users/Shared/cue_test_2 with spaces.txt");
            quit_terminal_if_running();
        };
        cleanup();

        let backend = MacOsPlatform::new();
        assert!(
            backend.has_accessibility_permission(),
            "Accessibility permission is required for live Terminal test"
        );

        // Open a fresh Terminal window and bring it to front.
        let status = Command::new("osascript")
            .args([
                "-e",
                "tell application \"Terminal\"\nactivate\ndo script \"\"\nend tell",
            ])
            .status()
            .expect("launch Terminal");
        assert!(status.success(), "failed to open Terminal");
        std::thread::sleep(Duration::from_millis(1200));

        // Covers short path, quotes/spaces, pipes (>64 chars), embedded newlines (heredoc),
        // and type_text + immediate press_keys("Return") (matching runtime submit_step).
        let commands: &[(&str, bool, &str, Option<&str>)] = &[
            (
                "touch /Users/Shared/cue_test_1.txt",
                true,
                "/Users/Shared/cue_test_1.txt",
                Some(""),
            ),
            (
                "echo \"hello world\" > \"/Users/Shared/cue_test_2 with spaces.txt\"\n",
                false,
                "/Users/Shared/cue_test_2 with spaces.txt",
                Some("hello world\n"),
            ),
            (
                "printf '%s\\n' \"alpha\" \"beta\" | tr 'a-z' 'A-Z' > /Users/Shared/cue_test_3.txt",
                true,
                "/Users/Shared/cue_test_3.txt",
                Some("ALPHA\nBETA\n"),
            ),
            (
                "cat <<'EOF' > /Users/Shared/cue_test_4.txt\nline one: /Users/Shared\nline two: \"quoted\" | pipe\nEOF\n",
                false,
                "/Users/Shared/cue_test_4.txt",
                Some("line one: /Users/Shared\nline two: \"quoted\" | pipe\n"),
            ),
            (
                "python3 -c 'import pathlib; pathlib.Path(\"/Users/Shared/cue_test_5.txt\").write_text(\"ok: 100% / done\\n\")'\n",
                false,
                "/Users/Shared/cue_test_5.txt",
                Some("ok: 100% / done\n"),
            ),
        ];

        let mut passed = 0usize;
        for (idx, (cmd, send_return, path, expected)) in commands.iter().enumerate() {
            backend.type_text(cmd).expect("type_text");
            if *send_return {
                backend.press_keys("Return").expect("press_keys Return");
            }
            std::thread::sleep(Duration::from_millis(600));
            let exists = Path::new(path).exists();
            let actual = std::fs::read_to_string(path).ok();
            let ok = exists
                && expected
                    .map(|exp| actual.as_deref() == Some(exp))
                    .unwrap_or(true);
            eprintln!(
                "CMD #{}: ok={} exists={} path={} actual={:?}",
                idx + 1,
                ok,
                exists,
                path,
                actual
            );
            if ok {
                passed += 1;
            }
        }

        // Capture Terminal's visible text for diagnostics if anything failed.
        if passed < commands.len()
            && let Ok(out) = Command::new("osascript")
                .args([
                    "-e",
                    "tell application \"Terminal\" to get contents of selected tab of front window",
                ])
                .output()
        {
            eprintln!(
                "--- TERMINAL CONTENTS ---\n{}\n-------------------------",
                String::from_utf8_lossy(&out.stdout)
            );
        }

        cleanup();
        assert_eq!(
            passed,
            commands.len(),
            "only {passed}/{} commands succeeded",
            commands.len()
        );
    }

    #[test]
    fn live_vision_ocr_detects_rendered_labels_and_logical_bounds() {
        #[link(name = "CoreText", kind = "framework")]
        unsafe extern "C" {
            static kCTFontAttributeName: CFTypeRef;
            static kCTForegroundColorFromContextAttributeName: CFTypeRef;
            fn CTFontCreateWithName(name: CFTypeRef, size: f64, matrix: *const c_void)
            -> CFTypeRef;
            fn CTLineCreateWithAttributedString(attr_string: CFTypeRef) -> CFTypeRef;
            fn CTLineDraw(line: CFTypeRef, context: *mut c_void);
        }
        #[link(name = "CoreFoundation", kind = "framework")]
        unsafe extern "C" {
            fn CFAttributedStringCreate(
                alloc: CFTypeRef,
                str_ref: CFTypeRef,
                attributes: CFTypeRef,
            ) -> CFTypeRef;
            static kCFBooleanTrue: CFTypeRef;
        }
        #[link(name = "CoreGraphics", kind = "framework")]
        unsafe extern "C" {
            fn CGContextSetRGBFillColor(
                ctx: *mut c_void,
                red: f64,
                green: f64,
                blue: f64,
                alpha: f64,
            );
            fn CGContextFillRect(ctx: *mut c_void, rect: CGRect);
            fn CGContextSetTextPosition(ctx: *mut c_void, x: f64, y: f64);
        }

        const W: usize = 800;
        const H: usize = 400;

        let jpeg_bytes = unsafe {
            let cs = CfRef::from_owned(CGColorSpaceCreateDeviceRGB()).expect("colorspace");
            let ctx = CfRef::from_owned(CGBitmapContextCreate(
                std::ptr::null_mut(),
                W,
                H,
                8,
                W * 4,
                cs.as_ptr(),
                K_CG_IMAGE_ALPHA_PREMULTIPLIED_LAST | K_CG_BITMAP_BYTE_ORDER_32_LITTLE,
            ))
            .expect("bitmap context");
            let ctx_ptr = ctx.as_ptr().cast_mut();

            // White background
            CGContextSetRGBFillColor(ctx_ptr, 1.0, 1.0, 1.0, 1.0);
            CGContextFillRect(
                ctx_ptr,
                CGRect {
                    origin: CGPoint { x: 0.0, y: 0.0 },
                    size: CGSize {
                        width: W as f64,
                        height: H as f64,
                    },
                },
            );

            // Black text
            CGContextSetRGBFillColor(ctx_ptr, 0.0, 0.0, 0.0, 1.0);
            let font_name = cf_string_from_str("Helvetica").expect("font name");
            let font = CfRef::from_owned(CTFontCreateWithName(
                font_name.as_ptr(),
                36.0,
                std::ptr::null(),
            ))
            .expect("CTFont");

            let keys = [
                kCTFontAttributeName,
                kCTForegroundColorFromContextAttributeName,
            ];
            let vals = [font.as_ptr(), kCFBooleanTrue];
            let attrs = CfRef::from_owned(CFDictionaryCreate(
                std::ptr::null(),
                keys.as_ptr(),
                vals.as_ptr(),
                2,
                &raw const kCFTypeDictionaryKeyCallBacks,
                &raw const kCFTypeDictionaryValueCallBacks,
            ))
            .expect("attrs dict");

            let draw_text = |text: &str, x: f64, y_bottom_up: f64| {
                let s = cf_string_from_str(text).expect("cf_string");
                let attr_s = CfRef::from_owned(CFAttributedStringCreate(
                    std::ptr::null(),
                    s.as_ptr(),
                    attrs.as_ptr(),
                ))
                .expect("CFAttributedString");
                let line = CfRef::from_owned(CTLineCreateWithAttributedString(attr_s.as_ptr()))
                    .expect("CTLine");
                CGContextSetTextPosition(ctx_ptr, x, y_bottom_up);
                CTLineDraw(line.as_ptr(), ctx_ptr);
            };

            // CoreGraphics origin is bottom-left: y=300 is near top (top-left py ~ 70..105).
            draw_text("Continue", 80.0, 300.0);
            // y=120 is near bottom (top-left py ~ 250..285).
            draw_text("Choose dates", 360.0, 120.0);

            let cg_img = CfRef::from_owned(CGBitmapContextCreateImage(ctx_ptr)).expect("CGImage");
            encode_cg_image_to_jpeg(cg_img.as_ptr(), 0.85).expect("JPEG encode")
        };

        // Map 800x400 image at scale_factor = 2.0 (logical 400x200) with origin (100, 50).
        let frame = PngFrame::new(W as u32, H as u32, 2.0, jpeg_bytes).with_origin(100.0, 50.0);
        let t0 = Instant::now();
        let all = crate::ocr_all_labels(&frame);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "live Vision OCR: {} labels in {:.1}ms -> {:?}",
            all.len(),
            elapsed_ms,
            all
        );

        assert!(
            all.len() >= 2,
            "expected at least 2 OCR labels, got: {all:?}"
        );

        let continue_box =
            crate::ocr_find_label(&frame, "Continue").expect("Vision OCR should find 'Continue'");
        // Drawn at px x=80 => logical x = 100 + 80/2 = 140; py ~ 70..105 => logical y ~ 85..102.
        assert!(
            (continue_box.x - 140.0).abs() < 15.0,
            "Continue x mismatch: {continue_box:?}"
        );
        assert!(
            (continue_box.y - 87.0).abs() < 20.0,
            "Continue y mismatch: {continue_box:?}"
        );

        let dates_box = crate::ocr_find_label(&frame, "Choose dates")
            .expect("Vision OCR should find 'Choose dates'");
        // Drawn at px x=360 => logical x = 100 + 360/2 = 280; py ~ 250..285 => logical y ~ 175..192.
        assert!(
            (dates_box.x - 280.0).abs() < 15.0,
            "Choose dates x mismatch: {dates_box:?}"
        );
        assert!(
            (dates_box.y - 177.0).abs() < 20.0,
            "Choose dates y mismatch: {dates_box:?}"
        );
    }

    #[test]
    fn live_sharp_and_filmstrip_capture_benchmark() {
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            eprintln!("skipping live capture benchmark: Screen Recording permission not granted");
            return;
        }
        let platform = MacOsPlatform::new();

        let t0 = Instant::now();
        let sharp = platform.capture_sharp_png().expect("capture_sharp_png");
        let sharp_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(sharp.width > 0 && sharp.height > 0);
        assert!(sharp.width.max(sharp.height) <= crate::SHARP_CAPTURE_MAX_DIM);
        assert_eq!(sharp.mime_type(), "image/jpeg");

        let history = crate::ScreenHistoryBuffer::new(6);
        let t1 = Instant::now();
        let strip = history
            .capture_filmstrip(&platform, 3, 50)
            .expect("capture_filmstrip");
        let strip_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(strip.len(), 3);
        assert_eq!(history.len(), 3);
        assert!(strip[0].frame.width.max(strip[0].frame.height) <= DEFAULT_CAPTURE_MAX_WIDTH);
        assert!(strip[2].timestamp_ms >= strip[0].timestamp_ms);

        eprintln!(
            "live capture bench: sharp {}x{} ({} KB) in {:.1}ms; 3-frame filmstrip (50ms interval, {}x{}, {} KB/frame) in {:.1}ms",
            sharp.width,
            sharp.height,
            sharp.png_bytes.len() / 1024,
            sharp_ms,
            strip[0].frame.width,
            strip[0].frame.height,
            strip[0].frame.png_bytes.len() / 1024,
            strip_ms
        );
    }

    #[test]
    fn resolve_datetime_segment_title_prefers_specific_segment_names() {
        assert_eq!(
            resolve_datetime_segment_title(Some("month"), Some("text field"), Some("AXTextField"))
                .as_deref(),
            Some("month")
        );
        assert_eq!(
            resolve_datetime_segment_title(Some("text field"), Some("hour"), Some("AXTextField"))
                .as_deref(),
            Some("hour")
        );
        assert_eq!(
            resolve_datetime_segment_title(Some("text field"), None, Some("AXMinuteField"))
                .as_deref(),
            Some("MinuteField")
        );
        assert_eq!(
            resolve_datetime_segment_title(Some("AM/PM\u{202F}"), None, None).as_deref(),
            Some("AM/PM")
        );
        assert_eq!(
            resolve_datetime_segment_title(Some("text field"), None, Some("AXTextField"))
                .as_deref(),
            Some("text field")
        );
        assert_eq!(resolve_datetime_segment_title(None, None, None), None);
    }

    #[test]
    fn should_enrich_datetime_segment_title_detects_missing_generic_and_duplicate_values() {
        assert!(should_enrich_datetime_segment_title("", Some("12")));
        assert!(should_enrich_datetime_segment_title(
            "text field",
            Some("12")
        ));
        assert!(should_enrich_datetime_segment_title("12", Some("12")));
        assert!(should_enrich_datetime_segment_title("PM", Some("pm")));
        assert!(!should_enrich_datetime_segment_title("hour", Some("12")));
        assert!(!should_enrich_datetime_segment_title("AM/PM", Some("PM")));
    }

    #[test]
    fn sample_catmull_rom_polyline_starts_and_ends_at_control_points() {
        let pts = [(10.0, 20.0), (50.0, 80.0), (110.0, 40.0)];
        let sampled = sample_catmull_rom_polyline(&pts, 6);
        assert_eq!(sampled.len(), 13);
        assert_eq!(sampled[0], pts[0]);
        assert_eq!(*sampled.last().unwrap(), pts[2]);
        assert!(sampled.iter().all(|(x, y)| x.is_finite() && y.is_finite()));
    }

    #[test]
    fn should_use_clipboard_paste_respects_terminals_ascii_and_length() {
        assert!(!should_use_clipboard_paste("", false));
        assert!(!should_use_clipboard_paste("short ascii", false));
        assert!(should_use_clipboard_paste("line 1\nline 2", false));
        assert!(should_use_clipboard_paste("hello 世界", false));
        assert!(should_use_clipboard_paste(&"a".repeat(49), false));
        assert!(!should_use_clipboard_paste(&"a".repeat(48), false));
        // Terminal emulators always keep CGEvent typing.
        assert!(!should_use_clipboard_paste("line 1\nline 2", true));
        assert!(!should_use_clipboard_paste("hello 世界", true));
        assert!(!should_use_clipboard_paste(&"a".repeat(120), true));
    }

    #[test]
    fn decode_image_to_luma_96x54_decodes_real_cg_jpeg_pixels() {
        // Build two 192x108 BGRA images (dark vs bright), encode via CoreGraphics JPEG,
        // and verify decode_image_to_luma_96x54 recovers accurate decoded luma values.
        let make_jpeg = |fill: u8| -> Vec<u8> {
            let w = 192u32;
            let h = 108u32;
            let mut bgra = vec![fill; (w * h * 4) as usize];
            unsafe {
                let cs = CfRef::from_owned(CGColorSpaceCreateDeviceRGB()).expect("colorspace");
                let ctx = CGBitmapContextCreate(
                    bgra.as_mut_ptr().cast::<c_void>(),
                    w as usize,
                    h as usize,
                    8,
                    (w as usize) * 4,
                    cs.as_ptr(),
                    K_CG_IMAGE_ALPHA_NONE_SKIP_FIRST | K_CG_BITMAP_BYTE_ORDER_32_LITTLE,
                );
                assert!(!ctx.is_null());
                let img = CfRef::from_owned(CGBitmapContextCreateImage(ctx)).expect("CGImage");
                CGContextRelease(ctx);
                encode_cg_image_to_jpeg(img.as_ptr(), 0.75).expect("JPEG bytes")
            }
        };

        let dark_jpeg = make_jpeg(30);
        let bright_jpeg = make_jpeg(220);

        let dark_luma = crate::decode_image_to_luma_96x54(&dark_jpeg).expect("dark decoded");
        let bright_luma = crate::decode_image_to_luma_96x54(&bright_jpeg).expect("bright decoded");
        assert_eq!(dark_luma.len(), cue_core::cv_watch::GRID_PIXELS);
        assert_eq!(bright_luma.len(), cue_core::cv_watch::GRID_PIXELS);

        let dark_mean: f32 =
            dark_luma.iter().map(|&v| f32::from(v)).sum::<f32>() / dark_luma.len() as f32;
        let bright_mean: f32 =
            bright_luma.iter().map(|&v| f32::from(v)).sum::<f32>() / bright_luma.len() as f32;
        assert!(dark_mean < 45.0, "expected dark mean < 45, got {dark_mean}");
        assert!(
            bright_mean > 205.0,
            "expected bright mean > 205, got {bright_mean}"
        );
    }

    #[test]
    fn ax_messaging_timeout_and_walk_budget_constants_are_strictly_bounded() {
        // Per-element AX IPC timeout must stay tightly bounded (never macOS's 6s default).
        assert!(
            (0.05..=0.12).contains(&AX_MESSAGING_TIMEOUT_SECS),
            "AX_MESSAGING_TIMEOUT_SECS should be in 0.05..=0.12s, got {AX_MESSAGING_TIMEOUT_SECS}"
        );
        // Soft wall-clock deadline must prevent 1-2s stalls on busy browser/WebKit threads.
        assert!(
            AX_SNAPSHOT_TIME_BUDGET <= Duration::from_millis(180),
            "AX_SNAPSHOT_TIME_BUDGET should be <= 180ms, got {AX_SNAPSHOT_TIME_BUDGET:?}"
        );
        assert!(
            OSASCRIPT_FALLBACK_TIMEOUT <= Duration::from_millis(500),
            "OSASCRIPT_FALLBACK_TIMEOUT should be <= 500ms, got {OSASCRIPT_FALLBACK_TIMEOUT:?}"
        );
    }

    #[test]
    fn ax_error_classification_skips_individual_fallback_on_timeout_and_fatal_errors() {
        assert!(ax_error_is_timeout(K_AX_ERROR_CANNOT_COMPLETE));
        assert!(!ax_error_is_timeout(K_AX_ERROR_SUCCESS));
        assert!(!ax_error_is_timeout(K_AX_ERROR_INVALID_UI_ELEMENT));

        // Timeouts, detached elements, and disabled AX must never fan out into 14 individual IPCs.
        assert!(ax_error_should_skip_individual_fallback(
            K_AX_ERROR_CANNOT_COMPLETE
        ));
        assert!(ax_error_should_skip_individual_fallback(
            K_AX_ERROR_INVALID_UI_ELEMENT
        ));
        assert!(ax_error_should_skip_individual_fallback(
            K_AX_ERROR_API_DISABLED
        ));
        // Unsupported batched API (-25208 / -25205) still permits bounded individual fallback.
        assert!(!ax_error_should_skip_individual_fallback(-25208));
        assert!(!ax_error_should_skip_individual_fallback(-25205));
    }

    #[test]
    fn ax_walk_budget_consecutive_timeouts_preserve_partial_controls_and_abort_early() {
        let mut budget = AxWalkBudget::new(50, 200, Duration::from_secs(5));
        let mut collected_controls: Vec<&str> = Vec::new();

        // Collect two controls normally before encountering an unresponsive subtree.
        assert!(budget.try_consume_raw());
        budget.record_ipc_success();
        budget.consume_node();
        collected_controls.push("Modal OK");

        assert!(budget.try_consume_raw());
        budget.record_ipc_success();
        budget.consume_node();
        collected_controls.push("Canvas Toolbar");

        // Single timeout does not immediately abort the walk, and a subsequent success resets it.
        budget.record_ipc_timeout();
        assert!(budget.hit_deadline());
        assert!(!budget.is_time_or_ipc_exhausted());
        budget.record_ipc_success();
        assert_eq!(budget.consecutive_timeouts, 0);

        // Consecutive IPC timeouts trip the guard early without discarding collected controls.
        for _ in 0..MAX_AX_CONSECUTIVE_TIMEOUTS {
            budget.record_ipc_timeout();
        }
        assert!(budget.is_time_or_ipc_exhausted());
        assert!(budget.is_exhausted());
        assert!(!budget.try_consume_raw());

        // Partial controls collected prior to deadline/timeout remain intact.
        assert_eq!(collected_controls, vec!["Modal OK", "Canvas Toolbar"]);
    }

    #[test]
    fn run_osascript_with_timeout_rejects_zero_timeout_immediately() {
        let err = MacOsPlatform::run_osascript_with_timeout("return 1", Duration::ZERO)
            .expect_err("zero timeout should fail immediately");
        assert!(matches!(err, PlatformError::CommandFailed { .. }));
    }

    #[test]
    fn pasteboard_plain_text_guard_preserves_images_files_rich_text_and_multi_item_clipboards() {
        let s = |v: &str| v.to_string();

        // Empty pasteboard and standard plain-text-only single items are safe.
        assert!(pasteboard_is_safe_plain_text_only(0, &[]));
        assert!(pasteboard_is_safe_plain_text_only(
            1,
            &[s("public.utf8-plain-text")]
        ));
        assert!(pasteboard_is_safe_plain_text_only(
            1,
            &[
                s("public.utf8-plain-text"),
                s("NSStringPboardType"),
                s("public.utf16-external-plain-text"),
            ]
        ));

        // Fail-closed: empty type list on non-empty item or multiple items must bypass paste.
        assert!(!pasteboard_is_safe_plain_text_only(1, &[]));
        assert!(!pasteboard_is_safe_plain_text_only(
            2,
            &[s("public.utf8-plain-text")]
        ));

        // Images, file URLs, RTF, HTML, and password-manager concealed types must bypass paste.
        assert!(!pasteboard_is_safe_plain_text_only(
            1,
            &[s("public.png"), s("public.tiff")]
        ));
        assert!(!pasteboard_is_safe_plain_text_only(
            1,
            &[s("public.file-url"), s("public.utf8-plain-text")]
        ));
        assert!(!pasteboard_is_safe_plain_text_only(
            1,
            &[s("public.utf8-plain-text"), s("public.rtf")]
        ));
        assert!(!pasteboard_is_safe_plain_text_only(
            1,
            &[s("public.utf8-plain-text"), s("public.html")]
        ));
        assert!(!pasteboard_is_safe_plain_text_only(
            1,
            &[
                s("public.utf8-plain-text"),
                s("org.nspasteboard.ConcealedType")
            ]
        ));
    }

    #[test]
    fn ax_walk_budget_with_expired_shared_deadline_stops_immediately() {
        let expired = Instant::now()
            .checked_sub(Duration::from_millis(1))
            .unwrap_or_else(Instant::now);
        let mut budget = AxWalkBudget::new_with_deadline(50, 200, expired);
        assert!(budget.is_time_or_ipc_exhausted());
        assert!(budget.is_exhausted());
        assert!(budget.hit_deadline());
        assert!(!budget.try_consume_raw());
    }

    #[test]
    fn macos_capture_sharp_with_marker_respects_permission_or_bounds() {
        let platform = MacOsPlatform::default();
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            let err = platform
                .capture_sharp_with_marker(Some((100.0, 100.0)))
                .expect_err("expected PermissionDenied without Screen Recording permission");
            assert!(matches!(err, PlatformError::PermissionDenied(_)));
            return;
        }
        let frame = platform
            .capture_sharp_with_marker(Some((100.0, 100.0)))
            .expect("capture_sharp_with_marker should succeed when permission is granted");
        assert!(frame.width > 0 && frame.height > 0);
        assert!(frame.width.max(frame.height) <= crate::SHARP_CAPTURE_MAX_DIM);
    }
}
