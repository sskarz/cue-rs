//! macOS platform backend using native CoreGraphics / ApplicationServices FFI
//! plus `screencapture`, `osascript`, and `security` (Keychain) helpers.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_void};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use cue_core::CuePose;

use crate::{
    AccessibilityProvider, AppInfo, AxAction, AxNode, AxSnapshot, DisplayBounds, InputInjector,
    MouseButton, OverlayHints, OverlayPlacement, PlatformBackend, PlatformError, PlatformResult,
    PngFrame, RectF, ScreenCapture, SecretStore, SystemTray, TrayCommand, TrayState, WindowOverlay,
    browser_ax_unlock_attribute, compute_overlay_placement, format_tray_title, format_tray_tooltip,
    is_transparent_container_node, normalize_browser_url, parse_key_chord, parse_png_dimensions,
    tray_pose_label,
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

type CFTypeRef = *const c_void;
type CFTypeID = usize;
type CFIndex = isize;
type CFStringEncoding = u32;
type AXUIElementRef = *const c_void;
type AXValueRef = *const c_void;
type AXError = i32;
type AXValueType = u32;

const K_CF_STRING_ENCODING_UTF8: CFStringEncoding = 0x0800_0100;
const K_AX_ERROR_SUCCESS: AXError = 0;
const K_AX_VALUE_TYPE_CG_POINT: AXValueType = 1;
const K_AX_VALUE_TYPE_CG_SIZE: AXValueType = 2;

/// Hard caps on AX tree traversal so huge browser/Electron trees never hang snapshots.
const MAX_AX_DEPTH: usize = 16;
const MAX_RAW_AX_DEPTH: usize = 32;
const MAX_AX_NODES: usize = 256;
const MAX_AX_CHILDREN_PER_NODE: usize = 64;
const MAX_AX_VALUE_CHARS: usize = 512;
const AX_MESSAGING_TIMEOUT_SECS: f32 = 0.5;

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

/// AppKit window level constants (`NSWindowLevel`).
pub const NS_NORMAL_WINDOW_LEVEL: isize = 0;
pub const NS_FLOATING_WINDOW_LEVEL: isize = 3;
pub const NS_STATUS_WINDOW_LEVEL: isize = 25;

/// AppKit `NSWindowCollectionBehavior` bitflags.
pub const NS_WINDOW_COLLECTION_BEHAVIOR_DEFAULT: usize = 0;
pub const NS_WINDOW_COLLECTION_BEHAVIOR_CAN_JOIN_ALL_SPACES: usize = 1 << 0;
pub const NS_WINDOW_COLLECTION_BEHAVIOR_STATIONARY: usize = 1 << 4;
pub const NS_WINDOW_COLLECTION_BEHAVIOR_FULL_SCREEN_AUXILIARY: usize = 1 << 8;

/// Combined collection behavior for a floating non-activating Dynamic Island / Notch HUD.
pub const FLOATING_HUD_COLLECTION_BEHAVIOR: usize =
    NS_WINDOW_COLLECTION_BEHAVIOR_CAN_JOIN_ALL_SPACES
        | NS_WINDOW_COLLECTION_BEHAVIOR_FULL_SCREEN_AUXILIARY
        | NS_WINDOW_COLLECTION_BEHAVIOR_STATIONARY;

const NS_VARIABLE_STATUS_ITEM_LENGTH: f64 = -1.0;
const NS_IMAGE_LEFT: usize = 2;
const NS_CONTROL_STATE_VALUE_OFF: isize = 0;
const NS_CONTROL_STATE_VALUE_ON: isize = 1;
const NS_WINDOW_TITLE_VISIBLE: isize = 0;
const NS_WINDOW_TITLE_HIDDEN: isize = 1;
const NS_WINDOW_CLOSE_BUTTON: usize = 0;
const NS_WINDOW_MINIATURIZE_BUTTON: usize = 1;
const NS_WINDOW_ZOOM_BUTTON: usize = 2;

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
    fn AXUIElementCopyActionNames(element: AXUIElementRef, names: *mut CFTypeRef) -> AXError;
    fn AXUIElementPerformAction(element: AXUIElementRef, action: CFTypeRef) -> AXError;
    fn AXUIElementSetMessagingTimeout(element: AXUIElementRef, timeout_in_seconds: f32) -> AXError;
    fn AXUIElementGetTypeID() -> CFTypeID;
    fn AXValueGetTypeID() -> CFTypeID;
    fn AXValueGetValue(value: AXValueRef, value_type: AXValueType, value_ptr: *mut c_void) -> bool;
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
    static kCFBooleanTrue: CFTypeRef;
    fn CFRelease(cf: CFTypeRef);
    fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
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
    fn CFArrayGetTypeID() -> CFTypeID;
    fn CFArrayGetCount(the_array: CFTypeRef) -> CFIndex;
    fn CFArrayGetValueAtIndex(the_array: CFTypeRef, idx: CFIndex) -> *const c_void;
    fn CFURLGetTypeID() -> CFTypeID;
    fn CFURLGetString(an_url: CFTypeRef) -> CFTypeRef;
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

fn ax_copy_attr(elem: AXUIElementRef, attr: &str) -> Option<CfRef> {
    if elem.is_null() {
        return None;
    }
    let attr_cf = cf_string_from_str(attr)?;
    let mut out: CFTypeRef = std::ptr::null();
    let err = unsafe { AXUIElementCopyAttributeValue(elem, attr_cf.as_ptr(), &mut out) };
    if err != K_AX_ERROR_SUCCESS || out.is_null() {
        return None;
    }
    unsafe { CfRef::from_owned(out) }
}

fn ax_attr_string(elem: AXUIElementRef, attr: &str) -> Option<String> {
    let val = ax_copy_attr(elem, attr)?;
    cf_string_or_url_to_rust(val.as_ptr())
}

fn ax_attr_bool(elem: AXUIElementRef, attr: &str) -> Option<bool> {
    let val = ax_copy_attr(elem, attr)?;
    unsafe {
        if CFGetTypeID(val.as_ptr()) == CFBooleanGetTypeID() {
            Some(CFBooleanGetValue(val.as_ptr()))
        } else {
            None
        }
    }
}

fn ax_attr_cgpoint(elem: AXUIElementRef, attr: &str) -> Option<CGPoint> {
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

fn ax_attr_cgsize(elem: AXUIElementRef, attr: &str) -> Option<CGSize> {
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
        let guard = unlocked_pids.lock().unwrap();
        if guard.contains(&pid) {
            return;
        }
    }
    if let Some(attr) = cf_string_from_str(unlock_attr.as_ax_attribute()) {
        let _ = unsafe { AXUIElementSetAttributeValue(app_elem, attr.as_ptr(), kCFBooleanTrue) };
    }
    unlocked_pids.lock().unwrap().insert(pid);
}

fn ax_focused_window_for_pid(
    pid: u32,
    app_name: &str,
    bundle_id: Option<&str>,
    unlocked_pids: &Mutex<HashSet<u32>>,
) -> Option<CfRef> {
    let app_elem = unsafe { CfRef::from_owned(AXUIElementCreateApplication(pid as i32)) }?;
    unsafe {
        AXUIElementSetMessagingTimeout(app_elem.as_ptr(), AX_MESSAGING_TIMEOUT_SECS);
    }

    unlock_browser_ax_tree(pid, app_elem.as_ptr(), app_name, bundle_id, unlocked_pids);

    if let Some(win) = ax_copy_attr(app_elem.as_ptr(), "AXFocusedWindow") {
        return Some(win);
    }
    if let Some(win) = ax_copy_attr(app_elem.as_ptr(), "AXMainWindow") {
        return Some(win);
    }
    if let Some(windows) = ax_copy_attr(app_elem.as_ptr(), "AXWindows") {
        unsafe {
            if CFGetTypeID(windows.as_ptr()) == CFArrayGetTypeID()
                && CFArrayGetCount(windows.as_ptr()) > 0
            {
                let first = CFArrayGetValueAtIndex(windows.as_ptr(), 0);
                if let Some(retained) = CfRef::from_borrowed(first) {
                    return Some(retained);
                }
            }
        }
    }
    None
}

fn truncate_chars(s: String, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s
    } else {
        s.chars().take(max_chars).collect()
    }
}

struct AxWalkContext<'a> {
    max_depth: usize,
    remaining_nodes: usize,
    next_id: u32,
    cache: &'a mut HashMap<u32, CachedAxElement>,
}

fn walk_ax_element(
    elem: AXUIElementRef,
    semantic_depth: usize,
    raw_depth: usize,
    ctx: &mut AxWalkContext<'_>,
) -> Vec<AxNode> {
    if ctx.remaining_nodes == 0 || raw_depth > MAX_RAW_AX_DEPTH {
        return Vec::new();
    }

    let role = ax_attr_string(elem, "AXRole").unwrap_or_default();
    let subrole = ax_attr_string(elem, "AXSubrole").filter(|s| !s.is_empty());
    let mut title = ax_attr_string(elem, "AXTitle").unwrap_or_default();
    if title.is_empty() {
        title = ax_attr_string(elem, "AXDescription").unwrap_or_default();
    }
    let value = ax_attr_string(elem, "AXValue")
        .filter(|v| !v.is_empty())
        .map(|v| truncate_chars(v, MAX_AX_VALUE_CHARS));
    let placeholder = ax_attr_string(elem, "AXPlaceholderValue")
        .filter(|v| !v.is_empty())
        .map(|v| truncate_chars(v, MAX_AX_VALUE_CHARS));
    let url = ax_attr_string(elem, "AXURL")
        .and_then(|u| normalize_browser_url(&u))
        .or_else(|| {
            if role == "AXWebArea" {
                ax_attr_string(elem, "AXDocument").and_then(|u| normalize_browser_url(&u))
            } else {
                None
            }
        });
    let dom_id = ax_attr_string(elem, "AXDOMIdentifier").filter(|v| !v.is_empty());
    let enabled = ax_attr_bool(elem, "AXEnabled").unwrap_or(true);
    let focused = ax_attr_bool(elem, "AXFocused").unwrap_or(false);
    let actions = ax_action_names(elem);

    let pos = ax_attr_cgpoint(elem, "AXPosition").unwrap_or(CGPoint { x: 0.0, y: 0.0 });
    let size = ax_attr_cgsize(elem, "AXSize").unwrap_or(CGSize {
        width: 0.0,
        height: 0.0,
    });
    let bounds = RectF::new(
        pos.x as f32,
        pos.y as f32,
        size.width as f32,
        size.height as f32,
    );

    let candidate = AxNode {
        id: 0,
        role,
        subrole,
        title,
        value,
        placeholder,
        url,
        dom_id,
        bounds,
        enabled,
        focused,
        actions,
        children: Vec::new(),
    };

    // Pass-through prune empty layout containers (AXGroup, AXGenericElement, AXScrollArea, etc.)
    // without consuming the node budget or incrementing semantic depth.
    if is_transparent_container_node(&candidate) {
        if semantic_depth >= ctx.max_depth || raw_depth >= MAX_RAW_AX_DEPTH {
            return Vec::new();
        }
        let mut promoted = Vec::new();
        for child in ax_children(elem, MAX_AX_CHILDREN_PER_NODE) {
            if ctx.remaining_nodes == 0 {
                break;
            }
            promoted.extend(walk_ax_element(
                child.as_ptr(),
                semantic_depth,
                raw_depth + 1,
                ctx,
            ));
        }
        return promoted;
    }

    ctx.remaining_nodes -= 1;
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

    let mut children = Vec::new();
    if semantic_depth < ctx.max_depth && ctx.remaining_nodes > 0 {
        for child in ax_children(elem, MAX_AX_CHILDREN_PER_NODE) {
            if ctx.remaining_nodes == 0 {
                break;
            }
            children.extend(walk_ax_element(
                child.as_ptr(),
                semantic_depth + 1,
                raw_depth + 1,
                ctx,
            ));
        }
    }

    let mut node = candidate;
    node.id = id;
    node.children = children;
    vec![node]
}

fn find_ax_browser_url_recursive(
    elem: AXUIElementRef,
    depth: usize,
    max_depth: usize,
    remaining: &mut usize,
) -> Option<String> {
    if *remaining == 0 {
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

    if depth >= max_depth || *remaining == 0 {
        return None;
    }

    for child in ax_children(elem, MAX_AX_CHILDREN_PER_NODE.min(*remaining)) {
        if *remaining == 0 {
            break;
        }
        if let Some(found) =
            find_ax_browser_url_recursive(child.as_ptr(), depth + 1, max_depth, remaining)
        {
            return Some(found);
        }
    }
    None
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

unsafe fn msg_send_id_id_id(receiver: ObjcId, sel: ObjcSel, arg1: ObjcId, arg2: ObjcId) -> ObjcId {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId, ObjcId) -> ObjcId =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg1, arg2) }
}

unsafe fn msg_send_id_id_sel_id(
    receiver: ObjcId,
    sel: ObjcSel,
    arg1: ObjcId,
    arg2: ObjcSel,
    arg3: ObjcId,
) -> ObjcId {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId, ObjcSel, ObjcId) -> ObjcId =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg1, arg2, arg3) }
}

unsafe fn msg_send_bool_sel(receiver: ObjcId, sel: ObjcSel, arg: ObjcSel) -> bool {
    let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcSel) -> i8 =
        unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
    unsafe { f(receiver, sel, arg) != 0 }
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

type TrayCallbackFn = Arc<dyn Fn(TrayCommand) + Send + Sync + 'static>;

static TRAY_CALLBACKS: OnceLock<Mutex<HashMap<usize, TrayCallbackFn>>> = OnceLock::new();
static TRAY_TARGET_CLASS: OnceLock<usize> = OnceLock::new();

fn tray_callbacks() -> &'static Mutex<HashMap<usize, TrayCallbackFn>> {
    TRAY_CALLBACKS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Maps a [`TrayCommand`] to its stable macOS `NSMenuItem` integer tag.
pub const fn tray_command_to_menu_tag(command: TrayCommand) -> isize {
    match command {
        TrayCommand::ShowHud => MENU_TAG_SHOW_HUD,
        TrayCommand::ToggleHud => MENU_TAG_TOGGLE_HUD,
        TrayCommand::ToggleListen => MENU_TAG_TOGGLE_LISTEN,
        TrayCommand::ToggleLiveDangerously => MENU_TAG_TOGGLE_LIVE_DANGEROUSLY,
        TrayCommand::OpenSettings => MENU_TAG_OPEN_SETTINGS,
        TrayCommand::Quit => MENU_TAG_QUIT,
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
        let sel = objc_sel(c"onCueTrayMenuItem:");
        let imp = on_cue_tray_menu_item as *const c_void;
        let _ = class_addMethod(cls, sel, imp, c"v@:@".as_ptr());
        objc_registerClassPair(cls);
        cls as usize
    });
    ptr as ObjcClass
}

unsafe fn create_menu_item(
    title: &str,
    action: ObjcSel,
    target: ObjcId,
    tag: Option<isize>,
    enabled: bool,
) -> ObjcId {
    let item_cls = unsafe { objc_class(c"NSMenuItem") };
    if item_cls.is_null() {
        return std::ptr::null_mut();
    }
    let Some(title_cf) = cf_string_from_str(title) else {
        return std::ptr::null_mut();
    };
    let Some(empty_cf) = cf_string_from_str("") else {
        return std::ptr::null_mut();
    };
    let alloc = unsafe { msg_send_id0(item_cls, objc_sel(c"alloc")) };
    if alloc.is_null() {
        return std::ptr::null_mut();
    }
    let item = unsafe {
        msg_send_id_id_sel_id(
            alloc,
            objc_sel(c"initWithTitle:action:keyEquivalent:"),
            title_cf.as_ptr() as ObjcId,
            action,
            empty_cf.as_ptr() as ObjcId,
        )
    };
    if item.is_null() {
        return std::ptr::null_mut();
    }
    if !target.is_null() {
        unsafe { msg_send_void_id(item, objc_sel(c"setTarget:"), target) };
    }
    if let Some(tag_val) = tag {
        unsafe { msg_send_void_isize(item, objc_sel(c"setTag:"), tag_val) };
    }
    unsafe { msg_send_void_bool(item, objc_sel(c"setEnabled:"), enabled) };
    item
}

unsafe fn add_separator_item(menu: ObjcId) {
    let item_cls = unsafe { objc_class(c"NSMenuItem") };
    if item_cls.is_null() {
        return;
    }
    let sep = unsafe { msg_send_id0(item_cls, objc_sel(c"separatorItem")) };
    if !sep.is_null() {
        unsafe { msg_send_void_id(menu, objc_sel(c"addItem:"), sep) };
    }
}

struct MainThreadTrayUpdate {
    status_item: ObjcId,
    header_item: ObjcId,
    listen_item: ObjcId,
    live_dangerously_item: ObjcId,
    title: String,
    tooltip: String,
    status_header: String,
    listen_label: &'static str,
    sf_symbol: &'static str,
    live_dangerously: bool,
}

unsafe fn apply_tray_ui_on_main_thread(update: &MainThreadTrayUpdate) {
    let title_cf = cf_string_from_str(&update.title);
    let tooltip_cf = cf_string_from_str(&update.tooltip);
    let header_cf = cf_string_from_str(&update.status_header);
    let listen_cf = cf_string_from_str(update.listen_label);
    let symbol_cf = cf_string_from_str(update.sf_symbol);

    let button = unsafe { msg_send_id0(update.status_item, objc_sel(c"button")) };
    if !button.is_null() {
        let mut applied_symbol = false;
        let image_cls = unsafe { objc_class(c"NSImage") };
        let sym_sel = unsafe { objc_sel(c"imageWithSystemSymbolName:accessibilityDescription:") };
        if !image_cls.is_null()
            && unsafe { msg_send_bool_sel(image_cls, objc_sel(c"respondsToSelector:"), sym_sel) }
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
                    msg_send_void_usize(button, objc_sel(c"setImagePosition:"), NS_IMAGE_LEFT);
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
                applied_symbol = true;
            }
        }

        if !applied_symbol {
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

    if !update.header_item.is_null()
        && let Some(ref h) = header_cf
    {
        unsafe {
            msg_send_void_id(
                update.header_item,
                objc_sel(c"setTitle:"),
                h.as_ptr() as ObjcId,
            );
        }
    }

    if !update.listen_item.is_null()
        && let Some(ref l) = listen_cf
    {
        unsafe {
            msg_send_void_id(
                update.listen_item,
                objc_sel(c"setTitle:"),
                l.as_ptr() as ObjcId,
            );
        }
    }

    if !update.live_dangerously_item.is_null() {
        let check_state = if update.live_dangerously {
            NS_CONTROL_STATE_VALUE_ON
        } else {
            NS_CONTROL_STATE_VALUE_OFF
        };
        unsafe {
            msg_send_void_isize(
                update.live_dangerously_item,
                objc_sel(c"setState:"),
                check_state,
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
        let sel_release = objc_sel(c"release");
        if !update.live_dangerously_item.is_null() {
            msg_send_void0(update.live_dangerously_item, sel_release);
        }
        if !update.listen_item.is_null() {
            msg_send_void0(update.listen_item, sel_release);
        }
        if !update.header_item.is_null() {
            msg_send_void0(update.header_item, sel_release);
        }
        if !update.status_item.is_null() {
            msg_send_void0(update.status_item, sel_release);
        }
    }
}

struct MainThreadTrayCleanup {
    status_item: ObjcId,
    menu: ObjcId,
    menu_target: ObjcId,
    header_item: ObjcId,
    listen_item: ObjcId,
    live_dangerously_item: ObjcId,
}

unsafe fn cleanup_tray_on_main_thread(cleanup: &MainThreadTrayCleanup) {
    unsafe {
        let sel_release = objc_sel(c"release");
        if !cleanup.status_item.is_null() {
            msg_send_void_id(
                cleanup.status_item,
                objc_sel(c"setMenu:"),
                std::ptr::null_mut(),
            );
            let status_bar_cls = objc_class(c"NSStatusBar");
            if !status_bar_cls.is_null() {
                let bar = msg_send_id0(status_bar_cls, objc_sel(c"systemStatusBar"));
                if !bar.is_null() {
                    msg_send_void_id(bar, objc_sel(c"removeStatusItem:"), cleanup.status_item);
                }
            }
            msg_send_void0(cleanup.status_item, sel_release);
        }
        if !cleanup.live_dangerously_item.is_null() {
            msg_send_void0(cleanup.live_dangerously_item, sel_release);
        }
        if !cleanup.listen_item.is_null() {
            msg_send_void0(cleanup.listen_item, sel_release);
        }
        if !cleanup.header_item.is_null() {
            msg_send_void0(cleanup.header_item, sel_release);
        }
        if !cleanup.menu.is_null() {
            msg_send_void0(cleanup.menu, sel_release);
        }
        if !cleanup.menu_target.is_null() {
            msg_send_void0(cleanup.menu_target, sel_release);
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

/// Native macOS menu bar item backed by `NSStatusBar.systemStatusBar` with an interactive `NSMenu`.
///
/// Safely degrades to a tracked no-op when invoked off the main thread or without an active
/// `NSApplication` (for example in headless unit tests).
#[derive(Debug)]
pub struct MacOsStatusItem {
    status_item: ObjcId,
    menu: ObjcId,
    menu_target: ObjcId,
    header_item: ObjcId,
    listen_item: ObjcId,
    live_dangerously_item: ObjcId,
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

    /// Creates a new variable-length menu bar status item wired to `callback` via an interactive
    /// `NSMenu` and `CueTrayMenuTarget`.
    pub fn with_callback(callback: Option<TrayCallbackFn>) -> PlatformResult<Self> {
        let mut status_item = std::ptr::null_mut();
        let mut menu = std::ptr::null_mut();
        let mut menu_target = std::ptr::null_mut();
        let mut header_item = std::ptr::null_mut();
        let mut listen_item = std::ptr::null_mut();
        let mut live_dangerously_item = std::ptr::null_mut();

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
                            menu_target = msg_send_id0(alloc, objc_sel(c"init"));
                        }
                    }

                    if !menu_target.is_null()
                        && let Some(cb) = callback
                    {
                        tray_callbacks()
                            .lock()
                            .unwrap()
                            .insert(menu_target as usize, cb);
                    }

                    let menu_cls = objc_class(c"NSMenu");
                    if !menu_cls.is_null()
                        && let Some(empty_cf) = cf_string_from_str("")
                    {
                        let alloc = msg_send_id0(menu_cls, objc_sel(c"alloc"));
                        if !alloc.is_null() {
                            menu = msg_send_id_id(
                                alloc,
                                objc_sel(c"initWithTitle:"),
                                empty_cf.as_ptr() as ObjcId,
                            );
                        }
                    }

                    if !menu.is_null() {
                        let sel_add_item = objc_sel(c"addItem:");
                        let sel_release = objc_sel(c"release");
                        let sel_action = objc_sel(c"onCueTrayMenuItem:");

                        msg_send_void_bool(menu, objc_sel(c"setAutoenablesItems:"), false);

                        // 1. Disabled status header
                        header_item = create_menu_item(
                            "Aere Cue · Ready",
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            None,
                            false,
                        );
                        if !header_item.is_null() {
                            msg_send_void_id(menu, sel_add_item, header_item);
                        }

                        // 2. Separator
                        add_separator_item(menu);

                        // 3. Show / Hide Cue HUD
                        let toggle_hud_item = create_menu_item(
                            "Show / Hide Cue HUD",
                            sel_action,
                            menu_target,
                            Some(tray_command_to_menu_tag(TrayCommand::ToggleHud)),
                            true,
                        );
                        if !toggle_hud_item.is_null() {
                            msg_send_void_id(menu, sel_add_item, toggle_hud_item);
                            msg_send_void0(toggle_hud_item, sel_release);
                        }

                        // 4. Start / Stop Listening (⌥Space)
                        listen_item = create_menu_item(
                            tray_listen_menu_label(CuePose::Resting),
                            sel_action,
                            menu_target,
                            Some(tray_command_to_menu_tag(TrayCommand::ToggleListen)),
                            true,
                        );
                        if !listen_item.is_null() {
                            msg_send_void_id(menu, sel_add_item, listen_item);
                        }

                        // 5. I like to live dangerously (with native macOS checkmark)
                        live_dangerously_item = create_menu_item(
                            "I like to live dangerously",
                            sel_action,
                            menu_target,
                            Some(tray_command_to_menu_tag(TrayCommand::ToggleLiveDangerously)),
                            true,
                        );
                        if !live_dangerously_item.is_null() {
                            msg_send_void_isize(
                                live_dangerously_item,
                                objc_sel(c"setState:"),
                                NS_CONTROL_STATE_VALUE_OFF,
                            );
                            msg_send_void_id(menu, sel_add_item, live_dangerously_item);
                        }

                        // 6. Settings…
                        let settings_item = create_menu_item(
                            "Settings…",
                            sel_action,
                            menu_target,
                            Some(tray_command_to_menu_tag(TrayCommand::OpenSettings)),
                            true,
                        );
                        if !settings_item.is_null() {
                            msg_send_void_id(menu, sel_add_item, settings_item);
                            msg_send_void0(settings_item, sel_release);
                        }

                        // 7. Separator
                        add_separator_item(menu);

                        // 8. Quit Aere Cue
                        let quit_item = create_menu_item(
                            "Quit Aere Cue",
                            sel_action,
                            menu_target,
                            Some(tray_command_to_menu_tag(TrayCommand::Quit)),
                            true,
                        );
                        if !quit_item.is_null() {
                            msg_send_void_id(menu, sel_add_item, quit_item);
                            msg_send_void0(quit_item, sel_release);
                        }

                        // Attach menu to NSStatusItem
                        msg_send_void_id(status_item, objc_sel(c"setMenu:"), menu);
                    }
                }
            }
        }

        let default_state = TrayState::default();
        Ok(Self {
            status_item,
            menu,
            menu_target,
            header_item,
            listen_item,
            live_dangerously_item,
            last_title: Mutex::new(String::new()),
            last_tooltip: Mutex::new(String::new()),
            last_status_header: Mutex::new(format_menu_status_header(&default_state)),
            last_live_dangerously: Mutex::new(false),
        })
    }

    /// Replaces or clears the command callback invoked when a menu bar item is clicked.
    pub fn set_callback(&self, callback: Option<TrayCallbackFn>) {
        if self.menu_target.is_null() {
            return;
        }
        let mut guard = tray_callbacks().lock().unwrap();
        if let Some(cb) = callback {
            guard.insert(self.menu_target as usize, cb);
        } else {
            guard.remove(&(self.menu_target as usize));
        }
    }

    /// Updates the menu bar item's button icon/title, tooltip, menu header, and checkmark state.
    pub fn apply_state(&self, state: &TrayState) -> PlatformResult<()> {
        let title = format_tray_title(state);
        let tooltip = format_tray_tooltip(state);
        let status_header = format_menu_status_header(state);
        *self.last_title.lock().unwrap() = title.clone();
        *self.last_tooltip.lock().unwrap() = tooltip.clone();
        *self.last_status_header.lock().unwrap() = status_header.clone();
        *self.last_live_dangerously.lock().unwrap() = state.live_dangerously;

        if !self.status_item.is_null() {
            let update = MainThreadTrayUpdate {
                status_item: self.status_item,
                header_item: self.header_item,
                listen_item: self.listen_item,
                live_dangerously_item: self.live_dangerously_item,
                title,
                tooltip,
                status_header,
                listen_label: tray_listen_menu_label(state.pose),
                sf_symbol: tray_pose_sf_symbol(state.pose, state.live_dangerously),
                live_dangerously: state.live_dangerously,
            };

            if is_appkit_main_thread_ready() {
                unsafe { apply_tray_ui_on_main_thread(&update) };
            } else if unsafe { !NSApp.is_null() } {
                unsafe {
                    let sel_retain = objc_sel(c"retain");
                    let _ = msg_send_id0(update.status_item, sel_retain);
                    if !update.header_item.is_null() {
                        let _ = msg_send_id0(update.header_item, sel_retain);
                    }
                    if !update.listen_item.is_null() {
                        let _ = msg_send_id0(update.listen_item, sel_retain);
                    }
                    if !update.live_dangerously_item.is_null() {
                        let _ = msg_send_id0(update.live_dangerously_item, sel_retain);
                    }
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
        if !self.menu_target.is_null() {
            tray_callbacks()
                .lock()
                .unwrap()
                .remove(&(self.menu_target as usize));
        }

        let has_native_handles = !self.status_item.is_null()
            || !self.menu.is_null()
            || !self.menu_target.is_null()
            || !self.header_item.is_null()
            || !self.listen_item.is_null()
            || !self.live_dangerously_item.is_null();

        if has_native_handles {
            let cleanup = MainThreadTrayCleanup {
                status_item: self.status_item,
                menu: self.menu,
                menu_target: self.menu_target,
                header_item: self.header_item,
                listen_item: self.listen_item,
                live_dangerously_item: self.live_dangerously_item,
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
        self.menu = std::ptr::null_mut();
        self.menu_target = std::ptr::null_mut();
        self.header_item = std::ptr::null_mut();
        self.listen_item = std::ptr::null_mut();
        self.live_dangerously_item = std::ptr::null_mut();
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

fn apply_to_front_app_windows_with_hints(
    enabled: bool,
    hints: &OverlayHints,
    platform: &MacOsPlatform,
) -> PlatformResult<usize> {
    if !is_appkit_main_thread_ready() {
        return Ok(0);
    }

    let display = platform.display_bounds()?;
    let mut updated = 0usize;

    unsafe {
        let app_cls = objc_class(c"NSApplication");
        if app_cls.is_null() {
            return Ok(0);
        }
        let app = msg_send_id0(app_cls, objc_sel(c"sharedApplication"));
        if app.is_null() {
            return Ok(0);
        }
        let windows = msg_send_id0(app, objc_sel(c"windows"));
        if windows.is_null() {
            return Ok(0);
        }

        let count = msg_send_usize0(windows, objc_sel(c"count"));
        let sel_object_at = objc_sel(c"objectAtIndex:");
        let sel_set_level = objc_sel(c"setLevel:");
        let sel_set_behavior = objc_sel(c"setCollectionBehavior:");
        let sel_set_title_vis = objc_sel(c"setTitleVisibility:");
        let sel_set_titlebar_transparent = objc_sel(c"setTitlebarAppearsTransparent:");
        let sel_set_movable_bg = objc_sel(c"setMovableByWindowBackground:");
        let sel_set_ignores_mouse = objc_sel(c"setIgnoresMouseEvents:");
        let sel_std_btn = objc_sel(c"standardWindowButton:");
        let sel_set_hidden = objc_sel(c"setHidden:");
        let sel_set_frame = objc_sel(c"setFrame:display:");

        for idx in 0..count {
            let win = msg_send_id_usize(windows, sel_object_at, idx);
            if win.is_null() {
                continue;
            }

            if enabled {
                let target_level = if hints.notch_attached {
                    NS_STATUS_WINDOW_LEVEL
                } else {
                    NS_FLOATING_WINDOW_LEVEL
                };
                msg_send_void_isize(win, sel_set_level, target_level);
                msg_send_void_usize(win, sel_set_behavior, FLOATING_HUD_COLLECTION_BEHAVIOR);
                msg_send_void_isize(win, sel_set_title_vis, NS_WINDOW_TITLE_HIDDEN);
                msg_send_void_bool(win, sel_set_titlebar_transparent, true);
                msg_send_void_bool(win, sel_set_movable_bg, true);
                msg_send_void_bool(win, sel_set_ignores_mouse, hints.click_through);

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

                if let Ok(placement) = platform.place_overlay(panel_w, panel_h, hints) {
                    let appkit_rect =
                        top_left_to_appkit_rect(display.bounds.height, placement.frame);
                    msg_send_void_rect_bool(win, sel_set_frame, appkit_rect, true);
                }
            } else {
                msg_send_void_isize(win, sel_set_level, NS_NORMAL_WINDOW_LEVEL);
                msg_send_void_usize(win, sel_set_behavior, NS_WINDOW_COLLECTION_BEHAVIOR_DEFAULT);
                msg_send_void_isize(win, sel_set_title_vis, NS_WINDOW_TITLE_VISIBLE);
                msg_send_void_bool(win, sel_set_titlebar_transparent, false);
                msg_send_void_bool(win, sel_set_movable_bg, false);
                msg_send_void_bool(win, sel_set_ignores_mouse, false);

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
    }

    Ok(updated)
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
        }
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
        if let Ok(app) = self.frontmost_app()
            && let Some(pid) = app.pid
            && let Some(win) = ax_focused_window_for_pid(
                pid,
                &app.name,
                app.bundle_id.as_deref(),
                &self.unlocked_browser_pids,
            )
            && let Some(title) = ax_attr_string(win.as_ptr(), "AXTitle")
            && !title.is_empty()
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
        Self::run_osascript(script)
    }

    fn focused_browser_url(&self) -> PlatformResult<Option<String>> {
        let app = self.frontmost_app()?;

        // AX-first: inspect AXWebArea (AXURL / AXDocument) and address bar AXTextField directly
        // via the unlocked accessibility tree — zero AppleScript Automation permission popups!
        if self.has_accessibility_permission()
            && let Some(pid) = app.pid
            && let Some(win) = ax_focused_window_for_pid(
                pid,
                &app.name,
                app.bundle_id.as_deref(),
                &self.unlocked_browser_pids,
            )
        {
            let mut budget = 256usize;
            if let Some(url) = find_ax_browser_url_recursive(win.as_ptr(), 0, 12, &mut budget) {
                return Ok(Some(url));
            }
        }

        // Fallback to AppleScript only if native AX did not expose a URL.
        if let Some(script) = browser_applescript_for_app(&app.name, app.bundle_id.as_deref())
            && let Ok(raw) = Self::run_osascript(&script)
            && let Some(url) = normalize_browser_url(&raw)
        {
            return Ok(Some(url));
        }

        Ok(None)
    }

    fn snapshot_tree(&self, max_depth: usize) -> PlatformResult<AxSnapshot> {
        self.ensure_accessibility()?;
        let app = self.frontmost_app()?;
        let window_title = self.focused_window_title().unwrap_or_default();
        let browser_url = self.focused_browser_url().ok().flatten();

        if max_depth == 0 {
            self.snapshot_elements.lock().unwrap().clear();
            return Ok(AxSnapshot {
                app,
                window_title,
                browser_url,
                nodes: Vec::new(),
            });
        }

        let bounded_depth = max_depth.min(MAX_AX_DEPTH);
        let mut new_cache = HashMap::new();
        let mut nodes = Vec::new();

        if let Some(pid) = app.pid
            && let Some(root) = ax_focused_window_for_pid(
                pid,
                &app.name,
                app.bundle_id.as_deref(),
                &self.unlocked_browser_pids,
            )
        {
            let mut ctx = AxWalkContext {
                max_depth: bounded_depth,
                remaining_nodes: MAX_AX_NODES,
                next_id: 1,
                cache: &mut new_cache,
            };
            nodes = walk_ax_element(root.as_ptr(), 0, 0, &mut ctx);
        }

        *self.snapshot_elements.lock().unwrap() = new_cache;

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

    fn perform_ax_action(&self, node_id: u32, action: AxAction) -> PlatformResult<()> {
        self.ensure_accessibility()?;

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
                if let Some(act_cf) = cf_string_from_str("AXPress") {
                    let err = unsafe { AXUIElementPerformAction(elem.as_ptr(), act_cf.as_ptr()) };
                    if err == K_AX_ERROR_SUCCESS {
                        return Ok(());
                    }
                }
                if !bounds.is_empty() {
                    let (cx, cy) = bounds.center();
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
                if let (Some(attr_cf), Some(val_cf)) =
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
                        return Ok(());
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
                self.press_keys("Cmd+A")?;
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
}
