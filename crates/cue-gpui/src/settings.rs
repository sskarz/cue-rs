//! 1:1 Swift-to-GPUI port of the Aere Cue **Settings** window (`SettingsRootView.swift`).
//!
//! Layout mirrors the Swift Scribble Settings window:
//! - Warm Paper / Chalk on Slate dot-grid canvas, **224 pt** sidebar, **1.1 pt** `inkFaint` divider,
//!   page area `minWidth 480`.
//! - Sidebar rows in Swift order — General, Voice, Permissions, Privacy & Safety → hairline
//!   separator → MCP & Shortcuts, About — each with a paper icon tile, selected row using the
//!   `card` fill + cursor-red hairline border + red marker underline.
//! - Grouped Scribble cards (`CueScribbleCard`: radius 12, border 1.75, hard +3 shadow, padding 14)
//!   with hairline row dividers, `SettingLabel` (13 medium title / 11.5 regular secondary detail),
//!   `CueScribbleToggleStyle` 16×16 wobbly checkbox in a 24×24 hit target, `SettingsStatusBadge`,
//!   `SettingsIconTile`, and the cursor-red `CueTitleUnderline` under every 22 pt New York Bold
//!   Italic page title.
//! - Exact Swift copy for every row, toggle detail, footer and warning, including
//!   **“I like to live dangerously”** with the clear cursor-red absolute-checkout-safeguard notice.

use std::cell::RefCell;
use std::time::{Duration, Instant};

use cue_audio::cues::TactileCue;
use cue_core::{CuePose, MCP_PROTOCOL_VERSION, ThemeMode};
use gpui::{
    Animation, AnimationExt, App, Bounds, ClickEvent, ClipboardItem, Context, Div, ElementId,
    FillOptions, FontWeight, Hsla, InteractiveElement, KeyDownEvent, LineCap, LineJoin,
    ParentElement, PathBuilder, PathStyle, Pixels, Point, SharedString, Stateful,
    StatefulInteractiveElement, StrokeOptions, Styled, TextAlign, Window, canvas, div, point,
    prelude::FluentBuilder, px,
};

use crate::app_state::{
    CueAppState, InputField, ModelProvider, SettingsDestination, SettingsTab, UpdateCheckState,
};
use crate::confirm_card::checker_shadow_canvas;
use crate::mascot::render_cue_mascot_at;
use crate::theme::{ScribbleMetrics, ScribblePalette, scribble_pen, scribble_seed};
use crate::{AppActions, ScribbleApp};

// ---------------------------------------------------------------------------
// Constants — canonical Aere Cue copy, links & licence metadata
// ---------------------------------------------------------------------------

/// macOS Keychain service used by `cue-platform` for every Aere Cue secret.
const KEYCHAIN_SERVICE: &str = "com.aere.cue";

/// OS settings deep-link that lands on the Accessibility privacy pane.
pub const MACOS_ACCESSIBILITY_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility";
pub(crate) const MACOS_MICROPHONE_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone";
pub(crate) const MACOS_SCREEN_RECORDING_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture";
const MACOS_INPUT_MONITORING_SETTINGS_URL: &str =
    "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent";

const GITHUB_REPO_URL: &str = "https://github.com/sskarz/cue-rs";
const GITHUB_RELEASES_URL: &str = "https://github.com/sskarz/cue-rs/releases";
const GITHUB_ISSUES_URL: &str = "https://github.com/sskarz/cue-rs/issues";

const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Stdio command advertised to MCP clients (`cue-gpui --mcp`).
const MCP_STDIO_COMMAND: &str = "cue-gpui --mcp";

/// Ready-to-paste MCP client configuration (identical shape to Swift's `mcpConfigSnippet`).
const MCP_CONFIG_JSON: &str = "{\n  \"mcpServers\": {\n    \"cue\": {\n      \"command\": \"cue-gpui\",\n      \"args\": [\"--mcp\"]\n    }\n  }\n}";

/// Exact Swift copy for the “I like to live dangerously” toggle detail. It carries the
/// absolute checkout safeguard guarantee directly in the subtitle (no separate alert banner),
/// keeping the `Show advanced` disclosure visible on first paint just like Swift.
const LIVE_DANGEROUSLY_DETAIL: &str = "Removes routine safeguards and confirmations, including after web content. Checkout, payment, purchase, and financial transactions always remain an absolute safeguard.";

/// Swift `GeneralSettingsPage` shortcut rows: `(title, detail, standard combo glyphs)`.
const GENERAL_SHORTCUTS: [(&str, &str, &str); 3] = [
    (
        "Turn Cue on or off",
        "On, it listens at once and until you turn it off. Off, everything stops and the microphone is off, for its name too.",
        "⌥B",
    ),
    (
        "Mute the microphone",
        "While Cue is on. What it is doing goes on, and you can type.",
        "⌥M",
    ),
    (
        "Talk to Cue",
        "Press to talk and again to stop. Press twice quickly to type instead.",
        "⌥Space",
    ),
];

const ALWAYS_SHOW_COMMAND_BAR_DETAIL: &str = "Keeps the compact type and voice bar at the top of the screen while Cue is idle, not while it is off. Click it to type. Drag it to move it; right-click it to put it back.";

// ---------------------------------------------------------------------------
// Sidebar pages (Swift `SettingsPage` subset that maps to real GPUI capabilities)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum SettingsSidebarPage {
    General,
    Voice,
    Skills,
    ModelKeys,
    Permissions,
    Privacy,
    LocalModels,
    Activity,
    Mcp,
    About,
}

impl SettingsSidebarPage {
    /// Sidebar order, matching Swift `SettingsRootView` (seven main pages → separator →
    /// Activity and About).
    const MAIN: [Self; 7] = [
        Self::General,
        Self::Voice,
        Self::Skills,
        Self::ModelKeys,
        Self::Permissions,
        Self::Privacy,
        Self::LocalModels,
    ];
    const BOTTOM: [Self; 2] = [Self::Activity, Self::About];

    const fn key(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::Voice => "voice",
            Self::Skills => "skills",
            Self::ModelKeys => "model-keys",
            Self::Permissions => "permissions",
            Self::Privacy => "privacy",
            Self::LocalModels => "local-models",
            Self::Activity => "activity",
            Self::Mcp => "mcp",
            Self::About => "about",
        }
    }

    const fn title(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Voice => "Voice",
            Self::Skills => "Skills",
            Self::ModelKeys => "Model & Keys",
            Self::Permissions => "Permissions",
            Self::Privacy => "Privacy & Safety",
            Self::LocalModels => "Local Models",
            Self::Activity => "Activity",
            Self::Mcp => "MCP & Shortcuts",
            Self::About => "About",
        }
    }

    const fn summary(self) -> &'static str {
        match self {
            Self::General => "Startup, shortcuts, updates and memory.",
            Self::Voice => "How Cue hears you and how it answers.",
            Self::Skills => "Saved routines Cue can follow for you.",
            Self::ModelKeys => "The model Cue thinks with and the keys it uses.",
            Self::Permissions => "What macOS lets Cue do, and the browser extension.",
            Self::Privacy => "What Cue can see, and when it asks first.",
            Self::LocalModels => "Run Cue's models on this Mac.",
            Self::Activity => "What Cue has done recently, and what it spent.",
            Self::Mcp => "Let Claude Code, Cursor or Codex drive Cue safely.",
            Self::About => "Version, links, credits and licences.",
        }
    }

    const fn icon(self) -> Icon {
        // 1:1 with Swift `SettingsPage.symbol` (SF Symbols):
        // gearshape.fill, waveform, square.stack.3d.up.fill, key.fill, hand.raised.fill,
        // lock.shield.fill, internaldrive.fill, chart.bar.fill, info.circle.fill.
        match self {
            Self::General => Icon::Gear,
            Self::Voice => Icon::Waveform,
            Self::Skills => Icon::Layers,
            Self::ModelKeys => Icon::Key,
            Self::Permissions => Icon::HandRaised,
            Self::Privacy => Icon::ShieldLock,
            Self::LocalModels => Icon::Drive,
            Self::Activity => Icon::ChartBar,
            Self::Mcp => Icon::Command,
            Self::About => Icon::Info,
        }
    }

    fn matches_search(self, query: &str) -> bool {
        let q = query.trim().to_lowercase();
        q.is_empty()
            || self.title().to_lowercase().contains(&q)
            || self.summary().to_lowercase().contains(&q)
    }
}

fn sidebar_pages() -> Vec<SettingsSidebarPage> {
    SettingsSidebarPage::MAIN
        .into_iter()
        .chain(SettingsSidebarPage::BOTTOM)
        .collect()
}

// ---------------------------------------------------------------------------
// UI-only state (thread-local; we do not touch app_state.rs ownership)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextTarget {
    Search,
    HiddenApp,
    OnboardingCallMe,
    OnboardingLocalModel,
    OnboardingLocalUrl,
    OnboardingLocalKey,
}

pub(crate) struct TextUi {
    focus: Option<gpui::FocusHandle>,
    active: Option<TextTarget>,
    search: String,
    hidden_app: String,
    call_me: String,
    local_url: String,
    local_model: String,
    local_key: String,
}

impl Default for TextUi {
    fn default() -> Self {
        Self {
            focus: None,
            active: None,
            search: String::new(),
            hidden_app: String::new(),
            call_me: String::new(),
            local_url: "http://localhost:11434/v1".to_string(),
            local_model: "qwen2.5-vl:7b".to_string(),
            local_key: String::new(),
        }
    }
}

impl TextUi {
    pub(crate) fn value(&self, target: TextTarget) -> &str {
        match target {
            TextTarget::Search => &self.search,
            TextTarget::HiddenApp => &self.hidden_app,
            TextTarget::OnboardingCallMe => &self.call_me,
            TextTarget::OnboardingLocalModel => &self.local_model,
            TextTarget::OnboardingLocalUrl => &self.local_url,
            TextTarget::OnboardingLocalKey => &self.local_key,
        }
    }

    fn value_mut(&mut self, target: TextTarget) -> &mut String {
        match target {
            TextTarget::Search => &mut self.search,
            TextTarget::HiddenApp => &mut self.hidden_app,
            TextTarget::OnboardingCallMe => &mut self.call_me,
            TextTarget::OnboardingLocalModel => &mut self.local_model,
            TextTarget::OnboardingLocalUrl => &mut self.local_url,
            TextTarget::OnboardingLocalKey => &mut self.local_key,
        }
    }

    pub(crate) fn push_str(&mut self, target: TextTarget, text: &str) {
        let value = self.value_mut(target);
        if value.chars().count() >= 260 {
            return;
        }
        for ch in text.chars().filter(|c| !c.is_control()) {
            value.push(ch);
        }
    }

    pub(crate) fn clear(&mut self, target: TextTarget) {
        self.value_mut(target).clear();
    }
}

thread_local! {
    pub(crate) static TEXT_UI: RefCell<TextUi> = RefCell::new(TextUi::default());
}

pub(crate) fn text_value(target: TextTarget) -> String {
    TEXT_UI.with(|t| t.borrow().value(target).to_string())
}

pub(crate) fn text_is_active(target: TextTarget) -> bool {
    TEXT_UI.with(|t| t.borrow().active == Some(target))
}

/// Drops keyboard focus from any custom text field (no re-render needed).
pub(crate) fn blur_text_targets() {
    TEXT_UI.with(|t| {
        t.borrow_mut().active = None;
    });
}

/// Creates the shared focus handle on first use and moves window focus to it.
pub(crate) fn focus_text_target(
    target: TextTarget,
    window: &mut Window,
    cx: &mut Context<ScribbleApp>,
) {
    TEXT_UI.with(|t| {
        let mut ui = t.borrow_mut();
        if ui.focus.is_none() {
            ui.focus = Some(cx.focus_handle());
        }
        ui.active = Some(target);
        if let Some(handle) = ui.focus.as_ref() {
            window.focus(handle, cx);
        }
    });
    cx.notify();
}

fn handle_text_key_down(event: &KeyDownEvent, window: &mut Window, cx: &mut App) {
    let key = event.keystroke.key.as_str();
    let platform = event.keystroke.modifiers.platform || event.keystroke.modifiers.control;
    let active = TEXT_UI.with(|t| t.borrow().active);
    let Some(target) = active else {
        return;
    };
    let mut changed = false;

    if platform && key.eq_ignore_ascii_case("v") {
        if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) {
            TEXT_UI.with(|t| t.borrow_mut().push_str(target, &text));
            changed = true;
        }
    } else if key == "backspace" {
        changed = TEXT_UI.with(|t| {
            let mut ui = t.borrow_mut();
            ui.value_mut(target).pop().is_some()
        });
    } else if key == "escape" {
        TEXT_UI.with(|t| t.borrow_mut().active = None);
        changed = true;
    } else if key == "enter" {
        if target == TextTarget::HiddenApp {
            let _ = add_hidden_app_from_input();
        }
        TEXT_UI.with(|t| t.borrow_mut().active = None);
        changed = true;
    } else if key == "space" && !platform {
        TEXT_UI.with(|t| t.borrow_mut().push_str(target, " "));
        changed = true;
    } else if !platform && !event.keystroke.modifiers.alt {
        let typed: Option<String> = if let Some(ch) = event.keystroke.key_char.as_deref() {
            if !ch.is_empty() && !ch.chars().all(char::is_control) {
                Some(ch.to_string())
            } else {
                None
            }
        } else {
            let mut chars = key.chars();
            match (chars.next(), chars.next()) {
                (Some(ch), None) if !ch.is_control() => Some(ch.to_string()),
                _ => None,
            }
        };
        if let Some(text) = typed {
            TEXT_UI.with(|t| t.borrow_mut().push_str(target, &text));
            changed = true;
        }
    }

    if changed {
        window.refresh();
    }
}

#[derive(Debug, Clone)]
struct SettingsSnapshot {
    show_advanced_general: bool,
    show_advanced_privacy: bool,
    stealth_on_screen_share: bool,
    remembers_conversation: bool,
    allow_shell_commands: bool,
    background_mode: bool,
    browser_cdp: bool,
    hidden_apps: Vec<String>,
    copied_mcp: bool,
    copied_stdio: bool,
    last_redaction_count: usize,
}

struct SettingsUi {
    /// Page chosen within the `SettingsTab::McpAndShortcuts` group (Permissions / MCP / About).
    bottom_page: SettingsSidebarPage,
    launch_at_login: bool,
    show_advanced_general: bool,
    show_advanced_privacy: bool,
    stealth_on_screen_share: bool,
    remembers_conversation: bool,
    allow_shell_commands: bool,
    background_mode: bool,
    browser_cdp: bool,
    hidden_apps: Vec<String>,
    mcp_copied_until: Option<Instant>,
    stdio_copied_until: Option<Instant>,
    last_redaction_count: usize,
}

impl Default for SettingsUi {
    fn default() -> Self {
        Self {
            bottom_page: SettingsSidebarPage::Permissions,
            launch_at_login: false,
            show_advanced_general: false,
            show_advanced_privacy: false,
            stealth_on_screen_share: false,
            remembers_conversation: true,
            allow_shell_commands: true,
            background_mode: false,
            browser_cdp: false,
            // Swift `AppState.defaultHiddenApps` order.
            hidden_apps: vec![
                "1Password".to_string(),
                "Passwords".to_string(),
                "Keychain Access".to_string(),
                "Bitwarden".to_string(),
                "Signal".to_string(),
            ],
            mcp_copied_until: None,
            stdio_copied_until: None,
            last_redaction_count: 0,
        }
    }
}

impl SettingsUi {
    fn snapshot(&self) -> SettingsSnapshot {
        let now = Instant::now();
        SettingsSnapshot {
            show_advanced_general: self.show_advanced_general,
            show_advanced_privacy: self.show_advanced_privacy,
            stealth_on_screen_share: self.stealth_on_screen_share,
            remembers_conversation: self.remembers_conversation,
            allow_shell_commands: self.allow_shell_commands,
            background_mode: self.background_mode,
            browser_cdp: self.browser_cdp,
            hidden_apps: self.hidden_apps.clone(),
            copied_mcp: self.mcp_copied_until.is_some_and(|t| now < t),
            copied_stdio: self.stdio_copied_until.is_some_and(|t| now < t),
            last_redaction_count: self.last_redaction_count,
        }
    }
}

thread_local! {
    static SETTINGS_UI: RefCell<SettingsUi> = RefCell::new(SettingsUi::default());
}

pub(crate) fn launch_at_login_enabled() -> bool {
    SETTINGS_UI.with(|s| s.borrow().launch_at_login)
}

pub(crate) fn set_launch_at_login(enabled: bool) {
    SETTINGS_UI.with(|s| s.borrow_mut().launch_at_login = enabled);
}

fn add_hidden_app_from_input() -> bool {
    let name = TEXT_UI.with(|t| {
        let mut ui = t.borrow_mut();
        let name = ui.hidden_app.trim().to_string();
        if !name.is_empty() {
            ui.hidden_app.clear();
        }
        name
    });
    if name.is_empty() {
        return false;
    }
    SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        if !ui.hidden_apps.iter().any(|x| x.eq_ignore_ascii_case(&name)) {
            ui.hidden_apps.push(name);
        }
    });
    true
}

fn copy_feedback(text: &str, which: CopyWhich, cx: &mut Context<ScribbleApp>) {
    cx.write_to_clipboard(ClipboardItem::new_string(text.to_string()));
    let until = Instant::now() + Duration::from_millis(1800);
    SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        match which {
            CopyWhich::McpConfig => ui.mcp_copied_until = Some(until),
            CopyWhich::Stdio => ui.stdio_copied_until = Some(until),
        }
    });
    cx.spawn(async move |this, cx| {
        cx.background_executor()
            .timer(Duration::from_millis(1850))
            .await;
        let _ = this.update(cx, |_, cx| {
            SETTINGS_UI.with(|s| {
                let mut ui = s.borrow_mut();
                let now = Instant::now();
                if ui.mcp_copied_until.is_some_and(|t| now >= t) {
                    ui.mcp_copied_until = None;
                }
                if ui.stdio_copied_until.is_some_and(|t| now >= t) {
                    ui.stdio_copied_until = None;
                }
            });
            cx.notify();
        });
    })
    .detach();
}

#[derive(Clone, Copy)]
enum CopyWhich {
    McpConfig,
    Stdio,
}

// ---------------------------------------------------------------------------
// Live macOS permissions (graceful fallback to app-state flags off macOS)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct PermissionSnapshot {
    pub(crate) accessibility: bool,
    pub(crate) screen_recording: bool,
    pub(crate) microphone: bool,
    pub(crate) microphone_denied: bool,
    pub(crate) input_monitoring: bool,
}

#[cfg(target_os = "macos")]
mod mac_permissions {
    use std::ffi::{c_char, c_void};

    type Id = *mut c_void;

    #[link(name = "objc", kind = "dylib")]
    unsafe extern "C" {
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
        fn objc_getClass(name: *const c_char) -> Id;
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn AXIsProcessTrusted() -> bool;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGPreflightScreenCaptureAccess() -> bool;
    }

    #[link(name = "AVFoundation", kind = "framework")]
    unsafe extern "C" {
        static AVMediaTypeAudio: Id;
    }

    pub fn accessibility_granted() -> bool {
        unsafe { AXIsProcessTrusted() }
    }

    pub fn screen_recording_granted() -> bool {
        unsafe { CGPreflightScreenCaptureAccess() }
    }

    /// `AVAuthorizationStatus`: 0 not determined, 1 restricted, 2 denied, 3 authorized.
    pub fn microphone_status() -> i64 {
        unsafe {
            let cls = objc_getClass(c"AVCaptureDevice".as_ptr());
            if cls.is_null() {
                return 0;
            }
            let sel = sel_registerName(c"authorizationStatusForMediaType:".as_ptr());
            let send: unsafe extern "C" fn(Id, *mut c_void, Id) -> i64 =
                std::mem::transmute(objc_msgSend as *const ());
            send(cls, sel, AVMediaTypeAudio)
        }
    }
}

pub(crate) fn permission_snapshot(state: &CueAppState) -> PermissionSnapshot {
    #[cfg(target_os = "macos")]
    {
        let mic = mac_permissions::microphone_status();
        PermissionSnapshot {
            accessibility: mac_permissions::accessibility_granted(),
            screen_recording: mac_permissions::screen_recording_granted(),
            microphone: mic == 3,
            microphone_denied: mic == 1 || mic == 2,
            input_monitoring: state.hotkey_status.is_active(),
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        PermissionSnapshot {
            accessibility: state.perm_accessibility,
            screen_recording: state.perm_screen_recording,
            microphone: state.perm_microphone,
            microphone_denied: false,
            input_monitoring: state.hotkey_status.is_active(),
        }
    }
}

fn permission_action_title(granted: bool) -> &'static str {
    if granted { "Allowed" } else { "Allow…" }
}

fn microphone_action_title(granted: bool, denied: bool) -> &'static str {
    if granted {
        "Allowed"
    } else if denied {
        "Open Settings…"
    } else {
        "Allow…"
    }
}

// ---------------------------------------------------------------------------
// Shared Scribble UI kit (also used by onboarding.rs)
// ---------------------------------------------------------------------------

/// Monochrome vector icons painted with `PathBuilder` in a 24×24 design grid, so
/// every tile, row icon and tip glyph is crisp ink with no emoji or SF Symbol dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Icon {
    Gear,
    Waveform,
    Hand,
    HandRaised,
    Layers,
    Key,
    Shield,
    ShieldLock,
    Drive,
    ChartBar,
    Command,
    Info,
    Mic,
    Screen,
    Keyboard,
    Globe,
    Lock,
    Stop,
    Play,
    Refresh,
    External,
    Check,
    X,
    Search,
    Repeat,
    ChevronDown,
    ChevronRight,
}

pub(crate) fn icon(kind: Icon, size: f32, color: Hsla) -> Div {
    div().flex_shrink_0().w(px(size)).h(px(size)).child(
        canvas(
            |_, _, _| {},
            move |bounds, _, window, _| paint_icon(kind, bounds, color, window),
        )
        .w(px(size))
        .h(px(size)),
    )
}

fn push_circle(
    b: &mut PathBuilder,
    cx: f32,
    cy: f32,
    r: f32,
    map: &dyn Fn(f32, f32) -> Point<Pixels>,
) {
    const K: f32 = 0.552_284_8;
    b.move_to(map(cx + r, cy));
    b.cubic_bezier_to(
        map(cx, cy + r),
        map(cx + r, cy + r * K),
        map(cx + r * K, cy + r),
    );
    b.cubic_bezier_to(
        map(cx - r, cy),
        map(cx - r * K, cy + r),
        map(cx - r, cy + r * K),
    );
    b.cubic_bezier_to(
        map(cx, cy - r),
        map(cx - r, cy - r * K),
        map(cx - r * K, cy - r),
    );
    b.cubic_bezier_to(
        map(cx + r, cy),
        map(cx + r * K, cy - r),
        map(cx + r, cy - r * K),
    );
    b.close();
}

#[allow(clippy::too_many_arguments)]
fn push_round_rect(
    b: &mut PathBuilder,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    map: &dyn Fn(f32, f32) -> Point<Pixels>,
) {
    let r = radius.min((x1 - x0).min(y1 - y0) * 0.5);
    b.move_to(map(x0 + r, y0));
    b.line_to(map(x1 - r, y0));
    b.curve_to(map(x1, y0 + r), map(x1, y0));
    b.line_to(map(x1, y1 - r));
    b.curve_to(map(x1 - r, y1), map(x1, y1));
    b.line_to(map(x0 + r, y1));
    b.curve_to(map(x0, y1 - r), map(x0, y1));
    b.line_to(map(x0, y0 + r));
    b.curve_to(map(x0 + r, y0), map(x0, y0));
    b.close();
}

fn push_poly(b: &mut PathBuilder, pts: &[(f32, f32)], map: &dyn Fn(f32, f32) -> Point<Pixels>) {
    if let Some((first, rest)) = pts.split_first() {
        b.move_to(map(first.0, first.1));
        for p in rest {
            b.line_to(map(p.0, p.1));
        }
    }
}

fn push_arc(
    b: &mut PathBuilder,
    cx: f32,
    cy: f32,
    r: f32,
    start_deg: f32,
    end_deg: f32,
    map: &dyn Fn(f32, f32) -> Point<Pixels>,
) {
    let steps = 16usize;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let angle = (start_deg + (end_deg - start_deg) * t).to_radians();
        let px_ = cx + angle.cos() * r;
        let py_ = cy + angle.sin() * r;
        if i == 0 {
            b.move_to(map(px_, py_));
        } else {
            b.line_to(map(px_, py_));
        }
    }
}

fn icon_paint(
    bounds: Bounds<Pixels>,
    color: Hsla,
    stroke_w: Option<f32>,
    window: &mut Window,
    f: impl FnOnce(&mut PathBuilder, &dyn Fn(f32, f32) -> Point<Pixels>),
) {
    let s = f32::from(bounds.size.width.min(bounds.size.height)) / 24.0;
    if s <= 0.0 {
        return;
    }
    let map = move |x: f32, y: f32| bounds.origin + point(px(x * s), px(y * s));
    let style = match stroke_w {
        Some(w) => PathStyle::Stroke(StrokeOptions {
            line_width: w * s,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            miter_limit: 4.0,
        }),
        None => PathStyle::Fill(FillOptions::default()),
    };
    let mut b = PathBuilder::fill().with_style(style);
    f(&mut b, &map);
    if let Ok(path) = b.build() {
        window.paint_path(path, color);
    }
}

fn paint_icon(kind: Icon, bounds: Bounds<Pixels>, color: Hsla, window: &mut Window) {
    match kind {
        Icon::Gear => {
            // `gearshape.fill`: solid marker gear with a clean circular pinhole (not a thin
            // starburst): filled 8-tooth silhouette over a thick hub ring.
            icon_paint(bounds, color, None, window, |b, m| {
                for i in 0..8 {
                    let a = i as f32 * std::f32::consts::FRAC_PI_4;
                    let (s0, s1) = (a - 0.27, a + 0.27);
                    let (t0, t1) = (a - 0.17, a + 0.17);
                    push_poly(
                        b,
                        &[
                            (12.0 + s0.cos() * 6.0, 12.0 + s0.sin() * 6.0),
                            (12.0 + t0.cos() * 10.2, 12.0 + t0.sin() * 10.2),
                            (12.0 + t1.cos() * 10.2, 12.0 + t1.sin() * 10.2),
                            (12.0 + s1.cos() * 6.0, 12.0 + s1.sin() * 6.0),
                        ],
                        m,
                    );
                    b.close();
                }
            });
            icon_paint(bounds, color, Some(4.6), window, |b, m| {
                push_circle(b, 12.0, 12.0, 5.2, m);
            });
        }
        Icon::Waveform => {
            icon_paint(bounds, color, Some(2.2), window, |b, m| {
                push_poly(b, &[(4.0, 10.0), (4.0, 14.0)], m);
                push_poly(b, &[(8.0, 6.6), (8.0, 17.4)], m);
                push_poly(b, &[(12.0, 3.6), (12.0, 20.4)], m);
                push_poly(b, &[(16.0, 7.4), (16.0, 16.6)], m);
                push_poly(b, &[(20.0, 10.0), (20.0, 14.0)], m);
            });
        }
        Icon::Hand => {
            icon_paint(bounds, color, None, window, |b, m| {
                push_poly(
                    b,
                    &[
                        (7.0, 3.0),
                        (7.0, 18.6),
                        (10.9, 14.8),
                        (13.9, 21.2),
                        (16.7, 19.8),
                        (13.7, 13.6),
                        (18.8, 13.6),
                    ],
                    m,
                );
                b.close();
            });
        }
        Icon::HandRaised => {
            // `hand.raised.fill`: raised palm with four fingers and an angled thumb.
            icon_paint(bounds, color, None, window, |b, m| {
                push_round_rect(b, 6.5, 12.4, 17.5, 21.0, 2.6, m);
                push_round_rect(b, 6.8, 4.6, 9.0, 13.6, 1.1, m);
                push_round_rect(b, 9.5, 2.7, 11.7, 13.4, 1.1, m);
                push_round_rect(b, 12.2, 3.2, 14.4, 13.4, 1.1, m);
                push_round_rect(b, 14.9, 4.9, 17.1, 13.6, 1.1, m);
            });
            icon_paint(bounds, color, Some(2.9), window, |b, m| {
                push_poly(b, &[(7.0, 16.4), (3.8, 12.8)], m);
            });
        }
        Icon::Layers => {
            // `square.stack.3d.up.fill`: filled top layer over two stacked chevrons.
            icon_paint(bounds, color, None, window, |b, m| {
                push_poly(b, &[(12.0, 2.8), (21.0, 7.6), (12.0, 12.4), (3.0, 7.6)], m);
                b.close();
            });
            icon_paint(bounds, color, Some(2.2), window, |b, m| {
                push_poly(b, &[(3.2, 12.2), (12.0, 17.0), (20.8, 12.2)], m);
                push_poly(b, &[(3.2, 16.2), (12.0, 21.0), (20.8, 16.2)], m);
            });
        }
        Icon::Key => {
            // `key.fill`: round bow, diagonal shaft and two bit teeth.
            icon_paint(bounds, color, Some(2.8), window, |b, m| {
                push_circle(b, 7.4, 7.4, 4.0, m);
                push_poly(b, &[(10.3, 10.3), (20.2, 20.2)], m);
                push_poly(b, &[(16.0, 16.0), (13.9, 18.1)], m);
                push_poly(b, &[(18.2, 18.2), (16.5, 19.9)], m);
            });
        }
        Icon::Shield => {
            icon_paint(bounds, color, Some(1.9), window, |b, m| {
                b.move_to(m(12.0, 3.2));
                b.line_to(m(19.0, 6.0));
                b.line_to(m(19.0, 11.6));
                b.cubic_bezier_to(m(12.0, 20.8), m(19.0, 15.4), m(16.4, 18.8));
                b.cubic_bezier_to(m(5.0, 11.6), m(7.6, 18.8), m(5.0, 15.4));
                b.line_to(m(5.0, 6.0));
                b.close();
                push_poly(b, &[(8.6, 11.8), (11.2, 14.4), (15.6, 9.4)], m);
            });
        }
        Icon::ShieldLock => {
            // `lock.shield.fill`: shield silhouette holding a padlock.
            icon_paint(bounds, color, Some(2.0), window, |b, m| {
                b.move_to(m(12.0, 2.9));
                b.line_to(m(19.4, 5.9));
                b.line_to(m(19.4, 11.7));
                b.cubic_bezier_to(m(12.0, 21.2), m(19.4, 15.7), m(16.6, 19.2));
                b.cubic_bezier_to(m(4.6, 11.7), m(7.4, 19.2), m(4.6, 15.7));
                b.line_to(m(4.6, 5.9));
                b.close();
            });
            icon_paint(bounds, color, Some(1.8), window, |b, m| {
                push_round_rect(b, 8.6, 10.6, 15.4, 16.4, 1.5, m);
                b.move_to(m(9.8, 10.6));
                b.line_to(m(9.8, 9.4));
                b.cubic_bezier_to(m(12.0, 7.4), m(9.8, 8.1), m(10.8, 7.4));
                b.cubic_bezier_to(m(14.2, 9.4), m(13.2, 7.4), m(14.2, 8.1));
                b.line_to(m(14.2, 10.6));
            });
        }
        Icon::Drive => {
            // `internaldrive.fill`: wide local drive housing with slot and LED.
            icon_paint(bounds, color, Some(2.2), window, |b, m| {
                push_round_rect(b, 3.2, 5.0, 20.8, 19.0, 3.0, m);
                push_poly(b, &[(6.8, 13.4), (17.2, 13.4)], m);
                push_poly(b, &[(6.8, 16.0), (11.6, 16.0)], m);
            });
            icon_paint(bounds, color, None, window, |b, m| {
                push_circle(b, 16.4, 16.0, 1.05, m);
            });
        }
        Icon::ChartBar => {
            // `chart.bar.fill`: three rounded vertical bars of increasing height.
            icon_paint(bounds, color, None, window, |b, m| {
                push_round_rect(b, 3.6, 12.4, 8.0, 20.2, 1.0, m);
                push_round_rect(b, 9.8, 7.4, 14.2, 20.2, 1.0, m);
                push_round_rect(b, 16.0, 3.2, 20.4, 20.2, 1.0, m);
            });
        }
        Icon::Command => {
            icon_paint(bounds, color, Some(1.8), window, |b, m| {
                push_round_rect(b, 9.0, 9.0, 15.0, 15.0, 0.4, m);
                push_circle(b, 6.7, 6.7, 2.5, m);
                push_circle(b, 17.3, 6.7, 2.5, m);
                push_circle(b, 6.7, 17.3, 2.5, m);
                push_circle(b, 17.3, 17.3, 2.5, m);
            });
        }
        Icon::Info => {
            icon_paint(bounds, color, Some(1.9), window, |b, m| {
                push_circle(b, 12.0, 12.0, 8.8, m);
                push_poly(b, &[(12.0, 11.2), (12.0, 16.8)], m);
            });
            icon_paint(bounds, color, None, window, |b, m| {
                push_circle(b, 12.0, 8.0, 1.25, m);
            });
        }
        Icon::Mic => {
            icon_paint(bounds, color, Some(1.9), window, |b, m| {
                push_round_rect(b, 9.0, 3.2, 15.0, 13.6, 3.0, m);
                b.move_to(m(5.8, 11.2));
                b.cubic_bezier_to(m(12.0, 18.0), m(5.8, 15.4), m(8.6, 18.0));
                b.cubic_bezier_to(m(18.2, 11.2), m(15.4, 18.0), m(18.2, 15.4));
                push_poly(b, &[(12.0, 18.0), (12.0, 21.0)], m);
                push_poly(b, &[(8.4, 21.0), (15.6, 21.0)], m);
            });
        }
        Icon::Screen => {
            icon_paint(bounds, color, Some(1.9), window, |b, m| {
                push_round_rect(b, 3.0, 4.8, 21.0, 16.8, 2.2, m);
                push_poly(b, &[(3.0, 8.6), (21.0, 8.6)], m);
                push_poly(b, &[(9.0, 20.2), (15.0, 20.2)], m);
            });
        }
        Icon::Keyboard => {
            icon_paint(bounds, color, Some(1.9), window, |b, m| {
                push_round_rect(b, 2.6, 6.2, 21.4, 17.8, 2.6, m);
                push_poly(b, &[(6.6, 10.2), (7.8, 10.2)], m);
                push_poly(b, &[(11.4, 10.2), (12.6, 10.2)], m);
                push_poly(b, &[(16.2, 10.2), (17.4, 10.2)], m);
                push_poly(b, &[(8.0, 13.8), (16.0, 13.8)], m);
            });
        }
        Icon::Globe => {
            icon_paint(bounds, color, Some(1.8), window, |b, m| {
                push_circle(b, 12.0, 12.0, 8.6, m);
                b.move_to(m(12.0, 3.4));
                b.cubic_bezier_to(m(12.0, 20.6), m(8.0, 7.0), m(8.0, 17.0));
                b.cubic_bezier_to(m(12.0, 3.4), m(16.0, 17.0), m(16.0, 7.0));
                push_poly(b, &[(3.6, 12.0), (20.4, 12.0)], m);
                push_poly(b, &[(4.8, 8.4), (19.2, 8.4)], m);
                push_poly(b, &[(4.8, 15.6), (19.2, 15.6)], m);
            });
        }
        Icon::Lock => {
            icon_paint(bounds, color, Some(1.9), window, |b, m| {
                push_round_rect(b, 5.4, 10.8, 18.6, 20.6, 2.6, m);
                b.move_to(m(8.2, 10.8));
                b.line_to(m(8.2, 8.0));
                b.cubic_bezier_to(m(12.0, 4.6), m(8.2, 6.2), m(10.0, 4.6));
                b.cubic_bezier_to(m(15.8, 8.0), m(14.0, 4.6), m(15.8, 6.2));
                b.line_to(m(15.8, 10.8));
                push_poly(b, &[(12.0, 14.6), (12.0, 17.6)], m);
            });
            icon_paint(bounds, color, None, window, |b, m| {
                push_circle(b, 12.0, 14.2, 1.25, m);
            });
        }
        Icon::Stop => {
            icon_paint(bounds, color, None, window, |b, m| {
                push_round_rect(b, 6.2, 6.2, 17.8, 17.8, 2.4, m);
            });
        }
        Icon::Play => {
            icon_paint(bounds, color, None, window, |b, m| {
                push_poly(b, &[(8.0, 5.2), (19.0, 12.0), (8.0, 18.8)], m);
                b.close();
            });
        }
        Icon::Refresh => {
            icon_paint(bounds, color, Some(2.0), window, |b, m| {
                push_arc(b, 12.0, 12.0, 7.6, -55.0, 235.0, m);
                push_poly(b, &[(11.6, 2.8), (14.9, 4.5), (12.4, 7.6)], m);
            });
        }
        Icon::External => {
            icon_paint(bounds, color, Some(1.9), window, |b, m| {
                push_poly(b, &[(12.0, 4.6), (19.4, 4.6), (19.4, 12.0)], m);
                push_poly(b, &[(19.4, 4.6), (10.0, 14.0)], m);
                push_poly(b, &[(4.8, 10.0), (4.8, 19.2), (14.0, 19.2)], m);
            });
        }
        Icon::Check => {
            icon_paint(bounds, color, Some(2.3), window, |b, m| {
                push_poly(b, &[(5.0, 12.6), (10.0, 17.6), (19.0, 7.6)], m);
            });
        }
        Icon::X => {
            icon_paint(bounds, color, Some(2.0), window, |b, m| {
                push_poly(b, &[(6.0, 6.0), (18.0, 18.0)], m);
                push_poly(b, &[(18.0, 6.0), (6.0, 18.0)], m);
            });
        }
        Icon::Search => {
            icon_paint(bounds, color, Some(1.9), window, |b, m| {
                push_circle(b, 10.6, 10.6, 6.2, m);
                push_poly(b, &[(15.2, 15.2), (20.0, 20.0)], m);
            });
        }
        Icon::Repeat => {
            icon_paint(bounds, color, Some(1.9), window, |b, m| {
                push_poly(b, &[(4.8, 10.4), (4.8, 8.6), (6.6, 6.8), (15.8, 6.8)], m);
                push_poly(b, &[(13.4, 4.4), (15.8, 6.8), (13.4, 9.2)], m);
                push_poly(
                    b,
                    &[(19.2, 13.6), (19.2, 15.4), (17.4, 17.2), (8.2, 17.2)],
                    m,
                );
                push_poly(b, &[(10.6, 14.8), (8.2, 17.2), (10.6, 19.6)], m);
            });
        }
        Icon::ChevronDown => {
            icon_paint(bounds, color, Some(2.2), window, |b, m| {
                push_poly(b, &[(5.2, 9.2), (12.0, 16.0), (18.8, 9.2)], m);
            });
        }
        Icon::ChevronRight => {
            icon_paint(bounds, color, Some(2.2), window, |b, m| {
                push_poly(b, &[(9.2, 5.2), (16.0, 12.0), (9.2, 18.8)], m);
            });
        }
    }
}

/// 18 pt dot grid, 1.6 pt dots at `(9, 9)` then every 18 pt, filled with `paper`.
///
/// GPUI bounds and `px(...)` are already in logical points on Retina displays, so spacing,
/// diameter and origin are used unscaled (matching Swift `CueDotGridBackground`).
pub(crate) fn dot_grid(palette: ScribblePalette) -> Div {
    let color = palette.dots;
    div().absolute().top_0().left_0().w_full().h_full().child(
        canvas(
            |_, _, _| {},
            move |bounds, _, window, _| {
                let w = f32::from(bounds.size.width);
                let h = f32::from(bounds.size.height);
                if w <= 0.0 || h <= 0.0 {
                    return;
                }
                let spacing = ScribbleMetrics::DOT_SPACING;
                let radius = ScribbleMetrics::DOT_SIZE * 0.5;
                let map = |x: f32, y: f32| bounds.origin + point(px(x), px(y));
                let mut b = PathBuilder::fill();
                let mut y = spacing * 0.5;
                while y < h {
                    let mut x = spacing * 0.5;
                    while x < w {
                        push_circle(&mut b, x, y, radius, &map);
                        x += spacing;
                    }
                    y += spacing;
                }
                if let Ok(path) = b.build() {
                    window.paint_path(path, color);
                }
            },
        )
        .size_full(),
    )
}

/// New York–style serif display heading (`CueTheme.titleFont`).
pub(crate) fn serif_title(text: impl Into<SharedString>, size: f32, color: Hsla) -> Div {
    div()
        .flex_shrink_0()
        .font_family("Georgia")
        .italic()
        .font_weight(FontWeight::BOLD)
        .text_size(px(size))
        .line_height(px(size * 1.18))
        .text_color(color)
        .child(text.into())
}

/// `CueTitleUnderline`: a wobbly 2.6 pt cursor-red marker stroke (`step 8`, wobble 0.75).
pub(crate) fn title_underline(
    palette: ScribblePalette,
    width: f32,
    height: f32,
    seed_key: &str,
) -> Div {
    let seed = scribble_seed(seed_key);
    let color = palette.vermilion;
    let w = width.max(6.0);
    let h = height.max(2.0);
    let line_w = ScribbleMetrics::MARKER.min(h).max(1.6);
    div().flex_shrink_0().w(px(w)).h(px(h)).child(
        canvas(
            |_, _, _| {},
            move |bounds, _, window, _| {
                let bw = f32::from(bounds.size.width);
                let bh = f32::from(bounds.size.height);
                if bw <= 1.0 || bh <= 0.5 {
                    return;
                }
                let scale = bw / w;
                let y = bh * 0.5;
                let inset = line_w * scale * 0.5;
                let pts = scribble_pen::line_points(
                    (inset, y),
                    (bw - inset, y),
                    0.75 * scale,
                    seed,
                    8.0 * scale,
                );
                let mut b = PathBuilder::fill().with_style(PathStyle::Stroke(StrokeOptions {
                    line_width: line_w * scale,
                    line_cap: LineCap::Round,
                    line_join: LineJoin::Round,
                    miter_limit: 4.0,
                }));
                if let Some((first, rest)) = pts.split_first() {
                    b.move_to(bounds.origin + point(px(first.0), px(first.1)));
                    for p in rest {
                        b.line_to(bounds.origin + point(px(p.0), px(p.1)));
                    }
                }
                if let Ok(path) = b.build() {
                    window.paint_path(path, color);
                }
            },
        )
        .w(px(w))
        .h(px(h)),
    )
}

/// Builds a deterministic wobbly rounded-rect stroke path (`CueScribblePen.roundedRect`,
/// anchored), matching `confirm_card.rs`'s shared Scribble surface pen.
fn add_wobbly_edge(
    b: &mut PathBuilder,
    origin: Point<Pixels>,
    from: (f32, f32),
    to: (f32, f32),
    wobble: f32,
    seed: u64,
) {
    let (ax, ay) = from;
    let (bx, by) = to;
    let (dx, dy) = (bx - ax, by - ay);
    let length = dx.hypot(dy);
    if length <= 0.5 || wobble <= 0.001 {
        b.line_to(origin + point(px(bx), px(by)));
        return;
    }
    let (nx, ny) = (-dy / length, dx / length);
    let count = ((length / 16.0).ceil() as usize).max(2);
    for i in 1..=count {
        let t = i as f32 / count as f32;
        let dist = t * length;
        let taper = (t * std::f32::consts::PI).sin();
        let off = scribble_pen::noise(dist / 22.0, seed) * wobble * taper;
        b.line_to(origin + point(px(ax + dx * t + nx * off), px(ay + dy * t + ny * off)));
    }
}

#[allow(clippy::too_many_arguments)]
fn build_wobbly_stroke(
    origin: Point<Pixels>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    wobble: f32,
    seed: u64,
    stroke_width: f32,
) -> Option<gpui::Path> {
    if w <= 0.5 || h <= 0.5 {
        return None;
    }
    let r = radius.clamp(0.0, w.min(h) * 0.5);
    let (x0, y0, x1, y1) = (x, y, x + w, y + h);
    let abs = |px_: f32, py: f32| origin + point(px(px_), px(py));
    let mut b = PathBuilder::fill().with_style(PathStyle::Stroke(StrokeOptions {
        line_width: stroke_width.max(0.05),
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        miter_limit: 4.0,
    }));
    b.move_to(abs(x0 + r, y0));
    add_wobbly_edge(
        &mut b,
        origin,
        (x0 + r, y0),
        (x1 - r, y0),
        wobble,
        seed.wrapping_add(1),
    );
    if r > 0.01 {
        b.curve_to(abs(x1, y0 + r), abs(x1, y0));
    }
    add_wobbly_edge(
        &mut b,
        origin,
        (x1, y0 + r),
        (x1, y1 - r),
        wobble,
        seed.wrapping_add(2),
    );
    if r > 0.01 {
        b.curve_to(abs(x1 - r, y1), abs(x1, y1));
    }
    add_wobbly_edge(
        &mut b,
        origin,
        (x1 - r, y1),
        (x0 + r, y1),
        wobble,
        seed.wrapping_add(3),
    );
    if r > 0.01 {
        b.curve_to(abs(x0, y1 - r), abs(x0, y1));
    }
    add_wobbly_edge(
        &mut b,
        origin,
        (x0, y1 - r),
        (x0, y0 + r),
        wobble,
        seed.wrapping_add(4),
    );
    if r > 0.01 {
        b.curve_to(abs(x0 + r, y0), abs(x0, y0));
    }
    b.close();
    b.build().ok()
}

/// Full-bleed wobbly marker outline covering a Scribble face (excludes the trailing / bottom
/// hard-shadow margin, exactly like Swift `CueScribbleCard` / `CueScribbleButtonStyle`).
fn wobbly_outline_layer(
    seed: u64,
    radius: f32,
    shadow: f32,
    wobble: f32,
    line: f32,
    color: Hsla,
) -> Div {
    div().absolute().inset_0().child(
        canvas(
            |_, _, _| {},
            move |bounds, _, window, _| {
                let tw = f32::from(bounds.size.width);
                let th = f32::from(bounds.size.height);
                let w = (tw - shadow).max(0.0);
                let h = (th - shadow).max(0.0);
                if let Some(path) =
                    build_wobbly_stroke(bounds.origin, 0.0, 0.0, w, h, radius, wobble, seed, line)
                {
                    window.paint_path(path, color);
                }
            },
        )
        .size_full(),
    )
}

/// Hand-drawn, slightly overshooting cursor-red selection loop (`CueScribblePen.loop`).
fn marker_loop_canvas(seed: u64, color: Hsla, line_width: f32, expand: f32) -> Div {
    div()
        .absolute()
        .top(px(-expand))
        .left(px(-expand))
        .right(px(-expand))
        .bottom(px(-expand))
        .child(
            canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    let w = f32::from(bounds.size.width);
                    let h = f32::from(bounds.size.height);
                    if w <= 1.0 || h <= 1.0 {
                        return;
                    }
                    let pts = scribble_pen::loop_points((0.0, 0.0, w, h), 0.9, seed);
                    let mut b = PathBuilder::fill().with_style(PathStyle::Stroke(StrokeOptions {
                        line_width,
                        line_cap: LineCap::Round,
                        line_join: LineJoin::Round,
                        miter_limit: 4.0,
                    }));
                    if let Some((first, rest)) = pts.split_first() {
                        b.move_to(bounds.origin + point(px(first.0), px(first.1)));
                        for p in rest {
                            b.line_to(bounds.origin + point(px(p.0), px(p.1)));
                        }
                    }
                    if let Ok(path) = b.build() {
                        window.paint_path(path, color);
                    }
                },
            )
            .size_full(),
        )
}

/// `CueScribbleCard`: `card` fill, anchored wobbly `ink` marker outline, hard 50%
/// checkerboard offset shadow (zero blur) and the card body rendered inside the face.
pub(crate) fn scribble_card(
    palette: ScribblePalette,
    radius: f32,
    shadow: f32,
    line: f32,
    padding: f32,
    seed_key: &str,
    body: Div,
) -> Div {
    let seed = scribble_seed(seed_key);
    let mut outer = div().relative().flex().flex_col().flex_shrink_0().w_full();
    if shadow > 0.0 {
        outer = outer.child(checker_shadow_canvas(radius, shadow, palette.ink));
    }
    let mut face = div()
        .flex()
        .flex_col()
        .p(px(padding))
        .rounded(px(radius))
        .bg(palette.card)
        .child(body);
    if shadow > 0.0 {
        face = face.mr(px(shadow)).mb(px(shadow));
    }
    outer = outer.child(face).child(wobbly_outline_layer(
        seed,
        radius,
        shadow,
        ScribbleMetrics::CARD_WOBBLE,
        line,
        palette.ink,
    ));
    outer
}

pub(crate) fn icon_tile(kind: Icon, size: f32, tint: Hsla, palette: ScribblePalette) -> Div {
    div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .w(px(size))
        .h(px(size))
        .rounded(px(size * 0.27))
        .bg(palette.paper)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(if tint == palette.ink {
            palette.ink
        } else {
            tint
        })
        .child(icon(kind, size * 0.52, tint))
}

/// `SettingsRowIcon`: 28×28 rounded-7 tile filled with `tint @ 0.13`, 13 pt glyph.
fn row_icon(kind: Icon, size: f32, tint: Hsla) -> Div {
    div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .w(px(size))
        .h(px(size))
        .rounded(px(size * 0.25))
        .bg(tint.opacity(0.13))
        .child(icon(kind, size * 0.5, tint))
}

/// `SettingsStatusBadge`: mono 10.5 semibold, `paper` fill, rounded 6, 1.1 pt tint stroke.
pub(crate) fn status_badge(
    text: impl Into<SharedString>,
    leading: Option<Icon>,
    tint: Hsla,
    palette: ScribblePalette,
) -> Div {
    let mut badge = div()
        .flex_shrink_0()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(4.0))
        .px(px(8.0))
        .py(px(3.0))
        .rounded(px(6.0))
        .bg(palette.paper)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(tint)
        .text_size(px(10.5))
        .font_family("Menlo")
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(tint);
    if let Some(kind) = leading {
        badge = badge.child(icon(kind, 10.0, tint));
    }
    badge.child(text.into())
}

/// `CueScribbleToggleStyle`: a 16×16 wobbly checkbox inside a 24×24 hit target. When checked
/// it carries the signature hard 50% checkerboard offset shadow (`+2 pt`) like Swift.
pub(crate) fn toggle_box(
    id: impl Into<SharedString>,
    on: bool,
    palette: ScribblePalette,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let id: SharedString = id.into();
    let seed = scribble_seed(&id);
    let shadow = if on {
        ScribbleMetrics::TOGGLE_SHADOW_OFFSET
    } else {
        0.0
    };
    let line = if on {
        ScribbleMetrics::LINE
    } else {
        ScribbleMetrics::HAIRLINE
    };
    let radius = ScribbleMetrics::TOGGLE_CORNER_RADIUS;
    let size = 16.0 + shadow;
    let mut surface = div().relative().flex().flex_col().w(px(size)).h(px(size));
    if on {
        surface = surface.child(checker_shadow_canvas(radius, shadow, palette.ink));
    }
    let face = div()
        .flex()
        .items_center()
        .justify_center()
        .w(px(16.0))
        .h(px(16.0))
        .rounded(px(radius))
        .bg(if on { palette.ink } else { palette.paper })
        .when(on, |d| d.child(icon(Icon::Check, 12.0, palette.on_ink)))
        .when(on, |d| d.mr(px(shadow)).mb(px(shadow)));
    surface = surface.child(face).child(wobbly_outline_layer(
        seed,
        radius,
        shadow,
        ScribbleMetrics::TOGGLE_WOBBLE,
        line,
        palette.ink,
    ));
    div()
        .id(id)
        .cursor_pointer()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .w(px(24.0))
        .h(px(24.0))
        .on_click(on_click)
        .child(surface)
}

/// `CueScribbleButtonStyle` (primary = ink fill / onInk, secondary = card fill / ink),
/// regular (13 pt, 16×8, radius 12, shadow +4) or compact (12 pt, 12×6, radius 10, shadow +3),
/// with a hand-drawn wobbly marker outline, hard 50% checkerboard offset shadow, and an
/// optional overshooting cursor-red selection loop (`circled`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn scribble_button(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    palette: ScribblePalette,
    primary: bool,
    compact: bool,
    circled: bool,
    disabled: bool,
    full_width: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Div {
    let id: SharedString = id.into();
    let seed = scribble_seed(&id);
    let radius = if compact {
        ScribbleMetrics::COMPACT_CORNER_RADIUS
    } else {
        ScribbleMetrics::CORNER_RADIUS
    };
    let shadow = if compact {
        ScribbleMetrics::COMPACT_SHADOW_OFFSET
    } else {
        ScribbleMetrics::SHADOW_OFFSET
    };
    let label_div = div()
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px(6.0))
        .px(px(if compact { 12.0 } else { 16.0 }))
        .py(px(if compact { 6.0 } else { 8.0 }))
        .when(full_width, |d| d.w_full())
        .text_size(px(if compact { 12.0 } else { 13.0 }))
        .font_weight(if primary {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .text_color(if primary { palette.on_ink } else { palette.ink })
        .child(label.into());
    let mut face = div()
        .relative()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .rounded(px(radius))
        .bg(if primary { palette.ink } else { palette.card })
        .child(label_div)
        .mr(px(shadow))
        .mb(px(shadow));
    if circled {
        face = face.child(marker_loop_canvas(
            seed.wrapping_add(77),
            palette.vermilion,
            ScribbleMetrics::MARKER,
            4.5,
        ));
    }
    let mut outer = div().id(id).relative().flex().flex_col().flex_shrink_0();
    if full_width {
        outer = outer.w_full();
    }
    outer = outer
        .child(checker_shadow_canvas(radius, shadow, palette.ink))
        .child(face)
        .child(wobbly_outline_layer(
            seed,
            radius,
            shadow,
            ScribbleMetrics::BUTTON_WOBBLE,
            ScribbleMetrics::LINE,
            palette.ink,
        ))
        .opacity(if disabled { 0.45 } else { 1.0 });
    if !disabled {
        outer = outer
            .cursor_pointer()
            .hover(move |style| style.opacity(0.86))
            .on_click(on_click);
    }
    div()
        .flex_shrink_0()
        .when(full_width, |d| d.w_full())
        .child(outer)
}

/// Subtle grouped-form picker chip (native segmented-control weight): selected fills with
/// `ink` / `onInk`, unselected sits on `card` with a faint `inkFaint` hairline, no heavy shadow.
#[allow(clippy::too_many_arguments)]
fn picker_chip(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    selected: bool,
    mono: bool,
    palette: ScribblePalette,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let fill = if selected {
        if palette.is_dark {
            palette.ink_faint
        } else {
            palette.ink
        }
    } else {
        palette.card
    };
    let foreground = if selected {
        if palette.is_dark {
            palette.ink
        } else {
            palette.on_ink
        }
    } else {
        palette.ink
    };
    let mut chip = div()
        .id(id.into())
        .cursor_pointer()
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .px(px(10.0))
        .py(px(4.5))
        .rounded(px(7.0))
        .bg(fill)
        .text_color(foreground)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(if selected {
            if palette.is_dark {
                palette.ink_faint
            } else {
                palette.ink
            }
        } else {
            palette.ink_faint.opacity(0.55)
        })
        .text_size(px(if mono { 10.5 } else { 12.0 }))
        .font_weight(if selected {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .hover(move |style| style.opacity(0.86))
        .on_click(on_click)
        .child(label.into());
    if mono {
        chip = chip.font_family("Menlo");
    }
    chip
}

/// Subtle native-style button for Settings form rows (no heavy black marker border or hard
/// shadow, matching Swift's default bordered / borderedProminent controls inside grouped forms).
#[allow(clippy::too_many_arguments)]
fn form_button(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    palette: ScribblePalette,
    primary: bool,
    disabled: bool,
    full_width: bool,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Div {
    let mut button = div()
        .id(id.into())
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px(5.0))
        .px(px(11.0))
        .py(px(5.0))
        .rounded(px(7.0))
        .bg(if primary { palette.ink } else { palette.card })
        .when(!primary, |d| {
            d.border(px(ScribbleMetrics::HAIRLINE))
                .border_color(palette.ink_faint.opacity(0.6))
        })
        .text_size(px(12.0))
        .font_weight(if primary {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .text_color(if primary { palette.on_ink } else { palette.ink })
        .opacity(if disabled { 0.45 } else { 1.0 })
        .child(label.into());
    if full_width {
        button = button.w_full();
    }
    if !disabled {
        button = button
            .cursor_pointer()
            .hover(move |style| style.opacity(0.85))
            .on_click(on_click);
    }
    div()
        .flex_shrink_0()
        .when(full_width, |d| d.w_full())
        .child(button)
}

/// Keycap chip: mono 10 semibold, `paper` fill, `inkFaint` 1.1 stroke, pill radius.
pub(crate) fn keycap(text: impl Into<SharedString>, palette: ScribblePalette) -> Div {
    div()
        .flex_shrink_0()
        .px(px(6.5))
        .py(px(2.5))
        .rounded(px(999.0))
        .bg(palette.paper)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(palette.ink_faint)
        .font_family("Menlo")
        .font_weight(FontWeight::SEMIBOLD)
        .text_size(px(10.0))
        .text_color(palette.muted_ink)
        .child(text.into())
}

#[derive(Clone, Copy)]
pub(crate) struct TextFieldSpec {
    pub height: f32,
    pub px: f32,
    pub font_size: f32,
    pub mono: bool,
    pub width: Option<f32>,
    pub radius: f32,
}

/// Wobbly `paper` text field backed by the shared custom-focus key handler.
pub(crate) fn text_field(
    id: &'static str,
    target: TextTarget,
    placeholder: &str,
    actions: &AppActions,
    palette: ScribblePalette,
    spec: TextFieldSpec,
) -> Stateful<Div> {
    let (value, focused) = TEXT_UI.with(|t| {
        let ui = t.borrow();
        (ui.value(target).to_string(), ui.active == Some(target))
    });
    let shown = if value.is_empty() {
        if focused {
            "│".to_string()
        } else {
            placeholder.to_string()
        }
    } else if focused {
        format!("{value}│")
    } else {
        value.clone()
    };
    let text_color = if value.is_empty() && !focused {
        palette.muted_ink
    } else {
        palette.ink
    };
    let mut field = div()
        .id(SharedString::from(format!("text-field-{id}")))
        .cursor_text()
        .flex()
        .flex_row()
        .items_center()
        .flex_shrink_0()
        .px(px(spec.px))
        .h(px(spec.height))
        .rounded(px(spec.radius))
        .bg(palette.paper)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(if focused {
            palette.vermilion
        } else {
            palette.ink_faint.opacity(0.75)
        })
        .overflow_hidden()
        .text_size(px(spec.font_size))
        .line_height(px(spec.height - 2.0))
        .text_color(text_color)
        .on_click(actions.click(move |this, window, cx| {
            this.state.set_focused_input(None);
            focus_text_target(target, window, cx);
        }))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .when(spec.mono, |d| d.font_family("Menlo"))
                .child(shown),
        );
    field = match spec.width {
        Some(w) => field.w(px(w)),
        None => field.flex_1(),
    };
    TEXT_UI.with(|t| {
        let ui = t.borrow();
        if let Some(handle) = ui.focus.as_ref() {
            field.track_focus(handle).on_key_down(handle_text_key_down)
        } else {
            field
        }
    })
}

// ---------------------------------------------------------------------------
// Settings building blocks
// ---------------------------------------------------------------------------

fn page_header(page: SettingsSidebarPage, palette: ScribblePalette) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(13.0))
        .w_full()
        .p(px(14.0))
        .rounded(px(12.0))
        .bg(palette.card)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(palette.card_hairline)
        .child(icon_tile(page.icon(), 38.0, palette.vermilion, palette))
        .child(
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(px(3.0))
                .flex_1()
                .min_w_0()
                .child(serif_title(page.title(), 22.0, palette.ink))
                .child(title_underline(
                    palette,
                    150.0,
                    5.0,
                    &format!("settings.header.{}", page.key()),
                ))
                .child(
                    div()
                        .pt(px(1.0))
                        .text_size(px(12.5))
                        .line_height(px(17.0))
                        .text_color(palette.muted_ink)
                        .child(page.summary()),
                ),
        )
}

fn setting_label(
    title: impl Into<SharedString>,
    detail: Option<&str>,
    detail_tint: Option<Hsla>,
    palette: ScribblePalette,
) -> Div {
    let mut label = div()
        .flex()
        .flex_col()
        .gap(px(2.0))
        .flex_1()
        .min_w_0()
        .child(
            div()
                .text_size(px(13.0))
                .font_weight(FontWeight::MEDIUM)
                .line_height(px(17.0))
                .text_color(palette.ink)
                .child(title.into()),
        );
    if let Some(detail) = detail.filter(|d| !d.is_empty()) {
        label = label.child(
            div()
                .text_size(px(11.5))
                .line_height(px(16.0))
                .text_color(detail_tint.unwrap_or(palette.muted_ink))
                .child(detail.to_string()),
        );
    }
    label
}

/// A standard LabeledContent row: label column left, trailing control(s) right.
fn labeled_row(label: Div, trailing: Vec<Div>, _palette: ScribblePalette) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(14.0))
        .px(px(14.0))
        .py(px(10.0))
        .child(label)
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_end()
                .gap(px(8.0))
                .flex_shrink_0()
                .children(trailing),
        )
}

/// Groups rows in a `CueScribbleCard` with hairline row dividers, a section header above
/// and an optional secondary footer below (macOS grouped Form geometry).
fn section_card(
    header: &str,
    footer: Option<&str>,
    palette: ScribblePalette,
    rows: Vec<Div>,
) -> Div {
    let mut list = div().flex().flex_col();
    for (index, row) in rows.into_iter().enumerate() {
        if index > 0 {
            list = list.child(
                div()
                    .flex_shrink_0()
                    .h(px(1.0))
                    .mx(px(14.0))
                    .bg(palette.ink_faint)
                    .opacity(0.45),
            );
        }
        list = list.child(row);
    }
    let mut section = div().flex().flex_col().gap(px(6.0)).w_full();
    if !header.is_empty() {
        section = section.child(
            div()
                .px(px(4.0))
                .text_size(px(13.0))
                .font_weight(FontWeight::BOLD)
                .line_height(px(17.0))
                .text_color(palette.ink)
                .child(header.to_string()),
        );
    }
    // Swift `Form(.grouped)` card: soft card fill with an ultra-faint `#E5E1D8` hairline
    // outline (no hand-drawn checker shadow, no heavy ink marker border).
    section = section.child(
        div()
            .flex()
            .flex_col()
            .w_full()
            .bg(palette.card)
            .rounded(px(12.0))
            .border(px(ScribbleMetrics::HAIRLINE))
            .border_color(palette.card_hairline)
            .child(list),
    );
    if let Some(footer) = footer.filter(|f| !f.is_empty()) {
        section = section.child(
            div()
                .w_full()
                .px(px(6.0))
                .text_size(px(12.0))
                .line_height(px(16.0))
                .text_align(TextAlign::Right)
                .text_color(palette.muted_ink)
                .child(footer.to_string()),
        );
    }
    section
}

#[allow(clippy::too_many_arguments)]
fn toggle_row(
    palette: ScribblePalette,
    id: impl Into<SharedString>,
    title: impl Into<SharedString>,
    detail: Option<&str>,
    detail_tint: Option<Hsla>,
    on: bool,
    accessory: Option<Div>,
    actions: &AppActions,
    on_toggle: impl Fn(&mut ScribbleApp, &mut Window, &mut Context<ScribbleApp>) + 'static,
) -> Div {
    let id: SharedString = id.into();
    let toggle_id = SharedString::from(format!("{id}-toggle"));
    let mut trailing = Vec::new();
    if let Some(accessory) = accessory {
        trailing.push(accessory);
    }
    trailing.push(div().child(toggle_box(toggle_id, on, palette, actions.click(on_toggle))));
    labeled_row(
        setting_label(title, detail, detail_tint, palette),
        trailing,
        palette,
    )
}

/// A one-line message inside a section (`SettingsNote`): 11.5 pt, optional leading icon.
fn note_row(
    palette: ScribblePalette,
    icon_kind: Option<Icon>,
    tint: Option<Hsla>,
    text: impl Into<SharedString>,
) -> Div {
    let color = tint.unwrap_or(palette.muted_ink);
    let mut row = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(6.0))
        .px(px(14.0))
        .py(px(9.0));
    if let Some(kind) = icon_kind {
        row = row.child(icon(kind, 12.0, color));
    }
    row.child(
        div()
            .flex_1()
            .min_w_0()
            .text_size(px(11.5))
            .line_height(px(15.5))
            .text_color(color)
            .child(text.into()),
    )
}

/// `SettingsAdvancedToggle`: plain full-width “Show advanced” / “Hide advanced” row.
fn advanced_toggle(
    palette: ScribblePalette,
    expanded: bool,
    actions: &AppActions,
    on_click: impl Fn(&mut ScribbleApp, &mut Window, &mut Context<ScribbleApp>) + 'static,
) -> Stateful<Div> {
    let chevron = icon(
        if expanded {
            Icon::ChevronDown
        } else {
            Icon::ChevronRight
        },
        10.0,
        palette.muted_ink,
    );
    div()
        .id("settings-advanced-toggle")
        .cursor_pointer()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .w_full()
        .px(px(10.0))
        .py(px(8.0))
        .rounded(px(8.0))
        .hover(move |style| style.bg(palette.card.opacity(0.65)))
        .on_click(actions.click(on_click))
        .child(
            div()
                .text_size(px(12.5))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette.muted_ink)
                .child(if expanded {
                    "Hide advanced"
                } else {
                    "Show advanced"
                }),
        )
        .child(chevron)
}

fn page_fade(id: String, content: Div) -> Div {
    let element_id = ElementId::Name(id.into());
    div().w_full().child(content.with_animation(
        element_id,
        Animation::new(Duration::from_millis(180)).with_easing(gpui::ease_out_quint()),
        |this, delta| this.opacity(delta),
    ))
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn resolve_active_page(tab: SettingsTab) -> SettingsSidebarPage {
    match tab {
        SettingsTab::General => SettingsSidebarPage::General,
        SettingsTab::VoiceAndAudio => SettingsSidebarPage::Voice,
        SettingsTab::PrivacyAndSafety => SettingsSidebarPage::Privacy,
        SettingsTab::McpAndShortcuts => SETTINGS_UI.with(|s| {
            let page = s.borrow().bottom_page;
            match page {
                SettingsSidebarPage::General
                | SettingsSidebarPage::Voice
                | SettingsSidebarPage::Privacy => page,
                SettingsSidebarPage::Skills
                | SettingsSidebarPage::ModelKeys
                | SettingsSidebarPage::Permissions
                | SettingsSidebarPage::LocalModels
                | SettingsSidebarPage::Activity
                | SettingsSidebarPage::Mcp
                | SettingsSidebarPage::About => page,
            }
        }),
    }
}

fn select_page(page: SettingsSidebarPage, this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    let tab = match page {
        SettingsSidebarPage::General => SettingsTab::General,
        SettingsSidebarPage::Voice => SettingsTab::VoiceAndAudio,
        SettingsSidebarPage::Privacy => SettingsTab::PrivacyAndSafety,
        SettingsSidebarPage::Skills
        | SettingsSidebarPage::ModelKeys
        | SettingsSidebarPage::Permissions
        | SettingsSidebarPage::LocalModels
        | SettingsSidebarPage::Activity
        | SettingsSidebarPage::Mcp
        | SettingsSidebarPage::About => SettingsTab::McpAndShortcuts,
    };
    this.state.set_settings_tab(tab);
    SETTINGS_UI.with(|s| {
        s.borrow_mut().bottom_page = page;
    });
    TEXT_UI.with(|t| {
        let mut ui = t.borrow_mut();
        ui.active = None;
        ui.search.clear();
    });
    cx.notify();
}

/// Deep-links the Settings window to a destination requested from outside (for example the
/// menu bar popover's model row / `Activity…` row). Updates both `state.settings_tab` and the
/// local `SETTINGS_UI.bottom_page` so the next `render_settings_view` shows the requested page.
pub fn open_settings_destination(state: &mut CueAppState, destination: SettingsDestination) {
    let page = match destination {
        SettingsDestination::General => SettingsSidebarPage::General,
        SettingsDestination::ModelKeys => SettingsSidebarPage::ModelKeys,
        SettingsDestination::Activity => SettingsSidebarPage::Activity,
    };
    let tab = match page {
        SettingsSidebarPage::General => SettingsTab::General,
        SettingsSidebarPage::Voice => SettingsTab::VoiceAndAudio,
        SettingsSidebarPage::Privacy => SettingsTab::PrivacyAndSafety,
        SettingsSidebarPage::Skills
        | SettingsSidebarPage::ModelKeys
        | SettingsSidebarPage::Permissions
        | SettingsSidebarPage::LocalModels
        | SettingsSidebarPage::Activity
        | SettingsSidebarPage::Mcp
        | SettingsSidebarPage::About => SettingsTab::McpAndShortcuts,
    };
    state.set_settings_tab(tab);
    SETTINGS_UI.with(|s| {
        s.borrow_mut().bottom_page = page;
    });
    TEXT_UI.with(|t| {
        let mut ui = t.borrow_mut();
        ui.active = None;
        ui.search.clear();
    });
}

/// Renders the 1:1 Scribble Settings window: 224 pt sidebar, 1.1 pt `inkFaint` divider and
/// the active page over the Warm Paper / Chalk on Slate dot-grid canvas.
pub fn render_settings_view(app: &ScribbleApp, actions: &AppActions) -> Div {
    let palette = ScribblePalette::for_mode(app.state.settings.theme);
    let active = resolve_active_page(app.state.settings_tab);

    let page = match active {
        SettingsSidebarPage::General => render_general_page(app, palette, actions),
        SettingsSidebarPage::Voice => render_voice_page(app, palette, actions),
        SettingsSidebarPage::Skills => render_skills_page(palette, actions),
        SettingsSidebarPage::ModelKeys => render_model_keys_page(app, palette, actions),
        SettingsSidebarPage::Permissions => render_permissions_page(app, palette, actions),
        SettingsSidebarPage::Privacy => render_privacy_page(app, palette, actions),
        SettingsSidebarPage::LocalModels => render_local_models_page(app, palette, actions),
        SettingsSidebarPage::Activity => render_activity_page(app, palette),
        SettingsSidebarPage::Mcp => render_mcp_page(palette, actions),
        SettingsSidebarPage::About => render_about_page(palette, actions),
    };

    div()
        .relative()
        .flex()
        .flex_row()
        .w_full()
        .h_full()
        .min_h(px(560.0))
        .bg(palette.paper)
        .child(dot_grid(palette))
        // Sidebar (224 pt)
        .child(render_sidebar(active, palette, actions))
        // 1.1 pt inkFaint vertical divider
        .child(
            div()
                .flex_shrink_0()
                .w(px(ScribbleMetrics::HAIRLINE))
                .bg(palette.ink_faint),
        )
        // Detail page (min width 480)
        .child(
            div()
                .flex()
                .flex_col()
                .flex_1()
                .min_w(px(480.0))
                .px(px(26.0))
                .pt(px(20.0))
                .pb(px(26.0))
                .child(page_fade(format!("settings-page-{}", active.key()), page)),
        )
}

// ---------------------------------------------------------------------------
// Sidebar
// ---------------------------------------------------------------------------

fn render_sidebar(
    active: SettingsSidebarPage,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let query = text_value(TextTarget::Search);
    let is_searching = !query.trim().is_empty();
    let search_focused = text_is_active(TextTarget::Search);

    let mut list = div()
        .flex()
        .flex_col()
        .gap(px(3.0))
        .px(px(10.0))
        .pb(px(16.0));
    if is_searching {
        let matches: Vec<SettingsSidebarPage> = sidebar_pages()
            .into_iter()
            .filter(|page| page.matches_search(&query))
            .collect();
        if matches.is_empty() {
            list = list.child(
                div()
                    .px(px(14.0))
                    .py(px(8.0))
                    .text_size(px(12.0))
                    .line_height(px(16.0))
                    .text_color(palette.muted_ink)
                    .child(format!("No results for \u{201C}{}\u{201D}", query.trim())),
            );
        } else {
            list = list.child(
                div()
                    .px(px(8.0))
                    .pt(px(4.0))
                    .pb(px(2.0))
                    .font_family("Menlo")
                    .font_weight(FontWeight::BOLD)
                    .text_size(px(9.5))
                    .text_color(palette.muted_ink)
                    .child("PAGES"),
            );
            for page in matches {
                list = list.child(sidebar_page_row(page, page == active, palette, actions));
            }
        }
    } else {
        for page in SettingsSidebarPage::MAIN {
            list = list.child(sidebar_page_row(page, page == active, palette, actions));
        }
        list = list.child(
            div()
                .mx(px(14.0))
                .my(px(6.0))
                .h(px(1.0))
                .bg(palette.ink_faint),
        );
        for page in SettingsSidebarPage::BOTTOM {
            list = list.child(sidebar_page_row(page, page == active, palette, actions));
        }
    }

    div()
        .flex_shrink_0()
        .w(px(224.0))
        .flex()
        .flex_col()
        .gap(px(10.0))
        .pt(px(10.0))
        // Brand row: CueMark 32 resting, “Cue” serif 18, “Settings” mono 10
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(9.0))
                .px(px(14.0))
                .child(render_cue_mascot_at(CuePose::Resting, palette, 32.0))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(0.0))
                        .child(serif_title("Cue", 18.0, palette.ink))
                        .child(
                            div()
                                .font_family("Menlo")
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_size(px(10.0))
                                .line_height(px(13.0))
                                .text_color(palette.muted_ink)
                                .child("Settings"),
                        ),
                ),
        )
        // Search field: 30 pt tall, card fill, wobbly radius 8, 1.1 ink stroke
        .child(render_sidebar_search(
            &query,
            search_focused,
            palette,
            actions,
        ))
        // Page list
        .child(div().flex().flex_col().child(list))
}

fn render_sidebar_search(
    query: &str,
    search_focused: bool,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let mut field = div()
        .id("settings-search-field")
        .cursor_text()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(6.0))
        .px(px(9.0))
        .h(px(30.0))
        .rounded(px(8.0))
        .bg(palette.card)
        .border(px(if search_focused {
            1.5
        } else {
            ScribbleMetrics::HAIRLINE
        }))
        .border_color(if search_focused {
            palette.vermilion
        } else {
            palette.ink
        })
        .on_click(actions.click(|this, window, cx| {
            this.state.set_focused_input(None);
            focus_text_target(TextTarget::Search, window, cx);
        }))
        .child(icon(Icon::Search, 12.0, palette.muted_ink))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .text_size(px(12.5))
                .line_height(px(16.0))
                .text_color(if query.is_empty() && !search_focused {
                    palette.muted_ink
                } else {
                    palette.ink
                })
                .child(if query.is_empty() {
                    if search_focused {
                        "│".to_string()
                    } else {
                        "Search".to_string()
                    }
                } else if search_focused {
                    format!("{query}│")
                } else {
                    query.to_string()
                }),
        );
    if !query.is_empty() {
        field = field.child(
            div()
                .id("settings-search-clear")
                .cursor_pointer()
                .flex()
                .items_center()
                .justify_center()
                .w(px(16.0))
                .h(px(16.0))
                .rounded(px(8.0))
                .hover(move |style| style.opacity(0.7))
                .on_click(actions.click(|_this, window, cx| {
                    TEXT_UI.with(|t| t.borrow_mut().clear(TextTarget::Search));
                    focus_text_target(TextTarget::Search, window, cx);
                    cx.notify();
                }))
                .child(icon(Icon::X, 10.0, palette.muted_ink)),
        );
    }
    let field = TEXT_UI.with(|t| {
        let ui = t.borrow();
        if let Some(handle) = ui.focus.as_ref() {
            field.track_focus(handle).on_key_down(handle_text_key_down)
        } else {
            field
        }
    });
    div().mx(px(12.0)).child(field)
}

fn sidebar_page_row(
    page: SettingsSidebarPage,
    selected: bool,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let row = div()
        .id(SharedString::from(format!("settings-nav-{}", page.key())))
        .cursor_pointer()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(9.0))
        .px(px(8.0))
        .py(px(6.0))
        .rounded(px(8.0))
        .bg(if selected {
            palette.card
        } else {
            palette.card.opacity(0.0)
        })
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(if selected {
            palette.vermilion
        } else {
            palette.vermilion.opacity(0.0)
        })
        .hover(move |style| {
            style.bg(if selected {
                palette.card
            } else {
                palette.card.opacity(0.65)
            })
        })
        .on_click(actions.click(move |this, _window, cx| {
            select_page(page, this, cx);
        }))
        .child(icon_tile(
            page.icon(),
            22.0,
            if selected {
                palette.vermilion
            } else {
                palette.ink
            },
            palette,
        ))
        .child(
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(px(1.0))
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .text_size(px(13.0))
                        .line_height(px(17.0))
                        .font_weight(if selected {
                            FontWeight::BOLD
                        } else {
                            FontWeight::MEDIUM
                        })
                        .text_color(if selected {
                            palette.ink
                        } else {
                            palette.muted_ink
                        })
                        .child(page.title()),
                )
                .when(selected, |d| {
                    d.child(title_underline(
                        palette,
                        92.0,
                        3.5,
                        &format!("settings.nav.ul.{}", page.key()),
                    ))
                }),
        );
    div().w_full().child(row)
}

// ---------------------------------------------------------------------------
// General page
// ---------------------------------------------------------------------------

fn provider_placeholder(provider: ModelProvider) -> &'static str {
    match provider {
        ModelProvider::OpenRouter => "sk-or-v1-…",
        ModelProvider::Anthropic => "sk-ant-api03-...",
        ModelProvider::OpenAi => "sk-proj-...",
        ModelProvider::Google => "AIza...",
        ModelProvider::LocalOllama => "Only if your server requires one",
    }
}

fn provider_key_detail(provider: ModelProvider) -> String {
    format!(
        "Stored in your Keychain ({KEYCHAIN_SERVICE}) and sent only to {}.",
        provider.label()
    )
}

fn provider_model_detail(provider: ModelProvider) -> &'static str {
    match provider {
        ModelProvider::OpenRouter => "The default Cue setup: one key, any model.",
        ModelProvider::Anthropic => "The model Cue is tuned for.",
        ModelProvider::OpenAi => "The OpenAI model Cue uses.",
        ModelProvider::Google => "The Gemini model Cue uses.",
        ModelProvider::LocalOllama => "The local model served on this Mac.",
    }
}

fn provider_short_label(provider: ModelProvider) -> &'static str {
    match provider {
        ModelProvider::OpenRouter => "OpenRouter",
        ModelProvider::Anthropic => "Anthropic",
        ModelProvider::OpenAi => "OpenAI",
        ModelProvider::Google => "Gemini",
        ModelProvider::LocalOllama => "Local",
    }
}

const SPENDING_LIMITS: [u32; 5] = [5, 10, 25, 50, 100];

#[derive(Debug, Clone, PartialEq, Eq)]
enum UpdateAction {
    Check,
    Open(String),
    None,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct UpdateCopy {
    title: String,
    detail: String,
    detail_tint: Option<Hsla>,
    badge: String,
    badge_tint: Hsla,
    action: UpdateAction,
    action_label: &'static str,
}

fn update_copy(state: &UpdateCheckState, palette: ScribblePalette) -> UpdateCopy {
    match state {
        UpdateCheckState::Idle => UpdateCopy {
            title: "Update check".to_string(),
            detail:
                "Cue looks for a newer release every hour. It installs nothing while you use it."
                    .to_string(),
            detail_tint: None,
            badge: format!("Version {APP_VERSION}"),
            badge_tint: palette.muted_ink,
            action: UpdateAction::Check,
            action_label: "Check for Updates",
        },
        UpdateCheckState::Checking => UpdateCopy {
            title: "Update check".to_string(),
            detail: "Looking for a newer release on GitHub. You can keep using Cue.".to_string(),
            detail_tint: None,
            badge: "Checking…".to_string(),
            badge_tint: palette.amber,
            action: UpdateAction::None,
            action_label: "Checking…",
        },
        UpdateCheckState::UpToDate { current_version } => UpdateCopy {
            title: "Cue is up to date".to_string(),
            detail: format!(
                "You have Cue {current_version}. Cue looks for a newer release every hour."
            ),
            detail_tint: None,
            badge: "Up to date".to_string(),
            badge_tint: palette.emerald,
            action: UpdateAction::Check,
            action_label: "Check Again",
        },
        UpdateCheckState::UpdateAvailable {
            tag_name,
            release_url,
            ..
        } => UpdateCopy {
            title: format!("Update available: {tag_name}"),
            detail: "Opens the release on GitHub, for you to download.".to_string(),
            detail_tint: None,
            badge: "New release".to_string(),
            badge_tint: palette.vermilion,
            action: UpdateAction::Open(release_url.clone()),
            action_label: "Download",
        },
        UpdateCheckState::Error(message) => UpdateCopy {
            title: "Update check failed".to_string(),
            detail: message.clone(),
            detail_tint: Some(palette.amber),
            badge: "Offline".to_string(),
            badge_tint: palette.amber,
            action: UpdateAction::Check,
            action_label: "Try Again",
        },
    }
}

fn segmented_control(children: Vec<Div>) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .flex_wrap()
        .gap(px(6.0))
        .children(children)
}

fn chip_slot(chip: Stateful<Div>) -> Div {
    div().child(chip)
}

fn theme_rows(theme: ThemeMode, palette: ScribblePalette, actions: &AppActions) -> Vec<Div> {
    let theme_chips = segmented_control(vec![
        chip_slot(picker_chip(
            "settings-theme-warm",
            "Warm Paper",
            theme == ThemeMode::WarmPaper,
            false,
            palette,
            actions.click(|this, _window, _cx| {
                this.set_theme(ThemeMode::WarmPaper);
            }),
        )),
        chip_slot(picker_chip(
            "settings-theme-slate",
            "Chalk on Slate",
            theme == ThemeMode::ChalkOnSlate,
            false,
            palette,
            actions.click(|this, _window, _cx| {
                this.set_theme(ThemeMode::ChalkOnSlate);
            }),
        )),
    ]);
    vec![labeled_row(
        setting_label(
            "Theme",
            Some("Warm Paper or Chalk on Slate. Warm Paper is the default."),
            None,
            palette,
        ),
        vec![theme_chips],
        palette,
    )]
}

fn provider_model_rows(
    state: &CueAppState,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Vec<Div> {
    let provider = state.provider;
    let provider_chips = segmented_control(
        ModelProvider::ALL
            .into_iter()
            .map(|item| {
                chip_slot(picker_chip(
                    SharedString::from(format!("settings-provider-{}", item.label())),
                    provider_short_label(item),
                    item == provider,
                    false,
                    palette,
                    actions.click(move |this, _window, _cx| {
                        blur_text_targets();
                        this.select_provider(item);
                    }),
                ))
            })
            .collect(),
    );
    let model_chips = segmented_control(
        provider
            .models()
            .iter()
            .map(|model| {
                let model = *model;
                chip_slot(picker_chip(
                    SharedString::from(format!("settings-model-{model}")),
                    model,
                    model == state.selected_model,
                    true,
                    palette,
                    actions.click(move |this, _window, _cx| {
                        this.select_model(model);
                    }),
                ))
            })
            .collect(),
    );
    vec![
        labeled_row(
            setting_label(
                "Provider",
                Some("Cue is tuned best for Claude Haiku 5.5."),
                None,
                palette,
            ),
            vec![provider_chips],
            palette,
        ),
        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .px(px(14.0))
            .py(px(10.0))
            .child(setting_label(
                "Model",
                Some(provider_model_detail(provider)),
                None,
                palette,
            ))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_wrap()
                    .items_center()
                    .gap(px(6.0))
                    .child(model_chips),
            ),
    ]
}

fn api_key_rows(state: &CueAppState, palette: ScribblePalette, actions: &AppActions) -> Vec<Div> {
    let provider = state.provider;
    let showing_saved = state.api_key_configured && state.api_key_input.is_empty();
    let key_trailing: Vec<Div> = if showing_saved {
        vec![
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(5.0))
                .child(icon(Icon::Check, 13.0, palette.emerald))
                .child(
                    div()
                        .text_size(px(12.0))
                        .text_color(palette.muted_ink)
                        .child("Saved in Keychain"),
                ),
            form_button(
                "settings-api-key-remove",
                "Remove",
                palette,
                false,
                false,
                false,
                actions.click(|this, _window, _cx| {
                    this.delete_api_key();
                }),
            ),
        ]
    } else {
        vec![
            div().child(api_key_field(state, palette, actions, 230.0, 28.0)),
            form_button(
                "settings-api-key-save",
                "Save",
                palette,
                true,
                state.api_key_input.trim().is_empty(),
                false,
                actions.click(|this, _window, _cx| {
                    this.save_api_key();
                }),
            ),
        ]
    };
    let mut rows = vec![labeled_row(
        setting_label(
            format!("{} API key", provider.label()),
            Some(&provider_key_detail(provider)),
            None,
            palette,
        ),
        key_trailing,
        palette,
    )];
    if let Some(status) = state.api_key_status.as_deref().filter(|s| !s.is_empty()) {
        rows.push(note_row(palette, Some(Icon::Info), None, status));
    }
    rows
}

fn spending_rows(state: &CueAppState, palette: ScribblePalette, actions: &AppActions) -> Vec<Div> {
    let spending_chips = segmented_control(
        SPENDING_LIMITS
            .into_iter()
            .map(|limit| {
                chip_slot(picker_chip(
                    SharedString::from(format!("settings-spending-{limit}")),
                    format!("${limit}"),
                    state.daily_spending_limit_usd == limit,
                    true,
                    palette,
                    actions.click(move |this, _window, _cx| {
                        this.state.daily_spending_limit_usd = limit;
                        this.persist_config();
                    }),
                ))
            })
            .collect(),
    );
    vec![labeled_row(
        setting_label(
            "Daily spending limit",
            Some("Cue asks before it spends more than this in a day."),
            None,
            palette,
        ),
        vec![spending_chips],
        palette,
    )]
}

fn shortcut_combo(palette: ScribblePalette, glyphs: &str) -> Div {
    div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .min_w(px(96.0))
        .h(px(24.0))
        .px(px(9.0))
        .rounded(px(7.0))
        .bg(palette.card)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(palette.ink_faint.opacity(0.7))
        .text_size(px(12.5))
        .font_weight(FontWeight::MEDIUM)
        .text_color(palette.ink)
        .child(glyphs.to_string())
}

fn shortcut_remove_glyph(palette: ScribblePalette) -> Div {
    div()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .w(px(18.0))
        .h(px(18.0))
        .rounded(px(9.0))
        .bg(palette.ink_faint.opacity(0.6))
        .child(icon(Icon::X, 9.5, palette.paper))
}

fn menu_picker_button(
    id: &'static str,
    value: String,
    palette: ScribblePalette,
    actions: &AppActions,
    on_click: impl Fn(&mut ScribbleApp, &mut Window, &mut Context<ScribbleApp>) + 'static,
) -> Div {
    div().child(
        div()
            .id(id)
            .cursor_pointer()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .min_w(px(96.0))
            .h(px(24.0))
            .px(px(9.0))
            .rounded(px(7.0))
            .bg(palette.card)
            .border(px(ScribbleMetrics::HAIRLINE))
            .border_color(palette.ink_faint.opacity(0.7))
            .hover(move |style| style.opacity(0.85))
            .on_click(actions.click(on_click))
            .child(
                div()
                    .text_size(px(12.5))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(palette.ink)
                    .child(value),
            )
            .child(icon(Icon::ChevronDown, 10.0, palette.muted_ink)),
    )
}

fn render_general_page(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let theme = state.settings.theme;

    // ---- Startup (Swift `GeneralSettingsPage`: Launch at login)
    let startup_rows = vec![toggle_row(
        palette,
        "settings-launch-at-login",
        "Launch at login",
        Some("Start Cue when you sign in to your Mac."),
        None,
        launch_at_login_enabled(),
        None,
        actions,
        |_this, _window, _cx| {
            let next = !launch_at_login_enabled();
            set_launch_at_login(next);
        },
    )];

    // ---- Shortcuts (Swift `GeneralSettingsPage`: three ShortcutRows + two toggles/pickers)
    let mut shortcut_rows: Vec<Div> = GENERAL_SHORTCUTS
        .into_iter()
        .map(|(title, detail, combo)| {
            labeled_row(
                setting_label(title, Some(detail), None, palette),
                vec![
                    shortcut_combo(palette, combo),
                    shortcut_remove_glyph(palette),
                ],
                palette,
            )
        })
        .collect();
    shortcut_rows.push(toggle_row(
        palette,
        "settings-always-show-command-bar",
        "Always show command bar",
        Some(ALWAYS_SHOW_COMMAND_BAR_DETAIL),
        None,
        state.always_on_top_hud,
        None,
        actions,
        |this, _window, _cx| {
            this.toggle_always_on_top();
        },
    ));
    shortcut_rows.push(labeled_row(
        setting_label(
            "Push to talk",
            Some("Hold this key to speak without the wake phrase."),
            None,
            palette,
        ),
        vec![menu_picker_button(
            "settings-push-to-talk",
            state.push_to_talk_shortcut.clone(),
            palette,
            actions,
            |this, _window, _cx| {
                this.cycle_push_to_talk_shortcut();
            },
        )],
        palette,
    ));

    // ---- Updates
    let copy = update_copy(&state.update_state, palette);
    let badge = status_badge(copy.badge.clone(), None, copy.badge_tint, palette);
    let action_button = match &copy.action {
        UpdateAction::Check => form_button(
            "settings-update-check",
            copy.action_label,
            palette,
            true,
            false,
            false,
            actions.click(|this, _window, _cx| {
                this.check_for_updates();
            }),
        ),
        UpdateAction::Open(url) => {
            let url = url.clone();
            form_button(
                "settings-update-download",
                copy.action_label,
                palette,
                true,
                false,
                false,
                actions.click(move |this, _window, _cx| {
                    this.open_external_url(url.clone());
                }),
            )
        }
        UpdateAction::None => form_button(
            "settings-update-checking",
            copy.action_label,
            palette,
            false,
            true,
            false,
            |_, _, _| {},
        ),
    };
    let update_rows = vec![labeled_row(
        setting_label(
            copy.title.clone(),
            Some(&copy.detail),
            copy.detail_tint,
            palette,
        ),
        vec![badge, action_button],
        palette,
    )];

    let snapshot = SETTINGS_UI.with(|s| s.borrow().snapshot());

    let mut page = div()
        .flex()
        .flex_col()
        .gap(px(18.0))
        .w_full()
        .child(page_header(SettingsSidebarPage::General, palette))
        .child(section_card("Startup", None, palette, startup_rows))
        .child(section_card("Shortcuts", None, palette, shortcut_rows))
        .child(section_card(
            "Updates",
            Some("Cue checks GitHub Releases for a newer version and links you to it. It installs nothing on its own."),
            palette,
            update_rows,
        ))
        // Compact appearance control kept at the bottom so the theme stays reachable without
        // cluttering Swift's Startup / Shortcuts / Updates General page.
        .child(section_card(
            "Appearance",
            None,
            palette,
            theme_rows(theme, palette, actions),
        ))
        // Show advanced (General): Stop shortcut + Integrations → MCP server (Swift layout)
        .child(advanced_toggle(
            palette,
            snapshot.show_advanced_general,
            actions,
            |_this, _window, _cx| {
                SETTINGS_UI.with(|s| {
                    let mut ui = s.borrow_mut();
                    ui.show_advanced_general = !ui.show_advanced_general;
                });
            },
        ));
    if snapshot.show_advanced_general {
        let stop_rows = vec![labeled_row(
            setting_label(
                "Stop shortcut",
                Some("Halts whatever Cue is doing. Esc twice and the Stop button always work too."),
                None,
                palette,
            ),
            vec![keycap("Esc", palette), keycap("Esc", palette)],
            palette,
        )];
        let integration_rows = vec![labeled_row(
            setting_label(
                "MCP server",
                Some("Lets Claude Code, Cursor or Codex drive Cue safely (Cue --mcp)."),
                None,
                palette,
            ),
            vec![form_button(
                "settings-general-copy-mcp",
                if snapshot.copied_mcp {
                    "Copied!"
                } else {
                    "Copy Config"
                },
                palette,
                false,
                false,
                false,
                actions.click(|_this, _window, cx| {
                    copy_feedback(MCP_CONFIG_JSON, CopyWhich::McpConfig, cx);
                }),
            )],
            palette,
        )];
        page = page
            .child(section_card("Stop", None, palette, stop_rows))
            .child(section_card(
                "Integrations",
                None,
                palette,
                integration_rows,
            ));
    }
    page
}

/// `SettingsKeyRow` input: paper wobbly field, mono 12, masked unless `show_api_key`.
fn api_key_field(
    state: &CueAppState,
    palette: ScribblePalette,
    actions: &AppActions,
    width: f32,
    height: f32,
) -> Stateful<Div> {
    let is_focused = state.focused_input == Some(InputField::SettingsApiKey);
    let placeholder = provider_placeholder(state.provider);
    let shown = if state.api_key_input.is_empty() {
        if is_focused {
            "│".to_string()
        } else {
            placeholder.to_string()
        }
    } else if state.show_api_key {
        if is_focused {
            format!("{}│", state.api_key_input)
        } else {
            state.api_key_input.clone()
        }
    } else {
        let len = state.api_key_input.chars().count();
        let masked = "•".repeat(len.min(48));
        if is_focused {
            format!("{masked}│")
        } else {
            masked
        }
    };
    let text_color = if state.api_key_input.is_empty() && !is_focused {
        palette.muted_ink
    } else {
        palette.ink
    };
    div()
        .id("settings-api-key-input")
        .cursor_text()
        .flex()
        .flex_row()
        .items_center()
        .flex_shrink_0()
        .w(px(width))
        .h(px(height))
        .px(px(9.0))
        .rounded(px(8.0))
        .bg(palette.paper)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(if is_focused {
            palette.vermilion
        } else {
            palette.ink_faint.opacity(0.75)
        })
        .overflow_hidden()
        .font_family("Menlo")
        .text_size(px(12.0))
        .line_height(px(height - 2.0))
        .text_color(text_color)
        .on_click(actions.click(|this, _window, cx| {
            blur_text_targets();
            this.state
                .set_focused_input(Some(InputField::SettingsApiKey));
            cx.notify();
        }))
        .child(shown)
}

// ---------------------------------------------------------------------------
// Skills, Model & Keys, Local Models and Activity pages
// ---------------------------------------------------------------------------

fn simple_settings_page(page_kind: SettingsSidebarPage, palette: ScribblePalette) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(18.0))
        .w_full()
        .child(page_header(page_kind, palette))
}

fn pill_badge(text: &str, tint: Hsla, palette: ScribblePalette) -> Div {
    div()
        .flex_shrink_0()
        .px(px(8.0))
        .py(px(3.0))
        .rounded(px(6.0))
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(tint)
        .font_family("Menlo")
        .font_weight(FontWeight::SEMIBOLD)
        .text_size(px(10.5))
        .text_color(tint)
        .child(text.to_string())
        .bg(palette.paper)
}

fn render_skills_page(palette: ScribblePalette, actions: &AppActions) -> Div {
    let rows = vec![labeled_row(
        setting_label(
            "No skills yet",
            Some(
                "Ask Cue to remember a routine, or add a skill file under skills.md. Saved skills show up here for you to review.",
            ),
            None,
            palette,
        ),
        vec![form_button(
            "settings-skills-open-general",
            "Open General",
            palette,
            false,
            false,
            false,
            actions.click(|this, _window, cx| {
                select_page(SettingsSidebarPage::General, this, cx);
            }),
        )],
        palette,
    )];
    simple_settings_page(SettingsSidebarPage::Skills, palette).child(section_card(
        "Skills",
        Some("Skills stay on this Mac and only run when you ask for them."),
        palette,
        rows,
    ))
}

fn render_model_keys_page(
    app: &ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let state = &app.state;
    simple_settings_page(SettingsSidebarPage::ModelKeys, palette)
        .child(section_card(
            "Provider",
            None,
            palette,
            provider_model_rows(state, palette, actions),
        ))
        .child(section_card(
            "API key",
            Some(&format!(
                "Stored in the macOS Keychain under {KEYCHAIN_SERVICE}. Never written to settings.json."
            )),
            palette,
            api_key_rows(state, palette, actions),
        ))
        .child(section_card(
            "Spending",
            None,
            palette,
            spending_rows(state, palette, actions),
        ))
}

fn render_local_models_page(
    app: &ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let using_local = app.state.provider == ModelProvider::LocalOllama;
    let badge = if using_local {
        pill_badge("✓ In use", palette.emerald, palette)
    } else {
        pill_badge("Optional", palette.muted_ink, palette)
    };
    let rows = vec![labeled_row(
        setting_label(
            if using_local {
                "Local model selected"
            } else {
                "Run a model on this Mac"
            },
            Some(
                "Ollama, LM Studio and MLX work through an OpenAI-compatible endpoint, usually http://localhost:11434/v1. Local models are experimental.",
            ),
            None,
            palette,
        ),
        vec![
            badge,
            form_button(
                "settings-local-setup",
                if using_local {
                    "Open Model & Keys"
                } else {
                    "Set Up Local Model"
                },
                palette,
                false,
                false,
                false,
                actions.click(|this, _window, cx| {
                    if this.state.provider != ModelProvider::LocalOllama {
                        this.select_provider(ModelProvider::LocalOllama);
                    }
                    select_page(SettingsSidebarPage::ModelKeys, this, cx);
                }),
            ),
        ],
        palette,
    )];
    simple_settings_page(SettingsSidebarPage::LocalModels, palette).child(section_card(
        "Local models",
        Some("Nothing leaves this Mac when you use a local model."),
        palette,
        rows,
    ))
}

fn render_activity_page(app: &ScribbleApp, palette: ScribblePalette) -> Div {
    let state = &app.state;
    let mut rows: Vec<Div> = Vec::new();
    let recent: Vec<&String> = state.live_log.iter().rev().take(8).collect();
    if recent.is_empty() {
        rows.push(labeled_row(
            setting_label(
                "Nothing yet",
                Some("Tasks, confirmations and voice events show up here while Cue is open."),
                None,
                palette,
            ),
            vec![],
            palette,
        ));
    } else {
        for entry in recent {
            rows.push(
                div()
                    .px(px(14.0))
                    .py(px(8.0))
                    .text_size(px(11.5))
                    .line_height(px(16.0))
                    .text_color(palette.ink)
                    .child(entry.clone()),
            );
        }
    }
    simple_settings_page(SettingsSidebarPage::Activity, palette).child(section_card(
        "Recent activity",
        Some(&format!(
            "Daily spending limit: ${}.00. Cue asks before going past it.",
            state.daily_spending_limit_usd
        )),
        palette,
        rows,
    ))
}

// ---------------------------------------------------------------------------
// Voice page
// ---------------------------------------------------------------------------

fn voice_wake_choices() -> [&'static str; 2] {
    ["Cue", "Hey Cue"]
}

fn stt_badge(stt: &crate::runtime::LocalSttStatus) -> (&'static str, bool) {
    if stt.local_available {
        ("Local Whisper", true)
    } else {
        ("Cloud Whisper", false)
    }
}

fn render_voice_page(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;

    // ---- Wake word
    let wake_chips = segmented_control(
        voice_wake_choices()
            .into_iter()
            .map(|choice| {
                chip_slot(picker_chip(
                    SharedString::from(format!("settings-wake-{choice}")),
                    choice,
                    state.wake_word == choice,
                    false,
                    palette,
                    actions.click(move |this, _window, _cx| {
                        this.state.wake_word = choice.to_string();
                        this.persist_config();
                    }),
                ))
            })
            .collect(),
    );
    let wake_rows = vec![
        toggle_row(
            palette,
            "settings-wake-enabled",
            "Wake word",
            Some(
                "On, Cue listens for its name at once and until you turn it off. Off, everything stops and the microphone is off, for its name too.",
            ),
            None,
            state.wake_word_enabled,
            None,
            actions,
            |this, _window, _cx| {
                this.toggle_wake_word();
            },
        ),
        labeled_row(
            setting_label(
                "Wake phrase",
                Some(
                    "\u{201C}Hey Cue\u{201D} is harder to trigger by accident than the name alone.",
                ),
                None,
                palette,
            ),
            vec![wake_chips],
            palette,
        ),
    ];

    // ---- Push-to-talk & Double-Esc stop
    let hotkey_badge = status_badge(
        state.hotkey_status.badge_label(),
        None,
        if state.hotkey_status.is_active() {
            palette.emerald
        } else if state.hotkey_status.unavailable_reason().is_some() {
            palette.amber
        } else {
            palette.muted_ink
        },
        palette,
    );
    let mut shortcut_rows = vec![
        labeled_row(
            setting_label(
                "Push to talk",
                Some(
                    "Hold this key to speak without the wake phrase. Press twice quickly to type instead.",
                ),
                None,
                palette,
            ),
            vec![
                keycap(state.push_to_talk_shortcut.clone(), palette),
                form_button(
                    "settings-ptt-change",
                    "Change",
                    palette,
                    false,
                    false,
                    false,
                    actions.click(|this, _window, _cx| {
                        this.cycle_push_to_talk_shortcut();
                    }),
                ),
            ],
            palette,
        ),
        labeled_row(
            setting_label(
                "Double-Esc stop",
                Some(
                    "Press Esc twice to halt whatever Cue is doing. The Stop button on the pill always works too.",
                ),
                None,
                palette,
            ),
            vec![keycap("Esc", palette), keycap("Esc", palette), hotkey_badge],
            palette,
        ),
    ];
    if let Some(reason) = state.hotkey_status.unavailable_reason() {
        shortcut_rows.push(note_row(
            palette,
            Some(Icon::Info),
            Some(palette.amber),
            format!("Global shortcuts unavailable: {reason}. Allow Accessibility, then try again."),
        ));
        shortcut_rows.push(labeled_row(
            setting_label(
                "Keyboard shortcuts",
                Some("Esc twice and push to talk need Input Monitoring (or Accessibility). The Stop button still works."),
                Some(palette.amber),
                palette,
            ),
            vec![form_button(
                "settings-shortcuts-open",
                "Open Settings…",
                palette,
                false,
                false,
                false,
                actions.click(|this, _window, _cx| {
                    this.open_external_url(MACOS_ACCESSIBILITY_SETTINGS_URL.to_string());
                }),
            )],
            palette,
        ));
    }

    // ---- Sound
    let preview_button = form_button(
        "settings-chime-preview",
        "Preview",
        palette,
        false,
        false,
        false,
        actions.click(|this, _window, _cx| {
            this.play_tactile_cue(TactileCue::Done);
        }),
    );
    let sound_rows = vec![toggle_row(
        palette,
        "settings-tactile-cues",
        "Tactile Cue sounds",
        Some("Subtle sounds when Cue wakes, finishes a task or needs you to confirm."),
        None,
        state.tactile_cues_enabled,
        Some(preview_button),
        actions,
        |this, _window, _cx| {
            this.toggle_tactile_cues();
        },
    )];

    // ---- Speech recognition
    let stt = &state.stt_status;
    let (badge_text, is_local) = stt_badge(stt);
    let stt_detail = if is_local {
        "Speech is recognized on this Mac with on-device Whisper. Free and private.".to_string()
    } else {
        "Speech is recognized in the cloud with Whisper API. Add an OpenAI key for cloud speech, or install a local Whisper model.".to_string()
    };
    let mut speech_rows = vec![labeled_row(
        setting_label("Speech recognition", Some(&stt_detail), None, palette),
        vec![
            status_badge(
                badge_text,
                Some(if is_local { Icon::Check } else { Icon::Globe }),
                if is_local {
                    palette.emerald
                } else {
                    palette.amber
                },
                palette,
            ),
            form_button(
                "settings-stt-rescan",
                "Re-scan",
                palette,
                false,
                false,
                false,
                actions.click(|this, _window, _cx| {
                    this.refresh_stt_status();
                }),
            ),
        ],
        palette,
    )];
    if let Some(model_path) = stt.model_path.as_deref() {
        let model_name = std::path::Path::new(model_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(model_path);
        speech_rows.push(note_row(
            palette,
            Some(Icon::Info),
            None,
            format!("On-device model: {model_name}"),
        ));
    } else {
        let dir_hint = stt
            .models_dir
            .as_deref()
            .unwrap_or("~/Library/Application Support/Aere Cue/models");
        speech_rows.push(note_row(
            palette,
            Some(Icon::Info),
            None,
            format!("No local Whisper model found. Looked in {dir_hint}."),
        ));
    }

    div()
        .flex()
        .flex_col()
        .gap(px(18.0))
        .w_full()
        .child(page_header(SettingsSidebarPage::Voice, palette))
        .child(section_card("Wake word", None, palette, wake_rows))
        .child(section_card("Push-to-talk and stop", None, palette, shortcut_rows))
        .child(section_card("Sound", None, palette, sound_rows))
        .child(section_card(
            "Speech recognition",
            Some("Cue ignores talk meant for someone else, needs the wake phrase while media plays, and stops listening while the Mac is locked."),
            palette,
            speech_rows,
        ))
}

// ---------------------------------------------------------------------------
// Privacy & Safety page
// ---------------------------------------------------------------------------

fn hidden_apps_chips(apps: &[String], palette: ScribblePalette, actions: &AppActions) -> Div {
    if apps.is_empty() {
        return div()
            .text_size(px(11.5))
            .text_color(palette.muted_ink)
            .child("Nothing hidden yet. Bank and password manager sites are always hidden.");
    }
    let mut flow = div()
        .flex()
        .flex_row()
        .flex_wrap()
        .items_center()
        .gap(px(6.0));
    for app in apps {
        let name = app.clone();
        let is_site = app.contains('.');
        let remove_name = name.clone();
        let chip = div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(4.0))
            .pl(px(9.0))
            .pr(px(5.0))
            .py(px(4.0))
            .rounded(px(999.0))
            .bg(palette.ink.opacity(0.07))
            .border(px(0.5))
            .border_color(palette.ink.opacity(0.08))
            .when(is_site, |d| {
                d.child(icon(Icon::Globe, 10.0, palette.muted_ink))
            })
            .child(
                div()
                    .text_size(px(11.5))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(palette.ink)
                    .child(name),
            )
            .child(
                div()
                    .id(SharedString::from(format!("hidden-remove-{app}")))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_center()
                    .w(px(14.0))
                    .h(px(14.0))
                    .rounded(px(7.0))
                    .hover(|style| style.opacity(0.65))
                    .on_click(actions.click(move |_this, _window, _cx| {
                        SETTINGS_UI.with(|s| {
                            s.borrow_mut()
                                .hidden_apps
                                .retain(|entry| entry != &remove_name);
                        });
                    }))
                    .child(icon(Icon::X, 8.5, palette.muted_ink)),
            );
        flow = flow.child(chip);
    }
    flow
}

fn render_privacy_page(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let settings = &state.settings;
    let snapshot = SETTINGS_UI.with(|s| s.borrow().snapshot());

    // ---- Privacy
    let mut hidden_detail = "Left out of every screenshot, and Cue never acts in them. A site counts in any browser tab. Bank and password manager sites are always hidden.".to_string();
    if snapshot.last_redaction_count > 0 {
        hidden_detail.push_str(&format!(
            " Last screenshot: {} item(s) masked.",
            snapshot.last_redaction_count
        ));
    }

    let hidden_input_placeholder = "Hide another app or site (for example WhatsApp or mybank.com)";
    let hide_disabled = text_value(TextTarget::HiddenApp).trim().is_empty();
    let hidden_block = div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .px(px(14.0))
        .py(px(11.0))
        .child(setting_label(
            "Hidden apps and sites",
            Some(&hidden_detail),
            None,
            palette,
        ))
        .child(hidden_apps_chips(&snapshot.hidden_apps, palette, actions))
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(8.0))
                .child(text_field(
                    "hidden-app",
                    TextTarget::HiddenApp,
                    hidden_input_placeholder,
                    actions,
                    palette,
                    TextFieldSpec {
                        height: 30.0,
                        px: 9.0,
                        font_size: 12.0,
                        mono: false,
                        width: None,
                        radius: 8.0,
                    },
                ))
                .child(form_button(
                    "settings-hidden-add",
                    "Hide",
                    palette,
                    false,
                    hide_disabled,
                    false,
                    actions.click(|_this, window, cx| {
                        if add_hidden_app_from_input() {
                            TEXT_UI.with(|t| t.borrow_mut().active = None);
                            window.refresh();
                            cx.notify();
                        }
                    }),
                )),
        );

    let privacy_rows = vec![
        hidden_block,
        toggle_row(
            palette,
            "settings-stealth-share",
            "Hide Cue when sharing your screen",
            Some("Keeps the top bar and drawings out of Zoom, Meet and Discord shares."),
            None,
            snapshot.stealth_on_screen_share,
            None,
            actions,
            |_this, _window, _cx| {
                SETTINGS_UI.with(|s| {
                    let mut ui = s.borrow_mut();
                    ui.stealth_on_screen_share = !ui.stealth_on_screen_share;
                });
            },
        ),
        toggle_row(
            palette,
            "settings-remember-conversation",
            "Remember conversations after a restart",
            Some(
                "Your last 200 requests and Cue's answers, kept only on this Mac. New session in the menu clears them.",
            ),
            None,
            snapshot.remembers_conversation,
            None,
            actions,
            |_this, _window, _cx| {
                SETTINGS_UI.with(|s| {
                    let mut ui = s.borrow_mut();
                    ui.remembers_conversation = !ui.remembers_conversation;
                });
            },
        ),
    ];

    // ---- Safety
    let safety_rows = vec![
        toggle_row(
            palette,
            "settings-confirm-risky",
            "Confirm before risky actions",
            Some(
                "Asks you to allow it (click or say \u{201C}allow\u{201D}) before deleting, sending or running commands.",
            ),
            None,
            settings.confirm_risky_actions,
            None,
            actions,
            |this, _window, _cx| {
                this.toggle_confirm_risky_actions();
            },
        ),
        toggle_row(
            palette,
            "settings-live-dangerously",
            "I like to live dangerously",
            Some(LIVE_DANGEROUSLY_DETAIL),
            None,
            settings.live_dangerously,
            None,
            actions,
            |this, _window, _cx| {
                this.toggle_live_dangerously();
            },
        ),
        // The absolute checkout safeguard guarantee lives directly inside the toggle's
        // subtitle (LIVE_DANGEROUSLY_DETAIL), exactly like Swift — no extra banner box, so
        // `Show advanced` stays visible on first paint.
    ];

    let mut page = div()
        .flex()
        .flex_col()
        .gap(px(18.0))
        .w_full()
        .child(page_header(SettingsSidebarPage::Privacy, palette))
        .child(section_card(
            "Privacy",
            Some("Keys, card numbers and password fields are masked on this Mac before a screenshot is sent."),
            palette,
            privacy_rows,
        ))
        .child(section_card(
            "Safety",
            Some("After reading web or message content, Cue always asks first, also before opening a site you did not name."),
            palette,
            safety_rows,
        ));

    // ---- Show advanced → Automation
    page = page.child(advanced_toggle(
        palette,
        snapshot.show_advanced_privacy,
        actions,
        |_this, _window, _cx| {
            SETTINGS_UI.with(|s| {
                let mut ui = s.borrow_mut();
                ui.show_advanced_privacy = !ui.show_advanced_privacy;
            });
        },
    ));
    if snapshot.show_advanced_privacy {
        let automation_rows = vec![
            toggle_row(
                palette,
                "settings-shell-commands",
                "Terminal and AppleScript commands",
                Some(
                    "Lets Cue run shell and AppleScript steps. Each one still asks first. Cue's own app and tab shortcuts work either way.",
                ),
                None,
                snapshot.allow_shell_commands,
                None,
                actions,
                |_this, _window, _cx| {
                    SETTINGS_UI.with(|s| {
                        let mut ui = s.borrow_mut();
                        ui.allow_shell_commands = !ui.allow_shell_commands;
                    });
                },
            ),
            toggle_row(
                palette,
                "settings-background-mode",
                "Background mode",
                Some(
                    "Prefers background Accessibility actions and scripts, and puts your pointer back after a click.",
                ),
                None,
                snapshot.background_mode,
                None,
                actions,
                |_this, _window, _cx| {
                    SETTINGS_UI.with(|s| {
                        let mut ui = s.borrow_mut();
                        ui.background_mode = !ui.background_mode;
                    });
                },
            ),
            toggle_row(
                palette,
                "settings-browser-cdp",
                "Background browser control (CDP)",
                Some(
                    "Optional. Reads pages and opens links through the debugging port of Brave, Chrome or Arc, found on its own (port 9222 now). Clicks and typing still use the front window.",
                ),
                None,
                snapshot.browser_cdp,
                None,
                actions,
                |_this, _window, _cx| {
                    SETTINGS_UI.with(|s| {
                        let mut ui = s.borrow_mut();
                        ui.browser_cdp = !ui.browser_cdp;
                    });
                },
            ),
        ];
        page = page.child(section_card("Automation", None, palette, automation_rows));
    }
    page
}

// ---------------------------------------------------------------------------
// Permissions page
// ---------------------------------------------------------------------------

struct PermissionRowSpec<'a> {
    title: &'a str,
    detail: &'a str,
    detail_tint: Option<Hsla>,
    icon: Icon,
    granted: bool,
    action_title: &'a str,
    pane_url: &'a str,
}

fn permission_row(
    spec: PermissionRowSpec<'_>,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let tint = if spec.granted {
        palette.emerald
    } else {
        palette.amber
    };
    let pane_url = spec.pane_url.to_string();
    let trailing = if spec.granted {
        let pane_url = pane_url.clone();
        vec![
            status_badge("Allowed", Some(Icon::Check), palette.emerald, palette),
            div().child(
                div()
                    .id(SharedString::from(format!("perm-open-{}", spec.title)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_center()
                    .w(px(24.0))
                    .h(px(24.0))
                    .rounded(px(6.0))
                    .hover(move |style| style.bg(palette.card.opacity(0.7)))
                    .on_click(actions.click(move |this, _window, _cx| {
                        this.open_external_url(pane_url.clone());
                    }))
                    .child(icon(Icon::External, 14.0, palette.muted_ink)),
            ),
        ]
    } else {
        vec![form_button(
            SharedString::from(format!("perm-allow-{}", spec.title)),
            spec.action_title,
            palette,
            true,
            false,
            false,
            actions.click(move |this, _window, _cx| {
                this.open_external_url(pane_url.clone());
            }),
        )]
    };
    labeled_row(
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(10.0))
            .flex_1()
            .min_w_0()
            .child(row_icon(spec.icon, 28.0, tint))
            .child(setting_label(
                spec.title,
                Some(spec.detail),
                spec.detail_tint,
                palette,
            )),
        trailing,
        palette,
    )
}

fn render_permissions_page(
    app: &ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let state = &app.state;
    let perms = permission_snapshot(state);

    let needed_rows = vec![
        permission_row(
            PermissionRowSpec {
                title: "Microphone",
                detail: "Hears your wake phrase and commands on this Mac.",
                detail_tint: None,
                icon: Icon::Mic,
                granted: perms.microphone,
                action_title: microphone_action_title(perms.microphone, perms.microphone_denied),
                pane_url: MACOS_MICROPHONE_SETTINGS_URL,
            },
            palette,
            actions,
        ),
        permission_row(
            PermissionRowSpec {
                title: "Accessibility",
                detail: "Clicks, types, scrolls and reads labels for you.",
                detail_tint: None,
                icon: Icon::Hand,
                granted: perms.accessibility,
                action_title: permission_action_title(perms.accessibility),
                pane_url: MACOS_ACCESSIBILITY_SETTINGS_URL,
            },
            palette,
            actions,
        ),
        permission_row(
            PermissionRowSpec {
                title: "Screen Recording",
                detail: "Sees your screen, only when a task needs it.",
                detail_tint: None,
                icon: Icon::Screen,
                granted: perms.screen_recording,
                action_title: permission_action_title(perms.screen_recording),
                pane_url: MACOS_SCREEN_RECORDING_SETTINGS_URL,
            },
            palette,
            actions,
        ),
    ];

    let hotkey_granted = perms.input_monitoring;
    let optional_rows = vec![
        permission_row(
            PermissionRowSpec {
                title: "Keyboard shortcuts",
                detail: if hotkey_granted {
                    "Esc twice and push to talk are working."
                } else {
                    "Esc twice and push to talk need Input Monitoring (or Accessibility). The Stop button still works."
                },
                detail_tint: if hotkey_granted {
                    None
                } else {
                    Some(palette.amber)
                },
                icon: Icon::Keyboard,
                granted: hotkey_granted,
                action_title: "Allow…",
                pane_url: MACOS_INPUT_MONITORING_SETTINGS_URL,
            },
            palette,
            actions,
        ),
        labeled_row(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(10.0))
                .flex_1()
                .min_w_0()
                .child(row_icon(Icon::Globe, 28.0, palette.amber))
                .child(setting_label(
                    "Browser extension",
                    Some("Lets Cue use web pages through their buttons and fields, without moving your pointer."),
                    None,
                    palette,
                )),
            vec![form_button(
                "perm-extension-get",
                "Get the Extension",
                palette,
                false,
                false,
                false,
                actions.click(|this, _window, _cx| {
                    this.open_external_url(GITHUB_REPO_URL.to_string());
                }),
            )],
            palette,
        ),
    ];

    div()
        .flex()
        .flex_col()
        .gap(px(18.0))
        .w_full()
        .child(page_header(SettingsSidebarPage::Permissions, palette))
        .child(section_card(
            "Needed",
            Some("Status updates on its own after you change it in System Settings."),
            palette,
            needed_rows,
        ))
        .child(section_card("Optional", None, palette, optional_rows))
}

// ---------------------------------------------------------------------------
// MCP & Shortcuts page
// ---------------------------------------------------------------------------

fn code_box(palette: ScribblePalette, lines: &[&str]) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(0.0))
        .px(px(12.0))
        .py(px(10.0))
        .rounded(px(8.0))
        .bg(palette.paper)
        .border(px(ScribbleMetrics::HAIRLINE))
        .border_color(palette.ink_faint)
        .font_family("Menlo")
        .text_size(px(11.0))
        .line_height(px(16.5))
        .text_color(palette.ink)
        .children(lines.iter().map(|line| {
            div().child(if line.is_empty() {
                " ".to_string()
            } else {
                (*line).to_string()
            })
        }))
}

fn render_mcp_page(palette: ScribblePalette, actions: &AppActions) -> Div {
    let snapshot = SETTINGS_UI.with(|s| s.borrow().snapshot());

    let config_button = form_button(
        "settings-mcp-copy",
        if snapshot.copied_mcp {
            "Copied!"
        } else {
            "Copy Config"
        },
        palette,
        true,
        false,
        false,
        actions.click(|_this, _window, cx| {
            copy_feedback(MCP_CONFIG_JSON, CopyWhich::McpConfig, cx);
        }),
    );
    let stdio_button = form_button(
        "settings-mcp-stdio-copy",
        if snapshot.copied_stdio {
            "Copied!"
        } else {
            "Copy"
        },
        palette,
        false,
        false,
        false,
        actions.click(|_this, _window, cx| {
            copy_feedback(MCP_STDIO_COMMAND, CopyWhich::Stdio, cx);
        }),
    );
    let config_lines: Vec<&str> = MCP_CONFIG_JSON.lines().collect();

    let server_rows = vec![
        labeled_row(
            setting_label(
                "MCP server",
                Some("Lets Claude Code, Cursor or Codex drive Cue safely (Cue --mcp)."),
                None,
                palette,
            ),
            vec![config_button],
            palette,
        ),
        labeled_row(
            setting_label(
                "Stdio command",
                Some("Runs the Model Context Protocol server over stdin and stdout."),
                None,
                palette,
            ),
            vec![keycap(MCP_STDIO_COMMAND, palette), stdio_button],
            palette,
        ),
        div()
            .px(px(14.0))
            .pb(px(12.0))
            .pt(px(2.0))
            .child(code_box(palette, &config_lines)),
    ];

    let shortcut_rows = vec![
        labeled_row(
            setting_label(
                "Push to talk",
                Some("Press to talk and again to stop. Press twice quickly to type instead."),
                None,
                palette,
            ),
            vec![keycap("⌥ Space", palette)],
            palette,
        ),
        labeled_row(
            setting_label(
                "Stop",
                Some("Halts whatever Cue is doing. Esc twice and the Stop button always work too."),
                None,
                palette,
            ),
            vec![keycap("Esc", palette), keycap("Esc", palette)],
            palette,
        ),
        labeled_row(
            setting_label(
                "Type to Cue",
                Some("Opens the compact typing bar at the top of the screen."),
                None,
                palette,
            ),
            vec![keycap("⌥ Space ×2", palette)],
            palette,
        ),
    ];

    let protocol_rows = vec![
        labeled_row(
            setting_label(
                "Transport",
                Some("stdio — JSON-RPC 2.0 over stdin and stdout."),
                None,
                palette,
            ),
            vec![status_badge(
                format!("MCP {MCP_PROTOCOL_VERSION}"),
                None,
                palette.muted_ink,
                palette,
            )],
            palette,
        ),
        labeled_row(
            setting_label(
                "Safety",
                Some(
                    "Every MCP tool call passes through SafetyGate. Absolute checkout safeguards always apply.",
                ),
                None,
                palette,
            ),
            vec![status_badge(
                "Guarded",
                Some(Icon::Check),
                palette.emerald,
                palette,
            )],
            palette,
        ),
    ];

    div()
        .flex()
        .flex_col()
        .gap(px(18.0))
        .w_full()
        .child(page_header(SettingsSidebarPage::Mcp, palette))
        .child(section_card(
            "MCP server",
            Some("Paste this into your MCP client's configuration. Cue --mcp speaks JSON-RPC over stdio."),
            palette,
            server_rows,
        ))
        .child(section_card("Shortcuts", None, palette, shortcut_rows))
        .child(section_card("Protocol", None, palette, protocol_rows))
}

// ---------------------------------------------------------------------------
// About page
// ---------------------------------------------------------------------------

struct CreditRow {
    name: &'static str,
    detail: &'static str,
    licence: &'static str,
}

fn credit_rows() -> Vec<CreditRow> {
    vec![
        CreditRow {
            name: "Cue",
            detail: "Hands-free voice control for your Mac, rebuilt in Rust with GPUI.",
            licence: "MIT",
        },
        CreditRow {
            name: "GPUI",
            detail: "GPU-accelerated UI framework by Zed Industries.",
            licence: "Apache 2.0",
        },
        CreditRow {
            name: "Whisper",
            detail: "On-device speech recognition by OpenAI.",
            licence: "MIT",
        },
        CreditRow {
            name: "Rust",
            detail: "The systems language behind Cue's shared core and helpers.",
            licence: "MIT OR Apache-2.0",
        },
    ]
}

fn link_rows() -> Vec<(&'static str, &'static str, &'static str)> {
    vec![
        (
            "Source code",
            "Cue is open source on GitHub.",
            GITHUB_REPO_URL,
        ),
        (
            "Releases",
            "Release notes and downloads.",
            GITHUB_RELEASES_URL,
        ),
        (
            "Report a problem",
            "Copy diagnostics on the Activity page and paste them into an issue.",
            GITHUB_ISSUES_URL,
        ),
    ]
}

fn render_about_page(palette: ScribblePalette, actions: &AppActions) -> Div {
    let hero = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(16.0))
        .px(px(14.0))
        .py(px(6.0))
        .child(render_cue_mascot_at(CuePose::Done, palette, 72.0))
        .child(
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(px(4.0))
                .flex_1()
                .min_w_0()
                .child(serif_title("Cue", 24.0, palette.ink))
                .child(title_underline(palette, 68.0, 5.0, "about.title.underline"))
                .child(
                    div()
                        .pt(px(1.0))
                        .text_size(px(13.0))
                        .line_height(px(18.0))
                        .text_color(palette.muted_ink)
                        .child("Hands-free voice control for your Mac. Local speech, your own API key."),
                )
                .child(
                    div()
                        .font_family("Menlo")
                        .text_size(px(11.5))
                        .text_color(palette.muted_ink)
                        .child(format!("Version {APP_VERSION}")),
                ),
        );

    let mut links_rows = Vec::new();
    for (title, detail, url) in link_rows() {
        links_rows.push(labeled_row(
            setting_label(title, Some(detail), None, palette),
            vec![form_button(
                SharedString::from(format!("about-link-{title}")),
                "Open",
                palette,
                false,
                false,
                false,
                actions.click(move |this, _window, _cx| {
                    this.open_external_url(url.to_string());
                }),
            )],
            palette,
        ));
    }

    let mut credit_card_rows = Vec::new();
    for credit in credit_rows() {
        credit_card_rows.push(labeled_row(
            setting_label(credit.name, Some(credit.detail), None, palette),
            vec![status_badge(
                credit.licence,
                None,
                palette.muted_ink,
                palette,
            )],
            palette,
        ));
    }
    credit_card_rows.push(labeled_row(
        setting_label(
            "Licence texts",
            Some("The full licences ship inside Cue."),
            None,
            palette,
        ),
        vec![form_button(
            "about-show-licences",
            "Show in Finder",
            palette,
            false,
            true,
            false,
            |_, _, _| {},
        )],
        palette,
    ));

    div()
        .flex()
        .flex_col()
        .gap(px(18.0))
        .w_full()
        .child(section_card("", None, palette, vec![hero]))
        .child(section_card("Links", None, palette, links_rows))
        .child(section_card(
            "Credits and licences",
            Some("Aere Cue is open source under the MIT licence. Third-party licences are listed above."),
            palette,
            credit_card_rows,
        ))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidebar_order_matches_swift_layout() {
        let titles: Vec<&str> = sidebar_pages().into_iter().map(|p| p.title()).collect();
        assert_eq!(
            titles,
            vec![
                "General",
                "Voice",
                "Skills",
                "Model & Keys",
                "Permissions",
                "Privacy & Safety",
                "Local Models",
                "Activity",
                "About"
            ]
        );
        assert_eq!(
            SettingsSidebarPage::MAIN,
            [
                SettingsSidebarPage::General,
                SettingsSidebarPage::Voice,
                SettingsSidebarPage::Skills,
                SettingsSidebarPage::ModelKeys,
                SettingsSidebarPage::Permissions,
                SettingsSidebarPage::Privacy,
                SettingsSidebarPage::LocalModels
            ]
        );
        assert_eq!(
            SettingsSidebarPage::BOTTOM,
            [SettingsSidebarPage::Activity, SettingsSidebarPage::About]
        );
    }

    #[test]
    fn page_summaries_and_keys_are_stable() {
        assert_eq!(SettingsSidebarPage::General.key(), "general");
        assert_eq!(
            SettingsSidebarPage::Voice.summary(),
            "How Cue hears you and how it answers."
        );
        assert_eq!(
            SettingsSidebarPage::Permissions.summary(),
            "What macOS lets Cue do, and the browser extension."
        );
        assert_eq!(
            SettingsSidebarPage::Privacy.summary(),
            "What Cue can see, and when it asks first."
        );
        assert_eq!(
            SettingsSidebarPage::About.summary(),
            "Version, links, credits and licences."
        );
    }

    #[test]
    fn live_dangerously_copy_and_absolute_safeguard_notice_are_exact() {
        // Swift keeps the checkout safeguard guarantee in the toggle subtitle itself (no
        // extra alert banner), so `Show advanced` stays visible on first paint.
        assert_eq!(
            LIVE_DANGEROUSLY_DETAIL,
            "Removes routine safeguards and confirmations, including after web content. Checkout, payment, purchase, and financial transactions always remain an absolute safeguard."
        );
        for needle in [
            "Checkout",
            "payment",
            "purchase",
            "financial transactions",
            "always remain an absolute safeguard",
        ] {
            assert!(
                LIVE_DANGEROUSLY_DETAIL.contains(needle),
                "live-dangerously subtitle missing {needle:?}"
            );
        }
    }

    #[test]
    fn general_page_shortcut_copy_matches_swift() {
        assert_eq!(
            GENERAL_SHORTCUTS,
            [
                (
                    "Turn Cue on or off",
                    "On, it listens at once and until you turn it off. Off, everything stops and the microphone is off, for its name too.",
                    "⌥B",
                ),
                (
                    "Mute the microphone",
                    "While Cue is on. What it is doing goes on, and you can type.",
                    "⌥M",
                ),
                (
                    "Talk to Cue",
                    "Press to talk and again to stop. Press twice quickly to type instead.",
                    "⌥Space",
                ),
            ]
        );
        assert_eq!(
            ALWAYS_SHOW_COMMAND_BAR_DETAIL,
            "Keeps the compact type and voice bar at the top of the screen while Cue is idle, not while it is off. Click it to type. Drag it to move it; right-click it to put it back."
        );
    }

    #[test]
    fn sidebar_icons_match_swift_symbols() {
        let icons: Vec<Icon> = sidebar_pages().into_iter().map(|p| p.icon()).collect();
        assert_eq!(
            icons,
            vec![
                Icon::Gear,
                Icon::Waveform,
                Icon::Layers,
                Icon::Key,
                Icon::HandRaised,
                Icon::ShieldLock,
                Icon::Drive,
                Icon::ChartBar,
                Icon::Info,
            ]
        );
    }

    #[test]
    fn settings_destination_deep_links_to_the_right_page() {
        for (destination, expected_tab, expected_page) in [
            (
                SettingsDestination::General,
                SettingsTab::General,
                SettingsSidebarPage::General,
            ),
            (
                SettingsDestination::ModelKeys,
                SettingsTab::McpAndShortcuts,
                SettingsSidebarPage::ModelKeys,
            ),
            (
                SettingsDestination::Activity,
                SettingsTab::McpAndShortcuts,
                SettingsSidebarPage::Activity,
            ),
        ] {
            let mut state = CueAppState::default();
            state.set_settings_tab(SettingsTab::PrivacyAndSafety);
            open_settings_destination(&mut state, destination);
            assert_eq!(state.settings_tab, expected_tab);
            assert_eq!(resolve_active_page(state.settings_tab), expected_page);
        }
    }

    #[test]
    fn keychain_copy_uses_com_aere_cue_only() {
        assert_eq!(KEYCHAIN_SERVICE, "com.aere.cue");
        for provider in ModelProvider::ALL {
            let detail = provider_key_detail(provider);
            assert!(detail.contains("com.aere.cue"), "{detail}");
            assert!(detail.contains(provider.label()), "{detail}");
            assert!(
                detail.starts_with("Stored in your Keychain (com.aere.cue)"),
                "{detail}"
            );
        }
        assert_eq!(
            provider_placeholder(ModelProvider::Anthropic),
            "sk-ant-api03-..."
        );
        assert_eq!(provider_placeholder(ModelProvider::OpenAi), "sk-proj-...");
    }

    #[test]
    fn links_credits_and_mcp_config_are_aere_cue_only() {
        let links = link_rows();
        assert_eq!(links.len(), 3);
        for (_, _, url) in &links {
            assert!(url.starts_with("https://github.com/sskarz/cue-rs"));
        }
        assert_eq!(links[0].2, "https://github.com/sskarz/cue-rs");
        assert_eq!(links[1].2, "https://github.com/sskarz/cue-rs/releases");
        assert_eq!(links[2].2, "https://github.com/sskarz/cue-rs/issues");
        for credit in credit_rows() {
            assert!(!credit.name.is_empty());
            assert!(!credit.detail.is_empty());
            assert!(!credit.licence.is_empty());
        }
        assert_eq!(MCP_STDIO_COMMAND, "cue-gpui --mcp");
        let parsed: serde_json::Value = serde_json::from_str(MCP_CONFIG_JSON).unwrap();
        assert_eq!(
            parsed["mcpServers"]["cue"]["args"][0].as_str(),
            Some("--mcp")
        );
    }

    #[test]
    fn update_copy_matches_update_checker_states() {
        let palette = ScribblePalette::for_mode(ThemeMode::WarmPaper);
        let idle = update_copy(&UpdateCheckState::Idle, palette);
        assert_eq!(idle.title, "Update check");
        assert_eq!(idle.action, UpdateAction::Check);
        assert!(idle.badge.starts_with("Version "));

        let checking = update_copy(&UpdateCheckState::Checking, palette);
        assert_eq!(checking.action, UpdateAction::None);
        assert_eq!(checking.badge, "Checking…");

        let up_to_date = update_copy(
            &UpdateCheckState::UpToDate {
                current_version: "0.1.0-alpha.3".to_string(),
            },
            palette,
        );
        assert_eq!(up_to_date.title, "Cue is up to date");
        assert!(up_to_date.detail.contains("0.1.0-alpha.3"));

        let available = update_copy(
            &UpdateCheckState::UpdateAvailable {
                tag_name: "v0.2.0".to_string(),
                release_url: "https://github.com/sskarz/cue-rs/releases/tag/v0.2.0".to_string(),
                asset_name: "Cue.dmg".to_string(),
            },
            palette,
        );
        assert_eq!(available.title, "Update available: v0.2.0");
        assert_eq!(
            available.action,
            UpdateAction::Open("https://github.com/sskarz/cue-rs/releases/tag/v0.2.0".to_string())
        );
        assert_eq!(available.action_label, "Download");

        let failed = update_copy(&UpdateCheckState::Error("offline".to_string()), palette);
        assert_eq!(failed.title, "Update check failed");
        assert_eq!(failed.detail, "offline");
        assert_eq!(failed.action, UpdateAction::Check);
    }

    #[test]
    fn hidden_app_input_adds_trims_and_dedupes() {
        SETTINGS_UI.with(|s| {
            let mut ui = s.borrow_mut();
            ui.hidden_apps = vec!["Passwords".to_string()];
        });
        TEXT_UI.with(|t| t.borrow_mut().hidden_app = "  WhatsApp ".to_string());
        assert!(add_hidden_app_from_input());
        assert!(text_value(TextTarget::HiddenApp).is_empty());
        assert_eq!(
            SETTINGS_UI.with(|s| s.borrow().hidden_apps.clone()),
            vec!["Passwords".to_string(), "WhatsApp".to_string()]
        );

        // Case-insensitive duplicate is ignored.
        TEXT_UI.with(|t| t.borrow_mut().hidden_app = "passwords".to_string());
        assert!(add_hidden_app_from_input());
        assert_eq!(SETTINGS_UI.with(|s| s.borrow().hidden_apps.len()), 2);

        // Blank input does nothing.
        TEXT_UI.with(|t| t.borrow_mut().hidden_app = "   ".to_string());
        assert!(!add_hidden_app_from_input());
        assert_eq!(SETTINGS_UI.with(|s| s.borrow().hidden_apps.len()), 2);
    }

    #[test]
    fn permission_action_titles_match_swift_copy() {
        assert_eq!(permission_action_title(false), "Allow…");
        assert_eq!(permission_action_title(true), "Allowed");
        assert_eq!(microphone_action_title(false, false), "Allow…");
        assert_eq!(microphone_action_title(false, true), "Open Settings…");
        assert_eq!(microphone_action_title(true, true), "Allowed");
    }

    #[test]
    fn spending_limits_include_default_and_high_values() {
        assert!(SPENDING_LIMITS.contains(&25));
        assert!(SPENDING_LIMITS.contains(&5));
        assert!(SPENDING_LIMITS.contains(&100));
    }

    #[test]
    fn search_matches_titles_and_summaries() {
        assert!(SettingsSidebarPage::Privacy.matches_search("privacy"));
        assert!(SettingsSidebarPage::Voice.matches_search("hears"));
        assert!(!SettingsSidebarPage::About.matches_search("zzz-no-match"));
        assert!(SettingsSidebarPage::General.matches_search("  "));
    }

    #[test]
    fn provider_labels_and_models_are_covered() {
        for provider in ModelProvider::ALL {
            assert!(!provider_short_label(provider).is_empty());
            assert!(!provider_model_detail(provider).is_empty());
            assert!(!provider.models().is_empty());
        }
        assert_eq!(provider_short_label(ModelProvider::Google), "Gemini");
        assert_eq!(ModelProvider::Google.label(), "Google Gemini");
    }
}
