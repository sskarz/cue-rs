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
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cue_audio::cues::TactileCue;
use cue_core::{
    ActionKind, ActionStep, ConfigStore, CuePose, LlmClient, LlmMessage, LlmRequest,
    MCP_PROTOCOL_VERSION, Skill, StreamEvent, ThemeMode,
};
use futures::StreamExt;
use gpui::{
    Animation, AnimationExt, App, AppContext as _, Bounds, ClickEvent, ClipboardItem, Context, Div,
    ElementId, Entity, FillOptions, FocusHandle, FontWeight, Hsla, InteractiveElement,
    KeyDownEvent, LineCap, LineJoin, ParentElement, PathBuilder, PathStyle, Pixels, Point,
    ScrollHandle, SharedString, Stateful, StatefulInteractiveElement, StrokeOptions, Styled,
    TextAlign, Window, canvas, div, point, prelude::FluentBuilder, px,
};
use serde::{Deserialize, Serialize};

use crate::app_state::{
    CueAppState, InputField, ModelProvider, SettingsDestination, SettingsTab,
    current_utc_day_index, format_dollars,
};
use crate::confirm_card::checker_shadow_canvas;
use crate::mascot::render_cue_mascot_at;
use crate::theme::{ScribbleMetrics, ScribblePalette, scribble_pen, scribble_seed};
use crate::update_card::{render_update_card, render_update_settings_row};
use crate::{AppActions, ScribbleApp};

// ---------------------------------------------------------------------------
// Constants — canonical Aere Cue copy, links & licence metadata
// ---------------------------------------------------------------------------

/// macOS Keychain service used by `cue-platform` for every Aere Cue secret.
const KEYCHAIN_SERVICE: &str = "com.aere.cue";

/// Login-item label used by the macOS LaunchAgent and the Windows Run key value.
const LAUNCH_AT_LOGIN_LABEL: &str = "com.aere.cue";

/// Sibling settings file holding GPUI-only preferences that are not in `AppSettings`.
const SETTINGS_UI_FILE_NAME: &str = "settings_ui.json";

/// Learned SWM-Lite skills file stored beside `settings.json`.
const SWM_SKILLS_FILE_NAME: &str = "swm_skills.json";

/// Cap on text typed into any custom settings field.
const TEXT_FIELD_CHAR_LIMIT: usize = 260;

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
    ApiKey,
    OnboardingCallMe,
    OnboardingLocalModel,
    OnboardingLocalUrl,
    OnboardingLocalKey,
}

impl TextTarget {
    const COUNT: usize = 7;

    const fn index(self) -> usize {
        match self {
            Self::Search => 0,
            Self::HiddenApp => 1,
            Self::ApiKey => 2,
            Self::OnboardingCallMe => 3,
            Self::OnboardingLocalModel => 4,
            Self::OnboardingLocalUrl => 5,
            Self::OnboardingLocalKey => 6,
        }
    }
}

/// Cursor and selection state (in Unicode scalar / `char` indices) for any custom text field.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TextCursorState {
    pub(crate) cursor: usize,
    pub(crate) selection_anchor: Option<usize>,
}

/// Half-period of the blinking text caret (~530 ms ON, ~530 ms OFF — standard macOS cadence).
const CARET_BLINK_HALF_PERIOD_MS: u128 = 530;

pub(crate) fn caret_visible_at(elapsed_ms: u128) -> bool {
    (elapsed_ms / CARET_BLINK_HALF_PERIOD_MS).is_multiple_of(2)
}

pub(crate) fn char_to_byte(text: &str, char_idx: usize) -> usize {
    if char_idx == 0 {
        return 0;
    }
    text.char_indices()
        .nth(char_idx)
        .map(|(byte_idx, _)| byte_idx)
        .unwrap_or(text.len())
}

pub(crate) fn clamp_cursor_state(text: &str, state: &mut TextCursorState) {
    let len = text.chars().count();
    state.cursor = state.cursor.min(len);
    if let Some(anchor) = state.selection_anchor {
        let clamped = anchor.min(len);
        state.selection_anchor = (clamped != state.cursor).then_some(clamped);
    }
}

pub(crate) fn selected_char_range(text: &str, state: &TextCursorState) -> Option<(usize, usize)> {
    let len = text.chars().count();
    let cursor = state.cursor.min(len);
    let anchor = state.selection_anchor?.min(len);
    if anchor == cursor {
        None
    } else if anchor < cursor {
        Some((anchor, cursor))
    } else {
        Some((cursor, anchor))
    }
}

fn delete_selected_range(text: &mut String, state: &mut TextCursorState) -> bool {
    let Some((start, end)) = selected_char_range(text, state) else {
        state.selection_anchor = None;
        return false;
    };
    let start_byte = char_to_byte(text, start);
    let end_byte = char_to_byte(text, end);
    text.replace_range(start_byte..end_byte, "");
    state.cursor = start;
    state.selection_anchor = None;
    true
}

pub(crate) fn edit_insert(
    text: &mut String,
    state: &mut TextCursorState,
    addition: &str,
    strip_whitespace: bool,
    max_chars: usize,
) -> bool {
    clamp_cursor_state(text, state);
    let mut changed = delete_selected_range(text, state);
    let current_len = text.chars().count();
    let room = max_chars.saturating_sub(current_len);
    let filtered: String = addition
        .chars()
        .filter(|ch| !ch.is_control() && (!strip_whitespace || !ch.is_whitespace()))
        .take(room)
        .collect();
    if !filtered.is_empty() {
        let insert_at = char_to_byte(text, state.cursor);
        let added = filtered.chars().count();
        text.insert_str(insert_at, &filtered);
        state.cursor += added;
        changed = true;
    }
    changed
}

pub(crate) fn edit_backspace(text: &mut String, state: &mut TextCursorState) -> bool {
    clamp_cursor_state(text, state);
    if delete_selected_range(text, state) {
        return true;
    }
    if state.cursor == 0 {
        return false;
    }
    let remove_start = char_to_byte(text, state.cursor - 1);
    let remove_end = char_to_byte(text, state.cursor);
    text.replace_range(remove_start..remove_end, "");
    state.cursor -= 1;
    true
}

pub(crate) fn edit_delete_forward(text: &mut String, state: &mut TextCursorState) -> bool {
    clamp_cursor_state(text, state);
    if delete_selected_range(text, state) {
        return true;
    }
    let len = text.chars().count();
    if state.cursor >= len {
        return false;
    }
    let remove_start = char_to_byte(text, state.cursor);
    let remove_end = char_to_byte(text, state.cursor + 1);
    text.replace_range(remove_start..remove_end, "");
    true
}

pub(crate) fn edit_delete_to_line_start(text: &mut String, state: &mut TextCursorState) -> bool {
    clamp_cursor_state(text, state);
    if delete_selected_range(text, state) {
        return true;
    }
    if state.cursor == 0 {
        return false;
    }
    let end_byte = char_to_byte(text, state.cursor);
    text.replace_range(0..end_byte, "");
    state.cursor = 0;
    true
}

pub(crate) fn edit_move_left(text: &str, state: &mut TextCursorState, extend: bool) {
    clamp_cursor_state(text, state);
    if extend {
        if state.selection_anchor.is_none() {
            state.selection_anchor = Some(state.cursor);
        }
        state.cursor = state.cursor.saturating_sub(1);
        if state.selection_anchor == Some(state.cursor) {
            state.selection_anchor = None;
        }
    } else if let Some((start, _)) = selected_char_range(text, state) {
        state.cursor = start;
        state.selection_anchor = None;
    } else {
        state.cursor = state.cursor.saturating_sub(1);
    }
}

pub(crate) fn edit_move_right(text: &str, state: &mut TextCursorState, extend: bool) {
    clamp_cursor_state(text, state);
    let len = text.chars().count();
    if extend {
        if state.selection_anchor.is_none() {
            state.selection_anchor = Some(state.cursor);
        }
        state.cursor = (state.cursor + 1).min(len);
        if state.selection_anchor == Some(state.cursor) {
            state.selection_anchor = None;
        }
    } else if let Some((_, end)) = selected_char_range(text, state) {
        state.cursor = end;
        state.selection_anchor = None;
    } else {
        state.cursor = (state.cursor + 1).min(len);
    }
}

pub(crate) fn edit_move_home(text: &str, state: &mut TextCursorState, extend: bool) {
    clamp_cursor_state(text, state);
    if extend {
        if state.selection_anchor.is_none() {
            state.selection_anchor = Some(state.cursor);
        }
        state.cursor = 0;
        if state.selection_anchor == Some(state.cursor) {
            state.selection_anchor = None;
        }
    } else {
        state.cursor = 0;
        state.selection_anchor = None;
    }
}

pub(crate) fn edit_move_end(text: &str, state: &mut TextCursorState, extend: bool) {
    clamp_cursor_state(text, state);
    let len = text.chars().count();
    if extend {
        if state.selection_anchor.is_none() {
            state.selection_anchor = Some(state.cursor);
        }
        state.cursor = len;
        if state.selection_anchor == Some(state.cursor) {
            state.selection_anchor = None;
        }
    } else {
        state.cursor = len;
        state.selection_anchor = None;
    }
}

pub(crate) fn edit_select_all(text: &str, state: &mut TextCursorState) {
    let len = text.chars().count();
    state.cursor = len;
    state.selection_anchor = (len > 0).then_some(0);
}

pub(crate) fn edit_selected_text(text: &str, state: &TextCursorState) -> Option<String> {
    let (start, end) = selected_char_range(text, state)?;
    let start_byte = char_to_byte(text, start);
    let end_byte = char_to_byte(text, end);
    Some(text[start_byte..end_byte].to_string())
}

pub(crate) fn edit_cut_selected(text: &mut String, state: &mut TextCursorState) -> Option<String> {
    let copied = edit_selected_text(text, state)?;
    delete_selected_range(text, state);
    Some(copied)
}

pub(crate) struct TextUi {
    focus_handles: [Option<FocusHandle>; TextTarget::COUNT],
    cursors: [TextCursorState; TextTarget::COUNT],
    active: Option<TextTarget>,
    app: Option<Entity<ScribbleApp>>,
    caret_epoch: Instant,
    blink_timer_running: bool,
    search: String,
    hidden_app: String,
    api_key: String,
    call_me: String,
    local_url: String,
    local_model: String,
    local_key: String,
}

impl Default for TextUi {
    fn default() -> Self {
        Self {
            focus_handles: [const { None }; TextTarget::COUNT],
            cursors: [TextCursorState::default(); TextTarget::COUNT],
            active: None,
            app: None,
            caret_epoch: Instant::now(),
            blink_timer_running: false,
            search: String::new(),
            hidden_app: String::new(),
            // API key input lives canonically in `CueAppState::api_key_input`; this slot is only
            // here so the shared text-target APIs stay total.
            api_key: String::new(),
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
            TextTarget::ApiKey => &self.api_key,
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
            TextTarget::ApiKey => &mut self.api_key,
            TextTarget::OnboardingCallMe => &mut self.call_me,
            TextTarget::OnboardingLocalModel => &mut self.local_model,
            TextTarget::OnboardingLocalUrl => &mut self.local_url,
            TextTarget::OnboardingLocalKey => &mut self.local_key,
        }
    }

    fn cursor_state(&self, target: TextTarget) -> TextCursorState {
        self.cursors[target.index()]
    }

    fn cursor_state_mut(&mut self, target: TextTarget) -> &mut TextCursorState {
        &mut self.cursors[target.index()]
    }

    pub(crate) fn clear(&mut self, target: TextTarget) {
        self.value_mut(target).clear();
        self.cursors[target.index()] = TextCursorState::default();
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

pub(crate) fn reset_caret_blink() {
    TEXT_UI.with(|t| {
        t.borrow_mut().caret_epoch = Instant::now();
    });
}

pub(crate) fn caret_visible_now() -> bool {
    TEXT_UI.with(|t| caret_visible_at(t.borrow().caret_epoch.elapsed().as_millis()))
}

/// Starts a lightweight caret-blink repaint loop while any Settings or Onboarding text input is
/// focused. Exits immediately (zero idle CPU) as soon as focus leaves all text inputs.
pub(crate) fn ensure_caret_blink_timer(cx: &mut Context<ScribbleApp>) {
    let already_running = TEXT_UI.with(|t| {
        let mut ui = t.borrow_mut();
        ui.caret_epoch = Instant::now();
        if ui.blink_timer_running {
            true
        } else {
            ui.blink_timer_running = true;
            false
        }
    });
    if already_running {
        return;
    }
    cx.spawn(async move |this, cx| {
        loop {
            cx.background_executor()
                .timer(Duration::from_millis(CARET_BLINK_HALF_PERIOD_MS as u64))
                .await;
            let Ok(keep_going) = this.update(cx, |app, cx| {
                let any_focused = TEXT_UI.with(|t| t.borrow().active.is_some())
                    || app.state.focused_input == Some(InputField::SettingsApiKey);
                if !any_focused {
                    return false;
                }
                cx.notify();
                true
            }) else {
                break;
            };
            if !keep_going {
                break;
            }
        }
        TEXT_UI.with(|t| {
            t.borrow_mut().blink_timer_running = false;
        });
    })
    .detach();
}

/// Drops keyboard focus from any custom text field (no re-render needed).
pub(crate) fn blur_text_targets() {
    TEXT_UI.with(|t| {
        let mut ui = t.borrow_mut();
        ui.active = None;
        for cursor in &mut ui.cursors {
            cursor.selection_anchor = None;
        }
    });
}

/// Creates a dedicated focus handle for `target` on first use, places the caret at the end of its
/// text, starts the blinking caret timer, and moves window focus to it.
pub(crate) fn focus_text_target(
    target: TextTarget,
    window: &mut Window,
    cx: &mut Context<ScribbleApp>,
) {
    apply_saved_reduce_motion(cx);
    let api_key_len = cx.entity().read(cx).state.api_key_input.chars().count();
    TEXT_UI.with(|t| {
        let mut ui = t.borrow_mut();
        let idx = target.index();
        if ui.focus_handles[idx].is_none() {
            ui.focus_handles[idx] = Some(cx.focus_handle());
        }
        ui.app = Some(cx.entity());
        ui.active = Some(target);
        ui.caret_epoch = Instant::now();
        let len = if target == TextTarget::ApiKey {
            api_key_len
        } else {
            ui.value(target).chars().count()
        };
        ui.cursors[idx] = TextCursorState {
            cursor: len,
            selection_anchor: None,
        };
        if let Some(handle) = ui.focus_handles[idx].as_ref() {
            window.focus(handle, cx);
        }
    });
    ensure_caret_blink_timer(cx);
    cx.notify();
}

/// Renders a crisp 1.5 pt blinking cursor-red caret bar that stays in layout (toggling opacity
/// 1.0 ↔ 0.0) so surrounding text never jitters horizontally as it blinks.
fn blinking_caret_bar(font_size: f32, palette: ScribblePalette) -> Div {
    let visible = caret_visible_now();
    div()
        .flex_shrink_0()
        .w(px(1.5))
        .h(px((font_size + 2.5).max(12.0)))
        .rounded(px(0.75))
        .bg(palette.vermilion)
        .opacity(if visible { 1.0 } else { 0.0 })
}

/// Renders an editable single-line text value with selection highlight and a crisp blinking caret
/// positioned at `cursor`. Shared by every Settings and Onboarding text input.
pub(crate) fn render_editable_text(
    display_text: &str,
    placeholder: &str,
    focused: bool,
    cursor_state: TextCursorState,
    font_size: f32,
    palette: ScribblePalette,
) -> Div {
    let mut state = cursor_state;
    clamp_cursor_state(display_text, &mut state);

    let mut row = div()
        .flex()
        .flex_row()
        .items_center()
        .flex_1()
        .min_w_0()
        .overflow_hidden();

    if display_text.is_empty() {
        if focused {
            row = row.child(blinking_caret_bar(font_size, palette)).child(
                div()
                    .whitespace_nowrap()
                    .text_color(palette.muted_ink.opacity(0.55))
                    .child(placeholder.to_string()),
            );
        } else {
            row = row.child(
                div()
                    .whitespace_nowrap()
                    .text_color(palette.muted_ink)
                    .child(placeholder.to_string()),
            );
        }
        return row;
    }

    if !focused {
        return row.child(
            div()
                .whitespace_nowrap()
                .text_color(palette.ink)
                .child(display_text.to_string()),
        );
    }

    if let Some((sel_start, sel_end)) = selected_char_range(display_text, &state) {
        let b_start = char_to_byte(display_text, sel_start);
        let b_end = char_to_byte(display_text, sel_end);
        let pre = &display_text[..b_start];
        let sel = &display_text[b_start..b_end];
        let post = &display_text[b_end..];
        if !pre.is_empty() {
            row = row.child(
                div()
                    .whitespace_nowrap()
                    .text_color(palette.ink)
                    .child(pre.to_string()),
            );
        }
        if state.cursor == sel_start {
            row = row.child(blinking_caret_bar(font_size, palette));
        }
        row = row.child(
            div()
                .whitespace_nowrap()
                .rounded(px(2.0))
                .bg(palette.vermilion.opacity(0.22))
                .text_color(palette.ink)
                .child(sel.to_string()),
        );
        if state.cursor == sel_end {
            row = row.child(blinking_caret_bar(font_size, palette));
        }
        if !post.is_empty() {
            row = row.child(
                div()
                    .whitespace_nowrap()
                    .text_color(palette.ink)
                    .child(post.to_string()),
            );
        }
        return row;
    }

    let split = char_to_byte(display_text, state.cursor);
    let before = &display_text[..split];
    let after = &display_text[split..];
    if !before.is_empty() {
        row = row.child(
            div()
                .whitespace_nowrap()
                .text_color(palette.ink)
                .child(before.to_string()),
        );
    }
    row = row.child(blinking_caret_bar(font_size, palette));
    if !after.is_empty() {
        row = row.child(
            div()
                .whitespace_nowrap()
                .text_color(palette.ink)
                .child(after.to_string()),
        );
    }
    row
}

fn typed_text_from_event(event: &KeyDownEvent) -> Option<String> {
    let key = event.keystroke.key.as_str();
    if let Some(ch) = event.keystroke.key_char.as_deref() {
        if !ch.is_empty() && !ch.chars().all(char::is_control) {
            return Some(ch.to_string());
        }
        return None;
    }
    let mut chars = key.chars();
    match (chars.next(), chars.next()) {
        (Some(ch), None) if !ch.is_control() => Some(ch.to_string()),
        _ => None,
    }
}

/// Applies a keyboard event to `(text, cursor)` for standard single-line editing (typing,
/// Backspace, Delete, Left/Right, Home/End, Shift selection, Cmd+A/C/X/V). Returns
/// `(handled, text_changed, clipboard_write)`.
pub(crate) fn apply_text_key_event(
    text: &mut String,
    cursor: &mut TextCursorState,
    event: &KeyDownEvent,
    clipboard_text: Option<&str>,
    strip_whitespace: bool,
    max_chars: usize,
) -> (bool, bool, Option<String>) {
    let key = event.keystroke.key.as_str();
    let platform = event.keystroke.modifiers.platform || event.keystroke.modifiers.control;
    let shift = event.keystroke.modifiers.shift;
    let alt = event.keystroke.modifiers.alt;

    if platform && key.eq_ignore_ascii_case("a") {
        edit_select_all(text, cursor);
        return (true, false, None);
    }
    if platform && key.eq_ignore_ascii_case("c") {
        let copied = edit_selected_text(text, cursor);
        return (true, false, copied);
    }
    if platform && key.eq_ignore_ascii_case("x") {
        let cut = edit_cut_selected(text, cursor);
        let changed = cut.is_some();
        return (true, changed, cut);
    }
    if platform && key.eq_ignore_ascii_case("v") {
        let changed = clipboard_text
            .map(|clip| edit_insert(text, cursor, clip, strip_whitespace, max_chars))
            .unwrap_or(false);
        return (true, changed, None);
    }
    if platform && key == "left" {
        edit_move_home(text, cursor, shift);
        return (true, false, None);
    }
    if platform && key == "right" {
        edit_move_end(text, cursor, shift);
        return (true, false, None);
    }
    if platform && key == "backspace" {
        let changed = edit_delete_to_line_start(text, cursor);
        return (true, changed, None);
    }

    match key {
        "left" if !platform => {
            edit_move_left(text, cursor, shift);
            (true, false, None)
        }
        "right" if !platform => {
            edit_move_right(text, cursor, shift);
            (true, false, None)
        }
        "home" => {
            edit_move_home(text, cursor, shift);
            (true, false, None)
        }
        "end" => {
            edit_move_end(text, cursor, shift);
            (true, false, None)
        }
        "backspace" => {
            let changed = edit_backspace(text, cursor);
            (true, changed, None)
        }
        "delete" => {
            let changed = edit_delete_forward(text, cursor);
            (true, changed, None)
        }
        "space" if !platform && !alt => {
            if strip_whitespace {
                (true, false, None)
            } else {
                let changed = edit_insert(text, cursor, " ", false, max_chars);
                (true, changed, None)
            }
        }
        _ if !platform && !alt => {
            if let Some(typed) = typed_text_from_event(event) {
                let changed = edit_insert(text, cursor, &typed, strip_whitespace, max_chars);
                (true, changed, None)
            } else {
                (false, false, None)
            }
        }
        _ => (false, false, None),
    }
}

fn handle_text_key_down(
    expected_target: TextTarget,
    event: &KeyDownEvent,
    window: &mut Window,
    cx: &mut App,
) {
    let active = TEXT_UI.with(|t| t.borrow().active);
    if active != Some(expected_target) {
        return;
    }
    // Always consume key events while a custom text field is focused so the parent AuxWindow's
    // `ScribbleApp::on_key_down` never double-inserts characters or triggers global shortcuts.
    cx.stop_propagation();
    reset_caret_blink();

    let key = event.keystroke.key.as_str();
    let platform = event.keystroke.modifiers.platform || event.keystroke.modifiers.control;
    let clipboard = if platform && key.eq_ignore_ascii_case("v") {
        cx.read_from_clipboard().and_then(|item| item.text())
    } else {
        None
    };

    if expected_target == TextTarget::ApiKey {
        let entity = TEXT_UI.with(|t| t.borrow().app.clone());
        let Some(entity) = entity else {
            return;
        };
        if key == "escape" {
            blur_text_targets();
            cx.update_entity(&entity, |app, cx| {
                app.state.set_focused_input(None);
                cx.notify();
            });
            window.refresh();
            return;
        }
        if key == "enter" {
            blur_text_targets();
            cx.update_entity(&entity, |app, cx| {
                app.state.api_key_input = app.state.api_key_input.trim().to_string();
                app.state.show_api_key = false;
                app.state.set_focused_input(None);
                app.save_api_key();
                invalidate_keychain_cache();
                cx.notify();
            });
            window.refresh();
            return;
        }
        let mut cursor = TEXT_UI.with(|t| t.borrow().cursor_state(TextTarget::ApiKey));
        let (handled, _changed, copy_out) = cx.update_entity(&entity, |app, cx| {
            let result = apply_text_key_event(
                &mut app.state.api_key_input,
                &mut cursor,
                event,
                clipboard.as_deref(),
                true,
                TEXT_FIELD_CHAR_LIMIT,
            );
            if result.0 {
                cx.notify();
            }
            result
        });
        TEXT_UI.with(|t| {
            *t.borrow_mut().cursor_state_mut(TextTarget::ApiKey) = cursor;
        });
        if let Some(copied) = copy_out {
            cx.write_to_clipboard(ClipboardItem::new_string(copied));
        }
        if handled {
            window.refresh();
        }
        return;
    }

    if key == "escape" {
        blur_text_targets();
        window.refresh();
        return;
    }
    if key == "enter" {
        if expected_target == TextTarget::HiddenApp {
            let _ = add_hidden_app_from_input();
        }
        blur_text_targets();
        window.refresh();
        return;
    }

    let (handled, copy_out) = TEXT_UI.with(|t| {
        let mut ui = t.borrow_mut();
        let mut cursor = ui.cursor_state(expected_target);
        let value = ui.value_mut(expected_target);
        let (handled, _changed, copy_out) = apply_text_key_event(
            value,
            &mut cursor,
            event,
            clipboard.as_deref(),
            false,
            TEXT_FIELD_CHAR_LIMIT,
        );
        *ui.cursor_state_mut(expected_target) = cursor;
        (handled, copy_out)
    });
    if let Some(copied) = copy_out {
        cx.write_to_clipboard(ClipboardItem::new_string(copied));
    }
    if handled {
        window.refresh();
    }
}

fn default_hidden_apps() -> Vec<String> {
    // Swift `AppState.defaultHiddenApps` order.
    vec![
        "1Password".to_string(),
        "Passwords".to_string(),
        "Keychain Access".to_string(),
        "Bitwarden".to_string(),
        "Signal".to_string(),
    ]
}

/// Persisted GPUI settings preferences (stored in `settings_ui.json` beside `settings.json`).
///
/// `AppSettings` in `cue-core` carries the four core safety/theme fields; the remaining
/// Settings-window controls live here so every toggle survives a restart without duplicating
/// or clobbering `settings.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
struct SettingsUiPrefs {
    launch_at_login: bool,
    show_advanced_general: bool,
    show_advanced_privacy: bool,
    stealth_on_screen_share: bool,
    remembers_conversation: bool,
    allow_shell_commands: bool,
    background_mode: bool,
    browser_cdp: bool,
    hidden_apps: Vec<String>,
    reduce_motion: bool,
}

impl Default for SettingsUiPrefs {
    fn default() -> Self {
        Self {
            launch_at_login: false,
            show_advanced_general: false,
            show_advanced_privacy: false,
            stealth_on_screen_share: false,
            remembers_conversation: true,
            allow_shell_commands: true,
            background_mode: false,
            browser_cdp: false,
            hidden_apps: default_hidden_apps(),
            reduce_motion: false,
        }
    }
}

#[derive(Debug, Clone)]
struct SettingsSnapshot {
    launch_at_login: bool,
    launch_at_login_error: Option<String>,
    show_advanced_general: bool,
    show_advanced_privacy: bool,
    stealth_on_screen_share: bool,
    remembers_conversation: bool,
    allow_shell_commands: bool,
    background_mode: bool,
    browser_cdp: bool,
    hidden_apps: Vec<String>,
    swm_lite_enabled: bool,
    swm_lite_error: Option<String>,
    reduce_motion: bool,
    copied_mcp: bool,
    copied_stdio: bool,
    copied_diagnostics: bool,
    last_redaction_count: usize,
}

struct SettingsUi {
    /// Page chosen within the `SettingsTab::McpAndShortcuts` group (Permissions / MCP / About).
    bottom_page: SettingsSidebarPage,
    /// True once `settings_ui.json` and `settings.json`'s SWM-Lite flag have been read.
    loaded: bool,
    launch_at_login: bool,
    launch_at_login_error: Option<String>,
    show_advanced_general: bool,
    show_advanced_privacy: bool,
    stealth_on_screen_share: bool,
    remembers_conversation: bool,
    allow_shell_commands: bool,
    background_mode: bool,
    browser_cdp: bool,
    hidden_apps: Vec<String>,
    swm_lite_enabled: bool,
    swm_lite_error: Option<String>,
    reduce_motion: bool,
    /// The OS Reduce Motion value observed before Cue applied its own override.
    reduce_motion_baseline: Option<bool>,
    mcp_copied_until: Option<Instant>,
    stdio_copied_until: Option<Instant>,
    diagnostics_copied_until: Option<Instant>,
    last_redaction_count: usize,
    local_key_status_seen: Option<String>,
    keychain_present: [Option<bool>; 9],
    acp_cache: Option<Vec<cue_core::AcpDetectionStatus>>,
    override_env_key: bool,
    testing_api_provider: Option<ModelProvider>,
    permissions_refresh_running: bool,
    skills_message: Option<String>,
    api_key_deeplink_page: bool,
    sidebar_scroll: ScrollHandle,
    detail_scroll: ScrollHandle,
    last_rendered_page: Option<SettingsSidebarPage>,
}

impl Default for SettingsUi {
    fn default() -> Self {
        Self {
            bottom_page: SettingsSidebarPage::Permissions,
            loaded: false,
            launch_at_login: false,
            launch_at_login_error: None,
            show_advanced_general: false,
            show_advanced_privacy: false,
            stealth_on_screen_share: false,
            remembers_conversation: true,
            allow_shell_commands: true,
            background_mode: false,
            browser_cdp: false,
            hidden_apps: default_hidden_apps(),
            swm_lite_enabled: true,
            swm_lite_error: None,
            reduce_motion: false,
            reduce_motion_baseline: None,
            mcp_copied_until: None,
            stdio_copied_until: None,
            diagnostics_copied_until: None,
            last_redaction_count: 0,
            local_key_status_seen: None,
            keychain_present: [None; 9],
            acp_cache: None,
            override_env_key: false,
            testing_api_provider: None,
            permissions_refresh_running: false,
            skills_message: None,
            api_key_deeplink_page: false,
            sidebar_scroll: ScrollHandle::new(),
            detail_scroll: ScrollHandle::new(),
            last_rendered_page: None,
        }
    }
}

impl SettingsUi {
    fn snapshot(&self) -> SettingsSnapshot {
        let now = Instant::now();
        SettingsSnapshot {
            launch_at_login: self.launch_at_login,
            launch_at_login_error: self.launch_at_login_error.clone(),
            show_advanced_general: self.show_advanced_general,
            show_advanced_privacy: self.show_advanced_privacy,
            stealth_on_screen_share: self.stealth_on_screen_share,
            remembers_conversation: self.remembers_conversation,
            allow_shell_commands: self.allow_shell_commands,
            background_mode: self.background_mode,
            browser_cdp: self.browser_cdp,
            hidden_apps: self.hidden_apps.clone(),
            swm_lite_enabled: self.swm_lite_enabled,
            swm_lite_error: self.swm_lite_error.clone(),
            reduce_motion: self.reduce_motion,
            copied_mcp: self.mcp_copied_until.is_some_and(|t| now < t),
            copied_stdio: self.stdio_copied_until.is_some_and(|t| now < t),
            copied_diagnostics: self.diagnostics_copied_until.is_some_and(|t| now < t),
            last_redaction_count: self.last_redaction_count,
        }
    }

    fn to_prefs(&self) -> SettingsUiPrefs {
        SettingsUiPrefs {
            launch_at_login: self.launch_at_login,
            show_advanced_general: self.show_advanced_general,
            show_advanced_privacy: self.show_advanced_privacy,
            stealth_on_screen_share: self.stealth_on_screen_share,
            remembers_conversation: self.remembers_conversation,
            allow_shell_commands: self.allow_shell_commands,
            background_mode: self.background_mode,
            browser_cdp: self.browser_cdp,
            hidden_apps: self.hidden_apps.clone(),
            reduce_motion: self.reduce_motion,
        }
    }

    fn apply_prefs(&mut self, prefs: SettingsUiPrefs) {
        self.launch_at_login = prefs.launch_at_login;
        self.show_advanced_general = prefs.show_advanced_general;
        self.show_advanced_privacy = prefs.show_advanced_privacy;
        self.stealth_on_screen_share = prefs.stealth_on_screen_share;
        self.remembers_conversation = prefs.remembers_conversation;
        self.allow_shell_commands = prefs.allow_shell_commands;
        self.background_mode = prefs.background_mode;
        self.browser_cdp = prefs.browser_cdp;
        self.hidden_apps = prefs.hidden_apps;
        self.reduce_motion = prefs.reduce_motion;
    }
}

thread_local! {
    static SETTINGS_UI: RefCell<SettingsUi> = RefCell::new(SettingsUi::default());
    /// Test hook: redirects settings persistence to a temporary `settings.json` path.
    static SETTINGS_PATH_OVERRIDE: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
}

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn effective_settings_path() -> Option<PathBuf> {
    if let Some(path) = SETTINGS_PATH_OVERRIDE.with(|path| path.borrow().clone()) {
        return Some(path);
    }
    if cfg!(test) {
        // Never read or write the developer's real Application Support directory under tests.
        return None;
    }
    ConfigStore::default_settings_path().ok()
}

fn settings_ui_prefs_path(settings_path: &Path) -> PathBuf {
    settings_path.with_file_name(SETTINGS_UI_FILE_NAME)
}

fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("settings.json");
    let tmp_path = parent.join(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&tmp_path, bytes)?;
    #[cfg(target_os = "windows")]
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn load_settings_ui_prefs(path: &Path) -> SettingsUiPrefs {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_default(),
        Err(_) => SettingsUiPrefs::default(),
    }
}

fn save_settings_ui_prefs(path: &Path, prefs: &SettingsUiPrefs) -> std::io::Result<()> {
    let mut json =
        serde_json::to_vec_pretty(prefs).map_err(|err| std::io::Error::other(err.to_string()))?;
    json.push(b'\n');
    atomic_write_bytes(path, &json)
}

fn load_swm_lite_enabled_at(settings_path: &Path, env_override: Option<&str>) -> bool {
    let saved = ConfigStore::new(settings_path)
        .swm_lite_enabled()
        .ok()
        .flatten();
    cue_core::config::resolve_swm_lite_enabled(env_override, saved)
}

fn set_swm_lite_enabled_at(settings_path: &Path, enabled: bool) -> Result<(), String> {
    ConfigStore::new(settings_path)
        .set_swm_lite_enabled(Some(enabled))
        .map_err(|err| err.to_string())
}

fn ensure_settings_loaded() {
    SETTINGS_UI.with(|cell| {
        let mut ui = cell.borrow_mut();
        if ui.loaded {
            return;
        }
        ui.loaded = true;
        let Some(settings_path) = effective_settings_path() else {
            return;
        };
        let prefs = load_settings_ui_prefs(&settings_ui_prefs_path(&settings_path));
        ui.apply_prefs(prefs);
        let env_override = cue_core::config::resolve_env_var("CUE_SWM_LITE");
        ui.swm_lite_enabled = load_swm_lite_enabled_at(&settings_path, env_override.as_deref());
    });
}

fn persist_current_ui_prefs() {
    let Some(settings_path) = effective_settings_path() else {
        return;
    };
    let prefs = SETTINGS_UI.with(|cell| cell.borrow().to_prefs());
    let _ = save_settings_ui_prefs(&settings_ui_prefs_path(&settings_path), &prefs);
}

fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

#[allow(dead_code)]
fn launch_agent_plist(executable: &Path) -> String {
    let exe = xml_escape(&executable.to_string_lossy());
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
<plist version=\"1.0\">\n\
<dict>\n\
    <key>Label</key>\n\
    <string>{LAUNCH_AT_LOGIN_LABEL}</string>\n\
    <key>ProgramArguments</key>\n\
    <array>\n\
        <string>{exe}</string>\n\
    </array>\n\
    <key>RunAtLoad</key>\n\
    <true/>\n\
    <key>ProcessType</key>\n\
    <string>Interactive</string>\n\
</dict>\n\
</plist>\n"
    )
}

#[allow(dead_code)]
fn autostart_desktop_entry(executable: &Path) -> String {
    let exe = executable
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    format!(
        "[Desktop Entry]\n\
Type=Application\n\
Name=Aere Cue\n\
Comment=Hands-free voice control for your Mac\n\
Exec=\"{exe}\"\n\
Terminal=false\n\
X-GNOME-Autostart-enabled=true\n"
    )
}

#[cfg(target_os = "macos")]
fn current_uid() -> Option<String> {
    Command::new("id")
        .arg("-u")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .filter(|uid| !uid.is_empty())
}

/// Registers or removes the OS login item for Cue. In unit tests this is a no-op so tests never
/// touch the developer's real LaunchAgents / registry / autostart folder.
fn apply_launch_at_login(enabled: bool) -> Result<(), String> {
    if cfg!(test) {
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .ok_or_else(|| "HOME is not set".to_string())?;
        let plist = home
            .join("Library")
            .join("LaunchAgents")
            .join(format!("{LAUNCH_AT_LOGIN_LABEL}.plist"));
        if enabled {
            let executable = std::env::current_exe().map_err(|err| err.to_string())?;
            let parent = plist
                .parent()
                .ok_or_else(|| "LaunchAgents path has no parent".to_string())?;
            fs::create_dir_all(parent).map_err(|err| err.to_string())?;
            fs::write(&plist, launch_agent_plist(&executable)).map_err(|err| err.to_string())?;
            if let Some(uid) = current_uid() {
                let _ = Command::new("launchctl")
                    .args(["bootstrap", &format!("gui/{uid}"), &plist.to_string_lossy()])
                    .status();
            }
        } else {
            if let Some(uid) = current_uid() {
                let _ = Command::new("launchctl")
                    .args(["bootout", &format!("gui/{uid}/{LAUNCH_AT_LOGIN_LABEL}")])
                    .status();
            }
            match fs::remove_file(&plist) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.to_string()),
            }
        }
        Ok(())
    }
    #[cfg(target_os = "windows")]
    {
        let executable = std::env::current_exe().map_err(|err| err.to_string())?;
        let run_key = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
        let status = if enabled {
            Command::new("reg")
                .args([
                    "add",
                    run_key,
                    "/v",
                    LAUNCH_AT_LOGIN_LABEL,
                    "/t",
                    "REG_SZ",
                    "/d",
                    &format!("\"{}\"", executable.display()),
                    "/f",
                ])
                .status()
                .map_err(|err| err.to_string())?
        } else {
            Command::new("reg")
                .args(["delete", run_key, "/v", LAUNCH_AT_LOGIN_LABEL, "/f"])
                .status()
                .map_err(|err| err.to_string())?
        };
        if status.success() {
            Ok(())
        } else {
            Err(format!("reg exited with status {status}"))
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let config_dir = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .map(|home| home.join(".config"))
            })
            .ok_or_else(|| "neither XDG_CONFIG_HOME nor HOME is set".to_string())?;
        let entry = config_dir.join("autostart").join("aere-cue.desktop");
        if enabled {
            let executable = std::env::current_exe().map_err(|err| err.to_string())?;
            let parent = entry
                .parent()
                .ok_or_else(|| "autostart path has no parent".to_string())?;
            fs::create_dir_all(parent).map_err(|err| err.to_string())?;
            fs::write(&entry, autostart_desktop_entry(&executable))
                .map_err(|err| err.to_string())?;
        } else {
            match fs::remove_file(&entry) {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.to_string()),
            }
        }
        Ok(())
    }
}

pub(crate) fn launch_at_login_enabled() -> bool {
    ensure_settings_loaded();
    SETTINGS_UI.with(|s| s.borrow().launch_at_login)
}

pub(crate) fn set_launch_at_login(enabled: bool) {
    let previous = launch_at_login_enabled();
    let result = apply_launch_at_login(enabled);
    let (effective, error) = match result {
        Ok(()) => (enabled, None),
        Err(err) => (previous, Some(err)),
    };
    SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        ui.launch_at_login = effective;
        ui.launch_at_login_error = error;
    });
    persist_current_ui_prefs();
}

fn swm_lite_enabled() -> bool {
    ensure_settings_loaded();
    SETTINGS_UI.with(|s| s.borrow().swm_lite_enabled)
}

fn toggle_swm_lite_enabled() {
    ensure_settings_loaded();
    let next = !swm_lite_enabled();
    let Some(settings_path) = effective_settings_path() else {
        SETTINGS_UI.with(|s| {
            let mut ui = s.borrow_mut();
            ui.swm_lite_enabled = next;
            ui.swm_lite_error = None;
        });
        return;
    };
    match set_swm_lite_enabled_at(&settings_path, next) {
        Ok(()) => {
            let env_override = cue_core::config::resolve_env_var("CUE_SWM_LITE");
            let effective = load_swm_lite_enabled_at(&settings_path, env_override.as_deref());
            SETTINGS_UI.with(|s| {
                let mut ui = s.borrow_mut();
                ui.swm_lite_enabled = effective;
                ui.swm_lite_error = if effective != next {
                    Some("Saved, but CUE_SWM_LITE overrides it while set.".to_string())
                } else {
                    None
                };
            });
        }
        Err(err) => {
            SETTINGS_UI.with(|s| {
                s.borrow_mut().swm_lite_error =
                    Some(format!("Could not save SWM-Lite setting: {err}"));
            });
        }
    }
}

fn remove_hidden_app(name: &str) {
    SETTINGS_UI.with(|s| {
        s.borrow_mut().hidden_apps.retain(|entry| entry != name);
    });
    persist_current_ui_prefs();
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
    persist_current_ui_prefs();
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
            CopyWhich::Diagnostics => ui.diagnostics_copied_until = Some(until),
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
                if ui.diagnostics_copied_until.is_some_and(|t| now >= t) {
                    ui.diagnostics_copied_until = None;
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
    Diagnostics,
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

/// Wobbly `paper` text field backed by the per-target custom-focus key handler, with a crisp
/// blinking caret and full cursor/selection editing.
pub(crate) fn text_field(
    id: &'static str,
    target: TextTarget,
    placeholder: &str,
    actions: &AppActions,
    palette: ScribblePalette,
    spec: TextFieldSpec,
) -> Stateful<Div> {
    let (value, focused, cursor_state, focus_handle) = TEXT_UI.with(|t| {
        let ui = t.borrow();
        (
            ui.value(target).to_string(),
            ui.active == Some(target),
            ui.cursor_state(target),
            ui.focus_handles[target.index()].clone(),
        )
    });
    let content = render_editable_text(
        &value,
        placeholder,
        focused,
        cursor_state,
        spec.font_size,
        palette,
    )
    .when(spec.mono, |d| d.font_family("Menlo"));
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
        .border(px(if focused {
            1.5
        } else {
            ScribbleMetrics::HAIRLINE
        }))
        .border_color(if focused {
            palette.vermilion
        } else {
            palette.ink_faint.opacity(0.75)
        })
        .overflow_hidden()
        .text_size(px(spec.font_size))
        .line_height(px(spec.height - 2.0))
        .on_click(actions.click(move |this, window, cx| {
            this.state.set_focused_input(None);
            focus_text_target(target, window, cx);
        }))
        .child(content);
    field = match spec.width {
        Some(w) => field.w(px(w)),
        None => field.flex_1(),
    };
    if let Some(handle) = focus_handle {
        field
            .track_focus(&handle)
            .on_key_down(move |event, window, cx| handle_text_key_down(target, event, window, cx))
    } else {
        field
    }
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

fn invalidate_keychain_cache() {
    SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        ui.keychain_present = [None; 9];
        ui.acp_cache = None;
        ui.override_env_key = false;
    });
}

fn sync_api_key_status_cache(status: Option<&str>) {
    SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        if ui.local_key_status_seen.as_deref() != status {
            ui.local_key_status_seen = status.map(str::to_string);
            // The runtime just reported a key save/remove/check result; re-read Keychain
            // presence on the next render so Keychain vs shell environment stays accurate.
            ui.keychain_present = [None; 9];
            ui.acp_cache = None;
        }
    });
}

/// Applies Cue's persisted Reduce Motion preference while preserving an OS-level Reduce Motion
/// setting (if the Mac already asks for reduced motion, toggling ours off never disables it).
fn apply_reduce_motion_pref(cx: &mut Context<ScribbleApp>, pref: bool) {
    let baseline = SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        *ui.reduce_motion_baseline
            .get_or_insert_with(|| cx.reduce_motion())
    });
    cx.set_reduce_motion(baseline || pref);
}

fn apply_saved_reduce_motion(cx: &mut Context<ScribbleApp>) {
    ensure_settings_loaded();
    let pref = SETTINGS_UI.with(|s| s.borrow().reduce_motion);
    apply_reduce_motion_pref(cx, pref);
}

fn toggle_reduce_motion(cx: &mut Context<ScribbleApp>) {
    ensure_settings_loaded();
    let next = SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        ui.reduce_motion = !ui.reduce_motion;
        ui.reduce_motion
    });
    apply_reduce_motion_pref(cx, next);
    persist_current_ui_prefs();
}

fn reduced_motion_active(app: &ScribbleApp) -> bool {
    app.reduce_motion || SETTINGS_UI.with(|s| s.borrow().reduce_motion)
}

/// Polls native permission state once a second while the Permissions page is open, so grants
/// made in System Settings show up without reopening the window.
fn start_permissions_live_refresh(cx: &mut Context<ScribbleApp>) {
    let already_running = SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        if ui.permissions_refresh_running {
            true
        } else {
            ui.permissions_refresh_running = true;
            false
        }
    });
    if already_running {
        return;
    }
    cx.spawn(async move |this, cx| {
        let mut last: Option<PermissionSnapshot> = None;
        loop {
            cx.background_executor()
                .timer(Duration::from_millis(1000))
                .await;
            let Ok(keep_going) = this.update(cx, |app, cx| {
                let page = resolve_active_page(app.state.settings_tab);
                let settings_open = cx
                    .windows()
                    .iter()
                    .any(|handle| handle.downcast::<crate::SettingsWindow>().is_some());
                if page != SettingsSidebarPage::Permissions || !settings_open {
                    return false;
                }
                let snapshot = permission_snapshot(&app.state);
                if last.as_ref() != Some(&snapshot) {
                    last = Some(snapshot);
                    cx.notify();
                }
                true
            }) else {
                break;
            };
            if !keep_going {
                break;
            }
        }
        SETTINGS_UI.with(|s| s.borrow_mut().permissions_refresh_running = false);
    })
    .detach();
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
    this.state.set_focused_input(None);
    SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        ui.bottom_page = page;
        ui.api_key_deeplink_page = false;
        ui.override_env_key = false;
        ui.detail_scroll.set_offset(point(px(0.0), px(0.0)));
    });
    TEXT_UI.with(|t| {
        let mut ui = t.borrow_mut();
        ui.active = None;
        ui.clear(TextTarget::Search);
    });
    apply_saved_reduce_motion(cx);
    if page == SettingsSidebarPage::Permissions {
        start_permissions_live_refresh(cx);
    }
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
        let mut ui = s.borrow_mut();
        ui.bottom_page = page;
        ui.api_key_deeplink_page = false;
        ui.override_env_key = false;
        ui.detail_scroll.set_offset(point(px(0.0), px(0.0)));
    });
    TEXT_UI.with(|t| {
        let mut ui = t.borrow_mut();
        ui.active = None;
        ui.clear(TextTarget::Search);
    });
}

/// Renders the 1:1 Scribble Settings window: 224 pt sidebar, 1.1 pt `inkFaint` divider and
/// the active page over the Warm Paper / Chalk on Slate dot-grid canvas.
pub fn render_settings_view(app: &ScribbleApp, actions: &AppActions) -> Div {
    ensure_settings_loaded();
    sync_api_key_status_cache(app.state.api_key_status.as_deref());
    let palette = ScribblePalette::for_mode(app.state.settings.theme);
    // Onboarding's "Add API key" deep link focuses the API field on the General tab; land on
    // Model & Keys, which is where the field actually lives, and stay there after saving until
    // the user chooses another page.
    let api_key_deeplink = app.state.settings_tab == SettingsTab::General
        && app.state.focused_input == Some(InputField::SettingsApiKey);
    if api_key_deeplink {
        SETTINGS_UI.with(|s| s.borrow_mut().api_key_deeplink_page = true);
    }
    let active = if SETTINGS_UI.with(|s| s.borrow().api_key_deeplink_page)
        && app.state.settings_tab == SettingsTab::General
    {
        SettingsSidebarPage::ModelKeys
    } else {
        resolve_active_page(app.state.settings_tab)
    };

    let detail_scroll = SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        if ui.last_rendered_page != Some(active) {
            ui.last_rendered_page = Some(active);
            ui.detail_scroll.set_offset(point(px(0.0), px(0.0)));
        }
        ui.detail_scroll.clone()
    });

    let page = match active {
        SettingsSidebarPage::General => render_general_page(app, palette, actions),
        SettingsSidebarPage::Voice => render_voice_page(app, palette, actions),
        SettingsSidebarPage::Skills => render_skills_page(palette, actions),
        SettingsSidebarPage::ModelKeys => render_model_keys_page(app, palette, actions),
        SettingsSidebarPage::Permissions => render_permissions_page(app, palette, actions),
        SettingsSidebarPage::Privacy => render_privacy_page(app, palette, actions),
        SettingsSidebarPage::LocalModels => render_local_models_page(app, palette, actions),
        SettingsSidebarPage::Activity => render_activity_page(app, palette, actions),
        SettingsSidebarPage::Mcp => render_mcp_page(palette, actions),
        SettingsSidebarPage::About => render_about_page(app, palette, actions),
    };
    let page = if reduced_motion_active(app) {
        div().w_full().child(page)
    } else {
        page_fade(format!("settings-page-{}", active.key()), page)
    };

    div()
        .relative()
        .flex()
        .flex_row()
        .w_full()
        .h_full()
        .min_h(px(0.0))
        .overflow_hidden()
        .bg(palette.paper)
        .child(dot_grid(palette))
        // Sidebar (224 pt, independently scrollable page list)
        .child(render_sidebar(active, palette, actions))
        // 1.1 pt inkFaint vertical divider
        .child(
            div()
                .flex_shrink_0()
                .w(px(ScribbleMetrics::HAIRLINE))
                .h_full()
                .bg(palette.ink_faint),
        )
        // Detail page (min width 480, independently scrollable with ScrollHandle)
        .child(
            div()
                .id("settings-detail-scroll")
                .flex()
                .flex_col()
                .flex_1()
                .min_w(px(480.0))
                .h_full()
                .min_h(px(0.0))
                .overflow_y_scroll()
                .track_scroll(&detail_scroll)
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .flex_shrink_0()
                        .w_full()
                        .px(px(26.0))
                        .pt(px(20.0))
                        .pb(px(26.0))
                        .child(page),
                ),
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

    let sidebar_scroll = SETTINGS_UI.with(|s| s.borrow().sidebar_scroll.clone());
    div()
        .flex_shrink_0()
        .w(px(224.0))
        .h_full()
        .min_h(px(0.0))
        .flex()
        .flex_col()
        .gap(px(10.0))
        .pt(px(10.0))
        // Brand row: CueMark 32 resting, “Cue” serif 18, “Settings” mono 10
        .child(
            div()
                .flex_shrink_0()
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
        .child(div().flex_shrink_0().child(render_sidebar_search(
            &query,
            search_focused,
            palette,
            actions,
        )))
        // Independently scrollable page list
        .child(
            div()
                .id("settings-sidebar-scroll")
                .flex()
                .flex_col()
                .flex_1()
                .min_h(px(0.0))
                .overflow_y_scroll()
                .track_scroll(&sidebar_scroll)
                .child(div().flex().flex_col().flex_shrink_0().child(list)),
        )
}

fn render_sidebar_search(
    query: &str,
    search_focused: bool,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let (cursor_state, focus_handle) = TEXT_UI.with(|t| {
        let ui = t.borrow();
        (
            ui.cursor_state(TextTarget::Search),
            ui.focus_handles[TextTarget::Search.index()].clone(),
        )
    });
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
            render_editable_text(query, "Search", search_focused, cursor_state, 12.5, palette)
                .text_size(px(12.5))
                .line_height(px(16.0)),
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
    let field = if let Some(handle) = focus_handle {
        field.track_focus(&handle).on_key_down(|event, window, cx| {
            handle_text_key_down(TextTarget::Search, event, window, cx)
        })
    } else {
        field
    };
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

fn cached_acp_status(agent: cue_core::AcpAgentKind) -> cue_core::AcpDetectionStatus {
    if cfg!(test) {
        return cue_core::AcpDetectionStatus {
            agent,
            installed: false,
            executable_path: None,
            transport: None,
            install_hint: agent.install_hint(),
        };
    }
    SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        let list = ui
            .acp_cache
            .get_or_insert_with(cue_core::discover_all_agents);
        list.iter()
            .find(|entry| entry.agent == agent)
            .cloned()
            .unwrap_or_else(|| cue_core::discover_agent(agent))
    })
}

fn provider_placeholder(provider: ModelProvider) -> &'static str {
    match provider {
        ModelProvider::OpenRouter => "sk-or-v1-…",
        ModelProvider::Anthropic => "sk-ant-api03-...",
        ModelProvider::OpenAi => "sk-proj-...",
        ModelProvider::Google => "AIza...",
        ModelProvider::LocalOllama => "Only if your server requires one",
        ModelProvider::ClaudeCode
        | ModelProvider::Codex
        | ModelProvider::Antigravity
        | ModelProvider::OpenCode => "No API key required (uses your subscription)",
    }
}

fn provider_key_detail(provider: ModelProvider) -> String {
    if let Some(agent) = provider.acp_agent() {
        return format!("{} — no API key required.", agent.subscription_note());
    }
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
        ModelProvider::ClaudeCode => "Uses your Claude Code subscription via ACP.",
        ModelProvider::Codex => "Uses your Codex subscription via ACP / app-server.",
        ModelProvider::Antigravity => "Uses your Antigravity (AGY) subscription via ACP.",
        ModelProvider::OpenCode => "Uses your OpenCode subscription via ACP.",
    }
}

fn provider_short_label(provider: ModelProvider) -> &'static str {
    match provider {
        ModelProvider::OpenRouter => "OpenRouter",
        ModelProvider::Anthropic => "Anthropic",
        ModelProvider::OpenAi => "OpenAI",
        ModelProvider::Google => "Gemini",
        ModelProvider::LocalOllama => "Local",
        ModelProvider::ClaudeCode => "Claude Code",
        ModelProvider::Codex => "Codex",
        ModelProvider::Antigravity => "Antigravity",
        ModelProvider::OpenCode => "OpenCode",
    }
}

const SPENDING_LIMITS: [u32; 5] = [5, 10, 25, 50, 100];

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
                        if this.state.provider != item {
                            blur_text_targets();
                            this.state.set_focused_input(None);
                            this.state.api_key_input.clear();
                            this.state.show_api_key = false;
                            this.state.api_key_status = None;
                            invalidate_keychain_cache();
                            this.select_provider(item);
                        }
                    }),
                ))
            })
            .collect(),
    );
    let acp_chips = segmented_control(
        ModelProvider::ACP_PROVIDERS
            .into_iter()
            .map(|item| {
                let installed = item
                    .acp_agent()
                    .is_some_and(|agent| cached_acp_status(agent).installed);
                let chip_label = if installed {
                    format!("{} ✓", provider_short_label(item))
                } else {
                    provider_short_label(item).to_string()
                };
                chip_slot(picker_chip(
                    SharedString::from(format!("settings-provider-{}", item.label())),
                    chip_label,
                    item == provider,
                    false,
                    palette,
                    actions.click(move |this, _window, _cx| {
                        if this.state.provider != item {
                            blur_text_targets();
                            this.state.set_focused_input(None);
                            this.state.api_key_input.clear();
                            this.state.show_api_key = false;
                            this.state.api_key_status = None;
                            invalidate_keychain_cache();
                            this.select_provider(item);
                        }
                    }),
                ))
            })
            .collect(),
    );
    let mut rows = vec![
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
                "Agent Subscriptions (ACP)",
                Some("Run Cue with your existing CLI subscription — no API key required."),
                None,
                palette,
            ))
            .child(acp_chips),
    ];
    if !provider.is_acp() {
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
        rows.push(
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
        );
    }
    rows
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApiKeyStatusKind {
    Success,
    Warning,
    Info,
}

fn api_key_status_kind(status: &str) -> ApiKeyStatusKind {
    let lower = status.trim().to_ascii_lowercase();
    if lower.contains("failed")
        || lower.contains("failure")
        || lower.contains("could not")
        || lower.contains("unable")
        || lower.contains("error")
        || lower.contains("invalid")
        || lower.contains("missing")
        || lower.contains("no ")
        || lower.starts_with("enter a non-empty")
    {
        ApiKeyStatusKind::Warning
    } else if lower.contains("passed")
        || lower.starts_with("saved")
        || lower.starts_with("removed")
        || lower.contains("configured")
        || lower.contains("loaded from shell environment")
    {
        ApiKeyStatusKind::Success
    } else {
        ApiKeyStatusKind::Info
    }
}

fn provider_env_var_name(provider: ModelProvider) -> Option<&'static str> {
    match provider {
        ModelProvider::OpenRouter => Some("OPENROUTER_API_KEY"),
        ModelProvider::Anthropic => Some("ANTHROPIC_API_KEY"),
        ModelProvider::OpenAi => Some("OPENAI_API_KEY"),
        ModelProvider::Google => Some("GEMINI_API_KEY"),
        ModelProvider::LocalOllama
        | ModelProvider::ClaudeCode
        | ModelProvider::Codex
        | ModelProvider::Antigravity
        | ModelProvider::OpenCode => None,
    }
}

fn resolve_api_key_for_test(
    provider: ModelProvider,
    typed_key: &str,
    stored_key: Option<String>,
    env_value: Option<String>,
) -> Option<String> {
    if provider.is_acp() {
        return Some(String::new());
    }
    let typed = typed_key.trim();
    if !typed.is_empty() {
        return Some(typed.to_string());
    }
    if let Some(stored) = stored_key.filter(|value| !value.trim().is_empty()) {
        return Some(stored.trim().to_string());
    }
    if let Some(env_value) = env_value.filter(|value| !value.trim().is_empty()) {
        return Some(env_value.trim().to_string());
    }
    // Local OpenAI-compatible servers (Ollama, LM Studio) usually need no key at all.
    (provider == ModelProvider::LocalOllama).then(String::new)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ApiKeySource {
    Keychain,
    Environment,
    None,
}

const fn provider_index(provider: ModelProvider) -> usize {
    match provider {
        ModelProvider::OpenRouter => 0,
        ModelProvider::Anthropic => 1,
        ModelProvider::OpenAi => 2,
        ModelProvider::Google => 3,
        ModelProvider::LocalOllama => 4,
        ModelProvider::ClaudeCode => 5,
        ModelProvider::Codex => 6,
        ModelProvider::Antigravity => 7,
        ModelProvider::OpenCode => 8,
    }
}

fn keychain_secret_for(provider: ModelProvider) -> Option<String> {
    if cfg!(test) {
        return None;
    }
    let backend = cue_platform::default_backend();
    backend
        .get_secret(crate::runtime::provider_secret_key(provider))
        .ok()
        .flatten()
        .map(|secret| secret.trim().to_string())
        .filter(|secret| !secret.is_empty())
}

fn keychain_present_cached(provider: ModelProvider) -> bool {
    let idx = provider_index(provider);
    if let Some(present) = SETTINGS_UI.with(|s| s.borrow().keychain_present[idx]) {
        return present;
    }
    let present = keychain_secret_for(provider).is_some();
    SETTINGS_UI.with(|s| s.borrow_mut().keychain_present[idx] = Some(present));
    present
}

fn env_api_key_present(provider: ModelProvider) -> bool {
    provider_env_var_name(provider)
        .and_then(cue_core::config::resolve_env_var)
        .is_some_and(|val| !val.trim().is_empty())
}

pub(crate) fn resolve_api_key_source(
    provider: ModelProvider,
    state_configured: bool,
    in_keychain: bool,
    in_env: bool,
) -> ApiKeySource {
    if in_keychain {
        ApiKeySource::Keychain
    } else if provider != ModelProvider::LocalOllama && (in_env || state_configured) {
        ApiKeySource::Environment
    } else {
        ApiKeySource::None
    }
}

pub(crate) fn api_key_source_for(provider: ModelProvider, state_configured: bool) -> ApiKeySource {
    resolve_api_key_source(
        provider,
        state_configured,
        keychain_present_cached(provider),
        env_api_key_present(provider),
    )
}

pub(crate) fn api_key_source_label(source: ApiKeySource, macos_style: bool) -> &'static str {
    match source {
        ApiKeySource::Keychain => {
            if macos_style {
                "Saved in macOS Keychain"
            } else {
                "Saved in Keychain"
            }
        }
        ApiKeySource::Environment => "Loaded from shell environment",
        ApiKeySource::None => "",
    }
}

pub(crate) fn normalize_api_key_status_message(
    provider: ModelProvider,
    status: &str,
    source: ApiKeySource,
) -> String {
    if source == ApiKeySource::Environment && status.contains("configured in OS Keychain") {
        format!(
            "{} API key is loaded from shell environment.",
            provider.label()
        )
    } else {
        status.to_string()
    }
}

fn short_error(message: &str) -> String {
    let flattened = message.trim().replace(['\r', '\n'], " ");
    let mut chars = flattened.chars();
    let short: String = chars.by_ref().take(220).collect();
    if chars.next().is_some() {
        format!("{short}…")
    } else {
        short
    }
}

fn api_key_test_request(model: &str) -> LlmRequest {
    let mut request = LlmRequest::new(model, vec![LlmMessage::user("Reply with OK.")]);
    request.max_tokens = 8;
    request
}

async fn test_provider_connection(
    provider: ModelProvider,
    api_key: &str,
    model: &str,
) -> Result<String, String> {
    let llm_provider = crate::runtime::to_llm_provider(provider);
    let client = LlmClient::new(llm_provider, api_key).map_err(|err| err.to_string())?;
    let mut stream = client
        .stream_chat(&api_key_test_request(model))
        .await
        .map_err(|err| err.to_string())?;
    while let Some(item) = stream.next().await {
        match item {
            Ok(StreamEvent::Done { .. }) => return Ok("model replied".to_string()),
            Ok(_) => {}
            Err(err) => return Err(err.to_string()),
        }
    }
    Ok("stream ended".to_string())
}

fn start_api_key_test(
    this: &mut ScribbleApp,
    provider: ModelProvider,
    typed_key: String,
    model: String,
    cx: &mut Context<ScribbleApp>,
) {
    let stored = keychain_secret_for(provider);
    let env_value = provider_env_var_name(provider).and_then(cue_core::config::resolve_env_var);
    let Some(api_key) = resolve_api_key_for_test(provider, &typed_key, stored, env_value) else {
        this.state.api_key_status = Some(format!(
            "Enter or save a {} API key before testing.",
            provider.label()
        ));
        cx.notify();
        return;
    };
    SETTINGS_UI.with(|s| {
        s.borrow_mut().testing_api_provider = Some(provider);
    });
    this.state.api_key_status = Some(format!("Testing {} connection…", provider.label()));
    cx.notify();

    let (tx, rx) = tokio::sync::oneshot::channel::<String>();
    let spawn_result = std::thread::Builder::new()
        .name("cue-api-key-test".to_string())
        .spawn(move || {
            let result: Result<String, String> = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => match runtime.block_on(async {
                    let request_model = model.clone();
                    tokio::time::timeout(
                        Duration::from_secs(20),
                        test_provider_connection(provider, &api_key, &request_model),
                    )
                    .await
                }) {
                    Ok(inner) => inner,
                    Err(_) => Err("timed out after 20 seconds".to_string()),
                },
                Err(err) => Err(format!("could not start network runtime: {err}")),
            };
            let message = match result {
                Ok(detail) => format!(
                    "Connection test passed for {} ({}): {detail}.",
                    provider.label(),
                    model
                ),
                Err(err) => format!(
                    "Connection test failed for {}: {}",
                    provider.label(),
                    short_error(&err)
                ),
            };
            let _ = tx.send(message);
        });
    if let Err(err) = spawn_result {
        SETTINGS_UI.with(|s| s.borrow_mut().testing_api_provider = None);
        this.state.api_key_status = Some(format!("Could not start connection test: {err}"));
        cx.notify();
        return;
    }

    cx.spawn(async move |this, cx| {
        let message = match rx.await {
            Ok(message) => message,
            Err(_) => format!(
                "Connection test failed for {}: test thread stopped.",
                provider.label()
            ),
        };
        let _ = this.update(cx, |app, cx| {
            SETTINGS_UI.with(|s| {
                let mut ui = s.borrow_mut();
                if ui.testing_api_provider == Some(provider) {
                    ui.testing_api_provider = None;
                }
            });
            app.state.api_key_status = Some(message.clone());
            app.state.push_log(message);
            cx.notify();
        });
    })
    .detach();
}

fn api_key_rows(state: &CueAppState, palette: ScribblePalette, actions: &AppActions) -> Vec<Div> {
    let provider = state.provider;
    let (is_testing, override_env_key) = SETTINGS_UI.with(|s| {
        let ui = s.borrow();
        (
            ui.testing_api_provider == Some(provider),
            ui.override_env_key,
        )
    });

    if let Some(agent) = provider.acp_agent() {
        let detected = cached_acp_status(agent);
        let detail = if let Some(path) = &detected.executable_path {
            format!(
                "{} · Detected at {}",
                agent.subscription_note(),
                path.display()
            )
        } else {
            format!("{} · {}", agent.subscription_note(), agent.install_hint())
        };
        let badge = if detected.installed {
            status_badge("Installed", Some(Icon::Check), palette.emerald, palette)
        } else {
            status_badge("Not found", Some(Icon::Info), palette.amber, palette)
        };
        let mut rows = vec![
            div()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .px(px(14.0))
                .py(px(10.0))
                .child(setting_label(
                    format!("{} subscription", agent.display_name()),
                    Some(&detail),
                    None,
                    palette,
                ))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .child(badge)
                        .child(form_button(
                            "settings-acp-test",
                            if is_testing { "Testing…" } else { "Test" },
                            palette,
                            false,
                            is_testing || !detected.installed,
                            false,
                            actions.click(move |this, _window, cx| {
                                let model = this.state.selected_model.clone();
                                start_api_key_test(this, provider, String::new(), model, cx);
                            }),
                        ))
                        .child(form_button(
                            "settings-acp-refresh",
                            "Refresh",
                            palette,
                            false,
                            false,
                            false,
                            actions.click(move |this, _window, cx| {
                                SETTINGS_UI.with(|s| s.borrow_mut().acp_cache = None);
                                this.state.refresh_acp_agents();
                                this.select_provider(provider);
                                cx.notify();
                            }),
                        )),
                ),
        ];
        if let Some(raw_status) = state.api_key_status.as_deref().filter(|s| !s.is_empty()) {
            let (kind_icon, tint) = match api_key_status_kind(raw_status) {
                ApiKeyStatusKind::Success => (Icon::Check, Some(palette.emerald)),
                ApiKeyStatusKind::Warning => (Icon::Info, Some(palette.amber)),
                ApiKeyStatusKind::Info => (Icon::Info, None),
            };
            rows.push(note_row(
                palette,
                Some(kind_icon),
                tint,
                raw_status.to_string(),
            ));
        }
        return rows;
    }

    let typed_key = state.api_key_input.clone();
    let key_source = api_key_source_for(provider, state.api_key_configured);
    let showing_saved = key_source != ApiKeySource::None
        && typed_key.is_empty()
        && !(key_source == ApiKeySource::Environment && override_env_key);
    let can_test = !is_testing
        && (provider == ModelProvider::LocalOllama
            || !typed_key.trim().is_empty()
            || key_source != ApiKeySource::None);

    let mut controls = div().flex().flex_row().items_center().gap(px(8.0));
    if showing_saved {
        let source_label = api_key_source_label(key_source, false);
        controls = controls
            .child(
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
                            .child(source_label),
                    ),
            )
            .child(form_button(
                "settings-api-key-test",
                if is_testing { "Testing…" } else { "Test" },
                palette,
                false,
                !can_test,
                false,
                actions.click(move |this, _window, cx| {
                    let key = this.state.api_key_input.clone();
                    let model = this.state.selected_model.clone();
                    start_api_key_test(this, provider, key, model, cx);
                }),
            ));
        if key_source == ApiKeySource::Keychain {
            controls = controls.child(form_button(
                "settings-api-key-remove",
                "Remove",
                palette,
                false,
                false,
                false,
                actions.click(|this, _window, cx| {
                    this.state.api_key_input.clear();
                    this.state.show_api_key = false;
                    blur_text_targets();
                    this.state.set_focused_input(None);
                    this.delete_api_key();
                    invalidate_keychain_cache();
                    cx.notify();
                }),
            ));
        } else {
            controls = controls.child(form_button(
                "settings-api-key-override",
                "Save in Keychain…",
                palette,
                false,
                false,
                false,
                actions.click(|this, window, cx| {
                    SETTINGS_UI.with(|s| s.borrow_mut().override_env_key = true);
                    this.state
                        .set_focused_input(Some(InputField::SettingsApiKey));
                    focus_text_target(TextTarget::ApiKey, window, cx);
                    cx.notify();
                }),
            ));
        }
    } else {
        controls = controls
            .child(div().child(api_key_field(state, palette, actions, 210.0, 30.0)))
            .child(form_button(
                "settings-api-key-reveal",
                if state.show_api_key { "Hide" } else { "Show" },
                palette,
                false,
                false,
                false,
                actions.click(|this, _window, _cx| {
                    this.state.show_api_key = !this.state.show_api_key;
                }),
            ))
            .child(form_button(
                "settings-api-key-test",
                if is_testing { "Testing…" } else { "Test" },
                palette,
                false,
                !can_test,
                false,
                actions.click(move |this, _window, cx| {
                    let key = this.state.api_key_input.clone();
                    let model = this.state.selected_model.clone();
                    start_api_key_test(this, provider, key, model, cx);
                }),
            ))
            .child(form_button(
                "settings-api-key-save",
                "Save",
                palette,
                true,
                typed_key.trim().is_empty(),
                false,
                actions.click(|this, _window, cx| {
                    this.state.api_key_input = this.state.api_key_input.trim().to_string();
                    this.state.show_api_key = false;
                    blur_text_targets();
                    this.state.set_focused_input(None);
                    this.save_api_key();
                    invalidate_keychain_cache();
                    cx.notify();
                }),
            ));
    }

    let mut rows = vec![
        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .px(px(14.0))
            .py(px(10.0))
            .child(setting_label(
                format!("{} API key", provider.label()),
                Some(&provider_key_detail(provider)),
                None,
                palette,
            ))
            .child(controls),
    ];
    if let Some(raw_status) = state.api_key_status.as_deref().filter(|s| !s.is_empty()) {
        let status = normalize_api_key_status_message(provider, raw_status, key_source);
        let (kind_icon, tint) = match api_key_status_kind(&status) {
            ApiKeyStatusKind::Success => (Icon::Check, Some(palette.emerald)),
            ApiKeyStatusKind::Warning => (Icon::Info, Some(palette.amber)),
            ApiKeyStatusKind::Info => (Icon::Info, None),
        };
        rows.push(note_row(palette, Some(kind_icon), tint, status));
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
    let snapshot = SETTINGS_UI.with(|s| s.borrow().snapshot());

    // ---- Startup (Swift `GeneralSettingsPage`: Launch at login)
    let launch_detail = snapshot
        .launch_at_login_error
        .clone()
        .unwrap_or_else(|| "Start Cue when you sign in to your Mac.".to_string());
    let launch_detail_tint = snapshot
        .launch_at_login_error
        .as_ref()
        .map(|_| palette.amber);
    let startup_rows = vec![toggle_row(
        palette,
        "settings-launch-at-login",
        "Launch at login",
        Some(launch_detail.as_str()),
        launch_detail_tint,
        snapshot.launch_at_login,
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

    // ---- Updates (status row with live progress + persisted auto-check toggle)
    let update_rows = vec![
        render_update_settings_row(&state.update, palette, actions),
        toggle_row(
            palette,
            "settings-update-auto",
            "Check for updates automatically",
            Some(
                "Cue checks GitHub Releases shortly after launch and about once an hour after that. It only downloads when you ask, and verifies every download against SHA256SUMS.txt before installing.",
            ),
            None,
            state.update.auto_check_updates,
            None,
            actions,
            |this, _window, _cx| {
                this.toggle_auto_check_updates();
            },
        ),
    ];

    // ---- World model (SWM-Lite: wired to settings.json's `swm_lite_enabled` via ConfigStore)
    let mut swm_rows = vec![toggle_row(
        palette,
        "settings-swm-lite",
        "SWM-Lite (Symbolic World Model)",
        Some(
            "Remembers verified steps between runs so repeated tasks need fewer turns. On by default; applies to the next task.",
        ),
        None,
        snapshot.swm_lite_enabled,
        None,
        actions,
        |_this, _window, _cx| {
            toggle_swm_lite_enabled();
        },
    )];
    if let Some(error) = snapshot.swm_lite_error.as_deref() {
        swm_rows.push(note_row(
            palette,
            Some(Icon::Info),
            Some(palette.amber),
            error,
        ));
    }

    // ---- Appearance (theme + Reduce Motion)
    let mut appearance_rows = theme_rows(theme, palette, actions);
    appearance_rows.push(toggle_row(
        palette,
        "settings-reduce-motion",
        "Reduce Motion",
        Some(
            "Uses short fades instead of sliding and scaling animations. Also follows your Mac's Reduce Motion setting.",
        ),
        None,
        snapshot.reduce_motion,
        None,
        actions,
        |_this, _window, cx| {
            toggle_reduce_motion(cx);
        },
    ));

    // Show advanced (General): Stop shortcut + Integrations → MCP server (Swift layout)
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
            Some("Cue verifies every download against the release's SHA256SUMS.txt before anything is staged, and installs only when you click Install & Restart."),
            palette,
            update_rows,
        ))
        .child(section_card(
            "World model",
            Some("SWM-Lite is stored as swm_lite_enabled in settings.json."),
            palette,
            swm_rows,
        ))
        .child(section_card(
            "Appearance",
            None,
            palette,
            appearance_rows,
        ))
        .child(advanced_toggle(
            palette,
            snapshot.show_advanced_general,
            actions,
            |_this, _window, _cx| {
                SETTINGS_UI.with(|s| {
                    let mut ui = s.borrow_mut();
                    ui.show_advanced_general = !ui.show_advanced_general;
                });
                persist_current_ui_prefs();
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

/// `SettingsKeyRow` input: paper wobbly field, mono 12, masked unless `show_api_key`,
/// with a crisp blinking caret and full cursor/selection editing.
fn api_key_field(
    state: &CueAppState,
    palette: ScribblePalette,
    actions: &AppActions,
    width: f32,
    height: f32,
) -> Stateful<Div> {
    let is_focused = state.focused_input == Some(InputField::SettingsApiKey)
        || text_is_active(TextTarget::ApiKey);
    let placeholder = provider_placeholder(state.provider);
    let (cursor_state, focus_handle) = TEXT_UI.with(|t| {
        let ui = t.borrow();
        (
            ui.cursor_state(TextTarget::ApiKey),
            ui.focus_handles[TextTarget::ApiKey.index()].clone(),
        )
    });
    let display_text = if state.show_api_key {
        state.api_key_input.clone()
    } else {
        "•".repeat(state.api_key_input.chars().count().min(48))
    };
    let field = div()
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
        .border(px(if is_focused {
            1.5
        } else {
            ScribbleMetrics::HAIRLINE
        }))
        .border_color(if is_focused {
            palette.vermilion
        } else {
            palette.ink_faint.opacity(0.75)
        })
        .overflow_hidden()
        .font_family("Menlo")
        .text_size(px(12.0))
        .line_height(px(height - 2.0))
        .on_click(actions.click(|this, window, cx| {
            this.state
                .set_focused_input(Some(InputField::SettingsApiKey));
            focus_text_target(TextTarget::ApiKey, window, cx);
        }))
        .child(render_editable_text(
            &display_text,
            placeholder,
            is_focused,
            cursor_state,
            12.0,
            palette,
        ));
    if let Some(handle) = focus_handle {
        field.track_focus(&handle).on_key_down(|event, window, cx| {
            handle_text_key_down(TextTarget::ApiKey, event, window, cx)
        })
    } else {
        field
    }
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

fn swm_skills_path(settings_path: &Path) -> PathBuf {
    settings_path.with_file_name(SWM_SKILLS_FILE_NAME)
}

fn load_skills_from_path(path: &Path) -> Result<Vec<Skill>, String> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice::<Vec<Skill>>(&bytes).map_err(|err| err.to_string()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(err) => Err(err.to_string()),
    }
}

fn save_skills_to_path(path: &Path, skills: &[Skill]) -> Result<(), String> {
    let mut json = serde_json::to_vec_pretty(skills).map_err(|err| err.to_string())?;
    json.push(b'\n');
    atomic_write_bytes(path, &json).map_err(|err| err.to_string())
}

fn delete_skill_from_path(path: &Path, id: &str) -> Result<bool, String> {
    let mut skills = load_skills_from_path(path)?;
    let before = skills.len();
    skills.retain(|skill| skill.id != id);
    if skills.len() == before {
        return Ok(false);
    }
    save_skills_to_path(path, &skills)?;
    Ok(true)
}

fn describe_action_step(step: &ActionStep) -> String {
    let kind = match step.kind {
        ActionKind::Click => "Click",
        ActionKind::TypeText => "Type",
        ActionKind::OpenApp => "Open app",
        ActionKind::MenuAction => "Menu",
        ActionKind::KeyCombo => "Press keys",
        ActionKind::SubmitForm => "Submit",
        ActionKind::OpenUrl => "Open URL",
        ActionKind::RunShell => "Run command",
        ActionKind::BrowserScript => "Browser script",
        ActionKind::DialogResponse => "Answer dialog",
        ActionKind::SendMessage => "Send",
        ActionKind::DeleteFile => "Delete",
    };
    let target = step
        .label
        .as_deref()
        .filter(|label| !label.trim().is_empty())
        .unwrap_or(step.target.trim());
    if target.is_empty() {
        kind.to_string()
    } else {
        format!("{kind}: {target}")
    }
}

fn skill_rows(skills: &[Skill], palette: ScribblePalette, actions: &AppActions) -> Vec<Div> {
    let mut rows = Vec::new();
    for skill in skills {
        let steps = skill.steps.len();
        let mut detail = format!(
            "{steps} {}, {:.0}% confidence, {} verified / {} failed",
            if steps == 1 { "step" } else { "steps" },
            skill.confidence.clamp(0.0, 1.0) * 100.0,
            skill.verified_runs,
            skill.failed_runs
        );
        if !skill.intent_patterns.is_empty() {
            detail.push_str(&format!(" · says: {}", skill.intent_patterns.join(", ")));
        }
        let skill_id = skill.id.clone();
        let skill_name = skill.name.clone();
        let skill_title = if skill.name.trim().is_empty() {
            skill.id.clone()
        } else {
            skill.name.clone()
        };
        let mut row = div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .px(px(14.0))
            .py(px(10.0))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .child(setting_label(skill_title, Some(&detail), None, palette))
                    .child(form_button(
                        SharedString::from(format!("settings-skill-delete-{skill_id}")),
                        "Remove",
                        palette,
                        false,
                        false,
                        false,
                        actions.click(move |_this, _window, cx| {
                            let result = effective_settings_path()
                                .map(|path| {
                                    delete_skill_from_path(&swm_skills_path(&path), &skill_id)
                                })
                                .unwrap_or_else(|| Ok(false));
                            let message = match result {
                                Ok(true) => format!("Removed skill \u{201C}{skill_name}\u{201D}."),
                                Ok(false) => format!(
                                    "Skill \u{201C}{skill_name}\u{201D} was already removed."
                                ),
                                Err(err) => format!("Could not remove skill: {err}"),
                            };
                            SETTINGS_UI.with(|s| s.borrow_mut().skills_message = Some(message));
                            cx.notify();
                        }),
                    )),
            );
        for (index, step) in skill.steps.iter().enumerate() {
            row = row.child(
                div()
                    .text_size(px(11.5))
                    .line_height(px(16.0))
                    .text_color(palette.muted_ink)
                    .child(format!("{}. {}", index + 1, describe_action_step(step))),
            );
        }
        rows.push(row);
    }
    rows
}

fn render_skills_page(palette: ScribblePalette, actions: &AppActions) -> Div {
    ensure_settings_loaded();
    let swm_on = swm_lite_enabled();
    let message = SETTINGS_UI.with(|s| s.borrow().skills_message.clone());
    let skills_path = effective_settings_path().map(|path| swm_skills_path(&path));
    let (skills, load_error) = match skills_path.as_deref() {
        Some(path) => match load_skills_from_path(path) {
            Ok(skills) => (skills, None),
            Err(err) => (Vec::new(), Some(err)),
        },
        None => (Vec::new(), None),
    };

    let mut rows: Vec<Div> = vec![labeled_row(
        setting_label(
            "Saved skills",
            Some(
                "Read from swm_skills.json next to settings.json. Skills stay on this Mac and only run when you ask for them.",
            ),
            None,
            palette,
        ),
        vec![form_button(
            "settings-skills-refresh",
            "Refresh",
            palette,
            false,
            false,
            false,
            actions.click(|_this, _window, cx| {
                SETTINGS_UI.with(|s| s.borrow_mut().skills_message = None);
                cx.notify();
            }),
        )],
        palette,
    )];

    if let Some(error) = load_error.as_deref() {
        rows.push(note_row(
            palette,
            Some(Icon::Info),
            Some(palette.amber),
            format!("Could not read saved skills: {error}"),
        ));
    }
    if let Some(message) = message.as_deref() {
        rows.push(note_row(
            palette,
            Some(Icon::Info),
            None,
            message.to_string(),
        ));
    }
    if !swm_on {
        rows.push(labeled_row(
            setting_label(
                "SWM-Lite is off",
                Some(
                    "Saved skills are kept, but they are paused until SWM-Lite is turned back on.",
                ),
                Some(palette.amber),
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
        ));
    }
    if skills.is_empty() {
        rows.push(labeled_row(
            setting_label(
                "No skills yet",
                Some(
                    "Ask Cue to remember a routine, or add a skill file under swm_skills.json. Saved skills show up here for you to review.",
                ),
                None,
                palette,
            ),
            vec![],
            palette,
        ));
    } else {
        rows.extend(skill_rows(&skills, palette, actions));
    }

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
    let mut rows = Vec::new();
    if using_local {
        rows.push(labeled_row(
            setting_label(
                "Selected local model",
                Some("Served through http://localhost:11434/v1 with the Ollama provider."),
                None,
                palette,
            ),
            vec![status_badge(
                app.state.selected_model.clone(),
                Some(Icon::Drive),
                palette.emerald,
                palette,
            )],
            palette,
        ));
    }
    rows.push(labeled_row(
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
                        blur_text_targets();
                        this.state.set_focused_input(None);
                        this.state.api_key_input.clear();
                        this.state.show_api_key = false;
                        this.select_provider(ModelProvider::LocalOllama);
                    }
                    select_page(SettingsSidebarPage::ModelKeys, this, cx);
                }),
            ),
        ],
        palette,
    ));
    simple_settings_page(SettingsSidebarPage::LocalModels, palette).child(section_card(
        "Local models",
        Some("Nothing leaves this Mac when you use a local model."),
        palette,
        rows,
    ))
}

fn code_lines_box(palette: ScribblePalette, lines: &[String]) -> Div {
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
        .text_size(px(10.5))
        .line_height(px(16.0))
        .text_color(palette.muted_ink)
        .children(lines.iter().map(|line| {
            div().child(if line.is_empty() {
                " ".to_string()
            } else {
                line.clone()
            })
        }))
}

/// Plain-text diagnostics report copied from the Activity page. Never includes API keys,
/// prompts or transcripts — only configuration, spending totals and the recent event log.
fn diagnostics_report(state: &CueAppState, swm_lite_on: bool) -> String {
    let today = state
        .usage_ledger
        .aggregate_last_days(current_utc_day_index(), 1)
        .0;
    let month = state.monthly_spend_usd_now();
    let mut report = String::new();
    report.push_str(&format!("Aere Cue {APP_VERSION}\n"));
    report.push_str(&format!(
        "Platform: {} {}\n",
        std::env::consts::OS,
        std::env::consts::ARCH
    ));
    report.push_str(&format!(
        "Provider: {} / {}\n",
        state.provider.label(),
        state.selected_model
    ));
    report.push_str(&format!(
        "API key configured: {}\n",
        if state.api_key_configured {
            "yes"
        } else {
            "no"
        }
    ));
    report.push_str(&format!("Theme: {:?}\n", state.settings.theme));
    report.push_str(&format!(
        "Confirm risky actions: {}\n",
        state.settings.confirm_risky_actions
    ));
    report.push_str(&format!(
        "Live dangerously: {}\n",
        state.settings.live_dangerously
    ));
    report.push_str(&format!(
        "SWM-Lite: {}\n",
        if swm_lite_on { "on" } else { "off" }
    ));
    report.push_str(&format!(
        "Daily spending limit: ${}.00\n",
        state.daily_spending_limit_usd
    ));
    report.push_str(&format!("Spend today: {}\n", format_dollars(today)));
    report.push_str(&format!(
        "Session spend: {}\n",
        format_dollars(state.session_spend_usd)
    ));
    report.push_str(&format!("Last 30 days: {}\n", format_dollars(month)));
    report.push_str(&format!("Session: {}\n", state.session_state_label()));
    report.push_str(&format!("Session turns: {}\n", state.session_turns));
    report.push_str(&format!("Recent log entries: {}\n", state.live_log.len()));
    report.push_str("Recent log:\n");
    for line in &state.live_log {
        report.push_str("- ");
        if line.trim_start().starts_with("Prompt:") {
            report.push_str("Prompt: [omitted]");
        } else {
            report.push_str(line);
        }
        report.push('\n');
    }
    report
}

fn render_activity_page(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let snapshot = SETTINGS_UI.with(|s| s.borrow().snapshot());
    let today = state
        .usage_ledger
        .aggregate_last_days(current_utc_day_index(), 1)
        .0;
    let month = state.monthly_spend_usd_now();

    let mut spending = vec![
        labeled_row(
            setting_label(
                "This session",
                Some("Since the current session began."),
                None,
                palette,
            ),
            vec![status_badge(
                format_dollars(state.session_spend_usd),
                None,
                palette.ink,
                palette,
            )],
            palette,
        ),
        labeled_row(
            setting_label(
                "Today",
                Some("Estimated from token counts. Models on this Mac are free."),
                None,
                palette,
            ),
            vec![status_badge(
                format_dollars(today),
                None,
                palette.ink,
                palette,
            )],
            palette,
        ),
        labeled_row(
            setting_label(
                "Last 30 days",
                Some("Rolling daily totals kept on this Mac. Never prompts or transcripts."),
                None,
                palette,
            ),
            vec![status_badge(
                format_dollars(month),
                None,
                palette.ink,
                palette,
            )],
            palette,
        ),
        labeled_row(
            setting_label(
                "Conversation",
                Some("Turns completed in the current session."),
                None,
                palette,
            ),
            vec![status_badge(
                state.session_state_label(),
                None,
                palette.muted_ink,
                palette,
            )],
            palette,
        ),
    ];
    spending.extend(spending_rows(state, palette, actions));

    let log_lines: Vec<String> = {
        let start = state.live_log.len().saturating_sub(40);
        state.live_log[start..].to_vec()
    };
    let mut log_rows = vec![labeled_row(
        setting_label(
            "Activity log",
            Some(
                "The most recent events, newest at the bottom. Clearing only affects this in-memory log.",
            ),
            None,
            palette,
        ),
        vec![form_button(
            "settings-activity-clear-log",
            "Clear Log",
            palette,
            false,
            log_lines.is_empty(),
            false,
            actions.click(|this, _window, _cx| {
                this.state.live_log.clear();
            }),
        )],
        palette,
    )];
    if log_lines.is_empty() {
        log_rows.push(note_row(palette, None, None, "Nothing yet."));
    } else {
        log_rows.push(
            div()
                .px(px(14.0))
                .py(px(10.0))
                .child(code_lines_box(palette, &log_lines)),
        );
    }

    let diagnostics_rows = vec![labeled_row(
        setting_label(
            "Copy diagnostics",
            Some(
                "Settings, spending totals, session state and the recent log. No API keys; prompt lines are omitted.",
            ),
            None,
            palette,
        ),
        vec![form_button(
            "settings-activity-diagnostics",
            if snapshot.copied_diagnostics {
                "Copied!"
            } else {
                "Copy Diagnostics"
            },
            palette,
            false,
            false,
            false,
            actions.click(|this, _window, cx| {
                let report = diagnostics_report(&this.state, swm_lite_enabled());
                copy_feedback(&report, CopyWhich::Diagnostics, cx);
            }),
        )],
        palette,
    )];

    simple_settings_page(SettingsSidebarPage::Activity, palette)
        .child(section_card(
            "Spending",
            Some("Estimated from token counts; a single command that passes the daily limit asks first."),
            palette,
            spending,
        ))
        .child(section_card("Recent activity", None, palette, log_rows))
        .child(section_card("Diagnostics", None, palette, diagnostics_rows))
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
                        remove_hidden_app(&remove_name);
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
                persist_current_ui_prefs();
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
                persist_current_ui_prefs();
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
            persist_current_ui_prefs();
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
                    persist_current_ui_prefs();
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
                    persist_current_ui_prefs();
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
                    persist_current_ui_prefs();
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
        labeled_row(
            setting_label(
                "Permission status",
                Some(
                    "Updates on its own while this page is open after you change a permission in System Settings. Refresh also retries the global shortcut listener.",
                ),
                None,
                palette,
            ),
            vec![form_button(
                "settings-permissions-refresh",
                "Refresh Now",
                palette,
                false,
                false,
                false,
                actions.click(|this, _window, cx| {
                    this.retry_hotkeys();
                    start_permissions_live_refresh(cx);
                    cx.notify();
                }),
            )],
            palette,
        ),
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

#[allow(dead_code)]
fn find_licence_path_for(executable: &Path, cwd: &Path) -> Option<PathBuf> {
    let exe_dir = executable.parent().unwrap_or(cwd);
    let candidates = [
        exe_dir.join("LICENSE"),
        exe_dir.join("..").join("Resources").join("LICENSE"),
        exe_dir
            .join("..")
            .join("..")
            .join("Resources")
            .join("LICENSE"),
        cwd.join("LICENSE"),
        cwd.join("..").join("LICENSE"),
    ];
    candidates
        .into_iter()
        .find(|path| path.is_file())
        .map(|path| {
            // Resolve `MacOS/../Resources` so the caller gets a clean, clickable path.
            fs::canonicalize(&path).unwrap_or(path)
        })
}

fn find_licence_path() -> Option<PathBuf> {
    let executable = std::env::current_exe().ok()?;
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    find_licence_path_for(&executable, &cwd)
}

fn reveal_in_file_manager(path: &Path) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let status = Command::new("open").arg("-R").arg(path).status();
    #[cfg(target_os = "windows")]
    let status = Command::new("explorer")
        .arg(format!("/select,{}", path.display()))
        .status();
    #[cfg(all(unix, not(target_os = "macos")))]
    let status = Command::new("xdg-open")
        .arg(path.parent().unwrap_or(path))
        .status();
    let status = status.map_err(|err| err.to_string())?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("file manager exited with status {status}"))
    }
}

fn render_about_page(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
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
            if cfg!(target_os = "macos") {
                "Show in Finder"
            } else {
                "Show in Folder"
            },
            palette,
            false,
            false,
            false,
            actions.click(|this, _window, _cx| {
                let revealed =
                    find_licence_path().is_some_and(|path| reveal_in_file_manager(&path).is_ok());
                if !revealed {
                    this.open_external_url(format!("{GITHUB_REPO_URL}/blob/main/LICENSE"));
                }
            }),
        )],
        palette,
    ));

    // Scribble update card (mirrors Aere Browser's UpdateCardView): Check for Updates → live
    // progress → Verifying… → Install & Restart, with Try Again / Release Page on failure.
    let update_rows = vec![div().px(px(14.0)).py(px(12.0)).child(render_update_card(
        &app.state.update,
        palette,
        reduced_motion_active(app),
        actions,
    ))];

    div()
        .flex()
        .flex_col()
        .gap(px(18.0))
        .w_full()
        .child(section_card("", None, palette, vec![hero]))
        .child(section_card(
            "Updates",
            Some("Cue downloads from GitHub Releases, checks SHA256SUMS.txt, then swaps itself in on restart."),
            palette,
            update_rows,
        ))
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
    fn update_ui_replays_clicks_and_reports_badges_for_settings_and_about_cards() {
        use crate::app_state::{CURRENT_APP_VERSION, update_badge_label};
        use crate::update_card::{UpdateCardAction, update_card_copy};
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
            state.update_badge_label(),
            format!("v{CURRENT_APP_VERSION}")
        );
        let idle_copy = update_card_copy(&state.update);
        assert!(
            !idle_copy.visible,
            "Idle stays hidden in the popover banner"
        );

        // "Check for Updates" → Checking (the UI replays the click locally first).
        assert!(state.replay_update_action(|center| center.begin_check(true)));
        assert_eq!(state.update.phase, UpdatePhase::Checking);
        assert_eq!(state.update_badge_label(), "Checking…");
        assert_eq!(
            update_card_copy(&state.update).close,
            Some((UpdateCardAction::Cancel, "Cancel"))
        );
        // A second click while busy is refused locally.
        assert!(!state.replay_update_action(|center| center.begin_check(true)));

        // Runtime pushes the found release.
        let mut center = UpdateCenter::from_snapshot(&state.update);
        center.apply_check_outcome(Ok(UpdateStatus::UpdateAvailable(release.clone())), 100);
        state.apply_update_snapshot(center.snapshot());
        assert_eq!(state.update_badge_label(), "Update available: v0.2.0");
        assert_eq!(state.update_release(), Some(&release));
        let copy = update_card_copy(&state.update);
        assert_eq!(
            copy.primary,
            Some((UpdateCardAction::DownloadAndInstall, "Download & Install"))
        );
        assert_eq!(copy.secondary, Some((UpdateCardAction::Dismiss, "Later")));
        assert!(copy.celebrates);

        // "Download & Install" → Downloading with live percent, then Verifying.
        assert!(state.replay_update_action(|center| center.begin_download()));
        assert_eq!(state.update.phase.id(), "downloading");
        assert!(state.replay_update_action(|center| center.download_progress(Some(0.42))));
        assert_eq!(state.update_badge_label(), "Downloading 42%");
        let copy = update_card_copy(&state.update);
        assert_eq!(copy.percent_label.as_deref(), Some("42 %"));
        assert_eq!(copy.close, Some((UpdateCardAction::Cancel, "Cancel")));
        assert!(state.replay_update_action(|center| center.begin_verifying()));
        assert_eq!(state.update_badge_label(), "Verifying…");
        assert_eq!(
            update_card_copy(&state.update).percent_label.as_deref(),
            Some("Verifying…")
        );

        // Verifying → ReadyToInstall → "Install & Restart".
        assert!(state.replay_update_action(|center| center.mark_ready("/tmp/Cue.dmg".into())));
        assert_eq!(state.update_badge_label(), "Ready to install: v0.2.0");
        let copy = update_card_copy(&state.update);
        assert_eq!(
            copy.primary,
            Some((UpdateCardAction::InstallAndRestart, "Install & Restart"))
        );
        assert!(copy.celebrates);

        // A failure surfaces the message and offers Retry + Release Page (release already known).
        assert!(state.replay_update_action(|center| center.fail("offline")));
        assert_eq!(state.update_badge_label(), "Update failed");
        let copy = update_card_copy(&state.update);
        assert_eq!(copy.title, "Couldn't update");
        assert_eq!(copy.note, "offline");
        assert_eq!(
            copy.primary,
            Some((UpdateCardAction::CheckNow, "Try Again"))
        );
        assert_eq!(
            copy.secondary,
            Some((
                UpdateCardAction::OpenReleasePage(release.html_url.clone()),
                "Release Page"
            ))
        );

        // Later/Close dismisses non-busy states; the helper stays pure.
        let mut dismissed = UpdateCenter::from_snapshot(&state.update);
        assert!(dismissed.dismiss());
        state.apply_update_snapshot(dismissed.snapshot());
        assert_eq!(state.update.phase, UpdatePhase::Idle);
        assert!(
            update_badge_label(&state.update).starts_with('v'),
            "idle badge shows the installed version"
        );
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

    // -----------------------------------------------------------------------
    // Persistence, API key, skills, Activity and About coverage
    // -----------------------------------------------------------------------

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "cue-settings-test-{label}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn reset_thread_state() {
        SETTINGS_UI.with(|s| *s.borrow_mut() = SettingsUi::default());
        TEXT_UI.with(|t| *t.borrow_mut() = TextUi::default());
        SETTINGS_PATH_OVERRIDE.with(|path| *path.borrow_mut() = None);
    }

    fn with_temp_settings<T>(f: impl FnOnce(&Path) -> T) -> T {
        let dir = TempDir::new("settings");
        let settings_path = dir.path().join("settings.json");
        reset_thread_state();
        SETTINGS_PATH_OVERRIDE.with(|path| *path.borrow_mut() = Some(settings_path.clone()));
        let result = f(&settings_path);
        reset_thread_state();
        result
    }

    fn sample_skill(id: &str, name: &str) -> Skill {
        Skill {
            id: id.to_string(),
            name: name.to_string(),
            intent_patterns: vec![name.to_lowercase()],
            precondition: cue_core::StatePredicate::default(),
            steps: vec![
                ActionStep::new(ActionKind::OpenApp, "Safari"),
                ActionStep::new(ActionKind::TypeText, "hello").with_label("Search field"),
            ],
            confidence: 0.9,
            verified_runs: 2,
            failed_runs: 0,
        }
    }

    #[test]
    fn settings_ui_prefs_round_trip_persists_every_control() {
        with_temp_settings(|settings_path| {
            let prefs = SettingsUiPrefs {
                launch_at_login: true,
                show_advanced_general: true,
                show_advanced_privacy: true,
                stealth_on_screen_share: true,
                remembers_conversation: false,
                allow_shell_commands: false,
                background_mode: true,
                browser_cdp: true,
                hidden_apps: vec!["Arc".to_string(), "bank.example".to_string()],
                reduce_motion: true,
            };
            let prefs_path = settings_ui_prefs_path(settings_path);
            assert_eq!(
                prefs_path.file_name().and_then(|n| n.to_str()),
                Some("settings_ui.json")
            );
            assert_eq!(
                prefs_path.parent(),
                settings_path.parent(),
                "settings_ui.json must live beside settings.json"
            );
            save_settings_ui_prefs(&prefs_path, &prefs).unwrap();
            assert_eq!(load_settings_ui_prefs(&prefs_path), prefs);

            SETTINGS_UI.with(|s| *s.borrow_mut() = SettingsUi::default());
            ensure_settings_loaded();
            let reloaded = SETTINGS_UI.with(|s| s.borrow().to_prefs());
            assert_eq!(reloaded, prefs);

            // Changing the live UI state and persisting updates the same file.
            SETTINGS_UI.with(|s| {
                let mut ui = s.borrow_mut();
                ui.stealth_on_screen_share = false;
                ui.remembers_conversation = true;
                ui.hidden_apps = vec!["Mail".to_string()];
            });
            persist_current_ui_prefs();
            let after = load_settings_ui_prefs(&prefs_path);
            assert!(!after.stealth_on_screen_share);
            assert!(after.remembers_conversation);
            assert_eq!(after.hidden_apps, vec!["Mail".to_string()]);
            assert!(after.launch_at_login);
            assert!(after.reduce_motion);
        });
    }

    #[test]
    fn settings_ui_prefs_missing_fields_fall_back_to_defaults() {
        let partial: SettingsUiPrefs = serde_json::from_str(r#"{"reduce_motion":true}"#).unwrap();
        assert!(partial.reduce_motion);
        assert!(partial.remembers_conversation);
        assert!(partial.allow_shell_commands);
        assert!(!partial.stealth_on_screen_share);
        assert!(!partial.background_mode);
        assert!(!partial.browser_cdp);
        assert_eq!(partial.hidden_apps, default_hidden_apps());
    }

    #[test]
    fn hidden_app_add_and_remove_persist_to_disk() {
        with_temp_settings(|settings_path| {
            ensure_settings_loaded();
            assert!(
                SETTINGS_UI.with(|s| s.borrow().hidden_apps.contains(&"Passwords".to_string()))
            );

            TEXT_UI.with(|t| t.borrow_mut().hidden_app = "  WhatsApp ".to_string());
            assert!(add_hidden_app_from_input());
            assert!(text_value(TextTarget::HiddenApp).is_empty());
            let saved = load_settings_ui_prefs(&settings_ui_prefs_path(settings_path));
            assert!(saved.hidden_apps.contains(&"WhatsApp".to_string()));
            assert!(saved.hidden_apps.contains(&"Passwords".to_string()));

            remove_hidden_app("WhatsApp");
            let saved = load_settings_ui_prefs(&settings_ui_prefs_path(settings_path));
            assert!(!saved.hidden_apps.contains(&"WhatsApp".to_string()));
            assert!(saved.hidden_apps.contains(&"Passwords".to_string()));
        });
    }

    #[test]
    fn swm_lite_toggle_persists_via_config_store_without_clobbering_settings() {
        with_temp_settings(|settings_path| {
            let env_override = cue_core::config::resolve_env_var("CUE_SWM_LITE");
            ensure_settings_loaded();
            assert_eq!(
                swm_lite_enabled(),
                cue_core::config::resolve_swm_lite_enabled(env_override.as_deref(), None),
                "SWM-Lite defaults to on unless an env override is set"
            );

            set_swm_lite_enabled_at(settings_path, false).unwrap();
            assert!(!load_swm_lite_enabled_at(settings_path, None));
            assert!(
                load_swm_lite_enabled_at(settings_path, Some("1")),
                "CUE_SWM_LITE env override still wins when set"
            );

            // A save via ConfigStore keeps the SWM-Lite preference intact.
            let store = ConfigStore::new(settings_path);
            let custom = cue_core::AppSettings {
                confirm_risky_actions: false,
                live_dangerously: true,
                theme: ThemeMode::ChalkOnSlate,
                pose: CuePose::Thinking,
            };
            store.save(&custom).unwrap();
            set_swm_lite_enabled_at(settings_path, true).unwrap();
            let loaded = store.load().unwrap();
            assert_eq!(loaded, custom);
            assert_eq!(store.swm_lite_enabled().unwrap(), Some(true));

            // A fresh settings thread picks up the persisted value.
            SETTINGS_UI.with(|s| *s.borrow_mut() = SettingsUi::default());
            ensure_settings_loaded();
            assert_eq!(
                swm_lite_enabled(),
                cue_core::config::resolve_swm_lite_enabled(env_override.as_deref(), Some(true))
            );
        });
    }

    #[test]
    fn launch_at_login_persists_and_plist_is_well_formed() {
        with_temp_settings(|settings_path| {
            assert!(!launch_at_login_enabled());
            set_launch_at_login(true);
            assert!(launch_at_login_enabled());
            assert_eq!(
                SETTINGS_UI.with(|s| s.borrow().launch_at_login_error.clone()),
                None
            );
            let saved = load_settings_ui_prefs(&settings_ui_prefs_path(settings_path));
            assert!(saved.launch_at_login);

            SETTINGS_UI.with(|s| *s.borrow_mut() = SettingsUi::default());
            ensure_settings_loaded();
            assert!(launch_at_login_enabled());
            set_launch_at_login(false);
            assert!(!launch_at_login_enabled());
            assert!(
                !load_settings_ui_prefs(&settings_ui_prefs_path(settings_path)).launch_at_login
            );
        });

        let plist = launch_agent_plist(Path::new(
            "/Applications/Aere & Cue.app/Contents/MacOS/cue-gpui",
        ));
        assert!(plist.contains("<string>com.aere.cue</string>"));
        assert!(plist.contains("RunAtLoad"));
        assert!(plist.contains("Aere &amp; Cue.app"));
        assert!(!plist.contains("Aere & Cue.app"));
        let desktop = autostart_desktop_entry(Path::new("/opt/Aere Cue/cue-gpui"));
        assert!(desktop.contains("Exec=\"/opt/Aere Cue/cue-gpui\""));
        assert!(desktop.contains("X-GNOME-Autostart-enabled=true"));
    }

    #[test]
    fn api_key_helpers_cover_all_providers() {
        assert_eq!(
            api_key_status_kind("Saved OpenRouter API key securely to OS Keychain."),
            ApiKeyStatusKind::Success
        );
        assert_eq!(
            api_key_status_kind("Removed OpenAI API key from OS Keychain."),
            ApiKeyStatusKind::Success
        );
        assert_eq!(
            api_key_status_kind(
                "Connection test passed for Anthropic (claude-sonnet-4-5): model replied."
            ),
            ApiKeyStatusKind::Success
        );
        assert_eq!(
            api_key_status_kind("Connection test failed for Local: connection refused"),
            ApiKeyStatusKind::Warning
        );
        assert_eq!(
            api_key_status_kind("Could not remove API key: denied"),
            ApiKeyStatusKind::Warning
        );
        assert_eq!(
            api_key_status_kind("Testing OpenAI connection…"),
            ApiKeyStatusKind::Info
        );
        assert_eq!(
            api_key_status_kind(
                "Local Ollama does not require an API key (http://localhost:11434/v1)."
            ),
            ApiKeyStatusKind::Info
        );

        for provider in ModelProvider::ALL {
            assert!(!provider_placeholder(provider).is_empty());
            assert!(crate::runtime::provider_secret_key(provider).starts_with("api_key_"));
        }
        assert_eq!(
            provider_env_var_name(ModelProvider::OpenRouter),
            Some("OPENROUTER_API_KEY")
        );
        assert_eq!(
            provider_env_var_name(ModelProvider::Anthropic),
            Some("ANTHROPIC_API_KEY")
        );
        assert_eq!(
            provider_env_var_name(ModelProvider::OpenAi),
            Some("OPENAI_API_KEY")
        );
        assert_eq!(provider_env_var_name(ModelProvider::LocalOllama), None);

        // Typed input takes precedence, then Keychain, then env; Local allows no key.
        assert_eq!(
            resolve_api_key_for_test(
                ModelProvider::OpenRouter,
                "  typed  ",
                Some("stored".into()),
                Some("env".into())
            ),
            Some("typed".to_string())
        );
        assert_eq!(
            resolve_api_key_for_test(
                ModelProvider::Anthropic,
                " ",
                Some(" stored ".into()),
                Some("env".into())
            ),
            Some("stored".to_string())
        );
        assert_eq!(
            resolve_api_key_for_test(ModelProvider::OpenAi, "", None, Some(" env ".into())),
            Some("env".to_string())
        );
        assert_eq!(
            resolve_api_key_for_test(ModelProvider::OpenAi, "", None, None),
            None
        );
        assert_eq!(
            resolve_api_key_for_test(ModelProvider::LocalOllama, "", None, None),
            Some(String::new())
        );

        let request = api_key_test_request("gpt-4.1");
        assert_eq!(request.model, "gpt-4.1");
        assert_eq!(request.max_tokens, 8);
        assert_eq!(request.messages.len(), 1);

        let long = "x".repeat(400);
        let shortened = short_error(&long);
        assert!(shortened.ends_with('…'));
        assert!(shortened.chars().count() <= 221);
    }

    #[test]
    fn api_key_input_strips_whitespace_and_respects_limit() {
        let mut state = CueAppState::default();
        assert!(push_api_key_text(&mut state, " sk-ant-123\n"));
        assert_eq!(state.api_key_input, "sk-ant-123");
        assert!(!push_api_key_text(&mut state, " \t\r\n"));
        assert_eq!(state.api_key_input, "sk-ant-123");
        push_api_key_text(&mut state, &"a".repeat(400));
        assert_eq!(state.api_key_input.chars().count(), TEXT_FIELD_CHAR_LIMIT);
    }

    #[test]
    fn skills_load_describe_and_delete_round_trip() {
        let dir = TempDir::new("skills");
        let skills_path = dir.path().join("swm_skills.json");
        let skills = vec![
            sample_skill("skill-1", "Morning setup"),
            sample_skill("skill-2", "Order coffee"),
        ];
        save_skills_to_path(&skills_path, &skills).unwrap();
        let loaded = load_skills_from_path(&skills_path).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].name, "Morning setup");
        assert_eq!(
            describe_action_step(&loaded[0].steps[0]),
            "Open app: Safari"
        );
        assert_eq!(
            describe_action_step(&loaded[0].steps[1]),
            "Type: Search field"
        );
        assert_eq!(
            describe_action_step(&ActionStep::new(ActionKind::DeleteFile, "")),
            "Delete"
        );

        assert!(delete_skill_from_path(&skills_path, "skill-1").unwrap());
        let remaining = load_skills_from_path(&skills_path).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, "skill-2");
        assert!(!delete_skill_from_path(&skills_path, "missing").unwrap());

        // Missing file is an empty catalog; malformed JSON is an error.
        assert!(
            load_skills_from_path(&dir.path().join("absent.json"))
                .unwrap()
                .is_empty()
        );
        fs::write(&skills_path, "{ not json").unwrap();
        assert!(load_skills_from_path(&skills_path).is_err());
    }

    #[test]
    fn diagnostics_report_includes_real_activity_data_and_no_keys_or_prompts() {
        let state = CueAppState {
            provider: ModelProvider::Anthropic,
            selected_model: "claude-sonnet-4-5".to_string(),
            api_key_input: "sk-ant-super-secret".to_string(),
            prompt_input: "secret typed prompt".to_string(),
            session_spend_usd: 0.42,
            daily_spending_limit_usd: 10,
            session_turns: 3,
            live_log: vec![
                "Loaded settings".to_string(),
                "Prompt: buy milk please".to_string(),
            ],
            settings: cue_core::AppSettings {
                live_dangerously: true,
                ..Default::default()
            },
            ..Default::default()
        };

        let report = diagnostics_report(&state, true);
        assert!(report.contains("Aere Cue"));
        assert!(report.contains("Anthropic / claude-sonnet-4-5"));
        assert!(report.contains("$0.42"));
        assert!(report.contains("Daily spending limit: $10.00"));
        assert!(report.contains("Session turns: 3"));
        assert!(report.contains("Live dangerously: true"));
        assert!(report.contains("SWM-Lite: on"));
        assert!(report.contains("Prompt: [omitted]"));
        assert!(!report.contains("sk-ant-super-secret"));
        assert!(!report.contains("secret typed prompt"));
        assert!(!report.contains("buy milk"));
        assert!(report.contains("Loaded settings"));
    }

    #[test]
    fn licence_lookup_finds_bundle_resources_and_cwd_fallback() {
        let dir = TempDir::new("licence");
        let bundle_exe = dir
            .path()
            .join("Cue.app")
            .join("Contents")
            .join("MacOS")
            .join("cue-gpui");
        let resources = dir
            .path()
            .join("Cue.app")
            .join("Contents")
            .join("Resources");
        fs::create_dir_all(bundle_exe.parent().unwrap()).unwrap();
        fs::create_dir_all(&resources).unwrap();
        fs::write(resources.join("LICENSE"), "MIT").unwrap();
        let found = find_licence_path_for(&bundle_exe, dir.path()).unwrap();
        assert!(found.is_file());
        assert!(found.ends_with(Path::new("Contents/Resources/LICENSE")));

        let other_cwd = TempDir::new("licence-cwd");
        fs::write(other_cwd.path().join("LICENSE"), "MIT").unwrap();
        let outside_exe = other_cwd.path().join("bin").join("cue-gpui");
        fs::create_dir_all(outside_exe.parent().unwrap()).unwrap();
        let found = find_licence_path_for(&outside_exe, other_cwd.path()).unwrap();
        assert!(found.is_file());
        assert!(found.ends_with("LICENSE"));
        assert_eq!(fs::read_to_string(&found).unwrap(), "MIT");

        let empty = TempDir::new("licence-none");
        let missing_exe = empty.path().join("bin").join("cue-gpui");
        assert_eq!(find_licence_path_for(&missing_exe, empty.path()), None);
    }

    fn push_api_key_text(state: &mut CueAppState, text: &str) -> bool {
        let mut cursor = TextCursorState {
            cursor: state.api_key_input.chars().count(),
            selection_anchor: None,
        };
        edit_insert(
            &mut state.api_key_input,
            &mut cursor,
            text,
            true,
            TEXT_FIELD_CHAR_LIMIT,
        )
    }

    #[test]
    fn text_editing_supports_cursor_movement_selection_copy_cut_paste_and_delete() {
        let mut text = String::new();
        let mut cursor = TextCursorState::default();

        // Typing inserts at cursor and advances it.
        assert!(edit_insert(
            &mut text,
            &mut cursor,
            "hello world",
            false,
            64
        ));
        assert_eq!(text, "hello world");
        assert_eq!(cursor.cursor, 11);

        // Left / Right arrows move inside the text and insert in the middle.
        for _ in 0..5 {
            edit_move_left(&text, &mut cursor, false);
        }
        assert_eq!(cursor.cursor, 6);
        assert!(edit_insert(&mut text, &mut cursor, "Cue ", false, 64));
        assert_eq!(text, "hello Cue world");
        assert_eq!(cursor.cursor, 10);

        // Forward Delete removes the character after the caret.
        assert!(edit_delete_forward(&mut text, &mut cursor));
        assert_eq!(text, "hello Cue orld");
        assert_eq!(cursor.cursor, 10);

        // Backspace removes the character before the caret.
        assert!(edit_backspace(&mut text, &mut cursor));
        assert_eq!(text, "hello Cueorld");
        assert_eq!(cursor.cursor, 9);

        // Shift+Left selects, Cmd+C copies selection, Cmd+X cuts selection.
        edit_move_left(&text, &mut cursor, true);
        edit_move_left(&text, &mut cursor, true);
        edit_move_left(&text, &mut cursor, true);
        assert_eq!(edit_selected_text(&text, &cursor).as_deref(), Some("Cue"));
        assert_eq!(
            edit_cut_selected(&mut text, &mut cursor).as_deref(),
            Some("Cue")
        );
        assert_eq!(text, "hello orld");
        assert_eq!(cursor.cursor, 6);

        // Home / End + Cmd+A + Paste replaces entire selection.
        edit_move_home(&text, &mut cursor, false);
        assert_eq!(cursor.cursor, 0);
        edit_move_end(&text, &mut cursor, false);
        assert_eq!(cursor.cursor, text.chars().count());
        edit_select_all(&text, &mut cursor);
        assert_eq!(
            edit_selected_text(&text, &cursor).as_deref(),
            Some("hello orld")
        );
        assert!(edit_insert(&mut text, &mut cursor, "sk-test-key", true, 64));
        assert_eq!(text, "sk-test-key");
        assert_eq!(cursor.cursor, 11);
        assert_eq!(cursor.selection_anchor, None);

        // Cmd+Backspace deletes to line start.
        assert!(edit_delete_to_line_start(&mut text, &mut cursor));
        assert_eq!(text, "");
        assert_eq!(cursor.cursor, 0);

        // Multi-byte UTF-8 characters never panic on cursor movement or deletion.
        assert!(edit_insert(&mut text, &mut cursor, "café☕", false, 64));
        edit_move_left(&text, &mut cursor, false);
        assert!(edit_backspace(&mut text, &mut cursor));
        assert_eq!(text, "caf☕");
    }

    #[test]
    fn blinking_caret_cadence_toggles_cleanly_at_half_period() {
        assert!(caret_visible_at(0));
        assert!(caret_visible_at(CARET_BLINK_HALF_PERIOD_MS - 1));
        assert!(!caret_visible_at(CARET_BLINK_HALF_PERIOD_MS));
        assert!(!caret_visible_at(CARET_BLINK_HALF_PERIOD_MS * 2 - 1));
        assert!(caret_visible_at(CARET_BLINK_HALF_PERIOD_MS * 2));
    }

    #[test]
    fn api_key_source_distinguishes_keychain_and_shell_environment() {
        assert_eq!(
            resolve_api_key_source(ModelProvider::OpenRouter, true, true, true),
            ApiKeySource::Keychain
        );
        assert_eq!(
            resolve_api_key_source(ModelProvider::OpenRouter, true, false, true),
            ApiKeySource::Environment
        );
        assert_eq!(
            resolve_api_key_source(ModelProvider::Anthropic, true, false, false),
            ApiKeySource::Environment
        );
        assert_eq!(
            resolve_api_key_source(ModelProvider::OpenAi, false, false, false),
            ApiKeySource::None
        );
        assert_eq!(
            resolve_api_key_source(ModelProvider::LocalOllama, true, false, false),
            ApiKeySource::None
        );
        assert_eq!(
            api_key_source_label(ApiKeySource::Keychain, false),
            "Saved in Keychain"
        );
        assert_eq!(
            api_key_source_label(ApiKeySource::Keychain, true),
            "Saved in macOS Keychain"
        );
        assert_eq!(
            api_key_source_label(ApiKeySource::Environment, false),
            "Loaded from shell environment"
        );
        assert_eq!(
            api_key_source_label(ApiKeySource::Environment, true),
            "Loaded from shell environment"
        );
        assert_eq!(
            normalize_api_key_status_message(
                ModelProvider::OpenRouter,
                "OpenRouter API key is configured in OS Keychain.",
                ApiKeySource::Environment,
            ),
            "OpenRouter API key is loaded from shell environment."
        );
        assert_eq!(
            normalize_api_key_status_message(
                ModelProvider::OpenRouter,
                "OpenRouter API key is configured in OS Keychain.",
                ApiKeySource::Keychain,
            ),
            "OpenRouter API key is configured in OS Keychain."
        );
        assert_eq!(
            api_key_status_kind("OpenRouter API key is loaded from shell environment."),
            ApiKeyStatusKind::Success
        );
    }

    #[test]
    fn settings_tab_switch_resets_detail_scroll_to_top() {
        reset_thread_state();
        SETTINGS_UI.with(|s| {
            s.borrow()
                .detail_scroll
                .set_offset(point(px(0.0), px(-180.0)));
        });
        let mut state = CueAppState::default();
        open_settings_destination(&mut state, SettingsDestination::Activity);
        let offset = SETTINGS_UI.with(|s| s.borrow().detail_scroll.offset());
        assert_eq!(offset, point(px(0.0), px(0.0)));
    }
}
