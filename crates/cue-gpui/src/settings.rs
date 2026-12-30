//! Aere Cue **Settings** window (a29 v2 Editorial Redesign in GPUI).
//!
//! Layout follows the approved 5-tab top-icon Aere editorial design:
//! - Warm Paper / Chalk on Slate dot-grid canvas (`672 × 620`), centered 5-tab top icon strip
//!   (**General**, **AI & Models**, **Voice & Keys**, **Safety**, **About**), and an independently
//!   scrollable page viewport (`ScrollHandle` + `overflow_y_scroll()`, reset to top on tab switch).
//! - Calm 1 px hairline grouped surfaces (`card` fill + `card_hairline` border, zero heavy
//!   borders or hard drop-shadows), airy uppercase section eyebrows, crisp 36×20 pill toggle
//!   switches, recessed segmented controls, and soft-tinted status pills.
//! - Preserves every real capability: live Seamless Ink Notch preview, `cue_core::acp` agent
//!   discovery/selection, Keychain & `~/.zshenv` API key management, local models, SWM-Lite +
//!   learned skills, live macOS permissions, auto-updater, MCP config copy, diagnostics, and
//!   530 ms blinking vermilion carets on all text inputs.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cue_audio::cues::TactileCue;
use cue_audio::parakeet::ParakeetModelChoice;
use cue_audio::tts::{CueVoiceChoice, ReplyVoiceSpeed};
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
    Window, canvas, div, point, prelude::FluentBuilder, px,
};
use serde::{Deserialize, Serialize};

use crate::app_state::{
    CueAppState, EffortLevel, InputField, ModelProvider, SettingsDestination, SettingsTab,
    current_utc_day_index, format_dollars,
};
use crate::confirm_card::checker_shadow_canvas;
use crate::mascot::render_cue_mascot_at;
use crate::runtime::{LocalSttStatus, RuntimeCommand};
use crate::theme::{ScribbleMetrics, ScribblePalette, scribble_pen, scribble_seed};
use crate::update_card::render_update_card;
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
/// keeping the advanced disclosure cleanly below on first paint.
const LIVE_DANGEROUSLY_DETAIL: &str = "Removes routine safeguards and confirmations, including after web content. Checkout, payment, purchase, and financial transactions always remain an absolute safeguard.";

// ---------------------------------------------------------------------------
// Top-icon pages (a29 v2: 5 clean tabs replacing the legacy 9-tab sidebar)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SettingsPage {
    General,
    AiModels,
    VoiceKeys,
    Safety,
    About,
}

impl SettingsPage {
    /// Canonical 5-tab top-icon strip order (a29 v2).
    const ALL: [Self; 5] = [
        Self::General,
        Self::AiModels,
        Self::VoiceKeys,
        Self::Safety,
        Self::About,
    ];

    const fn key(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::AiModels => "ai-models",
            Self::VoiceKeys => "voice-keys",
            Self::Safety => "safety",
            Self::About => "about",
        }
    }

    /// Short label shown below the icon in the top tab strip.
    const fn tab_label(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::AiModels => "AI & Models",
            Self::VoiceKeys => "Voice & Keys",
            Self::Safety => "Safety",
            Self::About => "About",
        }
    }

    /// Editorial serif page heading inside the viewport.
    const fn page_title(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::AiModels => "AI & Models",
            Self::VoiceKeys => "Voice & Shortcuts",
            Self::Safety => "Safety & Privacy",
            Self::About => "About & Updates",
        }
    }

    const fn summary(self) -> &'static str {
        match self {
            Self::General => "Startup, command bar & appearance",
            Self::AiModels => "Subscriptions, API keys & local models",
            Self::VoiceKeys => "How you summon, talk to & stop Cue",
            Self::Safety => "Risky actions, redaction & macOS permissions",
            Self::About => "Updates, diagnostics & developer tools",
        }
    }

    const fn icon(self) -> Icon {
        match self {
            Self::General => Icon::Gear,
            Self::AiModels => Icon::Sparkle,
            Self::VoiceKeys => Icon::Waveform,
            Self::Safety => Icon::ShieldLock,
            Self::About => Icon::MascotCard,
        }
    }
}

/// 3-way brain mode switcher in the **AI & Models** tab (a29 v2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AiBrainMode {
    Subscriptions,
    ApiKeys,
    Local,
}

impl AiBrainMode {
    const ALL: [Self; 3] = [Self::Subscriptions, Self::ApiKeys, Self::Local];

    const fn label(self) -> &'static str {
        match self {
            Self::Subscriptions => "Subscriptions",
            Self::ApiKeys => "API Keys",
            Self::Local => "Local",
        }
    }

    const fn from_provider(provider: ModelProvider) -> Self {
        if provider.is_acp() {
            Self::Subscriptions
        } else if matches!(provider, ModelProvider::LocalOllama) {
            Self::Local
        } else {
            Self::ApiKeys
        }
    }
}

/// Local runtime presets shown in AI & Models → Local.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LocalRuntimePreset {
    Ollama,
    LmStudio,
    Mlx,
}

impl LocalRuntimePreset {
    const ALL: [Self; 3] = [Self::Ollama, Self::LmStudio, Self::Mlx];

    const fn label(self) -> &'static str {
        match self {
            Self::Ollama => "Ollama",
            Self::LmStudio => "LM Studio",
            Self::Mlx => "MLX",
        }
    }

    const fn endpoint(self) -> &'static str {
        match self {
            Self::Ollama => "http://localhost:11434/v1",
            Self::LmStudio => "http://localhost:1234/v1",
            Self::Mlx => "http://localhost:8080/v1",
        }
    }

    const fn default_model(self) -> &'static str {
        match self {
            Self::Ollama => "qwen2.5-vl:7b",
            Self::LmStudio => "qwen2.5-vl-7b",
            Self::Mlx => "mlx-vlm/Qwen2.5-VL",
        }
    }
}

/// Interactive shortcut tile preview selection in Voice & Keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoiceShortcutPreview {
    TalkType,
    ToggleCue,
    MuteMic,
    EmergencyStop,
}

impl VoiceShortcutPreview {
    const fn pose(self) -> CuePose {
        match self {
            Self::TalkType => CuePose::Listening,
            Self::ToggleCue => CuePose::Resting,
            Self::MuteMic => CuePose::Paused,
            Self::EmergencyStop => CuePose::Error,
        }
    }

    fn caption(self, ptt_shortcut: &str) -> String {
        match self {
            Self::TalkType => {
                format!("Hold {ptt_shortcut} to speak. Double-tap to type instead.")
            }
            Self::ToggleCue => {
                "Toggles Cue on or off completely, including the microphone.".to_string()
            }
            Self::MuteMic => {
                "Mutes the mic while letting active tasks finish. You can keep typing.".to_string()
            }
            Self::EmergencyStop => {
                "Press Esc twice anytime to immediately halt whatever Cue is doing.".to_string()
            }
        }
    }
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
    api_key_len: usize,
    window: &mut Window,
    cx: &mut Context<ScribbleApp>,
) {
    apply_saved_reduce_motion(cx);
    let focus_handle = TEXT_UI.with(|t| {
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
        ui.focus_handles[idx].clone()
    });
    if let Some(handle) = focus_handle.as_ref() {
        window.focus(handle, cx);
    }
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
    /// Page chosen within the `SettingsTab::McpAndShortcuts` group (`AiModels` or `About`).
    bottom_page: SettingsPage,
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
    acp_models: HashMap<cue_core::AcpAgentKind, cue_core::AcpModelCatalog>,
    acp_models_loading: HashSet<cue_core::AcpAgentKind>,
    acp_models_error: HashMap<cue_core::AcpAgentKind, String>,
    override_env_key: bool,
    testing_api_provider: Option<ModelProvider>,
    permissions_refresh_running: bool,
    skills_message: Option<String>,
    api_key_deeplink_page: bool,
    notch_preview_expanded: bool,
    skills_drawer_open: bool,
    mcp_drawer_open: bool,
    ai_brain_mode: Option<AiBrainMode>,
    local_runtime_preset: LocalRuntimePreset,
    voice_shortcut_preview: VoiceShortcutPreview,
    detail_scroll: ScrollHandle,
    last_rendered_page: Option<SettingsPage>,
}

impl Default for SettingsUi {
    fn default() -> Self {
        Self {
            bottom_page: SettingsPage::AiModels,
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
            acp_models: HashMap::new(),
            acp_models_loading: HashSet::new(),
            acp_models_error: HashMap::new(),
            override_env_key: false,
            testing_api_provider: None,
            permissions_refresh_running: false,
            skills_message: None,
            api_key_deeplink_page: false,
            notch_preview_expanded: false,
            skills_drawer_open: false,
            mcp_drawer_open: false,
            ai_brain_mode: None,
            local_runtime_preset: LocalRuntimePreset::Ollama,
            voice_shortcut_preview: VoiceShortcutPreview::TalkType,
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
#[allow(dead_code)]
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
    Sparkle,
    MascotCard,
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
        Icon::Sparkle => {
            icon_paint(bounds, color, Some(1.75), window, |b, m| {
                push_poly(
                    b,
                    &[
                        (12.0, 3.0),
                        (14.1, 8.9),
                        (20.0, 11.0),
                        (14.1, 13.1),
                        (12.0, 19.0),
                        (9.9, 13.1),
                        (4.0, 11.0),
                        (9.9, 8.9),
                    ],
                    m,
                );
                b.close();
            });
        }
        Icon::MascotCard => {
            icon_paint(bounds, color, Some(1.75), window, |b, m| {
                push_round_rect(b, 6.0, 4.0, 18.0, 20.0, 2.5, m);
                push_poly(b, &[(6.0, 8.6), (18.0, 8.6)], m);
            });
            icon_paint(bounds, color, None, window, |b, m| {
                push_circle(b, 10.0, 13.5, 1.1, m);
                push_circle(b, 14.0, 13.5, 1.1, m);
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
            focus_text_target(target, 0, window, cx);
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
// Aere Editorial v2 Settings building blocks (calm 1px hairlines & pill switches)
// ---------------------------------------------------------------------------

/// Crisp 36×20 pill toggle switch matching `a29 (v2)` `.switch`.
///
/// Off: `dots` track with left-aligned 16 px circular thumb.
/// On: `ink` track with right-aligned `on_ink` thumb (or `vermilion` track with warm-white
/// thumb when `danger` is true, used for "I like to live dangerously").
fn pill_switch(
    id: impl Into<SharedString>,
    on: bool,
    danger: bool,
    palette: ScribblePalette,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let track_bg = if on {
        if danger {
            palette.vermilion
        } else {
            palette.ink
        }
    } else if palette.is_dark {
        gpui::rgb(0x33322E).into()
    } else {
        gpui::rgb(0xDDD9CE).into()
    };
    let thumb_bg = if on {
        if danger {
            gpui::rgb(0xFFFDF8).into()
        } else {
            palette.on_ink
        }
    } else if palette.is_dark {
        gpui::rgb(0xF0EEE6).into()
    } else {
        palette.card
    };
    div()
        .id(id.into())
        .cursor_pointer()
        .flex_shrink_0()
        .flex()
        .flex_row()
        .items_center()
        .w(px(36.0))
        .h(px(20.0))
        .p(px(2.0))
        .rounded(px(999.0))
        .bg(track_bg)
        .on_click(on_click)
        .child(
            div()
                .w(px(16.0))
                .h(px(16.0))
                .rounded(px(999.0))
                .bg(thumb_bg)
                .when(on, |thumb| thumb.ml(px(16.0))),
        )
}

/// Editorial page header: 24 pt italic serif title + 48 px vermilion rule on the left,
/// muted subtitle or custom trailing control on the right (sits directly on paper canvas).
fn editorial_page_header(
    page: SettingsPage,
    trailing: Option<Div>,
    palette: ScribblePalette,
) -> Div {
    let right = trailing.unwrap_or_else(|| {
        div()
            .pb(px(3.0))
            .text_size(px(12.0))
            .text_color(palette.muted_ink)
            .child(page.summary())
    });
    div()
        .flex()
        .flex_row()
        .items_end()
        .justify_between()
        .gap(px(12.0))
        .w_full()
        .pb(px(4.0))
        .child(
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(px(3.0))
                .child(serif_title(page.page_title(), 24.0, palette.ink))
                .child(title_underline(
                    palette,
                    48.0,
                    4.0,
                    &format!("settings.header.{}", page.key()),
                )),
        )
        .child(right)
}

/// Airy uppercase section eyebrow sitting cleanly above a 1 px hairline group.
fn section_eyebrow(label: &str, trailing: Option<Div>, palette: ScribblePalette) -> Div {
    let mut row = div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .px(px(2.0))
        .child(
            div()
                .text_size(px(11.0))
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(palette.muted_ink)
                .child(label.to_uppercase()),
        );
    if let Some(trailing) = trailing {
        row = row.child(trailing);
    }
    row
}

/// Calm 1 px hairline grouped surface (`card` fill, `card_hairline` border & row dividers).
fn hairline_group(palette: ScribblePalette, rows: Vec<Div>) -> Div {
    let mut list = div().flex().flex_col();
    for (index, row) in rows.into_iter().enumerate() {
        if index > 0 {
            list = list.child(
                div()
                    .flex_shrink_0()
                    .h(px(1.0))
                    .w_full()
                    .bg(palette.card_hairline),
            );
        }
        list = list.child(row);
    }
    div()
        .flex()
        .flex_col()
        .w_full()
        .bg(palette.card)
        .rounded(px(12.0))
        .border(px(1.0))
        .border_color(palette.card_hairline)
        .overflow_hidden()
        .child(list)
}

/// Eyebrow + 1 px hairline grouped card.
fn titled_group(
    eyebrow: &str,
    eyebrow_trailing: Option<Div>,
    palette: ScribblePalette,
    rows: Vec<Div>,
) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .w_full()
        .when(!eyebrow.is_empty(), |section| {
            section.child(section_eyebrow(eyebrow, eyebrow_trailing, palette))
        })
        .child(hairline_group(palette, rows))
}

/// Recessed segmented control track (`paper` inset + 1 px `card_hairline` border).
fn segmented_bar(palette: ScribblePalette, buttons: Vec<Div>) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .flex_shrink_0()
        .gap(px(2.0))
        .p(px(2.0))
        .rounded(px(8.0))
        .bg(palette.paper)
        .border(px(1.0))
        .border_color(palette.card_hairline)
        .children(buttons)
}

/// Single option inside [`segmented_bar`].
fn segmented_btn(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    active: bool,
    palette: ScribblePalette,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Div {
    div().flex_shrink_0().child(
        div()
            .id(id.into())
            .cursor_pointer()
            .flex()
            .items_center()
            .justify_center()
            .px(px(10.0))
            .py(px(4.5))
            .rounded(px(6.0))
            .bg(if active {
                palette.card
            } else {
                palette.card.opacity(0.0)
            })
            .when(active, |btn| {
                btn.border(px(1.0)).border_color(palette.card_hairline)
            })
            .text_size(px(11.5))
            .font_weight(if active {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::MEDIUM
            })
            .text_color(if active {
                palette.ink
            } else {
                palette.muted_ink
            })
            .hover(move |style| style.text_color(palette.ink))
            .on_click(on_click)
            .child(label.into()),
    )
}

/// Soft-tinted quiet status pill with optional 6 px circular status dot.
fn status_pill(
    text: impl Into<SharedString>,
    fg: Hsla,
    bg: Hsla,
    with_dot: bool,
    mono: bool,
) -> Div {
    let mut pill = div()
        .flex_shrink_0()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(5.0))
        .px(px(8.0))
        .py(px(2.0))
        .rounded(px(999.0))
        .bg(bg)
        .text_size(px(if mono { 10.5 } else { 11.0 }))
        .font_weight(FontWeight::MEDIUM)
        .text_color(fg);
    if mono {
        pill = pill.font_family("Menlo");
    }
    if with_dot {
        pill = pill.child(div().w(px(6.0)).h(px(6.0)).rounded(px(999.0)).bg(fg));
    }
    pill.child(text.into())
}

/// Quiet transparent text button (used for eyebrow actions like `Check again` / `Refresh`).
fn quiet_button(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    palette: ScribblePalette,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Div {
    div().flex_shrink_0().child(
        div()
            .id(id.into())
            .cursor_pointer()
            .px(px(8.0))
            .py(px(3.5))
            .rounded(px(6.0))
            .text_size(px(11.5))
            .font_weight(FontWeight::MEDIUM)
            .text_color(palette.muted_ink)
            .hover(move |style| style.bg(palette.card).text_color(palette.ink))
            .on_click(on_click)
            .child(label.into()),
    )
}

/// Calm inline disclosure toggle (`▸` / `▾`).
fn disclosure_button(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    expanded: bool,
    palette: ScribblePalette,
    actions: &AppActions,
    on_click: impl Fn(&mut ScribbleApp, &mut Window, &mut Context<ScribbleApp>) + 'static,
) -> Stateful<Div> {
    let arrow = if expanded { "▾ " } else { "▸ " };
    let text = format!("{arrow}{}", label.into());
    div()
        .id(id.into())
        .cursor_pointer()
        .flex()
        .flex_row()
        .items_center()
        .px(px(2.0))
        .py(px(6.0))
        .text_size(px(12.0))
        .font_weight(FontWeight::MEDIUM)
        .text_color(palette.muted_ink)
        .hover(move |style| style.text_color(palette.ink))
        .on_click(actions.click(on_click))
        .child(text)
}

fn setting_label(
    title: impl Into<SharedString>,
    detail: Option<&str>,
    detail_tint: Option<Hsla>,
    palette: ScribblePalette,
) -> Div {
    setting_label_with_badge(title, None, detail, detail_tint, palette)
}

fn setting_label_with_badge(
    title: impl Into<SharedString>,
    badge: Option<Div>,
    detail: Option<&str>,
    detail_tint: Option<Hsla>,
    palette: ScribblePalette,
) -> Div {
    let mut title_row = div()
        .flex()
        .flex_row()
        .items_center()
        .flex_wrap()
        .gap(px(8.0))
        .child(
            div()
                .text_size(px(13.0))
                .font_weight(FontWeight::MEDIUM)
                .line_height(px(17.5))
                .text_color(palette.ink)
                .child(title.into()),
        );
    if let Some(badge) = badge {
        title_row = title_row.child(badge);
    }
    let mut label = div()
        .flex()
        .flex_col()
        .gap(px(2.0))
        .flex_1()
        .min_w_0()
        .child(title_row);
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

/// Airy setting row (`13 px` vertical, `16 px` horizontal padding).
fn labeled_row(label: Div, trailing: Vec<Div>, _palette: ScribblePalette) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(16.0))
        .px(px(16.0))
        .py(px(13.0))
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

/// Compact row for inline permissions (`10 px` vertical padding).
fn compact_row(label: Div, trailing: Vec<Div>) -> Div {
    div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(16.0))
        .px(px(16.0))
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

#[allow(clippy::too_many_arguments)]
fn pill_toggle_row(
    palette: ScribblePalette,
    id: impl Into<SharedString>,
    title: impl Into<SharedString>,
    badge: Option<Div>,
    detail: Option<&str>,
    detail_tint: Option<Hsla>,
    on: bool,
    danger: bool,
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
    trailing.push(div().child(pill_switch(
        toggle_id,
        on,
        danger,
        palette,
        actions.click(on_toggle),
    )));
    labeled_row(
        setting_label_with_badge(title, badge, detail, detail_tint, palette),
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
        .px(px(16.0))
        .py(px(10.0));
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

fn page_fade(id: String, content: Div) -> Div {
    let element_id = ElementId::Name(id.into());
    div().w_full().child(content.with_animation(
        element_id,
        Animation::new(Duration::from_millis(180)).with_easing(gpui::ease_out_quint()),
        |this, delta| this.opacity(delta),
    ))
}

// ---------------------------------------------------------------------------
// Entry point & 5-tab top navigation
// ---------------------------------------------------------------------------

fn resolve_active_page(tab: SettingsTab) -> SettingsPage {
    match tab {
        SettingsTab::General => SettingsPage::General,
        SettingsTab::VoiceAndAudio => SettingsPage::VoiceKeys,
        SettingsTab::PrivacyAndSafety => SettingsPage::Safety,
        SettingsTab::McpAndShortcuts => SETTINGS_UI.with(|s| match s.borrow().bottom_page {
            SettingsPage::About => SettingsPage::About,
            _ => SettingsPage::AiModels,
        }),
    }
}

fn page_to_tab(page: SettingsPage) -> SettingsTab {
    match page {
        SettingsPage::General => SettingsTab::General,
        SettingsPage::VoiceKeys => SettingsTab::VoiceAndAudio,
        SettingsPage::Safety => SettingsTab::PrivacyAndSafety,
        SettingsPage::AiModels | SettingsPage::About => SettingsTab::McpAndShortcuts,
    }
}

fn resolve_ai_brain_mode(provider: ModelProvider) -> AiBrainMode {
    SETTINGS_UI.with(|s| {
        s.borrow()
            .ai_brain_mode
            .unwrap_or_else(|| AiBrainMode::from_provider(provider))
    })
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

/// Polls native permission state once a second while the Safety tab is open, so grants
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
                if page != SettingsPage::Safety || !settings_open {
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

fn select_page(page: SettingsPage, this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    let tab = page_to_tab(page);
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
    if page == SettingsPage::Safety {
        start_permissions_live_refresh(cx);
    }
    if page == SettingsPage::AiModels
        && let Some(agent) = this.state.provider.acp_agent()
    {
        start_acp_model_discovery(agent, false, cx);
    }
    cx.notify();
}

/// Deep-links the Settings window to a destination requested from outside (for example the
/// menu bar popover's model row / `Activity…` row). Updates both `state.settings_tab` and the
/// local `SETTINGS_UI.bottom_page` so the next `render_settings_view` shows the requested page.
pub fn open_settings_destination(state: &mut CueAppState, destination: SettingsDestination) {
    let (page, brain_mode) = match destination {
        SettingsDestination::General => (SettingsPage::General, None),
        SettingsDestination::ModelKeys => (SettingsPage::AiModels, None),
        SettingsDestination::Activity => (SettingsPage::AiModels, Some(AiBrainMode::ApiKeys)),
        SettingsDestination::Voice => (SettingsPage::VoiceKeys, None),
        SettingsDestination::Safety => (SettingsPage::Safety, None),
    };
    // The API Keys page must never mix a cloud provider header with a local / ACP key row.
    // When the deep link lands there from Local or a subscription agent, align the provider
    // with the page's brain mode first so the next render is internally consistent.
    if destination == SettingsDestination::Activity
        && !matches!(
            state.provider,
            ModelProvider::OpenRouter
                | ModelProvider::Anthropic
                | ModelProvider::OpenAi
                | ModelProvider::Google
        )
    {
        state.api_key_input.clear();
        state.show_api_key = false;
        state.api_key_status = None;
        state.select_provider(ModelProvider::OpenRouter);
    }
    state.set_settings_tab(page_to_tab(page));
    SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        ui.bottom_page = page;
        ui.ai_brain_mode = brain_mode;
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

/// Renders the Aere Cue Settings window (a29 v2): centered 5-tab top icon strip over the
/// Warm Paper / Chalk on Slate dot-grid canvas and a smoothly scrollable page viewport.
pub fn render_settings_view(app: &ScribbleApp, actions: &AppActions) -> Div {
    ensure_settings_loaded();
    sync_api_key_status_cache(app.state.api_key_status.as_deref());
    let palette = ScribblePalette::for_mode(app.state.settings.theme);
    // Onboarding's "Add API key" deep link focuses the API field on the General tab; land on
    // AI & Models → API Keys and stay there until the user chooses another tab.
    let api_key_deeplink = app.state.settings_tab == SettingsTab::General
        && app.state.focused_input == Some(InputField::SettingsApiKey);
    if api_key_deeplink {
        SETTINGS_UI.with(|s| {
            let mut ui = s.borrow_mut();
            ui.api_key_deeplink_page = true;
            ui.ai_brain_mode = Some(AiBrainMode::ApiKeys);
        });
    }
    let active = if SETTINGS_UI.with(|s| s.borrow().api_key_deeplink_page)
        && app.state.settings_tab == SettingsTab::General
    {
        SettingsPage::AiModels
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
        SettingsPage::General => render_general_page(app, palette, actions),
        SettingsPage::AiModels => render_ai_models_page(app, palette, actions),
        SettingsPage::VoiceKeys => render_voice_keys_page(app, palette, actions),
        SettingsPage::Safety => render_safety_page(app, palette, actions),
        SettingsPage::About => render_about_page(app, palette, actions),
    };
    let page = if reduced_motion_active(app) {
        div().w_full().child(page)
    } else {
        page_fade(format!("settings-page-{}", active.key()), page)
    };

    div()
        .relative()
        .flex()
        .flex_col()
        .w_full()
        .h_full()
        .min_h(px(0.0))
        .overflow_hidden()
        .bg(palette.paper)
        .child(dot_grid(palette))
        // Centered 5-tab top icon-over-label strip
        .child(render_top_tab_strip(active, palette, actions))
        // Independently scrollable editorial page viewport
        .child(
            div()
                .id("settings-detail-scroll")
                .flex()
                .flex_col()
                .flex_1()
                .w_full()
                .min_h(px(0.0))
                .overflow_y_scroll()
                .track_scroll(&detail_scroll)
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .flex_shrink_0()
                        .w_full()
                        .px(px(32.0))
                        .pt(px(24.0))
                        .pb(px(32.0))
                        .child(page),
                ),
        )
}

// ---------------------------------------------------------------------------
// Top Icon-over-Label Tab Strip (5 tabs)
// ---------------------------------------------------------------------------

fn render_top_tab_strip(
    active: SettingsPage,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let mut strip = div()
        .flex_shrink_0()
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px(6.0))
        .w_full()
        .px(px(20.0))
        .pt(px(10.0))
        .pb(px(12.0))
        .border_b(px(1.0))
        .border_color(palette.card_hairline);

    for page in SettingsPage::ALL {
        let selected = page == active;
        let tab = div()
            .id(SharedString::from(format!("settings-nav-{}", page.key())))
            .relative()
            .cursor_pointer()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(px(4.0))
            .w(px(108.0))
            .h(px(58.0))
            .rounded(px(10.0))
            .bg(if selected {
                palette.card
            } else {
                palette.card.opacity(0.0)
            })
            .border(px(1.0))
            .border_color(if selected {
                palette.subtle_border
            } else {
                palette.subtle_border.opacity(0.0)
            })
            .hover(move |style| {
                if selected {
                    style
                } else {
                    style.bg(palette.ink.opacity(0.04)).text_color(palette.ink)
                }
            })
            .on_click(actions.click(move |this, _window, cx| {
                select_page(page, this, cx);
            }))
            .child(icon(
                page.icon(),
                20.0,
                if selected {
                    palette.ink
                } else {
                    palette.muted_ink
                },
            ))
            .child(
                div()
                    .text_size(px(11.0))
                    .line_height(px(13.0))
                    .font_weight(if selected {
                        FontWeight::SEMIBOLD
                    } else {
                        FontWeight::MEDIUM
                    })
                    .text_color(if selected {
                        palette.ink
                    } else {
                        palette.muted_ink
                    })
                    .child(page.tab_label()),
            )
            .when(selected, |tab| {
                tab.child(
                    div()
                        .absolute()
                        .bottom(px(4.0))
                        .w(px(16.0))
                        .h(px(2.0))
                        .rounded(px(2.0))
                        .bg(palette.vermilion),
                )
            });
        strip = strip.child(tab);
    }

    strip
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
        return format!("{}. No API key required.", agent.subscription_note());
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
                    focus_text_target(
                        TextTarget::ApiKey,
                        this.state.api_key_input.chars().count(),
                        window,
                        cx,
                    );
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

fn step_spending_limit(current: u32, delta: i32) -> u32 {
    let idx = SPENDING_LIMITS
        .iter()
        .position(|&v| v == current)
        .unwrap_or_else(|| {
            SPENDING_LIMITS
                .iter()
                .position(|&v| v >= current)
                .unwrap_or(0)
        }) as i32;
    let next = (idx + delta).clamp(0, SPENDING_LIMITS.len() as i32 - 1) as usize;
    SPENDING_LIMITS[next]
}

fn render_notch_preview_card(
    app: &ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let expanded = SETTINGS_UI.with(|s| s.borrow().notch_preview_expanded);
    let bar_mode = app.state.always_on_top_hud;
    let notch_bg: Hsla = if palette.is_dark {
        gpui::rgb(0x080807).into()
    } else {
        gpui::rgb(0x121211).into()
    };
    let notch_ink: Hsla = if palette.is_dark {
        gpui::rgb(0xF0EEE6).into()
    } else {
        gpui::rgb(0xF2F0E8).into()
    };
    let (pill_w, pill_h) = if expanded {
        (384.0, 52.0)
    } else if bar_mode {
        (236.0, 29.0)
    } else {
        (118.0, 21.0)
    };
    let toggle_notch = actions.click(|_this, _window, cx| {
        let now_expanded = SETTINGS_UI.with(|s| {
            let mut ui = s.borrow_mut();
            ui.notch_preview_expanded = !ui.notch_preview_expanded;
            ui.notch_preview_expanded
        });
        if now_expanded {
            reset_caret_blink();
            ensure_caret_blink_timer(cx);
        }
        cx.notify();
    });

    let pill_content = if expanded {
        div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(10.0))
            .w_full()
            .px(px(14.0))
            .child(render_cue_mascot_at(CuePose::Listening, palette, 28.0))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .text_size(px(12.0))
                    .text_color(notch_ink)
                    .child("Summarize my unread emails")
                    .child(blinking_caret_bar(12.0, palette)),
            )
    } else if bar_mode {
        div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .w_full()
            .px(px(12.0))
            .child(
                div()
                    .w(px(26.0))
                    .h(px(2.0))
                    .rounded(px(2.0))
                    .bg(palette.vermilion),
            )
            .child(
                div()
                    .text_size(px(10.5))
                    .text_color(notch_ink.opacity(0.85))
                    .child(format!("Type or hold {}…", app.state.push_to_talk_shortcut)),
            )
    } else {
        div().flex().items_center().justify_center().child(
            div()
                .w(px(26.0))
                .h(px(2.0))
                .rounded(px(2.0))
                .bg(palette.vermilion.opacity(0.85)),
        )
    };

    let caption = if expanded {
        "Glides open from the notch. Type or speak directly, then press Return."
    } else if bar_mode {
        "Compact command bar stays visible at the top of your screen while Cue is idle."
    } else {
        "Rests quietly in your notch. Hover or press ⌥ Space to glide open."
    };

    div()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .w_full()
        .px(px(16.0))
        .pt(px(14.0))
        .pb(px(16.0))
        .rounded(px(12.0))
        .bg(palette.card)
        .border(px(1.0))
        .border_color(palette.card_hairline)
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(px(11.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.muted_ink)
                        .child("NOTCH PREVIEW"),
                )
                .child(form_button(
                    "settings-notch-preview-btn",
                    if expanded {
                        "Collapse"
                    } else {
                        "Try Peek & Type"
                    },
                    palette,
                    false,
                    false,
                    false,
                    actions.click(|_this, _window, cx| {
                        let now_expanded = SETTINGS_UI.with(|s| {
                            let mut ui = s.borrow_mut();
                            ui.notch_preview_expanded = !ui.notch_preview_expanded;
                            ui.notch_preview_expanded
                        });
                        if now_expanded {
                            reset_caret_blink();
                            ensure_caret_blink_timer(cx);
                        }
                        cx.notify();
                    }),
                )),
        )
        .child(
            div()
                .relative()
                .flex()
                .flex_col()
                .items_center()
                .w_full()
                .h(px(106.0))
                .rounded(px(9.0))
                .bg(palette.paper)
                .border(px(1.0))
                .border_color(palette.card_hairline)
                .overflow_hidden()
                // Miniature macOS menubar
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .w_full()
                        .h(px(20.0))
                        .px(px(12.0))
                        .bg(palette.ink.opacity(0.04))
                        .border_b(px(1.0))
                        .border_color(palette.card_hairline)
                        .text_size(px(10.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(palette.muted_ink)
                        .child("Aere Cue")
                        .child("22:15"),
                )
                // Seamless Ink Notch pill
                .child(
                    div()
                        .id("settings-notch-pill")
                        .cursor_pointer()
                        .absolute()
                        .top_0()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_center()
                        .w(px(pill_w))
                        .h(px(pill_h))
                        .rounded_b(px(11.0))
                        .bg(notch_bg)
                        .on_click(toggle_notch)
                        .child(pill_content),
                )
                // Caption
                .child(
                    div()
                        .mt_auto()
                        .mb(px(9.0))
                        .text_size(px(11.0))
                        .text_color(palette.muted_ink)
                        .child(caption),
                ),
        )
}

fn render_general_page(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let theme = state.settings.theme;
    let snapshot = SETTINGS_UI.with(|s| s.borrow().snapshot());
    let skills_open = SETTINGS_UI.with(|s| s.borrow().skills_drawer_open);
    let skills_message = SETTINGS_UI.with(|s| s.borrow().skills_message.clone());

    let skills_path = effective_settings_path().map(|path| swm_skills_path(&path));
    let (skills, skills_load_error) = match skills_path.as_deref() {
        Some(path) => match load_skills_from_path(path) {
            Ok(list) => (list, None),
            Err(err) => (Vec::new(), Some(err)),
        },
        None => (Vec::new(), None),
    };
    let skill_count = skills.len();
    let skills_badge_label = if skill_count == 1 {
        "1 skill".to_string()
    } else {
        format!("{skill_count} skills")
    };

    // ---- Behavior & Appearance
    let launch_detail = snapshot
        .launch_at_login_error
        .clone()
        .unwrap_or_else(|| "Start Cue automatically when you sign in.".to_string());
    let launch_detail_tint = snapshot
        .launch_at_login_error
        .as_ref()
        .map(|_| palette.amber);

    let appearance_seg = segmented_bar(
        palette,
        vec![
            segmented_btn(
                "settings-theme-warm",
                "Light",
                theme == ThemeMode::WarmPaper,
                palette,
                actions.click(|this, _window, _cx| {
                    this.set_theme(ThemeMode::WarmPaper);
                }),
            ),
            segmented_btn(
                "settings-theme-slate",
                "Dark",
                theme == ThemeMode::ChalkOnSlate,
                palette,
                actions.click(|this, _window, _cx| {
                    this.set_theme(ThemeMode::ChalkOnSlate);
                }),
            ),
        ],
    );

    let behavior_rows = vec![
        pill_toggle_row(
            palette,
            "settings-launch-at-login",
            "Launch at login",
            None,
            Some(launch_detail.as_str()),
            launch_detail_tint,
            snapshot.launch_at_login,
            false,
            None,
            actions,
            |_this, _window, _cx| {
                let next = !launch_at_login_enabled();
                set_launch_at_login(next);
            },
        ),
        pill_toggle_row(
            palette,
            "settings-always-show-command-bar",
            "Always show command bar",
            None,
            Some("Keep a compact bar visible while idle."),
            None,
            state.always_on_top_hud,
            false,
            None,
            actions,
            |this, _window, _cx| {
                this.toggle_always_on_top();
            },
        ),
        labeled_row(
            setting_label(
                "Appearance",
                Some("Warm Paper or Chalk on Slate."),
                None,
                palette,
            ),
            vec![appearance_seg],
            palette,
        ),
        pill_toggle_row(
            palette,
            "settings-reduce-motion",
            "Reduce motion",
            None,
            Some("Use short fades instead of spring glides."),
            None,
            snapshot.reduce_motion,
            false,
            None,
            actions,
            |_this, _window, cx| {
                toggle_reduce_motion(cx);
            },
        ),
    ];

    // ---- World Model & Routines
    let skills_pill = status_pill(
        skills_badge_label,
        if snapshot.swm_lite_enabled && skill_count > 0 {
            palette.emerald
        } else {
            palette.muted_ink
        },
        if snapshot.swm_lite_enabled && skill_count > 0 {
            palette.emerald_soft
        } else {
            palette.paper
        },
        false,
        false,
    );
    let mut world_rows = vec![
        pill_toggle_row(
            palette,
            "settings-swm-lite",
            "Symbolic World Model",
            Some(skills_pill),
            Some("Reuses verified steps on repeated tasks."),
            None,
            snapshot.swm_lite_enabled,
            false,
            None,
            actions,
            |_this, _window, _cx| {
                toggle_swm_lite_enabled();
            },
        ),
        labeled_row(
            setting_label(
                "Saved routines",
                Some("Stored locally on this Mac (swm_skills.json)."),
                None,
                palette,
            ),
            vec![form_button(
                "settings-skills-manage-toggle",
                if skills_open {
                    "Hide ▴"
                } else {
                    "Manage ▾"
                },
                palette,
                false,
                false,
                false,
                actions.click(|_this, _window, cx| {
                    SETTINGS_UI.with(|s| {
                        let mut ui = s.borrow_mut();
                        ui.skills_drawer_open = !ui.skills_drawer_open;
                    });
                    cx.notify();
                }),
            )],
            palette,
        ),
    ];
    if let Some(error) = snapshot.swm_lite_error.as_deref() {
        world_rows.push(note_row(
            palette,
            Some(Icon::Info),
            Some(palette.amber),
            error,
        ));
    }
    if skills_open {
        let mut drawer = div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .px(px(16.0))
            .py(px(12.0));
        if let Some(err) = skills_load_error.as_deref() {
            drawer = drawer.child(
                div()
                    .text_size(px(11.5))
                    .text_color(palette.amber)
                    .child(format!("Could not read saved skills: {err}")),
            );
        }
        if let Some(msg) = skills_message.as_deref() {
            drawer = drawer.child(
                div()
                    .text_size(px(11.5))
                    .text_color(palette.muted_ink)
                    .child(msg.to_string()),
            );
        }
        if skills.is_empty() {
            drawer = drawer.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(palette.muted_ink)
                            .child("No saved routines yet. Ask Cue to remember a workflow."),
                    )
                    .child(quiet_button(
                        "settings-skills-refresh",
                        "Refresh",
                        palette,
                        actions.click(|_this, _window, cx| {
                            SETTINGS_UI.with(|s| s.borrow_mut().skills_message = None);
                            cx.notify();
                        }),
                    )),
            );
        } else {
            let mut flow = div()
                .flex()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap(px(6.0));
            for skill in &skills {
                let skill_id = skill.id.clone();
                let skill_name = if skill.name.trim().is_empty() {
                    skill.id.clone()
                } else {
                    skill.name.clone()
                };
                let remove_name = skill_name.clone();
                let chip = div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(5.0))
                    .pl(px(9.0))
                    .pr(px(5.0))
                    .py(px(3.5))
                    .rounded(px(999.0))
                    .bg(palette.paper)
                    .border(px(1.0))
                    .border_color(palette.card_hairline)
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(palette.ink)
                            .child(skill_name),
                    )
                    .child(
                        div()
                            .id(SharedString::from(format!(
                                "settings-skill-delete-{skill_id}"
                            )))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .w(px(14.0))
                            .h(px(14.0))
                            .rounded(px(7.0))
                            .hover(|style| style.opacity(0.65))
                            .on_click(actions.click(move |_this, _window, cx| {
                                let result = effective_settings_path()
                                    .map(|path| {
                                        delete_skill_from_path(&swm_skills_path(&path), &skill_id)
                                    })
                                    .unwrap_or_else(|| Ok(false));
                                let message = match result {
                                    Ok(true) => {
                                        format!("Removed routine \u{201C}{remove_name}\u{201D}.")
                                    }
                                    Ok(false) => format!(
                                        "Routine \u{201C}{remove_name}\u{201D} was already removed."
                                    ),
                                    Err(err) => format!("Could not remove routine: {err}"),
                                };
                                SETTINGS_UI.with(|s| s.borrow_mut().skills_message = Some(message));
                                cx.notify();
                            }))
                            .child(icon(Icon::X, 8.5, palette.muted_ink)),
                    );
                flow = flow.child(chip);
            }
            drawer = drawer.child(flow);
        }
        world_rows.push(drawer);
    }

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .w_full()
        .child(editorial_page_header(SettingsPage::General, None, palette))
        .child(render_notch_preview_card(app, palette, actions))
        .child(titled_group(
            "Behavior & Appearance",
            None,
            palette,
            behavior_rows,
        ))
        .child(titled_group(
            "World Model & Routines",
            None,
            palette,
            world_rows,
        ))
}

/// `SettingsKeyRow` input: paper field, mono 12, masked unless `show_api_key`,
/// with a crisp 530 ms blinking vermilion caret and full cursor/selection editing.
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
        .px(px(10.0))
        .rounded(px(8.0))
        .bg(palette.paper)
        .border(px(if is_focused { 1.5 } else { 1.0 }))
        .border_color(if is_focused {
            palette.vermilion
        } else {
            palette.card_hairline
        })
        .overflow_hidden()
        .font_family("Menlo")
        .text_size(px(12.0))
        .line_height(px(height - 2.0))
        .on_click(actions.click(|this, window, cx| {
            this.state
                .set_focused_input(Some(InputField::SettingsApiKey));
            focus_text_target(
                TextTarget::ApiKey,
                this.state.api_key_input.chars().count(),
                window,
                cx,
            );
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
// Skills helpers (used by General → Saved routines & unit tests)
// ---------------------------------------------------------------------------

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

#[allow(dead_code)]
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

// ---------------------------------------------------------------------------
// Tab 2: AI & Models (Subscriptions / API Keys / Local)
// ---------------------------------------------------------------------------

fn start_acp_model_discovery(
    agent: cue_core::AcpAgentKind,
    force: bool,
    cx: &mut Context<ScribbleApp>,
) {
    if !cached_acp_status(agent).installed {
        return;
    }
    if !force
        && let Some(cached) = cue_core::cached_agent_models(agent)
        && !cached.models.is_empty()
    {
        SETTINGS_UI.with(|s| {
            let mut ui = s.borrow_mut();
            ui.acp_models.insert(agent, cached);
            ui.acp_models_loading.remove(&agent);
            ui.acp_models_error.remove(&agent);
        });
        cx.notify();
        return;
    }
    let already_running = SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        if ui.acp_models_loading.contains(&agent) {
            return true;
        }
        if !force && ui.acp_models.contains_key(&agent) {
            return true;
        }
        ui.acp_models_loading.insert(agent);
        ui.acp_models_error.remove(&agent);
        false
    });
    if already_running {
        return;
    }
    cx.notify();

    let (tx, rx) = tokio::sync::oneshot::channel::<Result<cue_core::AcpModelCatalog, String>>();
    let spawn_result = std::thread::Builder::new()
        .name(format!("cue-acp-models-{}", agent.id()))
        .spawn(move || {
            let result = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime.block_on(async {
                    let outcome = tokio::time::timeout(Duration::from_secs(20), async {
                        if force {
                            cue_core::refresh_agent_models(agent).await
                        } else {
                            cue_core::discover_agent_models(agent).await
                        }
                    })
                    .await;
                    match outcome {
                        Ok(Ok(catalog)) => Ok(catalog),
                        Ok(Err(err)) => Err(err.to_string()),
                        Err(_) => Err("model discovery timed out".to_string()),
                    }
                }),
                Err(err) => Err(format!("could not start discovery runtime: {err}")),
            };
            let _ = tx.send(result);
        });
    if let Err(err) = spawn_result {
        SETTINGS_UI.with(|s| {
            let mut ui = s.borrow_mut();
            ui.acp_models_loading.remove(&agent);
            ui.acp_models_error
                .insert(agent, format!("Could not probe models: {err}"));
        });
        cx.notify();
        return;
    }

    cx.spawn(async move |this, cx| {
        let result = rx
            .await
            .unwrap_or_else(|_| Err("model discovery stopped".to_string()));
        let _ = this.update(cx, |_app, cx| {
            SETTINGS_UI.with(|s| {
                let mut ui = s.borrow_mut();
                ui.acp_models_loading.remove(&agent);
                match result {
                    Ok(catalog) => {
                        ui.acp_models.insert(agent, catalog);
                        ui.acp_models_error.remove(&agent);
                    }
                    Err(err) => {
                        ui.acp_models_error.insert(agent, short_error(&err));
                    }
                }
            });
            cx.notify();
        });
    })
    .detach();
}

/// Builds the ordered `(model_id, display_label)` choices shown in Settings for an ACP agent.
/// Always begins with `"Agent default"` followed by live-discovered models (or up-to-date
/// fallbacks before discovery finishes), capped so large catalogs like OpenCode stay clean.
pub(crate) fn curated_acp_model_options(
    agent: cue_core::AcpAgentKind,
    catalog: Option<&cue_core::AcpModelCatalog>,
    selected_model: &str,
) -> Vec<(String, String)> {
    const MAX_EXPLICIT_MODELS: usize = 12;

    let mut out = vec![(
        agent.default_model_id().to_string(),
        "Agent default".to_string(),
    )];
    let mut seen: HashSet<String> = HashSet::new();
    seen.insert(agent.default_model_id().to_string());

    let selected_trimmed = selected_model.trim();
    let mut push_model = |id: &str, name: &str| {
        if out.len() <= MAX_EXPLICIT_MODELS && seen.insert(id.to_string()) {
            let label = if name.trim().is_empty() {
                id.to_string()
            } else {
                name.trim().to_string()
            };
            out.push((id.to_string(), label));
        }
    };

    if let Some(cat) = catalog
        && !cat.models.is_empty()
    {
        if !agent.is_default_model_id(selected_trimmed)
            && let Some(found) = cat.models.iter().find(|m| m.id == selected_trimmed)
        {
            push_model(&found.id, &found.name);
        }
        if let Some(cur) = cat.current_model_id.as_deref()
            && let Some(found) = cat.models.iter().find(|m| m.id == cur)
        {
            push_model(&found.id, &found.name);
        }
        // For OpenCode (which can list 400+ OpenRouter models), prioritize local and
        // OpenCode subscription models before general OpenRouter catalog entries.
        if agent == cue_core::AcpAgentKind::OpenCode {
            for m in &cat.models {
                if m.id.starts_with("local/")
                    || m.id.starts_with("opencode-go/")
                    || m.id.starts_with("opencode/")
                {
                    push_model(&m.id, &m.name);
                }
            }
        }
        for m in &cat.models {
            push_model(&m.id, &m.name);
        }
        return out;
    }

    if !agent.is_default_model_id(selected_trimmed) {
        let label = agent
            .fallback_models()
            .iter()
            .find(|(id, _)| *id == selected_trimmed)
            .map(|(_, name)| *name)
            .unwrap_or(selected_trimmed);
        push_model(selected_trimmed, label);
    }
    for (id, name) in agent.fallback_models() {
        push_model(id, name);
    }
    out
}

fn switch_ai_brain_mode(mode: AiBrainMode, this: &mut ScribbleApp, cx: &mut Context<ScribbleApp>) {
    SETTINGS_UI.with(|s| {
        let mut ui = s.borrow_mut();
        ui.ai_brain_mode = Some(mode);
        ui.override_env_key = false;
    });
    blur_text_targets();
    this.state.set_focused_input(None);
    // Keep provider aligned with the chosen brain mode if it isn't already in that mode.
    match mode {
        AiBrainMode::Subscriptions => {
            if !this.state.provider.is_acp() {
                let preferred = ModelProvider::ACP_PROVIDERS
                    .into_iter()
                    .find(|p| {
                        p.acp_agent()
                            .is_some_and(|a| cached_acp_status(a).installed)
                    })
                    .unwrap_or(ModelProvider::ClaudeCode);
                this.state.api_key_input.clear();
                this.state.show_api_key = false;
                this.state.api_key_status = None;
                invalidate_keychain_cache();
                this.select_provider(preferred);
            }
            if let Some(agent) = this.state.provider.acp_agent() {
                start_acp_model_discovery(agent, false, cx);
            }
        }
        AiBrainMode::ApiKeys => {
            if this.state.provider.is_acp() || this.state.provider == ModelProvider::LocalOllama {
                this.state.api_key_input.clear();
                this.state.show_api_key = false;
                this.state.api_key_status = None;
                invalidate_keychain_cache();
                this.select_provider(ModelProvider::OpenRouter);
            }
        }
        AiBrainMode::Local => {
            if this.state.provider != ModelProvider::LocalOllama {
                this.state.api_key_input.clear();
                this.state.show_api_key = false;
                this.state.api_key_status = None;
                invalidate_keychain_cache();
                this.select_provider(ModelProvider::LocalOllama);
            }
        }
    }
    cx.notify();
}

fn render_acp_agent_card(
    provider: ModelProvider,
    selected: bool,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Stateful<Div> {
    let agent = provider.acp_agent().expect("ACP provider");
    let detected = cached_acp_status(agent);
    let badge = if detected.installed {
        status_pill("Ready", palette.emerald, palette.emerald_soft, true, false)
    } else {
        status_pill("Not found", palette.muted_ink, palette.paper, false, false)
    };
    let meta = if let Some(path) = &detected.executable_path {
        path.display().to_string()
    } else {
        detected.install_hint.to_string()
    };

    div()
        .id(SharedString::from(format!(
            "settings-acp-card-{}",
            provider.label()
        )))
        .relative()
        .cursor_pointer()
        .flex()
        .flex_col()
        .flex_1()
        .min_w_0()
        .gap(px(6.0))
        .px(px(14.0))
        .py(px(13.0))
        .rounded(px(11.0))
        .bg(palette.card)
        .border(px(1.0))
        .border_color(if selected {
            palette.ink
        } else {
            palette.card_hairline
        })
        .hover(move |style| {
            if selected {
                style
            } else {
                style.border_color(palette.subtle_border)
            }
        })
        .on_click(actions.click(move |this, _window, cx| {
            SETTINGS_UI.with(|s| s.borrow_mut().ai_brain_mode = Some(AiBrainMode::Subscriptions));
            if this.state.provider != provider {
                blur_text_targets();
                this.state.set_focused_input(None);
                this.state.api_key_input.clear();
                this.state.show_api_key = false;
                this.state.api_key_status = None;
                invalidate_keychain_cache();
                this.select_provider(provider);
            }
            if let Some(agent) = provider.acp_agent() {
                start_acp_model_discovery(agent, false, cx);
            }
            cx.notify();
        }))
        .when(selected, |card| {
            card.child(
                div()
                    .absolute()
                    .top(px(-1.0))
                    .left(px(14.0))
                    .w(px(24.0))
                    .h(px(2.5))
                    .rounded_b(px(2.0))
                    .bg(palette.vermilion),
            )
        })
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    div()
                        .text_size(px(13.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette.ink)
                        .child(provider_short_label(provider)),
                )
                .child(badge),
        )
        .child(
            div()
                .font_family("Menlo")
                .text_size(px(10.5))
                .text_color(palette.muted_ink)
                .overflow_hidden()
                .child(meta),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .pt(px(2.0))
                .child(
                    div()
                        .text_size(px(11.0))
                        .text_color(palette.muted_ink)
                        .child(agent.subscription_note()),
                )
                .when(selected, |foot| {
                    foot.child(
                        div()
                            .text_size(px(11.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(palette.vermilion)
                            .child("Active"),
                    )
                }),
        )
}

fn render_ai_subscriptions_section(
    state: &CueAppState,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let provider = state.provider;
    let is_testing = SETTINGS_UI.with(|s| s.borrow().testing_api_provider == Some(provider));

    let rescan_btn = quiet_button(
        "settings-acp-rescan",
        "Check again",
        palette,
        actions.click(|this, _window, cx| {
            SETTINGS_UI.with(|s| {
                let mut ui = s.borrow_mut();
                ui.acp_cache = None;
                ui.acp_models.clear();
                ui.acp_models_error.clear();
            });
            this.state.refresh_acp_agents();
            if let Some(agent) = this.state.provider.acp_agent() {
                start_acp_model_discovery(agent, true, cx);
            }
            cx.notify();
        }),
    );

    let row1 = div()
        .flex()
        .flex_row()
        .gap(px(10.0))
        .w_full()
        .child(render_acp_agent_card(
            ModelProvider::ClaudeCode,
            provider == ModelProvider::ClaudeCode,
            palette,
            actions,
        ))
        .child(render_acp_agent_card(
            ModelProvider::Codex,
            provider == ModelProvider::Codex,
            palette,
            actions,
        ));
    let row2 = div()
        .flex()
        .flex_row()
        .gap(px(10.0))
        .w_full()
        .child(render_acp_agent_card(
            ModelProvider::Antigravity,
            provider == ModelProvider::Antigravity,
            palette,
            actions,
        ))
        .child(render_acp_agent_card(
            ModelProvider::OpenCode,
            provider == ModelProvider::OpenCode,
            palette,
            actions,
        ));

    let effort_seg = segmented_bar(
        palette,
        EffortLevel::ALL
            .into_iter()
            .map(|level| {
                segmented_btn(
                    SharedString::from(format!("settings-effort-{}", level.label())),
                    level.label(),
                    state.effort == level,
                    palette,
                    actions.click(move |this, _window, _cx| {
                        this.set_effort(level);
                    }),
                )
            })
            .collect(),
    );

    let mut reasoning_rows = Vec::new();

    if let Some(agent) = provider.acp_agent() {
        let detected = cached_acp_status(agent);
        let (catalog, is_loading_models, model_err) = SETTINGS_UI.with(|s| {
            let ui = s.borrow();
            let cat = ui
                .acp_models
                .get(&agent)
                .cloned()
                .or_else(|| cue_core::cached_agent_models(agent));
            (
                cat,
                ui.acp_models_loading.contains(&agent),
                ui.acp_models_error.get(&agent).cloned(),
            )
        });
        let options = curated_acp_model_options(agent, catalog.as_ref(), &state.selected_model);
        let model_detail = if !detected.installed {
            agent.install_hint().to_string()
        } else if is_loading_models {
            format!("Loading available models from {}...", agent.display_name())
        } else if let Some(err) = model_err {
            format!("Using fallback list ({err}).")
        } else if let Some(cat) = &catalog {
            format!(
                "{} models discovered from {}.",
                cat.models.len(),
                agent.display_name()
            )
        } else {
            format!(
                "Click Refresh to load live models from {}.",
                agent.display_name()
            )
        };
        let refresh_models_btn = form_button(
            "settings-acp-models-refresh",
            if is_loading_models {
                "Loading..."
            } else {
                "Refresh"
            },
            palette,
            false,
            is_loading_models || !detected.installed,
            false,
            actions.click(move |_this, _window, cx| {
                start_acp_model_discovery(agent, true, cx);
            }),
        );
        let model_chips = segmented_control(
            options
                .into_iter()
                .map(|(model_id, label)| {
                    let selected = state.selected_model == model_id
                        || (agent.is_default_model_id(&model_id)
                            && agent.is_default_model_id(&state.selected_model));
                    let click_id = model_id.clone();
                    chip_slot(picker_chip(
                        SharedString::from(format!("settings-acp-model-{model_id}")),
                        label,
                        selected,
                        false,
                        palette,
                        actions.click(move |this, _window, _cx| {
                            this.select_model(&click_id);
                        }),
                    ))
                })
                .collect(),
        );
        reasoning_rows.push(
            div()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .px(px(16.0))
                .py(px(12.0))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .gap(px(10.0))
                        .child(setting_label("Model", Some(&model_detail), None, palette))
                        .child(refresh_models_btn),
                )
                .child(model_chips),
        );
    }

    reasoning_rows.push(labeled_row(
        setting_label(
            "Reasoning effort",
            Some("Higher effort thinks longer on multi-step tasks."),
            None,
            palette,
        ),
        vec![effort_seg],
        palette,
    ));

    if let Some(agent) = provider.acp_agent() {
        let detected = cached_acp_status(agent);
        reasoning_rows.push(labeled_row(
            setting_label(
                format!("Test {} connection", agent.display_name()),
                Some(if detected.installed {
                    "Verifies ACP handshake with your local CLI."
                } else {
                    agent.install_hint()
                }),
                None,
                palette,
            ),
            vec![form_button(
                "settings-acp-test",
                if is_testing {
                    "Testing…"
                } else {
                    "Test Connection"
                },
                palette,
                false,
                is_testing || !detected.installed,
                false,
                actions.click(move |this, _window, cx| {
                    let model = this.state.selected_model.clone();
                    start_api_key_test(this, provider, String::new(), model, cx);
                }),
            )],
            palette,
        ));
        if let Some(raw_status) = state.api_key_status.as_deref().filter(|s| !s.is_empty()) {
            let (kind_icon, tint) = match api_key_status_kind(raw_status) {
                ApiKeyStatusKind::Success => (Icon::Check, Some(palette.emerald)),
                ApiKeyStatusKind::Warning => (Icon::Info, Some(palette.amber)),
                ApiKeyStatusKind::Info => (Icon::Info, None),
            };
            reasoning_rows.push(note_row(
                palette,
                Some(kind_icon),
                tint,
                raw_status.to_string(),
            ));
        }
    }

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .w_full()
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .w_full()
                .child(section_eyebrow(
                    "Installed Agents (ACP)",
                    Some(rescan_btn),
                    palette,
                ))
                .child(row1)
                .child(row2),
        )
        .child(titled_group(
            "Model & Reasoning",
            None,
            palette,
            reasoning_rows,
        ))
}

fn render_ai_api_keys_section(
    state: &CueAppState,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let api_providers = [
        ModelProvider::OpenRouter,
        ModelProvider::Anthropic,
        ModelProvider::OpenAi,
        ModelProvider::Google,
    ];
    let provider = if api_providers.contains(&state.provider) {
        state.provider
    } else {
        ModelProvider::OpenRouter
    };
    let provider_seg = segmented_bar(
        palette,
        api_providers
            .into_iter()
            .map(|item| {
                segmented_btn(
                    SharedString::from(format!("settings-api-provider-{}", item.label())),
                    provider_short_label(item),
                    item == provider,
                    palette,
                    actions.click(move |this, _window, _cx| {
                        SETTINGS_UI
                            .with(|s| s.borrow_mut().ai_brain_mode = Some(AiBrainMode::ApiKeys));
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
                )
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

    let today_spend = state
        .usage_ledger
        .aggregate_last_days(current_utc_day_index(), 1)
        .0;
    let today_pill = status_pill(
        format!("Today {}", format_dollars(today_spend)),
        palette.muted_ink,
        palette.paper,
        false,
        false,
    );
    let current_limit = state.daily_spending_limit_usd;
    let spending_stepper = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(6.0))
        .child(form_button(
            "settings-budget-dec",
            "−",
            palette,
            false,
            current_limit <= SPENDING_LIMITS[0],
            false,
            actions.click(move |this, _window, _cx| {
                this.state.daily_spending_limit_usd =
                    step_spending_limit(this.state.daily_spending_limit_usd, -1);
                this.persist_config();
            }),
        ))
        .child(keycap(format!("${current_limit}"), palette))
        .child(form_button(
            "settings-budget-inc",
            "+",
            palette,
            false,
            current_limit >= SPENDING_LIMITS[SPENDING_LIMITS.len() - 1],
            false,
            actions.click(move |this, _window, _cx| {
                this.state.daily_spending_limit_usd =
                    step_spending_limit(this.state.daily_spending_limit_usd, 1);
                this.persist_config();
            }),
        ));

    let mut rows = vec![
        labeled_row(
            setting_label(
                "Provider",
                Some("Stored securely in macOS Keychain or read from ~/.zshenv."),
                None,
                palette,
            ),
            vec![provider_seg],
            palette,
        ),
        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .px(px(16.0))
            .py(px(12.0))
            .child(setting_label(
                "Model",
                Some(provider_model_detail(provider)),
                None,
                palette,
            ))
            .child(model_chips),
    ];
    rows.extend(api_key_rows(state, palette, actions));
    rows.push(labeled_row(
        setting_label_with_badge(
            "Daily spending cap",
            Some(today_pill),
            Some("Asks before a command exceeds your limit."),
            None,
            palette,
        ),
        vec![spending_stepper],
        palette,
    ));

    titled_group("Provider & Keychain", None, palette, rows)
}

fn render_ai_local_section(
    state: &CueAppState,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let preset = SETTINGS_UI.with(|s| s.borrow().local_runtime_preset);
    let is_testing =
        SETTINGS_UI.with(|s| s.borrow().testing_api_provider == Some(ModelProvider::LocalOllama));

    let runtime_seg = segmented_bar(
        palette,
        LocalRuntimePreset::ALL
            .into_iter()
            .map(|item| {
                segmented_btn(
                    SharedString::from(format!("settings-local-runtime-{}", item.label())),
                    item.label(),
                    item == preset,
                    palette,
                    actions.click(move |this, _window, cx| {
                        SETTINGS_UI.with(|s| {
                            let mut ui = s.borrow_mut();
                            ui.local_runtime_preset = item;
                            ui.ai_brain_mode = Some(AiBrainMode::Local);
                        });
                        if this.state.provider != ModelProvider::LocalOllama {
                            this.select_provider(ModelProvider::LocalOllama);
                        }
                        cx.notify();
                    }),
                )
            })
            .collect(),
    );

    let on_device_pill = status_pill(
        "On-Device",
        palette.emerald,
        palette.emerald_soft,
        true,
        false,
    );
    let local_model_chips = segmented_control(
        ModelProvider::LocalOllama
            .models()
            .iter()
            .map(|model| {
                let model = *model;
                chip_slot(picker_chip(
                    SharedString::from(format!("settings-local-model-{model}")),
                    model,
                    state.provider == ModelProvider::LocalOllama && state.selected_model == model,
                    true,
                    palette,
                    actions.click(move |this, _window, _cx| {
                        if this.state.provider != ModelProvider::LocalOllama {
                            this.select_provider(ModelProvider::LocalOllama);
                        }
                        this.select_model(model);
                    }),
                ))
            })
            .collect(),
    );

    let mut rows = vec![
        labeled_row(
            setting_label_with_badge(
                "Runtime",
                Some(on_device_pill),
                Some("Nothing leaves this Mac."),
                None,
                palette,
            ),
            vec![runtime_seg],
            palette,
        ),
        labeled_row(
            setting_label(
                "OpenAI-compatible endpoint",
                Some(&format!("Default model: {}", preset.default_model())),
                None,
                palette,
            ),
            vec![
                status_pill(preset.endpoint(), palette.ink, palette.paper, false, true),
                form_button(
                    "settings-local-test",
                    if is_testing { "Testing…" } else { "Test" },
                    palette,
                    false,
                    is_testing,
                    false,
                    actions.click(|this, _window, cx| {
                        if this.state.provider != ModelProvider::LocalOllama {
                            this.select_provider(ModelProvider::LocalOllama);
                        }
                        let model = this.state.selected_model.clone();
                        start_api_key_test(
                            this,
                            ModelProvider::LocalOllama,
                            String::new(),
                            model,
                            cx,
                        );
                    }),
                ),
            ],
            palette,
        ),
        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .px(px(16.0))
            .py(px(12.0))
            .child(setting_label(
                "Local model",
                Some("Pick a local vision/chat model served by your runtime."),
                None,
                palette,
            ))
            .child(local_model_chips),
    ];

    if state.provider == ModelProvider::LocalOllama
        && let Some(raw_status) = state.api_key_status.as_deref().filter(|s| !s.is_empty())
    {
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

    titled_group("On-Device Endpoint", None, palette, rows)
}

fn render_ai_models_page(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let mode = resolve_ai_brain_mode(state.provider);

    let mode_seg = segmented_bar(
        palette,
        AiBrainMode::ALL
            .into_iter()
            .map(|item| {
                segmented_btn(
                    SharedString::from(format!("settings-brain-mode-{}", item.label())),
                    item.label(),
                    item == mode,
                    palette,
                    actions.click(move |this, _window, cx| {
                        switch_ai_brain_mode(item, this, cx);
                    }),
                )
            })
            .collect(),
    );

    let body = match mode {
        AiBrainMode::Subscriptions => render_ai_subscriptions_section(state, palette, actions),
        AiBrainMode::ApiKeys => render_ai_api_keys_section(state, palette, actions),
        AiBrainMode::Local => render_ai_local_section(state, palette, actions),
    };

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .w_full()
        .child(editorial_page_header(
            SettingsPage::AiModels,
            Some(mode_seg),
            palette,
        ))
        .child(body)
}

/// Plain-text diagnostics report copied from the About page. Never includes API keys,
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

// ---------------------------------------------------------------------------
// Tab 3: Voice & Keys (compact visual shortcut cheat-sheet + voice & speech)
// ---------------------------------------------------------------------------

fn voice_wake_choices() -> [&'static str; 2] {
    ["Hey Cue", "Cue"]
}

fn parakeet_choice_label(choice: ParakeetModelChoice) -> &'static str {
    match choice {
        ParakeetModelChoice::EnglishV2 => "Parakeet v2 (English)",
        ParakeetModelChoice::MultilingualUltra => "Parakeet Ultra (25 languages)",
    }
}

fn parakeet_download_button_label(choice: ParakeetModelChoice) -> &'static str {
    match choice {
        ParakeetModelChoice::EnglishV2 => "Download (~630 MB)",
        ParakeetModelChoice::MultilingualUltra => "Download (~640 MB)",
    }
}

fn silero_vad_status_label(stt: &LocalSttStatus) -> &'static str {
    if stt.silero_vad_ready {
        "Ready"
    } else if stt.silero_vad_cached {
        "Cached"
    } else {
        "Not cached"
    }
}

fn reply_voice_detail(choice: CueVoiceChoice, installed: bool) -> &'static str {
    match choice {
        CueVoiceChoice::Off => "Spoken replies are muted.",
        CueVoiceChoice::System => "Native OS voice. Ready with zero download.",
        CueVoiceChoice::ParadeeHeart
        | CueVoiceChoice::ParadeePuck
        | CueVoiceChoice::ParadeeIsabella
        | CueVoiceChoice::ParadeeFable => {
            if installed {
                "On-device neural voice installed locally."
            } else {
                "On-device neural voice. Download once to use."
            }
        }
        CueVoiceChoice::DarianPico | CueVoiceChoice::DarianNano | CueVoiceChoice::DarianClear => {
            if installed {
                "Local 24 kHz Darian voice installed."
            } else {
                "Uses native System voice until local Darian helper is installed."
            }
        }
    }
}

fn hairline_progress_bar(percent: u8, label: &str, palette: ScribblePalette) -> Div {
    let pct = percent.min(100);
    let fill_ratio = (pct as f32 / 100.0).clamp(0.02, 1.0);
    div()
        .flex()
        .flex_col()
        .gap(px(5.0))
        .w_full()
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .text_size(px(11.0))
                .text_color(palette.muted_ink)
                .child(label.to_string())
                .child(format!("{pct}%")),
        )
        .child(
            div()
                .w_full()
                .h(px(4.0))
                .rounded(px(999.0))
                .bg(palette.paper)
                .border(px(1.0))
                .border_color(palette.card_hairline)
                .overflow_hidden()
                .child(
                    div()
                        .h_full()
                        .w(gpui::relative(fill_ratio))
                        .rounded(px(999.0))
                        .bg(palette.ink),
                ),
        )
}

#[allow(clippy::too_many_arguments)]
fn shortcut_cheat_tile(
    id: &'static str,
    title: &'static str,
    subtitle: &'static str,
    keycaps: Vec<Div>,
    preview: VoiceShortcutPreview,
    active: bool,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Stateful<Div> {
    div()
        .id(id)
        .cursor_pointer()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .flex_1()
        .min_w_0()
        .gap(px(10.0))
        .px(px(12.0))
        .py(px(10.0))
        .rounded(px(10.0))
        .bg(palette.card)
        .border(px(1.0))
        .border_color(if active {
            palette.ink
        } else {
            palette.card_hairline
        })
        .hover(move |style| {
            if active {
                style
            } else {
                style.border_color(palette.subtle_border)
            }
        })
        .on_click(actions.click(move |_this, _window, cx| {
            SETTINGS_UI.with(|s| s.borrow_mut().voice_shortcut_preview = preview);
            cx.notify();
        }))
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(1.5))
                .min_w_0()
                .child(
                    div()
                        .text_size(px(12.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(palette.ink)
                        .child(title),
                )
                .child(
                    div()
                        .text_size(px(11.0))
                        .text_color(palette.muted_ink)
                        .child(subtitle),
                ),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(4.0))
                .flex_shrink_0()
                .children(keycaps),
        )
}

fn render_voice_keys_page(
    app: &ScribbleApp,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let state = &app.state;
    let active_preview = SETTINGS_UI.with(|s| s.borrow().voice_shortcut_preview);

    let tile_row_1 = div()
        .flex()
        .flex_row()
        .gap(px(8.0))
        .w_full()
        .child(shortcut_cheat_tile(
            "settings-cheat-talk",
            "Talk / Type",
            "Hold to speak · 2× to type",
            vec![keycap(state.push_to_talk_shortcut.clone(), palette)],
            VoiceShortcutPreview::TalkType,
            active_preview == VoiceShortcutPreview::TalkType,
            palette,
            actions,
        ))
        .child(shortcut_cheat_tile(
            "settings-cheat-toggle",
            "Turn Cue On / Off",
            "Stops listening when off",
            vec![keycap("⌥ B", palette)],
            VoiceShortcutPreview::ToggleCue,
            active_preview == VoiceShortcutPreview::ToggleCue,
            palette,
            actions,
        ));
    let tile_row_2 = div()
        .flex()
        .flex_row()
        .gap(px(8.0))
        .w_full()
        .child(shortcut_cheat_tile(
            "settings-cheat-mute",
            "Mute Microphone",
            "Keep typing while muted",
            vec![keycap("⌥ M", palette)],
            VoiceShortcutPreview::MuteMic,
            active_preview == VoiceShortcutPreview::MuteMic,
            palette,
            actions,
        ))
        .child(shortcut_cheat_tile(
            "settings-cheat-stop",
            "Emergency Stop",
            "Halts any active task",
            vec![keycap("Esc", palette), keycap("Esc", palette)],
            VoiceShortcutPreview::EmergencyStop,
            active_preview == VoiceShortcutPreview::EmergencyStop,
            palette,
            actions,
        ));

    let preview_bar = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(14.0))
        .w_full()
        .px(px(14.0))
        .py(px(11.0))
        .rounded(px(10.0))
        .bg(palette.paper)
        .border(px(1.0))
        .border_color(palette.card_hairline)
        .child(render_cue_mascot_at(active_preview.pose(), palette, 38.0))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .text_size(px(12.0))
                .line_height(px(16.5))
                .text_color(palette.muted_ink)
                .child(active_preview.caption(&state.push_to_talk_shortcut)),
        );

    let mut shortcuts_section = div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .w_full()
        .child(section_eyebrow(
            "Shortcuts",
            Some(
                div()
                    .text_size(px(11.0))
                    .text_color(palette.muted_ink)
                    .child("Click any tile to preview"),
            ),
            palette,
        ))
        .child(tile_row_1)
        .child(tile_row_2)
        .child(preview_bar);

    if let Some(reason) = state.hotkey_status.unavailable_reason() {
        shortcuts_section = shortcuts_section.child(hairline_group(
            palette,
            vec![labeled_row(
                setting_label(
                    "Global shortcuts unavailable",
                    Some(&format!(
                        "{reason}. Allow Input Monitoring or Accessibility in System Settings."
                    )),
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
            )],
        ));
    }

    // ---- Voice & Speech group
    let wake_seg = segmented_bar(
        palette,
        voice_wake_choices()
            .into_iter()
            .map(|choice| {
                segmented_btn(
                    SharedString::from(format!("settings-wake-{choice}")),
                    choice,
                    state.wake_word == choice,
                    palette,
                    actions.click(move |this, _window, _cx| {
                        this.state.wake_word = choice.to_string();
                        this.persist_config();
                    }),
                )
            })
            .collect(),
    );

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

    let stt = &state.stt_status;
    let selected_parakeet = state.parakeet_model;
    let parakeet_installed = stt.is_parakeet_installed(selected_parakeet);
    let parakeet_downloading = stt
        .parakeet_download
        .is_downloading_target(selected_parakeet.model_id());
    let parakeet_error = stt
        .parakeet_download
        .error_for(selected_parakeet.model_id());
    let parakeet_backend = stt.parakeet_backend(selected_parakeet);
    let parakeet_detail = if parakeet_installed {
        if let Some(backend) = parakeet_backend {
            format!("Parakeet TDT 0.6B · Ready ({backend}). Private on-device transcription.")
        } else {
            format!(
                "{} cached locally. Private on-device transcription.",
                selected_parakeet.short_name()
            )
        }
    } else if stt.local_available {
        "Local Whisper fallback active until Parakeet is downloaded.".to_string()
    } else {
        "On-device Parakeet TDT 0.6B speech recognition.".to_string()
    };

    let parakeet_seg = segmented_bar(
        palette,
        ParakeetModelChoice::ALL
            .into_iter()
            .map(|choice| {
                segmented_btn(
                    SharedString::from(format!("settings-parakeet-{}", choice.raw_value())),
                    parakeet_choice_label(choice),
                    selected_parakeet == choice,
                    palette,
                    actions.click(move |this, _window, cx| {
                        this.state.set_parakeet_model(choice);
                        this.persist_config();
                        cx.notify();
                    }),
                )
            })
            .collect(),
    );

    let mut parakeet_trailing: Vec<Div> = Vec::new();
    if parakeet_downloading {
        parakeet_trailing.push(div().child(form_button(
            "settings-parakeet-cancel",
            "Cancel",
            palette,
            false,
            false,
            false,
            actions.click(|this, _window, _cx| {
                this.runtime.send(RuntimeCommand::CancelParakeetDownload);
            }),
        )));
    } else if parakeet_installed {
        let pill_label = parakeet_backend
            .map(|backend| format!("Ready ({backend})"))
            .unwrap_or_else(|| "Installed".to_string());
        parakeet_trailing.push(status_pill(
            pill_label,
            palette.emerald,
            palette.emerald_soft,
            true,
            false,
        ));
    } else {
        parakeet_trailing.push(div().child(form_button(
            "settings-parakeet-download",
            parakeet_download_button_label(selected_parakeet),
            palette,
            true,
            false,
            false,
            actions.click(move |this, _window, _cx| {
                this.runtime
                    .send(RuntimeCommand::DownloadParakeetModel(selected_parakeet));
            }),
        )));
    }
    parakeet_trailing.push(div().child(quiet_button(
        "settings-stt-rescan",
        "Re-scan",
        palette,
        actions.click(|this, _window, _cx| {
            this.refresh_stt_status();
        }),
    )));

    let mut speech_model_row = div()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .px(px(16.0))
        .py(px(12.0))
        .w_full()
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .w_full()
                .child(setting_label(
                    "Speech Model",
                    Some(&parakeet_detail),
                    None,
                    palette,
                ))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .flex_shrink_0()
                        .children(parakeet_trailing),
                ),
        )
        .child(div().flex().flex_row().items_center().child(parakeet_seg));

    if parakeet_downloading {
        let pct = stt.parakeet_download.percent().unwrap_or(0);
        let label = stt
            .parakeet_download
            .label()
            .unwrap_or("Downloading speech model...");
        speech_model_row = speech_model_row.child(hairline_progress_bar(pct, label, palette));
    } else if let Some(err) = parakeet_error {
        speech_model_row = speech_model_row.child(
            div()
                .text_size(px(11.0))
                .text_color(palette.amber)
                .child(format!("Download failed: {err}")),
        );
    }

    let silero_downloading = stt.silero_download.is_downloading();
    let silero_accessory = if silero_downloading {
        let pct = stt.silero_download.percent().unwrap_or(0);
        status_pill(
            format!("Downloading {pct}%"),
            palette.amber,
            palette.amber_soft,
            false,
            true,
        )
    } else if stt.silero_vad_cached {
        status_pill(
            silero_vad_status_label(stt),
            palette.emerald,
            palette.emerald_soft,
            true,
            false,
        )
    } else {
        div().child(form_button(
            "settings-silero-download",
            "Download (~2 MB)",
            palette,
            false,
            false,
            false,
            actions.click(|this, _window, _cx| {
                this.runtime.send(RuntimeCommand::DownloadSileroVad);
            }),
        ))
    };

    let silero_detail = if stt.silero_vad_ready {
        "Silero VAD active for cleaner speech endpointing."
    } else if stt.silero_vad_cached {
        "Silero VAD cached on disk. Toggle on to activate."
    } else {
        "Silero VAD filters background noise. Falls back to RMS VAD until cached."
    };

    let mut voice_rows = vec![
        pill_toggle_row(
            palette,
            "settings-wake-enabled",
            "Wake word",
            None,
            Some("Listen hands-free; pauses when Mac locks."),
            None,
            state.wake_word_enabled,
            false,
            None,
            actions,
            |this, _window, _cx| {
                this.toggle_wake_word();
            },
        ),
        labeled_row(
            setting_label(
                "Wake phrase",
                Some("\u{201C}Hey Cue\u{201D} avoids accidental triggers."),
                None,
                palette,
            ),
            vec![wake_seg],
            palette,
        ),
        labeled_row(
            setting_label(
                "Push-to-talk key",
                Some("Hold to speak without saying the wake phrase."),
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
        pill_toggle_row(
            palette,
            "settings-tactile-cues",
            "Tactile sounds",
            None,
            Some("Subtle chimes on wake, confirm & done."),
            None,
            state.tactile_cues_enabled,
            false,
            Some(preview_button),
            actions,
            |this, _window, _cx| {
                this.toggle_tactile_cues();
            },
        ),
        speech_model_row,
        pill_toggle_row(
            palette,
            "settings-silero-vad",
            "Neural Speech Detection",
            None,
            Some(silero_detail),
            None,
            state.silero_vad_enabled,
            false,
            Some(silero_accessory),
            actions,
            |this, _window, cx| {
                this.state.toggle_silero_vad();
                this.persist_config();
                cx.notify();
            },
        ),
    ];

    if silero_downloading {
        let pct = stt.silero_download.percent().unwrap_or(0);
        let label = stt
            .silero_download
            .label()
            .unwrap_or("Downloading Silero VAD...");
        voice_rows.push(
            div()
                .px(px(16.0))
                .py(px(10.0))
                .w_full()
                .child(hairline_progress_bar(pct, label, palette)),
        );
    } else if let Some(err) = stt.silero_download.error_for("silero-vad") {
        voice_rows.push(note_row(
            palette,
            None,
            Some(palette.amber),
            format!("Silero VAD download failed: {err}"),
        ));
    }

    // ---- Reply Voice group
    let selected_voice = state.reply_voice;
    let selected_speed = state.reply_voice_speed;
    let voice_installed = stt.is_reply_voice_installed(selected_voice);
    let voice_downloading = stt
        .reply_voice_download
        .is_downloading_target(selected_voice.id());
    let voice_error = stt.reply_voice_download.error_for(selected_voice.id());
    let voice_detail = reply_voice_detail(selected_voice, voice_installed);

    let mut reply_voice_trailing: Vec<Div> = Vec::new();
    if selected_voice.is_paradee() && !voice_installed && !voice_downloading {
        reply_voice_trailing.push(div().child(form_button(
            "settings-reply-voice-download",
            "Download",
            palette,
            true,
            false,
            false,
            actions.click(move |this, _window, _cx| {
                this.runtime
                    .send(RuntimeCommand::DownloadReplyVoice(selected_voice));
            }),
        )));
    } else if selected_voice != CueVoiceChoice::Off && !voice_downloading {
        reply_voice_trailing.push(div().child(form_button(
            "settings-reply-voice-preview",
            "Preview",
            palette,
            false,
            false,
            false,
            actions.click(move |this, _window, _cx| {
                this.runtime.send(RuntimeCommand::PreviewReplyVoice {
                    voice: selected_voice,
                    speed: selected_speed,
                });
            }),
        )));
    }
    if voice_installed
        && selected_voice != CueVoiceChoice::Off
        && selected_voice != CueVoiceChoice::System
    {
        reply_voice_trailing.push(status_pill(
            "Installed",
            palette.emerald,
            palette.emerald_soft,
            true,
            false,
        ));
    }

    let voice_pills = div()
        .flex()
        .flex_row()
        .flex_wrap()
        .gap(px(6.0))
        .w_full()
        .children(CueVoiceChoice::ALL.into_iter().map(|choice| {
            let active = selected_voice == choice;
            div()
                .id(SharedString::from(format!(
                    "settings-voice-{}",
                    choice.id()
                )))
                .cursor_pointer()
                .px(px(10.0))
                .py(px(5.0))
                .rounded(px(7.0))
                .bg(if active { palette.card } else { palette.paper })
                .border(px(1.0))
                .border_color(if active {
                    palette.ink
                } else {
                    palette.card_hairline
                })
                .text_size(px(11.5))
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .text_color(if active {
                    palette.ink
                } else {
                    palette.muted_ink
                })
                .hover(move |style| style.text_color(palette.ink))
                .on_click(actions.click(move |this, _window, cx| {
                    this.state.set_reply_voice(choice);
                    if choice == CueVoiceChoice::Off {
                        this.runtime.send(RuntimeCommand::BargeInSpeech);
                    }
                    this.persist_config();
                    cx.notify();
                }))
                .child(choice.short_name())
        }));

    let mut reply_voice_row = div()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .px(px(16.0))
        .py(px(12.0))
        .w_full()
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(12.0))
                .w_full()
                .child(setting_label(
                    "Reply Voice",
                    Some(voice_detail),
                    None,
                    palette,
                ))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(8.0))
                        .flex_shrink_0()
                        .children(reply_voice_trailing),
                ),
        )
        .child(voice_pills);

    if voice_downloading {
        let pct = stt.reply_voice_download.percent().unwrap_or(0);
        let label = stt
            .reply_voice_download
            .label()
            .unwrap_or("Downloading reply voice...");
        reply_voice_row = reply_voice_row.child(hairline_progress_bar(pct, label, palette));
    } else if let Some(err) = voice_error {
        reply_voice_row = reply_voice_row.child(
            div()
                .text_size(px(11.0))
                .text_color(palette.amber)
                .child(format!("Voice download failed: {err}")),
        );
    }

    let speed_seg = segmented_bar(
        palette,
        ReplyVoiceSpeed::ALL
            .into_iter()
            .map(|speed| {
                segmented_btn(
                    SharedString::from(format!("settings-reply-speed-{}", speed.id())),
                    speed.title(),
                    selected_speed == speed,
                    palette,
                    actions.click(move |this, _window, cx| {
                        this.state.set_reply_voice_speed(speed);
                        this.persist_config();
                        cx.notify();
                    }),
                )
            })
            .collect(),
    );

    let reply_rows = vec![
        reply_voice_row,
        labeled_row(
            setting_label(
                "Reply Speed",
                Some("Adjusts spoken reply cadence."),
                None,
                palette,
            ),
            vec![speed_seg],
            palette,
        ),
    ];

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .w_full()
        .child(editorial_page_header(
            SettingsPage::VoiceKeys,
            None,
            palette,
        ))
        .child(shortcuts_section)
        .child(titled_group("Voice & Speech", None, palette, voice_rows))
        .child(titled_group("Reply Voice", None, palette, reply_rows))
}

// ---------------------------------------------------------------------------
// Tab 4: Safety & Privacy (NO redundant SafetyGate card, compact 4-row Permissions)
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
            .gap(px(5.0))
            .pl(px(9.0))
            .pr(px(5.0))
            .py(px(3.5))
            .rounded(px(999.0))
            .bg(palette.paper)
            .border(px(1.0))
            .border_color(palette.card_hairline)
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

struct PermissionRowSpec<'a> {
    title: &'a str,
    detail: &'a str,
    granted: bool,
    action_title: &'a str,
    pane_url: &'a str,
}

fn inline_permission_row(
    spec: PermissionRowSpec<'_>,
    palette: ScribblePalette,
    actions: &AppActions,
) -> Div {
    let pane_url = spec.pane_url.to_string();
    let trailing = if spec.granted {
        vec![status_pill(
            "Allowed",
            palette.emerald,
            palette.emerald_soft,
            true,
            false,
        )]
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
    compact_row(
        setting_label(spec.title, Some(spec.detail), None, palette),
        trailing,
    )
}

fn render_safety_page(app: &ScribbleApp, palette: ScribblePalette, actions: &AppActions) -> Div {
    let state = &app.state;
    let settings = &state.settings;
    let snapshot = SETTINGS_UI.with(|s| s.borrow().snapshot());
    let perms = permission_snapshot(state);

    // ---- Risky Actions (2 concise rows, zero redundant SafetyGate Status card)
    let risky_rows = vec![
        pill_toggle_row(
            palette,
            "settings-confirm-risky",
            "Confirm before risky actions",
            None,
            Some("Asks before deleting, sending, or running commands."),
            None,
            settings.confirm_risky_actions,
            false,
            None,
            actions,
            |this, _window, _cx| {
                this.toggle_confirm_risky_actions();
            },
        ),
        pill_toggle_row(
            palette,
            "settings-live-dangerously",
            "I like to live dangerously",
            None,
            Some(LIVE_DANGEROUSLY_DETAIL),
            Some(palette.vermilion),
            settings.live_dangerously,
            true,
            None,
            actions,
            |this, _window, _cx| {
                this.toggle_live_dangerously();
            },
        ),
    ];

    // ---- Privacy & Redaction
    let mut hidden_detail =
        "Masked from screenshots. Banks & password managers are always hidden.".to_string();
    if snapshot.last_redaction_count > 0 {
        hidden_detail.push_str(&format!(
            " Last screenshot: {} item(s) masked.",
            snapshot.last_redaction_count
        ));
    }
    let hide_disabled = text_value(TextTarget::HiddenApp).trim().is_empty();
    let hidden_block = div()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .px(px(16.0))
        .py(px(13.0))
        .child(setting_label(
            "Hidden apps & sites",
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
                    "Add app or domain (e.g. Signal or mybank.com)",
                    actions,
                    palette,
                    TextFieldSpec {
                        height: 30.0,
                        px: 10.0,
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
        pill_toggle_row(
            palette,
            "settings-stealth-share",
            "Hide Cue during screen shares",
            None,
            Some("Invisible in Zoom, Meet, and Discord."),
            None,
            snapshot.stealth_on_screen_share,
            false,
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
        pill_toggle_row(
            palette,
            "settings-remember-conversation",
            "Remember conversations",
            None,
            Some("Keeps last 200 turns locally on this Mac."),
            None,
            snapshot.remembers_conversation,
            false,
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

    // ---- Compact 4-row inline macOS Permissions with 1-click Grant + Refresh
    let perm_refresh_btn = quiet_button(
        "settings-permissions-refresh",
        "Refresh",
        palette,
        actions.click(|this, _window, cx| {
            this.retry_hotkeys();
            start_permissions_live_refresh(cx);
            cx.notify();
        }),
    );
    let perm_rows = vec![
        inline_permission_row(
            PermissionRowSpec {
                title: "Microphone",
                detail: "Hears your wake phrase and voice commands.",
                granted: perms.microphone,
                action_title: microphone_action_title(perms.microphone, perms.microphone_denied),
                pane_url: MACOS_MICROPHONE_SETTINGS_URL,
            },
            palette,
            actions,
        ),
        inline_permission_row(
            PermissionRowSpec {
                title: "Accessibility",
                detail: "Clicks, types, scrolls, and reads labels.",
                granted: perms.accessibility,
                action_title: permission_action_title(perms.accessibility),
                pane_url: MACOS_ACCESSIBILITY_SETTINGS_URL,
            },
            palette,
            actions,
        ),
        inline_permission_row(
            PermissionRowSpec {
                title: "Screen Recording",
                detail: "Sees your screen only when a task needs it.",
                granted: perms.screen_recording,
                action_title: permission_action_title(perms.screen_recording),
                pane_url: MACOS_SCREEN_RECORDING_SETTINGS_URL,
            },
            palette,
            actions,
        ),
        inline_permission_row(
            PermissionRowSpec {
                title: "Input Monitoring",
                detail: "Enables push-to-talk and double-Esc stop.",
                granted: perms.input_monitoring,
                action_title: "Grant…",
                pane_url: MACOS_INPUT_MONITORING_SETTINGS_URL,
            },
            palette,
            actions,
        ),
    ];

    let mut page = div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .w_full()
        .child(editorial_page_header(SettingsPage::Safety, None, palette))
        .child(titled_group("Risky Actions", None, palette, risky_rows))
        .child(titled_group(
            "Privacy & Redaction",
            None,
            palette,
            privacy_rows,
        ))
        .child(titled_group(
            "macOS Permissions",
            Some(perm_refresh_btn),
            palette,
            perm_rows,
        ))
        .child(disclosure_button(
            "settings-advanced-toggle",
            "Advanced automation (Shell, Background, CDP)",
            snapshot.show_advanced_privacy,
            palette,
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
            pill_toggle_row(
                palette,
                "settings-shell-commands",
                "Terminal & AppleScript",
                None,
                Some("Each command still asks before running."),
                None,
                snapshot.allow_shell_commands,
                false,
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
            pill_toggle_row(
                palette,
                "settings-background-mode",
                "Background mode",
                None,
                Some("Uses Accessibility actions & restores your cursor."),
                None,
                snapshot.background_mode,
                false,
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
            pill_toggle_row(
                palette,
                "settings-browser-cdp",
                "Browser CDP (port 9222)",
                None,
                Some("Optional background page reads in Chrome, Brave, or Arc."),
                None,
                snapshot.browser_cdp,
                false,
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
        page = page.child(hairline_group(palette, automation_rows));
    }

    page
}

// ---------------------------------------------------------------------------
// Tab 5: About & Updates (Cue mascot hero, live Auto-Updater, MCP config, diagnostics)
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
        .border(px(1.0))
        .border_color(palette.card_hairline)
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

#[allow(dead_code)]
struct CreditRow {
    name: &'static str,
    detail: &'static str,
    licence: &'static str,
}

#[allow(dead_code)]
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

#[allow(dead_code)]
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
            "Copy diagnostics on the About page and paste them into an issue.",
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
        .map(|path| fs::canonicalize(&path).unwrap_or(path))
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
    let snapshot = SETTINGS_UI.with(|s| s.borrow().snapshot());
    let mcp_open = SETTINGS_UI.with(|s| s.borrow().mcp_drawer_open);

    let version_subtitle = div()
        .pb(px(3.0))
        .text_size(px(12.0))
        .text_color(palette.muted_ink)
        .child(format!("v{APP_VERSION} · Rust + GPUI"));

    // ---- Cue Mascot Hero Card
    let hero = div()
        .flex()
        .flex_row()
        .items_center()
        .gap(px(20.0))
        .p(px(20.0))
        .child(render_cue_mascot_at(CuePose::Done, palette, 64.0))
        .child(
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(px(6.0))
                .flex_1()
                .min_w_0()
                .child(serif_title("Aere Cue", 20.0, palette.ink))
                .child(
                    div()
                        .text_size(px(12.5))
                        .line_height(px(18.0))
                        .text_color(palette.muted_ink)
                        .child("Hands-free computer use for your Mac. Local speech, your own agent or key."),
                )
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .flex_wrap()
                        .items_center()
                        .gap(px(8.0))
                        .pt(px(4.0))
                        .child(form_button(
                            "about-btn-github",
                            "GitHub",
                            palette,
                            false,
                            false,
                            false,
                            actions.click(|this, _window, _cx| {
                                this.open_external_url(GITHUB_REPO_URL.to_string());
                            }),
                        ))
                        .child(form_button(
                            "about-btn-releases",
                            "Releases",
                            palette,
                            false,
                            false,
                            false,
                            actions.click(|this, _window, _cx| {
                                this.open_external_url(GITHUB_RELEASES_URL.to_string());
                            }),
                        ))
                        .child(form_button(
                            "about-btn-diagnostics",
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
                        ))
                        .child(form_button(
                            "about-show-licences",
                            "Licence",
                            palette,
                            false,
                            false,
                            false,
                            actions.click(|this, _window, _cx| {
                                let revealed = find_licence_path()
                                    .is_some_and(|path| reveal_in_file_manager(&path).is_ok());
                                if !revealed {
                                    this.open_external_url(format!(
                                        "{GITHUB_REPO_URL}/blob/main/LICENSE"
                                    ));
                                }
                            }),
                        )),
                ),
        );

    // ---- Updates (persisted auto-check + live Auto-Updater card)
    let update_rows = vec![
        pill_toggle_row(
            palette,
            "settings-update-auto",
            "Check for updates automatically",
            None,
            Some("Verified against SHA-256 before installing."),
            None,
            app.state.update.auto_check_updates,
            false,
            None,
            actions,
            |this, _window, _cx| {
                this.toggle_auto_check_updates();
            },
        ),
        render_update_card(
            &app.state.update,
            palette,
            reduced_motion_active(app),
            actions,
        ),
    ];

    // ---- Developer: MCP Server with 1-click Copy Config + inline JSON disclosure
    let mcp_pill = status_pill(
        MCP_STDIO_COMMAND,
        palette.muted_ink,
        palette.paper,
        false,
        true,
    );
    let config_lines: Vec<&str> = MCP_CONFIG_JSON.lines().collect();
    let mut developer_rows = vec![labeled_row(
        setting_label_with_badge(
            "MCP Server",
            Some(mcp_pill),
            Some(&format!(
                "Let Claude Code, Cursor, or Codex drive Cue over stdio (MCP {MCP_PROTOCOL_VERSION})."
            )),
            None,
            palette,
        ),
        vec![
            quiet_button(
                "settings-mcp-drawer-toggle",
                if mcp_open { "Hide ▴" } else { "JSON ▾" },
                palette,
                actions.click(|_this, _window, cx| {
                    SETTINGS_UI.with(|s| {
                        let mut ui = s.borrow_mut();
                        ui.mcp_drawer_open = !ui.mcp_drawer_open;
                    });
                    cx.notify();
                }),
            ),
            form_button(
                "settings-mcp-copy",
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
            ),
        ],
        palette,
    )];
    if mcp_open {
        developer_rows.push(
            div()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .px(px(16.0))
                .py(px(12.0))
                .child(code_box(palette, &config_lines))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(11.0))
                                .text_color(palette.muted_ink)
                                .child("Every MCP tool call passes through SafetyGate."),
                        )
                        .child(quiet_button(
                            "settings-mcp-stdio-copy",
                            if snapshot.copied_stdio {
                                "Copied!"
                            } else {
                                "Copy command"
                            },
                            palette,
                            actions.click(|_this, _window, cx| {
                                copy_feedback(MCP_STDIO_COMMAND, CopyWhich::Stdio, cx);
                            }),
                        )),
                ),
        );
    }

    div()
        .flex()
        .flex_col()
        .gap(px(20.0))
        .w_full()
        .child(editorial_page_header(
            SettingsPage::About,
            Some(version_subtitle),
            palette,
        ))
        .child(hairline_group(palette, vec![hero]))
        .child(titled_group("Updates", None, palette, update_rows))
        .child(titled_group("Developer", None, palette, developer_rows))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_tab_order_matches_a29_v2_five_tabs() {
        let labels: Vec<&str> = SettingsPage::ALL
            .into_iter()
            .map(|p| p.tab_label())
            .collect();
        assert_eq!(
            labels,
            vec!["General", "AI & Models", "Voice & Keys", "Safety", "About"]
        );
        let titles: Vec<&str> = SettingsPage::ALL
            .into_iter()
            .map(|p| p.page_title())
            .collect();
        assert_eq!(
            titles,
            vec![
                "General",
                "AI & Models",
                "Voice & Shortcuts",
                "Safety & Privacy",
                "About & Updates"
            ]
        );
    }

    #[test]
    fn page_summaries_and_keys_are_stable() {
        assert_eq!(SettingsPage::General.key(), "general");
        assert_eq!(SettingsPage::AiModels.key(), "ai-models");
        assert_eq!(SettingsPage::VoiceKeys.key(), "voice-keys");
        assert_eq!(SettingsPage::Safety.key(), "safety");
        assert_eq!(SettingsPage::About.key(), "about");
        for page in SettingsPage::ALL {
            assert!(!page.summary().is_empty());
        }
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
    fn voice_shortcut_previews_cover_all_four_cheat_sheet_tiles() {
        for preview in [
            VoiceShortcutPreview::TalkType,
            VoiceShortcutPreview::ToggleCue,
            VoiceShortcutPreview::MuteMic,
            VoiceShortcutPreview::EmergencyStop,
        ] {
            let caption = preview.caption("⌥ Space");
            assert!(!caption.is_empty());
        }
        assert!(
            VoiceShortcutPreview::EmergencyStop
                .caption("⌥ Space")
                .contains("Esc")
        );
    }

    #[test]
    fn ui_copy_never_uses_em_or_en_dashes() {
        fn assert_clean(context: &str, text: &str) {
            assert!(
                !text.contains('\u{2014}') && !text.contains('\u{2013}'),
                "{context} must not contain an em or en dash: {text:?}"
            );
        }
        for page in SettingsPage::ALL {
            assert_clean("settings tab label", page.tab_label());
            assert_clean("settings page title", page.page_title());
            assert_clean("settings summary", page.summary());
        }
        for preview in [
            VoiceShortcutPreview::TalkType,
            VoiceShortcutPreview::ToggleCue,
            VoiceShortcutPreview::MuteMic,
            VoiceShortcutPreview::EmergencyStop,
        ] {
            assert_clean("voice shortcut caption", &preview.caption("⌥ Space"));
        }
        for level in EffortLevel::ALL {
            assert_clean("effort label", level.label());
            assert_clean("effort detail", level.detail());
        }
        for provider in ModelProvider::ALL_WITH_ACP {
            assert_clean("provider label", provider.label());
            for model in provider.models() {
                assert_clean("model preset", model);
            }
        }
        for step in crate::app_state::OnboardingStep::ALL {
            assert_clean("onboarding step title", step.title());
        }
        // `CuePose::status_line()` lives in cue-core (outside cue-gpui ownership); every
        // cue-gpui surface renders its own dash-free labels for those poses.
        for pose in CuePose::ALL {
            assert_clean("pose label", pose.label());
        }
        let mut state = CueAppState::default();
        state.finish_onboarding();
        assert_clean("onboarding completion status", &state.status_message);
        state.skip_onboarding();
        assert_clean("onboarding skip status", &state.status_message);
        assert_clean(
            "voice shortcut note",
            "Hold ⌥ Space to speak. Double-tap to type instead.",
        );
        assert_clean(
            "notch preview caption",
            "Glides open from the notch. Type or speak directly, then press Return.",
        );
    }

    #[test]
    fn top_tab_icons_match_a29_v2_symbols() {
        let icons: Vec<Icon> = SettingsPage::ALL.into_iter().map(|p| p.icon()).collect();
        assert_eq!(
            icons,
            vec![
                Icon::Gear,
                Icon::Sparkle,
                Icon::Waveform,
                Icon::ShieldLock,
                Icon::MascotCard,
            ]
        );
    }

    #[test]
    fn settings_destination_deep_links_to_the_right_page() {
        reset_thread_state();
        for (destination, expected_tab, expected_page, expected_brain) in [
            (
                SettingsDestination::General,
                SettingsTab::General,
                SettingsPage::General,
                None,
            ),
            (
                SettingsDestination::ModelKeys,
                SettingsTab::McpAndShortcuts,
                SettingsPage::AiModels,
                None,
            ),
            (
                SettingsDestination::Activity,
                SettingsTab::McpAndShortcuts,
                SettingsPage::AiModels,
                Some(AiBrainMode::ApiKeys),
            ),
        ] {
            let mut state = CueAppState::default();
            state.set_settings_tab(SettingsTab::PrivacyAndSafety);
            open_settings_destination(&mut state, destination);
            assert_eq!(state.settings_tab, expected_tab);
            assert_eq!(resolve_active_page(state.settings_tab), expected_page);
            assert_eq!(
                SETTINGS_UI.with(|s| s.borrow().ai_brain_mode),
                expected_brain
            );
        }
        // Deep-linking to Activity from a Local / ACP provider must align the provider with
        // the API Keys page instead of mixing OpenRouter with a Local key field.
        let mut local = CueAppState::default();
        local.select_provider(ModelProvider::LocalOllama);
        open_settings_destination(&mut local, SettingsDestination::Activity);
        assert_eq!(local.provider, ModelProvider::OpenRouter);
        assert_eq!(local.selected_model, ModelProvider::OpenRouter.models()[0]);
        assert_eq!(resolve_ai_brain_mode(local.provider), AiBrainMode::ApiKeys);
        reset_thread_state();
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
    fn ai_brain_mode_switches_across_acp_api_and_local_providers() {
        reset_thread_state();
        for acp in ModelProvider::ACP_PROVIDERS {
            assert_eq!(AiBrainMode::from_provider(acp), AiBrainMode::Subscriptions);
            assert_eq!(resolve_ai_brain_mode(acp), AiBrainMode::Subscriptions);
        }
        for api in [
            ModelProvider::OpenRouter,
            ModelProvider::Anthropic,
            ModelProvider::OpenAi,
            ModelProvider::Google,
        ] {
            assert_eq!(AiBrainMode::from_provider(api), AiBrainMode::ApiKeys);
            assert_eq!(resolve_ai_brain_mode(api), AiBrainMode::ApiKeys);
        }
        assert_eq!(
            AiBrainMode::from_provider(ModelProvider::LocalOllama),
            AiBrainMode::Local
        );

        // Explicit mode override takes precedence over provider default.
        SETTINGS_UI.with(|s| s.borrow_mut().ai_brain_mode = Some(AiBrainMode::Local));
        assert_eq!(
            resolve_ai_brain_mode(ModelProvider::OpenRouter),
            AiBrainMode::Local
        );
        SETTINGS_UI.with(|s| s.borrow_mut().ai_brain_mode = Some(AiBrainMode::Subscriptions));
        assert_eq!(
            resolve_ai_brain_mode(ModelProvider::Anthropic),
            AiBrainMode::Subscriptions
        );

        // Local runtime presets cover Ollama, LM Studio, and MLX.
        assert_eq!(
            LocalRuntimePreset::Ollama.endpoint(),
            "http://localhost:11434/v1"
        );
        assert_eq!(
            LocalRuntimePreset::LmStudio.endpoint(),
            "http://localhost:1234/v1"
        );
        assert_eq!(
            LocalRuntimePreset::Mlx.endpoint(),
            "http://localhost:8080/v1"
        );
        for preset in LocalRuntimePreset::ALL {
            assert!(!preset.label().is_empty());
            assert!(!preset.default_model().is_empty());
        }

        // Spending stepper clamps cleanly to SPENDING_LIMITS bounds.
        assert_eq!(step_spending_limit(5, -1), 5);
        assert_eq!(step_spending_limit(5, 1), 10);
        assert_eq!(step_spending_limit(25, 1), 50);
        assert_eq!(step_spending_limit(100, 1), 100);

        // Voice shortcut preview tiles map to distinct mascot poses and non-empty captions.
        assert_eq!(VoiceShortcutPreview::TalkType.pose(), CuePose::Listening);
        assert_eq!(VoiceShortcutPreview::ToggleCue.pose(), CuePose::Resting);
        assert_eq!(VoiceShortcutPreview::MuteMic.pose(), CuePose::Paused);
        assert_eq!(VoiceShortcutPreview::EmergencyStop.pose(), CuePose::Error);
        assert!(
            VoiceShortcutPreview::TalkType
                .caption("⌥ Space")
                .contains("⌥ Space")
        );
        reset_thread_state();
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

    #[test]
    fn voice_keys_copy_has_zero_em_or_en_dashes() {
        let mut copy: Vec<&str> = Vec::new();
        for choice in ParakeetModelChoice::ALL {
            copy.push(parakeet_choice_label(choice));
            copy.push(parakeet_download_button_label(choice));
        }
        let mut stt = LocalSttStatus::default();
        copy.push(silero_vad_status_label(&stt));
        stt.silero_vad_cached = true;
        copy.push(silero_vad_status_label(&stt));
        stt.silero_vad_ready = true;
        copy.push(silero_vad_status_label(&stt));

        for voice in CueVoiceChoice::ALL {
            copy.push(voice.short_name());
            copy.push(voice.display_name());
            copy.push(reply_voice_detail(voice, true));
            copy.push(reply_voice_detail(voice, false));
        }
        for speed in ReplyVoiceSpeed::ALL {
            copy.push(speed.title());
        }

        for line in copy {
            assert!(
                !line.contains('\u{2014}') && !line.contains('\u{2013}'),
                "Voice & Keys UI copy must not contain em/en dashes: {line:?}"
            );
        }
    }

    #[test]
    fn voice_keys_roster_matches_nine_voices_and_parakeet_models() {
        let voice_names: Vec<&str> = CueVoiceChoice::ALL
            .into_iter()
            .map(CueVoiceChoice::short_name)
            .collect();
        assert_eq!(
            voice_names,
            vec![
                "Off", "System", "Heart", "Puck", "Isabella", "Fable", "Pico", "Nano", "Clear"
            ]
        );
        assert_eq!(
            parakeet_choice_label(ParakeetModelChoice::EnglishV2),
            "Parakeet v2 (English)"
        );
        assert_eq!(
            parakeet_choice_label(ParakeetModelChoice::MultilingualUltra),
            "Parakeet Ultra (25 languages)"
        );
        assert_eq!(
            parakeet_download_button_label(ParakeetModelChoice::EnglishV2),
            "Download (~630 MB)"
        );
    }
}
