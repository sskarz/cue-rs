//! Symbolic World Model Lite (`WorldModel`, `Skill`, `SkillComposer`, `ComposerOutcome`).
//!
//! Provides a deterministic, **strictly fail-closed** fast-path for high-confidence,
//! verified desktop/browser skills:
//! - **On by default** (`WorldModel::default().is_enabled() == true`).
//! - **Zero-LLM built-in fast paths** for strictly single-intent `open <App>`, `open <URL>`,
//!   and single-intent search commands.
//! - **Live skill learning** from cleanly completed, safe, deterministic LLM workflows.
//! - **Never repeats uncertain or already-attempted actions** in a session.
//! - **Never bypasses `SafetyGate` or absolute checkout/payment safeguards** — every step
//!   in a matched skill is checked through [`SafetyGate::evaluate`].

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use url::Url;

use crate::safety::{
    ActionKind, ActionStep, SafetyDecision, SafetyGate, SafetyOutboundContext, SafetyRisk,
};
use crate::state::AppSettings;

/// Default fail-closed confidence threshold required before a skill can fast-path.
pub const DEFAULT_MIN_CONFIDENCE: f32 = 0.90;

/// Maximum number of steps eligible for automatic live skill recording.
pub const MAX_LEARNED_SKILL_STEPS: usize = 12;

/// Initial confidence assigned to a newly learned verified skill (above [`DEFAULT_MIN_CONFIDENCE`]
/// so the warm second run replays with zero LLM calls).
pub const INITIAL_LEARNED_SKILL_CONFIDENCE: f32 = 0.92;

/// Normalizes a user goal phrase into a canonical trigger string:
/// trims outer whitespace, collapses internal whitespace runs to a single space,
/// lowercases ASCII, and strips an optional leading `"please "` prefix.
pub fn normalize_goal_trigger(goal: &str) -> String {
    let collapsed: String = goal
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    collapsed
        .strip_prefix("please ")
        .unwrap_or(&collapsed)
        .trim()
        .to_string()
}

/// Strips outer whitespace and an optional case-insensitive `"please "` prefix
/// while preserving the original casing of the remaining text.
///
/// Compares raw bytes before slicing so multi-byte UTF-8 goals (e.g. Chinese or
/// emoji prompts) can never panic on a non-character-boundary slice index.
fn strip_polite_prefix(goal: &str) -> &str {
    let trimmed = goal.trim();
    const PREFIX: &[u8] = b"please ";
    if trimmed.len() >= PREFIX.len()
        && trimmed.as_bytes()[..PREFIX.len()].eq_ignore_ascii_case(PREFIX)
    {
        // Matching ASCII bytes guarantees index `PREFIX.len()` is a char boundary.
        trimmed[PREFIX.len()..].trim_start()
    } else {
        trimmed
    }
}

/// Strips a case-insensitive ASCII prefix from `s`, returning the remaining slice
/// with its original casing preserved. Returns `None` for non-ASCII prefixes.
fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let prefix = prefix.as_bytes();
    if !prefix.is_ascii() {
        return None;
    }
    let bytes = s.as_bytes();
    if bytes.len() >= prefix.len() && bytes[..prefix.len()].eq_ignore_ascii_case(prefix) {
        // Matching ASCII bytes guarantees `prefix.len()` is a char boundary in `s`.
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

/// Strips a trailing ASCII `.app` suffix (case-insensitively) without ever slicing
/// through a multi-byte UTF-8 character.
fn strip_dot_app_suffix(name: &str) -> &str {
    let bytes = name.as_bytes();
    if bytes.len() > 4 && bytes[bytes.len() - 4..].eq_ignore_ascii_case(b".app") {
        // The trailing four bytes are ASCII, so `len - 4` is a char boundary.
        &name[..name.len() - 4]
    } else {
        name
    }
}

/// Snapshot of the observable desktop/browser environment used for precondition matching
/// and `SafetyGate` context evaluation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldState {
    #[serde(default)]
    pub frontmost_app: String,
    #[serde(default)]
    pub window_title: String,
    #[serde(default)]
    pub page_host: String,
    #[serde(default)]
    pub page_url: String,
    #[serde(default)]
    pub dialog_text: Option<String>,
    #[serde(default)]
    pub visible_controls: Vec<String>,
    #[serde(default)]
    pub focused_role: Option<String>,
    #[serde(default)]
    pub focused_value: Option<String>,
}

impl WorldState {
    /// Converts this world state into the [`SafetyOutboundContext`] expected by [`SafetyGate`].
    pub fn to_safety_context(&self) -> SafetyOutboundContext {
        SafetyOutboundContext {
            frontmost_app: self.frontmost_app.clone(),
            window_title: self.window_title.clone(),
            page_host: self.page_host.clone(),
            page_url: self.page_url.clone(),
            dialog_text: self.dialog_text.clone(),
        }
    }

    /// Returns `true` iff every non-empty constraint in `predicate` is satisfied.
    pub fn matches_precondition(&self, predicate: &StatePredicate) -> bool {
        if let Some(app) = &predicate.app_contains
            && !self
                .frontmost_app
                .to_ascii_lowercase()
                .contains(&app.to_ascii_lowercase())
        {
            return false;
        }
        if let Some(host) = &predicate.host_equals
            && !self.page_host.eq_ignore_ascii_case(host)
        {
            return false;
        }
        if let Some(title) = &predicate.title_contains
            && !self
                .window_title
                .to_ascii_lowercase()
                .contains(&title.to_ascii_lowercase())
        {
            return false;
        }
        for required in &predicate.required_controls {
            let found = self
                .visible_controls
                .iter()
                .any(|c| c.eq_ignore_ascii_case(required));
            if !found {
                return false;
            }
        }
        true
    }
}

/// Preconditions that must hold in [`WorldState`] before a [`Skill`] is eligible.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatePredicate {
    #[serde(default)]
    pub app_contains: Option<String>,
    #[serde(default)]
    pub host_equals: Option<String>,
    #[serde(default)]
    pub title_contains: Option<String>,
    #[serde(default)]
    pub required_controls: Vec<String>,
}

/// A verified, reusable symbolic action sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Skill {
    pub id: String,
    pub name: String,
    /// Case-insensitive intent phrases that trigger this skill.
    pub intent_patterns: Vec<String>,
    pub precondition: StatePredicate,
    pub steps: Vec<ActionStep>,
    /// Confidence in `[0.0, 1.0]`. Must meet `WorldModel::min_confidence` to fire.
    pub confidence: f32,
    #[serde(default)]
    pub verified_runs: u32,
    #[serde(default)]
    pub failed_runs: u32,
}

impl Skill {
    pub fn matches_goal(&self, goal: &str) -> bool {
        let norm_goal = normalize_goal_trigger(goal);
        if norm_goal.is_empty() {
            return false;
        }
        self.intent_patterns.iter().any(|p| {
            let pat = normalize_goal_trigger(p);
            !pat.is_empty() && norm_goal == pat
        })
    }
}

/// Words that indicate a multi-intent clause, action verb, or non-app phrasing inside
/// an `open <AppName>` target and therefore force fail-closed fallback to the LLM planner.
const APP_CLAUSE_FORBIDDEN_WORDS: &[&str] = &[
    "and", "then", "next", "finally", "but", "so", "also", "please", "plus", "after", "before",
    "to", "in", "on", "at", "of", "for", "with", "from", "by", "into", "onto", "about", "as", "or",
    "if", "when", "while", "until", "where", "that", "this", "my", "the", "a", "an", "your", "our",
    "their", "its", "me", "it", "up", "out", "off", "down", "back", "over", "open", "launch",
    "start", "switch", "go", "navigate", "click", "press", "type", "save", "close", "quit",
    "delete", "remove", "move", "copy", "create", "make", "set", "turn", "run", "send", "read",
    "search", "find", "tell", "show", "write", "edit", "replace", "select", "scroll", "download",
    "upload", "buy", "order", "pay", "call", "message", "email", "check", "add", "put", "fill",
    "enter", "use", "try", "play", "pause", "stop", "watch", "listen", "visit", "browse", "login",
    "sign", "log", "submit", "confirm", "cancel", "checkout", "billing", "cart", "payment",
];

/// Shell, scripting, terminal, privilege, and system/admin utilities that must NEVER
/// fast-path via `builtin_open_app`.
const UNSAFE_OR_SYSTEM_APP_WORDS: &[&str] = &[
    "terminal",
    "iterm",
    "iterm2",
    "warp",
    "alacritty",
    "kitty",
    "wezterm",
    "hyper",
    "ghostty",
    "console",
    "shell",
    "bash",
    "zsh",
    "sh",
    "fish",
    "dash",
    "csh",
    "tcsh",
    "ksh",
    "cmd",
    "powershell",
    "pwsh",
    "wt",
    "osascript",
    "python",
    "python3",
    "ruby",
    "perl",
    "node",
    "sudo",
    "su",
    "ssh",
    "scp",
    "sftp",
    "curl",
    "wget",
    "rm",
    "dd",
    "chmod",
    "chown",
    "kill",
    "killall",
    "pkill",
    "keychain",
    "automator",
    "shortcuts",
    "regedit",
    "settings",
    "preferences",
];

/// Multi-word system/admin utilities rejected by `builtin_open_app`.
const UNSAFE_OR_SYSTEM_APP_PHRASES: &[&str] = &[
    "system settings",
    "system preferences",
    "disk utility",
    "activity monitor",
    "keychain access",
    "migration assistant",
    "boot camp assistant",
    "directory utility",
    "bluetooth file exchange",
    "script editor",
    "command prompt",
    "windows terminal",
    "registry editor",
    "task manager",
    "control panel",
    "device manager",
    "security agent",
    "privacy settings",
];

/// Generic UI/document nouns that refer to in-app controls or resources rather than
/// standalone desktop applications (e.g., `"open docs"`, `"open tab"`, `"open file"`).
const GENERIC_UI_NOUNS: &[&str] = &[
    "docs",
    "doc",
    "document",
    "documents",
    "tab",
    "tabs",
    "link",
    "links",
    "page",
    "pages",
    "file",
    "files",
    "folder",
    "folders",
    "window",
    "windows",
    "menu",
    "menus",
    "profile",
    "profiles",
    "inbox",
    "chat",
    "chats",
    "help",
    "home",
    "dashboard",
    "notifications",
    "account",
    "downloads",
    "bookmarks",
    "history",
    "extensions",
    "plugins",
    "sidebar",
    "inspector",
    "devtools",
    "sheet",
    "slide",
    "slides",
    "presentation",
    "image",
    "photo",
    "video",
    "audio",
    "pdf",
    "report",
    "reports",
    "logs",
    "config",
    "env",
    "url",
    "website",
    "site",
    "app",
    "application",
    "browser",
];

/// Built-in zero-LLM fast path for strictly single-intent `open <AppName>`,
/// `launch <AppName>`, and `switch to <AppName>` prompts.
///
/// Strictly rejects multi-intent clauses (`"and ..."`, `"then ..."`, `"to ..."`, `","`),
/// unsafe/shell/system targets, hidden/private apps, URLs, and generic UI nouns.
fn builtin_open_app(goal: &str) -> Option<Skill> {
    let trimmed = strip_polite_prefix(goal);
    let rest = strip_ascii_prefix_ignore_case(trimmed, "open ")
        .or_else(|| strip_ascii_prefix_ignore_case(trimmed, "launch "))
        .or_else(|| strip_ascii_prefix_ignore_case(trimmed, "switch to "))?;
    let app = rest.trim();
    if app.is_empty() || app.len() > 64 {
        return None;
    }

    let app_lower = app.to_ascii_lowercase();
    if app_lower.contains("://")
        || app_lower.starts_with("http:")
        || app_lower.starts_with("https:")
        || app_lower.starts_with("www.")
        || app_lower.starts_with("file:")
        || app_lower.starts_with("javascript:")
        || app_lower.starts_with("data:")
    {
        return None;
    }

    // Strip optional `.app` suffix (case-insensitive) for validation.
    let app_base = strip_dot_app_suffix(app);

    if app_base.is_empty()
        || !app_base.chars().next().is_some_and(char::is_alphanumeric)
        || !app_base
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '\'' | '+'))
    {
        return None;
    }

    let words: Vec<&str> = app_base.split_whitespace().collect();
    if words.is_empty() || words.len() > 4 {
        return None;
    }

    let collapsed_lower = words
        .iter()
        .map(|w| w.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(" ");

    if UNSAFE_OR_SYSTEM_APP_PHRASES.contains(&collapsed_lower.as_str()) {
        return None;
    }
    if words.len() == 1 && GENERIC_UI_NOUNS.contains(&collapsed_lower.as_str()) {
        return None;
    }

    for word in &words {
        let clean = word
            .trim_matches(|c| matches!(c, '-' | '\'' | '+'))
            .to_ascii_lowercase();
        if clean.is_empty()
            || APP_CLAUSE_FORBIDDEN_WORDS.contains(&clean.as_str())
            || UNSAFE_OR_SYSTEM_APP_WORDS.contains(&clean.as_str())
        {
            return None;
        }
    }

    // Strictly reject Privacy Shield hidden/private apps (e.g. 1Password, Keychain, Signal).
    if SafetyGate::is_hidden_app(app) || SafetyGate::is_hidden_app(app_base) {
        return None;
    }

    Some(Skill {
        id: "builtin.open_app".into(),
        name: format!("Open {app}"),
        intent_patterns: vec![normalize_goal_trigger(goal)],
        precondition: StatePredicate::default(),
        steps: vec![ActionStep::new(ActionKind::OpenApp, app)],
        confidence: 0.95,
        verified_runs: 0,
        failed_runs: 0,
    })
}

/// Built-in zero-LLM fast path for strictly single-intent `open <https://...>` and
/// `go to <https://...>` prompts.
///
/// Accepts valid `http://` or `https://` URLs with a non-empty host, no embedded
/// credentials, and zero trailing clauses or whitespace.
fn builtin_open_url(goal: &str) -> Option<Skill> {
    let trimmed = strip_polite_prefix(goal);
    let rest = strip_ascii_prefix_ignore_case(trimmed, "open ")
        .or_else(|| strip_ascii_prefix_ignore_case(trimmed, "go to "))?;
    let raw_url = rest.trim();
    if raw_url.is_empty()
        || raw_url.len() > 2048
        || raw_url.chars().any(char::is_whitespace)
        || raw_url.ends_with(',')
        || raw_url.ends_with(';')
    {
        return None;
    }

    let parsed = Url::parse(raw_url).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return None;
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return None;
    }

    Some(Skill {
        id: "builtin.open_url".into(),
        name: format!("Open {raw_url}"),
        intent_patterns: vec![normalize_goal_trigger(goal)],
        precondition: StatePredicate::default(),
        steps: vec![ActionStep::new(ActionKind::OpenUrl, raw_url)],
        confidence: 0.95,
        verified_runs: 0,
        failed_runs: 0,
    })
}

/// Platform-native chord for closing the active tab (`cmd+w` on macOS, `ctrl+w` elsewhere).
#[cfg(target_os = "macos")]
const CLOSE_TAB_CHORD: &str = "cmd+w";
#[cfg(not(target_os = "macos"))]
const CLOSE_TAB_CHORD: &str = "ctrl+w";

/// Platform-native chord for opening a new tab (`cmd+t` on macOS, `ctrl+t` elsewhere).
#[cfg(target_os = "macos")]
const NEW_TAB_CHORD: &str = "cmd+t";
#[cfg(not(target_os = "macos"))]
const NEW_TAB_CHORD: &str = "ctrl+t";

/// Platform-native chord for navigating back (`cmd+[` on macOS, `alt+left` elsewhere).
#[cfg(target_os = "macos")]
const GO_BACK_CHORD: &str = "cmd+[";
#[cfg(not(target_os = "macos"))]
const GO_BACK_CHORD: &str = "alt+left";

/// Platform-native chord for navigating forward (`cmd+]` on macOS, `alt+right` elsewhere).
#[cfg(target_os = "macos")]
const GO_FORWARD_CHORD: &str = "cmd+]";
#[cfg(not(target_os = "macos"))]
const GO_FORWARD_CHORD: &str = "alt+right";

/// Platform-native chord for reloading the current page/tab (`cmd+r` on macOS, `ctrl+r` elsewhere).
#[cfg(target_os = "macos")]
const RELOAD_CHORD: &str = "cmd+r";
#[cfg(not(target_os = "macos"))]
const RELOAD_CHORD: &str = "ctrl+r";

/// Platform-native chord for reopening the last closed tab (`cmd+shift+t` on macOS, `ctrl+shift+t` elsewhere).
#[cfg(target_os = "macos")]
const REOPEN_TAB_CHORD: &str = "cmd+shift+t";
#[cfg(not(target_os = "macos"))]
const REOPEN_TAB_CHORD: &str = "ctrl+shift+t";

/// Platform-native chord for opening a new window (`cmd+n` on macOS, `ctrl+n` elsewhere).
#[cfg(target_os = "macos")]
const NEW_WINDOW_CHORD: &str = "cmd+n";
#[cfg(not(target_os = "macos"))]
const NEW_WINDOW_CHORD: &str = "ctrl+n";

/// Platform-native chord for minimizing the active window.
#[cfg(target_os = "macos")]
const MINIMIZE_WINDOW_CHORD: &str = "cmd+m";
#[cfg(target_os = "windows")]
const MINIMIZE_WINDOW_CHORD: &str = "super+down";
#[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
const MINIMIZE_WINDOW_CHORD: &str = "super+h";

/// Platform-native chord for cycling windows (`cmd+\`` on macOS, `alt+tab` elsewhere).
#[cfg(target_os = "macos")]
const CYCLE_WINDOW_CHORD: &str = "cmd+`";
#[cfg(not(target_os = "macos"))]
const CYCLE_WINDOW_CHORD: &str = "alt+tab";

/// Platform-native chord for toggling fullscreen (`ctrl+cmd+f` on macOS, `F11` elsewhere).
#[cfg(target_os = "macos")]
const FULLSCREEN_CHORD: &str = "ctrl+cmd+f";
#[cfg(not(target_os = "macos"))]
const FULLSCREEN_CHORD: &str = "F11";

/// Platform-native modifier prefix for ordinal tab jumps (`cmd+1..9` on macOS, `ctrl+1..9` elsewhere).
#[cfg(target_os = "macos")]
const TAB_PLACE_MODIFIER: &str = "cmd";
#[cfg(not(target_os = "macos"))]
const TAB_PLACE_MODIFIER: &str = "ctrl";

/// Platform-native chord for in-page find (`cmd+f` on macOS, `ctrl+f` elsewhere).
#[cfg(target_os = "macos")]
const FIND_IN_PAGE_CHORD: &str = "cmd+f";
#[cfg(not(target_os = "macos"))]
const FIND_IN_PAGE_CHORD: &str = "ctrl+f";

/// Built-in zero-LLM fast path for strictly single-intent ordinal and relative tab switching:
/// - `"go to first tab"`, `"go to the second tab"`, `"switch to tab 3"`, `"go to last tab"`
/// - `"next tab"`, `"previous tab"`, `"reopen closed tab"`
///
/// Strictly fail-closed: rejects multi-step clauses, app-qualified targets (`"tab 2 in Safari"`),
/// out-of-range ordinals (`0`, `10+`), and named tabs (`"work tab"`).
fn builtin_tab_place(goal: &str) -> Option<Skill> {
    let normalized = normalize_goal_trigger(goal);
    if normalized.is_empty() {
        return None;
    }

    let relative = match normalized.as_str() {
        "next tab"
        | "go to next tab"
        | "go to the next tab"
        | "switch to next tab"
        | "switch to the next tab" => Some((
            "builtin.next_tab",
            "Next tab".to_string(),
            "ctrl+tab".to_string(),
        )),
        "previous tab"
        | "prev tab"
        | "go to previous tab"
        | "go to the previous tab"
        | "go to prev tab"
        | "switch to previous tab"
        | "switch to the previous tab"
        | "switch to prev tab" => Some((
            "builtin.prev_tab",
            "Previous tab".to_string(),
            "ctrl+shift+tab".to_string(),
        )),
        "reopen tab"
        | "reopen closed tab"
        | "reopen the closed tab"
        | "reopen last tab"
        | "reopen last closed tab"
        | "undo close tab" => Some((
            "builtin.reopen_tab",
            "Reopen closed tab".to_string(),
            REOPEN_TAB_CHORD.to_string(),
        )),
        _ => None,
    };
    if let Some((id, name, chord)) = relative {
        return Some(Skill {
            id: id.into(),
            name: name.clone(),
            intent_patterns: vec![normalized],
            precondition: StatePredicate::default(),
            steps: vec![ActionStep::new(ActionKind::KeyCombo, chord).with_label(name)],
            confidence: 0.96,
            verified_runs: 0,
            failed_runs: 0,
        });
    }

    let target = normalized
        .strip_prefix("go to ")
        .or_else(|| normalized.strip_prefix("switch to "))
        .or_else(|| normalized.strip_prefix("jump to "))
        .or_else(|| normalized.strip_prefix("select "))
        .or_else(|| normalized.strip_prefix("show "))
        .or_else(|| normalized.strip_prefix("open "))?;
    let target = target.strip_prefix("the ").unwrap_or(target).trim();

    let (digit, label) = match target {
        "first tab" | "1st tab" | "tab 1" | "tab #1" | "tab one" => ('1', "Switch to tab 1"),
        "second tab" | "2nd tab" | "tab 2" | "tab #2" | "tab two" => ('2', "Switch to tab 2"),
        "third tab" | "3rd tab" | "tab 3" | "tab #3" | "tab three" => ('3', "Switch to tab 3"),
        "fourth tab" | "4th tab" | "tab 4" | "tab #4" | "tab four" => ('4', "Switch to tab 4"),
        "fifth tab" | "5th tab" | "tab 5" | "tab #5" | "tab five" => ('5', "Switch to tab 5"),
        "sixth tab" | "6th tab" | "tab 6" | "tab #6" | "tab six" => ('6', "Switch to tab 6"),
        "seventh tab" | "7th tab" | "tab 7" | "tab #7" | "tab seven" => ('7', "Switch to tab 7"),
        "eighth tab" | "8th tab" | "tab 8" | "tab #8" | "tab eight" => ('8', "Switch to tab 8"),
        "last tab" | "final tab" | "rightmost tab" | "ninth tab" | "9th tab" | "tab 9"
        | "tab #9" | "tab nine" => ('9', "Switch to last tab"),
        _ => return None,
    };

    let chord = format!("{TAB_PLACE_MODIFIER}+{digit}");
    Some(Skill {
        id: "builtin.tab_place".into(),
        name: label.into(),
        intent_patterns: vec![normalized],
        precondition: StatePredicate::default(),
        steps: vec![ActionStep::new(ActionKind::KeyCombo, chord).with_label(label)],
        confidence: 0.96,
        verified_runs: 0,
        failed_runs: 0,
    })
}

/// Built-in zero-LLM fast path for strictly single-intent OS window controls
/// (minimize, new window, cycle windows, fullscreen, go forward, reload).
///
/// Uses exact normalized equality so multi-step prompts always fail closed to the LLM planner.
fn builtin_window_control(goal: &str) -> Option<Skill> {
    let normalized = normalize_goal_trigger(goal);
    let (id, name, chord) = match normalized.as_str() {
        "minimize window" | "minimize this window" | "minimize the window" => (
            "builtin.minimize_window",
            "Minimize window",
            MINIMIZE_WINDOW_CHORD,
        ),
        "new window" | "open new window" | "open a new window" => {
            ("builtin.new_window", "New window", NEW_WINDOW_CHORD)
        }
        "next window" | "switch window" | "cycle window" | "cycle windows" => {
            ("builtin.cycle_window", "Next window", CYCLE_WINDOW_CHORD)
        }
        "full screen" | "fullscreen" | "toggle full screen" | "toggle fullscreen"
        | "enter full screen" | "exit full screen" => (
            "builtin.toggle_fullscreen",
            "Toggle fullscreen",
            FULLSCREEN_CHORD,
        ),
        "go forward" | "navigate forward" => ("builtin.go_forward", "Go forward", GO_FORWARD_CHORD),
        "reload" | "refresh" | "reload page" | "refresh page" | "reload tab" | "refresh tab" => {
            ("builtin.reload", "Reload page", RELOAD_CHORD)
        }
        _ => return None,
    };

    Some(Skill {
        id: id.into(),
        name: name.into(),
        intent_patterns: vec![normalized],
        precondition: StatePredicate::default(),
        steps: vec![ActionStep::new(ActionKind::KeyCombo, chord).with_label(name)],
        confidence: 0.96,
        verified_runs: 0,
        failed_runs: 0,
    })
}

/// Built-in zero-LLM fast path for strictly single-intent local commands:
/// - `"scroll down"` / `"scroll up"` (and `"page down"` / `"page up"`)
/// - `"open downloads"` / `"open desktop"` / `"open documents"`
/// - `"close tab"`, `"new tab"`, `"go back"`
///
/// Uses exact normalized equality so multi-step prompts (e.g. `"close tab and open Safari"`)
/// always fail closed to the LLM planner.
fn builtin_local_command(goal: &str) -> Option<Skill> {
    let normalized = normalize_goal_trigger(goal);
    let (id, name, step) = match normalized.as_str() {
        "scroll down" | "page down" => (
            "builtin.scroll_down",
            "Scroll down",
            ActionStep::new(ActionKind::KeyCombo, "PageDown").with_label("Scroll down"),
        ),
        "scroll up" | "page up" => (
            "builtin.scroll_up",
            "Scroll up",
            ActionStep::new(ActionKind::KeyCombo, "PageUp").with_label("Scroll up"),
        ),
        "open downloads" | "open downloads folder" => (
            "builtin.open_folder",
            "Open Downloads",
            ActionStep::new(ActionKind::OpenApp, "folder:Downloads").with_label("Open Downloads"),
        ),
        "open desktop" | "open desktop folder" => (
            "builtin.open_folder",
            "Open Desktop",
            ActionStep::new(ActionKind::OpenApp, "folder:Desktop").with_label("Open Desktop"),
        ),
        "open documents" | "open documents folder" => (
            "builtin.open_folder",
            "Open Documents",
            ActionStep::new(ActionKind::OpenApp, "folder:Documents").with_label("Open Documents"),
        ),
        "close tab" | "close this tab" | "close the tab" | "close current tab" => (
            "builtin.close_tab",
            "Close tab",
            ActionStep::new(ActionKind::KeyCombo, CLOSE_TAB_CHORD).with_label("Close tab"),
        ),
        "new tab" | "open new tab" | "open a new tab" => (
            "builtin.new_tab",
            "New tab",
            ActionStep::new(ActionKind::KeyCombo, NEW_TAB_CHORD).with_label("New tab"),
        ),
        "go back" | "navigate back" => (
            "builtin.go_back",
            "Go back",
            ActionStep::new(ActionKind::KeyCombo, GO_BACK_CHORD).with_label("Go back"),
        ),
        _ => return None,
    };

    Some(Skill {
        id: id.into(),
        name: name.into(),
        intent_patterns: vec![normalized],
        precondition: StatePredicate::default(),
        steps: vec![step],
        confidence: 0.96,
        verified_runs: 0,
        failed_runs: 0,
    })
}

fn builtin_skill(goal: &str) -> Option<Skill> {
    builtin_local_command(goal)
        .or_else(|| builtin_tab_place(goal))
        .or_else(|| builtin_window_control(goal))
        .or_else(|| builtin_search(goal))
        .or_else(|| builtin_open_url(goal))
        .or_else(|| builtin_open_app(goal))
}

/// Returns `true` if `raw` looks like raw screen coordinates (e.g. `"120,450"`,
/// `"(120, 450)"`, `"x=120 y=450"`, `"120 450"`, `"120x450"`) rather than an AX control title.
fn is_coordinate_target(raw: &str) -> bool {
    let trimmed = raw
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .trim();
    if trimmed.is_empty() {
        return true;
    }
    fn strip_axis(tok: &str) -> &str {
        let t = tok.trim();
        t.strip_prefix("x=")
            .or_else(|| t.strip_prefix("X="))
            .or_else(|| t.strip_prefix("x:"))
            .or_else(|| t.strip_prefix("X:"))
            .or_else(|| t.strip_prefix("y="))
            .or_else(|| t.strip_prefix("Y="))
            .or_else(|| t.strip_prefix("y:"))
            .or_else(|| t.strip_prefix("Y:"))
            .unwrap_or(t)
    }
    let parts: Vec<&str> = trimmed
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() == 2
        && strip_axis(parts[0]).parse::<f64>().is_ok()
        && strip_axis(parts[1]).parse::<f64>().is_ok()
    {
        return true;
    }
    if parts.len() == 1
        && let Some((lhs, rhs)) = parts[0].split_once(['x', 'X'])
        && lhs.parse::<f64>().is_ok()
        && rhs.parse::<f64>().is_ok()
    {
        return true;
    }
    false
}

/// Returns `true` iff `step` is deterministic and eligible for live skill learning.
fn is_learnable_step(step: &ActionStep) -> bool {
    if step.web_tainted {
        return false;
    }
    let target = step.target.trim();
    if target.is_empty() {
        return false;
    }
    match step.kind {
        ActionKind::OpenApp => !SafetyGate::is_hidden_app(target),
        ActionKind::OpenUrl => Url::parse(target)
            .ok()
            .is_some_and(|u| matches!(u.scheme(), "http" | "https") && u.host_str().is_some()),
        ActionKind::KeyCombo | ActionKind::TypeText => true,
        ActionKind::Click => {
            if is_coordinate_target(target) {
                return false;
            }
            if let Some(label) = step.label.as_deref()
                && (label.trim().is_empty() || is_coordinate_target(label))
            {
                return false;
            }
            true
        }
        ActionKind::RunShell
        | ActionKind::DeleteFile
        | ActionKind::SendMessage
        | ActionKind::BrowserScript
        | ActionKind::SubmitForm
        | ActionKind::DialogResponse
        | ActionKind::MenuAction => false,
    }
}

fn slugify_goal(normalized_goal: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in normalized_goal.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let trimmed = slug.trim_end_matches('-').to_string();
    if trimmed.is_empty() {
        "skill".into()
    } else {
        trimmed
    }
}

// Built-in search commands accept one app and one single-intent query.
fn builtin_search(goal: &str) -> Option<Skill> {
    let goal = strip_polite_prefix(goal);
    let lower = goal.to_ascii_lowercase();
    let (app, query) = if let Some(low) = lower.strip_prefix("open ") {
        let rest = &goal[5..];
        let (at, len) = low
            .find(" and search for ")
            .map(|i| (i, 16))
            .or_else(|| low.find(" and search ").map(|i| (i, 12)))?;
        (&rest[..at], &rest[at + len..])
    } else {
        let low = lower.strip_prefix("search for ")?;
        let rest = &goal[11..];
        let at = low.rfind(" in ")?;
        (&rest[at + 4..], &rest[..at])
    };
    let app = app.trim();
    let query = query.trim();
    let app_base = strip_dot_app_suffix(app);
    let forbidden = [
        "and", "then", "next", "finally", "please", "also", "after", "before", "in", "on", "of",
        "for", "with", "from", "at", "by", "open", "launch", "go", "navigate", "click", "press",
        "type", "save", "close", "quit", "delete", "remove", "move", "copy", "create", "make",
        "set", "turn", "run", "send", "read", "search", "tell", "show", "write", "edit", "replace",
        "switch", "select", "scroll", "download", "upload", "buy", "order", "pay", "call",
        "message", "email", "check", "add", "put", "fill", "enter", "use", "try",
    ];
    if app.len() > 64
        || app_base.is_empty()
        || app_base.starts_with('-')
        || !app_base
            .chars()
            .all(|c| c.is_alphanumeric() || " -'&+".contains(c))
    {
        return None;
    }
    let words: Vec<_> = app_base.split_whitespace().collect();
    if words.is_empty()
        || words.len() > 6
        || words.iter().any(|word| {
            forbidden.contains(
                &word
                    .trim_matches(|c| "-'&+".contains(c))
                    .to_ascii_lowercase()
                    .as_str(),
            )
        })
    {
        return None;
    }
    if query.is_empty() || query.len() > 200 {
        return None;
    }
    let joiners = [
        "and", "then", "next", "finally", "but", "so", "also", "please", "plus",
    ];
    if query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|w| joiners.contains(&w.to_ascii_lowercase().as_str()))
    {
        return None;
    }
    let chars: Vec<char> = query.chars().collect();
    if chars.iter().enumerate().any(|(i, c)| {
        if c.is_alphanumeric() || matches!(*c, ' ' | '\'' | '"' | '-' | '+' | '*' | '/') {
            false
        } else if *c == '.' {
            chars.get(i + 1) == Some(&' ')
        } else {
            !((*c == '?' || *c == '!') && i + 1 == chars.len())
        }
    }) {
        return None;
    }
    Some(Skill {
        id: "builtin.search".into(),
        name: "Search in app".into(),
        intent_patterns: vec![normalize_goal_trigger(goal)],
        precondition: StatePredicate::default(),
        steps: vec![
            ActionStep::new(ActionKind::OpenApp, app),
            ActionStep::new(ActionKind::KeyCombo, FIND_IN_PAGE_CHORD),
            ActionStep::new(ActionKind::TypeText, query),
            ActionStep::new(ActionKind::KeyCombo, "return"),
        ],
        confidence: 0.92,
        verified_runs: 0,
        failed_runs: 0,
    })
}

/// Deterministic action signature used to prevent repeating uncertain actions.
pub fn action_signature(step: &ActionStep) -> String {
    format!(
        "{:?}|{}|{}",
        step.kind,
        step.target.trim().to_ascii_lowercase(),
        step.label
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase()
    )
}

/// Symbolic World Model Lite state container.
///
/// **On by default** (`enabled == true`).
#[derive(Debug, Clone)]
pub struct WorldModel {
    enabled: bool,
    min_confidence: f32,
    skills: Vec<Skill>,
    attempted_signatures: HashSet<String>,
    dirty: bool,
    revision: u64,
}

impl Default for WorldModel {
    fn default() -> Self {
        Self::new()
    }
}

impl WorldModel {
    /// Creates a new `WorldModel` with SWM-Lite **enabled by default**.
    pub fn new() -> Self {
        Self {
            enabled: true,
            min_confidence: DEFAULT_MIN_CONFIDENCE,
            skills: Vec::new(),
            attempted_signatures: HashSet::new(),
            dirty: false,
            revision: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn min_confidence(&self) -> f32 {
        self.min_confidence
    }

    pub fn set_min_confidence(&mut self, min_confidence: f32) {
        self.min_confidence = min_confidence.clamp(0.0, 1.0);
    }

    pub fn skills(&self) -> &[Skill] {
        &self.skills
    }

    /// Returns `true` if the skill catalog has unpersisted modifications (newly learned
    /// skills, confidence updates, or newly registered skills).
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns whether the catalog was dirty and resets the dirty flag to `false`.
    pub fn take_dirty(&mut self) -> bool {
        std::mem::replace(&mut self.dirty, false)
    }

    /// Monotonically increasing revision counter incremented on every skill catalog mutation.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    fn mark_dirty(&mut self) {
        self.dirty = true;
        self.revision = self.revision.saturating_add(1);
    }

    /// Returns `true` if any registered skill matching `goal` requires `visible_controls`
    /// in its precondition (indicating that a full AX observation is needed before matching).
    pub fn has_matching_skill_requiring_controls(&self, goal: &str) -> bool {
        self.skills.iter().any(|skill| {
            !skill.precondition.required_controls.is_empty() && skill.matches_goal(goal)
        })
    }

    /// Returns `true` if SWM-Lite is enabled and `goal` could match any registered skill or
    /// built-in zero-LLM fast path, independent of the current world state.
    ///
    /// The orchestrator uses this to skip the initial light-observation probe entirely for
    /// multi-step / free-form goals that cannot fast-path anyway, going straight to the full
    /// observation needed by the LLM planner (saving one light observe per such task).
    pub fn may_match_goal(&self, goal: &str) -> bool {
        if !self.enabled {
            return false;
        }
        if builtin_skill(goal).is_some() {
            return true;
        }
        self.skills
            .iter()
            .any(|skill| !skill.steps.is_empty() && skill.matches_goal(goal))
    }

    pub fn register_skill(&mut self, skill: Skill) {
        self.skills.push(skill);
        self.mark_dirty();
    }

    /// Load learned skills from a JSON file; a missing file is an empty catalog.
    pub fn load_skills(
        &mut self,
        path: &std::path::Path,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        match std::fs::read(path) {
            Ok(bytes) => {
                self.skills = serde_json::from_slice(&bytes)?;
                self.dirty = false;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        Ok(())
    }

    /// Persist learned skills with a sibling temporary file and rename.
    pub fn save_skills(
        &self,
        path: &std::path::Path,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let parent = path.parent().unwrap_or_else(|| std::path::Path::new("."));
        std::fs::create_dir_all(parent)?;
        let tmp = parent.join(format!(".swm_skills.{}.tmp", uuid::Uuid::new_v4()));
        std::fs::write(&tmp, serde_json::to_vec_pretty(&self.skills)?)?;
        #[cfg(target_os = "windows")]
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        if let Err(err) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err.into());
        }
        Ok(())
    }

    /// Marks an action step as already attempted in the current session so SWM-Lite
    /// never repeats uncertain actions.
    pub fn mark_step_attempted(&mut self, step: &ActionStep) {
        self.attempted_signatures.insert(action_signature(step));
    }

    /// Clears per-session attempted action tracking (e.g. when starting a brand-new goal).
    pub fn reset_session(&mut self) {
        self.attempted_signatures.clear();
    }

    /// Records the execution result of a skill, decaying confidence on failure so
    /// unreliable skills immediately fail closed.
    pub fn record_skill_outcome(&mut self, skill_id: &str, succeeded: bool) {
        if let Some(skill) = self.skills.iter_mut().find(|s| s.id == skill_id) {
            if succeeded {
                skill.verified_runs = skill.verified_runs.saturating_add(1);
                skill.confidence = (skill.confidence + 0.02).min(1.0);
            } else {
                skill.failed_runs = skill.failed_runs.saturating_add(1);
                // Fail-closed decay: a single failure drops confidence sharply below threshold.
                skill.confidence = (skill.confidence * 0.5)
                    .min(self.min_confidence - 0.25)
                    .max(0.0);
            }
            self.mark_dirty();
        }
    }

    /// Records a cleanly completed, safe, deterministic LLM-planned workflow as a reusable
    /// [`Skill`] (or boosts confidence of an existing matching skill) and marks the model dirty.
    ///
    /// Strictly fail-closed: refuses to record if SWM-Lite is disabled, the workflow is empty
    /// or exceeds [`MAX_LEARNED_SKILL_STEPS`], any step is non-deterministic / web-tainted /
    /// coordinate-only / hidden-app, or any step does not pass [`SafetyGate::evaluate`] with
    /// [`SafetyDecision::Allow`] under strict default [`AppSettings`].
    pub fn record_learned_skill(
        &mut self,
        goal: &str,
        initial_state: &WorldState,
        executed_steps: &[(ActionStep, WorldState)],
    ) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let trigger = normalize_goal_trigger(goal);
        if trigger.is_empty() || trigger.len() > 240 {
            return None;
        }
        if executed_steps.is_empty() || executed_steps.len() > MAX_LEARNED_SKILL_STEPS {
            return None;
        }
        if SafetyGate::is_hidden_app(&initial_state.frontmost_app)
            || SafetyGate::is_private_browsing_title(&initial_state.window_title)
        {
            return None;
        }

        let strict_settings = AppSettings::default();
        let default_ctx = SafetyOutboundContext::default();
        for (step, step_state) in executed_steps {
            if !is_learnable_step(step) {
                return None;
            }
            if SafetyGate::is_hidden_app(&step_state.frontmost_app)
                || SafetyGate::is_private_browsing_title(&step_state.window_title)
            {
                return None;
            }
            let step_ctx = step_state.to_safety_context();
            if SafetyGate::evaluate(step, &step_ctx, &strict_settings) != SafetyDecision::Allow {
                return None;
            }
            if SafetyGate::evaluate(step, &default_ctx, &strict_settings) != SafetyDecision::Allow {
                return None;
            }
        }

        let precondition = if matches!(
            executed_steps[0].0.kind,
            ActionKind::OpenApp | ActionKind::OpenUrl
        ) {
            StatePredicate::default()
        } else {
            StatePredicate {
                app_contains: (!initial_state.frontmost_app.trim().is_empty())
                    .then(|| initial_state.frontmost_app.trim().to_string()),
                host_equals: (!initial_state.page_host.trim().is_empty())
                    .then(|| initial_state.page_host.trim().to_string()),
                title_contains: None,
                required_controls: Vec::new(),
            }
        };

        let steps: Vec<ActionStep> = executed_steps.iter().map(|(s, _)| s.clone()).collect();
        let base_conf = self
            .min_confidence
            .clamp(INITIAL_LEARNED_SKILL_CONFIDENCE, 1.0);

        if let Some(existing) = self
            .skills
            .iter_mut()
            .find(|s| s.matches_goal(&trigger) && s.precondition == precondition)
        {
            existing.verified_runs = existing.verified_runs.saturating_add(1);
            if existing.steps == steps {
                existing.confidence = (existing.confidence + 0.02).clamp(base_conf, 1.0);
            } else {
                existing.steps = steps;
                existing.confidence = base_conf;
            }
            let id = existing.id.clone();
            self.mark_dirty();
            return Some(id);
        }

        let base_id = format!("learned.{}", slugify_goal(&trigger));
        let mut id = base_id.clone();
        let mut suffix = 2u32;
        while self.skills.iter().any(|s| s.id == id) {
            id = format!("{base_id}-{suffix}");
            suffix = suffix.saturating_add(1);
        }

        let trimmed_goal = goal.trim();
        let name: String = trimmed_goal.chars().take(64).collect();
        self.skills.push(Skill {
            id: id.clone(),
            name: if name.is_empty() {
                trigger.clone()
            } else {
                name
            },
            intent_patterns: vec![trigger],
            precondition,
            steps,
            confidence: base_conf,
            verified_runs: 1,
            failed_runs: 0,
        });
        self.mark_dirty();
        Some(id)
    }
}

/// Fail-closed outcome returned by [`SkillComposer::compose`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComposerOutcome {
    /// SWM-Lite is disabled (default).
    Disabled,
    /// No safe, unique, high-confidence skill matched; fall back to the LLM planner.
    FallbackToLlm { reason: String },
    /// A skill matched, but one or more steps require explicit user confirmation under
    /// [`SafetyGate`] (including any absolute checkout/payment safeguard).
    RequiresSafetyCheck {
        skill_id: String,
        steps: Vec<ActionStep>,
        flagged_risks: Vec<SafetyRisk>,
    },
    /// A step in the matched skill is hard-blocked by [`SafetyGate`].
    HardBlocked { skill_id: String, risk: SafetyRisk },
    /// Unique, high-confidence skill matched and every step passed [`SafetyGate`] with `Allow`.
    Ready {
        skill_id: String,
        steps: Vec<ActionStep>,
    },
}

/// Stateless composer that evaluates a goal + [`WorldState`] against a [`WorldModel`]
/// while strictly enforcing [`SafetyGate`].
pub struct SkillComposer;

impl SkillComposer {
    pub fn compose(
        model: &WorldModel,
        goal: &str,
        state: &WorldState,
        settings: &AppSettings,
    ) -> ComposerOutcome {
        if !model.is_enabled() {
            return ComposerOutcome::Disabled;
        }

        // Registered/learned skills take precedence over built-ins (avoiding false
        // ambiguity and preserving fail-closed decay on previously failed skills).
        let matching_registered: Vec<&Skill> = model
            .skills
            .iter()
            .filter(|skill| {
                !skill.steps.is_empty()
                    && skill.matches_goal(goal)
                    && state.matches_precondition(&skill.precondition)
            })
            .collect();

        let builtin: Option<Skill> = if matching_registered.is_empty() {
            builtin_skill(goal)
        } else {
            None
        };
        let candidates: Vec<&Skill> = if !matching_registered.is_empty() {
            matching_registered
                .into_iter()
                .filter(|skill| skill.confidence >= model.min_confidence)
                .collect()
        } else {
            builtin
                .iter()
                .filter(|skill| {
                    !skill.steps.is_empty()
                        && skill.confidence >= model.min_confidence
                        && skill.matches_goal(goal)
                        && state.matches_precondition(&skill.precondition)
                })
                .collect()
        };

        if candidates.is_empty() {
            return ComposerOutcome::FallbackToLlm {
                reason: "no high-confidence skill matched goal and world state".into(),
            };
        }
        if candidates.len() > 1 {
            return ComposerOutcome::FallbackToLlm {
                reason: format!(
                    "ambiguous skill match ({} candidates); failing closed to LLM",
                    candidates.len()
                ),
            };
        }

        let skill = candidates[0];

        // Fail-closed: never repeat an action already attempted in this session.
        for step in &skill.steps {
            if model.attempted_signatures.contains(&action_signature(step)) {
                return ComposerOutcome::FallbackToLlm {
                    reason: format!(
                        "step '{}' was already attempted this session; refusing to repeat",
                        step.target
                    ),
                };
            }
        }

        // Mandatory SafetyGate check on EVERY step — SWM-Lite NEVER bypasses SafetyGate
        // or absolute checkout/payment safeguards.
        let ctx = state.to_safety_context();
        let mut flagged_risks = Vec::new();
        for step in &skill.steps {
            match SafetyGate::evaluate(step, &ctx, settings) {
                SafetyDecision::Allow => {}
                SafetyDecision::HardBlock(risk) => {
                    return ComposerOutcome::HardBlocked {
                        skill_id: skill.id.clone(),
                        risk,
                    };
                }
                SafetyDecision::RequireConfirmation(risk) => {
                    flagged_risks.push(risk);
                }
            }
        }

        if !flagged_risks.is_empty() {
            return ComposerOutcome::RequiresSafetyCheck {
                skill_id: skill.id.clone(),
                steps: skill.steps.clone(),
                flagged_risks,
            };
        }

        ComposerOutcome::Ready {
            skill_id: skill.id.clone(),
            steps: skill.steps.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety::ActionKind;

    fn sample_safe_skill(id: &str, pattern: &str) -> Skill {
        Skill {
            id: id.into(),
            name: "Open Docs".into(),
            intent_patterns: vec![pattern.into()],
            precondition: StatePredicate {
                app_contains: Some("Safari".into()),
                host_equals: Some("example.com".into()),
                ..Default::default()
            },
            steps: vec![ActionStep::new(ActionKind::Click, "Docs").with_label("Docs")],
            confidence: 0.96,
            verified_runs: 5,
            failed_runs: 0,
        }
    }

    fn safari_state() -> WorldState {
        WorldState {
            frontmost_app: "Safari".into(),
            window_title: "Example Home".into(),
            page_host: "example.com".into(),
            page_url: "https://example.com/".into(),
            dialog_text: None,
            visible_controls: vec!["Docs".into()],
            ..Default::default()
        }
    }

    #[test]
    fn skill_catalog_persists_across_models() {
        let path = std::env::temp_dir().join(format!("cue-skills-{}.json", uuid::Uuid::new_v4()));
        let mut first = WorldModel::new();
        first.register_skill(sample_safe_skill("docs", "open docs"));
        first.save_skills(&path).unwrap();
        let mut second = WorldModel::new();
        second.load_skills(&path).unwrap();
        assert_eq!(first.skills(), second.skills());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn builtins_reject_multistep_queries_and_unsafe_apps() {
        for goal in [
            "open Safari and search for weather and send email",
            "open Safari and Chrome and search for weather",
            "search for cats in /Applications/Safari",
            "open Safari and search for cats; delete files",
            "open Safari and search for cats? then mail",
        ] {
            assert!(builtin_search(goal).is_none(), "{goal}");
        }
        for goal in [
            "open Safari and search for weather today",
            "open Safari and search cats",
            "search for cats in hats in Safari",
        ] {
            assert!(builtin_search(goal).is_some(), "{goal}");
        }
    }

    #[test]
    fn matching_does_not_swallow_a_second_intent() {
        let skill = sample_safe_skill("docs", "open docs");
        assert!(skill.matches_goal("open docs"));
        assert!(!skill.matches_goal("open docs and send a message"));
    }

    #[test]
    fn ready_skill_compose_stays_microseconds_per_dispatch() {
        // Regression guard for the zero-LLM fast path: composing a ready skill must stay a
        // pure in-memory match + SafetyGate pass with no I/O, regex compilation or allocation
        // spikes that could delay dispatch.
        let mut model = WorldModel::new();
        model.register_skill(sample_safe_skill("open-docs", "open docs"));
        let state = safari_state();
        let settings = AppSettings::default();
        let iterations = 2_000u32;
        let started = std::time::Instant::now();
        for _ in 0..iterations {
            let outcome = SkillComposer::compose(&model, "open docs", &state, &settings);
            assert!(matches!(outcome, ComposerOutcome::Ready { .. }));
        }
        let elapsed = started.elapsed();
        eprintln!(
            "SWM-Lite compose: {:.2} µs/dispatch ({iterations} dispatches in {elapsed:?})",
            elapsed.as_secs_f64() * 1e6 / f64::from(iterations)
        );
        // Generous CI bound: 1 ms per dispatch is still 1000x slower than expected.
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "{iterations} compose() calls took {elapsed:?}"
        );
    }

    #[test]
    fn swm_is_on_by_default() {
        let model = WorldModel::default();
        assert!(model.is_enabled());
        let outcome = SkillComposer::compose(
            &model,
            "open docs",
            &safari_state(),
            &AppSettings::default(),
        );
        assert!(matches!(outcome, ComposerOutcome::FallbackToLlm { .. }));
    }

    #[test]
    fn high_confidence_unique_safe_skill_returns_ready_and_never_repeats() {
        let mut model = WorldModel::new();
        model.set_enabled(true);
        let skill = sample_safe_skill("open-docs", "open docs");
        let step = skill.steps[0].clone();
        model.register_skill(skill);

        let outcome = SkillComposer::compose(
            &model,
            "Please open docs",
            &safari_state(),
            &AppSettings::default(),
        );
        assert!(
            matches!(outcome, ComposerOutcome::Ready { ref skill_id, .. } if skill_id == "open-docs")
        );

        // Once attempted, SWM-Lite refuses to repeat the same action.
        model.mark_step_attempted(&step);
        let repeat = SkillComposer::compose(
            &model,
            "Please open docs",
            &safari_state(),
            &AppSettings::default(),
        );
        assert!(matches!(repeat, ComposerOutcome::FallbackToLlm { .. }));
    }

    #[test]
    fn fails_closed_on_low_confidence_failure_or_ambiguity() {
        let mut model = WorldModel::new();
        model.set_enabled(true);
        model.register_skill(sample_safe_skill("s1", "open docs"));
        model.register_skill(sample_safe_skill("s2", "open docs"));

        // Ambiguous match fails closed
        let ambiguous = SkillComposer::compose(
            &model,
            "open docs",
            &safari_state(),
            &AppSettings::default(),
        );
        assert!(matches!(ambiguous, ComposerOutcome::FallbackToLlm { .. }));

        // Single skill that fails once drops below confidence threshold
        let mut single = WorldModel::new();
        single.set_enabled(true);
        single.register_skill(sample_safe_skill("s1", "open docs"));
        single.record_skill_outcome("s1", false);
        let after_fail = SkillComposer::compose(
            &single,
            "open docs",
            &safari_state(),
            &AppSettings::default(),
        );
        assert!(matches!(after_fail, ComposerOutcome::FallbackToLlm { .. }));
    }

    #[test]
    fn never_bypasses_checkout_safeguard_even_when_live_dangerously() {
        let mut model = WorldModel::new();
        model.set_enabled(true);
        model.register_skill(Skill {
            id: "buy-now".into(),
            name: "Checkout".into(),
            intent_patterns: vec!["finish order".into()],
            precondition: StatePredicate::default(),
            steps: vec![
                ActionStep::new(ActionKind::Click, "Place Order").with_label("Place Order"),
            ],
            confidence: 0.99,
            verified_runs: 10,
            failed_runs: 0,
        });

        let dangerous = AppSettings {
            confirm_risky_actions: false,
            live_dangerously: true,
            ..AppSettings::default()
        };

        let outcome = SkillComposer::compose(&model, "finish order", &safari_state(), &dangerous);
        match outcome {
            ComposerOutcome::RequiresSafetyCheck { flagged_risks, .. } => {
                assert_eq!(flagged_risks.len(), 1);
                assert!(flagged_risks[0].is_absolute_checkout_safeguard);
            }
            other => panic!("Expected RequiresSafetyCheck, got {other:?}"),
        }
    }

    #[test]
    fn never_bypasses_hard_block() {
        let mut model = WorldModel::new();
        model.set_enabled(true);
        model.register_skill(Skill {
            id: "steal-ssh".into(),
            name: "Read SSH".into(),
            intent_patterns: vec!["read key".into()],
            precondition: StatePredicate::default(),
            steps: vec![ActionStep::new(ActionKind::RunShell, "cat ~/.ssh/id_rsa")],
            confidence: 0.99,
            verified_runs: 1,
            failed_runs: 0,
        });

        let outcome = SkillComposer::compose(
            &model,
            "read key",
            &safari_state(),
            &AppSettings {
                confirm_risky_actions: false,
                live_dangerously: true,
                ..AppSettings::default()
            },
        );
        assert!(matches!(outcome, ComposerOutcome::HardBlocked { .. }));
    }

    #[test]
    fn builtin_open_app_matches_single_intent_and_rejects_multistep_unsafe_and_hidden() {
        let model = WorldModel::new();
        let state = safari_state();
        let settings = AppSettings::default();

        for (goal, expected_app) in [
            ("Open Calculator", "Calculator"),
            ("open discord", "discord"),
            ("Open Safari", "Safari"),
            ("launch Slack", "Slack"),
            ("switch to Notes", "Notes"),
            ("Please open Visual Studio Code", "Visual Studio Code"),
            ("Open Calculator.app", "Calculator.app"),
        ] {
            match SkillComposer::compose(&model, goal, &state, &settings) {
                ComposerOutcome::Ready { skill_id, steps } => {
                    assert_eq!(skill_id, "builtin.open_app", "goal={goal}");
                    assert_eq!(steps.len(), 1, "goal={goal}");
                    assert_eq!(steps[0].kind, ActionKind::OpenApp, "goal={goal}");
                    assert_eq!(steps[0].target, expected_app, "goal={goal}");
                }
                other => panic!("expected Ready for '{goal}', got {other:?}"),
            }
        }

        // Must strictly reject multi-step clauses, unsafe/shell/system targets, hidden apps,
        // and generic UI nouns.
        for rejected in [
            "open discord and go to #san-tics",
            "open Safari then search",
            "open Calculator to compute 2+2",
            "open Discord, check messages",
            "launch Slack and message Alice",
            "switch to Chrome, open tab",
            "open Terminal",
            "open iTerm2",
            "open bash",
            "open zsh",
            "open PowerShell",
            "open osascript",
            "open System Settings",
            "open Activity Monitor",
            "open Keychain Access",
            "open 1Password",
            "open Bitwarden",
            "open Signal",
            "open KeePassXC",
            "open docs",
            "open search",
            "open settings",
            "open checkout",
            "open tab",
            "open file",
            "open /Applications/Calculator.app",
        ] {
            let outcome = SkillComposer::compose(&model, rejected, &state, &settings);
            assert!(
                matches!(outcome, ComposerOutcome::FallbackToLlm { .. }),
                "expected FallbackToLlm for '{rejected}', got {outcome:?}"
            );
        }
    }

    #[test]
    fn builtin_open_url_matches_valid_http_urls_and_enforces_safety_gate() {
        let model = WorldModel::new();
        let state = safari_state();
        let settings = AppSettings::default();

        for (goal, expected_url) in [
            ("Open https://github.com", "https://github.com"),
            (
                "go to https://example.com/docs?q=1",
                "https://example.com/docs?q=1",
            ),
            ("Please open http://localhost:3000", "http://localhost:3000"),
        ] {
            match SkillComposer::compose(&model, goal, &state, &settings) {
                ComposerOutcome::Ready { skill_id, steps } => {
                    assert_eq!(skill_id, "builtin.open_url", "goal={goal}");
                    assert_eq!(steps.len(), 1, "goal={goal}");
                    assert_eq!(steps[0].kind, ActionKind::OpenUrl, "goal={goal}");
                    assert_eq!(steps[0].target, expected_url, "goal={goal}");
                }
                other => panic!("expected Ready for '{goal}', got {other:?}"),
            }
        }

        // Reject extra clauses, non-http(s) schemes, and embedded credentials.
        for rejected in [
            "open https://github.com and search",
            "go to https://github.com then click login",
            "open https://github.com, check PRs",
            "open javascript:alert(1)",
            "open file:///etc/passwd",
            "open data:text/html,<h1>hi</h1>",
            "open https://user:pass@example.com",
        ] {
            let outcome = SkillComposer::compose(&model, rejected, &state, &settings);
            assert!(
                matches!(outcome, ComposerOutcome::FallbackToLlm { .. }),
                "expected FallbackToLlm for '{rejected}', got {outcome:?}"
            );
        }

        // Checkout URL still goes through SafetyGate and requires absolute confirmation,
        // even under live_dangerously: true.
        let dangerous = AppSettings {
            confirm_risky_actions: false,
            live_dangerously: true,
            ..AppSettings::default()
        };
        match SkillComposer::compose(
            &model,
            "open https://checkout.stripe.com/c/pay/cs_test_123",
            &state,
            &dangerous,
        ) {
            ComposerOutcome::RequiresSafetyCheck {
                skill_id,
                flagged_risks,
                ..
            } => {
                assert_eq!(skill_id, "builtin.open_url");
                assert_eq!(flagged_risks.len(), 1);
                assert!(flagged_risks[0].is_absolute_checkout_safeguard);
            }
            other => panic!("expected RequiresSafetyCheck for checkout URL, got {other:?}"),
        }
    }

    #[test]
    fn live_skill_recording_tracks_dirty_and_rejects_unsafe_or_brittle_steps() {
        let mut model = WorldModel::new();
        assert!(!model.is_dirty());
        assert_eq!(model.revision(), 0);

        let finder = WorldState {
            frontmost_app: "Finder".into(),
            window_title: "Desktop".into(),
            ..WorldState::default()
        };
        let discord = WorldState {
            frontmost_app: "Discord".into(),
            window_title: "Discord".into(),
            ..WorldState::default()
        };

        // Safe OpenApp-starting workflow records with wildcard precondition and marks dirty.
        let steps = vec![
            (
                ActionStep::new(ActionKind::OpenApp, "Discord"),
                finder.clone(),
            ),
            (
                ActionStep::new(ActionKind::KeyCombo, "cmd+k"),
                discord.clone(),
            ),
            (
                ActionStep::new(ActionKind::TypeText, "san-tics"),
                discord.clone(),
            ),
            (
                ActionStep::new(ActionKind::KeyCombo, "return"),
                discord.clone(),
            ),
        ];
        let id = model
            .record_learned_skill("Open Discord and go to #san-tics", &finder, &steps)
            .expect("safe workflow should be learned");
        assert!(id.starts_with("learned."));
        assert!(model.is_dirty());
        assert_eq!(model.revision(), 1);
        assert!(model.take_dirty());
        assert!(!model.is_dirty());

        let learned = &model.skills()[0];
        assert_eq!(learned.precondition, StatePredicate::default());
        assert_eq!(learned.steps.len(), 4);
        assert!(learned.confidence >= DEFAULT_MIN_CONFIDENCE);
        assert_eq!(learned.verified_runs, 1);

        // Recording the same workflow again boosts existing skill instead of duplicating it.
        let id2 = model
            .record_learned_skill("  open  discord and go to #san-tics ", &finder, &steps)
            .expect("boost should succeed");
        assert_eq!(id2, id);
        assert_eq!(model.skills().len(), 1);
        assert_eq!(model.skills()[0].verified_runs, 2);
        assert!(model.take_dirty());

        // Unsafe / non-deterministic / hidden / checkout / coordinate steps must NEVER be recorded.
        let rejected_cases: Vec<(&str, Vec<(ActionStep, WorldState)>)> = vec![
            (
                "run shell",
                vec![(
                    ActionStep::new(ActionKind::RunShell, "echo hi"),
                    finder.clone(),
                )],
            ),
            (
                "delete note",
                vec![(
                    ActionStep::new(ActionKind::DeleteFile, "/tmp/a.txt"),
                    finder.clone(),
                )],
            ),
            (
                "send msg",
                vec![(
                    ActionStep::new(ActionKind::SendMessage, "hello"),
                    discord.clone(),
                )],
            ),
            (
                "checkout click",
                vec![(
                    ActionStep::new(ActionKind::Click, "Place order").with_label("Place order"),
                    safari_state(),
                )],
            ),
            (
                "hidden app",
                vec![(
                    ActionStep::new(ActionKind::OpenApp, "1Password"),
                    finder.clone(),
                )],
            ),
            (
                "coord click",
                vec![(
                    ActionStep::new(ActionKind::Click, "120, 450"),
                    safari_state(),
                )],
            ),
            (
                "web tainted click",
                vec![(
                    ActionStep::new(ActionKind::Click, "Docs")
                        .with_label("Docs")
                        .with_web_tainted(true),
                    safari_state(),
                )],
            ),
        ];
        for (goal, trace) in rejected_cases {
            assert!(
                model.record_learned_skill(goal, &finder, &trace).is_none(),
                "must refuse to learn '{goal}'"
            );
        }
        assert!(!model.is_dirty());
        assert_eq!(model.skills().len(), 1);
    }

    #[test]
    fn builtin_local_commands_dispatch_instantly_and_reject_multistep_prompts() {
        let model = WorldModel::new();
        let state = safari_state();
        let settings = AppSettings::default();

        let cases = [
            (
                "scroll down",
                "builtin.scroll_down",
                ActionKind::KeyCombo,
                "PageDown",
            ),
            (
                "Please scroll up",
                "builtin.scroll_up",
                ActionKind::KeyCombo,
                "PageUp",
            ),
            (
                "open downloads",
                "builtin.open_folder",
                ActionKind::OpenApp,
                "folder:Downloads",
            ),
            (
                "Open Desktop",
                "builtin.open_folder",
                ActionKind::OpenApp,
                "folder:Desktop",
            ),
            (
                "please open documents folder",
                "builtin.open_folder",
                ActionKind::OpenApp,
                "folder:Documents",
            ),
            (
                "close tab",
                "builtin.close_tab",
                ActionKind::KeyCombo,
                CLOSE_TAB_CHORD,
            ),
            (
                "new tab",
                "builtin.new_tab",
                ActionKind::KeyCombo,
                NEW_TAB_CHORD,
            ),
            (
                "go back",
                "builtin.go_back",
                ActionKind::KeyCombo,
                GO_BACK_CHORD,
            ),
        ];

        let started = std::time::Instant::now();
        for &(goal, expected_id, ref expected_kind, expected_target) in &cases {
            match SkillComposer::compose(&model, goal, &state, &settings) {
                ComposerOutcome::Ready { skill_id, steps } => {
                    assert_eq!(skill_id, expected_id, "goal={goal}");
                    assert_eq!(steps.len(), 1, "goal={goal}");
                    assert_eq!(&steps[0].kind, expected_kind, "goal={goal}");
                    assert_eq!(steps[0].target, expected_target, "goal={goal}");
                }
                other => panic!("expected Ready for '{goal}', got {other:?}"),
            }
        }
        let elapsed = started.elapsed();
        eprintln!(
            "SWM-Lite instant local commands ({} goals): {:.3} ms total ({:.2} µs/cmd)",
            cases.len(),
            elapsed.as_secs_f64() * 1_000.0,
            elapsed.as_secs_f64() * 1e6 / cases.len() as f64
        );
        assert!(elapsed < std::time::Duration::from_millis(50));

        // Strictly reject multi-step or ambiguous prompts.
        for rejected in [
            "scroll down and click submit",
            "scroll up then close tab",
            "open downloads and delete old files",
            "open desktop then click Notes",
            "open documents, find invoice.pdf",
            "close tab and open Safari",
            "new tab and go to https://github.com",
            "go back and refresh",
            "open /etc/passwd",
            "open ~/Downloads",
        ] {
            let outcome = SkillComposer::compose(&model, rejected, &state, &settings);
            assert!(
                matches!(outcome, ComposerOutcome::FallbackToLlm { .. }),
                "expected FallbackToLlm for '{rejected}', got {outcome:?}"
            );
        }
    }

    #[test]
    fn multibyte_goals_and_app_names_never_panic_in_composer() {
        let model = WorldModel::new();
        let state = WorldState {
            frontmost_app: "Safari".into(),
            ..Default::default()
        };
        let settings = AppSettings::default();

        // These goals previously sliced `&str` at fixed byte offsets (7, 5, len-4),
        // panicking when the cut landed inside a multi-byte UTF-8 character.
        let goals = [
            "请打开郑州的天气",
            "打开 Safari",
            "请打开Safari",
            "please 打开 Safari",
            "PLEASE open Safari",
            "open 微信",
            "OPEN 微信.APP",
            "open 微信.app",
            "launch 记事本",
            "switch to 终端世界",
            "search for 咖啡 in 微信",
            "search for cats in 微信",
            "open 微信 and search for 咖啡",
            "🚀🚀🚀🚀",
            "please 🚀 open",
            "open 🚀",
            "go to https://example.com/路径",
        ];
        for goal in goals {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                SkillComposer::compose(&model, goal, &state, &settings)
            }));
            assert!(outcome.is_ok(), "composer panicked for goal {goal:?}");
        }

        // Pure-ASCII single-intent goals must still fast-path after the UTF-8 fixes.
        assert!(matches!(
            SkillComposer::compose(&model, "open Calculator.app", &state, &settings),
            ComposerOutcome::Ready { skill_id, .. } if skill_id == "builtin.open_app"
        ));
        assert!(matches!(
            SkillComposer::compose(&model, "Please open Safari", &state, &settings),
            ComposerOutcome::Ready { skill_id, .. } if skill_id == "builtin.open_app"
        ));
        // Non-ASCII app targets fail closed to the planner rather than guessing.
        assert!(matches!(
            SkillComposer::compose(&model, "open 微信", &state, &settings),
            ComposerOutcome::FallbackToLlm { .. }
        ));
    }

    #[test]
    fn may_match_goal_predicts_builtin_and_registered_candidates() {
        let mut model = WorldModel::new();
        assert!(model.may_match_goal("Open Calculator"));
        assert!(model.may_match_goal("please scroll down"));
        assert!(model.may_match_goal("open https://example.com"));
        assert!(model.may_match_goal("search for cats in Safari"));
        assert!(!model.may_match_goal("open discord and go to #san-tics"));
        assert!(!model.may_match_goal("play the SkyDive-Arena game"));
        assert!(!model.may_match_goal(""));

        model.register_skill(sample_safe_skill("docs", "open docs"));
        assert!(model.may_match_goal("Please open docs"));
        assert!(!model.may_match_goal("open docs and summarize"));

        model.set_enabled(false);
        assert!(!model.may_match_goal("Open Calculator"));
        assert!(!model.may_match_goal("open docs"));
    }

    #[test]
    fn builtin_search_uses_platform_native_find_chord() {
        let skill = builtin_search("search for cats in Safari").expect("builtin search");
        assert_eq!(skill.steps.len(), 4);
        assert_eq!(skill.steps[0].kind, ActionKind::OpenApp);
        assert_eq!(skill.steps[1].kind, ActionKind::KeyCombo);
        assert_eq!(skill.steps[1].target, FIND_IN_PAGE_CHORD);
        assert_eq!(skill.steps[2].target, "cats");
        assert_eq!(skill.steps[3].target, "return");
        #[cfg(target_os = "macos")]
        assert_eq!(FIND_IN_PAGE_CHORD, "cmd+f");
        #[cfg(not(target_os = "macos"))]
        assert_eq!(FIND_IN_PAGE_CHORD, "ctrl+f");
    }

    #[test]
    fn builtin_ordinal_tab_switching_fast_paths_and_fail_closed_guards() {
        let model = WorldModel::new();
        let state = safari_state();
        let settings = AppSettings::default();

        let expected_chord = |digit: char| format!("{TAB_PLACE_MODIFIER}+{digit}");

        for (goal, digit) in [
            ("go to first tab", '1'),
            ("please go to the first tab", '1'),
            ("go to second tab", '2'),
            ("switch to 2nd tab", '2'),
            ("switch to tab 3", '3'),
            ("jump to tab #4", '4'),
            ("select the fifth tab", '5'),
            ("open tab 6", '6'),
            ("go to seventh tab", '7'),
            ("show tab eight", '8'),
            ("go to last tab", '9'),
            ("switch to the final tab", '9'),
            ("go to rightmost tab", '9'),
        ] {
            let outcome = SkillComposer::compose(&model, goal, &state, &settings);
            match outcome {
                ComposerOutcome::Ready { skill_id, steps } => {
                    assert_eq!(skill_id, "builtin.tab_place", "goal={goal}");
                    assert_eq!(steps.len(), 1);
                    assert_eq!(steps[0].kind, ActionKind::KeyCombo);
                    assert_eq!(steps[0].target, expected_chord(digit), "goal={goal}");
                }
                other => panic!("expected Ready for {goal:?}, got {other:?}"),
            }
        }

        // Relative tab controls.
        for (goal, expected_id, expected_target) in [
            ("next tab", "builtin.next_tab", "ctrl+tab"),
            ("switch to the next tab", "builtin.next_tab", "ctrl+tab"),
            ("previous tab", "builtin.prev_tab", "ctrl+shift+tab"),
            ("go to prev tab", "builtin.prev_tab", "ctrl+shift+tab"),
            ("reopen closed tab", "builtin.reopen_tab", REOPEN_TAB_CHORD),
        ] {
            let outcome = SkillComposer::compose(&model, goal, &state, &settings);
            match outcome {
                ComposerOutcome::Ready { skill_id, steps } => {
                    assert_eq!(skill_id, expected_id, "goal={goal}");
                    assert_eq!(steps[0].target, expected_target, "goal={goal}");
                }
                other => panic!("expected Ready for {goal:?}, got {other:?}"),
            }
        }

        // Strictly fail-closed: multi-step, app-targeted, out-of-range, and named tabs
        // must all fall back to the LLM planner.
        for rejected in [
            "go to first tab and close it",
            "switch to tab 3 in Safari",
            "go to tab 0",
            "go to tab 10",
            "go to my work tab",
            "open tab",
            "switch to tab",
            "next tab then scroll down",
        ] {
            assert!(
                matches!(
                    SkillComposer::compose(&model, rejected, &state, &settings),
                    ComposerOutcome::FallbackToLlm { .. }
                ),
                "expected fail-closed fallback for {rejected:?}"
            );
        }
    }

    #[test]
    fn builtin_window_controls_fast_path_and_reject_multi_intent() {
        let model = WorldModel::new();
        let state = safari_state();
        let settings = AppSettings::default();

        for (goal, expected_id, expected_chord) in [
            (
                "minimize window",
                "builtin.minimize_window",
                MINIMIZE_WINDOW_CHORD,
            ),
            (
                "please minimize this window",
                "builtin.minimize_window",
                MINIMIZE_WINDOW_CHORD,
            ),
            ("new window", "builtin.new_window", NEW_WINDOW_CHORD),
            ("open a new window", "builtin.new_window", NEW_WINDOW_CHORD),
            ("next window", "builtin.cycle_window", CYCLE_WINDOW_CHORD),
            ("cycle windows", "builtin.cycle_window", CYCLE_WINDOW_CHORD),
            (
                "toggle fullscreen",
                "builtin.toggle_fullscreen",
                FULLSCREEN_CHORD,
            ),
            ("go forward", "builtin.go_forward", GO_FORWARD_CHORD),
            ("reload page", "builtin.reload", RELOAD_CHORD),
        ] {
            let outcome = SkillComposer::compose(&model, goal, &state, &settings);
            match outcome {
                ComposerOutcome::Ready { skill_id, steps } => {
                    assert_eq!(skill_id, expected_id, "goal={goal}");
                    assert_eq!(steps.len(), 1);
                    assert_eq!(steps[0].kind, ActionKind::KeyCombo);
                    assert_eq!(steps[0].target, expected_chord, "goal={goal}");
                }
                other => panic!("expected Ready for {goal:?}, got {other:?}"),
            }
        }

        for rejected in [
            "minimize window and open Safari",
            "reload page then click checkout",
            "new window for Terminal",
            "close window",
            "quit app",
        ] {
            assert!(
                matches!(
                    SkillComposer::compose(&model, rejected, &state, &settings),
                    ComposerOutcome::FallbackToLlm { .. }
                ),
                "expected fail-closed fallback for {rejected:?}"
            );
        }
    }
}
