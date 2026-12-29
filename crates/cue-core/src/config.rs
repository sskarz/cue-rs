//! Persistent JSON settings store (`ConfigStore`) with atomic file writes.
//!
//! Reads and writes [`AppSettings`] to the platform configuration directory
//! (macOS `~/Library/Application Support/Aere Cue/settings.json`,
//! Linux `$XDG_CONFIG_HOME/aere-cue/settings.json` or `~/.config/aere-cue/settings.json`,
//! Windows `%APPDATA%\Aere Cue\settings.json`).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::warn;
use uuid::Uuid;

use crate::state::AppSettings;

/// Errors returned by [`ConfigStore`].
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("I/O error accessing settings store: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to serialize or deserialize settings JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("could not determine platform configuration directory")]
    MissingConfigDir,
}

/// Shell startup files checked on macOS and Linux when a variable is not present
/// in the process environment (e.g. a `.app` bundle launched via Finder/LaunchServices).
#[cfg(unix)]
const UNIX_SHELL_ENV_FILES: &[&str] = &[
    ".zshenv",
    ".zprofile",
    ".zshrc",
    ".bash_profile",
    ".profile",
];

/// Maximum time to wait for a fallback shell/registry lookup before giving up.
const ENV_LOOKUP_TIMEOUT: Duration = Duration::from_millis(1500);

/// Process-wide cache of variables parsed from shell startup files (Unix) or
/// queried from fallback lookups so repeated checks never re-read disk or spawn shells.
static SHELL_FILE_ENV_CACHE: OnceLock<Mutex<Option<HashMap<String, String>>>> = OnceLock::new();
static FALLBACK_ENV_CACHE: OnceLock<Mutex<HashMap<String, Option<String>>>> = OnceLock::new();

fn shell_file_cache() -> &'static Mutex<Option<HashMap<String, String>>> {
    SHELL_FILE_ENV_CACHE.get_or_init(|| Mutex::new(None))
}

fn fallback_env_cache() -> &'static Mutex<HashMap<String, Option<String>>> {
    FALLBACK_ENV_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Clears the in-process environment lookup caches.
///
/// Useful after updating shell files or in tests that need a fresh lookup.
pub fn clear_env_var_cache() {
    if let Ok(mut guard) = shell_file_cache().lock() {
        *guard = None;
    }
    if let Ok(mut guard) = fallback_env_cache().lock() {
        guard.clear();
    }
}

/// Returns `true` when `name` is a valid POSIX environment variable identifier
/// (`[A-Za-z_][A-Za-z0-9_]*`). Rejecting anything else guarantees shell safety.
fn is_valid_env_var_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Strips a trailing `# comment` from an unquoted shell value (only when `#` starts
/// the value or is preceded by whitespace, so `#` inside tokens like URLs is preserved).
fn strip_unquoted_comment(raw: &str) -> &str {
    let mut prev_ws = true;
    for (idx, ch) in raw.char_indices() {
        if ch == '#' && prev_ws {
            return &raw[..idx];
        }
        prev_ws = ch.is_whitespace();
    }
    raw
}

/// Returns `true` if a shell value appears to rely on command substitution or variable
/// expansion (e.g. `$(...)`, `` `...` ``, `$OTHER`) that only a real shell can evaluate.
fn contains_shell_expansion(raw: &str) -> bool {
    raw.contains("$(") || raw.contains('`') || raw.contains("${") || {
        let bytes = raw.as_bytes();
        bytes
            .windows(2)
            .any(|w| w[0] == b'$' && (w[1].is_ascii_alphabetic() || w[1] == b'_'))
    }
}

/// Parses a single shell assignment value (single-quoted, double-quoted, or unquoted).
/// Returns `None` if the value is empty or requires dynamic shell evaluation.
fn parse_shell_value(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Single-quoted literal: `'...'` (no escapes or variable expansion inside).
    if let Some(rest) = trimmed.strip_prefix('\'') {
        let end = rest.find('\'')?;
        let val = rest[..end].trim();
        return (!val.is_empty()).then(|| val.to_string());
    }

    // Double-quoted string: `"..."` (supports `\"`, `\\`, `\$`, `` \` ``; skips dynamic expansions).
    if let Some(rest) = trimmed.strip_prefix('"') {
        let mut out = String::with_capacity(rest.len());
        let mut chars = rest.chars().peekable();
        let mut closed = false;
        while let Some(ch) = chars.next() {
            match ch {
                '\\' => match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('$') => out.push('$'),
                    Some('`') => out.push('`'),
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => break,
                },
                '`' => return None,
                '$' => {
                    if matches!(
                        chars.peek(),
                        Some('(' | '{') | Some('a'..='z' | 'A'..='Z' | '_')
                    ) {
                        return None;
                    }
                    out.push('$');
                }
                '"' => {
                    closed = true;
                    break;
                }
                other => out.push(other),
            }
        }
        if !closed {
            return None;
        }
        let val = out.trim();
        return (!val.is_empty()).then(|| val.to_string());
    }

    // Unquoted value: strip inline comments and trailing `;`.
    let without_comment = strip_unquoted_comment(trimmed)
        .trim()
        .trim_end_matches(';')
        .trim();
    if without_comment.is_empty() || contains_shell_expansion(without_comment) {
        return None;
    }
    Some(without_comment.to_string())
}

/// Parses shell environment assignments (`export KEY="val"`, `export KEY='val'`,
/// `KEY=val`, `unset KEY`) from the contents of a shell startup file such as `~/.zshenv`.
///
/// Later assignments in the same file override earlier ones, matching shell execution order.
/// Dynamic values (e.g. `$(security ...)`) are omitted so a shell fallback can evaluate them.
pub fn parse_shell_env_content(content: &str) -> HashMap<String, String> {
    let mut vars = HashMap::new();
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if let Some(rest) = line.strip_prefix("unset")
            && rest.starts_with(char::is_whitespace)
        {
            for token in strip_unquoted_comment(rest).split_whitespace() {
                let key = token.trim_end_matches(';');
                if is_valid_env_var_name(key) {
                    vars.remove(key);
                }
            }
            continue;
        }

        let assignment = if let Some(rest) = line.strip_prefix("export")
            && rest.starts_with(char::is_whitespace)
        {
            rest.trim_start()
        } else if let Some(rest) = line.strip_prefix("typeset")
            && rest.starts_with(char::is_whitespace)
        {
            // Support `typeset -x KEY=val`
            let mut trimmed = rest.trim_start();
            while trimmed.starts_with('-') {
                match trimmed.split_once(char::is_whitespace) {
                    Some((_, after)) => trimmed = after.trim_start(),
                    None => {
                        trimmed = "";
                        break;
                    }
                }
            }
            trimmed
        } else {
            line
        };

        let Some((key_raw, val_raw)) = assignment.split_once('=') else {
            continue;
        };
        let key = key_raw.trim();
        if !is_valid_env_var_name(key) {
            continue;
        }
        if let Some(value) = parse_shell_value(val_raw) {
            vars.insert(key.to_string(), value);
        } else {
            // An empty or dynamic assignment supersedes any earlier static value in this file.
            vars.remove(key);
        }
    }
    vars
}

/// Resolves `name` preferring a non-empty `process_env` value over `files`.
pub fn resolve_env_var_with_files(
    name: &str,
    process_env: Option<&str>,
    files: &[PathBuf],
) -> Option<String> {
    if !is_valid_env_var_name(name) {
        return None;
    }
    if let Some(val) = process_env {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    resolve_env_var_from_files(name, files)
}

/// Resolves `name` by checking `files` in priority order (first file with a non-empty
/// assignment wins; within a single file, the last assignment wins).
pub fn resolve_env_var_from_files(name: &str, files: &[PathBuf]) -> Option<String> {
    if !is_valid_env_var_name(name) {
        return None;
    }
    for path in files {
        let Ok(content) = fs::read_to_string(path) else {
            continue;
        };
        let parsed = parse_shell_env_content(&content);
        if let Some(val) = parsed.get(name)
            && !val.trim().is_empty()
        {
            return Some(val.clone());
        }
    }
    None
}

/// Runs a subprocess with a hard timeout, killing it if it does not finish in time.
fn run_command_stdout_with_timeout(cmd: &mut Command, timeout: Duration) -> Option<String> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child = cmd.spawn().ok()?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let output = child.wait_with_output().ok()?;
                let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
                return (!text.is_empty()).then_some(text);
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

#[cfg(unix)]
fn load_unix_shell_file_env() -> HashMap<String, String> {
    let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) else {
        return HashMap::new();
    };
    let home = PathBuf::from(home);
    let mut merged = HashMap::new();
    // Parse in reverse priority order so earlier files (e.g. ~/.zshenv) take precedence.
    for filename in UNIX_SHELL_ENV_FILES.iter().rev() {
        let path = home.join(filename);
        if let Ok(content) = fs::read_to_string(&path) {
            merged.extend(parse_shell_env_content(&content));
        }
    }
    merged
}

/// Fast non-interactive `zsh -c` lookup that sources `~/.zshenv` even when launched
/// from Finder/LaunchServices with an empty environment.
#[cfg(unix)]
fn lookup_via_zsh(name: &str) -> Option<String> {
    if !is_valid_env_var_name(name) {
        return None;
    }
    let zsh_bin = if Path::new("/bin/zsh").is_file() {
        "/bin/zsh"
    } else {
        "zsh"
    };
    let mut cmd = Command::new(zsh_bin);
    cmd.args(["-c", &format!("printf %s \"${{{name}}}\"")]);
    run_command_stdout_with_timeout(&mut cmd, ENV_LOOKUP_TIMEOUT)
}

#[cfg(target_os = "windows")]
fn parse_reg_query_value(output: &str, name: &str) -> Option<String> {
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.len() <= name.len() || !trimmed[..name.len()].eq_ignore_ascii_case(name) {
            continue;
        }
        let rest = trimmed[name.len()..].trim_start();
        let Some((reg_type, value)) = rest.split_once(char::is_whitespace) else {
            continue;
        };
        if reg_type.starts_with("REG_") {
            let val = value.trim();
            if !val.is_empty() {
                return Some(val.to_string());
            }
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn lookup_via_windows_registry(name: &str) -> Option<String> {
    if !is_valid_env_var_name(name) {
        return None;
    }
    const KEYS: &[&str] = &[
        r"HKCU\Environment",
        r"HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
    ];
    for key in KEYS {
        let mut cmd = Command::new("reg");
        cmd.args(["query", key, "/v", name]);
        if let Some(stdout) = run_command_stdout_with_timeout(&mut cmd, ENV_LOOKUP_TIMEOUT)
            && let Some(val) = parse_reg_query_value(&stdout, name)
        {
            return Some(val);
        }
    }
    None
}

/// Resolves an environment variable across platforms, including when launched from a
/// GUI bundle (e.g. macOS `.app` via Finder/LaunchServices) that does not inherit `~/.zshenv`.
///
/// Resolution order:
/// 1. Process environment (`std::env::var(name)`) if set and non-empty.
/// 2. On macOS & Linux: cached parse of `~/.zshenv`, `~/.zprofile`, `~/.zshrc`,
///    `~/.bash_profile`, `~/.profile`, falling back to a bounded-timeout non-interactive
///    `zsh -c` lookup for dynamically computed exports in `~/.zshenv`.
/// 3. On Windows: User (`HKCU\Environment`) and Machine registry environment variables.
///
/// Never logs or prints the resolved value.
pub fn resolve_env_var(name: &str) -> Option<String> {
    if !is_valid_env_var_name(name) {
        return None;
    }

    // 1. Live process environment always wins when non-empty.
    if let Ok(val) = std::env::var(name) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }

    // 2. Unix: cached shell startup files, then cached `zsh -c` fallback.
    #[cfg(unix)]
    {
        if let Ok(mut guard) = shell_file_cache().lock() {
            let map = guard.get_or_insert_with(load_unix_shell_file_env);
            if let Some(val) = map.get(name)
                && !val.trim().is_empty()
            {
                return Some(val.clone());
            }
        }
        if let Ok(guard) = fallback_env_cache().lock()
            && let Some(cached) = guard.get(name)
        {
            return cached.clone();
        }
        let resolved = lookup_via_zsh(name);
        if let Ok(mut guard) = fallback_env_cache().lock() {
            guard.insert(name.to_string(), resolved.clone());
        }
        resolved
    }

    // 3. Windows: cached User/Machine registry lookup.
    #[cfg(target_os = "windows")]
    {
        if let Ok(guard) = fallback_env_cache().lock()
            && let Some(cached) = guard.get(name)
        {
            return cached.clone();
        }
        let resolved = lookup_via_windows_registry(name);
        if let Ok(mut guard) = fallback_env_cache().lock() {
            guard.insert(name.to_string(), resolved.clone());
        }
        resolved
    }

    #[cfg(not(any(unix, target_os = "windows")))]
    {
        None
    }
}

/// Resolve the environment override and the optional saved setting.
pub fn resolve_swm_lite_enabled(env_override: Option<&str>, saved_setting: Option<bool>) -> bool {
    match env_override {
        Some(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        None => saved_setting.unwrap_or(true),
    }
}

/// Backwards-compatible ACP provider preferences stored alongside [`AppSettings`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcpConfig {
    /// Enable Codex Fast mode (`service_tier="fast"` / `--enable fast_mode`) per process
    /// without modifying the user's global Codex configuration.
    #[serde(default)]
    pub codex_fast_mode: bool,
}

/// Resolve the Codex Fast mode setting from an optional environment override and saved preference.
///
/// Defaults to `false` when neither is set.
pub fn resolve_codex_fast_mode(env_override: Option<&str>, saved_setting: Option<bool>) -> bool {
    match env_override {
        Some(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on" | "fast"
        ),
        None => saved_setting.unwrap_or(false),
    }
}

/// Resolves whether Codex Fast mode is active from `CUE_CODEX_FAST_MODE` or the default `ConfigStore`.
pub fn resolve_codex_fast_mode_active() -> bool {
    let env_val = resolve_env_var("CUE_CODEX_FAST_MODE");
    if env_val.is_some() {
        return resolve_codex_fast_mode(env_val.as_deref(), None);
    }
    let saved = ConfigStore::for_default_location()
        .ok()
        .and_then(|store| store.codex_fast_mode().ok().flatten());
    resolve_codex_fast_mode(None, saved)
}

/// Resolves an optional `CUE_LLM_PROVIDER` environment override into an [`crate::acp::AcpAgentKind`]
/// when the user targets one of the subscription CLI agents (`claude_code`, `codex`, `antigravity`, `opencode`).
pub fn resolve_acp_provider_override() -> Option<crate::acp::AcpAgentKind> {
    let raw = resolve_env_var("CUE_LLM_PROVIDER")?;
    crate::acp::AcpAgentKind::from_str_loose(&raw)
}

/// Persistent JSON settings store with atomic write-and-rename semantics.
#[derive(Debug, Clone)]
pub struct ConfigStore {
    path: PathBuf,
}

impl ConfigStore {
    /// Creates a `ConfigStore` backed by the given file path.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Creates a `ConfigStore` at the default platform configuration path.
    pub fn for_default_location() -> Result<Self, ConfigError> {
        Ok(Self::new(Self::default_settings_path()?))
    }

    /// Returns the platform-appropriate configuration directory for Aere Cue.
    pub fn default_config_dir() -> Result<PathBuf, ConfigError> {
        #[cfg(target_os = "macos")]
        {
            let home = std::env::var_os("HOME").ok_or(ConfigError::MissingConfigDir)?;
            Ok(PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Aere Cue"))
        }
        #[cfg(target_os = "windows")]
        {
            let appdata = std::env::var_os("APPDATA").ok_or(ConfigError::MissingConfigDir)?;
            Ok(PathBuf::from(appdata).join("Aere Cue"))
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
                && !xdg.is_empty()
            {
                return Ok(PathBuf::from(xdg).join("aere-cue"));
            }
            let home = std::env::var_os("HOME").ok_or(ConfigError::MissingConfigDir)?;
            Ok(PathBuf::from(home).join(".config").join("aere-cue"))
        }
    }

    /// Returns the default `settings.json` file path.
    pub fn default_settings_path() -> Result<PathBuf, ConfigError> {
        Ok(Self::default_config_dir()?.join("settings.json"))
    }

    /// Returns the backing file path for this store.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Reads the optional SWM setting without changing the existing settings schema.
    pub fn swm_lite_enabled(&self) -> Result<Option<bool>, ConfigError> {
        if !self.path.exists() {
            return Ok(None);
        }
        let value: serde_json::Value = serde_json::from_slice(&fs::read(&self.path)?)?;
        Ok(value
            .get("swm_lite_enabled")
            .and_then(serde_json::Value::as_bool))
    }

    /// Set or clear the optional SWM preference while preserving all other settings.
    pub fn set_swm_lite_enabled(&self, enabled: Option<bool>) -> Result<(), ConfigError> {
        let mut value = if self.path.exists() {
            serde_json::from_slice::<serde_json::Value>(&fs::read(&self.path)?)?
        } else {
            serde_json::to_value(AppSettings::default())?
        };
        let object = value.as_object_mut().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "settings must be an object",
            )
        })?;
        if let Some(enabled) = enabled {
            object.insert("swm_lite_enabled".into(), enabled.into());
        } else {
            object.remove("swm_lite_enabled");
        }
        let parent = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let tmp = parent.join(format!(".settings.{}.tmp", Uuid::new_v4()));
        fs::write(&tmp, serde_json::to_vec_pretty(&value)?)?;
        #[cfg(target_os = "windows")]
        if self.path.exists() {
            fs::remove_file(&self.path)?;
        }
        if let Err(err) = fs::rename(&tmp, &self.path) {
            let _ = fs::remove_file(&tmp);
            return Err(err.into());
        }
        Ok(())
    }

    /// Reads the optional `codex_fast_mode` preference without changing the existing settings schema.
    pub fn codex_fast_mode(&self) -> Result<Option<bool>, ConfigError> {
        if !self.path.exists() {
            return Ok(None);
        }
        let value: serde_json::Value = serde_json::from_slice(&fs::read(&self.path)?)?;
        Ok(value
            .get("codex_fast_mode")
            .and_then(serde_json::Value::as_bool))
    }

    /// Set or clear the optional `codex_fast_mode` preference while preserving all other settings.
    pub fn set_codex_fast_mode(&self, enabled: Option<bool>) -> Result<(), ConfigError> {
        let mut value = if self.path.exists() {
            serde_json::from_slice::<serde_json::Value>(&fs::read(&self.path)?)?
        } else {
            serde_json::to_value(AppSettings::default())?
        };
        let object = value.as_object_mut().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "settings must be an object",
            )
        })?;
        if let Some(enabled) = enabled {
            object.insert("codex_fast_mode".into(), enabled.into());
        } else {
            object.remove("codex_fast_mode");
        }
        let parent = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let tmp = parent.join(format!(".settings.{}.tmp", Uuid::new_v4()));
        fs::write(&tmp, serde_json::to_vec_pretty(&value)?)?;
        #[cfg(target_os = "windows")]
        if self.path.exists() {
            fs::remove_file(&self.path)?;
        }
        if let Err(err) = fs::rename(&tmp, &self.path) {
            let _ = fs::remove_file(&tmp);
            return Err(err.into());
        }
        Ok(())
    }

    /// Loads [`AppSettings`] from disk, returning [`AppSettings::default()`] if the file
    /// does not yet exist.
    pub fn load(&self) -> Result<AppSettings, ConfigError> {
        if !self.path.exists() {
            return Ok(AppSettings::default());
        }
        let raw = fs::read_to_string(&self.path)?;
        let settings = serde_json::from_str::<AppSettings>(&raw)?;
        Ok(settings)
    }

    /// Loads [`AppSettings`] from disk, logging a warning and falling back to
    /// [`AppSettings::default()`] if the file cannot be read or parsed.
    pub fn load_or_default(&self) -> AppSettings {
        match self.load() {
            Ok(settings) => settings,
            Err(err) => {
                warn!(path = %self.path.display(), error = %err, "Failed to load settings; using defaults");
                AppSettings::default()
            }
        }
    }

    /// Atomically writes [`AppSettings`] to disk using a sibling temporary file,
    /// `sync_all`, and rename.
    pub fn save(&self, settings: &AppSettings) -> Result<(), ConfigError> {
        let parent = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;

        let mut value = serde_json::to_value(settings)?;
        if let Some(enabled) = self.swm_lite_enabled()? {
            value["swm_lite_enabled"] = enabled.into();
        }
        if let Some(enabled) = self.codex_fast_mode()? {
            value["codex_fast_mode"] = enabled.into();
        }
        let json = serde_json::to_string_pretty(&value)?;
        let file_name = self
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("settings.json");
        let tmp_path = parent.join(format!(".{file_name}.{}.tmp", Uuid::new_v4()));

        let write_result = (|| -> Result<(), ConfigError> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(json.as_bytes())?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        #[cfg(target_os = "windows")]
        if self.path.exists() {
            let _ = fs::remove_file(&self.path);
        }

        if let Err(err) = fs::rename(&tmp_path, &self.path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(ConfigError::Io(err));
        }

        Ok(())
    }

    /// Loads the current settings, applies `updater`, saves atomically, and returns the
    /// updated settings.
    pub fn update<F>(&self, updater: F) -> Result<AppSettings, ConfigError>
    where
        F: FnOnce(&mut AppSettings),
    {
        let mut settings = self.load()?;
        updater(&mut settings);
        self.save(&settings)?;
        Ok(settings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{CuePose, ThemeMode};

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let path = std::env::temp_dir().join(format!("cue-core-{label}-{}", Uuid::new_v4()));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn swm_resolution_and_saved_false_round_trip() {
        assert!(resolve_swm_lite_enabled(None, None));
        assert!(!resolve_swm_lite_enabled(None, Some(false)));
        for v in ["0", "false", "no", "off", " OFF "] {
            assert!(!resolve_swm_lite_enabled(Some(v), Some(true)));
        }
        assert!(resolve_swm_lite_enabled(Some("1"), Some(false)));
        let dir = TempDirGuard::new("swm-setting");
        let store = ConfigStore::new(dir.path.join("settings.json"));
        assert_eq!(store.swm_lite_enabled().unwrap(), None);
        store.set_swm_lite_enabled(Some(false)).unwrap();
        store.save(&store.load().unwrap()).unwrap();
        assert_eq!(store.swm_lite_enabled().unwrap(), Some(false));
    }

    #[test]
    fn load_missing_file_returns_defaults() {
        let dir = TempDirGuard::new("missing");
        let store = ConfigStore::new(dir.path.join("settings.json"));
        let settings = store.load().unwrap();
        assert_eq!(settings, AppSettings::default());
    }

    #[test]
    fn save_and_reload_round_trip_and_no_leftover_tmp_files() {
        let dir = TempDirGuard::new("roundtrip");
        let nested = dir.path.join("nested").join("config").join("settings.json");
        let store = ConfigStore::new(&nested);

        let custom = AppSettings {
            confirm_risky_actions: false,
            live_dangerously: true,
            theme: ThemeMode::ChalkOnSlate,
            pose: CuePose::Thinking,
        };
        store.save(&custom).unwrap();
        assert_eq!(store.load().unwrap(), custom);

        // Overwrite atomically with updated values
        let updated = store
            .update(|s| {
                s.live_dangerously = false;
                s.pose = CuePose::Done;
            })
            .unwrap();
        assert!(!updated.live_dangerously);
        assert_eq!(updated.pose, CuePose::Done);
        assert_eq!(store.load().unwrap(), updated);

        // Verify no leftover .tmp files remain in parent directory
        let entries: Vec<String> = fs::read_dir(nested.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["settings.json".to_string()]);
    }

    #[test]
    fn corrupt_json_errors_on_load_and_falls_back_on_load_or_default() {
        let dir = TempDirGuard::new("corrupt");
        let path = dir.path.join("settings.json");
        fs::write(&path, "{ not valid json").unwrap();

        let store = ConfigStore::new(&path);
        assert!(matches!(store.load(), Err(ConfigError::Json(_))));
        assert_eq!(store.load_or_default(), AppSettings::default());
    }

    #[test]
    fn default_settings_path_ends_with_settings_json() {
        let path = ConfigStore::default_settings_path().unwrap();
        assert_eq!(
            path.file_name().and_then(|n| n.to_str()),
            Some("settings.json")
        );
    }

    #[test]
    fn parse_shell_env_handles_exports_quotes_comments_and_overrides() {
        let content = r#"
            # Full line comment
            export OPENROUTER_API_KEY="sk-or-v1-double-quoted" # trailing comment
            export ANTHROPIC_API_KEY='sk-ant-single-quoted#with-hash' # comment after single quotes
            OPENAI_API_KEY=sk-openai-unquoted   # inline comment
            typeset -x CUE_LLM_PROVIDER="openrouter"
            CUE_SWM_LITE=0;
            export ESCAPED_SECRET="abc\$123\\xyz"
            export OVERRIDDEN="first"
            export OVERRIDDEN="second"
            export REMOVED="temp"
            unset REMOVED
            export EMPTY_VAL=""
            export DYNAMIC_CMD="$(echo secret)"
            export DYNAMIC_VAR="$HOME/something"
            export NO_VALUE_EXPORT
            invalid-key=ignored
        "#;

        let vars = parse_shell_env_content(content);
        assert_eq!(
            vars.get("OPENROUTER_API_KEY").map(String::as_str),
            Some("sk-or-v1-double-quoted")
        );
        assert_eq!(
            vars.get("ANTHROPIC_API_KEY").map(String::as_str),
            Some("sk-ant-single-quoted#with-hash")
        );
        assert_eq!(
            vars.get("OPENAI_API_KEY").map(String::as_str),
            Some("sk-openai-unquoted")
        );
        assert_eq!(
            vars.get("CUE_LLM_PROVIDER").map(String::as_str),
            Some("openrouter")
        );
        assert_eq!(vars.get("CUE_SWM_LITE").map(String::as_str), Some("0"));
        assert_eq!(
            vars.get("ESCAPED_SECRET").map(String::as_str),
            Some(r"abc$123\xyz")
        );
        assert_eq!(vars.get("OVERRIDDEN").map(String::as_str), Some("second"));
        assert!(!vars.contains_key("REMOVED"));
        assert!(!vars.contains_key("EMPTY_VAL"));
        assert!(!vars.contains_key("DYNAMIC_CMD"));
        assert!(!vars.contains_key("DYNAMIC_VAR"));
        assert!(!vars.contains_key("NO_VALUE_EXPORT"));
        assert!(!vars.contains_key("invalid-key"));
    }

    #[test]
    fn resolve_env_var_from_files_respects_file_priority_and_empty_process_env() {
        let dir = TempDirGuard::new("zshenv-precedence");
        let zshenv = dir.path.join(".zshenv");
        let zshrc = dir.path.join(".zshrc");
        fs::write(
            &zshenv,
            "export OPENROUTER_API_KEY='from-zshenv'\nexport ONLY_ZSHENV=1\n",
        )
        .unwrap();
        fs::write(
            &zshrc,
            "export OPENROUTER_API_KEY='from-zshrc'\nexport ONLY_ZSHRC='yes'\n",
        )
        .unwrap();
        let files = vec![zshenv, zshrc];

        // Non-empty process env wins over shell files.
        assert_eq!(
            resolve_env_var_with_files("OPENROUTER_API_KEY", Some("  from-proc  "), &files),
            Some("from-proc".to_string())
        );

        // Empty or whitespace-only process env falls through to ~/.zshenv.
        assert_eq!(
            resolve_env_var_with_files("OPENROUTER_API_KEY", Some("   "), &files),
            Some("from-zshenv".to_string())
        );
        assert_eq!(
            resolve_env_var_with_files("OPENROUTER_API_KEY", None, &files),
            Some("from-zshenv".to_string())
        );

        // Variables only in ~/.zshrc are still resolved.
        assert_eq!(
            resolve_env_var_with_files("ONLY_ZSHRC", None, &files),
            Some("yes".to_string())
        );

        // Invalid variable names are rejected safely.
        assert_eq!(
            resolve_env_var_with_files("OPENROUTER_API_KEY;rm -rf /", None, &files),
            None
        );
        assert_eq!(resolve_env_var_with_files("", None, &files), None);
        assert_eq!(resolve_env_var_with_files("1BAD", None, &files), None);
    }

    #[test]
    fn codex_fast_mode_resolution_serde_default_and_round_trip() {
        // Backwards-compatible serde(default) when key is absent in JSON.
        let empty: AcpConfig = serde_json::from_str("{}").unwrap();
        assert!(!empty.codex_fast_mode);
        let enabled: AcpConfig = serde_json::from_str(r#"{"codex_fast_mode": true}"#).unwrap();
        assert!(enabled.codex_fast_mode);

        assert!(!resolve_codex_fast_mode(None, None));
        assert!(resolve_codex_fast_mode(None, Some(true)));
        for v in ["1", "true", "yes", "on", "fast", " TRUE "] {
            assert!(resolve_codex_fast_mode(Some(v), Some(false)));
        }
        for v in ["0", "false", "no", "off"] {
            assert!(!resolve_codex_fast_mode(Some(v), Some(true)));
        }

        let dir = TempDirGuard::new("codex-fast-mode");
        let store = ConfigStore::new(dir.path.join("settings.json"));
        assert_eq!(store.codex_fast_mode().unwrap(), None);
        store.set_codex_fast_mode(Some(true)).unwrap();
        store.save(&store.load().unwrap()).unwrap();
        assert_eq!(store.codex_fast_mode().unwrap(), Some(true));
        store.set_codex_fast_mode(None).unwrap();
        assert_eq!(store.codex_fast_mode().unwrap(), None);
    }
}
