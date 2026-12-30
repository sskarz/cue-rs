//! Lightweight, thread-safe, persistent rotating diagnostic logger for `cue-core`.
//!
//! Writes structured single-line log entries with UTC timestamps and automatic
//! secret/API-key redaction to:
//! - macOS: `~/Library/Logs/Aere Cue/cue.log`
//! - Windows: `%LOCALAPPDATA%\Aere Cue\logs\cue.log`
//! - Linux: `$XDG_DATA_HOME/aere-cue/logs/cue.log` (or `~/.local/share/aere-cue/logs/cue.log`)
//!
//! Rotates automatically to `cue.log.1` when the active log reaches [`MAX_LOG_FILE_BYTES`] (2 MiB).
//! Set `CUE_LOG_PATH` to override the log file location (useful for tests and diagnostics).

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;

/// Maximum active log file size before rotating `cue.log` -> `cue.log.1` (2 MiB).
pub const MAX_LOG_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Maximum characters per single log message payload to keep lines bounded.
const MAX_MESSAGE_CHARS: usize = 2000;

/// Redacts common bearer tokens, API keys, and key=value secrets from diagnostic text.
pub fn redact_secrets(text: &str) -> String {
    static SECRET_RE: OnceLock<Regex> = OnceLock::new();
    let re = SECRET_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:authorization\s*[:=]\s*(?:bearer\s+)?[^\s,;]+|bearer\s+[A-Za-z0-9._~+/=-]{8,}|(?:sk-or-v1-|sk-ant-|sk-proj-|sk-|ghp_|gho_|github_pat_|AIza)[A-Za-z0-9_\-]{10,}|(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key)\s*[:=]\s*[^\s,;]+)",
        )
        .expect("valid secret redaction regex")
    });
    re.replace_all(text, "[REDACTED]").into_owned()
}

/// Resolves the default platform-native diagnostic log path.
///
/// Honors `CUE_LOG_PATH` when set to a non-empty value.
pub fn default_log_path() -> PathBuf {
    if let Some(override_path) = std::env::var_os("CUE_LOG_PATH").filter(|v| !v.is_empty()) {
        return PathBuf::from(override_path);
    }

    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            return PathBuf::from(home)
                .join("Library")
                .join("Logs")
                .join("Aere Cue")
                .join("cue.log");
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Some(local_appdata) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
            return PathBuf::from(local_appdata)
                .join("Aere Cue")
                .join("logs")
                .join("cue.log");
        }
        if let Some(appdata) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
            return PathBuf::from(appdata)
                .join("Aere Cue")
                .join("logs")
                .join("cue.log");
        }
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg)
                .join("aere-cue")
                .join("logs")
                .join("cue.log");
        }
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("aere-cue")
                .join("logs")
                .join("cue.log");
        }
    }

    std::env::temp_dir().join("aere-cue").join("cue.log")
}

/// Thread-safe rotating file logger.
pub struct RotatingLogger {
    path: PathBuf,
    max_bytes: u64,
    lock: Mutex<()>,
}

impl std::fmt::Debug for RotatingLogger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RotatingLogger")
            .field("path", &self.path)
            .field("max_bytes", &self.max_bytes)
            .finish()
    }
}

impl RotatingLogger {
    /// Creates a rotating logger writing to `path` with the given byte cap per file.
    pub fn new(path: PathBuf, max_bytes: u64) -> Self {
        Self {
            path,
            max_bytes: max_bytes.max(1024),
            lock: Mutex::new(()),
        }
    }

    /// Returns the active log file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the rotated backup file path (`<file>.1`).
    pub fn rotated_path(&self) -> PathBuf {
        let mut os = self.path.as_os_str().to_os_string();
        os.push(".1");
        PathBuf::from(os)
    }

    /// Writes a single redacted, single-line timestamped entry, rotating when needed.
    ///
    /// Never panics or propagates I/O errors to callers so logging cannot break task execution.
    pub fn write_entry(&self, level: &str, component: &str, message: &str) {
        let _guard = match self.lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };

        let Some(parent) = self.path.parent() else {
            return;
        };
        if !parent.as_os_str().is_empty() && fs::create_dir_all(parent).is_err() {
            return;
        }

        if let Ok(meta) = fs::metadata(&self.path)
            && meta.len() >= self.max_bytes
        {
            let backup = self.rotated_path();
            let _ = fs::remove_file(&backup);
            let _ = fs::rename(&self.path, &backup);
        }

        let sanitized = sanitize_log_line(message);
        let ts = format_utc_timestamp(SystemTime::now());
        let line = format!("{ts} [{level}] [{component}] {sanitized}\n");

        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            let _ = file.write_all(line.as_bytes());
            let _ = file.flush();
        }
    }
}

fn sanitize_log_line(message: &str) -> String {
    let redacted = redact_secrets(message);
    let collapsed: String = redacted
        .chars()
        .map(|ch| match ch {
            '\n' | '\r' | '\t' => ' ',
            c if c.is_control() => ' ',
            c => c,
        })
        .take(MAX_MESSAGE_CHARS)
        .collect();
    collapsed.trim().to_string()
}

/// Formats a [`SystemTime`] as `YYYY-MM-DDTHH:MM:SS.mmmZ` (UTC) without external date crates.
pub(crate) fn format_utc_timestamp(time: SystemTime) -> String {
    let dur = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    let total_secs = dur.as_secs();
    let millis = dur.subsec_millis();

    let secs_of_day = (total_secs % 86_400) as u32;
    let days = (total_secs / 86_400) as i64;

    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil-from-days algorithm (Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

static GLOBAL_LOGGER: OnceLock<RotatingLogger> = OnceLock::new();

/// Returns the process-wide persistent rotating diagnostic logger.
pub fn global_logger() -> &'static RotatingLogger {
    GLOBAL_LOGGER.get_or_init(|| RotatingLogger::new(default_log_path(), MAX_LOG_FILE_BYTES))
}

/// Writes an `INFO` diagnostic entry to the persistent rotating log file.
pub fn log_info(component: &str, message: impl AsRef<str>) {
    global_logger().write_entry("INFO", component, message.as_ref());
}

/// Writes a `WARN` diagnostic entry to the persistent rotating log file.
pub fn log_warn(component: &str, message: impl AsRef<str>) {
    global_logger().write_entry("WARN", component, message.as_ref());
}

/// Writes an `ERROR` diagnostic entry to the persistent rotating log file.
pub fn log_error(component: &str, message: impl AsRef<str>) {
    global_logger().write_entry("ERROR", component, message.as_ref());
}

/// Writes a diagnostic entry with an explicit level to the persistent rotating log file.
pub fn log_event(level: &str, component: &str, message: impl AsRef<str>) {
    global_logger().write_entry(level, component, message.as_ref());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use uuid::Uuid;

    fn temp_log_path(label: &str) -> PathBuf {
        std::env::temp_dir()
            .join(format!("cue-diag-{label}-{}", Uuid::new_v4()))
            .join("cue.log")
    }

    #[test]
    fn redacts_api_keys_and_bearer_tokens() {
        let raw = "Authorization: Bearer supersecrettoken12345 key=sk-or-v1-abcdef1234567890 api_key=my_secret_value sk-ant-api03-1234567890abcdef";
        let redacted = redact_secrets(raw);
        assert!(!redacted.contains("supersecrettoken12345"));
        assert!(!redacted.contains("sk-or-v1-abcdef1234567890"));
        assert!(!redacted.contains("my_secret_value"));
        assert!(!redacted.contains("sk-ant-api03-1234567890abcdef"));
        assert!(redacted.contains("[REDACTED]"));
    }

    #[test]
    fn rotates_when_exceeding_max_bytes() {
        let path = temp_log_path("rotate");
        let logger = RotatingLogger::new(path.clone(), 1024);

        for i in 0..30 {
            logger.write_entry("INFO", "test", &format!("entry {i}: {}", "x".repeat(80)));
        }

        assert!(path.exists(), "active log file should exist");
        assert!(
            logger.rotated_path().exists(),
            "rotated backup log cue.log.1 should exist"
        );
        let active_content = fs::read_to_string(&path).unwrap();
        assert!(active_content.contains("entry 29:"));

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn formats_utc_timestamps_accurately() {
        // 2026-12-30T00:00:00.123Z = 1798588800s + 123ms
        let ts = format_utc_timestamp(UNIX_EPOCH + Duration::from_millis(1_798_588_800_123));
        assert_eq!(ts, "2026-12-30T00:00:00.123Z");
    }

    #[test]
    fn collapses_newlines_and_redacts_in_written_entries() {
        let path = temp_log_path("sanitize");
        let logger = RotatingLogger::new(path.clone(), MAX_LOG_FILE_BYTES);

        logger.write_entry("ERROR", "llm", "line1\nline2 sk-proj-secret1234567890");
        let content = fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("[ERROR] [llm]"));
        assert!(lines[0].contains("line1 line2 [REDACTED]"));

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
