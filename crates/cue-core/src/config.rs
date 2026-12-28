//! Persistent JSON settings store (`ConfigStore`) with atomic file writes.
//!
//! Reads and writes [`AppSettings`] to the platform configuration directory
//! (macOS `~/Library/Application Support/Aere Cue/settings.json`,
//! Linux `$XDG_CONFIG_HOME/aere-cue/settings.json` or `~/.config/aere-cue/settings.json`,
//! Windows `%APPDATA%\Aere Cue\settings.json`).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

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
}
