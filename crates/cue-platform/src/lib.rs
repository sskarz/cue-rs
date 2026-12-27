//! `cue-platform`: Cross-platform OS abstraction traits for Aere Cue.
//!
//! Isolates macOS, Windows, and Linux native APIs behind clean, testable traits:
//! - [`ScreenCapture`]
//! - [`AccessibilityProvider`]
//! - [`InputInjector`]
//! - [`AudioCapture`]
//! - [`SystemTray`]
//! - [`WindowOverlay`]

use cue_core::CuePose;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "windows")]
pub mod windows;
#[cfg(target_os = "linux")]
pub mod linux;

/// Unified error type returned by platform backend implementations.
#[derive(Debug, Error)]
pub enum PlatformError {
    #[error("permission denied: {0}")]
    PermissionDenied(String),
    #[error("platform capability not yet implemented on {os}: {capability}")]
    NotImplemented {
        os: &'static str,
        capability: &'static str,
    },
    #[error("os backend error: {0}")]
    Backend(String),
}

pub type PlatformResult<T> = Result<T, PlatformError>;

/// Captured screen frame in RGBA8 pixel format.
#[derive(Debug, Clone)]
pub struct ScreenFrame {
    pub width: u32,
    pub height: u32,
    pub scale_factor: f32,
    pub rgba_bytes: Vec<u8>,
}

/// Compact accessibility node for SWM-Lite and click targeting.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AxNode {
    pub role: String,
    pub title: String,
    pub bounds: RectF,
    pub enabled: bool,
    pub focused: bool,
}

/// Logical screen rectangle (top-left origin).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct RectF {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// Mouse button for synthesized clicks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

/// Window presentation hints for floating HUD / Seamless Ink Notch overlays.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct OverlayHints {
    pub always_on_top: bool,
    pub non_activating: bool,
    pub click_through: bool,
    pub notch_attached: bool,
}

impl Default for OverlayHints {
    fn default() -> Self {
        Self {
            always_on_top: true,
            non_activating: true,
            click_through: false,
            notch_attached: false,
        }
    }
}

/// Captures display or window frames for vision grounding.
pub trait ScreenCapture: Send + Sync {
    fn capture_primary_display(&self) -> PlatformResult<ScreenFrame>;
}

/// Reads the focused application, window title, and bounded accessibility tree.
pub trait AccessibilityProvider: Send + Sync {
    fn frontmost_app_name(&self) -> PlatformResult<String>;
    fn focused_window_title(&self) -> PlatformResult<String>;
    fn element_at(&self, x: f32, y: f32) -> PlatformResult<Option<AxNode>>;
}

/// Synthesizes mouse and keyboard input across the OS.
pub trait InputInjector: Send + Sync {
    fn move_cursor(&self, x: f32, y: f32) -> PlatformResult<()>;
    fn click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()>;
    fn type_text(&self, text: &str) -> PlatformResult<()>;
    fn press_key_combo(&self, combo: &str) -> PlatformResult<()>;
}

/// Streams 16 kHz mono PCM audio for local VAD and STT.
pub trait AudioCapture: Send + Sync {
    fn start_listening(&mut self) -> PlatformResult<()>;
    fn stop_listening(&mut self) -> PlatformResult<()>;
    fn current_rms_level(&self) -> f32;
}

/// Manages the OS menu bar / system tray icon and pose badge.
pub trait SystemTray: Send + Sync {
    fn set_pose(&mut self, pose: CuePose) -> PlatformResult<()>;
    fn set_tooltip(&mut self, text: &str) -> PlatformResult<()>;
}

/// Configures OS-specific floating HUD / notch overlay behavior.
pub trait WindowOverlay: Send + Sync {
    fn apply_hints(&self, hints: OverlayHints) -> PlatformResult<()>;
}

/// Returns the canonical OS name compiled into this binary.
pub const fn current_os_name() -> &'static str {
    std::env::consts::OS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_overlay_hints_are_floating_and_non_activating() {
        let hints = OverlayHints::default();
        assert!(hints.always_on_top);
        assert!(hints.non_activating);
        assert!(!hints.click_through);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_stub_reports_platform_name() {
        let backend = macos::MacOsPlatform::default();
        let err = backend.capture_primary_display().unwrap_err();
        assert!(matches!(
            err,
            PlatformError::NotImplemented { os: "macos", .. }
        ));
    }
}
