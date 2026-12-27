//! `cue-platform`: Cross-platform OS abstraction traits and native backends for Aere Cue.
//!
//! Isolates macOS, Windows, and Linux native APIs behind clean, testable traits:
//! - [`ScreenCapture`]
//! - [`AccessibilityProvider`]
//! - [`InputInjector`]
//! - [`SecretStore`]
//! - [`SystemTray`]
//! - [`WindowOverlay`]
//! - [`HotkeyListener`]
//! - [`PlatformBackend`] (aggregate trait + [`default_backend()`] + [`MockPlatform`])

pub mod geometry;
pub mod hotkeys;
pub mod keys;
pub mod mock;

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "windows")]
pub mod windows;

use cue_core::CuePose;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use geometry::{
    DisplayBounds, NotchGeometry, OverlayAnchor, OverlayHints, OverlayPlacement, RectF,
    compute_overlay_placement, parse_png_dimensions,
};
#[cfg(target_os = "macos")]
pub use hotkeys::MacOsHotkeyListener;
pub use hotkeys::{
    DEFAULT_DOUBLE_TAP_WINDOW, DoubleTapDetector, HotkeyCallback, HotkeyEvent, HotkeyListener,
    LinuxHotkeyListener, MockHotkeyListener, WindowsHotkeyListener, default_hotkey_listener,
};
pub use keys::{KeyChord, KeyCode, Modifier, parse_key_chord};
pub use mock::{MockPlatform, RecordedInput, SAMPLE_1X1_PNG};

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
    #[error("invalid platform input: {0}")]
    InvalidInput(String),
    #[error("os command '{command}' failed: {details}")]
    CommandFailed { command: String, details: String },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("os backend error: {0}")]
    Backend(String),
}

pub type PlatformResult<T> = Result<T, PlatformError>;

/// Captured primary-display frame encoded as PNG.
#[derive(Debug, Clone, PartialEq)]
pub struct PngFrame {
    pub width: u32,
    pub height: u32,
    pub scale_factor: f32,
    pub png_bytes: Vec<u8>,
}

/// Metadata for the currently focused application.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AppInfo {
    pub name: String,
    pub bundle_id: Option<String>,
    pub pid: Option<u32>,
}

/// Compact accessibility node for SWM-Lite and click targeting.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AxNode {
    pub role: String,
    pub title: String,
    pub value: Option<String>,
    pub bounds: RectF,
    pub enabled: bool,
    pub focused: bool,
    pub children: Vec<AxNode>,
}

/// Snapshot of the focused application, window title, optional browser URL, and AX tree.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AxSnapshot {
    pub app: AppInfo,
    pub window_title: String,
    pub browser_url: Option<String>,
    pub nodes: Vec<AxNode>,
}

/// Mouse button for synthesized clicks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

/// Captures primary display frames and logical display geometry for vision grounding.
pub trait ScreenCapture: Send + Sync {
    fn capture_primary_png(&self) -> PlatformResult<PngFrame>;
    fn display_bounds(&self) -> PlatformResult<DisplayBounds>;
}

/// Reads the focused application, window title, browser URL, and bounded accessibility tree.
pub trait AccessibilityProvider: Send + Sync {
    fn frontmost_app(&self) -> PlatformResult<AppInfo>;
    fn focused_window_title(&self) -> PlatformResult<String>;
    fn focused_browser_url(&self) -> PlatformResult<Option<String>>;
    fn snapshot_tree(&self, max_depth: usize) -> PlatformResult<AxSnapshot>;
    fn has_accessibility_permission(&self) -> bool;
}

/// Synthesizes mouse and keyboard input across the OS.
pub trait InputInjector: Send + Sync {
    fn click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()>;
    fn double_click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()>;
    fn move_mouse(&self, x: f32, y: f32) -> PlatformResult<()>;
    fn type_text(&self, text: &str) -> PlatformResult<()>;
    fn press_keys(&self, chord: &str) -> PlatformResult<()>;
    fn scroll(&self, x: f32, y: f32, delta_x: i32, delta_y: i32) -> PlatformResult<()>;
}

/// Stores and retrieves sensitive credentials (such as provider API keys) in the OS keychain/vault.
pub trait SecretStore: Send + Sync {
    fn get_secret(&self, key: &str) -> PlatformResult<Option<String>>;
    fn set_secret(&self, key: &str, value: &str) -> PlatformResult<()>;
    fn delete_secret(&self, key: &str) -> PlatformResult<()>;
}

/// Manages the OS menu bar / system tray icon and Cue pose badge.
pub trait SystemTray: Send + Sync {
    fn set_pose(&self, pose: CuePose) -> PlatformResult<()>;
    fn set_tooltip(&self, text: &str) -> PlatformResult<()>;
    fn current_pose(&self) -> CuePose;
}

/// Configures OS-specific floating HUD / Seamless Ink Notch overlay behavior and placement.
pub trait WindowOverlay: Send + Sync {
    fn apply_hints(&self, hints: OverlayHints) -> PlatformResult<()>;
    fn compute_placement(
        &self,
        panel_width: f32,
        panel_height: f32,
        hints: &OverlayHints,
    ) -> PlatformResult<OverlayPlacement>;
}

/// Aggregate platform backend combining all OS capabilities.
pub trait PlatformBackend:
    ScreenCapture
    + AccessibilityProvider
    + InputInjector
    + SecretStore
    + SystemTray
    + WindowOverlay
    + Send
    + Sync
{
    fn os_name(&self) -> &'static str;
}

/// Returns the canonical OS name compiled into this binary.
pub const fn current_os_name() -> &'static str {
    std::env::consts::OS
}

/// Instantiates the native [`PlatformBackend`] for the current target OS.
pub fn default_backend() -> Box<dyn PlatformBackend> {
    #[cfg(target_os = "macos")]
    {
        Box::new(macos::MacOsPlatform::new())
    }
    #[cfg(target_os = "windows")]
    {
        Box::new(windows::WindowsPlatform::new())
    }
    #[cfg(target_os = "linux")]
    {
        Box::new(linux::LinuxPlatform::new())
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        Box::new(MockPlatform::new())
    }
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
        assert!(!hints.notch_attached);
    }

    #[test]
    fn overlay_placement_attaches_to_notch_and_respects_notch_width() {
        let display = DisplayBounds::new(RectF::new(0.0, 0.0, 1512.0, 982.0), 2.0)
            .with_notch(NotchGeometry::new(200.0, 32.0, 37.0));
        let hints = OverlayHints {
            notch_attached: true,
            ..OverlayHints::default()
        };

        // Narrow panel expands to cover notch width cleanly and sits flush at y = 0.
        let placement = compute_overlay_placement(&display, 140.0, 28.0, &hints);
        assert!(placement.attached_to_notch);
        assert_eq!(placement.anchor, OverlayAnchor::NotchCenter);
        assert_eq!(placement.frame.y, 0.0);
        assert_eq!(placement.frame.width, 200.0);
        assert_eq!(placement.frame.height, 32.0);
        assert!((placement.frame.x - 656.0).abs() < 0.01);

        // Wider HUD stays centered at top edge.
        let wide = compute_overlay_placement(&display, 420.0, 88.0, &hints);
        assert!(wide.attached_to_notch);
        assert_eq!(wide.frame.y, 0.0);
        assert_eq!(wide.frame.width, 420.0);
        assert!((wide.frame.x - 546.0).abs() < 0.01);
    }

    #[test]
    fn overlay_placement_clamps_edges_and_custom_coords() {
        let display = DisplayBounds::new(RectF::new(0.0, 0.0, 1440.0, 900.0), 2.0);

        let top_right = compute_overlay_placement(
            &display,
            300.0,
            100.0,
            &OverlayHints {
                anchor: OverlayAnchor::TopRight,
                margin: 16.0,
                ..OverlayHints::default()
            },
        );
        assert!(!top_right.attached_to_notch);
        assert_eq!(top_right.frame.x, 1440.0 - 300.0 - 16.0);
        assert_eq!(top_right.frame.y, 28.0 + 16.0);

        let bottom_center = compute_overlay_placement(
            &display,
            400.0,
            60.0,
            &OverlayHints {
                anchor: OverlayAnchor::BottomCenter,
                margin: 20.0,
                ..OverlayHints::default()
            },
        );
        assert_eq!(bottom_center.frame.x, 520.0);
        assert_eq!(bottom_center.frame.y, 900.0 - 60.0 - 20.0);

        let custom_oob = compute_overlay_placement(
            &display,
            200.0,
            80.0,
            &OverlayHints {
                anchor: OverlayAnchor::Custom {
                    x: 9999.0,
                    y: -500.0,
                },
                ..OverlayHints::default()
            },
        );
        assert_eq!(custom_oob.frame.x, 1240.0);
        assert_eq!(custom_oob.frame.y, 0.0);

        // Secondary display with negative X origin still clamps within its own bounds.
        let left_display = DisplayBounds::new(RectF::new(-1920.0, 0.0, 1920.0, 1080.0), 1.0);
        let bottom_right = compute_overlay_placement(
            &left_display,
            300.0,
            120.0,
            &OverlayHints {
                anchor: OverlayAnchor::BottomRight,
                margin: 10.0,
                ..OverlayHints::default()
            },
        );
        assert_eq!(bottom_right.frame.x, -310.0);
        assert_eq!(bottom_right.frame.y, 950.0);
    }

    #[test]
    fn rectf_geometry_helpers_work() {
        let r = RectF::new(10.0, 20.0, 100.0, 50.0);
        assert!(!r.is_empty());
        assert_eq!(r.right(), 110.0);
        assert_eq!(r.bottom(), 70.0);
        assert_eq!(r.center(), (60.0, 45.0));
        assert!(r.contains(60.0, 45.0));
        assert!(!r.contains(5.0, 45.0));
        assert_eq!(r.clamp_point(-50.0, 999.0), (10.0, 70.0));
        assert!(RectF::new(0.0, 0.0, 0.0, 10.0).is_empty());
    }

    #[test]
    fn key_chord_parsing_and_os_mappings() {
        let chord = parse_key_chord("  Shift + Cmd + k ").unwrap();
        assert_eq!(chord.modifiers, vec![Modifier::Command, Modifier::Shift]);
        assert_eq!(chord.key, KeyCode::Char('k'));
        assert_eq!(chord.macos_virtual_keycode(), Some(0x28));
        assert_eq!(chord.macos_event_flags(), 0x0010_0000 | 0x0002_0000);
        assert_eq!(chord.to_windows_sendkeys(), "^+k");
        assert_eq!(chord.to_xdotool_chord(), "super+shift+k");

        let alt_f4 = parse_key_chord("Option+F4").unwrap();
        assert_eq!(alt_f4.modifiers, vec![Modifier::Alt]);
        assert_eq!(alt_f4.key, KeyCode::F(4));
        assert_eq!(alt_f4.to_windows_sendkeys(), "%{F4}");
        assert_eq!(alt_f4.to_xdotool_chord(), "alt+F4");

        let ret = parse_key_chord("Return").unwrap();
        assert!(ret.modifiers.is_empty());
        assert_eq!(ret.key, KeyCode::Enter);
        assert_eq!(ret.macos_virtual_keycode(), Some(0x24));

        // Duplicate modifiers are deduplicated.
        let dup = parse_key_chord("ctrl+control+c").unwrap();
        assert_eq!(dup.modifiers, vec![Modifier::Control]);
        assert_eq!(dup.key, KeyCode::Char('c'));

        // Error cases.
        assert!(parse_key_chord("").is_err());
        assert!(parse_key_chord("Cmd+Shift").is_err());
        assert!(parse_key_chord("Cmd+a+b").is_err());
        assert!(parse_key_chord("Cmd+NotAKey").is_err());
    }

    #[test]
    fn png_header_dimension_parser_works() {
        assert_eq!(parse_png_dimensions(SAMPLE_1X1_PNG), Some((1, 1)));
        assert_eq!(parse_png_dimensions(b"not a png"), None);
    }

    #[test]
    fn mock_platform_covers_all_traits_deterministically() {
        let mock = MockPlatform::new();

        // ScreenCapture
        let frame = mock.capture_primary_png().unwrap();
        assert_eq!((frame.width, frame.height), (1, 1));
        assert_eq!(parse_png_dimensions(&frame.png_bytes), Some((1, 1)));
        let bounds = mock.display_bounds().unwrap();
        assert_eq!(bounds.bounds.width, 1440.0);

        // AccessibilityProvider
        assert!(mock.has_accessibility_permission());
        assert_eq!(mock.frontmost_app().unwrap().name, "Aere Browser");
        assert_eq!(mock.focused_window_title().unwrap(), "Aere Cue — Workspace");
        assert_eq!(
            mock.focused_browser_url().unwrap().as_deref(),
            Some("https://aere.dev/cue")
        );
        let snap = mock.snapshot_tree(2).unwrap();
        assert_eq!(snap.nodes.len(), 1);
        let empty_snap = mock.snapshot_tree(0).unwrap();
        assert!(empty_snap.nodes.is_empty());

        // InputInjector
        mock.move_mouse(100.0, 200.0).unwrap();
        mock.click(100.0, 200.0, MouseButton::Left).unwrap();
        mock.double_click(100.0, 200.0, MouseButton::Right).unwrap();
        mock.type_text("hello cue").unwrap();
        mock.press_keys("Cmd+L").unwrap();
        mock.scroll(100.0, 200.0, 0, -3).unwrap();
        assert_eq!(mock.recorded_inputs().len(), 6);

        // SecretStore
        assert_eq!(mock.get_secret("openai_api_key").unwrap(), None);
        mock.set_secret("openai_api_key", "sk-test-123").unwrap();
        assert_eq!(
            mock.get_secret("openai_api_key").unwrap().as_deref(),
            Some("sk-test-123")
        );
        mock.delete_secret("openai_api_key").unwrap();
        assert_eq!(mock.get_secret("openai_api_key").unwrap(), None);
        assert!(mock.set_secret("", "bad").is_err());

        // SystemTray & WindowOverlay
        mock.set_pose(CuePose::Listening).unwrap();
        assert_eq!(mock.current_pose(), CuePose::Listening);
        mock.set_tooltip("Cue is listening").unwrap();
        assert_eq!(mock.tooltip(), "Cue is listening");

        let hints = OverlayHints {
            notch_attached: true,
            ..OverlayHints::default()
        };
        mock.apply_hints(hints).unwrap();
        assert_eq!(mock.last_overlay_hints(), hints);
        let placement = mock.compute_placement(320.0, 64.0, &hints).unwrap();
        assert!(placement.attached_to_notch);
        assert_eq!(placement.frame.y, 0.0);

        // Permission denied simulation
        mock.set_accessibility_permission(false);
        assert!(!mock.has_accessibility_permission());
        assert!(matches!(
            mock.click(1.0, 1.0, MouseButton::Left),
            Err(PlatformError::PermissionDenied(_))
        ));
        assert!(matches!(
            mock.snapshot_tree(1),
            Err(PlatformError::PermissionDenied(_))
        ));
    }

    #[test]
    fn default_backend_matches_current_os() {
        let backend = default_backend();
        assert_eq!(backend.os_name(), current_os_name());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_readonly_display_bounds_and_accessibility_check() {
        let backend = macos::MacOsPlatform::new();

        // Real CoreGraphics FFI query (non-destructive, works in headless/sandboxed macOS).
        let display = backend.display_bounds().unwrap();
        assert!(display.bounds.width > 0.0);
        assert!(display.bounds.height > 0.0);
        assert!(display.scale_factor >= 1.0);

        // Real ApplicationServices AXIsProcessTrusted() FFI check (returns bool without prompting).
        let _trusted: bool = backend.has_accessibility_permission();

        // Overlay placement computed against real display bounds stays on-screen.
        let placement = backend
            .compute_placement(360.0, 72.0, &OverlayHints::default())
            .unwrap();
        assert!(
            display
                .bounds
                .contains(placement.frame.x, placement.frame.y)
        );
    }
}
