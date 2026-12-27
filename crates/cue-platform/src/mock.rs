//! Deterministic headless [`MockPlatform`] backend for unit and integration tests.

use std::collections::HashMap;
use std::sync::Mutex;

use cue_core::CuePose;

use crate::{
    AccessibilityProvider, AppInfo, AxNode, AxSnapshot, DisplayBounds, InputInjector, KeyChord,
    MouseButton, NotchGeometry, OverlayHints, OverlayPlacement, PlatformBackend, PlatformError,
    PlatformResult, PngFrame, RectF, ScreenCapture, SecretStore, SystemTray, WindowOverlay,
    compute_overlay_placement, parse_key_chord,
};

/// Minimal valid 1x1 transparent PNG used as the default mock screenshot.
pub const SAMPLE_1X1_PNG: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, // PNG signature
    0, 0, 0, 13, b'I', b'H', b'D', b'R', // IHDR chunk
    0, 0, 0, 1, 0, 0, 0, 1, // 1x1
    8, 6, 0, 0, 0, 31, 21, 196, 137, // 8-bit RGBA + CRC
    0, 0, 0, 10, b'I', b'D', b'A', b'T', // IDAT chunk
    120, 156, 99, 0, 1, 0, 0, 5, 0, 1, 13, 10, 45, 180, // compressed data + CRC
    0, 0, 0, 0, b'I', b'E', b'N', b'D', 174, 66, 96, 130, // IEND
];

/// Recorded input action captured by [`MockPlatform`] for deterministic assertions.
#[derive(Debug, Clone, PartialEq)]
pub enum RecordedInput {
    Click {
        x: f32,
        y: f32,
        button: MouseButton,
    },
    DoubleClick {
        x: f32,
        y: f32,
        button: MouseButton,
    },
    MoveMouse {
        x: f32,
        y: f32,
    },
    TypeText(String),
    PressKeys(KeyChord),
    Scroll {
        x: f32,
        y: f32,
        delta_x: i32,
        delta_y: i32,
    },
}

#[derive(Debug)]
struct MockState {
    display: DisplayBounds,
    png_frame: PngFrame,
    frontmost_app: AppInfo,
    focused_window_title: String,
    focused_browser_url: Option<String>,
    ax_nodes: Vec<AxNode>,
    accessibility_granted: bool,
    inputs: Vec<RecordedInput>,
    secrets: HashMap<String, String>,
    pose: CuePose,
    tooltip: String,
    overlay_hints: OverlayHints,
}

/// Deterministic in-memory implementation of [`PlatformBackend`] for headless testing.
#[derive(Debug)]
pub struct MockPlatform {
    state: Mutex<MockState>,
}

impl Default for MockPlatform {
    fn default() -> Self {
        let display = DisplayBounds::new(RectF::new(0.0, 0.0, 1440.0, 900.0), 2.0)
            .with_notch(NotchGeometry::new(180.0, 32.0, 38.0));
        let state = MockState {
            display,
            png_frame: PngFrame {
                width: 1,
                height: 1,
                scale_factor: 2.0,
                png_bytes: SAMPLE_1X1_PNG.to_vec(),
            },
            frontmost_app: AppInfo {
                name: "Aere Browser".to_string(),
                bundle_id: Some("com.aere.browser".to_string()),
                pid: Some(4242),
            },
            focused_window_title: "Aere Cue — Workspace".to_string(),
            focused_browser_url: Some("https://aere.dev/cue".to_string()),
            ax_nodes: vec![AxNode {
                role: "AXButton".to_string(),
                title: "Ask Cue".to_string(),
                value: None,
                bounds: RectF::new(640.0, 12.0, 160.0, 36.0),
                enabled: true,
                focused: true,
                children: Vec::new(),
            }],
            accessibility_granted: true,
            inputs: Vec::new(),
            secrets: HashMap::new(),
            pose: CuePose::Resting,
            tooltip: "Aere Cue".to_string(),
            overlay_hints: OverlayHints::default(),
        };
        Self {
            state: Mutex::new(state),
        }
    }
}

impl MockPlatform {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_display_bounds(&self, display: DisplayBounds) {
        self.state.lock().unwrap().display = display;
    }

    pub fn set_accessibility_permission(&self, granted: bool) {
        self.state.lock().unwrap().accessibility_granted = granted;
    }

    pub fn set_frontmost_app(&self, app: AppInfo) {
        self.state.lock().unwrap().frontmost_app = app;
    }

    pub fn set_focused_window_title(&self, title: impl Into<String>) {
        self.state.lock().unwrap().focused_window_title = title.into();
    }

    pub fn set_focused_browser_url(&self, url: Option<String>) {
        self.state.lock().unwrap().focused_browser_url = url;
    }

    pub fn set_ax_nodes(&self, nodes: Vec<AxNode>) {
        self.state.lock().unwrap().ax_nodes = nodes;
    }

    pub fn recorded_inputs(&self) -> Vec<RecordedInput> {
        self.state.lock().unwrap().inputs.clone()
    }

    pub fn clear_recorded_inputs(&self) {
        self.state.lock().unwrap().inputs.clear();
    }

    pub fn last_overlay_hints(&self) -> OverlayHints {
        self.state.lock().unwrap().overlay_hints
    }

    pub fn tooltip(&self) -> String {
        self.state.lock().unwrap().tooltip.clone()
    }
}

fn trim_ax_depth(nodes: &[AxNode], max_depth: usize) -> Vec<AxNode> {
    if max_depth == 0 {
        return Vec::new();
    }
    nodes
        .iter()
        .map(|n| AxNode {
            role: n.role.clone(),
            title: n.title.clone(),
            value: n.value.clone(),
            bounds: n.bounds,
            enabled: n.enabled,
            focused: n.focused,
            children: trim_ax_depth(&n.children, max_depth - 1),
        })
        .collect()
}

impl ScreenCapture for MockPlatform {
    fn capture_primary_png(&self) -> PlatformResult<PngFrame> {
        Ok(self.state.lock().unwrap().png_frame.clone())
    }

    fn display_bounds(&self) -> PlatformResult<DisplayBounds> {
        Ok(self.state.lock().unwrap().display)
    }
}

impl AccessibilityProvider for MockPlatform {
    fn frontmost_app(&self) -> PlatformResult<AppInfo> {
        Ok(self.state.lock().unwrap().frontmost_app.clone())
    }

    fn focused_window_title(&self) -> PlatformResult<String> {
        let guard = self.state.lock().unwrap();
        if !guard.accessibility_granted {
            return Err(PlatformError::PermissionDenied(
                "mock accessibility permission denied".into(),
            ));
        }
        Ok(guard.focused_window_title.clone())
    }

    fn focused_browser_url(&self) -> PlatformResult<Option<String>> {
        let guard = self.state.lock().unwrap();
        if !guard.accessibility_granted {
            return Err(PlatformError::PermissionDenied(
                "mock accessibility permission denied".into(),
            ));
        }
        Ok(guard.focused_browser_url.clone())
    }

    fn snapshot_tree(&self, max_depth: usize) -> PlatformResult<AxSnapshot> {
        let guard = self.state.lock().unwrap();
        if !guard.accessibility_granted {
            return Err(PlatformError::PermissionDenied(
                "mock accessibility permission denied".into(),
            ));
        }
        Ok(AxSnapshot {
            app: guard.frontmost_app.clone(),
            window_title: guard.focused_window_title.clone(),
            browser_url: guard.focused_browser_url.clone(),
            nodes: trim_ax_depth(&guard.ax_nodes, max_depth),
        })
    }

    fn has_accessibility_permission(&self) -> bool {
        self.state.lock().unwrap().accessibility_granted
    }
}

impl InputInjector for MockPlatform {
    fn click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        let mut guard = self.state.lock().unwrap();
        if !guard.accessibility_granted {
            return Err(PlatformError::PermissionDenied(
                "mock accessibility permission denied".into(),
            ));
        }
        guard.inputs.push(RecordedInput::Click { x, y, button });
        Ok(())
    }

    fn double_click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        let mut guard = self.state.lock().unwrap();
        if !guard.accessibility_granted {
            return Err(PlatformError::PermissionDenied(
                "mock accessibility permission denied".into(),
            ));
        }
        guard
            .inputs
            .push(RecordedInput::DoubleClick { x, y, button });
        Ok(())
    }

    fn move_mouse(&self, x: f32, y: f32) -> PlatformResult<()> {
        let mut guard = self.state.lock().unwrap();
        if !guard.accessibility_granted {
            return Err(PlatformError::PermissionDenied(
                "mock accessibility permission denied".into(),
            ));
        }
        guard.inputs.push(RecordedInput::MoveMouse { x, y });
        Ok(())
    }

    fn type_text(&self, text: &str) -> PlatformResult<()> {
        let mut guard = self.state.lock().unwrap();
        if !guard.accessibility_granted {
            return Err(PlatformError::PermissionDenied(
                "mock accessibility permission denied".into(),
            ));
        }
        guard.inputs.push(RecordedInput::TypeText(text.to_string()));
        Ok(())
    }

    fn press_keys(&self, chord: &str) -> PlatformResult<()> {
        let parsed = parse_key_chord(chord)?;
        let mut guard = self.state.lock().unwrap();
        if !guard.accessibility_granted {
            return Err(PlatformError::PermissionDenied(
                "mock accessibility permission denied".into(),
            ));
        }
        guard.inputs.push(RecordedInput::PressKeys(parsed));
        Ok(())
    }

    fn scroll(&self, x: f32, y: f32, delta_x: i32, delta_y: i32) -> PlatformResult<()> {
        let mut guard = self.state.lock().unwrap();
        if !guard.accessibility_granted {
            return Err(PlatformError::PermissionDenied(
                "mock accessibility permission denied".into(),
            ));
        }
        guard.inputs.push(RecordedInput::Scroll {
            x,
            y,
            delta_x,
            delta_y,
        });
        Ok(())
    }
}

impl SecretStore for MockPlatform {
    fn get_secret(&self, key: &str) -> PlatformResult<Option<String>> {
        if key.trim().is_empty() {
            return Err(PlatformError::InvalidInput(
                "secret key cannot be empty".into(),
            ));
        }
        Ok(self.state.lock().unwrap().secrets.get(key).cloned())
    }

    fn set_secret(&self, key: &str, value: &str) -> PlatformResult<()> {
        if key.trim().is_empty() {
            return Err(PlatformError::InvalidInput(
                "secret key cannot be empty".into(),
            ));
        }
        self.state
            .lock()
            .unwrap()
            .secrets
            .insert(key.to_string(), value.to_string());
        Ok(())
    }

    fn delete_secret(&self, key: &str) -> PlatformResult<()> {
        if key.trim().is_empty() {
            return Err(PlatformError::InvalidInput(
                "secret key cannot be empty".into(),
            ));
        }
        self.state.lock().unwrap().secrets.remove(key);
        Ok(())
    }
}

impl SystemTray for MockPlatform {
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

impl WindowOverlay for MockPlatform {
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
}

impl PlatformBackend for MockPlatform {
    fn os_name(&self) -> &'static str {
        "mock"
    }
}
