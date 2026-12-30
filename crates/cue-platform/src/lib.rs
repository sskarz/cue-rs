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

pub mod cursor_overlay;
pub mod geometry;
pub mod hotkeys;
pub mod keys;
pub mod mock;
pub mod tray;

// Windows and Linux backends also build under test so their pure helpers are covered anywhere.
#[cfg(any(target_os = "linux", test))]
pub mod linux;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(any(target_os = "windows", test))]
pub mod windows;

use cue_core::CuePose;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use cursor_overlay::{
    AiCursorOverlay, CursorActivity, CursorOverlaySnapshot, CursorPalette, LaunchKind, TrailPoint,
};
pub use geometry::{
    DisplayBounds, NotchGeometry, OverlayAnchor, OverlayHints, OverlayPlacement, RectF,
    compute_overlay_placement,
};
#[cfg(target_os = "macos")]
pub use hotkeys::MacOsHotkeyListener;
pub use hotkeys::{
    DEFAULT_DOUBLE_TAP_WINDOW, DoubleTapDetector, HotkeyCallback, HotkeyEvent, HotkeyListener, Key,
    KeyModifiers, LinuxHotkeyListener, MockHotkeyListener, WindowsHotkeyListener,
    default_hotkey_listener,
};
pub use keys::{KeyChord, KeyCode, Modifier, parse_key_chord};
#[cfg(target_os = "macos")]
pub use macos::{
    FLOATING_HUD_COLLECTION_BEHAVIOR, MacOsStatusItem, NS_FLOATING_WINDOW_LEVEL,
    NS_NORMAL_WINDOW_LEVEL, NS_STATUS_WINDOW_LEVEL, format_menu_status_header,
    position_hud_window_by_title as macos_position_hud_window_by_title, tray_command_from_menu_tag,
    tray_command_to_menu_tag, tray_listen_menu_label, tray_pose_sf_symbol,
};
pub use mock::{MockPlatform, RecordedInput, SAMPLE_1X1_PNG};
#[cfg(target_os = "macos")]
pub use tray::MacOsSystemTray;
pub use tray::{
    LinuxSystemTray, MockSystemTray, SystemTrayController, TrayCommand, TrayCommandCallback,
    TrayState, WindowsSystemTray, default_system_tray, format_tray_title, format_tray_tooltip,
    tray_pose_indicator, tray_pose_label,
};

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

/// Default maximum pixel width for downscaled full-screen captures (preserves aspect ratio).
pub const DEFAULT_CAPTURE_MAX_WIDTH: u32 = 1280;

/// Default JPEG quality for fast standard full-screen and filmstrip captures.
pub const DEFAULT_CAPTURE_JPEG_QUALITY: f32 = 0.65;

/// Sharp capture maximum longest-edge pixel dimension (`1920px`) for dense UIs and OCR.
pub const SHARP_CAPTURE_MAX_DIM: u32 = 1920;

/// Sharp capture JPEG quality (`0.78`) balancing crisp small text against payload size.
pub const SHARP_CAPTURE_JPEG_QUALITY: f32 = 0.78;

/// Default ring-buffer capacity for [`ScreenHistoryBuffer`].
pub const DEFAULT_SCREEN_HISTORY_CAPACITY: usize = 12;

/// Default maximum frame count returned by filmstrip helpers.
pub const DEFAULT_FILMSTRIP_MAX_FRAMES: usize = 6;

/// Default live-AX near-miss click snap radius in logical points.
pub const DEFAULT_NEAR_MISS_SNAP_RADIUS_PT: f32 = 10.0;

/// Default maximum pixel width for downscaled active-window cropped captures (preserves aspect
/// ratio while keeping dense Electron/browser UI text sharp at sub-100 KB JPEG sizes).
pub const ACTIVE_WINDOW_CAPTURE_MAX_WIDTH: u32 = 1024;

/// Minimum clamped logical width (in points) for an active-window crop before falling back to
/// full-screen capture.
pub const MIN_WINDOW_CROP_WIDTH: f32 = 240.0;

/// Minimum clamped logical height (in points) for an active-window crop before falling back to
/// full-screen capture.
pub const MIN_WINDOW_CROP_HEIGHT: f32 = 160.0;

/// Maximum fraction of display area (`0.0..=1.0`) an active-window crop may cover before falling
/// back to full-screen capture.
pub const MAX_WINDOW_CROP_COVERAGE: f32 = 0.90;

/// Expansion margin (in logical points) around the active window used to include overlapping
/// higher-layer popovers, sheets, and dropdown menus without pulling in distant status items.
const POPOVER_OVERLAP_MARGIN: f32 = 40.0;

/// Captured display or active-window frame encoded as JPEG or PNG.
///
/// Use [`PngFrame::mime_type`] to inspect whether [`Self::png_bytes`] contains a JPEG or PNG
/// payload, and [`PngFrame::pixel_to_logical`] to map image pixels `(px, py)` back to global
/// logical screen coordinates `(origin_x + px / scale_factor, origin_y + py / scale_factor)`.
#[derive(Debug, Clone, PartialEq)]
pub struct PngFrame {
    pub width: u32,
    pub height: u32,
    pub scale_factor: f32,
    /// Global logical screen X origin of this frame (`0.0` for primary full-screen capture, or
    /// `crop_rect.x` for an active-window crop).
    pub origin_x: f32,
    /// Global logical screen Y origin of this frame (`0.0` for primary full-screen capture, or
    /// `crop_rect.y` for an active-window crop).
    pub origin_y: f32,
    pub png_bytes: Vec<u8>,
}

impl PngFrame {
    /// Constructs a frame anchored at logical origin `(0.0, 0.0)`.
    pub fn new(width: u32, height: u32, scale_factor: f32, png_bytes: Vec<u8>) -> Self {
        Self {
            width,
            height,
            scale_factor,
            origin_x: 0.0,
            origin_y: 0.0,
            png_bytes,
        }
    }

    /// Sets the global logical screen origin `(origin_x, origin_y)` of this frame.
    pub fn with_origin(mut self, origin_x: f32, origin_y: f32) -> Self {
        self.origin_x = origin_x;
        self.origin_y = origin_y;
        self
    }

    /// Returns the horizontal image-pixels-per-logical-point scale factor for this frame.
    pub fn scale_x(&self) -> f32 {
        if self.scale_factor.is_finite() && self.scale_factor > 0.0 {
            self.scale_factor
        } else {
            1.0
        }
    }

    /// Returns the vertical image-pixels-per-logical-point scale factor for this frame.
    pub fn scale_y(&self) -> f32 {
        self.scale_x()
    }

    /// Maps an image pixel `(px, py)` to global logical screen coordinates
    /// `(origin_x + px / scale_x(), origin_y + py / scale_y())`.
    pub fn pixel_to_logical(&self, px: f32, py: f32) -> (f32, f32) {
        (
            self.origin_x + px / self.scale_x(),
            self.origin_y + py / self.scale_y(),
        )
    }

    /// Maps an image pixel `(px, py)` to global logical screen coordinates using explicit logical
    /// frame dimensions `(logical_width, logical_height)` for exact per-axis scaling.
    pub fn pixel_to_logical_with_size(
        &self,
        px: f32,
        py: f32,
        logical_width: f32,
        logical_height: f32,
    ) -> (f32, f32) {
        let (sx, sy) = compute_rect_scale_xy(
            RectF::new(self.origin_x, self.origin_y, logical_width, logical_height),
            self.width,
            self.height,
            self.scale_x(),
        );
        (self.origin_x + px / sx, self.origin_y + py / sy)
    }

    /// Returns the MIME type of the encoded image payload by inspecting magic bytes
    /// (`"image/jpeg"` for `FF D8 FF`, otherwise `"image/png"`).
    pub fn mime_type(&self) -> &'static str {
        if self.png_bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            "image/jpeg"
        } else {
            "image/png"
        }
    }
}

/// Downsamples a raw BGRA pixel buffer (`4` bytes/pixel: `[B, G, R, A]`) into a `96x54`
/// (`5,184`-byte) 8-bit Rec.601 grayscale luma thumbnail before JPEG encoding.
pub fn compute_luma_thumb_96x54(bgra: &[u8], width: usize, height: usize) -> Option<Vec<u8>> {
    cue_core::cv_watch::LumaFrame::from_bgra(bgra, width, height).map(|f| f.pixels().to_vec())
}

/// Decodes encoded image bytes (JPEG, PNG, etc.) into a `96x54` (`5,184`-byte) 8-bit grayscale
/// luma thumbnail using real decoded pixels.
pub fn decode_image_to_luma_96x54(bytes: &[u8]) -> Option<Vec<u8>> {
    cue_core::cv_watch::decode_image_to_luma_96x54(bytes)
}

/// Draws a crisp 14px white-outlined red calibration crosshair directly into a packed BGRA
/// pixel buffer (`4` bytes/pixel: `[B, G, R, A]`) centered at `(px, py)`.
///
/// Out-of-bounds pixels are clipped safely so markers near or outside image edges never panic.
pub fn draw_red_crosshair_bgra(buf: &mut [u8], width: usize, height: usize, px: i32, py: i32) {
    let Some(expected_len) = width.checked_mul(height).and_then(|n| n.checked_mul(4)) else {
        return;
    };
    if width == 0 || height == 0 || buf.len() < expected_len {
        return;
    }

    const ARM_RADIUS: i32 = 14;
    const OUTLINE_RADIUS: i32 = ARM_RADIUS + 1;

    let set_pixel = |buf: &mut [u8], x: i32, y: i32, bgra: [u8; 4]| {
        if x < 0 || y < 0 {
            return;
        }
        let (ux, uy) = (x as usize, y as usize);
        if ux >= width || uy >= height {
            return;
        }
        let idx = (uy * width + ux) * 4;
        buf[idx..idx + 4].copy_from_slice(&bgra);
    };

    // Pass 1: white outline around both crosshair arms for high contrast on dark or light UIs.
    let white = [255u8, 255, 255, 255];
    for dy in -2..=2 {
        for dx in -OUTLINE_RADIUS..=OUTLINE_RADIUS {
            set_pixel(buf, px.saturating_add(dx), py.saturating_add(dy), white);
        }
    }
    for dy in -OUTLINE_RADIUS..=OUTLINE_RADIUS {
        for dx in -2..=2 {
            set_pixel(buf, px.saturating_add(dx), py.saturating_add(dy), white);
        }
    }

    // Pass 2: vivid red crosshair core (BGRA = [0, 0, 255, 255]).
    let red = [0u8, 0, 255, 255];
    for dy in -1..=1 {
        for dx in -ARM_RADIUS..=ARM_RADIUS {
            set_pixel(buf, px.saturating_add(dx), py.saturating_add(dy), red);
        }
    }
    for dy in -ARM_RADIUS..=ARM_RADIUS {
        for dx in -1..=1 {
            set_pixel(buf, px.saturating_add(dx), py.saturating_add(dy), red);
        }
    }
}

/// Candidate on-screen window owned by the frontmost application, in front-to-back Z-order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowCandidate {
    /// Global top-left logical bounds of the window.
    pub rect: RectF,
    /// Window layer (`0` for standard app windows, `> 0` for popovers, sheets, menus, panels).
    pub layer: i32,
}

fn rect_is_valid(r: RectF) -> bool {
    r.x.is_finite()
        && r.y.is_finite()
        && r.width.is_finite()
        && r.height.is_finite()
        && r.width > 0.0
        && r.height > 0.0
}

fn rect_union(a: RectF, b: RectF) -> RectF {
    let min_x = a.x.min(b.x);
    let min_y = a.y.min(b.y);
    let max_x = (a.x + a.width).max(b.x + b.width);
    let max_y = (a.y + a.height).max(b.y + b.height);
    RectF::new(
        min_x,
        min_y,
        (max_x - min_x).max(0.0),
        (max_y - min_y).max(0.0),
    )
}

fn rect_intersect(a: RectF, b: RectF) -> Option<RectF> {
    if !rect_is_valid(a) || !rect_is_valid(b) {
        return None;
    }
    let min_x = a.x.max(b.x);
    let min_y = a.y.max(b.y);
    let max_x = (a.x + a.width).min(b.x + b.width);
    let max_y = (a.y + a.height).min(b.y + b.height);
    let w = max_x - min_x;
    let h = max_y - min_y;
    (w > 0.0 && h > 0.0).then_some(RectF::new(min_x, min_y, w, h))
}

fn rect_intersects_expanded(anchor: RectF, candidate: RectF, margin: f32) -> bool {
    let expanded = RectF::new(
        anchor.x - margin,
        anchor.y - margin,
        anchor.width + margin * 2.0,
        anchor.height + margin * 2.0,
    );
    rect_intersect(expanded, candidate).is_some()
}

/// Validates and clamps a raw crop rectangle against `display_bounds`, returning `None`
/// (signaling full-screen fallback) when the clamped crop is smaller than
/// `MIN_WINDOW_CROP_WIDTH × MIN_WINDOW_CROP_HEIGHT` (`240×160`) or covers more than
/// `MAX_WINDOW_CROP_COVERAGE` (`90%`) of the display area.
pub fn validate_and_clamp_crop_rect(raw: RectF, display_bounds: RectF) -> Option<RectF> {
    if !rect_is_valid(raw) || !rect_is_valid(display_bounds) {
        return None;
    }
    let clamped = rect_intersect(raw, display_bounds)?;
    if clamped.width < MIN_WINDOW_CROP_WIDTH || clamped.height < MIN_WINDOW_CROP_HEIGHT {
        return None;
    }
    let display_area = (display_bounds.width as f64) * (display_bounds.height as f64);
    let crop_area = (clamped.width as f64) * (clamped.height as f64);
    if display_area <= 0.0 || (crop_area / display_area) > f64::from(MAX_WINDOW_CROP_COVERAGE) {
        return None;
    }
    Some(clamped)
}

/// Computes the validated active-window crop rectangle from a slice of candidate rects (union of
/// all valid rects, clamped to `display_bounds`, with tiny / `>90%` fallback to `None`).
pub fn compute_active_window_crop_rect(
    window_rects: &[RectF],
    display_bounds: RectF,
) -> Option<RectF> {
    let mut union: Option<RectF> = None;
    for &rect in window_rects {
        if !rect_is_valid(rect) {
            continue;
        }
        union = Some(match union {
            Some(acc) => rect_union(acc, rect),
            None => rect,
        });
    }
    validate_and_clamp_crop_rect(union?, display_bounds)
}

/// Selects the frontmost active window from a front-to-back list of same-PID [`WindowCandidate`]s,
/// unions any overlapping higher-layer popovers/sheets/menus (within `40pt` of the active window
/// so distant menu-bar status icons or unrelated background windows are excluded), clamps to
/// `display_bounds`, and returns `None` when the result is `< 240×160` or covers `> 90%` of the
/// display.
pub fn select_active_window_crop_rect(
    candidates: &[WindowCandidate],
    display_bounds: RectF,
) -> Option<RectF> {
    if !rect_is_valid(display_bounds) {
        return None;
    }

    // Prefer the frontmost standard-layer (layer == 0) window that meets the minimum crop size
    // after intersecting the display; fall back to the frontmost visible floating/panel window
    // (e.g. Spotlight / Raycast) if no standard window exists.
    let anchor_idx = candidates
        .iter()
        .position(|c| {
            c.layer == 0
                && rect_intersect(c.rect, display_bounds).is_some_and(|r| {
                    r.width >= MIN_WINDOW_CROP_WIDTH && r.height >= MIN_WINDOW_CROP_HEIGHT
                })
        })
        .or_else(|| {
            candidates.iter().position(|c| {
                c.layer >= 0
                    && rect_intersect(c.rect, display_bounds).is_some_and(|r| {
                        r.width >= MIN_WINDOW_CROP_WIDTH && r.height >= MIN_WINDOW_CROP_HEIGHT
                    })
            })
        })?;

    let anchor = candidates[anchor_idx];
    let mut union = anchor.rect;

    // Union overlapping higher-layer popovers, sheets, menus, or dialogs (and any smaller
    // front-of-anchor sheet/alert at layer == 0) that overlap the active window.
    for (idx, cand) in candidates.iter().enumerate() {
        if idx == anchor_idx || !rect_is_valid(cand.rect) {
            continue;
        }
        if cand.rect.width < 16.0 || cand.rect.height < 16.0 {
            continue;
        }
        let is_overlay =
            cand.layer > anchor.layer || (cand.layer == anchor.layer && idx < anchor_idx);
        if is_overlay && rect_intersects_expanded(anchor.rect, cand.rect, POPOVER_OVERLAP_MARGIN) {
            union = rect_union(union, cand.rect);
        }
    }

    validate_and_clamp_crop_rect(union, display_bounds)
}

/// Computes the exact image-pixels-per-logical-point scale factor (`encoded_width / logical_rect.width`)
/// for a full-screen or cropped frame so image-pixel coordinates map 1:1 back to logical screen
/// points via `origin_x + px / scale_factor`.
pub fn compute_rect_scale_factor(
    logical_rect: RectF,
    encoded_width: u32,
    encoded_height: u32,
    fallback_scale: f32,
) -> f32 {
    if encoded_width > 0 && logical_rect.width.is_finite() && logical_rect.width > 0.0 {
        let scale = encoded_width as f32 / logical_rect.width;
        if scale.is_finite() && scale > 0.0 {
            return scale;
        }
    }
    if encoded_height > 0 && logical_rect.height.is_finite() && logical_rect.height > 0.0 {
        let scale = encoded_height as f32 / logical_rect.height;
        if scale.is_finite() && scale > 0.0 {
            return scale;
        }
    }
    fallback_scale.max(1.0)
}

/// Computes exact `(scale_x, scale_y)` image-pixels-per-logical-point factors for a captured
/// frame relative to `logical_rect`.
pub fn compute_rect_scale_xy(
    logical_rect: RectF,
    encoded_width: u32,
    encoded_height: u32,
    fallback_scale: f32,
) -> (f32, f32) {
    let fallback = if fallback_scale.is_finite() && fallback_scale > 0.0 {
        fallback_scale
    } else {
        1.0
    };
    let sx = if encoded_width > 0 && logical_rect.width.is_finite() && logical_rect.width > 0.0 {
        let s = encoded_width as f32 / logical_rect.width;
        if s.is_finite() && s > 0.0 {
            s
        } else {
            fallback
        }
    } else {
        fallback
    };
    let sy = if encoded_height > 0 && logical_rect.height.is_finite() && logical_rect.height > 0.0 {
        let s = encoded_height as f32 / logical_rect.height;
        if s.is_finite() && s > 0.0 { s } else { sx }
    } else {
        sx
    };
    (sx, sy)
}

/// Computes aspect-preserving target dimensions capped at `max_width` pixels.
///
/// Images already at or below `max_width` are returned unchanged.
pub fn compute_downscaled_dimensions(
    src_width: u32,
    src_height: u32,
    max_width: u32,
) -> (u32, u32) {
    if src_width == 0 || src_height == 0 {
        return (0, 0);
    }
    if max_width == 0 || src_width <= max_width {
        return (src_width, src_height);
    }
    let dst_h = ((src_height as f64 * max_width as f64) / src_width as f64)
        .round()
        .max(1.0) as u32;
    (max_width, dst_h)
}

/// Computes aspect-preserving target dimensions capping the longest edge (`max(width, height)`)
/// at `max_dim` pixels.
///
/// Handles both landscape and portrait displays without distortion.
pub fn compute_downscaled_dimensions_max_dim(
    src_width: u32,
    src_height: u32,
    max_dim: u32,
) -> (u32, u32) {
    if src_width == 0 || src_height == 0 {
        return (0, 0);
    }
    let longest = src_width.max(src_height);
    if max_dim == 0 || longest <= max_dim {
        return (src_width, src_height);
    }
    let ratio = f64::from(max_dim) / f64::from(longest);
    let dst_w = (f64::from(src_width) * ratio).round().max(1.0) as u32;
    let dst_h = (f64::from(src_height) * ratio).round().max(1.0) as u32;
    (dst_w, dst_h)
}

/// A captured [`PngFrame`] paired with its capture timestamp in Unix epoch milliseconds.
#[derive(Debug, Clone, PartialEq)]
pub struct TimestampedFrame {
    pub timestamp_ms: u64,
    pub frame: PngFrame,
}

fn current_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Lightweight, thread-safe ring buffer storing recent timestamped desktop frames for temporal
/// visual context (filmstrips of dynamic UIs, animations, progress, or motion).
#[derive(Debug)]
pub struct ScreenHistoryBuffer {
    capacity: usize,
    frames: std::sync::Mutex<std::collections::VecDeque<TimestampedFrame>>,
}

impl Default for ScreenHistoryBuffer {
    fn default() -> Self {
        Self::with_default_capacity()
    }
}

impl ScreenHistoryBuffer {
    /// Creates a ring buffer holding at most `capacity` frames (clamped to `>= 1`).
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            frames: std::sync::Mutex::new(std::collections::VecDeque::with_capacity(cap)),
        }
    }

    /// Creates a ring buffer with [`DEFAULT_SCREEN_HISTORY_CAPACITY`] slots.
    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_SCREEN_HISTORY_CAPACITY)
    }

    /// Maximum number of frames retained in the ring buffer.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of frames currently buffered.
    pub fn len(&self) -> usize {
        self.frames.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    /// Returns `true` when no frames are buffered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Removes all buffered frames.
    pub fn clear(&self) {
        self.frames
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
    }

    /// Appends a frame stamped with the current Unix epoch millisecond timestamp, evicting the
    /// oldest frame if at capacity.
    pub fn push(&self, frame: PngFrame) -> TimestampedFrame {
        self.push_timestamped(current_epoch_ms(), frame)
    }

    /// Appends a frame with an explicit millisecond timestamp, evicting the oldest frame if at
    /// capacity.
    pub fn push_timestamped(&self, timestamp_ms: u64, frame: PngFrame) -> TimestampedFrame {
        let entry = TimestampedFrame {
            timestamp_ms,
            frame,
        };
        let mut guard = self.frames.lock().unwrap_or_else(|p| p.into_inner());
        if guard.len() >= self.capacity {
            guard.pop_front();
        }
        guard.push_back(entry.clone());
        entry
    }

    /// Returns the most recently pushed frame, if any.
    pub fn latest(&self) -> Option<TimestampedFrame> {
        self.frames
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .back()
            .cloned()
    }

    /// Returns up to `max_frames` chronological frames captured within the last `seconds` window
    /// relative to the newest frame in the buffer. When more frames fall inside the window than
    /// `max_frames`, evenly subsamples across the window while preserving the oldest and newest
    /// matching frames.
    pub fn recent_frames(&self, seconds: f32, max_frames: usize) -> Vec<TimestampedFrame> {
        if max_frames == 0 {
            return Vec::new();
        }
        let guard = self.frames.lock().unwrap_or_else(|p| p.into_inner());
        if guard.is_empty() {
            return Vec::new();
        }
        let newest_ts = guard.back().map_or(0, |f| f.timestamp_ms);
        let window_ms = if seconds.is_finite() && seconds > 0.0 {
            (f64::from(seconds) * 1000.0).round() as u64
        } else {
            0
        };
        let cutoff_ts = newest_ts.saturating_sub(window_ms);
        let eligible: Vec<&TimestampedFrame> = guard
            .iter()
            .filter(|f| f.timestamp_ms >= cutoff_ts)
            .collect();

        if eligible.len() <= max_frames {
            return eligible.into_iter().cloned().collect();
        }
        if max_frames == 1 {
            return eligible
                .last()
                .map(|f| vec![(*f).clone()])
                .unwrap_or_default();
        }

        let mut out = Vec::with_capacity(max_frames);
        let last_idx = eligible.len() - 1;
        for i in 0..max_frames {
            let idx = (i * last_idx) / (max_frames - 1);
            out.push(eligible[idx].clone());
        }
        out
    }

    /// Captures a single fast (`1280px` / q65) frame via `capture` and stores it in the ring buffer.
    pub fn capture_into(&self, capture: &dyn ScreenCapture) -> PlatformResult<TimestampedFrame> {
        let frame = capture.capture_primary_with_max_dim(
            DEFAULT_CAPTURE_MAX_WIDTH,
            DEFAULT_CAPTURE_JPEG_QUALITY,
        )?;
        Ok(self.push(frame))
    }

    /// Captures a chronological filmstrip of `count` frames spaced by `interval_ms` milliseconds
    /// at standard fast resolution (`1280px` / q65), storing each frame into the ring buffer.
    pub fn capture_filmstrip(
        &self,
        capture: &dyn ScreenCapture,
        count: usize,
        interval_ms: u64,
    ) -> PlatformResult<Vec<TimestampedFrame>> {
        let n = count.clamp(1, self.capacity.max(1));
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if i > 0 && interval_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(interval_ms));
            }
            out.push(self.capture_into(capture)?);
        }
        Ok(out)
    }
}

/// Text recognized on screen by on-device OCR, mapped into global logical display coordinates.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OcrLabel {
    pub text: String,
    /// Bounding box in top-left global logical screen points.
    pub bounds: RectF,
    /// Recognition confidence in `0.0..=1.0`.
    pub confidence: f32,
}

/// Converts a Vision-style normalized bounding box (`origin` at bottom-left, values in `0.0..=1.0`)
/// into a top-left global logical screen [`RectF`] for `frame`.
pub fn vision_normalized_bbox_to_logical(
    norm_x: f64,
    norm_y: f64,
    norm_w: f64,
    norm_h: f64,
    frame: &PngFrame,
) -> RectF {
    let fw = f64::from(frame.width);
    let fh = f64::from(frame.height);
    let px_x = (norm_x.clamp(0.0, 1.0) * fw) as f32;
    let px_y = ((1.0 - (norm_y + norm_h).clamp(0.0, 1.0)) * fh) as f32;
    let px_w = (norm_w.clamp(0.0, 1.0) * fw) as f32;
    let px_h = (norm_h.clamp(0.0, 1.0) * fh) as f32;
    let (lx1, ly1) = frame.pixel_to_logical(px_x, px_y);
    let (lx2, ly2) = frame.pixel_to_logical(px_x + px_w, px_y + px_h);
    RectF::new(lx1, ly1, (lx2 - lx1).max(0.0), (ly2 - ly1).max(0.0))
}

fn is_ocr_word_boundary(text: &str, byte_idx: usize) -> bool {
    let before = text[..byte_idx].chars().next_back();
    let after = text[byte_idx..].chars().next();
    match (before, after) {
        (Some(b), Some(a)) => !(b.is_alphanumeric() && a.is_alphanumeric()),
        _ => true,
    }
}

fn ocr_match_tier_and_rank(
    clean_text: &str,
    clean_query: &str,
    query_lower: &str,
) -> Option<(u8, i32)> {
    let text_lower = clean_text.to_lowercase();
    let has_word_boundary = contains_at_word_boundary(&text_lower, query_lower);
    let word_count = clean_text.split_whitespace().count();
    let text_chars = clean_text.chars().count();
    let query_chars = clean_query.chars().count();

    if let Some(m) = match_ax_control_label(clean_text, clean_query) {
        return match m {
            AxLabelMatch::Exact => Some((3, 100)),
            AxLabelMatch::Normalized => Some((3, 95)),
            AxLabelMatch::StrippedGlyph => Some((3, 90)),
            AxLabelMatch::CompositeSegment => {
                if has_word_boundary && text_chars <= query_chars + 4 {
                    Some((3, 85))
                } else if word_count <= 4 {
                    Some((2, 70))
                } else {
                    Some((1, 40))
                }
            }
            AxLabelMatch::TruncatedPrefix => {
                if has_word_boundary && text_chars <= query_chars + 4 {
                    Some((3, 85))
                } else if word_count <= 4 {
                    Some((2, 65))
                } else {
                    Some((1, 35))
                }
            }
        };
    }

    if !has_word_boundary {
        return None;
    }

    // Tier 1: tight standalone label (at most 4 extra chars around a word-boundary match).
    if text_chars <= query_chars + 4 {
        Some((3, 85))
    // Tier 2: short phrase match (up to 4 words on word boundaries).
    } else if word_count <= 4 {
        Some((2, 50))
    // Tier 3: substring inside a longer sentence (> 4 words), only used as a last resort.
    } else {
        Some((1, 25))
    }
}

/// Finds the best matching [`OcrLabel`] for `query` from a pre-extracted list of OCR labels,
/// optionally preferring matches whose center lies inside `within_bounds` (e.g. the active
/// window's logical bounds).
///
/// Match quality is tiered so standalone labels beat short phrases, which in turn beat
/// substrings inside longer sentences:
/// - Tier 1: exact/normalized/glyph-stripped match, or tight standalone label
///   (`text.chars().count() <= query.chars().count() + 4` on word boundaries).
/// - Tier 2: short phrase match (`<= 4` words on word boundaries).
/// - Tier 3: word-boundary substring inside a longer sentence (`> 4` words).
pub fn find_ocr_label_in_list_in_bounds<'a>(
    labels: &'a [OcrLabel],
    query: &str,
    within_bounds: Option<RectF>,
) -> Option<&'a OcrLabel> {
    let clean_query = sanitize_ax_label_text(query);
    if clean_query.is_empty() {
        return None;
    }
    let query_lower = clean_query.to_lowercase();
    let valid_bounds = within_bounds.filter(|r| !r.is_empty() && rect_is_valid(*r));

    let mut best: Option<(bool, u8, i32, i32, f32, &'a OcrLabel)> = None;
    for label in labels {
        if label.bounds.is_empty() || !rect_is_valid(label.bounds) {
            continue;
        }
        let clean_text = sanitize_ax_label_text(&label.text);
        if clean_text.is_empty() {
            continue;
        }
        let Some((tier, sub_rank)) =
            ocr_match_tier_and_rank(&clean_text, &clean_query, &query_lower)
        else {
            continue;
        };

        let (cx, cy) = label.bounds.center();
        let in_bounds = valid_bounds.is_some_and(|r| r.contains(cx, cy));
        let conf_bucket = (label.confidence.clamp(0.0, 1.0) * 100.0).round() as i32;
        let area = label.bounds.width * label.bounds.height;
        let key = (in_bounds, tier, sub_rank, conf_bucket);
        let better = match best {
            None => true,
            Some((b_in, b_tier, b_rank, b_conf, b_area, _)) => {
                let best_key = (b_in, b_tier, b_rank, b_conf);
                key > best_key || (key == best_key && area < b_area)
            }
        };
        if better {
            best = Some((in_bounds, tier, sub_rank, conf_bucket, area, label));
        }
    }

    best.map(|(_, _, _, _, _, label)| label)
}

/// Finds the best matching [`OcrLabel`] for `query` from a pre-extracted list of OCR labels.
///
/// Prefers standalone label matches over short phrases and substrings embedded in longer
/// sentences, then higher confidence and tighter bounding boxes.
pub fn find_ocr_label_in_list<'a>(labels: &'a [OcrLabel], query: &str) -> Option<&'a OcrLabel> {
    find_ocr_label_in_list_in_bounds(labels, query, None)
}

/// Runs on-device OCR over `frame` and returns all recognized text labels with logical screen
/// bounding boxes.
///
/// - **macOS**: uses native `Vision.framework` (`VNRecognizeTextRequest`) in-process.
/// - **Windows / Linux**: returns an empty list (stub for cross-platform parity).
pub fn ocr_all_labels(frame: &PngFrame) -> Vec<OcrLabel> {
    if frame.png_bytes.is_empty() || frame.width == 0 || frame.height == 0 {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    {
        macos::ocr_all_labels(frame)
    }
    #[cfg(target_os = "windows")]
    {
        windows::ocr_all_labels(frame)
    }
    #[cfg(target_os = "linux")]
    {
        linux::ocr_all_labels(frame)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Runs on-device OCR over `frame` and returns the logical screen bounding box of the best
/// matching text label for `query`, optionally preferring matches whose center lies inside
/// `within_bounds` (such as the active window's bounds).
pub fn ocr_find_label_in_rect(
    frame: &PngFrame,
    query: &str,
    within_bounds: Option<RectF>,
) -> Option<RectF> {
    if sanitize_ax_label_text(query).is_empty() {
        return None;
    }
    let labels = ocr_all_labels(frame);
    find_ocr_label_in_list_in_bounds(&labels, query, within_bounds).map(|l| l.bounds)
}

/// Runs on-device OCR over `frame` and returns the logical screen bounding box of the best
/// matching text label for `query`, if found.
pub fn ocr_find_label(frame: &PngFrame, query: &str) -> Option<RectF> {
    ocr_find_label_in_rect(frame, query, None)
}

/// Computes the exact image-pixels-per-logical-point scale factor (`encoded_width / logical_width`)
/// for a captured frame so image-pixel coordinates map 1:1 back to logical screen points.
///
/// Unlike display backing scale factors, this value may be `< 1.0` when a screenshot is
/// downscaled below the logical display width (e.g. `1280 / 1512 ≈ 0.8466`).
pub fn compute_capture_scale_factor(
    display: &DisplayBounds,
    encoded_width: u32,
    encoded_height: u32,
) -> f32 {
    compute_rect_scale_factor(
        display.bounds,
        encoded_width,
        encoded_height,
        display.scale_factor,
    )
}

/// Reads `(width, height)` from a JPEG byte stream by scanning for a Start-Of-Frame
/// (`SOF0`/`SOF2` and other standard `SOF*`) marker without decoding pixel data.
pub fn parse_jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    while i < bytes.len() {
        if bytes[i] != 0xFF {
            return None;
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        let marker = bytes[i];
        i += 1;

        match marker {
            // Byte-stuffing, TEM, RST0..RST7, or repeated SOI have no length field.
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            // EOI or Start-Of-Scan reached before any SOF header.
            0xD9 | 0xDA => return None,
            _ => {}
        }

        if i + 2 > bytes.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > bytes.len() {
            return None;
        }

        // Standard Start-Of-Frame markers (SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15).
        let is_sof = matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF);
        if is_sof {
            if seg_len < 7 {
                return None;
            }
            let height = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]) as u32;
            let width = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
            return (width > 0 && height > 0).then_some((width, height));
        }

        i += seg_len;
    }
    None
}

/// Reads `(width, height)` from either a PNG (`IHDR`) or JPEG (`SOF0`/`SOF2`) header
/// without decoding pixel data.
pub fn parse_image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    geometry::parse_png_dimensions(bytes).or_else(|| parse_jpeg_dimensions(bytes))
}

/// Reads `(width, height)` from a captured frame header (supports both PNG `IHDR` and
/// JPEG `SOF0`/`SOF2` markers without decoding pixel data).
pub fn parse_png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    parse_image_dimensions(bytes)
}

/// Metadata for the currently focused application.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AppInfo {
    pub name: String,
    pub bundle_id: Option<String>,
    pub pid: Option<u32>,
}

/// Compact accessibility node for SWM-Lite, semantic web DOM grounding, and click targeting.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AxNode {
    /// Ephemeral snapshot handle used for direct native AX actions and Set-of-Marks badges.
    #[serde(default)]
    pub id: u32,
    pub role: String,
    /// Optional AX subrole (e.g. `AXSearchField`, `AXSecureTextField`, `AXLandmarkMain`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subrole: Option<String>,
    pub title: String,
    pub value: Option<String>,
    /// Optional input placeholder (`AXPlaceholderValue`), useful for form & payment detection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    /// Optional URL (`AXURL` / `AXDocument`) on `AXWebArea` or `AXLink` nodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Optional HTML DOM identifier (`AXDOMIdentifier`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dom_id: Option<String>,
    pub bounds: RectF,
    pub enabled: bool,
    pub focused: bool,
    /// `true` when this element belongs to a popup, sheet, dialog, or menu overlay so label
    /// matching and click snapping prioritize active overlays over background window rows.
    #[serde(default)]
    pub in_popup: bool,
    /// Cached native AX action names supported by this element (e.g. `AXPress`, `AXScrollToVisible`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actions: Vec<String>,
    pub children: Vec<AxNode>,
}

/// Returns `true` when an accessibility role or subrole represents a transient overlay container
/// (popover, sheet, dialog, or menu) whose descendants should be tagged with `in_popup = true`.
pub fn is_popup_container_role(role: &str, subrole: Option<&str>) -> bool {
    if matches!(role, "AXPopover" | "AXSheet" | "AXDialog" | "AXMenu") {
        return true;
    }
    subrole.is_some_and(|sr| {
        matches!(
            sr,
            "AXDialog" | "AXSystemDialog" | "AXSheet" | "AXPopover" | "AXFloatingWindow"
        )
    })
}

fn is_datetime_punctuation_separator(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| matches!(c, '/' | ':' | ',' | '-' | '.' | '\u{2013}' | '\u{2014}'))
}

/// Formats a compact, structured summary of an `AXDateTimeArea`'s child segments (such as month,
/// day, year, hour, minute, AM/PM) so planners can inspect and target structured date/time inputs.
pub fn format_datetime_area_summary(children: &[AxNode]) -> Option<String> {
    fn collect_segments(nodes: &[AxNode], parts: &mut Vec<String>) {
        for child in nodes {
            let val = child
                .value
                .as_deref()
                .map(sanitize_ax_label_text)
                .filter(|v| !v.is_empty());
            let label = sanitize_ax_label_text(&child.title);
            if child.role == "AXStaticText"
                && label.is_empty()
                && val
                    .as_deref()
                    .is_some_and(is_datetime_punctuation_separator)
            {
                continue;
            }
            if child.role == "AXStaticText"
                && val.is_none()
                && is_datetime_punctuation_separator(&label)
            {
                continue;
            }
            let subrole = child
                .subrole
                .as_deref()
                .map(sanitize_ax_label_text)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("AXTextField"));
            match (label.is_empty(), subrole, val) {
                (false, _, Some(v)) if label.eq_ignore_ascii_case(&v) => parts.push(v),
                (false, _, Some(v)) => parts.push(format!("{label}={v}")),
                (true, Some(sr), Some(v)) => {
                    let short_sr = sr.strip_prefix("AX").unwrap_or(&sr);
                    parts.push(format!("{short_sr}={v}"));
                }
                (true, None, Some(v)) => parts.push(v),
                (false, _, None)
                    if !matches!(
                        child.role.as_str(),
                        "AXIncrementor" | "AXButton" | "AXGroup"
                    ) =>
                {
                    parts.push(label);
                }
                _ => {
                    if !child.children.is_empty() {
                        collect_segments(&child.children, parts);
                    }
                }
            }
        }
    }

    let mut parts = Vec::new();
    collect_segments(children, &mut parts);
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(", "))
    }
}

/// Minimum width and height (in logical points/pixels) for an unlabeled interactive control
/// (such as an icon-only button or link) to be retained in AX snapshots.
pub const MIN_UNLABELED_INTERACTIVE_SIZE: f32 = 8.0;

fn rects_intersect_valid(a: RectF, b: RectF) -> bool {
    rect_is_valid(a)
        && rect_is_valid(b)
        && a.x < b.right()
        && a.right() > b.x
        && a.y < b.bottom()
        && a.bottom() > b.y
}

/// Returns `true` when `role` is an interactive control (input, slider, button, link, menu,
/// toggle, or date/time picker) that should be retained in accessibility snapshots whenever it
/// has valid on-screen bounds, even if it has no explicit title or placeholder.
pub fn is_unlabeled_interactive_input_role(role: &str) -> bool {
    matches!(
        role,
        "AXTextField"
            | "AXTextArea"
            | "AXSearchField"
            | "AXSlider"
            | "AXComboBox"
            | "AXPopUpButton"
            | "AXCheckBox"
            | "AXRadioButton"
            | "AXDateTimeArea"
            | "AXButton"
            | "AXLink"
            | "AXMenuButton"
            | "AXSwitch"
            | "ControlType.Button"
            | "Button"
            | "ControlType.Hyperlink"
            | "Hyperlink"
            | "ControlType.SplitButton"
            | "SplitButton"
            | "ControlType.MenuItem"
            | "ControlType.CheckBox"
            | "CheckBox"
            | "ControlType.RadioButton"
            | "RadioButton"
            | "ControlType.ComboBox"
            | "ComboBox"
            | "ControlType.Edit"
            | "Edit"
            | "ControlType.Slider"
            | "Slider"
            | "push button"
            | "toggle button"
            | "menu button"
            | "link"
            | "check box"
            | "radio button"
            | "combo box"
            | "slider"
            | "text"
            | "entry"
            | "password text"
    )
}

fn is_slider_role(role: &str) -> bool {
    matches!(
        role,
        "AXSlider" | "ControlType.Slider" | "Slider" | "slider"
    )
}

/// Returns `true` when `node` is an interactive control with valid on-screen bounds
/// (`width >= 8.0 && height >= 8.0`, or major axis `>= 8.0` for thin slider tracks)
/// that must be retained in snapshots and semantic web projections even when unlabeled.
pub fn should_retain_unlabeled_interactive_node(node: &AxNode) -> bool {
    if !is_unlabeled_interactive_input_role(&node.role)
        || node.bounds.is_empty()
        || !rect_is_valid(node.bounds)
    {
        return false;
    }
    if is_slider_role(&node.role) {
        node.bounds.width.max(node.bounds.height) >= MIN_UNLABELED_INTERACTIVE_SIZE
    } else {
        node.bounds.width >= MIN_UNLABELED_INTERACTIVE_SIZE
            && node.bounds.height >= MIN_UNLABELED_INTERACTIVE_SIZE
    }
}

/// Like [`should_retain_unlabeled_interactive_node`], and also requires `node.bounds` to
/// intersect `container_bounds` when a valid visible window/screen rect is provided.
pub fn should_retain_unlabeled_interactive_node_in_bounds(
    node: &AxNode,
    container_bounds: Option<RectF>,
) -> bool {
    if !should_retain_unlabeled_interactive_node(node) {
        return false;
    }
    match container_bounds {
        Some(bounds) if rect_is_valid(bounds) => rects_intersect_valid(node.bounds, bounds),
        _ => true,
    }
}

/// Returns a clean, generic fallback title for an unlabeled interactive role when the OS
/// provides no `AXTitle`, `AXDescription`, `AXHelp`, `AXPlaceholderValue`, `AXValue`, or
/// `AXRoleDescription`.
pub fn unlabeled_interactive_fallback_label(role: &str) -> Option<&'static str> {
    match role {
        "AXTextField" | "ControlType.Edit" | "Edit" | "text" | "entry" | "password text" => {
            Some("text field")
        }
        "AXTextArea" => Some("text area"),
        "AXSearchField" => Some("search field"),
        "AXSlider" | "ControlType.Slider" | "Slider" | "slider" => Some("slider"),
        "AXComboBox" | "ControlType.ComboBox" | "ComboBox" | "combo box" => Some("combo box"),
        "AXPopUpButton" => Some("pop-up button"),
        "AXCheckBox" | "ControlType.CheckBox" | "CheckBox" | "check box" => Some("check box"),
        "AXRadioButton" | "ControlType.RadioButton" | "RadioButton" | "radio button" => {
            Some("radio button")
        }
        "AXDateTimeArea" => Some("date time"),
        "AXButton" | "ControlType.Button" | "Button" | "push button" | "toggle button" => {
            Some("button")
        }
        "AXLink" | "ControlType.Hyperlink" | "Hyperlink" | "link" => Some("link"),
        "AXMenuButton" | "ControlType.SplitButton" | "SplitButton" | "menu button" => {
            Some("menu button")
        }
        "ControlType.MenuItem" => Some("menu item"),
        "AXSwitch" => Some("switch"),
        _ => None,
    }
}

/// Classifies whether an accessibility element's role, subrole, or role description represents a
/// masked password / secure text input.
pub fn is_secure_text_ax_element(
    role: Option<&str>,
    subrole: Option<&str>,
    role_description: Option<&str>,
) -> bool {
    if role.is_some_and(|r| r.eq_ignore_ascii_case("AXSecureTextField"))
        || subrole.is_some_and(|s| s.eq_ignore_ascii_case("AXSecureTextField"))
    {
        return true;
    }
    role_description.is_some_and(|desc| {
        let lower = desc.to_ascii_lowercase();
        lower.contains("secure") || lower.contains("password")
    })
}

/// Returns `true` when an `AXPress` action that reported success left a stateful toggle control's
/// `AXValue` unchanged, indicating that a physical mouse click fallback at the control's center
/// should be attempted once.
///
/// Regular push buttons (which expose no boolean/numeric toggle `AXValue`) return `false` so
/// responsive buttons are never double-clicked.
pub fn should_fallback_click_after_ax_press(
    role: Option<&str>,
    before_value: Option<&str>,
    after_value: Option<&str>,
) -> bool {
    let Some(role) = role else {
        return false;
    };
    let Some(before) = before_value.map(str::trim).filter(|v| !v.is_empty()) else {
        return false;
    };
    let unchanged = after_value
        .map(str::trim)
        .is_some_and(|after| after == before);
    if !unchanged {
        return false;
    }
    let role_lower = role.to_ascii_lowercase();
    let stripped = role_lower.strip_prefix("ax").unwrap_or(role_lower.as_str());
    let stripped = stripped.strip_prefix("controltype.").unwrap_or(stripped);
    match stripped {
        "checkbox" | "radiobutton" | "switch" => true,
        "button" | "togglebutton" => matches!(
            before.to_ascii_lowercase().as_str(),
            "0" | "1" | "true" | "false"
        ),
        _ => false,
    }
}

/// Verifies whether an `AxAction::SetValue` write actually took effect by checking the immediate
/// `AXValue` readback. Returns `false` when a non-empty write produced a missing or mismatched
/// readback so callers fall back to focus + select-all + keyboard typing.
///
/// Masked password fields (`AXSecureTextField`) are exempt because the OS intentionally hides or
/// masks their `AXValue` on readback.
pub fn verify_ax_set_value_readback(
    expected: &str,
    readback: Option<&str>,
    role: Option<&str>,
    subrole: Option<&str>,
) -> bool {
    let is_secure = role.is_some_and(|r| r.eq_ignore_ascii_case("AXSecureTextField"))
        || subrole.is_some_and(|s| s.eq_ignore_ascii_case("AXSecureTextField"));
    if is_secure || expected.is_empty() {
        return true;
    }
    match readback {
        Some(actual) => actual == expected || actual.contains(expected),
        None => false,
    }
}

/// Formats an `AXSlider` value together with its optional `AXMinValue` / `AXMaxValue` bounds
/// into a compact string for `AxNode.value`, e.g. `"val=-94 (min=-100, max=100)"`.
///
/// When both `min_value` and `max_value` are absent, returns the plain sanitized value so callers
/// that only expect raw values remain unaffected.
pub fn format_slider_value(
    value: Option<&str>,
    min_value: Option<&str>,
    max_value: Option<&str>,
) -> Option<String> {
    let val = value.map(sanitize_ax_label_text).filter(|s| !s.is_empty());
    let min = min_value
        .map(sanitize_ax_label_text)
        .filter(|s| !s.is_empty());
    let max = max_value
        .map(sanitize_ax_label_text)
        .filter(|s| !s.is_empty());

    match (val, min, max) {
        (Some(v), Some(lo), Some(hi)) => Some(format!("val={v} (min={lo}, max={hi})")),
        (Some(v), Some(lo), None) => Some(format!("val={v} (min={lo})")),
        (Some(v), None, Some(hi)) => Some(format!("val={v} (max={hi})")),
        (Some(v), None, None) => Some(v),
        (None, Some(lo), Some(hi)) => Some(format!("min={lo}, max={hi}")),
        (None, Some(lo), None) => Some(format!("min={lo}")),
        (None, None, Some(hi)) => Some(format!("max={hi}")),
        (None, None, None) => None,
    }
}

/// Alias for [`AxNode`] used by semantic web DOM & safety grounding consumers.
pub type AccessibilityNode = AxNode;

/// Native accessibility attribute used to unlock a browser's live web DOM tree on macOS.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum BrowserAxUnlockAttribute {
    /// `AXManualAccessibility` for Chromium & Electron browsers/apps.
    ManualAccessibility,
    /// `AXEnhancedUserInterface` for Gecko (Firefox/Zen) and WebKit (Safari/Orion) browsers.
    EnhancedUserInterface,
}

impl BrowserAxUnlockAttribute {
    /// Returns the macOS Accessibility attribute name to set to `kCFBooleanTrue`.
    pub const fn as_ax_attribute(self) -> &'static str {
        match self {
            Self::ManualAccessibility => "AXManualAccessibility",
            Self::EnhancedUserInterface => "AXEnhancedUserInterface",
        }
    }
}

/// Selects the macOS Accessibility DOM unlock attribute for a browser or Electron application.
///
/// Returns `None` for standard native apps (such as Finder or Terminal) so window managers and
/// non-browser apps are not unnecessarily toggled.
pub fn browser_ax_unlock_attribute(
    app_name: &str,
    bundle_id: Option<&str>,
) -> Option<BrowserAxUnlockAttribute> {
    let lower_name = app_name.trim().to_ascii_lowercase();
    let lower_bid = bundle_id.map(|b| b.trim().to_ascii_lowercase());

    let is_webkit_or_gecko = matches!(
        lower_name.as_str(),
        "safari"
            | "safari technology preview"
            | "firefox"
            | "firefox developer edition"
            | "firefox nightly"
            | "zen"
            | "zen browser"
            | "waterfox"
            | "librewolf"
            | "floorp"
            | "tor browser"
            | "orion"
    ) || lower_bid.as_deref().is_some_and(|b| {
        b.starts_with("com.apple.safari")
            || b.starts_with("org.mozilla.firefox")
            || b.starts_with("org.mozilla.nightly")
            || b.contains("zen-browser")
            || b.contains("waterfox")
            || b.contains("librewolf")
            || b.contains("floorp")
            || b.starts_with("org.torproject.torbrowser")
            || b.starts_with("com.kagi.kagimacos")
    });

    if is_webkit_or_gecko {
        return Some(BrowserAxUnlockAttribute::EnhancedUserInterface);
    }

    let is_chromium_or_electron = matches!(
        lower_name.as_str(),
        "google chrome"
            | "google chrome canary"
            | "google chrome beta"
            | "chromium"
            | "arc"
            | "dia"
            | "brave"
            | "brave browser"
            | "microsoft edge"
            | "vivaldi"
            | "opera"
            | "aere"
            | "aere browser"
            | "electron"
            | "slack"
            | "code"
            | "visual studio code"
            | "cursor"
            | "notion"
            | "discord"
            | "figma"
            | "linear"
            | "obsidian"
            | "spotify"
    ) || lower_bid.as_deref().is_some_and(|b| {
        b.starts_with("com.google.chrome")
            || b.starts_with("org.chromium.chromium")
            || b.starts_with("company.thebrowser.")
            || b.starts_with("com.brave.browser")
            || b.starts_with("com.microsoft.edgemac")
            || b.starts_with("com.vivaldi.vivaldi")
            || b.starts_with("com.operasoftware.opera")
            || b.starts_with("com.aere.browser")
            || b.starts_with("dev.aere.browser")
            || b.starts_with("ai.aere.browser")
            || b.starts_with("com.tinyspeck.slackmacgap")
            || b.starts_with("com.microsoft.vscode")
            || b.starts_with("com.todesktop.")
            || b.starts_with("notion.id")
            || b.starts_with("com.hnc.discord")
            || b.starts_with("com.figma.desktop")
            || b.starts_with("com.linear")
            || b.starts_with("md.obsidian")
            || b.starts_with("com.spotify.client")
    });

    if is_chromium_or_electron {
        return Some(BrowserAxUnlockAttribute::ManualAccessibility);
    }

    None
}

/// Normalizes a raw browser URL extracted from `AXURL`, `AXDocument`, address bar `AXValue`,
/// or AppleScript output, filtering out empty strings, `"missing value"`, and non-URL text.
pub fn normalize_browser_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "missing value" {
        return None;
    }
    if trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("file://")
    {
        return Some(trimmed.to_string());
    }
    None
}

/// Returns `true` if `ch` is an invisible zero-width formatting character that should be stripped
/// from accessibility labels.
const fn is_invisible_ax_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}' | '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}'
    )
}

/// Returns `true` if `ch` is a Unicode space variant that should normalize to an ASCII space.
const fn is_unicode_space(ch: char) -> bool {
    matches!(
        ch,
        '\u{00A0}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}'
    )
}

/// Returns `true` if `ch` is a decorative Unicode arrow, chevron, disclosure triangle, or bullet
/// glyph commonly attached to button/menu labels (e.g. `"Submit ↗"`, `"Next →"`, `"More ▾"`).
///
/// Functional math and punctuation symbols (`+`, `-`, `×`, `÷`, `=`, `?`, `!`, `/`) are preserved.
pub const fn is_decorative_ax_glyph(ch: char) -> bool {
    matches!(
        ch,
        '\u{2190}'..='\u{21FF}'
            | '\u{25B2}'..='\u{25C5}'
            | '\u{2794}'..='\u{27BF}'
            | '\u{2900}'..='\u{297F}'
            | '\u{2B00}'..='\u{2BFF}'
            | '‹'
            | '›'
            | '«'
            | '»'
            | '⟨'
            | '⟩'
            | '⌄'
            | '⌃'
            | '❯'
            | '❮'
            | '‣'
            | '•'
            | '◦'
            | '\u{FE0E}'
            | '\u{FE0F}'
    )
}

/// Cleans an accessibility label by removing invisible zero-width formatting characters and
/// normalizing Unicode spaces (such as NBSP) to ASCII spaces while preserving visible text.
pub fn sanitize_ax_label_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if is_invisible_ax_char(ch) {
            continue;
        }
        if is_unicode_space(ch) {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out.trim().to_string()
}

/// Returns `true` if `ch` is a Unicode dash or minus variant commonly used in native date/time
/// ranges or numeric labels that should normalize to an ASCII hyphen `-`.
const fn is_unicode_dash(ch: char) -> bool {
    matches!(
        ch,
        '\u{2010}' // hyphen
            | '\u{2011}' // non-breaking hyphen
            | '\u{2012}' // figure dash
            | '\u{2013}' // en dash
            | '\u{2014}' // em dash
            | '\u{2015}' // horizontal bar
            | '\u{2212}' // minus sign
    )
}

/// Collapses an optional space between an ASCII digit and a standalone `am`/`pm` meridiem suffix
/// (e.g. `"11:00 pm"` -> `"11:00pm"`) so native OS time labels using narrow NBSP (`11:00\u{202F}PM`)
/// match ASCII model outputs with or without a space (`11:00PM` or `11:00 PM`).
fn normalize_meridiem_spacing(collapsed_lower: &str) -> String {
    let bytes = collapsed_lower.as_bytes();
    let mut out = String::with_capacity(collapsed_lower.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b' '
            && i > 0
            && bytes[i - 1].is_ascii_digit()
            && i + 2 < bytes.len()
            && matches!(&bytes[i + 1..i + 3], b"am" | b"pm")
        {
            let after_meridiem = collapsed_lower[i + 3..].chars().next();
            if after_meridiem.is_none_or(|c| !c.is_alphabetic()) {
                i += 1;
                continue;
            }
        }
        let ch = collapsed_lower[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn normalize_ax_label_preserving_glyphs(raw: &str) -> String {
    let cleaned: String = sanitize_ax_label_text(raw)
        .to_lowercase()
        .replace('…', "...")
        .chars()
        .map(|ch| if is_unicode_dash(ch) { '-' } else { ch })
        .collect();
    let mut trimmed = cleaned.trim().to_string();
    while trimmed.ends_with("...") {
        trimmed.truncate(trimmed.len() - 3);
        trimmed = trimmed.trim_end().to_string();
    }
    let trimmed = trimmed.trim_start_matches('&').trim();
    let collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    normalize_meridiem_spacing(&collapsed)
}

/// Normalizes an accessibility control label for fuzzy lookup: strips zero-width characters,
/// decorative Unicode arrows/chevrons/disclosure glyphs (`↗`, `→`, `←`, `▾`, `▸`, `›`, etc.),
/// trailing ellipses (`…` / `...`), and leading `&` accelerators, lowercases, and collapses
/// whitespace.
pub fn normalize_ax_control_label(raw: &str) -> String {
    let mut stripped = String::with_capacity(raw.len());
    for ch in sanitize_ax_label_text(raw).chars() {
        if is_decorative_ax_glyph(ch) {
            stripped.push(' ');
        } else {
            stripped.push(ch);
        }
    }
    normalize_ax_label_preserving_glyphs(&stripped)
}

fn is_macos_shortcut_symbol(ch: char) -> bool {
    matches!(
        ch,
        '⌘' | '⇧' | '⌥' | '⌃' | '⌫' | '⌦' | '↩' | '⏎' | '⎋' | '⇥' | '␣'
    )
}

fn is_text_shortcut_token(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    if let Some((prefix, rest)) = lower.split_once('+') {
        if rest.is_empty() {
            return false;
        }
        return matches!(
            prefix,
            "ctrl"
                | "control"
                | "cmd"
                | "command"
                | "alt"
                | "opt"
                | "option"
                | "shift"
                | "super"
                | "meta"
                | "win"
        );
    }
    false
}

/// Strips trailing keyboard shortcut suffixes from menu or button labels, such as
/// `"Settings ⌘,"`, `"Paste ⇧⌘V"`, `"Save Ctrl+S"`, or `"Find (Cmd+F)"`.
pub fn strip_trailing_shortcut_suffix(raw: &str) -> String {
    let cleaned = sanitize_ax_label_text(raw);
    if cleaned.is_empty() {
        return String::new();
    }

    let mut tokens: Vec<&str> = cleaned.split_whitespace().collect();
    while tokens.len() > 1 {
        let last = tokens[tokens.len() - 1];
        let unwrapped = last.trim_matches(|c| matches!(c, '(' | ')' | '[' | ']'));
        let has_mac_glyph = unwrapped.chars().any(is_macos_shortcut_symbol);
        let is_text_chord = is_text_shortcut_token(unwrapped);
        if has_mac_glyph || is_text_chord {
            tokens.pop();
        } else {
            break;
        }
    }
    tokens.join(" ")
}

/// Match quality returned by [`match_ax_control_label`], ordered from weakest to strongest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AxLabelMatch {
    /// Matched an ellipsis-truncated label prefix (e.g. `"Fix the men..."` vs `"Fix the menu bar"`).
    TruncatedPrefix,
    /// Matched a segment inside a composite label (e.g. `"Dates: Choose dates"` vs `"Choose dates"`).
    CompositeSegment,
    /// Matched after stripping decorative Unicode arrow/chevron glyphs, shortcut suffixes, or
    /// known address-bar aliases.
    StrippedGlyph,
    /// Matched after collapsing whitespace, trailing ellipsis, and `&` accelerator.
    Normalized,
    /// Matched verbatim (case-insensitive, trimmed, invisible chars stripped).
    Exact,
}

fn split_composite_segments(label: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    for part in label.split([':', '|', '—', '–']) {
        let t = part.trim();
        if !t.is_empty() {
            segments.push(t);
        }
    }
    if label.contains(" - ") {
        for part in label.split(" - ") {
            let t = part.trim();
            if !t.is_empty() {
                segments.push(t);
            }
        }
    }
    segments
}

fn has_trailing_ellipsis(raw: &str) -> bool {
    let trimmed = raw.trim_end();
    trimmed.ends_with('…') || trimmed.ends_with("...")
}

fn truncated_prefix_matches(truncated_raw: &str, full_raw: &str) -> bool {
    if !has_trailing_ellipsis(truncated_raw) {
        return false;
    }
    let prefix = normalize_ax_control_label(truncated_raw);
    let full = normalize_ax_control_label(full_raw);
    prefix.chars().count() >= 4 && full.len() > prefix.len() && full.starts_with(&prefix)
}

fn is_single_char_minus_equivalent(s: &str) -> bool {
    matches!(s, "-" | "\u{2212}" | "\u{2013}")
}

/// Matches a visible accessibility label against a requested control label.
///
/// Prefers exact case-insensitive matches first, then normalized whitespace/ellipsis/accelerator
/// matches, then stripped decorative Unicode glyphs and trailing shortcut suffixes (`Settings ⌘,`,
/// `Save Ctrl+S`), then composite segments (`"Dates: Choose dates"` -> `"Choose dates"`), and
/// finally ellipsis-truncated prefixes (`"Fix the men..."`).
pub fn match_ax_control_label(visible: &str, needle: &str) -> Option<AxLabelMatch> {
    let v_clean = sanitize_ax_label_text(visible);
    let n_clean = sanitize_ax_label_text(needle);
    if v_clean.is_empty() || n_clean.is_empty() {
        return None;
    }
    if v_clean.eq_ignore_ascii_case(&n_clean) || v_clean.to_lowercase() == n_clean.to_lowercase() {
        return Some(AxLabelMatch::Exact);
    }

    if is_single_char_minus_equivalent(&v_clean) && is_single_char_minus_equivalent(&n_clean) {
        return Some(AxLabelMatch::Normalized);
    }

    let v_norm = normalize_ax_label_preserving_glyphs(&v_clean);
    let n_norm = normalize_ax_label_preserving_glyphs(&n_clean);
    if !v_norm.is_empty() && v_norm == n_norm {
        return Some(AxLabelMatch::Normalized);
    }

    let v_no_shortcut = strip_trailing_shortcut_suffix(&v_clean);
    let n_no_shortcut = strip_trailing_shortcut_suffix(&n_clean);

    let v_stripped = normalize_ax_control_label(&v_no_shortcut);
    let n_stripped = normalize_ax_control_label(&n_no_shortcut);
    if !v_stripped.is_empty() && v_stripped == n_stripped {
        return Some(AxLabelMatch::StrippedGlyph);
    }

    if v_stripped == "smart search field"
        && (n_stripped.contains("address")
            || n_stripped.contains("url")
            || n_stripped == "search field")
    {
        return Some(AxLabelMatch::StrippedGlyph);
    }

    // Composite label segment matching (e.g. "Dates: Choose dates" -> "Choose dates").
    // Require at least 2 characters so 1-character popover controls ("T", "+", "-") never
    // false-match isolated tokens inside unrelated longer composite labels.
    if n_stripped.chars().count() >= 2 {
        let segments = split_composite_segments(&v_no_shortcut);
        if segments.len() > 1 {
            for seg in segments {
                let seg_norm = normalize_ax_control_label(seg);
                if !seg_norm.is_empty() && seg_norm == n_stripped {
                    return Some(AxLabelMatch::CompositeSegment);
                }
            }
        }
    }

    // Ellipsis-truncated prefix matching (either visible label or query ends with "..." / "…").
    if truncated_prefix_matches(&v_no_shortcut, &n_no_shortcut)
        || truncated_prefix_matches(&n_no_shortcut, &v_no_shortcut)
    {
        return Some(AxLabelMatch::TruncatedPrefix);
    }

    None
}

/// Returns `true` when `visible` matches `needle` under [`match_ax_control_label`].
pub fn ax_control_label_matches(visible: &str, needle: &str) -> bool {
    match_ax_control_label(visible, needle).is_some()
}

fn ax_node_interactivity_score(node: &AxNode) -> i32 {
    if node.actions.iter().any(|action| {
        matches!(
            action.as_str(),
            "AXPress" | "AXConfirm" | "AXShowMenu" | "AXOpen"
        )
    }) {
        return 30;
    }
    let role = node.role.to_ascii_lowercase();
    let role = role.strip_prefix("ax").unwrap_or(role.as_str());
    let role = role.strip_prefix("controltype.").unwrap_or(role);
    match role {
        "button" | "link" | "menuitem" | "menubutton" | "checkbox" | "radiobutton" | "tab"
        | "popupbutton" | "switch" | "toolbarbutton" | "disclosuretriangle" | "hyperlink"
        | "togglebutton" => 20,
        "textfield" | "securetextfield" | "textarea" | "searchfield" | "combobox" | "slider"
        | "incrementor" | "edit" | "datetimearea" | "datefield" | "timefield" => 10,
        _ => 0,
    }
}

fn is_fuzzy_composite_control_role(role: &str) -> bool {
    let lower = role.to_ascii_lowercase();
    let stripped = lower
        .strip_prefix("ax")
        .or_else(|| lower.strip_prefix("controltype."))
        .unwrap_or(lower.as_str());
    matches!(
        stripped,
        "datetimearea" | "popupbutton" | "menubutton" | "datefield" | "timefield"
    )
}

fn contains_at_word_boundary(haystack: &str, needle: &str) -> bool {
    if haystack.is_empty() || needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    let mut search_from = 0usize;
    while let Some(rel) = haystack[search_from..].find(needle) {
        let start = search_from + rel;
        let end = start + needle.len();
        if is_ocr_word_boundary(haystack, start) && is_ocr_word_boundary(haystack, end) {
            return true;
        }
        search_from = start + haystack[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn fuzzy_prefix_or_contains_score(candidate_raw: &str, needle_norm: &str) -> Option<i32> {
    if needle_norm.chars().count() < 3 {
        return None;
    }
    let cand_no_shortcut = strip_trailing_shortcut_suffix(candidate_raw);
    let cand_norm = normalize_ax_control_label(&cand_no_shortcut);
    if cand_norm.chars().count() < 3 {
        return None;
    }
    if (cand_norm.starts_with(needle_norm) && is_ocr_word_boundary(&cand_norm, needle_norm.len()))
        || (needle_norm.starts_with(&cand_norm)
            && is_ocr_word_boundary(needle_norm, cand_norm.len()))
    {
        return Some(24);
    }
    if contains_at_word_boundary(&cand_norm, needle_norm)
        || contains_at_word_boundary(needle_norm, &cand_norm)
    {
        return Some(18);
    }
    None
}

/// Finds the best enabled [`AxNode`] matching `label` across `title` and `placeholder`, using
/// [`match_ax_control_label`] and preferring active popup/sheet/dialog/menu controls (`in_popup`),
/// exact matches, and interactive controls over background rows or static text.
///
/// For dynamic date/time and popup/menu controls (`AXDateTimeArea`, `AXPopUpButton`,
/// `AXMenuButton`), also supports value matching and word-boundary prefix/contains fallback when
/// exact or normalized title matching misses.
pub fn find_ax_node_by_label<'a>(nodes: &'a [AxNode], label: &str) -> Option<&'a AxNode> {
    fn match_points(kind: AxLabelMatch) -> i32 {
        match kind {
            AxLabelMatch::Exact => 100,
            AxLabelMatch::Normalized => 60,
            AxLabelMatch::StrippedGlyph => 40,
            AxLabelMatch::CompositeSegment => 35,
            AxLabelMatch::TruncatedPrefix => 30,
        }
    }

    fn visit<'a>(
        nodes: &'a [AxNode],
        label: &str,
        clean_label: &str,
        needle_norm: &str,
        is_single_char: bool,
        best: &mut Option<((bool, i32), &'a AxNode)>,
    ) {
        for node in nodes {
            if node.enabled {
                let title_match = match_ax_control_label(&node.title, label);
                let title_score = title_match.map(|m| {
                    let case_bonus =
                        if is_single_char && sanitize_ax_label_text(&node.title) == clean_label {
                            2
                        } else {
                            0
                        };
                    match_points(m) + 2 + case_bonus
                });
                let placeholder_score = if is_single_char {
                    None
                } else {
                    node.placeholder
                        .as_deref()
                        .and_then(|p| match_ax_control_label(p, label))
                        .map(|m| match_points(m) + 1)
                };
                let composite_fallback_score = if is_single_char
                    || title_score.is_some()
                    || placeholder_score.is_some()
                    || !is_fuzzy_composite_control_role(&node.role)
                {
                    None
                } else {
                    let value_exact = node
                        .value
                        .as_deref()
                        .and_then(|v| match_ax_control_label(v, label))
                        .map(match_points);
                    let title_fuzzy = fuzzy_prefix_or_contains_score(&node.title, needle_norm);
                    let value_fuzzy = node
                        .value
                        .as_deref()
                        .and_then(|v| fuzzy_prefix_or_contains_score(v, needle_norm));
                    let combined_fuzzy = node
                        .value
                        .as_deref()
                        .filter(|v| !node.title.trim().is_empty() && !v.trim().is_empty())
                        .and_then(|v| {
                            let combined = format!("{} {v}", node.title);
                            match_ax_control_label(&combined, label)
                                .map(match_points)
                                .or_else(|| fuzzy_prefix_or_contains_score(&combined, needle_norm))
                        });
                    value_exact
                        .max(title_fuzzy)
                        .max(value_fuzzy)
                        .max(combined_fuzzy)
                };
                if let Some(label_score) = title_score
                    .max(placeholder_score)
                    .max(composite_fallback_score)
                {
                    let interactivity = ax_node_interactivity_score(node);
                    // Whenever a modal AXSheet/AXPopover/AXMenu is open, matching interactive
                    // controls inside the popup always outrank background window controls.
                    let popup_interactive = node.in_popup && interactivity > 0;
                    let popup_bonus = if node.in_popup {
                        if is_single_char { 60 } else { 50 }
                    } else {
                        0
                    };
                    let bounds_bonus = if !node.bounds.is_empty() && rect_is_valid(node.bounds) {
                        5
                    } else {
                        0
                    };
                    let total = label_score + interactivity + popup_bonus + bounds_bonus;
                    let candidate_key = (popup_interactive, total);
                    if best
                        .as_ref()
                        .is_none_or(|(best_key, _)| candidate_key > *best_key)
                    {
                        *best = Some((candidate_key, node));
                    }
                }
            }
            visit(
                &node.children,
                label,
                clean_label,
                needle_norm,
                is_single_char,
                best,
            );
        }
    }

    let clean_label = sanitize_ax_label_text(label);
    if clean_label.is_empty() {
        return None;
    }
    let needle_no_shortcut = strip_trailing_shortcut_suffix(&clean_label);
    let needle_norm = normalize_ax_control_label(&needle_no_shortcut);
    let is_single_char = clean_label.chars().count() == 1;
    let mut best = None;
    visit(
        nodes,
        label,
        &clean_label,
        &needle_norm,
        is_single_char,
        &mut best,
    );
    best.map(|(_, node)| node)
}

fn distance_to_rect(x: f32, y: f32, rect: RectF) -> f32 {
    let (cx, cy) = rect.clamp_point(x, y);
    let dx = x - cx;
    let dy = y - cy;
    (dx * dx + dy * dy).sqrt()
}

/// Snaps a near-miss coordinate click `(x, y)` to the center of the nearest enabled interactive
/// [`AxNode`] whose bounds lie within `max_radius_pt` logical points.
///
/// Returns `None` if `(x, y)` already falls inside an interactive control's bounds (so on-target
/// clicks are never deflected) or if no interactive control is within `max_radius_pt`.
/// Prioritizes `in_popup` controls over background controls, then closest edge distance, then
/// smallest control area.
pub fn snap_near_miss_click(
    nodes: &[AxNode],
    x: f32,
    y: f32,
    max_radius_pt: f32,
) -> Option<(f32, f32)> {
    if !x.is_finite() || !y.is_finite() || !max_radius_pt.is_finite() || max_radius_pt <= 0.0 {
        return None;
    }

    struct SnapCandidate<'a> {
        node: &'a AxNode,
        dist: f32,
        area: f32,
    }

    fn visit<'a>(
        nodes: &'a [AxNode],
        x: f32,
        y: f32,
        max_radius_pt: f32,
        already_inside: &mut bool,
        best: &mut Option<SnapCandidate<'a>>,
    ) {
        for node in nodes {
            if node.enabled
                && !node.bounds.is_empty()
                && rect_is_valid(node.bounds)
                && ax_node_interactivity_score(node) > 0
            {
                if node.bounds.contains(x, y) {
                    *already_inside = true;
                } else {
                    let dist = distance_to_rect(x, y, node.bounds);
                    if dist <= max_radius_pt {
                        let area = node.bounds.width * node.bounds.height;
                        let better = match best {
                            None => true,
                            Some(cur) => {
                                if node.in_popup != cur.node.in_popup {
                                    node.in_popup
                                } else if (dist - cur.dist).abs() > 0.25 {
                                    dist < cur.dist
                                } else {
                                    area < cur.area
                                }
                            }
                        };
                        if better {
                            *best = Some(SnapCandidate { node, dist, area });
                        }
                    }
                }
            }
            visit(&node.children, x, y, max_radius_pt, already_inside, best);
        }
    }

    let mut already_inside = false;
    let mut best = None;
    visit(nodes, x, y, max_radius_pt, &mut already_inside, &mut best);
    if already_inside {
        return None;
    }
    best.map(|c| c.node.bounds.center())
}

/// Returns `true` if `role` is a generic layout/grouping container that carries no semantic
/// meaning on its own unless annotated with text, URL, DOM ID, focus, or interactive actions.
pub fn is_transparent_container_role(role: &str) -> bool {
    matches!(
        role,
        "AXGroup"
            | "AXGenericElement"
            | "AXScrollArea"
            | "AXSplitGroup"
            | "AXLayoutArea"
            | "AXLayoutItem"
            | "AXUnknown"
            | "AXList"
            | "AXSection"
            | "AXGrowArea"
    )
}

/// Returns `true` if `node` is an empty, non-interactive layout wrapper that can be pruned
/// while promoting its children.
pub fn is_transparent_container_node(node: &AxNode) -> bool {
    if !is_transparent_container_role(&node.role) {
        return false;
    }
    let has_text = !node.title.trim().is_empty()
        || node.value.as_deref().is_some_and(|v| !v.trim().is_empty())
        || node
            .placeholder
            .as_deref()
            .is_some_and(|p| !p.trim().is_empty())
        || node.url.as_deref().is_some_and(|u| !u.trim().is_empty())
        || node.dom_id.as_deref().is_some_and(|d| !d.trim().is_empty());
    let has_interactive_action = node
        .actions
        .iter()
        .any(|a| matches!(a.as_str(), "AXPress" | "AXShowMenu" | "AXConfirm"));
    !has_text && !node.focused && !has_interactive_action
}

/// Prunes transparent layout wrapper nodes from an AX tree while preserving hierarchy among
/// semantic and interactive nodes.
pub fn prune_transparent_ax_nodes(nodes: &[AxNode]) -> Vec<AxNode> {
    let mut out = Vec::new();
    for node in nodes {
        let pruned_children = prune_transparent_ax_nodes(&node.children);
        if is_transparent_container_node(node) {
            out.extend(pruned_children);
        } else {
            let mut kept = node.clone();
            kept.children = pruned_children;
            out.push(kept);
        }
    }
    out
}

fn is_semantic_web_node(node: &AxNode) -> bool {
    if is_transparent_container_node(node) {
        return false;
    }
    if should_retain_unlabeled_interactive_node(node) {
        return true;
    }
    let has_label_or_meta = !node.title.trim().is_empty()
        || node.value.as_deref().is_some_and(|v| !v.trim().is_empty())
        || node.placeholder.is_some()
        || node.url.is_some()
        || node.dom_id.is_some();
    if is_unlabeled_interactive_input_role(&node.role) && !has_label_or_meta && !node.focused {
        return false;
    }
    if node.focused
        || node.url.is_some()
        || node.placeholder.is_some()
        || node.dom_id.is_some()
        || node
            .actions
            .iter()
            .any(|a| matches!(a.as_str(), "AXPress" | "AXShowMenu" | "AXConfirm"))
    {
        return true;
    }
    match node.role.as_str() {
        "AXWebArea" | "AXButton" | "AXLink" | "AXTextField" | "AXTextArea" | "AXSearchField"
        | "AXCheckBox" | "AXRadioButton" | "AXPopUpButton" | "AXComboBox" | "AXMenuItem"
        | "AXMenuButton" | "AXTab" | "AXSlider" | "AXIncrementor" | "AXSwitch" | "AXHeading"
        | "AXDateTimeArea" => true,
        "AXStaticText" => {
            !node.title.trim().is_empty()
                || node.value.as_deref().is_some_and(|v| !v.trim().is_empty())
        }
        _ => false,
    }
}

/// Flattens an AX tree (such as an `AXWebArea` subtree) into a compact, actionable list of
/// semantic web nodes suitable for LLM grounding and `SafetyGate` checkout/payment detection.
pub fn flatten_semantic_web_nodes(nodes: &[AxNode], max_nodes: usize) -> Vec<AxNode> {
    fn visit(nodes: &[AxNode], out: &mut Vec<AxNode>, max_nodes: usize) {
        for node in nodes {
            if out.len() >= max_nodes {
                return;
            }
            if is_semantic_web_node(node) {
                let mut flat = node.clone();
                flat.children.clear();
                out.push(flat);
            }
            if !node.children.is_empty() && out.len() < max_nodes {
                visit(&node.children, out, max_nodes);
            }
        }
    }

    let mut out = Vec::new();
    if max_nodes > 0 {
        visit(nodes, &mut out, max_nodes);
    }
    out
}

/// Direct native Accessibility action executed against a snapshot [`AxNode`] by its `id`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AxAction {
    /// Invoke `AXPress` (with HID click fallback if unsupported).
    Press,
    /// Set `AXFocused = true` (with HID click fallback if unsupported).
    Focus,
    /// Invoke `AXScrollToVisible` to scroll off-screen web elements into view.
    ScrollToVisible,
    /// Set `AXValue` directly (with HID click + type fallback if unsupported).
    SetValue(String),
    /// Invoke `AXShowMenu` (with HID right-click fallback if unsupported).
    ShowMenu,
}

/// Snapshot of the focused application, window title, optional browser URL, and AX tree.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AxSnapshot {
    pub app: AppInfo,
    pub window_title: String,
    pub browser_url: Option<String>,
    pub nodes: Vec<AxNode>,
}

/// Default TTL during which rapid back-to-back `snapshot_tree` calls on an unchanged window
/// (with no intervening input injection) may reuse the cached AX snapshot directly.
pub const DEFAULT_AX_SNAPSHOT_CACHE_TTL: std::time::Duration =
    std::time::Duration::from_millis(250);

/// Default max age during which a timed-out/empty AX walk on the exact same app and window may
/// recover the most recent matching controls as an explicit stale fallback instead of collapsing
/// to zero controls (even after input invalidation clears the fresh cache slot).
pub const DEFAULT_AX_STALE_FALLBACK_TTL: std::time::Duration = std::time::Duration::from_secs(10);

#[derive(Debug, Clone)]
struct CachedAxSnapshotEntry {
    captured_at: std::time::Instant,
    max_depth: usize,
    snapshot: AxSnapshot,
}

/// Short-lived accessibility snapshot cache shared across platform backends.
///
/// Separates the fresh cache slot from a dedicated `last_known_stale` timeout-recovery slot:
/// - Fresh lookups (`get_fresh`, `get_cached_browser_url`) read only the fresh slot.
/// - `invalidate()` clears the fresh slot whenever input is injected or an AX action mutates UI
///   state so post-action observes never treat stale data as fresh.
/// - `last_known_stale` is retained solely for bounded timeout recovery (`get_stale_fallback` /
///   `get_stale_fallback_with_age`) when a subsequent live walk on the exact same app and window
///   hits its wall-clock deadline with zero collected nodes.
#[derive(Debug, Clone)]
pub struct AxSnapshotCache {
    fresh_entry: Option<CachedAxSnapshotEntry>,
    last_known_stale: Option<CachedAxSnapshotEntry>,
    fresh_ttl: std::time::Duration,
    stale_fallback_ttl: std::time::Duration,
}

impl Default for AxSnapshotCache {
    fn default() -> Self {
        Self::new(DEFAULT_AX_SNAPSHOT_CACHE_TTL, DEFAULT_AX_STALE_FALLBACK_TTL)
    }
}

impl AxSnapshotCache {
    pub fn new(fresh_ttl: std::time::Duration, stale_fallback_ttl: std::time::Duration) -> Self {
        Self {
            fresh_entry: None,
            last_known_stale: None,
            fresh_ttl,
            stale_fallback_ttl,
        }
    }

    /// Clears the fresh cached snapshot (for example after injecting mouse/keyboard input or
    /// performing an accessibility action) so post-action observes always attempt a live walk.
    ///
    /// The separate `last_known_stale` slot is intentionally retained solely for bounded timeout
    /// recovery on the exact same app and window.
    pub fn invalidate(&mut self) {
        self.fresh_entry = None;
    }

    fn same_window_context(cached: &AxSnapshot, app: &AppInfo, window_title: &str) -> bool {
        if let (Some(a), Some(b)) = (cached.app.pid, app.pid)
            && a != b
        {
            return false;
        }
        if let (Some(a), Some(b)) = (cached.app.bundle_id.as_deref(), app.bundle_id.as_deref())
            && !a.eq_ignore_ascii_case(b)
        {
            return false;
        }
        cached.app.name.eq_ignore_ascii_case(&app.name) && cached.window_title == window_title
    }

    /// Returns a fresh cached snapshot if it is within `fresh_ttl`, matches `(app, window_title)`,
    /// has non-empty nodes, and was captured at depth `>= max_depth`.
    pub fn get_fresh(
        &self,
        app: &AppInfo,
        window_title: &str,
        max_depth: usize,
        now: std::time::Instant,
    ) -> Option<AxSnapshot> {
        let entry = self.fresh_entry.as_ref()?;
        if entry.snapshot.nodes.is_empty() || max_depth > entry.max_depth {
            return None;
        }
        if now.saturating_duration_since(entry.captured_at) > self.fresh_ttl {
            return None;
        }
        if !Self::same_window_context(&entry.snapshot, app, window_title) {
            return None;
        }
        Some(entry.snapshot.clone())
    }

    /// Returns the last-known matching snapshot and its age within `stale_fallback_ttl` solely for
    /// timeout recovery when a live walk hits its soft wall-clock deadline with zero collected
    /// nodes.
    pub fn get_stale_fallback_with_age(
        &self,
        app: &AppInfo,
        window_title: &str,
        now: std::time::Instant,
    ) -> Option<(AxSnapshot, std::time::Duration)> {
        let entry = self.last_known_stale.as_ref()?;
        if entry.snapshot.nodes.is_empty() {
            return None;
        }
        let age = now.saturating_duration_since(entry.captured_at);
        if age > self.stale_fallback_ttl {
            return None;
        }
        if !Self::same_window_context(&entry.snapshot, app, window_title) {
            return None;
        }
        Some((entry.snapshot.clone(), age))
    }

    /// Returns the last-known matching snapshot within `stale_fallback_ttl` solely for timeout
    /// recovery when a live walk hits its soft wall-clock deadline with zero collected nodes.
    pub fn get_stale_fallback(
        &self,
        app: &AppInfo,
        window_title: &str,
        now: std::time::Instant,
    ) -> Option<AxSnapshot> {
        self.get_stale_fallback_with_age(app, window_title, now)
            .map(|(snapshot, _age)| snapshot)
    }

    /// Returns a fresh cached browser URL for `(app, window_title)` within `max_age` so concurrent
    /// or follow-up URL queries do not re-walk a busy browser's accessibility tree.
    pub fn get_cached_browser_url(
        &self,
        app: &AppInfo,
        window_title: &str,
        max_age: std::time::Duration,
        now: std::time::Instant,
    ) -> Option<String> {
        let entry = self.fresh_entry.as_ref()?;
        if now.saturating_duration_since(entry.captured_at) > max_age {
            return None;
        }
        if !Self::same_window_context(&entry.snapshot, app, window_title) {
            return None;
        }
        entry
            .snapshot
            .browser_url
            .clone()
            .filter(|url| !url.trim().is_empty())
    }

    /// Returns the last-known cached browser URL for `(app, window_title)` within `max_age`
    /// during timeout recovery when a live walk hit its deadline.
    pub fn get_stale_browser_url_fallback(
        &self,
        app: &AppInfo,
        window_title: &str,
        max_age: std::time::Duration,
        now: std::time::Instant,
    ) -> Option<String> {
        let entry = self.last_known_stale.as_ref()?;
        if now.saturating_duration_since(entry.captured_at) > max_age {
            return None;
        }
        if !Self::same_window_context(&entry.snapshot, app, window_title) {
            return None;
        }
        entry
            .snapshot
            .browser_url
            .clone()
            .filter(|url| !url.trim().is_empty())
    }

    /// Records a newly collected non-empty snapshot in both the fresh and stale-fallback slots.
    pub fn store(&mut self, snapshot: AxSnapshot, max_depth: usize, now: std::time::Instant) {
        if snapshot.nodes.is_empty() {
            return;
        }
        let entry = CachedAxSnapshotEntry {
            captured_at: now,
            max_depth,
            snapshot,
        };
        self.last_known_stale = Some(entry.clone());
        self.fresh_entry = Some(entry);
    }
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

    /// Captures the primary display downscaled so its longest edge is at most `max_dim` pixels,
    /// encoded at JPEG `quality` (`0.1..=1.0`, clamped). Backends that do not override this fall
    /// back to [`Self::capture_primary_png`].
    fn capture_primary_with_max_dim(&self, max_dim: u32, quality: f32) -> PlatformResult<PngFrame> {
        let _ = (max_dim, quality);
        self.capture_primary_png()
    }

    /// Captures a sharp `1920px` JPEG frame (quality `0.78`) of the primary display for dense UIs,
    /// small targets, and on-device OCR.
    fn capture_sharp_png(&self) -> PlatformResult<PngFrame> {
        self.capture_primary_with_max_dim(SHARP_CAPTURE_MAX_DIM, SHARP_CAPTURE_JPEG_QUALITY)
    }

    /// Captures a sharp `1920px` JPEG frame (quality `0.78`) of the primary display and optionally
    /// composites a visual calibration crosshair at `marker_logical` (global logical screen
    /// coordinates) before JPEG encoding.
    ///
    /// Backends that do not override this fall back to [`Self::capture_sharp_png`].
    fn capture_sharp_with_marker(
        &self,
        marker_logical: Option<(f32, f32)>,
    ) -> PlatformResult<PngFrame> {
        let _ = marker_logical;
        self.capture_sharp_png()
    }

    /// Captures `count` chronological fast frames (`1280px` / q65) spaced by `interval_ms`
    /// milliseconds for temporal visual context.
    fn capture_filmstrip(
        &self,
        count: usize,
        interval_ms: u64,
    ) -> PlatformResult<Vec<TimestampedFrame>> {
        let n = count.clamp(1, DEFAULT_SCREEN_HISTORY_CAPACITY);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if i > 0 && interval_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(interval_ms));
            }
            let frame = self.capture_primary_with_max_dim(
                DEFAULT_CAPTURE_MAX_WIDTH,
                DEFAULT_CAPTURE_JPEG_QUALITY,
            )?;
            out.push(TimestampedFrame {
                timestamp_ms: current_epoch_ms(),
                frame,
            });
        }
        Ok(out)
    }

    /// Captures the active frontmost window (including overlapping popovers/sheets) when it forms
    /// a meaningful sub-region of the primary display, falling back to [`Self::capture_primary_png`].
    fn capture_active_window_or_primary(&self) -> PlatformResult<PngFrame> {
        self.capture_primary_png()
    }

    /// Captures the primary display and optionally composites a visual calibration crosshair at
    /// `marker_logical` (global logical screen coordinates) before JPEG encoding.
    ///
    /// Backends that do not override this fall back to [`Self::capture_primary_png`].
    fn capture_screen_with_marker(
        &self,
        marker_logical: Option<(f32, f32)>,
    ) -> PlatformResult<PngFrame> {
        let _ = marker_logical;
        self.capture_primary_png()
    }

    /// Captures a fast visual-only primary display frame (`1280px` / q65) without querying
    /// accessibility trees, window-crop geometry, or compositing calibration crosshairs.
    ///
    /// Intended for lightweight visual settle checks and continuous-motion observation where
    /// synchronous accessibility IPC would hitch the target application's render thread.
    fn capture_screen_fast_visual_only(&self) -> PlatformResult<PngFrame> {
        self.capture_primary_with_max_dim(DEFAULT_CAPTURE_MAX_WIDTH, DEFAULT_CAPTURE_JPEG_QUALITY)
    }

    /// Returns the most recent pre-compression `96x54` grayscale luma thumbnail computed from
    /// raw captured pixels, when supported by the backend.
    fn latest_luma_thumb_96x54(&self) -> Option<Vec<u8>> {
        None
    }
}

/// Reads the focused application, window title, browser URL, and bounded accessibility tree,
/// and executes direct native accessibility actions when supported.
pub trait AccessibilityProvider: Send + Sync {
    fn frontmost_app(&self) -> PlatformResult<AppInfo>;
    fn focused_window_title(&self) -> PlatformResult<String>;
    fn focused_browser_url(&self) -> PlatformResult<Option<String>>;
    fn snapshot_tree(&self, max_depth: usize) -> PlatformResult<AxSnapshot>;
    fn has_accessibility_permission(&self) -> bool;

    /// Captures a bounded accessibility tree snapshot with an explicit wall-clock soft deadline.
    /// When the deadline is reached mid-walk, implementations return all controls already
    /// collected rather than discarding them.
    ///
    /// Backends that do not override this fall back to [`Self::snapshot_tree`].
    fn snapshot_tree_with_budget(
        &self,
        max_depth: usize,
        time_budget: std::time::Duration,
    ) -> PlatformResult<AxSnapshot> {
        let _ = time_budget;
        self.snapshot_tree(max_depth)
    }

    /// Executes a native accessibility action against a node from the most recent snapshot.
    fn perform_ax_action(&self, node_id: u32, action: AxAction) -> PlatformResult<()> {
        let _ = (node_id, action);
        Err(PlatformError::NotImplemented {
            os: crate::current_os_name(),
            capability: "perform_ax_action",
        })
    }

    /// Invokes native `AXPress` (with HID click fallback) on `node_id`.
    fn perform_press(&self, node_id: u32) -> PlatformResult<()> {
        self.perform_ax_action(node_id, AxAction::Press)
    }

    /// Sets `AXValue` (with HID click + type fallback) on `node_id`.
    fn set_node_value(&self, node_id: u32, value: &str) -> PlatformResult<()> {
        self.perform_ax_action(node_id, AxAction::SetValue(value.to_string()))
    }

    /// Returns `true` when the currently focused UI element is a masked password or secure text
    /// input (for example macOS `AXSecureTextField`).
    fn focused_element_is_secure_text(&self) -> bool {
        false
    }

    /// Ensures the frontmost application has an active, raised, keyboard-focused window.
    ///
    /// Returns `Ok(true)` if a window is focused (either already focused or successfully raised
    /// and focused), or `Ok(false)` if the frontmost application has no focusable window.
    fn ensure_frontmost_window_focused(&self) -> PlatformResult<bool> {
        crate::ensure_frontmost_window_focused()
    }
}

/// Synthesizes mouse and keyboard input across the OS.
pub trait InputInjector: Send + Sync {
    fn click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()>;
    fn double_click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()>;
    fn move_mouse(&self, x: f32, y: f32) -> PlatformResult<()>;
    fn type_text(&self, text: &str) -> PlatformResult<()>;
    fn press_keys(&self, chord: &str) -> PlatformResult<()>;
    fn scroll(&self, x: f32, y: f32, delta_x: i32, delta_y: i32) -> PlatformResult<()>;

    /// Presses the primary mouse button at `(from_x, from_y)`, drags through interpolated
    /// positions, and releases at `(to_x, to_y)` over roughly `duration_ms` (a backend default
    /// applies when `duration_ms` is `0`).
    fn drag(
        &self,
        from_x: f32,
        from_y: f32,
        to_x: f32,
        to_y: f32,
        duration_ms: u64,
    ) -> PlatformResult<()> {
        let _ = (from_x, from_y, to_x, to_y, duration_ms);
        Err(PlatformError::NotImplemented {
            os: crate::current_os_name(),
            capability: "drag",
        })
    }

    /// Drags smoothly through a multi-point polyline of logical screen coordinates `(x, y)` over
    /// roughly `duration_ms` (a backend default applies when `duration_ms` is `0`).
    ///
    /// Default implementation falls back cleanly to [`Self::drag`] between the first and last
    /// points.
    fn stroke(&self, points: &[(f32, f32)], duration_ms: u64) -> PlatformResult<()> {
        if points.len() < 2 {
            return Err(PlatformError::InvalidInput(
                "stroke requires at least 2 points".into(),
            ));
        }
        let first = points[0];
        let last = points[points.len() - 1];
        self.drag(first.0, first.1, last.0, last.1, duration_ms)
    }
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

    /// Computes the screen-clamped floating HUD / notch overlay placement for the active display.
    fn place_overlay(
        &self,
        panel_width: f32,
        panel_height: f32,
        hints: &OverlayHints,
    ) -> PlatformResult<OverlayPlacement> {
        self.compute_placement(panel_width, panel_height, hints)
    }

    /// Promotes (`enabled == true`) or restores (`enabled == false`) the app's HUD window to
    /// floating non-activating Dynamic Island / Notch presentation.
    fn apply_floating_hud_style(&self, enabled: bool) -> PlatformResult<()>;
}

/// Title of the ambient HUD window. Windows and Linux restyle only this window, so Settings and
/// Onboarding stay focusable.
pub const HUD_WINDOW_TITLE: &str = "Aere Cue HUD";

/// Promotes or restores all active windows of the current application for floating non-activating
/// Dynamic Island / Notch HUD presentation.
///
/// On macOS this applies `NSWindow` level, collection behavior, titlebar chrome hiding, and
/// top-center notch placement via Objective-C runtime FFI. On Windows and Linux only the
/// [`HUD_WINDOW_TITLE`] window is restyled and re-centered.
pub fn apply_to_front_app_windows(enabled: bool) -> PlatformResult<()> {
    #[cfg(target_os = "macos")]
    {
        macos::apply_to_front_app_windows(enabled)
    }
    #[cfg(target_os = "windows")]
    {
        windows::apply_to_front_app_windows(enabled)
    }
    #[cfg(target_os = "linux")]
    {
        linux::apply_to_front_app_windows(enabled)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        let _ = enabled;
        Ok(())
    }
}

/// Computes the exact hardware notch geometry from `NSScreen` safe-area and auxiliary top-area
/// measurements (1:1 with Swift's `RestingTypeBarLayout.notchWidth`).
///
/// Returns `None` on non-notched displays (`safe_area_top <= 0.0`) or when either auxiliary
/// top area is absent / empty (which AppKit reports as `NSZeroRect` on non-notched screens).
pub fn compute_notch_geometry(
    screen_width: f64,
    safe_area_top: f64,
    left_area_width: Option<f64>,
    right_area_width: Option<f64>,
    menu_bar_height: f64,
) -> Option<NotchGeometry> {
    if !screen_width.is_finite()
        || !safe_area_top.is_finite()
        || screen_width <= 0.0
        || safe_area_top <= 0.0
    {
        return None;
    }
    let (left, right) = match (left_area_width, right_area_width) {
        (Some(l), Some(r)) if l.is_finite() && r.is_finite() && l > 0.0 && r > 0.0 => (l, r),
        _ => return None,
    };
    let notch_width = (screen_width - left - right).max(0.0);
    if notch_width <= 0.0 {
        return None;
    }
    let resolved_menu_bar = if menu_bar_height.is_finite() && menu_bar_height > 0.0 {
        menu_bar_height.max(safe_area_top)
    } else {
        safe_area_top
    };
    Some(NotchGeometry::new(
        notch_width as f32,
        safe_area_top as f32,
        resolved_menu_bar as f32,
    ))
}

/// Converts a macOS AppKit bottom-left screen coordinate (such as `NSEvent.mouseLocation`)
/// into top-left global screen coordinates on a primary display of height `primary_screen_height`.
pub fn appkit_point_to_top_left(
    appkit_x: f64,
    appkit_y: f64,
    primary_screen_height: f64,
) -> (f64, f64) {
    (appkit_x, primary_screen_height - appkit_y)
}

/// Returns the hardware notch geometry of the active/primary display, or `None` on non-notched
/// displays and non-macOS platforms.
pub fn notch_geometry() -> Option<NotchGeometry> {
    #[cfg(target_os = "macos")]
    {
        macos::notch_geometry()
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Returns the current global mouse pointer coordinates `(x, y)` in top-left logical display
/// space, safe to call from any thread.
///
/// - **macOS**: queries `NSEvent.mouseLocation` on the main thread (converted to top-left
///   coordinates) with a thread-safe `CGEventGetLocation` fallback off the main thread.
/// - **Windows**: queries Win32 `GetCursorPos`.
/// - **Linux / other**: returns `None`.
pub fn mouse_location() -> Option<(f64, f64)> {
    #[cfg(target_os = "macos")]
    {
        macos::mouse_location()
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct WinPoint {
            x: i32,
            y: i32,
        }
        #[link(name = "user32")]
        unsafe extern "system" {
            fn GetCursorPos(lp_point: *mut WinPoint) -> i32;
        }
        let mut pt = WinPoint { x: 0, y: 0 };
        if unsafe { GetCursorPos(&mut pt) } != 0 {
            Some((f64::from(pt.x), f64::from(pt.y)))
        } else {
            None
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        None
    }
}

/// Positions and styles ONLY the floating HUD window matching `title` (never touching Settings,
/// Onboarding, or the menu bar popover) without activating the application or stealing key focus.
///
/// Returns `Ok(true)` if the matching window was found and updated on macOS, `Ok(false)` otherwise.
pub fn position_hud_window_by_title(
    title: &str,
    width: f32,
    height: f32,
    notch_attached: bool,
) -> PlatformResult<bool> {
    #[cfg(target_os = "macos")]
    {
        macos::position_hud_window_by_title(title, width, height, notch_attached)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (title, width, height, notch_attached);
        Ok(false)
    }
}

/// Converts a 24-bit `0xRRGGBB` color into normalized sRGB `(r, g, b)` components in `0.0..=1.0`.
pub fn rgb_u24_to_srgb_components(rgb: u32) -> (f64, f64, f64) {
    let r = f64::from((rgb >> 16) & 0xFF) / 255.0;
    let g = f64::from((rgb >> 8) & 0xFF) / 255.0;
    let b = f64::from(rgb & 0xFF) / 255.0;
    (r, g, b)
}

/// Converts a 24-bit `0xRRGGBB` color into a Win32 `COLORREF` (`0x00BBGGRR`).
pub const fn rgb_u24_to_win32_colorref(rgb: u32) -> u32 {
    let r = (rgb >> 16) & 0xFF;
    let g = (rgb >> 8) & 0xFF;
    let b = rgb & 0xFF;
    (b << 16) | (g << 8) | r
}

/// Applies the native OS window titlebar theme (appearance, background/caption color, and title
/// text contrast) to any open window owned by this process whose title matches `title`.
///
/// - **macOS**: Sets `NSWindow.appearance` (`NSAppearanceNameDarkAqua` / `NSAppearanceNameAqua`),
///   `titlebarAppearsTransparent = YES`, and `backgroundColor` to the sRGB color `bg_rgb`
///   (`0xRRGGBB`) without modifying `styleMask`.
/// - **Windows**: Sets `DWMWA_USE_IMMERSIVE_DARK_MODE`, `DWMWA_CAPTION_COLOR`, and
///   `DWMWA_TEXT_COLOR` via `dwmapi.dll` (`DwmSetWindowAttribute`).
/// - **Linux**: Safe no-op (titlebar chrome is controlled by the desktop compositor / WM).
///
/// Returns `Ok(true)` if at least one matching window was updated, or `Ok(false)` otherwise.
pub fn apply_window_titlebar_theme(
    title: &str,
    is_dark: bool,
    bg_rgb: u32,
) -> PlatformResult<bool> {
    if title.is_empty() {
        return Ok(false);
    }
    #[cfg(target_os = "macos")]
    {
        macos::apply_window_titlebar_theme(title, is_dark, bg_rgb)
    }
    #[cfg(target_os = "windows")]
    {
        windows::apply_window_titlebar_theme(title, is_dark, bg_rgb)
    }
    #[cfg(target_os = "linux")]
    {
        linux::apply_window_titlebar_theme(title, is_dark, bg_rgb)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        let _ = (is_dark, bg_rgb);
        Ok(false)
    }
}

/// Ensures the frontmost application has an active, raised, keyboard-focused window.
///
/// Activating an already-running application can leave its process frontmost with zero focused
/// key window (for example after another task left its window unfocused or minimized). Calling
/// this helper verifies that a window is focused and raises/focuses the app's main or first
/// window when needed.
///
/// Returns `Ok(true)` when a window is focused, or `Ok(false)` when no focusable window exists
/// (or on platforms/sessions that do not expose window focus control).
pub fn ensure_frontmost_window_focused() -> PlatformResult<bool> {
    #[cfg(target_os = "macos")]
    {
        macos::ensure_frontmost_window_focused()
    }
    #[cfg(target_os = "windows")]
    {
        windows::ensure_frontmost_window_focused()
    }
    #[cfg(target_os = "linux")]
    {
        linux::ensure_frontmost_window_focused()
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        Ok(false)
    }
}

/// Applies [`apply_window_titlebar_theme`] to every title in `titles`, returning the number of
/// titles that matched at least one open window.
pub fn sync_window_titlebar_themes(
    titles: &[&str],
    is_dark: bool,
    bg_rgb: u32,
) -> PlatformResult<usize> {
    let mut updated = 0usize;
    for title in titles {
        if apply_window_titlebar_theme(title, is_dark, bg_rgb)? {
            updated += 1;
        }
    }
    Ok(updated)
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
        let placement = mock.place_overlay(320.0, 64.0, &hints).unwrap();
        assert!(placement.attached_to_notch);
        assert_eq!(placement.frame.y, 0.0);
        assert!(!mock.is_floating_hud_enabled());
        mock.apply_floating_hud_style(true).unwrap();
        assert!(mock.is_floating_hud_enabled());
        mock.apply_floating_hud_style(false).unwrap();
        assert!(!mock.is_floating_hud_enabled());
        apply_to_front_app_windows(true).unwrap();
        apply_to_front_app_windows(false).unwrap();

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

    #[test]
    fn browser_ax_unlock_attribute_selects_engine_accurately() {
        // Chromium & Electron apps use AXManualAccessibility.
        assert_eq!(
            browser_ax_unlock_attribute("Google Chrome", Some("com.google.Chrome")),
            Some(BrowserAxUnlockAttribute::ManualAccessibility)
        );
        assert_eq!(
            browser_ax_unlock_attribute("Arc", Some("company.thebrowser.Browser")),
            Some(BrowserAxUnlockAttribute::ManualAccessibility)
        );
        assert_eq!(
            browser_ax_unlock_attribute("Brave Browser", Some("com.brave.Browser")),
            Some(BrowserAxUnlockAttribute::ManualAccessibility)
        );
        assert_eq!(
            browser_ax_unlock_attribute("Microsoft Edge", Some("com.microsoft.edgemac")),
            Some(BrowserAxUnlockAttribute::ManualAccessibility)
        );
        assert_eq!(
            browser_ax_unlock_attribute("Aere Browser", Some("com.aere.browser")),
            Some(BrowserAxUnlockAttribute::ManualAccessibility)
        );
        assert_eq!(
            browser_ax_unlock_attribute("Slack", Some("com.tinyspeck.slackmacgap")),
            Some(BrowserAxUnlockAttribute::ManualAccessibility)
        );
        assert_eq!(
            BrowserAxUnlockAttribute::ManualAccessibility.as_ax_attribute(),
            "AXManualAccessibility"
        );

        // WebKit & Gecko browsers use AXEnhancedUserInterface.
        assert_eq!(
            browser_ax_unlock_attribute("Safari", Some("com.apple.Safari")),
            Some(BrowserAxUnlockAttribute::EnhancedUserInterface)
        );
        assert_eq!(
            browser_ax_unlock_attribute("Firefox", Some("org.mozilla.firefox")),
            Some(BrowserAxUnlockAttribute::EnhancedUserInterface)
        );
        assert_eq!(
            browser_ax_unlock_attribute("Zen", Some("app.zen-browser.zen")),
            Some(BrowserAxUnlockAttribute::EnhancedUserInterface)
        );
        assert_eq!(
            browser_ax_unlock_attribute("Orion", Some("com.kagi.kagimacos")),
            Some(BrowserAxUnlockAttribute::EnhancedUserInterface)
        );
        assert_eq!(
            BrowserAxUnlockAttribute::EnhancedUserInterface.as_ax_attribute(),
            "AXEnhancedUserInterface"
        );

        // Native non-browser apps should not be unlocked.
        assert_eq!(
            browser_ax_unlock_attribute("Finder", Some("com.apple.finder")),
            None
        );
        assert_eq!(
            browser_ax_unlock_attribute("Terminal", Some("com.apple.Terminal")),
            None
        );
    }

    #[test]
    fn normalize_browser_url_extracts_valid_urls_only() {
        assert_eq!(
            normalize_browser_url("  https://checkout.stripe.com/c/pay/cs_test \n").as_deref(),
            Some("https://checkout.stripe.com/c/pay/cs_test")
        );
        assert_eq!(
            normalize_browser_url("http://127.0.0.1:8080/cart").as_deref(),
            Some("http://127.0.0.1:8080/cart")
        );
        assert_eq!(
            normalize_browser_url("file:///Users/test/index.html").as_deref(),
            Some("file:///Users/test/index.html")
        );
        assert_eq!(normalize_browser_url("missing value"), None);
        assert_eq!(normalize_browser_url("   "), None);
        assert_eq!(normalize_browser_url("Search or enter website name"), None);
    }

    #[test]
    fn semantic_web_node_pruning_and_flattening_preserves_checkout_signals() {
        let make_wrapper = |id: u32, role: &str, children: Vec<AxNode>| AxNode {
            id,
            role: role.to_string(),
            subrole: None,
            title: String::new(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(0.0, 0.0, 1200.0, 800.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: Vec::new(),
            children,
        };

        let card_input = AxNode {
            id: 10,
            role: "AXTextField".to_string(),
            subrole: Some("AXSecureTextField".to_string()),
            title: String::new(),
            value: None,
            placeholder: Some("Card number".to_string()),
            url: None,
            dom_id: Some("card-number-input".to_string()),
            bounds: RectF::new(100.0, 200.0, 300.0, 40.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: Vec::new(),
            children: Vec::new(),
        };

        let pay_button = AxNode {
            id: 11,
            role: "AXButton".to_string(),
            subrole: None,
            title: "Pay $49.00".to_string(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: Some("submit-payment".to_string()),
            bounds: RectF::new(100.0, 260.0, 200.0, 44.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: vec!["AXPress".to_string()],
            children: Vec::new(),
        };

        let terms_link = AxNode {
            id: 12,
            role: "AXLink".to_string(),
            subrole: None,
            title: "Terms".to_string(),
            value: None,
            placeholder: None,
            url: Some("https://shop.example.com/terms".to_string()),
            dom_id: None,
            bounds: RectF::new(100.0, 320.0, 60.0, 20.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: vec!["AXPress".to_string()],
            children: Vec::new(),
        };

        let blank_text = AxNode {
            id: 13,
            role: "AXStaticText".to_string(),
            subrole: None,
            title: "   ".to_string(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(0.0, 0.0, 0.0, 0.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: Vec::new(),
            children: Vec::new(),
        };

        let web_area = AxNode {
            id: 2,
            role: "AXWebArea".to_string(),
            subrole: None,
            title: "Checkout".to_string(),
            value: None,
            placeholder: None,
            url: Some("https://checkout.stripe.com/c/pay/test".to_string()),
            dom_id: None,
            bounds: RectF::new(0.0, 80.0, 1200.0, 720.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: Vec::new(),
            children: vec![make_wrapper(
                3,
                "AXGroup",
                vec![make_wrapper(
                    4,
                    "AXGenericElement",
                    vec![card_input, pay_button, terms_link, blank_text],
                )],
            )],
        };

        let window = vec![make_wrapper(1, "AXScrollArea", vec![web_area])];

        // Transparent containers are pruned while keeping AXWebArea and its actionable children.
        let pruned = prune_transparent_ax_nodes(&window);
        assert_eq!(pruned.len(), 1);
        assert_eq!(pruned[0].role, "AXWebArea");
        assert_eq!(
            pruned[0].url.as_deref(),
            Some("https://checkout.stripe.com/c/pay/test")
        );
        assert_eq!(pruned[0].children.len(), 4);

        // Flattened semantic list drops blank static text and wrappers, keeping compact signals.
        let flat = flatten_semantic_web_nodes(&window, 16);
        let ids: Vec<u32> = flat.iter().map(|n| n.id).collect();
        assert_eq!(ids, vec![2, 10, 11, 12]);
        assert_eq!(flat[1].placeholder.as_deref(), Some("Card number"));
        assert_eq!(flat[1].dom_id.as_deref(), Some("card-number-input"));
        assert_eq!(flat[2].title, "Pay $49.00");
        assert_eq!(
            flat[3].url.as_deref(),
            Some("https://shop.example.com/terms")
        );
        assert!(flat.iter().all(|n| n.children.is_empty()));

        // Respects max_nodes cap.
        assert_eq!(flatten_semantic_web_nodes(&window, 2).len(), 2);
    }

    #[test]
    fn mock_platform_executes_native_ax_actions() {
        let mock = MockPlatform::new();

        // Default mock node has id = 1 ("Ask Cue" AXButton).
        mock.perform_press(1).unwrap();
        mock.set_node_value(1, "hello web").unwrap();
        mock.perform_ax_action(1, AxAction::ScrollToVisible)
            .unwrap();
        mock.perform_ax_action(1, AxAction::Focus).unwrap();

        let snap = mock.snapshot_tree(2).unwrap();
        assert_eq!(snap.nodes[0].value.as_deref(), Some("hello web"));
        assert!(snap.nodes[0].focused);

        let recorded = mock.recorded_inputs();
        assert_eq!(recorded.len(), 4);
        assert_eq!(
            recorded[0],
            RecordedInput::AxAction {
                node_id: 1,
                action: AxAction::Press
            }
        );
        assert_eq!(
            recorded[1],
            RecordedInput::AxAction {
                node_id: 1,
                action: AxAction::SetValue("hello web".to_string())
            }
        );

        // Unknown node ID returns InvalidInput.
        assert!(matches!(
            mock.perform_press(999),
            Err(PlatformError::InvalidInput(_))
        ));

        // Permission denied blocks AX actions.
        mock.set_accessibility_permission(false);
        assert!(matches!(
            mock.perform_press(1),
            Err(PlatformError::PermissionDenied(_))
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_readonly_display_bounds_and_accessibility_check() {
        let backend = macos::MacOsPlatform::new();

        // Real CoreGraphics FFI query (non-destructive, works in headless/sandboxed macOS).
        let display = backend.display_bounds().unwrap();
        // A headless session has no display to place an overlay on.
        if display.bounds.width == 0.0 || display.bounds.height == 0.0 {
            return;
        }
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

    #[test]
    fn compute_notch_geometry_handles_macbook_notches_and_non_notched_displays() {
        // 14" MacBook Pro (1512×982): 200×32 notch, 37 pt menu bar.
        let mbp14 = compute_notch_geometry(1512.0, 32.0, Some(656.0), Some(656.0), 37.0)
            .expect("14-inch MacBook Pro notch");
        assert_eq!(mbp14.width, 200.0);
        assert_eq!(mbp14.height, 32.0);
        assert_eq!(mbp14.menu_bar_height, 37.0);

        // 16" MacBook Pro (1728×1117): 185×32 notch, 37 pt menu bar.
        let mbp16 = compute_notch_geometry(1728.0, 32.0, Some(771.5), Some(771.5), 37.0)
            .expect("16-inch MacBook Pro notch");
        assert_eq!(mbp16.width, 185.0);
        assert_eq!(mbp16.height, 32.0);
        assert_eq!(mbp16.menu_bar_height, 37.0);

        // Non-notched display (safeAreaInsets.top == 0) returns None.
        assert_eq!(
            compute_notch_geometry(2560.0, 0.0, Some(1280.0), Some(1280.0), 25.0),
            None
        );

        // Missing or zero-width auxiliary areas (NSZeroRect) return None.
        assert_eq!(
            compute_notch_geometry(1512.0, 32.0, None, Some(656.0), 37.0),
            None
        );
        assert_eq!(
            compute_notch_geometry(1512.0, 32.0, Some(656.0), Some(0.0), 37.0),
            None
        );

        // Invalid / overflowing auxiliary widths or non-finite inputs return None.
        assert_eq!(
            compute_notch_geometry(1512.0, 32.0, Some(800.0), Some(800.0), 37.0),
            None
        );
        assert_eq!(
            compute_notch_geometry(f64::NAN, 32.0, Some(656.0), Some(656.0), 37.0),
            None
        );

        // Menu bar height smaller than safeAreaInsets.top clamps up to safeAreaInsets.top.
        let clamped = compute_notch_geometry(1512.0, 34.0, Some(656.0), Some(656.0), 24.0)
            .expect("clamped menu bar height");
        assert_eq!(clamped.menu_bar_height, 34.0);
    }

    #[test]
    fn appkit_point_to_top_left_converts_primary_and_secondary_coordinates() {
        // Top edge of a 982 pt tall primary display maps to y = 0.
        assert_eq!(appkit_point_to_top_left(756.0, 982.0, 982.0), (756.0, 0.0));
        // Bottom edge of the primary display maps to y = 982.
        assert_eq!(appkit_point_to_top_left(756.0, 0.0, 982.0), (756.0, 982.0));
        // Inside the top notch (16 pt from top edge -> AppKit y = 966).
        assert_eq!(appkit_point_to_top_left(756.0, 966.0, 982.0), (756.0, 16.0));
        // Secondary display positioned to the left and above the primary display.
        assert_eq!(
            appkit_point_to_top_left(-400.0, 1200.0, 982.0),
            (-400.0, -218.0)
        );
    }

    #[test]
    fn mouse_location_and_notch_geometry_are_safe_off_main_thread() {
        // Safe to call from a test worker thread without NSApplication initialized.
        let _notch = notch_geometry();
        if let Some((x, y)) = mouse_location() {
            assert!(x.is_finite());
            assert!(y.is_finite());
        }
    }

    #[test]
    fn png_frame_mime_type_detects_jpeg_and_png_magic_bytes() {
        let jpeg_frame = PngFrame::new(
            1280,
            831,
            1280.0 / 1512.0,
            vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10],
        );
        assert_eq!(jpeg_frame.mime_type(), "image/jpeg");
        assert_eq!((jpeg_frame.origin_x, jpeg_frame.origin_y), (0.0, 0.0));

        let png_frame = PngFrame::new(1, 1, 2.0, SAMPLE_1X1_PNG.to_vec());
        assert_eq!(png_frame.mime_type(), "image/png");

        let empty_frame = PngFrame::new(0, 0, 1.0, Vec::new());
        assert_eq!(empty_frame.mime_type(), "image/png");
    }

    #[test]
    fn jpeg_and_png_dimension_parser_handles_sof0_sof2_and_malformed_inputs() {
        // Minimal baseline JPEG (SOI + APP0 + SOF0 1280x831 + EOI).
        let sof0_jpeg: Vec<u8> = vec![
            0xFF, 0xD8, // SOI
            0xFF, 0xE0, 0x00, 0x06, 0x4A, 0x46, 0x49, 0x46, // APP0 (len 6)
            0xFF, 0xC0, 0x00, 0x0B, 0x08, // SOF0 (len 11, 8-bit)
            0x03, 0x3F, // height = 831
            0x05, 0x00, // width = 1280
            0x03, 0x01, 0x11, 0x00, // component info
            0xFF, 0xD9, // EOI
        ];
        assert_eq!(parse_jpeg_dimensions(&sof0_jpeg), Some((1280, 831)));
        assert_eq!(parse_image_dimensions(&sof0_jpeg), Some((1280, 831)));
        assert_eq!(parse_png_dimensions(&sof0_jpeg), Some((1280, 831)));

        // Progressive JPEG (SOI + APP1 + padded 0xFF + SOF2 1280x827 + SOS).
        let sof2_jpeg: Vec<u8> = vec![
            0xFF, 0xD8, // SOI
            0xFF, 0xE1, 0x00, 0x04, 0x00, 0x00, // APP1 (len 4)
            0xFF, 0xFF, 0xC2, 0x00, 0x0B, 0x08, // SOF2 with fill byte
            0x03, 0x3B, // height = 827
            0x05, 0x00, // width = 1280
            0x03, 0x01, 0x11, 0x00, // component info
            0xFF, 0xDA, // SOS
        ];
        assert_eq!(parse_jpeg_dimensions(&sof2_jpeg), Some((1280, 827)));
        assert_eq!(parse_png_dimensions(&sof2_jpeg), Some((1280, 827)));

        // PNG still parses via parse_image_dimensions & parse_png_dimensions.
        assert_eq!(parse_image_dimensions(SAMPLE_1X1_PNG), Some((1, 1)));
        assert_eq!(parse_jpeg_dimensions(SAMPLE_1X1_PNG), None);

        // Truncated / malformed / SOS-before-SOF JPEGs return None cleanly.
        assert_eq!(parse_jpeg_dimensions(&[]), None);
        assert_eq!(parse_jpeg_dimensions(&[0xFF, 0xD8]), None);
        assert_eq!(parse_jpeg_dimensions(&[0xFF, 0xD8, 0xFF, 0xDA]), None);
        assert_eq!(
            parse_jpeg_dimensions(&[0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x04, 0x08, 0x00]),
            None
        );
        assert_eq!(
            parse_jpeg_dimensions(&[0xFF, 0xD8, 0xFF, 0xE0, 0xFF, 0xFF]),
            None
        );
    }

    #[test]
    fn downscaled_dimensions_and_scale_factor_preserve_exact_coordinate_mapping() {
        // 14" MacBook Pro Retina (3024x1964 -> 1280x831) on 1512x982 logical display.
        assert_eq!(compute_downscaled_dimensions(3024, 1964, 1280), (1280, 831));
        // 16" MacBook Pro Retina (3456x2234 -> 1280x827) on 1728x1117 logical display.
        assert_eq!(compute_downscaled_dimensions(3456, 2234, 1280), (1280, 827));
        // Already <= 1280px wide stays untouched.
        assert_eq!(compute_downscaled_dimensions(1280, 720, 1280), (1280, 720));
        assert_eq!(compute_downscaled_dimensions(800, 600, 1280), (800, 600));
        // Zero dimensions never divide by zero.
        assert_eq!(compute_downscaled_dimensions(0, 1080, 1280), (0, 0));

        // Downscaled scale_factor (< 1.0) maps image pixels 1:1 back to logical screen points.
        let mbp14 = DisplayBounds::new(RectF::new(0.0, 0.0, 1512.0, 982.0), 2.0);
        let scale = compute_capture_scale_factor(&mbp14, 1280, 831);
        assert!((scale - (1280.0 / 1512.0)).abs() < 1e-6, "scale = {scale}");
        // Right edge of image maps back to logical display width (1512.0).
        assert!(((1280.0 / scale) - 1512.0).abs() < 1e-3);
        // Center pixel (640, 415.5) maps back to logical center (756, 491).
        assert!(((640.0 / scale) - 756.0).abs() < 1e-3);

        // 1080p display downscaled to 1280x720 -> scale = 1280 / 1920 = 2/3.
        let fhd = DisplayBounds::new(RectF::new(0.0, 0.0, 1920.0, 1080.0), 1.0);
        let fhd_scale = compute_capture_scale_factor(&fhd, 1280, 720);
        assert!((fhd_scale - (1280.0 / 1920.0)).abs() < 1e-6);
    }

    #[test]
    fn png_frame_origin_and_pixel_to_logical_mapping() {
        // Cropped 1100x760 window at (120, 80) downscaled to 1024x707 (scale = 1024 / 1100).
        let crop = RectF::new(120.0, 80.0, 1100.0, 760.0);
        let scale = compute_rect_scale_factor(crop, 1024, 707, 2.0);
        let frame = PngFrame::new(1024, 707, scale, vec![0xFF, 0xD8, 0xFF, 0xE0])
            .with_origin(crop.x, crop.y);

        assert_eq!(frame.origin_x, 120.0);
        assert_eq!(frame.origin_y, 80.0);
        assert_eq!(frame.mime_type(), "image/jpeg");

        // Top-left pixel (0, 0) maps to crop origin (120, 80).
        let (x0, y0) = frame.pixel_to_logical(0.0, 0.0);
        assert!((x0 - 120.0).abs() < 1e-4 && (y0 - 80.0).abs() < 1e-4);

        // Right edge pixel (1024, 0) maps to crop right edge (1220, 80).
        let (xr, yr) = frame.pixel_to_logical(1024.0, 0.0);
        assert!((xr - 1220.0).abs() < 1e-3 && (yr - 80.0).abs() < 1e-3);

        // Center pixel (512, 353.5) maps near logical center (670, 460).
        let (xc, yc) = frame.pixel_to_logical(512.0, 353.5);
        assert!((xc - 670.0).abs() < 0.5 && (yc - 460.0).abs() < 1.0);

        // Non-positive scale falls back safely to 1.0 without NaN/inf.
        let bad_scale = PngFrame::new(100, 100, 0.0, Vec::new()).with_origin(10.0, 20.0);
        assert_eq!(bad_scale.pixel_to_logical(5.0, 7.0), (15.0, 27.0));
    }

    #[test]
    fn active_window_crop_union_clamping_and_fallback() {
        let display = RectF::new(0.0, 0.0, 1512.0, 982.0);

        // 1. Single normal window inside display -> returns exact window rect.
        let main_win = WindowCandidate {
            rect: RectF::new(100.0, 60.0, 900.0, 650.0),
            layer: 0,
        };
        assert_eq!(
            select_active_window_crop_rect(&[main_win], display),
            Some(main_win.rect)
        );

        // 2. Active window + overlapping popover (layer 101) -> union includes both;
        //    distant menu-bar status icon (layer 25) and background layer-0 window are excluded.
        let popover = WindowCandidate {
            rect: RectF::new(880.0, 120.0, 240.0, 320.0),
            layer: 101,
        };
        let status_icon = WindowCandidate {
            rect: RectF::new(1420.0, 0.0, 28.0, 24.0),
            layer: 25,
        };
        let background_win = WindowCandidate {
            rect: RectF::new(20.0, 20.0, 500.0, 400.0),
            layer: 0,
        };
        let selected = select_active_window_crop_rect(
            &[popover, status_icon, main_win, background_win],
            display,
        )
        .expect("should union active window and overlapping popover");
        assert_eq!(selected, RectF::new(100.0, 60.0, 1020.0, 650.0));

        // 3. Partially off-screen window is clamped to display bounds.
        let offscreen = WindowCandidate {
            rect: RectF::new(-100.0, 40.0, 700.0, 500.0),
            layer: 0,
        };
        assert_eq!(
            select_active_window_crop_rect(&[offscreen], display),
            Some(RectF::new(0.0, 40.0, 600.0, 500.0))
        );

        // 4. Tiny window (< 240x160) falls back to full-screen (None).
        let tiny = WindowCandidate {
            rect: RectF::new(400.0, 300.0, 220.0, 150.0),
            layer: 0,
        };
        assert_eq!(select_active_window_crop_rect(&[tiny], display), None);

        // 5. Maximized / >90% coverage window falls back to full-screen (None).
        let maximized = WindowCandidate {
            rect: RectF::new(0.0, 25.0, 1512.0, 957.0),
            layer: 0,
        };
        assert_eq!(select_active_window_crop_rect(&[maximized], display), None);

        // 6. Floating-only app (no layer-0 window, e.g. Spotlight/Raycast) crops cleanly.
        let floating = WindowCandidate {
            rect: RectF::new(400.0, 200.0, 680.0, 420.0),
            layer: 8,
        };
        assert_eq!(
            select_active_window_crop_rect(&[floating], display),
            Some(floating.rect)
        );

        // 7. Empty list and compute_active_window_crop_rect helper.
        assert_eq!(select_active_window_crop_rect(&[], display), None);
        assert_eq!(
            compute_active_window_crop_rect(
                &[
                    RectF::new(100.0, 100.0, 500.0, 400.0),
                    RectF::new(500.0, 200.0, 200.0, 350.0),
                ],
                display
            ),
            Some(RectF::new(100.0, 100.0, 600.0, 450.0))
        );
    }

    #[test]
    fn screen_capture_default_active_window_delegates_to_primary() {
        let mock = MockPlatform::new();
        let primary = mock.capture_primary_png().unwrap();
        let active = mock.capture_active_window_or_primary().unwrap();
        assert_eq!(active, primary);
    }

    #[test]
    fn titlebar_color_helpers_convert_scribble_paper_and_ink() {
        // Dark paper (#141413) and Light paper (#F7F5EF).
        let (dr, dg, db) = rgb_u24_to_srgb_components(0x14_14_13);
        assert!((dr - 20.0 / 255.0).abs() < 1e-6);
        assert!((dg - 20.0 / 255.0).abs() < 1e-6);
        assert!((db - 19.0 / 255.0).abs() < 1e-6);

        let (lr, lg, lb) = rgb_u24_to_srgb_components(0xF7_F5_EF);
        assert!((lr - 247.0 / 255.0).abs() < 1e-6);
        assert!((lg - 245.0 / 255.0).abs() < 1e-6);
        assert!((lb - 239.0 / 255.0).abs() < 1e-6);

        // Win32 COLORREF is 0x00BBGGRR.
        assert_eq!(rgb_u24_to_win32_colorref(0x14_14_13), 0x0013_1414);
        assert_eq!(rgb_u24_to_win32_colorref(0xF7_F5_EF), 0x00EF_F5F7);
        assert_eq!(rgb_u24_to_win32_colorref(0xF2_F0_E8), 0x00E8_F0F2);
        assert_eq!(rgb_u24_to_win32_colorref(0x15_15_15), 0x0015_1515);

        // Empty title and non-matching titles are safe no-ops in headless test runs.
        assert!(!apply_window_titlebar_theme("", true, 0x14_14_13).unwrap());
        assert_eq!(
            sync_window_titlebar_themes(&["Cue Settings", "Welcome to Cue"], true, 0x14_14_13)
                .unwrap(),
            0
        );
    }

    #[test]
    fn sanitize_and_normalize_ax_control_labels_strip_decorative_glyphs_and_zwsp() {
        assert_eq!(
            sanitize_ax_label_text("  Submit\u{200B}\u{00A0}↗ \u{FEFF}"),
            "Submit ↗"
        );
        assert_eq!(normalize_ax_control_label("Submit ↗"), "submit");
        assert_eq!(normalize_ax_control_label("Next →"), "next");
        assert_eq!(normalize_ax_control_label("← Back"), "back");
        assert_eq!(normalize_ax_control_label("Repeat ▾"), "repeat");
        assert_eq!(normalize_ax_control_label("Details ▸"), "details");
        assert_eq!(normalize_ax_control_label("More ›"), "more");
        assert_eq!(normalize_ax_control_label("Save  As…"), "save as");
        assert_eq!(normalize_ax_control_label("&Save..."), "save");
        assert_eq!(normalize_ax_control_label("Submit\u{200B}↗"), "submit");
        // Functional math/action symbols stay intact.
        assert_eq!(normalize_ax_control_label("+"), "+");
        assert_eq!(normalize_ax_control_label("×"), "×");
    }

    #[test]
    fn ax_control_label_matching_prefers_exact_and_avoids_false_positives() {
        assert_eq!(
            match_ax_control_label("Submit ↗", "Submit ↗"),
            Some(AxLabelMatch::Exact)
        );
        assert_eq!(
            match_ax_control_label("Submit ↗", "submit ↗"),
            Some(AxLabelMatch::Exact)
        );
        assert_eq!(
            match_ax_control_label("Save  As…", "save as"),
            Some(AxLabelMatch::Normalized)
        );
        assert_eq!(
            match_ax_control_label("Submit ↗", "Submit"),
            Some(AxLabelMatch::StrippedGlyph)
        );
        assert_eq!(
            match_ax_control_label("Submit", "Submit ↗"),
            Some(AxLabelMatch::StrippedGlyph)
        );
        assert_eq!(
            match_ax_control_label("Never ▾", "Never"),
            Some(AxLabelMatch::StrippedGlyph)
        );
        assert_eq!(
            match_ax_control_label("Submit\u{200B} ↗", "submit"),
            Some(AxLabelMatch::StrippedGlyph)
        );
        assert!(ax_control_label_matches(
            "Smart Search Field",
            "address bar"
        ));
        assert!(ax_control_label_matches("→", "→"));

        // Must never match unrelated controls or collapse distinct pure-glyph buttons.
        assert!(!ax_control_label_matches("Submit ↗", "Cancel"));
        assert!(!ax_control_label_matches("Submit Form", "Submit"));
        assert!(!ax_control_label_matches("Search history", "Search"));
        assert!(!ax_control_label_matches("→", "←"));
        assert!(!ax_control_label_matches("→", "Submit"));
        assert!(!ax_control_label_matches("   ", "Submit"));
        assert!(!ax_control_label_matches("Submit", "   "));
    }

    #[test]
    fn find_ax_node_by_label_prefers_exact_and_interactive_controls() {
        let make_node = |id: u32, role: &str, title: &str, actions: &[&str]| AxNode {
            id,
            role: role.to_string(),
            subrole: None,
            title: title.to_string(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(10.0, 10.0, 80.0, 30.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: actions.iter().map(|a| (*a).to_string()).collect(),
            children: Vec::new(),
        };

        let tree = vec![
            make_node(1, "AXStaticText", "Submit", &[]),
            make_node(2, "AXButton", "Submit ↗", &["AXPress"]),
            make_node(3, "AXButton", "Cancel", &["AXPress"]),
            make_node(4, "AXPopUpButton", "Never ▾", &["AXPress"]),
        ];

        // Looking up "Submit ↗" hits the exact button (id 2).
        assert_eq!(
            find_ax_node_by_label(&tree, "Submit ↗").map(|n| n.id),
            Some(2)
        );
        // Looking up "Never" falls back to stripped-glyph match on "Never ▾" (id 4).
        assert_eq!(find_ax_node_by_label(&tree, "Never").map(|n| n.id), Some(4));

        // When only a stripped-glyph button exists for "Submit", it still resolves cleanly.
        let button_only = vec![
            make_node(2, "AXButton", "Submit ↗", &["AXPress"]),
            make_node(3, "AXButton", "Cancel", &["AXPress"]),
        ];
        assert_eq!(
            find_ax_node_by_label(&button_only, "Submit").map(|n| n.id),
            Some(2)
        );
        assert_eq!(find_ax_node_by_label(&button_only, "Delete"), None);
    }

    #[test]
    fn screen_history_buffer_ring_eviction_and_filmstrip_subsampling() {
        let buf = ScreenHistoryBuffer::new(6);
        assert!(buf.is_empty());
        assert_eq!(buf.capacity(), 6);

        let dummy = |tag: u8| PngFrame::new(1280, 720, 1.0, vec![tag]);
        for i in 0..8u64 {
            buf.push_timestamped(1_000 + i * 500, dummy(i as u8));
        }
        // Capacity 6 retains timestamps 2000..=4500 (tags 2..=7).
        assert_eq!(buf.len(), 6);
        assert_eq!(buf.latest().unwrap().timestamp_ms, 4_500);

        // Last 2.0s from 4500 => cutoff 2500 => 5 frames (2500, 3000, 3500, 4000, 4500).
        let recent_all = buf.recent_frames(2.0, 10);
        let ts_all: Vec<u64> = recent_all.iter().map(|f| f.timestamp_ms).collect();
        assert_eq!(ts_all, vec![2_500, 3_000, 3_500, 4_000, 4_500]);

        // Subsampling 5 eligible frames down to 3 keeps oldest, middle, and newest.
        let sub = buf.recent_frames(2.0, 3);
        let ts_sub: Vec<u64> = sub.iter().map(|f| f.timestamp_ms).collect();
        assert_eq!(ts_sub, vec![2_500, 3_500, 4_500]);

        // max_frames = 1 returns only the newest frame.
        let single = buf.recent_frames(5.0, 1);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].timestamp_ms, 4_500);

        // Filmstrip capture via MockPlatform populates the ring buffer.
        let mock = MockPlatform::new();
        let filmstrip = buf.capture_filmstrip(&mock, 3, 0).unwrap();
        assert_eq!(filmstrip.len(), 3);
        assert_eq!(buf.len(), 6);

        // Trait-level capture_filmstrip works directly on any ScreenCapture backend.
        let direct = mock.capture_filmstrip(2, 0).unwrap();
        assert_eq!(direct.len(), 2);
    }

    #[test]
    fn sharp_capture_dimensions_and_coordinate_mapping() {
        // Landscape 4K -> 1920x1080
        assert_eq!(
            compute_downscaled_dimensions_max_dim(3840, 2160, SHARP_CAPTURE_MAX_DIM),
            (1920, 1080)
        );
        // Portrait 1440x2560 -> 1080x1920
        assert_eq!(
            compute_downscaled_dimensions_max_dim(1440, 2560, SHARP_CAPTURE_MAX_DIM),
            (1080, 1920)
        );
        // Already smaller than max_dim stays unchanged
        assert_eq!(
            compute_downscaled_dimensions_max_dim(1440, 900, SHARP_CAPTURE_MAX_DIM),
            (1440, 900)
        );

        let logical = RectF::new(100.0, 50.0, 1512.0, 982.0);
        let scale = compute_rect_scale_factor(logical, 1920, 1247, 2.0);
        let frame = PngFrame::new(1920, 1247, scale, Vec::new()).with_origin(100.0, 50.0);
        assert!((frame.scale_x() - (1920.0 / 1512.0)).abs() < 1e-4);
        assert!((frame.scale_y() - frame.scale_x()).abs() < 1e-6);
        let (lx, ly) = frame.pixel_to_logical(960.0, 623.5);
        assert!((lx - 856.0).abs() < 0.2);
        assert!((ly - 541.0).abs() < 0.2);

        let (lx2, ly2) = frame.pixel_to_logical_with_size(1920.0, 1247.0, 1512.0, 982.0);
        assert!((lx2 - 1612.0).abs() < 1e-3);
        assert!((ly2 - 1032.0).abs() < 1e-3);

        let mock = MockPlatform::new();
        let sharp = mock.capture_sharp_png().unwrap();
        assert_eq!((sharp.width, sharp.height), (1, 1));
    }

    #[test]
    fn vision_bbox_mapping_and_ocr_label_matching() {
        // Frame: 1920x1080 at scale 2.0 (logical 960x540), anchored at origin (10, 20).
        let frame = PngFrame::new(1920, 1080, 2.0, Vec::new()).with_origin(10.0, 20.0);
        // Vision bottom-left normalized box: x=0.25, y=0.75 (top quarter), w=0.5, h=0.1.
        // Top in normalized top-left = 1.0 - (0.75 + 0.1) = 0.15 => py = 162px => ly = 20 + 81 = 101.
        let rect = vision_normalized_bbox_to_logical(0.25, 0.75, 0.5, 0.1, &frame);
        assert!((rect.x - 250.0).abs() < 0.1);
        assert!((rect.y - 101.0).abs() < 0.1);
        assert!((rect.width - 480.0).abs() < 0.1);
        assert!((rect.height - 54.0).abs() < 0.1);

        let labels = vec![
            OcrLabel {
                text: "Click Continue to proceed with your booking".to_string(),
                bounds: RectF::new(100.0, 100.0, 400.0, 20.0),
                confidence: 0.99,
            },
            OcrLabel {
                text: "Continue".to_string(),
                bounds: RectF::new(300.0, 400.0, 90.0, 28.0),
                confidence: 0.92,
            },
            OcrLabel {
                text: "Discontinued".to_string(),
                bounds: RectF::new(50.0, 50.0, 110.0, 20.0),
                confidence: 0.99,
            },
        ];

        // Standalone button label beats sentence mention and never matches substring inside another word.
        let hit = find_ocr_label_in_list(&labels, "Continue").unwrap();
        assert_eq!(hit.bounds, RectF::new(300.0, 400.0, 90.0, 28.0));
        assert!(find_ocr_label_in_list(&labels, "tinue").is_none());
    }

    #[test]
    fn popup_priority_shortcuts_composite_segments_and_truncated_prefixes() {
        assert_eq!(strip_trailing_shortcut_suffix("Settings ⌘,"), "Settings");
        assert_eq!(strip_trailing_shortcut_suffix("Paste ⇧⌘V"), "Paste");
        assert_eq!(strip_trailing_shortcut_suffix("Save Ctrl+S"), "Save");
        assert_eq!(strip_trailing_shortcut_suffix("Find (Cmd+F)"), "Find");
        assert_eq!(
            strip_trailing_shortcut_suffix("Plain Button"),
            "Plain Button"
        );

        assert_eq!(
            match_ax_control_label("Settings ⌘,", "Settings"),
            Some(AxLabelMatch::StrippedGlyph)
        );
        assert_eq!(
            match_ax_control_label("Save Ctrl+S", "save"),
            Some(AxLabelMatch::StrippedGlyph)
        );
        assert_eq!(
            match_ax_control_label("Dates: Choose dates", "Choose dates"),
            Some(AxLabelMatch::CompositeSegment)
        );
        assert_eq!(
            match_ax_control_label("Fix the men...", "Fix the menu bar layout"),
            Some(AxLabelMatch::TruncatedPrefix)
        );
        assert_eq!(
            match_ax_control_label("Fix the menu bar layout", "Fix the men…"),
            Some(AxLabelMatch::TruncatedPrefix)
        );
        // Very short ellipsis prefix must not false-match.
        assert_eq!(match_ax_control_label("Fi...", "Fix the menu"), None);

        assert!(is_popup_container_role("AXPopover", None));
        assert!(is_popup_container_role("AXSheet", None));
        assert!(is_popup_container_role("AXDialog", None));
        assert!(is_popup_container_role("AXMenu", None));
        assert!(is_popup_container_role("AXWindow", Some("AXDialog")));
        assert!(!is_popup_container_role(
            "AXWindow",
            Some("AXStandardWindow")
        ));

        let bg_btn = AxNode {
            id: 1,
            role: "AXButton".to_string(),
            subrole: None,
            title: "Save".to_string(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(20.0, 20.0, 80.0, 30.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: vec!["AXPress".to_string()],
            children: Vec::new(),
        };
        let popup_btn = AxNode {
            id: 2,
            in_popup: true,
            bounds: RectF::new(400.0, 300.0, 80.0, 30.0),
            ..bg_btn.clone()
        };
        let tree = vec![bg_btn, popup_btn];
        // Active popup/sheet control wins over identical background window button.
        assert_eq!(find_ax_node_by_label(&tree, "Save").map(|n| n.id), Some(2));
    }

    #[test]
    fn snap_near_miss_click_and_datetime_area_summary() {
        let btn = AxNode {
            id: 1,
            role: "AXButton".to_string(),
            subrole: None,
            title: "Apply".to_string(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(100.0, 100.0, 80.0, 30.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: vec!["AXPress".to_string()],
            children: Vec::new(),
        };
        let tree = vec![btn];

        // 5pt above the button snaps to center (140, 115).
        assert_eq!(
            snap_near_miss_click(&tree, 140.0, 95.0, DEFAULT_NEAR_MISS_SNAP_RADIUS_PT),
            Some((140.0, 115.0))
        );
        // Already inside the button -> no deflection.
        assert_eq!(
            snap_near_miss_click(&tree, 120.0, 110.0, DEFAULT_NEAR_MISS_SNAP_RADIUS_PT),
            None
        );
        // 15pt away (outside 10pt radius) -> None.
        assert_eq!(
            snap_near_miss_click(&tree, 140.0, 84.0, DEFAULT_NEAR_MISS_SNAP_RADIUS_PT),
            None
        );

        // AXDateTimeArea structured summary from child segments.
        let make_seg = |id: u32, title: &str, val: &str| AxNode {
            id,
            role: "AXTextField".to_string(),
            subrole: None,
            title: title.to_string(),
            value: Some(val.to_string()),
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(0.0, 0.0, 24.0, 20.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: Vec::new(),
            children: Vec::new(),
        };
        let summary = format_datetime_area_summary(&[
            make_seg(10, "month", "12"),
            make_seg(11, "day", "29"),
            make_seg(12, "year", "2026"),
        ]);
        assert_eq!(summary.as_deref(), Some("month=12, day=29, year=2026"));
    }

    #[test]
    fn single_char_popover_control_matching_is_exact_and_avoids_longer_words() {
        let make = |id: u32, role: &str, title: &str, in_popup: bool, bounds: RectF| AxNode {
            id,
            role: role.to_string(),
            subrole: None,
            title: title.to_string(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds,
            enabled: true,
            focused: false,
            in_popup,
            actions: vec!["AXPress".to_string()],
            children: Vec::new(),
        };
        let valid = RectF::new(100.0, 100.0, 28.0, 28.0);
        let empty = RectF::new(0.0, 0.0, 0.0, 0.0);

        // Background "T" button, unrelated composite/longer labels, and popover weekday buttons.
        let tree = vec![
            make(1, "AXButton", "T", false, valid),
            make(2, "AXButton", "Thursday", true, valid),
            make(3, "AXButton", "Plan: T", true, valid),
            make(4, "AXCheckBox", "T", true, valid),
            make(5, "AXButton", "+", false, valid),
            make(6, "AXButton", "+", true, valid),
            make(7, "AXButton", "\u{2212}", true, valid),
            make(8, "AXButton", "Item - +", true, valid),
            make(9, "AXButton", "M", true, empty),
            make(10, "AXButton", "M", true, valid),
        ];

        // Popover "T" beats background "T" and never false-matches "Thursday" or "Plan: T".
        assert_eq!(find_ax_node_by_label(&tree, "T").map(|n| n.id), Some(4));
        // Popover "+" beats background "+" and "Item - +".
        assert_eq!(find_ax_node_by_label(&tree, "+").map(|n| n.id), Some(6));
        // ASCII "-" matches Unicode minus "−" in popover.
        assert_eq!(find_ax_node_by_label(&tree, "-").map(|n| n.id), Some(7));
        // Valid on-screen bounds beat zero-size hidden node with identical label.
        assert_eq!(find_ax_node_by_label(&tree, "M").map(|n| n.id), Some(10));

        // Ensure 1-char queries never match unrelated longer words or composite segments.
        let longer_only = vec![
            make(20, "AXButton", "Thursday", true, valid),
            make(21, "AXButton", "Plan: T", true, valid),
            make(22, "AXButton", "Scale - S", true, valid),
            make(23, "AXButton", "Zoom: +", true, valid),
        ];
        assert_eq!(find_ax_node_by_label(&longer_only, "T"), None);
        assert_eq!(find_ax_node_by_label(&longer_only, "S"), None);
        assert_eq!(find_ax_node_by_label(&longer_only, "+"), None);
    }

    #[test]
    fn unlabeled_interactive_inputs_retained_with_valid_bounds() {
        let valid = RectF::new(40.0, 80.0, 220.0, 28.0);
        let empty = RectF::new(40.0, 80.0, 0.0, 0.0);

        for role in [
            "AXTextField",
            "AXTextArea",
            "AXSearchField",
            "AXSlider",
            "AXComboBox",
            "AXPopUpButton",
            "AXCheckBox",
            "AXRadioButton",
        ] {
            assert!(is_unlabeled_interactive_input_role(role));
            assert!(unlabeled_interactive_fallback_label(role).is_some());

            let visible_node = AxNode {
                id: 1,
                role: role.to_string(),
                subrole: None,
                title: String::new(),
                value: None,
                placeholder: None,
                url: None,
                dom_id: None,
                bounds: valid,
                enabled: true,
                focused: false,
                in_popup: false,
                actions: Vec::new(),
                children: Vec::new(),
            };
            assert!(should_retain_unlabeled_interactive_node(&visible_node));

            let hidden_node = AxNode {
                bounds: empty,
                ..visible_node.clone()
            };
            assert!(!should_retain_unlabeled_interactive_node(&hidden_node));

            // Wrapped in a transparent AXGroup: both pruning and semantic web flattening retain it.
            let wrapper = vec![AxNode {
                id: 99,
                role: "AXGroup".to_string(),
                subrole: None,
                title: String::new(),
                value: None,
                placeholder: None,
                url: None,
                dom_id: None,
                bounds: valid,
                enabled: true,
                focused: false,
                in_popup: false,
                actions: Vec::new(),
                children: vec![visible_node],
            }];
            let pruned = prune_transparent_ax_nodes(&wrapper);
            assert_eq!(pruned.len(), 1);
            assert_eq!(pruned[0].role, role);

            let flat = flatten_semantic_web_nodes(&wrapper, 16);
            assert_eq!(flat.len(), 1);
            assert_eq!(flat[0].role, role);
        }

        assert!(!is_unlabeled_interactive_input_role("AXGroup"));
        assert!(!is_unlabeled_interactive_input_role("AXStaticText"));
        assert_eq!(unlabeled_interactive_fallback_label("AXGroup"), None);
    }

    #[test]
    fn format_slider_value_handles_all_range_combinations() {
        assert_eq!(
            format_slider_value(Some("-94"), Some("-100"), Some("100")).as_deref(),
            Some("val=-94 (min=-100, max=100)")
        );
        assert_eq!(
            format_slider_value(Some("50"), Some("0"), None).as_deref(),
            Some("val=50 (min=0)")
        );
        assert_eq!(
            format_slider_value(Some("50"), None, Some("100")).as_deref(),
            Some("val=50 (max=100)")
        );
        assert_eq!(
            format_slider_value(Some("50"), None, None).as_deref(),
            Some("50")
        );
        assert_eq!(
            format_slider_value(None, Some("0"), Some("100")).as_deref(),
            Some("min=0, max=100")
        );
        assert_eq!(
            format_slider_value(None, Some("0"), None).as_deref(),
            Some("min=0")
        );
        assert_eq!(
            format_slider_value(None, None, Some("100")).as_deref(),
            Some("max=100")
        );
        assert_eq!(format_slider_value(None, None, None), None);
        assert_eq!(format_slider_value(Some("  "), Some(""), None), None);
    }

    #[test]
    fn frontmost_window_focus_helper_compiles_and_works_on_mock_and_non_active_backends() {
        let mock = MockPlatform::new();
        assert!(mock.ensure_frontmost_window_focused().unwrap());
        mock.set_accessibility_permission(false);
        assert!(matches!(
            mock.ensure_frontmost_window_focused(),
            Err(PlatformError::PermissionDenied(_))
        ));

        // Cross-platform helpers stay safe no-ops in unit tests / non-matching hosts.
        assert!(!linux::ensure_frontmost_window_focused().unwrap());
        #[cfg(not(target_os = "windows"))]
        assert!(!windows::ensure_frontmost_window_focused().unwrap());
    }

    #[test]
    fn datetime_range_label_normalization_handles_dashes_and_unicode_spaces() {
        let macos_native = "Dec 29, 2026 11:00\u{202F}PM \u{2013} Dec 30, 2026 12:00\u{202F}AM";
        let ascii_query = "Dec 29, 2026 11:00PM - Dec 30, 2026 12:00AM";
        let spaced_query = "Dec 29, 2026 11:00 PM - Dec 30, 2026 12:00 AM";

        assert_eq!(
            normalize_ax_control_label(macos_native),
            "dec 29, 2026 11:00pm - dec 30, 2026 12:00am"
        );
        assert_eq!(
            normalize_ax_control_label(ascii_query),
            "dec 29, 2026 11:00pm - dec 30, 2026 12:00am"
        );
        assert_eq!(
            normalize_ax_control_label(spaced_query),
            "dec 29, 2026 11:00pm - dec 30, 2026 12:00am"
        );

        assert_eq!(
            match_ax_control_label(macos_native, ascii_query),
            Some(AxLabelMatch::Normalized)
        );
        assert_eq!(
            match_ax_control_label(macos_native, spaced_query),
            Some(AxLabelMatch::Normalized)
        );

        // Em-dash, minus sign, NBSP, and thin space also normalize cleanly.
        let em_dash_label = "Date\u{00A0}time Dec\u{2009}29, 2026 11:00\u{202F}PM \u{2014} Dec 30, 2026 12:00\u{202F}AM";
        assert_eq!(
            match_ax_control_label(
                em_dash_label,
                "Date time Dec 29, 2026 11:00PM - Dec 30, 2026 12:00AM"
            ),
            Some(AxLabelMatch::Normalized)
        );
        assert_eq!(
            match_ax_control_label("8:00\u{202F}PM \u{2212} 9:00\u{202F}PM", "8:00PM - 9:00PM"),
            Some(AxLabelMatch::Normalized)
        );

        // Meridiem spacing collapse never corrupts regular words like "2 amount" or "I am".
        assert_eq!(normalize_ax_control_label("2 amount"), "2 amount");
        assert_eq!(normalize_ax_control_label("I am ready"), "i am ready");
    }

    #[test]
    fn find_ax_node_by_label_supports_datetime_popup_and_menu_fallbacks() {
        let make_node = |id: u32,
                         role: &str,
                         title: &str,
                         value: Option<&str>,
                         in_popup: bool,
                         bounds: RectF,
                         children: Vec<AxNode>| AxNode {
            id,
            role: role.to_string(),
            subrole: None,
            title: title.to_string(),
            value: value.map(ToString::to_string),
            placeholder: None,
            url: None,
            dom_id: None,
            bounds,
            enabled: true,
            focused: false,
            in_popup,
            actions: vec!["AXPress".to_string()],
            children,
        };

        let datetime_segments = vec![
            make_node(
                11,
                "AXTextField",
                "month",
                Some("12"),
                true,
                RectF::new(200.0, 120.0, 24.0, 22.0),
                Vec::new(),
            ),
            make_node(
                12,
                "AXStaticText",
                "",
                Some("/"),
                true,
                RectF::new(224.0, 120.0, 8.0, 22.0),
                Vec::new(),
            ),
            make_node(
                13,
                "AXTextField",
                "day",
                Some("29"),
                true,
                RectF::new(232.0, 120.0, 24.0, 22.0),
                Vec::new(),
            ),
            make_node(
                14,
                "AXTextField",
                "year",
                Some("2026"),
                true,
                RectF::new(264.0, 120.0, 42.0, 22.0),
                Vec::new(),
            ),
            make_node(
                15,
                "AXTextField",
                "hour",
                Some("11"),
                true,
                RectF::new(314.0, 120.0, 22.0, 22.0),
                Vec::new(),
            ),
            make_node(
                16,
                "AXStaticText",
                "",
                Some(":"),
                true,
                RectF::new(336.0, 120.0, 6.0, 22.0),
                Vec::new(),
            ),
            make_node(
                17,
                "AXTextField",
                "minute",
                Some("00"),
                true,
                RectF::new(342.0, 120.0, 22.0, 22.0),
                Vec::new(),
            ),
            make_node(
                18,
                "AXTextField",
                "AM/PM",
                Some("PM"),
                true,
                RectF::new(368.0, 120.0, 28.0, 22.0),
                Vec::new(),
            ),
        ];

        // Punctuation separators ("/", ":") are skipped in structured summaries while segments
        // keep their individual bounds and values.
        let summary = format_datetime_area_summary(&datetime_segments).unwrap();
        assert_eq!(
            summary,
            "month=12, day=29, year=2026, hour=11, minute=00, AM/PM=PM"
        );
        assert_eq!(
            datetime_segments[4].bounds,
            RectF::new(314.0, 120.0, 22.0, 22.0)
        );
        assert_eq!(datetime_segments[4].value.as_deref(), Some("11"));

        let tree = vec![
            make_node(
                1,
                "AXButton",
                "Date time Dec 29, 2026 11:00\u{202F}PM \u{2013} Dec 30, 2026 12:00\u{202F}AM",
                None,
                true,
                RectF::new(180.0, 80.0, 260.0, 28.0),
                Vec::new(),
            ),
            make_node(
                10,
                "AXDateTimeArea",
                "Start Date",
                Some(&summary),
                true,
                RectF::new(200.0, 120.0, 196.0, 22.0),
                datetime_segments,
            ),
            make_node(
                20,
                "AXPopUpButton",
                "Repeat",
                Some("Never"),
                true,
                RectF::new(200.0, 160.0, 140.0, 24.0),
                Vec::new(),
            ),
            make_node(
                21,
                "AXMenuButton",
                "Timezone: Pacific Time",
                None,
                true,
                RectF::new(200.0, 192.0, 180.0, 24.0),
                Vec::new(),
            ),
            // Background row vs open AXMenu item with in_popup = true.
            make_node(
                30,
                "AXButton",
                "Every Week",
                None,
                false,
                RectF::new(20.0, 20.0, 100.0, 24.0),
                Vec::new(),
            ),
            make_node(
                31,
                "AXMenu",
                "",
                None,
                true,
                RectF::new(200.0, 184.0, 160.0, 120.0),
                vec![make_node(
                    32,
                    "AXMenuItem",
                    "Every Week",
                    None,
                    true,
                    RectF::new(200.0, 210.0, 160.0, 24.0),
                    Vec::new(),
                )],
            ),
        ];

        // Dynamic date-range button matches ASCII query cleanly.
        assert_eq!(
            find_ax_node_by_label(
                &tree,
                "Date time Dec 29, 2026 11:00PM - Dec 30, 2026 12:00AM"
            )
            .map(|n| n.id),
            Some(1)
        );
        // Individual AXDateTimeArea sub-segments are directly targetable with exact bounds.
        let hour_seg = find_ax_node_by_label(&tree, "hour").unwrap();
        assert_eq!(hour_seg.id, 15);
        assert_eq!(hour_seg.bounds, RectF::new(314.0, 120.0, 22.0, 22.0));
        assert_eq!(hour_seg.value.as_deref(), Some("11"));
        assert!(hour_seg.in_popup);

        // Prefix/contains fallback on AXDateTimeArea, AXPopUpButton, and AXMenuButton.
        assert_eq!(
            find_ax_node_by_label(&tree, "Start").map(|n| n.id),
            Some(10)
        );
        assert_eq!(
            find_ax_node_by_label(&tree, "Repeat Never").map(|n| n.id),
            Some(20)
        );
        assert_eq!(
            find_ax_node_by_label(&tree, "Never").map(|n| n.id),
            Some(20)
        );
        assert_eq!(
            find_ax_node_by_label(&tree, "Pacific").map(|n| n.id),
            Some(21)
        );

        // Open AXMenuItem with in_popup = true beats background AXButton with identical title.
        let menu_item = find_ax_node_by_label(&tree, "Every Week").unwrap();
        assert_eq!(menu_item.id, 32);
        assert_eq!(menu_item.role, "AXMenuItem");
        assert!(menu_item.in_popup);

        // Regular AXButton does NOT false-match partial prefix queries.
        assert_eq!(find_ax_node_by_label(&tree, "Date time"), None);
    }

    #[test]
    fn unlabeled_interactive_buttons_retained_and_tiny_or_offscreen_filtered() {
        let icon_bounds = RectF::new(320.0, 48.0, 24.0, 24.0);
        let min_bounds = RectF::new(10.0, 10.0, 8.0, 8.0);
        let tiny_width = RectF::new(10.0, 10.0, 7.5, 24.0);
        let tiny_height = RectF::new(10.0, 10.0, 24.0, 6.0);
        let window_bounds = RectF::new(0.0, 0.0, 1280.0, 800.0);
        let offscreen_bounds = RectF::new(1400.0, 900.0, 24.0, 24.0);

        for role in [
            "AXButton",
            "AXLink",
            "AXMenuButton",
            "AXPopUpButton",
            "AXCheckBox",
            "AXRadioButton",
            "AXSwitch",
            "ControlType.Button",
            "ControlType.Hyperlink",
            "ControlType.SplitButton",
            "push button",
            "link",
            "menu button",
        ] {
            assert!(is_unlabeled_interactive_input_role(role));
            assert!(unlabeled_interactive_fallback_label(role).is_some());

            let make = |bounds: RectF| AxNode {
                id: 1,
                role: role.to_string(),
                subrole: None,
                title: String::new(),
                value: None,
                placeholder: None,
                url: None,
                dom_id: None,
                bounds,
                enabled: true,
                focused: false,
                in_popup: false,
                actions: vec!["AXPress".to_string()],
                children: Vec::new(),
            };

            let visible = make(icon_bounds);
            let min_ok = make(min_bounds);
            let narrow = make(tiny_width);
            let short = make(tiny_height);
            let offscreen = make(offscreen_bounds);

            assert!(should_retain_unlabeled_interactive_node(&visible));
            assert!(should_retain_unlabeled_interactive_node(&min_ok));
            assert!(!should_retain_unlabeled_interactive_node(&narrow));
            assert!(!should_retain_unlabeled_interactive_node(&short));
            assert!(should_retain_unlabeled_interactive_node_in_bounds(
                &visible,
                Some(window_bounds)
            ));
            assert!(!should_retain_unlabeled_interactive_node_in_bounds(
                &offscreen,
                Some(window_bounds)
            ));

            // Semantic web flattening keeps valid unlabeled icon buttons and drops < 8px ones.
            let flat = flatten_semantic_web_nodes(&[visible, narrow, short], 16);
            assert_eq!(flat.len(), 1);
            assert_eq!(flat[0].bounds, icon_bounds);
        }

        // Thin slider tracks (e.g. 180x4) are retained while degenerate 4x4 sliders are rejected.
        let thin_slider = AxNode {
            id: 2,
            role: "AXSlider".to_string(),
            subrole: None,
            title: String::new(),
            value: format_slider_value(Some("50"), Some("0"), Some("100")),
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(100.0, 200.0, 180.0, 4.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: Vec::new(),
            children: Vec::new(),
        };
        assert!(should_retain_unlabeled_interactive_node(&thin_slider));
        assert_eq!(
            thin_slider.value.as_deref(),
            Some("val=50 (min=0, max=100)")
        );
        let tiny_slider = AxNode {
            bounds: RectF::new(100.0, 200.0, 4.0, 4.0),
            ..thin_slider
        };
        assert!(!should_retain_unlabeled_interactive_node(&tiny_slider));
    }

    #[test]
    fn verify_ax_set_value_readback_detects_silent_noops_and_exempts_secure_fields() {
        // Exact match and substring match succeed.
        assert!(verify_ax_set_value_readback(
            "echo hello",
            Some("echo hello"),
            Some("AXTextField"),
            None
        ));
        assert!(verify_ax_set_value_readback(
            "echo hello",
            Some("echo hello\n"),
            Some("AXTextArea"),
            None
        ));

        // Silent no-op: None or stale/mismatched readback triggers fallback.
        assert!(!verify_ax_set_value_readback(
            "echo hello",
            None,
            Some("AXTextArea"),
            None
        ));
        assert!(!verify_ax_set_value_readback(
            "echo hello",
            Some("user@host ~ % "),
            Some("AXTextArea"),
            None
        ));
        assert!(!verify_ax_set_value_readback(
            "echo hello",
            Some(""),
            Some("AXTextField"),
            None
        ));

        // Clearing a field with empty value succeeds without keyboard fallback.
        assert!(verify_ax_set_value_readback(
            "",
            Some(""),
            Some("AXTextField"),
            None
        ));
        assert!(verify_ax_set_value_readback(
            "",
            None,
            Some("AXTextField"),
            None
        ));

        // Masked password fields (AXSecureTextField) are exempt from readback verification.
        assert!(verify_ax_set_value_readback(
            "s3cr3t!",
            None,
            Some("AXTextField"),
            Some("AXSecureTextField")
        ));
        assert!(verify_ax_set_value_readback(
            "s3cr3t!",
            Some("*******"),
            Some("AXSecureTextField"),
            None
        ));
    }

    #[test]
    fn datetime_area_segments_preserve_distinct_bounds_and_labels() {
        let make_seg = |id: u32, title: &str, val: &str, x: f32, w: f32| AxNode {
            id,
            role: "AXTextField".to_string(),
            subrole: None,
            title: title.to_string(),
            value: Some(val.to_string()),
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(x, 120.0, w, 22.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: Vec::new(),
            children: Vec::new(),
        };

        let segments = vec![
            make_seg(11, "month", "12", 100.0, 24.0),
            make_seg(12, "day", "30", 130.0, 24.0),
            make_seg(13, "year", "2026", 160.0, 42.0),
            make_seg(14, "hour", "09", 210.0, 22.0),
            make_seg(15, "minute", "45", 238.0, 22.0),
            make_seg(16, "AM/PM", "PM", 266.0, 28.0),
        ];

        let summary = format_datetime_area_summary(&segments).unwrap();
        assert_eq!(
            summary,
            "month=12, day=30, year=2026, hour=09, minute=45, AM/PM=PM"
        );

        let dt_area = vec![AxNode {
            id: 10,
            role: "AXDateTimeArea".to_string(),
            subrole: None,
            title: "Start".to_string(),
            value: Some(summary),
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(100.0, 120.0, 194.0, 22.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: Vec::new(),
            children: segments,
        }];

        for (label, expected_id, expected_x) in [
            ("month", 11, 100.0),
            ("day", 12, 130.0),
            ("year", 13, 160.0),
            ("hour", 14, 210.0),
            ("minute", 15, 238.0),
            ("AM/PM", 16, 266.0),
        ] {
            let found = find_ax_node_by_label(&dt_area, label).unwrap();
            assert_eq!(found.id, expected_id);
            assert_eq!(found.bounds.x, expected_x);
            assert!(found.bounds.width >= MIN_UNLABELED_INTERACTIVE_SIZE);
        }
    }

    #[test]
    fn ocr_disambiguation_prefers_standalone_label_over_higher_sentence() {
        let sentence = OcrLabel {
            text: "Find the email by Grier and forward it".to_string(),
            bounds: RectF::new(120.0, 28.0, 340.0, 18.0),
            confidence: 0.99,
        };
        let short_phrase = OcrLabel {
            text: "From Grier yesterday".to_string(),
            bounds: RectF::new(140.0, 180.0, 160.0, 20.0),
            confidence: 0.95,
        };
        let tight_standalone = OcrLabel {
            text: "Grier (2)".to_string(),
            bounds: RectF::new(140.0, 260.0, 74.0, 20.0),
            confidence: 0.90,
        };
        let exact_row = OcrLabel {
            text: "Grier".to_string(),
            bounds: RectF::new(140.0, 340.0, 56.0, 20.0),
            confidence: 0.86,
        };

        // Tier 1 exact match beats Tier 1 tight standalone, Tier 2 short phrase, and Tier 3 sentence.
        let all_tiers = [
            sentence.clone(),
            short_phrase.clone(),
            tight_standalone.clone(),
            exact_row.clone(),
        ];
        let hit = find_ocr_label_in_list(&all_tiers, "Grier").unwrap();
        assert_eq!(hit.bounds, exact_row.bounds);

        // Tier 1 tight standalone label (len <= query.len() + 4) beats Tier 2 short phrase and Tier 3 sentence.
        let tight_and_lower = [
            sentence.clone(),
            short_phrase.clone(),
            tight_standalone.clone(),
        ];
        let hit = find_ocr_label_in_list(&tight_and_lower, "Grier").unwrap();
        assert_eq!(hit.bounds, tight_standalone.bounds);

        // Tier 2 short phrase (<= 4 words) beats Tier 3 long sentence (> 4 words).
        let phrase_and_sentence = [sentence.clone(), short_phrase.clone()];
        let hit = find_ocr_label_in_list(&phrase_and_sentence, "Grier").unwrap();
        assert_eq!(hit.bounds, short_phrase.bounds);

        // Tier 3 long sentence is still returned when no Tier 1 or Tier 2 match exists.
        let hit = find_ocr_label_in_list(std::slice::from_ref(&sentence), "Grier").unwrap();
        assert_eq!(hit.bounds, sentence.bounds);
    }

    #[test]
    fn ocr_disambiguation_prefers_matches_inside_active_window_bounds() {
        let active_window = RectF::new(200.0, 100.0, 800.0, 600.0);
        let outside_exact = OcrLabel {
            text: "Date:".to_string(),
            bounds: RectF::new(40.0, 40.0, 42.0, 18.0),
            confidence: 0.99,
        };
        let inside_exact = OcrLabel {
            text: "Date:".to_string(),
            bounds: RectF::new(320.0, 240.0, 42.0, 18.0),
            confidence: 0.88,
        };
        let inside_phrase = OcrLabel {
            text: "Date: Today".to_string(),
            bounds: RectF::new(320.0, 280.0, 96.0, 18.0),
            confidence: 0.90,
        };

        // Match inside active window wins even when an outside match has higher confidence.
        let exact_pair = [outside_exact.clone(), inside_exact.clone()];
        let hit =
            find_ocr_label_in_list_in_bounds(&exact_pair, "Date:", Some(active_window)).unwrap();
        assert_eq!(hit.bounds, inside_exact.bounds);

        // Short phrase inside active window wins over an exact match outside active window.
        let phrase_pair = [outside_exact.clone(), inside_phrase.clone()];
        let hit =
            find_ocr_label_in_list_in_bounds(&phrase_pair, "Date:", Some(active_window)).unwrap();
        assert_eq!(hit.bounds, inside_phrase.bounds);

        // Falls back to outside match when nothing matches inside active window bounds.
        let hit = find_ocr_label_in_list_in_bounds(
            std::slice::from_ref(&outside_exact),
            "Date:",
            Some(active_window),
        )
        .unwrap();
        assert_eq!(hit.bounds, outside_exact.bounds);
    }

    #[test]
    fn single_char_sheet_toggles_in_popup_are_retained_and_matched() {
        let make_toggle = |id: u32, role: &str, title: &str, in_popup: bool, x: f32| AxNode {
            id,
            role: role.to_string(),
            subrole: None,
            title: title.to_string(),
            value: Some("0".to_string()),
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(x, 220.0, 24.0, 24.0),
            enabled: true,
            focused: false,
            in_popup,
            actions: vec!["AXPress".to_string()],
            children: Vec::new(),
        };

        assert!(is_popup_container_role("AXSheet", None));
        assert!(is_popup_container_role("AXPopover", None));

        // Background static text and background button with matching 1-char labels.
        let bg_static = AxNode {
            id: 1,
            role: "AXStaticText".to_string(),
            subrole: None,
            title: "W".to_string(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(40.0, 40.0, 16.0, 16.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: Vec::new(),
            children: Vec::new(),
        };
        let bg_button = make_toggle(2, "AXButton", "M", false, 60.0);

        // Modal AXSheet containing transparent layout group wrapping 1-char toggles.
        let sheet = AxNode {
            id: 10,
            role: "AXSheet".to_string(),
            subrole: None,
            title: String::new(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(300.0, 160.0, 420.0, 260.0),
            enabled: true,
            focused: false,
            in_popup: true,
            actions: Vec::new(),
            children: vec![AxNode {
                id: 11,
                role: "AXGroup".to_string(),
                subrole: None,
                title: String::new(),
                value: None,
                placeholder: None,
                url: None,
                dom_id: None,
                bounds: RectF::new(320.0, 210.0, 260.0, 40.0),
                enabled: true,
                focused: false,
                in_popup: true,
                actions: Vec::new(),
                children: vec![
                    make_toggle(20, "AXCheckBox", "M", true, 320.0),
                    make_toggle(21, "AXRadioButton", "T", true, 350.0),
                    make_toggle(22, "AXCheckBox", "W", true, 380.0),
                    make_toggle(23, "AXButton", "+", true, 410.0),
                    make_toggle(24, "AXButton", "-", true, 440.0),
                ],
            }],
        };

        let tree = vec![bg_static, bg_button, sheet];
        let pruned = prune_transparent_ax_nodes(&tree);
        let flattened = flatten_semantic_web_nodes(&pruned, 32);

        for (label, expected_id, expected_role) in [
            ("M", 20, "AXCheckBox"),
            ("T", 21, "AXRadioButton"),
            ("W", 22, "AXCheckBox"),
            ("+", 23, "AXButton"),
            ("-", 24, "AXButton"),
        ] {
            let found = find_ax_node_by_label(&pruned, label).unwrap();
            assert_eq!(found.id, expected_id);
            assert_eq!(found.role, expected_role);
            assert!(found.in_popup);
            assert!(flattened.iter().any(|n| n.id == expected_id && n.in_popup));
            assert!(should_retain_unlabeled_interactive_node_in_bounds(
                found, None
            ));
        }
    }

    #[test]
    fn mock_platform_focused_element_is_secure_text_detects_secure_and_normal_fields() {
        let mock = MockPlatform::new();

        // Focused AXSecureTextField -> true.
        mock.set_ax_nodes(vec![AxNode {
            id: 1,
            role: "AXSecureTextField".to_string(),
            subrole: None,
            title: "Password".to_string(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(100.0, 120.0, 240.0, 28.0),
            enabled: true,
            focused: true,
            in_popup: false,
            actions: vec!["AXConfirm".to_string()],
            children: Vec::new(),
        }]);
        assert!(mock.focused_element_is_secure_text());

        // Focused normal AXTextField (even alongside an unfocused AXSecureTextField) -> false.
        mock.set_ax_nodes(vec![
            AxNode {
                id: 1,
                role: "AXTextField".to_string(),
                subrole: None,
                title: "Username".to_string(),
                value: Some("alex".to_string()),
                placeholder: None,
                url: None,
                dom_id: None,
                bounds: RectF::new(100.0, 80.0, 240.0, 28.0),
                enabled: true,
                focused: true,
                in_popup: false,
                actions: Vec::new(),
                children: Vec::new(),
            },
            AxNode {
                id: 2,
                role: "AXSecureTextField".to_string(),
                subrole: None,
                title: "Password".to_string(),
                value: None,
                placeholder: None,
                url: None,
                dom_id: None,
                bounds: RectF::new(100.0, 120.0, 240.0, 28.0),
                enabled: true,
                focused: false,
                in_popup: false,
                actions: Vec::new(),
                children: Vec::new(),
            },
        ]);
        assert!(!mock.focused_element_is_secure_text());

        // Focused nested password role or AXSecureTextField subrole -> true.
        mock.set_ax_nodes(vec![AxNode {
            id: 10,
            role: "AXGroup".to_string(),
            subrole: None,
            title: String::new(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(0.0, 0.0, 400.0, 300.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: Vec::new(),
            children: vec![AxNode {
                id: 11,
                role: "AXTextField".to_string(),
                subrole: Some("AXSecureTextField".to_string()),
                title: "Passphrase".to_string(),
                value: None,
                placeholder: None,
                url: None,
                dom_id: None,
                bounds: RectF::new(100.0, 120.0, 240.0, 28.0),
                enabled: true,
                focused: true,
                in_popup: false,
                actions: Vec::new(),
                children: Vec::new(),
            }],
        }]);
        assert!(mock.focused_element_is_secure_text());

        // Pure macOS AX metadata classifier checks.
        assert!(is_secure_text_ax_element(
            Some("AXSecureTextField"),
            None,
            None
        ));
        assert!(is_secure_text_ax_element(
            Some("AXTextField"),
            Some("AXSecureTextField"),
            None
        ));
        assert!(is_secure_text_ax_element(
            Some("AXTextField"),
            None,
            Some("secure text field")
        ));
        assert!(is_secure_text_ax_element(
            Some("AXTextField"),
            None,
            Some("Password input")
        ));
        assert!(!is_secure_text_ax_element(
            Some("AXTextField"),
            Some("AXSearchField"),
            Some("search text field")
        ));
    }

    #[test]
    fn find_ax_node_by_label_prioritizes_modal_sheet_popup_buttons_over_background() {
        let make_btn =
            |id: u32, role: &str, title: &str, in_popup: bool, actions: Vec<&str>, x: f32| AxNode {
                id,
                role: role.to_string(),
                subrole: None,
                title: title.to_string(),
                value: Some("0".to_string()),
                placeholder: None,
                url: None,
                dom_id: None,
                bounds: RectF::new(x, 200.0, 48.0, 28.0),
                enabled: true,
                focused: false,
                in_popup,
                actions: actions.into_iter().map(String::from).collect(),
                children: Vec::new(),
            };

        let tree = vec![
            // Background window exact interactive buttons.
            make_btn(1, "AXButton", "OK", false, vec!["AXPress"], 40.0),
            make_btn(2, "AXButton", "Cancel", false, vec!["AXPress"], 100.0),
            make_btn(3, "AXButton", "M", false, vec!["AXPress"], 160.0),
            make_btn(4, "AXButton", "W", false, vec!["AXPress"], 200.0),
            // Open modal AXSheet controls (in_popup = true), including one without explicit
            // actions list and one with a glyph suffix that still must outrank background "OK".
            AxNode {
                id: 10,
                role: "AXSheet".to_string(),
                subrole: None,
                title: String::new(),
                value: None,
                placeholder: None,
                url: None,
                dom_id: None,
                bounds: RectF::new(260.0, 140.0, 420.0, 260.0),
                enabled: true,
                focused: false,
                in_popup: true,
                actions: Vec::new(),
                children: vec![
                    make_btn(20, "AXCheckBox", "M", true, Vec::new(), 300.0),
                    make_btn(21, "AXRadioButton", "W", true, vec!["AXPress"], 340.0),
                    make_btn(22, "AXButton", "OK ⏎", true, vec!["AXPress"], 560.0),
                    make_btn(23, "AXButton", "Cancel", true, vec!["AXPress"], 490.0),
                ],
            },
        ];

        for (label, expected_id) in [("M", 20), ("W", 21), ("OK", 22), ("Cancel", 23)] {
            let found = find_ax_node_by_label(&tree, label).unwrap();
            assert_eq!(
                found.id, expected_id,
                "label {label} should pick sheet node"
            );
            assert!(found.in_popup);
        }
    }

    #[test]
    fn should_fallback_click_after_ax_press_only_for_unchanged_toggles() {
        // Unchanged checkbox / radio button triggers physical click fallback.
        assert!(should_fallback_click_after_ax_press(
            Some("AXCheckBox"),
            Some("0"),
            Some("0")
        ));
        assert!(should_fallback_click_after_ax_press(
            Some("AXRadioButton"),
            Some("1"),
            Some("1")
        ));
        // Changed checkbox / radio button does NOT double-click.
        assert!(!should_fallback_click_after_ax_press(
            Some("AXCheckBox"),
            Some("0"),
            Some("1")
        ));
        assert!(!should_fallback_click_after_ax_press(
            Some("AXRadioButton"),
            Some("1"),
            Some("0")
        ));
        // Stateful toggle AXButton with unchanged 0/1/true/false triggers fallback; push AXButton does not.
        assert!(should_fallback_click_after_ax_press(
            Some("AXButton"),
            Some("0"),
            Some("0")
        ));
        assert!(should_fallback_click_after_ax_press(
            Some("AXButton"),
            Some("1"),
            Some("1")
        ));
        assert!(should_fallback_click_after_ax_press(
            Some("AXButton"),
            Some("true"),
            Some("true")
        ));
        assert!(should_fallback_click_after_ax_press(
            Some("AXButton"),
            Some("false"),
            Some("false")
        ));
        assert!(should_fallback_click_after_ax_press(
            Some("ControlType.Button"),
            Some("0"),
            Some("0")
        ));
        assert!(!should_fallback_click_after_ax_press(
            Some("AXButton"),
            Some("0"),
            Some("1")
        ));
        assert!(!should_fallback_click_after_ax_press(
            Some("AXButton"),
            None,
            None
        ));
    }

    #[test]
    fn draw_red_crosshair_bgra_paints_red_center_with_white_outline_and_clips_edges() {
        let w = 64usize;
        let h = 64usize;
        let mut buf = vec![40u8; w * h * 4];
        draw_red_crosshair_bgra(&mut buf, w, h, 32, 32);

        let pixel = |buf: &[u8], x: usize, y: usize| -> [u8; 4] {
            let idx = (y * w + x) * 4;
            [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]]
        };

        // Center and arm interiors are solid red in BGRA ([0, 0, 255, 255]).
        assert_eq!(pixel(&buf, 32, 32), [0, 0, 255, 255]);
        assert_eq!(pixel(&buf, 32 + 14, 32), [0, 0, 255, 255]);
        assert_eq!(pixel(&buf, 32 - 14, 32), [0, 0, 255, 255]);
        assert_eq!(pixel(&buf, 32, 32 + 14), [0, 0, 255, 255]);
        assert_eq!(pixel(&buf, 32, 32 - 14), [0, 0, 255, 255]);

        // 1px outer border around the red arms is solid white ([255, 255, 255, 255]).
        assert_eq!(pixel(&buf, 32 + 15, 32), [255, 255, 255, 255]);
        assert_eq!(pixel(&buf, 32, 32 + 15), [255, 255, 255, 255]);
        assert_eq!(pixel(&buf, 32 + 6, 32 + 2), [255, 255, 255, 255]);

        // Distant background pixel remains untouched.
        assert_eq!(pixel(&buf, 0, 0), [40, 40, 40, 40]);

        // Edge and out-of-bounds centers stay bounds-safe without panicking.
        draw_red_crosshair_bgra(&mut buf, w, h, 0, 0);
        assert_eq!(pixel(&buf, 0, 0), [0, 0, 255, 255]);
        draw_red_crosshair_bgra(&mut buf, w, h, (w as i32) - 1, (h as i32) - 1);
        assert_eq!(pixel(&buf, w - 1, h - 1), [0, 0, 255, 255]);
        draw_red_crosshair_bgra(&mut buf, w, h, -50, -50);
        draw_red_crosshair_bgra(&mut buf, w, h, 500, 500);
    }

    #[test]
    fn compute_luma_thumb_96x54_downsamples_bgra_buffer() {
        let w = 192usize;
        let h = 108usize;
        // Pure white BGRA buffer -> luma 255 (or 254 due to Rec.601 integer shift).
        let bgra = vec![255u8; w * h * 4];
        let thumb = compute_luma_thumb_96x54(&bgra, w, h).expect("valid thumb");
        assert_eq!(thumb.len(), cue_core::cv_watch::GRID_PIXELS);
        assert!(thumb.iter().all(|&v| v >= 254));
    }

    #[test]
    fn mock_platform_stroke_records_polyline_and_validates_points() {
        let mock = crate::mock::MockPlatform::default();
        let pts = [(10.0, 20.0), (50.0, 60.0), (90.0, 30.0)];
        mock.stroke(&pts, 300).expect("stroke should succeed");
        let recorded = mock.recorded_inputs();
        assert_eq!(
            recorded,
            vec![crate::mock::RecordedInput::Stroke {
                points: pts.to_vec(),
                duration_ms: 300,
            }]
        );
        // Fewer than 2 points is rejected cleanly.
        assert!(mock.stroke(&[(10.0, 20.0)], 100).is_err());
    }

    #[test]
    fn ax_snapshot_cache_reuses_fresh_snapshot_preserves_stale_fallback_and_invalidates() {
        let mut cache = AxSnapshotCache::new(
            std::time::Duration::from_millis(250),
            std::time::Duration::from_millis(1500),
        );
        let app = AppInfo {
            name: "Browser".to_string(),
            bundle_id: Some("com.example.browser".to_string()),
            pid: Some(4242),
        };
        let node = AxNode {
            id: 1,
            role: "AXButton".to_string(),
            subrole: None,
            title: "Continue".to_string(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds: RectF::new(10.0, 20.0, 80.0, 30.0),
            enabled: true,
            focused: false,
            in_popup: false,
            actions: vec!["AXPress".to_string()],
            children: Vec::new(),
        };
        let snapshot = AxSnapshot {
            app: app.clone(),
            window_title: "Interactive Canvas".to_string(),
            browser_url: Some("https://example.com/app".to_string()),
            nodes: vec![node],
        };

        let t0 = std::time::Instant::now();
        cache.store(snapshot.clone(), 6, t0);

        // Fresh hit within TTL for same window and <= stored depth.
        let fresh = cache.get_fresh(
            &app,
            "Interactive Canvas",
            6,
            t0 + std::time::Duration::from_millis(100),
        );
        assert_eq!(fresh, Some(snapshot.clone()));

        // Deeper request misses fresh cache.
        assert!(
            cache
                .get_fresh(
                    &app,
                    "Interactive Canvas",
                    8,
                    t0 + std::time::Duration::from_millis(100),
                )
                .is_none()
        );

        // Window title or PID change misses both fresh and stale caches.
        assert!(
            cache
                .get_fresh(
                    &app,
                    "Other Tab",
                    6,
                    t0 + std::time::Duration::from_millis(50),
                )
                .is_none()
        );
        let other_pid_app = AppInfo {
            pid: Some(9999),
            ..app.clone()
        };
        assert!(
            cache
                .get_fresh(
                    &other_pid_app,
                    "Interactive Canvas",
                    6,
                    t0 + std::time::Duration::from_millis(50),
                )
                .is_none()
        );

        // Storing an empty snapshot must NOT wipe previously cached controls.
        let empty = AxSnapshot {
            nodes: Vec::new(),
            ..snapshot.clone()
        };
        cache.store(empty, 6, t0 + std::time::Duration::from_millis(120));

        // After fresh_ttl but before stale_fallback_ttl: fresh misses, stale fallback preserves controls.
        let t_stale = t0 + std::time::Duration::from_millis(600);
        assert!(
            cache
                .get_fresh(&app, "Interactive Canvas", 6, t_stale)
                .is_none()
        );
        assert_eq!(
            cache.get_stale_fallback(&app, "Interactive Canvas", t_stale),
            Some(snapshot)
        );
        assert_eq!(
            cache.get_cached_browser_url(
                &app,
                "Interactive Canvas",
                DEFAULT_AX_STALE_FALLBACK_TTL,
                t_stale,
            ),
            Some("https://example.com/app".to_string())
        );

        // Expired past stale_fallback_ttl misses completely.
        let t_expired = t0 + std::time::Duration::from_millis(2000);
        assert!(
            cache
                .get_stale_fallback(&app, "Interactive Canvas", t_expired)
                .is_none()
        );

        // Input/action invalidation clears ONLY the fresh cache slot so fresh lookups never return
        // stale data, while retaining `last_known_stale` solely for bounded timeout recovery on
        // the exact same app and window.
        cache.invalidate();
        assert!(cache.get_fresh(&app, "Interactive Canvas", 6, t0).is_none());
        assert!(
            cache
                .get_cached_browser_url(
                    &app,
                    "Interactive Canvas",
                    DEFAULT_AX_STALE_FALLBACK_TTL,
                    t0,
                )
                .is_none()
        );
        let (stale_after_invalidate, stale_age) = cache
            .get_stale_fallback_with_age(&app, "Interactive Canvas", t_stale)
            .expect("stale fallback must survive input invalidation for timeout recovery");
        assert_eq!(stale_after_invalidate.window_title, "Interactive Canvas");
        assert_eq!(stale_after_invalidate.nodes.len(), 1);
        assert_eq!(stale_age, std::time::Duration::from_millis(600));
        assert_eq!(
            cache.get_stale_browser_url_fallback(
                &app,
                "Interactive Canvas",
                DEFAULT_AX_STALE_FALLBACK_TTL,
                t_stale,
            ),
            Some("https://example.com/app".to_string())
        );

        // Stale fallback must still reject mismatched window title, PID, bundle_id, or expired age.
        assert!(
            cache
                .get_stale_fallback(&app, "Different Tab", t_stale)
                .is_none()
        );
        assert!(
            cache
                .get_stale_fallback(&other_pid_app, "Interactive Canvas", t_stale)
                .is_none()
        );
        let other_bundle_app = AppInfo {
            bundle_id: Some("com.example.other".to_string()),
            ..app.clone()
        };
        assert!(
            cache
                .get_stale_fallback(&other_bundle_app, "Interactive Canvas", t_stale)
                .is_none()
        );
        assert!(
            cache
                .get_stale_fallback(&app, "Interactive Canvas", t_expired)
                .is_none()
        );
        assert!(DEFAULT_AX_STALE_FALLBACK_TTL <= std::time::Duration::from_secs(10));
    }

    #[test]
    fn screen_capture_fast_visual_only_sharp_marker_and_budget_work_via_trait() {
        let mock = crate::mock::MockPlatform::default();
        let backend: &dyn PlatformBackend = &mock;

        let frame = backend
            .capture_screen_fast_visual_only()
            .expect("fast visual-only capture should succeed");
        assert!(frame.width > 0 && frame.height > 0);

        let sharp_no_marker = backend
            .capture_sharp_with_marker(None)
            .expect("sharp capture without marker should succeed");
        let sharp_with_marker = backend
            .capture_sharp_with_marker(Some((640.0, 360.0)))
            .expect("sharp capture with marker should succeed");
        assert_eq!(sharp_no_marker.width, sharp_with_marker.width);
        assert_eq!(sharp_no_marker.height, sharp_with_marker.height);

        let snap = backend
            .snapshot_tree_with_budget(4, std::time::Duration::from_millis(120))
            .expect("budgeted snapshot should succeed");
        assert_eq!(snap.app.name, "Aere Browser");
    }
}
