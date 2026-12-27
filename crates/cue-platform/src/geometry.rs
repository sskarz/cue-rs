//! Pure-Rust screen geometry, PNG header inspection, and floating HUD / notch placement math.

use serde::{Deserialize, Serialize};

/// Logical screen rectangle (top-left origin).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct RectF {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl RectF {
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn right(&self) -> f32 {
        self.x + self.width
    }

    pub fn bottom(&self) -> f32 {
        self.y + self.height
    }

    pub fn center(&self) -> (f32, f32) {
        (self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    pub fn is_empty(&self) -> bool {
        self.width <= 0.0 || self.height <= 0.0
    }

    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && x <= self.right() && y >= self.y && y <= self.bottom()
    }

    pub fn clamp_point(&self, x: f32, y: f32) -> (f32, f32) {
        let max_x = if self.width > 0.0 {
            self.right()
        } else {
            self.x
        };
        let max_y = if self.height > 0.0 {
            self.bottom()
        } else {
            self.y
        };
        (x.clamp(self.x, max_x), y.clamp(self.y, max_y))
    }
}

/// Hardware notch and menu-bar safe area metrics on displays that have one (e.g. MacBook Pro).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct NotchGeometry {
    pub width: f32,
    pub height: f32,
    pub menu_bar_height: f32,
}

impl NotchGeometry {
    pub const fn new(width: f32, height: f32, menu_bar_height: f32) -> Self {
        Self {
            width,
            height,
            menu_bar_height,
        }
    }
}

/// Primary display logical bounds, backing scale factor, and optional notch metrics.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct DisplayBounds {
    pub bounds: RectF,
    pub scale_factor: f32,
    pub notch: Option<NotchGeometry>,
}

impl DisplayBounds {
    pub const fn new(bounds: RectF, scale_factor: f32) -> Self {
        Self {
            bounds,
            scale_factor,
            notch: None,
        }
    }

    pub const fn with_notch(mut self, notch: NotchGeometry) -> Self {
        self.notch = Some(notch);
        self
    }

    /// Top inset occupied by the OS menu bar or hardware notch.
    pub fn top_safe_inset(&self) -> f32 {
        match self.notch {
            Some(n) => n.menu_bar_height.max(n.height),
            None => 28.0,
        }
    }
}

/// Anchor location for the floating Cue HUD / Seamless Ink Notch window.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum OverlayAnchor {
    /// Seamless Ink Notch flush with the top-center display edge / hardware notch.
    NotchCenter,
    /// Floating pill centered below the top menu bar.
    TopCenter,
    /// Floating card in the top-right corner below the menu bar.
    TopRight,
    /// Floating bar near the bottom-center of the display.
    BottomCenter,
    /// Floating card in the bottom-right corner.
    BottomRight,
    /// Explicit logical coordinates (clamped into display bounds).
    Custom { x: f32, y: f32 },
}

/// Window presentation hints for floating HUD / Seamless Ink Notch overlays.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct OverlayHints {
    pub always_on_top: bool,
    pub non_activating: bool,
    pub click_through: bool,
    pub notch_attached: bool,
    pub anchor: OverlayAnchor,
    pub margin: f32,
}

impl Default for OverlayHints {
    fn default() -> Self {
        Self {
            always_on_top: true,
            non_activating: true,
            click_through: false,
            notch_attached: false,
            anchor: OverlayAnchor::TopCenter,
            margin: 12.0,
        }
    }
}

/// Computed logical window frame and attachment state for a floating overlay.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct OverlayPlacement {
    pub frame: RectF,
    pub attached_to_notch: bool,
    pub anchor: OverlayAnchor,
}

/// Computes a screen-clamped logical frame for a floating Cue HUD or notch-attached overlay.
pub fn compute_overlay_placement(
    display: &DisplayBounds,
    panel_width: f32,
    panel_height: f32,
    hints: &OverlayHints,
) -> OverlayPlacement {
    let screen = display.bounds;
    let margin = hints.margin.max(0.0);
    let clamped_w = panel_width.max(1.0).min(screen.width.max(1.0));
    let clamped_h = panel_height.max(1.0).min(screen.height.max(1.0));

    let effective_anchor = if hints.notch_attached {
        OverlayAnchor::NotchCenter
    } else {
        hints.anchor
    };

    let (raw_x, raw_y, width, height, attached_to_notch) = match effective_anchor {
        OverlayAnchor::NotchCenter => {
            let (target_w, target_h) = if let Some(notch) = display.notch {
                (
                    clamped_w.max(notch.width).min(screen.width.max(1.0)),
                    clamped_h.max(notch.height).min(screen.height.max(1.0)),
                )
            } else {
                (clamped_w, clamped_h)
            };
            let x = screen.x + (screen.width - target_w) * 0.5;
            let y = screen.y;
            (x, y, target_w, target_h, true)
        }
        OverlayAnchor::TopCenter => {
            let x = screen.x + (screen.width - clamped_w) * 0.5;
            let y = screen.y + display.top_safe_inset() + margin;
            (x, y, clamped_w, clamped_h, false)
        }
        OverlayAnchor::TopRight => {
            let x = screen.right() - clamped_w - margin;
            let y = screen.y + display.top_safe_inset() + margin;
            (x, y, clamped_w, clamped_h, false)
        }
        OverlayAnchor::BottomCenter => {
            let x = screen.x + (screen.width - clamped_w) * 0.5;
            let y = screen.bottom() - clamped_h - margin;
            (x, y, clamped_w, clamped_h, false)
        }
        OverlayAnchor::BottomRight => {
            let x = screen.right() - clamped_w - margin;
            let y = screen.bottom() - clamped_h - margin;
            (x, y, clamped_w, clamped_h, false)
        }
        OverlayAnchor::Custom { x, y } => (x, y, clamped_w, clamped_h, false),
    };

    let max_x = (screen.right() - width).max(screen.x);
    let max_y = (screen.bottom() - height).max(screen.y);
    let x = raw_x.clamp(screen.x, max_x);
    let y = raw_y.clamp(screen.y, max_y);

    OverlayPlacement {
        frame: RectF::new(x, y, width, height),
        attached_to_notch,
        anchor: effective_anchor,
    }
}

/// Reads `(width, height)` from a PNG file's IHDR chunk without decoding pixel data.
pub fn parse_png_dimensions(png_bytes: &[u8]) -> Option<(u32, u32)> {
    const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if png_bytes.len() < 24 {
        return None;
    }
    if png_bytes[..8] != PNG_SIGNATURE {
        return None;
    }
    if &png_bytes[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes([png_bytes[16], png_bytes[17], png_bytes[18], png_bytes[19]]);
    let height = u32::from_be_bytes([png_bytes[20], png_bytes[21], png_bytes[22], png_bytes[23]]);
    Some((width, height))
}
