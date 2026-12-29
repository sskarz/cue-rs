//! Lockstep AI Cursor ("Cue Companion") overlay — 1:1 port of the Swift
//! lockstep cursor overlay (`LockstepCursorView` / `PreFlightSpotlightBoxView` in
//! `HUDOverlayController.swift` and `CursorOverlayState` in `AppState.swift`).
//!
//! # What it draws (exact Swift geometry & colours)
//!
//! * **Hand-drawn Scribble pointer arrow** — 22 × 27 pt, `CueScribblePen.linePoints` wobble 0.35
//!   (seed `cue.cursor.arrow`), card fill, 1.9 pt round ink stroke, plus a hard 50 % checkerboard
//!   offset shadow (`(+3, +3)`, 1.5 pt cells, clipped to the arrow).
//! * **Cursor-red click ripple ring** — 34 × 34 pt hand-drawn loop (`wobble 0.85`, seed
//!   `cue.cursor.ring`, 2.6 pt round accent stroke) that scales `0.25 → 1.32` while fading
//!   `0.96 → 0.0` over `fastStart` 250 ms, with a 1.0 → 0.90 → 1.0 press dip
//!   (80 ms down, 140 ms hold, 120 ms release) and a 500 ms click banner.
//! * **Compact Scribble badge** — `Cue · Clicking…` / `Cue · Typing…` / `Cue · Working`
//!   (or a caller-supplied label) in SF Pro Rounded semibold 11 pt, 5.5 pt accent dot, 9 pt/4 pt
//!   padding, wobbly 9 pt pill (`wobble 0.35`, seed `cue.cursor.pill`, 1.6 pt ink stroke) over a
//!   hard checker shadow (`(+2, +2)`), plus the mini 20 pt Cue index-card mascot peeking beside
//!   the pill at `(-6, -13)`.
//! * **Pre-Flight spotlight** — pulsing cursor-red wobbly box around the confirmation target
//!   (`target` expanded by 6 pt, min 36 × 28, corner 10, wobble 0.6, seed `preflight.<summary>`)
//!   and its summary pill floating 20 pt above the box (`max(34, minY - 20)`).
//!
//! # Platform behaviour
//!
//! * **macOS** (`#[cfg(target_os = "macos")]`): a native, click-through
//!   (`ignoresMouseEvents = YES`), non-activating borderless `NSPanel` per display
//!   (`NSStatusWindowLevel`, `canJoinAllSpaces | stationary | fullScreenAuxiliary | ignoresCycle`,
//!   clear background, no shadow) hosts a flipped `NSView` that renders the overlay with
//!   CoreGraphics + AppKit text. A 60 fps `NSTimer` advances the model while something is
//!   animating, and windows are torn down on [`AiCursorOverlay::hide`] so the WindowServer holds
//!   no backing store while idle. When `NSApp` is not running (CLI/tests/worker threads) the
//!   overlay stays a pure state machine.
//! * **Windows / Linux**: clean no-op native stubs; callers drive animation with
//!   [`AiCursorOverlay::advance`] and draw from [`AiCursorOverlay::snapshot`].
//!
//! # Driving the animation
//!
//! * On macOS with a live `NSApplication` on the main thread the native timer is the clock and
//!   [`AiCursorOverlay::advance`] is a no-op (so callers cannot double-advance it).
//! * Everywhere else (Windows/Linux, unit tests, before `NSApp` exists) call
//!   `overlay.advance(dt)` (e.g. `1.0 / 60.0`) while [`AiCursorOverlay::is_animating`] is true.
#![allow(dead_code)]

use std::collections::VecDeque;
#[cfg(target_os = "macos")]
use std::sync::Weak;
use std::sync::{Arc, Mutex};

use crate::geometry::RectF;

// ---------------------------------------------------------------------------
// Labels & layout constants (Lockstep AI Cursor v2 / a32 + CueTheme.Metrics)
// ---------------------------------------------------------------------------

/// Badge label while the cursor is idle / working (`isClickActive == false`).
pub const LABEL_WORKING: &str = "Cue · Working";
/// Badge label during the 500 ms click banner (`isClickActive == true`).
pub const LABEL_CLICKING: &str = "Cue · Clicking…";
/// Badge label during a double-click action.
pub const LABEL_DOUBLE_CLICKING: &str = "Cue · Double-click";
/// Badge label during a right-click action.
pub const LABEL_RIGHT_CLICKING: &str = "Cue · Right-click";
/// Badge label while hovering / gliding to a target.
pub const LABEL_MOVING: &str = "Cue · Hovering";
/// Badge label while Cue is typing on the user's behalf.
pub const LABEL_TYPING: &str = "Cue · Typing…";
/// Badge label while triggering a keyboard shortcut chord.
pub const LABEL_KEY_COMBO: &str = "Cue · Shortcut";
/// Badge label while scrolling downward.
pub const LABEL_SCROLL_DOWN: &str = "Cue · Scroll down";
/// Badge label while scrolling upward.
pub const LABEL_SCROLL_UP: &str = "Cue · Scroll up";
/// Badge label while scrolling left.
pub const LABEL_SCROLL_LEFT: &str = "Cue · Scroll left";
/// Badge label while scrolling right.
pub const LABEL_SCROLL_RIGHT: &str = "Cue · Scroll right";
/// Badge label while dragging an item.
pub const LABEL_DRAGGING: &str = "Cue · Dragging";
/// Badge label right after dropping a dragged item.
pub const LABEL_DROPPED: &str = "Cue · Dropped";
/// Badge label while opening an app or URL.
pub const LABEL_LAUNCHING: &str = "Cue · Opening";
/// Default pill label for [`AiCursorOverlay::show_spotlight`].
pub const LABEL_SPOTLIGHT: &str = "Confirm";

/// Pointer arrow width in points.
pub const CURSOR_ARROW_W: f32 = 22.0;
/// Pointer arrow height in points.
pub const CURSOR_ARROW_H: f32 = 27.0;
/// Pointer arrow outline stroke width (`StrokeStyle(lineWidth: 1.9)`).
pub const CURSOR_ARROW_STROKE: f32 = 1.9;
/// Pointer arrow wobble in `CueScribblePen.linePoints` units.
pub const CURSOR_ARROW_WOBBLE: f32 = 0.35;
/// Hard checker shadow offset of the arrow (`(+3, +3)`).
pub const CURSOR_ARROW_SHADOW_OFFSET: f32 = 3.0;

/// Click ripple canvas size (loop drawn in the inset-by-3 rect, 28 × 28).
pub const RIPPLE_SIZE: f32 = 34.0;
/// Click ripple loop inset (`insetBy(dx: 3, dy: 3)`).
pub const RIPPLE_INSET: f32 = 3.0;
/// Click ripple wobble (`wobble: 0.85`).
pub const RIPPLE_WOBBLE: f32 = 0.85;
/// Click ripple / spotlight stroke width (`CueTheme.Metrics.marker`).
pub const CURSOR_MARKER_STROKE: f32 = 2.6;

/// Ripple scale at the moment of the click (`pulseScale = 0.25`).
pub const RIPPLE_SCALE_FROM: f32 = 0.25;
/// Ripple scale when fully expanded (`pulseScale = 1.32`).
pub const RIPPLE_SCALE_TO: f32 = 1.32;
/// Ripple opacity at the moment of the click (`pulseOpacity = 0.96`).
pub const RIPPLE_OPACITY_FROM: f32 = 0.96;
/// Arrow scale during the crisp a32 press dip (`pressScale = 0.84`).
pub const PRESS_SCALE: f32 = 0.84;

/// Spring glide stiffness (a32 Snappy default).
pub const SPRING_STIFFNESS: f32 = 410.0;
/// Spring glide damping (critically damped / snappy settle).
pub const SPRING_DAMPING: f32 = 35.0;
/// Minimum curved glide duration in seconds.
pub const SPRING_DUR_MIN: f32 = 0.11;
/// Maximum curved glide duration in seconds.
pub const SPRING_DUR_MAX: f32 = 0.24;
/// Additional glide duration per point of travel.
pub const SPRING_DUR_PER_PX: f32 = 0.00018;
/// Natural curved arc bow ratio relative to distance.
pub const SPRING_BOW_RATIO: f32 = 0.06;
/// Maximum natural curved arc bow in points.
pub const SPRING_BOW_MAX: f32 = 24.0;
/// Velocity-driven banking tilt scale (radians per 60-fps px/frame).
pub const SPRING_TILT_SCALE: f32 = 0.011;
/// Maximum velocity banking tilt in radians (~12.6 deg, under 14 deg).
pub const SPRING_TILT_MAX_RAD: f32 = 0.22;
/// Maximum number of samples retained in the fading vermilion ink trail ring buffer.
pub const TRAIL_MAX_SAMPLES: usize = 14;
/// Lifetime of each ink trail sample in seconds before dissipating completely.
pub const TRAIL_LIFETIME_SECS: f32 = 0.22;
/// Stroke width of the vermilion ink trail at the cursor tip.
pub const TRAIL_STROKE_WIDTH: f32 = 2.3;
/// Distance threshold (pt) below which the spring snaps to target.
pub const SPRING_SETTLE_DIST: f32 = 0.35;
/// Speed threshold (pt/s) below which the spring snaps to target.
pub const SPRING_SETTLE_VEL: f32 = 4.0;

/// Click ripple duration (`CueMotion.Timing.cap`, 0.25 s).
pub const RIPPLE_DURATION: f32 = 0.25;
/// Click ripple duration under Reduce Motion (`CueMotion.Timing.reduceMotionFade`, 0.10 s linear).
pub const RIPPLE_REDUCE_DURATION: f32 = 0.10;
/// Press dip duration (`CueMotion.Timing.quickExit`, 0.08 s).
pub const PRESS_DOWN_DURATION: f32 = 0.08;
/// Delay before the press springs back (`Task.sleep(140_000_000)`).
pub const PRESS_RESET_DELAY: f32 = 0.14;
/// Press release duration (`CueMotion.Timing.barIn`, 0.12 s).
pub const PRESS_RELEASE_DURATION: f32 = 0.12;
/// Extra time the click banner stays active after the press reset (`Task.sleep(360_000_000)`).
pub const CLICK_BANNER_HOLD: f32 = 0.36;
/// Total click banner lifetime: 140 ms + 360 ms = 500 ms.
pub const CLICK_ACTIVE_DURATION: f32 = PRESS_RESET_DELAY + CLICK_BANNER_HOLD;

/// Badge pill offset from the pointer tip (`offset(x: 20, y: 20)`).
pub const BADGE_OFFSET: f32 = 20.0;
/// Badge pill corner radius (`CueWobblyRect(cornerRadius: 9, …)`).
pub const BADGE_CORNER_RADIUS: f32 = 9.0;
/// Badge pill wobble (`CueTheme.Metrics.toggleWobble`).
pub const BADGE_WOBBLE: f32 = 0.35;
/// Badge pill checker-shadow offset (`CueTheme.Metrics.toggleShadowOffset`).
pub const BADGE_SHADOW_OFFSET: f32 = 2.0;
/// Badge pill outline stroke width (`1.6`).
pub const BADGE_STROKE: f32 = 1.6;
/// Badge horizontal padding (`padding(.horizontal, 9)`).
pub const BADGE_PAD_H: f32 = 9.0;
/// Badge vertical padding (`padding(.vertical, 4)`).
pub const BADGE_PAD_V: f32 = 4.0;
/// Accent dot diameter (`frame(width: 5.5, height: 5.5)`).
pub const BADGE_DOT_SIZE: f32 = 5.5;
/// Spacing between accent dot and label (`HStack(spacing: 5)`).
pub const BADGE_DOT_GAP: f32 = 5.0;
/// Badge label font size (`bodyFont(size: 11, weight: .semibold)`).
pub const BADGE_FONT_SIZE: f32 = 11.0;

/// Hard checkerboard cell size (`CueTheme.Metrics.checkerCell`).
pub const CHECKER_CELL: f32 = 1.5;

/// Mini Cue mascot size (`CueMark(size: 20, …)`).
pub const MARK_SIZE: f32 = 20.0;
/// Mini Cue mascot horizontal offset from the badge's trailing edge (`offset(x: -6)`).
pub const MARK_OFFSET_X: f32 = -6.0;
/// Mini Cue mascot vertical offset above the badge top (`offset(y: -13)`).
pub const MARK_OFFSET_Y: f32 = -13.0;

/// Spotlight box expansion around the target (`localRect.minX - 6`, `+12` size).
pub const SPOTLIGHT_EXPAND: f32 = 6.0;
/// Spotlight box minimum width (`max(36, localRect.width + 12)`).
pub const SPOTLIGHT_MIN_W: f32 = 36.0;
/// Spotlight box minimum height (`max(28, localRect.height + 12)`).
pub const SPOTLIGHT_MIN_H: f32 = 28.0;
/// Spotlight box corner radius (`CueTheme.Metrics.compactCornerRadius`).
pub const SPOTLIGHT_CORNER_RADIUS: f32 = 10.0;
/// Spotlight box wobble (`CueTheme.Metrics.cardWobble`).
pub const SPOTLIGHT_WOBBLE: f32 = 0.6;
/// Spotlight fill opacity when `pulse == false` / `pulse == true`.
pub const SPOTLIGHT_FILL_LOW: f32 = 0.05;
pub const SPOTLIGHT_FILL_HIGH: f32 = 0.12;
/// Spotlight stroke opacity when `pulse == false` / `pulse == true`.
pub const SPOTLIGHT_STROKE_LOW: f32 = 0.72;
pub const SPOTLIGHT_STROKE_HIGH: f32 = 1.0;
/// Spotlight stroke scale when `pulse == false` / `pulse == true`.
pub const SPOTLIGHT_SCALE_LOW: f32 = 0.995;
pub const SPOTLIGHT_SCALE_HIGH: f32 = 1.015;
/// Spotlight summary pill corner radius (`CueTheme.Metrics.inputCornerRadius`).
pub const SPOTLIGHT_PILL_CORNER_RADIUS: f32 = 8.0;
/// Spotlight summary pill wobble (`CueTheme.Metrics.buttonWobble`).
pub const SPOTLIGHT_PILL_WOBBLE: f32 = 0.7;
/// Spotlight summary pill checker shadow offset (`CueTheme.Metrics.compactShadowOffset`).
pub const SPOTLIGHT_PILL_SHADOW_OFFSET: f32 = 3.0;
/// Spotlight summary pill stroke width (`CueTheme.Metrics.line`).
pub const SPOTLIGHT_PILL_STROKE: f32 = 1.75;
/// Spotlight summary pill padding (`padding(.horizontal, 10)`, `padding(.vertical, 5)`).
pub const SPOTLIGHT_PILL_PAD_H: f32 = 10.0;
pub const SPOTLIGHT_PILL_PAD_V: f32 = 5.0;
/// Spotlight summary pill dot and spacing (`Circle().frame(6)`, `HStack(spacing: 6)`).
pub const SPOTLIGHT_DOT_SIZE: f32 = 6.0;
pub const SPOTLIGHT_DOT_GAP: f32 = 6.0;
/// Spotlight summary label font size (`bodyFont(size: 11.5, weight: .semibold)`).
pub const SPOTLIGHT_FONT_SIZE: f32 = 11.5;
/// Spotlight pill vertical lift above the box (`boxRect.minY - 20`).
pub const SPOTLIGHT_PILL_LIFT: f32 = 20.0;
/// Spotlight pill minimum vertical center (`max(34, …)`).
pub const SPOTLIGHT_PILL_MIN_CENTER_Y: f32 = 34.0;
/// One-way duration of the spotlight pulse (`softStart(duration: 0.25).repeatForever(autoreverses: true)`).
pub const SPOTLIGHT_PULSE_HALF_CYCLE: f32 = 0.25;

// ---------------------------------------------------------------------------
// Palette (CueTheme.Swatches.card / ink / accent, light & dark)
// ---------------------------------------------------------------------------

/// 8-bit sRGB colour triple.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgb {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Rgb {
    /// Builds an sRGB colour from 8-bit channels.
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }
}

/// Resolved `card` / `ink` / `accent` colours for the cursor overlay (`CueTheme.Swatches`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CursorPalette {
    /// Paper fill (`card`: `#FFFDF8` light, `#1D1D1B` dark).
    pub card: Rgb,
    /// Ink outline & checker shadow (`ink`: `#151515` light, `#F2F0E8` dark).
    pub ink: Rgb,
    /// Cursor-red accent (`accent`: `#C92A2A` light, `#FF6B6B` dark).
    pub accent: Rgb,
    /// Whether this is the dark palette.
    pub dark: bool,
}

impl CursorPalette {
    /// Light / Warm Paper palette (`dark == false`).
    pub const LIGHT: Self = Self {
        card: Rgb::new(0xFF, 0xFD, 0xF8),
        ink: Rgb::new(0x15, 0x15, 0x15),
        accent: Rgb::new(0xC9, 0x2A, 0x2A),
        dark: false,
    };

    /// Dark / Chalk-on-Slate palette (`dark == true`).
    pub const DARK: Self = Self {
        card: Rgb::new(0x1D, 0x1D, 0x1B),
        ink: Rgb::new(0xF2, 0xF0, 0xE8),
        accent: Rgb::new(0xFF, 0x6B, 0x6B),
        dark: true,
    };

    /// Resolves the palette for the requested color scheme.
    pub const fn resolve(dark: bool) -> Self {
        if dark { Self::DARK } else { Self::LIGHT }
    }

    /// Muted card surface for typing pills and keycap wells (`#F5F2EA` light, `#242421` dark).
    pub const fn card_muted(self) -> Rgb {
        if self.dark {
            Rgb::new(0x24, 0x24, 0x21)
        } else {
            Rgb::new(0xF5, 0xF2, 0xEA)
        }
    }

    /// Secondary ink color for subtle metadata labels (`#524E47` light, `#B2ADA2` dark).
    pub const fn ink_muted(self) -> Rgb {
        if self.dark {
            Rgb::new(0xB2, 0xAD, 0xA2)
        } else {
            Rgb::new(0x52, 0x4E, 0x47)
        }
    }

    /// Tactile 3D keycap bottom lip color (`#D9D3C5` light, `#3A3934` dark).
    pub const fn keycap_lip(self) -> Rgb {
        if self.dark {
            Rgb::new(0x3A, 0x39, 0x34)
        } else {
            Rgb::new(0xD9, 0xD3, 0xC5)
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic Scribble geometry (CueTheme.swift `seed(for:)` / `CueScribblePen`)
// ---------------------------------------------------------------------------

/// FNV-1a 64-bit seed, matching `CueTheme.seed(for:)`.
pub fn fnv1a_seed(key: &str) -> u64 {
    let mut hash: u64 = 14_695_981_039_346_656_037;
    for byte in key.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(1_099_511_628_211);
    }
    hash
}

/// Seed of the pointer arrow (`CueTheme.seed(for: "cue.cursor.arrow")`).
pub fn cursor_arrow_seed() -> u64 {
    fnv1a_seed("cue.cursor.arrow")
}

/// Seed of the click ripple ring (`CueTheme.seed(for: "cue.cursor.ring")`).
pub fn cursor_ring_seed() -> u64 {
    fnv1a_seed("cue.cursor.ring")
}

/// Seed of the badge pill (`CueTheme.seed(for: "cue.cursor.pill")`).
pub fn cursor_pill_seed() -> u64 {
    fnv1a_seed("cue.cursor.pill")
}

/// Seed of a Pre-Flight spotlight frame/pill pair (`CueTheme.seed(for: "preflight.\(summary)")`).
pub fn spotlight_seed(label: &str) -> u64 {
    fnv1a_seed(&format!("preflight.{label}"))
}

fn value_noise(x: f32, seed: u64) -> f32 {
    let xi = x.floor();
    let t = x - xi;
    let smooth = t * t * (3.0 - 2.0 * t);
    let a = hash_unit(xi as i64, seed);
    let b = hash_unit(xi as i64 + 1, seed);
    (a + (b - a) * smooth) * 2.0 - 1.0
}

fn hash_unit(i: i64, seed: u64) -> f32 {
    let mut h = seed ^ (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h & 0xFFFF_FFFF) as f32 / 0xFFFF_FFFF_u32 as f32
}

/// 2-octave smooth value noise in `[-1, 1]`, matching `CueScribblePen.noise(_:seed:)`.
pub fn noise(x: f32, seed: u64) -> f32 {
    let primary = value_noise(x, seed);
    let secondary = value_noise(x * 2.7 + 17.3, seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
    primary * 0.78 + secondary * 0.22
}

/// Subdivided line points with perpendicular deterministic wobble, matching
/// `CueScribblePen.linePoints(from:to:wobble:seed:step:)`.
pub fn line_points(
    from: (f32, f32),
    to: (f32, f32),
    wobble: f32,
    seed: u64,
    step: f32,
) -> Vec<(f32, f32)> {
    let dx = to.0 - from.0;
    let dy = to.1 - from.1;
    let length = dx.hypot(dy);
    if length <= 0.01 {
        return vec![from, to];
    }
    let nx = -dy / length;
    let ny = dx / length;
    let segments = ((length / step.max(3.0)).ceil() as usize).max(2);
    let mut points = Vec::with_capacity(segments + 1);
    for i in 0..=segments {
        let t = i as f32 / segments as f32;
        // Taper wobble cleanly to 0 at endpoints so corners join crisply.
        let taper = (t * std::f32::consts::PI).sin();
        let offset = noise(t * (length / 18.0).max(1.5), seed) * wobble * taper;
        points.push((from.0 + dx * t + nx * offset, from.1 + dy * t + ny * offset));
    }
    points
}

/// A recorded Scribble vector path command.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathCmd {
    Move(f32, f32),
    Line(f32, f32),
    Quad { control: (f32, f32), to: (f32, f32) },
    Close,
}

/// A deterministic hand-drawn Scribble path in pen order.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScribblePath {
    pub commands: Vec<PathCmd>,
}

impl ScribblePath {
    /// Smallest axis-aligned rectangle containing every on-curve point (control points ignored).
    pub fn bounds(&self) -> Option<RectF> {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut any = false;
        for cmd in &self.commands {
            let point = match *cmd {
                PathCmd::Move(x, y) | PathCmd::Line(x, y) => Some((x, y)),
                PathCmd::Quad { to: (x, y), .. } => Some((x, y)),
                PathCmd::Close => None,
            };
            if let Some((x, y)) = point {
                any = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
        any.then(|| RectF::new(min_x, min_y, max_x - min_x, max_y - min_y))
    }
}

fn add_rounded_edge(
    path: &mut ScribblePath,
    from: (f32, f32),
    to: (f32, f32),
    edge_seed: u64,
    wobble: f32,
    anchored: bool,
) {
    let dx = to.0 - from.0;
    let dy = to.1 - from.1;
    let length = dx.hypot(dy);
    if length <= 0.5 {
        path.commands.push(PathCmd::Line(to.0, to.1));
        return;
    }
    let nx = -dy / length;
    let ny = dx / length;
    let count = ((length / 16.0).ceil() as usize).max(2);
    for i in 1..=count {
        let t = i as f32 / count as f32;
        let dist = if anchored {
            t * length
        } else {
            t * (length / 18.0).max(1.5) * 18.0
        };
        let taper = (t * std::f32::consts::PI).sin();
        let off = noise(dist / 22.0, edge_seed) * wobble * taper;
        path.commands.push(PathCmd::Line(
            from.0 + dx * t + nx * off,
            from.1 + dy * t + ny * off,
        ));
    }
}

/// Hand-drawn rounded rectangle path in pen order, matching
/// `CueScribblePen.roundedRect(_:cornerRadius:wobble:seed:anchored:)`.
pub fn rounded_rect_path(
    rect: RectF,
    corner_radius: f32,
    wobble: f32,
    seed: u64,
    anchored: bool,
) -> ScribblePath {
    let min_x = rect.x;
    let min_y = rect.y;
    let max_x = rect.x + rect.width;
    let max_y = rect.y + rect.height;
    let mut path = ScribblePath::default();
    if !(rect.width > 1.0 && rect.height > 1.0) {
        path.commands = vec![
            PathCmd::Move(min_x, min_y),
            PathCmd::Line(max_x, min_y),
            PathCmd::Line(max_x, max_y),
            PathCmd::Line(min_x, max_y),
            PathCmd::Close,
        ];
        return path;
    }
    let r = corner_radius.min(rect.width.min(rect.height) / 2.0);
    let top_l = (min_x + r, min_y);
    let top_r = (max_x - r, min_y);
    let right_t = (max_x, min_y + r);
    let right_b = (max_x, max_y - r);
    let bot_r = (max_x - r, max_y);
    let bot_l = (min_x + r, max_y);
    let left_b = (min_x, max_y - r);
    let left_t = (min_x, min_y + r);

    path.commands.push(PathCmd::Move(top_l.0, top_l.1));
    add_rounded_edge(
        &mut path,
        top_l,
        top_r,
        seed.wrapping_add(1),
        wobble,
        anchored,
    );
    path.commands.push(PathCmd::Quad {
        control: (max_x, min_y),
        to: right_t,
    });
    add_rounded_edge(
        &mut path,
        right_t,
        right_b,
        seed.wrapping_add(2),
        wobble,
        anchored,
    );
    path.commands.push(PathCmd::Quad {
        control: (max_x, max_y),
        to: bot_r,
    });
    add_rounded_edge(
        &mut path,
        bot_r,
        bot_l,
        seed.wrapping_add(3),
        wobble,
        anchored,
    );
    path.commands.push(PathCmd::Quad {
        control: (min_x, max_y),
        to: left_b,
    });
    add_rounded_edge(
        &mut path,
        left_b,
        left_t,
        seed.wrapping_add(4),
        wobble,
        anchored,
    );
    path.commands.push(PathCmd::Quad {
        control: (min_x, min_y),
        to: top_l,
    });
    path.commands.push(PathCmd::Close);
    path
}

/// Plain rounded rectangle path (used by the 20 pt mini mascot card, mirroring
/// `CGPath(roundedRect:cornerWidth:cornerHeight:)`).
fn plain_rounded_rect_path(rect: RectF, corner_radius: f32) -> ScribblePath {
    let min_x = rect.x;
    let min_y = rect.y;
    let max_x = rect.x + rect.width;
    let max_y = rect.y + rect.height;
    let r = corner_radius.min(rect.width.min(rect.height) / 2.0);
    let k = r * 0.552_284_8;
    ScribblePath {
        commands: vec![
            PathCmd::Move(min_x + r, min_y),
            PathCmd::Line(max_x - r, min_y),
            PathCmd::Quad {
                control: (max_x - r + k, min_y),
                to: (max_x, min_y + r),
            },
            PathCmd::Line(max_x, max_y - r),
            PathCmd::Quad {
                control: (max_x, max_y - r + k),
                to: (max_x - r, max_y),
            },
            PathCmd::Line(min_x + r, max_y),
            PathCmd::Quad {
                control: (min_x + r - k, max_y),
                to: (min_x, max_y - r),
            },
            PathCmd::Line(min_x, min_y + r),
            PathCmd::Quad {
                control: (min_x, min_y + r - k),
                to: (min_x + r, min_y),
            },
            PathCmd::Close,
        ],
    }
}

/// Hand-drawn wobbly pointer arrow, matching `ScribbleCursorArrowShape.path(in:)`.
///
/// Vertices are authored in a 20 × 25 design box and scaled to `rect`; every edge is subdivided
/// with `line_points(wobble: 0.35, seed: seed &+ i &* 31, step: 6)`.
pub fn cursor_arrow_path(rect: RectF, seed: u64) -> ScribblePath {
    let sx = rect.width / 20.0;
    let sy = rect.height / 25.0;
    let ox = rect.x;
    let oy = rect.y;
    let vertices: [(f32, f32); 7] = [
        (ox + 0.6 * sx, oy + 0.6 * sy),
        (ox + 0.6 * sx, oy + 20.2 * sy),
        (ox + 5.7 * sx, oy + 15.4 * sy),
        (ox + 9.3 * sx, oy + 23.2 * sy),
        (ox + 12.2 * sx, oy + 21.8 * sy),
        (ox + 8.6 * sx, oy + 14.0 * sy),
        (ox + 15.6 * sx, oy + 14.0 * sy),
    ];
    let mut path = ScribblePath::default();
    for i in 0..vertices.len() {
        let a = vertices[i];
        let b = vertices[(i + 1) % vertices.len()];
        let pts = line_points(
            a,
            b,
            CURSOR_ARROW_WOBBLE,
            seed.wrapping_add((i as u64).wrapping_mul(31)),
            6.0,
        );
        if i == 0
            && let Some(first) = pts.first()
        {
            path.commands.push(PathCmd::Move(first.0, first.1));
        }
        for pt in pts.iter().skip(1) {
            path.commands.push(PathCmd::Line(pt.0, pt.1));
        }
    }
    path.commands.push(PathCmd::Close);
    path
}

/// Hand-drawn overshooting selection loop around `rect`, matching
/// `CueScribblePen.loop(around:wobble:seed:)`.
pub fn loop_path(rect: RectF, wobble: f32, seed: u64) -> ScribblePath {
    let cx = rect.x + rect.width * 0.5;
    let cy = rect.y + rect.height * 0.5;
    let rx = rect.width * 0.5;
    let ry = rect.height * 0.5;
    let steps = 40;
    let total_angle = std::f32::consts::PI * 2.14;
    let start_angle = -std::f32::consts::PI * 0.72;
    let mut path = ScribblePath::default();
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let angle = start_angle + total_angle * t;
        let jitter = 1.0 + noise(t * 7.5, seed) * (wobble / (rx.min(ry)).max(10.0));
        let x = cx + angle.cos() * rx * jitter;
        let y = cy + angle.sin() * ry * jitter;
        if i == 0 {
            path.commands.push(PathCmd::Move(x, y));
        } else {
            path.commands.push(PathCmd::Line(x, y));
        }
    }
    path
}

// ---------------------------------------------------------------------------
// Local cubic-bezier evaluation (mirrors cue-gpui::motion curves for the cursor)
// ---------------------------------------------------------------------------

fn cubic_bezier(x1: f32, y1: f32, x2: f32, y2: f32, x: f32) -> f32 {
    if x.is_nan() || x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let cx = 3.0 * x1;
    let bx = 3.0 * (x2 - x1) - cx;
    let ax = 1.0 - cx - bx;
    let cy = 3.0 * y1;
    let by = 3.0 * (y2 - y1) - cy;
    let ay = 1.0 - cy - by;
    let mut lo = 0.0_f32;
    let mut hi = 1.0_f32;
    let mut t = x;
    for _ in 0..24 {
        let xt = ((ax * t + bx) * t + cx) * t;
        let err = xt - x;
        if err.abs() < 1.0e-6 {
            break;
        }
        if err > 0.0 {
            hi = t;
        } else {
            lo = t;
        }
        let d = (3.0 * ax * t + 2.0 * bx) * t + cx;
        let newton = if d.abs() > 1.0e-6 {
            t - err / d
        } else {
            f32::NAN
        };
        t = if newton.is_finite() && newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
    }
    ((ay * t + by) * t + cy) * t
}

/// `CueMotion.fastStartTimingFunction` — `cubic-bezier(0.2, 0.9, 0.25, 1.0)`.
pub fn fast_start(x: f32) -> f32 {
    cubic_bezier(0.2, 0.9, 0.25, 1.0, x)
}

/// `CueMotion.exitTimingFunction` — `cubic-bezier(0.3, 0.0, 0.9, 0.6)`.
pub fn exit_curve(x: f32) -> f32 {
    cubic_bezier(0.3, 0.0, 0.9, 0.6, x)
}

/// `CueMotion.softStartTimingFunction` — `cubic-bezier(0.25, 0.46, 0.45, 0.94)`.
pub fn soft_start(x: f32) -> f32 {
    cubic_bezier(0.25, 0.46, 0.45, 0.94, x)
}

// ---------------------------------------------------------------------------
// Lockstep AI cursor frame math (Swift lockstep cursor click ripple)
// ---------------------------------------------------------------------------

/// One frame of the click animation, derived from the seconds since the click.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClickFrame {
    /// Ripple ring scale (`pulseScale`: `0.25 → 1.32`).
    pub ripple_scale: f32,
    /// Ripple ring opacity (`pulseOpacity`: `0.96 → 0.0`).
    pub ripple_opacity: f32,
    /// Pointer arrow press scale (`pressScale`: `1.0 → 0.90 → 1.0`).
    pub press_scale: f32,
    /// `isClickActive`: true for the 500 ms click banner window.
    pub is_click_active: bool,
}

impl ClickFrame {
    /// Idle resting values (Swift `@State` initial values: scale 0.25, opacity 0.0, press 1.0).
    pub const IDLE: Self = Self {
        ripple_scale: RIPPLE_SCALE_FROM,
        ripple_opacity: 0.0,
        press_scale: 1.0,
        is_click_active: false,
    };
}

/// Evaluates the Lockstep cursor click animation at `age_secs` seconds after the click.
///
/// Exact Swift behaviour (`fireClickRipple`):
/// * `isClickActive = true` for 500 ms (140 ms press reset sleep + 360 ms banner hold).
/// * Ripple: `pulseScale 0.25 → 1.32`, `pulseOpacity 0.96 → 0.0` over `fastStart` 0.25 s
///   (linear 0.10 s under Reduce Motion).
/// * Press: `1.0 → 0.90` over `fastStart` 0.08 s, held until 140 ms, then `0.90 → 1.0` over
///   `fastStart` 0.12 s; disabled under Reduce Motion.
pub fn click_frame(age_secs: f32, reduce_motion: bool) -> ClickFrame {
    if age_secs.is_nan() || age_secs == f32::INFINITY {
        return ClickFrame::IDLE;
    }
    let age = age_secs.max(0.0);
    let ripple_duration = if reduce_motion {
        RIPPLE_REDUCE_DURATION
    } else {
        RIPPLE_DURATION
    };
    let ripple_progress = (age / ripple_duration).clamp(0.0, 1.0);
    let eased = if reduce_motion {
        ripple_progress
    } else {
        fast_start(ripple_progress)
    };
    let ripple_scale = RIPPLE_SCALE_FROM + (RIPPLE_SCALE_TO - RIPPLE_SCALE_FROM) * eased;
    let ripple_opacity = RIPPLE_OPACITY_FROM * (1.0 - eased);

    let press_scale = if reduce_motion {
        1.0
    } else if age < PRESS_DOWN_DURATION {
        1.0 + (PRESS_SCALE - 1.0) * fast_start(age / PRESS_DOWN_DURATION)
    } else if age < PRESS_RESET_DELAY {
        PRESS_SCALE
    } else if age < PRESS_RESET_DELAY + PRESS_RELEASE_DURATION {
        PRESS_SCALE
            + (1.0 - PRESS_SCALE) * fast_start((age - PRESS_RESET_DELAY) / PRESS_RELEASE_DURATION)
    } else {
        1.0
    };

    ClickFrame {
        ripple_scale,
        ripple_opacity,
        press_scale,
        is_click_active: age < CLICK_ACTIVE_DURATION,
    }
}

/// Evaluates the Pre-Flight spotlight `pulse` (`0.0..=1.0`) at `elapsed_secs`.
///
/// Swift: `withAnimation(CueMotion.softStart(duration: 0.25).repeatForever(autoreverses: true)) { pulse = true }`.
/// Under Reduce Motion the pulse never starts and stays at `0.0`.
pub fn spotlight_pulse(elapsed_secs: f32, reduce_motion: bool) -> f32 {
    if reduce_motion || !elapsed_secs.is_finite() {
        return 0.0;
    }
    let e = elapsed_secs.max(0.0);
    let cycle = e.rem_euclid(SPOTLIGHT_PULSE_HALF_CYCLE * 2.0);
    let half = SPOTLIGHT_PULSE_HALF_CYCLE;
    if cycle <= half {
        soft_start(cycle / half)
    } else {
        1.0 - soft_start((cycle - half) / half)
    }
}

/// Expands a confirmation target into the Pre-Flight spotlight box (`localRect` inset by −6,
/// minimum 36 × 28).
pub fn spotlight_box_rect(target: RectF) -> RectF {
    RectF::new(
        target.x - SPOTLIGHT_EXPAND,
        target.y - SPOTLIGHT_EXPAND,
        (target.width + SPOTLIGHT_EXPAND * 2.0).max(SPOTLIGHT_MIN_W),
        (target.height + SPOTLIGHT_EXPAND * 2.0).max(SPOTLIGHT_MIN_H),
    )
}

/// `autoreverses = true` eased triangle over a `half_cycle_secs` one-way duration.
fn autoreverse_soft(elapsed: f32, half_cycle_secs: f32) -> f32 {
    if half_cycle_secs.is_nan() || half_cycle_secs <= 0.0 || !elapsed.is_finite() {
        return 0.0;
    }
    let phase = elapsed.rem_euclid(half_cycle_secs * 2.0);
    if phase <= half_cycle_secs {
        soft_start(phase / half_cycle_secs)
    } else {
        1.0 - soft_start((phase - half_cycle_secs) / half_cycle_secs)
    }
}

// ---------------------------------------------------------------------------
// Badge / spotlight layout helpers (shared by the native renderer and tests)
// ---------------------------------------------------------------------------

/// Layout of the compact Scribble badge relative to the pointer tip (global top-left coords).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CursorBadgeLayout {
    /// Wobbly pill frame.
    pub pill: RectF,
    /// Accent dot frame.
    pub dot: RectF,
    /// Label text origin (top-left).
    pub text_origin: (f32, f32),
    /// Mini Cue mascot frame (20 × 20).
    pub mark: RectF,
}

/// Computes the exact Swift lockstep cursor badge layout for a pointer tip and measured text
/// size (points).
pub fn cursor_badge_layout(point: (f32, f32), text_size: (f32, f32)) -> CursorBadgeLayout {
    let pill_w = BADGE_PAD_H * 2.0 + BADGE_DOT_SIZE + BADGE_DOT_GAP + text_size.0;
    let pill_h = BADGE_PAD_V * 2.0 + text_size.1;
    let pill = RectF::new(
        point.0 + BADGE_OFFSET,
        point.1 + BADGE_OFFSET,
        pill_w,
        pill_h,
    );
    let dot = RectF::new(
        pill.x + BADGE_PAD_H,
        pill.y + pill.height * 0.5 - BADGE_DOT_SIZE * 0.5,
        BADGE_DOT_SIZE,
        BADGE_DOT_SIZE,
    );
    let text_origin = (
        pill.x + BADGE_PAD_H + BADGE_DOT_SIZE + BADGE_DOT_GAP,
        pill.y + BADGE_PAD_V,
    );
    let mark = RectF::new(
        pill.x + pill.width + MARK_OFFSET_X - MARK_SIZE,
        pill.y + MARK_OFFSET_Y,
        MARK_SIZE,
        MARK_SIZE,
    );
    CursorBadgeLayout {
        pill,
        dot,
        text_origin,
        mark,
    }
}

/// Computes the spotlight summary pill frame for a spotlight box expressed in the same
/// top-left coordinate space as the pill (`position(x: boxRect.midX, y: max(34, boxRect.minY - 20))`).
pub fn spotlight_pill_rect(box_local: RectF, text_size: (f32, f32)) -> RectF {
    let outer_w = SPOTLIGHT_PILL_PAD_H * 2.0 + SPOTLIGHT_DOT_SIZE + SPOTLIGHT_DOT_GAP + text_size.0;
    let outer_h = SPOTLIGHT_PILL_PAD_V * 2.0 + text_size.1;
    let center_x = box_local.x + box_local.width * 0.5;
    let center_y = SPOTLIGHT_PILL_MIN_CENTER_Y.max(box_local.y - SPOTLIGHT_PILL_LIFT);
    RectF::new(
        center_x - outer_w * 0.5,
        center_y - outer_h * 0.5,
        outer_w,
        outer_h,
    )
}

// ---------------------------------------------------------------------------
// PointerJourney (exact port of Swift `PointerJourney.swift`)
// ---------------------------------------------------------------------------

/// Shortest pointer glide in seconds (`PointerJourney.shortest`).
pub const POINTER_SHORTEST_SECS: f32 = 0.09;
/// Longest pointer glide in seconds (`PointerJourney.longest`).
pub const POINTER_LONGEST_SECS: f32 = 0.24;
/// Extra glide time per point of distance (`PointerJourney.perPoint`).
pub const POINTER_SECS_PER_POINT: f32 = 0.00016;
/// Human-like curve bend per point (`PointerJourney.bendPerPoint`).
pub const POINTER_BEND_PER_POINT: f32 = 0.05;
/// Maximum curve bend in points (`PointerJourney.mostBend`).
pub const POINTER_MAX_BEND: f32 = 22.0;
/// Distance below which two points are the same place to the eye (`PointerJourney.near`).
pub const POINTER_NEAR: f32 = 4.0;

/// Euclidean distance between two pointer positions.
pub fn pointer_journey_distance(a: (f32, f32), b: (f32, f32)) -> f32 {
    (b.0 - a.0).hypot(b.1 - a.1)
}

/// Glide duration in seconds (`PointerJourney.duration(from:to:still:)`): `0` when already there
/// or when `still` (Reduce Motion) is set, otherwise `clamp(0.09 + distance * 0.00016, 0.09, 0.24)`.
pub fn pointer_journey_duration(from: (f32, f32), to: (f32, f32), still: bool) -> f32 {
    let distance = pointer_journey_distance(from, to);
    if still || distance < POINTER_NEAR {
        return 0.0;
    }
    (POINTER_SHORTEST_SECS + distance * POINTER_SECS_PER_POINT)
        .clamp(POINTER_SHORTEST_SECS, POINTER_LONGEST_SECS)
}

/// Position along the pointer's curved glide at normalized time `part ∈ [0, 1]`
/// (`PointerJourney.at(from:to:part:)`): cubic ease-out with a slight hand-like bow.
pub fn pointer_journey_at(from: (f32, f32), to: (f32, f32), part: f32) -> (f32, f32) {
    if part >= 1.0 {
        return to;
    }
    let p = if part.is_finite() { part.max(0.0) } else { 0.0 };
    let t = 1.0 - (1.0 - p) * (1.0 - p) * (1.0 - p);
    let dx = to.0 - from.0;
    let dy = to.1 - from.1;
    let distance = dx.hypot(dy);
    if distance < 1.0 {
        return to;
    }
    let bend = (std::f32::consts::PI * t).sin()
        * (distance * POINTER_BEND_PER_POINT).min(POINTER_MAX_BEND)
        * if dx >= 0.0 { -1.0 } else { 1.0 };
    (
        from.0 + dx * t - dy / distance * bend,
        from.1 + dy * t + dx / distance * bend,
    )
}

// ---------------------------------------------------------------------------
// Overlay state model (a32 spring glide + all 10 computer-action animations)
// ---------------------------------------------------------------------------

/// What the Lockstep cursor is doing right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CursorActivity {
    /// Visible and waiting at a target (`Cue · Working`).
    Working,
    /// Performing a single click: 0.84x press dip + double ink ripple + micro brackets.
    Clicking,
    /// Performing a double click: double-bounce tap + twin staggered concentric ink ripples.
    DoubleClicking,
    /// Performing a right click: soft outward pulse + radial menu-dot burst.
    RightClicking,
    /// Swift curved spring glide with soft target hover halo on arrival.
    Moving,
    /// Typing text on the user's behalf (`Cue · Typing…` + live keystroke pill + caret).
    Typing,
    /// Pressing a keyboard shortcut chord: tactile keycap badge beside cursor.
    KeyCombo,
    /// Scrolling in a direction: directional vermilion chevron wave + kinetic ink streaks.
    Scrolling,
    /// Dragging from an origin to a destination: pinch grip + elastic vermilion tether + pop.
    Dragging,
    /// Launching an app or opening a URL: radiant ink-card launch pulse with tag.
    Launching,
    /// Pre-Flight spotlight target awaiting confirmation: breathing vermilion corner-brackets.
    Spotlight,
}

impl CursorActivity {
    /// Default badge text when the caller supplied no custom label.
    pub const fn default_label(self) -> &'static str {
        match self {
            Self::Working | Self::Spotlight => LABEL_WORKING,
            Self::Clicking => LABEL_CLICKING,
            Self::DoubleClicking => LABEL_DOUBLE_CLICKING,
            Self::RightClicking => LABEL_RIGHT_CLICKING,
            Self::Moving => LABEL_MOVING,
            Self::Typing => LABEL_TYPING,
            Self::KeyCombo => LABEL_KEY_COMBO,
            Self::Scrolling => LABEL_SCROLL_DOWN,
            Self::Dragging => LABEL_DRAGGING,
            Self::Launching => LABEL_LAUNCHING,
        }
    }
}

/// One fading vermilion ink trail sample left behind during a spring glide.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrailPoint {
    pub x: f32,
    pub y: f32,
    /// Seconds elapsed since this sample was recorded.
    pub age: f32,
    /// Normalized opacity (`1.0` when fresh -> `0.0` at expiry).
    pub opacity: f32,
}

/// One active expanding vermilion ink ripple ring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RippleSnapshot {
    pub x: f32,
    pub y: f32,
    /// Current radius in points.
    pub radius: f32,
    /// Current stroke opacity (`0.0..=1.0`).
    pub opacity: f32,
    /// Stroke width in points.
    pub line_width: f32,
    /// Deterministic Scribble loop seed.
    pub seed: u64,
}

/// One active micro target-lock corner-bracket flash around a click point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BracketSnapshot {
    pub x: f32,
    pub y: f32,
    /// Current half-extent from center in points.
    pub spread: f32,
    /// Current stroke opacity (`0.0..=1.0`).
    pub opacity: f32,
}

/// Active right-click outward pulse + radial menu-dot burst.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadialBurstSnapshot {
    pub x: f32,
    pub y: f32,
    /// Normalized progress (`0.0..=1.0`).
    pub progress: f32,
    /// Current opacity (`0.0..=1.0`).
    pub opacity: f32,
}

/// Active soft target hover halo on move/hover arrival.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoverHaloSnapshot {
    pub x: f32,
    pub y: f32,
    /// Breathing radius in points.
    pub radius: f32,
    /// Current opacity (`0.0..=1.0`).
    pub opacity: f32,
}

/// Active docked mini typing pill with live keystroke cadence and blinking vermilion caret.
#[derive(Debug, Clone, PartialEq)]
pub struct TypingSnapshot {
    /// Currently revealed prefix of the typed text.
    pub visible_text: String,
    /// Full preview text being typed.
    pub full_text: String,
    /// Whether the vermilion caret is currently lit.
    pub caret_visible: bool,
    /// Subtle vertical keystroke micro-bounce in points (`0.0..=2.0`).
    pub keystroke_bounce: f32,
}

/// Active tactile keycap badge popping beside the cursor (`⌘K`, `⌘C`, `Return`).
#[derive(Debug, Clone, PartialEq)]
pub struct KeycapSnapshot {
    pub x: f32,
    pub y: f32,
    /// Individual keycap labels (e.g. `["⌘", "K"]`).
    pub keys: Vec<String>,
    /// Depressed keystroke vertical offset in points (`0.0..=2.5`).
    pub press_depth: f32,
    /// Entrance/exit opacity (`0.0..=1.0`).
    pub opacity: f32,
}

/// Active directional chevron wave / kinetic ink streaks matching scroll direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScrollSnapshot {
    pub x: f32,
    pub y: f32,
    pub dx: f32,
    pub dy: f32,
    /// Normalized animation progress (`0.0..=1.0`).
    pub progress: f32,
    /// Current opacity (`0.0..=1.0`).
    pub opacity: f32,
}

/// Active drag-and-drop pinch/grip + elastic vermilion dashed tether + release settle pop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DragSnapshot {
    pub from: (f32, f32),
    pub to: (f32, f32),
    /// `true` while the cursor is actively pinching/tethering along the glide.
    pub active: bool,
    /// Release settle pop progress (`0.0..=1.0`) once dropped.
    pub release_progress: f32,
    /// Current tether/pop opacity (`0.0..=1.0`).
    pub opacity: f32,
}

/// Kind of launch tag for `show_open_app` / `show_open_url`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LaunchKind {
    App,
    Url,
}

impl LaunchKind {
    pub const fn tag_prefix(self) -> &'static str {
        match self {
            Self::App => "App",
            Self::Url => "URL",
        }
    }
}

/// Active radiant ink-card launch pulse with app/domain tag (`Calculator`, `Discord`, `github.com`).
#[derive(Debug, Clone, PartialEq)]
pub struct LaunchSnapshot {
    pub kind: LaunchKind,
    pub label: String,
    /// Optional global screen anchor; when `None`, renders near upper-center of primary display.
    pub anchor: Option<(f32, f32)>,
    /// Normalized progress (`0.0..=1.0`).
    pub progress: f32,
    /// Current opacity (`0.0..=1.0`).
    pub opacity: f32,
}

/// Snapshot of the active Pre-Flight spotlight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotlightSnapshot {
    /// Original target rect in global top-left coordinates.
    pub target: RectF,
    /// Expanded wobbly spotlight box in global top-left coordinates.
    pub box_rect: RectF,
    /// Current pulse `0.0..=1.0` (always `0.0` under Reduce Motion).
    pub pulse: f32,
}

/// Complete, renderable state of the cursor overlay at one instant.
#[derive(Debug, Clone, PartialEq)]
pub struct CursorOverlaySnapshot {
    /// Whether any layer should be shown.
    pub visible: bool,
    /// Logical target pointer tip in global top-left coordinates (`agentCursorPoint`).
    pub point: Option<(f32, f32)>,
    /// Live spring-interpolated visual pointer tip in global top-left coordinates.
    pub render_point: Option<(f32, f32)>,
    /// Current spring velocity `(vx, vy)` in points/second.
    pub velocity: (f32, f32),
    /// Velocity-driven banking tilt in radians (`-0.22..=0.22`; `0.0` under Reduce Motion).
    pub tilt_rad: f32,
    /// Fading vermilion ink trail points (oldest -> newest).
    pub trail: Vec<TrailPoint>,
    /// Current activity across all 10 computer actions.
    pub activity: CursorActivity,
    /// Resolved badge label (`Cue · Clicking…`, `Cue · Typing…`, `Cue · Working`, etc.).
    pub badge_label: String,
    /// Monotonic click counter (`agentCursorClickTick`).
    pub click_tick: u64,
    /// `isClickActive` — true for 500 ms after a click / double-click / right-click.
    pub is_click_active: bool,
    /// Primary ripple ring scale (`0.25 → 1.32`).
    pub ripple_scale: f32,
    /// Primary ripple ring opacity (`0.96 → 0.0`).
    pub ripple_opacity: f32,
    /// Arrow press scale (`1.0 → 0.84 → 1.0` on click; double bounce on double-click).
    pub press_scale: f32,
    /// All active expanding vermilion ink ripples (double / twin staggered ripples).
    pub ripples: Vec<RippleSnapshot>,
    /// All active micro target-lock bracket flashes.
    pub brackets: Vec<BracketSnapshot>,
    /// Active right-click radial menu-dot burst, if any.
    pub radial_burst: Option<RadialBurstSnapshot>,
    /// Active soft target hover halo, if any.
    pub hover_halo: Option<HoverHaloSnapshot>,
    /// Active docked typing pill with live keystroke cadence & caret, if any.
    pub typing: Option<TypingSnapshot>,
    /// Active tactile keycap badge, if any.
    pub keycap: Option<KeycapSnapshot>,
    /// Active directional scroll chevron wave, if any.
    pub scroll: Option<ScrollSnapshot>,
    /// Active drag pinch/tether/pop state, if any.
    pub drag: Option<DragSnapshot>,
    /// Active radiant app/URL launch card pulse, if any.
    pub launch: Option<LaunchSnapshot>,
    /// Active spotlight, if any.
    pub spotlight: Option<SpotlightSnapshot>,
    /// Spotlight summary pill text.
    pub spotlight_label: String,
    /// Overlay clock in seconds (drives the mini CueMark sway / acting loop).
    pub clock: f32,
    /// `true` for the dark Scribble palette (`Chalk on Slate`).
    pub dark: bool,
    /// `true` to use the Reduce Motion fades (no spring arc / tilt / trail / bounce / pulse).
    pub reduce_motion: bool,
}

#[derive(Debug, Clone, Copy)]
struct JourneyState {
    from: (f32, f32),
    to: (f32, f32),
    t: f32,
    duration: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PressMode {
    Single,
    Double,
    Soft,
}

#[derive(Debug, Clone, Copy)]
struct PressAnim {
    mode: PressMode,
    age: f32,
}

#[derive(Debug, Clone, Copy)]
struct RippleFx {
    x: f32,
    y: f32,
    age: f32,
    delay: f32,
    duration: f32,
    r_from: f32,
    r_to: f32,
    line_width: f32,
    seed: u64,
}

#[derive(Debug, Clone, Copy)]
struct BracketFx {
    x: f32,
    y: f32,
    age: f32,
    delay: f32,
    duration: f32,
    spread: f32,
}

#[derive(Debug, Clone, Copy)]
struct RadialBurstFx {
    x: f32,
    y: f32,
    age: f32,
    duration: f32,
}

#[derive(Debug, Clone, Copy)]
struct HoverHaloFx {
    x: f32,
    y: f32,
    age: f32,
    duration: f32,
}

#[derive(Debug, Clone)]
struct TypingFx {
    full_text: String,
    shown_chars: usize,
    char_timer: f32,
    bounce: f32,
    age: f32,
}

#[derive(Debug, Clone)]
struct KeycapFx {
    x: f32,
    y: f32,
    keys: Vec<String>,
    age: f32,
    duration: f32,
}

#[derive(Debug, Clone, Copy)]
struct ScrollFx {
    x: f32,
    y: f32,
    dx: f32,
    dy: f32,
    age: f32,
    duration: f32,
}

#[derive(Debug, Clone, Copy)]
struct DragFx {
    from: (f32, f32),
    to: (f32, f32),
    active: bool,
    release_age: f32,
    release_duration: f32,
}

#[derive(Debug, Clone)]
struct LaunchFx {
    kind: LaunchKind,
    label: String,
    anchor: Option<(f32, f32)>,
    age: f32,
    duration: f32,
}

#[derive(Debug, Clone)]
struct Model {
    visible: bool,
    point: Option<(f32, f32)>,
    render_point: Option<(f32, f32)>,
    vx: f32,
    vy: f32,
    tilt_rad: f32,
    journey: Option<JourneyState>,
    trail: VecDeque<TrailPoint>,
    activity: CursorActivity,
    custom_label: Option<String>,
    click_tick: u64,
    click_age: Option<f32>,
    press_anim: Option<PressAnim>,
    ripples: Vec<RippleFx>,
    brackets: Vec<BracketFx>,
    radial_burst: Option<RadialBurstFx>,
    hover_halo: Option<HoverHaloFx>,
    typing_fx: Option<TypingFx>,
    keycap_fx: Option<KeycapFx>,
    scroll_fx: Option<ScrollFx>,
    drag_fx: Option<DragFx>,
    launch_fx: Option<LaunchFx>,
    spotlight_target: Option<RectF>,
    spotlight_custom_label: Option<String>,
    spotlight_age: f32,
    clock: f32,
    dark: bool,
    reduce_motion: bool,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            visible: false,
            point: None,
            render_point: None,
            vx: 0.0,
            vy: 0.0,
            tilt_rad: 0.0,
            journey: None,
            trail: VecDeque::with_capacity(TRAIL_MAX_SAMPLES),
            activity: CursorActivity::Working,
            custom_label: None,
            click_tick: 0,
            click_age: None,
            press_anim: None,
            ripples: Vec::new(),
            brackets: Vec::new(),
            radial_burst: None,
            hover_halo: None,
            typing_fx: None,
            keycap_fx: None,
            scroll_fx: None,
            drag_fx: None,
            launch_fx: None,
            spotlight_target: None,
            spotlight_custom_label: None,
            spotlight_age: 0.0,
            clock: 0.0,
            dark: false,
            reduce_motion: false,
        }
    }
}

fn normalize_label(label: &str) -> Option<String> {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Parses a shortcut chord string (`"cmd+k"`, `"⌘K"`, `"ctrl+c"`, `"Return"`) into tactile
/// keycap labels (`["⌘", "K"]`, `["⌃", "C"]`, `["Return"]`).
pub fn parse_keycap_tokens(chord: &str) -> Vec<String> {
    let trimmed = chord.trim();
    if trimmed.is_empty() {
        return vec!["Return".to_string()];
    }
    if trimmed.contains('+') {
        let mut out = Vec::new();
        for part in trimmed.split('+') {
            let tok = part.trim();
            if tok.is_empty() {
                continue;
            }
            out.push(canonical_keycap_token(tok));
        }
        if !out.is_empty() {
            return out;
        }
    }
    // Handle compact symbol-prefixed chords like "⌘K", "⇧⌘P", "⌥Space".
    let mut chars = trimmed.chars().peekable();
    let mut symbols = Vec::new();
    while let Some(&ch) = chars.peek() {
        if matches!(ch, '⌘' | '⇧' | '⌥' | '⌃') {
            symbols.push(ch.to_string());
            chars.next();
        } else {
            break;
        }
    }
    if !symbols.is_empty() {
        let rest: String = chars.collect();
        let rest = rest.trim();
        if !rest.is_empty() {
            symbols.push(canonical_keycap_token(rest));
        }
        return symbols;
    }
    vec![canonical_keycap_token(trimmed)]
}

fn canonical_keycap_token(token: &str) -> String {
    match token.to_ascii_lowercase().as_str() {
        "cmd" | "command" | "meta" | "super" | "win" => "⌘".to_string(),
        "shift" => "⇧".to_string(),
        "alt" | "opt" | "option" => "⌥".to_string(),
        "ctrl" | "control" => "⌃".to_string(),
        "return" | "enter" => "Return".to_string(),
        "esc" | "escape" => "Esc".to_string(),
        "space" => "Space".to_string(),
        "tab" => "Tab".to_string(),
        "backspace" | "delete" => "⌫".to_string(),
        "up" => "↑".to_string(),
        "down" => "↓".to_string(),
        "left" => "←".to_string(),
        "right" => "→".to_string(),
        _ if token.len() == 1 && token.as_bytes()[0].is_ascii_alphabetic() => {
            token.to_ascii_uppercase()
        }
        _ => token.to_string(),
    }
}

fn sample_spring_curve(from: (f32, f32), to: (f32, f32), progress: f32) -> (f32, f32) {
    let p = progress.clamp(0.0, 1.0);
    let t = 1.0 - (1.0 - p).powi(3);
    let dx = to.0 - from.0;
    let dy = to.1 - from.1;
    let dist = dx.hypot(dy);
    if dist < 1.0 {
        return to;
    }
    let sign = if dx >= 0.0 { -1.0 } else { 1.0 };
    let bend =
        (std::f32::consts::PI * t).sin() * (dist * SPRING_BOW_RATIO).min(SPRING_BOW_MAX) * sign;
    (
        from.0 + dx * t - (dy / dist) * bend,
        from.1 + dy * t + (dx / dist) * bend,
    )
}

fn evaluate_press_anim(anim: PressAnim, reduce_motion: bool) -> Option<f32> {
    if reduce_motion {
        return None;
    }
    let age = anim.age.max(0.0);
    match anim.mode {
        PressMode::Single => {
            if age >= PRESS_RESET_DELAY + PRESS_RELEASE_DURATION {
                return None;
            }
            let scale = if age < PRESS_DOWN_DURATION {
                1.0 + (PRESS_SCALE - 1.0) * fast_start(age / PRESS_DOWN_DURATION)
            } else if age < PRESS_RESET_DELAY {
                PRESS_SCALE
            } else {
                let u = ((age - PRESS_RESET_DELAY) / PRESS_RELEASE_DURATION).clamp(0.0, 1.0);
                // Crisp spring rebound with slight 1.025x settle overshoot.
                let rebound = 1.0 - (-7.5 * u).exp() * (9.5 * u).cos();
                PRESS_SCALE + (1.0 - PRESS_SCALE) * rebound
            };
            Some(scale)
        }
        PressMode::Double => {
            // Two snappy bounces: 0..0.11s and 0.12..0.32s.
            if age >= 0.32 {
                return None;
            }
            let scale = if age < 0.055 {
                1.0 + (PRESS_SCALE - 1.0) * fast_start(age / 0.055)
            } else if age < 0.115 {
                PRESS_SCALE + (0.96 - PRESS_SCALE) * fast_start((age - 0.055) / 0.06)
            } else if age < 0.175 {
                0.96 + (PRESS_SCALE - 0.96) * fast_start((age - 0.115) / 0.06)
            } else {
                let u = ((age - 0.175) / 0.145).clamp(0.0, 1.0);
                let rebound = 1.0 - (-7.5 * u).exp() * (9.5 * u).cos();
                PRESS_SCALE + (1.0 - PRESS_SCALE) * rebound
            };
            Some(scale)
        }
        PressMode::Soft => {
            if age >= 0.24 {
                return None;
            }
            let scale = if age < 0.08 {
                1.0 - 0.08 * fast_start(age / 0.08)
            } else {
                let u = ((age - 0.08) / 0.16).clamp(0.0, 1.0);
                0.92 + 0.08 * (1.0 - (-6.5 * u).exp() * (8.0 * u).cos())
            };
            Some(scale)
        }
    }
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let cleaned: String = text
        .chars()
        .map(|c| {
            if c == '\n' || c == '\r' || c == '\t' {
                ' '
            } else {
                c
            }
        })
        .collect();
    let trimmed = cleaned.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        trimmed.to_string()
    } else {
        let mut s: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}

impl Model {
    fn clear_transient_action_fx(&mut self) {
        self.hover_halo = None;
        self.typing_fx = None;
        self.keycap_fx = None;
        self.scroll_fx = None;
        self.drag_fx = None;
        self.launch_fx = None;
    }

    fn begin_glide(&mut self, tx: f32, ty: f32) {
        self.point = Some((tx, ty));
        let Some(current) = self.render_point else {
            self.render_point = Some((tx, ty));
            self.vx = 0.0;
            self.vy = 0.0;
            self.tilt_rad = 0.0;
            self.journey = None;
            return;
        };
        let dist = (tx - current.0).hypot(ty - current.1);
        if self.reduce_motion || dist < POINTER_NEAR {
            self.render_point = Some((tx, ty));
            self.vx = 0.0;
            self.vy = 0.0;
            self.tilt_rad = 0.0;
            self.journey = None;
            return;
        }
        let duration =
            (SPRING_DUR_MIN + dist * SPRING_DUR_PER_PX).clamp(SPRING_DUR_MIN, SPRING_DUR_MAX);
        self.journey = Some(JourneyState {
            from: current,
            to: (tx, ty),
            t: 0.0,
            duration,
        });
    }

    fn spawn_click_vfx(&mut self, x: f32, y: f32, double: bool) {
        let dur = if self.reduce_motion {
            RIPPLE_REDUCE_DURATION
        } else {
            0.34
        };
        let ring_seed = cursor_ring_seed();
        self.ripples.push(RippleFx {
            x,
            y,
            age: 0.0,
            delay: 0.0,
            duration: dur,
            r_from: 5.0,
            r_to: 24.0,
            line_width: 2.5,
            seed: ring_seed,
        });
        if !self.reduce_motion {
            self.ripples.push(RippleFx {
                x,
                y,
                age: 0.0,
                delay: 0.055,
                duration: 0.36,
                r_from: 8.0,
                r_to: 34.0,
                line_width: 1.5,
                seed: ring_seed.wrapping_add(7),
            });
        }
        self.brackets.push(BracketFx {
            x,
            y,
            age: 0.0,
            delay: 0.0,
            duration: if self.reduce_motion { 0.12 } else { 0.28 },
            spread: 15.0,
        });
        if double {
            self.ripples.push(RippleFx {
                x,
                y,
                age: 0.0,
                delay: if self.reduce_motion { 0.05 } else { 0.125 },
                duration: if self.reduce_motion { 0.12 } else { 0.38 },
                r_from: 6.0,
                r_to: 38.0,
                line_width: 2.2,
                seed: ring_seed.wrapping_add(19),
            });
            if !self.reduce_motion {
                self.brackets.push(BracketFx {
                    x,
                    y,
                    age: 0.0,
                    delay: 0.12,
                    duration: 0.26,
                    spread: 19.0,
                });
            }
        }
    }

    fn move_to(&mut self, x: f32, y: f32, label: &str) {
        self.visible = true;
        self.clear_transient_action_fx();
        self.begin_glide(x, y);
        self.activity = CursorActivity::Moving;
        self.custom_label = normalize_label(label);
        self.click_age = None;
        self.hover_halo = Some(HoverHaloFx {
            x,
            y,
            age: 0.0,
            duration: if self.reduce_motion { 0.25 } else { 0.90 },
        });
    }

    fn show_click(&mut self, x: f32, y: f32, label: &str) {
        self.visible = true;
        self.clear_transient_action_fx();
        self.begin_glide(x, y);
        self.activity = CursorActivity::Clicking;
        self.custom_label = normalize_label(label);
        self.click_tick = self.click_tick.wrapping_add(1);
        self.click_age = Some(0.0);
        self.press_anim = if self.reduce_motion {
            None
        } else {
            Some(PressAnim {
                mode: PressMode::Single,
                age: 0.0,
            })
        };
        self.spawn_click_vfx(x, y, false);
    }

    fn show_double_click(&mut self, x: f32, y: f32, label: &str) {
        self.visible = true;
        self.clear_transient_action_fx();
        self.begin_glide(x, y);
        self.activity = CursorActivity::DoubleClicking;
        self.custom_label = normalize_label(label);
        self.click_tick = self.click_tick.wrapping_add(1);
        self.click_age = Some(0.0);
        self.press_anim = if self.reduce_motion {
            None
        } else {
            Some(PressAnim {
                mode: PressMode::Double,
                age: 0.0,
            })
        };
        self.spawn_click_vfx(x, y, true);
    }

    fn show_right_click(&mut self, x: f32, y: f32, label: &str) {
        self.visible = true;
        self.clear_transient_action_fx();
        self.begin_glide(x, y);
        self.activity = CursorActivity::RightClicking;
        self.custom_label = normalize_label(label);
        self.click_tick = self.click_tick.wrapping_add(1);
        self.click_age = Some(0.0);
        self.press_anim = if self.reduce_motion {
            None
        } else {
            Some(PressAnim {
                mode: PressMode::Soft,
                age: 0.0,
            })
        };
        self.radial_burst = Some(RadialBurstFx {
            x,
            y,
            age: 0.0,
            duration: if self.reduce_motion { 0.14 } else { 0.42 },
        });
    }

    fn show_type(&mut self, x: f32, y: f32, label: &str, preview_text: Option<&str>) {
        self.visible = true;
        self.clear_transient_action_fx();
        self.begin_glide(x, y);
        self.activity = CursorActivity::Typing;
        self.custom_label = normalize_label(label);
        self.click_age = None;
        self.press_anim = None;
        self.ripples.clear();
        self.brackets.clear();
        self.radial_burst = None;
        if let Some(raw) = preview_text.map(str::trim).filter(|t| !t.is_empty()) {
            let full = truncate_preview(raw, 28);
            let initial_chars = if self.reduce_motion {
                full.chars().count()
            } else {
                1.min(full.chars().count())
            };
            self.typing_fx = Some(TypingFx {
                full_text: full,
                shown_chars: initial_chars,
                char_timer: 0.0,
                bounce: 0.0,
                age: 0.0,
            });
        }
    }

    fn show_key_combo(&mut self, x: f32, y: f32, chord: &str) {
        self.visible = true;
        self.clear_transient_action_fx();
        self.begin_glide(x, y);
        self.activity = CursorActivity::KeyCombo;
        let keys = parse_keycap_tokens(chord);
        let joined = keys.join("+");
        self.custom_label = Some(format!("Cue · {joined}"));
        self.click_age = None;
        self.press_anim = if self.reduce_motion {
            None
        } else {
            Some(PressAnim {
                mode: PressMode::Soft,
                age: 0.0,
            })
        };
        self.keycap_fx = Some(KeycapFx {
            x,
            y,
            keys,
            age: 0.0,
            duration: if self.reduce_motion { 0.45 } else { 1.15 },
        });
    }

    fn show_scroll(&mut self, x: f32, y: f32, dx: f32, dy: f32) {
        self.visible = true;
        self.clear_transient_action_fx();
        self.begin_glide(x, y);
        self.activity = CursorActivity::Scrolling;
        let label = if dy.abs() >= dx.abs() {
            if dy >= 0.0 {
                LABEL_SCROLL_DOWN
            } else {
                LABEL_SCROLL_UP
            }
        } else if dx >= 0.0 {
            LABEL_SCROLL_RIGHT
        } else {
            LABEL_SCROLL_LEFT
        };
        self.custom_label = Some(label.to_string());
        self.click_age = None;
        self.scroll_fx = Some(ScrollFx {
            x,
            y,
            dx,
            dy,
            age: 0.0,
            duration: if self.reduce_motion { 0.30 } else { 0.85 },
        });
    }

    fn show_drag(&mut self, from_x: f32, from_y: f32, to_x: f32, to_y: f32) {
        self.visible = true;
        self.clear_transient_action_fx();
        // Anchor render_point at `from` so the spring glides cleanly across the drag vector.
        self.render_point = Some((from_x, from_y));
        self.vx = 0.0;
        self.vy = 0.0;
        self.tilt_rad = 0.0;
        self.begin_glide(to_x, to_y);
        self.activity = CursorActivity::Dragging;
        self.custom_label = Some(LABEL_DRAGGING.to_string());
        self.click_age = None;
        let active = self.journey.is_some();
        self.drag_fx = Some(DragFx {
            from: (from_x, from_y),
            to: (to_x, to_y),
            active,
            release_age: 0.0,
            release_duration: if self.reduce_motion { 0.14 } else { 0.36 },
        });
        if !active {
            self.custom_label = Some(LABEL_DROPPED.to_string());
            self.spawn_click_vfx(to_x, to_y, false);
        }
    }

    fn show_launch(&mut self, kind: LaunchKind, label: &str) {
        self.visible = true;
        self.clear_transient_action_fx();
        let trimmed = label.trim();
        let clean_label = if trimmed.is_empty() {
            kind.tag_prefix().to_string()
        } else {
            truncate_preview(trimmed, 30)
        };
        self.activity = CursorActivity::Launching;
        self.custom_label = Some(format!("Cue · {clean_label}"));
        self.click_age = None;
        self.launch_fx = Some(LaunchFx {
            kind,
            label: clean_label,
            anchor: self.render_point.or(self.point),
            age: 0.0,
            duration: if self.reduce_motion { 0.45 } else { 1.15 },
        });
    }

    fn show_spotlight(&mut self, rect: RectF, label: &str) {
        self.visible = true;
        self.spotlight_target = Some(rect);
        self.spotlight_custom_label = normalize_label(label);
        self.spotlight_age = 0.0;
        if self.activity != CursorActivity::Clicking && self.activity != CursorActivity::Typing {
            self.activity = CursorActivity::Spotlight;
        }
    }

    fn hide(&mut self) {
        self.visible = false;
        self.point = None;
        self.render_point = None;
        self.vx = 0.0;
        self.vy = 0.0;
        self.tilt_rad = 0.0;
        self.journey = None;
        self.trail.clear();
        self.activity = CursorActivity::Working;
        self.custom_label = None;
        self.click_age = None;
        self.press_anim = None;
        self.ripples.clear();
        self.brackets.clear();
        self.radial_burst = None;
        self.hover_halo = None;
        self.typing_fx = None;
        self.keycap_fx = None;
        self.scroll_fx = None;
        self.drag_fx = None;
        self.launch_fx = None;
        self.spotlight_target = None;
        self.spotlight_custom_label = None;
        self.spotlight_age = 0.0;
    }

    fn set_reduce_motion(&mut self, reduce_motion: bool) {
        self.reduce_motion = reduce_motion;
        if reduce_motion {
            self.trail.clear();
            self.tilt_rad = 0.0;
            self.vx = 0.0;
            self.vy = 0.0;
            self.press_anim = None;
            if let Some(target) = self.point {
                self.render_point = Some(target);
            }
            self.journey = None;
            if let Some(typing) = &mut self.typing_fx {
                typing.shown_chars = typing.full_text.chars().count();
                typing.bounce = 0.0;
            }
        }
    }

    fn advance_clock(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.clock += dt;

        // 1. Advance curved spring glide & velocity banking tilt.
        let mut arrived_drag = false;
        if let Some(target) = self.point {
            if self.reduce_motion {
                self.render_point = Some(target);
                self.vx = 0.0;
                self.vy = 0.0;
                self.tilt_rad = 0.0;
                self.journey = None;
                self.trail.clear();
            } else {
                let mut goal = target;
                if let Some(mut j) = self.journey {
                    j.t = (j.t + dt / j.duration.max(0.001)).min(1.0);
                    goal = sample_spring_curve(j.from, j.to, j.t);
                    self.journey = if j.t >= 1.0 { None } else { Some(j) };
                }
                let (mut x, mut y) = self.render_point.unwrap_or(target);
                let sub_steps = 2;
                let h = dt / sub_steps as f32;
                for _ in 0..sub_steps {
                    let ax = (goal.0 - x) * SPRING_STIFFNESS - self.vx * SPRING_DAMPING;
                    let ay = (goal.1 - y) * SPRING_STIFFNESS - self.vy * SPRING_DAMPING;
                    self.vx += ax * h;
                    self.vy += ay * h;
                    x += self.vx * h;
                    y += self.vy * h;
                }
                let speed = self.vx.hypot(self.vy);
                let dist_to_target = (target.0 - x).hypot(target.1 - y);
                if self.journey.is_none()
                    && dist_to_target <= SPRING_SETTLE_DIST
                    && speed <= SPRING_SETTLE_VEL
                {
                    x = target.0;
                    y = target.1;
                    self.vx = 0.0;
                    self.vy = 0.0;
                    if self.drag_fx.as_ref().is_some_and(|d| d.active) {
                        arrived_drag = true;
                    }
                }
                self.render_point = Some((x, y));

                // Velocity-driven banking tilt (smoothly decays to 0 on arrival).
                let target_tilt = (self.vx * (SPRING_TILT_SCALE / 60.0))
                    .clamp(-SPRING_TILT_MAX_RAD, SPRING_TILT_MAX_RAD);
                self.tilt_rad += (target_tilt - self.tilt_rad) * (dt * 18.0).min(1.0);
                if self.tilt_rad.abs() < 1.0e-4 && self.vx == 0.0 {
                    self.tilt_rad = 0.0;
                }

                // Append vermilion ink trail samples while gliding.
                if speed > 24.0 {
                    let should_push = self
                        .trail
                        .back()
                        .map(|last| (x - last.x).hypot(y - last.y) >= 3.0)
                        .unwrap_or(true);
                    if should_push {
                        if self.trail.len() >= TRAIL_MAX_SAMPLES {
                            self.trail.pop_front();
                        }
                        self.trail.push_back(TrailPoint {
                            x,
                            y,
                            age: 0.0,
                            opacity: 1.0,
                        });
                    }
                }
            }
        }

        // 2. Decay vermilion ink trail ring buffer.
        for sample in &mut self.trail {
            sample.age += dt;
            let remaining = (1.0 - sample.age / TRAIL_LIFETIME_SECS).clamp(0.0, 1.0);
            sample.opacity = remaining * remaining;
        }
        while self
            .trail
            .front()
            .is_some_and(|s| s.age >= TRAIL_LIFETIME_SECS)
        {
            self.trail.pop_front();
        }

        // 3. Advance click banner & press animation.
        if let Some(age) = self.click_age {
            let next = age + dt;
            self.click_age = if next >= CLICK_ACTIVE_DURATION {
                None
            } else {
                Some(next)
            };
        }
        if let Some(mut press) = self.press_anim {
            press.age += dt;
            self.press_anim = if evaluate_press_anim(press, self.reduce_motion).is_some() {
                Some(press)
            } else {
                None
            };
        }

        // 4. Advance ripples, micro brackets, radial burst, hover halo, typing, keycap, scroll, drag, launch.
        for ripple in &mut self.ripples {
            ripple.age += dt;
        }
        self.ripples.retain(|r| r.age < r.delay + r.duration);

        for bracket in &mut self.brackets {
            bracket.age += dt;
        }
        self.brackets.retain(|b| b.age < b.delay + b.duration);

        if let Some(mut burst) = self.radial_burst {
            burst.age += dt;
            self.radial_burst = (burst.age < burst.duration).then_some(burst);
        }

        if let Some(mut halo) = self.hover_halo {
            halo.age += dt;
            self.hover_halo = (halo.age < halo.duration).then_some(halo);
        }

        if let Some(typing) = &mut self.typing_fx {
            typing.age += dt;
            if !self.reduce_motion {
                let total = typing.full_text.chars().count();
                if typing.shown_chars < total {
                    typing.char_timer += dt;
                    const CHAR_INTERVAL: f32 = 0.048;
                    while typing.char_timer >= CHAR_INTERVAL && typing.shown_chars < total {
                        typing.char_timer -= CHAR_INTERVAL;
                        typing.shown_chars += 1;
                        typing.bounce = 1.6;
                    }
                }
                typing.bounce = (typing.bounce - dt * 14.0).max(0.0);
            }
        }

        if let Some(mut keycap) = self.keycap_fx.take() {
            keycap.age += dt;
            if keycap.age < keycap.duration {
                self.keycap_fx = Some(keycap);
            }
        }

        if let Some(mut scroll) = self.scroll_fx {
            scroll.age += dt;
            self.scroll_fx = (scroll.age < scroll.duration).then_some(scroll);
        }

        if let Some(mut drag) = self.drag_fx {
            if arrived_drag && drag.active {
                drag.active = false;
                drag.release_age = 0.0;
                self.custom_label = Some(LABEL_DROPPED.to_string());
                self.press_anim = if self.reduce_motion {
                    None
                } else {
                    Some(PressAnim {
                        mode: PressMode::Single,
                        age: 0.0,
                    })
                };
                self.spawn_click_vfx(drag.to.0, drag.to.1, false);
            } else if !drag.active {
                drag.release_age += dt;
            }
            self.drag_fx = if drag.active || drag.release_age < drag.release_duration {
                Some(drag)
            } else {
                None
            };
        }

        if let Some(mut launch) = self.launch_fx.take() {
            launch.age += dt;
            if launch.age < launch.duration {
                self.launch_fx = Some(launch);
            }
        }

        if self.spotlight_target.is_some() {
            const PULSE_PERIOD: f32 = SPOTLIGHT_PULSE_HALF_CYCLE * 2.0;
            self.spotlight_age = (self.spotlight_age + dt).rem_euclid(PULSE_PERIOD);
        }
    }

    fn has_active_spring(&self) -> bool {
        if self.journey.is_some() {
            return true;
        }
        if self.vx.hypot(self.vy) > SPRING_SETTLE_VEL || self.tilt_rad.abs() > 1.0e-3 {
            return true;
        }
        if let (Some(target), Some(render)) = (self.point, self.render_point)
            && (target.0 - render.0).hypot(target.1 - render.1) > SPRING_SETTLE_DIST
        {
            return true;
        }
        false
    }

    /// Whether the 60 fps clock must keep ticking. Stops cleanly when hidden or idle so idle CPU is 0%.
    fn is_animating(&self) -> bool {
        if !self.visible {
            return false;
        }
        if self.click_age.is_some()
            || !self.ripples.is_empty()
            || !self.brackets.is_empty()
            || self.radial_burst.is_some()
            || self.hover_halo.is_some()
            || self.keycap_fx.is_some()
            || self.scroll_fx.is_some()
            || self.drag_fx.is_some()
            || self.launch_fx.is_some()
        {
            return true;
        }
        if self.reduce_motion {
            return false;
        }
        self.has_active_spring()
            || !self.trail.is_empty()
            || self.press_anim.is_some()
            || self.typing_fx.is_some()
            || self.spotlight_target.is_some()
            || self.point.is_some()
    }

    fn snapshot(&self) -> CursorOverlaySnapshot {
        let frame = match self.click_age {
            Some(age) => click_frame(age, self.reduce_motion),
            None => ClickFrame::IDLE,
        };
        let press_scale = if self.drag_fx.as_ref().is_some_and(|d| d.active) && !self.reduce_motion
        {
            0.90
        } else if let Some(press) = self.press_anim {
            evaluate_press_anim(press, self.reduce_motion).unwrap_or(1.0)
        } else {
            frame.press_scale
        };

        let badge_label = match self.activity {
            CursorActivity::Clicking if frame.is_click_active => self
                .custom_label
                .clone()
                .unwrap_or_else(|| LABEL_CLICKING.to_string()),
            CursorActivity::DoubleClicking if frame.is_click_active => self
                .custom_label
                .clone()
                .unwrap_or_else(|| LABEL_DOUBLE_CLICKING.to_string()),
            CursorActivity::RightClicking if frame.is_click_active => self
                .custom_label
                .clone()
                .unwrap_or_else(|| LABEL_RIGHT_CLICKING.to_string()),
            CursorActivity::Clicking
            | CursorActivity::DoubleClicking
            | CursorActivity::RightClicking => LABEL_WORKING.to_string(),
            activity => self
                .custom_label
                .clone()
                .unwrap_or_else(|| activity.default_label().to_string()),
        };

        let ripples: Vec<RippleSnapshot> = self
            .ripples
            .iter()
            .filter_map(|r| {
                let local = r.age - r.delay;
                if local < 0.0 || local >= r.duration {
                    return None;
                }
                let p = (local / r.duration).clamp(0.0, 1.0);
                let eased = if self.reduce_motion { p } else { fast_start(p) };
                Some(RippleSnapshot {
                    x: r.x,
                    y: r.y,
                    radius: r.r_from + (r.r_to - r.r_from) * eased,
                    opacity: RIPPLE_OPACITY_FROM * (1.0 - eased),
                    line_width: r.line_width,
                    seed: r.seed,
                })
            })
            .collect();

        let brackets: Vec<BracketSnapshot> = self
            .brackets
            .iter()
            .filter_map(|b| {
                let local = b.age - b.delay;
                if local < 0.0 || local >= b.duration {
                    return None;
                }
                let p = (local / b.duration).clamp(0.0, 1.0);
                let eased = if self.reduce_motion { p } else { fast_start(p) };
                Some(BracketSnapshot {
                    x: b.x,
                    y: b.y,
                    spread: b.spread * (1.18 - 0.30 * eased),
                    opacity: (1.0 - p).clamp(0.0, 1.0),
                })
            })
            .collect();

        let radial_burst = self.radial_burst.map(|b| {
            let p = (b.age / b.duration.max(0.001)).clamp(0.0, 1.0);
            RadialBurstSnapshot {
                x: b.x,
                y: b.y,
                progress: if self.reduce_motion { p } else { fast_start(p) },
                opacity: (1.0 - p).clamp(0.0, 1.0),
            }
        });

        let hover_halo = self.hover_halo.map(|h| {
            let p = (h.age / h.duration.max(0.001)).clamp(0.0, 1.0);
            let breathe = if self.reduce_motion {
                0.0
            } else {
                (h.age * std::f32::consts::TAU * 1.4).sin() * 2.0
            };
            let fade_in = (h.age / 0.12).clamp(0.0, 1.0);
            let fade_out = ((1.0 - p) / 0.28).clamp(0.0, 1.0);
            HoverHaloSnapshot {
                x: h.x,
                y: h.y,
                radius: 17.0 + breathe,
                opacity: 0.72 * fade_in * fade_out,
            }
        });

        let typing = self.typing_fx.as_ref().map(|t| {
            let visible_text: String = t.full_text.chars().take(t.shown_chars).collect();
            let caret_visible = if self.reduce_motion {
                true
            } else {
                (t.age / 0.425).floor() as i32 % 2 == 0
            };
            TypingSnapshot {
                visible_text,
                full_text: t.full_text.clone(),
                caret_visible,
                keystroke_bounce: t.bounce,
            }
        });

        let keycap = self.keycap_fx.as_ref().map(|k| {
            let p = (k.age / k.duration.max(0.001)).clamp(0.0, 1.0);
            let press_depth = if self.reduce_motion {
                0.0
            } else if k.age < 0.09 {
                2.5 * fast_start(k.age / 0.09)
            } else if k.age < 0.24 {
                2.5 * (1.0 - fast_start((k.age - 0.09) / 0.15))
            } else {
                0.0
            };
            let fade_in = (k.age / 0.08).clamp(0.0, 1.0);
            let fade_out = ((1.0 - p) / 0.25).clamp(0.0, 1.0);
            KeycapSnapshot {
                x: k.x,
                y: k.y,
                keys: k.keys.clone(),
                press_depth,
                opacity: fade_in * fade_out,
            }
        });

        let scroll = self.scroll_fx.map(|s| {
            let p = (s.age / s.duration.max(0.001)).clamp(0.0, 1.0);
            let fade_in = (s.age / 0.10).clamp(0.0, 1.0);
            let fade_out = ((1.0 - p) / 0.25).clamp(0.0, 1.0);
            ScrollSnapshot {
                x: s.x,
                y: s.y,
                dx: s.dx,
                dy: s.dy,
                progress: p,
                opacity: fade_in * fade_out,
            }
        });

        let drag = self.drag_fx.map(|d| {
            let release_progress = if d.active {
                0.0
            } else {
                (d.release_age / d.release_duration.max(0.001)).clamp(0.0, 1.0)
            };
            let opacity = if d.active {
                1.0
            } else {
                (1.0 - release_progress).clamp(0.0, 1.0)
            };
            DragSnapshot {
                from: d.from,
                to: d.to,
                active: d.active,
                release_progress,
                opacity,
            }
        });

        let launch = self.launch_fx.as_ref().map(|l| {
            let p = (l.age / l.duration.max(0.001)).clamp(0.0, 1.0);
            let fade_in = (l.age / 0.10).clamp(0.0, 1.0);
            let fade_out = ((1.0 - p) / 0.28).clamp(0.0, 1.0);
            LaunchSnapshot {
                kind: l.kind,
                label: l.label.clone(),
                anchor: l.anchor,
                progress: p,
                opacity: fade_in * fade_out,
            }
        });

        let spotlight = self.spotlight_target.map(|target| SpotlightSnapshot {
            target,
            box_rect: spotlight_box_rect(target),
            pulse: spotlight_pulse(self.spotlight_age, self.reduce_motion),
        });
        let spotlight_label = self
            .spotlight_custom_label
            .clone()
            .unwrap_or_else(|| LABEL_SPOTLIGHT.to_string());

        CursorOverlaySnapshot {
            visible: self.visible,
            point: self.point,
            render_point: self.render_point,
            velocity: (self.vx, self.vy),
            tilt_rad: self.tilt_rad,
            trail: self.trail.iter().copied().collect(),
            activity: self.activity,
            badge_label,
            click_tick: self.click_tick,
            is_click_active: frame.is_click_active,
            ripple_scale: frame.ripple_scale,
            ripple_opacity: frame.ripple_opacity,
            press_scale,
            ripples,
            brackets,
            radial_burst,
            hover_halo,
            typing,
            keycap,
            scroll,
            drag,
            launch,
            spotlight,
            spotlight_label,
            clock: self.clock,
            dark: self.dark,
            reduce_motion: self.reduce_motion,
        }
    }
}

// ---------------------------------------------------------------------------
// AiCursorOverlay — cross-platform facade
// ---------------------------------------------------------------------------

struct OverlayInner {
    model: Mutex<Model>,
    native: Mutex<platform::NativeState>,
}

impl std::fmt::Debug for OverlayInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OverlayInner").finish_non_exhaustive()
    }
}

impl OverlayInner {
    /// Locks the animation model, recovering from a poisoned mutex so one panicking caller can
    /// never permanently freeze the overlay for everyone else.
    fn lock_model(&self) -> std::sync::MutexGuard<'_, Model> {
        self.model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Locks the native renderer state, recovering from a poisoned mutex.
    fn lock_native(&self) -> std::sync::MutexGuard<'_, platform::NativeState> {
        self.native
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn snapshot(&self) -> CursorOverlaySnapshot {
        self.lock_model().snapshot()
    }
}

impl Drop for OverlayInner {
    fn drop(&mut self) {
        let native = match self.native.get_mut() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        };
        platform::shutdown(native);
    }
}

/// Cross-platform Lockstep AI Cursor ("Cue Companion") overlay.
///
/// Cheap to clone (all clones share one overlay) and `Send + Sync`. All methods take `&self` and
/// are safe to call from any thread. Every `show_*` / `move_to` call is 100% non-blocking.
#[derive(Debug, Clone)]
pub struct AiCursorOverlay {
    inner: Arc<OverlayInner>,
}

impl Default for AiCursorOverlay {
    fn default() -> Self {
        Self::new()
    }
}

impl AiCursorOverlay {
    /// Creates a hidden overlay. On macOS the native windows are created lazily on the first
    /// `show_*` call (and only when `NSApplication` is running on the main thread).
    pub fn new() -> Self {
        Self {
            inner: Arc::new(OverlayInner {
                model: Mutex::new(Model::default()),
                #[allow(clippy::default_constructed_unit_structs)] // a unit struct off macOS only
                native: Mutex::new(platform::NativeState::default()),
            }),
        }
    }

    /// Action 1: Click — curved spring glide to `(x, y)`, crisp `0.84x` press dip + spring rebound,
    /// expanding double vermilion ink ripple, micro target-lock bracket flash, and 500 ms banner.
    pub fn show_click(&self, x: f32, y: f32, label: impl Into<String>) {
        let label = label.into();
        self.inner.lock_model().show_click(x, y, &label);
        platform::refresh(&self.inner);
    }

    /// Action 2: Double Click — snappy double-bounce tap with twin staggered concentric ink ripples.
    pub fn show_double_click(&self, x: f32, y: f32, label: impl Into<String>) {
        let label = label.into();
        self.inner.lock_model().show_double_click(x, y, &label);
        platform::refresh(&self.inner);
    }

    /// Action 3: Right Click — subtle outward pulse with radial menu-dot burst.
    pub fn show_right_click(&self, x: f32, y: f32, label: impl Into<String>) {
        let label = label.into();
        self.inner.lock_model().show_right_click(x, y, &label);
        platform::refresh(&self.inner);
    }

    /// Action 4: Move / Hover — swift curved spring glide to `(x, y)` with soft target hover halo.
    pub fn move_to(&self, x: f32, y: f32) {
        self.show_move(x, y, "");
    }

    /// Same as [`move_to`](Self::move_to) with an optional custom badge label.
    pub fn show_move(&self, x: f32, y: f32, label: impl Into<String>) {
        let label = label.into();
        self.inner.lock_model().move_to(x, y, &label);
        platform::refresh(&self.inner);
    }

    /// Action 5: Type Text — shows the Lockstep pointer at `(x, y)` in typing mode with the
    /// `Cue · Typing…` badge (or a custom non-empty `label`).
    pub fn show_type(&self, x: f32, y: f32, label: impl Into<String>) {
        let label = label.into();
        self.inner.lock_model().show_type(x, y, &label, None);
        platform::refresh(&self.inner);
    }

    /// Action 5 (with live keystroke pill): docks beside the field at `(x, y)` with a floating
    /// mini typing pill, live keystroke cadence, and blinking vermilion caret.
    pub fn show_type_text(&self, x: f32, y: f32, text: impl Into<String>) {
        let text = text.into();
        self.inner.lock_model().show_type(x, y, "", Some(&text));
        platform::refresh(&self.inner);
    }

    /// Action 6: Key Combo — pops tactile keycap badge(s) (`⌘K`, `⌘C`, `Return`) beside the cursor
    /// with a depressed keystroke animation.
    pub fn show_key_combo(&self, x: f32, y: f32, chord: impl Into<String>) {
        let chord = chord.into();
        self.inner.lock_model().show_key_combo(x, y, &chord);
        platform::refresh(&self.inner);
    }

    /// Action 7: Scroll — smooth directional chevron wave and kinetic ink streaks matching `(dx, dy)`.
    pub fn show_scroll(&self, x: f32, y: f32, dx: f32, dy: f32) {
        self.inner.lock_model().show_scroll(x, y, dx, dy);
        platform::refresh(&self.inner);
    }

    /// Action 8: Drag — pinch/grip + elastic vermilion dashed tether from `(from_x, from_y)` to
    /// `(to_x, to_y)` + release settle pop on arrival.
    pub fn show_drag(&self, from_x: f32, from_y: f32, to_x: f32, to_y: f32) {
        self.inner
            .lock_model()
            .show_drag(from_x, from_y, to_x, to_y);
        platform::refresh(&self.inner);
    }

    /// Action 9a: Open App — brief radiant ink-card launch pulse with app tag (`Calculator`, `Discord`).
    pub fn show_open_app(&self, label: impl Into<String>) {
        let label = label.into();
        self.inner.lock_model().show_launch(LaunchKind::App, &label);
        platform::refresh(&self.inner);
    }

    /// Action 9b: Open URL — brief radiant ink-card launch pulse with domain tag (`github.com`).
    pub fn show_open_url(&self, label: impl Into<String>) {
        let label = label.into();
        self.inner.lock_model().show_launch(LaunchKind::Url, &label);
        platform::refresh(&self.inner);
    }

    /// Action 10: Spotlight — breathing vermilion corner-brackets around a confirmation target rect
    /// (global top-left logical coordinates) with the default `Confirm` pill label.
    pub fn show_spotlight(&self, rect: RectF) {
        self.show_spotlight_with_label(rect, LABEL_SPOTLIGHT);
    }

    /// Same as [`show_spotlight`](Self::show_spotlight) with a custom summary pill label.
    pub fn show_spotlight_with_label(&self, rect: RectF, label: impl Into<String>) {
        let label = label.into();
        self.inner.lock_model().show_spotlight(rect, &label);
        platform::refresh(&self.inner);
    }

    /// Hides the cursor, spotlight and badge, tearing down the native macOS windows so no
    /// WindowServer backing store stays allocated.
    pub fn hide(&self) {
        self.inner.lock_model().hide();
        platform::refresh(&self.inner);
    }

    /// Selects the dark (`Chalk on Slate`) or light (`Warm Paper`) Scribble palette.
    pub fn set_dark_mode(&self, dark: bool) {
        self.inner.lock_model().dark = dark;
        platform::refresh(&self.inner);
    }

    /// Enables Reduce Motion: instant snap on glide, no velocity tilt, no ink trail, 100 ms linear
    /// ripple, no press dip, no spotlight pulse, and no mini-mascot sway.
    pub fn set_reduce_motion(&self, reduce_motion: bool) {
        self.inner.lock_model().set_reduce_motion(reduce_motion);
        platform::refresh(&self.inner);
    }

    /// Whether the overlay is currently shown.
    pub fn is_visible(&self) -> bool {
        self.inner.lock_model().visible
    }

    /// Whether the overlay needs a 60 fps clock right now.
    pub fn is_animating(&self) -> bool {
        self.inner.lock_model().is_animating()
    }

    /// Whether the native macOS renderer currently owns the animation clock.
    pub fn native_clock_active(&self) -> bool {
        platform::clock_is_native(&self.inner)
    }

    /// Advances the animation clock by `dt` seconds and returns the new snapshot.
    ///
    /// When the native macOS renderer is active it owns the clock via a 60 fps run-loop timer, so
    /// `advance` is a no-op there (prevents double-advancing). On Windows/Linux, in tests, and
    /// whenever `NSApp` is not running, callers drive the animation with this method.
    pub fn advance(&self, dt: f32) -> CursorOverlaySnapshot {
        if !platform::clock_is_native(&self.inner) {
            self.inner.lock_model().advance_clock(dt);
            platform::refresh(&self.inner);
        }
        self.snapshot()
    }

    /// Requests a repaint of the native renderer (no-op on non-macOS platforms and when the
    /// native windows are not active).
    pub fn refresh(&self) {
        platform::refresh(&self.inner);
    }

    /// Current renderable state.
    pub fn snapshot(&self) -> CursorOverlaySnapshot {
        self.inner.snapshot()
    }
}

// ---------------------------------------------------------------------------
// macOS native renderer (raw AppKit / CoreGraphics FFI, zero external crates)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod platform {
    use super::*;
    use std::collections::HashMap;
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::sync::OnceLock;
    use std::time::Instant;

    type ObjcId = *mut c_void;
    type ObjcClass = *mut c_void;
    type ObjcSel = *mut c_void;
    type CGContextRef = *mut c_void;

    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    impl CGRect {
        const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
            Self {
                origin: CGPoint { x, y },
                size: CGSize { width, height },
            }
        }

        fn min_x(self) -> f64 {
            self.origin.x
        }

        fn min_y(self) -> f64 {
            self.origin.y
        }

        fn max_x(self) -> f64 {
            self.origin.x + self.size.width
        }

        fn max_y(self) -> f64 {
            self.origin.y + self.size.height
        }

        fn mid_x(self) -> f64 {
            self.origin.x + self.size.width * 0.5
        }

        fn mid_y(self) -> f64 {
            self.origin.y + self.size.height * 0.5
        }

        fn intersects(self, other: Self) -> bool {
            self.min_x() <= other.max_x()
                && self.max_x() >= other.min_x()
                && self.min_y() <= other.max_y()
                && self.max_y() >= other.min_y()
        }
    }

    #[link(name = "objc", kind = "dylib")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> ObjcClass;
        fn objc_allocateClassPair(
            superclass: ObjcClass,
            name: *const c_char,
            extra_bytes: usize,
        ) -> ObjcClass;
        fn objc_registerClassPair(cls: ObjcClass);
        fn class_addMethod(
            cls: ObjcClass,
            name: ObjcSel,
            imp: *const c_void,
            types: *const c_char,
        ) -> i8;
        fn sel_registerName(name: *const c_char) -> ObjcSel;
        fn objc_msgSend();
        #[cfg(target_arch = "x86_64")]
        fn objc_msgSend_stret();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    #[link(name = "AppKit", kind = "framework")]
    unsafe extern "C" {
        static NSApp: ObjcId;
        static NSFontAttributeName: ObjcId;
        static NSForegroundColorAttributeName: ObjcId;
        static NSFontDescriptorSystemDesignRounded: ObjcId;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGContextSaveGState(c: CGContextRef);
        fn CGContextRestoreGState(c: CGContextRef);
        fn CGContextTranslateCTM(c: CGContextRef, tx: f64, ty: f64);
        fn CGContextScaleCTM(c: CGContextRef, sx: f64, sy: f64);
        fn CGContextRotateCTM(c: CGContextRef, angle: f64);
        fn CGContextSetRGBFillColor(c: CGContextRef, r: f64, g: f64, b: f64, a: f64);
        fn CGContextSetRGBStrokeColor(c: CGContextRef, r: f64, g: f64, b: f64, a: f64);
        fn CGContextSetLineWidth(c: CGContextRef, width: f64);
        fn CGContextSetLineCap(c: CGContextRef, cap: i32);
        fn CGContextSetLineJoin(c: CGContextRef, join: i32);
        fn CGContextSetLineDash(c: CGContextRef, phase: f64, lengths: *const f64, count: usize);
        fn CGContextBeginPath(c: CGContextRef);
        fn CGContextMoveToPoint(c: CGContextRef, x: f64, y: f64);
        fn CGContextAddLineToPoint(c: CGContextRef, x: f64, y: f64);
        fn CGContextAddQuadCurveToPoint(c: CGContextRef, cpx: f64, cpy: f64, x: f64, y: f64);
        fn CGContextClosePath(c: CGContextRef);
        fn CGContextStrokePath(c: CGContextRef);
        fn CGContextFillPath(c: CGContextRef);
        fn CGContextFillRect(c: CGContextRef, rect: CGRect);
        fn CGContextClip(c: CGContextRef);
        fn CGContextFillEllipseInRect(c: CGContextRef, rect: CGRect);
    }

    unsafe extern "C" {
        fn pthread_main_np() -> i32;
        static _dispatch_main_q: c_void;
        fn dispatch_async_f(
            queue: *const c_void,
            context: *mut c_void,
            work: unsafe extern "C" fn(*mut c_void),
        );
    }

    // ---- Objective-C message-send helpers ------------------------------------------------

    unsafe fn objc_class(name: &CStr) -> ObjcClass {
        unsafe { objc_getClass(name.as_ptr()) }
    }

    unsafe fn objc_sel(name: &CStr) -> ObjcSel {
        unsafe { sel_registerName(name.as_ptr()) }
    }

    unsafe fn msg_send_id0(receiver: ObjcId, sel: ObjcSel) -> ObjcId {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> ObjcId =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel) }
    }

    unsafe fn msg_send_id_id(receiver: ObjcId, sel: ObjcSel, arg: ObjcId) -> ObjcId {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId) -> ObjcId =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, arg) }
    }

    unsafe fn msg_send_id_cstr(receiver: ObjcId, sel: ObjcSel, arg: *const c_char) -> ObjcId {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, *const c_char) -> ObjcId =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, arg) }
    }

    unsafe fn msg_send_id_id_f64(receiver: ObjcId, sel: ObjcSel, a: ObjcId, b: f64) -> ObjcId {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId, f64) -> ObjcId =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, a, b) }
    }

    unsafe fn msg_send_id_f64_f64(receiver: ObjcId, sel: ObjcSel, a: f64, b: f64) -> ObjcId {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, f64, f64) -> ObjcId =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, a, b) }
    }

    unsafe fn msg_send_id_color(
        receiver: ObjcId,
        sel: ObjcSel,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    ) -> ObjcId {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, f64, f64, f64, f64) -> ObjcId =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, r, g, b, a) }
    }

    unsafe fn msg_send_id_rect(receiver: ObjcId, sel: ObjcSel, rect: CGRect) -> ObjcId {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, CGRect) -> ObjcId =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, rect) }
    }

    unsafe fn msg_send_id_rect_usize_usize_bool(
        receiver: ObjcId,
        sel: ObjcSel,
        rect: CGRect,
        a: usize,
        b: usize,
        c: i8,
    ) -> ObjcId {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, CGRect, usize, usize, i8) -> ObjcId =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, rect, a, b, c) }
    }

    unsafe fn msg_send_id_f64_id_sel_id_bool(
        receiver: ObjcId,
        sel: ObjcSel,
        a: f64,
        b: ObjcId,
        c: ObjcSel,
        d: ObjcId,
        e: i8,
    ) -> ObjcId {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, f64, ObjcId, ObjcSel, ObjcId, i8) -> ObjcId =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, a, b, c, d, e) }
    }

    unsafe fn msg_send_id_usize(receiver: ObjcId, sel: ObjcSel, arg: usize) -> ObjcId {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, usize) -> ObjcId =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, arg) }
    }

    unsafe fn msg_send_usize0(receiver: ObjcId, sel: ObjcSel) -> usize {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> usize =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel) }
    }

    unsafe fn msg_send_void0(receiver: ObjcId, sel: ObjcSel) {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel) =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel) }
    }

    unsafe fn msg_send_void_id(receiver: ObjcId, sel: ObjcSel, arg: ObjcId) {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId) =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, arg) }
    }

    unsafe fn msg_send_void_id_id(receiver: ObjcId, sel: ObjcSel, a: ObjcId, b: ObjcId) {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId, ObjcId) =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, a, b) }
    }

    unsafe fn msg_send_void_bool(receiver: ObjcId, sel: ObjcSel, arg: bool) {
        // ObjC `BOOL` is a signed char, not Rust `bool`; pass the exact C ABI type.
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, i8) =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, i8::from(arg)) }
    }

    unsafe fn msg_send_void_isize(receiver: ObjcId, sel: ObjcSel, arg: isize) {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, isize) =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, arg) }
    }

    unsafe fn msg_send_void_usize(receiver: ObjcId, sel: ObjcSel, arg: usize) {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, usize) =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, arg) }
    }

    unsafe fn msg_send_void_point_id(receiver: ObjcId, sel: ObjcSel, point: CGPoint, arg: ObjcId) {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, CGPoint, ObjcId) =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, point, arg) }
    }

    unsafe fn msg_send_size_id(receiver: ObjcId, sel: ObjcSel, arg: ObjcId) -> CGSize {
        let f: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId) -> CGSize =
            unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
        unsafe { f(receiver, sel, arg) }
    }

    unsafe fn msg_send_rect0(receiver: ObjcId, sel: ObjcSel) -> CGRect {
        #[cfg(target_arch = "x86_64")]
        {
            let f: unsafe extern "C" fn(*mut CGRect, ObjcId, ObjcSel) =
                unsafe { std::mem::transmute(objc_msgSend_stret as *const c_void) };
            let mut out = CGRect::new(0.0, 0.0, 0.0, 0.0);
            unsafe { f(&mut out, receiver, sel) };
            out
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let f: unsafe extern "C" fn(ObjcId, ObjcSel) -> CGRect =
                unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
            unsafe { f(receiver, sel) }
        }
    }

    fn is_appkit_ready() -> bool {
        unsafe { pthread_main_np() != 0 && !NSApp.is_null() }
    }

    // ---- Native window constants ----------------------------------------------------------

    /// `NSWindowStyleMaskNonactivatingPanel` (borderless = 0).
    const NS_NONACTIVATING_PANEL_STYLE_MASK: usize = 1 << 7;
    /// `NSBackingStoreBuffered`.
    const NS_BACKING_STORE_BUFFERED: usize = 2;
    /// `NSStatusWindowLevel` — same level as the Swift HUD overlay panel (`.statusBar`).
    const NS_STATUS_WINDOW_LEVEL: isize = 25;
    /// `canJoinAllSpaces | stationary | ignoresCycle | fullScreenAuxiliary`.
    const CURSOR_COLLECTION_BEHAVIOR: usize = 1 | (1 << 4) | (1 << 6) | (1 << 8);
    /// `NSFontWeightSemibold`.
    const NS_FONT_WEIGHT_SEMIBOLD: f64 = 0.3;
    /// One frame at 60 fps for the native run-loop timer.
    const TIMER_INTERVAL_SECS: f64 = 1.0 / 60.0;

    // ---- Shared state --------------------------------------------------------------------

    struct ScreenWindow {
        window: ObjcId,
        view: ObjcId,
        /// Screen slice this window was created for, so display reconfigurations only replace
        /// the windows whose geometry actually changed.
        screen: ScreenEntry,
    }

    #[derive(Clone, Copy)]
    struct ScreenEntry {
        cg_frame: CGRect,
        appkit_frame: CGRect,
    }

    /// Native macOS handles. Raw handles are only touched inside `unsafe` AppKit calls guarded
    /// by [`is_appkit_ready`]; access from other threads is marshalled to the main queue.
    pub(super) struct NativeState {
        windows: Vec<ScreenWindow>,
        timer: ObjcId,
        timer_target: ObjcId,
        last_tick: Option<Instant>,
        shown: bool,
    }

    // SAFETY: all Objective-C handles are only dereferenced on the AppKit main thread; the state
    // itself is protected by the `OverlayInner::native` mutex.
    unsafe impl Send for NativeState {}

    impl Default for NativeState {
        fn default() -> Self {
            Self {
                windows: Vec::new(),
                timer: std::ptr::null_mut(),
                timer_target: std::ptr::null_mut(),
                last_tick: None,
                shown: false,
            }
        }
    }

    struct ViewInfo {
        inner: Weak<OverlayInner>,
        screen: CGRect,
    }

    static VIEW_REGISTRY: OnceLock<Mutex<HashMap<usize, ViewInfo>>> = OnceLock::new();
    static TIMER_TARGETS: OnceLock<Mutex<HashMap<usize, Weak<OverlayInner>>>> = OnceLock::new();
    static VIEW_CLASS: OnceLock<usize> = OnceLock::new();
    static TIMER_CLASS: OnceLock<usize> = OnceLock::new();

    fn view_registry() -> &'static Mutex<HashMap<usize, ViewInfo>> {
        VIEW_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn timer_targets() -> &'static Mutex<HashMap<usize, Weak<OverlayInner>>> {
        TIMER_TARGETS.get_or_init(|| Mutex::new(HashMap::new()))
    }

    // ---- Custom NSView (flipped, draws the overlay in `drawRect:`) -----------------------

    unsafe extern "C" fn view_is_flipped(_this: ObjcId, _cmd: ObjcSel) -> i8 {
        1
    }

    unsafe extern "C" fn view_draw_rect(this: ObjcId, _cmd: ObjcSel, _dirty: CGRect) {
        // Never let a Rust panic unwind across the Objective-C boundary (that aborts the app).
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let resolved = {
                let registry = view_registry()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                registry
                    .get(&(this as usize))
                    .and_then(|info| info.inner.upgrade().map(|inner| (inner, info.screen)))
            };
            let Some((inner, screen)) = resolved else {
                return;
            };
            let snapshot = inner.snapshot();
            unsafe {
                let current = msg_send_id0(
                    objc_class(c"NSGraphicsContext"),
                    objc_sel(c"currentContext"),
                );
                if current.is_null() {
                    return;
                }
                let context = msg_send_id0(current, objc_sel(c"CGContext")) as CGContextRef;
                if context.is_null() {
                    return;
                }
                render_overlay(context, screen, &snapshot);
            }
        }));
    }

    fn view_class() -> ObjcClass {
        let stored = VIEW_CLASS.get_or_init(|| unsafe {
            let superclass = objc_class(c"NSView");
            if superclass.is_null() {
                return 0;
            }
            let cls = objc_allocateClassPair(superclass, c"CueCursorOverlayView".as_ptr(), 0);
            if cls.is_null() {
                return 0;
            }
            let _ = class_addMethod(
                cls,
                objc_sel(c"drawRect:"),
                view_draw_rect as *const c_void,
                c"v@:{CGRect={CGPoint=dd}{CGSize=dd}}".as_ptr(),
            );
            let _ = class_addMethod(
                cls,
                objc_sel(c"isFlipped"),
                view_is_flipped as *const c_void,
                c"c@:".as_ptr(),
            );
            objc_registerClassPair(cls);
            cls as usize
        });
        *stored as ObjcClass
    }

    // ---- 60 fps run-loop timer -----------------------------------------------------------

    unsafe extern "C" fn timer_tick_imp(this: ObjcId, _cmd: ObjcSel, _timer: ObjcId) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let inner = {
                let map = timer_targets()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                map.get(&(this as usize)).and_then(Weak::upgrade)
            };
            if let Some(inner) = inner {
                tick(&inner);
            }
        }));
    }

    fn timer_class() -> ObjcClass {
        let stored = TIMER_CLASS.get_or_init(|| unsafe {
            let superclass = objc_class(c"NSObject");
            if superclass.is_null() {
                return 0;
            }
            let cls =
                objc_allocateClassPair(superclass, c"CueCursorOverlayTimerTarget".as_ptr(), 0);
            if cls.is_null() {
                return 0;
            }
            let _ = class_addMethod(
                cls,
                objc_sel(c"tick:"),
                timer_tick_imp as *const c_void,
                c"v@:@".as_ptr(),
            );
            objc_registerClassPair(cls);
            cls as usize
        });
        *stored as ObjcClass
    }

    /// One 60 fps tick driven by the `NSTimer`: advance the model by the real elapsed time,
    /// repaint every screen window, and stop the timer once nothing is animating.
    fn tick(inner: &Arc<OverlayInner>) {
        let now = Instant::now();
        let dt = {
            let mut state = inner.lock_native();
            let dt = state
                .last_tick
                .map(|last| now.saturating_duration_since(last).as_secs_f32())
                .unwrap_or(1.0 / 60.0)
                .clamp(0.0005, 0.25);
            state.last_tick = Some(now);
            dt
        };
        let (visible, animating) = {
            let mut model = inner.lock_model();
            model.advance_clock(dt);
            (model.visible, model.is_animating())
        };
        {
            let mut state = inner.lock_native();
            if !visible {
                teardown_windows(&mut state);
                return;
            }
            // Follow display reconfigurations while the clock runs so windows never stay pinned
            // to stale screen geometry.
            let created = ensure_windows(inner, &mut state);
            unsafe {
                for window in created {
                    msg_send_void0(window, objc_sel(c"orderFrontRegardless"));
                }
            }
            if !animating {
                stop_timer(&mut state);
            }
        }
        redraw_views(inner);
    }

    fn start_timer(inner: &Arc<OverlayInner>, state: &mut NativeState) {
        if !state.timer.is_null() {
            return;
        }
        if state.timer_target.is_null() {
            let cls = timer_class();
            if cls.is_null() {
                return;
            }
            let target = unsafe {
                let alloc = msg_send_id0(cls, objc_sel(c"alloc"));
                msg_send_id0(alloc, objc_sel(c"init"))
            };
            if target.is_null() {
                return;
            }
            timer_targets()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(target as usize, Arc::downgrade(inner));
            state.timer_target = target;
        }
        let timer = unsafe {
            msg_send_id_f64_id_sel_id_bool(
                objc_class(c"NSTimer"),
                objc_sel(c"scheduledTimerWithTimeInterval:target:selector:userInfo:repeats:"),
                TIMER_INTERVAL_SECS,
                state.timer_target,
                objc_sel(c"tick:"),
                std::ptr::null_mut(),
                1,
            )
        };
        if !timer.is_null() {
            state.timer = timer;
            state.last_tick = Some(Instant::now());
        }
    }

    fn stop_timer(state: &mut NativeState) {
        if !state.timer.is_null() {
            unsafe { msg_send_void0(state.timer, objc_sel(c"invalidate")) };
            state.timer = std::ptr::null_mut();
        }
        state.last_tick = None;
    }

    // ---- Screen windows ------------------------------------------------------------------

    fn screen_entries() -> Vec<ScreenEntry> {
        unsafe {
            let screens = msg_send_id0(objc_class(c"NSScreen"), objc_sel(c"screens"));
            if screens.is_null() {
                return Vec::new();
            }
            let count = msg_send_usize0(screens, objc_sel(c"count"));
            let mut appkit_frames = Vec::with_capacity(count);
            for index in 0..count {
                let screen = msg_send_id_usize(screens, objc_sel(c"objectAtIndex:"), index);
                if !screen.is_null() {
                    appkit_frames.push(msg_send_rect0(screen, objc_sel(c"frame")));
                }
            }
            let primary_height = appkit_frames
                .first()
                .map(|frame| frame.size.height)
                .unwrap_or(0.0);
            appkit_frames
                .iter()
                .map(|frame| ScreenEntry {
                    cg_frame: CGRect::new(
                        frame.origin.x,
                        primary_height - frame.origin.y - frame.size.height,
                        frame.size.width,
                        frame.size.height,
                    ),
                    appkit_frame: *frame,
                })
                .collect()
        }
    }

    fn destroy_screen_window(entry: &ScreenWindow) {
        view_registry()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&(entry.view as usize));
        unsafe {
            msg_send_void_id(entry.window, objc_sel(c"orderOut:"), std::ptr::null_mut());
            msg_send_void_id(
                entry.window,
                objc_sel(c"setContentView:"),
                std::ptr::null_mut(),
            );
            msg_send_void0(entry.window, objc_sel(c"close"));
            // The content view was released when the window dropped it; release our +1 window.
            msg_send_void0(entry.window, objc_sel(c"release"));
        }
    }

    fn create_screen_window(
        inner: &Arc<OverlayInner>,
        screen: &ScreenEntry,
    ) -> Option<ScreenWindow> {
        unsafe {
            let alloc = msg_send_id0(objc_class(c"NSPanel"), objc_sel(c"alloc"));
            if alloc.is_null() {
                return None;
            }
            let window = msg_send_id_rect_usize_usize_bool(
                alloc,
                objc_sel(c"initWithContentRect:styleMask:backing:defer:"),
                screen.appkit_frame,
                NS_NONACTIVATING_PANEL_STYLE_MASK,
                NS_BACKING_STORE_BUFFERED,
                0,
            );
            if window.is_null() {
                return None;
            }
            let clear_color = msg_send_id0(objc_class(c"NSColor"), objc_sel(c"clearColor"));
            msg_send_void_bool(window, objc_sel(c"setOpaque:"), false);
            msg_send_void_bool(window, objc_sel(c"setHasShadow:"), false);
            msg_send_void_bool(window, objc_sel(c"setIgnoresMouseEvents:"), true);
            msg_send_void_id(window, objc_sel(c"setBackgroundColor:"), clear_color);
            msg_send_void_isize(window, objc_sel(c"setLevel:"), NS_STATUS_WINDOW_LEVEL);
            msg_send_void_usize(
                window,
                objc_sel(c"setCollectionBehavior:"),
                CURSOR_COLLECTION_BEHAVIOR,
            );
            msg_send_void_bool(window, objc_sel(c"setReleasedWhenClosed:"), false);
            msg_send_void_bool(window, objc_sel(c"setHidesOnDeactivate:"), false);
            msg_send_void_bool(window, objc_sel(c"setMovableByWindowBackground:"), false);

            let content_rect = CGRect::new(
                0.0,
                0.0,
                screen.appkit_frame.size.width,
                screen.appkit_frame.size.height,
            );
            let view_alloc = msg_send_id0(view_class(), objc_sel(c"alloc"));
            if view_alloc.is_null() {
                msg_send_void0(window, objc_sel(c"release"));
                return None;
            }
            let view = msg_send_id_rect(view_alloc, objc_sel(c"initWithFrame:"), content_rect);
            if view.is_null() {
                msg_send_void0(window, objc_sel(c"release"));
                return None;
            }
            view_registry()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(
                    view as usize,
                    ViewInfo {
                        inner: Arc::downgrade(inner),
                        screen: screen.cg_frame,
                    },
                );
            msg_send_void_id(window, objc_sel(c"setContentView:"), view);
            // `setContentView:` retains the view; drop our +1 `alloc` ownership.
            msg_send_void0(view, objc_sel(c"release"));
            Some(ScreenWindow {
                window,
                view,
                screen: *screen,
            })
        }
    }

    fn screen_matches(window: &ScreenWindow, screen: &ScreenEntry) -> bool {
        window.screen.cg_frame == screen.cg_frame
            && window.screen.appkit_frame == screen.appkit_frame
    }

    /// Reconciles the overlay's per-screen panels with the current `NSScreen.screens` list.
    /// Only windows whose screen geometry disappeared/changed are destroyed, missing screens get
    /// a fresh panel (retried on later calls if creation failed), and newly created windows are
    /// returned so the caller can order them front.
    fn ensure_windows(inner: &Arc<OverlayInner>, state: &mut NativeState) -> Vec<ObjcId> {
        let screens = screen_entries();
        // Drop windows tied to screens that vanished or changed geometry (including all windows
        // when no screens are active, e.g. display sleep).
        let mut kept = Vec::with_capacity(state.windows.len());
        for window in state.windows.drain(..) {
            if screens.iter().any(|screen| screen_matches(&window, screen)) {
                kept.push(window);
            } else {
                destroy_screen_window(&window);
            }
        }
        state.windows = kept;

        let mut created = Vec::new();
        for screen in &screens {
            if state
                .windows
                .iter()
                .any(|window| screen_matches(window, screen))
            {
                continue;
            }
            if let Some(window) = create_screen_window(inner, screen) {
                created.push(window.window);
                state.windows.push(window);
            }
        }
        created
    }

    fn redraw_views(inner: &Arc<OverlayInner>) {
        let views: Vec<ObjcId> = {
            let state = inner.lock_native();
            state.windows.iter().map(|entry| entry.view).collect()
        };
        unsafe {
            for view in views {
                msg_send_void_bool(view, objc_sel(c"setNeedsDisplay:"), true);
            }
        }
    }

    /// Destroys every overlay panel and stops the animation timer (idempotent).
    fn teardown_windows(state: &mut NativeState) {
        for entry in state.windows.drain(..) {
            destroy_screen_window(&entry);
        }
        state.shown = false;
        stop_timer(state);
    }

    // ---- Refresh / shutdown entry points -------------------------------------------------

    pub(super) fn clock_is_native(inner: &OverlayInner) -> bool {
        !inner.lock_native().windows.is_empty()
    }

    pub(super) fn refresh(inner: &Arc<OverlayInner>) {
        // Without an `NSApplication` (tests, CLI, worker threads before launch) stay a pure
        // state machine; never touch AppKit.
        if unsafe { NSApp.is_null() } {
            return;
        }
        if unsafe { pthread_main_np() != 0 } {
            refresh_on_main(inner);
        } else {
            unsafe {
                let context = Box::into_raw(Box::new(Arc::clone(inner))).cast::<c_void>();
                dispatch_async_f(&raw const _dispatch_main_q, context, refresh_trampoline);
            }
        }
    }

    unsafe extern "C" fn refresh_trampoline(context: *mut c_void) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let inner = unsafe { Box::from_raw(context.cast::<Arc<OverlayInner>>()) };
            refresh_on_main(&inner);
        }));
    }

    fn refresh_on_main(inner: &Arc<OverlayInner>) {
        // Main-thread callers are not guaranteed to sit inside an AppKit autorelease pool
        // (e.g. GPUI entity updates); wrap the AppKit work so autoreleased objects never leak.
        let pool = unsafe { objc_autoreleasePoolPush() };
        refresh_on_main_inner(inner);
        unsafe { objc_autoreleasePoolPop(pool) };
    }

    fn refresh_on_main_inner(inner: &Arc<OverlayInner>) {
        if !is_appkit_ready() {
            return;
        }
        let (visible, animating) = {
            let model = inner.lock_model();
            (model.visible, model.is_animating())
        };
        let mut state = inner.lock_native();
        if !visible {
            teardown_windows(&mut state);
            return;
        }
        let created = ensure_windows(inner, &mut state);
        if state.windows.is_empty() {
            // No active displays (or window creation failed): don't spin a timer over nothing.
            state.shown = false;
            stop_timer(&mut state);
            return;
        }
        let to_order_front: Vec<ObjcId> = if !state.shown {
            state.shown = true;
            state.windows.iter().map(|entry| entry.window).collect()
        } else {
            created
        };
        if !to_order_front.is_empty() {
            unsafe {
                for window in to_order_front {
                    msg_send_void0(window, objc_sel(c"orderFrontRegardless"));
                }
            }
        }
        let views: Vec<ObjcId> = state.windows.iter().map(|entry| entry.view).collect();
        unsafe {
            for view in views {
                msg_send_void_bool(view, objc_sel(c"setNeedsDisplay:"), true);
            }
        }
        if animating {
            start_timer(inner, &mut state);
        } else {
            stop_timer(&mut state);
        }
    }

    struct ShutdownPayload {
        windows: Vec<ScreenWindow>,
        timer: ObjcId,
        target: ObjcId,
    }

    // SAFETY: the payload owns raw Objective-C handles that are only released on the main thread.
    unsafe impl Send for ShutdownPayload {}

    /// Runs on the AppKit main thread: invalidates the run-loop timer, tears down the panels and
    /// releases the timer target.
    fn cleanup_payload(payload: &mut ShutdownPayload) {
        if !payload.timer.is_null() {
            unsafe { msg_send_void0(payload.timer, objc_sel(c"invalidate")) };
            payload.timer = std::ptr::null_mut();
        }
        for entry in &payload.windows {
            destroy_screen_window(entry);
        }
        payload.windows.clear();
        if !payload.target.is_null() {
            unsafe { msg_send_void0(payload.target, objc_sel(c"release")) };
            payload.target = std::ptr::null_mut();
        }
    }

    unsafe extern "C" fn shutdown_trampoline(context: *mut c_void) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut payload = unsafe { Box::from_raw(context.cast::<ShutdownPayload>()) };
            cleanup_payload(&mut payload);
        }));
    }

    pub(super) fn shutdown(state: &mut NativeState) {
        // Detach every handle up front. Timer invalidation and AppKit releases are deferred to
        // the main thread when the last overlay handle is dropped on a worker thread, because
        // invalidating a run-loop timer from another thread is not thread-safe.
        let windows: Vec<ScreenWindow> = std::mem::take(&mut state.windows);
        let timer = std::mem::replace(&mut state.timer, std::ptr::null_mut());
        let target = std::mem::replace(&mut state.timer_target, std::ptr::null_mut());
        state.last_tick = None;
        state.shown = false;
        if !target.is_null() {
            timer_targets()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .remove(&(target as usize));
        }
        if !windows.is_empty() {
            let mut registry = view_registry()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for entry in &windows {
                registry.remove(&(entry.view as usize));
            }
        }
        if windows.is_empty() && timer.is_null() && target.is_null() {
            return;
        }
        let mut payload = ShutdownPayload {
            windows,
            timer,
            target,
        };
        if is_appkit_ready() {
            cleanup_payload(&mut payload);
        } else if unsafe { !NSApp.is_null() } {
            unsafe {
                let context = Box::into_raw(Box::new(payload)).cast::<c_void>();
                dispatch_async_f(&raw const _dispatch_main_q, context, shutdown_trampoline);
            }
        } else {
            // AppKit is already gone: drop handles without messaging deallocated classes.
            payload.windows.clear();
            payload.timer = std::ptr::null_mut();
            payload.target = std::ptr::null_mut();
        }
    }

    // ---- CoreGraphics + AppKit text drawing ----------------------------------------------

    fn set_fill(ctx: CGContextRef, color: Rgb, alpha: f32) {
        unsafe {
            CGContextSetRGBFillColor(
                ctx,
                f64::from(color.r) / 255.0,
                f64::from(color.g) / 255.0,
                f64::from(color.b) / 255.0,
                f64::from(alpha.clamp(0.0, 1.0)),
            );
        }
    }

    fn set_stroke(ctx: CGContextRef, color: Rgb, alpha: f32) {
        unsafe {
            CGContextSetRGBStrokeColor(
                ctx,
                f64::from(color.r) / 255.0,
                f64::from(color.g) / 255.0,
                f64::from(color.b) / 255.0,
                f64::from(alpha.clamp(0.0, 1.0)),
            );
        }
    }

    fn replay_path(ctx: CGContextRef, path: &ScribblePath, dx: f64, dy: f64) {
        unsafe {
            CGContextBeginPath(ctx);
            for cmd in &path.commands {
                match *cmd {
                    PathCmd::Move(x, y) => {
                        CGContextMoveToPoint(ctx, f64::from(x) + dx, f64::from(y) + dy)
                    }
                    PathCmd::Line(x, y) => {
                        CGContextAddLineToPoint(ctx, f64::from(x) + dx, f64::from(y) + dy)
                    }
                    PathCmd::Quad {
                        control: (cx, cy),
                        to: (x, y),
                    } => CGContextAddQuadCurveToPoint(
                        ctx,
                        f64::from(cx) + dx,
                        f64::from(cy) + dy,
                        f64::from(x) + dx,
                        f64::from(y) + dy,
                    ),
                    PathCmd::Close => CGContextClosePath(ctx),
                }
            }
        }
    }

    fn fill_path(ctx: CGContextRef, path: &ScribblePath, color: Rgb, alpha: f32) {
        unsafe {
            CGContextSaveGState(ctx);
            replay_path(ctx, path, 0.0, 0.0);
            set_fill(ctx, color, alpha);
            CGContextFillPath(ctx);
            CGContextRestoreGState(ctx);
        }
    }

    fn stroke_path(
        ctx: CGContextRef,
        path: &ScribblePath,
        color: Rgb,
        alpha: f32,
        line_width: f32,
    ) {
        unsafe {
            CGContextSaveGState(ctx);
            replay_path(ctx, path, 0.0, 0.0);
            set_stroke(ctx, color, alpha);
            CGContextSetLineWidth(ctx, f64::from(line_width));
            CGContextSetLineCap(ctx, 1); // kCGLineCapRound
            CGContextSetLineJoin(ctx, 1); // kCGLineJoinRound
            CGContextStrokePath(ctx);
            CGContextRestoreGState(ctx);
        }
    }

    fn fill_ellipse(ctx: CGContextRef, rect: CGRect, color: Rgb, alpha: f32) {
        unsafe {
            set_fill(ctx, color, alpha);
            CGContextFillEllipseInRect(ctx, rect);
        }
    }

    /// Hard 50 % checkerboard clipped to `clip` (already positioned in local space). Cells are
    /// anchored at `cell_origin` with row 0 starting on an even column, mirroring the Swift loops.
    fn checker_fill(
        ctx: CGContextRef,
        clip: &ScribblePath,
        cell_origin: (f64, f64),
        size: (f64, f64),
        color: Rgb,
    ) {
        let cell = f64::from(CHECKER_CELL);
        let cols = (size.0 / cell).ceil() as i64;
        let rows = (size.1 / cell).ceil() as i64;
        unsafe {
            CGContextSaveGState(ctx);
            replay_path(ctx, clip, 0.0, 0.0);
            CGContextClip(ctx);
            set_fill(ctx, color, 1.0);
            for row in 0..rows {
                let mut col = row & 1;
                while col < cols {
                    let x = cell_origin.0 + col as f64 * cell;
                    let y = cell_origin.1 + row as f64 * cell;
                    CGContextFillRect(ctx, CGRect::new(x, y, cell, cell));
                    col += 2;
                }
            }
            CGContextRestoreGState(ctx);
        }
    }

    /// AppKit-backed rounded-semibold label text (`CueTheme.bodyFont(size:weight: .semibold)`).
    /// All objects are autoreleased; [`render_overlay`] wraps every frame in an autorelease pool.
    struct TextArt {
        string: ObjcId,
        attrs: ObjcId,
        size: CGSize,
    }

    impl TextArt {
        fn new(text: &str, size: f64, color: Rgb, alpha: f32) -> Option<Self> {
            let c_text = CString::new(text.replace('\0', " ")).ok()?;
            unsafe {
                let string = msg_send_id_cstr(
                    objc_class(c"NSString"),
                    objc_sel(c"stringWithUTF8String:"),
                    c_text.as_ptr(),
                );
                if string.is_null() {
                    return None;
                }
                let font_class = objc_class(c"NSFont");
                let base_font = msg_send_id_f64_f64(
                    font_class,
                    objc_sel(c"systemFontOfSize:weight:"),
                    size,
                    NS_FONT_WEIGHT_SEMIBOLD,
                );
                if base_font.is_null() {
                    return None;
                }
                let mut font = base_font;
                let descriptor = msg_send_id0(base_font, objc_sel(c"fontDescriptor"));
                if !descriptor.is_null() {
                    let rounded_descriptor = msg_send_id_id(
                        descriptor,
                        objc_sel(c"fontDescriptorWithDesign:"),
                        NSFontDescriptorSystemDesignRounded,
                    );
                    if !rounded_descriptor.is_null() {
                        let rounded_font = msg_send_id_id_f64(
                            font_class,
                            objc_sel(c"fontWithDescriptor:size:"),
                            rounded_descriptor,
                            size,
                        );
                        if !rounded_font.is_null() {
                            font = rounded_font;
                        }
                    }
                }
                let ns_color = msg_send_id_color(
                    objc_class(c"NSColor"),
                    objc_sel(c"colorWithSRGBRed:green:blue:alpha:"),
                    f64::from(color.r) / 255.0,
                    f64::from(color.g) / 255.0,
                    f64::from(color.b) / 255.0,
                    f64::from(alpha.clamp(0.0, 1.0)),
                );
                let attrs =
                    msg_send_id0(objc_class(c"NSMutableDictionary"), objc_sel(c"dictionary"));
                if ns_color.is_null() || attrs.is_null() {
                    return None;
                }
                msg_send_void_id_id(
                    attrs,
                    objc_sel(c"setObject:forKey:"),
                    font,
                    NSFontAttributeName,
                );
                msg_send_void_id_id(
                    attrs,
                    objc_sel(c"setObject:forKey:"),
                    ns_color,
                    NSForegroundColorAttributeName,
                );
                let measured = msg_send_size_id(string, objc_sel(c"sizeWithAttributes:"), attrs);
                Some(Self {
                    string,
                    attrs,
                    size: measured,
                })
            }
        }

        fn draw(&self, x: f64, y: f64) {
            unsafe {
                msg_send_void_point_id(
                    self.string,
                    objc_sel(c"drawAtPoint:withAttributes:"),
                    CGPoint { x, y },
                    self.attrs,
                );
            }
        }
    }

    fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
        a + (b - a) * t.clamp(0.0, 1.0)
    }

    /// Renders one screen's slice of the overlay into a flipped (`isFlipped = YES`) view's
    /// CoreGraphics context. All coordinates are view-local top-left points.
    fn render_overlay(ctx: CGContextRef, screen: CGRect, snapshot: &CursorOverlaySnapshot) {
        if !snapshot.visible {
            return;
        }
        let pool = unsafe { objc_autoreleasePoolPush() };
        let palette = CursorPalette::resolve(snapshot.dark);
        let ox = screen.origin.x;
        let oy = screen.origin.y;

        // 1) Pre-Flight spotlight (breathing vermilion corner-brackets + confirm pill).
        if let Some(spotlight) = &snapshot.spotlight {
            let local_box = RectF::new(
                spotlight.box_rect.x - ox as f32,
                spotlight.box_rect.y - oy as f32,
                spotlight.box_rect.width,
                spotlight.box_rect.height,
            );
            let view_bounds = CGRect::new(
                -160.0,
                -160.0,
                screen.size.width + 320.0,
                screen.size.height + 320.0,
            );
            let box_cg = CGRect::new(
                f64::from(local_box.x),
                f64::from(local_box.y),
                f64::from(local_box.width),
                f64::from(local_box.height),
            );
            if box_cg.intersects(view_bounds) {
                draw_spotlight(
                    ctx,
                    local_box,
                    spotlight.pulse,
                    &snapshot.spotlight_label,
                    palette,
                );
            }
        }

        // 2) Fading vermilion ink trail left behind during curved spring glides.
        if snapshot.trail.len() >= 2 {
            draw_trail(ctx, &snapshot.trail, ox, oy, palette);
        }

        // 3) Drag elastic vermilion dashed tether + anchor dot.
        if let Some(drag) = &snapshot.drag {
            let cur = snapshot.render_point.or(snapshot.point).unwrap_or(drag.to);
            draw_drag(ctx, drag, cur, ox, oy, palette);
        }

        // 4) Move / Hover soft vermilion target halo.
        if let Some(halo) = &snapshot.hover_halo {
            draw_hover_halo(ctx, halo, ox, oy, palette);
        }

        // 5) Click / double-click expanding vermilion ink ripples & micro corner-brackets.
        if !snapshot.ripples.is_empty() {
            draw_ripples(ctx, &snapshot.ripples, ox, oy, palette);
        }
        if !snapshot.brackets.is_empty() {
            draw_brackets(ctx, &snapshot.brackets, ox, oy, palette);
        }

        // 6) Right-click outward pulse + 5 radial menu dots.
        if let Some(burst) = &snapshot.radial_burst {
            draw_radial_burst(ctx, burst, ox, oy, palette);
        }

        // 7) Scroll directional vermilion chevron wave + kinetic ink streaks.
        if let Some(scroll) = &snapshot.scroll {
            draw_scroll_fx(ctx, scroll, ox, oy, palette);
        }

        // 8) Lockstep pointer arrow (curved spring position + velocity banking tilt + press scale)
        //    and compact Scribble badge / docked typing pill / keycap badge.
        if let Some((px, py)) = snapshot.render_point.or(snapshot.point) {
            let x = f64::from(px) - ox;
            let y = f64::from(py) - oy;
            if x >= -64.0
                && x < screen.size.width + 64.0
                && y >= -64.0
                && y < screen.size.height + 64.0
            {
                draw_cursor(ctx, x, y, snapshot, palette);
            }
        }

        // 9) Key combo tactile keycap badge popping beside the cursor.
        if let Some(keycap) = &snapshot.keycap {
            draw_keycap_fx(ctx, keycap, ox, oy, palette);
        }

        // 10) Open App / Open URL radiant ink-card launch pulse.
        if let Some(launch) = &snapshot.launch {
            draw_launch_fx(ctx, launch, screen, palette);
        }

        unsafe { objc_autoreleasePoolPop(pool) };
    }

    fn draw_trail(
        ctx: CGContextRef,
        trail: &[TrailPoint],
        ox: f64,
        oy: f64,
        palette: CursorPalette,
    ) {
        let len = trail.len();
        if len < 2 {
            return;
        }
        unsafe {
            CGContextSaveGState(ctx);
            CGContextSetLineCap(ctx, 1);
            CGContextSetLineJoin(ctx, 1);
            for i in 1..len {
                let a = trail[i - 1];
                let b = trail[i];
                let frac = i as f32 / len as f32;
                let alpha = (b.opacity * frac * 0.65).clamp(0.0, 0.75);
                if alpha <= 0.01 {
                    continue;
                }
                let width = (TRAIL_STROKE_WIDTH * (0.35 + 0.65 * frac)).max(0.8);
                set_stroke(ctx, palette.accent, alpha);
                CGContextSetLineWidth(ctx, f64::from(width));
                CGContextBeginPath(ctx);
                CGContextMoveToPoint(ctx, f64::from(a.x) - ox, f64::from(a.y) - oy);
                CGContextAddLineToPoint(ctx, f64::from(b.x) - ox, f64::from(b.y) - oy);
                CGContextStrokePath(ctx);
            }
            CGContextRestoreGState(ctx);
        }
    }

    fn draw_ripples(
        ctx: CGContextRef,
        ripples: &[RippleSnapshot],
        ox: f64,
        oy: f64,
        palette: CursorPalette,
    ) {
        for r in ripples {
            if r.opacity <= 0.005 || r.radius <= 0.5 {
                continue;
            }
            let cx = f64::from(r.x) - ox;
            let cy = f64::from(r.y) - oy;
            let d = r.radius * 2.0;
            let loop_shape = loop_path(
                RectF::new(-r.radius, -r.radius, d, d),
                RIPPLE_WOBBLE,
                r.seed,
            );
            unsafe {
                CGContextSaveGState(ctx);
                CGContextTranslateCTM(ctx, cx, cy);
            }
            stroke_path(ctx, &loop_shape, palette.accent, r.opacity, r.line_width);
            unsafe { CGContextRestoreGState(ctx) };
        }
    }

    fn draw_brackets(
        ctx: CGContextRef,
        brackets: &[BracketSnapshot],
        ox: f64,
        oy: f64,
        palette: CursorPalette,
    ) {
        for b in brackets {
            if b.opacity <= 0.01 {
                continue;
            }
            let cx = f64::from(b.x) - ox;
            let cy = f64::from(b.y) - oy;
            let s = f64::from(b.spread);
            let arm = 5.5_f64;
            unsafe {
                CGContextSaveGState(ctx);
                set_stroke(ctx, palette.accent, b.opacity * 0.9);
                CGContextSetLineWidth(ctx, 1.8);
                CGContextSetLineCap(ctx, 1);
                CGContextSetLineJoin(ctx, 1);
                for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    let vx = cx + sx * s;
                    let vy = cy + sy * s;
                    CGContextBeginPath(ctx);
                    CGContextMoveToPoint(ctx, vx - sx * arm, vy);
                    CGContextAddLineToPoint(ctx, vx, vy);
                    CGContextAddLineToPoint(ctx, vx, vy - sy * arm);
                    CGContextStrokePath(ctx);
                }
                CGContextRestoreGState(ctx);
            }
        }
    }

    fn draw_radial_burst(
        ctx: CGContextRef,
        burst: &RadialBurstSnapshot,
        ox: f64,
        oy: f64,
        palette: CursorPalette,
    ) {
        if burst.opacity <= 0.01 {
            return;
        }
        let cx = f64::from(burst.x) - ox;
        let cy = f64::from(burst.y) - oy;
        let p = f64::from(burst.progress);

        // Subtle outward pulse ring.
        let r = (6.0 + 18.0 * p) as f32;
        let ring = loop_path(
            RectF::new(-r, -r, r * 2.0, r * 2.0),
            0.6,
            cursor_ring_seed().wrapping_add(41),
        );
        unsafe {
            CGContextSaveGState(ctx);
            CGContextTranslateCTM(ctx, cx, cy);
        }
        stroke_path(ctx, &ring, palette.accent, burst.opacity * 0.72, 1.7);
        unsafe { CGContextRestoreGState(ctx) };

        // 5 radial vermilion menu dots bursting outward in an arc.
        let dist = 10.0 + 18.0 * p;
        let dot_r = 2.6 * (1.0 - 0.35 * p);
        for i in 0..5 {
            let angle = -0.85 + (i as f64) * 0.425;
            let dx = cx + angle.cos() * dist;
            let dy = cy + angle.sin() * dist;
            fill_ellipse(
                ctx,
                CGRect::new(dx - dot_r, dy - dot_r, dot_r * 2.0, dot_r * 2.0),
                palette.accent,
                burst.opacity,
            );
        }
    }

    fn draw_hover_halo(
        ctx: CGContextRef,
        halo: &HoverHaloSnapshot,
        ox: f64,
        oy: f64,
        palette: CursorPalette,
    ) {
        if halo.opacity <= 0.01 {
            return;
        }
        let cx = f64::from(halo.x) - ox;
        let cy = f64::from(halo.y) - oy;
        let r = f64::from(halo.radius);
        fill_ellipse(
            ctx,
            CGRect::new(cx - r, cy - r, r * 2.0, r * 2.0),
            palette.accent,
            halo.opacity * 0.14,
        );
        let ring = loop_path(
            RectF::new(
                -halo.radius,
                -halo.radius,
                halo.radius * 2.0,
                halo.radius * 2.0,
            ),
            0.45,
            cursor_ring_seed().wrapping_add(73),
        );
        unsafe {
            CGContextSaveGState(ctx);
            CGContextTranslateCTM(ctx, cx, cy);
        }
        stroke_path(ctx, &ring, palette.accent, halo.opacity * 0.55, 1.5);
        unsafe { CGContextRestoreGState(ctx) };
    }

    fn draw_scroll_fx(
        ctx: CGContextRef,
        scroll: &ScrollSnapshot,
        ox: f64,
        oy: f64,
        palette: CursorPalette,
    ) {
        if scroll.opacity <= 0.01 {
            return;
        }
        let cx = f64::from(scroll.x) - ox;
        let cy = f64::from(scroll.y) - oy;
        let vertical = scroll.dy.abs() >= scroll.dx.abs();
        let dir = if vertical {
            if scroll.dy >= 0.0 { 1.0_f64 } else { -1.0_f64 }
        } else if scroll.dx >= 0.0 {
            1.0_f64
        } else {
            -1.0_f64
        };
        let p = f64::from(scroll.progress);

        unsafe {
            CGContextSaveGState(ctx);
            CGContextSetLineCap(ctx, 1);
            CGContextSetLineJoin(ctx, 1);
            // 3 animated directional vermilion chevrons + flanking kinetic ink streaks.
            for i in 0..3 {
                let phase = ((p * 2.4) + (i as f64) * 0.33).rem_euclid(1.0);
                let wave_alpha = scroll.opacity * (phase * std::f64::consts::PI).sin() as f32;
                if wave_alpha <= 0.02 {
                    continue;
                }
                let offset = (phase - 0.5) * 32.0 * dir;
                set_stroke(ctx, palette.accent, wave_alpha);
                CGContextSetLineWidth(ctx, 2.2);
                CGContextBeginPath(ctx);
                if vertical {
                    let y = cy + 28.0 * dir + offset;
                    CGContextMoveToPoint(ctx, cx - 7.0, y - 4.5 * dir);
                    CGContextAddLineToPoint(ctx, cx, y + 3.0 * dir);
                    CGContextAddLineToPoint(ctx, cx + 7.0, y - 4.5 * dir);
                } else {
                    let x = cx + 28.0 * dir + offset;
                    CGContextMoveToPoint(ctx, x - 4.5 * dir, cy - 7.0);
                    CGContextAddLineToPoint(ctx, x + 3.0 * dir, cy);
                    CGContextAddLineToPoint(ctx, x - 4.5 * dir, cy + 7.0);
                }
                CGContextStrokePath(ctx);
            }
            // Flanking kinetic ink streaks.
            set_stroke(ctx, palette.accent, scroll.opacity * 0.45);
            CGContextSetLineWidth(ctx, 1.4);
            for side in [-14.0_f64, 14.0_f64] {
                let shift = ((p * 2.0).rem_euclid(1.0) - 0.5) * 18.0 * dir;
                CGContextBeginPath(ctx);
                if vertical {
                    CGContextMoveToPoint(ctx, cx + side, cy + 16.0 * dir + shift - 6.0 * dir);
                    CGContextAddLineToPoint(ctx, cx + side, cy + 16.0 * dir + shift + 6.0 * dir);
                } else {
                    CGContextMoveToPoint(ctx, cx + 16.0 * dir + shift - 6.0 * dir, cy + side);
                    CGContextAddLineToPoint(ctx, cx + 16.0 * dir + shift + 6.0 * dir, cy + side);
                }
                CGContextStrokePath(ctx);
            }
            CGContextRestoreGState(ctx);
        }
    }

    fn draw_drag(
        ctx: CGContextRef,
        drag: &DragSnapshot,
        current: (f32, f32),
        ox: f64,
        oy: f64,
        palette: CursorPalette,
    ) {
        if drag.opacity <= 0.01 {
            return;
        }
        let fx = f64::from(drag.from.0) - ox;
        let fy = f64::from(drag.from.1) - oy;
        let tx = f64::from(current.0) - ox;
        let ty = f64::from(current.1) - oy;

        // Anchor dot at drag origin.
        fill_ellipse(
            ctx,
            CGRect::new(fx - 4.5, fy - 4.5, 9.0, 9.0),
            palette.accent,
            drag.opacity * 0.85,
        );

        // Elastic vermilion dashed tether connecting origin to current pointer.
        let mx = (fx + tx) * 0.5;
        let my = (fy + ty) * 0.5 + 10.0 * f64::from(drag.opacity);
        let dashes = [6.0_f64, 4.5_f64];
        unsafe {
            CGContextSaveGState(ctx);
            set_stroke(ctx, palette.accent, drag.opacity * 0.9);
            CGContextSetLineWidth(ctx, 2.0);
            CGContextSetLineCap(ctx, 1);
            CGContextSetLineDash(ctx, 0.0, dashes.as_ptr(), dashes.len());
            CGContextBeginPath(ctx);
            CGContextMoveToPoint(ctx, fx, fy);
            CGContextAddQuadCurveToPoint(ctx, mx, my, tx, ty);
            CGContextStrokePath(ctx);
            CGContextRestoreGState(ctx);
        }

        // Release settle pop ring.
        if !drag.active && drag.release_progress < 1.0 {
            let r = 8.0 + 18.0 * drag.release_progress;
            let ring = loop_path(
                RectF::new(-r, -r, r * 2.0, r * 2.0),
                0.7,
                cursor_ring_seed().wrapping_add(97),
            );
            unsafe {
                CGContextSaveGState(ctx);
                CGContextTranslateCTM(ctx, tx, ty);
            }
            stroke_path(ctx, &ring, palette.accent, drag.opacity, 2.2);
            unsafe { CGContextRestoreGState(ctx) };
        }
    }

    fn draw_typing_pill(
        ctx: CGContextRef,
        anchor_x: f64,
        anchor_y: f64,
        typing: &TypingSnapshot,
        palette: CursorPalette,
    ) {
        let display = if typing.visible_text.is_empty() {
            " ".to_string()
        } else {
            typing.visible_text.clone()
        };
        let Some(text) = TextArt::new(&display, 11.5, palette.ink, 1.0) else {
            return;
        };
        let pad_h = 10.0_f32;
        let pad_v = 5.0_f32;
        let caret_w = 2.0_f32;
        let caret_gap = 2.5_f32;
        let pill_w = (pad_h * 2.0 + text.size.width as f32 + caret_gap + caret_w).max(52.0);
        let pill_h = pad_v * 2.0 + text.size.height as f32;
        let pill = RectF::new(
            anchor_x as f32 + 20.0,
            anchor_y as f32 - pill_h - 8.0 - typing.keystroke_bounce,
            pill_w,
            pill_h,
        );
        let seed = fnv1a_seed("cue.cursor.typing.pill");
        let shadow_rect = RectF::new(pill.x + 2.0, pill.y + 2.0, pill.width, pill.height);
        let shadow_shape = rounded_rect_path(shadow_rect, 8.0, 0.5, seed, false);
        checker_fill(
            ctx,
            &shadow_shape,
            (f64::from(shadow_rect.x), f64::from(shadow_rect.y)),
            (f64::from(shadow_rect.width), f64::from(shadow_rect.height)),
            palette.ink,
        );
        let pill_shape = rounded_rect_path(pill, 8.0, 0.35, seed, true);
        fill_path(ctx, &pill_shape, palette.card, 1.0);
        stroke_path(ctx, &pill_shape, palette.accent, 1.0, 1.6);
        text.draw(f64::from(pill.x + pad_h), f64::from(pill.y + pad_v));

        if typing.caret_visible {
            let caret_x = f64::from(pill.x + pad_h) + text.size.width + f64::from(caret_gap);
            let caret_y = f64::from(pill.y + pad_v);
            unsafe {
                set_fill(ctx, palette.accent, 1.0);
                CGContextFillRect(
                    ctx,
                    CGRect::new(
                        caret_x,
                        caret_y,
                        f64::from(caret_w),
                        text.size.height.max(12.0),
                    ),
                );
            }
        }
    }

    fn draw_keycap_fx(
        ctx: CGContextRef,
        keycap: &KeycapSnapshot,
        ox: f64,
        oy: f64,
        palette: CursorPalette,
    ) {
        if keycap.opacity <= 0.01 || keycap.keys.is_empty() {
            return;
        }
        let mut cursor_x = (f64::from(keycap.x) - ox) as f32 + 22.0;
        let base_y = (f64::from(keycap.y) - oy) as f32 - 34.0 + keycap.press_depth;

        for (idx, label) in keycap.keys.iter().enumerate() {
            let Some(text) = TextArt::new(label, 12.0, palette.ink, keycap.opacity) else {
                continue;
            };
            let cap_w = (text.size.width as f32 + 16.0).max(26.0);
            let cap_h = (text.size.height as f32 + 10.0).max(24.0);
            let lip = (3.0 - keycap.press_depth).max(0.5);

            // Tactile 3D bottom lip.
            let lip_rect = RectF::new(cursor_x, base_y + lip, cap_w, cap_h);
            let lip_shape = plain_rounded_rect_path(lip_rect, 6.0);
            fill_path(ctx, &lip_shape, palette.keycap_lip(), keycap.opacity);
            stroke_path(ctx, &lip_shape, palette.ink, keycap.opacity, 1.4);

            // Keycap top face.
            let face_rect = RectF::new(cursor_x, base_y, cap_w, cap_h);
            let face_shape = rounded_rect_path(
                face_rect,
                6.0,
                0.25,
                fnv1a_seed("cue.cursor.keycap").wrapping_add(idx as u64 * 17),
                true,
            );
            fill_path(ctx, &face_shape, palette.card, keycap.opacity);
            stroke_path(ctx, &face_shape, palette.ink, keycap.opacity, 1.5);

            let tx = f64::from(cursor_x) + (f64::from(cap_w) - text.size.width) * 0.5;
            let ty = f64::from(base_y) + (f64::from(cap_h) - text.size.height) * 0.5;
            text.draw(tx, ty);
            cursor_x += cap_w + 5.0;
        }
    }

    fn draw_launch_fx(
        ctx: CGContextRef,
        launch: &LaunchSnapshot,
        screen: CGRect,
        palette: CursorPalette,
    ) {
        if launch.opacity <= 0.01 {
            return;
        }
        let (cx, cy) = match launch.anchor {
            Some((ax, ay)) => (
                f64::from(ax) - screen.origin.x,
                f64::from(ay) - screen.origin.y - 28.0,
            ),
            None => (
                screen.size.width * 0.5,
                (screen.size.height * 0.16).max(68.0),
            ),
        };
        if cx < -120.0
            || cx > screen.size.width + 120.0
            || cy < -60.0
            || cy > screen.size.height + 60.0
        {
            return;
        }

        // Radiant expanding vermilion ink-card launch ring.
        let ring_r = 16.0 + 30.0 * fast_start(launch.progress);
        let ring = loop_path(
            RectF::new(-ring_r, -ring_r, ring_r * 2.0, ring_r * 2.0),
            0.7,
            fnv1a_seed("cue.cursor.launch.ring"),
        );
        unsafe {
            CGContextSaveGState(ctx);
            CGContextTranslateCTM(ctx, cx, cy);
        }
        stroke_path(ctx, &ring, palette.accent, launch.opacity * 0.65, 2.0);
        unsafe { CGContextRestoreGState(ctx) };

        // Scribble launch tag card (`App · Calculator`, `URL · github.com`).
        let tag_text = format!("{} · {}", launch.kind.tag_prefix(), launch.label);
        let Some(text) = TextArt::new(&tag_text, 11.5, palette.ink, launch.opacity) else {
            return;
        };
        let pad_h = 11.0_f32;
        let pad_v = 5.5_f32;
        let dot_d = 6.0_f32;
        let gap = 6.0_f32;
        let card_w = pad_h * 2.0 + dot_d + gap + text.size.width as f32;
        let card_h = pad_v * 2.0 + text.size.height as f32;
        let lift = -6.0 * fast_start(launch.progress);
        let card = RectF::new(
            cx as f32 - card_w * 0.5,
            cy as f32 - card_h * 0.5 + lift,
            card_w,
            card_h,
        );
        let seed = fnv1a_seed(&format!("launch.{}", launch.label));
        let shadow_rect = RectF::new(card.x + 2.5, card.y + 2.5, card.width, card.height);
        let shadow_shape = rounded_rect_path(shadow_rect, 9.0, 0.55, seed, false);
        checker_fill(
            ctx,
            &shadow_shape,
            (f64::from(shadow_rect.x), f64::from(shadow_rect.y)),
            (f64::from(shadow_rect.width), f64::from(shadow_rect.height)),
            palette.ink,
        );
        let card_shape = rounded_rect_path(card, 9.0, 0.4, seed, true);
        fill_path(ctx, &card_shape, palette.card, launch.opacity);
        stroke_path(ctx, &card_shape, palette.accent, launch.opacity, 1.8);
        fill_ellipse(
            ctx,
            CGRect::new(
                f64::from(card.x + pad_h),
                f64::from(card.y + card.height * 0.5 - dot_d * 0.5),
                f64::from(dot_d),
                f64::from(dot_d),
            ),
            palette.accent,
            launch.opacity,
        );
        text.draw(
            f64::from(card.x + pad_h + dot_d + gap),
            f64::from(card.y + pad_v),
        );
    }

    fn draw_spotlight(
        ctx: CGContextRef,
        local_box: RectF,
        pulse: f32,
        label: &str,
        palette: CursorPalette,
    ) {
        let seed = spotlight_seed(label);
        let frame_shape = rounded_rect_path(
            local_box,
            SPOTLIGHT_CORNER_RADIUS,
            SPOTLIGHT_WOBBLE,
            seed,
            true,
        );
        // Translucent tinted fill.
        fill_path(
            ctx,
            &frame_shape,
            palette.accent,
            lerp_f32(SPOTLIGHT_FILL_LOW, SPOTLIGHT_FILL_HIGH, pulse),
        );
        // Breathing vermilion corner-brackets around the target UI control + subtle outline.
        let stroke_alpha = lerp_f32(SPOTLIGHT_STROKE_LOW, SPOTLIGHT_STROKE_HIGH, pulse);
        let stroke_scale = f64::from(lerp_f32(SPOTLIGHT_SCALE_LOW, SPOTLIGHT_SCALE_HIGH, pulse));
        let cx = f64::from(local_box.x + local_box.width * 0.5);
        let cy = f64::from(local_box.y + local_box.height * 0.5);
        unsafe {
            CGContextSaveGState(ctx);
            CGContextTranslateCTM(ctx, cx, cy);
            CGContextScaleCTM(ctx, stroke_scale, stroke_scale);
            CGContextTranslateCTM(ctx, -cx, -cy);
        }
        stroke_path(ctx, &frame_shape, palette.accent, stroke_alpha * 0.45, 1.6);
        // Crisp vermilion corner-brackets at all 4 corners.
        let arm = f64::from(local_box.width.min(local_box.height) * 0.28).clamp(8.0, 18.0);
        let x0 = f64::from(local_box.x);
        let y0 = f64::from(local_box.y);
        let x1 = f64::from(local_box.x + local_box.width);
        let y1 = f64::from(local_box.y + local_box.height);
        unsafe {
            set_stroke(ctx, palette.accent, stroke_alpha);
            CGContextSetLineWidth(ctx, f64::from(CURSOR_MARKER_STROKE));
            CGContextSetLineCap(ctx, 1);
            CGContextSetLineJoin(ctx, 1);
            for (vx, vy, sx, sy) in [
                (x0, y0, 1.0, 1.0),
                (x1, y0, -1.0, 1.0),
                (x1, y1, -1.0, -1.0),
                (x0, y1, 1.0, -1.0),
            ] {
                CGContextBeginPath(ctx);
                CGContextMoveToPoint(ctx, vx + sx * arm, vy);
                CGContextAddLineToPoint(ctx, vx, vy);
                CGContextAddLineToPoint(ctx, vx, vy + sy * arm);
                CGContextStrokePath(ctx);
            }
            CGContextRestoreGState(ctx);
        }

        // Summary pill floating above the box.
        let Some(text) = TextArt::new(label, f64::from(SPOTLIGHT_FONT_SIZE), palette.ink, 1.0)
        else {
            return;
        };
        let pill =
            spotlight_pill_rect(local_box, (text.size.width as f32, text.size.height as f32));
        let pill_seed = seed.wrapping_add(5);
        // Hard checker shadow: same size as the pill, shifted by (+3, +3), wobble 0.6.
        let shadow_rect = RectF::new(
            pill.x + SPOTLIGHT_PILL_SHADOW_OFFSET,
            pill.y + SPOTLIGHT_PILL_SHADOW_OFFSET,
            pill.width,
            pill.height,
        );
        let shadow_shape = rounded_rect_path(
            shadow_rect,
            SPOTLIGHT_PILL_CORNER_RADIUS,
            SPOTLIGHT_WOBBLE,
            pill_seed,
            false,
        );
        checker_fill(
            ctx,
            &shadow_shape,
            (f64::from(shadow_rect.x), f64::from(shadow_rect.y)),
            (f64::from(shadow_rect.width), f64::from(shadow_rect.height)),
            palette.ink,
        );
        let pill_shape = rounded_rect_path(
            pill,
            SPOTLIGHT_PILL_CORNER_RADIUS,
            SPOTLIGHT_PILL_WOBBLE,
            pill_seed,
            true,
        );
        fill_path(ctx, &pill_shape, palette.card, 1.0);
        stroke_path(ctx, &pill_shape, palette.ink, 1.0, SPOTLIGHT_PILL_STROKE);
        // Accent dot + summary text.
        fill_ellipse(
            ctx,
            CGRect::new(
                f64::from(pill.x + SPOTLIGHT_PILL_PAD_H),
                f64::from(pill.y + pill.height * 0.5 - SPOTLIGHT_DOT_SIZE * 0.5),
                f64::from(SPOTLIGHT_DOT_SIZE),
                f64::from(SPOTLIGHT_DOT_SIZE),
            ),
            palette.accent,
            1.0,
        );
        text.draw(
            f64::from(pill.x + SPOTLIGHT_PILL_PAD_H + SPOTLIGHT_DOT_SIZE + SPOTLIGHT_DOT_GAP),
            f64::from(pill.y + SPOTLIGHT_PILL_PAD_V),
        );
    }

    fn draw_cursor(
        ctx: CGContextRef,
        px: f64,
        py: f64,
        snapshot: &CursorOverlaySnapshot,
        palette: CursorPalette,
    ) {
        // 1) Legacy single click ring fallback when ripples vec is empty.
        if snapshot.ripples.is_empty() && snapshot.ripple_opacity > 0.001 {
            let ring_size = RIPPLE_SIZE;
            let inset = RIPPLE_INSET;
            let loop_rect = RectF::new(
                inset,
                inset,
                ring_size - inset * 2.0,
                ring_size - inset * 2.0,
            );
            let loop_shape = loop_path(loop_rect, RIPPLE_WOBBLE, cursor_ring_seed());
            let half = f64::from(ring_size * 0.5);
            let scale = f64::from(snapshot.ripple_scale.max(0.001));
            unsafe {
                CGContextSaveGState(ctx);
                CGContextTranslateCTM(ctx, px, py);
                CGContextScaleCTM(ctx, scale, scale);
                CGContextTranslateCTM(ctx, -half, -half);
            }
            stroke_path(
                ctx,
                &loop_shape,
                palette.accent,
                snapshot.ripple_opacity,
                CURSOR_MARKER_STROKE,
            );
            unsafe { CGContextRestoreGState(ctx) };
        }

        // 2) Hand-drawn wobbly Scribble pointer arrow with hard checker shadow,
        //    velocity-driven banking tilt, and `pressScale` anchored at the pointer tip.
        let arrow_rect = RectF::new(0.0, 0.0, CURSOR_ARROW_W, CURSOR_ARROW_H);
        let arrow_shape = cursor_arrow_path(arrow_rect, cursor_arrow_seed());
        let press = f64::from(snapshot.press_scale.max(0.001));
        unsafe {
            CGContextSaveGState(ctx);
            CGContextTranslateCTM(ctx, px, py);
            if snapshot.tilt_rad.abs() > 1.0e-4 {
                CGContextRotateCTM(ctx, f64::from(snapshot.tilt_rad));
            }
            CGContextScaleCTM(ctx, press, press);
        }
        // Shadow Canvas frame 22×27 offset (+3, +3).
        let arrow_clip = pointer_translated_path(
            &arrow_shape,
            CURSOR_ARROW_SHADOW_OFFSET,
            CURSOR_ARROW_SHADOW_OFFSET,
        );
        checker_fill(
            ctx,
            &arrow_clip,
            (
                f64::from(CURSOR_ARROW_SHADOW_OFFSET),
                f64::from(CURSOR_ARROW_SHADOW_OFFSET),
            ),
            (f64::from(CURSOR_ARROW_W), f64::from(CURSOR_ARROW_H)),
            palette.ink,
        );
        fill_path(ctx, &arrow_shape, palette.card, 1.0);
        stroke_path(ctx, &arrow_shape, palette.ink, 1.0, CURSOR_ARROW_STROKE);
        unsafe { CGContextRestoreGState(ctx) };

        // 3) Docked floating mini typing pill with live keystroke cadence + blinking vermilion caret.
        if let Some(typing) = &snapshot.typing {
            draw_typing_pill(ctx, px, py, typing, palette);
        }

        // 4) Compact Scribble badge (`Cue · Clicking…` / `Cue · Typing…` / `Cue · Working`)
        //    with the mini 20 pt Cue index-card mascot peeking beside the pill.
        let Some(text) = TextArt::new(
            &snapshot.badge_label,
            f64::from(BADGE_FONT_SIZE),
            palette.ink,
            1.0,
        ) else {
            return;
        };
        let layout = cursor_badge_layout(
            (px as f32, py as f32),
            (text.size.width as f32, text.size.height as f32),
        );
        let pill = layout.pill;
        // Hard checkerboard shadow: wobbly rounded rect (corner 9, wobble 0.6, seed pill) at (+2, +2).
        let shadow_rect = RectF::new(
            pill.x + BADGE_SHADOW_OFFSET,
            pill.y + BADGE_SHADOW_OFFSET,
            pill.width,
            pill.height,
        );
        let shadow_shape = rounded_rect_path(
            shadow_rect,
            BADGE_CORNER_RADIUS,
            SPOTLIGHT_WOBBLE, // CueCheckerShadow uses CueTheme.Metrics.cardWobble (0.6)
            cursor_pill_seed(),
            false,
        );
        checker_fill(
            ctx,
            &shadow_shape,
            (f64::from(shadow_rect.x), f64::from(shadow_rect.y)),
            (f64::from(shadow_rect.width), f64::from(shadow_rect.height)),
            palette.ink,
        );
        let pill_shape = rounded_rect_path(
            pill,
            BADGE_CORNER_RADIUS,
            BADGE_WOBBLE,
            cursor_pill_seed(),
            true,
        );
        fill_path(ctx, &pill_shape, palette.card, 1.0);
        stroke_path(ctx, &pill_shape, palette.ink, 1.0, BADGE_STROKE);
        // Accent dot + label text.
        fill_ellipse(
            ctx,
            CGRect::new(
                f64::from(layout.dot.x),
                f64::from(layout.dot.y),
                f64::from(layout.dot.width),
                f64::from(layout.dot.height),
            ),
            palette.accent,
            1.0,
        );
        text.draw(
            f64::from(layout.text_origin.0),
            f64::from(layout.text_origin.1),
        );
        // Mini Cue mascot peeking beside the pill (`.acting` while clicking, `.thinking` otherwise).
        draw_mini_cue_mark(
            ctx,
            layout.mark,
            snapshot.is_click_active,
            snapshot.clock,
            palette,
        );
    }

    fn pointer_translated_path(path: &ScribblePath, dx: f32, dy: f32) -> ScribblePath {
        let commands = path
            .commands
            .iter()
            .map(|cmd| match *cmd {
                PathCmd::Move(x, y) => PathCmd::Move(x + dx, y + dy),
                PathCmd::Line(x, y) => PathCmd::Line(x + dx, y + dy),
                PathCmd::Quad {
                    control: (cx, cy),
                    to: (x, y),
                } => PathCmd::Quad {
                    control: (cx + dx, cy + dy),
                    to: (x + dx, y + dy),
                },
                PathCmd::Close => PathCmd::Close,
            })
            .collect();
        ScribblePath { commands }
    }

    // ---- Mini 20 pt CueMark (Swift Cue mark geometry at s = 20) --------------------------

    fn track_sample(phase: f32, values: &[f32; 5], times: &[f32; 5], piecewise: bool) -> f32 {
        let mut segment = 3;
        for i in 0..4 {
            if phase < times[i + 1] {
                segment = i;
                break;
            }
        }
        let span = times[segment + 1] - times[segment];
        let u = if span > 0.0 {
            ((phase - times[segment]) / span).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let eased = if piecewise {
            match segment {
                0 => soft_start(u),
                1 => fast_start(u),
                2 => exit_curve(u),
                _ => soft_start(u),
            }
        } else {
            u
        };
        values[segment] + (values[segment + 1] - values[segment]) * eased
    }

    fn acting_motion(clock: f32) -> (f32, f32, f32, f32) {
        let phase = (clock / 0.95).rem_euclid(1.0);
        let times = [0.0_f32, 0.16, 0.42, 0.68, 1.0];
        let xs = [0.0_f32, -0.5, 2.2, 0.4, 0.0];
        let ys = [0.0_f32, 0.8, -3.2, 0.6, 0.0];
        let sx = [1.0_f32, 1.06, 0.95, 1.04, 1.0];
        let sy = [1.0_f32, 0.94, 1.06, 0.96, 1.0];
        (
            track_sample(phase, &xs, &times, true),
            track_sample(phase, &ys, &times, true),
            track_sample(phase, &sx, &times, false),
            track_sample(phase, &sy, &times, false),
        )
    }

    fn draw_mini_cue_mark(
        ctx: CGContextRef,
        mark: RectF,
        clicking: bool,
        clock: f32,
        palette: CursorPalette,
    ) {
        let s = f64::from(mark.width.max(1.0));
        let card_w = s * 0.62;
        let card_h = card_w * (6.0 / 5.0);
        let card_x = (s - card_w) * 0.5;
        let card_y = (s - card_h) * 0.5 + s * 0.03;
        let corner = (card_w * 0.14).max(2.2);
        let stroke = (card_w * 0.095).max(1.2);
        let rule_w = (card_w * 0.092).max(1.6);
        let rule_y = card_y + card_h * 0.21;

        let (tilt, hop_x, hop_y, scale_x, scale_y) = if clicking {
            // `.acting`: −7° base tilt + forward tap-hop + volume-preserving squash-and-stretch.
            let (dx, dy, sx, sy) = acting_motion(clock);
            (-7.0_f32.to_radians(), dx, dy, sx, sy)
        } else {
            // `.thinking`: −5° base tilt + gentle side-to-side sway + soft bob.
            let sway = (autoreverse_soft(clock, 1.6) * 2.0 - 1.0) * 0.045;
            let bob = -1.2 * autoreverse_soft(clock, 1.6);
            (-5.0_f32.to_radians() + sway, 0.0, bob, 1.0, 1.0)
        };

        let card_shape = plain_rounded_rect_path(
            RectF::new(card_x as f32, card_y as f32, card_w as f32, card_h as f32),
            corner as f32,
        );
        unsafe {
            CGContextSaveGState(ctx);
            CGContextTranslateCTM(
                ctx,
                f64::from(mark.x) + s * 0.5 + f64::from(hop_x),
                f64::from(mark.y) + s * 0.5 + f64::from(hop_y),
            );
            CGContextRotateCTM(ctx, f64::from(tilt));
            CGContextScaleCTM(ctx, f64::from(scale_x), f64::from(scale_y));
            CGContextTranslateCTM(ctx, -(s * 0.5), -(s * 0.5));

            // Card paper fill + ink outline.
            fill_path(ctx, &card_shape, palette.card, 1.0);
            // Edge-to-edge cursor-red top rule clipped inside the card.
            CGContextSaveGState(ctx);
            replay_path(ctx, &card_shape, 0.0, 0.0);
            CGContextClip(ctx);
            set_stroke(ctx, palette.accent, 1.0);
            CGContextSetLineWidth(ctx, rule_w);
            CGContextSetLineCap(ctx, 0);
            CGContextBeginPath(ctx);
            CGContextMoveToPoint(ctx, card_x - 2.0, rule_y);
            CGContextAddLineToPoint(ctx, card_x + card_w + 2.0, rule_y);
            CGContextStrokePath(ctx);
            CGContextRestoreGState(ctx);
            stroke_path(ctx, &card_shape, palette.ink, 1.0, stroke as f32);

            // Option-1 eyes: 196 × 252 vertical ovals with a single 96 × 96 paper highlight.
            let eye_w = card_w * 0.24;
            let eye_h = eye_w * (252.0 / 196.0);
            let eye_cy = card_y + card_h * 0.50;
            let left_x = card_x + card_w * 0.31;
            let right_x = card_x + card_w * 0.69;
            for cx in [left_x, right_x] {
                fill_ellipse(
                    ctx,
                    CGRect::new(cx - eye_w * 0.5, eye_cy - eye_h * 0.5, eye_w, eye_h),
                    palette.ink,
                    1.0,
                );
                let hi_d = eye_w * (96.0 / 196.0);
                let hi_cx = cx + eye_w * 0.10;
                let hi_cy = eye_cy - eye_h * 0.16;
                fill_ellipse(
                    ctx,
                    CGRect::new(hi_cx - hi_d * 0.5, hi_cy - hi_d * 0.5, hi_d, hi_d),
                    palette.card,
                    1.0,
                );
            }
            CGContextRestoreGState(ctx);
        }
    }
}

// ---------------------------------------------------------------------------
// Windows / Linux native stubs (no-ops; GPUI draws from `snapshot()`)
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "macos"))]
mod platform {
    use super::*;

    #[derive(Debug, Default)]
    pub(super) struct NativeState {
        // Opaque so `NativeState::default()` (and tests shared with macOS) never trips
        // clippy::default_constructed_unit_structs on Windows / Linux.
        _private: (),
    }

    pub(super) fn clock_is_native(_inner: &OverlayInner) -> bool {
        false
    }

    pub(super) fn refresh(_inner: &Arc<OverlayInner>) {}

    pub(super) fn shutdown(_state: &mut NativeState) {}
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected} ± {tolerance}, got {actual}"
        );
    }

    // ---- Palette / seeds ------------------------------------------------------------------

    #[test]
    fn palette_matches_cue_theme_swatches() {
        assert_eq!(CursorPalette::LIGHT.card, Rgb::new(0xFF, 0xFD, 0xF8));
        assert_eq!(CursorPalette::LIGHT.ink, Rgb::new(0x15, 0x15, 0x15));
        assert_eq!(CursorPalette::LIGHT.accent, Rgb::new(0xC9, 0x2A, 0x2A));

        assert_eq!(CursorPalette::DARK.card, Rgb::new(0x1D, 0x1D, 0x1B));
        assert_eq!(CursorPalette::DARK.ink, Rgb::new(0xF2, 0xF0, 0xE8));
        assert_eq!(CursorPalette::DARK.accent, Rgb::new(0xFF, 0x6B, 0x6B));

        assert_eq!(CursorPalette::resolve(false), CursorPalette::LIGHT);
        assert_eq!(CursorPalette::resolve(true), CursorPalette::DARK);
    }

    #[test]
    fn fnv_seeds_match_cue_theme_seed() {
        // FNV-1a 64-bit reference values.
        assert_eq!(fnv1a_seed(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_seed("a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(cursor_arrow_seed(), fnv1a_seed("cue.cursor.arrow"));
        assert_eq!(cursor_ring_seed(), fnv1a_seed("cue.cursor.ring"));
        assert_eq!(cursor_pill_seed(), fnv1a_seed("cue.cursor.pill"));
        assert_ne!(cursor_arrow_seed(), cursor_ring_seed());
        assert_ne!(cursor_ring_seed(), cursor_pill_seed());
        assert_eq!(spotlight_seed("Pay $49"), fnv1a_seed("preflight.Pay $49"));
        assert_ne!(spotlight_seed("A"), spotlight_seed("B"));
    }

    // ---- Scribble geometry ----------------------------------------------------------------

    #[test]
    fn noise_and_line_points_are_deterministic_and_bounded() {
        for step in 0..500 {
            let x = step as f32 * 0.037;
            let value = noise(x, cursor_arrow_seed());
            assert_eq!(value, noise(x, cursor_arrow_seed()));
            assert!(value.is_finite());
            assert!((-1.0..=1.0).contains(&value), "noise out of range: {value}");
        }
        assert_ne!(
            noise(1.23, cursor_arrow_seed()),
            noise(1.23, cursor_ring_seed())
        );

        // Degenerate zero-length edge returns [a, b].
        let zero = line_points((5.0, 5.0), (5.0, 5.0), 0.35, 7, 6.0);
        assert_eq!(zero, vec![(5.0, 5.0), (5.0, 5.0)]);

        // Horizontal 22 pt edge: endpoints are exact, wobble is perpendicular (vertical).
        let pts = line_points((0.0, 0.0), (22.0, 0.0), 0.35, cursor_arrow_seed(), 6.0);
        let segments = ((22.0_f32 / 6.0).ceil() as usize).max(2);
        assert_eq!(pts.len(), segments + 1);
        assert_close(pts[0].0, 0.0, 1.0e-5);
        assert_close(pts[0].1, 0.0, 1.0e-5);
        assert_close(pts[segments].0, 22.0, 1.0e-4);
        assert!(pts[segments].1.abs() < 1.0e-4);
        for (x, _) in &pts {
            assert!((0.0..=22.0).contains(x));
        }
        // Wobble tapers to ~0 near both endpoints but is non-zero in the middle.
        for (x, y) in &pts {
            if *x < 0.5 || *x > 21.5 {
                assert!(y.abs() < 0.02);
            }
        }
        assert!(pts[1..segments].iter().any(|(_, y)| y.abs() > 1.0e-4));
        let other = line_points((0.0, 0.0), (22.0, 0.0), 0.35, cursor_ring_seed(), 6.0);
        assert_ne!(pts, other);
    }

    #[test]
    fn arrow_path_matches_scribble_cursor_arrow_shape() {
        let cmds = cursor_arrow_path(RectF::new(0.0, 0.0, 22.0, 27.0), cursor_arrow_seed());
        assert!(cmds.commands.len() >= 20);
        assert!(matches!(cmds.commands[0], PathCmd::Move(_, _)));
        assert_eq!(*cmds.commands.last().unwrap(), PathCmd::Close);
        assert_eq!(
            cmds.commands
                .iter()
                .filter(|c| matches!(c, PathCmd::Move(_, _)))
                .count(),
            1
        );
        let bounds = cmds.bounds().expect("non-empty path");
        // Arrow spans the 22 × 27 frame, allowing for the small wobble margin.
        assert!(
            bounds.x >= -0.1 && bounds.x <= 1.0,
            "bounds.x = {}",
            bounds.x
        );
        assert!(
            bounds.y >= -0.1 && bounds.y <= 1.0,
            "bounds.y = {}",
            bounds.y
        );
        // Vertices reach 15.6/20 × 22 = 17.16 pt wide and 23.2/25 × 27 = 25.056 pt tall inside
        // the 22 × 27 frame (the Scribble arrow leaves breathing room on the right/bottom).
        let max_x = bounds.x + bounds.width;
        let max_y = bounds.y + bounds.height;
        assert!((16.8..=17.6).contains(&max_x), "max x = {max_x}");
        assert!((24.7..=25.5).contains(&max_y), "max y = {max_y}");

        // Deterministic for the same seed, different for another seed.
        assert_eq!(
            cmds,
            cursor_arrow_path(RectF::new(0.0, 0.0, 22.0, 27.0), cursor_arrow_seed())
        );
        assert_ne!(
            cmds,
            cursor_arrow_path(RectF::new(0.0, 0.0, 22.0, 27.0), cursor_ring_seed())
        );

        // An offset frame translates the whole path (used for the shadow clip).
        let shifted = cursor_arrow_path(RectF::new(3.0, 3.0, 22.0, 27.0), cursor_arrow_seed());
        assert_eq!(shifted.commands.len(), cmds.commands.len());
        if let (PathCmd::Move(x0, y0), PathCmd::Move(x1, y1)) =
            (cmds.commands[0], shifted.commands[0])
        {
            assert_close(x1 - x0, 3.0, 1.0e-5);
            assert_close(y1 - y0, 3.0, 1.0e-5);
        }
    }

    #[test]
    fn rounded_rect_and_ring_loop_match_scribble_pen() {
        let rect = RectF::new(20.0, 20.0, 90.0, 24.0);
        let pill = rounded_rect_path(rect, 9.0, 0.35, cursor_pill_seed(), true);
        // Starts at top-left + corner radius and ends closed.
        assert_eq!(pill.commands[0], PathCmd::Move(29.0, 20.0));
        assert_eq!(*pill.commands.last().unwrap(), PathCmd::Close);
        assert_eq!(
            pill.commands
                .iter()
                .filter(|c| matches!(c, PathCmd::Quad { .. }))
                .count(),
            4
        );
        assert_eq!(
            pill,
            rounded_rect_path(rect, 9.0, 0.35, cursor_pill_seed(), true)
        );
        // Anchored vs unanchored wobble differ (anchored spreads along the full edge).
        assert_ne!(
            rounded_rect_path(rect, 9.0, 0.6, cursor_pill_seed(), false),
            rounded_rect_path(rect, 9.0, 0.6, cursor_pill_seed(), true)
        );
        // Degenerate rects fall back to a closed rectangle.
        let tiny = rounded_rect_path(RectF::new(0.0, 0.0, 0.5, 10.0), 3.0, 0.6, 1, true);
        assert_eq!(tiny.commands.len(), 5);
        assert_eq!(tiny.commands[0], PathCmd::Move(0.0, 0.0));

        // Ring loop: 40 steps → 41 points, all within the 34 × 34 ripple frame.
        let loop_rect = RectF::new(3.0, 3.0, 28.0, 28.0);
        let ring = loop_path(loop_rect, 0.85, cursor_ring_seed());
        assert_eq!(ring.commands.len(), 41);
        assert!(matches!(ring.commands[0], PathCmd::Move(_, _)));
        for cmd in &ring.commands {
            if let PathCmd::Move(x, y) | PathCmd::Line(x, y) = *cmd {
                assert!((0.0..=34.0).contains(&x));
                assert!((0.0..=34.0).contains(&y));
            }
        }
        // Starts at -0.72π: upper-left of the loop.
        assert!(matches!(ring.commands[0], PathCmd::Move(x, y) if x < 17.0 && y < 17.0));
        assert_eq!(ring, loop_path(loop_rect, 0.85, cursor_ring_seed()));
    }

    // ---- Click frame math -----------------------------------------------------------------

    #[test]
    fn click_frame_matches_swift_fire_click_ripple() {
        let f0 = click_frame(0.0, false);
        assert_eq!(f0.ripple_scale, 0.25);
        assert_eq!(f0.ripple_opacity, 0.96);
        assert_eq!(f0.press_scale, 1.0);
        assert!(f0.is_click_active);

        // 40 ms: press halfway (raw 0.5) down the 80 ms fastStart dip (1.0 -> 0.84).
        let f40 = click_frame(0.04, false);
        assert_close(
            f40.press_scale,
            1.0 + (PRESS_SCALE - 1.0) * fast_start(0.5),
            1.0e-4,
        );
        // Ripple at raw 0.16 of the 250 ms cap curve.
        let eased = fast_start(0.04 / 0.25);
        assert_close(f40.ripple_scale, 0.25 + 1.07 * eased, 1.0e-4);
        assert_close(f40.ripple_opacity, 0.96 * (1.0 - eased), 1.0e-4);

        // 80 ms: press fully dipped to 0.84 and held; 120 ms still held.
        assert_close(click_frame(0.08, false).press_scale, PRESS_SCALE, 1.0e-5);
        assert_close(click_frame(0.12, false).press_scale, PRESS_SCALE, 1.0e-5);

        // 200 ms: halfway through the 120 ms release that starts at 140 ms.
        let f200 = click_frame(0.20, false);
        assert_close(
            f200.press_scale,
            PRESS_SCALE + (1.0 - PRESS_SCALE) * fast_start(0.06 / 0.12),
            1.0e-4,
        );

        // 250 ms: ripple finished (cap), press fully back at 260 ms, banner still active.
        let f250 = click_frame(0.25, false);
        assert_close(f250.ripple_scale, 1.32, 1.0e-5);
        assert_eq!(f250.ripple_opacity, 0.0);
        assert!(f250.is_click_active);
        assert_close(click_frame(0.26, false).press_scale, 1.0, 1.0e-6);

        // 499 ms: still clicking; 500 ms: banner over.
        assert!(click_frame(0.499, false).is_click_active);
        assert!(!click_frame(0.5, false).is_click_active);
        assert!(!click_frame(1.0, false).is_click_active);
        assert_close(click_frame(1.0, false).press_scale, 1.0, 1.0e-6);

        // Negative age behaves like 0; NaN is idle.
        assert_eq!(click_frame(-1.0, false), f0);
        assert_eq!(click_frame(f32::NAN, false), ClickFrame::IDLE);
    }

    #[test]
    fn click_frame_reduce_motion_uses_linear_100ms_fade_and_no_press_dip() {
        let mid = click_frame(0.05, true);
        assert_close(mid.ripple_scale, 0.25 + 1.07 * 0.5, 1.0e-5);
        assert_close(mid.ripple_opacity, 0.48, 1.0e-5);
        assert_eq!(mid.press_scale, 1.0);
        assert!(mid.is_click_active);

        for age in [0.0, 0.03, 0.08, 0.14, 0.2] {
            assert_eq!(click_frame(age, true).press_scale, 1.0);
        }

        let done = click_frame(0.10, true);
        assert_eq!(done.ripple_opacity, 0.0);
        assert_close(done.ripple_scale, 1.32, 1.0e-5);
        // The 500 ms banner still holds under Reduce Motion.
        assert!(click_frame(0.49, true).is_click_active);
        assert!(!click_frame(0.5, true).is_click_active);
    }

    // ---- Spotlight ------------------------------------------------------------------------

    #[test]
    fn spotlight_box_expands_target_and_enforces_minimums() {
        let expanded = spotlight_box_rect(RectF::new(100.0, 200.0, 50.0, 40.0));
        assert_eq!(expanded, RectF::new(94.0, 194.0, 62.0, 52.0));

        let tiny = spotlight_box_rect(RectF::new(10.0, 20.0, 8.0, 4.0));
        assert_eq!(tiny, RectF::new(4.0, 14.0, 36.0, 28.0));

        // Exactly at the minimums: 24 × 16 target + 12 = 36 × 28.
        let boundary = spotlight_box_rect(RectF::new(0.0, 0.0, 24.0, 16.0));
        assert_eq!(boundary, RectF::new(-6.0, -6.0, 36.0, 28.0));
    }

    #[test]
    fn spotlight_pulse_oscillates_with_soft_start_and_respects_reduce_motion() {
        assert_eq!(spotlight_pulse(0.0, false), 0.0);
        assert_close(spotlight_pulse(0.125, false), soft_start(0.5), 1.0e-5);
        assert_close(spotlight_pulse(0.0625, false), 0.453_376, 2.0e-4);
        assert_close(spotlight_pulse(0.25, false), 1.0, 1.0e-5);
        assert_close(spotlight_pulse(0.375, false), 1.0 - soft_start(0.5), 1.0e-5);
        assert_close(spotlight_pulse(0.5, false), 0.0, 1.0e-5);
        // Periodic at 0.5 s.
        assert_close(
            spotlight_pulse(0.625, false),
            spotlight_pulse(0.125, false),
            1.0e-5,
        );
        // Negative elapsed behaves like 0.
        assert_eq!(spotlight_pulse(-1.0, false), 0.0);

        for elapsed in [0.0, 0.125, 0.25, 0.375, 1.0] {
            assert_eq!(spotlight_pulse(elapsed, true), 0.0);
        }
        assert_eq!(spotlight_pulse(f32::NAN, false), 0.0);
    }

    #[test]
    fn badge_layout_matches_lockstep_cursor_offsets() {
        let layout = cursor_badge_layout((100.0, 200.0), (84.0, 14.0));
        // Pill starts at (+20, +20): padding(9+9) + dot(5.5) + spacing(5) + text width.
        assert_eq!(layout.pill.x, 120.0);
        assert_eq!(layout.pill.y, 220.0);
        assert_close(layout.pill.width, 9.0 + 5.5 + 5.0 + 84.0 + 9.0, 1.0e-5);
        assert_close(layout.pill.height, 4.0 + 14.0 + 4.0, 1.0e-5);
        // Dot is centered vertically at the pill's leading padding edge.
        assert_eq!(layout.dot.x, 129.0);
        assert_close(layout.dot.y, 220.0 + 11.0 - 2.75, 1.0e-5);
        assert_eq!((layout.dot.width, layout.dot.height), (5.5, 5.5));
        // Text sits after the dot + 5 pt spacing, 4 pt below the pill top.
        assert_close(layout.text_origin.0, 120.0 + 9.0 + 5.5 + 5.0, 1.0e-5);
        assert_close(layout.text_origin.1, 224.0, 1.0e-5);
        // Mini CueMark peeks beside the pill: 13 pt above, 6 pt in from the trailing edge.
        assert_eq!((layout.mark.width, layout.mark.height), (20.0, 20.0));
        assert_close(layout.mark.x, 120.0 + layout.pill.width - 26.0, 1.0e-5);
        assert_eq!(layout.mark.y, 220.0 - 13.0);
    }

    #[test]
    fn spotlight_pill_layout_matches_preflight_view() {
        let box_local = RectF::new(50.0, 120.0, 100.0, 44.0);
        let pill = spotlight_pill_rect(box_local, (60.0, 14.0));
        // Width: 10 + 6 + 6 + 60 + 10; height: 5 + 14 + 5.
        assert_close(pill.width, 92.0, 1.0e-5);
        assert_close(pill.height, 24.0, 1.0e-5);
        // Centered on box midX at y = box.minY - 20 = 100.
        assert_close(pill.x + pill.width * 0.5, 100.0, 1.0e-5);
        assert_close(pill.y + pill.height * 0.5, 100.0, 1.0e-5);

        // Near the top edge the pill center clamps to y = 34.
        let near_top = RectF::new(0.0, 10.0, 80.0, 30.0);
        let clamped = spotlight_pill_rect(near_top, (40.0, 14.0));
        assert_close(clamped.y + clamped.height * 0.5, 34.0, 1.0e-5);
    }

    // ---- PointerJourney -------------------------------------------------------------------

    #[test]
    fn pointer_journey_matches_swift() {
        // Duration: still / near → 0; linear between 90 ms and 240 ms; far targets cap at 240 ms.
        assert_eq!(
            pointer_journey_duration((0.0, 0.0), (100.0, 0.0), true),
            0.0
        );
        assert_eq!(pointer_journey_duration((0.0, 0.0), (3.0, 0.0), false), 0.0);
        assert_eq!(pointer_journey_duration((0.0, 0.0), (3.9, 0.0), false), 0.0);
        assert_close(
            pointer_journey_duration((0.0, 0.0), (100.0, 0.0), false),
            0.106,
            1.0e-5,
        );
        assert_close(
            pointer_journey_duration((0.0, 0.0), (500.0, 0.0), false),
            0.17,
            1.0e-5,
        );
        assert_eq!(
            pointer_journey_duration((0.0, 0.0), (5000.0, 0.0), false),
            POINTER_LONGEST_SECS
        );
        assert_eq!(pointer_journey_distance((1.0, 2.0), (4.0, 6.0)), 5.0);

        // Position: endpoints.
        let from = (0.0_f32, 0.0_f32);
        let to = (200.0_f32, 100.0_f32);
        assert_eq!(pointer_journey_at(from, to, 0.0), from);
        assert_eq!(pointer_journey_at(from, to, 1.0), to);
        assert_eq!(pointer_journey_at(from, to, 1.5), to);
        assert_eq!(pointer_journey_at(from, to, f32::NAN), from);

        // Midpoint follows cubic ease-out (t = 1 - 0.5^3 = 0.875) plus the hand-like bow.
        let t = 1.0 - 0.5_f32.powi(3);
        let dx = to.0 - from.0;
        let dy = to.1 - from.1;
        let distance = dx.hypot(dy);
        let bend = -((std::f32::consts::PI * t).sin()
            * (distance * POINTER_BEND_PER_POINT).min(POINTER_MAX_BEND));
        let expected = (
            from.0 + dx * t - dy / distance * bend,
            from.1 + dy * t + dx / distance * bend,
        );
        let mid = pointer_journey_at(from, to, 0.5);
        assert_close(mid.0, expected.0, 1.0e-2);
        assert_close(mid.1, expected.1, 1.0e-2);
        assert!(
            mid.0 > 150.0,
            "ease-out should cover most of the distance by half time"
        );

        // The bow's sign factor `(dx >= 0 ? -1 : 1)` multiplies `dx / distance`, so horizontal
        // moves bow to the same side (downward) in both directions — exactly like Swift's
        // `PointerJourney.at`. Targets closer than 1 pt snap to the target.
        let right = pointer_journey_at((0.0, 0.0), (100.0, 0.0), 0.5);
        let left = pointer_journey_at((100.0, 0.0), (0.0, 0.0), 0.5);
        assert!(right.1 < 0.0);
        assert!(left.1 < 0.0);
        assert_close(left.0, 12.5, 1.0e-2);
        assert_eq!(pointer_journey_at((0.0, 0.0), (0.4, 0.0), 0.5), (0.4, 0.0));
    }

    // ---- Local curve mirror ---------------------------------------------------------------

    #[test]
    fn local_curves_match_cue_motion_reference_values() {
        assert_eq!(fast_start(0.0), 0.0);
        assert_eq!(fast_start(1.0), 1.0);
        assert_close(fast_start(0.25), 0.784_004, 2.0e-4);
        assert_close(fast_start(0.5), 0.956_738, 2.0e-4);
        assert_close(exit_curve(0.25), 0.088_532, 2.0e-4);
        assert_close(exit_curve(0.5), 0.278_427, 2.0e-4);
        assert_close(soft_start(0.25), 0.453_376, 2.0e-4);
        assert_close(soft_start(0.5), 0.771_324, 2.0e-4);
        assert_eq!(soft_start(-1.0), 0.0);
        assert_eq!(soft_start(2.0), 1.0);
        assert_eq!(soft_start(f32::NAN), 0.0);
    }

    // ---- AiCursorOverlay state machine (model-only mode on all platforms) ----------------

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn overlay_handle_is_send_and_sync() {
        assert_send_sync::<AiCursorOverlay>();
    }

    #[test]
    fn overlay_hidden_by_default() {
        let overlay = AiCursorOverlay::new();
        let snap = overlay.snapshot();
        assert!(!snap.visible);
        assert_eq!(snap.point, None);
        assert_eq!(snap.activity, CursorActivity::Working);
        assert_eq!(snap.badge_label, LABEL_WORKING);
        assert_eq!(snap.click_tick, 0);
        assert!(!snap.is_click_active);
        assert_eq!(snap.ripple_opacity, 0.0);
        assert_eq!(snap.press_scale, 1.0);
        assert_eq!(snap.spotlight, None);
        assert!(!overlay.is_visible());
        assert!(!overlay.is_animating());
        let _ = AiCursorOverlay::default();
    }

    #[test]
    fn show_click_runs_500ms_click_banner_then_returns_to_working() {
        // Run with Reduce Motion so the ripple is a linear 100 ms fade with no press dip.
        let overlay = AiCursorOverlay::new();
        overlay.set_reduce_motion(true);
        overlay.show_click(120.0, 80.0, "");
        let snap = overlay.snapshot();
        assert!(snap.visible);
        assert_eq!(snap.point, Some((120.0, 80.0)));
        assert_eq!(snap.activity, CursorActivity::Clicking);
        assert_eq!(snap.badge_label, "Cue · Clicking…");
        assert_eq!(snap.badge_label, LABEL_CLICKING);
        assert_eq!(snap.click_tick, 1);
        assert!(snap.is_click_active);
        assert_eq!(snap.ripple_scale, 0.25);
        assert_eq!(snap.ripple_opacity, 0.96);
        assert_eq!(snap.press_scale, 1.0);
        assert!(overlay.is_visible());
        assert!(overlay.is_animating());
        assert!(snap.reduce_motion);

        // Mid-banner: ripple halfway through the 0.10 s linear fade.
        overlay.advance(0.05);
        let snap = overlay.snapshot();
        assert!(snap.is_click_active);
        assert_eq!(snap.badge_label, LABEL_CLICKING);
        assert_close(snap.ripple_scale, 0.25 + 1.07 * 0.5, 1.0e-4);
        assert_close(snap.ripple_opacity, 0.48, 1.0e-4);

        // Ripple finished at 100 ms, banner still active.
        overlay.advance(0.05);
        let snap = overlay.snapshot();
        assert_eq!(snap.ripple_opacity, 0.0);
        assert_close(snap.ripple_scale, 1.32, 1.0e-4);
        assert!(snap.is_click_active);

        // 0.4 s later (0.5 s total) the banner ends and the badge returns to `Cue · Working`.
        overlay.advance(0.40);
        let snap = overlay.snapshot();
        assert!(!snap.is_click_active);
        assert_eq!(snap.badge_label, LABEL_WORKING);
        assert_eq!(snap.activity, CursorActivity::Clicking);
        assert_eq!(snap.click_tick, 1);
        // Reduce Motion: no idle sway, so nothing is animating any more.
        assert!(!overlay.is_animating());
    }

    #[test]
    fn show_click_without_reduce_motion_animates_press_and_ripple() {
        let overlay = AiCursorOverlay::new();
        overlay.show_click(10.0, 20.0, "");
        assert!(overlay.is_animating());

        // 5 frames ≈ 83 ms: press at 0.84, ripple derived from the exact frame age.
        let frame = 1.0_f32 / 60.0;
        for _ in 0..5 {
            overlay.advance(frame);
        }
        let snap = overlay.snapshot();
        assert_close(snap.press_scale, PRESS_SCALE, 1.0e-4);
        let expected = click_frame(5.0 * frame, false);
        assert_close(snap.ripple_opacity, expected.ripple_opacity, 1.0e-4);
        assert_close(snap.ripple_scale, expected.ripple_scale, 1.0e-4);
        assert!(snap.is_click_active);

        // 30 more frames (≈ 0.58 s total): banner done, press back at 1.0, cursor still visible
        // and its mini mascot keeps the gentle `.thinking` sway alive (Swift CueMark loop).
        for _ in 0..30 {
            overlay.advance(frame);
        }
        let snap = overlay.snapshot();
        assert!(!snap.is_click_active);
        assert_eq!(snap.badge_label, LABEL_WORKING);
        assert_close(snap.press_scale, 1.0, 1.0e-5);
        assert_eq!(snap.ripple_opacity, 0.0);
        assert!(overlay.is_animating());
        assert_eq!(snap.point, Some((10.0, 20.0)));
        assert_close(snap.clock, 35.0 * frame, 1.0e-4);
    }

    #[test]
    fn repeated_clicks_increment_tick_and_restart_ripple() {
        let overlay = AiCursorOverlay::new();
        overlay.set_reduce_motion(true);
        overlay.show_click(1.0, 2.0, "");
        overlay.advance(0.2);
        overlay.show_click(5.0, 6.0, "");
        let snap = overlay.snapshot();
        assert_eq!(snap.click_tick, 2);
        assert_eq!(snap.point, Some((5.0, 6.0)));
        assert_eq!(snap.ripple_opacity, 0.96);
        assert_eq!(snap.ripple_scale, 0.25);
        assert!(snap.is_click_active);
        overlay.hide();
        assert!(!overlay.is_visible());
        assert_eq!(overlay.snapshot().click_tick, 2);
    }

    #[test]
    fn show_type_sets_typing_badge_and_clears_click_animation() {
        let overlay = AiCursorOverlay::new();
        overlay.show_click(1.0, 1.0, "");
        overlay.advance(0.05);
        overlay.show_type(42.0, 84.0, "");
        let snap = overlay.snapshot();
        assert!(snap.visible);
        assert_eq!(snap.point, Some((42.0, 84.0)));
        assert_eq!(snap.activity, CursorActivity::Typing);
        assert_eq!(snap.badge_label, "Cue · Typing…");
        assert_eq!(snap.badge_label, LABEL_TYPING);
        assert!(!snap.is_click_active);
        assert_eq!(snap.ripple_opacity, 0.0);
        assert_eq!(snap.press_scale, 1.0);
        assert_eq!(snap.click_tick, 1);

        // Typing keeps the mini mascot loop running until Reduce Motion is enabled.
        assert!(overlay.is_animating());
        overlay.set_reduce_motion(true);
        assert!(!overlay.is_animating());
        assert_eq!(overlay.snapshot().badge_label, LABEL_TYPING);
    }

    #[test]
    fn custom_labels_are_trimmed_and_blank_falls_back_to_defaults() {
        let overlay = AiCursorOverlay::new();
        overlay.set_reduce_motion(true);

        overlay.show_type(0.0, 0.0, "  Typing into Notes  ");
        assert_eq!(overlay.snapshot().badge_label, "Typing into Notes");
        overlay.show_type(0.0, 0.0, "   ");
        assert_eq!(overlay.snapshot().badge_label, LABEL_TYPING);

        overlay.show_click(0.0, 0.0, "Press Pay");
        assert_eq!(overlay.snapshot().badge_label, "Press Pay");
        overlay.advance(0.6);
        // Once the click banner is over the badge returns to `Cue · Working` (Swift behaviour).
        assert_eq!(overlay.snapshot().badge_label, LABEL_WORKING);

        overlay.show_click(0.0, 0.0, "");
        assert_eq!(overlay.snapshot().badge_label, LABEL_CLICKING);
        overlay.show_type(0.0, 0.0, "Cue · Working");
        assert_eq!(overlay.snapshot().badge_label, "Cue · Working");
    }

    #[test]
    fn show_spotlight_tracks_bounding_box_and_pulse() {
        let overlay = AiCursorOverlay::new();
        overlay.show_spotlight(RectF::new(200.0, 300.0, 120.0, 40.0));
        let snap = overlay.snapshot();
        assert!(snap.visible);
        assert_eq!(snap.point, None);
        assert_eq!(snap.activity, CursorActivity::Spotlight);
        let spot = snap.spotlight.expect("spotlight");
        assert_eq!(spot.target, RectF::new(200.0, 300.0, 120.0, 40.0));
        assert_eq!(spot.box_rect, RectF::new(194.0, 294.0, 132.0, 52.0));
        assert_eq!(spot.pulse, 0.0);
        assert_eq!(snap.spotlight_label, LABEL_SPOTLIGHT);
        assert!(overlay.is_animating());

        // 125 ms = halfway up the 0.25 s softStart pulse.
        overlay.advance(0.125);
        let snap = overlay.snapshot();
        assert_close(snap.spotlight.unwrap().pulse, soft_start(0.5), 1.0e-4);
        overlay.advance(0.125);
        let snap = overlay.snapshot();
        assert_close(snap.spotlight.unwrap().pulse, 1.0, 1.0e-4);

        // Custom summary label + tiny target clamped to the 36 × 28 minimum box.
        overlay.show_spotlight_with_label(RectF::new(0.0, 0.0, 10.0, 10.0), "Pay $49.00");
        let snap = overlay.snapshot();
        assert_eq!(snap.spotlight_label, "Pay $49.00");
        assert_eq!(
            snap.spotlight.unwrap().box_rect,
            RectF::new(-6.0, -6.0, 36.0, 28.0)
        );
        assert_eq!(snap.spotlight.unwrap().pulse, 0.0);

        // Reduce Motion freezes the pulse at 0 and stops the clock.
        overlay.set_reduce_motion(true);
        overlay.advance(0.3);
        assert_eq!(overlay.snapshot().spotlight.unwrap().pulse, 0.0);
        assert!(!overlay.is_animating());

        // Hide clears everything.
        overlay.show_type(10.0, 10.0, "");
        overlay.hide();
        let snap = overlay.snapshot();
        assert!(!snap.visible);
        assert_eq!(snap.spotlight, None);
        assert_eq!(snap.point, None);
        assert_eq!(snap.activity, CursorActivity::Working);
        assert_eq!(snap.badge_label, LABEL_WORKING);
        assert!(!overlay.is_animating());
    }

    #[test]
    fn advancing_is_robust_to_bad_dt_and_honors_visual_switches() {
        let overlay = AiCursorOverlay::new();
        overlay.show_type(3.0, 4.0, "");
        let before = overlay.snapshot().clock;
        overlay.advance(0.0);
        overlay.advance(-1.0);
        overlay.advance(f32::NAN);
        assert_eq!(overlay.snapshot().clock, before);
        overlay.advance(0.5);
        assert_close(overlay.snapshot().clock, before + 0.5, 1.0e-5);

        overlay.set_dark_mode(true);
        assert!(overlay.snapshot().dark);
        overlay.set_dark_mode(false);
        assert!(!overlay.snapshot().dark);

        overlay.set_reduce_motion(true);
        assert!(overlay.snapshot().reduce_motion);
        assert!(!overlay.is_animating());
        overlay.refresh();
    }

    #[test]
    fn overlay_can_be_shared_across_threads() {
        let overlay = AiCursorOverlay::new();
        let handle = overlay.clone();
        let join = std::thread::spawn(move || {
            handle.set_reduce_motion(true);
            handle.show_click(7.0, 8.0, "");
            handle.advance(0.6);
            handle.snapshot()
        });
        let snap = join.join().unwrap();
        assert_eq!(snap.point, Some((7.0, 8.0)));
        assert_eq!(snap.click_tick, 1);
        assert_eq!(snap.badge_label, LABEL_WORKING);
        overlay.hide();
        assert!(!overlay.is_visible());
    }

    #[test]
    fn poisoned_model_mutex_recovers_for_all_operations() {
        let overlay = AiCursorOverlay::new();
        let handle = overlay.clone();
        let join = std::thread::spawn(move || {
            let _guard = handle.inner.model.lock().unwrap();
            panic!("intentional poison for recovery test");
        });
        assert!(
            join.join().is_err(),
            "worker should panic while holding the model lock"
        );

        // Every public operation keeps working after the mutex was poisoned.
        overlay.set_reduce_motion(true);
        overlay.show_click(12.0, 34.0, "");
        let snap = overlay.snapshot();
        assert!(snap.visible);
        assert!(snap.reduce_motion);
        assert_eq!(snap.point, Some((12.0, 34.0)));
        assert_eq!(snap.click_tick, 1);
        assert!(overlay.is_visible());
        assert!(overlay.is_animating());

        overlay.advance(0.6);
        assert_eq!(overlay.snapshot().badge_label, LABEL_WORKING);
        overlay.show_type(1.0, 2.0, "Typing");
        assert_eq!(overlay.snapshot().badge_label, "Typing");
        overlay.show_spotlight(RectF::new(0.0, 0.0, 40.0, 20.0));
        assert!(overlay.snapshot().spotlight.is_some());
        overlay.set_dark_mode(true);
        assert!(overlay.snapshot().dark);
        overlay.hide();
        assert!(!overlay.is_visible());
        assert!(!overlay.is_animating());
        assert_eq!(overlay.snapshot().point, None);
    }

    #[test]
    fn spotlight_phase_wraps_while_preserving_pulse_shape() {
        let overlay = AiCursorOverlay::new();
        overlay.show_spotlight(RectF::new(100.0, 100.0, 80.0, 30.0));
        overlay.advance(0.125);
        let half_up = overlay.snapshot().spotlight.unwrap().pulse;
        assert_close(half_up, soft_start(0.5), 1.0e-4);

        // Half a second later the wrapped phase is at the exact same point in the cycle.
        overlay.advance(0.5);
        let wrapped = overlay.snapshot().spotlight.unwrap().pulse;
        assert_close(wrapped, half_up, 1.0e-4);

        // Long-lived spotlights keep the pulse finite and within [0, 1].
        for _ in 0..250 {
            overlay.advance(0.37);
        }
        let pulse = overlay.snapshot().spotlight.unwrap().pulse;
        assert!(pulse.is_finite() && (0.0..=1.0).contains(&pulse));
    }

    #[test]
    fn native_state_is_headless_safe_and_reports_no_native_clock() {
        let overlay = AiCursorOverlay::new();
        assert!(!overlay.native_clock_active());
        let mut state = platform::NativeState::default();
        // Shutdown must be idempotent and safe without an NSApplication.
        platform::shutdown(&mut state);
        platform::shutdown(&mut state);
        assert!(!overlay.native_clock_active());
    }

    // ---- a32 spring glide, velocity tilt, ink trail & all 10 computer actions ------------

    #[test]
    fn spring_glide_follows_curved_arc_with_velocity_tilt_and_fading_trail() {
        let overlay = AiCursorOverlay::new();
        // Anchor initial cursor position.
        overlay.move_to(100.0, 200.0);
        assert_eq!(overlay.snapshot().render_point, Some((100.0, 200.0)));

        // Glide horizontally to (520, 200): should bow vertically off y=200, bank positively,
        // and leave a bounded fading vermilion ink trail that clears on arrival.
        overlay.move_to(520.0, 200.0);
        assert_eq!(overlay.snapshot().point, Some((520.0, 200.0)));

        let mut saw_curve_bow = false;
        let mut saw_positive_tilt = false;
        let mut max_trail_len = 0usize;
        let dt = 1.0_f32 / 60.0;
        for _ in 0..45 {
            let snap = overlay.advance(dt);
            if let Some((rx, ry)) = snap.render_point
                && rx > 130.0
                && rx < 490.0
                && (ry - 200.0).abs() > 1.5
            {
                saw_curve_bow = true;
            }
            if snap.tilt_rad > 0.01 {
                saw_positive_tilt = true;
            }
            assert!(
                snap.tilt_rad.abs() <= SPRING_TILT_MAX_RAD + 1.0e-4,
                "tilt exceeded max: {}",
                snap.tilt_rad
            );
            assert!(snap.trail.len() <= TRAIL_MAX_SAMPLES);
            max_trail_len = max_trail_len.max(snap.trail.len());
        }
        assert!(saw_curve_bow, "glide must bow along a subtle natural arc");
        assert!(saw_positive_tilt, "rightward glide must bank positively");
        assert!(max_trail_len >= 2, "glide must produce a fading ink trail");

        // Advance another 0.5 s: cursor settles at target, tilt returns to 0, trail dissipates.
        for _ in 0..30 {
            overlay.advance(dt);
        }
        let settled = overlay.snapshot();
        let (sx, sy) = settled.render_point.unwrap();
        assert_close(sx, 520.0, 1.0);
        assert_close(sy, 200.0, 1.0);
        assert_close(settled.tilt_rad, 0.0, 0.01);
        assert!(
            settled.trail.is_empty(),
            "ink trail must dissipate on arrival"
        );

        // Gliding leftward should produce negative banking tilt.
        overlay.move_to(80.0, 200.0);
        let mut saw_negative_tilt = false;
        for _ in 0..20 {
            if overlay.advance(dt).tilt_rad < -0.01 {
                saw_negative_tilt = true;
            }
        }
        assert!(saw_negative_tilt, "leftward glide must bank negatively");
    }

    #[test]
    fn action_1_and_2_click_and_double_click_emit_double_ripples_and_brackets() {
        let overlay = AiCursorOverlay::new();
        overlay.show_click(200.0, 150.0, "");
        let s0 = overlay.snapshot();
        assert_eq!(s0.activity, CursorActivity::Clicking);
        assert_eq!(s0.ripples.len(), 1, "primary ripple starts immediately");
        assert_eq!(s0.brackets.len(), 1, "micro target-lock bracket flashes");

        // After 60 ms the second staggered ripple activates and press dips toward 0.84x.
        let s60 = overlay.advance(0.06);
        assert_eq!(s60.ripples.len(), 2, "double vermilion ink ripple active");
        assert!(
            s60.press_scale < 0.90,
            "press scale should dip toward 0.84x"
        );

        // Action 2: double click emits twin staggered concentric ripples and double bounce.
        overlay.show_double_click(260.0, 180.0, "");
        assert_eq!(overlay.snapshot().activity, CursorActivity::DoubleClicking);
        assert_eq!(overlay.snapshot().badge_label, LABEL_DOUBLE_CLICKING);
        let d140 = overlay.advance(0.14);
        assert!(
            d140.ripples.len() >= 2,
            "double click should have staggered concentric ripples"
        );
        assert!(
            !d140.brackets.is_empty(),
            "double click should flash micro brackets"
        );
    }

    #[test]
    fn action_3_right_click_emits_radial_menu_dot_burst() {
        let overlay = AiCursorOverlay::new();
        overlay.show_right_click(320.0, 210.0, "");
        let snap = overlay.snapshot();
        assert_eq!(snap.activity, CursorActivity::RightClicking);
        assert_eq!(snap.badge_label, LABEL_RIGHT_CLICKING);
        let burst = snap.radial_burst.expect("radial burst");
        assert_eq!((burst.x, burst.y), (320.0, 210.0));
        assert_close(burst.opacity, 1.0, 1.0e-4);

        let mid = overlay.advance(0.20);
        let mid_burst = mid.radial_burst.expect("radial burst mid");
        assert!(mid_burst.progress > 0.4);
        assert!(mid_burst.opacity < 0.7);

        let done = overlay.advance(0.30);
        assert!(done.radial_burst.is_none());
    }

    #[test]
    fn action_4_move_shows_hover_halo_and_fades_cleanly() {
        let overlay = AiCursorOverlay::new();
        overlay.show_move(400.0, 240.0, "");
        let snap = overlay.snapshot();
        assert_eq!(snap.activity, CursorActivity::Moving);
        assert_eq!(snap.badge_label, LABEL_MOVING);
        assert!(snap.hover_halo.is_some());

        let mid = overlay.advance(0.25);
        assert!(mid.hover_halo.unwrap().opacity > 0.3);

        let done = overlay.advance(0.80);
        assert!(done.hover_halo.is_none());
    }

    #[test]
    fn action_5_type_text_advances_keystroke_cadence_and_blinks_caret() {
        let overlay = AiCursorOverlay::new();
        overlay.show_type_text(180.0, 120.0, "Ship spring cursor");
        let s0 = overlay.snapshot();
        assert_eq!(s0.activity, CursorActivity::Typing);
        assert_eq!(s0.badge_label, LABEL_TYPING);
        let t0 = s0.typing.expect("typing pill");
        assert_eq!(t0.visible_text, "S");
        assert_eq!(t0.full_text, "Ship spring cursor");
        assert!(t0.caret_visible);

        // Advance ~0.25 s: several characters revealed with keystroke cadence.
        let s250 = overlay.advance(0.25);
        let t250 = s250.typing.expect("typing pill mid");
        assert!(t250.visible_text.len() > 1);
        assert!(t250.full_text.starts_with(&t250.visible_text));

        // Caret toggles off in the second half of its 0.85 s blink cycle.
        let s500 = overlay.advance(0.25);
        assert!(!s500.typing.unwrap().caret_visible);
    }

    #[test]
    fn action_6_key_combo_parses_chords_and_animates_keycap_press() {
        assert_eq!(parse_keycap_tokens("cmd+k"), vec!["⌘", "K"]);
        assert_eq!(parse_keycap_tokens("⌘C"), vec!["⌘", "C"]);
        assert_eq!(parse_keycap_tokens("Return"), vec!["Return"]);
        assert_eq!(parse_keycap_tokens("ctrl+shift+p"), vec!["⌃", "⇧", "P"]);

        let overlay = AiCursorOverlay::new();
        overlay.show_key_combo(240.0, 160.0, "cmd+k");
        let s0 = overlay.snapshot();
        assert_eq!(s0.activity, CursorActivity::KeyCombo);
        assert_eq!(s0.badge_label, "Cue · ⌘+K");
        let kc0 = s0.keycap.expect("keycap");
        assert_eq!(kc0.keys, vec!["⌘", "K"]);

        let s60 = overlay.advance(0.06);
        assert!(
            s60.keycap.unwrap().press_depth > 1.0,
            "keycap should depress on hit"
        );

        let done = overlay.advance(1.20);
        assert!(done.keycap.is_none());
    }

    #[test]
    fn action_7_scroll_tracks_direction_and_fades_out() {
        let overlay = AiCursorOverlay::new();
        overlay.show_scroll(300.0, 300.0, 0.0, 120.0);
        assert_eq!(overlay.snapshot().activity, CursorActivity::Scrolling);
        assert_eq!(overlay.snapshot().badge_label, LABEL_SCROLL_DOWN);
        assert!(overlay.snapshot().scroll.is_some());

        overlay.show_scroll(300.0, 300.0, 0.0, -80.0);
        assert_eq!(overlay.snapshot().badge_label, LABEL_SCROLL_UP);

        overlay.show_scroll(300.0, 300.0, -40.0, 0.0);
        assert_eq!(overlay.snapshot().badge_label, LABEL_SCROLL_LEFT);

        overlay.show_scroll(300.0, 300.0, 40.0, 0.0);
        assert_eq!(overlay.snapshot().badge_label, LABEL_SCROLL_RIGHT);

        let done = overlay.advance(0.95);
        assert!(done.scroll.is_none());
    }

    #[test]
    fn action_8_drag_pinches_tethers_and_pops_on_release() {
        let overlay = AiCursorOverlay::new();
        overlay.show_drag(100.0, 100.0, 420.0, 260.0);
        let s0 = overlay.snapshot();
        assert_eq!(s0.activity, CursorActivity::Dragging);
        assert_eq!(s0.badge_label, LABEL_DRAGGING);
        assert_close(s0.press_scale, 0.90, 1.0e-4);
        let d0 = s0.drag.expect("drag");
        assert!(d0.active);
        assert_eq!(d0.from, (100.0, 100.0));
        assert_eq!(d0.to, (420.0, 260.0));

        // Advance until arrival triggers release settle pop + Dropped label.
        let dt = 1.0_f32 / 60.0;
        let mut saw_release = false;
        for _ in 0..60 {
            let s = overlay.advance(dt);
            if s.drag.is_some_and(|d| !d.active) {
                saw_release = true;
                assert_eq!(s.badge_label, LABEL_DROPPED);
                break;
            }
        }
        assert!(
            saw_release,
            "drag must transition to release pop on arrival"
        );
    }

    #[test]
    fn action_9_open_app_and_open_url_emit_radiant_launch_card() {
        let overlay = AiCursorOverlay::new();
        overlay.show_open_app("Calculator");
        let app = overlay.snapshot();
        assert!(app.visible);
        assert_eq!(app.activity, CursorActivity::Launching);
        assert_eq!(app.badge_label, "Cue · Calculator");
        let l_app = app.launch.expect("launch app");
        assert_eq!(l_app.kind, LaunchKind::App);
        assert_eq!(l_app.label, "Calculator");

        overlay.show_open_url("github.com");
        let url = overlay.snapshot();
        let l_url = url.launch.expect("launch url");
        assert_eq!(l_url.kind, LaunchKind::Url);
        assert_eq!(l_url.label, "github.com");

        let done = overlay.advance(1.25);
        assert!(done.launch.is_none());
    }

    #[test]
    fn reduce_motion_disables_spring_arc_tilt_trail_and_press_dip_across_actions() {
        let overlay = AiCursorOverlay::new();
        overlay.set_reduce_motion(true);
        overlay.move_to(100.0, 100.0);
        overlay.move_to(500.0, 300.0);
        let moved = overlay.snapshot();
        assert_eq!(moved.render_point, Some((500.0, 300.0)));
        assert_eq!(moved.tilt_rad, 0.0);
        assert!(moved.trail.is_empty());

        overlay.show_type_text(200.0, 200.0, "Instant preview");
        let typed = overlay.snapshot().typing.unwrap();
        assert_eq!(typed.visible_text, "Instant preview");
        assert_eq!(typed.keystroke_bounce, 0.0);
        assert!(
            !overlay.is_animating(),
            "reduce motion typing needs no idle timer"
        );

        overlay.show_double_click(220.0, 220.0, "");
        assert_eq!(overlay.snapshot().press_scale, 1.0);
    }

    #[test]
    fn dark_and_light_polarity_and_zero_em_dashes_in_labels() {
        let light = CursorPalette::resolve(false);
        let dark = CursorPalette::resolve(true);
        assert_ne!(light.card, dark.card);
        assert_ne!(light.ink, dark.ink);
        assert_ne!(light.accent, dark.accent);
        assert_ne!(light.card_muted(), dark.card_muted());
        assert_ne!(light.keycap_lip(), dark.keycap_lip());

        for label in [
            LABEL_WORKING,
            LABEL_CLICKING,
            LABEL_DOUBLE_CLICKING,
            LABEL_RIGHT_CLICKING,
            LABEL_MOVING,
            LABEL_TYPING,
            LABEL_KEY_COMBO,
            LABEL_SCROLL_DOWN,
            LABEL_SCROLL_UP,
            LABEL_SCROLL_LEFT,
            LABEL_SCROLL_RIGHT,
            LABEL_DRAGGING,
            LABEL_DROPPED,
            LABEL_LAUNCHING,
            LABEL_SPOTLIGHT,
        ] {
            assert!(
                !label.contains('—'),
                "cursor UI label must never contain em dashes: {label}"
            );
        }
    }
}
