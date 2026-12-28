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

#[cfg(target_os = "macos")]
use std::sync::Weak;
use std::sync::{Arc, Mutex};

use crate::geometry::RectF;

// ---------------------------------------------------------------------------
// Labels & layout constants (Swift lockstep cursor view / CueTheme.Metrics)
// ---------------------------------------------------------------------------

/// Badge label while the cursor is idle / moving (`isClickActive == false`).
pub const LABEL_WORKING: &str = "Cue · Working";
/// Badge label during the 500 ms click banner (`isClickActive == true`).
pub const LABEL_CLICKING: &str = "Cue · Clicking…";
/// Badge label while Cue is typing on the user's behalf.
pub const LABEL_TYPING: &str = "Cue · Typing…";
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
/// Arrow scale during the press dip (`pressScale = 0.90`).
pub const PRESS_SCALE: f32 = 0.90;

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
// Overlay state model
// ---------------------------------------------------------------------------

/// What the Lockstep cursor is doing right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CursorActivity {
    /// Visible and moving to / waiting at a target (`Cue · Working`).
    Working,
    /// Performing a click: ripple + press dip + `Cue · Clicking…` for 500 ms.
    Clicking,
    /// Typing text on the user's behalf (`Cue · Typing…`).
    Typing,
    /// Pre-Flight spotlight target awaiting confirmation.
    Spotlight,
}

impl CursorActivity {
    /// Default badge text when the caller supplied no custom label.
    pub const fn default_label(self) -> &'static str {
        match self {
            Self::Working | Self::Spotlight => LABEL_WORKING,
            Self::Clicking => LABEL_CLICKING,
            Self::Typing => LABEL_TYPING,
        }
    }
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
    /// Pointer tip in global top-left coordinates (`agentCursorPoint`).
    pub point: Option<(f32, f32)>,
    /// Current activity (`Working`, `Clicking`, `Typing`, `Spotlight`).
    pub activity: CursorActivity,
    /// Resolved badge label (`Cue · Clicking…` while the click banner is active, else
    /// `Cue · Working`, `Cue · Typing…`, or the caller's custom label).
    pub badge_label: String,
    /// Monotonic click counter (`agentCursorClickTick`).
    pub click_tick: u64,
    /// `isClickActive` — true for 500 ms after a click.
    pub is_click_active: bool,
    /// Ripple ring scale (`0.25 → 1.32`).
    pub ripple_scale: f32,
    /// Ripple ring opacity (`0.96 → 0.0`).
    pub ripple_opacity: f32,
    /// Arrow press scale (`1.0 → 0.90 → 1.0`).
    pub press_scale: f32,
    /// Active spotlight, if any.
    pub spotlight: Option<SpotlightSnapshot>,
    /// Spotlight summary pill text.
    pub spotlight_label: String,
    /// Overlay clock in seconds (drives the mini CueMark sway / acting loop).
    pub clock: f32,
    /// `true` for the dark Scribble palette.
    pub dark: bool,
    /// `true` to use the Reduce Motion fades (no bounce / press / pulse).
    pub reduce_motion: bool,
}

#[derive(Debug, Clone)]
struct Model {
    visible: bool,
    point: Option<(f32, f32)>,
    activity: CursorActivity,
    custom_label: Option<String>,
    click_tick: u64,
    click_age: Option<f32>,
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
            activity: CursorActivity::Working,
            custom_label: None,
            click_tick: 0,
            click_age: None,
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

impl Model {
    fn show_click(&mut self, x: f32, y: f32, label: &str) {
        self.visible = true;
        self.point = Some((x, y));
        self.activity = CursorActivity::Clicking;
        self.custom_label = normalize_label(label);
        self.click_tick = self.click_tick.wrapping_add(1);
        self.click_age = Some(0.0);
    }

    fn show_type(&mut self, x: f32, y: f32, label: &str) {
        self.visible = true;
        self.point = Some((x, y));
        self.activity = CursorActivity::Typing;
        self.custom_label = normalize_label(label);
        self.click_age = None;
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
        self.activity = CursorActivity::Working;
        self.custom_label = None;
        self.click_age = None;
        self.spotlight_target = None;
        self.spotlight_custom_label = None;
        self.spotlight_age = 0.0;
    }

    fn advance_clock(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.clock += dt;
        if let Some(age) = self.click_age {
            let next = age + dt;
            self.click_age = if next >= CLICK_ACTIVE_DURATION {
                None
            } else {
                Some(next)
            };
        }
        if self.spotlight_target.is_some() {
            // The spotlight pulse is periodic over `2 × half cycle`; wrapping keeps full f32
            // precision during a long-lived Pre-Flight prompt instead of drifting as age grows.
            const PULSE_PERIOD: f32 = SPOTLIGHT_PULSE_HALF_CYCLE * 2.0;
            self.spotlight_age = (self.spotlight_age + dt).rem_euclid(PULSE_PERIOD);
        }
    }

    /// Whether the 60 fps clock must keep ticking: an active click animation, a pulsing
    /// spotlight, or the endlessly swaying mini CueMark beside a visible pointer (Swift
    /// `CueMarkView` runs its `.thinking` / `.acting` loops whenever the cursor is on screen).
    fn is_animating(&self) -> bool {
        if self.click_age.is_some() {
            return true;
        }
        if self.reduce_motion {
            return false;
        }
        self.spotlight_target.is_some() || self.point.is_some()
    }

    fn snapshot(&self) -> CursorOverlaySnapshot {
        let frame = match self.click_age {
            Some(age) => click_frame(age, self.reduce_motion),
            None => ClickFrame::IDLE,
        };
        let badge_label = match self.activity {
            CursorActivity::Clicking if frame.is_click_active => self
                .custom_label
                .clone()
                .unwrap_or_else(|| LABEL_CLICKING.to_string()),
            CursorActivity::Clicking => LABEL_WORKING.to_string(),
            CursorActivity::Typing => self
                .custom_label
                .clone()
                .unwrap_or_else(|| LABEL_TYPING.to_string()),
            CursorActivity::Working | CursorActivity::Spotlight => self
                .custom_label
                .clone()
                .unwrap_or_else(|| LABEL_WORKING.to_string()),
        };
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
            activity: self.activity,
            badge_label,
            click_tick: self.click_tick,
            is_click_active: frame.is_click_active,
            ripple_scale: frame.ripple_scale,
            ripple_opacity: frame.ripple_opacity,
            press_scale: frame.press_scale,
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
/// are safe to call from any thread.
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

    /// Shows the Lockstep pointer at global top-left `(x, y)` and fires the cursor-red click
    /// ripple, press dip and 500 ms `Cue · Clicking…` banner. A non-empty `label` replaces the
    /// badge text while the click banner is active (blank → `Cue · Clicking…`).
    pub fn show_click(&self, x: f32, y: f32, label: impl Into<String>) {
        let label = label.into();
        self.inner.lock_model().show_click(x, y, &label);
        platform::refresh(&self.inner);
    }

    /// Shows the Lockstep pointer at global top-left `(x, y)` in typing mode with the
    /// `Cue · Typing…` badge (or a custom non-empty `label`).
    pub fn show_type(&self, x: f32, y: f32, label: impl Into<String>) {
        let label = label.into();
        self.inner.lock_model().show_type(x, y, &label);
        platform::refresh(&self.inner);
    }

    /// Shows the pulsing cursor-red Pre-Flight spotlight box around a confirmation target rect
    /// (global top-left logical coordinates) with the default `Confirm` pill label.
    pub fn show_spotlight(&self, rect: RectF) {
        self.show_spotlight_with_label(rect, LABEL_SPOTLIGHT);
    }

    /// Same as [`show_spotlight`](Self::show_spotlight) with a custom summary pill label (the
    /// Swift `PreFlightSpotlightBoxView(localRect:summary:)` summary).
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

    /// Enables the Reduce Motion behaviour: 100 ms linear ripple, no press dip, no spotlight
    /// pulse and no mini-mascot sway (the overlay stops animating as soon as the click banner ends).
    pub fn set_reduce_motion(&self, reduce_motion: bool) {
        self.inner.lock_model().reduce_motion = reduce_motion;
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
        // Swift layer order: Pre-Flight spotlight (1.75) underneath the cursor (2.0).
        if let Some(spotlight) = &snapshot.spotlight {
            let local_box = RectF::new(
                spotlight.box_rect.x - screen.origin.x as f32,
                spotlight.box_rect.y - screen.origin.y as f32,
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
                    CursorPalette::resolve(snapshot.dark),
                );
            }
        }
        if let Some((px, py)) = snapshot.point {
            let x = f64::from(px) - screen.origin.x;
            let y = f64::from(py) - screen.origin.y;
            if x >= 0.0 && x < screen.size.width && y >= 0.0 && y < screen.size.height {
                draw_cursor(ctx, x, y, snapshot, CursorPalette::resolve(snapshot.dark));
            }
        }
        unsafe { objc_autoreleasePoolPop(pool) };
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
        // Wobbly cursor-red outline, scaled about the box center.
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
        stroke_path(
            ctx,
            &frame_shape,
            palette.accent,
            stroke_alpha,
            CURSOR_MARKER_STROKE,
        );
        unsafe { CGContextRestoreGState(ctx) };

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
        // 1) Cursor-red hand-drawn click ring centered on the pointer tip.
        if snapshot.ripple_opacity > 0.001 {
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

        // 2) Hand-drawn wobbly Scribble pointer arrow with a hard checker offset shadow,
        //    scaled by `pressScale` anchored at the pointer tip.
        let arrow_rect = RectF::new(0.0, 0.0, CURSOR_ARROW_W, CURSOR_ARROW_H);
        let arrow_shape = cursor_arrow_path(arrow_rect, cursor_arrow_seed());
        let press = f64::from(snapshot.press_scale.max(0.001));
        unsafe {
            CGContextSaveGState(ctx);
            CGContextTranslateCTM(ctx, px, py);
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

        // 3) Compact Scribble badge (`Cue · Clicking…` / `Cue · Typing…` / `Cue · Working`)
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

        // 40 ms: press halfway (raw 0.5) down the 80 ms fastStart dip.
        let f40 = click_frame(0.04, false);
        assert_close(f40.press_scale, 1.0 - 0.10 * fast_start(0.5), 1.0e-4);
        // Ripple at raw 0.16 of the 250 ms cap curve.
        let eased = fast_start(0.04 / 0.25);
        assert_close(f40.ripple_scale, 0.25 + 1.07 * eased, 1.0e-4);
        assert_close(f40.ripple_opacity, 0.96 * (1.0 - eased), 1.0e-4);

        // 80 ms: press fully dipped and held; 120 ms still held.
        assert_close(click_frame(0.08, false).press_scale, 0.90, 1.0e-5);
        assert_close(click_frame(0.12, false).press_scale, 0.90, 1.0e-5);

        // 200 ms: halfway through the 120 ms release that starts at 140 ms.
        let f200 = click_frame(0.20, false);
        assert_close(
            f200.press_scale,
            0.90 + 0.10 * fast_start(0.06 / 0.12),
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

        // 5 frames ≈ 83 ms: press at 0.90, ripple derived from the exact frame age.
        let frame = 1.0_f32 / 60.0;
        for _ in 0..5 {
            overlay.advance(frame);
        }
        let snap = overlay.snapshot();
        assert_close(snap.press_scale, 0.90, 1.0e-4);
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
}
