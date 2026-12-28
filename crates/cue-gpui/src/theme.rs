//! Aere Cue "Scribble" design token system for GPUI — ported 1:1 from the canonical
//! Swift app (`CueTheme.swift`).
//!
//! # Canonical `CueTheme.Swatches` (exact sRGB hex pairs)
//!
//! | Swatch          | Warm Paper (light) | Chalk on Slate (dark) |
//! |-----------------|--------------------|-----------------------|
//! | `paper`         | `#F7F5EF`          | `#141413`             |
//! | `card`          | `#FFFDF8`          | `#1D1D1B`             |
//! | `ink`           | `#151515`          | `#F2F0E8`             |
//! | `inkSecondary`  | `#5B5953`          | `#A8A59C`             |
//! | `inkFaint`      | `#BDB9AF`          | `#4D4B46`             |
//! | `accent`        | `#C92A2A`          | `#FF6B6B`             |
//! | `warningText`   | `#A35400`          | `#FFA94D`             |
//! | `dots`          | `#D9D5CB`          | `#2E2D2A`             |
//! | `onInk`         | `#F7F5EF`          | `#141413`             |
//!
//! Scribble rules: black marker ink on warm dot-grid paper, hard 50% checkerboard
//! offset shadows (zero blur), and ONE red accent used like a text cursor.
//! No gradients, no blurred shadows.

use cue_core::{CuePose, ThemeMode};
use gpui::{BoxShadow, Hsla, Pixels, point, px, rgb, rgba};

/// Typography scale and spacing tokens for the Scribble UI.
pub struct ScribbleType;

#[allow(dead_code)] // Complete Scribble type/radius scale offered to all GPUI view modules.
impl ScribbleType {
    pub const DISPLAY: Pixels = px(22.0);
    pub const TITLE: Pixels = px(18.0);
    pub const HEADING: Pixels = px(14.0);
    pub const BODY: Pixels = px(13.0);
    pub const CAPTION: Pixels = px(11.5);
    pub const MICRO: Pixels = px(10.5);

    pub const RADIUS_CARD: Pixels = px(14.0);
    pub const RADIUS_PILL: Pixels = px(999.0);
    pub const RADIUS_CONTROL: Pixels = px(9.0);
    pub const RADIUS_BADGE: Pixels = px(6.0);
}

/// Canonical Scribble metrics, 1:1 with `CueTheme.Metrics` in the Swift app.
/// The table is kept complete for parity; views adopt the tokens they need.
pub struct ScribbleMetrics;

#[allow(dead_code)]
impl ScribbleMetrics {
    pub const LINE: f32 = 1.75;
    pub const HAIRLINE: f32 = 1.1;
    pub const MARKER: f32 = 2.6;
    pub const ZIGZAG_STROKE: f32 = 3.4;
    pub const ZIGZAG_SPACING: f32 = 9.0;
    pub const SHADOW_OFFSET: f32 = 4.0;
    pub const COMPACT_SHADOW_OFFSET: f32 = 3.0;
    pub const TOGGLE_SHADOW_OFFSET: f32 = 2.0;
    pub const CHECKER_CELL: f32 = 1.5;
    pub const DOT_SPACING: f32 = 18.0;
    pub const DOT_SIZE: f32 = 1.6;
    pub const CORNER_RADIUS: f32 = 12.0;
    pub const COMPACT_CORNER_RADIUS: f32 = 10.0;
    pub const FLOATING_CORNER_RADIUS: f32 = 14.0;
    pub const INPUT_CORNER_RADIUS: f32 = 8.0;
    pub const TOGGLE_CORNER_RADIUS: f32 = 4.0;
    pub const WOBBLE: f32 = 0.9;
    pub const CARD_WOBBLE: f32 = 0.6;
    pub const BUTTON_WOBBLE: f32 = 0.7;
    pub const INPUT_WOBBLE: f32 = 0.4;
    pub const TOGGLE_WOBBLE: f32 = 0.35;
    pub const ICON_WOBBLE: f32 = 0.3;
}

/// Resolved Scribble colors for a given [`ThemeMode`].
#[derive(Debug, Clone, Copy)]
pub struct ScribblePalette {
    /// Whether this palette is the Chalk on Slate (dark) appearance.
    pub is_dark: bool,
    /// Primary canvas background (`#F7F5EF` Warm Paper / `#141413` Chalk on Slate).
    pub paper: Hsla,
    /// Card and surface background (`#FFFDF8` / `#1D1D1B`).
    pub card: Hsla,
    /// Slightly recessed surface for inset panels, code blocks, and pills.
    /// Matches Swift's inset panels, which fill with `CueTheme.Swatches.paper`.
    pub surface_muted: Hsla,
    /// Primary ink color (`#151515` / `#F2F0E8`).
    pub ink: Hsla,
    /// Secondary / muted ink color for subtitles and captions (`#5B5953` / `#A8A59C`).
    pub muted_ink: Hsla,
    /// Subtle hairline border for internal dividers and ruled paper lines
    /// (`CueTheme.Swatches.inkFaint`: `#BDB9AF` / `#4D4B46`).
    pub subtle_border: Hsla,
    /// Ultra-subtle grouped-form card hairline (`#E5E1D8` on Warm Paper, `#2E2D2A` on
    /// Chalk on Slate) matching Swift's native Settings form cards over dot-grid paper.
    pub card_hairline: Hsla,
    /// Crisp marker border for cards and controls (`ink`).
    pub border: Hsla,
    /// Primary cursor-red accent (`#C92A2A` on Warm Paper / `#FF6B6B` on Chalk on Slate).
    pub vermilion: Hsla,
    /// Soft accent surface tint (cursor red at ~8% over `card`).
    pub vermilion_soft: Hsla,
    /// Semantic status green for allowed / ready / healthy states.
    /// Extension over Swift's swatch table (Swift uses `Color.green` for these badges).
    pub emerald: Hsla,
    /// Soft emerald surface tint.
    pub emerald_soft: Hsla,
    /// Amber / warning accent, 1:1 with `CueTheme.Swatches.warningText`.
    pub amber: Hsla,
    /// Soft amber surface tint (warning text at ~10% over `card`).
    pub amber_soft: Hsla,
    /// Hard offset shadow color for GPUI `BoxShadow` fallbacks (zero blur).
    pub shadow_color: Hsla,
    /// Soft pill shadow color.
    #[allow(dead_code)]
    pub pill_shadow_color: Hsla,
    /// High-contrast text color placed on top of `ink` (`onInk`).
    pub on_ink: Hsla,
    /// High-contrast text color placed on top of `vermilion` / `emerald` / `amber`.
    pub on_accent: Hsla,
    /// Faint ink for disabled glyphs, hairlines, and inactive indicators
    /// (`CueTheme.Swatches.inkFaint`: `#BDB9AF` / `#4D4B46`).
    #[allow(dead_code)]
    pub ink_faint: Hsla,
    /// Readable warning text (`CueTheme.Swatches.warningText`: `#A35400` / `#FFA94D`).
    #[allow(dead_code)]
    pub warning_text: Hsla,
    /// Warm paper dot-grid color (`CueTheme.Swatches.dots`: `#D9D5CB` / `#2E2D2A`).
    #[allow(dead_code)]
    pub dots: Hsla,
}

impl ScribblePalette {
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::WarmPaper => Self {
                is_dark: false,
                // CueTheme.Swatches.paper
                paper: rgb(0xF7F5EF).into(),
                // CueTheme.Swatches.card
                card: rgb(0xFFFDF8).into(),
                // Swift inset panels fill with paper.
                surface_muted: rgb(0xF7F5EF).into(),
                // CueTheme.Swatches.ink
                ink: rgb(0x151515).into(),
                // CueTheme.Swatches.inkSecondary
                muted_ink: rgb(0x5B5953).into(),
                // CueTheme.Swatches.inkFaint
                subtle_border: rgb(0xBDB9AF).into(),
                card_hairline: rgb(0xE5E1D8).into(),
                border: rgb(0x151515).into(),
                // CueTheme.Swatches.accent
                vermilion: rgb(0xC92A2A).into(),
                vermilion_soft: rgb(0xFBECE8).into(),
                emerald: rgb(0x1E7A50).into(),
                emerald_soft: rgb(0xE6F5EC).into(),
                // CueTheme.Swatches.warningText
                amber: rgb(0xA35400).into(),
                amber_soft: rgb(0xF6ECE0).into(),
                shadow_color: rgb(0x151515).into(),
                pill_shadow_color: rgba(0x1515152E).into(),
                // CueTheme.Swatches.onInk
                on_ink: rgb(0xF7F5EF).into(),
                on_accent: rgb(0xFFFDF8).into(),
                // CueTheme.Swatches.inkFaint
                ink_faint: rgb(0xBDB9AF).into(),
                // CueTheme.Swatches.warningText
                warning_text: rgb(0xA35400).into(),
                // CueTheme.Swatches.dots
                dots: rgb(0xD9D5CB).into(),
            },
            ThemeMode::ChalkOnSlate => Self {
                is_dark: true,
                paper: rgb(0x141413).into(),
                card: rgb(0x1D1D1B).into(),
                surface_muted: rgb(0x141413).into(),
                ink: rgb(0xF2F0E8).into(),
                muted_ink: rgb(0xA8A59C).into(),
                subtle_border: rgb(0x4D4B46).into(),
                card_hairline: rgb(0x2E2D2A).into(),
                border: rgb(0xF2F0E8).into(),
                vermilion: rgb(0xFF6B6B).into(),
                vermilion_soft: rgb(0x3D2826).into(),
                emerald: rgb(0x4ADE80).into(),
                emerald_soft: rgb(0x1B3326).into(),
                amber: rgb(0xFFA94D).into(),
                amber_soft: rgb(0x382E21).into(),
                shadow_color: rgb(0x0B0B0A).into(),
                pill_shadow_color: rgba(0x00000066).into(),
                on_ink: rgb(0x141413).into(),
                on_accent: rgb(0x141413).into(),
                ink_faint: rgb(0x4D4B46).into(),
                warning_text: rgb(0xFFA94D).into(),
                dots: rgb(0x2E2D2A).into(),
            },
        }
    }

    /// Hard Aere Scribble offset shadow (zero blur, crisp marker offset).
    pub fn hard_shadow(&self, offset: f32) -> Vec<BoxShadow> {
        vec![BoxShadow {
            color: self.shadow_color,
            offset: point(px(offset), px(offset)),
            blur_radius: px(0.0),
            spread_radius: px(0.0),
            inset: false,
        }]
    }

    /// Floating Dynamic Island / Notch pill shadow combining a subtle lift with Scribble grounding.
    #[allow(dead_code)]
    pub fn pill_shadow(&self) -> Vec<BoxShadow> {
        vec![
            BoxShadow {
                color: self.shadow_color,
                offset: point(px(0.0), px(3.0)),
                blur_radius: px(0.0),
                spread_radius: px(0.0),
                inset: false,
            },
            BoxShadow {
                color: self.pill_shadow_color,
                offset: point(px(0.0), px(10.0)),
                blur_radius: px(18.0),
                spread_radius: px(-2.0),
                inset: false,
            },
        ]
    }

    /// Semantic status tint for a given [`CuePose`].
    #[allow(dead_code)]
    pub fn pose_tint(&self, pose: CuePose) -> Hsla {
        match pose {
            CuePose::Resting => self.ink,
            CuePose::Listening => self.emerald,
            CuePose::Thinking => self.amber,
            CuePose::Acting => self.vermilion,
            CuePose::Confirming => self.vermilion,
            CuePose::Done => self.emerald,
            CuePose::Error => self.vermilion,
            CuePose::Paused => self.muted_ink,
        }
    }

    /// Soft background tint corresponding to a [`CuePose`].
    #[allow(dead_code)]
    pub fn pose_soft_bg(&self, pose: CuePose) -> Hsla {
        match pose {
            CuePose::Resting | CuePose::Paused => self.surface_muted,
            CuePose::Listening | CuePose::Done => self.emerald_soft,
            CuePose::Thinking => self.amber_soft,
            CuePose::Acting | CuePose::Confirming | CuePose::Error => self.vermilion_soft,
        }
    }
}

/// Deterministic FNV-1a 64-bit seed, 1:1 with `CueTheme.seed(for:)`.
///
/// Stable seeds keep Scribble's hand-drawn wobble from shimmering across redraws.
pub fn scribble_seed(key: &str) -> u64 {
    let mut hash: u64 = 14_695_981_039_346_656_037;
    for byte in key.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(1_099_511_628_211);
    }
    hash
}

/// A segment of a deterministic hand-drawn Scribble path, in canvas-local points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PenSegment {
    Move(f32, f32),
    #[allow(dead_code)]
    Line(f32, f32),
    /// Quadratic Bézier: `ctrl` then destination `to`.
    Quad {
        ctrl: (f32, f32),
        to: (f32, f32),
    },
}

/// Pure deterministic hand-drawn path generator, ported 1:1 from Swift
/// `CueScribblePen` (`CueTheme.swift`). Every function matches the Swift
/// implementation's noise, seeding, and pen order so the mascot's wobble is
/// pixel-identical to the canonical app.
pub mod scribble_pen {
    use super::PenSegment;

    /// 2-octave smooth value noise in `[-1, 1]` (`CueScribblePen.noise`).
    pub fn noise(x: f32, seed: u64) -> f32 {
        let primary = value_noise(x, seed);
        let secondary = value_noise(x * 2.7 + 17.3, seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        primary * 0.78 + secondary * 0.22
    }

    fn value_noise(x: f32, seed: u64) -> f32 {
        let xi = x.floor();
        let t = x - xi;
        let smooth = t * t * (3.0 - 2.0 * t);
        let a = hash_unit(xi as i64, seed);
        let b = hash_unit((xi as i64).wrapping_add(1), seed);
        (a + (b - a) * smooth) * 2.0 - 1.0
    }

    fn hash_unit(i: i64, seed: u64) -> f32 {
        // Swift: `var h = seed ^ UInt64(bitPattern: i) &* 0xBF58_476D_1CE4_E5B9`
        // (`&*` binds tighter than `^`).
        let mut h = seed ^ (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        (h & 0xFFFF_FFFF) as f32 / 0xFFFF_FFFF_u32 as f32
    }

    /// Subdivided line points with perpendicular deterministic wobble, tapered to
    /// zero at both endpoints so corners join crisply (`CueScribblePen.linePoints`).
    pub fn line_points(
        from: (f32, f32),
        to: (f32, f32),
        wobble: f32,
        seed: u64,
        step: f32,
    ) -> Vec<(f32, f32)> {
        let (ax, ay) = from;
        let (bx, by) = to;
        let dx = bx - ax;
        let dy = by - ay;
        let length = dx.hypot(dy);
        if length <= 0.01 {
            return vec![from, to];
        }
        let nx = -dy / length;
        let ny = dx / length;
        let segments = ((length / step.max(3.0)).ceil() as i32).max(2) as usize;
        let mut points = Vec::with_capacity(segments + 1);
        for i in 0..=segments {
            let t = i as f32 / segments as f32;
            let taper = (t * std::f32::consts::PI).sin();
            let offset = noise(t * (length / 18.0).max(1.5), seed) * wobble * taper;
            points.push((ax + dx * t + nx * offset, ay + dy * t + ny * offset));
        }
        points
    }

    /// Hand-drawn slightly overshooting selection loop around `(x, y, w, h)`
    /// (`CueScribblePen.loop`: 2.14 turns, starting at −0.72π, so the red marker loop
    /// stays open instead of closing into a uniform rounded rectangle).
    pub fn loop_points(rect: (f32, f32, f32, f32), wobble: f32, seed: u64) -> Vec<(f32, f32)> {
        let (x, y, w, h) = rect;
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let rx = w * 0.5;
        let ry = h * 0.5;
        let steps = 40usize;
        let total_angle = std::f32::consts::PI * 2.14;
        let start_angle = -std::f32::consts::PI * 0.72;
        let scale = rx.min(ry).max(10.0);
        let mut points = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let angle = start_angle + total_angle * t;
            let jitter = 1.0 + noise(t * 7.5, seed) * (wobble / scale);
            points.push((
                cx + angle.cos() * rx * jitter,
                cy + angle.sin() * ry * jitter,
            ));
        }
        points
    }

    /// Hand-drawn checkmark inside `(x, y, w, h)` (`CueScribblePen.checkmark`).
    pub fn checkmark(rect: (f32, f32, f32, f32), wobble: f32, seed: u64) -> Vec<(f32, f32)> {
        let (x, y, w, h) = rect;
        let p0 = (x + w * 0.16, y + h * 0.54);
        let p1 = (x + w * 0.42, y + h * 0.80);
        let p2 = (x + w * 0.86, y + h * 0.22);
        let mut points = line_points(p0, p1, wobble, seed.wrapping_add(11), 4.0);
        points.extend(
            line_points(p1, p2, wobble, seed.wrapping_add(23), 4.0)
                .into_iter()
                .skip(1),
        );
        points
    }

    /// Hand-drawn thought cloud centered inside `(x, y, w, h)`
    /// (`CueScribblePen.thoughtCloud`).
    pub fn thought_cloud(rect: (f32, f32, f32, f32), wobble: f32, seed: u64) -> Vec<PenSegment> {
        let (x, y, w, h) = rect;
        let cx = x + w / 2.0;
        let cy = y + h / 2.0;
        let rx = w * 0.48;
        let ry = h * 0.42;
        let lobes: [(f32, f32); 8] = [
            (-2.6, 0.34),
            (-1.9, 0.38),
            (-1.1, 0.40),
            (-0.3, 0.35),
            (0.45, 0.36),
            (1.2, 0.38),
            (2.0, 0.35),
            (2.7, 0.33),
        ];
        let mut anchors: Vec<(f32, f32)> = Vec::with_capacity(lobes.len());
        for (idx, lobe) in lobes.iter().enumerate() {
            let n = noise(idx as f32 * 1.9, seed) * wobble * 0.8;
            anchors.push((
                cx + lobe.0.cos() * rx * 0.86 + n,
                cy + lobe.0.sin() * ry * 0.86 + n,
            ));
        }
        let mut out = Vec::with_capacity(anchors.len() + 1);
        let last = anchors[anchors.len() - 1];
        let first = anchors[0];
        let start = ((last.0 + first.0) / 2.0, (last.1 + first.1) / 2.0);
        out.push(PenSegment::Move(start.0, start.1));
        for i in 0..anchors.len() {
            let a = anchors[i];
            let b = anchors[(i + 1) % anchors.len()];
            let mid = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
            let dx = mid.0 - cx;
            let dy = mid.1 - cy;
            let d = dx.hypot(dy).max(1.0);
            let bulge = rx.max(ry) * lobes[i].1 * 0.45;
            let ctrl = (a.0 + dx / d * bulge * 0.6, a.1 + dy / d * bulge * 0.6);
            out.push(PenSegment::Quad { ctrl, to: mid });
        }
        out
    }

    /// Hand-drawn acoustic ink ribbon arc (`CueScribblePen.acousticRibbon`).
    pub fn acoustic_ribbon(
        center: (f32, f32),
        radius: f32,
        start_angle: f32,
        end_angle: f32,
        wobble: f32,
        seed: u64,
    ) -> Vec<(f32, f32)> {
        let steps = 14usize;
        let mut points = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let angle = start_angle + (end_angle - start_angle) * t;
            let off = noise(t * 5.0, seed) * wobble * (t * std::f32::consts::PI).sin();
            let r = radius + off;
            points.push((center.0 + angle.cos() * r, center.1 + angle.sin() * r));
        }
        points
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference values produced by compiling the canonical Swift
    /// `CueTheme.swift` (`CueScribblePen`) and printing its output.
    #[test]
    fn scribble_pen_matches_canonical_swift_reference() {
        assert_eq!(scribble_seed("cue.thought"), 10_256_921_406_526_516_251);
        assert_eq!(scribble_seed("cue.cheek.check"), 14_883_705_330_353_438_146);
        assert_eq!(scribble_seed("cue.soundarc.0"), 10_023_889_504_572_621_689);
        assert_eq!(scribble_seed("cue.soundarc.1"), 10_023_888_405_060_993_478);
        assert_eq!(scribble_seed("cue.soundarc.2"), 10_023_887_305_549_365_267);

        let seed = scribble_seed("cue.thought");
        let cases: [(f32, f32); 6] = [
            (0.0, 0.3270),
            (0.37, 0.1017),
            (1.0, -0.1976),
            (2.5, 0.2216),
            (5.0, 0.8593),
            (-1.3, -0.1837),
        ];
        for (x, expected) in cases {
            let got = scribble_pen::noise(x, seed);
            assert!(
                (got - expected).abs() < 1e-4,
                "noise({x}) = {got}, expected {expected}"
            );
        }

        let pts = scribble_pen::line_points((1.0, 2.0), (20.0, 9.0), 0.5, seed, 4.0);
        assert_eq!(pts.len(), 7);
        let expected_pts = [
            (1.0, 2.0),
            (4.1440, 3.2283),
            (7.3560, 4.2718),
            (10.5644, 5.3251),
        ];
        for (got, expected) in pts.iter().zip(expected_pts.iter()) {
            assert!(
                (got.0 - expected.0).abs() < 1e-3 && (got.1 - expected.1).abs() < 1e-3,
                "line point {got:?} != {expected:?}"
            );
        }

        let check = scribble_pen::checkmark(
            (10.0, 20.0, 16.0, 16.0),
            0.22,
            scribble_seed("cue.cheek.check"),
        );
        assert_eq!(check.len(), 6);
        let expected_check = [
            (12.5600, 28.6400),
            (14.7068, 30.6532),
            (16.7200, 32.8000),
            (19.1595, 29.7771),
            (21.4932, 26.6739),
            (23.7600, 23.5200),
        ];
        for (got, expected) in check.iter().zip(expected_check.iter()) {
            assert!(
                (got.0 - expected.0).abs() < 1e-3 && (got.1 - expected.1).abs() < 1e-3,
                "check point {got:?} != {expected:?}"
            );
        }

        let cloud = scribble_pen::thought_cloud((5.0, 6.0, 28.0, 19.0), 0.35, seed);
        assert_eq!(cloud.len(), 9);
        match cloud[0] {
            PenSegment::Move(x, y) => {
                assert!(
                    (x - 8.8667).abs() < 1e-3 && (y - 15.2412).abs() < 1e-3,
                    "cloud start {x}, {y}"
                );
            }
            other => panic!("expected Move, got {other:?}"),
        }
        match cloud[1] {
            PenSegment::Quad { ctrl, to } => {
                assert!(
                    (ctrl.0 - 8.1926).abs() < 1e-3 && (ctrl.1 - 11.3238).abs() < 1e-3,
                    "ctrl {ctrl:?}"
                );
                assert!(
                    (to.0 - 12.2202).abs() < 1e-3 && (to.1 - 10.5246).abs() < 1e-3,
                    "to {to:?}"
                );
            }
            other => panic!("expected Quad, got {other:?}"),
        }
        match cloud[7] {
            PenSegment::Quad { ctrl, to } => {
                assert!(
                    (ctrl.0 - 13.1661).abs() < 1e-3 && (ctrl.1 - 22.4612).abs() < 1e-3,
                    "ctrl {ctrl:?}"
                );
                assert!(
                    (to.0 - 11.3989).abs() < 1e-3 && (to.1 - 20.1154).abs() < 1e-3,
                    "to {to:?}"
                );
            }
            other => panic!("expected Quad, got {other:?}"),
        }

        let arc = scribble_pen::acoustic_ribbon(
            (50.0, 40.0),
            12.0,
            -std::f32::consts::PI * 0.23,
            std::f32::consts::PI * 0.23,
            0.25,
            scribble_seed("cue.soundarc.0"),
        );
        assert_eq!(arc.len(), 15);
        let expected_arc = [(59.0013, 32.0643), (59.7683, 33.0360), (60.4881, 34.0489)];
        for (got, expected) in arc.iter().zip(expected_arc.iter()) {
            assert!(
                (got.0 - expected.0).abs() < 1e-3 && (got.1 - expected.1).abs() < 1e-3,
                "arc point {got:?} != {expected:?}"
            );
        }
    }

    #[test]
    fn palette_matches_canonical_swift_swatches() {
        // Warm Paper
        let light = ScribblePalette::for_mode(ThemeMode::WarmPaper);
        let expected_light: [(Hsla, u32); 10] = [
            (light.paper, 0xF7F5EF),
            (light.card, 0xFFFDF8),
            (light.ink, 0x151515),
            (light.muted_ink, 0x5B5953),
            (light.ink_faint, 0xBDB9AF),
            (light.card_hairline, 0xE5E1D8),
            (light.vermilion, 0xC92A2A),
            (light.warning_text, 0xA35400),
            (light.dots, 0xD9D5CB),
            (light.on_ink, 0xF7F5EF),
        ];
        for (got, hex) in expected_light {
            assert_eq!(got, Hsla::from(rgb(hex)), "light swatch {hex:#08X}");
        }
        // Chalk on Slate
        let dark = ScribblePalette::for_mode(ThemeMode::ChalkOnSlate);
        let expected_dark: [(Hsla, u32); 10] = [
            (dark.paper, 0x141413),
            (dark.card, 0x1D1D1B),
            (dark.ink, 0xF2F0E8),
            (dark.muted_ink, 0xA8A59C),
            (dark.ink_faint, 0x4D4B46),
            (dark.card_hairline, 0x2E2D2A),
            (dark.vermilion, 0xFF6B6B),
            (dark.warning_text, 0xFFA94D),
            (dark.dots, 0x2E2D2A),
            (dark.on_ink, 0x141413),
        ];
        for (got, hex) in expected_dark {
            assert_eq!(got, Hsla::from(rgb(hex)), "dark swatch {hex:#08X}");
        }
    }

    #[test]
    fn hard_shadow_is_crisp_zero_blur_marker_offset() {
        for mode in [ThemeMode::WarmPaper, ThemeMode::ChalkOnSlate] {
            let palette = ScribblePalette::for_mode(mode);
            let shadows = palette.hard_shadow(ScribbleMetrics::SHADOW_OFFSET);
            assert_eq!(shadows.len(), 1);
            assert_eq!(shadows[0].blur_radius, px(0.0));
            assert_eq!(shadows[0].spread_radius, px(0.0));
            assert!(!shadows[0].inset);
            assert_eq!(shadows[0].offset, point(px(4.0), px(4.0)));
        }
    }
}
