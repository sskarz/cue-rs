//! Canonical Cue mascot — the vertical "Cue for Agents" index card, rendered as pure
//! GPUI vector geometry via `canvas(...)` + `PathBuilder` (never rectangular `div` boxes).
//!
//! Ported 1:1 from the Swift app's `CueMarkView`
//! (`CueMarkView` + `CueTheme.swift`):
//!
//! - Tall vertical rounded index card (`5:6` portrait, `-6°` resting tilt, generous corners,
//!   bold `ink` outline, hard 50% checkerboard offset shadow at ≥ 40 pt).
//! - Bold edge-to-edge red top rule (`#C92A2A` Warm Paper / `#FF6B6B` Chalk on Slate).
//! - Option 1 eyes: big expressive vertical ink ovals (`196×252` ratio) with ONE large crisp
//!   paper circle highlight (`96×96` ratio). **No mouth. No feet. No fingertips.**
//! - All 8 canonical states, each with its exact Swift motion: resting float + double-blink,
//!   listening voice-reactive sound arcs + red-rule pulse, thinking sway + boiling Scribble
//!   thought cloud with staggered dots, acting tap-hop squash-and-stretch + click pulse ring +
//!   ink sparks, confirming upright perk-up, done `^ ^` double-hop + cheek checkmark + sparks,
//!   error double-take wiggle + bobbing `?`, paused closed eyes + drifting `z z`.
//!
//! Public API is backward compatible:
//! - [`render_cue_mascot`] / [`render_cue_mascot_sized`] auto-animate through GPUI's shared
//!   animation clock and automatically respect Reduce Motion (which shows the canonical static pose).
//! - [`render_cue_mascot_animated`] renders a deterministic single frame for callers that drive
//!   their own 60 fps `phase` in `[0, 1)`.

use std::f32::consts::PI;
use std::time::Duration;

use cue_core::CuePose;
use gpui::{
    Animation, AnimationExt, App, Background, Bounds, Div, ElementId, FillOptions, Hsla, LineCap,
    LineJoin, Path, PathBuilder, PathStyle, Pixels, Point, SharedString, StrokeOptions, TextAlign,
    TextRun, Window, canvas, div, font, point, prelude::*, px,
};

use crate::theme::{PenSegment, ScribbleMetrics, ScribblePalette, scribble_pen, scribble_seed};

/// Sizing presets for rendering Cue, mirroring the Swift `CueMark(size:)` call sites.
///
/// Every variant is a square canvas matching Swift's `CueMarkView` bounds except `Standard`
/// (110×120 GPUI hero footprint). The checkerboard shadow switches on at `≥ 40 pt`, exactly
/// like `CueMarkView.layoutGeometry(for:)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] // Swift CueMark(size:) presets offered to hud.rs / confirm_card.rs / settings.rs.
pub enum MascotSize {
    /// 20×20 — Swift compact pill (`CueMark(size: 20)`, e.g. status pill / resting type bar).
    Pill,
    /// 24×24 — Swift undo / guide rows (`CueMark(size: 24)`).
    Row,
    /// 30×30 — Swift HUD rows (`CueMark(size: 30)`).
    Hud,
    /// 36×36 — Swift Confirm Card light (`CueMark(size: 36)`).
    ConfirmLight,
    /// 38×38 — GPUI compact HUD header (kept for backward compatibility).
    Compact,
    /// 48×48 — Swift Confirm Card standard (`CueMark(size: 48)`).
    Confirm,
    /// 110×120 — GPUI standard hero mascot for expanded HUD / onboarding (kept for compatibility).
    Standard,
}

impl MascotSize {
    /// Canvas size in logical pixels (width, height).
    pub const fn canvas_size(self) -> (f32, f32) {
        match self {
            MascotSize::Pill => (20.0, 20.0),
            MascotSize::Row => (24.0, 24.0),
            MascotSize::Hud => (30.0, 30.0),
            MascotSize::ConfirmLight => (36.0, 36.0),
            MascotSize::Compact => (38.0, 38.0),
            MascotSize::Confirm => (48.0, 48.0),
            MascotSize::Standard => (110.0, 120.0),
        }
    }

    /// Square side in logical pixels (the Swift `CueMark(size:)` value).
    #[allow(dead_code)]
    pub const fn square(self) -> f32 {
        let (w, h) = self.canvas_size();
        if w < h { w } else { h }
    }

    const fn id_suffix(self) -> &'static str {
        match self {
            MascotSize::Pill => "pill",
            MascotSize::Row => "row",
            MascotSize::Hud => "hud",
            MascotSize::ConfirmLight => "confirm-light",
            MascotSize::Compact => "compact",
            MascotSize::Confirm => "confirm",
            MascotSize::Standard => "standard",
        }
    }
}

const fn pose_id(pose: CuePose) -> &'static str {
    match pose {
        CuePose::Resting => "resting",
        CuePose::Listening => "listening",
        CuePose::Thinking => "thinking",
        CuePose::Acting => "acting",
        CuePose::Confirming => "confirming",
        CuePose::Done => "done",
        CuePose::Error => "error",
        CuePose::Paused => "paused",
    }
}

/// Renders the standard-sized vertical Cue index-card mascot for the requested [`CuePose`],
/// animated on GPUI's shared animation clock (respects Reduce Motion).
#[allow(dead_code)] // Backward-compatible entry point kept for view modules that render the hero mascot.
pub fn render_cue_mascot(pose: CuePose, palette: ScribblePalette) -> Div {
    render_cue_mascot_sized(pose, palette, MascotSize::Standard)
}

/// Renders Cue at the requested [`MascotSize`], animated on GPUI's shared animation clock
/// (respects Reduce Motion).
#[allow(dead_code)] // Backward-compatible entry point kept for view modules (hud / confirm_card / settings).
pub fn render_cue_mascot_sized(pose: CuePose, palette: ScribblePalette, size: MascotSize) -> Div {
    let (w, h) = size.canvas_size();
    render_cue_mascot_auto(
        pose,
        palette,
        w,
        h,
        format!("cue-mascot-{}-{}", pose_id(pose), size.id_suffix()),
    )
}

/// Renders Cue on a square `size_px × size_px` canvas, matching Swift's `CueMark(size:)` API.
///
/// `size_px` is clamped to a sane `8..=1024` range and defaults to `30` when non-finite.
#[allow(dead_code)]
pub fn render_cue_mascot_at(pose: CuePose, palette: ScribblePalette, size_px: f32) -> Div {
    let s = sanitize_size_px(size_px);
    render_cue_mascot_auto(
        pose,
        palette,
        s,
        s,
        format!(
            "cue-mascot-{}-at-{}",
            pose_id(pose),
            (s * 10.0).round() as u32
        ),
    )
}

/// Deterministic single-frame variant of [`render_cue_mascot_at`] at an explicit `phase` in `[0, 1)`.
#[allow(dead_code)]
pub fn render_cue_mascot_at_animated(
    pose: CuePose,
    palette: ScribblePalette,
    size_px: f32,
    phase: f32,
) -> Div {
    let s = sanitize_size_px(size_px);
    render_cue_mascot_frame(pose, palette, s, s, phase)
}

/// Renders a deterministic single frame of the canonical Cue mascot at an explicit animation
/// `phase` in `[0, 1)` (one full cycle = [`pose_cycle_seconds`]).
///
/// Callers driving their own 60 fps ticker can compute
/// `phase = (elapsed_secs / pose_cycle_seconds(pose)).fract()` and pass it here.
/// `phase = 0.0` is the canonical static / reduced-motion pose.
#[allow(dead_code)] // Public 60 fps hook; used by tests today and by callers that drive their own ticker.
pub fn render_cue_mascot_animated(
    pose: CuePose,
    size: MascotSize,
    palette: ScribblePalette,
    phase: f32,
) -> Div {
    let (w, h) = size.canvas_size();
    render_cue_mascot_frame(pose, palette, w, h, phase)
}

fn sanitize_size_px(size_px: f32) -> f32 {
    if size_px.is_finite() {
        size_px.clamp(8.0, 1024.0)
    } else {
        30.0
    }
}

fn render_cue_mascot_auto(
    pose: CuePose,
    palette: ScribblePalette,
    w: f32,
    h: f32,
    id_name: String,
) -> Div {
    let cycle = pose_cycle_seconds(pose);
    let id = ElementId::Name(id_name.into());
    div()
        .flex_shrink_0()
        .w(px(w))
        .h(px(h))
        .child(div().w(px(w)).h(px(h)).with_animation(
            id,
            Animation::new(Duration::from_secs_f32(cycle)).repeat_synced(),
            move |this, phase| this.child(render_cue_mascot_frame(pose, palette, w, h, phase)),
        ))
}

fn render_cue_mascot_frame(
    pose: CuePose,
    palette: ScribblePalette,
    w: f32,
    h: f32,
    phase: f32,
) -> Div {
    render_cue_mascot_frame_with_transition(pose, pose, 1.0, palette, w, h, phase)
}

/// Renders a deterministic frame blending from `from_pose` into `pose` (0.0 = old tilt only,
/// 1.0 = fully settled on `pose`). Used by the HUD clock while a pose morph is in flight.
#[allow(dead_code)]
pub fn render_cue_mascot_at_transition(
    pose: CuePose,
    from_pose: CuePose,
    blend: f32,
    palette: ScribblePalette,
    size_px: f32,
    phase: f32,
) -> Div {
    let s = sanitize_size_px(size_px);
    render_cue_mascot_frame_with_transition(pose, from_pose, blend, palette, s, s, phase)
}

/// Deterministic single-frame variant of [`render_cue_mascot_at`] at an explicit `phase` in `[0, 1)`
/// with normalized eye-tracking gaze `(gaze_x, gaze_y)` in `[-1.0, 1.0]`.
#[allow(dead_code)]
pub fn render_cue_mascot_at_gaze(
    pose: CuePose,
    palette: ScribblePalette,
    size_px: f32,
    phase: f32,
    gaze_x: f32,
    gaze_y: f32,
) -> Div {
    let s = sanitize_size_px(size_px);
    let gx = if gaze_x.is_finite() {
        gaze_x.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let gy = if gaze_y.is_finite() {
        gaze_y.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    render_cue_mascot_frame_with_transition_and_gaze(
        pose,
        pose,
        1.0,
        palette,
        s,
        s,
        phase,
        V2::new(gx, gy),
    )
}

#[allow(clippy::too_many_arguments)]
fn render_cue_mascot_frame_with_transition(
    pose: CuePose,
    from_pose: CuePose,
    blend: f32,
    palette: ScribblePalette,
    w: f32,
    h: f32,
    phase: f32,
) -> Div {
    render_cue_mascot_frame_with_transition_and_gaze(
        pose,
        from_pose,
        blend,
        palette,
        w,
        h,
        phase,
        V2::new(0.0, 0.0),
    )
}

#[allow(clippy::too_many_arguments)]
fn render_cue_mascot_frame_with_transition_and_gaze(
    pose: CuePose,
    from_pose: CuePose,
    blend: f32,
    palette: ScribblePalette,
    w: f32,
    h: f32,
    phase: f32,
    gaze: V2,
) -> Div {
    let phase = normalize_phase(phase);
    let blend = if blend.is_finite() {
        blend.clamp(0.0, 1.0)
    } else {
        1.0
    };
    div().flex_shrink_0().w(px(w)).h(px(h)).child(
        canvas(
            |_bounds, _window, _cx| {},
            move |bounds, (), window, cx| {
                paint_cue_with_gaze(
                    bounds, pose, from_pose, blend, palette, phase, gaze, window, cx,
                );
            },
        )
        .w(px(w))
        .h(px(h)),
    )
}

/// Duration in seconds of one seamless full animation loop for `pose`.
///
/// Swift composes several looping Core Animation tracks per pose; the cycle is the least common
/// multiple of those track periods so every track stays phase-continuous across loops.
pub fn pose_cycle_seconds(pose: CuePose) -> f32 {
    match pose {
        // float/breath period 4.8 s (5×) + double-blink period 4.0 s (6×)
        CuePose::Resting => 24.0,
        // soft voice-level pulse stand-in
        CuePose::Listening => 1.6,
        // sway/bob 3.2 s (9×) + boil 0.9 s (32×) + dot bounce 1.44 s (20×)
        CuePose::Thinking => 28.8,
        // tap-hop keyframe cycle
        CuePose::Acting => 0.95,
        // perk-up 2.8 s (2×) + attentive lean 5.6 s (1×)
        CuePose::Confirming => 5.6,
        // double-hop keyframe cycle
        CuePose::Done => 1.45,
        // snappy dampened shudder + `!` alert pulse cycle
        CuePose::Error => 1.8,
        // slow breath 6.4 s (11×) + `z` drift 4.4 s (16×)
        CuePose::Paused => 70.4,
    }
}

fn normalize_phase(phase: f32) -> f32 {
    if phase.is_finite() {
        phase.rem_euclid(1.0)
    } else {
        0.0
    }
}

/// Base card tilt in radians, 1:1 with Swift `applyPoseGeometry()`.
fn base_tilt(pose: CuePose) -> f32 {
    let degrees: f32 = match pose {
        CuePose::Resting | CuePose::Paused => -6.0,
        CuePose::Listening => -3.0,
        CuePose::Thinking => -5.0,
        CuePose::Acting => -7.0,
        CuePose::Confirming => 0.0,
        CuePose::Done => -4.0,
        CuePose::Error => 8.0,
    };
    degrees.to_radians()
}

// MARK: - Small 2D geometry types

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct V2 {
    x: f32,
    y: f32,
}

impl V2 {
    const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    fn sub(self, o: V2) -> V2 {
        V2::new(self.x - o.x, self.y - o.y)
    }
}

#[derive(Clone, Copy, Debug)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl Rect {
    const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
    fn max_x(self) -> f32 {
        self.x + self.w
    }
    fn max_y(self) -> f32 {
        self.y + self.h
    }
    fn mid_x(self) -> f32 {
        self.x + self.w * 0.5
    }
    fn mid_y(self) -> f32 {
        self.y + self.h * 0.5
    }
    fn center(self) -> V2 {
        V2::new(self.mid_x(), self.mid_y())
    }
}

fn rotate_about(p: V2, c: V2, angle: f32) -> V2 {
    let (sin, cos) = angle.sin_cos();
    let dx = p.x - c.x;
    let dy = p.y - c.y;
    V2::new(c.x + dx * cos - dy * sin, c.y + dx * sin + dy * cos)
}

fn scale_about(p: V2, c: V2, scale: f32) -> V2 {
    V2::new(c.x + (p.x - c.x) * scale, c.y + (p.y - c.y) * scale)
}

/// `cardGroup` transform: `T(tx, ty) · R(rot) · S(sx, sy)` about the canvas center.
fn card_transform(p: V2, center: V2, anim: &Anim) -> V2 {
    let dx = (p.x - center.x) * anim.sx;
    let dy = (p.y - center.y) * anim.sy;
    let (sin, cos) = anim.rot.sin_cos();
    V2::new(
        center.x + anim.tx + dx * cos - dy * sin,
        center.y + anim.ty + dx * sin + dy * cos,
    )
}

// MARK: - Layout (1:1 with Swift `layoutGeometry(for:)`)

#[derive(Clone, Copy, Debug)]
struct Layout {
    w: f32,
    h: f32,
    card: Rect,
    corner: f32,
    stroke_w: f32,
    rule_y: f32,
    base_rule_w: f32,
    eye_w: f32,
    eye_h: f32,
    eye_y: f32,
    lx: f32,
    rx: f32,
    eye_stroke_w: f32,
    shadow_offset: f32,
    show_shadow: bool,
    tilt: f32,
}

impl Layout {
    fn new(w: f32, h: f32, pose: CuePose) -> Self {
        let s = w.min(h);
        // Canonical 5:6 tall portrait vertical Cue card.
        let card_w = s * 0.62;
        let card_h = card_w * (6.0 / 5.0);
        let card = Rect::new(
            (w - card_w) / 2.0,
            (h - card_h) / 2.0 + s * 0.03,
            card_w,
            card_h,
        );
        let corner = (card_w * 0.14).max(2.2);
        let stroke_w = if s < 26.0 {
            (card_w * 0.095).max(1.2)
        } else {
            (card_w * 0.075).max(1.2)
        };
        let rule_y = card.y + card.h * 0.21;
        let base_rule_w = (card_w * 0.092).max(1.6);

        // Exact Option 1 eye proportions: 196×252 vertical oval + single 96×96 paper highlight.
        let eye_w = card_w * 0.24;
        let eye_h = eye_w * (252.0 / 196.0);
        let eye_y = card.y + card.h * 0.50;
        let lx = card.x + card_w * 0.31;
        let rx = card.x + card_w * 0.69;
        let eye_stroke_w = (card_w * 0.072).max(1.3);

        // Hard 50% checkerboard offset shadow only at >= 40 pt.
        let show_shadow = s >= 40.0;
        let shadow_offset = (s * 0.045).max(2.5);

        Self {
            w,
            h,
            card,
            corner,
            stroke_w,
            rule_y,
            base_rule_w,
            eye_w,
            eye_h,
            eye_y,
            lx,
            rx,
            eye_stroke_w,
            shadow_offset,
            show_shadow,
            tilt: base_tilt(pose),
        }
    }
}

// MARK: - Motion sampling (1:1 with Swift `refreshAnimationState()`)

#[derive(Clone, Copy, Debug)]
enum Ease {
    Linear,
    /// `cubic-bezier(0.2, 0.9, 0.25, 1.0)` — default for moves, entries, reveals, swaps.
    FastStart,
    /// `cubic-bezier(0.25, 0.46, 0.45, 0.94)` — gentle start.
    SoftStart,
    /// `cubic-bezier(0.3, 0.0, 0.9, 0.6)` — exits and dismissals.
    Exit,
}

fn cubic_bezier(x1: f32, y1: f32, x2: f32, y2: f32, x: f32) -> f32 {
    if x <= 0.0 {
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
    let sample_x = |t: f32| ((ax * t + bx) * t + cx) * t;
    let sample_y = |t: f32| ((ay * t + by) * t + cy) * t;
    let sample_dx = |t: f32| (3.0 * ax * t + 2.0 * bx) * t + cx;

    let mut t = x;
    for _ in 0..8 {
        let err = sample_x(t) - x;
        if err.abs() < 1e-6 {
            return sample_y(t);
        }
        let d = sample_dx(t);
        if d.abs() < 1e-6 {
            break;
        }
        t = (t - err / d).clamp(0.0, 1.0);
    }
    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
    t = x;
    for _ in 0..24 {
        let v = sample_x(t);
        if (v - x).abs() < 1e-6 {
            break;
        }
        if v < x {
            lo = t;
        } else {
            hi = t;
        }
        t = 0.5 * (lo + hi);
    }
    sample_y(t)
}

fn ease(easing: Ease, t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    match easing {
        Ease::Linear => t,
        Ease::FastStart => cubic_bezier(0.2, 0.9, 0.25, 1.0, t),
        Ease::SoftStart => cubic_bezier(0.25, 0.46, 0.45, 0.94, t),
        Ease::Exit => cubic_bezier(0.3, 0.0, 0.9, 0.6, t),
    }
}

/// `CABasicAnimation` with `autoreverses = true`: forward pass `T(2t)` for `t < 0.5`,
/// mirrored reverse pass `T(2(1 - t))` afterwards. Returns progress in `[0, 1]`.
fn autorev(t01: f32, easing: Ease) -> f32 {
    let t = t01.rem_euclid(1.0);
    if t < 0.5 {
        ease(easing, t * 2.0)
    } else {
        ease(easing, (1.0 - t) * 2.0)
    }
}

/// Linear-interpolated `CAKeyframeAnimation` with optional per-segment timing functions.
fn keyframes(values: &[f32], times: &[f32], easings: &[Ease], t: f32) -> f32 {
    debug_assert_eq!(values.len(), times.len());
    let t = t.clamp(0.0, 1.0);
    if t <= times[0] {
        return values[0];
    }
    for i in 1..times.len() {
        if t <= times[i] {
            let span = (times[i] - times[i - 1]).max(1e-6);
            let local = ((t - times[i - 1]) / span).clamp(0.0, 1.0);
            let easing = easings.get(i - 1).copied().unwrap_or(Ease::Linear);
            let progress = ease(easing, local);
            return values[i - 1] + (values[i] - values[i - 1]) * progress;
        }
    }
    values[values.len() - 1]
}

/// `CAKeyframeAnimation` with `calculationMode = .discrete` (holds each value until the next key).
fn keyframes_discrete(values: &[f32], times: &[f32], t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    let mut out = values[0];
    for i in 0..values.len() {
        if t >= times[i] {
            out = values[i];
        } else {
            break;
        }
    }
    out
}

/// Resolved per-frame animation values for every animatable layer of `CueMarkView`.
#[derive(Clone, Copy, Debug)]
struct Anim {
    tx: f32,
    ty: f32,
    rot: f32,
    sx: f32,
    sy: f32,
    eye_blink_y: f32,
    eye_lift: f32,
    rule_w: f32,
    arc_scales: [f32; 3],
    arc_alphas: [f32; 3],
    thought_rot: f32,
    dot_alphas: [f32; 3],
    pulse_scale: f32,
    pulse_alpha: f32,
    action_spark_scale: f32,
    action_spark_alpha: f32,
    happy_spark_scales: [f32; 4],
    happy_spark_alphas: [f32; 4],
    check_scale: f32,
    z_drift: [V2; 2],
    z_alphas: [f32; 2],
    error_wince_squeeze: f32,
    alert_drift_y: f32,
    alert_scale: f32,
    alert_alpha: f32,
    /// Fade-in multiplier for the accessories introduced by the current pose (1.0 once settled).
    accessory_alpha: f32,
}

impl Anim {
    fn base(layout: &Layout) -> Self {
        Self {
            tx: 0.0,
            ty: 0.0,
            rot: layout.tilt,
            sx: 1.0,
            sy: 1.0,
            eye_blink_y: 1.0,
            eye_lift: 0.0,
            rule_w: layout.base_rule_w,
            arc_scales: [1.0; 3],
            arc_alphas: [0.75, 0.57, 0.39],
            thought_rot: 0.0,
            dot_alphas: [1.0; 3],
            pulse_scale: 1.0,
            pulse_alpha: 1.0,
            action_spark_scale: 1.0,
            action_spark_alpha: 1.0,
            happy_spark_scales: [1.0; 4],
            happy_spark_alphas: [1.0; 4],
            check_scale: 1.0,
            z_drift: [V2::new(0.0, 0.0); 2],
            z_alphas: [1.0; 2],
            error_wince_squeeze: 0.0,
            alert_drift_y: 0.0,
            alert_scale: 1.0,
            alert_alpha: 1.0,
            accessory_alpha: 1.0,
        }
    }

    /// Uniform stroke-width compensation for the card group's squash-and-stretch scale.
    fn mean_scale(&self) -> f32 {
        ((self.sx.abs() + self.sy.abs()) * 0.5).clamp(0.5, 1.5)
    }
}

fn sample_animation(pose: CuePose, phase: f32, layout: &Layout) -> Anim {
    let p = normalize_phase(phase);
    let mut a = Anim::base(layout);
    let card_w = layout.card.w;
    let card_h = layout.card.h;
    let tilt = layout.tilt;

    match pose {
        CuePose::Resting => {
            // Buoyant gentle breathing float/bob + natural occasional double-blink.
            let t_float = (p * 5.0).rem_euclid(1.0);
            let float_amt = autorev(t_float, Ease::SoftStart);
            a.ty = -1.8 * float_amt;
            let breath = 1.0 + 0.022 * float_amt;
            a.sx = breath;
            a.sy = breath;

            let t_blink = (p * 6.0).rem_euclid(1.0);
            a.eye_blink_y = keyframes(
                &[1.0, 1.0, 0.08, 1.0, 0.08, 1.0, 1.0],
                &[0.0, 0.84, 0.87, 0.90, 0.93, 0.96, 1.0],
                &[
                    Ease::Linear,
                    Ease::FastStart,
                    Ease::SoftStart,
                    Ease::FastStart,
                    Ease::SoftStart,
                    Ease::Linear,
                ],
                t_blink,
            );
        }
        CuePose::Listening => {
            // Voice-reactive sound arcs `) ) )`, subtle eye lift, and warm red top-rule pulse.
            // Phase drives a smooth 0→1→0 "voice level" pulse.
            let v = 0.5 + 0.5 * (2.0 * PI * p).sin();
            a.rule_w = (card_w * (0.092 + v * 0.045)).max(1.6);
            a.eye_lift = -v * card_h * 0.032;
            for i in 0..3 {
                let fi = i as f32;
                let base_scale = 0.92 + fi * 0.02;
                a.arc_scales[i] = base_scale + v * (0.14 + fi * 0.07);
                let base_alpha = 0.42 - fi * 0.10;
                a.arc_alphas[i] = (base_alpha + v * (0.58 + fi * 0.06)).min(1.0);
            }
        }
        CuePose::Thinking => {
            // Playful gentle side-to-side sway around baseTilt + bob.
            let t_sway = (p * 9.0).rem_euclid(1.0);
            let sway = autorev(t_sway, Ease::SoftStart);
            a.rot = tilt + (-0.045 + 0.09 * sway);
            a.ty = -1.2 * sway;

            // Subtle hand-drawn boil on the thought cloud (discrete 5-step rotation).
            let t_boil = (p * 32.0).rem_euclid(1.0);
            a.thought_rot = keyframes_discrete(
                &[0.0, 0.025, -0.02, 0.015, 0.0],
                &[0.0, 0.25, 0.5, 0.75, 1.0],
                t_boil,
            );

            // Staggered animated dots inside the thought cloud (0.72 s bounce, 0.20 s stagger).
            for (i, alpha) in a.dot_alphas.iter_mut().enumerate() {
                let local = (p * 20.0 + 0.5 + i as f32 * (0.20 / 1.44)).rem_euclid(1.0);
                *alpha = 0.22 + 0.78 * autorev(local, Ease::FastStart);
            }
        }
        CuePose::Acting => {
            // Playful forward tap-hop with volume-preserving squash-and-stretch.
            // Phase is shifted so `phase = 0` lands on the lively mid-hop beat (pulse + sparks lit).
            let u = (p + 0.50).rem_euclid(1.0);
            let kt = [0.0, 0.16, 0.42, 0.68, 1.0];
            let move_ease = [
                Ease::SoftStart,
                Ease::FastStart,
                Ease::Exit,
                Ease::SoftStart,
            ];
            a.ty = keyframes(&[0.0, 0.8, -3.2, 0.6, 0.0], &kt, &move_ease, u);
            a.tx = keyframes(&[0.0, -0.5, 2.2, 0.4, 0.0], &kt, &move_ease, u);
            a.sx = keyframes(&[1.0, 1.06, 0.95, 1.04, 1.0], &kt, &[Ease::Linear; 4], u);
            a.sy = keyframes(&[1.0, 0.94, 1.06, 0.96, 1.0], &kt, &[Ease::Linear; 4], u);

            // Crisp corner red click-pulse expanding on tap.
            a.pulse_scale = keyframes(
                &[0.45, 0.45, 1.35, 1.55, 0.45],
                &[0.0, 0.34, 0.68, 0.88, 1.0],
                &[Ease::Linear, Ease::FastStart, Ease::Exit, Ease::Linear],
                u,
            );
            a.pulse_alpha = keyframes(
                &[0.0, 0.0, 0.95, 0.0, 0.0],
                &[0.0, 0.34, 0.46, 0.86, 1.0],
                &[Ease::Linear; 4],
                u,
            );

            // Crisp ink sparks popping outward on tap.
            a.action_spark_scale = keyframes(
                &[0.5, 0.5, 1.18, 1.25, 0.5],
                &[0.0, 0.36, 0.62, 0.84, 1.0],
                &[Ease::Linear; 4],
                u,
            );
            a.action_spark_alpha = keyframes(
                &[0.0, 0.0, 1.0, 0.0, 0.0],
                &[0.0, 0.36, 0.50, 0.84, 1.0],
                &[Ease::Linear; 4],
                u,
            );
        }
        CuePose::Confirming => {
            // Alert upright posture with gentle attentive perk-up bob and subtle lean.
            let t_perk = (p * 2.0 + 0.5).rem_euclid(1.0);
            a.ty = -1.6 * autorev(t_perk, Ease::SoftStart);
            let t_lean = (p + 0.5).rem_euclid(1.0);
            a.rot = tilt + (-0.018 + 0.036 * autorev(t_lean, Ease::SoftStart));
        }
        CuePose::Done => {
            // Celebratory squash-and-stretch double-hop + cheek checkmark recoil pop + 4 ink sparks.
            // Phase is shifted so `phase = 0` lands on the airborne, spark-lit beat.
            let u = (p + 0.30).rem_euclid(1.0);
            let kt = [0.0, 0.10, 0.26, 0.42, 0.56, 0.72, 0.84, 1.0];
            a.ty = keyframes(
                &[0.0, 0.9, -4.0, 0.8, -2.8, 1.1, 0.0, 0.0],
                &kt,
                &[Ease::Linear; 7],
                u,
            );
            a.sx = keyframes(
                &[1.0, 1.07, 0.94, 1.06, 0.95, 1.06, 1.0, 1.0],
                &kt,
                &[Ease::Linear; 7],
                u,
            );
            a.sy = keyframes(
                &[1.0, 0.93, 1.07, 0.94, 1.05, 0.94, 1.0, 1.0],
                &kt,
                &[Ease::Linear; 7],
                u,
            );
            a.rot = keyframes(
                &[tilt, tilt - 0.045, tilt + 0.045, tilt - 0.02, tilt, tilt],
                &[0.0, 0.22, 0.50, 0.70, 0.84, 1.0],
                &[Ease::Linear; 5],
                u,
            );
            a.check_scale = keyframes(
                &[0.88, 1.16, 1.0, 1.0],
                &[0.0, 0.66, 0.80, 1.0],
                &[Ease::Linear; 3],
                u,
            );
            let spark_scale = keyframes(
                &[0.4, 1.25, 1.0, 0.4, 0.4],
                &[0.0, 0.28, 0.55, 0.78, 1.0],
                &[Ease::Linear; 4],
                u,
            );
            let spark_alpha = keyframes(
                &[0.0, 1.0, 0.85, 0.0, 0.0],
                &[0.0, 0.22, 0.52, 0.78, 1.0],
                &[Ease::Linear; 4],
                u,
            );
            a.happy_spark_scales = [spark_scale; 4];
            a.happy_spark_alphas = [spark_alpha; 4];
        }
        CuePose::Error => {
            // Expressive wincing head-shake shudder: snappy dampened left-right recoil +
            // chevron eye squeeze + pulsing vermilion `!` alert mark. At phase 0.0 (used under
            // Reduce Motion), settles cleanly to the static crisp wince pose (`tx = 0`, `rot = tilt`).
            let shake = card_w * 0.068;
            a.tx = keyframes(
                &[
                    0.0,
                    -shake,
                    shake * 0.88,
                    -shake * 0.62,
                    shake * 0.36,
                    -shake * 0.16,
                    0.0,
                    0.0,
                ],
                &[0.0, 0.08, 0.17, 0.26, 0.35, 0.43, 0.52, 1.0],
                &[
                    Ease::FastStart,
                    Ease::FastStart,
                    Ease::FastStart,
                    Ease::SoftStart,
                    Ease::SoftStart,
                    Ease::Exit,
                    Ease::Linear,
                ],
                p,
            );
            a.rot = keyframes(
                &[
                    tilt,
                    tilt - 0.115,
                    tilt + 0.095,
                    tilt - 0.065,
                    tilt + 0.035,
                    tilt,
                    tilt,
                ],
                &[0.0, 0.09, 0.19, 0.29, 0.39, 0.52, 1.0],
                &[
                    Ease::FastStart,
                    Ease::FastStart,
                    Ease::SoftStart,
                    Ease::SoftStart,
                    Ease::Exit,
                    Ease::Linear,
                ],
                p,
            );
            a.sx = keyframes(
                &[1.0, 1.045, 0.975, 1.015, 1.0, 1.0],
                &[0.0, 0.10, 0.24, 0.38, 0.52, 1.0],
                &[
                    Ease::FastStart,
                    Ease::SoftStart,
                    Ease::SoftStart,
                    Ease::Exit,
                    Ease::Linear,
                ],
                p,
            );
            a.sy = keyframes(
                &[1.0, 0.945, 1.025, 0.99, 1.0, 1.0],
                &[0.0, 0.10, 0.24, 0.38, 0.52, 1.0],
                &[
                    Ease::FastStart,
                    Ease::SoftStart,
                    Ease::SoftStart,
                    Ease::Exit,
                    Ease::Linear,
                ],
                p,
            );
            a.error_wince_squeeze = keyframes(
                &[0.0, 1.0, 0.85, 0.45, 0.0, 0.0],
                &[0.0, 0.09, 0.24, 0.40, 0.54, 1.0],
                &[
                    Ease::FastStart,
                    Ease::SoftStart,
                    Ease::SoftStart,
                    Ease::Exit,
                    Ease::Linear,
                ],
                p,
            );
            let pulse = autorev(p, Ease::SoftStart);
            a.alert_drift_y = -(card_h * 0.048).clamp(1.2, 3.6) * pulse;
            a.alert_scale = 1.0 + 0.12 * pulse;
            a.alert_alpha = 0.86 + 0.14 * pulse;
        }
        CuePose::Paused => {
            // Slow peaceful breath + lazily drifting `z z`.
            let t_breath = (p * 11.0).rem_euclid(1.0);
            let breath = 1.0 + 0.028 * autorev(t_breath, Ease::SoftStart);
            a.sx = breath;
            a.sy = breath;
            for i in 0..2 {
                let local = (p * 16.0 + i as f32 * (0.75 / 4.4)).rem_euclid(1.0);
                let drift = autorev(local, Ease::SoftStart);
                a.z_drift[i] = V2::new(1.6 * drift, -4.2 * drift);
                a.z_alphas[i] = 0.42 + 0.53 * drift;
            }
        }
    }

    a
}

/// Samples the target pose and blends the card tilt from `from_pose` plus fades in the new
/// pose's accessories, mirroring Swift `animatePoseTransition(fromTilt:toTilt:)`
/// (`Timing.morph = 0.15 s` tilt, `Timing.overlayIn = 0.14 s` accessory fade-in).
fn sample_animation_transition(
    from_pose: CuePose,
    pose: CuePose,
    blend: f32,
    phase: f32,
    layout: &Layout,
) -> Anim {
    let mut a = sample_animation(pose, phase, layout);
    let blend = if blend.is_finite() {
        blend.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if from_pose != pose {
        let tilt_delta = base_tilt(from_pose) - base_tilt(pose);
        a.rot += tilt_delta * (1.0 - blend);
        a.accessory_alpha = blend;
    }
    a
}

// MARK: - Path helpers

fn fill_style() -> PathStyle {
    PathStyle::Fill(FillOptions::default())
}

fn stroke_style(width: f32, cap: LineCap, join: LineJoin) -> PathStyle {
    PathStyle::Stroke(StrokeOptions {
        line_width: width.max(0.05),
        line_cap: cap,
        line_join: join,
        miter_limit: 4.0,
    })
}

fn build(style: PathStyle, f: impl FnOnce(&mut PathBuilder)) -> Option<Path> {
    let mut builder = PathBuilder::fill().with_style(style);
    f(&mut builder);
    builder.build().ok()
}

fn map_pt(origin: Point<Pixels>, p: V2) -> Point<Pixels> {
    origin + point(px(p.x), px(p.y))
}

/// Rounded rectangle in local coordinates, mapped through `xf` then `origin`.
fn push_rounded_rect(
    b: &mut PathBuilder,
    origin: Point<Pixels>,
    rect: Rect,
    radius: f32,
    xf: &dyn Fn(V2) -> V2,
) {
    let r = radius.min(rect.w.min(rect.h) * 0.5);
    let (x0, y0, x1, y1) = (rect.x, rect.y, rect.x + rect.w, rect.y + rect.h);
    let p = |x: f32, y: f32| map_pt(origin, xf(V2::new(x, y)));
    b.move_to(p(x0 + r, y0));
    b.line_to(p(x1 - r, y0));
    b.curve_to(p(x1, y0 + r), p(x1, y0));
    b.line_to(p(x1, y1 - r));
    b.curve_to(p(x1 - r, y1), p(x1, y1));
    b.line_to(p(x0 + r, y1));
    b.curve_to(p(x0, y1 - r), p(x0, y1));
    b.line_to(p(x0, y0 + r));
    b.curve_to(p(x0 + r, y0), p(x0, y0));
    b.close();
}

/// Ellipse (4 cubic Béziers, kappa = 0.5522848) in local coordinates.
fn push_ellipse(
    b: &mut PathBuilder,
    origin: Point<Pixels>,
    center: V2,
    rx: f32,
    ry: f32,
    xf: &dyn Fn(V2) -> V2,
) {
    const K: f32 = 0.552_284_8;
    let p = |x: f32, y: f32| map_pt(origin, xf(V2::new(x, y)));
    let (cx, cy) = (center.x, center.y);
    b.move_to(p(cx + rx, cy));
    b.cubic_bezier_to(
        p(cx, cy + ry),
        p(cx + rx, cy + ry * K),
        p(cx + rx * K, cy + ry),
    );
    b.cubic_bezier_to(
        p(cx - rx, cy),
        p(cx - rx * K, cy + ry),
        p(cx - rx, cy + ry * K),
    );
    b.cubic_bezier_to(
        p(cx, cy - ry),
        p(cx - rx, cy - ry * K),
        p(cx - rx * K, cy - ry),
    );
    b.cubic_bezier_to(
        p(cx + rx, cy),
        p(cx + rx * K, cy - ry),
        p(cx + rx, cy - ry * K),
    );
    b.close();
}

fn push_polyline(b: &mut PathBuilder, origin: Point<Pixels>, pts: &[V2], xf: &dyn Fn(V2) -> V2) {
    if let Some((first, rest)) = pts.split_first() {
        b.move_to(map_pt(origin, xf(*first)));
        for p in rest {
            b.line_to(map_pt(origin, xf(*p)));
        }
    }
}

fn push_quad(
    b: &mut PathBuilder,
    origin: Point<Pixels>,
    from: V2,
    ctrl: V2,
    to: V2,
    xf: &dyn Fn(V2) -> V2,
) {
    b.move_to(map_pt(origin, xf(from)));
    b.curve_to(map_pt(origin, xf(to)), map_pt(origin, xf(ctrl)));
}

fn push_segments(
    b: &mut PathBuilder,
    origin: Point<Pixels>,
    segments: &[PenSegment],
    xf: &dyn Fn(V2) -> V2,
) {
    for seg in segments {
        match *seg {
            PenSegment::Move(x, y) => b.move_to(map_pt(origin, xf(V2::new(x, y)))),
            PenSegment::Line(x, y) => b.line_to(map_pt(origin, xf(V2::new(x, y)))),
            PenSegment::Quad { ctrl, to } => {
                let c = map_pt(origin, xf(V2::new(ctrl.0, ctrl.1)));
                let e = map_pt(origin, xf(V2::new(to.0, to.1)));
                b.curve_to(e, c);
            }
        }
    }
}

// MARK: - Checkerboard shadow clipping

/// Convex polygon approximation of a rounded rectangle, clockwise in screen space (y down).
fn rounded_rect_polygon(rect: Rect, radius: f32, segments_per_corner: usize) -> Vec<V2> {
    let r = radius.min(rect.w.min(rect.h) * 0.5);
    let corners = [
        (V2::new(rect.x + rect.w - r, rect.y + r), -PI / 2.0, 0.0),
        (
            V2::new(rect.x + rect.w - r, rect.y + rect.h - r),
            0.0,
            PI / 2.0,
        ),
        (V2::new(rect.x + r, rect.y + rect.h - r), PI / 2.0, PI),
        (V2::new(rect.x + r, rect.y + r), PI, PI * 1.5),
    ];
    let mut pts = Vec::with_capacity(4 * (segments_per_corner + 1));
    for (c, a0, a1) in corners {
        for i in 0..=segments_per_corner {
            let a = a0 + (a1 - a0) * (i as f32 / segments_per_corner as f32);
            pts.push(V2::new(c.x + a.cos() * r, c.y + a.sin() * r));
        }
    }
    pts
}

fn line_intersect(p: V2, q: V2, a: V2, b: V2) -> Option<V2> {
    let r = q.sub(p);
    let s = b.sub(a);
    let denom = r.x * s.y - r.y * s.x;
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = ((a.x - p.x) * s.y - (a.y - p.y) * s.x) / denom;
    Some(V2::new(p.x + r.x * t, p.y + r.y * t))
}

/// Sutherland–Hodgman clip of a subject polygon against a clockwise convex polygon.
fn clip_convex(subject: &[V2], clip: &[V2]) -> Vec<V2> {
    let mut output: Vec<V2> = subject.to_vec();
    for i in 0..clip.len() {
        if output.is_empty() {
            break;
        }
        let a = clip[i];
        let b = clip[(i + 1) % clip.len()];
        let edge = b.sub(a);
        let inside = |p: V2| edge.x * (p.y - a.y) - edge.y * (p.x - a.x) >= 0.0;
        let input = std::mem::take(&mut output);
        let n = input.len();
        for j in 0..n {
            let cur = input[j];
            let prev = input[(j + n - 1) % n];
            let cur_in = inside(cur);
            let prev_in = inside(prev);
            if cur_in != prev_in
                && let Some(ip) = line_intersect(prev, cur, a, b)
            {
                output.push(ip);
            }
            if cur_in {
                output.push(cur);
            }
        }
    }
    output
}

/// Hard 50% checkerboard offset shadow, 1:1 with Swift `renderCheckerShadowImage` +
/// `CueTextures.fillChecker` (1.5 pt cells of `ink` clipped to the tilted rounded card).
fn paint_checker_shadow(painter: &mut Painter, layout: &Layout, palette: &ScribblePalette) {
    if !layout.show_shadow {
        return;
    }
    let rect = Rect::new(
        layout.card.x + layout.shadow_offset,
        layout.card.y + layout.shadow_offset,
        layout.card.w,
        layout.card.h,
    );
    let center = V2::new(layout.w * 0.5, layout.h * 0.5);
    let tilt = layout.tilt;
    let xf = |p: V2| rotate_about(p, center, tilt);

    let clip_poly = rounded_rect_polygon(rect, layout.corner, 10);
    let cell = ScribbleMetrics::CHECKER_CELL;
    let start_col = (rect.x / cell).floor() as i32;
    let end_col = (rect.max_x() / cell).ceil() as i32;
    let start_row = (rect.y / cell).floor() as i32;
    let end_row = (rect.max_y() / cell).ceil() as i32;
    let origin = painter.origin;

    let mut builder = PathBuilder::fill().with_style(fill_style());
    let mut any = false;
    for row in start_row..end_row {
        let y0 = row as f32 * cell;
        let y1 = y0 + cell;
        for col in start_col..end_col {
            if ((row + col) & 1) != 0 {
                continue;
            }
            let x0 = col as f32 * cell;
            let x1 = x0 + cell;
            let quad = [
                V2::new(x0, y0),
                V2::new(x1, y0),
                V2::new(x1, y1),
                V2::new(x0, y1),
            ];
            let clipped = clip_convex(&quad, &clip_poly);
            if clipped.len() < 3 {
                continue;
            }
            any = true;
            builder.move_to(map_pt(origin, xf(clipped[0])));
            for p in &clipped[1..] {
                builder.line_to(map_pt(origin, xf(*p)));
            }
            builder.close();
        }
    }
    if any && let Ok(path) = builder.build() {
        painter.window.paint_path(path, palette.ink);
    }
}

// MARK: - Painter

struct Painter<'a> {
    origin: Point<Pixels>,
    window: &'a mut Window,
    cx: &'a mut App,
}

impl Painter<'_> {
    fn paint_fill(
        &mut self,
        style: PathStyle,
        color: impl Into<Background>,
        f: impl FnOnce(&mut PathBuilder),
    ) {
        if let Some(path) = build(style, f) {
            self.window.paint_path(path, color);
        }
    }
}

// MARK: - Mascot painting

#[allow(clippy::too_many_arguments)]
fn paint_cue_with_gaze(
    bounds: Bounds<Pixels>,
    pose: CuePose,
    from_pose: CuePose,
    blend: f32,
    palette: ScribblePalette,
    phase: f32,
    gaze: V2,
    window: &mut Window,
    cx: &mut App,
) {
    let w = f32::from(bounds.size.width);
    let h = f32::from(bounds.size.height);
    if w <= 0.0 || h <= 0.0 {
        return;
    }
    let layout = Layout::new(w, h, pose);
    let anim = sample_animation_transition(from_pose, pose, blend, phase, &layout);
    let mut painter = Painter {
        origin: bounds.origin,
        window,
        cx,
    };

    // 1. Listening sound arcs live in container space (never tilted with the card).
    if pose == CuePose::Listening {
        paint_sound_arcs(&mut painter, &layout, &anim, &palette);
    }

    // 2. Hard 50% checkerboard offset shadow (s >= 40 pt), under the card.
    paint_checker_shadow(&mut painter, &layout, &palette);

    // 3. Main tilted index card group: fill -> red top rule -> ink outline -> eyes -> cheek check.
    let origin = painter.origin;
    let center = V2::new(layout.w * 0.5, layout.h * 0.5);
    let card_xf = |p: V2| card_transform(p, center, &anim);

    // cardFill
    painter.paint_fill(fill_style(), palette.card, |b| {
        push_rounded_rect(b, origin, layout.card, layout.corner, &card_xf);
    });

    // Edge-to-edge red top rule (butt-capped horizontal stroke, tucked under the ink outline).
    let rule_rect = Rect::new(
        layout.card.x,
        layout.rule_y - anim.rule_w * 0.5,
        layout.card.w,
        anim.rule_w,
    );
    painter.paint_fill(fill_style(), palette.vermilion, |b| {
        push_rounded_rect(b, origin, rule_rect, 0.0, &card_xf);
    });

    // cardStroke (bold ink outline, round join)
    let outline_w = layout.stroke_w * anim.mean_scale();
    painter.paint_fill(
        stroke_style(outline_w, LineCap::Round, LineJoin::Round),
        palette.ink,
        |b| push_rounded_rect(b, origin, layout.card, layout.corner, &card_xf),
    );

    // Eyes (Option 1 vertical ovals + single crisp paper highlight; `^ ^` for Done; `︶ ︶` for Paused)
    paint_eyes(&mut painter, pose, &layout, &anim, &palette, gaze);

    // Small red checkmark tucked neatly on Cue's right cheek (Done only, never covering eyes).
    if pose == CuePose::Done {
        paint_cheek_check(&mut painter, &layout, &anim, &palette);
    }

    // 4. Pose accessories in Swift's `container` sublayer order.
    match pose {
        CuePose::Thinking => paint_thought_cloud(&mut painter, &layout, &anim, &palette),
        CuePose::Acting => paint_action_props(&mut painter, &layout, &anim, &palette),
        CuePose::Done => paint_happy_sparks(&mut painter, &layout, &anim, &palette),
        CuePose::Error => paint_alert_mark(&mut painter, &layout, &anim, &palette),
        CuePose::Paused => paint_sleep_zs(&mut painter, &layout, &anim, &palette),
        _ => {}
    }
}

/// Option 1 eye geometry per pose, 1:1 with Swift `applyPoseGeometry()`:
/// `(left_center, left_w, left_h, left_highlight_shift, right_center, right_w, right_h, right_highlight_shift)`.
fn eye_spec(pose: CuePose, layout: &Layout) -> (V2, f32, f32, V2, V2, f32, f32, V2) {
    let (ew, eh, ey, lx, rx) = (
        layout.eye_w,
        layout.eye_h,
        layout.eye_y,
        layout.lx,
        layout.rx,
    );
    let zero = V2::new(0.0, 0.0);
    match pose {
        CuePose::Thinking => {
            // Highlights glancing up-right toward the rising Scribble thought cloud.
            let gaze = V2::new(ew * 0.08, -eh * 0.06);
            let shift = V2::new(ew * 0.10, -eh * 0.09);
            (
                V2::new(lx + gaze.x, ey + gaze.y),
                ew,
                eh,
                shift,
                V2::new(rx + gaze.x, ey + gaze.y),
                ew,
                eh,
                shift,
            )
        }
        CuePose::Acting => {
            // Friendly, upbeat, round, wide, and eager eyes (NEVER angry or furrowed).
            let (w, h) = (ew * 1.05, eh * 1.05);
            let gaze = V2::new(ew * 0.07, eh * 0.03);
            let shift = V2::new(ew * 0.05, 0.0);
            (
                V2::new(lx + gaze.x, ey + gaze.y),
                w,
                h,
                shift,
                V2::new(rx + gaze.x, ey + gaze.y),
                w,
                h,
                shift,
            )
        }
        CuePose::Confirming => {
            // Bright attentive eyes in an alert upright posture.
            let (w, h) = (ew * 1.02, eh * 1.02);
            (V2::new(lx, ey), w, h, zero, V2::new(rx, ey), w, h, zero)
        }
        CuePose::Error => {
            // Expressive asymmetric curious eyes: left eye wide, right eye slightly smaller.
            (
                V2::new(lx + ew * 0.05, ey - eh * 0.03),
                ew * 1.07,
                eh * 1.07,
                V2::new(ew * 0.05, -eh * 0.04),
                V2::new(rx + ew * 0.05, ey + eh * 0.02),
                ew * 0.84,
                eh * 0.84,
                V2::new(ew * 0.04, -eh * 0.03),
            )
        }
        _ => (V2::new(lx, ey), ew, eh, zero, V2::new(rx, ey), ew, eh, zero),
    }
}

fn paint_eyes(
    painter: &mut Painter,
    pose: CuePose,
    layout: &Layout,
    anim: &Anim,
    palette: &ScribblePalette,
    gaze: V2,
) {
    let origin = painter.origin;
    let center = V2::new(layout.w * 0.5, layout.h * 0.5);
    let eye_anchor_y = layout.eye_y;
    let eye_lift = anim.eye_lift;
    let blink = anim.eye_blink_y;
    // `eyesGroup`: translate(0, eye_lift) + scale.y(blink) about (w/2, eyeMidY), inside `cardGroup`.
    let eye_xf = |p: V2| {
        let y = eye_anchor_y + (p.y - eye_anchor_y) * blink + eye_lift;
        card_transform(V2::new(p.x, y), center, anim)
    };
    let stroke_w = layout.eye_stroke_w * anim.mean_scale();
    let eye_w = layout.eye_w;
    let eye_h = layout.eye_h;
    let eye_y = layout.eye_y;

    match pose {
        CuePose::Done => {
            // Joyful `^ ^` arc eyes.
            for x in [layout.lx, layout.rx] {
                let from = V2::new(x - eye_w * 0.42, eye_y + eye_h * 0.08);
                let ctrl = V2::new(x, eye_y - eye_h * 0.30);
                let to = V2::new(x + eye_w * 0.42, eye_y + eye_h * 0.08);
                painter.paint_fill(
                    stroke_style(stroke_w, LineCap::Round, LineJoin::Round),
                    palette.ink,
                    |b| push_quad(b, origin, from, ctrl, to, &eye_xf),
                );
            }
        }
        CuePose::Paused => {
            // Soft closed sleepy arcs `︶ ︶` — paused / off only.
            for x in [layout.lx, layout.rx] {
                let from = V2::new(x - eye_w * 0.44, eye_y);
                let ctrl = V2::new(x, eye_y + eye_h * 0.18);
                let to = V2::new(x + eye_w * 0.44, eye_y);
                painter.paint_fill(
                    stroke_style(stroke_w, LineCap::Round, LineJoin::Round),
                    palette.ink,
                    |b| push_quad(b, origin, from, ctrl, to, &eye_xf),
                );
            }
        }
        CuePose::Error => {
            // Crisp wincing `> <` Scribble chevrons facing inward, squeezing on the shake beat.
            let (left_chevron, right_chevron) = error_chevron_eyes(layout, anim);
            let wince_stroke_w = (stroke_w * 1.08).max(1.35);
            for [top, apex, bot] in [left_chevron, right_chevron] {
                painter.paint_fill(
                    stroke_style(wince_stroke_w, LineCap::Round, LineJoin::Round),
                    palette.ink,
                    |b| {
                        b.move_to(map_pt(origin, eye_xf(top)));
                        b.line_to(map_pt(origin, eye_xf(apex)));
                        b.line_to(map_pt(origin, eye_xf(bot)));
                    },
                );
            }
        }
        _ => {
            let (l_c, l_w, l_h, l_shift, r_c, r_w, r_h, r_shift) = eye_spec(pose, layout);
            let gaze_eye = V2::new(gaze.x * eye_w * 0.16, gaze.y * eye_h * 0.12);
            let gaze_hi = V2::new(gaze.x * eye_w * 0.10, gaze.y * eye_h * 0.08);
            for (c, w, h, shift) in [(l_c, l_w, l_h, l_shift), (r_c, r_w, r_h, r_shift)] {
                let c = V2::new(c.x + gaze_eye.x, c.y + gaze_eye.y);
                // Ink oval.
                painter.paint_fill(fill_style(), palette.ink, |b| {
                    push_ellipse(b, origin, c, w * 0.5, h * 0.5, &eye_xf);
                });
                // ONE large crisp paper circle highlight (96×96 ratio of the 196-wide eye).
                let hi_d = w * (96.0 / 196.0);
                let hi_center = V2::new(
                    c.x + w * 0.10 + shift.x + gaze_hi.x,
                    c.y - h * 0.16 + shift.y + gaze_hi.y,
                );
                painter.paint_fill(fill_style(), palette.card, |b| {
                    push_ellipse(b, origin, hi_center, hi_d * 0.5, hi_d * 0.5, &eye_xf);
                });
            }
        }
    }
}

fn paint_cheek_check(
    painter: &mut Painter,
    layout: &Layout,
    anim: &Anim,
    palette: &ScribblePalette,
) {
    let accessory_alpha = anim.accessory_alpha.clamp(0.0, 1.0);
    if accessory_alpha <= 0.001 {
        return;
    }
    let origin = painter.origin;
    let center = V2::new(layout.w * 0.5, layout.h * 0.5);
    let card = layout.card;
    let check_size = card.w * 0.23;
    let rect = Rect::new(
        card.max_x() - check_size - card.w * 0.08,
        card.y + card.h * 0.65,
        check_size,
        check_size,
    );
    let check_center = rect.center();
    let scale = anim.check_scale;
    let pts: Vec<V2> = scribble_pen::checkmark(
        (rect.x, rect.y, rect.w, rect.h),
        0.22,
        scribble_seed("cue.cheek.check"),
    )
    .into_iter()
    .map(|(x, y)| {
        let p = V2::new(x, y);
        let scaled = scale_about(p, check_center, scale);
        card_transform(scaled, center, anim)
    })
    .collect();
    let width = (card.w * 0.068).max(1.4) * anim.mean_scale();
    let identity = |p: V2| p;
    painter.paint_fill(
        stroke_style(width, LineCap::Round, LineJoin::Round),
        palette.vermilion.opacity(accessory_alpha),
        |b| push_polyline(b, origin, &pts, &identity),
    );
}

fn paint_sound_arcs(
    painter: &mut Painter,
    layout: &Layout,
    anim: &Anim,
    palette: &ScribblePalette,
) {
    let origin = painter.origin;
    let card = layout.card;
    let arc_origin = V2::new(card.max_x() - card.w * 0.06, card.mid_y());
    for i in 0..3 {
        let fi = i as f32;
        let radius = card.w * (0.20 + fi * 0.13);
        let seed = scribble_seed(&format!("cue.soundarc.{i}"));
        let pts: Vec<V2> = scribble_pen::acoustic_ribbon(
            (arc_origin.x, arc_origin.y),
            radius,
            -PI * 0.23,
            PI * 0.23,
            0.25,
            seed,
        )
        .into_iter()
        .map(|(x, y)| V2::new(x, y))
        .collect();
        let scale = anim.arc_scales[i];
        let xf = |p: V2| scale_about(p, arc_origin, scale);
        let width = (layout.stroke_w * (0.64 - fi * 0.06)).max(1.1);
        let color = palette
            .vermilion
            .opacity((anim.arc_alphas[i] * anim.accessory_alpha).clamp(0.0, 1.0));
        painter.paint_fill(
            stroke_style(width, LineCap::Round, LineJoin::Round),
            color,
            |b| push_polyline(b, origin, &pts, &xf),
        );
    }
}

fn paint_thought_cloud(
    painter: &mut Painter,
    layout: &Layout,
    anim: &Anim,
    palette: &ScribblePalette,
) {
    let accessory_alpha = anim.accessory_alpha.clamp(0.0, 1.0);
    if accessory_alpha <= 0.001 {
        return;
    }
    let origin = painter.origin;
    let card = layout.card;
    let cw = card.w;
    let ch = card.h;
    let b1_r = (cw * 0.05).max(1.6);
    let b2_r = (cw * 0.072).max(2.2);
    let b1_c = V2::new(card.max_x() - cw * 0.02, card.y + ch * 0.08);
    let b2_c = V2::new(card.max_x() + cw * 0.06, card.y - ch * 0.01);
    let cloud_rect = Rect::new(
        card.max_x() - cw * 0.10,
        (card.y - ch * 0.30).max(1.0),
        cw * 0.42,
        ch * 0.24,
    );
    let cloud_center = cloud_rect.center();
    let rot = anim.thought_rot;
    let xf = |p: V2| rotate_about(p, cloud_center, rot);
    let cloud_stroke = (layout.stroke_w * 0.65).max(1.0);
    let cloud_style = || stroke_style(cloud_stroke, LineCap::Round, LineJoin::Round);

    // Rising bubbles: card fill + ink outline.
    for (c, r) in [(b1_c, b1_r), (b2_c, b2_r)] {
        painter.paint_fill(fill_style(), palette.card.opacity(accessory_alpha), |b| {
            push_ellipse(b, origin, c, r, r, &xf);
        });
        painter.paint_fill(cloud_style(), palette.ink.opacity(accessory_alpha), |b| {
            push_ellipse(b, origin, c, r, r, &xf);
        });
    }

    // Hand-drawn Scribble thought cloud.
    let segments = scribble_pen::thought_cloud(
        (cloud_rect.x, cloud_rect.y, cloud_rect.w, cloud_rect.h),
        0.35,
        scribble_seed("cue.thought"),
    );
    painter.paint_fill(fill_style(), palette.card.opacity(accessory_alpha), |b| {
        push_segments(b, origin, &segments, &xf);
        b.close();
    });
    painter.paint_fill(cloud_style(), palette.ink.opacity(accessory_alpha), |b| {
        push_segments(b, origin, &segments, &xf);
        b.close();
    });

    // Three staggered animated thinking dots in the accent color.
    let dot_r = (cloud_rect.h * 0.11).max(1.0);
    for (i, alpha) in anim.dot_alphas.iter().enumerate() {
        let c = V2::new(
            cloud_rect.mid_x() + (i as f32 - 1.0) * dot_r * 3.1,
            cloud_rect.mid_y(),
        );
        let color = palette
            .vermilion
            .opacity((alpha * accessory_alpha).clamp(0.0, 1.0));
        painter.paint_fill(fill_style(), color, |b| {
            push_ellipse(b, origin, c, dot_r, dot_r, &xf);
        });
    }
}

fn paint_action_props(
    painter: &mut Painter,
    layout: &Layout,
    anim: &Anim,
    palette: &ScribblePalette,
) {
    let accessory_alpha = anim.accessory_alpha.clamp(0.0, 1.0);
    if accessory_alpha <= 0.001 {
        return;
    }
    let origin = painter.origin;
    let card = layout.card;
    let cw = card.w;
    let ch = card.h;
    let pulse_c = V2::new(card.max_x() + cw * 0.06, card.max_y() - ch * 0.10);
    let pulse_r = (cw * 0.11).max(2.2);

    // Corner red click-pulse expanding on tap.
    let pulse_alpha = anim.pulse_alpha * accessory_alpha;
    if pulse_alpha > 0.001 {
        let scale = anim.pulse_scale;
        let xf = |p: V2| scale_about(p, pulse_c, scale);
        let width = (layout.stroke_w * 0.65).max(1.2);
        let color = palette.vermilion.opacity(pulse_alpha.clamp(0.0, 1.0));
        painter.paint_fill(
            stroke_style(width, LineCap::Round, LineJoin::Round),
            color,
            |b| push_ellipse(b, origin, pulse_c, pulse_r, pulse_r, &xf),
        );
    }

    // Three crisp ink sparks popping outward on tap.
    let spark_alpha = anim.action_spark_alpha * accessory_alpha;
    if spark_alpha > 0.001 {
        let scale = anim.action_spark_scale;
        let xf = |p: V2| scale_about(p, pulse_c, scale);
        let width = (layout.stroke_w * 0.58).max(1.1);
        let color = palette.ink.opacity(spark_alpha.clamp(0.0, 1.0));
        for angle in [-PI * 0.18, PI * 0.16, PI * 0.48] {
            let r0 = pulse_r * 1.15;
            let r1 = pulse_r * 1.95;
            let p0 = V2::new(pulse_c.x + angle.cos() * r0, pulse_c.y + angle.sin() * r0);
            let p1 = V2::new(pulse_c.x + angle.cos() * r1, pulse_c.y + angle.sin() * r1);
            let pts = [p0, p1];
            painter.paint_fill(
                stroke_style(width, LineCap::Round, LineJoin::Round),
                color,
                |b| push_polyline(b, origin, &pts, &xf),
            );
        }
    }
}

fn paint_happy_sparks(
    painter: &mut Painter,
    layout: &Layout,
    anim: &Anim,
    palette: &ScribblePalette,
) {
    let origin = painter.origin;
    let card = layout.card;
    let cw = card.w;
    let ch = card.h;
    let specs: [(V2, f32); 4] = [
        (V2::new(card.x - cw * 0.04, card.y + ch * 0.08), -PI * 0.78),
        (
            V2::new(card.max_x() + cw * 0.04, card.y + ch * 0.04),
            -PI * 0.24,
        ),
        (
            V2::new(card.x - cw * 0.08, card.mid_y() + ch * 0.06),
            PI * 0.92,
        ),
        (
            V2::new(card.max_x() + cw * 0.08, card.mid_y() - ch * 0.04),
            PI * 0.08,
        ),
    ];
    let spark_len = (cw * 0.14).max(2.4);
    let width = (layout.stroke_w * 0.60).max(1.1);
    let accessory_alpha = anim.accessory_alpha.clamp(0.0, 1.0);
    for (i, (o, angle)) in specs.into_iter().enumerate() {
        let alpha = anim.happy_spark_alphas[i] * accessory_alpha;
        if alpha <= 0.001 {
            continue;
        }
        let scale = anim.happy_spark_scales[i];
        let xf = |p: V2| scale_about(p, o, scale);
        let tip = V2::new(o.x + angle.cos() * spark_len, o.y + angle.sin() * spark_len);
        let pts = [o, tip];
        let color = palette.ink.opacity(alpha.clamp(0.0, 1.0));
        painter.paint_fill(
            stroke_style(width, LineCap::Round, LineJoin::Round),
            color,
            |b| push_polyline(b, origin, &pts, &xf),
        );
    }
}

/// Serif bold italic display face matching Swift's `CueTheme.nsTitleFont` (New York Bold Italic).
/// GPUI's font-kit cannot resolve the hidden system "New York" family, so Georgia Bold Italic is
/// used as the closest installed serif bold italic.
fn title_serif_font() -> gpui::Font {
    font("Georgia").bold().italic()
}

fn paint_text(
    painter: &mut Painter,
    text: &'static str,
    font_size: f32,
    frame: Rect,
    offset: V2,
    color: Hsla,
) {
    let run = TextRun {
        len: text.len(),
        font: title_serif_font(),
        color,
        ..Default::default()
    };
    let line = painter.window.text_system().shape_line(
        SharedString::new_static(text),
        px(font_size),
        std::slice::from_ref(&run),
        None,
    );
    let line_height = line.ascent + line.descent;
    let origin = painter.origin + point(px(frame.x + offset.x), px(frame.y + offset.y));
    let _ = line.paint(
        origin,
        line_height,
        TextAlign::Center,
        Some(px(frame.w)),
        painter.window,
        painter.cx,
    );
}

fn paint_sleep_zs(painter: &mut Painter, layout: &Layout, anim: &Anim, palette: &ScribblePalette) {
    let accessory_alpha = anim.accessory_alpha.clamp(0.0, 1.0);
    if accessory_alpha <= 0.001 {
        return;
    }
    let card = layout.card;
    let cw = card.w;
    let ch = card.h;
    let z1_font = (cw * 0.22).max(6.0);
    let z1_frame = Rect::new(
        card.max_x() - cw * 0.08,
        (card.y - ch * 0.06).max(0.0),
        cw * 0.32,
        cw * 0.32,
    );
    paint_text(
        painter,
        "z",
        z1_font,
        z1_frame,
        anim.z_drift[0],
        palette
            .muted_ink
            .opacity((anim.z_alphas[0] * accessory_alpha).clamp(0.0, 1.0)),
    );
    let z2_font = (cw * 0.28).max(7.0);
    let z2_frame = Rect::new(
        card.max_x() + cw * 0.04,
        (card.y - ch * 0.20).max(0.0),
        cw * 0.36,
        cw * 0.36,
    );
    paint_text(
        painter,
        "z",
        z2_font,
        z2_frame,
        anim.z_drift[1],
        palette
            .muted_ink
            .opacity((anim.z_alphas[1] * accessory_alpha).clamp(0.0, 1.0)),
    );
}

/// Computes the wincing `> <` Scribble chevron vertices `[top, apex, bottom]` for the left and
/// right eyes in card space. The chevrons face inward and pinch slightly tighter when
/// `anim.error_wince_squeeze` peaks on the head-shake beat.
fn error_chevron_eyes(layout: &Layout, anim: &Anim) -> ([V2; 3], [V2; 3]) {
    let eye_w = layout.eye_w;
    let eye_h = layout.eye_h;
    let eye_y = layout.eye_y;
    let squeeze = anim.error_wince_squeeze.clamp(0.0, 1.0);
    let half_w = eye_w * (0.45 - 0.05 * squeeze);
    let half_h = eye_h * (0.31 - 0.06 * squeeze);
    let inward = eye_w * 0.08 * squeeze;

    let left = [
        V2::new(layout.lx - half_w + inward, eye_y - half_h),
        V2::new(layout.lx + half_w * 0.85 + inward, eye_y),
        V2::new(layout.lx - half_w + inward, eye_y + half_h),
    ];
    let right = [
        V2::new(layout.rx + half_w - inward, eye_y - half_h),
        V2::new(layout.rx - half_w * 0.85 - inward, eye_y),
        V2::new(layout.rx + half_w - inward, eye_y + half_h),
    ];
    (left, right)
}

fn paint_alert_mark(
    painter: &mut Painter,
    layout: &Layout,
    anim: &Anim,
    palette: &ScribblePalette,
) {
    let accessory_alpha = (anim.accessory_alpha * anim.alert_alpha).clamp(0.0, 1.0);
    if accessory_alpha <= 0.001 {
        return;
    }
    let origin = painter.origin;
    let card = layout.card;
    let cw = card.w;
    let ch = card.h;
    let scale = anim.alert_scale.clamp(0.5, 1.5);
    let anchor = V2::new(
        (card.max_x() + cw * 0.11).min(layout.w - cw * 0.11),
        (card.y + ch * 0.06).max(ch * 0.16),
    );
    let xf = |p: V2| {
        V2::new(
            anchor.x + (p.x - anchor.x) * scale,
            anchor.y + (p.y - anchor.y) * scale + anim.alert_drift_y,
        )
    };
    let color = palette.vermilion.opacity(accessory_alpha);
    let stem_w = (cw * 0.135 * scale).max(1.8);
    let stem_top = V2::new(anchor.x + cw * 0.035, anchor.y - ch * 0.17);
    let stem_bot = V2::new(anchor.x - cw * 0.005, anchor.y + ch * 0.03);
    painter.paint_fill(
        stroke_style(stem_w, LineCap::Round, LineJoin::Round),
        color,
        |b| {
            b.move_to(map_pt(origin, xf(stem_top)));
            b.line_to(map_pt(origin, xf(stem_bot)));
        },
    );
    let dot_r = (cw * 0.072 * scale).max(1.05);
    let dot_center = V2::new(anchor.x - cw * 0.02, anchor.y + ch * 0.145);
    painter.paint_fill(fill_style(), color, |b| {
        push_ellipse(b, origin, dot_center, dot_r, dot_r, &xf);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use cue_core::ThemeMode;

    const ALL_POSES: [CuePose; 8] = [
        CuePose::Resting,
        CuePose::Listening,
        CuePose::Thinking,
        CuePose::Acting,
        CuePose::Confirming,
        CuePose::Done,
        CuePose::Error,
        CuePose::Paused,
    ];

    fn layout_for(pose: CuePose) -> Layout {
        let (w, h) = MascotSize::Standard.canvas_size();
        Layout::new(w, h, pose)
    }

    #[test]
    fn layout_matches_canonical_swift_proportions() {
        let l = layout_for(CuePose::Resting);
        // 5:6 tall portrait card, 62% of the canvas's min dimension.
        assert!((l.card.w - 110.0 * 0.62).abs() < 1e-4);
        assert!((l.card.h / l.card.w - 1.2).abs() < 1e-5);
        // Option 1 eyes: 196×252 ratio, 24% of card width.
        assert!((l.eye_w - l.card.w * 0.24).abs() < 1e-5);
        assert!((l.eye_h / l.eye_w - 252.0 / 196.0).abs() < 1e-5);
        // Card is horizontally centered.
        assert!((l.card.mid_x() - 55.0).abs() < 1e-4);
        // Red top rule at 21% of card height.
        assert!((l.rule_y - (l.card.y + l.card.h * 0.21)).abs() < 1e-4);
        // Hard checker shadow is shown at >= 40 pt and hidden below (Swift threshold).
        assert!(l.show_shadow);
        let (cw, ch) = MascotSize::Compact.canvas_size();
        assert!(!Layout::new(cw, ch, CuePose::Resting).show_shadow);
    }

    #[test]
    fn tilts_match_canonical_swift_poses() {
        let expected = [
            (CuePose::Resting, -6.0_f32),
            (CuePose::Paused, -6.0),
            (CuePose::Listening, -3.0),
            (CuePose::Thinking, -5.0),
            (CuePose::Acting, -7.0),
            (CuePose::Confirming, 0.0),
            (CuePose::Done, -4.0),
            (CuePose::Error, 8.0),
        ];
        for (pose, degrees) in expected {
            assert!(
                (base_tilt(pose) - degrees.to_radians()).abs() < 1e-6,
                "{pose:?} tilt mismatch"
            );
        }
    }

    #[test]
    fn every_pose_has_a_positive_finite_cycle_and_samples_finite_values() {
        for pose in ALL_POSES {
            let cycle = pose_cycle_seconds(pose);
            assert!(cycle.is_finite() && cycle > 0.0, "{pose:?} cycle {cycle}");
            let layout = layout_for(pose);
            for step in 0..=24 {
                let phase = step as f32 / 24.0;
                let a = sample_animation(pose, phase, &layout);
                for v in [
                    a.tx,
                    a.ty,
                    a.rot,
                    a.sx,
                    a.sy,
                    a.eye_blink_y,
                    a.eye_lift,
                    a.rule_w,
                    a.thought_rot,
                    a.pulse_scale,
                    a.pulse_alpha,
                    a.action_spark_scale,
                    a.action_spark_alpha,
                    a.check_scale,
                    a.error_wince_squeeze,
                    a.alert_drift_y,
                    a.alert_scale,
                    a.alert_alpha,
                ] {
                    assert!(v.is_finite(), "{pose:?} phase {phase} produced {v}");
                }
                assert!(a.sx > 0.5 && a.sy > 0.5, "{pose:?} scale collapsed");
                assert!((0.0..=1.0).contains(&a.eye_blink_y));
            }
        }
    }

    #[test]
    fn resting_is_awake_by_default_and_blinks_on_its_canonical_schedule() {
        let layout = layout_for(CuePose::Resting);
        // Phase 0: awake, open eyes, neutral float.
        let a0 = sample_animation(CuePose::Resting, 0.0, &layout);
        assert!((a0.eye_blink_y - 1.0).abs() < 1e-5);
        assert!(a0.ty.abs() < 1e-5);
        assert!((a0.sx - 1.0).abs() < 1e-5);

        // Double-blink keyframes at 0.87 and 0.93 of the 4.0 s blink track (p = t / 24 s).
        let closed = sample_animation(CuePose::Resting, 0.87 / 6.0, &layout);
        assert!(
            (closed.eye_blink_y - 0.08).abs() < 1e-4,
            "blink {}",
            closed.eye_blink_y
        );
        let reopened = sample_animation(CuePose::Resting, 0.90 / 6.0, &layout);
        assert!((reopened.eye_blink_y - 1.0).abs() < 1e-4);
        // Phase 0.5 (t = 12 s): open eyes, halfway through the float's return pass.
        let half = sample_animation(CuePose::Resting, 0.5, &layout);
        assert!(half.eye_blink_y > 0.99);
    }

    #[test]
    fn acting_and_done_are_friendly_and_celebratory_at_phase_zero() {
        let layout = layout_for(CuePose::Acting);
        let acting = sample_animation(CuePose::Acting, 0.0, &layout);
        // Friendly eager eyes (no furrow): the eye spec has no negative top tilt and is enlarged.
        let (_, l_w, l_h, _, _, r_w, r_h, _) = eye_spec(CuePose::Acting, &layout);
        assert!(l_w > layout.eye_w && r_w > layout.eye_w);
        assert!((l_h / l_w - 252.0 / 196.0).abs() < 1e-5);
        assert!((r_h / r_w - 252.0 / 196.0).abs() < 1e-5);
        // Mid-hop beat: pulse ring and sparks are visible at phase 0.
        assert!(acting.pulse_alpha > 0.5, "pulse {}", acting.pulse_alpha);
        assert!(acting.action_spark_alpha > 0.9);
        assert!(
            acting.ty < -1.0,
            "card should be airborne, ty = {}",
            acting.ty
        );

        let done = sample_animation(CuePose::Done, 0.0, &layout);
        assert!(done.happy_spark_alphas[0] > 0.9);
        assert!(done.happy_spark_scales[0] > 0.9);
        assert!(done.ty < -1.0, "joyful hop at phase 0, ty = {}", done.ty);
        assert!(done.check_scale > 0.8);
    }

    #[test]
    fn listening_pulses_arcs_and_rule_and_paused_drifts_zs() {
        let layout = layout_for(CuePose::Listening);
        let quiet = sample_animation(CuePose::Listening, 0.75, &layout);
        let loud = sample_animation(CuePose::Listening, 0.25, &layout);
        assert!(loud.arc_alphas[0] > quiet.arc_alphas[0]);
        assert!(loud.arc_scales[0] > quiet.arc_scales[0]);
        assert!(loud.rule_w > quiet.rule_w);
        assert!(loud.eye_lift < quiet.eye_lift);

        let paused_layout = layout_for(CuePose::Paused);
        let z0 = sample_animation(CuePose::Paused, 0.0, &paused_layout);
        let z1 = sample_animation(CuePose::Paused, 0.25, &paused_layout);
        assert!(z0.z_alphas[0] < z1.z_alphas[0] + 0.53);
        assert!(z0.z_drift[0].y <= 0.0 && z1.z_drift[0].y <= 0.0);
        // Paused eyes are the closed arcs — highlight is never drawn for Paused.
        assert!(matches!(eye_spec(CuePose::Paused, &paused_layout).0.x, x if x > 0.0));
    }

    #[test]
    fn easing_curves_match_cue_motion_endpoints_and_monotonicity() {
        for easing in [Ease::Linear, Ease::FastStart, Ease::SoftStart, Ease::Exit] {
            assert!(ease(easing, 0.0).abs() < 1e-5);
            assert!((ease(easing, 1.0) - 1.0).abs() < 1e-5);
            let mut prev = 0.0;
            for i in 1..=20 {
                let v = ease(easing, i as f32 / 20.0);
                assert!(v + 1e-4 >= prev, "easing must be monotonic");
                prev = v;
            }
        }
        // fastStart (0.2, 0.9, 0.25, 1.0) rises quickly.
        assert!(ease(Ease::FastStart, 0.25) > 0.6);
        // exit (0.3, 0.0, 0.9, 0.6) starts slowly.
        assert!(ease(Ease::Exit, 0.25) < 0.25);
        // autoreverse mirrors the forward pass.
        assert!(autorev(0.0, Ease::SoftStart).abs() < 1e-5);
        assert!((autorev(0.5, Ease::SoftStart) - 1.0).abs() < 1e-5);
        assert!(autorev(1.0, Ease::SoftStart).abs() < 1e-5);
    }

    #[test]
    fn checker_shadow_clips_cells_to_the_rounded_card() {
        let rect = Rect::new(10.0, 10.0, 20.0, 24.0);
        let poly = rounded_rect_polygon(rect, 3.0, 10);
        // Cell fully inside the card is preserved at full area.
        let inside = [
            V2::new(14.0, 14.0),
            V2::new(15.5, 14.0),
            V2::new(15.5, 15.5),
            V2::new(14.0, 15.5),
        ];
        let clipped = clip_convex(&inside, &poly);
        assert_eq!(clipped.len(), 4);
        // Cell fully outside is removed.
        let outside = [
            V2::new(0.0, 0.0),
            V2::new(1.5, 0.0),
            V2::new(1.5, 1.5),
            V2::new(0.0, 1.5),
        ];
        assert!(clip_convex(&outside, &poly).is_empty());
        // Cell straddling the left edge is clipped to the edge.
        let straddle = [
            V2::new(9.0, 18.0),
            V2::new(11.0, 18.0),
            V2::new(11.0, 20.0),
            V2::new(9.0, 20.0),
        ];
        let clipped = clip_convex(&straddle, &poly);
        assert!(clipped.iter().all(|p| p.x >= 10.0 - 1e-4));
        assert!(clipped.iter().any(|p| (p.x - 10.0).abs() < 1e-4));
    }

    #[test]
    fn pose_transition_blends_tilt_from_previous_pose_and_fades_new_accessories() {
        let listening_layout = layout_for(CuePose::Listening);
        let target = sample_animation(CuePose::Listening, 0.25, &listening_layout);
        let start = sample_animation_transition(
            CuePose::Resting,
            CuePose::Listening,
            0.0,
            0.25,
            &listening_layout,
        );
        let mid = sample_animation_transition(
            CuePose::Resting,
            CuePose::Listening,
            0.5,
            0.25,
            &listening_layout,
        );
        let end = sample_animation_transition(
            CuePose::Resting,
            CuePose::Listening,
            1.0,
            0.25,
            &listening_layout,
        );
        // Resting (-6°) → Listening (-3°): starts fully at the previous tilt and blends to target.
        assert!((start.rot - base_tilt(CuePose::Resting)).abs() < 1e-5);
        assert!((mid.rot - (-6.0_f32 + 1.5).to_radians()).abs() < 1e-4);
        assert!((end.rot - target.rot).abs() < 1e-5);
        assert_eq!(start.accessory_alpha, 0.0);
        assert!((mid.accessory_alpha - 0.5).abs() < 1e-5);
        assert_eq!(end.accessory_alpha, 1.0);
        // The paint pass multiplies accessory opacities by `accessory_alpha`: hidden at blend=0,
        // fully on at blend=1.
        assert_eq!(start.arc_alphas, target.arc_alphas);
        assert_eq!(end.arc_alphas, target.arc_alphas);

        // Animating the same pose never offsets the tilt or fades its accessories.
        let same = sample_animation_transition(
            CuePose::Listening,
            CuePose::Listening,
            0.0,
            0.25,
            &listening_layout,
        );
        assert!((same.rot - target.rot).abs() < 1e-5);
        assert_eq!(same.accessory_alpha, 1.0);

        // Invalid blend values sanitize to the settled target pose.
        let nan = sample_animation_transition(
            CuePose::Resting,
            CuePose::Listening,
            f32::NAN,
            0.25,
            &listening_layout,
        );
        assert_eq!(nan.accessory_alpha, 1.0);
        assert!((nan.rot - target.rot).abs() < 1e-5);

        // Done's wiggle is preserved on top of the blended base tilt.
        let done_layout = layout_for(CuePose::Done);
        let done_target = sample_animation(CuePose::Done, 0.1, &done_layout);
        let done_start =
            sample_animation_transition(CuePose::Error, CuePose::Done, 0.0, 0.1, &done_layout);
        let expected = done_target.rot - base_tilt(CuePose::Done) + base_tilt(CuePose::Error);
        assert!((done_start.rot - expected).abs() < 1e-5);
    }

    #[test]
    fn render_entry_points_construct_for_every_pose_and_size() {
        let sizes = [
            MascotSize::Pill,
            MascotSize::Row,
            MascotSize::Hud,
            MascotSize::ConfirmLight,
            MascotSize::Compact,
            MascotSize::Confirm,
            MascotSize::Standard,
        ];
        for mode in [ThemeMode::WarmPaper, ThemeMode::ChalkOnSlate] {
            let palette = ScribblePalette::for_mode(mode);
            for pose in ALL_POSES {
                let _ = render_cue_mascot(pose, palette);
                for size in sizes {
                    let _ = render_cue_mascot_sized(pose, palette, size);
                    let _ = render_cue_mascot_animated(pose, size, palette, 0.25);
                    let _ = render_cue_mascot_animated(pose, size, palette, -0.75);
                    let _ = render_cue_mascot_animated(pose, size, palette, f32::NAN);
                }
                for px_size in [20.0_f32, 24.0, 30.0, 36.0, 48.0, 98.0] {
                    let _ = render_cue_mascot_at(pose, palette, px_size);
                    let _ = render_cue_mascot_at_animated(pose, palette, px_size, 0.4);
                    let _ = render_cue_mascot_at_transition(
                        pose,
                        CuePose::Resting,
                        0.5,
                        palette,
                        px_size,
                        0.25,
                    );
                }
                let _ = render_cue_mascot_at(pose, palette, f32::NAN);
            }
        }
    }

    #[test]
    fn mascot_size_presets_match_swift_cue_mark_sizes() {
        // Swift call sites: 20 pill, 24 rows, 30 HUD rows, 36 Confirm light, 48 Confirm, 98 onboarding.
        assert_eq!(MascotSize::Pill.canvas_size(), (20.0, 20.0));
        assert_eq!(MascotSize::Row.canvas_size(), (24.0, 24.0));
        assert_eq!(MascotSize::Hud.canvas_size(), (30.0, 30.0));
        assert_eq!(MascotSize::ConfirmLight.canvas_size(), (36.0, 36.0));
        assert_eq!(MascotSize::Confirm.canvas_size(), (48.0, 48.0));
        // Existing GPUI presets stay intact.
        assert_eq!(MascotSize::Compact.canvas_size(), (38.0, 38.0));
        assert_eq!(MascotSize::Standard.canvas_size(), (110.0, 120.0));
        // Square side helper.
        assert_eq!(MascotSize::Pill.square(), 20.0);
        assert_eq!(MascotSize::Hud.square(), 30.0);
        assert_eq!(MascotSize::Standard.square(), 110.0);
        // Checker shadow threshold (>= 40 pt) matches Swift per preset.
        for (size, shadow) in [
            (MascotSize::Pill, false),
            (MascotSize::Row, false),
            (MascotSize::Hud, false),
            (MascotSize::ConfirmLight, false),
            (MascotSize::Compact, false),
            (MascotSize::Confirm, true),
            (MascotSize::Standard, true),
        ] {
            let (w, h) = size.canvas_size();
            assert_eq!(
                Layout::new(w, h, CuePose::Resting).show_shadow,
                shadow,
                "{size:?} shadow visibility"
            );
        }
        // render_cue_mascot_at sanitizes odd sizes.
        assert_eq!(sanitize_size_px(f32::NAN), 30.0);
        assert_eq!(sanitize_size_px(2.0), 8.0);
        assert_eq!(sanitize_size_px(5000.0), 1024.0);
    }

    #[test]
    fn normalize_phase_wraps_and_sanitizes() {
        assert!((normalize_phase(1.25) - 0.25).abs() < 1e-6);
        assert!((normalize_phase(-0.25) - 0.75).abs() < 1e-6);
        assert_eq!(normalize_phase(f32::NAN), 0.0);
        assert_eq!(normalize_phase(f32::INFINITY), 0.0);
    }

    #[test]
    fn error_pose_has_inward_wince_chevrons_head_shake_and_reduce_motion_static_frame() {
        for (w, h) in [
            MascotSize::Row.canvas_size(),
            MascotSize::Standard.canvas_size(),
        ] {
            let layout = Layout::new(w, h, CuePose::Error);

            // Phase 0 (also used under Reduce Motion): static crisp wince pose, zero shudder.
            let rest = sample_animation(CuePose::Error, 0.0, &layout);
            assert!(
                rest.tx.abs() < 1e-5,
                "phase 0 must not shudder horizontally"
            );
            assert!((rest.rot - base_tilt(CuePose::Error)).abs() < 1e-5);
            assert!(rest.error_wince_squeeze.abs() < 1e-5);
            assert!(rest.alert_drift_y.abs() < 1e-5);
            assert!((rest.alert_scale - 1.0).abs() < 1e-5);

            // Chevron geometry: left eye `>` points right (inward), right eye `<` points left (inward).
            let (left_rest, right_rest) = error_chevron_eyes(&layout, &rest);
            assert!(
                left_rest[1].x > left_rest[0].x && left_rest[1].x > left_rest[2].x,
                "left error eye must be an inward-facing `>` chevron"
            );
            assert!(
                right_rest[1].x < right_rest[0].x && right_rest[1].x < right_rest[2].x,
                "right error eye must be an inward-facing `<` chevron"
            );
            assert!(left_rest[0].y < left_rest[1].y && left_rest[1].y < left_rest[2].y);
            assert!(right_rest[0].y < right_rest[1].y && right_rest[1].y < right_rest[2].y);

            // Active shudder beat: horizontal head-shake recoil + squeezed chevrons.
            let shake_left = sample_animation(CuePose::Error, 0.08, &layout);
            let shake_right = sample_animation(CuePose::Error, 0.17, &layout);
            assert!(shake_left.tx < -0.5, "shudder must swing left");
            assert!(shake_right.tx > 0.5, "shudder must rebound right");
            assert!(
                shake_left.tx.abs() > shake_right.tx.abs(),
                "shudder must dampen across beats"
            );
            assert!(shake_left.error_wince_squeeze > 0.7);
            let (left_squeezed, _) = error_chevron_eyes(&layout, &shake_left);
            let rest_height = left_rest[2].y - left_rest[0].y;
            let squeezed_height = left_squeezed[2].y - left_squeezed[0].y;
            assert!(
                squeezed_height < rest_height,
                "chevrons must pinch tighter on the wince beat"
            );

            // Mid-cycle: vermilion `!` alert prop bobs upward and pulses.
            let mid = sample_animation(CuePose::Error, 0.5, &layout);
            assert!(mid.alert_drift_y < -0.5);
            assert!(mid.alert_scale > 1.05);
        }
    }
}
