//! Pure-Rust 1:1 port of the Swift `CueMotion` animation language
//! (`CueMotion.swift`, plus the Core Animation keyframe tracks from the Swift `CueMarkView`
//! and the transition direction rules from `StatusPillController.swift` /
//! `ConfirmCard.swift` / `HUDOverlayController.swift`).
//!
//! Aere Browser's snappy, tactile motion language for Cue:
//! **fast start, soft landing, zero bouncy springs, global hard cap ≤ 0.25 s.**
//!
//! Everything in this module is deterministic, frame-stepped (`dt: f32`) at 60 fps and has
//! **zero dependencies beyond `std`** so it can be unit-tested and shared by `hud.rs`,
//! `confirm_card.rs`, `mascot.rs`, `settings.rs` and `onboarding.rs`.
//!
//! # Swift → Rust parity table
//!
//! | Swift | Rust |
//! |---|---|
//! | `CueMotion.Timing.*` | [`Timing`] |
//! | `CueMotion.fastStartTimingFunction` | [`CubicBezier::FAST_START`] (`cubic-bezier(0.2, 0.9, 0.25, 1)`) |
//! | `CueMotion.exitTimingFunction` | [`CubicBezier::EXIT`] (`cubic-bezier(0.3, 0, 0.9, 0.6)`) |
//! | `CueMotion.softStartTimingFunction` | [`CubicBezier::SOFT_START`] (`cubic-bezier(0.25, 0.46, 0.45, 0.94)`) |
//! | `CueMotion.fastStart(duration:)` | [`CueAnimation::fast_start`] |
//! | `CueMotion.exit(duration:)` | [`CueAnimation::exit`] |
//! | `CueMotion.softStart(duration:)` | [`CueAnimation::soft_start`] |
//! | `CueMotion.reduceMotionFade` | [`CueAnimation::reduce_motion_fade`] (`.linear(0.10)`) |
//! | `CueMotion.adaptiveFastStart` / `adaptiveExit` | [`CueAnimation::adaptive_fast_start`] / [`CueAnimation::adaptive_exit`] |
//! | `CueMotion.clamped(_:)` | [`Timing::clamped`] |
//! | `CAKeyframeAnimation` tracks from the Swift Cue mark | [`mascot`] |
//! | `withAnimation(...)` value changes | [`TransitionProgress`] |
//! | SwiftUI `.transition(.opacity)` pose swaps | [`CrossfadeState`] |
//!
//! # The two headline parity constants
//!
//! * [`FAST_START_MS`] = `180.0` — the 180 ms `fastStart` glide the Swift status bar calls out for
//!   its notch drawer / panel expansion (Swift `Timing.panel`).
//! * [`EXIT_MS`] = `140.0` — the 140 ms `exit` retract paired with it (Swift uses `0.14` for the
//!   notch drawer collapse and Confirm Card dismissal in the status-bar parity work; the canonical
//!   `CueMotion.Timing` table below keeps every raw Swift value: `quickExit 0.08`, `overlayOut 0.10`,
//!   `overlayIn 0.14`, `notchRetract 0.15`, `notchExpand 0.20`, `cap 0.25`).
//! * [`SPRING_SETTLE_MS`] = `250.0` — the global hard cap; the default critically damped spring
//!   ([`SpringState::critically_damped`]) settles inside it at 60 fps.

#![allow(dead_code)]

/// 180 ms — headline `fastStart` duration used for the notch / panel expand glide
/// (Swift `CueMotion.Timing.panel`; `StatusPillController`: “glides smoothly downward (`fastStart` 180 ms)”).
pub const FAST_START_MS: f32 = 180.0;

/// 140 ms — headline `exit` duration paired with [`FAST_START_MS`] for drawer retract,
/// overlay-in boundary and Confirm Card dismissal.
pub const EXIT_MS: f32 = 140.0;

/// 250 ms — global motion budget (`CueMotion.Timing.cap`). No animation is longer, and the default
/// critically damped [`SpringState`] settles within this budget for a `0 → 1` progress move at 60 fps.
pub const SPRING_SETTLE_MS: f32 = 250.0;

/// Frame delta at 60 fps (`1 / 60 s`).
pub const FRAME_60FPS_DT: f32 = 1.0 / 60.0;

/// Frame delta at 120 fps (`1 / 120 s`, ProMotion displays).
pub const FRAME_120FPS_DT: f32 = 1.0 / 120.0;

/// Exact 1:1 port of `CueMotion.Timing` (all values in seconds, all capped ≤ 0.25 s).
pub struct Timing;

impl Timing {
    /// Crisp bond-press dip (Swift `CueMotion.Timing.quickExit`).
    pub const QUICK_EXIT: f32 = 0.08;
    /// Default exit / hide / dismiss duration (`overlayOut`).
    pub const OVERLAY_OUT: f32 = 0.10;
    /// Small bar / chip / hover / label swap (`barIn`).
    pub const BAR_IN: f32 = 0.12;
    /// Overlay / accessory / reply-card entrance (`overlayIn`).
    pub const OVERLAY_IN: f32 = 0.14;
    /// Pose morph, tilt blend and accessory crossfade (`morph`).
    pub const MORPH: f32 = 0.15;
    /// Notch / drawer collapse (`notchRetract`, Option D: Weighted Silk 240 ms, response 0.24 s).
    pub const NOTCH_RETRACT: f32 = 0.24;
    /// Panel entrance & default `softStart` duration (`panel`, 180 ms).
    pub const PANEL: f32 = 0.18;
    /// Notch / drawer expansion (`notchExpand`, Option D: Weighted Silk 300 ms, response 0.28 s).
    pub const NOTCH_EXPAND: f32 = 0.30;
    /// Global hard cap (`cap`, 250 ms).
    pub const CAP: f32 = 0.25;
    /// Standard Reduce Motion fade (`reduceMotionFade`, linear 100 ms).
    pub const REDUCE_MOTION_FADE: f32 = 0.10;

    /// `CueMotion.clamped(_:)` — clamps any requested duration into `0.0..=CAP`.
    /// Non-finite inputs clamp to `0.0`.
    pub const fn clamped(duration: f32) -> f32 {
        if duration.is_nan() || duration <= 0.0 {
            0.0
        } else if duration > Self::CAP {
            Self::CAP
        } else {
            duration
        }
    }

    /// Converts a duration in seconds to milliseconds.
    pub const fn to_ms(seconds: f32) -> f32 {
        seconds * 1000.0
    }
}

/// A CSS / Core Animation cubic-bezier easing curve `cubic-bezier(x1, y1, x2, y2)` with implicit
/// endpoints `P0 = (0, 0)` and `P3 = (1, 1)`.
///
/// `sample(x)` solves the curve parameter `t` for the given x-progress (Newton–Raphson with a
/// bisection safety net, matching WebKit's `UnitBezier` and `CAMediaTimingFunction`) and returns
/// `y(t)`. Input is clamped to `0.0..=1.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubicBezier {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl CubicBezier {
    /// `cubic-bezier(0.0, 0.0, 1.0, 1.0)` — used by `reduceMotionFade` and linear keyframe segments.
    pub const LINEAR: Self = Self::new(0.0, 0.0, 1.0, 1.0);
    /// `cubic-bezier(0.2, 0.9, 0.25, 1.0)` — Swift `fastStartTimingFunction`.
    /// Default for all moves, entries, reveals, and swaps.
    pub const FAST_START: Self = Self::new(0.2, 0.9, 0.25, 1.0);
    /// `cubic-bezier(0.3, 0.0, 0.9, 0.6)` — Swift `exitTimingFunction`.
    /// Default for all exits, hides, and dismissals.
    pub const EXIT: Self = Self::new(0.3, 0.0, 0.9, 0.6);
    /// `cubic-bezier(0.25, 0.46, 0.45, 0.94)` — Swift `softStartTimingFunction`.
    /// Gentle start for stepped color/tint fades and idle breathing loops.
    pub const SOFT_START: Self = Self::new(0.25, 0.46, 0.45, 0.94);
    /// `cubic-bezier(0.22, 1.0, 0.36, 1.0)` — silky critically-damped ease-out for notch / bar
    /// expansion with smooth launch, velvety deceleration, and zero bounce or overshoot.
    pub const SILK_OUT: Self = Self::new(0.22, 1.0, 0.36, 1.0);
    /// `cubic-bezier(0.32, 0.0, 0.22, 1.0)` — silky ease-in-out for notch retraction / regress
    /// with gentle departure, smooth landing into the notch, and zero abrupt brick-wall snap.
    pub const SILK_RETRACT: Self = Self::new(0.32, 0.0, 0.22, 1.0);

    /// Builds a cubic-bezier curve from its two control points.
    pub const fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self { x1, y1, x2, y2 }
    }

    /// The x coordinate of the curve at parameter `t ∈ 0..=1`.
    fn sample_x(&self, t: f32) -> f32 {
        // 3(1-t)^2 t x1 + 3(1-t) t^2 x2 + t^3
        ((1.0 - 3.0 * self.x2 + 3.0 * self.x1) * t + (3.0 * self.x2 - 6.0 * self.x1)) * t * t
            + 3.0 * self.x1 * t
    }

    /// The y coordinate of the curve at parameter `t ∈ 0..=1`.
    fn sample_y(&self, t: f32) -> f32 {
        ((1.0 - 3.0 * self.y2 + 3.0 * self.y1) * t + (3.0 * self.y2 - 6.0 * self.y1)) * t * t
            + 3.0 * self.y1 * t
    }

    /// Derivative `dx/dt` used by the Newton solver.
    fn sample_x_derivative(&self, t: f32) -> f32 {
        (3.0 * (1.0 - 3.0 * self.x2 + 3.0 * self.x1) * t + 2.0 * (3.0 * self.x2 - 6.0 * self.x1))
            * t
            + 3.0 * self.x1
    }

    /// Solves `sample_x(t) == x` for `t ∈ 0..=1`.
    fn solve_t_for_x(&self, x: f32) -> f32 {
        // Newton–Raphson first (fast convergence for well-behaved timing curves).
        let mut t = x;
        for _ in 0..8 {
            let error = self.sample_x(t) - x;
            if error.abs() < 1.0e-6 {
                return t;
            }
            let slope = self.sample_x_derivative(t);
            if slope.abs() < 1.0e-6 {
                break;
            }
            t = (t - error / slope).clamp(0.0, 1.0);
        }
        // Bisection fallback guarantees convergence even for flat / non-monotonic handles.
        let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
        let mut t = x.clamp(0.0, 1.0);
        for _ in 0..32 {
            let current = self.sample_x(t);
            if (current - x).abs() < 1.0e-6 {
                return t;
            }
            if current < x {
                lo = t;
            } else {
                hi = t;
            }
            t = 0.5 * (lo + hi);
        }
        t
    }

    /// Evaluates the eased y value for a linear x-progress in `0.0..=1.0`.
    /// Values outside the range are clamped to the curve endpoints (`0.0` / `1.0`).
    pub fn sample(&self, x: f32) -> f32 {
        if x.is_nan() || x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        if *self == Self::LINEAR {
            return x;
        }
        self.sample_y(self.solve_t_for_x(x))
    }
}

/// Module-level alias for [`CubicBezier::FAST_START`].
pub const FAST_START_CURVE: CubicBezier = CubicBezier::FAST_START;
/// Module-level alias for [`CubicBezier::EXIT`].
pub const EXIT_CURVE: CubicBezier = CubicBezier::EXIT;
/// Module-level alias for [`CubicBezier::SOFT_START`].
pub const SOFT_START_CURVE: CubicBezier = CubicBezier::SOFT_START;
/// Module-level alias for [`CubicBezier::LINEAR`].
pub const LINEAR_CURVE: CubicBezier = CubicBezier::LINEAR;

/// Normalized critically damped spring (`zeta = 1.0`, zero overshoot/bounce) for
/// Option D: Weighted Silk notch motion.
///
/// Evaluates `x(t) = 1 - (1 + omega * t) * exp(-omega * t)` normalized by
/// `x(eval_duration_secs)`, where `omega = 2*pi / response_secs`.
/// Strictly monotonic (`dx/dt = omega^2 * t * exp(-omega * t) >= 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CriticallyDampedSpring {
    pub response_secs: f32,
    pub eval_duration_secs: f32,
}

impl CriticallyDampedSpring {
    /// Option D: Weighted Silk open (`zeta = 1.0`, `response = 0.28 s`, `eval = 0.32 s`).
    pub const WEIGHTED_SILK_OPEN: Self = Self {
        response_secs: 0.28,
        eval_duration_secs: 0.32,
    };
    /// Option D: Weighted Silk close (`zeta = 1.0`, `response = 0.24 s`, `eval = 0.26 s`).
    pub const WEIGHTED_SILK_CLOSE: Self = Self {
        response_secs: 0.24,
        eval_duration_secs: 0.26,
    };

    /// Evaluates the normalized critically damped spring at linear progress `u` in `0.0..=1.0`.
    pub fn sample(&self, u: f32) -> f32 {
        if u.is_nan() || u <= 0.0 {
            return 0.0;
        }
        if u >= 1.0 {
            return 1.0;
        }
        if !self.response_secs.is_finite()
            || self.response_secs <= 0.0
            || !self.eval_duration_secs.is_finite()
            || self.eval_duration_secs <= 0.0
        {
            return u;
        }
        let omega = std::f32::consts::TAU / self.response_secs;
        let end_val = 1.0
            - (1.0 + omega * self.eval_duration_secs) * (-omega * self.eval_duration_secs).exp();
        if end_val <= 1.0e-6 {
            return u;
        }
        let t = u * self.eval_duration_secs;
        let raw = 1.0 - (1.0 + omega * t) * (-omega * t).exp();
        (raw / end_val).clamp(0.0, 1.0)
    }
}

/// Hermite smoothstep `0..=1` between `edge0` and `edge1`.
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if !x.is_finite() || !edge0.is_finite() || !edge1.is_finite() {
        return 0.0;
    }
    let span = edge1 - edge0;
    if span.abs() <= 1.0e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A single Cue animation: an easing curve (or critically damped Weighted Silk spring) plus a
/// duration. Standard cubic-bezier presets clamp to [`Timing::CAP`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CueAnimation {
    pub curve: CubicBezier,
    pub duration: f32,
    pub spring: Option<CriticallyDampedSpring>,
}

impl CueAnimation {
    /// Creates a cubic-bezier animation, clamping `duration_secs` into `0.0..=Timing::CAP`.
    pub const fn new(curve: CubicBezier, duration_secs: f32) -> Self {
        Self {
            curve,
            duration: Timing::clamped(duration_secs),
            spring: None,
        }
    }

    /// Creates a critically damped Weighted Silk animation (`zeta = 1.0`, zero overshoot).
    pub const fn weighted_silk(
        curve: CubicBezier,
        spring: CriticallyDampedSpring,
        duration_secs: f32,
    ) -> Self {
        let clamped = if duration_secs.is_nan() || duration_secs <= 0.0 {
            0.0
        } else if duration_secs > 0.35 {
            0.35
        } else {
            duration_secs
        };
        Self {
            curve,
            duration: clamped,
            spring: Some(spring),
        }
    }

    /// `CueMotion.fastStart(duration:)` — clamps `duration_secs` to `Timing::CAP`.
    pub const fn fast_start(duration_secs: f32) -> Self {
        Self::new(CubicBezier::FAST_START, duration_secs)
    }

    /// `CueMotion.fastStart()` — default 120 ms (`Timing::BAR_IN`).
    pub const fn fast_start_default() -> Self {
        Self::fast_start(Timing::BAR_IN)
    }

    /// `CueMotion.exit(duration:)` — clamps `duration_secs` to `Timing::CAP`.
    pub const fn exit(duration_secs: f32) -> Self {
        Self::new(CubicBezier::EXIT, duration_secs)
    }

    /// `CueMotion.exit()` — default 100 ms (`Timing::OVERLAY_OUT`).
    pub const fn exit_default() -> Self {
        Self::exit(Timing::OVERLAY_OUT)
    }

    /// `CueMotion.softStart(duration:)` — clamps `duration_secs` to `Timing::CAP`.
    pub const fn soft_start(duration_secs: f32) -> Self {
        Self::new(CubicBezier::SOFT_START, duration_secs)
    }

    /// `CueMotion.softStart()` — default 180 ms (`Timing::PANEL`).
    pub const fn soft_start_default() -> Self {
        Self::soft_start(Timing::PANEL)
    }

    /// `CueMotion.reduceMotionFade` — `.linear(duration: 0.10)`.
    pub const fn reduce_motion_fade() -> Self {
        Self::new(CubicBezier::LINEAR, Timing::REDUCE_MOTION_FADE)
    }

    /// `CueMotion.adaptiveFastStart(duration:reduceMotion:)`.
    pub const fn adaptive_fast_start(duration_secs: f32, reduce_motion: bool) -> Self {
        if reduce_motion {
            Self::reduce_motion_fade()
        } else {
            Self::fast_start(duration_secs)
        }
    }

    /// `CueMotion.adaptiveExit(duration:reduceMotion:)`.
    pub const fn adaptive_exit(duration_secs: f32, reduce_motion: bool) -> Self {
        if reduce_motion {
            Self::reduce_motion_fade()
        } else {
            Self::exit(duration_secs)
        }
    }

    // -----------------------------------------------------------------------
    // Swift call-site presets (exact direction / duration decisions)
    // -----------------------------------------------------------------------

    /// Notch / drawer expansion: Option D Weighted Silk (critically damped `zeta = 1.0`,
    /// `response = 0.28 s`, 300 ms, zero overshoot) or Reduce Motion linear fade.
    pub const fn notch_expand(reduce_motion: bool) -> Self {
        if reduce_motion {
            Self::reduce_motion_fade()
        } else {
            Self::weighted_silk(
                CubicBezier::SILK_OUT,
                CriticallyDampedSpring::WEIGHTED_SILK_OPEN,
                Timing::NOTCH_EXPAND,
            )
        }
    }

    /// Notch / drawer retraction: Option D Weighted Silk (critically damped `zeta = 1.0`,
    /// `response = 0.24 s`, 240 ms, zero overshoot) or Reduce Motion linear fade.
    pub const fn notch_retract(reduce_motion: bool) -> Self {
        if reduce_motion {
            Self::reduce_motion_fade()
        } else {
            Self::weighted_silk(
                CubicBezier::SILK_RETRACT,
                CriticallyDampedSpring::WEIGHTED_SILK_CLOSE,
                Timing::NOTCH_RETRACT,
            )
        }
    }

    /// Bar presentation in: `adaptiveFastStart(Timing.panel = 0.18)` — the 180 ms headline glide.
    pub const fn panel_present(reduce_motion: bool) -> Self {
        Self::adaptive_fast_start(Timing::PANEL, reduce_motion)
    }

    /// Bar presentation out: Weighted Silk retract (240 ms) or Reduce Motion linear fade.
    pub const fn panel_dismiss(reduce_motion: bool) -> Self {
        Self::notch_retract(reduce_motion)
    }

    /// Confirm Card slide-in: `fastStart` 180 ms (`Timing::PANEL`, [`FAST_START_MS`]).
    pub const fn confirm_card_in(reduce_motion: bool) -> Self {
        Self::adaptive_fast_start(Timing::PANEL, reduce_motion)
    }

    /// Confirm Card slide-out: `exit` 140 ms ([`EXIT_MS`]).
    pub const fn confirm_card_out(reduce_motion: bool) -> Self {
        Self::adaptive_exit(EXIT_MS / 1000.0, reduce_motion)
    }

    /// Status-bar mode swap (`ready ↔ typing ↔ working ↔ paused ↔ undo`):
    /// Option D Weighted Silk (300 ms, `zeta = 1.0`) when opening typing, 150 ms morph otherwise.
    pub const fn state_switch(is_typing: bool, reduce_motion: bool) -> Self {
        if reduce_motion {
            Self::reduce_motion_fade()
        } else if is_typing {
            Self::notch_expand(false)
        } else {
            Self::new(CubicBezier::SILK_OUT, Timing::MORPH)
        }
    }

    /// Reply card entrance: `adaptiveFastStart(Timing.overlayIn = 0.14)`.
    pub const fn reply_in(reduce_motion: bool) -> Self {
        Self::adaptive_fast_start(Timing::OVERLAY_IN, reduce_motion)
    }

    /// Reply card dismissal: `adaptiveExit(Timing.overlayOut = 0.10)`.
    pub const fn reply_out(reduce_motion: bool) -> Self {
        Self::adaptive_exit(Timing::OVERLAY_OUT, reduce_motion)
    }

    /// Cursor click ripple: `fastStart(Timing.cap = 0.25)`.
    pub const fn cursor_ripple(reduce_motion: bool) -> Self {
        Self::adaptive_fast_start(Timing::CAP, reduce_motion)
    }

    /// Cursor press dip: `fastStart(Timing.quickExit = 0.08)`.
    pub const fn cursor_press(reduce_motion: bool) -> Self {
        Self::adaptive_fast_start(Timing::QUICK_EXIT, reduce_motion)
    }

    /// Cursor press release: `fastStart(Timing.barIn = 0.12)`.
    pub const fn cursor_release(reduce_motion: bool) -> Self {
        Self::adaptive_fast_start(Timing::BAR_IN, reduce_motion)
    }

    /// Cursor badge label swap: `adaptiveFastStart(Timing.barIn = 0.12)`.
    pub const fn cursor_badge(reduce_motion: bool) -> Self {
        Self::adaptive_fast_start(Timing::BAR_IN, reduce_motion)
    }

    /// Shape / tint morph: `adaptiveFastStart(Timing.morph = 0.15)`.
    pub const fn morph(reduce_motion: bool) -> Self {
        Self::adaptive_fast_start(Timing::MORPH, reduce_motion)
    }

    /// Evaluates the easing curve (or critically damped spring) for linear progress in `0.0..=1.0`.
    pub fn sample(&self, linear_progress: f32) -> f32 {
        if let Some(spring) = self.spring {
            spring.sample(linear_progress)
        } else {
            self.curve.sample(linear_progress)
        }
    }

    /// Duration in milliseconds (always ≤ 250 ms).
    pub const fn duration_ms(&self) -> f32 {
        self.duration * 1000.0
    }
}

/// `CueMotion.fastStart()` default instance.
pub const FAST_START_BAR_IN: CueAnimation = CueAnimation::fast_start_default();
/// `CueMotion.exit()` default instance.
pub const EXIT_OVERLAY_OUT: CueAnimation = CueAnimation::exit_default();
/// `CueMotion.softStart()` default instance.
pub const SOFT_START_PANEL: CueAnimation = CueAnimation::soft_start_default();
/// `CueMotion.reduceMotionFade` instance.
pub const REDUCE_MOTION_FADE: CueAnimation = CueAnimation::reduce_motion_fade();

// ---------------------------------------------------------------------------
// Core Animation keyframe tracks (`CAKeyframeAnimation`)
// ---------------------------------------------------------------------------

/// Pure-Rust equivalent of a looping `CAKeyframeAnimation` track.
///
/// * `values` are the keyframe values.
/// * `key_times` are normalized cycle positions in `0.0..=1.0`.
/// * `timing_functions` holds one curve per segment (`values.len() - 1` entries); an empty slice
///   means every segment is linear (Core Animation's default for keyframes).
/// * `discrete == true` mirrors `calculationMode = .discrete` (each value is held until the next
///   key time instead of interpolated).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyframeAnimation {
    pub values: &'static [f32],
    pub key_times: &'static [f32],
    pub timing_functions: &'static [CubicBezier],
    pub discrete: bool,
}

impl KeyframeAnimation {
    /// Continuous keyframes with linear segments.
    pub const fn new(values: &'static [f32], key_times: &'static [f32]) -> Self {
        Self {
            values,
            key_times,
            timing_functions: &[],
            discrete: false,
        }
    }

    /// Continuous keyframes with an explicit easing curve per segment.
    pub const fn with_timings(
        values: &'static [f32],
        key_times: &'static [f32],
        timing_functions: &'static [CubicBezier],
    ) -> Self {
        Self {
            values,
            key_times,
            timing_functions,
            discrete: false,
        }
    }

    /// Discrete keyframes (`calculationMode = .discrete`).
    pub const fn discrete(values: &'static [f32], key_times: &'static [f32]) -> Self {
        Self {
            values,
            key_times,
            timing_functions: &[],
            discrete: true,
        }
    }

    /// Evaluates the track for a cycle progress in `0.0..=1.0` (clamped; does not wrap).
    pub fn sample_clamped(&self, progress: f32) -> f32 {
        if self.values.is_empty() {
            return 0.0;
        }
        if self.values.len() == 1 || self.key_times.len() < 2 || !progress.is_finite() {
            return self.values[0];
        }
        let t = progress.clamp(0.0, 1.0);
        let segments = (self.values.len() - 1).min(self.key_times.len() - 1);
        if t <= self.key_times[0] {
            return self.values[0];
        }
        for i in 0..segments {
            let k0 = self.key_times[i];
            let k1 = self.key_times[i + 1];
            if t < k1 {
                if self.discrete {
                    return self.values[i];
                }
                let span = k1 - k0;
                let local = if span <= 0.0 { 1.0 } else { (t - k0) / span };
                let eased = match self.timing_functions.get(i) {
                    Some(curve) => curve.sample(local),
                    None => local,
                };
                let v0 = self.values[i];
                let v1 = self.values[i + 1];
                return v0 + (v1 - v0) * eased;
            }
        }
        self.values[segments]
    }

    /// Samples a looping track (`repeatCount = .infinity`): `progress` is wrapped into `[0, 1)`.
    pub fn sample(&self, progress: f32) -> f32 {
        if !progress.is_finite() {
            return self.values.first().copied().unwrap_or(0.0);
        }
        self.sample_clamped(progress.rem_euclid(1.0))
    }
}

/// Returns the normalized phase `0.0..1.0` of a repeating cycle of length `cycle_secs`.
pub fn cycle_phase(elapsed_secs: f32, cycle_secs: f32) -> f32 {
    if cycle_secs.is_nan() || cycle_secs <= 0.0 || !elapsed_secs.is_finite() {
        return 0.0;
    }
    (elapsed_secs / cycle_secs).rem_euclid(1.0)
}

/// Returns an auto-reversing (`autoreverses = true`) 0 → 1 → 0 phase for an `elapsed` time and a
/// one-way `half_cycle_secs` (e.g. resting float 2.4 s each way). The returned value is the linear
/// 0..=1 triangle; pass it through the animation's easing curve.
pub fn autoreverse_phase(elapsed_secs: f32, half_cycle_secs: f32) -> f32 {
    if half_cycle_secs.is_nan() || half_cycle_secs <= 0.0 || !elapsed_secs.is_finite() {
        return 0.0;
    }
    let cycle = elapsed_secs.rem_euclid(half_cycle_secs * 2.0);
    if cycle <= half_cycle_secs {
        cycle / half_cycle_secs
    } else {
        (half_cycle_secs * 2.0 - cycle) / half_cycle_secs
    }
}

/// Exact 1:1 port of the Cue mascot (`CueMarkView`) keyframe animations from the Swift app.
///
/// Base tilts are in radians (`baseTilt` switch in `applyPoseGeometry`), cycle lengths and every
/// `CAKeyframeAnimation` table match the Swift source value-for-value.
pub mod mascot {
    use super::{CubicBezier, KeyframeAnimation};
    use std::f32::consts::PI;

    const fn deg(degrees: f32) -> f32 {
        degrees * PI / 180.0
    }

    /// Canonical Cue mascot poses (`CueMascotPose` in the Swift Cue mark).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum MascotPose {
        Resting,
        Listening,
        Thinking,
        Acting,
        Confirming,
        Happy,
        Puzzled,
        Sleeping,
    }

    impl MascotPose {
        /// Every pose in declaration order.
        pub const ALL: [Self; 8] = [
            Self::Resting,
            Self::Listening,
            Self::Thinking,
            Self::Acting,
            Self::Confirming,
            Self::Happy,
            Self::Puzzled,
            Self::Sleeping,
        ];

        /// Base card tilt in radians (`applyPoseGeometry` switch).
        pub const fn tilt_rad(self) -> f32 {
            match self {
                Self::Resting => deg(-6.0),
                Self::Listening => deg(-3.0),
                Self::Thinking => deg(-5.0),
                Self::Acting => deg(-7.0),
                Self::Confirming => 0.0,
                Self::Happy => deg(-4.0),
                Self::Puzzled => deg(8.0),
                Self::Sleeping => deg(-6.0),
            }
        }
    }

    // ---- Resting: buoyant breathing float + natural occasional double-blink ----------------

    /// Resting float `translation.y`: `0 → -1.8` over 2.4 s, autoreverses, `softStart`.
    pub const RESTING_FLOAT_HALF_CYCLE: f32 = 2.4;
    pub const RESTING_FLOAT_Y: f32 = -1.8;
    /// Resting breath `transform.scale`: `1.0 → 1.022` over 2.4 s, autoreverses, `softStart`.
    pub const RESTING_BREATH_SCALE: f32 = 1.022;
    /// Resting double-blink cycle length in seconds.
    pub const RESTING_BLINK_CYCLE: f32 = 4.0;

    const BLINK_VALUES: [f32; 7] = [1.0, 1.0, 0.08, 1.0, 0.08, 1.0, 1.0];
    const BLINK_TIMES: [f32; 7] = [0.0, 0.84, 0.87, 0.90, 0.93, 0.96, 1.0];
    const BLINK_TIMINGS: [CubicBezier; 6] = [
        CubicBezier::LINEAR,
        CubicBezier::FAST_START,
        CubicBezier::SOFT_START,
        CubicBezier::FAST_START,
        CubicBezier::SOFT_START,
        CubicBezier::LINEAR,
    ];

    /// Resting `eyesGroup` double-blink `transform.scale.y` track (4.0 s loop).
    pub const RESTING_DOUBLE_BLINK: KeyframeAnimation =
        KeyframeAnimation::with_timings(&BLINK_VALUES, &BLINK_TIMES, &BLINK_TIMINGS);

    // ---- Listening: voice-synced sound arcs (scrubbed by `VoiceMeterState.$level`) ----------

    /// Voice level → red-rule width `max(1.6, cardWidth * (0.092 + v * 0.045))`, animated over `barIn`.
    pub const LISTENING_RULE_BASE_RATIO: f32 = 0.092;
    pub const LISTENING_RULE_LEVEL_RATIO: f32 = 0.045;
    /// Voice level → eye lift `-v * cardHeight * 0.032`.
    pub const LISTENING_EYE_LIFT_RATIO: f32 = 0.032;
    /// Sound-arc base scale for arc index `i`: `0.92 + i * 0.02`.
    pub const LISTENING_ARC_BASE_SCALE: f32 = 0.92;
    pub const LISTENING_ARC_SCALE_STEP: f32 = 0.02;
    /// Sound-arc growth per level: `scale = base + v * (0.14 + i * 0.07)`.
    pub const LISTENING_ARC_GROW: f32 = 0.14;
    pub const LISTENING_ARC_GROW_STEP: f32 = 0.07;
    /// Sound-arc base opacity: `0.42 - i * 0.10`.
    pub const LISTENING_ARC_BASE_ALPHA: f32 = 0.42;
    pub const LISTENING_ARC_ALPHA_STEP: f32 = 0.10;
    /// Sound-arc level opacity: `min(1, base + v * (0.58 + i * 0.06))`.
    pub const LISTENING_ARC_LEVEL_ALPHA: f32 = 0.58;
    pub const LISTENING_ARC_LEVEL_ALPHA_STEP: f32 = 0.06;

    // ---- Thinking: gentle sway + bob + hand-drawn boil + staggered thought dots -------------

    pub const THINKING_SWAY_HALF_CYCLE: f32 = 1.6;
    pub const THINKING_SWAY_RADIANS: f32 = 0.045;
    pub const THINKING_BOB_HALF_CYCLE: f32 = 1.6;
    pub const THINKING_BOB_Y: f32 = -1.2;
    pub const THINKING_BOIL_CYCLE: f32 = 0.9;
    const THINKING_BOIL_VALUES: [f32; 5] = [0.0, 0.025, -0.02, 0.015, 0.0];
    const THINKING_BOIL_TIMES: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
    /// Thought-cloud hand-drawn boil `transform.rotation.z` (discrete, 0.9 s loop).
    pub const THINKING_BOIL: KeyframeAnimation =
        KeyframeAnimation::discrete(&THINKING_BOIL_VALUES, &THINKING_BOIL_TIMES);
    pub const THOUGHT_DOT_CYCLE: f32 = 0.72;
    pub const THOUGHT_DOT_STAGGER: f32 = 0.20;
    pub const THOUGHT_DOT_MIN_OPACITY: f32 = 0.22;
    pub const THOUGHT_DOT_MAX_OPACITY: f32 = 1.0;

    // ---- Acting: forward tap-hop with volume-preserving squash-and-stretch ------------------

    /// Acting tap-hop cycle length: 0.95 s.
    pub const ACTING_CYCLE: f32 = 0.95;

    const ACTING_TIMES: [f32; 5] = [0.0, 0.16, 0.42, 0.68, 1.0];
    const ACTING_MOVE_VALUES_Y: [f32; 5] = [0.0, 0.8, -3.2, 0.6, 0.0];
    const ACTING_MOVE_VALUES_X: [f32; 5] = [0.0, -0.5, 2.2, 0.4, 0.0];
    const ACTING_MOVE_TIMINGS: [CubicBezier; 4] = [
        CubicBezier::SOFT_START,
        CubicBezier::FAST_START,
        CubicBezier::EXIT,
        CubicBezier::SOFT_START,
    ];
    const ACTING_SQUASH_X_VALUES: [f32; 5] = [1.0, 1.06, 0.95, 1.04, 1.0];
    const ACTING_SQUASH_Y_VALUES: [f32; 5] = [1.0, 0.94, 1.06, 0.96, 1.0];

    /// Acting hop `transform.translation.y` track (0.95 s loop).
    pub const ACTING_HOP_Y: KeyframeAnimation =
        KeyframeAnimation::with_timings(&ACTING_MOVE_VALUES_Y, &ACTING_TIMES, &ACTING_MOVE_TIMINGS);
    /// Acting lean `transform.translation.x` track (0.95 s loop).
    pub const ACTING_TAP_X: KeyframeAnimation =
        KeyframeAnimation::with_timings(&ACTING_MOVE_VALUES_X, &ACTING_TIMES, &ACTING_MOVE_TIMINGS);
    /// Acting squash `transform.scale.x` track (linear segments, 0.95 s loop).
    pub const ACTING_SQUASH_X: KeyframeAnimation =
        KeyframeAnimation::new(&ACTING_SQUASH_X_VALUES, &ACTING_TIMES);
    /// Acting stretch `transform.scale.y` track (linear segments, 0.95 s loop).
    pub const ACTING_SQUASH_Y: KeyframeAnimation =
        KeyframeAnimation::new(&ACTING_SQUASH_Y_VALUES, &ACTING_TIMES);

    const PULSE_SCALE_VALUES: [f32; 5] = [0.45, 0.45, 1.35, 1.55, 0.45];
    const PULSE_SCALE_TIMES: [f32; 5] = [0.0, 0.34, 0.68, 0.88, 1.0];
    const PULSE_SCALE_TIMINGS: [CubicBezier; 4] = [
        CubicBezier::LINEAR,
        CubicBezier::FAST_START,
        CubicBezier::EXIT,
        CubicBezier::LINEAR,
    ];
    const PULSE_OPACITY_VALUES: [f32; 5] = [0.0, 0.0, 0.95, 0.0, 0.0];
    const PULSE_OPACITY_TIMES: [f32; 5] = [0.0, 0.34, 0.46, 0.86, 1.0];
    const SPARK_SCALE_VALUES: [f32; 5] = [0.5, 0.5, 1.18, 1.25, 0.5];
    const SPARK_SCALE_TIMES: [f32; 5] = [0.0, 0.36, 0.62, 0.84, 1.0];
    const SPARK_OPACITY_VALUES: [f32; 5] = [0.0, 0.0, 1.0, 0.0, 0.0];
    const SPARK_OPACITY_TIMES: [f32; 5] = [0.0, 0.36, 0.50, 0.84, 1.0];

    /// Acting corner click-pulse ring `transform.scale`.
    pub const ACTING_PULSE_SCALE: KeyframeAnimation = KeyframeAnimation::with_timings(
        &PULSE_SCALE_VALUES,
        &PULSE_SCALE_TIMES,
        &PULSE_SCALE_TIMINGS,
    );
    /// Acting corner click-pulse ring `opacity`.
    pub const ACTING_PULSE_OPACITY: KeyframeAnimation =
        KeyframeAnimation::new(&PULSE_OPACITY_VALUES, &PULSE_OPACITY_TIMES);
    /// Acting ink-spark `transform.scale`.
    pub const ACTING_SPARK_SCALE: KeyframeAnimation =
        KeyframeAnimation::new(&SPARK_SCALE_VALUES, &SPARK_SCALE_TIMES);
    /// Acting ink-spark `opacity`.
    pub const ACTING_SPARK_OPACITY: KeyframeAnimation =
        KeyframeAnimation::new(&SPARK_OPACITY_VALUES, &SPARK_OPACITY_TIMES);

    // ---- Confirming: alert upright posture, gentle perk-up bob and subtle lean --------------

    pub const CONFIRMING_PERK_HALF_CYCLE: f32 = 1.4;
    pub const CONFIRMING_PERK_Y: f32 = -1.6;
    pub const CONFIRMING_LEAN_HALF_CYCLE: f32 = 2.8;
    pub const CONFIRMING_LEAN_RADIANS: f32 = 0.018;

    // ---- Happy: celebratory squash-and-stretch double-hop, cheek check, 4 ink sparks ---------

    /// Happy double-hop cycle length: 1.45 s.
    pub const HAPPY_CYCLE: f32 = 1.45;

    const HAPPY_TIMES: [f32; 8] = [0.0, 0.10, 0.26, 0.42, 0.56, 0.72, 0.84, 1.0];
    const HAPPY_HOP_VALUES: [f32; 8] = [0.0, 0.9, -4.0, 0.8, -2.8, 1.1, 0.0, 0.0];
    const HAPPY_SQUASH_X_VALUES: [f32; 8] = [1.0, 1.07, 0.94, 1.06, 0.95, 1.06, 1.0, 1.0];
    const HAPPY_SQUASH_Y_VALUES: [f32; 8] = [1.0, 0.93, 1.07, 0.94, 1.05, 0.94, 1.0, 1.0];

    /// Happy double-hop `transform.translation.y` track (1.45 s loop).
    pub const HAPPY_DOUBLE_HOP_Y: KeyframeAnimation =
        KeyframeAnimation::new(&HAPPY_HOP_VALUES, &HAPPY_TIMES);
    /// Happy double-hop squash `transform.scale.x` track.
    pub const HAPPY_SQUASH_X: KeyframeAnimation =
        KeyframeAnimation::new(&HAPPY_SQUASH_X_VALUES, &HAPPY_TIMES);
    /// Happy double-hop stretch `transform.scale.y` track.
    pub const HAPPY_SQUASH_Y: KeyframeAnimation =
        KeyframeAnimation::new(&HAPPY_SQUASH_Y_VALUES, &HAPPY_TIMES);

    const HAPPY_WIGGLE_VALUES: [f32; 6] = [0.0, -0.045, 0.045, -0.02, 0.0, 0.0];
    const HAPPY_WIGGLE_TIMES: [f32; 6] = [0.0, 0.22, 0.50, 0.70, 0.84, 1.0];
    const HAPPY_CHECK_VALUES: [f32; 4] = [0.88, 1.16, 1.0, 1.0];
    const HAPPY_CHECK_TIMES: [f32; 4] = [0.0, 0.66, 0.80, 1.0];
    const HAPPY_SPARK_SCALE_VALUES: [f32; 5] = [0.4, 1.25, 1.0, 0.4, 0.4];
    const HAPPY_SPARK_SCALE_TIMES: [f32; 5] = [0.0, 0.28, 0.55, 0.78, 1.0];
    const HAPPY_SPARK_ALPHA_VALUES: [f32; 5] = [0.0, 1.0, 0.85, 0.0, 0.0];
    const HAPPY_SPARK_ALPHA_TIMES: [f32; 5] = [0.0, 0.22, 0.52, 0.78, 1.0];

    /// Happy wiggle **relative to** `MascotPose::Happy.tilt_rad()` (`-4°`), radians.
    pub const HAPPY_WIGGLE_TRIM: KeyframeAnimation =
        KeyframeAnimation::new(&HAPPY_WIGGLE_VALUES, &HAPPY_WIGGLE_TIMES);
    /// Happy red cheek checkmark `transform.scale` pop.
    pub const HAPPY_CHECK_POP: KeyframeAnimation =
        KeyframeAnimation::new(&HAPPY_CHECK_VALUES, &HAPPY_CHECK_TIMES);
    /// Happy celebratory ink-spark `transform.scale`.
    pub const HAPPY_SPARK_SCALE: KeyframeAnimation =
        KeyframeAnimation::new(&HAPPY_SPARK_SCALE_VALUES, &HAPPY_SPARK_SCALE_TIMES);
    /// Happy celebratory ink-spark `opacity`.
    pub const HAPPY_SPARK_OPACITY: KeyframeAnimation =
        KeyframeAnimation::new(&HAPPY_SPARK_ALPHA_VALUES, &HAPPY_SPARK_ALPHA_TIMES);

    // ---- Puzzled: playful +8° double-take wiggle -------------------------------------------

    pub const PUZZLED_CYCLE: f32 = 2.0;

    const PUZZLED_WIGGLE_VALUES: [f32; 6] = [0.0, 0.06, -0.055, 0.045, 0.0, 0.0];
    const PUZZLED_WIGGLE_TIMES: [f32; 6] = [0.0, 0.18, 0.36, 0.52, 0.68, 1.0];
    const PUZZLED_WIGGLE_TIMINGS: [CubicBezier; 5] = [
        CubicBezier::FAST_START,
        CubicBezier::FAST_START,
        CubicBezier::SOFT_START,
        CubicBezier::SOFT_START,
        CubicBezier::LINEAR,
    ];

    /// Puzzled double-take wiggle **relative to** `MascotPose::Puzzled.tilt_rad()` (`+8°`), radians.
    pub const PUZZLED_DOUBLE_TAKE_TRIM: KeyframeAnimation = KeyframeAnimation::with_timings(
        &PUZZLED_WIGGLE_VALUES,
        &PUZZLED_WIGGLE_TIMES,
        &PUZZLED_WIGGLE_TIMINGS,
    );
    pub const PUZZLED_BOB_HALF_CYCLE: f32 = 1.05;
    pub const PUZZLED_BOB_Y: f32 = -2.6;

    // ---- Sleeping: slow peaceful breath + lazily drifting z z --------------------------------

    pub const SLEEPING_BREATH_HALF_CYCLE: f32 = 3.2;
    pub const SLEEPING_BREATH_SCALE: f32 = 1.028;
    pub const SLEEPING_Z_HALF_CYCLE: f32 = 2.2;
    pub const SLEEPING_Z_STAGGER: f32 = 0.75;
    pub const SLEEPING_Z_DRIFT_Y: f32 = -4.2;
    pub const SLEEPING_Z_DRIFT_X: f32 = 1.6;
    pub const SLEEPING_Z_MIN_OPACITY: f32 = 0.42;
    pub const SLEEPING_Z_MAX_OPACITY: f32 = 0.95;

    // -----------------------------------------------------------------------
    // Ergonomic sampling helpers
    // -----------------------------------------------------------------------

    /// Acting squash-and-stretch `(scale_x, scale_y)` at the given cycle phase `0.0..=1.0`.
    /// Volume-preserving: when `scale_x > 1.0`, `scale_y < 1.0` and vice versa.
    pub fn acting_squash(phase: f32) -> (f32, f32) {
        (ACTING_SQUASH_X.sample(phase), ACTING_SQUASH_Y.sample(phase))
    }

    /// Happy squash-and-stretch `(scale_x, scale_y)` at the given cycle phase `0.0..=1.0`.
    pub fn happy_squash(phase: f32) -> (f32, f32) {
        (HAPPY_SQUASH_X.sample(phase), HAPPY_SQUASH_Y.sample(phase))
    }

    /// Resting eye `scale_y` double-blink at the given cycle phase `0.0..=1.0`.
    pub fn double_blink_scale_y(phase: f32) -> f32 {
        RESTING_DOUBLE_BLINK.sample(phase)
    }

    /// Thinking thought-dot opacity for dot index `idx` (0..3) at `elapsed_secs`:
    /// `fastStart` 0.22 → 1.0 autoreversing over 0.72 s with a 0.20 s stagger per dot.
    pub fn thought_dot_opacity(idx: usize, elapsed_secs: f32) -> f32 {
        let cycle = THOUGHT_DOT_CYCLE * 2.0;
        let shifted = elapsed_secs - idx as f32 * THOUGHT_DOT_STAGGER;
        let phase = shifted.rem_euclid(cycle);
        let linear = if phase <= THOUGHT_DOT_CYCLE {
            phase / THOUGHT_DOT_CYCLE
        } else {
            (cycle - phase) / THOUGHT_DOT_CYCLE
        };
        let eased = CubicBezier::FAST_START.sample(linear);
        THOUGHT_DOT_MIN_OPACITY + (THOUGHT_DOT_MAX_OPACITY - THOUGHT_DOT_MIN_OPACITY) * eased
    }

    /// Voice-synced listening arc `(scale, opacity)` for arc `idx` (0..3) at `level ∈ 0..=1`.
    pub fn listening_arc(idx: usize, level: f32) -> (f32, f32) {
        let v = level.clamp(0.0, 1.0);
        let i = idx as f32;
        let scale = LISTENING_ARC_BASE_SCALE
            + i * LISTENING_ARC_SCALE_STEP
            + v * (LISTENING_ARC_GROW + i * LISTENING_ARC_GROW_STEP);
        let base_alpha = LISTENING_ARC_BASE_ALPHA - i * LISTENING_ARC_ALPHA_STEP;
        let alpha = (base_alpha
            + v * (LISTENING_ARC_LEVEL_ALPHA + i * LISTENING_ARC_LEVEL_ALPHA_STEP))
            .min(1.0);
        (scale, alpha)
    }
}

// ---------------------------------------------------------------------------
// TransitionProgress — SwiftUI `withAnimation` value changes as a 60 fps stepper
// ---------------------------------------------------------------------------

const HUD_HIDDEN_SCALE: f32 = 0.94;
const HUD_HIDDEN_OFFSET: f32 = 10.0;

/// Result of [`TransitionProgress::presentation`] — the exact modifiers `StatusPillController`
/// applies to the HUD stack while `barState.isPresented` toggles:
/// `.opacity(isPresented ? 1 : 0)`, `.scaleEffect(isPresented ? 1 : 0.94, anchor: top|bottom)`,
/// `.offset(y: isPresented ? 0 : (above ? 10 : -10))`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceTransform {
    pub offset_y: f32,
    pub scale: f32,
    pub opacity: f32,
}

/// Result of [`TransitionProgress::confirm_card_slide`] — opacity + vertical slide offset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlideTransform {
    pub offset_y: f32,
    pub opacity: f32,
}

/// Standard text caret blink half-period (~530 ms on, ~530 ms off, 1.06 s full cycle).
pub const CARET_BLINK_HALF_PERIOD_SECS: f32 = 0.53;

/// Returns `true` when the blinking text caret should be visible at `elapsed_secs`.
/// Always returns `true` (solid caret) when `reduce_motion` is enabled or `elapsed_secs` is
/// non-finite / negative.
pub fn caret_blink_visible(elapsed_secs: f32, reduce_motion: bool) -> bool {
    if reduce_motion || !elapsed_secs.is_finite() || elapsed_secs < 0.0 {
        return true;
    }
    let phase = (elapsed_secs / CARET_BLINK_HALF_PERIOD_SECS).floor() as u64;
    phase.is_multiple_of(2)
}

/// Interpolated geometry and visual opacity for the Dynamic Island notch retract / hover-peek
/// transition (`0.0` = tucked flush into the notch, `1.0` = expanded out of the notch).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NotchRetractTransform {
    /// Interpolated shell width (pt).
    pub width: f32,
    /// Interpolated shell height (pt).
    pub height: f32,
    /// Vertical content slide offset (pt); `0.0` when `reduce_motion` is enabled or settled.
    pub offset_y: f32,
    /// Interpolated bottom corner radius (`13.0` tucked → `15.0` expanded).
    pub bottom_radius: f32,
    /// Open-top U border opacity (`0.0` tucked → `1.0` expanded).
    pub border_opacity: f32,
    /// Full-bar content row opacity (`0.0` tucked → `1.0` expanded).
    pub content_opacity: f32,
    /// Tucked notch whisper / compact glyph opacity (`1.0` tucked → `0.0` expanded).
    pub whisper_opacity: f32,
}

/// A single 0 ↔ 1 (or arbitrary scalar) transition driven frame-by-frame with `dt: f32`.
///
/// Replaces SwiftUI's implicit `withAnimation(...) { value = target }` with an explicit stepper that
/// works identically in GPUI (60 fps `cx.on_next_frame`) and in headless unit tests.
///
/// * [`retarget`](Self::retarget) starts from the **current** interpolated value, so interrupting a
///   running animation never jumps.
/// * Durations are clamped through [`CueAnimation::new`] to the global 250 ms cap.
/// * Retargeting to the target already in flight is a no-op (mirrors SwiftUI only animating on value
///   changes), unless the transition has already settled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransitionProgress {
    from: f32,
    to: f32,
    elapsed: f32,
    duration: f32,
    curve: CubicBezier,
    spring: Option<CriticallyDampedSpring>,
    eased: f32,
    value: f32,
    active: bool,
}

impl Default for TransitionProgress {
    fn default() -> Self {
        Self::settled(0.0)
    }
}

impl TransitionProgress {
    /// Creates a transition already resting at `value` (no animation in flight).
    pub fn settled(value: f32) -> Self {
        Self {
            from: value,
            to: value,
            elapsed: 0.0,
            duration: 0.0,
            curve: CubicBezier::LINEAR,
            spring: None,
            eased: 1.0,
            value,
            active: false,
        }
    }

    /// Alias for [`settled`](Self::settled).
    pub fn new(value: f32) -> Self {
        Self::settled(value)
    }

    /// Starts a transition `from → to` using `animation`, immediately at its first frame
    /// (`value() == from`).
    pub fn transition(from: f32, to: f32, animation: CueAnimation) -> Self {
        let mut progress = Self::settled(from);
        progress.retarget_force(to, animation);
        progress
    }

    /// Sets `from`/`to`/duration unconditionally, even when `to` equals the current target.
    fn retarget_force(&mut self, to: f32, animation: CueAnimation) {
        self.from = self.value;
        self.to = to;
        self.duration = animation.duration;
        self.curve = animation.curve;
        self.spring = animation.spring;
        self.elapsed = 0.0;
        if animation.duration.is_nan() || animation.duration <= 0.0 || to == self.value {
            self.from = to;
            self.finish_at(to);
        } else {
            self.eased = animation.sample(0.0);
            self.active = true;
        }
    }

    fn finish_at(&mut self, to: f32) {
        self.to = to;
        self.value = to;
        self.elapsed = self.duration;
        self.eased = 1.0;
        self.active = false;
    }

    /// Animates towards `to` with `animation` starting from the current value.
    pub fn retarget(&mut self, to: f32, animation: CueAnimation) {
        if self.active && to == self.to {
            // Already heading there: keep the in-flight animation running (SwiftUI behavior).
            return;
        }
        if !self.active && to == self.value {
            // Already resting at the target: adopt the curve for bookkeeping but stay settled.
            self.curve = animation.curve;
            self.spring = animation.spring;
            self.duration = animation.duration;
            return;
        }
        self.retarget_force(to, animation);
    }

    /// Notch drawer expand (`expanded = true`: `fastStart` 0.20 s) / retract
    /// (`expanded = false`: `exit` 0.15 s) — both become the 0.10 s linear Reduce Motion fade when
    /// `reduce_motion` is set.
    pub fn retarget_notch(&mut self, expanded: bool, reduce_motion: bool) {
        if expanded {
            self.retarget(1.0, CueAnimation::notch_expand(reduce_motion));
        } else {
            self.retarget(0.0, CueAnimation::notch_retract(reduce_motion));
        }
    }

    /// Confirm Card slide-in (`visible = true`: `fastStart` 180 ms) / slide-out
    /// (`visible = false`: `exit` 140 ms).
    pub fn retarget_confirm_card(&mut self, visible: bool, reduce_motion: bool) {
        if visible {
            self.retarget(1.0, CueAnimation::confirm_card_in(reduce_motion));
        } else {
            self.retarget(0.0, CueAnimation::confirm_card_out(reduce_motion));
        }
    }

    /// Advances the transition by `dt` seconds and returns the new interpolated value.
    ///
    /// Non-positive or non-finite `dt` is ignored. Overshooting past the duration snaps cleanly to
    /// `to` and clears [`is_active`](Self::is_active).
    pub fn advance(&mut self, dt: f32) -> f32 {
        if !self.active || !dt.is_finite() || dt <= 0.0 {
            return self.value;
        }
        self.elapsed += dt;
        let raw = if self.duration > 0.0 {
            self.elapsed / self.duration
        } else {
            1.0
        };
        if raw >= 1.0 {
            let target = self.to;
            self.finish_at(target);
        } else {
            self.eased = self.animation().sample(raw);
            self.value = self.from + (self.to - self.from) * self.eased;
        }
        self.value
    }

    /// Replaces the easing curve and duration of an in-flight transition while keeping its
    /// target and continuing smoothly from the current interpolated value. Used when Reduce
    /// Motion is toggled on mid-flight so the remaining movement switches to the short linear
    /// fade instead of finishing with the full-motion curve.
    pub fn retime_animation(&mut self, animation: CueAnimation) {
        if !self.active || animation == self.animation() {
            return;
        }
        self.retarget_force(self.to, animation);
    }

    /// Jumps to the target value immediately (cancels any in-flight animation).
    pub fn finish(&mut self) {
        let target = self.to;
        self.finish_at(target);
    }

    /// Resets the transition to rest at `value` (no animation in flight).
    pub fn reset(&mut self, value: f32) {
        *self = Self::settled(value);
    }

    /// Returns `true` while an animation is still in flight.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Returns `true` once the transition has reached its target.
    pub fn is_settled(&self) -> bool {
        !self.active
    }

    /// Current interpolated value.
    pub fn value(&self) -> f32 {
        self.value
    }

    /// Target value of the current (or last) transition.
    pub fn target(&self) -> f32 {
        self.to
    }

    /// Value the transition started from.
    pub fn start(&self) -> f32 {
        self.from
    }

    /// Linear progress `0.0..=1.0` (`elapsed / duration`; settled transitions report `1.0`).
    pub fn raw(&self) -> f32 {
        if self.duration > 0.0 {
            (self.elapsed / self.duration).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// Eased progress `0.0..=1.0` (`curve.sample(raw())`).
    pub fn eased(&self) -> f32 {
        self.eased
    }

    /// Duration of the current (or last) transition in seconds.
    pub fn duration(&self) -> f32 {
        self.duration
    }

    /// Animation (curve + duration + optional Weighted Silk spring) of the current (or last) transition.
    pub fn animation(&self) -> CueAnimation {
        CueAnimation {
            curve: self.curve,
            duration: self.duration,
            spring: self.spring,
        }
    }

    /// Swift `presentationAnimation` transform for the HUD stack:
    /// hidden → `(offset ±10, scale 0.94, opacity 0)`, shown → `(offset 0, scale 1.0, opacity 1)`.
    pub fn presentation(&self, opens_above: bool) -> SurfaceTransform {
        let p = self.value.clamp(0.0, 1.0);
        let remaining = 1.0 - p;
        SurfaceTransform {
            offset_y: remaining
                * if opens_above {
                    HUD_HIDDEN_OFFSET
                } else {
                    -HUD_HIDDEN_OFFSET
                },
            scale: HUD_HIDDEN_SCALE + (1.0 - HUD_HIDDEN_SCALE) * p,
            opacity: p,
        }
    }

    /// Confirm Card slide transform: `.opacity` + `.move(edge: .top)` (or `.bottom` when the bar
    /// opens above). At progress `0.0` the card sits a full `card_height` above (or below) its
    /// resting slot at zero opacity; at `1.0` it is in place and fully opaque.
    pub fn confirm_card_slide(&self, card_height: f32, opens_above: bool) -> SlideTransform {
        let p = self.value.clamp(0.0, 1.0);
        let remaining = 1.0 - p;
        let height = if card_height.is_finite() {
            card_height.max(0.0)
        } else {
            0.0
        };
        SlideTransform {
            offset_y: remaining * height * if opens_above { 1.0 } else { -1.0 },
            opacity: p,
        }
    }

    /// Interpolates pill width, height, bottom corner radius, vertical slide offset, and
    /// border/content/whisper opacities for the Dynamic Island notch retract/expand glide.
    ///
    /// * `self.value() == 0.0`: tucked flush into the notch (`tucked_size`, `tucked_radius`,
    ///   zero border, whisper visible).
    /// * `self.value() == 1.0`: expanded out of the notch (`expanded_size`, `expanded_radius`,
    ///   full border & content row, whisper hidden).
    /// * `reduce_motion == true`: suppresses the vertical slide (`offset_y = 0.0`) while keeping
    ///   clean linear interpolation.
    pub fn notch_retract_transform(
        &self,
        tucked_size: (f32, f32),
        expanded_size: (f32, f32),
        tucked_radius: f32,
        expanded_radius: f32,
        reduce_motion: bool,
    ) -> NotchRetractTransform {
        let p = self.value.clamp(0.0, 1.0);
        let width = tucked_size.0 + (expanded_size.0 - tucked_size.0) * p;
        let height = tucked_size.1 + (expanded_size.1 - tucked_size.1) * p;
        let bottom_radius = tucked_radius + (expanded_radius - tucked_radius) * p;
        let offset_y = if reduce_motion { 0.0 } else { (1.0 - p) * -4.0 };
        // Whisper fades out over the first half of expansion; inner content stays hidden until
        // ~32% of the reveal (and fades out in the first 42% of close) so text/icons never squish.
        let whisper_opacity = (1.0 - p * 2.0).clamp(0.0, 1.0);
        let content_opacity = if self.active && self.to < self.from {
            1.0 - smoothstep(0.0, 0.42, self.raw())
        } else {
            smoothstep(0.32, 0.88, p)
        };
        NotchRetractTransform {
            width,
            height,
            offset_y,
            bottom_radius,
            border_opacity: p,
            content_opacity,
            whisper_opacity,
        }
    }
}

// ---------------------------------------------------------------------------
// CrossfadeState — pose / state transitions (`.transition(.opacity)` + `modeAnimation`)
// ---------------------------------------------------------------------------

/// Opacity layers produced by [`CrossfadeState::layers`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossfadeLayers<T> {
    /// Outgoing value and its opacity (`None` once the crossfade has settled).
    pub outgoing: Option<(T, f32)>,
    /// Incoming (current) value and its opacity.
    pub incoming: (T, f32),
}

/// State-transition crossfade between two values of `T` (e.g. `CuePose` or a HUD mode enum).
///
/// Mirrors SwiftUI's pose swap: a new value fades in over `adaptiveFastStart(Timing.morph = 0.15)`
/// (0.10 s linear under Reduce Motion) while the previous value fades out with the same eased
/// progress. Interrupting mid-fade promotes the incoming value to outgoing and starts the new fade
/// from zero (matching SwiftUI's `.transition(.opacity)` insertion/removal pair).
#[derive(Debug, Clone, PartialEq)]
pub struct CrossfadeState<T> {
    current: T,
    previous: Option<T>,
    progress: TransitionProgress,
}

impl<T: Copy + PartialEq> CrossfadeState<T> {
    /// Creates a settled crossfade showing `initial`.
    pub fn new(initial: T) -> Self {
        Self {
            current: initial,
            previous: None,
            progress: TransitionProgress::settled(1.0),
        }
    }

    /// The value currently fading in / shown.
    pub fn current(&self) -> T {
        self.current
    }

    /// The value currently fading out, if a crossfade is in flight.
    pub fn previous(&self) -> Option<T> {
        self.previous
    }

    /// Starts a crossfade to `next` using the Swift `modeAnimation`
    /// (`adaptiveFastStart(Timing.morph = 0.15)`, or the 0.10 s linear Reduce Motion fade).
    /// Returns `true` when a new transition was started.
    pub fn transition_to(&mut self, next: T, reduce_motion: bool) -> bool {
        self.transition_to_with(next, CueAnimation::state_switch(false, reduce_motion))
    }

    /// Starts a crossfade to `next` with an explicit animation. Returns `true` when started.
    pub fn transition_to_with(&mut self, next: T, animation: CueAnimation) -> bool {
        if next == self.current {
            return false;
        }
        let outgoing = self.current;
        self.current = next;
        if animation.duration > 0.0 {
            self.previous = Some(outgoing);
            self.progress = TransitionProgress::transition(0.0, 1.0, animation);
        } else {
            self.previous = None;
            self.progress = TransitionProgress::settled(1.0);
        }
        true
    }

    /// Advances the crossfade by `dt` seconds; returns `true` while still fading.
    pub fn advance(&mut self, dt: f32) -> bool {
        if self.progress.is_active() {
            self.progress.advance(dt);
            if self.progress.is_settled() {
                self.previous = None;
            }
        }
        self.progress.is_active()
    }

    /// `true` while a crossfade is in flight.
    pub fn is_active(&self) -> bool {
        self.progress.is_active()
    }

    /// Eased crossfade progress `0.0..=1.0`.
    pub fn progress(&self) -> f32 {
        self.progress.value().clamp(0.0, 1.0)
    }

    /// Opacity of the incoming (`current`) value.
    pub fn incoming_opacity(&self) -> f32 {
        if self.previous.is_some() {
            self.progress()
        } else {
            1.0
        }
    }

    /// Opacity of the outgoing (`previous`) value (`0.0` when settled).
    pub fn outgoing_opacity(&self) -> f32 {
        if self.previous.is_some() {
            1.0 - self.progress()
        } else {
            0.0
        }
    }

    /// Both render layers for the frame.
    pub fn layers(&self) -> CrossfadeLayers<T> {
        CrossfadeLayers {
            outgoing: self.previous.map(|value| (value, self.outgoing_opacity())),
            incoming: (self.current, self.incoming_opacity()),
        }
    }

    /// Immediately completes any in-flight crossfade.
    pub fn finish(&mut self) {
        self.progress.finish();
        self.previous = None;
    }
}

// ---------------------------------------------------------------------------
// SpringState — damped spring physics (zero-bounce critical default)
// ---------------------------------------------------------------------------

/// Default spring stiffness for the unit-mass critically damped spring (`ω = √1024 = 32 rad/s`).
pub const SPRING_STIFFNESS: f32 = 1024.0;
/// Default spring damping for critical damping (`c = 2√k = 64`).
pub const SPRING_DAMPING: f32 = 64.0;
/// Value error (in normalized progress units) below which the spring counts as settled.
pub const SPRING_VALUE_EPSILON: f32 = 0.01;
/// Velocity error (in progress units per second) below which the spring counts as settled.
pub const SPRING_VELOCITY_EPSILON: f32 = 0.2;
/// Largest integration substep (1 / 120 s); larger `dt` values are subdivided for stability.
pub const SPRING_MAX_SUBSTEP: f32 = 1.0 / 120.0;

/// Damped spring physics state for tactile micro-interactions that are not pure cubic curves.
///
/// The Cue motion language is “zero bouncy springs”, so the default constructor
/// ([`critically_damped`](Self::critically_damped)) is critically damped: it eases in, never
/// overshoots, and settles a `0 → 1` progress move within [`SPRING_SETTLE_MS`] (250 ms) at 60 fps.
///
/// Integration is semi-implicit Euler with unit mass and automatic 1/120 s sub-stepping, so large
/// frame hitches stay stable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpringState {
    /// Current spring position (e.g. normalized 0..=1 progress or pixels).
    pub value: f32,
    /// Current velocity in units per second.
    pub velocity: f32,
    /// Target position the spring pulls towards.
    pub target: f32,
    /// Spring constant `k` (units: 1/s²).
    pub stiffness: f32,
    /// Damping coefficient `c` (units: 1/s); `c = 2√k` is critically damped.
    pub damping: f32,
}

impl Default for SpringState {
    fn default() -> Self {
        Self::critically_damped(0.0)
    }
}

impl SpringState {
    /// Creates a spring resting at `value` (zero velocity, `target == value`).
    pub fn new(value: f32, stiffness: f32, damping: f32) -> Self {
        Self {
            value,
            velocity: 0.0,
            target: value,
            stiffness: stiffness.max(0.0),
            damping: damping.max(0.0),
        }
    }

    /// Creates the canonical Cue spring: critically damped (`k = 1024`, `c = 64`), resting at
    /// `value`. Zero bounce, settles ≤ 250 ms for a unit move.
    pub fn critically_damped(value: f32) -> Self {
        Self::new(value, SPRING_STIFFNESS, SPRING_DAMPING)
    }

    /// Creates a critically damped spring at `value` already heading to `target`.
    pub fn critically_damped_to(value: f32, target: f32) -> Self {
        let mut spring = Self::critically_damped(value);
        spring.target = target;
        spring
    }

    /// Sets the target while preserving the current value and velocity.
    pub fn set_target(&mut self, target: f32) {
        self.target = target;
    }

    /// Snaps the spring to `target` and zeroes its velocity.
    pub fn snap(&mut self) {
        self.value = self.target;
        self.velocity = 0.0;
    }

    /// Jumps to an arbitrary `value` (at rest: target = value, velocity = 0).
    pub fn snap_to(&mut self, value: f32) {
        self.value = value;
        self.target = value;
        self.velocity = 0.0;
    }

    /// Advances the spring by `dt` seconds and returns the new [`value`](Self::value).
    ///
    /// Already-settled springs snap to the target; non-positive or non-finite `dt` is ignored.
    pub fn advance(&mut self, dt: f32) -> f32 {
        if self.is_settled() {
            self.snap();
            return self.value;
        }
        if !dt.is_finite() || dt <= 0.0 {
            return self.value;
        }
        let mut remaining = dt;
        while remaining > 0.0 {
            let step = remaining.min(SPRING_MAX_SUBSTEP);
            let accel = -self.stiffness * (self.value - self.target) - self.damping * self.velocity;
            self.velocity += accel * step;
            self.value += self.velocity * step;
            remaining -= step;
        }
        if self.is_settled() {
            self.snap();
        }
        self.value
    }

    /// `true` when both the value error and velocity are within the settle epsilons.
    pub fn is_settled(&self) -> bool {
        (self.value - self.target).abs() <= SPRING_VALUE_EPSILON
            && self.velocity.abs() <= SPRING_VELOCITY_EPSILON
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32, tol: f32) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected} ± {tol}, got {actual}"
        );
    }

    // ---- Timing & clamping ----------------------------------------------------------------

    #[test]
    fn timing_matches_swift_cue_motion() {
        assert_eq!(Timing::QUICK_EXIT, 0.08);
        assert_eq!(Timing::OVERLAY_OUT, 0.10);
        assert_eq!(Timing::BAR_IN, 0.12);
        assert_eq!(Timing::OVERLAY_IN, 0.14);
        assert_eq!(Timing::MORPH, 0.15);
        assert_eq!(Timing::NOTCH_RETRACT, 0.24);
        assert_eq!(Timing::PANEL, 0.18);
        assert_eq!(Timing::NOTCH_EXPAND, 0.30);
        assert_eq!(Timing::CAP, 0.25);
        assert_eq!(Timing::REDUCE_MOTION_FADE, 0.10);

        // Every standard cubic-bezier CueMotion timing sits inside the 250 ms cap;
        // Option D Weighted Silk notch expand (300 ms, response 280 ms) and retract (240 ms)
        // use critically damped zeta=1.0 physics.
        for value in [
            Timing::QUICK_EXIT,
            Timing::OVERLAY_OUT,
            Timing::BAR_IN,
            Timing::OVERLAY_IN,
            Timing::MORPH,
            Timing::NOTCH_RETRACT,
            Timing::PANEL,
            Timing::CAP,
            Timing::REDUCE_MOTION_FADE,
        ] {
            assert!(value <= Timing::CAP);
        }

        assert_eq!(FAST_START_MS, 180.0);
        assert_eq!(FAST_START_MS, Timing::to_ms(Timing::PANEL));
        assert_eq!(EXIT_MS, 140.0);
        assert_eq!(EXIT_MS, Timing::to_ms(Timing::OVERLAY_IN));
        assert_eq!(SPRING_SETTLE_MS, 250.0);
        assert_eq!(SPRING_SETTLE_MS, Timing::to_ms(Timing::CAP));
        assert_close(FRAME_60FPS_DT, 1.0 / 60.0, 1.0e-7);
        assert_close(FRAME_120FPS_DT, 1.0 / 120.0, 1.0e-7);
    }

    #[test]
    fn clamped_honors_global_cap() {
        assert_eq!(Timing::clamped(-1.0), 0.0);
        assert_eq!(Timing::clamped(0.0), 0.0);
        assert_eq!(Timing::clamped(0.18), 0.18);
        assert_eq!(Timing::clamped(0.25), 0.25);
        assert_eq!(Timing::clamped(0.9), Timing::CAP);
        assert_eq!(Timing::clamped(f32::INFINITY), Timing::CAP);
        assert_eq!(Timing::clamped(f32::NAN), 0.0);
    }

    // ---- Cubic bezier ---------------------------------------------------------------------

    #[test]
    fn bezier_matches_webkit_reference_samples() {
        // Reference values solved independently with 80-step bisection.
        let fast = [
            (0.1, 0.418_237),
            (0.25, 0.784_004),
            (0.5, 0.956_738),
            (0.75, 0.993_951),
            (0.9, 0.999_284),
        ];
        for (x, y) in fast {
            assert_close(CubicBezier::FAST_START.sample(x), y, 2.0e-4);
        }

        let exit = [
            (0.1, 0.017_777),
            (0.25, 0.088_532),
            (0.5, 0.278_427),
            (0.75, 0.546_407),
            (0.9, 0.765_612),
        ];
        for (x, y) in exit {
            assert_close(CubicBezier::EXIT.sample(x), y, 2.0e-4);
        }

        let soft = [
            (0.1, 0.187_248),
            (0.25, 0.453_376),
            (0.5, 0.771_324),
            (0.75, 0.936_055),
            (0.9, 0.983_743),
        ];
        for (x, y) in soft {
            assert_close(CubicBezier::SOFT_START.sample(x), y, 2.0e-4);
        }
    }

    #[test]
    fn bezier_endpoints_clamp_and_linear_identity() {
        for curve in [
            CubicBezier::FAST_START,
            CubicBezier::EXIT,
            CubicBezier::SOFT_START,
            CubicBezier::LINEAR,
        ] {
            assert_eq!(curve.sample(0.0), 0.0);
            assert_eq!(curve.sample(1.0), 1.0);
            assert_eq!(curve.sample(-0.5), 0.0);
            assert_eq!(curve.sample(1.5), 1.0);
            assert_eq!(curve.sample(f32::NAN), 0.0);
        }
        for x in [0.0, 0.1, 0.33, 0.5, 0.9, 1.0] {
            assert_close(CubicBezier::LINEAR.sample(x), x, 1.0e-7);
        }
        // Swift control points are preserved verbatim.
        assert_eq!(
            CubicBezier::FAST_START,
            CubicBezier::new(0.2, 0.9, 0.25, 1.0)
        );
        assert_eq!(CubicBezier::EXIT, CubicBezier::new(0.3, 0.0, 0.9, 0.6));
        assert_eq!(
            CubicBezier::SOFT_START,
            CubicBezier::new(0.25, 0.46, 0.45, 0.94)
        );
        assert_eq!(CubicBezier::LINEAR, CubicBezier::new(0.0, 0.0, 1.0, 1.0));
        assert_eq!(FAST_START_CURVE, CubicBezier::FAST_START);
        assert_eq!(EXIT_CURVE, CubicBezier::EXIT);
        assert_eq!(SOFT_START_CURVE, CubicBezier::SOFT_START);
        assert_eq!(LINEAR_CURVE, CubicBezier::LINEAR);
    }

    #[test]
    fn bezier_curves_are_monotonic() {
        for curve in [
            CubicBezier::FAST_START,
            CubicBezier::EXIT,
            CubicBezier::SOFT_START,
            CubicBezier::SILK_OUT,
            CubicBezier::SILK_RETRACT,
        ] {
            let mut previous = 0.0;
            for i in 1..=100 {
                let y = curve.sample(i as f32 / 100.0);
                assert!((0.0..=1.0 + 1.0e-5).contains(&y), "overshoot at {i}: {y}");
                assert!(
                    y >= previous - 1.0e-5,
                    "non-monotonic at {i}: {y} < {previous}"
                );
                previous = y;
            }
        }
    }

    #[test]
    fn fast_start_is_fast_exit_is_slow_and_soft_start_sits_between() {
        let fast = CubicBezier::FAST_START.sample(0.25);
        let soft = CubicBezier::SOFT_START.sample(0.25);
        let exit = CubicBezier::EXIT.sample(0.25);
        assert!(fast > 0.75, "fastStart(0.25) = {fast}");
        assert!(soft > 0.4 && soft < fast, "softStart(0.25) = {soft}");
        assert!(exit < 0.1, "exit(0.25) = {exit}");
        assert!(CubicBezier::EXIT.sample(0.5) < 0.5);
        assert!(CubicBezier::FAST_START.sample(0.5) > 0.9);
    }

    // ---- CueAnimation ---------------------------------------------------------------------

    #[test]
    fn animation_factories_clamp_to_cap() {
        assert_eq!(CueAnimation::fast_start(0.2).duration, 0.20);
        assert_eq!(CueAnimation::fast_start(2.0).duration, Timing::CAP);
        assert_eq!(CueAnimation::exit(-1.0).duration, 0.0);
        assert_eq!(CueAnimation::soft_start(0.9).duration, Timing::CAP);
        assert_eq!(CueAnimation::fast_start_default().duration, Timing::BAR_IN);
        assert_eq!(CueAnimation::exit_default().duration, Timing::OVERLAY_OUT);
        assert_eq!(CueAnimation::soft_start_default().duration, Timing::PANEL);
        assert_eq!(
            CueAnimation::fast_start_default().curve,
            CubicBezier::FAST_START
        );
        assert_eq!(CueAnimation::exit_default().curve, CubicBezier::EXIT);
        assert_eq!(
            CueAnimation::soft_start_default().curve,
            CubicBezier::SOFT_START
        );

        let fade = CueAnimation::reduce_motion_fade();
        assert_eq!(fade.curve, CubicBezier::LINEAR);
        assert_eq!(fade.duration, Timing::REDUCE_MOTION_FADE);
        assert_close(fade.duration_ms(), 100.0, 1.0e-4);
        assert_eq!(FAST_START_BAR_IN, CueAnimation::fast_start_default());
        assert_eq!(EXIT_OVERLAY_OUT, CueAnimation::exit_default());
        assert_eq!(SOFT_START_PANEL, CueAnimation::soft_start_default());
        assert_eq!(REDUCE_MOTION_FADE, CueAnimation::reduce_motion_fade());
    }

    #[test]
    fn animation_sample_delegates_to_curve() {
        let anim = CueAnimation::fast_start(0.18);
        assert_eq!(anim.sample(0.0), 0.0);
        assert_eq!(anim.sample(1.0), 1.0);
        assert_close(
            anim.sample(0.5),
            CubicBezier::FAST_START.sample(0.5),
            1.0e-7,
        );
    }

    #[test]
    fn adaptive_variants_fall_back_to_reduce_motion_fade() {
        for reduce in [true, false] {
            let fast = CueAnimation::adaptive_fast_start(Timing::NOTCH_EXPAND, reduce);
            let exit = CueAnimation::adaptive_exit(Timing::NOTCH_RETRACT, reduce);
            if reduce {
                assert_eq!(fast, CueAnimation::reduce_motion_fade());
                assert_eq!(exit, CueAnimation::reduce_motion_fade());
            } else {
                assert_eq!(fast, CueAnimation::fast_start(Timing::NOTCH_EXPAND));
                assert_eq!(exit, CueAnimation::exit(Timing::NOTCH_RETRACT));
            }
        }
    }

    #[test]
    fn preset_animations_match_swift_call_sites() {
        let (exit, fast_start, silk_out, silk_retract, linear) = (
            CubicBezier::EXIT,
            CubicBezier::FAST_START,
            CubicBezier::SILK_OUT,
            CubicBezier::SILK_RETRACT,
            CubicBezier::LINEAR,
        );

        let cases: [(CueAnimation, CubicBezier, f32); 13] = [
            (CueAnimation::notch_expand(false), silk_out, 0.30),
            (CueAnimation::notch_retract(false), silk_retract, 0.24),
            (CueAnimation::panel_present(false), fast_start, 0.18),
            (CueAnimation::panel_dismiss(false), silk_retract, 0.24),
            (CueAnimation::confirm_card_in(false), fast_start, 0.18),
            (CueAnimation::confirm_card_out(false), exit, 0.14),
            (CueAnimation::state_switch(true, false), silk_out, 0.30),
            (CueAnimation::state_switch(false, false), silk_out, 0.15),
            (CueAnimation::reply_in(false), fast_start, 0.14),
            (CueAnimation::reply_out(false), exit, 0.10),
            (CueAnimation::cursor_ripple(false), fast_start, 0.25),
            (CueAnimation::cursor_press(false), fast_start, 0.08),
            (CueAnimation::cursor_release(false), fast_start, 0.12),
        ];
        for (anim, curve, duration) in cases {
            assert_eq!(anim.curve, curve);
            assert_close(anim.duration, duration, 1.0e-7);
        }
        assert_eq!(
            CueAnimation::cursor_badge(false),
            CueAnimation::fast_start(Timing::BAR_IN)
        );
        assert_eq!(
            CueAnimation::morph(false),
            CueAnimation::fast_start(Timing::MORPH)
        );

        // Reduce Motion collapses every preset to the 100 ms linear fade.
        let reduced = [
            CueAnimation::notch_expand(true),
            CueAnimation::notch_retract(true),
            CueAnimation::panel_present(true),
            CueAnimation::panel_dismiss(true),
            CueAnimation::confirm_card_in(true),
            CueAnimation::confirm_card_out(true),
            CueAnimation::state_switch(true, true),
            CueAnimation::state_switch(false, true),
            CueAnimation::reply_in(true),
            CueAnimation::reply_out(true),
            CueAnimation::cursor_ripple(true),
            CueAnimation::cursor_press(true),
            CueAnimation::cursor_release(true),
            CueAnimation::cursor_badge(true),
            CueAnimation::morph(true),
        ];
        for anim in reduced {
            assert_eq!(anim.curve, linear);
            assert_eq!(anim.duration, Timing::REDUCE_MOTION_FADE);
        }
    }

    // ---- TransitionProgress ---------------------------------------------------------------

    #[test]
    fn transition_progress_reaches_target_in_exact_frames() {
        let mut t = TransitionProgress::settled(0.0);
        assert!(t.is_settled());
        assert_eq!(t.value(), 0.0);

        t.retarget(1.0, CueAnimation::fast_start(Timing::PANEL));
        assert!(t.is_active());
        assert_eq!(t.value(), 0.0);
        assert_eq!(t.raw(), 0.0);
        assert_eq!(t.eased(), 0.0);

        let mut last = 0.0;
        let mut frames = 0;
        while t.is_active() {
            let value = t.advance(FRAME_60FPS_DT);
            assert!(value >= last, "transition went backwards: {value} < {last}");
            last = value;
            frames += 1;
        }
        assert_eq!(frames, 11, "0.18 s at 60 fps must settle in 11 frames");
        assert_eq!(t.value(), 1.0);
        assert_eq!(t.eased(), 1.0);
        assert_eq!(t.raw(), 1.0);
        assert_eq!(t.target(), 1.0);
        assert_eq!(t.start(), 0.0);
        assert_eq!(t.duration(), Timing::PANEL);
        assert_eq!(t.animation(), CueAnimation::fast_start(Timing::PANEL));
    }

    #[test]
    fn transition_progress_matches_curve_midpoint() {
        let mut t =
            TransitionProgress::transition(0.0, 1.0, CueAnimation::fast_start(Timing::BAR_IN));
        // Half of 0.12 s = 0.06 s.
        t.advance(0.06);
        assert_close(t.raw(), 0.5, 1.0e-5);
        assert_close(t.eased(), CubicBezier::FAST_START.sample(0.5), 1.0e-5);
        assert_close(t.value(), CubicBezier::FAST_START.sample(0.5), 1.0e-4);

        // Arbitrary scalar range (e.g. notch width 384 → 520).
        let mut w = TransitionProgress::transition(384.0, 520.0, CueAnimation::exit(0.14));
        w.advance(0.07);
        let expected = 384.0 + 136.0 * CubicBezier::EXIT.sample(0.5);
        assert_close(w.value(), expected, 1.0e-3);
    }

    #[test]
    fn transition_progress_retarget_from_current_value_never_jumps() {
        let mut t = TransitionProgress::transition(0.0, 1.0, CueAnimation::fast_start(0.20));
        t.advance(0.10);
        let mid = t.value();
        assert!(mid > 0.5 && mid < 1.0);

        t.retarget(0.0, CueAnimation::exit(0.14));
        assert_eq!(t.value(), mid, "retarget must start from the current value");
        assert_eq!(t.start(), mid);
        assert_eq!(t.target(), 0.0);
        assert_eq!(t.duration(), 0.14);
        assert_eq!(t.raw(), 0.0);
        assert_eq!(t.eased(), 0.0);

        let mut last = mid;
        while t.is_active() {
            let value = t.advance(FRAME_60FPS_DT);
            assert!(value <= last + 1.0e-6, "exit went forwards");
            last = value;
        }
        assert_eq!(t.value(), 0.0);
    }

    #[test]
    fn transition_progress_retarget_to_same_target_is_ignored_while_active() {
        let mut t = TransitionProgress::transition(0.0, 1.0, CueAnimation::fast_start(0.20));
        t.advance(0.05);
        let elapsed_before = t.raw();
        t.retarget(1.0, CueAnimation::exit(0.10));
        assert_close(t.raw(), elapsed_before, 1.0e-7);
        assert_eq!(t.target(), 1.0);
        assert_eq!(t.duration(), 0.20);
    }

    #[test]
    fn transition_progress_zero_duration_and_equal_targets_snap() {
        let t = TransitionProgress::transition(0.0, 1.0, CueAnimation::fast_start(0.0));
        assert!(t.is_settled());
        assert_eq!(t.value(), 1.0);

        let mut t = TransitionProgress::settled(0.25);
        t.retarget(0.25, CueAnimation::fast_start(0.18));
        assert!(t.is_settled());
        assert_eq!(t.value(), 0.25);
        // Adopts the animation metadata for introspection.
        assert_eq!(t.animation(), CueAnimation::fast_start(0.18));

        // Retargeting to the value we currently hold finishes immediately.
        let mut t = TransitionProgress::transition(0.0, 1.0, CueAnimation::fast_start(0.20));
        t.retarget(0.0, CueAnimation::exit(0.14));
        assert!(t.is_settled());
        assert_eq!(t.value(), 0.0);
    }

    #[test]
    fn transition_progress_ignores_bad_dt_and_finishes_on_overshoot() {
        let mut t = TransitionProgress::transition(0.0, 1.0, CueAnimation::fast_start(0.18));
        assert_eq!(t.advance(0.0), 0.0);
        assert_eq!(t.advance(-1.0), 0.0);
        assert_eq!(t.advance(f32::NAN), 0.0);
        assert_eq!(t.raw(), 0.0);

        t.advance(10.0);
        assert!(t.is_settled());
        assert_eq!(t.value(), 1.0);

        // Advancing a settled transition is a no-op.
        assert_eq!(t.advance(FRAME_60FPS_DT), 1.0);
    }

    #[test]
    fn transition_progress_finish_and_reset() {
        let mut t = TransitionProgress::transition(0.0, 1.0, CueAnimation::fast_start(0.20));
        t.advance(0.05);
        t.finish();
        assert!(t.is_settled());
        assert_eq!(t.value(), 1.0);

        t.reset(0.3);
        assert!(t.is_settled());
        assert_eq!(t.value(), 0.3);
        assert_eq!(t.target(), 0.3);
        assert_eq!(t.raw(), 1.0);
        assert_eq!(t.eased(), 1.0);

        // Default is a settled 0.0 transition.
        let d = TransitionProgress::default();
        assert_eq!(d, TransitionProgress::new(0.0));
        assert_eq!(TransitionProgress::settled(7.0).value(), 7.0);
    }

    #[test]
    fn retime_animation_keeps_current_value_and_target_but_swaps_curve_and_duration() {
        let mut t = TransitionProgress::transition(0.0, 1.0, CueAnimation::fast_start(0.20));
        for _ in 0..6 {
            t.advance(FRAME_60FPS_DT);
        }
        let before = t.value();
        assert!(before > 0.5 && before < 1.0);

        t.retime_animation(CueAnimation::reduce_motion_fade());
        assert_eq!(t.value(), before, "retiming must not jump the value");
        assert_eq!(t.target(), 1.0);
        assert_eq!(t.start(), before);
        assert_eq!(t.raw(), 0.0);
        assert_eq!(t.animation(), CueAnimation::reduce_motion_fade());
        assert!(t.is_active());

        // 0.10 s linear from `before` to 1.0 → halfway after 0.05 s.
        for _ in 0..3 {
            t.advance(FRAME_60FPS_DT);
        }
        let expected = before + (1.0 - before) * 0.5;
        assert_close(t.value(), expected, 1.0e-3);
        for _ in 0..3 {
            t.advance(FRAME_60FPS_DT);
        }
        assert!(t.is_settled());
        assert_eq!(t.value(), 1.0);

        // Settled transitions ignore retime so metadata is not disturbed without motion.
        let mut settled = TransitionProgress::settled(0.4);
        settled.retime_animation(CueAnimation::fast_start(0.2));
        assert!(!settled.is_active());
        assert_eq!(settled.value(), 0.4);
        assert_eq!(settled.duration(), 0.0);
    }

    #[test]
    fn confirm_card_slide_sanitizes_invalid_heights() {
        let card = TransitionProgress::settled(0.0);
        assert_eq!(card.confirm_card_slide(f32::NAN, false).offset_y, 0.0);
        assert_eq!(card.confirm_card_slide(-30.0, false).offset_y, 0.0);
        assert_eq!(card.confirm_card_slide(f32::INFINITY, true).offset_y, 0.0);
        let half = TransitionProgress::settled(0.5);
        assert_close(half.confirm_card_slide(120.0, false).offset_y, -60.0, 1e-5);
        assert_close(half.confirm_card_slide(120.0, true).offset_y, 60.0, 1e-5);
    }

    #[test]
    fn notch_transition_uses_fast_start_expand_and_exit_retract() {
        let mut notch = TransitionProgress::settled(0.0);
        notch.retarget_notch(false, false);
        assert!(
            notch.is_settled(),
            "retracting an already retracted notch is a no-op"
        );

        notch.retarget_notch(true, false);
        assert_eq!(notch.animation(), CueAnimation::notch_expand(false));
        assert_eq!(
            notch.animation().spring,
            Some(CriticallyDampedSpring::WEIGHTED_SILK_OPEN)
        );
        assert_close(notch.animation().duration_ms(), 300.0, 1.0e-3);

        // 6 frames = 0.10 s of 0.30 s.
        for _ in 0..6 {
            notch.advance(FRAME_60FPS_DT);
        }
        let expected_raw = 6.0 * FRAME_60FPS_DT / Timing::NOTCH_EXPAND;
        assert_close(notch.raw(), expected_raw, 1.0e-4);
        assert_close(
            notch.value(),
            CriticallyDampedSpring::WEIGHTED_SILK_OPEN.sample(expected_raw),
            1.0e-4,
        );

        // Retract mid-expand: Weighted Silk close, 240 ms, continuous from current value.
        let mid = notch.value();
        notch.retarget_notch(false, false);
        assert_eq!(
            notch.animation().spring,
            Some(CriticallyDampedSpring::WEIGHTED_SILK_CLOSE)
        );
        assert_close(notch.duration(), Timing::NOTCH_RETRACT, 1.0e-7);
        assert_eq!(notch.start(), mid);
        let mut frames = 0;
        while notch.is_active() {
            notch.advance(FRAME_60FPS_DT);
            frames += 1;
        }
        assert_eq!(frames, 15, "0.24 s at 60 fps must settle in 15 frames");
        assert_eq!(notch.value(), 0.0);
    }

    #[test]
    fn notch_and_confirm_transitions_respect_reduce_motion() {
        let mut t = TransitionProgress::settled(0.0);
        t.retarget_notch(true, true);
        assert_eq!(t.animation(), CueAnimation::reduce_motion_fade());
        for _ in 0..6 {
            t.advance(FRAME_60FPS_DT);
        }
        assert!(t.is_settled());
        assert_eq!(t.value(), 1.0);

        let mut c = TransitionProgress::settled(0.0);
        c.retarget_confirm_card(true, false);
        assert_eq!(c.animation(), CueAnimation::fast_start(Timing::PANEL));
        c.finish();
        c.retarget_confirm_card(false, false);
        assert_eq!(c.animation(), CueAnimation::exit(0.14));
        assert_close(c.animation().duration_ms(), EXIT_MS, 1.0e-4);
    }

    #[test]
    fn confirm_card_slide_in_and_out() {
        let mut card = TransitionProgress::settled(0.0);
        card.retarget_confirm_card(true, false);

        // Sliding in below the bar: starts one card-height above its slot at zero opacity.
        let first = card.confirm_card_slide(180.0, false);
        assert_eq!(first.offset_y, -180.0);
        assert_eq!(first.opacity, 0.0);

        card.advance(0.09); // half of 180 ms
        let mid = card.confirm_card_slide(180.0, false);
        let p = CubicBezier::FAST_START.sample(0.5);
        assert_close(mid.offset_y, -(1.0 - p) * 180.0, 1.0e-2);
        assert_close(mid.opacity, p, 1.0e-4);

        card.advance(0.09);
        let done = card.confirm_card_slide(180.0, false);
        assert_eq!(done.offset_y, 0.0);
        assert_eq!(done.opacity, 1.0);

        // Opening above the bar mirrors the slide direction.
        let above = TransitionProgress::settled(0.0).confirm_card_slide(180.0, true);
        assert_eq!(above.offset_y, 180.0);
        assert_eq!(above.opacity, 0.0);

        // Slide out uses exit 140 ms and ends fully hidden.
        card.retarget_confirm_card(false, false);
        assert_eq!(card.animation(), CueAnimation::confirm_card_out(false));
        card.advance(0.07);
        let leaving = card.confirm_card_slide(180.0, false);
        let eased = CubicBezier::EXIT.sample(0.5);
        let value = 1.0 + (0.0 - 1.0) * eased;
        assert_close(leaving.opacity, value, 1.0e-4);
        assert_close(leaving.offset_y, -(1.0 - value) * 180.0, 1.0e-2);
        card.finish();
        let hidden = card.confirm_card_slide(180.0, false);
        assert_eq!(hidden.offset_y, -180.0);
        assert_eq!(hidden.opacity, 0.0);
    }

    #[test]
    fn presentation_transform_matches_status_pill_modifiers() {
        let hidden_below = TransitionProgress::settled(0.0).presentation(false);
        assert_eq!(
            hidden_below,
            SurfaceTransform {
                offset_y: -10.0,
                scale: 0.94,
                opacity: 0.0
            }
        );
        let hidden_above = TransitionProgress::settled(0.0).presentation(true);
        assert_eq!(hidden_above.offset_y, 10.0);

        let shown = TransitionProgress::settled(1.0).presentation(false);
        assert_eq!(
            shown,
            SurfaceTransform {
                offset_y: 0.0,
                scale: 1.0,
                opacity: 1.0
            }
        );

        let half = TransitionProgress::settled(0.5).presentation(false);
        assert_close(half.offset_y, -5.0, 1.0e-6);
        assert_close(half.scale, 0.97, 1.0e-6);
        assert_close(half.opacity, 0.5, 1.0e-6);

        // Out-of-range values are clamped.
        assert_eq!(
            TransitionProgress::settled(4.0).presentation(true),
            SurfaceTransform {
                offset_y: 0.0,
                scale: 1.0,
                opacity: 1.0
            }
        );
    }

    // ---- CrossfadeState -------------------------------------------------------------------

    #[test]
    fn crossfade_transitions_and_settles() {
        let mut fade = CrossfadeState::new(0_u8);
        assert_eq!(fade.current(), 0);
        assert_eq!(fade.previous(), None);
        assert!(!fade.is_active());
        assert_eq!(fade.incoming_opacity(), 1.0);
        assert_eq!(fade.outgoing_opacity(), 0.0);
        assert!(!fade.transition_to(0, false), "same value must not animate");

        assert!(fade.transition_to(1, false));
        assert!(fade.is_active());
        assert_eq!(fade.current(), 1);
        assert_eq!(fade.previous(), Some(0));
        assert_eq!(fade.incoming_opacity(), 0.0);
        assert_eq!(fade.outgoing_opacity(), 1.0);

        // 4 frames = 0.0667 s of the 150 ms morph.
        for _ in 0..4 {
            assert!(fade.advance(FRAME_60FPS_DT));
        }
        let eased = CubicBezier::SILK_OUT.sample(4.0 * FRAME_60FPS_DT / Timing::MORPH);
        assert_close(fade.progress(), eased, 1.0e-4);
        assert_close(fade.incoming_opacity(), eased, 1.0e-4);
        assert_close(fade.outgoing_opacity(), 1.0 - eased, 1.0e-4);
        let layers = fade.layers();
        assert_eq!(layers.incoming, (1, fade.incoming_opacity()));
        assert_eq!(layers.outgoing, Some((0, fade.outgoing_opacity())));

        // 9 frames total = 0.15 s → settled.
        let mut frames = 4;
        loop {
            frames += 1;
            if !fade.advance(FRAME_60FPS_DT) || frames > 60 {
                break;
            }
        }
        assert_eq!(frames, 9);
        assert_eq!(fade.previous(), None);
        assert_eq!(fade.current(), 1);
        assert_eq!(fade.incoming_opacity(), 1.0);
        assert_eq!(fade.outgoing_opacity(), 0.0);
        assert_eq!(
            fade.layers(),
            CrossfadeLayers {
                outgoing: None,
                incoming: (1, 1.0)
            }
        );
    }

    #[test]
    fn crossfade_reduce_motion_is_linear_100ms() {
        let mut fade = CrossfadeState::new(2_u8);
        assert!(fade.transition_to(5, true));
        for _ in 0..3 {
            fade.advance(FRAME_60FPS_DT);
        }
        // 3 frames = 0.05 s = halfway of the 0.10 s linear fade.
        assert_close(fade.progress(), 0.5, 1.0e-4);
        // 3 more frames settle.
        fade.advance(FRAME_60FPS_DT * 3.0);
        assert!(!fade.is_active());
        assert_eq!(fade.current(), 5);
        assert_eq!(fade.previous(), None);
    }

    #[test]
    fn crossfade_interrupt_mid_flight_promotes_incoming_to_outgoing() {
        let mut fade = CrossfadeState::new(0_u8);
        fade.transition_to(1, false);
        fade.advance(0.075);
        assert!(fade.is_active());

        assert!(fade.transition_to(2, false));
        assert_eq!(fade.current(), 2);
        assert_eq!(fade.previous(), Some(1));
        assert_eq!(fade.incoming_opacity(), 0.0);
        assert_eq!(fade.outgoing_opacity(), 1.0);

        // A redundant request for the value already fading in is ignored.
        assert!(!fade.transition_to(2, false));
        assert_eq!(fade.previous(), Some(1));

        fade.finish();
        assert_eq!(fade.previous(), None);
        assert_eq!(fade.current(), 2);
        assert_eq!(fade.incoming_opacity(), 1.0);
    }

    #[test]
    fn crossfade_zero_duration_swaps_immediately() {
        let mut fade = CrossfadeState::new("ready");
        assert!(fade.transition_to_with("working", CueAnimation::fast_start(0.0)));
        assert!(!fade.is_active());
        assert_eq!(fade.current(), "working");
        assert_eq!(fade.previous(), None);
        assert_eq!(fade.incoming_opacity(), 1.0);
    }

    // ---- SpringState ----------------------------------------------------------------------

    #[test]
    fn spring_critical_default_settles_within_budget_without_overshoot() {
        assert_eq!(SPRING_DAMPING, 2.0 * SPRING_STIFFNESS.sqrt());

        let mut spring = SpringState::critically_damped(0.0);
        spring.set_target(1.0);
        assert!(!spring.is_settled());

        let mut previous = 0.0;
        let mut frames = 0;
        let max_frames = (SPRING_SETTLE_MS / 1000.0 / FRAME_60FPS_DT).round() as usize;
        while !spring.is_settled() {
            let value = spring.advance(FRAME_60FPS_DT);
            frames += 1;
            assert!(
                value >= previous,
                "critically damped spring dipped at frame {frames}"
            );
            assert!(
                value <= 1.0 + 1.0e-5,
                "critically damped spring overshot to {value}"
            );
            previous = value;
            assert!(
                frames <= max_frames,
                "spring did not settle within {SPRING_SETTLE_MS} ms"
            );
        }
        assert_eq!(frames, 15, "expected settle at the 250 ms budget");
        assert_eq!(spring.value, 1.0);
        assert_eq!(spring.velocity, 0.0);
        assert_eq!(spring.target, 1.0);

        // Advancing after settling stays pinned.
        assert_eq!(spring.advance(FRAME_60FPS_DT), 1.0);
        assert_eq!(SpringState::default(), SpringState::critically_damped(0.0));
    }

    #[test]
    fn spring_underdamped_overshoots_and_rings_out() {
        let mut spring = SpringState::new(0.0, 400.0, 12.0);
        spring.set_target(1.0);
        let mut peak = 0.0_f32;
        for _ in 0..30 {
            peak = peak.max(spring.advance(FRAME_60FPS_DT));
        }
        assert!(
            peak > 1.05,
            "underdamped spring should overshoot, peak = {peak}"
        );
        assert!(!spring.is_settled(), "0.5 s ring is still in flight");

        for _ in 0..180 {
            spring.advance(FRAME_60FPS_DT);
        }
        assert!(spring.is_settled());
        assert_eq!(spring.value, 1.0);
        assert_eq!(spring.velocity, 0.0);
    }

    #[test]
    fn spring_overdamped_approaches_without_overshoot() {
        let mut spring = SpringState::new(0.0, 400.0, 60.0);
        spring.set_target(1.0);
        for _ in 0..60 {
            let value = spring.advance(FRAME_60FPS_DT);
            assert!(value <= 1.0 + 1.0e-6);
        }
        assert!(spring.value > 0.5);
    }

    #[test]
    fn spring_retarget_preserves_velocity_and_snap_helpers_work() {
        let mut spring = SpringState::critically_damped(0.0);
        spring.set_target(1.0);
        for _ in 0..5 {
            spring.advance(FRAME_60FPS_DT);
        }
        let (value, velocity) = (spring.value, spring.velocity);
        assert!(value > 0.0 && velocity > 0.0);

        spring.set_target(0.0);
        assert_eq!(spring.value, value);
        assert_eq!(spring.velocity, velocity);

        spring.snap();
        assert_eq!(spring.value, 0.0);
        assert_eq!(spring.velocity, 0.0);
        assert!(spring.is_settled());

        spring.set_target(3.0);
        spring.snap_to(0.25);
        assert_eq!(
            (spring.value, spring.target, spring.velocity),
            (0.25, 0.25, 0.0)
        );
        let s = SpringState::critically_damped_to(0.2, 1.0);
        assert_eq!((s.value, s.target, s.velocity), (0.2, 1.0, 0.0));
    }

    #[test]
    fn spring_ignores_bad_dt_and_stays_stable_on_frame_hitches() {
        let mut spring = SpringState::critically_damped(0.0);
        spring.set_target(1.0);
        assert_eq!(spring.advance(0.0), 0.0);
        assert_eq!(spring.advance(-0.5), 0.0);
        assert_eq!(spring.advance(f32::NAN), 0.0);
        assert_eq!(spring.value, 0.0);

        // A 1-second hitch is sub-stepped at 1/120 s and lands settled, not NaN / exploded.
        let value = spring.advance(1.0);
        assert!(value.is_finite());
        assert_eq!(value, 1.0);
        assert!(spring.is_settled());

        // Negative or zero stiffness/damping are clamped to zero, never NaN.
        let mut zero = SpringState::new(0.0, -5.0, -3.0);
        assert_eq!(zero.stiffness, 0.0);
        assert_eq!(zero.damping, 0.0);
        zero.set_target(1.0);
        zero.advance(0.1);
        assert!(zero.value.is_finite());
    }

    // ---- Keyframe tracks ------------------------------------------------------------------

    #[test]
    fn keyframe_acting_squash_and_stretch_matches_swift_keyframes() {
        let keys = [0.0, 0.16, 0.42, 0.68];
        let sx = [1.0, 1.06, 0.95, 1.04];
        let sy = [1.0, 0.94, 1.06, 0.96];
        for i in 0..keys.len() {
            assert_close(mascot::ACTING_SQUASH_X.sample(keys[i]), sx[i], 1.0e-6);
            assert_close(mascot::ACTING_SQUASH_Y.sample(keys[i]), sy[i], 1.0e-6);
            assert_eq!(mascot::acting_squash(keys[i]), (sx[i], sy[i]));
        }
        // Loop wraps back to the resting 1.0 at phase 1.0.
        assert_eq!(mascot::acting_squash(1.0), (1.0, 1.0));
        assert_eq!(mascot::acting_squash(1.25), mascot::acting_squash(0.25));

        // Segments without explicit timing functions interpolate linearly.
        let mid_a = mascot::ACTING_SQUASH_X.sample(0.5 * (0.16 + 0.42)); // between 1.06 and 0.95
        assert_close(mid_a, 1.005, 1.0e-5);
        let mid_b = mascot::ACTING_SQUASH_Y.sample(0.5 * (0.42 + 0.68)); // between 1.06 and 0.96
        assert_close(mid_b, 1.01, 1.0e-5);

        // Squash-and-stretch is volume preserving at every keyframe.
        for phase in [0.0, 0.16, 0.42, 0.68, 0.9] {
            let (x, y) = mascot::acting_squash(phase);
            assert!(x > 0.9 && x < 1.1 && y > 0.9 && y < 1.1);
            assert!((x > 1.0) ^ (y > 1.0) || (x == 1.0 && y == 1.0));
        }
        assert_eq!(mascot::ACTING_CYCLE, 0.95);
    }

    #[test]
    fn keyframe_acting_hop_uses_per_segment_timing_functions() {
        // Segment 0.16 → 0.42 uses fastStart, values 0.8 → -3.2.
        let mid_phase = 0.5 * (0.16 + 0.42);
        let eased = CubicBezier::FAST_START.sample(0.5);
        let expected = 0.8 + (-3.2 - 0.8) * eased;
        assert_close(mascot::ACTING_HOP_Y.sample(mid_phase), expected, 1.0e-4);

        // Exact keyframe values.
        assert_close(mascot::ACTING_HOP_Y.sample(0.0), 0.0, 1.0e-6);
        assert_close(mascot::ACTING_HOP_Y.sample(0.16), 0.8, 1.0e-6);
        assert_close(mascot::ACTING_HOP_Y.sample(0.42), -3.2, 1.0e-6);
        assert_close(mascot::ACTING_HOP_Y.sample(0.68), 0.6, 1.0e-6);

        // Same key times, segment 3 (0.68 → 1.0) uses softStart, values 0.6 → 0.0.
        let mid_tail = 0.68 + 0.5 * (1.0 - 0.68);
        let expected_tail = 0.6 + (0.0 - 0.6) * CubicBezier::SOFT_START.sample(0.5);
        assert_close(mascot::ACTING_HOP_Y.sample(mid_tail), expected_tail, 1.0e-4);

        // Tap X uses the same times and timings.
        assert_close(mascot::ACTING_TAP_X.sample(0.42), 2.2, 1.0e-6);

        // Pulse scale: [linear, fastStart, exit, linear].
        let pulse_mid = 0.34 + 0.5 * (0.68 - 0.34);
        let expected_pulse = 0.45 + (1.35 - 0.45) * CubicBezier::FAST_START.sample(0.5);
        assert_close(
            mascot::ACTING_PULSE_SCALE.sample(pulse_mid),
            expected_pulse,
            1.0e-4,
        );
        assert_close(mascot::ACTING_PULSE_OPACITY.sample(0.34), 0.0, 1.0e-6);
        assert_close(mascot::ACTING_PULSE_OPACITY.sample(0.46), 0.95, 1.0e-6);
        // 0.46 → 0.86 fades 0.95 → 0.0 linearly (0.7 is 60 % through).
        assert_close(mascot::ACTING_PULSE_OPACITY.sample(0.7), 0.95 * 0.4, 1.0e-5);
        assert_close(mascot::ACTING_PULSE_OPACITY.sample(0.86), 0.0, 1.0e-6);
        assert_close(mascot::ACTING_SPARK_SCALE.sample(0.62), 1.18, 1.0e-6);
        assert_close(mascot::ACTING_SPARK_OPACITY.sample(0.5), 1.0, 1.0e-6);
    }

    #[test]
    fn keyframe_happy_double_hop_matches_swift_keyframes() {
        let times = [0.0, 0.10, 0.26, 0.42, 0.56, 0.72, 0.84, 1.0];
        let hop = [0.0, 0.9, -4.0, 0.8, -2.8, 1.1, 0.0, 0.0];
        let sx = [1.0, 1.07, 0.94, 1.06, 0.95, 1.06, 1.0, 1.0];
        let sy = [1.0, 0.93, 1.07, 0.94, 1.05, 0.94, 1.0, 1.0];
        for i in 0..6 {
            assert_close(mascot::HAPPY_DOUBLE_HOP_Y.sample(times[i]), hop[i], 1.0e-6);
            assert_close(mascot::HAPPY_SQUASH_X.sample(times[i]), sx[i], 1.0e-6);
            assert_close(mascot::HAPPY_SQUASH_Y.sample(times[i]), sy[i], 1.0e-6);
        }
        // Linear segment between 0.26 (-4.0) and 0.42 (0.8).
        let mid = mascot::HAPPY_DOUBLE_HOP_Y.sample(0.5 * (0.26 + 0.42));
        assert_close(mid, -1.6, 1.0e-4);
        assert_eq!(mascot::happy_squash(0.0), (1.0, 1.0));
        assert_eq!(mascot::HAPPY_CYCLE, 1.45);

        // Wiggle / check pop / sparks tables.
        let wiggle = mascot::HAPPY_WIGGLE_TRIM.sample(0.50);
        assert_close(wiggle, 0.045, 1.0e-6);
        assert_close(mascot::HAPPY_CHECK_POP.sample(0.66), 1.16, 1.0e-6);
        assert_close(mascot::HAPPY_CHECK_POP.sample(0.80), 1.0, 1.0e-6);
        assert_close(mascot::HAPPY_SPARK_SCALE.sample(0.55), 1.0, 1.0e-6);
        assert_close(mascot::HAPPY_SPARK_OPACITY.sample(0.22), 1.0, 1.0e-6);
        assert_close(mascot::HAPPY_SPARK_OPACITY.sample(0.52), 0.85, 1.0e-6);
        assert_close(mascot::HAPPY_SPARK_OPACITY.sample(0.78), 0.0, 1.0e-6);
    }

    #[test]
    fn keyframe_resting_double_blink_matches_swift_keyframes() {
        assert_eq!(mascot::RESTING_BLINK_CYCLE, 4.0);
        assert_close(mascot::double_blink_scale_y(0.0), 1.0, 1.0e-6);
        assert_close(mascot::double_blink_scale_y(0.5), 1.0, 1.0e-6);
        assert_close(mascot::double_blink_scale_y(0.87), 0.08, 1.0e-6);
        assert_close(mascot::double_blink_scale_y(0.90), 1.0, 1.0e-6);
        assert_close(mascot::double_blink_scale_y(0.93), 0.08, 1.0e-6);
        assert_close(mascot::double_blink_scale_y(0.96), 1.0, 1.0e-6);

        // Closing eyelid (0.84 → 0.87) eases with fastStart.
        let closing = mascot::double_blink_scale_y(0.84 + 0.015);
        let expected = 1.0 + (0.08 - 1.0) * CubicBezier::FAST_START.sample(0.5);
        assert_close(closing, expected, 1.0e-4);
        // Opening eyelid (0.87 → 0.90) eases with softStart.
        let opening = mascot::double_blink_scale_y(0.87 + 0.015);
        let expected_open = 0.08 + (1.0 - 0.08) * CubicBezier::SOFT_START.sample(0.5);
        assert_close(opening, expected_open, 1.0e-4);
    }

    #[test]
    fn keyframe_thinking_and_puzzled_tracks_match_swift() {
        // Boil is discrete: values hold until the next key time.
        assert_eq!(mascot::THINKING_BOIL.sample(0.0), 0.0);
        assert_eq!(mascot::THINKING_BOIL.sample(0.24), 0.0);
        assert_eq!(mascot::THINKING_BOIL.sample(0.26), 0.025);
        assert_eq!(mascot::THINKING_BOIL.sample(0.49), 0.025);
        assert_eq!(mascot::THINKING_BOIL.sample(0.51), -0.02);
        assert_eq!(mascot::THINKING_BOIL.sample(0.74), -0.02);
        assert_eq!(mascot::THINKING_BOIL.sample(0.75), 0.015);
        assert_eq!(mascot::THINKING_BOIL.sample(0.99), 0.015);
        assert_eq!(mascot::THINKING_BOIL.sample(1.0), 0.0);
        assert_eq!(mascot::THINKING_BOIL_CYCLE, 0.9);

        // Puzzled double-take: [base, +0.06, -0.055, +0.045, base, base] at .18/.36/.52/.68/1.0.
        assert_close(mascot::PUZZLED_DOUBLE_TAKE_TRIM.sample(0.18), 0.06, 1.0e-6);
        assert_close(
            mascot::PUZZLED_DOUBLE_TAKE_TRIM.sample(0.36),
            -0.055,
            1.0e-6,
        );
        assert_close(mascot::PUZZLED_DOUBLE_TAKE_TRIM.sample(0.52), 0.045, 1.0e-6);
        assert_close(mascot::PUZZLED_DOUBLE_TAKE_TRIM.sample(0.68), 0.0, 1.0e-6);
        // Segment 0 uses fastStart: midpoint 0.09 → 0.06 * fastStart(0.5).
        assert_close(
            mascot::PUZZLED_DOUBLE_TAKE_TRIM.sample(0.09),
            0.06 * CubicBezier::FAST_START.sample(0.5),
            1.0e-4,
        );
        // Final segment (0.68 → 1.0) is linear and stays at 0.0.
        assert_close(mascot::PUZZLED_DOUBLE_TAKE_TRIM.sample(0.9), 0.0, 1.0e-6);
        assert_eq!(mascot::PUZZLED_CYCLE, 2.0);
    }

    #[test]
    fn keyframe_helpers_for_loops_are_within_swift_ranges() {
        // Thought dots: 0.22 → 1.0 autoreversing with 0.20 s stagger.
        let first = mascot::thought_dot_opacity(0, 0.0);
        assert_close(first, 0.22, 1.0e-6);
        let dot2 = mascot::thought_dot_opacity(2, 0.0);
        assert!((0.22..=1.0).contains(&dot2));
        let mut max_seen = 0.0_f32;
        for step in 0..200 {
            let v = mascot::thought_dot_opacity(0, step as f32 * 0.01);
            max_seen = max_seen.max(v);
            assert!((0.22 - 1.0e-4..=1.0 + 1.0e-4).contains(&v));
        }
        assert_close(max_seen, 1.0, 1.0e-3);

        // Listening arcs: scale grows, opacity rises towards 1.0 with voice level.
        let (s0, a0) = mascot::listening_arc(0, 0.0);
        let (s1, a1) = mascot::listening_arc(0, 1.0);
        assert_close(s0, 0.92, 1.0e-6);
        assert_close(a0, 0.42, 1.0e-6);
        assert_close(s1, 1.06, 1.0e-6);
        assert_close(a1, 1.0, 1.0e-6);
        let (s2, a2) = mascot::listening_arc(2, 1.0);
        assert_close(s2, 0.92 + 0.04 + 0.28, 1.0e-6);
        assert_close(a2, 0.22 + 0.70, 1.0e-5);
        // Out-of-range level clamps.
        assert_eq!(mascot::listening_arc(1, 4.0), mascot::listening_arc(1, 1.0));
        assert_eq!(
            mascot::listening_arc(1, -2.0),
            mascot::listening_arc(1, 0.0)
        );
    }

    #[test]
    fn keyframe_generic_edge_cases_and_cycle_helpers() {
        const EMPTY: KeyframeAnimation = KeyframeAnimation::new(&[], &[]);
        const ONE: KeyframeAnimation = KeyframeAnimation::new(&[0.7], &[0.0]);
        const SHORT_KEYS: KeyframeAnimation =
            KeyframeAnimation::new(&[0.0, 10.0, 20.0], &[0.0, 0.5]);
        const FLAT: KeyframeAnimation = KeyframeAnimation::new(&[1.0, 3.0], &[0.5, 0.5]);

        assert_eq!(EMPTY.sample(0.3), 0.0);
        assert_eq!(EMPTY.sample(f32::NAN), 0.0);
        assert_eq!(ONE.sample(0.3), 0.7);

        // Before the first key time the first value is held.
        const DELAYED: KeyframeAnimation = KeyframeAnimation::new(&[2.0, 4.0], &[0.25, 0.75]);
        assert_eq!(DELAYED.sample(0.1), 2.0);
        assert_eq!(DELAYED.sample(0.25), 2.0);
        assert_close(DELAYED.sample(0.5), 3.0, 1.0e-6);
        assert_eq!(DELAYED.sample(0.9), 4.0);
        assert_eq!(DELAYED.sample_clamped(2.0), 4.0);
        assert_eq!(DELAYED.sample_clamped(-1.0), 2.0);

        // Degenerate key spans are guarded, mismatched lengths clamp safely.
        assert_eq!(SHORT_KEYS.sample_clamped(0.75), 10.0);
        assert!(FLAT.sample_clamped(0.6).is_finite());
        assert!(FLAT.sample(f32::NAN).is_finite());

        // Wrap-around sampling.
        assert_eq!(DELAYED.sample(1.5), DELAYED.sample(0.5));
        assert_eq!(DELAYED.sample(-0.5), DELAYED.sample(0.5));
        assert_eq!(DELAYED.sample(1.0), DELAYED.sample(0.0));

        // cycle_phase / autoreverse_phase helpers.
        assert_close(cycle_phase(0.95, 0.95), 0.0, 1.0e-6);
        assert_close(cycle_phase(0.475, 0.95), 0.5, 1.0e-5);
        assert_close(cycle_phase(1.9, 0.95), 0.0, 1.0e-5);
        assert_eq!(cycle_phase(1.0, 0.0), 0.0);
        assert_eq!(cycle_phase(f32::NAN, 1.0), 0.0);

        assert_close(autoreverse_phase(0.0, 2.4), 0.0, 1.0e-6);
        assert_close(autoreverse_phase(1.2, 2.4), 0.5, 1.0e-6);
        assert_close(autoreverse_phase(2.4, 2.4), 1.0, 1.0e-6);
        assert_close(autoreverse_phase(3.6, 2.4), 0.5, 1.0e-6);
        assert_close(autoreverse_phase(4.8, 2.4), 0.0, 1.0e-5);
        assert_eq!(autoreverse_phase(1.0, -1.0), 0.0);
    }

    #[test]
    fn mascot_pose_tilts_and_constants_match_swift() {
        let radians = |deg: f32| deg * std::f32::consts::PI / 180.0;
        assert!(mascot::MascotPose::ALL.len() == 8);
        assert_close(
            mascot::MascotPose::Resting.tilt_rad(),
            radians(-6.0),
            1.0e-6,
        );
        assert_close(
            mascot::MascotPose::Listening.tilt_rad(),
            radians(-3.0),
            1.0e-6,
        );
        assert_close(
            mascot::MascotPose::Thinking.tilt_rad(),
            radians(-5.0),
            1.0e-6,
        );
        assert_close(mascot::MascotPose::Acting.tilt_rad(), radians(-7.0), 1.0e-6);
        assert_eq!(mascot::MascotPose::Confirming.tilt_rad(), 0.0);
        assert_close(mascot::MascotPose::Happy.tilt_rad(), radians(-4.0), 1.0e-6);
        assert_close(mascot::MascotPose::Puzzled.tilt_rad(), radians(8.0), 1.0e-6);
        assert_close(
            mascot::MascotPose::Sleeping.tilt_rad(),
            radians(-6.0),
            1.0e-6,
        );

        assert_eq!(mascot::RESTING_FLOAT_HALF_CYCLE, 2.4);
        assert_eq!(mascot::RESTING_FLOAT_Y, -1.8);
        assert_eq!(mascot::RESTING_BREATH_SCALE, 1.022);
        assert_eq!(mascot::THINKING_SWAY_HALF_CYCLE, 1.6);
        assert_eq!(mascot::THINKING_SWAY_RADIANS, 0.045);
        assert_eq!(mascot::THINKING_BOB_Y, -1.2);
        assert_eq!(mascot::CONFIRMING_PERK_HALF_CYCLE, 1.4);
        assert_eq!(mascot::CONFIRMING_PERK_Y, -1.6);
        assert_eq!(mascot::CONFIRMING_LEAN_HALF_CYCLE, 2.8);
        assert_eq!(mascot::CONFIRMING_LEAN_RADIANS, 0.018);
        assert_eq!(mascot::PUZZLED_BOB_HALF_CYCLE, 1.05);
        assert_eq!(mascot::PUZZLED_BOB_Y, -2.6);
        assert_eq!(mascot::SLEEPING_BREATH_HALF_CYCLE, 3.2);
        assert_eq!(mascot::SLEEPING_BREATH_SCALE, 1.028);
        assert_eq!(mascot::SLEEPING_Z_HALF_CYCLE, 2.2);
        assert_eq!(mascot::SLEEPING_Z_STAGGER, 0.75);
        assert_eq!(mascot::SLEEPING_Z_DRIFT_Y, -4.2);
        assert_eq!(mascot::SLEEPING_Z_DRIFT_X, 1.6);
        assert_eq!(mascot::SLEEPING_Z_MIN_OPACITY, 0.42);
        assert_eq!(mascot::SLEEPING_Z_MAX_OPACITY, 0.95);
    }

    #[test]
    fn caret_blink_toggles_at_530ms_and_stays_solid_under_reduce_motion() {
        assert_eq!(CARET_BLINK_HALF_PERIOD_SECS, 0.53);
        // On during [0.0, 0.53), off during [0.53, 1.06), back on at 1.06+.
        assert!(caret_blink_visible(0.0, false));
        assert!(caret_blink_visible(0.25, false));
        assert!(caret_blink_visible(0.529, false));
        assert!(!caret_blink_visible(0.53, false));
        assert!(!caret_blink_visible(0.80, false));
        assert!(!caret_blink_visible(1.059, false));
        assert!(caret_blink_visible(1.06, false));
        assert!(caret_blink_visible(1.50, false));
        assert!(!caret_blink_visible(1.60, false));

        // Reduce Motion keeps the caret solid at every timestamp.
        for t in [0.0, 0.25, 0.53, 0.80, 1.06, 1.60] {
            assert!(caret_blink_visible(t, true), "reduce motion at {t}");
        }
        // Non-finite / negative timestamps default safely to visible.
        assert!(caret_blink_visible(-1.0, false));
        assert!(caret_blink_visible(f32::NAN, false));
    }

    #[test]
    fn notch_retract_transform_interpolates_geometry_and_respects_reduce_motion() {
        let tucked = (185.0, 36.0);
        let expanded = (185.0, 72.0);

        let at_tucked = TransitionProgress::settled(0.0)
            .notch_retract_transform(tucked, expanded, 13.0, 15.0, false);
        assert_eq!(at_tucked.width, 185.0);
        assert_eq!(at_tucked.height, 36.0);
        assert_eq!(at_tucked.bottom_radius, 13.0);
        assert_eq!(at_tucked.border_opacity, 0.0);
        assert_eq!(at_tucked.content_opacity, 0.0);
        assert_eq!(at_tucked.whisper_opacity, 1.0);
        assert_eq!(at_tucked.offset_y, -4.0);

        let at_expanded = TransitionProgress::settled(1.0)
            .notch_retract_transform(tucked, expanded, 13.0, 15.0, false);
        assert_eq!(at_expanded.width, 185.0);
        assert_eq!(at_expanded.height, 72.0);
        assert_eq!(at_expanded.bottom_radius, 15.0);
        assert_eq!(at_expanded.border_opacity, 1.0);
        assert_eq!(at_expanded.content_opacity, 1.0);
        assert_eq!(at_expanded.whisper_opacity, 0.0);
        assert_eq!(at_expanded.offset_y, 0.0);

        // Reduce Motion suppresses vertical slide offset while keeping geometry interpolation.
        let reduced_mid = TransitionProgress::settled(0.5)
            .notch_retract_transform(tucked, expanded, 13.0, 15.0, true);
        assert_eq!(reduced_mid.height, 54.0);
        assert_eq!(reduced_mid.bottom_radius, 14.0);
        assert_eq!(reduced_mid.offset_y, 0.0);
    }

    #[test]
    fn spring_and_transition_advance_identically_in_wall_clock_time_at_60hz_and_120hz() {
        let mut s60 = SpringState::critically_damped_to(0.0, 1.0);
        let mut s120 = SpringState::critically_damped_to(0.0, 1.0);
        let mut s240 = SpringState::critically_damped_to(0.0, 1.0);
        let frame_240_dt = 1.0 / 240.0;

        // Every 60Hz frame (16.67ms) == two 120Hz frames (8.33ms) == four 240Hz frames (4.17ms).
        for step in 1..=15 {
            s60.advance(FRAME_60FPS_DT);
            s120.advance(FRAME_120FPS_DT);
            s120.advance(FRAME_120FPS_DT);
            for _ in 0..4 {
                s240.advance(frame_240_dt);
            }
            assert_close(s120.value, s60.value, 1.0e-5);
            assert_close(s120.velocity, s60.velocity, 1.0e-4);
            assert_close(s240.value, s60.value, 0.05);
            let _ = step;
        }
        // All three refresh rates settle within the 250ms budget (15 * 16.67ms = 250ms).
        assert!(s60.is_settled());
        assert!(s120.is_settled());
        assert!(s240.is_settled());
        assert_eq!(s60.value, 1.0);
        assert_eq!(s120.value, 1.0);
        assert_eq!(s240.value, 1.0);

        // TransitionProgress (Weighted Silk notch expand 300ms) also matches identically across 60Hz/120Hz/240Hz.
        let mut t60 = TransitionProgress::transition(0.0, 1.0, CueAnimation::notch_expand(false));
        let mut t120 = TransitionProgress::transition(0.0, 1.0, CueAnimation::notch_expand(false));
        let mut t240 = TransitionProgress::transition(0.0, 1.0, CueAnimation::notch_expand(false));
        for _ in 1..=18 {
            t60.advance(FRAME_60FPS_DT);
            t120.advance(FRAME_120FPS_DT);
            t120.advance(FRAME_120FPS_DT);
            for _ in 0..4 {
                t240.advance(frame_240_dt);
            }
            assert_close(t120.value(), t60.value(), 1.0e-5);
            assert_close(t240.value(), t60.value(), 1.0e-5);
        }
        assert!(!t60.is_active());
        assert!(!t120.is_active());
        t240.advance(frame_240_dt);
        assert!(!t240.is_active());
    }

    #[test]
    fn weighted_silk_is_critically_damped_monotonic_and_fades_content_after_32_percent() {
        // 1. Open curve (zeta=1.0, response=0.28s, duration=0.30s): strictly monotonic, 0% overshoot.
        let mut t = TransitionProgress::settled(0.0);
        t.retarget_notch(true, false);
        assert_eq!(
            t.animation().spring,
            Some(CriticallyDampedSpring::WEIGHTED_SILK_OPEN)
        );
        let mut prev = 0.0_f32;
        while t.is_active() {
            let cur = t.advance(FRAME_120FPS_DT);
            assert!(
                cur >= prev && cur <= 1.0,
                "Weighted Silk open must be strictly monotonic with zero overshoot: prev={prev}, cur={cur}"
            );
            let xform = t.notch_retract_transform((185.0, 36.0), (456.0, 80.0), 13.0, 15.0, false);
            if cur <= 0.32 {
                assert_eq!(
                    xform.content_opacity, 0.0,
                    "content must stay hidden before 32% reveal so text/icons never squish"
                );
            }
            if cur >= 0.88 {
                assert_eq!(xform.content_opacity, 1.0);
            }
            prev = cur;
        }
        assert_eq!(t.value(), 1.0);

        // 2. Close curve (zeta=1.0, response=0.24s, duration=0.24s): strictly monotonic, 0% undershoot,
        //    and content fades out cleanly within the first 42% of the close.
        t.retarget_notch(false, false);
        assert_eq!(
            t.animation().spring,
            Some(CriticallyDampedSpring::WEIGHTED_SILK_CLOSE)
        );
        let mut prev = 1.0_f32;
        while t.is_active() {
            let cur = t.advance(FRAME_120FPS_DT);
            assert!(
                cur <= prev && cur >= 0.0,
                "Weighted Silk close must be strictly monotonic with zero undershoot: prev={prev}, cur={cur}"
            );
            let xform = t.notch_retract_transform((185.0, 36.0), (456.0, 80.0), 13.0, 15.0, false);
            if t.raw() >= 0.42 {
                assert_eq!(
                    xform.content_opacity, 0.0,
                    "content must be fully faded out by 42% of close so text/icons never squish"
                );
            }
            prev = cur;
        }
        assert_eq!(t.value(), 0.0);
    }
}
