//! Aere Cue "Scribble" design token system for GPUI:
//! Warm Paper (`#FAF8F5`) and Chalk on Slate (`#1C1B19`) palettes, semantic accents
//! (vermilion `#D94E34`, emerald, amber), subtle borders, hard/pill shadows, and typography scale.

use cue_core::{CuePose, ThemeMode};
use gpui::{BoxShadow, Hsla, Pixels, point, px, rgb, rgba};

/// Typography scale and spacing tokens for the Scribble UI.
pub struct ScribbleType;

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

/// Resolved Scribble colors for a given [`ThemeMode`].
#[derive(Debug, Clone, Copy)]
pub struct ScribblePalette {
    /// Primary canvas background (`#FAF8F5` Warm Paper / `#1C1B19` Chalk on Slate).
    pub paper: Hsla,
    /// Card and surface background.
    pub card: Hsla,
    /// Slightly recessed surface for inset panels, code blocks, and pills.
    pub surface_muted: Hsla,
    /// Primary ink color.
    pub ink: Hsla,
    /// Secondary / muted ink color for subtitles and captions.
    pub muted_ink: Hsla,
    /// Subtle hairline border for internal dividers and ruled paper lines.
    pub subtle_border: Hsla,
    /// Crisp marker border for cards and controls.
    pub border: Hsla,
    /// Primary vermilion / cursor-red accent (`#D94E34` on Warm Paper).
    pub vermilion: Hsla,
    /// Soft vermilion surface tint for danger/checkout safeguard banners.
    pub vermilion_soft: Hsla,
    /// Emerald status accent for allowed / ready / healthy states.
    pub emerald: Hsla,
    /// Soft emerald surface tint.
    pub emerald_soft: Hsla,
    /// Amber status accent for thinking / caution / confirmation states.
    pub amber: Hsla,
    /// Soft amber surface tint.
    pub amber_soft: Hsla,
    /// Hard offset shadow color.
    pub shadow_color: Hsla,
    /// Soft pill shadow color.
    pub pill_shadow_color: Hsla,
    /// High-contrast text color placed on top of `ink`.
    pub on_ink: Hsla,
    /// High-contrast text color placed on top of `vermilion` / `emerald` / `amber`.
    pub on_accent: Hsla,
}

impl ScribblePalette {
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::WarmPaper => Self {
                paper: rgb(0xFAF8F5).into(),
                card: rgb(0xFFFDF9).into(),
                surface_muted: rgb(0xF2EFE8).into(),
                ink: rgb(0x181715).into(),
                muted_ink: rgb(0x615E57).into(),
                subtle_border: rgb(0xDDD8CE).into(),
                border: rgb(0x181715).into(),
                vermilion: rgb(0xD94E34).into(),
                vermilion_soft: rgb(0xFDECE8).into(),
                emerald: rgb(0x1E7A50).into(),
                emerald_soft: rgb(0xE6F5EC).into(),
                amber: rgb(0xB45309).into(),
                amber_soft: rgb(0xFEF3E2).into(),
                shadow_color: rgb(0x181715).into(),
                pill_shadow_color: rgba(0x1817152E).into(),
                on_ink: rgb(0xFAF8F5).into(),
                on_accent: rgb(0xFFFDF9).into(),
            },
            ThemeMode::ChalkOnSlate => Self {
                paper: rgb(0x1C1B19).into(),
                card: rgb(0x262522).into(),
                surface_muted: rgb(0x302E2A).into(),
                ink: rgb(0xF3F0E8).into(),
                muted_ink: rgb(0xAAA59A).into(),
                subtle_border: rgb(0x413E38).into(),
                border: rgb(0xE8E3D8).into(),
                vermilion: rgb(0xF06A4E).into(),
                vermilion_soft: rgb(0x3D221D).into(),
                emerald: rgb(0x4ADE80).into(),
                emerald_soft: rgb(0x1B3326).into(),
                amber: rgb(0xFBBF24).into(),
                amber_soft: rgb(0x3A2E17).into(),
                shadow_color: rgb(0x0B0B0A).into(),
                pill_shadow_color: rgba(0x00000066).into(),
                on_ink: rgb(0x1C1B19).into(),
                on_accent: rgb(0x1C1B19).into(),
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
    pub fn pose_soft_bg(&self, pose: CuePose) -> Hsla {
        match pose {
            CuePose::Resting | CuePose::Paused => self.surface_muted,
            CuePose::Listening | CuePose::Done => self.emerald_soft,
            CuePose::Thinking => self.amber_soft,
            CuePose::Acting | CuePose::Confirming | CuePose::Error => self.vermilion_soft,
        }
    }
}
