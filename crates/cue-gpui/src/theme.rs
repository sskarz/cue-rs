//! Aere Browser "Scribble" palette for GPUI:
//! Warm Paper (`#FAF8F5`) and Chalk on Slate (`#1C1B19`) with hard offset shadows and
//! one cursor-red accent (`#C92A2A` / `#FF6B6B`).

use cue_core::ThemeMode;
use gpui::{BoxShadow, Hsla, point, px, rgb};

/// Resolved Scribble colors for a given [`ThemeMode`].
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct ScribblePalette {
    pub paper: Hsla,
    pub card: Hsla,
    pub ink: Hsla,
    pub ink_secondary: Hsla,
    pub ink_faint: Hsla,
    pub accent: Hsla,
    pub warning: Hsla,
    pub shadow_color: Hsla,
    pub on_ink: Hsla,
}

impl ScribblePalette {
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::WarmPaper => Self {
                paper: rgb(0xFAF8F5).into(),
                card: rgb(0xFFFDF8).into(),
                ink: rgb(0x151515).into(),
                ink_secondary: rgb(0x5B5953).into(),
                ink_faint: rgb(0xD9D5CB).into(),
                accent: rgb(0xC92A2A).into(),
                warning: rgb(0xA35400).into(),
                shadow_color: rgb(0x151515).into(),
                on_ink: rgb(0xFAF8F5).into(),
            },
            ThemeMode::ChalkOnSlate => Self {
                paper: rgb(0x1C1B19).into(),
                card: rgb(0x252421).into(),
                ink: rgb(0xF2F0E8).into(),
                ink_secondary: rgb(0xA8A59C).into(),
                ink_faint: rgb(0x3D3B36).into(),
                accent: rgb(0xFF6B6B).into(),
                warning: rgb(0xFFA94D).into(),
                shadow_color: rgb(0x0B0B0A).into(),
                on_ink: rgb(0x1C1B19).into(),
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
}
