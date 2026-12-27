//! Linux platform backend stubs (Phase 2: PipeWire/Portal, AT-SPI2, libei, StatusNotifierItem, wlr-layer-shell).

use crate::{
    AccessibilityProvider, AudioCapture, AxNode, InputInjector, MouseButton, OverlayHints,
    PlatformError, PlatformResult, ScreenCapture, ScreenFrame, SystemTray, WindowOverlay,
};
use cue_core::CuePose;

#[derive(Debug, Default)]
pub struct LinuxPlatform {
    pub last_pose: CuePose,
}

fn stub_err(capability: &'static str) -> PlatformError {
    PlatformError::NotImplemented {
        os: "linux",
        capability,
    }
}

impl ScreenCapture for LinuxPlatform {
    fn capture_primary_display(&self) -> PlatformResult<ScreenFrame> {
        Err(stub_err("PipeWire/Portal capture_primary_display"))
    }
}

impl AccessibilityProvider for LinuxPlatform {
    fn frontmost_app_name(&self) -> PlatformResult<String> {
        Err(stub_err("AT-SPI2 frontmost_app_name"))
    }
    fn focused_window_title(&self) -> PlatformResult<String> {
        Err(stub_err("AT-SPI2 focused_window_title"))
    }
    fn element_at(&self, _x: f32, _y: f32) -> PlatformResult<Option<AxNode>> {
        Err(stub_err("AT-SPI2 element_at"))
    }
}

impl InputInjector for LinuxPlatform {
    fn move_cursor(&self, _x: f32, _y: f32) -> PlatformResult<()> {
        Err(stub_err("libei move_cursor"))
    }
    fn click(&self, _x: f32, _y: f32, _button: MouseButton) -> PlatformResult<()> {
        Err(stub_err("libei click"))
    }
    fn type_text(&self, _text: &str) -> PlatformResult<()> {
        Err(stub_err("libei type_text"))
    }
    fn press_key_combo(&self, _combo: &str) -> PlatformResult<()> {
        Err(stub_err("libei press_key_combo"))
    }
}

impl AudioCapture for LinuxPlatform {
    fn start_listening(&mut self) -> PlatformResult<()> {
        Err(stub_err("PipeWire audio start_listening"))
    }
    fn stop_listening(&mut self) -> PlatformResult<()> {
        Ok(())
    }
    fn current_rms_level(&self) -> f32 {
        0.0
    }
}

impl SystemTray for LinuxPlatform {
    fn set_pose(&mut self, pose: CuePose) -> PlatformResult<()> {
        self.last_pose = pose;
        Ok(())
    }
    fn set_tooltip(&mut self, _text: &str) -> PlatformResult<()> {
        Ok(())
    }
}

impl WindowOverlay for LinuxPlatform {
    fn apply_hints(&self, _hints: OverlayHints) -> PlatformResult<()> {
        Err(stub_err("wlr-layer-shell / X11 apply_hints"))
    }
}
