//! macOS platform backend stubs (Phase 2: ScreenCaptureKit, AXUIElement, CGEvent, AVAudioEngine, NSPanel).

use crate::{
    AccessibilityProvider, AudioCapture, AxNode, InputInjector, MouseButton, OverlayHints,
    PlatformError, PlatformResult, ScreenCapture, ScreenFrame, SystemTray, WindowOverlay,
};
use cue_core::CuePose;

#[derive(Debug, Default)]
pub struct MacOsPlatform {
    pub last_pose: CuePose,
}

fn stub_err(capability: &'static str) -> PlatformError {
    PlatformError::NotImplemented {
        os: "macos",
        capability,
    }
}

impl ScreenCapture for MacOsPlatform {
    fn capture_primary_display(&self) -> PlatformResult<ScreenFrame> {
        Err(stub_err("ScreenCaptureKit capture_primary_display"))
    }
}

impl AccessibilityProvider for MacOsPlatform {
    fn frontmost_app_name(&self) -> PlatformResult<String> {
        Err(stub_err("NSWorkspace frontmost_app_name"))
    }
    fn focused_window_title(&self) -> PlatformResult<String> {
        Err(stub_err("AXUIElement focused_window_title"))
    }
    fn element_at(&self, _x: f32, _y: f32) -> PlatformResult<Option<AxNode>> {
        Err(stub_err("AXUIElement element_at"))
    }
}

impl InputInjector for MacOsPlatform {
    fn move_cursor(&self, _x: f32, _y: f32) -> PlatformResult<()> {
        Err(stub_err("CGEvent move_cursor"))
    }
    fn click(&self, _x: f32, _y: f32, _button: MouseButton) -> PlatformResult<()> {
        Err(stub_err("CGEvent click"))
    }
    fn type_text(&self, _text: &str) -> PlatformResult<()> {
        Err(stub_err("CGEvent type_text"))
    }
    fn press_key_combo(&self, _combo: &str) -> PlatformResult<()> {
        Err(stub_err("CGEvent press_key_combo"))
    }
}

impl AudioCapture for MacOsPlatform {
    fn start_listening(&mut self) -> PlatformResult<()> {
        Err(stub_err("AVAudioEngine start_listening"))
    }
    fn stop_listening(&mut self) -> PlatformResult<()> {
        Ok(())
    }
    fn current_rms_level(&self) -> f32 {
        0.0
    }
}

impl SystemTray for MacOsPlatform {
    fn set_pose(&mut self, pose: CuePose) -> PlatformResult<()> {
        self.last_pose = pose;
        Ok(())
    }
    fn set_tooltip(&mut self, _text: &str) -> PlatformResult<()> {
        Ok(())
    }
}

impl WindowOverlay for MacOsPlatform {
    fn apply_hints(&self, _hints: OverlayHints) -> PlatformResult<()> {
        Err(stub_err("NSPanel Seamless Ink Notch apply_hints"))
    }
}
