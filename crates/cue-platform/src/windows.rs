//! Windows platform backend stubs (Phase 2: DXGI Duplication, UI Automation, SendInput, WASAPI, Layered HWND).

use crate::{
    AccessibilityProvider, AudioCapture, AxNode, InputInjector, MouseButton, OverlayHints,
    PlatformError, PlatformResult, ScreenCapture, ScreenFrame, SystemTray, WindowOverlay,
};
use cue_core::CuePose;

#[derive(Debug, Default)]
pub struct WindowsPlatform {
    pub last_pose: CuePose,
}

fn stub_err(capability: &'static str) -> PlatformError {
    PlatformError::NotImplemented {
        os: "windows",
        capability,
    }
}

impl ScreenCapture for WindowsPlatform {
    fn capture_primary_display(&self) -> PlatformResult<ScreenFrame> {
        Err(stub_err("DXGI Desktop Duplication capture_primary_display"))
    }
}

impl AccessibilityProvider for WindowsPlatform {
    fn frontmost_app_name(&self) -> PlatformResult<String> {
        Err(stub_err("Win32 GetForegroundWindow frontmost_app_name"))
    }
    fn focused_window_title(&self) -> PlatformResult<String> {
        Err(stub_err("UI Automation focused_window_title"))
    }
    fn element_at(&self, _x: f32, _y: f32) -> PlatformResult<Option<AxNode>> {
        Err(stub_err("IUIAutomation element_at"))
    }
}

impl InputInjector for WindowsPlatform {
    fn move_cursor(&self, _x: f32, _y: f32) -> PlatformResult<()> {
        Err(stub_err("SendInput move_cursor"))
    }
    fn click(&self, _x: f32, _y: f32, _button: MouseButton) -> PlatformResult<()> {
        Err(stub_err("SendInput click"))
    }
    fn type_text(&self, _text: &str) -> PlatformResult<()> {
        Err(stub_err("SendInput type_text"))
    }
    fn press_key_combo(&self, _combo: &str) -> PlatformResult<()> {
        Err(stub_err("SendInput press_key_combo"))
    }
}

impl AudioCapture for WindowsPlatform {
    fn start_listening(&mut self) -> PlatformResult<()> {
        Err(stub_err("WASAPI start_listening"))
    }
    fn stop_listening(&mut self) -> PlatformResult<()> {
        Ok(())
    }
    fn current_rms_level(&self) -> f32 {
        0.0
    }
}

impl SystemTray for WindowsPlatform {
    fn set_pose(&mut self, pose: CuePose) -> PlatformResult<()> {
        self.last_pose = pose;
        Ok(())
    }
    fn set_tooltip(&mut self, _text: &str) -> PlatformResult<()> {
        Ok(())
    }
}

impl WindowOverlay for WindowsPlatform {
    fn apply_hints(&self, _hints: OverlayHints) -> PlatformResult<()> {
        Err(stub_err("Layered HWND apply_hints"))
    }
}
