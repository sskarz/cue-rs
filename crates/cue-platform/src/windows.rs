//! Windows platform backend using PowerShell / Win32 / UIAutomation / DPAPI hooks.

use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use cue_core::CuePose;

use crate::{
    ACTIVE_WINDOW_CAPTURE_MAX_WIDTH, AccessibilityProvider, AppInfo, AxNode, AxSnapshot,
    DEFAULT_CAPTURE_MAX_WIDTH, DisplayBounds, InputInjector, MouseButton, OverlayHints,
    OverlayPlacement, PlatformBackend, PlatformError, PlatformResult, PngFrame, RectF,
    ScreenCapture, SecretStore, SystemTray, WindowOverlay, compute_active_window_crop_rect,
    compute_overlay_placement, compute_rect_scale_factor, parse_key_chord, parse_png_dimensions,
};

const WINDOWS_CAPTURE_JPEG_QUALITY: u8 = 65;

static CAPTURE_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
struct WindowsState {
    pose: CuePose,
    tooltip: String,
    overlay_hints: OverlayHints,
    floating_hud_enabled: bool,
}

impl Default for WindowsState {
    fn default() -> Self {
        Self {
            pose: CuePose::Resting,
            tooltip: "Aere Cue".to_string(),
            overlay_hints: OverlayHints::default(),
            floating_hud_enabled: false,
        }
    }
}

/// Windows implementation of [`PlatformBackend`].
#[derive(Debug)]
pub struct WindowsPlatform {
    secrets_dir: PathBuf,
    state: Mutex<WindowsState>,
}

impl Default for WindowsPlatform {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowsPlatform {
    pub fn new() -> Self {
        let base = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        Self {
            secrets_dir: base.join("AereCue").join("secrets"),
            state: Mutex::new(WindowsState::default()),
        }
    }

    pub fn is_floating_hud_enabled(&self) -> bool {
        self.state.lock().unwrap().floating_hud_enabled
    }

    fn run_powershell(script: &str) -> PlatformResult<String> {
        let output = Command::new("powershell")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                script,
            ])
            .output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(PlatformError::CommandFailed {
                command: "powershell".into(),
                details: stderr,
            });
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }

    fn ps_single_quote(s: &str) -> String {
        format!("'{}'", s.replace('\'', "''"))
    }

    #[cfg(test)]
    fn build_capture_jpeg_script(path: &str, max_width: u32, quality: u8) -> String {
        Self::build_capture_rect_jpeg_script(path, None, max_width, quality)
    }

    fn build_capture_rect_jpeg_script(
        path: &str,
        crop_rect: Option<RectF>,
        max_width: u32,
        quality: u8,
    ) -> String {
        let path_ps = Self::ps_single_quote(path);
        let bounds_setup = match crop_rect {
            Some(r) => format!(
                "$b = New-Object System.Drawing.Rectangle({}, {}, {}, {})",
                r.x.round() as i32,
                r.y.round() as i32,
                (r.width.round() as i32).max(1),
                (r.height.round() as i32).max(1),
            ),
            None => "$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds".to_string(),
        };
        format!(
            r#"
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
{bounds_setup}
$bmp = New-Object System.Drawing.Bitmap($b.Width, $b.Height)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
$g.Dispose()
$outBmp = $bmp
if ($b.Width -gt {max_width}) {{
    $dstW = {max_width}
    $dstH = [Math]::Max(1, [int][Math]::Round($b.Height * ($dstW / [double]$b.Width)))
    $resized = New-Object System.Drawing.Bitmap($dstW, $dstH)
    $rg = [System.Drawing.Graphics]::FromImage($resized)
    $rg.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBilinear
    $rg.DrawImage($bmp, 0, 0, $dstW, $dstH)
    $rg.Dispose()
    $bmp.Dispose()
    $outBmp = $resized
}}
$codec = [System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object {{ $_.MimeType -eq 'image/jpeg' }} | Select-Object -First 1
if ($null -ne $codec) {{
    $ep = New-Object System.Drawing.Imaging.EncoderParameters(1)
    $ep.Param[0] = New-Object System.Drawing.Imaging.EncoderParameter([System.Drawing.Imaging.Encoder]::Quality, [long]{quality})
    $outBmp.Save({path_ps}, $codec, $ep)
    $ep.Dispose()
}} else {{
    $outBmp.Save({path_ps}, [System.Drawing.Imaging.ImageFormat]::Jpeg)
}}
$outBmp.Dispose()
"#
        )
    }

    fn parse_win32_rect_output(output: &str) -> Option<RectF> {
        let parts: Vec<f32> = output
            .split(',')
            .filter_map(|p| p.trim().parse::<f32>().ok())
            .collect();
        if parts.len() != 4 {
            return None;
        }
        let (left, top, right, bottom) = (parts[0], parts[1], parts[2], parts[3]);
        let width = right - left;
        let height = bottom - top;
        (width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0)
            .then_some(RectF::new(left, top, width, height))
    }

    fn foreground_window_rect() -> Option<RectF> {
        let script = r#"
Add-Type @"
using System;
using System.Runtime.InteropServices;
[StructLayout(LayoutKind.Sequential)]
public struct Win32Rect { public int Left; public int Top; public int Right; public int Bottom; }
public static class Win32FgRect {
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out Win32Rect lpRect);
}
"@
$hwnd = [Win32FgRect]::GetForegroundWindow()
if ($hwnd -ne [IntPtr]::Zero) {
    $r = New-Object Win32Rect
    if ([Win32FgRect]::GetWindowRect($hwnd, [ref]$r)) {
        Write-Output "$($r.Left),$($r.Top),$($r.Right),$($r.Bottom)"
    }
}
"#;
        let out = Self::run_powershell(script).ok()?;
        Self::parse_win32_rect_output(&out)
    }

    fn capture_jpeg_region(
        &self,
        display: &DisplayBounds,
        crop_rect: Option<RectF>,
        max_width: u32,
    ) -> PlatformResult<PngFrame> {
        let seq = CAPTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_path =
            std::env::temp_dir().join(format!("aere-cue-capture-{}-{seq}.jpg", std::process::id()));
        let script = Self::build_capture_rect_jpeg_script(
            &temp_path.to_string_lossy(),
            crop_rect,
            max_width,
            WINDOWS_CAPTURE_JPEG_QUALITY,
        );
        let run_res = Self::run_powershell(&script);
        if let Err(err) = run_res {
            let _ = std::fs::remove_file(&temp_path);
            return Err(err);
        }

        let image_bytes = std::fs::read(&temp_path)?;
        let _ = std::fs::remove_file(&temp_path);

        let logical_rect = crop_rect.unwrap_or(display.bounds);
        let (width, height) = parse_png_dimensions(&image_bytes).unwrap_or((
            logical_rect.width.round().max(1.0) as u32,
            logical_rect.height.round().max(1.0) as u32,
        ));
        let scale_factor =
            compute_rect_scale_factor(logical_rect, width, height, display.scale_factor);

        Ok(PngFrame::new(width, height, scale_factor, image_bytes)
            .with_origin(logical_rect.x, logical_rect.y))
    }

    fn secret_file_path(&self, key: &str) -> PlatformResult<PathBuf> {
        if key.trim().is_empty() {
            return Err(PlatformError::InvalidInput(
                "secret key cannot be empty".into(),
            ));
        }
        let safe_name: String = key
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        Ok(self.secrets_dir.join(format!("{safe_name}.dpapi")))
    }
}

impl ScreenCapture for WindowsPlatform {
    fn capture_primary_png(&self) -> PlatformResult<PngFrame> {
        let display = self.display_bounds()?;
        self.capture_jpeg_region(&display, None, DEFAULT_CAPTURE_MAX_WIDTH)
    }

    fn capture_active_window_or_primary(&self) -> PlatformResult<PngFrame> {
        let display = self.display_bounds()?;
        if let Some(fg_rect) = Self::foreground_window_rect()
            && let Some(crop) = compute_active_window_crop_rect(&[fg_rect], display.bounds)
            && let Ok(frame) =
                self.capture_jpeg_region(&display, Some(crop), ACTIVE_WINDOW_CAPTURE_MAX_WIDTH)
        {
            return Ok(frame);
        }
        self.capture_jpeg_region(&display, None, DEFAULT_CAPTURE_MAX_WIDTH)
    }

    fn display_bounds(&self) -> PlatformResult<DisplayBounds> {
        let script = r#"
Add-Type -AssemblyName System.Windows.Forms
$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
Write-Output "$($b.X),$($b.Y),$($b.Width),$($b.Height)"
"#;
        let out = Self::run_powershell(script)?;
        let parts: Vec<f32> = out
            .split(',')
            .filter_map(|p| p.trim().parse::<f32>().ok())
            .collect();
        if parts.len() == 4 {
            Ok(DisplayBounds::new(
                RectF::new(parts[0], parts[1], parts[2], parts[3]),
                1.0,
            ))
        } else {
            Ok(DisplayBounds::new(
                RectF::new(0.0, 0.0, 1920.0, 1080.0),
                1.0,
            ))
        }
    }
}

impl AccessibilityProvider for WindowsPlatform {
    fn frontmost_app(&self) -> PlatformResult<AppInfo> {
        let script = r#"
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class Win32Fg {
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint pid);
}
"@
$hwnd = [Win32Fg]::GetForegroundWindow()
$pidOut = 0
[void][Win32Fg]::GetWindowThreadProcessId($hwnd, [ref]$pidOut)
$proc = Get-Process -Id $pidOut -ErrorAction SilentlyContinue
if ($proc) {
    Write-Output "$($proc.ProcessName)`n$($proc.Id)"
}
"#;
        let out = Self::run_powershell(script)?;
        let mut lines = out.lines();
        let name = lines.next().unwrap_or("Unknown").trim().to_string();
        let pid = lines.next().and_then(|s| s.trim().parse::<u32>().ok());
        Ok(AppInfo {
            name,
            bundle_id: None,
            pid,
        })
    }

    fn focused_window_title(&self) -> PlatformResult<String> {
        let script = r#"
Add-Type @"
using System;
using System.Text;
using System.Runtime.InteropServices;
public static class Win32Title {
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetWindowText(IntPtr hWnd, StringBuilder lpString, int nMaxCount);
}
"@
$hwnd = [Win32Title]::GetForegroundWindow()
$sb = New-Object System.Text.StringBuilder 512
[void][Win32Title]::GetWindowText($hwnd, $sb, $sb.Capacity)
Write-Output $sb.ToString()
"#;
        Self::run_powershell(script)
    }

    fn focused_browser_url(&self) -> PlatformResult<Option<String>> {
        let script = r#"
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$el = [System.Windows.Automation.AutomationElement]::FocusedElement
if ($null -eq $el) { exit 0 }
$cond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::Edit
)
$root = $el
while ($root -ne $null) {
    $parent = [System.Windows.Automation.TreeWalker]::ControlViewWalker.GetParent($root)
    if ($parent -eq [System.Windows.Automation.AutomationElement]::RootElement) { break }
    $root = $parent
}
if ($root -ne $null) {
    $edit = $root.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $cond)
    if ($edit -ne $null) {
        $pat = $null
        if ($edit.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref]$pat)) {
            $val = $pat.Current.Value
            if ($val -match '^https?://') { Write-Output $val }
        }
    }
}
"#;
        match Self::run_powershell(script) {
            Ok(s) if !s.is_empty() => Ok(Some(s)),
            _ => Ok(None),
        }
    }

    fn snapshot_tree(&self, max_depth: usize) -> PlatformResult<AxSnapshot> {
        let app = self.frontmost_app()?;
        let window_title = self.focused_window_title().unwrap_or_default();
        let browser_url = self.focused_browser_url().ok().flatten();
        let nodes = if max_depth == 0 {
            Vec::new()
        } else {
            let script = r#"
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$el = [System.Windows.Automation.AutomationElement]::FocusedElement
if ($null -ne $el) {
    $r = $el.Current.BoundingRectangle
    Write-Output "$($el.Current.ControlType.ProgrammaticName)`t$($el.Current.Name)`t$($r.X)`t$($r.Y)`t$($r.Width)`t$($r.Height)"
}
"#;
            let mut out_nodes = Vec::new();
            if let Ok(raw) = Self::run_powershell(script) {
                for line in raw.lines() {
                    let cols: Vec<&str> = line.split('\t').collect();
                    if cols.len() >= 6 {
                        out_nodes.push(AxNode {
                            id: (out_nodes.len() + 1) as u32,
                            role: cols[0].trim().to_string(),
                            subrole: None,
                            title: cols[1].trim().to_string(),
                            value: None,
                            placeholder: None,
                            url: None,
                            dom_id: None,
                            bounds: RectF::new(
                                cols[2].trim().parse().unwrap_or(0.0),
                                cols[3].trim().parse().unwrap_or(0.0),
                                cols[4].trim().parse().unwrap_or(0.0),
                                cols[5].trim().parse().unwrap_or(0.0),
                            ),
                            enabled: true,
                            focused: true,
                            actions: Vec::new(),
                            children: Vec::new(),
                        });
                    }
                }
            }
            out_nodes
        };

        Ok(AxSnapshot {
            app,
            window_title,
            browser_url,
            nodes,
        })
    }

    fn has_accessibility_permission(&self) -> bool {
        true
    }
}

impl InputInjector for WindowsPlatform {
    fn click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        let (down_flag, up_flag) = match button {
            MouseButton::Left => (0x0002u32, 0x0004u32),
            MouseButton::Right => (0x0008u32, 0x0010u32),
            MouseButton::Middle => (0x0020u32, 0x0040u32),
        };
        let script = format!(
            r#"
Add-Type @"
using System.Runtime.InteropServices;
public static class Win32Input {{
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int X, int Y);
    [DllImport("user32.dll")] public static extern void mouse_event(uint dwFlags, int dx, int dy, int dwData, int dwExtraInfo);
}}
"@
[void][Win32Input]::SetCursorPos({}, {})
[Win32Input]::mouse_event({down_flag}, 0, 0, 0, 0)
[Win32Input]::mouse_event({up_flag}, 0, 0, 0, 0)
"#,
            x.round() as i32,
            y.round() as i32
        );
        Self::run_powershell(&script)?;
        Ok(())
    }

    fn double_click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        self.click(x, y, button)?;
        self.click(x, y, button)
    }

    fn move_mouse(&self, x: f32, y: f32) -> PlatformResult<()> {
        let script = format!(
            r#"
Add-Type @"
using System.Runtime.InteropServices;
public static class Win32Move {{
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int X, int Y);
}}
"@
[void][Win32Move]::SetCursorPos({}, {})
"#,
            x.round() as i32,
            y.round() as i32
        );
        Self::run_powershell(&script)?;
        Ok(())
    }

    fn type_text(&self, text: &str) -> PlatformResult<()> {
        let escaped: String = text
            .chars()
            .map(|c| match c {
                '+' | '^' | '%' | '~' | '(' | ')' | '{' | '}' | '[' | ']' => format!("{{{c}}}"),
                _ => c.to_string(),
            })
            .collect();
        let ps_text = Self::ps_single_quote(&escaped);
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SendKeys]::SendWait({ps_text})"
        );
        Self::run_powershell(&script)?;
        Ok(())
    }

    fn press_keys(&self, chord: &str) -> PlatformResult<()> {
        let parsed = parse_key_chord(chord)?;
        let sendkeys = Self::ps_single_quote(&parsed.to_windows_sendkeys());
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SendKeys]::SendWait({sendkeys})"
        );
        Self::run_powershell(&script)?;
        Ok(())
    }

    fn scroll(&self, x: f32, y: f32, _delta_x: i32, delta_y: i32) -> PlatformResult<()> {
        let wheel_delta = delta_y.saturating_mul(120);
        let script = format!(
            r#"
Add-Type @"
using System.Runtime.InteropServices;
public static class Win32Scroll {{
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int X, int Y);
    [DllImport("user32.dll")] public static extern void mouse_event(uint dwFlags, int dx, int dy, int dwData, int dwExtraInfo);
}}
"@
[void][Win32Scroll]::SetCursorPos({}, {})
[Win32Scroll]::mouse_event(0x0800, 0, 0, {wheel_delta}, 0)
"#,
            x.round() as i32,
            y.round() as i32
        );
        Self::run_powershell(&script)?;
        Ok(())
    }
}

impl SecretStore for WindowsPlatform {
    fn get_secret(&self, key: &str) -> PlatformResult<Option<String>> {
        let path = self.secret_file_path(key)?;
        if !path.exists() {
            return Ok(None);
        }
        let path_ps = Self::ps_single_quote(&path.to_string_lossy());
        let script = format!(
            r#"
Add-Type -AssemblyName System.Security
$enc = [System.IO.File]::ReadAllBytes({path_ps})
$dec = [System.Security.Cryptography.ProtectedData]::Unprotect($enc, $null, [System.Security.Cryptography.DataProtectionScope]::CurrentUser)
Write-Output ([System.Text.Encoding]::UTF8.GetString($dec))
"#
        );
        let val = Self::run_powershell(&script)?;
        Ok(Some(val))
    }

    fn set_secret(&self, key: &str, value: &str) -> PlatformResult<()> {
        let path = self.secret_file_path(key)?;
        std::fs::create_dir_all(&self.secrets_dir)?;
        let path_ps = Self::ps_single_quote(&path.to_string_lossy());
        let val_ps = Self::ps_single_quote(value);
        let script = format!(
            r#"
Add-Type -AssemblyName System.Security
$raw = [System.Text.Encoding]::UTF8.GetBytes({val_ps})
$enc = [System.Security.Cryptography.ProtectedData]::Protect($raw, $null, [System.Security.Cryptography.DataProtectionScope]::CurrentUser)
[System.IO.File]::WriteAllBytes({path_ps}, $enc)
"#
        );
        Self::run_powershell(&script)?;
        Ok(())
    }

    fn delete_secret(&self, key: &str) -> PlatformResult<()> {
        let path = self.secret_file_path(key)?;
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }
}

impl SystemTray for WindowsPlatform {
    fn set_pose(&self, pose: CuePose) -> PlatformResult<()> {
        self.state.lock().unwrap().pose = pose;
        Ok(())
    }

    fn set_tooltip(&self, text: &str) -> PlatformResult<()> {
        self.state.lock().unwrap().tooltip = text.to_string();
        Ok(())
    }

    fn current_pose(&self) -> CuePose {
        self.state.lock().unwrap().pose
    }
}

impl WindowOverlay for WindowsPlatform {
    fn apply_hints(&self, hints: OverlayHints) -> PlatformResult<()> {
        let floating = {
            let mut state = self.state.lock().unwrap();
            state.overlay_hints = hints;
            state.floating_hud_enabled
        };
        #[cfg(target_os = "windows")]
        if floating {
            hud::apply(true, &hints, false)?;
        }
        #[cfg(not(target_os = "windows"))]
        let _ = floating;
        Ok(())
    }

    fn compute_placement(
        &self,
        panel_width: f32,
        panel_height: f32,
        hints: &OverlayHints,
    ) -> PlatformResult<OverlayPlacement> {
        let display = self.display_bounds()?;
        Ok(compute_overlay_placement(
            &display,
            panel_width,
            panel_height,
            hints,
        ))
    }

    fn apply_floating_hud_style(&self, enabled: bool) -> PlatformResult<()> {
        let hints = {
            let mut state = self.state.lock().unwrap();
            state.floating_hud_enabled = enabled;
            state.overlay_hints
        };
        #[cfg(target_os = "windows")]
        hud::apply(enabled, &hints, hints.notch_attached)?;
        #[cfg(not(target_os = "windows"))]
        let _ = hints;
        Ok(())
    }
}

impl PlatformBackend for WindowsPlatform {
    fn os_name(&self) -> &'static str {
        "windows"
    }
}

/// Restyles and re-centers the HUD window; see [`crate::apply_to_front_app_windows`].
#[cfg(target_os = "windows")]
pub fn apply_to_front_app_windows(enabled: bool) -> PlatformResult<()> {
    let hints = OverlayHints {
        always_on_top: enabled,
        non_activating: enabled,
        notch_attached: enabled,
        ..OverlayHints::default()
    };
    hud::apply(enabled, &hints, enabled)
}

const WS_CAPTION: u32 = 0x00C0_0000;
const WS_THICKFRAME: u32 = 0x0004_0000;
const WS_SYSMENU: u32 = 0x0008_0000;
const WS_MINIMIZEBOX: u32 = 0x0002_0000;
const WS_MAXIMIZEBOX: u32 = 0x0001_0000;
const WS_POPUP: u32 = 0x8000_0000;
const WS_EX_TOPMOST: u32 = 0x0000_0008;
const WS_EX_TRANSPARENT: u32 = 0x0000_0020;
const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
const WS_EX_APPWINDOW: u32 = 0x0004_0000;
const WS_EX_LAYERED: u32 = 0x0008_0000;
const WS_EX_NOACTIVATE: u32 = 0x0800_0000;

/// Maps a window's `(style, extended style)` to the borderless floating HUD styles.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn hud_window_styles(style: u32, ex_style: u32, hints: &OverlayHints) -> (u32, u32) {
    let chrome = WS_CAPTION | WS_THICKFRAME | WS_SYSMENU | WS_MINIMIZEBOX | WS_MAXIMIZEBOX;
    let style = (style & !chrome) | WS_POPUP;
    let mut ex = (ex_style & !WS_EX_APPWINDOW) | WS_EX_TOOLWINDOW;
    for (on, bits) in [
        (hints.always_on_top, WS_EX_TOPMOST),
        (hints.non_activating, WS_EX_NOACTIVATE),
        (hints.click_through, WS_EX_TRANSPARENT | WS_EX_LAYERED),
    ] {
        if on {
            ex |= bits;
        }
    }
    (style, ex)
}

#[cfg(target_os = "windows")]
mod hud {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::Mutex;

    use super::{WS_EX_LAYERED, hud_window_styles};
    use crate::{
        DisplayBounds, HUD_WINDOW_TITLE, OverlayHints, PlatformError, PlatformResult, RectF,
        compute_overlay_placement,
    };

    type Hwnd = *mut c_void;

    const GWL_STYLE: i32 = -16;
    const GWL_EXSTYLE: i32 = -20;
    const SWP_NOSIZE: u32 = 0x0001;
    const SWP_NOMOVE: u32 = 0x0002;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const SWP_FRAMECHANGED: u32 = 0x0020;
    const HWND_TOPMOST: isize = -1;
    const HWND_NOTOPMOST: isize = -2;
    const SPI_GETWORKAREA: u32 = 0x0030;
    const LWA_ALPHA: u32 = 0x0002;

    #[repr(C)]
    #[derive(Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn EnumWindows(callback: unsafe extern "system" fn(Hwnd, isize) -> i32, data: isize)
        -> i32;
        fn GetWindowThreadProcessId(window: Hwnd, process_id: *mut u32) -> u32;
        fn GetWindowTextW(window: Hwnd, text: *mut u16, max: i32) -> i32;
        #[cfg_attr(target_pointer_width = "32", link_name = "GetWindowLongW")]
        fn GetWindowLongPtrW(window: Hwnd, index: i32) -> isize;
        #[cfg_attr(target_pointer_width = "32", link_name = "SetWindowLongW")]
        fn SetWindowLongPtrW(window: Hwnd, index: i32, value: isize) -> isize;
        fn SetWindowPos(
            window: Hwnd,
            after: isize,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            flags: u32,
        ) -> i32;
        fn SetLayeredWindowAttributes(window: Hwnd, key: u32, alpha: u8, flags: u32) -> i32;
        fn GetWindowRect(window: Hwnd, rect: *mut Rect) -> i32;
        fn SystemParametersInfoW(action: u32, param: u32, data: *mut Rect, update: u32) -> i32;
    }

    /// Original `(style, extended style)` per restyled window.
    static SAVED_STYLES: Mutex<Option<HashMap<usize, (u32, u32)>>> = Mutex::new(None);

    unsafe extern "system" fn collect_hud_window(window: Hwnd, data: isize) -> i32 {
        unsafe {
            let mut process_id = 0;
            GetWindowThreadProcessId(window, &mut process_id);
            if process_id == std::process::id() {
                let mut title = [0u16; 64];
                let len = GetWindowTextW(window, title.as_mut_ptr(), title.len() as i32);
                if String::from_utf16_lossy(&title[..len.max(0) as usize]) == HUD_WINDOW_TITLE {
                    (*(data as *mut Vec<Hwnd>)).push(window);
                }
            }
        }
        1
    }

    pub(super) fn apply(enabled: bool, hints: &OverlayHints, place: bool) -> PlatformResult<()> {
        let mut windows: Vec<Hwnd> = Vec::new();
        unsafe { EnumWindows(collect_hud_window, &mut windows as *mut _ as isize) };
        for window in windows {
            // Copy out before calling user32: style changes message the window's thread.
            let (style, ex_style, after) = {
                let current = unsafe {
                    (
                        GetWindowLongPtrW(window, GWL_STYLE) as u32,
                        GetWindowLongPtrW(window, GWL_EXSTYLE) as u32,
                    )
                };
                let mut saved = SAVED_STYLES.lock().unwrap();
                let saved = saved.get_or_insert_default();
                if enabled {
                    let original = *saved.entry(window as usize).or_insert(current);
                    let (style, ex) = hud_window_styles(original.0, original.1, hints);
                    let after = if hints.always_on_top {
                        HWND_TOPMOST
                    } else {
                        HWND_NOTOPMOST
                    };
                    (style, ex, after)
                } else {
                    let Some(original) = saved.remove(&(window as usize)) else {
                        continue;
                    };
                    (original.0, original.1, HWND_NOTOPMOST)
                }
            };
            unsafe {
                SetWindowLongPtrW(window, GWL_STYLE, style as isize);
                SetWindowLongPtrW(window, GWL_EXSTYLE, ex_style as isize);
                if enabled && hints.click_through && ex_style & WS_EX_LAYERED != 0 {
                    SetLayeredWindowAttributes(window, 0, 255, LWA_ALPHA);
                }
                let mut flags = SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE | SWP_FRAMECHANGED;
                let (mut x, mut y) = (0, 0);
                let mut frame = Rect::default();
                let mut work = Rect::default();
                if enabled
                    && place
                    && GetWindowRect(window, &mut frame) != 0
                    && SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut work, 0) != 0
                {
                    let display = DisplayBounds::new(
                        RectF::new(
                            work.left as f32,
                            work.top as f32,
                            (work.right - work.left) as f32,
                            (work.bottom - work.top) as f32,
                        ),
                        1.0,
                    );
                    let target = compute_overlay_placement(
                        &display,
                        (frame.right - frame.left) as f32,
                        (frame.bottom - frame.top) as f32,
                        hints,
                    )
                    .frame;
                    (x, y) = (target.x.round() as i32, target.y.round() as i32);
                    flags &= !SWP_NOMOVE;
                }
                if SetWindowPos(window, after, x, y, 0, 0, flags) == 0 {
                    return Err(PlatformError::Backend(format!(
                        "Unable to restyle the Cue HUD window: {}",
                        std::io::Error::last_os_error()
                    )));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_capture_scale_factor;

    #[test]
    fn hud_styles_strip_chrome_and_float_without_activating() {
        let original = WS_CAPTION | WS_THICKFRAME | WS_SYSMENU;
        let (style, ex) = hud_window_styles(original, WS_EX_APPWINDOW, &OverlayHints::default());
        assert_eq!(style, WS_POPUP);
        assert_eq!(ex, WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE);
    }

    #[test]
    fn capture_script_downscales_to_1280_jpeg_at_quality_65() {
        let script = WindowsPlatform::build_capture_jpeg_script(
            r"C:\Temp\aere-cue.jpg",
            DEFAULT_CAPTURE_MAX_WIDTH,
            WINDOWS_CAPTURE_JPEG_QUALITY,
        );
        assert!(script.contains("$b.Width -gt 1280"));
        assert!(script.contains("image/jpeg"));
        assert!(script.contains("[long]65"));
        assert!(script.contains(r"'C:\Temp\aere-cue.jpg'"));

        // Verify active-window crop script targets exact rect at 1024px / quality 65.
        let crop_script = WindowsPlatform::build_capture_rect_jpeg_script(
            r"C:\Temp\aere-cue-crop.jpg",
            Some(RectF::new(120.0, 80.0, 1100.0, 760.0)),
            ACTIVE_WINDOW_CAPTURE_MAX_WIDTH,
            WINDOWS_CAPTURE_JPEG_QUALITY,
        );
        assert!(crop_script.contains("New-Object System.Drawing.Rectangle(120, 80, 1100, 760)"));
        assert!(crop_script.contains("$b.Width -gt 1024"));
        assert!(crop_script.contains("[long]65"));

        // Verify GetWindowRect parser.
        assert_eq!(
            WindowsPlatform::parse_win32_rect_output("100,50,1200,850"),
            Some(RectF::new(100.0, 50.0, 1100.0, 800.0))
        );
        assert_eq!(
            WindowsPlatform::parse_win32_rect_output("100,50,100,50"),
            None
        );

        // Verify downscaled 1920x1080 -> 1280x720 scale_factor math.
        let display = DisplayBounds::new(RectF::new(0.0, 0.0, 1920.0, 1080.0), 1.0);
        let scale = compute_capture_scale_factor(&display, 1280, 720);
        assert!((scale - (1280.0 / 1920.0)).abs() < 1e-6);
    }
}
