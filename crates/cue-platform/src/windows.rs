//! Windows platform backend using PowerShell / Win32 / UIAutomation / DPAPI hooks.

use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use cue_core::CuePose;

use crate::{
    AccessibilityProvider, AppInfo, AxNode, AxSnapshot, DisplayBounds, InputInjector, MouseButton,
    OverlayHints, OverlayPlacement, PlatformBackend, PlatformError, PlatformResult, PngFrame,
    RectF, ScreenCapture, SecretStore, SystemTray, WindowOverlay, compute_overlay_placement,
    parse_key_chord, parse_png_dimensions,
};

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
        let seq = CAPTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_path =
            std::env::temp_dir().join(format!("aere-cue-capture-{}-{seq}.png", std::process::id()));
        let path_ps = Self::ps_single_quote(&temp_path.to_string_lossy());
        let script = format!(
            r#"
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$bmp = New-Object System.Drawing.Bitmap($b.Width, $b.Height)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
$bmp.Save({path_ps}, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose()
$bmp.Dispose()
"#
        );
        Self::run_powershell(&script)?;

        let png_bytes = std::fs::read(&temp_path)?;
        let _ = std::fs::remove_file(&temp_path);

        let display = self.display_bounds()?;
        let (width, height) = parse_png_dimensions(&png_bytes)
            .unwrap_or((display.bounds.width as u32, display.bounds.height as u32));

        Ok(PngFrame {
            width,
            height,
            scale_factor: display.scale_factor,
            png_bytes,
        })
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
        self.state.lock().unwrap().overlay_hints = hints;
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
        self.state.lock().unwrap().floating_hud_enabled = enabled;
        Ok(())
    }
}

impl PlatformBackend for WindowsPlatform {
    fn os_name(&self) -> &'static str {
        "windows"
    }
}
