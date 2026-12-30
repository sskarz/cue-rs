//! Windows platform backend using native Win32 FFI (`user32`, `kernel32`, `gdi32`) for hot-path
//! display metrics, foreground inspection, `SendInput` mouse/keyboard synthesis, and GDI screen
//! capture, with bounded UIAutomation / DPAPI fallbacks where needed.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use cue_core::CuePose;

use crate::{
    ACTIVE_WINDOW_CAPTURE_MAX_WIDTH, AccessibilityProvider, AppInfo, AxNode, AxSnapshot,
    AxSnapshotCache, DEFAULT_CAPTURE_MAX_WIDTH, DisplayBounds, InputInjector, KeyChord, KeyCode,
    Modifier, MouseButton, OverlayHints, OverlayPlacement, PlatformBackend, PlatformError,
    PlatformResult, PngFrame, RectF, ScreenCapture, SecretStore, SystemTray, WindowOverlay,
    compute_active_window_crop_rect, compute_overlay_placement, compute_rect_scale_factor,
    parse_key_chord, parse_png_dimensions,
};

const WINDOWS_CAPTURE_JPEG_QUALITY: u8 = 65;

/// Hard node cap for Windows UIAutomation tree snapshots (matches macOS 250-node budget).
const MAX_WINDOWS_AX_NODES: usize = 250;
/// Maximum wall-clock time for a Windows UIAutomation snapshot subprocess.
const WINDOWS_AX_SNAPSHOT_TIMEOUT: Duration = Duration::from_millis(1200);
/// Inner PowerShell stopwatch budget for UIAutomation tree traversal.
const WINDOWS_AX_INNER_BUDGET_MS: u64 = 750;
/// Maximum wall-clock time for a Windows UIAutomation browser URL lookup.
const WINDOWS_BROWSER_URL_TIMEOUT: Duration = Duration::from_millis(800);
/// Maximum UTF-16 code units batched per `SendInput` call during `type_text`.
const MAX_WIN32_UNICODE_CHUNK_UNITS: usize = 32;
/// Bounded gap between clicks of a synthesized double-click.
#[cfg(target_os = "windows")]
const DOUBLE_CLICK_GAP: Duration = Duration::from_millis(12);

static CAPTURE_COUNTER: AtomicU64 = AtomicU64::new(1);

fn last_windows_luma_thumb() -> &'static Mutex<Option<Vec<u8>>> {
    static LAST_THUMB: OnceLock<Mutex<Option<Vec<u8>>>> = OnceLock::new();
    LAST_THUMB.get_or_init(|| Mutex::new(None))
}

#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn update_windows_luma_thumb_from_bgra(bgra: &[u8], width: usize, height: usize) {
    let thumb = crate::compute_luma_thumb_96x54(bgra, width, height);
    if let Ok(mut guard) = last_windows_luma_thumb().lock() {
        *guard = thumb;
    }
}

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
    ax_snapshot_cache: Mutex<AxSnapshotCache>,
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
            ax_snapshot_cache: Mutex::new(AxSnapshotCache::default()),
        }
    }

    fn invalidate_ax_cache(&self) {
        self.ax_snapshot_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .invalidate();
    }

    pub fn is_floating_hud_enabled(&self) -> bool {
        self.state.lock().unwrap().floating_hud_enabled
    }

    fn run_powershell(script: &str) -> PlatformResult<String> {
        Self::run_powershell_with_stdin(script, None)
    }

    fn run_powershell_with_stdin(
        script: &str,
        stdin_bytes: Option<&[u8]>,
    ) -> PlatformResult<String> {
        let mut cmd = Command::new("powershell");
        cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        if stdin_bytes.is_some() {
            cmd.stdin(Stdio::piped());
        } else {
            cmd.stdin(Stdio::null());
        }

        let mut child = cmd.spawn()?;
        if let Some(bytes) = stdin_bytes
            && let Some(mut stdin) = child.stdin.take()
        {
            stdin.write_all(bytes)?;
        }

        let output = child.wait_with_output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(PlatformError::CommandFailed {
                command: "powershell".into(),
                details: stderr,
            });
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }

    fn run_powershell_with_timeout(script: &str, timeout: Duration) -> PlatformResult<String> {
        let mut child = Command::new("powershell")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                script,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stdout_handle = child.stdout.take().map(|mut pipe| {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = pipe.read_to_end(&mut buf);
                buf
            })
        });
        let stderr_handle = child.stderr.take().map(|mut pipe| {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = pipe.read_to_end(&mut buf);
                buf
            })
        });

        let deadline = Instant::now() + timeout;
        let status = loop {
            match child.try_wait()? {
                Some(status) => break status,
                None if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    if let Some(h) = stdout_handle {
                        let _ = h.join();
                    }
                    if let Some(h) = stderr_handle {
                        let _ = h.join();
                    }
                    return Err(PlatformError::CommandFailed {
                        command: "powershell".into(),
                        details: format!("timed out after {}ms", timeout.as_millis()),
                    });
                }
                None => std::thread::sleep(Duration::from_millis(10)),
            }
        };

        let stdout = stdout_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        let stderr = stderr_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();

        if !status.success() {
            return Err(PlatformError::CommandFailed {
                command: "powershell".into(),
                details: String::from_utf8_lossy(&stderr).trim().to_string(),
            });
        }
        Ok(String::from_utf8_lossy(&stdout).trim().to_string())
    }

    fn ps_single_quote(s: &str) -> String {
        // PowerShell treats ASCII `'` and four Unicode single-quote variants as string delimiters.
        let mut out = String::with_capacity(s.len() + 2);
        out.push('\'');
        for ch in s.chars() {
            match ch {
                '\'' | '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => {
                    out.push(ch);
                    out.push(ch);
                }
                _ => out.push(ch),
            }
        }
        out.push('\'');
        out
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

    #[cfg(test)]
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
        #[cfg(target_os = "windows")]
        {
            win32::foreground_window_rect()
        }
        #[cfg(not(target_os = "windows"))]
        {
            None
        }
    }

    fn capture_region_with_fallback(
        &self,
        display: &DisplayBounds,
        crop_rect: Option<RectF>,
        max_width: u32,
        quality: u8,
    ) -> PlatformResult<PngFrame> {
        #[cfg(target_os = "windows")]
        {
            if let Ok(frame) = win32::capture_gdi_region(display, crop_rect, max_width) {
                return Ok(frame);
            }
        }
        self.capture_jpeg_region_powershell(display, crop_rect, max_width, quality)
    }

    fn capture_jpeg_region_powershell(
        &self,
        display: &DisplayBounds,
        crop_rect: Option<RectF>,
        max_width: u32,
        quality: u8,
    ) -> PlatformResult<PngFrame> {
        let seq = CAPTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_path =
            std::env::temp_dir().join(format!("aere-cue-capture-{}-{seq}.jpg", std::process::id()));
        let script = Self::build_capture_rect_jpeg_script(
            &temp_path.to_string_lossy(),
            crop_rect,
            max_width,
            quality.clamp(10, 100),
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
    fn capture_primary_with_max_dim(&self, max_dim: u32, quality: f32) -> PlatformResult<PngFrame> {
        let display = self.display_bounds()?;
        let quality_u8 = if quality.is_finite() {
            (quality.clamp(0.1, 1.0) * 100.0).round() as u8
        } else {
            WINDOWS_CAPTURE_JPEG_QUALITY
        };
        self.capture_region_with_fallback(&display, None, max_dim, quality_u8)
    }

    fn capture_primary_png(&self) -> PlatformResult<PngFrame> {
        let display = self.display_bounds()?;
        self.capture_region_with_fallback(
            &display,
            None,
            DEFAULT_CAPTURE_MAX_WIDTH,
            WINDOWS_CAPTURE_JPEG_QUALITY,
        )
    }

    fn capture_active_window_or_primary(&self) -> PlatformResult<PngFrame> {
        let display = self.display_bounds()?;
        if let Some(fg_rect) = Self::foreground_window_rect()
            && let Some(crop) = compute_active_window_crop_rect(&[fg_rect], display.bounds)
            && let Ok(frame) = self.capture_region_with_fallback(
                &display,
                Some(crop),
                ACTIVE_WINDOW_CAPTURE_MAX_WIDTH,
                WINDOWS_CAPTURE_JPEG_QUALITY,
            )
        {
            return Ok(frame);
        }
        self.capture_region_with_fallback(
            &display,
            None,
            DEFAULT_CAPTURE_MAX_WIDTH,
            WINDOWS_CAPTURE_JPEG_QUALITY,
        )
    }

    fn latest_luma_thumb_96x54(&self) -> Option<Vec<u8>> {
        last_windows_luma_thumb()
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
    }

    fn display_bounds(&self) -> PlatformResult<DisplayBounds> {
        #[cfg(target_os = "windows")]
        {
            Ok(win32::display_bounds())
        }
        #[cfg(not(target_os = "windows"))]
        {
            Ok(DisplayBounds::new(
                RectF::new(0.0, 0.0, 1920.0, 1080.0),
                1.0,
            ))
        }
    }
}

impl AccessibilityProvider for WindowsPlatform {
    fn frontmost_app(&self) -> PlatformResult<AppInfo> {
        #[cfg(target_os = "windows")]
        {
            Ok(win32::frontmost_app())
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err(PlatformError::NotImplemented {
                os: "windows",
                capability: "frontmost_app (requires Windows host)",
            })
        }
    }

    fn focused_window_title(&self) -> PlatformResult<String> {
        #[cfg(target_os = "windows")]
        {
            Ok(win32::focused_window_title())
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err(PlatformError::NotImplemented {
                os: "windows",
                capability: "focused_window_title (requires Windows host)",
            })
        }
    }

    fn focused_browser_url(&self) -> PlatformResult<Option<String>> {
        // Fast path: skip UIAutomation subprocess completely when the foreground process is not a
        // known web browser.
        if let Ok(app) = self.frontmost_app()
            && !is_windows_browser_process(&app.name)
        {
            return Ok(None);
        }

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
        match Self::run_powershell_with_timeout(script, WINDOWS_BROWSER_URL_TIMEOUT) {
            Ok(s) if !s.is_empty() => Ok(Some(s)),
            _ => Ok(None),
        }
    }

    fn snapshot_tree(&self, max_depth: usize) -> PlatformResult<AxSnapshot> {
        self.snapshot_tree_with_budget(max_depth, WINDOWS_AX_SNAPSHOT_TIMEOUT)
    }

    fn snapshot_tree_with_budget(
        &self,
        max_depth: usize,
        time_budget: Duration,
    ) -> PlatformResult<AxSnapshot> {
        let app = self.frontmost_app()?;
        let window_title = self.focused_window_title().unwrap_or_default();
        let now = Instant::now();
        if max_depth > 0
            && let Some(cached) = self
                .ax_snapshot_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get_fresh(&app, &window_title, max_depth, now)
        {
            return Ok(cached);
        }

        let browser_url = if is_windows_browser_process(&app.name) {
            self.focused_browser_url().ok().flatten()
        } else {
            None
        };
        let mut timed_out = false;
        let nodes = if max_depth == 0 {
            Vec::new()
        } else {
            let effective_timeout =
                time_budget.clamp(Duration::from_millis(50), WINDOWS_AX_SNAPSHOT_TIMEOUT);
            let inner_budget_ms = (effective_timeout.as_millis() as u64)
                .saturating_mul(3)
                .saturating_div(4)
                .clamp(25, WINDOWS_AX_INNER_BUDGET_MS);
            let script =
                build_uia_snapshot_script(max_depth, MAX_WINDOWS_AX_NODES, inner_budget_ms);
            match Self::run_powershell_with_timeout(&script, effective_timeout) {
                Ok(raw) => parse_uia_snapshot_lines(&raw, MAX_WINDOWS_AX_NODES),
                Err(_) => {
                    timed_out = true;
                    Vec::new()
                }
            }
        };

        if nodes.is_empty()
            && timed_out
            && let Some((fallback, age)) = self
                .ax_snapshot_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get_stale_fallback_with_age(&app, &window_title, Instant::now())
        {
            eprintln!(
                "[cue-platform] Windows AX snapshot timed out on '{}' ({}); returning stale fallback ({} nodes, age={}ms)",
                app.name,
                window_title,
                fallback.nodes.len(),
                age.as_millis()
            );
            return Ok(fallback);
        }

        let snapshot = AxSnapshot {
            app,
            window_title,
            browser_url,
            nodes,
        };
        self.ax_snapshot_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .store(snapshot.clone(), max_depth, Instant::now());
        Ok(snapshot)
    }

    fn has_accessibility_permission(&self) -> bool {
        true
    }

    fn ensure_frontmost_window_focused(&self) -> PlatformResult<bool> {
        ensure_frontmost_window_focused()
    }
}

impl InputInjector for WindowsPlatform {
    fn click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        self.invalidate_ax_cache();
        #[cfg(target_os = "windows")]
        {
            win32::click(x, y, button)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (x, y, button);
            Err(PlatformError::NotImplemented {
                os: "windows",
                capability: "click (requires Windows host)",
            })
        }
    }

    fn double_click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        self.invalidate_ax_cache();
        #[cfg(target_os = "windows")]
        {
            win32::double_click(x, y, button)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (x, y, button);
            Err(PlatformError::NotImplemented {
                os: "windows",
                capability: "double_click (requires Windows host)",
            })
        }
    }

    fn move_mouse(&self, x: f32, y: f32) -> PlatformResult<()> {
        #[cfg(target_os = "windows")]
        {
            win32::move_mouse(x, y)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (x, y);
            Err(PlatformError::NotImplemented {
                os: "windows",
                capability: "move_mouse (requires Windows host)",
            })
        }
    }

    fn drag(
        &self,
        from_x: f32,
        from_y: f32,
        to_x: f32,
        to_y: f32,
        duration_ms: u64,
    ) -> PlatformResult<()> {
        self.invalidate_ax_cache();
        #[cfg(target_os = "windows")]
        {
            win32::drag(from_x, from_y, to_x, to_y, duration_ms)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (from_x, from_y, to_x, to_y, duration_ms);
            Err(PlatformError::NotImplemented {
                os: "windows",
                capability: "drag (requires Windows host)",
            })
        }
    }

    fn type_text(&self, text: &str) -> PlatformResult<()> {
        if text.is_empty() {
            return Ok(());
        }
        self.invalidate_ax_cache();
        #[cfg(target_os = "windows")]
        {
            win32::type_text(text)
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err(PlatformError::NotImplemented {
                os: "windows",
                capability: "type_text (requires Windows host)",
            })
        }
    }

    fn press_keys(&self, chord: &str) -> PlatformResult<()> {
        self.invalidate_ax_cache();
        let parsed = parse_key_chord(chord)?;
        let resolved = resolve_win32_vk_chord(&parsed)?;
        #[cfg(target_os = "windows")]
        {
            win32::press_vk_chord(&resolved)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = resolved;
            Err(PlatformError::NotImplemented {
                os: "windows",
                capability: "press_keys (requires Windows host)",
            })
        }
    }

    fn scroll(&self, x: f32, y: f32, delta_x: i32, delta_y: i32) -> PlatformResult<()> {
        self.invalidate_ax_cache();
        #[cfg(target_os = "windows")]
        {
            win32::scroll(x, y, delta_x, delta_y)
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (x, y, delta_x, delta_y);
            Err(PlatformError::NotImplemented {
                os: "windows",
                capability: "scroll (requires Windows host)",
            })
        }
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
        let script = format!(
            r#"
Add-Type -AssemblyName System.Security
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
$val = [Console]::In.ReadToEnd()
$raw = [System.Text.Encoding]::UTF8.GetBytes($val)
$enc = [System.Security.Cryptography.ProtectedData]::Protect($raw, $null, [System.Security.Cryptography.DataProtectionScope]::CurrentUser)
[System.IO.File]::WriteAllBytes({path_ps}, $enc)
"#
        );
        Self::run_powershell_with_stdin(&script, Some(value.as_bytes()))?;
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

/// DWM attribute IDs for Windows 10/11 dark mode and custom titlebar colors.
pub(crate) const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
pub(crate) const DWMWA_CAPTION_COLOR: u32 = 35;
pub(crate) const DWMWA_TEXT_COLOR: u32 = 36;

/// Canonical Scribble titlebar ink color (`0xRRGGBB`) for Windows `DWMWA_TEXT_COLOR`.
pub(crate) const fn win32_titlebar_text_rgb(is_dark: bool) -> u32 {
    if is_dark { 0xF2_F0_E8 } else { 0x15_15_15 }
}

/// Computes `(use_dark_mode, caption_colorref, text_colorref)` for Win32 `DwmSetWindowAttribute`.
pub(crate) const fn win32_dwm_titlebar_attributes(is_dark: bool, bg_rgb: u32) -> (u32, u32, u32) {
    let dark_flag = if is_dark { 1 } else { 0 };
    let caption = crate::rgb_u24_to_win32_colorref(bg_rgb);
    let text = crate::rgb_u24_to_win32_colorref(win32_titlebar_text_rgb(is_dark));
    (dark_flag, caption, text)
}

/// Applies native Windows 10/11 DWM dark mode, caption color, and title text color to every
/// top-level window owned by this process whose title matches `title`.
/// Ensures the foreground Windows application window is restored, raised, and focused.
pub fn ensure_frontmost_window_focused() -> PlatformResult<bool> {
    #[cfg(target_os = "windows")]
    {
        Ok(win32::ensure_frontmost_window_focused())
    }
    #[cfg(not(target_os = "windows"))]
    {
        Ok(false)
    }
}

pub fn apply_window_titlebar_theme(
    title: &str,
    is_dark: bool,
    bg_rgb: u32,
) -> PlatformResult<bool> {
    if title.is_empty() {
        return Ok(false);
    }
    #[cfg(target_os = "windows")]
    {
        hud::apply_titlebar_theme(title, is_dark, bg_rgb)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (is_dark, bg_rgb);
        Ok(false)
    }
}

// ---------------------------------------------------------------------------
// Platform-neutral Win32 input, GDI, and UIA helpers (unit-tested on all OSes)
// ---------------------------------------------------------------------------

/// Maps global screen coordinates `(x, y)` into Win32 `SendInput` absolute virtual-desktop
/// coordinates in `0..=65535` (for use with `MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK`).
fn normalize_virtual_desktop_coords(x: f32, y: f32, virtual_bounds: RectF) -> (i32, i32) {
    let norm_axis = |pos: f32, origin: f32, extent: f32| -> i32 {
        if !pos.is_finite() || !origin.is_finite() || !extent.is_finite() || extent <= 1.0 {
            return 0;
        }
        let ratio = (pos - origin) / (extent - 1.0);
        (ratio * 65_535.0).round().clamp(0.0, 65_535.0) as i32
    };
    (
        norm_axis(x, virtual_bounds.x, virtual_bounds.width),
        norm_axis(y, virtual_bounds.y, virtual_bounds.height),
    )
}

/// Computes target `(width, height)` for downscaling a captured region to `max_width` while
/// preserving aspect ratio.
fn compute_capture_target_size(src_width: u32, src_height: u32, max_width: u32) -> (u32, u32) {
    let w = src_width.max(1);
    let h = src_height.max(1);
    if max_width == 0 || w <= max_width {
        return (w, h);
    }
    let dst_w = max_width;
    let dst_h = ((h as f64) * (dst_w as f64) / (w as f64)).round().max(1.0) as u32;
    (dst_w, dst_h)
}

/// Extracts a clean process name from a Win32 full executable path returned by
/// `QueryFullProcessImageNameW` (e.g. `C:\Program Files\Chrome\chrome.exe` -> `chrome`).
fn extract_windows_process_name(path: &str) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return "Unknown".to_string();
    }
    let file_name = trimmed.rsplit(['\\', '/']).next().unwrap_or(trimmed).trim();
    let stem =
        if file_name.len() > 4 && file_name[file_name.len() - 4..].eq_ignore_ascii_case(".exe") {
            &file_name[..file_name.len() - 4]
        } else {
            file_name
        };
    if stem.is_empty() {
        "Unknown".to_string()
    } else {
        stem.to_string()
    }
}

/// Returns `true` when `process_name` looks like a Windows web browser whose URL bar is worth
/// querying via UIAutomation.
fn is_windows_browser_process(process_name: &str) -> bool {
    let lower = process_name.trim().to_ascii_lowercase();
    [
        "chrome",
        "msedge",
        "firefox",
        "brave",
        "opera",
        "vivaldi",
        "arc",
        "zen",
        "chromium",
        "waterfox",
        "librewolf",
        "floorp",
    ]
    .iter()
    .any(|name| lower == *name || lower.starts_with(name))
}

/// Splits `text` into bounded UTF-16 code-unit chunks for `SendInput` (`KEYEVENTF_UNICODE`),
/// normalizing `\r\n` to `\n` and never splitting a UTF-16 surrogate pair across chunk boundaries.
fn chunk_utf16_for_send_input(text: &str, max_units: usize) -> Vec<Vec<u16>> {
    let limit = max_units.max(2);
    let mut chunks: Vec<Vec<u16>> = Vec::new();
    let mut current: Vec<u16> = Vec::new();
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        // Collapse CRLF into a single newline so we don't emit duplicate Enter presses.
        let ch = if ch == '\r' && chars.peek() == Some(&'\n') {
            chars.next();
            '\n'
        } else {
            ch
        };
        let mut buf = [0u16; 2];
        let encoded = ch.encode_utf16(&mut buf);
        if !current.is_empty() && current.len() + encoded.len() > limit {
            chunks.push(std::mem::take(&mut current));
        }
        current.extend_from_slice(encoded);
    }

    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Resolved Win32 virtual-key chord ready for `SendInput`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Win32KeyChord {
    modifiers: Vec<u16>,
    key_vk: u16,
    extended: bool,
}

const VK_BACK: u16 = 0x08;
const VK_TAB: u16 = 0x09;
const VK_RETURN: u16 = 0x0D;
const VK_SHIFT: u16 = 0x10;
const VK_CONTROL: u16 = 0x11;
const VK_MENU: u16 = 0x12;
const VK_ESCAPE: u16 = 0x1B;
const VK_SPACE: u16 = 0x20;
const VK_PRIOR: u16 = 0x21;
const VK_NEXT: u16 = 0x22;
const VK_END: u16 = 0x23;
const VK_HOME: u16 = 0x24;
const VK_LEFT: u16 = 0x25;
const VK_UP: u16 = 0x26;
const VK_RIGHT: u16 = 0x27;
const VK_DOWN: u16 = 0x28;
const VK_DELETE: u16 = 0x2E;
const VK_LWIN: u16 = 0x5B;
const VK_F1: u16 = 0x70;
const VK_OEM_1: u16 = 0xBA;
const VK_OEM_PLUS: u16 = 0xBB;
const VK_OEM_COMMA: u16 = 0xBC;
const VK_OEM_MINUS: u16 = 0xBD;
const VK_OEM_PERIOD: u16 = 0xBE;
const VK_OEM_2: u16 = 0xBF;
const VK_OEM_3: u16 = 0xC0;
const VK_OEM_4: u16 = 0xDB;
const VK_OEM_5: u16 = 0xDC;
const VK_OEM_6: u16 = 0xDD;
const VK_OEM_7: u16 = 0xDE;

/// Resolves a platform-neutral [`KeyChord`] into Win32 virtual keycodes for `SendInput`.
fn resolve_win32_vk_chord(chord: &KeyChord) -> PlatformResult<Win32KeyChord> {
    let mut modifiers: Vec<u16> = Vec::with_capacity(chord.modifiers.len() + 1);
    for m in &chord.modifiers {
        let vk = match m {
            Modifier::Control => VK_CONTROL,
            Modifier::Command => VK_LWIN,
            Modifier::Alt => VK_MENU,
            Modifier::Shift => VK_SHIFT,
        };
        if !modifiers.contains(&vk) {
            modifiers.push(vk);
        }
    }

    let (key_vk, extended, needs_shift) = match chord.key {
        KeyCode::Char(c) => match c {
            'a'..='z' => (0x41 + (c as u16 - 'a' as u16), false, false),
            'A'..='Z' => (0x41 + (c as u16 - 'A' as u16), false, true),
            '0'..='9' => (0x30 + (c as u16 - '0' as u16), false, false),
            '-' => (VK_OEM_MINUS, false, false),
            '=' => (VK_OEM_PLUS, false, false),
            '[' => (VK_OEM_4, false, false),
            ']' => (VK_OEM_6, false, false),
            '\\' => (VK_OEM_5, false, false),
            ';' => (VK_OEM_1, false, false),
            '\'' => (VK_OEM_7, false, false),
            ',' => (VK_OEM_COMMA, false, false),
            '.' => (VK_OEM_PERIOD, false, false),
            '/' => (VK_OEM_2, false, false),
            '`' => (VK_OEM_3, false, false),
            '!' => (0x31, false, true),
            '@' => (0x32, false, true),
            '#' => (0x33, false, true),
            '$' => (0x34, false, true),
            '%' => (0x35, false, true),
            '^' => (0x36, false, true),
            '&' => (0x37, false, true),
            '*' => (0x38, false, true),
            '(' => (0x39, false, true),
            ')' => (0x30, false, true),
            '_' => (VK_OEM_MINUS, false, true),
            '+' => (VK_OEM_PLUS, false, true),
            '{' => (VK_OEM_4, false, true),
            '}' => (VK_OEM_6, false, true),
            '|' => (VK_OEM_5, false, true),
            ':' => (VK_OEM_1, false, true),
            '"' => (VK_OEM_7, false, true),
            '<' => (VK_OEM_COMMA, false, true),
            '>' => (VK_OEM_PERIOD, false, true),
            '?' => (VK_OEM_2, false, true),
            '~' => (VK_OEM_3, false, true),
            other => {
                return Err(PlatformError::InvalidInput(format!(
                    "unsupported Windows virtual key character '{other}'"
                )));
            }
        },
        KeyCode::Enter => (VK_RETURN, false, false),
        KeyCode::Tab => (VK_TAB, false, false),
        KeyCode::Escape => (VK_ESCAPE, false, false),
        KeyCode::Backspace => (VK_BACK, false, false),
        KeyCode::Delete => (VK_DELETE, true, false),
        KeyCode::Space => (VK_SPACE, false, false),
        KeyCode::Up => (VK_UP, true, false),
        KeyCode::Down => (VK_DOWN, true, false),
        KeyCode::Left => (VK_LEFT, true, false),
        KeyCode::Right => (VK_RIGHT, true, false),
        KeyCode::Home => (VK_HOME, true, false),
        KeyCode::End => (VK_END, true, false),
        KeyCode::PageUp => (VK_PRIOR, true, false),
        KeyCode::PageDown => (VK_NEXT, true, false),
        KeyCode::F(n) if (1..=12).contains(&n) => (VK_F1 + u16::from(n - 1), false, false),
        KeyCode::F(n) => {
            return Err(PlatformError::InvalidInput(format!(
                "unsupported function key F{n}"
            )));
        }
    };

    if needs_shift && !modifiers.contains(&VK_SHIFT) {
        modifiers.push(VK_SHIFT);
    }

    Ok(Win32KeyChord {
        modifiers,
        key_vk,
        extended,
    })
}

/// Builds a bounded UIAutomation PowerShell snapshot script capped by `max_depth`, `max_nodes`,
/// and `budget_ms`.
fn build_uia_snapshot_script(max_depth: usize, max_nodes: usize, budget_ms: u64) -> String {
    let capped_depth = max_depth.min(16);
    let capped_nodes = max_nodes.min(MAX_WINDOWS_AX_NODES);
    format!(
        r#"
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$focused = [System.Windows.Automation.AutomationElement]::FocusedElement
if ($null -eq $focused) {{ exit 0 }}
$walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker
$root = $focused
while ($null -ne $root) {{
    $parent = $walker.GetParent($root)
    if ($null -eq $parent -or $parent -eq [System.Windows.Automation.AutomationElement]::RootElement) {{ break }}
    $root = $parent
}}
$queue = New-Object System.Collections.Queue
$queue.Enqueue(@($root, 0))
$emitted = 0
while ($queue.Count -gt 0 -and $emitted -lt {capped_nodes} -and $sw.ElapsedMilliseconds -lt {budget_ms}) {{
    $item = $queue.Dequeue()
    $el = $item[0]
    $depth = [int]$item[1]
    try {{
        $r = $el.Current.BoundingRectangle
        $role = ($el.Current.ControlType.ProgrammaticName -replace "[\r\n\t]", " ")
        $name = ($el.Current.Name -replace "[\r\n\t]", " ").Trim()
        if ([string]::IsNullOrWhiteSpace($name)) {{
            $name = ($el.Current.HelpText -replace "[\r\n\t]", " ").Trim()
        }}
        $isFocused = if ($el.Current.HasKeyboardFocus) {{ "1" }} else {{ "0" }}
        $isEnabled = if ($el.Current.IsEnabled) {{ "1" }} else {{ "0" }}
        Write-Output "$role`t$name`t$($r.X)`t$($r.Y)`t$($r.Width)`t$($r.Height)`t$isEnabled`t$isFocused"
        $emitted++
        if ($depth -lt {capped_depth} -and $emitted -lt {capped_nodes}) {{
            $child = $walker.GetFirstChild($el)
            while ($null -ne $child -and $emitted -lt {capped_nodes} -and $sw.ElapsedMilliseconds -lt {budget_ms}) {{
                $queue.Enqueue(@($child, $depth + 1))
                $child = $walker.GetNextSibling($child)
            }}
        }}
    }} catch {{}}
}}
"#
    )
}

/// Parses tab-separated UIAutomation node lines into bounded [`AxNode`] records.
fn parse_uia_snapshot_lines(raw: &str, max_nodes: usize) -> Vec<AxNode> {
    let mut out_nodes = Vec::new();
    let limit = max_nodes.min(MAX_WINDOWS_AX_NODES);
    for line in raw.lines() {
        if out_nodes.len() >= limit {
            break;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 6 {
            continue;
        }
        let x = cols[2].trim().parse::<f32>().unwrap_or(0.0);
        let y = cols[3].trim().parse::<f32>().unwrap_or(0.0);
        let w = cols[4].trim().parse::<f32>().unwrap_or(0.0);
        let h = cols[5].trim().parse::<f32>().unwrap_or(0.0);
        let bounds = if x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite() {
            RectF::new(x, y, w.max(0.0), h.max(0.0))
        } else {
            RectF::new(0.0, 0.0, 0.0, 0.0)
        };
        let enabled = cols.get(6).map(|v| v.trim() != "0").unwrap_or(true);
        let focused = cols.get(7).map(|v| v.trim() == "1").unwrap_or(false);
        let mut node = AxNode {
            id: (out_nodes.len() + 1) as u32,
            role: cols[0].trim().to_string(),
            subrole: None,
            title: crate::sanitize_ax_label_text(cols[1]),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds,
            enabled,
            focused,
            in_popup: false,
            actions: Vec::new(),
            children: Vec::new(),
        };
        if node.title.is_empty() && crate::is_unlabeled_interactive_input_role(&node.role) {
            if crate::should_retain_unlabeled_interactive_node(&node) {
                if let Some(fallback) = crate::unlabeled_interactive_fallback_label(&node.role) {
                    node.title = fallback.to_string();
                }
            } else if !node.focused {
                continue;
            }
        }
        out_nodes.push(node);
    }
    out_nodes
}

/// On-device OCR stub for Windows (returns empty list until native WinRT OCR is wired).
pub fn ocr_all_labels(_frame: &PngFrame) -> Vec<crate::OcrLabel> {
    Vec::new()
}

/// Encodes a top-down 32-bit BGRA pixel buffer (`width * height * 4` bytes) into a valid 24-bit
/// RGB PNG in memory without external dependencies.
fn encode_bgra_to_png(width: u32, height: u32, bgra: &[u8]) -> PlatformResult<Vec<u8>> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| PlatformError::Backend("screen capture dimensions overflowed".into()))?;
    if width == 0 || height == 0 || bgra.len() < expected {
        return Err(PlatformError::Backend(format!(
            "invalid BGRA buffer for {}x{} capture (got {} bytes, need {})",
            width,
            height,
            bgra.len(),
            expected
        )));
    }

    let row_rgb_len = (width as usize) * 3;
    let raw_len = (height as usize) * (row_rgb_len + 1);
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..height as usize {
        raw.push(0); // PNG filter type 0 (None)
        let row_start = y * (width as usize) * 4;
        for x in 0..width as usize {
            let px = row_start + x * 4;
            raw.push(bgra[px + 2]); // R
            raw.push(bgra[px + 1]); // G
            raw.push(bgra[px]); // B
        }
    }

    // Wrap raw scanlines in a valid zlib stream using uncompressed (stored) deflate blocks.
    let block_count = raw.len().div_ceil(65_535).max(1);
    let mut zlib = Vec::with_capacity(2 + raw.len() + block_count * 5 + 4);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut offset = 0usize;
    while offset < raw.len() {
        let chunk_len = (raw.len() - offset).min(65_535);
        let is_final = offset + chunk_len >= raw.len();
        zlib.push(if is_final { 0x01 } else { 0x00 });
        let len_u16 = chunk_len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
        offset += chunk_len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(8 + 25 + 12 + zlib.len() + 12);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // 8-bit depth
    ihdr[9] = 2; // RGB truecolor
    ihdr[10] = 0; // deflate compression
    ihdr[11] = 0; // adaptive filtering
    ihdr[12] = 0; // no interlace
    append_png_chunk(&mut png, b"IHDR", &ihdr);
    append_png_chunk(&mut png, b"IDAT", &zlib);
    append_png_chunk(&mut png, b"IEND", &[]);
    Ok(png)
}

fn append_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xFFFF_FFFF, chunk_type);
    crc = crc32_update(crc, data);
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in bytes {
        a = (a + u32::from(byte)) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

// ---------------------------------------------------------------------------
// Native Win32 FFI (`user32.dll`, `kernel32.dll`, `gdi32.dll`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
mod win32 {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr::{null, null_mut};

    use super::{
        DOUBLE_CLICK_GAP, MAX_WIN32_UNICODE_CHUNK_UNITS, VK_RETURN, Win32KeyChord,
        chunk_utf16_for_send_input, compute_capture_target_size, encode_bgra_to_png,
        extract_windows_process_name, normalize_virtual_desktop_coords,
    };
    use crate::{
        AppInfo, DisplayBounds, MouseButton, PlatformError, PlatformResult, PngFrame, RectF,
        compute_rect_scale_factor,
    };

    type Hwnd = *mut c_void;
    type Hdc = *mut c_void;
    type Hbitmap = *mut c_void;
    type Hgdiobj = *mut c_void;
    type Handle = *mut c_void;
    type Hmodule = *mut c_void;

    const SM_CXSCREEN: i32 = 0;
    const SM_CYSCREEN: i32 = 1;
    const SM_XVIRTUALSCREEN: i32 = 76;
    const SM_YVIRTUALSCREEN: i32 = 77;
    const SM_CXVIRTUALSCREEN: i32 = 78;
    const SM_CYVIRTUALSCREEN: i32 = 79;

    const LOGPIXELSX: i32 = 88;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;

    const INPUT_MOUSE: u32 = 0;
    const INPUT_KEYBOARD: u32 = 1;

    const MOUSEEVENTF_MOVE: u32 = 0x0001;
    const MOUSEEVENTF_LEFTDOWN: u32 = 0x0002;
    const MOUSEEVENTF_LEFTUP: u32 = 0x0004;
    const MOUSEEVENTF_RIGHTDOWN: u32 = 0x0008;
    const MOUSEEVENTF_RIGHTUP: u32 = 0x0010;
    const MOUSEEVENTF_MIDDLEDOWN: u32 = 0x0020;
    const MOUSEEVENTF_MIDDLEUP: u32 = 0x0040;
    const MOUSEEVENTF_WHEEL: u32 = 0x0800;
    const MOUSEEVENTF_HWHEEL: u32 = 0x1000;
    const MOUSEEVENTF_VIRTUALDESK: u32 = 0x4000;
    const MOUSEEVENTF_ABSOLUTE: u32 = 0x8000;

    const KEYEVENTF_EXTENDEDKEY: u32 = 0x0001;
    const KEYEVENTF_KEYUP: u32 = 0x0002;
    const KEYEVENTF_UNICODE: u32 = 0x0004;

    const SRCCOPY: u32 = 0x00CC_0020;
    const CAPTUREBLT: u32 = 0x4000_0000;
    const HALFTONE: i32 = 4;
    const DIB_RGB_COLORS: u32 = 0;
    const BI_RGB: u32 = 0;

    #[repr(C)]
    #[derive(Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MouseInput {
        dx: i32,
        dy: i32,
        mouse_data: u32,
        dw_flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KeybdInput {
        w_vk: u16,
        w_scan: u16,
        dw_flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct HardwareInput {
        u_msg: u32,
        w_param_l: u16,
        w_param_h: u16,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union InputUnion {
        mi: MouseInput,
        ki: KeybdInput,
        hi: HardwareInput,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Input {
        r#type: u32,
        u: InputUnion,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct RgbQuad {
        rgb_blue: u8,
        rgb_green: u8,
        rgb_red: u8,
        rgb_reserved: u8,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct BitmapInfo {
        bmi_header: BitmapInfoHeader,
        bmi_colors: [RgbQuad; 1],
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetSystemMetrics(n_index: i32) -> i32;
        fn GetDC(hwnd: Hwnd) -> Hdc;
        fn ReleaseDC(hwnd: Hwnd, hdc: Hdc) -> i32;
        fn GetForegroundWindow() -> Hwnd;
        fn IsIconic(hwnd: Hwnd) -> i32;
        fn ShowWindow(hwnd: Hwnd, n_cmd_show: i32) -> i32;
        fn BringWindowToTop(hwnd: Hwnd) -> i32;
        fn SetForegroundWindow(hwnd: Hwnd) -> i32;
        fn GetWindowTextLengthW(hwnd: Hwnd) -> i32;
        fn GetWindowTextW(hwnd: Hwnd, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn GetWindowThreadProcessId(hwnd: Hwnd, lpdw_process_id: *mut u32) -> u32;
        fn GetWindowRect(hwnd: Hwnd, lp_rect: *mut Rect) -> i32;
        fn SendInput(c_inputs: u32, p_inputs: *const Input, cb_size: i32) -> u32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(dw_desired_access: u32, b_inherit_handle: i32, dw_process_id: u32)
        -> Handle;
        fn QueryFullProcessImageNameW(
            h_process: Handle,
            dw_flags: u32,
            lp_exe_name: *mut u16,
            lpdw_size: *mut u32,
        ) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hmodule;
        fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const u8) -> *const c_void;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn GetDeviceCaps(hdc: Hdc, index: i32) -> i32;
        fn CreateCompatibleDC(hdc: Hdc) -> Hdc;
        fn DeleteDC(hdc: Hdc) -> i32;
        fn CreateCompatibleBitmap(hdc: Hdc, cx: i32, cy: i32) -> Hbitmap;
        fn SelectObject(hdc: Hdc, h: Hgdiobj) -> Hgdiobj;
        fn DeleteObject(ho: Hgdiobj) -> i32;
        fn SetStretchBltMode(hdc: Hdc, mode: i32) -> i32;
        fn SetBrushOrgEx(hdc: Hdc, x: i32, y: i32, lppt: *mut Point) -> i32;
        fn BitBlt(
            hdc: Hdc,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            hdc_src: Hdc,
            x1: i32,
            y1: i32,
            rop: u32,
        ) -> i32;
        fn StretchBlt(
            hdc_dest: Hdc,
            x_dest: i32,
            y_dest: i32,
            w_dest: i32,
            h_dest: i32,
            hdc_src: Hdc,
            x_src: i32,
            y_src: i32,
            w_src: i32,
            h_src: i32,
            rop: u32,
        ) -> i32;
        fn GetDIBits(
            hdc: Hdc,
            hbm: Hbitmap,
            start: u32,
            c_lines: u32,
            lpv_bits: *mut c_void,
            lpbmi: *mut BitmapInfo,
            usage: u32,
        ) -> i32;
    }

    fn system_dpi_scale() -> f32 {
        // Prefer GetDpiForSystem (Windows 10 1607+) via dynamic lookup so we stay compatible with
        // all Windows SDK / runtime versions, falling back to GetDeviceCaps(LOGPIXELSX).
        let user32_wide: Vec<u16> = "user32.dll\0".encode_utf16().collect();
        let dpi = unsafe {
            let module = GetModuleHandleW(user32_wide.as_ptr());
            let from_api = if !module.is_null() {
                let proc = GetProcAddress(module, c"GetDpiForSystem".as_ptr().cast());
                if !proc.is_null() {
                    let func: unsafe extern "system" fn() -> u32 = std::mem::transmute(proc);
                    func()
                } else {
                    0
                }
            } else {
                0
            };
            if from_api >= 96 {
                from_api as f32
            } else {
                let hdc = GetDC(null_mut());
                if hdc.is_null() {
                    96.0
                } else {
                    let caps = GetDeviceCaps(hdc, LOGPIXELSX);
                    ReleaseDC(null_mut(), hdc);
                    if caps >= 96 { caps as f32 } else { 96.0 }
                }
            }
        };
        (dpi / 96.0).max(1.0)
    }

    pub(super) fn display_bounds() -> DisplayBounds {
        let (w, h) = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
        let width = if w > 0 { w as f32 } else { 1920.0 };
        let height = if h > 0 { h as f32 } else { 1080.0 };
        DisplayBounds::new(RectF::new(0.0, 0.0, width, height), system_dpi_scale())
    }

    fn virtual_desktop_bounds() -> RectF {
        let (vx, vy, vw, vh) = unsafe {
            (
                GetSystemMetrics(SM_XVIRTUALSCREEN),
                GetSystemMetrics(SM_YVIRTUALSCREEN),
                GetSystemMetrics(SM_CXVIRTUALSCREEN),
                GetSystemMetrics(SM_CYVIRTUALSCREEN),
            )
        };
        if vw > 0 && vh > 0 {
            RectF::new(vx as f32, vy as f32, vw as f32, vh as f32)
        } else {
            display_bounds().bounds
        }
    }

    pub(super) fn foreground_window_rect() -> Option<RectF> {
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_null() {
                return None;
            }
            let mut rect = Rect::default();
            if GetWindowRect(hwnd, &mut rect) == 0 {
                return None;
            }
            let w = (rect.right - rect.left) as f32;
            let h = (rect.bottom - rect.top) as f32;
            (w > 0.0 && h > 0.0).then_some(RectF::new(rect.left as f32, rect.top as f32, w, h))
        }
    }

    pub(super) fn ensure_frontmost_window_focused() -> bool {
        const SW_RESTORE: i32 = 9;
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_null() {
                return false;
            }
            if IsIconic(hwnd) != 0 {
                ShowWindow(hwnd, SW_RESTORE);
            }
            BringWindowToTop(hwnd);
            SetForegroundWindow(hwnd);
            true
        }
    }

    pub(super) fn focused_window_title() -> String {
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_null() {
                return String::new();
            }
            let raw_len = GetWindowTextLengthW(hwnd);
            let capacity = (raw_len.max(0) as usize).saturating_add(1).min(4096);
            if capacity <= 1 {
                return String::new();
            }
            let mut buf = vec![0u16; capacity];
            let written = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            if written <= 0 {
                return String::new();
            }
            String::from_utf16_lossy(&buf[..written as usize])
        }
    }

    pub(super) fn frontmost_app() -> AppInfo {
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_null() {
                return AppInfo {
                    name: "Unknown".to_string(),
                    bundle_id: None,
                    pid: None,
                };
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid);
            if pid == 0 {
                return AppInfo {
                    name: "Unknown".to_string(),
                    bundle_id: None,
                    pid: None,
                };
            }
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            let name = if !handle.is_null() {
                let mut buf = vec![0u16; 1024];
                let mut len = buf.len() as u32;
                let ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len);
                CloseHandle(handle);
                if ok != 0 && len > 0 {
                    let full_path = String::from_utf16_lossy(&buf[..len as usize]);
                    extract_windows_process_name(&full_path)
                } else {
                    "Unknown".to_string()
                }
            } else {
                "Unknown".to_string()
            };
            AppInfo {
                name,
                bundle_id: None,
                pid: Some(pid),
            }
        }
    }

    fn mouse_input(dx: i32, dy: i32, mouse_data: u32, dw_flags: u32) -> Input {
        Input {
            r#type: INPUT_MOUSE,
            u: InputUnion {
                mi: MouseInput {
                    dx,
                    dy,
                    mouse_data,
                    dw_flags,
                    time: 0,
                    dw_extra_info: 0,
                },
            },
        }
    }

    fn keybd_input(w_vk: u16, w_scan: u16, dw_flags: u32) -> Input {
        Input {
            r#type: INPUT_KEYBOARD,
            u: InputUnion {
                ki: KeybdInput {
                    w_vk,
                    w_scan,
                    dw_flags,
                    time: 0,
                    dw_extra_info: 0,
                },
            },
        }
    }

    fn send_inputs(inputs: &[Input]) -> PlatformResult<()> {
        if inputs.is_empty() {
            return Ok(());
        }
        let sent = unsafe {
            SendInput(
                inputs.len() as u32,
                inputs.as_ptr(),
                size_of::<Input>() as i32,
            )
        };
        if sent as usize != inputs.len() {
            return Err(PlatformError::Backend(format!(
                "Win32 SendInput sent {sent}/{} events: {}",
                inputs.len(),
                std::io::Error::last_os_error()
            )));
        }
        Ok(())
    }

    fn button_flags(button: MouseButton) -> (u32, u32) {
        match button {
            MouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
            MouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
            MouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
        }
    }

    pub(super) fn move_mouse(x: f32, y: f32) -> PlatformResult<()> {
        let (nx, ny) = normalize_virtual_desktop_coords(x, y, virtual_desktop_bounds());
        let events = [mouse_input(
            nx,
            ny,
            0,
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        )];
        send_inputs(&events)
    }

    pub(super) fn click(x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        let (nx, ny) = normalize_virtual_desktop_coords(x, y, virtual_desktop_bounds());
        let (down_flag, up_flag) = button_flags(button);
        let events = [
            mouse_input(
                nx,
                ny,
                0,
                MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            ),
            mouse_input(
                nx,
                ny,
                0,
                down_flag | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            ),
            mouse_input(
                nx,
                ny,
                0,
                up_flag | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            ),
        ];
        send_inputs(&events)
    }

    pub(super) fn drag(
        from_x: f32,
        from_y: f32,
        to_x: f32,
        to_y: f32,
        duration_ms: u64,
    ) -> PlatformResult<()> {
        let bounds = virtual_desktop_bounds();
        let (fnx, fny) = normalize_virtual_desktop_coords(from_x, from_y, bounds);
        let (tnx, tny) = normalize_virtual_desktop_coords(to_x, to_y, bounds);
        let duration = if duration_ms == 0 {
            180
        } else {
            duration_ms.min(10_000)
        };
        let steps = ((duration / 12) as usize).clamp(4, 60);
        let move_flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
        send_inputs(&[
            mouse_input(fnx, fny, 0, move_flags),
            mouse_input(
                fnx,
                fny,
                0,
                MOUSEEVENTF_LEFTDOWN | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            ),
        ])?;
        let step_delay = std::time::Duration::from_millis((duration / steps as u64).max(1));
        for step in 1..=steps {
            let progress = step as f64 / steps as f64;
            let nx = (f64::from(fnx) + (f64::from(tnx) - f64::from(fnx)) * progress).round() as i32;
            let ny = (f64::from(fny) + (f64::from(tny) - f64::from(fny)) * progress).round() as i32;
            send_inputs(&[mouse_input(nx, ny, 0, move_flags)])?;
            if step < steps {
                std::thread::sleep(step_delay);
            }
        }
        send_inputs(&[mouse_input(
            tnx,
            tny,
            0,
            MOUSEEVENTF_LEFTUP | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        )])
    }

    pub(super) fn double_click(x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        click(x, y, button)?;
        std::thread::sleep(DOUBLE_CLICK_GAP);
        let (nx, ny) = normalize_virtual_desktop_coords(x, y, virtual_desktop_bounds());
        let (down_flag, up_flag) = button_flags(button);
        let events = [
            mouse_input(
                nx,
                ny,
                0,
                down_flag | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            ),
            mouse_input(
                nx,
                ny,
                0,
                up_flag | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            ),
        ];
        send_inputs(&events)
    }

    pub(super) fn scroll(x: f32, y: f32, delta_x: i32, delta_y: i32) -> PlatformResult<()> {
        let (nx, ny) = normalize_virtual_desktop_coords(x, y, virtual_desktop_bounds());
        let mut events = Vec::with_capacity(3);
        events.push(mouse_input(
            nx,
            ny,
            0,
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        ));
        if delta_y != 0 {
            let wheel_delta = delta_y.saturating_mul(120) as u32;
            events.push(mouse_input(0, 0, wheel_delta, MOUSEEVENTF_WHEEL));
        }
        if delta_x != 0 {
            let hwheel_delta = delta_x.saturating_mul(120) as u32;
            events.push(mouse_input(0, 0, hwheel_delta, MOUSEEVENTF_HWHEEL));
        }
        send_inputs(&events)
    }

    pub(super) fn type_text(text: &str) -> PlatformResult<()> {
        for chunk in chunk_utf16_for_send_input(text, MAX_WIN32_UNICODE_CHUNK_UNITS) {
            let mut events = Vec::with_capacity(chunk.len() * 2);
            for unit in chunk {
                if unit == b'\n' as u16 {
                    events.push(keybd_input(VK_RETURN, 0, 0));
                    events.push(keybd_input(VK_RETURN, 0, KEYEVENTF_KEYUP));
                } else {
                    events.push(keybd_input(0, unit, KEYEVENTF_UNICODE));
                    events.push(keybd_input(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP));
                }
            }
            send_inputs(&events)?;
        }
        Ok(())
    }

    pub(super) fn press_vk_chord(chord: &Win32KeyChord) -> PlatformResult<()> {
        let mut events = Vec::with_capacity(chord.modifiers.len() * 2 + 2);
        for &vk in &chord.modifiers {
            events.push(keybd_input(vk, 0, 0));
        }
        let key_flags = if chord.extended {
            KEYEVENTF_EXTENDEDKEY
        } else {
            0
        };
        events.push(keybd_input(chord.key_vk, 0, key_flags));
        events.push(keybd_input(chord.key_vk, 0, key_flags | KEYEVENTF_KEYUP));
        for &vk in chord.modifiers.iter().rev() {
            events.push(keybd_input(vk, 0, KEYEVENTF_KEYUP));
        }
        send_inputs(&events)
    }

    pub(super) fn capture_gdi_region(
        display: &DisplayBounds,
        crop_rect: Option<RectF>,
        max_width: u32,
    ) -> PlatformResult<PngFrame> {
        let logical_rect = crop_rect.unwrap_or(display.bounds);
        let src_x = logical_rect.x.round() as i32;
        let src_y = logical_rect.y.round() as i32;
        let src_w = (logical_rect.width.round() as i32).max(1);
        let src_h = (logical_rect.height.round() as i32).max(1);
        let (dst_w, dst_h) = compute_capture_target_size(src_w as u32, src_h as u32, max_width);

        let bgra = unsafe {
            let screen_dc = GetDC(null_mut());
            if screen_dc.is_null() {
                return Err(PlatformError::Backend("Win32 GetDC(NULL) failed".into()));
            }
            let mem_dc = CreateCompatibleDC(screen_dc);
            if mem_dc.is_null() {
                ReleaseDC(null_mut(), screen_dc);
                return Err(PlatformError::Backend(
                    "Win32 CreateCompatibleDC failed".into(),
                ));
            }
            let bitmap = CreateCompatibleBitmap(screen_dc, dst_w as i32, dst_h as i32);
            if bitmap.is_null() {
                DeleteDC(mem_dc);
                ReleaseDC(null_mut(), screen_dc);
                return Err(PlatformError::Backend(
                    "Win32 CreateCompatibleBitmap failed".into(),
                ));
            }

            let prev_obj = SelectObject(mem_dc, bitmap);
            if prev_obj.is_null() {
                DeleteObject(bitmap);
                DeleteDC(mem_dc);
                ReleaseDC(null_mut(), screen_dc);
                return Err(PlatformError::Backend("Win32 SelectObject failed".into()));
            }

            let blt_ok = if dst_w == src_w as u32 && dst_h == src_h as u32 {
                BitBlt(
                    mem_dc,
                    0,
                    0,
                    dst_w as i32,
                    dst_h as i32,
                    screen_dc,
                    src_x,
                    src_y,
                    SRCCOPY | CAPTUREBLT,
                )
            } else {
                SetStretchBltMode(mem_dc, HALFTONE);
                let mut prev_pt = Point::default();
                SetBrushOrgEx(mem_dc, 0, 0, &mut prev_pt);
                StretchBlt(
                    mem_dc,
                    0,
                    0,
                    dst_w as i32,
                    dst_h as i32,
                    screen_dc,
                    src_x,
                    src_y,
                    src_w,
                    src_h,
                    SRCCOPY | CAPTUREBLT,
                )
            };

            // Win32 GetDIBits requires that `bitmap` NOT be selected into any DC during the call.
            SelectObject(mem_dc, prev_obj);

            let mut bmi = BitmapInfo {
                bmi_header: BitmapInfoHeader {
                    bi_size: size_of::<BitmapInfoHeader>() as u32,
                    bi_width: dst_w as i32,
                    bi_height: -(dst_h as i32), // top-down DIB
                    bi_planes: 1,
                    bi_bit_count: 32,
                    bi_compression: BI_RGB,
                    ..BitmapInfoHeader::default()
                },
                bmi_colors: [RgbQuad::default(); 1],
            };

            let Some(pixel_bytes) = (dst_w as usize)
                .checked_mul(dst_h as usize)
                .and_then(|n| n.checked_mul(4))
            else {
                DeleteObject(bitmap);
                DeleteDC(mem_dc);
                ReleaseDC(null_mut(), screen_dc);
                return Err(PlatformError::Backend(
                    "Win32 GDI pixel buffer size overflow".into(),
                ));
            };

            let mut pixels = vec![0u8; pixel_bytes];
            let scanlines = if blt_ok != 0 {
                GetDIBits(
                    mem_dc,
                    bitmap,
                    0,
                    dst_h,
                    pixels.as_mut_ptr().cast(),
                    &mut bmi,
                    DIB_RGB_COLORS,
                )
            } else {
                0
            };

            DeleteObject(bitmap);
            DeleteDC(mem_dc);
            ReleaseDC(null_mut(), screen_dc);

            if blt_ok == 0 || scanlines == 0 {
                return Err(PlatformError::Backend(format!(
                    "Win32 GDI BitBlt/GetDIBits failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            pixels
        };

        super::update_windows_luma_thumb_from_bgra(&bgra, dst_w as usize, dst_h as usize);
        let png_bytes = encode_bgra_to_png(dst_w, dst_h, &bgra)?;
        let scale_factor =
            compute_rect_scale_factor(logical_rect, dst_w, dst_h, display.scale_factor);
        Ok(PngFrame::new(dst_w, dst_h, scale_factor, png_bytes)
            .with_origin(logical_rect.x, logical_rect.y))
    }

    #[allow(dead_code)]
    const _ASSERT_INPUT_ABI: () = {
        #[cfg(target_pointer_width = "64")]
        assert!(size_of::<Input>() == 40);
        #[cfg(target_pointer_width = "32")]
        assert!(size_of::<Input>() == 28);
        let _ = null::<c_void>;
    };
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

    use super::{
        DWMWA_CAPTION_COLOR, DWMWA_TEXT_COLOR, DWMWA_USE_IMMERSIVE_DARK_MODE, WS_EX_LAYERED,
        hud_window_styles, win32_dwm_titlebar_attributes,
    };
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

    #[link(name = "dwmapi")]
    unsafe extern "system" {
        fn DwmSetWindowAttribute(
            hwnd: Hwnd,
            dw_attribute: u32,
            pv_attribute: *const c_void,
            cb_attribute: u32,
        ) -> i32;
    }

    struct TitleMatchQuery<'a> {
        expected: &'a str,
        matches: Vec<Hwnd>,
    }

    unsafe extern "system" fn collect_windows_by_title(window: Hwnd, data: isize) -> i32 {
        unsafe {
            let query = &mut *(data as *mut TitleMatchQuery<'_>);
            let mut process_id = 0;
            GetWindowThreadProcessId(window, &mut process_id);
            if process_id == std::process::id() {
                let mut title = [0u16; 256];
                let len = GetWindowTextW(window, title.as_mut_ptr(), title.len() as i32);
                if len > 0 && String::from_utf16_lossy(&title[..len as usize]) == query.expected {
                    query.matches.push(window);
                }
            }
        }
        1
    }

    pub(super) fn apply_titlebar_theme(
        title: &str,
        is_dark: bool,
        bg_rgb: u32,
    ) -> PlatformResult<bool> {
        let mut query = TitleMatchQuery {
            expected: title,
            matches: Vec::new(),
        };
        unsafe {
            EnumWindows(
                collect_windows_by_title,
                (&mut query as *mut TitleMatchQuery<'_>) as isize,
            );
        }
        if query.matches.is_empty() {
            return Ok(false);
        }
        let (dark_flag, caption_color, text_color) = win32_dwm_titlebar_attributes(is_dark, bg_rgb);
        let attr_size = std::mem::size_of::<u32>() as u32;
        for hwnd in &query.matches {
            unsafe {
                let _ = DwmSetWindowAttribute(
                    *hwnd,
                    DWMWA_USE_IMMERSIVE_DARK_MODE,
                    (&dark_flag as *const u32).cast::<c_void>(),
                    attr_size,
                );
                let _ = DwmSetWindowAttribute(
                    *hwnd,
                    DWMWA_CAPTION_COLOR,
                    (&caption_color as *const u32).cast::<c_void>(),
                    attr_size,
                );
                let _ = DwmSetWindowAttribute(
                    *hwnd,
                    DWMWA_TEXT_COLOR,
                    (&text_color as *const u32).cast::<c_void>(),
                    attr_size,
                );
            }
        }
        Ok(true)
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

    #[test]
    fn send_input_virtual_desktop_coordinate_normalization() {
        let primary = RectF::new(0.0, 0.0, 1920.0, 1080.0);
        assert_eq!(normalize_virtual_desktop_coords(0.0, 0.0, primary), (0, 0));
        assert_eq!(
            normalize_virtual_desktop_coords(1919.0, 1079.0, primary),
            (65_535, 65_535)
        );
        // Out-of-bounds coordinates clamp cleanly to [0, 65535].
        assert_eq!(
            normalize_virtual_desktop_coords(-100.0, 5000.0, primary),
            (0, 65_535)
        );

        // Multi-monitor virtual desktop with a secondary display to the left of primary.
        let dual = RectF::new(-1920.0, 0.0, 3840.0, 1080.0);
        assert_eq!(normalize_virtual_desktop_coords(-1920.0, 0.0, dual), (0, 0));
        assert_eq!(
            normalize_virtual_desktop_coords(1919.0, 1079.0, dual),
            (65_535, 65_535)
        );
        let (mid_x, mid_y) = normalize_virtual_desktop_coords(0.0, 540.0, dual);
        assert!((mid_x - 32_776).abs() <= 2);
        assert!((mid_y - 32_798).abs() <= 2);

        // Degenerate bounds return (0, 0) rather than NaN/panicking.
        assert_eq!(
            normalize_virtual_desktop_coords(100.0, 200.0, RectF::new(0.0, 0.0, 0.0, 0.0)),
            (0, 0)
        );
    }

    #[test]
    fn utf16_chunking_preserves_surrogate_pairs_and_normalizes_crlf() {
        let chunks = chunk_utf16_for_send_input("hello\r\nworld", 6);
        let reconstructed: Vec<u16> = chunks.iter().flatten().copied().collect();
        assert_eq!(String::from_utf16(&reconstructed).unwrap(), "hello\nworld");
        assert!(chunks.iter().all(|c| c.len() <= 6));

        // Emoji (U+1F680 🚀) encodes to a 2-unit UTF-16 surrogate pair; chunk boundary must never
        // split the high and low surrogates.
        let emoji_text = "abc🚀def🔥";
        let emoji_chunks = chunk_utf16_for_send_input(emoji_text, 4);
        assert!(emoji_chunks.iter().all(|c| c.len() <= 4));
        for chunk in &emoji_chunks {
            assert!(
                String::from_utf16(chunk).is_ok(),
                "chunk split a UTF-16 surrogate pair: {chunk:04X?}"
            );
        }
        let joined: String = emoji_chunks
            .iter()
            .map(|c| String::from_utf16(c).unwrap())
            .collect();
        assert_eq!(joined, emoji_text);

        // Verify default Win32 chunk size splits long text cleanly.
        let long_text = "a".repeat(MAX_WIN32_UNICODE_CHUNK_UNITS * 2 + 5);
        let long_chunks = chunk_utf16_for_send_input(&long_text, MAX_WIN32_UNICODE_CHUNK_UNITS);
        assert_eq!(long_chunks.len(), 3);
        assert_eq!(long_chunks[0].len(), MAX_WIN32_UNICODE_CHUNK_UNITS);
        assert_eq!(long_chunks[1].len(), MAX_WIN32_UNICODE_CHUNK_UNITS);
        assert_eq!(long_chunks[2].len(), 5);
    }

    #[test]
    fn win32_vk_chord_resolution_handles_modifiers_extended_and_oem_keys() {
        let ctrl_shift_k =
            resolve_win32_vk_chord(&parse_key_chord("Ctrl+Shift+K").unwrap()).unwrap();
        assert_eq!(ctrl_shift_k.modifiers, vec![VK_CONTROL, VK_SHIFT]);
        assert_eq!(ctrl_shift_k.key_vk, b'K' as u16);
        assert!(!ctrl_shift_k.extended);

        let win_r = resolve_win32_vk_chord(&parse_key_chord("Win+R").unwrap()).unwrap();
        assert_eq!(win_r.modifiers, vec![VK_LWIN]);
        assert_eq!(win_r.key_vk, b'R' as u16);

        let alt_f4 = resolve_win32_vk_chord(&parse_key_chord("Alt+F4").unwrap()).unwrap();
        assert_eq!(alt_f4.modifiers, vec![VK_MENU]);
        assert_eq!(alt_f4.key_vk, VK_F1 + 3);

        let del = resolve_win32_vk_chord(&parse_key_chord("Ctrl+Alt+Delete").unwrap()).unwrap();
        assert_eq!(del.modifiers, vec![VK_CONTROL, VK_MENU]);
        assert_eq!(del.key_vk, VK_DELETE);
        assert!(del.extended);

        let shifted_oem = resolve_win32_vk_chord(&parse_key_chord("?").unwrap()).unwrap();
        assert_eq!(shifted_oem.modifiers, vec![VK_SHIFT]);
        assert_eq!(shifted_oem.key_vk, VK_OEM_2);
    }

    #[test]
    fn process_name_extraction_and_browser_detection() {
        assert_eq!(
            extract_windows_process_name(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            "chrome"
        );
        assert_eq!(
            extract_windows_process_name(r"C:\Windows\System32\NOTEPAD.EXE"),
            "NOTEPAD"
        );
        assert_eq!(extract_windows_process_name(""), "Unknown");

        assert!(is_windows_browser_process("chrome"));
        assert!(is_windows_browser_process("msedge"));
        assert!(is_windows_browser_process("Firefox"));
        assert!(!is_windows_browser_process("notepad"));
        assert!(!is_windows_browser_process("Code"));
    }

    #[test]
    fn uia_snapshot_script_and_parser_enforce_node_budget() {
        let script = build_uia_snapshot_script(8, 500, WINDOWS_AX_INNER_BUDGET_MS);
        assert!(script.contains("-lt 250"));
        assert!(script.contains("-lt 8"));
        assert!(script.contains("ElapsedMilliseconds -lt 750"));

        let mut raw = String::new();
        for idx in 0..300 {
            raw.push_str(&format!(
                "ControlType.Button\tBtn {idx}\t10\t20\t100\t30\t1\t{}\n",
                if idx == 0 { 1 } else { 0 }
            ));
        }
        let parsed = parse_uia_snapshot_lines(&raw, 500);
        assert_eq!(parsed.len(), MAX_WINDOWS_AX_NODES);
        assert_eq!(parsed[0].role, "ControlType.Button");
        assert_eq!(parsed[0].title, "Btn 0");
        assert!(parsed[0].focused);
        assert!(!parsed[1].focused);
        assert!(script.contains("HelpText"));

        // Unlabeled interactive icon buttons with valid bounds (>= 8x8) get a clean fallback
        // label, while tiny (< 8x8) unfocused unlabeled controls are filtered out.
        let unlabeled_raw = "\
ControlType.Button\t\t10\t20\t24\t24\t1\t0\n\
ControlType.Button\t\t10\t20\t4\t4\t1\t0\n\
ControlType.Hyperlink\t\t40\t20\t16\t16\t1\t0\n";
        let unlabeled_parsed = parse_uia_snapshot_lines(unlabeled_raw, 50);
        assert_eq!(unlabeled_parsed.len(), 2);
        assert_eq!(unlabeled_parsed[0].title, "button");
        assert_eq!(unlabeled_parsed[1].title, "link");
    }

    #[test]
    fn gdi_bgra_png_encoder_produces_valid_png_with_dimensions() {
        // 3x2 BGRA image
        let bgra = vec![
            0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, // row 0: R, G, B
            255, 255, 255, 255, 0, 0, 0, 255, 128, 64, 32, 255, // row 1
        ];
        let png = encode_bgra_to_png(3, 2, &bgra).unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(parse_png_dimensions(&png), Some((3, 2)));
        assert_eq!(PngFrame::new(3, 2, 1.0, png).mime_type(), "image/png");

        assert_eq!(compute_capture_target_size(1920, 1080, 1280), (1280, 720));
        assert_eq!(compute_capture_target_size(800, 600, 1280), (800, 600));
    }

    #[test]
    fn dwm_titlebar_attributes_match_scribble_light_and_dark_themes() {
        assert_eq!(DWMWA_USE_IMMERSIVE_DARK_MODE, 20);
        assert_eq!(DWMWA_CAPTION_COLOR, 35);
        assert_eq!(DWMWA_TEXT_COLOR, 36);

        // Dark ("Chalk on Slate"): paper #141413 -> 0x00131414, ink #F2F0E8 -> 0x00E8F0F2.
        assert_eq!(
            win32_dwm_titlebar_attributes(true, 0x14_14_13),
            (1, 0x0013_1414, 0x00E8_F0F2)
        );
        // Light ("Warm Paper"): paper #F7F5EF -> 0x00EFF5F7, ink #151515 -> 0x00151515.
        assert_eq!(
            win32_dwm_titlebar_attributes(false, 0xF7_F5_EF),
            (0, 0x00EF_F5F7, 0x0015_1515)
        );
        assert!(!apply_window_titlebar_theme("", true, 0x14_14_13).unwrap());
    }

    #[test]
    fn ps_single_quote_escapes_ascii_and_unicode_single_quotes() {
        let input = "a'b\u{2018}c\u{2019}d\u{201A}e\u{201B}f";
        assert_eq!(
            WindowsPlatform::ps_single_quote(input),
            "'a''b\u{2018}\u{2018}c\u{2019}\u{2019}d\u{201A}\u{201A}e\u{201B}\u{201B}f'"
        );
    }

    #[test]
    fn windows_luma_thumb_updates_from_raw_bgra_pixels() {
        let w = 192usize;
        let h = 108usize;
        let bgra = vec![240u8; w * h * 4];
        update_windows_luma_thumb_from_bgra(&bgra, w, h);
        let platform = WindowsPlatform::default();
        let thumb = platform
            .latest_luma_thumb_96x54()
            .expect("WindowsPlatform should expose cached 96x54 luma thumbnail");
        assert_eq!(thumb.len(), cue_core::cv_watch::GRID_PIXELS);
        assert!(thumb.iter().all(|&v| v >= 238));
    }
}
