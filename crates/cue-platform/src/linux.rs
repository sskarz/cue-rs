//! Linux platform backend supporting X11 and Wayland (`grim`/`scrot`, `xdotool`/`ydotool`,
//! AT-SPI2 / window queries, and `secret-tool` Freedesktop Secret Service).

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use cue_core::CuePose;

use crate::{
    ACTIVE_WINDOW_CAPTURE_MAX_WIDTH, AccessibilityProvider, AppInfo, AxSnapshot,
    DEFAULT_CAPTURE_MAX_WIDTH, DisplayBounds, HUD_WINDOW_TITLE, InputInjector, MouseButton,
    OverlayHints, OverlayPlacement, PlatformBackend, PlatformError, PlatformResult, PngFrame,
    RectF, ScreenCapture, SecretStore, SystemTray, WindowOverlay, compute_active_window_crop_rect,
    compute_capture_scale_factor, compute_overlay_placement, compute_rect_scale_factor,
    normalize_browser_url, parse_key_chord, parse_png_dimensions,
};

const LINUX_CAPTURE_JPEG_QUALITY: u8 = 65;

/// Secret Service attribute namespace for Aere Cue on Linux.
pub const SECRET_SERVICE_NAME: &str = "com.aere.cue";

static CAPTURE_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
struct LinuxState {
    pose: CuePose,
    tooltip: String,
    overlay_hints: OverlayHints,
    floating_hud_enabled: bool,
}

impl Default for LinuxState {
    fn default() -> Self {
        Self {
            pose: CuePose::Resting,
            tooltip: "Aere Cue".to_string(),
            overlay_hints: OverlayHints::default(),
            floating_hud_enabled: false,
        }
    }
}

/// Linux implementation of [`PlatformBackend`] supporting X11 and Wayland sessions.
#[derive(Debug)]
pub struct LinuxPlatform {
    secret_service: String,
    state: Mutex<LinuxState>,
}

impl Default for LinuxPlatform {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxPlatform {
    pub fn new() -> Self {
        Self {
            secret_service: SECRET_SERVICE_NAME.to_string(),
            state: Mutex::new(LinuxState::default()),
        }
    }

    pub fn is_floating_hud_enabled(&self) -> bool {
        self.state.lock().unwrap().floating_hud_enabled
    }

    pub fn is_wayland() -> bool {
        std::env::var_os("WAYLAND_DISPLAY").is_some()
            || std::env::var("XDG_SESSION_TYPE")
                .map(|s| s.eq_ignore_ascii_case("wayland"))
                .unwrap_or(false)
    }

    fn run_cmd(program: &str, args: &[&str]) -> PlatformResult<String> {
        let output = Command::new(program).args(args).output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(PlatformError::CommandFailed {
                command: program.into(),
                details: stderr,
            });
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }

    fn parse_xrandr_primary(output: &str) -> Option<RectF> {
        for line in output.lines() {
            if line.contains(" connected") && line.contains("primary") {
                for token in line.split_whitespace() {
                    if let Some((wh, xy)) = token.split_once('+')
                        && let Some((w_str, h_str)) = wh.split_once('x')
                    {
                        let mut xy_parts = xy.split('+');
                        if let (Ok(w), Ok(h), Some(x_s), Some(y_s)) = (
                            w_str.parse::<f32>(),
                            h_str.parse::<f32>(),
                            xy_parts.next(),
                            xy_parts.next(),
                        ) {
                            let x = x_s.parse::<f32>().unwrap_or(0.0);
                            let y = y_s.parse::<f32>().unwrap_or(0.0);
                            return Some(RectF::new(x, y, w, h));
                        }
                    }
                }
            }
        }
        None
    }
    /// Builds `grim` arguments for fast Wayland JPEG capture, adding `-s` when the display
    /// exceeds `max_width`.
    fn build_wayland_grim_args(
        display: &DisplayBounds,
        max_width: u32,
        quality: u8,
        path: &str,
    ) -> Vec<String> {
        let mut args = vec![
            "-t".to_string(),
            "jpeg".to_string(),
            "-q".to_string(),
            quality.to_string(),
        ];
        let backing_width = display.bounds.width * display.scale_factor.max(1.0);
        if max_width > 0 && backing_width.is_finite() && backing_width > max_width as f32 {
            let scale = (max_width as f32 / backing_width).clamp(0.1, 1.0);
            args.push("-s".to_string());
            args.push(format!("{scale:.4}"));
        }
        args.push(path.to_string());
        args
    }

    /// Builds `import` (ImageMagick) fallback arguments for X11 downscaled JPEG capture.
    fn build_x11_import_args(max_width: u32, quality: u8, path: &str) -> Vec<String> {
        vec![
            "-window".to_string(),
            "root".to_string(),
            "-resize".to_string(),
            format!("{max_width}x>"),
            "-quality".to_string(),
            quality.to_string(),
            path.to_string(),
        ]
    }

    /// Builds `import` (ImageMagick) arguments for an X11 active-window cropped JPEG capture.
    fn build_x11_crop_import_args(
        crop: RectF,
        max_width: u32,
        quality: u8,
        path: &str,
    ) -> Vec<String> {
        let w = (crop.width.round() as i32).max(1);
        let h = (crop.height.round() as i32).max(1);
        let x = crop.x.round() as i32;
        let y = crop.y.round() as i32;
        let x_sign = if x >= 0 { "+" } else { "" };
        let y_sign = if y >= 0 { "+" } else { "" };
        vec![
            "-window".to_string(),
            "root".to_string(),
            "-crop".to_string(),
            format!("{w}x{h}{x_sign}{x}{y_sign}{y}"),
            "+repage".to_string(),
            "-resize".to_string(),
            format!("{max_width}x>"),
            "-quality".to_string(),
            quality.to_string(),
            path.to_string(),
        ]
    }

    /// Parses `xdotool getactivewindow getwindowgeometry` output into a logical [`RectF`].
    fn parse_xdotool_window_geometry(output: &str) -> Option<RectF> {
        let mut pos: Option<(f32, f32)> = None;
        let mut size: Option<(f32, f32)> = None;
        for line in output.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("Position:") {
                let coords = rest.split_whitespace().next()?;
                let (x_str, y_str) = coords.split_once(',')?;
                let x = x_str.trim().parse::<f32>().ok()?;
                let y = y_str.trim().parse::<f32>().ok()?;
                pos = Some((x, y));
            } else if let Some(rest) = trimmed.strip_prefix("Geometry:") {
                let dims = rest.split_whitespace().next()?;
                let (w_str, h_str) = dims.split_once('x')?;
                let w = w_str.trim().parse::<f32>().ok()?;
                let h = h_str.trim().parse::<f32>().ok()?;
                size = Some((w, h));
            }
        }
        let ((x, y), (w, h)) = (pos?, size?);
        (x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0)
            .then_some(RectF::new(x, y, w, h))
    }
}

impl ScreenCapture for LinuxPlatform {
    fn capture_primary_png(&self) -> PlatformResult<PngFrame> {
        let display = self.display_bounds()?;
        let seq = CAPTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_path: PathBuf =
            std::env::temp_dir().join(format!("aere-cue-capture-{}-{seq}.jpg", std::process::id()));
        let path_str = temp_path.to_string_lossy().to_string();
        let quality_str = LINUX_CAPTURE_JPEG_QUALITY.to_string();

        let capture_res = if Self::is_wayland() {
            let grim_args = Self::build_wayland_grim_args(
                &display,
                DEFAULT_CAPTURE_MAX_WIDTH,
                LINUX_CAPTURE_JPEG_QUALITY,
                &path_str,
            );
            let grim_refs: Vec<&str> = grim_args.iter().map(String::as_str).collect();
            Self::run_cmd("grim", &grim_refs)
                .or_else(|_| Self::run_cmd("grim", &["-t", "jpeg", "-q", &quality_str, &path_str]))
        } else {
            let import_args = Self::build_x11_import_args(
                DEFAULT_CAPTURE_MAX_WIDTH,
                LINUX_CAPTURE_JPEG_QUALITY,
                &path_str,
            );
            let import_refs: Vec<&str> = import_args.iter().map(String::as_str).collect();
            Self::run_cmd("scrot", &["-o", "-q", &quality_str, &path_str])
                .or_else(|_| Self::run_cmd("import", &import_refs))
        };

        if let Err(err) = capture_res {
            let _ = std::fs::remove_file(&temp_path);
            return Err(err);
        }

        let image_bytes = std::fs::read(&temp_path)?;
        let _ = std::fs::remove_file(&temp_path);

        let (width, height) = parse_png_dimensions(&image_bytes)
            .unwrap_or((display.bounds.width as u32, display.bounds.height as u32));
        let scale_factor = compute_capture_scale_factor(&display, width, height);

        Ok(PngFrame::new(width, height, scale_factor, image_bytes)
            .with_origin(display.bounds.x, display.bounds.y))
    }

    fn capture_active_window_or_primary(&self) -> PlatformResult<PngFrame> {
        if !Self::is_wayland()
            && let Ok(display) = self.display_bounds()
            && let Ok(geom_out) =
                Self::run_cmd("xdotool", &["getactivewindow", "getwindowgeometry"])
            && let Some(win_rect) = Self::parse_xdotool_window_geometry(&geom_out)
            && let Some(crop) = compute_active_window_crop_rect(&[win_rect], display.bounds)
        {
            let seq = CAPTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
            let temp_path: PathBuf = std::env::temp_dir()
                .join(format!("aere-cue-crop-{}-{seq}.jpg", std::process::id()));
            let path_str = temp_path.to_string_lossy().to_string();
            let import_args = Self::build_x11_crop_import_args(
                crop,
                ACTIVE_WINDOW_CAPTURE_MAX_WIDTH,
                LINUX_CAPTURE_JPEG_QUALITY,
                &path_str,
            );
            let import_refs: Vec<&str> = import_args.iter().map(String::as_str).collect();
            if Self::run_cmd("import", &import_refs).is_ok()
                && let Ok(image_bytes) = std::fs::read(&temp_path)
            {
                let _ = std::fs::remove_file(&temp_path);
                if !image_bytes.is_empty() {
                    let (width, height) = parse_png_dimensions(&image_bytes).unwrap_or((
                        crop.width.round().max(1.0) as u32,
                        crop.height.round().max(1.0) as u32,
                    ));
                    let scale_factor =
                        compute_rect_scale_factor(crop, width, height, display.scale_factor);
                    return Ok(PngFrame::new(width, height, scale_factor, image_bytes)
                        .with_origin(crop.x, crop.y));
                }
            }
            let _ = std::fs::remove_file(&temp_path);
        }

        self.capture_primary_png()
    }

    fn display_bounds(&self) -> PlatformResult<DisplayBounds> {
        if let Ok(out) = Self::run_cmd("xrandr", &["--current"])
            && let Some(rect) = Self::parse_xrandr_primary(&out)
        {
            return Ok(DisplayBounds::new(rect, 1.0));
        }
        Ok(DisplayBounds::new(
            RectF::new(0.0, 0.0, 1920.0, 1080.0),
            1.0,
        ))
    }
}

impl AccessibilityProvider for LinuxPlatform {
    fn frontmost_app(&self) -> PlatformResult<AppInfo> {
        if !Self::is_wayland() {
            let wid = Self::run_cmd("xdotool", &["getactivewindow"])?;
            let pid = Self::run_cmd("xdotool", &["getwindowpid", &wid])
                .ok()
                .and_then(|s| s.parse::<u32>().ok());
            let name = Self::run_cmd("xdotool", &["getwindowclassname", &wid])
                .unwrap_or_else(|_| "Unknown".to_string());
            return Ok(AppInfo {
                name,
                bundle_id: None,
                pid,
            });
        }
        Ok(AppInfo {
            name: "WaylandSession".to_string(),
            bundle_id: None,
            pid: None,
        })
    }

    fn focused_window_title(&self) -> PlatformResult<String> {
        if !Self::is_wayland() {
            return Self::run_cmd("xdotool", &["getactivewindow", "getwindowname"]);
        }
        Ok(String::new())
    }

    fn focused_browser_url(&self) -> PlatformResult<Option<String>> {
        // Best effort: no AT-SPI client yet, so only a URL the browser puts in its window title
        // is reported. Domains are never guessed from page titles.
        let app = self.frontmost_app()?;
        let title = self.focused_window_title()?;
        Ok(browser_url_from_title(&app.name, &title))
    }

    fn snapshot_tree(&self, _max_depth: usize) -> PlatformResult<AxSnapshot> {
        let app = self.frontmost_app()?;
        let window_title = self.focused_window_title().unwrap_or_default();
        let browser_url = self.focused_browser_url().ok().flatten();
        Ok(AxSnapshot {
            app,
            window_title,
            browser_url,
            nodes: Vec::new(),
        })
    }

    fn has_accessibility_permission(&self) -> bool {
        std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some()
    }
}

impl InputInjector for LinuxPlatform {
    fn click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        let xi = (x.round() as i32).to_string();
        let yi = (y.round() as i32).to_string();
        if Self::is_wayland() {
            let btn_code = match button {
                MouseButton::Left => "0xC0",
                MouseButton::Right => "0xC1",
                MouseButton::Middle => "0xC2",
            };
            Self::run_cmd(
                "ydotool",
                &["mousemove", "--absolute", "-x", &xi, "-y", &yi],
            )?;
            Self::run_cmd("ydotool", &["click", btn_code])?;
        } else {
            let btn_num = match button {
                MouseButton::Left => "1",
                MouseButton::Middle => "2",
                MouseButton::Right => "3",
            };
            Self::run_cmd("xdotool", &["mousemove", &xi, &yi, "click", btn_num])?;
        }
        Ok(())
    }

    fn double_click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        if Self::is_wayland() {
            self.click(x, y, button)?;
            self.click(x, y, button)
        } else {
            let xi = (x.round() as i32).to_string();
            let yi = (y.round() as i32).to_string();
            let btn_num = match button {
                MouseButton::Left => "1",
                MouseButton::Middle => "2",
                MouseButton::Right => "3",
            };
            Self::run_cmd(
                "xdotool",
                &["mousemove", &xi, &yi, "click", "--repeat", "2", btn_num],
            )?;
            Ok(())
        }
    }

    fn move_mouse(&self, x: f32, y: f32) -> PlatformResult<()> {
        let xi = (x.round() as i32).to_string();
        let yi = (y.round() as i32).to_string();
        if Self::is_wayland() {
            Self::run_cmd(
                "ydotool",
                &["mousemove", "--absolute", "-x", &xi, "-y", &yi],
            )?;
        } else {
            Self::run_cmd("xdotool", &["mousemove", &xi, &yi])?;
        }
        Ok(())
    }

    fn type_text(&self, text: &str) -> PlatformResult<()> {
        if Self::is_wayland() {
            Self::run_cmd("ydotool", &["type", text])?;
        } else {
            Self::run_cmd("xdotool", &["type", "--clearmodifiers", "--", text])?;
        }
        Ok(())
    }

    fn press_keys(&self, chord: &str) -> PlatformResult<()> {
        let parsed = parse_key_chord(chord)?;
        let xdo = parsed.to_xdotool_chord();
        if Self::is_wayland() {
            Self::run_cmd("ydotool", &["key", &xdo])?;
        } else {
            Self::run_cmd("xdotool", &["key", "--clearmodifiers", &xdo])?;
        }
        Ok(())
    }

    fn scroll(&self, x: f32, y: f32, _delta_x: i32, delta_y: i32) -> PlatformResult<()> {
        self.move_mouse(x, y)?;
        if delta_y == 0 {
            return Ok(());
        }
        let steps = delta_y.unsigned_abs().to_string();
        if Self::is_wayland() {
            let dy = delta_y.to_string();
            Self::run_cmd("ydotool", &["mousemove", "-w", "--", "0", &dy])?;
        } else {
            let btn = if delta_y > 0 { "4" } else { "5" };
            Self::run_cmd("xdotool", &["click", "--repeat", &steps, btn])?;
        }
        Ok(())
    }
}

impl SecretStore for LinuxPlatform {
    fn get_secret(&self, key: &str) -> PlatformResult<Option<String>> {
        if key.trim().is_empty() {
            return Err(PlatformError::InvalidInput(
                "secret key cannot be empty".into(),
            ));
        }
        let output = Command::new("secret-tool")
            .args(["lookup", "service", &self.secret_service, "key", key])
            .output()?;
        if output.status.success() {
            let val = String::from_utf8_lossy(&output.stdout)
                .trim_end_matches(['\r', '\n'])
                .to_string();
            if val.is_empty() {
                Ok(None)
            } else {
                Ok(Some(val))
            }
        } else {
            Ok(None)
        }
    }

    fn set_secret(&self, key: &str, value: &str) -> PlatformResult<()> {
        if key.trim().is_empty() {
            return Err(PlatformError::InvalidInput(
                "secret key cannot be empty".into(),
            ));
        }
        let label = format!("Aere Cue ({key})");
        let mut child = Command::new("secret-tool")
            .args([
                "store",
                "--label",
                &label,
                "service",
                &self.secret_service,
                "key",
                key,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(value.as_bytes())?;
        }
        let output = child.wait_with_output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(PlatformError::CommandFailed {
                command: "secret-tool store".into(),
                details: stderr,
            });
        }
        Ok(())
    }

    fn delete_secret(&self, key: &str) -> PlatformResult<()> {
        if key.trim().is_empty() {
            return Err(PlatformError::InvalidInput(
                "secret key cannot be empty".into(),
            ));
        }
        let _ = Command::new("secret-tool")
            .args(["clear", "service", &self.secret_service, "key", key])
            .output()?;
        Ok(())
    }
}

impl SystemTray for LinuxPlatform {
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

impl WindowOverlay for LinuxPlatform {
    fn apply_hints(&self, hints: OverlayHints) -> PlatformResult<()> {
        let floating = {
            let mut state = self.state.lock().unwrap();
            state.overlay_hints = hints;
            state.floating_hud_enabled
        };
        if floating {
            apply_hud_state(true, &hints, false)?;
        }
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
        apply_hud_state(enabled, &hints, hints.notch_attached)
    }
}

impl PlatformBackend for LinuxPlatform {
    fn os_name(&self) -> &'static str {
        "linux"
    }
}

/// Restyles and re-centers the HUD window; see [`crate::apply_to_front_app_windows`].
pub fn apply_to_front_app_windows(enabled: bool) -> PlatformResult<()> {
    let hints = OverlayHints {
        always_on_top: enabled,
        non_activating: enabled,
        notch_attached: enabled,
        ..OverlayHints::default()
    };
    apply_hud_state(enabled, &hints, enabled)
}

/// Sets EWMH `_NET_WM_STATE_ABOVE` / `_NET_WM_STATE_SKIP_TASKBAR` on the HUD through `wmctrl`.
///
/// Without an X server (pure Wayland) this is a no-op: compositors do not let clients do this.
fn apply_hud_state(enabled: bool, hints: &OverlayHints, place: bool) -> PlatformResult<()> {
    // Unit tests must never restyle windows on the developer's desktop.
    if cfg!(test) || std::env::var_os("DISPLAY").is_none() {
        return Ok(());
    }
    let windows = LinuxPlatform::run_cmd("wmctrl", &["-l", "-G"]).map_err(|err| {
        PlatformError::Backend(format!(
            "The floating HUD needs `wmctrl` on an X11 window manager: {err}"
        ))
    })?;
    let Some(window) = find_wmctrl_window(&windows, HUD_WINDOW_TITLE) else {
        return Ok(());
    };
    let above = if enabled && hints.always_on_top {
        "add,above"
    } else {
        "remove,above"
    };
    let skip = if enabled {
        "add,skip_taskbar"
    } else {
        "remove,skip_taskbar"
    };
    for change in [above, skip] {
        LinuxPlatform::run_cmd("wmctrl", &["-i", "-r", &window.id, "-b", change])?;
    }
    if enabled && place {
        let display = LinuxPlatform::new().display_bounds()?;
        let frame = compute_overlay_placement(&display, window.width, window.height, hints).frame;
        let geometry = format!("0,{},{},-1,-1", frame.x.round(), frame.y.round());
        LinuxPlatform::run_cmd("wmctrl", &["-i", "-r", &window.id, "-e", &geometry])?;
    }
    Ok(())
}

#[derive(Debug, PartialEq)]
struct WmctrlWindow {
    id: String,
    width: f32,
    height: f32,
}

/// Finds a window by exact title in `wmctrl -l -G` output: `id desktop x y w h host title`.
fn find_wmctrl_window(listing: &str, title: &str) -> Option<WmctrlWindow> {
    listing.lines().find_map(|line| {
        let mut rest = line.trim_start();
        let mut fields = [""; 7];
        for field in &mut fields {
            let (value, tail) = rest.split_once(char::is_whitespace)?;
            *field = value;
            rest = tail.trim_start();
        }
        (rest == title).then(|| {
            Some(WmctrlWindow {
                id: fields[0].to_string(),
                width: fields[4].parse().ok()?,
                height: fields[5].parse().ok()?,
            })
        })?
    })
}

/// Returns a full URL appearing in a browser's window title.
fn browser_url_from_title(app_class: &str, title: &str) -> Option<String> {
    let class = app_class.to_ascii_lowercase();
    let is_browser = [
        "firefox",
        "chrome",
        "chromium",
        "brave",
        "vivaldi",
        "opera",
        "edge",
        "epiphany",
        "zen",
        "librewolf",
        "falkon",
    ]
    .iter()
    .any(|name| class.contains(name));
    if !is_browser {
        return None;
    }
    title.split_whitespace().find_map(normalize_browser_url)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_hud_window_by_exact_title() {
        let listing = "0x01 0 0 0 800 600 host Aere Cue HUD notes\n\
                       0x02 -1 10 20 420   88 host Aere Cue HUD";
        assert_eq!(
            find_wmctrl_window(listing, "Aere Cue HUD"),
            Some(WmctrlWindow {
                id: "0x02".into(),
                width: 420.0,
                height: 88.0
            })
        );
        assert_eq!(find_wmctrl_window(listing, "Cue Settings"), None);
    }

    #[test]
    fn url_comes_only_from_browser_titles_with_a_full_url() {
        assert_eq!(
            browser_url_from_title("Firefox", "https://example.com/cart — Mozilla Firefox"),
            Some("https://example.com/cart".into())
        );
        assert_eq!(
            browser_url_from_title("firefox", "example.com checkout"),
            None
        );
        assert_eq!(browser_url_from_title("gedit", "https://example.com"), None);
    }

    #[test]
    fn linux_capture_args_use_jpeg_quality_65_and_downscale_wide_displays() {
        let fhd = DisplayBounds::new(RectF::new(0.0, 0.0, 1920.0, 1080.0), 1.0);
        let grim_wide = LinuxPlatform::build_wayland_grim_args(
            &fhd,
            DEFAULT_CAPTURE_MAX_WIDTH,
            LINUX_CAPTURE_JPEG_QUALITY,
            "/tmp/cap.jpg",
        );
        assert_eq!(
            grim_wide,
            vec!["-t", "jpeg", "-q", "65", "-s", "0.6667", "/tmp/cap.jpg"]
        );

        let small = DisplayBounds::new(RectF::new(0.0, 0.0, 1280.0, 720.0), 1.0);
        let grim_small = LinuxPlatform::build_wayland_grim_args(
            &small,
            DEFAULT_CAPTURE_MAX_WIDTH,
            LINUX_CAPTURE_JPEG_QUALITY,
            "/tmp/cap.jpg",
        );
        assert_eq!(grim_small, vec!["-t", "jpeg", "-q", "65", "/tmp/cap.jpg"]);

        let import_args = LinuxPlatform::build_x11_import_args(
            DEFAULT_CAPTURE_MAX_WIDTH,
            LINUX_CAPTURE_JPEG_QUALITY,
            "/tmp/cap.jpg",
        );
        assert_eq!(
            import_args,
            vec![
                "-window",
                "root",
                "-resize",
                "1280x>",
                "-quality",
                "65",
                "/tmp/cap.jpg"
            ]
        );

        let crop_args = LinuxPlatform::build_x11_crop_import_args(
            RectF::new(120.0, 80.0, 960.0, 640.0),
            ACTIVE_WINDOW_CAPTURE_MAX_WIDTH,
            LINUX_CAPTURE_JPEG_QUALITY,
            "/tmp/crop.jpg",
        );
        assert_eq!(
            crop_args,
            vec![
                "-window",
                "root",
                "-crop",
                "960x640+120+80",
                "+repage",
                "-resize",
                "1024x>",
                "-quality",
                "65",
                "/tmp/crop.jpg"
            ]
        );

        let xdo = "Window 41943047\n  Position: 120,80 (screen: 0)\n  Geometry: 960x640\n";
        assert_eq!(
            LinuxPlatform::parse_xdotool_window_geometry(xdo),
            Some(RectF::new(120.0, 80.0, 960.0, 640.0))
        );
        assert_eq!(
            LinuxPlatform::parse_xdotool_window_geometry("Window 1\n  Position: bad\n"),
            None
        );
    }
}
