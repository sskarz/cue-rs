//! Linux platform backend supporting X11 and Wayland (`grim`/`scrot`, `xdotool`/`xprop`/`ydotool`,
//! bounded window inspection, and `secret-tool` Freedesktop Secret Service).

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cue_core::CuePose;

use crate::{
    ACTIVE_WINDOW_CAPTURE_MAX_WIDTH, AccessibilityProvider, AppInfo, AxNode, AxSnapshot,
    AxSnapshotCache, DEFAULT_CAPTURE_MAX_WIDTH, DisplayBounds, HUD_WINDOW_TITLE, InputInjector,
    MouseButton, OverlayHints, OverlayPlacement, PlatformBackend, PlatformError, PlatformResult,
    PngFrame, RectF, ScreenCapture, SecretStore, SystemTray, WindowOverlay,
    compute_active_window_crop_rect, compute_capture_scale_factor, compute_overlay_placement,
    compute_rect_scale_factor, normalize_browser_url, parse_key_chord, parse_png_dimensions,
};

const LINUX_CAPTURE_JPEG_QUALITY: u8 = 65;

/// Secret Service attribute namespace for Aere Cue on Linux.
pub const SECRET_SERVICE_NAME: &str = "com.aere.cue";

/// Brief TTL for cached display bounds so consecutive capture/placement calls don't re-spawn
/// `xrandr` or `wlr-randr`.
const DISPLAY_BOUNDS_CACHE_TTL: Duration = Duration::from_secs(2);

/// Hard node cap for Linux accessibility / window snapshots (matches macOS/Windows 250-node cap).
const MAX_LINUX_AX_NODES: usize = 250;

/// Wall-clock time budget for Linux `snapshot_tree` inspection.
const LINUX_INSPECT_TIME_BUDGET: Duration = Duration::from_millis(120);

/// Default subprocess timeout for lightweight Linux X11/Wayland queries (`xprop`, `xrandr`, etc.).
const LINUX_QUERY_CMD_TIMEOUT: Duration = Duration::from_millis(500);

static CAPTURE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Bounded node and wall-clock time budget for Linux inspection so hung X11/Wayland queries never
/// stall `snapshot_tree`.
#[derive(Debug, Clone)]
struct LinuxInspectBudget {
    remaining_nodes: usize,
    deadline: Instant,
}

impl LinuxInspectBudget {
    fn new(max_nodes: usize, time_budget: Duration) -> Self {
        Self {
            remaining_nodes: max_nodes.min(MAX_LINUX_AX_NODES),
            deadline: Instant::now() + time_budget,
        }
    }

    fn is_exhausted(&self) -> bool {
        self.remaining_nodes == 0 || Instant::now() >= self.deadline
    }

    fn remaining_time(&self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }

    fn consume_node(&mut self) -> bool {
        if self.remaining_nodes == 0 || Instant::now() >= self.deadline {
            return false;
        }
        self.remaining_nodes -= 1;
        true
    }
}

/// Parsed active-window metadata from a single `xprop` call on X11.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct X11WindowInfo {
    pid: Option<u32>,
    class_name: Option<String>,
    title: Option<String>,
}

#[derive(Debug)]
struct LinuxState {
    pose: CuePose,
    tooltip: String,
    overlay_hints: OverlayHints,
    floating_hud_enabled: bool,
    cached_display_bounds: Option<(Instant, DisplayBounds)>,
}

impl Default for LinuxState {
    fn default() -> Self {
        Self {
            pose: CuePose::Resting,
            tooltip: "Aere Cue".to_string(),
            overlay_hints: OverlayHints::default(),
            floating_hud_enabled: false,
            cached_display_bounds: None,
        }
    }
}

/// Linux implementation of [`PlatformBackend`] supporting X11 and Wayland sessions.
#[derive(Debug)]
pub struct LinuxPlatform {
    secret_service: String,
    state: Mutex<LinuxState>,
    ax_snapshot_cache: Mutex<AxSnapshotCache>,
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

    fn run_cmd_with_timeout(
        program: &str,
        args: &[&str],
        timeout: Duration,
    ) -> PlatformResult<String> {
        if timeout.is_zero() {
            return Err(PlatformError::CommandFailed {
                command: program.into(),
                details: "inspection time budget exhausted".into(),
            });
        }
        let mut child = Command::new(program)
            .args(args)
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
                        command: program.into(),
                        details: format!("timed out after {}ms", timeout.as_millis()),
                    });
                }
                None => std::thread::sleep(Duration::from_millis(5)),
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
                command: program.into(),
                details: String::from_utf8_lossy(&stderr).trim().to_string(),
            });
        }
        Ok(String::from_utf8_lossy(&stdout).trim().to_string())
    }

    fn parse_xrandr_primary(output: &str) -> Option<RectF> {
        let mut fallback: Option<RectF> = None;
        for line in output.lines() {
            if !line.contains(" connected") {
                continue;
            }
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
                        let rect = RectF::new(x, y, w, h);
                        if line.contains("primary") {
                            return Some(rect);
                        }
                        if fallback.is_none() {
                            fallback = Some(rect);
                        }
                    }
                }
            }
        }
        fallback
    }

    /// Parses active display bounds from `wlr-randr` output on wlroots Wayland compositors.
    fn parse_wlr_randr_primary(output: &str) -> Option<DisplayBounds> {
        let mut width: Option<f32> = None;
        let mut height: Option<f32> = None;
        let mut pos_x: f32 = 0.0;
        let mut pos_y: f32 = 0.0;
        let mut scale: f32 = 1.0;
        let mut in_output = false;

        for line in output.lines() {
            if !line.starts_with(' ') && !line.starts_with('\t') && !line.trim().is_empty() {
                if let (Some(w), Some(h)) = (width, height) {
                    return Some(DisplayBounds::new(
                        RectF::new(pos_x, pos_y, w / scale, h / scale),
                        scale,
                    ));
                }
                in_output = true;
                width = None;
                height = None;
                pos_x = 0.0;
                pos_y = 0.0;
                scale = 1.0;
                continue;
            }
            if !in_output {
                continue;
            }
            let trimmed = line.trim();
            if trimmed.contains("current")
                && let Some(res) = trimmed.split_whitespace().next()
                && let Some((w_str, h_str)) = res.split_once('x')
                && let (Ok(w), Ok(h)) = (w_str.parse::<f32>(), h_str.parse::<f32>())
            {
                width = Some(w);
                height = Some(h);
            } else if let Some(rest) = trimmed.strip_prefix("Position:")
                && let Some((x_s, y_s)) = rest.trim().split_once(',')
                && let (Ok(x), Ok(y)) = (x_s.trim().parse::<f32>(), y_s.trim().parse::<f32>())
            {
                pos_x = x;
                pos_y = y;
            } else if let Some(rest) = trimmed.strip_prefix("Scale:")
                && let Ok(s) = rest.trim().parse::<f32>()
                && s.is_finite()
                && s > 0.0
            {
                scale = s;
            }
        }
        if let (Some(w), Some(h)) = (width, height) {
            return Some(DisplayBounds::new(
                RectF::new(pos_x, pos_y, w / scale, h / scale),
                scale,
            ));
        }
        None
    }

    /// Parses `xprop -root _NET_ACTIVE_WINDOW` output into a hex window ID (e.g. `"0x2800007"`).
    fn parse_xprop_active_window_id(output: &str) -> Option<String> {
        let raw = output.rsplit('#').next()?.trim();
        let token = raw.split([',', ' ', '\t', '\r', '\n']).next()?.trim();
        if !token.starts_with("0x") && !token.starts_with("0X") {
            return None;
        }
        let parsed = u64::from_str_radix(&token[2..], 16).ok()?;
        (parsed != 0).then(|| token.to_string())
    }

    /// Parses a combined `xprop -id <wid> _NET_WM_PID WM_CLASS _NET_WM_NAME WM_NAME` response in
    /// one shot to avoid spawning 3–4 separate `xdotool` subprocesses on X11.
    fn parse_xprop_window_info(output: &str) -> X11WindowInfo {
        let mut info = X11WindowInfo::default();
        let mut legacy_title: Option<String> = None;

        for line in output.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("_NET_WM_PID")
                && let Some((_, val)) = rest.split_once('=')
                && let Ok(pid) = val.trim().parse::<u32>()
            {
                info.pid = Some(pid);
            } else if let Some(rest) = trimmed.strip_prefix("WM_CLASS")
                && let Some((_, val)) = rest.split_once('=')
            {
                let quoted = extract_xprop_quoted_strings(val);
                // X11 WM_CLASS is (instance, class); prefer the capitalized class name when present.
                info.class_name = quoted.last().or_else(|| quoted.first()).cloned();
            } else if let Some(rest) = trimmed.strip_prefix("_NET_WM_NAME")
                && let Some((_, val)) = rest.split_once('=')
                && let Some(title) = extract_xprop_quoted_strings(val).into_iter().next()
            {
                info.title = Some(title);
            } else if let Some(rest) = trimmed.strip_prefix("WM_NAME")
                && let Some((_, val)) = rest.split_once('=')
                && let Some(title) = extract_xprop_quoted_strings(val).into_iter().next()
            {
                legacy_title = Some(title);
            }
        }

        if info.title.is_none() {
            info.title = legacy_title;
        }
        info
    }

    /// Queries the active X11 window's PID, class name, and title using a fast `xprop` path with
    /// `xdotool` fallback, bounded by `timeout`.
    fn query_x11_active_window_info(timeout: Duration) -> PlatformResult<X11WindowInfo> {
        let start = Instant::now();
        if let Ok(root_out) =
            Self::run_cmd_with_timeout("xprop", &["-root", "_NET_ACTIVE_WINDOW"], timeout)
            && let Some(wid) = Self::parse_xprop_active_window_id(&root_out)
        {
            let remaining = timeout.saturating_sub(start.elapsed());
            if let Ok(prop_out) = Self::run_cmd_with_timeout(
                "xprop",
                &[
                    "-id",
                    &wid,
                    "_NET_WM_PID",
                    "WM_CLASS",
                    "_NET_WM_NAME",
                    "WM_NAME",
                ],
                remaining,
            ) {
                return Ok(Self::parse_xprop_window_info(&prop_out));
            }
        }

        // Fallback to xdotool when xprop is unavailable.
        let remaining = timeout.saturating_sub(start.elapsed());
        let wid = Self::run_cmd_with_timeout("xdotool", &["getactivewindow"], remaining)?;
        let pid = Self::run_cmd_with_timeout(
            "xdotool",
            &["getwindowpid", &wid],
            timeout.saturating_sub(start.elapsed()),
        )
        .ok()
        .and_then(|s| s.parse::<u32>().ok());
        let class_name = Self::run_cmd_with_timeout(
            "xdotool",
            &["getwindowclassname", &wid],
            timeout.saturating_sub(start.elapsed()),
        )
        .ok();
        let title = Self::run_cmd_with_timeout(
            "xdotool",
            &["getwindowname", &wid],
            timeout.saturating_sub(start.elapsed()),
        )
        .ok();
        Ok(X11WindowInfo {
            pid,
            class_name,
            title,
        })
    }

    /// Formats crisp, actionable Wayland guidance when `grim` or `ydotool` is missing or fails.
    fn format_wayland_tool_error(
        tool: &str,
        capability: &str,
        err: PlatformError,
    ) -> PlatformError {
        let hint = match tool {
            "grim" => {
                "Install `grim` for Wayland screen capture (requires a wlroots compositor exposing zwlr_screencopy_manager_v1, or switch to an X11 session)."
            }
            "ydotool" => {
                "Install `ydotool`, ensure the `ydotoold` daemon is running, and verify `/dev/uinput` permissions for Wayland input injection."
            }
            _ => "Ensure the required Wayland desktop helper is installed and running.",
        };
        PlatformError::Backend(format!(
            "Wayland {capability} failed via `{tool}`: {err}. {hint}"
        ))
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

    /// Builds a single-invocation `xdotool` command line for moving and scrolling on X11.
    fn build_x11_scroll_args(x: f32, y: f32, delta_x: i32, delta_y: i32) -> Vec<String> {
        let mut args = vec![
            "mousemove".to_string(),
            (x.round() as i32).to_string(),
            (y.round() as i32).to_string(),
        ];
        if delta_y != 0 {
            let btn = if delta_y > 0 { "4" } else { "5" };
            args.extend([
                "click".to_string(),
                "--repeat".to_string(),
                delta_y.unsigned_abs().to_string(),
                btn.to_string(),
            ]);
        }
        if delta_x != 0 {
            let btn = if delta_x < 0 { "6" } else { "7" };
            args.extend([
                "click".to_string(),
                "--repeat".to_string(),
                delta_x.unsigned_abs().to_string(),
                btn.to_string(),
            ]);
        }
        args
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

    fn cached_display_bounds(&self) -> Option<DisplayBounds> {
        let state = self.state.lock().unwrap();
        let (captured_at, bounds) = state.cached_display_bounds?;
        (captured_at.elapsed() < DISPLAY_BOUNDS_CACHE_TTL).then_some(bounds)
    }

    fn store_display_bounds(&self, bounds: DisplayBounds) {
        self.state.lock().unwrap().cached_display_bounds = Some((Instant::now(), bounds));
    }
}

fn extract_xprop_quoted_strings(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch != '"' {
            continue;
        }
        let mut item = String::new();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(escaped) = chars.next() {
                    item.push(escaped);
                }
            } else if c == '"' {
                break;
            } else {
                item.push(c);
            }
        }
        out.push(item);
    }
    out
}

struct PrivateCaptureFile {
    dir: PathBuf,
    path: PathBuf,
}

impl PrivateCaptureFile {
    fn new(prefix: &str) -> PlatformResult<Self> {
        let base = std::env::var_os("XDG_RUNTIME_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = CAPTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("aere-cue-{prefix}-{pid}-{nanos}-{seq}"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            // Non-recursive mkdir with 0700 fails atomically if a symlink/dir already exists.
            std::fs::DirBuilder::new().mode(0o700).create(&dir)?;
        }
        #[cfg(not(unix))]
        {
            std::fs::create_dir(&dir)?;
        }
        let path = dir.join("capture.jpg");
        Ok(Self { dir, path })
    }
}

impl Drop for PrivateCaptureFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_dir(&self.dir);
    }
}

impl LinuxPlatform {
    fn capture_primary_with_options(&self, max_dim: u32, quality: u8) -> PlatformResult<PngFrame> {
        let display = self.display_bounds()?;
        let temp = PrivateCaptureFile::new("capture")?;
        let path_str = temp.path.to_string_lossy().to_string();
        let clamped_quality = quality.clamp(10, 100);
        let quality_str = clamped_quality.to_string();

        let capture_res = if Self::is_wayland() {
            let grim_args =
                Self::build_wayland_grim_args(&display, max_dim, clamped_quality, &path_str);
            let grim_refs: Vec<&str> = grim_args.iter().map(String::as_str).collect();
            Self::run_cmd("grim", &grim_refs)
                .or_else(|_| Self::run_cmd("grim", &["-t", "jpeg", "-q", &quality_str, &path_str]))
                .map_err(|err| Self::format_wayland_tool_error("grim", "screen capture", err))
        } else {
            let import_args = Self::build_x11_import_args(max_dim, clamped_quality, &path_str);
            let import_refs: Vec<&str> = import_args.iter().map(String::as_str).collect();
            Self::run_cmd("scrot", &["-o", "-q", &quality_str, &path_str])
                .or_else(|_| Self::run_cmd("import", &import_refs))
        };

        capture_res?;

        let image_bytes = std::fs::read(&temp.path)?;
        drop(temp);

        let (width, height) = parse_png_dimensions(&image_bytes)
            .unwrap_or((display.bounds.width as u32, display.bounds.height as u32));
        let scale_factor = compute_capture_scale_factor(&display, width, height);

        Ok(PngFrame::new(width, height, scale_factor, image_bytes)
            .with_origin(display.bounds.x, display.bounds.y))
    }
}

/// On-device OCR stub for Linux (returns empty list until native OCR backend is wired).
pub fn ocr_all_labels(_frame: &PngFrame) -> Vec<crate::OcrLabel> {
    Vec::new()
}

impl ScreenCapture for LinuxPlatform {
    fn capture_primary_with_max_dim(&self, max_dim: u32, quality: f32) -> PlatformResult<PngFrame> {
        let quality_u8 = if quality.is_finite() {
            (quality.clamp(0.1, 1.0) * 100.0).round() as u8
        } else {
            LINUX_CAPTURE_JPEG_QUALITY
        };
        self.capture_primary_with_options(max_dim, quality_u8)
    }

    fn capture_primary_png(&self) -> PlatformResult<PngFrame> {
        self.capture_primary_with_options(DEFAULT_CAPTURE_MAX_WIDTH, LINUX_CAPTURE_JPEG_QUALITY)
    }

    fn capture_active_window_or_primary(&self) -> PlatformResult<PngFrame> {
        if !Self::is_wayland()
            && let Ok(display) = self.display_bounds()
            && let Ok(geom_out) = Self::run_cmd_with_timeout(
                "xdotool",
                &["getactivewindow", "getwindowgeometry"],
                LINUX_QUERY_CMD_TIMEOUT,
            )
            && let Some(win_rect) = Self::parse_xdotool_window_geometry(&geom_out)
            && let Some(crop) = compute_active_window_crop_rect(&[win_rect], display.bounds)
            && let Ok(temp) = PrivateCaptureFile::new("crop")
        {
            let path_str = temp.path.to_string_lossy().to_string();
            let import_args = Self::build_x11_crop_import_args(
                crop,
                ACTIVE_WINDOW_CAPTURE_MAX_WIDTH,
                LINUX_CAPTURE_JPEG_QUALITY,
                &path_str,
            );
            let import_refs: Vec<&str> = import_args.iter().map(String::as_str).collect();
            if Self::run_cmd("import", &import_refs).is_ok()
                && let Ok(image_bytes) = std::fs::read(&temp.path)
            {
                drop(temp);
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
        }

        self.capture_primary_png()
    }

    fn display_bounds(&self) -> PlatformResult<DisplayBounds> {
        if let Some(cached) = self.cached_display_bounds() {
            return Ok(cached);
        }

        let resolved = if Self::is_wayland() {
            Self::run_cmd_with_timeout("wlr-randr", &[], LINUX_QUERY_CMD_TIMEOUT)
                .ok()
                .and_then(|out| Self::parse_wlr_randr_primary(&out))
                .or_else(|| {
                    std::env::var_os("DISPLAY").and_then(|_| {
                        Self::run_cmd_with_timeout(
                            "xrandr",
                            &["--current"],
                            LINUX_QUERY_CMD_TIMEOUT,
                        )
                        .ok()
                        .and_then(|out| Self::parse_xrandr_primary(&out))
                        .map(|rect| DisplayBounds::new(rect, 1.0))
                    })
                })
        } else {
            Self::run_cmd_with_timeout("xrandr", &["--current"], LINUX_QUERY_CMD_TIMEOUT)
                .ok()
                .and_then(|out| Self::parse_xrandr_primary(&out))
                .map(|rect| DisplayBounds::new(rect, 1.0))
        }
        .unwrap_or_else(|| DisplayBounds::new(RectF::new(0.0, 0.0, 1920.0, 1080.0), 1.0));

        self.store_display_bounds(resolved);
        Ok(resolved)
    }
}

impl AccessibilityProvider for LinuxPlatform {
    fn frontmost_app(&self) -> PlatformResult<AppInfo> {
        if !Self::is_wayland() {
            let info = Self::query_x11_active_window_info(LINUX_QUERY_CMD_TIMEOUT)?;
            return Ok(AppInfo {
                name: info.class_name.unwrap_or_else(|| "Unknown".to_string()),
                bundle_id: None,
                pid: info.pid,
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
            let info = Self::query_x11_active_window_info(LINUX_QUERY_CMD_TIMEOUT)?;
            return Ok(info.title.unwrap_or_default());
        }
        Ok(String::new())
    }

    fn focused_browser_url(&self) -> PlatformResult<Option<String>> {
        // Best effort: no AT-SPI client yet, so only a URL the browser puts in its window title
        // is reported. Domains are never guessed from page titles.
        if Self::is_wayland() {
            return Ok(None);
        }
        let info = Self::query_x11_active_window_info(LINUX_QUERY_CMD_TIMEOUT)?;
        let app_name = info.class_name.as_deref().unwrap_or("Unknown");
        let title = info.title.as_deref().unwrap_or("");
        Ok(browser_url_from_title(app_name, title))
    }

    fn snapshot_tree(&self, max_depth: usize) -> PlatformResult<AxSnapshot> {
        self.snapshot_tree_with_budget(max_depth, LINUX_INSPECT_TIME_BUDGET)
    }

    fn snapshot_tree_with_budget(
        &self,
        max_depth: usize,
        time_budget: Duration,
    ) -> PlatformResult<AxSnapshot> {
        let mut budget = LinuxInspectBudget::new(MAX_LINUX_AX_NODES, time_budget);

        if Self::is_wayland() {
            return Ok(AxSnapshot {
                app: AppInfo {
                    name: "WaylandSession".to_string(),
                    bundle_id: None,
                    pid: None,
                },
                window_title: String::new(),
                browser_url: None,
                nodes: Vec::new(),
            });
        }

        // Single-shot X11 active-window query avoids repeating xdotool spawns across
        // frontmost_app + focused_window_title + focused_browser_url.
        let info = Self::query_x11_active_window_info(budget.remaining_time())?;
        let app_name = info.class_name.unwrap_or_else(|| "Unknown".to_string());
        let window_title = info.title.unwrap_or_default();
        let browser_url = browser_url_from_title(&app_name, &window_title);
        let app = AppInfo {
            name: app_name,
            bundle_id: None,
            pid: info.pid,
        };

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

        let mut nodes = Vec::new();
        if max_depth > 0 && !budget.is_exhausted() {
            let bounds = Self::run_cmd_with_timeout(
                "xdotool",
                &["getactivewindow", "getwindowgeometry"],
                budget.remaining_time(),
            )
            .ok()
            .and_then(|out| Self::parse_xdotool_window_geometry(&out))
            .unwrap_or_else(|| RectF::new(0.0, 0.0, 0.0, 0.0));
            if budget.consume_node() {
                let win_node = AxNode {
                    id: 1,
                    role: "AXWindow".to_string(),
                    subrole: None,
                    title: window_title.clone(),
                    value: None,
                    placeholder: None,
                    url: browser_url.clone(),
                    dom_id: None,
                    bounds,
                    enabled: true,
                    focused: true,
                    in_popup: false,
                    actions: Vec::new(),
                    children: Vec::new(),
                };
                if let Some(normalized) = normalize_linux_ax_node(win_node, None, None) {
                    nodes.push(normalized);
                }
            }
        }

        if nodes.is_empty()
            && budget.is_exhausted()
            && let Some((fallback, age)) = self
                .ax_snapshot_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get_stale_fallback_with_age(&app, &window_title, Instant::now())
        {
            eprintln!(
                "[cue-platform] Linux AX snapshot timed out on '{}' ({}); returning stale fallback ({} nodes, age={}ms)",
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
        std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some()
    }

    fn ensure_frontmost_window_focused(&self) -> PlatformResult<bool> {
        ensure_frontmost_window_focused()
    }
}

/// Normalizes a Linux accessibility node by falling back to `description` (such as AT-SPI
/// accessible description/tooltip) or a generic interactive role label when `title` is empty,
/// while filtering out tiny (`< 8x8`) or off-screen unlabeled interactive controls.
fn normalize_linux_ax_node(
    mut node: AxNode,
    description: Option<&str>,
    window_bounds: Option<RectF>,
) -> Option<AxNode> {
    node.title = crate::sanitize_ax_label_text(&node.title);
    if node.title.is_empty() && crate::is_unlabeled_interactive_input_role(&node.role) {
        if let Some(desc) = description
            .map(crate::sanitize_ax_label_text)
            .filter(|s| !s.is_empty())
        {
            node.title = desc;
        } else if crate::should_retain_unlabeled_interactive_node_in_bounds(&node, window_bounds) {
            if let Some(fallback) = crate::unlabeled_interactive_fallback_label(&node.role) {
                node.title = fallback.to_string();
            }
        } else if !node.focused
            && node.value.is_none()
            && node.placeholder.is_none()
            && node.url.is_none()
            && node.dom_id.is_none()
        {
            return None;
        }
    }
    Some(node)
}

impl InputInjector for LinuxPlatform {
    fn click(&self, x: f32, y: f32, button: MouseButton) -> PlatformResult<()> {
        self.invalidate_ax_cache();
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
            )
            .map_err(|err| Self::format_wayland_tool_error("ydotool", "mouse move", err))?;
            Self::run_cmd("ydotool", &["click", btn_code])
                .map_err(|err| Self::format_wayland_tool_error("ydotool", "mouse click", err))?;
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
        self.invalidate_ax_cache();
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
            )
            .map_err(|err| Self::format_wayland_tool_error("ydotool", "mouse move", err))?;
        } else {
            Self::run_cmd("xdotool", &["mousemove", &xi, &yi])?;
        }
        Ok(())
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
        let fx = from_x.round() as i32;
        let fy = from_y.round() as i32;
        let tx = to_x.round() as i32;
        let ty = to_y.round() as i32;
        let duration = if duration_ms == 0 {
            180
        } else {
            duration_ms.min(10_000)
        };
        if Self::is_wayland() {
            let fxs = fx.to_string();
            let fys = fy.to_string();
            Self::run_cmd(
                "ydotool",
                &["mousemove", "--absolute", "-x", &fxs, "-y", &fys],
            )
            .map_err(|err| Self::format_wayland_tool_error("ydotool", "mouse move", err))?;
            Self::run_cmd("ydotool", &["mousedown", "0xC0"])
                .map_err(|err| Self::format_wayland_tool_error("ydotool", "mouse down", err))?;
            let steps: i32 = 8;
            let step_delay = std::time::Duration::from_millis((duration / steps as u64).max(1));
            for step in 1..=steps {
                let x = fx + (tx - fx) * step / steps;
                let y = fy + (ty - fy) * step / steps;
                let xs = x.to_string();
                let ys = y.to_string();
                let moved = Self::run_cmd(
                    "ydotool",
                    &["mousemove", "--absolute", "-x", &xs, "-y", &ys],
                );
                if step < steps {
                    std::thread::sleep(step_delay);
                }
                moved
                    .map_err(|err| Self::format_wayland_tool_error("ydotool", "mouse move", err))?;
            }
            Self::run_cmd("ydotool", &["mouseup", "0xC0"])
                .map_err(|err| Self::format_wayland_tool_error("ydotool", "mouse up", err))?;
        } else {
            let fxs = fx.to_string();
            let fys = fy.to_string();
            let txs = tx.to_string();
            let tys = ty.to_string();
            Self::run_cmd(
                "xdotool",
                &[
                    "mousemove",
                    &fxs,
                    &fys,
                    "mousedown",
                    "1",
                    "mousemove",
                    &txs,
                    &tys,
                    "mouseup",
                    "1",
                ],
            )?;
        }
        Ok(())
    }

    fn type_text(&self, text: &str) -> PlatformResult<()> {
        if text.is_empty() {
            return Ok(());
        }
        self.invalidate_ax_cache();
        if Self::is_wayland() {
            // Terminate option parsing so text beginning with `-` (e.g. `-f /etc/passwd`) is typed literally.
            Self::run_cmd("ydotool", &["type", "--", text])
                .map_err(|err| Self::format_wayland_tool_error("ydotool", "text typing", err))?;
        } else {
            Self::run_cmd("xdotool", &["type", "--clearmodifiers", "--", text])?;
        }
        Ok(())
    }

    fn press_keys(&self, chord: &str) -> PlatformResult<()> {
        self.invalidate_ax_cache();
        let parsed = parse_key_chord(chord)?;
        let xdo = parsed.to_xdotool_chord();
        if Self::is_wayland() {
            Self::run_cmd("ydotool", &["key", &xdo])
                .map_err(|err| Self::format_wayland_tool_error("ydotool", "key chord", err))?;
        } else {
            Self::run_cmd("xdotool", &["key", "--clearmodifiers", &xdo])?;
        }
        Ok(())
    }

    fn scroll(&self, x: f32, y: f32, delta_x: i32, delta_y: i32) -> PlatformResult<()> {
        self.invalidate_ax_cache();
        if Self::is_wayland() {
            self.move_mouse(x, y)?;
            if delta_x == 0 && delta_y == 0 {
                return Ok(());
            }
            let dx = delta_x.to_string();
            let dy = delta_y.to_string();
            Self::run_cmd("ydotool", &["mousemove", "-w", "--", &dx, &dy])
                .map_err(|err| Self::format_wayland_tool_error("ydotool", "scroll", err))?;
        } else {
            let args = Self::build_x11_scroll_args(x, y, delta_x, delta_y);
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            Self::run_cmd("xdotool", &refs)?;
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
            .args(["lookup", "--", "service", &self.secret_service, "key", key])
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
                "--",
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
            .args(["clear", "--", "service", &self.secret_service, "key", key])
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

/// Applies native window titlebar theme styling on Linux.
///
/// Linux window decorations are owned by the compositor / window manager, so this is a safe no-op.
/// Ensures the active X11 window is raised and holds keyboard focus.
///
/// On Wayland, in unit tests, or without a `DISPLAY` server this is a safe no-op returning
/// `Ok(false)`.
pub fn ensure_frontmost_window_focused() -> PlatformResult<bool> {
    if cfg!(test) || LinuxPlatform::is_wayland() || std::env::var_os("DISPLAY").is_none() {
        return Ok(false);
    }
    let Ok(win_id) = LinuxPlatform::run_cmd_with_timeout(
        "xdotool",
        &["getactivewindow"],
        LINUX_QUERY_CMD_TIMEOUT,
    ) else {
        return Ok(false);
    };
    let win_id = win_id.trim();
    if win_id.is_empty() {
        return Ok(false);
    }
    let _ = LinuxPlatform::run_cmd_with_timeout(
        "xdotool",
        &["windowactivate", "--sync", win_id],
        LINUX_QUERY_CMD_TIMEOUT,
    );
    let _ = LinuxPlatform::run_cmd_with_timeout(
        "xdotool",
        &["windowfocus", "--sync", win_id],
        LINUX_QUERY_CMD_TIMEOUT,
    );
    Ok(true)
}

pub fn apply_window_titlebar_theme(
    title: &str,
    is_dark: bool,
    bg_rgb: u32,
) -> PlatformResult<bool> {
    let _ = (title, is_dark, bg_rgb);
    Ok(false)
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

    #[test]
    fn xprop_active_window_and_metadata_parsing() {
        assert_eq!(
            LinuxPlatform::parse_xprop_active_window_id(
                "_NET_ACTIVE_WINDOW(WINDOW): window id # 0x2800007"
            ),
            Some("0x2800007".to_string())
        );
        assert_eq!(
            LinuxPlatform::parse_xprop_active_window_id(
                "_NET_ACTIVE_WINDOW(WINDOW): window id # 0x0"
            ),
            None
        );

        let xprop_out = r#"
_NET_WM_PID(CARDINAL) = 4242
WM_CLASS(STRING) = "google-chrome", "Google-chrome"
_NET_WM_NAME(UTF8_STRING) = "https://example.com/docs — \"Quotes\" — Google Chrome"
WM_NAME(STRING) = "Legacy Title"
"#;
        let info = LinuxPlatform::parse_xprop_window_info(xprop_out);
        assert_eq!(
            info,
            X11WindowInfo {
                pid: Some(4242),
                class_name: Some("Google-chrome".to_string()),
                title: Some("https://example.com/docs — \"Quotes\" — Google Chrome".to_string()),
            }
        );

        // Falls back to WM_NAME when _NET_WM_NAME is absent.
        let legacy_only = r#"
_NET_WM_PID(CARDINAL) = 99
WM_CLASS(STRING) = "xterm", "XTerm"
WM_NAME(STRING) = "bash"
"#;
        let legacy_info = LinuxPlatform::parse_xprop_window_info(legacy_only);
        assert_eq!(legacy_info.title.as_deref(), Some("bash"));
        assert_eq!(legacy_info.class_name.as_deref(), Some("XTerm"));
    }

    #[test]
    fn xrandr_and_wlr_randr_display_bounds_and_cache() {
        let xrandr = "Screen 0: minimum 320 x 200, current 3840 x 1080\n\
                      DP-1 connected primary 2560x1440+0+0 (normal left) 600mm x 340mm\n\
                      HDMI-1 connected 1920x1080+2560+0 (normal left)\n";
        assert_eq!(
            LinuxPlatform::parse_xrandr_primary(xrandr),
            Some(RectF::new(0.0, 0.0, 2560.0, 1440.0))
        );

        let wlr = "eDP-1 \"Built-in Display\"\n\
                   \x20 Enabled: yes\n\
                   \x20 Modes:\n\
                   \x20   2880x1800 px, 60.000000 Hz (preferred, current)\n\
                   \x20 Position: 0,0\n\
                   \x20 Scale: 2.000000\n";
        assert_eq!(
            LinuxPlatform::parse_wlr_randr_primary(wlr),
            Some(DisplayBounds::new(RectF::new(0.0, 0.0, 1440.0, 900.0), 2.0))
        );

        let platform = LinuxPlatform::new();
        let expected = DisplayBounds::new(RectF::new(0.0, 0.0, 1440.0, 900.0), 2.0);
        platform.store_display_bounds(expected);
        assert_eq!(platform.cached_display_bounds(), Some(expected));
    }

    #[test]
    fn x11_scroll_combines_move_and_wheel_and_wayland_errors_are_actionable() {
        assert_eq!(
            LinuxPlatform::build_x11_scroll_args(400.4, 300.6, -2, 3),
            vec![
                "mousemove",
                "400",
                "301",
                "click",
                "--repeat",
                "3",
                "4",
                "click",
                "--repeat",
                "2",
                "6"
            ]
        );

        let grim_err = LinuxPlatform::format_wayland_tool_error(
            "grim",
            "screen capture",
            PlatformError::CommandFailed {
                command: "grim".into(),
                details: "not found".into(),
            },
        );
        assert!(grim_err.to_string().contains("Install `grim`"));

        let ydotool_err = LinuxPlatform::format_wayland_tool_error(
            "ydotool",
            "mouse click",
            PlatformError::CommandFailed {
                command: "ydotool".into(),
                details: "ydotoold unavailable".into(),
            },
        );
        let msg = ydotool_err.to_string();
        assert!(msg.contains("ydotoold"));
        assert!(msg.contains("/dev/uinput"));
    }

    #[test]
    fn linux_inspect_budget_caps_nodes_and_time() {
        let mut budget = LinuxInspectBudget::new(500, Duration::from_secs(1));
        assert_eq!(budget.remaining_nodes, MAX_LINUX_AX_NODES);
        assert!(!budget.is_exhausted());
        for _ in 0..MAX_LINUX_AX_NODES {
            assert!(budget.consume_node());
        }
        assert!(!budget.consume_node());
        assert!(budget.is_exhausted());

        let expired = LinuxInspectBudget::new(10, Duration::ZERO);
        assert!(expired.is_exhausted());
    }

    #[test]
    fn normalize_linux_ax_node_retains_valid_unlabeled_buttons_and_filters_tiny_or_offscreen() {
        let win = RectF::new(0.0, 0.0, 1280.0, 800.0);
        let make_btn = |bounds: RectF| AxNode {
            id: 1,
            role: "push button".to_string(),
            subrole: None,
            title: String::new(),
            value: None,
            placeholder: None,
            url: None,
            dom_id: None,
            bounds,
            enabled: true,
            focused: false,
            in_popup: false,
            actions: Vec::new(),
            children: Vec::new(),
        };

        // Description/tooltip populates missing title.
        let with_desc = normalize_linux_ax_node(
            make_btn(RectF::new(20.0, 20.0, 24.0, 24.0)),
            Some("Send"),
            Some(win),
        )
        .expect("retain with description");
        assert_eq!(with_desc.title, "Send");

        // Unlabeled on-screen icon button (>= 8x8) gets fallback label.
        let icon_only = normalize_linux_ax_node(
            make_btn(RectF::new(20.0, 20.0, 20.0, 20.0)),
            None,
            Some(win),
        )
        .expect("retain unlabeled icon button");
        assert_eq!(icon_only.title, "button");

        // Tiny (< 8x8) or off-screen unlabeled buttons are filtered out.
        assert!(
            normalize_linux_ax_node(make_btn(RectF::new(20.0, 20.0, 6.0, 6.0)), None, Some(win))
                .is_none()
        );
        assert!(
            normalize_linux_ax_node(
                make_btn(RectF::new(2000.0, 20.0, 24.0, 24.0)),
                None,
                Some(win)
            )
            .is_none()
        );
    }

    #[test]
    fn private_capture_file_uses_private_dir_and_cleans_up_on_drop() {
        let dir_path = {
            let temp = PrivateCaptureFile::new("test").expect("create private capture dir");
            assert!(temp.dir.is_dir());
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&temp.dir)
                    .expect("stat dir")
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(mode, 0o700);
            }
            std::fs::write(&temp.path, b"jpg").expect("write capture");
            assert!(temp.path.is_file());
            temp.dir.clone()
        };
        assert!(!dir_path.exists());
    }
}
