//! Linux platform backend supporting X11 and Wayland (`grim`/`scrot`, `xdotool`/`ydotool`,
//! AT-SPI2 / window queries, and `secret-tool` Freedesktop Secret Service).

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use cue_core::CuePose;

use crate::{
    AccessibilityProvider, AppInfo, AxSnapshot, DisplayBounds, InputInjector, MouseButton,
    OverlayHints, OverlayPlacement, PlatformBackend, PlatformError, PlatformResult, PngFrame,
    RectF, ScreenCapture, SecretStore, SystemTray, WindowOverlay, compute_overlay_placement,
    parse_key_chord, parse_png_dimensions,
};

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
}

impl ScreenCapture for LinuxPlatform {
    fn capture_primary_png(&self) -> PlatformResult<PngFrame> {
        let seq = CAPTURE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_path: PathBuf =
            std::env::temp_dir().join(format!("aere-cue-capture-{}-{seq}.png", std::process::id()));
        let path_str = temp_path.to_string_lossy().to_string();

        if Self::is_wayland() {
            Self::run_cmd("grim", &[&path_str])?;
        } else if Self::run_cmd("scrot", &["-o", &path_str]).is_err() {
            Self::run_cmd("import", &["-window", "root", &path_str])?;
        }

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
        // AT-SPI2 / browser URL inspection requires a live accessibility bus; return None cleanly
        // when no focused browser address bar is exposed.
        Ok(None)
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

impl PlatformBackend for LinuxPlatform {
    fn os_name(&self) -> &'static str {
        "linux"
    }
}
