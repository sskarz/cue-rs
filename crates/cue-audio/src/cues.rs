//! Embedded tactile WAV cues, RIFF/WAVE header validation, and non-blocking native playback.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cue_core::CuePose;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::debug;

const WAV_WAKE: &[u8] = include_bytes!("../../../assets/sounds/wake.wav");
const WAV_LISTENING: &[u8] = include_bytes!("../../../assets/sounds/listening.wav");
const WAV_ACTION: &[u8] = include_bytes!("../../../assets/sounds/action.wav");
const WAV_CONFIRM: &[u8] = include_bytes!("../../../assets/sounds/confirm.wav");
const WAV_DONE: &[u8] = include_bytes!("../../../assets/sounds/done.wav");
const WAV_ERROR: &[u8] = include_bytes!("../../../assets/sounds/error.wav");
const WAV_ABORT: &[u8] = include_bytes!("../../../assets/sounds/abort.wav");
const WAV_NOTED: &[u8] = include_bytes!("../../../assets/sounds/noted.wav");
const WAV_TICK: &[u8] = include_bytes!("../../../assets/sounds/tick.wav");

/// Errors produced while parsing WAV headers or playing tactile cues.
#[derive(Debug, Error)]
pub enum CueAudioError {
    #[error("WAV buffer too short ({0} bytes)")]
    TooShort(usize),

    #[error("missing or invalid RIFF header")]
    InvalidRiffHeader,

    #[error("missing or invalid WAVE format identifier")]
    InvalidWaveHeader,

    #[error("WAV file is missing a valid `fmt ` chunk")]
    MissingFmtChunk,

    #[error("WAV file is missing a `data` chunk")]
    MissingDataChunk,

    #[error("unsupported WAV audio format code {0} (expected PCM = 1)")]
    UnsupportedFormat(u16),

    #[error(
        "invalid WAV stream parameters (sample_rate={sample_rate}, channels={channels}, bits={bits_per_sample})"
    )]
    InvalidParameters {
        sample_rate: u32,
        channels: u16,
        bits_per_sample: u16,
    },

    #[error("I/O error while caching or playing tactile cue: {0}")]
    Io(#[from] std::io::Error),
}

/// Parsed metadata from a RIFF/WAVE PCM header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WavInfo {
    /// Audio format tag (`1` for uncompressed linear PCM).
    pub audio_format: u16,
    /// Number of interleaved audio channels (`1` = mono, `2` = stereo).
    pub channels: u16,
    /// Sample rate in Hz (e.g. `24000`, `16000`, `44100`).
    pub sample_rate: u32,
    /// Bit depth per sample (e.g. `16`).
    pub bits_per_sample: u16,
    /// Byte length of the PCM `data` chunk payload.
    pub data_bytes: u32,
    /// Computed playback duration in milliseconds.
    pub duration_ms: u32,
}

/// Parse and validate a RIFF/WAVE header from raw WAV bytes.
pub fn parse_wav_header(bytes: &[u8]) -> Result<WavInfo, CueAudioError> {
    if bytes.len() < 12 {
        return Err(CueAudioError::TooShort(bytes.len()));
    }
    if &bytes[0..4] != b"RIFF" {
        return Err(CueAudioError::InvalidRiffHeader);
    }
    if &bytes[8..12] != b"WAVE" {
        return Err(CueAudioError::InvalidWaveHeader);
    }

    let mut offset = 12usize;
    let mut fmt_info: Option<(u16, u16, u32, u16)> = None;
    let mut data_bytes: Option<u32> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]);
        let payload_start = offset + 8;
        let payload_end = payload_start.saturating_add(chunk_size as usize);
        if payload_end > bytes.len() {
            return Err(CueAudioError::TooShort(bytes.len()));
        }

        if chunk_id == b"fmt " {
            if chunk_size < 16 {
                return Err(CueAudioError::MissingFmtChunk);
            }
            let audio_format = u16::from_le_bytes([bytes[payload_start], bytes[payload_start + 1]]);
            let channels = u16::from_le_bytes([bytes[payload_start + 2], bytes[payload_start + 3]]);
            let sample_rate = u32::from_le_bytes([
                bytes[payload_start + 4],
                bytes[payload_start + 5],
                bytes[payload_start + 6],
                bytes[payload_start + 7],
            ]);
            let bits_per_sample =
                u16::from_le_bytes([bytes[payload_start + 14], bytes[payload_start + 15]]);
            fmt_info = Some((audio_format, channels, sample_rate, bits_per_sample));
        } else if chunk_id == b"data" {
            data_bytes = Some(chunk_size);
        }

        // RIFF chunks are word-aligned (2-byte padded if odd length).
        let padded = (chunk_size as usize) + ((chunk_size as usize) & 1);
        offset = payload_start.saturating_add(padded);
    }

    let (audio_format, channels, sample_rate, bits_per_sample) =
        fmt_info.ok_or(CueAudioError::MissingFmtChunk)?;
    let data_bytes = data_bytes.ok_or(CueAudioError::MissingDataChunk)?;

    if audio_format != 1 {
        return Err(CueAudioError::UnsupportedFormat(audio_format));
    }
    if sample_rate == 0 || channels == 0 || bits_per_sample == 0 || bits_per_sample % 8 != 0 {
        return Err(CueAudioError::InvalidParameters {
            sample_rate,
            channels,
            bits_per_sample,
        });
    }

    let bytes_per_second =
        u64::from(sample_rate) * u64::from(channels) * u64::from(bits_per_sample / 8);
    let duration_ms = ((u64::from(data_bytes) * 1000) / bytes_per_second) as u32;

    Ok(WavInfo {
        audio_format,
        channels,
        sample_rate,
        bits_per_sample,
        data_bytes,
        duration_ms,
    })
}

/// The 9 canonical tactile sound cues for Aere Cue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TactileCue {
    Wake,
    Listening,
    Action,
    Confirm,
    Done,
    Error,
    Abort,
    Noted,
    Tick,
}

impl TactileCue {
    /// Ordered slice of all 9 embedded tactile cues.
    pub const ALL: [TactileCue; 9] = [
        TactileCue::Wake,
        TactileCue::Listening,
        TactileCue::Action,
        TactileCue::Confirm,
        TactileCue::Done,
        TactileCue::Error,
        TactileCue::Abort,
        TactileCue::Noted,
        TactileCue::Tick,
    ];

    /// Canonical filename stem (without `.wav`).
    pub const fn name(self) -> &'static str {
        match self {
            TactileCue::Wake => "wake",
            TactileCue::Listening => "listening",
            TactileCue::Action => "action",
            TactileCue::Confirm => "confirm",
            TactileCue::Done => "done",
            TactileCue::Error => "error",
            TactileCue::Abort => "abort",
            TactileCue::Noted => "noted",
            TactileCue::Tick => "tick",
        }
    }

    /// Raw embedded RIFF/WAVE bytes for this cue.
    pub const fn wav_bytes(self) -> &'static [u8] {
        match self {
            TactileCue::Wake => WAV_WAKE,
            TactileCue::Listening => WAV_LISTENING,
            TactileCue::Action => WAV_ACTION,
            TactileCue::Confirm => WAV_CONFIRM,
            TactileCue::Done => WAV_DONE,
            TactileCue::Error => WAV_ERROR,
            TactileCue::Abort => WAV_ABORT,
            TactileCue::Noted => WAV_NOTED,
            TactileCue::Tick => WAV_TICK,
        }
    }

    /// Parse and validate the embedded WAV header for this cue.
    pub fn wav_info(self) -> Result<WavInfo, CueAudioError> {
        parse_wav_header(self.wav_bytes())
    }

    /// Map a canonical [`CuePose`] transition to its corresponding tactile sound cue, if any.
    ///
    /// `CuePose::Resting` is intentionally silent so returning to the awake ready state never
    /// creates audio clutter.
    pub const fn for_pose(pose: CuePose) -> Option<TactileCue> {
        match pose {
            CuePose::Resting => None,
            CuePose::Listening => Some(TactileCue::Listening),
            CuePose::Thinking => Some(TactileCue::Noted),
            CuePose::Acting => Some(TactileCue::Action),
            CuePose::Confirming => Some(TactileCue::Confirm),
            CuePose::Done => Some(TactileCue::Done),
            CuePose::Error => Some(TactileCue::Error),
            CuePose::Paused => Some(TactileCue::Abort),
        }
    }
}

/// Non-blocking cross-platform player for embedded tactile WAV cues.
///
/// Caches embedded WAV files into a temporary directory and dispatches playback to the OS native
/// audio command (`afplay` on macOS, PowerShell `SoundPlayer` on Windows, `paplay`/`aplay` on
/// Linux) so builds stay lightweight with zero native C audio-library link failures.
#[derive(Debug, Clone)]
pub struct CueAudioPlayer {
    enabled: Arc<AtomicBool>,
    cache_dir: PathBuf,
}

impl Default for CueAudioPlayer {
    fn default() -> Self {
        Self::new()
    }
}

impl CueAudioPlayer {
    /// Create a new enabled player using a per-user private cache directory.
    pub fn new() -> Self {
        Self::with_cache_dir(default_cues_cache_dir())
    }

    /// Create a new enabled player storing cached WAV files in `cache_dir`.
    pub fn with_cache_dir(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            enabled: Arc::new(AtomicBool::new(true)),
            cache_dir: cache_dir.into(),
        }
    }

    /// Returns `true` when tactile audio playback is enabled (not muted).
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    /// Returns `true` when tactile audio playback is muted.
    pub fn is_muted(&self) -> bool {
        !self.is_enabled()
    }

    /// Enable or disable tactile audio playback.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Release);
    }

    /// Mute or unmute tactile audio playback.
    pub fn set_muted(&self, muted: bool) {
        self.set_enabled(!muted);
    }

    /// Toggle mute state and return the new `is_muted` value.
    ///
    /// `fetch_xor` returns the *previous* enabled flag. Because the new muted flag is the
    /// inverse of the new enabled flag, it equals the previous enabled flag.
    pub fn toggle_mute(&self) -> bool {
        // `fetch_xor` returns the previous enabled flag, which equals the new muted flag.
        self.enabled.fetch_xor(true, Ordering::AcqRel)
    }

    /// Directory where cached WAV files are materialized for native playback.
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Ensure the WAV file for `cue` exists on disk in [`Self::cache_dir`] matching the exact
    /// embedded bytes (not merely the same length), returning its path.
    pub fn ensure_cached(&self, cue: TactileCue) -> Result<PathBuf, CueAudioError> {
        fs::create_dir_all(&self.cache_dir)?;
        let path = self.cache_dir.join(format!("{}.wav", cue.name()));
        let bytes = cue.wav_bytes();
        let up_to_date = fs::read(&path).is_ok_and(|existing| existing == bytes);
        if !up_to_date {
            // Write to a sibling temp file and rename atomically so concurrent playback never
            // observes a partially written WAV.
            let tmp_path = self.cache_dir.join(format!(
                ".{}.{}.tmp",
                cue.name(),
                uuid::Uuid::new_v4().simple()
            ));
            fs::write(&tmp_path, bytes)?;
            if let Err(err) = fs::rename(&tmp_path, &path) {
                // Windows cannot rename over an existing file; remove and retry once.
                if path.exists()
                    && fs::remove_file(&path).is_ok()
                    && fs::rename(&tmp_path, &path).is_ok()
                {
                    return Ok(path);
                }
                let _ = fs::remove_file(&tmp_path);
                return Err(CueAudioError::Io(err));
            }
        }
        Ok(path)
    }

    /// Materialize all 9 tactile WAV cues in [`Self::cache_dir`].
    pub fn warm_cache(&self) -> Result<Vec<PathBuf>, CueAudioError> {
        TactileCue::ALL
            .iter()
            .map(|&cue| self.ensure_cached(cue))
            .collect()
    }

    /// Play a tactile cue asynchronously (non-blocking).
    ///
    /// Returns `Ok(false)` if playback is muted, or `Ok(true)` once the native playback process
    /// has been spawned.
    pub fn play(&self, cue: TactileCue) -> Result<bool, CueAudioError> {
        if !self.is_enabled() {
            debug!(cue = cue.name(), "tactile cue skipped (muted)");
            return Ok(false);
        }
        let path = self.ensure_cached(cue)?;
        spawn_native_wav_playback(&path)?;
        debug!(cue = cue.name(), path = %path.display(), "spawned tactile cue playback");
        Ok(true)
    }

    /// Play the tactile cue associated with `pose`, if any.
    ///
    /// Returns `Ok(false)` if the pose is silent or the player is muted.
    pub fn play_for_pose(&self, pose: CuePose) -> Result<bool, CueAudioError> {
        match TactileCue::for_pose(pose) {
            Some(cue) => self.play(cue),
            None => Ok(false),
        }
    }
}

/// Spawn a short-lived background thread that reaps a playback child process so long-running
/// app sessions do not accumulate zombie processes.
fn reap_in_background(mut child: Child) {
    let spawn_result = std::thread::Builder::new()
        .name("cue-cue-reaper".into())
        .spawn(move || {
            let _ = child.wait();
        });
    if let Err(err) = spawn_result {
        tracing::warn!(error = %err, "failed to spawn tactile cue reaper thread");
    }
}

fn default_cues_cache_dir() -> PathBuf {
    if let Some(models_dir) = crate::local_stt::default_models_dir()
        && let Some(parent) = models_dir.parent()
    {
        return parent.join("sounds");
    }
    std::env::temp_dir().join(format!("aere-cue-sounds-{}", std::process::id()))
}

fn safe_relative_audio_path(path: &Path) -> PathBuf {
    if path.is_relative() && path.to_string_lossy().starts_with('-') {
        Path::new(".").join(path)
    } else {
        path.to_path_buf()
    }
}

fn spawn_native_wav_playback(path: &Path) -> Result<(), CueAudioError> {
    let safe_path = safe_relative_audio_path(path);

    #[cfg(target_os = "macos")]
    {
        let child = Command::new("afplay")
            .arg(&safe_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        reap_in_background(child);
        Ok(())
    }

    #[cfg(target_os = "windows")]
    {
        let child = Command::new("powershell")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-Command",
                "(New-Object Media.SoundPlayer $env:CUE_WAV_PATH).PlaySync()",
            ])
            .env("CUE_WAV_PATH", &safe_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        reap_in_background(child);
        Ok(())
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        match Command::new("paplay")
            .arg("--")
            .arg(&safe_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => {
                reap_in_background(child);
                return Ok(());
            }
            Err(err) => {
                tracing::warn!(error = %err, "paplay unavailable, falling back to pw-play/aplay");
            }
        }
        match Command::new("pw-play")
            .arg("--")
            .arg(&safe_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => {
                reap_in_background(child);
                return Ok(());
            }
            Err(err) => {
                tracing::warn!(error = %err, "pw-play unavailable, falling back to aplay");
            }
        }
        let child = Command::new("aplay")
            .args(["-q", "--"])
            .arg(&safe_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        reap_in_background(child);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_nine_embedded_wavs_are_valid_pcm() {
        assert_eq!(TactileCue::ALL.len(), 9);
        for cue in TactileCue::ALL {
            let bytes = cue.wav_bytes();
            assert!(
                bytes.len() > 44,
                "{} WAV should have header + data",
                cue.name()
            );
            let info = cue
                .wav_info()
                .unwrap_or_else(|e| panic!("failed to parse {} WAV: {e}", cue.name()));
            assert_eq!(info.audio_format, 1, "{} must be linear PCM", cue.name());
            assert_eq!(info.channels, 1, "{} expected mono", cue.name());
            assert_eq!(info.sample_rate, 24_000, "{} expected 24kHz", cue.name());
            assert_eq!(info.bits_per_sample, 16, "{} expected 16-bit", cue.name());
            assert!(
                info.data_bytes > 0,
                "{} must have non-empty data",
                cue.name()
            );
            assert!(
                info.duration_ms >= 50 && info.duration_ms <= 2_000,
                "{} unexpected duration {}ms",
                cue.name(),
                info.duration_ms
            );
        }
    }

    #[test]
    fn pose_to_cue_mapping_covers_all_poses() {
        assert_eq!(TactileCue::for_pose(CuePose::Resting), None);
        assert_eq!(
            TactileCue::for_pose(CuePose::Listening),
            Some(TactileCue::Listening)
        );
        assert_eq!(
            TactileCue::for_pose(CuePose::Thinking),
            Some(TactileCue::Noted)
        );
        assert_eq!(
            TactileCue::for_pose(CuePose::Acting),
            Some(TactileCue::Action)
        );
        assert_eq!(
            TactileCue::for_pose(CuePose::Confirming),
            Some(TactileCue::Confirm)
        );
        assert_eq!(TactileCue::for_pose(CuePose::Done), Some(TactileCue::Done));
        assert_eq!(
            TactileCue::for_pose(CuePose::Error),
            Some(TactileCue::Error)
        );
        assert_eq!(
            TactileCue::for_pose(CuePose::Paused),
            Some(TactileCue::Abort)
        );
    }

    #[test]
    fn parse_wav_header_rejects_corrupt_inputs() {
        assert!(matches!(
            parse_wav_header(b"short"),
            Err(CueAudioError::TooShort(_))
        ));
        assert!(matches!(
            parse_wav_header(b"XXXX\x24\x00\x00\x00WAVEfmt "),
            Err(CueAudioError::InvalidRiffHeader)
        ));
        assert!(matches!(
            parse_wav_header(b"RIFF\x24\x00\x00\x00XXXXfmt "),
            Err(CueAudioError::InvalidWaveHeader)
        ));
    }

    #[test]
    fn player_mute_toggle_and_cache_materialization() {
        let dir = std::env::temp_dir().join(format!("cue-audio-test-{}", uuid::Uuid::new_v4()));
        let player = CueAudioPlayer::with_cache_dir(&dir);

        assert!(player.is_enabled());
        assert!(!player.is_muted());

        // Toggle mute -> muted, so play() returns Ok(false) without spawning audio.
        assert!(player.toggle_mute());
        assert!(player.is_muted());
        assert!(!player.play(TactileCue::Wake).unwrap());
        assert!(!player.play_for_pose(CuePose::Listening).unwrap());
        assert!(!player.play_for_pose(CuePose::Resting).unwrap());

        // Warm cache writes all 9 WAV files accurately.
        let paths = player.warm_cache().unwrap();
        assert_eq!(paths.len(), 9);
        for (cue, path) in TactileCue::ALL.iter().zip(paths.iter()) {
            let disk_bytes = fs::read(path).unwrap();
            assert_eq!(disk_bytes.as_slice(), cue.wav_bytes());
        }

        // Toggle back -> unmuted.
        assert!(!player.toggle_mute());
        assert!(player.is_enabled());
        assert_eq!(player.toggle_mute(), player.is_muted());
        assert_eq!(player.toggle_mute(), player.is_muted());
        player.set_muted(false);
        assert!(player.is_enabled());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ensure_cached_rewrites_corrupt_file_with_same_length() {
        let dir = std::env::temp_dir().join(format!("cue-audio-test-{}", uuid::Uuid::new_v4()));
        let player = CueAudioPlayer::with_cache_dir(&dir);

        let path = player.ensure_cached(TactileCue::Done).unwrap();
        let expected = TactileCue::Done.wav_bytes();
        // Corrupt the cached file without changing its length.
        let corrupt = vec![0xAA_u8; expected.len()];
        fs::write(&path, &corrupt).unwrap();
        assert_eq!(fs::read(&path).unwrap(), corrupt);

        let path_again = player.ensure_cached(TactileCue::Done).unwrap();
        assert_eq!(path_again, path);
        assert_eq!(fs::read(&path).unwrap(), expected);

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn spawned_playback_processes_are_reaped_in_background() {
        let dir = std::env::temp_dir().join(format!("cue-audio-reap-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("finished");
        let script = format!("sleep 0.05; echo done > \"{}\"", marker.display());
        let child = Command::new("sh")
            .args(["-c", &script])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let pid = child.id().to_string();
        let started = std::time::Instant::now();
        reap_in_background(child);
        // Reaping must not block the caller (play() should return immediately).
        assert!(started.elapsed() < std::time::Duration::from_millis(100));

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !marker.exists() {
            assert!(std::time::Instant::now() < deadline, "child never finished");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // Once reaped, the pid must disappear (not remain as a zombie).
        loop {
            let output = Command::new("ps")
                .args(["-o", "stat=", "-p", &pid])
                .output()
                .unwrap();
            let stat = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if stat.is_empty() || !stat.contains('Z') {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "child remained a zombie: {stat}"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn safe_relative_audio_path_prefixes_leading_dash() {
        assert_eq!(
            safe_relative_audio_path(Path::new("-evil.wav")),
            PathBuf::from("./-evil.wav")
        );
        assert_eq!(
            safe_relative_audio_path(Path::new("/tmp/-evil.wav")),
            PathBuf::from("/tmp/-evil.wav")
        );
    }
}
