//! Pluggable Text-to-Speech (TTS) trait, voice configuration, native OS [`SystemTts`],
//! and deterministic mock provider.

use std::future::Future;
use std::pin::Pin;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::debug;

use crate::stt::encode_pcm16_to_wav;

#[path = "neural_tts.rs"]
pub mod neural_tts;

pub use neural_tts::{
    CpalPcmOutput, CueVoiceChoice, DEFAULT_DARIAN_TIMEOUT, DEFAULT_PARADEE_KEPT_LOADED,
    DEFAULT_PARADEE_LONGEST_WAIT, DarianTtsPlayer, HttpVoiceAssetFetcher, INITIAL_JITTER_BYTES,
    LocalParadeeCliSynthesizer, MASTER_OUTPUT_VOLUME, MAX_DARIAN_PCM_BYTES,
    MAX_SPOKEN_CHARS_PER_REPLY, NEURAL_TTS_SAMPLE_RATE, ParadeeAssetSpec, ParadeeSynthesizer,
    ParadeeVoiceProfile, ParadeeVoiceSpeaker, ParadeeVoiceState, PcmAudioOutput, PcmPlaybackHandle,
    ReplyAudioEvent, ReplyVoiceEngine, ReplyVoiceSpeed, SOFTLY_VOLUME, SpeakOutcome,
    StreamingSentenceChunker, SystemSpeechFallback, SystemVoiceCandidate, VoiceAssetFetcher,
    VoiceDownloadProgress, build_system_fallback_command, default_paradee_cache_search_dirs,
    default_voices_dir, discover_darian_helper, discover_darian_helper_in,
    discover_paradee_cache_root, f32_to_pcm16_le, fluiddaudio_models_dir_for_macos,
    is_paradee_voice_downloaded_in, paradee_assets_for_voice, pcm16_le_to_f32,
    pick_system_voice_identifier, post_playback_mute_tail_ms, ready_to_play, sanitize_for_speech,
    sha256_hex, speakable_sentences, verify_sha256, voices_dir_for_linux, voices_dir_for_macos,
    voices_dir_for_windows, wrap_pcm_24k_mono_in_wav,
};

/// Boxed future type for object-safe async [`TtsProvider`] methods.
pub type TtsFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, TtsError>> + Send + 'a>>;

/// Errors returned by TTS synthesis providers.
#[derive(Debug, Error)]
pub enum TtsError {
    #[error("cannot synthesize empty text")]
    EmptyText,

    #[error("TTS synthesis failed: {0}")]
    SynthesisFailed(String),

    #[error("HTTP request failed: {0}")]
    Http(#[from] reqwest::Error),

    #[error("TTS API returned HTTP {status}: {body}")]
    ApiError { status: u16, body: String },
}

/// Voice profile for [`TtsProvider`] synthesis requests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsVoice {
    /// Provider-specific voice identifier (e.g. `"alloy"`, `"nova"`, `"Samantha"`).
    pub id: String,
    /// Display name for settings UI.
    pub name: String,
    /// BCP-47 language tag (e.g. `"en-US"`).
    pub language: String,
    /// Relative speech rate percentage (`100` = normal speed).
    pub rate_percent: u16,
}

impl Default for TtsVoice {
    fn default() -> Self {
        Self {
            id: "alloy".to_string(),
            name: "Cue Default".to_string(),
            language: "en-US".to_string(),
            rate_percent: 100,
        }
    }
}

impl TtsVoice {
    /// Construct a native OS system [`TtsVoice`] configured with a [`ReplyVoiceSpeed`] preset.
    pub fn for_system_speed(speed: ReplyVoiceSpeed) -> Self {
        speed.to_system_tts_voice()
    }

    /// Construct a [`TtsVoice`] from a [`CueVoiceChoice`] and [`ReplyVoiceSpeed`] preset.
    pub fn from_cue_choice(choice: CueVoiceChoice, speed: ReplyVoiceSpeed) -> Self {
        let rate_percent = if choice.is_paradee() {
            (speed.effective_paradee_speed(choice) * 100.0)
                .round()
                .clamp(50.0, 300.0) as u16
        } else {
            speed.system_rate_percent()
        };
        let language = match choice.paradee_profile() {
            Some(profile) if profile.is_british => "en-GB",
            _ => "en-US",
        };
        Self {
            id: choice.id().to_string(),
            name: choice.display_name().to_string(),
            language: language.to_string(),
            rate_percent,
        }
    }
}

/// Synthesized WAV audio returned by a [`TtsProvider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TtsAudio {
    /// Complete RIFF/WAVE bytes ready for playback.
    pub wav_bytes: Vec<u8>,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count.
    pub channels: u16,
}

/// Pluggable asynchronous Text-to-Speech provider interface.
pub trait TtsProvider: Send + Sync {
    /// Human-readable provider identifier.
    fn name(&self) -> &str;

    /// Synthesize `text` into playable WAV audio using `voice`.
    fn synthesize<'a>(&'a self, text: &'a str, voice: &'a TtsVoice) -> TtsFuture<'a, TtsAudio>;
}

/// Command specification constructed for native OS speech synthesis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeechCommandSpec {
    /// Executable name or path (e.g. `"say"`, `"powershell"`, `"espeak-ng"`, `"spd-say"`).
    pub program: String,
    /// CLI arguments passed to the executable.
    pub args: Vec<String>,
    /// Optional environment variables passed to the subprocess.
    pub env: Vec<(String, String)>,
}

/// Target platform selector used when building native OS speech commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechPlatform {
    MacOs,
    Windows,
    LinuxEspeak,
    LinuxSpdSay,
}

/// Build the native OS speech command specification for a given platform, text, and voice.
pub fn build_speech_command(
    platform: SpeechPlatform,
    text: &str,
    voice: &TtsVoice,
) -> SpeechCommandSpec {
    let rate_pct = voice.rate_percent.clamp(50, 300);
    let custom_voice = is_native_voice_id(&voice.id);

    match platform {
        SpeechPlatform::MacOs => {
            let wpm = ((175_u32 * u32::from(rate_pct)) / 100).clamp(90, 450);
            let mut args = Vec::new();
            if let Some(v) = custom_voice {
                args.push("-v".to_string());
                args.push(v.to_string());
            }
            args.push("-r".to_string());
            args.push(wpm.to_string());
            // Terminate option parsing so speech beginning with `-` is spoken, not parsed.
            args.push("--".to_string());
            args.push(text.to_string());
            SpeechCommandSpec {
                program: "say".to_string(),
                args,
                env: Vec::new(),
            }
        }
        SpeechPlatform::Windows => {
            // SAPI Rate ranges from -10 (slowest) to +10 (fastest), 0 = normal (100%).
            let sapi_rate: i32 = (((i32::from(rate_pct) - 100) as f32) / 10.0)
                .round()
                .clamp(-10.0, 10.0) as i32;
            let voice_stmt = if custom_voice.is_some() {
                "if ($env:CUE_TTS_VOICE) { try { $s.SelectVoice($env:CUE_TTS_VOICE) } catch {} }; "
            } else {
                ""
            };
            let script = format!(
                "Add-Type -AssemblyName System.Speech; \
                 $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; \
                 $s.Rate = {sapi_rate}; \
                 {voice_stmt}\
                 $s.Speak($env:CUE_TTS_TEXT)"
            );
            let mut env = vec![("CUE_TTS_TEXT".to_string(), text.to_string())];
            if let Some(v) = custom_voice {
                env.push(("CUE_TTS_VOICE".to_string(), v.to_string()));
            }
            SpeechCommandSpec {
                program: "powershell".to_string(),
                args: vec![
                    "-NoProfile".to_string(),
                    "-NonInteractive".to_string(),
                    "-Command".to_string(),
                    script,
                ],
                env,
            }
        }
        SpeechPlatform::LinuxEspeak => {
            let wpm = ((175_u32 * u32::from(rate_pct)) / 100).clamp(80, 450);
            let mut args = vec!["-s".to_string(), wpm.to_string()];
            if let Some(v) = custom_voice {
                args.push("-v".to_string());
                args.push(v.to_string());
            }
            args.push("--".to_string());
            args.push(text.to_string());
            SpeechCommandSpec {
                program: "espeak-ng".to_string(),
                args,
                env: Vec::new(),
            }
        }
        SpeechPlatform::LinuxSpdSay => {
            // spd-say rate is in [-100, 100], 0 = normal.
            let spd_rate = (i32::from(rate_pct) - 100).clamp(-100, 100);
            let mut args = vec!["-r".to_string(), spd_rate.to_string()];
            if let Some(v) = custom_voice {
                args.push("-t".to_string());
                args.push(v.to_string());
            }
            args.push("--".to_string());
            args.push(text.to_string());
            SpeechCommandSpec {
                program: "spd-say".to_string(),
                args,
                env: Vec::new(),
            }
        }
    }
}

/// Filter out generic cloud-TTS placeholder voice IDs so native OS commands fall back
/// cleanly to the user's configured system voice.
fn is_native_voice_id(id: &str) -> Option<&str> {
    let trimmed = id.trim();
    if trimmed.is_empty()
        || matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "default"
                | "system"
                | "off"
                | "alloy"
                | "echo"
                | "fable"
                | "onyx"
                | "nova"
                | "shimmer"
                | "paradee-heart"
                | "paradee-puck"
                | "paradee-isabella"
                | "paradee-fable"
                | "pico"
                | "nano"
                | "clear"
        )
    {
        None
    } else {
        Some(trimmed)
    }
}

/// Non-blocking native OS Text-to-Speech provider with stop/cancel support.
///
/// Uses:
/// - macOS: `say`
/// - Windows: PowerShell `System.Speech.Synthesis.SpeechSynthesizer`
/// - Linux: `espeak-ng` with automatic fallback to `spd-say`
#[derive(Debug)]
pub struct SystemTts {
    active_child: Mutex<Option<Child>>,
    custom_command: Option<SpeechCommandSpec>,
}

impl Default for SystemTts {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemTts {
    /// Create a new native OS [`SystemTts`] instance.
    pub fn new() -> Self {
        Self {
            active_child: Mutex::new(None),
            custom_command: None,
        }
    }

    /// Create a [`SystemTts`] backed by a custom command spec (useful for deterministic
    /// headless testing of subprocess lifecycle and cancellation without audible output).
    #[cfg(all(test, unix))]
    pub(crate) fn with_custom_command(spec: SpeechCommandSpec) -> Self {
        Self {
            active_child: Mutex::new(None),
            custom_command: Some(spec),
        }
    }

    /// Speak `text` asynchronously using the native OS speech synthesizer.
    ///
    /// Any currently playing utterance is cancelled before starting the new one. The lock is
    /// held across cancel, spawn, and store so concurrent `speak` calls cannot leak an
    /// overlapping speech process.
    pub fn speak(&self, text: &str, voice: &TtsVoice) -> Result<(), TtsError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(TtsError::EmptyText);
        }

        let mut guard = self
            .active_child
            .lock()
            .expect("SystemTts active_child mutex poisoned");
        terminate_child(guard.take());

        let child = if let Some(ref custom) = self.custom_command {
            spawn_spec(custom)?
        } else {
            spawn_native_speech(trimmed, voice)?
        };
        *guard = Some(child);
        Ok(())
    }

    /// Speak `text` using the native OS speech synthesizer at the given [`ReplyVoiceSpeed`].
    pub fn speak_with_speed(&self, text: &str, speed: ReplyVoiceSpeed) -> Result<(), TtsError> {
        let voice = TtsVoice::for_system_speed(speed);
        self.speak(text, &voice)
    }

    /// Immediately stop/cancel any currently playing OS speech process and reap it.
    pub fn stop(&self) -> Result<(), TtsError> {
        let mut guard = self
            .active_child
            .lock()
            .expect("SystemTts active_child mutex poisoned");
        terminate_child(guard.take());
        Ok(())
    }

    /// Alias for [`Self::stop`].
    pub fn cancel(&self) -> Result<(), TtsError> {
        self.stop()
    }

    /// Returns `true` if a native OS speech subprocess is currently running.
    pub fn is_speaking(&self) -> bool {
        let mut guard = self
            .active_child
            .lock()
            .expect("SystemTts active_child mutex poisoned");
        if let Some(child) = guard.as_mut() {
            match child.try_wait() {
                Ok(None) => true,
                Ok(Some(_)) | Err(_) => {
                    *guard = None;
                    false
                }
            }
        } else {
            false
        }
    }
}

impl Drop for SystemTts {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

impl TtsProvider for SystemTts {
    fn name(&self) -> &str {
        "system-tts"
    }

    fn synthesize<'a>(&'a self, text: &'a str, voice: &'a TtsVoice) -> TtsFuture<'a, TtsAudio> {
        Box::pin(async move {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err(TtsError::EmptyText);
            }

            // Trigger non-blocking native OS playback.
            self.speak(trimmed, voice)?;

            // Return a valid minimal RIFF/WAVE payload so callers expecting `TtsAudio`
            // receive well-formed metadata while native OS speech plays directly.
            let sample_rate = 22_050;
            let wav_bytes = encode_pcm16_to_wav(&[], sample_rate, 1)
                .map_err(|e| TtsError::SynthesisFailed(e.to_string()))?;

            Ok(TtsAudio {
                wav_bytes,
                sample_rate,
                channels: 1,
            })
        })
    }
}

fn spawn_spec(spec: &SpeechCommandSpec) -> Result<Child, TtsError> {
    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for (k, v) in &spec.env {
        cmd.env(k, v);
    }
    debug!(program = %spec.program, "spawning SystemTts speech process");
    cmd.spawn()
        .map_err(|e| TtsError::SynthesisFailed(format!("failed to spawn `{}`: {e}", spec.program)))
}

fn terminate_child(child: Option<Child>) {
    if let Some(mut child) = child {
        if child.try_wait().ok().flatten().is_none() {
            let _ = child.kill();
        }
        let _ = child.wait();
    }
}

/// Ordered Linux speech synthesis fallbacks: `espeak-ng`, classic `espeak`, then `spd-say`.
#[cfg(any(test, all(unix, not(target_os = "macos"))))]
fn linux_speech_command_candidates(text: &str, voice: &TtsVoice) -> Vec<SpeechCommandSpec> {
    let espeak_ng = build_speech_command(SpeechPlatform::LinuxEspeak, text, voice);
    let mut espeak_classic = espeak_ng.clone();
    espeak_classic.program = "espeak".to_string();
    let spd_say = build_speech_command(SpeechPlatform::LinuxSpdSay, text, voice);
    vec![espeak_ng, espeak_classic, spd_say]
}

fn spawn_native_speech(text: &str, voice: &TtsVoice) -> Result<Child, TtsError> {
    #[cfg(target_os = "macos")]
    {
        let spec = build_speech_command(SpeechPlatform::MacOs, text, voice);
        spawn_spec(&spec)
    }

    #[cfg(target_os = "windows")]
    {
        let spec = build_speech_command(SpeechPlatform::Windows, text, voice);
        spawn_spec(&spec)
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let mut last_error = None;
        for spec in linux_speech_command_candidates(text, voice) {
            match spawn_spec(&spec) {
                Ok(child) => return Ok(child),
                Err(err) => last_error = Some(err),
            }
        }
        Err(last_error.unwrap_or_else(|| {
            TtsError::SynthesisFailed(
                "no Linux speech synthesizer available (tried espeak-ng, espeak, spd-say)".into(),
            )
        }))
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows", unix)))]
    {
        let _ = (text, voice);
        Err(TtsError::SynthesisFailed(
            "SystemTts is not supported on this target OS".into(),
        ))
    }
}

/// Deterministic in-memory [`TtsProvider`] for unit and integration tests.
///
/// Generates valid silent WAV audio proportional to the input text length and records all
/// synthesized utterances for assertion in tests.
#[derive(Debug)]
pub struct MockTtsProvider {
    sample_rate: u32,
    spoken: Mutex<Vec<(String, String)>>,
}

impl Default for MockTtsProvider {
    fn default() -> Self {
        Self::new(24_000)
    }
}

impl MockTtsProvider {
    /// Create a mock TTS provider generating WAV audio at `sample_rate` Hz.
    pub fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            spoken: Mutex::new(Vec::new()),
        }
    }

    /// Return `(text, voice_id)` pairs previously synthesized by this mock.
    pub fn spoken_history(&self) -> Vec<(String, String)> {
        self.spoken
            .lock()
            .expect("MockTtsProvider mutex poisoned")
            .clone()
    }
}

impl TtsProvider for MockTtsProvider {
    fn name(&self) -> &str {
        "mock-tts"
    }

    fn synthesize<'a>(&'a self, text: &'a str, voice: &'a TtsVoice) -> TtsFuture<'a, TtsAudio> {
        Box::pin(async move {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err(TtsError::EmptyText);
            }

            self.spoken
                .lock()
                .expect("MockTtsProvider mutex poisoned")
                .push((trimmed.to_string(), voice.id.clone()));

            // 10ms per character, clamped to [50ms, 5000ms].
            let duration_ms = ((trimmed.len() as u64) * 10).clamp(50, 5_000);
            let sample_count = ((u64::from(self.sample_rate) * duration_ms) / 1000) as usize;
            let samples = vec![0i16; sample_count];
            let wav_bytes = encode_pcm16_to_wav(&samples, self.sample_rate, 1)
                .map_err(|e| TtsError::SynthesisFailed(e.to_string()))?;

            Ok(TtsAudio {
                wav_bytes,
                sample_rate: self.sample_rate,
                channels: 1,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cues::parse_wav_header;

    #[test]
    fn build_speech_command_macos_windows_and_linux() {
        let default_voice = TtsVoice::default(); // id = "alloy" (filtered out for native OS)
        let custom_voice = TtsVoice {
            id: "Samantha".to_string(),
            name: "Samantha".to_string(),
            language: "en-US".to_string(),
            rate_percent: 120,
        };

        let mac_default = build_speech_command(SpeechPlatform::MacOs, "Hello Cue", &default_voice);
        assert_eq!(mac_default.program, "say");
        assert_eq!(mac_default.args, vec!["-r", "175", "--", "Hello Cue"]);

        let mac_custom = build_speech_command(SpeechPlatform::MacOs, "Hello Cue", &custom_voice);
        assert_eq!(mac_custom.program, "say");
        assert_eq!(
            mac_custom.args,
            vec!["-v", "Samantha", "-r", "210", "--", "Hello Cue"]
        );

        let win = build_speech_command(SpeechPlatform::Windows, "Open calendar", &custom_voice);
        assert_eq!(win.program, "powershell");
        assert!(win.args.iter().any(|a| a.contains("System.Speech")));
        assert!(
            win.env
                .contains(&("CUE_TTS_TEXT".to_string(), "Open calendar".to_string()))
        );
        assert!(
            win.env
                .contains(&("CUE_TTS_VOICE".to_string(), "Samantha".to_string()))
        );

        let espeak = build_speech_command(SpeechPlatform::LinuxEspeak, "All done", &default_voice);
        assert_eq!(espeak.program, "espeak-ng");
        assert_eq!(espeak.args, vec!["-s", "175", "--", "All done"]);

        let spd = build_speech_command(SpeechPlatform::LinuxSpdSay, "All done", &custom_voice);
        assert_eq!(spd.program, "spd-say");
        assert_eq!(
            spd.args,
            vec!["-r", "20", "-t", "Samantha", "--", "All done"]
        );
    }

    #[test]
    fn speech_text_starting_with_dash_is_after_option_terminator() {
        let voice = TtsVoice::default();
        let text = "-50 degrees";
        for platform in [
            SpeechPlatform::MacOs,
            SpeechPlatform::LinuxEspeak,
            SpeechPlatform::LinuxSpdSay,
        ] {
            let spec = build_speech_command(platform, text, &voice);
            let terminator = spec
                .args
                .iter()
                .position(|arg| arg == "--")
                .unwrap_or_else(|| panic!("{platform:?} spec missing `--`: {:?}", spec.args));
            assert_eq!(spec.args.last().map(String::as_str), Some(text));
            assert_eq!(terminator + 2, spec.args.len());
        }

        let win = build_speech_command(SpeechPlatform::Windows, text, &voice);
        assert!(win.env.contains(&("CUE_TTS_TEXT".into(), text.into())));
    }

    #[test]
    fn linux_speech_candidates_try_espeak_ng_then_espeak_then_spd_say() {
        let specs = linux_speech_command_candidates("hello", &TtsVoice::default());
        let programs: Vec<&str> = specs.iter().map(|s| s.program.as_str()).collect();
        assert_eq!(programs, vec!["espeak-ng", "espeak", "spd-say"]);
        assert_eq!(specs[0].args, specs[1].args);
    }

    #[tokio::test]
    async fn system_tts_rejects_blank_text() {
        let tts = SystemTts::new();
        assert_eq!(tts.name(), "system-tts");
        assert!(!tts.is_speaking());

        let err = tts
            .synthesize("   ", &TtsVoice::default())
            .await
            .unwrap_err();
        assert!(matches!(err, TtsError::EmptyText));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn system_tts_non_blocking_playback_and_cancel_lifecycle() {
        let tts = SystemTts::with_custom_command(SpeechCommandSpec {
            program: "sleep".to_string(),
            args: vec!["5".to_string()],
            env: Vec::new(),
        });

        let audio = tts
            .synthesize("Opening your calendar", &TtsVoice::default())
            .await
            .unwrap();
        let info = parse_wav_header(&audio.wav_bytes).unwrap();
        assert_eq!(info.audio_format, 1);
        assert_eq!(info.sample_rate, 22_050);
        assert!(tts.is_speaking());

        tts.cancel().unwrap();
        assert!(!tts.is_speaking());
    }

    #[cfg(unix)]
    #[test]
    fn system_tts_speaking_again_cancels_and_reaps_previous_child() {
        use std::path::Path;
        use std::time::{Duration, Instant};

        let dir = std::env::temp_dir().join(format!("cue-tts-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("pids.log");
        let script = format!("echo $$ >> \"{}\"; exec sleep 5", log.display());
        let tts = SystemTts::with_custom_command(SpeechCommandSpec {
            program: "sh".to_string(),
            args: vec!["-c".to_string(), script],
            env: Vec::new(),
        });

        let wait_for_lines = |count: usize| -> Vec<String> {
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                if let Ok(content) = std::fs::read_to_string(&log) {
                    let lines: Vec<String> = content
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty())
                        .map(str::to_string)
                        .collect();
                    if lines.len() >= count {
                        return lines;
                    }
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for {count} speech process pid(s)"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        let is_alive = |pid: &str| -> bool {
            Command::new("kill")
                .args(["-0", pid])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        };
        let wait_for_exit = |pid: &str| {
            let deadline = Instant::now() + Duration::from_secs(3);
            while is_alive(pid) {
                assert!(Instant::now() < deadline, "pid {pid} still running");
                std::thread::sleep(Duration::from_millis(10));
            }
        };

        tts.speak("first", &TtsVoice::default()).unwrap();
        let first_pid = wait_for_lines(1)[0].clone();
        assert!(is_alive(&first_pid));

        // Speaking a new utterance must stop the previous child rather than overlap it.
        tts.speak("second", &TtsVoice::default()).unwrap();
        let pids = wait_for_lines(2);
        let second_pid = pids[1].clone();
        wait_for_exit(&first_pid);
        assert!(is_alive(&second_pid));

        // Cancel on barge-in/emergency stop stops the active child too.
        tts.cancel().unwrap();
        wait_for_exit(&second_pid);
        assert!(!tts.is_speaking());
        let _ = std::fs::remove_dir_all(Path::new(&dir));
    }

    #[tokio::test]
    async fn mock_tts_generates_valid_wav_and_records_history() {
        let tts = MockTtsProvider::default();
        let voice = TtsVoice::default();
        let audio = tts.synthesize("All set!", &voice).await.unwrap();

        let info = parse_wav_header(&audio.wav_bytes).unwrap();
        assert_eq!(info.audio_format, 1);
        assert_eq!(info.sample_rate, 24_000);
        assert_eq!(info.channels, 1);
        assert!(info.duration_ms >= 50);

        assert_eq!(
            tts.spoken_history(),
            vec![("All set!".to_string(), "alloy".to_string())]
        );
    }

    #[tokio::test]
    async fn mock_tts_rejects_blank_text() {
        let tts = MockTtsProvider::default();
        let err = tts
            .synthesize("   ", &TtsVoice::default())
            .await
            .unwrap_err();
        assert!(matches!(err, TtsError::EmptyText));
    }

    #[test]
    fn cue_voice_choice_and_reply_voice_speed_integrate_with_system_tts_commands() {
        for choice in CueVoiceChoice::ALL {
            let voice = TtsVoice::from_cue_choice(choice, ReplyVoiceSpeed::Normal);
            assert_eq!(voice.id, choice.id());
            // Neural/placeholder voice IDs must not be passed as `-v` to native OS `say`.
            let mac = build_speech_command(SpeechPlatform::MacOs, "Ready", &voice);
            assert!(!mac.args.iter().any(|a| a == "-v"));
        }

        let slow_voice = TtsVoice::for_system_speed(ReplyVoiceSpeed::Slower);
        assert_eq!(slow_voice.rate_percent, 92);
        let fast_voice = TtsVoice::for_system_speed(ReplyVoiceSpeed::Faster);
        assert_eq!(fast_voice.rate_percent, 108);
    }
}
