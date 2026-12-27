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
            "default" | "system" | "alloy" | "echo" | "fable" | "onyx" | "nova" | "shimmer"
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
    /// Any currently playing utterance is cancelled before starting the new one.
    pub fn speak(&self, text: &str, voice: &TtsVoice) -> Result<(), TtsError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(TtsError::EmptyText);
        }

        // Cancel any in-flight utterance first so speech never overlaps.
        self.stop()?;

        let child = if let Some(ref custom) = self.custom_command {
            spawn_spec(custom)?
        } else {
            spawn_native_speech(trimmed, voice)?
        };

        let mut guard = self
            .active_child
            .lock()
            .expect("SystemTts active_child mutex poisoned");
        *guard = Some(child);
        Ok(())
    }

    /// Immediately stop/cancel any currently playing OS speech process and reap it.
    pub fn stop(&self) -> Result<(), TtsError> {
        let mut guard = self
            .active_child
            .lock()
            .expect("SystemTts active_child mutex poisoned");
        if let Some(mut child) = guard.take() {
            if child.try_wait().ok().flatten().is_none() {
                let _ = child.kill();
            }
            let _ = child.wait();
        }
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
        let espeak = build_speech_command(SpeechPlatform::LinuxEspeak, text, voice);
        match spawn_spec(&espeak) {
            Ok(child) => Ok(child),
            Err(_) => {
                let spd = build_speech_command(SpeechPlatform::LinuxSpdSay, text, voice);
                spawn_spec(&spd)
            }
        }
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
        assert_eq!(mac_default.args, vec!["-r", "175", "Hello Cue"]);

        let mac_custom = build_speech_command(SpeechPlatform::MacOs, "Hello Cue", &custom_voice);
        assert_eq!(mac_custom.program, "say");
        assert_eq!(
            mac_custom.args,
            vec!["-v", "Samantha", "-r", "210", "Hello Cue"]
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
        assert_eq!(espeak.args, vec!["-s", "175", "All done"]);

        let spd = build_speech_command(SpeechPlatform::LinuxSpdSay, "All done", &custom_voice);
        assert_eq!(spd.program, "spd-say");
        assert_eq!(spd.args, vec!["-r", "20", "-t", "Samantha", "All done"]);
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
}
