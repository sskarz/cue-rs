//! Pluggable Text-to-Speech (TTS) trait, voice configuration, and deterministic mock provider.

use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use thiserror::Error;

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
