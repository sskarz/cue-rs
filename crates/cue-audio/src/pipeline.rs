//! Unified voice pipeline tying audio capture, VAD, WAV encoding, STT transcription,
//! wake-word ("Cue") stripping, and command dispatch.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::capture::{AudioCaptureSource, CaptureError};
use crate::stt::{SttConfig, SttProvider, encode_pcm16_to_wav};
use crate::vad::{VadEvent, VoiceActivityDetector};

/// Default wake word recognized at the beginning of a spoken utterance.
pub const DEFAULT_WAKE_WORD: &str = "Cue";

/// Callback invoked when a voice command is dispatched by [`VoicePipeline`].
pub type CommandCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// High-level events emitted by [`VoicePipeline`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum VoiceEvent {
    /// Pipeline is actively listening for speech.
    Listening,
    /// Voice Activity Detector detected the onset of speech.
    SpeechStarted,
    /// Utterance transcription completed (with wake-word stripping applied when matched).
    TranscriptReady {
        /// Final command/transcript text (with the wake word stripped if `wake_word_matched` is `true`).
        text: String,
        /// `true` if a configured wake word matched at the start of the utterance.
        wake_word_matched: bool,
    },
    /// Non-fatal pipeline error (capture, WAV encoding, or STT failure).
    Error(String),
}

/// Configuration for [`VoicePipeline`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoicePipelineConfig {
    /// Wake-word prefixes matched case-insensitively at the start of an utterance.
    /// Defaults to `["hey cue", "cue"]` (longest prefix checked first).
    pub wake_words: Vec<String>,
    /// When `true`, only utterances matching a wake word are dispatched to the command handler.
    pub require_wake_word_for_dispatch: bool,
    /// Poll interval used by [`VoicePipeline::run_with_sender`] when capture queue is temporarily empty.
    pub idle_poll_ms: u64,
}

impl Default for VoicePipelineConfig {
    fn default() -> Self {
        Self {
            wake_words: vec!["hey cue".to_string(), DEFAULT_WAKE_WORD.to_string()],
            require_wake_word_for_dispatch: true,
            idle_poll_ms: 10,
        }
    }
}

/// Strip a leading wake word (case-insensitive, word-boundary-safe) from `transcript`.
///
/// Returns `(stripped_command, wake_word_matched)`.
///
/// Examples:
/// - `"Cue, open calendar"` with `["cue"]` -> `("open calendar", true)`
/// - `"Hey Cue: check my email"` with `["hey cue", "cue"]` -> `("check my email", true)`
/// - `"cues are ready"` with `["cue"]` -> `("cues are ready", false)` (word boundary preserved)
pub fn strip_wake_word(transcript: &str, wake_words: &[String]) -> (String, bool) {
    let trimmed = transcript.trim();
    if trimmed.is_empty() {
        return (String::new(), false);
    }

    let lower = trimmed.to_lowercase();

    // Sort candidate wake words longest-first so `"hey cue"` matches before `"cue"`.
    let mut candidates: Vec<&str> = wake_words
        .iter()
        .map(|w| w.trim())
        .filter(|w| !w.is_empty())
        .collect();
    candidates.sort_by_key(|w| std::cmp::Reverse(w.len()));

    for candidate in candidates {
        let cand_lower = candidate.to_lowercase();
        if lower.starts_with(&cand_lower) {
            let rest_lower = &lower[cand_lower.len()..];
            // Enforce a word boundary after the wake word (end-of-string or non-alphanumeric char).
            let valid_boundary = rest_lower
                .chars()
                .next()
                .is_none_or(|c| !c.is_alphanumeric());

            if valid_boundary {
                // Map character count cleanly back to original casing slice.
                let prefix_chars = candidate.chars().count();
                let rest: String = trimmed.chars().skip(prefix_chars).collect();
                let cleaned = rest
                    .trim_start_matches(|c: char| {
                        c.is_whitespace()
                            || matches!(c, ',' | ':' | ';' | '-' | '—' | '!' | '?' | '.')
                    })
                    .trim()
                    .to_string();
                return (cleaned, true);
            }
        }
    }

    (trimmed.to_string(), false)
}

/// Unified end-to-end voice pipeline:
/// `AudioCaptureSource` -> `VoiceActivityDetector` -> WAV encoding -> `SttProvider`
/// -> wake-word ("Cue") stripping & command dispatch.
pub struct VoicePipeline<C, S> {
    capture: C,
    vad: VoiceActivityDetector,
    stt: S,
    stt_config: SttConfig,
    config: VoicePipelineConfig,
    command_handler: Option<CommandCallback>,
}

impl<C, S> VoicePipeline<C, S>
where
    C: AudioCaptureSource,
    S: SttProvider,
{
    /// Create a new [`VoicePipeline`] tying capture, VAD, and STT together.
    pub fn new(
        capture: C,
        vad: VoiceActivityDetector,
        stt: S,
        config: VoicePipelineConfig,
    ) -> Self {
        Self {
            capture,
            vad,
            stt,
            stt_config: SttConfig::default(),
            config,
            command_handler: None,
        }
    }

    /// Override the [`SttConfig`] used for transcription requests.
    pub fn with_stt_config(mut self, stt_config: SttConfig) -> Self {
        self.stt_config = stt_config;
        self
    }

    /// Attach a command dispatch callback invoked whenever a command transcript is ready.
    pub fn with_command_handler<F>(mut self, handler: F) -> Self
    where
        F: Fn(&str) + Send + Sync + 'static,
    {
        self.command_handler = Some(Arc::new(handler));
        self
    }

    /// Borrow the underlying capture source.
    pub fn capture(&self) -> &C {
        &self.capture
    }

    /// Mutably borrow the underlying capture source.
    pub fn capture_mut(&mut self) -> &mut C {
        &mut self.capture
    }

    /// Borrow the underlying STT provider.
    pub fn stt(&self) -> &S {
        &self.stt
    }

    /// Start audio capture, reset VAD state, and return [`VoiceEvent::Listening`].
    pub fn start(&mut self) -> Result<VoiceEvent, CaptureError> {
        self.vad.reset();
        self.capture.start()?;
        Ok(VoiceEvent::Listening)
    }

    /// Stop audio capture.
    pub fn stop(&mut self) -> Result<(), CaptureError> {
        self.capture.stop()
    }

    /// Poll a single audio frame from capture and advance the pipeline.
    ///
    /// Returns:
    /// - `Ok(None)` when no audio frame is currently available in the capture queue.
    /// - `Ok(Some(None))` when a frame was processed without emitting a high-level [`VoiceEvent`].
    /// - `Ok(Some(Some(event)))` when a [`VoiceEvent`] was produced.
    pub async fn step(&mut self) -> Option<Option<VoiceEvent>> {
        let frame = match self.capture.next_frame() {
            Ok(Some(frame)) => frame,
            Ok(None) => return None,
            Err(err) => return Some(Some(VoiceEvent::Error(format!("capture error: {err}")))),
        };

        match self.vad.process_frame(&frame) {
            VadEvent::Silence | VadEvent::SpeechContinue => Some(None),
            VadEvent::SpeechStart { .. } => Some(Some(VoiceEvent::SpeechStarted)),
            VadEvent::TurnEnded { utterance_pcm, .. } => {
                let sample_rate = frame.sample_rate;
                let wav_bytes = match encode_pcm16_to_wav(&utterance_pcm, sample_rate, 1) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        return Some(Some(VoiceEvent::Error(format!(
                            "WAV encoding error: {err}"
                        ))));
                    }
                };

                match self.stt.transcribe_wav(&wav_bytes, &self.stt_config).await {
                    Ok(chunk) => {
                        let (command_text, wake_word_matched) =
                            strip_wake_word(&chunk.text, &self.config.wake_words);

                        let should_dispatch = !command_text.is_empty()
                            && (wake_word_matched || !self.config.require_wake_word_for_dispatch);

                        if should_dispatch && let Some(ref handler) = self.command_handler {
                            handler(&command_text);
                        }

                        Some(Some(VoiceEvent::TranscriptReady {
                            text: command_text,
                            wake_word_matched,
                        }))
                    }
                    Err(err) => Some(Some(VoiceEvent::Error(format!("STT error: {err}")))),
                }
            }
        }
    }

    /// Run the pipeline until the capture source is completely drained (ideal for finite
    /// or mock capture streams in tests).
    pub async fn run_until_drained(&mut self) -> Vec<VoiceEvent> {
        let mut events = Vec::new();
        if !self.capture.is_running() {
            match self.start() {
                Ok(listening) => events.push(listening),
                Err(err) => {
                    events.push(VoiceEvent::Error(format!("failed to start capture: {err}")));
                    return events;
                }
            }
        }

        while let Some(maybe_event) = self.step().await {
            if let Some(event) = maybe_event {
                events.push(event);
            }
        }

        let _ = self.stop();
        events
    }

    /// Run the pipeline continuously in a live loop, sending [`VoiceEvent`]s to `tx` until
    /// `cancel` is set to `true` or the receiver is dropped.
    pub async fn run_with_sender(
        &mut self,
        tx: mpsc::UnboundedSender<VoiceEvent>,
        cancel: Arc<AtomicBool>,
    ) {
        if !self.capture.is_running() {
            match self.start() {
                Ok(listening) => {
                    if tx.send(listening).is_err() {
                        let _ = self.stop();
                        return;
                    }
                }
                Err(err) => {
                    let _ = tx.send(VoiceEvent::Error(format!("failed to start capture: {err}")));
                    return;
                }
            }
        }

        let sleep_dur = Duration::from_millis(self.config.idle_poll_ms.max(1));
        while !cancel.load(Ordering::Relaxed) {
            match self.step().await {
                Some(Some(event)) => {
                    if tx.send(event).is_err() {
                        break;
                    }
                }
                Some(None) => {}
                None => tokio::time::sleep(sleep_dur).await,
            }
        }

        let _ = self.stop();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::capture::{AudioFrame, MockAudioCapture};
    use crate::stt::{MockSttProvider, SttError, SttFuture, TranscriptChunk};
    use crate::vad::VadConfig;

    fn test_vad() -> VoiceActivityDetector {
        VoiceActivityDetector::new(VadConfig {
            sample_rate: 16_000,
            energy_threshold: 0.02,
            min_zcr: 0.005,
            max_zcr: 0.45,
            min_speech_frames: 2,
            hangover_ms: 100,
            pre_roll_ms: 40,
        })
    }

    fn build_utterance_frames() -> Vec<AudioFrame> {
        let mut frames = Vec::new();
        let mut ts = 0u64;
        // 3 frames (60 ms) of leading silence.
        for _ in 0..3 {
            frames.push(AudioFrame::silence(16_000, 20, ts));
            ts += 20;
        }
        // 4 frames (80 ms) of voiced sine-wave speech.
        for _ in 0..4 {
            frames.push(AudioFrame::sine_wave(16_000, 20, 380.0, 0.35, ts));
            ts += 20;
        }
        // 5 frames (100 ms) of trailing silence -> triggers TurnEnded.
        for _ in 0..5 {
            frames.push(AudioFrame::silence(16_000, 20, ts));
            ts += 20;
        }
        frames
    }

    #[test]
    fn strip_wake_word_handles_variants_and_word_boundaries() {
        let words = VoicePipelineConfig::default().wake_words;

        assert_eq!(
            strip_wake_word("Cue, open calendar", &words),
            ("open calendar".to_string(), true)
        );
        assert_eq!(
            strip_wake_word("  CUE: check my inbox  ", &words),
            ("check my inbox".to_string(), true)
        );
        assert_eq!(
            strip_wake_word("Hey Cue, summarize this tab", &words),
            ("summarize this tab".to_string(), true)
        );
        assert_eq!(strip_wake_word("Cue!", &words), (String::new(), true));
        // Must NOT match words that merely start with "cue" (no word boundary).
        assert_eq!(
            strip_wake_word("cues are ready", &words),
            ("cues are ready".to_string(), false)
        );
        assert_eq!(
            strip_wake_word("open calendar", &words),
            ("open calendar".to_string(), false)
        );
    }

    #[tokio::test]
    async fn full_voice_pipeline_wake_word_match_and_dispatch() {
        let capture = MockAudioCapture::from_frames(16_000, 1, build_utterance_frames());
        let stt = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "Cue, open calendar".into(),
            is_final: true,
            language: Some("en".into()),
            confidence: Some(0.97),
            duration_ms: Some(220),
        }]);

        let dispatched = Arc::new(Mutex::new(Vec::<String>::new()));
        let dispatched_clone = Arc::clone(&dispatched);

        let mut pipeline =
            VoicePipeline::new(capture, test_vad(), stt, VoicePipelineConfig::default())
                .with_command_handler(move |cmd| {
                    dispatched_clone.lock().unwrap().push(cmd.to_string());
                });

        let events = pipeline.run_until_drained().await;
        assert_eq!(
            events,
            vec![
                VoiceEvent::Listening,
                VoiceEvent::SpeechStarted,
                VoiceEvent::TranscriptReady {
                    text: "open calendar".into(),
                    wake_word_matched: true,
                },
            ]
        );

        // Verify WAV encoding actually reached the STT provider.
        assert_eq!(pipeline.stt().recorded_wav_sizes().len(), 1);
        assert!(pipeline.stt().recorded_wav_sizes()[0] > 44);

        // Verify command dispatch received the stripped command.
        assert_eq!(
            *dispatched.lock().unwrap(),
            vec!["open calendar".to_string()]
        );
    }

    #[tokio::test]
    async fn voice_pipeline_non_wake_word_transcript_not_dispatched_when_required() {
        let capture = MockAudioCapture::from_frames(16_000, 1, build_utterance_frames());
        let stt = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "what time is it".into(),
            is_final: true,
            language: Some("en".into()),
            confidence: Some(0.95),
            duration_ms: Some(200),
        }]);

        let dispatched = Arc::new(Mutex::new(Vec::<String>::new()));
        let dispatched_clone = Arc::clone(&dispatched);

        let mut pipeline =
            VoicePipeline::new(capture, test_vad(), stt, VoicePipelineConfig::default())
                .with_command_handler(move |cmd| {
                    dispatched_clone.lock().unwrap().push(cmd.to_string());
                });

        let events = pipeline.run_until_drained().await;
        assert_eq!(
            events,
            vec![
                VoiceEvent::Listening,
                VoiceEvent::SpeechStarted,
                VoiceEvent::TranscriptReady {
                    text: "what time is it".into(),
                    wake_word_matched: false,
                },
            ]
        );
        assert!(dispatched.lock().unwrap().is_empty());
    }

    struct FailingStt;

    impl SttProvider for FailingStt {
        fn name(&self) -> &str {
            "failing-stt"
        }

        fn transcribe_wav<'a>(
            &'a self,
            _wav_bytes: &'a [u8],
            _config: &'a SttConfig,
        ) -> SttFuture<'a, TranscriptChunk> {
            Box::pin(async { Err(SttError::MissingApiKey) })
        }
    }

    #[tokio::test]
    async fn voice_pipeline_emits_error_on_stt_failure() {
        let capture = MockAudioCapture::from_frames(16_000, 1, build_utterance_frames());
        let mut pipeline = VoicePipeline::new(
            capture,
            test_vad(),
            FailingStt,
            VoicePipelineConfig::default(),
        );

        let events = pipeline.run_until_drained().await;
        assert_eq!(events.len(), 3);
        assert_eq!(events[0], VoiceEvent::Listening);
        assert_eq!(events[1], VoiceEvent::SpeechStarted);
        assert!(matches!(events[2], VoiceEvent::Error(ref msg) if msg.contains("STT error")));
    }
}
