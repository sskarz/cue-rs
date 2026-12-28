//! Unified voice pipeline tying audio capture, VAD, WAV encoding, STT transcription,
//! wake-word ("Cue") stripping, and command dispatch.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tracing::warn;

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
    candidates.sort_by_key(|w| std::cmp::Reverse(w.chars().count()));

    for candidate in candidates {
        let cand_lower = candidate.to_lowercase();
        if !lower.starts_with(&cand_lower) {
            continue;
        }
        let rest_lower = &lower[cand_lower.len()..];
        // Enforce a word boundary after the wake word: end-of-string, or a non-alphanumeric
        // character that is not an apostrophe glued to a following word (e.g. "cue's").
        let mut rest_chars = rest_lower.chars();
        let next = rest_chars.next();
        let after_next = rest_chars.next();
        let valid_boundary = match next {
            None => true,
            Some(c) if c.is_alphanumeric() => false,
            Some('\'') | Some('\u{2019}') => !after_next.is_some_and(|c| c.is_alphanumeric()),
            Some(_) => true,
        };
        if !valid_boundary {
            continue;
        }

        // Map the matched lowercased prefix back to a count of original characters so
        // case-folding expansions (e.g. Turkish `İ`) do not slice the command incorrectly.
        let mut orig_prefix = String::new();
        let mut prefix_chars = 0usize;
        for ch in trimmed.chars() {
            if orig_prefix.len() >= cand_lower.len() {
                break;
            }
            orig_prefix.extend(ch.to_lowercase());
            prefix_chars += 1;
        }
        if orig_prefix != cand_lower {
            continue;
        }

        let rest: String = trimmed.chars().skip(prefix_chars).collect();
        let cleaned = rest
            .trim_start_matches(|c: char| {
                c.is_whitespace()
                    || matches!(c, ',' | ':' | ';' | '-' | '—' | '–' | '!' | '?' | '.')
            })
            .trim()
            .to_string();
        return (cleaned, true);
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
                Some(Some(
                    self.process_utterance(utterance_pcm, sample_rate).await,
                ))
            }
        }
    }

    async fn process_utterance(&mut self, utterance_pcm: Vec<i16>, sample_rate: u32) -> VoiceEvent {
        let wav_bytes = match encode_pcm16_to_wav(&utterance_pcm, sample_rate, 1) {
            Ok(bytes) => bytes,
            Err(err) => return VoiceEvent::Error(format!("WAV encoding error: {err}")),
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

                VoiceEvent::TranscriptReady {
                    text: command_text,
                    wake_word_matched,
                }
            }
            Err(err) => VoiceEvent::Error(format!("STT error: {err}")),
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
                let capture_failure = matches!(
                    &event,
                    VoiceEvent::Error(msg) if msg.starts_with("capture error:")
                );
                events.push(event);
                if capture_failure {
                    break;
                }
            }
        }

        if let Some(VadEvent::TurnEnded { utterance_pcm, .. }) = self.vad.flush() {
            let sample_rate = self.capture.sample_rate();
            events.push(self.process_utterance(utterance_pcm, sample_rate).await);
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
                    let capture_failure = matches!(
                        &event,
                        VoiceEvent::Error(msg) if msg.starts_with("capture error:")
                    );
                    if tx.send(event).is_err() {
                        break;
                    }
                    if capture_failure {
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

/// Emitted by [`ContinuousWakeListener`] when a completed speech turn matches a configured
/// wake word (such as `"Cue"` or `"Hey Cue"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WakeTrigger {
    /// Command text with the leading wake word stripped (may be empty if only the wake word was spoken).
    pub command: String,
    /// Original trimmed transcript produced by the [`SttProvider`] prior to wake-word stripping.
    pub full_transcript: String,
}

/// Configuration for [`ContinuousWakeListener`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WakeListenerConfig {
    /// Wake-word prefixes matched case-insensitively at the start of a spoken turn.
    /// Defaults to `["hey cue", "cue"]`.
    pub wake_words: Vec<String>,
    /// Sleep duration in milliseconds when the capture queue has no pending frames.
    /// Keeps idle CPU usage near zero while continuously monitoring for speech.
    pub idle_sleep_ms: u64,
    /// Maximum consecutive frames processed before yielding back to the async runtime.
    pub max_frames_per_tick: usize,
}

impl Default for WakeListenerConfig {
    fn default() -> Self {
        Self {
            wake_words: vec!["hey cue".to_string(), DEFAULT_WAKE_WORD.to_string()],
            idle_sleep_ms: 20,
            max_frames_per_tick: 16,
        }
    }
}

/// Low-CPU continuous wake-word listener.
///
/// Streams audio frames from an [`AudioCaptureSource`] through [`VoiceActivityDetector`]
/// without touching [`SttProvider`] during silence or ongoing speech. Only when VAD detects
/// a completed speech turn ([`VadEvent::TurnEnded`]) does it encode WAV and invoke STT,
/// emitting a [`WakeTrigger`] when the wake word (`"Cue"`) matches.
pub struct ContinuousWakeListener<C, S> {
    capture: C,
    vad: VoiceActivityDetector,
    stt: S,
    stt_config: SttConfig,
    config: WakeListenerConfig,
    stt_invocations: u64,
}

impl<C, S> ContinuousWakeListener<C, S>
where
    C: AudioCaptureSource,
    S: SttProvider,
{
    /// Create a new [`ContinuousWakeListener`].
    pub fn new(capture: C, vad: VoiceActivityDetector, stt: S, config: WakeListenerConfig) -> Self {
        Self {
            capture,
            vad,
            stt,
            stt_config: SttConfig::default(),
            config,
            stt_invocations: 0,
        }
    }

    /// Override the [`SttConfig`] used when transcribing completed speech turns.
    pub fn with_stt_config(mut self, stt_config: SttConfig) -> Self {
        self.stt_config = stt_config;
        self
    }

    /// Borrow the underlying audio capture source.
    pub fn capture(&self) -> &C {
        &self.capture
    }

    /// Mutably borrow the underlying audio capture source.
    pub fn capture_mut(&mut self) -> &mut C {
        &mut self.capture
    }

    /// Borrow the underlying STT provider.
    pub fn stt(&self) -> &S {
        &self.stt
    }

    /// Number of times [`SttProvider`] has been invoked (incremented only on VAD turn completion).
    pub fn stt_invocations(&self) -> u64 {
        self.stt_invocations
    }

    /// Reset VAD state and start the underlying audio capture source.
    pub fn start(&mut self) -> Result<(), CaptureError> {
        self.vad.reset();
        self.capture.start()
    }

    /// Stop the underlying audio capture source.
    pub fn stop(&mut self) -> Result<(), CaptureError> {
        self.capture.stop()
    }

    /// Poll a single frame from capture and advance VAD/STT state.
    ///
    /// Returns:
    /// - `None` when no frame is currently queued (caller should sleep for `idle_sleep_ms`).
    /// - `Some(Ok(None))` when a frame was processed without triggering a wake match.
    /// - `Some(Ok(Some(trigger)))` when a completed turn matched a wake word.
    /// - `Some(Err(message))` on a non-fatal capture, WAV encoding, or STT error.
    pub async fn step(&mut self) -> Option<Result<Option<WakeTrigger>, String>> {
        let frame = match self.capture.next_frame() {
            Ok(Some(frame)) => frame,
            Ok(None) => return None,
            Err(err) => return Some(Err(format!("capture error: {err}"))),
        };

        match self.vad.process_frame(&frame) {
            VadEvent::Silence | VadEvent::SpeechStart { .. } | VadEvent::SpeechContinue => {
                Some(Ok(None))
            }
            VadEvent::TurnEnded { utterance_pcm, .. } => {
                self.transcribe_utterance(&utterance_pcm, frame.sample_rate)
                    .await
            }
        }
    }

    async fn transcribe_utterance(
        &mut self,
        utterance_pcm: &[i16],
        sample_rate: u32,
    ) -> Option<Result<Option<WakeTrigger>, String>> {
        let wav_bytes = match encode_pcm16_to_wav(utterance_pcm, sample_rate, 1) {
            Ok(bytes) => bytes,
            Err(err) => return Some(Err(format!("WAV encoding error: {err}"))),
        };

        self.stt_invocations = self.stt_invocations.saturating_add(1);
        match self.stt.transcribe_wav(&wav_bytes, &self.stt_config).await {
            Ok(chunk) => {
                let full_transcript = chunk.text.trim().to_string();
                let (command, matched) = strip_wake_word(&full_transcript, &self.config.wake_words);
                if matched {
                    Some(Ok(Some(WakeTrigger {
                        command,
                        full_transcript,
                    })))
                } else {
                    Some(Ok(None))
                }
            }
            Err(err) => Some(Err(format!("STT error: {err}"))),
        }
    }

    /// Drain all currently queued frames from capture and return every emitted [`WakeTrigger`].
    pub async fn run_until_drained(&mut self) -> Vec<WakeTrigger> {
        let mut triggers = Vec::new();
        if !self.capture.is_running()
            && let Err(err) = self.start()
        {
            warn!(error = %err, "ContinuousWakeListener failed to start capture");
            return triggers;
        }

        while let Some(result) = self.step().await {
            match result {
                Ok(Some(trigger)) => triggers.push(trigger),
                Ok(None) => {}
                Err(msg) => {
                    let capture_failure = msg.starts_with("capture error:");
                    warn!("ContinuousWakeListener step error: {msg}");
                    if capture_failure {
                        break;
                    }
                }
            }
        }

        if let Some(VadEvent::TurnEnded { utterance_pcm, .. }) = self.vad.flush() {
            let sample_rate = self.capture.sample_rate();
            match self.transcribe_utterance(&utterance_pcm, sample_rate).await {
                Some(Ok(Some(trigger))) => triggers.push(trigger),
                Some(Ok(None)) | None => {}
                Some(Err(msg)) => warn!("ContinuousWakeListener flush error: {msg}"),
            }
        }

        let _ = self.stop();
        triggers
    }

    /// Run the continuous low-CPU wake-word loop, sending matched [`WakeTrigger`]s on `tx`
    /// until `cancel` is set to `true` or the receiver is dropped.
    pub async fn run(&mut self, tx: mpsc::UnboundedSender<WakeTrigger>, cancel: Arc<AtomicBool>) {
        if !self.capture.is_running()
            && let Err(err) = self.start()
        {
            warn!(error = %err, "ContinuousWakeListener failed to start capture");
            return;
        }

        let idle_sleep = Duration::from_millis(self.config.idle_sleep_ms.max(1));
        let max_per_tick = self.config.max_frames_per_tick.max(1);

        while !cancel.load(Ordering::Relaxed) {
            let mut processed = 0usize;
            let mut hit_empty = false;

            while processed < max_per_tick && !cancel.load(Ordering::Relaxed) {
                match self.step().await {
                    Some(Ok(Some(trigger))) => {
                        processed += 1;
                        if tx.send(trigger).is_err() {
                            let _ = self.stop();
                            return;
                        }
                    }
                    Some(Ok(None)) => {
                        processed += 1;
                    }
                    Some(Err(msg)) => {
                        warn!("ContinuousWakeListener error: {msg}");
                        if msg.starts_with("capture error:") {
                            let _ = self.stop();
                            return;
                        }
                        hit_empty = true;
                        break;
                    }
                    None => {
                        hit_empty = true;
                        break;
                    }
                }
            }

            if hit_empty {
                tokio::time::sleep(idle_sleep).await;
            } else {
                tokio::task::yield_now().await;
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

    fn build_two_turn_frames() -> Vec<AudioFrame> {
        let mut frames = Vec::new();
        let mut ts = 0u64;

        // Turn 1: silence -> speech -> hangover silence
        for _ in 0..3 {
            frames.push(AudioFrame::silence(16_000, 20, ts));
            ts += 20;
        }
        for _ in 0..4 {
            frames.push(AudioFrame::sine_wave(16_000, 20, 380.0, 0.35, ts));
            ts += 20;
        }
        for _ in 0..5 {
            frames.push(AudioFrame::silence(16_000, 20, ts));
            ts += 20;
        }

        // Turn 2: silence -> speech -> hangover silence
        for _ in 0..2 {
            frames.push(AudioFrame::silence(16_000, 20, ts));
            ts += 20;
        }
        for _ in 0..4 {
            frames.push(AudioFrame::sine_wave(16_000, 20, 420.0, 0.35, ts));
            ts += 20;
        }
        for _ in 0..5 {
            frames.push(AudioFrame::silence(16_000, 20, ts));
            ts += 20;
        }

        frames
    }

    #[tokio::test]
    async fn continuous_wake_listener_skips_stt_during_silence() {
        let silence_frames: Vec<AudioFrame> = (0..30)
            .map(|i| AudioFrame::silence(16_000, 20, i * 20))
            .collect();
        let capture = MockAudioCapture::from_frames(16_000, 1, silence_frames);
        let stt = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "Cue, should never run".into(),
            is_final: true,
            language: Some("en".into()),
            confidence: Some(1.0),
            duration_ms: Some(100),
        }]);

        let mut listener =
            ContinuousWakeListener::new(capture, test_vad(), stt, WakeListenerConfig::default());
        let triggers = listener.run_until_drained().await;
        assert!(triggers.is_empty());
        assert_eq!(listener.stt_invocations(), 0);
        assert!(listener.stt().recorded_wav_sizes().is_empty());
    }

    #[tokio::test]
    async fn continuous_wake_listener_emits_trigger_only_on_wake_word_match() {
        let capture = MockAudioCapture::from_frames(16_000, 1, build_two_turn_frames());
        let stt = MockSttProvider::with_responses(vec![
            TranscriptChunk {
                text: "just talking to myself".into(),
                is_final: true,
                language: Some("en".into()),
                confidence: Some(0.95),
                duration_ms: Some(200),
            },
            TranscriptChunk {
                text: "Cue, open terminal".into(),
                is_final: true,
                language: Some("en".into()),
                confidence: Some(0.98),
                duration_ms: Some(220),
            },
        ]);

        let mut listener =
            ContinuousWakeListener::new(capture, test_vad(), stt, WakeListenerConfig::default());
        let triggers = listener.run_until_drained().await;

        // Both completed speech turns invoked STT, but only the wake-word turn emitted a trigger.
        assert_eq!(listener.stt_invocations(), 2);
        assert_eq!(listener.stt().recorded_wav_sizes().len(), 2);
        assert_eq!(
            triggers,
            vec![WakeTrigger {
                command: "open terminal".into(),
                full_transcript: "Cue, open terminal".into(),
            }]
        );
    }

    #[tokio::test]
    async fn continuous_wake_listener_async_run_loop_cancels_cleanly() {
        let capture = MockAudioCapture::from_frames(16_000, 1, build_utterance_frames());
        let stt = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "Hey Cue, check my calendar".into(),
            is_final: true,
            language: Some("en".into()),
            confidence: Some(0.99),
            duration_ms: Some(220),
        }]);

        let mut listener = ContinuousWakeListener::new(
            capture,
            test_vad(),
            stt,
            WakeListenerConfig {
                idle_sleep_ms: 5,
                ..WakeListenerConfig::default()
            },
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);

        let handle = tokio::spawn(async move {
            listener.run(tx, cancel_bg).await;
            listener.stt_invocations()
        });

        let trigger = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("timed out waiting for WakeTrigger")
            .expect("channel closed unexpectedly");
        assert_eq!(
            trigger,
            WakeTrigger {
                command: "check my calendar".into(),
                full_transcript: "Hey Cue, check my calendar".into(),
            }
        );

        cancel.store(true, Ordering::Relaxed);
        let invocations = handle.await.expect("listener task panicked");
        assert_eq!(invocations, 1);
    }

    #[test]
    fn strip_wake_word_rejects_possessives_and_handles_unicode_case_folding() {
        let words = VoicePipelineConfig::default().wake_words;
        assert_eq!(
            strip_wake_word("cue's open calendar", &words),
            ("cue's open calendar".to_string(), false)
        );
        assert_eq!(
            strip_wake_word("Cues are ready", &words),
            ("Cues are ready".to_string(), false)
        );
        assert_eq!(
            strip_wake_word("Cue – open maps", &words),
            ("open maps".to_string(), true)
        );

        // Non-ASCII wake word whose lowercase expands in character count must not slice the
        // command at the wrong offset.
        let unicode_words = vec!["İstanbul".to_string()];
        assert_eq!(
            strip_wake_word("İstanbul, open maps", &unicode_words),
            ("open maps".to_string(), true)
        );
        assert_eq!(
            strip_wake_word("İstanbul's harbor", &unicode_words),
            ("İstanbul's harbor".to_string(), false)
        );
    }

    #[tokio::test]
    async fn voice_pipeline_flushes_final_short_utterance_without_hangover() {
        let mut frames = Vec::new();
        let mut ts = 0u64;
        for _ in 0..3 {
            frames.push(AudioFrame::silence(16_000, 20, ts));
            ts += 20;
        }
        // Single speech frame (pending, below min_speech_frames) with no trailing silence.
        frames.push(AudioFrame::sine_wave(16_000, 20, 380.0, 0.35, ts));

        let capture = MockAudioCapture::from_frames(16_000, 1, frames);
        let stt = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "Cue, final".into(),
            is_final: true,
            language: None,
            confidence: None,
            duration_ms: None,
        }]);
        let mut pipeline =
            VoicePipeline::new(capture, test_vad(), stt, VoicePipelineConfig::default());
        let events = pipeline.run_until_drained().await;
        assert_eq!(
            events,
            vec![
                VoiceEvent::Listening,
                VoiceEvent::TranscriptReady {
                    text: "final".into(),
                    wake_word_matched: true,
                },
            ]
        );
    }

    #[tokio::test]
    async fn continuous_wake_listener_flushes_trailing_short_speech() {
        let mut frames = Vec::new();
        let mut ts = 0u64;
        for _ in 0..3 {
            frames.push(AudioFrame::silence(16_000, 20, ts));
            ts += 20;
        }
        frames.push(AudioFrame::sine_wave(16_000, 20, 380.0, 0.35, ts));

        let capture = MockAudioCapture::from_frames(16_000, 1, frames);
        let stt = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "Cue, open notes".into(),
            is_final: true,
            language: None,
            confidence: None,
            duration_ms: None,
        }]);
        let mut listener =
            ContinuousWakeListener::new(capture, test_vad(), stt, WakeListenerConfig::default());
        let triggers = listener.run_until_drained().await;
        assert_eq!(
            triggers,
            vec![WakeTrigger {
                command: "open notes".into(),
                full_transcript: "Cue, open notes".into(),
            }]
        );
    }

    struct BrokenCapture;

    impl AudioCaptureSource for BrokenCapture {
        fn sample_rate(&self) -> u32 {
            16_000
        }
        fn channels(&self) -> u16 {
            1
        }
        fn start(&mut self) -> Result<(), CaptureError> {
            Ok(())
        }
        fn stop(&mut self) -> Result<(), CaptureError> {
            Ok(())
        }
        fn is_running(&self) -> bool {
            false
        }
        fn next_frame(&mut self) -> Result<Option<AudioFrame>, CaptureError> {
            Err(CaptureError::Backend("microphone unplugged".into()))
        }
    }

    #[tokio::test]
    async fn voice_pipeline_stops_on_persistent_capture_error() {
        let stt = MockSttProvider::default();
        let mut pipeline = VoicePipeline::new(
            BrokenCapture,
            test_vad(),
            stt,
            VoicePipelineConfig::default(),
        );
        let events = tokio::time::timeout(Duration::from_secs(2), pipeline.run_until_drained())
            .await
            .expect("pipeline should terminate on capture failure");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0], VoiceEvent::Listening);
        assert!(
            matches!(events[1], VoiceEvent::Error(ref msg) if msg.contains("microphone unplugged"))
        );

        let stt = MockSttProvider::default();
        let mut listener = ContinuousWakeListener::new(
            BrokenCapture,
            test_vad(),
            stt,
            WakeListenerConfig::default(),
        );
        let triggers = tokio::time::timeout(Duration::from_secs(2), listener.run_until_drained())
            .await
            .expect("listener should terminate on capture failure");
        assert!(triggers.is_empty());
    }
}
