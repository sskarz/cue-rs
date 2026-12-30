//! Pure-Rust real-time Voice Activity Detector (VAD) using RMS energy, zero-crossing rate,
//! pre-speech ring buffering, and turn-end hangover timing.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::capture::{AudioFrame, PcmRingBuffer, pcm_rms, pcm_zero_crossing_rate};
use crate::silero_vad::{CappedHysteresisRmsVad, SileroVadController};

/// Configuration parameters for [`VoiceActivityDetector`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VadConfig {
    /// Expected mono sample rate in Hz (default: `16_000`).
    pub sample_rate: u32,
    /// Minimum normalized RMS energy (`0.0..=1.0`) for a frame to be considered speech.
    pub energy_threshold: f32,
    /// Minimum zero-crossing rate (`0.0..=1.0`) to reject DC offset / rumble.
    pub min_zcr: f32,
    /// Maximum zero-crossing rate (`0.0..=1.0`) to reject broadband hiss / static.
    pub max_zcr: f32,
    /// Number of consecutive active frames required before emitting [`VadEvent::SpeechStart`].
    pub min_speech_frames: usize,
    /// Trailing silence duration in milliseconds before emitting [`VadEvent::TurnEnded`].
    pub hangover_ms: u64,
    /// Pre-speech ring buffer duration in milliseconds preserved ahead of [`VadEvent::SpeechStart`].
    pub pre_roll_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            energy_threshold: 0.015,
            min_zcr: 0.005,
            max_zcr: 0.45,
            min_speech_frames: 2,
            hangover_ms: 600,
            pre_roll_ms: 300,
        }
    }
}

/// Real-time events emitted by [`VoiceActivityDetector::process_frame`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VadEvent {
    /// Speech onset detected; carries pre-roll PCM captured just before speech started.
    SpeechStart { pre_roll_pcm: Vec<i16> },
    /// Ongoing speech (or brief pause within hangover window).
    SpeechContinue,
    /// End of spoken turn after the hangover silence timer elapsed.
    TurnEnded {
        /// Complete mono 16-bit PCM utterance (pre-roll + speech + hangover tail).
        utterance_pcm: Vec<i16>,
        /// Approximate utterance duration in milliseconds.
        duration_ms: u64,
    },
    /// No active speech.
    Silence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VadState {
    Idle,
    PendingSpeech,
    Speaking,
}

/// Pure-Rust streaming Voice Activity Detector, optionally fused with neural [`SileroVadController`].
#[derive(Debug)]
pub struct VoiceActivityDetector {
    config: VadConfig,
    pre_roll: PcmRingBuffer,
    state: VadState,
    pending_frames: usize,
    pending_pcm: Vec<i16>,
    utterance_pcm: Vec<i16>,
    hangover_elapsed_ms: u64,
    last_sample_rate: u32,
    silero: Option<Arc<SileroVadController>>,
    fused_rms: CappedHysteresisRmsVad,
}

impl VoiceActivityDetector {
    /// Create a new VAD instance with the given configuration.
    pub fn new(config: VadConfig) -> Self {
        let pre_roll = PcmRingBuffer::for_duration_ms(config.sample_rate, 1, config.pre_roll_ms);
        let last_sample_rate = config.sample_rate.max(1);
        let hangover_secs = (config.hangover_ms as f64 / 1000.0).max(0.1);
        Self {
            config,
            pre_roll,
            state: VadState::Idle,
            pending_frames: 0,
            pending_pcm: Vec::new(),
            utterance_pcm: Vec::new(),
            hangover_elapsed_ms: 0,
            last_sample_rate,
            silero: None,
            fused_rms: CappedHysteresisRmsVad::new(0.002, hangover_secs),
        }
    }

    /// Create a new VAD instance with [`VadConfig::default`].
    pub fn with_default_config() -> Self {
        Self::new(VadConfig::default())
    }

    /// Attach a [`SileroVadController`] for fused neural + capped-hysteresis RMS speech detection.
    pub fn with_silero(mut self, silero: Arc<SileroVadController>) -> Self {
        self.silero = Some(silero);
        self
    }

    /// Returns `true` when an attached [`SileroVadController`] is ready for the real-time audio tap.
    pub fn uses_silero(&self) -> bool {
        self.silero
            .as_ref()
            .is_some_and(|s| s.is_ready_for_audio_tap())
    }

    /// Returns `true` when the attached [`SileroVadController`] is running the native neural CoreML model.
    pub fn uses_neural_silero(&self) -> bool {
        self.silero
            .as_ref()
            .is_some_and(|s| s.uses_neural_backend())
    }

    /// Borrow the active VAD configuration.
    pub fn config(&self) -> &VadConfig {
        &self.config
    }

    /// Returns `true` while the detector is actively in a spoken turn.
    pub fn is_speaking(&self) -> bool {
        self.state == VadState::Speaking
    }

    /// Reset internal detector state and clear buffers.
    pub fn reset(&mut self) {
        self.pre_roll.clear();
        self.state = VadState::Idle;
        self.pending_frames = 0;
        self.pending_pcm.clear();
        self.utterance_pcm.clear();
        self.hangover_elapsed_ms = 0;
        self.last_sample_rate = self.config.sample_rate.max(1);
        self.fused_rms.reset();
        if let Some(silero) = &self.silero {
            silero.reset_stream_state();
        }
    }

    /// Flush the in-progress speech turn at the end of a capture stream.
    ///
    /// Returns [`VadEvent::TurnEnded`] with the accumulated utterance when the detector was
    /// speaking or had a pending short utterance (so short commands shorter than
    /// `min_speech_frames` are not clipped when capture ends), otherwise `None`.
    pub fn flush(&mut self) -> Option<VadEvent> {
        let sample_rate = u64::from(self.last_sample_rate.max(1));
        let utterance_pcm = match self.state {
            VadState::Idle => Vec::new(),
            VadState::Speaking => std::mem::take(&mut self.utterance_pcm),
            VadState::PendingSpeech => {
                let mut pcm = self.pre_roll.drain();
                pcm.extend_from_slice(&self.pending_pcm);
                pcm
            }
        };
        self.state = VadState::Idle;
        self.pending_frames = 0;
        self.pending_pcm.clear();
        self.utterance_pcm.clear();
        self.hangover_elapsed_ms = 0;
        if utterance_pcm.is_empty() {
            return None;
        }
        let duration_ms = ((utterance_pcm.len() as u64) * 1000) / sample_rate;
        Some(VadEvent::TurnEnded {
            utterance_pcm,
            duration_ms,
        })
    }

    /// Classify a mono 16-bit PCM frame as speech or non-speech using RMS energy and ZCR.
    pub fn is_speech_samples(&self, mono: &[i16]) -> bool {
        if mono.is_empty() {
            return false;
        }
        let rms = pcm_rms(mono);
        if rms < self.config.energy_threshold {
            return false;
        }
        let zcr = pcm_zero_crossing_rate(mono);
        zcr >= self.config.min_zcr && zcr <= self.config.max_zcr
    }

    /// Process a single [`AudioFrame`] and return the resulting [`VadEvent`].
    pub fn process_frame(&mut self, frame: &AudioFrame) -> VadEvent {
        let mono = frame.mono_samples();
        let frame_ms = frame.duration_ms().max(1);
        let frame_sample_rate = frame.sample_rate.max(1);
        self.last_sample_rate = frame_sample_rate;
        let is_speech =
            if let Some(silero) = self.silero.as_ref().filter(|s| s.is_ready_for_audio_tap()) {
                let float_16k = pcm_i16_to_float_16k(&mono, frame_sample_rate);
                let _ = silero.push_audio_float_16k(&float_16k);
                let rms = pcm_rms(&mono);
                let now_secs = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0);
                let verdict =
                    self.fused_rms
                        .evaluate_rms(rms, now_secs, Some(silero.latest_snapshot()));
                verdict.is_speech
            } else {
                self.is_speech_samples(&mono)
            };
        let min_frames = self.config.min_speech_frames.max(1);

        match self.state {
            VadState::Idle => {
                if is_speech {
                    self.pending_frames = 1;
                    self.pending_pcm.clear();
                    self.pending_pcm.extend_from_slice(&mono);
                    if self.pending_frames >= min_frames {
                        self.promote_to_speaking()
                    } else {
                        self.state = VadState::PendingSpeech;
                        VadEvent::Silence
                    }
                } else {
                    self.pre_roll.push(&mono);
                    VadEvent::Silence
                }
            }
            VadState::PendingSpeech => {
                if is_speech {
                    self.pending_frames += 1;
                    self.pending_pcm.extend_from_slice(&mono);
                    if self.pending_frames >= min_frames {
                        self.promote_to_speaking()
                    } else {
                        VadEvent::Silence
                    }
                } else {
                    // False positive transient: fold pending audio into pre-roll and return to idle.
                    self.pre_roll.push(&self.pending_pcm);
                    self.pre_roll.push(&mono);
                    self.pending_pcm.clear();
                    self.pending_frames = 0;
                    self.state = VadState::Idle;
                    VadEvent::Silence
                }
            }
            VadState::Speaking => {
                self.utterance_pcm.extend_from_slice(&mono);
                if is_speech {
                    self.hangover_elapsed_ms = 0;
                    VadEvent::SpeechContinue
                } else {
                    self.hangover_elapsed_ms = self.hangover_elapsed_ms.saturating_add(frame_ms);
                    if self.hangover_elapsed_ms >= self.config.hangover_ms {
                        let utterance_pcm = std::mem::take(&mut self.utterance_pcm);
                        let sr = u64::from(frame_sample_rate);
                        let duration_ms = ((utterance_pcm.len() as u64) * 1000) / sr;
                        self.state = VadState::Idle;
                        self.hangover_elapsed_ms = 0;
                        VadEvent::TurnEnded {
                            utterance_pcm,
                            duration_ms,
                        }
                    } else {
                        VadEvent::SpeechContinue
                    }
                }
            }
        }
    }

    fn promote_to_speaking(&mut self) -> VadEvent {
        let pre_roll_pcm = self.pre_roll.drain();
        self.utterance_pcm.clear();
        self.utterance_pcm.extend_from_slice(&pre_roll_pcm);
        self.utterance_pcm.extend_from_slice(&self.pending_pcm);
        self.pending_pcm.clear();
        self.pending_frames = 0;
        self.hangover_elapsed_ms = 0;
        self.state = VadState::Speaking;
        VadEvent::SpeechStart { pre_roll_pcm }
    }
}

/// Convert mono 16-bit PCM at `sample_rate` to normalized 16 kHz mono Float32 for Silero VAD.
fn pcm_i16_to_float_16k(mono: &[i16], sample_rate: u32) -> Vec<f32> {
    if mono.is_empty() {
        return Vec::new();
    }
    if sample_rate == 16_000 || sample_rate == 0 {
        return mono.iter().map(|&s| f32::from(s) / 32_768.0).collect();
    }
    let out_len = (((mono.len() as u64) * 16_000) / u64::from(sample_rate)).max(1) as usize;
    let ratio = (mono.len() as f64) / (out_len as f64);
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = (src_pos.floor() as usize).min(mono.len() - 1);
        let next = (idx + 1).min(mono.len() - 1);
        let frac = (src_pos - idx as f64) as f32;
        let s0 = f32::from(mono[idx]) / 32_768.0;
        let s1 = f32::from(mono[next]) / 32_768.0;
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> VadConfig {
        VadConfig {
            sample_rate: 16_000,
            energy_threshold: 0.02,
            min_zcr: 0.005,
            max_zcr: 0.45,
            min_speech_frames: 2,
            hangover_ms: 100,
            pre_roll_ms: 60,
        }
    }

    #[test]
    fn silence_stream_never_triggers_speech() {
        let mut vad = VoiceActivityDetector::new(test_config());
        for i in 0..20 {
            let frame = AudioFrame::silence(16_000, 20, i * 20);
            assert_eq!(vad.process_frame(&frame), VadEvent::Silence);
            assert!(!vad.is_speaking());
        }
    }

    #[test]
    fn synthetic_sine_speech_triggers_start_continue_and_turn_end() {
        let mut vad = VoiceActivityDetector::new(test_config());
        let mut ts = 0u64;

        // 4 frames (80ms) of silence -> fills 60ms pre-roll buffer (960 samples).
        for _ in 0..4 {
            let frame = AudioFrame::silence(16_000, 20, ts);
            assert_eq!(vad.process_frame(&frame), VadEvent::Silence);
            ts += 20;
        }

        // 1st speech frame -> pending (min_speech_frames = 2).
        let speech1 = AudioFrame::sine_wave(16_000, 20, 350.0, 0.3, ts);
        assert_eq!(vad.process_frame(&speech1), VadEvent::Silence);
        ts += 20;

        // 2nd speech frame -> SpeechStart with 60ms pre-roll (960 samples).
        let speech2 = AudioFrame::sine_wave(16_000, 20, 350.0, 0.3, ts);
        match vad.process_frame(&speech2) {
            VadEvent::SpeechStart { pre_roll_pcm } => {
                assert_eq!(pre_roll_pcm.len(), 960);
            }
            other => panic!("expected SpeechStart, got {other:?}"),
        }
        assert!(vad.is_speaking());
        ts += 20;

        // 3 more speech frames -> SpeechContinue.
        for _ in 0..3 {
            let speech = AudioFrame::sine_wave(16_000, 20, 420.0, 0.35, ts);
            assert_eq!(vad.process_frame(&speech), VadEvent::SpeechContinue);
            ts += 20;
        }

        // 4 frames (80ms) of trailing silence -> still within 100ms hangover.
        for _ in 0..4 {
            let silence = AudioFrame::silence(16_000, 20, ts);
            assert_eq!(vad.process_frame(&silence), VadEvent::SpeechContinue);
            ts += 20;
        }

        // 5th silence frame hits 100ms hangover -> TurnEnded.
        let final_silence = AudioFrame::silence(16_000, 20, ts);
        match vad.process_frame(&final_silence) {
            VadEvent::TurnEnded {
                utterance_pcm,
                duration_ms,
            } => {
                // 60ms pre-roll + 5*20ms speech + 5*20ms hangover = 260ms (4160 samples).
                assert_eq!(utterance_pcm.len(), 4_160);
                assert_eq!(duration_ms, 260);
            }
            other => panic!("expected TurnEnded, got {other:?}"),
        }
        assert!(!vad.is_speaking());
    }

    #[test]
    fn single_frame_transient_does_not_trigger_speech() {
        let mut vad = VoiceActivityDetector::new(test_config());
        let burst = AudioFrame::sine_wave(16_000, 20, 400.0, 0.4, 0);
        let quiet = AudioFrame::silence(16_000, 20, 20);

        assert_eq!(vad.process_frame(&burst), VadEvent::Silence);
        assert_eq!(vad.process_frame(&quiet), VadEvent::Silence);
        assert!(!vad.is_speaking());
    }

    #[test]
    fn brief_mid_speech_pause_does_not_end_turn() {
        let mut vad = VoiceActivityDetector::new(test_config());
        let mut ts = 0u64;

        // Trigger SpeechStart.
        for _ in 0..2 {
            let f = AudioFrame::sine_wave(16_000, 20, 300.0, 0.3, ts);
            let _ = vad.process_frame(&f);
            ts += 20;
        }
        assert!(vad.is_speaking());

        // 60ms pause (< 100ms hangover).
        for _ in 0..3 {
            let f = AudioFrame::silence(16_000, 20, ts);
            assert_eq!(vad.process_frame(&f), VadEvent::SpeechContinue);
            ts += 20;
        }

        // Resume speech -> resets hangover timer.
        let resume = AudioFrame::sine_wave(16_000, 20, 300.0, 0.3, ts);
        assert_eq!(vad.process_frame(&resume), VadEvent::SpeechContinue);
        ts += 20;

        // Another 60ms pause should still NOT end the turn because hangover reset.
        for _ in 0..3 {
            let f = AudioFrame::silence(16_000, 20, ts);
            assert_eq!(vad.process_frame(&f), VadEvent::SpeechContinue);
            ts += 20;
        }
        assert!(vad.is_speaking());
    }

    #[test]
    fn high_frequency_alternating_noise_rejected_by_zcr() {
        let vad = VoiceActivityDetector::new(test_config());
        // Nyquist square wave: ZCR = 1.0 > max_zcr (0.45).
        let samples: Vec<i16> = (0..320)
            .map(|i| if i % 2 == 0 { 10_000 } else { -10_000 })
            .collect();
        assert!(!vad.is_speech_samples(&samples));
    }

    #[test]
    fn flush_promotes_pending_short_utterance_without_clipping() {
        let mut vad = VoiceActivityDetector::new(test_config());
        let mut ts = 0u64;
        for _ in 0..3 {
            let f = AudioFrame::silence(16_000, 20, ts);
            assert_eq!(vad.process_frame(&f), VadEvent::Silence);
            ts += 20;
        }
        // A single speech frame stays pending because min_speech_frames = 2.
        let speech = AudioFrame::sine_wave(16_000, 20, 350.0, 0.3, ts);
        assert_eq!(vad.process_frame(&speech), VadEvent::Silence);
        assert!(!vad.is_speaking());

        // Flushing at end of capture still returns the short utterance (pre-roll + speech).
        match vad.flush() {
            Some(VadEvent::TurnEnded {
                utterance_pcm,
                duration_ms,
            }) => {
                assert_eq!(utterance_pcm.len(), 960 + 320);
                assert_eq!(duration_ms, 80);
            }
            other => panic!("expected flushed TurnEnded, got {other:?}"),
        }
        assert!(!vad.is_speaking());
        assert_eq!(vad.flush(), None);
    }

    #[test]
    fn flush_ends_active_speech_early_and_resets_state() {
        let mut vad = VoiceActivityDetector::new(test_config());
        let mut ts = 0u64;
        for _ in 0..2 {
            let f = AudioFrame::sine_wave(16_000, 20, 320.0, 0.3, ts);
            let _ = vad.process_frame(&f);
            ts += 20;
        }
        assert!(vad.is_speaking());

        match vad.flush() {
            Some(VadEvent::TurnEnded {
                utterance_pcm,
                duration_ms,
            }) => {
                assert_eq!(utterance_pcm.len(), 640);
                assert_eq!(duration_ms, 40);
            }
            other => panic!("expected flushed TurnEnded, got {other:?}"),
        }
        assert!(!vad.is_speaking());
        assert_eq!(vad.flush(), None);

        // Detector can be reused for a fresh turn after flushing.
        let mut started = false;
        for _ in 0..2 {
            let f = AudioFrame::sine_wave(16_000, 20, 360.0, 0.3, ts);
            if matches!(vad.process_frame(&f), VadEvent::SpeechStart { .. }) {
                started = true;
            }
            ts += 20;
        }
        assert!(started);
    }

    #[test]
    fn silero_fused_vad_reports_silero_active_when_backend_attached() {
        use crate::silero_vad::SileroVadBackend;

        struct HighProbBackend;
        impl SileroVadBackend for HighProbBackend {
            fn score_chunk(&self, _chunk_16k: &[f32]) -> f32 {
                0.95
            }
            fn reset_state(&self) {}
            fn peek_probability(&self, _recent_16k: &[f32]) -> Option<f32> {
                Some(0.95)
            }
        }

        let silero = Arc::new(SileroVadController::new());
        silero.attach_backend(Arc::new(HighProbBackend));
        let mut vad = VoiceActivityDetector::new(test_config()).with_silero(silero);
        assert!(vad.uses_silero());

        // Feed 256ms+ of frames (16kHz, 20ms = 320 samples; 15 frames = 4800 samples > 4096 chunk).
        let mut saw_start = false;
        for i in 0..16 {
            let f = AudioFrame::sine_wave(16_000, 20, 350.0, 0.25, i * 20);
            if matches!(vad.process_frame(&f), VadEvent::SpeechStart { .. }) {
                saw_start = true;
            }
        }
        assert!(saw_start, "fused Silero VAD should trigger SpeechStart");
    }
}
