//! Cross-platform audio engine for Aere Cue.
//!
//! Provides:
//! - [`cues`]: Embedded tactile WAV cues, RIFF/WAVE validation, and non-blocking native playback.
//! - [`capture`]: PCM [`AudioFrame`], [`PcmRingBuffer`], resampler/downmixer, and [`CpalAudioCapture`].
//! - [`vad`]: Pure-Rust real-time Voice Activity Detector (RMS energy + ZCR + pre-roll + hangover).
//! - [`stt`]: Pluggable [`SttProvider`] trait, PCM-to-WAV encoder, and [`WhisperApiStt`] client.
//! - [`local_stt`]: On-device offline [`LocalWhisperStt`] (`whisper-cli`/`whisper-cpp`) and [`HybridSttProvider`].
//! - [`tts`]: Pluggable [`TtsProvider`] trait, native OS [`SystemTts`], and mock synthesis provider.
//! - [`pipeline`]: Unified [`VoicePipeline`] and low-CPU [`ContinuousWakeListener`] with wake-word ("Cue") stripping.

pub mod capture;
pub mod cues;
pub mod local_stt;
pub mod pipeline;
pub mod stt;
pub mod tts;
pub mod vad;

pub use capture::{
    AudioCaptureSource, AudioFrame, CaptureError, CpalAudioCapture, CpalCaptureConfig,
    DEFAULT_CAPTURE_SAMPLE_RATE, DEFAULT_FRAME_DURATION_MS, FrameCallback, LinearResampler,
    MockAudioCapture, PcmRingBuffer, downmix_to_mono_f32, f32_to_pcm16, i16_to_f32, pcm_rms,
    pcm_zero_crossing_rate, resample_linear_f32, u16_to_f32,
};
pub use cues::{CueAudioError, CueAudioPlayer, TactileCue, WavInfo, parse_wav_header};
pub use local_stt::{
    HybridSttProvider, LocalWhisperStt, PREFERRED_MODEL_FILES, WHISPER_BINARY_NAMES,
    build_whisper_cli_args, default_models_dir, discover_default_model, discover_model_in_dir,
    discover_whisper_binary, discover_whisper_binary_in, models_dir_for_linux,
    models_dir_for_macos, models_dir_for_windows, parse_whisper_transcript,
};
pub use pipeline::{
    CommandCallback, ContinuousWakeListener, DEFAULT_WAKE_WORD, VoiceEvent, VoicePipeline,
    VoicePipelineConfig, WakeListenerConfig, WakeTrigger, strip_wake_word,
};
pub use stt::{
    DEFAULT_WHISPER_ENDPOINT, MockSttProvider, SttConfig, SttError, SttFuture, SttProvider,
    TranscriptChunk, WhisperApiStt, encode_pcm16_to_wav,
};
pub use tts::{
    MockTtsProvider, SpeechCommandSpec, SpeechPlatform, SystemTts, TtsAudio, TtsError, TtsFuture,
    TtsProvider, TtsVoice, build_speech_command,
};
pub use vad::{VadConfig, VadEvent, VoiceActivityDetector};

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn end_to_end_capture_vad_stt_tts_pipeline() {
        let mut frames = Vec::new();
        let mut ts = 0u64;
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

        let mut capture = MockAudioCapture::from_frames(16_000, 1, frames);
        capture.start().unwrap();

        let mut vad = VoiceActivityDetector::new(VadConfig {
            sample_rate: 16_000,
            energy_threshold: 0.02,
            min_zcr: 0.005,
            max_zcr: 0.45,
            min_speech_frames: 2,
            hangover_ms: 100,
            pre_roll_ms: 40,
        });

        let mut utterance = None;
        while let Some(frame) = capture.next_frame().unwrap() {
            if let VadEvent::TurnEnded { utterance_pcm, .. } = vad.process_frame(&frame) {
                utterance = Some(utterance_pcm);
            }
        }
        capture.stop().unwrap();

        let pcm = utterance.expect("VAD should emit TurnEnded");
        let stt = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "check my inbox".into(),
            is_final: true,
            language: Some("en".into()),
            confidence: Some(0.99),
            duration_ms: Some(220),
        }]);
        let transcript = stt
            .transcribe_pcm(&pcm, 16_000, 1, &SttConfig::default())
            .await
            .unwrap();
        assert_eq!(transcript.text, "check my inbox");

        let tts = MockTtsProvider::default();
        let spoken = tts
            .synthesize(&format!("On it: {}", transcript.text), &TtsVoice::default())
            .await
            .unwrap();
        let wav_info = parse_wav_header(&spoken.wav_bytes).unwrap();
        assert_eq!(wav_info.audio_format, 1);
        assert!(wav_info.duration_ms >= 50);
    }
}

pub mod controller;
pub mod parakeet;
pub mod silero_vad;
pub mod steerer;
pub mod voice_policy;

pub use controller::{ControllerEvent, ListeningMode, VoiceController, WAKE_FOLLOW_UP_WINDOW};
pub use parakeet::{
    DownloadPhase, DownloadProgressThrottle, InstalledVoicePack, MAX_RECOGNITION_SAMPLES,
    PARAKEET_RUNTIME_BINARIES, ParakeetCacheLocation, ParakeetCacheSource, ParakeetHybridStt,
    ParakeetLocalStt, ParakeetModelChoice, ParakeetOnnxBundle, Sha256Hasher, SttProviderMode,
    TranscriptionOutcome, VoicePackArtifact, VoicePackDownloadState, VoicePackError,
    VoicePackManager, VoicePackManifest, VoicePackProgress, build_sherpa_parakeet_args,
    candidate_parakeet_cache_dirs, compute_robust_gain, default_parakeet_cache_dir,
    detect_onnx_bundle, discover_cached_parakeet_in_roots, discover_cached_parakeet_model,
    discover_parakeet_runtime, discover_parakeet_runtime_in, extract_vocabulary_strings,
    extract_window_title_terms, normalize_pcm16k_for_stt, parse_parakeet_stdout, pcm16_to_float,
    progress_label, select_best_refined_transcript, sha256_hex, soft_clip,
};
pub use silero_vad::{
    BuiltinSpectralSileroBackend, CappedHysteresisRmsVad, DEFAULT_SILERO_VAD_URL,
    MAX_AMBIENT_FLOOR_RMS, SILERO_BACKDATE_WINDOW_SECS, SILERO_CHUNK_SAMPLES,
    SILERO_DEFAULT_THRESHOLD, SILERO_FRESHNESS_SECS, SILERO_ONNX_FILENAME, SileroDownloadState,
    SileroFrameVerdict, SileroVadBackend, SileroVadController, SileroVadError, SileroVadSnapshot,
    SileroVadThresholds, normalized_chunk_for_vad, updated_ambient_floor_rms, vad_thresholds,
};
pub use steerer::{
    CancelIntent, DEFAULT_MIN_LAUNCH_WORDS, DEFAULT_STEER_WORD_STRIDE, SteerEmission,
    SteererConfig, StreamingSteerer, detect_cancel_intent,
};
pub use voice_policy::{
    AddresseeVerdict, DEFAULT_PARAKEET_LINGER_SECONDS, DomainReplacement, DormantWakeDecision,
    EndpointContext, EndpointLexicon, EngineEndpointConfig, EnglishLexiconPack, LocaleLexiconPack,
    OpenMicAddressee, OpeningKind, PARAKEET_ULTRA_LANGUAGES, ResolvedVoiceLexicon,
    ShortAnswerWindow, SpeechLanguagePlan, UnfinishedSentence, VoiceEndpointPolicy,
    VoiceHoldDecision, VoiceHoldPolicy, VoiceIntent, VoiceIntentClassifier, VoiceIntentContext,
    VoiceIntentResult, VoiceLexicon, VoicePowerPolicy, VoiceTurnPolicy, WakeLexicon,
    classify_dormant_wake, confirmation_answer, default_domain_replacements,
    has_trailing_continuation_word, is_explicit_stop_intent, looks_like_asr_hallucination_loop,
    looks_like_third_person_or_hypothetical, normalize_stt_transcript, phonetic_wake_near_misses,
    strip_leading_wake_word_with_lexicon, wake_bias_phrase, wake_word_variants,
};
