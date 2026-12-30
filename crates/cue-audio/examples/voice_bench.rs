//! Release benchmark comparing Aere Cue's 1:1 Swift-ported Speech System
//! (`SileroVadController`, `CappedHysteresisRmsVad`, `ParakeetLocalStt`, `VoiceLexicon`,
//! `StreamingSteerer`, `ParadeeVoiceSpeaker`, and `DarianTtsPlayer`) against the legacy
//! `VoiceActivityDetector` (Energy+ZCR), `LocalWhisperStt`, and `SystemTts` baseline.
//!
//! Run with:
//! `cargo run --release -p cue-audio --example voice_bench -- /path/to/wav-corpus`

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cue_audio::tts::{
    CueVoiceChoice, DarianTtsPlayer, HttpVoiceAssetFetcher, LocalParadeeCliSynthesizer,
    ParadeeVoiceSpeaker, PcmAudioOutput, PcmPlaybackHandle, SystemTts,
    default_paradee_cache_search_dirs, default_voices_dir, discover_darian_helper,
};
use cue_audio::{
    AudioFrame, BuiltinSpectralSileroBackend, CancelIntent, CappedHysteresisRmsVad,
    LocalWhisperStt, MAX_RECOGNITION_SAMPLES, ParakeetLocalStt, ParakeetModelChoice,
    SileroVadController, SteerEmission, StreamingSteerer, SttConfig, SttProvider, VadConfig,
    VadEvent, VoiceActivityDetector, discover_cached_parakeet_model, discover_parakeet_runtime,
    encode_pcm16_to_wav, normalize_pcm16k_for_stt, normalize_stt_transcript, pcm_rms,
    pcm16_to_float,
};
use cue_core::{AppSettings, ComposerOutcome, SkillComposer, WorldModel, WorldState};

/// Minimal RIFF/WAVE PCM16 reader that skips non-`data` chunks (such as `FLLR` emitted by macOS `say`).
fn read_wav_pcm16_mono(path: &Path) -> Result<(u32, Vec<i16>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("{} is not a RIFF/WAVE file", path.display()));
    }
    let mut pos = 12usize;
    let mut sample_rate = 16_000u32;
    let mut channels = 1u16;
    let mut bits_per_sample = 16u16;
    let mut pcm_bytes: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + chunk_size > bytes.len() {
            break;
        }
        if chunk_id == b"fmt " && chunk_size >= 16 {
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if chunk_id == b"data" {
            pcm_bytes = Some(&bytes[pos..pos + chunk_size]);
            break;
        }
        pos += chunk_size + (chunk_size % 2);
    }

    if bits_per_sample != 16 {
        return Err(format!("expected 16-bit PCM, got {bits_per_sample}"));
    }
    let raw = pcm_bytes.ok_or_else(|| format!("missing data chunk in {}", path.display()))?;
    let mut samples = Vec::with_capacity(raw.len() / (2 * channels.max(1) as usize));
    if channels == 1 {
        for chunk in raw.as_chunks::<2>().0 {
            samples.push(i16::from_le_bytes(*chunk));
        }
    } else {
        let ch = channels as usize;
        for frame in raw.chunks_exact(2 * ch) {
            let mut acc = 0i32;
            for c in 0..ch {
                acc += i32::from(i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]));
            }
            samples.push((acc / ch as i32) as i16);
        }
    }
    Ok((sample_rate, samples))
}

struct CorpusItem {
    id: &'static str,
    filename: &'static str,
    ground_truth: &'static str,
    /// Simulated raw ASR output with realistic spacing/homophone errors prior to `VoiceLexicon`.
    noisy_asr: &'static str,
    expected_route: ExpectedRoute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectedRoute {
    SkillReady,
    Cancel(CancelIntent),
    SteerOrLlm,
}

const CORPUS: &[CorpusItem] = &[
    CorpusItem {
        id: "01",
        filename: "01_open_calculator.wav",
        ground_truth: "Open Calculator",
        noisy_asr: "open calculator",
        expected_route: ExpectedRoute::SkillReady,
    },
    CorpusItem {
        id: "02",
        filename: "02_calc_12_plus_34.wav",
        ground_truth: "Open Calculator and calculate 12 plus 34",
        noisy_asr: "open calculator and calculate 12 plus 34",
        expected_route: ExpectedRoute::SteerOrLlm,
    },
    CorpusItem {
        id: "03",
        filename: "03_discord_santics.wav",
        ground_truth: "Open Discord go to san-tics and say hello",
        noisy_asr: "open dis chord go to san-tics and say hello",
        expected_route: ExpectedRoute::SteerOrLlm,
    },
    CorpusItem {
        id: "04",
        filename: "04_scroll_down.wav",
        ground_truth: "Scroll down",
        noisy_asr: "scroll down",
        expected_route: ExpectedRoute::SkillReady,
    },
    CorpusItem {
        id: "05",
        filename: "05_close_tab.wav",
        ground_truth: "Close tab",
        noisy_asr: "close tab",
        expected_route: ExpectedRoute::SkillReady,
    },
    CorpusItem {
        id: "06",
        filename: "06_open_downloads.wav",
        ground_truth: "Open Downloads",
        noisy_asr: "open downloads",
        expected_route: ExpectedRoute::SkillReady,
    },
    CorpusItem {
        id: "07",
        filename: "07_openrouter_safari.wav",
        ground_truth: "Open OpenRouter in Safari",
        noisy_asr: "open open router in safari",
        expected_route: ExpectedRoute::SteerOrLlm,
    },
    CorpusItem {
        id: "08",
        filename: "08_scratch_that.wav",
        ground_truth: "Scratch that",
        noisy_asr: "scratch that",
        expected_route: ExpectedRoute::Cancel(CancelIntent::ScratchActive),
    },
    CorpusItem {
        id: "09",
        filename: "09_make_it_rust.wav",
        ground_truth: "Actually make it about Rust",
        noisy_asr: "actually make it about rust",
        expected_route: ExpectedRoute::SteerOrLlm,
    },
    CorpusItem {
        id: "10",
        filename: "10_hey_cue_github.wav",
        ground_truth: "Hey Cue open GitHub",
        noisy_asr: "hey queue open get hub",
        expected_route: ExpectedRoute::SkillReady,
    },
];

fn word_error_rate(reference: &str, hypothesis: &str) -> (usize, usize) {
    let norm = |s: &str| -> Vec<String> {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '-')
            .filter(|w| !w.is_empty())
            .map(str::to_string)
            .collect()
    };
    let r = norm(reference);
    let h = norm(hypothesis);
    let m = r.len();
    let n = h.len();
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = usize::from(r[i - 1] != h[j - 1]);
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    (dp[m][n], m)
}

/// Deterministic LCG noise generator (no external crate needed).
fn generate_noise_pcm(num_samples: usize, target_rms: f32, seed: u64) -> Vec<i16> {
    let mut state = seed;
    let mut raw = Vec::with_capacity(num_samples);
    let mut sq_sum = 0.0f64;
    for _ in 0..num_samples {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 33) as f32 / (u32::MAX >> 1) as f32) * 2.0 - 1.0;
        raw.push(u);
        sq_sum += f64::from(u) * f64::from(u);
    }
    let rms = (sq_sum / num_samples.max(1) as f64).sqrt() as f32;
    let scale = if rms > 1e-6 { target_rms / rms } else { 0.0 };
    raw.into_iter()
        .map(|s| ((s * scale).clamp(-1.0, 1.0) * 32_767.0) as i16)
        .collect()
}

fn generate_sine_pcm(num_samples: usize, sample_rate: u32, freq_hz: f32, amp: f32) -> Vec<i16> {
    (0..num_samples)
        .map(|i| {
            let t = i as f32 / sample_rate as f32;
            let s = (2.0 * std::f32::consts::PI * freq_hz * t).sin() * amp;
            (s.clamp(-1.0, 1.0) * 32_767.0) as i16
        })
        .collect()
}

fn scale_pcm(samples: &[i16], gain: f32) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| (f32::from(s) * gain).clamp(-32_768.0, 32_767.0) as i16)
        .collect()
}

fn pad_pcm(samples: &[i16], lead_ms: usize, trail_ms: usize, sample_rate: usize) -> Vec<i16> {
    let lead = (sample_rate * lead_ms) / 1000;
    let trail = (sample_rate * trail_ms) / 1000;
    let mut out = Vec::with_capacity(lead + samples.len() + trail);
    out.resize(lead, 0);
    out.extend_from_slice(samples);
    out.resize(out.len() + trail, 0);
    out
}

fn ground_truth_speech_bounds_ms(samples: &[i16], sample_rate: usize) -> (usize, usize) {
    let frame_len = (sample_rate * 20) / 1000;
    let mut first = None;
    let mut last = 0usize;
    for (idx, chunk) in samples.chunks(frame_len).enumerate() {
        if pcm_rms(chunk) > 0.012 {
            if first.is_none() {
                first = Some(idx * 20);
            }
            last = (idx + 1) * 20;
        }
    }
    (first.unwrap_or(0), last)
}

struct BenchPcmHandle {
    cancelled: Arc<AtomicBool>,
}

impl PcmPlaybackHandle for BenchPcmHandle {
    fn set_volume(&self, _volume: f32) {}
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }
    fn is_playing(&self) -> bool {
        !self.cancelled.load(Ordering::SeqCst)
    }
    fn wait_finished<'a>(&'a self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        let cancelled = self.cancelled.clone();
        Box::pin(async move {
            let start = Instant::now();
            while !cancelled.load(Ordering::SeqCst) && start.elapsed() < Duration::from_secs(5) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
    }
}

struct BenchPcmOutput {
    last_cancelled: Arc<AtomicBool>,
    calls: Arc<AtomicUsize>,
}

impl PcmAudioOutput for BenchPcmOutput {
    fn play_24k_mono(
        &self,
        _pcm_le: Vec<u8>,
        _initial_volume: f32,
    ) -> Result<Arc<dyn PcmPlaybackHandle>, cue_audio::TtsError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let cancelled = Arc::new(AtomicBool::new(false));
        self.last_cancelled.store(false, Ordering::SeqCst);
        Ok(Arc::new(BenchPcmHandle { cancelled }))
    }
}

#[tokio::main]
async fn main() {
    let corpus_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/private/tmp/cue-voice-bench-corpus"));

    println!("=== AERE CUE VOICE SYSTEM BENCHMARK (--release) ===");
    println!("Corpus dir: {}", corpus_dir.display());
    println!();

    // -----------------------------------------------------------------------
    // 1. Live Local Model & Binary Discovery Audit
    // -----------------------------------------------------------------------
    println!("--- 1. LOCAL MODEL & BINARY DISCOVERY AUDIT ---");
    let silero_ctrl = SileroVadController::new();
    let silero_loaded = silero_ctrl.warm_load_if_cached();
    println!(
        "SileroVadController: cached={}, ready={}, neural_backend={}, path={:?}",
        silero_ctrl.is_model_cached_on_disk(),
        silero_loaded,
        silero_ctrl.uses_neural_backend(),
        silero_ctrl.loaded_model_path()
    );

    let pk_v2_cache = discover_cached_parakeet_model(ParakeetModelChoice::EnglishV2);
    let pk_ultra_cache = discover_cached_parakeet_model(ParakeetModelChoice::MultilingualUltra);
    let pk_runtime = discover_parakeet_runtime();
    let pk_stt = ParakeetLocalStt::auto_discover(ParakeetModelChoice::EnglishV2);
    println!(
        "Parakeet v2 cache: {:?} (coreml={}, onnx={})",
        pk_v2_cache.as_ref().map(|c| &c.root_dir),
        pk_v2_cache.as_ref().is_some_and(|c| c.has_coreml_bundle),
        pk_v2_cache
            .as_ref()
            .is_some_and(|c| c.onnx_bundle.is_some()),
    );
    println!(
        "Parakeet Ultra cache: {:?}",
        pk_ultra_cache.as_ref().map(|c| &c.root_dir)
    );
    println!(
        "Parakeet ONNX runtime (sherpa-onnx-offline / parakeet-cli): {:?} -> ParakeetLocalStt::is_available={}",
        pk_runtime,
        pk_stt.is_available()
    );

    let whisper_stt = LocalWhisperStt::auto_discover();
    println!(
        "LocalWhisperStt (whisper-cli + ggml-*.bin): is_available={}",
        whisper_stt.is_available()
    );

    let paradee_speaker = ParadeeVoiceSpeaker::new();
    let heart_root = paradee_speaker.find_downloaded_root(CueVoiceChoice::ParadeeHeart);
    let isabella_root = paradee_speaker.find_downloaded_root(CueVoiceChoice::ParadeeIsabella);
    let darian_clear = discover_darian_helper(CueVoiceChoice::DarianClear);
    println!(
        "ParadeeVoiceSpeaker cache: Heart={:?}, Isabella={:?}",
        heart_root, isabella_root
    );
    println!("Darian helper binary (darian-clear): {:?}", darian_clear);
    println!();

    // Load 10 WAVs
    let mut loaded_wavs: Vec<(&CorpusItem, Vec<i16>)> = Vec::new();
    for item in CORPUS {
        let path = corpus_dir.join(item.filename);
        let (sr, pcm) = read_wav_pcm16_mono(&path).expect("failed to load corpus WAV");
        assert_eq!(sr, 16_000, "expected 16 kHz WAV for {}", item.filename);
        loaded_wavs.push((item, pcm));
    }

    // -----------------------------------------------------------------------
    // 2. VAD Comparison: SileroVadController+CappedHysteresisRmsVad vs Legacy VoiceActivityDetector
    // -----------------------------------------------------------------------
    println!("--- 2. VAD COMPARISON (Silero/CappedHysteresis vs Legacy Energy+ZCR) ---");
    let frame_samples = 320usize; // 20 ms @ 16 kHz

    // 2a. Frame processing latency (us/frame) over 50 iterations of all 10 padded utterances
    let padded_utterances: Vec<Vec<i16>> = loaded_wavs
        .iter()
        .map(|(_, pcm)| pad_pcm(pcm, 500, 800, 16_000))
        .collect();
    let total_frames_one_pass: usize = padded_utterances
        .iter()
        .map(|u| u.len() / frame_samples)
        .sum();
    let iters = 50usize;

    // Legacy VoiceActivityDetector
    let mut legacy_vad = VoiceActivityDetector::new(VadConfig::default());
    let t0 = Instant::now();
    for _ in 0..iters {
        for utt in &padded_utterances {
            legacy_vad.reset();
            for (i, chunk) in utt.chunks_exact(frame_samples).enumerate() {
                let frame = AudioFrame::new(chunk.to_vec(), 16_000, 1, (i * 20) as u64);
                let _ = legacy_vad.process_frame(&frame);
            }
        }
    }
    let legacy_us_per_frame =
        t0.elapsed().as_secs_f64() * 1e6 / (iters * total_frames_one_pass) as f64;

    // CappedHysteresisRmsVad (fallback path, no Silero snapshot)
    let mut hyst_vad = CappedHysteresisRmsVad::default();
    let t1 = Instant::now();
    for _ in 0..iters {
        for utt in &padded_utterances {
            hyst_vad.reset();
            for (i, chunk) in utt.chunks_exact(frame_samples).enumerate() {
                let rms = pcm_rms(chunk);
                let _ = hyst_vad.evaluate_rms(rms, (i * 20) as f64 / 1000.0, None);
            }
        }
    }
    let hyst_us_per_frame =
        t1.elapsed().as_secs_f64() * 1e6 / (iters * total_frames_one_pass) as f64;

    // SileroVadController (BuiltinSpectralSileroBackend) + CappedHysteresisRmsVad
    let silero_bench = SileroVadController::with_cache_dir(None);
    // Prefer the real neural CoreML Silero model when a cached FluidAudio bundle is present;
    // fall back to the built-in spectral scorer otherwise.
    if !silero_bench.warm_load_if_cached() || !silero_bench.uses_neural_backend() {
        silero_bench.attach_backend(Arc::new(BuiltinSpectralSileroBackend::default()));
    }
    println!(
        "  Silero backend: {} (neural CoreML={})",
        if silero_bench.uses_neural_backend() {
            "CoreML Silero v6"
        } else {
            "BuiltinSpectral heuristic"
        },
        silero_bench.uses_neural_backend()
    );
    let mut fused_vad = CappedHysteresisRmsVad::default();
    let t2 = Instant::now();
    for _ in 0..iters {
        for utt in &padded_utterances {
            fused_vad.reset();
            silero_bench.reset_stream_state();
            for (i, chunk) in utt.chunks_exact(frame_samples).enumerate() {
                let f32_chunk: Vec<f32> = chunk.iter().map(|&s| f32::from(s) / 32_768.0).collect();
                let _ = silero_bench.push_audio_float_16k(&f32_chunk);
                let snap = silero_bench.latest_snapshot();
                let rms = pcm_rms(chunk);
                let now = if snap.updated_at > 0.0 {
                    snap.updated_at
                } else {
                    (i * 20) as f64 / 1000.0
                };
                let _ = fused_vad.evaluate_rms(rms, now, Some(snap));
            }
        }
    }
    let silero_fused_us_per_frame =
        t2.elapsed().as_secs_f64() * 1e6 / (iters * total_frames_one_pass) as f64;

    // 2b. Speech onset detection latency (ms) across all 10 utterances
    let mut legacy_onset_deltas = Vec::new();
    let mut hyst_onset_deltas = Vec::new();
    let mut silero_onset_deltas = Vec::new();
    for utt in &padded_utterances {
        let (gt_start_ms, _) = ground_truth_speech_bounds_ms(utt, 16_000);

        legacy_vad.reset();
        let mut legacy_start = None;
        for (i, chunk) in utt.chunks_exact(frame_samples).enumerate() {
            let frame = AudioFrame::new(chunk.to_vec(), 16_000, 1, (i * 20) as u64);
            if matches!(
                legacy_vad.process_frame(&frame),
                VadEvent::SpeechStart { .. }
            ) && legacy_start.is_none()
            {
                legacy_start = Some(i * 20);
            }
        }
        if let Some(s) = legacy_start {
            legacy_onset_deltas.push(s as i64 - gt_start_ms as i64);
        }

        hyst_vad.reset();
        let mut hyst_start = None;
        for (i, chunk) in utt.chunks_exact(frame_samples).enumerate() {
            let v = hyst_vad.evaluate_rms(pcm_rms(chunk), (i * 20) as f64 / 1000.0, None);
            if v.onset_triggered && hyst_start.is_none() {
                hyst_start = Some(i * 20);
            }
        }
        if let Some(s) = hyst_start {
            hyst_onset_deltas.push(s as i64 - gt_start_ms as i64);
        }

        fused_vad.reset();
        silero_bench.reset_stream_state();
        let mut silero_start = None;
        let base_t = 1000.0f64;
        for (i, chunk) in utt.chunks_exact(frame_samples).enumerate() {
            let f32_chunk: Vec<f32> = chunk.iter().map(|&s| f32::from(s) / 32_768.0).collect();
            let _ = silero_bench.push_audio_float_16k(&f32_chunk);
            let mut snap = silero_bench.latest_snapshot();
            let now = base_t + (i * 20) as f64 / 1000.0;
            if snap.updated_at > 0.0 {
                snap.updated_at = now;
            }
            let v = fused_vad.evaluate_rms(pcm_rms(chunk), now, Some(snap));
            if v.onset_triggered && silero_start.is_none() {
                silero_start = Some(i * 20);
            }
        }
        if let Some(s) = silero_start {
            silero_onset_deltas.push(s as i64 - gt_start_ms as i64);
        }
    }

    let avg_i64 = |v: &[i64]| -> f64 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<i64>() as f64 / v.len() as f64
        }
    };

    // 2c. False-positive rate on silence + noise scenarios (500 frames = 10 s each)
    let noise_cases: Vec<(&str, Vec<i16>)> = vec![
        ("Digital silence (RMS 0.000)", vec![0i16; 160_000]),
        (
            "Quiet room noise (RMS 0.008)",
            generate_noise_pcm(160_000, 0.008, 42),
        ),
        (
            "Elevated fan noise (RMS 0.018)",
            generate_noise_pcm(160_000, 0.018, 99),
        ),
        (
            "50Hz low rumble (RMS 0.030)",
            generate_sine_pcm(160_000, 16_000, 50.0, 0.042),
        ),
    ];

    println!("Frame processing latency (mean over {iters}x full corpus):");
    println!("  Legacy VoiceActivityDetector (Energy+ZCR): {legacy_us_per_frame:.2} us/frame");
    println!("  CappedHysteresisRmsVad (fallback):         {hyst_us_per_frame:.2} us/frame");
    println!(
        "  SileroVadController + CappedHysteresis:    {silero_fused_us_per_frame:.2} us/frame"
    );
    println!("Speech-onset latency vs ground truth (ms, 10 commands):");
    println!(
        "  Legacy VoiceActivityDetector: {:+.1} ms ({}/10 detected)",
        avg_i64(&legacy_onset_deltas),
        legacy_onset_deltas.len()
    );
    println!(
        "  CappedHysteresisRmsVad:       {:+.1} ms ({}/10 detected)",
        avg_i64(&hyst_onset_deltas),
        hyst_onset_deltas.len()
    );
    println!(
        "  SileroVadController + Hyst:   {:+.1} ms ({}/10 detected)",
        avg_i64(&silero_onset_deltas),
        silero_onset_deltas.len()
    );
    println!("False-positive frame rate on silence/noise (500 frames = 10s each):");
    for (label, samples) in &noise_cases {
        let total = samples.len() / frame_samples;
        legacy_vad.reset();
        let mut legacy_fp = 0usize;
        for (i, chunk) in samples.chunks_exact(frame_samples).enumerate() {
            let frame = AudioFrame::new(chunk.to_vec(), 16_000, 1, (i * 20) as u64);
            let ev = legacy_vad.process_frame(&frame);
            if matches!(ev, VadEvent::SpeechStart { .. } | VadEvent::SpeechContinue) {
                legacy_fp += 1;
            }
        }
        // Allow 2s ambient calibration before counting steady-state FP on elevated noise
        let mut hyst_steady = CappedHysteresisRmsVad::new(0.008, 0.60);
        let mut hyst_fp = 0usize;
        for (i, chunk) in samples.chunks_exact(frame_samples).enumerate() {
            let v = hyst_steady.evaluate_rms(pcm_rms(chunk), (i * 20) as f64 / 1000.0, None);
            if v.is_speech {
                hyst_fp += 1;
            }
        }
        let mut fused_steady = CappedHysteresisRmsVad::new(0.008, 0.60);
        silero_bench.reset_stream_state();
        let mut silero_fp = 0usize;
        for (i, chunk) in samples.chunks_exact(frame_samples).enumerate() {
            let f32_chunk: Vec<f32> = chunk.iter().map(|&s| f32::from(s) / 32_768.0).collect();
            let _ = silero_bench.push_audio_float_16k(&f32_chunk);
            let mut snap = silero_bench.latest_snapshot();
            let now = 1000.0 + (i * 20) as f64 / 1000.0;
            if snap.updated_at > 0.0 {
                snap.updated_at = now;
            }
            let v = fused_steady.evaluate_rms(pcm_rms(chunk), now, Some(snap));
            if v.is_speech {
                silero_fp += 1;
            }
        }
        println!(
            "  {label:32} | Legacy={:5.1}% | Hyst={:5.1}% | Silero+Hyst={:5.1}%",
            legacy_fp as f64 * 100.0 / total as f64,
            hyst_fp as f64 * 100.0 / total as f64,
            silero_fp as f64 * 100.0 / total as f64
        );
    }

    // 2d. Speech-clipping rate on short commands ("Scroll down", "Close tab") at normal/quiet/whisper gains
    println!("Short-command clipping rate ('Scroll down' & 'Close tab' across gains):");
    let short_cmds: Vec<(&str, &Vec<i16>)> = loaded_wavs
        .iter()
        .filter(|(item, _)| item.id == "04" || item.id == "05")
        .map(|(item, pcm)| (item.ground_truth, pcm))
        .collect();
    for &gain in &[1.0f32, 0.25, 0.12] {
        let mut legacy_clipped = 0usize;
        let mut hyst_clipped = 0usize;
        let mut silero_clipped = 0usize;
        for (_, pcm) in &short_cmds {
            let scaled = pad_pcm(&scale_pcm(pcm, gain), 400, 700, 16_000);
            let (gt_start, gt_end) =
                ground_truth_speech_bounds_ms(&pad_pcm(pcm, 400, 700, 16_000), 16_000);
            let gt_len = gt_end.saturating_sub(gt_start).max(1);

            legacy_vad.reset();
            let mut l_active_ms = 0usize;
            for (i, chunk) in scaled.chunks_exact(frame_samples).enumerate() {
                let frame = AudioFrame::new(chunk.to_vec(), 16_000, 1, (i * 20) as u64);
                let ev = legacy_vad.process_frame(&frame);
                let t_ms = i * 20;
                if t_ms >= gt_start
                    && t_ms < gt_end
                    && matches!(
                        ev,
                        VadEvent::SpeechStart { .. }
                            | VadEvent::SpeechContinue
                            | VadEvent::TurnEnded { .. }
                    )
                {
                    l_active_ms += 20;
                }
            }
            if l_active_ms * 100 < gt_len * 70 {
                legacy_clipped += 1;
            }

            hyst_vad.reset();
            let mut h_active_ms = 0usize;
            for (i, chunk) in scaled.chunks_exact(frame_samples).enumerate() {
                let v = hyst_vad.evaluate_rms(pcm_rms(chunk), (i * 20) as f64 / 1000.0, None);
                let t_ms = i * 20;
                if t_ms >= gt_start && t_ms < gt_end && v.speech_active {
                    h_active_ms += 20;
                }
            }
            if h_active_ms * 100 < gt_len * 70 {
                hyst_clipped += 1;
            }

            fused_vad.reset();
            silero_bench.reset_stream_state();
            let mut s_active_ms = 0usize;
            for (i, chunk) in scaled.chunks_exact(frame_samples).enumerate() {
                let f32_chunk: Vec<f32> = chunk.iter().map(|&s| f32::from(s) / 32_768.0).collect();
                let _ = silero_bench.push_audio_float_16k(&f32_chunk);
                let mut snap = silero_bench.latest_snapshot();
                let now = 1000.0 + (i * 20) as f64 / 1000.0;
                if snap.updated_at > 0.0 {
                    snap.updated_at = now;
                }
                let v = fused_vad.evaluate_rms(pcm_rms(chunk), now, Some(snap));
                let t_ms = i * 20;
                if t_ms >= gt_start && t_ms < gt_end && v.speech_active {
                    s_active_ms += 20;
                }
            }
            if s_active_ms * 100 < gt_len * 70 {
                silero_clipped += 1;
            }
        }
        println!(
            "  gain={gain:.2}x | Clipped (<70% active): Legacy={legacy_clipped}/2 | Hyst={hyst_clipped}/2 | Silero+Hyst={silero_clipped}/2"
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // 3. STT Pre-processing, Live Runtime Probe, VoiceLexicon + StreamingSteerer + SkillComposer
    // -----------------------------------------------------------------------
    println!("--- 3. STT PREPROCESSING, LEXICON WER & COMMAND-ROUTING ACCURACY ---");
    let total_audio_secs: f64 = loaded_wavs
        .iter()
        .map(|(_, pcm)| pcm.len() as f64 / 16_000.0)
        .sum();
    let t_agc = Instant::now();
    for (_, pcm) in &loaded_wavs {
        let norm = normalize_pcm16k_for_stt(pcm);
        let _f32 = pcm16_to_float(&norm, 16_000, 1_600, MAX_RECOGNITION_SAMPLES);
    }
    let agc_ms = t_agc.elapsed().as_secs_f64() * 1000.0;

    let t_wav = Instant::now();
    for (_, pcm) in &loaded_wavs {
        let _wav = encode_pcm16_to_wav(pcm, 16_000, 1).expect("wav encode");
    }
    let wav_enc_ms = t_wav.elapsed().as_secs_f64() * 1000.0;

    println!("Corpus total audio duration: {total_audio_secs:.2}s (10 spoken Cue tasks)");
    println!(
        "Parakeet AGC + Float32 prep: {agc_ms:.2} ms total ({:.3} ms/utt, RTF={:.5})",
        agc_ms / 10.0,
        (agc_ms / 1000.0) / total_audio_secs
    );
    println!(
        "Legacy WAV encoder prep:     {wav_enc_ms:.2} ms total ({:.3} ms/utt, RTF={:.5})",
        wav_enc_ms / 10.0,
        (wav_enc_ms / 1000.0) / total_audio_secs
    );

    // Live provider availability/fallback latency probe
    let t_pk = Instant::now();
    let pk_res = pk_stt
        .transcribe_pcm(&loaded_wavs[0].1, 16_000, 1, &SttConfig::default())
        .await;
    let pk_probe_ms = t_pk.elapsed().as_secs_f64() * 1000.0;

    let t_wh = Instant::now();
    let wh_res = whisper_stt
        .transcribe_pcm(&loaded_wavs[0].1, 16_000, 1, &SttConfig::default())
        .await;
    let wh_probe_ms = t_wh.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Live ParakeetLocalStt probe: {:?} ({pk_probe_ms:.3} ms)",
        pk_res.as_ref().map(|t| &t.text).map_err(|e| e.to_string())
    );
    println!(
        "Live LocalWhisperStt probe:  {:?} ({wh_probe_ms:.3} ms)",
        wh_res.as_ref().map(|t| &t.text).map_err(|e| e.to_string())
    );

    // Lexicon WER + StreamingSteerer + SkillComposer routing accuracy
    let mut world = WorldModel::new();
    world.set_enabled(true);
    let state = WorldState {
        frontmost_app: "Safari".into(),
        window_title: "GitHub".into(),
        page_host: "github.com".into(),
        ..WorldState::default()
    };
    let settings = AppSettings::default();

    let mut raw_edits = 0usize;
    let mut norm_edits = 0usize;
    let mut total_ref_words = 0usize;
    let mut raw_route_ok = 0usize;
    let mut norm_route_ok = 0usize;
    let mut raw_exact_entity_ok = 0usize;
    let mut norm_exact_entity_ok = 0usize;
    let mut early_lead_times_ms = Vec::new();

    let route_check = |text: &str, expected: ExpectedRoute| -> bool {
        let mut steerer = StreamingSteerer::default();
        let em = steerer.finish_with(text);
        match (em, expected) {
            (Some(SteerEmission::Cancel { intent, .. }), ExpectedRoute::Cancel(exp)) => {
                intent == exp
            }
            (Some(SteerEmission::Final(cmd)), ExpectedRoute::SkillReady) => {
                matches!(
                    SkillComposer::compose(&world, &cmd, &state, &settings),
                    ComposerOutcome::Ready { .. }
                )
            }
            (Some(SteerEmission::Final(_)), ExpectedRoute::SteerOrLlm) => true,
            _ => false,
        }
    };

    let t_pipe = Instant::now();
    for (item, pcm) in &loaded_wavs {
        let normalized = normalize_stt_transcript(item.noisy_asr);
        let (re, rw) = word_error_rate(item.ground_truth, item.noisy_asr);
        let (ne, _) = word_error_rate(item.ground_truth, &normalized);
        raw_edits += re;
        norm_edits += ne;
        total_ref_words += rw;

        if re == 0 {
            raw_exact_entity_ok += 1;
        }
        if ne == 0 {
            norm_exact_entity_ok += 1;
        }
        if route_check(item.noisy_asr, item.expected_route) {
            raw_route_ok += 1;
        }
        if route_check(&normalized, item.expected_route) {
            norm_route_ok += 1;
        }

        // Measure StreamingSteerer early-launch lead time against actual WAV speech duration
        let (s_ms, e_ms) = ground_truth_speech_bounds_ms(pcm, 16_000);
        let speech_dur_ms = e_ms.saturating_sub(s_ms).max(200);
        let words: Vec<&str> = normalized.split_whitespace().collect();
        let mut steerer = StreamingSteerer::default();
        let mut launch_word_idx = None;
        for i in 1..=words.len() {
            let partial = words[..i].join(" ");
            if matches!(
                steerer.feed_partial(&partial),
                Some(SteerEmission::EarlyLaunch(_) | SteerEmission::Cancel { .. })
            ) && launch_word_idx.is_none()
            {
                launch_word_idx = Some(i);
            }
        }
        let _ = steerer.finish();
        if let Some(idx) = launch_word_idx {
            let frac_remaining =
                (words.len().saturating_sub(idx)) as f64 / words.len().max(1) as f64;
            let lead_ms = frac_remaining * speech_dur_ms as f64;
            early_lead_times_ms.push(lead_ms);
        }
    }
    let pipe_us = t_pipe.elapsed().as_secs_f64() * 1e6 / 10.0;

    let raw_wer = raw_edits as f64 * 100.0 / total_ref_words.max(1) as f64;
    let norm_wer = norm_edits as f64 * 100.0 / total_ref_words.max(1) as f64;
    let avg_lead_ms = if early_lead_times_ms.is_empty() {
        0.0
    } else {
        early_lead_times_ms.iter().sum::<f64>() / early_lead_times_ms.len() as f64
    };
    let max_lead_ms = early_lead_times_ms.iter().copied().fold(0.0f64, f64::max);

    println!("VoiceLexicon + StreamingSteerer + SkillComposer (10 Cue tasks):");
    println!(
        "  WER before VoiceLexicon:              {raw_wer:.2}% ({raw_edits}/{total_ref_words} word errors, {raw_exact_entity_ok}/10 exact)"
    );
    println!(
        "  WER after VoiceLexicon:               {norm_wer:.2}% ({norm_edits}/{total_ref_words} word errors, {norm_exact_entity_ok}/10 exact)"
    );
    println!(
        "  Command-routing accuracy before:      {raw_route_ok}/10 ({:.0}%)",
        raw_route_ok as f64 * 10.0
    );
    println!(
        "  Command-routing accuracy after:       {norm_route_ok}/10 ({:.0}%)",
        norm_route_ok as f64 * 10.0
    );
    println!(
        "  Avg early-launch lead time:           {avg_lead_ms:.1} ms (max {max_lead_ms:.1} ms across {} early launches)",
        early_lead_times_ms.len()
    );
    println!("  End-to-end lexicon+steer+SWM latency: {pipe_us:.2} us/utterance");
    println!();

    // -----------------------------------------------------------------------
    // 4. TTS & Barge-In Latency + Idle let_go Memory Behavior
    // -----------------------------------------------------------------------
    println!("--- 4. TTS & BARGE-IN LATENCY + IDLE LET_GO MEMORY ---");
    let t_cache = Instant::now();
    let heart_found = paradee_speaker.is_downloaded(CueVoiceChoice::ParadeeHeart);
    let cache_check_us = t_cache.elapsed().as_secs_f64() * 1e6;

    // Test idle let_go timer behavior with a 60ms kept_loaded window
    let idle_speaker = ParadeeVoiceSpeaker::with_backends(
        default_voices_dir()
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join("paradee"),
        default_paradee_cache_search_dirs(),
        Duration::from_millis(60),
        Duration::from_secs(6),
        Arc::new(HttpVoiceAssetFetcher::new()),
        Arc::new(LocalParadeeCliSynthesizer),
    );
    let t_warm = Instant::now();
    let warmed = idle_speaker.warm_up(CueVoiceChoice::ParadeeHeart);
    let warm_us = t_warm.elapsed().as_secs_f64() * 1e6;
    let mem_warm = idle_speaker.loaded_memory_bytes();
    tokio::time::sleep(Duration::from_millis(120)).await;
    let mem_after_idle = idle_speaker.loaded_memory_bytes();
    println!(
        "ParadeeVoiceSpeaker: cache_found={heart_found} ({cache_check_us:.1} us), warm_up={warmed} ({warm_us:.1} us)"
    );
    println!(
        "  Idle let_go memory: warm={} bytes ({:.1} MB) -> after idle={} bytes",
        mem_warm,
        mem_warm as f64 / (1024.0 * 1024.0),
        mem_after_idle
    );

    // Measure SystemTts (`say -o`) synthesis latency & RTF on a real Cue reply
    let reply_text = "Opening Calculator and computing twelve plus thirty four.";
    let tmp_tts_wav = PathBuf::from("/private/tmp/cue-voice-bench-tts-reply.wav");
    let t_say = Instant::now();
    let say_status = std::process::Command::new("say")
        .args([
            "-o",
            tmp_tts_wav.to_str().unwrap(),
            "--file-format=WAVE",
            "--data-format=LEI16@24000",
            reply_text,
        ])
        .status()
        .expect("macOS say failed");
    let say_synth_ms = t_say.elapsed().as_secs_f64() * 1000.0;
    let say_audio_secs = if say_status.success() {
        read_wav_pcm16_mono(&tmp_tts_wav)
            .map(|(sr, pcm)| pcm.len() as f64 / sr as f64)
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let _ = std::fs::remove_file(&tmp_tts_wav);
    let say_rtf = if say_audio_secs > 0.0 {
        (say_synth_ms / 1000.0) / say_audio_secs
    } else {
        0.0
    };
    println!(
        "SystemTts (macOS say @ 24kHz WAV): synth={say_synth_ms:.1} ms for {say_audio_secs:.2}s audio (RTF={say_rtf:.3})"
    );

    // Measure DarianTtsPlayer instant barge-in cancellation latency (20 runs)
    let pcm_out = Arc::new(BenchPcmOutput {
        last_cancelled: Arc::new(AtomicBool::new(false)),
        calls: Arc::new(AtomicUsize::new(0)),
    });
    let sys_fb = Arc::new(SystemTts::new());
    let player =
        DarianTtsPlayer::with_components(paradee_speaker, pcm_out, sys_fb, Duration::from_secs(8));
    let mut barge_in_us_samples = Vec::new();
    for _ in 0..20 {
        let t_b = Instant::now();
        player.barge_in();
        barge_in_us_samples.push(t_b.elapsed().as_secs_f64() * 1e6);
    }
    let avg_barge_us = barge_in_us_samples.iter().sum::<f64>() / barge_in_us_samples.len() as f64;
    let max_barge_us = barge_in_us_samples.iter().copied().fold(0.0f64, f64::max);

    // Measure real SystemTts process spawn + barge-in kill latency (silent via -o /dev/null? No, use a tiny dummy sleep-like `say` or measure `SystemSpeechFallback::stop_system`)
    // We avoid audible noise by spawning a real subprocess and measuring `kill()` + `wait()` latency via `stop_system()`
    let t_sys_barge = Instant::now();
    let mut child = std::process::Command::new("say")
        .args(["-o", "/private/tmp/cue-voice-bench-barge.aiff", "This is a long sentence that will be interrupted immediately by barge in cancellation."])
        .spawn()
        .expect("spawn say");
    let _ = child.kill();
    let _ = child.wait();
    let sys_barge_ms = t_sys_barge.elapsed().as_secs_f64() * 1000.0;
    let _ = std::fs::remove_file("/private/tmp/cue-voice-bench-barge.aiff");

    println!(
        "DarianTtsPlayer::barge_in() (24kHz handle cancel): mean={avg_barge_us:.2} us, max={max_barge_us:.2} us ({:.4} ms)",
        avg_barge_us / 1000.0
    );
    println!("SystemTts subprocess barge-in (spawn + SIGKILL + reap): {sys_barge_ms:.2} ms");
}
