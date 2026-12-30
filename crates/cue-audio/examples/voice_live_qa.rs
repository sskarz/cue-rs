//! Live end-to-end QA harness for Aere Cue's voice stack.
//!
//! Generate the corpus first (macOS `say`, `ffmpeg`, `python3`):
//! `bash crates/cue-audio/examples/voice_live_qa_corpus.sh /private/tmp/cue-voice-qa-corpus`
//!
//! Run with:
//! `cargo run --release -p cue-audio --example voice_live_qa -- /private/tmp/cue-voice-qa-corpus`
//!
//! Exercises the real CoreML Parakeet TDT 0.6B model, CoreML Silero VAD, real cpal microphone
//! capture, StreamingSteerer early launch/cancel, SystemTTS + DarianTtsPlayer fallback/barge-in,
//! and edge cases (long >15 s utterances, non-16 kHz WAVs, silence, empty and tiny audio).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command as ProcCommand;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cue_audio::parakeet::ParakeetLocalStt;
use cue_audio::tts::{
    CueVoiceChoice, DarianTtsPlayer, HttpVoiceAssetFetcher, LocalParadeeCliSynthesizer,
    ParadeeVoiceSpeaker, PcmAudioOutput, PcmPlaybackHandle, ReplyVoiceEngine, ReplyVoiceSpeed,
    SystemSpeechFallback,
};
use cue_audio::{
    AudioCaptureSource, AudioFrame, CancelIntent, CappedHysteresisRmsVad, ControllerEvent,
    CpalAudioCapture, ListeningMode, MockAudioCapture, ParakeetModelChoice, SileroVadController,
    SteerEmission, StreamingSteerer, SttConfig, SttProvider, SystemTts, TtsError,
    VoiceActivityDetector, VoiceController, decode_wav_to_pcm16_16k_mono, normalize_stt_transcript,
    pcm_rms,
};

// ---------------------------------------------------------------------------
// Ground-truth manifest (spoken TTS corpus at ~175 wpm)
// ---------------------------------------------------------------------------

struct Utterance {
    file: &'static str,
    expected: &'static str,
    kind: &'static str,
}

const CORPUS: &[Utterance] = &[
    Utterance {
        file: "01_open_calculator.wav",
        expected: "Open Calculator",
        kind: "short",
    },
    Utterance {
        file: "02_calc_12_plus_34.wav",
        expected: "Open Calculator and calculate 12 plus 34",
        kind: "numbers",
    },
    Utterance {
        file: "03_discord_santics.wav",
        expected: "Open Discord, go to Santics, and say hello",
        kind: "app+channel",
    },
    Utterance {
        file: "04_scroll_down.wav",
        expected: "Scroll down",
        kind: "short",
    },
    Utterance {
        file: "05_close_tab.wav",
        expected: "Close tab",
        kind: "short",
    },
    Utterance {
        file: "06_open_downloads.wav",
        expected: "Open Downloads",
        kind: "short",
    },
    Utterance {
        file: "07_openrouter_safari.wav",
        expected: "Open OpenRouter in Safari",
        kind: "brand",
    },
    Utterance {
        file: "08_scratch_that.wav",
        expected: "Scratch that",
        kind: "cancel",
    },
    Utterance {
        file: "09_make_it_rust.wav",
        expected: "Actually make it about Rust",
        kind: "steer",
    },
    Utterance {
        file: "10_hey_cue_github.wav",
        expected: "Hey Cue, open GitHub",
        kind: "wake",
    },
    Utterance {
        file: "11_calc.wav",
        expected: "Open Calculator and calculate 12 plus 34",
        kind: "numbers",
    },
    Utterance {
        file: "12_long_20_words.wav",
        expected: "Hey Cue, open Safari, go to github.com, search for Rust audio libraries, and summarize the top three results",
        kind: "20-words",
    },
    Utterance {
        file: "13_numbers.wav",
        expected: "Set a timer for 12 minutes and 45 seconds",
        kind: "numbers",
    },
    Utterance {
        file: "14_discord.wav",
        expected: "Open Discord",
        kind: "app",
    },
    Utterance {
        file: "15_safari.wav",
        expected: "Open Safari",
        kind: "app",
    },
    Utterance {
        file: "16_vscode.wav",
        expected: "Open VS Code",
        kind: "app",
    },
    Utterance {
        file: "17_calculator.wav",
        expected: "Open Calculator",
        kind: "app",
    },
    Utterance {
        file: "18_fast.wav",
        expected: "Open Visual Studio Code and open the terminal",
        kind: "fast",
    },
    Utterance {
        file: "19_slow.wav",
        expected: "Open System Settings and turn the volume down",
        kind: "slow",
    },
    Utterance {
        file: "20_hold_that_thought.wav",
        expected: "Hold that thought",
        kind: "phrase",
    },
    Utterance {
        file: "21_whats_on_my_screen.wav",
        expected: "What's on my screen?",
        kind: "question",
    },
    Utterance {
        file: "22_switch_to_slack.wav",
        expected: "Switch to Slack and check my unread messages",
        kind: "multi-step",
    },
    Utterance {
        file: "23_punctuation.wav",
        expected: "Search for the question, what is Rust?",
        kind: "punctuation",
    },
    Utterance {
        file: "24_noise_clean.wav",
        expected: "Turn on dark mode",
        kind: "short",
    },
    Utterance {
        file: "24_noise_pink.wav",
        expected: "Turn on dark mode",
        kind: "noisy",
    },
    Utterance {
        file: "25_silence_2s.wav",
        expected: "",
        kind: "silence",
    },
    Utterance {
        file: "26_clipped_scroll_down.wav",
        expected: "Scroll down",
        kind: "clipped",
    },
    Utterance {
        file: "27_tiny_0.15s.wav",
        expected: "",
        kind: "tiny",
    },
    Utterance {
        file: "28_over_15s.wav",
        expected: "Hey Cue, open Safari and search for restaurants near me. Actually scratch that, open maps instead and search for coffee shops near me. And then read me the top three results and tell me which one is closest to my current location",
        kind: "over-15s",
    },
    Utterance {
        file: "29_48k_stereo.wav",
        expected: "Open Calculator and calculate 12 plus 34",
        kind: "48k-stereo",
    },
    Utterance {
        file: "30_44k_mono.wav",
        expected: "Open Calculator and calculate 12 plus 34",
        kind: "44.1k-mono",
    },
    Utterance {
        file: "31_8k_mono.wav",
        expected: "Open Calculator and calculate 12 plus 34",
        kind: "8k-mono",
    },
    Utterance {
        file: "32_empty.wav",
        expected: "",
        kind: "empty",
    },
    Utterance {
        file: "33_96k_extensible.wav",
        expected: "Open Visual Studio Code and open the terminal",
        kind: "96k-extensible",
    },
    Utterance {
        file: "34_long_28s.wav",
        expected: "Hey Cue, open Safari and search for restaurants near me. Actually scratch that, open maps instead and search for coffee shops near me. And then read me the top three results and tell me which one is closest to my current location. After that, open Discord and go to the general channel and say hello to everyone there. Finally, open Calculator and calculate 12 plus 34",
        kind: "long-28s",
    },
];

fn norm_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

fn word_error_rate(reference: &str, hypothesis: &str) -> (usize, usize) {
    let r = norm_words(reference);
    let h = norm_words(hypothesis);
    let m = r.len();
    let n = h.len();
    if m == 0 {
        return (n, 0);
    }
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for (i, row) in dp.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate() {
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

fn rss_kb() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = ProcCommand::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

fn thread_count() -> Option<usize> {
    let pid = std::process::id().to_string();
    let out = ProcCommand::new("ps").args(["-M", &pid]).output().ok()?;
    let lines = String::from_utf8_lossy(&out.stdout).lines().count();
    Some(lines.saturating_sub(1))
}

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
    let mut samples = Vec::with_capacity(raw.len() / (2 * usize::from(channels.max(1))));
    if channels == 1 {
        for chunk in raw.as_chunks::<2>().0 {
            samples.push(i16::from_le_bytes(*chunk));
        }
    } else {
        let ch = usize::from(channels);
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

fn speech_bounds_ms(samples: &[i16], sample_rate: usize) -> (usize, usize) {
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

struct Report {
    results: Vec<(String, String, bool, String)>,
}

impl Report {
    fn new() -> Self {
        Self {
            results: Vec::new(),
        }
    }
    fn record(&mut self, section: &str, name: &str, passed: bool, detail: String) {
        println!(
            "QA|{}|{}|{}|{}",
            section,
            name,
            if passed { "PASS" } else { "FAIL" },
            detail
        );
        self.results
            .push((section.to_string(), name.to_string(), passed, detail));
    }
    fn summary(&self) -> bool {
        let mut by_section: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        for (section, _, passed, _) in &self.results {
            let entry = by_section.entry(section.as_str()).or_insert((0, 0));
            entry.1 += 1;
            if *passed {
                entry.0 += 1;
            }
        }
        println!("\n=== QA SCOREBOARD ===");
        for (section, (ok, total)) in &by_section {
            println!("{section:24} {ok}/{total} passed");
        }
        let ok = self.results.iter().filter(|r| r.2).count();
        let total = self.results.len();
        println!("TOTAL                    {ok}/{total} passed");
        println!("\nFAILURES:");
        for (section, name, passed, detail) in &self.results {
            if !passed {
                println!("  [{section}] {name}: {detail}");
            }
        }
        ok == total
    }
}

// ---------------------------------------------------------------------------
// Section 2: live microphone
// ---------------------------------------------------------------------------

async fn run_microphone_qa(report: &mut Report) {
    let perm = cue_audio::current_mic_permission_status();
    let threads_before = thread_count();
    let mut started = 0usize;
    let mut failures = 0usize;
    let mut total_frames = 0usize;
    let mut total_rms = 0.0f64;
    let mut frame_shapes_ok = true;
    let mut timestamps_ok = true;
    let mut stop_clean_ok = true;
    let mut first_error: Option<String> = None;
    const CYCLES: usize = 10;
    for cycle in 0..CYCLES {
        let mut cap = CpalAudioCapture::new();
        let sr = cap.sample_rate();
        let ch = cap.channels();
        if sr != 16_000 || ch != 1 {
            frame_shapes_ok = false;
        }
        match cap.start() {
            Ok(()) => {
                started += 1;
                let cycle_start = Instant::now();
                let mut last_ts: Option<u64> = None;
                let mut frames_this_cycle = 0usize;
                let mut rms_sum = 0.0f64;
                while cycle_start.elapsed() < Duration::from_millis(450) {
                    match cap.next_frame() {
                        Ok(Some(frame)) => {
                            if frame.sample_rate != 16_000
                                || frame.channels != 1
                                || frame.samples.len() != 320
                            {
                                frame_shapes_ok = false;
                            }
                            if let Some(prev) = last_ts
                                && frame.timestamp_ms <= prev
                            {
                                timestamps_ok = false;
                            }
                            last_ts = Some(frame.timestamp_ms);
                            rms_sum += f64::from(pcm_rms(&frame.samples));
                            frames_this_cycle += 1;
                        }
                        Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                        Err(err) => {
                            failures += 1;
                            first_error
                                .get_or_insert_with(|| format!("cycle {cycle} next_frame: {err}"));
                            break;
                        }
                    }
                }
                if let Err(err) = cap.stop() {
                    failures += 1;
                    first_error.get_or_insert_with(|| format!("cycle {cycle} stop: {err}"));
                }
                if cap.is_running() {
                    stop_clean_ok = false;
                }
                // After stop, draining any queued tail must end with NotRunning.
                loop {
                    match cap.next_frame() {
                        Ok(Some(_)) => {}
                        Ok(None) => {
                            stop_clean_ok = false;
                            break;
                        }
                        Err(_) => break,
                    }
                }
                if frames_this_cycle == 0 && cycle == 0 {
                    first_error
                        .get_or_insert_with(|| "no frames captured in first cycle".to_string());
                }
                total_frames += frames_this_cycle;
                total_rms += rms_sum;
            }
            Err(err) => {
                failures += 1;
                first_error.get_or_insert_with(|| format!("start failed: {err}"));
            }
        }
    }
    // Fast start/stop stress: 40 rapid cycles to catch leaked streams / zombie threads.
    let mut rapid_ok = 0usize;
    for _ in 0..40 {
        let mut cap = CpalAudioCapture::new();
        if cap.start().is_ok() {
            rapid_ok += 1;
            std::thread::sleep(Duration::from_millis(15));
            let _ = cap.stop();
            if cap.is_running() {
                stop_clean_ok = false;
            }
        }
        drop(cap);
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    let threads_after = thread_count();
    let thread_leak = match (threads_before, threads_after) {
        (Some(b), Some(a)) => a.saturating_sub(b),
        _ => 0,
    };
    let avg_rms = if total_frames > 0 {
        total_rms / total_frames as f64
    } else {
        0.0
    };
    let detail = format!(
        "permission={perm:?} cycles_started={started}/{CYCLES} frames={total_frames} avg_rms={avg_rms:.4} threads_delta=+{thread_leak} errors={failures} {first_error:?}",
    );
    report.record(
        "microphone",
        "cpal_default_input_stream_cycles",
        started == CYCLES
            && failures == 0
            && frame_shapes_ok
            && timestamps_ok
            && stop_clean_ok
            && total_frames > 0,
        detail,
    );
    report.record(
        "microphone",
        "rapid_start_stop_no_thread_leak",
        rapid_ok == 40 && thread_leak <= 1 && stop_clean_ok,
        format!("rapid_cycles={rapid_ok}/40 threads_before={threads_before:?} threads_after={threads_after:?}"),
    );
}

// ---------------------------------------------------------------------------
// Section 3: Silero VAD
// ---------------------------------------------------------------------------

async fn run_vad_qa(report: &mut Report, corpus_dir: &Path, loaded: &BTreeMap<String, Vec<i16>>) {
    let ctrl = SileroVadController::with_cache_dir(None);
    let t0 = Instant::now();
    let loaded_ok = ctrl.warm_load_if_cached();
    let warm_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let neural = ctrl.uses_neural_backend();
    report.record(
        "vad",
        "warm_load_cached_silero",
        loaded_ok,
        format!(
            "warm_load_ms={warm_ms:.2} uses_neural_backend={neural} model={:?}",
            ctrl.loaded_model_path()
        ),
    );

    let frame_samples = 320usize; // 20 ms @ 16 kHz
    let padded: Vec<(&Utterance, Vec<i16>)> = CORPUS
        .iter()
        .filter(|u| scalar_16k(u).is_some())
        .filter_map(|u| {
            loaded
                .get(u.file)
                .map(|pcm| (u, pad_pcm(pcm, 500, 800, 16_000)))
        })
        .collect();
    let total_frames: usize = padded.iter().map(|(_, u)| u.len() / frame_samples).sum();
    let iters = 30usize;
    let mut fused = CappedHysteresisRmsVad::default();
    let t1 = Instant::now();
    for _ in 0..iters {
        for (_, utt) in &padded {
            fused.reset();
            ctrl.reset_stream_state();
            for (i, chunk) in utt.chunks_exact(frame_samples).enumerate() {
                let f32_chunk: Vec<f32> = chunk.iter().map(|&s| f32::from(s) / 32_768.0).collect();
                let _ = ctrl.push_audio_float_16k(&f32_chunk);
                let mut snap = ctrl.latest_snapshot();
                let now = 1000.0 + (i * 20) as f64 / 1000.0;
                if snap.updated_at > 0.0 {
                    snap.updated_at = now;
                }
                let _ = fused.evaluate_rms(pcm_rms(chunk), now, Some(snap));
            }
        }
    }
    let us_per_frame = t1.elapsed().as_secs_f64() * 1e6 / (iters * total_frames) as f64;
    report.record(
        "vad",
        "fused_frame_cost",
        us_per_frame < 200.0,
        format!(
            "{us_per_frame:.2} us/frame over {iters}x {} utterances",
            padded.len()
        ),
    );

    // Onset & offset accuracy on 10 core utterances.
    let mut onset_deltas = Vec::new();
    let mut offset_deltas = Vec::new();
    let mut active_ratios = Vec::new();
    let mut detected = 0usize;
    for u in &CORPUS[..10] {
        let Some(pcm) = loaded.get(u.file) else {
            continue;
        };
        let utt = pad_pcm(pcm, 500, 800, 16_000);
        let (gt_start, gt_end) = speech_bounds_ms(&utt, 16_000);
        fused.reset();
        ctrl.reset_stream_state();
        let mut onset = None;
        let mut offset = None;
        let mut active_in_speech = 0usize;
        let mut speech_frames = 0usize;
        for (i, chunk) in utt.chunks_exact(frame_samples).enumerate() {
            let f32_chunk: Vec<f32> = chunk.iter().map(|&s| f32::from(s) / 32_768.0).collect();
            let _ = ctrl.push_audio_float_16k(&f32_chunk);
            let mut snap = ctrl.latest_snapshot();
            let now = 1000.0 + (i * 20) as f64 / 1000.0;
            if snap.updated_at > 0.0 {
                snap.updated_at = now;
            }
            let v = fused.evaluate_rms(pcm_rms(chunk), now, Some(snap));
            let t_ms = i * 20;
            if v.onset_triggered && onset.is_none() {
                onset = Some(t_ms);
            }
            if onset.is_some() && offset.is_none() && !v.speech_active {
                offset = Some(t_ms);
            }
            if t_ms >= gt_start && t_ms < gt_end {
                speech_frames += 1;
                if v.speech_active {
                    active_in_speech += 1;
                }
            }
        }
        if let Some(o) = onset {
            detected += 1;
            onset_deltas.push(o as i64 - gt_start as i64);
            if let Some(off) = offset {
                offset_deltas.push(off as i64 - gt_end as i64);
            }
            active_ratios.push(active_in_speech as f64 / speech_frames.max(1) as f64);
        }
    }
    let avg = |v: &[i64]| -> f64 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<i64>() as f64 / v.len() as f64
        }
    };
    let avg_ratio = active_ratios.iter().sum::<f64>() / active_ratios.len().max(1) as f64;
    report.record(
        "vad",
        "onset_offset_accuracy_10_commands",
        detected == 10
            && avg(&onset_deltas) <= 120.0
            && (550.0..=900.0).contains(&avg(&offset_deltas))
            && avg_ratio >= 0.85,
        format!(
            "detected={detected}/10 onset_avg={:+.1}ms offset_after_speech_avg={:+.1}ms active_speech_coverage={:.1}%",
            avg(&onset_deltas),
            avg(&offset_deltas),
            avg_ratio * 100.0
        ),
    );

    // False positive rate on 10 s non-speech scenarios (500 frames each).
    let noise_cases: Vec<(&str, Vec<i16>)> = vec![
        ("digital_silence", vec![0i16; 160_000]),
        (
            "quiet_room_noise_0.008",
            generate_noise_pcm(160_000, 0.008, 42),
        ),
        ("fan_noise_0.018", generate_noise_pcm(160_000, 0.018, 99)),
        (
            "low_rumble_50Hz_0.030",
            generate_sine_pcm(160_000, 16_000, 50.0, 0.042),
        ),
        (
            "pure_tone_440Hz_0.030",
            generate_sine_pcm(160_000, 16_000, 440.0, 0.042),
        ),
        ("loud_noise_0.060", generate_noise_pcm(160_000, 0.060, 7)),
    ];
    let mut fp_details = Vec::new();
    let mut worst_fp = 0.0f64;
    for (label, samples) in &noise_cases {
        let total = samples.len() / frame_samples;
        let mut v = CappedHysteresisRmsVad::new(0.008, 0.60);
        ctrl.reset_stream_state();
        let mut fp = 0usize;
        for (i, chunk) in samples.chunks_exact(frame_samples).enumerate() {
            let f32_chunk: Vec<f32> = chunk.iter().map(|&s| f32::from(s) / 32_768.0).collect();
            let _ = ctrl.push_audio_float_16k(&f32_chunk);
            let mut snap = ctrl.latest_snapshot();
            let now = 1000.0 + (i * 20) as f64 / 1000.0;
            if snap.updated_at > 0.0 {
                snap.updated_at = now;
            }
            let verdict = v.evaluate_rms(pcm_rms(chunk), now, Some(snap));
            if verdict.is_speech {
                fp += 1;
                if std::env::var_os("CUE_QA_DEBUG").is_some() && fp <= 4 {
                    println!(
                        "  VAD_DEBUG {label} frame={i} rms={:.4} silero={} fa={} prob={:.3} snap_updated={:.3} now={:.3} onset={:.4}",
                        verdict.rms,
                        verdict.used_silero,
                        verdict.is_speech,
                        snap.probability,
                        snap.updated_at,
                        now,
                        verdict.thresholds.onset
                    );
                }
            }
        }
        let pct = fp as f64 * 100.0 / total as f64;
        worst_fp = worst_fp.max(pct);
        fp_details.push(format!("{label}={pct:.1}%"));
    }
    report.record(
        "vad",
        "false_positive_rate_non_speech",
        worst_fp <= 5.0,
        fp_details.join(" "),
    );

    // Short-command clipping across gains.
    let mut clip_details = Vec::new();
    let mut all_ok = true;
    for gain in [1.0f32, 0.25, 0.12] {
        let mut clipped = 0usize;
        for file in ["04_scroll_down.wav", "05_close_tab.wav"] {
            let Some(pcm) = loaded.get(file) else {
                continue;
            };
            let scaled = pad_pcm(&scale_pcm(pcm, gain), 400, 700, 16_000);
            let (gt_start, gt_end) = speech_bounds_ms(&pad_pcm(pcm, 400, 700, 16_000), 16_000);
            let gt_len = gt_end.saturating_sub(gt_start).max(1);
            fused.reset();
            ctrl.reset_stream_state();
            let mut active_ms = 0usize;
            for (i, chunk) in scaled.chunks_exact(frame_samples).enumerate() {
                let f32_chunk: Vec<f32> = chunk.iter().map(|&s| f32::from(s) / 32_768.0).collect();
                let _ = ctrl.push_audio_float_16k(&f32_chunk);
                let mut snap = ctrl.latest_snapshot();
                let now = 1000.0 + (i * 20) as f64 / 1000.0;
                if snap.updated_at > 0.0 {
                    snap.updated_at = now;
                }
                let v = fused.evaluate_rms(pcm_rms(chunk), now, Some(snap));
                let t_ms = i * 20;
                if t_ms >= gt_start && t_ms < gt_end && v.speech_active {
                    active_ms += 20;
                }
            }
            if active_ms * 100 < gt_len * 70 {
                clipped += 1;
            }
        }
        if clipped > 0 {
            all_ok = false;
        }
        clip_details.push(format!("gain={gain:.2}x:clipped={clipped}/2"));
    }
    report.record(
        "vad",
        "short_command_clipping_across_gains",
        all_ok,
        clip_details.join(" "),
    );
    let _ = corpus_dir;
}

fn scalar_16k(u: &Utterance) -> Option<()> {
    match u.kind {
        "short" | "numbers" | "app+channel" | "brand" | "cancel" | "steer" | "wake"
        | "20-words" | "app" | "fast" | "slow" | "phrase" | "question" | "multi-step"
        | "punctuation" | "noisy" | "silence" | "clipped" | "tiny" | "over-15s" | "long-28s" => {
            Some(())
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Section 2b: VoiceController end-to-end (real Parakeet + real WAV speech)
// ---------------------------------------------------------------------------

fn frames_from_pcm(pcm: &[i16], lead_ms: usize, trail_ms: usize) -> Vec<AudioFrame> {
    let padded = pad_pcm(pcm, lead_ms, trail_ms, 16_000);
    let mut frames = Vec::new();
    for (i, chunk) in padded.as_chunks::<320>().0.iter().enumerate() {
        frames.push(AudioFrame::new(chunk.to_vec(), 16_000, 1, (i * 20) as u64));
    }
    frames
}

async fn run_controller_qa(report: &mut Report, corpus_dir: &Path) {
    let Ok((_, calc_pcm)) = read_wav_pcm16_mono(&corpus_dir.join("01_open_calculator.wav")) else {
        report.record(
            "controller",
            "ptt_live_transcribe_stop_finalizes",
            false,
            "missing 01_open_calculator.wav".into(),
        );
        return;
    };
    let stt = ParakeetLocalStt::auto_discover(ParakeetModelChoice::EnglishV2);
    let _ = stt.warm_load();

    // Push-to-talk: capture (mock) -> VAD -> real Parakeet STT -> stop() finalizes transcript.
    let frames = frames_from_pcm(&calc_pcm, 400, 600);
    let total_frames = frames.len();
    let capture = MockAudioCapture::from_frames(16_000, 1, frames);
    let mut controller = VoiceController::new(
        capture,
        VoiceActivityDetector::with_default_config(),
        ParakeetLocalStt::auto_discover(ParakeetModelChoice::EnglishV2),
    );
    let start_event = controller.start(ListeningMode::PushToTalk);
    let mut events = Vec::new();
    if start_event == ControllerEvent::Listening {
        for _ in 0..total_frames + 3 {
            if let Some(ev) = controller.step().await {
                events.push(ev);
            }
        }
        let t = Instant::now();
        events.extend(controller.stop().await);
        let stop_ms = t.elapsed().as_secs_f64() * 1000.0;
        let final_text = events.iter().find_map(|e| match e {
            ControllerEvent::FinalTranscript {
                text,
                via_wake_word,
            } => Some((text.clone(), *via_wake_word)),
            _ => None,
        });
        let ok = start_event == ControllerEvent::Listening
            && final_text
                .as_ref()
                .is_some_and(|(t, wake)| !*wake && t.to_lowercase().contains("open calculator"))
            && events.iter().any(|e| matches!(e, ControllerEvent::Stopped));
        report.record(
            "controller",
            "ptt_live_transcribe_stop_finalizes",
            ok,
            format!(
                "start={start_event:?} final={final_text:?} stop_ms={stop_ms:.1} events={events:?}"
            ),
        );
    } else {
        report.record(
            "controller",
            "ptt_live_transcribe_stop_finalizes",
            false,
            format!("start failed: {start_event:?}"),
        );
    }

    // Push-to-talk cancel drops audio and returns Stopped with no transcript.
    let frames = frames_from_pcm(&calc_pcm, 100, 100);
    let capture = MockAudioCapture::from_frames(16_000, 1, frames);
    let mut controller = VoiceController::new(
        capture,
        VoiceActivityDetector::with_default_config(),
        ParakeetLocalStt::auto_discover(ParakeetModelChoice::EnglishV2),
    );
    let _ = controller.start(ListeningMode::PushToTalk);
    for _ in 0..4 {
        let _ = controller.step().await;
    }
    let cancel_events = controller.cancel();
    let ok = cancel_events
        .iter()
        .any(|e| matches!(e, ControllerEvent::Stopped))
        && !cancel_events
            .iter()
            .any(|e| matches!(e, ControllerEvent::FinalTranscript { .. }))
        && !controller.is_listening();
    report.record(
        "controller",
        "ptt_cancel_discards_without_transcript",
        ok,
        format!("events={cancel_events:?}"),
    );

    // Wake word: "Hey Cue, open GitHub" -> VAD turn end -> real Parakeet -> lexicon -> wake strip.
    if let Ok((_, wake_pcm)) = read_wav_pcm16_mono(&corpus_dir.join("10_hey_cue_github.wav")) {
        let frames = frames_from_pcm(&wake_pcm, 300, 2500);
        let total_frames = frames.len();
        let capture = MockAudioCapture::from_frames(16_000, 1, frames);
        let mut controller = VoiceController::new(
            capture,
            VoiceActivityDetector::with_default_config(),
            ParakeetLocalStt::auto_discover(ParakeetModelChoice::EnglishV2),
        );
        let start_event = controller.start(ListeningMode::WakeWord);
        let mut events = Vec::new();
        if start_event == ControllerEvent::Listening {
            for _ in 0..total_frames {
                if let Some(ev) = controller.step().await {
                    events.push(ev);
                }
            }
        }
        events.extend(controller.stop().await);
        let final_text = events.iter().find_map(|e| match e {
            ControllerEvent::FinalTranscript {
                text,
                via_wake_word,
            } => Some((text.clone(), *via_wake_word)),
            _ => None,
        });
        let ok = final_text
            .as_ref()
            .is_some_and(|(t, wake)| *wake && t.to_lowercase().contains("open github"));
        report.record(
            "controller",
            "wake_word_live_turn_end_and_strip",
            ok,
            format!("start={start_event:?} final={final_text:?} events={events:?}"),
        );
        let emissions = controller.drain_steer_emissions();
        let has_final = emissions.iter().any(
            |e| matches!(e, SteerEmission::Final(t) if t.to_lowercase().contains("open github")),
        );
        report.record(
            "controller",
            "wake_word_steerer_emits_final_on_stop",
            has_final,
            format!("steer_emissions={emissions:?}"),
        );
    }
}

// ---------------------------------------------------------------------------
// Section 4: StreamingSteerer
// ---------------------------------------------------------------------------

async fn run_steerer_qa(report: &mut Report, loaded: &BTreeMap<String, Vec<i16>>) {
    let mut launch_lead_ms = Vec::new();
    let mut launch_details = Vec::new();
    let mut all_launched = true;
    let mut used_total_us = 0.0f64;
    let mut used_count = 0usize;
    for u in &CORPUS[..24] {
        let Some(pcm) = loaded.get(u.file) else {
            continue;
        };
        if pcm.is_empty() {
            continue;
        }
        let normalized = normalize_stt_transcript(u.expected);
        let words: Vec<&str> = normalized.split_whitespace().collect();
        let (s_ms, e_ms) = speech_bounds_ms(pcm, 16_000);
        let speech_ms = e_ms.saturating_sub(s_ms).max(200);
        let mut steerer = StreamingSteerer::default();
        let mut launch_idx = None;
        let mut launch_text = String::new();
        let mut cancelled = false;
        let t0 = Instant::now();
        for i in 1..=words.len() {
            let partial = words[..i].join(" ");
            match steerer.feed_partial(&partial) {
                Some(SteerEmission::EarlyLaunch(cmd)) if launch_idx.is_none() => {
                    launch_idx = Some(i);
                    launch_text = cmd;
                }
                Some(SteerEmission::Cancel { .. }) => cancelled = true,
                _ => {}
            }
        }
        let _ = steerer.finish();
        used_total_us += t0.elapsed().as_secs_f64() * 1e6;
        used_count += 1;
        match (u.kind, launch_idx, cancelled) {
            ("cancel", _, true) => {
                launch_details.push(format!("{}:CANCEL@instant", u.file));
            }
            (_, Some(idx), _) => {
                let remaining = words.len().saturating_sub(idx) as f64 / words.len().max(1) as f64;
                let lead = remaining * speech_ms as f64;
                launch_lead_ms.push(lead);
                launch_details.push(format!(
                    "{}:launch@word{idx}/{}:\"{launch_text}\"(+{lead:.0}ms)",
                    u.file,
                    words.len()
                ));
            }
            _ => {
                if words.len() >= 3 {
                    all_launched = false;
                }
                launch_details.push(format!("{}:NO_LAUNCH(words={})", u.file, words.len()));
            }
        }
    }
    let avg_lead = if launch_lead_ms.is_empty() {
        0.0
    } else {
        launch_lead_ms.iter().sum::<f64>() / launch_lead_ms.len() as f64
    };
    let max_lead = launch_lead_ms.iter().copied().fold(0.0f64, f64::max);
    report.record(
        "steerer",
        "early_launch_across_24_commands",
        all_launched,
        format!("early_launches={} avg_est_lead={avg_lead:.0}ms max_est_lead={max_lead:.0}ms avg_feed={:.1}us/utterance", launch_lead_ms.len(), used_total_us / used_count.max(1) as f64),
    );
    for d in &launch_details {
        println!("  STEER {d}");
    }

    // Cancel intents exactness.
    let cancel_cases: &[(&str, CancelIntent)] = &[
        ("Scratch that", CancelIntent::ScratchActive),
        ("Never mind", CancelIntent::ScratchActive),
        ("Actually never mind", CancelIntent::ScratchActive),
        ("Undo that", CancelIntent::ScratchActive),
        ("Stop", CancelIntent::StopAll),
        ("Please stop", CancelIntent::StopAll),
        ("Stop everything", CancelIntent::StopAll),
        ("Cancel everything", CancelIntent::StopAll),
        ("Don't do the previous task", CancelIntent::DropPrevious),
        ("Drop previous", CancelIntent::DropPrevious),
    ];
    let mut cancel_ok = 0usize;
    for (phrase, expected) in cancel_cases {
        let mut steerer = StreamingSteerer::default();
        let words: Vec<&str> = phrase.split_whitespace().collect();
        let mut got = None;
        for i in 1..=words.len() {
            if let Some(SteerEmission::Cancel { intent, .. }) =
                steerer.feed_partial(&words[..i].join(" "))
            {
                got = Some(intent);
                break;
            }
        }
        let _ = steerer.finish();
        if got == Some(*expected) {
            cancel_ok += 1;
        } else {
            println!("  STEER cancel mismatch phrase={phrase:?} got={got:?} expected={expected:?}");
        }
    }
    report.record(
        "steerer",
        "cancel_intents_detected_mid_partial",
        cancel_ok == cancel_cases.len(),
        format!("{cancel_ok}/{} phrases", cancel_cases.len()),
    );

    // Mid-sentence cancel preempts earlier early launch.
    let mut steerer = StreamingSteerer::default();
    let e1 = steerer.feed_partial("Open YouTube");
    let e2 = steerer.feed_partial("Open YouTube and scratch");
    let e3 = steerer.feed_partial("Open YouTube and scratch that");
    let fin = steerer.finish();
    let ok = matches!(e1, Some(SteerEmission::EarlyLaunch(_)))
        && matches!(e2, None | Some(SteerEmission::SteerUpdate(_)))
        && matches!(
            e3,
            Some(SteerEmission::Cancel {
                intent: CancelIntent::ScratchActive,
                ..
            })
        )
        && fin.is_none();
    report.record(
        "steerer",
        "mid_reply_cancel_preempts_launch",
        ok,
        format!(
            "early={} mid={} cancel={} finish={}",
            e1.is_some(),
            e2.is_some(),
            matches!(e3, Some(SteerEmission::Cancel { .. })),
            fin.is_some()
        ),
    );

    // No false cancel on phrases containing stop as a noun/verb in command context.
    let mut guard_ok = true;
    for phrase in [
        "Open bus stop",
        "Open the stopwatch app",
        "Go to stop and shop",
    ] {
        let mut s = StreamingSteerer::default();
        for i in 1..=phrase.split_whitespace().count() {
            let p = phrase
                .split_whitespace()
                .take(i)
                .collect::<Vec<_>>()
                .join(" ");
            if let Some(SteerEmission::Cancel { .. }) = s.feed_partial(&p) {
                guard_ok = false;
                println!("  STEER false cancel on {phrase:?} at {p:?}");
            }
        }
        let _ = s.finish();
    }
    report.record(
        "steerer",
        "no_false_cancel_on_command_context",
        guard_ok,
        "3 guard phrases".to_string(),
    );

    // Wake-word normalization: "Hey Q" -> "hey Cue", early launch must not fire on "open" alone.
    let normalized = normalize_stt_transcript("Hey Q, open GitHub");
    let mut s = StreamingSteerer::default();
    let mut launches = Vec::new();
    let words: Vec<&str> = normalized.split_whitespace().collect();
    for i in 1..=words.len() {
        if let Some(SteerEmission::EarlyLaunch(cmd)) = s.feed_partial(&words[..i].join(" ")) {
            launches.push((i, cmd));
            break;
        }
    }
    let _ = s.finish();
    let wake_ok = normalized.to_lowercase().contains("hey cue")
        && launches
            .first()
            .is_some_and(|(_, cmd)| cmd.to_lowercase().contains("github"));
    report.record(
        "steerer",
        "hey_q_wake_word_normalization_early_launch",
        wake_ok,
        format!("normalized={normalized:?} launch={launches:?}"),
    );
}

// ---------------------------------------------------------------------------
// Section 5: TTS & barge-in
// ---------------------------------------------------------------------------

struct NoopPcmOutput;
impl PcmAudioOutput for NoopPcmOutput {
    fn play_24k_mono(
        &self,
        _pcm_le: Vec<u8>,
        _initial_volume: f32,
    ) -> Result<Arc<dyn PcmPlaybackHandle>, TtsError> {
        Err(TtsError::SynthesisFailed("NoopPcmOutput".into()))
    }
}

struct SlowSystemFallback {
    duration: Duration,
    started: std::sync::Mutex<Option<Instant>>,
    spoken: std::sync::Mutex<Vec<String>>,
    cut_off: AtomicUsize,
    stop_calls: AtomicUsize,
}

impl SystemSpeechFallback for SlowSystemFallback {
    fn speak_system(&self, sentence: &str, _speed: ReplyVoiceSpeed) -> Result<(), TtsError> {
        if self.is_system_speaking() {
            self.cut_off.fetch_add(1, Ordering::SeqCst);
        }
        *self.started.lock().unwrap() = Some(Instant::now());
        self.spoken.lock().unwrap().push(sentence.to_string());
        Ok(())
    }
    fn stop_system(&self) {
        self.stop_calls.fetch_add(1, Ordering::SeqCst);
        *self.started.lock().unwrap() = None;
    }
    fn is_system_speaking(&self) -> bool {
        self.started
            .lock()
            .unwrap()
            .is_some_and(|started| started.elapsed() < self.duration)
    }
}

async fn run_tts_qa(report: &mut Report) {
    // Real macOS say synthesis to WAV (non-audible), latency + RTF.
    let reply =
        "Opening Calculator and computing twelve plus thirty four. The answer is forty six.";
    let tmp_wav = PathBuf::from(format!(
        "/private/tmp/cue-oc1-tts-{}.wav",
        std::process::id()
    ));
    let t0 = Instant::now();
    let output = ProcCommand::new("say")
        .args([
            "-o",
            tmp_wav.to_str().unwrap(),
            "--file-format=WAVE",
            "--data-format=LEI16@24000",
            reply,
        ])
        .output();
    let synth_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (wav_ok, audio_s, rtf) = match output {
        Ok(out) if out.status.success() => {
            let bytes = std::fs::read(&tmp_wav).unwrap_or_default();
            let decoded =
                decode_wav_to_pcm16_16k_mono(&bytes).map(|pcm| pcm.len() as f64 / 16_000.0);
            match decoded {
                Ok(secs) => (
                    true,
                    secs,
                    if secs > 0.0 {
                        (synth_ms / 1000.0) / secs
                    } else {
                        0.0
                    },
                ),
                Err(err) => {
                    println!("  TTS decode error: {err}");
                    (false, 0.0, 0.0)
                }
            }
        }
        _ => (false, 0.0, 0.0),
    };
    let _ = std::fs::remove_file(&tmp_wav);
    report.record(
        "tts",
        "system_tts_say_synthesis_2_sentences",
        wav_ok && audio_s > 1.0 && synth_ms < 3000.0,
        format!("synth_ms={synth_ms:.1} audio_s={audio_s:.2} rtf={rtf:.3}"),
    );

    // SystemTts subprocess spawn + SIGKILL + reap latency (barge-in upper bound).
    let mut kill_times = Vec::new();
    let mut spawn_ok = true;
    for i in 0..5 {
        let path = format!("/private/tmp/cue-oc1-barge-{}-{i}.aiff", std::process::id());
        let t = Instant::now();
        match ProcCommand::new("say")
            .args([
                "-o",
                &path,
                "This is a long sentence that will be interrupted immediately by barge in cancellation.",
            ])
            .spawn()
        {
            Ok(mut child) => {
                let _ = child.kill();
                let _ = child.wait();
                kill_times.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            Err(err) => {
                spawn_ok = false;
                println!("  TTS spawn error: {err}");
            }
        }
        let _ = std::fs::remove_file(&path);
    }
    let avg_kill = if kill_times.is_empty() {
        0.0
    } else {
        kill_times.iter().sum::<f64>() / kill_times.len() as f64
    };
    let max_kill = kill_times.iter().copied().fold(0.0f64, f64::max);
    report.record(
        "tts",
        "system_say_subprocess_barge_in_kill",
        spawn_ok && max_kill < 50.0,
        format!(
            "avg={avg_kill:.2}ms max={max_kill:.2}ms over {} runs",
            kill_times.len()
        ),
    );

    // DarianTtsPlayer::barge_in idle latency (100 runs).
    let player = DarianTtsPlayer::with_components(
        ParadeeVoiceSpeaker::new(),
        Arc::new(NoopPcmOutput),
        Arc::new(SystemTts::new()),
        Duration::from_secs(8),
    );
    let mut barge_us = Vec::new();
    for _ in 0..100 {
        let t = Instant::now();
        player.barge_in();
        barge_us.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let avg_barge = barge_us.iter().sum::<f64>() / barge_us.len() as f64;
    let max_barge = barge_us.iter().copied().fold(0.0f64, f64::max);
    report.record(
        "tts",
        "darian_player_barge_in_idle_latency",
        max_barge < 500.0,
        format!("mean={avg_barge:.2}us max={max_barge:.2}us over 100 runs"),
    );

    // Multi-sentence system fallback waits for each sentence (regression for cut-off bug).
    let slow = Arc::new(SlowSystemFallback {
        duration: Duration::from_millis(35),
        started: std::sync::Mutex::new(None),
        spoken: std::sync::Mutex::new(Vec::new()),
        cut_off: AtomicUsize::new(0),
        stop_calls: AtomicUsize::new(0),
    });
    let player = DarianTtsPlayer::with_components(
        ParadeeVoiceSpeaker::new(),
        Arc::new(NoopPcmOutput),
        slow.clone(),
        Duration::from_secs(8),
    );
    let t = Instant::now();
    let outcome = player
        .speak(
            "Opening Calculator. Calculating twelve plus thirty four. The answer is forty six.",
            CueVoiceChoice::System,
            ReplyVoiceSpeed::Normal,
        )
        .await;
    let elapsed_ms = t.elapsed().as_secs_f64() * 1000.0;
    let ok = outcome.engine_used == ReplyVoiceEngine::SystemVoice
        && outcome.sentences_spoken == 3
        && !outcome.was_cancelled
        && slow.spoken.lock().unwrap().len() == 3
        && slow.cut_off.load(Ordering::SeqCst) == 0
        && elapsed_ms >= 100.0;
    report.record(
        "tts",
        "multi_sentence_system_fallback_no_cutoff",
        ok,
        format!(
            "sentences={} engine={:?} cut_offs={} elapsed_ms={elapsed_ms:.1}",
            outcome.sentences_spoken,
            outcome.engine_used,
            slow.cut_off.load(Ordering::SeqCst)
        ),
    );

    // Real barge-in mid multi-sentence reply cancels promptly.
    let slow = Arc::new(SlowSystemFallback {
        duration: Duration::from_millis(120),
        started: std::sync::Mutex::new(None),
        spoken: std::sync::Mutex::new(Vec::new()),
        cut_off: AtomicUsize::new(0),
        stop_calls: AtomicUsize::new(0),
    });
    let player = DarianTtsPlayer::with_components(
        ParadeeVoiceSpeaker::new(),
        Arc::new(NoopPcmOutput),
        slow.clone(),
        Duration::from_secs(8),
    );
    let p2 = player.clone();
    let t = Instant::now();
    let task = tokio::spawn(async move {
        p2.speak(
            "First sentence is long enough. Second sentence is also long. Third sentence too. Fourth sentence here.",
            CueVoiceChoice::System,
            ReplyVoiceSpeed::Normal,
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(30)).await;
    let barge_started = Instant::now();
    player.barge_in();
    let barge_call_ms = barge_started.elapsed().as_secs_f64() * 1000.0;
    let outcome = task.await.unwrap();
    let total_ms = t.elapsed().as_secs_f64() * 1000.0;
    let ok = outcome.was_cancelled
        && slow.spoken.lock().unwrap().len() == 1
        && slow.cut_off.load(Ordering::SeqCst) == 0
        && total_ms < 300.0;
    report.record(
        "tts",
        "barge_in_mid_multi_sentence_reply",
        ok,
        format!(
            "was_cancelled={} spoken={} barge_call_ms={barge_call_ms:.2} total_ms={total_ms:.1}",
            outcome.was_cancelled,
            slow.spoken.lock().unwrap().len()
        ),
    );

    // Paradee idle let_go + real cache discovery + CLI absence fallback.
    let speaker = ParadeeVoiceSpeaker::with_backends(
        cue_audio::tts::default_voices_dir()
            .unwrap_or_else(|| PathBuf::from("/private/tmp"))
            .join("paradee"),
        cue_audio::tts::default_paradee_cache_search_dirs(),
        Duration::from_millis(60),
        Duration::from_secs(6),
        Arc::new(HttpVoiceAssetFetcher::new()),
        Arc::new(LocalParadeeCliSynthesizer),
    );
    let downloaded = speaker.is_downloaded(CueVoiceChoice::ParadeeHeart);
    let warmed = speaker.warm_up(CueVoiceChoice::ParadeeHeart);
    let mem_warm = speaker.loaded_memory_bytes();
    tokio::time::sleep(Duration::from_millis(120)).await;
    let mem_idle = speaker.loaded_memory_bytes();
    let t = Instant::now();
    let render = speaker
        .render_sentence_pcm(
            "Opening Calculator.",
            CueVoiceChoice::ParadeeHeart,
            ReplyVoiceSpeed::Normal,
        )
        .await;
    let render_ms = t.elapsed().as_secs_f64() * 1000.0;
    report.record(
        "tts",
        "paradee_cache_idle_let_go_and_cli_fallback",
        downloaded == warmed && mem_warm > 0 && mem_idle == 0 && render.is_none(),
        format!("downloaded={downloaded} warmed={warmed} mem_warm={mem_warm} mem_after_idle={mem_idle} render_some={} render_ms={render_ms:.2}", render.is_some()),
    );

    // Voice resolution: best available voice & Darian helper discovery.
    let helper = cue_audio::tts::discover_darian_helper(CueVoiceChoice::DarianClear);
    let best = DarianTtsPlayer::best_available_voice(|v| {
        helper.is_some() && v == CueVoiceChoice::DarianClear
    });
    report.record(
        "tts",
        "darian_helper_discovery_and_best_voice",
        best == CueVoiceChoice::System,
        format!("helper={helper:?} best_available={:?}", best.id()),
    );
}

// ---------------------------------------------------------------------------
// Section 1: Parakeet live STT
// ---------------------------------------------------------------------------

async fn run_parakeet_qa(
    report: &mut Report,
    corpus_dir: &Path,
    loaded: &mut BTreeMap<String, Vec<i16>>,
) {
    let stt = ParakeetLocalStt::auto_discover(ParakeetModelChoice::EnglishV2);
    let cache = stt.resolved_cache();
    let available = stt.is_available();
    report.record(
        "parakeet",
        "model_discovery",
        available && stt.backend_label() == "CoreML",
        format!(
            "backend={} available={} model={:?}",
            stt.backend_label(),
            available,
            cache.as_ref().map(|c| &c.root_dir)
        ),
    );
    if !available {
        return;
    }

    // Cold first-call (no explicit warm_load) on a fresh process/unloaded model.
    ParakeetLocalStt::unload_cached_models();
    let first_file = corpus_dir.join("01_open_calculator.wav");
    let first_bytes = std::fs::read(&first_file).unwrap_or_default();
    let t_cold = Instant::now();
    let cold_res = stt
        .transcribe_wav(&first_bytes, &SttConfig::default())
        .await;
    let cold_call_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    let cold_text = cold_res
        .as_ref()
        .map(|c| c.text.clone())
        .unwrap_or_default();
    report.record(
        "parakeet",
        "first_call_cold_without_warm_load",
        cold_res.is_ok() && cold_text.to_lowercase().contains("calculator"),
        format!("cold_first_call_ms={cold_call_ms:.1} text={cold_text:?}"),
    );

    // Explicit warm load after unload.
    ParakeetLocalStt::unload_cached_models();
    let rss_before = rss_kb();
    let t_warm = Instant::now();
    let warm_res = stt.warm_load();
    let cold_load_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    let rss_loaded = rss_kb();
    report.record(
        "parakeet",
        "warm_load_coreml_models",
        warm_res.is_ok(),
        format!("warm_load_ms={cold_load_ms:.1} rss_before_kb={rss_before:?} rss_after_kb={rss_loaded:?}"),
    );

    // Full corpus live transcription with 3 timed warm runs per file.
    let mut raw_errors = 0usize;
    let mut norm_errors = 0usize;
    let mut ref_words = 0usize;
    let mut exact_before = 0usize;
    let mut exact_after = 0usize;
    let mut wer_files = 0usize;
    let mut latencies = Vec::new();
    let mut rtf_samples = Vec::new();
    let mut all_ok = true;
    let mut per_category: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    for u in CORPUS {
        let path = corpus_dir.join(u.file);
        let wav_bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(err) => {
                report.record("parakeet", u.file, false, format!("missing file: {err}"));
                all_ok = false;
                continue;
            }
        };
        let t0 = Instant::now();
        let first = stt.transcribe_wav(&wav_bytes, &SttConfig::default()).await;
        let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let chunk = match first {
            Ok(c) => c,
            Err(err) => {
                report.record(
                    "parakeet",
                    u.file,
                    false,
                    format!("transcribe error: {err}"),
                );
                all_ok = false;
                continue;
            }
        };
        let raw = chunk.text.clone();
        let normalized = normalize_stt_transcript(&raw);
        let audio_ms = chunk.duration_ms.unwrap_or(0) as f64;
        // Warm runs for latency statistics.
        let mut runs = vec![first_ms];
        for _ in 0..2 {
            let t = Instant::now();
            if let Ok(c) = stt.transcribe_wav(&wav_bytes, &SttConfig::default()).await {
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                runs.push(ms);
                let _ = c;
            }
        }
        let mean_ms = runs.iter().sum::<f64>() / runs.len() as f64;
        let rtf = if audio_ms > 0.0 {
            mean_ms / audio_ms
        } else {
            0.0
        };

        let is_edge = matches!(u.kind, "silence" | "tiny" | "empty");
        let (r_err, n_err, words) = if u.expected.is_empty() {
            (norm_words(&raw).len(), norm_words(&normalized).len(), 0)
        } else {
            let (re, w) = word_error_rate(u.expected, &raw);
            let (ne, _) = word_error_rate(u.expected, &normalized);
            (re, ne, w)
        };
        let pass = if is_edge {
            match u.kind {
                "silence" | "empty" => normalized.trim().is_empty(),
                "tiny" => {
                    normalized.trim().is_empty() || normalized.split_whitespace().count() <= 2
                }
                _ => true,
            }
        } else {
            n_err == 0
        };
        if u.expected.is_empty() {
            // Count hallucination words on silence/empty/tiny as errors only for display.
            let _ = (r_err, n_err);
        } else {
            wer_files += 1;
            raw_errors += r_err;
            norm_errors += n_err;
            ref_words += words;
            if r_err == 0 {
                exact_before += 1;
            }
            if n_err == 0 {
                exact_after += 1;
            }
        }
        if u.kind != "tiny" && audio_ms > 300.0 {
            latencies.push(mean_ms);
            rtf_samples.push(rtf);
        }
        let entry = per_category.entry(u.kind.to_string()).or_insert((0, 0, 0));
        entry.0 += 1;
        if pass {
            entry.1 += 1;
        } else {
            entry.2 += 1;
            all_ok = false;
        }
        println!(
            "  PARA {:<26} kind={:<15} audio_ms={:>6.0} mean_ms={:>6.1} rtf={:.3} pass={} raw={:?} norm={:?}",
            u.file,
            u.kind,
            audio_ms,
            mean_ms,
            rtf,
            if pass { "PASS" } else { "FAIL" },
            raw,
            normalized
        );
        if let Ok((sr, pcm)) = read_wav_pcm16_mono(&path)
            && sr == 16_000
            && !pcm.is_empty()
        {
            loaded.insert(u.file.to_string(), pcm);
        }
    }
    let raw_wer = if ref_words > 0 {
        raw_errors as f64 * 100.0 / ref_words as f64
    } else {
        0.0
    };
    let norm_wer = if ref_words > 0 {
        norm_errors as f64 * 100.0 / ref_words as f64
    } else {
        0.0
    };
    let avg_lat = if latencies.is_empty() {
        0.0
    } else {
        latencies.iter().sum::<f64>() / latencies.len() as f64
    };
    let avg_rtf = if rtf_samples.is_empty() {
        0.0
    } else {
        rtf_samples.iter().sum::<f64>() / rtf_samples.len() as f64
    };
    let max_rtf = rtf_samples.iter().copied().fold(0.0f64, f64::max);
    println!(
        "  PARA SUMMARY files={} wer_files={} raw_WER={:.2}% ({}/{}) norm_WER={:.2}% ({}/{}) exact_before={} exact_after={}",
        CORPUS.len(),
        wer_files,
        raw_wer,
        raw_errors,
        ref_words,
        norm_wer,
        norm_errors,
        ref_words,
        exact_before,
        exact_after
    );
    let mut cat_summary = Vec::new();
    for (kind, (total, pass, _fail)) in &per_category {
        cat_summary.push(format!("{kind}={pass}/{total}"));
    }
    report.record(
        "parakeet",
        "live_corpus_all_utterances",
        all_ok,
        format!(
            "{} files | raw_WER={raw_wer:.2}% norm_WER={norm_wer:.2}% | {}",
            CORPUS.len(),
            cat_summary.join(" ")
        ),
    );
    report.record(
        "parakeet",
        "warm_latency_and_rtf_corpus",
        avg_lat < 150.0 && max_rtf < 0.5,
        format!("warm_mean_ms={avg_lat:.1} max_mean_ms={:.1} avg_rtf={avg_rtf:.3} max_rtf={max_rtf:.3} over {} files", latencies.iter().copied().fold(0.0f64, f64::max), latencies.len()),
    );
    report.record(
        "parakeet",
        "voice_lexicon_wer_improvement",
        norm_wer <= raw_wer && exact_after >= exact_before,
        format!("raw_WER={raw_wer:.2}% ({raw_errors}/{ref_words}) -> norm_WER={norm_wer:.2}% ({norm_errors}/{ref_words}); exact {exact_before}/{wer_files} -> {exact_after}/{wer_files}"),
    );

    // Direct PCM edge cases.
    let silence = vec![0i16; 16_000];
    let res_silence = stt
        .transcribe_pcm(&silence, 16_000, 1, &SttConfig::default())
        .await;
    let silence_ok = res_silence.as_ref().is_ok_and(|c| c.text.trim().is_empty());
    report.record(
        "parakeet",
        "edge_direct_pcm_1s_silence",
        silence_ok,
        format!(
            "result={:?}",
            res_silence
                .as_ref()
                .map(|c| &c.text)
                .map_err(|e| e.to_string())
        ),
    );
    let res_empty = stt
        .transcribe_pcm(&[], 16_000, 1, &SttConfig::default())
        .await;
    report.record(
        "parakeet",
        "edge_direct_pcm_empty",
        res_empty.as_ref().is_ok_and(|c| c.text.is_empty()),
        format!(
            "result={:?}",
            res_empty
                .as_ref()
                .map(|c| &c.text)
                .map_err(|e| e.to_string())
        ),
    );
    let res_one = stt
        .transcribe_pcm(&[0i16; 1], 16_000, 1, &SttConfig::default())
        .await;
    report.record(
        "parakeet",
        "edge_direct_pcm_1_sample",
        res_one.is_ok(),
        format!(
            "result={:?}",
            res_one.as_ref().map(|c| &c.text).map_err(|e| e.to_string())
        ),
    );
    let res_short = stt
        .transcribe_pcm(&vec![1234i16; 480], 16_000, 1, &SttConfig::default())
        .await;
    report.record(
        "parakeet",
        "edge_direct_pcm_30ms_tone_no_crash",
        res_short.is_ok(),
        format!(
            "result={:?}",
            res_short
                .as_ref()
                .map(|c| &c.text)
                .map_err(|e| e.to_string())
        ),
    );
    let res_zero_sr = stt
        .transcribe_pcm(&[0i16; 160], 0, 1, &SttConfig::default())
        .await;
    let res_zero_ch = stt
        .transcribe_pcm(&[0i16; 160], 16_000, 0, &SttConfig::default())
        .await;
    report.record(
        "parakeet",
        "edge_invalid_sample_rate_channels_rejected",
        res_zero_sr.is_err() && res_zero_ch.is_err(),
        format!(
            "zero_sr={:?} zero_ch={:?}",
            res_zero_sr.as_ref().err().map(|e| e.to_string()),
            res_zero_ch.as_ref().err().map(|e| e.to_string())
        ),
    );
    let bad_wav = stt
        .transcribe_wav(b"not a wav file at all", &SttConfig::default())
        .await;
    let empty_wav = stt.transcribe_wav(&[], &SttConfig::default()).await;
    report.record(
        "parakeet",
        "edge_invalid_wav_rejected",
        bad_wav.is_err() && empty_wav.is_err(),
        format!(
            "garbage={:?} empty={:?}",
            bad_wav.as_ref().err().map(|e| e.to_string()),
            empty_wav.as_ref().err().map(|e| e.to_string())
        ),
    );

    // Direct non-16k PCM resampling via transcribe_pcm (48k stereo -> 16k mono).
    if let Ok((_, pcm16)) = read_wav_pcm16_mono(&corpus_dir.join("11_calc.wav")) {
        let mut stereo48 = Vec::with_capacity(pcm16.len() * 6);
        for (i, &s) in pcm16.iter().enumerate() {
            let _ = i;
            // Upsample 3x linearly then duplicate channel.
            let prev = if i > 0 {
                f32::from(pcm16[i - 1])
            } else {
                f32::from(s)
            };
            let cur = f32::from(s);
            for k in 0..3 {
                let v = (prev + (cur - prev) * (k as f32 / 3.0)).round() as i16;
                stereo48.push(v);
                stereo48.push(v);
            }
        }
        let t = Instant::now();
        let res = stt
            .transcribe_pcm(&stereo48, 48_000, 2, &SttConfig::default())
            .await;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let text = res.as_ref().map(|c| c.text.clone()).unwrap_or_default();
        let (wer, _) = word_error_rate(
            "Open Calculator and calculate 12 plus 34",
            &normalize_stt_transcript(&text),
        );
        report.record(
            "parakeet",
            "direct_48k_stereo_pcm_resampling",
            res.is_ok() && wer == 0,
            format!("latency_ms={ms:.1} text={text:?} wer={wer}"),
        );
    }

    // Long utterance >15s must not be truncated and boundary words must be intact.
    if let Ok(bytes) = std::fs::read(corpus_dir.join("28_over_15s.wav"))
        && let Ok(c) = stt.transcribe_wav(&bytes, &SttConfig::default()).await
    {
        let text = normalize_stt_transcript(&c.text);
        let ok = text
            .to_lowercase()
            .contains("closest to my current location")
            && !text.contains(". to")
            && text.to_lowercase().contains("coffee shops near me");
        report.record(
            "parakeet",
            "over_15s_overflow_chunk_boundary_stitching",
            ok,
            format!("audio_ms={:?} text={text:?}", c.duration_ms),
        );
    } else {
        report.record(
            "parakeet",
            "over_15s_overflow_chunk_boundary_stitching",
            false,
            "missing or failed 28_over_15s.wav".into(),
        );
    }

    // WAVE_FORMAT_EXTENSIBLE (96 kHz stereo) support.
    if let Ok(bytes) = std::fs::read(corpus_dir.join("33_96k_extensible.wav")) {
        let decoded = decode_wav_to_pcm16_16k_mono(&bytes);
        let truncated = bytes.starts_with(b"RIFF");
        report.record(
            "parakeet",
            "wav_extensible_96k_stereo_decode",
            truncated && decoded.is_ok(),
            format!(
                "decoded_samples={:?} channel/rate=96k/2",
                decoded.as_ref().map(|p| p.len()).map_err(|e| e.to_string())
            ),
        );
    }

    // Memory: 100 back-to-back transcriptions + unload/reload cycles.
    let small_bytes = std::fs::read(corpus_dir.join("04_scroll_down.wav")).unwrap_or_default();
    let rss_start = rss_kb();
    let mut errors = 0usize;
    let t_loop = Instant::now();
    for _ in 0..100 {
        match stt
            .transcribe_wav(&small_bytes, &SttConfig::default())
            .await
        {
            Ok(c) if c.text.to_lowercase().contains("scroll") => {}
            Ok(c) => {
                errors += 1;
                println!("  PARA loop unexpected text: {:?}", c.text);
            }
            Err(_) => errors += 1,
        }
    }
    let loop_ms = t_loop.elapsed().as_secs_f64() * 1000.0;
    let rss_after_loop = rss_kb();
    let growth_mb = match (rss_start, rss_after_loop) {
        (Some(a), Some(b)) => (b as f64 - a as f64) / 1024.0,
        _ => 0.0,
    };
    report.record(
        "parakeet",
        "100_consecutive_inferences_memory_stability",
        errors == 0 && growth_mb < 40.0,
        format!("errors={errors} total_ms={loop_ms:.0} avg_ms={:.1} rss_start_kb={rss_start:?} rss_end_kb={rss_after_loop:?} growth_mb={growth_mb:.1}", loop_ms / 100.0),
    );

    let mut reload_ms = Vec::new();
    let mut reload_ok = true;
    for _ in 0..5 {
        ParakeetLocalStt::unload_cached_models();
        let t = Instant::now();
        if stt.warm_load().is_err() {
            reload_ok = false;
        }
        reload_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        match stt
            .transcribe_wav(&small_bytes, &SttConfig::default())
            .await
        {
            Ok(c) if !c.text.trim().is_empty() => {}
            _ => reload_ok = false,
        }
    }
    ParakeetLocalStt::unload_cached_models();
    let rss_unloaded = rss_kb();
    report.record(
        "parakeet",
        "unload_reload_5_cycles",
        reload_ok,
        format!(
            "load_ms={:.1?} rss_after_unload_kb={rss_unloaded:?}",
            reload_ms
        ),
    );

    // Concurrent transcriptions (4 parallel tasks) must all serialize safely and match.
    ParakeetLocalStt::unload_cached_models();
    let stt = Arc::new(ParakeetLocalStt::auto_discover(
        ParakeetModelChoice::EnglishV2,
    ));
    let t = Instant::now();
    let mut joins = Vec::new();
    for i in 0..4 {
        let stt = stt.clone();
        let bytes = std::fs::read(corpus_dir.join(if i % 2 == 0 {
            "04_scroll_down.wav"
        } else {
            "05_close_tab.wav"
        }))
        .unwrap_or_default();
        joins.push(tokio::spawn(async move {
            stt.transcribe_wav(&bytes, &SttConfig::default())
                .await
                .map(|c| c.text)
        }));
    }
    let mut concurrent_texts = Vec::new();
    let mut concurrent_ok = true;
    for j in joins {
        match j.await {
            Ok(Ok(t)) => concurrent_texts.push(t),
            _ => concurrent_ok = false,
        }
    }
    let expected_ok = concurrent_texts.len() == 4
        && concurrent_texts.iter().enumerate().all(|(i, t)| {
            let want = if i % 2 == 0 { "scroll" } else { "close tab" };
            t.to_lowercase().contains(want)
        });
    report.record(
        "parakeet",
        "concurrent_4_transcriptions_thread_safe",
        concurrent_ok && expected_ok,
        format!(
            "elapsed_ms={:.1} texts={concurrent_texts:?}",
            t.elapsed().as_secs_f64() * 1000.0
        ),
    );
}

#[tokio::main]
async fn main() {
    let corpus_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/private/tmp/cue-voice-qa-corpus"));
    println!("=== AERE CUE VOICE LIVE QA (release) ===");
    println!("corpus_dir={}", corpus_dir.display());

    let mut report = Report::new();
    let mut loaded: BTreeMap<String, Vec<i16>> = BTreeMap::new();

    println!("\n--- 1. PARAKEET COREML LIVE ---");
    run_parakeet_qa(&mut report, &corpus_dir, &mut loaded).await;

    println!("\n--- 2. REAL MICROPHONE CAPTURE (cpal) ---");
    run_microphone_qa(&mut report).await;

    println!("\n--- 2b. VOICE CONTROLLER END-TO-END (real Parakeet) ---");
    run_controller_qa(&mut report, &corpus_dir).await;

    println!("\n--- 3. SILERO VAD ---");
    run_vad_qa(&mut report, &corpus_dir, &loaded).await;

    println!("\n--- 4. STREAMING STEERER ---");
    run_steerer_qa(&mut report, &loaded).await;

    println!("\n--- 5. TTS & BARGE-IN ---");
    run_tts_qa(&mut report).await;

    let all_ok = report.summary();
    if !all_ok {
        std::process::exit(1);
    }
}
