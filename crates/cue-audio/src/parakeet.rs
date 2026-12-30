//! 1:1 port of Swift Cue's `ParakeetLocalSTT`, `SpeechEngineTypes`, and 1-click `VoicePackManager`.
//!
//! Provides:
//! - [`ParakeetModelChoice`]: `EnglishV2` (`parakeet-tdt-0.6b-v2`, ~630 MB) and
//!   `MultilingualUltra` (`parakeet-tdt-0.6b-ultra`, 25 languages).
//! - Cross-platform cache discovery reusing existing Aere Cue, FluidAudio CoreML (macOS),
//!   `sherpa-onnx`, and HuggingFace Hub model caches so users never re-download ~630 MB.
//! - [`VoicePackManager`]: 1-click streaming downloader with throttled progress callbacks,
//!   cooperative cancellation, atomic `.part` rename, and pure-Rust FIPS 180-4 SHA-256 verification.
//! - [`ParakeetLocalStt`]: [`SttProvider`] implementation executing real local Parakeet TDT
//!   inference via `sherpa-onnx-offline` / ONNX runner when cached, and returning
//!   [`SttError::Unavailable`] for seamless [`crate::local_stt::HybridSttProvider`] fallback when uncached.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::process::Command;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::local_stt::default_models_dir;
use crate::stt::{SttConfig, SttError, SttFuture, SttProvider, TranscriptChunk};
use crate::voice_policy::normalize_stt_transcript;

// ---------------------------------------------------------------------------
// ParakeetModelChoice & SpeechEngineTypes (1:1 from Swift)
// ---------------------------------------------------------------------------

/// Selectable local Parakeet TDT 0.6B model variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParakeetModelChoice {
    /// English-only `parakeet-tdt-0.6b-v2` (~630 MB).
    #[serde(rename = "v2")]
    EnglishV2,
    /// Multilingual 25-language `parakeet-tdt-0.6b-ultra` (~640 MB).
    #[serde(rename = "ultra")]
    MultilingualUltra,
}

impl ParakeetModelChoice {
    pub const ALL: [Self; 2] = [Self::EnglishV2, Self::MultilingualUltra];

    /// Stable raw identifier (`"v2"` / `"ultra"`), matching Swift `ParakeetModelChoice.rawValue`.
    pub const fn raw_value(self) -> &'static str {
        match self {
            Self::EnglishV2 => "v2",
            Self::MultilingualUltra => "ultra",
        }
    }

    /// Parse from raw identifier (`"v2"` or `"ultra"`).
    pub fn from_raw(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "v2" | "englishv2" | "parakeet-tdt-0.6b-v2" => Some(Self::EnglishV2),
            "ultra" | "v3" | "multilingualultra" | "parakeet-tdt-0.6b-ultra" => {
                Some(Self::MultilingualUltra)
            }
            _ => None,
        }
    }

    /// Canonical model identifier.
    pub const fn model_id(self) -> &'static str {
        match self {
            Self::EnglishV2 => "parakeet-tdt-0.6b-v2",
            Self::MultilingualUltra => "parakeet-tdt-0.6b-ultra",
        }
    }

    /// Display name for Settings UI (1:1 with Swift `displayName`).
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::EnglishV2 => "English (v2)",
            Self::MultilingualUltra => "Multilingual (Ultra)",
        }
    }

    /// Short name for logs and status pills (1:1 with Swift `shortName`).
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::EnglishV2 => "Parakeet v2",
            Self::MultilingualUltra => "Parakeet Ultra",
        }
    }

    /// Approximate download footprint in bytes (~630 MB).
    pub const fn approx_size_bytes(self) -> u64 {
        match self {
            Self::EnglishV2 => 630_000_000,
            Self::MultilingualUltra => 640_000_000,
        }
    }

    /// Number of supported languages (1 for v2, 25 for Ultra).
    pub const fn language_count(self) -> usize {
        match self {
            Self::EnglishV2 => 1,
            Self::MultilingualUltra => 25,
        }
    }

    /// Language-driven default choice (1:1 with Swift `ParakeetLocalSTT.resolveDefaultChoice`).
    pub fn resolve_default_choice(
        _saved_raw: Option<&str>,
        _has_v2_cached: bool,
        _has_ultra_cached: bool,
        preferred_language: Option<&str>,
    ) -> Self {
        let lang = preferred_language
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        if lang.is_empty() || lang.starts_with("en") {
            Self::EnglishV2
        } else {
            Self::MultilingualUltra
        }
    }
}

/// Active local STT routing mode (1:1 with Swift `STTProviderMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SttProviderMode {
    #[serde(rename = "apple")]
    AppleLocal,
    #[serde(rename = "earlybird")]
    Earlybird,
    #[serde(rename = "parakeet")]
    Parakeet,
}

impl SttProviderMode {
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::AppleLocal => "Apple",
            Self::Earlybird => "Earlybird",
            Self::Parakeet => "Parakeet",
        }
    }

    pub const fn uses_earlybird_trigger_when_available(self) -> bool {
        !matches!(self, Self::AppleLocal)
    }
}

/// Tri-state post-VAD STT refinement outcome (1:1 with Swift `TranscriptionOutcome`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscriptionOutcome {
    Text { text: String, latency_ms: u64 },
    EmptySilence { latency_ms: u64 },
    Unavailable,
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming pure-Rust SHA-256 hasher (FIPS 180-4) for verifying downloaded voice packs.
#[derive(Debug, Clone)]
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        let delta = [a, b, c, d, e, f, g, h];
        for (s, v) in self.state.iter_mut().zip(delta) {
            *s = s.wrapping_add(v);
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf.fill(0);
            self.buf_len = 0;
        } else {
            self.buf[self.buf_len..56].fill(0);
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        let bytes = self.finalize();
        let mut hex = String::with_capacity(64);
        for b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{b:02x}");
        }
        hex
    }
}

/// Compute lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256Hasher::new();
    hasher.update(data);
    hasher.finalize_hex()
}

// ---------------------------------------------------------------------------
// Download progress throttling & labels (1:1 from ParakeetLocalSTT.swift)
// ---------------------------------------------------------------------------

/// Current phase of a voice-pack download.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DownloadPhase {
    Listing,
    Downloading {
        completed_files: usize,
        total_files: usize,
    },
    Verifying,
    Compiling,
}

/// Human-readable progress label (1:1 with Swift `ParakeetLocalSTT.progressLabel`).
pub fn progress_label(phase: DownloadPhase, fraction: f64, name: &str) -> String {
    let pct = (fraction.clamp(0.0, 1.0) * 100.0).round() as u32;
    match phase {
        DownloadPhase::Listing => format!("Preparing {name} download…"),
        DownloadPhase::Downloading {
            completed_files,
            total_files,
        } => {
            if total_files > 0 {
                format!("Downloading {name}: {pct}% ({completed_files} of {total_files} files)")
            } else {
                format!("Downloading {name}: {pct}%")
            }
        }
        DownloadPhase::Verifying => format!("Verifying {name}: {pct}%"),
        DownloadPhase::Compiling => format!("Preparing {name} for on-device inference: {pct}%"),
    }
}

#[derive(Debug)]
struct ThrottleState {
    last_fraction: f64,
    last_label_prefix: String,
    last_emit_at: Option<Instant>,
}

/// Rate limiter for download-progress callbacks (1:1 with Swift `DownloadProgressThrottle`).
#[derive(Debug)]
pub struct DownloadProgressThrottle {
    state: Mutex<ThrottleState>,
}

impl Default for DownloadProgressThrottle {
    fn default() -> Self {
        Self::new()
    }
}

impl DownloadProgressThrottle {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(ThrottleState {
                last_fraction: -1.0,
                last_label_prefix: String::new(),
                last_emit_at: None,
            }),
        }
    }

    pub fn should_emit(&self, fraction: f64, label: &str) -> bool {
        self.should_emit_at(fraction, label, Instant::now())
    }

    pub fn should_emit_at(&self, fraction: f64, label: &str, now: Instant) -> bool {
        let mut s = self
            .state
            .lock()
            .expect("DownloadProgressThrottle mutex poisoned");
        let prefix: String = label.chars().take(12).collect();
        let phase_changed = prefix != s.last_label_prefix;
        let moved = fraction - s.last_fraction >= 0.01;
        let finished = fraction >= 1.0 && s.last_fraction < 1.0;
        let spaced = s
            .last_emit_at
            .is_none_or(|prev| now.duration_since(prev) >= Duration::from_millis(150));
        if !(phase_changed || finished || (moved && spaced)) {
            return false;
        }
        s.last_fraction = fraction;
        s.last_label_prefix = prefix;
        s.last_emit_at = Some(now);
        true
    }
}

// ---------------------------------------------------------------------------
// Cross-platform Parakeet cache discovery (Aere Cue, FluidAudio, sherpa-onnx, HF)
// ---------------------------------------------------------------------------

/// Origin of a discovered local Parakeet model cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParakeetCacheSource {
    /// Aere Cue's own models directory (`.../models/parakeet/<model_id>`).
    AereCue,
    /// macOS Swift Cue / FluidAudio CoreML cache (`~/Library/Application Support/FluidAudio/Models/...`).
    FluidAudioCoreMl,
    /// Local `sherpa-onnx` model cache.
    SherpaOnnx,
    /// HuggingFace Hub cache (`~/.cache/huggingface/hub/models--...`).
    HuggingFaceHub,
}

/// Discovered ONNX transducer bundle (`encoder`, `decoder`, `joiner`, `tokens.txt`) inside a model dir.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParakeetOnnxBundle {
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub joiner: PathBuf,
    pub tokens: PathBuf,
}

/// Located cached Parakeet model directory and its detected format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParakeetCacheLocation {
    pub choice: ParakeetModelChoice,
    pub source: ParakeetCacheSource,
    pub root_dir: PathBuf,
    pub onnx_bundle: Option<ParakeetOnnxBundle>,
    pub has_coreml_bundle: bool,
}

/// Inspect `dir` (and one level of HuggingFace `snapshots/*` subdirectories) for an ONNX Parakeet TDT bundle.
pub fn detect_onnx_bundle(dir: &Path) -> Option<ParakeetOnnxBundle> {
    if let Some(bundle) = detect_onnx_bundle_direct(dir) {
        return Some(bundle);
    }
    let snapshots = dir.join("snapshots");
    if snapshots.is_dir()
        && let Ok(entries) = std::fs::read_dir(&snapshots)
    {
        let mut subdirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();
        for sub in subdirs.into_iter().rev() {
            if let Some(bundle) = detect_onnx_bundle_direct(&sub) {
                return Some(bundle);
            }
        }
    }
    None
}

fn detect_onnx_bundle_direct(dir: &Path) -> Option<ParakeetOnnxBundle> {
    if !dir.is_dir() {
        return None;
    }
    let mut encoder = None;
    let mut decoder = None;
    let mut joiner = None;
    let mut tokens = None;

    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    for path in files {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let low = name.to_ascii_lowercase();
        if low.ends_with(".onnx") {
            if low.contains("encoder") && encoder.is_none() {
                encoder = Some(path);
            } else if low.contains("decoder") && decoder.is_none() {
                decoder = Some(path);
            } else if low.contains("joiner") && joiner.is_none() {
                joiner = Some(path);
            }
        } else if low == "tokens.txt" || low.ends_with("tokens.txt") {
            tokens = Some(path);
        }
    }

    Some(ParakeetOnnxBundle {
        encoder: encoder?,
        decoder: decoder?,
        joiner: joiner?,
        tokens: tokens?,
    })
}

fn has_coreml_parakeet_bundle(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let markers = [
        dir.join("Encoder.mlmodelc").join("coremldata.bin"),
        dir.join("MelEncoder.mlmodelc").join("coremldata.bin"),
        dir.join("Decoder.mlmodelc").join("coremldata.bin"),
        dir.join("JointDecision.mlmodelc").join("coremldata.bin"),
    ];
    markers.iter().any(|p| p.is_file())
}

/// Returns `true` when `dir` contains a complete, runnable CoreML Parakeet TDT 0.6B bundle
/// (`Preprocessor`, `Encoder`, `Decoder`, `JointDecision` `.mlmodelc` + `parakeet_vocab.json`).
pub fn has_runnable_coreml_parakeet_bundle(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let required_dirs = [
        "Preprocessor.mlmodelc",
        "Encoder.mlmodelc",
        "Decoder.mlmodelc",
        "JointDecision.mlmodelc",
    ];
    required_dirs.iter().all(|name| dir.join(name).is_dir())
        && dir.join("parakeet_vocab.json").is_file()
}

/// Default Aere Cue cache directory for a given [`ParakeetModelChoice`].
pub fn default_parakeet_cache_dir(choice: ParakeetModelChoice) -> Option<PathBuf> {
    default_models_dir().map(|dir| dir.join("parakeet").join(choice.model_id()))
}

/// Candidate `(ParakeetCacheSource, PathBuf)` locations searched across macOS, Windows, and Linux.
pub fn candidate_parakeet_cache_dirs(
    choice: ParakeetModelChoice,
) -> Vec<(ParakeetCacheSource, PathBuf)> {
    let mut dirs = Vec::new();
    if let Some(native) = default_parakeet_cache_dir(choice) {
        dirs.push((ParakeetCacheSource::AereCue, native));
    }

    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from);
    if let Some(ref home) = home {
        // 1. macOS Swift Cue / FluidAudio CoreML cache
        let fluid_base = home
            .join("Library")
            .join("Application Support")
            .join("FluidAudio")
            .join("Models");
        match choice {
            ParakeetModelChoice::EnglishV2 => {
                dirs.push((
                    ParakeetCacheSource::FluidAudioCoreMl,
                    fluid_base.join("parakeet-tdt-0.6b-v2-coreml"),
                ));
                dirs.push((
                    ParakeetCacheSource::FluidAudioCoreMl,
                    fluid_base.join("parakeet-tdt-0.6b-v2"),
                ));
            }
            ParakeetModelChoice::MultilingualUltra => {
                dirs.push((
                    ParakeetCacheSource::FluidAudioCoreMl,
                    fluid_base.join("parakeet-tdt-0.6b-ultra-coreml"),
                ));
                dirs.push((
                    ParakeetCacheSource::FluidAudioCoreMl,
                    fluid_base.join("parakeet-tdt-0.6b-v3-coreml"),
                ));
                dirs.push((
                    ParakeetCacheSource::FluidAudioCoreMl,
                    fluid_base.join("parakeet-tdt-0.6b-ultra"),
                ));
                dirs.push((
                    ParakeetCacheSource::FluidAudioCoreMl,
                    fluid_base.join("parakeet-tdt-0.6b-v3"),
                ));
            }
        }

        // 2. sherpa-onnx cache
        let sherpa_base = home.join(".cache").join("sherpa-onnx");
        match choice {
            ParakeetModelChoice::EnglishV2 => {
                dirs.push((
                    ParakeetCacheSource::SherpaOnnx,
                    sherpa_base.join("sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"),
                ));
                dirs.push((
                    ParakeetCacheSource::SherpaOnnx,
                    sherpa_base.join("sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-fp16"),
                ));
                dirs.push((
                    ParakeetCacheSource::SherpaOnnx,
                    sherpa_base.join("parakeet-tdt-0.6b-v2"),
                ));
            }
            ParakeetModelChoice::MultilingualUltra => {
                dirs.push((
                    ParakeetCacheSource::SherpaOnnx,
                    sherpa_base.join("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"),
                ));
                dirs.push((
                    ParakeetCacheSource::SherpaOnnx,
                    sherpa_base.join("parakeet-tdt-0.6b-ultra"),
                ));
            }
        }

        // 3. HuggingFace Hub cache
        let hf_base = std::env::var_os("HF_HOME")
            .map(|p| PathBuf::from(p).join("hub"))
            .unwrap_or_else(|| home.join(".cache").join("huggingface").join("hub"));
        match choice {
            ParakeetModelChoice::EnglishV2 => {
                dirs.push((
                    ParakeetCacheSource::HuggingFaceHub,
                    hf_base.join("models--nvidia--parakeet-tdt-0.6b-v2"),
                ));
                dirs.push((
                    ParakeetCacheSource::HuggingFaceHub,
                    hf_base.join("models--istupakov--parakeet-tdt-0.6b-v2-onnx"),
                ));
                dirs.push((
                    ParakeetCacheSource::HuggingFaceHub,
                    hf_base.join("models--FluidInference--parakeet-tdt-0.6b-v2-coreml"),
                ));
            }
            ParakeetModelChoice::MultilingualUltra => {
                dirs.push((
                    ParakeetCacheSource::HuggingFaceHub,
                    hf_base.join("models--nvidia--parakeet-tdt-0.6b-v3"),
                ));
                dirs.push((
                    ParakeetCacheSource::HuggingFaceHub,
                    hf_base.join("models--istupakov--parakeet-tdt-0.6b-v3-onnx"),
                ));
                dirs.push((
                    ParakeetCacheSource::HuggingFaceHub,
                    hf_base.join("models--FluidInference--parakeet-tdt-0.6b-ultra-coreml"),
                ));
            }
        }
    }

    #[cfg(target_os = "windows")]
    if let Some(local_app) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        let sherpa_win = local_app.join("sherpa-onnx");
        dirs.push((
            ParakeetCacheSource::SherpaOnnx,
            sherpa_win.join(choice.model_id()),
        ));
    }

    dirs
}

/// Search an explicit list of `(source, dir)` candidates for a valid cached Parakeet model.
pub fn discover_cached_parakeet_in_roots(
    choice: ParakeetModelChoice,
    candidates: &[(ParakeetCacheSource, PathBuf)],
) -> Option<ParakeetCacheLocation> {
    for (source, dir) in candidates {
        if !dir.is_dir() {
            continue;
        }
        let onnx_bundle = detect_onnx_bundle(dir);
        let has_coreml_bundle = has_coreml_parakeet_bundle(dir);
        if onnx_bundle.is_some() || has_coreml_bundle {
            return Some(ParakeetCacheLocation {
                choice,
                source: *source,
                root_dir: dir.clone(),
                onnx_bundle,
                has_coreml_bundle,
            });
        }
    }
    None
}

/// Discover an already-cached Parakeet model across Aere Cue, FluidAudio, sherpa-onnx, and HuggingFace caches.
pub fn discover_cached_parakeet_model(
    choice: ParakeetModelChoice,
) -> Option<ParakeetCacheLocation> {
    let candidates = candidate_parakeet_cache_dirs(choice);
    discover_cached_parakeet_in_roots(choice, &candidates)
}

// ---------------------------------------------------------------------------
// VoicePackManager: 1-click downloader with progress & SHA-256 verification
// ---------------------------------------------------------------------------

/// A single downloadable file inside a [`VoicePackManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoicePackArtifact {
    pub filename: String,
    pub url: String,
    pub expected_sha256: Option<String>,
    pub approx_bytes: u64,
}

/// Manifest describing all artifacts for a 1-click downloadable voice pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoicePackManifest {
    pub id: String,
    pub display_name: String,
    pub choice: Option<ParakeetModelChoice>,
    pub artifacts: Vec<VoicePackArtifact>,
}

impl VoicePackManifest {
    /// Default ONNX manifest for a [`ParakeetModelChoice`].
    pub fn for_parakeet(choice: ParakeetModelChoice) -> Self {
        let base_url = match choice {
            ParakeetModelChoice::EnglishV2 => {
                "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/main"
            }
            ParakeetModelChoice::MultilingualUltra => {
                "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main"
            }
        };
        Self {
            id: choice.model_id().to_string(),
            display_name: choice.short_name().to_string(),
            choice: Some(choice),
            artifacts: vec![
                VoicePackArtifact {
                    filename: "encoder-model.int8.onnx".into(),
                    url: format!("{base_url}/encoder-model.int8.onnx"),
                    expected_sha256: None,
                    approx_bytes: 610_000_000,
                },
                VoicePackArtifact {
                    filename: "decoder_joint-model.int8.onnx".into(),
                    url: format!("{base_url}/decoder_joint-model.int8.onnx"),
                    expected_sha256: None,
                    approx_bytes: 18_000_000,
                },
                VoicePackArtifact {
                    filename: "joiner-model.int8.onnx".into(),
                    url: format!("{base_url}/joiner-model.int8.onnx"),
                    expected_sha256: None,
                    approx_bytes: 4_000_000,
                },
                VoicePackArtifact {
                    filename: "tokens.txt".into(),
                    url: format!("{base_url}/vocab.txt"),
                    expected_sha256: None,
                    approx_bytes: 20_000,
                },
            ],
        }
    }
}

/// Progress update emitted during a [`VoicePackManager`] download.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoicePackProgress {
    pub pack_id: String,
    pub phase: DownloadPhase,
    pub fraction: f64,
    pub bytes_downloaded: u64,
    pub total_bytes: u64,
    pub label: String,
}

/// Lifecycle state of a voice pack managed by [`VoicePackManager`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum VoicePackDownloadState {
    Idle,
    Downloading(VoicePackProgress),
    Verifying {
        pack_id: String,
        filename: String,
    },
    Ready {
        pack_id: String,
        install_dir: PathBuf,
    },
    Cancelled {
        pack_id: String,
    },
    Failed {
        pack_id: String,
        error: String,
    },
}

/// Completed download record including verified SHA-256 digests per file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledVoicePack {
    pub pack_id: String,
    pub install_dir: PathBuf,
    pub sha256_by_file: BTreeMap<String, String>,
}

/// Errors returned by [`VoicePackManager`].
#[derive(Debug, Error)]
pub enum VoicePackError {
    #[error("could not resolve local models directory")]
    NoModelsDir,

    #[error("voice pack manifest contains no artifacts")]
    EmptyManifest,

    #[error("invalid voice pack path component")]
    InvalidPath,

    #[error("invalid download URL: {0}")]
    InvalidUrl(String),

    #[error("download exceeded maximum allowed size of {max_bytes} bytes")]
    SizeLimitExceeded { max_bytes: u64 },

    #[error("download already in progress")]
    AlreadyDownloading,

    #[error("download cancelled")]
    Cancelled,

    #[error("HTTP download failed: {0}")]
    Http(#[from] reqwest::Error),

    #[error("server returned HTTP {status} for {url}")]
    HttpStatus { status: u16, url: String },

    #[error("SHA-256 mismatch for {filename}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        filename: String,
        expected: String,
        actual: String,
    },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// 1-click Voice Pack downloader with streaming progress, cooperative cancellation,
/// atomic `.part` writes, and SHA-256 integrity verification.
#[derive(Debug)]
pub struct VoicePackManager {
    models_root: Option<PathBuf>,
    downloading: AtomicBool,
    cancel_flag: Arc<AtomicBool>,
    state: Mutex<VoicePackDownloadState>,
}

fn safe_pack_component(value: &str) -> bool {
    !value.is_empty() && value != "." && value != ".." && !value.contains(['/', '\\', ':', '\0'])
}

impl Default for VoicePackManager {
    fn default() -> Self {
        Self::new()
    }
}

impl VoicePackManager {
    pub fn new() -> Self {
        Self::with_models_root(default_models_dir())
    }

    pub fn with_models_root(models_root: Option<PathBuf>) -> Self {
        Self {
            models_root,
            downloading: AtomicBool::new(false),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            state: Mutex::new(VoicePackDownloadState::Idle),
        }
    }

    pub fn state(&self) -> VoicePackDownloadState {
        self.state
            .lock()
            .expect("VoicePackManager state poisoned")
            .clone()
    }

    pub fn is_downloading(&self) -> bool {
        self.downloading.load(Ordering::Acquire)
    }

    /// Request cooperative cancellation of the currently running download.
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Release);
    }

    pub fn install_dir_for(&self, pack_id: &str) -> Result<PathBuf, VoicePackError> {
        if !safe_pack_component(pack_id) {
            return Err(VoicePackError::InvalidPath);
        }
        self.models_root
            .as_ref()
            .map(|root| root.join("parakeet").join(pack_id))
            .ok_or(VoicePackError::NoModelsDir)
    }

    /// Download and SHA-256 verify every artifact in `manifest` into the local cache.
    pub async fn download_pack<F>(
        &self,
        manifest: &VoicePackManifest,
        on_progress: F,
    ) -> Result<InstalledVoicePack, VoicePackError>
    where
        F: Fn(&VoicePackProgress) + Send + Sync,
    {
        if manifest.artifacts.is_empty() {
            return Err(VoicePackError::EmptyManifest);
        }
        if !safe_pack_component(&manifest.id)
            || manifest
                .artifacts
                .iter()
                .any(|a| !safe_pack_component(&a.filename))
        {
            return Err(VoicePackError::InvalidPath);
        }
        if self
            .downloading
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(VoicePackError::AlreadyDownloading);
        }
        self.cancel_flag.store(false, Ordering::Release);

        let result = self.download_pack_inner(manifest, &on_progress).await;
        self.downloading.store(false, Ordering::Release);

        match &result {
            Ok(installed) => {
                *self.state.lock().expect("VoicePackManager state poisoned") =
                    VoicePackDownloadState::Ready {
                        pack_id: installed.pack_id.clone(),
                        install_dir: installed.install_dir.clone(),
                    };
            }
            Err(VoicePackError::Cancelled) => {
                *self.state.lock().expect("VoicePackManager state poisoned") =
                    VoicePackDownloadState::Cancelled {
                        pack_id: manifest.id.clone(),
                    };
            }
            Err(err) => {
                *self.state.lock().expect("VoicePackManager state poisoned") =
                    VoicePackDownloadState::Failed {
                        pack_id: manifest.id.clone(),
                        error: err.to_string(),
                    };
            }
        }
        result
    }

    async fn download_pack_inner<F>(
        &self,
        manifest: &VoicePackManifest,
        on_progress: &F,
    ) -> Result<InstalledVoicePack, VoicePackError>
    where
        F: Fn(&VoicePackProgress) + Send + Sync,
    {
        let install_dir = self.install_dir_for(&manifest.id)?;
        tokio::fs::create_dir_all(&install_dir).await?;

        let total_files = manifest.artifacts.len();
        let approx_total: u64 = manifest.artifacts.iter().map(|a| a.approx_bytes).sum();
        let init_prog = VoicePackProgress {
            pack_id: manifest.id.clone(),
            phase: DownloadPhase::Listing,
            fraction: 0.0,
            bytes_downloaded: 0,
            total_bytes: approx_total,
            label: progress_label(DownloadPhase::Listing, 0.0, &manifest.display_name),
        };
        *self.state.lock().expect("VoicePackManager state poisoned") =
            VoicePackDownloadState::Downloading(init_prog.clone());
        on_progress(&init_prog);

        const MAX_VOICE_PACK_ARTIFACT_BYTES: u64 = 2 * 1024 * 1024 * 1024;

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(600))
            .redirect(crate::https_or_loopback_redirect_policy(10))
            .build()?;

        let throttle = DownloadProgressThrottle::new();
        let mut cumulative_bytes: u64 = 0;
        let mut sha256_by_file = BTreeMap::new();

        for (idx, artifact) in manifest.artifacts.iter().enumerate() {
            if self.cancel_flag.load(Ordering::Acquire) {
                return Err(VoicePackError::Cancelled);
            }

            let parsed_url = crate::validate_https_or_loopback_url(&artifact.url)
                .map_err(VoicePackError::InvalidUrl)?;

            let dest = install_dir.join(&artifact.filename);
            let part = install_dir.join(format!(
                "{}.{}.part",
                artifact.filename,
                Uuid::new_v4().simple()
            ));
            let mut part_guard = crate::PartFileGuard::new(part.clone());

            let mut resp = client.get(parsed_url).send().await?;
            let status = resp.status();
            if !status.is_success() {
                return Err(VoicePackError::HttpStatus {
                    status: status.as_u16(),
                    url: artifact.url.clone(),
                });
            }

            if let Some(content_len) = resp.content_length()
                && content_len > MAX_VOICE_PACK_ARTIFACT_BYTES
            {
                return Err(VoicePackError::SizeLimitExceeded {
                    max_bytes: MAX_VOICE_PACK_ARTIFACT_BYTES,
                });
            }

            let file_total = resp.content_length().unwrap_or(artifact.approx_bytes);
            let effective_total = approx_total.max(cumulative_bytes.saturating_add(file_total));
            let mut artifact_bytes: u64 = 0;
            let mut hasher = Sha256Hasher::new();

            use tokio::io::AsyncWriteExt;
            let mut file = tokio::fs::File::create(&part).await?;
            while let Some(chunk) = resp.chunk().await? {
                if self.cancel_flag.load(Ordering::Acquire) {
                    drop(file);
                    return Err(VoicePackError::Cancelled);
                }
                artifact_bytes = artifact_bytes.saturating_add(chunk.len() as u64);
                if artifact_bytes > MAX_VOICE_PACK_ARTIFACT_BYTES {
                    drop(file);
                    return Err(VoicePackError::SizeLimitExceeded {
                        max_bytes: MAX_VOICE_PACK_ARTIFACT_BYTES,
                    });
                }
                file.write_all(&chunk).await?;
                hasher.update(&chunk);
                cumulative_bytes = cumulative_bytes.saturating_add(chunk.len() as u64);

                let denom = effective_total.max(1) as f64;
                let frac = (cumulative_bytes as f64 / denom).clamp(0.0, 0.99);
                let phase = DownloadPhase::Downloading {
                    completed_files: idx,
                    total_files,
                };
                let label = progress_label(phase, frac, &manifest.display_name);
                if throttle.should_emit(frac, &label) {
                    let prog = VoicePackProgress {
                        pack_id: manifest.id.clone(),
                        phase,
                        fraction: frac,
                        bytes_downloaded: cumulative_bytes,
                        total_bytes: effective_total,
                        label,
                    };
                    *self.state.lock().expect("VoicePackManager state poisoned") =
                        VoicePackDownloadState::Downloading(prog.clone());
                    on_progress(&prog);
                }
            }
            file.flush().await?;
            drop(file);

            *self.state.lock().expect("VoicePackManager state poisoned") =
                VoicePackDownloadState::Verifying {
                    pack_id: manifest.id.clone(),
                    filename: artifact.filename.clone(),
                };

            let actual_sha = hasher.finalize_hex();
            if let Some(ref expected) = artifact.expected_sha256 {
                let expected_norm = expected.trim().to_ascii_lowercase();
                if !expected_norm.is_empty() && actual_sha != expected_norm {
                    return Err(VoicePackError::ChecksumMismatch {
                        filename: artifact.filename.clone(),
                        expected: expected_norm,
                        actual: actual_sha,
                    });
                }
            }

            crate::replace_file_atomic(&part, &dest).await?;
            part_guard.disarm();
            sha256_by_file.insert(artifact.filename.clone(), actual_sha);
        }

        let done_phase = DownloadPhase::Downloading {
            completed_files: total_files,
            total_files,
        };
        let done_prog = VoicePackProgress {
            pack_id: manifest.id.clone(),
            phase: done_phase,
            fraction: 1.0,
            bytes_downloaded: cumulative_bytes,
            total_bytes: cumulative_bytes,
            label: progress_label(done_phase, 1.0, &manifest.display_name),
        };
        on_progress(&done_prog);

        Ok(InstalledVoicePack {
            pack_id: manifest.id.clone(),
            install_dir,
            sha256_by_file,
        })
    }

    /// Delete an installed voice pack directory from disk.
    pub fn remove_pack(&self, pack_id: &str) -> Result<(), VoicePackError> {
        let dir = self.install_dir_for(pack_id)?;
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        *self.state.lock().expect("VoicePackManager state poisoned") = VoicePackDownloadState::Idle;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Audio AGC, PCM16->Float32 & Vocabulary Helpers (1:1 from ParakeetLocalSTT.swift)
// ---------------------------------------------------------------------------

/// Longest clip handed to Parakeet (~37.5 s at 16 kHz).
pub const MAX_RECOGNITION_SAMPLES: usize = 600_000;

/// Smooth `tanh` soft-clipper above `0.85` (1:1 with Swift `ParakeetLocalSTT.softClip`).
pub fn soft_clip(x: f32) -> f32 {
    let a = x.abs();
    const KNEE: f32 = 0.85;
    if a <= KNEE {
        return x;
    }
    let headroom = 1.0 - KNEE;
    let shaped = KNEE + headroom * ((a - KNEE) / headroom).tanh();
    shaped.copysign(x)
}

/// Computes AGC gain from the 99.5th-percentile active magnitude instead of raw peak
/// (1:1 with Swift `ParakeetLocalSTT.computeRobustGain`).
pub fn compute_robust_gain(
    active_rms: f32,
    histogram: &[usize],
    active_count: usize,
    target_rms: f32,
    max_gain: f32,
    target_ceiling: f32,
) -> f32 {
    if active_count == 0 || active_rms <= 0.0012 || histogram.is_empty() {
        return 1.0;
    }
    let bins = histogram.len();
    let target_rank = ((active_count as f64) * 0.995).ceil().max(1.0) as usize;
    let mut cumulative = 0usize;
    let mut p995: f32 = 1.0;
    for (b, &count) in histogram.iter().enumerate() {
        cumulative += count;
        if cumulative >= target_rank {
            p995 = (b + 1) as f32 / bins as f32;
            break;
        }
    }
    let mut robust_sq_sum: f64 = 0.0;
    let mut robust_count = 0usize;
    for (b, &count) in histogram.iter().enumerate() {
        if count > 0 {
            let mag = p995.min((b as f32 + 0.5) / bins as f32);
            robust_sq_sum += f64::from(mag * mag) * (count as f64);
            robust_count += count;
        }
    }
    let effective_rms = if robust_count > 0 {
        (robust_sq_sum / robust_count as f64).sqrt() as f32
    } else {
        active_rms
    };
    if !(effective_rms > 0.0012 && effective_rms < target_rms) {
        return 1.0;
    }
    let desired_gain = target_rms / effective_rms;
    let ceiling_gain = target_ceiling / p995.max(0.0015);
    desired_gain.min(ceiling_gain).clamp(1.0, max_gain)
}

/// Percentile-based Automatic Gain Normalization with soft clipping (1:1 with `TranscriptHelpers.normalizePCM16kForSTT`).
pub fn normalize_pcm16k_for_stt(samples: &[i16]) -> Vec<i16> {
    if samples.is_empty() {
        return Vec::new();
    }
    const SCALE: f32 = 1.0 / 32_768.0;
    const BINS: usize = 1024;
    let mut histogram = vec![0usize; BINS];
    let mut active_sq_sum: f64 = 0.0;
    let mut active_count = 0usize;
    let mut max_abs: f32 = 0.0;

    for &s in samples {
        let v = (f32::from(s) * SCALE).clamp(-1.0, 1.0);
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
        if a > 0.0015 {
            active_sq_sum += f64::from(v) * f64::from(v);
            active_count += 1;
            let b = ((a * BINS as f32) as usize).min(BINS - 1);
            histogram[b] += 1;
        }
    }
    if active_count == 0 || max_abs <= 0.0015 {
        return samples.to_vec();
    }
    let active_rms = (active_sq_sum / active_count as f64).sqrt() as f32;
    let gain = compute_robust_gain(active_rms, &histogram, active_count, 0.12, 12.0, 0.88);
    if gain <= 1.02 {
        return samples.to_vec();
    }
    samples
        .iter()
        .map(|&s| {
            let shaped = soft_clip(f32::from(s) * SCALE * gain);
            (shaped * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16
        })
        .collect()
}

/// Convert 16 kHz mono Int16 PCM to `[-1, 1]` Float32 for Parakeet TDT with trailing silence and min-length padding
/// (1:1 with Swift `ParakeetLocalSTT.pcm16ToFloat`).
pub fn pcm16_to_float(
    samples: &[i16],
    min_sample_count: usize,
    trailing_silence_samples: usize,
    max_sample_count: usize,
) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let usable_max = max_sample_count
        .saturating_sub(trailing_silence_samples)
        .max(1);
    let slice = if samples.len() > usable_max {
        &samples[samples.len() - usable_max..]
    } else {
        samples
    };
    let target_count =
        max_sample_count.min(min_sample_count.max(slice.len() + trailing_silence_samples));
    let mut out = vec![0.0f32; target_count];
    const SCALE: f32 = 1.0 / 32_768.0;
    for (dst, &src) in out.iter_mut().zip(slice.iter()) {
        *dst = (f32::from(src) * SCALE).clamp(-1.0, 1.0);
    }
    out
}

const CORE_VOCABULARY_TERMS: &[&str] = &[
    "Cue",
    "WhatsApp",
    "YouTube",
    "GitHub",
    "OpenAI",
    "Anthropic",
    "Claude",
    "ChatGPT",
    "Parakeet",
    "Earlybird",
    "Figma",
    "Notion",
    "Linear",
    "Spotify",
    "Slack",
    "Discord",
    "Telegram",
    "Vercel",
    "Ollama",
    "Obsidian",
    "Raycast",
    "Cursor",
    "Ghostty",
    "Safari",
    "Firefox",
    "LinkedIn",
    "Wikipedia",
];

const MEMORY_STOPWORDS: &[&str] = &[
    "prefer",
    "always",
    "never",
    "remember",
    "using",
    "usually",
    "default",
    "please",
    "about",
    "after",
    "before",
    "their",
    "there",
    "these",
    "those",
    "where",
    "which",
    "while",
    "would",
    "could",
    "should",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "today",
    "tomorrow",
    "redacted",
    "secret",
    "email",
    "phone",
    "browser",
    "desktop",
    "laptop",
    "window",
    "screen",
    "light",
    "dark",
    "mode",
    "mac",
    "macos",
    "apple",
    "user",
    "name",
    "work",
    "home",
];

const WINDOW_TITLE_STOPWORDS: &[&str] = &[
    "home",
    "inbox",
    "drafts",
    "sent",
    "settings",
    "preferences",
    "untitled",
    "document",
    "search",
    "results",
    "page",
    "pages",
    "index",
    "main",
    "master",
    "branch",
    "dashboard",
    "profile",
    "account",
    "login",
    "sign",
    "signup",
    "signin",
    "welcome",
    "overview",
    "notifications",
    "messages",
    "chats",
    "files",
    "folder",
    "downloads",
    "history",
    "bookmarks",
    "extensions",
    "library",
    "explore",
    "trending",
    "watch",
    "video",
    "videos",
    "music",
    "photos",
    "notes",
    "mail",
    "calendar",
    "window",
    "tabs",
    "new",
    "open",
    "edit",
    "view",
    "help",
    "file",
    "about",
    "privacy",
    "terms",
    "loading",
    "error",
    "private",
    "incognito",
    "browsing",
    "google",
    "brave",
    "chrome",
    "safari",
    "firefox",
    "cursor",
    "code",
    "visual",
    "studio",
    "terminal",
    "ghostty",
    "finder",
    "with",
    "from",
    "that",
    "this",
    "your",
    "have",
    "will",
    "what",
    "when",
    "where",
    "which",
    "their",
    "there",
    "these",
    "those",
    "into",
    "over",
    "under",
    "after",
    "before",
    "password",
    "passwords",
    "secret",
    "secrets",
    "token",
    "keychain",
    "passcode",
    "vault",
];

/// Extract sorted, deduplicated proper nouns and distinctive identifiers from an active window title.
pub fn extract_window_title_terms(window_title: Option<&str>, max_terms: usize) -> Vec<String> {
    let Some(raw) = window_title.map(str::trim).filter(|s| !s.is_empty()) else {
        return Vec::new();
    };
    if max_terms == 0 {
        return Vec::new();
    }
    let cap = max_terms.min(16);
    let mut by_lower: BTreeMap<String, String> = BTreeMap::new();

    for tok in raw.split(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '\''))) {
        let trimmed = tok.trim_matches(|c: char| c.is_whitespace() || c.is_ascii_punctuation());
        if trimmed.len() > 32 {
            continue;
        }
        let letters: String = trimmed.chars().filter(|c| c.is_alphabetic()).collect();
        if letters.chars().count() < 4 {
            continue;
        }
        let is_all_caps = letters.chars().all(|c| c.is_uppercase());
        if is_all_caps && letters.chars().count() <= 4 {
            continue;
        }
        let lower = trimmed.to_lowercase();
        if lower.contains("redacted") {
            continue;
        }
        let hex_only = trimmed.len() >= 7
            && trimmed.chars().all(|c| c.is_ascii_hexdigit())
            && trimmed.chars().any(|c| c.is_ascii_digit());
        if hex_only {
            continue;
        }
        if MEMORY_STOPWORDS.contains(&lower.as_str())
            || WINDOW_TITLE_STOPWORDS.contains(&lower.as_str())
        {
            continue;
        }
        let starts_upper = trimmed.chars().next().is_some_and(char::is_uppercase);
        let has_internal_upper = trimmed.chars().skip(1).any(char::is_uppercase);
        let is_compound =
            (trimmed.contains('_') || trimmed.contains('-')) && letters.chars().count() >= 5;
        if !(starts_upper || has_internal_upper || is_compound) {
            continue;
        }
        by_lower.entry(lower).or_insert_with(|| trimmed.to_string());
    }

    by_lower.into_values().take(cap).collect()
}

/// Extract a deduplicated list of distinctive vocabulary terms (1:1 with Swift `ParakeetLocalSTT.extractVocabularyStrings`).
pub fn extract_vocabulary_strings(
    wake_word: &str,
    memory_snippet: Option<&str>,
    frontmost_app: Option<&str>,
    max_terms: usize,
    window_title: Option<&str>,
    extra_terms: &[String],
) -> Vec<String> {
    let cap = max_terms.clamp(1, 48);
    let mut seen = HashSet::new();
    let mut out = Vec::new();

    let is_safe = |raw: &str, allow_short_wake: bool| -> bool {
        let trimmed = raw.trim_matches(|c: char| c.is_whitespace() || c.is_ascii_punctuation());
        let letters: String = trimmed.chars().filter(|c| c.is_alphabetic()).collect();
        let min_len = if allow_short_wake { 3 } else { 4 };
        if letters.chars().count() < min_len || trimmed.len() > 32 {
            return false;
        }
        let is_all_caps = !letters.is_empty() && letters.chars().all(char::is_uppercase);
        !(is_all_caps && letters.chars().count() <= 4)
    };

    let mut append_if_new = |raw: &str, allow_short_wake: bool| -> bool {
        if out.len() >= cap {
            return false;
        }
        let trimmed = raw.trim_matches(|c: char| c.is_whitespace() || c.is_ascii_punctuation());
        if !is_safe(trimmed, allow_short_wake) {
            return false;
        }
        let key = trimmed.to_lowercase();
        if MEMORY_STOPWORDS.contains(&key.as_str()) || !seen.insert(key) {
            return false;
        }
        out.push(trimmed.to_string());
        true
    };

    let clean_wake = wake_word.trim();
    if !clean_wake.is_empty() {
        let mut chars = clean_wake.chars();
        let titled = match chars.next() {
            Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
            None => String::new(),
        };
        append_if_new(&titled, true);
    }

    if let Some(app) = frontmost_app.map(str::trim).filter(|s| !s.is_empty()) {
        append_if_new(app, false);
    }

    if let Some(snippet) = memory_snippet.filter(|s| !s.is_empty()) {
        let mut added = 0;
        for tok in snippet.split(|c: char| !c.is_alphabetic() && c != '\'' && c != '-') {
            if added >= 10 {
                break;
            }
            if tok.chars().next().is_some_and(char::is_uppercase) && append_if_new(tok, false) {
                added += 1;
            }
        }
    }

    let mut combined_window = extract_window_title_terms(window_title, 10);
    combined_window.extend(extra_terms.iter().cloned());
    combined_window.sort_by_key(|a| a.to_lowercase());
    let mut added_win = 0;
    for term in &combined_window {
        if added_win >= 10 {
            break;
        }
        if append_if_new(term, false) {
            added_win += 1;
        }
    }

    for &term in CORE_VOCABULARY_TERMS {
        append_if_new(term, false);
    }
    out
}

/// Guard against clipped audio buffers (1:1 with `WakeAndSTTManager.selectBestRefinedTranscript`).
pub fn select_best_refined_transcript(primary: &str, refined: &str) -> (String, bool) {
    let trimmed_refined = refined.trim();
    let trimmed_primary = primary.trim();
    if trimmed_refined.is_empty() {
        return (trimmed_primary.to_string(), false);
    }
    if trimmed_primary.is_empty() {
        return (trimmed_refined.to_string(), true);
    }
    let primary_words = trimmed_primary.split_whitespace().count();
    let refined_words = trimmed_refined.split_whitespace().count();
    if primary_words >= 5 && (refined_words as f64) < (primary_words as f64) * 0.65 {
        return (trimmed_primary.to_string(), false);
    }
    (trimmed_refined.to_string(), true)
}

// ---------------------------------------------------------------------------
// macOS Native CoreML Parakeet TDT 0.6B FFI Bridge
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod macos_parakeet_ffi {
    use std::ffi::{CStr, CString, c_char, c_int};
    use std::path::Path;

    unsafe extern "C" {
        fn cue_macos_parakeet_is_bundle_valid(model_dir: *const c_char) -> c_int;
        fn cue_macos_parakeet_warm_load(
            model_dir: *const c_char,
            out_err: *mut *mut c_char,
        ) -> c_int;
        fn cue_macos_parakeet_unload();
        fn cue_macos_parakeet_transcribe_f32(
            model_dir: *const c_char,
            samples: *const f32,
            sample_count: usize,
            out_text: *mut *mut c_char,
            out_err: *mut *mut c_char,
        ) -> c_int;
        fn cue_macos_parakeet_free_string(ptr: *mut c_char);
    }

    fn take_c_string(ptr: *mut c_char) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `ptr` was allocated with `strdup` in `macos_parakeet.m` and is freed below.
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { cue_macos_parakeet_free_string(ptr) };
        Some(s)
    }

    fn path_to_cstring(path: &Path) -> Result<CString, String> {
        CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| "Parakeet model path contains an interior NUL byte".to_string())
    }

    pub(super) fn is_bundle_valid(model_dir: &Path) -> bool {
        let Ok(c_dir) = path_to_cstring(model_dir) else {
            return false;
        };
        // SAFETY: `c_dir` is a valid NUL-terminated C string.
        unsafe { cue_macos_parakeet_is_bundle_valid(c_dir.as_ptr()) != 0 }
    }

    pub(super) fn warm_load(model_dir: &Path) -> Result<(), String> {
        let c_dir = path_to_cstring(model_dir)?;
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        // SAFETY: `c_dir` is valid and `err_ptr` is a valid out-pointer.
        let code = unsafe { cue_macos_parakeet_warm_load(c_dir.as_ptr(), &mut err_ptr) };
        let err = take_c_string(err_ptr);
        if code == 0 {
            Ok(())
        } else {
            Err(err.unwrap_or_else(|| format!("Parakeet CoreML warm_load failed (code {code})")))
        }
    }

    pub(super) fn unload() {
        // SAFETY: Thread-safe Objective-C singleton release.
        unsafe { cue_macos_parakeet_unload() };
    }

    pub(super) fn transcribe_f32(model_dir: &Path, samples: &[f32]) -> Result<String, String> {
        let c_dir = path_to_cstring(model_dir)?;
        let mut text_ptr: *mut c_char = std::ptr::null_mut();
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        // SAFETY: `c_dir` and `samples` remain valid for the duration of the FFI call.
        let code = unsafe {
            cue_macos_parakeet_transcribe_f32(
                c_dir.as_ptr(),
                samples.as_ptr(),
                samples.len(),
                &mut text_ptr,
                &mut err_ptr,
            )
        };
        let text = take_c_string(text_ptr);
        let err = take_c_string(err_ptr);
        if code == 0 {
            Ok(text.unwrap_or_default())
        } else {
            Err(err.unwrap_or_else(|| format!("Parakeet CoreML inference failed (code {code})")))
        }
    }
}

/// Convert signed 16-bit PCM of arbitrary sample rate and channel count into 16 kHz mono PCM16.
pub fn pcm16_to_16k_mono(
    samples: &[i16],
    sample_rate: u32,
    channels: u16,
) -> Result<Vec<i16>, SttError> {
    if sample_rate == 0 || channels == 0 {
        return Err(SttError::InvalidAudio(
            "sample_rate and channels must be non-zero".into(),
        ));
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    let ch = usize::from(channels);
    let mono: Vec<i16> = if ch == 1 {
        samples.to_vec()
    } else {
        samples
            .chunks_exact(ch)
            .map(|frame| {
                let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
                (sum / ch as i32).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
            })
            .collect()
    };

    if sample_rate == 16_000 || mono.len() < 2 {
        return Ok(mono);
    }

    let ratio = f64::from(sample_rate) / 16_000.0;
    let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let idx = src_pos.floor() as usize;
        let frac = src_pos - (idx as f64);
        let s0 = f64::from(mono[idx.min(mono.len() - 1)]);
        let s1 = f64::from(mono[(idx + 1).min(mono.len() - 1)]);
        let interp = s0 + (s1 - s0) * frac;
        resampled.push(interp.round().clamp(-32_768.0, 32_767.0) as i16);
    }
    Ok(resampled)
}

/// Decode a RIFF/WAVE 16-bit PCM payload into 16 kHz mono PCM16 samples.
pub fn decode_wav_to_pcm16_16k_mono(wav_bytes: &[u8]) -> Result<Vec<i16>, SttError> {
    if wav_bytes.len() < 44 || &wav_bytes[0..4] != b"RIFF" || &wav_bytes[8..12] != b"WAVE" {
        return Err(SttError::InvalidAudio(
            "expected RIFF/WAVE audio payload".into(),
        ));
    }

    let mut pos = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= wav_bytes.len() {
        let chunk_id = &wav_bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            wav_bytes[pos + 4],
            wav_bytes[pos + 5],
            wav_bytes[pos + 6],
            wav_bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(chunk_size).min(wav_bytes.len());
        let chunk = &wav_bytes[pos..end];

        if chunk_id == b"fmt " && chunk.len() >= 16 {
            let mut format = u16::from_le_bytes([chunk[0], chunk[1]]);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): the real format tag lives in the first two
            // bytes of the SubFormat GUID at offset 24 (e.g. PCM = 1, IEEE float = 3).
            if format == 0xFFFE && chunk.len() >= 40 {
                format = u16::from_le_bytes([chunk[24], chunk[25]]);
            }
            audio_format = Some(format);
            channels = Some(u16::from_le_bytes([chunk[2], chunk[3]]));
            sample_rate = Some(u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]));
            bits_per_sample = Some(u16::from_le_bytes([chunk[14], chunk[15]]));
        } else if chunk_id == b"data" {
            data_slice = Some(chunk);
            break;
        }

        pos = end;
        if chunk_size % 2 == 1 && pos < wav_bytes.len() {
            pos += 1;
        }
    }

    let fmt = audio_format.ok_or_else(|| SttError::InvalidAudio("WAV missing fmt chunk".into()))?;
    let ch = channels.ok_or_else(|| SttError::InvalidAudio("WAV missing channels".into()))?;
    let sr = sample_rate.ok_or_else(|| SttError::InvalidAudio("WAV missing sample rate".into()))?;
    let bps = bits_per_sample
        .ok_or_else(|| SttError::InvalidAudio("WAV missing bits_per_sample".into()))?;
    let data = data_slice.ok_or_else(|| SttError::InvalidAudio("WAV missing data chunk".into()))?;

    if fmt != 1 || bps != 16 {
        return Err(SttError::InvalidAudio(format!(
            "unsupported WAV format={fmt} bits_per_sample={bps} (expected 16-bit PCM)"
        )));
    }

    let samples: Vec<i16> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| i16::from_le_bytes(b))
        .collect();
    pcm16_to_16k_mono(&samples, sr, ch)
}

// ---------------------------------------------------------------------------
// ParakeetLocalStt (SttProvider implementation with local runtime + fallback)
// ---------------------------------------------------------------------------

/// Candidate local Parakeet / sherpa-onnx runner binaries searched on PATH.
pub const PARAKEET_RUNTIME_BINARIES: &[&str] = &["sherpa-onnx-offline", "parakeet-cli"];

const DEFAULT_PARAKEET_TIMEOUT: Duration = Duration::from_secs(45);

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.is_file()
        && path
            .metadata()
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable_file(path: &Path) -> bool {
    path.is_file()
}

/// Discover a local `sherpa-onnx-offline` or `parakeet-cli` runner binary inside `dirs`.
pub fn discover_parakeet_runtime_in(dirs: &[PathBuf]) -> Option<PathBuf> {
    for dir in dirs {
        for base in PARAKEET_RUNTIME_BINARIES {
            let names: Vec<String> = if cfg!(windows) {
                vec![format!("{base}.exe"), (*base).to_string()]
            } else {
                vec![(*base).to_string()]
            };
            for filename in names {
                let candidate = dir.join(filename);
                if is_executable_file(&candidate) {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Auto-discover a local Parakeet ONNX runtime binary on `PATH` and standard install paths.
pub fn discover_parakeet_runtime() -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|raw| std::env::split_paths(&raw).collect())
        .unwrap_or_default();
    for extra in [
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
    ] {
        if !dirs.contains(&extra) {
            dirs.push(extra);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let local_bin = PathBuf::from(home).join(".local").join("bin");
        if !dirs.contains(&local_bin) {
            dirs.push(local_bin);
        }
    }
    discover_parakeet_runtime_in(&dirs)
}

/// Build CLI arguments for invoking `sherpa-onnx-offline` on a Parakeet TDT ONNX bundle.
pub fn build_sherpa_parakeet_args(bundle: &ParakeetOnnxBundle, wav_path: &Path) -> Vec<String> {
    vec![
        "--model-type=nemo_transducer".to_string(),
        format!("--encoder={}", bundle.encoder.display()),
        format!("--decoder={}", bundle.decoder.display()),
        format!("--joiner={}", bundle.joiner.display()),
        format!("--tokens={}", bundle.tokens.display()),
        "--decoding-method=greedy_search".to_string(),
        wav_path.to_string_lossy().into_owned(),
    ]
}

/// Parse clean transcript text from `sherpa-onnx-offline` / `parakeet-cli` stdout.
///
/// Handles both JSON-line output (`{"text": "..."}`) and plain-text lines, stripping
/// `sherpa-onnx` progress/timing banners.
pub fn parse_parakeet_stdout(stdout: &str) -> String {
    let mut json_texts = Vec::new();
    let mut plain_lines = Vec::new();

    for raw in stdout.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('{')
            && line.ends_with('}')
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(line)
            && let Some(text) = val.get("text").and_then(|v| v.as_str())
        {
            let cleaned = text.trim();
            if !cleaned.is_empty() {
                json_texts.push(cleaned.to_string());
            }
            continue;
        }
        let low = line.to_ascii_lowercase();
        if low.starts_with("started")
            || low.starts_with("done!")
            || low.starts_with("num threads")
            || low.starts_with("elapsed seconds")
            || low.starts_with("real time factor")
            || low.starts_with("wave duration")
            || low.starts_with("----")
            || low.ends_with(".wav")
        {
            continue;
        }
        plain_lines.push(line.to_string());
    }

    let raw_out = if !json_texts.is_empty() {
        json_texts.join(" ")
    } else {
        plain_lines.join(" ")
    };
    raw_out.split_whitespace().collect::<Vec<_>>().join(" ")
}

struct TempWavGuard(PathBuf);
impl Drop for TempWavGuard {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_file(&self.0)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            debug!(path = %self.0.display(), error = %err, "failed to remove temporary Parakeet WAV");
        }
    }
}

/// On-device Parakeet TDT 0.6B [`SttProvider`] with cross-platform cache reuse and graceful fallback.
#[derive(Debug)]
pub struct ParakeetLocalStt {
    choice: Mutex<ParakeetModelChoice>,
    runtime_binary: Option<PathBuf>,
    cache_override: Option<ParakeetCacheLocation>,
    force_unavailable: bool,
    timeout: Duration,
    normalize_domain_terms: bool,
}

impl ParakeetLocalStt {
    /// Auto-discover local Parakeet runtime and cached model for `choice`.
    pub fn auto_discover(choice: ParakeetModelChoice) -> Self {
        Self {
            choice: Mutex::new(choice),
            runtime_binary: discover_parakeet_runtime(),
            cache_override: None,
            force_unavailable: false,
            timeout: DEFAULT_PARAKEET_TIMEOUT,
            normalize_domain_terms: true,
        }
    }

    /// Create a [`ParakeetLocalStt`] with explicit runtime binary and cached model location.
    pub fn with_runtime_and_cache(
        choice: ParakeetModelChoice,
        runtime_binary: Option<PathBuf>,
        cache_override: Option<ParakeetCacheLocation>,
    ) -> Self {
        Self {
            choice: Mutex::new(choice),
            runtime_binary,
            cache_override,
            force_unavailable: false,
            timeout: DEFAULT_PARAKEET_TIMEOUT,
            normalize_domain_terms: true,
        }
    }

    /// Create an explicitly unavailable instance (forces [`crate::local_stt::HybridSttProvider`] fallback).
    pub fn unavailable(choice: ParakeetModelChoice) -> Self {
        Self {
            choice: Mutex::new(choice),
            runtime_binary: None,
            cache_override: None,
            force_unavailable: true,
            timeout: DEFAULT_PARAKEET_TIMEOUT,
            normalize_domain_terms: true,
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Enable or disable built-in `VoiceLexicon` normalization on transcribed output.
    pub fn with_domain_normalization(mut self, enabled: bool) -> Self {
        self.normalize_domain_terms = enabled;
        self
    }

    pub fn active_choice(&self) -> ParakeetModelChoice {
        *self
            .choice
            .lock()
            .expect("ParakeetLocalStt choice poisoned")
    }

    pub fn select_model_choice(&self, choice: ParakeetModelChoice) {
        *self
            .choice
            .lock()
            .expect("ParakeetLocalStt choice poisoned") = choice;
    }

    /// Resolve the cached model location for the active [`ParakeetModelChoice`].
    pub fn resolved_cache(&self) -> Option<ParakeetCacheLocation> {
        if self.force_unavailable {
            return None;
        }
        let choice = self.active_choice();
        if let Some(ref over) = self.cache_override {
            return (over.choice == choice).then(|| over.clone());
        }
        discover_cached_parakeet_model(choice)
    }

    /// Returns `true` when model weights for the active choice are cached on disk.
    pub fn is_model_downloaded(&self) -> bool {
        self.resolved_cache().is_some()
    }

    /// Returns `true` on macOS when the active Parakeet cache can execute directly in-process via CoreML.
    pub fn uses_native_coreml(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.resolved_cache().is_some_and(|c| {
                has_runnable_coreml_parakeet_bundle(&c.root_dir)
                    && macos_parakeet_ffi::is_bundle_valid(&c.root_dir)
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    /// Human-readable active execution backend (`"CoreML"`, `"ONNX"`, or `"Unavailable"`).
    pub fn backend_label(&self) -> &'static str {
        if self.uses_native_coreml() {
            "CoreML"
        } else if self
            .runtime_binary
            .as_deref()
            .is_some_and(is_executable_file)
            && self.resolved_cache().and_then(|c| c.onnx_bundle).is_some()
        {
            "ONNX"
        } else {
            "Unavailable"
        }
    }

    /// Returns `true` when native CoreML (macOS) OR an executable ONNX runtime + bundle is available.
    pub fn is_available(&self) -> bool {
        if self.uses_native_coreml() {
            return true;
        }
        self.runtime_binary
            .as_deref()
            .is_some_and(is_executable_file)
            && self.resolved_cache().and_then(|c| c.onnx_bundle).is_some()
    }

    /// Pre-load the native CoreML Parakeet models into memory on macOS (no-op on other platforms).
    pub fn warm_load(&self) -> Result<(), SttError> {
        #[cfg(target_os = "macos")]
        {
            let Some(cache) = self.resolved_cache() else {
                return Err(SttError::Unavailable("Parakeet model not cached".into()));
            };
            if !has_runnable_coreml_parakeet_bundle(&cache.root_dir) {
                return Err(SttError::Unavailable(format!(
                    "No runnable CoreML Parakeet bundle at {}",
                    cache.root_dir.display()
                )));
            }
            macos_parakeet_ffi::warm_load(&cache.root_dir).map_err(SttError::ProcessFailed)
        }
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
    }

    /// Release any cached in-process CoreML Parakeet models from memory (no-op on other platforms).
    pub fn unload_cached_models() {
        #[cfg(target_os = "macos")]
        macos_parakeet_ffi::unload();
    }

    #[cfg(target_os = "macos")]
    async fn transcribe_pcm16k_coreml(
        &self,
        model_dir: PathBuf,
        choice: ParakeetModelChoice,
        pcm_16k_mono: Vec<i16>,
        config: &SttConfig,
    ) -> Result<TranscriptChunk, SttError> {
        if pcm_16k_mono.is_empty() {
            return Ok(TranscriptChunk {
                text: String::new(),
                is_final: true,
                language: config.language.clone().or_else(|| {
                    (choice == ParakeetModelChoice::EnglishV2).then(|| "en".to_string())
                }),
                confidence: None,
                duration_ms: Some(0),
            });
        }
        let audio_duration_ms = ((pcm_16k_mono.len() as f64) / 16.0).round() as u64;
        let floats = pcm16_to_float(&pcm_16k_mono, 18_400, 1_600, MAX_RECOGNITION_SAMPLES);
        let started = Instant::now();
        let model_dir_for_task = model_dir.clone();
        let raw_text = tokio::task::spawn_blocking(move || {
            macos_parakeet_ffi::transcribe_f32(&model_dir_for_task, &floats)
        })
        .await
        .map_err(|err| SttError::ProcessFailed(format!("Parakeet CoreML worker panicked: {err}")))?
        .map_err(SttError::ProcessFailed)?;

        let latency_ms = started.elapsed().as_millis() as u64;
        let rtf = if audio_duration_ms > 0 {
            (latency_ms as f64) / (audio_duration_ms as f64)
        } else {
            0.0
        };
        let mut text = raw_text.trim().to_string();
        if self.normalize_domain_terms && !text.is_empty() {
            text = normalize_stt_transcript(&text);
        }

        info!(
            stt_backend = "parakeet-coreml",
            model = choice.model_id(),
            model_dir = %model_dir.display(),
            audio_ms = audio_duration_ms,
            latency_ms,
            rtf = format_args!("{rtf:.3}"),
            chars = text.len(),
            "STT transcription completed"
        );
        cue_core::diagnostics::log_info(
            "stt",
            format!(
                "backend=parakeet-coreml model={} audio_ms={audio_duration_ms} latency_ms={latency_ms} rtf={rtf:.3} chars={}",
                choice.model_id(),
                text.len()
            ),
        );

        Ok(TranscriptChunk {
            text,
            is_final: true,
            language: config
                .language
                .clone()
                .or_else(|| (choice == ParakeetModelChoice::EnglishV2).then(|| "en".to_string())),
            confidence: None,
            duration_ms: Some(audio_duration_ms),
        })
    }

    /// Tri-state transcription outcome (1:1 with Swift `ParakeetLocalSTT.transcribeOutcome`).
    pub async fn transcribe_outcome(
        &self,
        wav_bytes: &[u8],
        config: &SttConfig,
    ) -> TranscriptionOutcome {
        let started = Instant::now();
        match self.transcribe_wav(wav_bytes, config).await {
            Ok(chunk) => {
                let latency_ms = started.elapsed().as_millis() as u64;
                let trimmed = chunk.text.trim();
                if trimmed.is_empty() {
                    TranscriptionOutcome::EmptySilence { latency_ms }
                } else {
                    TranscriptionOutcome::Text {
                        text: trimmed.to_string(),
                        latency_ms,
                    }
                }
            }
            Err(_) => TranscriptionOutcome::Unavailable,
        }
    }
}

impl SttProvider for ParakeetLocalStt {
    fn name(&self) -> &str {
        if self.uses_native_coreml() {
            "parakeet-coreml"
        } else {
            "parakeet-local"
        }
    }

    fn transcribe_pcm<'a>(
        &'a self,
        samples: &'a [i16],
        sample_rate: u32,
        channels: u16,
        config: &'a SttConfig,
    ) -> SttFuture<'a, TranscriptChunk> {
        Box::pin(async move {
            #[cfg(target_os = "macos")]
            {
                let choice = self.active_choice();
                if let Some(cache) = self.resolved_cache()
                    && has_runnable_coreml_parakeet_bundle(&cache.root_dir)
                    && macos_parakeet_ffi::is_bundle_valid(&cache.root_dir)
                {
                    let pcm_16k = pcm16_to_16k_mono(samples, sample_rate, channels)?;
                    return self
                        .transcribe_pcm16k_coreml(cache.root_dir, choice, pcm_16k, config)
                        .await;
                }
            }
            let wav = crate::stt::encode_pcm16_to_wav(samples, sample_rate, channels)?;
            self.transcribe_wav(&wav, config).await
        })
    }

    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: &'a [u8],
        config: &'a SttConfig,
    ) -> SttFuture<'a, TranscriptChunk> {
        Box::pin(async move {
            if wav_bytes.is_empty() {
                return Err(SttError::InvalidAudio("WAV payload is empty".into()));
            }
            let choice = self.active_choice();

            #[cfg(target_os = "macos")]
            if let Some(cache) = self.resolved_cache()
                && has_runnable_coreml_parakeet_bundle(&cache.root_dir)
                && macos_parakeet_ffi::is_bundle_valid(&cache.root_dir)
            {
                let pcm_16k = decode_wav_to_pcm16_16k_mono(wav_bytes)?;
                return self
                    .transcribe_pcm16k_coreml(cache.root_dir, choice, pcm_16k, config)
                    .await;
            }

            let runtime = self.runtime_binary.as_deref().ok_or_else(|| {
                SttError::Unavailable(format!(
                    "{} runtime binary (sherpa-onnx-offline / parakeet-cli) not installed",
                    choice.short_name()
                ))
            })?;
            if !is_executable_file(runtime) {
                return Err(SttError::Unavailable(format!(
                    "Parakeet runtime is not executable: {}",
                    runtime.display()
                )));
            }
            let cache = self.resolved_cache().ok_or_else(|| {
                SttError::Unavailable(format!(
                    "{} model ({}) not downloaded yet",
                    choice.short_name(),
                    choice.model_id()
                ))
            })?;
            let bundle = cache.onnx_bundle.ok_or_else(|| {
                SttError::Unavailable(format!(
                    "{} cache at {} has no ONNX transducer bundle",
                    choice.short_name(),
                    cache.root_dir.display()
                ))
            })?;

            let started = Instant::now();
            let tmp_path =
                std::env::temp_dir().join(format!("cue-parakeet-{}.wav", Uuid::new_v4().simple()));
            let _guard = TempWavGuard(tmp_path.clone());
            crate::write_private_file(&tmp_path, wav_bytes).await?;

            let args = build_sherpa_parakeet_args(&bundle, &tmp_path);
            let mut cmd = Command::new(runtime);
            cmd.args(&args)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);

            let output = tokio::time::timeout(self.timeout, cmd.output())
                .await
                .map_err(|_| {
                    warn!(
                        model = choice.model_id(),
                        timeout_secs = self.timeout.as_secs(),
                        "local Parakeet inference timed out"
                    );
                    SttError::ProcessFailed("Parakeet local inference timed out".into())
                })??;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                return Err(SttError::ProcessFailed(format!(
                    "Parakeet runtime exited with {}: {stderr}",
                    output.status
                )));
            }

            let stdout = String::from_utf8_lossy(&output.stdout);
            let mut text = parse_parakeet_stdout(&stdout);
            if self.normalize_domain_terms && !text.is_empty() {
                text = normalize_stt_transcript(&text);
            }

            let latency_ms = started.elapsed().as_millis() as u64;
            info!(
                stt_backend = "parakeet-onnx",
                model = choice.model_id(),
                latency_ms,
                chars = text.len(),
                "STT transcription completed"
            );
            cue_core::diagnostics::log_info(
                "stt",
                format!(
                    "backend=parakeet-onnx model={} latency_ms={latency_ms} chars={}",
                    choice.model_id(),
                    text.len()
                ),
            );

            Ok(TranscriptChunk {
                text,
                is_final: true,
                language: config.language.clone().or_else(|| {
                    (choice == ParakeetModelChoice::EnglishV2).then(|| "en".to_string())
                }),
                confidence: None,
                duration_ms: None,
            })
        })
    }
}

/// Parakeet-first [`SttProvider`] that tries [`ParakeetLocalStt`] on-device and falls back
/// seamlessly to any secondary provider (such as [`crate::local_stt::HybridSttProvider`] or
/// [`crate::stt::WhisperApiStt`]) when Parakeet is not yet downloaded or unavailable.
#[derive(Debug)]
pub struct ParakeetHybridStt<F> {
    parakeet: ParakeetLocalStt,
    fallback: F,
}

impl<F> ParakeetHybridStt<F> {
    pub fn new(parakeet: ParakeetLocalStt, fallback: F) -> Self {
        Self { parakeet, fallback }
    }

    pub fn parakeet(&self) -> &ParakeetLocalStt {
        &self.parakeet
    }

    pub fn fallback(&self) -> &F {
        &self.fallback
    }
}

impl<F: SttProvider> SttProvider for ParakeetHybridStt<F> {
    fn name(&self) -> &str {
        if self.parakeet.is_available() {
            self.parakeet.name()
        } else {
            self.fallback.name()
        }
    }

    fn transcribe_pcm<'a>(
        &'a self,
        samples: &'a [i16],
        sample_rate: u32,
        channels: u16,
        config: &'a SttConfig,
    ) -> SttFuture<'a, TranscriptChunk> {
        Box::pin(async move {
            if self.parakeet.is_available() {
                match self
                    .parakeet
                    .transcribe_pcm(samples, sample_rate, channels, config)
                    .await
                {
                    Ok(chunk) => return Ok(chunk),
                    Err(err) => {
                        warn!(
                            error = %err,
                            fallback = self.fallback.name(),
                            "Parakeet local STT failed; falling back to secondary provider"
                        );
                    }
                }
            }
            let started = Instant::now();
            let res = self
                .fallback
                .transcribe_pcm(samples, sample_rate, channels, config)
                .await;
            if let Ok(ref chunk) = res {
                let latency_ms = started.elapsed().as_millis() as u64;
                info!(
                    stt_backend = self.fallback.name(),
                    latency_ms,
                    chars = chunk.text.len(),
                    "STT transcription completed via fallback"
                );
                cue_core::diagnostics::log_info(
                    "stt",
                    format!(
                        "backend={} latency_ms={latency_ms} chars={}",
                        self.fallback.name(),
                        chunk.text.len()
                    ),
                );
            }
            res
        })
    }

    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: &'a [u8],
        config: &'a SttConfig,
    ) -> SttFuture<'a, TranscriptChunk> {
        Box::pin(async move {
            if self.parakeet.is_available() {
                match self.parakeet.transcribe_wav(wav_bytes, config).await {
                    Ok(chunk) => return Ok(chunk),
                    Err(err) => {
                        warn!(
                            error = %err,
                            fallback = self.fallback.name(),
                            "Parakeet local STT failed; falling back to secondary provider"
                        );
                    }
                }
            }
            let started = Instant::now();
            let res = self.fallback.transcribe_wav(wav_bytes, config).await;
            if let Ok(ref chunk) = res {
                let latency_ms = started.elapsed().as_millis() as u64;
                info!(
                    stt_backend = self.fallback.name(),
                    latency_ms,
                    chars = chunk.text.len(),
                    "STT transcription completed via fallback"
                );
                cue_core::diagnostics::log_info(
                    "stt",
                    format!(
                        "backend={} latency_ms={latency_ms} chars={}",
                        self.fallback.name(),
                        chunk.text.len()
                    ),
                );
            }
            res
        })
    }
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn voice_pack_rejects_path_traversal_before_io() {
        let root = temp_dir("unsafe-pack");
        let manager = VoicePackManager::with_models_root(Some(root.clone()));
        let mut manifest = VoicePackManifest {
            id: "../escape".into(),
            display_name: "test".into(),
            choice: None,
            artifacts: vec![VoicePackArtifact {
                filename: "model.onnx".into(),
                url: "http://127.0.0.1:1/model".into(),
                expected_sha256: None,
                approx_bytes: 0,
            }],
        };
        assert!(matches!(
            manager.download_pack(&manifest, |_| {}).await,
            Err(VoicePackError::InvalidPath)
        ));
        manifest.id = "safe".into();
        for filename in ["../escape", "/absolute", "..\\escape", "C:\\escape"] {
            manifest.artifacts[0].filename = filename.into();
            assert!(matches!(
                manager.download_pack(&manifest, |_| {}).await,
                Err(VoicePackError::InvalidPath)
            ));
        }
        assert!(!root.join("parakeet").exists());
        std::fs::remove_dir_all(root).unwrap();
    }

    use super::*;
    use crate::local_stt::HybridSttProvider;
    use crate::stt::{MockSttProvider, encode_pcm16_to_wav};
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cue-parakeet-{label}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parakeet_model_choice_metadata_matches_swift() {
        assert_eq!(ParakeetModelChoice::EnglishV2.raw_value(), "v2");
        assert_eq!(
            ParakeetModelChoice::EnglishV2.model_id(),
            "parakeet-tdt-0.6b-v2"
        );
        assert_eq!(
            ParakeetModelChoice::EnglishV2.display_name(),
            "English (v2)"
        );
        assert_eq!(ParakeetModelChoice::EnglishV2.short_name(), "Parakeet v2");
        assert_eq!(ParakeetModelChoice::EnglishV2.language_count(), 1);

        assert_eq!(ParakeetModelChoice::MultilingualUltra.raw_value(), "ultra");
        assert_eq!(
            ParakeetModelChoice::MultilingualUltra.model_id(),
            "parakeet-tdt-0.6b-ultra"
        );
        assert_eq!(
            ParakeetModelChoice::MultilingualUltra.display_name(),
            "Multilingual (Ultra)"
        );
        assert_eq!(
            ParakeetModelChoice::MultilingualUltra.short_name(),
            "Parakeet Ultra"
        );
        assert_eq!(ParakeetModelChoice::MultilingualUltra.language_count(), 25);

        assert_eq!(
            ParakeetModelChoice::resolve_default_choice(Some("ultra"), false, true, Some("en-US")),
            ParakeetModelChoice::EnglishV2
        );
        assert_eq!(
            ParakeetModelChoice::resolve_default_choice(None, true, false, Some("de-DE")),
            ParakeetModelChoice::MultilingualUltra
        );
    }

    #[test]
    fn sha256_matches_nist_test_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn cache_discovery_detects_onnx_and_coreml_bundles() {
        let root = temp_dir("cache");
        let onnx_dir = root.join("sherpa");
        std::fs::create_dir_all(&onnx_dir).unwrap();
        std::fs::write(onnx_dir.join("encoder-model.int8.onnx"), b"e").unwrap();
        std::fs::write(onnx_dir.join("decoder-model.int8.onnx"), b"d").unwrap();
        std::fs::write(onnx_dir.join("joiner-model.int8.onnx"), b"j").unwrap();
        std::fs::write(onnx_dir.join("tokens.txt"), b"t").unwrap();

        let loc = discover_cached_parakeet_in_roots(
            ParakeetModelChoice::EnglishV2,
            &[(ParakeetCacheSource::SherpaOnnx, onnx_dir.clone())],
        )
        .unwrap();
        assert_eq!(loc.source, ParakeetCacheSource::SherpaOnnx);
        assert!(loc.onnx_bundle.is_some());

        let coreml_dir = root.join("fluidaudio");
        std::fs::create_dir_all(coreml_dir.join("Encoder.mlmodelc")).unwrap();
        std::fs::write(
            coreml_dir.join("Encoder.mlmodelc").join("coremldata.bin"),
            b"c",
        )
        .unwrap();
        let loc2 = discover_cached_parakeet_in_roots(
            ParakeetModelChoice::MultilingualUltra,
            &[(ParakeetCacheSource::FluidAudioCoreMl, coreml_dir)],
        )
        .unwrap();
        assert_eq!(loc2.source, ParakeetCacheSource::FluidAudioCoreMl);
        assert!(loc2.has_coreml_bundle);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn pcm16_to_float_and_agc_and_vocab_extraction() {
        let pcm = vec![16384i16; 100];
        let floats = pcm16_to_float(&pcm, 18_400, 1_600, MAX_RECOGNITION_SAMPLES);
        assert_eq!(floats.len(), 18_400);
        assert!((floats[0] - 0.5).abs() < 1e-4);
        assert_eq!(floats[100], 0.0);

        assert_eq!(soft_clip(0.5), 0.5);
        assert!(soft_clip(2.0) < 1.0 && soft_clip(2.0) > 0.85);

        let quiet = vec![400i16; 1000];
        let norm = normalize_pcm16k_for_stt(&quiet);
        assert!(norm[0] > quiet[0]);

        let vocab = extract_vocabulary_strings(
            "cue",
            Some("Talk to Sanskar about Linear"),
            Some("Safari"),
            20,
            Some("AereCue_Workspace - GitHub"),
            &[],
        );
        assert!(vocab.contains(&"Cue".to_string()));
        assert!(vocab.contains(&"Sanskar".to_string()));
        assert!(vocab.contains(&"AereCue_Workspace".to_string()));
    }

    #[test]
    fn parse_parakeet_stdout_handles_json_and_plain_output() {
        let json_out = "Started\n{\"text\": \"open open router\"}\nDone!\n";
        assert_eq!(parse_parakeet_stdout(json_out), "open open router");

        let plain_out = "num threads: 4\n/tmp/a.wav\ncheck my inbox\nElapsed seconds: 0.12\n";
        assert_eq!(parse_parakeet_stdout(plain_out), "check my inbox");
    }

    #[tokio::test]
    async fn voice_pack_manager_downloads_verifies_sha256_and_detects_corruption() {
        let body_a = b"parakeet-encoder-bytes-123456";
        let body_b = b"parakeet-tokens-bytes-abcdef";
        let sha_a = sha256_hex(body_a);
        let sha_b = sha256_hex(body_b);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for payload in [body_a.as_slice(), body_b.as_slice(), body_a.as_slice()] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req = [0u8; 1024];
                let _ = stream.read(&mut req);
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(payload);
                let _ = stream.flush();
            }
        });

        let root = temp_dir("vpm");
        let mgr = VoicePackManager::with_models_root(Some(root.clone()));
        let manifest = VoicePackManifest {
            id: "parakeet-tdt-0.6b-v2".into(),
            display_name: "Parakeet v2".into(),
            choice: Some(ParakeetModelChoice::EnglishV2),
            artifacts: vec![
                VoicePackArtifact {
                    filename: "encoder.onnx".into(),
                    url: format!("http://{addr}/encoder.onnx"),
                    expected_sha256: Some(sha_a.clone()),
                    approx_bytes: body_a.len() as u64,
                },
                VoicePackArtifact {
                    filename: "tokens.txt".into(),
                    url: format!("http://{addr}/tokens.txt"),
                    expected_sha256: Some(sha_b.clone()),
                    approx_bytes: body_b.len() as u64,
                },
            ],
        };

        let progress_events = Arc::new(Mutex::new(Vec::new()));
        let events_ref = Arc::clone(&progress_events);
        let installed = mgr
            .download_pack(&manifest, move |p| {
                events_ref.lock().unwrap().push(p.clone());
            })
            .await
            .unwrap();

        assert_eq!(installed.sha256_by_file.get("encoder.onnx"), Some(&sha_a));
        assert_eq!(installed.sha256_by_file.get("tokens.txt"), Some(&sha_b));
        assert!(matches!(mgr.state(), VoicePackDownloadState::Ready { .. }));
        assert!(!progress_events.lock().unwrap().is_empty());

        // Bad SHA-256 must fail and leave Failed state.
        let bad_manifest = VoicePackManifest {
            id: "parakeet-bad".into(),
            display_name: "Parakeet Bad".into(),
            choice: None,
            artifacts: vec![VoicePackArtifact {
                filename: "encoder.onnx".into(),
                url: format!("http://{addr}/encoder.onnx"),
                expected_sha256: Some("0".repeat(64)),
                approx_bytes: body_a.len() as u64,
            }],
        };
        let err = mgr.download_pack(&bad_manifest, |_| {}).await.unwrap_err();
        assert!(matches!(err, VoicePackError::ChecksumMismatch { .. }));
        assert!(matches!(mgr.state(), VoicePackDownloadState::Failed { .. }));

        server.join().unwrap();
        mgr.remove_pack("parakeet-tdt-0.6b-v2").unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn parakeet_local_stt_falls_back_gracefully_through_hybrid_provider() {
        let parakeet = ParakeetLocalStt::unavailable(ParakeetModelChoice::EnglishV2);
        assert!(!parakeet.is_available());

        let cloud = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "open calendar".into(),
            is_final: true,
            language: Some("en".into()),
            confidence: Some(0.95),
            duration_ms: Some(120),
        }]);
        let hybrid_fallback =
            HybridSttProvider::new(crate::local_stt::LocalWhisperStt::unavailable(), cloud);
        let provider = ParakeetHybridStt::new(parakeet, hybrid_fallback);
        let wav = encode_pcm16_to_wav(&[100i16; 1600], 16_000, 1).unwrap();
        let res = provider
            .transcribe_wav(&wav, &SttConfig::default())
            .await
            .unwrap();
        assert_eq!(res.text, "open calendar");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn parakeet_local_stt_executes_runtime_and_normalizes_output() {
        use std::os::unix::fs::PermissionsExt;

        let root = temp_dir("exec");
        let bin = root.join("sherpa-onnx-offline");
        std::fs::write(
            &bin,
            "#!/bin/sh\necho '{\"text\": \"hey queue open open router\"}'\n",
        )
        .unwrap();
        let mut perms = std::fs::metadata(&bin).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&bin, perms).unwrap();

        let bundle = ParakeetOnnxBundle {
            encoder: root.join("encoder.onnx"),
            decoder: root.join("decoder.onnx"),
            joiner: root.join("joiner.onnx"),
            tokens: root.join("tokens.txt"),
        };
        for p in [
            &bundle.encoder,
            &bundle.decoder,
            &bundle.joiner,
            &bundle.tokens,
        ] {
            std::fs::write(p, b"x").unwrap();
        }
        let cache = ParakeetCacheLocation {
            choice: ParakeetModelChoice::EnglishV2,
            source: ParakeetCacheSource::AereCue,
            root_dir: root.clone(),
            onnx_bundle: Some(bundle),
            has_coreml_bundle: false,
        };

        let stt = ParakeetLocalStt::with_runtime_and_cache(
            ParakeetModelChoice::EnglishV2,
            Some(bin),
            Some(cache),
        );
        assert!(stt.is_available());
        let wav = encode_pcm16_to_wav(&[100i16; 1600], 16_000, 1).unwrap();
        let chunk = stt
            .transcribe_wav(&wav, &SttConfig::default())
            .await
            .unwrap();
        assert_eq!(chunk.text, "hey Cue open OpenRouter");
        assert_eq!(chunk.language.as_deref(), Some("en"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn candidate_dirs_include_unqualified_fluidaudio_parakeet_names() {
        let v2_dirs = candidate_parakeet_cache_dirs(ParakeetModelChoice::EnglishV2);
        assert!(v2_dirs.iter().any(|(src, p)| {
            *src == ParakeetCacheSource::FluidAudioCoreMl
                && p.file_name().and_then(|n| n.to_str()) == Some("parakeet-tdt-0.6b-v2")
        }));
        let ultra_dirs = candidate_parakeet_cache_dirs(ParakeetModelChoice::MultilingualUltra);
        assert!(ultra_dirs.iter().any(|(src, p)| {
            *src == ParakeetCacheSource::FluidAudioCoreMl
                && p.file_name().and_then(|n| n.to_str()) == Some("parakeet-tdt-0.6b-v3")
        }));
    }

    #[tokio::test]
    async fn voice_pack_manager_rejects_remote_plaintext_http_url() {
        let root = std::env::temp_dir().join(format!("cue-vp-http-{}", Uuid::new_v4()));
        let mgr = VoicePackManager::with_models_root(Some(root.clone()));
        let manifest = VoicePackManifest {
            id: "test-pack".into(),
            display_name: "Test Pack".into(),
            choice: Some(ParakeetModelChoice::EnglishV2),
            artifacts: vec![VoicePackArtifact {
                filename: "tokens.txt".into(),
                url: "http://example.com/tokens.txt".into(),
                approx_bytes: 16,
                expected_sha256: None,
            }],
        };
        let err = mgr.download_pack(&manifest, |_| {}).await.unwrap_err();
        assert!(matches!(err, VoicePackError::InvalidUrl(_)));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn wav_decode_and_pcm16_resample_round_trip() {
        let samples = vec![100i16, -200, 300, -400, 500, -600];
        let wav = encode_pcm16_to_wav(&samples, 16_000, 1).unwrap();
        let decoded = decode_wav_to_pcm16_16k_mono(&wav).unwrap();
        assert_eq!(decoded, samples);

        // Stereo downmix to mono
        let stereo = vec![1000i16, 3000, -2000, -4000];
        let mono = pcm16_to_16k_mono(&stereo, 16_000, 2).unwrap();
        assert_eq!(mono, vec![2000, -3000]);

        // 48 kHz -> 16 kHz linear resample shrinks by 3x
        let hi_rate = vec![1000i16; 480];
        let down = pcm16_to_16k_mono(&hi_rate, 48_000, 1).unwrap();
        assert_eq!(down.len(), 160);
        assert!(down.iter().all(|&s| s == 1000));
    }

    #[test]
    fn wav_extensible_pcm_is_decoded_and_float_subtype_rejected() {
        fn build_extensible(subformat_tag: u16, frames: usize) -> Vec<u8> {
            let channels: u16 = 2;
            let sample_rate: u32 = 48_000;
            let bits: u16 = 16;
            let block_align = channels * (bits / 8);
            let mut fmt = Vec::new();
            fmt.extend_from_slice(&0xFFFEu16.to_le_bytes()); // WAVE_FORMAT_EXTENSIBLE
            fmt.extend_from_slice(&channels.to_le_bytes());
            fmt.extend_from_slice(&sample_rate.to_le_bytes());
            fmt.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
            fmt.extend_from_slice(&block_align.to_le_bytes());
            fmt.extend_from_slice(&bits.to_le_bytes());
            fmt.extend_from_slice(&22u16.to_le_bytes()); // cbSize
            fmt.extend_from_slice(&bits.to_le_bytes()); // valid bits
            fmt.extend_from_slice(&3u32.to_le_bytes()); // channel mask
            fmt.extend_from_slice(&subformat_tag.to_le_bytes());
            fmt.extend_from_slice(&[
                0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
            ]);

            let mut data = Vec::new();
            for _ in 0..frames {
                data.extend_from_slice(&1000i16.to_le_bytes());
                data.extend_from_slice(&1000i16.to_le_bytes());
            }
            let mut out = Vec::new();
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(
                &(4u32 + (8 + fmt.len() as u32) + (8 + data.len() as u32)).to_le_bytes(),
            );
            out.extend_from_slice(b"WAVE");
            out.extend_from_slice(b"fmt ");
            out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
            out.extend_from_slice(&fmt);
            out.extend_from_slice(b"data");
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&data);
            out
        }

        // 48 frames @ 48 kHz stereo PCM inside WAVE_FORMAT_EXTENSIBLE -> 16 mono samples @ 16 kHz.
        let pcm = decode_wav_to_pcm16_16k_mono(&build_extensible(1, 48)).unwrap();
        assert_eq!(pcm.len(), 16);
        assert!(pcm.iter().all(|&s| s == 1000));

        // IEEE float (subformat 3) is still rejected as unsupported.
        let err = decode_wav_to_pcm16_16k_mono(&build_extensible(3, 48)).unwrap_err();
        assert!(matches!(err, SttError::InvalidAudio(_)));
    }

    #[test]
    fn runnable_coreml_bundle_requires_all_four_models_and_vocab() {
        let root = temp_dir("coreml-check");
        assert!(!has_runnable_coreml_parakeet_bundle(&root));
        for dir in [
            "Preprocessor.mlmodelc",
            "Encoder.mlmodelc",
            "Decoder.mlmodelc",
            "JointDecision.mlmodelc",
        ] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        assert!(!has_runnable_coreml_parakeet_bundle(&root));
        std::fs::write(root.join("parakeet_vocab.json"), b"{}").unwrap();
        assert!(has_runnable_coreml_parakeet_bundle(&root));
        let _ = std::fs::remove_dir_all(&root);
    }
}
