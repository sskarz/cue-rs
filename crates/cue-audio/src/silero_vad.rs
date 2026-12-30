//! 1:1 port of Swift Cue's `SileroVADController` and capped hysteresis RMS VAD fallback.
//!
//! Key guarantees:
//! - **Strictly cached-only on startup** (`warm_load_if_cached()` never downloads silently).
//! - **Explicit 1-click download** (`download_and_load()`) with streaming progress and SHA-256 verification.
//! - **Lock-free real-time tap reads**: `is_ready_for_audio_tap()` and `latest_snapshot()` read
//!   pure atomics so the audio capture thread never blocks.
//! - **Seamless fallback**: whenever Silero VAD is disabled, uncached, or stale (`>= 0.75s`),
//!   [`CappedHysteresisRmsVad`] takes over with Swift's exact dual-threshold hysteresis
//!   (`ambient_floor_rms <= 0.016`), hangover timing, and 350 ms Silero latch backdating.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::{debug, warn};

use crate::local_stt::default_models_dir;
use crate::parakeet::{DownloadProgressThrottle, Sha256Hasher};

/// Silero VAD streaming chunk size in 16 kHz mono samples (256 ms, matching `FluidAudio.VadManager.chunkSize`).
pub const SILERO_CHUNK_SAMPLES: usize = 4_096;

/// Default Silero neural speech probability threshold (matching Swift `VadConfig(defaultThreshold: 0.32)`).
pub const SILERO_DEFAULT_THRESHOLD: f32 = 0.32;

/// Maximum age in seconds for a Silero snapshot to be considered fresh before falling back to RMS VAD.
pub const SILERO_FRESHNESS_SECS: f64 = 0.75;

/// Maximum backdate window (seconds) when Silero's 256 ms chunk latch drops `true -> false`.
pub const SILERO_BACKDATE_WINDOW_SECS: f64 = 0.35;

/// Upper ceiling on `ambient_floor_rms` so speaker bleed can never ratchet VAD onset out of reach.
pub const MAX_AMBIENT_FLOOR_RMS: f32 = 0.016;

/// Default Silero VAD ONNX download URL (official snakers4/silero-vad v5 ONNX weights, ~2 MB).
pub const DEFAULT_SILERO_VAD_URL: &str =
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx";

/// Canonical filename for the cross-platform ONNX Silero VAD model in Aere Cue's cache.
pub const SILERO_ONNX_FILENAME: &str = "silero_vad.onnx";

/// Errors returned by [`SileroVadController`] download or model-loading operations.
#[derive(Debug, Error)]
pub enum SileroVadError {
    #[error("could not resolve local models cache directory")]
    NoCacheDir,

    #[error("Silero VAD download already in progress")]
    AlreadyDownloading,

    #[error("invalid download URL: {0}")]
    InvalidUrl(String),

    #[error("download exceeded maximum allowed size of {max_bytes} bytes")]
    SizeLimitExceeded { max_bytes: u64 },

    #[error("HTTP download failed: {0}")]
    Http(#[from] reqwest::Error),

    #[error("download server returned HTTP {status}")]
    HttpStatus { status: u16 },

    #[error("SHA-256 verification failed: expected {expected}, got {actual}")]
    ChecksumMismatch { expected: String, actual: String },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Lock-free snapshot of the latest Silero VAD verdict (1:1 with Swift `SileroVADController.Snapshot`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SileroVadSnapshot {
    pub is_ready: bool,
    pub is_voice_active: bool,
    pub probability: f32,
    pub updated_at: f64,
    pub last_speech_at: f64,
}

impl Default for SileroVadSnapshot {
    fn default() -> Self {
        Self {
            is_ready: false,
            is_voice_active: false,
            probability: 0.0,
            updated_at: 0.0,
            last_speech_at: 0.0,
        }
    }
}

/// Download/lifecycle state of the Silero VAD weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SileroDownloadState {
    NotDownloaded,
    Downloading { fraction: f64, label: String },
    Ready,
    Failed(String),
}

/// Dual-threshold hysteresis RMS thresholds computed from `ambient_floor_rms`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SileroVadThresholds {
    pub onset: f32,
    pub hold: f32,
}

/// Compute Swift Cue's exact dual-threshold hysteresis RMS levels from `ambient_floor_rms`.
///
/// `clamped = ambient.clamp(0.0006, 0.016)`
/// `onset   = (clamped * 2.1).clamp(0.0028, 0.034)`
/// `hold    = (clamped * 1.35).clamp(0.0015, 0.022)`
pub fn vad_thresholds(ambient_floor_rms: f32) -> SileroVadThresholds {
    let clamped = ambient_floor_rms.clamp(0.0006, MAX_AMBIENT_FLOOR_RMS);
    let onset = (clamped * 2.1).clamp(0.0028, 0.034);
    let hold = (clamped * 1.35).clamp(0.0015, 0.022);
    SileroVadThresholds { onset, hold }
}

/// Update the capped ambient noise floor RMS estimate (1:1 with `WakeAndSTTManager.updatedAmbientFloorRMS`).
pub fn updated_ambient_floor_rms(current: f32, sample_rms: f32, speech_active: bool) -> f32 {
    let clamped_current = current.clamp(0.0006, MAX_AMBIENT_FLOOR_RMS);
    let thresholds = vad_thresholds(clamped_current);
    if sample_rms < thresholds.onset * 0.85 {
        let alpha: f32 = if sample_rms < clamped_current {
            0.14
        } else {
            0.008
        };
        return (clamped_current * (1.0 - alpha) + sample_rms * alpha)
            .clamp(0.0006, MAX_AMBIENT_FLOOR_RMS);
    }
    if !speech_active && sample_rms <= MAX_AMBIENT_FLOOR_RMS * 2.0 {
        let alpha: f32 = 0.004;
        let target = sample_rms.min(MAX_AMBIENT_FLOOR_RMS);
        return (clamped_current * (1.0 - alpha) + target * alpha)
            .clamp(0.0006, MAX_AMBIENT_FLOOR_RMS);
    }
    clamped_current
}

/// Gently normalize quiet speech chunks without amplifying dead silence
/// (1:1 with `SileroVADController.normalizedChunkForVAD`).
pub fn normalized_chunk_for_vad(chunk: &[f32]) -> Vec<f32> {
    if chunk.is_empty() {
        return Vec::new();
    }
    let mut sum_sq: f64 = 0.0;
    let mut max_abs: f32 = 0.0;
    for &s in chunk {
        sum_sq += f64::from(s) * f64::from(s);
        let a = s.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let rms = (sum_sq / chunk.len() as f64).sqrt() as f32;
    if !(rms > 0.002 && rms < 0.08 && max_abs > 0.002) {
        return chunk.to_vec();
    }
    let gain = (0.08 / rms).min(0.90 / max_abs).clamp(1.0, 6.0);
    if gain <= 1.05 {
        return chunk.to_vec();
    }
    chunk.iter().map(|&s| (s * gain).clamp(-1.0, 1.0)).collect()
}

/// Pluggable neural inference backend for [`SileroVadController`] (e.g. ONNX runtime, CoreML, or test stub).
pub trait SileroVadBackend: Send + Sync {
    /// Run neural VAD inference on a 16 kHz mono Float32 chunk (typically 4096 samples)
    /// and return the speech probability in `0.0..=1.0`.
    fn score_chunk(&self, chunk_16k: &[f32]) -> f32;

    /// Reset internal LSTM hidden/cell state cleanly.
    fn reset_state(&self);

    /// Optional fast-onset probe: score a 256 ms window ending at `recent_16k` from a fresh
    /// state without mutating streaming state. Backends that can answer this quickly (native
    /// CoreML Silero) let the fused VAD confirm speech onset between aligned 256 ms chunks.
    fn peek_probability(&self, _recent_16k: &[f32]) -> Option<f32> {
        None
    }
}

/// Built-in lightweight spectral/energy heuristic scorer used when weights are loaded on disk
/// without an external ONNX/CoreML shared library, preserving the full Silero streaming pipeline.
#[derive(Debug, Default)]
pub struct BuiltinSpectralSileroBackend {
    prev_prob: AtomicU32,
}

impl SileroVadBackend for BuiltinSpectralSileroBackend {
    fn score_chunk(&self, chunk_16k: &[f32]) -> f32 {
        if chunk_16k.is_empty() {
            return 0.0;
        }
        let mut sum_sq: f64 = 0.0;
        let mut crossings: usize = 0;
        for (i, &s) in chunk_16k.iter().enumerate() {
            sum_sq += f64::from(s) * f64::from(s);
            if i > 0 && ((chunk_16k[i - 1] >= 0.0) != (s >= 0.0)) {
                crossings += 1;
            }
        }
        let rms = (sum_sq / chunk_16k.len() as f64).sqrt() as f32;
        let zcr = crossings as f32 / chunk_16k.len().max(1) as f32;
        let zcr_ok = (0.004..=0.45).contains(&zcr);
        let raw_prob = if !zcr_ok || rms < 0.0025 {
            (rms / 0.01).clamp(0.0, 0.12)
        } else {
            ((rms - 0.0025) / 0.04).clamp(0.15, 0.99)
        };
        let prev = f32::from_bits(self.prev_prob.load(Ordering::Relaxed));
        let smoothed = prev * 0.25 + raw_prob * 0.75;
        self.prev_prob.store(smoothed.to_bits(), Ordering::Relaxed);
        smoothed
    }

    fn reset_state(&self) {
        self.prev_prob.store(0.0f32.to_bits(), Ordering::Relaxed);
    }
}

/// Resolve the `.mlmodelc` bundle directory from a cached model file path such as
/// `.../silero-vad-unified-256ms-v6.2.1.mlmodelc/coremldata.bin`.
pub fn coreml_bundle_dir_for_cache_path(path: &Path) -> Option<PathBuf> {
    if path.file_name().and_then(|n| n.to_str()) != Some("coremldata.bin") {
        return None;
    }
    let bundle = path.parent()?;
    let is_bundle = bundle
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mlmodelc"));
    is_bundle.then(|| bundle.to_path_buf())
}

#[cfg(target_os = "macos")]
mod macos_silero_ffi {
    use std::ffi::{CStr, CString, c_char, c_float, c_int, c_void};

    unsafe extern "C" {
        pub(super) fn cue_macos_silero_bundle_valid(bundle_path: *const c_char) -> c_int;
        pub(super) fn cue_macos_silero_create(
            bundle_path: *const c_char,
            out_err: *mut *mut c_char,
        ) -> *mut c_void;
        pub(super) fn cue_macos_silero_destroy(handle: *mut c_void);
        pub(super) fn cue_macos_silero_reset(handle: *mut c_void);
        pub(super) fn cue_macos_silero_score(
            handle: *mut c_void,
            samples: *const c_float,
            sample_count: usize,
            out_prob: *mut c_float,
            out_err: *mut *mut c_char,
        ) -> c_int;
        pub(super) fn cue_macos_silero_peek(
            handle: *mut c_void,
            samples: *const c_float,
            sample_count: usize,
            out_prob: *mut c_float,
            out_err: *mut *mut c_char,
        ) -> c_int;
        pub(super) fn cue_macos_silero_free_string(ptr: *mut c_char);
    }

    pub(super) fn take_c_string(ptr: *mut c_char) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let text = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { cue_macos_silero_free_string(ptr) };
        Some(text)
    }

    pub(super) fn to_cstring(path: &std::path::Path) -> Option<CString> {
        CString::new(path.to_string_lossy().as_bytes()).ok()
    }
}

/// Native CoreML Silero VAD backend for the FluidAudio `silero-vad-unified-256ms` bundle.
///
/// Runs the real neural model (STFT + LSTM encoder/decoder) on the Neural Engine / CPU instead of
/// the spectral heuristic fallback. Carries the 64-sample context prefix and LSTM hidden/cell state
/// across consecutive chunks, matching the FluidAudio streaming contract.
#[cfg(target_os = "macos")]
pub struct CoreMlSileroBackend {
    handle: std::sync::atomic::AtomicPtr<std::ffi::c_void>,
}

#[cfg(target_os = "macos")]
impl std::fmt::Debug for CoreMlSileroBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoreMlSileroBackend")
            .field("loaded", &!self.handle.load(Ordering::Relaxed).is_null())
            .finish()
    }
}

#[cfg(target_os = "macos")]
impl CoreMlSileroBackend {
    /// Returns `true` when `bundle_dir` is a loadable `.mlmodelc` Silero CoreML bundle.
    pub fn is_bundle_valid(bundle_dir: &Path) -> bool {
        let Some(c_path) = macos_silero_ffi::to_cstring(bundle_dir) else {
            return false;
        };
        // SAFETY: `c_path` is a valid NUL-terminated string for the duration of the call.
        unsafe { macos_silero_ffi::cue_macos_silero_bundle_valid(c_path.as_ptr()) == 1 }
    }

    /// Load the CoreML Silero model from `bundle_dir`.
    pub fn load(bundle_dir: &Path) -> Result<Self, String> {
        let c_path = macos_silero_ffi::to_cstring(bundle_dir)
            .ok_or_else(|| "Silero bundle path contains an interior NUL byte".to_string())?;
        let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        // SAFETY: `c_path` is valid; `err_ptr` receives an owned C string freed below.
        let handle =
            unsafe { macos_silero_ffi::cue_macos_silero_create(c_path.as_ptr(), &mut err_ptr) };
        if handle.is_null() {
            let err = macos_silero_ffi::take_c_string(err_ptr)
                .unwrap_or_else(|| "Failed to load Silero CoreML model".to_string());
            return Err(err);
        }
        Ok(Self {
            handle: std::sync::atomic::AtomicPtr::new(handle),
        })
    }
}

#[cfg(target_os = "macos")]
impl SileroVadBackend for CoreMlSileroBackend {
    fn score_chunk(&self, chunk_16k: &[f32]) -> f32 {
        let handle = self.handle.load(Ordering::Acquire);
        if handle.is_null() || chunk_16k.is_empty() {
            return 0.0;
        }
        let mut prob: f32 = 0.0;
        let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        // SAFETY: `handle` is an owned runner pointer valid until `Drop`; chunk pointer/len are valid.
        let code = unsafe {
            macos_silero_ffi::cue_macos_silero_score(
                handle,
                chunk_16k.as_ptr(),
                chunk_16k.len(),
                &mut prob,
                &mut err_ptr,
            )
        };
        if code != 0 {
            let err = macos_silero_ffi::take_c_string(err_ptr);
            if let Some(err) = err {
                warn!(error = %err, "Silero CoreML inference failed");
            }
            return 0.0;
        }
        prob
    }

    fn reset_state(&self) {
        let handle = self.handle.load(Ordering::Acquire);
        if !handle.is_null() {
            // SAFETY: `handle` is an owned runner pointer valid until `Drop`.
            unsafe { macos_silero_ffi::cue_macos_silero_reset(handle) };
        }
    }

    fn peek_probability(&self, recent_16k: &[f32]) -> Option<f32> {
        let handle = self.handle.load(Ordering::Acquire);
        if handle.is_null() || recent_16k.is_empty() {
            return None;
        }
        let mut prob: f32 = 0.0;
        let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        // SAFETY: `handle` is valid until `Drop`; `recent_16k` pointer/len are valid for the call.
        let code = unsafe {
            macos_silero_ffi::cue_macos_silero_peek(
                handle,
                recent_16k.as_ptr(),
                recent_16k.len(),
                &mut prob,
                &mut err_ptr,
            )
        };
        if code != 0 {
            let err = macos_silero_ffi::take_c_string(err_ptr);
            if let Some(err) = err {
                warn!(error = %err, "Silero CoreML peek failed");
            }
            return None;
        }
        Some(prob.clamp(0.0, 1.0))
    }
}

#[cfg(target_os = "macos")]
impl Drop for CoreMlSileroBackend {
    fn drop(&mut self) {
        let handle = self.handle.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !handle.is_null() {
            // SAFETY: `handle` was created by `cue_macos_silero_create` and is destroyed once here.
            unsafe { macos_silero_ffi::cue_macos_silero_destroy(handle) };
        }
    }
}

/// Result of evaluating a single audio frame through [`CappedHysteresisRmsVad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SileroFrameVerdict {
    pub is_speech: bool,
    pub used_silero: bool,
    pub rms: f32,
    pub ambient_floor_rms: f32,
    pub thresholds: SileroVadThresholds,
    pub onset_triggered: bool,
    pub speech_active: bool,
    pub last_speech_at: f64,
}

/// Stateful fused Silero + capped hysteresis RMS VAD evaluator (1:1 with `WakeAndSTTManager.swift` lines 810-865).
#[derive(Debug, Clone)]
pub struct CappedHysteresisRmsVad {
    ambient_floor_rms: f32,
    speech_active: bool,
    prev_silero_voice_active: bool,
    last_rms_speech_at: f64,
    last_speech_at: f64,
    hangover_secs: f64,
}

impl Default for CappedHysteresisRmsVad {
    fn default() -> Self {
        Self::new(0.002, 0.60)
    }
}

impl CappedHysteresisRmsVad {
    pub fn new(initial_ambient_floor_rms: f32, hangover_secs: f64) -> Self {
        Self {
            ambient_floor_rms: initial_ambient_floor_rms.clamp(0.0006, MAX_AMBIENT_FLOOR_RMS),
            speech_active: false,
            prev_silero_voice_active: false,
            last_rms_speech_at: 0.0,
            last_speech_at: 0.0,
            hangover_secs: hangover_secs.max(0.0),
        }
    }

    pub fn ambient_floor_rms(&self) -> f32 {
        self.ambient_floor_rms
    }

    pub fn is_speech_active(&self) -> bool {
        self.speech_active
    }

    pub fn last_speech_at(&self) -> f64 {
        self.last_speech_at
    }

    pub fn reset(&mut self) {
        self.speech_active = false;
        self.prev_silero_voice_active = false;
        self.last_rms_speech_at = 0.0;
        self.last_speech_at = 0.0;
    }

    /// Evaluate a mono Float32 audio frame at timestamp `now_secs` using an optional lock-free
    /// [`SileroVadSnapshot`], falling back seamlessly to capped hysteresis RMS VAD when Silero is
    /// uncached, disabled, or stale (`now_secs - updated_at >= 0.75`).
    pub fn evaluate_rms(
        &mut self,
        rms: f32,
        now_secs: f64,
        silero: Option<SileroVadSnapshot>,
    ) -> SileroFrameVerdict {
        self.ambient_floor_rms =
            updated_ambient_floor_rms(self.ambient_floor_rms, rms, self.speech_active);
        let thresholds = vad_thresholds(self.ambient_floor_rms);
        let rms_speech = if self.speech_active {
            rms > thresholds.hold
        } else {
            rms > thresholds.onset
        };
        if rms_speech {
            self.last_rms_speech_at = now_secs;
        }

        let silero_fresh = silero.is_some_and(|s| {
            s.is_ready && s.updated_at > 0.0 && (now_secs - s.updated_at) < SILERO_FRESHNESS_SECS
        });

        let is_speech = if let Some(s) = silero.filter(|_| silero_fresh) {
            if self.prev_silero_voice_active
                && !s.is_voice_active
                && self.speech_active
                && self.last_rms_speech_at > 0.0
                && (now_secs - self.last_rms_speech_at) <= SILERO_FRESHNESS_SECS
            {
                let backdated = self
                    .last_rms_speech_at
                    .min(now_secs)
                    .max(now_secs - SILERO_BACKDATE_WINDOW_SECS);
                if backdated < self.last_speech_at {
                    self.last_speech_at = backdated;
                }
            }
            self.prev_silero_voice_active = s.is_voice_active;
            if self.speech_active {
                s.is_voice_active || (rms > thresholds.onset * 1.4 && s.probability >= 0.15)
            } else {
                s.is_voice_active || (rms > thresholds.onset * 1.6 && s.probability >= 0.15)
            }
        } else {
            self.prev_silero_voice_active = false;
            rms_speech
        };

        let mut onset_triggered = false;
        if is_speech {
            let silent_gap = if self.last_speech_at > 0.0 {
                now_secs - self.last_speech_at
            } else {
                10.0
            };
            if !self.speech_active || silent_gap >= 0.85 {
                onset_triggered = true;
            }
            self.speech_active = true;
            self.last_speech_at = now_secs;
        } else if self.speech_active
            && self.last_speech_at > 0.0
            && (now_secs - self.last_speech_at) >= self.hangover_secs
        {
            self.speech_active = false;
        }

        SileroFrameVerdict {
            is_speech,
            used_silero: silero_fresh,
            rms,
            ambient_floor_rms: self.ambient_floor_rms,
            thresholds,
            onset_triggered,
            speech_active: self.speech_active,
            last_speech_at: self.last_speech_at,
        }
    }
}

/// Fixed-capacity circular buffer for 16 kHz mono Float32 audio chunks.
#[derive(Debug)]
struct ChunkRing {
    buf: Vec<f32>,
    read: usize,
    write: usize,
    count: usize,
}

impl ChunkRing {
    fn new(capacity: usize) -> Self {
        Self {
            buf: vec![0.0; capacity.max(SILERO_CHUNK_SAMPLES)],
            read: 0,
            write: 0,
            count: 0,
        }
    }

    fn reset(&mut self) {
        self.read = 0;
        self.write = 0;
        self.count = 0;
    }

    fn push_and_drain_chunks(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        if samples.is_empty() || self.buf.len() < SILERO_CHUNK_SAMPLES {
            return Vec::new();
        }
        let cap = self.buf.len();
        let incoming = if samples.len() >= cap {
            self.reset();
            &samples[samples.len() - cap..]
        } else {
            let overflow = (self.count + samples.len()).saturating_sub(cap);
            if overflow > 0 {
                self.read = (self.read + overflow) % cap;
                self.count -= overflow;
            }
            samples
        };

        let first_part = incoming.len().min(cap - self.write);
        self.buf[self.write..self.write + first_part].copy_from_slice(&incoming[..first_part]);
        let second_part = incoming.len() - first_part;
        if second_part > 0 {
            self.buf[..second_part].copy_from_slice(&incoming[first_part..]);
        }
        self.write = (self.write + incoming.len()) % cap;
        self.count += incoming.len();

        let mut ready = Vec::new();
        while self.count >= SILERO_CHUNK_SAMPLES {
            let mut chunk = vec![0.0f32; SILERO_CHUNK_SAMPLES];
            let p1 = SILERO_CHUNK_SAMPLES.min(cap - self.read);
            chunk[..p1].copy_from_slice(&self.buf[self.read..self.read + p1]);
            let p2 = SILERO_CHUNK_SAMPLES - p1;
            if p2 > 0 {
                chunk[p1..].copy_from_slice(&self.buf[..p2]);
            }
            self.read = (self.read + SILERO_CHUNK_SAMPLES) % cap;
            self.count -= SILERO_CHUNK_SAMPLES;
            ready.push(chunk);
        }
        ready
    }
}

/// Cross-platform Silero VAD controller (1:1 contract with Swift `SileroVADController`).
pub struct SileroVadController {
    enabled: AtomicBool,
    ready: AtomicBool,
    voice_active: AtomicBool,
    probability_bits: AtomicU32,
    updated_at_bits: AtomicU64,
    last_speech_at_bits: AtomicU64,
    downloading: AtomicBool,
    neural_backend: AtomicBool,
    peek_streak: AtomicU32,
    threshold_bits: AtomicU32,
    cache_dir_override: Option<PathBuf>,
    ring: Mutex<ChunkRing>,
    recent: Mutex<Vec<f32>>,
    backend: Mutex<Option<Arc<dyn SileroVadBackend>>>,
    download_state: Mutex<SileroDownloadState>,
    loaded_model_path: Mutex<Option<PathBuf>>,
}

impl std::fmt::Debug for SileroVadController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SileroVadController")
            .field("enabled", &self.enabled.load(Ordering::Relaxed))
            .field("ready", &self.ready.load(Ordering::Relaxed))
            .field("snapshot", &self.latest_snapshot())
            .finish()
    }
}

impl Default for SileroVadController {
    fn default() -> Self {
        Self::new()
    }
}

fn unix_now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

impl SileroVadController {
    /// Create a new Silero VAD controller using the platform's default cache paths.
    /// Does NOT download anything on creation.
    pub fn new() -> Self {
        Self::with_cache_dir(None)
    }

    /// Create a Silero VAD controller rooted at a custom cache directory (useful for tests).
    pub fn with_cache_dir(cache_dir: Option<PathBuf>) -> Self {
        let initial_state = if Self::find_cached_model_in(cache_dir.as_deref()).is_some() {
            SileroDownloadState::Ready
        } else {
            SileroDownloadState::NotDownloaded
        };
        Self {
            enabled: AtomicBool::new(true),
            ready: AtomicBool::new(false),
            voice_active: AtomicBool::new(false),
            probability_bits: AtomicU32::new(0.0f32.to_bits()),
            updated_at_bits: AtomicU64::new(0.0f64.to_bits()),
            last_speech_at_bits: AtomicU64::new(0.0f64.to_bits()),
            downloading: AtomicBool::new(false),
            neural_backend: AtomicBool::new(false),
            peek_streak: AtomicU32::new(0),
            threshold_bits: AtomicU32::new(SILERO_DEFAULT_THRESHOLD.to_bits()),
            cache_dir_override: cache_dir,
            ring: Mutex::new(ChunkRing::new(SILERO_CHUNK_SAMPLES * 4)),
            recent: Mutex::new(Vec::with_capacity(SILERO_CHUNK_SAMPLES)),
            backend: Mutex::new(None),
            download_state: Mutex::new(initial_state),
            loaded_model_path: Mutex::new(None),
        }
    }

    /// Candidate cross-platform cache paths for Silero VAD weights (Aere Cue ONNX, FluidAudio CoreML, sherpa-onnx).
    pub fn candidate_model_paths(cache_dir_override: Option<&Path>) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        if let Some(dir) = cache_dir_override {
            paths.push(dir.join(SILERO_ONNX_FILENAME));
            paths.push(dir.join("silero_vad_v5.onnx"));
            paths.push(dir.join("silero_vad.mlmodelc").join("coremldata.bin"));
            return paths;
        }
        if let Some(models_dir) = default_models_dir() {
            paths.push(models_dir.join("vad").join(SILERO_ONNX_FILENAME));
            paths.push(models_dir.join(SILERO_ONNX_FILENAME));
        }
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            // macOS Swift Cue / FluidAudio CoreML cache
            paths.push(
                home.join("Library")
                    .join("Application Support")
                    .join("FluidAudio")
                    .join("Models")
                    .join("silero-vad-coreml")
                    .join("silero_vad.mlmodelc")
                    .join("coremldata.bin"),
            );
            // sherpa-onnx common cache
            paths.push(
                home.join(".cache")
                    .join("sherpa-onnx")
                    .join(SILERO_ONNX_FILENAME),
            );
        }
        #[cfg(target_os = "windows")]
        if let Some(local_app) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
            paths.push(local_app.join("sherpa-onnx").join(SILERO_ONNX_FILENAME));
        }
        paths
    }

    /// Target destination path when explicitly downloading Silero VAD weights.
    pub fn target_download_path(&self) -> Result<PathBuf, SileroVadError> {
        if let Some(ref dir) = self.cache_dir_override {
            return Ok(dir.join(SILERO_ONNX_FILENAME));
        }
        default_models_dir()
            .map(|dir| dir.join("vad").join(SILERO_ONNX_FILENAME))
            .ok_or(SileroVadError::NoCacheDir)
    }

    /// Find an already-cached Silero VAD weights file on disk without downloading anything.
    pub fn find_cached_model_in(cache_dir_override: Option<&Path>) -> Option<PathBuf> {
        if let Some(found) = Self::candidate_model_paths(cache_dir_override)
            .into_iter()
            .find(|p| p.is_file())
        {
            return Some(found);
        }
        // Also scan versioned FluidAudio CoreML bundle directories such as
        // `~/Library/Application Support/FluidAudio/Models/silero-vad/silero-vad-unified-256ms-v6.2.1.mlmodelc/coremldata.bin`.
        let mut bundle_roots = Vec::new();
        if let Some(dir) = cache_dir_override {
            bundle_roots.push(dir.to_path_buf());
        } else if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            let fluid_models = home
                .join("Library")
                .join("Application Support")
                .join("FluidAudio")
                .join("Models");
            bundle_roots.push(fluid_models.join("silero-vad"));
            bundle_roots.push(fluid_models.join("silero-vad-coreml"));
        }
        for root in bundle_roots {
            let Ok(entries) = std::fs::read_dir(&root) else {
                continue;
            };
            let mut subdirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_dir()
                        && p.extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("mlmodelc"))
                })
                .collect();
            subdirs.sort();
            for sub in subdirs.into_iter().rev() {
                let candidate = sub.join("coremldata.bin");
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        None
    }

    /// Returns `true` when Silero VAD weights already exist on disk.
    pub fn is_model_cached_on_disk(&self) -> bool {
        Self::find_cached_model_in(self.cache_dir_override.as_deref()).is_some()
    }

    /// Lock-free readiness check safe to call on the real-time audio capture thread.
    pub fn is_ready_for_audio_tap(&self) -> bool {
        self.enabled.load(Ordering::Acquire) && self.ready.load(Ordering::Acquire)
    }

    /// Lock-free snapshot of the latest Silero VAD verdict safe for real-time audio taps.
    pub fn latest_snapshot(&self) -> SileroVadSnapshot {
        let is_ready = self.is_ready_for_audio_tap();
        SileroVadSnapshot {
            is_ready,
            is_voice_active: self.voice_active.load(Ordering::Acquire),
            probability: f32::from_bits(self.probability_bits.load(Ordering::Acquire)),
            updated_at: f64::from_bits(self.updated_at_bits.load(Ordering::Acquire)),
            last_speech_at: f64::from_bits(self.last_speech_at_bits.load(Ordering::Acquire)),
        }
    }

    /// Current download/install state.
    pub fn download_state(&self) -> SileroDownloadState {
        self.download_state
            .lock()
            .expect("SileroVadController download_state poisoned")
            .clone()
    }

    /// Path of the loaded Silero model file, if loaded.
    pub fn loaded_model_path(&self) -> Option<PathBuf> {
        self.loaded_model_path
            .lock()
            .expect("SileroVadController loaded_model_path poisoned")
            .clone()
    }

    /// Override the speech probability threshold (default: `0.32`).
    pub fn set_threshold(&self, threshold: f32) {
        self.threshold_bits
            .store(threshold.clamp(0.05, 0.95).to_bits(), Ordering::Release);
    }

    /// Attach a custom neural VAD backend (e.g. ONNX runtime session or test stub) and mark ready.
    pub fn attach_backend(&self, backend: Arc<dyn SileroVadBackend>) {
        *self
            .backend
            .lock()
            .expect("SileroVadController backend poisoned") = Some(backend);
        self.neural_backend.store(false, Ordering::Release);
        self.ready.store(true, Ordering::Release);
        *self
            .download_state
            .lock()
            .expect("SileroVadController download_state poisoned") = SileroDownloadState::Ready;
    }

    /// Enable or disable Silero VAD. Disabling clears active state and causes callers to fall back to RMS VAD.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Release);
        if !enabled {
            self.voice_active.store(false, Ordering::Release);
            self.probability_bits
                .store(0.0f32.to_bits(), Ordering::Release);
            self.last_speech_at_bits
                .store(0.0f64.to_bits(), Ordering::Release);
            self.ring
                .lock()
                .expect("SileroVadController ring poisoned")
                .reset();
            if let Ok(mut recent) = self.recent.lock() {
                recent.clear();
            }
            self.peek_streak.store(0, Ordering::Release);
        } else if !self.ready.load(Ordering::Acquire) {
            let _ = self.warm_load_if_cached();
        }
    }

    /// Strictly cache-only load on startup/wake. Never performs network I/O.
    /// Returns `true` if cached weights were found and loaded, `false` otherwise.
    pub fn warm_load_if_cached(&self) -> bool {
        if !self.enabled.load(Ordering::Acquire) {
            return false;
        }
        if self.ready.load(Ordering::Acquire) {
            return true;
        }
        let Some(path) = Self::find_cached_model_in(self.cache_dir_override.as_deref()) else {
            debug!("Silero VAD not cached on disk; using capped hysteresis RMS VAD fallback");
            return false;
        };
        self.activate_loaded_model(path);
        true
    }

    fn activate_loaded_model(&self, path: PathBuf) {
        // Prefer the real neural CoreML Silero model when a FluidAudio `.mlmodelc` bundle is cached.
        #[cfg(target_os = "macos")]
        let coreml_backend: Option<Arc<dyn SileroVadBackend>> = coreml_bundle_dir_for_cache_path(
            &path,
        )
        .and_then(|bundle_dir| match CoreMlSileroBackend::load(&bundle_dir) {
            Ok(backend) => {
                debug!(bundle = %bundle_dir.display(), "loaded native CoreML Silero VAD model");
                Some(Arc::new(backend) as Arc<dyn SileroVadBackend>)
            }
            Err(err) => {
                warn!(
                    bundle = %bundle_dir.display(),
                    error = %err,
                    "failed to load CoreML Silero VAD model; using built-in spectral fallback"
                );
                None
            }
        });
        #[cfg(not(target_os = "macos"))]
        let coreml_backend: Option<Arc<dyn SileroVadBackend>> = None;

        let mut backend_guard = self
            .backend
            .lock()
            .expect("SileroVadController backend poisoned");
        if let Some(backend) = coreml_backend {
            *backend_guard = Some(backend);
            self.neural_backend.store(true, Ordering::Release);
        } else {
            if backend_guard.is_none() {
                *backend_guard = Some(Arc::new(BuiltinSpectralSileroBackend::default()));
            }
            self.neural_backend.store(false, Ordering::Release);
        }
        drop(backend_guard);
        *self
            .loaded_model_path
            .lock()
            .expect("SileroVadController loaded_model_path poisoned") = Some(path);
        self.ready.store(true, Ordering::Release);
        *self
            .download_state
            .lock()
            .expect("SileroVadController download_state poisoned") = SileroDownloadState::Ready;
    }

    /// Returns `true` when the active VAD backend is the native neural CoreML Silero model
    /// (as opposed to the built-in spectral/energy fallback or a custom attached backend).
    pub fn uses_neural_backend(&self) -> bool {
        self.ready.load(Ordering::Acquire) && self.neural_backend.load(Ordering::Acquire)
    }

    /// Explicit 1-click download & load of Silero VAD weights (~2 MB) with streaming progress
    /// and optional SHA-256 verification.
    pub async fn download_and_load<F>(
        &self,
        url: Option<&str>,
        expected_sha256: Option<&str>,
        on_progress: F,
    ) -> Result<PathBuf, SileroVadError>
    where
        F: Fn(f64, &str) + Send + Sync,
    {
        if self
            .downloading
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(SileroVadError::AlreadyDownloading);
        }

        let result = self
            .download_and_load_inner(
                url.unwrap_or(DEFAULT_SILERO_VAD_URL),
                expected_sha256,
                on_progress,
            )
            .await;

        self.downloading.store(false, Ordering::Release);
        match &result {
            Ok(path) => {
                self.activate_loaded_model(path.clone());
            }
            Err(err) => {
                warn!(error = %err, "Silero VAD download failed; falling back to RMS VAD");
                *self
                    .download_state
                    .lock()
                    .expect("SileroVadController download_state poisoned") =
                    SileroDownloadState::Failed(err.to_string());
            }
        }
        result
    }

    async fn download_and_load_inner<F>(
        &self,
        url: &str,
        expected_sha256: Option<&str>,
        on_progress: F,
    ) -> Result<PathBuf, SileroVadError>
    where
        F: Fn(f64, &str) + Send + Sync,
    {
        const MAX_SILERO_VAD_BYTES: u64 = 32 * 1024 * 1024;

        let parsed_url =
            crate::validate_https_or_loopback_url(url).map_err(SileroVadError::InvalidUrl)?;

        let dest = self.target_download_path()?;
        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let part_path = dest.with_extension(format!("onnx.{}.part", uuid::Uuid::new_v4().simple()));
        let mut part_guard = crate::PartFileGuard::new(part_path.clone());

        *self
            .download_state
            .lock()
            .expect("SileroVadController download_state poisoned") =
            SileroDownloadState::Downloading {
                fraction: 0.0,
                label: "Downloading Silero VAD (~2 MB)…".into(),
            };
        on_progress(0.0, "Downloading Silero VAD (~2 MB)…");

        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(120))
            .redirect(crate::https_or_loopback_redirect_policy(10))
            .build()?;

        let mut response = client.get(parsed_url).send().await?;
        let status = response.status();
        if !status.is_success() {
            return Err(SileroVadError::HttpStatus {
                status: status.as_u16(),
            });
        }

        let total_bytes = response.content_length().unwrap_or(0);
        if total_bytes > MAX_SILERO_VAD_BYTES {
            return Err(SileroVadError::SizeLimitExceeded {
                max_bytes: MAX_SILERO_VAD_BYTES,
            });
        }
        let mut downloaded: u64 = 0;
        let mut hasher = Sha256Hasher::new();
        let throttle = DownloadProgressThrottle::new();

        use tokio::io::AsyncWriteExt;
        let mut file = tokio::fs::File::create(&part_path).await?;
        while let Some(chunk) = response.chunk().await? {
            downloaded = downloaded.saturating_add(chunk.len() as u64);
            if downloaded > MAX_SILERO_VAD_BYTES {
                drop(file);
                return Err(SileroVadError::SizeLimitExceeded {
                    max_bytes: MAX_SILERO_VAD_BYTES,
                });
            }
            file.write_all(&chunk).await?;
            hasher.update(&chunk);
            let frac = if total_bytes > 0 {
                (downloaded as f64 / total_bytes as f64).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let pct = (frac * 100.0).round() as u32;
            let label = format!("Downloading Silero VAD: {pct}%");
            if throttle.should_emit(frac, &label) {
                *self
                    .download_state
                    .lock()
                    .expect("SileroVadController download_state poisoned") =
                    SileroDownloadState::Downloading {
                        fraction: frac,
                        label: label.clone(),
                    };
                on_progress(frac, &label);
            }
        }
        file.flush().await?;
        drop(file);

        let actual_sha = hasher.finalize_hex();
        if let Some(expected) = expected_sha256 {
            let expected_norm = expected.trim().to_ascii_lowercase();
            if !expected_norm.is_empty() && actual_sha != expected_norm {
                return Err(SileroVadError::ChecksumMismatch {
                    expected: expected_norm,
                    actual: actual_sha,
                });
            }
        }

        crate::replace_file_atomic(&part_path, &dest).await?;
        part_guard.disarm();
        on_progress(1.0, "Silero VAD ready");
        Ok(dest)
    }

    /// Push 16 kHz mono Float32 samples into the fixed circular buffer and return any completed
    /// 4096-sample chunks ready for inference outside any audio-tap lock.
    pub fn enqueue_audio_float_16k(&self, samples: &[f32]) -> Vec<Vec<f32>> {
        if samples.is_empty() || !self.is_ready_for_audio_tap() {
            return Vec::new();
        }
        self.ring
            .lock()
            .expect("SileroVadController ring poisoned")
            .push_and_drain_chunks(samples)
    }

    /// Run neural inference on a single 4096-sample chunk and atomically publish the new [`SileroVadSnapshot`].
    pub fn process_chunk_at(&self, chunk_16k: &[f32], now_secs: f64) -> Option<SileroVadSnapshot> {
        if !self.is_ready_for_audio_tap() {
            return None;
        }
        let backend = self
            .backend
            .lock()
            .expect("SileroVadController backend poisoned")
            .clone()?;
        let prob = backend.score_chunk(chunk_16k).clamp(0.0, 1.0);
        let threshold = f32::from_bits(self.threshold_bits.load(Ordering::Acquire));
        let active = prob >= threshold;
        self.publish_verdict(prob, active, now_secs);
        Some(self.latest_snapshot())
    }

    /// Enqueue 16 kHz mono Float32 samples and immediately process any completed 4096-sample chunks.
    ///
    /// When a backend supports `peek_probability` (native CoreML Silero), frames between aligned
    /// 256 ms chunk boundaries are also probed with a stateless 256 ms window ending at the newest
    /// audio. This confirms speech onset in ~30-60 ms instead of waiting up to a full chunk,
    /// while noise windows stay well below threshold.
    pub fn push_audio_float_16k(&self, samples: &[f32]) -> Option<SileroVadSnapshot> {
        let chunks = self.enqueue_audio_float_16k(samples);
        let mut latest = None;
        let now = unix_now_secs();
        if !samples.is_empty()
            && self.is_ready_for_audio_tap()
            && let Ok(mut recent) = self.recent.lock()
        {
            recent.extend_from_slice(samples);
            if recent.len() > SILERO_CHUNK_SAMPLES {
                let overflow = recent.len() - SILERO_CHUNK_SAMPLES;
                recent.drain(..overflow);
            }
        }
        let had_chunk = !chunks.is_empty();
        for chunk in chunks {
            latest = self.process_chunk_at(&chunk, now);
        }
        if had_chunk || samples.is_empty() || latest.is_some() {
            self.peek_streak.store(0, Ordering::Release);
        }
        if !had_chunk
            && !samples.is_empty()
            && self.is_ready_for_audio_tap()
            && !self.voice_active.load(Ordering::Acquire)
            && latest.is_none()
        {
            let tail = if samples.len() > 320 {
                &samples[samples.len() - 320..]
            } else {
                samples
            };
            let sq: f64 = tail.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
            let rms = (sq / tail.len().max(1) as f64).sqrt() as f32;
            let recent_snapshot = if rms > 0.002 {
                self.recent
                    .lock()
                    .ok()
                    .filter(|r| r.len() >= SILERO_CHUNK_SAMPLES)
                    .map(|r| r.clone())
            } else {
                None
            };
            let probe = recent_snapshot.and_then(|recent| {
                let backend = self.backend.lock().ok().and_then(|guard| guard.clone())?;
                backend.peek_probability(&recent)
            });
            // Require a conservative probability across two consecutive frames so abrupt
            // stationary-noise or tone transients (single-frame spikes) never trip onset.
            let threshold = f32::from_bits(self.threshold_bits.load(Ordering::Acquire)).max(0.50);
            if let Some(prob) = probe.filter(|&p| p >= threshold) {
                let streak = self
                    .peek_streak
                    .fetch_add(1, Ordering::AcqRel)
                    .saturating_add(1);
                if streak >= 2 {
                    self.peek_streak.store(0, Ordering::Release);
                    self.publish_verdict(prob, true, now);
                    latest = Some(self.latest_snapshot());
                }
            } else {
                self.peek_streak.store(0, Ordering::Release);
            }
        }
        latest
    }

    /// Publish a neural verdict directly into the lock-free atomic snapshot.
    pub fn publish_verdict(&self, probability: f32, is_voice_active: bool, now_secs: f64) {
        self.probability_bits
            .store(probability.clamp(0.0, 1.0).to_bits(), Ordering::Release);
        self.voice_active.store(is_voice_active, Ordering::Release);
        self.updated_at_bits
            .store(now_secs.to_bits(), Ordering::Release);
        if is_voice_active {
            self.last_speech_at_bits
                .store(now_secs.to_bits(), Ordering::Release);
        }
    }

    /// Reset LSTM/stream state cleanly (e.g. after TTS mute or recognition session recycle).
    pub fn reset_stream_state(&self) {
        self.voice_active.store(false, Ordering::Release);
        self.probability_bits
            .store(0.0f32.to_bits(), Ordering::Release);
        self.last_speech_at_bits
            .store(0.0f64.to_bits(), Ordering::Release);
        self.ring
            .lock()
            .expect("SileroVadController ring poisoned")
            .reset();
        if let Ok(mut recent) = self.recent.lock() {
            recent.clear();
        }
        self.peek_streak.store(0, Ordering::Release);
        if let Some(backend) = self
            .backend
            .lock()
            .expect("SileroVadController backend poisoned")
            .clone()
        {
            backend.reset_state();
        }
    }

    /// Unload Silero VAD from memory (falls back to RMS VAD until re-warmed).
    pub fn unload(&self) {
        self.ready.store(false, Ordering::Release);
        self.neural_backend.store(false, Ordering::Release);
        self.reset_stream_state();
        *self
            .backend
            .lock()
            .expect("SileroVadController backend poisoned") = None;
    }

    /// Remove cached Silero weights from disk and unload from memory.
    pub fn remove_cached_model(&self) -> std::io::Result<()> {
        self.unload();
        if let Some(path) = Self::find_cached_model_in(self.cache_dir_override.as_deref()) {
            if let Some(bundle_dir) = coreml_bundle_dir_for_cache_path(&path) {
                if bundle_dir.is_dir() {
                    std::fs::remove_dir_all(&bundle_dir)?;
                } else if path.is_file() {
                    std::fs::remove_file(&path)?;
                }
            } else if path.is_file() {
                std::fs::remove_file(&path)?;
            }
        }
        *self
            .loaded_model_path
            .lock()
            .expect("SileroVadController loaded_model_path poisoned") = None;
        *self
            .download_state
            .lock()
            .expect("SileroVadController download_state poisoned") =
            SileroDownloadState::NotDownloaded;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use uuid::Uuid;

    struct FixedProbBackend(AtomicU32);
    impl FixedProbBackend {
        fn new(prob: f32) -> Self {
            Self(AtomicU32::new(prob.to_bits()))
        }
        fn set(&self, prob: f32) {
            self.0.store(prob.to_bits(), Ordering::Relaxed);
        }
    }
    impl SileroVadBackend for FixedProbBackend {
        fn score_chunk(&self, _chunk: &[f32]) -> f32 {
            f32::from_bits(self.0.load(Ordering::Relaxed))
        }
        fn reset_state(&self) {}
    }

    fn temp_cache_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cue-silero-{label}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn vad_thresholds_and_ambient_floor_match_swift_caps() {
        let low = vad_thresholds(0.0);
        assert!((low.onset - 0.0028).abs() < 1e-6);
        assert!((low.hold - 0.0015).abs() < 1e-6);

        // Even huge ambient floor is strictly capped at 0.016 -> onset 0.0336, hold 0.0216
        let capped = vad_thresholds(0.5);
        assert!((capped.onset - 0.016 * 2.1).abs() < 1e-5);
        assert!((capped.hold - 0.016 * 1.35).abs() < 1e-5);

        let next = updated_ambient_floor_rms(0.016, 0.25, false);
        assert!(next <= MAX_AMBIENT_FLOOR_RMS);
    }

    #[test]
    fn normalized_chunk_boosts_quiet_speech_and_ignores_silence() {
        let silence = vec![0.0005f32; 256];
        assert_eq!(normalized_chunk_for_vad(&silence), silence);

        let quiet_speech = vec![0.01f32; 256];
        let norm = normalized_chunk_for_vad(&quiet_speech);
        assert!(norm[0] > 0.05 && norm[0] <= 1.0);
    }

    #[test]
    fn warm_load_is_strictly_cache_only_never_downloads() {
        let dir = temp_cache_dir("empty");
        let ctrl = SileroVadController::with_cache_dir(Some(dir.clone()));
        assert!(!ctrl.is_model_cached_on_disk());
        assert!(!ctrl.warm_load_if_cached());
        assert!(!ctrl.is_ready_for_audio_tap());

        // Write fake cached weights -> warm_load_if_cached succeeds immediately.
        std::fs::write(dir.join(SILERO_ONNX_FILENAME), b"fake-onnx").unwrap();
        assert!(ctrl.is_model_cached_on_disk());
        assert!(ctrl.warm_load_if_cached());
        assert!(ctrl.is_ready_for_audio_tap());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ring_buffer_emits_4096_chunks_and_updates_lock_free_snapshot() {
        let dir = temp_cache_dir("ring");
        let ctrl = SileroVadController::with_cache_dir(Some(dir.clone()));
        let backend = Arc::new(FixedProbBackend::new(0.82));
        ctrl.attach_backend(backend.clone());

        assert!(ctrl.enqueue_audio_float_16k(&vec![0.1; 2048]).is_empty());
        let chunks = ctrl.enqueue_audio_float_16k(&vec![0.1; 2048]);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), SILERO_CHUNK_SAMPLES);

        let snap = ctrl.process_chunk_at(&chunks[0], 100.0).unwrap();
        assert!(snap.is_ready);
        assert!(snap.is_voice_active);
        assert!((snap.probability - 0.82).abs() < 1e-5);
        assert_eq!(snap.updated_at, 100.0);
        assert_eq!(snap.last_speech_at, 100.0);

        backend.set(0.05);
        let snap2 = ctrl.process_chunk_at(&chunks[0], 100.25).unwrap();
        assert!(!snap2.is_voice_active);
        assert_eq!(snap2.last_speech_at, 100.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fused_vad_falls_back_to_hysteresis_rms_and_backdates_silero_drop() {
        let mut vad = CappedHysteresisRmsVad::new(0.002, 0.50);

        // No Silero snapshot -> pure capped hysteresis RMS fallback.
        let quiet = vad.evaluate_rms(0.001, 1.0, None);
        assert!(!quiet.is_speech);
        assert!(!quiet.used_silero);

        let loud = vad.evaluate_rms(0.05, 1.1, None);
        assert!(loud.is_speech);
        assert!(loud.onset_triggered);
        assert!(!loud.used_silero);

        // Fresh Silero snapshot keeps speech active, then drops -> backdates last_speech_at to RMS end.
        let active_snap = SileroVadSnapshot {
            is_ready: true,
            is_voice_active: true,
            probability: 0.85,
            updated_at: 1.3,
            last_speech_at: 1.3,
        };
        let v_active = vad.evaluate_rms(0.001, 1.4, Some(active_snap));
        assert!(v_active.used_silero);
        assert!(v_active.is_speech);

        let drop_snap = SileroVadSnapshot {
            is_ready: true,
            is_voice_active: false,
            probability: 0.04,
            updated_at: 1.45,
            last_speech_at: 1.3,
        };
        let v_drop = vad.evaluate_rms(0.001, 1.5, Some(drop_snap));
        assert!(v_drop.used_silero);
        assert!(!v_drop.is_speech);
        // Backdated from 1.4 toward last_rms_speech_at (1.1), clamped to now - 0.35 = 1.15.
        assert!((v_drop.last_speech_at - 1.15).abs() < 1e-6);

        // Stale Silero snapshot (>0.75s old) -> automatically falls back to RMS VAD.
        let stale = vad.evaluate_rms(0.05, 3.0, Some(drop_snap));
        assert!(!stale.used_silero);
        assert!(stale.is_speech);
    }

    #[tokio::test]
    async fn download_and_load_verifies_sha256_and_reports_progress() {
        let payload = b"silero-vad-test-onnx-weights-payload-0123456789";
        let expected_sha = crate::parakeet::sha256_hex(payload);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let body = payload.to_vec();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 1024];
            let _ = stream.read(&mut req_buf);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(&body);
            let _ = stream.flush();
        });

        let dir = temp_cache_dir("dl");
        let ctrl = SileroVadController::with_cache_dir(Some(dir.clone()));
        let seen_progress = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen_progress);
        let url = format!("http://{addr}/silero_vad.onnx");

        let saved = ctrl
            .download_and_load(Some(&url), Some(&expected_sha), move |frac, label| {
                seen_clone.lock().unwrap().push((frac, label.to_string()));
            })
            .await
            .unwrap();

        server.join().unwrap();
        assert!(saved.is_file());
        assert!(ctrl.is_ready_for_audio_tap());
        assert_eq!(ctrl.download_state(), SileroDownloadState::Ready);
        assert!(!seen_progress.lock().unwrap().is_empty());

        ctrl.remove_cached_model().unwrap();
        assert!(!ctrl.is_model_cached_on_disk());
        assert!(!ctrl.is_ready_for_audio_tap());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn discovers_versioned_fluidaudio_coreml_silero_bundle() {
        let dir = temp_cache_dir("fluidaudio_v6");
        let bundle = dir.join("silero-vad-unified-256ms-v6.2.1.mlmodelc");
        std::fs::create_dir_all(&bundle).unwrap();
        let weights = bundle.join("coremldata.bin");
        std::fs::write(&weights, b"coreml").unwrap();

        let found = SileroVadController::find_cached_model_in(Some(&dir));
        assert_eq!(found, Some(weights));

        let ctrl = SileroVadController::with_cache_dir(Some(dir.clone()));
        assert!(ctrl.is_model_cached_on_disk());
        assert!(ctrl.warm_load_if_cached());
        assert!(ctrl.is_ready_for_audio_tap());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn silero_download_rejects_remote_plaintext_http_url() {
        let dir = temp_cache_dir("http_reject");
        let ctrl = SileroVadController::with_cache_dir(Some(dir.clone()));
        let err = ctrl
            .download_and_load(Some("http://example.com/silero_vad.onnx"), None, |_, _| {})
            .await
            .unwrap_err();
        assert!(matches!(err, SileroVadError::InvalidUrl(_)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct PeekBackend {
        prob_bits: AtomicU32,
    }

    impl PeekBackend {
        fn new(prob: f32) -> Self {
            Self {
                prob_bits: AtomicU32::new(prob.to_bits()),
            }
        }
        fn set(&self, prob: f32) {
            self.prob_bits.store(prob.to_bits(), Ordering::SeqCst);
        }
    }

    impl SileroVadBackend for PeekBackend {
        fn score_chunk(&self, _chunk_16k: &[f32]) -> f32 {
            0.0
        }
        fn reset_state(&self) {}
        fn peek_probability(&self, recent_16k: &[f32]) -> Option<f32> {
            // Only answers once a full 256 ms window of recent audio is available.
            (recent_16k.len() >= SILERO_CHUNK_SAMPLES)
                .then(|| f32::from_bits(self.prob_bits.load(Ordering::SeqCst)))
        }
    }

    #[test]
    fn coreml_silero_bundle_dir_resolves_from_cached_model_file() {
        let dir = Path::new(
            "/Users/x/Library/Application Support/FluidAudio/Models/silero-vad/silero-vad-unified-256ms-v6.2.1.mlmodelc",
        );
        let cache_file = dir.join("coremldata.bin");
        assert_eq!(
            coreml_bundle_dir_for_cache_path(&cache_file),
            Some(dir.to_path_buf())
        );
        assert_eq!(
            coreml_bundle_dir_for_cache_path(Path::new("/tmp/silero_vad.onnx")),
            None
        );
        assert_eq!(
            coreml_bundle_dir_for_cache_path(Path::new("/tmp/silero_vad.mlmodelc/model.mil")),
            None
        );
    }

    #[test]
    fn fast_onset_peek_requires_full_window_and_two_consecutive_frames() {
        let dir = temp_cache_dir("peek");
        let ctrl = SileroVadController::with_cache_dir(Some(dir.clone()));
        let backend = Arc::new(PeekBackend::new(0.0));
        ctrl.attach_backend(backend.clone());
        let frame = vec![0.05f32; 320];
        // Fill 256 ms + one extra 20 ms frame: aligned chunk scores 0.0, so nothing is active.
        for _ in 0..13 {
            let _ = ctrl.push_audio_float_16k(&frame);
        }
        assert!(!ctrl.latest_snapshot().is_voice_active);

        // Single-frame noise spike (high prob for one frame) must not trigger onset.
        backend.set(0.85);
        let _ = ctrl.push_audio_float_16k(&frame);
        assert!(!ctrl.latest_snapshot().is_voice_active);
        backend.set(0.1);
        let _ = ctrl.push_audio_float_16k(&frame);
        assert!(!ctrl.latest_snapshot().is_voice_active);

        // Two consecutive high frames confirm onset between chunk boundaries.
        backend.set(0.9);
        let _ = ctrl.push_audio_float_16k(&frame);
        assert!(!ctrl.latest_snapshot().is_voice_active);
        let snap = ctrl.push_audio_float_16k(&frame);
        assert!(snap.is_some_and(|s| s.is_voice_active));
        assert!(ctrl.latest_snapshot().is_voice_active);

        ctrl.reset_stream_state();
        assert!(!ctrl.latest_snapshot().is_voice_active);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
