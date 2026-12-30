//! PCM audio frame representation, bounded circular pre-roll ring buffer,
//! cross-platform `cpal` microphone capture, and deterministic mock capture.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::{debug, warn};

/// Default target sample rate for speech capture (16 kHz).
pub const DEFAULT_CAPTURE_SAMPLE_RATE: u32 = 16_000;

/// Default audio frame duration in milliseconds (20 ms = 320 samples at 16 kHz).
pub const DEFAULT_FRAME_DURATION_MS: u64 = 20;

/// Callback invoked for each captured 16 kHz mono [`AudioFrame`].
pub type FrameCallback = Arc<dyn Fn(&AudioFrame) + Send + Sync>;

/// Errors produced by an [`AudioCaptureSource`].
#[derive(Debug, Error)]
pub enum CaptureError {
    #[error("capture source is not running")]
    NotRunning,

    #[error("invalid capture configuration: {0}")]
    InvalidConfig(String),

    #[error("microphone permission denied: {0}")]
    PermissionDenied(String),

    #[error("capture backend error: {0}")]
    Backend(String),
}

/// A single captured chunk of interleaved signed 16-bit PCM audio.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioFrame {
    /// Interleaved 16-bit signed linear PCM samples.
    pub samples: Vec<i16>,
    /// Sample rate in Hz (e.g. `16000`).
    pub sample_rate: u32,
    /// Channel count (`1` = mono, `2` = stereo).
    pub channels: u16,
    /// Capture timestamp in milliseconds since stream start.
    pub timestamp_ms: u64,
}

impl AudioFrame {
    /// Construct a new [`AudioFrame`].
    pub fn new(samples: Vec<i16>, sample_rate: u32, channels: u16, timestamp_ms: u64) -> Self {
        Self {
            samples,
            sample_rate,
            channels,
            timestamp_ms,
        }
    }

    /// Construct an [`AudioFrame`] from normalized `f32` PCM samples (`-1.0..=1.0`).
    pub fn from_f32(samples: &[f32], sample_rate: u32, channels: u16, timestamp_ms: u64) -> Self {
        Self {
            samples: samples.iter().copied().map(f32_to_pcm16).collect(),
            sample_rate,
            channels,
            timestamp_ms,
        }
    }

    /// Convert stored `i16` samples into normalized `f32` samples (`-1.0..=1.0`).
    pub fn as_f32_samples(&self) -> Vec<f32> {
        self.samples.iter().copied().map(i16_to_f32).collect()
    }

    /// Create a silent mono frame of the specified duration in milliseconds.
    pub fn silence(sample_rate: u32, duration_ms: u64, timestamp_ms: u64) -> Self {
        let count = ((u64::from(sample_rate) * duration_ms) / 1000) as usize;
        Self {
            samples: vec![0; count],
            sample_rate,
            channels: 1,
            timestamp_ms,
        }
    }

    /// Create a synthetic mono sine-wave frame (useful for deterministic VAD/STT tests).
    pub fn sine_wave(
        sample_rate: u32,
        duration_ms: u64,
        frequency_hz: f32,
        amplitude: f32,
        timestamp_ms: u64,
    ) -> Self {
        let count = ((u64::from(sample_rate) * duration_ms) / 1000) as usize;
        let amp = amplitude.clamp(0.0, 1.0) * (i16::MAX as f32);
        let sr = sample_rate as f32;
        let samples = (0..count)
            .map(|i| {
                let t = (i as f32) / sr;
                (amp * (2.0 * std::f32::consts::PI * frequency_hz * t).sin()).round() as i16
            })
            .collect();
        Self {
            samples,
            sample_rate,
            channels: 1,
            timestamp_ms,
        }
    }

    /// Downmix interleaved samples to mono (returns a direct clone if already mono).
    pub fn mono_samples(&self) -> Vec<i16> {
        if self.channels <= 1 {
            return self.samples.clone();
        }
        let ch = self.channels as usize;
        self.samples
            .chunks_exact(ch)
            .map(|frame| {
                let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
                (sum / (ch as i32)) as i16
            })
            .collect()
    }

    /// Duration of this frame in milliseconds.
    pub fn duration_ms(&self) -> u64 {
        if self.sample_rate == 0 || self.channels == 0 {
            return 0;
        }
        let frames = self.samples.len() as u64 / u64::from(self.channels);
        (frames * 1000) / u64::from(self.sample_rate)
    }

    /// Normalized Root Mean Square (RMS) energy in `0.0..=1.0`.
    pub fn rms(&self) -> f32 {
        pcm_rms(&self.mono_samples())
    }

    /// Zero-crossing rate in `0.0..=1.0`.
    pub fn zero_crossing_rate(&self) -> f32 {
        pcm_zero_crossing_rate(&self.mono_samples())
    }
}

/// Convert a normalized `f32` PCM sample (`-1.0..=1.0`) to signed 16-bit PCM.
#[inline]
pub fn f32_to_pcm16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * (i16::MAX as f32)).round() as i16
}

/// Convert a signed 16-bit PCM sample to normalized `f32` (`-1.0..=1.0`).
#[inline]
pub fn i16_to_f32(sample: i16) -> f32 {
    (f32::from(sample) / 32_768.0).clamp(-1.0, 1.0)
}

/// Convert an unsigned 16-bit PCM sample (`0..=65535`, midpoint `32768`) to normalized `f32`.
#[inline]
pub fn u16_to_f32(sample: u16) -> f32 {
    ((f32::from(sample) - 32_768.0) / 32_768.0).clamp(-1.0, 1.0)
}

/// Downmix interleaved multi-channel `f32` samples to mono by averaging channels per frame.
pub fn downmix_to_mono_f32(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let inv_channels = 1.0 / (channels as f32);
    interleaved
        .chunks_exact(channels)
        .map(|frame| frame.iter().copied().sum::<f32>() * inv_channels)
        .collect()
}

/// Stateful linear audio resampler for streaming mono `f32` PCM buffers.
#[derive(Debug, Clone)]
pub struct LinearResampler {
    in_rate: u32,
    out_rate: u32,
    phase: f64,
    prev_sample: Option<f32>,
}

impl LinearResampler {
    /// Create a new linear resampler converting from `in_rate` Hz to `out_rate` Hz.
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        Self {
            in_rate: in_rate.max(1),
            out_rate: out_rate.max(1),
            phase: 0.0,
            prev_sample: None,
        }
    }

    /// Input sample rate in Hz.
    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }

    /// Output sample rate in Hz.
    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    /// Reset internal interpolation state.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.prev_sample = None;
    }

    /// Resample a mono `f32` slice while preserving continuity across consecutive calls.
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.in_rate == self.out_rate {
            self.prev_sample = input.last().copied();
            return input.to_vec();
        }

        let step = f64::from(self.in_rate) / f64::from(self.out_rate);
        let estimated = ((input.len() as f64) / step).ceil() as usize + 2;
        let mut out = Vec::with_capacity(estimated);
        let max_pos = (input.len() - 1) as f64;

        while self.phase <= max_pos {
            let sample = if self.phase < 0.0 {
                let s0 = self.prev_sample.unwrap_or(input[0]);
                let s1 = input[0];
                let frac = (self.phase + 1.0) as f32;
                s0 + (s1 - s0) * frac
            } else {
                let idx = self.phase.floor() as usize;
                let frac = (self.phase - (idx as f64)) as f32;
                let s0 = input[idx];
                let s1 = if idx + 1 < input.len() {
                    input[idx + 1]
                } else {
                    s0
                };
                s0 + (s1 - s0) * frac
            };
            out.push(sample);
            self.phase += step;
        }

        self.phase -= input.len() as f64;
        self.prev_sample = input.last().copied();
        out
    }
}

/// Stateless convenience helper to linearly resample a mono `f32` buffer from `in_rate` to `out_rate`.
pub fn resample_linear_f32(input: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
    let mut resampler = LinearResampler::new(in_rate, out_rate);
    resampler.process(input)
}

/// Compute normalized RMS energy (`0.0..=1.0`) for mono 16-bit PCM samples.
pub fn pcm_rms(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let norm = f64::from(s) / f64::from(i16::MAX);
            norm * norm
        })
        .sum();
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

/// Compute the zero-crossing rate (`0.0..=1.0`) for mono 16-bit PCM samples.
pub fn pcm_zero_crossing_rate(samples: &[i16]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let crossings = samples
        .windows(2)
        .filter(|w| (w[0] >= 0 && w[1] < 0) || (w[0] < 0 && w[1] >= 0))
        .count();
    (crossings as f32) / ((samples.len() - 1) as f32)
}

#[derive(Debug)]
struct RingInner {
    buf: Vec<i16>,
    capacity: usize,
    write_pos: usize,
    len: usize,
}

impl RingInner {
    fn new(capacity: usize) -> Self {
        Self {
            buf: vec![0; capacity],
            capacity,
            write_pos: 0,
            len: 0,
        }
    }

    fn push(&mut self, samples: &[i16]) {
        if self.capacity == 0 || samples.is_empty() {
            return;
        }
        let slice = if samples.len() >= self.capacity {
            &samples[samples.len() - self.capacity..]
        } else {
            samples
        };
        for &s in slice {
            self.buf[self.write_pos] = s;
            self.write_pos = (self.write_pos + 1) % self.capacity;
            if self.len < self.capacity {
                self.len += 1;
            }
        }
    }

    fn snapshot(&self) -> Vec<i16> {
        if self.len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.len);
        let start = if self.len < self.capacity {
            0
        } else {
            self.write_pos
        };
        for i in 0..self.len {
            out.push(self.buf[(start + i) % self.capacity]);
        }
        out
    }

    fn clear(&mut self) {
        self.write_pos = 0;
        self.len = 0;
    }
}

/// Thread-safe bounded circular buffer for PCM pre-roll audio.
///
/// Retains at most `capacity` samples; newer samples overwrite the oldest ones once full.
#[derive(Debug)]
pub struct PcmRingBuffer {
    inner: Mutex<RingInner>,
}

impl PcmRingBuffer {
    /// Create a ring buffer holding up to `capacity_samples` PCM samples.
    pub fn new(capacity_samples: usize) -> Self {
        Self {
            inner: Mutex::new(RingInner::new(capacity_samples)),
        }
    }

    /// Create a ring buffer sized for `duration_ms` at the given `sample_rate` and `channels`.
    pub fn for_duration_ms(sample_rate: u32, channels: u16, duration_ms: u32) -> Self {
        let capacity = ((u64::from(sample_rate) * u64::from(channels) * u64::from(duration_ms))
            / 1000) as usize;
        Self::new(capacity)
    }

    /// Append samples into the ring buffer, overwriting the oldest samples when full.
    pub fn push(&self, samples: &[i16]) {
        let mut guard = self.inner.lock().expect("PcmRingBuffer mutex poisoned");
        guard.push(samples);
    }

    /// Return a chronological copy of all buffered samples without clearing the buffer.
    pub fn snapshot(&self) -> Vec<i16> {
        let guard = self.inner.lock().expect("PcmRingBuffer mutex poisoned");
        guard.snapshot()
    }

    /// Return all buffered samples in chronological order and clear the buffer.
    pub fn drain(&self) -> Vec<i16> {
        let mut guard = self.inner.lock().expect("PcmRingBuffer mutex poisoned");
        let data = guard.snapshot();
        guard.clear();
        data
    }

    /// Discard all buffered samples.
    pub fn clear(&self) {
        let mut guard = self.inner.lock().expect("PcmRingBuffer mutex poisoned");
        guard.clear();
    }

    /// Number of samples currently stored in the buffer.
    pub fn len(&self) -> usize {
        self.inner.lock().expect("PcmRingBuffer mutex poisoned").len
    }

    /// Returns `true` if no samples are buffered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Maximum sample capacity of the ring buffer.
    pub fn capacity(&self) -> usize {
        self.inner
            .lock()
            .expect("PcmRingBuffer mutex poisoned")
            .capacity
    }
}

/// Trait implemented by microphone and mock PCM audio capture sources.
pub trait AudioCaptureSource: Send {
    /// Configured sample rate in Hz.
    fn sample_rate(&self) -> u32;

    /// Configured channel count.
    fn channels(&self) -> u16;

    /// Start capturing audio frames.
    fn start(&mut self) -> Result<(), CaptureError>;

    /// Stop capturing audio frames.
    fn stop(&mut self) -> Result<(), CaptureError>;

    /// Returns `true` if the capture stream is active.
    fn is_running(&self) -> bool;

    /// Pull the next available [`AudioFrame`], or `Ok(None)` when no more frames are queued.
    fn next_frame(&mut self) -> Result<Option<AudioFrame>, CaptureError>;
}

/// Configuration for [`CpalAudioCapture`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpalCaptureConfig {
    /// Target mono output sample rate in Hz (default: `16_000`).
    pub target_sample_rate: u32,
    /// Duration of each emitted [`AudioFrame`] in milliseconds (default: `20`).
    pub frame_duration_ms: u64,
    /// Capacity of the internal [`PcmRingBuffer`] in milliseconds (default: `2_000`).
    pub ring_buffer_ms: u32,
    /// Maximum number of frames queued for [`AudioCaptureSource::next_frame`] before dropping oldest.
    pub max_queued_frames: usize,
}

impl Default for CpalCaptureConfig {
    fn default() -> Self {
        Self {
            target_sample_rate: DEFAULT_CAPTURE_SAMPLE_RATE,
            frame_duration_ms: DEFAULT_FRAME_DURATION_MS,
            ring_buffer_ms: 2_000,
            max_queued_frames: 256,
        }
    }
}

/// Internal streaming adapter converting arbitrary device callbacks (`f32`/`i16`/`u16`,
/// multi-channel, arbitrary sample rate) into fixed-size mono 16 kHz [`AudioFrame`]s.
struct StreamProcessor {
    device_channels: usize,
    resampler: LinearResampler,
    target_sample_rate: u32,
    frame_samples: usize,
    frame_duration_ms: u64,
    max_queued_frames: usize,
    pending_f32: Vec<f32>,
    timestamp_ms: u64,
    ring_buffer: Arc<PcmRingBuffer>,
    frame_queue: Arc<Mutex<VecDeque<AudioFrame>>>,
    frame_callback: Option<FrameCallback>,
}

/// Convert any cpal-supported sample slice into normalized `f32` samples.
fn convert_samples_to_f32<T>(samples: &[T]) -> Vec<f32>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    samples.iter().map(|&s| f32::from_sample(s)).collect()
}

/// Collect ordered candidate input stream configurations for `device`:
/// 1. `device.default_input_config()` first (matches the active OS sample rate, e.g. 96 kHz
///    MacBook Pro mic or 48 kHz AirPods/virtual audio devices, with resampling handled in
///    [`StreamProcessor`]).
/// 2. Additional configs from `device.supported_input_configs()` sorted by sample format
///    preference (`F32`, `I16`, then others), channel count (mono/stereo first), and sample rate
///    closest to `target_sample_rate` (or common rates 48 kHz / 44.1 kHz).
fn collect_candidate_input_configs(
    device: &cpal::Device,
    target_sample_rate: u32,
) -> Vec<cpal::SupportedStreamConfig> {
    let mut candidates = Vec::new();
    let mut seen = Vec::<(u16, u32, SampleFormat)>::new();

    if let Ok(default_cfg) = device.default_input_config() {
        seen.push((
            default_cfg.channels(),
            default_cfg.sample_rate().0,
            default_cfg.sample_format(),
        ));
        candidates.push(default_cfg);
    }

    if let Ok(ranges) = device.supported_input_configs() {
        let preferred_rates = [target_sample_rate, 48_000, 44_100, 96_000, 32_000, 24_000];
        let mut extras: Vec<cpal::SupportedStreamConfig> = Vec::new();
        for range in ranges {
            let min_sr = range.min_sample_rate().0;
            let max_sr = range.max_sample_rate().0;
            let chosen_rate = preferred_rates
                .iter()
                .copied()
                .find(|&r| r >= min_sr && r <= max_sr)
                .unwrap_or(max_sr);
            let cfg = range.with_sample_rate(cpal::SampleRate(chosen_rate));
            let key = (cfg.channels(), cfg.sample_rate().0, cfg.sample_format());
            if !seen.contains(&key) {
                seen.push(key);
                extras.push(cfg);
            }
        }
        extras.sort_by_key(|cfg| {
            let fmt_rank = match cfg.sample_format() {
                SampleFormat::F32 => 0u8,
                SampleFormat::I16 => 1,
                SampleFormat::I32 => 2,
                SampleFormat::U16 => 3,
                _ => 4,
            };
            let ch_rank = match cfg.channels() {
                1 => 0u8,
                2 => 1,
                _ => 2,
            };
            let rate_dist = cfg.sample_rate().0.abs_diff(target_sample_rate);
            (fmt_rank, ch_rank, rate_dist)
        });
        candidates.extend(extras);
    }

    candidates
}

/// Build a typed cpal input stream whose callback forwards converted `f32` samples
/// into the shared [`StreamProcessor`].
fn build_input_stream<T>(
    device: &cpal::Device,
    stream_config: &cpal::StreamConfig,
    processor: Arc<Mutex<StreamProcessor>>,
) -> Result<cpal::Stream, cpal::BuildStreamError>
where
    T: SizedSample + Send + 'static,
    f32: FromSample<T>,
{
    device.build_input_stream(
        stream_config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            if let Ok(mut guard) = processor.lock() {
                let converted = convert_samples_to_f32(data);
                guard.ingest_f32(&converted);
            }
        },
        |err: cpal::StreamError| {
            warn!("cpal input stream error: {err}");
        },
        None,
    )
}

impl StreamProcessor {
    fn new(
        device_sample_rate: u32,
        device_channels: u16,
        config: &CpalCaptureConfig,
        ring_buffer: Arc<PcmRingBuffer>,
        frame_queue: Arc<Mutex<VecDeque<AudioFrame>>>,
        frame_callback: Option<FrameCallback>,
    ) -> Self {
        let frame_samples = ((u64::from(config.target_sample_rate) * config.frame_duration_ms)
            / 1000)
            .max(1) as usize;
        Self {
            device_channels: usize::from(device_channels.max(1)),
            resampler: LinearResampler::new(device_sample_rate, config.target_sample_rate),
            target_sample_rate: config.target_sample_rate,
            frame_samples,
            frame_duration_ms: config.frame_duration_ms,
            max_queued_frames: config.max_queued_frames.max(1),
            pending_f32: Vec::with_capacity(frame_samples * 2),
            timestamp_ms: 0,
            ring_buffer,
            frame_queue,
            frame_callback,
        }
    }

    fn ingest_f32(&mut self, interleaved: &[f32]) {
        let mono = downmix_to_mono_f32(interleaved, self.device_channels);
        let resampled = self.resampler.process(&mono);
        self.pending_f32.extend_from_slice(&resampled);

        while self.pending_f32.len() >= self.frame_samples {
            let chunk: Vec<f32> = self.pending_f32.drain(..self.frame_samples).collect();
            let frame = AudioFrame::from_f32(&chunk, self.target_sample_rate, 1, self.timestamp_ms);
            self.timestamp_ms = self.timestamp_ms.saturating_add(self.frame_duration_ms);
            self.emit_frame(frame);
        }
    }

    #[cfg(test)]
    fn ingest_i16(&mut self, interleaved: &[i16]) {
        let f32_buf: Vec<f32> = interleaved.iter().copied().map(i16_to_f32).collect();
        self.ingest_f32(&f32_buf);
    }

    #[cfg(test)]
    fn ingest_u16(&mut self, interleaved: &[u16]) {
        let f32_buf: Vec<f32> = interleaved.iter().copied().map(u16_to_f32).collect();
        self.ingest_f32(&f32_buf);
    }

    /// Flush any buffered sub-frame audio as a final zero-padded frame so the tail of a
    /// recording is not silently dropped when capture stops.
    fn flush_pending(&mut self) {
        if self.pending_f32.is_empty() {
            return;
        }
        let mut chunk = std::mem::take(&mut self.pending_f32);
        if chunk.len() < self.frame_samples {
            chunk.resize(self.frame_samples, 0.0);
        } else if chunk.len() > self.frame_samples {
            chunk.truncate(self.frame_samples);
        }
        let frame = AudioFrame::from_f32(&chunk, self.target_sample_rate, 1, self.timestamp_ms);
        self.timestamp_ms = self.timestamp_ms.saturating_add(self.frame_duration_ms);
        self.emit_frame(frame);
    }

    fn emit_frame(&mut self, frame: AudioFrame) {
        self.ring_buffer.push(&frame.samples);

        if let Some(ref cb) = self.frame_callback {
            cb(&frame);
        }

        let mut queue = self
            .frame_queue
            .lock()
            .expect("CpalAudioCapture queue mutex poisoned");
        if queue.len() >= self.max_queued_frames {
            queue.pop_front();
        }
        queue.push_back(frame);
    }
}

/// Cross-platform live microphone capture powered by `cpal`.
///
/// Opens the default OS input device on a dedicated audio thread (keeping [`CpalAudioCapture`]
/// safely `Send` across macOS, Windows, and Linux), converts `i16`/`u16`/`f32` multi-channel
/// device streams into 16 kHz mono PCM frames, and feeds both a [`PcmRingBuffer`] and an
/// optional live frame callback.
pub struct CpalAudioCapture {
    config: CpalCaptureConfig,
    ring_buffer: Arc<PcmRingBuffer>,
    frame_queue: Arc<Mutex<VecDeque<AudioFrame>>>,
    frame_callback: Option<FrameCallback>,
    running: Arc<AtomicBool>,
    processor: Option<Arc<Mutex<StreamProcessor>>>,
    stop_tx: Option<mpsc::Sender<()>>,
    worker_thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for CpalAudioCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpalAudioCapture")
            .field("config", &self.config)
            .field("running", &self.running.load(Ordering::Relaxed))
            .field("has_callback", &self.frame_callback.is_some())
            .finish()
    }
}

impl Default for CpalAudioCapture {
    fn default() -> Self {
        Self::new()
    }
}

impl CpalAudioCapture {
    /// Create a live microphone capture source configured for 16 kHz mono 20 ms frames.
    pub fn new() -> Self {
        Self::with_config(CpalCaptureConfig::default())
    }

    /// Create a live microphone capture source with custom capture parameters.
    pub fn with_config(config: CpalCaptureConfig) -> Self {
        let ring_buffer = Arc::new(PcmRingBuffer::for_duration_ms(
            config.target_sample_rate.max(1),
            1,
            config.ring_buffer_ms,
        ));
        Self {
            config,
            ring_buffer,
            frame_queue: Arc::new(Mutex::new(VecDeque::new())),
            frame_callback: None,
            running: Arc::new(AtomicBool::new(false)),
            processor: None,
            stop_tx: None,
            worker_thread: None,
        }
    }

    /// Register a callback invoked whenever a new 16 kHz mono [`AudioFrame`] is captured.
    pub fn with_frame_callback<F>(mut self, callback: F) -> Self
    where
        F: Fn(&AudioFrame) + Send + Sync + 'static,
    {
        self.frame_callback = Some(Arc::new(callback));
        self
    }

    /// Access the shared [`PcmRingBuffer`] continuously fed by the capture stream.
    pub fn ring_buffer(&self) -> Arc<PcmRingBuffer> {
        Arc::clone(&self.ring_buffer)
    }

    /// Borrow the active capture configuration.
    pub fn config(&self) -> &CpalCaptureConfig {
        &self.config
    }
}

impl AudioCaptureSource for CpalAudioCapture {
    fn sample_rate(&self) -> u32 {
        self.config.target_sample_rate
    }

    fn channels(&self) -> u16 {
        1
    }

    fn start(&mut self) -> Result<(), CaptureError> {
        if self.running.load(Ordering::SeqCst) {
            return Ok(());
        }
        if self.config.target_sample_rate == 0 || self.config.frame_duration_ms == 0 {
            return Err(CaptureError::InvalidConfig(
                "target_sample_rate and frame_duration_ms must be non-zero".into(),
            ));
        }

        if crate::native_stt::current_mic_permission_status().is_denied() {
            return Err(CaptureError::PermissionDenied(
                "Enable Aere Cue in System Settings > Privacy & Security > Microphone.".into(),
            ));
        }

        let config = self.config.clone();
        let ring_buffer = Arc::clone(&self.ring_buffer);
        let frame_queue = Arc::clone(&self.frame_queue);
        let frame_callback = self.frame_callback.clone();
        let running_flag = Arc::clone(&self.running);
        self.ring_buffer.clear();
        self.frame_queue
            .lock()
            .expect("CpalAudioCapture queue mutex poisoned")
            .clear();

        let (ready_tx, ready_rx) =
            mpsc::channel::<Result<Arc<Mutex<StreamProcessor>>, CaptureError>>();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();

        let handle = thread::Builder::new()
            .name("cue-cpal-capture".into())
            .spawn(move || {
                let host = cpal::default_host();
                let device = host.default_input_device().or_else(|| {
                    host.input_devices()
                        .ok()
                        .and_then(|mut devs| devs.find(|d| d.default_input_config().is_ok()))
                });
                let Some(device) = device else {
                    let _ = ready_tx.send(Err(CaptureError::Backend(
                        "no default OS audio input device available".into(),
                    )));
                    return;
                };

                let candidate_configs = collect_candidate_input_configs(&device, config.target_sample_rate);
                if candidate_configs.is_empty() {
                    let _ = ready_tx.send(Err(CaptureError::Backend(
                        "no supported audio input configuration found on microphone".into(),
                    )));
                    return;
                }

                let mut last_err: Option<String> = None;
                let mut opened: Option<(cpal::Stream, Arc<Mutex<StreamProcessor>>)> = None;

                for supported_config in candidate_configs {
                    let device_rate = supported_config.sample_rate().0;
                    let device_channels = supported_config.channels();
                    let sample_format = supported_config.sample_format();
                    let stream_config: cpal::StreamConfig = supported_config.into();

                    debug!(
                        device_rate,
                        device_channels,
                        ?sample_format,
                        target_rate = config.target_sample_rate,
                        "opening cpal input stream"
                    );

                    let processor = Arc::new(Mutex::new(StreamProcessor::new(
                        device_rate,
                        device_channels,
                        &config,
                        Arc::clone(&ring_buffer),
                        Arc::clone(&frame_queue),
                        frame_callback.clone(),
                    )));

                    let stream_result = match sample_format {
                        SampleFormat::F32 => {
                            build_input_stream::<f32>(&device, &stream_config, Arc::clone(&processor))
                        }
                        SampleFormat::F64 => {
                            build_input_stream::<f64>(&device, &stream_config, Arc::clone(&processor))
                        }
                        SampleFormat::I8 => {
                            build_input_stream::<i8>(&device, &stream_config, Arc::clone(&processor))
                        }
                        SampleFormat::I16 => {
                            build_input_stream::<i16>(&device, &stream_config, Arc::clone(&processor))
                        }
                        SampleFormat::I32 => {
                            build_input_stream::<i32>(&device, &stream_config, Arc::clone(&processor))
                        }
                        SampleFormat::I64 => {
                            build_input_stream::<i64>(&device, &stream_config, Arc::clone(&processor))
                        }
                        SampleFormat::U8 => {
                            build_input_stream::<u8>(&device, &stream_config, Arc::clone(&processor))
                        }
                        SampleFormat::U16 => {
                            build_input_stream::<u16>(&device, &stream_config, Arc::clone(&processor))
                        }
                        SampleFormat::U32 => {
                            build_input_stream::<u32>(&device, &stream_config, Arc::clone(&processor))
                        }
                        SampleFormat::U64 => {
                            build_input_stream::<u64>(&device, &stream_config, Arc::clone(&processor))
                        }
                        other => {
                            last_err = Some(format!(
                                "unsupported cpal input sample format: {other:?}"
                            ));
                            continue;
                        }
                    };

                    match stream_result {
                        Ok(stream) => match stream.play() {
                            Ok(()) => {
                                opened = Some((stream, processor));
                                break;
                            }
                            Err(err) => {
                                warn!(
                                    device_rate,
                                    device_channels,
                                    ?sample_format,
                                    error = %err,
                                    "failed to start cpal input stream with candidate config; trying next"
                                );
                                last_err = Some(format!("failed to start cpal input stream: {err}"));
                            }
                        },
                        Err(err) => {
                            warn!(
                                device_rate,
                                device_channels,
                                ?sample_format,
                                error = %err,
                                "failed to build cpal input stream with candidate config; trying next"
                            );
                            last_err = Some(format!("failed to build cpal input stream: {err}"));
                        }
                    }
                }

                let Some((stream, processor)) = opened else {
                    let _ = ready_tx.send(Err(CaptureError::Backend(last_err.unwrap_or_else(
                        || "failed to open cpal input stream".into(),
                    ))));
                    return;
                };

                running_flag.store(true, Ordering::SeqCst);
                if ready_tx.send(Ok(Arc::clone(&processor))).is_err() {
                    drop(stream);
                    running_flag.store(false, Ordering::SeqCst);
                    return;
                }

                // Keep stream alive until `stop()` signals shutdown.
                let _ = stop_rx.recv();
                drop(stream);
                running_flag.store(false, Ordering::SeqCst);
            })
            .map_err(|e| {
                CaptureError::Backend(format!("failed to spawn cpal capture thread: {e}"))
            })?;

        match ready_rx.recv() {
            Ok(Ok(processor)) => {
                self.processor = Some(processor);
                self.stop_tx = Some(stop_tx);
                self.worker_thread = Some(handle);
                Ok(())
            }
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(CaptureError::Backend(
                    "cpal capture thread terminated unexpectedly during startup".into(),
                ))
            }
        }
    }

    fn stop(&mut self) -> Result<(), CaptureError> {
        self.running.store(false, Ordering::SeqCst);
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }
        // The audio callback is no longer running; flush any partial frame so the tail of
        // the final utterance remains available to `next_frame()`.
        if let Some(processor) = self.processor.take()
            && let Ok(mut guard) = processor.lock()
        {
            guard.flush_pending();
        }
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    fn next_frame(&mut self) -> Result<Option<AudioFrame>, CaptureError> {
        let mut queue = self
            .frame_queue
            .lock()
            .expect("CpalAudioCapture queue mutex poisoned");
        if let Some(frame) = queue.pop_front() {
            return Ok(Some(frame));
        }
        if !self.is_running() {
            return Err(CaptureError::NotRunning);
        }
        Ok(None)
    }
}

impl Drop for CpalAudioCapture {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

/// Deterministic in-memory [`AudioCaptureSource`] for unit and integration tests.
#[derive(Debug, Clone)]
pub struct MockAudioCapture {
    sample_rate: u32,
    channels: u16,
    running: bool,
    frames: VecDeque<AudioFrame>,
}

impl MockAudioCapture {
    /// Create an empty mock capture source.
    pub fn new(sample_rate: u32, channels: u16) -> Self {
        Self {
            sample_rate,
            channels,
            running: false,
            frames: VecDeque::new(),
        }
    }

    /// Create a mock capture source pre-loaded with deterministic frames.
    pub fn from_frames(sample_rate: u32, channels: u16, frames: Vec<AudioFrame>) -> Self {
        Self {
            sample_rate,
            channels,
            running: false,
            frames: frames.into(),
        }
    }

    /// Enqueue an additional frame to be yielded by [`Self::next_frame`].
    pub fn push_frame(&mut self, frame: AudioFrame) {
        self.frames.push_back(frame);
    }

    /// Number of queued frames remaining.
    pub fn remaining_frames(&self) -> usize {
        self.frames.len()
    }
}

impl AudioCaptureSource for MockAudioCapture {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> u16 {
        self.channels
    }

    fn start(&mut self) -> Result<(), CaptureError> {
        if self.sample_rate == 0 || self.channels == 0 {
            return Err(CaptureError::InvalidConfig(
                "sample_rate and channels must be non-zero".into(),
            ));
        }
        self.running = true;
        Ok(())
    }

    fn stop(&mut self) -> Result<(), CaptureError> {
        self.running = false;
        Ok(())
    }

    fn is_running(&self) -> bool {
        self.running
    }

    fn next_frame(&mut self) -> Result<Option<AudioFrame>, CaptureError> {
        if !self.running {
            return Err(CaptureError::NotRunning);
        }
        Ok(self.frames.pop_front())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    #[test]
    fn ring_buffer_wraps_and_preserves_order() {
        let rb = PcmRingBuffer::new(4);
        assert!(rb.is_empty());
        assert_eq!(rb.capacity(), 4);

        rb.push(&[1, 2, 3]);
        assert_eq!(rb.len(), 3);
        assert_eq!(rb.snapshot(), vec![1, 2, 3]);

        // Pushing 3 more overwrites 1 and 2, leaving [3, 4, 5, 6].
        rb.push(&[4, 5, 6]);
        assert_eq!(rb.len(), 4);
        assert_eq!(rb.snapshot(), vec![3, 4, 5, 6]);

        // Pushing a slice larger than capacity keeps only the tail.
        rb.push(&[10, 11, 12, 13, 14, 15]);
        assert_eq!(rb.drain(), vec![12, 13, 14, 15]);
        assert!(rb.is_empty());
    }

    #[test]
    fn ring_buffer_duration_sizing() {
        let rb = PcmRingBuffer::for_duration_ms(16_000, 1, 300);
        assert_eq!(rb.capacity(), 4_800);
    }

    #[test]
    fn audio_frame_downmix_and_metrics() {
        let stereo = AudioFrame::new(vec![1000, 3000, -2000, -4000], 16_000, 2, 0);
        assert_eq!(stereo.mono_samples(), vec![2000, -3000]);

        let silent = AudioFrame::silence(16_000, 20, 0);
        assert_eq!(silent.duration_ms(), 20);
        assert_eq!(silent.rms(), 0.0);
        assert_eq!(silent.zero_crossing_rate(), 0.0);

        let tone = AudioFrame::sine_wave(16_000, 20, 400.0, 0.5, 20);
        assert_eq!(tone.duration_ms(), 20);
        assert!(tone.rms() > 0.3 && tone.rms() < 0.4);
        assert!(tone.zero_crossing_rate() > 0.02 && tone.zero_crossing_rate() < 0.1);
    }

    #[test]
    fn downmix_to_mono_f32_handles_mono_stereo_and_quad() {
        assert_eq!(downmix_to_mono_f32(&[0.25, -0.5], 1), vec![0.25, -0.5]);

        let stereo = [0.2_f32, 0.6, -0.4, 0.4, 1.0, 0.0];
        let mono = downmix_to_mono_f32(&stereo, 2);
        assert_eq!(mono.len(), 3);
        assert!((mono[0] - 0.4).abs() < 1e-6);
        assert!(mono[1].abs() < 1e-6);
        assert!((mono[2] - 0.5).abs() < 1e-6);

        let quad = [0.4_f32, 0.4, 0.8, 0.0];
        let mono_quad = downmix_to_mono_f32(&quad, 4);
        assert_eq!(mono_quad.len(), 1);
        assert!((mono_quad[0] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn linear_resampler_downsamples_48khz_and_44_1khz_to_16khz() {
        // 48 kHz -> 16 kHz (exact 3:1 ratio): 480 samples (10 ms) -> 160 samples.
        let sine_48k: Vec<f32> = (0..960)
            .map(|i| {
                let t = (i as f32) / 48_000.0;
                (2.0 * std::f32::consts::PI * 400.0 * t).sin() * 0.5
            })
            .collect();
        let down_48 = resample_linear_f32(&sine_48k, 48_000, 16_000);
        assert_eq!(down_48.len(), 320);

        // Verify waveform fidelity at sample index 10 (t = 10/16000 = 30/48000).
        let expected_10 = (2.0 * std::f32::consts::PI * 400.0 * (10.0 / 16_000.0)).sin() * 0.5;
        assert!((down_48[10] - expected_10).abs() < 1e-4);

        // 44.1 kHz -> 16 kHz: 4410 samples (100 ms) -> ~1600 samples.
        let mut resampler = LinearResampler::new(44_100, 16_000);
        let mut total_out = 0usize;
        for chunk_idx in 0..10 {
            let chunk: Vec<f32> = (0..441)
                .map(|i| {
                    let t = ((chunk_idx * 441 + i) as f32) / 44_100.0;
                    (2.0 * std::f32::consts::PI * 300.0 * t).sin() * 0.4
                })
                .collect();
            total_out += resampler.process(&chunk).len();
        }
        assert!(
            (1598..=1602).contains(&total_out),
            "got {total_out} samples"
        );
    }

    #[test]
    fn linear_resampler_upsamples_8khz_to_16khz_and_passthrough() {
        let ramp = vec![0.0_f32, 0.2, 0.4, 0.6, 0.8];
        let passthrough = resample_linear_f32(&ramp, 16_000, 16_000);
        assert_eq!(passthrough, ramp);

        let up = resample_linear_f32(&ramp, 8_000, 16_000);
        // 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8
        assert_eq!(up.len(), 9);
        assert!((up[1] - 0.1).abs() < 1e-6);
        assert!((up[5] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn stream_processor_flushes_partial_final_frame_on_stop() {
        let config = CpalCaptureConfig::default(); // 16kHz, 20ms = 320 samples
        let ring = Arc::new(PcmRingBuffer::for_duration_ms(16_000, 1, 500));
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let mut proc = StreamProcessor::new(
            16_000,
            1,
            &config,
            Arc::clone(&ring),
            Arc::clone(&queue),
            None,
        );

        // Feed 100 samples (6.25 ms): not enough for a full 20 ms frame.
        proc.ingest_f32(&[0.5_f32; 100]);
        assert!(queue.lock().unwrap().is_empty());
        assert_eq!(ring.len(), 0);

        proc.flush_pending();
        let q = queue.lock().unwrap();
        assert_eq!(q.len(), 1);
        let frame = q.front().unwrap();
        assert_eq!(frame.samples.len(), 320);
        assert_eq!(frame.timestamp_ms, 0);
        // First 100 samples preserved, remainder zero-padded.
        assert!((frame.samples[99] - 16_383).abs() <= 2);
        assert!(frame.samples[100..].iter().all(|&s| s == 0));
        drop(q);
        assert_eq!(ring.len(), 320);
        assert_eq!(proc.timestamp_ms, 20);

        // Flushing again with no pending audio must not emit a duplicate frame.
        proc.flush_pending();
        assert_eq!(queue.lock().unwrap().len(), 1);
    }

    #[test]
    fn convert_samples_to_f32_supports_extra_cpal_formats() {
        let f64_samples = convert_samples_to_f32(&[0.5_f64, -0.5]);
        assert_eq!(f64_samples, vec![0.5, -0.5]);

        let i32_samples = convert_samples_to_f32(&[i32::MAX, i32::MIN]);
        assert!(i32_samples[0] > 0.99);
        assert!(i32_samples[1] < -0.99);

        let u32_samples = convert_samples_to_f32(&[u32::MAX, 1 << 30]);
        assert!(u32_samples[0] > 0.99);
        assert!(u32_samples[1] >= -1.0 && u32_samples[1] <= 1.0);
    }

    #[test]
    fn stream_processor_converts_i16_u16_f32_multichannel_and_feeds_ring_and_callback() {
        let config = CpalCaptureConfig::default(); // 16kHz, 20ms (320 samples)
        let ring = Arc::new(PcmRingBuffer::for_duration_ms(16_000, 1, 500));
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let cb_count = Arc::new(AtomicUsize::new(0));
        let cb_clone = Arc::clone(&cb_count);

        let mut proc = StreamProcessor::new(
            48_000,
            2,
            &config,
            Arc::clone(&ring),
            Arc::clone(&queue),
            Some(Arc::new(move |frame: &AudioFrame| {
                assert_eq!(frame.sample_rate, 16_000);
                assert_eq!(frame.channels, 1);
                assert_eq!(frame.samples.len(), 320);
                cb_clone.fetch_add(1, Ordering::SeqCst);
            })),
        );

        // 20ms at 48kHz stereo = 960 stereo frames = 1920 interleaved samples.
        let f32_stereo = vec![0.25_f32; 960 * 2];
        proc.ingest_f32(&f32_stereo);

        let i16_stereo = vec![8_192_i16; 960 * 2];
        proc.ingest_i16(&i16_stereo);

        let u16_stereo = vec![40_960_u16; 960 * 2]; // (40960 - 32768) / 32768 = +0.25
        proc.ingest_u16(&u16_stereo);

        assert_eq!(cb_count.load(Ordering::SeqCst), 3);
        assert_eq!(ring.len(), 960);

        let mut q = queue.lock().unwrap();
        assert_eq!(q.len(), 3);
        let f0 = q.pop_front().unwrap();
        let f1 = q.pop_front().unwrap();
        let f2 = q.pop_front().unwrap();
        assert_eq!(f0.timestamp_ms, 0);
        assert_eq!(f1.timestamp_ms, 20);
        assert_eq!(f2.timestamp_ms, 40);
        // All three formats represented ~0.25 amplitude -> ~8192 in i16.
        assert!((f0.samples[10] - 8192).abs() <= 4);
        assert!((f1.samples[10] - 8192).abs() <= 4);
        assert!((f2.samples[10] - 8192).abs() <= 4);
    }

    #[test]
    fn cpal_capture_not_running_returns_error_on_next_frame() {
        let mut cap = CpalAudioCapture::new();
        assert_eq!(cap.sample_rate(), 16_000);
        assert_eq!(cap.channels(), 1);
        assert!(!cap.is_running());
        assert!(matches!(cap.next_frame(), Err(CaptureError::NotRunning)));
    }

    #[test]
    fn mock_audio_capture_lifecycle() {
        let f1 = AudioFrame::silence(16_000, 20, 0);
        let f2 = AudioFrame::sine_wave(16_000, 20, 440.0, 0.4, 20);
        let mut cap = MockAudioCapture::from_frames(16_000, 1, vec![f1.clone(), f2.clone()]);

        assert!(!cap.is_running());
        assert!(matches!(cap.next_frame(), Err(CaptureError::NotRunning)));

        cap.start().unwrap();
        assert!(cap.is_running());
        assert_eq!(cap.remaining_frames(), 2);
        assert_eq!(cap.next_frame().unwrap(), Some(f1));
        assert_eq!(cap.next_frame().unwrap(), Some(f2));
        assert_eq!(cap.next_frame().unwrap(), None);

        cap.stop().unwrap();
        assert!(!cap.is_running());
    }
}
