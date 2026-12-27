//! PCM audio frame representation, bounded circular pre-roll ring buffer, and capture traits.

use std::collections::VecDeque;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors produced by an [`AudioCaptureSource`].
#[derive(Debug, Error)]
pub enum CaptureError {
    #[error("capture source is not running")]
    NotRunning,

    #[error("invalid capture configuration: {0}")]
    InvalidConfig(String),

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
