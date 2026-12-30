//! Neural Text-to-Speech engine for Aere Cue with 1:1 Swift Cue parity.
//!
//! Ports Swift Cue's neural voice stack cross-platform (macOS, Windows, Linux):
//! - [`CueVoiceChoice`]: Exact 9-voice roster (`Off`, `System`, 4 Kokoro 8M `Paradee*` voices,
//!   and 3 local 24 kHz `Darian*` voices).
//! - [`ReplyVoiceSpeed`]: `Slower`, `Normal`, `Faster` presets with exact neural and system
//!   speech rate scaling.
//! - [`ParadeeVoiceSpeaker`]: Download-once per voice with progress tracking, SHA-256
//!   verification, local cache discovery (reusing existing Paradee/Kokoro/FluidAudio assets),
//!   and idle auto-unload (`let_go` timer) for 0 MB idle RAM.
//! - [`DarianTtsPlayer`]: Sentence-queued 24 kHz mono PCM playback with instant barge-in
//!   cancellation, -18 dB ducking (`speak_softly`), streaming sentence chunking, and seamless
//!   automatic fallback to native OS [`SystemTts`].

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncReadExt;
use tokio::sync::Notify;
use tracing::{debug, warn};

use crate::tts::{SpeechPlatform, SystemTts, TtsError, TtsVoice, build_speech_command};

/// Canonical playback sample rate (24 kHz mono) shared by Paradee and Darian voices.
pub const NEURAL_TTS_SAMPLE_RATE: u32 = 24_000;

/// Initial ~30 ms jitter buffer (720 samples * 2 bytes/sample at 24 kHz Int16 mono).
pub const INITIAL_JITTER_BYTES: usize = 1_440;

/// Upper bound on characters spoken per reply, applied at sentence boundaries.
pub const MAX_SPOKEN_CHARS_PER_REPLY: usize = 600;

/// Maximum PCM bytes accepted from a single Darian utterance (~60 seconds at 24 kHz Int16 mono).
pub const MAX_DARIAN_PCM_BYTES: usize = 2_880_000;

/// Volume multiplier when ducking speech (`speak_softly`): -18 dB relative to normal playback.
pub const SOFTLY_VOLUME: f32 = 0.125;

/// Default master output volume for neural 24 kHz playback.
pub const MASTER_OUTPUT_VOLUME: f32 = 0.92;

/// Default idle duration before [`ParadeeVoiceSpeaker`] unloads loaded model state (0 MB RAM).
pub const DEFAULT_PARADEE_KEPT_LOADED: Duration = Duration::from_secs(30);

/// Default per-sentence watchdog timeout before falling back to [`SystemTts`].
pub const DEFAULT_PARADEE_LONGEST_WAIT: Duration = Duration::from_secs(6);

/// Default watchdog timeout for a Darian helper subprocess.
pub const DEFAULT_DARIAN_TIMEOUT: Duration = Duration::from_secs(8);

/// Audibility threshold used when trimming leading/trailing silence from Paradee output.
const PARADEE_AUDIBLE_THRESHOLD: f32 = 0.004;

// ---------------------------------------------------------------------------
// CueVoiceChoice & ReplyVoiceSpeed (1:1 Swift parity)
// ---------------------------------------------------------------------------

/// Selectable voices for spoken replies: off, native OS system voice (zero download),
/// Paradee Kokoro 8M voices (downloaded once), and local Darian 24 kHz voices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum CueVoiceChoice {
    #[serde(rename = "off")]
    Off,
    #[serde(rename = "system")]
    #[default]
    System,
    #[serde(rename = "paradee-heart")]
    ParadeeHeart,
    #[serde(rename = "paradee-puck")]
    ParadeePuck,
    #[serde(rename = "paradee-isabella")]
    ParadeeIsabella,
    #[serde(rename = "paradee-fable")]
    ParadeeFable,
    #[serde(rename = "pico")]
    DarianPico,
    #[serde(rename = "nano")]
    DarianNano,
    #[serde(rename = "clear")]
    DarianClear,
}

/// Acoustic and asset profile for a Kokoro 8M Paradee voice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParadeeVoiceProfile {
    /// Kokoro voice identifier (e.g. `"af_heart"`).
    pub kokoro_id: &'static str,
    /// True for British English voices (`bf_isabella`, `bm_fable`).
    pub is_british: bool,
    /// Per-voice loudness normalization gain (measured across 10 reference sentences).
    pub gain: f32,
    /// Per-voice baseline speed multiplier targeting ~215 words per minute.
    pub normal_speed: f32,
    /// Lexicon cache filename required on disk.
    pub lexicon_filename: &'static str,
}

impl CueVoiceChoice {
    /// All 9 voice choices in canonical Swift Cue display order.
    pub const ALL: [CueVoiceChoice; 9] = [
        Self::Off,
        Self::System,
        Self::ParadeeHeart,
        Self::ParadeePuck,
        Self::ParadeeIsabella,
        Self::ParadeeFable,
        Self::DarianPico,
        Self::DarianNano,
        Self::DarianClear,
    ];

    /// Stable serialized identifier matching Swift Cue's raw values.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::System => "system",
            Self::ParadeeHeart => "paradee-heart",
            Self::ParadeePuck => "paradee-puck",
            Self::ParadeeIsabella => "paradee-isabella",
            Self::ParadeeFable => "paradee-fable",
            Self::DarianPico => "pico",
            Self::DarianNano => "nano",
            Self::DarianClear => "clear",
        }
    }

    /// Parse from a Swift Cue raw value or short name (case-insensitive).
    pub fn from_id(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Self::Off),
            "system" => Some(Self::System),
            "paradee-heart" | "heart" | "af_heart" => Some(Self::ParadeeHeart),
            "paradee-puck" | "puck" | "am_puck" => Some(Self::ParadeePuck),
            "paradee-isabella" | "isabella" | "bf_isabella" => Some(Self::ParadeeIsabella),
            "paradee-fable" | "fable" | "bm_fable" => Some(Self::ParadeeFable),
            "pico" | "darian-pico" => Some(Self::DarianPico),
            "nano" | "darian-nano" => Some(Self::DarianNano),
            "clear" | "darian-clear" => Some(Self::DarianClear),
            _ => None,
        }
    }

    /// Full UI display name matching Swift Cue.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::System => "System",
            Self::ParadeeHeart => "Heart (American)",
            Self::ParadeePuck => "Puck (American)",
            Self::ParadeeIsabella => "Isabella (British)",
            Self::ParadeeFable => "Fable (British)",
            Self::DarianPico => "Pico",
            Self::DarianNano => "Nano",
            Self::DarianClear => "Clear",
        }
    }

    /// Concise voice label (`"Heart"`, `"Puck"`, `"Isabella"`, `"Fable"`, etc.).
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::System => "System",
            Self::ParadeeHeart => "Heart",
            Self::ParadeePuck => "Puck",
            Self::ParadeeIsabella => "Isabella",
            Self::ParadeeFable => "Fable",
            Self::DarianPico => "Pico",
            Self::DarianNano => "Nano",
            Self::DarianClear => "Clear",
        }
    }

    /// Local Darian helper executable base name, if this is a Darian voice.
    pub const fn helper_binary_name(self) -> Option<&'static str> {
        match self {
            Self::DarianPico => Some("darian-pico"),
            Self::DarianNano => Some("darian-nano"),
            Self::DarianClear => Some("darian-clear"),
            Self::Off
            | Self::System
            | Self::ParadeeHeart
            | Self::ParadeePuck
            | Self::ParadeeIsabella
            | Self::ParadeeFable => None,
        }
    }

    /// Kokoro 8M Paradee acoustic profile, if this is a Paradee voice.
    pub const fn paradee_profile(self) -> Option<ParadeeVoiceProfile> {
        match self {
            Self::ParadeeHeart => Some(ParadeeVoiceProfile {
                kokoro_id: "af_heart",
                is_british: false,
                gain: 1.8,
                normal_speed: 1.06,
                lexicon_filename: "us_lexicon_cache.json",
            }),
            Self::ParadeePuck => Some(ParadeeVoiceProfile {
                kokoro_id: "am_puck",
                is_british: false,
                gain: 1.15,
                normal_speed: 1.0,
                lexicon_filename: "us_lexicon_cache.json",
            }),
            Self::ParadeeIsabella => Some(ParadeeVoiceProfile {
                kokoro_id: "bf_isabella",
                is_british: true,
                gain: 1.1,
                normal_speed: 1.075,
                lexicon_filename: "gb_lexicon_cache.json",
            }),
            Self::ParadeeFable => Some(ParadeeVoiceProfile {
                kokoro_id: "bm_fable",
                is_british: true,
                gain: 1.7,
                normal_speed: 1.25,
                lexicon_filename: "gb_lexicon_cache.json",
            }),
            Self::Off | Self::System | Self::DarianPico | Self::DarianNano | Self::DarianClear => {
                None
            }
        }
    }

    /// Returns `true` if this voice is backed by Paradee (Kokoro 8M).
    pub const fn is_paradee(self) -> bool {
        self.paradee_profile().is_some()
    }

    /// Returns `true` if this voice is backed by a local Darian 24 kHz binary.
    pub const fn is_darian(self) -> bool {
        self.helper_binary_name().is_some()
    }
}

/// How fast Cue speaks its replies (1:1 with Swift `ReplyVoiceSpeed.swift`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ReplyVoiceSpeed {
    Slower,
    #[default]
    Normal,
    Faster,
}

impl ReplyVoiceSpeed {
    /// All speed presets in display order.
    pub const ALL: [ReplyVoiceSpeed; 3] = [Self::Slower, Self::Normal, Self::Faster];

    /// Stable serialized identifier (`"slower"`, `"normal"`, `"faster"`).
    pub const fn id(self) -> &'static str {
        match self {
            Self::Slower => "slower",
            Self::Normal => "normal",
            Self::Faster => "faster",
        }
    }

    /// Human-readable UI label.
    pub const fn title(self) -> &'static str {
        match self {
            Self::Slower => "Slower",
            Self::Normal => "Normal",
            Self::Faster => "Faster",
        }
    }

    /// Multiplier against normal neural speech pace (`0.85`, `1.0`, `1.2`).
    pub const fn factor(self) -> f32 {
        match self {
            Self::Slower => 0.85,
            Self::Normal => 1.0,
            Self::Faster => 1.2,
        }
    }

    /// Multiplier against the default OS system voice rate (`0.92`, `1.0`, `1.08`).
    pub const fn system_rate(self) -> f32 {
        match self {
            Self::Slower => 0.92,
            Self::Normal => 1.0,
            Self::Faster => 1.08,
        }
    }

    /// Integer speech rate percentage for [`TtsVoice::rate_percent`] (`92`, `100`, `108`).
    pub const fn system_rate_percent(self) -> u16 {
        match self {
            Self::Slower => 92,
            Self::Normal => 100,
            Self::Faster => 108,
        }
    }

    /// Effective Paradee synthesis speed for a given voice choice (`normal_speed * factor`).
    pub fn effective_paradee_speed(self, voice: CueVoiceChoice) -> f32 {
        let base = voice
            .paradee_profile()
            .map(|p| p.normal_speed)
            .unwrap_or(1.0);
        base * self.factor()
    }

    /// Build a [`TtsVoice`] configured for native OS system speech at this speed.
    pub fn to_system_tts_voice(self) -> TtsVoice {
        TtsVoice {
            id: "system".to_string(),
            name: "System".to_string(),
            language: "en-US".to_string(),
            rate_percent: self.system_rate_percent(),
        }
    }
}

/// Which synthesis engine will actually speak for a selected [`CueVoiceChoice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyVoiceEngine {
    Silent,
    SystemVoice,
    Paradee(CueVoiceChoice),
    Darian(CueVoiceChoice),
}

/// One sentence of speech as it is synthesized: 24 kHz mono 16-bit LE PCM chunks, then completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplyAudioEvent {
    Chunk(Vec<u8>),
    Finished(bool),
}

// ---------------------------------------------------------------------------
// Pure Helpers (1:1 Swift parity: chunker, sanitizer, DSP, WAV, voice picker)
// ---------------------------------------------------------------------------

/// Splits a streaming reply into speakable sentences so speech starts on the first sentence
/// instead of waiting for the full reply (1:1 with Swift `StreamingSentenceChunker`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamingSentenceChunker {
    emitted_prefix: String,
}

impl StreamingSentenceChunker {
    /// Sentences shorter than this are held and merged into the next one (e.g. `"OK."`).
    pub const MINIMUM_SENTENCE_LENGTH: usize = 8;

    pub fn new() -> Self {
        Self::default()
    }

    /// Raw text already handed out, always a prefix of the reply so far.
    pub fn emitted_prefix(&self) -> &str {
        &self.emitted_prefix
    }

    pub fn reset(&mut self) {
        self.emitted_prefix.clear();
    }

    /// Returns newly completed sentences in `full_text` as the reply streams in.
    /// A sentence is complete once `.`, `!`, or `?` is followed by whitespace (so `"3."` waiting
    /// for `"5"` is never split), or at a newline.
    pub fn feed(&mut self, full_text: &str) -> Vec<String> {
        if !full_text.starts_with(&self.emitted_prefix) {
            return Vec::new();
        }
        let pending = &full_text[self.emitted_prefix.len()..];
        let mut sentences = Vec::new();
        let mut sentence_start = 0usize;
        let mut consumed_end = 0usize;

        let mut iter = pending.char_indices().peekable();
        while let Some((idx, ch)) = iter.next() {
            let next_idx = idx + ch.len_utf8();
            let is_boundary = if ch == '\n' {
                true
            } else if ch == '.' || ch == '!' || ch == '?' {
                iter.peek()
                    .map(|(_, next_ch)| next_ch.is_whitespace())
                    .unwrap_or(false)
            } else {
                false
            };

            if is_boundary {
                let candidate = pending[sentence_start..next_idx].trim();
                if candidate.chars().count() >= Self::MINIMUM_SENTENCE_LENGTH {
                    sentences.push(candidate.to_string());
                    sentence_start = next_idx;
                    consumed_end = next_idx;
                }
            }
        }

        if consumed_end > 0 {
            self.emitted_prefix.push_str(&pending[..consumed_end]);
        }
        sentences
    }

    /// Returns what remains to say once the reply is final.
    pub fn finish(&mut self, final_text: &str) -> Vec<String> {
        let prefix = std::mem::take(&mut self.emitted_prefix);
        if prefix.is_empty() {
            let whole = final_text.trim();
            return if whole.is_empty() {
                Vec::new()
            } else {
                vec![whole.to_string()]
            };
        }
        if !final_text.starts_with(&prefix) {
            return Vec::new();
        }
        let rest = final_text[prefix.len()..].trim();
        if rest.is_empty() {
            Vec::new()
        } else {
            vec![rest.to_string()]
        }
    }

    /// Splits a finished reply into sentences for the speech queue.
    pub fn split_sentences(text: &str) -> Vec<String> {
        let mut chunker = Self::new();
        let mut out = chunker.feed(text);
        out.extend(chunker.finish(text));
        out
    }
}

/// Clean markdown, raw URLs, and HTTP error dumps so spoken output sounds natural and concise
/// (1:1 with Swift `DarianTTSPlayer.sanitizeForSpeech`).
pub fn sanitize_for_speech(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    if trimmed.to_ascii_lowercase().starts_with("api error:") {
        return "API error. Check your settings.".to_string();
    }

    // Strip raw http(s):// URLs without requiring a regex dependency.
    let mut no_urls = String::with_capacity(trimmed.len());
    let mut rest = trimmed;
    while !rest.is_empty() {
        let next_http = rest.find("http://");
        let next_https = rest.find("https://");
        let url_start = match (next_http, next_https) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        if let Some(start) = url_start {
            no_urls.push_str(&rest[..start]);
            let after = &rest[start..];
            if let Some(ws) = after.find(char::is_whitespace) {
                rest = &after[ws..];
            } else {
                rest = "";
            }
        } else {
            no_urls.push_str(rest);
            break;
        }
    }

    let mut s = no_urls;
    for token in ["```", "**", "__", "`", "•", "·"] {
        s = s.replace(token, " ");
    }
    s = s.replace('\n', ". ");
    let mut collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");

    if collapsed.chars().count() > 360 {
        let cut: String = collapsed.chars().take(350).collect();
        if let Some(last_dot) = cut.rfind('.') {
            collapsed = cut[..=last_dot].to_string();
        } else {
            collapsed = format!("{cut}.");
        }
    }

    collapsed.trim().to_string()
}

/// Split a reply into cleaned speakable sentences, respecting [`MAX_SPOKEN_CHARS_PER_REPLY`].
pub fn speakable_sentences(text: &str, already_spoken_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut spoken = already_spoken_chars;
    for raw in StreamingSentenceChunker::split_sentences(text) {
        if spoken >= MAX_SPOKEN_CHARS_PER_REPLY {
            break;
        }
        let cleaned = sanitize_for_speech(&raw);
        if cleaned.is_empty() {
            continue;
        }
        spoken += cleaned.chars().count();
        out.push(cleaned);
    }
    out
}

/// Post-playback mic mute tail in milliseconds (1:1 with Swift `postPlaybackMuteTailMs`).
pub const fn post_playback_mute_tail_ms(
    did_play_audio: bool,
    using_barge_in_aec: bool,
    vqe_active: bool,
    headphones: bool,
) -> u64 {
    if !did_play_audio || using_barge_in_aec || vqe_active || headphones {
        0
    } else {
        360
    }
}

/// Trim leading/trailing silence from Paradee 24 kHz samples and apply loudness normalization
/// (1:1 with Swift `ParadeeVoiceSpeaker.readyToPlay`).
pub fn ready_to_play(samples: &[f32], gain: f32) -> Vec<f32> {
    let Some(first) = samples
        .iter()
        .position(|s| s.abs() > PARADEE_AUDIBLE_THRESHOLD)
    else {
        return Vec::new();
    };
    let Some(last) = samples
        .iter()
        .rposition(|s| s.abs() > PARADEE_AUDIBLE_THRESHOLD)
    else {
        return Vec::new();
    };

    let before = (NEURAL_TTS_SAMPLE_RATE as usize) * 40 / 1_000;
    let after = (NEURAL_TTS_SAMPLE_RATE as usize) * 220 / 1_000;
    let start = first.saturating_sub(before);
    let end = (last + after).min(samples.len() - 1);
    samples[start..=end].iter().map(|s| s * gain).collect()
}

/// Convert 24 kHz float samples in `[-1.0, 1.0]` into 16-bit signed little-endian PCM bytes
/// (1:1 with Swift `ParadeeVoiceSpeaker.sixteenBit`).
pub fn f32_to_pcm16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let value = if sample.is_finite() {
            (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16
        } else {
            0i16
        };
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Convert raw 24 kHz mono signed 16-bit little-endian PCM bytes into normalized `[-1.0, 1.0]` f32
/// samples (1:1 with Swift `DarianTTSPlayer.makeFloatPCMBuffer`).
pub fn pcm16_le_to_f32(pcm: &[u8]) -> Vec<f32> {
    let (chunks, _) = pcm.as_chunks::<2>();
    let mut out = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let s = i16::from_le_bytes(*chunk);
        out.push((f32::from(s) / 32_768.0).clamp(-1.0, 1.0));
    }
    out
}

/// Prepend a standard 44-byte RIFF/WAVE header for 24 kHz mono 16-bit signed little-endian PCM
/// (1:1 with Swift `DarianTTSPlayer.wrapPCM24kMonoInWAV`).
pub fn wrap_pcm_24k_mono_in_wav(pcm: &[u8]) -> Vec<u8> {
    let sample_rate: u32 = NEURAL_TTS_SAMPLE_RATE;
    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let byte_rate: u32 = sample_rate * u32::from(channels) * u32::from(bits_per_sample / 8);
    let block_align: u16 = channels * (bits_per_sample / 8);
    let data_size: u32 = pcm.len().min((u32::MAX - 44) as usize) as u32;
    let riff_size: u32 = data_size + 36;

    let mut out = Vec::with_capacity(44 + data_size as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());
    out.extend_from_slice(&pcm[..data_size as usize]);
    out
}

/// A system voice candidate for natural voice ranking (1:1 with Swift `SystemVoiceSpeaker.VoiceCandidate`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemVoiceCandidate {
    pub identifier: String,
    pub language: String,
    /// `1` = default/compact, `2` = enhanced, `3` = premium.
    pub quality: u8,
}

/// Pick the best installed system voice for `preferred_language` (e.g. `"en-GB"`): exact region
/// first, then same language, highest quality first, excluding novelty voices
/// (1:1 with Swift `SystemVoiceSpeaker.pickVoiceIdentifier`).
pub fn pick_system_voice_identifier(
    candidates: &[SystemVoiceCandidate],
    preferred_language: &str,
) -> Option<String> {
    let wanted = preferred_language.replace('_', "-").to_ascii_lowercase();
    let wanted_lang: String = wanted.chars().take(2).collect();
    if wanted_lang.is_empty() {
        return None;
    }

    let mut pool: Vec<&SystemVoiceCandidate> = candidates
        .iter()
        .filter(|cand| {
            let id = cand.identifier.to_ascii_lowercase();
            id.contains(".compact.")
                || id.contains(".enhanced.")
                || id.contains(".premium.")
                || id.contains("siri")
                || id.contains("personalvoice")
                || id.contains(".super-compact.")
        })
        .filter(|cand| {
            cand.language
                .to_ascii_lowercase()
                .chars()
                .take(2)
                .collect::<String>()
                == wanted_lang
        })
        .collect();

    if pool.is_empty() {
        return None;
    }

    pool.sort_by(|lhs, rhs| {
        let l_exact = lhs.language.to_ascii_lowercase() == wanted;
        let r_exact = rhs.language.to_ascii_lowercase() == wanted;
        r_exact
            .cmp(&l_exact)
            .then_with(|| rhs.quality.cmp(&lhs.quality))
            .then_with(|| lhs.identifier.cmp(&rhs.identifier))
    });

    pool.first().map(|c| c.identifier.clone())
}

// ---------------------------------------------------------------------------
// Pure-Rust SHA-256 (FIPS 180-4) for offline-friendly asset verification
// ---------------------------------------------------------------------------

/// Compute the lowercase hex-encoded SHA-256 digest of `data` (FIPS 180-4).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let (blocks, _) = padded.as_chunks::<64>();
    for block in blocks {
        let mut w = [0u32; 64];
        let (words, _) = block.as_chunks::<4>();
        for (i, word) in words.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}

/// Verify that `data` matches `expected_hex` SHA-256 digest (case-insensitive).
pub fn verify_sha256(data: &[u8], expected_hex: &str) -> bool {
    let actual = sha256_hex(data);
    actual.eq_ignore_ascii_case(expected_hex.trim())
}

// ---------------------------------------------------------------------------
// Cross-Platform Model & Helper Discovery
// ---------------------------------------------------------------------------

/// macOS default Aere Cue neural voice cache directory.
pub fn voices_dir_for_macos(home: &Path) -> PathBuf {
    home.join("Library")
        .join("Application Support")
        .join("Aere Cue")
        .join("voices")
}

/// macOS FluidAudio Paradee/Kokoro cache directory (reused when already downloaded by Swift Cue).
pub fn fluiddaudio_models_dir_for_macos(home: &Path) -> PathBuf {
    home.join("Library")
        .join("Application Support")
        .join("FluidAudio")
        .join("Models")
}

/// Windows default Aere Cue neural voice cache directory.
pub fn voices_dir_for_windows(appdata: &Path) -> PathBuf {
    appdata.join("Aere Cue").join("voices")
}

/// Linux default Aere Cue neural voice cache directory.
pub fn voices_dir_for_linux(xdg_data_home: Option<&Path>, home: Option<&Path>) -> Option<PathBuf> {
    if let Some(xdg) = xdg_data_home
        && !xdg.as_os_str().is_empty()
    {
        return Some(xdg.join("aere-cue").join("voices"));
    }
    home.filter(|h| !h.as_os_str().is_empty()).map(|h| {
        h.join(".local")
            .join("share")
            .join("aere-cue")
            .join("voices")
    })
}

/// Resolve the OS-specific default directory for Aere Cue neural voices.
pub fn default_voices_dir() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
            .map(|home| voices_dir_for_macos(&home))
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
            .map(|appdata| voices_dir_for_windows(&appdata))
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let xdg = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from);
        let home = std::env::var_os("HOME").map(PathBuf::from);
        voices_dir_for_linux(xdg.as_deref(), home.as_deref())
    }
}

/// Candidate directories checked when discovering already-downloaded Paradee/Kokoro caches.
pub fn default_paradee_cache_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(primary) = default_voices_dir() {
        dirs.push(primary.join("paradee"));
        dirs.push(primary);
    }
    #[cfg(target_os = "macos")]
    if let Some(home) = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
    {
        dirs.push(fluiddaudio_models_dir_for_macos(&home));
    }
    if let Some(models) = crate::local_stt::default_models_dir() {
        dirs.push(models.join("paradee"));
        dirs.push(models);
    }
    dirs
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.is_file()
        && path
            .metadata()
            .map(|meta| meta.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable_file(path: &Path) -> bool {
    path.is_file()
}

fn candidate_binary_filenames(base_name: &str) -> Vec<String> {
    if cfg!(windows) {
        vec![format!("{base_name}.exe"), base_name.to_string()]
    } else {
        vec![base_name.to_string()]
    }
}

/// Locate a compiled Darian helper binary (`darian-pico`, `darian-nano`, `darian-clear`) inside
/// `search_dirs`.
pub fn discover_darian_helper_in(
    voice: CueVoiceChoice,
    search_dirs: &[PathBuf],
) -> Option<PathBuf> {
    let bin_name = voice.helper_binary_name()?;
    for dir in search_dirs {
        for filename in candidate_binary_filenames(bin_name) {
            let direct = dir.join(&filename);
            if is_executable_file(&direct) {
                return Some(direct);
            }
            let nested = dir.join("darian").join(&filename);
            if is_executable_file(&nested) {
                return Some(nested);
            }
        }
    }
    None
}

/// Locate a Darian helper binary across app bundle paths, platform voice cache dirs, and `PATH`.
pub fn discover_darian_helper(voice: CueVoiceChoice) -> Option<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        dirs.push(exe_dir.to_path_buf());
        dirs.push(exe_dir.join("Helpers"));
        dirs.push(exe_dir.join("Darian"));
        if let Some(contents_dir) = exe_dir.parent() {
            dirs.push(contents_dir.join("Helpers"));
            dirs.push(contents_dir.join("Resources").join("Darian"));
        }
    }
    if let Some(voices_dir) = default_voices_dir() {
        dirs.push(voices_dir.join("darian"));
        dirs.push(voices_dir);
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path_var));
    }
    discover_darian_helper_in(voice, &dirs)
}

// ---------------------------------------------------------------------------
// ParadeeVoiceSpeaker (Download-Once + SHA-256 + Cache Discovery + let_go)
// ---------------------------------------------------------------------------

/// A single model asset required by a Paradee (Kokoro 8M) voice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParadeeAssetSpec {
    /// Relative path inside the Paradee models root (matches Swift FluidAudio layout).
    pub relative_path: String,
    /// Download URL used when the file is not already present on disk.
    pub download_url: String,
    /// Optional expected lowercase SHA-256 digest for integrity verification.
    pub expected_sha256: Option<String>,
}

/// Progress snapshot emitted while downloading a Paradee voice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceDownloadProgress {
    pub voice: CueVoiceChoice,
    pub current_asset: String,
    pub completed_assets: usize,
    pub total_assets: usize,
    pub bytes_downloaded: u64,
    pub total_bytes: Option<u64>,
}

impl VoiceDownloadProgress {
    /// Overall download completion fraction in `[0.0, 1.0]`.
    pub fn fraction(&self) -> f32 {
        if self.total_assets == 0 {
            return 1.0;
        }
        let asset_fraction = match self.total_bytes {
            Some(total) if total > 0 => {
                (self.bytes_downloaded as f32 / total as f32).clamp(0.0, 1.0)
            }
            _ => 0.0,
        };
        ((self.completed_assets as f32 + asset_fraction) / self.total_assets as f32).clamp(0.0, 1.0)
    }
}

/// Lifecycle state of [`ParadeeVoiceSpeaker`] (1:1 with Swift `ParadeeVoiceSpeaker.State` + progress).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParadeeVoiceState {
    Idle,
    Downloading(VoiceDownloadProgress),
    Ready,
    Failed(String),
}

/// Canonical Paradee asset manifest for a given Kokoro 8M voice (matches Swift Cue's 4-file set).
pub fn paradee_assets_for_voice(voice: CueVoiceChoice) -> Vec<ParadeeAssetSpec> {
    let Some(profile) = voice.paradee_profile() else {
        return Vec::new();
    };
    const BASE_URL: &str = "https://huggingface.co/FluidInference/paradee-v1.3-int8/resolve/main";
    const KOKORO_URL: &str = "https://huggingface.co/FluidInference/kokoro-82m-coreml/resolve/main";
    vec![
        ParadeeAssetSpec {
            relative_path: "paradee-v1.3-int8/paradee_acoustic_int8.onnx".to_string(),
            download_url: format!("{BASE_URL}/paradee_acoustic_int8.onnx"),
            expected_sha256: None,
        },
        ParadeeAssetSpec {
            relative_path: "paradee-v1.3-int8/vocab.json".to_string(),
            download_url: format!("{BASE_URL}/vocab.json"),
            expected_sha256: None,
        },
        ParadeeAssetSpec {
            relative_path: "paradee-v1.3-g2p/g2p_data.bin".to_string(),
            download_url: format!("{BASE_URL}/g2p_data.bin"),
            expected_sha256: None,
        },
        ParadeeAssetSpec {
            relative_path: format!("kokoro/{}", profile.lexicon_filename),
            download_url: format!("{KOKORO_URL}/{}", profile.lexicon_filename),
            expected_sha256: None,
        },
    ]
}

/// Returns `true` if the FluidAudio CoreML Paradee 8M layout exists under `models_root`
/// (e.g. `~/Library/Application Support/FluidAudio/Models/`).
fn is_paradee_coreml_downloaded_in(voice: CueVoiceChoice, models_root: &Path) -> bool {
    let Some(profile) = voice.paradee_profile() else {
        return false;
    };
    let required = [
        models_root.join("paradee-8m-coreml/v1.3/int8/ParadeeAcoustic.mlmodelc/coremldata.bin"),
        models_root.join("paradee-8m-coreml/v1.3/int8/vocab.json"),
        models_root.join("paradee-8m-coreml/v1.3/g2p/paradee_g2p.json"),
        models_root.join("kokoro").join(profile.lexicon_filename),
    ];
    required.iter().all(|p| p.is_file())
}

/// Returns `true` if every required Paradee asset for `voice` exists under `models_root`.
pub fn is_paradee_voice_downloaded_in(
    voice: CueVoiceChoice,
    models_root: &Path,
    assets: &[ParadeeAssetSpec],
) -> bool {
    if !voice.is_paradee() || assets.is_empty() {
        return false;
    }
    assets
        .iter()
        .all(|asset| models_root.join(&asset.relative_path).is_file())
        || is_paradee_coreml_downloaded_in(voice, models_root)
}

/// Discover an already-downloaded Paradee voice cache across candidate directories.
pub fn discover_paradee_cache_root(
    voice: CueVoiceChoice,
    search_dirs: &[PathBuf],
    assets: &[ParadeeAssetSpec],
) -> Option<PathBuf> {
    if !voice.is_paradee() || assets.is_empty() {
        return None;
    }
    search_dirs
        .iter()
        .find(|dir| is_paradee_voice_downloaded_in(voice, dir, assets))
        .cloned()
}

/// Async fetcher abstraction for downloading voice assets (enables offline unit testing).
pub trait VoiceAssetFetcher: Send + Sync {
    fn fetch<'a>(
        &'a self,
        url: &'a str,
        on_chunk: Arc<dyn Fn(u64, Option<u64>) + Send + Sync>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, TtsError>> + Send + 'a>>;
}

/// Hard upper bound for a single Paradee/Kokoro voice asset download (256 MiB).
const MAX_PARADEE_ASSET_BYTES: u64 = 256 * 1024 * 1024;
/// Upper bound for pre-allocating download buffers from untrusted `Content-Length` headers.
const MAX_PREALLOC_ASSET_BYTES: u64 = 1024 * 1024;
/// Upper bound for reading HTTP error response bodies.
const MAX_ASSET_ERROR_BODY_BYTES: usize = 8 * 1024;

/// Default HTTPS asset fetcher backed by `reqwest`.
#[derive(Debug)]
pub struct HttpVoiceAssetFetcher {
    client: reqwest::Client,
}

impl Default for HttpVoiceAssetFetcher {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpVoiceAssetFetcher {
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(300))
            .redirect(crate::https_or_loopback_redirect_policy(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { client }
    }
}

impl VoiceAssetFetcher for HttpVoiceAssetFetcher {
    fn fetch<'a>(
        &'a self,
        url: &'a str,
        on_chunk: Arc<dyn Fn(u64, Option<u64>) + Send + Sync>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, TtsError>> + Send + 'a>> {
        Box::pin(async move {
            let parsed_url =
                crate::validate_https_or_loopback_url(url).map_err(TtsError::SynthesisFailed)?;
            let mut resp = self.client.get(parsed_url).send().await?;
            let status = resp.status();
            if !status.is_success() {
                let mut err_buf = Vec::new();
                while let Some(chunk) = resp.chunk().await.unwrap_or(None) {
                    let remaining = MAX_ASSET_ERROR_BODY_BYTES.saturating_sub(err_buf.len());
                    if remaining == 0 {
                        break;
                    }
                    err_buf.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
                }
                let body = String::from_utf8_lossy(&err_buf).into_owned();
                return Err(TtsError::ApiError {
                    status: status.as_u16(),
                    body,
                });
            }
            let total = resp.content_length();
            if let Some(len) = total
                && len > MAX_PARADEE_ASSET_BYTES
            {
                return Err(TtsError::SynthesisFailed(format!(
                    "voice asset exceeds maximum size of {MAX_PARADEE_ASSET_BYTES} bytes"
                )));
            }
            let initial_cap = total.unwrap_or(0).min(MAX_PREALLOC_ASSET_BYTES) as usize;
            let mut buf = Vec::with_capacity(initial_cap);
            while let Some(chunk) = resp.chunk().await? {
                if (buf.len() as u64).saturating_add(chunk.len() as u64) > MAX_PARADEE_ASSET_BYTES {
                    return Err(TtsError::SynthesisFailed(format!(
                        "voice asset download exceeded {MAX_PARADEE_ASSET_BYTES} byte limit"
                    )));
                }
                buf.extend_from_slice(&chunk);
                on_chunk(buf.len() as u64, total);
            }
            Ok(buf)
        })
    }
}

/// Synthesis backend for [`ParadeeVoiceSpeaker`], returning raw 24 kHz mono f32 samples.
pub trait ParadeeSynthesizer: Send + Sync {
    /// Synthesize `sentence` using `voice` at `speed` (already multiplied by `ReplyVoiceSpeed::factor`).
    fn synthesize_f32<'a>(
        &'a self,
        sentence: &'a str,
        voice: CueVoiceChoice,
        speed: f32,
        models_root: &'a Path,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<f32>, TtsError>> + Send + 'a>>;
}

/// Default local Paradee CLI/runtime synthesizer (`paradee-tts` / `kokoro-tts` helper).
#[derive(Debug, Default)]
pub struct LocalParadeeCliSynthesizer;

impl LocalParadeeCliSynthesizer {
    fn find_binary(models_root: &Path) -> Option<PathBuf> {
        let mut dirs = vec![models_root.to_path_buf(), models_root.join("bin")];
        if let Some(path_var) = std::env::var_os("PATH") {
            dirs.extend(std::env::split_paths(&path_var));
        }
        for dir in dirs {
            for base in ["paradee-tts", "kokoro-tts"] {
                for filename in candidate_binary_filenames(base) {
                    let candidate = dir.join(filename);
                    if is_executable_file(&candidate) {
                        return Some(candidate);
                    }
                }
            }
        }
        None
    }
}

impl ParadeeSynthesizer for LocalParadeeCliSynthesizer {
    fn synthesize_f32<'a>(
        &'a self,
        sentence: &'a str,
        voice: CueVoiceChoice,
        speed: f32,
        models_root: &'a Path,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<f32>, TtsError>> + Send + 'a>> {
        Box::pin(async move {
            let profile = voice.paradee_profile().ok_or_else(|| {
                TtsError::SynthesisFailed(format!("{} is not a Paradee voice", voice.id()))
            })?;
            let binary = Self::find_binary(models_root).ok_or_else(|| {
                TtsError::SynthesisFailed(
                    "Paradee/Kokoro local synthesizer binary not found".to_string(),
                )
            })?;

            use tokio::io::AsyncReadExt;

            let mut child = tokio::process::Command::new(&binary)
                .args([
                    "--raw",
                    "--models-dir",
                    &models_root.to_string_lossy(),
                    "--voice",
                    profile.kokoro_id,
                    "--speed",
                    &format!("{speed:.3}"),
                    "--",
                    sentence,
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .map_err(|e| TtsError::SynthesisFailed(format!("paradee spawn failed: {e}")))?;

            let mut stdout_buf = Vec::new();
            if let Some(stdout) = child.stdout.take() {
                let mut reader = stdout.take((MAX_DARIAN_PCM_BYTES + 1) as u64);
                reader
                    .read_to_end(&mut stdout_buf)
                    .await
                    .map_err(|e| TtsError::SynthesisFailed(format!("paradee read failed: {e}")))?;
                if stdout_buf.len() > MAX_DARIAN_PCM_BYTES {
                    let _ = child.kill().await;
                    return Err(TtsError::SynthesisFailed(format!(
                        "paradee synthesizer output exceeded {MAX_DARIAN_PCM_BYTES} byte limit"
                    )));
                }
            }

            let status = child
                .wait()
                .await
                .map_err(|e| TtsError::SynthesisFailed(format!("paradee wait failed: {e}")))?;

            if !status.success() || stdout_buf.is_empty() {
                return Err(TtsError::SynthesisFailed(
                    "paradee synthesizer returned no audio".to_string(),
                ));
            }
            Ok(pcm16_le_to_f32(&stdout_buf))
        })
    }
}

/// Loaded in-memory model weights/cache handle held by [`ParadeeVoiceSpeaker`].
/// Dropped automatically by the idle `let_go` timer so idle RAM returns to 0 MB.
#[derive(Debug)]
struct LoadedParadeeRuntime {
    models_root: PathBuf,
    loaded_voices: HashSet<CueVoiceChoice>,
    /// Resident voice cache footprint in bytes (0 once unloaded).
    resident_bytes: usize,
}

#[derive(Debug)]
struct ParadeeInner {
    state: ParadeeVoiceState,
    runtime: Option<LoadedParadeeRuntime>,
    let_go_generation: u64,
    is_downloading: bool,
    custom_assets: HashMap<CueVoiceChoice, Vec<ParadeeAssetSpec>>,
}

/// Kokoro 8M Paradee voice speaker (1:1 with Swift `ParadeeVoiceSpeaker`).
///
/// Features:
/// - Download-once per voice with progress callback and optional SHA-256 verification.
/// - Local cache discovery reusing existing Aere Cue / FluidAudio / Kokoro assets on disk.
/// - Automatic idle auto-unload (`let_go` timer, default 30 s) so loaded neural memory drops
///   back to 0 MB when Cue has not spoken for a while.
/// - 6-second per-sentence watchdog (`longest_wait`) returning `Finished(false)` so the caller
///   falls back seamlessly to [`SystemTts`].
pub struct ParadeeVoiceSpeaker {
    models_dir: PathBuf,
    extra_cache_dirs: Vec<PathBuf>,
    kept_loaded: Duration,
    longest_wait: Duration,
    fetcher: Arc<dyn VoiceAssetFetcher>,
    synthesizer: Arc<dyn ParadeeSynthesizer>,
    inner: Mutex<ParadeeInner>,
    speaking_flag: Arc<AtomicBool>,
    let_go_notify: Arc<Notify>,
}

impl fmt::Debug for ParadeeVoiceSpeaker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParadeeVoiceSpeaker")
            .field("models_dir", &self.models_dir)
            .field("kept_loaded", &self.kept_loaded)
            .field("longest_wait", &self.longest_wait)
            .field("state", &self.state())
            .field("loaded_memory_bytes", &self.loaded_memory_bytes())
            .finish()
    }
}

impl ParadeeVoiceSpeaker {
    /// Create a new [`ParadeeVoiceSpeaker`] using default OS cache paths, HTTPS fetcher,
    /// and local CLI synthesizer.
    pub fn new() -> Arc<Self> {
        let models_dir = default_voices_dir()
            .map(|d| d.join("paradee"))
            .unwrap_or_else(|| std::env::temp_dir().join("aere-cue-voices").join("paradee"));
        Self::with_backends(
            models_dir,
            default_paradee_cache_search_dirs(),
            DEFAULT_PARADEE_KEPT_LOADED,
            DEFAULT_PARADEE_LONGEST_WAIT,
            Arc::new(HttpVoiceAssetFetcher::new()),
            Arc::new(LocalParadeeCliSynthesizer),
        )
    }

    /// Create a [`ParadeeVoiceSpeaker`] with custom directories, timeouts, and pluggable backends.
    pub fn with_backends(
        models_dir: PathBuf,
        extra_cache_dirs: Vec<PathBuf>,
        kept_loaded: Duration,
        longest_wait: Duration,
        fetcher: Arc<dyn VoiceAssetFetcher>,
        synthesizer: Arc<dyn ParadeeSynthesizer>,
    ) -> Arc<Self> {
        Arc::new(Self {
            models_dir,
            extra_cache_dirs,
            kept_loaded,
            longest_wait,
            fetcher,
            synthesizer,
            inner: Mutex::new(ParadeeInner {
                state: ParadeeVoiceState::Idle,
                runtime: None,
                let_go_generation: 0,
                is_downloading: false,
                custom_assets: HashMap::new(),
            }),
            speaking_flag: Arc::new(AtomicBool::new(false)),
            let_go_notify: Arc::new(Notify::new()),
        })
    }

    /// Override the asset manifest for a specific voice (useful for SHA-256 verification and
    /// deterministic offline download tests).
    pub fn set_voice_assets(&self, voice: CueVoiceChoice, assets: Vec<ParadeeAssetSpec>) {
        self.inner
            .lock()
            .expect("ParadeeVoiceSpeaker mutex poisoned")
            .custom_assets
            .insert(voice, assets);
    }

    /// Attach a shared `speaking_flag` (e.g. from [`DarianTtsPlayer`]) so `let_go` never unloads
    /// while audio is actively playing.
    pub fn set_speaking_flag(&self, speaking: bool) {
        self.speaking_flag.store(speaking, Ordering::SeqCst);
    }

    /// Current speaker state (`Idle`, `Downloading`, `Ready`, `Failed`).
    pub fn state(&self) -> ParadeeVoiceState {
        self.inner
            .lock()
            .expect("ParadeeVoiceSpeaker mutex poisoned")
            .state
            .clone()
    }

    /// Currently loaded resident memory footprint in bytes (`0` when unloaded/idle).
    pub fn loaded_memory_bytes(&self) -> usize {
        self.inner
            .lock()
            .expect("ParadeeVoiceSpeaker mutex poisoned")
            .runtime
            .as_ref()
            .map(|rt| rt.resident_bytes)
            .unwrap_or(0)
    }

    /// Returns `true` if `voice` is currently warm/loaded in RAM.
    pub fn is_loaded(&self, voice: CueVoiceChoice) -> bool {
        self.inner
            .lock()
            .expect("ParadeeVoiceSpeaker mutex poisoned")
            .runtime
            .as_ref()
            .is_some_and(|rt| rt.loaded_voices.contains(&voice))
    }

    /// Asset manifest for `voice` (custom override if configured, otherwise canonical 4-file set).
    pub fn assets_for_voice(&self, voice: CueVoiceChoice) -> Vec<ParadeeAssetSpec> {
        let guard = self
            .inner
            .lock()
            .expect("ParadeeVoiceSpeaker mutex poisoned");
        if let Some(custom) = guard.custom_assets.get(&voice) {
            return custom.clone();
        }
        paradee_assets_for_voice(voice)
    }

    /// Search configured `models_dir` and `extra_cache_dirs` for an already-downloaded cache.
    pub fn find_downloaded_root(&self, voice: CueVoiceChoice) -> Option<PathBuf> {
        let assets = self.assets_for_voice(voice);
        let mut dirs = Vec::with_capacity(1 + self.extra_cache_dirs.len());
        dirs.push(self.models_dir.clone());
        dirs.extend(self.extra_cache_dirs.iter().cloned());
        discover_paradee_cache_root(voice, &dirs, &assets)
    }

    /// Returns `true` if all assets for `voice` are present in any local cache directory.
    pub fn is_downloaded(&self, voice: CueVoiceChoice) -> bool {
        self.find_downloaded_root(voice).is_some()
    }

    /// 1-click download state machine: downloads missing assets for `voice` with progress
    /// updates and SHA-256 verification, or immediately reuses existing local cache files.
    pub async fn download_voice(
        self: &Arc<Self>,
        voice: CueVoiceChoice,
        on_progress: Option<Arc<dyn Fn(VoiceDownloadProgress) + Send + Sync>>,
    ) -> Result<PathBuf, TtsError> {
        if !voice.is_paradee() {
            return Err(TtsError::SynthesisFailed(format!(
                "{} is not a downloadable Paradee voice",
                voice.display_name()
            )));
        }

        if let Some(existing_root) = self.find_downloaded_root(voice) {
            self.mark_voice_loaded(voice, existing_root.clone());
            self.schedule_let_go();
            return Ok(existing_root);
        }

        let assets = self.assets_for_voice(voice);
        let total_assets = assets.len();
        {
            let mut guard = self
                .inner
                .lock()
                .expect("ParadeeVoiceSpeaker mutex poisoned");
            guard.is_downloading = true;
            guard.state = ParadeeVoiceState::Downloading(VoiceDownloadProgress {
                voice,
                current_asset: assets
                    .first()
                    .map(|a| a.relative_path.clone())
                    .unwrap_or_default(),
                completed_assets: 0,
                total_assets,
                bytes_downloaded: 0,
                total_bytes: None,
            });
        }

        let result: Result<PathBuf, TtsError> = async {
            for (idx, asset) in assets.iter().enumerate() {
                if !crate::is_safe_relative_subpath(&asset.relative_path) {
                    return Err(TtsError::SynthesisFailed(format!(
                        "invalid voice asset relative path: {}",
                        asset.relative_path
                    )));
                }
                let target_path = self.models_dir.join(&asset.relative_path);
                if target_path.is_file() {
                    let progress = VoiceDownloadProgress {
                        voice,
                        current_asset: asset.relative_path.clone(),
                        completed_assets: idx + 1,
                        total_assets,
                        bytes_downloaded: 0,
                        total_bytes: Some(0),
                    };
                    self.update_download_progress(progress, on_progress.as_ref());
                    continue;
                }

                if let Some(parent) = target_path.parent() {
                    tokio::fs::create_dir_all(parent).await.map_err(|e| {
                        TtsError::SynthesisFailed(format!(
                            "failed to create directory {}: {e}",
                            parent.display()
                        ))
                    })?;
                }

                let speaker_weak = Arc::downgrade(self);
                let asset_name = asset.relative_path.clone();
                let progress_cb = on_progress.clone();
                let on_chunk: Arc<dyn Fn(u64, Option<u64>) + Send + Sync> =
                    Arc::new(move |downloaded, total| {
                        if let Some(speaker) = speaker_weak.upgrade() {
                            let progress = VoiceDownloadProgress {
                                voice,
                                current_asset: asset_name.clone(),
                                completed_assets: idx,
                                total_assets,
                                bytes_downloaded: downloaded,
                                total_bytes: total,
                            };
                            speaker.update_download_progress(progress, progress_cb.as_ref());
                        }
                    });

                let bytes = self.fetcher.fetch(&asset.download_url, on_chunk).await?;

                if let Some(ref expected_hash) = asset.expected_sha256
                    && !verify_sha256(&bytes, expected_hash)
                {
                    let actual = sha256_hex(&bytes);
                    return Err(TtsError::SynthesisFailed(format!(
                        "SHA-256 mismatch for {}: expected {}, got {}",
                        asset.relative_path, expected_hash, actual
                    )));
                }

                let part_path =
                    target_path.with_extension(format!("{}.part", uuid::Uuid::new_v4().simple()));
                let mut part_guard = crate::PartFileGuard::new(part_path.clone());
                tokio::fs::write(&part_path, &bytes).await.map_err(|e| {
                    TtsError::SynthesisFailed(format!(
                        "failed writing {}: {e}",
                        part_path.display()
                    ))
                })?;
                crate::replace_file_atomic(&part_path, &target_path)
                    .await
                    .map_err(|e| {
                        TtsError::SynthesisFailed(format!(
                            "failed finalizing {}: {e}",
                            target_path.display()
                        ))
                    })?;
                part_guard.disarm();

                let done_progress = VoiceDownloadProgress {
                    voice,
                    current_asset: asset.relative_path.clone(),
                    completed_assets: idx + 1,
                    total_assets,
                    bytes_downloaded: bytes.len() as u64,
                    total_bytes: Some(bytes.len() as u64),
                };
                self.update_download_progress(done_progress, on_progress.as_ref());
            }
            Ok(self.models_dir.clone())
        }
        .await;

        match result {
            Ok(root) => {
                {
                    let mut guard = self
                        .inner
                        .lock()
                        .expect("ParadeeVoiceSpeaker mutex poisoned");
                    guard.is_downloading = false;
                }
                self.mark_voice_loaded(voice, root.clone());
                self.schedule_let_go();
                Ok(root)
            }
            Err(err) => {
                let mut guard = self
                    .inner
                    .lock()
                    .expect("ParadeeVoiceSpeaker mutex poisoned");
                guard.is_downloading = false;
                guard.state = ParadeeVoiceState::Failed(err.to_string());
                Err(err)
            }
        }
    }

    /// Warm up `voice` into memory if downloaded, and reset the idle `let_go` timer.
    pub fn warm_up(self: &Arc<Self>, voice: CueVoiceChoice) -> bool {
        let Some(root) = self.find_downloaded_root(voice) else {
            return false;
        };
        self.mark_voice_loaded(voice, root);
        self.schedule_let_go();
        true
    }

    /// Immediately unload loaded neural weights so resident memory drops to 0 MB.
    pub fn let_go_now(&self) {
        let mut guard = self
            .inner
            .lock()
            .expect("ParadeeVoiceSpeaker mutex poisoned");
        guard.runtime = None;
        if matches!(guard.state, ParadeeVoiceState::Ready) {
            guard.state = ParadeeVoiceState::Idle;
        }
    }

    /// Synthesize one sentence into 24 kHz mono 16-bit LE PCM bytes with silence trimming,
    /// loudness normalization, speed scaling, and the 6-second watchdog timeout.
    ///
    /// Returns `None` when the voice is not downloaded yet, times out, or produces empty audio
    /// (signaling [`DarianTtsPlayer`] to fall back seamlessly to [`SystemTts`]).
    pub async fn render_sentence_pcm(
        self: &Arc<Self>,
        sentence: &str,
        voice: CueVoiceChoice,
        speed: ReplyVoiceSpeed,
    ) -> Option<Vec<u8>> {
        let profile = voice.paradee_profile()?;
        let root = self.find_downloaded_root(voice)?;
        self.mark_voice_loaded(voice, root.clone());
        self.schedule_let_go();

        let effective_speed = speed.effective_paradee_speed(voice);
        let synth_fut = self
            .synthesizer
            .synthesize_f32(sentence, voice, effective_speed, &root);

        let raw_samples = match tokio::time::timeout(self.longest_wait, synth_fut).await {
            Ok(Ok(samples)) => samples,
            Ok(Err(err)) => {
                warn!(voice = voice.id(), error = %err, "Paradee synthesis failed; falling back to SystemTts");
                return None;
            }
            Err(_) => {
                warn!(
                    voice = voice.id(),
                    timeout_ms = self.longest_wait.as_millis() as u64,
                    "Paradee synthesis timed out; falling back to SystemTts"
                );
                return None;
            }
        };

        let trimmed = ready_to_play(&raw_samples, profile.gain);
        if trimmed.is_empty() {
            return None;
        }
        Some(f32_to_pcm16_le(&trimmed))
    }

    fn update_download_progress(
        &self,
        progress: VoiceDownloadProgress,
        callback: Option<&Arc<dyn Fn(VoiceDownloadProgress) + Send + Sync>>,
    ) {
        {
            let mut guard = self
                .inner
                .lock()
                .expect("ParadeeVoiceSpeaker mutex poisoned");
            guard.state = ParadeeVoiceState::Downloading(progress.clone());
        }
        if let Some(cb) = callback {
            cb(progress);
        }
    }

    fn mark_voice_loaded(&self, voice: CueVoiceChoice, models_root: PathBuf) {
        let assets = self.assets_for_voice(voice);
        let asset_bytes: usize = assets
            .iter()
            .filter_map(|a| std::fs::metadata(models_root.join(&a.relative_path)).ok())
            .map(|m| m.len() as usize)
            .sum();
        let footprint = asset_bytes.max(1);

        let mut guard = self
            .inner
            .lock()
            .expect("ParadeeVoiceSpeaker mutex poisoned");
        let rt = guard.runtime.get_or_insert_with(|| LoadedParadeeRuntime {
            models_root: models_root.clone(),
            loaded_voices: HashSet::new(),
            resident_bytes: 0,
        });
        rt.models_root = models_root;
        if rt.loaded_voices.insert(voice) {
            rt.resident_bytes = rt.resident_bytes.saturating_add(footprint);
        }
        guard.state = ParadeeVoiceState::Ready;
    }

    /// Schedule (or reset) the idle auto-unload timer (`let_go`).
    pub fn schedule_let_go(self: &Arc<Self>) {
        let generation = {
            let mut guard = self
                .inner
                .lock()
                .expect("ParadeeVoiceSpeaker mutex poisoned");
            guard.let_go_generation = guard.let_go_generation.wrapping_add(1);
            guard.let_go_generation
        };
        self.let_go_notify.notify_waiters();

        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let weak = Arc::downgrade(self);
        let delay = self.kept_loaded;
        handle.spawn(async move {
            loop {
                tokio::time::sleep(delay).await;
                let Some(speaker) = weak.upgrade() else {
                    return;
                };
                let should_reschedule = {
                    let mut guard = speaker
                        .inner
                        .lock()
                        .expect("ParadeeVoiceSpeaker mutex poisoned");
                    if guard.let_go_generation != generation {
                        return;
                    }
                    if guard.is_downloading || speaker.speaking_flag.load(Ordering::SeqCst) {
                        true
                    } else {
                        guard.runtime = None;
                        if matches!(guard.state, ParadeeVoiceState::Ready) {
                            guard.state = ParadeeVoiceState::Idle;
                        }
                        debug!("ParadeeVoiceSpeaker unloaded after idle timeout (0 MB RAM)");
                        false
                    }
                };
                if !should_reschedule {
                    return;
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------
// 24 kHz Mono PCM Output with Instant Barge-In Cancellation
// ---------------------------------------------------------------------------

/// Handle returned by [`PcmAudioOutput::play_24k_mono`] allowing instant barge-in cancellation
/// and live volume ducking (`-18 dB`).
pub trait PcmPlaybackHandle: Send + Sync {
    /// Immediately silence and stop playback.
    fn cancel(&self);

    /// Adjust live playback volume (`0.0..=1.0`, e.g. `SOFTLY_VOLUME` for ducking).
    fn set_volume(&self, volume: f32);

    /// Returns `true` if audio is still playing.
    fn is_playing(&self) -> bool;

    /// Wait until playback completes naturally or is cancelled.
    fn wait_finished<'a>(&'a self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>;
}

/// Pluggable 24 kHz mono PCM output device (defaulting to [`CpalPcmOutput`]).
pub trait PcmAudioOutput: Send + Sync {
    fn play_24k_mono(
        &self,
        pcm_int16_le: Vec<u8>,
        volume: f32,
    ) -> Result<Arc<dyn PcmPlaybackHandle>, TtsError>;
}

struct CpalPlaybackHandle {
    cancelled: Arc<AtomicBool>,
    playing: Arc<AtomicBool>,
    volume_bits: Arc<AtomicU64>,
    finished_notify: Arc<Notify>,
}

impl PcmPlaybackHandle for CpalPlaybackHandle {
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.playing.store(false, Ordering::SeqCst);
        self.finished_notify.notify_waiters();
    }

    fn set_volume(&self, volume: f32) {
        self.volume_bits.store(
            f64::from(volume.clamp(0.0, 1.0)).to_bits(),
            Ordering::SeqCst,
        );
    }

    fn is_playing(&self) -> bool {
        self.playing.load(Ordering::SeqCst)
    }

    fn wait_finished<'a>(&'a self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(async move {
            while self.playing.load(Ordering::SeqCst) && !self.cancelled.load(Ordering::SeqCst) {
                self.finished_notify.notified().await;
            }
        })
    }
}

/// Cross-platform 24 kHz mono PCM playback backed by `cpal` (CoreAudio / WASAPI / ALSA).
///
/// Resamples 24 kHz mono PCM linearly to the output device's native sample rate and channel
/// count, with sub-buffer barge-in cancellation via an atomic flag.
#[derive(Debug, Default)]
pub struct CpalPcmOutput;

impl CpalPcmOutput {
    pub fn new() -> Self {
        Self
    }
}

impl PcmAudioOutput for CpalPcmOutput {
    fn play_24k_mono(
        &self,
        pcm_int16_le: Vec<u8>,
        volume: f32,
    ) -> Result<Arc<dyn PcmPlaybackHandle>, TtsError> {
        let samples_24k = pcm16_le_to_f32(&pcm_int16_le);
        if samples_24k.is_empty() {
            return Err(TtsError::EmptyText);
        }

        let cancelled = Arc::new(AtomicBool::new(false));
        let playing = Arc::new(AtomicBool::new(true));
        let volume_bits = Arc::new(AtomicU64::new(f64::from(volume.clamp(0.0, 1.0)).to_bits()));
        let finished_notify = Arc::new(Notify::new());

        let handle = Arc::new(CpalPlaybackHandle {
            cancelled: Arc::clone(&cancelled),
            playing: Arc::clone(&playing),
            volume_bits: Arc::clone(&volume_bits),
            finished_notify: Arc::clone(&finished_notify),
        });

        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);

        // cpal::Stream is !Send on some platforms, so we own it on a dedicated lightweight thread
        // that drops the stream immediately upon EOF or barge-in cancellation.
        std::thread::Builder::new()
            .name("cue-pcm-24k-out".to_string())
            .spawn(move || {
                let host = cpal::default_host();
                let Some(device) = host.default_output_device() else {
                    let _ = init_tx.send(Err("no default audio output device".to_string()));
                    playing.store(false, Ordering::SeqCst);
                    finished_notify.notify_waiters();
                    return;
                };
                let config = match device.default_output_config() {
                    Ok(cfg) => cfg,
                    Err(err) => {
                        let _ = init_tx.send(Err(format!("output config error: {err}")));
                        playing.store(false, Ordering::SeqCst);
                        finished_notify.notify_waiters();
                        return;
                    }
                };

                let out_rate = config.sample_rate().0;
                let channels = config.channels() as usize;
                let resampled = crate::capture::resample_linear_f32(
                    &samples_24k,
                    NEURAL_TTS_SAMPLE_RATE,
                    out_rate,
                );
                let total_frames = resampled.len();
                let cursor = Arc::new(AtomicUsize::new(0));

                let c_cancel = Arc::clone(&cancelled);
                let c_playing = Arc::clone(&playing);
                let c_vol = Arc::clone(&volume_bits);
                let c_notify = Arc::clone(&finished_notify);
                let c_cursor = Arc::clone(&cursor);
                let samples = Arc::new(resampled);

                let stream_result = match config.sample_format() {
                    cpal::SampleFormat::F32 => {
                        let s = Arc::clone(&samples);
                        device.build_output_stream(
                            &config.into(),
                            move |data: &mut [f32], _| {
                                fill_output_f32(
                                    data, channels, &s, &c_cursor, &c_cancel, &c_playing, &c_vol,
                                    &c_notify,
                                );
                            },
                            |err| warn!(error = %err, "cpal f32 output stream error"),
                            None,
                        )
                    }
                    cpal::SampleFormat::I16 => {
                        let s = Arc::clone(&samples);
                        device.build_output_stream(
                            &config.into(),
                            move |data: &mut [i16], _| {
                                fill_output_i16(
                                    data, channels, &s, &c_cursor, &c_cancel, &c_playing, &c_vol,
                                    &c_notify,
                                );
                            },
                            |err| warn!(error = %err, "cpal i16 output stream error"),
                            None,
                        )
                    }
                    cpal::SampleFormat::U16 => {
                        let s = Arc::clone(&samples);
                        device.build_output_stream(
                            &config.into(),
                            move |data: &mut [u16], _| {
                                fill_output_u16(
                                    data, channels, &s, &c_cursor, &c_cancel, &c_playing, &c_vol,
                                    &c_notify,
                                );
                            },
                            |err| warn!(error = %err, "cpal u16 output stream error"),
                            None,
                        )
                    }
                    _ => Err(cpal::BuildStreamError::StreamConfigNotSupported),
                };

                let stream = match stream_result {
                    Ok(s) => s,
                    Err(err) => {
                        let _ = init_tx.send(Err(format!("failed to build output stream: {err}")));
                        playing.store(false, Ordering::SeqCst);
                        finished_notify.notify_waiters();
                        return;
                    }
                };

                if let Err(err) = stream.play() {
                    let _ = init_tx.send(Err(format!("failed to start output stream: {err}")));
                    playing.store(false, Ordering::SeqCst);
                    finished_notify.notify_waiters();
                    return;
                }

                let _ = init_tx.send(Ok(()));

                while playing.load(Ordering::SeqCst)
                    && !cancelled.load(Ordering::SeqCst)
                    && cursor.load(Ordering::SeqCst) < total_frames
                {
                    std::thread::sleep(Duration::from_millis(5));
                }
                drop(stream);
                playing.store(false, Ordering::SeqCst);
                finished_notify.notify_waiters();
            })
            .map_err(|e| {
                TtsError::SynthesisFailed(format!("failed to spawn playback thread: {e}"))
            })?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(handle),
            Ok(Err(msg)) => Err(TtsError::SynthesisFailed(msg)),
            Err(_) => Err(TtsError::SynthesisFailed(
                "audio output thread terminated unexpectedly".to_string(),
            )),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_output_f32(
    data: &mut [f32],
    channels: usize,
    samples: &[f32],
    cursor: &AtomicUsize,
    cancelled: &AtomicBool,
    playing: &AtomicBool,
    volume_bits: &AtomicU64,
    notify: &Notify,
) {
    if cancelled.load(Ordering::SeqCst) || !playing.load(Ordering::SeqCst) {
        data.fill(0.0);
        return;
    }
    let vol = f64::from_bits(volume_bits.load(Ordering::Relaxed)) as f32;
    let mut pos = cursor.load(Ordering::Relaxed);
    for frame in data.chunks_mut(channels.max(1)) {
        if pos < samples.len() {
            let v = (samples[pos] * vol).clamp(-1.0, 1.0);
            frame.fill(v);
            pos += 1;
        } else {
            frame.fill(0.0);
        }
    }
    cursor.store(pos, Ordering::SeqCst);
    if pos >= samples.len() {
        playing.store(false, Ordering::SeqCst);
        notify.notify_waiters();
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_output_i16(
    data: &mut [i16],
    channels: usize,
    samples: &[f32],
    cursor: &AtomicUsize,
    cancelled: &AtomicBool,
    playing: &AtomicBool,
    volume_bits: &AtomicU64,
    notify: &Notify,
) {
    if cancelled.load(Ordering::SeqCst) || !playing.load(Ordering::SeqCst) {
        data.fill(0);
        return;
    }
    let vol = f64::from_bits(volume_bits.load(Ordering::Relaxed)) as f32;
    let mut pos = cursor.load(Ordering::Relaxed);
    for frame in data.chunks_mut(channels.max(1)) {
        if pos < samples.len() {
            let v = ((samples[pos] * vol).clamp(-1.0, 1.0) * 32_767.0).round() as i16;
            frame.fill(v);
            pos += 1;
        } else {
            frame.fill(0);
        }
    }
    cursor.store(pos, Ordering::SeqCst);
    if pos >= samples.len() {
        playing.store(false, Ordering::SeqCst);
        notify.notify_waiters();
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_output_u16(
    data: &mut [u16],
    channels: usize,
    samples: &[f32],
    cursor: &AtomicUsize,
    cancelled: &AtomicBool,
    playing: &AtomicBool,
    volume_bits: &AtomicU64,
    notify: &Notify,
) {
    if cancelled.load(Ordering::SeqCst) || !playing.load(Ordering::SeqCst) {
        data.fill(32_768);
        return;
    }
    let vol = f64::from_bits(volume_bits.load(Ordering::Relaxed)) as f32;
    let mut pos = cursor.load(Ordering::Relaxed);
    for frame in data.chunks_mut(channels.max(1)) {
        if pos < samples.len() {
            let clamped = (samples[pos] * vol).clamp(-1.0, 1.0);
            let v = ((clamped * 0.5 + 0.5) * 65_535.0).round() as u16;
            frame.fill(v);
            pos += 1;
        } else {
            frame.fill(32_768);
        }
    }
    cursor.store(pos, Ordering::SeqCst);
    if pos >= samples.len() {
        playing.store(false, Ordering::SeqCst);
        notify.notify_waiters();
    }
}

// ---------------------------------------------------------------------------
// System Speech Fallback Abstraction (defaults to SystemTts)
// ---------------------------------------------------------------------------

/// Abstraction over native OS system speech fallback (defaults to [`SystemTts`]).
pub trait SystemSpeechFallback: Send + Sync {
    fn speak_system(&self, sentence: &str, speed: ReplyVoiceSpeed) -> Result<(), TtsError>;
    fn stop_system(&self);
    fn is_system_speaking(&self) -> bool;
}

impl SystemSpeechFallback for SystemTts {
    fn speak_system(&self, sentence: &str, speed: ReplyVoiceSpeed) -> Result<(), TtsError> {
        let voice = speed.to_system_tts_voice();
        self.speak(sentence, &voice)
    }

    fn stop_system(&self) {
        let _ = self.stop();
    }

    fn is_system_speaking(&self) -> bool {
        self.is_speaking()
    }
}

// ---------------------------------------------------------------------------
// DarianTtsPlayer (1:1 Swift parity)
// ---------------------------------------------------------------------------

/// Outcome returned when speaking a sentence or reply through [`DarianTtsPlayer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeakOutcome {
    /// Engine that actually produced speech for the last spoken sentence.
    pub engine_used: ReplyVoiceEngine,
    /// Number of sentences spoken (or queued).
    pub sentences_spoken: usize,
    /// True if playback was cut off mid-flight by `stop()` or `barge_in()`.
    pub was_cancelled: bool,
    /// True if a neural voice was unavailable or failed and fell back to [`SystemTts`].
    pub fell_back_to_system: bool,
}

struct PlayerState {
    generation: u64,
    pending_sentences: VecDeque<String>,
    queue_voice: CueVoiceChoice,
    queue_speed: ReplyVoiceSpeed,
    is_sentence_active: bool,
    is_streaming_reply: bool,
    spoken_chars_this_reply: usize,
    force_system_voice_for_reply: bool,
    silenced_reply: Option<String>,
    last_snapshot: String,
    is_soft: bool,
    chunker: StreamingSentenceChunker,
    active_pcm_handle: Option<Arc<dyn PcmPlaybackHandle>>,
    active_darian_child: Option<Child>,
    custom_helper_dirs: Vec<PathBuf>,
}

/// Cross-platform 24 kHz neural TTS player (1:1 with Swift `DarianTTSPlayer`).
///
/// Orchestrates:
/// - Sentence-by-sentence streaming replies via [`StreamingSentenceChunker`]
/// - Kokoro 8M [`ParadeeVoiceSpeaker`] synthesis with 0 MB idle RAM auto-unload
/// - Local Darian 24 kHz subprocess streaming (`darian-{pico,nano,clear} --raw -- <text>`)
/// - Instant barge-in cancellation (`barge_in` / `give_way` / `stop`)
/// - Automatic fallback to native OS [`SystemTts`] whenever a neural voice isn't downloaded yet
pub struct DarianTtsPlayer {
    paradee: Arc<ParadeeVoiceSpeaker>,
    pcm_output: Arc<dyn PcmAudioOutput>,
    system_fallback: Arc<dyn SystemSpeechFallback>,
    darian_timeout: Duration,
    state: Mutex<PlayerState>,
}

impl fmt::Debug for DarianTtsPlayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DarianTtsPlayer")
            .field("is_speaking", &self.is_speaking())
            .field("is_soft", &self.is_soft())
            .field("paradee", &self.paradee)
            .finish()
    }
}

impl DarianTtsPlayer {
    /// Create a production [`DarianTtsPlayer`] backed by [`ParadeeVoiceSpeaker`],
    /// [`CpalPcmOutput`], and native OS [`SystemTts`].
    pub fn new() -> Arc<Self> {
        Self::with_components(
            ParadeeVoiceSpeaker::new(),
            Arc::new(CpalPcmOutput::new()),
            Arc::new(SystemTts::new()),
            DEFAULT_DARIAN_TIMEOUT,
        )
    }

    /// Create a [`DarianTtsPlayer`] with injectable backends for deterministic testing.
    pub fn with_components(
        paradee: Arc<ParadeeVoiceSpeaker>,
        pcm_output: Arc<dyn PcmAudioOutput>,
        system_fallback: Arc<dyn SystemSpeechFallback>,
        darian_timeout: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            paradee,
            pcm_output,
            system_fallback,
            darian_timeout,
            state: Mutex::new(PlayerState {
                generation: 0,
                pending_sentences: VecDeque::new(),
                queue_voice: CueVoiceChoice::Off,
                queue_speed: ReplyVoiceSpeed::Normal,
                is_sentence_active: false,
                is_streaming_reply: false,
                spoken_chars_this_reply: 0,
                force_system_voice_for_reply: false,
                silenced_reply: None,
                last_snapshot: String::new(),
                is_soft: false,
                chunker: StreamingSentenceChunker::new(),
                active_pcm_handle: None,
                active_darian_child: None,
                custom_helper_dirs: Vec::new(),
            }),
        })
    }

    /// Access the underlying [`ParadeeVoiceSpeaker`] (for downloads, warm-up, and state inspection).
    pub fn paradee(&self) -> &Arc<ParadeeVoiceSpeaker> {
        &self.paradee
    }

    /// Configure additional search directories for Darian helper binaries.
    pub fn set_helper_search_dirs(&self, dirs: Vec<PathBuf>) {
        self.state
            .lock()
            .expect("DarianTtsPlayer mutex poisoned")
            .custom_helper_dirs = dirs;
    }

    /// Resolve which engine will speak for `voice` (1:1 with Swift `DarianTTSPlayer.resolvedEngine`).
    pub fn resolved_engine<F>(voice: CueVoiceChoice, is_darian_installed: F) -> ReplyVoiceEngine
    where
        F: Fn(CueVoiceChoice) -> bool,
    {
        match voice {
            CueVoiceChoice::Off => ReplyVoiceEngine::Silent,
            CueVoiceChoice::System => ReplyVoiceEngine::SystemVoice,
            CueVoiceChoice::ParadeeHeart
            | CueVoiceChoice::ParadeePuck
            | CueVoiceChoice::ParadeeIsabella
            | CueVoiceChoice::ParadeeFable => ReplyVoiceEngine::Paradee(voice),
            CueVoiceChoice::DarianPico
            | CueVoiceChoice::DarianNano
            | CueVoiceChoice::DarianClear => {
                if is_darian_installed(voice) {
                    ReplyVoiceEngine::Darian(voice)
                } else {
                    ReplyVoiceEngine::SystemVoice
                }
            }
        }
    }

    /// Best voice to activate for "voice on": first bundled Darian voice (`Clear`, `Nano`, `Pico`),
    /// else `System` (1:1 with Swift `DarianTTSPlayer.bestAvailableVoice`).
    pub fn best_available_voice<F>(is_darian_installed: F) -> CueVoiceChoice
    where
        F: Fn(CueVoiceChoice) -> bool,
    {
        for candidate in [
            CueVoiceChoice::DarianClear,
            CueVoiceChoice::DarianNano,
            CueVoiceChoice::DarianPico,
        ] {
            if is_darian_installed(candidate) {
                return candidate;
            }
        }
        CueVoiceChoice::System
    }

    /// Returns `true` if `voice` can speak with its own engine (Off and System always can).
    pub fn is_installed(&self, voice: CueVoiceChoice) -> bool {
        matches!(voice, CueVoiceChoice::Off | CueVoiceChoice::System)
            || self.helper_path(voice).is_some()
            || self.paradee.is_downloaded(voice)
    }

    /// Locate the Darian helper binary for `voice`, checking custom search dirs first.
    pub fn helper_path(&self, voice: CueVoiceChoice) -> Option<PathBuf> {
        let custom_dirs = self
            .state
            .lock()
            .expect("DarianTtsPlayer mutex poisoned")
            .custom_helper_dirs
            .clone();
        if !custom_dirs.is_empty() {
            return discover_darian_helper_in(voice, &custom_dirs);
        }
        discover_darian_helper(voice)
    }

    /// Returns `true` if audio or system speech is currently active or queued.
    pub fn is_speaking(&self) -> bool {
        let guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
        let pcm_active = guard
            .active_pcm_handle
            .as_ref()
            .is_some_and(|h| h.is_playing());
        guard.is_sentence_active
            || !guard.pending_sentences.is_empty()
            || pcm_active
            || self.system_fallback.is_system_speaking()
    }

    /// Returns `true` if playback is currently ducked (`-18 dB`).
    pub fn is_soft(&self) -> bool {
        self.state
            .lock()
            .expect("DarianTtsPlayer mutex poisoned")
            .is_soft
    }

    /// Duck playback volume to -18 dB (`SOFTLY_VOLUME`) or restore full volume
    /// (1:1 with Swift `DarianTTSPlayer.speakSoftly`).
    pub fn speak_softly(&self, soft: bool) {
        let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
        if guard.is_soft == soft {
            return;
        }
        guard.is_soft = soft;
        let target_vol = if soft {
            SOFTLY_VOLUME
        } else {
            MASTER_OUTPUT_VOLUME
        };
        if let Some(ref handle) = guard.active_pcm_handle {
            handle.set_volume(target_vol);
        }
    }

    /// Immediately stop all speech, cancel active 24 kHz PCM playback, kill any active Darian
    /// subprocess, and clear the sentence queue (1:1 with Swift `DarianTTSPlayer.stop`).
    pub fn stop(&self) {
        let (pcm_handle, child) = {
            let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
            guard.generation = guard.generation.wrapping_add(1);
            guard.pending_sentences.clear();
            guard.is_sentence_active = false;
            guard.is_streaming_reply = false;
            guard.force_system_voice_for_reply = false;
            guard.is_soft = false;
            guard.chunker.reset();
            (
                guard.active_pcm_handle.take(),
                guard.active_darian_child.take(),
            )
        };
        self.paradee.set_speaking_flag(false);
        if let Some(handle) = pcm_handle {
            handle.cancel();
        }
        terminate_child(child);
        self.system_fallback.stop_system();
    }

    /// Instant barge-in cancellation when the user starts talking over Cue or hits `Esc Esc`
    /// (1:1 with Swift `DarianTTSPlayer.giveWay`).
    ///
    /// Silences any in-progress streaming reply so remaining tokens of the interrupted reply are
    /// not spoken, and immediately cuts off active audio.
    pub fn barge_in(&self) {
        {
            let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
            if guard.is_streaming_reply && !guard.last_snapshot.is_empty() {
                guard.silenced_reply = Some(guard.last_snapshot.clone());
            }
        }
        self.stop();
    }

    /// Alias for [`Self::barge_in`], matching Swift Cue's `giveWay()`.
    pub fn give_way(&self) {
        self.barge_in();
    }

    /// End a streaming reply without speaking the remainder (1:1 with Swift `endStreamingReplySilently`).
    pub fn end_streaming_reply_silently(&self) {
        let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
        guard.silenced_reply = None;
        guard.is_streaming_reply = false;
        guard.chunker.reset();
    }

    /// Speak a complete reply sentence by sentence, interrupting any prior speech.
    pub async fn speak(
        &self,
        text: &str,
        voice: CueVoiceChoice,
        speed: ReplyVoiceSpeed,
    ) -> SpeakOutcome {
        if voice == CueVoiceChoice::Off {
            return SpeakOutcome {
                engine_used: ReplyVoiceEngine::Silent,
                sentences_spoken: 0,
                was_cancelled: false,
                fell_back_to_system: false,
            };
        }

        let sentences = speakable_sentences(text, 0);
        if sentences.is_empty() {
            return SpeakOutcome {
                engine_used: ReplyVoiceEngine::Silent,
                sentences_spoken: 0,
                was_cancelled: false,
                fell_back_to_system: false,
            };
        }

        self.stop();
        let generation = {
            let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
            guard.silenced_reply = None;
            guard.queue_voice = voice;
            guard.queue_speed = speed;
            guard.spoken_chars_this_reply = sentences.iter().map(|s| s.chars().count()).sum();
            guard.pending_sentences = sentences.into_iter().collect();
            guard.generation
        };

        self.drain_queue(generation).await
    }

    /// Feed a growing reply snapshot while the model is streaming. Newly completed sentences are
    /// queued and spoken immediately.
    pub async fn speak_streaming_snapshot(
        &self,
        snapshot: &str,
        voice: CueVoiceChoice,
        speed: ReplyVoiceSpeed,
    ) -> SpeakOutcome {
        if voice == CueVoiceChoice::Off {
            return SpeakOutcome {
                engine_used: ReplyVoiceEngine::Silent,
                sentences_spoken: 0,
                was_cancelled: false,
                fell_back_to_system: false,
            };
        }

        let should_stop_first = {
            let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
            if let Some(ref silenced) = guard.silenced_reply {
                if snapshot.starts_with(silenced) {
                    return SpeakOutcome {
                        engine_used: ReplyVoiceEngine::Silent,
                        sentences_spoken: 0,
                        was_cancelled: true,
                        fell_back_to_system: false,
                    };
                }
                guard.silenced_reply = None;
            }
            guard.last_snapshot = snapshot.to_string();
            !guard.is_streaming_reply
        };

        if should_stop_first {
            self.stop();
        }

        let generation = {
            let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
            if !guard.is_streaming_reply {
                guard.is_streaming_reply = true;
                guard.chunker.reset();
                guard.spoken_chars_this_reply = 0;
                guard.queue_voice = voice;
                guard.queue_speed = speed;
            }
            let raw = guard.chunker.feed(snapshot);
            enqueue_raw_sentences(&mut guard, raw);
            guard.generation
        };

        self.drain_queue(generation).await
    }

    /// Finalize a streaming reply and speak any remaining text.
    pub async fn finish_streaming_reply(
        &self,
        final_text: &str,
        voice: CueVoiceChoice,
        speed: ReplyVoiceSpeed,
    ) -> SpeakOutcome {
        if voice == CueVoiceChoice::Off {
            return SpeakOutcome {
                engine_used: ReplyVoiceEngine::Silent,
                sentences_spoken: 0,
                was_cancelled: false,
                fell_back_to_system: false,
            };
        }

        let is_streaming = {
            let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
            if let Some(silenced) = guard.silenced_reply.take()
                && final_text.starts_with(&silenced)
            {
                guard.is_streaming_reply = false;
                guard.chunker.reset();
                return SpeakOutcome {
                    engine_used: ReplyVoiceEngine::Silent,
                    sentences_spoken: 0,
                    was_cancelled: true,
                    fell_back_to_system: false,
                };
            }
            guard.is_streaming_reply
        };

        if !is_streaming {
            return self.speak(final_text, voice, speed).await;
        }

        let generation = {
            let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
            guard.is_streaming_reply = false;
            guard.queue_voice = voice;
            guard.queue_speed = speed;
            let raw = guard.chunker.finish(final_text);
            enqueue_raw_sentences(&mut guard, raw);
            guard.generation
        };

        self.drain_queue(generation).await
    }

    async fn drain_queue(&self, expected_gen: u64) -> SpeakOutcome {
        let mut last_engine = ReplyVoiceEngine::Silent;
        let mut sentences_spoken = 0usize;
        let mut fell_back_to_system = false;

        loop {
            let next_item = {
                let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
                if guard.generation != expected_gen {
                    return SpeakOutcome {
                        engine_used: last_engine,
                        sentences_spoken,
                        was_cancelled: true,
                        fell_back_to_system,
                    };
                }
                match guard.pending_sentences.pop_front() {
                    Some(sentence) => {
                        guard.is_sentence_active = true;
                        Some((
                            sentence,
                            guard.queue_voice,
                            guard.queue_speed,
                            guard.force_system_voice_for_reply,
                        ))
                    }
                    None => {
                        guard.is_sentence_active = false;
                        None
                    }
                }
            };

            let Some((sentence, voice, speed, force_system)) = next_item else {
                self.paradee.set_speaking_flag(false);
                return SpeakOutcome {
                    engine_used: last_engine,
                    sentences_spoken,
                    was_cancelled: false,
                    fell_back_to_system,
                };
            };

            self.paradee.set_speaking_flag(true);

            let resolved = if force_system {
                ReplyVoiceEngine::SystemVoice
            } else {
                Self::resolved_engine(voice, |v| self.helper_path(v).is_some())
            };

            let (engine_used, fallback_used, cancelled) = match resolved {
                ReplyVoiceEngine::Silent => (ReplyVoiceEngine::Silent, false, false),
                ReplyVoiceEngine::SystemVoice => {
                    let was_neural_requested = voice.is_paradee() || voice.is_darian();
                    let _ = self.system_fallback.speak_system(&sentence, speed);
                    // `speak_system` launches native speech asynchronously; wait for it to
                    // finish so the next sentence does not cancel/cut off this one.
                    let cancelled = self.wait_for_system_speech(expected_gen).await;
                    (
                        ReplyVoiceEngine::SystemVoice,
                        was_neural_requested,
                        cancelled,
                    )
                }
                ReplyVoiceEngine::Paradee(choice) => {
                    if let Some(pcm) = self
                        .paradee
                        .render_sentence_pcm(&sentence, choice, speed)
                        .await
                    {
                        if self.is_cancelled(expected_gen) {
                            (ReplyVoiceEngine::Paradee(choice), false, true)
                        } else {
                            let cancelled = self
                                .play_pcm_or_fallback(pcm, expected_gen, &sentence, speed)
                                .await;
                            (ReplyVoiceEngine::Paradee(choice), false, cancelled)
                        }
                    } else if self.is_cancelled(expected_gen) {
                        (ReplyVoiceEngine::Paradee(choice), false, true)
                    } else {
                        self.mark_force_system_for_reply(expected_gen);
                        let _ = self.system_fallback.speak_system(&sentence, speed);
                        let cancelled = self.wait_for_system_speech(expected_gen).await;
                        (ReplyVoiceEngine::SystemVoice, true, cancelled)
                    }
                }
                ReplyVoiceEngine::Darian(choice) => {
                    if let Some(binary) = self.helper_path(choice) {
                        match self
                            .synthesize_darian_pcm(&binary, &sentence, expected_gen)
                            .await
                        {
                            Some(pcm) if !pcm.is_empty() => {
                                if self.is_cancelled(expected_gen) {
                                    (ReplyVoiceEngine::Darian(choice), false, true)
                                } else {
                                    let cancelled = self
                                        .play_pcm_or_fallback(pcm, expected_gen, &sentence, speed)
                                        .await;
                                    (ReplyVoiceEngine::Darian(choice), false, cancelled)
                                }
                            }
                            _ if self.is_cancelled(expected_gen) => {
                                (ReplyVoiceEngine::Darian(choice), false, true)
                            }
                            _ => {
                                self.mark_force_system_for_reply(expected_gen);
                                let _ = self.system_fallback.speak_system(&sentence, speed);
                                let cancelled = self.wait_for_system_speech(expected_gen).await;
                                (ReplyVoiceEngine::SystemVoice, true, cancelled)
                            }
                        }
                    } else {
                        self.mark_force_system_for_reply(expected_gen);
                        let _ = self.system_fallback.speak_system(&sentence, speed);
                        let cancelled = self.wait_for_system_speech(expected_gen).await;
                        (ReplyVoiceEngine::SystemVoice, true, cancelled)
                    }
                }
            };

            if cancelled || self.is_cancelled(expected_gen) {
                self.paradee.set_speaking_flag(false);
                return SpeakOutcome {
                    engine_used,
                    sentences_spoken,
                    was_cancelled: true,
                    fell_back_to_system: fell_back_to_system || fallback_used,
                };
            }

            last_engine = engine_used;
            sentences_spoken += 1;
            fell_back_to_system |= fallback_used;
        }
    }

    fn is_cancelled(&self, expected_gen: u64) -> bool {
        self.state
            .lock()
            .expect("DarianTtsPlayer mutex poisoned")
            .generation
            != expected_gen
    }

    /// Wait for an asynchronous native-OS speech utterance to finish, returning `true`
    /// immediately if the turn was cancelled (barge-in / stop).
    async fn wait_for_system_speech(&self, expected_gen: u64) -> bool {
        loop {
            if self.is_cancelled(expected_gen) {
                return true;
            }
            if !self.system_fallback.is_system_speaking() {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn mark_force_system_for_reply(&self, expected_gen: u64) {
        let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
        if guard.generation == expected_gen {
            guard.force_system_voice_for_reply = true;
        }
    }

    async fn play_pcm_or_fallback(
        &self,
        pcm: Vec<u8>,
        expected_gen: u64,
        sentence: &str,
        speed: ReplyVoiceSpeed,
    ) -> bool {
        let volume = {
            let guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
            if guard.generation != expected_gen {
                return true;
            }
            if guard.is_soft {
                SOFTLY_VOLUME
            } else {
                MASTER_OUTPUT_VOLUME
            }
        };

        let handle = match self.pcm_output.play_24k_mono(pcm, volume) {
            Ok(h) => h,
            Err(err) => {
                warn!(error = %err, "24 kHz PCM playback failed; falling back to SystemTts");
                self.mark_force_system_for_reply(expected_gen);
                let _ = self.system_fallback.speak_system(sentence, speed);
                return self.wait_for_system_speech(expected_gen).await;
            }
        };

        {
            let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
            if guard.generation != expected_gen {
                handle.cancel();
                return true;
            }
            guard.active_pcm_handle = Some(Arc::clone(&handle));
        }

        handle.wait_finished().await;

        {
            let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
            if guard.generation == expected_gen {
                guard.active_pcm_handle = None;
                false
            } else {
                true
            }
        }
    }

    async fn synthesize_darian_pcm(
        &self,
        binary: &Path,
        sentence: &str,
        expected_gen: u64,
    ) -> Option<Vec<u8>> {
        // Spawn subprocess passing text strictly after `--` (never via shell).
        let mut child = Command::new(binary)
            .args(["--raw", "--", sentence])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;

        let stdout = child.stdout.take()?;
        {
            let mut guard = self.state.lock().expect("DarianTtsPlayer mutex poisoned");
            if guard.generation != expected_gen {
                terminate_child(Some(child));
                return None;
            }
            guard.active_darian_child = Some(child);
        }

        let mut async_stdout = tokio::fs::File::from_std(unsafe_stdout_to_file(stdout));
        let read_fut = async {
            let mut pcm = Vec::new();
            let mut chunk = [0u8; 4_096];
            loop {
                match async_stdout.read(&mut chunk).await {
                    Ok(0) => break,
                    Ok(n) => {
                        let remaining = MAX_DARIAN_PCM_BYTES.saturating_sub(pcm.len());
                        if remaining > 0 {
                            pcm.extend_from_slice(&chunk[..n.min(remaining)]);
                        }
                    }
                    Err(_) => break,
                }
            }
            pcm
        };

        let pcm = match tokio::time::timeout(self.darian_timeout, read_fut).await {
            Ok(bytes) => bytes,
            Err(_) => {
                let child = self
                    .state
                    .lock()
                    .expect("DarianTtsPlayer mutex poisoned")
                    .active_darian_child
                    .take();
                terminate_child(child);
                return None;
            }
        };

        let status_ok = {
            let child = self
                .state
                .lock()
                .expect("DarianTtsPlayer mutex poisoned")
                .active_darian_child
                .take();
            match child {
                Some(mut c) => c.wait().map(|s| s.success()).unwrap_or(false),
                None => false,
            }
        };

        if status_ok && !pcm.is_empty() && !self.is_cancelled(expected_gen) {
            Some(pcm)
        } else {
            None
        }
    }
}

fn enqueue_raw_sentences(state: &mut PlayerState, raw: Vec<String>) {
    for sentence in raw {
        if state.spoken_chars_this_reply >= MAX_SPOKEN_CHARS_PER_REPLY {
            break;
        }
        let cleaned = sanitize_for_speech(&sentence);
        if cleaned.is_empty() {
            continue;
        }
        state.spoken_chars_this_reply += cleaned.chars().count();
        state.pending_sentences.push_back(cleaned);
    }
}

fn terminate_child(child: Option<Child>) {
    if let Some(mut child) = child {
        if child.try_wait().ok().flatten().is_none() {
            let _ = child.kill();
        }
        let _ = child.wait();
    }
}

#[cfg(unix)]
fn unsafe_stdout_to_file(stdout: std::process::ChildStdout) -> std::fs::File {
    use std::os::unix::io::{FromRawFd, IntoRawFd};
    let fd = stdout.into_raw_fd();
    // SAFETY: `into_raw_fd` transfers sole ownership of the valid pipe file descriptor.
    unsafe { std::fs::File::from_raw_fd(fd) }
}

#[cfg(windows)]
fn unsafe_stdout_to_file(stdout: std::process::ChildStdout) -> std::fs::File {
    use std::os::windows::io::{FromRawHandle, IntoRawHandle};
    let handle = stdout.into_raw_handle();
    // SAFETY: `into_raw_handle` transfers sole ownership of the valid pipe handle.
    unsafe { std::fs::File::from_raw_handle(handle) }
}

/// Build the platform-specific [`SpeechCommandSpec`] used when falling back to [`SystemTts`]
/// for a given [`ReplyVoiceSpeed`].
pub fn build_system_fallback_command(
    platform: SpeechPlatform,
    text: &str,
    speed: ReplyVoiceSpeed,
) -> crate::tts::SpeechCommandSpec {
    let voice = speed.to_system_tts_voice();
    build_speech_command(platform, text, &voice)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cues::parse_wav_header;
    use std::sync::atomic::AtomicUsize;

    struct MockFetcher {
        files: HashMap<String, Vec<u8>>,
        calls: AtomicUsize,
    }

    impl MockFetcher {
        fn new(files: HashMap<String, Vec<u8>>) -> Self {
            Self {
                files,
                calls: AtomicUsize::new(0),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl VoiceAssetFetcher for MockFetcher {
        fn fetch<'a>(
            &'a self,
            url: &'a str,
            on_chunk: Arc<dyn Fn(u64, Option<u64>) + Send + Sync>,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, TtsError>> + Send + 'a>> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let data = self
                    .files
                    .get(url)
                    .cloned()
                    .ok_or_else(|| TtsError::ApiError {
                        status: 404,
                        body: format!("missing {url}"),
                    })?;
                let total = data.len() as u64;
                on_chunk(total / 2, Some(total));
                on_chunk(total, Some(total));
                Ok(data)
            })
        }
    }

    struct MockParadeeSynth {
        samples: Vec<f32>,
        delay: Duration,
        last_speed: Mutex<Option<f32>>,
    }

    impl MockParadeeSynth {
        fn new(samples: Vec<f32>, delay: Duration) -> Self {
            Self {
                samples,
                delay,
                last_speed: Mutex::new(None),
            }
        }
    }

    impl ParadeeSynthesizer for MockParadeeSynth {
        fn synthesize_f32<'a>(
            &'a self,
            _sentence: &'a str,
            _voice: CueVoiceChoice,
            speed: f32,
            _models_root: &'a Path,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<f32>, TtsError>> + Send + 'a>> {
            Box::pin(async move {
                *self.last_speed.lock().unwrap() = Some(speed);
                if !self.delay.is_zero() {
                    tokio::time::sleep(self.delay).await;
                }
                Ok(self.samples.clone())
            })
        }
    }

    struct MockPlaybackHandle {
        cancelled: AtomicBool,
        playing: AtomicBool,
        volume: Mutex<f32>,
        notify: Notify,
    }

    impl MockPlaybackHandle {
        fn new(initial_volume: f32) -> Self {
            Self {
                cancelled: AtomicBool::new(false),
                playing: AtomicBool::new(true),
                volume: Mutex::new(initial_volume),
                notify: Notify::new(),
            }
        }

        fn finish(&self) {
            self.playing.store(false, Ordering::SeqCst);
            self.notify.notify_waiters();
        }
    }

    impl PcmPlaybackHandle for MockPlaybackHandle {
        fn cancel(&self) {
            self.cancelled.store(true, Ordering::SeqCst);
            self.playing.store(false, Ordering::SeqCst);
            self.notify.notify_waiters();
        }

        fn set_volume(&self, volume: f32) {
            *self.volume.lock().unwrap() = volume;
        }

        fn is_playing(&self) -> bool {
            self.playing.load(Ordering::SeqCst)
        }

        fn wait_finished<'a>(&'a self) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
            Box::pin(async move {
                while self.playing.load(Ordering::SeqCst) && !self.cancelled.load(Ordering::SeqCst)
                {
                    self.notify.notified().await;
                }
            })
        }
    }

    struct MockPcmOutput {
        hold_open: bool,
        played_chunks: Mutex<Vec<Vec<u8>>>,
        handles: Mutex<Vec<Arc<MockPlaybackHandle>>>,
    }

    impl MockPcmOutput {
        fn instant() -> Self {
            Self {
                hold_open: false,
                played_chunks: Mutex::new(Vec::new()),
                handles: Mutex::new(Vec::new()),
            }
        }

        fn blocking() -> Self {
            Self {
                hold_open: true,
                played_chunks: Mutex::new(Vec::new()),
                handles: Mutex::new(Vec::new()),
            }
        }
    }

    impl PcmAudioOutput for MockPcmOutput {
        fn play_24k_mono(
            &self,
            pcm_int16_le: Vec<u8>,
            volume: f32,
        ) -> Result<Arc<dyn PcmPlaybackHandle>, TtsError> {
            self.played_chunks.lock().unwrap().push(pcm_int16_le);
            let handle = Arc::new(MockPlaybackHandle::new(volume));
            if !self.hold_open {
                handle.finish();
            }
            self.handles.lock().unwrap().push(Arc::clone(&handle));
            Ok(handle)
        }
    }

    struct MockSystemFallback {
        spoken: Mutex<Vec<(String, ReplyVoiceSpeed)>>,
        stopped_count: AtomicUsize,
        speaking: AtomicBool,
    }

    impl MockSystemFallback {
        fn new() -> Self {
            Self {
                spoken: Mutex::new(Vec::new()),
                stopped_count: AtomicUsize::new(0),
                speaking: AtomicBool::new(false),
            }
        }
    }

    impl SystemSpeechFallback for MockSystemFallback {
        fn speak_system(&self, sentence: &str, speed: ReplyVoiceSpeed) -> Result<(), TtsError> {
            self.speaking.store(true, Ordering::SeqCst);
            self.spoken
                .lock()
                .unwrap()
                .push((sentence.to_string(), speed));
            self.speaking.store(false, Ordering::SeqCst);
            Ok(())
        }

        fn stop_system(&self) {
            self.speaking.store(false, Ordering::SeqCst);
            self.stopped_count.fetch_add(1, Ordering::SeqCst);
        }

        fn is_system_speaking(&self) -> bool {
            self.speaking.load(Ordering::SeqCst)
        }
    }

    #[test]
    fn all_nine_voice_choices_match_swift_cue_1_to_1() {
        assert_eq!(CueVoiceChoice::ALL.len(), 9);
        let expected = [
            (CueVoiceChoice::Off, "off", "Off", "Off", false, false, None),
            (
                CueVoiceChoice::System,
                "system",
                "System",
                "System",
                false,
                false,
                None,
            ),
            (
                CueVoiceChoice::ParadeeHeart,
                "paradee-heart",
                "Heart (American)",
                "Heart",
                true,
                false,
                None,
            ),
            (
                CueVoiceChoice::ParadeePuck,
                "paradee-puck",
                "Puck (American)",
                "Puck",
                true,
                false,
                None,
            ),
            (
                CueVoiceChoice::ParadeeIsabella,
                "paradee-isabella",
                "Isabella (British)",
                "Isabella",
                true,
                false,
                None,
            ),
            (
                CueVoiceChoice::ParadeeFable,
                "paradee-fable",
                "Fable (British)",
                "Fable",
                true,
                false,
                None,
            ),
            (
                CueVoiceChoice::DarianPico,
                "pico",
                "Pico",
                "Pico",
                false,
                true,
                Some("darian-pico"),
            ),
            (
                CueVoiceChoice::DarianNano,
                "nano",
                "Nano",
                "Nano",
                false,
                true,
                Some("darian-nano"),
            ),
            (
                CueVoiceChoice::DarianClear,
                "clear",
                "Clear",
                "Clear",
                false,
                true,
                Some("darian-clear"),
            ),
        ];

        for (choice, id, display, short, is_paradee, is_darian, helper) in expected {
            assert_eq!(choice.id(), id);
            assert_eq!(choice.display_name(), display);
            assert_eq!(choice.short_name(), short);
            assert_eq!(choice.is_paradee(), is_paradee);
            assert_eq!(choice.is_darian(), is_darian);
            assert_eq!(choice.helper_binary_name(), helper);
            assert_eq!(CueVoiceChoice::from_id(id), Some(choice));
            let json = serde_json::to_string(&choice).unwrap();
            assert_eq!(json, format!("\"{id}\""));
            let back: CueVoiceChoice = serde_json::from_str(&json).unwrap();
            assert_eq!(back, choice);
        }

        // Exact Paradee gain & normalSpeed constants from ParadeeVoiceSpeaker.swift.
        let heart = CueVoiceChoice::ParadeeHeart.paradee_profile().unwrap();
        assert_eq!(heart.kokoro_id, "af_heart");
        assert!(!heart.is_british);
        assert!((heart.gain - 1.8).abs() < 1e-6);
        assert!((heart.normal_speed - 1.06).abs() < 1e-6);

        let puck = CueVoiceChoice::ParadeePuck.paradee_profile().unwrap();
        assert_eq!(puck.kokoro_id, "am_puck");
        assert!(!puck.is_british);
        assert!((puck.gain - 1.15).abs() < 1e-6);
        assert!((puck.normal_speed - 1.0).abs() < 1e-6);

        let isabella = CueVoiceChoice::ParadeeIsabella.paradee_profile().unwrap();
        assert_eq!(isabella.kokoro_id, "bf_isabella");
        assert!(isabella.is_british);
        assert!((isabella.gain - 1.1).abs() < 1e-6);
        assert!((isabella.normal_speed - 1.075).abs() < 1e-6);

        let fable = CueVoiceChoice::ParadeeFable.paradee_profile().unwrap();
        assert_eq!(fable.kokoro_id, "bm_fable");
        assert!(fable.is_british);
        assert!((fable.gain - 1.7).abs() < 1e-6);
        assert!((fable.normal_speed - 1.25).abs() < 1e-6);
    }

    #[test]
    fn reply_voice_speed_presets_and_cross_platform_system_rate_mapping() {
        assert_eq!(ReplyVoiceSpeed::ALL.len(), 3);
        assert_eq!(ReplyVoiceSpeed::Slower.title(), "Slower");
        assert_eq!(ReplyVoiceSpeed::Normal.title(), "Normal");
        assert_eq!(ReplyVoiceSpeed::Faster.title(), "Faster");

        assert!((ReplyVoiceSpeed::Slower.factor() - 0.85).abs() < 1e-6);
        assert!((ReplyVoiceSpeed::Normal.factor() - 1.0).abs() < 1e-6);
        assert!((ReplyVoiceSpeed::Faster.factor() - 1.2).abs() < 1e-6);

        assert!((ReplyVoiceSpeed::Slower.system_rate() - 0.92).abs() < 1e-6);
        assert!((ReplyVoiceSpeed::Normal.system_rate() - 1.0).abs() < 1e-6);
        assert!((ReplyVoiceSpeed::Faster.system_rate() - 1.08).abs() < 1e-6);

        // Fable faster = 1.25 * 1.2 = 1.5
        assert!(
            (ReplyVoiceSpeed::Faster.effective_paradee_speed(CueVoiceChoice::ParadeeFable) - 1.5)
                .abs()
                < 1e-5
        );

        // Cross-platform system fallback commands reflect ReplyVoiceSpeed on macOS, Windows, Linux.
        let mac_fast = build_system_fallback_command(
            SpeechPlatform::MacOs,
            "Hello Cue",
            ReplyVoiceSpeed::Faster,
        );
        assert_eq!(mac_fast.program, "say");
        assert_eq!(mac_fast.args, vec!["-r", "189", "--", "Hello Cue"]);

        let win_slow = build_system_fallback_command(
            SpeechPlatform::Windows,
            "Hello Cue",
            ReplyVoiceSpeed::Slower,
        );
        assert_eq!(win_slow.program, "powershell");
        assert!(win_slow.args.iter().any(|a| a.contains("$s.Rate = -1;")));

        let linux_espeak = build_system_fallback_command(
            SpeechPlatform::LinuxEspeak,
            "Hello Cue",
            ReplyVoiceSpeed::Faster,
        );
        assert_eq!(linux_espeak.program, "espeak-ng");
        assert_eq!(linux_espeak.args, vec!["-s", "189", "--", "Hello Cue"]);

        let linux_spd = build_system_fallback_command(
            SpeechPlatform::LinuxSpdSay,
            "Hello Cue",
            ReplyVoiceSpeed::Slower,
        );
        assert_eq!(linux_spd.program, "spd-say");
        assert_eq!(linux_spd.args, vec!["-r", "-8", "--", "Hello Cue"]);
    }

    #[test]
    fn sha256_matches_fips_test_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(verify_sha256(
            b"abc",
            "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD"
        ));
        assert!(!verify_sha256(b"abcd", &sha256_hex(b"abc")));
    }

    #[test]
    fn streaming_sentence_chunker_sanitizer_dsp_and_wav_helpers() {
        let mut chunker = StreamingSentenceChunker::new();
        // "3." without trailing space must not split yet.
        assert!(chunker.feed("Version 3.").is_empty());
        let first = chunker.feed("Version 3.5 is ready. Next ");
        assert_eq!(first, vec!["Version 3.5 is ready."]);
        let rest = chunker.finish("Version 3.5 is ready. Next step done.");
        assert_eq!(rest, vec!["Next step done."]);

        assert_eq!(
            sanitize_for_speech("API error: {\"code\": 500}"),
            "API error. Check your settings."
        );
        assert_eq!(
            sanitize_for_speech("See **docs** at https://example.com/a/b now"),
            "See docs at now"
        );

        assert_eq!(post_playback_mute_tail_ms(false, false, false, false), 0);
        assert_eq!(post_playback_mute_tail_ms(true, false, false, false), 360);
        assert_eq!(post_playback_mute_tail_ms(true, false, true, false), 0);
        assert_eq!(post_playback_mute_tail_ms(true, false, false, true), 0);

        // Silence trimming + gain + PCM16 + WAV roundtrip.
        let mut raw = vec![0.0f32; 24_000];
        for sample in &mut raw[12_000..12_100] {
            *sample = 0.25;
        }
        let trimmed = ready_to_play(&raw, 1.8);
        assert!(trimmed.len() < raw.len());
        assert!((trimmed[960] - 0.45).abs() < 1e-5);
        let pcm = f32_to_pcm16_le(&trimmed);
        let wav = wrap_pcm_24k_mono_in_wav(&pcm);
        let info = parse_wav_header(&wav).unwrap();
        assert_eq!(info.sample_rate, 24_000);
        assert_eq!(info.channels, 1);
        assert_eq!(info.bits_per_sample, 16);

        // Voice candidate picker prefers exact region and highest quality, excluding novelty voices.
        let candidates = vec![
            SystemVoiceCandidate {
                identifier: "com.apple.speech.synthesis.voice.Bells".into(),
                language: "en-GB".into(),
                quality: 3,
            },
            SystemVoiceCandidate {
                identifier: "com.apple.voice.compact.en-GB.Daniel".into(),
                language: "en-GB".into(),
                quality: 1,
            },
            SystemVoiceCandidate {
                identifier: "com.apple.voice.premium.en-GB.Serena".into(),
                language: "en-GB".into(),
                quality: 3,
            },
            SystemVoiceCandidate {
                identifier: "com.apple.voice.premium.en-US.Zoe".into(),
                language: "en-US".into(),
                quality: 3,
            },
        ];
        assert_eq!(
            pick_system_voice_identifier(&candidates, "en_GB").as_deref(),
            Some("com.apple.voice.premium.en-GB.Serena")
        );
    }

    #[tokio::test]
    async fn paradee_download_state_machine_sha256_cache_reuse_and_idle_let_go() {
        let tmp = std::env::temp_dir().join(format!("cue-paradee-test-{}", uuid::Uuid::new_v4()));
        let models_dir = tmp.join("models");
        let payload_a = b"mock-paradee-acoustic-weights-bytes".to_vec();
        let payload_b = b"{\"us\": \"lexicon\"}".to_vec();

        let mut files = HashMap::new();
        files.insert(
            "https://mock.local/acoustic.onnx".to_string(),
            payload_a.clone(),
        );
        files.insert(
            "https://mock.local/us_lexicon.json".to_string(),
            payload_b.clone(),
        );
        let fetcher = Arc::new(MockFetcher::new(files));
        let synth = Arc::new(MockParadeeSynth::new(vec![0.2; 4_800], Duration::ZERO));

        let speaker = ParadeeVoiceSpeaker::with_backends(
            models_dir.clone(),
            Vec::new(),
            Duration::from_millis(60),
            Duration::from_secs(2),
            fetcher.clone(),
            synth,
        );
        speaker.set_voice_assets(
            CueVoiceChoice::ParadeeHeart,
            vec![
                ParadeeAssetSpec {
                    relative_path: "paradee-v1.3-int8/acoustic.onnx".into(),
                    download_url: "https://mock.local/acoustic.onnx".into(),
                    expected_sha256: Some(sha256_hex(&payload_a)),
                },
                ParadeeAssetSpec {
                    relative_path: "kokoro/us_lexicon_cache.json".into(),
                    download_url: "https://mock.local/us_lexicon.json".into(),
                    expected_sha256: Some(sha256_hex(&payload_b)),
                },
            ],
        );

        assert!(!speaker.is_downloaded(CueVoiceChoice::ParadeeHeart));
        assert_eq!(speaker.state(), ParadeeVoiceState::Idle);
        assert_eq!(speaker.loaded_memory_bytes(), 0);

        let progress_events = Arc::new(Mutex::new(Vec::new()));
        let events_clone = Arc::clone(&progress_events);
        let root = speaker
            .download_voice(
                CueVoiceChoice::ParadeeHeart,
                Some(Arc::new(move |p| {
                    events_clone.lock().unwrap().push(p);
                })),
            )
            .await
            .unwrap();

        assert_eq!(root, models_dir);
        assert!(speaker.is_downloaded(CueVoiceChoice::ParadeeHeart));
        assert_eq!(speaker.state(), ParadeeVoiceState::Ready);
        assert!(speaker.loaded_memory_bytes() > 0);
        assert_eq!(fetcher.call_count(), 2);
        assert!(!progress_events.lock().unwrap().is_empty());

        // Calling download_voice again reuses local cache with zero additional network fetches.
        let _ = speaker
            .download_voice(CueVoiceChoice::ParadeeHeart, None)
            .await
            .unwrap();
        assert_eq!(fetcher.call_count(), 2);

        // Wait past kept_loaded (60 ms): idle auto-unload drops loaded RAM to 0 MB.
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(speaker.loaded_memory_bytes(), 0);
        assert_eq!(speaker.state(), ParadeeVoiceState::Idle);
        assert!(!speaker.is_loaded(CueVoiceChoice::ParadeeHeart));

        // Verify SHA-256 mismatch rejects corrupted download cleanly.
        speaker.set_voice_assets(
            CueVoiceChoice::ParadeePuck,
            vec![ParadeeAssetSpec {
                relative_path: "paradee-v1.3-int8/bad.onnx".into(),
                download_url: "https://mock.local/acoustic.onnx".into(),
                expected_sha256: Some(
                    "0000000000000000000000000000000000000000000000000000000000000000".into(),
                ),
            }],
        );
        let err = speaker
            .download_voice(CueVoiceChoice::ParadeePuck, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert!(matches!(speaker.state(), ParadeeVoiceState::Failed(_)));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn automatic_system_fallback_when_neural_voice_not_downloaded() {
        let tmp = std::env::temp_dir().join(format!("cue-fallback-test-{}", uuid::Uuid::new_v4()));
        let fetcher = Arc::new(MockFetcher::new(HashMap::new()));
        let synth = Arc::new(MockParadeeSynth::new(vec![0.3; 2_400], Duration::ZERO));
        let paradee = ParadeeVoiceSpeaker::with_backends(
            tmp.join("empty-models"),
            Vec::new(),
            Duration::from_secs(30),
            Duration::from_secs(6),
            fetcher,
            synth,
        );
        let pcm_out = Arc::new(MockPcmOutput::instant());
        let sys = Arc::new(MockSystemFallback::new());
        let player = DarianTtsPlayer::with_components(
            paradee,
            pcm_out.clone(),
            sys.clone(),
            Duration::from_secs(8),
        );
        // Point Darian helper search at empty dir so Darian voices also fall back cleanly.
        player.set_helper_search_dirs(vec![tmp.join("no-helpers")]);

        // Paradee voice not downloaded -> falls back seamlessly to SystemTts with ReplyVoiceSpeed.
        let outcome = player
            .speak(
                "Your calendar is clear this afternoon.",
                CueVoiceChoice::ParadeeHeart,
                ReplyVoiceSpeed::Faster,
            )
            .await;
        assert_eq!(outcome.engine_used, ReplyVoiceEngine::SystemVoice);
        assert!(outcome.fell_back_to_system);
        assert_eq!(outcome.sentences_spoken, 1);
        assert!(pcm_out.played_chunks.lock().unwrap().is_empty());
        assert_eq!(
            sys.spoken.lock().unwrap().as_slice(),
            &[(
                "Your calendar is clear this afternoon.".to_string(),
                ReplyVoiceSpeed::Faster
            )]
        );

        // Uninstalled Darian voice -> resolves to SystemVoice automatically.
        let darian_outcome = player
            .speak(
                "Reminder saved.",
                CueVoiceChoice::DarianClear,
                ReplyVoiceSpeed::Slower,
            )
            .await;
        assert_eq!(darian_outcome.engine_used, ReplyVoiceEngine::SystemVoice);
        assert!(darian_outcome.fell_back_to_system);

        // Off voice stays completely silent.
        let off_outcome = player
            .speak("Silent", CueVoiceChoice::Off, ReplyVoiceSpeed::Normal)
            .await;
        assert_eq!(off_outcome.engine_used, ReplyVoiceEngine::Silent);
        assert_eq!(off_outcome.sentences_spoken, 0);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    struct SlowSystemFallback {
        duration: Duration,
        active_started: Mutex<Option<std::time::Instant>>,
        spoken: Mutex<Vec<String>>,
        cut_off: AtomicUsize,
        stop_calls: AtomicUsize,
    }

    impl SlowSystemFallback {
        fn new(duration: Duration) -> Self {
            Self {
                duration,
                active_started: Mutex::new(None),
                spoken: Mutex::new(Vec::new()),
                cut_off: AtomicUsize::new(0),
                stop_calls: AtomicUsize::new(0),
            }
        }
    }

    impl SystemSpeechFallback for SlowSystemFallback {
        fn speak_system(&self, sentence: &str, _speed: ReplyVoiceSpeed) -> Result<(), TtsError> {
            if self.is_system_speaking() {
                // A real SystemTts::speak call would kill the currently playing utterance here.
                self.cut_off.fetch_add(1, Ordering::SeqCst);
            }
            *self.active_started.lock().unwrap() = Some(std::time::Instant::now());
            self.spoken.lock().unwrap().push(sentence.to_string());
            Ok(())
        }

        fn stop_system(&self) {
            self.stop_calls.fetch_add(1, Ordering::SeqCst);
            *self.active_started.lock().unwrap() = None;
        }

        fn is_system_speaking(&self) -> bool {
            self.active_started
                .lock()
                .unwrap()
                .is_some_and(|started| started.elapsed() < self.duration)
        }
    }

    #[tokio::test]
    async fn multi_sentence_system_fallback_waits_between_sentences_and_barge_in_stops_it() {
        let tmp = std::env::temp_dir().join(format!("cue-syswait-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let fetcher = Arc::new(MockFetcher::new(HashMap::new()));
        let synth = Arc::new(MockParadeeSynth::new(vec![0.25; 2_400], Duration::ZERO));
        let paradee = ParadeeVoiceSpeaker::with_backends(
            tmp.join("empty-models"),
            Vec::new(),
            Duration::from_secs(30),
            Duration::from_secs(6),
            fetcher,
            synth,
        );
        let sys = Arc::new(SlowSystemFallback::new(Duration::from_millis(40)));
        let player = DarianTtsPlayer::with_components(
            paradee,
            Arc::new(MockPcmOutput::instant()),
            sys.clone(),
            Duration::from_secs(8),
        );
        player.set_helper_search_dirs(vec![tmp.join("no-helpers")]);

        // All three sentences are spoken to completion, with no sentence cut off by the next.
        let outcome = player
            .speak(
                "Opening Calculator. Calculating twelve plus thirty four. The answer is forty six.",
                CueVoiceChoice::System,
                ReplyVoiceSpeed::Normal,
            )
            .await;
        assert_eq!(outcome.engine_used, ReplyVoiceEngine::SystemVoice);
        assert_eq!(outcome.sentences_spoken, 3);
        assert!(!outcome.was_cancelled);
        assert_eq!(sys.cut_off.load(Ordering::SeqCst), 0);
        assert_eq!(sys.spoken.lock().unwrap().len(), 3);

        // Barge-in during the first sentence cancels the rest of the reply promptly.
        let sys = Arc::new(SlowSystemFallback::new(Duration::from_millis(100)));
        let player = DarianTtsPlayer::with_components(
            player.paradee().clone(),
            Arc::new(MockPcmOutput::instant()),
            sys.clone(),
            Duration::from_secs(8),
        );
        player.set_helper_search_dirs(vec![tmp.join("no-helpers")]);
        let started = std::time::Instant::now();
        let player_task = player.clone();
        let task = tokio::spawn(async move {
            player_task
                .speak(
                    "First sentence here. Second sentence here. Third sentence here. Fourth sentence here.",
                    CueVoiceChoice::System,
                    ReplyVoiceSpeed::Normal,
                )
                .await
        });
        tokio::time::sleep(Duration::from_millis(25)).await;
        player.barge_in();
        let outcome = task.await.unwrap();
        assert!(outcome.was_cancelled);
        assert_eq!(sys.spoken.lock().unwrap().len(), 1);
        assert_eq!(sys.cut_off.load(Ordering::SeqCst), 0);
        assert!(started.elapsed() < Duration::from_millis(500));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn instant_barge_in_cancellation_and_ducking_on_24k_pcm() {
        let tmp = std::env::temp_dir().join(format!("cue-bargein-test-{}", uuid::Uuid::new_v4()));
        let models_dir = tmp.join("models");
        std::fs::create_dir_all(models_dir.join("paradee-v1.3-int8")).unwrap();
        std::fs::write(
            models_dir.join("paradee-v1.3-int8/acoustic.onnx"),
            b"weights",
        )
        .unwrap();

        let fetcher = Arc::new(MockFetcher::new(HashMap::new()));
        let synth = Arc::new(MockParadeeSynth::new(vec![0.25; 4_800], Duration::ZERO));
        let paradee = ParadeeVoiceSpeaker::with_backends(
            models_dir,
            Vec::new(),
            Duration::from_secs(30),
            Duration::from_secs(6),
            fetcher,
            synth.clone(),
        );
        paradee.set_voice_assets(
            CueVoiceChoice::ParadeeIsabella,
            vec![ParadeeAssetSpec {
                relative_path: "paradee-v1.3-int8/acoustic.onnx".into(),
                download_url: "https://mock.local/unused".into(),
                expected_sha256: None,
            }],
        );

        let pcm_out = Arc::new(MockPcmOutput::blocking());
        let sys = Arc::new(MockSystemFallback::new());
        let player =
            DarianTtsPlayer::with_components(paradee, pcm_out.clone(), sys, Duration::from_secs(8));

        let p_clone = Arc::clone(&player);
        let speak_task = tokio::spawn(async move {
            p_clone
                .speak(
                    "First sentence is playing now. Second sentence should never play.",
                    CueVoiceChoice::ParadeeIsabella,
                    ReplyVoiceSpeed::Faster,
                )
                .await
        });

        // Wait for the blocking PCM handle to start playing.
        for _ in 0..50 {
            if !pcm_out.handles.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(player.is_speaking());

        // Ducking (-18 dB) updates live playback handle volume.
        player.speak_softly(true);
        assert!(player.is_soft());
        {
            let handles = pcm_out.handles.lock().unwrap();
            assert!((*handles[0].volume.lock().unwrap() - SOFTLY_VOLUME).abs() < 1e-6);
        }

        // Instant barge-in cancels active playback and drops remaining queued sentences.
        player.barge_in();
        let outcome = speak_task.await.unwrap();
        assert!(outcome.was_cancelled);
        assert!(!player.is_speaking());
        assert_eq!(pcm_out.played_chunks.lock().unwrap().len(), 1);
        assert!((*synth.last_speed.lock().unwrap()).unwrap() - (1.075 * 1.2) < 1e-5);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn resolved_engine_and_best_available_voice_match_swift_rules() {
        assert_eq!(
            DarianTtsPlayer::resolved_engine(CueVoiceChoice::Off, |_| true),
            ReplyVoiceEngine::Silent
        );
        assert_eq!(
            DarianTtsPlayer::resolved_engine(CueVoiceChoice::System, |_| false),
            ReplyVoiceEngine::SystemVoice
        );
        assert_eq!(
            DarianTtsPlayer::resolved_engine(CueVoiceChoice::ParadeeFable, |_| false),
            ReplyVoiceEngine::Paradee(CueVoiceChoice::ParadeeFable)
        );
        assert_eq!(
            DarianTtsPlayer::resolved_engine(CueVoiceChoice::DarianNano, |_| true),
            ReplyVoiceEngine::Darian(CueVoiceChoice::DarianNano)
        );
        assert_eq!(
            DarianTtsPlayer::resolved_engine(CueVoiceChoice::DarianNano, |_| false),
            ReplyVoiceEngine::SystemVoice
        );

        assert_eq!(
            DarianTtsPlayer::best_available_voice(|v| v == CueVoiceChoice::DarianPico),
            CueVoiceChoice::DarianPico
        );
        assert_eq!(
            DarianTtsPlayer::best_available_voice(|v| {
                matches!(v, CueVoiceChoice::DarianClear | CueVoiceChoice::DarianPico)
            }),
            CueVoiceChoice::DarianClear
        );
        assert_eq!(
            DarianTtsPlayer::best_available_voice(|_| false),
            CueVoiceChoice::System
        );
    }

    #[test]
    fn platform_voice_cache_paths_cover_macos_windows_and_linux() {
        let mac = voices_dir_for_macos(Path::new("/Users/test"));
        assert_eq!(
            mac,
            PathBuf::from("/Users/test/Library/Application Support/Aere Cue/voices")
        );
        let fluid = fluiddaudio_models_dir_for_macos(Path::new("/Users/test"));
        assert_eq!(
            fluid,
            PathBuf::from("/Users/test/Library/Application Support/FluidAudio/Models")
        );

        let win = voices_dir_for_windows(Path::new("C:/Users/test/AppData/Roaming"));
        assert_eq!(
            win,
            PathBuf::from("C:/Users/test/AppData/Roaming/Aere Cue/voices")
        );

        let linux_xdg =
            voices_dir_for_linux(Some(Path::new("/var/data")), Some(Path::new("/home/test")));
        assert_eq!(linux_xdg, Some(PathBuf::from("/var/data/aere-cue/voices")));

        let linux_home = voices_dir_for_linux(None, Some(Path::new("/home/test")));
        assert_eq!(
            linux_home,
            Some(PathBuf::from("/home/test/.local/share/aere-cue/voices"))
        );
    }

    #[tokio::test]
    async fn paradee_reuses_external_fluiddaudio_cache_and_defers_let_go_while_speaking() {
        let tmp = std::env::temp_dir().join(format!("cue-cache-reuse-{}", uuid::Uuid::new_v4()));
        let primary_dir = tmp.join("aere-cue-voices");
        let existing_fluid_dir = tmp.join("FluidAudio/Models");
        std::fs::create_dir_all(existing_fluid_dir.join("paradee-v1.3-int8")).unwrap();
        std::fs::write(
            existing_fluid_dir.join("paradee-v1.3-int8/acoustic.onnx"),
            b"preexisting-fluid-weights",
        )
        .unwrap();

        let fetcher = Arc::new(MockFetcher::new(HashMap::new()));
        let synth = Arc::new(MockParadeeSynth::new(vec![0.2; 2_400], Duration::ZERO));
        let speaker = ParadeeVoiceSpeaker::with_backends(
            primary_dir,
            vec![existing_fluid_dir.clone()],
            Duration::from_millis(50),
            Duration::from_secs(2),
            fetcher.clone(),
            synth,
        );
        speaker.set_voice_assets(
            CueVoiceChoice::ParadeeFable,
            vec![ParadeeAssetSpec {
                relative_path: "paradee-v1.3-int8/acoustic.onnx".into(),
                download_url: "https://mock.local/never-called".into(),
                expected_sha256: None,
            }],
        );

        assert!(speaker.is_downloaded(CueVoiceChoice::ParadeeFable));
        let discovered = speaker
            .download_voice(CueVoiceChoice::ParadeeFable, None)
            .await
            .unwrap();
        assert_eq!(discovered, existing_fluid_dir);
        assert_eq!(fetcher.call_count(), 0);

        // Hold speaking_flag = true across the idle timeout: voice must stay loaded.
        speaker.set_speaking_flag(true);
        tokio::time::sleep(Duration::from_millis(90)).await;
        assert!(speaker.loaded_memory_bytes() > 0);
        assert_eq!(speaker.state(), ParadeeVoiceState::Ready);

        // Release speaking_flag: next idle cycle unloads to 0 MB.
        speaker.set_speaking_flag(false);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(speaker.loaded_memory_bytes(), 0);
        assert_eq!(speaker.state(), ParadeeVoiceState::Idle);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn streaming_reply_barge_in_silences_remainder_until_new_reply() {
        let tmp = std::env::temp_dir().join(format!("cue-stream-barge-{}", uuid::Uuid::new_v4()));
        let paradee = ParadeeVoiceSpeaker::with_backends(
            tmp.join("empty"),
            Vec::new(),
            Duration::from_secs(30),
            Duration::from_secs(6),
            Arc::new(MockFetcher::new(HashMap::new())),
            Arc::new(MockParadeeSynth::new(Vec::new(), Duration::ZERO)),
        );
        let pcm_out = Arc::new(MockPcmOutput::instant());
        let sys = Arc::new(MockSystemFallback::new());
        let player =
            DarianTtsPlayer::with_components(paradee, pcm_out, sys.clone(), Duration::from_secs(8));

        let first = player
            .speak_streaming_snapshot(
                "First sentence is complete. Second part",
                CueVoiceChoice::System,
                ReplyVoiceSpeed::Normal,
            )
            .await;
        assert_eq!(first.sentences_spoken, 1);

        // User interrupts mid-reply.
        player.give_way();

        // Further streaming tokens of the interrupted reply stay silent.
        let ignored = player
            .finish_streaming_reply(
                "First sentence is complete. Second part finishes here.",
                CueVoiceChoice::System,
                ReplyVoiceSpeed::Normal,
            )
            .await;
        assert!(ignored.was_cancelled);
        assert_eq!(ignored.sentences_spoken, 0);
        assert_eq!(sys.spoken.lock().unwrap().len(), 1);

        // A brand new reply speaks normally again.
        let fresh = player
            .speak(
                "Starting a fresh reply.",
                CueVoiceChoice::System,
                ReplyVoiceSpeed::Normal,
            )
            .await;
        assert!(!fresh.was_cancelled);
        assert_eq!(fresh.sentences_spoken, 1);
        assert_eq!(sys.spoken.lock().unwrap().len(), 2);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn darian_helper_binary_discovery_and_24k_pcm_synthesis() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = std::env::temp_dir().join(format!("cue-darian-bin-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();
        let helper = tmp.join("darian-clear");
        // Emit 16 bytes of raw 24 kHz Int16 LE PCM when called with `--raw -- <text>`.
        // Use POSIX octal escapes (\000\020) so Ubuntu's dash /bin/sh emits binary bytes instead of literal \x escapes.
        std::fs::write(
            &helper,
            "#!/bin/sh\nprintf '\\000\\020\\000\\020\\000\\020\\000\\020\\000\\020\\000\\020\\000\\020\\000\\020'\n",
        )
        .unwrap();
        let mut perms = std::fs::metadata(&helper).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&helper, perms).unwrap();

        let paradee = ParadeeVoiceSpeaker::with_backends(
            tmp.join("empty"),
            Vec::new(),
            Duration::from_secs(30),
            Duration::from_secs(6),
            Arc::new(MockFetcher::new(HashMap::new())),
            Arc::new(MockParadeeSynth::new(Vec::new(), Duration::ZERO)),
        );
        let pcm_out = Arc::new(MockPcmOutput::instant());
        let sys = Arc::new(MockSystemFallback::new());
        let player = DarianTtsPlayer::with_components(
            paradee,
            pcm_out.clone(),
            sys.clone(),
            Duration::from_secs(4),
        );
        player.set_helper_search_dirs(vec![tmp.clone()]);

        assert!(player.is_installed(CueVoiceChoice::DarianClear));
        let outcome = player
            .speak(
                "Hello from Darian.",
                CueVoiceChoice::DarianClear,
                ReplyVoiceSpeed::Normal,
            )
            .await;
        assert_eq!(
            outcome.engine_used,
            ReplyVoiceEngine::Darian(CueVoiceChoice::DarianClear)
        );
        assert!(!outcome.fell_back_to_system);
        assert_eq!(outcome.sentences_spoken, 1);
        assert_eq!(pcm_out.played_chunks.lock().unwrap().len(), 1);
        assert_eq!(pcm_out.played_chunks.lock().unwrap()[0].len(), 16);
        assert!(sys.spoken.lock().unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn discovers_fluidaudio_coreml_paradee_bundle() {
        let tmp =
            std::env::temp_dir().join(format!("cue-audio-paradee-coreml-{}", uuid::Uuid::new_v4()));
        for rel in [
            "paradee-8m-coreml/v1.3/int8/ParadeeAcoustic.mlmodelc/coremldata.bin",
            "paradee-8m-coreml/v1.3/int8/vocab.json",
            "paradee-8m-coreml/v1.3/g2p/paradee_g2p.json",
            "kokoro/us_lexicon_cache.json",
        ] {
            let p = tmp.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"coreml").unwrap();
        }
        let assets = paradee_assets_for_voice(CueVoiceChoice::ParadeeHeart);
        assert!(is_paradee_voice_downloaded_in(
            CueVoiceChoice::ParadeeHeart,
            &tmp,
            &assets
        ));
        assert!(!is_paradee_voice_downloaded_in(
            CueVoiceChoice::ParadeeIsabella,
            &tmp,
            &paradee_assets_for_voice(CueVoiceChoice::ParadeeIsabella)
        ));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn http_voice_asset_fetcher_rejects_remote_plaintext_http() {
        let fetcher = HttpVoiceAssetFetcher::new();
        let err = fetcher
            .fetch("http://example.com/voice.bin", Arc::new(|_, _| {}))
            .await
            .unwrap_err();
        assert!(matches!(err, TtsError::SynthesisFailed(_)));
    }

    #[tokio::test]
    async fn paradee_download_rejects_path_traversal_asset_spec() {
        let tmp =
            std::env::temp_dir().join(format!("cue-audio-paradee-trav-{}", uuid::Uuid::new_v4()));
        let speaker = ParadeeVoiceSpeaker::with_backends(
            tmp.clone(),
            Vec::new(),
            Duration::from_millis(60),
            Duration::from_secs(2),
            Arc::new(HttpVoiceAssetFetcher::new()),
            Arc::new(LocalParadeeCliSynthesizer),
        );
        speaker.set_voice_assets(
            CueVoiceChoice::ParadeeHeart,
            vec![ParadeeAssetSpec {
                relative_path: "../escaped.bin".to_string(),
                download_url: "https://example.com/escaped.bin".to_string(),
                expected_sha256: None,
            }],
        );
        let err = speaker
            .download_voice(CueVoiceChoice::ParadeeHeart, None)
            .await
            .unwrap_err();
        assert!(matches!(err, TtsError::SynthesisFailed(_)));
        assert!(!tmp.join("../escaped.bin").exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
