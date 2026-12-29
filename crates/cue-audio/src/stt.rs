//! Pluggable Speech-to-Text (STT) trait, PCM-to-WAV encoder, OpenAI Whisper HTTP client,
//! and deterministic mock provider.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;
use std::time::Duration;

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

/// Default OpenAI Whisper transcription API endpoint.
pub const DEFAULT_WHISPER_ENDPOINT: &str = "https://api.openai.com/v1/audio/transcriptions";

/// Boxed future type for object-safe async [`SttProvider`] methods.
pub type SttFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, SttError>> + Send + 'a>>;

/// Errors returned by STT encoding or transcription providers.
#[derive(Debug, Error)]
pub enum SttError {
    #[error("invalid audio input: {0}")]
    InvalidAudio(String),

    #[error("missing API key for STT provider")]
    MissingApiKey,

    #[error("HTTP request failed: {0}")]
    Http(#[from] reqwest::Error),

    #[error("STT API returned HTTP {status}: {body}")]
    ApiError { status: u16, body: String },

    #[error("failed to parse STT response: {0}")]
    ParseError(String),

    #[error("STT provider unavailable: {0}")]
    Unavailable(String),

    #[error("STT I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("STT process failed: {0}")]
    ProcessFailed(String),
}

/// Configuration for a speech-to-text transcription request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SttConfig {
    /// Model identifier (e.g. `"whisper-1"`, `"gpt-4o-mini-transcribe"`).
    pub model: String,
    /// Optional BCP-47 / ISO-639-1 language hint (e.g. `"en"`).
    pub language: Option<String>,
    /// Optional domain prompt to bias recognition vocabulary.
    pub prompt: Option<String>,
    /// Optional decoding temperature (`0.0..=1.0`).
    pub temperature: Option<f32>,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            model: "whisper-1".to_string(),
            language: None,
            prompt: None,
            temperature: None,
        }
    }
}

/// A partial or final speech-to-text transcription result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptChunk {
    /// Recognized text.
    pub text: String,
    /// `true` when this chunk represents a finalized utterance transcript.
    pub is_final: bool,
    /// Detected or requested language code, if reported by the provider.
    pub language: Option<String>,
    /// Optional provider confidence score (`0.0..=1.0`).
    pub confidence: Option<f32>,
    /// Optional audio duration in milliseconds reported by the provider.
    pub duration_ms: Option<u64>,
}

/// Encode signed 16-bit little-endian PCM samples into a complete RIFF/WAVE byte buffer.
pub fn encode_pcm16_to_wav(
    samples: &[i16],
    sample_rate: u32,
    channels: u16,
) -> Result<Vec<u8>, SttError> {
    if sample_rate == 0 || channels == 0 {
        return Err(SttError::InvalidAudio(
            "sample_rate and channels must be non-zero".into(),
        ));
    }
    let data_len = samples
        .len()
        .checked_mul(2)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| {
            SttError::InvalidAudio("PCM payload exceeds WAV 32-bit size limit".into())
        })?;
    let riff_chunk_size = 36u32
        .checked_add(data_len)
        .ok_or_else(|| SttError::InvalidAudio("WAV file exceeds 4 GiB limit".into()))?;

    let bits_per_sample: u16 = 16;
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * u32::from(block_align);

    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_chunk_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    // `fmt ` subchunk (16 bytes for PCM)
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = 1 (PCM)
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());

    // `data` subchunk
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }

    Ok(out)
}

/// Pluggable asynchronous Speech-to-Text provider interface.
pub trait SttProvider: Send + Sync {
    /// Human-readable provider identifier.
    fn name(&self) -> &str;

    /// Transcribe an already-encoded WAV payload.
    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: &'a [u8],
        config: &'a SttConfig,
    ) -> SttFuture<'a, TranscriptChunk>;

    /// Encode signed 16-bit PCM samples as WAV and transcribe them.
    fn transcribe_pcm<'a>(
        &'a self,
        samples: &'a [i16],
        sample_rate: u32,
        channels: u16,
        config: &'a SttConfig,
    ) -> SttFuture<'a, TranscriptChunk> {
        Box::pin(async move {
            let wav = encode_pcm16_to_wav(samples, sample_rate, channels)?;
            self.transcribe_wav(&wav, config).await
        })
    }
}

/// HTTP client implementation of [`SttProvider`] targeting OpenAI Whisper-compatible endpoints.
#[derive(Clone)]
pub struct WhisperApiStt {
    endpoint: String,
    api_key: String,
    client: reqwest::Client,
}

impl std::fmt::Debug for WhisperApiStt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperApiStt")
            .field("endpoint", &"[REDACTED]")
            .field("api_key", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Deserialize)]
struct WhisperJsonResponse {
    #[serde(default)]
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    duration: Option<f64>,
}

/// Maximum time to wait for a cloud Whisper transcription response.
const WHISPER_API_TIMEOUT: Duration = Duration::from_secs(60);
/// Maximum time allowed to establish the TLS/HTTP connection to the STT endpoint.
const WHISPER_API_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

impl WhisperApiStt {
    /// Create a Whisper STT client using the default OpenAI endpoint.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::with_endpoint(DEFAULT_WHISPER_ENDPOINT, api_key)
    }

    /// Create a Whisper-compatible STT client targeting a custom endpoint URL.
    pub fn with_endpoint(endpoint: impl Into<String>, api_key: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(WHISPER_API_CONNECT_TIMEOUT)
            .timeout(WHISPER_API_TIMEOUT)
            .redirect(crate::https_or_loopback_redirect_policy(5))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            endpoint: endpoint.into(),
            api_key: api_key.into(),
            client,
        }
    }

    /// Configured endpoint URL.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Build an RFC 2046 `multipart/form-data` request body for Whisper-compatible APIs.
    pub fn build_multipart_body(boundary: &str, wav_bytes: &[u8], config: &SttConfig) -> Vec<u8> {
        let mut body = Vec::with_capacity(wav_bytes.len() + 512);

        // File field: audio.wav
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            b"Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n",
        );
        body.extend_from_slice(b"Content-Type: audio/wav\r\n\r\n");
        body.extend_from_slice(wav_bytes);
        body.extend_from_slice(b"\r\n");

        // Model field
        append_text_part(&mut body, boundary, "model", &config.model);

        // Optional fields
        if let Some(ref lang) = config.language {
            append_text_part(&mut body, boundary, "language", lang);
        }
        if let Some(ref prompt) = config.prompt {
            append_text_part(&mut body, boundary, "prompt", prompt);
        }
        if let Some(temp) = config.temperature {
            append_text_part(&mut body, boundary, "temperature", &format!("{temp}"));
        }

        // Closing boundary
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        body
    }
}

fn append_text_part(body: &mut Vec<u8>, boundary: &str, name: &str, value: &str) {
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
    );
    body.extend_from_slice(value.as_bytes());
    body.extend_from_slice(b"\r\n");
}

impl SttProvider for WhisperApiStt {
    fn name(&self) -> &str {
        "whisper-api"
    }

    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: &'a [u8],
        config: &'a SttConfig,
    ) -> SttFuture<'a, TranscriptChunk> {
        Box::pin(async move {
            let api_key = self.api_key.trim();
            if api_key.is_empty() {
                return Err(SttError::MissingApiKey);
            }
            if wav_bytes.is_empty() {
                return Err(SttError::InvalidAudio("WAV payload is empty".into()));
            }

            let endpoint_url = crate::validate_https_or_loopback_url(&self.endpoint)
                .map_err(SttError::Unavailable)?;

            let boundary = format!("----AereCueBoundary{}", Uuid::new_v4().simple());
            let body = Self::build_multipart_body(&boundary, wav_bytes, config);

            let mut response = self
                .client
                .post(endpoint_url)
                .header(AUTHORIZATION, format!("Bearer {api_key}"))
                .header(
                    CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(body)
                .send()
                .await?;

            let status = response.status();
            const MAX_STT_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
            let mut raw_bytes = Vec::new();
            while let Some(chunk) = response.chunk().await? {
                if raw_bytes.len().saturating_add(chunk.len()) > MAX_STT_RESPONSE_BYTES {
                    return Err(SttError::ParseError(format!(
                        "STT response exceeded {MAX_STT_RESPONSE_BYTES} byte limit"
                    )));
                }
                raw_bytes.extend_from_slice(&chunk);
            }
            let raw_text = String::from_utf8_lossy(&raw_bytes).into_owned();
            if !status.is_success() {
                return Err(SttError::ApiError {
                    status: status.as_u16(),
                    body: raw_text,
                });
            }

            let parsed: WhisperJsonResponse = serde_json::from_str(&raw_text)
                .map_err(|e| SttError::ParseError(format!("{e}: {raw_text}")))?;

            Ok(TranscriptChunk {
                text: parsed.text,
                is_final: true,
                language: parsed.language.or_else(|| config.language.clone()),
                confidence: None,
                duration_ms: parsed.duration.map(|secs| (secs * 1000.0).round() as u64),
            })
        })
    }
}

/// Deterministic in-memory [`SttProvider`] for unit and integration tests.
#[derive(Debug, Default)]
pub struct MockSttProvider {
    responses: Mutex<VecDeque<TranscriptChunk>>,
    recorded_wav_sizes: Mutex<Vec<usize>>,
}

impl MockSttProvider {
    /// Create a mock STT provider that returns the queued chunks in FIFO order.
    pub fn with_responses(responses: Vec<TranscriptChunk>) -> Self {
        Self {
            responses: Mutex::new(responses.into()),
            recorded_wav_sizes: Mutex::new(Vec::new()),
        }
    }

    /// Return the byte sizes of all WAV payloads passed to this mock.
    pub fn recorded_wav_sizes(&self) -> Vec<usize> {
        self.recorded_wav_sizes
            .lock()
            .expect("MockSttProvider mutex poisoned")
            .clone()
    }
}

impl SttProvider for MockSttProvider {
    fn name(&self) -> &str {
        "mock-stt"
    }

    fn transcribe_wav<'a>(
        &'a self,
        wav_bytes: &'a [u8],
        config: &'a SttConfig,
    ) -> SttFuture<'a, TranscriptChunk> {
        Box::pin(async move {
            if wav_bytes.is_empty() {
                return Err(SttError::InvalidAudio("empty WAV".into()));
            }
            self.recorded_wav_sizes
                .lock()
                .expect("MockSttProvider mutex poisoned")
                .push(wav_bytes.len());

            let next = self
                .responses
                .lock()
                .expect("MockSttProvider mutex poisoned")
                .pop_front();

            Ok(next.unwrap_or_else(|| TranscriptChunk {
                text: String::new(),
                is_final: true,
                language: config.language.clone(),
                confidence: Some(1.0),
                duration_ms: None,
            }))
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn whisper_debug_redacts_credentials() {
        let client = super::WhisperApiStt::with_endpoint(
            "https://example.test/?token=endpoint-secret",
            "whisper-secret-key",
        );
        let output = format!("{client:?}");
        assert!(!output.contains("whisper-secret-key"));
        assert!(!output.contains("endpoint-secret"));
        assert!(output.contains("[REDACTED]"));
    }

    use super::*;
    use crate::cues::parse_wav_header;

    #[test]
    fn encode_pcm16_to_wav_round_trips_with_parser() {
        let samples = vec![0i16; 1600]; // 100ms at 16kHz mono
        let wav = encode_pcm16_to_wav(&samples, 16_000, 1).unwrap();
        assert_eq!(wav.len(), 44 + 3200);

        let info = parse_wav_header(&wav).unwrap();
        assert_eq!(info.audio_format, 1);
        assert_eq!(info.channels, 1);
        assert_eq!(info.sample_rate, 16_000);
        assert_eq!(info.bits_per_sample, 16);
        assert_eq!(info.data_bytes, 3200);
        assert_eq!(info.duration_ms, 100);
    }

    #[test]
    fn whisper_multipart_body_contains_audio_and_fields() {
        let wav = encode_pcm16_to_wav(&[1, -2, 3, -4], 16_000, 1).unwrap();
        let cfg = SttConfig {
            model: "whisper-1".into(),
            language: Some("en".into()),
            prompt: Some("Aere Cue".into()),
            temperature: Some(0.0),
        };
        let body = WhisperApiStt::build_multipart_body("TESTBOUNDARY", &wav, &cfg);
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("--TESTBOUNDARY\r\n"));
        assert!(text.contains("name=\"file\"; filename=\"audio.wav\""));
        assert!(text.contains("Content-Type: audio/wav"));
        assert!(text.contains("name=\"model\"\r\n\r\nwhisper-1"));
        assert!(text.contains("name=\"language\"\r\n\r\nen"));
        assert!(text.contains("name=\"prompt\"\r\n\r\nAere Cue"));
        assert!(text.contains("--TESTBOUNDARY--\r\n"));
    }

    #[tokio::test]
    async fn mock_stt_provider_transcribes_pcm() {
        let provider = MockSttProvider::with_responses(vec![TranscriptChunk {
            text: "open calendar".into(),
            is_final: true,
            language: Some("en".into()),
            confidence: Some(0.98),
            duration_ms: Some(100),
        }]);
        let pcm = vec![100i16; 1600];
        let chunk = provider
            .transcribe_pcm(&pcm, 16_000, 1, &SttConfig::default())
            .await
            .unwrap();
        assert_eq!(chunk.text, "open calendar");
        assert!(chunk.is_final);
        assert_eq!(provider.recorded_wav_sizes(), vec![44 + 3200]);
    }

    #[tokio::test]
    async fn whisper_client_rejects_empty_api_key() {
        let client = WhisperApiStt::new("");
        let wav = encode_pcm16_to_wav(&[0; 160], 16_000, 1).unwrap();
        let err = client
            .transcribe_wav(&wav, &SttConfig::default())
            .await
            .unwrap_err();
        assert!(matches!(err, SttError::MissingApiKey));
    }

    /// Spawn a one-shot HTTP server that replies with `status_line` and `body`, returning the
    /// endpoint URL and a handle yielding the raw request headers received.
    fn spawn_one_shot_http_server(
        status_line: &'static str,
        body: &'static str,
    ) -> (String, std::thread::JoinHandle<String>) {
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let mut headers_end = None;
            while headers_end.is_none() {
                let n = match stream.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                raw.extend_from_slice(&buf[..n]);
                headers_end = raw.windows(4).position(|w| w == b"\r\n\r\n");
            }
            let Some(pos) = headers_end else {
                return String::new();
            };
            let headers = String::from_utf8_lossy(&raw[..pos]).to_string();
            let content_length = headers
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    if name.eq_ignore_ascii_case("content-length") {
                        value.trim().parse::<usize>().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            while raw.len() < pos + 4 + content_length {
                let n = match stream.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                raw.extend_from_slice(&buf[..n]);
            }
            let response = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
            headers
        });
        (format!("http://{addr}/v1/audio/transcriptions"), handle)
    }

    #[tokio::test]
    async fn whisper_client_trims_api_key_and_handles_missing_text_field() {
        let (endpoint, server) = spawn_one_shot_http_server("200 OK", "{}");
        let client = WhisperApiStt::with_endpoint(endpoint, "  sk-test-key  ");
        let wav = encode_pcm16_to_wav(&[0; 160], 16_000, 1).unwrap();
        let cfg = SttConfig {
            language: Some("en".into()),
            ..SttConfig::default()
        };
        let chunk = client.transcribe_wav(&wav, &cfg).await.unwrap();
        assert_eq!(chunk.text, "");
        assert!(chunk.is_final);
        assert_eq!(chunk.language.as_deref(), Some("en"));

        let headers = server.join().unwrap().to_ascii_lowercase();
        assert!(
            headers.contains("\r\nauthorization: bearer sk-test-key\r\n"),
            "unexpected headers: {headers}"
        );
        assert!(headers.contains("multipart/form-data; boundary=----aerecueboundary"));
    }

    #[tokio::test]
    async fn whisper_client_parses_text_language_and_duration() {
        let (endpoint, server) = spawn_one_shot_http_server(
            "200 OK",
            r#"{"text":"open calendar","language":"en","duration":1.25}"#,
        );
        let client = WhisperApiStt::with_endpoint(endpoint, "sk-key");
        let chunk = client
            .transcribe_pcm(&[12i16; 320], 16_000, 1, &SttConfig::default())
            .await
            .unwrap();
        assert_eq!(chunk.text, "open calendar");
        assert_eq!(chunk.language.as_deref(), Some("en"));
        assert_eq!(chunk.duration_ms, Some(1_250));
        let _ = server.join().unwrap();
    }

    #[tokio::test]
    async fn whisper_client_maps_http_failure_to_api_error() {
        let (endpoint, server) =
            spawn_one_shot_http_server("500 Internal Server Error", r#"{"error":"boom"}"#);
        let client = WhisperApiStt::with_endpoint(endpoint, "sk-key");
        let wav = encode_pcm16_to_wav(&[0; 160], 16_000, 1).unwrap();
        let err = client
            .transcribe_wav(&wav, &SttConfig::default())
            .await
            .unwrap_err();
        match err {
            SttError::ApiError { status, body } => {
                assert_eq!(status, 500);
                assert!(body.contains("boom"));
            }
            other => panic!("expected ApiError, got {other:?}"),
        }
        let _ = server.join().unwrap();
    }

    #[tokio::test]
    async fn whisper_client_rejects_remote_plaintext_http_endpoint() {
        let client = WhisperApiStt::with_endpoint("http://example.com/v1/audio", "sk-key");
        let wav = encode_pcm16_to_wav(&[0; 160], 16_000, 1).unwrap();
        let err = client
            .transcribe_wav(&wav, &SttConfig::default())
            .await
            .unwrap_err();
        assert!(matches!(err, SttError::Unavailable(_)));
    }
}
