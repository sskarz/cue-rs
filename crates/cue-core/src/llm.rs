//! Async streaming LLM client (`LlmClient`) with SSE parsing for OpenRouter,
//! Anthropic Messages, OpenAI Chat Completions, and custom/local OpenAI-compatible
//! endpoints (Ollama, vLLM, LM Studio, LiteLLM, Gemini compatibility).
//!
//! Includes provider-specific request formatting (auth headers, vision content
//! blocks, reasoning-model token limits, tool-call history), retry with backoff
//! for 429/5xx/network failures, friendly user-facing errors, non-stream JSON
//! fallbacks, and strict-yet-forgiving JSON action extraction.

use std::collections::{HashMap, VecDeque};
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use base64::Engine as _;
use futures::stream::{self, Stream, StreamExt};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tracing::{debug, warn};
use url::Url;

use crate::acp::{AcpAgentKind, AcpClient, AcpError};
use crate::diagnostics;
use crate::spending::TokenUsage;

const OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/chat/completions";
const OPENAI_URL: &str = "https://api.openai.com/v1/chat/completions";
const ANTHROPIC_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const DEFAULT_MAX_RETRIES: u32 = 3;
const DEFAULT_INITIAL_BACKOFF: Duration = Duration::from_millis(500);
const DEFAULT_MAX_BACKOFF: Duration = Duration::from_secs(8);
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(90);
const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);
const MAX_ERROR_DETAIL_CHARS: usize = 600;
const MAX_RAW_SAMPLE_BYTES: usize = 512 * 1024;

/// Rolling per-model TTFT sample window size.
pub const TTFT_WINDOW_SIZE: usize = 15;
/// Minimum samples required before switching from [`DEFAULT_HEDGE_DELAY`] to `3 * median`.
pub const TTFT_MIN_SAMPLES: usize = 3;
/// Default hedge trigger delay before [`TTFT_MIN_SAMPLES`] observations exist for a model.
pub const DEFAULT_HEDGE_DELAY: Duration = Duration::from_secs(8);
/// Lower bound for adaptive hedged TTFT retry delay.
pub const MIN_HEDGE_DELAY: Duration = Duration::from_secs(5);
/// Upper bound for adaptive hedged TTFT retry delay.
pub const MAX_HEDGE_DELAY: Duration = Duration::from_secs(20);
/// Multiplier applied to the rolling median TTFT when computing the hedge trigger delay.
pub const HEDGE_MULTIPLIER: u32 = 3;

/// Boxed async stream of [`StreamEvent`]s returned by [`LlmClient::stream_chat`].
pub type LlmEventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, LlmError>> + Send>>;

/// Errors returned by [`LlmClient`] and SSE parsers.
#[derive(Debug, Error)]
pub enum LlmError {
    #[error("HTTP request error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("JSON parse/serialize error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{message}")]
    ApiError { status: u16, message: String },
    #[error("missing API key for provider {0}")]
    MissingApiKey(&'static str),
    #[error("invalid API key for provider {provider}: {reason}")]
    InvalidApiKey {
        provider: &'static str,
        reason: String,
    },
    #[error("invalid custom endpoint URL '{0}'")]
    InvalidEndpoint(String),
    #[error("invalid LLM request: {0}")]
    InvalidRequest(String),
    #[error("network error contacting {provider}: {message}")]
    Network {
        provider: &'static str,
        message: String,
    },
    #[error("timed out waiting for {provider} after {timeout_ms}ms ({stage})")]
    Timeout {
        provider: &'static str,
        timeout_ms: u128,
        stage: &'static str,
    },
    #[error("empty response from {provider}: {detail}")]
    EmptyResponse {
        provider: &'static str,
        detail: String,
    },
    #[error("malformed {provider} payload: {reason} (near {snippet:?})")]
    MalformedStream {
        provider: &'static str,
        reason: String,
        snippet: String,
    },
    #[error("model response did not contain valid JSON: {0}")]
    InvalidJson(String),
    #[error("ACP agent error: {0}")]
    Acp(#[from] AcpError),
}

/// Supported LLM API providers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LlmProvider {
    OpenRouter,
    Anthropic,
    OpenAi,
    /// OpenAI-compatible endpoint (e.g. Ollama, vLLM, LM Studio, LiteLLM).
    Custom {
        base_url: String,
    },
    /// Local subscription CLI agent via Agent Client Protocol (ACP) / JSON-RPC stdio.
    Acp {
        agent: AcpAgentKind,
    },
}

impl LlmProvider {
    pub fn label(&self) -> &'static str {
        match self {
            LlmProvider::OpenRouter => "openrouter",
            LlmProvider::Anthropic => "anthropic",
            LlmProvider::OpenAi => "openai",
            LlmProvider::Custom { .. } => "custom",
            LlmProvider::Acp { agent } => agent.id(),
        }
    }

    /// Human-readable provider name used in user-facing error messages.
    pub fn display_name(&self) -> &'static str {
        match self {
            LlmProvider::OpenRouter => "OpenRouter",
            LlmProvider::Anthropic => "Anthropic",
            LlmProvider::OpenAi => "OpenAI",
            LlmProvider::Custom { .. } => "custom OpenAI-compatible endpoint",
            LlmProvider::Acp { agent } => agent.display_name(),
        }
    }

    /// Returns `true` when this provider runs through a local ACP subscription agent.
    pub fn is_acp(&self) -> bool {
        matches!(self, LlmProvider::Acp { .. })
    }

    /// Resolves the full HTTP endpoint URL for this provider.
    ///
    /// Custom/local endpoints accept a bare host (`http://localhost:11434`), an
    /// `/api` Ollama URL, a `/v1` base URL, or an already-complete
    /// `/chat/completions` URL, and normalize all of them to the OpenAI-compatible
    /// chat-completions endpoint.
    pub fn endpoint_url(&self) -> Result<String, LlmError> {
        match self {
            LlmProvider::OpenRouter => Ok(OPENROUTER_URL.to_string()),
            LlmProvider::Anthropic => Ok(ANTHROPIC_URL.to_string()),
            LlmProvider::OpenAi => Ok(OPENAI_URL.to_string()),
            LlmProvider::Custom { base_url } => {
                let trimmed = base_url.trim();
                let mut parsed =
                    Url::parse(trimmed).map_err(|_| LlmError::InvalidEndpoint(base_url.clone()))?;
                if parsed.scheme() != "http" && parsed.scheme() != "https" {
                    return Err(LlmError::InvalidEndpoint(base_url.clone()));
                }
                if parsed.host_str().is_none() {
                    return Err(LlmError::InvalidEndpoint(base_url.clone()));
                }
                let path = parsed.path().trim_end_matches('/');
                let lower_path = path.to_ascii_lowercase();
                let normalized = if path.is_empty() || path == "/" {
                    "/v1/chat/completions".to_string()
                } else if lower_path.ends_with("/chat/completions") {
                    path.to_string()
                } else if lower_path == "/api" || lower_path == "/api/chat" {
                    // Ollama native path -> OpenAI-compatible endpoint.
                    "/v1/chat/completions".to_string()
                } else {
                    // `/v1`, `/v1beta/openai`, or any custom base path.
                    format!("{path}/chat/completions")
                };
                parsed.set_path(&normalized);
                Ok(parsed.to_string())
            }
            LlmProvider::Acp { agent } => Ok(format!("acp://{}", agent.id())),
        }
    }
}

/// Message role in a chat conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LlmRole {
    System,
    User,
    Assistant,
    Tool,
}

impl LlmRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            LlmRole::System => "system",
            LlmRole::User => "user",
            LlmRole::Assistant => "assistant",
            LlmRole::Tool => "tool",
        }
    }
}

/// Detects the MIME media type of raw image bytes from their magic header.
///
/// Recognizes JPEG (`FF D8 FF`), PNG (`89 50 4E 47`), WebP (`RIFF....WEBP`),
/// and GIF (`GIF87a` / `GIF89a`), falling back to `"image/png"`.
pub fn detect_image_media_type(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47]) {
        "image/png"
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        "image/gif"
    } else {
        "image/png"
    }
}

/// Base64-encoded image attachment (e.g. desktop screenshot).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageAttachment {
    pub media_type: String,
    pub base64_data: String,
}

impl ImageAttachment {
    /// Encodes raw image bytes (e.g. PNG/JPEG) to base64 with an explicit media type.
    pub fn from_bytes(media_type: impl Into<String>, bytes: &[u8]) -> Self {
        Self {
            media_type: media_type.into(),
            base64_data: base64::engine::general_purpose::STANDARD.encode(bytes),
        }
    }

    /// Encodes raw image bytes to base64 and auto-detects JPEG (`FF D8 FF`) vs
    /// PNG (`89 50 4E 47`) from the magic header.
    pub fn from_bytes_auto(bytes: &[u8]) -> Self {
        Self::from_bytes(detect_image_media_type(bytes), bytes)
    }
}

/// A resolved model tool call stored in assistant history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmToolCall {
    #[serde(default)]
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub arguments: String,
}

impl LlmToolCall {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    /// Parses the arguments string as JSON (recovering fenced/trailing-comma JSON).
    pub fn parsed_arguments(&self) -> Result<Value, LlmError> {
        parse_tool_call_arguments(&self.arguments)
    }
}

/// Single conversation message with optional image attachments and tool history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmMessage {
    pub role: LlmRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageAttachment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<LlmToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl LlmMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::System,
            content: content.into(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::User,
            content: content.into(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::Assistant,
            content: content.into(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// Assistant turn that requested one or more tool calls (for multi-step history).
    pub fn assistant_with_tool_calls(
        content: impl Into<String>,
        tool_calls: Vec<LlmToolCall>,
    ) -> Self {
        Self {
            role: LlmRole::Assistant,
            content: content.into(),
            images: Vec::new(),
            tool_calls,
            tool_call_id: None,
        }
    }

    /// Tool result message answering a previous assistant tool call.
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::Tool,
            content: content.into(),
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
        }
    }

    pub fn with_image(mut self, image: ImageAttachment) -> Self {
        self.images.push(image);
        self
    }

    pub fn with_images(mut self, images: impl IntoIterator<Item = ImageAttachment>) -> Self {
        self.images.extend(images);
        self
    }

    pub fn with_tool_call_id(mut self, id: impl Into<String>) -> Self {
        self.tool_call_id = Some(id.into());
        self
    }
}

/// Request payload for [`LlmClient::stream_chat`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmRequest {
    pub model: String,
    pub messages: Vec<LlmMessage>,
    pub max_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// When `true`, requests structured JSON object output
    /// (`response_format: {"type": "json_object"}`) on providers/models that support it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub json_mode: bool,
}

impl LlmRequest {
    pub fn new(model: impl Into<String>, messages: Vec<LlmMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            max_tokens: 4096,
            temperature: None,
            json_mode: false,
        }
    }

    /// Sets the maximum number of output tokens for this request (e.g. `2048` for
    /// desktop planner JSON turns).
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Sets the sampling temperature for this request.
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Enables or disables structured JSON object output
    /// (`response_format: {"type": "json_object"}`) on supported providers/models.
    pub fn with_json_mode(mut self, json_mode: bool) -> Self {
        self.json_mode = json_mode;
        self
    }
}

/// Normalized streaming event emitted by all supported LLM providers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum StreamEvent {
    /// Incremental assistant text token(s).
    TextDelta(String),
    /// Incremental tool call fragment.
    ToolCallDelta {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        index: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        arguments_delta: String,
    },
    /// Token usage update reported by the provider.
    Usage(TokenUsage),
    /// Stream completed cleanly.
    Done {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stop_reason: Option<String>,
    },
}

/// Raw Server-Sent Event frame emitted by [`SseParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawSseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Stateful, chunk-boundary-safe Server-Sent Events (SSE) parser.
///
/// Buffers raw bytes until a full line is available, so multi-byte UTF-8
/// characters split across network chunks are decoded correctly, and handles
/// `\n`, `\r\n`, and `\r` line endings, multi-line `data:` fields, comments,
/// and events split mid-frame.
#[derive(Debug, Default)]
pub struct SseParser {
    byte_buf: Vec<u8>,
    current_event: Option<String>,
    data_lines: Vec<String>,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds an arbitrary byte slice (potentially split mid-line, mid-UTF-8
    /// character, or mid-event) and returns any complete [`RawSseEvent`]s produced.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Vec<RawSseEvent> {
        self.byte_buf.extend_from_slice(chunk);
        self.drain_lines()
    }

    /// Feeds a UTF-8 string chunk and returns any complete [`RawSseEvent`]s produced.
    pub fn push_str(&mut self, chunk: &str) -> Vec<RawSseEvent> {
        self.push_bytes(chunk.as_bytes())
    }

    /// Flushes any trailing buffered line/event at EOF.
    pub fn finish(&mut self) -> Vec<RawSseEvent> {
        let mut events = self.drain_lines();
        if !self.byte_buf.is_empty() {
            let tail = std::mem::take(&mut self.byte_buf);
            let line = String::from_utf8_lossy(&tail);
            let line = line.trim_end_matches('\r');
            if let Some(ev) = self.process_line(line) {
                events.push(ev);
            }
        }
        if let Some(ev) = self.flush_event() {
            events.push(ev);
        }
        events
    }

    fn drain_lines(&mut self) -> Vec<RawSseEvent> {
        let mut events = Vec::new();
        while let Some(pos) = self
            .byte_buf
            .iter()
            .position(|b| *b == b'\n' || *b == b'\r')
        {
            // A trailing lone '\r' at the end of the buffer may be the first half of
            // a \r\n pair split across chunks: wait for the next chunk.
            if self.byte_buf[pos] == b'\r' && pos + 1 == self.byte_buf.len() {
                break;
            }
            let mut line_bytes: Vec<u8> = self.byte_buf.drain(..=pos).collect();
            let terminator = line_bytes.pop();
            if terminator == Some(b'\r') && self.byte_buf.first() == Some(&b'\n') {
                self.byte_buf.remove(0);
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            if let Some(ev) = self.process_line(&line) {
                events.push(ev);
            }
        }
        events
    }

    fn process_line(&mut self, line: &str) -> Option<RawSseEvent> {
        if line.is_empty() {
            return self.flush_event();
        }
        if line.starts_with(':') {
            // SSE comment / keep-alive ping
            return None;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            self.current_event = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("data:") {
            let value = rest.strip_prefix(' ').unwrap_or(rest);
            self.data_lines.push(value.to_string());
        }
        None
    }

    fn flush_event(&mut self) -> Option<RawSseEvent> {
        if self.data_lines.is_empty() {
            self.current_event = None;
            return None;
        }
        let data = self.data_lines.join("\n");
        self.data_lines.clear();
        let event = self.current_event.take();
        Some(RawSseEvent { event, data })
    }
}

fn truncate_chars(input: &str, max_chars: usize) -> String {
    if input.chars().count() <= max_chars {
        return input.to_string();
    }
    let mut out: String = input.chars().take(max_chars).collect();
    out.push('…');
    out
}

fn parse_json_payload(provider: &'static str, data: &str) -> Result<Value, LlmError> {
    serde_json::from_str(data).map_err(|err| LlmError::MalformedStream {
        provider,
        reason: err.to_string(),
        snippet: truncate_chars(data.trim(), 160),
    })
}

fn extract_u64(obj: &serde_json::Map<String, Value>, key: &str) -> Option<u64> {
    obj.get(key).and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
    })
}

fn extract_u16(value: Option<&Value>) -> Option<u16> {
    value.and_then(|v| {
        v.as_u64()
            .and_then(|n| u16::try_from(n).ok())
            .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u16>().ok()))
    })
}

fn extract_openai_usage(usage: &serde_json::Map<String, Value>) -> Option<TokenUsage> {
    let prompt = extract_u64(usage, "prompt_tokens")
        .or_else(|| extract_u64(usage, "input_tokens"))
        .unwrap_or(0);
    let completion = extract_u64(usage, "completion_tokens")
        .or_else(|| extract_u64(usage, "output_tokens"))
        .unwrap_or(0);
    let details = usage
        .get("prompt_tokens_details")
        .and_then(Value::as_object);
    let cache_read = details
        .and_then(|d| extract_u64(d, "cached_tokens"))
        .or_else(|| extract_u64(usage, "cache_read_input_tokens"))
        .or_else(|| extract_u64(usage, "prompt_cache_hit_tokens"))
        .or_else(|| extract_u64(usage, "cached_tokens"))
        .unwrap_or(0);
    let cache_creation = details
        .and_then(|d| {
            extract_u64(d, "cache_creation_input_tokens")
                .or_else(|| extract_u64(d, "cache_write_tokens"))
        })
        .or_else(|| extract_u64(usage, "cache_creation_input_tokens"))
        .unwrap_or(0);
    if prompt == 0 && completion == 0 && cache_read == 0 && cache_creation == 0 {
        return None;
    }
    // OpenAI/OpenRouter/DeepSeek `prompt_tokens` is inclusive of cached tokens.
    let input_tokens = prompt.max(cache_read.saturating_add(cache_creation));
    Some(TokenUsage {
        input_tokens,
        output_tokens: completion,
        cache_read_tokens: cache_read,
        cache_creation_tokens: cache_creation,
    })
}

fn extract_anthropic_usage(usage: &serde_json::Map<String, Value>) -> Option<TokenUsage> {
    let base_input = extract_u64(usage, "input_tokens").unwrap_or(0);
    let output = extract_u64(usage, "output_tokens").unwrap_or(0);
    let cache_read = extract_u64(usage, "cache_read_input_tokens").unwrap_or(0);
    let cache_creation = extract_u64(usage, "cache_creation_input_tokens").unwrap_or(0);
    if base_input == 0 && output == 0 && cache_read == 0 && cache_creation == 0 {
        return None;
    }
    // Anthropic's `input_tokens` excludes cache reads/writes; normalize to the
    // total-prompt-token convention used by TokenUsage/pricing.
    let input_tokens = base_input
        .saturating_add(cache_read)
        .saturating_add(cache_creation);
    Some(TokenUsage {
        input_tokens,
        output_tokens: output,
        cache_read_tokens: cache_read,
        cache_creation_tokens: cache_creation,
    })
}

fn json_error_detail(value: &Value) -> Option<String> {
    if let Some(s) = value.as_str() {
        if !s.trim().is_empty() {
            return Some(s.to_string());
        }
        return None;
    }
    let obj = value.as_object()?;
    for key in ["message", "detail", "error_description", "error"] {
        if let Some(s) = obj.get(key).and_then(Value::as_str)
            && !s.trim().is_empty()
        {
            return Some(s.to_string());
        }
    }
    if let Some(err) = obj.get("error")
        && let Some(detail) = json_error_detail(err)
    {
        return Some(detail);
    }
    None
}

fn clean_detail(raw: &str) -> String {
    let mut text = raw.trim().to_string();
    if text.starts_with('<') {
        // Crude HTML/proxy error page tag stripping.
        let mut out = String::with_capacity(text.len());
        let mut in_tag = false;
        for ch in text.chars() {
            match ch {
                '<' => in_tag = true,
                '>' => in_tag = false,
                _ if !in_tag => out.push(ch),
                _ => {}
            }
        }
        text = out;
    }
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&collapsed, MAX_ERROR_DETAIL_CHARS)
}

fn extract_error_detail(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(value) = serde_json::from_str::<Value>(trimmed)
        && let Some(detail) = json_error_detail(&value)
    {
        return clean_detail(&detail);
    }
    clean_detail(trimmed)
}

fn status_from_error_type(type_str: &str) -> Option<u16> {
    let lower = type_str.to_ascii_lowercase();
    if lower.contains("rate_limit") || lower.contains("rate limit") || lower.contains("quota") {
        Some(429)
    } else if lower.contains("overloaded") {
        Some(529)
    } else if lower.contains("authentication") || lower.contains("invalid_api_key") {
        Some(401)
    } else if lower.contains("permission") {
        Some(403)
    } else if lower.contains("not_found") || lower.contains("model_not_found") {
        Some(404)
    } else if lower.contains("invalid_request") || lower.contains("invalid_model") {
        Some(400)
    } else if lower.contains("server_error") || lower.contains("api_error") {
        Some(500)
    } else {
        None
    }
}

fn friendly_api_message(provider: &str, status: u16, raw_detail: &str) -> String {
    let detail = clean_detail(raw_detail);
    let suffix = if detail.is_empty() {
        String::new()
    } else {
        format!(": {detail}")
    };
    match status {
        401 => format!(
            "Authentication failed (401) for {provider}{suffix}. Check that your {provider} API key is valid, active, and has access to this model."
        ),
        402 => format!(
            "Payment required / insufficient credits (402) for {provider}{suffix}. Add credits or switch to another provider/key."
        ),
        403 => format!(
            "Access denied (403) for {provider}{suffix}. Your API key may lack permission for this model, or your account/region is restricted."
        ),
        404 => format!(
            "Model or endpoint not found (404) for {provider}{suffix}. Verify the model ID and endpoint URL."
        ),
        408 => format!("Request timed out at {provider} (408){suffix}. Retry shortly."),
        400 | 422 => format!(
            "Invalid request (HTTP {status}) for {provider}{suffix}. Check the model ID, request parameters, and image/media types."
        ),
        429 => format!(
            "Rate limit exceeded (429) for {provider}{suffix}. Wait a moment and retry, or use a different model/API key."
        ),
        500..=599 => format!(
            "{provider} is temporarily unavailable (HTTP {status}){suffix}. This is usually transient; retry shortly."
        ),
        _ => format!("{provider} API returned HTTP {status}{suffix}"),
    }
}

fn api_error_from_value(provider: &'static str, err: &Value) -> LlmError {
    if let Some(s) = err.as_str() {
        return LlmError::ApiError {
            status: 500,
            message: friendly_api_message(provider, 500, s),
        };
    }
    let mut status = extract_u16(err.get("code"))
        .or_else(|| extract_u16(err.get("status")))
        .unwrap_or(0);
    let type_str = err
        .get("type")
        .and_then(Value::as_str)
        .or_else(|| err.get("code").and_then(Value::as_str))
        .unwrap_or("");
    if status == 0 {
        status = status_from_error_type(type_str).unwrap_or(500);
    }
    if !(400..=599).contains(&status) {
        status = status_from_error_type(type_str).unwrap_or(500);
    }
    let detail = json_error_detail(err).unwrap_or_else(|| err.to_string());
    LlmError::ApiError {
        status,
        message: friendly_api_message(provider, status, &detail),
    }
}

fn handle_error_field(provider: &'static str, value: &Value) -> Result<(), LlmError> {
    if let Some(err) = value.get("error")
        && !err.is_null()
    {
        return Err(api_error_from_value(provider, err));
    }
    Ok(())
}

fn value_to_arguments_string(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn extract_text_content(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => (!s.is_empty()).then(|| s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::String(s) => out.push_str(s),
                    Value::Object(obj) => {
                        if let Some(text) = obj.get("text").and_then(Value::as_str) {
                            out.push_str(text);
                        } else if let Some(inner) = obj.get("content")
                            && let Some(text) = extract_text_content(inner)
                        {
                            out.push_str(&text);
                        }
                    }
                    _ => {}
                }
            }
            (!out.is_empty()).then_some(out)
        }
        Value::Object(obj) => obj
            .get("text")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from),
        _ => None,
    }
}

fn push_openai_tool_call_events(delta: &Value, events: &mut Vec<StreamEvent>) {
    if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
        for (pos, call) in tool_calls.iter().enumerate() {
            let index = call
                .get("index")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .or(Some(pos as u32));
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(String::from);
            let func = call.get("function");
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(String::from);
            let arguments_delta = func
                .and_then(|f| f.get("arguments"))
                .map(value_to_arguments_string)
                .unwrap_or_default();
            if id.is_some() || name.is_some() || !arguments_delta.is_empty() {
                events.push(StreamEvent::ToolCallDelta {
                    index,
                    id,
                    name,
                    arguments_delta,
                });
            }
        }
    } else if let Some(func) = delta.get("function_call") {
        // Legacy OpenAI function_call streaming format used by some local servers.
        let name = func
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let arguments_delta = func
            .get("arguments")
            .map(value_to_arguments_string)
            .unwrap_or_default();
        if name.is_some() || !arguments_delta.is_empty() {
            events.push(StreamEvent::ToolCallDelta {
                index: Some(0),
                id: None,
                name,
                arguments_delta,
            });
        }
    }
}

/// Parses a single OpenAI / OpenRouter / Custom OpenAI-compatible SSE `data:` payload.
pub fn parse_openai_sse_event(data: &str) -> Result<Vec<StreamEvent>, LlmError> {
    parse_openai_sse_event_for("OpenAI-compatible API", data)
}

fn parse_openai_sse_event_for(
    provider: &'static str,
    data: &str,
) -> Result<Vec<StreamEvent>, LlmError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed == "[DONE]" {
        return Ok(vec![StreamEvent::Done { stop_reason: None }]);
    }

    let value = parse_json_payload(provider, trimmed)?;
    handle_error_field(provider, &value)?;
    let mut events = Vec::new();

    if let Some(usage) = value.get("usage").and_then(Value::as_object)
        && let Some(usage) = extract_openai_usage(usage)
    {
        events.push(StreamEvent::Usage(usage));
    }

    if let Some(choice) = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
    {
        if let Some(delta) = choice.get("delta") {
            if let Some(content) = delta.get("content").and_then(extract_text_content) {
                events.push(StreamEvent::TextDelta(content));
            }
            push_openai_tool_call_events(delta, &mut events);
        }
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str)
            && !reason.is_empty()
        {
            events.push(StreamEvent::Done {
                stop_reason: Some(reason.to_string()),
            });
        }
    }

    Ok(events)
}

/// Parses a non-streaming OpenAI/OpenRouter chat-completions JSON response body.
pub fn parse_openai_json_response(data: &str) -> Result<Vec<StreamEvent>, LlmError> {
    parse_openai_json_response_for("OpenAI-compatible API", data)
}

fn parse_openai_json_response_for(
    provider: &'static str,
    data: &str,
) -> Result<Vec<StreamEvent>, LlmError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Err(LlmError::EmptyResponse {
            provider,
            detail: "response body was empty".into(),
        });
    }
    let value = parse_json_payload(provider, trimmed)?;
    handle_error_field(provider, &value)?;
    let mut events = Vec::new();

    if let Some(usage) = value.get("usage").and_then(Value::as_object)
        && let Some(usage) = extract_openai_usage(usage)
    {
        events.push(StreamEvent::Usage(usage));
    }

    let choices = value
        .get("choices")
        .and_then(Value::as_array)
        .ok_or_else(|| LlmError::EmptyResponse {
            provider,
            detail: "response JSON contained no choices".into(),
        })?;
    let choice = choices.first().ok_or_else(|| LlmError::EmptyResponse {
        provider,
        detail: "response JSON contained an empty choices array".into(),
    })?;
    let message = choice
        .get("message")
        .or_else(|| choice.get("delta"))
        .ok_or_else(|| LlmError::EmptyResponse {
            provider,
            detail: "response choice contained no message".into(),
        })?;
    if let Some(content) = message.get("content").and_then(extract_text_content) {
        events.push(StreamEvent::TextDelta(content));
    }
    push_openai_tool_call_events(message, &mut events);
    let stop_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from);
    events.push(StreamEvent::Done { stop_reason });
    Ok(events)
}

/// Parses a single Anthropic Messages API SSE event (`event:` + `data:`).
pub fn parse_anthropic_sse_event(
    event_type: Option<&str>,
    data: &str,
) -> Result<Vec<StreamEvent>, LlmError> {
    parse_anthropic_sse_event_for("Anthropic", event_type, data)
}

fn parse_anthropic_sse_event_for(
    provider: &'static str,
    event_type: Option<&str>,
    data: &str,
) -> Result<Vec<StreamEvent>, LlmError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed == "[DONE]" {
        return Ok(vec![StreamEvent::Done { stop_reason: None }]);
    }
    let value = parse_json_payload(provider, trimmed)?;
    handle_error_field(provider, &value)?;
    let kind = value
        .get("type")
        .and_then(Value::as_str)
        .or(event_type)
        .unwrap_or("");

    let mut events = Vec::new();
    match kind {
        "message_start" => {
            if let Some(usage) = value
                .get("message")
                .and_then(|m| m.get("usage"))
                .and_then(Value::as_object)
                && let Some(usage) = extract_anthropic_usage(usage)
            {
                events.push(StreamEvent::Usage(usage));
            }
        }
        "content_block_start" => {
            let index = value.get("index").and_then(Value::as_u64).map(|v| v as u32);
            if let Some(block) = value.get("content_block") {
                match block.get("type").and_then(Value::as_str) {
                    Some("tool_use") => {
                        let id = block.get("id").and_then(Value::as_str).map(String::from);
                        let name = block.get("name").and_then(Value::as_str).map(String::from);
                        let arguments_delta = match block.get("input") {
                            Some(Value::Object(map)) if !map.is_empty() => {
                                serde_json::to_string(&Value::Object(map.clone()))
                                    .unwrap_or_default()
                            }
                            _ => String::new(),
                        };
                        events.push(StreamEvent::ToolCallDelta {
                            index,
                            id,
                            name,
                            arguments_delta,
                        });
                    }
                    Some("text") => {
                        if let Some(text) = block
                            .get("text")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            events.push(StreamEvent::TextDelta(text.to_string()));
                        }
                    }
                    _ => {}
                }
            }
        }
        "content_block_delta" => {
            let index = value.get("index").and_then(Value::as_u64).map(|v| v as u32);
            if let Some(delta) = value.get("delta") {
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        if let Some(text) = delta
                            .get("text")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            events.push(StreamEvent::TextDelta(text.to_string()));
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(partial) = delta
                            .get("partial_json")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            events.push(StreamEvent::ToolCallDelta {
                                index,
                                id: None,
                                name: None,
                                arguments_delta: partial.to_string(),
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        "message_delta" => {
            if let Some(usage) = value.get("usage").and_then(Value::as_object)
                && let Some(usage) = extract_anthropic_usage(usage)
            {
                events.push(StreamEvent::Usage(usage));
            }
            if let Some(stop_reason) = value
                .get("delta")
                .and_then(|d| d.get("stop_reason"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                events.push(StreamEvent::Done {
                    stop_reason: Some(stop_reason.to_string()),
                });
            }
        }
        "message_stop" => {
            events.push(StreamEvent::Done { stop_reason: None });
        }
        "error" => {
            let detail = value
                .get("error")
                .and_then(json_error_detail)
                .unwrap_or_else(|| "Anthropic stream error".to_string());
            return Err(LlmError::ApiError {
                status: 500,
                message: friendly_api_message(provider, 500, &detail),
            });
        }
        _ => {}
    }
    Ok(events)
}

/// Parses a non-streaming Anthropic Messages JSON response body.
pub fn parse_anthropic_json_response(data: &str) -> Result<Vec<StreamEvent>, LlmError> {
    parse_anthropic_json_response_for("Anthropic", data)
}

fn parse_anthropic_json_response_for(
    provider: &'static str,
    data: &str,
) -> Result<Vec<StreamEvent>, LlmError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Err(LlmError::EmptyResponse {
            provider,
            detail: "response body was empty".into(),
        });
    }
    let value = parse_json_payload(provider, trimmed)?;
    handle_error_field(provider, &value)?;
    if !value.is_object() || (!value.get("content").is_some() && value.get("stop_reason").is_none())
    {
        return Err(LlmError::EmptyResponse {
            provider,
            detail: "response JSON did not contain Anthropic message content".into(),
        });
    }
    let mut events = Vec::new();
    if let Some(usage) = value.get("usage").and_then(Value::as_object)
        && let Some(usage) = extract_anthropic_usage(usage)
    {
        events.push(StreamEvent::Usage(usage));
    }
    if let Some(blocks) = value.get("content").and_then(Value::as_array) {
        for (idx, block) in blocks.iter().enumerate() {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(text) = block
                        .get("text")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        events.push(StreamEvent::TextDelta(text.to_string()));
                    }
                }
                Some("tool_use") => {
                    let id = block.get("id").and_then(Value::as_str).map(String::from);
                    let name = block.get("name").and_then(Value::as_str).map(String::from);
                    let arguments_delta = block
                        .get("input")
                        .filter(|v| !v.is_null())
                        .map(value_to_arguments_string)
                        .unwrap_or_default();
                    events.push(StreamEvent::ToolCallDelta {
                        index: Some(idx as u32),
                        id,
                        name,
                        arguments_delta,
                    });
                }
                _ => {}
            }
        }
    }
    let stop_reason = value
        .get("stop_reason")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from);
    events.push(StreamEvent::Done { stop_reason });
    Ok(events)
}

// ---------------------------------------------------------------------------
// JSON action extraction / malformed-JSON recovery
// ---------------------------------------------------------------------------

fn find_balanced_json_end(chars: &[char], start: usize) -> Option<usize> {
    let open = chars[start];
    let close = match open {
        '{' => '}',
        '[' => ']',
        _ => return None,
    };
    let mut stack = vec![close];
    let mut in_string = false;
    let mut escaped = false;
    for (i, ch) in chars.iter().enumerate().skip(start + 1) {
        if in_string {
            if escaped {
                escaped = false;
            } else if *ch == '\\' {
                escaped = true;
            } else if *ch == '"' {
                in_string = false;
            }
            continue;
        }
        match *ch {
            '"' => in_string = true,
            '{' => stack.push('}'),
            '[' => stack.push(']'),
            '}' | ']' => {
                if stack.last().copied() == Some(*ch) {
                    stack.pop();
                    if stack.is_empty() {
                        return Some(i);
                    }
                } else {
                    return None;
                }
            }
            _ => {}
        }
    }
    None
}

/// Best-effort repairs for common LLM JSON mistakes: smart double quotes and
/// trailing commas before a closing brace/bracket (outside string literals).
fn repair_json_text(input: &str) -> String {
    let replaced = input
        .chars()
        .map(|ch| match ch {
            '\u{201c}' | '\u{201d}' | '\u{201e}' => '"',
            other => other,
        })
        .collect::<Vec<_>>();
    let mut out = String::with_capacity(input.len());
    let mut in_string = false;
    let mut escaped = false;
    for (i, ch) in replaced.iter().enumerate() {
        if in_string {
            out.push(*ch);
            if escaped {
                escaped = false;
            } else if *ch == '\\' {
                escaped = true;
            } else if *ch == '"' {
                in_string = false;
            }
            continue;
        }
        if *ch == '"' {
            in_string = true;
            out.push(*ch);
            continue;
        }
        if *ch == ',' {
            let mut j = i + 1;
            while j < replaced.len() && replaced[j].is_whitespace() {
                j += 1;
            }
            if matches!(replaced.get(j), Some('}') | Some(']')) {
                continue;
            }
        }
        out.push(*ch);
    }
    out
}

fn try_parse_json_candidate(candidate: &str, allow_repair: bool) -> Option<Value> {
    if let Ok(value) = serde_json::from_str::<Value>(candidate) {
        return Some(value);
    }
    if allow_repair {
        let repaired = repair_json_text(candidate);
        if let Ok(value) = serde_json::from_str::<Value>(&repaired) {
            return Some(value);
        }
    }
    None
}

/// Extracts the first valid JSON value (object or array) from a model response,
/// tolerating markdown fences, leading/trailing prose, smart quotes, and
/// trailing commas.
pub fn extract_json_value(raw: &str) -> Option<Value> {
    let trimmed = raw.trim().trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(value) = try_parse_json_candidate(trimmed, true) {
        return Some(value);
    }
    // Strip markdown fences if the payload is a fenced block (possibly array).
    if let Some(fence_start) = trimmed.find("```") {
        let after_open = &trimmed[fence_start + 3..];
        let body = match after_open.find('\n') {
            Some(nl) => &after_open[nl + 1..],
            None => after_open,
        };
        let fenced = body.split("```").next().unwrap_or(body).trim();
        if let Some(value) = try_parse_json_candidate(fenced, true) {
            return Some(value);
        }
    }
    let chars: Vec<char> = trimmed.chars().collect();
    for start in 0..chars.len() {
        if chars[start] != '{' && chars[start] != '[' {
            continue;
        }
        let Some(end) = find_balanced_json_end(&chars, start) else {
            continue;
        };
        let candidate: String = chars[start..=end].iter().collect();
        if let Some(value) = try_parse_json_candidate(&candidate, true) {
            return Some(value);
        }
    }
    None
}

/// Extracts a JSON object from a model response with markdown-fence and
/// malformed-JSON recovery. Returns [`LlmError::InvalidJson`] if none is found.
pub fn extract_json_object(raw: &str) -> Result<Value, LlmError> {
    match extract_json_value(raw) {
        Some(value @ Value::Object(_)) => Ok(value),
        Some(other) => Err(LlmError::InvalidJson(format!(
            "expected a JSON object but found {}",
            match other {
                Value::Array(_) => "an array",
                Value::String(_) => "a string",
                Value::Number(_) => "a number",
                Value::Bool(_) => "a boolean",
                Value::Null => "null",
                Value::Object(_) => unreachable!(),
            }
        ))),
        None => Err(LlmError::InvalidJson(format!(
            "no JSON object found in response: {:?}",
            truncate_chars(raw.trim(), 200)
        ))),
    }
}

/// Parses tool-call arguments into a JSON object. Empty arguments are treated
/// as `{}`, and malformed JSON gets the same recovery as [`extract_json_object`].
pub fn parse_tool_call_arguments(raw: &str) -> Result<Value, LlmError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(json!({}));
    }
    match extract_json_value(trimmed) {
        Some(value @ Value::Object(_)) => Ok(value),
        Some(Value::Null) => Ok(json!({})),
        Some(_) => Err(LlmError::InvalidJson(
            "tool call arguments must be a JSON object".into(),
        )),
        None => Err(LlmError::InvalidJson(format!(
            "tool call arguments were not valid JSON: {:?}",
            truncate_chars(trimmed, 200)
        ))),
    }
}

/// A resolved tool call assembled from streaming [`StreamEvent::ToolCallDelta`]s.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccumulatedToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub arguments: String,
}

impl AccumulatedToolCall {
    /// Parses accumulated arguments with malformed-JSON recovery.
    pub fn parsed_arguments(&self) -> Result<Value, LlmError> {
        parse_tool_call_arguments(&self.arguments)
    }
}

/// Accumulates a full [`LlmEventStream`] into text, tool calls, merged usage,
/// and stop reason. Handles parallel tool calls by index and Anthropic-style
/// id-less argument deltas.
#[derive(Debug, Clone, Default)]
pub struct StreamAccumulator {
    pub text: String,
    pub tool_calls: Vec<AccumulatedToolCall>,
    pub usage: Option<TokenUsage>,
    pub stop_reason: Option<String>,
    done: bool,
    tool_slots: Vec<(Option<u32>, AccumulatedToolCall)>,
}

impl StreamAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, event: StreamEvent) {
        match event {
            StreamEvent::TextDelta(delta) => {
                if !self.done {
                    self.text.push_str(&delta);
                }
            }
            StreamEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments_delta,
            } => {
                if self.done {
                    return;
                }
                self.push_tool_delta(index, id, name, arguments_delta);
            }
            StreamEvent::Usage(usage) => {
                let total = self.usage.get_or_insert_with(TokenUsage::default);
                total.merge_max(usage);
            }
            StreamEvent::Done { stop_reason } => {
                self.done = true;
                if stop_reason.is_some() {
                    self.stop_reason = stop_reason;
                }
            }
        }
    }

    fn push_tool_delta(
        &mut self,
        index: Option<u32>,
        id: Option<String>,
        name: Option<String>,
        arguments_delta: String,
    ) {
        let slot_idx = if let Some(idx) = index {
            if let Some(pos) = self.tool_slots.iter().position(|(i, _)| *i == Some(idx)) {
                pos
            } else if let Some(pos) = self.tool_slots.iter().position(|(i, _)| i.is_none()) {
                self.tool_slots[pos].0 = Some(idx);
                pos
            } else {
                self.tool_slots
                    .push((Some(idx), AccumulatedToolCall::default_empty()));
                self.tool_slots.len() - 1
            }
        } else if let Some(ref call_id) = id {
            if let Some(pos) = self
                .tool_slots
                .iter()
                .position(|(_, c)| c.id.as_deref() == Some(call_id.as_str()))
            {
                pos
            } else if let Some(pos) = self
                .tool_slots
                .iter()
                .position(|(_, c)| c.id.is_none() && c.name.is_none())
            {
                pos
            } else {
                self.tool_slots
                    .push((None, AccumulatedToolCall::default_empty()));
                self.tool_slots.len() - 1
            }
        } else if name.is_some() {
            if let Some(pos) = self
                .tool_slots
                .iter()
                .position(|(_, c)| c.name.is_none() && c.arguments.is_empty() && c.id.is_none())
            {
                pos
            } else {
                self.tool_slots
                    .push((None, AccumulatedToolCall::default_empty()));
                self.tool_slots.len() - 1
            }
        } else if let Some(pos) = self.tool_slots.len().checked_sub(1) {
            pos
        } else {
            self.tool_slots
                .push((None, AccumulatedToolCall::default_empty()));
            self.tool_slots.len() - 1
        };

        let (_, call) = &mut self.tool_slots[slot_idx];
        if let Some(id) = id
            && !id.is_empty()
            && call.id.as_deref() != Some(id.as_str())
        {
            // A new id on a slot that already has one means a separate call.
            if call.id.is_some() {
                self.tool_slots
                    .push((index, AccumulatedToolCall::default_empty()));
                let last = self.tool_slots.len() - 1;
                self.tool_slots[last].1.id = Some(id);
                self.tool_slots[last].1.arguments.push_str(&arguments_delta);
                if let Some(name) = name {
                    self.tool_slots[last].1.name = Some(name);
                }
                return;
            }
            call.id = Some(id);
        }
        if let Some(name) = name
            && !name.is_empty()
            && call.name.as_deref() != Some(name.as_str())
        {
            if call.name.is_some() && !call.arguments.is_empty() {
                self.tool_slots
                    .push((index, AccumulatedToolCall::default_empty()));
                let last = self.tool_slots.len() - 1;
                self.tool_slots[last].1.name = Some(name);
                self.tool_slots[last].1.arguments.push_str(&arguments_delta);
                return;
            }
            call.name = Some(name);
        }
        call.arguments.push_str(&arguments_delta);
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Finalizes accumulated tool call slots.
    pub fn finish(&mut self) -> (String, Vec<AccumulatedToolCall>, Option<TokenUsage>) {
        let calls: Vec<AccumulatedToolCall> = self
            .tool_slots
            .iter_mut()
            .filter_map(|(_, c)| {
                if c.id.is_some() || c.name.is_some() || !c.arguments.is_empty() {
                    Some(c.clone())
                } else {
                    None
                }
            })
            .collect();
        self.tool_calls = calls.clone();
        (self.text.clone(), calls, self.usage)
    }

    /// Extracts and parses a JSON action object from the accumulated text.
    pub fn parse_json_action(&self) -> Result<Value, LlmError> {
        extract_json_object(&self.text)
    }
}

impl AccumulatedToolCall {
    fn default_empty() -> Self {
        Self {
            id: None,
            name: None,
            arguments: String::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Client, retry, request formatting
// ---------------------------------------------------------------------------

/// Tunable retry/timeout behavior for [`LlmClient`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlmClientOptions {
    /// Maximum retry attempts after the initial try (for 429/5xx/network/timeout).
    pub max_retries: u32,
    /// Base exponential backoff between retries.
    pub initial_backoff: Duration,
    /// Upper bound for exponential backoff.
    pub max_backoff: Duration,
    /// Timeout waiting for response headers on a send attempt.
    pub request_timeout: Duration,
    /// Idle timeout between successive streamed body chunks.
    pub idle_timeout: Duration,
    /// TCP/TLS connection timeout.
    pub connect_timeout: Duration,
    /// Whether adaptive hedged TTFT retries are enabled for non-local cloud endpoints.
    pub hedge_enabled: bool,
    /// Optional fixed hedge trigger delay override (primarily for deterministic tests).
    pub hedge_delay_override: Option<Duration>,
    /// Allow hedging against loopback endpoints (`127.0.0.1` / `localhost` / `::1`)
    /// in unit tests. Always `false` by default.
    pub hedge_allow_local: bool,
}

impl Default for LlmClientOptions {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_MAX_RETRIES,
            initial_backoff: DEFAULT_INITIAL_BACKOFF,
            max_backoff: DEFAULT_MAX_BACKOFF,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            hedge_enabled: true,
            hedge_delay_override: None,
            hedge_allow_local: false,
        }
    }
}

/// Thread-safe per-model rolling Time-To-First-Token (TTFT) tracker.
///
/// Stores the last [`TTFT_WINDOW_SIZE`] (15) observations per model and computes
/// an adaptive hedge trigger delay of `clamp(median_ttft * 3, 5s, 20s)`,
/// defaulting to `8s` before [`TTFT_MIN_SAMPLES`] (3) samples are collected.
#[derive(Debug, Default)]
pub struct TtftTracker {
    samples: Mutex<HashMap<String, VecDeque<Duration>>>,
}

impl TtftTracker {
    /// Creates an empty per-model TTFT tracker.
    pub fn new() -> Self {
        Self::default()
    }

    fn normalize_model_key(model: &str) -> String {
        model.trim().to_ascii_lowercase()
    }

    /// Records a newly observed TTFT duration for `model`.
    pub fn record(&self, model: &str, ttft: Duration) {
        let key = Self::normalize_model_key(model);
        if key.is_empty() {
            return;
        }
        let mut map = match self.samples.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let window = map.entry(key).or_default();
        if window.len() >= TTFT_WINDOW_SIZE {
            window.pop_front();
        }
        window.push_back(ttft);
    }

    /// Returns the number of TTFT samples currently stored for `model`.
    pub fn sample_count(&self, model: &str) -> usize {
        let key = Self::normalize_model_key(model);
        if key.is_empty() {
            return 0;
        }
        let map = match self.samples.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.get(&key).map_or(0, VecDeque::len)
    }

    /// Returns the rolling median TTFT for `model`, or `None` if no samples exist.
    pub fn median_ttft(&self, model: &str) -> Option<Duration> {
        let key = Self::normalize_model_key(model);
        if key.is_empty() {
            return None;
        }
        let map = match self.samples.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let window = map.get(&key)?;
        if window.is_empty() {
            return None;
        }
        let mut sorted: Vec<Duration> = window.iter().copied().collect();
        sorted.sort_unstable();
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            Some(sorted[mid])
        } else {
            Some((sorted[mid - 1] + sorted[mid]) / 2)
        }
    }

    /// Computes the adaptive hedge trigger delay for `model`:
    /// `clamp(median_ttft * 3, 5s, 20s)` once at least 3 samples exist,
    /// or `8s` otherwise.
    pub fn hedge_delay(&self, model: &str) -> Duration {
        if self.sample_count(model) < TTFT_MIN_SAMPLES {
            return DEFAULT_HEDGE_DELAY;
        }
        let Some(median) = self.median_ttft(model) else {
            return DEFAULT_HEDGE_DELAY;
        };
        median
            .saturating_mul(HEDGE_MULTIPLIER)
            .clamp(MIN_HEDGE_DELAY, MAX_HEDGE_DELAY)
    }
}

static GLOBAL_TTFT_TRACKER: OnceLock<TtftTracker> = OnceLock::new();

/// Returns the process-wide shared [`TtftTracker`] used by [`LlmClient`] by default.
pub fn global_ttft_tracker() -> &'static TtftTracker {
    GLOBAL_TTFT_TRACKER.get_or_init(TtftTracker::new)
}

/// Returns `true` when `endpoint_url` targets a local loopback host (`127.0.0.1`,
/// `localhost`, `::1`, or any loopback IP) and must be excluded from cloud hedging.
pub fn is_local_endpoint_url(endpoint_url: &str) -> bool {
    let Ok(parsed) = Url::parse(endpoint_url.trim()) else {
        return false;
    };
    match parsed.host() {
        Some(url::Host::Domain(host)) => {
            let lower = host.trim_end_matches('.').to_ascii_lowercase();
            lower == "localhost" || lower.ends_with(".localhost")
        }
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    }
}

fn is_retryable_status(status: u16) -> bool {
    matches!(status, 408 | 409 | 425 | 429 | 500 | 502 | 503 | 504 | 529)
}

fn normalize_api_key(raw: &str) -> String {
    let mut key = raw.trim();
    for prefix in ["bearer ", "bearer"] {
        if key.len() >= prefix.len() && key[..prefix.len()].eq_ignore_ascii_case(prefix) {
            key = key[prefix.len()..].trim();
            break;
        }
    }
    key.to_string()
}

/// Normalizes an image attachment into `(media_type, base64_data)` suitable for
/// provider request bodies. Strips accidental `data:image/...;base64,` prefixes,
/// whitespace in base64 payloads, maps `image/jpg` -> `image/jpeg`, auto-detects
/// JPEG (`/9j/` from `FF D8 FF`) vs PNG (`iVBORw` from `89 50 4E 47`) when the
/// declared media type disagrees with the actual image header, and skips empty images.
fn normalize_image(img: &ImageAttachment) -> Option<(String, String)> {
    let mut media = img.media_type.trim().to_ascii_lowercase();
    let mut data = img.base64_data.trim().to_string();
    if let Some(rest) = data.strip_prefix("data:").map(str::to_string)
        && let Some((meta, payload)) = rest.split_once(',')
    {
        if let Some(mt) = meta.split(';').next()
            && mt.to_ascii_lowercase().starts_with("image/")
        {
            media = mt.to_ascii_lowercase();
        }
        data = payload.trim().to_string();
    }
    if media.starts_with("data:") {
        let raw_media = media.clone();
        if let Some((meta, payload)) = raw_media.split_once(',') {
            if let Some(mt) = meta.strip_prefix("data:").and_then(|m| m.split(';').next())
                && mt.starts_with("image/")
            {
                media = mt.to_string();
            }
            if data == img.base64_data.trim() {
                data = payload.trim().to_string();
            }
        }
        if !media.starts_with("image/") {
            media = "image/png".to_string();
        }
    }
    if media == "image/jpg" || media == "jpg" {
        media = "image/jpeg".to_string();
    }
    let data: String = data.chars().filter(|c| !c.is_whitespace()).collect();
    if data.is_empty() {
        return None;
    }
    // Sniff magic bytes from base64 prefix so JPEG payloads passed through a PNG-typed
    // frame struct (e.g. 1280px JPEG capture) always get `image/jpeg` and PNGs get `image/png`.
    if data.starts_with("/9j/") {
        media = "image/jpeg".to_string();
    } else if data.starts_with("UklGR") {
        media = "image/webp".to_string();
    } else if data.starts_with("R0lGOD") {
        media = "image/gif".to_string();
    } else if data.starts_with("iVBORw") || media.is_empty() || !media.starts_with("image/") {
        media = "image/png".to_string();
    }
    Some((media, data))
}

/// Counts the number of valid normalized images that will be serialized on the wire
/// for `messages` (from the latest user turn carrying images).
fn count_serialized_images(messages: &[LlmMessage]) -> usize {
    let Some(idx) = last_user_image_message_index(messages) else {
        return 0;
    };
    messages[idx]
        .images
        .iter()
        .filter(|img| normalize_image(img).is_some())
        .count()
}

/// Returns the index of the latest user message in `messages` that carries at
/// least one valid image attachment. Used to strip screenshots from older turns
/// so multi-step conversations only upload the most recent screen state.
fn last_user_image_message_index(messages: &[LlmMessage]) -> Option<usize> {
    messages.iter().enumerate().rev().find_map(|(idx, msg)| {
        if msg.role == LlmRole::User && msg.images.iter().any(|img| normalize_image(img).is_some())
        {
            Some(idx)
        } else {
            None
        }
    })
}

/// Returns a copy of `messages` with screenshots stripped from all older turns,
/// keeping images ONLY on the latest user message that carries an image.
/// Text content, tool calls, and tool results on older turns are preserved intact.
pub fn prune_old_screenshots(messages: &[LlmMessage]) -> Vec<LlmMessage> {
    let keep_idx = last_user_image_message_index(messages);
    messages
        .iter()
        .enumerate()
        .map(|(idx, msg)| {
            if Some(idx) == keep_idx || msg.images.is_empty() {
                msg.clone()
            } else {
                let mut stripped = msg.clone();
                stripped.images.clear();
                stripped
            }
        })
        .collect()
}

/// Shared process-wide HTTP/2 connection-pooled client for default `LlmClient` options.
/// Reusing one `reqwest::Client` across turns and across tasks preserves warm TLS
/// sessions and HTTP/2 multiplexed connections instead of handshaking per request.
static SHARED_HTTP_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();

fn build_pooled_http_client(options: LlmClientOptions) -> Result<reqwest::Client, reqwest::Error> {
    reqwest::Client::builder()
        .connect_timeout(options.connect_timeout)
        // Give our own tokio idle timeout a small margin so it fires first
        // with a precise `Timeout` error variant.
        .read_timeout(options.idle_timeout.saturating_add(Duration::from_secs(5)))
        .pool_max_idle_per_host(8)
        .pool_idle_timeout(Duration::from_secs(90))
        .tcp_keepalive(Duration::from_secs(30))
        .tcp_nodelay(true)
        .build()
}

fn shared_default_http_client() -> Result<reqwest::Client, reqwest::Error> {
    if let Some(client) = SHARED_HTTP_CLIENT.get() {
        return Ok(client.clone());
    }
    let client = build_pooled_http_client(LlmClientOptions::default())?;
    Ok(SHARED_HTTP_CLIENT.get_or_init(|| client).clone())
}

/// Async streaming LLM client supporting OpenRouter, Anthropic, OpenAI, and custom endpoints.
#[derive(Clone)]
pub struct LlmClient {
    http: reqwest::Client,
    provider: LlmProvider,
    api_key: String,
    endpoint_url: String,
    options: LlmClientOptions,
    acp: Option<AcpClient>,
    ttft_tracker: Option<Arc<TtftTracker>>,
}

impl std::fmt::Debug for LlmClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmClient")
            .field("provider", &self.provider)
            .field("api_key", &"[REDACTED]")
            .field("endpoint_url", &"[REDACTED]")
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl LlmClient {
    /// Creates a new `LlmClient` for `provider` and `api_key`.
    /// Custom endpoints and ACP subscription agents allow an empty API key; hosted API providers require one.
    pub fn new(provider: LlmProvider, api_key: impl Into<String>) -> Result<Self, LlmError> {
        Self::with_options(provider, api_key, LlmClientOptions::default())
    }

    /// Creates an [`LlmClient`] backed by an explicit [`AcpClient`] (useful for tests or custom launch specs).
    pub fn from_acp_client(acp: AcpClient) -> Result<Self, LlmError> {
        let provider = LlmProvider::Acp { agent: acp.agent() };
        let endpoint_url = provider.endpoint_url()?;
        let options = LlmClientOptions::default();
        let http = shared_default_http_client()?;
        Ok(Self {
            http,
            provider,
            api_key: String::new(),
            endpoint_url,
            options,
            acp: Some(acp),
            ttft_tracker: None,
        })
    }

    /// Creates a new `LlmClient` with explicit retry/timeout options (mainly for
    /// tests and advanced tuning).
    pub fn with_options(
        provider: LlmProvider,
        api_key: impl Into<String>,
        options: LlmClientOptions,
    ) -> Result<Self, LlmError> {
        let raw_key = api_key.into();
        let api_key = normalize_api_key(&raw_key);
        let acp = match provider {
            LlmProvider::Acp { agent } => Some(AcpClient::for_agent(agent)?),
            _ => None,
        };
        if api_key.is_empty()
            && !matches!(
                provider,
                LlmProvider::Custom { .. } | LlmProvider::Acp { .. }
            )
        {
            return Err(LlmError::MissingApiKey(provider.label()));
        }
        let endpoint_url = provider.endpoint_url()?;
        let default_opts = LlmClientOptions::default();
        let http = if options.connect_timeout == default_opts.connect_timeout
            && options.idle_timeout == default_opts.idle_timeout
        {
            shared_default_http_client()?
        } else {
            build_pooled_http_client(options)?
        };
        Ok(Self {
            http,
            provider,
            api_key,
            endpoint_url,
            options,
            acp,
            ttft_tracker: None,
        })
    }

    /// Attaches a custom [`TtftTracker`] instance (useful for isolated tests).
    pub fn with_ttft_tracker(mut self, tracker: Arc<TtftTracker>) -> Self {
        self.ttft_tracker = Some(tracker);
        self
    }

    fn effective_hedge_delay(&self, model: &str) -> Option<Duration> {
        if !self.options.hedge_enabled || self.provider.is_acp() {
            return None;
        }
        if !self.options.hedge_allow_local && is_local_endpoint_url(&self.endpoint_url) {
            return None;
        }
        let delay = self.options.hedge_delay_override.unwrap_or_else(|| {
            if let Some(tracker) = &self.ttft_tracker {
                tracker.hedge_delay(model)
            } else {
                global_ttft_tracker().hedge_delay(model)
            }
        });
        if delay.is_zero() || delay >= self.options.request_timeout {
            return None;
        }
        Some(delay)
    }

    fn record_ttft(&self, model: &str, ttft: Duration) {
        if let Some(tracker) = &self.ttft_tracker {
            tracker.record(model, ttft);
        } else {
            global_ttft_tracker().record(model, ttft);
        }
    }

    async fn send_attempt_with_hedge(
        &self,
        headers: &HeaderMap,
        body: &Value,
        model: &str,
    ) -> HedgedSendOutcome {
        let started = Instant::now();
        let Some(hedge_delay) = self.effective_hedge_delay(model) else {
            let outcome = match tokio::time::timeout(
                self.options.request_timeout,
                self.http
                    .post(&self.endpoint_url)
                    .headers(headers.clone())
                    .json(body)
                    .send(),
            )
            .await
            {
                Err(_) => AttemptOutcome::Timeout,
                Ok(Err(err)) => AttemptOutcome::TransportError(err),
                Ok(Ok(resp)) => AttemptOutcome::Response(resp),
            };
            return HedgedSendOutcome {
                outcome,
                ttft: started.elapsed(),
                hedge_fired: false,
                hedge_won: false,
            };
        };

        let mut primary = Box::pin(
            self.http
                .post(&self.endpoint_url)
                .headers(headers.clone())
                .json(body)
                .send(),
        );

        tokio::select! {
            res = &mut primary => {
                return HedgedSendOutcome {
                    outcome: AttemptOutcome::from_reqwest(res),
                    ttft: started.elapsed(),
                    hedge_fired: false,
                    hedge_won: false,
                };
            }
            _ = tokio::time::sleep(hedge_delay) => {}
        }

        warn!(
            provider = self.provider.label(),
            model = %model.trim(),
            hedge_delay_ms = hedge_delay.as_millis(),
            "LLM request exceeded adaptive TTFT hedge threshold; firing parallel hedged retry"
        );

        let hedge_started = Instant::now();
        let mut hedge = Box::pin(
            self.http
                .post(&self.endpoint_url)
                .headers(headers.clone())
                .json(body)
                .send(),
        );
        let remaining = self
            .options
            .request_timeout
            .saturating_sub(started.elapsed());
        let timeout_sleep = tokio::time::sleep(remaining);
        tokio::pin!(timeout_sleep);

        enum FirstFinished {
            Primary(Result<reqwest::Response, reqwest::Error>),
            Hedge(Result<reqwest::Response, reqwest::Error>),
            TimedOut,
        }

        let first = tokio::select! {
            res = &mut primary => FirstFinished::Primary(res),
            res = &mut hedge => FirstFinished::Hedge(res),
            _ = &mut timeout_sleep => FirstFinished::TimedOut,
        };

        match first {
            FirstFinished::TimedOut => HedgedSendOutcome {
                outcome: AttemptOutcome::Timeout,
                ttft: started.elapsed(),
                hedge_fired: true,
                hedge_won: false,
            },
            FirstFinished::Primary(res) => {
                if is_adoptable_response(&res) {
                    return HedgedSendOutcome {
                        outcome: AttemptOutcome::from_reqwest(res),
                        ttft: started.elapsed(),
                        hedge_fired: true,
                        hedge_won: false,
                    };
                }
                tokio::select! {
                    h_res = &mut hedge => {
                        if matches!(&h_res, Ok(r) if r.status().is_success()) {
                            HedgedSendOutcome {
                                outcome: AttemptOutcome::from_reqwest(h_res),
                                ttft: hedge_started.elapsed(),
                                hedge_fired: true,
                                hedge_won: true,
                            }
                        } else {
                            HedgedSendOutcome {
                                outcome: AttemptOutcome::from_reqwest(res),
                                ttft: started.elapsed(),
                                hedge_fired: true,
                                hedge_won: false,
                            }
                        }
                    }
                    _ = &mut timeout_sleep => HedgedSendOutcome {
                        outcome: AttemptOutcome::from_reqwest(res),
                        ttft: started.elapsed(),
                        hedge_fired: true,
                        hedge_won: false,
                    },
                }
            }
            FirstFinished::Hedge(res) => {
                if is_adoptable_response(&res) {
                    return HedgedSendOutcome {
                        outcome: AttemptOutcome::from_reqwest(res),
                        ttft: hedge_started.elapsed(),
                        hedge_fired: true,
                        hedge_won: true,
                    };
                }
                tokio::select! {
                    p_res = &mut primary => {
                        if matches!(&p_res, Ok(r) if r.status().is_success()) {
                            HedgedSendOutcome {
                                outcome: AttemptOutcome::from_reqwest(p_res),
                                ttft: started.elapsed(),
                                hedge_fired: true,
                                hedge_won: false,
                            }
                        } else {
                            HedgedSendOutcome {
                                outcome: AttemptOutcome::from_reqwest(res),
                                ttft: hedge_started.elapsed(),
                                hedge_fired: true,
                                hedge_won: true,
                            }
                        }
                    }
                    _ = &mut timeout_sleep => HedgedSendOutcome {
                        outcome: AttemptOutcome::from_reqwest(res),
                        ttft: hedge_started.elapsed(),
                        hedge_fired: true,
                        hedge_won: true,
                    },
                }
            }
        }
    }

    pub fn provider(&self) -> &LlmProvider {
        &self.provider
    }

    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    pub fn options(&self) -> &LlmClientOptions {
        &self.options
    }

    /// Builds the provider-specific JSON request body.
    pub fn build_request_body(&self, req: &LlmRequest, stream: bool) -> Value {
        match self.provider {
            LlmProvider::Anthropic => build_anthropic_body(req, stream),
            LlmProvider::OpenAi => build_openai_body(req, stream, true, false, true),
            LlmProvider::OpenRouter => build_openai_body(req, stream, false, true, true),
            LlmProvider::Custom { .. } | LlmProvider::Acp { .. } => {
                build_openai_body(req, stream, false, false, true)
            }
        }
    }

    /// Sends a streaming chat completion request and yields normalized [`StreamEvent`]s.
    ///
    /// Retries transient failures (HTTP 429 with `Retry-After`, 5xx/529, network
    /// errors, header timeouts) with exponential backoff, and falls back to a
    /// non-streaming JSON response when a proxy returns JSON instead of SSE.
    pub async fn stream_chat(&self, req: &LlmRequest) -> Result<LlmEventStream, LlmError> {
        validate_request(&self.provider, req)?;
        if let Some(acp) = &self.acp {
            let requested_model = acp.agent().resolve_model_override(&req.model);
            debug!(
                provider = self.provider.label(),
                model = %req.model.trim(),
                override_model = ?requested_model,
                "Dispatching LLM request to ACP subscription agent"
            );
            let output = acp
                .prompt_messages_with_model(
                    &req.messages,
                    requested_model,
                    self.options.request_timeout,
                )
                .await?;
            let mut events = Vec::new();
            if !output.text.is_empty() {
                events.push(Ok(StreamEvent::TextDelta(output.text)));
            }
            events.push(Ok(StreamEvent::Done {
                stop_reason: output.stop_reason,
            }));
            return Ok(Box::pin(stream::iter(events)));
        }
        let mut body = self.build_request_body(req, true);
        let headers = self.build_headers()?;
        let display_name = self.provider.display_name();
        let req_started = std::time::Instant::now();
        let image_count = count_serialized_images(&req.messages);

        debug!(
            provider = self.provider.label(),
            endpoint = %self.endpoint_url,
            model = %req.model.trim(),
            "Starting streaming LLM request"
        );
        diagnostics::log_info(
            "llm",
            format!(
                "request_start provider={} model={} messages={} images={} max_tokens={}",
                self.provider.label(),
                req.model.trim(),
                req.messages.len(),
                image_count,
                req.max_tokens
            ),
        );

        let mut attempt: u32 = 0;
        let mut empty_content_retried = false;
        loop {
            let send = self
                .send_attempt_with_hedge(&headers, &body, req.model.trim())
                .await;

            let response = match send.outcome {
                AttemptOutcome::Timeout => {
                    if attempt < self.options.max_retries {
                        let delay = self.backoff_delay(attempt);
                        warn!(
                            provider = self.provider.label(),
                            attempt = attempt + 1,
                            delay_ms = delay.as_millis(),
                            hedge_fired = send.hedge_fired,
                            "LLM request timed out awaiting headers; retrying"
                        );
                        sleep_duration(delay).await;
                        attempt += 1;
                        continue;
                    }
                    diagnostics::log_error(
                        "llm",
                        format!(
                            "request_timeout provider={} model={} elapsed_ms={} hedge_fired={} images={}",
                            self.provider.label(),
                            req.model.trim(),
                            req_started.elapsed().as_millis(),
                            send.hedge_fired,
                            image_count,
                        ),
                    );
                    return Err(LlmError::Timeout {
                        provider: display_name,
                        timeout_ms: self.options.request_timeout.as_millis(),
                        stage: "awaiting response headers",
                    });
                }
                AttemptOutcome::TransportError(err) => {
                    let retryable = err.is_timeout() || err.is_connect() || err.is_request();
                    if retryable && attempt < self.options.max_retries {
                        let delay = self.backoff_delay(attempt);
                        warn!(
                            provider = self.provider.label(),
                            attempt = attempt + 1,
                            delay_ms = delay.as_millis(),
                            hedge_fired = send.hedge_fired,
                            "LLM request transport error; retrying: {err}"
                        );
                        sleep_duration(delay).await;
                        attempt += 1;
                        continue;
                    }
                    let msg = network_error_message(&err, &self.endpoint_url);
                    diagnostics::log_error(
                        "llm",
                        format!(
                            "request_network_err provider={} model={} elapsed_ms={} hedge_fired={} images={} error={msg}",
                            self.provider.label(),
                            req.model.trim(),
                            req_started.elapsed().as_millis(),
                            send.hedge_fired,
                            image_count,
                        ),
                    );
                    return Err(LlmError::Network {
                        provider: display_name,
                        message: msg,
                    });
                }
                AttemptOutcome::Response(response) => response,
            };

            let status = response.status();
            if !status.is_success() {
                let retry_after = parse_retry_after(response.headers());
                let body_text = read_body_with_timeout(response, Duration::from_secs(10)).await;

                // Some OpenAI-compatible servers reject `stream_options`; retry
                // once without it rather than failing the whole task.
                if status.as_u16() == 400
                    && body_text.to_ascii_lowercase().contains("stream_options")
                    && let Some(obj) = body.as_object_mut()
                    && obj.remove("stream_options").is_some()
                {
                    debug!(
                        provider = self.provider.label(),
                        "Endpoint rejected stream_options; retrying without it"
                    );
                    continue;
                }

                // Some providers/routes reject `response_format`; retry once without it.
                if status.as_u16() == 400
                    && body_text.to_ascii_lowercase().contains("response_format")
                    && let Some(obj) = body.as_object_mut()
                    && obj.remove("response_format").is_some()
                {
                    debug!(
                        provider = self.provider.label(),
                        "Endpoint rejected response_format; retrying without it"
                    );
                    continue;
                }

                let code = status.as_u16();
                if is_retryable_status(code) && attempt < self.options.max_retries {
                    let delay = retry_after
                        .map(|d| d.min(MAX_RETRY_AFTER))
                        .unwrap_or_else(|| self.backoff_delay(attempt));
                    warn!(
                        provider = self.provider.label(),
                        status = code,
                        attempt = attempt + 1,
                        delay_ms = delay.as_millis(),
                        hedge_fired = send.hedge_fired,
                        "LLM provider returned retryable status; retrying"
                    );
                    sleep_duration(delay).await;
                    attempt += 1;
                    continue;
                }

                let err = api_error_from_http(display_name, code, &body_text);
                diagnostics::log_error(
                    "llm",
                    format!(
                        "request_http_err provider={} model={} status={code} elapsed_ms={} hedge_fired={} images={} error={err}",
                        self.provider.label(),
                        req.model.trim(),
                        req_started.elapsed().as_millis(),
                        send.hedge_fired,
                        image_count,
                    ),
                );
                return Err(err);
            }

            self.record_ttft(req.model.trim(), send.ttft);
            diagnostics::log_llm_telemetry(&diagnostics::LlmTelemetry {
                provider: self.provider.label(),
                model: req.model.trim(),
                status: status.as_u16(),
                ttft_ms: send.ttft.as_millis(),
                hedge_fired: send.hedge_fired,
                hedge_won: send.hedge_won,
                image_count,
            });
            let content_type = response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_ascii_lowercase();

            if content_type.contains("application/json")
                && !content_type.contains("text/event-stream")
            {
                let text = read_body_with_timeout(response, Duration::from_secs(60)).await;
                let parsed = match self.provider {
                    LlmProvider::Anthropic => {
                        parse_anthropic_json_response_for(display_name, &text)
                    }
                    _ => parse_openai_json_response_for(display_name, &text),
                };
                let is_empty_openrouter = matches!(self.provider, LlmProvider::OpenRouter)
                    && !empty_content_retried
                    && match &parsed {
                        Ok(events) => !events_have_content(events),
                        Err(LlmError::EmptyResponse { .. }) => true,
                        Err(_) => false,
                    };
                if is_empty_openrouter {
                    empty_content_retried = true;
                    body["reasoning"] = json!({ "effort": "none" });
                    warn!(
                        provider = self.provider.label(),
                        model = %req.model.trim(),
                        "OpenRouter returned HTTP 200 JSON with empty content; retrying once with reasoning.effort=none"
                    );
                    diagnostics::log_warn(
                        "llm",
                        format!(
                            "empty_content_retry provider={} model={} mode=json action=reasoning_effort_none",
                            self.provider.label(),
                            req.model.trim()
                        ),
                    );
                    continue;
                }
                let events = parsed?;
                return Ok(Box::pin(stream::iter(events.into_iter().map(Ok))));
            }

            let empty_content_retry =
                if matches!(self.provider, LlmProvider::OpenRouter) && !empty_content_retried {
                    Some(EmptyContentRetryContext {
                        http: self.http.clone(),
                        endpoint_url: self.endpoint_url.clone(),
                        headers: headers.clone(),
                        body: body.clone(),
                        model: req.model.trim().to_string(),
                        request_timeout: self.options.request_timeout,
                    })
                } else {
                    None
                };
            return self
                .open_success_response(response, empty_content_retry)
                .await;
        }
    }

    async fn open_success_response(
        &self,
        response: reqwest::Response,
        empty_content_retry: Option<EmptyContentRetryContext>,
    ) -> Result<LlmEventStream, LlmError> {
        let display_name = self.provider.display_name();
        let provider = self.provider.clone();
        let display = display_name;
        let idle_timeout = self.options.idle_timeout;
        let byte_stream: Pin<Box<dyn Stream<Item = Result<Vec<u8>, reqwest::Error>> + Send>> =
            Box::pin(response.bytes_stream().map(|res| res.map(|b| b.to_vec())));

        struct StreamState {
            byte_stream: Pin<Box<dyn Stream<Item = Result<Vec<u8>, reqwest::Error>> + Send>>,
            parser: SseParser,
            pending: VecDeque<Result<StreamEvent, LlmError>>,
            provider: LlmProvider,
            display: &'static str,
            idle_timeout: Duration,
            finished: bool,
            saw_any: bool,
            saw_done: bool,
            saw_content: bool,
            saw_error: bool,
            deferred_done: Option<Option<String>>,
            empty_content_retry: Option<EmptyContentRetryContext>,
            raw_sample: Vec<u8>,
        }

        let state = StreamState {
            byte_stream,
            parser: SseParser::new(),
            pending: VecDeque::new(),
            provider,
            display,
            idle_timeout,
            finished: false,
            saw_any: false,
            saw_done: false,
            saw_content: false,
            saw_error: false,
            deferred_done: None,
            empty_content_retry,
            raw_sample: Vec::new(),
        };

        let event_stream = stream::unfold(state, |mut st| async move {
            loop {
                if let Some(item) = st.pending.pop_front() {
                    return Some((item, st));
                }
                if st.finished {
                    return None;
                }
                match tokio::time::timeout(st.idle_timeout, st.byte_stream.next()).await {
                    Err(_) => {
                        st.finished = true;
                        return Some((
                            Err(LlmError::Timeout {
                                provider: st.display,
                                timeout_ms: st.idle_timeout.as_millis(),
                                stage: "reading stream",
                            }),
                            st,
                        ));
                    }
                    Ok(Some(Ok(bytes))) => {
                        if st.raw_sample.len() < MAX_RAW_SAMPLE_BYTES {
                            let remaining = MAX_RAW_SAMPLE_BYTES - st.raw_sample.len();
                            st.raw_sample
                                .extend_from_slice(&bytes[..bytes.len().min(remaining)]);
                        }
                        let raw_events = st.parser.push_bytes(&bytes);
                        enqueue_parsed(
                            &st.provider,
                            st.display,
                            raw_events,
                            &mut st.pending,
                            &mut st.saw_any,
                            &mut st.saw_done,
                            &mut st.saw_content,
                            &mut st.saw_error,
                            &mut st.deferred_done,
                            st.empty_content_retry.is_some(),
                        );
                    }
                    Ok(Some(Err(err))) => {
                        st.finished = true;
                        let error = if err.is_timeout() {
                            LlmError::Timeout {
                                provider: st.display,
                                timeout_ms: st.idle_timeout.as_millis(),
                                stage: "reading stream",
                            }
                        } else {
                            LlmError::Network {
                                provider: st.display,
                                message: network_error_message(&err, "streaming response"),
                            }
                        };
                        return Some((Err(error), st));
                    }
                    Ok(None) => {
                        let tail_events = st.parser.finish();
                        enqueue_parsed(
                            &st.provider,
                            st.display,
                            tail_events,
                            &mut st.pending,
                            &mut st.saw_any,
                            &mut st.saw_done,
                            &mut st.saw_content,
                            &mut st.saw_error,
                            &mut st.deferred_done,
                            st.empty_content_retry.is_some(),
                        );
                        if !st.saw_any && st.pending.is_empty() && !st.raw_sample.is_empty() {
                            let sample = String::from_utf8_lossy(&st.raw_sample);
                            let trimmed = sample.trim();
                            if !trimmed.is_empty() {
                                let parsed = match st.provider {
                                    LlmProvider::Anthropic => {
                                        parse_anthropic_json_response_for(st.display, trimmed)
                                    }
                                    _ => parse_openai_json_response_for(st.display, trimmed),
                                };
                                match parsed {
                                    Ok(events) => {
                                        for ev in events {
                                            st.saw_any = true;
                                            match &ev {
                                                StreamEvent::TextDelta(s)
                                                    if !s.trim().is_empty() =>
                                                {
                                                    st.saw_content = true;
                                                }
                                                StreamEvent::ToolCallDelta { .. } => {
                                                    st.saw_content = true;
                                                }
                                                StreamEvent::Done { stop_reason } => {
                                                    st.saw_done = true;
                                                    if !st.saw_content
                                                        && !st.saw_error
                                                        && st.empty_content_retry.is_some()
                                                    {
                                                        st.deferred_done =
                                                            Some(stop_reason.clone());
                                                        continue;
                                                    }
                                                }
                                                _ => {}
                                            }
                                            st.pending.push_back(Ok(ev));
                                        }
                                    }
                                    Err(LlmError::MalformedStream { .. }) => {
                                        st.saw_error = true;
                                        st.pending.push_back(Err(LlmError::EmptyResponse {
                                            provider: st.display,
                                            detail: format!(
                                                "expected SSE data frames or JSON but received: {:?}",
                                                truncate_chars(trimmed, 200)
                                            ),
                                        }));
                                    }
                                    Err(LlmError::EmptyResponse { .. })
                                        if st.empty_content_retry.is_some() => {}
                                    Err(err) => {
                                        st.saw_error = true;
                                        st.pending.push_back(Err(err));
                                    }
                                }
                            }
                        }

                        if !st.saw_content
                            && !st.saw_error
                            && let Some(mut retry_ctx) = st.empty_content_retry.take()
                        {
                            retry_ctx.body["reasoning"] = json!({ "effort": "none" });
                            st.deferred_done = None;
                            warn!(
                                provider = st.provider.label(),
                                model = %retry_ctx.model,
                                "OpenRouter returned HTTP 200 stream with empty content; retrying once with reasoning.effort=none"
                            );
                            diagnostics::log_warn(
                                "llm",
                                format!(
                                    "empty_content_retry provider={} model={} mode=sse action=reasoning_effort_none",
                                    st.provider.label(),
                                    retry_ctx.model
                                ),
                            );
                            let retry_res = tokio::time::timeout(
                                retry_ctx.request_timeout,
                                retry_ctx
                                    .http
                                    .post(&retry_ctx.endpoint_url)
                                    .headers(retry_ctx.headers)
                                    .json(&retry_ctx.body)
                                    .send(),
                            )
                            .await;
                            match retry_res {
                                Err(_) => {
                                    st.finished = true;
                                    st.pending.push_back(Err(LlmError::Timeout {
                                        provider: st.display,
                                        timeout_ms: retry_ctx.request_timeout.as_millis(),
                                        stage: "retrying empty-content response",
                                    }));
                                }
                                Ok(Err(err)) => {
                                    st.finished = true;
                                    st.pending.push_back(Err(LlmError::Network {
                                        provider: st.display,
                                        message: network_error_message(
                                            &err,
                                            &retry_ctx.endpoint_url,
                                        ),
                                    }));
                                }
                                Ok(Ok(resp)) => {
                                    let status = resp.status();
                                    if !status.is_success() {
                                        let body_text =
                                            read_body_with_timeout(resp, Duration::from_secs(10))
                                                .await;
                                        st.finished = true;
                                        st.pending.push_back(Err(api_error_from_http(
                                            st.display,
                                            status.as_u16(),
                                            &body_text,
                                        )));
                                    } else {
                                        let retry_ct = resp
                                            .headers()
                                            .get(CONTENT_TYPE)
                                            .and_then(|v| v.to_str().ok())
                                            .unwrap_or("")
                                            .to_ascii_lowercase();
                                        if retry_ct.contains("application/json")
                                            && !retry_ct.contains("text/event-stream")
                                        {
                                            let text = read_body_with_timeout(
                                                resp,
                                                Duration::from_secs(60),
                                            )
                                            .await;
                                            st.finished = true;
                                            match parse_openai_json_response_for(st.display, &text)
                                            {
                                                Ok(events) => {
                                                    for ev in events {
                                                        st.pending.push_back(Ok(ev));
                                                    }
                                                }
                                                Err(err) => st.pending.push_back(Err(err)),
                                            }
                                        } else {
                                            st.byte_stream = Box::pin(
                                                resp.bytes_stream()
                                                    .map(|res| res.map(|b| b.to_vec())),
                                            );
                                            st.parser = SseParser::new();
                                            st.finished = false;
                                            st.saw_any = false;
                                            st.saw_done = false;
                                            st.raw_sample.clear();
                                        }
                                    }
                                }
                            }
                            continue;
                        }

                        st.finished = true;
                        if let Some(stop_reason) = st.deferred_done.take() {
                            st.pending.push_back(Ok(StreamEvent::Done { stop_reason }));
                        } else if !st.saw_any && st.pending.is_empty() {
                            st.pending.push_back(Err(LlmError::EmptyResponse {
                                provider: st.display,
                                detail: "response body was empty".into(),
                            }));
                        } else if st.saw_any && !st.saw_done {
                            // Provider closed cleanly without an explicit finish/DONE frame.
                            st.saw_done = true;
                            st.pending
                                .push_back(Ok(StreamEvent::Done { stop_reason: None }));
                        }
                    }
                }
            }
        });

        Ok(Box::pin(event_stream))
    }

    fn build_headers(&self) -> Result<HeaderMap, LlmError> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let provider_name = self.provider.display_name();

        match self.provider {
            LlmProvider::Anthropic => {
                let val = HeaderValue::from_str(&self.api_key).map_err(|err| {
                    LlmError::InvalidApiKey {
                        provider: provider_name,
                        reason: format!("API key contains invalid header characters ({err})"),
                    }
                })?;
                headers.insert("x-api-key", val);
                headers.insert(
                    "anthropic-version",
                    HeaderValue::from_static(ANTHROPIC_VERSION),
                );
            }
            LlmProvider::OpenRouter => {
                let val =
                    HeaderValue::from_str(&format!("Bearer {}", self.api_key)).map_err(|err| {
                        LlmError::InvalidApiKey {
                            provider: provider_name,
                            reason: format!("API key contains invalid header characters ({err})"),
                        }
                    })?;
                headers.insert(AUTHORIZATION, val);
                headers.insert("http-referer", HeaderValue::from_static("https://aere.ai"));
                headers.insert("x-title", HeaderValue::from_static("Aere Cue"));
            }
            LlmProvider::OpenAi | LlmProvider::Custom { .. } | LlmProvider::Acp { .. } => {
                if !self.api_key.is_empty() {
                    let val = HeaderValue::from_str(&format!("Bearer {}", self.api_key)).map_err(
                        |err| LlmError::InvalidApiKey {
                            provider: provider_name,
                            reason: format!("API key contains invalid header characters ({err})"),
                        },
                    )?;
                    headers.insert(AUTHORIZATION, val);
                }
            }
        }
        Ok(headers)
    }

    fn backoff_delay(&self, attempt: u32) -> Duration {
        let shift = attempt.min(16);
        let factor = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
        self.options
            .initial_backoff
            .saturating_mul(factor)
            .min(self.options.max_backoff)
    }
}

struct EmptyContentRetryContext {
    http: reqwest::Client,
    endpoint_url: String,
    headers: HeaderMap,
    body: Value,
    model: String,
    request_timeout: Duration,
}

fn events_have_content(events: &[StreamEvent]) -> bool {
    events.iter().any(|ev| match ev {
        StreamEvent::TextDelta(s) => !s.trim().is_empty(),
        StreamEvent::ToolCallDelta { .. } => true,
        StreamEvent::Usage(_) | StreamEvent::Done { .. } => false,
    })
}

enum AttemptOutcome {
    Response(reqwest::Response),
    TransportError(reqwest::Error),
    Timeout,
}

impl AttemptOutcome {
    fn from_reqwest(res: Result<reqwest::Response, reqwest::Error>) -> Self {
        match res {
            Ok(resp) => Self::Response(resp),
            Err(err) => Self::TransportError(err),
        }
    }
}

struct HedgedSendOutcome {
    outcome: AttemptOutcome,
    ttft: Duration,
    hedge_fired: bool,
    hedge_won: bool,
}

fn is_adoptable_response(res: &Result<reqwest::Response, reqwest::Error>) -> bool {
    matches!(res, Ok(resp) if !is_retryable_status(resp.status().as_u16()))
}

async fn sleep_duration(duration: Duration) {
    if !duration.is_zero() {
        tokio::time::sleep(duration).await;
    }
}

async fn read_body_with_timeout(response: reqwest::Response, timeout: Duration) -> String {
    match tokio::time::timeout(timeout, response.text()).await {
        Ok(Ok(text)) => text,
        _ => String::new(),
    }
}

fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    if let Some(value) = headers.get("retry-after-ms").and_then(|v| v.to_str().ok())
        && let Ok(ms) = value.trim().parse::<f64>()
        && ms.is_finite()
        && ms >= 0.0
    {
        return Some(Duration::from_secs_f64(
            (ms / 1000.0).min(MAX_RETRY_AFTER.as_secs_f64()),
        ));
    }
    if let Some(value) = headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        && let Ok(secs) = value.trim().parse::<f64>()
        && secs.is_finite()
        && secs >= 0.0
    {
        return Some(Duration::from_secs_f64(
            secs.min(MAX_RETRY_AFTER.as_secs_f64()),
        ));
    }
    None
}

fn network_error_message(err: &reqwest::Error, endpoint: &str) -> String {
    if err.is_timeout() {
        format!("request to {endpoint} timed out")
    } else if err.is_connect() {
        format!(
            "could not connect to {endpoint}. Check that the server is running, reachable, and that the endpoint URL is correct"
        )
    } else {
        format!("request to {endpoint} failed ({err})")
    }
}

fn api_error_from_http(provider: &str, status: u16, body: &str) -> LlmError {
    let mut detail = extract_error_detail(body);
    if detail.is_empty() {
        detail = reqwest::StatusCode::from_u16(status)
            .ok()
            .and_then(|s| s.canonical_reason())
            .unwrap_or("empty response body")
            .to_string();
    }
    LlmError::ApiError {
        status,
        message: friendly_api_message(provider, status, &detail),
    }
}

fn validate_request(provider: &LlmProvider, req: &LlmRequest) -> Result<(), LlmError> {
    if req.model.trim().is_empty() {
        return Err(LlmError::InvalidRequest(
            "model must not be empty".to_string(),
        ));
    }
    if req.max_tokens == 0 {
        return Err(LlmError::InvalidRequest(
            "max_tokens must be greater than 0".to_string(),
        ));
    }
    if req.messages.is_empty() {
        return Err(LlmError::InvalidRequest(
            "messages must not be empty".to_string(),
        ));
    }
    let has_usable_message = req.messages.iter().any(|msg| {
        msg.role != LlmRole::System
            && (!msg.content.trim().is_empty()
                || !msg.images.is_empty()
                || !msg.tool_calls.is_empty()
                || msg.role == LlmRole::Tool)
    });
    if !has_usable_message {
        return Err(LlmError::InvalidRequest(
            "request must include at least one user/tool message with text, an image, or tool calls"
                .to_string(),
        ));
    }
    if matches!(provider, LlmProvider::Anthropic) {
        let first_non_system = req.messages.iter().find(|msg| msg.role != LlmRole::System);
        if matches!(first_non_system.map(|m| m.role), Some(LlmRole::Assistant)) {
            return Err(LlmError::InvalidRequest(
                "Anthropic messages must start with a user (or tool) message, not assistant"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn enqueue_parsed(
    provider: &LlmProvider,
    display: &'static str,
    raw_events: Vec<RawSseEvent>,
    pending: &mut VecDeque<Result<StreamEvent, LlmError>>,
    saw_any: &mut bool,
    saw_done: &mut bool,
    saw_content: &mut bool,
    saw_error: &mut bool,
    deferred_done: &mut Option<Option<String>>,
    can_retry_empty: bool,
) {
    for raw in raw_events {
        let parsed = match provider {
            LlmProvider::Anthropic => {
                parse_anthropic_sse_event_for(display, raw.event.as_deref(), &raw.data)
            }
            LlmProvider::OpenRouter
            | LlmProvider::OpenAi
            | LlmProvider::Custom { .. }
            | LlmProvider::Acp { .. } => parse_openai_sse_event_for(display, &raw.data),
        };
        match parsed {
            Ok(evs) => {
                for ev in evs {
                    *saw_any = true;
                    match &ev {
                        StreamEvent::TextDelta(s) if !s.trim().is_empty() => {
                            *saw_content = true;
                        }
                        StreamEvent::ToolCallDelta { .. } => {
                            *saw_content = true;
                        }
                        StreamEvent::Done { stop_reason } => {
                            *saw_done = true;
                            if !*saw_content && !*saw_error && can_retry_empty {
                                *deferred_done = Some(stop_reason.clone());
                                continue;
                            }
                        }
                        _ => {}
                    }
                    pending.push_back(Ok(ev));
                }
            }
            Err(err) => {
                *saw_any = true;
                *saw_done = true;
                *saw_error = true;
                pending.push_back(Err(err));
            }
        }
    }
}

fn is_openai_reasoning_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    let stripped = lower.strip_prefix("openai/").unwrap_or(&lower);
    stripped.starts_with("o1")
        || stripped.starts_with("o3")
        || stripped.starts_with("o4")
        || stripped.starts_with("gpt-5")
}

fn is_valid_temperature(temp: f32) -> bool {
    temp.is_finite()
}

fn tool_arguments_json_for_anthropic(arguments: &str) -> Value {
    let trimmed = arguments.trim();
    if trimmed.is_empty() {
        return json!({});
    }
    match parse_tool_call_arguments(trimmed) {
        Ok(value @ Value::Object(_)) => value,
        Ok(other) => json!({ "value": other }),
        Err(_) => json!({ "_raw": trimmed }),
    }
}

/// Whether an OpenRouter model route supports explicit Anthropic-style
/// `cache_control: {"type": "ephemeral"}` prompt-caching blocks on the system prompt.
fn supports_openrouter_prompt_caching(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.contains("anthropic/")
        || lower.contains("claude")
        || lower.contains("deepseek")
        || lower.contains("gemini")
}

/// Maximum `max_tokens` threshold for automatically disabling hidden reasoning on
/// OpenRouter hybrid-reasoning models during interactive desktop planner turns.
pub const OPENROUTER_INTERACTIVE_REASONING_MAX_TOKENS: u32 = 4096;

/// Whether an OpenRouter model route is a hybrid reasoning model that can exhaust
/// interactive `max_tokens` budgets (e.g. 2048-token JSON action-plan turns) on hidden
/// reasoning tokens and return empty `content` unless reasoning is disabled.
fn is_openrouter_hybrid_reasoning_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.contains("deepseek") || lower.contains("qwen3") || lower.contains("gemini")
}

/// Resolves the OpenRouter `reasoning.effort` value for `model` and `max_tokens`,
/// honoring an explicit `CUE_OPENROUTER_REASONING_EFFORT` override when provided.
fn resolve_openrouter_reasoning_effort_from(
    model: &str,
    max_tokens: u32,
    env_override: Option<&str>,
) -> Option<&'static str> {
    if let Some(raw) = env_override {
        let trimmed = raw.trim().to_ascii_lowercase();
        if !trimmed.is_empty() {
            return match trimmed.as_str() {
                "none" | "off" | "disabled" => Some("none"),
                "minimal" => Some("minimal"),
                "low" => Some("low"),
                "medium" => Some("medium"),
                "high" => Some("high"),
                "xhigh" => Some("xhigh"),
                "default" | "auto" | "unset" => None,
                _ => (max_tokens <= OPENROUTER_INTERACTIVE_REASONING_MAX_TOKENS
                    && is_openrouter_hybrid_reasoning_model(model))
                .then_some("none"),
            };
        }
    }
    (max_tokens <= OPENROUTER_INTERACTIVE_REASONING_MAX_TOKENS
        && is_openrouter_hybrid_reasoning_model(model))
    .then_some("none")
}

fn resolve_openrouter_reasoning_effort(model: &str, max_tokens: u32) -> Option<&'static str> {
    let raw = std::env::var("CUE_OPENROUTER_REASONING_EFFORT").ok();
    resolve_openrouter_reasoning_effort_from(model, max_tokens, raw.as_deref())
}

/// Whether the target OpenAI/OpenRouter route supports `response_format: {"type": "json_object"}`.
fn supports_openai_json_object_format(model: &str, is_openrouter: bool) -> bool {
    if !is_openrouter {
        return true;
    }
    let lower = model.trim().to_ascii_lowercase();
    !(lower.contains("anthropic/") || lower.contains("claude"))
}

fn build_openai_body(
    req: &LlmRequest,
    stream: bool,
    is_openai: bool,
    is_openrouter: bool,
    include_stream_options: bool,
) -> Value {
    let model = req.model.trim();
    let cache_system = is_openrouter && supports_openrouter_prompt_caching(model);
    let keep_image_idx = last_user_image_message_index(&req.messages);
    let messages: Vec<Value> = req
        .messages
        .iter()
        .enumerate()
        .map(|(idx, msg)| {
            let images: Vec<(String, String)> =
                if msg.role == LlmRole::User && Some(idx) == keep_image_idx {
                    msg.images.iter().filter_map(normalize_image).collect()
                } else {
                    Vec::new()
                };
            let mut obj = serde_json::Map::new();
            obj.insert("role".into(), json!(msg.role.as_str()));
            if msg.role == LlmRole::System && cache_system && !msg.content.trim().is_empty() {
                obj.insert(
                    "content".into(),
                    json!([{
                        "type": "text",
                        "text": msg.content,
                        "cache_control": { "type": "ephemeral" }
                    }]),
                );
            } else if images.is_empty() {
                obj.insert("content".into(), json!(msg.content));
            } else {
                let mut parts = Vec::new();
                if !msg.content.is_empty() {
                    parts.push(json!({ "type": "text", "text": msg.content }));
                }
                for (media_type, data) in images {
                    parts.push(json!({
                        "type": "image_url",
                        "image_url": {
                            "url": format!("data:{media_type};base64,{data}"),
                            "detail": "auto"
                        }
                    }));
                }
                obj.insert("content".into(), json!(parts));
            }
            if msg.role == LlmRole::Tool
                && let Some(id) = &msg.tool_call_id
                && !id.is_empty()
            {
                obj.insert("tool_call_id".into(), json!(id));
            }
            if !msg.tool_calls.is_empty() {
                let calls: Vec<Value> = msg
                    .tool_calls
                    .iter()
                    .map(|call| {
                        let args = call.arguments.trim();
                        let args = if args.is_empty() { "{}" } else { args };
                        json!({
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": args
                            }
                        })
                    })
                    .collect();
                obj.insert("tool_calls".into(), json!(calls));
            }
            Value::Object(obj)
        })
        .collect();

    let reasoning = is_openai && is_openai_reasoning_model(model);
    let mut body = json!({
        "model": model,
        "messages": messages,
        "stream": stream,
    });
    if reasoning {
        body["max_completion_tokens"] = json!(req.max_tokens);
    } else {
        body["max_tokens"] = json!(req.max_tokens);
    }
    if stream && include_stream_options {
        body["stream_options"] = json!({ "include_usage": true });
    }
    if is_openrouter
        && let Some(effort) = resolve_openrouter_reasoning_effort(model, req.max_tokens)
    {
        body["reasoning"] = json!({ "effort": effort });
    }
    if req.json_mode && supports_openai_json_object_format(model, is_openrouter) {
        body["response_format"] = json!({ "type": "json_object" });
    }
    if let Some(temp) = req.temperature
        && is_valid_temperature(temp)
        && !reasoning
    {
        body["temperature"] = json!(temp.clamp(0.0, 2.0));
    }
    body
}

fn build_anthropic_body(req: &LlmRequest, stream: bool) -> Value {
    let mut system_parts: Vec<&str> = Vec::new();
    // (role, content blocks) before merging adjacent same-role turns.
    let mut turns: Vec<(&'static str, Vec<Value>)> = Vec::new();
    let keep_image_idx = last_user_image_message_index(&req.messages);

    for (idx, msg) in req.messages.iter().enumerate() {
        if msg.role == LlmRole::System {
            if !msg.content.trim().is_empty() {
                system_parts.push(msg.content.as_str());
            }
            continue;
        }
        match msg.role {
            LlmRole::Assistant => {
                let mut blocks: Vec<Value> = Vec::new();
                if !msg.content.is_empty() {
                    blocks.push(json!({ "type": "text", "text": msg.content }));
                }
                for call in &msg.tool_calls {
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": if call.id.is_empty() { format!("toolu_{}", call.name) } else { call.id.clone() },
                        "name": call.name,
                        "input": tool_arguments_json_for_anthropic(&call.arguments),
                    }));
                }
                if !blocks.is_empty() {
                    turns.push(("assistant", blocks));
                }
            }
            LlmRole::User | LlmRole::Tool => {
                let mut blocks: Vec<Value> = Vec::new();
                if msg.role == LlmRole::Tool {
                    if let Some(id) = &msg.tool_call_id
                        && !id.is_empty()
                    {
                        blocks.push(json!({
                            "type": "tool_result",
                            "tool_use_id": id,
                            "content": msg.content,
                        }));
                    } else if !msg.content.is_empty() {
                        blocks.push(json!({ "type": "text", "text": msg.content }));
                    }
                }
                if Some(idx) == keep_image_idx {
                    for img in &msg.images {
                        if let Some((media_type, data)) = normalize_image(img) {
                            blocks.push(json!({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": data,
                                }
                            }));
                        }
                    }
                }
                if !msg.content.is_empty() && msg.role != LlmRole::Tool {
                    blocks.push(json!({ "type": "text", "text": msg.content }));
                }
                if !blocks.is_empty() {
                    turns.push(("user", blocks));
                }
            }
            LlmRole::System => unreachable!(),
        }
    }

    // Merge consecutive same-role turns (Anthropic expects alternating roles).
    let mut merged: Vec<(&'static str, Vec<Value>)> = Vec::new();
    for (role, blocks) in turns {
        if let Some((last_role, last_blocks)) = merged.last_mut()
            && *last_role == role
        {
            last_blocks.extend(blocks);
            continue;
        }
        merged.push((role, blocks));
    }
    let messages: Vec<Value> = merged
        .into_iter()
        .map(|(role, blocks)| json!({ "role": role, "content": blocks }))
        .collect();

    let mut body = json!({
        "model": req.model.trim(),
        "max_tokens": req.max_tokens,
        "messages": messages,
        "stream": stream,
    });
    if !system_parts.is_empty() {
        body["system"] = json!([{
            "type": "text",
            "text": system_parts.join("\n\n"),
            "cache_control": { "type": "ephemeral" }
        }]);
    }
    if let Some(temp) = req.temperature
        && is_valid_temperature(temp)
    {
        body["temperature"] = json!(temp.clamp(0.0, 1.0));
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{Read as _, Write as _};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;

    #[test]
    fn client_debug_redacts_credentials() {
        let client = LlmClient::new(LlmProvider::OpenAi, "secret-key-for-debug-test").unwrap();
        let output = format!("{client:?}");
        assert!(!output.contains("secret-key-for-debug-test"));
        assert!(output.contains("[REDACTED]"));
    }

    #[test]
    fn parses_openai_sse_across_arbitrary_chunk_boundaries() {
        let wire = concat!(
            ": keep-alive\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Cue!\"}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"click\",\"arguments\":\"{\\\"x\\\":10}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":35,\"prompt_tokens_details\":{\"cached_tokens\":40}}}\n\n",
            "data: [DONE]\n\n"
        );

        let mut parser = SseParser::new();
        let mut collected = Vec::new();
        // Feed 13-byte slices to stress split-line & split-event handling
        for chunk in wire.as_bytes().chunks(13) {
            for raw in parser.push_bytes(chunk) {
                collected.extend(parse_openai_sse_event(&raw.data).unwrap());
            }
        }
        for raw in parser.finish() {
            collected.extend(parse_openai_sse_event(&raw.data).unwrap());
        }

        assert_eq!(
            collected,
            vec![
                StreamEvent::TextDelta("Hello ".into()),
                StreamEvent::TextDelta("Cue!".into()),
                StreamEvent::ToolCallDelta {
                    index: Some(0),
                    id: Some("call_1".into()),
                    name: Some("click".into()),
                    arguments_delta: "{\"x\":10}".into(),
                },
                StreamEvent::Usage(TokenUsage {
                    input_tokens: 120,
                    output_tokens: 35,
                    cache_read_tokens: 40,
                    cache_creation_tokens: 0,
                }),
                StreamEvent::Done {
                    stop_reason: Some("tool_calls".into()),
                },
                StreamEvent::Done { stop_reason: None },
            ]
        );
    }

    #[test]
    fn sse_parser_handles_split_utf8_multibyte_and_line_endings() {
        let wire = "data: {\"choices\":[{\"delta\":{\"content\":\"héllo 🦀\"}}]}\r\n\r\n";
        let bytes = wire.as_bytes();
        let mut parser = SseParser::new();
        let mut events = Vec::new();
        // Feed one byte at a time so UTF-8 code points and \r\n are split.
        for chunk in bytes.chunks(1) {
            for raw in parser.push_bytes(chunk) {
                events.extend(parse_openai_sse_event(&raw.data).unwrap());
            }
        }
        for raw in parser.finish() {
            events.extend(parse_openai_sse_event(&raw.data).unwrap());
        }
        assert_eq!(events, vec![StreamEvent::TextDelta("héllo 🦀".into())]);

        // Multi-line data fields are joined with '\n' and CR-only endings work.
        let mut p = SseParser::new();
        let mut out = p.push_bytes(b"event: custom\rdata: line1\rdata: line2\r\r");
        out.extend(p.finish());
        assert_eq!(
            out,
            vec![RawSseEvent {
                event: Some("custom".into()),
                data: "line1\nline2".into()
            }]
        );
        // Trailing event without blank line flushed at finish.
        let mut p = SseParser::new();
        assert!(p.push_bytes(b"data: {\"a\":1}").is_empty());
        let tail = p.finish();
        assert_eq!(tail.len(), 1);
        assert_eq!(tail[0].data, "{\"a\":1}");
    }

    #[test]
    fn parses_anthropic_messages_sse_stream() {
        let wire = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":200,\"output_tokens\":0,\"cache_read_input_tokens\":50,\"cache_creation_input_tokens\":10}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Opening Safari\"}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"open_url\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"url\\\":\\\"https://example.com\\\"}\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":42}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );

        let mut parser = SseParser::new();
        let mut events = Vec::new();
        for chunk in wire.as_bytes().chunks(17) {
            for raw in parser.push_bytes(chunk) {
                events.extend(parse_anthropic_sse_event(raw.event.as_deref(), &raw.data).unwrap());
            }
        }
        assert_eq!(
            events,
            vec![
                StreamEvent::Usage(TokenUsage {
                    input_tokens: 260,
                    output_tokens: 0,
                    cache_read_tokens: 50,
                    cache_creation_tokens: 10,
                }),
                StreamEvent::TextDelta("Opening Safari".into()),
                StreamEvent::ToolCallDelta {
                    index: Some(1),
                    id: Some("toolu_1".into()),
                    name: Some("open_url".into()),
                    arguments_delta: String::new(),
                },
                StreamEvent::ToolCallDelta {
                    index: Some(1),
                    id: None,
                    name: None,
                    arguments_delta: "{\"url\":\"https://example.com\"}".into(),
                },
                StreamEvent::Usage(TokenUsage {
                    input_tokens: 0,
                    output_tokens: 42,
                    cache_read_tokens: 0,
                    cache_creation_tokens: 0,
                }),
                StreamEvent::Done {
                    stop_reason: Some("tool_use".into()),
                },
                StreamEvent::Done { stop_reason: None },
            ]
        );
    }

    #[test]
    fn anthropic_sse_falls_back_to_data_type_and_handles_start_text_and_errors() {
        let events = parse_anthropic_sse_event(
            None,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"Hi"}}"#,
        )
        .unwrap();
        assert_eq!(events, vec![StreamEvent::TextDelta("Hi".into())]);

        let err = parse_anthropic_sse_event(
            Some("error"),
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        )
        .unwrap_err();
        match err {
            LlmError::ApiError { status, message } => {
                assert_eq!(status, 529);
                assert!(message.contains("Overloaded"));
                assert!(message.contains("temporarily unavailable"));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let err = parse_anthropic_sse_event(
            None,
            r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#,
        )
        .unwrap_err();
        assert!(matches!(err, LlmError::ApiError { status: 401, .. }));
    }

    #[test]
    fn openai_sse_handles_usage_variants_legacy_tools_and_errors() {
        // DeepSeek-style cache hit tokens (top-level fields)
        let events = parse_openai_sse_event(
            r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":20,"prompt_cache_hit_tokens":60,"prompt_cache_miss_tokens":40}}"#,
        )
        .unwrap();
        assert!(events.contains(&StreamEvent::Usage(TokenUsage {
            input_tokens: 100,
            output_tokens: 20,
            cache_read_tokens: 60,
            cache_creation_tokens: 0,
        })));

        // Legacy function_call delta
        let events = parse_openai_sse_event(
            r#"{"choices":[{"delta":{"function_call":{"name":"click","arguments":"{\"x\":1}"}}}]}"#,
        )
        .unwrap();
        assert_eq!(
            events,
            vec![StreamEvent::ToolCallDelta {
                index: Some(0),
                id: None,
                name: Some("click".into()),
                arguments_delta: "{\"x\":1}".into(),
            }]
        );

        // Object-valued arguments (some local servers) are serialized to JSON text.
        let events = parse_openai_sse_event(
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"type","arguments":{"text":"hi"}}}]}}]}"#,
        )
        .unwrap();
        assert_eq!(
            events,
            vec![StreamEvent::ToolCallDelta {
                index: Some(1),
                id: Some("c2".into()),
                name: Some("type".into()),
                arguments_delta: "{\"text\":\"hi\"}".into(),
            }]
        );

        // OpenRouter-style error payload over HTTP 200 SSE
        let err = parse_openai_sse_event(
            r#"{"error":{"code":429,"message":"Rate limit exceeded for model"}}"#,
        )
        .unwrap_err();
        match err {
            LlmError::ApiError { status, message } => {
                assert_eq!(status, 429);
                assert!(message.contains("Rate limit exceeded"));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        // Malformed payload reports provider + snippet instead of a bare JSON error
        let err = parse_openai_sse_event("{not json").unwrap_err();
        match err {
            LlmError::MalformedStream {
                provider, snippet, ..
            } => {
                assert_eq!(provider, "OpenAI-compatible API");
                assert!(snippet.contains("not json"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn parses_non_stream_openai_and_anthropic_json_responses() {
        let openai = parse_openai_json_response(
            r#"{"choices":[{"message":{"content":"Ok","tool_calls":[{"id":"call_1","type":"function","function":{"name":"open_url","arguments":"{\"url\":\"https://aere.ai\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":100,"completion_tokens":25,"prompt_tokens_details":{"cached_tokens":40}}}"#,
        )
        .unwrap();
        assert_eq!(
            openai,
            vec![
                StreamEvent::Usage(TokenUsage {
                    input_tokens: 100,
                    output_tokens: 25,
                    cache_read_tokens: 40,
                    cache_creation_tokens: 0,
                }),
                StreamEvent::TextDelta("Ok".into()),
                StreamEvent::ToolCallDelta {
                    index: Some(0),
                    id: Some("call_1".into()),
                    name: Some("open_url".into()),
                    arguments_delta: "{\"url\":\"https://aere.ai\"}".into(),
                },
                StreamEvent::Done {
                    stop_reason: Some("tool_calls".into())
                },
            ]
        );

        let anthropic = parse_anthropic_json_response(
            r#"{"content":[{"type":"text","text":"Done"},{"type":"tool_use","id":"toolu_1","name":"press","input":{"target":"Save"}}],"stop_reason":"tool_use","usage":{"input_tokens":80,"output_tokens":12,"cache_read_input_tokens":20}}"#,
        )
        .unwrap();
        assert_eq!(
            anthropic,
            vec![
                StreamEvent::Usage(TokenUsage {
                    input_tokens: 100,
                    output_tokens: 12,
                    cache_read_tokens: 20,
                    cache_creation_tokens: 0,
                }),
                StreamEvent::TextDelta("Done".into()),
                StreamEvent::ToolCallDelta {
                    index: Some(1),
                    id: Some("toolu_1".into()),
                    name: Some("press".into()),
                    arguments_delta: "{\"target\":\"Save\"}".into(),
                },
                StreamEvent::Done {
                    stop_reason: Some("tool_use".into())
                },
            ]
        );

        // Error body with HTTP 200
        let err = parse_openai_json_response(
            r#"{"error":{"message":"No auth credentials found","code":401}}"#,
        )
        .unwrap_err();
        assert!(matches!(err, LlmError::ApiError { status: 401, .. }));
        let err = parse_openai_json_response(r#"{"choices":[]}"#).unwrap_err();
        assert!(matches!(err, LlmError::EmptyResponse { .. }));
        let err = parse_anthropic_json_response(r#"{"something":"else"}"#).unwrap_err();
        assert!(matches!(err, LlmError::EmptyResponse { .. }));
    }

    #[test]
    fn builds_provider_request_bodies_and_validates_endpoints() {
        let img = ImageAttachment::from_bytes("image/png", b"PNGDATA");
        let req = LlmRequest::new(
            "claude-sonnet-4",
            vec![
                LlmMessage::system("You are Cue."),
                LlmMessage::user("What is on screen?").with_image(img),
            ],
        );

        let anthropic = LlmClient::new(LlmProvider::Anthropic, "sk-ant-test").unwrap();
        let body = anthropic.build_request_body(&req, true);
        assert_eq!(
            body["system"],
            json!([{
                "type": "text",
                "text": "You are Cue.",
                "cache_control": { "type": "ephemeral" }
            }])
        );
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);
        assert_eq!(body["messages"][0]["content"][0]["type"], "image");
        assert_eq!(
            body["messages"][0]["content"][0]["source"]["data"],
            "UE5HREFUQQ=="
        );

        let custom = LlmClient::new(
            LlmProvider::Custom {
                base_url: "http://localhost:11434/v1/".into(),
            },
            "",
        )
        .unwrap();
        assert_eq!(
            custom.endpoint_url(),
            "http://localhost:11434/v1/chat/completions"
        );
        let openai_body = custom.build_request_body(&req, true);
        assert_eq!(openai_body["messages"].as_array().unwrap().len(), 2);
        assert_eq!(openai_body["stream_options"]["include_usage"], true);

        // Missing API key rejected for hosted providers
        assert!(matches!(
            LlmClient::new(LlmProvider::OpenRouter, ""),
            Err(LlmError::MissingApiKey("openrouter"))
        ));
        // Invalid custom endpoint rejected
        assert!(matches!(
            LlmClient::new(
                LlmProvider::Custom {
                    base_url: "ftp://invalid".into()
                },
                ""
            ),
            Err(LlmError::InvalidEndpoint(_))
        ));
    }

    #[test]
    fn normalizes_custom_local_endpoint_urls() {
        let cases = [
            (
                "http://localhost:11434",
                "http://localhost:11434/v1/chat/completions",
            ),
            (
                "http://localhost:11434/",
                "http://localhost:11434/v1/chat/completions",
            ),
            (
                "http://localhost:11434/v1",
                "http://localhost:11434/v1/chat/completions",
            ),
            (
                "http://localhost:11434/v1/",
                "http://localhost:11434/v1/chat/completions",
            ),
            (
                "http://localhost:11434/v1/chat/completions",
                "http://localhost:11434/v1/chat/completions",
            ),
            (
                "http://localhost:11434/v1/chat/completions/",
                "http://localhost:11434/v1/chat/completions",
            ),
            (
                "http://localhost:11434/api/chat",
                "http://localhost:11434/v1/chat/completions",
            ),
            (
                "http://localhost:11434/api",
                "http://localhost:11434/v1/chat/completions",
            ),
            (
                "http://localhost:1234/v1?foo=bar",
                "http://localhost:1234/v1/chat/completions?foo=bar",
            ),
            (
                "https://generativelanguage.googleapis.com/v1beta/openai",
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            ),
            (
                "https://example.com/custom/openai/v1",
                "https://example.com/custom/openai/v1/chat/completions",
            ),
        ];
        for (base_url, expected) in cases {
            let provider = LlmProvider::Custom {
                base_url: base_url.to_string(),
            };
            assert_eq!(
                provider.endpoint_url().unwrap(),
                expected,
                "base={base_url}"
            );
        }

        for bad in [
            "",
            "ftp://localhost:11434",
            "not a url",
            "localhost:11434",
            "http://",
        ] {
            let provider = LlmProvider::Custom {
                base_url: bad.to_string(),
            };
            assert!(
                matches!(provider.endpoint_url(), Err(LlmError::InvalidEndpoint(_))),
                "expected invalid endpoint for {bad:?}"
            );
        }
        assert_eq!(
            LlmProvider::OpenRouter.endpoint_url().unwrap(),
            OPENROUTER_URL
        );
        assert_eq!(LlmProvider::OpenAi.endpoint_url().unwrap(), OPENAI_URL);
        assert_eq!(
            LlmProvider::Anthropic.endpoint_url().unwrap(),
            ANTHROPIC_URL
        );
    }

    #[test]
    fn normalizes_api_keys_and_builds_provider_headers() {
        let or = LlmClient::new(LlmProvider::OpenRouter, "  Bearer sk-or-123\n").unwrap();
        let headers = or.build_headers().unwrap();
        assert_eq!(headers["authorization"], "Bearer sk-or-123");
        assert_eq!(headers["http-referer"], "https://aere.ai");
        assert_eq!(headers["x-title"], "Aere Cue");
        assert_eq!(headers["content-type"], "application/json");

        let anth = LlmClient::new(LlmProvider::Anthropic, " sk-ant-xyz ").unwrap();
        let headers = anth.build_headers().unwrap();
        assert_eq!(headers["x-api-key"], "sk-ant-xyz");
        assert_eq!(headers["anthropic-version"], ANTHROPIC_VERSION);
        assert!(!headers.contains_key("authorization"));

        let openai = LlmClient::new(LlmProvider::OpenAi, "Bearer sk-proj-abc").unwrap();
        let headers = openai.build_headers().unwrap();
        assert_eq!(headers["authorization"], "Bearer sk-proj-abc");

        let local = LlmClient::new(
            LlmProvider::Custom {
                base_url: "http://localhost:11434".into(),
            },
            "   ",
        )
        .unwrap();
        let headers = local.build_headers().unwrap();
        assert!(!headers.contains_key("authorization"));
        assert_eq!(headers["content-type"], "application/json");

        let local_with_key = LlmClient::new(
            LlmProvider::Custom {
                base_url: "http://localhost:11434".into(),
            },
            "local-key",
        )
        .unwrap();
        assert_eq!(
            local_with_key.build_headers().unwrap()["authorization"],
            "Bearer local-key"
        );

        // API key with interior newline must produce a clear error, not be dropped silently.
        let bad = LlmClient::new(LlmProvider::OpenRouter, "sk-or\nbad").unwrap();
        assert!(matches!(
            bad.build_headers(),
            Err(LlmError::InvalidApiKey { .. })
        ));

        // "Bearer " alone counts as a missing key for hosted providers.
        assert!(matches!(
            LlmClient::new(LlmProvider::Anthropic, "Bearer   "),
            Err(LlmError::MissingApiKey("anthropic"))
        ));
    }

    #[test]
    fn openai_body_handles_reasoning_models_tools_and_screenshots() {
        let openai = LlmClient::new(LlmProvider::OpenAi, "sk-test").unwrap();

        // Reasoning model uses max_completion_tokens and omits temperature.
        let mut req = LlmRequest::new("o3-mini", vec![LlmMessage::user("plan the next step")]);
        req.temperature = Some(0.7);
        let body = openai.build_request_body(&req, true);
        assert_eq!(body["max_completion_tokens"], 4096);
        assert!(body.get("max_tokens").is_none());
        assert!(body.get("temperature").is_none());
        assert_eq!(body["stream_options"]["include_usage"], true);

        // Non-reasoning model keeps max_tokens and clamps temperature.
        let mut req = LlmRequest::new("gpt-4o", vec![LlmMessage::user("hi")]);
        req.temperature = Some(5.0);
        let body = openai.build_request_body(&req, false);
        assert_eq!(body["max_tokens"], 4096);
        assert_eq!(body["temperature"], 2.0);
        assert!(body.get("stream_options").is_none());

        // OpenRouter keeps max_tokens/temperature even for OpenAI reasoning models.
        let or = LlmClient::new(LlmProvider::OpenRouter, "sk-or").unwrap();
        let mut req = LlmRequest::new("openai/o3-mini", vec![LlmMessage::user("hi")]);
        req.temperature = Some(0.2);
        let body = or.build_request_body(&req, true);
        assert_eq!(body["max_tokens"], 4096);
        assert!((body["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-6);

        // Screenshot normalization: data URL prefix, jpg alias, whitespace, empty skipped.
        let req = LlmRequest::new(
            "gpt-4o",
            vec![
                LlmMessage::system("sys").with_image(ImageAttachment {
                    media_type: "image/png".into(),
                    base64_data: "SHOULD_BE_IGNORED".into(),
                }),
                LlmMessage::user("look").with_images(vec![
                    ImageAttachment {
                        media_type: "image/jpg".into(),
                        base64_data: "data:image/jpeg;base64, /9j/ AB\nCD ".into(),
                    },
                    ImageAttachment {
                        media_type: "image/png".into(),
                        base64_data: "   ".into(),
                    },
                ]),
            ],
        );
        let body = openai.build_request_body(&req, true);
        assert_eq!(body["messages"][0]["content"], "sys");
        let parts = body["messages"][1]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[1]["type"], "image_url");
        assert_eq!(
            parts[1]["image_url"]["url"],
            "data:image/jpeg;base64,/9j/ABCD"
        );

        // Tool-call history formatting for OpenAI.
        let req = LlmRequest::new(
            "gpt-4o",
            vec![
                LlmMessage::user("open the page"),
                LlmMessage::assistant_with_tool_calls(
                    "",
                    vec![LlmToolCall::new(
                        "call_1",
                        "open_url",
                        "{\"url\":\"https://aere.ai\"}",
                    )],
                ),
                LlmMessage::tool_result("call_1", "opened"),
            ],
        );
        let body = openai.build_request_body(&req, true);
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs[1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(msgs[1]["tool_calls"][0]["type"], "function");
        assert_eq!(msgs[1]["tool_calls"][0]["function"]["name"], "open_url");
        assert_eq!(msgs[2]["role"], "tool");
        assert_eq!(msgs[2]["tool_call_id"], "call_1");
        assert_eq!(msgs[2]["content"], "opened");
    }

    #[test]
    fn anthropic_body_handles_system_merge_tools_images_and_temperature() {
        let anthropic = LlmClient::new(LlmProvider::Anthropic, "sk-ant").unwrap();
        let mut req = LlmRequest::new(
            "claude-sonnet-4",
            vec![
                LlmMessage::system("first system"),
                LlmMessage::system("   "),
                LlmMessage::system("second system"),
                LlmMessage::user("first user line"),
                LlmMessage::user("second user line").with_image(ImageAttachment {
                    media_type: "image/jpg".into(),
                    base64_data: "data:image/jpeg;base64,QUJD".into(),
                }),
                LlmMessage::assistant_with_tool_calls(
                    "Opening it",
                    vec![LlmToolCall::new(
                        "toolu_1",
                        "open_url",
                        "{\"url\":\"https://aere.ai\",}",
                    )],
                ),
                LlmMessage::tool_result("toolu_1", "ok"),
            ],
        );
        req.temperature = Some(3.0);
        let body = anthropic.build_request_body(&req, true);
        let sys_blocks = body["system"].as_array().unwrap();
        assert_eq!(sys_blocks.len(), 1);
        assert_eq!(sys_blocks[0]["type"], "text");
        assert_eq!(sys_blocks[0]["text"], "first system\n\nsecond system");
        assert_eq!(sys_blocks[0]["cache_control"]["type"], "ephemeral");
        assert_eq!(body["temperature"], 1.0);
        let messages = body["messages"].as_array().unwrap();
        // Two consecutive user messages merge into one user turn with both texts + image.
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["role"], "user");
        let first_blocks = messages[0]["content"].as_array().unwrap();
        assert!(
            first_blocks
                .iter()
                .any(|b| b["type"] == "text" && b["text"] == "first user line")
        );
        assert!(
            first_blocks
                .iter()
                .any(|b| b["type"] == "text" && b["text"] == "second user line")
        );
        let img = first_blocks.iter().find(|b| b["type"] == "image").unwrap();
        assert_eq!(img["source"]["media_type"], "image/jpeg");
        assert_eq!(img["source"]["data"], "QUJD");

        assert_eq!(messages[1]["role"], "assistant");
        let tool_use = messages[1]["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["type"] == "tool_use")
            .unwrap();
        assert_eq!(tool_use["id"], "toolu_1");
        assert_eq!(tool_use["name"], "open_url");
        // Trailing comma in tool arguments recovered into valid JSON object.
        assert_eq!(tool_use["input"]["url"], "https://aere.ai");

        assert_eq!(messages[2]["role"], "user");
        assert_eq!(messages[2]["content"][0]["type"], "tool_result");
        assert_eq!(messages[2]["content"][0]["tool_use_id"], "toolu_1");
        assert_eq!(messages[2]["content"][0]["content"], "ok");

        // Image-first ordering for a user message with text + screenshot.
        let req = LlmRequest::new(
            "claude-sonnet-4",
            vec![
                LlmMessage::user("describe")
                    .with_image(ImageAttachment::from_bytes("image/png", b"PNG")),
            ],
        );
        let body = anthropic.build_request_body(&req, true);
        assert_eq!(body["messages"][0]["content"][0]["type"], "image");
        assert_eq!(body["messages"][0]["content"][1]["type"], "text");
    }

    #[test]
    fn validates_requests_before_sending() {
        let anth = LlmClient::new(LlmProvider::Anthropic, "sk-ant").unwrap();
        let bad_model = LlmRequest::new("  ", vec![LlmMessage::user("hi")]);
        assert!(matches!(
            validate_request(&anth.provider, &bad_model),
            Err(LlmError::InvalidRequest(_))
        ));
        let zero_tokens = {
            let mut r = LlmRequest::new("claude-sonnet-4", vec![LlmMessage::user("hi")]);
            r.max_tokens = 0;
            r
        };
        assert!(matches!(
            validate_request(&anth.provider, &zero_tokens),
            Err(LlmError::InvalidRequest(_))
        ));
        let only_system = LlmRequest::new("claude-sonnet-4", vec![LlmMessage::system("sys")]);
        assert!(matches!(
            validate_request(&anth.provider, &only_system),
            Err(LlmError::InvalidRequest(_))
        ));
        let assistant_first = LlmRequest::new(
            "claude-sonnet-4",
            vec![LlmMessage::assistant("hello"), LlmMessage::user("hi")],
        );
        assert!(matches!(
            validate_request(&anth.provider, &assistant_first),
            Err(LlmError::InvalidRequest(_))
        ));
        // OpenAI allows assistant-first history.
        let openai = LlmClient::new(LlmProvider::OpenAi, "sk").unwrap();
        assert!(validate_request(&openai.provider, &assistant_first).is_ok());

        let tool_only = LlmRequest::new("gpt-4o", vec![LlmMessage::tool_result("call_1", "")]);
        assert!(validate_request(&openai.provider, &tool_only).is_ok());
    }

    #[test]
    fn extracts_and_recovers_json_actions_and_tool_arguments() {
        // Plain JSON
        let v = extract_json_object(r#"{"status":"done","summary":"ok"}"#).unwrap();
        assert_eq!(v["status"], "done");

        // Markdown fenced JSON with prose around it and trailing comma
        let raw = "Here is the plan:\n```json\n{\"status\":\"steps\",\"steps\":[{\"op\":\"press\",\"target\":\"Save\",},],}\n```\nThanks!";
        let v = extract_json_object(raw).unwrap();
        assert_eq!(v["steps"][0]["target"], "Save");

        // Braces inside string literals and smart quotes
        let raw = "{\u{201c}status\u{201d}:\u{201c}done\u{201d},\u{201c}summary\u{201d}:\u{201c}use {braces} safely\u{201d}}";
        let v = extract_json_object(raw).unwrap();
        assert_eq!(v["summary"], "use {braces} safely");

        // Unbalanced/mismatched braces before a valid object still recover
        let v = extract_json_object("oops } then {\"status\":\"done\",\"summary\":\"x\"}").unwrap();
        assert_eq!(v["summary"], "x");

        // Array is rejected by extract_json_object
        assert!(matches!(
            extract_json_object("[1,2,3]"),
            Err(LlmError::InvalidJson(_))
        ));
        assert!(matches!(
            extract_json_object("not json at all"),
            Err(LlmError::InvalidJson(_))
        ));

        // Tool arguments: empty -> {}, malformed recovered, non-object rejected
        assert_eq!(parse_tool_call_arguments("  ").unwrap(), json!({}));
        assert_eq!(parse_tool_call_arguments("null").unwrap(), json!({}));
        assert_eq!(
            parse_tool_call_arguments("{\"x\": 1,}").unwrap(),
            json!({"x": 1})
        );
        assert!(parse_tool_call_arguments("[1,2]").is_err());
        assert!(parse_tool_call_arguments("{broken").is_err());
    }

    #[test]
    fn stream_accumulator_assembles_text_parallel_tools_and_usage() {
        let mut acc = StreamAccumulator::new();
        acc.push(StreamEvent::Usage(TokenUsage::new(100, 0)));
        acc.push(StreamEvent::TextDelta("{\"ok\":".into()));
        acc.push(StreamEvent::ToolCallDelta {
            index: Some(0),
            id: Some("call_a".into()),
            name: Some("click".into()),
            arguments_delta: "{\"x\":".into(),
        });
        acc.push(StreamEvent::ToolCallDelta {
            index: Some(1),
            id: Some("call_b".into()),
            name: Some("type_text".into()),
            arguments_delta: "{\"text\":\"hi\"}".into(),
        });
        acc.push(StreamEvent::ToolCallDelta {
            index: Some(0),
            id: None,
            name: None,
            arguments_delta: "10}".into(),
        });
        acc.push(StreamEvent::Usage(TokenUsage::new(0, 25)));
        acc.push(StreamEvent::Done {
            stop_reason: Some("tool_calls".into()),
        });
        // Delta after Done is ignored
        acc.push(StreamEvent::TextDelta("trailing".into()));

        let (text, calls, usage) = acc.finish();
        assert_eq!(text, "{\"ok\":");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id.as_deref(), Some("call_a"));
        assert_eq!(calls[0].name.as_deref(), Some("click"));
        assert_eq!(calls[0].arguments, "{\"x\":10}");
        assert_eq!(calls[0].parsed_arguments().unwrap(), json!({"x": 10}));
        assert_eq!(calls[1].name.as_deref(), Some("type_text"));
        assert_eq!(usage.unwrap().output_tokens, 25);
        assert_eq!(acc.stop_reason.as_deref(), Some("tool_calls"));
        assert!(acc.is_done());

        // Anthropic-style id-less argument deltas attach to the preceding tool_use
        let mut acc = StreamAccumulator::new();
        acc.push(StreamEvent::ToolCallDelta {
            index: None,
            id: Some("toolu_1".into()),
            name: Some("open_url".into()),
            arguments_delta: String::new(),
        });
        acc.push(StreamEvent::ToolCallDelta {
            index: None,
            id: None,
            name: None,
            arguments_delta: "{\"url\":\"https://aere.ai\"}".into(),
        });
        let (_, calls, _) = acc.finish();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name.as_deref(), Some("open_url"));
        assert_eq!(calls[0].arguments, "{\"url\":\"https://aere.ai\"}");

        // Text JSON action parsing
        let mut acc = StreamAccumulator::new();
        acc.push(StreamEvent::TextDelta(
            "```json\n{\"status\":\"done\",\"summary\":\"All set\",}\n```".into(),
        ));
        acc.push(StreamEvent::Done { stop_reason: None });
        assert_eq!(acc.parse_json_action().unwrap()["summary"], "All set");
    }

    // ---- End-to-end mock HTTP server tests ----

    #[derive(Clone, Debug)]
    struct CapturedRequest {
        path: String,
        headers: HashMap<String, String>,
        body: String,
    }

    struct MockResponse {
        status: u16,
        headers: Vec<(String, String)>,
        chunks: Vec<(Vec<u8>, Duration)>,
        delay_before_headers: Duration,
    }

    impl MockResponse {
        fn json(status: u16, body: &str) -> Self {
            Self {
                status,
                headers: vec![("Content-Type".into(), "application/json".into())],
                chunks: vec![(body.as_bytes().to_vec(), Duration::ZERO)],
                delay_before_headers: Duration::ZERO,
            }
        }

        fn sse(body: &str) -> Self {
            Self {
                status: 200,
                headers: vec![("Content-Type".into(), "text/event-stream".into())],
                chunks: vec![(body.as_bytes().to_vec(), Duration::ZERO)],
                delay_before_headers: Duration::ZERO,
            }
        }

        fn sse_chunks(chunks: Vec<(&str, Duration)>) -> Self {
            Self {
                status: 200,
                headers: vec![("Content-Type".into(), "text/event-stream".into())],
                chunks: chunks
                    .into_iter()
                    .map(|(text, delay)| (text.as_bytes().to_vec(), delay))
                    .collect(),
                delay_before_headers: Duration::ZERO,
            }
        }

        fn with_header(mut self, name: &str, value: &str) -> Self {
            self.headers.push((name.into(), value.into()));
            self
        }

        fn delay_headers(mut self, delay: Duration) -> Self {
            self.delay_before_headers = delay;
            self
        }
    }

    struct MockServer {
        addr: std::net::SocketAddr,
        requests: Arc<Mutex<Vec<CapturedRequest>>>,
        handle: Option<JoinHandle<()>>,
    }

    impl MockServer {
        fn start(responses: Vec<MockResponse>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let requests: Arc<Mutex<Vec<CapturedRequest>>> = Arc::new(Mutex::new(Vec::new()));
            let requests_clone = Arc::clone(&requests);
            let handle = std::thread::spawn(move || {
                for response in responses {
                    let Ok((stream, _)) = listener.accept() else {
                        break;
                    };
                    handle_connection(stream, response, &requests_clone);
                }
            });
            Self {
                addr,
                requests,
                handle: Some(handle),
            }
        }

        fn start_concurrent(responses: Vec<MockResponse>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let requests: Arc<Mutex<Vec<CapturedRequest>>> = Arc::new(Mutex::new(Vec::new()));
            let requests_clone = Arc::clone(&requests);
            let handle = std::thread::spawn(move || {
                let mut workers = Vec::new();
                for response in responses {
                    let Ok((stream, _)) = listener.accept() else {
                        break;
                    };
                    let reqs = Arc::clone(&requests_clone);
                    workers.push(std::thread::spawn(move || {
                        handle_connection(stream, response, &reqs);
                    }));
                }
                for worker in workers {
                    let _ = worker.join();
                }
            });
            Self {
                addr,
                requests,
                handle: Some(handle),
            }
        }

        fn base_url(&self) -> String {
            format!("http://{}", self.addr)
        }

        fn requests(&self) -> Vec<CapturedRequest> {
            self.requests.lock().unwrap().clone()
        }

        fn join(mut self) {
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn handle_connection(
        mut stream: TcpStream,
        response: MockResponse,
        requests: &Mutex<Vec<CapturedRequest>>,
    ) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut raw = Vec::new();
        let mut temp = [0u8; 4096];
        let header_end;
        loop {
            match stream.read(&mut temp) {
                Ok(0) => {
                    header_end = raw.len();
                    break;
                }
                Ok(n) => {
                    raw.extend_from_slice(&temp[..n]);
                    if let Some(pos) = find_subslice(&raw, b"\r\n\r\n") {
                        header_end = pos + 4;
                        break;
                    }
                }
                Err(_) => {
                    header_end = raw.len();
                    break;
                }
            }
        }
        let head = String::from_utf8_lossy(&raw[..header_end.min(raw.len())]).to_string();
        let mut lines = head.split("\r\n");
        let request_line = lines.next().unwrap_or("").to_string();
        let path = request_line
            .split_whitespace()
            .nth(1)
            .unwrap_or("")
            .to_string();
        let mut headers = HashMap::new();
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
            }
        }
        let content_length = headers
            .get("content-length")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        while raw.len() < header_end + content_length {
            match stream.read(&mut temp) {
                Ok(0) => break,
                Ok(n) => raw.extend_from_slice(&temp[..n]),
                Err(_) => break,
            }
        }
        let body = String::from_utf8_lossy(&raw[header_end.min(raw.len())..]).to_string();
        let captured = CapturedRequest {
            path,
            headers,
            body,
        };
        // Record the captured request before writing the HTTP response so tests
        // inspecting `server.requests()` immediately after receiving the response
        // cannot race with the server thread.
        requests.lock().unwrap().push(captured);

        if !response.delay_before_headers.is_zero() {
            std::thread::sleep(response.delay_before_headers);
        }
        let total_len: usize = response.chunks.iter().map(|(c, _)| c.len()).sum();
        let mut out = format!(
            "HTTP/1.1 {} {}\r\n",
            response.status,
            reqwest::StatusCode::from_u16(response.status)
                .ok()
                .and_then(|s| s.canonical_reason())
                .unwrap_or("Status")
        );
        out.push_str(&format!("Content-Length: {total_len}\r\n"));
        out.push_str("Connection: close\r\n");
        for (name, value) in &response.headers {
            out.push_str(&format!("{name}: {value}\r\n"));
        }
        out.push_str("\r\n");
        let _ = stream.write_all(out.as_bytes());
        let _ = stream.flush();
        for (chunk, delay) in &response.chunks {
            if !delay.is_zero() {
                std::thread::sleep(*delay);
            }
            if stream.write_all(chunk).is_err() {
                break;
            }
            let _ = stream.flush();
        }
    }

    fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack
            .windows(needle.len())
            .position(|window| window == needle)
    }

    fn fast_options() -> LlmClientOptions {
        LlmClientOptions {
            max_retries: 3,
            initial_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(5),
            request_timeout: Duration::from_secs(5),
            idle_timeout: Duration::from_secs(5),
            connect_timeout: Duration::from_secs(2),
            hedge_enabled: true,
            hedge_delay_override: None,
            hedge_allow_local: false,
        }
    }

    fn expect_stream_err(result: Result<LlmEventStream, LlmError>) -> LlmError {
        match result {
            Ok(_) => panic!("expected stream_chat to fail"),
            Err(err) => err,
        }
    }

    async fn collect_stream(mut stream: LlmEventStream) -> Result<Vec<StreamEvent>, LlmError> {
        let mut events = Vec::new();
        while let Some(item) = stream.next().await {
            events.push(item?);
        }
        Ok(events)
    }

    #[tokio::test]
    async fn custom_openai_stream_end_to_end_with_split_chunks() {
        // Build the SSE wire payload from real JSON so multi-byte UTF-8 content is valid.
        let chunk1 = json!({"choices": [{"delta": {"content": "{\"status\":\"done\","}}]});
        let chunk2 = json!({"choices": [{"delta": {"content": "\"summary\":\"héllo 🦀\"}"}, "finish_reason": "stop"}]});
        let chunk3 =
            json!({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 10}});
        let wire =
            format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: {chunk3}\n\ndata: [DONE]\n\n");
        // Split in the middle of a UTF-8 sequence and an SSE frame.
        let bytes = wire.as_bytes();
        let split_at = wire.find('é').unwrap() + 1;
        let server = MockServer::start(vec![MockResponse {
            status: 200,
            headers: vec![("Content-Type".into(), "text/event-stream".into())],
            chunks: vec![
                (bytes[..split_at].to_vec(), Duration::ZERO),
                (bytes[split_at..].to_vec(), Duration::ZERO),
            ],
            delay_before_headers: Duration::ZERO,
        }]);

        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let client = LlmClient::with_options(provider, "", fast_options()).unwrap();
        let req = LlmRequest::new("llama3.2", vec![LlmMessage::user("what is on screen?")]);
        let stream = client.stream_chat(&req).await.unwrap();
        let events = collect_stream(stream).await.unwrap();

        let mut acc = StreamAccumulator::new();
        for ev in &events {
            acc.push(ev.clone());
        }
        assert_eq!(acc.parse_json_action().unwrap()["summary"], "héllo 🦀");
        assert_eq!(acc.usage.unwrap().input_tokens, 50);
        assert_eq!(acc.usage.unwrap().output_tokens, 10);

        let requests = server.requests();
        assert_eq!(requests.len(), 1);
        // Bare host base URL without /v1 was normalized to /v1/chat/completions.
        assert_eq!(requests[0].path, "/v1/chat/completions");
        assert!(!requests[0].headers.contains_key("authorization"));
        let sent: Value = serde_json::from_str(&requests[0].body).unwrap();
        assert_eq!(sent["model"], "llama3.2");
        assert_eq!(sent["stream"], true);
        assert_eq!(sent["stream_options"]["include_usage"], true);
        server.join();
    }

    #[tokio::test]
    async fn retries_429_with_retry_after_then_succeeds() {
        let server = MockServer::start(vec![
            MockResponse::json(
                429,
                r#"{"error":{"message":"Rate limit exceeded, retry soon","type":"rate_limit_exceeded"}}"#,
            )
            .with_header("Retry-After", "0"),
            MockResponse::sse(
                "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n",
            ),
        ]);
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let client = LlmClient::with_options(provider, "", fast_options()).unwrap();
        let req = LlmRequest::new("m", vec![LlmMessage::user("hi")]);
        let stream = client.stream_chat(&req).await.unwrap();
        let events = collect_stream(stream).await.unwrap();
        assert!(events.contains(&StreamEvent::TextDelta("ok".into())));
        assert_eq!(server.requests().len(), 2);
        server.join();
    }

    #[tokio::test]
    async fn retries_transient_5xx_until_success_and_reports_exhaustion() {
        // 503 then 529 then success
        let server = MockServer::start(vec![
            MockResponse::json(503, "Service Unavailable"),
            MockResponse::json(
                529,
                r#"{"error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            ),
            MockResponse::sse(
                "data: {\"choices\":[{\"delta\":{\"content\":\"yes\"}}]}\n\ndata: [DONE]\n\n",
            ),
        ]);
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let client = LlmClient::with_options(provider, "", fast_options()).unwrap();
        let req = LlmRequest::new("m", vec![LlmMessage::user("hi")]);
        let stream = client.stream_chat(&req).await.unwrap();
        let events = collect_stream(stream).await.unwrap();
        assert!(events.contains(&StreamEvent::TextDelta("yes".into())));
        assert_eq!(server.requests().len(), 3);
        server.join();

        // Exhausted retries produce a friendly temporarily-unavailable message.
        let server = MockServer::start(vec![
            MockResponse::json(500, r#"{"error":{"message":"boom"}}"#),
            MockResponse::json(500, r#"{"error":{"message":"boom"}}"#),
        ]);
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let opts = LlmClientOptions {
            max_retries: 1,
            ..fast_options()
        };
        let client = LlmClient::with_options(provider, "", opts).unwrap();
        let err = expect_stream_err(client.stream_chat(&req).await);
        match err {
            LlmError::ApiError { status, message } => {
                assert_eq!(status, 500);
                assert!(message.contains("temporarily unavailable"));
                assert!(message.contains("boom"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(server.requests().len(), 2);
        server.join();
    }

    #[tokio::test]
    async fn auth_and_model_errors_are_friendly_and_not_retried() {
        let server = MockServer::start(vec![MockResponse::json(
            401,
            r#"{"error":{"message":"No auth credentials found","code":401}}"#,
        )]);
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let client = LlmClient::with_options(provider, "bad-key", fast_options()).unwrap();
        let req = LlmRequest::new("m", vec![LlmMessage::user("hi")]);
        let err = expect_stream_err(client.stream_chat(&req).await);
        match err {
            LlmError::ApiError { status, message } => {
                assert_eq!(status, 401);
                assert!(message.contains("Authentication failed"));
                assert!(message.contains("No auth credentials found"));
                assert!(message.contains("API key"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(server.requests().len(), 1, "401 must not be retried");
        server.join();

        let server = MockServer::start(vec![MockResponse::json(
            404,
            r#"{"error":{"message":"gpt-999 is not a valid model ID"}}"#,
        )]);
        // Use custom endpoint to point at mock while preserving 404 mapping.
        let client = LlmClient::with_options(
            LlmProvider::Custom {
                base_url: server.base_url(),
            },
            "sk-test",
            fast_options(),
        )
        .unwrap();
        let err = expect_stream_err(client.stream_chat(&req).await);
        match err {
            LlmError::ApiError { status, message } => {
                assert_eq!(status, 404);
                assert!(message.contains("not found"));
                assert!(message.contains("valid model ID"));
                assert!(message.contains("Verify the model ID"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(server.requests().len(), 1);
        server.join();
    }

    #[tokio::test]
    async fn stream_options_rejection_falls_back_without_it() {
        let server = MockServer::start(vec![
            MockResponse::json(
                400,
                r#"{"error":{"message":"Unrecognized request argument supplied: stream_options"}}"#,
            ),
            MockResponse::sse(
                "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n",
            ),
        ]);
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let client = LlmClient::with_options(provider, "", fast_options()).unwrap();
        let req = LlmRequest::new("m", vec![LlmMessage::user("hi")]);
        let stream = client.stream_chat(&req).await.unwrap();
        let events = collect_stream(stream).await.unwrap();
        assert!(events.contains(&StreamEvent::TextDelta("ok".into())));

        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        let first: Value = serde_json::from_str(&requests[0].body).unwrap();
        let second: Value = serde_json::from_str(&requests[1].body).unwrap();
        assert!(first.get("stream_options").is_some());
        assert!(second.get("stream_options").is_none());
        assert_eq!(first["messages"], second["messages"]);
        server.join();
    }

    #[tokio::test]
    async fn non_stream_json_fallback_and_200_json_error() {
        let server = MockServer::start(vec![
            MockResponse::json(
                200,
                r#"{"choices":[{"message":{"content":"{\"status\":\"done\",\"summary\":\"done\"}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#,
            ),
            MockResponse::json(200, r#"{"error":{"code":401,"message":"Invalid API key"}}"#),
        ]);
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let client = LlmClient::with_options(provider, "", fast_options()).unwrap();
        let req = LlmRequest::new("m", vec![LlmMessage::user("hi")]);
        let stream = client.stream_chat(&req).await.unwrap();
        let events = collect_stream(stream).await.unwrap();
        assert!(events.contains(&StreamEvent::TextDelta(
            "{\"status\":\"done\",\"summary\":\"done\"}".into()
        )));
        assert!(events.contains(&StreamEvent::Usage(TokenUsage::new(10, 5))));
        assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));

        let err = expect_stream_err(client.stream_chat(&req).await);
        match err {
            LlmError::ApiError { status, message } => {
                assert_eq!(status, 401);
                assert!(message.contains("Invalid API key"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
        server.join();
    }

    #[tokio::test]
    async fn mislabeled_json_body_without_content_type_still_parses_at_eof() {
        let server = MockServer::start(vec![MockResponse {
            status: 200,
            headers: vec![("Content-Type".into(), "text/plain".into())],
            chunks: vec![(
                br#"{"choices":[{"message":{"content":"hello"},"finish_reason":"stop"}]}"#.to_vec(),
                Duration::ZERO,
            )],
            delay_before_headers: Duration::ZERO,
        }]);
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let client = LlmClient::with_options(provider, "", fast_options()).unwrap();
        let req = LlmRequest::new("m", vec![LlmMessage::user("hi")]);
        let events = collect_stream(client.stream_chat(&req).await.unwrap())
            .await
            .unwrap();
        assert!(events.contains(&StreamEvent::TextDelta("hello".into())));
        assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));
        server.join();
    }

    #[tokio::test]
    async fn empty_and_truncated_streams_do_not_hang_silently() {
        // Empty 200 body -> EmptyResponse
        let server = MockServer::start(vec![MockResponse::sse("")]);
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let client = LlmClient::with_options(provider, "", fast_options()).unwrap();
        let req = LlmRequest::new("m", vec![LlmMessage::user("hi")]);
        let err = collect_stream(client.stream_chat(&req).await.unwrap())
            .await
            .unwrap_err();
        assert!(matches!(err, LlmError::EmptyResponse { .. }));
        server.join();

        // Stream with content but no finish_reason/[DONE] gets a synthetic Done.
        let server = MockServer::start(vec![MockResponse::sse(
            "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
        )]);
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let client = LlmClient::with_options(provider, "", fast_options()).unwrap();
        let events = collect_stream(client.stream_chat(&req).await.unwrap())
            .await
            .unwrap();
        assert!(events.contains(&StreamEvent::TextDelta("partial".into())));
        assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));
        server.join();
    }

    #[tokio::test]
    async fn header_timeout_and_idle_stream_timeout_return_clear_errors() {
        let req = LlmRequest::new("m", vec![LlmMessage::user("hi")]);

        // Header timeout: server stalls before sending headers.
        let server = MockServer::start(vec![
            MockResponse::sse("data: [DONE]\n\n").delay_headers(Duration::from_millis(400)),
        ]);
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let opts = LlmClientOptions {
            max_retries: 0,
            request_timeout: Duration::from_millis(80),
            ..fast_options()
        };
        let client = LlmClient::with_options(provider, "", opts).unwrap();
        let err = match client.stream_chat(&req).await {
            Ok(_) => panic!("expected timeout"),
            Err(err) => err,
        };
        assert!(matches!(err, LlmError::Timeout { stage, .. } if stage.contains("headers")));
        server.join();

        // Idle stream timeout: first chunk arrives, then server stalls.
        let server = MockServer::start(vec![MockResponse::sse_chunks(vec![
            (
                "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
                Duration::ZERO,
            ),
            ("data: [DONE]\n\n", Duration::from_millis(500)),
        ])]);
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let opts = LlmClientOptions {
            max_retries: 0,
            idle_timeout: Duration::from_millis(80),
            ..fast_options()
        };
        let client = LlmClient::with_options(provider, "", opts).unwrap();
        let stream = client.stream_chat(&req).await.unwrap();
        let events = collect_stream(stream).await;
        match events {
            Err(LlmError::Timeout { stage, .. }) => {
                assert!(stage.contains("stream"));
            }
            other => panic!("expected stream timeout, got {other:?}"),
        }
        server.join();
    }

    #[tokio::test]
    async fn anthropic_and_openrouter_end_to_end_via_custom_transport_headers() {
        // Anthropic request/response formatting through a mock endpoint is exercised
        // on Custom provider; verify Anthropic body builder + parser separately,
        // and verify OpenRouter headers are sent over the wire using a mock server.
        let server = MockServer::start(vec![MockResponse::sse(
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n",
        )]);
        // Point an OpenAI-custom client with a key at the mock and verify bearer + body.
        let provider = LlmProvider::Custom {
            base_url: server.base_url(),
        };
        let client = LlmClient::with_options(provider, "Bearer sk-local", fast_options()).unwrap();
        let req = LlmRequest::new(
            "local-model",
            vec![
                LlmMessage::system("sys"),
                LlmMessage::user("hello").with_image(ImageAttachment {
                    media_type: "image/png".into(),
                    base64_data: "UE5H".into(),
                }),
            ],
        );
        let events = collect_stream(client.stream_chat(&req).await.unwrap())
            .await
            .unwrap();
        assert!(events.contains(&StreamEvent::TextDelta("hi".into())));
        let requests = server.requests();
        assert_eq!(
            requests[0].headers.get("authorization").unwrap(),
            "Bearer sk-local"
        );
        let sent: Value = serde_json::from_str(&requests[0].body).unwrap();
        assert_eq!(sent["messages"][1]["content"][1]["type"], "image_url");
        assert_eq!(
            sent["messages"][1]["content"][1]["image_url"]["url"],
            "data:image/png;base64,UE5H"
        );
        server.join();

        // OpenRouter header shape on a constructed client (no live network).
        let or = LlmClient::new(LlmProvider::OpenRouter, "sk-or-key").unwrap();
        let headers = or.build_headers().unwrap();
        assert_eq!(headers["authorization"], "Bearer sk-or-key");
        assert_eq!(headers["http-referer"], "https://aere.ai");
        assert_eq!(headers["x-title"], "Aere Cue");

        // Anthropic header shape on a constructed client.
        let anth = LlmClient::new(LlmProvider::Anthropic, "sk-ant-key").unwrap();
        let headers = anth.build_headers().unwrap();
        assert_eq!(headers["x-api-key"], "sk-ant-key");
        assert_eq!(headers["anthropic-version"], ANTHROPIC_VERSION);
        assert!(headers.get("authorization").is_none());
    }

    #[tokio::test]
    async fn network_failure_reports_friendly_error_without_retrying_to_infinity() {
        // Bind and immediately drop a listener to get a closed local port.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let provider = LlmProvider::Custom {
            base_url: format!("http://{addr}"),
        };
        let opts = LlmClientOptions {
            max_retries: 0,
            // Windows retransmits loopback SYNs for ~2s before reporting a refused
            // connection; leave headroom so the OS error surfaces instead of our
            // own connect/request timeout firing first.
            connect_timeout: Duration::from_secs(10),
            request_timeout: Duration::from_secs(15),
            ..fast_options()
        };
        let client = LlmClient::with_options(provider, "", opts).unwrap();
        let req = LlmRequest::new("m", vec![LlmMessage::user("hi")]);
        let err = match client.stream_chat(&req).await {
            Ok(_) => panic!("expected network error"),
            Err(err) => err,
        };
        match err {
            LlmError::Network { provider, message } => {
                assert!(provider.contains("custom"));
                assert!(
                    message.contains("could not connect")
                        || message.contains("failed")
                        || message.contains("timed out"),
                    "unexpected network error message: {message}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn detects_jpeg_and_png_data_urls_from_magic_bytes() {
        let jpeg_bytes = [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F'];
        let png_bytes = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00];

        assert_eq!(detect_image_media_type(&jpeg_bytes), "image/jpeg");
        assert_eq!(detect_image_media_type(&png_bytes), "image/png");
        assert_eq!(detect_image_media_type(b"unknown"), "image/png");

        let jpeg_auto = ImageAttachment::from_bytes_auto(&jpeg_bytes);
        assert_eq!(jpeg_auto.media_type, "image/jpeg");
        let png_auto = ImageAttachment::from_bytes_auto(&png_bytes);
        assert_eq!(png_auto.media_type, "image/png");

        // Even when a caller passes JPEG bytes labeled as "image/png" (e.g. via PngFrame),
        // normalize_image auto-corrects to image/jpeg for both OpenRouter and Anthropic.
        let mislabeled_jpeg = ImageAttachment::from_bytes("image/png", &jpeg_bytes);
        let mislabeled_png = ImageAttachment::from_bytes("image/jpeg", &png_bytes);

        let or = LlmClient::new(LlmProvider::OpenRouter, "sk-or").unwrap();
        let req = LlmRequest::new(
            "anthropic/claude-sonnet-4",
            vec![
                LlmMessage::user("look")
                    .with_image(mislabeled_jpeg.clone())
                    .with_image(mislabeled_png.clone()),
            ],
        );
        let body = or.build_request_body(&req, true);
        let parts = body["messages"][0]["content"].as_array().unwrap();
        assert!(
            parts[1]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/jpeg;base64,/9j/")
        );
        assert!(
            parts[2]["image_url"]["url"]
                .as_str()
                .unwrap()
                .starts_with("data:image/png;base64,iVBORw")
        );

        let anth = LlmClient::new(LlmProvider::Anthropic, "sk-ant").unwrap();
        let anth_body = anth.build_request_body(&req, true);
        let blocks = anth_body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(blocks[0]["source"]["media_type"], "image/jpeg");
        assert_eq!(blocks[1]["source"]["media_type"], "image/png");
    }

    #[test]
    fn prunes_screenshots_from_older_turns_keeping_only_latest() {
        let img1 = ImageAttachment::from_bytes_auto(&[0xFF, 0xD8, 0xFF, 0xE0, 0x01]);
        let img2 = ImageAttachment::from_bytes_auto(&[0xFF, 0xD8, 0xFF, 0xE0, 0x02]);
        let img3 = ImageAttachment::from_bytes_auto(&[0x89, 0x50, 0x4E, 0x47, 0x03]);

        let messages = vec![
            LlmMessage::system("You are Cue."),
            LlmMessage::user("Turn 1").with_image(img1.clone()),
            LlmMessage::assistant("{\"status\":\"steps\",\"steps\":[]}"),
            LlmMessage::user("Turn 2").with_image(img2.clone()),
            LlmMessage::assistant("{\"status\":\"steps\",\"steps\":[]}"),
            LlmMessage::user("Turn 3").with_image(img3.clone()),
        ];

        // Direct helper check
        let pruned = prune_old_screenshots(&messages);
        assert!(pruned[1].images.is_empty());
        assert_eq!(pruned[1].content, "Turn 1");
        assert!(pruned[3].images.is_empty());
        assert_eq!(pruned[3].content, "Turn 2");
        assert_eq!(pruned[5].images, vec![img3.clone()]);

        // OpenRouter body: only Turn 3 has an image_url block; Turn 1 & Turn 2 are plain text.
        let or = LlmClient::new(LlmProvider::OpenRouter, "sk-or").unwrap();
        let req = LlmRequest::new("anthropic/claude-sonnet-4", messages.clone());
        let body = or.build_request_body(&req, true);
        let wire_msgs = body["messages"].as_array().unwrap();
        assert_eq!(wire_msgs[1]["content"], "Turn 1");
        assert_eq!(wire_msgs[3]["content"], "Turn 2");
        let turn3_parts = wire_msgs[5]["content"].as_array().unwrap();
        assert!(turn3_parts.iter().any(|p| p["type"] == "image_url"));

        // Anthropic body: only the final user turn carries an image block.
        let anth = LlmClient::new(LlmProvider::Anthropic, "sk-ant").unwrap();
        let anth_body = anth.build_request_body(&req, true);
        let anth_msgs = anth_body["messages"].as_array().unwrap();
        assert!(
            !anth_msgs[0]["content"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b["type"] == "image")
        );
        assert!(
            !anth_msgs[2]["content"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b["type"] == "image")
        );
        assert!(
            anth_msgs[4]["content"]
                .as_array()
                .unwrap()
                .iter()
                .any(|b| b["type"] == "image")
        );

        // Retry correction text-only user turn after an image turn preserves that image.
        let retry_messages = vec![
            LlmMessage::system("sys"),
            LlmMessage::user("Turn 1").with_image(img1),
            LlmMessage::assistant("bad json"),
            LlmMessage::user("Please reply with raw JSON"),
        ];
        let retry_pruned = prune_old_screenshots(&retry_messages);
        assert_eq!(retry_pruned[1].images.len(), 1);
    }

    #[test]
    fn adds_ephemeral_prompt_caching_for_anthropic_and_openrouter_routes() {
        let msgs = vec![
            LlmMessage::system("Static planner system prompt"),
            LlmMessage::user("Open Discord"),
        ];

        // Anthropic: system array with ephemeral cache_control.
        let anth = LlmClient::new(LlmProvider::Anthropic, "sk-ant").unwrap();
        let anth_body =
            anth.build_request_body(&LlmRequest::new("claude-sonnet-4", msgs.clone()), true);
        assert_eq!(
            anth_body["system"],
            json!([{
                "type": "text",
                "text": "Static planner system prompt",
                "cache_control": { "type": "ephemeral" }
            }])
        );

        // OpenRouter Claude & DeepSeek routes: multipart system content with cache_control.
        let or = LlmClient::new(LlmProvider::OpenRouter, "sk-or").unwrap();
        for model in [
            "anthropic/claude-sonnet-4",
            "deepseek/deepseek-v4.1-flash-1214",
            "google/gemini-2.5-flash",
        ] {
            let body = or.build_request_body(&LlmRequest::new(model, msgs.clone()), true);
            assert_eq!(
                body["messages"][0]["content"],
                json!([{
                    "type": "text",
                    "text": "Static planner system prompt",
                    "cache_control": { "type": "ephemeral" }
                }]),
                "expected ephemeral cache_control for OpenRouter model {model}"
            );
        }

        // Direct OpenAI & Custom local endpoints keep plain string system content.
        let openai = LlmClient::new(LlmProvider::OpenAi, "sk-test").unwrap();
        let openai_body = openai.build_request_body(&LlmRequest::new("gpt-4o", msgs.clone()), true);
        assert_eq!(
            openai_body["messages"][0]["content"],
            "Static planner system prompt"
        );

        let local = LlmClient::new(
            LlmProvider::Custom {
                base_url: "http://localhost:11434/v1".into(),
            },
            "",
        )
        .unwrap();
        let local_body = local.build_request_body(&LlmRequest::new("llama3.2", msgs), true);
        assert_eq!(
            local_body["messages"][0]["content"],
            "Static planner system prompt"
        );
    }

    #[test]
    fn reuses_shared_pooled_http_client_across_llm_clients() {
        let c1 = LlmClient::new(LlmProvider::OpenRouter, "sk-or-1").unwrap();
        let c2 = LlmClient::new(LlmProvider::Anthropic, "sk-ant-2").unwrap();
        assert!(SHARED_HTTP_CLIENT.get().is_some());
        assert_eq!(c1.options(), c2.options());
    }

    #[test]
    fn compact_planner_request_applies_max_tokens_with_prompt_caching() {
        let msgs = vec![
            LlmMessage::system("Static planner system prompt"),
            LlmMessage::user("Goal: Open Calculator"),
        ];
        let req = LlmRequest::new("anthropic/claude-sonnet-4", msgs.clone()).with_max_tokens(384);
        assert_eq!(req.max_tokens, 384);

        let or = LlmClient::new(LlmProvider::OpenRouter, "sk-or").unwrap();
        let or_body = or.build_request_body(&req, true);
        assert_eq!(or_body["max_tokens"], 384);
        assert_eq!(
            or_body["messages"][0]["content"][0]["cache_control"],
            json!({ "type": "ephemeral" })
        );

        let anth = LlmClient::new(LlmProvider::Anthropic, "sk-ant").unwrap();
        let anth_req = LlmRequest::new("claude-sonnet-4", msgs).with_max_tokens(384);
        let anth_body = anth.build_request_body(&anth_req, true);
        assert_eq!(anth_body["max_tokens"], 384);
        assert_eq!(
            anth_body["system"][0]["cache_control"],
            json!({ "type": "ephemeral" })
        );
    }

    #[test]
    fn openrouter_short_planner_turn_disables_reasoning_for_hybrid_models() {
        let msgs = vec![
            LlmMessage::system("Return JSON."),
            LlmMessage::user("Goal: Open Calculator"),
        ];
        let or = LlmClient::new(LlmProvider::OpenRouter, "sk-or").unwrap();

        // Interactive planner budgets (384, 2048, 4096) all disable hidden reasoning
        // for OpenRouter hybrid-reasoning models so output tokens aren't consumed silently.
        for tokens in [384u32, 2048, 4096] {
            let req = LlmRequest::new("deepseek/deepseek-v4.1-flash-1214", msgs.clone())
                .with_max_tokens(tokens);
            let body = or.build_request_body(&req, true);
            assert_eq!(
                body["reasoning"],
                json!({ "effort": "none" }),
                "expected reasoning.effort=none at max_tokens={tokens}"
            );
        }

        // Above the interactive threshold (>4096), reasoning is left to the provider default.
        let long_deepseek = LlmRequest::new("deepseek/deepseek-v4.1-flash-1214", msgs.clone())
            .with_max_tokens(8192);
        let long_body = or.build_request_body(&long_deepseek, true);
        assert!(long_body.get("reasoning").is_none());

        // Non-hybrid models (e.g. Claude) do not receive a forced reasoning override.
        let claude_req = LlmRequest::new("anthropic/claude-sonnet-4", msgs).with_max_tokens(2048);
        let claude_body = or.build_request_body(&claude_req, true);
        assert!(claude_body.get("reasoning").is_none());

        // Explicit CUE_OPENROUTER_REASONING_EFFORT override takes precedence.
        assert_eq!(
            resolve_openrouter_reasoning_effort_from(
                "deepseek/deepseek-v4.1-flash-1214",
                2048,
                Some("low")
            ),
            Some("low")
        );
        assert_eq!(
            resolve_openrouter_reasoning_effort_from(
                "deepseek/deepseek-v4.1-flash-1214",
                2048,
                Some("default")
            ),
            None
        );
        assert_eq!(
            resolve_openrouter_reasoning_effort_from(
                "deepseek/deepseek-v4.1-flash-1214",
                2048,
                None
            ),
            Some("none")
        );
    }

    #[test]
    fn json_mode_serializes_response_format_when_supported_and_preserves_backwards_compat() {
        let msgs = vec![
            LlmMessage::system("Return a JSON object."),
            LlmMessage::user("Goal: Open Calculator"),
        ];

        // Default json_mode is false and omits response_format.
        let default_req = LlmRequest::new("deepseek/deepseek-v4.1-flash-1214", msgs.clone());
        assert!(!default_req.json_mode);
        let or = LlmClient::new(LlmProvider::OpenRouter, "sk-or").unwrap();
        assert!(
            or.build_request_body(&default_req, true)
                .get("response_format")
                .is_none()
        );

        // Legacy serialized LlmRequest JSON without `json_mode` deserializes cleanly.
        let legacy_json =
            r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"max_tokens":512}"#;
        let parsed: LlmRequest = serde_json::from_str(legacy_json).unwrap();
        assert!(!parsed.json_mode);

        // Enabling json_mode sends response_format: {"type": "json_object"} on OpenRouter
        // for supported models, OpenAI, and Custom endpoints.
        let json_req = default_req.with_json_mode(true);
        let or_body = or.build_request_body(&json_req, true);
        assert_eq!(or_body["response_format"], json!({ "type": "json_object" }));

        let openai = LlmClient::new(LlmProvider::OpenAi, "sk-oa").unwrap();
        let oa_req = LlmRequest::new("gpt-4o", msgs.clone()).with_json_mode(true);
        assert_eq!(
            openai.build_request_body(&oa_req, true)["response_format"],
            json!({ "type": "json_object" })
        );

        // Anthropic/Claude via OpenRouter omits response_format to avoid 400 rejections.
        let or_claude =
            LlmRequest::new("anthropic/claude-sonnet-4", msgs.clone()).with_json_mode(true);
        assert!(
            or.build_request_body(&or_claude, true)
                .get("response_format")
                .is_none()
        );

        // Direct Anthropic Messages API does not include OpenAI response_format.
        let anth = LlmClient::new(LlmProvider::Anthropic, "sk-ant").unwrap();
        let anth_req = LlmRequest::new("claude-sonnet-4", msgs).with_json_mode(true);
        assert!(
            anth.build_request_body(&anth_req, true)
                .get("response_format")
                .is_none()
        );
    }

    #[tokio::test]
    async fn openrouter_empty_content_sse_retries_once_with_reasoning_none() {
        // First response: HTTP 200 SSE where reasoning consumed the budget and content is empty.
        // Second response: HTTP 200 SSE with actual JSON content after reasoning.effort=none retry.
        let server = MockServer::start(vec![
            MockResponse::sse(
                "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\",\"reasoning\":\"hidden thinking\"}}]}\n\n\
                 data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":2048}}\n\n\
                 data: [DONE]\n\n",
            ),
            MockResponse::sse(
                "data: {\"choices\":[{\"delta\":{\"content\":\"{\\\"done\\\":true,\\\"summary\\\":\\\"ok\\\"}\"}}]}\n\n\
                 data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
                 data: [DONE]\n\n",
            ),
        ]);

        let mut client =
            LlmClient::with_options(LlmProvider::OpenRouter, "sk-or-test", fast_options()).unwrap();
        client.endpoint_url = format!("{}/v1/chat/completions", server.base_url());

        // Use max_tokens > 4096 so the first request has no reasoning field, proving the retry injects it.
        let req = LlmRequest::new(
            "deepseek/deepseek-v4.1-flash-1214",
            vec![LlmMessage::user("Return JSON")],
        )
        .with_max_tokens(8192);

        let events = collect_stream(client.stream_chat(&req).await.unwrap())
            .await
            .unwrap();
        let mut acc = StreamAccumulator::new();
        for ev in events {
            acc.push(ev);
        }
        assert_eq!(acc.text, "{\"done\":true,\"summary\":\"ok\"}");

        let requests = server.requests();
        assert_eq!(requests.len(), 2, "expected exactly 1 automatic retry");
        let first_body: Value = serde_json::from_str(&requests[0].body).unwrap();
        let second_body: Value = serde_json::from_str(&requests[1].body).unwrap();
        assert!(first_body.get("reasoning").is_none());
        assert_eq!(second_body["reasoning"], json!({ "effort": "none" }));
        server.join();
    }

    #[tokio::test]
    async fn openrouter_empty_content_json_retries_once_and_does_not_loop() {
        // Case 1: Empty JSON response -> retries once with reasoning.effort=none -> succeeds.
        let server = MockServer::start(vec![
            MockResponse::json(
                200,
                r#"{"choices":[{"message":{"role":"assistant","content":"","reasoning":"spent all tokens"},"finish_reason":"length"}]}"#,
            ),
            MockResponse::json(
                200,
                r#"{"choices":[{"message":{"role":"assistant","content":"{\"done\":true}"},"finish_reason":"stop"}]}"#,
            ),
        ]);

        let mut client =
            LlmClient::with_options(LlmProvider::OpenRouter, "sk-or-test", fast_options()).unwrap();
        client.endpoint_url = format!("{}/v1/chat/completions", server.base_url());

        let req = LlmRequest::new(
            "deepseek/deepseek-v4.1-flash-1214",
            vec![LlmMessage::user("Return JSON")],
        )
        .with_max_tokens(8192);

        let events = collect_stream(client.stream_chat(&req).await.unwrap())
            .await
            .unwrap();
        assert!(events.contains(&StreamEvent::TextDelta("{\"done\":true}".into())));
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        let second_body: Value = serde_json::from_str(&requests[1].body).unwrap();
        assert_eq!(second_body["reasoning"], json!({ "effort": "none" }));
        server.join();

        // Case 2: Both responses return empty content -> retries at most once (2 requests total).
        let server_empty = MockServer::start(vec![
            MockResponse::sse(
                "data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n",
            ),
            MockResponse::sse(
                "data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n",
            ),
        ]);
        let mut client2 =
            LlmClient::with_options(LlmProvider::OpenRouter, "sk-or-test", fast_options()).unwrap();
        client2.endpoint_url = format!("{}/v1/chat/completions", server_empty.base_url());

        let events2 = collect_stream(client2.stream_chat(&req).await.unwrap())
            .await
            .unwrap();
        assert!(
            events2
                .iter()
                .any(|e| matches!(e, StreamEvent::Done { .. }))
        );
        assert_eq!(server_empty.requests().len(), 2);
        server_empty.join();
    }

    #[test]
    fn ttft_tracker_computes_rolling_median_and_clamps_hedge_delay() {
        let tracker = TtftTracker::new();
        let model = "anthropic/claude-sonnet-4";

        // Fewer than 3 samples -> default 8s hedge delay.
        assert_eq!(tracker.sample_count(model), 0);
        assert_eq!(tracker.median_ttft(model), None);
        assert_eq!(tracker.hedge_delay(model), Duration::from_secs(8));

        tracker.record(model, Duration::from_secs(1));
        assert_eq!(tracker.hedge_delay(model), Duration::from_secs(8));

        tracker.record(model, Duration::from_secs(2));
        assert_eq!(tracker.hedge_delay(model), Duration::from_secs(8));

        // 3 samples [1s, 2s, 3s] -> median 2s -> 2s * 3 = 6s (inside [5s, 20s]).
        tracker.record("  Anthropic/Claude-Sonnet-4  ", Duration::from_secs(3));
        assert_eq!(tracker.sample_count(model), 3);
        assert_eq!(tracker.median_ttft(model), Some(Duration::from_secs(2)));
        assert_eq!(tracker.hedge_delay(model), Duration::from_secs(6));

        // Even sample count [1s, 2s, 3s, 6s] -> median (2s + 3s) / 2 = 2500ms -> *3 = 7500ms.
        tracker.record(model, Duration::from_secs(6));
        assert_eq!(
            tracker.median_ttft(model),
            Some(Duration::from_millis(2500))
        );
        assert_eq!(tracker.hedge_delay(model), Duration::from_millis(7500));

        // Lower clamp at 5s for fast models (median 500ms * 3 = 1.5s -> clamped to 5s).
        let fast_model = "deepseek/deepseek-v4.1-flash";
        for ms in [400, 500, 600] {
            tracker.record(fast_model, Duration::from_millis(ms));
        }
        assert_eq!(
            tracker.median_ttft(fast_model),
            Some(Duration::from_millis(500))
        );
        assert_eq!(tracker.hedge_delay(fast_model), Duration::from_secs(5));

        // Upper clamp at 20s for slow models (median 10s * 3 = 30s -> clamped to 20s).
        let slow_model = "openai/o3";
        for secs in [9, 10, 11] {
            tracker.record(slow_model, Duration::from_secs(secs));
        }
        assert_eq!(
            tracker.median_ttft(slow_model),
            Some(Duration::from_secs(10))
        );
        assert_eq!(tracker.hedge_delay(slow_model), Duration::from_secs(20));

        // Rolling 15-sample window evicts oldest entries.
        let rolling = "google/gemini-2.5-flash";
        for _ in 0..15 {
            tracker.record(rolling, Duration::from_secs(10));
        }
        assert_eq!(tracker.sample_count(rolling), 15);
        assert_eq!(tracker.hedge_delay(rolling), Duration::from_secs(20));

        // Push 15 fast 2s samples -> all old 10s samples evicted.
        for _ in 0..15 {
            tracker.record(rolling, Duration::from_secs(2));
        }
        assert_eq!(tracker.sample_count(rolling), 15);
        assert_eq!(tracker.median_ttft(rolling), Some(Duration::from_secs(2)));
        assert_eq!(tracker.hedge_delay(rolling), Duration::from_secs(6));
    }

    #[test]
    fn identifies_local_loopback_endpoints_for_hedge_exclusion() {
        for local in [
            "http://127.0.0.1:11434/v1/chat/completions",
            "http://127.0.0.42:8080/v1/chat/completions",
            "http://localhost:11434/v1/chat/completions",
            "http://LOCALHOST:8000/v1/chat/completions",
            "http://foo.localhost:8000/v1/chat/completions",
            "http://[::1]:11434/v1/chat/completions",
        ] {
            assert!(is_local_endpoint_url(local), "expected local: {local}");
        }

        for cloud in [
            OPENROUTER_URL,
            OPENAI_URL,
            ANTHROPIC_URL,
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "https://api.example.com/v1/chat/completions",
        ] {
            assert!(!is_local_endpoint_url(cloud), "expected cloud: {cloud}");
        }
    }

    #[tokio::test]
    async fn hedged_retry_beats_stalled_mock_server_and_records_ttft() {
        // Request 1 stalls 800ms before sending headers; hedged request 2 responds immediately.
        let server = MockServer::start_concurrent(vec![
            MockResponse::sse(
                "data: {\"choices\":[{\"delta\":{\"content\":\"slow-primary\"}}]}\n\ndata: [DONE]\n\n",
            )
            .delay_headers(Duration::from_millis(800)),
            MockResponse::sse(
                "data: {\"choices\":[{\"delta\":{\"content\":\"fast-hedge\"}}]}\n\ndata: [DONE]\n\n",
            ),
        ]);

        let tracker = Arc::new(TtftTracker::new());
        let opts = LlmClientOptions {
            max_retries: 0,
            request_timeout: Duration::from_secs(3),
            hedge_enabled: true,
            hedge_delay_override: Some(Duration::from_millis(60)),
            hedge_allow_local: true,
            ..fast_options()
        };
        let client = LlmClient::with_options(
            LlmProvider::Custom {
                base_url: server.base_url(),
            },
            "",
            opts,
        )
        .unwrap()
        .with_ttft_tracker(Arc::clone(&tracker));

        let req = LlmRequest::new("hedged-model", vec![LlmMessage::user("hi")]);
        let started = Instant::now();
        let stream = client.stream_chat(&req).await.unwrap();
        let events = collect_stream(stream).await.unwrap();
        let elapsed = started.elapsed();

        assert!(
            events.contains(&StreamEvent::TextDelta("fast-hedge".into())),
            "expected hedged retry to win, got {events:?}"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "hedged retry should finish well before stalled 800ms primary (took {elapsed:?})"
        );
        assert_eq!(tracker.sample_count("hedged-model"), 1);
        assert_eq!(server.requests().len(), 2);
        server.join();
    }

    #[tokio::test]
    async fn localhost_endpoint_is_excluded_from_hedging_by_default() {
        // Primary stalls 150ms (> 30ms hedge_delay_override), but because the mock
        // binds to 127.0.0.1 and hedge_allow_local is false, zero hedge requests fire.
        let server = MockServer::start(vec![
            MockResponse::sse(
                "data: {\"choices\":[{\"delta\":{\"content\":\"local-only\"}}]}\n\ndata: [DONE]\n\n",
            )
            .delay_headers(Duration::from_millis(150)),
        ]);

        let opts = LlmClientOptions {
            max_retries: 0,
            request_timeout: Duration::from_secs(3),
            hedge_enabled: true,
            hedge_delay_override: Some(Duration::from_millis(30)),
            hedge_allow_local: false,
            ..fast_options()
        };
        let client = LlmClient::with_options(
            LlmProvider::Custom {
                base_url: server.base_url(),
            },
            "",
            opts,
        )
        .unwrap();

        let req = LlmRequest::new("local-llama", vec![LlmMessage::user("hi")]);
        let events = collect_stream(client.stream_chat(&req).await.unwrap())
            .await
            .unwrap();
        assert!(events.contains(&StreamEvent::TextDelta("local-only".into())));
        assert_eq!(
            server.requests().len(),
            1,
            "localhost requests must never trigger hedged retries"
        );
        server.join();
    }

    #[test]
    fn multi_image_serialization_supports_2_to_6_images_across_providers() {
        let make_images = |count: usize| -> Vec<ImageAttachment> {
            (0..count)
                .map(|i| {
                    let bytes: Vec<u8> = match i % 3 {
                        0 => vec![0xFF, 0xD8, 0xFF, 0xE0, i as u8],
                        1 => vec![0x89, 0x50, 0x4E, 0x47, i as u8],
                        _ => vec![
                            b'R', b'I', b'F', b'F', 0, 0, 0, 0, b'W', b'E', b'B', b'P', i as u8,
                        ],
                    };
                    ImageAttachment::from_bytes_auto(&bytes)
                })
                .collect()
        };

        let providers: Vec<(&str, LlmClient, &str, bool)> = vec![
            (
                "openrouter",
                LlmClient::new(LlmProvider::OpenRouter, "sk-or").unwrap(),
                "google/gemini-2.5-flash",
                false,
            ),
            (
                "openai",
                LlmClient::new(LlmProvider::OpenAi, "sk-oa").unwrap(),
                "gpt-4o",
                false,
            ),
            (
                "anthropic",
                LlmClient::new(LlmProvider::Anthropic, "sk-ant").unwrap(),
                "claude-sonnet-4",
                true,
            ),
            (
                "google_openai_compat",
                LlmClient::new(
                    LlmProvider::Custom {
                        base_url: "https://generativelanguage.googleapis.com/v1beta/openai".into(),
                    },
                    "AIza-test",
                )
                .unwrap(),
                "gemini-2.5-flash",
                false,
            ),
        ];

        for count in [2usize, 4, 6] {
            let images = make_images(count);
            let messages = vec![
                LlmMessage::system("Visual history filmstrip planner"),
                LlmMessage::user(format!("Inspect {count} frames")).with_images(images.clone()),
            ];
            assert_eq!(count_serialized_images(&messages), count);

            for (label, client, model, is_anthropic) in &providers {
                let req = LlmRequest::new(*model, messages.clone());
                let body = client.build_request_body(&req, true);
                if *is_anthropic {
                    let blocks = body["messages"][0]["content"].as_array().unwrap();
                    let img_blocks: Vec<&Value> =
                        blocks.iter().filter(|b| b["type"] == "image").collect();
                    assert_eq!(
                        img_blocks.len(),
                        count,
                        "{label} should serialize all {count} images"
                    );
                    for (idx, (block, expected)) in img_blocks.iter().zip(images.iter()).enumerate()
                    {
                        assert_eq!(
                            block["source"]["media_type"], expected.media_type,
                            "{label} image {idx} media_type mismatch"
                        );
                        assert_eq!(
                            block["source"]["data"], expected.base64_data,
                            "{label} image {idx} base64 mismatch"
                        );
                    }
                } else {
                    let parts = body["messages"][1]["content"].as_array().unwrap();
                    assert_eq!(parts[0]["type"], "text");
                    let img_parts: Vec<&Value> =
                        parts.iter().filter(|p| p["type"] == "image_url").collect();
                    assert_eq!(
                        img_parts.len(),
                        count,
                        "{label} should serialize all {count} images"
                    );
                    for (idx, (part, expected)) in img_parts.iter().zip(images.iter()).enumerate() {
                        let expected_url = format!(
                            "data:{};base64,{}",
                            expected.media_type, expected.base64_data
                        );
                        assert_eq!(
                            part["image_url"]["url"], expected_url,
                            "{label} image {idx} data URL mismatch"
                        );
                    }
                }
            }
        }
    }
}
