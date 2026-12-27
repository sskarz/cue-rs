//! Async streaming LLM client (`LlmClient`) with SSE parsing for OpenRouter,
//! Anthropic Messages, OpenAI Chat Completions, and custom OpenAI-compatible endpoints.

use std::collections::VecDeque;
use std::pin::Pin;

use base64::Engine as _;
use futures::stream::{self, Stream, StreamExt};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tracing::debug;
use url::Url;

use crate::spending::TokenUsage;

const OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/chat/completions";
const OPENAI_URL: &str = "https://api.openai.com/v1/chat/completions";
const ANTHROPIC_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Boxed async stream of [`StreamEvent`]s returned by [`LlmClient::stream_chat`].
pub type LlmEventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, LlmError>> + Send>>;

/// Errors returned by [`LlmClient`] and SSE parsers.
#[derive(Debug, Error)]
pub enum LlmError {
    #[error("HTTP request error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("JSON parse/serialize error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("provider API returned HTTP {status}: {message}")]
    ApiError { status: u16, message: String },
    #[error("missing API key for provider {0}")]
    MissingApiKey(&'static str),
    #[error("invalid custom endpoint URL '{0}'")]
    InvalidEndpoint(String),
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
}

impl LlmProvider {
    pub fn label(&self) -> &'static str {
        match self {
            LlmProvider::OpenRouter => "openrouter",
            LlmProvider::Anthropic => "anthropic",
            LlmProvider::OpenAi => "openai",
            LlmProvider::Custom { .. } => "custom",
        }
    }

    /// Resolves the full HTTP endpoint URL for this provider.
    pub fn endpoint_url(&self) -> Result<String, LlmError> {
        match self {
            LlmProvider::OpenRouter => Ok(OPENROUTER_URL.to_string()),
            LlmProvider::Anthropic => Ok(ANTHROPIC_URL.to_string()),
            LlmProvider::OpenAi => Ok(OPENAI_URL.to_string()),
            LlmProvider::Custom { base_url } => {
                let trimmed = base_url.trim().trim_end_matches('/');
                let parsed =
                    Url::parse(trimmed).map_err(|_| LlmError::InvalidEndpoint(base_url.clone()))?;
                if parsed.scheme() != "http" && parsed.scheme() != "https" {
                    return Err(LlmError::InvalidEndpoint(base_url.clone()));
                }
                if trimmed.ends_with("/chat/completions") {
                    Ok(trimmed.to_string())
                } else {
                    Ok(format!("{trimmed}/chat/completions"))
                }
            }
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

/// Base64-encoded image attachment (e.g. desktop screenshot).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageAttachment {
    pub media_type: String,
    pub base64_data: String,
}

impl ImageAttachment {
    /// Encodes raw image bytes (e.g. PNG/JPEG) to base64.
    pub fn from_bytes(media_type: impl Into<String>, bytes: &[u8]) -> Self {
        Self {
            media_type: media_type.into(),
            base64_data: base64::engine::general_purpose::STANDARD.encode(bytes),
        }
    }
}

/// Single conversation message with optional image attachments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmMessage {
    pub role: LlmRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageAttachment>,
}

impl LlmMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::System,
            content: content.into(),
            images: Vec::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::User,
            content: content.into(),
            images: Vec::new(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: LlmRole::Assistant,
            content: content.into(),
            images: Vec::new(),
        }
    }

    pub fn with_image(mut self, image: ImageAttachment) -> Self {
        self.images.push(image);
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
}

impl LlmRequest {
    pub fn new(model: impl Into<String>, messages: Vec<LlmMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            max_tokens: 4096,
            temperature: None,
        }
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
#[derive(Debug, Default)]
pub struct SseParser {
    line_buf: String,
    current_event: Option<String>,
    data_lines: Vec<String>,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds an arbitrary byte slice (potentially split mid-line or mid-event) and returns
    /// any complete [`RawSseEvent`]s produced.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Vec<RawSseEvent> {
        let text = String::from_utf8_lossy(chunk);
        self.push_str(&text)
    }

    /// Feeds a UTF-8 string chunk and returns any complete [`RawSseEvent`]s produced.
    pub fn push_str(&mut self, chunk: &str) -> Vec<RawSseEvent> {
        let mut events = Vec::new();
        self.line_buf.push_str(chunk);

        while let Some(pos) = self.line_buf.find('\n') {
            let mut line = self.line_buf.drain(..=pos).collect::<String>();
            if line.ends_with('\n') {
                line.pop();
            }
            if line.ends_with('\r') {
                line.pop();
            }
            if let Some(ev) = self.process_line(&line) {
                events.push(ev);
            }
        }
        events
    }

    /// Flushes any trailing buffered event at EOF.
    pub fn finish(&mut self) -> Vec<RawSseEvent> {
        let mut events = Vec::new();
        if !self.line_buf.is_empty() {
            let mut tail = std::mem::take(&mut self.line_buf);
            if tail.ends_with('\r') {
                tail.pop();
            }
            if let Some(ev) = self.process_line(&tail) {
                events.push(ev);
            }
        }
        if let Some(ev) = self.flush_event() {
            events.push(ev);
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

/// Parses a single OpenAI / OpenRouter / Custom OpenAI-compatible SSE `data:` payload.
pub fn parse_openai_sse_event(data: &str) -> Result<Vec<StreamEvent>, LlmError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed == "[DONE]" {
        return Ok(vec![StreamEvent::Done { stop_reason: None }]);
    }

    let value: Value = serde_json::from_str(trimmed)?;
    let mut events = Vec::new();

    if let Some(usage) = value.get("usage").and_then(Value::as_object) {
        let input_tokens = usage
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let output_tokens = usage
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cache_read_tokens = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if input_tokens > 0 || output_tokens > 0 || cache_read_tokens > 0 {
            events.push(StreamEvent::Usage(TokenUsage {
                input_tokens,
                output_tokens,
                cache_read_tokens,
            }));
        }
    }

    if let Some(choice) = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
    {
        if let Some(delta) = choice.get("delta") {
            if let Some(content) = delta.get("content").and_then(Value::as_str)
                && !content.is_empty()
            {
                events.push(StreamEvent::TextDelta(content.to_string()));
            }
            if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for call in tool_calls {
                    let id = call.get("id").and_then(Value::as_str).map(String::from);
                    let func = call.get("function");
                    let name = func
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .map(String::from);
                    let arguments_delta = func
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if id.is_some() || name.is_some() || !arguments_delta.is_empty() {
                        events.push(StreamEvent::ToolCallDelta {
                            id,
                            name,
                            arguments_delta,
                        });
                    }
                }
            }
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

/// Parses a single Anthropic Messages API SSE event (`event:` + `data:`).
pub fn parse_anthropic_sse_event(
    event_type: Option<&str>,
    data: &str,
) -> Result<Vec<StreamEvent>, LlmError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let value: Value = serde_json::from_str(trimmed)?;
    let kind = event_type
        .or_else(|| value.get("type").and_then(Value::as_str))
        .unwrap_or("");

    let mut events = Vec::new();
    match kind {
        "message_start" => {
            if let Some(usage) = value
                .get("message")
                .and_then(|m| m.get("usage"))
                .and_then(Value::as_object)
            {
                let input_tokens = usage
                    .get("input_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let output_tokens = usage
                    .get("output_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let cache_read_tokens = usage
                    .get("cache_read_input_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                if input_tokens > 0 || output_tokens > 0 || cache_read_tokens > 0 {
                    events.push(StreamEvent::Usage(TokenUsage {
                        input_tokens,
                        output_tokens,
                        cache_read_tokens,
                    }));
                }
            }
        }
        "content_block_start" => {
            if let Some(block) = value.get("content_block")
                && block.get("type").and_then(Value::as_str) == Some("tool_use")
            {
                let id = block.get("id").and_then(Value::as_str).map(String::from);
                let name = block.get("name").and_then(Value::as_str).map(String::from);
                events.push(StreamEvent::ToolCallDelta {
                    id,
                    name,
                    arguments_delta: String::new(),
                });
            }
        }
        "content_block_delta" => {
            if let Some(delta) = value.get("delta") {
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        if let Some(text) = delta.get("text").and_then(Value::as_str)
                            && !text.is_empty()
                        {
                            events.push(StreamEvent::TextDelta(text.to_string()));
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(partial) = delta.get("partial_json").and_then(Value::as_str)
                            && !partial.is_empty()
                        {
                            events.push(StreamEvent::ToolCallDelta {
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
            if let Some(usage) = value.get("usage").and_then(Value::as_object) {
                let output_tokens = usage
                    .get("output_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                if output_tokens > 0 {
                    events.push(StreamEvent::Usage(TokenUsage {
                        input_tokens: 0,
                        output_tokens,
                        cache_read_tokens: 0,
                    }));
                }
            }
            if let Some(stop_reason) = value
                .get("delta")
                .and_then(|d| d.get("stop_reason"))
                .and_then(Value::as_str)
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
            let message = value
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("Anthropic SSE error")
                .to_string();
            return Err(LlmError::ApiError {
                status: 500,
                message,
            });
        }
        _ => {}
    }
    Ok(events)
}

/// Async streaming LLM client supporting OpenRouter, Anthropic, OpenAI, and custom endpoints.
#[derive(Debug, Clone)]
pub struct LlmClient {
    http: reqwest::Client,
    provider: LlmProvider,
    api_key: String,
    endpoint_url: String,
}

impl LlmClient {
    /// Creates a new `LlmClient` for `provider` and `api_key`.
    /// Custom endpoints allow an empty API key (e.g. local Ollama/vLLM); hosted providers require one.
    pub fn new(provider: LlmProvider, api_key: impl Into<String>) -> Result<Self, LlmError> {
        let api_key = api_key.into();
        if api_key.trim().is_empty() && !matches!(provider, LlmProvider::Custom { .. }) {
            return Err(LlmError::MissingApiKey(provider.label()));
        }
        let endpoint_url = provider.endpoint_url()?;
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(90))
            .build()?;
        Ok(Self {
            http,
            provider,
            api_key,
            endpoint_url,
        })
    }

    pub fn provider(&self) -> &LlmProvider {
        &self.provider
    }

    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    /// Builds the provider-specific JSON request body.
    pub fn build_request_body(&self, req: &LlmRequest, stream: bool) -> Value {
        match self.provider {
            LlmProvider::Anthropic => build_anthropic_body(req, stream),
            LlmProvider::OpenRouter | LlmProvider::OpenAi | LlmProvider::Custom { .. } => {
                build_openai_body(req, stream)
            }
        }
    }

    /// Sends a streaming chat completion request and yields normalized [`StreamEvent`]s.
    pub async fn stream_chat(&self, req: &LlmRequest) -> Result<LlmEventStream, LlmError> {
        let body = self.build_request_body(req, true);
        let headers = self.build_headers()?;

        debug!(
            provider = self.provider.label(),
            endpoint = %self.endpoint_url,
            model = %req.model,
            "Starting streaming LLM request"
        );

        let response = self
            .http
            .post(&self.endpoint_url)
            .headers(headers)
            .json(&body)
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let message = response.text().await.unwrap_or_default();
            return Err(LlmError::ApiError {
                status: status.as_u16(),
                message,
            });
        }

        let provider = self.provider.clone();
        let byte_stream = response.bytes_stream();

        struct StreamState<S> {
            byte_stream: S,
            parser: SseParser,
            pending: VecDeque<Result<StreamEvent, LlmError>>,
            provider: LlmProvider,
            finished: bool,
        }

        let state = StreamState {
            byte_stream,
            parser: SseParser::new(),
            pending: VecDeque::new(),
            provider,
            finished: false,
        };

        let event_stream = stream::unfold(state, |mut st| async move {
            loop {
                if let Some(item) = st.pending.pop_front() {
                    return Some((item, st));
                }
                if st.finished {
                    return None;
                }
                match st.byte_stream.next().await {
                    Some(Ok(bytes)) => {
                        let raw_events = st.parser.push_bytes(&bytes);
                        enqueue_parsed(&st.provider, raw_events, &mut st.pending);
                    }
                    Some(Err(err)) => {
                        st.finished = true;
                        return Some((Err(LlmError::Http(err)), st));
                    }
                    None => {
                        st.finished = true;
                        let tail_events = st.parser.finish();
                        enqueue_parsed(&st.provider, tail_events, &mut st.pending);
                    }
                }
            }
        });

        Ok(Box::pin(event_stream))
    }

    fn build_headers(&self) -> Result<HeaderMap, LlmError> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));

        match self.provider {
            LlmProvider::Anthropic => {
                if let Ok(val) = HeaderValue::from_str(&self.api_key) {
                    headers.insert("x-api-key", val);
                }
                headers.insert(
                    "anthropic-version",
                    HeaderValue::from_static(ANTHROPIC_VERSION),
                );
            }
            LlmProvider::OpenRouter => {
                if let Ok(val) = HeaderValue::from_str(&format!("Bearer {}", self.api_key)) {
                    headers.insert(AUTHORIZATION, val);
                }
                headers.insert("http-referer", HeaderValue::from_static("https://aere.ai"));
                headers.insert("x-title", HeaderValue::from_static("Aere Cue"));
            }
            LlmProvider::OpenAi | LlmProvider::Custom { .. } => {
                if !self.api_key.trim().is_empty()
                    && let Ok(val) = HeaderValue::from_str(&format!("Bearer {}", self.api_key))
                {
                    headers.insert(AUTHORIZATION, val);
                }
            }
        }
        Ok(headers)
    }
}

fn enqueue_parsed(
    provider: &LlmProvider,
    raw_events: Vec<RawSseEvent>,
    pending: &mut VecDeque<Result<StreamEvent, LlmError>>,
) {
    for raw in raw_events {
        let parsed = match provider {
            LlmProvider::Anthropic => parse_anthropic_sse_event(raw.event.as_deref(), &raw.data),
            LlmProvider::OpenRouter | LlmProvider::OpenAi | LlmProvider::Custom { .. } => {
                parse_openai_sse_event(&raw.data)
            }
        };
        match parsed {
            Ok(evs) => {
                for ev in evs {
                    pending.push_back(Ok(ev));
                }
            }
            Err(err) => pending.push_back(Err(err)),
        }
    }
}

fn build_openai_body(req: &LlmRequest, stream: bool) -> Value {
    let messages: Vec<Value> = req
        .messages
        .iter()
        .map(|msg| {
            if msg.images.is_empty() {
                json!({
                    "role": msg.role.as_str(),
                    "content": msg.content,
                })
            } else {
                let mut parts = vec![json!({
                    "type": "text",
                    "text": msg.content,
                })];
                for img in &msg.images {
                    parts.push(json!({
                        "type": "image_url",
                        "image_url": {
                            "url": format!("data:{};base64,{}", img.media_type, img.base64_data)
                        }
                    }));
                }
                json!({
                    "role": msg.role.as_str(),
                    "content": parts,
                })
            }
        })
        .collect();

    let mut body = json!({
        "model": req.model,
        "messages": messages,
        "max_tokens": req.max_tokens,
        "stream": stream,
    });
    if stream {
        body["stream_options"] = json!({ "include_usage": true });
    }
    if let Some(temp) = req.temperature {
        body["temperature"] = json!(temp);
    }
    body
}

fn build_anthropic_body(req: &LlmRequest, stream: bool) -> Value {
    let mut system_parts = Vec::new();
    let mut messages = Vec::new();

    for msg in &req.messages {
        if msg.role == LlmRole::System {
            system_parts.push(msg.content.as_str());
            continue;
        }
        let role = match msg.role {
            LlmRole::Assistant => "assistant",
            _ => "user",
        };
        if msg.images.is_empty() {
            messages.push(json!({
                "role": role,
                "content": msg.content,
            }));
        } else {
            let mut blocks = Vec::new();
            for img in &msg.images {
                blocks.push(json!({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": img.media_type,
                        "data": img.base64_data,
                    }
                }));
            }
            if !msg.content.is_empty() {
                blocks.push(json!({
                    "type": "text",
                    "text": msg.content,
                }));
            }
            messages.push(json!({
                "role": role,
                "content": blocks,
            }));
        }
    }

    let mut body = json!({
        "model": req.model,
        "max_tokens": req.max_tokens,
        "messages": messages,
        "stream": stream,
    });
    if !system_parts.is_empty() {
        body["system"] = json!(system_parts.join("\n\n"));
    }
    if let Some(temp) = req.temperature {
        body["temperature"] = json!(temp);
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_sse_across_arbitrary_chunk_boundaries() {
        let wire = concat!(
            ": keep-alive\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Cue!\"}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"function\":{\"name\":\"click\",\"arguments\":\"{\\\"x\\\":10}\"}}]}}]}\n\n",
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
                    id: Some("call_1".into()),
                    name: Some("click".into()),
                    arguments_delta: "{\"x\":10}".into(),
                },
                StreamEvent::Usage(TokenUsage {
                    input_tokens: 120,
                    output_tokens: 35,
                    cache_read_tokens: 40,
                }),
                StreamEvent::Done {
                    stop_reason: Some("tool_calls".into()),
                },
                StreamEvent::Done { stop_reason: None },
            ]
        );
    }

    #[test]
    fn parses_anthropic_messages_sse_stream() {
        let wire = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":200,\"output_tokens\":0,\"cache_read_input_tokens\":50}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Opening Safari\"}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"open_url\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"url\\\":\\\"https://example.com\\\"}\"}}\n\n",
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
                    input_tokens: 200,
                    output_tokens: 0,
                    cache_read_tokens: 50,
                }),
                StreamEvent::TextDelta("Opening Safari".into()),
                StreamEvent::ToolCallDelta {
                    id: Some("toolu_1".into()),
                    name: Some("open_url".into()),
                    arguments_delta: String::new(),
                },
                StreamEvent::ToolCallDelta {
                    id: None,
                    name: None,
                    arguments_delta: "{\"url\":\"https://example.com\"}".into(),
                },
                StreamEvent::Usage(TokenUsage {
                    input_tokens: 0,
                    output_tokens: 42,
                    cache_read_tokens: 0,
                }),
                StreamEvent::Done {
                    stop_reason: Some("tool_use".into()),
                },
                StreamEvent::Done { stop_reason: None },
            ]
        );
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
        assert_eq!(body["system"], "You are Cue.");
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
}
