//! Chrome/Chromium Manifest V3 Native Messaging protocol encoder and decoder.
//!
//! Each message is framed as a 4-byte unsigned little-endian length prefix (`u32`)
//! followed by that exact number of UTF-8 JSON bytes.
//!
//! On top of the framing primitives this module provides the pieces needed to run
//! a reliable request/response session over a native messaging pipe:
//!
//! * async timeout wrappers ([`read_native_message_async_with_timeout`],
//!   [`write_native_message_async_with_timeout`]),
//! * request/response correlation and deadline tracking ([`RequestCorrelator`]), and
//! * a reconnect backoff policy ([`ReconnectPolicy`]) driven by
//!   [`BridgeError::requires_reconnect`].

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Chrome/Edge/Firefox limit for messages sent from the native host to the browser extension (1 MiB).
pub const MAX_HOST_TO_EXTENSION_BYTES: usize = 1024 * 1024;

/// Maximum message size accepted from the browser extension (64 MiB).
pub const MAX_EXTENSION_TO_HOST_BYTES: usize = 64 * 1024 * 1024;

/// Initial allocation cap when reading a framed payload, preventing an unverified
/// length prefix from immediately reserving tens of MiB before bytes actually arrive.
const INITIAL_READ_CAPACITY_BYTES: usize = 64 * 1024;

/// Errors returned while encoding, decoding, or correlating Native Messaging frames.
#[derive(Debug, Error)]
pub enum BridgeError {
    #[error("I/O error on native messaging stream: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid JSON payload in native message: {0}")]
    Json(#[from] serde_json::Error),
    #[error("native message length prefix was 0 bytes")]
    EmptyMessage,
    #[error("native message size {len} bytes exceeds limit of {max} bytes")]
    MessageTooLarge { len: usize, max: usize },
    #[error("unexpected EOF while reading native message")]
    UnexpectedEof,
    #[error("timed out waiting for native messaging I/O after {timeout_ms} ms")]
    Timeout { timeout_ms: u128 },
    #[error("native messaging stream closed before a response arrived")]
    ConnectionClosed,
    #[error("response id '{actual}' does not match request id '{expected}'")]
    UnexpectedResponseId { expected: String, actual: String },
    #[error("response id '{0}' does not match any pending request")]
    UnknownRequestId(String),
    #[error("request id '{0}' is already pending")]
    DuplicateRequestId(String),
    #[error("invalid bridge request: {0}")]
    InvalidRequest(String),
    #[error("browser extension reported an error for request '{id}': {message}")]
    Remote { id: String, message: String },
    #[error("malformed bridge response: {0}")]
    InvalidResponse(String),
}

impl BridgeError {
    /// Returns `true` when the stream may be desynchronized or unusable after this error
    /// and the caller should reconnect instead of continuing to read/write frames.
    ///
    /// * `true`: I/O failures, truncated frames, timeouts (a partially read frame may still
    ///   be in flight), closed connections, and oversized inbound frames (the declared payload
    ///   was not drained, so the next 4 bytes would be payload data instead of a length prefix).
    /// * `false`: frame-level errors where the complete frame was already consumed
    ///   ([`BridgeError::Json`], [`BridgeError::EmptyMessage`]) or application-level
    ///   correlation/remote errors. The stream remains aligned and can keep being read.
    ///
    /// Note: an encode-side [`BridgeError::MessageTooLarge`] is returned before any bytes are
    /// written, so the stream is untouched in that case.
    pub const fn requires_reconnect(&self) -> bool {
        matches!(
            self,
            Self::Io(_)
                | Self::UnexpectedEof
                | Self::Timeout { .. }
                | Self::MessageTooLarge { .. }
                | Self::ConnectionClosed
        )
    }

    /// Convenience inverse of [`BridgeError::requires_reconnect`].
    pub const fn is_recoverable(&self) -> bool {
        !self.requires_reconnect()
    }
}

/// Typed command sent from Aere Cue to the Manifest V3 browser extension.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgeRequest {
    pub id: String,
    pub command: BrowserCommand,
}

impl BridgeRequest {
    /// Creates a request with an explicit correlation `id`.
    pub fn new(id: impl Into<String>, command: BrowserCommand) -> Self {
        Self {
            id: id.into(),
            command,
        }
    }
}

/// Supported Manifest V3 extension actions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BrowserCommand {
    Ping,
    GetActiveTab,
    QueryDom { selector: String },
    ClickSelector { selector: String },
    FillSelector { selector: String, value: String },
    EvalScript { script: String },
}

/// Typed reply returned by the Manifest V3 browser extension.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgeResponse {
    pub id: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl BridgeResponse {
    /// Creates a successful response carrying `data`.
    pub fn success(id: impl Into<String>, data: serde_json::Value) -> Self {
        Self {
            id: id.into(),
            ok: true,
            data: Some(data),
            error: None,
        }
    }

    /// Creates a failure response carrying an error message.
    pub fn failure(id: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            ok: false,
            data: None,
            error: Some(error.into()),
        }
    }

    /// Returns `true` only when the extension reported success and no error text.
    pub fn is_success(&self) -> bool {
        self.ok && self.error.is_none()
    }
}

/// Validates that `response` belongs to `expected_id` and is internally consistent.
///
/// A response that sets `ok: true` while also carrying an `error` string is rejected as
/// malformed because it would silently hide an extension-side failure.
pub fn correlate_response(
    expected_id: &str,
    response: BridgeResponse,
) -> Result<BridgeResponse, BridgeError> {
    if response.id != expected_id {
        return Err(BridgeError::UnexpectedResponseId {
            expected: expected_id.to_string(),
            actual: response.id,
        });
    }
    if response.ok && response.error.is_some() {
        return Err(BridgeError::InvalidResponse(format!(
            "response '{}' set ok=true but also included an error",
            response.id
        )));
    }
    Ok(response)
}

impl BridgeResponse {
    /// Correlates this response against `expected_id` and unwraps its payload.
    ///
    /// * On `ok: true`, returns the response `data` (or `null` when omitted).
    /// * On `ok: false`, returns [`BridgeError::Remote`] with the extension's message.
    pub fn into_result(self, expected_id: &str) -> Result<serde_json::Value, BridgeError> {
        let response = correlate_response(expected_id, self)?;
        if response.ok {
            Ok(response.data.unwrap_or(serde_json::Value::Null))
        } else {
            Err(BridgeError::Remote {
                id: response.id,
                message: response
                    .error
                    .unwrap_or_else(|| "browser extension reported an unspecified error".into()),
            })
        }
    }
}

/// Tracks in-flight browser bridge requests by `id` and enforces per-request timeouts.
///
/// Request ids are generated monotonically (`cue-1`, `cue-2`, ...). Callers register a
/// request when sent via [`RequestCorrelator::enqueue`], feed replies to
/// [`RequestCorrelator::resolve`], and periodically reap timed-out ids with
/// [`RequestCorrelator::expire`].
#[derive(Debug, Clone)]
pub struct RequestCorrelator {
    timeout: Duration,
    next_id: u64,
    pending: HashMap<String, Instant>,
}

impl RequestCorrelator {
    /// Creates a correlator where every request times out after `timeout`.
    pub fn new(timeout: Duration) -> Self {
        Self {
            timeout,
            next_id: 1,
            pending: HashMap::new(),
        }
    }

    /// Per-request timeout configured for this correlator.
    pub const fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Number of requests still awaiting a response.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Returns `true` when no requests are in flight.
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Returns all pending request ids in sorted order.
    pub fn pending_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.pending.keys().cloned().collect();
        ids.sort();
        ids
    }

    /// Generates a new unique request id and registers it against `Instant::now()`.
    pub fn enqueue(&mut self, command: BrowserCommand) -> Result<BridgeRequest, BridgeError> {
        self.enqueue_at(command, Instant::now())
            .map(|(request, _)| request)
    }

    /// Generates a new unique request id and registers its deadline relative to `now`.
    ///
    /// Returns the request to send and the absolute deadline by which a response must arrive.
    pub fn enqueue_at(
        &mut self,
        command: BrowserCommand,
        now: Instant,
    ) -> Result<(BridgeRequest, Instant), BridgeError> {
        let id = loop {
            let candidate = format!("cue-{}", self.next_id);
            self.next_id = self.next_id.wrapping_add(1);
            if self.next_id == 0 {
                self.next_id = 1;
            }
            if !self.pending.contains_key(&candidate) {
                break candidate;
            }
        };
        let request = BridgeRequest::new(id, command);
        let deadline = self.register_at(request.clone(), now)?;
        Ok((request, deadline))
    }

    /// Registers a caller-supplied request id and returns its absolute deadline.
    ///
    /// Rejects blank ids ([`BridgeError::InvalidRequest`]) and ids that are already pending
    /// ([`BridgeError::DuplicateRequestId`]).
    pub fn register_at(
        &mut self,
        request: BridgeRequest,
        now: Instant,
    ) -> Result<Instant, BridgeError> {
        if request.id.trim().is_empty() {
            return Err(BridgeError::InvalidRequest(
                "request id must not be empty".into(),
            ));
        }
        if self.pending.contains_key(&request.id) {
            return Err(BridgeError::DuplicateRequestId(request.id));
        }
        self.pending.insert(request.id, now);
        Ok(now.checked_add(self.timeout).unwrap_or(now))
    }

    /// Registers a caller-supplied request id relative to `Instant::now()`.
    pub fn register(&mut self, request: BridgeRequest) -> Result<Instant, BridgeError> {
        self.register_at(request, Instant::now())
    }

    /// Returns the absolute deadline for a pending request id, if still pending.
    pub fn pending_deadline(&self, id: &str) -> Option<Instant> {
        self.pending
            .get(id)
            .and_then(|sent_at| sent_at.checked_add(self.timeout))
    }

    /// Returns the earliest deadline across all pending requests.
    pub fn next_deadline(&self) -> Option<Instant> {
        self.pending
            .values()
            .filter_map(|sent_at| sent_at.checked_add(self.timeout))
            .min()
    }

    /// Returns how long until the earliest pending request times out (`None` if idle).
    pub fn time_until_next_timeout(&self, now: Instant) -> Option<Duration> {
        self.next_deadline()
            .map(|deadline| deadline.saturating_duration_since(now))
    }

    /// Removes and returns a pending request id (for example after cancellation).
    pub fn cancel(&mut self, id: &str) -> bool {
        self.pending.remove(id).is_some()
    }

    /// Removes and returns `id` if its response can still be accepted at `now`.
    fn take_live(&mut self, id: &str, now: Instant) -> Result<Option<String>, BridgeError> {
        let Some(sent_at) = self.pending.remove(id) else {
            return Ok(None);
        };
        if now.saturating_duration_since(sent_at) >= self.timeout {
            return Err(BridgeError::Timeout {
                timeout_ms: self.timeout.as_millis(),
            });
        }
        Ok(Some(id.to_string()))
    }

    /// Resolves a response against a pending request using `Instant::now()`.
    ///
    /// The pending entry is always removed once its id is recognized, even when the response
    /// arrives late (yielding [`BridgeError::Timeout`]) or reports a remote failure.
    pub fn resolve(&mut self, response: BridgeResponse) -> Result<serde_json::Value, BridgeError> {
        self.resolve_at(response, Instant::now())
    }

    /// Deterministic variant of [`RequestCorrelator::resolve`] using an explicit clock.
    pub fn resolve_at(
        &mut self,
        response: BridgeResponse,
        now: Instant,
    ) -> Result<serde_json::Value, BridgeError> {
        let id = response.id.clone();
        if self.take_live(&id, now)?.is_none() {
            return Err(BridgeError::UnknownRequestId(id));
        }
        response.into_result(&id)
    }

    /// Removes and returns every request whose timeout has elapsed at `now` (sorted).
    pub fn expire(&mut self, now: Instant) -> Vec<String> {
        self.expire_at(now)
    }

    /// Deterministic variant of [`RequestCorrelator::expire`] using an explicit clock.
    pub fn expire_at(&mut self, now: Instant) -> Vec<String> {
        let mut expired: Vec<String> = self
            .pending
            .iter()
            .filter(|(_, sent_at)| now.saturating_duration_since(**sent_at) >= self.timeout)
            .map(|(id, _)| id.clone())
            .collect();
        expired.sort();
        for id in &expired {
            self.pending.remove(id);
        }
        expired
    }
}

/// Exponential backoff policy for reconnecting a dropped browser bridge stream.
///
/// `attempt` is zero-based: attempt `0` is the delay before the first reconnect try.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReconnectPolicy {
    pub max_attempts: u32,
    pub initial_delay: Duration,
    pub max_delay: Duration,
    pub multiplier: u32,
}

impl Default for ReconnectPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 5,
            initial_delay: Duration::from_millis(100),
            max_delay: Duration::from_secs(5),
            multiplier: 2,
        }
    }
}

impl ReconnectPolicy {
    /// Creates a custom reconnect policy.
    pub const fn new(
        max_attempts: u32,
        initial_delay: Duration,
        max_delay: Duration,
        multiplier: u32,
    ) -> Self {
        Self {
            max_attempts,
            initial_delay,
            max_delay,
            multiplier,
        }
    }

    /// Returns the backoff delay for zero-based `attempt`, or `None` when retries are exhausted.
    pub fn delay_for_attempt(&self, attempt: u32) -> Option<Duration> {
        if attempt >= self.max_attempts {
            return None;
        }
        let multiplier = self.multiplier.max(1);
        let mut delay = self.initial_delay.min(self.max_delay);
        for _ in 0..attempt {
            match delay.checked_mul(multiplier) {
                Some(next) => delay = next.min(self.max_delay),
                None => {
                    delay = self.max_delay;
                    break;
                }
            }
        }
        Some(delay)
    }

    /// Returns the delay to wait before reconnect attempt `attempt` for `error`.
    ///
    /// Frame-level errors that leave the stream aligned (`Json`, `EmptyMessage`, correlation
    /// errors) do not trigger reconnects and return `None`.
    pub fn should_retry(&self, error: &BridgeError, attempt: u32) -> Option<Duration> {
        if !error.requires_reconnect() {
            return None;
        }
        self.delay_for_attempt(attempt)
    }
}

/// Encodes `message` as a 4-byte LE length-prefixed JSON frame, enforcing
/// [`MAX_HOST_TO_EXTENSION_BYTES`].
pub fn encode_frame<T: Serialize>(message: &T) -> Result<Vec<u8>, BridgeError> {
    encode_frame_with_limit(message, MAX_HOST_TO_EXTENSION_BYTES)
}

/// Encodes `message` as a 4-byte LE length-prefixed JSON frame with an explicit byte limit.
pub fn encode_frame_with_limit<T: Serialize>(
    message: &T,
    max_bytes: usize,
) -> Result<Vec<u8>, BridgeError> {
    let payload = serde_json::to_vec(message)?;
    if payload.is_empty() {
        return Err(BridgeError::EmptyMessage);
    }
    if payload.len() > max_bytes {
        return Err(BridgeError::MessageTooLarge {
            len: payload.len(),
            max: max_bytes,
        });
    }
    let len_u32 = u32::try_from(payload.len()).map_err(|_| BridgeError::MessageTooLarge {
        len: payload.len(),
        max: max_bytes,
    })?;
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&len_u32.to_le_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes a single 4-byte LE length-prefixed JSON frame from `buf`, returning
/// `(decoded_value, total_bytes_consumed)`.
pub fn decode_frame<T: DeserializeOwned>(buf: &[u8]) -> Result<(T, usize), BridgeError> {
    decode_frame_with_limit(buf, MAX_EXTENSION_TO_HOST_BYTES)
}

/// Decodes a single frame from `buf` enforcing `max_bytes`.
pub fn decode_frame_with_limit<T: DeserializeOwned>(
    buf: &[u8],
    max_bytes: usize,
) -> Result<(T, usize), BridgeError> {
    if buf.len() < 4 {
        return Err(BridgeError::UnexpectedEof);
    }
    let len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if len == 0 {
        return Err(BridgeError::EmptyMessage);
    }
    if len > max_bytes {
        return Err(BridgeError::MessageTooLarge {
            len,
            max: max_bytes,
        });
    }
    let total = 4usize
        .checked_add(len)
        .ok_or(BridgeError::MessageTooLarge {
            len,
            max: max_bytes,
        })?;
    if buf.len() < total {
        return Err(BridgeError::UnexpectedEof);
    }
    let value = serde_json::from_slice::<T>(&buf[4..total])?;
    Ok((value, total))
}

/// Writes a 4-byte LE length-prefixed JSON message to a synchronous `Write` sink.
pub fn write_native_message<W: Write, T: Serialize>(
    writer: &mut W,
    message: &T,
) -> Result<(), BridgeError> {
    let frame = encode_frame(message)?;
    writer.write_all(&frame)?;
    writer.flush()?;
    Ok(())
}

/// Reads a single 4-byte LE length-prefixed JSON message from a synchronous `Read` source.
/// Returns `Ok(None)` on clean EOF before the 4-byte header begins.
pub fn read_native_message<R: Read, T: DeserializeOwned>(
    reader: &mut R,
) -> Result<Option<T>, BridgeError> {
    read_native_message_with_limit(reader, MAX_EXTENSION_TO_HOST_BYTES)
}

/// Reads a single message from a synchronous `Read` source with an explicit size limit.
pub fn read_native_message_with_limit<R: Read, T: DeserializeOwned>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<T>, BridgeError> {
    let mut header = [0u8; 4];
    match read_exact_or_eof(reader, &mut header)? {
        HeaderRead::CleanEof => return Ok(None),
        HeaderRead::PartialEof => return Err(BridgeError::UnexpectedEof),
        HeaderRead::Complete => {}
    }
    let len = u32::from_le_bytes(header) as usize;
    if len == 0 {
        return Err(BridgeError::EmptyMessage);
    }
    if len > max_bytes {
        return Err(BridgeError::MessageTooLarge {
            len,
            max: max_bytes,
        });
    }
    let mut payload = Vec::with_capacity(len.min(INITIAL_READ_CAPACITY_BYTES));
    reader.take(len as u64).read_to_end(&mut payload)?;
    if payload.len() < len {
        return Err(BridgeError::UnexpectedEof);
    }
    let value = serde_json::from_slice::<T>(&payload)?;
    Ok(Some(value))
}

/// Writes a 4-byte LE length-prefixed JSON message to an async Tokio writer.
pub async fn write_native_message_async<W: AsyncWrite + Unpin, T: Serialize>(
    writer: &mut W,
    message: &T,
) -> Result<(), BridgeError> {
    let frame = encode_frame(message)?;
    write_frame_async(writer, &frame).await
}

/// Writes a native message to an async writer, failing with [`BridgeError::Timeout`] if the
/// write does not finish within `timeout`.
///
/// A timed-out write may leave a partial frame on the wire, so the caller should reconnect
/// when this returns [`BridgeError::Timeout`].
pub async fn write_native_message_async_with_timeout<W: AsyncWrite + Unpin, T: Serialize>(
    writer: &mut W,
    message: &T,
    timeout: Duration,
) -> Result<(), BridgeError> {
    let frame = encode_frame(message)?;
    match tokio::time::timeout(timeout, write_frame_async(writer, &frame)).await {
        Ok(result) => result,
        Err(_) => Err(BridgeError::Timeout {
            timeout_ms: timeout.as_millis(),
        }),
    }
}

async fn write_frame_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    frame: &[u8],
) -> Result<(), BridgeError> {
    writer.write_all(frame).await?;
    writer.flush().await?;
    Ok(())
}

/// Reads a single 4-byte LE length-prefixed JSON message from an async Tokio reader.
/// Returns `Ok(None)` on clean EOF before the 4-byte header begins.
pub async fn read_native_message_async<R: AsyncRead + Unpin, T: DeserializeOwned>(
    reader: &mut R,
) -> Result<Option<T>, BridgeError> {
    read_native_message_async_with_limit(reader, MAX_EXTENSION_TO_HOST_BYTES).await
}

/// Reads a single message from an async Tokio reader with an explicit size limit.
pub async fn read_native_message_async_with_limit<R: AsyncRead + Unpin, T: DeserializeOwned>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<T>, BridgeError> {
    let mut header = [0u8; 4];
    let mut read_so_far = 0;
    while read_so_far < 4 {
        let n = match reader.read(&mut header[read_so_far..]).await {
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(BridgeError::Io(e)),
        };
        if n == 0 {
            return if read_so_far == 0 {
                Ok(None)
            } else {
                Err(BridgeError::UnexpectedEof)
            };
        }
        read_so_far += n;
    }

    let len = u32::from_le_bytes(header) as usize;
    if len == 0 {
        return Err(BridgeError::EmptyMessage);
    }
    if len > max_bytes {
        return Err(BridgeError::MessageTooLarge {
            len,
            max: max_bytes,
        });
    }
    let mut payload = Vec::with_capacity(len.min(INITIAL_READ_CAPACITY_BYTES));
    read_exact_bounded_async(reader, len, &mut payload).await?;
    let value = serde_json::from_slice::<T>(&payload)?;
    Ok(Some(value))
}

/// Reads a native message from an async reader, failing with [`BridgeError::Timeout`] if the
/// complete frame does not arrive within `timeout`.
///
/// On timeout the partially read frame is abandoned; treat the stream as desynchronized and
/// reconnect (as reported by [`BridgeError::requires_reconnect`]).
pub async fn read_native_message_async_with_timeout<R: AsyncRead + Unpin, T: DeserializeOwned>(
    reader: &mut R,
    timeout: Duration,
) -> Result<Option<T>, BridgeError> {
    read_native_message_async_with_limit_timeout(reader, MAX_EXTENSION_TO_HOST_BYTES, timeout).await
}

/// Reads a native message with an explicit size limit and timeout.
pub async fn read_native_message_async_with_limit_timeout<
    R: AsyncRead + Unpin,
    T: DeserializeOwned,
>(
    reader: &mut R,
    max_bytes: usize,
    timeout: Duration,
) -> Result<Option<T>, BridgeError> {
    match tokio::time::timeout(
        timeout,
        read_native_message_async_with_limit::<R, T>(reader, max_bytes),
    )
    .await
    {
        Ok(result) => result,
        Err(_) => Err(BridgeError::Timeout {
            timeout_ms: timeout.as_millis(),
        }),
    }
}

async fn read_exact_bounded_async<R: AsyncRead + Unpin>(
    reader: &mut R,
    expected_len: usize,
    out: &mut Vec<u8>,
) -> Result<(), BridgeError> {
    let mut chunk = [0u8; 8192];
    while out.len() < expected_len {
        let remaining = expected_len - out.len();
        let to_read = remaining.min(chunk.len());
        match reader.read(&mut chunk[..to_read]).await {
            Ok(0) => return Err(BridgeError::UnexpectedEof),
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(BridgeError::Io(e)),
        }
    }
    Ok(())
}

enum HeaderRead {
    CleanEof,
    PartialEof,
    Complete,
}

fn read_exact_or_eof<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
) -> Result<HeaderRead, std::io::Error> {
    let mut read_so_far = 0;
    while read_so_far < buf.len() {
        match reader.read(&mut buf[read_so_far..]) {
            Ok(0) => {
                return Ok(if read_so_far == 0 {
                    HeaderRead::CleanEof
                } else {
                    HeaderRead::PartialEof
                });
            }
            Ok(n) => read_so_far += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(HeaderRead::Complete)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::pin::Pin;
    use std::task::{Context, Poll};
    use tokio::io::ReadBuf;

    #[test]
    fn encodes_exact_4_byte_little_endian_length_prefix() {
        let req = BridgeRequest {
            id: "req-1".into(),
            command: BrowserCommand::FillSelector {
                selector: "#search".into(),
                value: "a".repeat(250),
            },
        };
        let frame = encode_frame(&req).unwrap();
        let payload_len = frame.len() - 4;
        assert!(payload_len > 256);
        assert_eq!(&frame[..4], &(payload_len as u32).to_le_bytes());

        let (decoded, consumed): (BridgeRequest, usize) = decode_frame(&frame).unwrap();
        assert_eq!(consumed, frame.len());
        assert_eq!(decoded, req);
    }

    #[test]
    fn frame_length_prefix_counts_utf8_bytes_not_characters() {
        let req = BridgeRequest::new(
            "utf8",
            BrowserCommand::FillSelector {
                selector: "#note".into(),
                value: "héllo — 世界 🚀".into(),
            },
        );
        let frame = encode_frame(&req).unwrap();
        let payload_len = frame.len() - 4;
        assert_eq!(&frame[..4], &(payload_len as u32).to_le_bytes());
        assert!(payload_len > serde_json::to_string(&req).unwrap().chars().count());
        let (decoded, consumed): (BridgeRequest, usize) = decode_frame(&frame).unwrap();
        assert_eq!(consumed, frame.len());
        assert_eq!(decoded, req);
    }

    #[test]
    fn all_browser_commands_round_trip_with_expected_json_tag() {
        let commands = vec![
            (BrowserCommand::Ping, "ping"),
            (BrowserCommand::GetActiveTab, "get_active_tab"),
            (
                BrowserCommand::QueryDom {
                    selector: "a.link".into(),
                },
                "query_dom",
            ),
            (
                BrowserCommand::ClickSelector {
                    selector: "#go".into(),
                },
                "click_selector",
            ),
            (
                BrowserCommand::FillSelector {
                    selector: "input".into(),
                    value: "text".into(),
                },
                "fill_selector",
            ),
            (
                BrowserCommand::EvalScript {
                    script: "document.title".into(),
                },
                "eval_script",
            ),
        ];
        for (command, expected_tag) in commands {
            let req = BridgeRequest::new("id", command);
            let raw = serde_json::to_value(&req).unwrap();
            assert_eq!(raw["command"]["type"], expected_tag);
            let frame = encode_frame(&req).unwrap();
            let (decoded, _): (BridgeRequest, usize) = decode_frame(&frame).unwrap();
            assert_eq!(decoded, req);
        }
    }

    #[test]
    fn encode_enforces_exact_limit_boundaries() {
        // {"id":"x","command":{"type":"eval_script","script":""}} is a small valid payload.
        let req = BridgeRequest::new(
            "x",
            BrowserCommand::EvalScript {
                script: String::new(),
            },
        );
        let payload_len = serde_json::to_vec(&req).unwrap().len();

        let exact = encode_frame_with_limit(&req, payload_len).unwrap();
        assert_eq!(exact.len(), 4 + payload_len);
        let (decoded, _): (BridgeRequest, usize) =
            decode_frame_with_limit(&exact, payload_len).unwrap();
        assert_eq!(decoded, req);

        assert!(matches!(
            encode_frame_with_limit(&req, payload_len - 1),
            Err(BridgeError::MessageTooLarge { len, max })
                if len == payload_len && max == payload_len - 1
        ));
        assert!(matches!(
            decode_frame_with_limit::<BridgeRequest>(&exact, payload_len - 1),
            Err(BridgeError::MessageTooLarge { len, max })
                if len == payload_len && max == payload_len - 1
        ));
    }

    #[test]
    fn sync_stream_handles_multiple_back_to_back_messages_and_clean_eof() {
        let mut wire = Vec::new();
        let first = BridgeRequest {
            id: "1".into(),
            command: BrowserCommand::Ping,
        };
        let second = BridgeRequest {
            id: "2".into(),
            command: BrowserCommand::GetActiveTab,
        };
        write_native_message(&mut wire, &first).unwrap();
        write_native_message(&mut wire, &second).unwrap();

        let mut cursor = Cursor::new(wire);
        assert_eq!(
            read_native_message::<_, BridgeRequest>(&mut cursor).unwrap(),
            Some(first)
        );
        assert_eq!(
            read_native_message::<_, BridgeRequest>(&mut cursor).unwrap(),
            Some(second)
        );
        assert_eq!(
            read_native_message::<_, BridgeRequest>(&mut cursor).unwrap(),
            None
        );
    }

    #[test]
    fn sync_reader_recovers_cleanly_after_malformed_json_frame() {
        let valid = BridgeRequest::new("good", BrowserCommand::Ping);
        let mut wire = Vec::new();
        let bad = b"{not-json";
        wire.extend_from_slice(&(bad.len() as u32).to_le_bytes());
        wire.extend_from_slice(bad);
        write_native_message(&mut wire, &valid).unwrap();

        let mut cursor = Cursor::new(wire);
        let err = read_native_message::<_, BridgeRequest>(&mut cursor).unwrap_err();
        assert!(matches!(err, BridgeError::Json(_)));
        assert!(err.is_recoverable());
        assert!(!err.requires_reconnect());
        assert_eq!(
            read_native_message::<_, BridgeRequest>(&mut cursor).unwrap(),
            Some(valid)
        );
    }

    #[test]
    fn sync_reader_recovers_after_zero_length_frame_and_partial_header_eof() {
        let valid = BridgeRequest::new("after-empty", BrowserCommand::Ping);
        let mut wire = vec![0, 0, 0, 0];
        write_native_message(&mut wire, &valid).unwrap();
        // Trailing partial header must surface as UnexpectedEof afterwards.
        wire.extend_from_slice(&[7, 0]);

        let mut cursor = Cursor::new(wire);
        let err = read_native_message::<_, BridgeRequest>(&mut cursor).unwrap_err();
        assert!(matches!(err, BridgeError::EmptyMessage));
        assert!(err.is_recoverable());
        assert_eq!(
            read_native_message::<_, BridgeRequest>(&mut cursor).unwrap(),
            Some(valid)
        );
        let err = read_native_message::<_, BridgeRequest>(&mut cursor).unwrap_err();
        assert!(matches!(err, BridgeError::UnexpectedEof));
        assert!(err.requires_reconnect());
    }

    #[test]
    fn sync_reader_retries_interrupted_reads() {
        struct InterruptOnce<R> {
            inner: R,
            interrupt: bool,
        }
        impl<R: Read> Read for InterruptOnce<R> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if !self.interrupt {
                    self.interrupt = true;
                    return Err(std::io::Error::new(ErrorKind::Interrupted, "interrupted"));
                }
                self.inner.read(buf)
            }
        }

        let req = BridgeRequest::new("intr", BrowserCommand::Ping);
        let frame = encode_frame(&req).unwrap();
        let mut reader = InterruptOnce {
            inner: Cursor::new(frame),
            interrupt: false,
        };
        let got: Option<BridgeRequest> = read_native_message(&mut reader).unwrap();
        assert_eq!(got, Some(req));
    }

    #[tokio::test]
    async fn async_stream_round_trip() {
        let (mut client, mut server) = tokio::io::duplex(4096);
        let reply = BridgeResponse {
            id: "resp-42".into(),
            ok: true,
            data: Some(serde_json::json!({ "url": "https://example.com" })),
            error: None,
        };

        let expected = reply.clone();
        let writer_task = tokio::spawn(async move {
            write_native_message_async(&mut client, &reply)
                .await
                .unwrap();
        });

        let received: Option<BridgeResponse> =
            read_native_message_async(&mut server).await.unwrap();
        writer_task.await.unwrap();
        assert_eq!(received, Some(expected));
        assert_eq!(
            read_native_message_async::<_, BridgeResponse>(&mut server)
                .await
                .unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn async_stream_recovers_after_malformed_and_empty_frames() {
        let valid = BridgeResponse::success("cue-1", serde_json::json!({"ok": true}));
        let mut wire = Vec::new();
        let bad = b"{broken";
        wire.extend_from_slice(&(bad.len() as u32).to_le_bytes());
        wire.extend_from_slice(bad);
        wire.extend_from_slice(&[0, 0, 0, 0]);
        wire.extend_from_slice(&encode_frame(&valid).unwrap());

        let mut reader: &[u8] = &wire;
        let err = read_native_message_async::<_, BridgeResponse>(&mut reader)
            .await
            .unwrap_err();
        assert!(matches!(err, BridgeError::Json(_)));
        assert!(err.is_recoverable());

        let err = read_native_message_async::<_, BridgeResponse>(&mut reader)
            .await
            .unwrap_err();
        assert!(matches!(err, BridgeError::EmptyMessage));

        let got: Option<BridgeResponse> = read_native_message_async(&mut reader).await.unwrap();
        assert_eq!(got, Some(valid));
        assert_eq!(
            read_native_message_async::<_, BridgeResponse>(&mut reader)
                .await
                .unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn async_reader_retries_interrupted_reads() {
        struct AsyncInterruptOnce<R> {
            inner: R,
            interrupt: bool,
        }
        impl<R: AsyncRead + Unpin> AsyncRead for AsyncInterruptOnce<R> {
            fn poll_read(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                buf: &mut ReadBuf<'_>,
            ) -> Poll<std::io::Result<()>> {
                if !self.interrupt {
                    self.interrupt = true;
                    return Poll::Ready(Err(std::io::Error::new(
                        ErrorKind::Interrupted,
                        "interrupted",
                    )));
                }
                Pin::new(&mut self.inner).poll_read(cx, buf)
            }
        }

        let req = BridgeRequest::new("async-intr", BrowserCommand::GetActiveTab);
        let frame = encode_frame(&req).unwrap();
        let mut reader = AsyncInterruptOnce {
            inner: &frame[..],
            interrupt: false,
        };
        let got: Option<BridgeRequest> = read_native_message_async(&mut reader).await.unwrap();
        assert_eq!(got, Some(req));
    }

    #[tokio::test]
    async fn async_read_timeout_fires_on_stalled_stream_and_succeeds_otherwise() {
        let (mut writer, mut reader) = tokio::io::duplex(64);
        // Stall after sending only a partial header.
        writer.write_all(&[1, 0]).await.unwrap();
        let err = read_native_message_async_with_timeout::<_, BridgeRequest>(
            &mut reader,
            Duration::from_millis(20),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, BridgeError::Timeout { .. }));
        assert!(err.requires_reconnect());

        // A complete frame arriving in time succeeds.
        let (mut writer, mut reader) = tokio::io::duplex(256);
        let req = BridgeRequest::new("fast", BrowserCommand::Ping);
        let frame = encode_frame(&req).unwrap();
        let send = tokio::spawn(async move {
            writer.write_all(&frame).await.unwrap();
            writer
        });
        let got: Option<BridgeRequest> =
            read_native_message_async_with_timeout(&mut reader, Duration::from_secs(2))
                .await
                .unwrap();
        let _writer = send.await.unwrap();
        assert_eq!(got, Some(req));
    }

    #[tokio::test]
    async fn async_write_timeout_succeeds_for_small_frames() {
        let (mut writer, mut reader) = tokio::io::duplex(256);
        let resp = BridgeResponse::success("cue-7", serde_json::json!({"title": "Docs"}));
        write_native_message_async_with_timeout(&mut writer, &resp, Duration::from_secs(2))
            .await
            .unwrap();
        let got: Option<BridgeResponse> = read_native_message_async(&mut reader).await.unwrap();
        assert_eq!(got, Some(resp));
    }

    #[test]
    fn rejects_empty_oversized_truncated_and_malformed_frames() {
        // Zero length
        assert!(matches!(
            decode_frame::<BridgeRequest>(&[0, 0, 0, 0]),
            Err(BridgeError::EmptyMessage)
        ));

        // Oversized on encode
        let huge = BridgeRequest {
            id: "big".into(),
            command: BrowserCommand::EvalScript {
                script: "x".repeat(MAX_HOST_TO_EXTENSION_BYTES + 16),
            },
        };
        assert!(matches!(
            encode_frame(&huge),
            Err(BridgeError::MessageTooLarge { .. })
        ));

        // Oversized on decode
        let fake_header = ((MAX_HOST_TO_EXTENSION_BYTES + 1) as u32).to_le_bytes();
        assert!(matches!(
            decode_frame_with_limit::<BridgeRequest>(&fake_header, MAX_HOST_TO_EXTENSION_BYTES),
            Err(BridgeError::MessageTooLarge { .. })
        ));

        // Truncated payload
        let mut truncated = 20u32.to_le_bytes().to_vec();
        truncated.extend_from_slice(b"{\"id\":");
        assert!(matches!(
            decode_frame::<BridgeRequest>(&truncated),
            Err(BridgeError::UnexpectedEof)
        ));

        // Malformed JSON
        let bad_json = b"{not-json";
        let mut malformed = (bad_json.len() as u32).to_le_bytes().to_vec();
        malformed.extend_from_slice(bad_json);
        assert!(matches!(
            decode_frame::<BridgeRequest>(&malformed),
            Err(BridgeError::Json(_))
        ));

        // Trailing garbage inside a frame is rejected by serde_json.
        let mut trailing = b"{\"id\":\"1\",\"command\":{\"type\":\"ping\"}} trailing".to_vec();
        let mut frame = (trailing.len() as u32).to_le_bytes().to_vec();
        frame.append(&mut trailing);
        assert!(matches!(
            decode_frame::<BridgeRequest>(&frame),
            Err(BridgeError::Json(_))
        ));

        // Buffer shorter than the 4-byte length prefix.
        assert!(matches!(
            decode_frame::<BridgeRequest>(&[1, 2, 3]),
            Err(BridgeError::UnexpectedEof)
        ));
    }

    #[test]
    fn oversized_stream_frame_is_flagged_as_requiring_reconnect() {
        // Header declares 1024 bytes but only a 512-byte cap is allowed; payload is not drained.
        let mut wire = 1024u32.to_le_bytes().to_vec();
        wire.extend_from_slice(&[b'a'; 1024]);
        let mut cursor = Cursor::new(wire);
        let err = read_native_message_with_limit::<_, BridgeRequest>(&mut cursor, 512).unwrap_err();
        assert!(matches!(
            err,
            BridgeError::MessageTooLarge {
                len: 1024,
                max: 512
            }
        ));
        assert!(err.requires_reconnect());
        assert!(!err.is_recoverable());
    }

    #[test]
    fn response_constructors_helpers_and_correlation() {
        let ok = BridgeResponse::success("a", serde_json::json!({"x": 1}));
        assert!(ok.is_success());
        assert_eq!(
            ok.clone().into_result("a").unwrap(),
            serde_json::json!({"x": 1})
        );

        let no_data = BridgeResponse {
            id: "a".into(),
            ok: true,
            data: None,
            error: None,
        };
        assert_eq!(no_data.into_result("a").unwrap(), serde_json::Value::Null);

        let remote = BridgeResponse::failure("a", "element not found");
        assert!(!remote.is_success());
        let err = remote.clone().into_result("a").unwrap_err();
        assert!(matches!(
            err,
            BridgeError::Remote { ref id, ref message }
                if id == "a" && message == "element not found"
        ));
        assert!(!err.requires_reconnect());

        let unspecified = BridgeResponse {
            id: "a".into(),
            ok: false,
            data: None,
            error: None,
        };
        assert!(matches!(
            unspecified.into_result("a"),
            Err(BridgeError::Remote { message, .. }) if message.contains("unspecified")
        ));

        let mismatch = BridgeResponse::success("other", serde_json::json!(null));
        let err = mismatch.into_result("expected").unwrap_err();
        assert!(matches!(
            err,
            BridgeError::UnexpectedResponseId { expected, actual }
                if expected == "expected" && actual == "other"
        ));

        let inconsistent = BridgeResponse {
            id: "a".into(),
            ok: true,
            data: Some(serde_json::json!(1)),
            error: Some("should not be here".into()),
        };
        assert!(matches!(
            inconsistent.into_result("a"),
            Err(BridgeError::InvalidResponse(_))
        ));
    }

    #[test]
    fn correlator_generates_unique_ids_and_resolves_matching_responses() {
        let mut correlator = RequestCorrelator::new(Duration::from_secs(5));
        let r1 = correlator.enqueue(BrowserCommand::Ping).unwrap();
        let r2 = correlator.enqueue(BrowserCommand::GetActiveTab).unwrap();
        assert_ne!(r1.id, r2.id);
        assert_eq!(correlator.pending_count(), 2);
        assert_eq!(correlator.pending_ids(), vec![r1.id.clone(), r2.id.clone()]);
        assert!(correlator.pending_deadline(&r1.id).is_some());
        assert!(correlator.next_deadline().is_some());
        assert!(correlator.time_until_next_timeout(Instant::now()).is_some());

        // Resolve out of order.
        let data = correlator
            .resolve(BridgeResponse::success(
                &r2.id,
                serde_json::json!({"url": "x"}),
            ))
            .unwrap();
        assert_eq!(data, serde_json::json!({"url": "x"}));
        assert_eq!(correlator.pending_count(), 1);

        let data = correlator
            .resolve(BridgeResponse::success(
                &r1.id,
                serde_json::json!({"pong": true}),
            ))
            .unwrap();
        assert_eq!(data, serde_json::json!({"pong": true}));
        assert!(correlator.is_empty());

        // A duplicate/late response for an already-resolved id is rejected.
        let err = correlator
            .resolve(BridgeResponse::success(&r1.id, serde_json::json!(null)))
            .unwrap_err();
        assert!(matches!(err, BridgeError::UnknownRequestId(id) if id == r1.id));
    }

    #[test]
    fn correlator_rejects_unknown_duplicate_blank_and_remote_failures() {
        let t0 = Instant::now();
        let mut correlator = RequestCorrelator::new(Duration::from_secs(10));

        let err = correlator
            .resolve_at(
                BridgeResponse::success("ghost", serde_json::json!(null)),
                t0,
            )
            .unwrap_err();
        assert!(matches!(err, BridgeError::UnknownRequestId(id) if id == "ghost"));

        let blank = BridgeRequest::new("   ", BrowserCommand::Ping);
        assert!(matches!(
            correlator.register_at(blank, t0),
            Err(BridgeError::InvalidRequest(_))
        ));

        let (req, _deadline) = correlator.enqueue_at(BrowserCommand::Ping, t0).unwrap();
        assert!(matches!(
            correlator.register_at(req.clone(), t0),
            Err(BridgeError::DuplicateRequestId(id)) if id == req.id
        ));

        let err = correlator
            .resolve_at(BridgeResponse::failure(&req.id, "boom"), t0)
            .unwrap_err();
        assert!(matches!(err, BridgeError::Remote { .. }));
        // Entry was removed even though the response was an error.
        assert!(correlator.is_empty());

        // Cancel removes pending entries.
        let (req2, _) = correlator
            .enqueue_at(BrowserCommand::GetActiveTab, t0)
            .unwrap();
        assert!(correlator.cancel(&req2.id));
        assert!(!correlator.cancel(&req2.id));
        assert!(correlator.is_empty());
    }

    #[test]
    fn correlator_enforces_timeouts_on_resolve_and_expire() {
        let timeout = Duration::from_secs(5);
        let t0 = Instant::now();
        let mut correlator = RequestCorrelator::new(timeout);

        let (req1, deadline1) = correlator.enqueue_at(BrowserCommand::Ping, t0).unwrap();
        assert_eq!(deadline1, t0 + timeout);
        assert_eq!(correlator.pending_deadline(&req1.id), Some(deadline1));

        // Just before the deadline the response is accepted.
        let (req2, _) = correlator
            .enqueue_at(BrowserCommand::GetActiveTab, t0)
            .unwrap();
        assert_eq!(
            correlator
                .resolve_at(
                    BridgeResponse::success(&req1.id, serde_json::json!("ok")),
                    t0 + timeout - Duration::from_millis(1),
                )
                .unwrap(),
            serde_json::json!("ok")
        );

        // At the deadline the response is rejected as timed out and the entry removed.
        let err = correlator
            .resolve_at(
                BridgeResponse::success(&req2.id, serde_json::json!("late")),
                t0 + timeout,
            )
            .unwrap_err();
        assert!(matches!(err, BridgeError::Timeout { timeout_ms } if timeout_ms == 5000));
        assert!(correlator.is_empty());

        // expire_at returns all elapsed ids sorted and drops them from the pending map.
        let (a, _) = correlator.enqueue_at(BrowserCommand::Ping, t0).unwrap();
        let (b, _) = correlator
            .enqueue_at(BrowserCommand::GetActiveTab, t0 + Duration::from_secs(2))
            .unwrap();
        assert!(correlator.expire_at(t0 + Duration::from_secs(4)).is_empty());
        let expired = correlator.expire_at(t0 + Duration::from_secs(6));
        assert_eq!(expired, vec![a.id]);
        assert_eq!(correlator.pending_ids(), vec![b.id.clone()]);
        assert_eq!(
            correlator.next_deadline(),
            Some(t0 + Duration::from_secs(7))
        );
        assert!(correlator.expire_at(t0 + Duration::from_secs(6)).is_empty());
        assert_eq!(
            correlator.expire_at(t0 + Duration::from_secs(7)),
            vec![b.id]
        );
        assert!(correlator.is_empty());
        assert_eq!(correlator.next_deadline(), None);
        assert_eq!(correlator.time_until_next_timeout(t0), None);
    }

    #[test]
    fn reconnect_policy_backs_off_exponentially_and_caps_delay() {
        let policy =
            ReconnectPolicy::new(5, Duration::from_millis(100), Duration::from_millis(500), 2);
        let delays: Vec<Duration> = (0..5)
            .map(|attempt| policy.delay_for_attempt(attempt).unwrap())
            .collect();
        assert_eq!(
            delays,
            vec![
                Duration::from_millis(100),
                Duration::from_millis(200),
                Duration::from_millis(400),
                Duration::from_millis(500),
                Duration::from_millis(500),
            ]
        );
        assert_eq!(policy.delay_for_attempt(5), None);

        let no_retries =
            ReconnectPolicy::new(0, Duration::from_millis(1), Duration::from_millis(1), 2);
        assert_eq!(no_retries.delay_for_attempt(0), None);

        let no_backoff =
            ReconnectPolicy::new(3, Duration::from_millis(50), Duration::from_secs(1), 1);
        assert_eq!(
            no_backoff.delay_for_attempt(2),
            Some(Duration::from_millis(50))
        );

        // Initial delay larger than max is capped immediately; overflow saturates at max.
        let capped = ReconnectPolicy::new(3, Duration::from_secs(10), Duration::from_secs(2), 10);
        assert_eq!(capped.delay_for_attempt(0), Some(Duration::from_secs(2)));
        assert_eq!(capped.delay_for_attempt(2), Some(Duration::from_secs(2)));
    }

    #[test]
    fn reconnect_policy_only_retries_transport_errors() {
        let policy = ReconnectPolicy::default();

        let timeout = BridgeError::Timeout { timeout_ms: 50 };
        assert!(timeout.requires_reconnect());
        assert_eq!(
            policy.should_retry(&timeout, 0),
            Some(Duration::from_millis(100))
        );

        let eof = BridgeError::UnexpectedEof;
        assert!(policy.should_retry(&eof, 1).is_some());

        let io = BridgeError::Io(std::io::Error::new(ErrorKind::BrokenPipe, "closed"));
        assert!(policy.should_retry(&io, 0).is_some());

        let closed = BridgeError::ConnectionClosed;
        assert!(policy.should_retry(&closed, 0).is_some());

        let oversized = BridgeError::MessageTooLarge { len: 9, max: 4 };
        assert!(policy.should_retry(&oversized, 0).is_some());

        let json = BridgeError::Json(serde_json::from_str::<i32>("x").unwrap_err());
        assert!(!json.requires_reconnect());
        assert_eq!(policy.should_retry(&json, 0), None);

        let empty = BridgeError::EmptyMessage;
        assert_eq!(policy.should_retry(&empty, 0), None);

        let unknown = BridgeError::UnknownRequestId("x".into());
        assert_eq!(policy.should_retry(&unknown, 0), None);

        // Retries stop once max_attempts is exhausted.
        assert_eq!(policy.should_retry(&timeout, 5), None);
    }

    #[tokio::test]
    async fn large_unicode_bridge_frames_round_trip_sync_and_async_within_limit() {
        let script = format!(
            "const note = '{}'; document.title = note;",
            "café 日本語 🚀 ".repeat(20_000)
        );
        let request = BridgeRequest::new("big-1", BrowserCommand::EvalScript { script });
        let payload_len = serde_json::to_vec(&request).unwrap().len();
        assert!(payload_len > 256 * 1024 && payload_len < MAX_HOST_TO_EXTENSION_BYTES);

        // Sync framing round trip at the exact payload size.
        let frame = encode_frame_with_limit(&request, payload_len).unwrap();
        assert_eq!(frame.len(), payload_len + 4);
        let (decoded, consumed): (BridgeRequest, usize) =
            decode_frame_with_limit(&frame, payload_len).unwrap();
        assert_eq!(consumed, frame.len());
        assert_eq!(decoded, request);

        // Sync stream reader round trip.
        let mut cursor = Cursor::new(frame.clone());
        let from_stream: BridgeRequest = read_native_message_with_limit(&mut cursor, payload_len)
            .unwrap()
            .unwrap();
        assert_eq!(from_stream, request);

        // Async reader round trip on the same large frame.
        let mut slice: &[u8] = &frame;
        let async_decoded: Option<BridgeRequest> =
            read_native_message_async_with_limit(&mut slice, payload_len)
                .await
                .unwrap();
        assert_eq!(async_decoded, Some(request.clone()));
        assert_eq!(slice.len(), 0);

        // One byte below the payload size is rejected on both encode and decode paths.
        assert!(matches!(
            encode_frame_with_limit(&request, payload_len - 1),
            Err(BridgeError::MessageTooLarge { len, max }) if len == payload_len && max == payload_len - 1
        ));
        assert!(matches!(
            decode_frame_with_limit::<BridgeRequest>(&frame, payload_len - 1),
            Err(BridgeError::MessageTooLarge { len, max }) if len == payload_len && max == payload_len - 1
        ));
    }

    #[tokio::test]
    async fn truncated_large_length_prefix_fails_with_unexpected_eof() {
        // Claims a full 64 MiB frame but provides only 4 bytes of payload.
        let mut raw = Vec::new();
        raw.extend_from_slice(&(MAX_EXTENSION_TO_HOST_BYTES as u32).to_le_bytes());
        raw.extend_from_slice(b"{\"a\"");

        let mut sync_cursor = Cursor::new(raw.clone());
        let err = read_native_message::<_, BridgeResponse>(&mut sync_cursor).unwrap_err();
        assert!(matches!(err, BridgeError::UnexpectedEof));

        let mut async_cursor = Cursor::new(raw);
        let err = read_native_message_async::<_, BridgeResponse>(&mut async_cursor)
            .await
            .unwrap_err();
        assert!(matches!(err, BridgeError::UnexpectedEof));
    }
}
