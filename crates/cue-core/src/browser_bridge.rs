//! Chrome/Chromium Manifest V3 Native Messaging protocol encoder and decoder.
//!
//! Each message is framed as a 4-byte unsigned little-endian length prefix (`u32`)
//! followed by that exact number of UTF-8 JSON bytes.

use std::io::{Read, Write};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Chrome/Edge/Firefox limit for messages sent from the native host to the browser extension (1 MiB).
pub const MAX_HOST_TO_EXTENSION_BYTES: usize = 1024 * 1024;

/// Maximum message size accepted from the browser extension (64 MiB).
pub const MAX_EXTENSION_TO_HOST_BYTES: usize = 64 * 1024 * 1024;

/// Errors returned while encoding or decoding Native Messaging frames.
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
}

/// Typed command sent from Aere Cue to the Manifest V3 browser extension.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgeRequest {
    pub id: String,
    pub command: BrowserCommand,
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
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            BridgeError::UnexpectedEof
        } else {
            BridgeError::Io(e)
        }
    })?;
    let value = serde_json::from_slice::<T>(&payload)?;
    Ok(Some(value))
}

/// Writes a 4-byte LE length-prefixed JSON message to an async Tokio writer.
pub async fn write_native_message_async<W: AsyncWrite + Unpin, T: Serialize>(
    writer: &mut W,
    message: &T,
) -> Result<(), BridgeError> {
    let frame = encode_frame(message)?;
    writer.write_all(&frame).await?;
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
        let n = reader.read(&mut header[read_so_far..]).await?;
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
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).await.map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            BridgeError::UnexpectedEof
        } else {
            BridgeError::Io(e)
        }
    })?;
    let value = serde_json::from_slice::<T>(&payload)?;
    Ok(Some(value))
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
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(HeaderRead::Complete)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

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
    }
}
