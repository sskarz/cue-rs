//! Zero-dependency MCP (Model Context Protocol `2024-11-05`) JSON-RPC 2.0 stdio server.
//!
//! Supports `initialize`, `notifications/initialized`, `ping`, `tools/list`, and `tools/call`
//! with a strict 4 MB line cap (enforced while reading, so an overlong line never allocates
//! more than the cap) and integrated `SafetyGate` enforcement.
//!
//! JSON-RPC 2.0 compliance highlights:
//! * requests require `"jsonrpc": "2.0"`; malformed envelopes return `-32600 Invalid Request`
//!   while syntactically invalid JSON returns `-32700 Parse error`,
//! * any structurally valid request object without an `id` member (including unknown
//!   `notifications/*` methods) is treated as a notification and never receives a response,
//! * an explicit `"id": null` is still a request and receives a response with `id: null`,
//! * JSON-RPC batches (JSON arrays) are supported, and
//! * invalid UTF-8 or overlong input lines are rejected without terminating the server loop.

use serde::Serialize;
use serde_json::{Map, Value, json};
use std::io::{BufRead, Write};

use crate::safety::{ActionKind, ActionStep, SafetyDecision, SafetyGate, SafetyOutboundContext};
use crate::state::AppSettings;

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
pub const MCP_SERVER_NAME: &str = "aere-cue";
pub const MCP_SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const MAX_STDIO_LINE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum number of JSON-RPC messages permitted in a single batch array.
pub const MAX_BATCH_SIZE: usize = 256;

/// JSON-RPC 2.0 standard error codes.
const PARSE_ERROR: i32 = -32700;
const INVALID_REQUEST: i32 = -32600;
const METHOD_NOT_FOUND: i32 = -32601;
const INVALID_PARAMS: i32 = -32602;

/// All arguments accepted by `cue_evaluate_safety` (matching its `inputSchema`).
const EVALUATE_SAFETY_ARGUMENTS: &[&str] = &[
    "kind",
    "target",
    "label",
    "window_title",
    "page_host",
    "page_url",
    "web_tainted",
    "frontmost_app",
    "dialog_text",
];

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i32,
    message: String,
}

/// Stateful MCP JSON-RPC 2.0 server backed by `AppSettings` and `SafetyGate`.
#[derive(Debug, Clone)]
pub struct McpServer {
    pub settings: AppSettings,
    pub initialized: bool,
}

impl Default for McpServer {
    fn default() -> Self {
        Self::new(AppSettings::default())
    }
}

enum LineRead {
    Eof,
    Line(Vec<u8>),
    TooLong,
}

/// Reads one `\n`-terminated line while never buffering more than `max_bytes` bytes.
///
/// Overlong lines are drained up to and including their newline and reported once as
/// [`LineRead::TooLong`]. A final line without a trailing newline is returned when EOF is hit.
fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> std::io::Result<LineRead> {
    let mut buf: Vec<u8> = Vec::new();
    let mut too_long = false;

    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if too_long {
                return Ok(LineRead::TooLong);
            }
            if buf.is_empty() {
                return Ok(LineRead::Eof);
            }
            return Ok(LineRead::Line(buf));
        }

        let (chunk_len, found_newline) = match available.iter().position(|&b| b == b'\n') {
            Some(pos) => (pos + 1, true),
            None => (available.len(), false),
        };

        if !too_long {
            if buf.len() + chunk_len > max_bytes {
                too_long = true;
                buf.clear();
                buf.shrink_to_fit();
            } else {
                buf.extend_from_slice(&available[..chunk_len]);
            }
        }
        reader.consume(chunk_len);

        if found_newline {
            return Ok(if too_long {
                LineRead::TooLong
            } else {
                LineRead::Line(buf)
            });
        }
    }
}

impl McpServer {
    pub fn new(settings: AppSettings) -> Self {
        Self {
            settings,
            initialized: false,
        }
    }

    /// Runs the blocking newline-delimited JSON-RPC 2.0 loop over `reader` and `writer`.
    ///
    /// The loop keeps running across recoverable client errors (parse errors, invalid
    /// requests, overlong lines, invalid UTF-8) and returns only on transport I/O failure.
    pub fn run_stdio<R: BufRead, W: Write>(
        &mut self,
        mut reader: R,
        mut writer: W,
    ) -> std::io::Result<()> {
        loop {
            let raw_line = match read_bounded_line(&mut reader, MAX_STDIO_LINE_BYTES)? {
                LineRead::Eof => break,
                LineRead::TooLong => {
                    let err = Self::error_response(
                        Value::Null,
                        INVALID_REQUEST,
                        format!("Invalid Request: line exceeds {MAX_STDIO_LINE_BYTES} byte limit"),
                    );
                    Self::write_response(&mut writer, &err)?;
                    continue;
                }
                LineRead::Line(bytes) => bytes,
            };

            let Ok(text) = std::str::from_utf8(&raw_line) else {
                let err = Self::error_response(
                    Value::Null,
                    PARSE_ERROR,
                    "Parse error: line is not valid UTF-8",
                );
                Self::write_response(&mut writer, &err)?;
                continue;
            };

            let trimmed = text.trim();
            // Tolerate a UTF-8 BOM at the start of a line (common from Windows pipes).
            let trimmed = match trimmed.strip_prefix('\u{feff}') {
                Some(rest) => rest.trim_start(),
                None => trimmed,
            };
            if trimmed.is_empty() {
                continue;
            }

            if let Some(response) = self.handle_line(trimmed) {
                writeln!(writer, "{response}")?;
                writer.flush()?;
            }
        }
        Ok(())
    }

    fn write_response<W: Write>(writer: &mut W, response: &JsonRpcResponse) -> std::io::Result<()> {
        let encoded = serde_json::to_string(response).unwrap_or_default();
        writeln!(writer, "{encoded}")?;
        writer.flush()
    }

    /// Handles a single JSON-RPC 2.0 message (request, notification, or batch) line,
    /// returning `Some(json)` when at least one response must be written and `None` when the
    /// line consisted solely of notifications.
    pub fn handle_line(&mut self, raw: &str) -> Option<String> {
        let value: Value = match serde_json::from_str(raw) {
            Ok(value) => value,
            Err(e) => {
                let resp =
                    Self::error_response(Value::Null, PARSE_ERROR, format!("Parse error: {e}"));
                return Some(Self::encode_response(&resp));
            }
        };

        match value {
            Value::Array(items) => self.handle_batch(items),
            other => self
                .handle_single_value(other)
                .map(|resp| Self::encode_response(&resp)),
        }
    }

    fn handle_batch(&mut self, items: Vec<Value>) -> Option<String> {
        if items.is_empty() {
            let resp = Self::error_response(
                Value::Null,
                INVALID_REQUEST,
                "Invalid Request: batch must contain at least one message",
            );
            return Some(Self::encode_response(&resp));
        }
        if items.len() > MAX_BATCH_SIZE {
            let resp = Self::error_response(
                Value::Null,
                INVALID_REQUEST,
                format!(
                    "Invalid Request: batch size {} exceeds limit of {MAX_BATCH_SIZE}",
                    items.len()
                ),
            );
            return Some(Self::encode_response(&resp));
        }

        let mut responses = Vec::new();
        for item in items {
            if let Some(resp) = self.handle_single_value(item) {
                responses.push(resp);
            }
        }

        if responses.is_empty() {
            None
        } else {
            Some(serde_json::to_string(&responses).unwrap_or_default())
        }
    }

    fn encode_response(response: &JsonRpcResponse) -> String {
        serde_json::to_string(response).unwrap_or_default()
    }

    /// Returns the request id if it is a valid JSON-RPC id (`string`, `number`, or `null`).
    fn valid_id(value: &Value) -> Option<Value> {
        match value {
            Value::Null | Value::String(_) | Value::Number(_) => Some(value.clone()),
            _ => None,
        }
    }

    fn handle_single_value(&mut self, value: Value) -> Option<JsonRpcResponse> {
        let Value::Object(mut obj) = value else {
            return Some(Self::error_response(
                Value::Null,
                INVALID_REQUEST,
                "Invalid Request: message must be a JSON object",
            ));
        };

        // Recover a usable id early so structural errors can echo it when possible.
        let raw_id = obj.get("id").cloned();
        let response_id_for_error = match &raw_id {
            Some(v) => Self::valid_id(v).unwrap_or(Value::Null),
            None => Value::Null,
        };

        if let Some(invalid_id) = raw_id.as_ref().filter(|v| Self::valid_id(v).is_none()) {
            return Some(Self::error_response(
                Value::Null,
                INVALID_REQUEST,
                format!(
                    "Invalid Request: `id` must be a string, number, or null, got {invalid_id}"
                ),
            ));
        }

        match obj.get("jsonrpc") {
            Some(Value::String(version)) if version == "2.0" => {}
            Some(other) => {
                return Some(Self::error_response(
                    response_id_for_error,
                    INVALID_REQUEST,
                    format!("Invalid Request: jsonrpc must be \"2.0\", got {other}"),
                ));
            }
            None => {
                return Some(Self::error_response(
                    response_id_for_error,
                    INVALID_REQUEST,
                    "Invalid Request: missing `jsonrpc` member (must be \"2.0\")",
                ));
            }
        }

        let method = match obj.remove("method") {
            Some(Value::String(method)) if !method.is_empty() => method,
            Some(Value::String(_)) => {
                return Some(Self::error_response(
                    response_id_for_error,
                    INVALID_REQUEST,
                    "Invalid Request: `method` must not be empty",
                ));
            }
            Some(_) => {
                return Some(Self::error_response(
                    response_id_for_error,
                    INVALID_REQUEST,
                    "Invalid Request: `method` must be a string",
                ));
            }
            None => {
                return Some(Self::error_response(
                    response_id_for_error,
                    INVALID_REQUEST,
                    "Invalid Request: missing `method` member",
                ));
            }
        };

        let params = obj.remove("params").unwrap_or(Value::Null);
        let params_are_structured =
            matches!(params, Value::Null | Value::Object(_) | Value::Array(_));

        // A message without an `id` member is a notification: never respond, even for
        // unknown methods or invalid parameters.
        let Some(id) = raw_id else {
            if method == "notifications/initialized" {
                self.initialized = true;
            }
            return None;
        };

        if !params_are_structured {
            return Some(Self::error_response(
                id,
                INVALID_PARAMS,
                "Invalid params: `params` must be an object or array when present",
            ));
        }

        let response = match method.as_str() {
            "initialize" => self.handle_initialize(id, &params),
            "ping" => Self::ok_response(id, json!({})),
            "tools/list" => Self::ok_response(id, json!({ "tools": Self::tool_definitions() })),
            "tools/call" => self.handle_tool_call(id, &params),
            other => {
                Self::error_response(id, METHOD_NOT_FOUND, format!("Method not found: {other}"))
            }
        };

        Some(response)
    }

    fn handle_initialize(&mut self, id: Value, params: &Value) -> JsonRpcResponse {
        match params {
            Value::Null => {}
            Value::Object(map) => {
                if let Some(version) = map.get("protocolVersion")
                    && !version.is_string()
                {
                    return Self::error_response(
                        id,
                        INVALID_PARAMS,
                        "Invalid params: `protocolVersion` must be a string",
                    );
                }
            }
            Value::Array(_) => {
                return Self::error_response(
                    id,
                    INVALID_PARAMS,
                    "Invalid params: initialize params must be an object",
                );
            }
            _ => unreachable!("params were validated as structured before dispatch"),
        }

        self.initialized = true;
        Self::ok_response(
            id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": { "listChanged": false }
                },
                "serverInfo": {
                    "name": MCP_SERVER_NAME,
                    "version": MCP_SERVER_VERSION
                }
            }),
        )
    }

    fn tool_definitions() -> Value {
        json!([
            {
                "name": "cue_status",
                "description": "Return Aere Cue's current pose, theme, and safety mode settings.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            },
            {
                "name": "cue_evaluate_safety",
                "description": "Evaluate a proposed desktop/browser action through Aere Cue's SafetyGate (enforcing absolute checkout/payment safeguards).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": [
                                "click",
                                "type_text",
                                "open_app",
                                "menu_action",
                                "key_combo",
                                "submit_form",
                                "open_url",
                                "run_shell",
                                "browser_script",
                                "dialog_response",
                                "send_message",
                                "delete_file"
                            ]
                        },
                        "target": { "type": "string" },
                        "label": { "type": "string" },
                        "window_title": { "type": "string" },
                        "page_host": { "type": "string" },
                        "page_url": { "type": "string" },
                        "web_tainted": { "type": "boolean" },
                        "frontmost_app": { "type": "string" },
                        "dialog_text": { "type": "string" }
                    },
                    "required": ["kind", "target"],
                    "additionalProperties": false
                }
            }
        ])
    }

    fn handle_tool_call(&self, id: Value, params: &Value) -> JsonRpcResponse {
        let Some(params_obj) = params.as_object() else {
            return Self::error_response(
                id,
                INVALID_PARAMS,
                "Invalid params: `tools/call` params must be an object",
            );
        };
        let Some(name) = params_obj.get("name").and_then(Value::as_str) else {
            return Self::error_response(id, INVALID_PARAMS, "Invalid params: missing tool `name`");
        };

        let args = match params_obj.get("arguments") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(map)) => map.clone(),
            Some(_) => {
                return Self::error_response(
                    id,
                    INVALID_PARAMS,
                    "Invalid params: `arguments` must be an object",
                );
            }
        };

        match name {
            "cue_status" => {
                if let Some(unknown) = args.keys().next() {
                    return Self::error_response(
                        id,
                        INVALID_PARAMS,
                        format!("Invalid params: unknown argument `{unknown}` for `cue_status`"),
                    );
                }
                let payload = serde_json::to_string_pretty(&self.settings).unwrap_or_default();
                Self::ok_response(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": payload }],
                        "isError": false
                    }),
                )
            }
            "cue_evaluate_safety" => self.handle_evaluate_safety(id, &args),
            unknown => Self::error_response(id, INVALID_PARAMS, format!("Unknown tool: {unknown}")),
        }
    }

    fn handle_evaluate_safety(&self, id: Value, args: &Map<String, Value>) -> JsonRpcResponse {
        if let Some(unknown) = args
            .keys()
            .find(|key| !EVALUATE_SAFETY_ARGUMENTS.contains(&key.as_str()))
        {
            return Self::error_response(
                id,
                INVALID_PARAMS,
                format!("Invalid params: unknown argument `{unknown}` for `cue_evaluate_safety`"),
            );
        }

        let kind = match args.get("kind") {
            Some(Value::String(raw)) => {
                match serde_json::from_value::<ActionKind>(Value::String(raw.clone())) {
                    Ok(kind) => kind,
                    Err(_) => {
                        return Self::error_response(
                            id,
                            INVALID_PARAMS,
                            format!("Invalid params: unsupported action `kind` '{raw}'"),
                        );
                    }
                }
            }
            Some(_) => {
                return Self::error_response(
                    id,
                    INVALID_PARAMS,
                    "Invalid params: `kind` must be a string",
                );
            }
            None => {
                return Self::error_response(
                    id,
                    INVALID_PARAMS,
                    "Invalid params: missing or invalid `kind`",
                );
            }
        };

        let target = match args.get("target") {
            Some(Value::String(target)) => target,
            Some(_) => {
                return Self::error_response(
                    id,
                    INVALID_PARAMS,
                    "Invalid params: `target` must be a string",
                );
            }
            None => {
                return Self::error_response(
                    id,
                    INVALID_PARAMS,
                    "Invalid params: missing `target`",
                );
            }
        };

        let label = match Self::optional_string_arg(args, "label") {
            Ok(value) => value,
            Err(msg) => return Self::error_response(id, INVALID_PARAMS, msg),
        };
        let window_title = match Self::optional_string_arg(args, "window_title") {
            Ok(value) => value.unwrap_or_default().to_string(),
            Err(msg) => return Self::error_response(id, INVALID_PARAMS, msg),
        };
        let page_host = match Self::optional_string_arg(args, "page_host") {
            Ok(value) => value.unwrap_or_default().to_string(),
            Err(msg) => return Self::error_response(id, INVALID_PARAMS, msg),
        };
        let page_url = match Self::optional_string_arg(args, "page_url") {
            Ok(value) => value.unwrap_or_default().to_string(),
            Err(msg) => return Self::error_response(id, INVALID_PARAMS, msg),
        };
        let frontmost_app = match Self::optional_string_arg(args, "frontmost_app") {
            Ok(value) => value.unwrap_or_default().to_string(),
            Err(msg) => return Self::error_response(id, INVALID_PARAMS, msg),
        };
        let dialog_text = match Self::optional_string_arg(args, "dialog_text") {
            Ok(value) => value.map(str::to_string),
            Err(msg) => return Self::error_response(id, INVALID_PARAMS, msg),
        };
        let web_tainted = match args.get("web_tainted") {
            None => false,
            Some(Value::Bool(value)) => *value,
            Some(_) => {
                return Self::error_response(
                    id,
                    INVALID_PARAMS,
                    "Invalid params: `web_tainted` must be a boolean",
                );
            }
        };

        let mut step = ActionStep::new(kind, target);
        if let Some(label) = label {
            step = step.with_label(label);
        }
        step = step.with_web_tainted(web_tainted);

        let ctx = SafetyOutboundContext {
            frontmost_app,
            window_title,
            page_host,
            page_url,
            dialog_text,
        };

        let decision = SafetyGate::evaluate_decision(&step, &ctx, &self.settings);
        let is_blocked = matches!(decision, SafetyDecision::HardBlock(_));
        let text = serde_json::to_string(&decision).unwrap_or_default();

        Self::ok_response(
            id,
            json!({
                "content": [{ "type": "text", "text": text }],
                "isError": is_blocked
            }),
        )
    }

    fn optional_string_arg<'a>(
        args: &'a Map<String, Value>,
        key: &str,
    ) -> Result<Option<&'a str>, String> {
        match args.get(key) {
            None => Ok(None),
            Some(Value::String(value)) => Ok(Some(value.as_str())),
            Some(_) => Err(format!("Invalid params: `{key}` must be a string")),
        }
    }

    fn ok_response(id: Value, result: Value) -> JsonRpcResponse {
        JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    fn error_response(id: Value, code: i32, message: impl Into<String>) -> JsonRpcResponse {
        JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn parse_response(raw: &str) -> Value {
        serde_json::from_str(raw).unwrap()
    }

    fn call(server: &mut McpServer, request: Value) -> Value {
        let raw = server.handle_line(&request.to_string()).unwrap();
        parse_response(&raw)
    }

    #[test]
    fn mcp_initialize_ping_and_tools_list() {
        let input = concat!(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
            "\n",
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            "\n",
            r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#,
            "\n",
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#,
            "\n",
        );

        let mut server = McpServer::default();
        let mut out = Vec::new();
        server
            .run_stdio(Cursor::new(input.as_bytes()), &mut out)
            .unwrap();

        let output = String::from_utf8(out).unwrap();
        let lines: Vec<Value> = output
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        // Notification produces no output, so exactly 3 responses.
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["jsonrpc"], "2.0");
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[0]["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(lines[0]["result"]["serverInfo"]["name"], MCP_SERVER_NAME);
        assert_eq!(
            lines[0]["result"]["serverInfo"]["version"],
            MCP_SERVER_VERSION
        );
        assert_eq!(
            lines[0]["result"]["capabilities"]["tools"]["listChanged"],
            false
        );
        assert!(lines[0].get("error").is_none());

        assert_eq!(lines[1]["id"], 2);
        assert_eq!(lines[1]["result"], json!({}));

        assert_eq!(lines[2]["id"], 3);
        let tools = lines[2]["result"]["tools"].as_array().unwrap();
        assert!(tools.iter().any(|t| t["name"] == "cue_status"));
        assert!(tools.iter().any(|t| t["name"] == "cue_evaluate_safety"));
    }

    #[test]
    fn mcp_tools_call_enforces_checkout_safeguard_even_when_live_dangerously() {
        let settings = AppSettings {
            live_dangerously: true,
            confirm_risky_actions: false,
            ..Default::default()
        };
        let mut server = McpServer::new(settings);

        let req = json!({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": "cue_evaluate_safety",
                "arguments": {
                    "kind": "click",
                    "target": "Pay $29.00",
                    "page_host": "checkout.stripe.com"
                }
            }
        });

        let raw_resp = server.handle_line(&req.to_string()).unwrap();
        let resp: Value = serde_json::from_str(&raw_resp).unwrap();
        assert_eq!(resp["id"], 42);
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let decision: SafetyDecision = serde_json::from_str(text).unwrap();
        assert!(matches!(
            decision,
            SafetyDecision::RequireConfirmation(r) if r.is_absolute_checkout_safeguard
        ));
    }

    #[test]
    fn mcp_invalid_json_returns_parse_error() {
        let mut server = McpServer::default();
        let raw_resp = server.handle_line("{not valid json").unwrap();
        let resp: Value = serde_json::from_str(&raw_resp).unwrap();
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["id"], Value::Null);
        assert_eq!(resp["error"]["code"], PARSE_ERROR);
        assert!(resp.get("result").is_none());
    }

    #[test]
    fn mcp_invalid_envelopes_return_invalid_request_not_parse_error() {
        let mut server = McpServer::default();

        // Valid JSON that is not an object.
        for raw in ["\"hello\"", "123", "null", "true"] {
            let resp = parse_response(&server.handle_line(raw).unwrap());
            assert_eq!(resp["id"], Value::Null, "input {raw}");
            assert_eq!(resp["error"]["code"], INVALID_REQUEST, "input {raw}");
        }

        // Missing / wrong jsonrpc version.
        let resp = call(&mut server, json!({"id": 7, "method": "ping"}));
        assert_eq!(resp["id"], 7);
        assert_eq!(resp["error"]["code"], INVALID_REQUEST);

        let resp = call(
            &mut server,
            json!({"jsonrpc": "1.0", "id": "abc", "method": "ping"}),
        );
        assert_eq!(resp["id"], "abc");
        assert_eq!(resp["error"]["code"], INVALID_REQUEST);

        // jsonrpc supplied as a number is an invalid request, not a parse error.
        let resp = parse_response(
            &server
                .handle_line(r#"{"jsonrpc":2.0,"id":1,"method":"ping"}"#)
                .unwrap(),
        );
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["error"]["code"], INVALID_REQUEST);

        // Missing / non-string / empty method.
        for request in [
            json!({"jsonrpc": "2.0", "id": 1}),
            json!({"jsonrpc": "2.0", "id": 1, "method": 5}),
            json!({"jsonrpc": "2.0", "id": 1, "method": ""}),
        ] {
            let resp = call(&mut server, request);
            assert_eq!(resp["id"], 1);
            assert_eq!(resp["error"]["code"], INVALID_REQUEST);
        }

        // Invalid id types (boolean / object / array).
        for bad_id in [json!(true), json!({"a": 1}), json!([1])] {
            let resp = call(
                &mut server,
                json!({"jsonrpc": "2.0", "id": bad_id, "method": "ping"}),
            );
            assert_eq!(resp["id"], Value::Null);
            assert_eq!(resp["error"]["code"], INVALID_REQUEST);
        }

        // Batch containing a non-object item reports an invalid request for that item.
        let resp = parse_response(
            &server
                .handle_line("[1, {\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\"}]")
                .unwrap(),
        );
        let arr = resp.as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["error"]["code"], INVALID_REQUEST);
        assert_eq!(arr[0]["id"], Value::Null);
        assert_eq!(arr[1]["id"], 9);
        assert_eq!(arr[1]["result"], json!({}));

        // Empty batch.
        let resp = parse_response(&server.handle_line("[]").unwrap());
        assert_eq!(resp["error"]["code"], INVALID_REQUEST);
        assert_eq!(resp["id"], Value::Null);
    }

    #[test]
    fn mcp_notification_semantics_and_null_id() {
        let mut server = McpServer::default();

        // No id member at all -> notification, no response even for unknown methods or bad params.
        for raw in [
            r#"{"jsonrpc":"2.0","method":"ping"}"#,
            r#"{"jsonrpc":"2.0","method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","method":"no/such/method"}"#,
            r#"{"jsonrpc":"2.0","method":"tools/call","params":"not-structured"}"#,
            r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}}"#,
        ] {
            assert_eq!(server.handle_line(raw), None, "input {raw}");
        }
        assert!(!server.initialized);

        // notifications/initialized flips initialized without output.
        assert_eq!(
            server.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#),
            None
        );
        assert!(server.initialized);

        // Explicit null id is a request and gets a response with id null.
        let resp = call(
            &mut server,
            json!({"jsonrpc": "2.0", "id": null, "method": "ping"}),
        );
        assert_eq!(resp["id"], Value::Null);
        assert_eq!(resp["result"], json!({}));
        assert!(resp.get("error").is_none());

        // notifications/initialized sent as a request is an unknown method.
        let mut fresh = McpServer::default();
        let resp = call(
            &mut fresh,
            json!({"jsonrpc": "2.0", "id": 1, "method": "notifications/initialized"}),
        );
        assert_eq!(resp["error"]["code"], METHOD_NOT_FOUND);
        assert!(!fresh.initialized);
    }

    #[test]
    fn mcp_unknown_method_and_params_validation() {
        let mut server = McpServer::default();

        let resp = call(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 1, "method": "resources/list"}),
        );
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["error"]["code"], METHOD_NOT_FOUND);

        let resp = call(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": "bad"}),
        );
        assert_eq!(resp["error"]["code"], INVALID_PARAMS);

        // params array is structurally valid; ping ignores it.
        let resp = call(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 3, "method": "ping", "params": []}),
        );
        assert_eq!(resp["result"], json!({}));

        // initialize rejects non-object params and non-string protocolVersion.
        let resp = call(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 4, "method": "initialize", "params": []}),
        );
        assert_eq!(resp["error"]["code"], INVALID_PARAMS);

        let resp = call(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "initialize",
                "params": {"protocolVersion": 20241105}
            }),
        );
        assert_eq!(resp["error"]["code"], INVALID_PARAMS);

        // Any requested protocol version still negotiates down to the supported one.
        let resp = call(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"}
            }),
        );
        assert_eq!(resp["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert!(server.initialized);

        // tools/call with no params / non-object params / missing name.
        for request in [
            json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call"}),
            json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": []}),
            json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {}}),
        ] {
            let resp = call(&mut server, request);
            assert_eq!(resp["error"]["code"], INVALID_PARAMS);
        }

        // Unknown tool name.
        let resp = call(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "does_not_exist", "arguments": {}}
            }),
        );
        assert_eq!(resp["error"]["code"], INVALID_PARAMS);
        assert!(
            resp["error"]["message"]
                .as_str()
                .unwrap()
                .contains("Unknown tool")
        );
    }

    #[test]
    fn mcp_tools_list_schema_matches_action_kind_enum() {
        let mut server = McpServer::default();
        let resp = call(
            &mut server,
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
        );
        let tools = resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);

        let mut names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        names.sort();
        assert_eq!(names, vec!["cue_evaluate_safety", "cue_status"]);

        for tool in tools {
            let schema = &tool["inputSchema"];
            assert_eq!(schema["type"], "object");
            assert_eq!(schema["additionalProperties"], false);
            assert!(schema["properties"].is_object());
            for required in schema["required"].as_array().into_iter().flatten() {
                let key = required.as_str().unwrap();
                assert!(
                    schema["properties"].get(key).is_some(),
                    "required property {key} missing from properties"
                );
            }
        }

        let evaluate = tools
            .iter()
            .find(|t| t["name"] == "cue_evaluate_safety")
            .unwrap();
        let schema = &evaluate["inputSchema"];
        let kind_enum: Vec<&str> = schema["properties"]["kind"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();

        let mut unique = kind_enum.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), kind_enum.len(), "duplicate enum values");

        // Every ActionKind variant must be advertised by the schema.
        let all_kinds = [
            ActionKind::Click,
            ActionKind::TypeText,
            ActionKind::OpenApp,
            ActionKind::MenuAction,
            ActionKind::KeyCombo,
            ActionKind::SubmitForm,
            ActionKind::OpenUrl,
            ActionKind::RunShell,
            ActionKind::BrowserScript,
            ActionKind::DialogResponse,
            ActionKind::SendMessage,
            ActionKind::DeleteFile,
        ];
        for kind in all_kinds {
            let serialized = serde_json::to_value(&kind).unwrap();
            let name = serialized.as_str().unwrap();
            assert!(
                kind_enum.contains(&name),
                "schema enum missing ActionKind::{kind:?} ({name})"
            );
        }
        assert_eq!(kind_enum.len(), 12);
    }

    #[test]
    fn mcp_tools_call_accepts_every_schema_kind() {
        let mut server = McpServer::default();
        for kind in [
            "click",
            "type_text",
            "open_app",
            "menu_action",
            "key_combo",
            "submit_form",
            "open_url",
            "run_shell",
            "browser_script",
            "dialog_response",
            "send_message",
            "delete_file",
        ] {
            let target = if kind == "open_url" {
                "https://example.com"
            } else {
                "hello world"
            };
            let resp = call(
                &mut server,
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "cue_evaluate_safety",
                        "arguments": {"kind": kind, "target": target}
                    }
                }),
            );
            assert!(resp.get("error").is_none(), "kind {kind} rejected: {resp}");
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            let decision: SafetyDecision = serde_json::from_str(text).unwrap();
            assert!(
                !matches!(decision, SafetyDecision::HardBlock(_)),
                "kind {kind}"
            );
        }
    }

    #[test]
    fn mcp_tools_call_validates_argument_types_and_unknown_arguments() {
        let mut server = McpServer::default();

        let cases = [
            ("cue_status", json!({"unexpected": 1}), "unknown argument"),
            ("cue_evaluate_safety", json!({"target": "x"}), "kind"),
            ("cue_evaluate_safety", json!({"kind": "click"}), "target"),
            (
                "cue_evaluate_safety",
                json!({"kind": "click", "target": 123}),
                "`target` must be a string",
            ),
            (
                "cue_evaluate_safety",
                json!({"kind": "teleport", "target": "x"}),
                "unsupported action",
            ),
            (
                "cue_evaluate_safety",
                json!({"kind": 7, "target": "x"}),
                "`kind` must be a string",
            ),
            (
                "cue_evaluate_safety",
                json!({"kind": "click", "target": "x", "label": 5}),
                "`label` must be a string",
            ),
            (
                "cue_evaluate_safety",
                json!({"kind": "click", "target": "x", "window_title": false}),
                "`window_title` must be a string",
            ),
            (
                "cue_evaluate_safety",
                json!({"kind": "click", "target": "x", "page_host": []}),
                "`page_host` must be a string",
            ),
            (
                "cue_evaluate_safety",
                json!({"kind": "click", "target": "x", "page_url": {}}),
                "`page_url` must be a string",
            ),
            (
                "cue_evaluate_safety",
                json!({"kind": "click", "target": "x", "web_tainted": "true"}),
                "`web_tainted` must be a boolean",
            ),
            (
                "cue_evaluate_safety",
                json!({"kind": "click", "target": "x", "extra": true}),
                "unknown argument",
            ),
        ];

        for (tool, arguments, expected_message) in cases {
            let resp = call(
                &mut server,
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": tool, "arguments": arguments}
                }),
            );
            assert_eq!(resp["error"]["code"], INVALID_PARAMS, "args {arguments}");
            let message = resp["error"]["message"].as_str().unwrap();
            assert!(
                message.contains(expected_message),
                "expected '{expected_message}' in '{message}'"
            );
        }

        // Non-object arguments payload.
        let resp = call(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "cue_status", "arguments": [1, 2, 3]}
            }),
        );
        assert_eq!(resp["error"]["code"], INVALID_PARAMS);

        // Missing arguments or explicit null arguments both default to {}.
        for params in [
            json!({"name": "cue_status"}),
            json!({"name": "cue_status", "arguments": null}),
        ] {
            let resp = call(
                &mut server,
                json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": params}),
            );
            assert!(resp.get("error").is_none());
            assert_eq!(resp["result"]["isError"], false);
            let status: AppSettings =
                serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap())
                    .unwrap();
            assert_eq!(status, server.settings);
        }
    }

    #[test]
    fn mcp_batch_requests_aggregate_responses_and_suppress_notifications() {
        let mut server = McpServer::default();
        let batch = json!([
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "nope"},
            {"jsonrpc": "2.0", "method": "nope"}
        ]);
        let raw = server.handle_line(&batch.to_string()).unwrap();
        let responses: Vec<Value> = serde_json::from_str(&raw).unwrap();
        assert_eq!(responses.len(), 3);
        assert_eq!(responses[0]["id"], 1);
        assert_eq!(
            responses[0]["result"]["protocolVersion"],
            MCP_PROTOCOL_VERSION
        );
        assert_eq!(responses[1]["id"], 2);
        assert_eq!(responses[1]["result"], json!({}));
        assert_eq!(responses[2]["id"], 3);
        assert_eq!(responses[2]["error"]["code"], METHOD_NOT_FOUND);
        assert!(server.initialized);

        // A batch containing only notifications (including unknown ones) produces no output.
        let notifications_only = json!([
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}}
        ]);
        assert_eq!(server.handle_line(&notifications_only.to_string()), None);
    }

    #[test]
    fn mcp_run_stdio_recovers_from_invalid_utf8_and_handles_crlf_and_eof_without_newline() {
        let mut input: Vec<u8> = Vec::new();
        input.extend_from_slice(b"\n   \r\n");
        input.extend_from_slice(&[0xff, 0xfe, b'{', b'\n']);
        input.extend_from_slice(br#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#);
        input.extend_from_slice(b"\r\n");
        // UTF-8 BOM before the next request.
        input.extend_from_slice(b"\xEF\xBB\xBF");
        input.extend_from_slice(br#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#);
        // Final line without trailing newline.
        input.extend_from_slice(b"\n");
        input.extend_from_slice(br#"{"jsonrpc":"2.0","id":3,"method":"ping"}"#);

        let mut server = McpServer::default();
        let mut out = Vec::new();
        server.run_stdio(Cursor::new(input), &mut out).unwrap();

        let output = String::from_utf8(out).unwrap();
        let responses: Vec<Value> = output
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(responses.len(), 4);
        assert_eq!(responses[0]["id"], Value::Null);
        assert_eq!(responses[0]["error"]["code"], PARSE_ERROR);
        assert_eq!(responses[1]["id"], 1);
        assert_eq!(responses[1]["result"], json!({}));
        assert_eq!(responses[2]["id"], 2);
        assert_eq!(responses[3]["id"], 3);
        assert_eq!(responses[3]["result"], json!({}));
    }

    #[test]
    fn mcp_run_stdio_enforces_line_cap_while_discarding_remainder() {
        let mut input: Vec<u8> = Vec::new();
        // Overlong line (cap + 1 bytes including newline).
        input.extend(std::iter::repeat_n(b'x', MAX_STDIO_LINE_BYTES));
        input.push(b'\n');
        input.extend_from_slice(br#"{"jsonrpc":"2.0","id":9,"method":"ping"}"#);
        input.push(b'\n');

        let mut server = McpServer::default();
        let mut out = Vec::new();
        server.run_stdio(Cursor::new(input), &mut out).unwrap();

        let output = String::from_utf8(out).unwrap();
        let responses: Vec<Value> = output
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(responses.len(), 2);
        assert_eq!(responses[0]["id"], Value::Null);
        assert_eq!(responses[0]["error"]["code"], INVALID_REQUEST);
        assert!(
            responses[0]["error"]["message"]
                .as_str()
                .unwrap()
                .contains("exceeds")
        );
        // The stream stayed aligned after discarding the overlong line.
        assert_eq!(responses[1]["id"], 9);
        assert_eq!(responses[1]["result"], json!({}));
    }

    #[test]
    fn mcp_tools_call_hard_block_reports_is_error_true() {
        let mut server = McpServer::default();
        let resp = call(
            &mut server,
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "cue_evaluate_safety",
                    "arguments": {
                        "kind": "run_shell",
                        "target": "security dump-keychain"
                    }
                }
            }),
        );
        assert_eq!(resp["id"], 5);
        assert_eq!(resp["result"]["isError"], true);
        let decision: SafetyDecision =
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(matches!(decision, SafetyDecision::HardBlock(_)));
    }

    #[test]
    fn mcp_stdio_session_handles_realistic_safety_payloads_and_preserves_ids() {
        let settings = AppSettings {
            live_dangerously: true,
            confirm_risky_actions: false,
            ..Default::default()
        };
        let mut server = McpServer::new(settings);
        let requests = [
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"cue-test","version":"1.0"}}}),
            json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            json!({"jsonrpc":"2.0","id":"status","method":"tools/call","params":{"name":"cue_status"}}),
            // Scoped temp cleanup is allowed in live-dangerously mode.
            json!({"jsonrpc":"2.0","id":"cleanup","method":"tools/call","params":{"name":"cue_evaluate_safety","arguments":{"kind":"run_shell","target":"rm -rf /private/tmp/oc4-cleanup"}}}),
            // Destructive root delete is still hard-blocked.
            json!({"jsonrpc":"2.0","id":"wipe","method":"tools/call","params":{"name":"cue_evaluate_safety","arguments":{"kind":"run_shell","target":"echo ok && rm -rf /"}}}),
            // Checkout button with a non-ASCII label stays an absolute checkout safeguard.
            json!({"jsonrpc":"2.0","id":"pay","method":"tools/call","params":{"name":"cue_evaluate_safety","arguments":{"kind":"click","target":"Pay $19.99","label":"Pagar ahora — café","page_host":"shop.example.com","window_title":"Checkout"}}}),
            // Safe navigation inside checkout stays allowed.
            json!({"jsonrpc":"2.0","id":"cancel","method":"tools/call","params":{"name":"cue_evaluate_safety","arguments":{"kind":"click","target":"Continue shopping","page_host":"shop.example.com","window_title":"Checkout"}}}),
        ];
        let mut input = String::new();
        for request in &requests {
            input.push_str(&request.to_string());
            input.push('\n');
        }
        let mut out = Vec::new();
        server
            .run_stdio(Cursor::new(input.into_bytes()), &mut out)
            .unwrap();
        let output = String::from_utf8(out).unwrap();
        let responses: Vec<Value> = output
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        // Notification produces no line.
        assert_eq!(responses.len(), requests.len() - 1);
        assert_eq!(responses[0]["id"], 1);
        assert_eq!(responses[1]["id"], "status");
        let status: AppSettings = serde_json::from_str(
            responses[1]["result"]["content"][0]["text"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert!(status.live_dangerously);

        let decision = |index: usize| -> (SafetyDecision, bool) {
            let resp = &responses[index];
            let text = resp["result"]["content"][0]["text"].as_str().unwrap();
            (
                serde_json::from_str::<SafetyDecision>(text).unwrap(),
                resp["result"]["isError"].as_bool().unwrap(),
            )
        };

        assert_eq!(responses[2]["id"], "cleanup");
        let (cleanup, cleanup_err) = decision(2);
        assert_eq!(cleanup, SafetyDecision::Allow);
        assert!(!cleanup_err);

        assert_eq!(responses[3]["id"], "wipe");
        let (wipe, wipe_err) = decision(3);
        assert!(matches!(wipe, SafetyDecision::HardBlock(_)));
        assert!(wipe_err);

        assert_eq!(responses[4]["id"], "pay");
        let (pay, pay_err) = decision(4);
        assert!(
            matches!(pay, SafetyDecision::RequireConfirmation(risk) if risk.is_absolute_checkout_safeguard)
        );
        assert!(!pay_err);

        assert_eq!(responses[5]["id"], "cancel");
        let (cancel, cancel_err) = decision(5);
        assert_eq!(cancel, SafetyDecision::Allow);
        assert!(!cancel_err);
    }

    #[test]
    fn mcp_rejects_oversized_batch_requests() {
        let mut server = McpServer::default();
        let batch: Vec<Value> = (0..=MAX_BATCH_SIZE)
            .map(|i| json!({"jsonrpc": "2.0", "id": i, "method": "ping"}))
            .collect();
        let raw = server
            .handle_line(&serde_json::to_string(&batch).unwrap())
            .unwrap();
        let resp = parse_response(&raw);
        assert_eq!(resp["id"], Value::Null);
        assert_eq!(resp["error"]["code"], INVALID_REQUEST);
        assert!(
            resp["error"]["message"]
                .as_str()
                .unwrap()
                .contains("batch size")
        );
    }

    #[test]
    fn mcp_evaluate_safety_enforces_frontmost_app_and_dialog_context() {
        let mut server = McpServer::new(AppSettings {
            live_dangerously: true,
            confirm_risky_actions: false,
            ..Default::default()
        });
        let evaluate = |server: &mut McpServer, arguments: Value| -> (Value, bool) {
            let resp = call(
                server,
                json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "cue_evaluate_safety", "arguments": arguments}
                }),
            );
            let is_error = resp["result"]["isError"].as_bool().unwrap_or(false);
            let decision: Value =
                serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap())
                    .unwrap();
            (decision, is_error)
        };

        // Hidden/password-manager app UI is hard-blocked even in live-dangerously mode.
        let (decision, is_error) = evaluate(
            &mut server,
            json!({"kind": "click", "target": "Reveal", "frontmost_app": "1Password"}),
        );
        assert_eq!(decision["decision"], "hard_block");
        assert!(is_error);

        // A password prompt hard-blocks typing into it.
        let (decision, is_error) = evaluate(
            &mut server,
            json!({"kind": "type_text", "target": "hunter2", "dialog_text": "Enter your password to continue"}),
        );
        assert_eq!(decision["decision"], "hard_block");
        assert!(is_error);

        // An ordinary app with no sensitive dialog remains allowed for routine clicks.
        let (decision, is_error) = evaluate(
            &mut server,
            json!({"kind": "click", "target": "Save", "frontmost_app": "TextEdit"}),
        );
        assert_eq!(decision["decision"], "allow");
        assert!(!is_error);

        // Optional context fields are still type-checked.
        for bad in [
            json!({"kind": "click", "target": "Save", "frontmost_app": 7}),
            json!({"kind": "click", "target": "Save", "dialog_text": ["nope"]}),
        ] {
            let resp = call(
                &mut server,
                json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "cue_evaluate_safety", "arguments": bad}
                }),
            );
            assert_eq!(resp["error"]["code"], INVALID_PARAMS, "args {bad}");
        }
    }
}
