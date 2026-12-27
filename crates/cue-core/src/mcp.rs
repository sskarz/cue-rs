//! Zero-dependency MCP (Model Context Protocol `2024-11-05`) JSON-RPC 2.0 stdio server.
//!
//! Supports `initialize`, `notifications/initialized`, `ping`, `tools/list`, and `tools/call`
//! with a strict 4 MB line cap and integrated `SafetyGate` enforcement.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{BufRead, Write};

use crate::safety::{ActionKind, ActionStep, SafetyDecision, SafetyGate, SafetyOutboundContext};
use crate::state::AppSettings;

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
pub const MCP_SERVER_NAME: &str = "aere-cue";
pub const MCP_SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const MAX_STDIO_LINE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[serde(default)]
    jsonrpc: String,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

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

impl McpServer {
    pub fn new(settings: AppSettings) -> Self {
        Self {
            settings,
            initialized: false,
        }
    }

    /// Runs the blocking newline-delimited JSON-RPC 2.0 loop over `reader` and `writer`.
    pub fn run_stdio<R: BufRead, W: Write>(
        &mut self,
        mut reader: R,
        mut writer: W,
    ) -> std::io::Result<()> {
        let mut line = String::new();
        loop {
            line.clear();
            let bytes_read = reader.read_line(&mut line)?;
            if bytes_read == 0 {
                break;
            }
            if line.len() > MAX_STDIO_LINE_BYTES {
                let err = Self::error_response(
                    Value::Null,
                    -32600,
                    format!("Invalid Request: line exceeds {MAX_STDIO_LINE_BYTES} byte limit"),
                );
                writeln!(writer, "{}", serde_json::to_string(&err).unwrap())?;
                writer.flush()?;
                continue;
            }
            let trimmed = line.trim();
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

    /// Handles a single JSON-RPC 2.0 request line, returning `Some(json)` for requests
    /// and `None` for notifications.
    pub fn handle_line(&mut self, raw: &str) -> Option<String> {
        let req: JsonRpcRequest = match serde_json::from_str(raw) {
            Ok(r) => r,
            Err(e) => {
                let resp = Self::error_response(Value::Null, -32700, format!("Parse error: {e}"));
                return Some(serde_json::to_string(&resp).unwrap());
            }
        };

        // Notifications have no `id` and expect no response.
        if req.id.is_none() && req.method.starts_with("notifications/") {
            if req.method == "notifications/initialized" {
                self.initialized = true;
            }
            return None;
        }

        let id = req.id.unwrap_or(Value::Null);
        if !req.jsonrpc.is_empty() && req.jsonrpc != "2.0" {
            let resp = Self::error_response(id, -32600, "Invalid Request: jsonrpc must be \"2.0\"");
            return Some(serde_json::to_string(&resp).unwrap());
        }

        let response = match req.method.as_str() {
            "initialize" => {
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
            "ping" => Self::ok_response(id, json!({})),
            "tools/list" => Self::ok_response(id, json!({ "tools": Self::tool_definitions() })),
            "tools/call" => self.handle_tool_call(id, &req.params),
            other => Self::error_response(id, -32601, format!("Method not found: {other}")),
        };

        Some(serde_json::to_string(&response).unwrap())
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
                            "enum": ["click", "menu_action", "key_combo", "submit_form", "open_url", "run_shell", "browser_script", "dialog_response", "send_message", "delete_file"]
                        },
                        "target": { "type": "string" },
                        "label": { "type": "string" },
                        "window_title": { "type": "string" },
                        "page_host": { "type": "string" },
                        "page_url": { "type": "string" },
                        "web_tainted": { "type": "boolean" }
                    },
                    "required": ["kind", "target"],
                    "additionalProperties": false
                }
            }
        ])
    }

    fn handle_tool_call(&self, id: Value, params: &Value) -> JsonRpcResponse {
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return Self::error_response(id, -32602, "Invalid params: missing tool `name`");
        };
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        match name {
            "cue_status" => {
                let payload = serde_json::to_string_pretty(&self.settings).unwrap_or_default();
                Self::ok_response(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": payload }],
                        "isError": false
                    }),
                )
            }
            "cue_evaluate_safety" => {
                let kind: ActionKind = match args
                    .get("kind")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok())
                {
                    Some(k) => k,
                    None => {
                        return Self::error_response(
                            id,
                            -32602,
                            "Invalid params: missing or invalid `kind`",
                        );
                    }
                };
                let Some(target) = args.get("target").and_then(Value::as_str) else {
                    return Self::error_response(id, -32602, "Invalid params: missing `target`");
                };

                let mut step = ActionStep::new(kind, target);
                if let Some(label) = args.get("label").and_then(Value::as_str) {
                    step = step.with_label(label);
                }
                if let Some(tainted) = args.get("web_tainted").and_then(Value::as_bool) {
                    step = step.with_web_tainted(tainted);
                }

                let ctx = SafetyOutboundContext {
                    window_title: args
                        .get("window_title")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    page_host: args
                        .get("page_host")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    page_url: args
                        .get("page_url")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    ..Default::default()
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
            unknown => Self::error_response(id, -32602, format!("Unknown tool: {unknown}")),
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
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[0]["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(lines[0]["result"]["serverInfo"]["name"], MCP_SERVER_NAME);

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
        assert_eq!(resp["error"]["code"], -32700);
    }
}
