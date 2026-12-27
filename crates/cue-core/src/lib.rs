//! `cue-core`: Shared, platform-agnostic core for Aere Cue.
//!
//! Houses canonical application state (`CuePose`, `AppSettings`), the `SafetyGate`
//! policy engine (including "I like to live dangerously" and absolute checkout/payment
//! safeguards), and the JSON-RPC 2.0 MCP stdio server.

pub mod mcp;
pub mod safety;
pub mod state;

pub use mcp::{McpServer, MCP_PROTOCOL_VERSION};
pub use safety::{
    ActionKind, ActionStep, SafetyDecision, SafetyGate, SafetyOutboundContext, SafetyRisk,
};
pub use state::{AppSettings, CuePose, ThemeMode};
