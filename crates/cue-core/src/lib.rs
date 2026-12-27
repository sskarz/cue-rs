//! `cue-core`: Shared, platform-agnostic core for Aere Cue.
//!
//! Houses canonical application state (`CuePose`, `AppSettings`), the `SafetyGate`
//! policy engine (including "I like to live dangerously" and absolute checkout/payment
//! safeguards), persistent `ConfigStore`, daily `SpendingGuard`, async streaming
//! `LlmClient`, fail-closed Symbolic World Model Lite (`WorldModel`, `SkillComposer`),
//! core computer-use `Orchestrator`, Manifest V3 `browser_bridge`, and the JSON-RPC 2.0
//! MCP stdio server.

pub mod browser_bridge;
pub mod config;
pub mod llm;
pub mod mcp;
pub mod orchestrator;
pub mod safety;
pub mod spending;
pub mod state;
pub mod swm;
pub mod updater;

pub use browser_bridge::{
    BridgeError, BridgeRequest, BridgeResponse, BrowserCommand, MAX_EXTENSION_TO_HOST_BYTES,
    MAX_HOST_TO_EXTENSION_BYTES, decode_frame, decode_frame_with_limit, encode_frame,
    encode_frame_with_limit, read_native_message, read_native_message_async, write_native_message,
    write_native_message_async,
};
pub use config::{ConfigError, ConfigStore};
pub use llm::{
    ImageAttachment, LlmClient, LlmError, LlmEventStream, LlmMessage, LlmProvider, LlmRequest,
    LlmRole, RawSseEvent, SseParser, StreamEvent, parse_anthropic_sse_event,
    parse_openai_sse_event,
};
pub use mcp::{MCP_PROTOCOL_VERSION, McpServer};
pub use orchestrator::{
    ActionPlanner, BoxFuture, ConfirmationHandler, ConfirmationResponse, Orchestrator,
    OrchestratorConfig, OrchestratorError, PlannerOutput, RunResult, StepExecutor, StepOutcome,
    StepOutput, StepRecord,
};
pub use safety::{
    ActionKind, ActionStep, SafetyDecision, SafetyGate, SafetyOutboundContext, SafetyRisk,
};
pub use spending::{
    ModelPricing, SpendingError, SpendingGuard, SpendingRecord, TokenUsage, UtcDay,
    pricing_for_model,
};
pub use state::{AppSettings, CuePose, ThemeMode};
pub use swm::{
    ComposerOutcome, DEFAULT_MIN_CONFIDENCE, Skill, SkillComposer, StatePredicate, WorldModel,
    WorldState, action_signature,
};
pub use updater::{
    AppVersion, DEFAULT_GITHUB_RELEASES_URL, GitHubAsset, GitHubRelease, PreRelease, ReleaseInfo,
    SHA256SUMS_ASSET_NAME, TargetOs, UpdateChecker, UpdateError, UpdateStatus, lookup_sha256sum,
    parse_sha256sums,
};
