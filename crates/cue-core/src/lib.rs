//! `cue-core`: Shared, platform-agnostic core for Aere Cue.
//!
//! Houses canonical application state (`CuePose`, `AppSettings`), the `SafetyGate`
//! policy engine (including "I like to live dangerously" and absolute checkout/payment
//! safeguards), persistent `ConfigStore`, daily `SpendingGuard`, async streaming
//! `LlmClient`, fail-closed Symbolic World Model Lite (`WorldModel`, `SkillComposer`),
//! core computer-use `Orchestrator`, Manifest V3 `browser_bridge`, and the JSON-RPC 2.0
//! MCP stdio server.

pub mod acp;
pub mod browser_bridge;
pub mod config;
pub mod cv_watch;
pub mod diagnostics;
pub mod llm;
pub mod mcp;
pub mod orchestrator;
pub mod safety;
pub mod spending;
pub mod state;
pub mod swm;
pub mod updater;

pub use acp::{
    ACP_PROTOCOL_VERSION, AcpAgentKind, AcpCapabilities, AcpClient, AcpDetectionStatus, AcpError,
    AcpLaunchSpec, AcpModelCatalog, AcpModelInfo, AcpPromptInput, AcpPromptOutput, AcpSession,
    AcpTransportKind, cached_agent_models, discover_agent, discover_agent_in_dirs,
    discover_agent_models, discover_all_agents, discover_models_for_spec, refresh_agent_models,
    resolve_launch_spec,
};
pub use browser_bridge::{
    BridgeError, BridgeRequest, BridgeResponse, BrowserCommand, MAX_EXTENSION_TO_HOST_BYTES,
    MAX_HOST_TO_EXTENSION_BYTES, decode_frame, decode_frame_with_limit, encode_frame,
    encode_frame_with_limit, read_native_message, read_native_message_async, write_native_message,
    write_native_message_async,
};
pub use config::{ConfigError, ConfigStore};
pub use cv_watch::{
    FrameDiffMetrics, GRID_HEIGHT, GRID_PIXELS, GRID_WIDTH, LumaFrame, SettleConfig, SettleState,
    SettleWatcher, TILE_COLS, TILE_COUNT, TILE_ROWS, TileStats, diff_frames,
};
pub use diagnostics::{
    MAX_LOG_FILE_BYTES, RotatingLogger, default_log_path, global_logger, log_error, log_event,
    log_info, log_warn, redact_secrets,
};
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
    AUTO_CHECK_INTERVAL_SECS, AUTO_CHECK_STARTUP_DELAY_SECS, AppVersion, CommandSpec,
    DEFAULT_GITHUB_RELEASES_URL, DownloadProgress, GitHubAsset, GitHubRelease, InstallContext,
    InstallOutcome, InstallOutcome as UpdateInstallOutcome, LINUX_EXECUTABLE_NAME,
    LinuxInstallPlan, MACOS_APP_BUNDLE_NAME, MACOS_BUNDLE_EXECUTABLE, MacOsInstallPlan, PreRelease,
    PreparedUpdate, ReleaseInfo, SHA256SUMS_ASSET_NAME, Sha256, TargetOs,
    UP_TO_DATE_AUTO_HIDE_SECS, UpdateCenter, UpdateChecker, UpdateError, UpdatePhase,
    UpdateSnapshot, UpdateStatus, VerifiedDownload, WINDOWS_EXECUTABLE_NAME, WindowsInstallPlan,
    current_install_context, dev_build_reason, extract_staged_update, friendly_update_error,
    install_and_relaunch, linux_extract_command, linux_helper_script, linux_install_plan,
    linux_relaunch_script, linux_swap_script, lookup_sha256sum, macos_attach_command,
    macos_codesign_verify_command, macos_destination_app, macos_detach_command,
    macos_ditto_command, macos_install_plan, macos_open_command, macos_swap_script,
    parse_sha256sums, posix_shell_quote, powershell_single_quote, prepare_macos_staging,
    run_command_spec, truncate_message, unix_now, update_staging_dir, windows_extract_command,
    windows_helper_command, windows_install_plan, windows_update_script,
};
