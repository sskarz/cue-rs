//! Core computer-use `Orchestrator` state machine and async execution loop.
//!
//! Platform crates (`cue-platform`) and UI crates (`cue-gpui`) plug in cleanly via
//! [`StepExecutor`], [`ConfirmationHandler`], and [`ActionPlanner`].
//!
//! Every action step is unconditionally evaluated through [`SafetyGate::evaluate`]
//! (honoring `"I like to live dangerously"` for routine risks while preserving absolute
//! checkout/payment safeguards and hard blocks), bounded by [`SpendingGuard`], and
//! optionally accelerated via the fail-closed SWM-Lite fast-path.

use std::borrow::Cow;
use std::collections::HashSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::diagnostics;
use crate::safety::{ActionKind, ActionStep, SafetyDecision, SafetyGate, SafetyRisk};
use crate::spending::{SpendingError, SpendingGuard, TokenUsage};
use crate::state::{AppSettings, CuePose};
pub use crate::state::{CompletionGateConfig, CompletionGateReason};
use crate::swm::{ComposerOutcome, SkillComposer, WorldModel, WorldState, action_signature};

/// Object-safe boxed future alias used by orchestrator traits.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Errors returned by [`Orchestrator::run_goal`].
#[derive(Debug, Error)]
pub enum OrchestratorError {
    #[error("spending guard blocked request: {0}")]
    SpendingCapExceeded(#[from] SpendingError),
    #[error("action hard-blocked by SafetyGate: {reason}")]
    HardBlocked { reason: String },
    #[error("user denied confirmation: {reason}")]
    UserDenied { reason: String },
    #[error("orchestrator reached maximum step limit ({0})")]
    MaxStepsExceeded(usize),
    #[error("step executor failed: {0}")]
    ExecutorError(String),
    #[error("planner failed: {0}")]
    PlannerError(String),
    #[error("no visible progress after {repeats} repeated identical action batches")]
    NoProgress { repeats: usize },
}

/// Output from executing a single desktop or browser [`ActionStep`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepOutput {
    pub summary: String,
    pub succeeded: bool,
}

impl StepOutput {
    pub fn ok(summary: impl Into<String>) -> Self {
        Self {
            summary: summary.into(),
            succeeded: true,
        }
    }

    pub fn failed(summary: impl Into<String>) -> Self {
        Self {
            summary: summary.into(),
            succeeded: false,
        }
    }
}

/// User decision returned by [`ConfirmationHandler::confirm`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfirmationResponse {
    Approved,
    Denied { reason: Option<String> },
}

/// Outcome recorded for a single step in the run history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum StepOutcome {
    Executed(StepOutput),
    Denied { reason: String },
    HardBlocked { reason: String },
}

/// Audit entry for each step evaluated during an orchestrator run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepRecord {
    pub step: ActionStep,
    pub outcome: StepOutcome,
}

/// Output produced by an [`ActionPlanner`] iteration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannerOutput {
    /// Goal is complete.
    Done {
        summary: String,
        usage: Option<(String, TokenUsage)>,
    },
    /// One or more next actions to execute.
    Steps {
        steps: Vec<ActionStep>,
        usage: Option<(String, TokenUsage)>,
    },
}

/// Optional structured working-memory context passed to an [`ActionPlanner`] each turn.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlannerContext<'a> {
    /// Deduplicated model-authored milestones (first milestone anchored + newest 15).
    pub milestones: &'a [String],
    /// Current multi-step guidance plan authored by the System 2 visual reflector, if any.
    pub active_plan: Option<&'a str>,
}

/// Extended planner result pairing [`PlannerOutput`] with an optional short working milestone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanDecision {
    pub output: PlannerOutput,
    pub note: Option<String>,
}

/// Reason why the System 2 semantic visual reflector was invoked during a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReflectorTrigger {
    /// System 1 returned `PlannerOutput::Done` after non-trivial work.
    System1Done,
    /// System 1 reached the periodic fast-burst turn cap without completing.
    BurstCap,
    /// System 1 hit consecutive failures or repeated stalled batches.
    FailureOrStall,
}

/// Structured verdict returned by the System 2 visual reflector ([`ActionReflector`]).
fn deserialize_opt_string_or_seq<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StringOrSeq {
        Single(String),
        List(Vec<String>),
    }
    let opt = Option::<StringOrSeq>::deserialize(deserializer)?;
    Ok(opt.and_then(|value| match value {
        StringOrSeq::Single(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        StringOrSeq::List(items) => {
            let joined = items
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("; ");
            if joined.is_empty() {
                None
            } else {
                Some(joined)
            }
        }
    }))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReflectorVerdict {
    pub task_completed: bool,
    pub should_continue: bool,
    #[serde(default, deserialize_with = "deserialize_opt_string_or_seq")]
    pub next_action_plan: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_string_or_seq")]
    pub summary: Option<String>,
}

/// System 2 semantic visual reflector invoked on System 1 completion, burst caps, or stalls.
pub trait ActionReflector: Send + Sync {
    fn reflect<'a>(
        &'a self,
        goal: &'a str,
        world: &'a WorldState,
        history: &'a [StepRecord],
        milestones: &'a [String],
        trigger_reason: ReflectorTrigger,
    ) -> BoxFuture<'a, Result<ReflectorVerdict, OrchestratorError>>;
}

/// Maximum number of deduplicated working milestones retained (first anchor + newest 15).
pub const MAX_COMPACTED_MILESTONES: usize = 16;
/// Number of System 1 turns without completion before invoking System 2 reflection.
pub const SYSTEM1_BURST_CAP_TURNS: usize = 10;
/// Maximum number of times System 2 may reject System 1 `done` in a single run.
pub const MAX_REFLECTOR_DONE_REJECTIONS: usize = 2;
/// Maximum turn count for a short single-shot terminal commit to bypass System 2 completely.
pub const FAST_COMMIT_MAX_TURNS: usize = 4;
/// Synthetic [`ActionStep::target`] used for System 2 reflector feedback injected into history.
pub const REFLECTOR_FEEDBACK_TARGET: &str = "__system2_reflector__";

/// Records a model-authored working milestone note into `milestones`, deduplicating
/// case-insensitively and preserving the first milestone as an anchor plus the newest 15.
pub fn record_milestone(milestones: &mut Vec<String>, raw_note: &str) {
    let cleaned: String = raw_note
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(200)
        .collect();
    if cleaned.is_empty() {
        return;
    }
    if milestones
        .iter()
        .any(|existing| existing.eq_ignore_ascii_case(&cleaned))
    {
        return;
    }
    milestones.push(cleaned);
    while milestones.len() > MAX_COMPACTED_MILESTONES {
        // Keep index 0 anchored as the first milestone and evict the oldest non-anchor.
        milestones.remove(1);
    }
}

/// Platform execution backend (implemented by `cue-platform` or mocks in tests).
pub trait StepExecutor: Send + Sync {
    /// Captures the current [`WorldState`] (frontmost app, window title, URL, visible controls).
    fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>>;

    /// Returns whether the most recent full observation visibly changed relative to the
    /// immediately preceding full observation (for example via pixel/luma frame diffing),
    /// if the executor tracks visual frames. `None` falls back to `world_observation_changed`.
    fn last_observation_visibly_changed(&self) -> Option<bool> {
        None
    }

    /// Whether this executor provides a fast [`Self::observe_light`] implementation that skips
    /// expensive screenshot capture and deep AX tree walks during settle-polling and intermediate
    /// multi-step batch actions.
    fn uses_light_observe(&self) -> bool {
        false
    }

    /// Lightweight observation (frontmost app, window title, page URL) used while polling for
    /// desktop transitions and between intermediate steps of a pre-planned batch.
    fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
        self.observe()
    }

    /// Executes a single already-approved [`ActionStep`].
    fn execute_step(
        &self,
        step: &ActionStep,
    ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>>;
}

/// Interactive confirmation UI handler (implemented by `cue-gpui` Confirm Card or mocks in tests).
pub trait ConfirmationHandler: Send + Sync {
    fn confirm(&self, step: &ActionStep, risk: &SafetyRisk) -> BoxFuture<'_, ConfirmationResponse>;
}

/// Planning backend (LLM-backed in production, deterministic mock in unit tests).
pub trait ActionPlanner: Send + Sync {
    fn next_plan<'a>(
        &'a self,
        goal: &'a str,
        state: &'a WorldState,
        history: &'a [StepRecord],
    ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>>;

    /// Context-aware planning hook receiving persisted working milestones and any active
    /// System 2 plan, returning a [`PlanDecision`] with an optional model-authored `note`.
    fn next_plan_with_context<'a>(
        &'a self,
        goal: &'a str,
        state: &'a WorldState,
        history: &'a [StepRecord],
        _context: PlannerContext<'a>,
    ) -> BoxFuture<'a, Result<PlanDecision, OrchestratorError>> {
        Box::pin(async move {
            let output = self.next_plan(goal, state, history).await?;
            Ok(PlanDecision { output, note: None })
        })
    }
}

/// Rolling window length (in planning turns) for zero-stall background pre-compaction.
pub const COMPACTION_WINDOW_TURNS: usize = 10;
/// Turn within the rolling window at which background compaction + standby prewarm starts.
pub const COMPACTION_TRIGGER_TURN: usize = 7;
/// Synthetic [`ActionStep::target`] used for the pre-compacted digest record passed to planners.
pub const CONTEXT_DIGEST_TARGET: &str = "__context_digest__";

/// Configuration for zero-stall background pre-compaction on long multi-turn runs.
///
/// Short runs (turns `1..trigger_turn`, default `1..=6`) pay zero overhead and spawn
/// no background tasks. At `trigger_turn` (default 7 of 10), compaction of turns `1..7`
/// and optional standby session pre-warming run off the critical path while turns `8..10`
/// continue uninterrupted; at `window_turns` (default 10), the pre-compacted digest +
/// verbatim delta (`8..10`) swaps in non-blockingly in <1 ms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionConfig {
    pub enabled: bool,
    pub window_turns: usize,
    pub trigger_turn: usize,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            window_turns: COMPACTION_WINDOW_TURNS,
            trigger_turn: COMPACTION_TRIGGER_TURN,
        }
    }
}

/// Telemetry recorded by [`Orchestrator`] for background pre-compaction during a run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactionMetrics {
    /// Number of background compaction tasks spawned (always `0` for 1–6 turn runs).
    pub background_spawns: usize,
    /// Number of non-blocking standby session pre-warms spawned.
    pub standby_prewarms: usize,
    /// Number of zero-stall digest swaps performed at window boundaries.
    pub compaction_swaps: usize,
    /// Latency (in microseconds) of the most recent digest swap.
    pub last_swap_latency_us: Option<u128>,
}

/// Async summarizer that compacts earlier turns into a concise state digest off the critical path.
pub trait HistoryCompactor: Send + Sync {
    fn compact(
        &self,
        goal: String,
        prior_summary: Option<String>,
        records: Vec<StepRecord>,
    ) -> BoxFuture<'static, Result<String, String>>;
}

/// Zero-cost deterministic structured compactor used by default when no custom LLM
/// compactor is configured. Preserves prior digest facts plus every compacted step's
/// action, target, value, and outcome in a dense single-block state digest.
#[derive(Debug, Default, Clone, Copy)]
pub struct StructuredDigestCompactor;

impl HistoryCompactor for StructuredDigestCompactor {
    fn compact(
        &self,
        goal: String,
        prior_summary: Option<String>,
        records: Vec<StepRecord>,
    ) -> BoxFuture<'static, Result<String, String>> {
        Box::pin(async move {
            let mut lines = Vec::new();
            if let Some(prev) = prior_summary
                && !prev.trim().is_empty()
            {
                lines.push(prev.trim().to_string());
            } else {
                lines.push(format!("[Compacted state digest for goal: {goal}]"));
            }
            for (idx, rec) in records.iter().enumerate() {
                let label_part = rec
                    .step
                    .label
                    .as_deref()
                    .filter(|v| !v.is_empty())
                    .map(|v| format!(" [{v}]"))
                    .unwrap_or_default();
                let status = match &rec.outcome {
                    StepOutcome::Executed(out) if out.succeeded => {
                        format!("ok({})", out.summary)
                    }
                    StepOutcome::Executed(out) => format!("failed({})", out.summary),
                    StepOutcome::Denied { reason } => format!("denied({reason})"),
                    StepOutcome::HardBlocked { reason } => format!("blocked({reason})"),
                };
                lines.push(format!(
                    "- step {}: {:?}({}{}) -> {}",
                    idx + 1,
                    rec.step.kind,
                    rec.step.target,
                    label_part,
                    status
                ));
            }
            Ok(lines.join("\n"))
        })
    }
}

/// Non-blocking callback used at turn 7 of 10 to pre-warm a standby ACP session in parallel.
pub type StandbyPrewarmer = Arc<dyn Fn() -> BoxFuture<'static, ()> + Send + Sync>;

struct PendingCompaction {
    compacted_up_to_idx: usize,
    handle: tokio::task::JoinHandle<Result<String, String>>,
}

struct RollingCompactionState {
    config: CompactionConfig,
    compactor: Arc<dyn HistoryCompactor>,
    standby_prewarmer: Option<StandbyPrewarmer>,
    window_turn: usize,
    window_start_idx: usize,
    active_summary: Option<String>,
    pending: Option<PendingCompaction>,
    standby_handle: Option<tokio::task::JoinHandle<()>>,
    metrics: CompactionMetrics,
}

impl RollingCompactionState {
    fn new(
        config: CompactionConfig,
        compactor: Arc<dyn HistoryCompactor>,
        standby_prewarmer: Option<StandbyPrewarmer>,
    ) -> Self {
        Self {
            config,
            compactor,
            standby_prewarmer,
            window_turn: 0,
            window_start_idx: 0,
            active_summary: None,
            pending: None,
            standby_handle: None,
            metrics: CompactionMetrics::default(),
        }
    }

    fn is_active(&self) -> bool {
        self.config.enabled
            && self.config.window_turns >= 2
            && self.config.trigger_turn >= 1
            && self.config.trigger_turn < self.config.window_turns
    }

    /// Called at the start of each LLM planning turn. At turn `window_turns` (default 10),
    /// performs a non-blocking 0 ms swap if the background compaction started at turn 7
    /// has finished; never blocks if compaction is still in flight.
    async fn before_plan_turn(&mut self) {
        if !self.is_active() {
            return;
        }
        self.window_turn += 1;

        if self.window_turn >= self.config.window_turns
            && self
                .pending
                .as_ref()
                .is_some_and(|p| p.handle.is_finished())
        {
            let swap_started = Instant::now();
            if let Some(pending) = self.pending.take() {
                match pending.handle.await {
                    Ok(Ok(digest)) => {
                        self.active_summary = Some(digest);
                        self.window_start_idx = pending.compacted_up_to_idx;
                        let delta_turns = self
                            .config
                            .window_turns
                            .saturating_sub(self.config.trigger_turn);
                        self.window_turn = delta_turns;
                        self.metrics.compaction_swaps += 1;
                        self.metrics.last_swap_latency_us =
                            Some(swap_started.elapsed().as_micros());
                        debug!(
                            swaps = self.metrics.compaction_swaps,
                            swap_us = self.metrics.last_swap_latency_us.unwrap_or(0),
                            window_start_idx = self.window_start_idx,
                            "Swapped in pre-compacted history digest with zero stall"
                        );
                    }
                    Ok(Err(err)) => {
                        warn!(error = %err, "Background pre-compaction failed; keeping verbatim history");
                    }
                    Err(err) => {
                        warn!(error = %err, "Background pre-compaction task panicked/cancelled");
                    }
                }
            }
        }
    }

    /// Builds the history slice passed to [`ActionPlanner::next_plan`].
    ///
    /// On short runs (no compacted digest yet), borrows `history` directly with zero allocation.
    /// After a swap, returns `[synthetic digest StepRecord] + history[window_start_idx..]`.
    fn planner_history<'a>(&self, history: &'a [StepRecord]) -> Cow<'a, [StepRecord]> {
        let Some(summary) = &self.active_summary else {
            return Cow::Borrowed(history);
        };
        let delta_start = self.window_start_idx.min(history.len());
        let delta = &history[delta_start..];
        let mut compacted = Vec::with_capacity(1 + delta.len());
        compacted.push(StepRecord {
            step: ActionStep::new(ActionKind::MenuAction, CONTEXT_DIGEST_TARGET)
                .with_label(summary.clone()),
            outcome: StepOutcome::Executed(StepOutput::ok(summary.clone())),
        });
        compacted.extend_from_slice(delta);
        Cow::Owned(compacted)
    }

    /// Called after executing a turn's steps. At `trigger_turn` (default turn 7 of 10),
    /// spawns non-blocking background compaction of turns `1..7` and optional standby
    /// session pre-warming while turns `8..10` execute uninterrupted.
    fn after_turn_executed(&mut self, goal: &str, history: &[StepRecord]) {
        if !self.is_active() {
            return;
        }
        if self.window_turn == self.config.trigger_turn
            && self.pending.is_none()
            && history.len() > self.window_start_idx
        {
            let records = history[self.window_start_idx..].to_vec();
            let compacted_up_to_idx = history.len();
            let prior = self.active_summary.clone();
            let compactor = Arc::clone(&self.compactor);
            let goal_owned = goal.to_string();

            let handle =
                tokio::spawn(async move { compactor.compact(goal_owned, prior, records).await });
            self.pending = Some(PendingCompaction {
                compacted_up_to_idx,
                handle,
            });
            self.metrics.background_spawns += 1;

            if let Some(prewarmer) = &self.standby_prewarmer {
                let prewarmer = Arc::clone(prewarmer);
                self.standby_handle = Some(tokio::spawn(async move {
                    (prewarmer)().await;
                }));
                self.metrics.standby_prewarms += 1;
            }
            debug!(
                window_turn = self.window_turn,
                compacted_up_to_idx,
                "Spawned non-blocking background pre-compaction and standby prewarm"
            );
        }
    }

    fn abort_pending(&mut self) {
        if let Some(pending) = self.pending.take() {
            pending.handle.abort();
        }
        if let Some(handle) = self.standby_handle.take() {
            handle.abort();
        }
    }
}

impl Drop for RollingCompactionState {
    fn drop(&mut self) {
        self.abort_pending();
    }
}

/// Default base step/turn budget before progress-gated auto-extension.
pub const DEFAULT_BASE_TURN_BUDGET: usize = 30;
/// Default increment granted when the agent hits the current budget while making progress.
pub const DEFAULT_BUDGET_EXTENSION_STEP: usize = 15;
/// Hard upper cap for progress-gated dynamic turn budget extensions.
pub const DEFAULT_BUDGET_HARD_CAP: usize = 300;
/// Maximum step-equivalents charged to the dynamic turn budget for a single multi-action batch.
const MAX_DYNAMIC_BATCH_STEP_EQUIVALENTS: usize = 2;

/// Tunable limits for [`Orchestrator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrchestratorConfig {
    pub max_steps: usize,
    pub estimated_step_cost_usd: f64,
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_BASE_TURN_BUDGET,
            estimated_step_cost_usd: 0.01,
        }
    }
}

/// Progress-gated dynamic turn budget policy for [`Orchestrator`].
///
/// When enabled and the agent hits its current budget while making genuine observable
/// progress (real screen/AX/URL delta and `< 2` consecutive failures and `< 2` stalled
/// batches), the budget auto-extends by `extension_step` (default `+15`) up to `hard_cap`
/// (default `300`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicBudgetConfig {
    pub enabled: bool,
    pub extension_step: usize,
    pub hard_cap: usize,
}

impl Default for DynamicBudgetConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            extension_step: DEFAULT_BUDGET_EXTENSION_STEP,
            hard_cap: DEFAULT_BUDGET_HARD_CAP,
        }
    }
}

impl DynamicBudgetConfig {
    /// Enables progress-gated auto-extension (`+15` up to `300` hard cap).
    pub const fn enabled() -> Self {
        Self {
            enabled: true,
            extension_step: DEFAULT_BUDGET_EXTENSION_STEP,
            hard_cap: DEFAULT_BUDGET_HARD_CAP,
        }
    }

    /// Disables auto-extension (honors fixed `OrchestratorConfig::max_steps`).
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            extension_step: 0,
            hard_cap: 0,
        }
    }
}

/// Synthetic [`ActionStep::target`] used for post-action completion verification notices.
pub const COMPLETION_GATE_TARGET: &str = "__completion_gate__";

/// Brief settle wait before re-observing to check for live motion, animation, or timer activity.
const MOTION_CHECK_SETTLE: Duration = Duration::from_millis(650);

/// Maximum number of times the motion-aware completion gate can reject `done` in a single run.
const MAX_MOTION_CHECK_REJECTIONS: usize = 3;

/// Follow-up observation action requested by [`CompletionGate`] before the verification turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisualCheckAction {
    /// Capture a fresh observation immediately (for example after an entry/start action).
    ObserveNow,
}

/// Returns `true` when `step` is a pure observation/wait/filmstrip step
/// (`screen_history`, `wait_for`, `wait_gone`, or `wait`) rather than a user-facing UI action.
pub fn is_observation_only_step(step: &ActionStep) -> bool {
    if step.kind != ActionKind::KeyCombo {
        return false;
    }
    let target = step.target.trim();
    target.starts_with("__cue_screen_history__:")
        || target.starts_with("__cue_wait_for__:")
        || target.starts_with("__cue_wait_gone__:")
        || target.starts_with("__cue_wait_seconds__:")
}

/// Returns `true` when `step` is an encoded timed `wait` step (`__cue_wait_seconds__:...`).
fn is_wait_seconds_step(step: &ActionStep) -> bool {
    step.kind == ActionKind::KeyCombo && step.target.trim().starts_with("__cue_wait_seconds__:")
}

/// Returns `true` when `step` is an encoded pointer drag or stroke action
/// (`__cue_drag__:...` or `__cue_stroke__:...`).
fn is_drag_step(step: &ActionStep) -> bool {
    if step.kind != ActionKind::Click {
        return false;
    }
    let target = step.target.trim();
    target.starts_with("__cue_drag__:") || target.starts_with("__cue_stroke__:")
}

/// Post-action verification gate evaluated before accepting [`PlannerOutput::Done`].
///
/// Tracks which [`CompletionGateReason`]s have already fired so single-shot checks trigger
/// at most once per run, and bounds motion-aware rejections to [`MAX_MOTION_CHECK_REJECTIONS`]
/// so the gate can never loop infinitely.
#[derive(Debug, Clone)]
pub struct CompletionGate {
    config: CompletionGateConfig,
    triggered: HashSet<CompletionGateReason>,
    observation_only_triggered: bool,
    zero_step_done_triggered: bool,
    entry_exit_check_triggered: bool,
    motion_check_rejections: usize,
}

impl CompletionGate {
    pub fn new(config: CompletionGateConfig) -> Self {
        Self {
            config,
            triggered: HashSet::new(),
            observation_only_triggered: false,
            zero_step_done_triggered: false,
            entry_exit_check_triggered: false,
            motion_check_rejections: 0,
        }
    }

    /// Rejects a premature 0-step `PlannerOutput::Done` once when the user goal is an
    /// imperative action/mutation request rather than a pure read-only question.
    pub fn evaluate_zero_step_done(
        &mut self,
        goal: &str,
        executed_steps: usize,
    ) -> Option<(CompletionGateReason, String)> {
        if !self.config.enabled || !self.config.check_no_observable_change {
            return None;
        }
        if executed_steps > 0 || self.zero_step_done_triggered || is_read_only_goal(goal) {
            return None;
        }
        self.zero_step_done_triggered = true;
        Some((
            CompletionGateReason::NoObservableChange,
            "No actions have been executed yet; perform the requested task before returning done."
                .to_string(),
        ))
    }

    /// Evaluates whether the final action's pre/post state warrants one verification turn
    /// before accepting `PlannerOutput::Done`.
    pub fn evaluate(
        &mut self,
        pre_state: &WorldState,
        post_state: &WorldState,
        last_step: &ActionStep,
        last_step_succeeded: bool,
    ) -> Option<(CompletionGateReason, String)> {
        self.evaluate_with_turn_context(
            pre_state,
            post_state,
            last_step,
            last_step_succeeded,
            is_observation_only_step(last_step),
        )
    }

    /// Evaluates whether the preceding turn warrants one verification turn before accepting
    /// `PlannerOutput::Done`, including catching premature completion right after a pure
    /// observation/wait/filmstrip turn (`screen_history`, `wait_for`, `wait_gone`) where zero
    /// user-requested actions were taken since the last state change.
    pub fn evaluate_with_turn_context(
        &mut self,
        pre_state: &WorldState,
        post_state: &WorldState,
        last_step: &ActionStep,
        last_step_succeeded: bool,
        preceding_turn_was_observation_only: bool,
    ) -> Option<(CompletionGateReason, String)> {
        self.evaluate_with_run_context(
            pre_state,
            post_state,
            last_step,
            last_step_succeeded,
            preceding_turn_was_observation_only,
            &[],
        )
    }

    /// Evaluates whether the preceding turn and accumulated run trace warrant one verification
    /// turn before accepting `PlannerOutput::Done`.
    pub fn evaluate_with_run_context(
        &mut self,
        pre_state: &WorldState,
        post_state: &WorldState,
        last_step: &ActionStep,
        last_step_succeeded: bool,
        preceding_turn_was_observation_only: bool,
        executed_trace: &[(ActionStep, WorldState)],
    ) -> Option<(CompletionGateReason, String)> {
        self.evaluate_for_done(
            "",
            pre_state,
            post_state,
            last_step,
            last_step_succeeded,
            preceding_turn_was_observation_only,
            executed_trace,
        )
        .map(|(reason, _, prompt)| (reason, prompt))
    }

    /// Evaluates all post-action completion checks for `PlannerOutput::Done`, including
    /// single-shot visual completion checks after entry-only actions or unverified drags.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_for_done(
        &mut self,
        goal: &str,
        pre_state: &WorldState,
        post_state: &WorldState,
        last_step: &ActionStep,
        last_step_succeeded: bool,
        preceding_turn_was_observation_only: bool,
        executed_trace: &[(ActionStep, WorldState)],
    ) -> Option<(CompletionGateReason, Option<VisualCheckAction>, String)> {
        if !self.config.enabled {
            return None;
        }

        if self.config.check_unpressed_confirmation
            && !has_committed_since_last_form_edit(executed_trace)
        {
            if let Some(unpressed) = detect_new_confirmation_surface(pre_state, post_state)
                && self
                    .triggered
                    .insert(CompletionGateReason::UnpressedConfirmationDialog)
            {
                return Some((
                    CompletionGateReason::UnpressedConfirmationDialog,
                    None,
                    format!(
                        "Verification check before completing: a new confirmation/commit control or dialog appeared after the last step ({unpressed}) and has not been pressed. Inspect the current screen and press it if needed to finish the goal, or return done again if the goal is already complete."
                    ),
                ));
            }
            if let Some(unclicked) = detect_unclicked_commit_button(post_state, executed_trace)
                && self
                    .triggered
                    .insert(CompletionGateReason::UnpressedConfirmationDialog)
            {
                return Some((
                    CompletionGateReason::UnpressedConfirmationDialog,
                    None,
                    format!(
                        "Verification check before completing: form or pointer edits were executed and a visible enabled commit button ({unclicked}) is still on screen and has not been clicked. Verify whether that button needs to be clicked to finish the goal, or return done again if the goal is already complete."
                    ),
                ));
            }
        }

        if self.config.check_last_step_failed
            && !last_step_succeeded
            && self.triggered.insert(CompletionGateReason::LastStepFailed)
        {
            return Some((
                CompletionGateReason::LastStepFailed,
                None,
                format!(
                    "Verification check before completing: the last attempted step ({:?} on '{}') failed. Verify the current screen state and either retry/correct the action or return done again if the goal is genuinely complete.",
                    last_step.kind, last_step.target
                ),
            ));
        }

        if preceding_turn_was_observation_only
            && !self.observation_only_triggered
            && !(self.motion_check_rejections > 0 && is_wait_seconds_step(last_step))
        {
            self.observation_only_triggered = true;
            return Some((
                CompletionGateReason::NoObservableChange,
                None,
                format!(
                    "Verification check before completing: the immediately preceding turn only observed or waited ('{}') and took zero user-requested actions since the last state change. Inspect the current screen carefully: if any rounds, fields, timers, or remaining parts of the goal still require action, take the next action now; otherwise return done again.",
                    last_step.label.as_deref().unwrap_or(&last_step.target)
                ),
            ));
        }

        if self.config.check_no_observable_change
            && last_step_succeeded
            && !executed_trace.is_empty()
            && !is_read_only_goal(goal)
            && !ended_with_terminal_commit(executed_trace)
            && !self.entry_exit_check_triggered
            && only_entry_or_navigation_actions(executed_trace)
        {
            self.entry_exit_check_triggered = true;
            return Some((
                CompletionGateReason::NoObservableChange,
                Some(VisualCheckAction::ObserveNow),
                "You only triggered a Start/entry action; inspect the current screenshot carefully and complete the actual task before returning done."
                    .to_string(),
            ));
        }

        if self.config.check_no_observable_change
            && !world_observation_changed(pre_state, post_state)
            && self
                .triggered
                .insert(CompletionGateReason::NoObservableChange)
        {
            return Some((
                CompletionGateReason::NoObservableChange,
                None,
                format!(
                    "Verification check before completing: the last attempted step ({:?} on '{}') produced no observable screen, AX, or URL change. Confirm whether the action actually took effect and take a corrective step if needed, or return done again if the goal is already complete.",
                    last_step.kind, last_step.target
                ),
            ));
        }

        None
    }

    /// Returns `true` when the orchestrator should settle briefly and re-observe to verify
    /// that live animation, motion, or a countdown timer is not still running before accepting
    /// `PlannerOutput::Done`.
    ///
    /// Only runs when the run actually performed a drag, canvas, or timed `wait` interaction
    /// (or has a visible disabled commit button) and has not already clicked a terminal commit
    /// button, so simple button/checkbox/dialog click sequences exit immediately.
    fn should_run_motion_check(
        &self,
        goal: &str,
        state: &WorldState,
        executed_trace: &[(ActionStep, WorldState)],
    ) -> bool {
        if !self.config.enabled
            || !self.config.check_no_observable_change
            || self.motion_check_rejections >= MAX_MOTION_CHECK_REJECTIONS
            || executed_trace.is_empty()
            || is_read_only_goal(goal)
            || ended_with_terminal_commit(executed_trace)
        {
            return false;
        }
        let has_drag = executed_trace.iter().any(|(step, _)| is_drag_step(step));
        let has_canvas = state
            .visible_controls
            .iter()
            .any(|c| c.to_ascii_lowercase().contains("[canvas]"));
        let has_disabled_commit = state.visible_controls.iter().any(|c| {
            let lower = c.to_ascii_lowercase();
            contains_ascii_word(&lower, "disabled")
                && FORM_COMMIT_BUTTON_LABELS
                    .iter()
                    .any(|kw| contains_ascii_word(&lower, kw))
        });
        let has_timed_wait = executed_trace
            .iter()
            .any(|(step, _)| is_wait_seconds_step(step));
        has_drag || has_canvas || has_disabled_commit || has_timed_wait
    }

    /// Records an active-motion rejection and returns the planner guidance prompt.
    fn record_motion_rejection(&mut self) -> String {
        self.motion_check_rejections += 1;
        "Screen is still actively changing (live animation, motion, or timer in progress). Do not finish yet: use wait or take the next action until the task visibly reaches its final state."
            .to_string()
    }
}

/// Commit/confirmation button keywords checked by [`CompletionGate`] when comparing pre-action
/// and post-action `WorldState`.
const COMMIT_CONFIRM_BUTTON_LABELS: &[&str] =
    &["confirm", "save", "send", "submit", "ok", "delete"];

/// Explicit commit button keywords checked when pointer/text edits were performed and a
/// visible enabled commit button remained unclicked in the post-action AX tree.
const FORM_COMMIT_BUTTON_LABELS: &[&str] = &["submit", "save", "confirm", "send"];

/// Commit/confirmation button keywords that count as an explicit user commit in executed history.
const COMMIT_ACTION_KEYWORDS: &[&str] = &["submit", "confirm", "send", "save", "ok"];

/// Terminal commit control labels that immediately bypass post-action visual completion checks.
const TERMINAL_COMMIT_KEYWORDS: &[&str] = &[
    "submit", "send", "save", "ok", "confirm", "done", "close", "apply", "login", "finish",
];

/// Entry/navigation control verbs that open or enter a workspace without completing task work.
const ENTRY_VERB_KEYWORDS: &[&str] = &[
    "start", "begin", "play", "launch", "continue", "next", "enter",
];

/// Returns `true` when `goal` is a pure read-only question or inspection request that can
/// legitimately complete with 0 executed actions.
fn is_read_only_goal(goal: &str) -> bool {
    let trimmed = goal.trim();
    if trimmed.is_empty() || trimmed.ends_with('?') {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    const READ_ONLY_PREFIXES: &[&str] = &[
        "what ",
        "what's ",
        "who ",
        "who's ",
        "where ",
        "where's ",
        "when ",
        "why ",
        "how ",
        "is ",
        "are ",
        "does ",
        "check ",
        "read ",
        "tell me ",
        "describe ",
        "list ",
        "find out ",
        "summarize ",
    ];
    READ_ONLY_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

fn contains_ascii_word(haystack_lower: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return false;
    }
    let mut offset = 0usize;
    while let Some(pos) = haystack_lower[offset..].find(needle_lower) {
        let start = offset + pos;
        let end = start + needle_lower.len();
        let start_ok = haystack_lower[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_ascii_alphanumeric());
        let end_ok = haystack_lower[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_ascii_alphanumeric());
        if start_ok && end_ok {
            return true;
        }
        offset = start + needle_lower.len();
    }
    false
}

/// Parses a trailing `(x,y)` coordinate pair from a formatted AX control entry such as
/// `[btn] "Submit" (500,720)` or `[c1 btn "Submit" (500,720)]`.
fn parse_trailing_control_xy(control: &str) -> Option<(f32, f32)> {
    let trimmed = control.trim_end().trim_end_matches(']').trim_end();
    let without_close = trimmed.strip_suffix(')')?;
    let open = without_close.rfind('(')?;
    parse_xy_pair(&without_close[open + 1..])
}

/// Extracts the leading compact role tag (e.g. `btn`, `input`, `slider`) from either
/// `[btn] "Submit" (500,720)` or snapshot-scoped `[c1 btn "Submit" (500,720)]`.
fn extract_control_role_tag(lower_control: &str) -> Option<&str> {
    let rest = lower_control.trim_start().strip_prefix('[')?;
    let end = rest.find(']')?;
    let inside = rest[..end].trim();
    let mut parts = inside.split_whitespace();
    let first = parts.next()?;
    if let Some(digits) = first.strip_prefix('c')
        && !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
    {
        return parts.next();
    }
    Some(first)
}

/// Parses a plain `"x,y"` coordinate target.
fn parse_xy_pair(raw: &str) -> Option<(f32, f32)> {
    let (xs, ys) = raw.trim().split_once(',')?;
    let x = xs.trim().parse::<f32>().ok()?;
    let y = ys.trim().parse::<f32>().ok()?;
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

fn control_is_enabled_commit_button(control: &str) -> bool {
    let lower = control.to_ascii_lowercase();
    if contains_ascii_word(&lower, "disabled") {
        return false;
    }
    // When compact AX role tags (`[btn]`, `[c1 btn ...]`, `[text]`, `[input]`, ...) are present,
    // only match clickable button-like controls so static instructions or text fields never
    // false-trigger.
    if let Some(tag) = extract_control_role_tag(&lower)
        && !matches!(tag, "btn" | "button" | "item" | "menu" | "link" | "el")
    {
        return false;
    }
    FORM_COMMIT_BUTTON_LABELS
        .iter()
        .any(|kw| contains_ascii_word(&lower, kw))
}

fn is_input_or_checkbox_click(step: &ActionStep, state_before: &WorldState) -> bool {
    if step.kind != ActionKind::Click {
        return false;
    }
    let raw_target = strip_pointer_action_prefix(&step.target);
    let target_lower = raw_target.to_ascii_lowercase();
    let label_lower = step.label.as_deref().unwrap_or("").to_ascii_lowercase();
    const INPUT_KEYWORDS: &[&str] = &[
        "input",
        "checkbox",
        "check box",
        "radio",
        "slider",
        "textbox",
        "text field",
        "textfield",
        "textarea",
        "field",
        "switch",
        "toggle",
        "combobox",
        "select",
    ];
    const INPUT_ROLE_TAGS: &[&str] = &[
        "input", "check", "radio", "slider", "combo", "switch", "search", "select",
    ];
    if INPUT_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(&target_lower, kw) || contains_ascii_word(&label_lower, kw))
    {
        return true;
    }
    if let Some(control_id) = parse_snapshot_control_id(raw_target) {
        return find_visible_control_by_id(&state_before.visible_controls, control_id).is_some_and(
            |control| {
                let lower = control.to_ascii_lowercase();
                let is_input_tag = extract_control_role_tag(&lower)
                    .is_some_and(|tag| INPUT_ROLE_TAGS.contains(&tag));
                is_input_tag
                    || INPUT_KEYWORDS
                        .iter()
                        .any(|kw| contains_ascii_word(&lower, kw))
            },
        );
    }
    if let Some((cx, cy)) = parse_xy_pair(raw_target) {
        return state_before.visible_controls.iter().any(|control| {
            let lower = control.to_ascii_lowercase();
            let is_input_tag =
                extract_control_role_tag(&lower).is_some_and(|tag| INPUT_ROLE_TAGS.contains(&tag));
            is_input_tag
                && parse_trailing_control_xy(control)
                    .is_some_and(|(x, y)| (cx - x).abs() <= 40.0 && (cy - y).abs() <= 40.0)
        });
    }
    false
}

fn is_form_input_edit(step: &ActionStep, state_before: &WorldState) -> bool {
    step.kind == ActionKind::TypeText
        || is_drag_step(step)
        || is_input_or_checkbox_click(step, state_before)
}

/// Strips optional compact AX role prefix (`[btn]` or `[c1 btn ...`) and trailing `(x,y)`
/// coordinates from a control description so short control labels can be matched cleanly.
fn extract_control_label(control: &str) -> &str {
    let mut s = control.trim();
    if let Some(after_c) = s.strip_prefix("[c")
        && let Some(sp1) = after_c.find(' ')
        && !after_c[..sp1].is_empty()
        && after_c[..sp1].bytes().all(|b| b.is_ascii_digit())
    {
        let after_id = after_c[sp1 + 1..].trim_start();
        if let Some(sp2) = after_id.find(' ') {
            s = after_id[sp2 + 1..].trim().trim_end_matches(']').trim();
        }
    } else if let Some(rest) = s.strip_prefix('[')
        && let Some(end) = rest.find(']')
    {
        s = rest[end + 1..].trim();
    }
    if parse_trailing_control_xy(s).is_some()
        && let Some(open) = s.rfind('(')
    {
        s = s[..open].trim();
    }
    s.trim_matches(|c| matches!(c, '"' | '\'' | ' '))
}

/// Returns `true` when `raw` is a case-insensitive exact entry verb or short entry phrase
/// (such as `"Start"`, `"Begin"`, `"Play"`, `"Launch"`, `"Continue"`, `"Next"`, or `"Enter"`).
fn is_entry_verb_phrase(raw: &str) -> bool {
    let cleaned = extract_control_label(raw)
        .trim_matches(|c: char| !c.is_ascii_alphanumeric())
        .to_ascii_lowercase();
    if cleaned.is_empty() {
        return false;
    }
    if TERMINAL_COMMIT_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(&cleaned, kw))
        || contains_ascii_word(&cleaned, "log in")
    {
        return false;
    }
    let word_count = cleaned.split_whitespace().count();
    if word_count == 0 || word_count > 4 {
        return false;
    }
    ENTRY_VERB_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(&cleaned, kw))
}

/// Strips internal encoded pointer action prefixes (`__cue_double_click__:`,
/// `__cue_right_click__:`, `__cue_hover__:`) to expose the underlying target.
fn strip_pointer_action_prefix(target: &str) -> &str {
    let trimmed = target.trim();
    for prefix in [
        "__cue_double_click__:",
        "__cue_right_click__:",
        "__cue_hover__:",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return rest.trim();
        }
    }
    trimmed
}

/// Parses an opaque snapshot-scoped AX control ID (`c1`, `c2`, ...).
fn parse_snapshot_control_id(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    let digits = trimmed
        .strip_prefix('c')
        .or_else(|| trimmed.strip_prefix('C'))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<usize>().ok().filter(|&n| n >= 1)?;
    Some(trimmed)
}

/// Looks up a formatted control line in `visible_controls` matching snapshot ID `cN`
/// (for example `[c4 btn "Submit" (500,720)]`).
fn find_visible_control_by_id<'a>(
    visible_controls: &'a [String],
    control_id: &str,
) -> Option<&'a str> {
    visible_controls.iter().find_map(|control| {
        let rest = control.trim().strip_prefix('[')?;
        let (id, _) = rest.split_once(' ')?;
        id.eq_ignore_ascii_case(control_id)
            .then_some(control.as_str())
    })
}

/// Resolves any opaque snapshot control ID (`c1..cN`, including inside encoded pointer prefixes)
/// against `state.visible_controls` before `SafetyGate` evaluation.
///
/// When found, returns a safety-checked clone of `step` whose `label` combines the trusted
/// control title/sensitive-role and any non-ID model-supplied label so `SafetyGate` always
/// evaluates the true target. When missing or stale, returns an `Err` so execution fails closed.
fn resolve_snapshot_control_for_safety(
    step: &ActionStep,
    state: &WorldState,
) -> Result<ActionStep, String> {
    let control_id = match step.kind {
        ActionKind::Click | ActionKind::MenuAction | ActionKind::DialogResponse => {
            parse_snapshot_control_id(strip_pointer_action_prefix(&step.target))
        }
        ActionKind::TypeText => step
            .label
            .as_deref()
            .and_then(|label| parse_snapshot_control_id(strip_pointer_action_prefix(label))),
        _ => None,
    };

    let Some(control_id) = control_id else {
        return Ok(step.clone());
    };

    let Some(control) = find_visible_control_by_id(&state.visible_controls, control_id) else {
        return Err(format!(
            "Snapshot control '{}' was not found in the current visible controls (stale or missing ID). Re-observe the screen and select a valid visible control.",
            control_id
        ));
    };

    let trusted_title = extract_control_label(control).trim();
    let lower_control = control.to_ascii_lowercase();
    let sensitive_role = extract_control_role_tag(&lower_control).and_then(|role| {
        if role == "secure" {
            Some("secure text field")
        } else if SafetyGate::is_sensitive_field_label(role) {
            Some(role)
        } else {
            None
        }
    });

    let mut label_parts: Vec<&str> = Vec::new();
    if !trusted_title.is_empty() {
        label_parts.push(trusted_title);
    }
    if let Some(role) = sensitive_role
        && !label_parts.iter().any(|p| p.eq_ignore_ascii_case(role))
    {
        label_parts.push(role);
    }
    if let Some(model_label) = step.label.as_deref().map(str::trim)
        && !model_label.is_empty()
        && parse_snapshot_control_id(strip_pointer_action_prefix(model_label)).is_none()
        && !label_parts
            .iter()
            .any(|p| p.eq_ignore_ascii_case(model_label))
    {
        label_parts.push(model_label);
    }

    let mut checked = step.clone();
    checked.label = if label_parts.is_empty() {
        None
    } else {
        Some(label_parts.join(" | "))
    };
    Ok(checked)
}

/// Returns `true` when `step` is an entry or navigation action (`OpenApp`, `OpenUrl`, or
/// clicking an entry verb control) rather than substantive task work.
fn is_entry_or_navigation_step(step: &ActionStep, state_before: &WorldState) -> bool {
    match step.kind {
        ActionKind::OpenApp | ActionKind::OpenUrl => true,
        ActionKind::Click if !is_drag_step(step) => {
            let raw_target = strip_pointer_action_prefix(&step.target);
            if let Some(control_id) = parse_snapshot_control_id(raw_target) {
                if step.label.as_deref().is_some_and(is_entry_verb_phrase) {
                    return true;
                }
                return find_visible_control_by_id(&state_before.visible_controls, control_id)
                    .is_some_and(is_entry_verb_phrase);
            }
            if let Some((cx, cy)) = parse_xy_pair(raw_target) {
                if step.label.as_deref().is_some_and(is_entry_verb_phrase) {
                    return true;
                }
                return state_before.visible_controls.iter().any(|control| {
                    is_entry_verb_phrase(control)
                        && parse_trailing_control_xy(control)
                            .is_some_and(|(x, y)| (cx - x).abs() <= 40.0 && (cy - y).abs() <= 40.0)
                });
            }
            is_entry_verb_phrase(raw_target)
                || step.label.as_deref().is_some_and(is_entry_verb_phrase)
        }
        _ => false,
    }
}

/// Returns `true` when the executed trace contains at least one entry/navigation action and
/// zero substantive work steps (`TypeText`, `Drag`, `KeyCombo`, or non-entry `Click`).
fn only_entry_or_navigation_actions(executed_trace: &[(ActionStep, WorldState)]) -> bool {
    let mut saw_entry = false;
    for (step, state_before) in executed_trace {
        if is_observation_only_step(step) {
            continue;
        }
        if is_entry_or_navigation_step(step, state_before) {
            saw_entry = true;
        } else {
            return false;
        }
    }
    saw_entry
}

fn matches_terminal_commit_label(text_lower: &str) -> bool {
    TERMINAL_COMMIT_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(text_lower, kw))
        || contains_ascii_word(text_lower, "log in")
}

fn is_terminal_commit_step(
    step: &ActionStep,
    state_before: &WorldState,
    had_typing_before: bool,
) -> bool {
    if matches!(step.kind, ActionKind::SubmitForm | ActionKind::SendMessage) {
        return true;
    }
    if step.kind == ActionKind::KeyCombo && had_typing_before && is_submit_key_target(&step.target)
    {
        return true;
    }
    if !matches!(
        step.kind,
        ActionKind::Click | ActionKind::DialogResponse | ActionKind::MenuAction
    ) || is_drag_step(step)
    {
        return false;
    }
    let raw_target = strip_pointer_action_prefix(&step.target);
    let target_lower = raw_target.to_ascii_lowercase();
    let label_lower = step.label.as_deref().unwrap_or("").to_ascii_lowercase();
    if matches_terminal_commit_label(&target_lower) || matches_terminal_commit_label(&label_lower) {
        return true;
    }
    if let Some(control_id) = parse_snapshot_control_id(raw_target) {
        return find_visible_control_by_id(&state_before.visible_controls, control_id).is_some_and(
            |control| {
                let lower = control.to_ascii_lowercase();
                matches_terminal_commit_label(&lower) && !contains_ascii_word(&lower, "disabled")
            },
        );
    }
    if let Some((cx, cy)) = parse_xy_pair(raw_target) {
        return state_before.visible_controls.iter().any(|control| {
            let lower = control.to_ascii_lowercase();
            matches_terminal_commit_label(&lower)
                && !contains_ascii_word(&lower, "disabled")
                && parse_trailing_control_xy(control)
                    .is_some_and(|(x, y)| (cx - x).abs() <= 40.0 && (cy - y).abs() <= 40.0)
        });
    }
    false
}

/// Returns `true` when the executed history already ended with a terminal commit action
/// (`Submit`, `Send`, `Save`, `OK`, `Confirm`, `Done`, `Close`, `Apply`, `Login`, or `Return`
/// after `TypeText`).
fn ended_with_terminal_commit(executed_trace: &[(ActionStep, WorldState)]) -> bool {
    let Some(last_idx) = executed_trace
        .iter()
        .rposition(|(step, _)| !is_observation_only_step(step))
    else {
        return false;
    };
    let had_typing_before = executed_trace[..last_idx]
        .iter()
        .any(|(step, _)| step.kind == ActionKind::TypeText);
    let (last_step, state_before) = &executed_trace[last_idx];
    is_terminal_commit_step(last_step, state_before, had_typing_before)
}

fn has_form_or_drag_edit(executed_trace: &[(ActionStep, WorldState)]) -> bool {
    executed_trace
        .iter()
        .any(|(step, state_before)| is_form_input_edit(step, state_before))
}

fn is_commit_action_step(
    step: &ActionStep,
    state_before: &WorldState,
    had_typing_before: bool,
) -> bool {
    if matches!(step.kind, ActionKind::SubmitForm | ActionKind::SendMessage) {
        return true;
    }
    if step.kind == ActionKind::KeyCombo && had_typing_before && is_submit_key_target(&step.target)
    {
        return true;
    }
    if !matches!(
        step.kind,
        ActionKind::Click | ActionKind::DialogResponse | ActionKind::MenuAction
    ) {
        return false;
    }
    let raw_target = strip_pointer_action_prefix(&step.target);
    let target_lower = raw_target.to_ascii_lowercase();
    let label_lower = step.label.as_deref().unwrap_or("").to_ascii_lowercase();
    if COMMIT_ACTION_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(&target_lower, kw) || contains_ascii_word(&label_lower, kw))
    {
        return true;
    }
    if let Some(control_id) = parse_snapshot_control_id(raw_target) {
        return find_visible_control_by_id(&state_before.visible_controls, control_id).is_some_and(
            |control| {
                let lower = control.to_ascii_lowercase();
                let matches_commit = COMMIT_ACTION_KEYWORDS
                    .iter()
                    .any(|kw| contains_ascii_word(&lower, kw));
                matches_commit && !contains_ascii_word(&lower, "disabled")
            },
        );
    }
    if let Some((cx, cy)) = parse_xy_pair(raw_target) {
        return state_before.visible_controls.iter().any(|control| {
            let lower = control.to_ascii_lowercase();
            let matches_commit = COMMIT_ACTION_KEYWORDS
                .iter()
                .any(|kw| contains_ascii_word(&lower, kw));
            matches_commit
                && !contains_ascii_word(&lower, "disabled")
                && parse_trailing_control_xy(control)
                    .is_some_and(|(x, y)| (cx - x).abs() <= 40.0 && (cy - y).abs() <= 40.0)
        });
    }
    false
}

/// Returns `true` when the executed history already contains a successful commit click
/// (`Submit`, `Confirm`, `Send`, `Save`, `OK`) or a `Return` key press after typing since
/// the last form input edit.
fn has_committed_since_last_form_edit(executed_trace: &[(ActionStep, WorldState)]) -> bool {
    let mut committed_since_last_edit = false;
    let mut saw_type_text = false;
    for (step, state_before) in executed_trace {
        if is_commit_action_step(step, state_before, saw_type_text) {
            committed_since_last_edit = true;
        } else if is_form_input_edit(step, state_before) {
            committed_since_last_edit = false;
        }
        if step.kind == ActionKind::TypeText {
            saw_type_text = true;
        }
    }
    committed_since_last_edit
}

/// Returns the accessibility title target when `step` is a named (non-coordinate) `Click`.
fn named_click_target(step: &ActionStep) -> Option<&str> {
    if step.kind != ActionKind::Click {
        return None;
    }
    let target = step.target.trim();
    if target.is_empty() || target.starts_with("__cue_") || parse_xy_pair(target).is_some() {
        return None;
    }
    Some(target)
}

fn commit_button_already_clicked(
    executed_trace: &[(ActionStep, WorldState)],
    control: &str,
) -> bool {
    let control_xy = parse_trailing_control_xy(control);
    executed_trace.iter().any(|(step, state_before)| {
        if matches!(step.kind, ActionKind::SubmitForm | ActionKind::SendMessage) {
            return true;
        }
        if !matches!(
            step.kind,
            ActionKind::Click | ActionKind::DialogResponse | ActionKind::MenuAction
        ) {
            return false;
        }
        let raw_target = strip_pointer_action_prefix(&step.target);
        let target_lower = raw_target.to_ascii_lowercase();
        let label_lower = step.label.as_deref().unwrap_or("").to_ascii_lowercase();
        if FORM_COMMIT_BUTTON_LABELS.iter().any(|kw| {
            contains_ascii_word(&target_lower, kw) || contains_ascii_word(&label_lower, kw)
        }) {
            return true;
        }
        if let Some(control_id) = parse_snapshot_control_id(raw_target)
            && let Some(resolved) =
                find_visible_control_by_id(&state_before.visible_controls, control_id)
        {
            let lower = resolved.to_ascii_lowercase();
            if FORM_COMMIT_BUTTON_LABELS
                .iter()
                .any(|kw| contains_ascii_word(&lower, kw))
                && !contains_ascii_word(&lower, "disabled")
            {
                return true;
            }
            if let (Some((bx, by)), Some((cx, cy))) =
                (control_xy, parse_trailing_control_xy(resolved))
                && (cx - bx).abs() <= 40.0
                && (cy - by).abs() <= 40.0
            {
                return true;
            }
        }
        if let (Some((bx, by)), Some((cx, cy))) = (control_xy, parse_xy_pair(raw_target))
            && (cx - bx).abs() <= 40.0
            && (cy - by).abs() <= 40.0
        {
            return true;
        }
        false
    })
}

/// Detects whether pointer/text edits were executed and a visible, enabled commit button
/// (`Submit`, `Save`, `Confirm`, `Send`) exists in `post` and was never clicked during the run.
fn detect_unclicked_commit_button(
    post: &WorldState,
    executed_trace: &[(ActionStep, WorldState)],
) -> Option<String> {
    if !has_form_or_drag_edit(executed_trace) {
        return None;
    }
    for control in &post.visible_controls {
        if !control_is_enabled_commit_button(control) {
            continue;
        }
        if !commit_button_already_clicked(executed_trace, control) {
            return Some(format!("control: \"{control}\""));
        }
    }
    None
}

/// Returns `true` when an `OpenUrl` target is a raw local filesystem path (e.g. `~/...`,
/// `/Users/...`, or `C:\...`) rather than an unsafe URI scheme (`javascript:`, `data:`,
/// `file://`, etc.), so the orchestrator can return a recoverable guidance error without
/// executing the blocked action.
fn is_recoverable_local_path_open_url(target: &str) -> bool {
    let trimmed = target.trim();
    if trimmed.is_empty() || trimmed.contains("://") {
        return false;
    }
    if trimmed == "~" || trimmed.starts_with("~/") || trimmed.starts_with("~\\") {
        return true;
    }
    if trimmed.starts_with('/') && !trimmed.starts_with("//") {
        return true;
    }
    let bytes = trimmed.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
}

/// Detects whether a new dialog or new commit/confirmation button appeared in `post` that
/// was not present in `pre`.
fn detect_new_confirmation_surface(pre: &WorldState, post: &WorldState) -> Option<String> {
    let pre_dialog = pre
        .dialog_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let post_dialog = post
        .dialog_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(dialog) = post_dialog
        && pre_dialog != Some(dialog)
    {
        return Some(format!("dialog: \"{dialog}\""));
    }

    let pre_controls: HashSet<&str> = pre.visible_controls.iter().map(String::as_str).collect();
    for control in &post.visible_controls {
        if pre_controls.contains(control.as_str()) {
            continue;
        }
        let lower = control.to_ascii_lowercase();
        if COMMIT_CONFIRM_BUTTON_LABELS
            .iter()
            .any(|kw| contains_ascii_word(&lower, kw))
        {
            return Some(format!("control: \"{control}\""));
        }
    }
    None
}

/// Synthetic [`ActionStep::target`] used for stall hints injected into planner history.
pub const STALL_WARNING_TARGET: &str = "__stall_warning__";

/// Synthetic [`ActionStep::target`] used for typed local loop-breaking validation feedback
/// injected into history when `nearby_no_change`, `ab_cycle`, or `scroll_oscillation` trips.
pub const VALIDATION_FEEDBACK_TARGET: &str = "__validation_feedback__";

/// Maximum Euclidean distance (in `norm1000` units) for two consecutive no-change coordinate
/// clicks to count as `nearby_no_change`.
const NEARBY_NO_CHANGE_RADIUS_NORM1000: f32 = 40.0;
/// Maximum Euclidean distance (in `norm1000` units) for two consecutive scroll steps to count as
/// acting on the same target container.
const SCROLL_SAME_TARGET_RADIUS_NORM1000: f32 = 40.0;
/// Maximum number of recent executed steps retained by [`LoopDetector`].
const LOOP_DETECTOR_WINDOW: usize = 8;

/// Typed local loop pattern detected across recent executed steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopPattern {
    /// Two consecutive coordinate clicks within 40 `norm1000` units with no visible screen change.
    NearbyNoChange,
    /// Alternating A -> B -> A -> B step pattern across the last 4 steps with no net progress.
    AbCycle,
    /// Scrolling up then immediately scrolling down (or vice versa) on the same target with no
    /// action in between.
    ScrollOscillation,
}

impl LoopPattern {
    fn label(self) -> &'static str {
        match self {
            Self::NearbyNoChange => "validationFeedback(nearby_no_change)",
            Self::AbCycle => "validationFeedback(ab_cycle)",
            Self::ScrollOscillation => "validationFeedback(scroll_oscillation)",
        }
    }

    /// Returns a concise, actionable strategy-switch hint injected into the next turn's history.
    pub fn validation_feedback(self) -> &'static str {
        match self {
            Self::NearbyNoChange => {
                "validationFeedback(nearby_no_change): Two consecutive coordinate clicks within 40 norm1000 units caused no visible screen change. Switch modality instead of repeating the click: use an active AX control ID (c1..cN), keyboard navigation (Tab, Return, Escape, Arrow keys), or a different area of the screen."
            }
            Self::AbCycle => {
                "validationFeedback(ab_cycle): Alternating A -> B -> A -> B steps made no net progress. Break the cycle by switching modality: use an active AX control ID (c1..cN), keyboard shortcut (Tab, Return, Escape), or target a different control."
            }
            Self::ScrollOscillation => {
                "validationFeedback(scroll_oscillation): Scrolling up then immediately scrolling down (or vice versa) on the same target made no progress. Stop oscillating and switch strategy: use an active AX control ID (c1..cN), keyboard search/navigation (Tab, Return, Escape), or interact with a visible control."
            }
        }
    }
}

#[derive(Debug, Clone)]
struct ExecutedStepSample {
    kind: ActionKind,
    target: String,
    signature: String,
    visibly_changed: bool,
    same_fingerprint: bool,
    world_after: WorldFingerprint,
}

/// Local sliding-window loop detector for `nearby_no_change`, `ab_cycle`, and
/// `scroll_oscillation`.
#[derive(Debug, Default, Clone)]
struct LoopDetector {
    samples: std::collections::VecDeque<ExecutedStepSample>,
}

impl LoopDetector {
    fn record(
        &mut self,
        step: &ActionStep,
        visibly_changed: bool,
        same_fingerprint: bool,
        world_after: WorldFingerprint,
    ) {
        if self.samples.len() >= LOOP_DETECTOR_WINDOW {
            self.samples.pop_front();
        }
        self.samples.push_back(ExecutedStepSample {
            kind: step.kind.clone(),
            target: step.target.clone(),
            signature: action_signature(step),
            visibly_changed,
            same_fingerprint,
            world_after,
        });
    }

    fn detect(&self) -> Option<LoopPattern> {
        if self.detect_scroll_oscillation() {
            return Some(LoopPattern::ScrollOscillation);
        }
        if self.detect_ab_cycle() {
            return Some(LoopPattern::AbCycle);
        }
        if self.detect_nearby_no_change() {
            return Some(LoopPattern::NearbyNoChange);
        }
        None
    }

    fn detect_nearby_no_change(&self) -> bool {
        let len = self.samples.len();
        if len < 2 {
            return false;
        }
        let prev = &self.samples[len - 2];
        let curr = &self.samples[len - 1];
        if prev.kind != ActionKind::Click || curr.kind != ActionKind::Click {
            return false;
        }
        if prev.visibly_changed
            || !prev.same_fingerprint
            || curr.visibly_changed
            || !curr.same_fingerprint
        {
            return false;
        }
        let Some((x1, y1)) = extract_click_coords(&prev.target) else {
            return false;
        };
        let Some((x2, y2)) = extract_click_coords(&curr.target) else {
            return false;
        };
        (x1 - x2).hypot(y1 - y2) <= NEARBY_NO_CHANGE_RADIUS_NORM1000
    }

    fn detect_ab_cycle(&self) -> bool {
        let len = self.samples.len();
        if len < 4 {
            return false;
        }
        let s0 = &self.samples[len - 4];
        let s1 = &self.samples[len - 3];
        let s2 = &self.samples[len - 2];
        let s3 = &self.samples[len - 1];
        s0.signature != s1.signature
            && s0.signature == s2.signature
            && s1.signature == s3.signature
            && s3.world_after == s1.world_after
    }

    fn detect_scroll_oscillation(&self) -> bool {
        let len = self.samples.len();
        if len < 2 {
            return false;
        }
        let prev = &self.samples[len - 2];
        let curr = &self.samples[len - 1];
        let Some((x1, y1, dx1, dy1)) = parse_scroll_sample(&prev.target) else {
            return false;
        };
        let Some((x2, y2, dx2, dy2)) = parse_scroll_sample(&curr.target) else {
            return false;
        };
        if (x1 - x2).hypot(y1 - y2) > SCROLL_SAME_TARGET_RADIUS_NORM1000 {
            return false;
        }
        let vertical_flip = (dy1 > 0.0 && dy2 < 0.0) || (dy1 < 0.0 && dy2 > 0.0);
        let horizontal_flip = (dx1 > 0.0 && dx2 < 0.0) || (dx1 < 0.0 && dx2 > 0.0);
        vertical_flip || horizontal_flip
    }
}

/// Extracts `(x, y)` coordinates from a plain `"x,y"` click target or an extended pointer op
/// target such as `__cue_double_click__:x,y` / `__cue_right_click__:x,y`.
fn extract_click_coords(target: &str) -> Option<(f32, f32)> {
    let trimmed = target.trim();
    if let Some(pair) = parse_xy_pair(trimmed) {
        return Some(pair);
    }
    for prefix in [
        "__cue_double_click__:",
        "__cue_right_click__:",
        "__cue_hover__:",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return parse_xy_pair(rest);
        }
    }
    None
}

/// Parses an encoded scroll step target (`__cue_scroll__:x,y:dx,dy`).
fn parse_scroll_sample(target: &str) -> Option<(f32, f32, f32, f32)> {
    let rest = target.trim().strip_prefix("__cue_scroll__:")?;
    let (pos, delta) = rest.split_once(':')?;
    let (x, y) = parse_xy_pair(pos)?;
    let (dx, dy) = parse_xy_pair(delta)?;
    Some((x, y, dx, dy))
}

/// Failure-recovery and loop-detection policy for the main LLM planning loop.
///
/// Kept separate from [`OrchestratorConfig`] so existing callers that build
/// `OrchestratorConfig { max_steps, estimated_step_cost_usd }` literals keep compiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryConfig {
    /// Consecutive failed step executions tolerated before the run aborts with
    /// [`OrchestratorError::ExecutorError`]. Each tolerated failure is recorded in history,
    /// the rest of that batch is skipped, the desktop is re-observed with a fresh full
    /// observation, and the planner gets another turn to try a different approach.
    pub max_consecutive_step_failures: usize,
    /// Number of repeated identical, world-unchanged batches after which a stall hint is
    /// injected into planner history and an extra settle + full re-observation is taken.
    pub stall_warning_after: usize,
    /// Number of repeated identical, world-unchanged batches containing a pointer action
    /// after which the run aborts with [`OrchestratorError::NoProgress`].
    pub stall_abort_after: usize,
    /// Extra pause before the adaptive full re-observation after a detected stall, giving
    /// animations and lazy UI transitions time to finish.
    pub stall_reobserve_delay: Duration,
}

impl Default for RecoveryConfig {
    fn default() -> Self {
        Self {
            max_consecutive_step_failures: 2,
            stall_warning_after: 2,
            stall_abort_after: 4,
            stall_reobserve_delay: Duration::from_millis(250),
        }
    }
}

/// Summary returned upon successful completion of [`Orchestrator::run_goal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunResult {
    pub run_id: Uuid,
    pub final_pose: CuePose,
    pub summary: String,
    pub used_swm_fast_path: bool,
    pub steps_executed: usize,
    pub history: Vec<StepRecord>,
    pub pose_transitions: Vec<CuePose>,
}

/// Core computer-use orchestrator coordinating observation, SWM-Lite fast-path,
/// LLM planning, `SpendingGuard`, `SafetyGate`, confirmation, and execution.
pub struct Orchestrator<E, C, P> {
    settings: AppSettings,
    spending: SpendingGuard,
    world_model: WorldModel,
    config: OrchestratorConfig,
    recovery: RecoveryConfig,
    dynamic_budget: DynamicBudgetConfig,
    completion_gate_config: CompletionGateConfig,
    compaction_config: CompactionConfig,
    compactor: Arc<dyn HistoryCompactor>,
    standby_prewarmer: Option<StandbyPrewarmer>,
    reflector: Option<Arc<dyn ActionReflector>>,
    last_compaction_metrics: CompactionMetrics,
    last_budget_extensions: usize,
    last_milestones: Vec<String>,
    last_active_plan: Option<String>,
    executor: E,
    confirmer: C,
    planner: P,
    pose: CuePose,
}

impl<E, C, P> Orchestrator<E, C, P>
where
    E: StepExecutor,
    C: ConfirmationHandler,
    P: ActionPlanner,
{
    pub fn new(
        settings: AppSettings,
        spending: SpendingGuard,
        world_model: WorldModel,
        executor: E,
        confirmer: C,
        planner: P,
    ) -> Self {
        Self {
            settings,
            spending,
            world_model,
            config: OrchestratorConfig::default(),
            recovery: RecoveryConfig::default(),
            dynamic_budget: DynamicBudgetConfig::default(),
            completion_gate_config: CompletionGateConfig::default(),
            compaction_config: CompactionConfig::default(),
            compactor: Arc::new(StructuredDigestCompactor),
            standby_prewarmer: None,
            reflector: None,
            last_compaction_metrics: CompactionMetrics::default(),
            last_budget_extensions: 0,
            last_milestones: Vec::new(),
            last_active_plan: None,
            executor,
            confirmer,
            planner,
            pose: CuePose::Resting,
        }
    }

    pub fn with_config(mut self, config: OrchestratorConfig) -> Self {
        self.config = config;
        self
    }

    /// Configures failed-step recovery and repeated-batch stall detection.
    pub fn with_recovery_config(mut self, recovery: RecoveryConfig) -> Self {
        self.recovery = recovery;
        self
    }

    /// Returns the active failure-recovery and loop-detection policy.
    pub fn recovery_config(&self) -> RecoveryConfig {
        self.recovery
    }

    /// Configures progress-gated dynamic turn budget auto-extension.
    pub fn with_dynamic_budget(mut self, config: DynamicBudgetConfig) -> Self {
        self.dynamic_budget = config;
        self
    }

    /// Configures the post-action completion verification gate.
    pub fn with_completion_gate(mut self, config: CompletionGateConfig) -> Self {
        self.completion_gate_config = config;
        self
    }

    /// Returns how many times the dynamic turn budget auto-extended during the last run.
    pub fn last_budget_extensions(&self) -> usize {
        self.last_budget_extensions
    }

    /// Configures zero-stall background pre-compaction window parameters.
    pub fn with_compaction_config(mut self, config: CompactionConfig) -> Self {
        self.compaction_config = config;
        self
    }

    /// Supplies a custom async [`HistoryCompactor`] for background turn summarization.
    pub fn with_compactor(mut self, compactor: Arc<dyn HistoryCompactor>) -> Self {
        self.compactor = compactor;
        self
    }

    /// Supplies a non-blocking standby session prewarmer invoked at turn 7 of 10.
    pub fn with_standby_prewarmer(mut self, prewarmer: StandbyPrewarmer) -> Self {
        self.standby_prewarmer = Some(prewarmer);
        self
    }

    /// Attaches an optional System 2 semantic visual reflector ([`ActionReflector`]).
    pub fn with_reflector(mut self, reflector: Arc<dyn ActionReflector>) -> Self {
        self.reflector = Some(reflector);
        self
    }

    /// Returns compaction telemetry from the most recent [`Self::run_goal`] call.
    pub fn compaction_metrics(&self) -> CompactionMetrics {
        self.last_compaction_metrics
    }

    /// Returns deduplicated model-authored working milestones recorded during the last run.
    pub fn last_milestones(&self) -> &[String] {
        &self.last_milestones
    }

    /// Returns the most recent System 2 active plan recorded during the last run, if any.
    pub fn last_active_plan(&self) -> Option<&str> {
        self.last_active_plan.as_deref()
    }

    pub fn pose(&self) -> CuePose {
        self.pose
    }

    pub fn settings(&self) -> &AppSettings {
        &self.settings
    }

    pub fn spending(&self) -> &SpendingGuard {
        &self.spending
    }

    pub fn world_model(&self) -> &WorldModel {
        &self.world_model
    }

    pub fn world_model_mut(&mut self) -> &mut WorldModel {
        &mut self.world_model
    }

    fn set_pose(&mut self, next: CuePose, transitions: &mut Vec<CuePose>) {
        if self.pose != next {
            self.pose = next;
            transitions.push(next);
        }
    }

    /// Runs the full computer-use loop for `goal`.
    pub async fn run_goal(&mut self, goal: &str) -> Result<RunResult, OrchestratorError> {
        let run_id = Uuid::new_v4();
        let run_started = Instant::now();
        let mut history = Vec::new();
        let mut pose_transitions = vec![self.pose];
        let mut steps_executed = 0usize;

        info!(%run_id, goal, "Starting orchestrator run");
        diagnostics::log_info(
            "orchestrator",
            format!(
                "task_start run_id={run_id} swm_enabled={} max_steps={} goal={goal:?}",
                self.world_model.is_enabled(),
                self.config.max_steps
            ),
        );
        self.world_model.reset_session();
        self.set_pose(CuePose::Thinking, &mut pose_transitions);

        // Only pay for the cheap light-observation probe when SWM-Lite could actually fire for
        // this goal. Free-form / multi-step goals that no skill or built-in can match go
        // straight to the full observation the LLM planner needs.
        let used_initial_light_observe = self.world_model.is_enabled()
            && self.world_model.may_match_goal(goal)
            && self.executor.uses_light_observe()
            && !self.world_model.has_matching_skill_requiring_controls(goal);
        let init_obs_started = Instant::now();
        let mut state = match if used_initial_light_observe {
            self.executor.observe_light().await
        } else {
            self.executor.observe().await
        } {
            Ok(s) => s,
            Err(err) => {
                diagnostics::log_error(
                    "orchestrator",
                    format!(
                        "task_end run_id={run_id} ok=false stage=initial_observe total_ms={} error={err}",
                        run_started.elapsed().as_millis()
                    ),
                );
                self.set_pose(CuePose::Error, &mut pose_transitions);
                return Err(err);
            }
        };
        diagnostics::log_info(
            "orchestrator",
            format!(
                "observe run_id={run_id} turn=0 mode={} observe_ms={} app={:?} controls={}",
                if used_initial_light_observe {
                    "light"
                } else {
                    "full"
                },
                init_obs_started.elapsed().as_millis(),
                state.frontmost_app,
                state.visible_controls.len()
            ),
        );

        // 1. Optional SWM-Lite fast-path (fail-closed, never bypasses SafetyGate).
        match SkillComposer::compose(&self.world_model, goal, &state, &self.settings) {
            ComposerOutcome::HardBlocked { skill_id, risk } => {
                warn!(%run_id, %skill_id, reason = %risk.reason, "SWM skill hard-blocked");
                self.set_pose(CuePose::Error, &mut pose_transitions);
                return Err(OrchestratorError::HardBlocked {
                    reason: risk.refusal(),
                });
            }
            ComposerOutcome::Ready { skill_id, steps }
            | ComposerOutcome::RequiresSafetyCheck {
                skill_id, steps, ..
            } => {
                debug!(%run_id, %skill_id, step_count = steps.len(), "Executing SWM-Lite skill");
                diagnostics::log_info(
                    "orchestrator",
                    format!(
                        "swm_fast_path run_id={run_id} skill_id={skill_id} steps={}",
                        steps.len()
                    ),
                );
                let mut all_ok = true;
                let mut failure_reason: Option<String> = None;
                let skill_step_count = steps.len();
                for (step_idx, step) in steps.iter().enumerate() {
                    if steps_executed >= self.config.max_steps {
                        self.world_model.record_skill_outcome(&skill_id, false);
                        self.set_pose(CuePose::Error, &mut pose_transitions);
                        return Err(OrchestratorError::MaxStepsExceeded(self.config.max_steps));
                    }
                    let action_started = Instant::now();
                    let output = match self
                        .execute_step_guarded(step, &state, &mut history, &mut pose_transitions)
                        .await
                    {
                        Ok(out) => out,
                        Err(err) => {
                            diagnostics::log_error(
                                "orchestrator",
                                format!(
                                    "swm_step_error run_id={run_id} skill_id={skill_id} kind={:?} target={:?} action_ms={} error={err}",
                                    step.kind,
                                    step.target,
                                    action_started.elapsed().as_millis()
                                ),
                            );
                            self.world_model.record_skill_outcome(&skill_id, false);
                            self.set_pose(CuePose::Error, &mut pose_transitions);
                            return Err(err);
                        }
                    };
                    let action_ms = action_started.elapsed().as_millis();
                    self.world_model.mark_step_attempted(step);
                    steps_executed += 1;
                    if !output.succeeded {
                        diagnostics::log_warn(
                            "orchestrator",
                            format!(
                                "swm_step_failed run_id={run_id} skill_id={skill_id} kind={:?} target={:?} action_ms={} summary={:?}",
                                step.kind, step.target, action_ms, output.summary
                            ),
                        );
                        all_ok = false;
                        break;
                    }
                    // Let the launched app / navigated page settle before observing, the same
                    // way the LLM loop does. Observing immediately after OpenApp returned the
                    // previous frontmost app, so the next skill step (e.g. Cmd+F) went to the
                    // wrong app. Final inert steps and back-to-back keyboard steps skip the
                    // redundant 150 ms settle + extra observation so warm replays stay snappy.
                    let settle_started = Instant::now();
                    let after = match swm_settle_after_step(
                        &self.executor,
                        step,
                        steps.get(step_idx + 1),
                        &state,
                    )
                    .await
                    {
                        Ok(after) => after,
                        Err(err) => {
                            self.world_model.record_skill_outcome(&skill_id, false);
                            self.set_pose(CuePose::Error, &mut pose_transitions);
                            return Err(err);
                        }
                    };
                    let settle_ms = settle_started.elapsed().as_millis();
                    diagnostics::log_info(
                        "orchestrator",
                        format!(
                            "swm_step run_id={run_id} skill_id={skill_id} idx={}/{} kind={:?} target={:?} action_ms={action_ms} settle_ms={settle_ms} app={:?}",
                            step_idx + 1,
                            skill_step_count,
                            step.kind,
                            step.target,
                            after.frontmost_app
                        ),
                    );
                    if step.kind == ActionKind::OpenApp && !open_app_target_reached(step, &after) {
                        failure_reason = Some(format!(
                            "OpenApp '{}' did not become frontmost (frontmost: '{}'); failing closed",
                            step.target, after.frontmost_app
                        ));
                        all_ok = false;
                        break;
                    }
                    if step.kind == ActionKind::KeyCombo
                        && is_submit_key_target(&step.target)
                        && return_outcome_unverified(&state, &after)
                    {
                        all_ok = false;
                        break;
                    }
                    state = after;
                }
                self.world_model.record_skill_outcome(&skill_id, all_ok);
                if all_ok {
                    diagnostics::log_info(
                        "orchestrator",
                        format!(
                            "task_end run_id={run_id} ok=true swm=true skill_id={skill_id} steps={steps_executed} total_ms={}",
                            run_started.elapsed().as_millis()
                        ),
                    );
                    self.set_pose(CuePose::Done, &mut pose_transitions);
                    return Ok(RunResult {
                        run_id,
                        final_pose: self.pose,
                        summary: format!("Completed via SWM-Lite skill '{skill_id}'"),
                        used_swm_fast_path: true,
                        steps_executed,
                        history,
                        pose_transitions,
                    });
                }
                // An invoked action may have had side effects even when it reports failure.
                let err_msg = failure_reason.unwrap_or_else(|| {
                    "skill step failed or has an uncertain outcome; refusing to replay".into()
                });
                diagnostics::log_error(
                    "orchestrator",
                    format!(
                        "task_end run_id={run_id} ok=false swm=true skill_id={skill_id} steps={steps_executed} total_ms={} error={err_msg}",
                        run_started.elapsed().as_millis()
                    ),
                );
                self.set_pose(CuePose::Error, &mut pose_transitions);
                return Err(OrchestratorError::ExecutorError(err_msg));
            }
            ComposerOutcome::Disabled | ComposerOutcome::FallbackToLlm { .. } => {}
        }

        // If we skipped the full initial observation for the SWM-Lite fast-path probe,
        // capture the full desktop state (including screenshot / AX tree) now before planning.
        if used_initial_light_observe {
            let full_obs_started = Instant::now();
            state = match self.executor.observe().await {
                Ok(s) => s,
                Err(err) => {
                    diagnostics::log_error(
                        "orchestrator",
                        format!(
                            "task_end run_id={run_id} ok=false stage=full_observe total_ms={} error={err}",
                            run_started.elapsed().as_millis()
                        ),
                    );
                    self.set_pose(CuePose::Error, &mut pose_transitions);
                    return Err(err);
                }
            };
            diagnostics::log_info(
                "orchestrator",
                format!(
                    "observe run_id={run_id} turn=0 mode=full observe_ms={} app={:?} controls={}",
                    full_obs_started.elapsed().as_millis(),
                    state.frontmost_app,
                    state.visible_controls.len()
                ),
            );
        }

        let initial_llm_state = state.clone();
        let mut executed_trace: Vec<(ActionStep, WorldState)> = Vec::new();
        let mut consecutive_failures = 0usize;
        let mut last_failed_click_target: Option<String> = None;
        let mut consecutive_same_target_click_misses = 0usize;
        let mut previous_batch_signatures: Option<Vec<String>> = None;
        let mut stalled_batches = 0usize;
        let mut last_noop_named_click: Option<(String, usize)> = None;
        let mut current_budget = self.config.max_steps;
        let mut budget_steps_used = 0usize;
        let mut had_recent_world_delta = false;
        let mut budget_extensions = 0usize;
        let mut completion_gate = CompletionGate::new(self.completion_gate_config);
        let mut last_step_snapshot: Option<(WorldState, WorldState, ActionStep, bool, bool)> = None;
        let mut compaction = RollingCompactionState::new(
            self.compaction_config,
            Arc::clone(&self.compactor),
            self.standby_prewarmer.clone(),
        );
        let mut compacted_milestones: Vec<String> = Vec::new();
        let mut active_plan: Option<String> = None;
        let mut reflector_done_rejections = 0usize;
        let mut turns_since_reflection = 0usize;
        let mut loop_detector = LoopDetector::default();
        let mut validation_feedback_streak = 0usize;
        self.last_compaction_metrics = CompactionMetrics::default();
        self.last_budget_extensions = 0;
        self.last_milestones.clear();
        self.last_active_plan = None;

        // 2. Main LLM planning & guarded execution loop.
        let mut iteration = 0usize;
        loop {
            if iteration >= current_budget
                && !try_extend_dynamic_budget(
                    self.dynamic_budget,
                    &mut current_budget,
                    &mut budget_extensions,
                    &mut had_recent_world_delta,
                    consecutive_failures,
                    stalled_batches,
                    run_id,
                )
            {
                break;
            }
            let turn_num = iteration + 1;
            iteration += 1;
            self.set_pose(CuePose::Thinking, &mut pose_transitions);

            if let Err(err) = self
                .spending
                .check_budget_now(self.config.estimated_step_cost_usd)
            {
                diagnostics::log_error(
                    "orchestrator",
                    format!(
                        "task_end run_id={run_id} ok=false turn={turn_num} total_ms={} error={err}",
                        run_started.elapsed().as_millis()
                    ),
                );
                self.last_compaction_metrics = compaction.metrics;
                self.last_budget_extensions = budget_extensions;
                self.set_pose(CuePose::Error, &mut pose_transitions);
                return Err(OrchestratorError::SpendingCapExceeded(err));
            }

            // At turn 10 of 10, swap in the pre-compacted summary (turns 1..7) +
            // verbatim delta (turns 8..10) in 0 ms without ever blocking.
            compaction.before_plan_turn().await;
            let planner_history = compaction.planner_history(&history);
            let planner_context = PlannerContext {
                milestones: &compacted_milestones,
                active_plan: active_plan.as_deref(),
            };

            let plan_started = Instant::now();
            let decision = match self
                .planner
                .next_plan_with_context(goal, &state, planner_history.as_ref(), planner_context)
                .await
            {
                Ok(d) => d,
                Err(err) => {
                    diagnostics::log_error(
                        "orchestrator",
                        format!(
                            "task_end run_id={run_id} ok=false turn={turn_num} plan_ms={} total_ms={} error={err}",
                            plan_started.elapsed().as_millis(),
                            run_started.elapsed().as_millis()
                        ),
                    );
                    self.last_compaction_metrics = compaction.metrics;
                    self.last_budget_extensions = budget_extensions;
                    self.last_milestones = compacted_milestones;
                    self.last_active_plan = active_plan;
                    self.set_pose(CuePose::Error, &mut pose_transitions);
                    return Err(err);
                }
            };
            if let Some(note) = decision.note.as_deref() {
                record_milestone(&mut compacted_milestones, note);
            }
            let plan = decision.output;
            let plan_ms = plan_started.elapsed().as_millis();

            match plan {
                PlannerOutput::Done { summary, usage } => {
                    if let Some((model, tokens)) = &usage {
                        diagnostics::log_info(
                            "orchestrator",
                            format!(
                                "plan run_id={run_id} turn={turn_num} plan_ms={plan_ms} outcome=done model={model} in_tok={} out_tok={}",
                                tokens.input_tokens, tokens.output_tokens
                            ),
                        );
                    } else {
                        diagnostics::log_info(
                            "orchestrator",
                            format!(
                                "plan run_id={run_id} turn={turn_num} plan_ms={plan_ms} outcome=done"
                            ),
                        );
                    }
                    if let Some((model, tokens)) = usage {
                        self.spending.record_usage_now(&model, tokens);
                    }
                    if steps_executed == 0
                        && history.is_empty()
                        && let Some((reason, verification_prompt)) =
                            completion_gate.evaluate_zero_step_done(goal, steps_executed)
                    {
                        diagnostics::log_info(
                            "orchestrator",
                            format!(
                                "completion_gate run_id={run_id} turn={turn_num} reason=ZeroStepDone({reason:?})"
                            ),
                        );
                        history.push(StepRecord {
                            step: ActionStep::new(ActionKind::MenuAction, COMPLETION_GATE_TARGET)
                                .with_label("Completion gate (ZeroStepDone)"),
                            outcome: StepOutcome::Executed(StepOutput::ok(verification_prompt)),
                        });
                        if iteration >= current_budget {
                            current_budget = current_budget.saturating_add(1);
                        }
                        continue;
                    }
                    if let Some((pre_state, post_state, last_step, last_succeeded, turn_obs_only)) =
                        last_step_snapshot.take()
                        && let Some((reason, visual_action, verification_prompt)) = completion_gate
                            .evaluate_for_done(
                                goal,
                                &pre_state,
                                &post_state,
                                &last_step,
                                last_succeeded,
                                turn_obs_only,
                                &executed_trace,
                            )
                    {
                        diagnostics::log_info(
                            "orchestrator",
                            format!(
                                "completion_gate run_id={run_id} turn={turn_num} reason={reason:?}"
                            ),
                        );
                        if let Some(action) = visual_action {
                            match action {
                                VisualCheckAction::ObserveNow => {}
                            }
                            let reobserve_started = Instant::now();
                            state = match self.executor.observe().await {
                                Ok(s) => s,
                                Err(err) => {
                                    diagnostics::log_error(
                                        "orchestrator",
                                        format!(
                                            "task_end run_id={run_id} ok=false turn={turn_num} total_ms={} error={err}",
                                            run_started.elapsed().as_millis()
                                        ),
                                    );
                                    self.last_compaction_metrics = compaction.metrics;
                                    self.last_budget_extensions = budget_extensions;
                                    self.set_pose(CuePose::Error, &mut pose_transitions);
                                    return Err(err);
                                }
                            };
                            diagnostics::log_info(
                                "orchestrator",
                                format!(
                                    "reobserve run_id={run_id} turn={turn_num} reason=completion_gate_visual_check observe_ms={} app={:?} controls={}",
                                    reobserve_started.elapsed().as_millis(),
                                    state.frontmost_app,
                                    state.visible_controls.len()
                                ),
                            );
                        }
                        history.push(StepRecord {
                            step: ActionStep::new(ActionKind::MenuAction, COMPLETION_GATE_TARGET)
                                .with_label(format!("Completion gate ({reason:?})")),
                            outcome: StepOutcome::Executed(StepOutput::ok(verification_prompt)),
                        });
                        // Ensure the planner gets its 1 verification turn even on the last budget turn.
                        if iteration >= current_budget {
                            current_budget = current_budget.saturating_add(1);
                        }
                        continue;
                    }
                    if completion_gate.should_run_motion_check(goal, &state, &executed_trace) {
                        let before_motion_check = state.clone();
                        tokio::time::sleep(MOTION_CHECK_SETTLE).await;
                        let reobserve_started = Instant::now();
                        let after_motion_check = match self.executor.observe().await {
                            Ok(s) => s,
                            Err(err) => {
                                diagnostics::log_error(
                                    "orchestrator",
                                    format!(
                                        "task_end run_id={run_id} ok=false turn={turn_num} total_ms={} error={err}",
                                        run_started.elapsed().as_millis()
                                    ),
                                );
                                self.last_compaction_metrics = compaction.metrics;
                                self.last_budget_extensions = budget_extensions;
                                self.set_pose(CuePose::Error, &mut pose_transitions);
                                return Err(err);
                            }
                        };
                        let motion_detected =
                            world_observation_changed(&before_motion_check, &after_motion_check)
                                || self
                                    .executor
                                    .last_observation_visibly_changed()
                                    .unwrap_or(false);
                        diagnostics::log_info(
                            "orchestrator",
                            format!(
                                "reobserve run_id={run_id} turn={turn_num} reason=completion_gate_motion_check motion={motion_detected} observe_ms={} app={:?} controls={}",
                                reobserve_started.elapsed().as_millis(),
                                after_motion_check.frontmost_app,
                                after_motion_check.visible_controls.len()
                            ),
                        );
                        state = after_motion_check;
                        if motion_detected {
                            let motion_prompt = completion_gate.record_motion_rejection();
                            diagnostics::log_info(
                                "orchestrator",
                                format!(
                                    "completion_gate run_id={run_id} turn={turn_num} reason=ActiveMotion({}/{MAX_MOTION_CHECK_REJECTIONS})",
                                    completion_gate.motion_check_rejections
                                ),
                            );
                            history.push(StepRecord {
                                step: ActionStep::new(
                                    ActionKind::MenuAction,
                                    COMPLETION_GATE_TARGET,
                                )
                                .with_label("Completion gate (ActiveMotion)"),
                                outcome: StepOutcome::Executed(StepOutput::ok(motion_prompt)),
                            });
                            if iteration >= current_budget {
                                current_budget = current_budget.saturating_add(1);
                            }
                            continue;
                        }
                    }
                    // System 2 semantic visual reflection on System 1 `done`.
                    // Fast single-shot terminal commits (Submit/Save/Send/OK/Confirm/Close or
                    // TypeText + Return on a short <= 4-turn task) bypass System 2 completely
                    // with zero extra LLM round-trip.
                    let fast_committed_done = turn_num <= FAST_COMMIT_MAX_TURNS
                        && ended_with_terminal_commit(&executed_trace);
                    if let Some(reflector) = self.reflector.as_ref()
                        && reflector_done_rejections < MAX_REFLECTOR_DONE_REJECTIONS
                        && !is_read_only_goal(goal)
                        && steps_executed > 0
                        && !fast_committed_done
                    {
                        let reflect_started = Instant::now();
                        match reflector
                            .reflect(
                                goal,
                                &state,
                                &history,
                                &compacted_milestones,
                                ReflectorTrigger::System1Done,
                            )
                            .await
                        {
                            Ok(verdict) => {
                                diagnostics::log_info(
                                    "orchestrator",
                                    format!(
                                        "system2_reflect run_id={run_id} turn={turn_num} trigger=system1_done reflect_ms={} completed={} continue={}",
                                        reflect_started.elapsed().as_millis(),
                                        verdict.task_completed,
                                        verdict.should_continue
                                    ),
                                );
                                turns_since_reflection = 0;
                                if !verdict.task_completed && verdict.should_continue {
                                    reflector_done_rejections += 1;
                                    if let Some(plan_text) = verdict
                                        .next_action_plan
                                        .as_deref()
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                    {
                                        active_plan = Some(plan_text.to_string());
                                    }
                                    let feedback = match (
                                        verdict
                                            .summary
                                            .as_deref()
                                            .map(str::trim)
                                            .filter(|s| !s.is_empty()),
                                        active_plan.as_deref(),
                                    ) {
                                        (Some(reason), Some(plan_text)) => format!(
                                            "Visual review found remaining work ({reason}). Follow this plan: {plan_text}"
                                        ),
                                        (None, Some(plan_text)) => format!(
                                            "Visual review found remaining work. Follow this plan: {plan_text}"
                                        ),
                                        (Some(reason), None) => format!(
                                            "Visual review found remaining work: {reason}. Complete the remaining parts of the goal before returning done."
                                        ),
                                        (None, None) => "Visual review found remaining work. Inspect the current screen and finish all parts of the goal before returning done.".to_string(),
                                    };
                                    history.push(StepRecord {
                                        step: ActionStep::new(
                                            ActionKind::MenuAction,
                                            REFLECTOR_FEEDBACK_TARGET,
                                        )
                                        .with_label("System 2 visual review"),
                                        outcome: StepOutcome::Executed(StepOutput::ok(feedback)),
                                    });
                                    if iteration >= current_budget {
                                        current_budget = current_budget.saturating_add(1);
                                    }
                                    continue;
                                }
                            }
                            Err(err) => {
                                diagnostics::log_warn(
                                    "orchestrator",
                                    format!(
                                        "system2_reflect_error run_id={run_id} turn={turn_num} trigger=system1_done error={err}"
                                    ),
                                );
                                warn!(%run_id, error = %err, "System 2 reflector failed on done; accepting System 1 completion");
                            }
                        }
                    }
                    if let Some(learned_id) = self.world_model.record_learned_skill(
                        goal,
                        &initial_llm_state,
                        &executed_trace,
                    ) {
                        debug!(
                            %run_id,
                            skill_id = %learned_id,
                            step_count = executed_trace.len(),
                            "Recorded/updated learned SWM-Lite skill"
                        );
                    }
                    diagnostics::log_info(
                        "orchestrator",
                        format!(
                            "task_end run_id={run_id} ok=true swm=false turns={turn_num} steps={steps_executed} total_ms={} summary={summary:?}",
                            run_started.elapsed().as_millis()
                        ),
                    );
                    self.last_compaction_metrics = compaction.metrics;
                    self.last_budget_extensions = budget_extensions;
                    self.last_milestones = compacted_milestones;
                    self.last_active_plan = active_plan;
                    self.set_pose(CuePose::Done, &mut pose_transitions);
                    return Ok(RunResult {
                        run_id,
                        final_pose: self.pose,
                        summary,
                        used_swm_fast_path: false,
                        steps_executed,
                        history,
                        pose_transitions,
                    });
                }
                PlannerOutput::Steps { steps, usage } => {
                    if let Some((model, tokens)) = &usage {
                        diagnostics::log_info(
                            "orchestrator",
                            format!(
                                "plan run_id={run_id} turn={turn_num} plan_ms={plan_ms} outcome=steps({}) model={model} in_tok={} out_tok={}",
                                steps.len(),
                                tokens.input_tokens,
                                tokens.output_tokens
                            ),
                        );
                    } else {
                        diagnostics::log_info(
                            "orchestrator",
                            format!(
                                "plan run_id={run_id} turn={turn_num} plan_ms={plan_ms} outcome=steps({})",
                                steps.len()
                            ),
                        );
                    }
                    if let Some((model, tokens)) = usage {
                        self.spending.record_usage_now(&model, tokens);
                    }
                    let total_steps = steps.len();
                    let batch_signatures: Vec<String> =
                        steps.iter().map(action_signature).collect();
                    let world_before_batch = world_fingerprint(&state);
                    let batch_has_pointer = steps.iter().any(|s| s.kind == ActionKind::Click);
                    let mut batch_failed = false;
                    let mut turn_had_user_action = false;
                    let mut batch_had_observable_delta = false;
                    let mut batch_extended_budget = false;
                    let mut batch_budget_steps = 0usize;
                    for (idx, step) in steps.iter().enumerate() {
                        let charge_budget_step = !self.dynamic_budget.enabled
                            || batch_budget_steps < MAX_DYNAMIC_BATCH_STEP_EQUIVALENTS;
                        let effective_budget_used = if self.dynamic_budget.enabled {
                            budget_steps_used
                        } else {
                            steps_executed
                        };
                        if !batch_extended_budget
                            && charge_budget_step
                            && effective_budget_used >= current_budget
                            && try_extend_dynamic_budget(
                                self.dynamic_budget,
                                &mut current_budget,
                                &mut budget_extensions,
                                &mut had_recent_world_delta,
                                consecutive_failures,
                                stalled_batches,
                                run_id,
                            )
                        {
                            batch_extended_budget = true;
                        }
                        if charge_budget_step && effective_budget_used >= current_budget {
                            diagnostics::log_error(
                                "orchestrator",
                                format!(
                                    "task_end run_id={run_id} ok=false turn={turn_num} steps={steps_executed} total_ms={} error=max_steps_exceeded",
                                    run_started.elapsed().as_millis()
                                ),
                            );
                            self.last_compaction_metrics = compaction.metrics;
                            self.last_budget_extensions = budget_extensions;
                            self.set_pose(CuePose::Error, &mut pose_transitions);
                            return Err(OrchestratorError::MaxStepsExceeded(current_budget));
                        }
                        let state_before_step = state.clone();
                        let world_before_step = world_fingerprint(&state_before_step);
                        let action_started = Instant::now();
                        let output = match self
                            .execute_step_guarded(step, &state, &mut history, &mut pose_transitions)
                            .await
                        {
                            Ok(output) => output,
                            Err(err) => {
                                diagnostics::log_error(
                                    "orchestrator",
                                    format!(
                                        "step_error run_id={run_id} turn={turn_num} kind={:?} target={:?} action_ms={} error={err}",
                                        step.kind,
                                        step.target,
                                        action_started.elapsed().as_millis()
                                    ),
                                );
                                self.last_compaction_metrics = compaction.metrics;
                                self.last_budget_extensions = budget_extensions;
                                self.set_pose(CuePose::Error, &mut pose_transitions);
                                return Err(err);
                            }
                        };
                        let action_ms = action_started.elapsed().as_millis();
                        if !output.succeeded {
                            batch_failed = true;
                            let failure_budget = self.recovery.max_consecutive_step_failures;
                            let missing_ax_click = is_missing_ax_control_failure(step, &output);
                            let recoverable_canvas_click_miss = missing_ax_click
                                && failure_budget > 0
                                && steps_executed > 0
                                && is_canvas_or_web_surface(&state);
                            if missing_ax_click {
                                let target =
                                    named_click_target(step).unwrap_or_else(|| step.target.trim());
                                if last_failed_click_target.as_deref() == Some(target) {
                                    consecutive_same_target_click_misses += 1;
                                    consecutive_failures += 1;
                                } else {
                                    // Planner switched targets: reset the consecutive identical-click
                                    // abort counter so recovery attempts on a new target do not crash.
                                    last_failed_click_target = Some(target.to_string());
                                    consecutive_same_target_click_misses = 1;
                                    consecutive_failures = if recoverable_canvas_click_miss {
                                        1
                                    } else {
                                        consecutive_failures + 1
                                    };
                                }
                                history.push(StepRecord {
                                    step: ActionStep::new(
                                        ActionKind::MenuAction,
                                        STALL_WARNING_TARGET,
                                    )
                                    .with_label("Non-AX control lookup miss; use coordinates"),
                                    outcome: StepOutcome::Executed(StepOutput::ok(format!(
                                        "Control \"{target}\" is not an accessibility element; you MUST use norm1000 integer coordinates \"x,y\" (or a keyboard shortcut) instead of a title string."
                                    ))),
                                });
                            } else {
                                last_failed_click_target = None;
                                consecutive_same_target_click_misses = 0;
                                consecutive_failures += 1;
                            }
                            diagnostics::log_error(
                                "orchestrator",
                                format!(
                                    "step_failed run_id={run_id} turn={turn_num} kind={:?} target={:?} action_ms={action_ms} failures={consecutive_failures}/{failure_budget} summary={:?}",
                                    step.kind, step.target, output.summary
                                ),
                            );
                            let should_abort_on_failure = if recoverable_canvas_click_miss {
                                consecutive_same_target_click_misses
                                    > failure_budget.saturating_add(3)
                            } else {
                                consecutive_failures > failure_budget
                            };
                            if should_abort_on_failure {
                                self.last_compaction_metrics = compaction.metrics;
                                self.last_budget_extensions = budget_extensions;
                                self.set_pose(CuePose::Error, &mut pose_transitions);
                                return Err(OrchestratorError::ExecutorError(output.summary));
                            }
                            let skipped_steps = total_steps - (idx + 1);
                            diagnostics::log_warn(
                                "orchestrator",
                                format!(
                                    "step_recovery run_id={run_id} turn={turn_num} skipped_steps={skipped_steps} action=reobserve_and_replan"
                                ),
                            );
                            // Drop dependent remaining steps, let the UI settle after the
                            // partial action, then capture a fresh full observation so the
                            // next plan can recover with a different control or coordinates.
                            let recovery_started = Instant::now();
                            state = match observe_settled(&self.executor, step, &state).await {
                                Ok(s) => s,
                                Err(err) => {
                                    self.last_compaction_metrics = compaction.metrics;
                                    self.last_budget_extensions = budget_extensions;
                                    self.set_pose(CuePose::Error, &mut pose_transitions);
                                    return Err(err);
                                }
                            };
                            if !is_observation_only_step(step) {
                                turn_had_user_action = true;
                            }
                            let turn_obs_only =
                                !turn_had_user_action && is_observation_only_step(step);
                            last_step_snapshot = Some((
                                state_before_step,
                                state.clone(),
                                step.clone(),
                                false,
                                turn_obs_only,
                            ));
                            diagnostics::log_info(
                                "orchestrator",
                                format!(
                                    "reobserve run_id={run_id} turn={turn_num} reason=step_failed observe_ms={} app={:?} controls={}",
                                    recovery_started.elapsed().as_millis(),
                                    state.frontmost_app,
                                    state.visible_controls.len()
                                ),
                            );
                            break;
                        }
                        consecutive_failures = 0;
                        last_failed_click_target = None;
                        consecutive_same_target_click_misses = 0;
                        executed_trace.push((step.clone(), state_before_step.clone()));
                        steps_executed += 1;
                        if charge_budget_step {
                            batch_budget_steps += 1;
                            budget_steps_used += 1;
                        }
                        let is_last_in_batch = idx + 1 >= total_steps;
                        let next_step = steps.get(idx + 1);
                        let settle_started = Instant::now();
                        let upcoming_needs_sensitive_observe = next_step.is_some_and(|next| {
                            matches!(
                                next.kind,
                                ActionKind::TypeText
                                    | ActionKind::SubmitForm
                                    | ActionKind::SendMessage
                                    | ActionKind::KeyCombo
                            ) && world_has_sensitive_or_password_field(&state)
                        });
                        let mut did_full_observe = false;
                        state = if !is_last_in_batch
                            && is_intra_batch_fast_step(step)
                            && !upcoming_needs_sensitive_observe
                        {
                            if let Some(next) = next_step
                                && is_keyboard_only_step(step)
                                && is_keyboard_chain_step(next)
                            {
                                // Back-to-back keystrokes in one batch: keystrokes are queued
                                // in order, so a short pause replaces the full settle and any
                                // redundant intermediate observation.
                                tokio::time::sleep(SWM_KEYSTEP_DELAY).await;
                                state.clone()
                            } else if self.executor.uses_light_observe() {
                                // Snappy micro-settle between batched in-app sub-steps (e.g.
                                // Click -> TypeText -> Click). Check light state to catch an
                                // unexpected app switch mid-batch; skip full AX+screenshot
                                // observation unless the frontmost app actually changed.
                                tokio::time::sleep(INTRA_BATCH_MICRO_SETTLE).await;
                                match self.executor.observe_light().await {
                                    Ok(light) => {
                                        let app_changed = !light.frontmost_app.is_empty()
                                            && !state.frontmost_app.is_empty()
                                            && !light
                                                .frontmost_app
                                                .eq_ignore_ascii_case(&state.frontmost_app);
                                        if app_changed {
                                            did_full_observe = true;
                                            match self.executor.observe().await {
                                                Ok(full) => full,
                                                Err(err) => {
                                                    self.last_compaction_metrics =
                                                        compaction.metrics;
                                                    self.last_budget_extensions = budget_extensions;
                                                    self.set_pose(
                                                        CuePose::Error,
                                                        &mut pose_transitions,
                                                    );
                                                    return Err(err);
                                                }
                                            }
                                        } else {
                                            merge_light_observation(&state, &light)
                                        }
                                    }
                                    Err(err) => {
                                        self.last_compaction_metrics = compaction.metrics;
                                        self.last_budget_extensions = budget_extensions;
                                        self.set_pose(CuePose::Error, &mut pose_transitions);
                                        return Err(err);
                                    }
                                }
                            } else {
                                // Executor without a separate light probe: still use the snappy
                                // micro-settle and defer full observation until batch end (or
                                // failure / desktop-change step).
                                tokio::time::sleep(INTRA_BATCH_MICRO_SETTLE).await;
                                state.clone()
                            }
                        } else {
                            did_full_observe = true;
                            match observe_settled(&self.executor, step, &state).await {
                                Ok(s) => s,
                                Err(err) => {
                                    self.last_compaction_metrics = compaction.metrics;
                                    self.last_budget_extensions = budget_extensions;
                                    self.set_pose(CuePose::Error, &mut pose_transitions);
                                    return Err(err);
                                }
                            }
                        };
                        let world_after_step = world_fingerprint(&state);
                        let same_fingerprint = world_before_step == world_after_step;
                        let visibly_changed = if did_full_observe {
                            self.executor
                                .last_observation_visibly_changed()
                                .unwrap_or(!same_fingerprint)
                        } else {
                            !same_fingerprint
                        };
                        if world_observation_changed(&state_before_step, &state) || visibly_changed
                        {
                            batch_had_observable_delta = true;
                            had_recent_world_delta = true;
                            if !is_observation_only_step(step) {
                                stalled_batches = 0;
                            }
                        }
                        loop_detector.record(
                            step,
                            visibly_changed,
                            same_fingerprint,
                            world_after_step,
                        );
                        if !is_observation_only_step(step) {
                            turn_had_user_action = true;
                        }
                        let turn_obs_only = !turn_had_user_action && is_observation_only_step(step);
                        last_step_snapshot = Some((
                            state_before_step,
                            state.clone(),
                            step.clone(),
                            true,
                            turn_obs_only,
                        ));
                        let settle_ms = settle_started.elapsed().as_millis();
                        diagnostics::log_info(
                            "orchestrator",
                            format!(
                                "step run_id={run_id} turn={turn_num} idx={}/{total_steps} kind={:?} target={:?} action_ms={action_ms} settle_ms={settle_ms} app={:?} controls={}",
                                idx + 1,
                                step.kind,
                                step.target,
                                state.frontmost_app,
                                state.visible_controls.len()
                            ),
                        );
                    }

                    if !batch_failed {
                        // Loop detection: identical batch repeated with an unchanged world.
                        let world_after_batch = world_fingerprint(&state);
                        if world_before_batch != world_after_batch {
                            batch_had_observable_delta = true;
                            had_recent_world_delta = true;
                        }
                        if turn_had_user_action && batch_had_observable_delta {
                            had_recent_world_delta = true;
                            stalled_batches = 0;
                        }
                        let mut noop_named_click_hint: Option<String> = None;
                        if batch_had_observable_delta {
                            last_noop_named_click = None;
                        } else if let Some(target) = steps.first().and_then(named_click_target)
                            && steps.iter().all(|s| named_click_target(s) == Some(target))
                        {
                            let count = match &mut last_noop_named_click {
                                Some((prev, c)) if prev == target => {
                                    *c += steps.len();
                                    *c
                                }
                                _ => {
                                    last_noop_named_click = Some((target.to_string(), steps.len()));
                                    steps.len()
                                }
                            };
                            if count >= 2 {
                                noop_named_click_hint = Some(format!(
                                    "Clicking \"{target}\" by title had no visible effect; inspect the screenshot and click its exact norm1000 (x,y) coordinates instead (or press Escape/Return if dismissing a dialog)."
                                ));
                            }
                        } else {
                            last_noop_named_click = None;
                        }
                        let identical_batch = previous_batch_signatures.as_deref()
                            == Some(batch_signatures.as_slice());
                        let mut pushed_stall_warning = false;
                        if identical_batch && !batch_had_observable_delta {
                            stalled_batches += 1;
                            diagnostics::log_warn(
                                "orchestrator",
                                format!(
                                    "stall run_id={run_id} turn={turn_num} repeats={stalled_batches} steps={} pointer={batch_has_pointer}",
                                    batch_signatures.len()
                                ),
                            );
                            let abort_after = self.recovery.stall_abort_after.max(1);
                            if batch_has_pointer && stalled_batches >= abort_after {
                                diagnostics::log_error(
                                    "orchestrator",
                                    format!(
                                        "task_end run_id={run_id} ok=false turn={turn_num} steps={steps_executed} total_ms={} error=no_progress",
                                        run_started.elapsed().as_millis()
                                    ),
                                );
                                self.last_compaction_metrics = compaction.metrics;
                                self.last_budget_extensions = budget_extensions;
                                self.set_pose(CuePose::Error, &mut pose_transitions);
                                return Err(OrchestratorError::NoProgress {
                                    repeats: stalled_batches,
                                });
                            }
                            if stalled_batches >= self.recovery.stall_warning_after.max(1) {
                                // Adaptive re-observation for pointer batches: give animations /
                                // lazy UI a beat, then capture fresh state so the next plan sees
                                // what changed. Keyboard-only batches already ended with a full
                                // post-step observation, so they only get the advisory hint.
                                if batch_has_pointer {
                                    let reobserve_started = Instant::now();
                                    tokio::time::sleep(self.recovery.stall_reobserve_delay).await;
                                    state = match self.executor.observe().await {
                                        Ok(s) => s,
                                        Err(err) => {
                                            diagnostics::log_error(
                                                "orchestrator",
                                                format!(
                                                    "task_end run_id={run_id} ok=false turn={turn_num} total_ms={} error={err}",
                                                    run_started.elapsed().as_millis()
                                                ),
                                            );
                                            self.last_compaction_metrics = compaction.metrics;
                                            self.last_budget_extensions = budget_extensions;
                                            self.set_pose(CuePose::Error, &mut pose_transitions);
                                            return Err(err);
                                        }
                                    };
                                    diagnostics::log_info(
                                        "orchestrator",
                                        format!(
                                            "reobserve run_id={run_id} turn={turn_num} reason=stalled repeats={stalled_batches} observe_ms={} app={:?} controls={}",
                                            reobserve_started.elapsed().as_millis(),
                                            state.frontmost_app,
                                            state.visible_controls.len()
                                        ),
                                    );
                                }
                                let mut warning_msg = format!(
                                    "No observable change after the same {} step(s) were repeated {} times. The desktop was re-observed after an extra settle. Do not repeat the same action: inspect the fresh screenshot and use a different control or coordinates, or report blocked.",
                                    batch_signatures.len(),
                                    stalled_batches + 1
                                );
                                if let Some(coord_hint) = noop_named_click_hint.as_deref() {
                                    warning_msg.push(' ');
                                    warning_msg.push_str(coord_hint);
                                }
                                history.push(StepRecord {
                                    step: ActionStep::new(
                                        ActionKind::MenuAction,
                                        STALL_WARNING_TARGET,
                                    )
                                    .with_label(
                                        "Repeated identical batch with no observable change",
                                    ),
                                    outcome: StepOutcome::Executed(StepOutput::ok(warning_msg)),
                                });
                                pushed_stall_warning = true;
                            }
                        } else {
                            stalled_batches = 0;
                        }
                        if !pushed_stall_warning && let Some(coord_hint) = noop_named_click_hint {
                            history.push(StepRecord {
                                step: ActionStep::new(ActionKind::MenuAction, STALL_WARNING_TARGET)
                                    .with_label("Repeated no-op named click; try coordinates"),
                                outcome: StepOutcome::Executed(StepOutput::ok(coord_hint)),
                            });
                        }
                        if let Some(pattern) = loop_detector.detect() {
                            validation_feedback_streak += 1;
                            diagnostics::log_warn(
                                "orchestrator",
                                format!(
                                    "validation_feedback run_id={run_id} turn={turn_num} pattern={pattern:?} streak={validation_feedback_streak}"
                                ),
                            );
                            history.push(StepRecord {
                                step: ActionStep::new(
                                    ActionKind::MenuAction,
                                    VALIDATION_FEEDBACK_TARGET,
                                )
                                .with_label(pattern.label()),
                                outcome: StepOutcome::Executed(StepOutput::ok(
                                    pattern.validation_feedback(),
                                )),
                            });
                        } else {
                            validation_feedback_streak = 0;
                        }
                        previous_batch_signatures = Some(batch_signatures);
                        // At turn 7 of 10, spawn non-blocking background pre-compaction +
                        // standby session prewarm while turns 8..10 run uninterrupted.
                        compaction.after_turn_executed(goal, &history);
                    } else {
                        last_noop_named_click = None;
                        validation_feedback_streak = 0;
                    }

                    // Periodic System 2 reflection on fast burst cap or consecutive failure/stall.
                    turns_since_reflection += 1;
                    let reflector_trigger = if (batch_failed && consecutive_failures >= 2)
                        || (!batch_failed
                            && (stalled_batches >= self.recovery.stall_warning_after.max(1)
                                || validation_feedback_streak >= 2))
                    {
                        Some(ReflectorTrigger::FailureOrStall)
                    } else if turns_since_reflection >= SYSTEM1_BURST_CAP_TURNS {
                        Some(ReflectorTrigger::BurstCap)
                    } else {
                        None
                    };
                    if let (Some(reflector), Some(trigger)) =
                        (self.reflector.as_ref(), reflector_trigger)
                    {
                        let reflect_started = Instant::now();
                        turns_since_reflection = 0;
                        match reflector
                            .reflect(goal, &state, &history, &compacted_milestones, trigger)
                            .await
                        {
                            Ok(verdict) => {
                                diagnostics::log_info(
                                    "orchestrator",
                                    format!(
                                        "system2_reflect run_id={run_id} turn={turn_num} trigger={trigger:?} reflect_ms={} completed={} continue={}",
                                        reflect_started.elapsed().as_millis(),
                                        verdict.task_completed,
                                        verdict.should_continue
                                    ),
                                );
                                if verdict.task_completed && !verdict.should_continue {
                                    let summary = verdict
                                        .summary
                                        .filter(|s| !s.trim().is_empty())
                                        .unwrap_or_else(|| "Task completed.".to_string());
                                    if let Some(learned_id) = self.world_model.record_learned_skill(
                                        goal,
                                        &initial_llm_state,
                                        &executed_trace,
                                    ) {
                                        debug!(
                                            %run_id,
                                            skill_id = %learned_id,
                                            step_count = executed_trace.len(),
                                            "Recorded/updated learned SWM-Lite skill"
                                        );
                                    }
                                    diagnostics::log_info(
                                        "orchestrator",
                                        format!(
                                            "task_end run_id={run_id} ok=true swm=false turns={turn_num} steps={steps_executed} total_ms={} summary={summary:?}",
                                            run_started.elapsed().as_millis()
                                        ),
                                    );
                                    self.last_compaction_metrics = compaction.metrics;
                                    self.last_budget_extensions = budget_extensions;
                                    self.last_milestones = compacted_milestones;
                                    self.last_active_plan = active_plan;
                                    self.set_pose(CuePose::Done, &mut pose_transitions);
                                    return Ok(RunResult {
                                        run_id,
                                        final_pose: self.pose,
                                        summary,
                                        used_swm_fast_path: false,
                                        steps_executed,
                                        history,
                                        pose_transitions,
                                    });
                                }
                                if let Some(plan_text) = verdict
                                    .next_action_plan
                                    .as_deref()
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                                {
                                    active_plan = Some(plan_text.to_string());
                                    history.push(StepRecord {
                                        step: ActionStep::new(
                                            ActionKind::MenuAction,
                                            REFLECTOR_FEEDBACK_TARGET,
                                        )
                                        .with_label("System 2 active plan"),
                                        outcome: StepOutcome::Executed(StepOutput::ok(format!(
                                            "Updated plan from visual review: {plan_text}"
                                        ))),
                                    });
                                }
                            }
                            Err(err) => {
                                warn!(%run_id, ?trigger, error = %err, "System 2 reflector failed; continuing System 1 loop");
                            }
                        }
                    }
                }
            }
        }

        self.last_compaction_metrics = compaction.metrics;
        self.last_budget_extensions = budget_extensions;
        self.last_milestones = compacted_milestones;
        self.last_active_plan = active_plan;
        self.set_pose(CuePose::Error, &mut pose_transitions);
        Err(OrchestratorError::MaxStepsExceeded(current_budget))
    }

    async fn execute_step_guarded(
        &mut self,
        step: &ActionStep,
        state: &WorldState,
        history: &mut Vec<StepRecord>,
        pose_transitions: &mut Vec<CuePose>,
    ) -> Result<StepOutput, OrchestratorError> {
        if matches!(
            step.kind,
            ActionKind::TypeText
                | ActionKind::SubmitForm
                | ActionKind::SendMessage
                | ActionKind::KeyCombo
                | ActionKind::DialogResponse
        ) && let Some(focused_role) = state.focused_role.as_deref()
            && SafetyGate::is_sensitive_field_label(focused_role)
        {
            let reason = format!(
                "Blocked interacting with a focused password or sensitive field ({focused_role})."
            );
            history.push(StepRecord {
                step: step.clone(),
                outcome: StepOutcome::HardBlocked {
                    reason: reason.clone(),
                },
            });
            return Err(OrchestratorError::HardBlocked { reason });
        }
        let checked_step = match resolve_snapshot_control_for_safety(step, state) {
            Ok(resolved) => resolved,
            Err(missing_err) => {
                let output = StepOutput::failed(missing_err);
                history.push(StepRecord {
                    step: step.clone(),
                    outcome: StepOutcome::Executed(output.clone()),
                });
                return Ok(output);
            }
        };
        let ctx = state.to_safety_context();
        match SafetyGate::evaluate(&checked_step, &ctx, &self.settings) {
            SafetyDecision::Allow => {}
            SafetyDecision::HardBlock(risk) => {
                if checked_step.kind == ActionKind::OpenUrl
                    && is_recoverable_local_path_open_url(&checked_step.target)
                {
                    let output = StepOutput::failed(format!(
                        "Blocked non-http(s) local path '{}' in open_url. Only http/https URLs are allowed in open_url; use Finder or keyboard shortcuts instead.",
                        checked_step.target.trim()
                    ));
                    history.push(StepRecord {
                        step: checked_step,
                        outcome: StepOutcome::Executed(output.clone()),
                    });
                    return Ok(output);
                }
                let reason = risk.refusal();
                history.push(StepRecord {
                    step: checked_step,
                    outcome: StepOutcome::HardBlocked {
                        reason: reason.clone(),
                    },
                });
                return Err(OrchestratorError::HardBlocked { reason });
            }
            SafetyDecision::RequireConfirmation(risk) => {
                self.set_pose(CuePose::Confirming, pose_transitions);
                match self.confirmer.confirm(&checked_step, &risk).await {
                    ConfirmationResponse::Approved => {}
                    ConfirmationResponse::Denied { reason } => {
                        let reason = reason.unwrap_or_else(|| risk.reason.clone());
                        history.push(StepRecord {
                            step: checked_step,
                            outcome: StepOutcome::Denied {
                                reason: reason.clone(),
                            },
                        });
                        return Err(OrchestratorError::UserDenied { reason });
                    }
                }
            }
        }

        self.set_pose(CuePose::Acting, pose_transitions);
        match self.executor.execute_step(step).await {
            Ok(output) => {
                history.push(StepRecord {
                    step: step.clone(),
                    outcome: StepOutcome::Executed(output.clone()),
                });
                Ok(output)
            }
            Err(err) => {
                let recoverable = is_recoverable_step_error(&err);
                let output = StepOutput::failed(if recoverable {
                    format_recoverable_step_error(step, &err)
                } else {
                    err.to_string()
                });
                // A failed execution still attempted a side effect on the real desktop:
                // record it in the audit trail so callers/planners never believe the
                // action vanished without a trace.
                history.push(StepRecord {
                    step: step.clone(),
                    outcome: StepOutcome::Executed(output.clone()),
                });
                if recoverable {
                    return Ok(output);
                }
                Err(err)
            }
        }
    }
}

/// Returns `true` when an execution error is a recoverable malformed-input or invalid-action
/// error (such as an unknown key chord or invalid coordinate syntax emitted by the planner)
/// that should feed back into step recovery and replanning instead of aborting the entire run.
///
/// `SafetyGate` hard-blocks, user confirmation denials, spending cap errors, and non-executor
/// errors are never classified as recoverable.
fn is_recoverable_step_error(err: &OrchestratorError) -> bool {
    let OrchestratorError::ExecutorError(msg) = err else {
        return false;
    };
    let lower = msg.to_ascii_lowercase();
    lower.contains("invalid platform input")
        || lower.contains("unknown key")
        || lower.contains("invalid key")
        || lower.contains("invalid coordinate")
        || lower.contains("coordinate syntax")
        || lower.contains("malformed coordinate")
        || lower.contains("invalid drag")
        || lower.contains("invalid scroll")
}

/// Formats actionable recovery feedback for the planner when a step fails due to malformed input.
fn format_recoverable_step_error(step: &ActionStep, err: &OrchestratorError) -> String {
    let err_text = err.to_string();
    let lower = err_text.to_ascii_lowercase();
    if step.kind == ActionKind::KeyCombo
        || lower.contains("unknown key")
        || lower.contains("invalid key")
    {
        format!(
            "Step input rejected ({err_text}). Use key only for valid keyboard chords (e.g. Return, Tab, Escape, Cmd+K); use press or drag for screen coordinates."
        )
    } else {
        format!(
            "Step input rejected ({err_text}). Check the action op and argument syntax (use norm1000 integer \"x,y\" coordinates or valid control targets) and retry."
        )
    }
}

/// Upper bound on how long to let the desktop settle after a step before observing again.
/// Launching or navigating to an app/window takes noticeably longer than an in-app click,
/// and observing too early reports the previous app as frontmost. Launch/navigation steps
/// poll for the state change instead of always sleeping the whole bound (see
/// [`observe_settled`]), so warm launches continue almost immediately while cold launches
/// still get enough time to come to the front.
fn settle_delay(step: &ActionStep) -> Duration {
    match step.kind {
        ActionKind::OpenApp | ActionKind::OpenUrl => Duration::from_millis(4000),
        ActionKind::KeyCombo if is_submit_key_target(&step.target) => Duration::from_millis(800),
        ActionKind::KeyCombo if is_wait_seconds_step(step) => Duration::ZERO,
        ActionKind::Click if is_drag_step(step) => DRAG_SETTLE_DELAY,
        _ => Duration::from_millis(150),
    }
}

/// Returns `true` when `output` represents a missing AX/OCR title-lookup failure on a named click.
fn is_missing_ax_control_failure(step: &ActionStep, output: &StepOutput) -> bool {
    step.kind == ActionKind::Click
        && named_click_target(step).is_some()
        && output.summary.contains("Could not locate UI control")
}

/// Returns `true` when the active surface is a web view or canvas where non-AX pixel targets
/// are expected and should be clicked via `norm1000` coordinates rather than title lookup.
fn is_canvas_or_web_surface(state: &WorldState) -> bool {
    !state.page_url.is_empty()
        || !state.page_host.is_empty()
        || state
            .visible_controls
            .iter()
            .any(|c| c.to_ascii_lowercase().contains("[canvas]"))
}

fn is_submit_key_target(target: &str) -> bool {
    matches!(
        target.trim().to_ascii_lowercase().as_str(),
        "return" | "enter" | "ret"
    )
}

/// Whether a step can launch an app or navigate and therefore warrants polling for the
/// observable state to change instead of a fixed blind sleep.
fn waits_for_desktop_change(step: &ActionStep) -> bool {
    matches!(step.kind, ActionKind::OpenApp | ActionKind::OpenUrl)
        || (step.kind == ActionKind::KeyCombo && is_submit_key_target(&step.target))
}

/// Normalizes an application name for fuzzy matching (trimmed, lowercase, `.app` stripped).
fn normalize_app_name(name: &str) -> String {
    let trimmed = name.trim().to_ascii_lowercase();
    trimmed
        .strip_suffix(".app")
        .unwrap_or(&trimmed)
        .trim()
        .to_string()
}

/// Returns `true` when `step` is an [`ActionKind::OpenApp`] and `observed.frontmost_app`
/// already matches the requested application, allowing immediate early-exit even when the
/// target app was already frontmost (avoiding a 4 s stall).
fn open_app_target_reached(step: &ActionStep, observed: &WorldState) -> bool {
    if step.kind != ActionKind::OpenApp {
        return false;
    }
    let target = normalize_app_name(&step.target);
    let frontmost = normalize_app_name(&observed.frontmost_app);
    if target.is_empty() || frontmost.is_empty() {
        return false;
    }
    if target.starts_with("folder:") {
        return matches!(
            frontmost.as_str(),
            "finder" | "explorer" | "file explorer" | "files" | "nautilus" | "dolphin" | "thunar"
        );
    }
    if frontmost == target || frontmost.contains(&target) || target.contains(&frontmost) {
        return true;
    }
    const ALIASES: &[(&[&str], &[&str])] = &[
        (&["calc", "calculator"], &["calculator", "calc"]),
        (
            &["vscode", "vs code", "code", "visual studio code"],
            &["visual studio code", "code"],
        ),
        (&["chrome", "google chrome"], &["google chrome", "chrome"]),
        (
            &["settings", "system settings", "system preferences"],
            &["system settings", "system preferences", "settings"],
        ),
    ];
    ALIASES.iter().any(|(left, right)| {
        left.contains(&target.as_str()) && right.iter().any(|r| frontmost.contains(r))
    })
}

/// Cheap observable fingerprint used to decide that a launch/navigation actually took effect.
fn launch_state_changed(before: &WorldState, after: &WorldState) -> bool {
    before.frontmost_app != after.frontmost_app
        || before.window_title != after.window_title
        || before.page_url != after.page_url
}

/// Richer post-submit change detector: a `Return`/`Enter` press frequently updates controls,
/// focuses another cell, clears an input, or opens a dialog without changing app/title/URL.
fn world_observation_changed(before: &WorldState, after: &WorldState) -> bool {
    launch_state_changed(before, after)
        || before.visible_controls != after.visible_controls
        || before.focused_role != after.focused_role
        || before.focused_value != after.focused_value
        || before.dialog_text != after.dialog_text
}

/// Merges fresh light-observation fields (app, window title, URL, dialog) onto the last
/// richer [`WorldState`] so intermediate batch steps keep up-to-date SafetyGate context
/// without discarding previously observed controls and focus information.
fn merge_light_observation(base: &WorldState, light: &WorldState) -> WorldState {
    let mut merged = base.clone();
    if !light.frontmost_app.is_empty() || base.frontmost_app.is_empty() {
        merged.frontmost_app = light.frontmost_app.clone();
    }
    merged.window_title = light.window_title.clone();
    merged.page_host = light.page_host.clone();
    merged.page_url = light.page_url.clone();
    if light.dialog_text.is_some() {
        merged.dialog_text = light.dialog_text.clone();
    }
    if !light.visible_controls.is_empty() {
        merged.visible_controls = light.visible_controls.clone();
        merged.focused_role = light.focused_role.clone();
        merged.focused_value = light.focused_value.clone();
    }
    merged
}

/// Observable desktop fingerprint used to detect repeated batches that changed nothing.
type WorldFingerprint = (
    String,
    String,
    String,
    Vec<String>,
    Option<String>,
    Option<String>,
    Option<String>,
);

fn world_fingerprint(state: &WorldState) -> WorldFingerprint {
    (
        state.frontmost_app.clone(),
        state.window_title.clone(),
        state.page_url.clone(),
        state.visible_controls.clone(),
        state.focused_role.clone(),
        state.focused_value.clone(),
        state.dialog_text.clone(),
    )
}

/// Attempts a progress-gated dynamic turn budget extension when the current budget is reached.
///
/// Extends `current_budget` by `config.extension_step` up to `config.hard_cap` only when the
/// current budget window saw genuine observable progress (`had_recent_world_delta`) with
/// `< 2` consecutive step failures and `< 2` stalled batches. Resets `had_recent_world_delta`
/// on extension so each extended window must demonstrate fresh progress to earn another slice.
fn try_extend_dynamic_budget(
    config: DynamicBudgetConfig,
    current_budget: &mut usize,
    budget_extensions: &mut usize,
    had_recent_world_delta: &mut bool,
    consecutive_failures: usize,
    stalled_batches: usize,
    run_id: Uuid,
) -> bool {
    if !config.enabled
        || config.extension_step == 0
        || *current_budget >= config.hard_cap
        || !*had_recent_world_delta
        || consecutive_failures >= 2
        || stalled_batches >= 2
    {
        return false;
    }
    let next_budget = current_budget
        .saturating_add(config.extension_step)
        .min(config.hard_cap);
    if next_budget <= *current_budget {
        return false;
    }
    *current_budget = next_budget;
    *budget_extensions += 1;
    *had_recent_world_delta = false;
    diagnostics::log_info(
        "orchestrator",
        format!(
            "budget_extended run_id={run_id} extensions={} new_budget={} hard_cap={}",
            *budget_extensions, *current_budget, config.hard_cap
        ),
    );
    true
}

/// SWM-Lite submit verification: a Return/Enter step counts as verified only when the
/// observable state (app, window, URL, or focus) actually moved away from the pre-step state.
fn return_outcome_unverified(before: &WorldState, after: &WorldState) -> bool {
    before.frontmost_app.is_empty()
        || after.frontmost_app.is_empty()
        || (before.frontmost_app == after.frontmost_app
            && before.window_title == after.window_title
            && before.page_url == after.page_url
            && before.focused_role == after.focused_role
            && before.focused_value == after.focused_value)
}

/// Initial pause before the first post-step observation (lets fast UI updates land).
const SETTLE_FIRST_POLL: Duration = Duration::from_millis(30);
/// Poll cadence while waiting for a launch/navigation to change observable state.
const SETTLE_POLL_INTERVAL: Duration = Duration::from_millis(40);
/// Single fixed settle delay after a coordinate pointer drag or stroke before observing once.
const DRAG_SETTLE_DELAY: Duration = Duration::from_millis(120);

/// Short pause between back-to-back keyboard-only steps in a warm SWM skill replay.
/// Keystrokes are queued in order by the target app, so no full settle or fresh desktop
/// observation is needed between e.g. `Cmd+K`, `TypeText`, `Cmd+F`.
const SWM_KEYSTEP_DELAY: Duration = Duration::from_millis(35);

/// Snappy micro-settle pause between consecutive in-app sub-steps inside a single planned batch
/// (e.g. `Click` input -> `TypeText` -> `Click` Submit). Avoids burning the full 150 ms settle
/// and redundant full AX+screenshot observations while letting focus and input events land.
const INTRA_BATCH_MICRO_SETTLE: Duration = Duration::from_millis(50);

/// Returns `true` when the current observed [`WorldState`] contains or focuses a password or
/// secure text field (e.g. `AXSecureTextField`, `val="[redacted]"`, or any control/dialog
/// matching [`SafetyGate::is_sensitive_field_label`]). Used to ensure intra-batch micro-settle
/// never skips a fresh full `observe()` before typing or pasting into a password field.
fn world_has_sensitive_or_password_field(state: &WorldState) -> bool {
    if state
        .focused_role
        .as_deref()
        .is_some_and(SafetyGate::is_sensitive_field_label)
    {
        return true;
    }
    if state
        .dialog_text
        .as_deref()
        .is_some_and(SafetyGate::is_sensitive_field_label)
    {
        return true;
    }
    state.visible_controls.iter().any(|ctrl| {
        ctrl.contains("val=\"[redacted]\"") || SafetyGate::is_sensitive_field_label(ctrl)
    })
}

fn is_intra_batch_fast_step(step: &ActionStep) -> bool {
    if waits_for_desktop_change(step) || is_observation_only_step(step) {
        return false;
    }
    matches!(
        step.kind,
        ActionKind::Click
            | ActionKind::TypeText
            | ActionKind::MenuAction
            | ActionKind::DialogResponse
            | ActionKind::KeyCombo
    )
}

fn is_keyboard_only_step(step: &ActionStep) -> bool {
    matches!(step.kind, ActionKind::TypeText)
        || (step.kind == ActionKind::KeyCombo
            && !is_submit_key_target(&step.target)
            && !is_observation_only_step(step)
            && !step.target.trim().starts_with("__cue_scroll__:"))
}

/// Whether `step` can follow a keyboard step without waiting for the UI to settle:
/// typing or any key chord, including a final `Return`/`Enter` submit (keystrokes are
/// queued in order by the target app).
fn is_keyboard_chain_step(step: &ActionStep) -> bool {
    matches!(step.kind, ActionKind::TypeText | ActionKind::KeyCombo)
}

/// Decides whether (and how long) an SWM-Lite skill step must settle/observe afterward.
///
/// - Launches (`OpenApp`), navigations (`OpenUrl`), and submits (`Return`/`Enter`) always
///   wait for the desktop transition and return the freshly observed state so the next
///   step or the fail-closed verifier sees the real frontmost app / URL.
/// - The final inert step (a click/type/key that completes the skill) skips the trailing
///   settle + observation entirely because its outcome is already verified by execution.
/// - Back-to-back keyboard steps use a tiny pause instead of a full 150 ms settle.
async fn swm_settle_after_step<E: StepExecutor>(
    executor: &E,
    step: &ActionStep,
    next: Option<&ActionStep>,
    before: &WorldState,
) -> Result<WorldState, OrchestratorError> {
    let is_submit = step.kind == ActionKind::KeyCombo && is_submit_key_target(&step.target);
    if matches!(step.kind, ActionKind::OpenApp | ActionKind::OpenUrl) || is_submit {
        // Match the original SWM settle contract: submits always return a full observation;
        // launches/navigations only upgrade the light poll to a full observe on executors
        // that cannot do light observation at all.
        let full_final_observe = is_submit || !executor.uses_light_observe();
        return observe_settled_with_mode(executor, step, before, full_final_observe).await;
    }
    let Some(next) = next else {
        return Ok(before.clone());
    };
    if is_keyboard_only_step(step) && is_keyboard_chain_step(next) {
        tokio::time::sleep(SWM_KEYSTEP_DELAY).await;
        return Ok(before.clone());
    }
    observe_settled_with_mode(executor, step, before, false).await
}

/// Waits for `step` to settle, then captures the new [`WorldState`].
///
/// Plain in-app steps wait [`settle_delay`] and observe once. Launch/navigation steps
/// poll until `OpenApp`'s target app is frontmost or the frontmost app, window title,
/// or page URL changes (or the settle bound elapses), which makes warm app launches
/// return immediately while still tolerating cold launches.
async fn observe_settled<E: StepExecutor>(
    executor: &E,
    step: &ActionStep,
    before: &WorldState,
) -> Result<WorldState, OrchestratorError> {
    observe_settled_with_mode(executor, step, before, true).await
}

async fn observe_settled_with_mode<E: StepExecutor>(
    executor: &E,
    step: &ActionStep,
    before: &WorldState,
    full_final_observe: bool,
) -> Result<WorldState, OrchestratorError> {
    let light_poll = executor.uses_light_observe();
    if is_wait_seconds_step(step) {
        // The timed wait already slept for the requested duration; capture a single fresh
        // observation immediately with no extra settle sleep or polling loop.
        return if !full_final_observe && light_poll {
            let light = executor.observe_light().await?;
            Ok(merge_light_observation(before, &light))
        } else {
            executor.observe().await
        };
    }
    if !waits_for_desktop_change(step) {
        // In-app clicks and coordinate drags/strokes wait one brief fixed settle delay and
        // capture a single observation instead of polling accessibility APIs in a loop.
        let delay = settle_delay(step);
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        return if !full_final_observe && light_poll {
            let light = executor.observe_light().await?;
            Ok(merge_light_observation(before, &light))
        } else {
            executor.observe().await
        };
    }
    let is_submit = step.kind == ActionKind::KeyCombo && is_submit_key_target(&step.target);
    let bound = if is_submit && before.page_url.is_empty() {
        // Native non-browser apps (e.g. Calculator, dialogs) rarely change window title or URL
        // on Return; cap polling at 200 ms instead of burning the full 800 ms browser-navigation
        // budget while still giving fast UI transitions time to land.
        Duration::from_millis(200)
    } else {
        settle_delay(step)
    };
    if is_submit && full_final_observe {
        // Submit-first settle: most `Return` presses are followed by a control/focus/value
        // change (results list, next spreadsheet cell, cleared input) rather than a URL change.
        // Take one complete observation after a short beat and return immediately if anything
        // observable moved; otherwise keep polling the cheap light probe for a late navigation
        // until the bound elapses, then take one final fresh full observation.
        let deadline = Instant::now() + bound;
        tokio::time::sleep(SETTLE_FIRST_POLL).await;
        let full = executor.observe().await?;
        if world_observation_changed(before, &full) || !light_poll {
            return Ok(full);
        }
        loop {
            let now = Instant::now();
            if now >= deadline {
                return executor.observe().await;
            }
            let remaining = deadline.saturating_duration_since(now);
            tokio::time::sleep(remaining.min(SETTLE_POLL_INTERVAL)).await;
            let observed = executor.observe_light().await?;
            if launch_state_changed(before, &observed) {
                return executor.observe().await;
            }
        }
    }
    let deadline = Instant::now() + bound;
    tokio::time::sleep(SETTLE_FIRST_POLL).await;
    loop {
        let observed = if light_poll {
            executor.observe_light().await?
        } else {
            executor.observe().await?
        };
        let settled = if step.kind == ActionKind::OpenApp {
            open_app_target_reached(step, &observed)
                || (step
                    .target
                    .trim()
                    .to_ascii_lowercase()
                    .starts_with("folder:")
                    && before.frontmost_app != observed.frontmost_app)
        } else {
            launch_state_changed(before, &observed)
        };
        if settled {
            return if light_poll && full_final_observe {
                executor.observe().await
            } else {
                Ok(observed)
            };
        }
        let now = Instant::now();
        if now >= deadline {
            return if light_poll && full_final_observe {
                executor.observe().await
            } else {
                Ok(observed)
            };
        }
        let remaining = deadline.saturating_duration_since(now);
        tokio::time::sleep(remaining.min(SETTLE_POLL_INTERVAL)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use crate::safety::ActionKind;
    use crate::swm::{Skill, StatePredicate};

    struct MockExecutor {
        state: WorldState,
        executed: Mutex<Vec<ActionStep>>,
    }

    impl MockExecutor {
        fn new(state: WorldState) -> Self {
            Self {
                state,
                executed: Mutex::new(Vec::new()),
            }
        }

        fn executed_count(&self) -> usize {
            self.executed.lock().unwrap().len()
        }
    }

    impl StepExecutor for MockExecutor {
        fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
            let state = self.state.clone();
            Box::pin(async move { Ok(state) })
        }

        fn execute_step(
            &self,
            step: &ActionStep,
        ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
            self.executed.lock().unwrap().push(step.clone());
            let target = step.target.clone();
            Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
        }
    }

    struct MockConfirmer {
        approve: bool,
        calls: AtomicUsize,
        saw_checkout_safeguard: Mutex<bool>,
    }

    impl MockConfirmer {
        fn approving() -> Self {
            Self {
                approve: true,
                calls: AtomicUsize::new(0),
                saw_checkout_safeguard: Mutex::new(false),
            }
        }

        fn denying() -> Self {
            Self {
                approve: false,
                calls: AtomicUsize::new(0),
                saw_checkout_safeguard: Mutex::new(false),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl ConfirmationHandler for MockConfirmer {
        fn confirm(
            &self,
            _step: &ActionStep,
            risk: &SafetyRisk,
        ) -> BoxFuture<'_, ConfirmationResponse> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if risk.is_absolute_checkout_safeguard {
                *self.saw_checkout_safeguard.lock().unwrap() = true;
            }
            let approve = self.approve;
            Box::pin(async move {
                if approve {
                    ConfirmationResponse::Approved
                } else {
                    ConfirmationResponse::Denied {
                        reason: Some("User clicked Cancel".into()),
                    }
                }
            })
        }
    }

    struct MockPlanner {
        plans: Mutex<VecDeque<PlannerOutput>>,
        calls: AtomicUsize,
    }

    impl MockPlanner {
        fn new(plans: Vec<PlannerOutput>) -> Self {
            Self {
                plans: Mutex::new(VecDeque::from(plans)),
                calls: AtomicUsize::new(0),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl ActionPlanner for MockPlanner {
        fn next_plan<'a>(
            &'a self,
            _goal: &'a str,
            _state: &'a WorldState,
            _history: &'a [StepRecord],
        ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let next = self.plans.lock().unwrap().pop_front();
            Box::pin(async move {
                next.ok_or_else(|| OrchestratorError::PlannerError("no more mock plans".into()))
            })
        }
    }

    fn default_world() -> WorldState {
        WorldState {
            frontmost_app: "Safari".into(),
            window_title: "Example".into(),
            page_host: "example.com".into(),
            page_url: "https://example.com".into(),
            dialog_text: None,
            visible_controls: vec!["Search".into()],
            ..Default::default()
        }
    }

    #[test]
    fn app_launch_steps_wait_longer_than_in_app_clicks_before_observing() {
        let click = ActionStep::new(ActionKind::Click, "1");
        let open_app = ActionStep::new(ActionKind::OpenApp, "Calculator");
        let open_url = ActionStep::new(ActionKind::OpenUrl, "https://wikipedia.org");
        let submit = ActionStep::new(ActionKind::KeyCombo, "Return");
        assert!(settle_delay(&open_app) > settle_delay(&click));
        assert_eq!(settle_delay(&open_url), settle_delay(&open_app));
        assert!(settle_delay(&submit) > settle_delay(&click));
        assert!(settle_delay(&submit) < settle_delay(&open_app));
    }

    #[tokio::test]
    async fn failed_step_reobserves_and_recovers_via_replanning() {
        struct FailOnceExecutor {
            failed_once: AtomicBool,
            executed: Mutex<Vec<String>>,
        }
        impl StepExecutor for FailOnceExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                Box::pin(async { Ok(default_world()) })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.executed.lock().unwrap().push(step.target.clone());
                if step.target == "Wrong" && !self.failed_once.swap(true, Ordering::SeqCst) {
                    return Box::pin(async { Ok(StepOutput::failed("control missing")) });
                }
                Box::pin(async { Ok(StepOutput::ok("ok")) })
            }
        }
        let planner = MockPlanner::new(vec![
            // Turn 1: first step fails; the dependent second step must be dropped.
            PlannerOutput::Steps {
                steps: vec![
                    ActionStep::new(ActionKind::Click, "Wrong"),
                    ActionStep::new(ActionKind::Click, "Dependent"),
                ],
                usage: None,
            },
            // Turn 2: planner sees the failure and recovers with a different control.
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, "Right")],
                usage: None,
            },
            PlannerOutput::Done {
                summary: "recovered".into(),
                usage: None,
            },
        ]);
        let executor = FailOnceExecutor {
            failed_once: AtomicBool::new(false),
            executed: Mutex::new(Vec::new()),
        };
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::default(),
            executor,
            MockConfirmer::approving(),
            planner,
        );
        let res = orch.run_goal("search").await.unwrap();
        assert_eq!(res.summary, "recovered");
        assert_eq!(res.steps_executed, 1);
        assert_eq!(orch.planner.call_count(), 3);
        assert_eq!(
            *orch.executor.executed.lock().unwrap(),
            vec!["Wrong".to_string(), "Right".to_string()],
            "dependent batch steps must be dropped and the planner must get a recovery turn"
        );
        let failed_records = res
            .history
            .iter()
            .filter(|r| matches!(&r.outcome, StepOutcome::Executed(o) if !o.succeeded))
            .count();
        assert_eq!(
            failed_records, 1,
            "failed step must stay in the audit history"
        );
        assert_eq!(orch.pose(), CuePose::Done);
    }

    #[tokio::test]
    async fn repeated_failed_steps_abort_after_failure_budget() {
        struct FailingExecutor;
        impl StepExecutor for FailingExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                Box::pin(async { Ok(default_world()) })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::failed("control missing")) })
            }
        }
        let planner = MockPlanner::new(vec![
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, "Search")],
                usage: None,
            },
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, "Search")],
                usage: None,
            },
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, "Search")],
                usage: None,
            },
            PlannerOutput::Done {
                summary: "incorrect".into(),
                usage: None,
            },
        ]);
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::default(),
            FailingExecutor,
            MockConfirmer::approving(),
            planner,
        );
        assert!(matches!(
            orch.run_goal("search").await,
            Err(OrchestratorError::ExecutorError(_))
        ));
        // Default budget: 2 tolerated consecutive failures, abort on the 3rd.
        assert_eq!(orch.planner.call_count(), 3);
        assert_eq!(orch.pose(), CuePose::Error);

        // A custom zero budget preserves the strict single-attempt behavior.
        let planner = MockPlanner::new(vec![PlannerOutput::Steps {
            steps: vec![ActionStep::new(ActionKind::Click, "Search")],
            usage: None,
        }]);
        let mut strict = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::default(),
            FailingExecutor,
            MockConfirmer::approving(),
            planner,
        )
        .with_recovery_config(RecoveryConfig {
            max_consecutive_step_failures: 0,
            ..Default::default()
        });
        assert!(matches!(
            strict.run_goal("search").await,
            Err(OrchestratorError::ExecutorError(_))
        ));
        assert_eq!(strict.planner.call_count(), 1);
    }

    #[tokio::test]
    async fn safe_multi_step_goal_completes_cleanly() {
        let executor = MockExecutor::new(default_world());
        let confirmer = MockConfirmer::approving();
        let planner = MockPlanner::new(vec![
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, "Search").with_label("Search")],
                usage: Some(("openai/gpt-4o-mini".into(), TokenUsage::new(1000, 200))),
            },
            PlannerOutput::Done {
                summary: "Search opened".into(),
                usage: None,
            },
        ]);

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::default(),
            executor,
            confirmer,
            planner,
        );

        let res = orch.run_goal("Click search").await.unwrap();
        assert_eq!(res.final_pose, CuePose::Done);
        assert!(!res.used_swm_fast_path);
        assert_eq!(res.steps_executed, 1);
        assert_eq!(orch.confirmer.call_count(), 0);
        assert!(orch.spending().spent_today_usd() > 0.0);
        assert_eq!(
            res.pose_transitions,
            vec![
                CuePose::Resting,
                CuePose::Thinking,
                CuePose::Acting,
                CuePose::Thinking,
                CuePose::Done,
            ]
        );
    }

    #[tokio::test]
    async fn live_dangerously_bypasses_routine_shell_but_enforces_absolute_checkout() {
        let dangerous = AppSettings {
            confirm_risky_actions: false,
            live_dangerously: true,
            ..AppSettings::default()
        };

        // 1. Routine risky shell command is bypassed in live_dangerously mode
        let mut orch_shell = Orchestrator::new(
            dangerous.clone(),
            SpendingGuard::default(),
            WorldModel::default(),
            MockExecutor::new(default_world()),
            MockConfirmer::denying(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::RunShell, "echo hello")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Ran echo".into(),
                    usage: None,
                },
            ]),
        );
        let res = orch_shell.run_goal("Say hello in shell").await.unwrap();
        assert_eq!(res.steps_executed, 1);
        assert_eq!(orch_shell.confirmer.call_count(), 0);

        // 2. Absolute checkout safeguard STILL requires confirmation and blocks if denied
        let mut orch_checkout = Orchestrator::new(
            dangerous,
            SpendingGuard::default(),
            WorldModel::default(),
            MockExecutor::new(default_world()),
            MockConfirmer::denying(),
            MockPlanner::new(vec![PlannerOutput::Steps {
                steps: vec![
                    ActionStep::new(ActionKind::Click, "Place Order").with_label("Place Order"),
                ],
                usage: None,
            }]),
        );
        let err = orch_checkout.run_goal("Buy item").await.unwrap_err();
        assert!(matches!(err, OrchestratorError::UserDenied { .. }));
        assert_eq!(orch_checkout.confirmer.call_count(), 1);
        assert!(
            *orch_checkout
                .confirmer
                .saw_checkout_safeguard
                .lock()
                .unwrap()
        );
        assert_eq!(orch_checkout.executor.executed_count(), 0);
        assert_eq!(orch_checkout.pose(), CuePose::Error);
    }

    #[tokio::test]
    async fn hard_blocked_action_refused_without_confirmation_or_execution() {
        let mut orch = Orchestrator::new(
            AppSettings {
                confirm_risky_actions: false,
                live_dangerously: true,
                ..AppSettings::default()
            },
            SpendingGuard::default(),
            WorldModel::default(),
            MockExecutor::new(default_world()),
            MockConfirmer::approving(),
            MockPlanner::new(vec![PlannerOutput::Steps {
                steps: vec![ActionStep::new(
                    ActionKind::RunShell,
                    "security find-generic-password -w",
                )],
                usage: None,
            }]),
        );

        let err = orch.run_goal("Dump keychain").await.unwrap_err();
        assert!(matches!(err, OrchestratorError::HardBlocked { .. }));
        assert_eq!(orch.confirmer.call_count(), 0);
        assert_eq!(orch.executor.executed_count(), 0);
        assert_eq!(orch.pose(), CuePose::Error);
    }

    #[tokio::test]
    async fn spending_guard_blocks_before_calling_planner() {
        let guard = SpendingGuard::new(Some(0.001)).unwrap();
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            guard,
            WorldModel::default(),
            MockExecutor::new(default_world()),
            MockConfirmer::approving(),
            MockPlanner::new(vec![PlannerOutput::Done {
                summary: "Should not run".into(),
                usage: None,
            }]),
        )
        .with_config(OrchestratorConfig {
            max_steps: 5,
            estimated_step_cost_usd: 0.05,
        });

        let err = orch.run_goal("Do anything").await.unwrap_err();
        assert!(matches!(err, OrchestratorError::SpendingCapExceeded(_)));
        assert_eq!(orch.planner.call_count(), 0);
        assert_eq!(orch.pose(), CuePose::Error);
    }

    #[tokio::test]
    async fn swm_fast_path_skips_llm_when_safe_and_enforces_checkout_when_risky() {
        let mut model = WorldModel::new();
        model.set_enabled(true);
        model.register_skill(Skill {
            id: "click-search".into(),
            name: "Click Search".into(),
            intent_patterns: vec!["click search".into()],
            precondition: StatePredicate {
                app_contains: Some("Safari".into()),
                ..Default::default()
            },
            steps: vec![ActionStep::new(ActionKind::Click, "Search").with_label("Search")],
            confidence: 0.98,
            verified_runs: 4,
            failed_runs: 0,
        });

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            model,
            MockExecutor::new(default_world()),
            MockConfirmer::approving(),
            MockPlanner::new(vec![]),
        );

        let res = orch.run_goal("click search").await.unwrap();
        assert!(res.used_swm_fast_path);
        assert_eq!(res.steps_executed, 1);
        assert_eq!(orch.planner.call_count(), 0);
        assert_eq!(res.final_pose, CuePose::Done);
    }
    #[tokio::test]
    async fn failed_skill_never_routes_to_planner() {
        struct FailedExecutor;
        impl StepExecutor for FailedExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                Box::pin(async { Ok(WorldState::default()) })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::failed("uncertain")) })
            }
        }
        let mut model = WorldModel::new();
        model.set_enabled(true);
        model.register_skill(Skill {
            id: "test".into(),
            name: "test".into(),
            intent_patterns: vec!["click search".into()],
            precondition: StatePredicate::default(),
            steps: vec![ActionStep::new(ActionKind::Click, "Search")],
            confidence: 0.98,
            verified_runs: 1,
            failed_runs: 0,
        });
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            model,
            FailedExecutor,
            MockConfirmer::approving(),
            MockPlanner::new(vec![]),
        );
        assert!(matches!(
            orch.run_goal("click search").await,
            Err(OrchestratorError::ExecutorError(_))
        ));
        assert_eq!(orch.planner.call_count(), 0);
    }
    #[tokio::test]
    async fn unchanged_return_is_unverified_and_stops() {
        let mut model = WorldModel::new();
        model.register_skill(Skill {
            id: "return".into(),
            name: "return".into(),
            intent_patterns: vec!["submit search".into()],
            precondition: StatePredicate::default(),
            steps: vec![ActionStep::new(ActionKind::KeyCombo, "return")],
            confidence: 0.99,
            verified_runs: 1,
            failed_runs: 0,
        });
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            model,
            MockExecutor::new(default_world()),
            MockConfirmer::approving(),
            MockPlanner::new(vec![]),
        );
        assert!(matches!(
            orch.run_goal("submit search").await,
            Err(OrchestratorError::ExecutorError(_))
        ));
        assert_eq!(orch.planner.call_count(), 0);
    }

    #[tokio::test]
    async fn swm_path_waits_for_launched_app_before_next_step() {
        struct LaunchSettlingExecutor {
            initial: WorldState,
            launched: WorldState,
            opened: AtomicBool,
            post_open_observes: AtomicUsize,
            last_observed: Mutex<WorldState>,
            executed: Mutex<Vec<ActionStep>>,
        }

        impl LaunchSettlingExecutor {
            fn new(initial: WorldState, launched: WorldState) -> Self {
                Self {
                    last_observed: Mutex::new(initial.clone()),
                    initial,
                    launched,
                    opened: AtomicBool::new(false),
                    post_open_observes: AtomicUsize::new(0),
                    executed: Mutex::new(Vec::new()),
                }
            }
        }

        impl StepExecutor for LaunchSettlingExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let state = if !self.opened.load(Ordering::SeqCst) {
                    self.initial.clone()
                } else {
                    let n = self.post_open_observes.fetch_add(1, Ordering::SeqCst);
                    // The first observe after OpenApp still reports the old app: the launch
                    // is in flight. A later observe reports the launched app.
                    if n == 0 {
                        self.initial.clone()
                    } else {
                        self.launched.clone()
                    }
                };
                *self.last_observed.lock().unwrap() = state.clone();
                Box::pin(async move { Ok(state) })
            }

            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.executed.lock().unwrap().push(step.clone());
                if step.kind == ActionKind::OpenApp {
                    self.opened.store(true, Ordering::SeqCst);
                    return Box::pin(async { Ok(StepOutput::ok("Opened Calculator")) });
                }
                let frontmost = self.last_observed.lock().unwrap().frontmost_app.clone();
                Box::pin(async move {
                    if frontmost == "Calculator" {
                        Ok(StepOutput::ok("Clicked 1"))
                    } else {
                        Ok(StepOutput::failed(format!(
                            "clicked while {frontmost} was still frontmost"
                        )))
                    }
                })
            }
        }

        let launched = WorldState {
            frontmost_app: "Calculator".into(),
            window_title: "Calculator".into(),
            ..WorldState::default()
        };
        let executor = LaunchSettlingExecutor::new(default_world(), launched);

        let mut model = WorldModel::new();
        model.set_enabled(true);
        model.register_skill(Skill {
            id: "open-calc-one".into(),
            name: "Open Calculator and press 1".into(),
            intent_patterns: vec!["open calculator and press one".into()],
            precondition: StatePredicate::default(),
            steps: vec![
                ActionStep::new(ActionKind::OpenApp, "Calculator"),
                ActionStep::new(ActionKind::Click, "1"),
            ],
            confidence: 0.99,
            verified_runs: 3,
            failed_runs: 0,
        });

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            model,
            executor,
            MockConfirmer::approving(),
            MockPlanner::new(vec![]),
        );

        let result = orch
            .run_goal("open calculator and press one")
            .await
            .unwrap();
        assert!(result.used_swm_fast_path);
        assert_eq!(result.final_pose, CuePose::Done);
        assert_eq!(result.steps_executed, 2);
        assert_eq!(orch.executor.executed.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn swm_observe_failure_decays_skill_and_sets_error_pose() {
        struct ObserveFailAfterOpen {
            opened: AtomicBool,
        }
        impl StepExecutor for ObserveFailAfterOpen {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let opened = self.opened.load(Ordering::SeqCst);
                Box::pin(async move {
                    if opened {
                        Err(OrchestratorError::ExecutorError(
                            "AX snapshot failed".into(),
                        ))
                    } else {
                        Ok(default_world())
                    }
                })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.opened.store(true, Ordering::SeqCst);
                Box::pin(async { Ok(StepOutput::ok("Opened Calculator")) })
            }
        }

        let mut model = WorldModel::new();
        model.set_enabled(true);
        model.register_skill(Skill {
            id: "open-calc".into(),
            name: "Open Calculator".into(),
            intent_patterns: vec!["open calculator".into()],
            precondition: StatePredicate::default(),
            steps: vec![ActionStep::new(ActionKind::OpenApp, "Calculator")],
            confidence: 0.99,
            verified_runs: 2,
            failed_runs: 0,
        });

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            model,
            ObserveFailAfterOpen {
                opened: AtomicBool::new(false),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![]),
        );

        let err = orch.run_goal("open calculator").await.unwrap_err();
        assert!(matches!(err, OrchestratorError::ExecutorError(_)));
        assert_eq!(orch.pose(), CuePose::Error);
        let skill = &orch.world_model().skills()[0];
        assert_eq!(skill.failed_runs, 1);
        assert!(skill.confidence < 0.9);
    }

    #[tokio::test]
    async fn swm_path_respects_max_steps_limit() {
        let executor = MockExecutor::new(default_world());
        let mut model = WorldModel::new();
        model.set_enabled(true);
        model.register_skill(Skill {
            id: "click-three".into(),
            name: "Click three buttons".into(),
            intent_patterns: vec!["click three".into()],
            precondition: StatePredicate::default(),
            steps: vec![
                ActionStep::new(ActionKind::Click, "A"),
                ActionStep::new(ActionKind::Click, "B"),
                ActionStep::new(ActionKind::Click, "C"),
            ],
            confidence: 0.99,
            verified_runs: 3,
            failed_runs: 0,
        });
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            model,
            executor,
            MockConfirmer::approving(),
            MockPlanner::new(vec![]),
        )
        .with_config(OrchestratorConfig {
            max_steps: 2,
            estimated_step_cost_usd: 0.01,
        });

        let err = orch.run_goal("click three").await.unwrap_err();
        assert!(matches!(err, OrchestratorError::MaxStepsExceeded(2)));
        assert_eq!(orch.executor.executed_count(), 2);
        assert_eq!(orch.pose(), CuePose::Error);
        assert_eq!(orch.world_model().skills()[0].failed_runs, 1);
    }

    #[tokio::test]
    async fn observe_settled_polls_launches_until_state_changes() {
        struct FlipExecutor {
            calls: AtomicUsize,
            states: Vec<WorldState>,
        }
        impl StepExecutor for FlipExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let idx = self.calls.fetch_add(1, Ordering::SeqCst);
                let state = self.states[idx.min(self.states.len() - 1)].clone();
                Box::pin(async move { Ok(state) })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::ok("ok")) })
            }
        }

        let safari = default_world();
        let calculator = WorldState {
            frontmost_app: "Calculator".into(),
            window_title: "Calculator".into(),
            ..WorldState::default()
        };
        let launch_executor = FlipExecutor {
            calls: AtomicUsize::new(0),
            states: vec![safari.clone(), safari.clone(), calculator.clone()],
        };
        let open_app = ActionStep::new(ActionKind::OpenApp, "Calculator");
        let started = std::time::Instant::now();
        let observed = observe_settled(&launch_executor, &open_app, &safari)
            .await
            .unwrap();
        assert_eq!(observed.frontmost_app, "Calculator");
        assert_eq!(launch_executor.calls.load(Ordering::SeqCst), 3);
        assert!(
            started.elapsed() < std::time::Duration::from_millis(1500),
            "polling should return as soon as the state changes"
        );

        // Plain clicks do not poll: exactly one observe after the fixed settle delay.
        let click_executor = FlipExecutor {
            calls: AtomicUsize::new(0),
            states: vec![safari.clone()],
        };
        let click = ActionStep::new(ActionKind::Click, "Search");
        let observed = observe_settled(&click_executor, &click, &safari)
            .await
            .unwrap();
        assert_eq!(observed.frontmost_app, "Safari");
        assert_eq!(click_executor.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn executor_failure_is_recorded_in_history() {
        struct ErroringExecutor;
        impl StepExecutor for ErroringExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                Box::pin(async { Ok(default_world()) })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Err(OrchestratorError::ExecutorError("backend exploded".into())) })
            }
        }

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::default(),
            ErroringExecutor,
            MockConfirmer::approving(),
            MockPlanner::new(vec![]),
        );
        let state = default_world();
        let mut history = Vec::new();
        let mut poses = vec![CuePose::Resting];
        let err = orch
            .execute_step_guarded(
                &ActionStep::new(ActionKind::Click, "Search"),
                &state,
                &mut history,
                &mut poses,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, OrchestratorError::ExecutorError(ref m) if m.contains("backend exploded"))
        );
        assert_eq!(history.len(), 1);
        match &history[0].outcome {
            StepOutcome::Executed(out) => {
                assert!(!out.succeeded);
                assert!(out.summary.contains("backend exploded"));
            }
            other => panic!("expected failed Executed record, got {other:?}"),
        }
        assert!(poses.contains(&CuePose::Acting));
    }

    #[tokio::test]
    async fn observe_settled_early_exits_open_app_when_already_frontmost() {
        struct CountingExecutor {
            state: WorldState,
            observes: AtomicUsize,
        }
        impl StepExecutor for CountingExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.observes.fetch_add(1, Ordering::SeqCst);
                let state = self.state.clone();
                Box::pin(async move { Ok(state) })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::ok("ok")) })
            }
        }

        let discord = WorldState {
            frontmost_app: "Discord".into(),
            window_title: "Discord".into(),
            ..WorldState::default()
        };
        let executor = CountingExecutor {
            state: discord.clone(),
            observes: AtomicUsize::new(0),
        };
        let step = ActionStep::new(ActionKind::OpenApp, "Discord");
        let started = std::time::Instant::now();
        let observed = observe_settled(&executor, &step, &discord).await.unwrap();
        let elapsed = started.elapsed();

        assert_eq!(observed.frontmost_app, "Discord");
        assert_eq!(
            executor.observes.load(Ordering::SeqCst),
            1,
            "OpenApp must early-exit on the very first poll when target app is already frontmost"
        );
        assert!(
            elapsed < Duration::from_millis(250),
            "OpenApp early-exit took {elapsed:?}, expected <250ms instead of 4000ms cap"
        );
    }

    #[test]
    fn settle_timing_constants_and_app_matching_are_tightened() {
        assert_eq!(SETTLE_FIRST_POLL, Duration::from_millis(30));
        assert_eq!(SETTLE_POLL_INTERVAL, Duration::from_millis(40));
        assert_eq!(
            settle_delay(&ActionStep::new(ActionKind::Click, "Send")),
            Duration::from_millis(150)
        );
        assert_eq!(
            settle_delay(&ActionStep::new(ActionKind::TypeText, "hello")),
            Duration::from_millis(150)
        );

        let discord_state = WorldState {
            frontmost_app: "Discord".into(),
            ..WorldState::default()
        };
        assert!(open_app_target_reached(
            &ActionStep::new(ActionKind::OpenApp, "discord.app"),
            &discord_state
        ));
        assert!(!open_app_target_reached(
            &ActionStep::new(ActionKind::OpenApp, "Safari"),
            &discord_state
        ));
        assert!(!open_app_target_reached(
            &ActionStep::new(ActionKind::Click, "Discord"),
            &discord_state
        ));
    }

    #[tokio::test]
    async fn light_observe_skips_full_observe_during_settle_polls_and_batch_steps() {
        struct CountingLightExecutor {
            full_observes: AtomicUsize,
            light_observes: AtomicUsize,
            light_states: Mutex<VecDeque<WorldState>>,
            full_state: WorldState,
        }

        impl StepExecutor for CountingLightExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.full_observes.fetch_add(1, Ordering::SeqCst);
                let state = self.full_state.clone();
                Box::pin(async move { Ok(state) })
            }

            fn uses_light_observe(&self) -> bool {
                true
            }

            fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.light_observes.fetch_add(1, Ordering::SeqCst);
                let state = self
                    .light_states
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| self.full_state.clone());
                Box::pin(async move { Ok(state) })
            }

            fn execute_step(
                &self,
                _step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::ok("ok")) })
            }
        }

        let before = WorldState {
            frontmost_app: "Finder".into(),
            ..WorldState::default()
        };
        let calc = WorldState {
            frontmost_app: "Calculator".into(),
            ..WorldState::default()
        };
        let executor = CountingLightExecutor {
            full_observes: AtomicUsize::new(0),
            light_observes: AtomicUsize::new(0),
            light_states: Mutex::new(VecDeque::from([
                before.clone(),
                before.clone(),
                calc.clone(),
            ])),
            full_state: calc.clone(),
        };

        let observed = observe_settled(
            &executor,
            &ActionStep::new(ActionKind::OpenApp, "Calculator"),
            &before,
        )
        .await
        .unwrap();

        assert_eq!(observed.frontmost_app, "Calculator");
        assert_eq!(
            executor.light_observes.load(Ordering::SeqCst),
            3,
            "settle loop should poll observe_light until target app is frontmost"
        );
        assert_eq!(
            executor.full_observes.load(Ordering::SeqCst),
            1,
            "full observe should run exactly once after settle succeeds"
        );
    }

    #[tokio::test]
    async fn builtin_open_calculator_completes_under_500ms_with_zero_llm_calls_and_verifies_frontmost()
     {
        struct CalculatorLaunchExecutor {
            launched: AtomicBool,
            full_observes: AtomicUsize,
            light_observes: AtomicUsize,
            executed: Mutex<Vec<ActionStep>>,
        }

        impl StepExecutor for CalculatorLaunchExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.full_observes.fetch_add(1, Ordering::SeqCst);
                self.observe_light()
            }

            fn uses_light_observe(&self) -> bool {
                true
            }

            fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.light_observes.fetch_add(1, Ordering::SeqCst);
                let state = if self.launched.load(Ordering::SeqCst) {
                    WorldState {
                        frontmost_app: "Calculator".into(),
                        window_title: "Calculator".into(),
                        ..WorldState::default()
                    }
                } else {
                    WorldState {
                        frontmost_app: "Finder".into(),
                        window_title: "Desktop".into(),
                        ..WorldState::default()
                    }
                };
                Box::pin(async move { Ok(state) })
            }

            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.executed.lock().unwrap().push(step.clone());
                if step.kind == ActionKind::OpenApp
                    && step.target.eq_ignore_ascii_case("Calculator")
                {
                    self.launched.store(true, Ordering::SeqCst);
                }
                Box::pin(async { Ok(StepOutput::ok("Opened Calculator")) })
            }
        }

        let executor = CalculatorLaunchExecutor {
            launched: AtomicBool::new(false),
            full_observes: AtomicUsize::new(0),
            light_observes: AtomicUsize::new(0),
            executed: Mutex::new(Vec::new()),
        };
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            executor,
            MockConfirmer::approving(),
            MockPlanner::new(vec![]),
        );

        let started = Instant::now();
        let res = orch.run_goal("Open Calculator").await.unwrap();
        let elapsed = started.elapsed();

        assert!(res.used_swm_fast_path);
        assert_eq!(res.final_pose, CuePose::Done);
        assert_eq!(res.steps_executed, 1);
        assert_eq!(orch.planner.call_count(), 0, "must make ZERO LLM calls");
        assert_eq!(
            orch.executor.full_observes.load(Ordering::SeqCst),
            0,
            "light-observe SWM fast-path must skip full screenshot observes"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "Open Calculator took {elapsed:?}, expected <500ms"
        );
    }

    #[tokio::test]
    async fn builtin_open_app_fails_closed_if_target_never_becomes_frontmost() {
        // Executor switches frontmost to the WRONG app (e.g. Finder -> Notes instead of
        // Calculator), so observe_settled returns immediately and fail-closed verification
        // rejects the unverified launch without calling the LLM planner.
        struct WrongAppExecutor {
            attempted: AtomicBool,
        }

        impl StepExecutor for WrongAppExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let app = if self.attempted.load(Ordering::SeqCst) {
                    "Notes"
                } else {
                    "Finder"
                };
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: app.into(),
                        window_title: app.into(),
                        ..WorldState::default()
                    })
                })
            }

            fn execute_step(
                &self,
                _step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.attempted.store(true, Ordering::SeqCst);
                Box::pin(async { Ok(StepOutput::ok("launch issued")) })
            }
        }

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            WrongAppExecutor {
                attempted: AtomicBool::new(false),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![PlannerOutput::Done {
                summary: "must not fall back".into(),
                usage: None,
            }]),
        );

        let err = orch.run_goal("Open Calculator").await.unwrap_err();
        assert!(
            matches!(err, OrchestratorError::ExecutorError(ref msg) if msg.contains("frontmost")),
            "expected frontmost verification failure, got {err:?}"
        );
        assert_eq!(orch.pose(), CuePose::Error);
        assert_eq!(orch.planner.call_count(), 0);
    }

    #[tokio::test]
    async fn live_learning_records_llm_run_and_replays_warm_run_with_zero_llm_calls() {
        struct DiscordFlowExecutor {
            state: Mutex<WorldState>,
            executed: Mutex<Vec<ActionStep>>,
        }

        impl DiscordFlowExecutor {
            fn new(initial: WorldState) -> Self {
                Self {
                    state: Mutex::new(initial),
                    executed: Mutex::new(Vec::new()),
                }
            }
        }

        impl StepExecutor for DiscordFlowExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let s = self.state.lock().unwrap().clone();
                Box::pin(async move { Ok(s) })
            }

            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.executed.lock().unwrap().push(step.clone());
                let mut s = self.state.lock().unwrap();
                match step.kind {
                    ActionKind::OpenApp => {
                        s.frontmost_app = step.target.clone();
                        s.window_title = step.target.clone();
                    }
                    ActionKind::KeyCombo if step.target.eq_ignore_ascii_case("return") => {
                        s.window_title = "#san-tics - Discord".into();
                    }
                    _ => {}
                }
                Box::pin(async { Ok(StepOutput::ok("ok")) })
            }
        }

        let finder = WorldState {
            frontmost_app: "Finder".into(),
            window_title: "Desktop".into(),
            ..WorldState::default()
        };
        let executor = DiscordFlowExecutor::new(finder);
        let planner = MockPlanner::new(vec![
            PlannerOutput::Steps {
                steps: vec![
                    ActionStep::new(ActionKind::OpenApp, "Discord"),
                    ActionStep::new(ActionKind::KeyCombo, "cmd+k"),
                    ActionStep::new(ActionKind::TypeText, "san-tics"),
                    ActionStep::new(ActionKind::KeyCombo, "return"),
                ],
                usage: Some(("openai/gpt-4o-mini".into(), TokenUsage::new(500, 100))),
            },
            PlannerOutput::Done {
                summary: "Navigated to #san-tics in Discord".into(),
                usage: None,
            },
        ]);

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            executor,
            MockConfirmer::approving(),
            planner,
        );

        // Run #1 (cold): multi-step goal must NOT match builtin.open_app; uses LLM planner
        // and records a learned skill in WorldModel.
        let cold = orch
            .run_goal("open discord and go to #san-tics")
            .await
            .unwrap();
        assert!(!cold.used_swm_fast_path);
        assert_eq!(cold.steps_executed, 4);
        assert_eq!(orch.planner.call_count(), 2);
        assert!(orch.world_model().is_dirty());
        assert_eq!(orch.world_model().skills().len(), 1);
        assert!(orch.world_model_mut().take_dirty());

        // Switch starting app to Safari to verify wildcard precondition on OpenApp-starting skill.
        *orch.executor.state.lock().unwrap() = default_world();

        // Run #2 (warm): replays learned skill with ZERO LLM calls!
        let warm = orch
            .run_goal("Open Discord and go to #san-tics")
            .await
            .unwrap();
        assert!(warm.used_swm_fast_path);
        assert_eq!(warm.final_pose, CuePose::Done);
        assert_eq!(warm.steps_executed, 4);
        assert_eq!(
            orch.planner.call_count(),
            2,
            "warm run must make ZERO additional LLM calls"
        );
        assert_eq!(orch.world_model().skills()[0].verified_runs, 2);
        assert!(orch.world_model().is_dirty());
    }

    struct RecordingStepPlanner {
        total_step_turns: usize,
        seen_histories: Mutex<Vec<Vec<StepRecord>>>,
        turn_times_us: Mutex<Vec<u128>>,
        last_turn_mark: Mutex<Option<Instant>>,
    }

    impl RecordingStepPlanner {
        fn new(total_step_turns: usize) -> Self {
            Self {
                total_step_turns,
                seen_histories: Mutex::new(Vec::new()),
                turn_times_us: Mutex::new(Vec::new()),
                last_turn_mark: Mutex::new(None),
            }
        }
    }

    impl ActionPlanner for RecordingStepPlanner {
        fn next_plan<'a>(
            &'a self,
            _goal: &'a str,
            _state: &'a WorldState,
            history: &'a [StepRecord],
        ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
            let now = Instant::now();
            if let Some(prev) = self.last_turn_mark.lock().unwrap().replace(now) {
                self.turn_times_us
                    .lock()
                    .unwrap()
                    .push(now.duration_since(prev).as_micros());
            }
            let mut seen = self.seen_histories.lock().unwrap();
            let turn_idx = seen.len() + 1;
            seen.push(history.to_vec());
            let out = if turn_idx <= self.total_step_turns {
                PlannerOutput::Steps {
                    steps: vec![
                        ActionStep::new(ActionKind::Click, format!("step-{turn_idx}"))
                            .with_label(format!("fact-{turn_idx}")),
                    ],
                    usage: None,
                }
            } else {
                PlannerOutput::Done {
                    summary: format!("Finished {} steps", self.total_step_turns),
                    usage: None,
                }
            };
            Box::pin(async move { Ok(out) })
        }
    }

    #[tokio::test]
    async fn short_six_turn_run_pays_zero_compaction_overhead() {
        let executor = MockExecutor::new(default_world());
        let planner = RecordingStepPlanner::new(5); // 5 step turns + 1 done turn = 6 turns total
        let standby_calls = Arc::new(AtomicUsize::new(0));
        let standby_counter = Arc::clone(&standby_calls);

        let mut world_model = WorldModel::new();
        world_model.set_enabled(false);

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            world_model,
            executor,
            MockConfirmer::approving(),
            planner,
        )
        .with_standby_prewarmer(Arc::new(move || {
            let c = Arc::clone(&standby_counter);
            Box::pin(async move {
                c.fetch_add(1, Ordering::SeqCst);
            })
        }));

        let res = orch.run_goal("short 6-turn task").await.unwrap();
        assert_eq!(res.steps_executed, 5);
        assert_eq!(res.history.len(), 5);

        let metrics = orch.compaction_metrics();
        assert_eq!(metrics.background_spawns, 0);
        assert_eq!(metrics.standby_prewarms, 0);
        assert_eq!(metrics.compaction_swaps, 0);
        assert_eq!(metrics.last_swap_latency_us, None);
        assert_eq!(standby_calls.load(Ordering::SeqCst), 0);

        // No digest record was ever injected on turns 1..=6.
        let seen = orch.planner.seen_histories.lock().unwrap();
        assert_eq!(seen.len(), 6);
        assert!(
            seen.iter()
                .all(|h| h.iter().all(|r| r.step.target != CONTEXT_DIGEST_TARGET))
        );
    }

    #[tokio::test]
    async fn background_pre_compaction_swaps_at_turn_ten_in_under_1ms_and_preserves_early_facts_and_deltas()
     {
        let executor = MockExecutor::new(default_world());
        // 10 step turns + 1 final Done turn = 11 planning turns total.
        let planner = RecordingStepPlanner::new(10);
        let standby_calls = Arc::new(AtomicUsize::new(0));
        let standby_counter = Arc::clone(&standby_calls);

        let mut world_model = WorldModel::new();
        world_model.set_enabled(false);

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            world_model,
            executor,
            MockConfirmer::approving(),
            planner,
        )
        .with_config(OrchestratorConfig {
            max_steps: 20,
            estimated_step_cost_usd: 0.0,
        })
        .with_standby_prewarmer(Arc::new(move || {
            let c = Arc::clone(&standby_counter);
            Box::pin(async move {
                c.fetch_add(1, Ordering::SeqCst);
            })
        }));

        let res = orch
            .run_goal("long multi-turn desktop workflow")
            .await
            .unwrap();
        assert_eq!(res.steps_executed, 10);
        // Full audit history is never truncated.
        assert_eq!(res.history.len(), 10);

        let metrics = orch.compaction_metrics();
        assert_eq!(metrics.background_spawns, 1, "should spawn once at turn 7");
        assert_eq!(
            metrics.standby_prewarms, 1,
            "should prewarm standby once at turn 7"
        );
        assert_eq!(metrics.compaction_swaps, 1, "should swap once at turn 10");
        let swap_us = metrics.last_swap_latency_us.expect("swap latency recorded");
        assert!(
            swap_us < 1_000,
            "zero-stall swap at turn 10 must be <1ms (1000us), got {swap_us}us"
        );
        assert_eq!(standby_calls.load(Ordering::SeqCst), 1);

        let seen = orch.planner.seen_histories.lock().unwrap();
        assert_eq!(seen.len(), 11);

        // Turns 1..=9 see verbatim history (no digest yet).
        for turn in 0..9 {
            assert_eq!(seen[turn].len(), turn);
            assert!(
                seen[turn]
                    .iter()
                    .all(|r| r.step.target != CONTEXT_DIGEST_TARGET)
            );
        }

        // Turn 10 (index 9): swapped in [digest(turns 1..=7)] + verbatim delta [step-8, step-9].
        let turn10_hist = &seen[9];
        assert_eq!(turn10_hist.len(), 3);
        assert_eq!(turn10_hist[0].step.target, CONTEXT_DIGEST_TARGET);
        let digest = turn10_hist[0].step.label.as_deref().unwrap();
        for early in 1..=7 {
            assert!(
                digest.contains(&format!("step-{early}")),
                "digest missing early step-{early}: {digest}"
            );
            assert!(
                digest.contains(&format!("fact-{early}")),
                "digest missing early fact-{early}: {digest}"
            );
        }
        assert_eq!(turn10_hist[1].step.target, "step-8");
        assert_eq!(turn10_hist[2].step.target, "step-9");

        // Turn 11 (index 10): [digest(turns 1..=7)] + verbatim delta [step-8, step-9, step-10].
        let turn11_hist = &seen[10];
        assert_eq!(turn11_hist.len(), 4);
        assert_eq!(turn11_hist[0].step.target, CONTEXT_DIGEST_TARGET);
        assert_eq!(turn11_hist[1].step.target, "step-8");
        assert_eq!(turn11_hist[2].step.target, "step-9");
        assert_eq!(turn11_hist[3].step.target, "step-10");
    }

    struct SlowCompactor {
        delay: Duration,
    }

    impl HistoryCompactor for SlowCompactor {
        fn compact(
            &self,
            _goal: String,
            _prior_summary: Option<String>,
            _records: Vec<StepRecord>,
        ) -> BoxFuture<'static, Result<String, String>> {
            let delay = self.delay;
            Box::pin(async move {
                tokio::time::sleep(delay).await;
                Ok("late-digest".to_string())
            })
        }
    }

    #[tokio::test]
    async fn background_pre_compaction_never_blocks_if_still_running_at_turn_ten() {
        let executor = MockExecutor::new(default_world());
        let planner = RecordingStepPlanner::new(10);

        let mut world_model = WorldModel::new();
        world_model.set_enabled(false);

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            world_model,
            executor,
            MockConfirmer::approving(),
            planner,
        )
        .with_config(OrchestratorConfig {
            max_steps: 20,
            estimated_step_cost_usd: 0.0,
        })
        .with_compactor(Arc::new(SlowCompactor {
            delay: Duration::from_secs(10),
        }));

        let started = Instant::now();
        let res = orch
            .run_goal("non-blocking slow compactor test")
            .await
            .unwrap();
        let elapsed = started.elapsed();

        assert_eq!(res.steps_executed, 10);
        // 10 steps * 150ms settle_delay ≈ 1.5s; must NOT wait for the 10s compactor!
        assert!(
            elapsed < Duration::from_secs(4),
            "Orchestrator stalled waiting for slow compactor: {:?}",
            elapsed
        );
        let metrics = orch.compaction_metrics();
        assert_eq!(metrics.background_spawns, 1);
        assert_eq!(metrics.compaction_swaps, 0);
    }

    #[tokio::test]
    async fn observe_settled_waits_through_transient_unrelated_focus_for_open_app() {
        // Simulates macOS focus handoff where Aere Cue retracts -> previous app ("Claude")
        // briefly becomes frontmost -> target app ("Calculator") finishes launching.
        struct TransientFocusExecutor {
            polls: AtomicUsize,
        }

        impl StepExecutor for TransientFocusExecutor {
            fn uses_light_observe(&self) -> bool {
                true
            }

            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                Box::pin(async {
                    Ok(WorldState {
                        frontmost_app: "Calculator".into(),
                        window_title: "Calculator".into(),
                        ..WorldState::default()
                    })
                })
            }

            fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let n = self.polls.fetch_add(1, Ordering::SeqCst);
                let app = if n < 2 { "Claude" } else { "Calculator" };
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: app.into(),
                        window_title: app.into(),
                        ..WorldState::default()
                    })
                })
            }

            fn execute_step(
                &self,
                _step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::ok("Opened Calculator")) })
            }
        }

        let before = WorldState {
            frontmost_app: "Aere Cue".into(),
            window_title: "Aere Cue".into(),
            ..WorldState::default()
        };
        let executor = TransientFocusExecutor {
            polls: AtomicUsize::new(0),
        };
        let step = ActionStep::new(ActionKind::OpenApp, "Calculator");
        let after = observe_settled(&executor, &step, &before).await.unwrap();
        assert_eq!(after.frontmost_app, "Calculator");
        assert!(executor.polls.load(Ordering::SeqCst) >= 3);
    }

    #[tokio::test]
    async fn repeated_identical_no_change_clicks_inject_stall_hint_then_abort() {
        struct RecordingPlanner {
            histories: Mutex<Vec<Vec<StepRecord>>>,
        }
        impl ActionPlanner for RecordingPlanner {
            fn next_plan<'a>(
                &'a self,
                _goal: &'a str,
                _state: &'a WorldState,
                history: &'a [StepRecord],
            ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
                self.histories.lock().unwrap().push(history.to_vec());
                Box::pin(async {
                    Ok(PlannerOutput::Steps {
                        steps: vec![
                            ActionStep::new(ActionKind::Click, "420,310").with_label("Guessed cup"),
                        ],
                        usage: None,
                    })
                })
            }
        }
        let executor = MockExecutor::new(default_world());
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::default(),
            executor,
            MockConfirmer::approving(),
            RecordingPlanner {
                histories: Mutex::new(Vec::new()),
            },
        )
        .with_recovery_config(RecoveryConfig {
            stall_warning_after: 2,
            stall_abort_after: 4,
            stall_reobserve_delay: Duration::from_millis(1),
            ..Default::default()
        });

        let err = orch.run_goal("click the right cup").await.unwrap_err();
        assert!(
            matches!(err, OrchestratorError::NoProgress { repeats: 4 }),
            "unexpected error: {err:?}"
        );
        // 5 identical batches executed: batch 5 trips the abort threshold (4 repeats),
        // and the planner saw the synthetic stall hint from batch 4 onward.
        assert_eq!(orch.executor.executed_count(), 5);
        let histories = orch.planner.histories.lock().unwrap();
        assert_eq!(
            histories.len(),
            5,
            "planner must be called once per aborted repeat"
        );
        let has_hint = |turn: usize| {
            histories[turn].iter().any(|r| {
                r.step.target == STALL_WARNING_TARGET
                    && matches!(&r.outcome, StepOutcome::Executed(o) if o.succeeded)
            })
        };
        assert!(
            !has_hint(2),
            "no hint before the warning threshold is reached"
        );
        assert!(has_hint(3), "stall hint must be injected after 2 repeats");
        assert!(has_hint(4), "stall hint must persist for the planner");
        assert_eq!(orch.pose(), CuePose::Error);
    }

    #[tokio::test]
    async fn repeated_keyboard_only_batches_never_abort_as_no_progress() {
        // Canvas/rhythm apps may legitimately need repeated identical key presses that do
        // not change the AX tree, so keyboard-only repeats get a hint but never auto-abort.
        let planner = MockPlanner::new(vec![
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::KeyCombo, "a")],
                usage: None,
            },
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::KeyCombo, "a")],
                usage: None,
            },
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::KeyCombo, "a")],
                usage: None,
            },
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::KeyCombo, "a")],
                usage: None,
            },
            PlannerOutput::Done {
                summary: "kept rhythm".into(),
                usage: None,
            },
        ]);
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::default(),
            MockExecutor::new(default_world()),
            MockConfirmer::approving(),
            planner,
        )
        .with_recovery_config(RecoveryConfig {
            stall_warning_after: 1,
            stall_abort_after: 1,
            stall_reobserve_delay: Duration::from_millis(1),
            ..Default::default()
        });
        let res = orch.run_goal("tap a four times").await.unwrap();
        assert_eq!(res.steps_executed, 4);
        assert_eq!(res.summary, "kept rhythm");
        assert!(
            res.history
                .iter()
                .any(|r| r.step.target == STALL_WARNING_TARGET),
            "keyboard-only repeats still receive an advisory stall hint"
        );
        assert_eq!(orch.pose(), CuePose::Done);
    }

    #[tokio::test]
    async fn swm_fast_path_skips_trailing_settle_and_shrinks_keyboard_chain_delays() {
        struct LightCountingExecutor {
            state: WorldState,
            full_observes: AtomicUsize,
            light_observes: AtomicUsize,
            executed: Mutex<Vec<String>>,
        }
        impl StepExecutor for LightCountingExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.full_observes.fetch_add(1, Ordering::SeqCst);
                let state = self.state.clone();
                Box::pin(async move { Ok(state) })
            }
            fn uses_light_observe(&self) -> bool {
                true
            }
            fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.light_observes.fetch_add(1, Ordering::SeqCst);
                let state = self.state.clone();
                Box::pin(async move { Ok(state) })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.executed.lock().unwrap().push(step.target.clone());
                Box::pin(async { Ok(StepOutput::ok("ok")) })
            }
        }

        let mut model = WorldModel::new();
        model.register_skill(Skill {
            id: "type-and-pick".into(),
            name: "Type and pick".into(),
            intent_patterns: vec!["type and pick".into()],
            precondition: StatePredicate::default(),
            steps: vec![
                ActionStep::new(ActionKind::KeyCombo, "cmd+k"),
                ActionStep::new(ActionKind::TypeText, "san-tics"),
                ActionStep::new(ActionKind::TypeText, " today"),
                ActionStep::new(ActionKind::Click, "Done"),
            ],
            confidence: 0.99,
            verified_runs: 3,
            failed_runs: 0,
        });
        let executor = LightCountingExecutor {
            state: default_world(),
            full_observes: AtomicUsize::new(0),
            light_observes: AtomicUsize::new(0),
            executed: Mutex::new(Vec::new()),
        };
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            model,
            executor,
            MockConfirmer::approving(),
            MockPlanner::new(vec![]),
        );
        let started = Instant::now();
        let res = orch.run_goal("type and pick").await.unwrap();
        let elapsed = started.elapsed();
        assert!(res.used_swm_fast_path);
        assert_eq!(res.steps_executed, 4);
        assert_eq!(
            orch.executor.full_observes.load(Ordering::SeqCst),
            0,
            "light executor must never fall back to a full observe for inert SWM steps"
        );
        assert_eq!(
            orch.executor.light_observes.load(Ordering::SeqCst),
            2,
            "one initial fast-path probe plus one light observe at the keyboard-to-click boundary"
        );
        // Old behavior: 150 ms settle after every step (600 ms + 4 observes). New behavior:
        // 35 ms + 35 ms for the two keyboard transitions, 150 ms before the final click, and
        // no trailing settle/observe after it (~220 ms total).
        assert!(
            elapsed < Duration::from_millis(330),
            "warm SWM replay took {elapsed:?}, expected the keyboard-chain fast path"
        );
        assert_eq!(
            *orch.executor.executed.lock().unwrap(),
            vec!["cmd+k", "san-tics", " today", "Done"]
        );
    }

    #[tokio::test]
    async fn swm_single_final_click_skill_returns_without_any_post_observe() {
        struct CountingExecutor {
            state: WorldState,
            observes: AtomicUsize,
        }
        impl StepExecutor for CountingExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.observes.fetch_add(1, Ordering::SeqCst);
                let state = self.state.clone();
                Box::pin(async move { Ok(state) })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::ok("clicked")) })
            }
        }
        let mut model = WorldModel::new();
        model.register_skill(Skill {
            id: "click-search".into(),
            name: "Click Search".into(),
            intent_patterns: vec!["click search".into()],
            precondition: StatePredicate::default(),
            steps: vec![ActionStep::new(ActionKind::Click, "Search")],
            confidence: 0.99,
            verified_runs: 3,
            failed_runs: 0,
        });
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            model,
            CountingExecutor {
                state: default_world(),
                observes: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![]),
        );
        let started = Instant::now();
        let res = orch.run_goal("click search").await.unwrap();
        let elapsed = started.elapsed();
        assert!(res.used_swm_fast_path);
        // One initial light observe for the fast-path probe, then zero post-step observes.
        assert_eq!(orch.executor.observes.load(Ordering::SeqCst), 1);
        assert!(
            elapsed < Duration::from_millis(80),
            "single final click SWM replay took {elapsed:?}, expected no 150 ms trailing settle"
        );
    }

    #[tokio::test]
    async fn submit_settle_early_exits_on_control_change_without_waiting_browser_bound() {
        struct SubmitUpdatesControls {
            submitted: AtomicBool,
            full_observes: AtomicUsize,
            light_observes: AtomicUsize,
        }
        impl StepExecutor for SubmitUpdatesControls {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.full_observes.fetch_add(1, Ordering::SeqCst);
                let submitted = self.submitted.load(Ordering::SeqCst);
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Safari".into(),
                        window_title: "Sheet".into(),
                        page_url: "http://127.0.0.1:18923/#desk".into(),
                        visible_controls: if submitted {
                            vec!["A1 12".into(), "A2 empty".into()]
                        } else {
                            vec!["A1 empty".into(), "A2 empty".into()]
                        },
                        focused_role: Some("TextField".into()),
                        focused_value: submitted.then(|| "A2".into()),
                        ..Default::default()
                    })
                })
            }
            fn uses_light_observe(&self) -> bool {
                true
            }
            fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.light_observes.fetch_add(1, Ordering::SeqCst);
                // Light observation never changes (same app/title/URL), so only the
                // full-observation change detector can notice the committed cell value.
                Box::pin(async {
                    Ok(WorldState {
                        frontmost_app: "Safari".into(),
                        window_title: "Sheet".into(),
                        page_url: "http://127.0.0.1:18923/#desk".into(),
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.submitted.store(true, Ordering::SeqCst);
                Box::pin(async { Ok(StepOutput::ok("Pressed return")) })
            }
        }

        let before = WorldState {
            frontmost_app: "Safari".into(),
            window_title: "Sheet".into(),
            page_url: "http://127.0.0.1:18923/#desk".into(),
            visible_controls: vec!["A1 empty".into(), "A2 empty".into()],
            focused_role: Some("TextField".into()),
            focused_value: Some("12".into()),
            ..Default::default()
        };
        let executor = SubmitUpdatesControls {
            submitted: AtomicBool::new(false),
            full_observes: AtomicUsize::new(0),
            light_observes: AtomicUsize::new(0),
        };
        let step = ActionStep::new(ActionKind::KeyCombo, "return");
        executor.submitted.store(true, Ordering::SeqCst);
        let started = Instant::now();
        let after = observe_settled(&executor, &step, &before).await.unwrap();
        let elapsed = started.elapsed();
        assert_eq!(after.visible_controls[0], "A1 12");
        assert_eq!(after.focused_value.as_deref(), Some("A2"));
        assert_eq!(
            executor.full_observes.load(Ordering::SeqCst),
            1,
            "a control-level change must be detected by the first full observation"
        );
        assert_eq!(executor.light_observes.load(Ordering::SeqCst), 0);
        assert!(
            elapsed < Duration::from_millis(250),
            "submit settle took {elapsed:?}; expected early exit instead of the 800 ms browser bound"
        );
    }

    #[tokio::test]
    async fn submit_settle_still_catches_late_navigation_via_light_polls() {
        struct LateNavigation {
            light_polls: AtomicUsize,
        }
        impl StepExecutor for LateNavigation {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let navigated = self.light_polls.load(Ordering::SeqCst) >= 2;
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Safari".into(),
                        window_title: if navigated { "Results" } else { "Search" }.into(),
                        page_url: if navigated {
                            "https://search.example/?q=rust"
                        } else {
                            "https://search.example/"
                        }
                        .into(),
                        visible_controls: vec!["Search box".into()],
                        ..Default::default()
                    })
                })
            }
            fn uses_light_observe(&self) -> bool {
                true
            }
            fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.light_polls.fetch_add(1, Ordering::SeqCst);
                let navigated = self.light_polls.load(Ordering::SeqCst) >= 2;
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Safari".into(),
                        window_title: if navigated { "Results" } else { "Search" }.into(),
                        page_url: if navigated {
                            "https://search.example/?q=rust"
                        } else {
                            "https://search.example/"
                        }
                        .into(),
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::ok("Pressed return")) })
            }
        }
        let before = WorldState {
            frontmost_app: "Safari".into(),
            window_title: "Search".into(),
            page_url: "https://search.example/".into(),
            visible_controls: vec!["Search box".into()],
            ..Default::default()
        };
        let executor = LateNavigation {
            light_polls: AtomicUsize::new(0),
        };
        let started = Instant::now();
        let after = observe_settled(
            &executor,
            &ActionStep::new(ActionKind::KeyCombo, "return"),
            &before,
        )
        .await
        .unwrap();
        let elapsed = started.elapsed();
        assert_eq!(after.page_url, "https://search.example/?q=rust");
        assert_eq!(after.window_title, "Results");
        assert_eq!(executor.light_polls.load(Ordering::SeqCst), 2);
        assert!(
            elapsed < Duration::from_millis(400),
            "late navigation should be caught by light polling well before the 800 ms bound, took {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn submit_settle_returns_immediately_for_non_light_executor_without_changes() {
        struct StaticNonLight {
            observes: AtomicUsize,
        }
        impl StepExecutor for StaticNonLight {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.observes.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Ok(default_world()) })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::ok("Pressed return")) })
            }
        }
        let before = default_world();
        let executor = StaticNonLight {
            observes: AtomicUsize::new(0),
        };
        let started = Instant::now();
        let after = observe_settled(
            &executor,
            &ActionStep::new(ActionKind::KeyCombo, "return"),
            &before,
        )
        .await
        .unwrap();
        assert_eq!(after, before);
        assert_eq!(executor.observes.load(Ordering::SeqCst), 1);
        assert!(started.elapsed() < Duration::from_millis(200));
    }

    #[tokio::test]
    async fn initial_light_probe_is_skipped_for_non_swm_goals_but_kept_for_builtins() {
        struct ProbeCountingExecutor {
            full_observes: AtomicUsize,
            light_observes: AtomicUsize,
        }
        impl StepExecutor for ProbeCountingExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.full_observes.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Ok(default_world()) })
            }
            fn uses_light_observe(&self) -> bool {
                true
            }
            fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.light_observes.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Ok(default_world()) })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::ok("ok")) })
            }
        }

        // Free-form multi-step goal: no skill/builtin can match, so skip the light probe and
        // pay only the single full observation the LLM planner needs.
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            ProbeCountingExecutor {
                full_observes: AtomicUsize::new(0),
                light_observes: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![PlannerOutput::Done {
                summary: "free-form done".into(),
                usage: None,
            }]),
        );
        let res = orch.run_goal("play the SkyDive-Arena game").await.unwrap();
        assert_eq!(res.summary, "free-form done");
        assert_eq!(orch.executor.full_observes.load(Ordering::SeqCst), 1);
        assert_eq!(
            orch.executor.light_observes.load(Ordering::SeqCst),
            0,
            "non-SWM goals must not pay for a pointless light-observation probe"
        );

        // Built-in fast path candidate: the light probe is still used and avoids full observe.
        struct BuiltinLaunchExecutor {
            launched: AtomicBool,
            full_observes: AtomicUsize,
            light_observes: AtomicUsize,
        }
        impl StepExecutor for BuiltinLaunchExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.full_observes.fetch_add(1, Ordering::SeqCst);
                self.observe_light()
            }
            fn uses_light_observe(&self) -> bool {
                true
            }
            fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.light_observes.fetch_add(1, Ordering::SeqCst);
                let app = if self.launched.load(Ordering::SeqCst) {
                    "Calculator"
                } else {
                    "Finder"
                };
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: app.into(),
                        window_title: app.into(),
                        ..WorldState::default()
                    })
                })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.launched.store(true, Ordering::SeqCst);
                Box::pin(async { Ok(StepOutput::ok("Opened Calculator")) })
            }
        }
        let mut fast = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            BuiltinLaunchExecutor {
                launched: AtomicBool::new(false),
                full_observes: AtomicUsize::new(0),
                light_observes: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![]),
        );
        let res = fast.run_goal("Open Calculator").await.unwrap();
        assert!(res.used_swm_fast_path);
        assert_eq!(fast.executor.full_observes.load(Ordering::SeqCst), 0);
        assert!(fast.executor.light_observes.load(Ordering::SeqCst) >= 2);
    }

    #[tokio::test]
    async fn merge_light_observation_preserves_controls_and_tracks_navigation() {
        let base = default_world();
        let light = WorldState {
            frontmost_app: String::new(),
            window_title: "New Title".into(),
            page_url: "https://example.com/next".into(),
            page_host: "example.com".into(),
            ..Default::default()
        };
        let merged = merge_light_observation(&base, &light);
        assert_eq!(
            merged.frontmost_app, "Safari",
            "empty light app must not erase base app"
        );
        assert_eq!(merged.window_title, "New Title");
        assert_eq!(merged.page_url, "https://example.com/next");
        assert_eq!(
            merged.visible_controls, base.visible_controls,
            "last known controls must be retained between full observations"
        );
    }

    #[tokio::test]
    async fn recoverable_placeholder_failure_triggers_reobserve_and_replan() {
        struct PlaceholderRecoveryExecutor {
            observes: AtomicUsize,
        }
        impl StepExecutor for PlaceholderRecoveryExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.observes.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Ok(default_world()) })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                let target = step.target.clone();
                Box::pin(async move {
                    if target == "x,y" {
                        Ok(StepOutput::failed(
                            "Invalid coordinate placeholder \"x,y\". Inspect the attached screenshot and output concrete numeric coordinates like \"420,310\".",
                        ))
                    } else {
                        Ok(StepOutput::ok(format!("Clicked {target}")))
                    }
                })
            }
        }

        let planner = MockPlanner::new(vec![
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, "x,y")],
                usage: None,
            },
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, "420,310")],
                usage: None,
            },
            PlannerOutput::Done {
                summary: "Recovered with numeric coordinates".into(),
                usage: None,
            },
        ]);
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            PlaceholderRecoveryExecutor {
                observes: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            planner,
        );
        let result = orch.run_goal("Reorder world clock").await.unwrap();
        assert_eq!(result.final_pose, CuePose::Done);
        assert_eq!(result.steps_executed, 1);
        // Initial observe + post-failure reobserve + post-success observe = 3 full observes.
        assert_eq!(orch.executor.observes.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn completion_gate_triggers_once_for_unpressed_confirmation_and_never_loops() {
        struct DialogOpeningExecutor {
            clicked: AtomicBool,
        }
        impl StepExecutor for DialogOpeningExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let clicked = self.clicked.load(Ordering::SeqCst);
                Box::pin(async move {
                    if clicked {
                        Ok(WorldState {
                            frontmost_app: "Notes".into(),
                            window_title: "Draft".into(),
                            visible_controls: vec!["Cancel".into(), "Confirm".into()],
                            dialog_text: Some("Save changes before closing?".into()),
                            ..Default::default()
                        })
                    } else {
                        Ok(WorldState {
                            frontmost_app: "Notes".into(),
                            window_title: "Draft".into(),
                            visible_controls: vec!["Close".into()],
                            ..Default::default()
                        })
                    }
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.clicked.store(true, Ordering::SeqCst);
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Clicked {target}"))) })
            }
        }

        // Planner executes Close, then declares Done twice in a row.
        // Gate must trigger once (injecting COMPLETION_GATE_TARGET), then accept the 2nd Done
        // without looping.
        let planner = MockPlanner::new(vec![
            PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, "Close")],
                usage: None,
            },
            PlannerOutput::Done {
                summary: "Closed window".into(),
                usage: None,
            },
            PlannerOutput::Done {
                summary: "Confirmed already complete".into(),
                usage: None,
            },
        ]);
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            DialogOpeningExecutor {
                clicked: AtomicBool::new(false),
            },
            MockConfirmer::approving(),
            planner,
        )
        .with_completion_gate(CompletionGateConfig::full());

        let result = orch.run_goal("Close note").await.unwrap();
        assert_eq!(result.final_pose, CuePose::Done);
        assert_eq!(result.summary, "Confirmed already complete");
        assert_eq!(orch.planner.call_count(), 3);
        let gate_notices = result
            .history
            .iter()
            .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
            .count();
        assert_eq!(
            gate_notices, 1,
            "completion gate must fire exactly once per distinct reason and never loop"
        );
    }

    #[tokio::test]
    async fn completion_gate_triggers_once_for_failed_step_and_no_change_without_looping() {
        // 1. Last step failed -> gate triggers once, then accepts second Done.
        struct FailOnceThenDoneExecutor;
        impl StepExecutor for FailOnceThenDoneExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                Box::pin(async { Ok(default_world()) })
            }
            fn execute_step(
                &self,
                _: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::failed("button not found")) })
            }
        }
        let mut orch_fail = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            FailOnceThenDoneExecutor,
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Missing")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Attempted".into(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Confirmed done".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());
        let res_fail = orch_fail.run_goal("Click missing").await.unwrap();
        assert_eq!(res_fail.summary, "Confirmed done");
        assert_eq!(orch_fail.planner.call_count(), 3);

        // 2. Zero observable change -> gate triggers once with NoObservableChange, then accepts Done.
        let mut orch_no_change = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(default_world()),
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Search")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Clicked".into(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Verified".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());
        let res_no_change = orch_no_change.run_goal("Click search").await.unwrap();
        assert_eq!(res_no_change.summary, "Verified");
        assert_eq!(orch_no_change.planner.call_count(), 3);
        assert_eq!(
            res_no_change
                .history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn dynamic_turn_budget_extends_on_progress_respects_hard_cap_and_stops_on_stall() {
        struct ProgressExecutor {
            step_counter: AtomicUsize,
            change_world: bool,
        }
        impl StepExecutor for ProgressExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let n = if self.change_world {
                    self.step_counter.load(Ordering::SeqCst)
                } else {
                    0
                };
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Browser".into(),
                        window_title: format!("Page {n}"),
                        page_url: format!("https://example.com/step/{n}"),
                        visible_controls: vec![format!("Next {n}")],
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.step_counter.fetch_add(1, Ordering::SeqCst);
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Step {target}"))) })
            }
        }

        // Case A: Base budget 2, +2 extension up to hard cap 6. Needs 4 steps -> extends once and completes.
        let mut plans_a: Vec<PlannerOutput> = (0..4)
            .map(|i| PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, format!("Next {i}"))],
                usage: None,
            })
            .collect();
        plans_a.push(PlannerOutput::Done {
            summary: "Finished after extension".into(),
            usage: None,
        });
        let mut orch_a = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            ProgressExecutor {
                step_counter: AtomicUsize::new(0),
                change_world: true,
            },
            MockConfirmer::approving(),
            MockPlanner::new(plans_a),
        )
        .with_config(OrchestratorConfig {
            max_steps: 2,
            estimated_step_cost_usd: 0.0,
        })
        .with_dynamic_budget(DynamicBudgetConfig {
            enabled: true,
            extension_step: 2,
            hard_cap: 6,
        });
        let res_a = orch_a.run_goal("Multi-page flow").await.unwrap();
        assert_eq!(res_a.steps_executed, 4);
        assert_eq!(orch_a.last_budget_extensions(), 2);

        // Case B: Hits hard cap 4 even while making progress -> stops with MaxStepsExceeded(4).
        let plans_b: Vec<PlannerOutput> = (0..10)
            .map(|i| PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, format!("Next {i}"))],
                usage: None,
            })
            .collect();
        let mut orch_b = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            ProgressExecutor {
                step_counter: AtomicUsize::new(0),
                change_world: true,
            },
            MockConfirmer::approving(),
            MockPlanner::new(plans_b),
        )
        .with_config(OrchestratorConfig {
            max_steps: 2,
            estimated_step_cost_usd: 0.0,
        })
        .with_dynamic_budget(DynamicBudgetConfig {
            enabled: true,
            extension_step: 2,
            hard_cap: 4,
        });
        let err_b = orch_b.run_goal("Endless flow").await.unwrap_err();
        assert!(matches!(err_b, OrchestratorError::MaxStepsExceeded(4)));
        assert_eq!(orch_b.last_budget_extensions(), 1);

        // Case C: Zero observable progress -> never extends beyond base budget 2.
        let plans_c: Vec<PlannerOutput> = (0..5)
            .map(|i| PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, format!("Other {i}"))],
                usage: None,
            })
            .collect();
        let mut orch_c = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            ProgressExecutor {
                step_counter: AtomicUsize::new(0),
                change_world: false,
            },
            MockConfirmer::approving(),
            MockPlanner::new(plans_c),
        )
        .with_config(OrchestratorConfig {
            max_steps: 2,
            estimated_step_cost_usd: 0.0,
        })
        .with_dynamic_budget(DynamicBudgetConfig {
            enabled: true,
            extension_step: 2,
            hard_cap: 10,
        });
        let err_c = orch_c.run_goal("Stalled flow").await.unwrap_err();
        assert!(matches!(err_c, OrchestratorError::MaxStepsExceeded(2)));
        assert_eq!(orch_c.last_budget_extensions(), 0);
    }

    #[tokio::test]
    async fn dynamic_turn_budget_extends_smoothly_from_40_with_plus_12_and_aborts_on_no_progress() {
        // Executor that produces observable progress on every step except step 40 (a no-op
        // focus/click turn right at the boundary), verifying sticky per-window progress
        // does not get wiped by a single unchanged batch.
        struct BoundaryProgressExecutor {
            step_counter: AtomicUsize,
        }
        impl StepExecutor for BoundaryProgressExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let n = self.step_counter.load(Ordering::SeqCst);
                let visible_n = if n == 40 { 39 } else { n };
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "App".into(),
                        window_title: format!("Sheet {visible_n}"),
                        page_url: format!("https://example.com/cell/{visible_n}"),
                        visible_controls: vec![format!("Cell {visible_n}")],
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.step_counter.fetch_add(1, Ordering::SeqCst);
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Step {target}"))) })
            }
        }

        // 1. Starts at max_steps=40, extends +12 to 52, completes 45 steps smoothly.
        let mut plans: Vec<PlannerOutput> = (0..45)
            .map(|i| PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, format!("Cell {i}"))],
                usage: None,
            })
            .collect();
        plans.push(PlannerOutput::Done {
            summary: "Completed 45-step workflow".into(),
            usage: None,
        });

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            BoundaryProgressExecutor {
                step_counter: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(plans),
        )
        .with_config(OrchestratorConfig {
            max_steps: 40,
            estimated_step_cost_usd: 0.0,
        })
        .with_dynamic_budget(DynamicBudgetConfig {
            enabled: true,
            extension_step: 12,
            hard_cap: 120,
        });
        let res = orch.run_goal("Fill multi-step form").await.unwrap();
        assert_eq!(res.steps_executed, 45);
        assert_eq!(orch.last_budget_extensions(), 1);

        // 2. Genuine repeated-pointer NoProgress stall still aborts quickly even with dynamic budget enabled.
        let repeated_plans: Vec<PlannerOutput> = (0..20)
            .map(|_| PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::Click, "UnresponsiveButton")],
                usage: None,
            })
            .collect();
        let mut stalled_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(default_world()),
            MockConfirmer::approving(),
            MockPlanner::new(repeated_plans),
        )
        .with_config(OrchestratorConfig {
            max_steps: 30,
            estimated_step_cost_usd: 0.0,
        })
        .with_recovery_config(RecoveryConfig {
            stall_reobserve_delay: Duration::from_millis(1),
            ..RecoveryConfig::default()
        })
        .with_dynamic_budget(DynamicBudgetConfig {
            enabled: true,
            extension_step: 12,
            hard_cap: 120,
        });
        let stall_err = stalled_orch
            .run_goal("Click stuck button")
            .await
            .unwrap_err();
        assert!(matches!(stall_err, OrchestratorError::NoProgress { .. }));
        assert_eq!(stalled_orch.last_budget_extensions(), 0);

        // 3. try_extend_dynamic_budget enforces +12 increments up to 120 and blocks on >=2 failures/stalls.
        let run_id = Uuid::new_v4();
        let cfg = DynamicBudgetConfig {
            enabled: true,
            extension_step: 12,
            hard_cap: 120,
        };
        let mut budget = 30usize;
        let mut extensions = 0usize;
        let mut delta = true;
        // Blocked when consecutive_failures >= 2.
        assert!(!try_extend_dynamic_budget(
            cfg,
            &mut budget,
            &mut extensions,
            &mut delta,
            2,
            0,
            run_id
        ));
        assert_eq!(budget, 30);
        // Blocked when stalled_batches >= 2.
        assert!(!try_extend_dynamic_budget(
            cfg,
            &mut budget,
            &mut extensions,
            &mut delta,
            0,
            2,
            run_id
        ));
        assert_eq!(budget, 30);
        // Extends smoothly in +12 increments (30 -> 42 -> 54 -> ... -> 114 -> 120).
        let mut sequence = vec![budget];
        while try_extend_dynamic_budget(cfg, &mut budget, &mut extensions, &mut delta, 1, 1, run_id)
        {
            sequence.push(budget);
            assert!(!delta, "delta must reset after each extension");
            delta = true;
        }
        assert_eq!(sequence, vec![30, 42, 54, 66, 78, 90, 102, 114, 120]);
        assert_eq!(extensions, 8);
    }

    #[tokio::test]
    async fn completion_gate_catches_premature_done_after_observation_only_turn() {
        // Executor whose observed state changes on every observe() (simulating an active
        // animation or timer during `screen_history` / `wait_for`), so `NoObservableChange`
        // would NOT catch a premature `Done` on its own.
        struct ChangingScreenExecutor {
            ticks: AtomicUsize,
        }
        impl StepExecutor for ChangingScreenExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let tick = self.ticks.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Safari".into(),
                        window_title: format!("Active Round {tick}"),
                        page_url: "https://example.com/task".into(),
                        visible_controls: vec![format!("Item {tick}")],
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        // 1. Pure `screen_history` turn followed immediately by `Done` -> gate rejects once,
        // allowing the planner to inspect and either act or confirm `Done` without looping.
        let screen_history_step =
            ActionStep::new(ActionKind::KeyCombo, "__cue_screen_history__:burst:4:450")
                .with_label("screen_history 4 frames @ 450ms");
        assert!(is_observation_only_step(&screen_history_step));
        assert!(is_observation_only_step(&ActionStep::new(
            ActionKind::KeyCombo,
            "__cue_wait_for__:2000:Ready"
        )));
        assert!(!is_observation_only_step(&ActionStep::new(
            ActionKind::Click,
            "Submit"
        )));

        let mut orch_filmstrip = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            ChangingScreenExecutor {
                ticks: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![screen_history_step],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Premature done after observing".into(),
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Confirm choice")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Actually finished".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let res = orch_filmstrip
            .run_goal("Complete all rounds")
            .await
            .unwrap();
        assert_eq!(res.final_pose, CuePose::Done);
        assert_eq!(res.summary, "Actually finished");
        assert_eq!(orch_filmstrip.planner.call_count(), 4);
        let gate_records: Vec<&StepRecord> = res
            .history
            .iter()
            .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
            .collect();
        assert_eq!(gate_records.len(), 1);
        assert!(
            matches!(
                &gate_records[0].outcome,
                StepOutcome::Executed(out) if out.summary.contains("only observed or waited")
            ),
            "{:?}",
            gate_records[0].outcome
        );

        // 2. Real action + `wait_for` in the same turn followed by `Done` -> NOT flagged as
        // observation-only, so `Done` is accepted immediately.
        let mut orch_action_then_wait = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            ChangingScreenExecutor {
                ticks: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![
                        ActionStep::new(ActionKind::Click, "Submit"),
                        ActionStep::new(ActionKind::KeyCombo, "__cue_wait_for__:2000:Saved")
                            .with_label("wait_for Saved"),
                    ],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Submitted and verified".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let res_ok = orch_action_then_wait.run_goal("Submit form").await.unwrap();
        assert_eq!(res_ok.final_pose, CuePose::Done);
        assert_eq!(res_ok.summary, "Submitted and verified");
        assert_eq!(orch_action_then_wait.planner.call_count(), 2);
        assert_eq!(
            res_ok
                .history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            0
        );
    }

    #[tokio::test]
    async fn local_path_open_url_is_recoverable_while_malicious_and_safety_hard_blocks_remain_fatal()
     {
        struct CountingExecutor {
            open_url_calls: AtomicUsize,
            executed_targets: std::sync::Mutex<Vec<String>>,
        }
        impl StepExecutor for CountingExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                Box::pin(async { Ok(default_world()) })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                if step.kind == ActionKind::OpenUrl {
                    self.open_url_calls.fetch_add(1, Ordering::SeqCst);
                }
                self.executed_targets
                    .lock()
                    .unwrap()
                    .push(step.target.clone());
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        // 1. Local path in OpenUrl (`~/...` and `/Users/...`) returns a recoverable step error
        // without executing the blocked step, letting the planner recover via Finder.
        for local_path in ["~/Documents", "/Users/example/Documents"] {
            let mut orch = Orchestrator::new(
                AppSettings::default(),
                SpendingGuard::default(),
                WorldModel::new(),
                CountingExecutor {
                    open_url_calls: AtomicUsize::new(0),
                    executed_targets: std::sync::Mutex::new(Vec::new()),
                },
                MockConfirmer::approving(),
                MockPlanner::new(vec![
                    PlannerOutput::Steps {
                        steps: vec![ActionStep::new(ActionKind::OpenUrl, local_path)],
                        usage: None,
                    },
                    PlannerOutput::Steps {
                        steps: vec![ActionStep::new(ActionKind::OpenApp, "Finder")],
                        usage: None,
                    },
                    PlannerOutput::Done {
                        summary: "Opened Finder instead".into(),
                        usage: None,
                    },
                ]),
            );
            let result = orch
                .run_goal("Navigate to the local documents directory and inspect files")
                .await
                .unwrap();
            assert_eq!(result.final_pose, CuePose::Done);
            assert_eq!(
                orch.executor.open_url_calls.load(Ordering::SeqCst),
                0,
                "blocked local-path OpenUrl must never be executed"
            );
            assert!(
                result.history.iter().any(|rec| matches!(
                    &rec.outcome,
                    StepOutcome::Executed(out)
                        if !out.succeeded
                            && out.summary.contains("Only http/https URLs are allowed in open_url")
                )),
                "history should contain recoverable open_url guidance for {local_path}"
            );
        }

        // 2. Malicious URL schemes (`javascript:`, `data:`, `file://`) MUST STILL hard-block!
        for malicious in [
            "javascript:alert(1)",
            "data:text/html,<script>1</script>",
            "file:///etc/passwd",
        ] {
            let mut orch = Orchestrator::new(
                AppSettings::default(),
                SpendingGuard::default(),
                WorldModel::new(),
                MockExecutor::new(default_world()),
                MockConfirmer::approving(),
                MockPlanner::new(vec![PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::OpenUrl, malicious)],
                    usage: None,
                }]),
            );
            let err = orch.run_goal("Open url").await.unwrap_err();
            assert!(
                matches!(err, OrchestratorError::HardBlocked { .. }),
                "expected HardBlocked for {malicious}, got {err:?}"
            );
        }

        // 3. Password/sensitive fields MUST STILL hard-block!
        let mut orch_pw = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(default_world()),
            MockConfirmer::approving(),
            MockPlanner::new(vec![PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::TypeText, "s3cr3t").with_label("Password")],
                usage: None,
            }]),
        );
        let err_pw = orch_pw.run_goal("Type password").await.unwrap_err();
        assert!(
            matches!(err_pw, OrchestratorError::HardBlocked { .. }),
            "expected HardBlocked on password field, got {err_pw:?}"
        );

        // 4. Checkout/payment URLs MUST STILL require confirmation even in live_dangerously mode!
        let dangerous = AppSettings {
            live_dangerously: true,
            ..AppSettings::default()
        };
        let mut orch_checkout = Orchestrator::new(
            dangerous,
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(default_world()),
            MockConfirmer::denying(),
            MockPlanner::new(vec![PlannerOutput::Steps {
                steps: vec![ActionStep::new(
                    ActionKind::OpenUrl,
                    "https://shop.example.com/checkout",
                )],
                usage: None,
            }]),
        );
        let err_checkout = orch_checkout.run_goal("Go to checkout").await.unwrap_err();
        assert!(
            matches!(err_checkout, OrchestratorError::UserDenied { .. }),
            "expected UserDenied confirmation gate on checkout URL, got {err_checkout:?}"
        );
    }

    #[tokio::test]
    async fn completion_gate_triggers_once_for_unclicked_visible_commit_button_after_drag_or_form_edit()
     {
        struct DragAndSubmitExecutor {
            step_num: AtomicUsize,
        }
        impl StepExecutor for DragAndSubmitExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let n = self.step_num.load(Ordering::SeqCst);
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Safari".into(),
                        window_title: format!("Form step {n}"),
                        // Pre-existing Submit button present before AND after the drag!
                        visible_controls: vec![
                            "[text] \"Move item into target\"".into(),
                            "[btn] \"Submit\" (500,720)".into(),
                        ],
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.step_num.fetch_add(1, Ordering::SeqCst);
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        // 1. Drag executed while pre-existing enabled Submit button was never clicked:
        // CompletionGate fires ONCE, planner clicks Submit, then Done is accepted.
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            DragAndSubmitExecutor {
                step_num: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(
                        ActionKind::Click,
                        "__cue_drag__:200,300->400,300",
                    )],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Dragged item".into(),
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Submit")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Submitted".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let result = orch.run_goal("Drag and submit").await.unwrap();
        assert_eq!(result.final_pose, CuePose::Done);
        assert_eq!(result.summary, "Submitted");
        assert_eq!(orch.planner.call_count(), 4);
        assert_eq!(
            result
                .history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            1
        );

        // 2. If planner declares Done twice without clicking Submit, gate still fires strictly
        // ONCE and never loops.
        let mut orch_no_loop = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            DragAndSubmitExecutor {
                step_num: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::TypeText, "hello")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Typed hello".into(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Submit not needed".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let res_no_loop = orch_no_loop.run_goal("Type only").await.unwrap();
        assert_eq!(res_no_loop.summary, "Submit not needed");
        assert_eq!(orch_no_loop.planner.call_count(), 3);
        assert_eq!(
            res_no_loop
                .history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            1
        );

        // 3. When Submit WAS already clicked (even by raw coordinates), gate does NOT fire.
        let mut orch_clicked = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            DragAndSubmitExecutor {
                step_num: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![
                        ActionStep::new(ActionKind::Click, "__cue_drag__:200,300->400,300"),
                        ActionStep::new(ActionKind::Click, "500,720"),
                    ],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Done after clicking Submit".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let res_clicked = orch_clicked
            .run_goal("Drag and click submit")
            .await
            .unwrap();
        assert_eq!(res_clicked.summary, "Done after clicking Submit");
        assert_eq!(orch_clicked.planner.call_count(), 2);
        assert_eq!(
            res_clicked
                .history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            0
        );
    }

    #[tokio::test]
    async fn intra_batch_fast_settle_skips_full_observe_until_batch_end_or_failure_or_app_change() {
        struct BatchCountingExecutor {
            use_light: bool,
            fail_on_step: Option<usize>,
            change_app_on_light_call: Option<usize>,
            exec_calls: AtomicUsize,
            full_observes: AtomicUsize,
            light_observes: AtomicUsize,
        }

        impl StepExecutor for BatchCountingExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.full_observes.fetch_add(1, Ordering::SeqCst);
                Box::pin(async {
                    Ok(WorldState {
                        frontmost_app: "Browser".into(),
                        window_title: "Form".into(),
                        page_url: "https://example.test/form".into(),
                        visible_controls: vec!["Submit".into()],
                        ..WorldState::default()
                    })
                })
            }

            fn uses_light_observe(&self) -> bool {
                self.use_light
            }

            fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let n = self.light_observes.fetch_add(1, Ordering::SeqCst) + 1;
                let app = if self.change_app_on_light_call == Some(n) {
                    "Notes"
                } else {
                    "Browser"
                };
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: app.into(),
                        window_title: "Form".into(),
                        page_url: "https://example.test/form".into(),
                        ..WorldState::default()
                    })
                })
            }

            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                let n = self.exec_calls.fetch_add(1, Ordering::SeqCst) + 1;
                if self.fail_on_step == Some(n) {
                    let target = step.target.clone();
                    return Box::pin(async move {
                        Ok(StepOutput::failed(format!("failed on {target}")))
                    });
                }
                Box::pin(async { Ok(StepOutput::ok("ok")) })
            }
        }

        let form_batch = || {
            vec![
                ActionStep::new(ActionKind::Click, "300,200"),
                ActionStep::new(ActionKind::TypeText, "hello@example.test"),
                ActionStep::new(ActionKind::Click, "Submit"),
            ]
        };

        // 1. Light executor: 3-step Click -> TypeText -> Click batch does ZERO full observes
        // between sub-steps and exactly ONE full observe at batch end (+1 initial = 2 total).
        let started = Instant::now();
        let mut orch_light = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            BatchCountingExecutor {
                use_light: true,
                fail_on_step: None,
                change_app_on_light_call: None,
                exec_calls: AtomicUsize::new(0),
                full_observes: AtomicUsize::new(0),
                light_observes: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: form_batch(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Submitted".into(),
                    usage: None,
                },
            ]),
        );
        let res = orch_light.run_goal("Fill and submit form").await.unwrap();
        let elapsed = started.elapsed();
        assert_eq!(res.steps_executed, 3);
        assert_eq!(
            orch_light.executor.full_observes.load(Ordering::SeqCst),
            2,
            "expected 1 initial full observe + 1 batch-end full observe, none mid-batch"
        );
        assert_eq!(
            orch_light.executor.light_observes.load(Ordering::SeqCst),
            2,
            "expected light probe between the 2 intermediate transitions"
        );
        assert!(
            elapsed < Duration::from_millis(420),
            "intra-batch micro-settle should finish well under old 450ms settle budget, took {elapsed:?}"
        );

        // 2. Non-light executor: still defers full observe until batch end (no mid-batch full
        // observes on consecutive in-app steps).
        let mut orch_plain = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            BatchCountingExecutor {
                use_light: false,
                fail_on_step: None,
                change_app_on_light_call: None,
                exec_calls: AtomicUsize::new(0),
                full_observes: AtomicUsize::new(0),
                light_observes: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: form_batch(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Submitted".into(),
                    usage: None,
                },
            ]),
        );
        let res_plain = orch_plain.run_goal("Fill and submit form").await.unwrap();
        assert_eq!(res_plain.steps_executed, 3);
        assert_eq!(orch_plain.executor.full_observes.load(Ordering::SeqCst), 2);
        assert_eq!(orch_plain.executor.light_observes.load(Ordering::SeqCst), 0);

        // 3. Sub-step failure mid-batch: drops remaining steps and triggers immediate full observe.
        let mut orch_fail = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            BatchCountingExecutor {
                use_light: true,
                fail_on_step: Some(2),
                change_app_on_light_call: None,
                exec_calls: AtomicUsize::new(0),
                full_observes: AtomicUsize::new(0),
                light_observes: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: form_batch(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Recovered".into(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Recovered".into(),
                    usage: None,
                },
            ]),
        );
        let res_fail = orch_fail.run_goal("Fill and submit form").await.unwrap();
        assert_eq!(res_fail.steps_executed, 1);
        assert_eq!(
            orch_fail.executor.exec_calls.load(Ordering::SeqCst),
            2,
            "step 3 must be skipped after step 2 fails"
        );
        assert_eq!(
            orch_fail.executor.full_observes.load(Ordering::SeqCst),
            2,
            "initial observe + immediate full recovery observe on step failure"
        );

        // 4. App switch detected mid-batch: upgrades immediately to full observe.
        let mut orch_app_change = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            BatchCountingExecutor {
                use_light: true,
                fail_on_step: None,
                change_app_on_light_call: Some(1),
                exec_calls: AtomicUsize::new(0),
                full_observes: AtomicUsize::new(0),
                light_observes: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: form_batch(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Done after app change".into(),
                    usage: None,
                },
            ]),
        );
        let res_app = orch_app_change
            .run_goal("Fill and submit form")
            .await
            .unwrap();
        assert_eq!(res_app.steps_executed, 3);
        assert_eq!(
            orch_app_change
                .executor
                .full_observes
                .load(Ordering::SeqCst),
            3,
            "initial observe + mid-batch app-change full observe + batch-end full observe"
        );
    }

    #[tokio::test]
    async fn recoverable_missing_control_breaks_batch_reobserves_and_replans_while_safety_stays_fatal()
     {
        struct MissingControlExecutor {
            observes: AtomicUsize,
            executed_targets: Mutex<Vec<String>>,
        }

        impl StepExecutor for MissingControlExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.observes.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Calendar".into(),
                        window_title: "Custom Recurrence".into(),
                        visible_controls: vec!["[btn] \"OK\" (640,514)".into()],
                        ..WorldState::default()
                    })
                })
            }

            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                let target = step.target.clone();
                self.executed_targets.lock().unwrap().push(target.clone());
                Box::pin(async move {
                    if target == "M" {
                        Ok(StepOutput::failed(
                            "Could not locate UI control \"M\" by title; click its visible norm1000 (x,y) coordinates from the screenshot instead.",
                        ))
                    } else {
                        Ok(StepOutput::ok(format!("Clicked {target}")))
                    }
                })
            }
        }

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MissingControlExecutor {
                observes: AtomicUsize::new(0),
                executed_targets: Mutex::new(Vec::new()),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                // Turn 1: misses "M" by title; dependent "OK" step must be skipped.
                PlannerOutput::Steps {
                    steps: vec![
                        ActionStep::new(ActionKind::Click, "M").with_label("M"),
                        ActionStep::new(ActionKind::Click, "OK").with_label("OK"),
                    ],
                    usage: None,
                },
                // Turn 2: planner recovers using norm1000 coordinates and then clicks OK.
                PlannerOutput::Steps {
                    steps: vec![
                        ActionStep::new(ActionKind::Click, "412,312"),
                        ActionStep::new(ActionKind::Click, "OK").with_label("OK"),
                    ],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Selected Monday via coordinates and confirmed".into(),
                    usage: None,
                },
            ]),
        );

        let result = orch
            .run_goal("Set custom recurrence to Monday")
            .await
            .expect("recoverable missing control should replan and succeed");
        assert_eq!(result.steps_executed, 2);
        assert_eq!(
            *orch.executor.executed_targets.lock().unwrap(),
            vec!["M", "412,312", "OK"],
            "batch must break after missing control so OK only runs after coordinate recovery"
        );
        assert!(
            orch.executor.observes.load(Ordering::SeqCst) >= 3,
            "must trigger a fresh full observe after the recoverable failure"
        );
        assert!(
            result.history.iter().any(|rec| matches!(
                &rec.outcome,
                StepOutcome::Executed(out)
                    if !out.succeeded && out.summary.contains("Could not locate UI control \"M\"")
            )),
            "recoverable failure note must be recorded in history"
        );

        // SafetyGate hard-blocks (e.g. javascript: URL) must remain strictly non-recoverable.
        let mut blocked_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MissingControlExecutor {
                observes: AtomicUsize::new(0),
                executed_targets: Mutex::new(Vec::new()),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::OpenUrl, "javascript:alert(1)")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Should never reach turn 2".into(),
                    usage: None,
                },
            ]),
        );
        let err = blocked_orch
            .run_goal("Navigate to untrusted script address")
            .await
            .expect_err("SafetyGate hard-block must remain non-recoverable");
        assert!(
            matches!(err, OrchestratorError::HardBlocked { .. }),
            "expected HardBlocked, got {err:?}"
        );
    }

    #[tokio::test]
    async fn batched_click_then_type_text_on_password_field_is_hard_blocked_by_safety_gate() {
        struct PasswordBatchExecutor {
            clicked: AtomicBool,
            typed: AtomicBool,
            full_observes: AtomicUsize,
        }

        impl StepExecutor for PasswordBatchExecutor {
            fn uses_light_observe(&self) -> bool {
                true
            }

            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.full_observes.fetch_add(1, Ordering::SeqCst);
                let focused_role = if self.clicked.load(Ordering::SeqCst) {
                    Some("AXSecureTextField".into())
                } else {
                    None
                };
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Safari".into(),
                        window_title: "Sign In".into(),
                        page_host: "example.com".into(),
                        page_url: "https://example.com/login".into(),
                        visible_controls: vec![
                            "[input] \"Email\" (420,240)".into(),
                            "[input] \"Password\" val=\"[redacted]\" (420,310)".into(),
                        ],
                        focused_role,
                        ..WorldState::default()
                    })
                })
            }

            fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Safari".into(),
                        window_title: "Sign In".into(),
                        page_host: "example.com".into(),
                        page_url: "https://example.com/login".into(),
                        ..WorldState::default()
                    })
                })
            }

            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                match step.kind {
                    ActionKind::Click => {
                        self.clicked.store(true, Ordering::SeqCst);
                        Box::pin(async { Ok(StepOutput::ok("Clicked password coords")) })
                    }
                    ActionKind::TypeText => {
                        self.typed.store(true, Ordering::SeqCst);
                        Box::pin(async { Ok(StepOutput::ok("Typed secret")) })
                    }
                    _ => Box::pin(async { Ok(StepOutput::ok("ok")) }),
                }
            }
        }

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            PasswordBatchExecutor {
                clicked: AtomicBool::new(false),
                typed: AtomicBool::new(false),
                full_observes: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![PlannerOutput::Steps {
                steps: vec![
                    ActionStep::new(ActionKind::Click, "420,310"),
                    ActionStep::new(ActionKind::TypeText, "hunter2"),
                ],
                usage: None,
            }]),
        );

        let err = orch
            .run_goal("Sign in to the account")
            .await
            .expect_err("batched Click -> TypeText onto a password field must be hard-blocked");
        assert!(
            matches!(err, OrchestratorError::HardBlocked { .. }),
            "expected HardBlocked on batched password TypeText, got {err:?}"
        );
        assert!(
            !orch.executor.typed.load(Ordering::SeqCst),
            "TypeText must never execute into a password field"
        );
        assert!(
            orch.executor.full_observes.load(Ordering::SeqCst) >= 2,
            "must force a fresh full observe before TypeText when a password field is present"
        );
    }

    #[tokio::test]
    async fn zero_step_done_rejected_once_on_action_prompt_and_allowed_on_read_only_question() {
        // 1. Imperative action prompt: 0-step Done on Turn 1 is rejected once with guidance,
        // forcing the planner to execute an action before returning Done.
        let mut action_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(default_world()),
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Done {
                    summary: "Already done".into(),
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::OpenApp, "Terminal")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Opened Terminal and created the file".into(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Confirmed done".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let action_res = action_orch
            .run_goal("Open Terminal and create a file")
            .await
            .unwrap();
        assert_eq!(action_res.final_pose, CuePose::Done);
        assert_eq!(action_res.steps_executed, 1);
        assert!(
            action_res.history.iter().any(|r| {
                r.step.target == COMPLETION_GATE_TARGET
                    && matches!(
                        &r.outcome,
                        StepOutcome::Executed(out)
                            if out.summary.contains("No actions have been executed yet; perform the requested task before returning done.")
                    )
            }),
            "0-step done on imperative prompt must inject the zero-step completion gate notice"
        );

        // 2. Read-only question: 0-step Done on Turn 1 is accepted immediately.
        let mut query_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(default_world()),
            MockConfirmer::approving(),
            MockPlanner::new(vec![PlannerOutput::Done {
                summary: "Safari is currently open.".into(),
                usage: None,
            }]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let query_res = query_orch
            .run_goal("What app is currently open?")
            .await
            .unwrap();
        assert_eq!(query_res.final_pose, CuePose::Done);
        assert_eq!(query_res.steps_executed, 0);
        assert_eq!(query_res.summary, "Safari is currently open.");
        assert_eq!(query_orch.planner.call_count(), 1);
        assert!(
            query_res
                .history
                .iter()
                .all(|r| r.step.target != COMPLETION_GATE_TARGET),
            "read-only question must allow immediate 0-step done"
        );
    }

    #[tokio::test]
    async fn completion_gate_does_not_loop_after_submit_reloads_fresh_form() {
        struct ReloadingFormExecutor {
            step_num: AtomicUsize,
        }
        impl StepExecutor for ReloadingFormExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let n = self.step_num.load(Ordering::SeqCst);
                Box::pin(async move {
                    // After Submit is clicked (step >= 2), a fresh form loads with a new Submit
                    // button at different coordinates so detect_new_confirmation_surface would
                    // see a brand-new control string.
                    let submit_btn = if n >= 2 {
                        "[btn] \"Submit\" (500,760)".to_string()
                    } else {
                        "[btn] \"Submit\" (500,720)".to_string()
                    };
                    Ok(WorldState {
                        frontmost_app: "Safari".into(),
                        window_title: format!("Form round {n}"),
                        visible_controls: vec!["[slider] \"Value\" (300,400)".into(), submit_btn],
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.step_num.fetch_add(1, Ordering::SeqCst);
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        // 1. Drag slider + click Submit -> fresh form loads with a new Submit button -> Done is
        // accepted immediately without triggering UnpressedConfirmationDialog.
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            ReloadingFormExecutor {
                step_num: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![
                        ActionStep::new(ActionKind::Click, "__cue_drag__:200,400->380,400"),
                        ActionStep::new(ActionKind::Click, "Submit"),
                    ],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Adjusted slider and submitted".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let res = orch
            .run_goal("Set the slider and submit the form")
            .await
            .unwrap();
        assert_eq!(res.final_pose, CuePose::Done);
        assert_eq!(orch.planner.call_count(), 2);
        assert_eq!(
            res.history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            0,
            "CompletionGate must not trigger UnpressedConfirmationDialog after Submit already succeeded"
        );

        // 2. TypeText + Return also counts as committed since the last form edit.
        let mut return_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            ReloadingFormExecutor {
                step_num: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![
                        ActionStep::new(ActionKind::TypeText, "Buy milk"),
                        ActionStep::new(ActionKind::KeyCombo, "Return"),
                    ],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Added item".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let return_res = return_orch
            .run_goal("Add Buy milk to the list")
            .await
            .unwrap();
        assert_eq!(return_res.final_pose, CuePose::Done);
        assert_eq!(return_orch.planner.call_count(), 2);
        assert_eq!(
            return_res
                .history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            0
        );
    }

    #[tokio::test]
    async fn repeated_noop_named_click_triggers_coordinate_fallback_hint() {
        struct RecordingNamedClickPlanner {
            histories: Mutex<Vec<Vec<StepRecord>>>,
            turn: AtomicUsize,
        }
        impl ActionPlanner for RecordingNamedClickPlanner {
            fn next_plan<'a>(
                &'a self,
                _goal: &'a str,
                _state: &'a WorldState,
                history: &'a [StepRecord],
            ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
                self.histories.lock().unwrap().push(history.to_vec());
                let turn = self.turn.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    match turn {
                        0 | 1 => Ok(PlannerOutput::Steps {
                            steps: vec![ActionStep::new(ActionKind::Click, "M")],
                            usage: None,
                        }),
                        2 => Ok(PlannerOutput::Steps {
                            steps: vec![ActionStep::new(ActionKind::Click, "420,310")],
                            usage: None,
                        }),
                        _ => Ok(PlannerOutput::Done {
                            summary: "Clicked coordinates".into(),
                            usage: None,
                        }),
                    }
                })
            }
        }

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(default_world()),
            MockConfirmer::approving(),
            RecordingNamedClickPlanner {
                histories: Mutex::new(Vec::new()),
                turn: AtomicUsize::new(0),
            },
        )
        .with_recovery_config(RecoveryConfig {
            stall_warning_after: 2,
            stall_abort_after: 4,
            stall_reobserve_delay: Duration::from_millis(1),
            ..Default::default()
        });

        let res = orch.run_goal("Select Monday").await.unwrap();
        assert_eq!(res.final_pose, CuePose::Done);

        let histories = orch.planner.histories.lock().unwrap();
        assert!(
            histories.len() >= 3,
            "expected at least 3 planner turns, got {}",
            histories.len()
        );
        let expected_hint = "Clicking \"M\" by title had no visible effect; inspect the screenshot and click its exact norm1000 (x,y) coordinates instead (or press Escape/Return if dismissing a dialog).";
        assert!(
            histories[2].iter().any(|r| {
                r.step.target == STALL_WARNING_TARGET
                    && matches!(&r.outcome, StepOutcome::Executed(out) if out.summary.contains(expected_hint))
            }),
            "after 2 no-op named clicks on \"M\", turn 3 must receive the coordinate fallback hint: {:?}",
            histories[2]
        );
    }

    #[tokio::test]
    async fn completion_gate_rejects_premature_done_after_start_entry_action_once_with_fresh_observe()
     {
        struct WorkspaceLoadingExecutor {
            observes: AtomicUsize,
            steps: AtomicUsize,
        }
        impl StepExecutor for WorkspaceLoadingExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let n = self.observes.fetch_add(1, Ordering::SeqCst);
                let steps = self.steps.load(Ordering::SeqCst);
                Box::pin(async move {
                    let (title, controls) = if steps == 0 {
                        (
                            "Welcome".to_string(),
                            vec!["[btn] \"Start\" (500,520)".to_string()],
                        )
                    } else if n == 1 {
                        (
                            "Loading workspace".to_string(),
                            vec!["[text] \"Loading...\"".to_string()],
                        )
                    } else {
                        (
                            format!("Workspace ready {n}"),
                            vec!["[btn] \"Arrange item\" (300,400)".to_string()],
                        )
                    };
                    Ok(WorldState {
                        frontmost_app: "Browser".into(),
                        window_title: title,
                        visible_controls: controls,
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.steps.fetch_add(1, Ordering::SeqCst);
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            WorkspaceLoadingExecutor {
                observes: AtomicUsize::new(0),
                steps: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Start")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Started workspace".into(),
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Arrange item")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Arranged workspace items".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let res = orch
            .run_goal("Start the task and arrange the items")
            .await
            .unwrap();
        assert_eq!(res.final_pose, CuePose::Done);
        assert_eq!(res.summary, "Arranged workspace items");
        assert_eq!(orch.planner.call_count(), 4);
        // Initial observe + post-Start observe + fresh visual-check observe + post-Arrange observe.
        assert!(
            orch.executor.observes.load(Ordering::SeqCst) >= 4,
            "entry-only completion check must trigger a fresh observe() before the next planner turn"
        );
        let gate_records: Vec<&StepRecord> = res
            .history
            .iter()
            .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
            .collect();
        assert_eq!(gate_records.len(), 1);
        assert!(
            matches!(
                &gate_records[0].outcome,
                StepOutcome::Executed(out)
                    if out.summary.contains("You only triggered a Start/entry action; inspect the current screenshot carefully and complete the actual task before returning done.")
            ),
            "{:?}",
            gate_records[0].outcome
        );

        // Coordinate click on a visible Start button followed by two Done turns rejects once
        // and never loops.
        let mut coord_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            WorkspaceLoadingExecutor {
                observes: AtomicUsize::new(0),
                steps: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "500,520")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Clicked start".into(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Confirmed complete".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let coord_res = coord_orch
            .run_goal("Begin and complete the workflow")
            .await
            .unwrap();
        assert_eq!(coord_res.final_pose, CuePose::Done);
        assert_eq!(coord_res.summary, "Confirmed complete");
        assert_eq!(coord_orch.planner.call_count(), 3);
        assert_eq!(
            coord_res
                .history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn completion_gate_verifies_unverified_drag_once_and_accepts_confirmed_done() {
        // 1. Actively changing canvas after a drag rejects `done` up to MAX_MOTION_CHECK_REJECTIONS
        //    (3) with the active-motion prompt, then accepts on the 4th `done` so it never loops.
        struct ActiveCanvasDragExecutor {
            observes: AtomicUsize,
        }
        impl StepExecutor for ActiveCanvasDragExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let n = self.observes.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Browser".into(),
                        window_title: format!("Canvas frame {n}"),
                        visible_controls: vec!["[canvas] \"Drawing surface\" (500,500)".into()],
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        let mut active_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            ActiveCanvasDragExecutor {
                observes: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(
                        ActionKind::Click,
                        "__cue_drag__:180,320->520,320",
                    )],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Drew path".into(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Still checking".into(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Still checking 2".into(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Verified path and motion completed".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let active_res = active_orch
            .run_goal("Draw a bridge across the gap")
            .await
            .unwrap();
        assert_eq!(active_res.final_pose, CuePose::Done);
        assert_eq!(active_res.summary, "Verified path and motion completed");
        assert_eq!(active_orch.planner.call_count(), 5);
        let gate_records: Vec<&StepRecord> = active_res
            .history
            .iter()
            .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
            .collect();
        assert_eq!(gate_records.len(), MAX_MOTION_CHECK_REJECTIONS);
        for rec in &gate_records {
            assert!(
                matches!(
                    &rec.outcome,
                    StepOutcome::Executed(out)
                        if out.summary.contains("Screen is still actively changing (live animation, motion, or timer in progress). Do not finish yet: use wait or take the next action until the task visibly reaches its final state.")
                ),
                "{:?}",
                rec.outcome
            );
        }

        // 2. Static canvas after a drag accepts `done` immediately on the first `done` turn.
        struct StaticCanvasDragExecutor {
            steps: AtomicUsize,
            observes: AtomicUsize,
        }
        impl StepExecutor for StaticCanvasDragExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.observes.fetch_add(1, Ordering::SeqCst);
                let stepped = self.steps.load(Ordering::SeqCst) > 0;
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Browser".into(),
                        window_title: if stepped {
                            "Canvas settled".into()
                        } else {
                            "Canvas initial".into()
                        },
                        visible_controls: vec!["[canvas] \"Drawing surface\" (500,500)".into()],
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.steps.fetch_add(1, Ordering::SeqCst);
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        let mut static_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            StaticCanvasDragExecutor {
                steps: AtomicUsize::new(0),
                observes: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(
                        ActionKind::Click,
                        "__cue_drag__:180,320->520,320",
                    )],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Static drawing complete".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let static_res = static_orch
            .run_goal("Draw a line on the static canvas")
            .await
            .unwrap();
        assert_eq!(static_res.final_pose, CuePose::Done);
        assert_eq!(static_res.summary, "Static drawing complete");
        assert_eq!(static_orch.planner.call_count(), 2);
        assert_eq!(
            static_res
                .history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            0
        );
    }

    #[tokio::test]
    async fn fair_step_accounting_for_multi_action_batches_under_dynamic_budget() {
        struct BatchProgressExecutor {
            steps: AtomicUsize,
        }
        impl StepExecutor for BatchProgressExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let s = self.steps.load(Ordering::SeqCst);
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Browser".into(),
                        window_title: format!("Form progress {s}"),
                        page_url: format!("https://example.com/step/{s}"),
                        visible_controls: vec![format!("[input] \"Field {s}\" (300,200)")],
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.steps.fetch_add(1, Ordering::SeqCst);
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        let make_five_step_batch = |idx: usize| PlannerOutput::Steps {
            steps: vec![
                ActionStep::new(ActionKind::Click, format!("Field {idx}")),
                ActionStep::new(ActionKind::TypeText, format!("Value {idx}")),
                ActionStep::new(ActionKind::KeyCombo, "Tab"),
                ActionStep::new(ActionKind::TypeText, format!("Second {idx}")),
                ActionStep::new(ActionKind::KeyCombo, "Return"),
            ],
            usage: None,
        };

        // Dynamic budget enabled with max_steps=6: 4 turns x 5 steps = 20 executed steps,
        // charging only 2 step-equivalents per batch (8 budget units total, 1 extension).
        let mut dynamic_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            BatchProgressExecutor {
                steps: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                make_five_step_batch(1),
                make_five_step_batch(2),
                make_five_step_batch(3),
                make_five_step_batch(4),
                PlannerOutput::Done {
                    summary: "All four batches complete".into(),
                    usage: None,
                },
            ]),
        )
        .with_config(OrchestratorConfig {
            max_steps: 6,
            estimated_step_cost_usd: 0.0,
        })
        .with_dynamic_budget(DynamicBudgetConfig {
            enabled: true,
            extension_step: 4,
            hard_cap: 20,
        });

        let res = dynamic_orch
            .run_goal("Fill four multi-field entries")
            .await
            .unwrap();
        assert_eq!(res.final_pose, CuePose::Done);
        assert_eq!(res.steps_executed, 20);
        assert_eq!(dynamic_orch.last_budget_extensions(), 1);

        // Fixed max_steps=6 (dynamic budget disabled) still enforces exact step cap.
        let mut fixed_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            BatchProgressExecutor {
                steps: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![make_five_step_batch(1), make_five_step_batch(2)]),
        )
        .with_config(OrchestratorConfig {
            max_steps: 6,
            estimated_step_cost_usd: 0.0,
        });
        let err = fixed_orch
            .run_goal("Fill entries with strict step cap")
            .await
            .unwrap_err();
        assert!(matches!(err, OrchestratorError::MaxStepsExceeded(6)));
    }

    #[tokio::test]
    async fn missing_ax_title_click_recovery_injects_coordinate_guidance_without_crashing() {
        struct CanvasTitleMissExecutor {
            succeeded_steps: AtomicUsize,
        }
        impl StepExecutor for CanvasTitleMissExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let s = self.succeeded_steps.load(Ordering::SeqCst);
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Browser".into(),
                        window_title: format!("Interactive canvas {s}"),
                        page_url: "https://example.com/canvas".into(),
                        visible_controls: vec!["[canvas] \"Surface\" (500,500)".into()],
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                let target = step.target.clone();
                if step.kind == ActionKind::Click
                    && parse_xy_pair(&target).is_none()
                    && target != "Start"
                {
                    return Box::pin(async move {
                        Ok(StepOutput::failed(format!(
                            "Could not locate UI control \"{target}\" by title; click its visible norm1000 (x,y) coordinates instead."
                        )))
                    });
                }
                self.succeeded_steps.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move { Ok(StepOutput::ok(format!("Clicked {target}"))) })
            }
        }

        // Prior progress ("Start"), then 3 missing AX title misses ("2", "2", "2") on a canvas
        // must NOT crash; then switching to norm1000 coordinates ("520,410") succeeds cleanly.
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            CanvasTitleMissExecutor {
                succeeded_steps: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Start")],
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "2")],
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "2")],
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "2")],
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "520,410")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Selected target via coordinates".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let res = orch
            .run_goal("Start and select the second target on the canvas")
            .await
            .unwrap();
        assert_eq!(res.final_pose, CuePose::Done);
        assert_eq!(res.summary, "Selected target via coordinates");
        assert_eq!(res.steps_executed, 2);
        let recovery_notes: Vec<&StepRecord> = res
            .history
            .iter()
            .filter(|r| {
                r.step.target == STALL_WARNING_TARGET
                    && matches!(
                        &r.outcome,
                        StepOutcome::Executed(out)
                            if out.summary.contains("Control \"2\" is not an accessibility element; you MUST use norm1000 integer coordinates \"x,y\" (or a keyboard shortcut) instead of a title string.")
                    )
            })
            .collect();
        assert_eq!(recovery_notes.len(), 3);
    }

    #[tokio::test]
    async fn completion_gate_bypasses_visual_check_for_terminal_commits_and_read_only_goals() {
        struct CountingFastExecutor {
            observes: AtomicUsize,
            steps: AtomicUsize,
        }
        impl StepExecutor for CountingFastExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let n = self.observes.fetch_add(1, Ordering::SeqCst);
                let s = self.steps.load(Ordering::SeqCst);
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Browser".into(),
                        window_title: format!("Fast form {s}-{n}"),
                        visible_controls: vec![
                            "[input] \"Name\" (300,200)".into(),
                            "[btn] \"Submit\" (300,300)".into(),
                        ],
                        ..Default::default()
                    })
                })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.steps.fetch_add(1, Ordering::SeqCst);
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        // 1. Clicking Submit and returning Done incurs zero extra turns and zero extra observes.
        let mut submit_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            CountingFastExecutor {
                observes: AtomicUsize::new(0),
                steps: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Submit")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Submitted".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let submit_res = submit_orch.run_goal("Submit the form").await.unwrap();
        assert_eq!(submit_res.final_pose, CuePose::Done);
        assert_eq!(submit_orch.planner.call_count(), 2);
        assert_eq!(submit_orch.executor.observes.load(Ordering::SeqCst), 2);
        assert_eq!(
            submit_res
                .history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            0
        );

        // 2. TypeText + Return and returning Done incurs zero extra turns and zero extra observes.
        let mut return_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            CountingFastExecutor {
                observes: AtomicUsize::new(0),
                steps: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![
                        ActionStep::new(ActionKind::TypeText, "Alice"),
                        ActionStep::new(ActionKind::KeyCombo, "Return"),
                    ],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Entered name".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let return_res = return_orch
            .run_goal("Enter Alice and submit")
            .await
            .unwrap();
        assert_eq!(return_res.final_pose, CuePose::Done);
        assert_eq!(return_orch.planner.call_count(), 2);
        assert_eq!(return_orch.executor.observes.load(Ordering::SeqCst), 2);
        assert_eq!(
            return_res
                .history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            0
        );

        // 3. Read-only question after an entry action bypasses the visual completion check.
        let mut readonly_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            CountingFastExecutor {
                observes: AtomicUsize::new(0),
                steps: AtomicUsize::new(0),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Next")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "The next page shows two fields.".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let readonly_res = readonly_orch
            .run_goal("What is shown on the next page?")
            .await
            .unwrap();
        assert_eq!(readonly_res.final_pose, CuePose::Done);
        assert_eq!(readonly_orch.planner.call_count(), 2);
        assert_eq!(readonly_orch.executor.observes.load(Ordering::SeqCst), 2);
        assert_eq!(
            readonly_res
                .history
                .iter()
                .filter(|r| r.step.target == COMPLETION_GATE_TARGET)
                .count(),
            0
        );
    }

    #[tokio::test]
    async fn active_motion_skips_simple_button_clicks_and_fires_after_unverified_drag() {
        // Executor whose visual state ticks on every observe (simulating a small HUD timer)
        // so ActiveMotion will fire if and only if should_run_motion_check returns true.
        struct TickingTimerExecutor {
            observes: AtomicUsize,
            controls: Vec<String>,
        }

        impl StepExecutor for TickingTimerExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                let n = self.observes.fetch_add(1, Ordering::SeqCst);
                let controls = self.controls.clone();
                Box::pin(async move {
                    Ok(WorldState {
                        frontmost_app: "Safari".into(),
                        window_title: format!("Timer {n}s"),
                        page_url: "https://example.org/app".into(),
                        visible_controls: controls,
                        ..Default::default()
                    })
                })
            }

            fn last_observation_visibly_changed(&self) -> Option<bool> {
                Some(true)
            }

            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        // 1. Simple button / dialog click sequence: ActiveMotion must NOT fire.
        let mut click_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            TickingTimerExecutor {
                observes: AtomicUsize::new(0),
                controls: vec![
                    "[btn] \"One\" (200,200)".into(),
                    "[btn] \"Two\" (300,200)".into(),
                ],
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![
                        ActionStep::new(ActionKind::Click, "One"),
                        ActionStep::new(ActionKind::Click, "Two"),
                    ],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Clicked One then Two.".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let click_res = click_orch
            .run_goal("Click button One and then button Two")
            .await
            .unwrap();
        assert_eq!(click_res.final_pose, CuePose::Done);
        assert_eq!(click_orch.planner.call_count(), 2);
        assert_eq!(
            click_res
                .history
                .iter()
                .filter(|r| r.step.label.as_deref() == Some("Completion gate (ActiveMotion)"))
                .count(),
            0,
            "ActiveMotion must not fire after a simple button click sequence"
        );

        // 2. Unverified drag with live motion: ActiveMotion MUST fire once, then accept Done
        // after a terminal commit button is clicked.
        let mut drag_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            TickingTimerExecutor {
                observes: AtomicUsize::new(0),
                controls: vec!["[slider] \"Volume\" (300,300)".into()],
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(
                        ActionKind::Click,
                        "__cue_drag__:200,300->400,300@240",
                    )],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Dragged slider.".into(),
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Submit")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Dragged slider and submitted.".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::full());

        let drag_res = drag_orch
            .run_goal("Drag the volume slider to the right")
            .await
            .unwrap();
        assert_eq!(drag_res.final_pose, CuePose::Done);
        assert_eq!(
            drag_res
                .history
                .iter()
                .filter(|r| r.step.label.as_deref() == Some("Completion gate (ActiveMotion)"))
                .count(),
            1,
            "ActiveMotion must fire once after an unverified drag with motion, then stop after Submit"
        );
    }

    struct ContextRecordingPlanner {
        decisions: Mutex<VecDeque<PlanDecision>>,
        seen_milestones: Arc<Mutex<Vec<Vec<String>>>>,
        seen_active_plans: Arc<Mutex<Vec<Option<String>>>>,
    }

    impl ContextRecordingPlanner {
        #[allow(clippy::type_complexity)]
        fn new(
            decisions: Vec<PlanDecision>,
        ) -> (
            Self,
            Arc<Mutex<Vec<Vec<String>>>>,
            Arc<Mutex<Vec<Option<String>>>>,
        ) {
            let seen_milestones = Arc::new(Mutex::new(Vec::new()));
            let seen_active_plans = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    decisions: Mutex::new(decisions.into()),
                    seen_milestones: Arc::clone(&seen_milestones),
                    seen_active_plans: Arc::clone(&seen_active_plans),
                },
                seen_milestones,
                seen_active_plans,
            )
        }
    }

    impl ActionPlanner for ContextRecordingPlanner {
        fn next_plan<'a>(
            &'a self,
            _goal: &'a str,
            _state: &'a WorldState,
            _history: &'a [StepRecord],
        ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
            Box::pin(async move {
                Ok(self
                    .decisions
                    .lock()
                    .unwrap()
                    .pop_front()
                    .map(|d| d.output)
                    .unwrap_or(PlannerOutput::Done {
                        summary: "done".into(),
                        usage: None,
                    }))
            })
        }

        fn next_plan_with_context<'a>(
            &'a self,
            _goal: &'a str,
            _state: &'a WorldState,
            _history: &'a [StepRecord],
            context: PlannerContext<'a>,
        ) -> BoxFuture<'a, Result<PlanDecision, OrchestratorError>> {
            Box::pin(async move {
                self.seen_milestones
                    .lock()
                    .unwrap()
                    .push(context.milestones.to_vec());
                self.seen_active_plans
                    .lock()
                    .unwrap()
                    .push(context.active_plan.map(str::to_string));
                Ok(self
                    .decisions
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or(PlanDecision {
                        output: PlannerOutput::Done {
                            summary: "done".into(),
                            usage: None,
                        },
                        note: None,
                    }))
            })
        }
    }

    struct MockReflector {
        verdicts: Mutex<VecDeque<ReflectorVerdict>>,
        triggers: Arc<Mutex<Vec<ReflectorTrigger>>>,
    }

    impl MockReflector {
        fn new(verdicts: Vec<ReflectorVerdict>) -> (Arc<Self>, Arc<Mutex<Vec<ReflectorTrigger>>>) {
            let triggers = Arc::new(Mutex::new(Vec::new()));
            (
                Arc::new(Self {
                    verdicts: Mutex::new(verdicts.into()),
                    triggers: Arc::clone(&triggers),
                }),
                triggers,
            )
        }
    }

    impl ActionReflector for MockReflector {
        fn reflect<'a>(
            &'a self,
            _goal: &'a str,
            _world: &'a WorldState,
            _history: &'a [StepRecord],
            _milestones: &'a [String],
            trigger_reason: ReflectorTrigger,
        ) -> BoxFuture<'a, Result<ReflectorVerdict, OrchestratorError>> {
            Box::pin(async move {
                self.triggers.lock().unwrap().push(trigger_reason);
                Ok(self
                    .verdicts
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or(ReflectorVerdict {
                        task_completed: true,
                        should_continue: false,
                        next_action_plan: None,
                        summary: Some("Verified complete".into()),
                    }))
            })
        }
    }

    #[tokio::test]
    async fn model_authored_notes_are_deduplicated_and_anchored_in_compacted_milestones() {
        // Unit check of anchor-first + newest-15 compaction and case-insensitive dedupe.
        let mut compacted = Vec::new();
        record_milestone(&mut compacted, "anchor: opened table");
        record_milestone(&mut compacted, "  ANCHOR:   opened table ");
        for idx in 1..=20 {
            record_milestone(&mut compacted, &format!("filled row {idx}"));
        }
        assert_eq!(compacted.len(), MAX_COMPACTED_MILESTONES);
        assert_eq!(compacted[0], "anchor: opened table");
        assert_eq!(compacted[1], "filled row 6");
        assert_eq!(compacted.last().unwrap(), "filled row 20");

        // End-to-end check through Orchestrator::run_goal.
        let (planner, seen_milestones, _) = ContextRecordingPlanner::new(vec![
            PlanDecision {
                output: PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Row 1")],
                    usage: None,
                },
                note: Some("filled row 1/3".into()),
            },
            PlanDecision {
                output: PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Row 2")],
                    usage: None,
                },
                note: Some("  Filled Row 1/3  ".into()),
            },
            PlanDecision {
                output: PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Row 3")],
                    usage: None,
                },
                note: Some("filled row 3/3".into()),
            },
            PlanDecision {
                output: PlannerOutput::Done {
                    summary: "Filled all rows.".into(),
                    usage: None,
                },
                note: None,
            },
        ]);

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(WorldState {
                frontmost_app: "Editor".into(),
                window_title: "Sheet".into(),
                ..Default::default()
            }),
            MockConfirmer::approving(),
            planner,
        )
        .with_completion_gate(CompletionGateConfig::disabled());

        let result = orch.run_goal("Fill rows 1 through 3").await.unwrap();
        assert_eq!(result.final_pose, CuePose::Done);
        assert_eq!(
            orch.last_milestones(),
            &["filled row 1/3".to_string(), "filled row 3/3".to_string()]
        );
        let snapshots = seen_milestones.lock().unwrap().clone();
        assert_eq!(snapshots.len(), 4);
        assert!(snapshots[0].is_empty());
        assert_eq!(snapshots[1], vec!["filled row 1/3"]);
        assert_eq!(snapshots[2], vec!["filled row 1/3"]);
        assert_eq!(snapshots[3], vec!["filled row 1/3", "filled row 3/3"]);
    }

    #[tokio::test]
    async fn action_reflector_rejects_premature_done_injects_plan_and_accepts_when_complete() {
        let (planner, _, seen_active_plans) = ContextRecordingPlanner::new(vec![
            PlanDecision {
                output: PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Row 1")],
                    usage: None,
                },
                note: Some("row 1 done".into()),
            },
            PlanDecision {
                output: PlannerOutput::Done {
                    summary: "Finished early.".into(),
                    usage: None,
                },
                note: None,
            },
            PlanDecision {
                output: PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Row 2")],
                    usage: None,
                },
                note: Some("row 2 done".into()),
            },
            PlanDecision {
                output: PlannerOutput::Done {
                    summary: "Finished all rows.".into(),
                    usage: None,
                },
                note: None,
            },
        ]);

        let (reflector, triggers) = MockReflector::new(vec![
            ReflectorVerdict {
                task_completed: false,
                should_continue: true,
                next_action_plan: Some("Fill Row 2 before finishing".into()),
                summary: Some("Row 2 is still empty".into()),
            },
            ReflectorVerdict {
                task_completed: true,
                should_continue: false,
                next_action_plan: None,
                summary: Some("Both rows are complete".into()),
            },
        ]);

        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(WorldState {
                frontmost_app: "Editor".into(),
                window_title: "Table".into(),
                ..Default::default()
            }),
            MockConfirmer::approving(),
            planner,
        )
        .with_completion_gate(CompletionGateConfig::disabled())
        .with_reflector(reflector);

        let res = orch.run_goal("Fill both rows in the table").await.unwrap();
        assert_eq!(res.final_pose, CuePose::Done);
        assert_eq!(res.steps_executed, 2);
        assert_eq!(
            triggers.lock().unwrap().as_slice(),
            &[ReflectorTrigger::System1Done, ReflectorTrigger::System1Done]
        );
        let plans = seen_active_plans.lock().unwrap().clone();
        assert_eq!(plans[0], None);
        assert_eq!(plans[1], None);
        assert_eq!(plans[2].as_deref(), Some("Fill Row 2 before finishing"));
        assert_eq!(orch.last_active_plan(), Some("Fill Row 2 before finishing"));
    }

    #[tokio::test]
    async fn action_reflector_is_bypassed_on_fast_committed_tasks_and_capped_on_rejections() {
        // 1. Fast <=4-turn task ending with Submit bypasses System 2 completely (0 reflector calls).
        let (reflector_submit, triggers_submit) = MockReflector::new(vec![]);
        let mut submit_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(WorldState {
                frontmost_app: "Browser".into(),
                window_title: "Form".into(),
                ..Default::default()
            }),
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Submit")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Submitted.".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::disabled())
        .with_reflector(reflector_submit);
        let submit_res = submit_orch.run_goal("Submit the form").await.unwrap();
        assert_eq!(submit_res.final_pose, CuePose::Done);
        assert!(
            triggers_submit.lock().unwrap().is_empty(),
            "fast committed Submit task must bypass System 2 completely"
        );

        // 2. Fast <=4-turn task ending with TypeText + Return bypasses System 2 completely.
        let (reflector_return, triggers_return) = MockReflector::new(vec![]);
        let mut return_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(WorldState {
                frontmost_app: "Browser".into(),
                window_title: "Search".into(),
                ..Default::default()
            }),
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![
                        ActionStep::new(ActionKind::TypeText, "query"),
                        ActionStep::new(ActionKind::KeyCombo, "Return"),
                    ],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Searched.".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::disabled())
        .with_reflector(reflector_return);
        let return_res = return_orch.run_goal("Search for query").await.unwrap();
        assert_eq!(return_res.final_pose, CuePose::Done);
        assert!(
            triggers_return.lock().unwrap().is_empty(),
            "fast TypeText + Return task must bypass System 2 completely"
        );

        // 3. System 2 done rejections are capped at MAX_REFLECTOR_DONE_REJECTIONS (2).
        let (reflector_cap, triggers_cap) = MockReflector::new(vec![
            ReflectorVerdict {
                task_completed: false,
                should_continue: true,
                next_action_plan: Some("Try again 1".into()),
                summary: None,
            },
            ReflectorVerdict {
                task_completed: false,
                should_continue: true,
                next_action_plan: Some("Try again 2".into()),
                summary: None,
            },
            ReflectorVerdict {
                task_completed: false,
                should_continue: true,
                next_action_plan: Some("Should never be reached".into()),
                summary: None,
            },
        ]);
        let mut cap_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(WorldState {
                frontmost_app: "Editor".into(),
                window_title: "Doc 1".into(),
                ..Default::default()
            }),
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "Cell A1")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Done 1".into(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Done 2".into(),
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Done 3".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::disabled())
        .with_reflector(reflector_cap);
        let cap_res = cap_orch.run_goal("Update the document").await.unwrap();
        assert_eq!(cap_res.final_pose, CuePose::Done);
        assert_eq!(
            triggers_cap.lock().unwrap().len(),
            MAX_REFLECTOR_DONE_REJECTIONS,
            "System 2 done rejections must be strictly capped at MAX_REFLECTOR_DONE_REJECTIONS"
        );
    }

    #[test]
    fn typed_loop_detector_catches_nearby_no_change_ab_cycle_and_scroll_oscillation() {
        let state_a = WorldState {
            frontmost_app: "Browser".into(),
            window_title: "Page A".into(),
            visible_controls: vec!["[c1 btn \"Submit\" (500,720)]".into()],
            ..Default::default()
        };
        let state_b = WorldState {
            frontmost_app: "Browser".into(),
            window_title: "Page B".into(),
            visible_controls: vec!["[c1 btn \"Back\" (100,100)]".into()],
            ..Default::default()
        };
        let fp_a = world_fingerprint(&state_a);
        let fp_b = world_fingerprint(&state_b);

        // (a) nearby_no_change: two consecutive clicks within 40 norm1000 units with no change.
        let mut nearby = LoopDetector::default();
        nearby.record(
            &ActionStep::new(ActionKind::Click, "420,310"),
            false,
            true,
            fp_a.clone(),
        );
        assert_eq!(nearby.detect(), None);
        nearby.record(
            &ActionStep::new(ActionKind::Click, "440,325"),
            false,
            true,
            fp_a.clone(),
        );
        assert_eq!(nearby.detect(), Some(LoopPattern::NearbyNoChange));
        assert!(
            LoopPattern::NearbyNoChange
                .validation_feedback()
                .contains("validationFeedback(nearby_no_change)")
        );

        // A click > 40 units away or with visibly_changed=true does NOT trip nearby_no_change.
        let mut far = LoopDetector::default();
        far.record(
            &ActionStep::new(ActionKind::Click, "420,310"),
            false,
            true,
            fp_a.clone(),
        );
        far.record(
            &ActionStep::new(ActionKind::Click, "500,310"),
            false,
            true,
            fp_a.clone(),
        );
        assert_eq!(far.detect(), None);

        let mut visible_change = LoopDetector::default();
        visible_change.record(
            &ActionStep::new(ActionKind::Click, "420,310"),
            false,
            true,
            fp_a.clone(),
        );
        visible_change.record(
            &ActionStep::new(ActionKind::Click, "425,312"),
            true,
            true,
            fp_a.clone(),
        );
        assert_eq!(visible_change.detect(), None);

        // (b) ab_cycle: A -> B -> A -> B with no net progress (world_after[3] == world_after[1]).
        let mut ab = LoopDetector::default();
        let step_a = ActionStep::new(ActionKind::Click, "c1");
        let step_b = ActionStep::new(ActionKind::Click, "c2");
        ab.record(&step_a, true, false, fp_b.clone());
        ab.record(&step_b, true, false, fp_a.clone());
        ab.record(&step_a, true, false, fp_b.clone());
        assert_eq!(ab.detect(), None);
        ab.record(&step_b, true, false, fp_a.clone());
        assert_eq!(ab.detect(), Some(LoopPattern::AbCycle));
        assert!(
            LoopPattern::AbCycle
                .validation_feedback()
                .contains("validationFeedback(ab_cycle)")
        );

        // (c) scroll_oscillation: scroll down then immediately scroll up on the same target.
        let mut scroll = LoopDetector::default();
        scroll.record(
            &ActionStep::new(ActionKind::KeyCombo, "__cue_scroll__:500,400:0,-300"),
            true,
            false,
            fp_a.clone(),
        );
        assert_eq!(scroll.detect(), None);
        scroll.record(
            &ActionStep::new(ActionKind::KeyCombo, "__cue_scroll__:505,402:0,300"),
            true,
            false,
            fp_a,
        );
        assert_eq!(scroll.detect(), Some(LoopPattern::ScrollOscillation));
        assert!(
            LoopPattern::ScrollOscillation
                .validation_feedback()
                .contains("validationFeedback(scroll_oscillation)")
        );

        // Verify zero em/en dashes across all validationFeedback messages.
        for pat in [
            LoopPattern::NearbyNoChange,
            LoopPattern::AbCycle,
            LoopPattern::ScrollOscillation,
        ] {
            assert!(!pat.validation_feedback().contains('\u{2014}'));
            assert!(!pat.validation_feedback().contains('\u{2013}'));
        }
    }

    #[tokio::test]
    async fn orchestrator_injects_validation_feedback_on_nearby_no_change_and_scroll_oscillation() {
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(WorldState {
                frontmost_app: "Browser".into(),
                window_title: "Widget".into(),
                visible_controls: vec!["[c1 btn \"Submit\" (500,720)]".into()],
                ..Default::default()
            }),
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "420,310")],
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "435,318")],
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(
                        ActionKind::KeyCombo,
                        "__cue_scroll__:500,400:0,-240",
                    )],
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(
                        ActionKind::KeyCombo,
                        "__cue_scroll__:500,400:0,240",
                    )],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Switched modality and finished".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::disabled());

        let result = orch.run_goal("Complete the widget").await.unwrap();
        assert_eq!(result.final_pose, CuePose::Done);
        let feedback_messages: Vec<&str> = result
            .history
            .iter()
            .filter(|r| r.step.target == VALIDATION_FEEDBACK_TARGET)
            .filter_map(|r| match &r.outcome {
                StepOutcome::Executed(out) => Some(out.summary.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            feedback_messages
                .iter()
                .any(|m| m.contains("validationFeedback(nearby_no_change)")),
            "expected nearby_no_change feedback in history: {feedback_messages:?}"
        );
        assert!(
            feedback_messages
                .iter()
                .any(|m| m.contains("validationFeedback(scroll_oscillation)")),
            "expected scroll_oscillation feedback in history: {feedback_messages:?}"
        );
    }

    #[tokio::test]
    async fn ended_with_terminal_commit_matches_control_id_by_label_or_visible_control() {
        let submit_state = WorldState {
            frontmost_app: "Browser".into(),
            window_title: "Form".into(),
            visible_controls: vec![
                "[c1 input \"Name\" (300,200)]".into(),
                "[c4 btn \"Submit\" (500,720)]".into(),
                "[c5 btn \"Finish\" (500,780)]".into(),
                "[c6 btn \"Submit\" disabled (500,840)]".into(),
                "[c7 btn \"Next\" (500,900)]".into(),
            ],
            ..Default::default()
        };

        // 1. Control ID target with terminal commit label on the step itself.
        let with_label = vec![(
            ActionStep::new(ActionKind::Click, "c4").with_label("Submit"),
            WorldState::default(),
        )];
        assert!(ended_with_terminal_commit(&with_label));

        // 2. Control ID target without step.label resolves against state_before.visible_controls.
        let by_control_id = vec![(
            ActionStep::new(ActionKind::Click, "c4"),
            submit_state.clone(),
        )];
        assert!(ended_with_terminal_commit(&by_control_id));

        // 3. Finish control ID also counts as terminal commit.
        let finish_id = vec![(
            ActionStep::new(ActionKind::Click, "c5"),
            submit_state.clone(),
        )];
        assert!(ended_with_terminal_commit(&finish_id));

        // 4. Disabled Submit control ID does NOT count as terminal commit.
        let disabled_id = vec![(
            ActionStep::new(ActionKind::Click, "c6"),
            submit_state.clone(),
        )];
        assert!(!ended_with_terminal_commit(&disabled_id));

        // 5. Non-terminal control ID (Next) does NOT count as terminal commit.
        let next_id = vec![(
            ActionStep::new(ActionKind::Click, "c7"),
            submit_state.clone(),
        )];
        assert!(!ended_with_terminal_commit(&next_id));

        // 6. End-to-end: short <= 4-turn run ending in Click("c4") bypasses System 2 reflector.
        struct CountingReflector {
            calls: Arc<AtomicUsize>,
        }
        impl ActionReflector for CountingReflector {
            fn reflect<'a>(
                &'a self,
                _goal: &'a str,
                _world: &'a WorldState,
                _history: &'a [StepRecord],
                _milestones: &'a [String],
                _trigger_reason: ReflectorTrigger,
            ) -> BoxFuture<'a, Result<ReflectorVerdict, OrchestratorError>> {
                let calls = Arc::clone(&self.calls);
                Box::pin(async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(ReflectorVerdict {
                        task_completed: false,
                        should_continue: true,
                        next_action_plan: Some("Retry".into()),
                        summary: Some("Should not be called".into()),
                    })
                })
            }
        }

        let reflect_calls = Arc::new(AtomicUsize::new(0));
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            MockExecutor::new(submit_state),
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "c4")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Submitted".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig::disabled())
        .with_reflector(Arc::new(CountingReflector {
            calls: Arc::clone(&reflect_calls),
        }));

        let result = orch.run_goal("Submit the form").await.unwrap();
        assert_eq!(result.final_pose, CuePose::Done);
        assert_eq!(
            reflect_calls.load(Ordering::SeqCst),
            0,
            "short cN terminal commit must bypass System 2 reflector via fast_committed_done"
        );
    }

    #[tokio::test]
    async fn observe_settled_does_single_observe_without_polling_for_wait_and_drag() {
        struct CountingLightExecutor {
            full_observes: AtomicUsize,
            light_observes: AtomicUsize,
            state: WorldState,
        }
        impl StepExecutor for CountingLightExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.full_observes.fetch_add(1, Ordering::SeqCst);
                let s = self.state.clone();
                Box::pin(async move { Ok(s) })
            }
            fn uses_light_observe(&self) -> bool {
                true
            }
            fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                self.light_observes.fetch_add(1, Ordering::SeqCst);
                let s = self.state.clone();
                Box::pin(async move { Ok(s) })
            }
            fn execute_step(
                &self,
                _step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                Box::pin(async { Ok(StepOutput::ok("ok")) })
            }
        }

        let before = WorldState {
            frontmost_app: "Browser".into(),
            window_title: "Canvas".into(),
            page_url: "https://example.com/canvas".into(),
            ..Default::default()
        };

        // 1. Timed wait: immediate single observe, zero light polls, zero extra sleep.
        let wait_step = ActionStep::new(ActionKind::KeyCombo, "__cue_wait_seconds__:2000");
        assert_eq!(settle_delay(&wait_step), Duration::ZERO);
        let wait_exec = CountingLightExecutor {
            full_observes: AtomicUsize::new(0),
            light_observes: AtomicUsize::new(0),
            state: before.clone(),
        };
        let started = Instant::now();
        let _ = observe_settled(&wait_exec, &wait_step, &before)
            .await
            .unwrap();
        let wait_elapsed = started.elapsed();
        assert!(
            wait_elapsed < Duration::from_millis(80),
            "timed wait settle should not sleep again, took {wait_elapsed:?}"
        );
        assert_eq!(wait_exec.full_observes.load(Ordering::SeqCst), 1);
        assert_eq!(wait_exec.light_observes.load(Ordering::SeqCst), 0);

        // 2. Coordinate drag and stroke: fixed 120ms settle, single observe, zero light polls.
        for target in [
            "__cue_drag__:200,300->400,300",
            "__cue_stroke__:200,300->400,300",
        ] {
            let drag_step = ActionStep::new(ActionKind::Click, target);
            assert!(is_drag_step(&drag_step));
            assert_eq!(settle_delay(&drag_step), DRAG_SETTLE_DELAY);
            let drag_exec = CountingLightExecutor {
                full_observes: AtomicUsize::new(0),
                light_observes: AtomicUsize::new(0),
                state: before.clone(),
            };
            let _ = observe_settled(&drag_exec, &drag_step, &before)
                .await
                .unwrap();
            assert_eq!(
                drag_exec.full_observes.load(Ordering::SeqCst),
                1,
                "expected single observe after {target}"
            );
            assert_eq!(
                drag_exec.light_observes.load(Ordering::SeqCst),
                0,
                "expected zero light poll observes after {target}"
            );
        }
    }

    #[tokio::test]
    async fn execute_step_guarded_resolves_cn_controls_for_safety_and_fails_closed_when_stale() {
        struct CountingExecutor {
            executed: AtomicUsize,
        }
        impl StepExecutor for CountingExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                Box::pin(async { Ok(WorldState::default()) })
            }
            fn execute_step(
                &self,
                _step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.executed.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Ok(StepOutput::ok("executed")) })
            }
        }

        struct RecordingDenyConfirmer {
            seen_labels: std::sync::Mutex<Vec<(Option<String>, bool)>>,
        }
        impl ConfirmationHandler for RecordingDenyConfirmer {
            fn confirm(
                &self,
                step: &ActionStep,
                risk: &crate::safety::SafetyRisk,
            ) -> BoxFuture<'_, ConfirmationResponse> {
                self.seen_labels
                    .lock()
                    .unwrap()
                    .push((step.label.clone(), risk.is_absolute_checkout_safeguard));
                Box::pin(async {
                    ConfirmationResponse::Denied {
                        reason: Some("denied in test".into()),
                    }
                })
            }
        }

        struct DummyPlanner;
        impl ActionPlanner for DummyPlanner {
            fn next_plan<'a>(
                &'a self,
                _goal: &'a str,
                _state: &'a WorldState,
                _history: &'a [StepRecord],
            ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
                Box::pin(async {
                    Ok(PlannerOutput::Done {
                        summary: "done".into(),
                        usage: None,
                    })
                })
            }
        }

        let state = WorldState {
            frontmost_app: "Safari".into(),
            window_title: "Store".into(),
            page_url: "https://example.com/cart".into(),
            visible_controls: vec![
                "[c1 btn \"Place Order\" (500,720)]".into(),
                "[c2 btn \"Pay Now\" (500,760)]".into(),
                "[c3 input \"Password\" (300,240)]".into(),
                "[c4 input \"CVV\" (300,280)]".into(),
                "[c5 btn \"Delete\" (400,500)]".into(),
                "[c6 secure (300,320)]".into(),
            ],
            ..Default::default()
        };

        // 1. Absolute checkout buttons via cN (even with live_dangerously and spoofed/missing label).
        for (target, spoof_label, expected_sub) in [
            ("c1", None, "Place Order"),
            ("__cue_double_click__:c2", Some("Cancel"), "Pay Now"),
        ] {
            let exec = CountingExecutor {
                executed: AtomicUsize::new(0),
            };
            let confirmer = RecordingDenyConfirmer {
                seen_labels: std::sync::Mutex::new(Vec::new()),
            };
            let settings = AppSettings {
                confirm_risky_actions: false,
                live_dangerously: true,
                ..AppSettings::default()
            };
            let mut orch = Orchestrator::new(
                settings,
                SpendingGuard::default(),
                WorldModel::default(),
                exec,
                confirmer,
                DummyPlanner,
            );
            let mut step = ActionStep::new(ActionKind::Click, target);
            if let Some(lbl) = spoof_label {
                step = step.with_label(lbl);
            }
            let mut history = Vec::new();
            let mut poses = Vec::new();
            let res = orch
                .execute_step_guarded(&step, &state, &mut history, &mut poses)
                .await;
            assert!(
                matches!(res, Err(OrchestratorError::UserDenied { .. })),
                "expected checkout confirmation denial for {target}, got {res:?}"
            );
            assert_eq!(orch.executor.executed.load(Ordering::SeqCst), 0);
            let seen = orch.confirmer.seen_labels.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert!(
                seen[0].1,
                "expected is_absolute_checkout_safeguard for {target}"
            );
            assert!(
                seen[0]
                    .0
                    .as_deref()
                    .is_some_and(|l| l.contains(expected_sub)),
                "expected resolved label containing {expected_sub}, got {:?}",
                seen[0].0
            );
        }

        // 2. Sensitive fields via cN ("Password", "CVV", unlabeled secure role) MUST HardBlock.
        for target in ["c3", "__cue_right_click__:c4", "c6"] {
            let exec = CountingExecutor {
                executed: AtomicUsize::new(0),
            };
            let confirmer = RecordingDenyConfirmer {
                seen_labels: std::sync::Mutex::new(Vec::new()),
            };
            let settings = AppSettings {
                confirm_risky_actions: false,
                live_dangerously: true,
                ..AppSettings::default()
            };
            let mut orch = Orchestrator::new(
                settings,
                SpendingGuard::default(),
                WorldModel::default(),
                exec,
                confirmer,
                DummyPlanner,
            );
            let step = ActionStep::new(ActionKind::Click, target);
            let mut history = Vec::new();
            let mut poses = Vec::new();
            let res = orch
                .execute_step_guarded(&step, &state, &mut history, &mut poses)
                .await;
            assert!(
                matches!(res, Err(OrchestratorError::HardBlocked { .. })),
                "expected HardBlock for sensitive control {target}, got {res:?}"
            );
            assert_eq!(orch.executor.executed.load(Ordering::SeqCst), 0);
        }

        // 3. Routine risky click ("Delete") via cN requires confirmation under default settings.
        {
            let exec = CountingExecutor {
                executed: AtomicUsize::new(0),
            };
            let confirmer = RecordingDenyConfirmer {
                seen_labels: std::sync::Mutex::new(Vec::new()),
            };
            let mut orch = Orchestrator::new(
                AppSettings::default(),
                SpendingGuard::default(),
                WorldModel::default(),
                exec,
                confirmer,
                DummyPlanner,
            );
            let step = ActionStep::new(ActionKind::Click, "__cue_hover__:c5");
            let mut history = Vec::new();
            let mut poses = Vec::new();
            let res = orch
                .execute_step_guarded(&step, &state, &mut history, &mut poses)
                .await;
            assert!(matches!(res, Err(OrchestratorError::UserDenied { .. })));
            assert_eq!(orch.executor.executed.load(Ordering::SeqCst), 0);
        }

        // 4. Stale / missing c999 MUST fail closed with a recoverable error and zero execution.
        {
            let exec = CountingExecutor {
                executed: AtomicUsize::new(0),
            };
            let confirmer = RecordingDenyConfirmer {
                seen_labels: std::sync::Mutex::new(Vec::new()),
            };
            let mut orch = Orchestrator::new(
                AppSettings::default(),
                SpendingGuard::default(),
                WorldModel::default(),
                exec,
                confirmer,
                DummyPlanner,
            );
            let step = ActionStep::new(ActionKind::Click, "c999");
            let mut history = Vec::new();
            let mut poses = Vec::new();
            let out = orch
                .execute_step_guarded(&step, &state, &mut history, &mut poses)
                .await
                .expect("stale c999 should return recoverable failed StepOutput");
            assert!(!out.succeeded);
            assert!(out.summary.contains("c999"));
            assert_eq!(orch.executor.executed.load(Ordering::SeqCst), 0);
            assert_eq!(history.len(), 1);
        }
    }

    #[test]
    fn completion_gate_helpers_resolve_cn_and_pointer_prefixes() {
        let state = WorldState {
            visible_controls: vec![
                "[c1 check \"Agree to terms\" (120,200)]".into(),
                "[c2 radio \"Express\" (120,240)]".into(),
                "[c3 slider \"Volume\" (120,280)]".into(),
                "[c4 input \"Email\" (120,320)]".into(),
                "[c5 btn \"Submit\" (500,720)]".into(),
            ],
            ..Default::default()
        };

        // is_input_or_checkbox_click resolves cN role tags & pointer prefixes.
        for target in [
            "c1",
            "__cue_double_click__:c2",
            "__cue_right_click__:c3",
            "__cue_hover__:c4",
        ] {
            let step = ActionStep::new(ActionKind::Click, target);
            assert!(
                is_input_or_checkbox_click(&step, &state),
                "expected input/checkbox click for {target}"
            );
        }
        assert!(!is_input_or_checkbox_click(
            &ActionStep::new(ActionKind::Click, "c5"),
            &state
        ));

        // is_terminal_commit_step, is_commit_action_step, and commit_button_already_clicked
        // resolve cN and strip pointer prefixes.
        for target in [
            "c5",
            "__cue_double_click__:c5",
            "__cue_right_click__:c5",
            "__cue_hover__:c5",
        ] {
            let step = ActionStep::new(ActionKind::Click, target);
            assert!(
                is_terminal_commit_step(&step, &state, false),
                "expected terminal commit for {target}"
            );
            assert!(
                is_commit_action_step(&step, &state, false),
                "expected commit action for {target}"
            );
            let trace = vec![(step, state.clone())];
            assert!(
                commit_button_already_clicked(&trace, "[c5 btn \"Submit\" (500,720)]"),
                "expected commit_button_already_clicked for {target}"
            );
        }
    }

    #[tokio::test]
    async fn dynamic_budget_extends_past_120_to_300_on_visual_only_progress_and_stops_on_stall() {
        // 1. Unit-check default constants and full 30 -> 300 progression (+15 increments).
        assert_eq!(DEFAULT_BASE_TURN_BUDGET, 30);
        assert_eq!(DEFAULT_BUDGET_EXTENSION_STEP, 15);
        assert_eq!(DEFAULT_BUDGET_HARD_CAP, 300);

        let cfg = DynamicBudgetConfig::enabled();
        assert_eq!(cfg.extension_step, 15);
        assert_eq!(cfg.hard_cap, 300);

        let run_id = Uuid::new_v4();
        let mut budget = DEFAULT_BASE_TURN_BUDGET;
        let mut extensions = 0usize;
        let mut delta = true;
        // Blocked on >= 2 consecutive failures or >= 2 stalled batches.
        assert!(!try_extend_dynamic_budget(
            cfg,
            &mut budget,
            &mut extensions,
            &mut delta,
            2,
            0,
            run_id
        ));
        assert!(!try_extend_dynamic_budget(
            cfg,
            &mut budget,
            &mut extensions,
            &mut delta,
            0,
            2,
            run_id
        ));
        assert_eq!(budget, 30);
        assert_eq!(extensions, 0);

        // Extends smoothly past 120 all the way to 300 on fresh progress each window.
        while budget < DEFAULT_BUDGET_HARD_CAP {
            delta = true;
            assert!(try_extend_dynamic_budget(
                cfg,
                &mut budget,
                &mut extensions,
                &mut delta,
                0,
                0,
                run_id
            ));
            assert!(!delta, "extension must reset had_recent_world_delta");
        }
        assert_eq!(budget, 300);
        assert_eq!(extensions, 18); // (300 - 30) / 15 = 18
        // Cannot extend past hard cap 300.
        delta = true;
        assert!(!try_extend_dynamic_budget(
            cfg,
            &mut budget,
            &mut extensions,
            &mut delta,
            0,
            0,
            run_id
        ));

        // 2. Integration check: canvas/web-grid workflow where AX WorldState never changes
        // but visual frames visibly change on every batch (even with repeated identical batches).
        // Must extend smoothly past 120 budget steps without tripping stalled_batches.
        struct VisualOnlyProgressExecutor {
            visibly_changed: bool,
        }
        impl StepExecutor for VisualOnlyProgressExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                Box::pin(async {
                    Ok(WorldState {
                        frontmost_app: "Browser".into(),
                        window_title: "Interactive Grid".into(),
                        page_url: "https://example.com/grid".into(),
                        visible_controls: vec!["Canvas".into()],
                        ..Default::default()
                    })
                })
            }

            fn last_observation_visibly_changed(&self) -> Option<bool> {
                Some(self.visibly_changed)
            }

            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        // 65 turns x 2-step identical batch = 130 budget steps (> 120, 7 extensions: 30 -> 135).
        let mut visual_plans: Vec<PlannerOutput> = (0..65)
            .map(|_| PlannerOutput::Steps {
                steps: vec![
                    ActionStep::new(ActionKind::Click, "250,350"),
                    ActionStep::new(ActionKind::TypeText, "42"),
                ],
                usage: None,
            })
            .collect();
        visual_plans.push(PlannerOutput::Done {
            summary: "Completed all grid entries".into(),
            usage: None,
        });

        let mut visual_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            VisualOnlyProgressExecutor {
                visibly_changed: true,
            },
            MockConfirmer::approving(),
            MockPlanner::new(visual_plans),
        )
        .with_config(OrchestratorConfig {
            max_steps: DEFAULT_BASE_TURN_BUDGET,
            estimated_step_cost_usd: 0.0,
        })
        .with_dynamic_budget(DynamicBudgetConfig::enabled())
        .with_completion_gate(CompletionGateConfig {
            enabled: false,
            ..CompletionGateConfig::default()
        });

        let res = visual_orch
            .run_goal("Fill out every cell in the grid")
            .await
            .unwrap();
        assert_eq!(res.final_pose, CuePose::Done);
        assert_eq!(res.steps_executed, 130);
        assert_eq!(visual_orch.last_budget_extensions(), 7);

        // 3. Same repeated batch with visibly_changed=false MUST still abort quickly as NoProgress.
        let stalled_plans: Vec<PlannerOutput> = (0..20)
            .map(|_| PlannerOutput::Steps {
                steps: vec![
                    ActionStep::new(ActionKind::Click, "250,350"),
                    ActionStep::new(ActionKind::TypeText, "42"),
                ],
                usage: None,
            })
            .collect();
        let mut stalled_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            VisualOnlyProgressExecutor {
                visibly_changed: false,
            },
            MockConfirmer::approving(),
            MockPlanner::new(stalled_plans),
        )
        .with_config(OrchestratorConfig {
            max_steps: DEFAULT_BASE_TURN_BUDGET,
            estimated_step_cost_usd: 0.0,
        })
        .with_recovery_config(RecoveryConfig {
            stall_reobserve_delay: Duration::from_millis(1),
            ..RecoveryConfig::default()
        })
        .with_dynamic_budget(DynamicBudgetConfig::enabled());

        let err = stalled_orch
            .run_goal("Fill out stalled grid")
            .await
            .unwrap_err();
        assert!(matches!(err, OrchestratorError::NoProgress { .. }));
        assert_eq!(stalled_orch.last_budget_extensions(), 0);
    }

    #[tokio::test]
    async fn malformed_platform_input_recovers_and_replans_while_safety_gate_remains_fatal() {
        struct InvalidKeyExecutor {
            executed: std::sync::Mutex<Vec<(ActionKind, String)>>,
        }
        impl StepExecutor for InvalidKeyExecutor {
            fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
                Box::pin(async { Ok(default_world()) })
            }
            fn execute_step(
                &self,
                step: &ActionStep,
            ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
                self.executed
                    .lock()
                    .unwrap()
                    .push((step.kind.clone(), step.target.clone()));
                if step.kind == ActionKind::KeyCombo && step.target.contains(',') {
                    let target = step.target.clone();
                    return Box::pin(async move {
                        Err(OrchestratorError::ExecutorError(format!(
                            "invalid platform input: unknown key '{target}'"
                        )))
                    });
                }
                let target = step.target.clone();
                Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
            }
        }

        // 1. Unknown key error triggers step_recovery (skips dependent step, feeds guidance
        // into history) and lets the planner replan with a valid click on the next turn.
        let mut orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            InvalidKeyExecutor {
                executed: std::sync::Mutex::new(Vec::new()),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![
                        ActionStep::new(ActionKind::KeyCombo, "57,140"),
                        ActionStep::new(ActionKind::TypeText, "skipped"),
                    ],
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::Click, "57,140")],
                    usage: None,
                },
                PlannerOutput::Done {
                    summary: "Recovered and clicked target".into(),
                    usage: None,
                },
            ]),
        )
        .with_completion_gate(CompletionGateConfig {
            enabled: false,
            ..CompletionGateConfig::default()
        });

        let result = orch.run_goal("Click target coordinate").await.unwrap();
        assert_eq!(result.final_pose, CuePose::Done);
        assert_eq!(result.steps_executed, 1);
        let executed = orch.executor.executed.lock().unwrap().clone();
        assert_eq!(
            executed,
            vec![
                (ActionKind::KeyCombo, "57,140".to_string()),
                (ActionKind::Click, "57,140".to_string()),
            ],
            "dependent step after malformed key_combo must be skipped for replanning"
        );
        assert!(result.history.iter().any(|rec| matches!(
            &rec.outcome,
            StepOutcome::Executed(out)
                if !out.succeeded
                    && out.summary.contains("unknown key '57,140'")
                    && out.summary.contains("valid keyboard chords")
        )));

        // 2. Repeated malformed inputs remain strictly bounded by max_consecutive_step_failures.
        let mut bounded_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            InvalidKeyExecutor {
                executed: std::sync::Mutex::new(Vec::new()),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::KeyCombo, "57,140")],
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::KeyCombo, "58,141")],
                    usage: None,
                },
                PlannerOutput::Steps {
                    steps: vec![ActionStep::new(ActionKind::KeyCombo, "59,142")],
                    usage: None,
                },
            ]),
        );
        let err = bounded_orch
            .run_goal("Repeatedly send bad key coords")
            .await
            .unwrap_err();
        assert!(matches!(err, OrchestratorError::ExecutorError(_)));

        // 3. SafetyGate hard-blocks, confirmation denials, and spending caps are NEVER recoverable.
        assert!(!is_recoverable_step_error(
            &OrchestratorError::HardBlocked {
                reason: "invalid platform input".into(),
            }
        ));
        assert!(!is_recoverable_step_error(&OrchestratorError::UserDenied {
            reason: "unknown key".into(),
        }));
        assert!(!is_recoverable_step_error(
            &OrchestratorError::SpendingCapExceeded(SpendingError::SessionCapExceeded {
                current_usd: 1.0,
                projected_usd: 1.01,
                cap_usd: 1.0,
            })
        ));

        let mut safety_orch = Orchestrator::new(
            AppSettings::default(),
            SpendingGuard::default(),
            WorldModel::new(),
            InvalidKeyExecutor {
                executed: std::sync::Mutex::new(Vec::new()),
            },
            MockConfirmer::approving(),
            MockPlanner::new(vec![PlannerOutput::Steps {
                steps: vec![ActionStep::new(ActionKind::OpenUrl, "javascript:alert(1)")],
                usage: None,
            }]),
        );
        let safety_err = safety_orch
            .run_goal("Navigate to unsafe script address")
            .await
            .unwrap_err();
        assert!(matches!(safety_err, OrchestratorError::HardBlocked { .. }));
    }
}
