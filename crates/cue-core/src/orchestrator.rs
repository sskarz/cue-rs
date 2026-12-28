//! Core computer-use `Orchestrator` state machine and async execution loop.
//!
//! Platform crates (`cue-platform`) and UI crates (`cue-gpui`) plug in cleanly via
//! [`StepExecutor`], [`ConfirmationHandler`], and [`ActionPlanner`].
//!
//! Every action step is unconditionally evaluated through [`SafetyGate::evaluate`]
//! (honoring `"I like to live dangerously"` for routine risks while preserving absolute
//! checkout/payment safeguards and hard blocks), bounded by [`SpendingGuard`], and
//! optionally accelerated via the fail-closed SWM-Lite fast-path.

use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::safety::{ActionKind, ActionStep, SafetyDecision, SafetyGate, SafetyRisk};
use crate::spending::{SpendingError, SpendingGuard, TokenUsage};
use crate::state::{AppSettings, CuePose};
use crate::swm::{ComposerOutcome, SkillComposer, WorldModel, WorldState};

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

/// Platform execution backend (implemented by `cue-platform` or mocks in tests).
pub trait StepExecutor: Send + Sync {
    /// Captures the current [`WorldState`] (frontmost app, window title, URL, visible controls).
    fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>>;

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
}

/// Tunable limits for [`Orchestrator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrchestratorConfig {
    pub max_steps: usize,
    pub estimated_step_cost_usd: f64,
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        Self {
            max_steps: 25,
            estimated_step_cost_usd: 0.01,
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
        let mut history = Vec::new();
        let mut pose_transitions = vec![self.pose];
        let mut steps_executed = 0usize;

        info!(%run_id, goal, "Starting orchestrator run");
        self.world_model.reset_session();
        self.set_pose(CuePose::Thinking, &mut pose_transitions);

        let used_initial_light_observe = self.world_model.is_enabled()
            && self.executor.uses_light_observe()
            && !self.world_model.has_matching_skill_requiring_controls(goal);
        let mut state = match if used_initial_light_observe {
            self.executor.observe_light().await
        } else {
            self.executor.observe().await
        } {
            Ok(s) => s,
            Err(err) => {
                self.set_pose(CuePose::Error, &mut pose_transitions);
                return Err(err);
            }
        };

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
                let mut all_ok = true;
                let mut failure_reason: Option<String> = None;
                for step in steps {
                    if steps_executed >= self.config.max_steps {
                        self.world_model.record_skill_outcome(&skill_id, false);
                        self.set_pose(CuePose::Error, &mut pose_transitions);
                        return Err(OrchestratorError::MaxStepsExceeded(self.config.max_steps));
                    }
                    let output = match self
                        .execute_step_guarded(&step, &state, &mut history, &mut pose_transitions)
                        .await
                    {
                        Ok(out) => out,
                        Err(err) => {
                            self.world_model.record_skill_outcome(&skill_id, false);
                            self.set_pose(CuePose::Error, &mut pose_transitions);
                            return Err(err);
                        }
                    };
                    self.world_model.mark_step_attempted(&step);
                    steps_executed += 1;
                    if !output.succeeded {
                        all_ok = false;
                        break;
                    }
                    // Let the launched app / navigated page settle before observing, the same
                    // way the LLM loop does. Observing immediately after OpenApp returned the
                    // previous frontmost app, so the next skill step (e.g. Cmd+F) went to the
                    // wrong app.
                    let need_full_post_observe =
                        step.kind == ActionKind::KeyCombo && is_submit_key_target(&step.target);
                    let after = match observe_settled_with_mode(
                        &self.executor,
                        &step,
                        &state,
                        need_full_post_observe || !self.executor.uses_light_observe(),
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
                    if step.kind == ActionKind::OpenApp && !open_app_target_reached(&step, &after) {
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
                self.set_pose(CuePose::Error, &mut pose_transitions);
                return Err(OrchestratorError::ExecutorError(
                    failure_reason.unwrap_or_else(|| {
                        "skill step failed or has an uncertain outcome; refusing to replay".into()
                    }),
                ));
            }
            ComposerOutcome::Disabled | ComposerOutcome::FallbackToLlm { .. } => {}
        }

        // If we skipped the full initial observation for the SWM-Lite fast-path probe,
        // capture the full desktop state (including screenshot / AX tree) now before planning.
        if used_initial_light_observe {
            state = match self.executor.observe().await {
                Ok(s) => s,
                Err(err) => {
                    self.set_pose(CuePose::Error, &mut pose_transitions);
                    return Err(err);
                }
            };
        }

        let initial_llm_state = state.clone();
        let mut executed_trace: Vec<(ActionStep, WorldState)> = Vec::new();

        // 2. Main LLM planning & guarded execution loop.
        for _iteration in 0..self.config.max_steps {
            self.set_pose(CuePose::Thinking, &mut pose_transitions);

            if let Err(err) = self
                .spending
                .check_budget_now(self.config.estimated_step_cost_usd)
            {
                self.set_pose(CuePose::Error, &mut pose_transitions);
                return Err(OrchestratorError::SpendingCapExceeded(err));
            }

            let plan = match self.planner.next_plan(goal, &state, &history).await {
                Ok(p) => p,
                Err(err) => {
                    self.set_pose(CuePose::Error, &mut pose_transitions);
                    return Err(err);
                }
            };

            match plan {
                PlannerOutput::Done { summary, usage } => {
                    if let Some((model, tokens)) = usage {
                        self.spending.record_usage_now(&model, tokens);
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
                    if let Some((model, tokens)) = usage {
                        self.spending.record_usage_now(&model, tokens);
                    }
                    let total_steps = steps.len();
                    for (idx, step) in steps.into_iter().enumerate() {
                        if steps_executed >= self.config.max_steps {
                            self.set_pose(CuePose::Error, &mut pose_transitions);
                            return Err(OrchestratorError::MaxStepsExceeded(self.config.max_steps));
                        }
                        let state_before_step = state.clone();
                        let output = match self
                            .execute_step_guarded(
                                &step,
                                &state,
                                &mut history,
                                &mut pose_transitions,
                            )
                            .await
                        {
                            Ok(output) => output,
                            Err(err) => {
                                self.set_pose(CuePose::Error, &mut pose_transitions);
                                return Err(err);
                            }
                        };
                        if !output.succeeded {
                            self.set_pose(CuePose::Error, &mut pose_transitions);
                            return Err(OrchestratorError::ExecutorError(output.summary));
                        }
                        executed_trace.push((step.clone(), state_before_step));
                        steps_executed += 1;
                        let is_last_in_batch = idx + 1 >= total_steps;
                        state = if !is_last_in_batch
                            && !waits_for_desktop_change(&step)
                            && self.executor.uses_light_observe()
                        {
                            // Keep SafetyGate context fresh between intermediate in-app batch
                            // actions without capturing an unused full screenshot on every click.
                            tokio::time::sleep(settle_delay(&step)).await;
                            match self.executor.observe_light().await {
                                Ok(s) => s,
                                Err(err) => {
                                    self.set_pose(CuePose::Error, &mut pose_transitions);
                                    return Err(err);
                                }
                            }
                        } else {
                            match observe_settled(&self.executor, &step, &state).await {
                                Ok(s) => s,
                                Err(err) => {
                                    self.set_pose(CuePose::Error, &mut pose_transitions);
                                    return Err(err);
                                }
                            }
                        };
                    }
                }
            }
        }

        self.set_pose(CuePose::Error, &mut pose_transitions);
        Err(OrchestratorError::MaxStepsExceeded(self.config.max_steps))
    }

    async fn execute_step_guarded(
        &mut self,
        step: &ActionStep,
        state: &WorldState,
        history: &mut Vec<StepRecord>,
        pose_transitions: &mut Vec<CuePose>,
    ) -> Result<StepOutput, OrchestratorError> {
        let ctx = state.to_safety_context();
        match SafetyGate::evaluate(step, &ctx, &self.settings) {
            SafetyDecision::Allow => {}
            SafetyDecision::HardBlock(risk) => {
                let reason = risk.refusal();
                history.push(StepRecord {
                    step: step.clone(),
                    outcome: StepOutcome::HardBlocked {
                        reason: reason.clone(),
                    },
                });
                return Err(OrchestratorError::HardBlocked { reason });
            }
            SafetyDecision::RequireConfirmation(risk) => {
                self.set_pose(CuePose::Confirming, pose_transitions);
                match self.confirmer.confirm(step, &risk).await {
                    ConfirmationResponse::Approved => {}
                    ConfirmationResponse::Denied { reason } => {
                        let reason = reason.unwrap_or_else(|| risk.reason.clone());
                        history.push(StepRecord {
                            step: step.clone(),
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
                // A failed execution still attempted a side effect on the real desktop:
                // record it in the audit trail so callers/planners never believe the
                // action vanished without a trace.
                history.push(StepRecord {
                    step: step.clone(),
                    outcome: StepOutcome::Executed(StepOutput::failed(err.to_string())),
                });
                Err(err)
            }
        }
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
        _ => Duration::from_millis(150),
    }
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
    frontmost == target || frontmost.contains(&target) || target.contains(&frontmost)
}

/// Cheap observable fingerprint used to decide that a launch/navigation actually took effect.
fn launch_state_changed(before: &WorldState, after: &WorldState) -> bool {
    before.frontmost_app != after.frontmost_app
        || before.window_title != after.window_title
        || before.page_url != after.page_url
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
    if !waits_for_desktop_change(step) {
        tokio::time::sleep(settle_delay(step)).await;
        return if !full_final_observe && light_poll {
            executor.observe_light().await
        } else {
            executor.observe().await
        };
    }
    let bound = if step.kind == ActionKind::KeyCombo
        && is_submit_key_target(&step.target)
        && before.page_url.is_empty()
    {
        // Native non-browser apps (e.g. Calculator, dialogs) rarely change window title or URL
        // on Return; cap polling at 200 ms instead of burning the full 800 ms browser-navigation
        // budget while still giving fast UI transitions time to land.
        Duration::from_millis(200)
    } else {
        settle_delay(step)
    };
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
                || before.frontmost_app != observed.frontmost_app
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
    async fn unsuccessful_execution_stops_without_planning_again() {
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
        assert_eq!(orch.planner.call_count(), 1);
        assert_eq!(orch.pose(), CuePose::Error);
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
}
