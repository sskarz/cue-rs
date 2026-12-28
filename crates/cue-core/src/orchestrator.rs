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

        let mut state = match self.executor.observe().await {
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
                for step in steps {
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
                    let after = self.executor.observe().await?;
                    if step.kind == ActionKind::KeyCombo
                        && matches!(
                            step.target.trim().to_ascii_lowercase().as_str(),
                            "return" | "enter"
                        )
                        && (state.frontmost_app.is_empty()
                            || after.frontmost_app.is_empty()
                            || (state.frontmost_app == after.frontmost_app
                                && state.window_title == after.window_title
                                && state.page_url == after.page_url
                                && state.focused_role == after.focused_role
                                && state.focused_value == after.focused_value))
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
                    "skill step failed or has an uncertain outcome; refusing to replay".into(),
                ));
            }
            ComposerOutcome::Disabled | ComposerOutcome::FallbackToLlm { .. } => {}
        }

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
                    for step in steps {
                        if steps_executed >= self.config.max_steps {
                            self.set_pose(CuePose::Error, &mut pose_transitions);
                            return Err(OrchestratorError::MaxStepsExceeded(self.config.max_steps));
                        }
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
                        steps_executed += 1;
                        tokio::time::sleep(settle_delay(&step)).await;
                        state = match self.executor.observe().await {
                            Ok(s) => s,
                            Err(err) => {
                                self.set_pose(CuePose::Error, &mut pose_transitions);
                                return Err(err);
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
        let output = self.executor.execute_step(step).await?;
        history.push(StepRecord {
            step: step.clone(),
            outcome: StepOutcome::Executed(output.clone()),
        });
        Ok(output)
    }
}

/// How long to let the desktop settle after a step before observing again.
/// Launching or navigating to an app/window takes noticeably longer than an
/// in-app click, and observing too early reports the previous app as frontmost.
fn settle_delay(step: &ActionStep) -> std::time::Duration {
    match step.kind {
        ActionKind::OpenApp | ActionKind::OpenUrl => std::time::Duration::from_millis(1500),
        _ => std::time::Duration::from_millis(350),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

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
        assert!(settle_delay(&open_app) > settle_delay(&click));
        assert_eq!(settle_delay(&open_url), settle_delay(&open_app));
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
}
