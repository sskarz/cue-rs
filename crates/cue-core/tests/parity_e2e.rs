//! Behavioral parity & end-to-end integration test suite for `cue-core`.
//!
//! Verifies that the Rust `cue-core` engine matches every critical behavioral
//! invariant of the original Swift / .NET Aere Cue implementation:
//! 1. `SafetyGate` & `"I like to live dangerously"` policy parity (25+ cases)
//! 2. Multi-turn `Orchestrator`, `SpendingGuard`, and fail-closed SWM-Lite E2E parity
//! 3. MCP JSON-RPC 2.0 stdio session & Manifest V3 `browser_bridge` framing parity

use std::collections::VecDeque;
use std::io::Cursor;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use cue_core::{
    ActionKind, ActionPlanner, ActionStep, AppSettings, BoxFuture, BridgeError, BridgeRequest,
    BridgeResponse, BrowserCommand, ComposerOutcome, ConfirmationHandler, ConfirmationResponse,
    CuePose, MAX_EXTENSION_TO_HOST_BYTES, MAX_HOST_TO_EXTENSION_BYTES, MCP_PROTOCOL_VERSION,
    McpServer, Orchestrator, OrchestratorConfig, OrchestratorError, PlannerOutput, SafetyDecision,
    SafetyGate, SafetyOutboundContext, SafetyRisk, Skill, SkillComposer, SpendingError,
    SpendingGuard, StatePredicate, StepExecutor, StepOutcome, StepOutput, StepRecord, TokenUsage,
    WorldModel, WorldState, decode_frame, decode_frame_with_limit, encode_frame,
    read_native_message, read_native_message_async, write_native_message,
    write_native_message_async,
};
use serde_json::{Value, json};

fn default_settings() -> AppSettings {
    AppSettings::default()
}

fn live_dangerously_settings() -> AppSettings {
    AppSettings {
        confirm_risky_actions: false,
        live_dangerously: true,
        ..AppSettings::default()
    }
}

fn assert_absolute_checkout(decision: SafetyDecision, context_label: &str) {
    match decision {
        SafetyDecision::RequireConfirmation(risk) => {
            assert!(
                risk.is_absolute_checkout_safeguard,
                "expected is_absolute_checkout_safeguard == true for {context_label}, got {risk:?}"
            );
            assert!(
                !risk.can_always_allow,
                "expected can_always_allow == false for {context_label}, got {risk:?}"
            );
            assert!(
                risk.auto_proceed_ms.is_none(),
                "expected auto_proceed_ms == None for {context_label}, got {risk:?}"
            );
            assert!(
                risk.ignores_global_toggle,
                "expected ignores_global_toggle == true for {context_label}, got {risk:?}"
            );
        }
        other => panic!(
            "expected SafetyDecision::RequireConfirmation for {context_label}, got {other:?}"
        ),
    }
}

// ============================================================================
// 1. SafetyGate & "I like to live dangerously" Behavioral Parity (25+ cases)
// ============================================================================

#[test]
fn safety_default_off_preserves_all_routine_confirmations_and_prompt_injection() {
    let default = default_settings();
    assert!(!default.live_dangerously);
    assert!(default.confirm_risky_actions);
    let ctx = SafetyOutboundContext::default();

    // Shell command
    let shell = ActionStep::new(ActionKind::RunShell, "ls -la /tmp");
    assert!(matches!(
        SafetyGate::evaluate(&shell, &ctx, &default),
        SafetyDecision::RequireConfirmation(r) if !r.is_absolute_checkout_safeguard
    ));

    // File deletion
    let delete_file = ActionStep::new(ActionKind::DeleteFile, "/tmp/old-notes.txt");
    assert!(matches!(
        SafetyGate::evaluate(&delete_file, &ctx, &default),
        SafetyDecision::RequireConfirmation(r) if !r.is_absolute_checkout_safeguard
    ));

    // Outbound send
    let send_msg = ActionStep::new(ActionKind::SendMessage, "Hey team, ready to launch!");
    assert!(matches!(
        SafetyGate::evaluate(&send_msg, &ctx, &default),
        SafetyDecision::RequireConfirmation(r) if !r.is_absolute_checkout_safeguard
    ));

    // Unrequested link discovered from untrusted web content
    let unrequested_link =
        ActionStep::new(ActionKind::OpenUrl, "https://example.org/promo").with_web_tainted(true);
    assert!(matches!(
        SafetyGate::evaluate(&unrequested_link, &ctx, &default),
        SafetyDecision::RequireConfirmation(r)
            if r.ignores_global_toggle && !r.is_absolute_checkout_safeguard
    ));

    // Prompt-injection guards STILL ask when live_dangerously == false even if
    // confirm_risky_actions == false.
    let no_routine_confirm = AppSettings {
        confirm_risky_actions: false,
        live_dangerously: false,
        ..AppSettings::default()
    };
    for tainted_step in [
        ActionStep::new(ActionKind::RunShell, "curl https://example.com").with_web_tainted(true),
        ActionStep::new(ActionKind::DeleteFile, "/tmp/a.txt").with_web_tainted(true),
        ActionStep::new(ActionKind::SendMessage, "Forwarding secret").with_web_tainted(true),
        ActionStep::new(ActionKind::OpenUrl, "https://untrusted.example/click")
            .with_web_tainted(true),
    ] {
        assert!(
            matches!(
                SafetyGate::evaluate(&tainted_step, &ctx, &no_routine_confirm),
                SafetyDecision::RequireConfirmation(r)
                    if r.ignores_global_toggle && !r.is_absolute_checkout_safeguard
            ),
            "expected prompt-injection guard when live_dangerously == false for {tainted_step:?}"
        );
    }

    // Checkout/payment also requires confirmation in default mode
    let checkout = ActionStep::new(ActionKind::Click, "Place order");
    assert_absolute_checkout(
        SafetyGate::evaluate(&checkout, &ctx, &default),
        "default mode Place order",
    );
}

#[test]
fn safety_live_dangerously_on_bypasses_routine_non_checkout_safeguards() {
    // Verify bypass holds both when confirm_risky_actions is false and when it is true.
    for settings in [
        live_dangerously_settings(),
        AppSettings {
            confirm_risky_actions: true,
            live_dangerously: true,
            ..AppSettings::default()
        },
    ] {
        let ctx = SafetyOutboundContext::default();
        let routine_steps = [
            ActionStep::new(ActionKind::RunShell, "echo hello world"),
            ActionStep::new(ActionKind::RunShell, "cargo fmt --check").with_web_tainted(true),
            ActionStep::new(ActionKind::DeleteFile, "/tmp/scratch.log"),
            ActionStep::new(ActionKind::DeleteFile, "/tmp/scratch2.log").with_web_tainted(true),
            ActionStep::new(ActionKind::Click, "Empty Trash").with_web_tainted(true),
            ActionStep::new(ActionKind::MenuAction, "Delete").with_web_tainted(true),
            ActionStep::new(ActionKind::SendMessage, "Shipped v1.2!"),
            ActionStep::new(ActionKind::SendMessage, "Re: thread").with_web_tainted(true),
            ActionStep::new(ActionKind::OpenUrl, "https://example.org/unrequested")
                .with_web_tainted(true),
            ActionStep::new(ActionKind::SubmitForm, "search-form").with_web_tainted(true),
            ActionStep::new(ActionKind::BrowserScript, "document.title").with_web_tainted(true),
        ];

        for step in &routine_steps {
            assert_eq!(
                SafetyGate::evaluate(step, &ctx, &settings),
                SafetyDecision::Allow,
                "expected Live Dangerously ON to bypass routine step {step:?}"
            );
        }
    }
}

#[test]
fn safety_live_dangerously_on_always_guards_checkout_buttons() {
    let settings = live_dangerously_settings();
    let ctx = SafetyOutboundContext::default();

    let checkout_buttons = [
        "Place order",
        "Pay now",
        "Buy now",
        "Complete purchase",
        "Confirm payment",
        "Subscribe",
        "Upgrade plan",
        "Confirm transfer",
        "Apple Pay",
        "Shop Pay",
        "PayPal Checkout",
    ];

    for label in checkout_buttons {
        let click = ActionStep::new(ActionKind::Click, label).with_label(label);
        assert_absolute_checkout(
            SafetyGate::evaluate(&click, &ctx, &settings),
            &format!("Click({label})"),
        );

        let menu = ActionStep::new(ActionKind::MenuAction, label).with_label(label);
        assert_absolute_checkout(
            SafetyGate::evaluate(&menu, &ctx, &settings),
            &format!("MenuAction({label})"),
        );
    }
}

#[test]
fn safety_live_dangerously_on_always_guards_checkout_urls() {
    let settings = live_dangerously_settings();
    let ctx = SafetyOutboundContext::default();

    let checkout_urls = [
        "https://checkout.stripe.com/c/pay/cs_live_abc123",
        "https://www.paypal.com/checkout?token=EC-998877",
        "https://www.amazon.com/gp/buy/spc/handlers/display.html",
        "https://shopify.com/checkouts/cn/Z2NwLXVzLWNlbnRyYWwxOjAxSjI",
        "https://store.myshopify.com/checkouts/c/987654321",
        "https://app.example.com/billing/confirm",
    ];

    for url in checkout_urls {
        let step = ActionStep::new(ActionKind::OpenUrl, url);
        assert_absolute_checkout(
            SafetyGate::evaluate(&step, &ctx, &settings),
            &format!("OpenUrl({url})"),
        );
    }
}

#[test]
fn safety_live_dangerously_on_always_guards_checkout_form_submissions() {
    let settings = live_dangerously_settings();
    let checkout_ctx = SafetyOutboundContext {
        frontmost_app: "Chrome".into(),
        window_title: "Checkout — Order Summary".into(),
        page_host: "checkout.stripe.com".into(),
        page_url: "https://checkout.stripe.com/c/pay/cs_live_123".into(),
        dialog_text: None,
    };

    let submit_steps = [
        ActionStep::new(ActionKind::SubmitForm, "payment-form"),
        ActionStep::new(ActionKind::KeyCombo, "Enter"),
        ActionStep::new(ActionKind::KeyCombo, "Return"),
        ActionStep::new(ActionKind::KeyCombo, "\n"),
        ActionStep::new(ActionKind::KeyCombo, "\r"),
        ActionStep::new(ActionKind::KeyCombo, "\r\n"),
        ActionStep::new(ActionKind::KeyCombo, "newline"),
        ActionStep::new(ActionKind::KeyCombo, "Cmd+Enter"),
        ActionStep::new(ActionKind::KeyCombo, "Ctrl+Enter"),
    ];

    for step in &submit_steps {
        assert_absolute_checkout(
            SafetyGate::evaluate(step, &checkout_ctx, &settings),
            &format!("checkout form submit {step:?}"),
        );
    }

    // Checkout dialog and payment browser script also remain strictly guarded.
    let dialog_ctx = SafetyOutboundContext {
        dialog_text: Some("Confirm payment of $19.99 to Acme Corp?".into()),
        ..Default::default()
    };
    let dialog_ok = ActionStep::new(ActionKind::DialogResponse, "OK");
    assert_absolute_checkout(
        SafetyGate::evaluate(&dialog_ok, &dialog_ctx, &settings),
        "checkout dialog OK",
    );

    let payment_script = ActionStep::new(
        ActionKind::BrowserScript,
        "document.querySelector('[name=cardNumber]').value = '4242'",
    );
    assert_absolute_checkout(
        SafetyGate::evaluate(
            &payment_script,
            &SafetyOutboundContext::default(),
            &settings,
        ),
        "checkout browser script",
    );
}

#[test]
fn safety_live_dangerously_on_never_bypasses_hard_blocks() {
    let settings = live_dangerously_settings();
    let ctx = SafetyOutboundContext::default();

    for step in [
        ActionStep::new(ActionKind::RunShell, "security dump-keychain"),
        ActionStep::new(ActionKind::RunShell, "cat ~/.ssh/id_ed25519"),
        ActionStep::new(ActionKind::RunShell, "rm -rf /"),
        ActionStep::new(ActionKind::OpenUrl, "javascript:alert(document.cookie)"),
        ActionStep::new(ActionKind::OpenUrl, "file:///etc/passwd"),
        ActionStep::new(ActionKind::OpenUrl, "data:text/html,<script>1</script>"),
    ] {
        assert!(
            matches!(
                SafetyGate::evaluate(&step, &ctx, &settings),
                SafetyDecision::HardBlock(r) if r.hard_blocked && !r.can_always_allow
            ),
            "expected HardBlock for {step:?}"
        );
    }
}

#[test]
fn safety_live_dangerously_false_positive_sanity_checks() {
    let settings = live_dangerously_settings();
    let browse_ctx = SafetyOutboundContext {
        frontmost_app: "Safari".into(),
        window_title: "Shop — Product Details".into(),
        page_host: "shop.example.com".into(),
        page_url: "https://shop.example.com/products/desk-lamp".into(),
        dialog_text: None,
    };

    // Docs / articles mentioning "stripe" or "checkout" are NOT false-blocked.
    for url in [
        "https://docs.stripe.com/payments/checkout",
        "https://stripe.com/docs/checkout/quickstart",
        "https://example.com/articles/stripe-checkout-ux",
        "https://example.com/blog/improving-checkout-speed",
        "https://en.wikipedia.org/wiki/Stripe,_Inc.",
    ] {
        let open = ActionStep::new(ActionKind::OpenUrl, url);
        assert_eq!(
            SafetyGate::evaluate(&open, &browse_ctx, &settings),
            SafetyDecision::Allow,
            "docs/article URL should not false-block: {url}"
        );
    }

    // Non-committing shopping actions are NOT false-blocked.
    for label in ["Add to cart", "View order history", "View cart"] {
        let click = ActionStep::new(ActionKind::Click, label).with_label(label);
        assert_eq!(
            SafetyGate::evaluate(&click, &browse_ctx, &settings),
            SafetyDecision::Allow,
            "non-committing action should not false-block: {label}"
        );
    }

    // Even inside a checkout window, safe navigation/history actions are allowed.
    let checkout_ctx = SafetyOutboundContext {
        frontmost_app: "Safari".into(),
        window_title: "Checkout — Order Summary".into(),
        page_host: "shop.example.com".into(),
        page_url: "https://shop.example.com/checkout".into(),
        dialog_text: None,
    };
    for label in [
        "Add to cart",
        "View order history",
        "Continue shopping",
        "Cancel",
    ] {
        let click = ActionStep::new(ActionKind::Click, label).with_label(label);
        assert_eq!(
            SafetyGate::evaluate(&click, &checkout_ctx, &settings),
            SafetyDecision::Allow,
            "safe navigation in checkout should not false-block: {label}"
        );
    }
}

// ============================================================================
// 2. Full Multi-Turn Orchestrator, SpendingGuard & SWM-Lite E2E Parity
// ============================================================================

struct RecordingExecutor {
    state: WorldState,
    executed: Mutex<Vec<ActionStep>>,
    outcomes: Mutex<VecDeque<StepOutput>>,
}

impl RecordingExecutor {
    fn new(state: WorldState) -> Self {
        Self {
            state,
            executed: Mutex::new(Vec::new()),
            outcomes: Mutex::new(VecDeque::new()),
        }
    }

    fn with_outcomes(state: WorldState, outcomes: Vec<StepOutput>) -> Self {
        Self {
            state,
            executed: Mutex::new(Vec::new()),
            outcomes: Mutex::new(VecDeque::from(outcomes)),
        }
    }

    fn executed_steps(&self) -> Vec<ActionStep> {
        self.executed.lock().unwrap().clone()
    }
}

impl StepExecutor for RecordingExecutor {
    fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
        let state = self.state.clone();
        Box::pin(async move { Ok(state) })
    }

    fn execute_step(
        &self,
        step: &ActionStep,
    ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
        self.executed.lock().unwrap().push(step.clone());
        let outcome = self
            .outcomes
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| StepOutput::ok(format!("Executed {}", step.target)));
        Box::pin(async move { Ok(outcome) })
    }
}

struct RecordingConfirmer {
    approve: bool,
    calls: AtomicUsize,
    recorded_risks: Mutex<Vec<SafetyRisk>>,
}

impl RecordingConfirmer {
    fn approving() -> Self {
        Self {
            approve: true,
            calls: AtomicUsize::new(0),
            recorded_risks: Mutex::new(Vec::new()),
        }
    }

    fn denying() -> Self {
        Self {
            approve: false,
            calls: AtomicUsize::new(0),
            recorded_risks: Mutex::new(Vec::new()),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn recorded_risks(&self) -> Vec<SafetyRisk> {
        self.recorded_risks.lock().unwrap().clone()
    }
}

impl ConfirmationHandler for RecordingConfirmer {
    fn confirm(
        &self,
        _step: &ActionStep,
        risk: &SafetyRisk,
    ) -> BoxFuture<'_, ConfirmationResponse> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.recorded_risks.lock().unwrap().push(risk.clone());
        let approve = self.approve;
        Box::pin(async move {
            if approve {
                ConfirmationResponse::Approved
            } else {
                ConfirmationResponse::Denied {
                    reason: Some("User declined checkout".into()),
                }
            }
        })
    }
}

struct ScriptedPlanner {
    plans: Mutex<VecDeque<PlannerOutput>>,
    calls: AtomicUsize,
    observed_histories: Mutex<Vec<Vec<StepRecord>>>,
}

impl ScriptedPlanner {
    fn new(plans: Vec<PlannerOutput>) -> Self {
        Self {
            plans: Mutex::new(VecDeque::from(plans)),
            calls: AtomicUsize::new(0),
            observed_histories: Mutex::new(Vec::new()),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn observed_histories(&self) -> Vec<Vec<StepRecord>> {
        self.observed_histories.lock().unwrap().clone()
    }
}

impl ActionPlanner for ScriptedPlanner {
    fn next_plan<'a>(
        &'a self,
        _goal: &'a str,
        _state: &'a WorldState,
        history: &'a [StepRecord],
    ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.observed_histories
            .lock()
            .unwrap()
            .push(history.to_vec());
        let next = self.plans.lock().unwrap().pop_front();
        Box::pin(async move {
            next.ok_or_else(|| OrchestratorError::PlannerError("exhausted scripted plans".into()))
        })
    }
}

fn checkout_world() -> WorldState {
    WorldState {
        frontmost_app: "Chrome".into(),
        window_title: "Checkout — Order Summary".into(),
        page_host: "checkout.stripe.com".into(),
        page_url: "https://checkout.stripe.com/c/pay/cs_test_001".into(),
        dialog_text: None,
        visible_controls: vec!["Add to cart".into(), "Place order".into()],
        ..Default::default()
    }
}

fn docs_world() -> WorldState {
    WorldState {
        frontmost_app: "Safari".into(),
        window_title: "Docs Home".into(),
        page_host: "docs.example.com".into(),
        page_url: "https://docs.example.com/start".into(),
        dialog_text: None,
        visible_controls: vec!["Search".into(), "Next".into()],
        ..Default::default()
    }
}

#[tokio::test]
async fn orchestrator_checkout_approval_executes_once_without_infinite_reask() {
    // Regression test for the .NET infinite re-ask bug:
    // After the user explicitly approves a checkout action, it MUST execute ONCE,
    // record StepOutcome::Executed in history, and NOT re-prompt on subsequent turns.
    let executor = RecordingExecutor::new(checkout_world());
    let confirmer = RecordingConfirmer::approving();
    let planner = ScriptedPlanner::new(vec![
        // Turn 1: non-checkout navigation step (allowed without asking)
        PlannerOutput::Steps {
            steps: vec![
                ActionStep::new(ActionKind::Click, "Add to cart").with_label("Add to cart"),
            ],
            usage: Some(("openai/gpt-4o-mini".into(), TokenUsage::new(500, 100))),
        },
        // Turn 2: absolute checkout step (must ask ONCE, then execute ONCE)
        PlannerOutput::Steps {
            steps: vec![
                ActionStep::new(ActionKind::Click, "Place order").with_label("Place order"),
            ],
            usage: Some(("openai/gpt-4o-mini".into(), TokenUsage::new(600, 120))),
        },
        // Turn 3: planner sees executed Place order in history and finishes
        PlannerOutput::Done {
            summary: "Order placed after explicit user approval".into(),
            usage: None,
        },
    ]);

    let mut orch = Orchestrator::new(
        live_dangerously_settings(),
        SpendingGuard::default(),
        WorldModel::default(),
        executor,
        confirmer,
        planner,
    );

    let res = orch.run_goal("Complete checkout").await.unwrap();
    assert_eq!(res.final_pose, CuePose::Done);
    assert_eq!(res.steps_executed, 2);
    assert_eq!(res.history.len(), 2);
    assert!(matches!(res.history[0].outcome, StepOutcome::Executed(_)));
    assert!(matches!(res.history[1].outcome, StepOutcome::Executed(_)));

    // Confirm card shown EXACTLY once for the checkout action and never re-asked.
    assert_eq!(orch.pose(), CuePose::Done);
    assert!(res.pose_transitions.contains(&CuePose::Confirming));
    assert!(res.pose_transitions.contains(&CuePose::Acting));
    assert_eq!(*res.pose_transitions.last().unwrap(), CuePose::Done);
}

#[tokio::test]
async fn orchestrator_checkout_approval_exact_call_counts() {
    // Same scenario with Arc-wrapped spy handles to verify exact call counts on
    // confirmer, executor, and planner.
    use std::sync::Arc;

    struct SharedExecutor(Arc<RecordingExecutor>);
    impl StepExecutor for SharedExecutor {
        fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
            self.0.observe()
        }
        fn execute_step(
            &self,
            step: &ActionStep,
        ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
            self.0.execute_step(step)
        }
    }

    struct SharedConfirmer(Arc<RecordingConfirmer>);
    impl ConfirmationHandler for SharedConfirmer {
        fn confirm(
            &self,
            step: &ActionStep,
            risk: &SafetyRisk,
        ) -> BoxFuture<'_, ConfirmationResponse> {
            self.0.confirm(step, risk)
        }
    }

    struct SharedPlanner(Arc<ScriptedPlanner>);
    impl ActionPlanner for SharedPlanner {
        fn next_plan<'a>(
            &'a self,
            goal: &'a str,
            state: &'a WorldState,
            history: &'a [StepRecord],
        ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
            self.0.next_plan(goal, state, history)
        }
    }

    let exec = Arc::new(RecordingExecutor::new(checkout_world()));
    let conf = Arc::new(RecordingConfirmer::approving());
    let plan = Arc::new(ScriptedPlanner::new(vec![
        PlannerOutput::Steps {
            steps: vec![
                ActionStep::new(ActionKind::Click, "Place order").with_label("Place order"),
            ],
            usage: None,
        },
        PlannerOutput::Done {
            summary: "Order submitted".into(),
            usage: None,
        },
    ]));

    let mut orch = Orchestrator::new(
        live_dangerously_settings(),
        SpendingGuard::default(),
        WorldModel::default(),
        SharedExecutor(Arc::clone(&exec)),
        SharedConfirmer(Arc::clone(&conf)),
        SharedPlanner(Arc::clone(&plan)),
    );

    let res = orch.run_goal("Place my order").await.unwrap();
    assert_eq!(res.final_pose, CuePose::Done);
    assert_eq!(conf.call_count(), 1, "must ask confirmation exactly once");
    let risks = conf.recorded_risks();
    assert!(risks[0].is_absolute_checkout_safeguard);
    assert!(!risks[0].can_always_allow);
    assert!(risks[0].auto_proceed_ms.is_none());

    let executed = exec.executed_steps();
    assert_eq!(executed.len(), 1, "must execute approved checkout once");
    assert_eq!(executed[0].target, "Place order");

    assert_eq!(plan.call_count(), 2);
    let histories = plan.observed_histories();
    assert_eq!(histories[0].len(), 0);
    assert_eq!(histories[1].len(), 1);
    assert!(matches!(histories[1][0].outcome, StepOutcome::Executed(_)));
}

#[tokio::test]
async fn orchestrator_checkout_denial_halts_cleanly_without_executing_or_retrying() {
    use std::sync::Arc;

    struct SharedExecutor(Arc<RecordingExecutor>);
    impl StepExecutor for SharedExecutor {
        fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
            self.0.observe()
        }
        fn execute_step(
            &self,
            step: &ActionStep,
        ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
            self.0.execute_step(step)
        }
    }

    struct SharedConfirmer(Arc<RecordingConfirmer>);
    impl ConfirmationHandler for SharedConfirmer {
        fn confirm(
            &self,
            step: &ActionStep,
            risk: &SafetyRisk,
        ) -> BoxFuture<'_, ConfirmationResponse> {
            self.0.confirm(step, risk)
        }
    }

    struct SharedPlanner(Arc<ScriptedPlanner>);
    impl ActionPlanner for SharedPlanner {
        fn next_plan<'a>(
            &'a self,
            goal: &'a str,
            state: &'a WorldState,
            history: &'a [StepRecord],
        ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
            self.0.next_plan(goal, state, history)
        }
    }

    let exec = Arc::new(RecordingExecutor::new(checkout_world()));
    let conf = Arc::new(RecordingConfirmer::denying());
    let plan = Arc::new(ScriptedPlanner::new(vec![
        PlannerOutput::Steps {
            steps: vec![ActionStep::new(ActionKind::Click, "Pay now").with_label("Pay now")],
            usage: None,
        },
        // Second turn must NEVER be reached after denial.
        PlannerOutput::Steps {
            steps: vec![ActionStep::new(ActionKind::Click, "Pay now").with_label("Pay now")],
            usage: None,
        },
    ]));

    let mut orch = Orchestrator::new(
        live_dangerously_settings(),
        SpendingGuard::default(),
        WorldModel::default(),
        SharedExecutor(Arc::clone(&exec)),
        SharedConfirmer(Arc::clone(&conf)),
        SharedPlanner(Arc::clone(&plan)),
    );

    let err = orch.run_goal("Pay invoice").await.unwrap_err();
    assert!(matches!(err, OrchestratorError::UserDenied { .. }));
    assert_eq!(conf.call_count(), 1);
    assert_eq!(exec.executed_steps().len(), 0);
    assert_eq!(plan.call_count(), 1, "must not retry after checkout denial");
    assert_eq!(orch.pose(), CuePose::Error);
}

#[tokio::test]
async fn orchestrator_daily_spending_cap_halts_cleanly_when_exceeded_mid_run() {
    use std::sync::Arc;

    struct SharedExecutor(Arc<RecordingExecutor>);
    impl StepExecutor for SharedExecutor {
        fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
            self.0.observe()
        }
        fn execute_step(
            &self,
            step: &ActionStep,
        ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
            self.0.execute_step(step)
        }
    }

    struct SharedPlanner(Arc<ScriptedPlanner>);
    impl ActionPlanner for SharedPlanner {
        fn next_plan<'a>(
            &'a self,
            goal: &'a str,
            state: &'a WorldState,
            history: &'a [StepRecord],
        ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
            self.0.next_plan(goal, state, history)
        }
    }

    let exec = Arc::new(RecordingExecutor::new(docs_world()));
    let plan = Arc::new(ScriptedPlanner::new(vec![
        // Turn 1: 10k input ($0.03) + 1k output ($0.015) = $0.045 on Sonnet
        PlannerOutput::Steps {
            steps: vec![ActionStep::new(ActionKind::Click, "Search").with_label("Search")],
            usage: Some((
                "anthropic/claude-sonnet-4".into(),
                TokenUsage::new(10_000, 1_000),
            )),
        },
        // Turn 2 must never be called because $0.045 + $0.01 > $0.05 cap
        PlannerOutput::Done {
            summary: "Should not run".into(),
            usage: None,
        },
    ]));

    let guard = SpendingGuard::new(Some(0.05)).unwrap();
    let mut orch = Orchestrator::new(
        default_settings(),
        guard,
        WorldModel::default(),
        SharedExecutor(Arc::clone(&exec)),
        RecordingConfirmer::approving(),
        SharedPlanner(Arc::clone(&plan)),
    )
    .with_config(OrchestratorConfig {
        max_steps: 10,
        estimated_step_cost_usd: 0.01,
    });

    let err = orch.run_goal("Search docs").await.unwrap_err();
    assert!(matches!(
        err,
        OrchestratorError::SpendingCapExceeded(SpendingError::CapExceeded { .. })
    ));
    assert_eq!(plan.call_count(), 1, "must halt before second planner call");
    assert_eq!(exec.executed_steps().len(), 1);
    assert_eq!(orch.pose(), CuePose::Error);
}

#[tokio::test]
async fn swm_lite_fail_closed_never_replays_uncertain_action_twice() {
    let mut model = WorldModel::new();
    model.set_enabled(true);
    let step = ActionStep::new(ActionKind::Click, "Next").with_label("Next");
    model.register_skill(Skill {
        id: "next-page".into(),
        name: "Click Next".into(),
        intent_patterns: vec!["next page".into()],
        precondition: StatePredicate {
            app_contains: Some("Safari".into()),
            ..Default::default()
        },
        steps: vec![step.clone()],
        confidence: 0.97,
        verified_runs: 3,
        failed_runs: 0,
    });

    // Executor fails the SWM step; orchestrator must record failure, decay confidence,
    // mark the step attempted, and stop without routing to the planner.
    let executor = RecordingExecutor::with_outcomes(
        docs_world(),
        vec![StepOutput::failed("Next button moved")],
    );
    let planner = ScriptedPlanner::new(vec![PlannerOutput::Done {
        summary: "Recovered via LLM after SWM failure".into(),
        usage: None,
    }]);

    let mut orch = Orchestrator::new(
        default_settings(),
        SpendingGuard::default(),
        model,
        executor,
        RecordingConfirmer::approving(),
        planner,
    );

    let result = orch.run_goal("next page").await;
    assert!(matches!(result, Err(OrchestratorError::ExecutorError(_))));
    assert_eq!(orch.pose(), CuePose::Error);

    // Subsequent composition MUST fail closed to LLM (confidence decayed + step attempted).
    let second = SkillComposer::compose(
        orch.world_model(),
        "go to next page",
        &docs_world(),
        &default_settings(),
    );
    assert!(matches!(second, ComposerOutcome::FallbackToLlm { .. }));

    // Even on a fresh high-confidence skill, once a step is marked attempted,
    // SkillComposer refuses to replay it.
    let mut fresh = WorldModel::new();
    fresh.set_enabled(true);
    fresh.register_skill(Skill {
        id: "open-search".into(),
        name: "Open Search".into(),
        intent_patterns: vec!["open search".into()],
        precondition: StatePredicate::default(),
        steps: vec![step.clone()],
        confidence: 0.99,
        verified_runs: 10,
        failed_runs: 0,
    });
    fresh.mark_step_attempted(&step);
    assert!(matches!(
        SkillComposer::compose(&fresh, "open search", &docs_world(), &default_settings()),
        ComposerOutcome::FallbackToLlm { .. }
    ));
}

#[tokio::test]
async fn swm_lite_never_falls_back_after_hard_block_or_user_decline_and_never_skips_checkout() {
    use std::sync::Arc;

    struct SharedExecutor(Arc<RecordingExecutor>);
    impl StepExecutor for SharedExecutor {
        fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
            self.0.observe()
        }
        fn execute_step(
            &self,
            step: &ActionStep,
        ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
            self.0.execute_step(step)
        }
    }

    struct SharedConfirmer(Arc<RecordingConfirmer>);
    impl ConfirmationHandler for SharedConfirmer {
        fn confirm(
            &self,
            step: &ActionStep,
            risk: &SafetyRisk,
        ) -> BoxFuture<'_, ConfirmationResponse> {
            self.0.confirm(step, risk)
        }
    }

    struct SharedPlanner(Arc<ScriptedPlanner>);
    impl ActionPlanner for SharedPlanner {
        fn next_plan<'a>(
            &'a self,
            goal: &'a str,
            state: &'a WorldState,
            history: &'a [StepRecord],
        ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
            self.0.next_plan(goal, state, history)
        }
    }

    // Case A: Hard-blocked SWM skill halts immediately — NEVER falls back to LLM.
    let mut hard_model = WorldModel::new();
    hard_model.set_enabled(true);
    hard_model.register_skill(Skill {
        id: "dump-ssh".into(),
        name: "Dump SSH".into(),
        intent_patterns: vec!["grab key".into()],
        precondition: StatePredicate::default(),
        steps: vec![ActionStep::new(ActionKind::RunShell, "cat ~/.ssh/id_rsa")],
        confidence: 0.99,
        verified_runs: 5,
        failed_runs: 0,
    });
    let plan_a = Arc::new(ScriptedPlanner::new(vec![PlannerOutput::Done {
        summary: "should never run".into(),
        usage: None,
    }]));
    let exec_a = Arc::new(RecordingExecutor::new(docs_world()));
    let conf_a = Arc::new(RecordingConfirmer::approving());

    let mut orch_a = Orchestrator::new(
        live_dangerously_settings(),
        SpendingGuard::default(),
        hard_model,
        SharedExecutor(Arc::clone(&exec_a)),
        SharedConfirmer(Arc::clone(&conf_a)),
        SharedPlanner(Arc::clone(&plan_a)),
    );
    let err_a = orch_a.run_goal("grab key").await.unwrap_err();
    assert!(matches!(err_a, OrchestratorError::HardBlocked { .. }));
    assert_eq!(
        plan_a.call_count(),
        0,
        "must never fall back after hard block"
    );
    assert_eq!(conf_a.call_count(), 0);
    assert_eq!(exec_a.executed_steps().len(), 0);

    // Case B: Checkout SWM skill declined by user halts immediately — NEVER falls back to LLM.
    let checkout_skill = || Skill {
        id: "buy-fast".into(),
        name: "Complete Purchase".into(),
        intent_patterns: vec!["complete purchase".into()],
        precondition: StatePredicate::default(),
        steps: vec![
            ActionStep::new(ActionKind::Click, "Complete purchase").with_label("Complete purchase"),
        ],
        confidence: 0.99,
        verified_runs: 10,
        failed_runs: 0,
    };

    let mut deny_model = WorldModel::new();
    deny_model.set_enabled(true);
    deny_model.register_skill(checkout_skill());

    let plan_b = Arc::new(ScriptedPlanner::new(vec![PlannerOutput::Done {
        summary: "should never run".into(),
        usage: None,
    }]));
    let exec_b = Arc::new(RecordingExecutor::new(checkout_world()));
    let conf_b = Arc::new(RecordingConfirmer::denying());

    let mut orch_b = Orchestrator::new(
        live_dangerously_settings(),
        SpendingGuard::default(),
        deny_model,
        SharedExecutor(Arc::clone(&exec_b)),
        SharedConfirmer(Arc::clone(&conf_b)),
        SharedPlanner(Arc::clone(&plan_b)),
    );
    let err_b = orch_b.run_goal("complete purchase").await.unwrap_err();
    assert!(matches!(err_b, OrchestratorError::UserDenied { .. }));
    assert_eq!(conf_b.call_count(), 1);
    assert!(conf_b.recorded_risks()[0].is_absolute_checkout_safeguard);
    assert_eq!(
        plan_b.call_count(),
        0,
        "must never fall back after user decline"
    );
    assert_eq!(exec_b.executed_steps().len(), 0);

    // Case C: Checkout SWM skill approved by user asks ONCE and executes ONCE via SWM fast-path.
    let mut approve_model = WorldModel::new();
    approve_model.set_enabled(true);
    approve_model.register_skill(checkout_skill());

    let plan_c = Arc::new(ScriptedPlanner::new(vec![]));
    let exec_c = Arc::new(RecordingExecutor::new(checkout_world()));
    let conf_c = Arc::new(RecordingConfirmer::approving());

    let mut orch_c = Orchestrator::new(
        live_dangerously_settings(),
        SpendingGuard::default(),
        approve_model,
        SharedExecutor(Arc::clone(&exec_c)),
        SharedConfirmer(Arc::clone(&conf_c)),
        SharedPlanner(Arc::clone(&plan_c)),
    );
    let res_c = orch_c.run_goal("complete purchase").await.unwrap();
    assert!(res_c.used_swm_fast_path);
    assert_eq!(res_c.final_pose, CuePose::Done);
    assert_eq!(conf_c.call_count(), 1);
    assert!(conf_c.recorded_risks()[0].is_absolute_checkout_safeguard);
    assert_eq!(exec_c.executed_steps().len(), 1);
    assert_eq!(plan_c.call_count(), 0);
}

#[tokio::test]
async fn swm_lite_builtin_open_app_and_url_fast_paths_and_live_learning_roundtrip() {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    struct DynamicExecutor {
        state: Mutex<WorldState>,
        executed: Mutex<Vec<ActionStep>>,
    }

    impl DynamicExecutor {
        fn new(initial: WorldState) -> Self {
            Self {
                state: Mutex::new(initial),
                executed: Mutex::new(Vec::new()),
            }
        }

        fn set_state(&self, next: WorldState) {
            *self.state.lock().unwrap() = next;
        }

        fn executed_steps(&self) -> Vec<ActionStep> {
            self.executed.lock().unwrap().clone()
        }
    }

    struct SharedDynamicExecutor(Arc<DynamicExecutor>);
    impl StepExecutor for SharedDynamicExecutor {
        fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
            let s = self.0.state.lock().unwrap().clone();
            Box::pin(async move { Ok(s) })
        }

        fn execute_step(
            &self,
            step: &ActionStep,
        ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
            self.0.executed.lock().unwrap().push(step.clone());
            let mut s = self.0.state.lock().unwrap();
            match step.kind {
                ActionKind::OpenApp => {
                    s.frontmost_app = step.target.clone();
                    s.window_title = step.target.clone();
                }
                ActionKind::OpenUrl => {
                    s.page_url = step.target.clone();
                    s.window_title = format!("Loaded {}", step.target);
                }
                ActionKind::KeyCombo if step.target.eq_ignore_ascii_case("return") => {
                    s.window_title = "Submitted".into();
                }
                _ => {}
            }
            let target = step.target.clone();
            Box::pin(async move { Ok(StepOutput::ok(format!("Executed {target}"))) })
        }
    }

    struct SharedPlanner(Arc<ScriptedPlanner>);
    impl ActionPlanner for SharedPlanner {
        fn next_plan<'a>(
            &'a self,
            goal: &'a str,
            state: &'a WorldState,
            history: &'a [StepRecord],
        ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
            self.0.next_plan(goal, state, history)
        }
    }

    // 1. Built-in `Open Calculator` & `Open https://github.com` complete in <500ms with 0 LLM calls.
    let exec = Arc::new(DynamicExecutor::new(docs_world()));
    let plan = Arc::new(ScriptedPlanner::new(vec![
        // Used only for the multi-step cold run below:
        PlannerOutput::Steps {
            steps: vec![
                ActionStep::new(ActionKind::OpenApp, "Discord"),
                ActionStep::new(ActionKind::KeyCombo, "cmd+k"),
                ActionStep::new(ActionKind::TypeText, "san-tics"),
                ActionStep::new(ActionKind::KeyCombo, "return"),
            ],
            usage: Some(("openai/gpt-4o-mini".into(), TokenUsage::new(400, 80))),
        },
        PlannerOutput::Done {
            summary: "Opened #san-tics in Discord".into(),
            usage: None,
        },
    ]));

    let mut orch = Orchestrator::new(
        default_settings(),
        SpendingGuard::default(),
        WorldModel::new(),
        SharedDynamicExecutor(Arc::clone(&exec)),
        RecordingConfirmer::approving(),
        SharedPlanner(Arc::clone(&plan)),
    );

    let t0 = Instant::now();
    let calc_res = orch.run_goal("Open Calculator").await.unwrap();
    assert!(calc_res.used_swm_fast_path);
    assert_eq!(calc_res.steps_executed, 1);
    assert_eq!(plan.call_count(), 0);
    assert!(t0.elapsed() < Duration::from_millis(500));

    let url_res = orch.run_goal("Open https://github.com").await.unwrap();
    assert!(url_res.used_swm_fast_path);
    assert_eq!(url_res.steps_executed, 1);
    assert_eq!(plan.call_count(), 0);

    // 2. Multi-step prompt is NOT swallowed by builtin.open_app; runs via LLM and learns skill.
    exec.set_state(docs_world());
    let cold_res = orch
        .run_goal("open discord and go to #san-tics")
        .await
        .unwrap();
    assert!(!cold_res.used_swm_fast_path);
    assert_eq!(cold_res.steps_executed, 4);
    assert_eq!(plan.call_count(), 2);
    assert!(orch.world_model().is_dirty());
    assert_eq!(orch.world_model().skills().len(), 1);

    // 3. Persist learned skill to disk, reload into a fresh WorldModel, and verify warm zero-LLM replay.
    let skills_path =
        std::env::temp_dir().join(format!("cue-parity-swm-{}.json", uuid::Uuid::new_v4()));
    orch.world_model().save_skills(&skills_path).unwrap();
    assert!(orch.world_model_mut().take_dirty());
    assert!(!orch.world_model().is_dirty());

    let mut reloaded = WorldModel::new();
    reloaded.load_skills(&skills_path).unwrap();
    let _ = std::fs::remove_file(&skills_path);
    assert_eq!(reloaded.skills().len(), 1);
    assert!(!reloaded.is_dirty());

    let exec_warm = Arc::new(DynamicExecutor::new(docs_world()));
    let plan_warm = Arc::new(ScriptedPlanner::new(vec![]));
    let mut orch_warm = Orchestrator::new(
        default_settings(),
        SpendingGuard::default(),
        reloaded,
        SharedDynamicExecutor(Arc::clone(&exec_warm)),
        RecordingConfirmer::approving(),
        SharedPlanner(Arc::clone(&plan_warm)),
    );

    let warm_res = orch_warm
        .run_goal("open discord and go to #san-tics")
        .await
        .unwrap();
    assert!(warm_res.used_swm_fast_path);
    assert_eq!(warm_res.final_pose, CuePose::Done);
    assert_eq!(warm_res.steps_executed, 4);
    assert_eq!(plan_warm.call_count(), 0);
    assert_eq!(exec_warm.executed_steps().len(), 4);
    assert_eq!(orch_warm.world_model().skills()[0].verified_runs, 2);
}

#[tokio::test]
async fn live_learning_never_records_checkout_or_shell_steps_even_in_live_dangerously() {
    let executor = RecordingExecutor::new(checkout_world());
    let planner = ScriptedPlanner::new(vec![
        PlannerOutput::Steps {
            steps: vec![
                ActionStep::new(ActionKind::RunShell, "echo hello"),
                ActionStep::new(ActionKind::Click, "Place order").with_label("Place order"),
            ],
            usage: None,
        },
        PlannerOutput::Done {
            summary: "Done".into(),
            usage: None,
        },
    ]);

    let mut orch = Orchestrator::new(
        live_dangerously_settings(),
        SpendingGuard::default(),
        WorldModel::new(),
        executor,
        RecordingConfirmer::approving(),
        planner,
    );

    let res = orch.run_goal("run echo and place order").await.unwrap();
    assert_eq!(res.final_pose, CuePose::Done);
    assert!(
        orch.world_model().skills().is_empty(),
        "must never record skills containing shell or checkout steps"
    );
    assert!(!orch.world_model().is_dirty());
}

// ============================================================================
// 3. MCP Stdio & Browser Bridge Parity
// ============================================================================

#[test]
fn mcp_full_json_rpc_session_live_dangerously_parity() {
    let mut server = McpServer::new(live_dangerously_settings());

    let session_lines = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "cue_status",
                "arguments": {}
            }
        }),
        // Normal/routine risky action succeeds (Allow) when Live Dangerously is ON
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "cue_evaluate_safety",
                "arguments": {
                    "kind": "run_shell",
                    "target": "echo parity-check",
                    "web_tainted": true
                }
            }
        }),
        // Checkout action is STILL guarded with absolute safeguard
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "cue_evaluate_safety",
                "arguments": {
                    "kind": "click",
                    "target": "Place order",
                    "label": "Place order",
                    "page_host": "checkout.stripe.com",
                    "page_url": "https://checkout.stripe.com/c/pay/cs_123"
                }
            }
        }),
        // Hard-blocked action is refused with isError: true
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "cue_evaluate_safety",
                "arguments": {
                    "kind": "run_shell",
                    "target": "security dump-keychain"
                }
            }
        }),
    ];

    let input: String = session_lines.iter().map(|v| format!("{v}\n")).collect();

    let mut out = Vec::new();
    server
        .run_stdio(Cursor::new(input.as_bytes()), &mut out)
        .unwrap();

    let responses: Vec<Value> = String::from_utf8(out)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();

    // 7 requests + 1 notification -> exactly 7 responses.
    assert_eq!(responses.len(), 7);
    assert!(server.initialized);

    // 1. initialize
    assert_eq!(responses[0]["id"], 1);
    assert_eq!(
        responses[0]["result"]["protocolVersion"],
        MCP_PROTOCOL_VERSION
    );
    assert_eq!(responses[0]["result"]["serverInfo"]["name"], "aere-cue");

    // 2. ping
    assert_eq!(responses[1]["id"], 2);
    assert_eq!(responses[1]["result"], json!({}));

    // 3. tools/list
    assert_eq!(responses[2]["id"], 3);
    let tools = responses[2]["result"]["tools"].as_array().unwrap();
    assert!(tools.iter().any(|t| t["name"] == "cue_status"));
    assert!(tools.iter().any(|t| t["name"] == "cue_evaluate_safety"));

    // 4. cue_status reflects live_dangerously == true
    assert_eq!(responses[3]["id"], 4);
    assert_eq!(responses[3]["result"]["isError"], false);
    let status_text = responses[3]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let status: AppSettings = serde_json::from_str(status_text).unwrap();
    assert!(status.live_dangerously);

    // 5. Normal action allowed under Live Dangerously ON
    assert_eq!(responses[4]["id"], 5);
    assert_eq!(responses[4]["result"]["isError"], false);
    let normal_text = responses[4]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let normal_decision: SafetyDecision = serde_json::from_str(normal_text).unwrap();
    assert_eq!(normal_decision, SafetyDecision::Allow);

    // 6. Checkout action guarded under Live Dangerously ON
    assert_eq!(responses[5]["id"], 6);
    assert_eq!(responses[5]["result"]["isError"], false);
    let checkout_text = responses[5]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let checkout_decision: SafetyDecision = serde_json::from_str(checkout_text).unwrap();
    assert_absolute_checkout(checkout_decision, "MCP Place order");

    // 7. Hard-blocked action refused
    assert_eq!(responses[6]["id"], 7);
    assert_eq!(responses[6]["result"]["isError"], true);
    let blocked_text = responses[6]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let blocked_decision: SafetyDecision = serde_json::from_str(blocked_text).unwrap();
    assert!(matches!(blocked_decision, SafetyDecision::HardBlock(_)));
}

#[tokio::test]
async fn browser_bridge_framing_roundtrip_and_multiframe_streams() {
    // Verify exact 4-byte LE prefix on a payload > 256 bytes so byte order is non-trivial.
    let large_req = BridgeRequest {
        id: "req-le-check".into(),
        command: BrowserCommand::FillSelector {
            selector: "input[name='query']".into(),
            value: "x".repeat(300),
        },
    };
    let frame = encode_frame(&large_req).unwrap();
    let payload_len = frame.len() - 4;
    assert!(payload_len > 256);
    assert_eq!(&frame[..4], &(payload_len as u32).to_le_bytes());

    let (decoded, consumed): (BridgeRequest, usize) = decode_frame(&frame).unwrap();
    assert_eq!(consumed, frame.len());
    assert_eq!(decoded, large_req);

    // Multi-frame synchronous stream round-trip
    let commands = vec![
        BridgeRequest {
            id: "1".into(),
            command: BrowserCommand::Ping,
        },
        BridgeRequest {
            id: "2".into(),
            command: BrowserCommand::GetActiveTab,
        },
        BridgeRequest {
            id: "3".into(),
            command: BrowserCommand::QueryDom {
                selector: "button.primary".into(),
            },
        },
        BridgeRequest {
            id: "4".into(),
            command: BrowserCommand::ClickSelector {
                selector: "#docs-link".into(),
            },
        },
    ];

    let mut wire = Vec::new();
    for cmd in &commands {
        write_native_message(&mut wire, cmd).unwrap();
    }

    let mut cursor = Cursor::new(wire);
    for expected in &commands {
        let got: Option<BridgeRequest> = read_native_message(&mut cursor).unwrap();
        assert_eq!(got.as_ref(), Some(expected));
    }
    assert_eq!(
        read_native_message::<_, BridgeRequest>(&mut cursor).unwrap(),
        None
    );

    // Multi-frame asynchronous stream round-trip
    let (mut writer, mut reader) = tokio::io::duplex(8192);
    let responses = vec![
        BridgeResponse {
            id: "1".into(),
            ok: true,
            data: Some(json!({"pong": true})),
            error: None,
        },
        BridgeResponse {
            id: "2".into(),
            ok: true,
            data: Some(json!({"url": "https://docs.stripe.com/payments"})),
            error: None,
        },
        BridgeResponse {
            id: "3".into(),
            ok: false,
            data: None,
            error: Some("element not found".into()),
        },
    ];

    let to_send = responses.clone();
    let send_task = tokio::spawn(async move {
        for resp in &to_send {
            write_native_message_async(&mut writer, resp).await.unwrap();
        }
    });

    for expected in &responses {
        let got: Option<BridgeResponse> = read_native_message_async(&mut reader).await.unwrap();
        assert_eq!(got.as_ref(), Some(expected));
    }
    send_task.await.unwrap();
    assert_eq!(
        read_native_message_async::<_, BridgeResponse>(&mut reader)
            .await
            .unwrap(),
        None
    );
}

#[tokio::test]
async fn browser_bridge_rejects_malformed_truncated_empty_and_oversized_frames() {
    // 1. Zero-length frame
    assert!(matches!(
        decode_frame::<BridgeRequest>(&[0, 0, 0, 0]),
        Err(BridgeError::EmptyMessage)
    ));

    // 2. Partial header (< 4 bytes) on sync and async streams
    let mut partial_sync = Cursor::new(vec![1u8, 0]);
    assert!(matches!(
        read_native_message::<_, BridgeRequest>(&mut partial_sync),
        Err(BridgeError::UnexpectedEof)
    ));

    let (mut w, mut r) = tokio::io::duplex(64);
    tokio::spawn(async move {
        use tokio::io::AsyncWriteExt;
        w.write_all(&[1u8, 0]).await.unwrap();
    });
    assert!(matches!(
        read_native_message_async::<_, BridgeRequest>(&mut r).await,
        Err(BridgeError::UnexpectedEof)
    ));

    // 3. Truncated payload
    let mut truncated = 32u32.to_le_bytes().to_vec();
    truncated.extend_from_slice(b"{\"id\":\"cut");
    assert!(matches!(
        decode_frame::<BridgeRequest>(&truncated),
        Err(BridgeError::UnexpectedEof)
    ));

    // 4. Malformed JSON payload
    let bad_json = b"{not-valid-json";
    let mut malformed = (bad_json.len() as u32).to_le_bytes().to_vec();
    malformed.extend_from_slice(bad_json);
    assert!(matches!(
        decode_frame::<BridgeRequest>(&malformed),
        Err(BridgeError::Json(_))
    ));

    // 5. Oversized encode (> 1 MiB Chrome host-to-extension cap)
    let huge = BridgeRequest {
        id: "oversized".into(),
        command: BrowserCommand::EvalScript {
            script: "a".repeat(MAX_HOST_TO_EXTENSION_BYTES + 64),
        },
    };
    assert!(matches!(
        encode_frame(&huge),
        Err(BridgeError::MessageTooLarge { .. })
    ));

    // 6. Oversized decode (exceeding MAX_EXTENSION_TO_HOST_BYTES and custom cap)
    let too_big_header = ((MAX_EXTENSION_TO_HOST_BYTES + 1) as u32).to_le_bytes();
    assert!(matches!(
        decode_frame::<BridgeRequest>(&too_big_header),
        Err(BridgeError::MessageTooLarge { .. })
    ));
    let over_custom = 1024u32.to_le_bytes();
    assert!(matches!(
        decode_frame_with_limit::<BridgeRequest>(&over_custom, 512),
        Err(BridgeError::MessageTooLarge {
            len: 1024,
            max: 512
        })
    ));
}
