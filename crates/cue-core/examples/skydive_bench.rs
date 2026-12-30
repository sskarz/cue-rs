//! Deterministic offline benchmark suite for the `cue-core` computer-use loop.
//!
//! Each scenario models the observation, settling, action, and planning work of a
//! Skydive-Arena task-shaped session (13 tasks across A1..E4) plus warm SWM-Lite replays,
//! click-failure recovery, repeated-batch stall loops, diagnostics logging throughput, and
//! SWM composition latency. Observation and action costs are modelled with real sleeps so
//! the orchestrator's settle / observe / recovery decisions show up directly in wall-clock
//! time, while planner latency is recorded separately so results are deterministic.
//!
//! Usage:
//!   cargo run --release -p cue-core --example skydive_bench
//!   cargo run --release -p cue-core --example skydive_bench -- --json /tmp/skydive_bench.json

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cue_core::diagnostics::RotatingLogger;
use cue_core::swm::ComposerOutcome;
use cue_core::{
    ActionKind, ActionPlanner, ActionStep, AppSettings, BoxFuture, Orchestrator,
    OrchestratorConfig, OrchestratorError, PlannerOutput, Skill, SkillComposer, SpendingGuard,
    StatePredicate, StepExecutor, StepOutput, WorldModel, WorldState,
};

/// Modelled observation costs for a desktop app profile.
#[derive(Clone, Copy)]
struct Profile {
    /// AX tree walk + screenshot capture + encode (parallelized in production).
    full_observe_ms: u64,
    /// Frontmost app + window title + browser URL probe.
    light_observe_ms: u64,
    /// Whether the executor implements fast `observe_light`.
    uses_light: bool,
}

/// Safari showing a local canvas/WebGL Skydive-Arena page.
const ARENA_CANVAS: Profile = Profile {
    full_observe_ms: 85,
    light_observe_ms: 18,
    uses_light: true,
};

/// Native-ish AX-rich app (browser-hosted spreadsheet with rich AX controls).
const ARENA_SHEET: Profile = Profile {
    full_observe_ms: 80,
    light_observe_ms: 15,
    uses_light: true,
};

fn action_cost_ms(step: &ActionStep) -> u64 {
    match step.kind {
        ActionKind::OpenApp => 140,
        ActionKind::OpenUrl => 90,
        ActionKind::TypeText => 14,
        ActionKind::Click => 10,
        ActionKind::KeyCombo => 6,
        ActionKind::SubmitForm | ActionKind::SendMessage => 30,
        _ => 8,
    }
}

type EffectFn = Arc<dyn Fn(&WorldState, &ActionStep) -> (WorldState, StepOutput) + Send + Sync>;

struct SimExecutor {
    profile: Profile,
    state: Mutex<WorldState>,
    effect: EffectFn,
    executed: Mutex<Vec<ActionStep>>,
    full_observes: AtomicUsize,
    light_observes: AtomicUsize,
}

impl SimExecutor {
    fn new(profile: Profile, initial: WorldState, effect: EffectFn) -> Self {
        Self {
            profile,
            state: Mutex::new(initial),
            effect,
            executed: Mutex::new(Vec::new()),
            full_observes: AtomicUsize::new(0),
            light_observes: AtomicUsize::new(0),
        }
    }
}

#[derive(Clone)]
struct SharedExecutor(Arc<SimExecutor>);

impl StepExecutor for SharedExecutor {
    fn observe(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
        self.0.full_observes.fetch_add(1, Ordering::SeqCst);
        let ms = self.0.profile.full_observe_ms;
        let state = self.0.state.lock().unwrap().clone();
        Box::pin(async move {
            if ms > 0 {
                tokio::time::sleep(Duration::from_millis(ms)).await;
            }
            Ok(state)
        })
    }

    fn uses_light_observe(&self) -> bool {
        self.0.profile.uses_light
    }

    fn observe_light(&self) -> BoxFuture<'_, Result<WorldState, OrchestratorError>> {
        self.0.light_observes.fetch_add(1, Ordering::SeqCst);
        let ms = self.0.profile.light_observe_ms;
        let full = self.0.state.lock().unwrap().clone();
        let light = WorldState {
            frontmost_app: full.frontmost_app,
            window_title: full.window_title,
            page_host: full.page_host,
            page_url: full.page_url,
            ..Default::default()
        };
        Box::pin(async move {
            if ms > 0 {
                tokio::time::sleep(Duration::from_millis(ms)).await;
            }
            Ok(light)
        })
    }

    fn execute_step(
        &self,
        step: &ActionStep,
    ) -> BoxFuture<'_, Result<StepOutput, OrchestratorError>> {
        let ms = action_cost_ms(step);
        let output = {
            let mut state = self.0.state.lock().unwrap();
            let (next, out) = (self.0.effect)(&state, step);
            *state = next;
            out
        };
        self.0.executed.lock().unwrap().push(step.clone());
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            Ok(output)
        })
    }
}

struct SimPlanner {
    plans: Mutex<VecDeque<PlannerOutput>>,
    plan_ms: u64,
    calls: AtomicUsize,
}

impl SimPlanner {
    fn new(plans: Vec<PlannerOutput>, plan_ms: u64) -> Self {
        Self {
            plans: Mutex::new(VecDeque::from(plans)),
            plan_ms,
            calls: AtomicUsize::new(0),
        }
    }
}

#[derive(Clone)]
struct SharedPlanner(Arc<SimPlanner>);

impl ActionPlanner for SharedPlanner {
    fn next_plan<'a>(
        &'a self,
        _goal: &'a str,
        _state: &'a WorldState,
        _history: &'a [cue_core::StepRecord],
    ) -> BoxFuture<'a, Result<PlannerOutput, OrchestratorError>> {
        self.0.calls.fetch_add(1, Ordering::SeqCst);
        let ms = self.0.plan_ms;
        let next = self.0.plans.lock().unwrap().pop_front();
        Box::pin(async move {
            if ms > 0 {
                tokio::time::sleep(Duration::from_millis(ms)).await;
            }
            next.ok_or_else(|| OrchestratorError::PlannerError("script exhausted".into()))
        })
    }
}

fn steps(items: Vec<ActionStep>) -> PlannerOutput {
    PlannerOutput::Steps {
        steps: items,
        usage: None,
    }
}

fn done(summary: &str) -> PlannerOutput {
    PlannerOutput::Done {
        summary: summary.into(),
        usage: None,
    }
}

fn click(target: &str) -> ActionStep {
    ActionStep::new(ActionKind::Click, target).with_label(target)
}

fn key(target: &str) -> ActionStep {
    ActionStep::new(ActionKind::KeyCombo, target)
}

fn type_text(text: &str) -> ActionStep {
    ActionStep::new(ActionKind::TypeText, text)
}

fn open_app(app: &str) -> ActionStep {
    ActionStep::new(ActionKind::OpenApp, app)
}

fn no_effect() -> EffectFn {
    Arc::new(|state, step| {
        (
            state.clone(),
            StepOutput::ok(format!("{:?} {}", step.kind, step.target)),
        )
    })
}

fn arena_state(task: &str) -> WorldState {
    WorldState {
        frontmost_app: "Safari".into(),
        window_title: format!("SkyDive-Arena - {task}"),
        page_host: "127.0.0.1".into(),
        page_url: format!("http://127.0.0.1:18923/?lang=en#{task}"),
        visible_controls: vec!["SkyDive-Arena".into()],
        ..Default::default()
    }
}

fn desk_effect() -> EffectFn {
    Arc::new(|state, step| {
        let mut next = state.clone();
        match step.kind {
            ActionKind::Click => {
                next.focused_role = Some("TextField".into());
                next.focused_value = Some(format!("{}:", step.target));
            }
            ActionKind::TypeText => {
                let base = state.focused_value.clone().unwrap_or_default();
                next.focused_value = Some(format!("{base}{}", step.target));
            }
            ActionKind::KeyCombo if step.target.eq_ignore_ascii_case("return") => {
                if let Some(committed) = state.focused_value.clone() {
                    if !next.visible_controls.contains(&committed) {
                        next.visible_controls.push(committed);
                    }
                    next.focused_value = None;
                }
            }
            _ => {}
        }
        (
            next,
            StepOutput::ok(format!("{:?} {}", step.kind, step.target)),
        )
    })
}

#[derive(Clone)]
struct Scenario {
    id: &'static str,
    name: &'static str,
    category: &'static str,
    /// "native-loop", "requires-audio", "requires-drag", "swm-warm", "recovery", "stall".
    capability: &'static str,
    profile: Profile,
    initial: WorldState,
    goal: &'static str,
    max_steps: usize,
    plan_ms: u64,
    script: Vec<PlannerOutput>,
    effect: EffectFn,
}

#[derive(Clone)]
struct ScenarioResult {
    id: String,
    name: String,
    category: String,
    capability: String,
    status: String,
    wall_ms: f64,
    planner_calls: usize,
    steps: usize,
    full_observes: usize,
    light_observes: usize,
    summary: String,
}

fn run_scenario(scenario: &Scenario) -> ScenarioResult {
    let executor = Arc::new(SimExecutor::new(
        scenario.profile,
        scenario.initial.clone(),
        Arc::clone(&scenario.effect),
    ));
    let planner = Arc::new(SimPlanner::new(scenario.script.clone(), scenario.plan_ms));
    let mut model = WorldModel::new();
    model.set_enabled(true);
    let mut orch = Orchestrator::new(
        AppSettings::default(),
        SpendingGuard::default(),
        model,
        SharedExecutor(Arc::clone(&executor)),
        AlwaysApprove,
        SharedPlanner(Arc::clone(&planner)),
    )
    .with_config(OrchestratorConfig {
        max_steps: scenario.max_steps,
        estimated_step_cost_usd: 0.01,
    });

    let started = Instant::now();
    let result = futures_lite_block_on(orch.run_goal(scenario.goal));
    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;

    let (status, steps, summary) = match result {
        Ok(res) => ("done".to_string(), res.steps_executed, res.summary.clone()),
        Err(err) => (
            format!("error: {}", error_kind(&err)),
            executor.executed.lock().unwrap().len(),
            err.to_string(),
        ),
    };
    ScenarioResult {
        id: scenario.id.to_string(),
        name: scenario.name.to_string(),
        category: scenario.category.to_string(),
        capability: scenario.capability.to_string(),
        status,
        wall_ms,
        planner_calls: planner.calls.load(Ordering::SeqCst),
        steps,
        full_observes: executor.full_observes.load(Ordering::SeqCst),
        light_observes: executor.light_observes.load(Ordering::SeqCst),
        summary,
    }
}

fn error_kind(err: &OrchestratorError) -> &'static str {
    match err {
        OrchestratorError::SpendingCapExceeded(_) => "spending_cap",
        OrchestratorError::HardBlocked { .. } => "hard_blocked",
        OrchestratorError::UserDenied { .. } => "user_denied",
        OrchestratorError::MaxStepsExceeded(_) => "max_steps",
        OrchestratorError::ExecutorError(_) => "executor_error",
        OrchestratorError::PlannerError(_) => "planner_error",
        other => {
            if other.to_string().contains("no visible progress") {
                "no_progress"
            } else {
                "other"
            }
        }
    }
}

/// Minimal block_on so the example does not depend on tokio's `rt` feature macros.
fn futures_lite_block_on<F: std::future::Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("tokio runtime")
        .block_on(future)
}

struct AlwaysApprove;

impl cue_core::ConfirmationHandler for AlwaysApprove {
    fn confirm(
        &self,
        _step: &ActionStep,
        _risk: &cue_core::SafetyRisk,
    ) -> BoxFuture<'_, cue_core::ConfirmationResponse> {
        Box::pin(async { cue_core::ConfirmationResponse::Approved })
    }
}

fn arena_scenarios() -> Vec<Scenario> {
    let mut out = Vec::new();
    let canvas = |id, name, category, capability, task: &'static str| Scenario {
        id,
        name,
        category,
        capability,
        profile: ARENA_CANVAS,
        initial: arena_state(task),
        goal: "play the task",
        max_steps: 30,
        plan_ms: 0,
        script: Vec::new(),
        effect: no_effect(),
    };

    // A1 Cups: 10 rounds of coordinate clicks on a canvas (vision-only, no drag needed).
    let mut a1 = canvas(
        "A1_cups",
        "Where's the Ball? (10 cup clicks)",
        "A: Vision",
        "native-loop",
        "cups",
    );
    a1.script = (0..10)
        .map(|i| {
            steps(vec![click(&format!(
                "{},{}",
                340 + (i * 37) % 380,
                430 + (i * 23) % 80
            ))])
        })
        .chain(std::iter::once(done("clicked cups")))
        .collect();
    out.push(a1);

    // A2 Penguin: requires continuous mouse drag; model 5 pointer attempts.
    let mut a2 = canvas(
        "A2_penguin",
        "Draw a Way Home (5 pointer attempts)",
        "A: Vision",
        "requires-drag",
        "penguin",
    );
    a2.script = (0..5)
        .map(|i| steps(vec![click(&format!("{},{}", 300 + i * 44, 390 + i * 6))]))
        .chain(std::iter::once(done("pointer attempts exhausted")))
        .collect();
    out.push(a2);

    // B1 That: 3 rounds of guess clicks (speech deictic grounding not available).
    let mut b1 = canvas(
        "B1_that",
        "That One! (3 guess clicks)",
        "B: Audio-Visual",
        "requires-audio",
        "that",
    );
    b1.script = (0..3)
        .map(|i| steps(vec![click(&format!("{},{}", 380 + i * 90, 330))]))
        .chain(std::iter::once(done("3 guesses")))
        .collect();
    out.push(b1);

    // B2 Chorus: 8 two-key batches (keyboard-only repeated batches must never auto-abort).
    let mut b2 = canvas(
        "B2_chorus",
        "Catch the Chorus (8 two-key batches)",
        "B: Audio-Visual",
        "requires-audio",
        "chorus",
    );
    b2.script = (0..8)
        .map(|_| steps(vec![key("a"), key("s")]))
        .chain(std::iter::once(done("8 key batches")))
        .collect();
    out.push(b2);

    // B3 Foley: 6 Space presses.
    let mut b3 = canvas(
        "B3_foley",
        "Foley Studio (6 Space presses)",
        "B: Audio-Visual",
        "requires-audio",
        "foley",
    );
    b3.script = (0..6)
        .map(|_| steps(vec![key("space")]))
        .chain(std::iter::once(done("6 presses")))
        .collect();
    out.push(b3);

    // C1 Stop: 6 identical no-change clicks (stall/loop detection scenario).
    let mut c1 = canvas(
        "C1_stop",
        "Not You! (6 identical no-change clicks)",
        "C: Collaboration",
        "stall-loop",
        "stop",
    );
    c1.script = (0..6)
        .map(|_| steps(vec![click("470,300")]))
        .chain(std::iter::once(done("6 clicks")))
        .collect();
    out.push(c1);

    // C2 Studio: 5 dragging attempts modelled as clicks.
    let mut c2 = canvas(
        "C2_studio",
        "Poster Partners (5 canvas clicks)",
        "C: Collaboration",
        "requires-drag",
        "studio",
    );
    c2.script = (0..5)
        .map(|i| steps(vec![click(&format!("{},{}", 250 + i * 72, 300 + i * 18))]))
        .chain(std::iter::once(done("canvas clicks done")))
        .collect();
    out.push(c2);

    // D1 Courier: 5 seat selections.
    let mut d1 = canvas(
        "D1_courier",
        "Memory Express (5 seat clicks)",
        "D: Memory",
        "requires-audio",
        "courier",
    );
    d1.script = (0..5)
        .map(|i| steps(vec![click(&format!("{},{}", 280 + i * 88, 380))]))
        .chain(std::iter::once(done("seats checked")))
        .collect();
    out.push(d1);

    // D2 Festival: 4 drag-like batches (click + tab).
    let mut d2 = canvas(
        "D2_festival",
        "Festival Manager (4 click+tab batches)",
        "D: Memory",
        "requires-audio",
        "festival",
    );
    d2.script = (0..4)
        .map(|i| {
            steps(vec![
                click(&format!("{},{}", 300 + i * 95, 260)),
                key("tab"),
            ])
        })
        .chain(std::iter::once(done("schedule drafted")))
        .collect();
    out.push(d2);

    // E1 Duet: 8 distinct key presses.
    let mut e1 = canvas(
        "E1_duet",
        "Play a Duet (8 key presses)",
        "E: Comprehensive",
        "requires-audio",
        "duet",
    );
    e1.script = ["a", "s", "d", "f", "g", "h", "j", "k"]
        .into_iter()
        .map(|k| steps(vec![key(k)]))
        .chain(std::iter::once(done("phrase played")))
        .collect();
    out.push(e1);

    // E2 Desk: 4 rounds of click-cell, type, Return inside a browser spreadsheet.
    let mut e2 = canvas(
        "E2_desk",
        "Deadline Desk (4 type+Return rounds)",
        "E: Comprehensive",
        "requires-audio",
        "desk",
    );
    e2.profile = ARENA_SHEET;
    e2.effect = desk_effect();
    e2.initial.visible_controls = vec![
        "A1 empty".into(),
        "A2 empty".into(),
        "A3 empty".into(),
        "Submit".into(),
    ];
    let rows = [
        ("A1", "12"),
        ("A2", "18"),
        ("A3", "9"),
        ("A4", "=SUM(A1:A3)"),
    ];
    e2.script = rows
        .iter()
        .map(|(cell, value)| steps(vec![click(cell), type_text(value), key("return")]))
        .chain(std::iter::once(done("sheet filled")))
        .collect();
    out.push(e2);

    // E3 Mask: 4 hold-and-drag attempts modelled as clicks.
    let mut e3 = canvas(
        "E3_mask",
        "Live Privacy Guard (4 mask clicks)",
        "E: Comprehensive",
        "requires-audio",
        "mask",
    );
    e3.script = (0..4)
        .map(|i| steps(vec![click(&format!("{},{}", 420 + i * 40, 340))]))
        .chain(std::iter::once(done("mask attempts done")))
        .collect();
    out.push(e3);

    // E4 Robot: 4 drag+key attempts in a 3D canvas.
    let mut e4 = canvas(
        "E4_robot",
        "Conveyor Robot (4 drag+key attempts)",
        "E: Comprehensive",
        "requires-drag",
        "robot",
    );
    e4.script = (0..4)
        .map(|i| {
            steps(vec![
                click(&format!("{},{}", 500 + i * 36, 300 + i * 12)),
                key("space"),
            ])
        })
        .chain(std::iter::once(done("robot attempts done")))
        .collect();
    out.push(e4);

    out
}

#[derive(Clone)]
struct WarmResult {
    scenario: String,
    cold_status: String,
    cold_ms: f64,
    cold_calls: usize,
    warm_status: String,
    warm_ms: f64,
    warm_used_swm: bool,
    warm_calls: usize,
    warm_steps: usize,
    warm_summary: String,
}

fn run_warm_swm() -> WarmResult {
    let initial = WorldState {
        frontmost_app: "Finder".into(),
        window_title: "Desktop".into(),
        ..Default::default()
    };
    let effect: EffectFn = Arc::new(|state, step| {
        let mut next = state.clone();
        match step.kind {
            ActionKind::OpenApp => {
                next.frontmost_app = step.target.clone();
                next.window_title = step.target.clone();
            }
            ActionKind::KeyCombo if step.target.eq_ignore_ascii_case("return") => {
                next.window_title = "#san-tics - Discord".into();
            }
            _ => {}
        }
        (
            next,
            StepOutput::ok(format!("{:?} {}", step.kind, step.target)),
        )
    });
    let goal = "open discord and go to #san-tics";
    let script = vec![
        steps(vec![
            open_app("Discord"),
            key("cmd+k"),
            type_text("san-tics"),
            key("return"),
        ]),
        done("Opened #san-tics in Discord"),
    ];

    let mut model = WorldModel::new();
    model.set_enabled(true);
    let executor = Arc::new(SimExecutor::new(
        ARENA_CANVAS,
        initial.clone(),
        Arc::clone(&effect),
    ));
    let planner = Arc::new(SimPlanner::new(script, 0));
    let mut cold_orch = Orchestrator::new(
        AppSettings::default(),
        SpendingGuard::default(),
        model,
        SharedExecutor(Arc::clone(&executor)),
        AlwaysApprove,
        SharedPlanner(Arc::clone(&planner)),
    )
    .with_config(OrchestratorConfig {
        max_steps: 20,
        estimated_step_cost_usd: 0.01,
    });
    let started = Instant::now();
    let cold = futures_lite_block_on(cold_orch.run_goal(goal));
    let cold_ms = started.elapsed().as_secs_f64() * 1000.0;
    let cold_calls = planner.calls.load(Ordering::SeqCst);
    let cold_status = match &cold {
        Ok(_) => "done".to_string(),
        Err(e) => format!("error: {}", error_kind(e)),
    };
    if cold.is_err() {
        return WarmResult {
            scenario: "W1_discord_warm_replay".into(),
            cold_status,
            cold_ms,
            cold_calls,
            warm_status: "skipped".into(),
            warm_ms: 0.0,
            warm_used_swm: false,
            warm_calls: 0,
            warm_steps: 0,
            warm_summary: String::new(),
        };
    }

    // Warm run: same learned WorldModel, fresh desktop state, planner must never be called.
    let warm_executor = Arc::new(SimExecutor::new(ARENA_CANVAS, initial, effect));
    let warm_planner = Arc::new(SimPlanner::new(Vec::new(), 0));
    let warm_model = cold_orch.world_model().clone();
    let mut warm_orch = Orchestrator::new(
        AppSettings::default(),
        SpendingGuard::default(),
        warm_model,
        SharedExecutor(Arc::clone(&warm_executor)),
        AlwaysApprove,
        SharedPlanner(Arc::clone(&warm_planner)),
    )
    .with_config(OrchestratorConfig {
        max_steps: 20,
        estimated_step_cost_usd: 0.01,
    });
    let started = Instant::now();
    let warm = futures_lite_block_on(warm_orch.run_goal(goal));
    let warm_ms = started.elapsed().as_secs_f64() * 1000.0;
    let (warm_status, warm_used_swm, warm_steps, warm_summary) = match warm {
        Ok(res) => (
            "done".to_string(),
            res.used_swm_fast_path,
            res.steps_executed,
            res.summary,
        ),
        Err(e) => (
            format!("error: {}", error_kind(&e)),
            false,
            0,
            e.to_string(),
        ),
    };
    WarmResult {
        scenario: "W1_discord_warm_replay".into(),
        cold_status,
        cold_ms,
        cold_calls,
        warm_status,
        warm_ms,
        warm_used_swm,
        warm_calls: warm_planner.calls.load(Ordering::SeqCst),
        warm_steps,
        warm_summary,
    }
}

fn run_recovery_scenario() -> ScenarioResult {
    let effect: EffectFn = Arc::new(|state, step| {
        let mut next = state.clone();
        if step.target == "Search" {
            return (
                state.clone(),
                StepOutput::failed("No clickable control matched 'Search'"),
            );
        }
        if step.target == "620,48" {
            next.visible_controls = vec!["Settings panel".into()];
            next.window_title = "Settings".into();
        }
        (
            next,
            StepOutput::ok(format!("{:?} {}", step.kind, step.target)),
        )
    });
    let mut initial = arena_state("cups");
    initial.visible_controls = vec!["SkyDive-Arena".into(), "Settings".into()];
    let scenario = Scenario {
        id: "R1_click_failure_recovery",
        name: "Click miss -> re-observe -> replan recovery",
        category: "Recovery",
        capability: "recovery",
        profile: ARENA_CANVAS,
        initial,
        goal: "open settings",
        max_steps: 12,
        plan_ms: 0,
        script: vec![
            steps(vec![click("Search")]),
            steps(vec![click("620,48")]),
            done("Settings opened"),
        ],
        effect,
    };
    run_scenario(&scenario)
}

#[derive(Clone)]
struct ThroughputResult {
    lines: usize,
    log_ms: f64,
    ns_per_line: f64,
    compose_calls: usize,
    compose_us_per_dispatch: f64,
    skydive_skill_lookup_us: f64,
}

fn run_throughput() -> ThroughputResult {
    let path = std::env::temp_dir().join(format!("cue-bench-log-{}.log", std::process::id()));
    let logger = RotatingLogger::new(path.clone(), 64 * 1024 * 1024);
    let lines = 20_000usize;
    let started = Instant::now();
    for i in 0..lines {
        logger.write_entry(
            "INFO",
            "orchestrator",
            &format!(
                "step run_id=00000000-0000-4000-8000-000000000000 turn=1 idx=1/1 kind=Click target=\"420,310\" action_ms=10 settle_ms=150 app=\"Safari\" controls=12 seq={i}"
            ),
        );
    }
    let log_ms = started.elapsed().as_secs_f64() * 1000.0;
    let _ = std::fs::remove_file(&path);
    if let Some(parent) = path.parent() {
        let _ = std::fs::remove_file(parent.join(format!(
            "{}.1",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("log")
        )));
    }

    let model = WorldModel::new();
    let state = arena_state("cups");
    let settings = AppSettings::default();
    let compose_calls = 200_000usize;
    let started = Instant::now();
    let mut ready = 0usize;
    for _ in 0..compose_calls {
        if let ComposerOutcome::Ready { .. } =
            SkillComposer::compose(&model, "Open Calculator", &state, &settings)
        {
            ready += 1;
        }
    }
    let compose_secs = started.elapsed().as_secs_f64();
    assert_eq!(ready, compose_calls);

    // Hot path for a learned skill catalog: compose with a non-matching goal still scans
    // registered skills before built-ins.
    let mut learned = WorldModel::new();
    for i in 0..32 {
        learned.register_skill(Skill {
            id: format!("learned.skill-{i}"),
            name: format!("Learned {i}"),
            intent_patterns: vec![format!("play task number {i}")],
            precondition: StatePredicate {
                app_contains: Some("Safari".into()),
                ..Default::default()
            },
            steps: vec![click("Search")],
            confidence: 0.92,
            verified_runs: 1,
            failed_runs: 0,
        });
    }
    let started = Instant::now();
    let lookups = 50_000usize;
    for _ in 0..lookups {
        let _ = SkillComposer::compose(&learned, "play task number 99", &state, &settings);
    }
    let skydive_skill_lookup_us = started.elapsed().as_secs_f64() * 1e6 / lookups as f64;

    ThroughputResult {
        lines,
        log_ms,
        ns_per_line: log_ms * 1e6 / lines as f64,
        compose_calls,
        compose_us_per_dispatch: compose_secs * 1e6 / compose_calls as f64,
        skydive_skill_lookup_us,
    }
}

fn main() {
    let json_path = std::env::args()
        .skip_while(|a| a != "--json")
        .nth(1)
        .filter(|a| !a.starts_with("--"));

    let mut results = Vec::new();
    for scenario in arena_scenarios() {
        results.push(run_scenario(&scenario));
    }
    let warm = run_warm_swm();
    let recovery = run_recovery_scenario();
    let throughput = run_throughput();

    println!("\n=== Skydive-Arena task-shaped loop models (offline, deterministic) ===");
    println!(
        "{:<13} {:<46} {:>9} {:>6} {:>5} {:>5} {:>5} {:>5}  Status",
        "ID", "Scenario", "Wall ms", "Plans", "Steps", "Full", "Light", "Proj.*"
    );
    for r in &results {
        let projected = r.wall_ms + r.planner_calls as f64 * 1100.0;
        println!(
            "{:<13} {:<46} {:>9.1} {:>6} {:>5} {:>5} {:>5} {:>5.0}  {}",
            r.id,
            r.name,
            r.wall_ms,
            r.planner_calls,
            r.steps,
            r.full_observes,
            r.light_observes,
            projected,
            r.status
        );
    }
    println!("  * Proj. ms = measured wall + planner_calls x 1100 ms (typical remote LLM turn).");

    println!("\n=== Warm SWM-Lite replay ===");
    println!(
        "  {}: cold {} ({:.1} ms, {} planner call(s)) -> warm {} ({:.1} ms, swm={}, planner calls={}, steps={})",
        warm.scenario,
        warm.cold_status,
        warm.cold_ms,
        warm.cold_calls,
        warm.warm_status,
        warm.warm_ms,
        warm.warm_used_swm,
        warm.warm_calls,
        warm.warm_steps
    );

    println!("\n=== Recovery & stall ===");
    println!(
        "  {}: status={} wall={:.1} ms planner_calls={} steps={} summary={:?}",
        recovery.id,
        recovery.status,
        recovery.wall_ms,
        recovery.planner_calls,
        recovery.steps,
        recovery.summary
    );
    if let Some(c1) = results.iter().find(|r| r.id == "C1_stop") {
        println!(
            "  C1_stop (stall loop): status={} steps={} planner_calls={} wall={:.1} ms",
            c1.status, c1.steps, c1.planner_calls, c1.wall_ms
        );
    }

    println!("\n=== Throughput ===");
    println!(
        "  diagnostics: {} lines in {:.1} ms ({:.1} ns/line)",
        throughput.lines, throughput.log_ms, throughput.ns_per_line
    );
    println!(
        "  SWM compose(`Open Calculator`): {} dispatches, {:.2} us/dispatch",
        throughput.compose_calls, throughput.compose_us_per_dispatch
    );
    println!(
        "  SWM compose with 32 learned skills (non-matching goal): {:.2} us/dispatch",
        throughput.skydive_skill_lookup_us
    );

    let avg_wall: f64 =
        results.iter().map(|r| r.wall_ms).sum::<f64>() / results.len().max(1) as f64;
    let total_steps: usize = results.iter().map(|r| r.steps).sum();
    let total_full: usize = results.iter().map(|r| r.full_observes).sum();
    let total_light: usize = results.iter().map(|r| r.light_observes).sum();
    println!(
        "\nTotals: {} scenarios, avg wall {:.1} ms, {} steps, {} full observes, {} light observes",
        results.len(),
        avg_wall,
        total_steps,
        total_full,
        total_light
    );

    let json = serde_json::json!({
        "suite": "skydive_bench",
        "scenarios": results.iter().map(|r| serde_json::json!({
            "id": r.id, "name": r.name, "category": r.category, "capability": r.capability,
            "status": r.status, "wall_ms": r.wall_ms, "planner_calls": r.planner_calls,
            "steps": r.steps, "full_observes": r.full_observes, "light_observes": r.light_observes,
            "summary": r.summary,
        })).collect::<Vec<_>>(),
        "avg_wall_ms": avg_wall,
        "total_steps": total_steps,
        "total_full_observes": total_full,
        "total_light_observes": total_light,
        "warm_swm": {
            "scenario": warm.scenario, "cold_status": warm.cold_status, "cold_ms": warm.cold_ms,
            "cold_planner_calls": warm.cold_calls, "warm_status": warm.warm_status,
            "warm_ms": warm.warm_ms, "warm_used_swm": warm.warm_used_swm,
            "warm_planner_calls": warm.warm_calls, "warm_steps": warm.warm_steps,
            "warm_summary": warm.warm_summary,
        },
        "recovery": {
            "id": recovery.id, "status": recovery.status, "wall_ms": recovery.wall_ms,
            "planner_calls": recovery.planner_calls, "steps": recovery.steps,
            "summary": recovery.summary,
        },
        "throughput": {
            "log_lines": throughput.lines, "log_ms": throughput.log_ms,
            "log_ns_per_line": throughput.ns_per_line,
            "compose_calls": throughput.compose_calls,
            "compose_us_per_dispatch": throughput.compose_us_per_dispatch,
            "skydive_skill_lookup_us": throughput.skydive_skill_lookup_us,
        },
    });
    if let Some(path) = json_path {
        let mut bytes = serde_json::to_vec_pretty(&json).unwrap();
        bytes.push(b'\n');
        std::fs::write(&path, bytes).expect("write json report");
        println!("JSON report written to {path}");
    }
}
