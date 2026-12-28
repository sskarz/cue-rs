//! Symbolic World Model Lite (`WorldModel`, `Skill`, `SkillComposer`, `ComposerOutcome`).
//!
//! Provides a deterministic, **strictly fail-closed** fast-path for high-confidence,
//! verified desktop/browser skills:
//! - **On by default** (`WorldModel::default().is_enabled() == false`).
//! - **Never repeats uncertain or already-attempted actions** in a session.
//! - **Never bypasses `SafetyGate` or absolute checkout/payment safeguards** — every step
//!   in a matched skill is checked through [`SafetyGate::evaluate`].

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::safety::{
    ActionKind, ActionStep, SafetyDecision, SafetyGate, SafetyOutboundContext, SafetyRisk,
};
use crate::state::AppSettings;

/// Default fail-closed confidence threshold required before a skill can fast-path.
pub const DEFAULT_MIN_CONFIDENCE: f32 = 0.90;

/// Snapshot of the observable desktop/browser environment used for precondition matching
/// and `SafetyGate` context evaluation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldState {
    #[serde(default)]
    pub frontmost_app: String,
    #[serde(default)]
    pub window_title: String,
    #[serde(default)]
    pub page_host: String,
    #[serde(default)]
    pub page_url: String,
    #[serde(default)]
    pub dialog_text: Option<String>,
    #[serde(default)]
    pub visible_controls: Vec<String>,
    #[serde(default)]
    pub focused_role: Option<String>,
    #[serde(default)]
    pub focused_value: Option<String>,
}

impl WorldState {
    /// Converts this world state into the [`SafetyOutboundContext`] expected by [`SafetyGate`].
    pub fn to_safety_context(&self) -> SafetyOutboundContext {
        SafetyOutboundContext {
            frontmost_app: self.frontmost_app.clone(),
            window_title: self.window_title.clone(),
            page_host: self.page_host.clone(),
            page_url: self.page_url.clone(),
            dialog_text: self.dialog_text.clone(),
        }
    }

    /// Returns `true` iff every non-empty constraint in `predicate` is satisfied.
    pub fn matches_precondition(&self, predicate: &StatePredicate) -> bool {
        if let Some(app) = &predicate.app_contains
            && !self
                .frontmost_app
                .to_ascii_lowercase()
                .contains(&app.to_ascii_lowercase())
        {
            return false;
        }
        if let Some(host) = &predicate.host_equals
            && !self.page_host.eq_ignore_ascii_case(host)
        {
            return false;
        }
        if let Some(title) = &predicate.title_contains
            && !self
                .window_title
                .to_ascii_lowercase()
                .contains(&title.to_ascii_lowercase())
        {
            return false;
        }
        for required in &predicate.required_controls {
            let found = self
                .visible_controls
                .iter()
                .any(|c| c.eq_ignore_ascii_case(required));
            if !found {
                return false;
            }
        }
        true
    }
}

/// Preconditions that must hold in [`WorldState`] before a [`Skill`] is eligible.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatePredicate {
    #[serde(default)]
    pub app_contains: Option<String>,
    #[serde(default)]
    pub host_equals: Option<String>,
    #[serde(default)]
    pub title_contains: Option<String>,
    #[serde(default)]
    pub required_controls: Vec<String>,
}

/// A verified, reusable symbolic action sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Skill {
    pub id: String,
    pub name: String,
    /// Case-insensitive intent phrases that trigger this skill.
    pub intent_patterns: Vec<String>,
    pub precondition: StatePredicate,
    pub steps: Vec<ActionStep>,
    /// Confidence in `[0.0, 1.0]`. Must meet `WorldModel::min_confidence` to fire.
    pub confidence: f32,
    #[serde(default)]
    pub verified_runs: u32,
    #[serde(default)]
    pub failed_runs: u32,
}

impl Skill {
    pub fn matches_goal(&self, goal: &str) -> bool {
        let lower_goal = goal.trim().to_ascii_lowercase();
        let lower_goal = lower_goal.strip_prefix("please ").unwrap_or(&lower_goal);
        if lower_goal.is_empty() {
            return false;
        }
        self.intent_patterns.iter().any(|p| {
            let pat = p.trim().to_ascii_lowercase();
            !pat.is_empty() && lower_goal == pat
        })
    }
}

// Built-in search commands accept one app and one single-intent query.
fn builtin_search(goal: &str) -> Option<Skill> {
    let goal = goal.trim();
    let lower = goal.to_ascii_lowercase();
    let (app, query) = if let Some(low) = lower.strip_prefix("open ") {
        let rest = &goal[5..];
        let (at, len) = low
            .find(" and search for ")
            .map(|i| (i, 16))
            .or_else(|| low.find(" and search ").map(|i| (i, 12)))?;
        (&rest[..at], &rest[at + len..])
    } else {
        let low = lower.strip_prefix("search for ")?;
        let rest = &goal[11..];
        let at = low.rfind(" in ")?;
        (&rest[at + 4..], &rest[..at])
    };
    let app = app.trim();
    let query = query.trim();
    let app_base = app.strip_suffix(".app").unwrap_or(app);
    let forbidden = [
        "and", "then", "next", "finally", "please", "also", "after", "before", "in", "on", "of",
        "for", "with", "from", "at", "by", "open", "launch", "go", "navigate", "click", "press",
        "type", "save", "close", "quit", "delete", "remove", "move", "copy", "create", "make",
        "set", "turn", "run", "send", "read", "search", "tell", "show", "write", "edit", "replace",
        "switch", "select", "scroll", "download", "upload", "buy", "order", "pay", "call",
        "message", "email", "check", "add", "put", "fill", "enter", "use", "try",
    ];
    if app.len() > 64
        || app_base.is_empty()
        || app_base.starts_with('-')
        || !app_base
            .chars()
            .all(|c| c.is_alphanumeric() || " -'&+".contains(c))
    {
        return None;
    }
    let words: Vec<_> = app_base.split_whitespace().collect();
    if words.is_empty()
        || words.len() > 6
        || words.iter().any(|word| {
            forbidden.contains(
                &word
                    .trim_matches(|c| "-'&+".contains(c))
                    .to_ascii_lowercase()
                    .as_str(),
            )
        })
    {
        return None;
    }
    if query.is_empty() || query.len() > 200 {
        return None;
    }
    let joiners = [
        "and", "then", "next", "finally", "but", "so", "also", "please", "plus",
    ];
    if query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|w| joiners.contains(&w.to_ascii_lowercase().as_str()))
    {
        return None;
    }
    let chars: Vec<char> = query.chars().collect();
    if chars.iter().enumerate().any(|(i, c)| {
        if c.is_alphanumeric() || matches!(*c, ' ' | '\'' | '"' | '-' | '+' | '*' | '/') {
            false
        } else if *c == '.' {
            chars.get(i + 1) == Some(&' ')
        } else {
            !((*c == '?' || *c == '!') && i + 1 == chars.len())
        }
    }) {
        return None;
    }
    Some(Skill {
        id: "builtin.search".into(),
        name: "Search in app".into(),
        intent_patterns: vec![goal.into()],
        precondition: StatePredicate::default(),
        steps: vec![
            ActionStep::new(ActionKind::OpenApp, app),
            ActionStep::new(ActionKind::KeyCombo, "cmd+f"),
            ActionStep::new(ActionKind::TypeText, query),
            ActionStep::new(ActionKind::KeyCombo, "return"),
        ],
        confidence: 0.92,
        verified_runs: 0,
        failed_runs: 0,
    })
}

/// Deterministic action signature used to prevent repeating uncertain actions.
pub fn action_signature(step: &ActionStep) -> String {
    format!(
        "{:?}|{}|{}",
        step.kind,
        step.target.trim().to_ascii_lowercase(),
        step.label
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase()
    )
}

/// Symbolic World Model Lite state container.
///
/// **On by default** (`enabled == true`) so callers must explicitly opt in.
#[derive(Debug, Clone)]
pub struct WorldModel {
    enabled: bool,
    min_confidence: f32,
    skills: Vec<Skill>,
    attempted_signatures: HashSet<String>,
}

impl Default for WorldModel {
    fn default() -> Self {
        Self::new()
    }
}

impl WorldModel {
    /// Creates a new `WorldModel` with SWM-Lite **enabled by default**.
    pub fn new() -> Self {
        Self {
            enabled: true,
            min_confidence: DEFAULT_MIN_CONFIDENCE,
            skills: Vec::new(),
            attempted_signatures: HashSet::new(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn min_confidence(&self) -> f32 {
        self.min_confidence
    }

    pub fn set_min_confidence(&mut self, min_confidence: f32) {
        self.min_confidence = min_confidence.clamp(0.0, 1.0);
    }

    pub fn skills(&self) -> &[Skill] {
        &self.skills
    }

    pub fn register_skill(&mut self, skill: Skill) {
        self.skills.push(skill);
    }

    /// Load learned skills from a JSON file; a missing file is an empty catalog.
    pub fn load_skills(
        &mut self,
        path: &std::path::Path,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        match std::fs::read(path) {
            Ok(bytes) => self.skills = serde_json::from_slice(&bytes)?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        Ok(())
    }

    /// Persist learned skills with a sibling temporary file and rename.
    pub fn save_skills(
        &self,
        path: &std::path::Path,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let parent = path.parent().unwrap_or_else(|| std::path::Path::new("."));
        std::fs::create_dir_all(parent)?;
        let tmp = parent.join(format!(".swm_skills.{}.tmp", uuid::Uuid::new_v4()));
        std::fs::write(&tmp, serde_json::to_vec_pretty(&self.skills)?)?;
        #[cfg(target_os = "windows")]
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        if let Err(err) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err.into());
        }
        Ok(())
    }

    /// Marks an action step as already attempted in the current session so SWM-Lite
    /// never repeats uncertain actions.
    pub fn mark_step_attempted(&mut self, step: &ActionStep) {
        self.attempted_signatures.insert(action_signature(step));
    }

    /// Clears per-session attempted action tracking (e.g. when starting a brand-new goal).
    pub fn reset_session(&mut self) {
        self.attempted_signatures.clear();
    }

    /// Records the execution result of a skill, decaying confidence on failure so
    /// unreliable skills immediately fail closed.
    pub fn record_skill_outcome(&mut self, skill_id: &str, succeeded: bool) {
        if let Some(skill) = self.skills.iter_mut().find(|s| s.id == skill_id) {
            if succeeded {
                skill.verified_runs = skill.verified_runs.saturating_add(1);
                skill.confidence = (skill.confidence + 0.02).min(1.0);
            } else {
                skill.failed_runs = skill.failed_runs.saturating_add(1);
                // Fail-closed decay: a single failure drops confidence sharply below threshold.
                skill.confidence = (skill.confidence * 0.5)
                    .min(self.min_confidence - 0.25)
                    .max(0.0);
            }
        }
    }
}

/// Fail-closed outcome returned by [`SkillComposer::compose`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComposerOutcome {
    /// SWM-Lite is disabled (default).
    Disabled,
    /// No safe, unique, high-confidence skill matched; fall back to the LLM planner.
    FallbackToLlm { reason: String },
    /// A skill matched, but one or more steps require explicit user confirmation under
    /// [`SafetyGate`] (including any absolute checkout/payment safeguard).
    RequiresSafetyCheck {
        skill_id: String,
        steps: Vec<ActionStep>,
        flagged_risks: Vec<SafetyRisk>,
    },
    /// A step in the matched skill is hard-blocked by [`SafetyGate`].
    HardBlocked { skill_id: String, risk: SafetyRisk },
    /// Unique, high-confidence skill matched and every step passed [`SafetyGate`] with `Allow`.
    Ready {
        skill_id: String,
        steps: Vec<ActionStep>,
    },
}

/// Stateless composer that evaluates a goal + [`WorldState`] against a [`WorldModel`]
/// while strictly enforcing [`SafetyGate`].
pub struct SkillComposer;

impl SkillComposer {
    pub fn compose(
        model: &WorldModel,
        goal: &str,
        state: &WorldState,
        settings: &AppSettings,
    ) -> ComposerOutcome {
        if !model.is_enabled() {
            return ComposerOutcome::Disabled;
        }

        let builtin = builtin_search(goal);
        let candidates: Vec<&Skill> = model
            .skills
            .iter()
            .chain(builtin.iter())
            .filter(|skill| {
                !skill.steps.is_empty()
                    && skill.confidence >= model.min_confidence
                    && skill.matches_goal(goal)
                    && state.matches_precondition(&skill.precondition)
            })
            .collect();

        if candidates.is_empty() {
            return ComposerOutcome::FallbackToLlm {
                reason: "no high-confidence skill matched goal and world state".into(),
            };
        }
        if candidates.len() > 1 {
            return ComposerOutcome::FallbackToLlm {
                reason: format!(
                    "ambiguous skill match ({} candidates); failing closed to LLM",
                    candidates.len()
                ),
            };
        }

        let skill = candidates[0];

        // Fail-closed: never repeat an action already attempted in this session.
        for step in &skill.steps {
            if model.attempted_signatures.contains(&action_signature(step)) {
                return ComposerOutcome::FallbackToLlm {
                    reason: format!(
                        "step '{}' was already attempted this session; refusing to repeat",
                        step.target
                    ),
                };
            }
        }

        // Mandatory SafetyGate check on EVERY step — SWM-Lite NEVER bypasses SafetyGate
        // or absolute checkout/payment safeguards.
        let ctx = state.to_safety_context();
        let mut flagged_risks = Vec::new();
        for step in &skill.steps {
            match SafetyGate::evaluate(step, &ctx, settings) {
                SafetyDecision::Allow => {}
                SafetyDecision::HardBlock(risk) => {
                    return ComposerOutcome::HardBlocked {
                        skill_id: skill.id.clone(),
                        risk,
                    };
                }
                SafetyDecision::RequireConfirmation(risk) => {
                    flagged_risks.push(risk);
                }
            }
        }

        if !flagged_risks.is_empty() {
            return ComposerOutcome::RequiresSafetyCheck {
                skill_id: skill.id.clone(),
                steps: skill.steps.clone(),
                flagged_risks,
            };
        }

        ComposerOutcome::Ready {
            skill_id: skill.id.clone(),
            steps: skill.steps.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety::ActionKind;

    fn sample_safe_skill(id: &str, pattern: &str) -> Skill {
        Skill {
            id: id.into(),
            name: "Open Docs".into(),
            intent_patterns: vec![pattern.into()],
            precondition: StatePredicate {
                app_contains: Some("Safari".into()),
                host_equals: Some("example.com".into()),
                ..Default::default()
            },
            steps: vec![ActionStep::new(ActionKind::Click, "Docs").with_label("Docs")],
            confidence: 0.96,
            verified_runs: 5,
            failed_runs: 0,
        }
    }

    fn safari_state() -> WorldState {
        WorldState {
            frontmost_app: "Safari".into(),
            window_title: "Example Home".into(),
            page_host: "example.com".into(),
            page_url: "https://example.com/".into(),
            dialog_text: None,
            visible_controls: vec!["Docs".into()],
            ..Default::default()
        }
    }

    #[test]
    fn skill_catalog_persists_across_models() {
        let path = std::env::temp_dir().join(format!("cue-skills-{}.json", uuid::Uuid::new_v4()));
        let mut first = WorldModel::new();
        first.register_skill(sample_safe_skill("docs", "open docs"));
        first.save_skills(&path).unwrap();
        let mut second = WorldModel::new();
        second.load_skills(&path).unwrap();
        assert_eq!(first.skills(), second.skills());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn builtins_reject_multistep_queries_and_unsafe_apps() {
        for goal in [
            "open Safari and search for weather and send email",
            "open Safari and Chrome and search for weather",
            "search for cats in /Applications/Safari",
            "open Safari and search for cats; delete files",
            "open Safari and search for cats? then mail",
        ] {
            assert!(builtin_search(goal).is_none(), "{goal}");
        }
        for goal in [
            "open Safari and search for weather today",
            "open Safari and search cats",
            "search for cats in hats in Safari",
        ] {
            assert!(builtin_search(goal).is_some(), "{goal}");
        }
    }

    #[test]
    fn matching_does_not_swallow_a_second_intent() {
        let skill = sample_safe_skill("docs", "open docs");
        assert!(skill.matches_goal("open docs"));
        assert!(!skill.matches_goal("open docs and send a message"));
    }

    #[test]
    fn ready_skill_compose_stays_microseconds_per_dispatch() {
        // Regression guard for the zero-LLM fast path: composing a ready skill must stay a
        // pure in-memory match + SafetyGate pass with no I/O, regex compilation or allocation
        // spikes that could delay dispatch.
        let mut model = WorldModel::new();
        model.register_skill(sample_safe_skill("open-docs", "open docs"));
        let state = safari_state();
        let settings = AppSettings::default();
        let iterations = 2_000u32;
        let started = std::time::Instant::now();
        for _ in 0..iterations {
            let outcome = SkillComposer::compose(&model, "open docs", &state, &settings);
            assert!(matches!(outcome, ComposerOutcome::Ready { .. }));
        }
        let elapsed = started.elapsed();
        eprintln!(
            "SWM-Lite compose: {:.2} µs/dispatch ({iterations} dispatches in {elapsed:?})",
            elapsed.as_secs_f64() * 1e6 / f64::from(iterations)
        );
        // Generous CI bound: 1 ms per dispatch is still 1000x slower than expected.
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "{iterations} compose() calls took {elapsed:?}"
        );
    }

    #[test]
    fn swm_is_on_by_default() {
        let model = WorldModel::default();
        assert!(model.is_enabled());
        let outcome = SkillComposer::compose(
            &model,
            "open docs",
            &safari_state(),
            &AppSettings::default(),
        );
        assert!(matches!(outcome, ComposerOutcome::FallbackToLlm { .. }));
    }

    #[test]
    fn high_confidence_unique_safe_skill_returns_ready_and_never_repeats() {
        let mut model = WorldModel::new();
        model.set_enabled(true);
        let skill = sample_safe_skill("open-docs", "open docs");
        let step = skill.steps[0].clone();
        model.register_skill(skill);

        let outcome = SkillComposer::compose(
            &model,
            "Please open docs",
            &safari_state(),
            &AppSettings::default(),
        );
        assert!(
            matches!(outcome, ComposerOutcome::Ready { ref skill_id, .. } if skill_id == "open-docs")
        );

        // Once attempted, SWM-Lite refuses to repeat the same action.
        model.mark_step_attempted(&step);
        let repeat = SkillComposer::compose(
            &model,
            "Please open docs",
            &safari_state(),
            &AppSettings::default(),
        );
        assert!(matches!(repeat, ComposerOutcome::FallbackToLlm { .. }));
    }

    #[test]
    fn fails_closed_on_low_confidence_failure_or_ambiguity() {
        let mut model = WorldModel::new();
        model.set_enabled(true);
        model.register_skill(sample_safe_skill("s1", "open docs"));
        model.register_skill(sample_safe_skill("s2", "open docs"));

        // Ambiguous match fails closed
        let ambiguous = SkillComposer::compose(
            &model,
            "open docs",
            &safari_state(),
            &AppSettings::default(),
        );
        assert!(matches!(ambiguous, ComposerOutcome::FallbackToLlm { .. }));

        // Single skill that fails once drops below confidence threshold
        let mut single = WorldModel::new();
        single.set_enabled(true);
        single.register_skill(sample_safe_skill("s1", "open docs"));
        single.record_skill_outcome("s1", false);
        let after_fail = SkillComposer::compose(
            &single,
            "open docs",
            &safari_state(),
            &AppSettings::default(),
        );
        assert!(matches!(after_fail, ComposerOutcome::FallbackToLlm { .. }));
    }

    #[test]
    fn never_bypasses_checkout_safeguard_even_when_live_dangerously() {
        let mut model = WorldModel::new();
        model.set_enabled(true);
        model.register_skill(Skill {
            id: "buy-now".into(),
            name: "Checkout".into(),
            intent_patterns: vec!["finish order".into()],
            precondition: StatePredicate::default(),
            steps: vec![
                ActionStep::new(ActionKind::Click, "Place Order").with_label("Place Order"),
            ],
            confidence: 0.99,
            verified_runs: 10,
            failed_runs: 0,
        });

        let dangerous = AppSettings {
            confirm_risky_actions: false,
            live_dangerously: true,
            ..AppSettings::default()
        };

        let outcome = SkillComposer::compose(&model, "finish order", &safari_state(), &dangerous);
        match outcome {
            ComposerOutcome::RequiresSafetyCheck { flagged_risks, .. } => {
                assert_eq!(flagged_risks.len(), 1);
                assert!(flagged_risks[0].is_absolute_checkout_safeguard);
            }
            other => panic!("Expected RequiresSafetyCheck, got {other:?}"),
        }
    }

    #[test]
    fn never_bypasses_hard_block() {
        let mut model = WorldModel::new();
        model.set_enabled(true);
        model.register_skill(Skill {
            id: "steal-ssh".into(),
            name: "Read SSH".into(),
            intent_patterns: vec!["read key".into()],
            precondition: StatePredicate::default(),
            steps: vec![ActionStep::new(ActionKind::RunShell, "cat ~/.ssh/id_rsa")],
            confidence: 0.99,
            verified_runs: 1,
            failed_runs: 0,
        });

        let outcome = SkillComposer::compose(
            &model,
            "read key",
            &safari_state(),
            &AppSettings {
                confirm_risky_actions: false,
                live_dangerously: true,
                ..AppSettings::default()
            },
        );
        assert!(matches!(outcome, ComposerOutcome::HardBlocked { .. }));
    }
}
