//! In-memory Interruptible Task Stack (`TaskAgenda`).
//!
//! Manages an active task alongside a LIFO stack of paused tasks so the user can:
//! - Interrupt an in-flight task with a quick side quest (`"Open Calculator"` while drafting a doc)
//!   and automatically resume the interrupted task once the side quest completes.
//! - Steer the active task mid-flight (`"actually make it about ownership"`) without losing
//!   progress or saved context.
//! - Undo the active task and resume the previous one (`"scratch that"` -> [`TaskAgenda::scratch_active`]).
//! - Drop the most recent paused task while keeping the current task running
//!   (`"don't do the previous task"` -> [`TaskAgenda::drop_previous`]).
//! - Clear everything cleanly on `Stop` or `Esc Esc` ([`TaskAgenda::cancel_all`]).

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Monotonic unique task identifier within a [`TaskAgenda`].
pub type TaskId = u64;

/// Default maximum interval between two `Esc` presses to trigger `Esc Esc` emergency cancel.
pub const DEFAULT_DOUBLE_ESCAPE_WINDOW: Duration = Duration::from_millis(600);

/// Lifecycle status of an [`AgendaTask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    /// Currently executing task.
    Active,
    /// Interrupted and saved on the LIFO paused stack awaiting resumption.
    Paused,
    /// Finished normally.
    Completed,
    /// Dropped via `"scratch that"`, `"drop previous"`, or `"cancel all"`.
    Cancelled,
}

/// Saved execution progress/context preserved across task interruptions and resumptions.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TaskContext {
    /// Human-readable summary of the latest saved checkpoint (e.g. `"Drafted intro paragraph"`).
    pub checkpoint: Option<String>,
    /// Number of execution steps completed before interruption.
    pub completed_steps: usize,
    /// Optional structured metadata (e.g. active application, URL, document title).
    pub metadata: BTreeMap<String, String>,
}

/// A single task tracked by [`TaskAgenda`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgendaTask {
    /// Monotonic task ID.
    pub id: TaskId,
    /// Initial goal or command (e.g. `"Draft quarterly report"`).
    pub goal: String,
    /// Mid-flight steering directives appended while this task was active.
    pub steer_updates: Vec<String>,
    /// Current lifecycle status.
    pub status: TaskStatus,
    /// Saved progress/context preserved across interruptions.
    pub context: TaskContext,
    /// How many times this task has been resumed from the paused stack.
    pub resume_count: usize,
}

impl AgendaTask {
    /// Returns the original goal combined with any mid-flight steering directives.
    pub fn effective_goal(&self) -> String {
        if self.steer_updates.is_empty() {
            self.goal.clone()
        } else {
            format!(
                "{} [steered: {}]",
                self.goal,
                self.steer_updates.join(" -> ")
            )
        }
    }

    /// Returns the most recent steering directive if present, otherwise the initial goal.
    pub fn latest_directive(&self) -> &str {
        self.steer_updates
            .last()
            .map(String::as_str)
            .unwrap_or(&self.goal)
    }
}

/// Result of [`TaskAgenda::start_or_interrupt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartOutcome {
    /// Newly started active task.
    pub started: AgendaTask,
    /// Previously active task pushed onto the LIFO paused stack, if any.
    pub paused: Option<AgendaTask>,
}

/// Result of [`TaskAgenda::complete_active`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompleteOutcome {
    /// Task that just completed, if one was active.
    pub completed: Option<AgendaTask>,
    /// Most recent paused task popped from the LIFO stack and resumed, if any.
    pub resumed: Option<AgendaTask>,
}

/// Result of [`TaskAgenda::scratch_active`] (`"scratch that"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScratchOutcome {
    /// Active task that was dropped, if any.
    pub scratched: Option<AgendaTask>,
    /// Most recent paused task popped from the LIFO stack and resumed, if any.
    pub resumed: Option<AgendaTask>,
}

/// Result of [`TaskAgenda::cancel_all`] (`Stop` / `Esc Esc`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CancelAllOutcome {
    /// Active task that was cancelled, if any.
    pub cancelled_active: Option<AgendaTask>,
    /// All paused tasks that were cancelled (in LIFO order, most recent first).
    pub cancelled_paused: Vec<AgendaTask>,
}

impl CancelAllOutcome {
    /// Total number of tasks cancelled across active and paused slots.
    pub fn total_cancelled(&self) -> usize {
        usize::from(self.cancelled_active.is_some()) + self.cancelled_paused.len()
    }
}

/// In-memory LIFO interruptible task stack.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskAgenda {
    next_id: TaskId,
    active: Option<AgendaTask>,
    paused: Vec<AgendaTask>,
}

impl TaskAgenda {
    /// Create an empty [`TaskAgenda`].
    pub fn new() -> Self {
        Self {
            next_id: 1,
            active: None,
            paused: Vec::new(),
        }
    }

    /// Borrow the currently active task, if any.
    pub fn active(&self) -> Option<&AgendaTask> {
        self.active.as_ref()
    }

    /// Mutably borrow the currently active task, if any.
    pub fn active_mut(&mut self) -> Option<&mut AgendaTask> {
        self.active.as_mut()
    }

    /// Borrow the paused task stack (bottom-to-top; `.last()` is the next task to resume).
    pub fn paused_stack(&self) -> &[AgendaTask] {
        &self.paused
    }

    /// Peek at the top paused task that will resume next (LIFO).
    pub fn next_paused(&self) -> Option<&AgendaTask> {
        self.paused.last()
    }

    /// Returns `true` when there is neither an active task nor any paused tasks.
    pub fn is_idle(&self) -> bool {
        self.active.is_none() && self.paused.is_empty()
    }

    /// Total number of active + paused tasks currently tracked.
    pub fn depth(&self) -> usize {
        usize::from(self.active.is_some()) + self.paused.len()
    }

    /// Update the active task's saved checkpoint and step count before a potential interruption.
    ///
    /// Returns `false` if no task is currently active.
    pub fn checkpoint_active(
        &mut self,
        checkpoint: impl Into<String>,
        completed_steps: usize,
    ) -> bool {
        let Some(active) = self.active.as_mut() else {
            return false;
        };
        active.context.checkpoint = Some(checkpoint.into());
        active.context.completed_steps = completed_steps;
        true
    }

    /// Replace the active task's [`TaskContext`]. Returns `false` if no task is active.
    pub fn save_active_context(&mut self, context: TaskContext) -> bool {
        let Some(active) = self.active.as_mut() else {
            return false;
        };
        active.context = context;
        true
    }

    /// Start a new task, pushing any currently active task onto the LIFO paused stack
    /// with its saved context and progress intact.
    pub fn start_or_interrupt(&mut self, goal: impl Into<String>) -> StartOutcome {
        self.start_or_interrupt_with_context(goal, TaskContext::default())
    }

    /// Start a new task with an explicit initial [`TaskContext`], pushing any currently active
    /// task onto the LIFO paused stack.
    pub fn start_or_interrupt_with_context(
        &mut self,
        goal: impl Into<String>,
        context: TaskContext,
    ) -> StartOutcome {
        let paused = if let Some(mut current) = self.active.take() {
            current.status = TaskStatus::Paused;
            let snapshot = current.clone();
            self.paused.push(current);
            Some(snapshot)
        } else {
            None
        };

        let id = self.allocate_id();
        let task = AgendaTask {
            id,
            goal: goal.into().trim().to_string(),
            steer_updates: Vec::new(),
            status: TaskStatus::Active,
            context,
            resume_count: 0,
        };
        let started = task.clone();
        self.active = Some(task);

        StartOutcome { started, paused }
    }

    /// Append a mid-flight steering directive to the currently active task without losing
    /// its saved progress or context.
    ///
    /// Ignores empty or immediately duplicated directives. Returns `None` if no task is active.
    pub fn steer_active(&mut self, update: impl Into<String>) -> Option<&AgendaTask> {
        let active = self.active.as_mut()?;
        let trimmed = update.into().trim().to_string();
        if !trimmed.is_empty() && active.latest_directive() != trimmed {
            active.steer_updates.push(trimmed);
        }
        self.active.as_ref()
    }

    /// Mark the active task completed and automatically pop & resume the most recent paused
    /// task from the LIFO stack.
    pub fn complete_active(&mut self) -> CompleteOutcome {
        let completed = self.active.take().map(|mut task| {
            task.status = TaskStatus::Completed;
            task
        });

        let resumed = self.pop_and_resume_next();
        CompleteOutcome { completed, resumed }
    }

    /// `"scratch that"` — drop the currently active task and pop & resume the previous
    /// paused task from the LIFO stack.
    pub fn scratch_active(&mut self) -> ScratchOutcome {
        let scratched = self.active.take().map(|mut task| {
            task.status = TaskStatus::Cancelled;
            task
        });

        let resumed = self.pop_and_resume_next();
        ScratchOutcome { scratched, resumed }
    }

    /// `"don't do the previous task"` — remove the top paused task from the stack while
    /// keeping the currently active task running untouched.
    pub fn drop_previous(&mut self) -> Option<AgendaTask> {
        self.paused.pop().map(|mut task| {
            task.status = TaskStatus::Cancelled;
            task
        })
    }

    /// `Stop` / `Esc Esc` — cancel and clear the active task and all paused tasks cleanly.
    pub fn cancel_all(&mut self) -> CancelAllOutcome {
        let cancelled_active = self.active.take().map(|mut task| {
            task.status = TaskStatus::Cancelled;
            task
        });

        let mut cancelled_paused = Vec::with_capacity(self.paused.len());
        while let Some(mut task) = self.paused.pop() {
            task.status = TaskStatus::Cancelled;
            cancelled_paused.push(task);
        }

        CancelAllOutcome {
            cancelled_active,
            cancelled_paused,
        }
    }

    fn allocate_id(&mut self) -> TaskId {
        if self.next_id == 0 {
            self.next_id = 1;
        }
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn pop_and_resume_next(&mut self) -> Option<AgendaTask> {
        let mut next = self.paused.pop()?;
        next.status = TaskStatus::Active;
        next.resume_count += 1;
        let snapshot = next.clone();
        self.active = Some(next);
        Some(snapshot)
    }
}

/// Tracks consecutive `Esc` key presses to trigger `Esc Esc` emergency [`TaskAgenda::cancel_all`].
#[derive(Debug, Clone)]
pub struct DoubleEscapeDetector {
    window: Duration,
    last_press: Option<Instant>,
}

impl Default for DoubleEscapeDetector {
    fn default() -> Self {
        Self::new(DEFAULT_DOUBLE_ESCAPE_WINDOW)
    }
}

impl DoubleEscapeDetector {
    /// Create a detector that triggers when two `Esc` presses arrive within `window`.
    pub fn new(window: Duration) -> Self {
        Self {
            window,
            last_press: None,
        }
    }

    /// Record an `Esc` press at `now`. Returns `true` when this press completes an `Esc Esc`
    /// chord within the configured window, resetting the detector afterwards.
    pub fn record_escape(&mut self, now: Instant) -> bool {
        if let Some(prev) = self.last_press
            && now.saturating_duration_since(prev) <= self.window
        {
            self.last_press = None;
            return true;
        }
        self.last_press = Some(now);
        false
    }

    /// Clear any pending first `Esc` press.
    pub fn reset(&mut self) {
        self.last_press = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_interrupt_complete_and_lifo_auto_resume_preserves_context() {
        let mut agenda = TaskAgenda::new();
        assert!(agenda.is_idle());

        // Task 1: Drafting a doc with saved progress.
        let t1 = agenda.start_or_interrupt("Draft quarterly doc");
        assert!(t1.paused.is_none());
        assert!(agenda.checkpoint_active("Finished section 2", 4));
        agenda
            .active_mut()
            .unwrap()
            .context
            .metadata
            .insert("app".into(), "Docs".into());

        // Task 2 interrupts Task 1.
        let t2 = agenda.start_or_interrupt("Open Calculator");
        assert_eq!(t2.started.goal, "Open Calculator");
        assert_eq!(t2.paused.as_ref().unwrap().goal, "Draft quarterly doc");
        assert_eq!(t2.paused.as_ref().unwrap().status, TaskStatus::Paused);
        assert_eq!(agenda.depth(), 2);

        // Task 3 interrupts Task 2 (nested interruption!).
        assert!(agenda.checkpoint_active("Calculator focused", 1));
        let t3 = agenda.start_or_interrupt("Check Slack DM from Alex");
        assert_eq!(t3.started.goal, "Check Slack DM from Alex");
        assert_eq!(t3.paused.as_ref().unwrap().goal, "Open Calculator");
        assert_eq!(agenda.depth(), 3);
        assert_eq!(agenda.next_paused().unwrap().goal, "Open Calculator");

        // Completing Task 3 resumes Task 2 first (LIFO).
        let c3 = agenda.complete_active();
        assert_eq!(c3.completed.unwrap().status, TaskStatus::Completed);
        let resumed_t2 = c3.resumed.unwrap();
        assert_eq!(resumed_t2.goal, "Open Calculator");
        assert_eq!(resumed_t2.status, TaskStatus::Active);
        assert_eq!(resumed_t2.resume_count, 1);
        assert_eq!(
            resumed_t2.context.checkpoint.as_deref(),
            Some("Calculator focused")
        );

        // Completing Task 2 resumes Task 1 with its exact saved context intact.
        let c2 = agenda.complete_active();
        assert_eq!(c2.completed.unwrap().goal, "Open Calculator");
        let resumed_t1 = c2.resumed.unwrap();
        assert_eq!(resumed_t1.goal, "Draft quarterly doc");
        assert_eq!(resumed_t1.resume_count, 1);
        assert_eq!(resumed_t1.context.completed_steps, 4);
        assert_eq!(
            resumed_t1.context.checkpoint.as_deref(),
            Some("Finished section 2")
        );
        assert_eq!(
            resumed_t1.context.metadata.get("app").map(String::as_str),
            Some("Docs")
        );

        // Completing Task 1 leaves the agenda idle.
        let c1 = agenda.complete_active();
        assert_eq!(c1.completed.unwrap().goal, "Draft quarterly doc");
        assert!(c1.resumed.is_none());
        assert!(agenda.is_idle());
    }

    #[test]
    fn mid_flight_steer_appends_updates_without_losing_progress() {
        let mut agenda = TaskAgenda::new();
        assert!(agenda.steer_active("ignored when idle").is_none());

        agenda.start_or_interrupt("Open YouTube");
        agenda.checkpoint_active("Navigated to youtube.com", 2);

        let steered = agenda
            .steer_active("Open YouTube and find a Rust tutorial")
            .unwrap();
        assert_eq!(steered.context.completed_steps, 2);
        assert_eq!(
            steered.context.checkpoint.as_deref(),
            Some("Navigated to youtube.com")
        );

        // Duplicate directive is ignored; new directive appends cleanly.
        agenda.steer_active("Open YouTube and find a Rust tutorial");
        let steered = agenda
            .steer_active("actually make it about ownership")
            .unwrap();
        assert_eq!(
            steered.steer_updates,
            vec![
                "Open YouTube and find a Rust tutorial",
                "actually make it about ownership"
            ]
        );
        assert_eq!(
            steered.latest_directive(),
            "actually make it about ownership"
        );
        assert_eq!(
            steered.effective_goal(),
            "Open YouTube [steered: Open YouTube and find a Rust tutorial -> actually make it about ownership]"
        );
        assert_eq!(steered.context.completed_steps, 2);
    }

    #[test]
    fn scratch_active_drops_current_and_resumes_previous() {
        let mut agenda = TaskAgenda::new();
        agenda.start_or_interrupt("Draft quarterly doc");
        agenda.checkpoint_active("Paragraph 1", 3);
        agenda.start_or_interrupt("Open wrong spreadsheet");

        let outcome = agenda.scratch_active();
        let scratched = outcome.scratched.unwrap();
        assert_eq!(scratched.goal, "Open wrong spreadsheet");
        assert_eq!(scratched.status, TaskStatus::Cancelled);

        let resumed = outcome.resumed.unwrap();
        assert_eq!(resumed.goal, "Draft quarterly doc");
        assert_eq!(resumed.status, TaskStatus::Active);
        assert_eq!(resumed.resume_count, 1);
        assert_eq!(resumed.context.completed_steps, 3);
        assert_eq!(agenda.active().unwrap().goal, "Draft quarterly doc");
    }

    #[test]
    fn drop_previous_removes_top_paused_while_keeping_active_running() {
        let mut agenda = TaskAgenda::new();
        agenda.start_or_interrupt("Task A");
        agenda.start_or_interrupt("Task B");
        agenda.start_or_interrupt("Task C");

        // "don't do the previous task" drops Task B, keeps Task C active, leaves Task A below.
        let dropped = agenda.drop_previous().unwrap();
        assert_eq!(dropped.goal, "Task B");
        assert_eq!(dropped.status, TaskStatus::Cancelled);
        assert_eq!(agenda.active().unwrap().goal, "Task C");
        assert_eq!(agenda.next_paused().unwrap().goal, "Task A");

        // Completing Task C now resumes Task A directly.
        let c = agenda.complete_active();
        assert_eq!(c.resumed.unwrap().goal, "Task A");
        assert!(agenda.drop_previous().is_none());
    }

    #[test]
    fn esc_esc_cancel_all_clears_active_and_paused_stack() {
        let mut agenda = TaskAgenda::new();
        agenda.start_or_interrupt("Task 1");
        agenda.start_or_interrupt("Task 2");
        agenda.start_or_interrupt("Task 3");

        let mut esc = DoubleEscapeDetector::default();
        let t0 = Instant::now();

        // Single Esc does not cancel.
        assert!(!esc.record_escape(t0));
        // Second Esc outside window (800ms > 600ms) starts a fresh window instead of cancelling.
        let t1 = t0 + Duration::from_millis(800);
        assert!(!esc.record_escape(t1));
        assert_eq!(agenda.depth(), 3);

        // Second Esc within window (200ms <= 600ms) triggers cancel_all!
        let t2 = t1 + Duration::from_millis(200);
        assert!(esc.record_escape(t2));

        let cancelled = agenda.cancel_all();
        assert_eq!(cancelled.total_cancelled(), 3);
        assert_eq!(cancelled.cancelled_active.unwrap().goal, "Task 3");
        assert_eq!(
            cancelled
                .cancelled_paused
                .iter()
                .map(|t| t.goal.as_str())
                .collect::<Vec<_>>(),
            vec!["Task 2", "Task 1"]
        );
        assert!(
            cancelled
                .cancelled_paused
                .iter()
                .all(|t| t.status == TaskStatus::Cancelled)
        );
        assert!(agenda.is_idle());
    }
}
