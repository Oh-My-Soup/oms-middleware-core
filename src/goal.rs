//! Autonomous Goal Mode controller (`GoalController`), progress evaluator with no-progress
//! circuit breaker, [`GoalTool`], hard token/wall-clock/USD budgets, and `/guided-goal`
//! checkpoint sessions (`AgentMode::Goal`, `[P1-07]`).

mod budget;
mod guided;
mod progress;
mod tool;

use std::{
    fmt,
    sync::{Arc, RwLock},
};

use oms_contracts::{
    BlobRef, BranchId, CanonicalMessage, ContentDigest, ExecutionContextScope, ModuleIdentity,
    PromptContribution, PromptRegion, SessionId, TrustClass, TurnId,
};
use serde::{Deserialize, Serialize};

use self::progress::{
    check_budget_breach, render_active_goal_prompt, render_budget_limit_prompt,
    render_continuation_prompt,
};
pub use self::{
    budget::{
        DEFAULT_MAX_GOAL_CONTINUATION_TURNS, DEFAULT_NO_PROGRESS_LIMIT, GoalBudgetBreach,
        GoalBudgetConfig, GoalUsageDelta, GoalUsageReport, MAX_GOAL_CONTINUATION_TURNS,
        MAX_GOAL_COST_MICROS_USD, MAX_GOAL_WALL_CLOCK_MS, MICROS_PER_USD, format_usd_micros,
        parse_duration_ms, parse_usd_micros,
    },
    guided::{
        GuidedGoalCheckpoint, GuidedGoalDraft, GuidedGoalPhase, GuidedGoalSession,
        MAX_GUIDED_CHECKPOINTS,
    },
    progress::{
        DigestProgressEvaluator, GoalProgressEvaluator, GoalProgressVerdict,
        compute_turn_activity_digest,
    },
    tool::{GOAL_TOOL_ID, GoalTool, GoalToolDetails, GoalToolInput, GoalToolOperation},
};
use crate::error::MiddlewareError;

/// Maximum UTF-8 byte size of a goal objective (`CS-37`).
pub const MAX_GOAL_OBJECTIVE_BYTES: usize = 16 * 1024;

/// Maximum acceptance criteria attached to one goal (`CS-37`).
pub const MAX_GOAL_CRITERIA: usize = 32;

/// Maximum milestones recorded on a single goal (`CS-37`).
pub const MAX_GOAL_MILESTONES: usize = 128;

/// Maximum blockers recorded on a single goal (`CS-37`).
pub const MAX_GOAL_BLOCKERS: usize = 64;

/// Maximum byte length of a [`GoalId`] (`CS-27`, `CS-37`).
pub const MAX_GOAL_ID_LEN: usize = 64;

/// Typed bounded identifier for a tracked Goal (`CS-27`, `CS-82`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GoalId(String);

impl GoalId {
    /// Validate and construct a bounded [`GoalId`].
    pub fn new(raw: impl Into<String>) -> Result<Self, MiddlewareError> {
        let value = raw.into();
        if value.is_empty() || value.len() > MAX_GOAL_ID_LEN {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "goal id length must be within 1..={MAX_GOAL_ID_LEN}"
            )));
        }
        if !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return Err(MiddlewareError::InvalidConstraint(
                "goal id must contain only ASCII letters, digits, `-`, or `_`".to_owned(),
            ));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for GoalId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Lifecycle status of a tracked autonomous goal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoalStatus {
    Active,
    Paused,
    BudgetLimited,
    Blocked,
    Completed,
    Dropped,
    CircuitBroken,
}

impl GoalStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Paused => "paused",
            Self::BudgetLimited => "budget_limited",
            Self::Blocked => "blocked",
            Self::Completed => "completed",
            Self::Dropped => "dropped",
            Self::CircuitBroken => "circuit_broken",
        }
    }

    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Dropped | Self::CircuitBroken)
    }
}

/// Recorded milestone declared during autonomous goal execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalMilestone {
    pub sequence: u32,
    pub summary: String,
    pub turn_id: TurnId,
    pub recorded_at_unix_ms: u64,
}

/// Recorded blocker halting autonomous continuation until resolved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalBlocker {
    pub reason: String,
    pub requires_user_input: bool,
    pub turn_id: TurnId,
    pub recorded_at_unix_ms: u64,
}

/// Durable snapshot of a tracked goal and its resource accounting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalRecord {
    pub id: GoalId,
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub objective: String,
    #[serde(default)]
    pub acceptance_criteria: Vec<String>,
    pub status: GoalStatus,
    #[serde(default)]
    pub milestones: Vec<GoalMilestone>,
    #[serde(default)]
    pub blockers: Vec<GoalBlocker>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_summary: Option<String>,
    pub tokens_used: u64,
    pub elapsed_ms: u64,
    pub cost_micros_usd: u64,
    pub continuation_turns: u32,
    pub consecutive_no_progress_turns: u32,
    pub created_at_unix_ms: u64,
    pub updated_at_unix_ms: u64,
}

/// Continuation loop decision returned by [`GoalController::evaluate_turn_end`] and
/// [`GoalController::check_before_turn`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum GoalContinuationDecision {
    /// No active goal is running.
    Inactive,
    /// Schedule another autonomous continuation turn with the provided prompt.
    Continue {
        continuation_prompt: String,
        turn_number: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cost_warning: Option<String>,
    },
    /// Goal finished successfully.
    StopCompleted { goal: GoalRecord, summary: String },
    /// Goal halted due to a declared blocker.
    StopBlocked {
        goal: GoalRecord,
        blocker: GoalBlocker,
    },
    /// Goal is paused.
    StopPaused { goal: GoalRecord },
    /// Hard token, wall-clock, USD-cost, or continuation-turn cap cut off execution.
    StopBudgetExceeded {
        goal: GoalRecord,
        breach: GoalBudgetBreach,
        steering_prompt: String,
    },
    /// No-progress circuit breaker tripped after consecutive stalled turns.
    StopNoProgressCircuitBreaker {
        goal: GoalRecord,
        consecutive_stalls: u32,
        reason: String,
    },
}

#[derive(Debug)]
struct GoalInnerState {
    budget: GoalBudgetConfig,
    goal: Option<GoalRecord>,
    next_goal_seq: u64,
    last_wall_accounted_ms: Option<u64>,
    cost_warning_emitted: bool,
    last_activity_digest: Option<ContentDigest>,
    milestones_at_last_turn_end: usize,
}

/// Shared, thread-safe autonomous continuation loop controller for `AgentMode::Goal`.
///
/// Cloning [`GoalController`] shares the same underlying state handle so [`GoalTool`] and the
/// turn coordinator observe updates atomically.
#[derive(Clone)]
pub struct GoalController {
    state: Arc<RwLock<GoalInnerState>>,
    evaluator: Arc<dyn GoalProgressEvaluator>,
}

impl GoalController {
    /// Construct a new [`GoalController`] with validated [`GoalBudgetConfig`].
    pub fn new(budget: GoalBudgetConfig) -> Result<Self, MiddlewareError> {
        budget.validate()?;
        Ok(Self {
            state: Arc::new(RwLock::new(GoalInnerState {
                budget,
                goal: None,
                next_goal_seq: 1,
                last_wall_accounted_ms: None,
                cost_warning_emitted: false,
                last_activity_digest: None,
                milestones_at_last_turn_end: 0,
            })),
            evaluator: Arc::new(DigestProgressEvaluator),
        })
    }

    /// Replace the [`GoalProgressEvaluator`] used by the no-progress circuit breaker.
    pub fn with_progress_evaluator(mut self, evaluator: Arc<dyn GoalProgressEvaluator>) -> Self {
        self.evaluator = evaluator;
        self
    }

    /// Return a copy of the configured [`GoalBudgetConfig`].
    pub fn budget_config(&self) -> GoalBudgetConfig {
        self.state.read().map_or_else(
            |_| GoalBudgetConfig::default(),
            |guard| guard.budget.clone(),
        )
    }

    /// Update [`GoalBudgetConfig`] atomically (validates fail-closed).
    pub fn set_budget_config(&self, budget: GoalBudgetConfig) -> Result<(), MiddlewareError> {
        budget.validate()?;
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        let inner = &mut *guard;
        inner.budget = budget;
        if let Some(goal) = inner.goal.as_mut() {
            let warn_hit = inner
                .budget
                .warn_cost_micros_usd
                .is_some_and(|warn| goal.cost_micros_usd >= warn);
            if !warn_hit {
                inner.cost_warning_emitted = false;
            }
            if goal.status == GoalStatus::BudgetLimited
                && check_budget_breach(goal, &inner.budget).is_none()
            {
                goal.status = GoalStatus::Active;
            }
        }
        Ok(())
    }

    /// Snapshot the current [`GoalRecord`], if any.
    pub fn current_goal(&self) -> Option<GoalRecord> {
        self.state.read().ok().and_then(|guard| guard.goal.clone())
    }

    /// Create and activate a new autonomous goal.
    ///
    /// Fails closed if another non-terminal goal is currently active or paused.
    pub fn create_goal(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        objective: impl Into<String>,
        acceptance_criteria: Vec<String>,
        now_unix_ms: u64,
    ) -> Result<GoalRecord, MiddlewareError> {
        let objective_str = objective.into();
        let trimmed = objective_str.trim();
        if trimmed.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "goal objective must not be empty".to_owned(),
            ));
        }
        if trimmed.len() > MAX_GOAL_OBJECTIVE_BYTES {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "goal objective length {} exceeds max {MAX_GOAL_OBJECTIVE_BYTES} bytes",
                trimmed.len()
            )));
        }
        if acceptance_criteria.len() > MAX_GOAL_CRITERIA {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "goal acceptance_criteria count {} exceeds max {MAX_GOAL_CRITERIA}",
                acceptance_criteria.len()
            )));
        }

        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        if let Some(existing) = &guard.goal {
            if !existing.status.is_terminal() {
                return Err(MiddlewareError::InvalidLifecycleTransition {
                    component: "goal",
                    from: existing.status.as_str().to_owned(),
                    action: "create_goal".to_owned(),
                    reason: "cannot create a new goal while an existing goal is non-terminal"
                        .to_owned(),
                });
            }
        }

        let seq = guard.next_goal_seq;
        guard.next_goal_seq = guard.next_goal_seq.saturating_add(1);
        let id = GoalId::new(format!("goal-{}-{seq}", session_id.as_u64()))?;
        let record = GoalRecord {
            id,
            session_id,
            branch_id,
            objective: trimmed.to_owned(),
            acceptance_criteria,
            status: GoalStatus::Active,
            milestones: Vec::new(),
            blockers: Vec::new(),
            completion_summary: None,
            tokens_used: 0,
            elapsed_ms: 0,
            cost_micros_usd: 0,
            continuation_turns: 0,
            consecutive_no_progress_turns: 0,
            created_at_unix_ms: now_unix_ms,
            updated_at_unix_ms: now_unix_ms,
        };
        guard.goal = Some(record.clone());
        guard.last_wall_accounted_ms = Some(now_unix_ms);
        guard.cost_warning_emitted = false;
        guard.last_activity_digest = None;
        guard.milestones_at_last_turn_end = 0;
        Ok(record)
    }

    /// Declare a completed milestone on the active goal.
    pub fn record_milestone(
        &self,
        summary: impl Into<String>,
        turn_id: TurnId,
        now_unix_ms: u64,
    ) -> Result<GoalRecord, MiddlewareError> {
        let raw = summary.into();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "milestone summary must not be empty".to_owned(),
            ));
        }
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        let Some(goal) = guard.goal.as_mut() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "record_milestone".to_owned(),
                reason: "no active goal".to_owned(),
            });
        };
        if goal.status.is_terminal() {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: goal.status.as_str().to_owned(),
                action: "record_milestone".to_owned(),
                reason: "cannot record milestone on terminal goal".to_owned(),
            });
        }
        if goal.milestones.len() >= MAX_GOAL_MILESTONES {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "goal milestone limit ({MAX_GOAL_MILESTONES}) reached"
            )));
        }
        let sequence = u32::try_from(goal.milestones.len().saturating_add(1)).unwrap_or(u32::MAX);
        goal.milestones.push(GoalMilestone {
            sequence,
            summary: trimmed.to_owned(),
            turn_id,
            recorded_at_unix_ms: now_unix_ms,
        });
        goal.consecutive_no_progress_turns = 0;
        goal.updated_at_unix_ms = now_unix_ms;
        Ok(goal.clone())
    }

    /// Declare a blocker halting autonomous continuation (`Active -> Blocked`).
    pub fn declare_blocker(
        &self,
        reason: impl Into<String>,
        requires_user_input: bool,
        turn_id: TurnId,
        now_unix_ms: u64,
    ) -> Result<GoalRecord, MiddlewareError> {
        let raw = reason.into();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "blocker reason must not be empty".to_owned(),
            ));
        }
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        let Some(goal) = guard.goal.as_mut() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "declare_blocker".to_owned(),
                reason: "no active goal".to_owned(),
            });
        };
        if goal.status.is_terminal() {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: goal.status.as_str().to_owned(),
                action: "declare_blocker".to_owned(),
                reason: "cannot declare blocker on terminal goal".to_owned(),
            });
        }
        if goal.blockers.len() >= MAX_GOAL_BLOCKERS {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "goal blocker limit ({MAX_GOAL_BLOCKERS}) reached"
            )));
        }
        goal.blockers.push(GoalBlocker {
            reason: trimmed.to_owned(),
            requires_user_input,
            turn_id,
            recorded_at_unix_ms: now_unix_ms,
        });
        goal.status = GoalStatus::Blocked;
        goal.updated_at_unix_ms = now_unix_ms;
        let cloned = goal.clone();
        guard.last_wall_accounted_ms = None;
        Ok(cloned)
    }

    /// Mark the active goal completed (`-> Completed`).
    pub fn complete_goal(
        &self,
        summary: impl Into<String>,
        now_unix_ms: u64,
    ) -> Result<GoalRecord, MiddlewareError> {
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        flush_wall_clock_locked(&mut guard, now_unix_ms);
        let Some(goal) = guard.goal.as_mut() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "complete_goal".to_owned(),
                reason: "no active goal".to_owned(),
            });
        };
        if goal.status.is_terminal() {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: goal.status.as_str().to_owned(),
                action: "complete_goal".to_owned(),
                reason: "goal is already in a terminal state".to_owned(),
            });
        }
        let raw = summary.into();
        let trimmed = raw.trim();
        goal.completion_summary = Some(if trimmed.is_empty() {
            "Goal achieved.".to_owned()
        } else {
            trimmed.to_owned()
        });
        goal.status = GoalStatus::Completed;
        goal.updated_at_unix_ms = now_unix_ms;
        let cloned = goal.clone();
        guard.last_wall_accounted_ms = None;
        Ok(cloned)
    }

    /// Pause the active goal without losing accumulated progress or budget accounting.
    pub fn pause_goal(&self, now_unix_ms: u64) -> Result<GoalRecord, MiddlewareError> {
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        flush_wall_clock_locked(&mut guard, now_unix_ms);
        let Some(goal) = guard.goal.as_mut() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "pause_goal".to_owned(),
                reason: "no goal to pause".to_owned(),
            });
        };
        if goal.status.is_terminal() {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: goal.status.as_str().to_owned(),
                action: "pause_goal".to_owned(),
                reason: "cannot pause terminal goal".to_owned(),
            });
        }
        goal.status = GoalStatus::Paused;
        goal.updated_at_unix_ms = now_unix_ms;
        let cloned = goal.clone();
        guard.last_wall_accounted_ms = None;
        Ok(cloned)
    }

    /// Resume a paused or blocked goal (if budgets remain available; spent budgets remain
    /// `BudgetLimited` until budgets are raised!).
    pub fn resume_goal(&self, now_unix_ms: u64) -> Result<GoalRecord, MiddlewareError> {
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        let budget = guard.budget.clone();
        let Some(goal) = guard.goal.as_mut() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "resume_goal".to_owned(),
                reason: "no goal to resume".to_owned(),
            });
        };
        if goal.status.is_terminal() {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: goal.status.as_str().to_owned(),
                action: "resume_goal".to_owned(),
                reason: "cannot resume terminal goal".to_owned(),
            });
        }
        goal.status = if check_budget_breach(goal, &budget).is_some() {
            GoalStatus::BudgetLimited
        } else {
            GoalStatus::Active
        };
        goal.consecutive_no_progress_turns = 0;
        goal.updated_at_unix_ms = now_unix_ms;
        let cloned = goal.clone();
        guard.last_wall_accounted_ms = Some(now_unix_ms);
        Ok(cloned)
    }

    /// Drop the current goal (`-> Dropped`).
    pub fn drop_goal(&self, now_unix_ms: u64) -> Result<GoalRecord, MiddlewareError> {
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        flush_wall_clock_locked(&mut guard, now_unix_ms);
        let Some(goal) = guard.goal.as_mut() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "drop_goal".to_owned(),
                reason: "no goal to drop".to_owned(),
            });
        };
        goal.status = GoalStatus::Dropped;
        goal.updated_at_unix_ms = now_unix_ms;
        let cloned = goal.clone();
        guard.last_wall_accounted_ms = None;
        Ok(cloned)
    }

    /// Flush incremental token, wall-clock, and USD-cost usage, emitting a one-shot cost
    /// warning when crossing `--warn-cost` and transitioning to `BudgetLimited` on hard breach.
    pub fn record_usage(&self, delta: GoalUsageDelta, now_unix_ms: u64) -> GoalUsageReport {
        let Ok(mut guard) = self.state.write() else {
            return GoalUsageReport {
                tokens_used: 0,
                elapsed_ms: 0,
                cost_micros_usd: 0,
                cost_warning: None,
                budget_breach: None,
            };
        };
        apply_usage_locked(&mut guard, delta, now_unix_ms)
    }

    /// Pre-turn gate checking wall-clock deadline, token budget, and cost cap before sending
    /// the next model request.
    pub fn check_before_turn(&self, now_unix_ms: u64) -> GoalContinuationDecision {
        let Ok(mut guard) = self.state.write() else {
            return GoalContinuationDecision::Inactive;
        };
        flush_wall_clock_locked(&mut guard, now_unix_ms);
        let budget = guard.budget.clone();
        let Some(goal) = guard.goal.as_mut() else {
            return GoalContinuationDecision::Inactive;
        };

        match goal.status {
            GoalStatus::Completed => {
                let summary = goal
                    .completion_summary
                    .clone()
                    .unwrap_or_else(|| "Goal achieved.".to_owned());
                return GoalContinuationDecision::StopCompleted {
                    goal: goal.clone(),
                    summary,
                };
            }
            GoalStatus::Blocked => {
                let blocker = goal.blockers.last().cloned().unwrap_or(GoalBlocker {
                    reason: "Goal is blocked.".to_owned(),
                    requires_user_input: true,
                    turn_id: TurnId::initial(),
                    recorded_at_unix_ms: now_unix_ms,
                });
                return GoalContinuationDecision::StopBlocked {
                    goal: goal.clone(),
                    blocker,
                };
            }
            GoalStatus::Paused => {
                return GoalContinuationDecision::StopPaused { goal: goal.clone() };
            }
            GoalStatus::Dropped => return GoalContinuationDecision::Inactive,
            GoalStatus::CircuitBroken => {
                return GoalContinuationDecision::StopNoProgressCircuitBreaker {
                    consecutive_stalls: goal.consecutive_no_progress_turns,
                    goal: goal.clone(),
                    reason: "Goal previously halted by no-progress circuit breaker.".to_owned(),
                };
            }
            GoalStatus::Active | GoalStatus::BudgetLimited => {}
        }

        if let Some(breach) = check_budget_breach(goal, &budget) {
            goal.status = GoalStatus::BudgetLimited;
            goal.updated_at_unix_ms = now_unix_ms;
            let steering_prompt = render_budget_limit_prompt(goal, &breach);
            return GoalContinuationDecision::StopBudgetExceeded {
                goal: goal.clone(),
                breach,
                steering_prompt,
            };
        }

        let prompt = render_continuation_prompt(goal, &budget);
        GoalContinuationDecision::Continue {
            continuation_prompt: prompt,
            turn_number: goal.continuation_turns.saturating_add(1),
            cost_warning: None,
        }
    }

    /// Evaluate the end of a turn: flush usage, enforce hard budgets, run the progress
    /// evaluator + no-progress circuit breaker, and decide whether to continue autonomously.
    pub fn evaluate_turn_end(
        &self,
        turn_messages: &[CanonicalMessage],
        usage: GoalUsageDelta,
        now_unix_ms: u64,
    ) -> GoalContinuationDecision {
        let Ok(mut guard) = self.state.write() else {
            return GoalContinuationDecision::Inactive;
        };
        let usage_report = apply_usage_locked(&mut guard, usage, now_unix_ms);
        let budget = guard.budget.clone();
        let prev_digest = guard.last_activity_digest.clone();
        let prev_milestones = guard.milestones_at_last_turn_end;

        let Some(goal) = guard.goal.as_mut() else {
            return GoalContinuationDecision::Inactive;
        };

        match goal.status {
            GoalStatus::Completed => {
                let summary = goal
                    .completion_summary
                    .clone()
                    .unwrap_or_else(|| "Goal achieved.".to_owned());
                return GoalContinuationDecision::StopCompleted {
                    goal: goal.clone(),
                    summary,
                };
            }
            GoalStatus::Blocked => {
                let blocker = goal.blockers.last().cloned().unwrap_or(GoalBlocker {
                    reason: "Goal is blocked.".to_owned(),
                    requires_user_input: true,
                    turn_id: TurnId::initial(),
                    recorded_at_unix_ms: now_unix_ms,
                });
                return GoalContinuationDecision::StopBlocked {
                    goal: goal.clone(),
                    blocker,
                };
            }
            GoalStatus::Paused => {
                return GoalContinuationDecision::StopPaused { goal: goal.clone() };
            }
            GoalStatus::Dropped => return GoalContinuationDecision::Inactive,
            GoalStatus::CircuitBroken => {
                return GoalContinuationDecision::StopNoProgressCircuitBreaker {
                    consecutive_stalls: goal.consecutive_no_progress_turns,
                    goal: goal.clone(),
                    reason: "Goal halted by no-progress circuit breaker.".to_owned(),
                };
            }
            GoalStatus::BudgetLimited => {
                let breach = usage_report
                    .budget_breach
                    .or_else(|| check_budget_breach(goal, &budget))
                    .unwrap_or(GoalBudgetBreach::ContinuationTurnCapExceeded {
                        turns: goal.continuation_turns,
                        max_turns: budget.max_continuation_turns,
                    });
                let steering_prompt = render_budget_limit_prompt(goal, &breach);
                return GoalContinuationDecision::StopBudgetExceeded {
                    goal: goal.clone(),
                    breach,
                    steering_prompt,
                };
            }
            GoalStatus::Active => {}
        }

        if let Some(breach) = usage_report
            .budget_breach
            .or_else(|| check_budget_breach(goal, &budget))
        {
            goal.status = GoalStatus::BudgetLimited;
            goal.updated_at_unix_ms = now_unix_ms;
            let steering_prompt = render_budget_limit_prompt(goal, &breach);
            return GoalContinuationDecision::StopBudgetExceeded {
                goal: goal.clone(),
                breach,
                steering_prompt,
            };
        }

        // Evaluate progress and update circuit breaker.
        let current_digest = compute_turn_activity_digest(turn_messages);
        let verdict = self.evaluator.evaluate_progress(
            goal,
            turn_messages,
            prev_digest.as_ref(),
            &current_digest,
            prev_milestones,
        );

        let current_milestone_count = goal.milestones.len();
        let decision = match verdict {
            GoalProgressVerdict::GoalSatisfied { summary } => {
                goal.status = GoalStatus::Completed;
                goal.completion_summary = Some(summary.clone());
                goal.updated_at_unix_ms = now_unix_ms;
                GoalContinuationDecision::StopCompleted {
                    goal: goal.clone(),
                    summary,
                }
            }
            GoalProgressVerdict::Progressed { .. } => {
                goal.consecutive_no_progress_turns = 0;
                goal.continuation_turns = goal.continuation_turns.saturating_add(1);
                goal.updated_at_unix_ms = now_unix_ms;
                if let Some(breach) = check_budget_breach(goal, &budget) {
                    goal.status = GoalStatus::BudgetLimited;
                    let steering_prompt = render_budget_limit_prompt(goal, &breach);
                    GoalContinuationDecision::StopBudgetExceeded {
                        goal: goal.clone(),
                        breach,
                        steering_prompt,
                    }
                } else {
                    GoalContinuationDecision::Continue {
                        continuation_prompt: render_continuation_prompt(goal, &budget),
                        turn_number: goal.continuation_turns,
                        cost_warning: usage_report.cost_warning,
                    }
                }
            }
            GoalProgressVerdict::NoProgress { reason } => {
                goal.consecutive_no_progress_turns =
                    goal.consecutive_no_progress_turns.saturating_add(1);
                goal.continuation_turns = goal.continuation_turns.saturating_add(1);
                goal.updated_at_unix_ms = now_unix_ms;
                if goal.consecutive_no_progress_turns >= budget.max_consecutive_no_progress_turns {
                    goal.status = GoalStatus::CircuitBroken;
                    GoalContinuationDecision::StopNoProgressCircuitBreaker {
                        consecutive_stalls: goal.consecutive_no_progress_turns,
                        goal: goal.clone(),
                        reason,
                    }
                } else if let Some(breach) = check_budget_breach(goal, &budget) {
                    goal.status = GoalStatus::BudgetLimited;
                    let steering_prompt = render_budget_limit_prompt(goal, &breach);
                    GoalContinuationDecision::StopBudgetExceeded {
                        goal: goal.clone(),
                        breach,
                        steering_prompt,
                    }
                } else {
                    GoalContinuationDecision::Continue {
                        continuation_prompt: render_continuation_prompt(goal, &budget),
                        turn_number: goal.continuation_turns,
                        cost_warning: usage_report.cost_warning,
                    }
                }
            }
        };

        guard.last_activity_digest = Some(current_digest);
        guard.milestones_at_last_turn_end = current_milestone_count;
        decision
    }

    /// Build a [`PromptContribution`] representing the currently active goal context.
    pub fn build_prompt_contribution(
        &self,
        module_identity: ModuleIdentity,
        scope: ExecutionContextScope,
        placement: PromptRegion,
        priority: i32,
    ) -> Option<PromptContribution> {
        let guard = self.state.read().ok()?;
        let goal = guard.goal.as_ref()?;
        if goal.status != GoalStatus::Active {
            return None;
        }
        let text = render_active_goal_prompt(goal, &guard.budget);
        let digest = ContentDigest::sha256_of(text.as_bytes());
        let prefix = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
        let blob = BlobRef::new(format!("blob:goal:{}:{prefix}", goal.id)).ok()?;
        Some(PromptContribution {
            module_identity,
            contribution_id: format!("goal-active-{}", goal.id),
            placement,
            trust_class: TrustClass::TrustedStatic,
            priority,
            scope,
            content_ref: blob,
            estimated_cost: (text.len() as u64).div_ceil(4).saturating_add(8),
            provenance: format!("goal_controller:{}", goal.id),
        })
    }
}

fn flush_wall_clock_locked(guard: &mut GoalInnerState, now_unix_ms: u64) {
    let Some(goal) = guard.goal.as_mut() else {
        return;
    };
    if !matches!(goal.status, GoalStatus::Active | GoalStatus::BudgetLimited) {
        return;
    }
    if let Some(last) = guard.last_wall_accounted_ms {
        let delta_ms = now_unix_ms.saturating_sub(last);
        if delta_ms > 0 {
            goal.elapsed_ms = goal.elapsed_ms.saturating_add(delta_ms);
            goal.updated_at_unix_ms = now_unix_ms;
            guard.last_wall_accounted_ms = Some(now_unix_ms);
        }
    } else {
        guard.last_wall_accounted_ms = Some(now_unix_ms);
    }
}

fn apply_usage_locked(
    guard: &mut GoalInnerState,
    delta: GoalUsageDelta,
    now_unix_ms: u64,
) -> GoalUsageReport {
    if delta.elapsed_ms == 0 {
        flush_wall_clock_locked(guard, now_unix_ms);
    }
    let budget = guard.budget.clone();
    let Some(goal) = guard.goal.as_mut() else {
        return GoalUsageReport {
            tokens_used: 0,
            elapsed_ms: 0,
            cost_micros_usd: 0,
            cost_warning: None,
            budget_breach: None,
        };
    };

    if matches!(goal.status, GoalStatus::Active | GoalStatus::BudgetLimited) {
        goal.tokens_used = goal.tokens_used.saturating_add(delta.billable_tokens());
        if delta.elapsed_ms > 0 {
            goal.elapsed_ms = goal.elapsed_ms.saturating_add(delta.elapsed_ms);
            guard.last_wall_accounted_ms = Some(now_unix_ms);
        }
        goal.cost_micros_usd = goal.cost_micros_usd.saturating_add(delta.cost_micros_usd);
        goal.updated_at_unix_ms = now_unix_ms;
    }

    let cost_warning = if guard.cost_warning_emitted {
        None
    } else if let Some(warn_threshold) = budget.warn_cost_micros_usd {
        if goal.cost_micros_usd >= warn_threshold {
            guard.cost_warning_emitted = true;
            Some(format!(
                "Cost warning: goal `{}` spent {}, past its {} warning threshold (--warn-cost).",
                goal.id,
                format_usd_micros(goal.cost_micros_usd),
                format_usd_micros(warn_threshold)
            ))
        } else {
            None
        }
    } else {
        None
    };

    let budget_breach = check_budget_breach(goal, &budget);
    if budget_breach.is_some() && goal.status == GoalStatus::Active {
        goal.status = GoalStatus::BudgetLimited;
    }

    GoalUsageReport {
        tokens_used: goal.tokens_used,
        elapsed_ms: goal.elapsed_ms,
        cost_micros_usd: goal.cost_micros_usd,
        cost_warning,
        budget_breach,
    }
}
