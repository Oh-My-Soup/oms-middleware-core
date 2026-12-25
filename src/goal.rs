//! Autonomous Goal Mode controller (`GoalController`), progress evaluator with no-progress
//! circuit breaker, [`GoalTool`], hard token/wall-clock/USD budgets, and `/guided-goal`
//! checkpoint sessions (`AgentMode::Goal`, `[P1-07]`).

mod budget;
mod guided;
mod progress;
mod state;
mod tool;
mod types;

use std::sync::{Arc, RwLock};

use oms_contracts::{
    BlobRef, BranchId, CanonicalMessage, ContentDigest, ExecutionContextScope, ModuleIdentity,
    PromptContribution, PromptRegion, SessionId, TrustClass, TurnId,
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
    types::{
        GoalBlocker, GoalContinuationDecision, GoalId, GoalMilestone, GoalRecord, GoalStatus,
        MAX_GOAL_BLOCKERS, MAX_GOAL_CRITERIA, MAX_GOAL_ID_LEN, MAX_GOAL_MILESTONES,
        MAX_GOAL_OBJECTIVE_BYTES,
    },
};
use self::{
    progress::{
        check_budget_breach, render_active_goal_prompt, render_budget_limit_prompt,
        render_continuation_prompt,
    },
    state::{
        GoalInnerState, GoalScopedError, apply_usage_locked, create_goal_locked,
        ensure_no_non_terminal_goal, flush_wall_clock_locked, unwrap_public_goal_result,
        validate_goal_inputs, verify_goal_scope,
    },
};
use crate::error::MiddlewareError;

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
        let operator_max_tokens = budget.max_tokens;
        Ok(Self {
            state: Arc::new(RwLock::new(GoalInnerState {
                budget,
                operator_max_tokens,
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
        inner.operator_max_tokens = budget.max_tokens;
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
                inner.last_wall_accounted_ms = None;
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
    /// Fails closed if another non-terminal goal is currently active, paused, blocked, or
    /// budget-limited.
    pub fn create_goal(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        objective: impl Into<String>,
        acceptance_criteria: Vec<String>,
        now_unix_ms: u64,
    ) -> Result<GoalRecord, MiddlewareError> {
        let objective_trimmed = validate_goal_inputs(&objective.into(), &acceptance_criteria)?;
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        let max_tokens = guard.operator_max_tokens;
        let record = create_goal_locked(
            &mut guard,
            session_id,
            branch_id,
            objective_trimmed,
            acceptance_criteria,
            now_unix_ms,
        )?;
        guard.budget.max_tokens = max_tokens;
        Ok(record)
    }

    /// Atomically validate and apply `budget` alongside creating a new autonomous goal under a
    /// single write lock.
    ///
    /// If an existing goal is non-terminal or validation fails, neither the controller's active
    /// goal nor its budget configuration is mutated.
    pub fn create_goal_with_budget(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        objective: impl Into<String>,
        acceptance_criteria: Vec<String>,
        budget: GoalBudgetConfig,
        now_unix_ms: u64,
    ) -> Result<GoalRecord, MiddlewareError> {
        budget.validate()?;
        let objective_trimmed = validate_goal_inputs(&objective.into(), &acceptance_criteria)?;
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        let record = create_goal_locked(
            &mut guard,
            session_id,
            branch_id,
            objective_trimmed,
            acceptance_criteria,
            now_unix_ms,
        )?;
        guard.operator_max_tokens = budget.max_tokens;
        guard.budget = budget;
        Ok(record)
    }

    /// Atomically create a goal from untrusted [`GoalTool`] arguments with an optional
    /// `token_budget` that may only tighten (never amplify or bypass) the operator's hard
    /// `max_tokens` ceiling.
    fn create_goal_for_tool(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        objective: &str,
        acceptance_criteria: Vec<String>,
        token_budget: Option<u64>,
        now_unix_ms: u64,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        if token_budget == Some(0) {
            return Err(GoalScopedError::Controller(
                MiddlewareError::InvalidConstraint("goal token_budget must be > 0".to_owned()),
            ));
        }
        let objective_trimmed = validate_goal_inputs(objective, &acceptance_criteria)?;
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        ensure_no_non_terminal_goal(&guard)?;
        let effective_max_tokens = match (guard.operator_max_tokens, token_budget) {
            (Some(ceiling), Some(requested)) if requested > ceiling => {
                return Err(GoalScopedError::BudgetAmplification(format!(
                    "requested token_budget ({requested}) exceeds operator max_tokens ceiling ({ceiling})"
                )));
            }
            (Some(ceiling), Some(requested)) => Some(requested.min(ceiling)),
            (Some(ceiling), None) => Some(ceiling),
            (None, Some(requested)) => Some(requested),
            (None, None) => None,
        };
        let record = create_goal_locked(
            &mut guard,
            session_id,
            branch_id,
            objective_trimmed,
            acceptance_criteria,
            now_unix_ms,
        )?;
        guard.budget.max_tokens = effective_max_tokens;
        Ok((record, guard.budget.clone()))
    }

    /// Inspect the tracked goal verifying `(session_id, branch_id)` ownership atomically.
    fn current_goal_for_scope(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
    ) -> Result<(Option<GoalRecord>, GoalBudgetConfig), GoalScopedError> {
        let guard = self.state.read().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        if let Some(goal) = &guard.goal {
            verify_goal_scope(goal, Some((session_id, branch_id)), "get_goal")?;
            Ok((Some(goal.clone()), guard.budget.clone()))
        } else {
            Ok((None, guard.budget.clone()))
        }
    }

    /// Declare a completed milestone on the active goal.
    pub fn record_milestone(
        &self,
        summary: impl Into<String>,
        turn_id: TurnId,
        now_unix_ms: u64,
    ) -> Result<GoalRecord, MiddlewareError> {
        let raw = summary.into();
        unwrap_public_goal_result(self.record_milestone_inner(&raw, turn_id, now_unix_ms, None))
    }

    fn record_milestone_for_scope(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        summary: &str,
        turn_id: TurnId,
        now_unix_ms: u64,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        self.record_milestone_inner(summary, turn_id, now_unix_ms, Some((session_id, branch_id)))
    }

    fn record_milestone_inner(
        &self,
        raw: &str,
        turn_id: TurnId,
        now_unix_ms: u64,
        expected_scope: Option<(SessionId, BranchId)>,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "milestone summary must not be empty".to_owned(),
            )
            .into());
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
            }
            .into());
        };
        verify_goal_scope(goal, expected_scope, "record_milestone")?;
        if goal.status.is_terminal() {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: goal.status.as_str().to_owned(),
                action: "record_milestone".to_owned(),
                reason: "cannot record milestone on terminal goal".to_owned(),
            }
            .into());
        }
        if goal.milestones.len() >= MAX_GOAL_MILESTONES {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "goal milestone limit ({MAX_GOAL_MILESTONES}) reached"
            ))
            .into());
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
        Ok((goal.clone(), guard.budget.clone()))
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
        unwrap_public_goal_result(self.declare_blocker_inner(
            &raw,
            requires_user_input,
            turn_id,
            now_unix_ms,
            None,
        ))
    }

    fn declare_blocker_for_scope(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        reason: &str,
        requires_user_input: bool,
        turn_id: TurnId,
        now_unix_ms: u64,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        self.declare_blocker_inner(
            reason,
            requires_user_input,
            turn_id,
            now_unix_ms,
            Some((session_id, branch_id)),
        )
    }

    fn declare_blocker_inner(
        &self,
        raw: &str,
        requires_user_input: bool,
        turn_id: TurnId,
        now_unix_ms: u64,
        expected_scope: Option<(SessionId, BranchId)>,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "blocker reason must not be empty".to_owned(),
            )
            .into());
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
            }
            .into());
        };
        verify_goal_scope(goal, expected_scope, "declare_blocker")?;
        if goal.status.is_terminal() {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: goal.status.as_str().to_owned(),
                action: "declare_blocker".to_owned(),
                reason: "cannot declare blocker on terminal goal".to_owned(),
            }
            .into());
        }
        if goal.blockers.len() >= MAX_GOAL_BLOCKERS {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "goal blocker limit ({MAX_GOAL_BLOCKERS}) reached"
            ))
            .into());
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
        Ok((cloned, guard.budget.clone()))
    }

    /// Mark the active goal completed (`-> Completed`).
    pub fn complete_goal(
        &self,
        summary: impl Into<String>,
        now_unix_ms: u64,
    ) -> Result<GoalRecord, MiddlewareError> {
        let raw = summary.into();
        unwrap_public_goal_result(self.complete_goal_inner(&raw, now_unix_ms, None))
    }

    fn complete_goal_for_scope(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        summary: &str,
        now_unix_ms: u64,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        self.complete_goal_inner(summary, now_unix_ms, Some((session_id, branch_id)))
    }

    fn complete_goal_inner(
        &self,
        raw: &str,
        now_unix_ms: u64,
        expected_scope: Option<(SessionId, BranchId)>,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        let Some(goal) = guard.goal.as_ref() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "complete_goal".to_owned(),
                reason: "no active goal".to_owned(),
            }
            .into());
        };
        verify_goal_scope(goal, expected_scope, "complete_goal")?;
        if goal.status.is_terminal() {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: goal.status.as_str().to_owned(),
                action: "complete_goal".to_owned(),
                reason: "goal is already in a terminal state".to_owned(),
            }
            .into());
        }
        flush_wall_clock_locked(&mut guard, now_unix_ms);
        let Some(goal) = guard.goal.as_mut() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "complete_goal".to_owned(),
                reason: "no active goal".to_owned(),
            }
            .into());
        };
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
        Ok((cloned, guard.budget.clone()))
    }

    /// Pause the active goal without losing accumulated progress or budget accounting.
    pub fn pause_goal(&self, now_unix_ms: u64) -> Result<GoalRecord, MiddlewareError> {
        unwrap_public_goal_result(self.pause_goal_inner(now_unix_ms, None))
    }

    fn pause_goal_for_scope(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        now_unix_ms: u64,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        self.pause_goal_inner(now_unix_ms, Some((session_id, branch_id)))
    }

    fn pause_goal_inner(
        &self,
        now_unix_ms: u64,
        expected_scope: Option<(SessionId, BranchId)>,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        let Some(goal) = guard.goal.as_ref() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "pause_goal".to_owned(),
                reason: "no goal to pause".to_owned(),
            }
            .into());
        };
        verify_goal_scope(goal, expected_scope, "pause_goal")?;
        if goal.status.is_terminal() {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: goal.status.as_str().to_owned(),
                action: "pause_goal".to_owned(),
                reason: "cannot pause terminal goal".to_owned(),
            }
            .into());
        }
        flush_wall_clock_locked(&mut guard, now_unix_ms);
        let Some(goal) = guard.goal.as_mut() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "pause_goal".to_owned(),
                reason: "no goal to pause".to_owned(),
            }
            .into());
        };
        goal.status = GoalStatus::Paused;
        goal.updated_at_unix_ms = now_unix_ms;
        let cloned = goal.clone();
        guard.last_wall_accounted_ms = None;
        Ok((cloned, guard.budget.clone()))
    }

    /// Resume a paused, blocked, or budget-limited goal (if budgets remain available; spent
    /// budgets remain `BudgetLimited` until budgets are raised!).
    ///
    /// Rejects already-`Active` and terminal goals, and preserves `consecutive_no_progress_turns`
    /// so repeated pause/resume calls cannot reset or defeat the no-progress circuit breaker.
    pub fn resume_goal(&self, now_unix_ms: u64) -> Result<GoalRecord, MiddlewareError> {
        unwrap_public_goal_result(self.resume_goal_inner(now_unix_ms, None))
    }

    fn resume_goal_for_scope(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        now_unix_ms: u64,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        self.resume_goal_inner(now_unix_ms, Some((session_id, branch_id)))
    }

    fn resume_goal_inner(
        &self,
        now_unix_ms: u64,
        expected_scope: Option<(SessionId, BranchId)>,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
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
            }
            .into());
        };
        verify_goal_scope(goal, expected_scope, "resume_goal")?;
        if !matches!(
            goal.status,
            GoalStatus::Paused | GoalStatus::Blocked | GoalStatus::BudgetLimited
        ) {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: goal.status.as_str().to_owned(),
                action: "resume_goal".to_owned(),
                reason: "only paused, blocked, or budget_limited goals can be resumed".to_owned(),
            }
            .into());
        }
        goal.status = if check_budget_breach(goal, &budget).is_some() {
            GoalStatus::BudgetLimited
        } else {
            GoalStatus::Active
        };
        goal.updated_at_unix_ms = now_unix_ms;
        let is_active = goal.status == GoalStatus::Active;
        let cloned = goal.clone();
        guard.last_wall_accounted_ms = is_active.then_some(now_unix_ms);
        Ok((cloned, budget))
    }

    /// Drop the current goal (`-> Dropped`).
    pub fn drop_goal(&self, now_unix_ms: u64) -> Result<GoalRecord, MiddlewareError> {
        unwrap_public_goal_result(self.drop_goal_inner(now_unix_ms, None))
    }

    fn drop_goal_for_scope(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        now_unix_ms: u64,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        self.drop_goal_inner(now_unix_ms, Some((session_id, branch_id)))
    }

    fn drop_goal_inner(
        &self,
        now_unix_ms: u64,
        expected_scope: Option<(SessionId, BranchId)>,
    ) -> Result<(GoalRecord, GoalBudgetConfig), GoalScopedError> {
        let mut guard = self.state.write().map_err(|_| {
            MiddlewareError::InvalidConstraint("goal controller lock poisoned".into())
        })?;
        let Some(goal) = guard.goal.as_ref() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "drop_goal".to_owned(),
                reason: "no goal to drop".to_owned(),
            }
            .into());
        };
        verify_goal_scope(goal, expected_scope, "drop_goal")?;
        if goal.status.is_terminal() {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: goal.status.as_str().to_owned(),
                action: "drop_goal".to_owned(),
                reason: "cannot drop terminal goal".to_owned(),
            }
            .into());
        }
        flush_wall_clock_locked(&mut guard, now_unix_ms);
        let Some(goal) = guard.goal.as_mut() else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "goal",
                from: "none".to_owned(),
                action: "drop_goal".to_owned(),
                reason: "no goal to drop".to_owned(),
            }
            .into());
        };
        goal.status = GoalStatus::Dropped;
        goal.updated_at_unix_ms = now_unix_ms;
        let cloned = goal.clone();
        guard.last_wall_accounted_ms = None;
        Ok((cloned, guard.budget.clone()))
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
            let cloned = goal.clone();
            guard.last_wall_accounted_ms = None;
            return GoalContinuationDecision::StopBudgetExceeded {
                goal: cloned,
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
            let cloned = goal.clone();
            guard.last_wall_accounted_ms = None;
            return GoalContinuationDecision::StopBudgetExceeded {
                goal: cloned,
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
        let mut clear_wall_anchor = false;
        let decision = match verdict {
            GoalProgressVerdict::GoalSatisfied { summary } => {
                goal.status = GoalStatus::Completed;
                goal.completion_summary = Some(summary.clone());
                goal.updated_at_unix_ms = now_unix_ms;
                clear_wall_anchor = true;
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
                    clear_wall_anchor = true;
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
                    clear_wall_anchor = true;
                    GoalContinuationDecision::StopNoProgressCircuitBreaker {
                        consecutive_stalls: goal.consecutive_no_progress_turns,
                        goal: goal.clone(),
                        reason,
                    }
                } else if let Some(breach) = check_budget_breach(goal, &budget) {
                    goal.status = GoalStatus::BudgetLimited;
                    clear_wall_anchor = true;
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

        if clear_wall_anchor {
            guard.last_wall_accounted_ms = None;
        }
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
