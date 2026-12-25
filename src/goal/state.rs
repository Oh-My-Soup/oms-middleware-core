//! Internal locked state, scope verification, and usage accounting helpers for
//! [`crate::GoalController`].

use oms_contracts::{BranchId, ContentDigest, SessionId};

use crate::{
    error::MiddlewareError,
    goal::{
        GoalBudgetConfig, GoalId, GoalRecord, GoalStatus, GoalUsageDelta, GoalUsageReport,
        MAX_GOAL_CRITERIA, MAX_GOAL_OBJECTIVE_BYTES, budget::format_usd_micros,
        progress::check_budget_breach,
    },
};

/// Internal error discriminating cross-session/branch scope denials and budget amplification
/// rejections from standard lifecycle/validation errors.
pub(super) enum GoalScopedError {
    ScopeMismatch(String),
    BudgetAmplification(String),
    Controller(MiddlewareError),
}

impl From<MiddlewareError> for GoalScopedError {
    fn from(err: MiddlewareError) -> Self {
        Self::Controller(err)
    }
}

pub(super) fn unwrap_public_goal_result(
    result: Result<(GoalRecord, GoalBudgetConfig), GoalScopedError>,
) -> Result<GoalRecord, MiddlewareError> {
    match result {
        Ok((record, _)) => Ok(record),
        Err(GoalScopedError::Controller(err)) => Err(err),
        Err(GoalScopedError::ScopeMismatch(msg) | GoalScopedError::BudgetAmplification(msg)) => {
            Err(MiddlewareError::InvalidConstraint(msg))
        }
    }
}

#[derive(Debug)]
pub(super) struct GoalInnerState {
    pub(super) budget: GoalBudgetConfig,
    /// Operator-configured hard `max_tokens` ceiling that untrusted LLM `GoalTool` calls
    /// may only tighten (never amplify or bypass).
    pub(super) operator_max_tokens: Option<u64>,
    pub(super) goal: Option<GoalRecord>,
    pub(super) next_goal_seq: u64,
    pub(super) last_wall_accounted_ms: Option<u64>,
    pub(super) cost_warning_emitted: bool,
    pub(super) last_activity_digest: Option<ContentDigest>,
    pub(super) milestones_at_last_turn_end: usize,
}

pub(super) fn validate_goal_inputs(
    objective: &str,
    acceptance_criteria: &[String],
) -> Result<String, MiddlewareError> {
    let trimmed = objective.trim();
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
    Ok(trimmed.to_owned())
}

pub(super) fn ensure_no_non_terminal_goal(guard: &GoalInnerState) -> Result<(), MiddlewareError> {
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
    Ok(())
}

pub(super) fn create_goal_locked(
    guard: &mut GoalInnerState,
    session_id: SessionId,
    branch_id: BranchId,
    objective: String,
    acceptance_criteria: Vec<String>,
    now_unix_ms: u64,
) -> Result<GoalRecord, MiddlewareError> {
    ensure_no_non_terminal_goal(guard)?;
    let seq = guard.next_goal_seq;
    let id = GoalId::new(format!("goal-{}-{seq}", session_id.as_u64()))?;
    guard.next_goal_seq = guard.next_goal_seq.saturating_add(1);
    let record = GoalRecord {
        id,
        session_id,
        branch_id,
        objective,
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

pub(super) fn verify_goal_scope(
    goal: &GoalRecord,
    expected_scope: Option<(SessionId, BranchId)>,
    action: &str,
) -> Result<(), GoalScopedError> {
    if let Some((session_id, branch_id)) = expected_scope {
        if goal.session_id != session_id || goal.branch_id != branch_id {
            return Err(GoalScopedError::ScopeMismatch(format!(
                "goal `{action}` denied: invocation session/branch does not match tracked goal `{}`",
                goal.id
            )));
        }
    }
    Ok(())
}

pub(super) fn flush_wall_clock_locked(guard: &mut GoalInnerState, now_unix_ms: u64) {
    let Some(goal) = guard.goal.as_mut() else {
        return;
    };
    if goal.status != GoalStatus::Active {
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

pub(super) fn apply_usage_locked(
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
            if goal.status == GoalStatus::Active {
                guard.last_wall_accounted_ms = Some(now_unix_ms);
            }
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
    let became_budget_limited = budget_breach.is_some() && goal.status == GoalStatus::Active;
    if became_budget_limited {
        goal.status = GoalStatus::BudgetLimited;
    }

    let report = GoalUsageReport {
        tokens_used: goal.tokens_used,
        elapsed_ms: goal.elapsed_ms,
        cost_micros_usd: goal.cost_micros_usd,
        cost_warning,
        budget_breach,
    };
    if became_budget_limited {
        guard.last_wall_accounted_ms = None;
    }
    report
}
