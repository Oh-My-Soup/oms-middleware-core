//! Typed errors for `oms-middleware-core` (RFC-0001 §4.4 Slot 5, R15).

use thiserror::Error;

/// Unified error type returned by compaction planners, TTSR rule engine, and mode gates.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MiddlewareError {
    /// Compaction or handoff was planned against a stale transcript revision.
    #[error("stale source revision: expected {expected}, current is {current}")]
    StaleSourceRevision { expected: u64, current: u64 },

    /// Protected spans or indivisible minimum costs exceed the 80% hysteresis budget
    /// (`5 * minimum_cost > 4 * context_limit`).
    #[error(
        "compaction budget infeasible: minimum cost {minimum_cost} exceeds 80% target {target_budget} of context_limit {context_limit}"
    )]
    BudgetInfeasible {
        minimum_cost: u64,
        context_limit: u64,
        target_budget: u64,
    },

    /// Caller supplied an invalid constraint or configuration parameter.
    #[error("invalid middleware constraint: {0}")]
    InvalidConstraint(String),

    /// A TTSR rule had an invalid identifier, pattern, or exceeded regex size limits.
    #[error("invalid TTSR rule `{rule_id}`: {reason}")]
    InvalidRule { rule_id: String, reason: String },

    /// Attempted to register more TTSR rules than permitted by bounded execution limits.
    #[error("TTSR rule limit exceeded (max {max_rules})")]
    RuleLimitExceeded { max_rules: usize },

    /// Transcript slice had no entries available to compact or hand off.
    #[error("cannot plan compaction over empty transcript history")]
    EmptyHistory,

    /// Attempted an illegal Plan Mode state transition (fail closed).
    #[error("invalid plan mode transition from `{from}` via `{action}`: {reason}")]
    InvalidPlanTransition {
        from: String,
        action: String,
        reason: String,
    },

    /// R16 trusted plan approval verification failed (binding, digest, epoch, or denial).
    #[error("plan approval rejected: {reason}")]
    PlanApprovalRejected { reason: String },

    /// Target path escaped or did not match the exact active session plan file sandbox.
    #[error("plan sandbox violation for `{target}`: {reason}")]
    PlanSandboxViolation { target: String, reason: String },

    /// Attempted an illegal middleware lifecycle transition (Goal, Prewalk, or Loop).
    #[error("invalid {component} transition from `{from}` via `{action}`: {reason}")]
    InvalidLifecycleTransition {
        component: &'static str,
        from: String,
        action: String,
        reason: String,
    },

    /// A pluggable TTSR rule judge failed to evaluate completed output.
    #[error("TTSR judge failed for rule `{rule_id}`: {reason}")]
    JudgeEvaluationFailed { rule_id: String, reason: String },

    /// Failed to parse or validate `/loop` command arguments.
    #[error("invalid loop command: {0}")]
    InvalidLoopCommand(String),
}
