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
}
