//! Typed identifiers, lifecycle records, and continuation decisions for [`crate::GoalController`].

use std::fmt;

use oms_contracts::{BranchId, SessionId, TurnId};
use serde::{Deserialize, Serialize};

use crate::{error::MiddlewareError, goal::budget::GoalBudgetBreach};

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

/// Continuation loop decision returned by [`crate::GoalController::evaluate_turn_end`] and
/// [`crate::GoalController::check_before_turn`].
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
