//! `/guided-goal` interactive interview and checkpoint workflow support.

use oms_contracts::{BranchId, SessionId};
use serde::{Deserialize, Serialize};

use crate::{
    error::MiddlewareError,
    goal::{
        GoalController, GoalRecord, MAX_GOAL_CRITERIA, MAX_GOAL_OBJECTIVE_BYTES,
        budget::GoalBudgetConfig,
    },
};

/// Maximum checkpoints in a single `/guided-goal` plan (`CS-37`).
pub const MAX_GUIDED_CHECKPOINTS: usize = 32;

/// Lifecycle phase of a `/guided-goal` interview and checkpoint session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuidedGoalPhase {
    #[default]
    Inactive,
    Interviewing,
    AwaitingConfirmation,
    Committed,
    Cancelled,
}

/// Single verifiable checkpoint inside a `/guided-goal` execution plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuidedGoalCheckpoint {
    pub id: String,
    pub title: String,
    pub verification: String,
    #[serde(default)]
    pub completed: bool,
}

/// Structured draft goal + checkpoints proposed at the end of a `/guided-goal` interview.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuidedGoalDraft {
    pub objective: String,
    #[serde(default)]
    pub acceptance_criteria: Vec<String>,
    #[serde(default)]
    pub suggested_budget: GoalBudgetConfig,
    #[serde(default)]
    pub clarifying_questions: Vec<String>,
    #[serde(default)]
    pub checkpoints: Vec<GuidedGoalCheckpoint>,
}

impl GuidedGoalDraft {
    /// Validate draft bounds and budgets fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), MiddlewareError> {
        let objective = self.objective.trim();
        if objective.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "guided-goal objective must not be empty".to_owned(),
            ));
        }
        if objective.len() > MAX_GOAL_OBJECTIVE_BYTES {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "guided-goal objective length {} exceeds max {MAX_GOAL_OBJECTIVE_BYTES}",
                objective.len()
            )));
        }
        if self.acceptance_criteria.len() > MAX_GOAL_CRITERIA {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "guided-goal acceptance_criteria count {} exceeds max {MAX_GOAL_CRITERIA}",
                self.acceptance_criteria.len()
            )));
        }
        if self.checkpoints.len() > MAX_GUIDED_CHECKPOINTS {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "guided-goal checkpoints count {} exceeds max {MAX_GUIDED_CHECKPOINTS}",
                self.checkpoints.len()
            )));
        }
        for checkpoint in &self.checkpoints {
            if checkpoint.id.trim().is_empty() || checkpoint.title.trim().is_empty() {
                return Err(MiddlewareError::InvalidConstraint(
                    "guided-goal checkpoint id and title must not be empty".to_owned(),
                ));
            }
        }
        self.suggested_budget.validate()
    }
}

/// Stateful `/guided-goal` interview and checkpoint coordinator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuidedGoalSession {
    pub phase: GuidedGoalPhase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<GuidedGoalDraft>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_feedback: Option<String>,
    pub started_at_unix_ms: u64,
    pub updated_at_unix_ms: u64,
}

impl GuidedGoalSession {
    /// Begin a `/guided-goal` interview session.
    pub fn start_interview(initial_prompt: Option<&str>, now_unix_ms: u64) -> Self {
        let cleaned = initial_prompt
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_owned);
        Self {
            phase: GuidedGoalPhase::Interviewing,
            initial_prompt: cleaned,
            draft: None,
            latest_feedback: None,
            started_at_unix_ms: now_unix_ms,
            updated_at_unix_ms: now_unix_ms,
        }
    }

    /// Render the hidden developer interview prompt for `/guided-goal` (safe against tag injection).
    pub fn render_interview_prompt(&self) -> String {
        let mut prompt = String::from(
            "Guided Goal Mode (`/guided-goal`): Before creating an autonomous goal, clarify the user's objective, acceptance criteria, verifiable checkpoints, and hard budgets (tokens, --max-time, --max-cost). Ask concise targeted questions, propose a checkpointed draft for explicit user confirmation, and only call `goal` with `op: \"create\"` once confirmed.",
        );
        if let Some(initial) = &self.initial_prompt {
            let escaped = escape_xml_text(initial);
            prompt.push_str("\n\n<initial_request>\n");
            prompt.push_str(&escaped);
            prompt.push_str("\n</initial_request>");
        }
        if let Some(feedback) = &self.latest_feedback {
            let escaped = escape_xml_text(feedback);
            prompt.push_str("\n\n<reviewer_feedback>\n");
            prompt.push_str(&escaped);
            prompt.push_str("\n</reviewer_feedback>");
        }
        prompt
    }

    /// Submit a structured checkpointed draft (`Interviewing -> AwaitingConfirmation`).
    pub fn propose_checkpoint_plan(
        &mut self,
        draft: GuidedGoalDraft,
        now_unix_ms: u64,
    ) -> Result<(), MiddlewareError> {
        if self.phase != GuidedGoalPhase::Interviewing {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "guided_goal",
                from: format!("{:?}", self.phase),
                action: "propose_checkpoint_plan".to_owned(),
                reason: "checkpoint plan can only be proposed during Interviewing".to_owned(),
            });
        }
        draft.validate()?;
        self.draft = Some(draft);
        self.phase = GuidedGoalPhase::AwaitingConfirmation;
        self.updated_at_unix_ms = now_unix_ms;
        Ok(())
    }

    /// Request revisions on the draft (`AwaitingConfirmation -> Interviewing`).
    pub fn request_revision(
        &mut self,
        feedback: impl Into<String>,
        now_unix_ms: u64,
    ) -> Result<(), MiddlewareError> {
        if self.phase != GuidedGoalPhase::AwaitingConfirmation {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "guided_goal",
                from: format!("{:?}", self.phase),
                action: "request_revision".to_owned(),
                reason: "revision request requires AwaitingConfirmation phase".to_owned(),
            });
        }
        let trimmed = feedback.into();
        if trimmed.trim().is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "guided-goal revision feedback must not be empty".to_owned(),
            ));
        }
        self.latest_feedback = Some(trimmed.trim().to_owned());
        self.phase = GuidedGoalPhase::Interviewing;
        self.updated_at_unix_ms = now_unix_ms;
        Ok(())
    }

    /// Confirm the proposed draft and activate the goal inside `controller`
    /// (`AwaitingConfirmation -> Committed`).
    pub fn confirm_and_activate(
        &mut self,
        controller: &GoalController,
        session_id: SessionId,
        branch_id: BranchId,
        now_unix_ms: u64,
    ) -> Result<GoalRecord, MiddlewareError> {
        if self.phase != GuidedGoalPhase::AwaitingConfirmation {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "guided_goal",
                from: format!("{:?}", self.phase),
                action: "confirm_and_activate".to_owned(),
                reason: "confirmation requires AwaitingConfirmation phase".to_owned(),
            });
        }
        let Some(draft) = self.draft.as_ref() else {
            return Err(MiddlewareError::InvalidConstraint(
                "cannot confirm guided-goal without a proposed draft".to_owned(),
            ));
        };
        let record = controller.create_goal_with_budget(
            session_id,
            branch_id,
            draft.objective.clone(),
            draft.acceptance_criteria.clone(),
            draft.suggested_budget.clone(),
            now_unix_ms,
        )?;
        self.phase = GuidedGoalPhase::Committed;
        self.updated_at_unix_ms = now_unix_ms;
        Ok(record)
    }

    /// Mark a checkpoint completed once verified during autonomous execution.
    pub fn mark_checkpoint_completed(
        &mut self,
        checkpoint_id: &str,
        now_unix_ms: u64,
    ) -> Result<(), MiddlewareError> {
        if self.phase != GuidedGoalPhase::Committed {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "guided_goal",
                from: format!("{:?}", self.phase),
                action: "mark_checkpoint_completed".to_owned(),
                reason: "checkpoints can only be completed during Committed phase".to_owned(),
            });
        }
        let Some(draft) = self.draft.as_mut() else {
            return Err(MiddlewareError::InvalidConstraint(
                "no guided-goal checkpoints exist".to_owned(),
            ));
        };
        let Some(cp) = draft
            .checkpoints
            .iter_mut()
            .find(|item| item.id == checkpoint_id)
        else {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "guided-goal checkpoint `{checkpoint_id}` not found"
            )));
        };
        cp.completed = true;
        self.updated_at_unix_ms = now_unix_ms;
        Ok(())
    }

    /// Cancel the guided-goal session cleanly.
    pub fn cancel(&mut self, now_unix_ms: u64) {
        self.phase = GuidedGoalPhase::Cancelled;
        self.updated_at_unix_ms = now_unix_ms;
    }

    /// Return `(completed_checkpoints, total_checkpoints)`.
    pub fn checkpoint_progress(&self) -> (usize, usize) {
        let Some(draft) = &self.draft else {
            return (0, 0);
        };
        let completed = draft.checkpoints.iter().filter(|cp| cp.completed).count();
        (completed, draft.checkpoints.len())
    }
}

pub(super) fn escape_xml_text(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
