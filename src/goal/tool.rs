//! [`GoalTool`] implementing [`oms_sdk::Tool`] for declaring goals, milestones, blockers,
//! pauses, resumes, drops, and goal completion.

use std::sync::Arc;

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ContentBlock, MountMode, SchedulingClass, SpeculationClass,
    ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{Clock, SdkError, SystemClock, Tool, ToolExecutionContext};
use serde::{Deserialize, Serialize};

use crate::goal::{GoalController, GoalRecord, budget::format_usd_micros, state::GoalScopedError};

/// Canonical tool identifier for [`GoalTool`].
pub const GOAL_TOOL_ID: &str = "goal";

/// Supported operations on [`GoalTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoalToolOperation {
    Create,
    Get,
    Milestone,
    Blocker,
    Complete,
    Pause,
    Resume,
    Drop,
}

/// Structured input arguments accepted by [`GoalTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalToolInput {
    pub op: GoalToolOperation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
    #[serde(default)]
    pub acceptance_criteria: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default)]
    pub requires_user_input: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_budget: Option<u64>,
}

/// Structured `details_json` payload returned by [`GoalTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalToolDetails {
    pub op: GoalToolOperation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal: Option<GoalRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_wall_clock_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_cost_micros_usd: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_report: Option<String>,
}

/// Slot 3 [`oms_sdk::Tool`] backed by a shared [`GoalController`].
pub struct GoalTool {
    controller: GoalController,
    clock: Arc<dyn Clock>,
}

impl GoalTool {
    /// Create a [`GoalTool`] wired to `controller` using the system wall clock.
    pub fn new(controller: GoalController) -> Self {
        Self {
            controller,
            clock: Arc::new(SystemClock),
        }
    }

    /// Create a [`GoalTool`] with an explicit deterministic [`oms_sdk::Clock`].
    pub fn with_clock(controller: GoalController, clock: Arc<dyn Clock>) -> Self {
        Self { controller, clock }
    }

    /// Borrow the underlying [`GoalController`].
    pub const fn controller(&self) -> &GoalController {
        &self.controller
    }
}

#[async_trait]
impl Tool for GoalTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: GOAL_TOOL_ID.to_owned(),
            description: "Manage the active autonomous Goal Mode lifecycle: create, inspect (get), declare milestones or blockers, pause/resume/drop, or mark the goal complete.".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "required": ["op"],
                "additionalProperties": false,
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["create", "get", "milestone", "blocker", "complete", "pause", "resume", "drop"]
                    },
                    "objective": { "type": "string", "description": "Goal objective (required for op=create)." },
                    "acceptance_criteria": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Verifiable completion criteria (optional for op=create)."
                    },
                    "summary": { "type": "string", "description": "Milestone or completion summary." },
                    "reason": { "type": "string", "description": "Blocker reason (required for op=blocker)." },
                    "requires_user_input": { "type": "boolean", "description": "Whether the blocker requires user intervention." },
                    "token_budget": { "type": "integer", "minimum": 1, "description": "Optional token budget cap for op=create (may only tighten an operator-configured ceiling)." }
                }
            }),
            scheduling_class: SchedulingClass::Write,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![CapabilitySpec::SessionAppend {
                session_scope: None,
            }],
        }
    }

    fn invocation_capabilities(
        &self,
        arguments: &serde_json::Value,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        let op = arguments
            .get("op")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| SdkError::InvalidArgument("goal tool requires string `op`".into()))?;
        if op == "get" {
            Ok(vec![CapabilitySpec::SessionRead {
                session_scope: None,
            }])
        } else {
            Ok(vec![CapabilitySpec::SessionAppend {
                session_scope: None,
            }])
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        _ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        let input: GoalToolInput =
            serde_json::from_value(invocation.arguments_json).map_err(|err| {
                SdkError::InvalidArgument(format!("invalid goal tool arguments: {err}"))
            })?;
        let now_ms = self.clock.now_unix_ms();

        let (goal, cfg, completion_report) = match input.op {
            GoalToolOperation::Create => {
                let objective = input.objective.unwrap_or_default();
                let (created, cfg) = self
                    .controller
                    .create_goal_for_tool(
                        invocation.session_id,
                        invocation.branch_id,
                        &objective,
                        input.acceptance_criteria,
                        input.token_budget,
                        now_ms,
                    )
                    .map_err(map_scoped_error)?;
                (Some(created), cfg, None)
            }
            GoalToolOperation::Get => {
                let (goal, cfg) = self
                    .controller
                    .current_goal_for_scope(invocation.session_id, invocation.branch_id)
                    .map_err(map_scoped_error)?;
                (goal, cfg, None)
            }
            GoalToolOperation::Milestone => {
                let summary = input.summary.unwrap_or_default();
                let (updated, cfg) = self
                    .controller
                    .record_milestone_for_scope(
                        invocation.session_id,
                        invocation.branch_id,
                        &summary,
                        invocation.turn_id,
                        now_ms,
                    )
                    .map_err(map_scoped_error)?;
                (Some(updated), cfg, None)
            }
            GoalToolOperation::Blocker => {
                let reason = input.reason.unwrap_or_default();
                let (updated, cfg) = self
                    .controller
                    .declare_blocker_for_scope(
                        invocation.session_id,
                        invocation.branch_id,
                        &reason,
                        input.requires_user_input,
                        invocation.turn_id,
                        now_ms,
                    )
                    .map_err(map_scoped_error)?;
                (Some(updated), cfg, None)
            }
            GoalToolOperation::Complete => {
                let summary = input
                    .summary
                    .unwrap_or_else(|| "Goal completed.".to_owned());
                let (completed, cfg) = self
                    .controller
                    .complete_goal_for_scope(
                        invocation.session_id,
                        invocation.branch_id,
                        &summary,
                        now_ms,
                    )
                    .map_err(map_scoped_error)?;
                let report = format!(
                    "Goal achieved: {summary} (tokens: {}, elapsed: {} ms, spend: {}).",
                    completed.tokens_used,
                    completed.elapsed_ms,
                    format_usd_micros(completed.cost_micros_usd)
                );
                (Some(completed), cfg, Some(report))
            }
            GoalToolOperation::Pause => {
                let (paused, cfg) = self
                    .controller
                    .pause_goal_for_scope(invocation.session_id, invocation.branch_id, now_ms)
                    .map_err(map_scoped_error)?;
                (Some(paused), cfg, None)
            }
            GoalToolOperation::Resume => {
                let (resumed, cfg) = self
                    .controller
                    .resume_goal_for_scope(invocation.session_id, invocation.branch_id, now_ms)
                    .map_err(map_scoped_error)?;
                (Some(resumed), cfg, None)
            }
            GoalToolOperation::Drop => {
                let (dropped, cfg) = self
                    .controller
                    .drop_goal_for_scope(invocation.session_id, invocation.branch_id, now_ms)
                    .map_err(map_scoped_error)?;
                (Some(dropped), cfg, None)
            }
        };

        let remaining_tokens = goal.as_ref().and_then(|rec| {
            cfg.max_tokens
                .map(|limit| limit.saturating_sub(rec.tokens_used))
        });
        let remaining_wall_clock_ms = goal.as_ref().and_then(|rec| {
            cfg.max_wall_clock_ms
                .map(|limit| limit.saturating_sub(rec.elapsed_ms))
        });
        let remaining_cost_micros_usd = goal.as_ref().and_then(|rec| {
            cfg.max_cost_micros_usd
                .map(|limit| limit.saturating_sub(rec.cost_micros_usd))
        });

        let text = match &goal {
            Some(rec) => {
                let mut rendered = format!(
                    "Goal `{}` [{}]: {} (milestones: {}, blockers: {}, tokens: {}, spend: {})",
                    rec.id,
                    rec.status.as_str(),
                    rec.objective,
                    rec.milestones.len(),
                    rec.blockers.len(),
                    rec.tokens_used,
                    format_usd_micros(rec.cost_micros_usd)
                );
                if let Some(report) = &completion_report {
                    rendered.push_str("\n\n");
                    rendered.push_str(report);
                }
                rendered
            }
            None => "No active goal.".to_owned(),
        };

        let details = GoalToolDetails {
            op: input.op,
            goal,
            remaining_tokens,
            remaining_wall_clock_ms,
            remaining_cost_micros_usd,
            completion_report,
        };
        let details_json = serde_json::to_value(details)
            .map_err(|err| SdkError::Internal(format!("serialize goal tool details: {err}")))?;

        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

fn map_scoped_error(err: GoalScopedError) -> SdkError {
    match err {
        GoalScopedError::ScopeMismatch(msg) | GoalScopedError::BudgetAmplification(msg) => {
            SdkError::CapabilityDenied(msg)
        }
        GoalScopedError::Controller(inner) => SdkError::InvalidArgument(inner.to_string()),
    }
}
