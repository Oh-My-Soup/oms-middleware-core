//! Progress evaluation, deterministic turn-activity hashing, budget-breach checking,
//! and prompt rendering helpers for [`crate::GoalController`].

use oms_contracts::{CanonicalMessage, ContentBlock, ContentDigest, ToolOutcome};

use crate::goal::{
    GoalRecord,
    budget::{GoalBudgetBreach, GoalBudgetConfig, format_usd_micros},
    guided::escape_xml_text,
};

/// Verdict emitted by a [`GoalProgressEvaluator`] at the end of a continuation turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalProgressVerdict {
    /// Meaningful forward progress occurred; resets the no-progress counter.
    Progressed { reason: String },
    /// No meaningful progress occurred; increments the no-progress circuit breaker.
    NoProgress { reason: String },
    /// Evaluator verified the goal's acceptance criteria are satisfied.
    GoalSatisfied { summary: String },
}

/// Pluggable progress evaluator governing [`crate::GoalController`]'s no-progress circuit breaker.
pub trait GoalProgressEvaluator: Send + Sync {
    fn evaluate_progress(
        &self,
        goal: &GoalRecord,
        turn_messages: &[CanonicalMessage],
        previous_activity_digest: Option<&ContentDigest>,
        current_activity_digest: &ContentDigest,
        milestones_before_turn: usize,
    ) -> GoalProgressVerdict;
}

/// Default deterministic progress evaluator modeled on `oh-my-soup`'s `goalContinuationActivity`.
///
/// Considers a turn to have progressed when either:
/// - A new milestone was declared during the turn, OR
/// - The turn executed at least one tool call/result AND its canonical activity digest differs
///   from the immediately preceding continuation turn's activity digest.
#[derive(Debug, Clone, Default)]
pub struct DigestProgressEvaluator;

impl GoalProgressEvaluator for DigestProgressEvaluator {
    fn evaluate_progress(
        &self,
        goal: &GoalRecord,
        turn_messages: &[CanonicalMessage],
        previous_activity_digest: Option<&ContentDigest>,
        current_activity_digest: &ContentDigest,
        milestones_before_turn: usize,
    ) -> GoalProgressVerdict {
        if goal.milestones.len() > milestones_before_turn {
            return GoalProgressVerdict::Progressed {
                reason: "new goal milestone declared".to_owned(),
            };
        }
        let has_tool_activity = turn_messages.iter().any(|msg| {
            msg.content.iter().any(|block| {
                matches!(
                    block,
                    ContentBlock::ToolCall(_) | ContentBlock::ToolResult(_)
                )
            })
        });
        if !has_tool_activity {
            return GoalProgressVerdict::NoProgress {
                reason: "turn produced no tool activity or new milestone".to_owned(),
            };
        }
        if previous_activity_digest.is_some_and(|prev| prev == current_activity_digest) {
            return GoalProgressVerdict::NoProgress {
                reason: "repeated identical tool activity across consecutive turns".to_owned(),
            };
        }
        GoalProgressVerdict::Progressed {
            reason: "distinct tool execution progress observed".to_owned(),
        }
    }
}

/// Compute a deterministic SHA-256 digest of a turn's tool calls and tool outcomes
/// (faithful to `oh-my-soup`'s `goalContinuationActivity`).
pub fn compute_turn_activity_digest(messages: &[CanonicalMessage]) -> ContentDigest {
    let mut records: Vec<serde_json::Value> = Vec::new();
    for msg in messages {
        for block in &msg.content {
            match block {
                ContentBlock::ToolCall(spec) => {
                    records.push(serde_json::json!([
                        "call",
                        spec.tool_name,
                        spec.arguments_json
                    ]));
                }
                ContentBlock::ToolResult(res) => {
                    let is_err = match &res.outcome {
                        ToolOutcome::Completed { output } => output.is_error,
                        ToolOutcome::Failed { .. }
                        | ToolOutcome::Denied { .. }
                        | ToolOutcome::Cancelled { .. }
                        | ToolOutcome::OutcomeUnknown { .. } => true,
                    };
                    records.push(serde_json::json!([
                        "result",
                        res.tool_name,
                        res.outcome,
                        is_err
                    ]));
                }
                _ => {}
            }
        }
    }
    let bytes = serde_json::to_vec(&records).unwrap_or_default();
    ContentDigest::sha256_of(&bytes)
}

pub(super) fn check_budget_breach(
    goal: &GoalRecord,
    budget: &GoalBudgetConfig,
) -> Option<GoalBudgetBreach> {
    if let Some(max_tokens) = budget.max_tokens {
        if goal.tokens_used >= max_tokens {
            return Some(GoalBudgetBreach::TokenBudgetExceeded {
                used: goal.tokens_used,
                limit: max_tokens,
            });
        }
    }
    if let Some(max_wall_ms) = budget.max_wall_clock_ms {
        if goal.elapsed_ms >= max_wall_ms {
            return Some(GoalBudgetBreach::WallClockExceeded {
                elapsed_ms: goal.elapsed_ms,
                limit_ms: max_wall_ms,
            });
        }
    }
    if let Some(max_cost) = budget.max_cost_micros_usd {
        if goal.cost_micros_usd >= max_cost {
            return Some(GoalBudgetBreach::CostCapExceeded {
                spent_micros_usd: goal.cost_micros_usd,
                max_micros_usd: max_cost,
            });
        }
    }
    if goal.continuation_turns >= budget.max_continuation_turns {
        return Some(GoalBudgetBreach::ContinuationTurnCapExceeded {
            turns: goal.continuation_turns,
            max_turns: budget.max_continuation_turns,
        });
    }
    None
}

pub(super) fn render_active_goal_prompt(goal: &GoalRecord, budget: &GoalBudgetConfig) -> String {
    let mut text = format!(
        "Goal Mode Active (`{}`):\n<objective>\n{}\n</objective>",
        goal.id,
        escape_xml_text(&goal.objective)
    );
    if !goal.acceptance_criteria.is_empty() {
        text.push_str("\nAcceptance criteria:");
        for criterion in &goal.acceptance_criteria {
            text.push_str("\n- ");
            text.push_str(&escape_xml_text(criterion));
        }
    }
    if let Some(limit) = budget.max_tokens {
        text.push_str("\nToken budget: ");
        text.push_str(&goal.tokens_used.to_string());
        text.push('/');
        text.push_str(&limit.to_string());
    }
    if let Some(max_cost) = budget.max_cost_micros_usd {
        text.push_str("\nCost budget: ");
        text.push_str(&format_usd_micros(goal.cost_micros_usd));
        text.push('/');
        text.push_str(&format_usd_micros(max_cost));
    }
    text.push_str(
        "\nUse the `goal` tool to record milestones (`op=milestone`), declare blockers (`op=blocker`), or mark complete (`op=complete`) once verified.",
    );
    text
}

pub(super) fn render_continuation_prompt(goal: &GoalRecord, budget: &GoalBudgetConfig) -> String {
    format!(
        "Continue working autonomously toward goal `{}` (turn {}/{}): <objective>{}</objective>. Record concrete milestones via `goal` (`op=milestone`), declare blockers via `op=blocker`, or call `op=complete` once all verification criteria pass.",
        goal.id,
        goal.continuation_turns.saturating_add(1),
        budget.max_continuation_turns,
        escape_xml_text(&goal.objective)
    )
}

pub(super) fn render_budget_limit_prompt(goal: &GoalRecord, breach: &GoalBudgetBreach) -> String {
    format!(
        "{} Autonomous continuation for goal `{}` has stopped. Summarize completed milestones ({}), remaining work, and next steps clearly for the user.",
        breach.describe(),
        goal.id,
        goal.milestones.len()
    )
}
