//! Unified execution-mode + Plan Mode lifecycle state and sandbox write evaluation (`CS-83`).

use oms_contracts::{SchedulingClass, ToolInvocation};

use crate::{
    modes::AgentMode,
    plan_mode::{ModelSelectionSnapshot, PlanModeState},
};

/// State carried across non-active-planning modes so an approved plan and any unrestored
/// `pre_plan_model` (if the caller left Plan Mode via [`super::ModeGateMiddleware::set_mode`])
/// are never silently dropped. `active_plan_model` identifies the model on which that pending
/// restore remains valid.
#[derive(Debug, Default)]
pub(super) struct InactivePlanCarry {
    pub(super) plan: PlanModeState,
    pub(super) pending_pre_plan_model: Option<ModelSelectionSnapshot>,
    pub(super) active_plan_model: Option<String>,
}

/// Unified execution mode and Plan Mode lifecycle state (`CS-83`).
///
/// Embeds [`PlanModeState`] directly so read-only queries borrow without cloning plan payloads
/// and lifecycle transitions invoke [`PlanModeState`] methods in place.
#[derive(Debug)]
pub(super) enum GateExecutionState {
    Normal(InactivePlanCarry),
    Goal(InactivePlanCarry),
    Prewalk {
        checklist_items: usize,
        carry: InactivePlanCarry,
    },
    Plan {
        plan: PlanModeState,
        prewalk_checklist_items: usize,
        pending_pre_plan_model: Option<ModelSelectionSnapshot>,
        active_plan_model: Option<String>,
    },
}

impl GateExecutionState {
    pub(super) fn from_mode(
        mode: AgentMode,
        prewalk_checklist_items: usize,
        carry: InactivePlanCarry,
    ) -> Self {
        match mode {
            AgentMode::Normal => Self::Normal(carry),
            AgentMode::Goal => Self::Goal(carry),
            AgentMode::Prewalk => Self::Prewalk {
                checklist_items: prewalk_checklist_items,
                carry,
            },
            AgentMode::Plan => Self::Plan {
                plan: carry.plan,
                prewalk_checklist_items,
                pending_pre_plan_model: carry.pending_pre_plan_model,
                active_plan_model: carry.active_plan_model,
            },
        }
    }

    pub(super) const fn mode(&self) -> AgentMode {
        match self {
            Self::Normal(_) => AgentMode::Normal,
            Self::Goal(_) => AgentMode::Goal,
            Self::Prewalk { .. } => AgentMode::Prewalk,
            Self::Plan { .. } => AgentMode::Plan,
        }
    }

    pub(super) const fn prewalk_checklist_items(&self) -> usize {
        match self {
            Self::Prewalk {
                checklist_items, ..
            } => *checklist_items,
            Self::Normal(_) | Self::Goal(_) | Self::Plan { .. } => 0,
        }
    }

    pub(super) const fn saved_prewalk_checklist_items(&self) -> usize {
        match self {
            Self::Plan {
                prewalk_checklist_items,
                ..
            } => *prewalk_checklist_items,
            Self::Prewalk {
                checklist_items, ..
            } => *checklist_items,
            Self::Normal(_) | Self::Goal(_) => 0,
        }
    }

    pub(super) const fn plan_state(&self) -> &PlanModeState {
        match self {
            Self::Normal(carry) | Self::Goal(carry) | Self::Prewalk { carry, .. } => &carry.plan,
            Self::Plan { plan, .. } => plan,
        }
    }

    pub(super) fn plan_state_mut(&mut self) -> &mut PlanModeState {
        match self {
            Self::Normal(carry) | Self::Goal(carry) | Self::Prewalk { carry, .. } => {
                &mut carry.plan
            }
            Self::Plan { plan, .. } => plan,
        }
    }

    pub(super) const fn pending_pre_plan_model(&self) -> Option<&ModelSelectionSnapshot> {
        match self {
            Self::Normal(carry) | Self::Goal(carry) | Self::Prewalk { carry, .. } => {
                carry.pending_pre_plan_model.as_ref()
            }
            Self::Plan {
                pending_pre_plan_model,
                ..
            } => pending_pre_plan_model.as_ref(),
        }
    }

    pub(super) fn active_plan_model(&self) -> Option<&str> {
        match self {
            Self::Normal(carry) | Self::Goal(carry) | Self::Prewalk { carry, .. } => {
                carry.active_plan_model.as_deref()
            }
            Self::Plan {
                active_plan_model, ..
            } => active_plan_model.as_deref(),
        }
    }

    pub(super) fn set_active_plan_model(&mut self, model: Option<String>) {
        match self {
            Self::Normal(carry) | Self::Goal(carry) | Self::Prewalk { carry, .. } => {
                carry.active_plan_model = model;
            }
            Self::Plan {
                active_plan_model, ..
            } => *active_plan_model = model,
        }
    }

    pub(super) fn take_pending_pre_plan_model(&mut self) -> Option<ModelSelectionSnapshot> {
        match self {
            Self::Normal(carry) | Self::Goal(carry) | Self::Prewalk { carry, .. } => {
                carry.pending_pre_plan_model.take()
            }
            Self::Plan {
                pending_pre_plan_model,
                ..
            } => pending_pre_plan_model.take(),
        }
    }

    pub(super) fn take_carry_for_mode_switch(&mut self) -> InactivePlanCarry {
        let placeholder = Self::Normal(InactivePlanCarry::default());
        match std::mem::replace(self, placeholder) {
            Self::Normal(carry) | Self::Goal(carry) | Self::Prewalk { carry, .. } => carry,
            Self::Plan {
                plan,
                pending_pre_plan_model,
                active_plan_model,
                ..
            } => match plan {
                PlanModeState::Planning(active) => InactivePlanCarry {
                    plan: PlanModeState::Inactive,
                    pending_pre_plan_model: active.pre_plan_model.or(pending_pre_plan_model),
                    active_plan_model,
                },
                PlanModeState::AwaitingReview(proposal) => InactivePlanCarry {
                    plan: PlanModeState::Inactive,
                    pending_pre_plan_model: proposal
                        .session
                        .pre_plan_model
                        .or(pending_pre_plan_model),
                    active_plan_model,
                },
                PlanModeState::Inactive | PlanModeState::Approved(_) => InactivePlanCarry {
                    plan,
                    pending_pre_plan_model,
                    active_plan_model,
                },
            },
        }
    }
}

pub(super) enum PlanWriteVerdict {
    NotApplicable,
    AllowedUnchanged,
    Denied(String),
}

pub(super) fn evaluate_plan_write_for_state(
    execution: &GateExecutionState,
    class: SchedulingClass,
    invocation: &ToolInvocation,
) -> PlanWriteVerdict {
    match (execution, class) {
        (GateExecutionState::Plan { plan, .. }, SchedulingClass::Write) => {
            evaluate_plan_sandbox_write(plan, invocation)
        }
        (GateExecutionState::Plan { .. }, SchedulingClass::Read | SchedulingClass::Exec)
        | (
            GateExecutionState::Normal(_)
            | GateExecutionState::Goal(_)
            | GateExecutionState::Prewalk { .. },
            SchedulingClass::Read | SchedulingClass::Write | SchedulingClass::Exec,
        ) => PlanWriteVerdict::NotApplicable,
    }
}

fn evaluate_plan_sandbox_write(
    plan: &PlanModeState,
    invocation: &ToolInvocation,
) -> PlanWriteVerdict {
    match plan {
        PlanModeState::Inactive | PlanModeState::Approved(_) => PlanWriteVerdict::NotApplicable,
        PlanModeState::AwaitingReview(proposal) => PlanWriteVerdict::Denied(format!(
            "Plan mode denies Write tool `{}` while plan `{}` is frozen awaiting trusted review",
            invocation.tool_id,
            proposal.sandbox().file_name()
        )),
        PlanModeState::Planning(active) => {
            if invocation.session_id != active.session_id
                || invocation.branch_id != active.branch_id
            {
                return PlanWriteVerdict::Denied(format!(
                    "Plan mode denies Write tool `{}`: invocation session/branch does not match active plan sandbox",
                    invocation.tool_id
                ));
            }
            match active.sandbox.permits_write_invocation(invocation) {
                Ok(_canonical_target) => PlanWriteVerdict::AllowedUnchanged,
                Err(err) => PlanWriteVerdict::Denied(format!(
                    "Plan mode workspace is read-only; denied Write tool `{}`: {err}",
                    invocation.tool_id
                )),
            }
        }
    }
}
