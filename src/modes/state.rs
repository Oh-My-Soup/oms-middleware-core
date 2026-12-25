//! Unified execution-mode + Plan Mode lifecycle state and sandbox write evaluation (`CS-83`).

use oms_contracts::{SchedulingClass, ToolInvocation};

use crate::{
    modes::AgentMode,
    plan_mode::{
        ActivePlanSession, ApprovedPlan, ModelSelectionSnapshot, PlanModeState, PlanProposal,
    },
};

/// State carried across non-active-planning modes so an approved plan and any unrestored
/// `pre_plan_model` (if the caller left Plan Mode via [`super::ModeGateMiddleware::set_mode`])
/// are never silently dropped.
#[derive(Debug, Default)]
pub(super) struct InactivePlanCarry {
    pub(super) approved_plan: Option<Box<ApprovedPlan>>,
    pub(super) pending_pre_plan_model: Option<ModelSelectionSnapshot>,
}

/// Sub-state active while [`AgentMode::Plan`] is enforced (`CS-83`).
#[derive(Debug)]
pub(super) enum ActivePlanPhase {
    /// Read-only Plan Mode without an active writable plan sandbox.
    Bare(InactivePlanCarry),
    /// Actively exploring read-only and drafting `<slug>-plan.md` inside the sandbox.
    Planning(Box<ActivePlanSession>),
    /// Plan proposal submitted and frozen awaiting R16 trusted review.
    AwaitingReview(Box<PlanProposal>),
}

/// Unified execution mode and Plan Mode lifecycle state (`CS-83`).
///
/// Storing the active mode and plan phase inside one enum prevents `AgentMode` and
/// `PlanModeState` from drifting apart and guarantees leaving Plan Mode never loses
/// `pre_plan_model`.
#[derive(Debug)]
pub(super) enum GateExecutionState {
    Normal(InactivePlanCarry),
    Goal(InactivePlanCarry),
    Prewalk {
        checklist_items: usize,
        carry: InactivePlanCarry,
    },
    Plan(ActivePlanPhase),
}

impl GateExecutionState {
    pub(super) fn from_mode(mode: AgentMode, carry: InactivePlanCarry) -> Self {
        match mode {
            AgentMode::Normal => Self::Normal(carry),
            AgentMode::Goal => Self::Goal(carry),
            AgentMode::Prewalk => Self::Prewalk {
                checklist_items: 0,
                carry,
            },
            AgentMode::Plan => Self::Plan(ActivePlanPhase::Bare(carry)),
        }
    }

    pub(super) const fn mode(&self) -> AgentMode {
        match self {
            Self::Normal(_) => AgentMode::Normal,
            Self::Goal(_) => AgentMode::Goal,
            Self::Prewalk { .. } => AgentMode::Prewalk,
            Self::Plan(_) => AgentMode::Plan,
        }
    }

    pub(super) const fn prewalk_checklist_items(&self) -> usize {
        match self {
            Self::Prewalk {
                checklist_items, ..
            } => *checklist_items,
            Self::Normal(_) | Self::Goal(_) | Self::Plan(_) => 0,
        }
    }

    pub(super) fn plan_state_snapshot(&self) -> PlanModeState {
        match self {
            Self::Plan(ActivePlanPhase::Planning(active)) => {
                PlanModeState::Planning(active.clone())
            }
            Self::Plan(ActivePlanPhase::AwaitingReview(proposal)) => {
                PlanModeState::AwaitingReview(proposal.clone())
            }
            Self::Plan(ActivePlanPhase::Bare(carry))
            | Self::Normal(carry)
            | Self::Goal(carry)
            | Self::Prewalk { carry, .. } => match &carry.approved_plan {
                Some(approved) => PlanModeState::Approved(approved.clone()),
                None => PlanModeState::Inactive,
            },
        }
    }

    pub(super) fn take_carry_for_mode_switch(&mut self) -> InactivePlanCarry {
        let placeholder = Self::Normal(InactivePlanCarry::default());
        match std::mem::replace(self, placeholder) {
            Self::Normal(carry)
            | Self::Goal(carry)
            | Self::Prewalk { carry, .. }
            | Self::Plan(ActivePlanPhase::Bare(carry)) => carry,
            Self::Plan(ActivePlanPhase::Planning(active)) => InactivePlanCarry {
                approved_plan: None,
                pending_pre_plan_model: active.pre_plan_model,
            },
            Self::Plan(ActivePlanPhase::AwaitingReview(proposal)) => InactivePlanCarry {
                approved_plan: None,
                pending_pre_plan_model: proposal.session.pre_plan_model,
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
        (GateExecutionState::Plan(phase), SchedulingClass::Write) => {
            evaluate_plan_sandbox_write(phase, invocation)
        }
        (GateExecutionState::Plan(_), SchedulingClass::Read | SchedulingClass::Exec)
        | (
            GateExecutionState::Normal(_)
            | GateExecutionState::Goal(_)
            | GateExecutionState::Prewalk { .. },
            SchedulingClass::Read | SchedulingClass::Write | SchedulingClass::Exec,
        ) => PlanWriteVerdict::NotApplicable,
    }
}

fn evaluate_plan_sandbox_write(
    phase: &ActivePlanPhase,
    invocation: &ToolInvocation,
) -> PlanWriteVerdict {
    match phase {
        ActivePlanPhase::Bare(_) => PlanWriteVerdict::NotApplicable,
        ActivePlanPhase::AwaitingReview(proposal) => PlanWriteVerdict::Denied(format!(
            "Plan mode denies Write tool `{}` while plan `{}` is frozen awaiting trusted review",
            invocation.tool_id,
            proposal.sandbox().file_name()
        )),
        ActivePlanPhase::Planning(active) => {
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
