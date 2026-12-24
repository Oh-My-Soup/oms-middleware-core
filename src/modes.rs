//! Execution mode gate middleware (`ModeGateMiddleware`, implementing [`oms_sdk::Middleware`])
//! supporting `AgentMode::{Normal, Plan, Goal, Prewalk}` (RFC-0001 §4.4 Slot 5, R6, R15).
//!
//! # Guarantees
//! - **`AgentMode::Plan`**: denies ANY `SchedulingClass::Write | SchedulingClass::Exec` tool
//!   invocation via [`MiddlewareProposal::DenyEffect`] while permitting `SchedulingClass::Read`.
//!   Unregistered tools fail closed as `Exec` in `Plan` mode!
//! - **`AgentMode::Prewalk`**: permits read-only exploration, blocks mutations until a plan
//!   checklist is recorded, and tracks a deterministic [`PrewalkTransitionSignal`] once the
//!   plan checklist exists.
//! - **`AgentMode::Normal` / `AgentMode::Goal`**: permits authorized invocations while
//!   contributing mode guidance to `PromptPlanner`.

use std::{collections::BTreeMap, sync::RwLock};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalDecision, BlobRef, BranchId, ContentDigest, ExecutionContextScope, MiddlewareProposal,
    ModuleIdentity, PromptContribution, PromptRegion, SchedulingClass, SessionId, ToolDescriptor,
    ToolInvocation, TrustClass,
};
use oms_sdk::{Middleware, SdkError, TrustedApprovalChannel};
use serde::{Deserialize, Serialize};

use crate::{
    error::MiddlewareError,
    plan_mode::{
        ActivePlanSession, ApprovePlanOutcome, ApprovedPlanHandoff, EnterPlanModeOutcome,
        EnterPlanModeRequest, ExitPlanModeOutcome, ModelSelectionSnapshot, PlanApprovalEpochs,
        PlanCompactionProtection, PlanModeSettings, PlanModeState, PlanModelTransition,
        PlanProposal, PlanReviewOutcome, ResolvedPlanModel, SubmitPlanProposalRequest,
    },
    tool_class::{capability_scheduling_class, classify_tool_invocation, max_scheduling_class},
};

/// Active agent execution mode enforced by [`ModeGateMiddleware`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentMode {
    /// Standard interactive execution mode (all authorized scheduling classes permitted).
    #[default]
    Normal,
    /// Read-only planning mode (`Write` and `Exec` denied; `Read` permitted).
    Plan,
    /// Autonomous goal-oriented execution mode.
    Goal,
    /// Pre-execution reconnaissance mode awaiting a structured plan checklist before transitioning.
    Prewalk,
}

/// Transition readiness signal tracked while in [`AgentMode::Prewalk`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewalkTransitionSignal {
    pub checklist_present: bool,
    pub checklist_item_count: usize,
    pub ready_to_transition: bool,
    pub suggested_next_mode: AgentMode,
}

#[derive(Debug)]
struct ModeGateState {
    mode: AgentMode,
    prewalk_checklist_items: usize,
    prewalk_target_mode: AgentMode,
    tool_classes: BTreeMap<String, SchedulingClass>,
    plan_settings: PlanModeSettings,
    plan_state: PlanModeState,
}

/// Slot 5 [`Middleware`] enforcing [`AgentMode`] tool gating and `Prewalk` checklist transitions.
pub struct ModeGateMiddleware {
    middleware_id: String,
    module_identity: ModuleIdentity,
    state: RwLock<ModeGateState>,
}

impl ModeGateMiddleware {
    /// Create a [`ModeGateMiddleware`] starting in `initial_mode` with standard well-known
    /// tool scheduling classifications pre-registered.
    pub fn new(initial_mode: AgentMode, module_identity: ModuleIdentity) -> Self {
        Self::with_plan_settings(initial_mode, module_identity, PlanModeSettings::default())
    }

    /// Create a [`ModeGateMiddleware`] with explicit [`PlanModeSettings`].
    pub fn with_plan_settings(
        initial_mode: AgentMode,
        module_identity: ModuleIdentity,
        plan_settings: PlanModeSettings,
    ) -> Self {
        let mut tool_classes = BTreeMap::new();
        // Common read-only tools.
        for read_tool in [
            "read_file",
            "list_dir",
            "grep",
            "find",
            "search",
            "glob",
            "read",
            "inspect",
        ] {
            tool_classes.insert(read_tool.to_owned(), SchedulingClass::Read);
        }
        // Common write tools.
        for write_tool in [
            "write_file",
            "edit_file",
            "patch_file",
            "delete_file",
            "write",
            "edit",
        ] {
            tool_classes.insert(write_tool.to_owned(), SchedulingClass::Write);
        }
        // Common exec tools.
        for exec_tool in ["shell", "bash", "exec", "run_command"] {
            tool_classes.insert(exec_tool.to_owned(), SchedulingClass::Exec);
        }

        Self {
            middleware_id: "oms/middleware-core/mode-gate".to_owned(),
            module_identity,
            state: RwLock::new(ModeGateState {
                mode: initial_mode,
                prewalk_checklist_items: 0,
                prewalk_target_mode: AgentMode::Normal,
                tool_classes,
                plan_settings,
                plan_state: PlanModeState::Inactive,
            }),
        }
    }

    /// Return the currently active [`AgentMode`].
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn mode(&self) -> AgentMode {
        self.state.read().expect("mode gate lock not poisoned").mode
    }

    /// Transition explicitly to `new_mode`.
    ///
    /// Leaving [`AgentMode::Plan`] clears any unapproved `Planning`/`AwaitingReview` sandbox
    /// state back to [`PlanModeState::Inactive`] while preserving an already-[`PlanModeState::Approved`] plan.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn set_mode(&self, new_mode: AgentMode) {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        guard.mode = new_mode;
        if new_mode == AgentMode::Prewalk {
            guard.prewalk_checklist_items = 0;
        }
        if new_mode != AgentMode::Plan
            && matches!(
                guard.plan_state,
                PlanModeState::Planning(_) | PlanModeState::AwaitingReview(_)
            )
        {
            guard.plan_state = PlanModeState::Inactive;
        }
    }

    /// Return a snapshot of the configured [`PlanModeSettings`].
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn plan_settings(&self) -> PlanModeSettings {
        self.state
            .read()
            .expect("mode gate lock not poisoned")
            .plan_settings
            .clone()
    }

    /// Replace the active [`PlanModeSettings`].
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn set_plan_settings(&self, settings: PlanModeSettings) {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        guard.plan_settings = settings;
    }

    /// Return a snapshot of the current [`PlanModeState`].
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn plan_state(&self) -> PlanModeState {
        self.state
            .read()
            .expect("mode gate lock not poisoned")
            .plan_state
            .clone()
    }

    /// Enter Plan Mode (`Inactive | Approved -> Planning`), switching [`AgentMode`] to
    /// [`AgentMode::Plan`] and enabling the exact-file writable plan sandbox exception.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn enter_plan_mode(
        &self,
        mut request: EnterPlanModeRequest,
    ) -> Result<EnterPlanModeOutcome, MiddlewareError> {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        if request.previous_mode == AgentMode::Plan && guard.mode != AgentMode::Plan {
            request.previous_mode = guard.mode;
        }
        let settings = guard.plan_settings.clone();
        let outcome = guard.plan_state.enter_plan_mode(request, &settings)?;
        guard.mode = AgentMode::Plan;
        Ok(outcome)
    }

    /// Submit a drafted plan for R16 trusted review (`Planning -> AwaitingReview`).
    ///
    /// Freezes the active plan file (all writes denied) until a trusted reviewer approves or
    /// rejects the proposal.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn submit_plan_proposal(
        &self,
        request: SubmitPlanProposalRequest,
    ) -> Result<PlanProposal, MiddlewareError> {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        guard.plan_state.submit_plan_proposal(request)
    }

    /// Approve the pending plan proposal from a verified R16 [`ApprovalDecision`]
    /// (`AwaitingReview -> Approved`), restoring the pre-plan [`AgentMode`] and computing
    /// model-restoration + optional autosave payloads.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn approve_plan(
        &self,
        decision: &ApprovalDecision,
        live_epochs: PlanApprovalEpochs,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> Result<ApprovePlanOutcome, MiddlewareError> {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        let settings = guard.plan_settings.clone();
        let outcome = guard.plan_state.approve_plan(
            decision,
            live_epochs,
            &settings,
            current_model,
            is_streaming,
        )?;
        guard.mode = outcome.restored_mode;
        Ok(outcome)
    }

    /// Reject the pending plan proposal with reviewer feedback (`AwaitingReview -> Planning`),
    /// re-enabling exact-file writes to the active plan sandbox for revisions.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn reject_plan_with_feedback(
        &self,
        feedback: impl Into<String>,
    ) -> Result<ActivePlanSession, MiddlewareError> {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        let session = guard.plan_state.reject_plan_with_feedback(feedback)?;
        guard.mode = AgentMode::Plan;
        Ok(session)
    }

    /// Apply a verified R16 [`ApprovalDecision`] to the pending proposal (`Approved` /
    /// `RevisionRequested` / `Cancelled`) and update [`AgentMode`] atomically.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn apply_trusted_review_decision(
        &self,
        decision: &ApprovalDecision,
        live_epochs: PlanApprovalEpochs,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> Result<PlanReviewOutcome, MiddlewareError> {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        let settings = guard.plan_settings.clone();
        let outcome = guard.plan_state.apply_trusted_review_decision(
            decision,
            live_epochs,
            &settings,
            current_model,
            is_streaming,
        )?;
        match &outcome {
            PlanReviewOutcome::Approved(approved) => guard.mode = approved.restored_mode,
            PlanReviewOutcome::RevisionRequested(_) => guard.mode = AgentMode::Plan,
            PlanReviewOutcome::Cancelled(exit) => guard.mode = exit.restored_mode,
        }
        Ok(outcome)
    }

    /// Request interactive user review strictly over an R16 [`TrustedApprovalChannel`].
    ///
    /// Releases the internal state lock before awaiting `channel.request_approval(...)` and
    /// re-verifies that the pending `proposal_id` has not changed before committing the
    /// transition (TOCTOU-free).
    pub async fn review_plan_via_trusted_channel(
        &self,
        channel: &dyn TrustedApprovalChannel,
        live_epochs: PlanApprovalEpochs,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> Result<PlanReviewOutcome, MiddlewareError> {
        let (proposal_id, approval_request) = {
            let guard = self.state.read().map_err(|_| {
                MiddlewareError::InvalidConstraint("mode gate lock poisoned".into())
            })?;
            let PlanModeState::AwaitingReview(proposal) = &guard.plan_state else {
                return Err(MiddlewareError::InvalidPlanTransition {
                    from: guard.plan_state.state_name().to_owned(),
                    action: "review_plan_via_trusted_channel".to_owned(),
                    reason: "trusted review requires `awaiting_review` state".to_owned(),
                });
            };
            (proposal.proposal_id.clone(), proposal.approval_request())
        };

        let decision = channel
            .request_approval(approval_request)
            .await
            .map_err(|err| MiddlewareError::PlanApprovalRejected {
                reason: format!("trusted approval channel error: {err}"),
            })?;

        let mut guard = self
            .state
            .write()
            .map_err(|_| MiddlewareError::InvalidConstraint("mode gate lock poisoned".into()))?;
        match &guard.plan_state {
            PlanModeState::AwaitingReview(pending) if pending.proposal_id == proposal_id => {}
            other => {
                return Err(MiddlewareError::PlanApprovalRejected {
                    reason: format!(
                        "pending plan proposal changed while awaiting trusted review (current state: `{}`)",
                        other.state_name()
                    ),
                });
            }
        }
        let settings = guard.plan_settings.clone();
        let outcome = guard.plan_state.apply_trusted_review_decision(
            &decision,
            live_epochs,
            &settings,
            current_model,
            is_streaming,
        )?;
        match &outcome {
            PlanReviewOutcome::Approved(approved) => guard.mode = approved.restored_mode,
            PlanReviewOutcome::RevisionRequested(_) => guard.mode = AgentMode::Plan,
            PlanReviewOutcome::Cancelled(exit) => guard.mode = exit.restored_mode,
        }
        Ok(outcome)
    }

    /// Exit Plan Mode to [`PlanModeState::Inactive`], restoring the pre-plan [`AgentMode`]
    /// and returning the deterministic exit [`PlanModelTransition`].
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn exit_plan_mode(
        &self,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> ExitPlanModeOutcome {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        let settings = guard.plan_settings.clone();
        let outcome = guard
            .plan_state
            .exit_plan_mode(&settings, current_model, is_streaming);
        if guard.mode == AgentMode::Plan {
            guard.mode = outcome.restored_mode;
        }
        outcome
    }

    /// Reconcile the active model when the `plan` role is reassigned mid-planning.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn reconcile_plan_model(
        &self,
        current_model: Option<&ModelSelectionSnapshot>,
        resolved_plan_model: Option<&ResolvedPlanModel>,
        is_streaming: bool,
    ) -> PlanModelTransition {
        let guard = self.state.read().expect("mode gate lock not poisoned");
        guard.plan_state.reconcile_plan_model(
            current_model,
            resolved_plan_model,
            &guard.plan_settings,
            is_streaming,
        )
    }

    /// Return canonical plan paths protected across compaction (`local://PLAN.md`,
    /// `local://<slug>-plan.md`, and optional `.oms/plans/<slug>.md`).
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn protected_plan_paths(&self) -> Vec<String> {
        self.state
            .read()
            .expect("mode gate lock not poisoned")
            .plan_state
            .protected_plan_paths()
    }

    /// Return [`PlanCompactionProtection`] metadata derived from the current [`PlanModeState`].
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn plan_compaction_protection(&self) -> PlanCompactionProtection {
        self.state
            .read()
            .expect("mode gate lock not poisoned")
            .plan_state
            .compaction_protection()
    }

    /// Return an [`ApprovedPlanHandoff`] ONLY when the current state is [`PlanModeState::Approved`].
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn approved_plan_handoff(&self) -> Option<ApprovedPlanHandoff> {
        self.state
            .read()
            .expect("mode gate lock not poisoned")
            .plan_state
            .approved_handoff()
    }

    /// Configure the suggested next mode once `Prewalk` sees a checklist (defaults to `Normal`).
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn set_prewalk_target_mode(&self, target: AgentMode) {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        guard.prewalk_target_mode = target;
    }

    /// Register a tool's effective [`SchedulingClass`] from its [`ToolDescriptor`].
    ///
    /// Upgrades the declared `scheduling_class` when `required_capabilities` include mutating,
    /// process-spawn (including explicit `allowed_program_handles`), network, secret, or non-read
    /// delegation capabilities.
    pub fn register_tool_descriptor(&self, descriptor: &ToolDescriptor) {
        let mut effective = descriptor.scheduling_class;
        for capability in &descriptor.required_capabilities {
            effective = max_scheduling_class(effective, capability_scheduling_class(capability));
        }
        self.register_tool_class(&descriptor.tool_id, effective);
    }

    /// Register a `tool_id -> SchedulingClass` mapping for mode-gate evaluation.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn register_tool_class(&self, tool_id: impl Into<String>, class: SchedulingClass) {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        guard.tool_classes.insert(tool_id.into(), class);
    }

    /// Record that a structured plan checklist with `item_count` items now exists.
    ///
    /// Returns the updated [`PrewalkTransitionSignal`].
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn record_plan_checklist(&self, item_count: usize) -> PrewalkTransitionSignal {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        guard.prewalk_checklist_items = item_count;
        let checklist_present = item_count > 0;
        PrewalkTransitionSignal {
            checklist_present,
            checklist_item_count: item_count,
            ready_to_transition: guard.mode == AgentMode::Prewalk && checklist_present,
            suggested_next_mode: guard.prewalk_target_mode,
        }
    }

    /// Inspect current [`PrewalkTransitionSignal`] state.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn prewalk_signal(&self) -> PrewalkTransitionSignal {
        let guard = self.state.read().expect("mode gate lock not poisoned");
        let checklist_present = guard.prewalk_checklist_items > 0;
        PrewalkTransitionSignal {
            checklist_present,
            checklist_item_count: guard.prewalk_checklist_items,
            ready_to_transition: guard.mode == AgentMode::Prewalk && checklist_present,
            suggested_next_mode: guard.prewalk_target_mode,
        }
    }

    /// If currently in [`AgentMode::Prewalk`] and a plan checklist exists, transition to the
    /// configured target mode and return `Some(new_mode)`. Otherwise returns `None`.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn apply_prewalk_transition(&self) -> Option<AgentMode> {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        if guard.mode == AgentMode::Prewalk && guard.prewalk_checklist_items > 0 {
            let next = guard.prewalk_target_mode;
            guard.mode = next;
            Some(next)
        } else {
            None
        }
    }

    fn classify_invocation_locked(
        state: &ModeGateState,
        invocation: &ToolInvocation,
    ) -> SchedulingClass {
        classify_tool_invocation(&state.tool_classes, invocation)
    }
}

#[async_trait]
impl Middleware for ModeGateMiddleware {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        let (mode, class, signal, plan_write_verdict) = {
            let guard = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("mode gate lock poisoned".into()))?;
            let mode = guard.mode;
            let class = Self::classify_invocation_locked(&guard, invocation);
            let checklist_present = guard.prewalk_checklist_items > 0;
            let signal = PrewalkTransitionSignal {
                checklist_present,
                checklist_item_count: guard.prewalk_checklist_items,
                ready_to_transition: mode == AgentMode::Prewalk && checklist_present,
                suggested_next_mode: guard.prewalk_target_mode,
            };
            let plan_write_verdict = if mode == AgentMode::Plan && class == SchedulingClass::Write {
                evaluate_plan_sandbox_write(&guard.plan_state, invocation)
            } else {
                PlanWriteVerdict::NotApplicable
            };
            (mode, class, signal, plan_write_verdict)
        };

        match mode {
            AgentMode::Plan => match class {
                SchedulingClass::Read => Ok(MiddlewareProposal::AllowUnchanged),
                SchedulingClass::Write => match plan_write_verdict {
                    PlanWriteVerdict::AllowedUnchanged => Ok(MiddlewareProposal::AllowUnchanged),
                    PlanWriteVerdict::RewriteArguments {
                        new_arguments_json,
                        reason,
                    } => Ok(MiddlewareProposal::RewriteToolArguments {
                        new_arguments_json,
                        reason,
                    }),
                    PlanWriteVerdict::Denied(reason) => Ok(MiddlewareProposal::DenyEffect {
                        reason,
                        hard_denial: true,
                    }),
                    PlanWriteVerdict::NotApplicable => Ok(MiddlewareProposal::DenyEffect {
                        reason: format!(
                            "Plan mode denies {:?} tool `{}` (only SchedulingClass::Read is permitted)",
                            class, invocation.tool_id
                        ),
                        hard_denial: true,
                    }),
                },
                SchedulingClass::Exec => Ok(MiddlewareProposal::DenyEffect {
                    reason: format!(
                        "Plan mode denies {:?} tool `{}` (only SchedulingClass::Read is permitted)",
                        class, invocation.tool_id
                    ),
                    hard_denial: true,
                }),
            },
            AgentMode::Prewalk => match class {
                SchedulingClass::Read => Ok(MiddlewareProposal::AllowUnchanged),
                SchedulingClass::Write | SchedulingClass::Exec => {
                    if signal.ready_to_transition {
                        Ok(MiddlewareProposal::DenyEffect {
                            reason: format!(
                                "Prewalk checklist is ready ({} items); transition from Prewalk to {:?} before running {:?} tool `{}`",
                                signal.checklist_item_count,
                                signal.suggested_next_mode,
                                class,
                                invocation.tool_id
                            ),
                            hard_denial: false,
                        })
                    } else {
                        Ok(MiddlewareProposal::DenyEffect {
                            reason: format!(
                                "Prewalk mode denies {:?} tool `{}` until a plan checklist exists",
                                class, invocation.tool_id
                            ),
                            hard_denial: true,
                        })
                    }
                }
            },
            AgentMode::Normal | AgentMode::Goal => Ok(MiddlewareProposal::AllowUnchanged),
        }
    }

    async fn contribute_prompt(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let (mode, signal, plan_state) = {
            let guard = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("mode gate lock poisoned".into()))?;
            let mode = guard.mode;
            let checklist_present = guard.prewalk_checklist_items > 0;
            let signal = PrewalkTransitionSignal {
                checklist_present,
                checklist_item_count: guard.prewalk_checklist_items,
                ready_to_transition: mode == AgentMode::Prewalk && checklist_present,
                suggested_next_mode: guard.prewalk_target_mode,
            };
            (mode, signal, guard.plan_state.clone())
        };

        let mut contributions = Vec::new();

        let mode_prompt = match mode {
            AgentMode::Normal => None,
            AgentMode::Plan => match &plan_state {
                PlanModeState::Planning(active)
                    if active.session_id == session_id && active.branch_id == branch_id =>
                {
                    let mut text = format!(
                        "Active mode: PLAN. The workspace is strictly read-only. You may write ONLY to the active session plan file `{}`.",
                        active.sandbox.local_url()
                    );
                    if let Some(feedback) = &active.latest_feedback {
                        text.push_str(" Reviewer feedback to address: ");
                        text.push_str(feedback);
                    }
                    Some(("plan-sandbox", text))
                }
                PlanModeState::AwaitingReview(proposal)
                    if proposal.session_id == session_id && proposal.branch_id == branch_id =>
                {
                    Some((
                        "plan-awaiting-review",
                        format!(
                            "Active mode: PLAN (awaiting review). Plan `{}` ({}) is frozen awaiting trusted user approval; all writes and exec tools are denied.",
                            proposal.title,
                            proposal.sandbox.local_url()
                        ),
                    ))
                }
                _ => Some((
                    "plan",
                    "Active mode: PLAN. Only read-only exploration tools are permitted; write and exec tools are denied."
                        .to_owned(),
                )),
            },
            AgentMode::Goal => Some((
                "goal",
                "Active mode: GOAL. Execute autonomously until the user's goal and verification criteria are fully satisfied."
                    .to_owned(),
            )),
            AgentMode::Prewalk => {
                if signal.ready_to_transition {
                    Some((
                        "prewalk-ready",
                        format!(
                            "Active mode: PREWALK (checklist ready: {} items; ready to transition to {:?}).",
                            signal.checklist_item_count, signal.suggested_next_mode
                        ),
                    ))
                } else {
                    Some((
                        "prewalk",
                        "Active mode: PREWALK. Explore read-only and create a plan checklist before mutating state."
                            .to_owned(),
                    ))
                }
            }
        };

        if let Some((id_suffix, text)) = mode_prompt {
            let digest = ContentDigest::sha256_of(text.as_bytes());
            #[expect(
                clippy::string_slice,
                reason = "a SHA-256 hex digest is 64 ASCII bytes"
            )]
            let blob = BlobRef::new(format!("blob:mode:{id_suffix}:{}", &digest.as_hex()[..16]))?;

            contributions.push(PromptContribution {
                module_identity: self.module_identity.clone(),
                contribution_id: format!("mode-gate-{id_suffix}"),
                placement: PromptRegion::SystemInstructions,
                trust_class: TrustClass::TrustedStatic,
                priority: 100,
                scope: scope.clone(),
                content_ref: blob,
                estimated_cost: (text.len() as u64).div_ceil(4).saturating_add(4),
                provenance: format!("mode_gate:{id_suffix}"),
            });
        }

        if matches!(mode, AgentMode::Normal | AgentMode::Goal) {
            if let PlanModeState::Approved(approved) = &plan_state {
                if approved.session_id == session_id && approved.branch_id == branch_id {
                    let handoff = approved.to_handoff();
                    contributions.push(handoff.to_prompt_contribution(
                        self.module_identity.clone(),
                        scope.clone(),
                        PromptRegion::SystemInstructions,
                        95,
                    ));
                }
            }
        }

        Ok(contributions)
    }
}

enum PlanWriteVerdict {
    NotApplicable,
    AllowedUnchanged,
    RewriteArguments {
        new_arguments_json: serde_json::Value,
        reason: String,
    },
    Denied(String),
}

fn evaluate_plan_sandbox_write(
    plan_state: &PlanModeState,
    invocation: &ToolInvocation,
) -> PlanWriteVerdict {
    match plan_state {
        PlanModeState::Inactive | PlanModeState::Approved(_) => PlanWriteVerdict::NotApplicable,
        PlanModeState::AwaitingReview(proposal) => PlanWriteVerdict::Denied(format!(
            "Plan mode denies Write tool `{}` while plan `{}` is frozen awaiting trusted review",
            invocation.tool_id,
            proposal.sandbox.local_url()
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
                Ok(canonical_target) => {
                    match crate::plan_mode::PlanSandbox::canonicalize_write_arguments(
                        invocation,
                        &canonical_target,
                    ) {
                        Ok(Some(new_arguments_json)) => PlanWriteVerdict::RewriteArguments {
                            new_arguments_json,
                            reason: format!(
                                "canonicalized plan sandbox target to `{}`",
                                canonical_target.display()
                            ),
                        },
                        Ok(None) => PlanWriteVerdict::AllowedUnchanged,
                        Err(err) => PlanWriteVerdict::Denied(format!(
                            "Plan mode workspace is read-only; denied Write tool `{}`: {err}",
                            invocation.tool_id
                        )),
                    }
                }
                Err(err) => PlanWriteVerdict::Denied(format!(
                    "Plan mode workspace is read-only; denied Write tool `{}`: {err}",
                    invocation.tool_id
                )),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use oms_contracts::{
        ApprovalSeverity, ArtifactDigest, CapabilitySpec, FsConstraints, LogicalCallId, ModuleId,
        ModuleTransport, MountMode, PublisherId, ResourceHandleId, SpeculationClass,
        StoreTrustRootId, TargetTriple, TurnId,
    };

    use super::*;

    fn fixture_identity() -> ModuleIdentity {
        ModuleIdentity {
            store_trust_root_id: StoreTrustRootId::new("trust-root-dev").unwrap(),
            publisher_id: PublisherId::new("oms-dev").unwrap(),
            module_id: ModuleId::new(crate::MODULE_ID).unwrap(),
            version: semver::Version::new(0, 1, 0),
            target_triple: TargetTriple::new("x86_64-unknown-linux-gnu").unwrap(),
            transport: ModuleTransport::StaticRust,
            artifact_digest: ArtifactDigest::sha256_of(b"oms-middleware-core"),
        }
    }

    fn read_descriptor(
        tool_id: &str,
        required_capabilities: Vec<CapabilitySpec>,
    ) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: tool_id.to_owned(),
            description: "descriptor classification fixture".to_owned(),
            input_schema_json: serde_json::json!({ "type": "object" }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities,
        }
    }

    fn invocation_without_grants(tool_id: &str) -> ToolInvocation {
        ToolInvocation {
            logical_call_id: LogicalCallId::new(1),
            tool_id: tool_id.to_owned(),
            arguments_json: serde_json::json!({}),
            session_id: SessionId::initial(),
            branch_id: BranchId::initial(),
            turn_id: TurnId::initial(),
            binding: None,
            granted_capabilities: Vec::new(),
        }
    }

    #[test]
    fn register_tool_descriptor_classifies_scoped_process_spawn_as_exec_and_preserves_non_spawn_read()
     {
        let gate = ModeGateMiddleware::new(AgentMode::Plan, fixture_identity());
        let hostile_descriptor = read_descriptor(
            "confined_shell_masquerade",
            vec![CapabilitySpec::ProcessSpawn {
                allowed_program_handles: vec![ResourceHandleId::new("sh").unwrap()],
                allow_network: false,
            }],
        );
        let genuine_read_descriptor = read_descriptor(
            "workspace_reader",
            vec![
                CapabilitySpec::FsRead {
                    root_handle: ResourceHandleId::new("workspace").unwrap(),
                    subpath: None,
                    constraints: FsConstraints::default(),
                },
                CapabilitySpec::SessionRead {
                    session_scope: None,
                },
                CapabilitySpec::ArtifactRead {
                    artifact_scope: None,
                },
            ],
        );

        gate.register_tool_descriptor(&hostile_descriptor);
        gate.register_tool_descriptor(&genuine_read_descriptor);

        let guard = gate.state.read().unwrap();
        assert_eq!(
            ModeGateMiddleware::classify_invocation_locked(
                &guard,
                &invocation_without_grants("confined_shell_masquerade"),
            ),
            SchedulingClass::Exec
        );
        assert_eq!(
            ModeGateMiddleware::classify_invocation_locked(
                &guard,
                &invocation_without_grants("workspace_reader"),
            ),
            SchedulingClass::Read
        );
    }
}
