//! Execution mode gate middleware (`ModeGateMiddleware`, implementing [`oms_sdk::Middleware`])
//! supporting `AgentMode::{Normal, Plan, Goal, Prewalk}` (RFC-0001 §4.4 Slot 5, R6, R15).
//!
//! # Guarantees
//! - **`AgentMode::Plan`**: denies ANY `SchedulingClass::Write | SchedulingClass::Exec` tool
//!   invocation via [`MiddlewareProposal::DenyEffect`] while permitting `SchedulingClass::Read`
//!   (plus exact-file `<slug>-plan.md` + `sandbox_root_handle` writes during active planning).
//!   Unregistered tools fail closed as `Exec` in `Plan` mode!
//! - **`AgentMode::Prewalk`**: permits read-only exploration, blocks mutations until a plan
//!   checklist is recorded, and tracks a deterministic [`PrewalkTransitionSignal`] once the
//!   plan checklist exists.
//! - **`AgentMode::Normal` / `AgentMode::Goal`**: permits authorized invocations while
//!   contributing mode guidance and approved-plan handoffs to `PromptPlanner`.

mod blob_cache;
mod state;

use std::{
    collections::BTreeMap,
    sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalDecision, BlobRef, BranchId, CapabilitySpec, ContentDigest, ExecutionContextScope,
    MiddlewareProposal, ModuleIdentity, PromptContribution, PromptRegion, SchedulingClass,
    SessionId, ToolDescriptor, ToolInvocation, TrustClass,
};
use oms_sdk::{Middleware, SdkError, TrustedApprovalChannel};
use serde::{Deserialize, Serialize};

use self::{
    blob_cache::ContributionBlobCache,
    state::{
        ActivePlanPhase, GateExecutionState, InactivePlanCarry, PlanWriteVerdict,
        evaluate_plan_write_for_state,
    },
};
use crate::{
    error::MiddlewareError,
    plan_mode::{
        ActivePlanSession, ApprovePlanOutcome, ApprovedPlanHandoff, EnterPlanModeOutcome,
        EnterPlanModeRequest, ExitPlanModeOutcome, ModelSelectionSnapshot, PlanApprovalEpochs,
        PlanCompactionProtection, PlanModeSettings, PlanModeState, PlanModelTransition,
        PlanProposal, PlanReviewLiveContext, PlanReviewOutcome, ResolvedPlanModel,
        SubmitPlanProposalRequest,
    },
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
    execution: GateExecutionState,
    prewalk_target_mode: AgentMode,
    tool_classes: BTreeMap<String, SchedulingClass>,
    plan_settings: PlanModeSettings,
    contribution_blobs: ContributionBlobCache,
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
                execution: GateExecutionState::from_mode(
                    initial_mode,
                    InactivePlanCarry::default(),
                ),
                prewalk_target_mode: AgentMode::Normal,
                tool_classes,
                plan_settings,
                contribution_blobs: ContributionBlobCache::default(),
            }),
        }
    }

    fn read_state(&self) -> RwLockReadGuard<'_, ModeGateState> {
        self.state.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write_state(&self) -> RwLockWriteGuard<'_, ModeGateState> {
        self.state.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Load the raw UTF-8 contribution bytes for a [`BlobRef`] previously emitted by
    /// [`Middleware::contribute_prompt`] (covering `blob:mode:*` and approved-plan
    /// `blob:sha256:*`), verifying SHA-256 integrity before returning.
    pub fn load_contribution_bytes(&self, blob_ref: &BlobRef) -> Result<Vec<u8>, SdkError> {
        self.read_state().contribution_blobs.load(blob_ref)
    }

    /// Return the currently active [`AgentMode`].
    pub fn mode(&self) -> AgentMode {
        self.read_state().execution.mode()
    }

    /// Transition explicitly to `new_mode`.
    ///
    /// Leaving an active `Planning` or `AwaitingReview` phase preserves `pre_plan_model` so a
    /// subsequent [`Self::exit_plan_mode`] still returns the model restoration transition;
    /// already-approved plans remain available across non-Plan modes.
    pub fn set_mode(&self, new_mode: AgentMode) {
        let mut guard = self.write_state();
        if guard.execution.mode() == new_mode {
            if let GateExecutionState::Prewalk {
                checklist_items, ..
            } = &mut guard.execution
            {
                *checklist_items = 0;
            }
            return;
        }
        let carry = guard.execution.take_carry_for_mode_switch();
        guard.execution = GateExecutionState::from_mode(new_mode, carry);
    }

    /// Transition explicitly to `new_mode` and immediately compute any resulting
    /// [`PlanModelTransition`] if leaving an active Plan Mode session (or consuming a pending
    /// pre-plan model restoration).
    pub fn set_mode_with_transition(
        &self,
        new_mode: AgentMode,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> PlanModelTransition {
        let mut guard = self.write_state();
        if guard.execution.mode() == new_mode {
            if let GateExecutionState::Prewalk {
                checklist_items, ..
            } = &mut guard.execution
            {
                *checklist_items = 0;
            }
            return PlanModelTransition::None;
        }
        let settings = guard.plan_settings.clone();
        let mut carry = guard.execution.take_carry_for_mode_switch();
        let transition = if new_mode == AgentMode::Plan {
            PlanModelTransition::None
        } else {
            let pre_plan = carry.pending_pre_plan_model.take();
            PlanModelTransition::calculate_exit(
                current_model,
                pre_plan.as_ref(),
                &settings,
                is_streaming,
            )
        };
        guard.execution = GateExecutionState::from_mode(new_mode, carry);
        transition
    }

    /// Return a snapshot of the configured [`PlanModeSettings`].
    pub fn plan_settings(&self) -> PlanModeSettings {
        self.read_state().plan_settings.clone()
    }

    /// Replace the active [`PlanModeSettings`].
    pub fn set_plan_settings(&self, settings: PlanModeSettings) {
        self.write_state().plan_settings = settings;
    }

    /// Return a snapshot of the current [`PlanModeState`].
    pub fn plan_state(&self) -> PlanModeState {
        self.read_state().execution.plan_state_snapshot()
    }

    /// Enter Plan Mode (`Inactive | Approved -> Planning`), recording the gate's own current
    /// [`AgentMode`] as the mode to restore on exit and enabling the exact-file writable plan
    /// sandbox exception.
    pub fn enter_plan_mode(
        &self,
        request: EnterPlanModeRequest,
    ) -> Result<EnterPlanModeOutcome, MiddlewareError> {
        let mut guard = self.write_state();
        let previous_mode = guard.execution.mode();
        let mut plan_state = guard.execution.plan_state_snapshot();
        let settings = guard.plan_settings.clone();
        let outcome = plan_state.enter_plan_mode(request, previous_mode, &settings)?;
        guard.execution =
            GateExecutionState::Plan(ActivePlanPhase::Planning(Box::new(outcome.session.clone())));
        Ok(outcome)
    }

    /// Submit a drafted plan for R16 trusted review (`Planning -> AwaitingReview`).
    ///
    /// Freezes the active plan file (all writes denied) until a trusted reviewer approves or
    /// rejects the proposal.
    pub fn submit_plan_proposal(
        &self,
        request: SubmitPlanProposalRequest,
    ) -> Result<PlanProposal, MiddlewareError> {
        let mut guard = self.write_state();
        let mut plan_state = guard.execution.plan_state_snapshot();
        let proposal = plan_state.submit_plan_proposal(request)?;
        guard.execution =
            GateExecutionState::Plan(ActivePlanPhase::AwaitingReview(Box::new(proposal.clone())));
        Ok(proposal)
    }

    /// Approve the pending plan proposal from a verified R16 [`ApprovalDecision`]
    /// (`AwaitingReview -> Approved`), restoring the pre-plan [`AgentMode`] and computing
    /// model-restoration + optional autosave payloads.
    pub fn approve_plan(
        &self,
        decision: &ApprovalDecision,
        live_epochs: PlanApprovalEpochs,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> Result<ApprovePlanOutcome, MiddlewareError> {
        let mut guard = self.write_state();
        let mut plan_state = guard.execution.plan_state_snapshot();
        let settings = guard.plan_settings.clone();
        let outcome = plan_state.approve_plan(
            decision,
            live_epochs,
            &settings,
            current_model,
            is_streaming,
        )?;
        self.record_approved_handoff_blob(&mut guard, &outcome.handoff);
        guard.execution = GateExecutionState::from_mode(
            outcome.restored_mode,
            InactivePlanCarry {
                approved_plan: Some(Box::new(outcome.approved_plan.clone())),
                pending_pre_plan_model: None,
            },
        );
        Ok(outcome)
    }

    /// Reject the pending plan proposal with reviewer feedback (`AwaitingReview -> Planning`),
    /// re-enabling exact-file writes to the active plan sandbox for revisions.
    pub fn reject_plan_with_feedback(
        &self,
        feedback: impl Into<String>,
    ) -> Result<ActivePlanSession, MiddlewareError> {
        let mut guard = self.write_state();
        let mut plan_state = guard.execution.plan_state_snapshot();
        let session = plan_state.reject_plan_with_feedback(feedback)?;
        guard.execution =
            GateExecutionState::Plan(ActivePlanPhase::Planning(Box::new(session.clone())));
        Ok(session)
    }

    /// Apply a verified R16 [`ApprovalDecision`] to the pending proposal (`Approved` /
    /// `RevisionRequested` / `Cancelled`) and update [`AgentMode`] atomically.
    pub fn apply_trusted_review_decision(
        &self,
        decision: &ApprovalDecision,
        live_epochs: PlanApprovalEpochs,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> Result<PlanReviewOutcome, MiddlewareError> {
        let mut guard = self.write_state();
        self.apply_review_decision_locked(
            &mut guard,
            decision,
            live_epochs,
            current_model,
            is_streaming,
        )
    }

    /// Request interactive user review strictly over an R16 [`TrustedApprovalChannel`].
    ///
    /// Releases the internal state lock before awaiting `channel.request_approval(...)`, queries
    /// `live_context()` **after** the channel responds so post-await validation checks the live
    /// epochs, model selection, and streaming state, and re-verifies that the pending
    /// `proposal_id` has not changed before committing the transition (TOCTOU-free).
    pub async fn review_plan_via_trusted_channel<LiveFn>(
        &self,
        channel: &dyn TrustedApprovalChannel,
        live_context: LiveFn,
    ) -> Result<PlanReviewOutcome, MiddlewareError>
    where
        LiveFn: FnOnce() -> PlanReviewLiveContext,
    {
        let (proposal_id, approval_request) = {
            let guard = self.read_state();
            let GateExecutionState::Plan(ActivePlanPhase::AwaitingReview(proposal)) =
                &guard.execution
            else {
                return Err(MiddlewareError::InvalidPlanTransition {
                    from: guard
                        .execution
                        .plan_state_snapshot()
                        .state_name()
                        .to_owned(),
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

        let live = live_context();

        let mut guard = self.write_state();
        match &guard.execution {
            GateExecutionState::Plan(ActivePlanPhase::AwaitingReview(pending))
                if pending.proposal_id == proposal_id => {}
            GateExecutionState::Plan(
                ActivePlanPhase::AwaitingReview(_)
                | ActivePlanPhase::Planning(_)
                | ActivePlanPhase::Bare(_),
            )
            | GateExecutionState::Normal(_)
            | GateExecutionState::Goal(_)
            | GateExecutionState::Prewalk { .. } => {
                return Err(MiddlewareError::PlanApprovalRejected {
                    reason: format!(
                        "pending plan proposal changed while awaiting trusted review (current state: `{}`)",
                        guard.execution.plan_state_snapshot().state_name()
                    ),
                });
            }
        }

        self.apply_review_decision_locked(
            &mut guard,
            &decision,
            live.epochs,
            live.current_model.as_ref(),
            live.is_streaming,
        )
    }

    /// Exit Plan Mode to [`PlanModeState::Inactive`], restoring the pre-plan [`AgentMode`]
    /// and returning the deterministic exit [`PlanModelTransition`].
    ///
    /// Also honors any pending `pre_plan_model` preserved if the caller previously switched away
    /// from Plan Mode via [`Self::set_mode`].
    pub fn exit_plan_mode(
        &self,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> ExitPlanModeOutcome {
        let mut guard = self.write_state();
        let settings = guard.plan_settings.clone();
        let was_plan_mode = guard.execution.mode() == AgentMode::Plan;
        let current_mode = guard.execution.mode();

        let (previous_state_name, restored_mode, pre_plan_model) = match &mut guard.execution {
            GateExecutionState::Plan(ActivePlanPhase::Planning(active)) => (
                "planning",
                active.previous_mode,
                active.pre_plan_model.clone(),
            ),
            GateExecutionState::Plan(ActivePlanPhase::AwaitingReview(proposal)) => (
                "awaiting_review",
                proposal.previous_mode(),
                proposal.pre_plan_model().cloned(),
            ),
            GateExecutionState::Plan(ActivePlanPhase::Bare(carry))
            | GateExecutionState::Normal(carry)
            | GateExecutionState::Goal(carry)
            | GateExecutionState::Prewalk { carry, .. } => {
                let pending = carry.pending_pre_plan_model.take();
                match carry.approved_plan.take() {
                    Some(approved) => (
                        "approved",
                        approved.restored_mode(),
                        pending.or_else(|| approved.pre_plan_model().cloned()),
                    ),
                    None => ("inactive", AgentMode::Normal, pending),
                }
            }
        };

        let model_transition = PlanModelTransition::calculate_exit(
            current_model,
            pre_plan_model.as_ref(),
            &settings,
            is_streaming,
        );

        let next_mode = if was_plan_mode {
            restored_mode
        } else {
            current_mode
        };
        guard.execution = match &guard.execution {
            GateExecutionState::Prewalk {
                checklist_items, ..
            } if !was_plan_mode => GateExecutionState::Prewalk {
                checklist_items: *checklist_items,
                carry: InactivePlanCarry::default(),
            },
            GateExecutionState::Normal(_)
            | GateExecutionState::Goal(_)
            | GateExecutionState::Prewalk { .. }
            | GateExecutionState::Plan(_) => {
                GateExecutionState::from_mode(next_mode, InactivePlanCarry::default())
            }
        };

        ExitPlanModeOutcome {
            restored_mode,
            model_transition,
            previous_state_name,
        }
    }

    /// Reconcile the active model when the `plan` role is reassigned mid-planning.
    pub fn reconcile_plan_model(
        &self,
        current_model: Option<&ModelSelectionSnapshot>,
        resolved_plan_model: Option<&ResolvedPlanModel>,
        is_streaming: bool,
    ) -> PlanModelTransition {
        let guard = self.read_state();
        guard.execution.plan_state_snapshot().reconcile_plan_model(
            current_model,
            resolved_plan_model,
            &guard.plan_settings,
            is_streaming,
        )
    }

    /// Return canonical plan paths protected across compaction (`local://PLAN.md`,
    /// `local://<slug>-plan.md`, and optional `.oms/plans/<slug>.md`).
    pub fn protected_plan_paths(&self) -> Vec<String> {
        self.read_state()
            .execution
            .plan_state_snapshot()
            .protected_plan_paths()
    }

    /// Return [`PlanCompactionProtection`] metadata derived from the current [`PlanModeState`].
    pub fn plan_compaction_protection(&self) -> PlanCompactionProtection {
        self.read_state()
            .execution
            .plan_state_snapshot()
            .compaction_protection()
    }

    /// Return an [`ApprovedPlanHandoff`] ONLY when the current state is [`PlanModeState::Approved`].
    pub fn approved_plan_handoff(&self) -> Option<ApprovedPlanHandoff> {
        self.read_state()
            .execution
            .plan_state_snapshot()
            .approved_handoff()
    }

    /// Configure the suggested next mode once `Prewalk` sees a checklist (defaults to `Normal`).
    pub fn set_prewalk_target_mode(&self, target: AgentMode) {
        self.write_state().prewalk_target_mode = target;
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
    pub fn register_tool_class(&self, tool_id: impl Into<String>, class: SchedulingClass) {
        self.write_state()
            .tool_classes
            .insert(tool_id.into(), class);
    }

    /// Record that a structured plan checklist with `item_count` items now exists.
    ///
    /// Returns the updated [`PrewalkTransitionSignal`].
    pub fn record_plan_checklist(&self, item_count: usize) -> PrewalkTransitionSignal {
        let mut guard = self.write_state();
        if let GateExecutionState::Prewalk {
            checklist_items, ..
        } = &mut guard.execution
        {
            *checklist_items = item_count;
        }
        let in_prewalk = guard.execution.mode() == AgentMode::Prewalk;
        let checklist_present = item_count > 0;
        PrewalkTransitionSignal {
            checklist_present,
            checklist_item_count: item_count,
            ready_to_transition: in_prewalk && checklist_present,
            suggested_next_mode: guard.prewalk_target_mode,
        }
    }

    /// Inspect current [`PrewalkTransitionSignal`] state.
    pub fn prewalk_signal(&self) -> PrewalkTransitionSignal {
        let guard = self.read_state();
        let count = guard.execution.prewalk_checklist_items();
        let checklist_present = count > 0;
        PrewalkTransitionSignal {
            checklist_present,
            checklist_item_count: count,
            ready_to_transition: guard.execution.mode() == AgentMode::Prewalk && checklist_present,
            suggested_next_mode: guard.prewalk_target_mode,
        }
    }

    /// If currently in [`AgentMode::Prewalk`] and a plan checklist exists, transition to the
    /// configured target mode and return `Some(new_mode)`. Otherwise returns `None`.
    pub fn apply_prewalk_transition(&self) -> Option<AgentMode> {
        let mut guard = self.write_state();
        let ready = matches!(
            guard.execution,
            GateExecutionState::Prewalk {
                checklist_items,
                ..
            } if checklist_items > 0
        );
        if ready {
            let next = guard.prewalk_target_mode;
            let carry = guard.execution.take_carry_for_mode_switch();
            guard.execution = GateExecutionState::from_mode(next, carry);
            Some(next)
        } else {
            None
        }
    }

    fn apply_review_decision_locked(
        &self,
        guard: &mut ModeGateState,
        decision: &ApprovalDecision,
        live_epochs: PlanApprovalEpochs,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> Result<PlanReviewOutcome, MiddlewareError> {
        let mut plan_state = guard.execution.plan_state_snapshot();
        let settings = guard.plan_settings.clone();
        let outcome = plan_state.apply_trusted_review_decision(
            decision,
            live_epochs,
            &settings,
            current_model,
            is_streaming,
        )?;
        match &outcome {
            PlanReviewOutcome::Approved(approved) => {
                self.record_approved_handoff_blob(guard, &approved.handoff);
                guard.execution = GateExecutionState::from_mode(
                    approved.restored_mode,
                    InactivePlanCarry {
                        approved_plan: Some(Box::new(approved.approved_plan.clone())),
                        pending_pre_plan_model: None,
                    },
                );
            }
            PlanReviewOutcome::RevisionRequested(session) => {
                guard.execution =
                    GateExecutionState::Plan(ActivePlanPhase::Planning(session.clone()));
            }
            PlanReviewOutcome::Cancelled(exit) => {
                guard.execution =
                    GateExecutionState::from_mode(exit.restored_mode, InactivePlanCarry::default());
            }
        }
        Ok(outcome)
    }

    fn record_approved_handoff_blob(
        &self,
        guard: &mut ModeGateState,
        handoff: &ApprovedPlanHandoff,
    ) {
        let scope = ExecutionContextScope::Session {
            session_id: handoff.session_id(),
            branch_id: handoff.branch_id(),
        };
        let (contrib, bytes) = handoff.to_prompt_contribution_with_bytes(
            self.module_identity.clone(),
            scope,
            PromptRegion::SystemInstructions,
            95,
        );
        guard.contribution_blobs.record(&contrib.content_ref, bytes);
    }

    fn classify_invocation_locked(
        state: &ModeGateState,
        invocation: &ToolInvocation,
    ) -> SchedulingClass {
        let mut class = if let Some(&registered) = state.tool_classes.get(&invocation.tool_id) {
            registered
        } else if invocation.granted_capabilities.is_empty() {
            // Fail closed for unrecognized tools in restricted modes.
            SchedulingClass::Exec
        } else {
            SchedulingClass::Read
        };

        // Always upgrade inferred scheduling class when granted capabilities include any
        // mutating, external-effect, or non-read delegated capability, even if `tool_id`
        // matches a built-in or registered read name.
        for capability in &invocation.granted_capabilities {
            class = max_scheduling_class(class, capability_scheduling_class(capability));
        }

        class
    }
}

const fn scheduling_class_rank(class: SchedulingClass) -> u8 {
    match class {
        SchedulingClass::Read => 0,
        SchedulingClass::Write => 1,
        SchedulingClass::Exec => 2,
    }
}

const fn max_scheduling_class(left: SchedulingClass, right: SchedulingClass) -> SchedulingClass {
    if scheduling_class_rank(left) >= scheduling_class_rank(right) {
        left
    } else {
        right
    }
}

fn capability_scheduling_class(root: &CapabilitySpec) -> SchedulingClass {
    let mut class = SchedulingClass::Read;
    let mut pending = vec![root];
    while let Some(capability) = pending.pop() {
        match capability {
            CapabilitySpec::FsRead { .. }
            | CapabilitySpec::SessionRead { .. }
            | CapabilitySpec::ArtifactRead { .. } => {}
            CapabilitySpec::FsWrite { .. } | CapabilitySpec::SessionAppend { .. } => {
                class = max_scheduling_class(class, SchedulingClass::Write);
            }
            CapabilitySpec::ProcessSpawn { .. }
            | CapabilitySpec::NetworkConnect { .. }
            | CapabilitySpec::SecretUse { .. } => {
                return SchedulingClass::Exec;
            }
            CapabilitySpec::Delegate { delegatable, .. } => {
                if delegatable.is_empty() {
                    return SchedulingClass::Exec;
                }
                pending.extend(delegatable);
            }
        }
    }
    class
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
            let guard = self.read_state();
            let mode = guard.execution.mode();
            let class = Self::classify_invocation_locked(&guard, invocation);
            let count = guard.execution.prewalk_checklist_items();
            let checklist_present = count > 0;
            let signal = PrewalkTransitionSignal {
                checklist_present,
                checklist_item_count: count,
                ready_to_transition: mode == AgentMode::Prewalk && checklist_present,
                suggested_next_mode: guard.prewalk_target_mode,
            };
            let plan_write_verdict =
                evaluate_plan_write_for_state(&guard.execution, class, invocation);
            (mode, class, signal, plan_write_verdict)
        };

        match mode {
            AgentMode::Plan => match class {
                SchedulingClass::Read => Ok(MiddlewareProposal::AllowUnchanged),
                SchedulingClass::Write => match plan_write_verdict {
                    PlanWriteVerdict::AllowedUnchanged => Ok(MiddlewareProposal::AllowUnchanged),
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
        let mut guard = self.write_state();
        let mut contributions = Vec::new();

        let (mode_prompt, approved_handoff) = match &guard.execution {
            GateExecutionState::Normal(carry) => {
                let handoff = carry
                    .approved_plan
                    .as_ref()
                    .filter(|approved| {
                        approved.session_id() == session_id && approved.branch_id() == branch_id
                    })
                    .map(|approved| approved.to_handoff());
                (None, handoff)
            }
            GateExecutionState::Goal(carry) => {
                let handoff = carry
                    .approved_plan
                    .as_ref()
                    .filter(|approved| {
                        approved.session_id() == session_id && approved.branch_id() == branch_id
                    })
                    .map(|approved| approved.to_handoff());
                (
                    Some((
                        "goal",
                        "Active mode: GOAL. Execute autonomously until the user's goal and verification criteria are fully satisfied."
                            .to_owned(),
                    )),
                    handoff,
                )
            }
            GateExecutionState::Prewalk {
                checklist_items, ..
            } => {
                let prompt = if *checklist_items > 0 {
                    (
                        "prewalk-ready",
                        format!(
                            "Active mode: PREWALK (checklist ready: {} items; ready to transition to {:?}).",
                            checklist_items, guard.prewalk_target_mode
                        ),
                    )
                } else {
                    (
                        "prewalk",
                        "Active mode: PREWALK. Explore read-only and create a plan checklist before mutating state."
                            .to_owned(),
                    )
                };
                (Some(prompt), None)
            }
            GateExecutionState::Plan(phase) => {
                let prompt = match phase {
                    ActivePlanPhase::Planning(active)
                        if active.session_id == session_id && active.branch_id == branch_id =>
                    {
                        let mut text = format!(
                            "Active mode: PLAN. The workspace is strictly read-only. You may write ONLY to the active session plan file `{}` using `root_handle` `{}`.",
                            active.sandbox.file_name(),
                            active.sandbox.sandbox_root_handle()
                        );
                        if let Some(feedback) = &active.latest_feedback {
                            text.push_str(" Reviewer feedback to address: ");
                            text.push_str(feedback);
                        }
                        ("plan-sandbox", text)
                    }
                    ActivePlanPhase::AwaitingReview(proposal)
                        if proposal.session_id() == session_id
                            && proposal.branch_id() == branch_id =>
                    {
                        (
                            "plan-awaiting-review",
                            format!(
                                "Active mode: PLAN (awaiting review). Plan `{}` (`{}` under `root_handle` `{}`) is frozen awaiting trusted user approval; all writes and exec tools are denied.",
                                proposal.title,
                                proposal.sandbox().file_name(),
                                proposal.sandbox().sandbox_root_handle()
                            ),
                        )
                    }
                    ActivePlanPhase::Bare(_)
                    | ActivePlanPhase::Planning(_)
                    | ActivePlanPhase::AwaitingReview(_) => (
                        "plan",
                        "Active mode: PLAN. Only read-only exploration tools are permitted; write and exec tools are denied."
                            .to_owned(),
                    ),
                };
                (Some(prompt), None)
            }
        };

        if let Some((id_suffix, text)) = mode_prompt {
            let bytes = text.into_bytes();
            let digest = ContentDigest::sha256_of(&bytes);
            let digest_prefix = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
            let blob = BlobRef::new(format!("blob:mode:{id_suffix}:{digest_prefix}"))?;
            let estimated_cost = (bytes.len() as u64).div_ceil(4).saturating_add(4);
            guard.contribution_blobs.record(&blob, bytes);

            contributions.push(PromptContribution {
                module_identity: self.module_identity.clone(),
                contribution_id: format!("mode-gate-{id_suffix}"),
                placement: PromptRegion::SystemInstructions,
                trust_class: TrustClass::TrustedStatic,
                priority: 100,
                scope: scope.clone(),
                content_ref: blob,
                estimated_cost,
                provenance: format!("mode_gate:{id_suffix}"),
            });
        }

        if let Some(handoff) = approved_handoff {
            let (contribution, bytes) = handoff.to_prompt_contribution_with_bytes(
                self.module_identity.clone(),
                scope.clone(),
                PromptRegion::SystemInstructions,
                95,
            );
            guard
                .contribution_blobs
                .record(&contribution.content_ref, bytes);
            contributions.push(contribution);
        }

        Ok(contributions)
    }
}

#[cfg(test)]
mod tests {
    use oms_contracts::{
        ApprovalSeverity, ArtifactDigest, FsConstraints, LogicalCallId, ModuleId, ModuleTransport,
        MountMode, PublisherId, ResourceHandleId, SpeculationClass, StoreTrustRootId, TargetTriple,
        TurnId,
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
