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
#[cfg(test)]
mod tests;

use std::{
    collections::BTreeMap,
    sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalDecision, BlobRef, BranchId, ContentDigest, ExecutionContextScope, MiddlewareProposal,
    ModuleIdentity, PromptContribution, PromptRegion, SchedulingClass, SessionId, ToolDescriptor,
    ToolInvocation, TrustClass,
};
use oms_sdk::{Middleware, SdkError, TrustedApprovalChannel};
use serde::{Deserialize, Serialize};

use self::{
    blob_cache::ContributionBlobCache,
    state::{
        GateExecutionState, InactivePlanCarry, PlanWriteVerdict, evaluate_plan_write_for_state,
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
                    0,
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

    fn model_after_plan_transition(
        current_model: Option<&ModelSelectionSnapshot>,
        transition: &PlanModelTransition,
    ) -> Option<String> {
        match transition {
            PlanModelTransition::SwitchToPlanModel {
                target_model_id, ..
            } => Some(target_model_id.clone()),
            PlanModelTransition::None
            | PlanModelTransition::UpdateThinking { .. }
            | PlanModelTransition::RestorePreviousModel { .. } => {
                current_model.map(|model| model.model_id.clone())
            }
        }
    }

    fn same_model_id(
        expected_model_id: Option<&str>,
        current_model: Option<&ModelSelectionSnapshot>,
    ) -> bool {
        matches!(
            (expected_model_id, current_model),
            (Some(expected), Some(current)) if expected == current.model_id
        )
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
    /// subsequent [`Self::exit_plan_mode`] or re-entry via [`Self::enter_plan_mode`] can restore
    /// it while the caller remains on the recorded Plan model; already-approved plans remain
    /// available across non-Plan modes.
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
        guard.execution = GateExecutionState::from_mode(new_mode, 0, carry);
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
        // Plan Mode goes on, so nothing is restored yet.
        if guard.execution.mode() == AgentMode::Plan && new_mode == AgentMode::Plan {
            return PlanModelTransition::None;
        }
        let settings = guard.plan_settings.clone();
        let mut carry = guard.execution.take_carry_for_mode_switch();
        let transition = if new_mode == AgentMode::Plan {
            PlanModelTransition::None
        } else {
            // The mode can stay the same here: `set_mode` may have left a restore behind.
            // A pending restore is valid only while the caller remains on the model that was
            // active in Plan Mode. Taking both values consumes the restore regardless.
            let pre_plan = carry.pending_pre_plan_model.take();
            let active_plan = carry.active_plan_model.take();
            if Self::same_model_id(active_plan.as_deref(), current_model) {
                PlanModelTransition::calculate_exit(
                    current_model,
                    pre_plan.as_ref(),
                    &settings,
                    is_streaming,
                )
            } else {
                PlanModelTransition::None
            }
        };
        guard.execution = GateExecutionState::from_mode(new_mode, 0, carry);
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
        self.read_state().execution.plan_state().clone()
    }

    /// Enter Plan Mode (`Inactive | Approved -> Planning`), recording the gate's own current
    /// [`AgentMode`] (and any `Prewalk` checklist count) for cancellation restoration and
    /// enabling the exact-file writable plan sandbox exception.
    ///
    /// If a prior `set_mode` escape left an unrestored `pending_pre_plan_model`, it is reused only
    /// while the current model still matches the recorded Plan model.
    pub fn enter_plan_mode(
        &self,
        request: EnterPlanModeRequest,
    ) -> Result<EnterPlanModeOutcome, MiddlewareError> {
        let mut guard = self.write_state();
        let previous_mode = guard.execution.mode();
        let prewalk_checklist_items = guard.execution.prewalk_checklist_items();
        let current_model = request.current_model.clone();
        let carried_pre_plan_model =
            if Self::same_model_id(guard.execution.active_plan_model(), current_model.as_ref()) {
                guard.execution.pending_pre_plan_model().cloned()
            } else {
                None
            };
        let settings = guard.plan_settings.clone();
        let outcome = guard
            .execution
            .plan_state_mut()
            .enter_plan_mode_with_carried_model(
                request,
                previous_mode,
                &settings,
                carried_pre_plan_model,
            )?;
        let active_plan_model =
            Self::model_after_plan_transition(current_model.as_ref(), &outcome.model_transition);
        let active_plan = std::mem::take(guard.execution.plan_state_mut());
        guard.execution = GateExecutionState::Plan {
            plan: active_plan,
            prewalk_checklist_items,
            pending_pre_plan_model: None,
            active_plan_model,
        };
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
        self.write_state()
            .execution
            .plan_state_mut()
            .submit_plan_proposal(request)
    }

    /// Approve the pending plan proposal from a verified R16 [`ApprovalDecision`]
    /// (`AwaitingReview -> Approved`), entering the target execution [`AgentMode`] (switching
    /// `Prewalk` to `prewalk_target_mode`) and computing model-restoration + optional autosave
    /// payloads.
    pub fn approve_plan(
        &self,
        decision: &ApprovalDecision,
        live_epochs: PlanApprovalEpochs,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> Result<ApprovePlanOutcome, MiddlewareError> {
        let mut guard = self.write_state();
        let restore_matches_active_plan =
            Self::same_model_id(guard.execution.active_plan_model(), current_model);
        let settings = guard.plan_settings.clone();
        let prewalk_target = guard.prewalk_target_mode;
        let mut outcome = guard
            .execution
            .plan_state_mut()
            .approve_plan_with_prewalk_target(
                decision,
                live_epochs,
                &settings,
                current_model,
                is_streaming,
                prewalk_target,
            )?;
        if !restore_matches_active_plan {
            outcome.model_transition = PlanModelTransition::None;
        }
        self.record_approved_handoff_blob(&mut guard, &outcome.handoff);
        let approved_plan = std::mem::take(guard.execution.plan_state_mut());
        guard.execution = GateExecutionState::from_mode(
            outcome.restored_mode,
            0,
            InactivePlanCarry {
                plan: approved_plan,
                pending_pre_plan_model: None,
                active_plan_model: None,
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
        self.write_state()
            .execution
            .plan_state_mut()
            .reject_plan_with_feedback(feedback)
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
    /// epochs, model selection, and streaming state, and applies the decision only if the pending
    /// proposal still asks for exactly the approval that the channel was shown (TOCTOU-free).
    pub async fn review_plan_via_trusted_channel<LiveFn>(
        &self,
        channel: &dyn TrustedApprovalChannel,
        live_context: LiveFn,
    ) -> Result<PlanReviewOutcome, MiddlewareError>
    where
        LiveFn: FnOnce() -> PlanReviewLiveContext,
    {
        let approval_request = {
            let guard = self.read_state();
            let PlanModeState::AwaitingReview(proposal) = guard.execution.plan_state() else {
                return Err(MiddlewareError::InvalidPlanTransition {
                    from: guard.execution.plan_state().state_name().to_owned(),
                    action: "review_plan_via_trusted_channel".to_owned(),
                    reason: "trusted review requires `awaiting_review` state".to_owned(),
                });
            };
            proposal.approval_request()
        };

        let decision = channel
            .request_approval(approval_request.clone())
            .await
            .map_err(|err| MiddlewareError::PlanApprovalRejected {
                reason: format!("trusted approval channel error: {err}"),
            })?;

        let live = live_context();

        let mut guard = self.write_state();
        // A denial carries no binding, so nothing later notices that it answers another proposal.
        match guard.execution.plan_state() {
            PlanModeState::AwaitingReview(pending)
                if pending.approval_request() == approval_request => {}
            PlanModeState::Inactive
            | PlanModeState::Planning(_)
            | PlanModeState::AwaitingReview(_)
            | PlanModeState::Approved(_) => {
                return Err(MiddlewareError::PlanApprovalRejected {
                    reason: format!(
                        "pending plan proposal changed while awaiting trusted review (current state: `{}`)",
                        guard.execution.plan_state().state_name()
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
    /// (and any preserved `Prewalk` checklist count) and returning the deterministic exit
    /// [`PlanModelTransition`].
    ///
    /// When clearing an already-approved plan after [`Self::approve_plan`] has already restored
    /// the pre-plan model, returns [`PlanModelTransition::None`] and the gate's current mode.
    /// Also honors any pending `pre_plan_model` preserved if the caller previously switched away
    /// from Plan Mode via [`Self::set_mode`].
    pub fn exit_plan_mode(
        &self,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> ExitPlanModeOutcome {
        let mut guard = self.write_state();
        let settings = guard.plan_settings.clone();
        let current_mode = guard.execution.mode();
        let saved_prewalk_items = guard.execution.saved_prewalk_checklist_items();
        let pending_pre_plan = guard.execution.take_pending_pre_plan_model();
        let pending_active_plan = guard.execution.active_plan_model().map(str::to_owned);
        let was_active_plan = matches!(
            guard.execution.plan_state(),
            PlanModeState::Planning(_) | PlanModeState::AwaitingReview(_)
        );

        let mut outcome =
            guard
                .execution
                .plan_state_mut()
                .exit_plan_mode(&settings, current_model, is_streaming);

        if was_active_plan {
            if !Self::same_model_id(pending_active_plan.as_deref(), current_model) {
                outcome.model_transition = PlanModelTransition::None;
            }
        } else {
            if Self::same_model_id(pending_active_plan.as_deref(), current_model) {
                if let Some(pre_plan) = pending_pre_plan {
                    outcome.model_transition = PlanModelTransition::calculate_exit(
                        current_model,
                        Some(&pre_plan),
                        &settings,
                        is_streaming,
                    );
                }
            }
            if current_mode != AgentMode::Plan {
                outcome.restored_mode = current_mode;
            }
        }

        guard.execution = GateExecutionState::from_mode(
            outcome.restored_mode,
            saved_prewalk_items,
            InactivePlanCarry::default(),
        );
        outcome
    }

    /// Reconcile the active model when the `plan` role is reassigned mid-planning.
    pub fn reconcile_plan_model(
        &self,
        current_model: Option<&ModelSelectionSnapshot>,
        resolved_plan_model: Option<&ResolvedPlanModel>,
        is_streaming: bool,
    ) -> PlanModelTransition {
        let mut guard = self.write_state();
        let plan_is_active = matches!(
            guard.execution.plan_state(),
            PlanModeState::Planning(_) | PlanModeState::AwaitingReview(_)
        );
        let transition = guard.execution.plan_state().reconcile_plan_model(
            current_model,
            resolved_plan_model,
            &guard.plan_settings,
            is_streaming,
        );
        if let (
            true,
            PlanModelTransition::SwitchToPlanModel {
                target_model_id, ..
            },
        ) = (plan_is_active, &transition)
        {
            guard
                .execution
                .set_active_plan_model(Some(target_model_id.clone()));
        }
        transition
    }

    /// Return canonical plan paths protected across compaction (`local://PLAN.md`,
    /// `local://<slug>-plan.md`, and optional `.oms/plans/<slug>.md`).
    pub fn protected_plan_paths(&self) -> Vec<String> {
        self.read_state()
            .execution
            .plan_state()
            .protected_plan_paths()
    }

    /// Return [`PlanCompactionProtection`] metadata derived from the current [`PlanModeState`].
    pub fn plan_compaction_protection(&self) -> PlanCompactionProtection {
        self.read_state()
            .execution
            .plan_state()
            .compaction_protection()
    }

    /// Return an [`ApprovedPlanHandoff`] ONLY when the current state is [`PlanModeState::Approved`].
    pub fn approved_plan_handoff(&self) -> Option<ApprovedPlanHandoff> {
        self.read_state().execution.plan_state().approved_handoff()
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
            guard.execution = GateExecutionState::from_mode(next, 0, carry);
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
        let settings = guard.plan_settings.clone();
        let prewalk_target = guard.prewalk_target_mode;
        let saved_prewalk_items = guard.execution.saved_prewalk_checklist_items();
        let restore_matches_active_plan =
            Self::same_model_id(guard.execution.active_plan_model(), current_model);
        let mut outcome = guard
            .execution
            .plan_state_mut()
            .apply_trusted_review_decision_with_prewalk_target(
                decision,
                live_epochs,
                &settings,
                current_model,
                is_streaming,
                prewalk_target,
            )?;
        match &mut outcome {
            PlanReviewOutcome::Approved(approved) => {
                if !restore_matches_active_plan {
                    approved.model_transition = PlanModelTransition::None;
                }
                self.record_approved_handoff_blob(guard, &approved.handoff);
                let approved_plan = std::mem::take(guard.execution.plan_state_mut());
                guard.execution = GateExecutionState::from_mode(
                    approved.restored_mode,
                    0,
                    InactivePlanCarry {
                        plan: approved_plan,
                        pending_pre_plan_model: None,
                        active_plan_model: None,
                    },
                );
            }
            PlanReviewOutcome::RevisionRequested(_) => {}
            PlanReviewOutcome::Cancelled(exit) => {
                if !restore_matches_active_plan {
                    exit.model_transition = PlanModelTransition::None;
                }
                guard.execution = GateExecutionState::from_mode(
                    exit.restored_mode,
                    saved_prewalk_items,
                    InactivePlanCarry::default(),
                );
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
                let handoff = match &carry.plan {
                    PlanModeState::Approved(approved)
                        if approved.session_id() == session_id
                            && approved.branch_id() == branch_id =>
                    {
                        Some(approved.to_handoff())
                    }
                    PlanModeState::Inactive
                    | PlanModeState::Planning(_)
                    | PlanModeState::AwaitingReview(_)
                    | PlanModeState::Approved(_) => None,
                };
                (None, handoff)
            }
            GateExecutionState::Goal(carry) => {
                let handoff = match &carry.plan {
                    PlanModeState::Approved(approved)
                        if approved.session_id() == session_id
                            && approved.branch_id() == branch_id =>
                    {
                        Some(approved.to_handoff())
                    }
                    PlanModeState::Inactive
                    | PlanModeState::Planning(_)
                    | PlanModeState::AwaitingReview(_)
                    | PlanModeState::Approved(_) => None,
                };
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
            GateExecutionState::Plan { plan, .. } => {
                let prompt = match plan {
                    PlanModeState::Planning(active)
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
                    PlanModeState::AwaitingReview(proposal)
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
                    PlanModeState::Inactive
                    | PlanModeState::Approved(_)
                    | PlanModeState::Planning(_)
                    | PlanModeState::AwaitingReview(_) => (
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
