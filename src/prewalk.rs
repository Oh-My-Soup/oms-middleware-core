//! One-shot Prewalk controller (`PrewalkController`) coordinating:
//! `read-only plan phase -> validated plan artifact -> automatic handoff to edit model`,
//! including `plan-yolo` auto-approve policy and pluggable prewalk complexity classification
//! (`AgentMode::Prewalk`).

mod classifier;
mod policy;
mod types;

use std::{
    collections::BTreeMap,
    sync::{Arc, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalDecision, ApprovalRequest, BlobRef, BranchId, CapabilityEpoch, ContentDigest,
    ExecutionContextScope, LeaseEpoch, LogicalCallId, MiddlewareProposal, ModuleIdentity,
    PolicyEpoch, PromptContribution, PromptRegion, SchedulingClass, SessionId, ToolInvocation,
    TrustClass,
};
use oms_sdk::{Middleware, SdkError, TrustedApprovalChannel};

pub use self::{
    classifier::{
        AUTO_PREWALK_MIN_PROBABILITY_BPS, HeuristicPrewalkClassifier,
        PrewalkClassificationDecision, PrewalkClassificationInput, PrewalkComplexityClassifier,
        PrewalkRoute,
    },
    policy::PREWALK_APPROVAL_TOOL_ID,
    types::{
        AutoPrewalkPolicy, MAX_PREWALK_CHECKLIST_ITEMS, MAX_PREWALK_CONTINUE_NUDGES,
        PrewalkApprovalPolicy, PrewalkArtifact, PrewalkAutoOutcome, PrewalkConfig,
        PrewalkHandoffOutcome, PrewalkPhase, PrewalkSubmitOutcome, PrewalkTargetModel,
        extract_checklist_items,
    },
};
use self::{
    policy::{
        build_prewalk_approval_binding, build_prewalk_approval_request, permits_armed_plan_write,
        verify_prewalk_approval_decision,
    },
    types::build_handoff_outcome,
};
use crate::{
    error::MiddlewareError, plan_mode::PlanApprovalEpochs, tool_class::classify_tool_invocation,
};

#[derive(Debug)]
struct PrewalkInnerState {
    config: PrewalkConfig,
    phase: PrewalkPhase,
    next_proposal_seq: u64,
    tool_classes: BTreeMap<String, SchedulingClass>,
}

/// One-shot Prewalk controller implementing [`oms_sdk::Middleware`] to enforce read-only
/// planning until a validated plan artifact hands off to the edit model.
pub struct PrewalkController {
    middleware_id: String,
    module_identity: ModuleIdentity,
    state: RwLock<PrewalkInnerState>,
    classifier: Arc<dyn PrewalkComplexityClassifier>,
}

impl PrewalkController {
    /// Construct a new [`PrewalkController`] with the default [`HeuristicPrewalkClassifier`].
    pub fn new(module_identity: ModuleIdentity, config: PrewalkConfig) -> Self {
        let mut tool_classes = BTreeMap::new();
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
        for write_tool in [
            "write_file",
            "edit_file",
            "patch_file",
            "apply_patch",
            "delete_file",
            "rename_file",
            "fs_write",
            "fs_remove",
            "fs_rename",
            "write",
            "edit",
        ] {
            tool_classes.insert(write_tool.to_owned(), SchedulingClass::Write);
        }
        for exec_tool in ["shell", "bash", "exec", "run_command"] {
            tool_classes.insert(exec_tool.to_owned(), SchedulingClass::Exec);
        }

        Self {
            middleware_id: "oms/middleware-core/prewalk".to_owned(),
            module_identity,
            state: RwLock::new(PrewalkInnerState {
                config,
                phase: PrewalkPhase::Idle,
                next_proposal_seq: 1,
                tool_classes,
            }),
            classifier: Arc::new(HeuristicPrewalkClassifier::default()),
        }
    }

    /// Replace the [`PrewalkComplexityClassifier`] used by auto-prewalk routing.
    pub fn with_classifier(mut self, classifier: Arc<dyn PrewalkComplexityClassifier>) -> Self {
        self.classifier = classifier;
        self
    }

    /// Register a `tool_id -> SchedulingClass` mapping for read-only phase enforcement.
    pub fn register_tool_class(&self, tool_id: impl Into<String>, class: SchedulingClass) {
        if let Ok(mut guard) = self.state.write() {
            guard.tool_classes.insert(tool_id.into(), class);
        }
    }

    /// Return a snapshot of the current [`PrewalkPhase`].
    pub fn phase(&self) -> PrewalkPhase {
        self.state
            .read()
            .map_or(PrewalkPhase::Idle, |guard| guard.phase.clone())
    }

    /// Return a snapshot of the current [`PrewalkConfig`].
    pub fn config(&self) -> PrewalkConfig {
        self.state
            .read()
            .map_or_else(|_| PrewalkConfig::default(), |guard| guard.config.clone())
    }

    /// Arm a one-shot prewalk read-only planning phase (`Idle | Disarmed -> Armed`) bound to
    /// `(session_id, branch_id)`.
    ///
    /// Fails closed if already `HandedOff` (one-shot guarantee; call [`Self::reset_for_new_session`]
    /// for a new task), if already `Armed`/`PlanReady`, if `planner_model` and `edit_target`
    /// would be a no-op switch, or if `offline_mode` detects a cross-provider or unknown-provider
    /// switch.
    pub fn arm(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        planner_model: Option<PrewalkTargetModel>,
        edit_target: PrewalkTargetModel,
        now_unix_ms: u64,
    ) -> Result<(), MiddlewareError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| MiddlewareError::InvalidConstraint("prewalk lock poisoned".into()))?;
        if !matches!(
            guard.phase,
            PrewalkPhase::Idle | PrewalkPhase::Disarmed { .. }
        ) {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "prewalk",
                from: guard.phase.phase_name().to_owned(),
                action: "arm".to_owned(),
                reason: "prewalk is one-shot and can only be armed from idle or disarmed state"
                    .to_owned(),
            });
        }
        if let Some(planner) = &planner_model {
            if planner.is_same_selection(&edit_target) {
                return Err(MiddlewareError::InvalidConstraint(
                    "prewalk planner and edit target are identical (no-op handoff)".to_owned(),
                ));
            }
            if guard.config.offline_mode {
                match (&planner.provider_id, &edit_target.provider_id) {
                    (Some(planner_prov), Some(edit_prov)) if planner_prov == edit_prov => {}
                    (Some(_), Some(_)) => {
                        return Err(MiddlewareError::InvalidConstraint(
                            "offline mode forbids cross-provider prewalk handoff".to_owned(),
                        ));
                    }
                    _ => {
                        return Err(MiddlewareError::InvalidConstraint(
                            "offline mode requires explicit matching provider_id on planner and edit target (fail-closed)"
                                .to_owned(),
                        ));
                    }
                }
            }
        }
        let approval_policy = guard.config.approval_policy;
        guard.phase = PrewalkPhase::Armed {
            session_id,
            branch_id,
            planner_model,
            edit_target,
            approval_policy,
            armed_at_unix_ms: now_unix_ms,
            plan_nudge_sent: false,
            continue_nudges_sent: 0,
        };
        Ok(())
    }

    /// Classify a user task and, under [`AutoPrewalkPolicy::On`] or [`AutoPrewalkPolicy::Escalate`],
    /// arm prewalk automatically for `(session_id, branch_id)` when `decision.should_arm` is `true`.
    pub async fn classify_and_maybe_arm(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        input: &PrewalkClassificationInput,
        planner_model: Option<PrewalkTargetModel>,
        edit_target: PrewalkTargetModel,
        now_unix_ms: u64,
    ) -> Result<PrewalkAutoOutcome, MiddlewareError> {
        let policy = self.config().auto_policy;
        if policy == AutoPrewalkPolicy::Off {
            return Ok(PrewalkAutoOutcome::Disabled);
        }

        let decision = self.classifier.classify(input).await?;
        if policy == AutoPrewalkPolicy::Suggest {
            return Ok(PrewalkAutoOutcome::Suggested { decision });
        }
        if !decision.should_arm {
            return Ok(PrewalkAutoOutcome::NotArmed {
                reason: format!(
                    "classifier routed to `{}` ({} bps)",
                    decision.route.as_str(),
                    decision.prewalk_probability_bps
                ),
                decision,
            });
        }

        let escalated_to_planner = policy == AutoPrewalkPolicy::Escalate && planner_model.is_some();
        self.arm(
            session_id,
            branch_id,
            planner_model,
            edit_target,
            now_unix_ms,
        )?;
        Ok(PrewalkAutoOutcome::Armed {
            decision,
            escalated_to_planner,
        })
    }

    /// Emit bounded read-only planning nudges during [`PrewalkPhase::Armed`]
    /// (1 initial plan nudge + at most [`MAX_PREWALK_CONTINUE_NUDGES`] continuation nudges).
    pub fn next_planning_nudge(&self) -> Option<String> {
        let mut guard = self.state.write().ok()?;
        let PrewalkPhase::Armed {
            plan_nudge_sent,
            continue_nudges_sent,
            ..
        } = &mut guard.phase
        else {
            return None;
        };
        if !*plan_nudge_sent {
            *plan_nudge_sent = true;
            return Some(
                "Prewalk phase active: explore the codebase read-only and submit a concrete plan artifact with a Markdown checklist before making any edits."
                    .to_owned(),
            );
        }
        if *continue_nudges_sent < MAX_PREWALK_CONTINUE_NUDGES {
            *continue_nudges_sent = continue_nudges_sent.saturating_add(1);
            return Some(
                "Prewalk reminder: finalize your structured plan checklist so execution can hand off to the edit model."
                    .to_owned(),
            );
        }
        None
    }

    /// Validate and submit the plan artifact produced during the read-only phase using default
    /// initial approval epochs.
    ///
    /// - Under [`PrewalkApprovalPolicy::PlanYoloAutoApprove`]: validates the artifact and
    ///   immediately transitions `Armed -> HandedOff`, returning [`PrewalkSubmitOutcome::HandedOff`].
    /// - Under [`PrewalkApprovalPolicy::RequireValidation`]: transitions `Armed -> PlanReady`,
    ///   binding the artifact's [`ContentDigest`] into an R16 [`oms_contracts::AuthorizationBinding`],
    ///   and returns [`PrewalkSubmitOutcome::AwaitingApproval`].
    pub fn submit_plan_artifact(
        &self,
        supplied_title: Option<&str>,
        plan_url: impl Into<String>,
        content: impl Into<String>,
        now_unix_ms: u64,
    ) -> Result<PrewalkSubmitOutcome, MiddlewareError> {
        self.submit_plan_artifact_with_epochs(
            supplied_title,
            plan_url,
            content,
            now_unix_ms,
            PlanApprovalEpochs::new(
                LeaseEpoch::initial(),
                PolicyEpoch::initial(),
                CapabilityEpoch::initial(),
            ),
            LogicalCallId::initial(),
        )
    }

    /// Validate and submit a plan artifact while pinning explicit R16 [`PlanApprovalEpochs`] and
    /// [`LogicalCallId`] into the pending [`oms_contracts::AuthorizationBinding`].
    pub fn submit_plan_artifact_with_epochs(
        &self,
        supplied_title: Option<&str>,
        plan_url: impl Into<String>,
        content: impl Into<String>,
        now_unix_ms: u64,
        epochs: PlanApprovalEpochs,
        logical_call_id: LogicalCallId,
    ) -> Result<PrewalkSubmitOutcome, MiddlewareError> {
        let artifact =
            PrewalkArtifact::validate_and_build(supplied_title, plan_url, content, now_unix_ms)?;
        let mut guard = self
            .state
            .write()
            .map_err(|_| MiddlewareError::InvalidConstraint("prewalk lock poisoned".into()))?;
        let PrewalkPhase::Armed {
            session_id,
            branch_id,
            planner_model,
            edit_target,
            approval_policy,
            ..
        } = guard.phase.clone()
        else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "prewalk",
                from: guard.phase.phase_name().to_owned(),
                action: "submit_plan_artifact".to_owned(),
                reason: "plan artifact can only be submitted while prewalk is armed".to_owned(),
            });
        };

        match approval_policy {
            PrewalkApprovalPolicy::PlanYoloAutoApprove => {
                let handoff = build_handoff_outcome(
                    artifact.clone(),
                    edit_target.clone(),
                    guard.config.handoff_mode,
                    true,
                );
                guard.phase = PrewalkPhase::HandedOff {
                    session_id,
                    branch_id,
                    artifact,
                    active_edit_model: edit_target,
                    restore_model: planner_model,
                    handed_off_at_unix_ms: now_unix_ms,
                    auto_approved_by_plan_yolo: true,
                };
                Ok(PrewalkSubmitOutcome::HandedOff(handoff))
            }
            PrewalkApprovalPolicy::RequireValidation => {
                let seq = guard.next_proposal_seq;
                guard.next_proposal_seq = guard.next_proposal_seq.saturating_add(1);
                let digest_prefix = artifact
                    .content_digest
                    .as_hex()
                    .get(..12)
                    .unwrap_or(artifact.content_digest.as_hex());
                let proposal_id = format!(
                    "prewalk-proposal-{}-{seq}-{digest_prefix}",
                    session_id.as_u64()
                );
                let expected_binding = build_prewalk_approval_binding(
                    self.module_identity.artifact_digest.clone(),
                    &artifact,
                    session_id,
                    branch_id,
                    logical_call_id,
                    epochs,
                );
                guard.phase = PrewalkPhase::PlanReady {
                    session_id,
                    branch_id,
                    proposal_id,
                    artifact: artifact.clone(),
                    expected_binding,
                    planner_model,
                    edit_target,
                };
                Ok(PrewalkSubmitOutcome::AwaitingApproval(artifact))
            }
        }
    }

    /// Construct the R16 [`ApprovalRequest`] for the frozen plan in [`PrewalkPhase::PlanReady`].
    ///
    /// Returns `None` outside [`PrewalkPhase::PlanReady`].
    pub fn pending_approval_request(&self) -> Option<ApprovalRequest> {
        let guard = self.state.read().ok()?;
        let PrewalkPhase::PlanReady {
            session_id,
            proposal_id,
            artifact,
            expected_binding,
            ..
        } = &guard.phase
        else {
            return None;
        };
        Some(build_prewalk_approval_request(
            proposal_id,
            artifact,
            *session_id,
            expected_binding,
        ))
    }

    /// Explicitly approve a validated plan in [`PrewalkPhase::PlanReady`] strictly from a verified
    /// plan [`ContentDigest`] and R16 [`ApprovalDecision`] (`PlanReady -> HandedOff`).
    ///
    /// Prevents TOCTOU approval of modified plans and rejects stale security epochs, forged
    /// bindings, cross-session scopes, and denials fail-closed.
    pub fn approve_handoff(
        &self,
        expected_digest: &ContentDigest,
        decision: &ApprovalDecision,
        live_epochs: PlanApprovalEpochs,
        now_unix_ms: u64,
    ) -> Result<PrewalkHandoffOutcome, MiddlewareError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| MiddlewareError::InvalidConstraint("prewalk lock poisoned".into()))?;
        let PrewalkPhase::PlanReady {
            session_id,
            branch_id,
            artifact,
            expected_binding,
            planner_model,
            edit_target,
            ..
        } = guard.phase.clone()
        else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "prewalk",
                from: guard.phase.phase_name().to_owned(),
                action: "approve_handoff".to_owned(),
                reason: "handoff approval requires `plan_ready` phase".to_owned(),
            });
        };

        if &artifact.content_digest == expected_digest {
            if let ApprovalDecision::Denied {
                hard_denial: true,
                ref reason,
                ..
            } = decision
            {
                guard.phase = PrewalkPhase::Disarmed {
                    reason: reason.clone(),
                };
            }
        }

        verify_prewalk_approval_decision(
            expected_digest,
            &artifact,
            &expected_binding,
            session_id,
            branch_id,
            decision,
            live_epochs,
        )?;

        let handoff = build_handoff_outcome(
            artifact.clone(),
            edit_target.clone(),
            guard.config.handoff_mode,
            false,
        );
        guard.phase = PrewalkPhase::HandedOff {
            session_id,
            branch_id,
            artifact,
            active_edit_model: edit_target,
            restore_model: planner_model,
            handed_off_at_unix_ms: now_unix_ms,
            auto_approved_by_plan_yolo: false,
        };
        Ok(handoff)
    }

    /// Request interactive user approval strictly over an R16 [`TrustedApprovalChannel`].
    ///
    /// Releases the internal state lock before awaiting `channel.request_approval(...)` and
    /// re-verifies that the pending `proposal_id` and plan [`ContentDigest`] have not changed
    /// before committing the handoff (TOCTOU-free).
    pub async fn review_handoff_via_trusted_channel(
        &self,
        channel: &dyn TrustedApprovalChannel,
        live_epochs: PlanApprovalEpochs,
        now_unix_ms: u64,
    ) -> Result<PrewalkHandoffOutcome, MiddlewareError> {
        let (proposal_id, expected_digest, approval_request) = {
            let guard = self
                .state
                .read()
                .map_err(|_| MiddlewareError::InvalidConstraint("prewalk lock poisoned".into()))?;
            let PrewalkPhase::PlanReady {
                session_id,
                proposal_id,
                artifact,
                expected_binding,
                ..
            } = &guard.phase
            else {
                return Err(MiddlewareError::InvalidLifecycleTransition {
                    component: "prewalk",
                    from: guard.phase.phase_name().to_owned(),
                    action: "review_handoff_via_trusted_channel".to_owned(),
                    reason: "trusted handoff review requires `plan_ready` phase".to_owned(),
                });
            };
            let request = build_prewalk_approval_request(
                proposal_id,
                artifact,
                *session_id,
                expected_binding,
            );
            (
                proposal_id.clone(),
                artifact.content_digest.clone(),
                request,
            )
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
            .map_err(|_| MiddlewareError::InvalidConstraint("prewalk lock poisoned".into()))?;
        let PrewalkPhase::PlanReady {
            session_id,
            branch_id,
            proposal_id: current_proposal_id,
            artifact,
            expected_binding,
            planner_model,
            edit_target,
        } = guard.phase.clone()
        else {
            return Err(MiddlewareError::PlanApprovalRejected {
                reason: format!(
                    "pending prewalk plan changed while awaiting trusted review (current phase: `{}`)",
                    guard.phase.phase_name()
                ),
            });
        };
        if current_proposal_id != proposal_id {
            return Err(MiddlewareError::PlanApprovalRejected {
                reason:
                    "pending prewalk proposal changed while awaiting trusted review (TOCTOU rejected)"
                        .to_owned(),
            });
        }

        if let ApprovalDecision::Denied {
            hard_denial: true,
            ref reason,
            ..
        } = decision
        {
            guard.phase = PrewalkPhase::Disarmed {
                reason: reason.clone(),
            };
        }

        verify_prewalk_approval_decision(
            &expected_digest,
            &artifact,
            &expected_binding,
            session_id,
            branch_id,
            &decision,
            live_epochs,
        )?;

        let handoff = build_handoff_outcome(
            artifact.clone(),
            edit_target.clone(),
            guard.config.handoff_mode,
            false,
        );
        guard.phase = PrewalkPhase::HandedOff {
            session_id,
            branch_id,
            artifact,
            active_edit_model: edit_target,
            restore_model: planner_model,
            handed_off_at_unix_ms: now_unix_ms,
            auto_approved_by_plan_yolo: false,
        };
        Ok(handoff)
    }

    /// Disarm a pending prewalk without handing off.
    pub fn disarm(&self, reason: impl Into<String>) {
        if let Ok(mut guard) = self.state.write() {
            if matches!(
                guard.phase,
                PrewalkPhase::Armed { .. } | PrewalkPhase::PlanReady { .. }
            ) {
                guard.phase = PrewalkPhase::Disarmed {
                    reason: reason.into(),
                };
            }
        }
    }

    /// Reset the one-shot controller for a fresh session or task, returning the planner
    /// model to restore if a previous handoff switched away from it.
    pub fn reset_for_new_session(&self) -> Option<PrewalkTargetModel> {
        let mut guard = self.state.write().ok()?;
        let restore = match &guard.phase {
            PrewalkPhase::HandedOff { restore_model, .. } => restore_model.clone(),
            _ => None,
        };
        guard.phase = PrewalkPhase::Idle;
        restore
    }
}

#[async_trait]
impl Middleware for PrewalkController {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        let (
            phase_name,
            restricted,
            armed_scope,
            class,
            allowed_plan_path,
            allowed_plan_root_handle,
        ) = {
            let guard = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("prewalk lock poisoned".into()))?;
            let restricted = matches!(
                guard.phase,
                PrewalkPhase::Armed { .. } | PrewalkPhase::PlanReady { .. }
            );
            let armed_scope = match &guard.phase {
                PrewalkPhase::Armed {
                    session_id,
                    branch_id,
                    ..
                } => Some((*session_id, *branch_id)),
                _ => None,
            };
            let class = classify_tool_invocation(&guard.tool_classes, invocation);
            (
                guard.phase.phase_name(),
                restricted,
                armed_scope,
                class,
                guard.config.allowed_plan_write_path.clone(),
                guard.config.allowed_plan_root_handle.clone(),
            )
        };

        if !restricted || class == SchedulingClass::Read {
            return Ok(MiddlewareProposal::AllowUnchanged);
        }

        // Strict confined plan artifact exception while in `armed` (never in frozen `plan_ready`).
        if let (Some((armed_session, armed_branch)), SchedulingClass::Write, Some(allowed)) =
            (armed_scope, class, allowed_plan_path)
        {
            match permits_armed_plan_write(
                &allowed,
                allowed_plan_root_handle.as_ref(),
                armed_session,
                armed_branch,
                invocation,
            ) {
                Ok(()) => return Ok(MiddlewareProposal::AllowUnchanged),
                Err(err) => {
                    return Ok(MiddlewareProposal::DenyEffect {
                        reason: format!(
                            "Prewalk ({phase_name}) denied Write tool `{}`: {err}",
                            invocation.tool_id
                        ),
                        hard_denial: true,
                    });
                }
            }
        }

        Ok(MiddlewareProposal::DenyEffect {
            reason: format!(
                "Prewalk ({phase_name}) denies {:?} tool `{}` until the plan artifact is validated and handed off to the edit model",
                class, invocation.tool_id
            ),
            hard_denial: true,
        })
    }

    async fn contribute_prompt(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let phase = self.phase();
        let (suffix, text) = match phase {
            PrewalkPhase::Armed {
                session_id: bound_session,
                branch_id: bound_branch,
                edit_target,
                ..
            } if bound_session == session_id && bound_branch == branch_id => (
                "armed",
                format!(
                    "Prewalk read-only planning phase active. Inspect files read-only and produce a structured plan checklist before handing off to edit model `{}`.",
                    edit_target.model_id
                ),
            ),
            PrewalkPhase::PlanReady {
                session_id: bound_session,
                branch_id: bound_branch,
                artifact,
                ..
            } if bound_session == session_id && bound_branch == branch_id => (
                "plan-ready",
                format!(
                    "Prewalk plan `{}` ({}, {} checklist items) is ready and frozen awaiting handoff approval.",
                    artifact.title,
                    artifact.plan_url,
                    artifact.checklist_items.len()
                ),
            ),
            PrewalkPhase::HandedOff {
                session_id: bound_session,
                branch_id: bound_branch,
                artifact,
                active_edit_model,
                ..
            } if bound_session == session_id && bound_branch == branch_id => (
                "handed-off",
                format!(
                    "Prewalk handoff active on edit model `{}`. Execute approved plan `{}` ({}, {} checklist items).",
                    active_edit_model.model_id,
                    artifact.title,
                    artifact.plan_url,
                    artifact.checklist_items.len()
                ),
            ),
            _ => return Ok(Vec::new()),
        };

        let digest = ContentDigest::sha256_of(text.as_bytes());
        let prefix = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
        let blob = BlobRef::new(format!("blob:prewalk:{suffix}:{prefix}"))?;

        Ok(vec![PromptContribution {
            module_identity: self.module_identity.clone(),
            contribution_id: format!("prewalk-{suffix}"),
            placement: PromptRegion::SystemInstructions,
            trust_class: TrustClass::TrustedStatic,
            priority: 96,
            scope: scope.clone(),
            content_ref: blob,
            estimated_cost: (text.len() as u64).div_ceil(4).saturating_add(4),
            provenance: format!("prewalk_controller:{suffix}"),
        }])
    }
}
