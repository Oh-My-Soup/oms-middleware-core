//! Complete typed Plan Mode lifecycle state machine (`CS-83`, RFC-0001 R16).
//!
//! # Lifecycle States
//! - [`PlanModeState::Inactive`]: Plan Mode is not active.
//! - [`PlanModeState::Planning`]: Read-only workspace exploration with an exact-file writable
//!   plan sandbox (`local://<slug>-plan.md`).
//! - [`PlanModeState::AwaitingReview`]: Plan proposal submitted and frozen awaiting an R16
//!   [`oms_sdk::TrustedApprovalChannel`] decision (never auto-approved by untrusted model text!).
//! - [`PlanModeState::Approved`]: Plan approved with verified cryptographic binding, optional
//!   `.oms/plans/<slug>.md` autosave payload, compaction protection metadata, and
//!   [`ApprovedPlanHandoff`] for execution turns and subagents.

mod autosave;
mod handoff;
mod model_transition;
mod protection;
mod sandbox;
mod slug;

use oms_contracts::{
    ApprovalDecision, ApprovalRequest, ApprovalSeverity, ArtifactDigest, AuthorizationBinding,
    BranchId, CapabilityEpoch, CapabilitySpec, ContentDigest, ExecutionContextScope, LeaseEpoch,
    LogicalCallId, ModelRole, PolicyEpoch, RelativeResourcePath, SessionId, SpeculationClass,
    TurnId,
};
use serde::{Deserialize, Serialize};

use self::handoff::ApprovedPlanHandoffParts;
pub(crate) use self::sandbox::{disk as plan_sandbox_disk, write_policy as plan_write_policy};
pub use self::{
    autosave::{
        DEFAULT_PLAN_AUTOSAVE_DIR, MAX_AUTOSAVE_CANDIDATES, PlanAutosavePayload,
        autosave_candidate_path, autosave_relative_path, sanitize_autosave_slug,
    },
    handoff::{ApprovedPlanHandoff, PlanHeading, strip_inline_markdown},
    model_transition::{ModelSelectionSnapshot, PlanModelTransition, ResolvedPlanModel},
    protection::PlanCompactionProtection,
    sandbox::{DEFAULT_PLAN_SANDBOX_ROOT_HANDLE, PlanSandbox},
    slug::{
        LOCAL_PLAN_ALIAS_URL, LOCAL_PLAN_SCHEME, MAX_PLAN_SLUG_LEN, MAX_PLAN_TITLE_LEN, PlanSlug,
        resolve_plan_title,
    },
};
use crate::{error::MiddlewareError, modes::AgentMode};

/// Maximum permitted byte size of a submitted plan document (512 KiB, `CS-37`).
pub const MAX_PLAN_CONTENT_BYTES: usize = 512 * 1024;

/// Maximum permitted byte size of reviewer rejection feedback (16 KiB, `CS-37`).
pub const MAX_PLAN_FEEDBACK_BYTES: usize = 16 * 1024;

/// Hard upper bound on review rejection loops within a single Plan Mode session (`CS-37`).
pub const MAX_PLAN_REVISIONS: u32 = 64;

/// Logical tool identifier recorded on R16 plan-approval [`AuthorizationBinding`]s.
pub const PLAN_APPROVAL_TOOL_ID: &str = "oms/plan-mode/approve";

const fn default_true() -> bool {
    true
}

const fn default_plan_model_role() -> ModelRole {
    ModelRole::Plan
}

/// Persistent configuration governing Plan Mode lifecycle behavior.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanModeSettings {
    /// Automatically generate an autosave payload for `.oms/plans/<slug>.md` on approval.
    #[serde(default)]
    pub autosave: bool,
    /// Enter Plan Mode automatically when a new session starts.
    #[serde(default)]
    pub default_on_startup: bool,
    /// Logical [`ModelRole`] active while in Plan Mode (defaults to [`ModelRole::Plan`]).
    #[serde(default = "default_plan_model_role")]
    pub plan_model_role: ModelRole,
    /// Restore the pre-plan model and thinking effort when exiting Plan Mode.
    #[serde(default = "default_true")]
    pub restore_model_on_exit: bool,
    /// Optional workspace-relative autosave directory (defaults to `.oms/plans`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub autosave_dir: Option<RelativeResourcePath>,
}

impl Default for PlanModeSettings {
    fn default() -> Self {
        Self {
            autosave: false,
            default_on_startup: false,
            plan_model_role: ModelRole::Plan,
            restore_model_on_exit: true,
            autosave_dir: None,
        }
    }
}

/// Live security epochs checked fail-closed during R16 plan approval verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanApprovalEpochs {
    pub lease_epoch: LeaseEpoch,
    pub policy_epoch: PolicyEpoch,
    pub capability_epoch: CapabilityEpoch,
}

impl Default for PlanApprovalEpochs {
    fn default() -> Self {
        Self {
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }
    }
}

/// Active read-only planning session carrying its exact-file writable [`PlanSandbox`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivePlanSession {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub sandbox: PlanSandbox,
    pub entered_at_unix_ms: u64,
    /// Mode restored when exiting or approving Plan Mode.
    pub previous_mode: AgentMode,
    /// Model selection active prior to entering Plan Mode (used for deterministic exit restore).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_plan_model: Option<ModelSelectionSnapshot>,
    /// Number of prior review rejections in this planning session.
    pub revision_count: u32,
    /// Latest reviewer feedback carried back into planning after a rejection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_feedback: Option<String>,
}

/// Submitted plan proposal awaiting an R16 [`oms_sdk::TrustedApprovalChannel`] decision.
///
/// While in [`PlanModeState::AwaitingReview`], the plan file is frozen (writes are denied)
/// so the approved content digest cannot drift (TOCTOU-free).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanProposal {
    pub proposal_id: String,
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub turn_id: TurnId,
    pub sandbox: PlanSandbox,
    pub title: String,
    pub content: String,
    pub content_digest: ContentDigest,
    pub submitted_at_unix_ms: u64,
    pub revision: u32,
    pub previous_mode: AgentMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_plan_model: Option<ModelSelectionSnapshot>,
    /// Cryptographically bound R16 authorization tuple verified upon approval.
    pub expected_binding: AuthorizationBinding,
}

impl PlanProposal {
    /// Construct the R16 [`ApprovalRequest`] delivered over [`oms_sdk::TrustedApprovalChannel`].
    ///
    /// Ordinary frontend plugins and untrusted model output cannot forge a matching decision
    /// without going through the trusted approval channel.
    pub fn approval_request(&self) -> ApprovalRequest {
        ApprovalRequest {
            approval_id: self.proposal_id.clone(),
            severity: ApprovalSeverity::Medium,
            summary: format!(
                "Approve plan `{}` ({}) [rev {}, sha256:{}]",
                self.title,
                self.sandbox.local_url(),
                self.revision,
                self.content_digest.as_hex()
            ),
            requested_capabilities: vec![CapabilitySpec::SessionAppend {
                session_scope: Some(self.session_id),
            }],
            binding: self.expected_binding.clone(),
            speculation_class: SpeculationClass::None,
        }
    }
}

/// R16-approved plan record ready for execution handoff and optional autosave.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovedPlan {
    pub proposal_id: String,
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub sandbox: PlanSandbox,
    pub title: String,
    pub content: String,
    pub content_digest: ContentDigest,
    pub approved_at_unix_ms: u64,
    pub approval_binding: AuthorizationBinding,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub autosave_payload: Option<PlanAutosavePayload>,
    pub restored_mode: AgentMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_plan_model: Option<ModelSelectionSnapshot>,
}

impl ApprovedPlan {
    /// Build an immutable [`ApprovedPlanHandoff`] payload for execution turns and subagents.
    pub fn to_handoff(&self) -> ApprovedPlanHandoff {
        let autosave_path = self
            .autosave_payload
            .as_ref()
            .map(|payload| payload.relative_path.clone());
        let protection =
            PlanCompactionProtection::from_sandbox(&self.sandbox, autosave_path.as_ref());
        ApprovedPlanHandoff::from_approved(ApprovedPlanHandoffParts {
            proposal_id: self.proposal_id.clone(),
            session_id: self.session_id,
            branch_id: self.branch_id,
            slug: self.sandbox.slug().clone(),
            title: self.title.clone(),
            plan_url: self.sandbox.local_url().to_owned(),
            content: self.content.clone(),
            content_digest: self.content_digest.clone(),
            autosave_path,
            protected_plan_paths: protection.protected_plan_paths,
            approved_at_unix_ms: self.approved_at_unix_ms,
        })
    }
}

/// Typed input to enter Plan Mode (`Inactive | Approved -> Planning`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnterPlanModeRequest {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub sandbox: PlanSandbox,
    pub previous_mode: AgentMode,
    pub entered_at_unix_ms: u64,
    pub current_model: Option<ModelSelectionSnapshot>,
    pub resolved_plan_model: Option<ResolvedPlanModel>,
    pub is_streaming: bool,
}

/// Output produced upon successfully entering Plan Mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnterPlanModeOutcome {
    pub session: ActivePlanSession,
    pub model_transition: PlanModelTransition,
    pub protected_plan_paths: Vec<String>,
}

/// Typed input to submit a drafted plan for R16 trusted review (`Planning -> AwaitingReview`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubmitPlanProposalRequest {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub turn_id: TurnId,
    pub logical_call_id: LogicalCallId,
    pub module_digest: ArtifactDigest,
    pub supplied_title: Option<String>,
    pub content: String,
    pub submitted_at_unix_ms: u64,
    pub epochs: PlanApprovalEpochs,
}

/// Output produced when an R16 trusted approval transitions `AwaitingReview -> Approved`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovePlanOutcome {
    pub approved_plan: ApprovedPlan,
    pub handoff: ApprovedPlanHandoff,
    pub autosave_payload: Option<PlanAutosavePayload>,
    pub model_transition: PlanModelTransition,
    pub restored_mode: AgentMode,
    pub protected_plan_paths: Vec<String>,
}

/// Output produced when exiting Plan Mode back to [`PlanModeState::Inactive`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExitPlanModeOutcome {
    pub restored_mode: AgentMode,
    pub model_transition: PlanModelTransition,
    pub previous_state_name: &'static str,
}

/// Outcome of routing an R16 [`ApprovalDecision`] through [`PlanModeState::apply_trusted_review_decision`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanReviewOutcome {
    /// Plan was approved over the trusted approval channel and transitioned to [`PlanModeState::Approved`].
    Approved(Box<ApprovePlanOutcome>),
    /// Reviewer requested revisions (soft denial); transitioned back to [`PlanModeState::Planning`].
    RevisionRequested(Box<ActivePlanSession>),
    /// Reviewer aborted Plan Mode (hard denial); transitioned to [`PlanModeState::Inactive`].
    Cancelled(Box<ExitPlanModeOutcome>),
}

/// Complete typed Plan Mode lifecycle state machine (`CS-83`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum PlanModeState {
    /// Plan Mode is inactive.
    #[default]
    Inactive,
    /// Actively exploring read-only and drafting `local://<slug>-plan.md`.
    Planning(ActivePlanSession),
    /// Plan proposal submitted and frozen awaiting R16 trusted approval.
    AwaitingReview(PlanProposal),
    /// Plan approved via R16 trusted approval channel and ready for execution handoff.
    Approved(ApprovedPlan),
}

impl PlanModeState {
    /// Stable human-readable state name for diagnostics and transition errors.
    pub const fn state_name(&self) -> &'static str {
        match self {
            Self::Inactive => "inactive",
            Self::Planning(_) => "planning",
            Self::AwaitingReview(_) => "awaiting_review",
            Self::Approved(_) => "approved",
        }
    }

    /// Enter Plan Mode from [`Self::Inactive`] or [`Self::Approved`] (re-entry).
    ///
    /// Fails closed if already in [`Self::Planning`] or [`Self::AwaitingReview`].
    pub fn enter_plan_mode(
        &mut self,
        request: EnterPlanModeRequest,
        settings: &PlanModeSettings,
    ) -> Result<EnterPlanModeOutcome, MiddlewareError> {
        if !matches!(self, Self::Inactive | Self::Approved(_)) {
            return Err(MiddlewareError::InvalidPlanTransition {
                from: self.state_name().to_owned(),
                action: "enter_plan_mode".to_owned(),
                reason: "plan mode is already active or awaiting review".to_owned(),
            });
        }

        let restored_mode = match request.previous_mode {
            AgentMode::Plan | AgentMode::Normal => AgentMode::Normal,
            AgentMode::Goal => AgentMode::Goal,
            AgentMode::Prewalk => AgentMode::Prewalk,
        };

        let model_transition = PlanModelTransition::calculate_enter(
            request.current_model.as_ref(),
            request.resolved_plan_model.as_ref(),
            settings,
            request.is_streaming,
        );
        let pre_plan_model = settings
            .restore_model_on_exit
            .then_some(request.current_model)
            .flatten();

        let protection = PlanCompactionProtection::from_sandbox(&request.sandbox, None);
        let session = ActivePlanSession {
            session_id: request.session_id,
            branch_id: request.branch_id,
            sandbox: request.sandbox,
            entered_at_unix_ms: request.entered_at_unix_ms,
            previous_mode: restored_mode,
            pre_plan_model,
            revision_count: 0,
            latest_feedback: None,
        };

        *self = Self::Planning(session.clone());

        Ok(EnterPlanModeOutcome {
            session,
            model_transition,
            protected_plan_paths: protection.protected_plan_paths,
        })
    }

    /// Submit a finalized draft plan for R16 trusted review (`Planning -> AwaitingReview`).
    ///
    /// Freezes the exact content digest inside [`PlanProposal::expected_binding`] so any
    /// subsequent tampering invalidates approval.
    pub fn submit_plan_proposal(
        &mut self,
        request: SubmitPlanProposalRequest,
    ) -> Result<PlanProposal, MiddlewareError> {
        let Self::Planning(active) = self else {
            return Err(MiddlewareError::InvalidPlanTransition {
                from: self.state_name().to_owned(),
                action: "submit_plan_proposal".to_owned(),
                reason: "a plan proposal can only be submitted while in `planning` state"
                    .to_owned(),
            });
        };

        if request.session_id != active.session_id || request.branch_id != active.branch_id {
            return Err(MiddlewareError::InvalidPlanTransition {
                from: "planning".to_owned(),
                action: "submit_plan_proposal".to_owned(),
                reason: "proposal session_id/branch_id does not match the active planning session"
                    .to_owned(),
            });
        }
        if request.content.trim().is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "submitted plan content must not be empty".to_owned(),
            ));
        }
        if request.content.len() > MAX_PLAN_CONTENT_BYTES {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "submitted plan content length {} exceeds max {MAX_PLAN_CONTENT_BYTES} bytes",
                request.content.len()
            )));
        }

        let title = resolve_plan_title(
            request.supplied_title.as_deref(),
            &request.content,
            active.sandbox.slug(),
        );
        let content_digest = ContentDigest::sha256_of(request.content.as_bytes());
        let revision = active.revision_count.checked_add(1).ok_or_else(|| {
            MiddlewareError::InvalidConstraint("plan revision overflow".to_owned())
        })?;
        let digest_prefix = content_digest
            .as_hex()
            .get(..12)
            .unwrap_or(content_digest.as_hex());
        let proposal_id = format!(
            "plan-proposal-{}-r{revision}-{digest_prefix}",
            active.sandbox.slug().as_str()
        );

        let expected_binding = AuthorizationBinding {
            module_digest: request.module_digest,
            tool_id: PLAN_APPROVAL_TOOL_ID.to_owned(),
            finalized_op_digest: content_digest.clone(),
            resolved_resource_ids: vec![active.sandbox.sandbox_root_handle().clone()],
            logical_call_id: request.logical_call_id,
            session_id: active.session_id,
            branch_id: active.branch_id,
            lease_epoch: request.epochs.lease_epoch,
            policy_epoch: request.epochs.policy_epoch,
            capability_epoch: request.epochs.capability_epoch,
        };

        let proposal = PlanProposal {
            proposal_id,
            session_id: active.session_id,
            branch_id: active.branch_id,
            turn_id: request.turn_id,
            sandbox: active.sandbox.clone(),
            title,
            content: request.content,
            content_digest,
            submitted_at_unix_ms: request.submitted_at_unix_ms,
            revision,
            previous_mode: active.previous_mode,
            pre_plan_model: active.pre_plan_model.clone(),
            expected_binding,
        };

        *self = Self::AwaitingReview(proposal.clone());
        Ok(proposal)
    }

    /// Approve the pending [`PlanProposal`] strictly from a verified R16 [`ApprovalDecision`]
    /// (`AwaitingReview -> Approved`).
    ///
    /// Enforces:
    /// - Current state MUST be [`Self::AwaitingReview`].
    /// - Decision MUST be `ApprovedOnce` or `ApprovedForScope` (never `Denied`).
    /// - Returned [`AuthorizationBinding`] MUST match `proposal.expected_binding` bit-for-bit
    ///   (including `finalized_op_digest == proposal.content_digest`, `session_id`, `branch_id`).
    /// - Live [`PlanApprovalEpochs`] (`lease_epoch`, `policy_epoch`, `capability_epoch`) MUST
    ///   match the binding epochs so stale approvals after policy/lease changes fail closed.
    /// - `ApprovedForScope` with a session scope MUST match the proposal's exact session & branch.
    pub fn approve_plan(
        &mut self,
        decision: &ApprovalDecision,
        live_epochs: PlanApprovalEpochs,
        settings: &PlanModeSettings,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> Result<ApprovePlanOutcome, MiddlewareError> {
        let Self::AwaitingReview(proposal) = self else {
            return Err(MiddlewareError::InvalidPlanTransition {
                from: self.state_name().to_owned(),
                action: "approve_plan".to_owned(),
                reason: "plan approval is only legal from `awaiting_review` state".to_owned(),
            });
        };

        let (binding, approved_at_unix_ms) = match decision {
            ApprovalDecision::ApprovedOnce {
                binding,
                decided_at_unix_ms,
            } => (binding, *decided_at_unix_ms),
            ApprovalDecision::ApprovedForScope {
                binding,
                scope,
                decided_at_unix_ms,
            } => {
                match scope {
                    ExecutionContextScope::Session {
                        session_id,
                        branch_id,
                    } => {
                        if *session_id != proposal.session_id || *branch_id != proposal.branch_id {
                            return Err(MiddlewareError::PlanApprovalRejected {
                                reason:
                                    "ApprovedForScope session/branch does not match pending proposal"
                                        .to_owned(),
                            });
                        }
                    }
                    ExecutionContextScope::UserGlobal
                    | ExecutionContextScope::Profile { .. }
                    | ExecutionContextScope::Project { .. } => {
                        return Err(MiddlewareError::PlanApprovalRejected {
                            reason: format!(
                                "ApprovedForScope for plan approval requires an exact Session scope, got `{}`",
                                scope.scope_key()
                            ),
                        });
                    }
                }
                (binding, *decided_at_unix_ms)
            }
            ApprovalDecision::Denied { reason, .. } => {
                return Err(MiddlewareError::PlanApprovalRejected {
                    reason: format!("trusted approval channel denied plan: {reason}"),
                });
            }
        };

        verify_proposal_binding(proposal, binding, live_epochs)?;

        let autosave_payload = if settings.autosave {
            Some(PlanAutosavePayload::build(
                proposal.sandbox.slug().clone(),
                proposal.title.clone(),
                proposal.content.clone(),
                proposal.sandbox.local_url(),
                settings.autosave_dir.as_ref(),
            )?)
        } else {
            None
        };

        let model_transition = PlanModelTransition::calculate_exit(
            current_model,
            proposal.pre_plan_model.as_ref(),
            settings,
            is_streaming,
        );

        let approved_plan = ApprovedPlan {
            proposal_id: proposal.proposal_id.clone(),
            session_id: proposal.session_id,
            branch_id: proposal.branch_id,
            sandbox: proposal.sandbox.clone(),
            title: proposal.title.clone(),
            content: proposal.content.clone(),
            content_digest: proposal.content_digest.clone(),
            approved_at_unix_ms,
            approval_binding: binding.clone(),
            autosave_payload: autosave_payload.clone(),
            restored_mode: proposal.previous_mode,
            pre_plan_model: proposal.pre_plan_model.clone(),
        };

        let handoff = approved_plan.to_handoff();
        let protected_plan_paths = handoff.protected_plan_paths().to_vec();
        let restored_mode = approved_plan.restored_mode;

        *self = Self::Approved(approved_plan.clone());

        Ok(ApprovePlanOutcome {
            approved_plan,
            handoff,
            autosave_payload,
            model_transition,
            restored_mode,
            protected_plan_paths,
        })
    }

    /// Reject a pending [`PlanProposal`] with human reviewer feedback, returning to
    /// [`Self::Planning`] so the agent can revise `local://<slug>-plan.md`.
    pub fn reject_plan_with_feedback(
        &mut self,
        feedback: impl Into<String>,
    ) -> Result<ActivePlanSession, MiddlewareError> {
        let Self::AwaitingReview(proposal) = self else {
            return Err(MiddlewareError::InvalidPlanTransition {
                from: self.state_name().to_owned(),
                action: "reject_plan_with_feedback".to_owned(),
                reason: "plan rejection is only legal from `awaiting_review` state".to_owned(),
            });
        };

        let feedback = feedback.into();
        let trimmed = feedback.trim();
        if trimmed.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "rejection feedback must not be empty".to_owned(),
            ));
        }
        if trimmed.len() > MAX_PLAN_FEEDBACK_BYTES {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "rejection feedback length {} exceeds max {MAX_PLAN_FEEDBACK_BYTES} bytes",
                trimmed.len()
            )));
        }
        if proposal.revision > MAX_PLAN_REVISIONS {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "plan revision count {} exceeds max {MAX_PLAN_REVISIONS}",
                proposal.revision
            )));
        }

        let session = ActivePlanSession {
            session_id: proposal.session_id,
            branch_id: proposal.branch_id,
            sandbox: proposal.sandbox.clone(),
            entered_at_unix_ms: proposal.submitted_at_unix_ms,
            previous_mode: proposal.previous_mode,
            pre_plan_model: proposal.pre_plan_model.clone(),
            revision_count: proposal.revision,
            latest_feedback: Some(trimmed.to_owned()),
        };

        *self = Self::Planning(session.clone());
        Ok(session)
    }

    /// Apply a complete R16 [`ApprovalDecision`] returned by [`oms_sdk::TrustedApprovalChannel`]:
    /// - `ApprovedOnce` / `ApprovedForScope` -> [`Self::approve_plan`]
    /// - `Denied { hard_denial: false, reason, .. }` -> [`Self::reject_plan_with_feedback`]
    /// - `Denied { hard_denial: true, .. }` -> [`Self::exit_plan_mode`] (cancels Plan Mode)
    pub fn apply_trusted_review_decision(
        &mut self,
        decision: &ApprovalDecision,
        live_epochs: PlanApprovalEpochs,
        settings: &PlanModeSettings,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> Result<PlanReviewOutcome, MiddlewareError> {
        if !matches!(self, Self::AwaitingReview(_)) {
            return Err(MiddlewareError::InvalidPlanTransition {
                from: self.state_name().to_owned(),
                action: "apply_trusted_review_decision".to_owned(),
                reason: "trusted review decisions require `awaiting_review` state".to_owned(),
            });
        }

        match decision {
            ApprovalDecision::ApprovedOnce { .. } | ApprovalDecision::ApprovedForScope { .. } => {
                let outcome = self.approve_plan(
                    decision,
                    live_epochs,
                    settings,
                    current_model,
                    is_streaming,
                )?;
                Ok(PlanReviewOutcome::Approved(Box::new(outcome)))
            }
            ApprovalDecision::Denied {
                reason,
                hard_denial: false,
                ..
            } => {
                let feedback = if reason.trim().is_empty() {
                    "Plan rejected by reviewer; please revise and resubmit.".to_owned()
                } else {
                    reason.clone()
                };
                let session = self.reject_plan_with_feedback(feedback)?;
                Ok(PlanReviewOutcome::RevisionRequested(Box::new(session)))
            }
            ApprovalDecision::Denied {
                hard_denial: true, ..
            } => {
                let exit = self.exit_plan_mode(settings, current_model, is_streaming);
                Ok(PlanReviewOutcome::Cancelled(Box::new(exit)))
            }
        }
    }

    /// Exit Plan Mode to [`Self::Inactive`], computing the deterministic model restoration
    /// transition and restored [`AgentMode`].
    pub fn exit_plan_mode(
        &mut self,
        settings: &PlanModeSettings,
        current_model: Option<&ModelSelectionSnapshot>,
        is_streaming: bool,
    ) -> ExitPlanModeOutcome {
        let previous_state_name = self.state_name();
        let (restored_mode, pre_plan_model) = match self {
            Self::Inactive => (AgentMode::Normal, None),
            Self::Planning(active) => (active.previous_mode, active.pre_plan_model.as_ref()),
            Self::AwaitingReview(proposal) => {
                (proposal.previous_mode, proposal.pre_plan_model.as_ref())
            }
            Self::Approved(approved) => (approved.restored_mode, approved.pre_plan_model.as_ref()),
        };

        let model_transition = PlanModelTransition::calculate_exit(
            current_model,
            pre_plan_model,
            settings,
            is_streaming,
        );

        *self = Self::Inactive;
        ExitPlanModeOutcome {
            restored_mode,
            model_transition,
            previous_state_name,
        }
    }

    /// Reconcile the active model if the `plan` role is reassigned mid-planning, preserving
    /// the original pre-plan model snapshot for exit restoration.
    pub fn reconcile_plan_model(
        &self,
        current_model: Option<&ModelSelectionSnapshot>,
        resolved_plan_model: Option<&ResolvedPlanModel>,
        settings: &PlanModeSettings,
        is_streaming: bool,
    ) -> PlanModelTransition {
        let pre_plan_model = match self {
            Self::Planning(active) => active.pre_plan_model.as_ref(),
            Self::AwaitingReview(proposal) => proposal.pre_plan_model.as_ref(),
            Self::Inactive | Self::Approved(_) => return PlanModelTransition::None,
        };
        PlanModelTransition::calculate_reconcile(
            current_model,
            resolved_plan_model,
            pre_plan_model,
            settings,
            is_streaming,
        )
    }

    /// Return the writable [`PlanSandbox`] ONLY while actively in [`Self::Planning`].
    ///
    /// Returns `None` in `Inactive`, `AwaitingReview` (frozen!), and `Approved`.
    pub const fn active_writable_sandbox(&self) -> Option<&PlanSandbox> {
        match self {
            Self::Planning(active) => Some(&active.sandbox),
            Self::Inactive | Self::AwaitingReview(_) | Self::Approved(_) => None,
        }
    }

    /// Compaction protection metadata preserving active or approved plan files across compaction.
    pub fn compaction_protection(&self) -> PlanCompactionProtection {
        match self {
            Self::Inactive => PlanCompactionProtection::empty(),
            Self::Planning(active) => PlanCompactionProtection::from_sandbox(&active.sandbox, None),
            Self::AwaitingReview(proposal) => {
                PlanCompactionProtection::from_sandbox(&proposal.sandbox, None)
            }
            Self::Approved(approved) => {
                let autosave_path = approved
                    .autosave_payload
                    .as_ref()
                    .map(|payload| &payload.relative_path);
                PlanCompactionProtection::from_sandbox(&approved.sandbox, autosave_path)
            }
        }
    }

    /// Canonical list of active plan paths protected across compaction (`local://PLAN.md`,
    /// `local://<slug>-plan.md`, and optional `.oms/plans/<slug>.md`).
    pub fn protected_plan_paths(&self) -> Vec<String> {
        self.compaction_protection().protected_plan_paths
    }

    /// Produce an [`ApprovedPlanHandoff`] ONLY when in [`Self::Approved`]; returns `None` for
    /// `Inactive`, `Planning`, and `AwaitingReview` so unapproved drafts are never handed off.
    pub fn approved_handoff(&self) -> Option<ApprovedPlanHandoff> {
        match self {
            Self::Approved(approved) => Some(approved.to_handoff()),
            Self::Inactive | Self::Planning(_) | Self::AwaitingReview(_) => None,
        }
    }
}

fn verify_proposal_binding(
    proposal: &PlanProposal,
    binding: &AuthorizationBinding,
    live_epochs: PlanApprovalEpochs,
) -> Result<(), MiddlewareError> {
    if binding != &proposal.expected_binding {
        return Err(MiddlewareError::PlanApprovalRejected {
            reason:
                "approval binding does not match pending plan proposal digest, identity, or epochs"
                    .to_owned(),
        });
    }
    if binding.finalized_op_digest != proposal.content_digest {
        return Err(MiddlewareError::PlanApprovalRejected {
            reason: "approval finalized_op_digest does not match proposal content digest"
                .to_owned(),
        });
    }
    if binding.lease_epoch != live_epochs.lease_epoch
        || binding.policy_epoch != live_epochs.policy_epoch
        || binding.capability_epoch != live_epochs.capability_epoch
    {
        return Err(MiddlewareError::PlanApprovalRejected {
            reason: "approval epochs are stale relative to live lease/policy/capability epochs"
                .to_owned(),
        });
    }
    Ok(())
}
