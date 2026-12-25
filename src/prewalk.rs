//! One-shot Prewalk controller (`PrewalkController`) coordinating:
//! `read-only plan phase -> validated plan artifact -> automatic handoff to edit model`,
//! including `plan-yolo` auto-approve policy and pluggable prewalk complexity classification
//! (`AgentMode::Prewalk`, `[P1-07]`).

mod classifier;

use std::{
    collections::BTreeMap,
    sync::{Arc, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, CapabilitySpec, ContentDigest, ExecutionContextScope, MiddlewareProposal,
    ModuleIdentity, PromptContribution, PromptRegion, SchedulingClass, SessionId, ThinkingEffort,
    ToolInvocation, TrustClass,
};
use oms_sdk::{Middleware, SdkError};
use serde::{Deserialize, Serialize};

pub use self::classifier::{
    AUTO_PREWALK_MIN_PROBABILITY_BPS, HeuristicPrewalkClassifier, PrewalkClassificationDecision,
    PrewalkClassificationInput, PrewalkComplexityClassifier, PrewalkRoute,
};
use crate::{
    error::MiddlewareError,
    modes::AgentMode,
    plan_mode::{MAX_PLAN_CONTENT_BYTES, strip_inline_markdown},
};

/// Maximum continuation nudges emitted during a single prewalk plan phase (`CS-37`).
pub const MAX_PREWALK_CONTINUE_NUDGES: u8 = 2;

/// Maximum checklist items extracted from a prewalk plan artifact (`CS-37`).
pub const MAX_PREWALK_CHECKLIST_ITEMS: usize = 256;

/// Policy governing `prewalk.auto` task classification and arming.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoPrewalkPolicy {
    /// Auto-prewalk disabled; only explicit `/prewalk` arms a handoff.
    #[default]
    Off,
    /// Classify tasks and emit a suggestion notice without arming automatically.
    Suggest,
    /// Arm prewalk automatically when `P(prewalk) >= threshold`.
    On,
    /// Escalate to the configured planner model before handing off back to the edit model.
    Escalate,
}

/// Approval policy governing transition from a validated prewalk plan artifact to edit handoff.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrewalkApprovalPolicy {
    /// Fail closed: hold in [`PrewalkPhase::PlanReady`] until explicitly approved by the caller.
    #[default]
    RequireValidation,
    /// `plan-yolo` policy: structurally validate the plan artifact and immediately hand off
    /// to the edit model without waiting for interactive approval.
    PlanYoloAutoApprove,
}

/// Model & reasoning-effort target used for planner and edit phases of prewalk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewalkTargetModel {
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_effort: Option<ThinkingEffort>,
}

impl PrewalkTargetModel {
    /// Construct a validated [`PrewalkTargetModel`].
    pub fn new(
        model_id: impl Into<String>,
        provider_id: Option<String>,
        thinking_effort: Option<ThinkingEffort>,
    ) -> Result<Self, MiddlewareError> {
        let model_id = model_id.into();
        let trimmed = model_id.trim();
        if trimmed.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "prewalk target model_id must not be empty".to_owned(),
            ));
        }
        Ok(Self {
            model_id: trimmed.to_owned(),
            provider_id: provider_id
                .map(|prov| prov.trim().to_owned())
                .filter(|prov| !prov.is_empty()),
            thinking_effort,
        })
    }

    /// Returns `true` when `self` and `other` select the exact same model, provider, and effort.
    pub fn is_same_selection(&self, other: &Self) -> bool {
        self.model_id == other.model_id
            && self.provider_id == other.provider_id
            && self.thinking_effort == other.thinking_effort
    }
}

/// Validated, immutable plan artifact produced at the end of a prewalk read-only planning phase.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewalkArtifact {
    pub title: String,
    pub plan_url: String,
    pub content: String,
    pub content_digest: ContentDigest,
    pub checklist_items: Vec<String>,
    pub created_at_unix_ms: u64,
}

impl PrewalkArtifact {
    /// Validate plan content fail-closed and extract actionable checklist items.
    ///
    /// Rejects blank content, content exceeding [`MAX_PLAN_CONTENT_BYTES`], or drafts lacking
    /// at least one concrete checklist or numbered step.
    pub fn validate_and_build(
        supplied_title: Option<&str>,
        plan_url: impl Into<String>,
        content: impl Into<String>,
        created_at_unix_ms: u64,
    ) -> Result<Self, MiddlewareError> {
        let plan_url = plan_url.into();
        let trimmed_url = plan_url.trim();
        if trimmed_url.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "prewalk plan_url must not be empty".to_owned(),
            ));
        }
        let content = content.into();
        if content.trim().is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "prewalk plan content must not be empty".to_owned(),
            ));
        }
        if content.len() > MAX_PLAN_CONTENT_BYTES {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "prewalk plan content length {} exceeds max {MAX_PLAN_CONTENT_BYTES} bytes",
                content.len()
            )));
        }

        let checklist_items = extract_checklist_items(&content);
        if checklist_items.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "prewalk plan artifact must contain at least one actionable checklist or numbered step"
                    .to_owned(),
            ));
        }

        let title = resolve_artifact_title(supplied_title, &content);
        let content_digest = ContentDigest::sha256_of(content.as_bytes());
        Ok(Self {
            title,
            plan_url: trimmed_url.to_owned(),
            content,
            content_digest,
            checklist_items,
            created_at_unix_ms,
        })
    }
}

/// Configuration for [`PrewalkController`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewalkConfig {
    pub auto_policy: AutoPrewalkPolicy,
    pub approval_policy: PrewalkApprovalPolicy,
    /// Target [`AgentMode`] activated after handoff (defaults to [`AgentMode::Normal`]).
    pub handoff_mode: AgentMode,
    /// When `true`, blocks cross-provider handoffs (offline mode safety).
    pub offline_mode: bool,
    /// Optional single plan file path permitted for writes during the prewalk planning phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_plan_write_path: Option<String>,
}

impl Default for PrewalkConfig {
    fn default() -> Self {
        Self {
            auto_policy: AutoPrewalkPolicy::Off,
            approval_policy: PrewalkApprovalPolicy::RequireValidation,
            handoff_mode: AgentMode::Normal,
            offline_mode: false,
            allowed_plan_write_path: None,
        }
    }
}

/// Typed lifecycle state of a one-shot [`PrewalkController`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum PrewalkPhase {
    #[default]
    Idle,
    /// Read-only planning phase armed and waiting for a validated [`PrewalkArtifact`].
    Armed {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        planner_model: Option<PrewalkTargetModel>,
        edit_target: PrewalkTargetModel,
        approval_policy: PrewalkApprovalPolicy,
        armed_at_unix_ms: u64,
        plan_nudge_sent: bool,
        continue_nudges_sent: u8,
    },
    /// Plan artifact validated and frozen awaiting explicit approval (`RequireValidation`).
    PlanReady {
        artifact: PrewalkArtifact,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        planner_model: Option<PrewalkTargetModel>,
        edit_target: PrewalkTargetModel,
    },
    /// One-shot handoff completed; edit model is now active and workspace mutations are permitted.
    HandedOff {
        artifact: PrewalkArtifact,
        active_edit_model: PrewalkTargetModel,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        restore_model: Option<PrewalkTargetModel>,
        handed_off_at_unix_ms: u64,
        auto_approved_by_plan_yolo: bool,
    },
    /// Prewalk was explicitly disarmed prior to handoff.
    Disarmed { reason: String },
}

impl PrewalkPhase {
    pub const fn phase_name(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Armed { .. } => "armed",
            Self::PlanReady { .. } => "plan_ready",
            Self::HandedOff { .. } => "handed_off",
            Self::Disarmed { .. } => "disarmed",
        }
    }
}

/// Outcome of [`PrewalkController::classify_and_maybe_arm`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum PrewalkAutoOutcome {
    Disabled,
    Suggested {
        decision: PrewalkClassificationDecision,
    },
    NotArmed {
        decision: PrewalkClassificationDecision,
        reason: String,
    },
    Armed {
        decision: PrewalkClassificationDecision,
        escalated_to_planner: bool,
    },
}

/// Outcome of [`PrewalkController::submit_plan_artifact`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum PrewalkSubmitOutcome {
    AwaitingApproval(PrewalkArtifact),
    HandedOff(PrewalkHandoffOutcome),
}

/// Concrete edit-model handoff instructions emitted when Prewalk transitions to implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewalkHandoffOutcome {
    pub artifact: PrewalkArtifact,
    pub switch_to_model: PrewalkTargetModel,
    pub next_mode: AgentMode,
    pub handoff_prompt: String,
    pub auto_approved_by_plan_yolo: bool,
}

#[derive(Debug)]
struct PrewalkInnerState {
    config: PrewalkConfig,
    phase: PrewalkPhase,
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

    /// Arm a one-shot prewalk read-only planning phase (`Idle | Disarmed -> Armed`).
    ///
    /// Fails closed if already `HandedOff` (one-shot guarantee; call [`Self::reset_for_new_session`]
    /// for a new task), if already `Armed`/`PlanReady`, if `planner_model` and `edit_target`
    /// would be a no-op switch, or if `offline_mode` forbids cross-provider switches.
    pub fn arm(
        &self,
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
            if guard.config.offline_mode
                && planner.provider_id.is_some()
                && edit_target.provider_id.is_some()
                && planner.provider_id != edit_target.provider_id
            {
                return Err(MiddlewareError::InvalidConstraint(
                    "offline mode forbids cross-provider prewalk handoff".to_owned(),
                ));
            }
        }
        let approval_policy = guard.config.approval_policy;
        guard.phase = PrewalkPhase::Armed {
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
    /// arm prewalk automatically when `decision.should_arm` is `true`.
    pub async fn classify_and_maybe_arm(
        &self,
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
        self.arm(planner_model, edit_target, now_unix_ms)?;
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

    /// Validate and submit the plan artifact produced during the read-only phase.
    ///
    /// - Under [`PrewalkApprovalPolicy::PlanYoloAutoApprove`]: validates the artifact and
    ///   immediately transitions `Armed -> HandedOff`, returning [`PrewalkSubmitOutcome::HandedOff`].
    /// - Under [`PrewalkApprovalPolicy::RequireValidation`]: transitions `Armed -> PlanReady`
    ///   and returns [`PrewalkSubmitOutcome::AwaitingApproval`].
    pub fn submit_plan_artifact(
        &self,
        supplied_title: Option<&str>,
        plan_url: impl Into<String>,
        content: impl Into<String>,
        now_unix_ms: u64,
    ) -> Result<PrewalkSubmitOutcome, MiddlewareError> {
        let artifact =
            PrewalkArtifact::validate_and_build(supplied_title, plan_url, content, now_unix_ms)?;
        let mut guard = self
            .state
            .write()
            .map_err(|_| MiddlewareError::InvalidConstraint("prewalk lock poisoned".into()))?;
        let PrewalkPhase::Armed {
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
                    artifact,
                    active_edit_model: edit_target,
                    restore_model: planner_model,
                    handed_off_at_unix_ms: now_unix_ms,
                    auto_approved_by_plan_yolo: true,
                };
                Ok(PrewalkSubmitOutcome::HandedOff(handoff))
            }
            PrewalkApprovalPolicy::RequireValidation => {
                guard.phase = PrewalkPhase::PlanReady {
                    artifact: artifact.clone(),
                    planner_model,
                    edit_target,
                };
                Ok(PrewalkSubmitOutcome::AwaitingApproval(artifact))
            }
        }
    }

    /// Explicitly approve a validated plan in [`PrewalkPhase::PlanReady`] and execute the
    /// one-shot handoff to the edit model (`PlanReady -> HandedOff`).
    pub fn approve_handoff(
        &self,
        now_unix_ms: u64,
    ) -> Result<PrewalkHandoffOutcome, MiddlewareError> {
        let mut guard = self
            .state
            .write()
            .map_err(|_| MiddlewareError::InvalidConstraint("prewalk lock poisoned".into()))?;
        let PrewalkPhase::PlanReady {
            artifact,
            planner_model,
            edit_target,
        } = guard.phase.clone()
        else {
            return Err(MiddlewareError::InvalidLifecycleTransition {
                component: "prewalk",
                from: guard.phase.phase_name().to_owned(),
                action: "approve_handoff".to_owned(),
                reason: "handoff approval requires `plan_ready` phase".to_owned(),
            });
        };

        let handoff = build_handoff_outcome(
            artifact.clone(),
            edit_target.clone(),
            guard.config.handoff_mode,
            false,
        );
        guard.phase = PrewalkPhase::HandedOff {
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
        let (phase_name, restricted, class, allowed_plan_path) = {
            let guard = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("prewalk lock poisoned".into()))?;
            let restricted = matches!(
                guard.phase,
                PrewalkPhase::Armed { .. } | PrewalkPhase::PlanReady { .. }
            );
            let class = classify_tool_for_prewalk(&guard.tool_classes, invocation);
            (
                guard.phase.phase_name(),
                restricted,
                class,
                guard.config.allowed_plan_write_path.clone(),
            )
        };

        if !restricted || class == SchedulingClass::Read {
            return Ok(MiddlewareProposal::AllowUnchanged);
        }

        // Optional exact-path plan artifact exception while in `armed` (never in frozen `plan_ready`).
        if phase_name == "armed" && class == SchedulingClass::Write {
            if let Some(allowed) = allowed_plan_path {
                let requested_paths =
                    crate::path_extract::extract_paths_from_json(&invocation.arguments_json);
                if requested_paths.len() == 1
                    && requested_paths.first().is_some_and(|path| path == &allowed)
                {
                    return Ok(MiddlewareProposal::AllowUnchanged);
                }
            }
        }

        let hard_denial = phase_name == "armed";
        Ok(MiddlewareProposal::DenyEffect {
            reason: format!(
                "Prewalk ({phase_name}) denies {:?} tool `{}` until the plan artifact is validated and handed off to the edit model",
                class, invocation.tool_id
            ),
            hard_denial,
        })
    }

    async fn contribute_prompt(
        &self,
        _session_id: SessionId,
        _branch_id: BranchId,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let phase = self.phase();
        let (suffix, text) = match phase {
            PrewalkPhase::Armed { edit_target, .. } => (
                "armed",
                format!(
                    "Prewalk read-only planning phase active. Inspect files read-only and produce a structured plan checklist before handing off to edit model `{}`.",
                    edit_target.model_id
                ),
            ),
            PrewalkPhase::PlanReady { artifact, .. } => (
                "plan-ready",
                format!(
                    "Prewalk plan `{}` ({}, {} checklist items) is ready and frozen awaiting handoff approval.",
                    artifact.title,
                    artifact.plan_url,
                    artifact.checklist_items.len()
                ),
            ),
            PrewalkPhase::HandedOff {
                artifact,
                active_edit_model,
                ..
            } => (
                "handed-off",
                format!(
                    "Prewalk handoff active on edit model `{}`. Execute approved plan `{}` ({}, {} checklist items).",
                    active_edit_model.model_id,
                    artifact.title,
                    artifact.plan_url,
                    artifact.checklist_items.len()
                ),
            ),
            PrewalkPhase::Idle | PrewalkPhase::Disarmed { .. } => return Ok(Vec::new()),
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

/// Extract actionable Markdown checklist items (`- [ ] ...`, `* [x] ...`, or `1. ...`) from plan text.
pub fn extract_checklist_items(markdown: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut in_fence = false;

    for raw_line in markdown.lines() {
        if items.len() >= MAX_PREWALK_CHECKLIST_ITEMS {
            break;
        }
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }

        let extracted = trimmed
            .strip_prefix("- [ ] ")
            .or_else(|| trimmed.strip_prefix("- [x] "))
            .or_else(|| trimmed.strip_prefix("- [X] "))
            .or_else(|| trimmed.strip_prefix("* [ ] "))
            .or_else(|| trimmed.strip_prefix("* [x] "))
            .or_else(|| trimmed.strip_prefix("* [X] "))
            .or_else(|| strip_numbered_list_prefix(trimmed));

        if let Some(body) = extracted {
            let clean = strip_inline_markdown(body);
            if !clean.is_empty() {
                items.push(clean);
            }
        }
    }

    items
}

fn strip_numbered_list_prefix(line: &str) -> Option<&str> {
    let digit_end = line.bytes().take_while(u8::is_ascii_digit).count();
    if digit_end == 0 {
        return None;
    }
    let rest = line.get(digit_end..)?;
    let after_dot = rest
        .strip_prefix(". ")
        .or_else(|| rest.strip_prefix(") "))?;
    Some(after_dot)
}

fn resolve_artifact_title(supplied: Option<&str>, content: &str) -> String {
    if let Some(raw) = supplied {
        let clean = strip_inline_markdown(raw);
        if !clean.is_empty() {
            return clean;
        }
    }
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(heading) = trimmed.strip_prefix("# ") {
            let clean = strip_inline_markdown(heading);
            if !clean.is_empty() {
                return clean;
            }
        }
    }
    "Prewalk Plan".to_owned()
}

fn build_handoff_outcome(
    artifact: PrewalkArtifact,
    switch_to_model: PrewalkTargetModel,
    next_mode: AgentMode,
    auto_approved_by_plan_yolo: bool,
) -> PrewalkHandoffOutcome {
    let policy_label = if auto_approved_by_plan_yolo {
        "Plan-yolo auto-approved"
    } else {
        "Prewalk approved"
    };
    let handoff_prompt = format!(
        "{policy_label} plan `{}` ({}) with {} checklist step(s). Switch to `{}` and implement the plan cleanly.",
        artifact.title,
        artifact.plan_url,
        artifact.checklist_items.len(),
        switch_to_model.model_id
    );
    PrewalkHandoffOutcome {
        artifact,
        switch_to_model,
        next_mode,
        handoff_prompt,
        auto_approved_by_plan_yolo,
    }
}

fn classify_tool_for_prewalk(
    tool_classes: &BTreeMap<String, SchedulingClass>,
    invocation: &ToolInvocation,
) -> SchedulingClass {
    let mut class = if let Some(&registered) = tool_classes.get(&invocation.tool_id) {
        registered
    } else if invocation.granted_capabilities.is_empty() {
        SchedulingClass::Exec
    } else {
        SchedulingClass::Read
    };

    for capability in &invocation.granted_capabilities {
        let cap_class = capability_class(capability);
        if rank(cap_class) > rank(class) {
            class = cap_class;
        }
    }
    class
}

const fn rank(class: SchedulingClass) -> u8 {
    match class {
        SchedulingClass::Read => 0,
        SchedulingClass::Write => 1,
        SchedulingClass::Exec => 2,
    }
}

fn capability_class(root: &CapabilitySpec) -> SchedulingClass {
    let mut class = SchedulingClass::Read;
    let mut pending = vec![root];
    while let Some(cap) = pending.pop() {
        match cap {
            CapabilitySpec::FsRead { .. }
            | CapabilitySpec::SessionRead { .. }
            | CapabilitySpec::ArtifactRead { .. } => {}
            CapabilitySpec::FsWrite { .. } | CapabilitySpec::SessionAppend { .. } => {
                if rank(SchedulingClass::Write) > rank(class) {
                    class = SchedulingClass::Write;
                }
            }
            CapabilitySpec::ProcessSpawn { .. }
            | CapabilitySpec::NetworkConnect { .. }
            | CapabilitySpec::SecretUse { .. } => return SchedulingClass::Exec,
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
