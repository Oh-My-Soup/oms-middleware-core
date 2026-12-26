//! Public data types, policy enums, validated plan artifacts, and checklist extraction helpers
//! for [`crate::PrewalkController`].

use oms_contracts::{
    AuthorizationBinding, BranchId, ContentDigest, ResourceHandleId, SessionId, ThinkingEffort,
};
use serde::{Deserialize, Serialize};

use crate::{
    error::MiddlewareError,
    modes::AgentMode,
    plan_mode::{MAX_PLAN_CONTENT_BYTES, strip_inline_markdown},
    prewalk::classifier::PrewalkClassificationDecision,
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
    /// Fail closed: hold in [`PrewalkPhase::PlanReady`] until explicitly approved with a
    /// verified plan [`ContentDigest`] and R16 [`oms_contracts::ApprovalDecision`].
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

/// Configuration for [`crate::PrewalkController`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewalkConfig {
    pub auto_policy: AutoPrewalkPolicy,
    pub approval_policy: PrewalkApprovalPolicy,
    /// Target [`AgentMode`] activated after handoff (defaults to [`AgentMode::Normal`]).
    pub handoff_mode: AgentMode,
    /// When `true`, requires explicit matching `provider_id` on planner and edit targets
    /// (blocks cross-provider and unknown-provider handoffs fail-closed).
    pub offline_mode: bool,
    /// Optional single plan file path permitted for writes during the prewalk planning phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_plan_write_path: Option<String>,
    /// Optional opaque root handle confining plan writes during [`PrewalkPhase::Armed`]
    /// (defaults to [`crate::DEFAULT_PLAN_SANDBOX_ROOT_HANDLE`], `"plan-sandbox"`).
    ///
    /// Must never be `"workspace"`, which remains strictly read-only throughout Prewalk planning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_plan_root_handle: Option<ResourceHandleId>,
}

impl Default for PrewalkConfig {
    fn default() -> Self {
        Self {
            auto_policy: AutoPrewalkPolicy::Off,
            approval_policy: PrewalkApprovalPolicy::RequireValidation,
            handoff_mode: AgentMode::Normal,
            offline_mode: false,
            allowed_plan_write_path: None,
            allowed_plan_root_handle: None,
        }
    }
}

/// Typed lifecycle state of a one-shot [`crate::PrewalkController`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum PrewalkPhase {
    #[default]
    Idle,
    /// Read-only planning phase armed for `(session_id, branch_id)` awaiting a validated artifact.
    Armed {
        session_id: SessionId,
        branch_id: BranchId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        planner_model: Option<PrewalkTargetModel>,
        edit_target: PrewalkTargetModel,
        approval_policy: PrewalkApprovalPolicy,
        armed_at_unix_ms: u64,
        plan_nudge_sent: bool,
        continue_nudges_sent: u8,
    },
    /// Plan artifact validated and frozen awaiting R16 trusted approval (`RequireValidation`).
    PlanReady {
        session_id: SessionId,
        branch_id: BranchId,
        proposal_id: String,
        artifact: PrewalkArtifact,
        expected_binding: AuthorizationBinding,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        planner_model: Option<PrewalkTargetModel>,
        edit_target: PrewalkTargetModel,
    },
    /// One-shot handoff completed; edit model is now active and workspace mutations are permitted.
    HandedOff {
        session_id: SessionId,
        branch_id: BranchId,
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

/// Outcome of [`crate::PrewalkController::classify_and_maybe_arm`].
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

/// Outcome of [`crate::PrewalkController::submit_plan_artifact`].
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

pub(super) fn build_handoff_outcome(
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
