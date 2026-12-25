//! `oms-middleware-core` — Core OMS v2 Slot 5 middleware components (RFC-0001 v5 §4.4 Slot 5, R15):
//!
//! 1. [`ShakeCompaction`] (`shake`): 4-stage surgical compaction with widened `u128` 80% integer
//!    hysteresis (`5 * retained_cost <= 4 * context_limit`), immutable [`CompactionOverlay`],
//!    atomic exchange preservation, and stale-revision / infeasible-budget rejection.
//! 2. [`HandoffCompaction`] (`handoff`): cache-friendly side-request handoff planner emitting
//!    immutable [`CompactionEpochBoundary`] prompt contributions.
//! 3. [`SnapcompactPlanner`] (`snapcompact`): provider-aware bitmap archive grid planner with
//!    exact integer >=25% CJK auto-switching (`4 * wide_chars >= total_chars`), foveation
//!    (3 HQ head + denser middle + 3 HQ tail), and strict `MAX_FRAMES_DEFAULT = 80` + byte caps.
//! 4. [`TtsrRuleEngine`] (`ttsr`): bounded, deterministic regex rule triggers emitting immutable
//!    [`oms_contracts::MiddlewareProposal`]s and [`oms_contracts::PromptContribution`]s.
//! 5. [`ModeGateMiddleware`] (`modes`): `AgentMode::{Normal, Plan, Goal, Prewalk}` tool gate.
//! 6. [`PlanModeState`] (`plan_mode`): full typed Plan Mode lifecycle (`Inactive`, `Planning`,
//!    `AwaitingReview`, `Approved`), exact-file `<slug>-plan.md` sandbox confinement, R16
//!    trusted approval channel verification, `.oms/plans/<slug>.md` autosave payloads, compaction
//!    protection metadata, [`ApprovedPlanHandoff`], and deterministic [`PlanModelTransition`].

#![forbid(unsafe_code)]

pub mod error;
pub mod handoff;
pub mod modes;
pub mod plan_mode;
pub mod shake;
pub mod snapcompact;
pub mod ttsr;

pub use error::MiddlewareError;
pub use handoff::{
    CompactionEpochBoundary, DEFAULT_HANDOFF_PROMPT, HandoffCompaction, HandoffConfig,
    HandoffHookInput, HandoffHookOutcome, HandoffMode, HandoffPlanRequest, HandoffSideRequest,
    LocalHandoffRequest, LocalHandoffResult,
};
pub use modes::{AgentMode, ModeGateMiddleware, PrewalkTransitionSignal};
pub use plan_mode::{
    ActivePlanSession, ApprovePlanOutcome, ApprovedPlan, ApprovedPlanHandoff,
    DEFAULT_PLAN_AUTOSAVE_DIR, DEFAULT_PLAN_SANDBOX_ROOT_HANDLE, EnterPlanModeOutcome,
    EnterPlanModeRequest, ExitPlanModeOutcome, LOCAL_PLAN_ALIAS_URL, LOCAL_PLAN_SCHEME,
    MAX_AUTOSAVE_CANDIDATES, MAX_PLAN_CONTENT_BYTES, MAX_PLAN_FEEDBACK_BYTES, MAX_PLAN_REVISIONS,
    MAX_PLAN_SLUG_LEN, MAX_PLAN_TITLE_LEN, ModelSelectionSnapshot, PLAN_APPROVAL_TOOL_ID,
    PlanApprovalEpochs, PlanAutosavePayload, PlanCompactionProtection, PlanHeading,
    PlanModeSettings, PlanModeState, PlanModelTransition, PlanProposal, PlanReviewLiveContext,
    PlanReviewOutcome, PlanSandbox, PlanSlug, PlanThinkingEffort, ResolvedPlanModel,
    SubmitPlanProposalRequest, autosave_candidate_path, autosave_relative_path, resolve_plan_title,
    sanitize_autosave_slug, strip_inline_markdown,
};
pub use shake::{
    CompactionOverlay, EntryOverlayAction, ShakeCompaction, ShakeCompactionResult, ShakeConfig,
    ShakeRequest, ShakeStage, estimate_block_tokens, estimate_message_cost,
    estimate_message_tokens, estimate_transcript_tokens, fits_hysteresis_budget,
    hysteresis_target_budget, should_trigger_compaction,
};
pub use snapcompact::{
    DEFAULT_BYTE_BUDGET, DEFAULT_FRAME_BYTES_ESTIMATE, DENSE_FRAME_BYTES_ESTIMATE,
    FrameQualityTier, HQ_HEAD_FRAMES, HQ_TAIL_FRAMES, MAX_FRAMES_DEFAULT, PlannedFrame,
    ProviderFamily, SnapShape, SnapShapeGeometry, SnapcompactConfig, SnapcompactPlan,
    SnapcompactPlanner, is_cjk_or_wide_char,
};
pub use ttsr::{
    DEFAULT_MAX_INPUT_BYTES, DEFAULT_MAX_MATCHES_PER_EVAL,
    DEFAULT_MAX_QUEUED_CONTRIBUTIONS_PER_SCOPE, DEFAULT_MAX_QUEUED_CONTRIBUTIONS_TOTAL,
    DEFAULT_MAX_RULES, DEFAULT_REGEX_SIZE_LIMIT, TtsrAction, TtsrEvaluation, TtsrLimits, TtsrRule,
    TtsrRuleEngine,
};

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const MODULE_ID: &str = "oms/middleware-core";

/// Canonical OMS publisher identifier advertised in `oms-module.toml`.
pub const PUBLISHER_ID: &str = "oms-dev";

/// Semantic package version of `oms-middleware-core`.
pub const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Embedded `oms-module.toml` manifest for this middleware module.
pub fn module_manifest_toml() -> &'static str {
    include_str!("../oms-module.toml")
}
