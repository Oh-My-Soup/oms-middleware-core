//! `oms-middleware-core` — Core OMS v2 Slot 5 middleware components (RFC-0001 v5 §4.4 Slot 5, R15):
//!
//! 1. [`ShakeCompaction`] (`shake`): 4-stage surgical compaction with widened `u128` 80% integer
//!    hysteresis (`5 * retained_cost <= 4 * context_limit`), immutable [`CompactionOverlay`],
//!    explicit `/shake [elide|images|thinking]` modes, stale-read superseding, useless-result
//!    pruning, and deterministic [`ShakeDelta`] accounting.
//! 2. [`HandoffCompaction`] (`handoff`): cache-friendly side-request handoff planner emitting
//!    immutable [`CompactionEpochBoundary`] prompt contributions.
//! 3. [`SnapcompactPlanner`] (`snapcompact`): provider-aware bitmap archive grid planner with
//!    exact integer >=25% CJK auto-switching (`4 * wide_chars >= total_chars`), foveation
//!    (3 HQ head + denser middle + 3 HQ tail), and strict `MAX_FRAMES_DEFAULT = 80` + byte caps.
//! 4. [`TtsrRuleEngine`] (`ttsr`): bounded, deterministic regex, structural/AST-pattern, and
//!    pluggable-judge rule engine intercepting streaming deltas and pending tool-call invocations
//!    with [`RepeatMode`], [`InterruptMode`], path globs, and `oms ttsr` diagnostics.
//! 5. [`ModeGateMiddleware`] (`modes`): `AgentMode::{Normal, Plan, Goal, Prewalk}` tool gate.
//! 6. [`PlanModeState`] (`plan_mode`): full typed Plan Mode lifecycle (`Inactive`, `Planning`,
//!    `AwaitingReview`, `Approved`), exact-file `<slug>-plan.md` sandbox confinement, R16
//!    trusted approval channel verification, `.oms/plans/<slug>.md` autosave payloads, compaction
//!    protection metadata, [`ApprovedPlanHandoff`], and deterministic [`PlanModelTransition`].
//! 7. [`GoalController`] (`goal`): autonomous Goal Mode continuation controller with progress
//!    evaluator + no-progress circuit breaker, [`GoalTool`] (`oms_sdk::Tool`), hard token /
//!    wall-clock (`--max-time`) / USD-cost (`--warn-cost`, `--max-cost`) budgets, and
//!    `/guided-goal` checkpoint sessions.
//! 8. [`PrewalkController`] (`prewalk`): one-shot read-only plan phase -> validated plan artifact
//!    -> automatic handoff to edit model (including `plan-yolo` auto-approve policy & pluggable
//!    [`PrewalkComplexityClassifier`]).
//! 9. [`LoopController`] (`loop_mode`): bounded `/loop [count|duration] [--while|--until '<cmd>']`
//!    controller with wall-clock guard and pluggable [`LoopConditionEvaluator`].
//! 10. [`LspWritethroughMiddleware`] (`lsp_writethrough`) & [`BoardWriteGuardMiddleware`]
//!     (`board_guard`): zero-bloat decoupled hook traits ([`PostEditDiagnosticsHook`],
//!     [`TurfWriteGuardHook`]) and Slot 5 middleware adapters.

#![forbid(unsafe_code)]

pub mod board_guard;
pub mod error;
pub mod goal;
pub mod handoff;
pub mod loop_mode;
pub mod lsp_writethrough;
pub mod modes;
mod path_extract;
pub mod plan_mode;
pub mod prewalk;
pub mod shake;
pub mod snapcompact;
mod tool_class;
pub mod ttsr;

pub use board_guard::{
    BoardWriteGuardConfig, BoardWriteGuardMiddleware, DEFAULT_BOARD_FALLBACK_SCOPE,
    DEFAULT_BOARD_SCOPE_PREFIX, TurfBlockKind, TurfWriteDecision, TurfWriteGuardHook,
    TurfWriteRequest,
};
pub use error::MiddlewareError;
pub use goal::{
    DEFAULT_MAX_GOAL_CONTINUATION_TURNS, DEFAULT_NO_PROGRESS_LIMIT, DigestProgressEvaluator,
    GOAL_TOOL_ID, GoalBlocker, GoalBudgetBreach, GoalBudgetConfig, GoalContinuationDecision,
    GoalController, GoalId, GoalMilestone, GoalProgressEvaluator, GoalProgressVerdict, GoalRecord,
    GoalStatus, GoalTool, GoalToolDetails, GoalToolInput, GoalToolOperation, GoalUsageDelta,
    GoalUsageReport, GuidedGoalCheckpoint, GuidedGoalDraft, GuidedGoalPhase, GuidedGoalSession,
    MAX_GOAL_BLOCKERS, MAX_GOAL_CONTINUATION_TURNS, MAX_GOAL_COST_MICROS_USD, MAX_GOAL_CRITERIA,
    MAX_GOAL_ID_LEN, MAX_GOAL_MILESTONES, MAX_GOAL_OBJECTIVE_BYTES, MAX_GOAL_WALL_CLOCK_MS,
    MAX_GUIDED_CHECKPOINTS, MICROS_PER_USD, compute_turn_activity_digest, format_usd_micros,
    parse_duration_ms, parse_usd_micros,
};
pub use handoff::{
    CompactionEpochBoundary, DEFAULT_HANDOFF_PROMPT, HandoffCompaction, HandoffConfig,
    HandoffHookInput, HandoffHookOutcome, HandoffMode, HandoffPlanRequest, HandoffSideRequest,
    LocalHandoffRequest, LocalHandoffResult,
};
pub use loop_mode::{
    DEFAULT_HARD_MAX_LOOP_ITERATIONS, DEFAULT_LOOP_CONDITION_TIMEOUT_MS, LoopCommandOutcome,
    LoopConditionEvaluator, LoopConditionKind, LoopConditionSpec, LoopConditionVerdict, LoopConfig,
    LoopController, LoopLimit, LoopStatusSnapshot, LoopStepDecision, LoopStopReason,
    MAX_LOOP_CONDITION_CMD_BYTES, MAX_LOOP_DURATION_MS, MAX_LOOP_ITERATIONS, ParsedLoopCommand,
    interpret_condition_outcome, parse_loop_command,
};
pub use lsp_writethrough::{
    DEFAULT_MAX_POST_EDIT_DIAGNOSTICS, LspWritethroughConfig, LspWritethroughMiddleware,
    LspWritethroughOutcome, PostEditDiagnostic, PostEditDiagnosticSeverity,
    PostEditDiagnosticsHook, PostEditDiagnosticsReport, PostEditFileTarget,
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
pub use prewalk::{
    AUTO_PREWALK_MIN_PROBABILITY_BPS, AutoPrewalkPolicy, HeuristicPrewalkClassifier,
    MAX_PREWALK_CHECKLIST_ITEMS, MAX_PREWALK_CONTINUE_NUDGES, PREWALK_APPROVAL_TOOL_ID,
    PrewalkApprovalPolicy, PrewalkArtifact, PrewalkAutoOutcome, PrewalkClassificationDecision,
    PrewalkClassificationInput, PrewalkComplexityClassifier, PrewalkConfig, PrewalkController,
    PrewalkHandoffOutcome, PrewalkPhase, PrewalkRoute, PrewalkSubmitOutcome, PrewalkTargetModel,
    extract_checklist_items,
};
pub use shake::{
    CompactionOverlay, DEFAULT_SHAKE_PROTECT_RECENT_ENTRIES, EntryOverlayAction,
    IMAGE_REMOVED_NOTICE, SUPERSEDED_READ_NOTICE, ShakeCompaction, ShakeCompactionResult,
    ShakeConfig, ShakeDelta, ShakeEdit, ShakeMode, ShakeModeOutcome, ShakeModeRequest,
    ShakeRequest, ShakeStage, THINKING_REMOVED_NOTICE, USELESS_RESULT_NOTICE,
    estimate_block_tokens, estimate_message_bytes, estimate_message_cost, estimate_message_tokens,
    estimate_transcript_bytes, estimate_transcript_tokens, fits_hysteresis_budget,
    hysteresis_target_budget, should_trigger_compaction,
};
pub use snapcompact::{
    DEFAULT_BYTE_BUDGET, DEFAULT_FRAME_BYTES_ESTIMATE, DENSE_FRAME_BYTES_ESTIMATE,
    FrameQualityTier, HQ_HEAD_FRAMES, HQ_TAIL_FRAMES, MAX_FRAMES_DEFAULT, PlannedFrame,
    ProviderFamily, SnapShape, SnapShapeGeometry, SnapcompactConfig, SnapcompactPlan,
    SnapcompactPlanner, is_cjk_or_wide_char,
};
pub use ttsr::{
    DEFAULT_JUDGE_THRESHOLD_BPS, DEFAULT_MAX_BUFFERED_WARNINGS, DEFAULT_MAX_INPUT_BYTES,
    DEFAULT_MAX_MATCHES_PER_EVAL, DEFAULT_MAX_QUEUED_CONTRIBUTIONS_PER_SCOPE,
    DEFAULT_MAX_QUEUED_CONTRIBUTIONS_TOTAL, DEFAULT_MAX_RULES, DEFAULT_MAX_STREAM_BUFFERS,
    DEFAULT_REGEX_SIZE_LIMIT, InterruptMode, MAX_GLOB_ALTERNATIVES, MAX_GLOB_PATTERN_BYTES,
    MAX_JUDGE_CONTENT_BYTES, RepeatMode, TtsrAction, TtsrDiagnosticSummary, TtsrEvaluation,
    TtsrGlobMatcher, TtsrJudgeRequest, TtsrJudgeVerdict, TtsrLimits, TtsrPatternKind, TtsrRule,
    TtsrRuleDiagnostic, TtsrRuleEngine, TtsrRuleJudge, TtsrRuleSpec, TtsrSnippetRuleResult,
    TtsrSnippetTestReport, TtsrStreamContext, TtsrStreamDecision, TtsrStreamSource, TtsrWarning,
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
