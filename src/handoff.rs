//! Cache-friendly side-request handoff compaction (`HandoffCompaction`) emitting immutable
//! `CompactionEpoch` summary boundaries (RFC-0001 §4.4 Slot 2 & Slot 5).

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{self, Write as _},
};

use oms_compaction_kernel::{
    ShakeSpanItem, find_valid_middle_cut as kernel_find_valid_middle_cut,
    is_valid_exchange_cut as kernel_is_valid_exchange_cut,
};
use oms_contracts::{
    BlobRef, BranchId, CanonicalMessage, CompactionMode, ContentBlock, ContentDigest,
    ExecutionContextScope, MessageRole, ModuleIdentity, ProjectionConstraints, PromptContribution,
    PromptPrefixFingerprint, PromptRegion, SessionId, SpanRange, ToolOutcome, TrustClass,
};
use serde::{Deserialize, Serialize};

use crate::{
    error::MiddlewareError, plan_mode::PlanCompactionProtection, shake::collect_atomic_groups,
};

/// Default prompt appended at the tail of the active cached prefix during a side-request handoff.
pub const DEFAULT_HANDOFF_PROMPT: &str = "Summarize the preceding session history into a concise, factual compaction handoff covering completed work, active constraints, key file paths, and pending tasks. Do not invoke tools.";

/// Compaction modes handled by [`HandoffCompaction`] (`CS-83`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandoffMode {
    /// Model-assisted side-request summary over the active cached prefix.
    Handoff,
    /// Deterministic offline continuation summary without calling a model.
    LocalHandoff,
}

impl HandoffMode {
    /// Convert to the corresponding [`CompactionMode`].
    pub const fn as_compaction_mode(self) -> CompactionMode {
        match self {
            Self::Handoff => CompactionMode::Handoff,
            Self::LocalHandoff => CompactionMode::LocalHandoff,
        }
    }

    /// Convert from a [`CompactionMode`], returning `None` for non-handoff modes.
    pub const fn from_compaction_mode(mode: CompactionMode) -> Option<Self> {
        match mode {
            CompactionMode::Handoff => Some(Self::Handoff),
            CompactionMode::LocalHandoff => Some(Self::LocalHandoff),
            CompactionMode::Soft | CompactionMode::Shake | CompactionMode::Remote => None,
        }
    }
}

/// Input payload bridging `oms-runtime::HandoffCompactionContext` into [`HandoffCompaction`]
/// without requiring a direct crate dependency on `oms-runtime`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffHookInput {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub mode: CompactionMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus: Option<String>,
    pub summary_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured_artifact: Option<serde_json::Value>,
    pub before_tokens: u64,
    pub context_limit_tokens: u64,
    #[serde(default)]
    pub dropped_entry_ids: Vec<u64>,
    #[serde(default)]
    pub retained_entry_ids: Vec<u64>,
    /// Active plan paths (from [`crate::PlanModeState::protected_plan_paths`]) to carry across
    /// the compaction boundary.
    #[serde(default)]
    pub protected_plan_paths: Vec<String>,
}

/// Decision returned by [`HandoffCompaction::evaluate_hook`], mapping 1:1 to
/// `oms-runtime::HandoffCompactionDecision`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum HandoffHookOutcome {
    /// Proceed with the generated summary unchanged.
    Accept,
    /// Replace the generated summary text and structured continuation artifact before commit.
    ReplaceSummary {
        summary_text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        structured_artifact: Option<serde_json::Value>,
    },
    /// Abort compaction fail-closed without mutating storage or active projection.
    Abort { reason: String },
}

/// Borrowed request inputs for mode-aware handoff planning (`HandoffMode::Handoff` and
/// `HandoffMode::LocalHandoff`).
#[derive(Debug, Clone, Copy)]
pub struct HandoffPlanRequest<'a> {
    pub messages: &'a [CanonicalMessage],
    pub source_revision: u64,
    pub current_revision: u64,
    pub mode: HandoffMode,
    pub focus: Option<&'a str>,
    pub constraints: &'a ProjectionConstraints,
}

/// Borrowed request inputs for offline deterministic local-handoff synthesis.
#[derive(Debug, Clone, Copy)]
pub struct LocalHandoffRequest<'a> {
    pub messages: &'a [CanonicalMessage],
    pub source_revision: u64,
    pub current_revision: u64,
    pub focus: Option<&'a str>,
    pub constraints: &'a ProjectionConstraints,
    pub plan_protection: Option<&'a PlanCompactionProtection>,
}

/// Complete offline local-handoff result emitted by [`HandoffCompaction::build_local_handoff_boundary`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalHandoffResult {
    pub side_request: HandoffSideRequest,
    pub boundary: CompactionEpochBoundary,
    pub structured_artifact: serde_json::Value,
}

/// Configuration for [`HandoffCompaction`].
#[derive(Debug, Clone)]
pub struct HandoffConfig {
    /// Minimum number of newest tail entries kept verbatim after the compaction boundary.
    pub keep_recent_entries: usize,
    /// Maximum token budget requested for the generated handoff summary.
    pub max_summary_tokens: u64,
    /// Module identity attached to emitted [`PromptContribution`]s.
    pub module_identity: ModuleIdentity,
    /// Context visibility scope attached to emitted [`PromptContribution`]s.
    pub scope: ExecutionContextScope,
    /// Priority for the emitted `PromptRegion::CompactionEpoch` contribution.
    pub priority: i32,
}

/// Cache-friendly side-request plan built over the active immutable transcript prefix.
///
/// Reuses the exact active prefix without rewriting earlier turns so the provider's
/// prompt KV cache stays warm while generating the handoff summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandoffSideRequest {
    pub source_revision: u64,
    pub prefix_entry_ids: Vec<u64>,
    pub kept_tail_entry_ids: Vec<u64>,
    pub compacted_span: SpanRange,
    pub first_kept_entry_id: Option<u64>,
    pub cache_prefix_fingerprint: PromptPrefixFingerprint,
    pub handoff_prompt: String,
    pub max_summary_tokens: u64,
}

/// Immutable `CompactionEpoch` summary boundary emitted once the side-request completes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionEpochBoundary {
    pub epoch_id: u64,
    pub source_revision: u64,
    pub compacted_span: SpanRange,
    pub first_kept_entry_id: Option<u64>,
    pub summary_text: String,
    pub summary_digest: ContentDigest,
    pub prompt_contribution: PromptContribution,
}

/// Side-request handoff compaction planner.
#[derive(Debug, Clone, Default)]
pub struct HandoffCompaction;

impl HandoffCompaction {
    pub fn new() -> Self {
        Self
    }

    /// Returns `true` for [`CompactionMode`]s handled by [`HandoffCompaction`]
    /// (`CompactionMode::Handoff` and `CompactionMode::LocalHandoff`).
    pub const fn supports_mode(mode: CompactionMode) -> bool {
        HandoffMode::from_compaction_mode(mode).is_some()
    }

    /// Build the canonical side-request handoff prompt with optional user `focus` guidance.
    pub fn handoff_prompt(focus: Option<&str>) -> String {
        let Some(trimmed_focus) = focus.map(str::trim).filter(|text| !text.is_empty()) else {
            return DEFAULT_HANDOFF_PROMPT.to_owned();
        };
        format!("{DEFAULT_HANDOFF_PROMPT} Focus specifically on: {trimmed_focus}")
    }

    /// Build a [`HandoffSideRequest`] for a typed [`HandoffPlanRequest`], stamping the prompt
    /// with optional `focus` guidance.
    ///
    /// Historical plan-read entries are intentionally NOT added to `protected_spans` here:
    /// [`Self::build_side_request`] cuts strictly before the first protected entry, so pinning
    /// an early plan read would block all handoff compaction thereafter. Instead, active plan
    /// paths are carried into the handoff summary and structured artifact, and the approved plan
    /// is re-contributed on every run.
    pub fn build_side_request_for_mode(
        &self,
        req: &HandoffPlanRequest<'_>,
        config: &HandoffConfig,
    ) -> Result<HandoffSideRequest, MiddlewareError> {
        let mut request = self.build_side_request(
            req.messages,
            req.source_revision,
            req.current_revision,
            req.constraints,
            config,
        )?;
        request.handoff_prompt = match req.mode {
            HandoffMode::Handoff => Self::handoff_prompt(req.focus),
            HandoffMode::LocalHandoff => String::new(),
        };
        Ok(request)
    }

    /// Evaluate a [`HandoffHookInput`] directly for `oms-runtime::HandoffCompactionHook`
    /// integration with zero boilerplate.
    ///
    /// - Aborts fail-closed when `context_limit_tokens == 0` or `summary_text` is blank.
    /// - Passes through non-handoff modes (`Soft`, `Shake`) unchanged with [`HandoffHookOutcome::Accept`].
    /// - For `Handoff` / `LocalHandoff`, ensures deterministic structured continuation metadata
    ///   and any active `protected_plan_paths` are attached cleanly via
    ///   [`HandoffHookOutcome::ReplaceSummary`] when missing, or accepts as-is if already complete.
    pub fn evaluate_hook(&self, input: &HandoffHookInput) -> HandoffHookOutcome {
        if input.context_limit_tokens == 0 {
            return HandoffHookOutcome::Abort {
                reason: "handoff hook rejected zero context_limit_tokens".to_owned(),
            };
        }
        if input.summary_text.trim().is_empty() {
            return HandoffHookOutcome::Abort {
                reason: "handoff summary text must not be empty".to_owned(),
            };
        }
        if !Self::supports_mode(input.mode) {
            return HandoffHookOutcome::Accept;
        }

        let mut summary_text = input.summary_text.trim_end().to_owned();
        let missing_plan_paths: Vec<&str> = input
            .protected_plan_paths
            .iter()
            .map(String::as_str)
            .filter(|path| !path.is_empty() && !summary_text.contains(path))
            .collect();
        if !missing_plan_paths.is_empty() {
            summary_text.push_str("\n\nProtected plan references:");
            for path in missing_plan_paths {
                summary_text.push_str("\n- `");
                summary_text.push_str(path);
                summary_text.push('`');
            }
        }

        let summary_digest = ContentDigest::sha256_of(summary_text.as_bytes());
        let artifact = build_hook_structured_artifact(
            input,
            &summary_digest,
            input.structured_artifact.as_ref(),
        );
        // An artifact can be there and still lack fields or describe an older summary.
        if summary_text == input.summary_text
            && input.structured_artifact.as_ref() == Some(&artifact)
        {
            return HandoffHookOutcome::Accept;
        }
        HandoffHookOutcome::ReplaceSummary {
            summary_text,
            structured_artifact: Some(artifact),
        }
    }

    /// Emit an immutable [`CompactionEpochBoundary`] directly from a [`HandoffHookInput`]
    /// (for wiring `oms-runtime::HandoffCompactionHook` commits to `PromptRegion::CompactionEpoch`).
    ///
    /// Fails closed (`CS-34`) unless:
    /// - `Self::supports_mode(input.mode)` is `true` (`Handoff` or `LocalHandoff`, never `Shake`/`Soft`);
    /// - `input.context_limit_tokens > 0`;
    /// - `input.summary_text` is non-blank;
    /// - `input.dropped_entry_ids` is non-empty and strictly ascending (preventing inverted spans);
    /// - `input.retained_entry_ids` is strictly ascending and every retained entry strictly follows
    ///   the compacted prefix (`first_retained > end_entry`), preventing bogus spans covering
    ///   retained entries in between.
    pub fn emit_epoch_boundary_for_hook(
        &self,
        input: &HandoffHookInput,
        epoch_id: u64,
        source_revision: u64,
        config: &HandoffConfig,
    ) -> Result<CompactionEpochBoundary, MiddlewareError> {
        if !Self::supports_mode(input.mode) {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "HandoffCompaction::emit_epoch_boundary_for_hook only supports Handoff or LocalHandoff modes, got `{}`",
                input.mode
            )));
        }
        if input.context_limit_tokens == 0 {
            return Err(MiddlewareError::InvalidConstraint(
                "handoff hook context_limit_tokens must be > 0".to_owned(),
            ));
        }
        if input.summary_text.trim().is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "handoff summary text must not be empty".to_owned(),
            ));
        }
        if input.dropped_entry_ids.is_empty() {
            return Err(MiddlewareError::EmptyHistory);
        }
        for window in input.dropped_entry_ids.windows(2) {
            if let [prev, next] = window {
                if prev >= next {
                    return Err(MiddlewareError::InvalidConstraint(
                        "handoff hook dropped_entry_ids must be strictly ascending without duplicates"
                            .to_owned(),
                    ));
                }
            }
        }
        for window in input.retained_entry_ids.windows(2) {
            if let [prev, next] = window {
                if prev >= next {
                    return Err(MiddlewareError::InvalidConstraint(
                        "handoff hook retained_entry_ids must be strictly ascending without duplicates"
                            .to_owned(),
                    ));
                }
            }
        }

        let (Some(&start_entry), Some(&end_entry)) = (
            input.dropped_entry_ids.first(),
            input.dropped_entry_ids.last(),
        ) else {
            return Err(MiddlewareError::EmptyHistory);
        };
        if let Some(&first_retained) = input.retained_entry_ids.first() {
            if first_retained <= end_entry {
                return Err(MiddlewareError::InvalidConstraint(format!(
                    "handoff hook dropped_entry_ids (ending at {end_entry}) must strictly precede retained_entry_ids (starting at {first_retained})"
                )));
            }
        }

        let compacted_span = SpanRange {
            start_entry,
            end_entry,
        };
        let first_kept_entry_id = input.retained_entry_ids.first().copied();
        let estimated_cost = (input.summary_text.len() as u64)
            .div_ceil(4)
            .saturating_add(8);
        Self::emit_epoch_boundary_for_target(
            EpochBoundaryTarget {
                source_revision,
                compacted_span,
                first_kept_entry_id,
                epoch_id,
            },
            input.summary_text.clone(),
            estimated_cost,
            config,
        )
    }

    /// Build a complete deterministic offline local-handoff boundary without invoking any remote
    /// model provider.
    ///
    /// Honors `req.constraints` (atomic exchange groups, protected spans, warm boundaries),
    /// embeds `req.plan_protection` paths into the bounded Markdown summary and structured JSON
    /// artifact, and emits an immutable [`CompactionEpochBoundary`].
    pub fn build_local_handoff_boundary(
        &self,
        req: &LocalHandoffRequest<'_>,
        epoch_id: u64,
        config: &HandoffConfig,
    ) -> Result<LocalHandoffResult, MiddlewareError> {
        let plan_req = HandoffPlanRequest {
            messages: req.messages,
            source_revision: req.source_revision,
            current_revision: req.current_revision,
            mode: HandoffMode::LocalHandoff,
            focus: req.focus,
            constraints: req.constraints,
        };
        let side_request = self.build_side_request_for_mode(&plan_req, config)?;

        let prefix_set: BTreeSet<u64> = side_request.prefix_entry_ids.iter().copied().collect();
        let prefix_messages: Vec<&CanonicalMessage> = req
            .messages
            .iter()
            .filter(|msg| prefix_set.contains(&msg.entry_id))
            .collect();
        let protected_paths = req
            .plan_protection
            .map_or(&[][..], |prot| prot.protected_plan_paths.as_slice());

        let (summary_text, structured_artifact) = synthesize_local_handoff(
            &prefix_messages,
            &side_request,
            req.focus,
            protected_paths,
            config.max_summary_tokens,
        );
        let estimated_cost = (summary_text.len() as u64).div_ceil(4).saturating_add(8);
        let boundary = self.emit_epoch_boundary(
            &side_request,
            epoch_id,
            summary_text,
            estimated_cost,
            config,
        )?;

        Ok(LocalHandoffResult {
            side_request,
            boundary,
            structured_artifact,
        })
    }

    /// Build a cache-friendly [`HandoffSideRequest`] over `messages`.
    ///
    /// Guarantees:
    /// - Rejects stale revisions (`source_revision != current_revision`).
    /// - Never splits an atomic exchange group declared in `constraints.atomic_exchange_groups`,
    ///   or a tool call from its result (matched by `LogicalCallId`, whether declared or not).
    /// - Aligns cleanly to `constraints.warm_prefix_boundaries` when a warm boundary falls
    ///   inside the summarizable prefix.
    /// - Computes a deterministic [`PromptPrefixFingerprint`] over the immutable prefix.
    pub fn build_side_request(
        &self,
        messages: &[CanonicalMessage],
        source_revision: u64,
        current_revision: u64,
        constraints: &ProjectionConstraints,
        config: &HandoffConfig,
    ) -> Result<HandoffSideRequest, MiddlewareError> {
        if source_revision != current_revision {
            return Err(MiddlewareError::StaleSourceRevision {
                expected: source_revision,
                current: current_revision,
            });
        }
        if messages.is_empty() {
            return Err(MiddlewareError::EmptyHistory);
        }

        // Initial upper bound keeping `keep_recent_entries` tail messages verbatim.
        let mut max_cut = messages.len().saturating_sub(config.keep_recent_entries);
        if max_cut == 0 {
            return Err(MiddlewareError::InvalidConstraint(
                "history has no older prefix entries before keep_recent_entries".to_owned(),
            ));
        }

        // Enforce `constraints.protected_spans`: never include any protected entry inside the
        // compacted prefix `messages[..cut_idx]`. Clamp `max_cut` strictly before the earliest
        // protected entry, or fail with `InvalidConstraint` if index 0 itself is protected.
        if let Some(earliest_protected_idx) = messages.iter().position(|msg| {
            constraints
                .protected_spans
                .iter()
                .any(|span| msg.entry_id >= span.start_entry && msg.entry_id <= span.end_entry)
        }) {
            if earliest_protected_idx == 0 {
                return Err(MiddlewareError::InvalidConstraint(
                    "cannot compact history because the first entry falls within protected_spans"
                        .to_owned(),
                ));
            }
            max_cut = max_cut.min(earliest_protected_idx);
        }

        let span_items = build_handoff_span_items(messages, constraints);

        // `constraints.warm_prefix_boundaries` records 0-based inclusive message indices of warm
        // prefix ends (matching `oms_provider_support::ProjectionOutline`), so inclusive index `b`
        // maps to the exclusive slice cut `b + 1` (`messages[..b + 1]`). Keep `max_cut` separate
        // from `desired_cut` so a warm boundary inside an atomic exchange never collapses the
        // legal `[1..=max_cut]` search window.
        let mut best_valid_warm_cut: Option<usize> = None;
        let mut best_any_warm_cut: Option<usize> = None;
        for &boundary in &constraints.warm_prefix_boundaries {
            let Some(cut) = usize::try_from(boundary)
                .ok()
                .and_then(|idx| idx.checked_add(1))
            else {
                continue;
            };
            if cut == 0 || cut > max_cut {
                continue;
            }
            best_any_warm_cut = Some(best_any_warm_cut.map_or(cut, |prev| prev.max(cut)));
            if kernel_is_valid_exchange_cut(&span_items, cut) {
                best_valid_warm_cut = Some(best_valid_warm_cut.map_or(cut, |prev| prev.max(cut)));
            }
        }
        let desired_cut = best_valid_warm_cut.or(best_any_warm_cut).unwrap_or(max_cut);

        // Never cut across the middle of an atomic exchange group: use the Verus-verified
        // `oms_compaction_kernel::find_valid_middle_cut` over `[1..=max_cut]` starting at
        // `desired_cut` so protected entries (`>= earliest_protected_idx`) and
        // `keep_recent_entries` are never violated and no atomic exchange group is ever split.
        let cut_idx = kernel_find_valid_middle_cut(&span_items, 1, desired_cut, max_cut).map_err(
            |error| {
                MiddlewareError::InvalidConstraint(format!(
                    "cannot find a handoff cut without splitting an atomic exchange group: {error:?}"
                ))
            },
        )?;
        if cut_idx == 0 || !kernel_is_valid_exchange_cut(&span_items, cut_idx) {
            return Err(MiddlewareError::InvalidConstraint(
                "cannot find a handoff cut without splitting an atomic exchange group".to_owned(),
            ));
        }

        let (prefix_msgs, tail_msgs) = messages
            .split_at_checked(cut_idx)
            .ok_or(MiddlewareError::EmptyHistory)?;

        let prefix_entry_ids: Vec<u64> = prefix_msgs.iter().map(|msg| msg.entry_id).collect();
        let kept_tail_entry_ids: Vec<u64> = tail_msgs.iter().map(|msg| msg.entry_id).collect();
        let (Some(first_prefix), Some(last_prefix)) = (prefix_msgs.first(), prefix_msgs.last())
        else {
            return Err(MiddlewareError::EmptyHistory);
        };
        let compacted_span = SpanRange {
            start_entry: first_prefix.entry_id,
            end_entry: last_prefix.entry_id,
        };
        let first_kept_entry_id = tail_msgs.first().map(|msg| msg.entry_id);

        // Compute deterministic SHA-256 fingerprint over the immutable active prefix.
        let serialized_prefix = serde_json::to_vec(prefix_msgs).map_err(|error| {
            MiddlewareError::InvalidConstraint(format!("cannot fingerprint the prefix: {error}"))
        })?;
        let prefix_digest = ContentDigest::sha256_of(&serialized_prefix);
        let cache_prefix_fingerprint =
            PromptPrefixFingerprint::new(format!("prefix:{}", prefix_digest.as_hex()))
                .map_err(|error| MiddlewareError::InvalidConstraint(error.to_string()))?;

        Ok(HandoffSideRequest {
            source_revision,
            prefix_entry_ids,
            kept_tail_entry_ids,
            compacted_span,
            first_kept_entry_id,
            cache_prefix_fingerprint,
            handoff_prompt: DEFAULT_HANDOFF_PROMPT.to_owned(),
            max_summary_tokens: config.max_summary_tokens,
        })
    }

    /// Emit an immutable [`CompactionEpochBoundary`] and `PromptRegion::CompactionEpoch`
    /// [`PromptContribution`] from a completed side-request summary.
    pub fn emit_epoch_boundary(
        &self,
        plan: &HandoffSideRequest,
        epoch_id: u64,
        summary_text: impl Into<String>,
        estimated_summary_cost: u64,
        config: &HandoffConfig,
    ) -> Result<CompactionEpochBoundary, MiddlewareError> {
        Self::emit_epoch_boundary_for_target(
            EpochBoundaryTarget {
                source_revision: plan.source_revision,
                compacted_span: plan.compacted_span,
                first_kept_entry_id: plan.first_kept_entry_id,
                epoch_id,
            },
            summary_text.into(),
            estimated_summary_cost,
            config,
        )
    }

    fn emit_epoch_boundary_for_target(
        target: EpochBoundaryTarget,
        summary_text: String,
        estimated_summary_cost: u64,
        config: &HandoffConfig,
    ) -> Result<CompactionEpochBoundary, MiddlewareError> {
        if summary_text.trim().is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "handoff summary text must not be empty".to_owned(),
            ));
        }
        let summary_digest = ContentDigest::sha256_of(summary_text.as_bytes());
        let digest_prefix = summary_digest
            .as_hex()
            .get(..16)
            .unwrap_or(summary_digest.as_hex());
        let content_ref = BlobRef::new(format!(
            "blob:compaction-epoch:{}:{digest_prefix}",
            target.epoch_id
        ))
        .map_err(|error| MiddlewareError::InvalidConstraint(error.to_string()))?;

        let prompt_contribution = PromptContribution {
            module_identity: config.module_identity.clone(),
            contribution_id: format!("compaction-epoch-{}", target.epoch_id),
            placement: PromptRegion::CompactionEpoch,
            trust_class: TrustClass::TrustedStatic,
            priority: config.priority,
            scope: config.scope.clone(),
            content_ref,
            estimated_cost: estimated_summary_cost,
            provenance: format!(
                "handoff_compaction:rev={}:span={}..={}",
                target.source_revision,
                target.compacted_span.start_entry,
                target.compacted_span.end_entry
            ),
        };

        Ok(CompactionEpochBoundary {
            epoch_id: target.epoch_id,
            source_revision: target.source_revision,
            compacted_span: target.compacted_span,
            first_kept_entry_id: target.first_kept_entry_id,
            summary_text,
            summary_digest,
            prompt_contribution,
        })
    }
}

#[derive(Clone, Copy)]
struct EpochBoundaryTarget {
    source_revision: u64,
    compacted_span: SpanRange,
    first_kept_entry_id: Option<u64>,
    epoch_id: u64,
}

fn build_handoff_span_items(
    messages: &[CanonicalMessage],
    constraints: &ProjectionConstraints,
) -> Vec<ShakeSpanItem> {
    let mut entry_to_gid: BTreeMap<u64, u64> = BTreeMap::new();
    for (idx, group) in collect_atomic_groups(messages, constraints)
        .into_iter()
        .enumerate()
    {
        let gid = (idx as u64) + 1;
        for eid in group {
            entry_to_gid.insert(eid, gid);
        }
    }

    messages
        .iter()
        .enumerate()
        .map(|(turn_idx, msg)| {
            let protected = constraints
                .protected_spans
                .iter()
                .any(|span| msg.entry_id >= span.start_entry && msg.entry_id <= span.end_entry);
            ShakeSpanItem {
                turn_idx,
                exchange_group_id: entry_to_gid.get(&msg.entry_id).copied().unwrap_or(0),
                protected,
                base_tokens: 1,
                stage1_tokens: 1,
                stage2_tokens: 1,
                stage3_tokens: 1,
            }
        })
        .collect()
}

fn build_hook_structured_artifact(
    input: &HandoffHookInput,
    summary_digest: &ContentDigest,
    existing: Option<&serde_json::Value>,
) -> serde_json::Value {
    let mut map = match existing {
        Some(serde_json::Value::Object(existing_map)) => existing_map.clone(),
        Some(
            other @ (serde_json::Value::Null
            | serde_json::Value::Bool(_)
            | serde_json::Value::Number(_)
            | serde_json::Value::String(_)
            | serde_json::Value::Array(_)),
        ) => {
            let mut wrapper = serde_json::Map::new();
            wrapper.insert("original_structured_artifact".to_owned(), other.clone());
            wrapper
        }
        None => serde_json::Map::new(),
    };
    map.entry("kind".to_owned())
        .or_insert_with(|| serde_json::Value::String("middleware_handoff_v1".to_owned()));
    map.insert(
        "mode".to_owned(),
        serde_json::Value::String(input.mode.as_str().to_owned()),
    );
    map.insert(
        "session_id".to_owned(),
        serde_json::json!(input.session_id.as_u64()),
    );
    map.insert(
        "branch_id".to_owned(),
        serde_json::json!(input.branch_id.as_u64()),
    );
    map.insert(
        "summary_digest".to_owned(),
        serde_json::Value::String(summary_digest.as_hex().to_owned()),
    );
    map.insert(
        "dropped_entry_ids".to_owned(),
        serde_json::json!(input.dropped_entry_ids),
    );
    map.insert(
        "retained_entry_ids".to_owned(),
        serde_json::json!(input.retained_entry_ids),
    );
    // An existing artifact can still have these from a plan or focus that has ended.
    if input.protected_plan_paths.is_empty() {
        map.remove("protected_plan_paths");
    } else {
        map.insert(
            "protected_plan_paths".to_owned(),
            serde_json::json!(input.protected_plan_paths),
        );
    }
    if let Some(focus) = &input.focus {
        map.insert("focus".to_owned(), serde_json::Value::String(focus.clone()));
    } else {
        map.remove("focus");
    }
    serde_json::Value::Object(map)
}

fn synthesize_local_handoff(
    prefix_messages: &[&CanonicalMessage],
    side_request: &HandoffSideRequest,
    focus: Option<&str>,
    protected_plan_paths: &[String],
    max_summary_tokens: u64,
) -> (String, serde_json::Value) {
    let mut user_goals: Vec<String> = Vec::new();
    let mut assistant_highlights: Vec<String> = Vec::new();
    let mut tool_names: BTreeSet<String> = BTreeSet::new();
    let mut completed_tools: usize = 0;
    let mut non_completed_tools: usize = 0;

    for msg in prefix_messages {
        match msg.role {
            MessageRole::User => {
                let text = collect_message_text(msg);
                let trimmed = text.trim();
                if !trimmed.is_empty() && user_goals.len() < 4 {
                    user_goals.push(truncate_chars(trimmed, 160));
                }
            }
            MessageRole::Assistant => {
                let text = collect_message_text(msg);
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    if assistant_highlights.len() >= 3 {
                        assistant_highlights.remove(0);
                    }
                    assistant_highlights.push(truncate_chars(trimmed, 160));
                }
                for block in &msg.content {
                    if let ContentBlock::ToolCall(spec) = block {
                        tool_names.insert(spec.tool_name.clone());
                    }
                }
            }
            MessageRole::Tool => {
                for block in &msg.content {
                    if let ContentBlock::ToolResult(result) = block {
                        tool_names.insert(result.tool_name.clone());
                        match &result.outcome {
                            ToolOutcome::Completed { output } if !output.is_error => {
                                completed_tools = completed_tools.saturating_add(1);
                            }
                            ToolOutcome::Completed { .. }
                            | ToolOutcome::Failed { .. }
                            | ToolOutcome::Denied { .. }
                            | ToolOutcome::Cancelled { .. }
                            | ToolOutcome::OutcomeUnknown { .. } => {
                                non_completed_tools = non_completed_tools.saturating_add(1);
                            }
                        }
                    }
                }
            }
            MessageRole::System | MessageRole::Developer => {}
        }
    }

    let tool_list: Vec<String> = tool_names.into_iter().take(16).collect();
    let mut markdown = String::new();
    push_line(
        &mut markdown,
        format_args!(
            "## Local Continuation Handoff (entries {}..={}, {} messages)",
            side_request.compacted_span.start_entry,
            side_request.compacted_span.end_entry,
            prefix_messages.len()
        ),
    );
    if let Some(trimmed_focus) = focus.map(str::trim).filter(|text| !text.is_empty()) {
        push_line(
            &mut markdown,
            format_args!("- Focus: {}", truncate_chars(trimmed_focus, 160)),
        );
    }
    if !user_goals.is_empty() {
        markdown.push_str("- Goals:\n");
        for goal in &user_goals {
            push_line(&mut markdown, format_args!("  - {goal}"));
        }
    }
    if !assistant_highlights.is_empty() {
        markdown.push_str("- Findings:\n");
        for highlight in &assistant_highlights {
            push_line(&mut markdown, format_args!("  - {highlight}"));
        }
    }
    if !tool_list.is_empty() {
        push_line(
            &mut markdown,
            format_args!(
                "- Tools ({completed_tools} ok, {non_completed_tools} other): {}",
                tool_list.join(", ")
            ),
        );
    }

    let protected_line = if protected_plan_paths.is_empty() {
        None
    } else {
        Some(format!(
            "- Protected plan references: {}\n",
            protected_plan_paths.join(", ")
        ))
    };

    if max_summary_tokens > 0 {
        let max_bytes = usize::try_from(max_summary_tokens.saturating_mul(3))
            .unwrap_or(usize::MAX)
            .max(64);
        if let Some(ref protected) = protected_line {
            if markdown.len().saturating_add(protected.len()) > max_bytes {
                let body_budget = max_bytes.saturating_sub(protected.len());
                markdown = truncate_utf8_bytes(&markdown, body_budget);
                if !markdown.is_empty() && !markdown.ends_with('\n') {
                    markdown.push('\n');
                }
            }
            markdown.push_str(protected);
        } else if markdown.len() > max_bytes {
            markdown = truncate_utf8_bytes(&markdown, max_bytes);
        }
    } else if let Some(ref protected) = protected_line {
        markdown.push_str(protected);
    }

    let summary_text = markdown.trim_end().to_owned();
    let artifact = serde_json::json!({
        "kind": "local_handoff_v1",
        "mode": CompactionMode::LocalHandoff.as_str(),
        "source_revision": side_request.source_revision,
        "entry_span": {
            "start": side_request.compacted_span.start_entry,
            "end": side_request.compacted_span.end_entry,
        },
        "cache_prefix_fingerprint": side_request.cache_prefix_fingerprint.as_str(),
        "dropped_entry_ids": side_request.prefix_entry_ids,
        "retained_entry_ids": side_request.kept_tail_entry_ids,
        "focus": focus.map(str::trim).filter(|text| !text.is_empty()),
        "protected_plan_paths": protected_plan_paths,
        "user_goals": user_goals,
        "assistant_highlights": assistant_highlights,
        "tools": {
            "names": tool_list,
            "completed": completed_tools,
            "non_completed": non_completed_tools,
        },
    });

    (summary_text, artifact)
}

fn collect_message_text(msg: &CanonicalMessage) -> String {
    let mut joined = String::new();
    for block in &msg.content {
        if let ContentBlock::Text { text } = block {
            if !text.trim().is_empty() {
                if !joined.is_empty() {
                    joined.push('\n');
                }
                joined.push_str(text);
            }
        }
    }
    joined
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut iter = text.chars();
    let head: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    text.get(..end).unwrap_or_default().to_owned()
}

fn push_line(out: &mut String, args: fmt::Arguments<'_>) {
    if out.write_fmt(args).is_ok() {
        out.push('\n');
    }
}
