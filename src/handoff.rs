//! Cache-friendly side-request handoff compaction (`HandoffCompaction`) emitting immutable
//! `CompactionEpoch` summary boundaries (RFC-0001 §4.4 Slot 2 & Slot 5).

use std::collections::BTreeMap;

use oms_compaction_kernel::{
    ShakeSpanItem, find_valid_middle_cut as kernel_find_valid_middle_cut,
    is_valid_exchange_cut as kernel_is_valid_exchange_cut,
};
use oms_contracts::{
    BlobRef, CanonicalMessage, ContentDigest, ExecutionContextScope, ModuleIdentity,
    ProjectionConstraints, PromptContribution, PromptPrefixFingerprint, PromptRegion, SpanRange,
    TrustClass,
};
use serde::{Deserialize, Serialize};

use crate::{error::MiddlewareError, shake::collect_atomic_groups};

/// Default prompt appended at the tail of the active cached prefix during a side-request handoff.
pub const DEFAULT_HANDOFF_PROMPT: &str = "Summarize the preceding session history into a concise, factual compaction handoff covering completed work, active constraints, key file paths, and pending tasks. Do not invoke tools.";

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
        let summary_text = summary_text.into();
        if summary_text.trim().is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "handoff summary text must not be empty".to_owned(),
            ));
        }
        let summary_digest = ContentDigest::sha256_of(summary_text.as_bytes());
        #[expect(
            clippy::string_slice,
            reason = "a SHA-256 hex digest is 64 ASCII bytes"
        )]
        let content_ref = BlobRef::new(format!(
            "blob:compaction-epoch:{epoch_id}:{}",
            &summary_digest.as_hex()[..16]
        ))
        .map_err(|error| MiddlewareError::InvalidConstraint(error.to_string()))?;

        let prompt_contribution = PromptContribution {
            module_identity: config.module_identity.clone(),
            contribution_id: format!("compaction-epoch-{epoch_id}"),
            placement: PromptRegion::CompactionEpoch,
            trust_class: TrustClass::TrustedStatic,
            priority: config.priority,
            scope: config.scope.clone(),
            content_ref,
            estimated_cost: estimated_summary_cost,
            provenance: format!(
                "handoff_compaction:rev={}:span={}..={}",
                plan.source_revision,
                plan.compacted_span.start_entry,
                plan.compacted_span.end_entry
            ),
        };

        Ok(CompactionEpochBoundary {
            epoch_id,
            source_revision: plan.source_revision,
            compacted_span: plan.compacted_span,
            first_kept_entry_id: plan.first_kept_entry_id,
            summary_text,
            summary_digest,
            prompt_contribution,
        })
    }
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
