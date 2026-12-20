//! 4-Stage Surgical Compaction (`ShakeCompaction`) producing immutable [`CompactionOverlay`]s
//! (RFC-0001 §4.4 Slot 5, R15).
//!
//! # Architectural Guarantees
//! - **Immutability**: NEVER mutates input [`CanonicalMessage`]s or `ToolCallSpec.arguments_json`
//!   in place. Emits a deterministic [`CompactionOverlay`] that projects a new message slice.
//! - **Widened Integer Hysteresis (Zero Floats)**: stops cleanly once
//!   `5 * retained_cost <= 4 * context_limit` evaluated in `u128`.
//! - **Constraint Fidelity**: honors [`ProjectionConstraints::protected_spans`],
//!   [`ProjectionConstraints::atomic_exchange_groups`] (atomic groups are NEVER split),
//!   and [`ProjectionConstraints::warm_prefix_boundaries`] (cold suffix compacted before warm prefix).
//! - **Revision & Feasibility Safety**: rejects stale revisions with
//!   [`MiddlewareError::StaleSourceRevision`] and infeasible protected budgets with
//!   [`MiddlewareError::BudgetInfeasible`].

use crate::error::MiddlewareError;
use oms_contracts::{
    CanonicalMessage, ContentBlock, ContentDigest, LogicalCallId, ProjectionConstraints,
    ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Evaluate exact 80% hysteresis budget using widened `u128` integer arithmetic (zero floats):
/// `5 * retained_cost <= 4 * context_limit`.
pub const fn fits_hysteresis_budget(retained_cost: u64, context_limit: u64) -> bool {
    (retained_cost as u128) * 5u128 <= (context_limit as u128) * 4u128
}

/// Floor of the exact 80% target token ceiling (`floor(4 * context_limit / 5)`), computed in `u128`.
pub const fn hysteresis_target_budget(context_limit: u64) -> u64 {
    (((context_limit as u128) * 4u128) / 5u128) as u64
}

/// Progressive stage executed by [`ShakeCompaction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShakeStage {
    /// Stage 1: Drop dead-weight & superseded entries (never splitting atomic groups).
    SupersedeAndDeadWeight,
    /// Stage 2: Structural head/tail trim of oversized tool results & blocks (never mutating tool_call args).
    StructuralTrim,
    /// Stage 3: Collapse entire atomic `(tool_call, tool_result)` exchanges into immutable stub pairs.
    AtomicExchangeCollapse,
    /// Stage 4: Deep trim of remaining non-protected long prose & unsigned reasoning blocks.
    DeepProseTrim,
}

/// Immutable per-entry transformation recorded in a [`CompactionOverlay`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum EntryOverlayAction {
    /// Entry kept verbatim.
    Retained { cost: u64 },
    /// Stage 1 dead-weight / superseded drop.
    DroppedDeadWeight { reason: String, saved_cost: u64 },
    /// Stage 2 structural head/tail trim on oversized output/content.
    StructurallyTrimmed {
        trimmed_text: String,
        new_cost: u64,
        saved_cost: u64,
    },
    /// Stage 3 atomic `(tool_call, tool_result)` exchange collapsed into a stub pair without
    /// mutating the original `CanonicalMessage` or its `tool_call` args in place.
    CollapsedAtomicExchange {
        group_entry_ids: Vec<u64>,
        stub_note: String,
        new_cost: u64,
        saved_cost: u64,
    },
    /// Stage 4 deep prose trim.
    DeepProseTrimmed {
        trimmed_text: String,
        new_cost: u64,
        saved_cost: u64,
    },
}

/// Configuration for [`ShakeCompaction`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShakeConfig {
    /// Number of head characters preserved during Stage 2 structural trimming.
    pub structural_head_chars: usize,
    /// Number of tail characters preserved during Stage 2 structural trimming.
    pub structural_tail_chars: usize,
    /// Minimum entry cost eligible for Stage 2 structural trimming.
    pub structural_min_cost: u64,
    /// Residual cost of a Stage 2 structurally trimmed entry (capped by original cost).
    pub structural_residual_cost: u64,
    /// Residual cost per entry in a Stage 3 collapsed atomic stub pair (capped by original cost).
    pub stub_entry_cost: u64,
    /// Number of head characters preserved during Stage 4 deep prose trimming.
    pub prose_head_chars: usize,
    /// Residual cost of a Stage 4 deep-trimmed prose entry (capped by original cost).
    pub prose_residual_cost: u64,
}

impl Default for ShakeConfig {
    fn default() -> Self {
        Self {
            structural_head_chars: 160,
            structural_tail_chars: 80,
            structural_min_cost: 64,
            structural_residual_cost: 32,
            stub_entry_cost: 16,
            prose_head_chars: 96,
            prose_residual_cost: 24,
        }
    }
}

/// Input parameters to [`ShakeCompaction::plan`].
#[derive(Debug, Clone)]
pub struct ShakeRequest {
    /// Revision the caller observed when requesting compaction.
    pub source_revision: u64,
    /// Authoritative current revision of the session transcript.
    pub current_revision: u64,
    /// Context window token limit governing the 80% hysteresis target (`5 * cost <= 4 * limit`).
    pub context_limit: u64,
    /// Provider-supplied projection constraints (`protected_spans`, `atomic_exchange_groups`, `warm_prefix_boundaries`).
    pub constraints: ProjectionConstraints,
    /// Optional explicit per-entry token costs keyed by `CanonicalMessage::entry_id`.
    /// Entries absent from this map fall back to a deterministic integer estimator.
    pub entry_costs: BTreeMap<u64, u64>,
    /// Optional explicit dead-weight entry IDs eligible for Stage 1 removal.
    pub dead_weight_entry_ids: BTreeSet<u64>,
}

/// Immutable compaction overlay produced by [`ShakeCompaction::plan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionOverlay {
    pub source_revision: u64,
    pub context_limit: u64,
    pub target_budget: u64,
    pub initial_cost: u64,
    pub retained_cost: u64,
    pub stages_executed: Vec<ShakeStage>,
    pub entry_actions: BTreeMap<u64, EntryOverlayAction>,
    pub collapsed_atomic_groups: Vec<Vec<u64>>,
    pub overlay_digest: ContentDigest,
}

impl CompactionOverlay {
    /// Project a brand-new `Vec<CanonicalMessage>` by applying this immutable overlay
    /// to `original` WITHOUT mutating `original` or any original `tool_call` args in place.
    pub fn apply(&self, original: &[CanonicalMessage]) -> Vec<CanonicalMessage> {
        let mut projected = Vec::with_capacity(original.len());

        for msg in original {
            let Some(action) = self.entry_actions.get(&msg.entry_id) else {
                projected.push(msg.clone());
                continue;
            };

            match action {
                EntryOverlayAction::Retained { .. } => {
                    projected.push(msg.clone());
                }
                EntryOverlayAction::DroppedDeadWeight { .. } => {
                    // Omitted from projected view.
                }
                EntryOverlayAction::StructurallyTrimmed { trimmed_text, .. } => {
                    let mut cloned = msg.clone();
                    cloned.content = msg
                        .content
                        .iter()
                        .map(|block| trim_block_preserving_tool_calls(block, trimmed_text))
                        .collect();
                    projected.push(cloned);
                }
                EntryOverlayAction::CollapsedAtomicExchange { stub_note, .. } => {
                    let mut cloned = msg.clone();
                    cloned.content = msg
                        .content
                        .iter()
                        .map(|block| collapse_block_into_stub(block, stub_note))
                        .collect();
                    projected.push(cloned);
                }
                EntryOverlayAction::DeepProseTrimmed { trimmed_text, .. } => {
                    let mut cloned = msg.clone();
                    cloned.content = msg
                        .content
                        .iter()
                        .filter_map(|block| deep_trim_block(block, trimmed_text))
                        .collect();
                    if cloned.content.is_empty() {
                        cloned.content.push(ContentBlock::Redacted {
                            reason: "trimmed by shake stage 4".to_owned(),
                            digest: None,
                        });
                    }
                    projected.push(cloned);
                }
            }
        }

        projected
    }
}

/// 4-Stage Surgical Compaction planner (`ShakeCompaction`).
#[derive(Debug, Clone)]
pub struct ShakeCompaction {
    config: ShakeConfig,
}

impl Default for ShakeCompaction {
    fn default() -> Self {
        Self::new(ShakeConfig::default())
    }
}

impl ShakeCompaction {
    pub fn new(config: ShakeConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &ShakeConfig {
        &self.config
    }

    /// Plan an immutable 4-stage surgical [`CompactionOverlay`] over `messages`.
    ///
    /// Never mutates `messages`. Stops cleanly as soon as
    /// `5 * retained_cost <= 4 * req.context_limit`.
    pub fn plan(
        &self,
        messages: &[CanonicalMessage],
        req: &ShakeRequest,
    ) -> Result<CompactionOverlay, MiddlewareError> {
        if req.source_revision != req.current_revision {
            return Err(MiddlewareError::StaleSourceRevision {
                expected: req.source_revision,
                current: req.current_revision,
            });
        }
        if req.context_limit == 0 {
            return Err(MiddlewareError::InvalidConstraint(
                "context_limit must be > 0".to_owned(),
            ));
        }

        let target_budget = hysteresis_target_budget(req.context_limit);
        let msg_by_id: BTreeMap<u64, &CanonicalMessage> =
            messages.iter().map(|m| (m.entry_id, m)).collect();
        let index_by_id: BTreeMap<u64, usize> = messages
            .iter()
            .enumerate()
            .map(|(idx, m)| (m.entry_id, idx))
            .collect();

        // 1. Resolve per-entry token costs deterministically (zero floats).
        let mut current_costs: BTreeMap<u64, u64> = BTreeMap::new();
        let mut initial_cost: u128 = 0;
        for msg in messages {
            let cost = req
                .entry_costs
                .get(&msg.entry_id)
                .copied()
                .unwrap_or_else(|| estimate_message_cost(msg));
            current_costs.insert(msg.entry_id, cost);
            initial_cost += u128::from(cost);
        }

        // 2. Collect all atomic exchange groups: explicit `ProjectionConstraints.atomic_exchange_groups`
        //    merged with auto-detected `(ToolCall, ToolResult)` pairs sharing a `LogicalCallId`.
        let atomic_groups = collect_atomic_groups(messages, &req.constraints);
        let mut entry_to_group: BTreeMap<u64, usize> = BTreeMap::new();
        for (g_idx, group) in atomic_groups.iter().enumerate() {
            for &eid in group {
                entry_to_group.insert(eid, g_idx);
            }
        }

        // 3. Determine protected entries. Any entry inside `protected_spans` protects its entire
        //    atomic exchange group so an atomic exchange can NEVER be split!
        let mut protected_entries: BTreeSet<u64> = BTreeSet::new();
        for msg in messages {
            let in_span = req
                .constraints
                .protected_spans
                .iter()
                .any(|span| msg.entry_id >= span.start_entry && msg.entry_id <= span.end_entry);
            if in_span {
                protected_entries.insert(msg.entry_id);
            }
        }
        // Propagate protection across atomic exchange groups.
        let mut protected_groups: BTreeSet<usize> = BTreeSet::new();
        for (g_idx, group) in atomic_groups.iter().enumerate() {
            if group.iter().any(|eid| protected_entries.contains(eid)) {
                protected_groups.insert(g_idx);
                for &eid in group {
                    protected_entries.insert(eid);
                }
            }
        }

        // 4. Feasibility check on protected spans alone!
        let protected_cost: u128 = protected_entries
            .iter()
            .map(|eid| u128::from(current_costs.get(eid).copied().unwrap_or(0)))
            .sum();
        if protected_cost * 5u128 > u128::from(req.context_limit) * 4u128 {
            return Err(MiddlewareError::BudgetInfeasible {
                minimum_cost: u64::try_from(protected_cost).unwrap_or(u64::MAX),
                context_limit: req.context_limit,
                target_budget,
            });
        }

        // Initialize overlay actions as Retained.
        let mut actions: BTreeMap<u64, EntryOverlayAction> = current_costs
            .iter()
            .map(|(&eid, &cost)| (eid, EntryOverlayAction::Retained { cost }))
            .collect();
        let mut retained_cost: u128 = initial_cost;
        let mut stages_executed: Vec<ShakeStage> = Vec::new();
        let mut collapsed_atomic_groups: Vec<Vec<u64>> = Vec::new();

        // Warm prefix boundary: entries with positional index `< max_warm_boundary` sit inside
        // the warm cached prefix and are compacted AFTER colder suffix entries whenever possible.
        let max_warm_boundary: usize = req
            .constraints
            .warm_prefix_boundaries
            .iter()
            .copied()
            .filter_map(|b| usize::try_from(b).ok())
            .max()
            .unwrap_or(0);

        // Helper closure ordering candidate entry IDs: cold suffix first (oldest first), then warm prefix (oldest first).
        let ordered_entry_ids = |ids: Vec<u64>| -> Vec<u64> {
            let mut cold = Vec::new();
            let mut warm = Vec::new();
            for eid in ids {
                let pos = index_by_id.get(&eid).copied().unwrap_or(usize::MAX);
                if pos < max_warm_boundary {
                    warm.push(eid);
                } else {
                    cold.push(eid);
                }
            }
            cold.extend(warm);
            cold
        };

        let is_within_budget = |cost: u128| -> bool {
            cost * 5u128 <= u128::from(req.context_limit) * 4u128
        };

        if !is_within_budget(retained_cost) {
            // ================================================================
            // STAGE 1: Supersede / Dead-Weight Drop
            // ================================================================
            let mut stage1_touched = false;
            let mut dead_candidates: BTreeSet<u64> = req.dead_weight_entry_ids.clone();
            dead_candidates.extend(detect_superseded_dead_weight(messages));

            let ordered_dead = ordered_entry_ids(dead_candidates.iter().copied().collect());
            for eid in ordered_dead {
                if is_within_budget(retained_cost) {
                    break;
                }
                if protected_entries.contains(&eid) {
                    continue;
                }
                // Never split an atomic exchange group in Stage 1: only drop if standalone
                // OR if EVERY entry in the atomic group is dead weight and unprotected.
                if let Some(&g_idx) = entry_to_group.get(&eid) {
                    if protected_groups.contains(&g_idx) {
                        continue;
                    }
                    let group = &atomic_groups[g_idx];
                    let all_dead = group.iter().all(|id| {
                        dead_candidates.contains(id)
                            || matches!(
                                actions.get(id),
                                Some(EntryOverlayAction::DroppedDeadWeight { .. })
                            )
                    });
                    if !all_dead {
                        continue;
                    }
                    for &member in group {
                        if matches!(actions.get(&member), Some(EntryOverlayAction::Retained { .. }))
                        {
                            let old_cost = current_costs.get(&member).copied().unwrap_or(0);
                            retained_cost = retained_cost.saturating_sub(u128::from(old_cost));
                            current_costs.insert(member, 0);
                            actions.insert(
                                member,
                                EntryOverlayAction::DroppedDeadWeight {
                                    reason: "dead-weight atomic exchange dropped in stage 1"
                                        .to_owned(),
                                    saved_cost: old_cost,
                                },
                            );
                            stage1_touched = true;
                        }
                    }
                } else if matches!(actions.get(&eid), Some(EntryOverlayAction::Retained { .. })) {
                    let old_cost = current_costs.get(&eid).copied().unwrap_or(0);
                    retained_cost = retained_cost.saturating_sub(u128::from(old_cost));
                    current_costs.insert(eid, 0);
                    actions.insert(
                        eid,
                        EntryOverlayAction::DroppedDeadWeight {
                            reason: "superseded or dead-weight entry dropped in stage 1"
                                .to_owned(),
                            saved_cost: old_cost,
                        },
                    );
                    stage1_touched = true;
                }
            }
            if stage1_touched {
                stages_executed.push(ShakeStage::SupersedeAndDeadWeight);
            }
        }

        if !is_within_budget(retained_cost) {
            // ================================================================
            // STAGE 2: Structural Head/Tail Trim (NEVER mutates ToolCall args!)
            // ================================================================
            let mut stage2_touched = false;
            let candidates = ordered_entry_ids(messages.iter().map(|m| m.entry_id).collect());
            for eid in candidates {
                if is_within_budget(retained_cost) {
                    break;
                }
                if protected_entries.contains(&eid) {
                    continue;
                }
                if !matches!(actions.get(&eid), Some(EntryOverlayAction::Retained { .. })) {
                    continue;
                }
                let Some(msg) = msg_by_id.get(&eid) else {
                    continue;
                };
                // Skip entries whose only content is signed Reasoning or pure ToolCall (args NEVER rewritten!).
                if !has_structurally_trimmable_content(msg) {
                    continue;
                }
                let old_cost = current_costs.get(&eid).copied().unwrap_or(0);
                if old_cost < self.config.structural_min_cost {
                    continue;
                }
                let signed_cost = signed_reasoning_cost(msg);
                let new_cost = if signed_cost > 0 {
                    self.config.structural_residual_cost.saturating_add(signed_cost)
                } else {
                    self.config.structural_residual_cost.min(old_cost)
                };
                if new_cost >= old_cost {
                    continue;
                }
                let saved = old_cost - new_cost;
                let summary_excerpt = build_structural_head_tail(
                    msg,
                    self.config.structural_head_chars,
                    self.config.structural_tail_chars,
                );
                retained_cost = retained_cost.saturating_sub(u128::from(saved));
                current_costs.insert(eid, new_cost);
                actions.insert(
                    eid,
                    EntryOverlayAction::StructurallyTrimmed {
                        trimmed_text: summary_excerpt,
                        new_cost,
                        saved_cost: saved,
                    },
                );
                stage2_touched = true;
            }
            if stage2_touched {
                stages_executed.push(ShakeStage::StructuralTrim);
            }
        }

        if !is_within_budget(retained_cost) {
            // ================================================================
            // STAGE 3: Atomic `(tool_call, tool_result)` Exchange Collapse
            // ================================================================
            let mut stage3_touched = false;
            // Order atomic groups: cold suffix groups first, warm prefix groups second.
            let mut group_order: Vec<usize> = (0..atomic_groups.len()).collect();
            group_order.sort_by_key(|&g_idx| {
                let first_pos = atomic_groups[g_idx]
                    .iter()
                    .filter_map(|eid| index_by_id.get(eid).copied())
                    .min()
                    .unwrap_or(usize::MAX);
                let is_warm = usize::from(first_pos < max_warm_boundary);
                (is_warm, first_pos)
            });

            for g_idx in group_order {
                if is_within_budget(retained_cost) {
                    break;
                }
                if protected_groups.contains(&g_idx) {
                    continue;
                }
                let group = &atomic_groups[g_idx];
                if group.is_empty() {
                    continue;
                }
                // Check total savings across the entire atomic group before collapsing as one unit,
                // accurately including preserved signed `ContentBlock::Reasoning` costs that survive collapse!
                let group_current_cost: u64 = group
                    .iter()
                    .map(|eid| current_costs.get(eid).copied().unwrap_or(0))
                    .sum();
                let mut per_entry_new_costs: Vec<(u64, u64, u64)> = Vec::with_capacity(group.len());
                let mut group_new_cost: u64 = 0;
                for &eid in group {
                    let old_c = current_costs.get(&eid).copied().unwrap_or(0);
                    let signed_c = msg_by_id
                        .get(&eid)
                        .map(|m| signed_reasoning_cost(m))
                        .unwrap_or(0);
                    let new_c = if signed_c > 0 {
                        self.config.stub_entry_cost.saturating_add(signed_c)
                    } else {
                        self.config.stub_entry_cost.min(old_c)
                    };
                    group_new_cost = group_new_cost.saturating_add(new_c);
                    per_entry_new_costs.push((eid, old_c, new_c));
                }
                if group_new_cost >= group_current_cost {
                    continue;
                }

                // Collapse ALL entries in the atomic group together — never split!
                let stub_note = format!(
                    "[atomic exchange entries {:?} collapsed into stub pair by shake stage 3]",
                    group
                );
                let group_saved = group_current_cost - group_new_cost;
                retained_cost = retained_cost.saturating_sub(u128::from(group_saved));
                for (eid, old_c, new_c) in per_entry_new_costs {
                    let saved = old_c.saturating_sub(new_c);
                    current_costs.insert(eid, new_c);
                    actions.insert(
                        eid,
                        EntryOverlayAction::CollapsedAtomicExchange {
                            group_entry_ids: group.clone(),
                            stub_note: stub_note.clone(),
                            new_cost: new_c,
                            saved_cost: saved,
                        },
                    );
                }
                collapsed_atomic_groups.push(group.clone());
                stage3_touched = true;
            }
            if stage3_touched {
                stages_executed.push(ShakeStage::AtomicExchangeCollapse);
            }
        }

        if !is_within_budget(retained_cost) {
            // ================================================================
            // STAGE 4: Deep Prose Trim
            // ================================================================
            let mut stage4_touched = false;
            let candidates = ordered_entry_ids(messages.iter().map(|m| m.entry_id).collect());
            for eid in candidates {
                if is_within_budget(retained_cost) {
                    break;
                }
                if protected_entries.contains(&eid) {
                    continue;
                }
                // Never break an atomic exchange group in Stage 4 either.
                if entry_to_group.contains_key(&eid) {
                    continue;
                }
                let Some(msg) = msg_by_id.get(&eid) else {
                    continue;
                };
                if !has_deep_trimmable_prose(msg) {
                    continue;
                }
                let old_cost = current_costs.get(&eid).copied().unwrap_or(0);
                let signed_cost = signed_reasoning_cost(msg);
                let new_cost = if signed_cost > 0 {
                    self.config.prose_residual_cost.saturating_add(signed_cost)
                } else {
                    self.config.prose_residual_cost.min(old_cost)
                };
                if new_cost >= old_cost {
                    continue;
                }
                let saved = old_cost - new_cost;
                let excerpt = build_prose_excerpt(msg, self.config.prose_head_chars);
                retained_cost = retained_cost.saturating_sub(u128::from(saved));
                current_costs.insert(eid, new_cost);
                actions.insert(
                    eid,
                    EntryOverlayAction::DeepProseTrimmed {
                        trimmed_text: excerpt,
                        new_cost,
                        saved_cost: saved,
                    },
                );
                stage4_touched = true;
            }
            if stage4_touched {
                stages_executed.push(ShakeStage::DeepProseTrim);
            }
        }

        // Final feasibility check after all 4 stages.
        let retained_u64 = u64::try_from(retained_cost).unwrap_or(u64::MAX);
        if !fits_hysteresis_budget(retained_u64, req.context_limit) {
            return Err(MiddlewareError::BudgetInfeasible {
                minimum_cost: retained_u64,
                context_limit: req.context_limit,
                target_budget,
            });
        }

        let initial_u64 = u64::try_from(initial_cost).unwrap_or(u64::MAX);
        let digest_input = serde_json::to_vec(&(
            req.source_revision,
            req.context_limit,
            retained_u64,
            &stages_executed,
            &actions,
        ))
        .unwrap_or_default();
        let overlay_digest = ContentDigest::sha256_of(&digest_input);

        Ok(CompactionOverlay {
            source_revision: req.source_revision,
            context_limit: req.context_limit,
            target_budget,
            initial_cost: initial_u64,
            retained_cost: retained_u64,
            stages_executed,
            entry_actions: actions,
            collapsed_atomic_groups,
            overlay_digest,
        })
    }
}

// ============================================================================
// Internal Pure Helpers
// ============================================================================

/// Token cost attributable to preserved signed `ContentBlock::Reasoning { signature: Some(_), .. }`
/// blocks that cannot be altered or stripped during compaction.
fn signed_reasoning_cost(msg: &CanonicalMessage) -> u64 {
    let mut bytes: u64 = 0;
    for block in &msg.content {
        if let ContentBlock::Reasoning {
            text,
            signature: Some(sig),
        } = block
        {
            bytes = bytes.saturating_add(text.len() as u64);
            bytes = bytes.saturating_add(sig.len() as u64);
        }
    }
    if bytes == 0 {
        0
    } else {
        bytes.div_ceil(4)
    }
}

/// Deterministic integer token cost estimator (zero floats): `ceil(bytes / 4) + 8`.
pub fn estimate_message_cost(msg: &CanonicalMessage) -> u64 {
    let mut bytes: u64 = 0;
    for block in &msg.content {
        match block {
            ContentBlock::Text { text } => bytes = bytes.saturating_add(text.len() as u64),
            ContentBlock::Reasoning { text, signature } => {
                bytes = bytes.saturating_add(text.len() as u64);
                if let Some(sig) = signature {
                    bytes = bytes.saturating_add(sig.len() as u64);
                }
            }
            ContentBlock::ToolCall(spec) => {
                bytes = bytes.saturating_add(spec.tool_name.len() as u64);
                bytes = bytes.saturating_add(spec.arguments_json.to_string().len() as u64);
            }
            ContentBlock::ToolResult(res) => {
                bytes = bytes.saturating_add(res.tool_name.len() as u64);
                bytes = bytes.saturating_add(
                    serde_json::to_string(&res.outcome)
                        .map(|s| s.len() as u64)
                        .unwrap_or(16),
                );
            }
            ContentBlock::ImageRef { blob_ref, .. } => {
                bytes = bytes.saturating_add(blob_ref.as_str().len() as u64 + 64);
            }
            ContentBlock::ArtifactRef { blob_ref, .. } => {
                bytes = bytes.saturating_add(blob_ref.as_str().len() as u64 + 32);
            }
            ContentBlock::Redacted { reason, .. } => {
                bytes = bytes.saturating_add(reason.len() as u64);
            }
        }
    }
    bytes.div_ceil(4).saturating_add(8)
}

/// Merge explicit `constraints.atomic_exchange_groups` with auto-paired `(ToolCall, ToolResult)`
/// entries matching by `LogicalCallId`.
fn collect_atomic_groups(
    messages: &[CanonicalMessage],
    constraints: &ProjectionConstraints,
) -> Vec<Vec<u64>> {
    let valid_ids: BTreeSet<u64> = messages.iter().map(|m| m.entry_id).collect();
    let mut raw_groups: Vec<BTreeSet<u64>> = Vec::new();

    for group in &constraints.atomic_exchange_groups {
        let filtered: BTreeSet<u64> = group
            .iter()
            .copied()
            .filter(|id| valid_ids.contains(id))
            .collect();
        if !filtered.is_empty() {
            raw_groups.push(filtered);
        }
    }

    let mut call_to_entries: BTreeMap<LogicalCallId, BTreeSet<u64>> = BTreeMap::new();
    for msg in messages {
        for block in &msg.content {
            match block {
                ContentBlock::ToolCall(spec) => {
                    call_to_entries
                        .entry(spec.logical_call_id)
                        .or_default()
                        .insert(msg.entry_id);
                }
                ContentBlock::ToolResult(res) => {
                    call_to_entries
                        .entry(res.logical_call_id)
                        .or_default()
                        .insert(msg.entry_id);
                }
                _ => {}
            }
        }
    }
    for entries in call_to_entries.into_values() {
        if entries.len() >= 2 {
            raw_groups.push(entries);
        }
    }

    // Union overlapping groups deterministically so every entry belongs to at most one group.
    let mut merged: Vec<BTreeSet<u64>> = Vec::new();
    for group in raw_groups {
        let mut combined = group;
        let mut i = 0;
        while i < merged.len() {
            if merged[i].iter().any(|id| combined.contains(id)) {
                let other = merged.remove(i);
                combined.extend(other);
            } else {
                i += 1;
            }
        }
        merged.push(combined);
    }

    merged
        .into_iter()
        .map(|set| set.into_iter().collect())
        .collect()
}

/// Detect earlier superseded tool results (e.g. duplicate `read_file` of the same path)
/// or completely empty non-tool noise messages.
fn detect_superseded_dead_weight(messages: &[CanonicalMessage]) -> BTreeSet<u64> {
    let mut dead = BTreeSet::new();
    let mut last_read_by_path: BTreeMap<String, u64> = BTreeMap::new();

    for msg in messages {
        if msg.content.is_empty() {
            dead.insert(msg.entry_id);
            continue;
        }
        for block in &msg.content {
            if let ContentBlock::ToolResult(res) = block {
                if res.tool_name == "read_file" {
                    if let ToolOutcome::Completed { output } = &res.outcome {
                        if let Some(path) = output.details_json.get("path").and_then(|v| v.as_str())
                        {
                            if let Some(prev_eid) =
                                last_read_by_path.insert(path.to_owned(), msg.entry_id)
                            {
                                dead.insert(prev_eid);
                            }
                        }
                    }
                }
            }
        }
    }
    dead
}

fn has_structurally_trimmable_content(msg: &CanonicalMessage) -> bool {
    msg.content.iter().any(|b| match b {
        ContentBlock::ToolResult(_) => true,
        ContentBlock::Text { text } => text.len() > 240,
        // Never trim ToolCall args or signed Reasoning blocks in Stage 2!
        ContentBlock::ToolCall(_)
        | ContentBlock::Reasoning { .. }
        | ContentBlock::ImageRef { .. }
        | ContentBlock::ArtifactRef { .. }
        | ContentBlock::Redacted { .. } => false,
    })
}

fn has_deep_trimmable_prose(msg: &CanonicalMessage) -> bool {
    msg.content.iter().any(|b| match b {
        ContentBlock::Text { text } => !text.is_empty(),
        ContentBlock::Reasoning { signature, .. } => signature.is_none(),
        _ => false,
    })
}

fn truncate_chars_head(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

fn truncate_chars_tail(s: &str, max_chars: usize) -> String {
    let total = s.chars().count();
    if total <= max_chars {
        return s.to_owned();
    }
    s.chars().skip(total - max_chars).collect()
}

fn build_structural_head_tail(
    msg: &CanonicalMessage,
    head_chars: usize,
    tail_chars: usize,
) -> String {
    let mut joined = String::new();
    for block in &msg.content {
        match block {
            ContentBlock::Text { text } => {
                if !joined.is_empty() {
                    joined.push('\n');
                }
                joined.push_str(text);
            }
            ContentBlock::ToolResult(res) => {
                if let ToolOutcome::Completed { output } = &res.outcome {
                    for cb in &output.content_blocks {
                        if let ContentBlock::Text { text } = cb {
                            if !joined.is_empty() {
                                joined.push('\n');
                            }
                            joined.push_str(text);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let char_len = joined.chars().count();
    if char_len <= head_chars.saturating_add(tail_chars) {
        return joined;
    }
    let head = truncate_chars_head(&joined, head_chars);
    let tail = truncate_chars_tail(&joined, tail_chars);
    let omitted = char_len.saturating_sub(head_chars + tail_chars);
    format!("{head}\n[... {omitted} chars structurally trimmed by shake stage 2 ...]\n{tail}")
}

fn build_prose_excerpt(msg: &CanonicalMessage, head_chars: usize) -> String {
    let mut joined = String::new();
    for block in &msg.content {
        if let ContentBlock::Text { text } = block {
            if !joined.is_empty() {
                joined.push('\n');
            }
            joined.push_str(text);
        }
    }
    let head = truncate_chars_head(&joined, head_chars);
    format!("{head} [... trimmed by shake stage 4 ...]")
}

fn trim_block_preserving_tool_calls(block: &ContentBlock, trimmed_text: &str) -> ContentBlock {
    match block {
        // NEVER mutate ToolCall args or signed Reasoning!
        ContentBlock::ToolCall(_) | ContentBlock::Reasoning { .. } => block.clone(),
        ContentBlock::Text { .. } => ContentBlock::Text {
            text: trimmed_text.to_owned(),
        },
        ContentBlock::ToolResult(res) => {
            let mut updated = res.clone();
            if let ToolOutcome::Completed { output } = &mut updated.outcome {
                output.content_blocks = vec![ContentBlock::Text {
                    text: trimmed_text.to_owned(),
                }];
            }
            ContentBlock::ToolResult(updated)
        }
        other => other.clone(),
    }
}

fn collapse_block_into_stub(block: &ContentBlock, stub_note: &str) -> ContentBlock {
    match block {
        // Produce an emptied projected stub call (leaving original ToolCallSpec completely untouched).
        ContentBlock::ToolCall(spec) => ContentBlock::ToolCall(ToolCallSpec {
            logical_call_id: spec.logical_call_id,
            provider_call_id: spec.provider_call_id.clone(),
            provider_item_id: spec.provider_item_id.clone(),
            execution_owner: spec.execution_owner,
            tool_name: spec.tool_name.clone(),
            arguments_json: serde_json::json!({}),
        }),
        ContentBlock::ToolResult(res) => ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: res.logical_call_id,
            provider_call_id: res.provider_call_id.clone(),
            provider_item_id: res.provider_item_id.clone(),
            tool_name: res.tool_name.clone(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput::text(stub_note),
            },
        }),
        ContentBlock::Reasoning {
            signature: Some(_), ..
        } => block.clone(),
        _ => ContentBlock::Redacted {
            reason: stub_note.to_owned(),
            digest: None,
        },
    }
}

fn deep_trim_block(block: &ContentBlock, trimmed_text: &str) -> Option<ContentBlock> {
    match block {
        ContentBlock::Text { .. } => Some(ContentBlock::Text {
            text: trimmed_text.to_owned(),
        }),
        // Unsigned reasoning can be dropped whole in Stage 4; signed reasoning stays verbatim.
        ContentBlock::Reasoning {
            signature: None, ..
        } => None,
        other => Some(other.clone()),
    }
}
