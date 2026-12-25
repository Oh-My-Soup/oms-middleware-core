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

mod bridge;
mod cost;
mod delta;
mod exchanges;
mod modes;
mod projection;

use std::collections::{BTreeMap, BTreeSet};

use oms_compaction_kernel::{
    CompactionKernelError, ShakeSpanItem, ShakeStage as KernelShakeStage,
    fits_hysteresis_budget as kernel_fits_hysteresis_budget,
    is_valid_exchange_cut as kernel_is_valid_exchange_cut,
    select_minimal_shake_stage as kernel_select_minimal_shake_stage,
    should_trigger_shake as kernel_should_trigger_shake, stage_cost as kernel_stage_cost,
    validate_span_items as kernel_validate_span_items,
};
use oms_contracts::{CanonicalMessage, ContentDigest, ProjectionConstraints};
use serde::{Deserialize, Serialize};

pub(crate) use self::exchanges::collect_atomic_groups;
pub use self::{
    bridge::ShakeCompactionResult,
    cost::{
        estimate_block_tokens, estimate_message_bytes, estimate_message_cost,
        estimate_message_tokens, estimate_transcript_bytes, estimate_transcript_tokens,
    },
    delta::{
        DEFAULT_SHAKE_PROTECT_RECENT_ENTRIES, IMAGE_REMOVED_NOTICE, SUPERSEDED_READ_NOTICE,
        ShakeDelta, ShakeEdit, ShakeMode, ShakeModeOutcome, ShakeModeRequest,
        THINKING_REMOVED_NOTICE, USELESS_RESULT_NOTICE,
    },
};
use self::{
    exchanges::detect_superseded_dead_weight,
    projection::{
        build_prose_excerpt, build_structural_head_tail, estimate_action_cost,
        has_deep_trimmable_prose, has_structurally_trimmable_content, project_message_for_action,
    },
};
use crate::error::MiddlewareError;

/// Evaluate exact 80% hysteresis budget via the Verus-verified `oms-compaction-kernel`
/// widened `u128` integer predicate (`5 * retained_cost <= 4 * context_limit`).
pub fn fits_hysteresis_budget(retained_cost: u64, context_limit: u64) -> bool {
    kernel_fits_hysteresis_budget(retained_cost, context_limit)
}

/// Evaluate exact compaction trigger predicate via the Verus-verified `oms-compaction-kernel`
/// (`total_tokens > context_limit`).
pub const fn should_trigger_compaction(total_tokens: u64, context_limit: u64) -> bool {
    kernel_should_trigger_shake(total_tokens, context_limit)
}

/// Floor of the exact 80% target token ceiling (`floor(4 * context_limit / 5)`), computed in `u128`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "floor(4 * context_limit / 5) is at most context_limit, so it fits in u64"
)]
pub const fn hysteresis_target_budget(context_limit: u64) -> u64 {
    (((context_limit as u128) * 4u128) / 5u128) as u64
}

/// Progressive stage executed by [`ShakeCompaction`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShakeStage {
    /// Stage 1: Drop dead-weight & superseded entries (never splitting atomic groups).
    SupersedeAndDeadWeight,
    /// Stage 2: Structural head/tail trim of oversized tool results & blocks (never mutating `tool_call` args).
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
    /// Legacy floor hint for Stage 2 structural trimming (actual residual costs are computed
    /// directly from the projected excerpt via [`estimate_message_cost`]).
    pub structural_residual_cost: u64,
    /// Legacy floor hint for Stage 3 collapsed atomic stubs (actual residual costs are computed
    /// directly from the projected stub via [`estimate_message_cost`]).
    pub stub_entry_cost: u64,
    /// Number of head characters preserved during Stage 4 deep prose trimming.
    pub prose_head_chars: usize,
    /// Legacy floor hint for Stage 4 deep-trimmed prose (actual residual costs are computed
    /// directly from the projected excerpt via [`estimate_message_cost`]).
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
    ///
    /// Multi-block messages emit ONE projected excerpt per compacted message rather than
    /// duplicating the combined excerpt across every original content block.
    pub fn apply(&self, original: &[CanonicalMessage]) -> Vec<CanonicalMessage> {
        let mut projected = Vec::with_capacity(original.len());

        for msg in original {
            let Some(action) = self.entry_actions.get(&msg.entry_id) else {
                projected.push(msg.clone());
                continue;
            };
            if let Some(projected_msg) = project_message_for_action(msg, action) {
                projected.push(projected_msg);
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

    /// Check whether compaction should trigger (`total_tokens > context_limit`) via the
    /// Verus-verified `oms-compaction-kernel` hysteresis trigger.
    pub const fn should_compact(total_tokens: u64, context_limit: u64) -> bool {
        kernel_should_trigger_shake(total_tokens, context_limit)
    }

    /// Plan an immutable 4-stage surgical [`CompactionOverlay`] over `messages`.
    ///
    /// Never mutates `messages`. Driven by the Verus-verified `oms-compaction-kernel`
    /// (`select_minimal_shake_stage`, `fits_hysteresis_budget`, `should_trigger_shake`,
    /// `is_valid_exchange_cut`), computing every compacted residual cost from the ACTUAL
    /// projected message via [`estimate_message_cost`] and verifying that the applied
    /// projected transcript satisfies `5 * actual_retained <= 4 * req.context_limit`.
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
            messages.iter().map(|msg| (msg.entry_id, msg)).collect();
        let index_by_id: BTreeMap<u64, usize> = messages
            .iter()
            .enumerate()
            .map(|(idx, msg)| (msg.entry_id, idx))
            .collect();

        // 1. Resolve per-entry planned & actual token costs deterministically (zero floats).
        let mut current_planned_costs: BTreeMap<u64, u64> = BTreeMap::new();
        let mut current_actual_costs: BTreeMap<u64, u64> = BTreeMap::new();
        for msg in messages {
            let actual = estimate_message_cost(msg);
            let planned = req
                .entry_costs
                .get(&msg.entry_id)
                .copied()
                .unwrap_or(actual);
            current_planned_costs.insert(msg.entry_id, planned);
            current_actual_costs.insert(msg.entry_id, actual);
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
        let mut protected_groups: BTreeSet<usize> = BTreeSet::new();
        for (g_idx, group) in atomic_groups.iter().enumerate() {
            if group.iter().any(|eid| protected_entries.contains(eid)) {
                protected_groups.insert(g_idx);
                for &eid in group {
                    protected_entries.insert(eid);
                }
            }
        }

        // 4. Precompute Stage 1 dead-weight candidates and exact projected excerpts + costs
        //    for Stage 2 (StructuralTrim), Stage 3 (AtomicExchangeCollapse), and Stage 4
        //    (DeepProseTrim) using the EXACT SAME projection & token estimator as `apply()`.
        let mut dead_candidates: BTreeSet<u64> = req.dead_weight_entry_ids.clone();
        dead_candidates.extend(detect_superseded_dead_weight(messages));

        #[expect(
            clippy::indexing_slicing,
            reason = "entry_to_group only holds indices enumerated from atomic_groups"
        )]
        let is_stage1_droppable = |eid: u64| -> bool {
            if protected_entries.contains(&eid) || !dead_candidates.contains(&eid) {
                return false;
            }
            if let Some(&g_idx) = entry_to_group.get(&eid) {
                if protected_groups.contains(&g_idx) {
                    return false;
                }
                atomic_groups[g_idx]
                    .iter()
                    .all(|member| dead_candidates.contains(member))
            } else {
                true
            }
        };

        let mut stage2_candidates: BTreeMap<u64, (String, u64)> = BTreeMap::new();
        for msg in messages {
            let eid = msg.entry_id;
            if protected_entries.contains(&eid) {
                continue;
            }
            if !has_structurally_trimmable_content(
                msg,
                self.config.structural_head_chars,
                self.config.structural_tail_chars,
            ) {
                continue;
            }
            let planned = current_planned_costs.get(&eid).copied().unwrap_or(0);
            let actual = current_actual_costs.get(&eid).copied().unwrap_or(0);
            if planned.max(actual) < self.config.structural_min_cost {
                continue;
            }
            let excerpt = build_structural_head_tail(
                msg,
                self.config.structural_head_chars,
                self.config.structural_tail_chars,
            );
            let projected_cost = estimate_action_cost(
                msg,
                &EntryOverlayAction::StructurallyTrimmed {
                    trimmed_text: excerpt.clone(),
                    new_cost: 0,
                    saved_cost: 0,
                },
            );
            stage2_candidates.insert(eid, (excerpt, projected_cost));
        }

        let mut stage3_group_stubs: BTreeMap<usize, (String, BTreeMap<u64, u64>)> = BTreeMap::new();
        for (g_idx, group) in atomic_groups.iter().enumerate() {
            if protected_groups.contains(&g_idx) || group.is_empty() {
                continue;
            }
            let stub_note = format!(
                "[atomic exchange entries {group:?} collapsed into stub pair by shake stage 3]"
            );
            let mut per_entry_costs = BTreeMap::new();
            for &eid in group {
                if let Some(msg) = msg_by_id.get(&eid) {
                    let stub_cost = estimate_action_cost(
                        msg,
                        &EntryOverlayAction::CollapsedAtomicExchange {
                            group_entry_ids: group.clone(),
                            stub_note: stub_note.clone(),
                            new_cost: 0,
                            saved_cost: 0,
                        },
                    );
                    per_entry_costs.insert(eid, stub_cost);
                }
            }
            stage3_group_stubs.insert(g_idx, (stub_note, per_entry_costs));
        }

        let mut stage4_candidates: BTreeMap<u64, (String, u64)> = BTreeMap::new();
        for msg in messages {
            let eid = msg.entry_id;
            if protected_entries.contains(&eid) || entry_to_group.contains_key(&eid) {
                continue;
            }
            if !has_deep_trimmable_prose(msg) {
                continue;
            }
            let excerpt = build_prose_excerpt(msg, self.config.prose_head_chars);
            let projected_cost = estimate_action_cost(
                msg,
                &EntryOverlayAction::DeepProseTrimmed {
                    trimmed_text: excerpt.clone(),
                    new_cost: 0,
                    saved_cost: 0,
                },
            );
            stage4_candidates.insert(eid, (excerpt, projected_cost));
        }

        // 5. Build Verus-verified `oms_compaction_kernel::ShakeSpanItem` profiles and run
        //    `validate_span_items`, `stage_cost`, and `select_minimal_shake_stage`!
        let build_span_items = |costs_map: &BTreeMap<u64, u64>| -> Vec<ShakeSpanItem> {
            messages
                .iter()
                .enumerate()
                .map(|(turn_idx, msg)| {
                    let eid = msg.entry_id;
                    let protected = protected_entries.contains(&eid);
                    let exchange_group_id = entry_to_group
                        .get(&eid)
                        .map_or(0u64, |&group_index| (group_index as u64) + 1);
                    let base = costs_map.get(&eid).copied().unwrap_or(0);
                    if protected {
                        ShakeSpanItem {
                            turn_idx,
                            exchange_group_id,
                            protected: true,
                            base_tokens: base,
                            stage1_tokens: base,
                            stage2_tokens: base,
                            stage3_tokens: base,
                        }
                    } else {
                        let s1 = if is_stage1_droppable(eid) { 0 } else { base };
                        let s2 = stage2_candidates
                            .get(&eid)
                            .map_or(s1, |&(_, cost)| cost.min(s1));
                        let s3_stub = entry_to_group
                            .get(&eid)
                            .and_then(|group_index| stage3_group_stubs.get(group_index))
                            .and_then(|(_, map)| map.get(&eid).copied())
                            .map_or(s2, |cost| cost.min(s2));
                        let s3_and_s4 = stage4_candidates
                            .get(&eid)
                            .map_or(s3_stub, |&(_, cost)| cost.min(s3_stub));
                        ShakeSpanItem {
                            turn_idx,
                            exchange_group_id,
                            protected: false,
                            base_tokens: base,
                            stage1_tokens: s1,
                            stage2_tokens: s2,
                            stage3_tokens: s3_and_s4,
                        }
                    }
                })
                .collect()
        };

        let planned_span_items = build_span_items(&current_planned_costs);
        let actual_span_items = build_span_items(&current_actual_costs);
        if !kernel_validate_span_items(&planned_span_items)
            || !kernel_validate_span_items(&actual_span_items)
        {
            return Err(MiddlewareError::InvalidConstraint(
                "compaction kernel span hierarchy invariant failed".to_owned(),
            ));
        }

        let initial_planned_u64 =
            kernel_stage_cost(&planned_span_items, KernelShakeStage::Stage0None).map_err(
                |error| match error {
                    CompactionKernelError::TokenOverflow => MiddlewareError::InvalidConstraint(
                        "total transcript token cost overflows u64".to_owned(),
                    ),
                    other => MiddlewareError::InvalidConstraint(format!(
                        "compaction kernel initial stage_cost failed: {other:?}"
                    )),
                },
            )?;
        let initial_actual_u64 =
            kernel_stage_cost(&actual_span_items, KernelShakeStage::Stage0None).map_err(
                |error| match error {
                    CompactionKernelError::TokenOverflow => MiddlewareError::InvalidConstraint(
                        "actual transcript token cost overflows u64".to_owned(),
                    ),
                    other => MiddlewareError::InvalidConstraint(format!(
                        "compaction kernel actual stage_cost failed: {other:?}"
                    )),
                },
            )?;

        let protected_planned_u64 = kernel_stage_cost(
            &planned_span_items,
            KernelShakeStage::Stage4AggressiveTailOnly,
        )
        .map_err(|error| {
            MiddlewareError::InvalidConstraint(format!(
                "compaction kernel protected cost failed: {error:?}"
            ))
        })?;
        let protected_actual_u64 = kernel_stage_cost(
            &actual_span_items,
            KernelShakeStage::Stage4AggressiveTailOnly,
        )
        .map_err(|error| {
            MiddlewareError::InvalidConstraint(format!(
                "compaction kernel protected actual cost failed: {error:?}"
            ))
        })?;

        // Run Verus-verified minimal stage selection on BOTH planned and actual profiles!
        let (planned_min_stage, _) =
            kernel_select_minimal_shake_stage(&planned_span_items, req.context_limit).map_err(
                |error| match error {
                    CompactionKernelError::BudgetInfeasible => MiddlewareError::BudgetInfeasible {
                        minimum_cost: protected_planned_u64,
                        context_limit: req.context_limit,
                        target_budget,
                    },
                    other => MiddlewareError::InvalidConstraint(format!(
                        "compaction kernel stage selection failed: {other:?}"
                    )),
                },
            )?;
        let (actual_min_stage, _) =
            kernel_select_minimal_shake_stage(&actual_span_items, req.context_limit).map_err(
                |error| match error {
                    CompactionKernelError::BudgetInfeasible => MiddlewareError::BudgetInfeasible {
                        minimum_cost: protected_planned_u64.max(protected_actual_u64),
                        context_limit: req.context_limit,
                        target_budget,
                    },
                    other => MiddlewareError::InvalidConstraint(format!(
                        "compaction kernel actual stage selection failed: {other:?}"
                    )),
                },
            )?;

        // Initialize overlay actions as Retained.
        let mut actions: BTreeMap<u64, EntryOverlayAction> = current_planned_costs
            .iter()
            .map(|(&eid, &cost)| (eid, EntryOverlayAction::Retained { cost }))
            .collect();
        let mut planned_retained: u64 = initial_planned_u64;
        let mut actual_retained: u64 = initial_actual_u64;
        let mut stages_executed: Vec<ShakeStage> = Vec::new();
        let mut collapsed_atomic_groups: Vec<Vec<u64>> = Vec::new();

        // Warm prefix boundary: entries with positional index `< max_warm_boundary` sit inside
        // the warm cached prefix and are compacted AFTER colder suffix entries whenever possible.
        let max_warm_boundary: usize = req
            .constraints
            .warm_prefix_boundaries
            .iter()
            .copied()
            .filter_map(|boundary| usize::try_from(boundary).ok())
            .max()
            .unwrap_or(0);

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

        let both_within_budget = |planned: u64, actual: u64| -> bool {
            kernel_fits_hysteresis_budget(planned, req.context_limit)
                && kernel_fits_hysteresis_budget(actual, req.context_limit)
        };

        let needs_compaction = planned_min_stage != KernelShakeStage::Stage0None
            || actual_min_stage != KernelShakeStage::Stage0None
            || !both_within_budget(planned_retained, actual_retained);

        if needs_compaction && !both_within_budget(planned_retained, actual_retained) {
            // ================================================================
            // STAGE 1: Supersede / Dead-Weight Drop
            // ================================================================
            let mut stage1_touched = false;
            let ordered_dead = ordered_entry_ids(dead_candidates.iter().copied().collect());
            for eid in ordered_dead {
                if both_within_budget(planned_retained, actual_retained) {
                    break;
                }
                if !is_stage1_droppable(eid) {
                    continue;
                }
                if let Some(&g_idx) = entry_to_group.get(&eid) {
                    #[expect(
                        clippy::indexing_slicing,
                        reason = "entry_to_group only holds indices enumerated from atomic_groups"
                    )]
                    let group = &atomic_groups[g_idx];
                    for &member in group {
                        if matches!(
                            actions.get(&member),
                            Some(EntryOverlayAction::Retained { .. })
                        ) {
                            let old_p = current_planned_costs.get(&member).copied().unwrap_or(0);
                            let old_a = current_actual_costs.get(&member).copied().unwrap_or(0);
                            planned_retained = planned_retained.saturating_sub(old_p);
                            actual_retained = actual_retained.saturating_sub(old_a);
                            current_planned_costs.insert(member, 0);
                            current_actual_costs.insert(member, 0);
                            actions.insert(
                                member,
                                EntryOverlayAction::DroppedDeadWeight {
                                    reason: "dead-weight atomic exchange dropped in stage 1"
                                        .to_owned(),
                                    saved_cost: old_p,
                                },
                            );
                            stage1_touched = true;
                        }
                    }
                } else if matches!(actions.get(&eid), Some(EntryOverlayAction::Retained { .. })) {
                    let old_p = current_planned_costs.get(&eid).copied().unwrap_or(0);
                    let old_a = current_actual_costs.get(&eid).copied().unwrap_or(0);
                    planned_retained = planned_retained.saturating_sub(old_p);
                    actual_retained = actual_retained.saturating_sub(old_a);
                    current_planned_costs.insert(eid, 0);
                    current_actual_costs.insert(eid, 0);
                    actions.insert(
                        eid,
                        EntryOverlayAction::DroppedDeadWeight {
                            reason: "superseded or dead-weight entry dropped in stage 1".to_owned(),
                            saved_cost: old_p,
                        },
                    );
                    stage1_touched = true;
                }
            }
            if stage1_touched {
                stages_executed.push(ShakeStage::SupersedeAndDeadWeight);
            }
        }

        if !both_within_budget(planned_retained, actual_retained) {
            // ================================================================
            // STAGE 2: Structural Head/Tail Trim (NEVER mutates ToolCall args!)
            // Uses ACTUAL projected excerpt cost from `estimate_message_cost`.
            // ================================================================
            let mut stage2_touched = false;
            let candidates = ordered_entry_ids(messages.iter().map(|msg| msg.entry_id).collect());
            for eid in candidates {
                if both_within_budget(planned_retained, actual_retained) {
                    break;
                }
                if !matches!(actions.get(&eid), Some(EntryOverlayAction::Retained { .. })) {
                    continue;
                }
                let Some((summary_excerpt, actual_new_cost)) = stage2_candidates.get(&eid) else {
                    continue;
                };
                let new_cost = *actual_new_cost;
                let old_p = current_planned_costs.get(&eid).copied().unwrap_or(0);
                let old_a = current_actual_costs.get(&eid).copied().unwrap_or(0);
                let planned_needs_help =
                    !kernel_fits_hysteresis_budget(planned_retained, req.context_limit);
                let actual_needs_help =
                    !kernel_fits_hysteresis_budget(actual_retained, req.context_limit);
                let helps = (planned_needs_help && new_cost < old_p)
                    || (actual_needs_help && new_cost < old_a);
                if !helps {
                    continue;
                }
                planned_retained = planned_retained
                    .saturating_sub(old_p)
                    .saturating_add(new_cost);
                actual_retained = actual_retained
                    .saturating_sub(old_a)
                    .saturating_add(new_cost);
                current_planned_costs.insert(eid, new_cost);
                current_actual_costs.insert(eid, new_cost);
                actions.insert(
                    eid,
                    EntryOverlayAction::StructurallyTrimmed {
                        trimmed_text: summary_excerpt.clone(),
                        new_cost,
                        saved_cost: old_p.saturating_sub(new_cost),
                    },
                );
                stage2_touched = true;
            }
            if stage2_touched {
                stages_executed.push(ShakeStage::StructuralTrim);
            }
        }

        if !both_within_budget(planned_retained, actual_retained) {
            // ================================================================
            // STAGE 3: Atomic `(tool_call, tool_result)` Exchange Collapse
            // Uses ACTUAL projected stub costs for every member of the group.
            // ================================================================
            let mut stage3_touched = false;
            let mut group_order: Vec<usize> = (0..atomic_groups.len()).collect();
            group_order.sort_by_key(|&g_idx| {
                #[expect(
                    clippy::indexing_slicing,
                    reason = "group_order is built from 0..atomic_groups.len()"
                )]
                let first_pos = atomic_groups[g_idx]
                    .iter()
                    .filter_map(|eid| index_by_id.get(eid).copied())
                    .min()
                    .unwrap_or(usize::MAX);
                let is_warm = usize::from(first_pos < max_warm_boundary);
                (is_warm, first_pos)
            });

            for g_idx in group_order {
                if both_within_budget(planned_retained, actual_retained) {
                    break;
                }
                let Some((stub_note, stub_costs)) = stage3_group_stubs.get(&g_idx) else {
                    continue;
                };
                #[expect(
                    clippy::indexing_slicing,
                    reason = "group_order is built from 0..atomic_groups.len()"
                )]
                let group = &atomic_groups[g_idx];
                if group.is_empty()
                    || group.iter().all(|id| {
                        matches!(
                            actions.get(id),
                            Some(EntryOverlayAction::DroppedDeadWeight { .. })
                        )
                    })
                {
                    continue;
                }

                let group_old_p: u64 = group
                    .iter()
                    .map(|eid| current_planned_costs.get(eid).copied().unwrap_or(0))
                    .fold(0u64, u64::saturating_add);
                let group_old_a: u64 = group
                    .iter()
                    .map(|eid| current_actual_costs.get(eid).copied().unwrap_or(0))
                    .fold(0u64, u64::saturating_add);
                let mut group_new: u64 = 0;
                for &eid in group {
                    let stub_cost = stub_costs.get(&eid).copied().unwrap_or(0);
                    group_new = group_new.saturating_add(stub_cost);
                }

                let planned_needs_help =
                    !kernel_fits_hysteresis_budget(planned_retained, req.context_limit);
                let actual_needs_help =
                    !kernel_fits_hysteresis_budget(actual_retained, req.context_limit);
                let helps = (planned_needs_help && group_new < group_old_p)
                    || (actual_needs_help && group_new < group_old_a);
                if !helps {
                    continue;
                }

                // Collapse ALL entries in the atomic group together — never split!
                planned_retained = planned_retained
                    .saturating_sub(group_old_p)
                    .saturating_add(group_new);
                actual_retained = actual_retained
                    .saturating_sub(group_old_a)
                    .saturating_add(group_new);
                for &eid in group {
                    let old_p = current_planned_costs.get(&eid).copied().unwrap_or(0);
                    let new_c = stub_costs.get(&eid).copied().unwrap_or(0);
                    current_planned_costs.insert(eid, new_c);
                    current_actual_costs.insert(eid, new_c);
                    actions.insert(
                        eid,
                        EntryOverlayAction::CollapsedAtomicExchange {
                            group_entry_ids: group.clone(),
                            stub_note: stub_note.clone(),
                            new_cost: new_c,
                            saved_cost: old_p.saturating_sub(new_c),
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

        if !both_within_budget(planned_retained, actual_retained) {
            // ================================================================
            // STAGE 4: Deep Prose Trim (ACTUAL projected excerpt cost)
            // ================================================================
            let mut stage4_touched = false;
            let candidates = ordered_entry_ids(messages.iter().map(|msg| msg.entry_id).collect());
            for eid in candidates {
                if both_within_budget(planned_retained, actual_retained) {
                    break;
                }
                if matches!(
                    actions.get(&eid),
                    Some(EntryOverlayAction::DroppedDeadWeight { .. })
                ) {
                    continue;
                }
                let Some((excerpt, actual_new_cost)) = stage4_candidates.get(&eid) else {
                    continue;
                };
                let new_cost = *actual_new_cost;
                let old_p = current_planned_costs.get(&eid).copied().unwrap_or(0);
                let old_a = current_actual_costs.get(&eid).copied().unwrap_or(0);
                let planned_needs_help =
                    !kernel_fits_hysteresis_budget(planned_retained, req.context_limit);
                let actual_needs_help =
                    !kernel_fits_hysteresis_budget(actual_retained, req.context_limit);
                let helps = (planned_needs_help && new_cost < old_p)
                    || (actual_needs_help && new_cost < old_a);
                if !helps {
                    continue;
                }
                planned_retained = planned_retained
                    .saturating_sub(old_p)
                    .saturating_add(new_cost);
                actual_retained = actual_retained
                    .saturating_sub(old_a)
                    .saturating_add(new_cost);
                current_planned_costs.insert(eid, new_cost);
                current_actual_costs.insert(eid, new_cost);
                actions.insert(
                    eid,
                    EntryOverlayAction::DeepProseTrimmed {
                        trimmed_text: excerpt.clone(),
                        new_cost,
                        saved_cost: old_p.saturating_sub(new_cost),
                    },
                );
                stage4_touched = true;
            }
            if stage4_touched {
                stages_executed.push(ShakeStage::DeepProseTrim);
            }
        }

        // 6. Verify atomic exchange preservation using `oms_compaction_kernel::is_valid_exchange_cut`
        //    over the `[dropped..., retained...]` partition of span items.
        let mut partitioned_items: Vec<ShakeSpanItem> =
            Vec::with_capacity(planned_span_items.len());
        let mut dropped_count = 0usize;
        for (item, msg) in planned_span_items.iter().zip(messages.iter()) {
            if matches!(
                actions.get(&msg.entry_id),
                Some(EntryOverlayAction::DroppedDeadWeight { .. })
            ) {
                partitioned_items.push(*item);
                dropped_count += 1;
            }
        }
        for (item, msg) in planned_span_items.iter().zip(messages.iter()) {
            if !matches!(
                actions.get(&msg.entry_id),
                Some(EntryOverlayAction::DroppedDeadWeight { .. })
            ) {
                partitioned_items.push(*item);
            }
        }
        if !kernel_is_valid_exchange_cut(&partitioned_items, dropped_count) {
            return Err(MiddlewareError::InvalidConstraint(
                "compaction overlay violated atomic exchange non-splitting invariant".to_owned(),
            ));
        }

        // 7. End-to-end post-apply verification:
        //    Apply the overlay, measure the ACTUAL projected transcript token cost with
        //    `estimate_transcript_tokens`, and verify BOTH planned and actual costs satisfy
        //    `5 * cost <= 4 * context_limit` and `!should_trigger_shake(cost, context_limit)`.
        let candidate_retained = planned_retained.max(actual_retained);
        let digest_input = serde_json::to_vec(&(
            req.source_revision,
            req.context_limit,
            candidate_retained,
            &stages_executed,
            &actions,
        ))
        .map_err(|error| {
            MiddlewareError::InvalidConstraint(format!("cannot digest the overlay: {error}"))
        })?;
        let overlay = CompactionOverlay {
            source_revision: req.source_revision,
            context_limit: req.context_limit,
            target_budget,
            initial_cost: initial_planned_u64,
            retained_cost: candidate_retained,
            stages_executed,
            entry_actions: actions,
            collapsed_atomic_groups,
            overlay_digest: ContentDigest::sha256_of(&digest_input),
        };

        let projected = overlay.apply(messages);
        let verified_actual_cost = estimate_transcript_tokens(&projected);
        let effective_retained = overlay.retained_cost.max(verified_actual_cost);

        if !kernel_fits_hysteresis_budget(verified_actual_cost, req.context_limit)
            || !kernel_fits_hysteresis_budget(effective_retained, req.context_limit)
            || kernel_should_trigger_shake(verified_actual_cost, req.context_limit)
            || kernel_should_trigger_shake(effective_retained, req.context_limit)
        {
            return Err(MiddlewareError::BudgetInfeasible {
                minimum_cost: effective_retained,
                context_limit: req.context_limit,
                target_budget,
            });
        }

        Ok(overlay)
    }
}
