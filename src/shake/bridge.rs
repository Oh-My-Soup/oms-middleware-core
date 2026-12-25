//! Mode-aware compaction bridge helpers for [`ShakeCompaction`].
//!
//! Enables `oms-next` to wire [`ShakeCompaction`] directly into `CompactionMode::Shake`,
//! [`PlanCompactionProtection`], and `oms-runtime::HandoffCompactionHook` with zero boilerplate.

use oms_contracts::{BranchId, CanonicalMessage, CompactionMode, SessionId};
use serde::{Deserialize, Serialize};

use crate::{
    error::MiddlewareError,
    handoff::HandoffHookInput,
    plan_mode::PlanCompactionProtection,
    shake::{
        CompactionOverlay, EntryOverlayAction, ShakeCompaction, ShakeRequest,
        estimate_message_cost, estimate_transcript_tokens,
    },
};

/// Result of running [`ShakeCompaction::compact_if_needed`] over an active transcript slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShakeCompactionResult {
    /// Compaction mode applied (always [`CompactionMode::Shake`]).
    pub mode: CompactionMode,
    /// Immutable overlay describing every per-entry transformation.
    pub overlay: CompactionOverlay,
    /// Newly projected transcript slice (input messages were never mutated).
    pub projected_messages: Vec<CanonicalMessage>,
    /// Transcript token estimate prior to surgical compaction.
    pub before_tokens: u64,
    /// Transcript token estimate of `projected_messages` after surgical compaction.
    pub after_tokens: u64,
    /// Entry IDs dropped completely in Stage 1.
    pub dropped_entry_ids: Vec<u64>,
    /// Entry IDs present in `projected_messages`.
    pub retained_entry_ids: Vec<u64>,
}

impl ShakeCompaction {
    /// Returns `true` when `mode` is handled by [`ShakeCompaction`] ([`CompactionMode::Shake`]).
    pub const fn supports_mode(mode: CompactionMode) -> bool {
        matches!(mode, CompactionMode::Shake)
    }

    /// Plan an immutable [`CompactionOverlay`] while automatically augmenting
    /// `req.constraints.protected_spans` with any active plan reads from `plan_protection`.
    pub fn plan_with_plan_protection(
        &self,
        messages: &[CanonicalMessage],
        req: &ShakeRequest,
        plan_protection: &PlanCompactionProtection,
    ) -> Result<CompactionOverlay, MiddlewareError> {
        let mut augmented = req.clone();
        plan_protection.apply_to_constraints(messages, &mut augmented.constraints);
        self.plan(messages, &augmented)
    }

    /// Mode-checked planner for [`CompactionMode::Shake`], optionally applying
    /// [`PlanCompactionProtection`] to `req.constraints`.
    pub fn plan_for_mode(
        &self,
        mode: CompactionMode,
        messages: &[CanonicalMessage],
        req: &ShakeRequest,
        plan_protection: Option<&PlanCompactionProtection>,
    ) -> Result<CompactionOverlay, MiddlewareError> {
        if !Self::supports_mode(mode) {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "ShakeCompaction only supports CompactionMode::Shake, got `{mode}`"
            )));
        }
        match plan_protection {
            Some(protection) => self.plan_with_plan_protection(messages, req, protection),
            None => self.plan(messages, req),
        }
    }

    /// High-level compaction bridge helper: checks [`Self::should_compact`] against
    /// `req.context_limit` and, when triggered, plans and applies an immutable
    /// [`CompactionOverlay`] with optional [`PlanCompactionProtection`].
    ///
    /// Returns `Ok(None)` when the transcript is already at or below `req.context_limit`.
    pub fn compact_if_needed(
        &self,
        mode: CompactionMode,
        messages: &[CanonicalMessage],
        req: &ShakeRequest,
        plan_protection: Option<&PlanCompactionProtection>,
    ) -> Result<Option<ShakeCompactionResult>, MiddlewareError> {
        if !Self::supports_mode(mode) {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "ShakeCompaction::compact_if_needed requires CompactionMode::Shake, got `{mode}`"
            )));
        }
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

        let mut planned_before_tokens: u64 = 0;
        let mut actual_before_tokens: u64 = 0;
        for msg in messages {
            let actual = estimate_message_cost(msg);
            let planned = req
                .entry_costs
                .get(&msg.entry_id)
                .copied()
                .unwrap_or(actual);
            planned_before_tokens =
                planned_before_tokens.checked_add(planned).ok_or_else(|| {
                    MiddlewareError::InvalidConstraint(
                        "total transcript token cost overflows u64".to_owned(),
                    )
                })?;
            actual_before_tokens = actual_before_tokens.checked_add(actual).ok_or_else(|| {
                MiddlewareError::InvalidConstraint(
                    "actual transcript token cost overflows u64".to_owned(),
                )
            })?;
        }

        let before_tokens = planned_before_tokens.max(actual_before_tokens);
        if !Self::should_compact(before_tokens, req.context_limit) {
            return Ok(None);
        }

        let overlay = self.plan_for_mode(mode, messages, req, plan_protection)?;
        let projected_messages = overlay.apply(messages);
        let actual_after_tokens = estimate_transcript_tokens(&projected_messages);
        let after_tokens = overlay.retained_cost.max(actual_after_tokens);

        let dropped_entry_ids: Vec<u64> = overlay
            .entry_actions
            .iter()
            .filter_map(|(&entry_id, action)| {
                matches!(action, EntryOverlayAction::DroppedDeadWeight { .. }).then_some(entry_id)
            })
            .collect();
        let retained_entry_ids: Vec<u64> =
            projected_messages.iter().map(|msg| msg.entry_id).collect();

        Ok(Some(ShakeCompactionResult {
            mode,
            overlay,
            projected_messages,
            before_tokens,
            after_tokens,
            dropped_entry_ids,
            retained_entry_ids,
        }))
    }

    /// Build a [`HandoffHookInput`] describing a completed [`ShakeCompactionResult`] so
    /// `oms-next` can forward Shake outcomes through a shared `HandoffCompactionHook` pipeline.
    pub fn to_handoff_hook_input(
        session_id: SessionId,
        branch_id: BranchId,
        result: &ShakeCompactionResult,
        focus: Option<String>,
        protected_plan_paths: Vec<String>,
    ) -> HandoffHookInput {
        let stages: Vec<&'static str> = result
            .overlay
            .stages_executed
            .iter()
            .map(|stage| match stage {
                crate::shake::ShakeStage::SupersedeAndDeadWeight => "supersede_and_dead_weight",
                crate::shake::ShakeStage::StructuralTrim => "structural_trim",
                crate::shake::ShakeStage::AtomicExchangeCollapse => "atomic_exchange_collapse",
                crate::shake::ShakeStage::DeepProseTrim => "deep_prose_trim",
            })
            .collect();

        let summary_text = format!(
            "Shake compaction reduced transcript from {} to {} tokens (stages: {:?}, dropped: {}, retained: {}).",
            result.before_tokens,
            result.after_tokens,
            stages,
            result.dropped_entry_ids.len(),
            result.retained_entry_ids.len()
        );
        let artifact = serde_json::json!({
            "kind": "shake_overlay_v1",
            "mode": result.mode.as_str(),
            "overlay_digest": result.overlay.overlay_digest.as_hex(),
            "stages_executed": stages,
            "before_tokens": result.before_tokens,
            "after_tokens": result.after_tokens,
            "dropped_entry_ids": result.dropped_entry_ids,
            "retained_entry_ids": result.retained_entry_ids,
            "protected_plan_paths": protected_plan_paths,
        });

        HandoffHookInput {
            session_id,
            branch_id,
            mode: result.mode,
            focus,
            summary_text,
            structured_artifact: Some(artifact),
            before_tokens: result.before_tokens,
            context_limit_tokens: result.overlay.context_limit,
            dropped_entry_ids: result.dropped_entry_ids.clone(),
            retained_entry_ids: result.retained_entry_ids.clone(),
            protected_plan_paths,
        }
    }
}
