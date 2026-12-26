//! Explicit `/shake [elide|images|thinking]` execution engine with stale-read superseding,
//! useless-result pruning, and deterministic [`ShakeDelta`] accounting.

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::{
    CanonicalMessage, ContentBlock, ContentDigest, MessageRole, ProjectionConstraints, SpanRange,
    ToolOutcome, ToolOutput,
};

use crate::{
    error::MiddlewareError,
    shake::{
        EntryOverlayAction, ShakeCompaction, ShakeRequest,
        cost::{
            estimate_message_bytes, estimate_message_cost, estimate_transcript_bytes,
            estimate_transcript_tokens,
        },
        delta::{
            IMAGE_REMOVED_NOTICE, SUPERSEDED_READ_NOTICE, ShakeDelta, ShakeEdit, ShakeMode,
            ShakeModeOutcome, ShakeModeRequest, THINKING_REMOVED_NOTICE, USELESS_RESULT_NOTICE,
        },
        exchanges::{collect_atomic_groups, detect_superseded_reads, detect_useless_results},
        fits_hysteresis_budget,
        projection::{
            build_structural_head_tail, has_structurally_trimmable_content,
            project_message_for_action,
        },
    },
};

impl ShakeCompaction {
    /// Execute an explicit `/shake [elide|images|thinking]` pass over `messages` without
    /// mutating the input slice, returning a newly projected transcript and deterministic
    /// [`ShakeDelta`] accounting.
    ///
    /// Guarantees:
    /// - Rejects stale transcript revisions (`source_revision != current_revision`).
    /// - Preserves `constraints.protected_spans` verbatim across all modes.
    /// - Preserves cryptographically signed `ContentBlock::Reasoning` blocks verbatim.
    /// - Preserves atomic `(ToolCall, ToolResult)` pairing on stale-read superseding and
    ///   useless-result pruning so provider replay never sees an orphaned tool call.
    pub fn shake_mode(
        &self,
        messages: &[CanonicalMessage],
        req: &ShakeModeRequest,
    ) -> Result<ShakeModeOutcome, MiddlewareError> {
        if req.source_revision != req.current_revision {
            return Err(MiddlewareError::StaleSourceRevision {
                expected: req.source_revision,
                current: req.current_revision,
            });
        }
        if let Some(limit) = req.context_limit {
            if limit == 0 {
                return Err(MiddlewareError::InvalidConstraint(
                    "context_limit must be > 0".to_owned(),
                ));
            }
        }

        let protected_entries = collect_protected_entries(messages, &req.constraints);

        match req.mode {
            ShakeMode::Images => Ok(run_shake_images(messages, req, &protected_entries)),
            ShakeMode::Thinking => Ok(run_shake_thinking(messages, req, &protected_entries)),
            ShakeMode::Elide => self.run_shake_elide(messages, req, &protected_entries),
        }
    }

    fn run_shake_elide(
        &self,
        messages: &[CanonicalMessage],
        req: &ShakeModeRequest,
        protected_entries: &BTreeSet<u64>,
    ) -> Result<ShakeModeOutcome, MiddlewareError> {
        let tokens_before = estimate_transcript_tokens(messages);
        let bytes_before = estimate_transcript_bytes(messages);

        // Pass 1: Lossless stale-read superseding & useless-result pruning (block-granular,
        // preserving atomic call pairing and honoring `protect_recent_entries`).
        let tail_protected = recent_tail_entry_ids(messages, req.protect_recent_entries);
        let mut pass1_protected = protected_entries.clone();
        pass1_protected.extend(tail_protected.iter().copied());

        let superseded = detect_superseded_reads(messages, &pass1_protected, &req.protected_tools);
        let superseded_keys: BTreeSet<(u64, usize)> = superseded.keys().copied().collect();
        let useless = detect_useless_results(
            messages,
            &pass1_protected,
            &req.protected_tools,
            &superseded_keys,
        );

        let mut working: Vec<CanonicalMessage> = Vec::with_capacity(messages.len());
        let mut adjusted_entry_costs: BTreeMap<u64, u64> = BTreeMap::new();
        let mut elided_in_pass1: BTreeSet<u64> = BTreeSet::new();
        let mut edits: Vec<ShakeEdit> = Vec::new();
        let mut items_elided = 0usize;
        let mut superseded_reads_elided = 0usize;
        let mut useless_results_pruned = 0usize;
        let mut tool_results_trimmed = 0usize;

        for msg in messages {
            let orig_est = estimate_message_cost(msg);
            let mut current = msg.clone();
            let mut blocks_elided_in_msg = 0usize;
            let total_blocks = msg.content.len();

            for block_idx in 0..total_blocks {
                let key = (msg.entry_id, block_idx);
                if let Some(sup_match) = superseded.get(&key) {
                    let notice = format!(
                        "{SUPERSEDED_READ_NOTICE} (`{}` updated at entry {})",
                        sup_match.path, sup_match.superseded_by_entry_id
                    );
                    if let Some(replaced) =
                        replace_single_tool_result_with_notice(&current, block_idx, &notice)
                    {
                        let before_tok = estimate_message_cost(&current);
                        let after_tok = estimate_message_cost(&replaced);
                        let before_b = estimate_message_bytes(&current);
                        let after_b = estimate_message_bytes(&replaced);
                        if after_b < before_b || after_tok < before_tok {
                            items_elided = items_elided.saturating_add(1);
                            superseded_reads_elided = superseded_reads_elided.saturating_add(1);
                            blocks_elided_in_msg = blocks_elided_in_msg.saturating_add(1);
                            edits.push(ShakeEdit::SupersededRead {
                                entry_id: msg.entry_id,
                                path: sup_match.path.clone(),
                                superseded_by_entry_id: sup_match.superseded_by_entry_id,
                                tokens_saved: before_tok.saturating_sub(after_tok),
                                bytes_saved: before_b.saturating_sub(after_b),
                            });
                            current = replaced;
                        }
                    }
                } else if let Some(useless_match) = useless.get(&key) {
                    if let Some(replaced) = replace_single_tool_result_with_notice(
                        &current,
                        block_idx,
                        USELESS_RESULT_NOTICE,
                    ) {
                        let before_tok = estimate_message_cost(&current);
                        let after_tok = estimate_message_cost(&replaced);
                        let before_b = estimate_message_bytes(&current);
                        let after_b = estimate_message_bytes(&replaced);
                        if after_b < before_b || after_tok < before_tok {
                            items_elided = items_elided.saturating_add(1);
                            useless_results_pruned = useless_results_pruned.saturating_add(1);
                            blocks_elided_in_msg = blocks_elided_in_msg.saturating_add(1);
                            edits.push(ShakeEdit::UselessResultPruned {
                                entry_id: msg.entry_id,
                                tool_name: useless_match.tool_name.clone(),
                                reason: useless_match.reason.clone(),
                                tokens_saved: before_tok.saturating_sub(after_tok),
                                bytes_saved: before_b.saturating_sub(after_b),
                            });
                            current = replaced;
                        }
                    }
                }
            }

            if blocks_elided_in_msg == 0 {
                if let Some(&cost) = req.entry_costs.get(&msg.entry_id) {
                    adjusted_entry_costs.insert(msg.entry_id, cost);
                }
            } else {
                elided_in_pass1.insert(msg.entry_id);
                if blocks_elided_in_msg < total_blocks {
                    if let Some(&orig_cost) = req.entry_costs.get(&msg.entry_id) {
                        let after_est = estimate_message_cost(&current);
                        let scaled = u64::try_from(
                            (u128::from(orig_cost) * u128::from(after_est))
                                .div_ceil(u128::from(orig_est.max(1))),
                        )
                        .unwrap_or(after_est)
                        .min(orig_cost);
                        adjusted_entry_costs.insert(msg.entry_id, scaled);
                    }
                }
            }

            working.push(current);
        }

        // Pass 2A: Budgeted elide mode -> delegate remaining pressure to Verus-verified 4-stage planner.
        if let Some(context_limit) = req.context_limit {
            let after_pass1_actual_tokens = estimate_transcript_tokens(&working);
            let after_pass1_planned_tokens = working
                .iter()
                .map(|msg| {
                    adjusted_entry_costs
                        .get(&msg.entry_id)
                        .copied()
                        .unwrap_or_else(|| estimate_message_cost(msg))
                })
                .fold(0u64, u64::saturating_add);
            if !fits_hysteresis_budget(after_pass1_planned_tokens, context_limit)
                || !fits_hysteresis_budget(after_pass1_actual_tokens, context_limit)
            {
                let mut effective_constraints = req.constraints.clone();
                // Protect the newest active tail if it fits within budget; otherwise fall back to caller constraints.
                let tail_constraints = with_recent_tail_protection(
                    &working,
                    &effective_constraints,
                    req.protect_recent_entries,
                );
                let shake_req_tail = ShakeRequest {
                    source_revision: req.source_revision,
                    current_revision: req.current_revision,
                    context_limit,
                    constraints: tail_constraints,
                    entry_costs: adjusted_entry_costs.clone(),
                    dead_weight_entry_ids: req.dead_weight_entry_ids.clone(),
                };
                let overlay = match self.plan(&working, &shake_req_tail) {
                    Ok(ov) => ov,
                    Err(MiddlewareError::BudgetInfeasible { .. }) => {
                        effective_constraints
                            .protected_spans
                            .clone_from(&req.constraints.protected_spans);
                        let fallback_req = ShakeRequest {
                            source_revision: req.source_revision,
                            current_revision: req.current_revision,
                            context_limit,
                            constraints: effective_constraints,
                            entry_costs: adjusted_entry_costs.clone(),
                            dead_weight_entry_ids: req.dead_weight_entry_ids.clone(),
                        };
                        self.plan(&working, &fallback_req)?
                    }
                    Err(other) => return Err(other),
                };

                let overlay_delta = overlay.to_shake_delta(&working, req.recorded_at_unix_ms);
                let projected = overlay.apply(&working);
                let tokens_after = estimate_transcript_tokens(&projected);
                let bytes_after = estimate_transcript_bytes(&projected);

                items_elided = items_elided.saturating_add(overlay_delta.items_elided);
                tool_results_trimmed =
                    tool_results_trimmed.saturating_add(overlay_delta.tool_results_trimmed);
                let exchanges_collapsed = overlay_delta.exchanges_collapsed;
                let prose_trimmed = overlay_delta.prose_trimmed;
                edits.extend(overlay_delta.edits);

                let delta = ShakeDelta {
                    mode: ShakeMode::Elide,
                    source_revision: req.source_revision,
                    recorded_at_unix_ms: req.recorded_at_unix_ms,
                    tokens_before,
                    tokens_after,
                    tokens_saved: 0,
                    bytes_before,
                    bytes_after,
                    bytes_saved: 0,
                    items_elided,
                    superseded_reads_elided,
                    useless_results_pruned,
                    images_removed: 0,
                    thinking_blocks_removed: 0,
                    thinking_blocks_kept: 0,
                    tool_results_trimmed,
                    exchanges_collapsed,
                    prose_trimmed,
                    edits,
                    delta_digest: ContentDigest::sha256_of(b""),
                }
                .finalize();

                return Ok(ShakeModeOutcome {
                    mode: ShakeMode::Elide,
                    projected_messages: projected,
                    delta,
                    overlay: Some(overlay),
                });
            }
        } else {
            // Pass 2B: Unbudgeted manual `/shake` / `/shake elide` -> structurally trim oversized
            // older non-protected entries while keeping active working tail verbatim!
            let tail_protected = recent_tail_entry_ids(&working, req.protect_recent_entries);
            let mut trimmed_working = Vec::with_capacity(working.len());
            for msg in &working {
                let eid = msg.entry_id;
                let is_protected = protected_entries.contains(&eid)
                    || tail_protected.contains(&eid)
                    || contains_protected_tool_result(msg, &req.protected_tools);
                if !is_protected
                    && !elided_in_pass1.contains(&eid)
                    && has_structurally_trimmable_content(
                        msg,
                        self.config.structural_head_chars,
                        self.config.structural_tail_chars,
                    )
                {
                    let before_tok = estimate_message_cost(msg);
                    let before_b = estimate_message_bytes(msg);
                    if before_tok >= self.config.structural_min_cost {
                        let excerpt = build_structural_head_tail(
                            msg,
                            self.config.structural_head_chars,
                            self.config.structural_tail_chars,
                        );
                        let action = EntryOverlayAction::StructurallyTrimmed {
                            trimmed_text: excerpt,
                            new_cost: 0,
                            saved_cost: 0,
                        };
                        if let Some(projected_msg) = project_message_for_action(msg, &action) {
                            let after_tok = estimate_message_cost(&projected_msg);
                            let after_b = estimate_message_bytes(&projected_msg);
                            if after_tok < before_tok && after_b < before_b {
                                items_elided = items_elided.saturating_add(1);
                                tool_results_trimmed = tool_results_trimmed.saturating_add(1);
                                edits.push(ShakeEdit::StructurallyTrimmed {
                                    entry_id: eid,
                                    tokens_saved: before_tok.saturating_sub(after_tok),
                                    bytes_saved: before_b.saturating_sub(after_b),
                                });
                                trimmed_working.push(projected_msg);
                                continue;
                            }
                        }
                    }
                }
                trimmed_working.push(msg.clone());
            }
            working = trimmed_working;
        }

        let tokens_after = estimate_transcript_tokens(&working);
        let bytes_after = estimate_transcript_bytes(&working);
        let delta = ShakeDelta {
            mode: ShakeMode::Elide,
            source_revision: req.source_revision,
            recorded_at_unix_ms: req.recorded_at_unix_ms,
            tokens_before,
            tokens_after,
            tokens_saved: 0,
            bytes_before,
            bytes_after,
            bytes_saved: 0,
            items_elided,
            superseded_reads_elided,
            useless_results_pruned,
            images_removed: 0,
            thinking_blocks_removed: 0,
            thinking_blocks_kept: 0,
            tool_results_trimmed,
            exchanges_collapsed: 0,
            prose_trimmed: 0,
            edits,
            delta_digest: ContentDigest::sha256_of(b""),
        }
        .finalize();

        Ok(ShakeModeOutcome {
            mode: ShakeMode::Elide,
            projected_messages: working,
            delta,
            overlay: None,
        })
    }
}

fn collect_protected_entries(
    messages: &[CanonicalMessage],
    constraints: &ProjectionConstraints,
) -> BTreeSet<u64> {
    let mut protected = BTreeSet::new();
    for msg in messages {
        let in_span = constraints
            .protected_spans
            .iter()
            .any(|span| msg.entry_id >= span.start_entry && msg.entry_id <= span.end_entry);
        if in_span {
            protected.insert(msg.entry_id);
        }
    }
    let groups = collect_atomic_groups(messages, constraints);
    for group in groups {
        if group.iter().any(|eid| protected.contains(eid)) {
            protected.extend(group);
        }
    }
    protected
}

fn recent_tail_entry_ids(
    messages: &[CanonicalMessage],
    protect_recent_entries: usize,
) -> BTreeSet<u64> {
    if protect_recent_entries == 0 {
        return BTreeSet::new();
    }
    let start = messages.len().saturating_sub(protect_recent_entries);
    messages
        .get(start..)
        .unwrap_or(&[])
        .iter()
        .map(|msg| msg.entry_id)
        .collect()
}

fn with_recent_tail_protection(
    messages: &[CanonicalMessage],
    base: &ProjectionConstraints,
    protect_recent_entries: usize,
) -> ProjectionConstraints {
    let mut augmented = base.clone();
    if protect_recent_entries == 0 || messages.is_empty() {
        return augmented;
    }
    let start = messages.len().saturating_sub(protect_recent_entries);
    if let (Some(first), Some(last)) = (messages.get(start), messages.last()) {
        augmented.protected_spans.push(SpanRange {
            start_entry: first.entry_id,
            end_entry: last.entry_id,
        });
    }
    augmented
}

fn contains_protected_tool_result(
    msg: &CanonicalMessage,
    protected_tools: &BTreeSet<String>,
) -> bool {
    if protected_tools.is_empty() {
        return false;
    }
    msg.content.iter().any(|block| {
        matches!(
            block,
            ContentBlock::ToolResult(res) if protected_tools.contains(&res.tool_name)
        )
    })
}

fn replace_single_tool_result_with_notice(
    msg: &CanonicalMessage,
    target_block_idx: usize,
    notice: &str,
) -> Option<CanonicalMessage> {
    let mut cloned = msg.clone();
    let block = cloned.content.get_mut(target_block_idx)?;
    let ContentBlock::ToolResult(res) = block else {
        return None;
    };
    let ToolOutcome::Completed { output } = &mut res.outcome else {
        return None;
    };
    if output.is_error {
        return None;
    }
    let retained_images: Vec<ContentBlock> = output
        .content_blocks
        .iter()
        .filter(|cb| matches!(cb, ContentBlock::ImageRef { .. }))
        .cloned()
        .collect();
    let mut next_blocks = Vec::with_capacity(retained_images.len().saturating_add(1));
    next_blocks.push(ContentBlock::Text {
        text: notice.to_owned(),
    });
    next_blocks.extend(retained_images);
    *output = ToolOutput {
        content_blocks: next_blocks,
        details_json: serde_json::Value::Null,
        is_error: false,
        artifacts: Vec::new(),
    };
    Some(cloned)
}

fn run_shake_images(
    messages: &[CanonicalMessage],
    req: &ShakeModeRequest,
    protected_entries: &BTreeSet<u64>,
) -> ShakeModeOutcome {
    let tokens_before = estimate_transcript_tokens(messages);
    let bytes_before = estimate_transcript_bytes(messages);
    let mut projected = Vec::with_capacity(messages.len());
    let mut edits = Vec::new();
    let mut images_removed = 0usize;
    let mut items_elided = 0usize;

    for msg in messages {
        if protected_entries.contains(&msg.entry_id) {
            projected.push(msg.clone());
            continue;
        }
        let (stripped, removed) = strip_images_from_message(msg);
        if removed > 0 {
            let before_tok = estimate_message_cost(msg);
            let after_tok = estimate_message_cost(&stripped);
            let before_b = estimate_message_bytes(msg);
            let after_b = estimate_message_bytes(&stripped);
            images_removed = images_removed.saturating_add(removed);
            items_elided = items_elided.saturating_add(removed);
            edits.push(ShakeEdit::ImagesStripped {
                entry_id: msg.entry_id,
                images_removed: removed,
                tokens_saved: before_tok.saturating_sub(after_tok),
                bytes_saved: before_b.saturating_sub(after_b),
            });
            projected.push(stripped);
        } else {
            projected.push(msg.clone());
        }
    }

    let tokens_after = estimate_transcript_tokens(&projected);
    let bytes_after = estimate_transcript_bytes(&projected);
    let delta = ShakeDelta {
        mode: ShakeMode::Images,
        source_revision: req.source_revision,
        recorded_at_unix_ms: req.recorded_at_unix_ms,
        tokens_before,
        tokens_after,
        tokens_saved: 0,
        bytes_before,
        bytes_after,
        bytes_saved: 0,
        items_elided,
        superseded_reads_elided: 0,
        useless_results_pruned: 0,
        images_removed,
        thinking_blocks_removed: 0,
        thinking_blocks_kept: 0,
        tool_results_trimmed: 0,
        exchanges_collapsed: 0,
        prose_trimmed: 0,
        edits,
        delta_digest: ContentDigest::sha256_of(b""),
    }
    .finalize();

    ShakeModeOutcome {
        mode: ShakeMode::Images,
        projected_messages: projected,
        delta,
        overlay: None,
    }
}

fn strip_images_from_message(msg: &CanonicalMessage) -> (CanonicalMessage, usize) {
    let mut cloned = msg.clone();
    let mut removed = 0usize;
    let mut next_content = Vec::with_capacity(msg.content.len());

    for block in &msg.content {
        match block {
            ContentBlock::ImageRef { .. } => {
                removed = removed.saturating_add(1);
            }
            ContentBlock::ToolResult(res) => {
                let mut updated = res.clone();
                if let ToolOutcome::Completed { output } = &mut updated.outcome {
                    let before_len = output.content_blocks.len();
                    output
                        .content_blocks
                        .retain(|cb| !matches!(cb, ContentBlock::ImageRef { .. }));
                    let dropped = before_len.saturating_sub(output.content_blocks.len());
                    if dropped > 0 {
                        removed = removed.saturating_add(dropped);
                        if output.content_blocks.is_empty() {
                            output.content_blocks.push(ContentBlock::Text {
                                text: IMAGE_REMOVED_NOTICE.to_owned(),
                            });
                        }
                    }
                }
                next_content.push(ContentBlock::ToolResult(updated));
            }
            other => next_content.push(other.clone()),
        }
    }

    if removed > 0 && next_content.is_empty() {
        next_content.push(ContentBlock::Redacted {
            reason: IMAGE_REMOVED_NOTICE.to_owned(),
            digest: None,
        });
    }
    cloned.content = next_content;
    (cloned, removed)
}

fn run_shake_thinking(
    messages: &[CanonicalMessage],
    req: &ShakeModeRequest,
    protected_entries: &BTreeSet<u64>,
) -> ShakeModeOutcome {
    let tokens_before = estimate_transcript_tokens(messages);
    let bytes_before = estimate_transcript_bytes(messages);
    let mut projected = Vec::with_capacity(messages.len());
    let mut edits = Vec::new();
    let mut thinking_blocks_removed = 0usize;
    let mut thinking_blocks_kept = 0usize;
    let mut items_elided = 0usize;

    for msg in messages {
        if msg.role != MessageRole::Assistant {
            projected.push(msg.clone());
            continue;
        }
        let signed_in_msg = msg
            .content
            .iter()
            .filter(|cb| {
                matches!(
                    cb,
                    ContentBlock::Reasoning {
                        signature: Some(_),
                        ..
                    }
                )
            })
            .count();
        if protected_entries.contains(&msg.entry_id) {
            let total_reasoning = msg
                .content
                .iter()
                .filter(|cb| matches!(cb, ContentBlock::Reasoning { .. }))
                .count();
            thinking_blocks_kept = thinking_blocks_kept.saturating_add(total_reasoning);
            projected.push(msg.clone());
            continue;
        }

        let mut next_content = Vec::with_capacity(msg.content.len());
        let mut removed_here = 0usize;
        for block in &msg.content {
            match block {
                ContentBlock::Reasoning {
                    signature: None, ..
                } => {
                    removed_here = removed_here.saturating_add(1);
                }
                other => next_content.push(other.clone()),
            }
        }
        thinking_blocks_kept = thinking_blocks_kept.saturating_add(signed_in_msg);

        if removed_here > 0 {
            if next_content.is_empty() {
                next_content.push(ContentBlock::Redacted {
                    reason: THINKING_REMOVED_NOTICE.to_owned(),
                    digest: None,
                });
            }
            let mut stripped = msg.clone();
            stripped.content = next_content;
            let before_tok = estimate_message_cost(msg);
            let after_tok = estimate_message_cost(&stripped);
            let before_b = estimate_message_bytes(msg);
            let after_b = estimate_message_bytes(&stripped);
            thinking_blocks_removed = thinking_blocks_removed.saturating_add(removed_here);
            items_elided = items_elided.saturating_add(removed_here);
            edits.push(ShakeEdit::ThinkingStripped {
                entry_id: msg.entry_id,
                blocks_removed: removed_here,
                signed_blocks_kept: signed_in_msg,
                tokens_saved: before_tok.saturating_sub(after_tok),
                bytes_saved: before_b.saturating_sub(after_b),
            });
            projected.push(stripped);
        } else {
            projected.push(msg.clone());
        }
    }

    let tokens_after = estimate_transcript_tokens(&projected);
    let bytes_after = estimate_transcript_bytes(&projected);
    let delta = ShakeDelta {
        mode: ShakeMode::Thinking,
        source_revision: req.source_revision,
        recorded_at_unix_ms: req.recorded_at_unix_ms,
        tokens_before,
        tokens_after,
        tokens_saved: 0,
        bytes_before,
        bytes_after,
        bytes_saved: 0,
        items_elided,
        superseded_reads_elided: 0,
        useless_results_pruned: 0,
        images_removed: 0,
        thinking_blocks_removed,
        thinking_blocks_kept,
        tool_results_trimmed: 0,
        exchanges_collapsed: 0,
        prose_trimmed: 0,
        edits,
        delta_digest: ContentDigest::sha256_of(b""),
    }
    .finalize();

    ShakeModeOutcome {
        mode: ShakeMode::Thinking,
        projected_messages: projected,
        delta,
        overlay: None,
    }
}
