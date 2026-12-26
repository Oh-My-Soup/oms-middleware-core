//! Internal stream-buffer management, compiled-rule state, and bounded queueing helpers
//! for [`crate::TtsrRuleEngine`].

use std::collections::{BTreeMap, VecDeque};

use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, ModuleIdentity, PromptContribution,
    PromptRegion, SessionId, TrustClass, TurnId,
};

use crate::{
    error::MiddlewareError,
    ttsr::{
        DEFAULT_MAX_BUFFERED_WARNINGS, DEFAULT_MAX_QUEUED_CONTRIBUTIONS_PER_SCOPE,
        DEFAULT_MAX_QUEUED_CONTRIBUTIONS_TOTAL, DEFAULT_MAX_STREAM_BUFFERS,
        MAX_JUDGE_CONTENT_BYTES, RepeatMode, TtsrAction, TtsrGlobMatcher, TtsrJudgeRequest,
        TtsrRuleEngine, TtsrRuleJudge, TtsrRuleSpec, TtsrStreamContext, TtsrStreamDecision,
        TtsrStreamSource, TtsrWarning,
        matcher::{CompiledPattern, SyncMatchOutcome, ceil_char_boundary, floor_char_boundary},
    },
};

#[derive(Debug)]
pub(super) struct CompiledTtsrRule {
    pub(super) spec: TtsrRuleSpec,
    pub(super) patterns: Vec<CompiledPattern>,
    pub(super) globs: Vec<TtsrGlobMatcher>,
    /// `None` applies the rule to every match; `Some(mode)` limits how often a prompt reminder of
    /// [`crate::TtsrRuleEngine::add_rule_spec`] repeats.
    pub(super) repeat_gate: Option<RepeatMode>,
}

impl CompiledTtsrRule {
    pub(super) fn is_deny(&self) -> bool {
        matches!(self.spec.action, TtsrAction::DenyEffect { .. })
    }

    pub(super) fn has_judge_pattern(&self) -> bool {
        self.patterns.iter().any(CompiledPattern::is_judge)
    }

    pub(super) fn matches_source(&self, source: TtsrStreamSource) -> bool {
        self.spec.sources.is_empty() || self.spec.sources.contains(&source)
    }

    pub(super) fn matches_tool_filter(&self, tool_id: Option<&str>) -> bool {
        if let Some(filter) = &self.spec.tool_filter {
            matches!(tool_id, Some(tid) if filter.iter().any(|allowed| allowed == tid))
        } else {
            true
        }
    }

    pub(super) fn matches_path_globs(&self, file_paths: &[String]) -> bool {
        if self.globs.is_empty() {
            return true;
        }
        self.globs.iter().any(|glob| glob.matches_any(file_paths))
    }

    pub(super) fn match_sync_texts(
        &self,
        texts: &[&str],
        file_paths: &[String],
    ) -> SyncMatchOutcome {
        let mut any_truncated = false;
        for pattern in &self.patterns {
            if pattern.is_judge() {
                continue;
            }
            for text in texts {
                let outcome = pattern.match_sync(text, file_paths);
                if outcome.excerpt.is_some() {
                    return outcome;
                }
                any_truncated |= outcome.truncated;
            }
        }
        SyncMatchOutcome {
            excerpt: None,
            truncated: any_truncated,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub(super) struct RuleTriggerRecord {
    pub(super) trigger_count: u64,
    pub(super) last_triggered_turn: Option<u64>,
}

pub(super) struct StreamAppendResult {
    pub(super) scan_windows: Vec<String>,
    pub(super) truncated: bool,
    pub(super) unscanned_overflow: bool,
}

#[derive(Debug, Default)]
pub(super) struct StreamBufferEntry {
    pub(super) text: String,
    pub(super) truncated: bool,
}

#[derive(Debug, Default)]
pub(super) struct TtsrRuntimeState {
    pub(super) current_turn: u64,
    /// The turn of the last tool call.
    pub(super) observed_turn: Option<(SessionId, BranchId, TurnId)>,
    pub(super) trigger_records: BTreeMap<String, RuleTriggerRecord>,
    pub(super) stream_buffers: BTreeMap<String, StreamBufferEntry>,
    pub(super) stream_buffer_order: VecDeque<String>,
    pub(super) warnings: VecDeque<TtsrWarning>,
}

impl TtsrRuntimeState {
    /// Count a new turn when a tool call comes from another turn than the one before, so that
    /// repeat limits end without a host that calls `advance_turn`.
    pub(super) fn observe_turn(&mut self, turn: (SessionId, BranchId, TurnId)) {
        let previous = self.observed_turn.replace(turn);
        if previous.is_some_and(|previous| previous != turn) {
            self.current_turn = self.current_turn.saturating_add(1);
        }
    }

    pub(super) fn can_trigger(&self, rule_id: &str, gate: Option<RepeatMode>) -> bool {
        let Some(mode) = gate else {
            return true;
        };
        let Some(last_turn) = self
            .trigger_records
            .get(rule_id)
            .and_then(|rec| rec.last_triggered_turn)
        else {
            return true;
        };
        match mode {
            RepeatMode::Once => false,
            RepeatMode::EveryTurn => self.current_turn > last_turn,
            RepeatMode::Cooldown { turns } => {
                let gap = turns.max(1);
                self.current_turn.saturating_sub(last_turn) >= gap
            }
        }
    }

    pub(super) fn cooldown_remaining(&self, rule_id: &str, gate: Option<RepeatMode>) -> u64 {
        let Some(mode) = gate else {
            return 0;
        };
        let Some(last_turn) = self
            .trigger_records
            .get(rule_id)
            .and_then(|rec| rec.last_triggered_turn)
        else {
            return 0;
        };
        match mode {
            RepeatMode::Once => u64::MAX,
            RepeatMode::EveryTurn => u64::from(self.current_turn <= last_turn),
            RepeatMode::Cooldown { turns } => {
                let gap = turns.max(1);
                gap.saturating_sub(self.current_turn.saturating_sub(last_turn))
            }
        }
    }

    pub(super) fn record_trigger(&mut self, rule_id: &str) {
        let entry = self.trigger_records.entry(rule_id.to_owned()).or_default();
        entry.trigger_count = entry.trigger_count.saturating_add(1);
        entry.last_triggered_turn = Some(self.current_turn);
    }

    pub(super) fn push_warning(&mut self, warning: TtsrWarning) {
        while self.warnings.len() >= DEFAULT_MAX_BUFFERED_WARNINGS {
            self.warnings.pop_front();
        }
        self.warnings.push_back(warning);
    }

    pub(super) fn append_stream_delta(
        &mut self,
        stream_key: &str,
        delta: &str,
        max_bytes: usize,
    ) -> StreamAppendResult {
        self.ensure_stream_buffer_slot(stream_key);
        let entry = self
            .stream_buffers
            .entry(stream_key.to_owned())
            .or_default();

        if max_bytes == 0 {
            entry.text.clear();
            let overflow = !delta.is_empty();
            if overflow {
                entry.truncated = true;
            }
            return StreamAppendResult {
                scan_windows: vec![String::new()],
                truncated: entry.truncated,
                unscanned_overflow: overflow,
            };
        }

        if entry.text.len().saturating_add(delta.len()) <= max_bytes {
            entry.text.push_str(delta);
            return StreamAppendResult {
                scan_windows: vec![entry.text.clone()],
                truncated: entry.truncated,
                unscanned_overflow: false,
            };
        }

        entry.truncated = true;

        if delta.len() <= max_bytes {
            // Scan the full boundary-spanning concatenation (`prior_tail || delta`, bounded by
            // `2 * max_bytes`) so chunk-boundary patterns can never be evicted before scanning,
            // then retain only the trailing UTF-8-aligned `<= max_bytes` suffix in `entry.text`.
            let mut combined = String::with_capacity(entry.text.len().saturating_add(delta.len()));
            combined.push_str(&entry.text);
            combined.push_str(delta);

            let excess = combined.len().saturating_sub(max_bytes);
            let drop_bytes = ceil_char_boundary(&combined, excess);
            entry.text.clear();
            entry
                .text
                .push_str(combined.get(drop_bytes..).unwrap_or(""));

            return StreamAppendResult {
                scan_windows: vec![combined],
                truncated: true,
                unscanned_overflow: false,
            };
        }

        // Single delta exceeds `max_bytes`: scan a bounded boundary-spanning head window
        // (`prior_tail || delta_head`, bounded by `2 * max_bytes`) AND the trailing sliding
        // window (retaining the tail in the buffer), and flag unscanned middle overflow so
        // callers with `DenyEffect` rules fail closed.
        let mut scan_windows = Vec::with_capacity(2);
        let head_cut = floor_char_boundary(delta, max_bytes);
        let mut head_window = String::with_capacity(entry.text.len().saturating_add(head_cut));
        head_window.push_str(&entry.text);
        if let Some(prefix_chunk) = delta.get(..head_cut) {
            head_window.push_str(prefix_chunk);
        }
        scan_windows.push(head_window);

        let tail_start = ceil_char_boundary(delta, delta.len().saturating_sub(max_bytes));
        let tail_window = delta.get(tail_start..).unwrap_or("").to_owned();
        entry.text.clone_from(&tail_window);
        scan_windows.push(tail_window);

        StreamAppendResult {
            scan_windows,
            truncated: true,
            unscanned_overflow: true,
        }
    }

    pub(super) fn replace_stream_snapshot(
        &mut self,
        stream_key: &str,
        snapshot: &str,
        max_bytes: usize,
    ) -> (String, bool) {
        self.ensure_stream_buffer_slot(stream_key);
        let (bounded, truncated) = slice_utf8_bounded(snapshot, max_bytes);
        let entry = self
            .stream_buffers
            .entry(stream_key.to_owned())
            .or_default();
        entry.text.clear();
        entry.text.push_str(bounded);
        entry.truncated = truncated;
        (entry.text.clone(), entry.truncated)
    }

    fn ensure_stream_buffer_slot(&mut self, stream_key: &str) {
        if self.stream_buffers.contains_key(stream_key) {
            return;
        }
        while self.stream_buffers.len() >= DEFAULT_MAX_STREAM_BUFFERS {
            if let Some(oldest) = self.stream_buffer_order.pop_front() {
                self.stream_buffers.remove(&oldest);
            } else {
                break;
            }
        }
        self.stream_buffer_order.push_back(stream_key.to_owned());
    }
}

pub(super) fn enqueue_bounded_contribution(
    queue: &mut VecDeque<PromptContribution>,
    contrib: PromptContribution,
) {
    let mut scope_count = queue
        .iter()
        .filter(|queued| queued.scope == contrib.scope)
        .count();
    while scope_count >= DEFAULT_MAX_QUEUED_CONTRIBUTIONS_PER_SCOPE {
        if let Some(pos) = queue
            .iter()
            .position(|queued| queued.scope == contrib.scope)
        {
            queue.remove(pos);
            scope_count = scope_count.saturating_sub(1);
        } else {
            break;
        }
    }
    while queue.len() >= DEFAULT_MAX_QUEUED_CONTRIBUTIONS_TOTAL {
        queue.pop_front();
    }
    queue.push_back(contrib);
}

/// Collect all JSON string leaf values (bounded to 64 leaves) so structural/AST patterns
/// inspect raw source code inside tool arguments (e.g. `edit_file.new_text`, `write_file.content`)
/// rather than seeing a single JSON-quoted string literal.
///
/// Returns `true` if more than 64 non-empty string leaves existed (truncation signal for
/// fail-closed enforcement, `CS-34`).
pub(super) fn collect_json_string_leaves<'value>(
    value: &'value serde_json::Value,
    out: &mut Vec<&'value str>,
) -> bool {
    let mut collected = 0usize;
    collect_json_string_leaves_inner(value, out, &mut collected)
}

fn collect_json_string_leaves_inner<'value>(
    value: &'value serde_json::Value,
    out: &mut Vec<&'value str>,
    collected: &mut usize,
) -> bool {
    const MAX_LEAVES: usize = 64;
    match value {
        serde_json::Value::String(text) if !text.is_empty() => {
            if *collected >= MAX_LEAVES {
                return true;
            }
            out.push(text);
            *collected = collected.saturating_add(1);
            false
        }
        serde_json::Value::Array(items) => {
            for item in items {
                if collect_json_string_leaves_inner(item, out, collected) {
                    return true;
                }
            }
            false
        }
        serde_json::Value::Object(map) => {
            for child in map.values() {
                if collect_json_string_leaves_inner(child, out, collected) {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// Add the keys and strings of `value` that JSON does not write as they are (bounded).
///
/// Returns `true` if escaped string count exceeded the bounded limit (`CS-34`, `CS-37`).
pub(super) fn collect_escaped_strings<'value>(
    value: &'value serde_json::Value,
    out: &mut Vec<&'value str>,
) -> bool {
    let mut collected = 0usize;
    collect_escaped_strings_inner(value, out, &mut collected)
}

fn collect_escaped_strings_inner<'value>(
    value: &'value serde_json::Value,
    out: &mut Vec<&'value str>,
    collected: &mut usize,
) -> bool {
    const MAX_ESCAPED: usize = 64;
    let is_escaped = |text: &str| {
        text.bytes()
            .any(|byte| byte < b' ' || byte == b'"' || byte == b'\\')
    };
    match value {
        serde_json::Value::String(text) if is_escaped(text) => {
            if *collected >= MAX_ESCAPED {
                return true;
            }
            out.push(text);
            *collected = collected.saturating_add(1);
            false
        }
        serde_json::Value::Array(items) => {
            for item in items {
                if collect_escaped_strings_inner(item, out, collected) {
                    return true;
                }
            }
            false
        }
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                if is_escaped(key) {
                    if *collected >= MAX_ESCAPED {
                        return true;
                    }
                    out.push(key);
                    *collected = collected.saturating_add(1);
                }
                if collect_escaped_strings_inner(child, out, collected) {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

pub(super) fn slice_utf8_bounded(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let end = floor_char_boundary(text, max_bytes);
    (text.get(..end).unwrap_or(""), true)
}

pub(super) fn build_ttsr_prompt_contribution(
    module_identity: &ModuleIdentity,
    rule_id: &str,
    priority: i32,
    scope: &ExecutionContextScope,
    placement: PromptRegion,
    content: &str,
    provenance: &str,
) -> PromptContribution {
    let digest = ContentDigest::sha256_of(content.as_bytes());
    let digest_prefix = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
    #[expect(
        clippy::expect_used,
        reason = "the fallback is a non-empty literal well under the identifier length limit"
    )]
    let blob = BlobRef::new(format!("blob:ttsr:{rule_id}:{digest_prefix}"))
        .unwrap_or_else(|_| BlobRef::new("blob:ttsr:contribution").expect("valid"));
    PromptContribution {
        module_identity: module_identity.clone(),
        contribution_id: format!("ttsr-{rule_id}"),
        placement,
        trust_class: TrustClass::TrustedStatic,
        priority,
        scope: scope.clone(),
        content_ref: blob,
        estimated_cost: (content.len() as u64).div_ceil(4).saturating_add(4),
        provenance: provenance.to_owned(),
    }
}

impl TtsrRuleEngine {
    /// Evaluate registered [`crate::TtsrPatternKind::Judge`] rules against a completed output
    /// using the configured pluggable [`TtsrRuleJudge`].
    pub async fn evaluate_judged_output(
        &self,
        content: &str,
        ctx: &TtsrStreamContext,
    ) -> Result<TtsrStreamDecision, MiddlewareError> {
        let Some(judge) = self.judge.as_ref() else {
            return Ok(TtsrStreamDecision::empty(false));
        };

        let effective_limit = self.limits.max_input_bytes.min(MAX_JUDGE_CONTENT_BYTES);
        let (bounded_content, truncated) = slice_utf8_bounded(content, effective_limit);

        let mut decision = TtsrStreamDecision::empty(truncated);

        // Pass 1: Evaluate ALL `DenyEffect` judge rules first, never gated by `RepeatMode`
        // or `max_matches_per_eval`.
        let mut has_matching_deny_judge_rule = false;
        for compiled in &self.rules {
            if !compiled.spec.enabled
                || !compiled.is_deny()
                || !compiled.has_judge_pattern()
                || !compiled.matches_source(ctx.source)
                || !compiled.matches_tool_filter(ctx.tool_id.as_deref())
                || !compiled.matches_path_globs(&ctx.file_paths)
            {
                continue;
            }
            has_matching_deny_judge_rule = true;
            self.evaluate_single_judge_rule(
                judge.as_ref(),
                compiled,
                bounded_content,
                ctx,
                &mut decision,
            )
            .await?;
        }

        // Pass 2: Evaluate non-deny judge rules bounded by `max_matches_per_eval` and `RepeatMode`.
        let mut matches_collected = 0usize;
        for compiled in &self.rules {
            if matches_collected >= self.limits.max_matches_per_eval {
                break;
            }
            if !compiled.spec.enabled
                || compiled.is_deny()
                || !compiled.has_judge_pattern()
                || !compiled.matches_source(ctx.source)
                || !compiled.matches_tool_filter(ctx.tool_id.as_deref())
                || !compiled.matches_path_globs(&ctx.file_paths)
            {
                continue;
            }
            if !self.is_rule_eligible(compiled) {
                continue;
            }
            if self
                .evaluate_single_judge_rule(
                    judge.as_ref(),
                    compiled,
                    bounded_content,
                    ctx,
                    &mut decision,
                )
                .await?
            {
                matches_collected = matches_collected.saturating_add(1);
            }
        }

        if truncated && self.limits.fail_closed_on_truncation && has_matching_deny_judge_rule {
            self.apply_stream_truncation_fail_closed(
                &mut decision,
                format!(
                    "TTSR judged output exceeded max judge scan bytes ({effective_limit}) while deny judge rules are active (fail-closed)"
                ),
            );
        }

        self.enqueue_decision_contributions(&decision.prompt_contributions);
        Ok(decision)
    }

    async fn evaluate_single_judge_rule(
        &self,
        judge: &dyn TtsrRuleJudge,
        compiled: &CompiledTtsrRule,
        bounded_content: &str,
        ctx: &TtsrStreamContext,
        decision: &mut TtsrStreamDecision,
    ) -> Result<bool, MiddlewareError> {
        for pattern in &compiled.patterns {
            let CompiledPattern::Judge(judge_pat) = pattern else {
                continue;
            };
            if let Some(prefilter) = &judge_pat.prefilter {
                if !prefilter.is_match(bounded_content) {
                    continue;
                }
            }
            let request = TtsrJudgeRequest {
                rule_id: compiled.spec.rule_id.clone(),
                question: judge_pat.question.clone(),
                content_excerpt: bounded_content.to_owned(),
                source: ctx.source,
                tool_id: ctx.tool_id.clone(),
                file_paths: ctx.file_paths.clone(),
            };
            let verdict = judge.judge_rule(&request).await.map_err(|err| {
                MiddlewareError::JudgeEvaluationFailed {
                    rule_id: compiled.spec.rule_id.clone(),
                    reason: err.to_string(),
                }
            })?;
            if verdict.violated && verdict.confidence_bps >= judge_pat.threshold_bps {
                let excerpt = verdict
                    .rationale
                    .unwrap_or_else(|| format!("judge confidence {} bps", verdict.confidence_bps));
                self.record_and_apply_rule_match(compiled, ctx, Some(excerpt), decision);
                return Ok(true);
            }
        }
        Ok(false)
    }
}
