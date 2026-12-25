//! Time-Traveling Stream Rules (`TtsrRuleEngine`) — deterministic, bounded regex,
//! structural/AST-pattern, and pluggable-judge rule engine intercepting both streaming
//! assistant deltas and pending tool-call invocations (RFC-0001 §4.4 Slot 5, R15).

mod diagnostics;
mod glob;
mod matcher;
mod stream;

use std::{
    cmp::Reverse,
    collections::VecDeque,
    sync::{Arc, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, MiddlewareProposal, ModuleIdentity,
    PromptContribution, PromptRegion, SessionId, ToolInvocation, TrustClass,
};
use oms_sdk::{Middleware, SdkError};
use serde::{Deserialize, Serialize};

pub use self::{
    diagnostics::{
        InterruptMode, RepeatMode, TtsrDiagnosticSummary, TtsrRuleDiagnostic, TtsrRuleSpec,
        TtsrSnippetRuleResult, TtsrSnippetTestReport, TtsrStreamContext, TtsrStreamDecision,
        TtsrStreamSource, TtsrWarning,
    },
    glob::{MAX_GLOB_ALTERNATIVES, MAX_GLOB_PATTERN_BYTES, TtsrGlobMatcher},
    matcher::{
        DEFAULT_JUDGE_THRESHOLD_BPS, MAX_JUDGE_CONTENT_BYTES, TtsrJudgeRequest, TtsrJudgeVerdict,
        TtsrPatternKind, TtsrRuleJudge,
    },
};
use self::{
    matcher::CompiledPattern,
    stream::{
        CompiledTtsrRule, TtsrRuntimeState, collect_escaped_strings, collect_json_string_leaves,
        enqueue_bounded_contribution, slice_utf8_bounded,
    },
};
use crate::{error::MiddlewareError, path_extract::extract_paths_from_json_checked};

/// Default maximum rules permitted in a single [`TtsrRuleEngine`].
pub const DEFAULT_MAX_RULES: usize = 64;

/// Default maximum UTF-8 bytes scanned per evaluation (64 KiB).
pub const DEFAULT_MAX_INPUT_BYTES: usize = 64 * 1024;

/// Default maximum matching rules collected per evaluation.
pub const DEFAULT_MAX_MATCHES_PER_EVAL: usize = 16;

/// Default compiled regex size cap (256 KiB).
pub const DEFAULT_REGEX_SIZE_LIMIT: usize = 256 * 1024;

/// Maximum queued prompt contributions retained across all scopes.
pub const DEFAULT_MAX_QUEUED_CONTRIBUTIONS_TOTAL: usize = 256;

/// Maximum queued prompt contributions retained for any single scope.
pub const DEFAULT_MAX_QUEUED_CONTRIBUTIONS_PER_SCOPE: usize = 32;

/// Maximum isolated stream buffers held concurrently per engine (`CS-37`).
pub const DEFAULT_MAX_STREAM_BUFFERS: usize = 64;

/// Maximum buffered non-interrupting warnings retained before oldest eviction (`CS-37`).
pub const DEFAULT_MAX_BUFFERED_WARNINGS: usize = 128;

const fn default_fail_closed_on_truncation() -> bool {
    true
}

/// Bounded execution limits for [`TtsrRuleEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrLimits {
    pub max_rules: usize,
    pub max_input_bytes: usize,
    pub max_matches_per_eval: usize,
    pub regex_size_limit_bytes: usize,
    /// When `true` (default), `before_tool_authorize` fails closed with `DenyEffect`
    /// whenever input exceeds `max_input_bytes` (is truncated) and any `DenyEffect` rule is registered.
    #[serde(default = "default_fail_closed_on_truncation")]
    pub fail_closed_on_truncation: bool,
}

impl Default for TtsrLimits {
    fn default() -> Self {
        Self {
            max_rules: DEFAULT_MAX_RULES,
            max_input_bytes: DEFAULT_MAX_INPUT_BYTES,
            max_matches_per_eval: DEFAULT_MAX_MATCHES_PER_EVAL,
            regex_size_limit_bytes: DEFAULT_REGEX_SIZE_LIMIT,
            fail_closed_on_truncation: true,
        }
    }
}

/// Immutable action emitted when a [`TtsrRule`] or [`TtsrRuleSpec`] matches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TtsrAction {
    /// Emit [`MiddlewareProposal::DenyEffect`].
    DenyEffect { reason: String, hard_denial: bool },
    /// Emit [`MiddlewareProposal::ContributePrompt`] + [`PromptContribution`].
    ContributePrompt {
        placement: PromptRegion,
        content: String,
        provenance: String,
    },
    /// Emit [`MiddlewareProposal::RewriteToolArguments`] (invalidates prior approvals per R15).
    RewriteToolArguments {
        new_arguments_json: serde_json::Value,
        reason: String,
    },
}

impl TtsrAction {
    const fn kind_label(&self) -> &'static str {
        match self {
            Self::DenyEffect { .. } => "deny_effect",
            Self::ContributePrompt { .. } => "contribute_prompt",
            Self::RewriteToolArguments { .. } => "rewrite_tool_arguments",
        }
    }
}

/// Wave 1 declarative pattern/regex rule specification (100% backwards-compatible).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtsrRule {
    pub rule_id: String,
    /// Higher priority evaluates first; ties break lexicographically by `rule_id`.
    pub priority: i32,
    /// Regular expression pattern compiled with bounded size limits.
    pub pattern: String,
    /// Optional allow-list of `tool_id`s this rule applies to (`None` applies to all).
    #[serde(default)]
    pub tool_filter: Option<Vec<String>>,
    /// Immutable action produced on match.
    pub action: TtsrAction,
}

/// Result of evaluating text or a [`ToolInvocation`] against [`TtsrRuleEngine`].
#[derive(Debug, Clone, PartialEq)]
pub struct TtsrEvaluation {
    pub matched_rule_ids: Vec<String>,
    pub proposals: Vec<MiddlewareProposal>,
    pub prompt_contributions: Vec<PromptContribution>,
    pub input_truncated: bool,
}

/// Deterministic, bounded TTSR rule engine implementing [`oms_sdk::Middleware`].
pub struct TtsrRuleEngine {
    middleware_id: String,
    module_identity: ModuleIdentity,
    limits: TtsrLimits,
    rules: Vec<CompiledTtsrRule>,
    judge: Option<Arc<dyn TtsrRuleJudge>>,
    /// Bounded cache of triggered prompt contributions for `Middleware::contribute_prompt`.
    queued_contributions: RwLock<VecDeque<PromptContribution>>,
    runtime_state: RwLock<TtsrRuntimeState>,
}

impl TtsrRuleEngine {
    /// Create a fresh bounded [`TtsrRuleEngine`].
    pub fn new(module_identity: ModuleIdentity, limits: TtsrLimits) -> Self {
        Self {
            middleware_id: "oms/middleware-core/ttsr".to_owned(),
            module_identity,
            limits,
            rules: Vec::new(),
            judge: None,
            queued_contributions: RwLock::new(VecDeque::new()),
            runtime_state: RwLock::new(TtsrRuntimeState::default()),
        }
    }

    /// Attach a pluggable [`TtsrRuleJudge`] for evaluating [`TtsrPatternKind::Judge`] rules.
    pub fn with_judge(mut self, judge: Arc<dyn TtsrRuleJudge>) -> Self {
        self.judge = Some(judge);
        self
    }

    /// Replace or clear the pluggable [`TtsrRuleJudge`].
    pub fn set_judge(&mut self, judge: Option<Arc<dyn TtsrRuleJudge>>) {
        self.judge = judge;
    }

    /// Returns `true` if at least one enabled [`TtsrAction::DenyEffect`] rule is registered.
    pub fn has_deny_rules(&self) -> bool {
        self.rules
            .iter()
            .any(|compiled| compiled.spec.enabled && compiled.is_deny())
    }

    /// Current number of buffered prompt contributions across all scopes.
    pub fn queued_contribution_count(&self) -> usize {
        self.queued_contributions
            .read()
            .map_or(0, |queue| queue.len())
    }

    /// Current logical turn counter used by [`RepeatMode::EveryTurn`] and [`RepeatMode::Cooldown`].
    pub fn current_turn(&self) -> u64 {
        self.runtime_state
            .read()
            .map_or(0, |state| state.current_turn)
    }

    /// Advance the logical turn counter (call at turn boundaries) and clear per-turn stream buffers.
    pub fn advance_turn(&self) -> u64 {
        if let Ok(mut state) = self.runtime_state.write() {
            state.current_turn = state.current_turn.saturating_add(1);
            state.stream_buffers.clear();
            state.stream_buffer_order.clear();
            return state.current_turn;
        }
        0
    }

    /// Clear all isolated stream buffers without touching repeat/cooldown history.
    pub fn reset_stream_buffers(&self) {
        if let Ok(mut state) = self.runtime_state.write() {
            state.stream_buffers.clear();
            state.stream_buffer_order.clear();
        }
    }

    /// Clear one isolated stream buffer by `stream_key`.
    pub fn clear_stream_buffer(&self, stream_key: &str) {
        if let Ok(mut state) = self.runtime_state.write() {
            state.stream_buffers.remove(stream_key);
            state.stream_buffer_order.retain(|key| key != stream_key);
        }
    }

    /// Reset all repeat/cooldown history, warnings, and stream buffers while keeping registered rules.
    pub fn reset_session_history(&self) {
        if let Ok(mut state) = self.runtime_state.write() {
            *state = TtsrRuntimeState::default();
        }
        if let Ok(mut queue) = self.queued_contributions.write() {
            queue.clear();
        }
    }

    /// Drain all recorded [`TtsrWarning`]s emitted by [`InterruptMode::Warn`] rules.
    pub fn drain_warnings(&self) -> Vec<TtsrWarning> {
        self.runtime_state.write().map_or_else(
            |_| Vec::new(),
            |mut state| state.warnings.drain(..).collect(),
        )
    }

    /// Register and compile a Wave 1 [`TtsrRule`], maintaining deterministic `(Reverse(priority), rule_id)` order.
    pub fn add_rule(&mut self, rule: TtsrRule) -> Result<(), MiddlewareError> {
        self.add_rule_internal(TtsrRuleSpec::from(rule), None)
    }

    /// Register and compile a rich [`TtsrRuleSpec`] with explicit [`RepeatMode`], [`InterruptMode`],
    /// stream scoping, path globs, structural/AST patterns, or judge questions.
    ///
    /// Security invariant: [`TtsrAction::DenyEffect`] rules are NEVER suppressed by [`RepeatMode`].
    pub fn add_rule_spec(&mut self, spec: TtsrRuleSpec) -> Result<(), MiddlewareError> {
        let repeat_gate =
            (!matches!(spec.action, TtsrAction::DenyEffect { .. })).then_some(spec.repeat_mode);
        self.add_rule_internal(spec, repeat_gate)
    }

    /// Enable or disable an existing rule by `rule_id`.
    pub fn set_rule_enabled(
        &mut self,
        rule_id: &str,
        enabled: bool,
    ) -> Result<(), MiddlewareError> {
        let Some(compiled) = self
            .rules
            .iter_mut()
            .find(|item| item.spec.rule_id == rule_id)
        else {
            return Err(MiddlewareError::InvalidRule {
                rule_id: rule_id.to_owned(),
                reason: "rule_id not found".to_owned(),
            });
        };
        compiled.spec.enabled = enabled;
        Ok(())
    }

    fn add_rule_internal(
        &mut self,
        spec: TtsrRuleSpec,
        repeat_gate: Option<RepeatMode>,
    ) -> Result<(), MiddlewareError> {
        if self.rules.len() >= self.limits.max_rules {
            return Err(MiddlewareError::RuleLimitExceeded {
                max_rules: self.limits.max_rules,
            });
        }
        if spec.rule_id.trim().is_empty() {
            return Err(MiddlewareError::InvalidRule {
                rule_id: spec.rule_id,
                reason: "rule_id must not be empty".to_owned(),
            });
        }
        if self
            .rules
            .iter()
            .any(|compiled| compiled.spec.rule_id == spec.rule_id)
        {
            return Err(MiddlewareError::InvalidRule {
                rule_id: spec.rule_id,
                reason: "duplicate rule_id".to_owned(),
            });
        }
        if spec.patterns.is_empty() {
            return Err(MiddlewareError::InvalidRule {
                rule_id: spec.rule_id,
                reason: "rule must declare at least one pattern".to_owned(),
            });
        }

        let mut compiled_patterns = Vec::with_capacity(spec.patterns.len());
        for pattern in &spec.patterns {
            compiled_patterns.push(CompiledPattern::compile(
                &spec.rule_id,
                pattern,
                self.limits.regex_size_limit_bytes,
            )?);
        }

        let mut compiled_globs = Vec::with_capacity(spec.path_globs.len());
        for glob_str in &spec.path_globs {
            let matcher =
                TtsrGlobMatcher::parse(glob_str).map_err(|err| MiddlewareError::InvalidRule {
                    rule_id: spec.rule_id.clone(),
                    reason: format!("invalid path glob `{glob_str}`: {err}"),
                })?;
            compiled_globs.push(matcher);
        }

        self.rules.push(CompiledTtsrRule {
            spec,
            patterns: compiled_patterns,
            globs: compiled_globs,
            repeat_gate,
        });
        self.rules.sort_by(|left, right| {
            (Reverse(left.spec.priority), &left.spec.rule_id)
                .cmp(&(Reverse(right.spec.priority), &right.spec.rule_id))
        });
        Ok(())
    }

    /// Return ordered rule IDs in exact deterministic evaluation order.
    pub fn ordered_rule_ids(&self) -> Vec<&str> {
        self.rules
            .iter()
            .map(|compiled| compiled.spec.rule_id.as_str())
            .collect()
    }

    /// Append a streaming delta into the bounded sliding-window buffer for `ctx.stream_key`
    /// and evaluate matching rules immediately, enforcing [`RepeatMode`] (for non-deny rules)
    /// and [`InterruptMode`].
    pub fn ingest_stream_delta(&self, delta: &str, ctx: &TtsrStreamContext) -> TtsrStreamDecision {
        let append = match self.runtime_state.write() {
            Ok(mut state) => {
                state.append_stream_delta(&ctx.stream_key, delta, self.limits.max_input_bytes)
            }
            Err(_) => return TtsrStreamDecision::empty(false),
        };
        let window_refs: Vec<&str> = append.scan_windows.iter().map(String::as_str).collect();
        let mut decision = self.evaluate_stream_texts(&window_refs, ctx, append.truncated);
        if append.unscanned_overflow {
            self.apply_stream_truncation_fail_closed(&mut decision);
        }
        decision
    }

    /// Replace the isolated stream buffer with a full normalized snapshot and evaluate rules.
    pub fn evaluate_stream_snapshot(
        &self,
        snapshot: &str,
        ctx: &TtsrStreamContext,
    ) -> TtsrStreamDecision {
        let (buffered_text, truncated) = match self.runtime_state.write() {
            Ok(mut state) => state.replace_stream_snapshot(
                &ctx.stream_key,
                snapshot,
                self.limits.max_input_bytes,
            ),
            Err(_) => return TtsrStreamDecision::empty(false),
        };
        let mut decision = self.evaluate_stream_texts(&[buffered_text.as_str()], ctx, truncated);
        if truncated {
            self.apply_stream_truncation_fail_closed(&mut decision);
        }
        decision
    }

    fn apply_stream_truncation_fail_closed(&self, decision: &mut TtsrStreamDecision) {
        if !self.limits.fail_closed_on_truncation || !self.has_deny_rules() {
            return;
        }
        let already_denied = decision
            .proposals
            .iter()
            .any(|prop| matches!(prop, MiddlewareProposal::DenyEffect { .. }));
        if !already_denied {
            decision.should_abort_and_rewind = true;
            decision.interrupt_mode = Some(InterruptMode::AbortAndRewind);
            decision.proposals.push(MiddlewareProposal::DenyEffect {
                reason: format!(
                    "TTSR stream payload exceeded max_input_bytes ({}) while deny rules are active (fail-closed)",
                    self.limits.max_input_bytes
                ),
                hard_denial: true,
            });
        }
    }

    /// Evaluate registered [`TtsrPatternKind::Judge`] rules against a completed output using
    /// the configured pluggable [`TtsrRuleJudge`].
    pub async fn evaluate_judged_output(
        &self,
        content: &str,
        ctx: &TtsrStreamContext,
    ) -> Result<TtsrStreamDecision, MiddlewareError> {
        let Some(judge) = self.judge.as_ref() else {
            return Ok(TtsrStreamDecision::empty(false));
        };

        let (bounded_content, truncated) = slice_utf8_bounded(
            content,
            self.limits.max_input_bytes.min(MAX_JUDGE_CONTENT_BYTES),
        );

        let mut decision = TtsrStreamDecision::empty(truncated);

        // Pass 1: Evaluate ALL `DenyEffect` judge rules first, never gated by `RepeatMode`
        // or `max_matches_per_eval`.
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

    /// Evaluate arbitrary text against all synchronous rules with bounded scan length and match count.
    ///
    /// Security invariant: ALL [`TtsrAction::DenyEffect`] rules are evaluated FIRST without
    /// being subject to `max_matches_per_eval` saturation from non-deny rules.
    pub fn evaluate_text(
        &self,
        text: &str,
        tool_id: Option<&str>,
        scope: &ExecutionContextScope,
    ) -> TtsrEvaluation {
        self.evaluate_texts(&[text], tool_id, &[], scope)
    }

    /// Evaluate a [`ToolInvocation`]'s serialized arguments against matching TTSR rules.
    ///
    /// JSON writes a tab as `\t` and a quote as `\"`, so `rm\s+-rf` would not see a command with a
    /// tab. The strings that JSON changes are therefore also matched as the tool gets them.
    pub fn evaluate_invocation(
        &self,
        invocation: &ToolInvocation,
        scope: &ExecutionContextScope,
    ) -> TtsrEvaluation {
        let serialized = invocation.arguments_json.to_string();
        let mut texts = vec![serialized.as_str()];
        let extracted_paths = extract_paths_from_json_checked(&invocation.arguments_json);
        let mut pre_truncated = extracted_paths.truncated;
        pre_truncated |= collect_escaped_strings(&invocation.arguments_json, &mut texts);
        pre_truncated |= collect_json_string_leaves(&invocation.arguments_json, &mut texts);
        let mut eval = self.evaluate_texts(
            &texts,
            Some(&invocation.tool_id),
            &extracted_paths.paths,
            scope,
        );
        eval.input_truncated |= pre_truncated;
        eval
    }

    fn evaluate_texts(
        &self,
        texts: &[&str],
        tool_id: Option<&str>,
        file_paths: &[String],
        scope: &ExecutionContextScope,
    ) -> TtsrEvaluation {
        let mut input_truncated = false;
        let bounded: Vec<&str> = texts
            .iter()
            .map(|text| {
                let (slice, truncated) = slice_utf8_bounded(text, self.limits.max_input_bytes);
                input_truncated |= truncated;
                slice
            })
            .collect();

        let ctx = TtsrStreamContext {
            source: if tool_id.is_some() {
                TtsrStreamSource::ToolCallArguments
            } else {
                TtsrStreamSource::AssistantText
            },
            stream_key: "eval".to_owned(),
            tool_id: tool_id.map(str::to_owned),
            file_paths: file_paths.to_vec(),
            scope: scope.clone(),
            is_final: true,
        };
        let decision = self.evaluate_stream_texts_internal(&bounded, &ctx, input_truncated, false);
        TtsrEvaluation {
            matched_rule_ids: decision.matched_rule_ids,
            proposals: decision.proposals,
            prompt_contributions: decision.prompt_contributions,
            input_truncated: decision.buffer_truncated,
        }
    }

    fn evaluate_stream_texts(
        &self,
        texts: &[&str],
        ctx: &TtsrStreamContext,
        buffer_truncated: bool,
    ) -> TtsrStreamDecision {
        let decision = self.evaluate_stream_texts_internal(texts, ctx, buffer_truncated, true);
        self.enqueue_decision_contributions(&decision.prompt_contributions);
        decision
    }

    fn evaluate_stream_texts_internal(
        &self,
        bounded_texts: &[&str],
        ctx: &TtsrStreamContext,
        buffer_truncated: bool,
        commit_side_effects: bool,
    ) -> TtsrStreamDecision {
        let mut decision = TtsrStreamDecision::empty(buffer_truncated);

        // Pass 1: Evaluate ALL `DenyEffect` rules first so non-deny matches or RepeatMode can
        // NEVER mask or suppress a security deny rule.
        for compiled in &self.rules {
            if !compiled.spec.enabled
                || !compiled.is_deny()
                || !compiled.matches_source(ctx.source)
                || !compiled.matches_tool_filter(ctx.tool_id.as_deref())
                || !compiled.matches_path_globs(&ctx.file_paths)
            {
                continue;
            }
            let Some(excerpt) = compiled.match_sync_texts(bounded_texts, &ctx.file_paths) else {
                continue;
            };
            if commit_side_effects {
                self.record_and_apply_rule_match(compiled, ctx, Some(excerpt), &mut decision);
            } else {
                self.apply_rule_match_readonly(compiled, ctx, Some(excerpt), &mut decision);
            }
        }

        // Pass 2: Evaluate non-deny rules bounded by `max_matches_per_eval`.
        let mut non_deny_matches = 0usize;
        for compiled in &self.rules {
            if !compiled.spec.enabled || compiled.is_deny() {
                continue;
            }
            if non_deny_matches >= self.limits.max_matches_per_eval {
                break;
            }
            if !compiled.matches_source(ctx.source)
                || !compiled.matches_tool_filter(ctx.tool_id.as_deref())
                || !compiled.matches_path_globs(&ctx.file_paths)
            {
                continue;
            }
            if !self.is_rule_eligible(compiled) {
                continue;
            }
            let Some(excerpt) = compiled.match_sync_texts(bounded_texts, &ctx.file_paths) else {
                continue;
            };
            non_deny_matches = non_deny_matches.saturating_add(1);
            if commit_side_effects {
                self.record_and_apply_rule_match(compiled, ctx, Some(excerpt), &mut decision);
            } else {
                self.apply_rule_match_readonly(compiled, ctx, Some(excerpt), &mut decision);
            }
        }

        decision
    }

    fn is_rule_eligible(&self, compiled: &CompiledTtsrRule) -> bool {
        self.runtime_state.read().map_or(true, |st| {
            st.can_trigger(&compiled.spec.rule_id, compiled.repeat_gate)
        })
    }

    fn record_and_apply_rule_match(
        &self,
        compiled: &CompiledTtsrRule,
        ctx: &TtsrStreamContext,
        excerpt: Option<String>,
        decision: &mut TtsrStreamDecision,
    ) {
        let turn = if let Ok(mut state) = self.runtime_state.write() {
            state.record_trigger(&compiled.spec.rule_id);
            state.current_turn
        } else {
            0
        };
        self.apply_rule_match_inner(compiled, ctx, excerpt, turn, true, decision);
    }

    fn apply_rule_match_readonly(
        &self,
        compiled: &CompiledTtsrRule,
        ctx: &TtsrStreamContext,
        excerpt: Option<String>,
        decision: &mut TtsrStreamDecision,
    ) {
        let turn = self.current_turn();
        self.apply_rule_match_inner(compiled, ctx, excerpt, turn, false, decision);
    }

    fn apply_rule_match_inner(
        &self,
        compiled: &CompiledTtsrRule,
        ctx: &TtsrStreamContext,
        excerpt: Option<String>,
        turn: u64,
        record_warning_in_state: bool,
        decision: &mut TtsrStreamDecision,
    ) {
        let rule_id = compiled.spec.rule_id.clone();
        decision.matched_rule_ids.push(rule_id.clone());
        if let Some(ex) = excerpt.clone() {
            decision.matched_excerpts.insert(rule_id.clone(), ex);
        }

        let mode = compiled.spec.interrupt_mode;
        decision.interrupt_mode = Some(
            decision
                .interrupt_mode
                .map_or(mode, |existing| existing.stronger(mode)),
        );
        if mode == InterruptMode::AbortAndRewind {
            decision.should_abort_and_rewind = true;
        }

        if mode == InterruptMode::Warn {
            let warning = TtsrWarning {
                rule_id: rule_id.clone(),
                source: ctx.source,
                tool_id: ctx.tool_id.clone(),
                excerpt,
                message: if compiled.spec.description.is_empty() {
                    format!("TTSR rule `{rule_id}` matched")
                } else {
                    format!("TTSR rule `{rule_id}`: {}", compiled.spec.description)
                },
                turn,
            };
            if record_warning_in_state {
                if let Ok(mut state) = self.runtime_state.write() {
                    state.push_warning(warning.clone());
                }
            }
            decision.warnings.push(warning);
        }

        match &compiled.spec.action {
            TtsrAction::DenyEffect {
                reason,
                hard_denial,
            } => {
                decision.proposals.push(MiddlewareProposal::DenyEffect {
                    reason: reason.clone(),
                    hard_denial: *hard_denial,
                });
            }
            TtsrAction::ContributePrompt {
                placement,
                content,
                provenance,
            } => {
                let digest = ContentDigest::sha256_of(content.as_bytes());
                let digest_prefix = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
                #[expect(
                    clippy::expect_used,
                    reason = "the fallback is a non-empty literal well under the identifier length limit"
                )]
                let blob = BlobRef::new(format!("blob:ttsr:{rule_id}:{digest_prefix}"))
                    .unwrap_or_else(|_| BlobRef::new("blob:ttsr:contribution").expect("valid"));
                let contribution = PromptContribution {
                    module_identity: self.module_identity.clone(),
                    contribution_id: format!("ttsr-{rule_id}"),
                    placement: *placement,
                    trust_class: TrustClass::TrustedStatic,
                    priority: compiled.spec.priority,
                    scope: ctx.scope.clone(),
                    content_ref: blob,
                    estimated_cost: (content.len() as u64).div_ceil(4).saturating_add(4),
                    provenance: provenance.clone(),
                };
                decision
                    .proposals
                    .push(MiddlewareProposal::ContributePrompt(contribution.clone()));
                decision.prompt_contributions.push(contribution);
            }
            TtsrAction::RewriteToolArguments {
                new_arguments_json,
                reason,
            } => {
                decision
                    .proposals
                    .push(MiddlewareProposal::RewriteToolArguments {
                        new_arguments_json: new_arguments_json.clone(),
                        reason: reason.clone(),
                    });
            }
        }
    }

    fn enqueue_decision_contributions(&self, contributions: &[PromptContribution]) {
        if contributions.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.queued_contributions.write() {
            for contrib in contributions {
                enqueue_bounded_contribution(&mut guard, contrib.clone());
            }
        }
    }
}

#[async_trait]
impl Middleware for TtsrRuleEngine {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        let scope = ExecutionContextScope::Session {
            session_id: invocation.session_id,
            branch_id: invocation.branch_id,
        };
        let serialized = invocation.arguments_json.to_string();
        let mut texts = vec![serialized.as_str()];
        let extracted_paths = extract_paths_from_json_checked(&invocation.arguments_json);
        let mut input_truncated = extracted_paths.truncated;
        input_truncated |= collect_escaped_strings(&invocation.arguments_json, &mut texts);
        input_truncated |= collect_json_string_leaves(&invocation.arguments_json, &mut texts);

        let bounded: Vec<&str> = texts
            .iter()
            .map(|text| {
                let (slice, truncated) = slice_utf8_bounded(text, self.limits.max_input_bytes);
                input_truncated |= truncated;
                slice
            })
            .collect();

        let ctx = TtsrStreamContext {
            source: TtsrStreamSource::ToolCallArguments,
            stream_key: format!("toolcall:{}", invocation.logical_call_id.as_u64()),
            tool_id: Some(invocation.tool_id.clone()),
            file_paths: extracted_paths.paths,
            scope,
            is_final: true,
        };
        let decision = self.evaluate_stream_texts(&bounded, &ctx, input_truncated);

        // Security precedence 1: any explicit DenyEffect takes precedence over everything.
        if let Some(deny) = decision
            .proposals
            .iter()
            .find(|proposal| matches!(proposal, MiddlewareProposal::DenyEffect { .. }))
        {
            return Ok(deny.clone());
        }

        // Security precedence 2: fail closed when tool arguments exceed `max_input_bytes`
        // while deny rules are active, preventing padding-past-64KiB evasion.
        if self.limits.fail_closed_on_truncation
            && decision.buffer_truncated
            && self.has_deny_rules()
        {
            return Ok(MiddlewareProposal::DenyEffect {
                reason: format!(
                    "TTSR tool argument payload exceeded max_input_bytes ({}) while deny rules are active (fail-closed)",
                    self.limits.max_input_bytes
                ),
                hard_denial: true,
            });
        }

        // Precedence 3: AbortAndRewind blocks execution softly so the runtime rewinds and retries
        // with the queued TTSR prompt reminder!
        if decision.should_abort_and_rewind {
            return Ok(MiddlewareProposal::DenyEffect {
                reason: format!(
                    "TTSR abort-and-rewind triggered by rule(s): {}",
                    decision.matched_rule_ids.join(", ")
                ),
                hard_denial: false,
            });
        }

        // Precedence 4: Rewrites take precedence over queued contributions (which wait in the
        // queue for `contribute_prompt`).
        let is_rewrite = |proposal: &MiddlewareProposal| {
            matches!(proposal, MiddlewareProposal::RewriteToolArguments { .. })
        };
        if let Some(rewrite) = decision.proposals.iter().find(|prop| is_rewrite(prop)) {
            return Ok(rewrite.clone());
        }

        // Warn-only matches must not alter tool authorization.
        if decision.interrupt_mode == Some(InterruptMode::Warn) {
            return Ok(MiddlewareProposal::AllowUnchanged);
        }

        Ok(decision
            .proposals
            .into_iter()
            .next()
            .unwrap_or(MiddlewareProposal::AllowUnchanged))
    }

    async fn contribute_prompt(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        _scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let session_scope = ExecutionContextScope::Session {
            session_id,
            branch_id,
        };
        let mut guard = self
            .queued_contributions
            .write()
            .map_err(|_| SdkError::Internal("TTSR contribution lock poisoned".into()))?;
        let mut matching = Vec::new();
        guard.retain(|contrib| {
            if contrib.scope == session_scope {
                matching.push(contrib.clone());
                false
            } else {
                true
            }
        });
        Ok(matching)
    }
}
