//! TTSR stream interception DTOs, repeat/interrupt modes, and `oms ttsr` diagnostics.

use std::collections::BTreeMap;

use oms_contracts::{ExecutionContextScope, MiddlewareProposal, PromptContribution};
use serde::{Deserialize, Serialize};

use crate::ttsr::{
    TtsrAction, TtsrRule, TtsrRuleEngine,
    matcher::{CompiledPattern, TtsrPatternKind},
    stream::slice_utf8_bounded,
};

/// Repeat policy controlling how often a TTSR rule may fire within a session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum RepeatMode {
    /// Fire at most once per session (until session history is reset).
    Once,
    /// Eligible again once the next turn begins (at most once per turn).
    #[default]
    EveryTurn,
    /// Eligible again after at least `turns` turns have elapsed since the previous trigger.
    Cooldown { turns: u64 },
}

/// Interception behavior when a TTSR rule matches streaming output or a pending tool call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptMode {
    /// Queue reminder for the next turn without aborting the active stream or tool call.
    #[default]
    InjectNextTurn,
    /// Abort the active stream or block the pending tool call immediately and trigger a rewind/retry.
    AbortAndRewind,
    /// Emit a non-interrupting warning diagnostic without aborting or blocking execution.
    Warn,
}

impl InterruptMode {
    /// Precedence rank (`AbortAndRewind > InjectNextTurn > Warn`).
    const fn precedence(self) -> u8 {
        match self {
            Self::Warn => 1,
            Self::InjectNextTurn => 2,
            Self::AbortAndRewind => 3,
        }
    }

    pub(super) const fn stronger(self, other: Self) -> Self {
        if self.precedence() >= other.precedence() {
            self
        } else {
            other
        }
    }
}

/// Isolated stream channel evaluated by [`crate::TtsrRuleEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsrStreamSource {
    /// Assistant visible text deltas.
    AssistantText,
    /// Assistant reasoning/thinking deltas.
    Thinking,
    /// Pending or streaming tool-call argument payloads.
    ToolCallArguments,
}

/// Context identifying one isolated stream buffer or completed output for TTSR evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrStreamContext {
    pub source: TtsrStreamSource,
    /// Stable stream isolation key (e.g. `"assistant:text"`, `"toolcall:42"`).
    pub stream_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_id: Option<String>,
    #[serde(default)]
    pub file_paths: Vec<String>,
    pub scope: ExecutionContextScope,
    /// `true` when the stream has finished (enables finalization and judge checks).
    #[serde(default)]
    pub is_final: bool,
}

impl TtsrStreamContext {
    /// Convenience constructor for an assistant text delta context.
    pub fn assistant_text(scope: ExecutionContextScope, is_final: bool) -> Self {
        Self {
            source: TtsrStreamSource::AssistantText,
            stream_key: "assistant:text".to_owned(),
            tool_id: None,
            file_paths: Vec::new(),
            scope,
            is_final,
        }
    }

    /// Convenience constructor for an assistant thinking delta context.
    pub fn thinking(scope: ExecutionContextScope, is_final: bool) -> Self {
        Self {
            source: TtsrStreamSource::Thinking,
            stream_key: "assistant:thinking".to_owned(),
            tool_id: None,
            file_paths: Vec::new(),
            scope,
            is_final,
        }
    }

    /// Convenience constructor for a tool-call argument stream context.
    pub fn tool_call(
        stream_key: impl Into<String>,
        tool_id: impl Into<String>,
        file_paths: Vec<String>,
        scope: ExecutionContextScope,
        is_final: bool,
    ) -> Self {
        Self {
            source: TtsrStreamSource::ToolCallArguments,
            stream_key: stream_key.into(),
            tool_id: Some(tool_id.into()),
            file_paths,
            scope,
            is_final,
        }
    }
}

/// Non-interrupting warning recorded when an [`InterruptMode::Warn`] rule fires.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrWarning {
    pub rule_id: String,
    pub source: TtsrStreamSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excerpt: Option<String>,
    pub message: String,
    pub turn: u64,
}

/// Rich declarative TTSR rule specification supporting stream scoping, path globs,
/// repeat policies, interrupt modes, structural/AST patterns, and pluggable judge rules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtsrRuleSpec {
    pub rule_id: String,
    #[serde(default)]
    pub description: String,
    /// Higher priority evaluates first; ties break lexicographically by `rule_id`.
    pub priority: i32,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// One or more match patterns (any matching pattern triggers the rule).
    pub patterns: Vec<TtsrPatternKind>,
    /// Stream sources this rule applies to (empty means all sources).
    #[serde(default)]
    pub sources: Vec<TtsrStreamSource>,
    /// Optional allow-list of `tool_id`s when evaluating tool calls (`None` applies to all).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_filter: Option<Vec<String>>,
    /// Optional path globs (`*.rs`, `src/**/*.ts`); empty applies to all paths.
    #[serde(default)]
    pub path_globs: Vec<String>,
    #[serde(default)]
    pub repeat_mode: RepeatMode,
    #[serde(default)]
    pub interrupt_mode: InterruptMode,
    pub action: TtsrAction,
    /// Optional provenance path or label (e.g. `".oms/rules/no-unsafe.md"` or `"builtin"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule_source: Option<String>,
}

const fn default_enabled() -> bool {
    true
}

impl TtsrRuleSpec {
    /// Construct a new [`TtsrRuleSpec`] with sensible defaults (`enabled = true`,
    /// `repeat_mode = RepeatMode::EveryTurn` matching [`RepeatMode::default`],
    /// `interrupt_mode = InterruptMode::InjectNextTurn`).
    pub fn new(
        rule_id: impl Into<String>,
        priority: i32,
        patterns: Vec<TtsrPatternKind>,
        action: TtsrAction,
    ) -> Self {
        Self {
            rule_id: rule_id.into(),
            description: String::new(),
            priority,
            enabled: true,
            patterns,
            sources: Vec::new(),
            tool_filter: None,
            path_globs: Vec::new(),
            repeat_mode: RepeatMode::default(),
            interrupt_mode: InterruptMode::InjectNextTurn,
            action,
            rule_source: None,
        }
    }

    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    pub fn with_sources(mut self, sources: Vec<TtsrStreamSource>) -> Self {
        self.sources = sources;
        self
    }

    pub fn with_tool_filter(mut self, tools: Vec<String>) -> Self {
        self.tool_filter = Some(tools);
        self
    }

    pub fn with_path_globs(mut self, globs: Vec<String>) -> Self {
        self.path_globs = globs;
        self
    }

    pub const fn with_repeat_mode(mut self, repeat_mode: RepeatMode) -> Self {
        self.repeat_mode = repeat_mode;
        self
    }

    pub const fn with_interrupt_mode(mut self, interrupt_mode: InterruptMode) -> Self {
        self.interrupt_mode = interrupt_mode;
        self
    }

    pub fn with_rule_source(mut self, rule_source: impl Into<String>) -> Self {
        self.rule_source = Some(rule_source.into());
        self
    }

    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

impl From<TtsrRule> for TtsrRuleSpec {
    fn from(rule: TtsrRule) -> Self {
        Self {
            rule_id: rule.rule_id,
            description: String::new(),
            priority: rule.priority,
            enabled: true,
            patterns: vec![TtsrPatternKind::Regex {
                pattern: rule.pattern,
            }],
            sources: Vec::new(),
            tool_filter: rule.tool_filter,
            path_globs: Vec::new(),
            repeat_mode: RepeatMode::EveryTurn,
            interrupt_mode: InterruptMode::InjectNextTurn,
            action: rule.action,
            rule_source: None,
        }
    }
}

/// Outcome of intercepting a streaming delta, snapshot, or judged output.
#[derive(Debug, Clone, PartialEq)]
pub struct TtsrStreamDecision {
    pub matched_rule_ids: Vec<String>,
    /// Strongest [`InterruptMode`] among triggered rules (`AbortAndRewind > InjectNextTurn > Warn`).
    pub interrupt_mode: Option<InterruptMode>,
    /// `true` when at least one triggered rule requests [`InterruptMode::AbortAndRewind`].
    pub should_abort_and_rewind: bool,
    pub matched_excerpts: BTreeMap<String, String>,
    pub warnings: Vec<TtsrWarning>,
    pub proposals: Vec<MiddlewareProposal>,
    pub prompt_contributions: Vec<PromptContribution>,
    pub buffer_truncated: bool,
}

impl TtsrStreamDecision {
    pub(super) fn empty(buffer_truncated: bool) -> Self {
        Self {
            matched_rule_ids: Vec::new(),
            interrupt_mode: None,
            should_abort_and_rewind: false,
            matched_excerpts: BTreeMap::new(),
            warnings: Vec::new(),
            proposals: Vec::new(),
            prompt_contributions: Vec::new(),
            buffer_truncated,
        }
    }
}

/// Diagnostic row describing one registered rule for `oms ttsr list` and telemetry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrRuleDiagnostic {
    pub rule_id: String,
    pub description: String,
    pub priority: i32,
    pub enabled: bool,
    pub pattern_kinds: Vec<String>,
    pub sources: Vec<TtsrStreamSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_filter: Option<Vec<String>>,
    pub path_globs: Vec<String>,
    pub repeat_mode: RepeatMode,
    pub interrupt_mode: InterruptMode,
    pub action_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule_source: Option<String>,
    pub trigger_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_triggered_turn: Option<u64>,
    pub eligible_on_current_turn: bool,
    pub cooldown_remaining_turns: u64,
}

/// Engine-wide diagnostics snapshot for `oms ttsr list --json` and status views.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrDiagnosticSummary {
    pub total_rules: usize,
    pub enabled_rules: usize,
    pub disabled_rules: usize,
    pub active_stream_buffers: usize,
    pub queued_contributions: usize,
    pub pending_warnings: usize,
    pub current_turn: u64,
    pub has_judge: bool,
    pub rules: Vec<TtsrRuleDiagnostic>,
}

/// Per-rule evaluation outcome returned by dry-run [`crate::TtsrRuleEngine::test_snippet`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrSnippetRuleResult {
    pub rule_id: String,
    pub matched: bool,
    pub interrupt_mode: InterruptMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excerpt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
}

/// Dry-run report produced by [`crate::TtsrRuleEngine::test_snippet`] for `oms ttsr test`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrSnippetTestReport {
    pub source: TtsrStreamSource,
    pub matched_rule_ids: Vec<String>,
    pub input_truncated: bool,
    pub results: Vec<TtsrSnippetRuleResult>,
}

impl TtsrRuleEngine {
    /// Return per-rule diagnostics in deterministic evaluation order for `oms ttsr list`.
    pub fn list_rule_diagnostics(&self) -> Vec<TtsrRuleDiagnostic> {
        let state = self.runtime_state.read().ok();
        self.rules
            .iter()
            .map(|compiled| {
                let record = state
                    .as_ref()
                    .and_then(|st| st.trigger_records.get(&compiled.spec.rule_id));
                let eligible = compiled.spec.enabled
                    && state.as_ref().is_none_or(|st| {
                        st.can_trigger(&compiled.spec.rule_id, compiled.repeat_gate)
                    });
                let cooldown_remaining = state.as_ref().map_or(0, |st| {
                    st.cooldown_remaining(&compiled.spec.rule_id, compiled.repeat_gate)
                });
                TtsrRuleDiagnostic {
                    rule_id: compiled.spec.rule_id.clone(),
                    description: compiled.spec.description.clone(),
                    priority: compiled.spec.priority,
                    enabled: compiled.spec.enabled,
                    pattern_kinds: compiled
                        .spec
                        .patterns
                        .iter()
                        .map(|pat| pat.kind_label().to_owned())
                        .collect(),
                    sources: compiled.spec.sources.clone(),
                    tool_filter: compiled.spec.tool_filter.clone(),
                    path_globs: compiled.spec.path_globs.clone(),
                    repeat_mode: compiled.spec.repeat_mode,
                    interrupt_mode: compiled.spec.interrupt_mode,
                    action_kind: compiled.spec.action.kind_label().to_owned(),
                    rule_source: compiled.spec.rule_source.clone(),
                    trigger_count: record.map_or(0, |rec| rec.trigger_count),
                    last_triggered_turn: record.and_then(|rec| rec.last_triggered_turn),
                    eligible_on_current_turn: eligible,
                    cooldown_remaining_turns: cooldown_remaining,
                }
            })
            .collect()
    }

    /// Return a full engine diagnostics summary for `oms ttsr list --json`.
    pub fn diagnostics_summary(&self) -> TtsrDiagnosticSummary {
        let rules = self.list_rule_diagnostics();
        let enabled_rules = rules.iter().filter(|rule| rule.enabled).count();
        let disabled_rules = rules.len().saturating_sub(enabled_rules);
        let (active_stream_buffers, pending_warnings, current_turn) =
            self.runtime_state.read().map_or((0, 0, 0), |st| {
                (st.stream_buffers.len(), st.warnings.len(), st.current_turn)
            });
        TtsrDiagnosticSummary {
            total_rules: rules.len(),
            enabled_rules,
            disabled_rules,
            active_stream_buffers,
            queued_contributions: self.queued_contribution_count(),
            pending_warnings,
            current_turn,
            has_judge: self.judge.is_some(),
            rules,
        }
    }

    /// Dry-run `snippet` against every registered synchronous rule without mutating repeat
    /// history, queued contributions, or stream buffers (powers `oms ttsr test`).
    pub fn test_snippet(&self, snippet: &str, ctx: &TtsrStreamContext) -> TtsrSnippetTestReport {
        let (bounded, mut input_truncated) =
            slice_utf8_bounded(snippet, self.limits.max_input_bytes);
        let mut matched_rule_ids = Vec::new();
        let mut results = Vec::with_capacity(self.rules.len());

        for compiled in &self.rules {
            if !compiled.spec.enabled {
                results.push(TtsrSnippetRuleResult {
                    rule_id: compiled.spec.rule_id.clone(),
                    matched: false,
                    interrupt_mode: compiled.spec.interrupt_mode,
                    excerpt: None,
                    skipped_reason: Some("disabled".to_owned()),
                });
                continue;
            }
            if !compiled.matches_source(ctx.source) {
                results.push(TtsrSnippetRuleResult {
                    rule_id: compiled.spec.rule_id.clone(),
                    matched: false,
                    interrupt_mode: compiled.spec.interrupt_mode,
                    excerpt: None,
                    skipped_reason: Some("source_mismatch".to_owned()),
                });
                continue;
            }
            if !compiled.matches_tool_filter(ctx.tool_id.as_deref()) {
                results.push(TtsrSnippetRuleResult {
                    rule_id: compiled.spec.rule_id.clone(),
                    matched: false,
                    interrupt_mode: compiled.spec.interrupt_mode,
                    excerpt: None,
                    skipped_reason: Some("tool_filter_mismatch".to_owned()),
                });
                continue;
            }
            if !compiled.matches_path_globs(&ctx.file_paths) {
                results.push(TtsrSnippetRuleResult {
                    rule_id: compiled.spec.rule_id.clone(),
                    matched: false,
                    interrupt_mode: compiled.spec.interrupt_mode,
                    excerpt: None,
                    skipped_reason: Some("path_glob_mismatch".to_owned()),
                });
                continue;
            }
            if compiled.patterns.iter().all(CompiledPattern::is_judge) {
                results.push(TtsrSnippetRuleResult {
                    rule_id: compiled.spec.rule_id.clone(),
                    matched: false,
                    interrupt_mode: compiled.spec.interrupt_mode,
                    excerpt: None,
                    skipped_reason: Some("requires_async_judge".to_owned()),
                });
                continue;
            }

            let outcome = compiled.match_sync_texts(&[bounded], &ctx.file_paths);
            input_truncated |= outcome.truncated;
            if let Some(excerpt) = outcome.excerpt {
                matched_rule_ids.push(compiled.spec.rule_id.clone());
                results.push(TtsrSnippetRuleResult {
                    rule_id: compiled.spec.rule_id.clone(),
                    matched: true,
                    interrupt_mode: compiled.spec.interrupt_mode,
                    excerpt: Some(excerpt),
                    skipped_reason: None,
                });
            } else {
                results.push(TtsrSnippetRuleResult {
                    rule_id: compiled.spec.rule_id.clone(),
                    matched: false,
                    interrupt_mode: compiled.spec.interrupt_mode,
                    excerpt: None,
                    skipped_reason: None,
                });
            }
        }

        TtsrSnippetTestReport {
            source: ctx.source,
            matched_rule_ids,
            input_truncated,
            results,
        }
    }
}
