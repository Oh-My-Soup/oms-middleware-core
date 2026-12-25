//! Internal stream-buffer management, compiled-rule state, and bounded queueing helpers
//! for [`crate::TtsrRuleEngine`].

use std::collections::{BTreeMap, VecDeque};

use oms_contracts::PromptContribution;

use crate::ttsr::{
    DEFAULT_MAX_BUFFERED_WARNINGS, DEFAULT_MAX_QUEUED_CONTRIBUTIONS_PER_SCOPE,
    DEFAULT_MAX_QUEUED_CONTRIBUTIONS_TOTAL, DEFAULT_MAX_STREAM_BUFFERS, RepeatMode, TtsrAction,
    TtsrGlobMatcher, TtsrRuleSpec, TtsrStreamSource, TtsrWarning,
    matcher::{CompiledPattern, floor_char_boundary},
};

#[derive(Debug)]
pub(super) struct CompiledTtsrRule {
    pub(super) spec: TtsrRuleSpec,
    pub(super) patterns: Vec<CompiledPattern>,
    pub(super) globs: Vec<TtsrGlobMatcher>,
    /// `None` preserves Wave 1 legacy repeatable `add_rule` semantics; `Some(mode)` enforces
    /// exact [`RepeatMode`] gating for rules registered via [`crate::TtsrRuleEngine::add_rule_spec`].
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

    pub(super) fn match_sync_texts(&self, texts: &[&str], file_paths: &[String]) -> Option<String> {
        for pattern in &self.patterns {
            if pattern.is_judge() {
                continue;
            }
            for text in texts {
                if let Some(excerpt) = pattern.match_sync(text, file_paths) {
                    return Some(excerpt);
                }
            }
        }
        None
    }
}

#[derive(Debug, Default, Clone)]
pub(super) struct RuleTriggerRecord {
    pub(super) trigger_count: u64,
    pub(super) last_triggered_turn: Option<u64>,
}

#[derive(Debug, Default)]
pub(super) struct StreamBufferEntry {
    pub(super) text: String,
    pub(super) truncated: bool,
}

#[derive(Debug, Default)]
pub(super) struct TtsrRuntimeState {
    pub(super) current_turn: u64,
    pub(super) trigger_records: BTreeMap<String, RuleTriggerRecord>,
    pub(super) stream_buffers: BTreeMap<String, StreamBufferEntry>,
    pub(super) stream_buffer_order: VecDeque<String>,
    pub(super) warnings: VecDeque<TtsrWarning>,
}

impl TtsrRuntimeState {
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
    ) -> (String, bool) {
        self.ensure_stream_buffer_slot(stream_key);
        let entry = self
            .stream_buffers
            .entry(stream_key.to_owned())
            .or_default();
        let remaining = max_bytes.saturating_sub(entry.text.len());
        if delta.len() <= remaining {
            entry.text.push_str(delta);
        } else {
            let cut = floor_char_boundary(delta, remaining);
            if let Some(chunk) = delta.get(..cut) {
                entry.text.push_str(chunk);
            }
            entry.truncated = true;
        }
        (entry.text.clone(), entry.truncated)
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

/// Collect all JSON string leaf values (bounded) so structural/AST patterns inspect raw
/// source code inside tool arguments (e.g. `edit_file.new_text`, `write_file.content`)
/// rather than seeing a single JSON-quoted string literal.
pub(super) fn collect_json_string_leaves<'value>(
    value: &'value serde_json::Value,
    out: &mut Vec<&'value str>,
) {
    const MAX_LEAVES: usize = 64;
    if out.len() >= MAX_LEAVES {
        return;
    }
    match value {
        serde_json::Value::String(text) if !text.is_empty() => out.push(text),
        serde_json::Value::Array(items) => {
            for item in items {
                if out.len() >= MAX_LEAVES {
                    break;
                }
                collect_json_string_leaves(item, out);
            }
        }
        serde_json::Value::Object(map) => {
            for child in map.values() {
                if out.len() >= MAX_LEAVES {
                    break;
                }
                collect_json_string_leaves(child, out);
            }
        }
        _ => {}
    }
}

/// Add the keys and strings of `value` that JSON does not write as they are.
pub(super) fn collect_escaped_strings<'value>(
    value: &'value serde_json::Value,
    out: &mut Vec<&'value str>,
) {
    let is_escaped = |text: &str| {
        text.bytes()
            .any(|byte| byte < b' ' || byte == b'"' || byte == b'\\')
    };
    match value {
        serde_json::Value::String(text) if is_escaped(text) => out.push(text),
        serde_json::Value::Array(items) => {
            for item in items {
                collect_escaped_strings(item, out);
            }
        }
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                if is_escaped(key) {
                    out.push(key);
                }
                collect_escaped_strings(child, out);
            }
        }
        _ => {}
    }
}

pub(super) fn slice_utf8_bounded(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let end = floor_char_boundary(text, max_bytes);
    (text.get(..end).unwrap_or(""), true)
}
