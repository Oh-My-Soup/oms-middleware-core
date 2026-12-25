//! Compaction protection metadata ensuring active plan files survive compaction intact.
//!
//! Tracks the canonical `local://PLAN.md` alias, the session's active `local://<slug>-plan.md`
//! reference, and any optional `.oms/plans/<slug>.md` autosave path.
//! - For [`crate::ShakeCompaction`], protects **only the newest** plan read (its paired
//!   `ToolCall` and `ToolResult`) so older historical reads can still be compacted.
//! - For [`crate::HandoffCompaction`], callers carry [`PlanCompactionProtection::protected_plan_paths`]
//!   into the handoff summary and structured artifact rather than pinning early read entries in
//!   `protected_spans` (which would block prefix compaction after an early plan read).

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::{
    CanonicalMessage, ContentBlock, LogicalCallId, ProjectionConstraints, RelativeResourcePath,
    ResourceHandleId, SpanRange, ToolOutcome,
};
use serde::{Deserialize, Serialize};

use crate::plan_mode::{
    sandbox::PlanSandbox,
    slug::{LOCAL_PLAN_ALIAS_URL, LOCAL_PLAN_SCHEME},
};

/// Read tool names whose transcript entries are inspected for plan-file compaction protection.
const PLAN_READ_TOOL_NAMES: &[&str] = &["read_file", "read"];

/// Argument keys inspected on read `ToolCall` blocks for protected plan references.
const READ_CALL_TARGET_KEYS: &[&str] = &["uri", "path", "file_path", "plan_path"];

/// Detail keys inspected on read `ToolResult` blocks (`oms-tool-files` stores canonical internal
/// URIs under `details_json["uri"]` and filesystem/display paths under `details_json["path"]` /
/// `details_json["resolved_path"]`).
const READ_RESULT_TARGET_KEYS: &[&str] = &["uri", "path", "file_path", "resolved_path"];

/// Compaction protection metadata describing active plan file paths that must be preserved
/// across compaction boundaries (`ShakeCompaction` and `HandoffCompaction`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanCompactionProtection {
    /// Canonical deduplicated list of protected plan paths (e.g. `local://PLAN.md`,
    /// `local://<slug>-plan.md`, and optionally `.oms/plans/<slug>.md`).
    pub protected_plan_paths: Vec<String>,
    /// Opaque sandbox root handle associated with the active plan file, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_root_handle: Option<ResourceHandleId>,
    /// Single-segment relative filename `<slug>-plan.md` inside `sandbox_root_handle`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_plan_relative_path: Option<RelativeResourcePath>,
    /// Optional resolved absolute on-disk path normalized with `/` separators for matching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_file_path: Option<String>,
}

impl PlanCompactionProtection {
    /// Empty protection set (used when Plan Mode is [`crate::PlanModeState::Inactive`]).
    pub const fn empty() -> Self {
        Self {
            protected_plan_paths: Vec::new(),
            sandbox_root_handle: None,
            active_plan_relative_path: None,
            resolved_file_path: None,
        }
    }

    /// Construct compaction protection metadata from an active [`PlanSandbox`] and optional
    /// workspace-relative autosave path (`.oms/plans/<slug>.md`).
    pub fn from_sandbox(
        sandbox: &PlanSandbox,
        autosave_path: Option<&RelativeResourcePath>,
    ) -> Self {
        let mut protected_plan_paths = vec![
            LOCAL_PLAN_ALIAS_URL.to_owned(),
            sandbox.local_url().to_owned(),
        ];
        if let Some(autosave) = autosave_path {
            let autosave_str = autosave.as_str().to_owned();
            if !protected_plan_paths.contains(&autosave_str) {
                protected_plan_paths.push(autosave_str);
            }
        }

        let resolved_normalized =
            normalize_path_separators(&sandbox.resolved_file_path().to_string_lossy());

        Self {
            protected_plan_paths,
            sandbox_root_handle: Some(sandbox.sandbox_root_handle().clone()),
            active_plan_relative_path: Some(sandbox.relative_path().clone()),
            resolved_file_path: Some(resolved_normalized),
        }
    }

    /// Returns `true` when no plan paths are currently protected.
    pub const fn is_empty(&self) -> bool {
        self.protected_plan_paths.is_empty()
    }

    /// Returns `true` when `raw_path` targets any protected plan path.
    ///
    /// Normalizes `local:/` vs `local://` scheme spelling and strips optional trailing read
    /// selectors (`:1-50`, `:raw`) on `local://` URLs.
    pub fn matches_read_path(&self, raw_path: &str) -> bool {
        if self.protected_plan_paths.is_empty() {
            return false;
        }
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            return false;
        }

        let normalized = normalize_plan_url_for_matching(trimmed);
        for target in &self.protected_plan_paths {
            let norm_target = normalize_plan_url_for_matching(target);
            if normalized == norm_target {
                return true;
            }
            if let Some(rest) = normalized.strip_prefix(&norm_target) {
                if rest.starts_with(':') {
                    return true;
                }
            }
        }

        if let Some(resolved) = &self.resolved_file_path {
            let norm_candidate = normalize_path_separators(trimmed);
            if norm_candidate == *resolved {
                return true;
            }
        }

        false
    }

    /// Returns `true` when a read tool invocation (`tool_name`, optional `root_handle`, `path`)
    /// targets a protected plan artifact.
    pub fn matches_tool_read(
        &self,
        tool_name: &str,
        root_handle: Option<&str>,
        path: &str,
    ) -> bool {
        if !PLAN_READ_TOOL_NAMES.contains(&tool_name) {
            return false;
        }
        if self.matches_read_path(path) {
            return true;
        }
        if let (Some(expected_handle), Some(expected_rel), Some(actual_handle)) = (
            self.sandbox_root_handle.as_ref(),
            self.active_plan_relative_path.as_ref(),
            root_handle,
        ) {
            if actual_handle == expected_handle.as_str() && path.trim() == expected_rel.as_str() {
                return true;
            }
        }
        false
    }

    /// Scan `messages` and return single-entry [`SpanRange`] spans for **only the newest
    /// successful** plan-file read so `ShakeCompaction` keeps the latest plan read intact without
    /// pinning older reads or letting a failed/error read displace the previous good plan text.
    ///
    /// Matches both `ToolCall` arguments (`uri`, `path`, `file_path`, `plan_path` with optional
    /// `root_handle`) and `ToolResult` `details_json` (`uri`, `path`, `file_path`,
    /// `resolved_path`), requires a `ToolOutcome::Completed { output }` with `!output.is_error`,
    /// and propagates protection across paired `(ToolCall, ToolResult)` entries sharing that
    /// read's [`LogicalCallId`].
    pub fn protected_spans_for_messages(&self, messages: &[CanonicalMessage]) -> Vec<SpanRange> {
        if self.protected_plan_paths.is_empty() {
            return Vec::new();
        }
        let mut candidate_call_ids: BTreeSet<LogicalCallId> = BTreeSet::new();
        let mut succeeded_call_ids: BTreeSet<LogicalCallId> = BTreeSet::new();

        for msg in messages {
            for block in &msg.content {
                match block {
                    ContentBlock::ToolCall(spec) => {
                        let root_handle = spec
                            .arguments_json
                            .get("root_handle")
                            .and_then(serde_json::Value::as_str);
                        let matched = READ_CALL_TARGET_KEYS.iter().any(|key| {
                            spec.arguments_json
                                .get(*key)
                                .and_then(serde_json::Value::as_str)
                                .is_some_and(|candidate| {
                                    self.matches_tool_read(&spec.tool_name, root_handle, candidate)
                                })
                        });
                        if matched {
                            candidate_call_ids.insert(spec.logical_call_id);
                        }
                    }
                    ContentBlock::ToolResult(result) => {
                        if let ToolOutcome::Completed { output } = &result.outcome {
                            if !output.is_error {
                                succeeded_call_ids.insert(result.logical_call_id);
                                let root_handle = output
                                    .details_json
                                    .get("root_handle")
                                    .and_then(serde_json::Value::as_str);
                                let matched = READ_RESULT_TARGET_KEYS.iter().any(|key| {
                                    output
                                        .details_json
                                        .get(*key)
                                        .and_then(serde_json::Value::as_str)
                                        .is_some_and(|candidate| {
                                            self.matches_tool_read(
                                                &result.tool_name,
                                                root_handle,
                                                candidate,
                                            )
                                        })
                                });
                                if matched {
                                    candidate_call_ids.insert(result.logical_call_id);
                                }
                            }
                        }
                    }
                    ContentBlock::Text { .. }
                    | ContentBlock::Reasoning { .. }
                    | ContentBlock::ImageRef { .. }
                    | ContentBlock::ArtifactRef { .. }
                    | ContentBlock::Redacted { .. } => {}
                }
            }
        }

        let matched_call_ids: BTreeSet<LogicalCallId> = candidate_call_ids
            .intersection(&succeeded_call_ids)
            .copied()
            .collect();
        if matched_call_ids.is_empty() {
            return Vec::new();
        }

        // Collect every entry belonging to each matched plan read (`LogicalCallId`) together
        // with its newest transcript position so we protect ONLY the newest plan read.
        let mut entries_by_call: BTreeMap<LogicalCallId, (usize, BTreeSet<u64>)> = BTreeMap::new();
        for (msg_idx, msg) in messages.iter().enumerate() {
            for block in &msg.content {
                match block {
                    ContentBlock::ToolCall(spec)
                        if matched_call_ids.contains(&spec.logical_call_id) =>
                    {
                        let entry = entries_by_call
                            .entry(spec.logical_call_id)
                            .or_insert_with(|| (msg_idx, BTreeSet::new()));
                        entry.0 = entry.0.max(msg_idx);
                        entry.1.insert(msg.entry_id);
                    }
                    ContentBlock::ToolResult(result)
                        if matched_call_ids.contains(&result.logical_call_id) =>
                    {
                        let entry = entries_by_call
                            .entry(result.logical_call_id)
                            .or_insert_with(|| (msg_idx, BTreeSet::new()));
                        entry.0 = entry.0.max(msg_idx);
                        entry.1.insert(msg.entry_id);
                    }
                    ContentBlock::ToolCall(_)
                    | ContentBlock::ToolResult(_)
                    | ContentBlock::Text { .. }
                    | ContentBlock::Reasoning { .. }
                    | ContentBlock::ImageRef { .. }
                    | ContentBlock::ArtifactRef { .. }
                    | ContentBlock::Redacted { .. } => {}
                }
            }
        }

        let Some((_call_id, (_newest_idx, newest_entries))) = entries_by_call
            .into_iter()
            .max_by_key(|(call_id, (idx, entries))| {
                let max_entry = entries.iter().next_back().copied().unwrap_or(0);
                (*idx, max_entry, call_id.as_u64())
            })
        else {
            return Vec::new();
        };

        newest_entries
            .into_iter()
            .map(|entry_id| SpanRange {
                start_entry: entry_id,
                end_entry: entry_id,
            })
            .collect()
    }

    /// Merge the newest protected plan read spans from `messages` into
    /// `constraints.protected_spans` (deduplicated).
    pub fn apply_to_constraints(
        &self,
        messages: &[CanonicalMessage],
        constraints: &mut ProjectionConstraints,
    ) {
        for span in self.protected_spans_for_messages(messages) {
            if !constraints.protected_spans.contains(&span) {
                constraints.protected_spans.push(span);
            }
        }
    }
}

fn normalize_plan_url_for_matching(raw: &str) -> String {
    if let Some((prefix, rest)) = raw.split_once("://") {
        if prefix.eq_ignore_ascii_case("local") {
            return format!("{LOCAL_PLAN_SCHEME}{rest}");
        }
    }
    if let Some((prefix, rest)) = raw.split_once(":/") {
        if prefix.eq_ignore_ascii_case("local") {
            let stripped = rest.trim_start_matches('/');
            return format!("{LOCAL_PLAN_SCHEME}{stripped}");
        }
    }
    normalize_path_separators(raw)
}

fn normalize_path_separators(raw: &str) -> String {
    raw.replace('\\', "/")
}
