//! Which messages belong together, and which ones a later message has superseded.

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::{
    CanonicalMessage, ContentBlock, LogicalCallId, ProjectionConstraints, ToolCallSpec,
    ToolOutcome, ToolResultBlock,
};

use crate::path_extract::{extract_paths_from_json, normalize_rel_path, strip_read_selector};

/// Merge explicit `constraints.atomic_exchange_groups` with auto-paired `(ToolCall, ToolResult)`
/// entries matching by `LogicalCallId`.
pub(crate) fn collect_atomic_groups(
    messages: &[CanonicalMessage],
    constraints: &ProjectionConstraints,
) -> Vec<Vec<u64>> {
    let valid_ids: BTreeSet<u64> = messages.iter().map(|msg| msg.entry_id).collect();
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
        while let Some(existing) = merged.get(i) {
            if existing.iter().any(|id| combined.contains(id)) {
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
pub(super) fn detect_superseded_dead_weight(messages: &[CanonicalMessage]) -> BTreeSet<u64> {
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
                        if let Some(path) = output
                            .details_json
                            .get("path")
                            .and_then(|value| value.as_str())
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

/// Information describing why a read tool result was superseded by a fresher operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SupersededReadMatch {
    pub(super) path: String,
    pub(super) superseded_by_entry_id: u64,
    pub(super) reason: String,
}

/// Information describing why a tool result was classified as contextually useless.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct UselessResultMatch {
    pub(super) tool_name: String,
    pub(super) reason: String,
}

fn is_read_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "read_file" | "read" | "fs_read" | "view_file" | "open_file"
    )
}

fn is_mutating_file_tool(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "edit_file"
            | "edit"
            | "write_file"
            | "write"
            | "patch_file"
            | "apply_patch"
            | "delete_file"
            | "fs_write"
            | "fs_remove"
            | "fs_rename"
    )
}

fn index_tool_calls(messages: &[CanonicalMessage]) -> BTreeMap<LogicalCallId, &ToolCallSpec> {
    let mut map = BTreeMap::new();
    for msg in messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall(spec) = block {
                map.insert(spec.logical_call_id, spec);
            }
        }
    }
    map
}

fn extract_read_selector_key(
    res: &ToolResultBlock,
    call: Option<&ToolCallSpec>,
) -> Option<(String, String, bool)> {
    let raw_from_call = call.and_then(|spec| {
        spec.arguments_json
            .get("path")
            .or_else(|| spec.arguments_json.get("file"))
            .or_else(|| spec.arguments_json.get("file_path"))
            .and_then(serde_json::Value::as_str)
    });
    let raw_from_details = match &res.outcome {
        ToolOutcome::Completed { output } => output
            .details_json
            .get("path")
            .or_else(|| output.details_json.get("file"))
            .or_else(|| output.details_json.get("file_path"))
            .and_then(serde_json::Value::as_str),
        _ => None,
    };

    let raw_path = raw_from_call.or(raw_from_details)?;
    let normalized = normalize_rel_path(raw_path)?;
    let base = strip_read_selector(&normalized);

    let has_line_args = call.is_some_and(|spec| {
        spec.arguments_json.get("start_line").is_some()
            || spec.arguments_json.get("end_line").is_some()
            || spec.arguments_json.get("offset").is_some()
            || spec.arguments_json.get("limit").is_some()
    });
    let is_truncated = match &res.outcome {
        ToolOutcome::Completed { output } => output
            .details_json
            .get("truncated")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
        _ => false,
    };
    let exact_key = if has_line_args {
        let start = call
            .and_then(|spec| spec.arguments_json.get("start_line"))
            .and_then(serde_json::Value::as_u64);
        let end = call
            .and_then(|spec| spec.arguments_json.get("end_line"))
            .and_then(serde_json::Value::as_u64);
        let offset = call
            .and_then(|spec| spec.arguments_json.get("offset"))
            .and_then(serde_json::Value::as_u64);
        let limit = call
            .and_then(|spec| spec.arguments_json.get("limit"))
            .and_then(serde_json::Value::as_u64);
        format!("{base}:{start:?}:{end:?}:{offset:?}:{limit:?}")
    } else {
        normalized
    };
    let is_complete_full_read = exact_key == base && !is_truncated;
    Some((base, exact_key, is_complete_full_read))
}

fn extract_modified_base_paths(res: &ToolResultBlock, call: Option<&ToolCallSpec>) -> Vec<String> {
    let mut paths = BTreeSet::new();
    if let Some(spec) = call {
        for candidate in extract_paths_from_json(&spec.arguments_json) {
            paths.insert(strip_read_selector(&candidate));
        }
    }
    if let ToolOutcome::Completed { output } = &res.outcome {
        for candidate in extract_paths_from_json(&output.details_json) {
            paths.insert(strip_read_selector(&candidate));
        }
    }
    paths.into_iter().collect()
}

/// Detect earlier read tool results superseded by a fresher read OR a fresher successful
/// edit/write/patch/delete targeting the same file path, keyed strictly by
/// `(entry_id, block_idx)` so multi-`ToolResult` messages never corrupt sibling results.
///
/// Walks newest -> oldest so failed writes or failed reads never invalidate an earlier valid read.
pub(super) fn detect_superseded_reads(
    messages: &[CanonicalMessage],
    protected_entries: &BTreeSet<u64>,
    protected_tools: &BTreeSet<String>,
) -> BTreeMap<(u64, usize), SupersededReadMatch> {
    let tool_calls = index_tool_calls(messages);
    let mut superseded: BTreeMap<(u64, usize), SupersededReadMatch> = BTreeMap::new();
    // Base path -> entry_id of the newest successful write/edit touching that path.
    let mut newer_edit_by_base: BTreeMap<String, u64> = BTreeMap::new();
    // Base path -> entry_id of the newest complete (non-range, non-truncated) read.
    let mut newer_full_read_by_base: BTreeMap<String, u64> = BTreeMap::new();
    // Exact selector key -> entry_id of the newest successful read with that exact selector.
    let mut newer_exact_read: BTreeMap<String, u64> = BTreeMap::new();

    for msg in messages.iter().rev() {
        for (block_idx, block) in msg.content.iter().enumerate().rev() {
            let ContentBlock::ToolResult(res) = block else {
                continue;
            };
            let ToolOutcome::Completed { output } = &res.outcome else {
                continue;
            };
            if output.is_error {
                continue;
            }
            let call = tool_calls.get(&res.logical_call_id).copied();
            let tool_name = call.map_or(res.tool_name.as_str(), |spec| spec.tool_name.as_str());

            if is_mutating_file_tool(tool_name) {
                for base_path in extract_modified_base_paths(res, call) {
                    newer_edit_by_base.entry(base_path).or_insert(msg.entry_id);
                }
                continue;
            }

            if !is_read_tool(tool_name) {
                continue;
            }
            let Some((base_path, exact_key, is_complete_full_read)) =
                extract_read_selector_key(res, call)
            else {
                continue;
            };

            let is_protected = protected_entries.contains(&msg.entry_id)
                || protected_tools.contains(tool_name)
                || protected_tools.contains(&res.tool_name);

            if !is_protected {
                let key = (msg.entry_id, block_idx);
                if let Some(&edit_eid) = newer_edit_by_base.get(&base_path) {
                    superseded.entry(key).or_insert(SupersededReadMatch {
                        path: base_path.clone(),
                        superseded_by_entry_id: edit_eid,
                        reason: format!(
                            "superseded by newer edit/write to `{base_path}` at entry {edit_eid}"
                        ),
                    });
                } else if let Some(&full_eid) = newer_full_read_by_base.get(&base_path) {
                    superseded.entry(key).or_insert(SupersededReadMatch {
                        path: base_path.clone(),
                        superseded_by_entry_id: full_eid,
                        reason: format!(
                            "superseded by newer full read of `{base_path}` at entry {full_eid}"
                        ),
                    });
                } else if let Some(&same_eid) = newer_exact_read.get(&exact_key) {
                    superseded.entry(key).or_insert(SupersededReadMatch {
                        path: base_path.clone(),
                        superseded_by_entry_id: same_eid,
                        reason: format!(
                            "superseded by newer read of `{base_path}` at entry {same_eid}"
                        ),
                    });
                }
            }

            newer_exact_read.entry(exact_key).or_insert(msg.entry_id);
            if is_complete_full_read {
                newer_full_read_by_base
                    .entry(base_path)
                    .or_insert(msg.entry_id);
            }
        }
    }

    superseded
}

/// Detect non-error tool results flagged as contextually useless (e.g. `details_json.useless == true`,
/// `uneventful == true`, or zero-match verbose search output), keyed strictly by
/// `(entry_id, block_idx)`.
pub(super) fn detect_useless_results(
    messages: &[CanonicalMessage],
    protected_entries: &BTreeSet<u64>,
    protected_tools: &BTreeSet<String>,
    already_superseded: &BTreeSet<(u64, usize)>,
) -> BTreeMap<(u64, usize), UselessResultMatch> {
    let tool_calls = index_tool_calls(messages);
    let mut useless = BTreeMap::new();
    for msg in messages {
        if protected_entries.contains(&msg.entry_id) {
            continue;
        }
        for (block_idx, block) in msg.content.iter().enumerate() {
            let key = (msg.entry_id, block_idx);
            if already_superseded.contains(&key) {
                continue;
            }
            let ContentBlock::ToolResult(res) = block else {
                continue;
            };
            let call_tool = tool_calls
                .get(&res.logical_call_id)
                .map(|spec| spec.tool_name.as_str());
            if protected_tools.contains(&res.tool_name)
                || call_tool.is_some_and(|name| protected_tools.contains(name))
            {
                continue;
            }
            let ToolOutcome::Completed { output } = &res.outcome else {
                continue;
            };
            if output.is_error {
                continue;
            }

            let explicitly_useless = output
                .details_json
                .get("useless")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
                || output
                    .details_json
                    .get("uneventful")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
            let zero_matches = output
                .details_json
                .get("match_count")
                .or_else(|| output.details_json.get("total_matches"))
                .and_then(serde_json::Value::as_u64)
                .is_some_and(|count| count == 0);
            let text_bytes: usize = output
                .content_blocks
                .iter()
                .filter_map(|cb| match cb {
                    ContentBlock::Text { text } => Some(text.len()),
                    _ => None,
                })
                .sum();
            let details_bytes =
                serde_json::to_string(&output.details_json).map_or(0, |json| json.len());
            let total_payload_bytes = text_bytes.saturating_add(details_bytes);

            if explicitly_useless {
                useless.entry(key).or_insert(UselessResultMatch {
                    tool_name: res.tool_name.clone(),
                    reason: "tool flagged result as contextually useless".to_owned(),
                });
            } else if zero_matches && total_payload_bytes > 48 {
                useless.entry(key).or_insert(UselessResultMatch {
                    tool_name: res.tool_name.clone(),
                    reason: "zero-match search result elided".to_owned(),
                });
            }
        }
    }
    useless
}
