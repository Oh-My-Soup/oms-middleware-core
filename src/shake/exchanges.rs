//! Which messages belong together, and which ones a later message has superseded.

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::{
    CanonicalMessage, ContentBlock, LogicalCallId, ProjectionConstraints, ToolOutcome,
};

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
