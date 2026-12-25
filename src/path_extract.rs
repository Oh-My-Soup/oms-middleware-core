//! Shared bounded path extraction helpers for tool invocations and tool outputs.
//!
//! Used internally by TTSR glob/AST scoping, Shake stale-read superseding,
//! post-edit LSP writethrough, and Board turf write-guard adapters.

use std::collections::BTreeSet;

/// Hard upper bound on paths extracted from any single JSON payload (`CS-37`).
pub(crate) const MAX_EXTRACTED_PATHS: usize = 64;

/// Hard upper bound on byte length of a single extracted path (`CS-37`).
const MAX_PATH_BYTES: usize = 4096;

/// Normalize path separators (`\` -> `/`) and strip redundant leading `./` prefixes.
pub(crate) fn normalize_rel_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_PATH_BYTES || trimmed.bytes().any(|byte| byte == 0)
    {
        return None;
    }
    let normalized = trimmed.replace('\\', "/");
    let stripped = normalized.strip_prefix("./").unwrap_or(normalized.as_str());
    if stripped.is_empty() {
        None
    } else {
        Some(stripped.to_owned())
    }
}

/// Strip trailing `:line-range` / `:raw` read selectors to obtain the base file path while
/// preserving URL schemes (`local://`, `https://`) and Windows drive prefixes (`C:/`).
pub(crate) fn strip_read_selector(raw: &str) -> String {
    let trimmed = raw.trim();
    let Some(first_colon) = trimmed.find(':') else {
        return trimmed.to_owned();
    };
    if first_colon == 0 {
        return trimmed.to_owned();
    }
    let after_colon = trimmed.get(first_colon..).unwrap_or("");
    let is_url_scheme = after_colon.starts_with("://");
    let is_windows_drive = first_colon == 1
        && trimmed
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_alphabetic());
    if is_url_scheme || is_windows_drive {
        let search_start = first_colon.saturating_add(if is_url_scheme { 3 } else { 1 });
        if let Some(tail) = trimmed.get(search_start..) {
            if let Some(rel_colon) = tail.find(':') {
                let end = search_start.saturating_add(rel_colon);
                return trimmed.get(..end).unwrap_or(trimmed).to_owned();
            }
        }
        return trimmed.to_owned();
    }
    trimmed.get(..first_colon).unwrap_or(trimmed).to_owned()
}

/// Extract normalized candidate file paths from tool arguments or result details JSON.
///
/// Inspects common path fields (`path`, `file`, `file_path`, `target_path`, `old_path`,
/// `new_path`, `source`, `destination`, `paths`, `files`, `touched_files`, `modified_paths`),
/// nested `edits[].path` arrays, and `apply_patch`-style `*** Update File:` headers.
pub(crate) fn extract_paths_from_json(value: &serde_json::Value) -> Vec<String> {
    let mut paths = BTreeSet::new();
    collect_paths_from_value(value, &mut paths, 0);
    paths.into_iter().collect()
}

fn push_candidate(raw: &str, out: &mut BTreeSet<String>) {
    if out.len() >= MAX_EXTRACTED_PATHS {
        return;
    }
    if let Some(norm) = normalize_rel_path(raw) {
        out.insert(norm);
    }
}

fn collect_patch_header_paths(patch_text: &str, out: &mut BTreeSet<String>) {
    const PREFIXES: &[&str] = &[
        "*** Update File:",
        "*** Add File:",
        "*** Delete File:",
        "*** Move to:",
    ];
    for line in patch_text.lines() {
        if out.len() >= MAX_EXTRACTED_PATHS {
            break;
        }
        let trimmed = line.trim();
        for prefix in PREFIXES {
            if let Some(rest) = trimmed.strip_prefix(prefix) {
                push_candidate(rest, out);
                break;
            }
        }
    }
}

fn collect_paths_from_value(value: &serde_json::Value, out: &mut BTreeSet<String>, depth: usize) {
    const MAX_DEPTH: usize = 4;
    const SINGLE_PATH_KEYS: &[&str] = &[
        "path",
        "file",
        "file_path",
        "filePath",
        "target_path",
        "targetPath",
        "old_path",
        "oldPath",
        "new_path",
        "newPath",
        "source",
        "source_path",
        "destination",
        "dest_path",
        "relative_path",
        "relativePath",
    ];
    const LIST_PATH_KEYS: &[&str] = &[
        "paths",
        "files",
        "touched_files",
        "modified_paths",
        "file_paths",
        "filePaths",
    ];
    const PATCH_TEXT_KEYS: &[&str] = &["patch", "input", "diff"];

    if depth > MAX_DEPTH || out.len() >= MAX_EXTRACTED_PATHS {
        return;
    }

    let serde_json::Value::Object(map) = value else {
        return;
    };

    for key in SINGLE_PATH_KEYS {
        if let Some(serde_json::Value::String(raw)) = map.get(*key) {
            push_candidate(raw, out);
        }
    }

    for key in LIST_PATH_KEYS {
        if let Some(serde_json::Value::Array(items)) = map.get(*key) {
            for item in items {
                if out.len() >= MAX_EXTRACTED_PATHS {
                    break;
                }
                if let serde_json::Value::String(raw) = item {
                    push_candidate(raw, out);
                }
            }
        }
    }

    for key in PATCH_TEXT_KEYS {
        if let Some(serde_json::Value::String(text)) = map.get(*key) {
            if text.contains("*** ") {
                collect_patch_header_paths(text, out);
            }
        }
    }

    for nested_key in ["edits", "operations", "changes"] {
        if let Some(serde_json::Value::Array(items)) = map.get(nested_key) {
            for item in items {
                if out.len() >= MAX_EXTRACTED_PATHS {
                    break;
                }
                collect_paths_from_value(item, out, depth.saturating_add(1));
            }
        }
    }
}
