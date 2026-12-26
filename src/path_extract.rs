//! Shared bounded path extraction helpers for tool invocations and tool outputs.
//!
//! Used internally by TTSR glob/AST scoping, Shake stale-read superseding,
//! post-edit LSP writethrough, and Board turf write-guard adapters.

mod patch_headers;

use std::collections::BTreeSet;

use self::patch_headers::collect_patch_header_paths;

/// Hard upper bound on paths extracted from any single JSON payload (`CS-37`).
pub(crate) const MAX_EXTRACTED_PATHS: usize = 64;

/// Hard upper bound on byte length of a single extracted path (`CS-37`).
pub(super) const MAX_PATH_BYTES: usize = 4096;

/// Hard upper bound on total path candidate inspections per payload (`CS-37`).
const MAX_CANDIDATE_INSPECTIONS: usize = 1024;

/// Hard upper bound on JSON / embedded-patch recursion depth (`CS-37`).
pub(super) const MAX_DEPTH: usize = 4;

/// Result of bounded path extraction including truncation/unparsed-input signal (`CS-34`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExtractedPaths {
    pub(crate) paths: Vec<String>,
    /// `true` if distinct paths exceeded [`MAX_EXTRACTED_PATHS`], nesting exceeded `MAX_DEPTH`,
    /// or the inspection cap was exhausted.
    pub(crate) truncated: bool,
    /// `true` if a recognized path field contained a non-string or unnormalizable path value.
    pub(crate) has_invalid_path: bool,
}

/// Lexically normalize path separators (`\` -> `/`), redundant `./` and `/./` segments,
/// repeated `//` separators (preserving URL `scheme://` and Windows `C:/` prefixes), and
/// resolvable `..` parent segments (`x/../src/core.rs` -> `src/core.rs`).
pub(crate) fn normalize_rel_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_PATH_BYTES || trimmed.bytes().any(|byte| byte == 0)
    {
        return None;
    }

    let replaced = trimmed.replace('\\', "/");
    let (prefix, rest, is_absolute) = split_path_prefix(&replaced);

    let mut stack: Vec<&str> = Vec::new();
    for segment in rest.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                if let Some(&last) = stack.last() {
                    if last != ".." {
                        stack.pop();
                        continue;
                    }
                }
                if !is_absolute {
                    stack.push("..");
                }
            }
            other => stack.push(other),
        }
    }

    if prefix.is_empty() && stack.is_empty() {
        return None;
    }

    let mut out = String::with_capacity(replaced.len());
    out.push_str(prefix);
    for (idx, seg) in stack.iter().enumerate() {
        if idx > 0 {
            out.push('/');
        }
        out.push_str(seg);
    }

    if out.is_empty() { None } else { Some(out) }
}

/// Returns `true` when a normalized path still contains an unresolved `..` parent traversal
/// segment (e.g. `../outside/core.rs` or `local://../escape.md`).
pub(crate) fn has_unresolved_parent_traversal(normalized_path: &str) -> bool {
    let (_, rest, _) = split_path_prefix(normalized_path);
    rest.split('/').any(|seg| seg == "..")
}

/// Split an already-`/`-normalized path into `(prefix, remainder, is_absolute)` while
/// preserving URL schemes (`local://`, `https://`), Windows drive prefixes (`C:/`, `C:`),
/// and POSIX root (`/`).
fn split_path_prefix(path: &str) -> (&str, &str, bool) {
    if let Some(scheme_pos) = path.find("://") {
        let scheme = path.get(..scheme_pos).unwrap_or("");
        let valid_scheme = !scheme.is_empty()
            && scheme
                .bytes()
                .next()
                .is_some_and(|byte| byte.is_ascii_alphabetic())
            && scheme
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'));
        if valid_scheme {
            let prefix_end = scheme_pos.saturating_add(3);
            return (
                path.get(..prefix_end).unwrap_or(""),
                path.get(prefix_end..).unwrap_or(""),
                false,
            );
        }
    }

    let bytes = path.as_bytes();
    if bytes.first().is_some_and(u8::is_ascii_alphabetic) && bytes.get(1) == Some(&b':') {
        if bytes.get(2) == Some(&b'/') {
            return (
                path.get(..3).unwrap_or(""),
                path.get(3..).unwrap_or(""),
                true,
            );
        }
        return (
            path.get(..2).unwrap_or(""),
            path.get(2..).unwrap_or(""),
            false,
        );
    }

    if let Some(rest) = path.strip_prefix('/') {
        return ("/", rest, true);
    }

    ("", path, false)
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

/// Extract normalized candidate file paths from tool arguments or result details JSON,
/// reporting whether extraction hit bounds or encountered unnormalizable path entries.
pub(crate) fn extract_paths_from_json_checked(value: &serde_json::Value) -> ExtractedPaths {
    let mut paths = BTreeSet::new();
    let mut state = ExtractState {
        inspected: 0,
        truncated: false,
        has_invalid_path: false,
    };
    collect_paths_from_value(value, &mut paths, &mut state, 0);
    ExtractedPaths {
        paths: paths.into_iter().collect(),
        truncated: state.truncated,
        has_invalid_path: state.has_invalid_path,
    }
}

/// Extract normalized candidate file paths from tool arguments or result details JSON.
///
/// Inspects common path fields (`path`, `file`, `file_path`, `target_path`, `old_path`,
/// `new_path`, `source`, `destination`, `paths`, `files`, `touched_files`, `modified_paths`),
/// nested `edits[].path` arrays, `apply_patch`-style `*** Update File:` headers, and
/// Hashline `[PATH#TAG]` headers.
pub(crate) fn extract_paths_from_json(value: &serde_json::Value) -> Vec<String> {
    extract_paths_from_json_checked(value).paths
}

pub(super) struct ExtractState {
    pub(super) inspected: usize,
    pub(super) truncated: bool,
    pub(super) has_invalid_path: bool,
}

pub(super) fn push_candidate(
    raw: &str,
    out: &mut BTreeSet<String>,
    state: &mut ExtractState,
    strict: bool,
) {
    if state.inspected >= MAX_CANDIDATE_INSPECTIONS {
        state.truncated = true;
        return;
    }
    state.inspected = state.inspected.saturating_add(1);

    let Some(norm) = normalize_rel_path(raw) else {
        if strict {
            state.has_invalid_path = true;
        }
        return;
    };
    if out.contains(&norm) {
        return;
    }
    if out.len() >= MAX_EXTRACTED_PATHS {
        state.truncated = true;
        return;
    }
    out.insert(norm);
}

pub(super) fn collect_paths_from_value(
    value: &serde_json::Value,
    out: &mut BTreeSet<String>,
    state: &mut ExtractState,
    depth: usize,
) {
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

    if state.truncated {
        return;
    }

    let serde_json::Value::Object(map) = value else {
        return;
    };

    if depth > MAX_DEPTH {
        if !map.is_empty() {
            state.truncated = true;
        }
        return;
    }

    for key in SINGLE_PATH_KEYS {
        if let Some(val) = map.get(*key) {
            match val {
                serde_json::Value::String(raw) => push_candidate(raw, out, state, true),
                serde_json::Value::Null => {}
                _ => state.has_invalid_path = true,
            }
            if state.truncated {
                return;
            }
        }
    }

    for key in LIST_PATH_KEYS {
        if let Some(val) = map.get(*key) {
            match val {
                serde_json::Value::Array(items) => {
                    for item in items {
                        if state.truncated {
                            return;
                        }
                        match item {
                            serde_json::Value::String(raw) => push_candidate(raw, out, state, true),
                            _ => state.has_invalid_path = true,
                        }
                    }
                }
                serde_json::Value::Null => {}
                _ => state.has_invalid_path = true,
            }
            if state.truncated {
                return;
            }
        }
    }

    for key in PATCH_TEXT_KEYS {
        if let Some(val) = map.get(*key) {
            match val {
                serde_json::Value::String(text) => {
                    if !text.trim().is_empty() {
                        collect_patch_header_paths(text, out, state, depth);
                    }
                }
                serde_json::Value::Null => {}
                serde_json::Value::Object(nested_map) => {
                    let before_inspected = state.inspected;
                    collect_paths_from_value(val, out, state, depth.saturating_add(1));
                    if !nested_map.is_empty() && state.inspected == before_inspected {
                        state.has_invalid_path = true;
                    }
                }
                serde_json::Value::Array(items) => {
                    for item in items {
                        if state.truncated {
                            return;
                        }
                        match item {
                            serde_json::Value::String(text) => {
                                let before_inspected = state.inspected;
                                collect_patch_header_paths(text, out, state, depth);
                                if !text.trim().is_empty() && state.inspected == before_inspected {
                                    state.has_invalid_path = true;
                                }
                            }
                            serde_json::Value::Object(nested_map) => {
                                let before_inspected = state.inspected;
                                collect_paths_from_value(item, out, state, depth.saturating_add(1));
                                if !nested_map.is_empty() && state.inspected == before_inspected {
                                    state.has_invalid_path = true;
                                }
                            }
                            _ => state.has_invalid_path = true,
                        }
                    }
                }
                _ => state.has_invalid_path = true,
            }
            if state.truncated {
                return;
            }
        }
    }

    for nested_key in ["edits", "operations", "changes"] {
        if let Some(val) = map.get(nested_key) {
            match val {
                serde_json::Value::Array(items) => {
                    for item in items {
                        if state.truncated {
                            return;
                        }
                        match item {
                            serde_json::Value::Object(_) => {
                                collect_paths_from_value(item, out, state, depth.saturating_add(1));
                            }
                            _ => state.has_invalid_path = true,
                        }
                    }
                }
                serde_json::Value::Null => {}
                serde_json::Value::Object(_) => {
                    collect_paths_from_value(val, out, state, depth.saturating_add(1));
                    state.has_invalid_path = true;
                }
                _ => state.has_invalid_path = true,
            }
            if state.truncated {
                return;
            }
        }
    }
}
