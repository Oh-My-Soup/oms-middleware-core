//! Shared bounded path extraction helpers for tool invocations and tool outputs.
//!
//! Used internally by TTSR glob/AST scoping, Shake stale-read superseding,
//! post-edit LSP writethrough, and Board turf write-guard adapters.

use std::collections::BTreeSet;

/// Hard upper bound on paths extracted from any single JSON payload (`CS-37`).
pub(crate) const MAX_EXTRACTED_PATHS: usize = 64;

/// Hard upper bound on byte length of a single extracted path (`CS-37`).
const MAX_PATH_BYTES: usize = 4096;

/// Hard upper bound on total path candidate inspections per payload (`CS-37`).
const MAX_CANDIDATE_INSPECTIONS: usize = 1024;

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

struct ExtractState {
    inspected: usize,
    truncated: bool,
    has_invalid_path: bool,
}

fn push_candidate(raw: &str, out: &mut BTreeSet<String>, state: &mut ExtractState, strict: bool) {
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

fn collect_patch_header_paths(
    patch_text: &str,
    out: &mut BTreeSet<String>,
    state: &mut ExtractState,
) {
    const APPLY_PATCH_PREFIXES: &[&str] = &[
        "*** Update File:",
        "*** Add File:",
        "*** Delete File:",
        "*** Move to:",
    ];
    const RENAME_COPY_PREFIXES: &[&str] = &["rename from ", "rename to ", "copy from ", "copy to "];

    for line in patch_text.split(['\n', '\r']) {
        if state.truncated {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let mut matched_apply_patch = false;
        for prefix in APPLY_PATCH_PREFIXES {
            if let Some(rest) = trimmed.strip_prefix(prefix) {
                push_candidate(rest, out, state, true);
                matched_apply_patch = true;
                break;
            }
        }
        if matched_apply_patch {
            continue;
        }

        if let Some(rest) = line
            .strip_prefix("--- ")
            .or_else(|| line.strip_prefix("---\t"))
        {
            push_unified_diff_header(rest, "a", out, state);
            continue;
        }
        if let Some(rest) = line
            .strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("+++\t"))
        {
            push_unified_diff_header(rest, "b", out, state);
            continue;
        }
        if let Some(rest) = line.strip_prefix("diff --git ") {
            push_git_diff_header(rest, out, state);
            continue;
        }
        let mut matched_rename_copy = false;
        for prefix in RENAME_COPY_PREFIXES {
            if let Some(rest) = line.strip_prefix(prefix) {
                push_rename_copy_header(rest, out, state);
                matched_rename_copy = true;
                break;
            }
        }
        if matched_rename_copy {
            continue;
        }

        // Hashline `+` payload lines and unified-diff added lines never introduce headers or `MV`.
        if line.starts_with('+') {
            continue;
        }

        if trimmed == "MV" {
            state.has_invalid_path = true;
            continue;
        }
        if let Some(rest) = trimmed
            .strip_prefix("MV ")
            .or_else(|| trimmed.strip_prefix("MV\t"))
        {
            push_hashline_mv_destination(rest, out, state);
            continue;
        }

        if trimmed.starts_with('[') {
            push_hashline_header(trimmed, out, state);
        }
    }
}

fn push_hashline_header(trimmed: &str, out: &mut BTreeSet<String>, state: &mut ExtractState) {
    let Some(raw_inner) = trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
    else {
        if trimmed.contains('#') {
            state.has_invalid_path = true;
        }
        return;
    };

    let inner = raw_inner.trim();
    if inner.is_empty() {
        return;
    }

    if let Some(after_open) = inner.strip_prefix('"') {
        let Some((quoted_path, rest)) = after_open.split_once('"') else {
            if inner.contains('#') {
                state.has_invalid_path = true;
            }
            return;
        };
        let rest_trimmed = rest.trim();
        if let Some(raw_tag) = rest_trimmed.strip_prefix('#') {
            let tag = raw_tag.trim();
            if quoted_path.is_empty() || quoted_path.contains('\\') || !is_valid_hashline_tag(tag) {
                state.has_invalid_path = true;
            } else {
                push_candidate(quoted_path, out, state, true);
            }
        } else if inner.contains('#') {
            state.has_invalid_path = true;
        }
        return;
    }

    if let Some((raw_path, raw_tag)) = inner.rsplit_once('#') {
        let path_part = raw_path.trim();
        let tag = raw_tag.trim();
        if inner.contains('[') || inner.contains(']') {
            state.has_invalid_path = true;
            if !path_part.is_empty() && is_valid_hashline_tag(tag) {
                push_candidate(path_part, out, state, true);
            }
            return;
        }
        if is_valid_hashline_tag(tag) && !path_part.ends_with('"') {
            push_candidate(path_part, out, state, true);
        } else {
            state.has_invalid_path = true;
        }
    }
}

fn push_hashline_mv_destination(
    raw_after_mv: &str,
    out: &mut BTreeSet<String>,
    state: &mut ExtractState,
) {
    let trimmed = raw_after_mv.trim();
    if trimmed.is_empty() {
        state.has_invalid_path = true;
        return;
    }

    if let Some(after_open) = trimmed.strip_prefix('"') {
        let Some((inner, trailing)) = after_open.split_once('"') else {
            state.has_invalid_path = true;
            return;
        };
        if inner.is_empty() || inner.contains('\\') || !trailing.trim().is_empty() {
            state.has_invalid_path = true;
            return;
        }
        push_candidate(inner, out, state, true);
        return;
    }

    if trimmed.ends_with(':') || trimmed.contains('"') || trimmed.chars().any(char::is_whitespace) {
        state.has_invalid_path = true;
        return;
    }
    push_candidate(trimmed, out, state, true);
}

fn is_valid_hashline_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn push_rename_copy_header(
    raw_after_prefix: &str,
    out: &mut BTreeSet<String>,
    state: &mut ExtractState,
) {
    let trimmed = raw_after_prefix.trim();
    if trimmed.is_empty() {
        state.has_invalid_path = true;
        return;
    }

    if let Some(after_open) = trimmed.strip_prefix('"') {
        let Some(inner) = after_open.strip_suffix('"') else {
            state.has_invalid_path = true;
            return;
        };
        if inner.is_empty() || inner.contains('\\') || inner.contains('"') {
            state.has_invalid_path = true;
            return;
        }
        push_candidate(inner, out, state, true);
        return;
    }

    if trimmed.contains('"') {
        state.has_invalid_path = true;
        return;
    }
    push_candidate(trimmed, out, state, true);
}

fn push_unified_diff_header(
    raw_after_marker: &str,
    expected_side_prefix: &str,
    out: &mut BTreeSet<String>,
    state: &mut ExtractState,
) {
    let (before_tab, after_tab) = match raw_after_marker.split_once('\t') {
        Some((head, tail)) => (head, Some(tail)),
        None => (raw_after_marker, None),
    };
    if after_tab.is_some_and(|tail| tail.contains("..")) {
        state.has_invalid_path = true;
    }

    let trimmed = before_tab.trim();
    if trimmed.is_empty() {
        state.has_invalid_path = true;
        return;
    }

    if let Some(after_open) = trimmed.strip_prefix('"') {
        let Some((inner, trailing)) = after_open.split_once('"') else {
            state.has_invalid_path = true;
            return;
        };
        if inner.is_empty() || inner.contains('\\') {
            state.has_invalid_path = true;
            return;
        }
        let trailing_trimmed = trailing.trim();
        if !trailing_trimmed.is_empty()
            && (after_tab.is_some() || !is_strict_diff_timestamp(trailing_trimmed))
        {
            state.has_invalid_path = true;
            return;
        }
        if inner == "/dev/null" {
            return;
        }
        let candidate = strip_diff_side_prefix(inner, expected_side_prefix);
        push_candidate(candidate, out, state, true);
        return;
    }

    if trimmed.contains('"') {
        state.has_invalid_path = true;
        return;
    }

    // When a tab delimiter is present (`git diff` emits trailing `\t` for paths with spaces;
    // GNU/BSD `diff -u` separates path and timestamp with `\t`), `trimmed` is the exact path.
    if after_tab.is_some() {
        if trimmed == "/dev/null" {
            return;
        }
        let candidate = strip_diff_side_prefix(trimmed, expected_side_prefix);
        push_candidate(candidate, out, state, true);
        return;
    }

    let without_ts = strip_strict_space_separated_diff_timestamp(trimmed);
    if without_ts == "/dev/null" {
        return;
    }
    if without_ts.chars().any(char::is_whitespace) {
        // An unquoted, non-tab-terminated unified diff header containing spaces is ambiguous
        // across `patch` vs `git apply`; preserve the full path AND fail closed (`CS-34`).
        state.has_invalid_path = true;
    }
    let candidate = strip_diff_side_prefix(without_ts, expected_side_prefix);
    push_candidate(candidate, out, state, true);
}

fn push_git_diff_header(raw_rest: &str, out: &mut BTreeSet<String>, state: &mut ExtractState) {
    let trimmed = raw_rest.trim();
    if trimmed.is_empty() {
        state.has_invalid_path = true;
        return;
    }

    if trimmed.contains('"') {
        if let Some((left, right)) = parse_two_git_quoted_paths(trimmed) {
            push_candidate(strip_diff_side_prefix(left, "a"), out, state, true);
            push_candidate(strip_diff_side_prefix(right, "b"), out, state, true);
        } else {
            state.has_invalid_path = true;
        }
        return;
    }

    let mut split_iter = trimmed.match_indices(" b/");
    if let Some((split_pos, _)) = split_iter.next() {
        if split_iter.next().is_none() {
            let left = trimmed.get(..split_pos).unwrap_or("");
            let right = trimmed.get(split_pos.saturating_add(1)..).unwrap_or("");
            if left.starts_with("a/") {
                push_candidate(strip_diff_side_prefix(left, "a"), out, state, true);
                push_candidate(strip_diff_side_prefix(right, "b"), out, state, true);
                return;
            }
        }
    }

    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if let [left, right] = parts.as_slice() {
        push_candidate(strip_diff_side_prefix(left, "a"), out, state, true);
        push_candidate(strip_diff_side_prefix(right, "b"), out, state, true);
    } else {
        state.has_invalid_path = true;
    }
}

fn parse_two_git_quoted_paths(raw: &str) -> Option<(&str, &str)> {
    let (left, rest) = take_git_diff_token(raw)?;
    let rest = rest.trim_start();
    if rest.is_empty() {
        return None;
    }
    let (right, trailing) = take_git_diff_token(rest)?;
    if !trailing.trim().is_empty() {
        return None;
    }
    Some((left, right))
}

fn take_git_diff_token(raw: &str) -> Option<(&str, &str)> {
    if let Some(after_open) = raw.strip_prefix('"') {
        let close_pos = after_open.find('"')?;
        let inner = after_open.get(..close_pos)?;
        if inner.is_empty() || inner.contains('\\') {
            return None;
        }
        let rest = after_open.get(close_pos.saturating_add(1)..)?;
        return Some((inner, rest));
    }
    let split_pos = raw.find(char::is_whitespace).unwrap_or(raw.len());
    let token = raw.get(..split_pos)?;
    if token.is_empty() || token.contains('"') {
        return None;
    }
    let rest = raw.get(split_pos..).unwrap_or("");
    Some((token, rest))
}

fn strip_diff_side_prefix<'a>(raw: &'a str, side: &str) -> &'a str {
    if side.is_empty() {
        return raw;
    }
    if let Some(rest) = raw.strip_prefix(side) {
        if let Some(after_sep) = rest.strip_prefix('/').or_else(|| rest.strip_prefix('\\')) {
            return after_sep;
        }
    }
    raw
}

fn strip_strict_space_separated_diff_timestamp(raw: &str) -> &str {
    let bytes = raw.as_bytes();
    for (space_idx, _) in raw.match_indices(' ') {
        let tail_start = space_idx.saturating_add(1);
        if bytes.get(tail_start) == Some(&b' ') {
            continue;
        }
        let tail = raw.get(tail_start..).unwrap_or("");
        if is_strict_diff_timestamp(tail) {
            let head = raw.get(..space_idx).unwrap_or("").trim_end();
            if !head.is_empty() {
                return head;
            }
        }
    }
    raw
}

fn is_strict_diff_timestamp(raw: &str) -> bool {
    if raw.is_empty()
        || raw.len() > 64
        || raw.contains('/')
        || raw.contains('\\')
        || raw.contains("..")
    {
        return false;
    }
    is_strict_iso_diff_timestamp(raw) || is_strict_asctime_diff_timestamp(raw)
}

fn is_strict_iso_diff_timestamp(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    if bytes.len() < 19 || !raw.is_ascii() {
        return false;
    }
    // `YYYY-MM-DD[ Tt]HH:MM:SS`
    if !parse_ascii_digits_range(bytes, 0, 4, 0, 9999)
        || bytes.get(4) != Some(&b'-')
        || !parse_ascii_digits_range(bytes, 5, 2, 1, 12)
        || bytes.get(7) != Some(&b'-')
        || !parse_ascii_digits_range(bytes, 8, 2, 1, 31)
        || !matches!(bytes.get(10), Some(b' ' | b'T' | b't'))
        || !is_strict_hh_mm_ss(bytes, 11)
    {
        return false;
    }

    let mut cursor = 19usize;
    if bytes.get(cursor) == Some(&b'.') {
        cursor = cursor.saturating_add(1);
        let frac_start = cursor;
        while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
            cursor = cursor.saturating_add(1);
        }
        let frac_len = cursor.saturating_sub(frac_start);
        if frac_len == 0 || frac_len > 9 {
            return false;
        }
    }

    if cursor == bytes.len() {
        return true;
    }

    while bytes.get(cursor) == Some(&b' ') {
        cursor = cursor.saturating_add(1);
    }
    let Some(tz) = bytes.get(cursor..) else {
        return false;
    };
    if matches!(tz, b"Z" | b"z" | b"UTC" | b"GMT") {
        return true;
    }
    if matches!(tz.first(), Some(b'+' | b'-')) {
        if tz.len() == 5 {
            return parse_ascii_digits_range(tz, 1, 2, 0, 23)
                && parse_ascii_digits_range(tz, 3, 2, 0, 59);
        }
        if tz.len() == 6 && tz.get(3) == Some(&b':') {
            return parse_ascii_digits_range(tz, 1, 2, 0, 23)
                && parse_ascii_digits_range(tz, 4, 2, 0, 59);
        }
    }
    false
}

fn is_strict_asctime_diff_timestamp(raw: &str) -> bool {
    if !raw.is_ascii() {
        return false;
    }
    let parts: Vec<&str> = raw.split_ascii_whitespace().collect();
    let [dow, mon, day, time, year] = parts.as_slice() else {
        return false;
    };
    let valid_dow = matches!(*dow, "Mon" | "Tue" | "Wed" | "Thu" | "Fri" | "Sat" | "Sun");
    let valid_mon = matches!(
        *mon,
        "Jan"
            | "Feb"
            | "Mar"
            | "Apr"
            | "May"
            | "Jun"
            | "Jul"
            | "Aug"
            | "Sep"
            | "Oct"
            | "Nov"
            | "Dec"
    );
    let day_bytes = day.as_bytes();
    let valid_day = matches!(day_bytes.len(), 1 | 2)
        && parse_ascii_digits_range(day_bytes, 0, day_bytes.len(), 1, 31);
    let time_bytes = time.as_bytes();
    let valid_time = time_bytes.len() == 8 && is_strict_hh_mm_ss(time_bytes, 0);
    let year_bytes = year.as_bytes();
    let valid_year = year_bytes.len() == 4 && parse_ascii_digits_range(year_bytes, 0, 4, 0, 9999);
    valid_dow && valid_mon && valid_day && valid_time && valid_year
}

fn is_strict_hh_mm_ss(bytes: &[u8], start: usize) -> bool {
    let Some(colon1) = start.checked_add(2) else {
        return false;
    };
    let Some(min_start) = start.checked_add(3) else {
        return false;
    };
    let Some(colon2) = start.checked_add(5) else {
        return false;
    };
    let Some(sec_start) = start.checked_add(6) else {
        return false;
    };
    parse_ascii_digits_range(bytes, start, 2, 0, 23)
        && bytes.get(colon1) == Some(&b':')
        && parse_ascii_digits_range(bytes, min_start, 2, 0, 59)
        && bytes.get(colon2) == Some(&b':')
        && parse_ascii_digits_range(bytes, sec_start, 2, 0, 60)
}

fn parse_ascii_digits_range(bytes: &[u8], start: usize, len: usize, min: u32, max: u32) -> bool {
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let Some(slice) = bytes.get(start..end) else {
        return false;
    };
    let mut acc = 0u32;
    for &byte in slice {
        if !byte.is_ascii_digit() {
            return false;
        }
        acc = acc
            .saturating_mul(10)
            .saturating_add(u32::from(byte.saturating_sub(b'0')));
    }
    (min..=max).contains(&acc)
}

fn collect_paths_from_value(
    value: &serde_json::Value,
    out: &mut BTreeSet<String>,
    state: &mut ExtractState,
    depth: usize,
) {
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
                        collect_patch_header_paths(text, out, state);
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
                                collect_patch_header_paths(text, out, state);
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
