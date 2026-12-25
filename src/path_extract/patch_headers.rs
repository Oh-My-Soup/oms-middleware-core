//! Multi-mode patch and diff header target-path extraction for [`super`].
//!
//! Extracts target file paths across all edit script formats supported by OMS edit tools:
//! - Codex `apply_patch` (`*** Update/Add/Delete File:`, `*** Move to:`),
//! - Unified diff (`--- `, `+++ `, `diff --git `, `rename/copy from/to`),
//! - Hashline (`[PATH#TAG]`, `MV <dest>`),
//! - Sloppy (`@@:open <path>` / `@@:open "<path>"`),
//! - Replace scripts (`FILE: <path>` and `# <path>` headers before `<<<<<<< SEARCH` / `<<<<<<<`),
//! - Magic / Replace JSON-in-`patch` payloads (`{"path": ...}` and JSON arrays), including
//!   outer shell heredoc envelopes (`<<EOF` / `<<'EOF'` / `<<"EOF"` ... `EOF`).

use std::collections::BTreeSet;

use super::{ExtractState, MAX_DEPTH, MAX_PATH_BYTES, collect_paths_from_value, push_candidate};

/// Maximum byte length parsed as an embedded JSON-in-`patch` payload (`CS-37`).
const MAX_EMBEDDED_JSON_PATCH_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplaceBlockState {
    Outside,
    InSearch,
    InReplace,
}

pub(super) fn collect_patch_header_paths(
    patch_text: &str,
    out: &mut BTreeSet<String>,
    state: &mut ExtractState,
    depth: usize,
) {
    const APPLY_PATCH_PREFIXES: &[&str] = &[
        "*** Update File:",
        "*** Add File:",
        "*** Delete File:",
        "*** Move to:",
    ];
    const RENAME_COPY_PREFIXES: &[&str] = &["rename from ", "rename to ", "copy from ", "copy to "];

    if state.truncated {
        return;
    }

    let effective = unwrap_heredoc_slice(patch_text);
    let effective_trimmed = effective.trim().trim_start_matches('\u{FEFF}').trim();
    if effective_trimmed.is_empty() {
        return;
    }

    if try_collect_embedded_json_patch(effective_trimmed, out, state, depth) {
        return;
    }

    let has_search_replace_open = effective
        .split(['\n', '\r'])
        .any(|line| !line.starts_with('+') && matches!(line.trim(), "<<<<<<< SEARCH" | "<<<<<<<"));
    if has_search_replace_open {
        collect_replace_block_header_paths(effective, out, state);
        if state.truncated {
            return;
        }
    }

    for line in effective.split(['\n', '\r']) {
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

        if let Some(after_open) = line.strip_prefix("@@:open") {
            if after_open.is_empty() || after_open.starts_with(' ') || after_open.starts_with('\t')
            {
                push_sloppy_open_header(after_open, out, state);
                continue;
            }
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

/// Strip leading UTF-8 BOM(s) and, if present, an outer shell heredoc wrapper
/// (`<<EOF`, `<<'EOF'`, or `<<"EOF"` ... `EOF`) using Unicode `str::trim()` blank-line
/// detection, then strip any leading UTF-8 BOM from the unwrapped inner slice.
fn unwrap_heredoc_slice(raw: &str) -> &str {
    let without_bom = raw.trim_start_matches('\u{FEFF}');
    let bytes = without_bom.as_bytes();
    let mut cursor = 0usize;
    let mut first_line_info: Option<(&str, usize)> = None;

    while cursor < bytes.len() {
        let line_start = cursor;
        while let Some(&byte) = bytes.get(cursor) {
            if byte == b'\n' || byte == b'\r' {
                break;
            }
            cursor = cursor.saturating_add(1);
        }
        let line_end = cursor;
        let next_start = if bytes.get(cursor) == Some(&b'\r')
            && bytes.get(cursor.saturating_add(1)) == Some(&b'\n')
        {
            cursor.saturating_add(2)
        } else if cursor < bytes.len() {
            cursor.saturating_add(1)
        } else {
            cursor
        };
        let line = without_bom.get(line_start..line_end).unwrap_or("");
        let clean = line.trim().trim_start_matches('\u{FEFF}');
        if !clean.is_empty() {
            first_line_info = Some((clean, next_start));
            break;
        }
        cursor = next_start;
    }

    let Some((first_line, inner_start)) = first_line_info else {
        return without_bom;
    };
    if !matches!(first_line, "<<EOF" | "<<'EOF'" | "<<\"EOF\"") {
        return without_bom;
    }

    let mut end_cursor = bytes.len();
    let mut last_line_info: Option<(&str, usize)> = None;

    while end_cursor > inner_start {
        let line_end = end_cursor;
        let mut scan = end_cursor;
        while scan > inner_start {
            let prev = scan.saturating_sub(1);
            if matches!(bytes.get(prev), Some(b'\n' | b'\r')) {
                break;
            }
            scan = prev;
        }
        let line_start = scan;
        let prev_end = if line_start > inner_start
            && bytes.get(line_start.saturating_sub(1)) == Some(&b'\n')
            && line_start.saturating_sub(1) > inner_start
            && bytes.get(line_start.saturating_sub(2)) == Some(&b'\r')
        {
            line_start.saturating_sub(2)
        } else if line_start > inner_start {
            line_start.saturating_sub(1)
        } else {
            line_start
        };
        let line = without_bom.get(line_start..line_end).unwrap_or("");
        let clean = line.trim().trim_start_matches('\u{FEFF}');
        if !clean.is_empty() {
            last_line_info = Some((clean, prev_end));
            break;
        }
        end_cursor = prev_end;
    }

    let Some((last_line, inner_end)) = last_line_info else {
        return without_bom;
    };
    if last_line != "EOF" {
        return without_bom;
    }
    without_bom
        .get(inner_start..inner_end)
        .unwrap_or(without_bom)
        .trim_start_matches('\u{FEFF}')
}

/// Parse Magic / Replace JSON-in-`patch` payloads (`{...}` or JSON arrays `[{...}, ...]`).
///
/// Returns `true` when the payload was handled as JSON (or exceeded bounds and failed closed),
/// signaling the caller not to re-scan the JSON text as line-oriented patch syntax.
fn try_collect_embedded_json_patch(
    effective_trimmed: &str,
    out: &mut BTreeSet<String>,
    state: &mut ExtractState,
    depth: usize,
) -> bool {
    if effective_trimmed.starts_with('{') {
        if depth >= MAX_DEPTH || effective_trimmed.len() > MAX_EMBEDDED_JSON_PATCH_BYTES {
            state.truncated = true;
            return true;
        }
        if let Ok(parsed @ serde_json::Value::Object(_)) =
            serde_json::from_str::<serde_json::Value>(effective_trimmed)
        {
            collect_paths_from_value(&parsed, out, state, depth.saturating_add(1));
            return true;
        }
        // Malformed JSON-like patch payload fails closed and still falls through to line
        // scanning in case line-oriented headers were smuggled after `{`.
        state.has_invalid_path = true;
        return false;
    }

    if effective_trimmed.starts_with('[') && effective_trimmed.ends_with(']') {
        if effective_trimmed.len() > MAX_EMBEDDED_JSON_PATCH_BYTES {
            return false;
        }
        if let Ok(serde_json::Value::Array(items)) =
            serde_json::from_str::<serde_json::Value>(effective_trimmed)
        {
            if depth >= MAX_DEPTH {
                state.truncated = true;
                return true;
            }
            for item in &items {
                if state.truncated {
                    return true;
                }
                match item {
                    serde_json::Value::Object(_) => {
                        collect_paths_from_value(item, out, state, depth.saturating_add(1));
                    }
                    serde_json::Value::String(nested_text) => {
                        let before_inspected = state.inspected;
                        collect_patch_header_paths(
                            nested_text,
                            out,
                            state,
                            depth.saturating_add(1),
                        );
                        if !nested_text.trim().is_empty() && state.inspected == before_inspected {
                            state.has_invalid_path = true;
                        }
                    }
                    _ => state.has_invalid_path = true,
                }
            }
            return true;
        }
    }

    false
}

/// Extract `FILE: <path>` and `# <path>` file headers outside `<<<<<<< SEARCH` / `=======` /
/// `>>>>>>> REPLACE` blocks (matching `Replace` script grammar).
fn collect_replace_block_header_paths(
    effective: &str,
    out: &mut BTreeSet<String>,
    state: &mut ExtractState,
) {
    let mut block_state = ReplaceBlockState::Outside;
    for line in effective.split(['\n', '\r']) {
        if state.truncated {
            break;
        }
        if line.starts_with('+') {
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match block_state {
            ReplaceBlockState::Outside => {
                if trimmed == "<<<<<<< SEARCH" || trimmed == "<<<<<<<" {
                    block_state = ReplaceBlockState::InSearch;
                } else if let Some(raw_path) = trimmed
                    .strip_prefix("FILE:")
                    .or_else(|| trimmed.strip_prefix("# "))
                    .or_else(|| trimmed.strip_prefix("#\t"))
                {
                    let candidate = raw_path.trim();
                    if candidate.is_empty()
                        || candidate.bytes().any(|byte| byte < 0x20 || byte == 0x7f)
                    {
                        state.has_invalid_path = true;
                    } else {
                        push_candidate(candidate, out, state, true);
                    }
                }
            }
            ReplaceBlockState::InSearch => {
                if trimmed == "=======" {
                    block_state = ReplaceBlockState::InReplace;
                }
            }
            ReplaceBlockState::InReplace => {
                if trimmed == ">>>>>>> REPLACE" || trimmed == ">>>>>>>" {
                    block_state = ReplaceBlockState::Outside;
                }
            }
        }
    }
}

/// Extract target paths from Sloppy `@@:open <path>` and JSON-quoted `@@:open "<path>"` headers.
fn push_sloppy_open_header(
    raw_after_open: &str,
    out: &mut BTreeSet<String>,
    state: &mut ExtractState,
) {
    let trimmed = raw_after_open.trim();
    if trimmed.is_empty() {
        state.has_invalid_path = true;
        return;
    }

    if trimmed.starts_with('"') {
        if trimmed.len() > MAX_PATH_BYTES.saturating_mul(2) {
            state.has_invalid_path = true;
            return;
        }
        match serde_json::from_str::<String>(trimmed) {
            Ok(parsed) => {
                if parsed.trim().is_empty()
                    || parsed.bytes().any(|byte| byte < 0x20 || byte == 0x7f)
                {
                    state.has_invalid_path = true;
                    return;
                }
                push_candidate(&parsed, out, state, true);
            }
            Err(_) => {
                state.has_invalid_path = true;
            }
        }
        return;
    }

    if trimmed.bytes().any(|byte| byte < 0x20 || byte == 0x7f) {
        state.has_invalid_path = true;
        return;
    }
    push_candidate(trimmed, out, state, true);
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
