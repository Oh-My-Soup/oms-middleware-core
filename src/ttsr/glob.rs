//! Bounded, linear-time/DP glob path matcher for TTSR scope and path filters (`CS-37`).
//!
//! Supports `*`, `**`, `?`, `[abc]`/`[!abc]`/`[a-z]` character classes, and single-level
//! `{a,b}` brace expansion. Normalizes Windows `\` separators to `/` and matches both the
//! full normalized path and its basename (matching `oh-my-soup`'s `ttsr-scope.ts`).

use crate::{error::MiddlewareError, path_extract::normalize_rel_path};

/// Maximum byte length of a single glob pattern (`CS-37`).
pub const MAX_GLOB_PATTERN_BYTES: usize = 512;

/// Maximum expanded brace alternatives permitted per glob pattern (`CS-37`).
pub const MAX_GLOB_ALTERNATIVES: usize = 16;

/// Maximum UTF-8 characters accepted in a candidate path during matching (`CS-37`).
const MAX_GLOB_MATCH_CHARS: usize = 2048;

#[derive(Debug, Clone)]
enum GlobToken {
    Literal(char),
    AnySingleNonSlash,
    StarNonSlash,
    DoubleStar,
    DoubleStarSlash,
    CharClass {
        negated: bool,
        ranges: Vec<(char, char)>,
    },
}

/// Compiled, bounded path glob matcher.
#[derive(Debug, Clone)]
pub struct TtsrGlobMatcher {
    raw_pattern: String,
    alternatives: Vec<Vec<GlobToken>>,
}

impl TtsrGlobMatcher {
    /// Compile and validate a glob pattern fail-closed.
    pub fn parse(pattern: &str) -> Result<Self, MiddlewareError> {
        let trimmed = pattern.trim();
        if trimmed.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "glob pattern must not be empty".to_owned(),
            ));
        }
        if trimmed.len() > MAX_GLOB_PATTERN_BYTES {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "glob pattern length {} exceeds max {MAX_GLOB_PATTERN_BYTES} bytes",
                trimmed.len()
            )));
        }
        if trimmed.bytes().any(|byte| byte == 0) {
            return Err(MiddlewareError::InvalidConstraint(
                "glob pattern must not contain NUL bytes".to_owned(),
            ));
        }

        let normalized = trimmed.replace('\\', "/");
        let expanded = expand_braces(&normalized)?;
        let mut alternatives = Vec::with_capacity(expanded.len());
        for alt in expanded {
            alternatives.push(tokenize_glob(&alt)?);
        }

        Ok(Self {
            raw_pattern: trimmed.to_owned(),
            alternatives,
        })
    }

    /// Borrow the original glob pattern string.
    pub fn pattern(&self) -> &str {
        &self.raw_pattern
    }

    /// Return `true` if `path` (normalized full path OR basename) matches this glob.
    pub fn matches_path(&self, path: &str) -> bool {
        let Some(normalized) = normalize_rel_path(path) else {
            return false;
        };
        if normalized.chars().count() > MAX_GLOB_MATCH_CHARS {
            return false;
        }
        if self.matches_normalized(&normalized) {
            return true;
        }
        if let Some(slash_idx) = normalized.rfind('/') {
            let basename = normalized.get(slash_idx.saturating_add(1)..).unwrap_or("");
            if !basename.is_empty() && basename != normalized {
                return self.matches_normalized(basename);
            }
        }
        false
    }

    /// Return `true` if any path in `paths` matches this glob.
    pub fn matches_any(&self, paths: &[String]) -> bool {
        paths.iter().any(|candidate| self.matches_path(candidate))
    }

    fn matches_normalized(&self, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        self.alternatives
            .iter()
            .any(|tokens| dp_match(tokens, &chars))
    }
}

fn expand_braces(pattern: &str) -> Result<Vec<String>, MiddlewareError> {
    // Reject nested `{a,{b,c}}`, unmatched `}`, and unterminated `{` fail-closed.
    let mut brace_depth: usize = 0;
    for ch in pattern.chars() {
        match ch {
            '{' => {
                if brace_depth > 0 {
                    return Err(MiddlewareError::InvalidConstraint(format!(
                        "nested `{{...}}` braces are not supported in glob pattern `{pattern}`"
                    )));
                }
                brace_depth = 1;
            }
            '}' => {
                if brace_depth == 0 {
                    return Err(MiddlewareError::InvalidConstraint(format!(
                        "unmatched `}}` in glob pattern `{pattern}`"
                    )));
                }
                brace_depth = 0;
            }
            _ => {}
        }
    }
    if brace_depth != 0 {
        return Err(MiddlewareError::InvalidConstraint(format!(
            "unterminated `{{` in glob pattern `{pattern}`"
        )));
    }

    let mut current = vec![pattern.to_owned()];
    while let Some(pos) = current.iter().position(|item| item.contains('{')) {
        let item = current.remove(pos);
        let Some(open) = item.find('{') else {
            current.push(item);
            break;
        };
        let after_open = open.saturating_add(1);
        let Some(rel_close) = item.get(after_open..).and_then(|rest| rest.find('}')) else {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "unterminated `{{` in glob pattern `{pattern}`"
            )));
        };
        let close = after_open.saturating_add(rel_close);
        let prefix = item.get(..open).unwrap_or("");
        let body = item.get(after_open..close).unwrap_or("");
        if body.contains('{') {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "nested `{{...}}` braces are not supported in glob pattern `{pattern}`"
            )));
        }
        let suffix = item.get(close.saturating_add(1)..).unwrap_or("");
        let options: Vec<&str> = body.split(',').collect();
        if current.len().saturating_add(options.len()) > MAX_GLOB_ALTERNATIVES {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "glob pattern `{pattern}` exceeds max {MAX_GLOB_ALTERNATIVES} brace alternatives"
            )));
        }
        for option in options {
            current.push(format!("{prefix}{option}{suffix}"));
        }
    }
    Ok(current)
}

fn tokenize_glob(pattern: &str) -> Result<Vec<GlobToken>, MiddlewareError> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut tokens = Vec::with_capacity(chars.len());
    let mut idx = 0usize;

    while let Some(&ch) = chars.get(idx) {
        match ch {
            '*' => {
                if chars.get(idx.saturating_add(1)) == Some(&'*') {
                    // Collapse consecutive `*` runs.
                    while chars.get(idx) == Some(&'*') {
                        idx = idx.saturating_add(1);
                    }
                    if chars.get(idx) == Some(&'/') {
                        idx = idx.saturating_add(1);
                        tokens.push(GlobToken::DoubleStarSlash);
                    } else {
                        tokens.push(GlobToken::DoubleStar);
                    }
                } else {
                    idx = idx.saturating_add(1);
                    tokens.push(GlobToken::StarNonSlash);
                }
            }
            '?' => {
                idx = idx.saturating_add(1);
                tokens.push(GlobToken::AnySingleNonSlash);
            }
            '[' => {
                let (token, next_idx) = parse_char_class(&chars, idx.saturating_add(1), pattern)?;
                tokens.push(token);
                idx = next_idx;
            }
            other => {
                idx = idx.saturating_add(1);
                tokens.push(GlobToken::Literal(other));
            }
        }
    }

    Ok(tokens)
}

fn parse_char_class(
    chars: &[char],
    start: usize,
    raw_pattern: &str,
) -> Result<(GlobToken, usize), MiddlewareError> {
    let mut idx = start;
    let mut negated = false;
    if matches!(chars.get(idx), Some('!' | '^')) {
        negated = true;
        idx = idx.saturating_add(1);
    }

    let mut ranges = Vec::new();
    while let Some(&ch) = chars.get(idx) {
        if ch == ']' && !ranges.is_empty() {
            return Ok((
                GlobToken::CharClass { negated, ranges },
                idx.saturating_add(1),
            ));
        }
        if chars.get(idx.saturating_add(1)) == Some(&'-') {
            if let Some(&end_ch) = chars.get(idx.saturating_add(2)) {
                if end_ch != ']' {
                    let (lo, hi) = if ch <= end_ch {
                        (ch, end_ch)
                    } else {
                        (end_ch, ch)
                    };
                    ranges.push((lo, hi));
                    idx = idx.saturating_add(3);
                    continue;
                }
            }
        }
        ranges.push((ch, ch));
        idx = idx.saturating_add(1);
    }

    Err(MiddlewareError::InvalidConstraint(format!(
        "unterminated `[` character class in glob pattern `{raw_pattern}`"
    )))
}

fn dp_match(tokens: &[GlobToken], chars: &[char]) -> bool {
    let text_len = chars.len();
    let mut prev = vec![false; text_len.saturating_add(1)];
    if let Some(first) = prev.first_mut() {
        *first = true;
    }

    for token in tokens {
        let mut curr = vec![false; text_len.saturating_add(1)];
        match token {
            GlobToken::Literal(expected) => {
                for pos in 0..text_len {
                    if prev.get(pos).copied().unwrap_or(false) && chars.get(pos) == Some(expected) {
                        if let Some(slot) = curr.get_mut(pos.saturating_add(1)) {
                            *slot = true;
                        }
                    }
                }
            }
            GlobToken::AnySingleNonSlash => {
                for pos in 0..text_len {
                    if prev.get(pos).copied().unwrap_or(false) && chars.get(pos) != Some(&'/') {
                        if let Some(slot) = curr.get_mut(pos.saturating_add(1)) {
                            *slot = true;
                        }
                    }
                }
            }
            GlobToken::CharClass { negated, ranges } => {
                for pos in 0..text_len {
                    if !prev.get(pos).copied().unwrap_or(false) {
                        continue;
                    }
                    let Some(&ch) = chars.get(pos) else {
                        continue;
                    };
                    if ch == '/' {
                        continue;
                    }
                    let in_set = ranges.iter().any(|&(lo, hi)| ch >= lo && ch <= hi);
                    if in_set != *negated {
                        if let Some(slot) = curr.get_mut(pos.saturating_add(1)) {
                            *slot = true;
                        }
                    }
                }
            }
            GlobToken::StarNonSlash => {
                for pos in 0..=text_len {
                    let from_zero = prev.get(pos).copied().unwrap_or(false);
                    let from_more = pos > 0
                        && curr.get(pos.saturating_sub(1)).copied().unwrap_or(false)
                        && chars.get(pos.saturating_sub(1)) != Some(&'/');
                    if from_zero || from_more {
                        if let Some(slot) = curr.get_mut(pos) {
                            *slot = true;
                        }
                    }
                }
            }
            GlobToken::DoubleStar => {
                let mut seen = false;
                for pos in 0..=text_len {
                    if prev.get(pos).copied().unwrap_or(false) {
                        seen = true;
                    }
                    if seen {
                        if let Some(slot) = curr.get_mut(pos) {
                            *slot = true;
                        }
                    }
                }
            }
            GlobToken::DoubleStarSlash => {
                // Matches zero directories (`prev[pos]`) OR any prefix ending in `/`.
                let mut seen_any = false;
                for pos in 0..=text_len {
                    if prev.get(pos).copied().unwrap_or(false) {
                        seen_any = true;
                        if let Some(slot) = curr.get_mut(pos) {
                            *slot = true;
                        }
                    }
                    if pos > 0 && seen_any && chars.get(pos.saturating_sub(1)) == Some(&'/') {
                        if let Some(slot) = curr.get_mut(pos) {
                            *slot = true;
                        }
                    }
                }
            }
        }
        prev = curr;
    }

    prev.last().copied().unwrap_or(false)
}
