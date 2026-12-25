//! Structural, regex, AST-pattern, and pluggable judge matchers for [`crate::TtsrRuleEngine`].

use std::collections::BTreeMap;

use async_trait::async_trait;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};

use crate::{
    error::MiddlewareError, path_extract::normalize_rel_path, ttsr::diagnostics::TtsrStreamSource,
};

/// Default judge violation confidence threshold in basis points (`7_000` = 70.0%).
pub const DEFAULT_JUDGE_THRESHOLD_BPS: u16 = 7_000;

/// Maximum UTF-8 bytes forwarded to a pluggable [`TtsrRuleJudge`] (`CS-37`).
pub const MAX_JUDGE_CONTENT_BYTES: usize = 16 * 1024;

/// Maximum tokens scanned by the structural/AST matcher per evaluation (`CS-37`).
const MAX_STRUCTURAL_TOKENS: usize = 4_096;

/// Maximum matching transitions executed per structural/AST evaluation (`CS-37`).
const MAX_STRUCTURAL_STEPS: usize = 65_536;

/// Maximum surrounding characters included in a matched rule excerpt (`CS-37`).
const EXCERPT_CONTEXT_CHARS: usize = 48;

/// Maximum matched span characters preserved in an excerpt (`CS-37`).
const EXCERPT_MATCH_MAX_CHARS: usize = 120;

const fn default_judge_threshold_bps() -> u16 {
    DEFAULT_JUDGE_THRESHOLD_BPS
}

/// Declarative pattern specification supported by [`crate::TtsrRuleSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TtsrPatternKind {
    /// Bounded regular expression matched against stream text or serialized tool payloads.
    Regex { pattern: String },
    /// Whitespace-insensitive structural token pattern with metavariables (`$VAR`, `$$$ARGS`, `$_`).
    Structural {
        pattern: String,
        #[serde(default)]
        languages: Vec<String>,
    },
    /// Comment-aware, balanced-delimiter AST pattern with metavariables (`$VAR`, `$$$ARGS`, `$_`)
    /// scoped to matching file languages/extensions.
    AstPattern {
        pattern: String,
        #[serde(default)]
        languages: Vec<String>,
    },
    /// Completed-output semantic rule evaluated via a pluggable [`TtsrRuleJudge`], optionally
    /// prefiltered by a cheap regex pattern.
    Judge {
        question: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefilter_regex: Option<String>,
        /// Minimum violation confidence in basis points (`0..=10_000`, default `7_000`).
        #[serde(default = "default_judge_threshold_bps")]
        threshold_bps: u16,
    },
}

impl TtsrPatternKind {
    /// Stable display label for `oms ttsr` diagnostics.
    pub const fn kind_label(&self) -> &'static str {
        match self {
            Self::Regex { .. } => "regex",
            Self::Structural { .. } => "structural",
            Self::AstPattern { .. } => "ast_pattern",
            Self::Judge { .. } => "judge",
        }
    }
}

/// Request handed to a pluggable [`TtsrRuleJudge`] on completed outputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrJudgeRequest {
    pub rule_id: String,
    pub question: String,
    pub content_excerpt: String,
    pub source: TtsrStreamSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_id: Option<String>,
    #[serde(default)]
    pub file_paths: Vec<String>,
}

/// Verdict returned by a pluggable [`TtsrRuleJudge`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrJudgeVerdict {
    /// Whether the rule was judged violated.
    pub violated: bool,
    /// Calibrated confidence score in basis points (`0..=10_000`).
    pub confidence_bps: u16,
    /// Optional concise explanation for diagnostics and warnings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rationale: Option<String>,
}

/// Pluggable async semantic rule judge invoked for [`TtsrPatternKind::Judge`] rules.
#[async_trait]
pub trait TtsrRuleJudge: Send + Sync {
    async fn judge_rule(
        &self,
        request: &TtsrJudgeRequest,
    ) -> Result<TtsrJudgeVerdict, MiddlewareError>;
}

#[derive(Debug)]
pub(super) enum CompiledPattern {
    Regex(Regex),
    Structural(CompiledStructuralPattern),
    Judge(CompiledJudgePattern),
}

#[derive(Debug)]
pub(super) struct CompiledJudgePattern {
    pub(super) question: String,
    pub(super) prefilter: Option<Regex>,
    pub(super) threshold_bps: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PatternElem {
    Token(TokenKind),
    SingleMeta(Option<String>),
    VariadicMeta(Option<String>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokenKind {
    Ident(String),
    Number(String),
    StringLit(String),
    Punct(char),
    Open(char),
    Close(char),
}

#[derive(Debug, Clone)]
struct SourceToken {
    kind: TokenKind,
    byte_start: usize,
    byte_end: usize,
}

#[derive(Debug)]
pub(super) struct CompiledStructuralPattern {
    elems: Vec<PatternElem>,
    languages: Vec<String>,
    skip_comments: bool,
}

impl CompiledPattern {
    pub(super) fn compile(
        rule_id: &str,
        kind: &TtsrPatternKind,
        regex_size_limit_bytes: usize,
    ) -> Result<Self, MiddlewareError> {
        match kind {
            TtsrPatternKind::Regex { pattern } => {
                let compiled = compile_bounded_regex(rule_id, pattern, regex_size_limit_bytes)?;
                Ok(Self::Regex(compiled))
            }
            TtsrPatternKind::Structural { pattern, languages } => {
                let compiled = compile_structural_pattern(rule_id, pattern, languages, false)?;
                Ok(Self::Structural(compiled))
            }
            TtsrPatternKind::AstPattern { pattern, languages } => {
                let compiled = compile_structural_pattern(rule_id, pattern, languages, true)?;
                Ok(Self::Structural(compiled))
            }
            TtsrPatternKind::Judge {
                question,
                prefilter_regex,
                threshold_bps,
            } => {
                let trimmed = question.trim();
                if trimmed.is_empty() {
                    return Err(MiddlewareError::InvalidRule {
                        rule_id: rule_id.to_owned(),
                        reason: "judge question must not be empty".to_owned(),
                    });
                }
                if *threshold_bps > 10_000 {
                    return Err(MiddlewareError::InvalidRule {
                        rule_id: rule_id.to_owned(),
                        reason: format!("judge threshold_bps {threshold_bps} exceeds max 10000"),
                    });
                }
                let prefilter = match prefilter_regex {
                    Some(raw) if !raw.trim().is_empty() => {
                        Some(compile_bounded_regex(rule_id, raw, regex_size_limit_bytes)?)
                    }
                    _ => None,
                };
                Ok(Self::Judge(CompiledJudgePattern {
                    question: trimmed.to_owned(),
                    prefilter,
                    threshold_bps: *threshold_bps,
                }))
            }
        }
    }

    pub(super) const fn is_judge(&self) -> bool {
        matches!(self, Self::Judge(_))
    }

    /// Evaluate synchronous patterns (`Regex`, `Structural`, `AstPattern`), returning a
    /// bounded matched excerpt on hit.
    pub(super) fn match_sync(&self, text: &str, file_paths: &[String]) -> Option<String> {
        match self {
            Self::Regex(regex) => regex
                .find(text)
                .map(|found| build_excerpt(text, found.start(), found.end())),
            Self::Structural(structural) => structural.match_text(text, file_paths),
            Self::Judge(_) => None,
        }
    }
}

fn compile_bounded_regex(
    rule_id: &str,
    pattern: &str,
    regex_size_limit_bytes: usize,
) -> Result<Regex, MiddlewareError> {
    RegexBuilder::new(pattern)
        .size_limit(regex_size_limit_bytes)
        .dfa_size_limit(regex_size_limit_bytes)
        .build()
        .map_err(|error| MiddlewareError::InvalidRule {
            rule_id: rule_id.to_owned(),
            reason: format!("regex compilation failed: {error}"),
        })
}

fn compile_structural_pattern(
    rule_id: &str,
    pattern: &str,
    languages: &[String],
    skip_comments: bool,
) -> Result<CompiledStructuralPattern, MiddlewareError> {
    let trimmed = pattern.trim();
    if trimmed.is_empty() {
        return Err(MiddlewareError::InvalidRule {
            rule_id: rule_id.to_owned(),
            reason: "structural/AST pattern must not be empty".to_owned(),
        });
    }
    let normalized_langs: Vec<String> = languages
        .iter()
        .map(|lang| canonical_language_alias(lang))
        .filter(|lang| !lang.is_empty())
        .collect();
    let rust_mode =
        normalized_langs.len() == 1 && normalized_langs.first().map(String::as_str) == Some("rust");
    let elems = tokenize_pattern(trimmed, rust_mode);
    if elems.is_empty() {
        return Err(MiddlewareError::InvalidRule {
            rule_id: rule_id.to_owned(),
            reason: "structural/AST pattern produced no matchable tokens".to_owned(),
        });
    }
    Ok(CompiledStructuralPattern {
        elems,
        languages: normalized_langs,
        skip_comments,
    })
}

impl CompiledStructuralPattern {
    fn match_text(&self, text: &str, file_paths: &[String]) -> Option<String> {
        if !self.languages.is_empty() && !matches_any_language(file_paths, &self.languages) {
            return None;
        }
        let rust_mode = (self.languages.len() == 1
            && self.languages.first().map(String::as_str) == Some("rust"))
            || (!file_paths.is_empty() && file_paths.iter().all(|path| is_rust_path(path)));
        let tokens = tokenize_source(text, self.skip_comments, rust_mode);
        if tokens.is_empty() {
            return None;
        }

        let mut steps = 0usize;
        for start_idx in 0..tokens.len() {
            if steps >= MAX_STRUCTURAL_STEPS {
                break;
            }
            let mut bindings = BTreeMap::new();
            if let Some(end_idx) = match_from(
                &self.elems,
                0,
                &tokens,
                start_idx,
                &mut bindings,
                &mut steps,
            ) {
                let start_byte = tokens.get(start_idx).map_or(0, |tok| tok.byte_start);
                let end_byte = end_idx
                    .checked_sub(1)
                    .and_then(|last| tokens.get(last))
                    .map_or(start_byte, |tok| tok.byte_end);
                return Some(build_excerpt(text, start_byte, end_byte));
            }
        }
        None
    }
}

fn match_from(
    elems: &[PatternElem],
    elem_idx: usize,
    tokens: &[SourceToken],
    tok_idx: usize,
    bindings: &mut BTreeMap<String, Vec<TokenKind>>,
    steps: &mut usize,
) -> Option<usize> {
    if *steps >= MAX_STRUCTURAL_STEPS {
        return None;
    }
    *steps = steps.saturating_add(1);

    let Some(elem) = elems.get(elem_idx) else {
        return Some(tok_idx);
    };

    match elem {
        PatternElem::Token(expected) => {
            let actual = tokens.get(tok_idx)?;
            if &actual.kind == expected {
                match_from(
                    elems,
                    elem_idx.saturating_add(1),
                    tokens,
                    tok_idx.saturating_add(1),
                    bindings,
                    steps,
                )
            } else {
                None
            }
        }
        PatternElem::SingleMeta(name) => {
            // Match a non-empty balanced expression (1 or more balanced units without crossing
            // an unnested `,`, `;`, or unmatched closing delimiter), just like ast-grep `$EXPR`.
            let first_end = consume_balanced_unit(tokens, tok_idx)?;
            let mut cursor = first_end;
            loop {
                let mut can_bind = true;
                let mut inserted = false;
                if let Some(meta_name) = name {
                    let captured: Vec<TokenKind> = tokens
                        .get(tok_idx..cursor)
                        .unwrap_or(&[])
                        .iter()
                        .map(|tok| tok.kind.clone())
                        .collect();
                    if let Some(prev) = bindings.get(meta_name) {
                        if prev != &captured {
                            can_bind = false;
                        }
                    } else {
                        bindings.insert(meta_name.clone(), captured);
                        inserted = true;
                    }
                }
                if can_bind {
                    if let Some(final_end) = match_from(
                        elems,
                        elem_idx.saturating_add(1),
                        tokens,
                        cursor,
                        bindings,
                        steps,
                    ) {
                        return Some(final_end);
                    }
                }
                if inserted {
                    if let Some(meta_name) = name {
                        bindings.remove(meta_name);
                    }
                }
                let Some(next_tok) = tokens.get(cursor) else {
                    break;
                };
                if matches!(
                    next_tok.kind,
                    TokenKind::Close(_) | TokenKind::Punct(',' | ';')
                ) {
                    break;
                }
                let Some(next_cursor) = consume_balanced_unit(tokens, cursor) else {
                    break;
                };
                cursor = next_cursor;
                if *steps >= MAX_STRUCTURAL_STEPS {
                    break;
                }
            }
            None
        }
        PatternElem::VariadicMeta(name) => {
            // Try progressively longer balanced spans starting from 0 tokens.
            let mut cursor = tok_idx;
            loop {
                let mut can_bind = true;
                let mut inserted = false;
                if let Some(meta_name) = name {
                    let captured: Vec<TokenKind> = tokens
                        .get(tok_idx..cursor)
                        .unwrap_or(&[])
                        .iter()
                        .map(|tok| tok.kind.clone())
                        .collect();
                    if let Some(prev) = bindings.get(meta_name) {
                        if prev != &captured {
                            can_bind = false;
                        }
                    } else {
                        bindings.insert(meta_name.clone(), captured);
                        inserted = true;
                    }
                }
                if can_bind {
                    if let Some(final_end) = match_from(
                        elems,
                        elem_idx.saturating_add(1),
                        tokens,
                        cursor,
                        bindings,
                        steps,
                    ) {
                        return Some(final_end);
                    }
                }
                if inserted {
                    if let Some(meta_name) = name {
                        bindings.remove(meta_name);
                    }
                }
                // Advance cursor by one balanced unit; stop at unmatched closing delimiter or EOF.
                let Some(next_tok) = tokens.get(cursor) else {
                    break;
                };
                if matches!(next_tok.kind, TokenKind::Close(_)) {
                    break;
                }
                let Some(next_cursor) = consume_balanced_unit(tokens, cursor) else {
                    break;
                };
                cursor = next_cursor;
                if *steps >= MAX_STRUCTURAL_STEPS {
                    break;
                }
            }
            None
        }
    }
}

/// Consume a single token or balanced `(...)` / `{...}` / `[...]` group starting at `start`.
fn consume_balanced_unit(tokens: &[SourceToken], start: usize) -> Option<usize> {
    let first = tokens.get(start)?;
    let open = match first.kind {
        TokenKind::Open(delim) => delim,
        TokenKind::Close(_) => return None,
        _ => return Some(start.saturating_add(1)),
    };
    let matching_close = matching_closing_delim(open)?;
    let mut stack = vec![matching_close];
    let mut idx = start.saturating_add(1);
    while let Some(tok) = tokens.get(idx) {
        match tok.kind {
            TokenKind::Open(nested) => {
                stack.push(matching_closing_delim(nested)?);
            }
            TokenKind::Close(close) => {
                if stack.pop() != Some(close) {
                    return None;
                }
                if stack.is_empty() {
                    return Some(idx.saturating_add(1));
                }
            }
            _ => {}
        }
        idx = idx.saturating_add(1);
    }
    None
}

const fn matching_closing_delim(open: char) -> Option<char> {
    match open {
        '(' => Some(')'),
        '{' => Some('}'),
        '[' => Some(']'),
        _ => None,
    }
}

fn tokenize_pattern(pattern: &str, rust_mode: bool) -> Vec<PatternElem> {
    let raw = tokenize_source(pattern, false, rust_mode);
    let mut out = Vec::with_capacity(raw.len());
    let mut idx = 0usize;
    while let Some(tok) = raw.get(idx) {
        if tok.kind == TokenKind::Punct('$') {
            // Check for `$$$NAME` variadic metavariable.
            let triple_dollar = raw.get(idx.saturating_add(1)).map(|next| &next.kind)
                == Some(&TokenKind::Punct('$'))
                && raw.get(idx.saturating_add(2)).map(|next| &next.kind)
                    == Some(&TokenKind::Punct('$'));
            if triple_dollar {
                if let Some(name_tok) = raw.get(idx.saturating_add(3)) {
                    if let TokenKind::Ident(ident) = &name_tok.kind {
                        let name = (ident != "_").then(|| ident.clone());
                        out.push(PatternElem::VariadicMeta(name));
                        idx = idx.saturating_add(4);
                        continue;
                    }
                }
                out.push(PatternElem::VariadicMeta(None));
                idx = idx.saturating_add(3);
                continue;
            }
            // Check for `$NAME` or `$_` single metavariable.
            if let Some(name_tok) = raw.get(idx.saturating_add(1)) {
                if let TokenKind::Ident(ident) = &name_tok.kind {
                    if ident == "_" || is_metavar_ident(ident) {
                        let name = (ident != "_").then(|| ident.clone());
                        out.push(PatternElem::SingleMeta(name));
                        idx = idx.saturating_add(2);
                        continue;
                    }
                }
            }
        }
        out.push(PatternElem::Token(tok.kind.clone()));
        idx = idx.saturating_add(1);
    }
    out
}

fn is_metavar_ident(ident: &str) -> bool {
    !ident.is_empty()
        && ident
            .bytes()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_')
}

fn tokenize_source(text: &str, skip_comments: bool, rust_mode: bool) -> Vec<SourceToken> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut idx = 0usize;

    while idx < bytes.len() && tokens.len() < MAX_STRUCTURAL_TOKENS {
        let Some(&byte) = bytes.get(idx) else {
            break;
        };
        if byte.is_ascii_whitespace() {
            idx = idx.saturating_add(1);
            continue;
        }
        if skip_comments && byte == b'/' && bytes.get(idx.saturating_add(1)) == Some(&b'/') {
            idx = idx.saturating_add(2);
            while let Some(&next_b) = bytes.get(idx) {
                idx = idx.saturating_add(1);
                if next_b == b'\n' {
                    break;
                }
            }
            continue;
        }
        if skip_comments && byte == b'/' && bytes.get(idx.saturating_add(1)) == Some(&b'*') {
            idx = idx.saturating_add(2);
            let mut closed = false;
            while idx.saturating_add(1) < bytes.len() {
                if bytes.get(idx) == Some(&b'*') && bytes.get(idx.saturating_add(1)) == Some(&b'/')
                {
                    idx = idx.saturating_add(2);
                    closed = true;
                    break;
                }
                idx = idx.saturating_add(1);
            }
            if !closed {
                idx = bytes.len();
            }
            continue;
        }
        if byte == b'\'' {
            let start = idx;
            if let Some(end) = try_lex_char_literal(text, bytes, start) {
                let slice = text.get(start..end).unwrap_or("");
                tokens.push(SourceToken {
                    kind: TokenKind::StringLit(slice.to_owned()),
                    byte_start: start,
                    byte_end: end,
                });
                idx = end;
                continue;
            }
            if rust_mode || looks_like_rust_lifetime(bytes, start, &tokens) {
                idx = idx.saturating_add(1);
                tokens.push(SourceToken {
                    kind: TokenKind::Punct('\''),
                    byte_start: start,
                    byte_end: idx,
                });
                continue;
            }
            if let Some(end) = try_lex_single_quoted_string_same_line(bytes, start) {
                let slice = text.get(start..end).unwrap_or("");
                tokens.push(SourceToken {
                    kind: TokenKind::StringLit(slice.to_owned()),
                    byte_start: start,
                    byte_end: end,
                });
                idx = end;
                continue;
            }
            idx = idx.saturating_add(1);
            tokens.push(SourceToken {
                kind: TokenKind::Punct('\''),
                byte_start: start,
                byte_end: idx,
            });
            continue;
        }
        if matches!(byte, b'"' | b'`') {
            let quote = byte;
            let start = idx;
            idx = idx.saturating_add(1);
            while let Some(&next_b) = bytes.get(idx) {
                idx = idx.saturating_add(1);
                if next_b == b'\\' {
                    idx = idx.saturating_add(1).min(bytes.len());
                    continue;
                }
                if next_b == quote {
                    break;
                }
            }
            let slice = text.get(start..idx).unwrap_or("");
            tokens.push(SourceToken {
                kind: TokenKind::StringLit(slice.to_owned()),
                byte_start: start,
                byte_end: idx,
            });
            continue;
        }
        if byte.is_ascii_alphabetic() || byte == b'_' {
            let start = idx;
            idx = idx.saturating_add(1);
            while bytes
                .get(idx)
                .is_some_and(|next_b| next_b.is_ascii_alphanumeric() || *next_b == b'_')
            {
                idx = idx.saturating_add(1);
            }
            let slice = text.get(start..idx).unwrap_or("");
            tokens.push(SourceToken {
                kind: TokenKind::Ident(slice.to_owned()),
                byte_start: start,
                byte_end: idx,
            });
            continue;
        }
        if byte.is_ascii_digit() {
            let start = idx;
            idx = idx.saturating_add(1);
            while bytes
                .get(idx)
                .is_some_and(|next_b| next_b.is_ascii_alphanumeric() || *next_b == b'_')
            {
                idx = idx.saturating_add(1);
            }
            let slice = text.get(start..idx).unwrap_or("");
            tokens.push(SourceToken {
                kind: TokenKind::Number(slice.to_owned()),
                byte_start: start,
                byte_end: idx,
            });
            continue;
        }

        // Single Unicode character punctuation or delimiter.
        let Some(ch) = text.get(idx..).and_then(|rest| rest.chars().next()) else {
            break;
        };
        let char_len = ch.len_utf8();
        let start = idx;
        idx = idx.saturating_add(char_len);
        let kind = match ch {
            '(' | '{' | '[' => TokenKind::Open(ch),
            ')' | '}' | ']' => TokenKind::Close(ch),
            other => TokenKind::Punct(other),
        };
        tokens.push(SourceToken {
            kind,
            byte_start: start,
            byte_end: idx,
        });
    }

    tokens
}

fn try_lex_char_literal(text: &str, bytes: &[u8], start: usize) -> Option<usize> {
    let after_open = start.saturating_add(1);
    let &first = bytes.get(after_open)?;
    if first == b'\\' {
        let esc = bytes.get(after_open.saturating_add(1)).copied()?;
        if matches!(esc, b'\'' | b'\\') {
            let close_pos = after_open.saturating_add(2);
            return (bytes.get(close_pos) == Some(&b'\'')).then_some(close_pos.saturating_add(1));
        }
        let max_end = after_open.saturating_add(16).min(bytes.len());
        let mut cursor = after_open.saturating_add(1);
        while cursor < max_end {
            let &ch = bytes.get(cursor)?;
            if ch == b'\'' {
                return Some(cursor.saturating_add(1));
            }
            if !ch.is_ascii_alphanumeric() && !matches!(ch, b'{' | b'}' | b'_') {
                return None;
            }
            cursor = cursor.saturating_add(1);
        }
        return None;
    }

    let ch = text.get(after_open..)?.chars().next()?;
    if matches!(ch, '\'' | '\n' | '\r') {
        return None;
    }
    let close_pos = after_open.saturating_add(ch.len_utf8());
    (bytes.get(close_pos) == Some(&b'\'')).then_some(close_pos.saturating_add(1))
}

fn looks_like_rust_lifetime(bytes: &[u8], start: usize, prior_tokens: &[SourceToken]) -> bool {
    let ident_start = start.saturating_add(1);
    let Some(&first) = bytes.get(ident_start) else {
        return false;
    };
    if !first.is_ascii_alphabetic() && first != b'_' {
        return false;
    }
    let mut ident_end = ident_start.saturating_add(1);
    while bytes
        .get(ident_end)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        ident_end = ident_end.saturating_add(1);
    }
    if bytes.get(ident_end) == Some(&b'\'') {
        return false;
    }

    if matches!(bytes.get(ident_end), Some(b'>' | b':')) {
        return true;
    }

    if let Some(prev) = prior_tokens.last() {
        let preceded_by_lifetime_intro = match &prev.kind {
            TokenKind::Punct('<' | '&' | '+') => true,
            TokenKind::Ident(word) => {
                matches!(word.as_str(), "mut" | "break" | "continue" | "dyn" | "for")
            }
            _ => false,
        };
        if preceded_by_lifetime_intro {
            return true;
        }
    }

    // Handle multi-lifetime lists like `struct Foo<'a, 'b, 'c>` where `, 'b` follows `'a,`.
    if prior_tokens.len() >= 3 {
        let tail_start = prior_tokens.len().saturating_sub(3);
        if let Some([tok_quote, tok_ident, tok_comma]) = prior_tokens.get(tail_start..) {
            if tok_quote.kind == TokenKind::Punct('\'')
                && matches!(tok_ident.kind, TokenKind::Ident(_))
                && tok_comma.kind == TokenKind::Punct(',')
            {
                return true;
            }
        }
    }

    false
}

fn try_lex_single_quoted_string_same_line(bytes: &[u8], start: usize) -> Option<usize> {
    let mut cursor = start.saturating_add(1);
    while let Some(&next_b) = bytes.get(cursor) {
        cursor = cursor.saturating_add(1);
        if next_b == b'\\' {
            if bytes
                .get(cursor)
                .is_some_and(|escaped| matches!(escaped, b'\n' | b'\r'))
            {
                return None;
            }
            cursor = cursor.saturating_add(1).min(bytes.len());
            continue;
        }
        if matches!(next_b, b'\n' | b'\r') {
            return None;
        }
        if next_b == b'\'' {
            return Some(cursor);
        }
    }
    None
}

fn is_rust_path(raw_path: &str) -> bool {
    let Some(norm) = normalize_rel_path(raw_path) else {
        return false;
    };
    let filename = norm.rsplit('/').next().unwrap_or(norm.as_str());
    filename
        .rsplit_once('.')
        .is_some_and(|(_, ext)| canonical_language_alias(ext) == "rust")
}

fn canonical_language_alias(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "rs" | "rust" => "rust".to_owned(),
        "ts" | "tsx" | "mts" | "cts" | "typescript" => "typescript".to_owned(),
        "js" | "jsx" | "mjs" | "cjs" | "javascript" => "javascript".to_owned(),
        "py" | "pyi" | "python" => "python".to_owned(),
        "go" | "golang" => "go".to_owned(),
        "sh" | "bash" | "zsh" | "shell" => "shell".to_owned(),
        "sql" => "sql".to_owned(),
        "toml" => "toml".to_owned(),
        "yaml" | "yml" => "yaml".to_owned(),
        "json" => "json".to_owned(),
        other => other.to_owned(),
    }
}

fn matches_any_language(file_paths: &[String], expected_langs: &[String]) -> bool {
    for raw_path in file_paths {
        let Some(norm) = normalize_rel_path(raw_path) else {
            continue;
        };
        let filename = norm.rsplit('/').next().unwrap_or(norm.as_str());
        let Some((_, ext)) = filename.rsplit_once('.') else {
            continue;
        };
        let canonical = canonical_language_alias(ext);
        if expected_langs.iter().any(|expected| expected == &canonical) {
            return true;
        }
    }
    false
}

/// Build a bounded single-line excerpt surrounding `[match_start, match_end)`.
fn build_excerpt(text: &str, match_start: usize, match_end: usize) -> String {
    let safe_start = floor_char_boundary(text, match_start.min(text.len()));
    let safe_end = floor_char_boundary(text, match_end.min(text.len()).max(safe_start));

    let prefix = text.get(..safe_start).unwrap_or("");
    let matched = text.get(safe_start..safe_end).unwrap_or("");
    let suffix = text.get(safe_end..).unwrap_or("");

    let lead: String = prefix
        .chars()
        .rev()
        .take(EXCERPT_CONTEXT_CHARS)
        .collect::<Vec<char>>()
        .into_iter()
        .rev()
        .collect();
    let mid: String = matched.chars().take(EXCERPT_MATCH_MAX_CHARS).collect();
    let tail: String = suffix.chars().take(EXCERPT_CONTEXT_CHARS).collect();

    let combined = format!("{lead}{mid}{tail}");
    let collapsed = combined.split_whitespace().collect::<Vec<&str>>().join(" ");
    let has_lead_ellipsis = prefix.chars().count() > EXCERPT_CONTEXT_CHARS;
    let has_tail_ellipsis = suffix.chars().count() > EXCERPT_CONTEXT_CHARS
        || matched.chars().count() > EXCERPT_MATCH_MAX_CHARS;

    match (has_lead_ellipsis, has_tail_ellipsis) {
        (true, true) => format!("...{collapsed}..."),
        (true, false) => format!("...{collapsed}"),
        (false, true) => format!("{collapsed}..."),
        (false, false) => collapsed,
    }
}

pub(super) fn floor_char_boundary(text: &str, mut byte_idx: usize) -> usize {
    if byte_idx >= text.len() {
        return text.len();
    }
    while byte_idx > 0 && !text.is_char_boundary(byte_idx) {
        byte_idx = byte_idx.saturating_sub(1);
    }
    byte_idx
}

pub(super) fn ceil_char_boundary(text: &str, mut byte_idx: usize) -> usize {
    if byte_idx >= text.len() {
        return text.len();
    }
    while byte_idx < text.len() && !text.is_char_boundary(byte_idx) {
        byte_idx = byte_idx.saturating_add(1);
    }
    byte_idx
}
