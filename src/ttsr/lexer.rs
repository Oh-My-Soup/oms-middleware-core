//! Bounded structural/AST source lexer for [`crate::TtsrRuleEngine`].

/// Maximum tokens scanned by the structural/AST matcher per evaluation (`CS-37`).
pub(super) const MAX_STRUCTURAL_TOKENS: usize = 4_096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TokenKind {
    Ident(String),
    Number(String),
    StringLit(String),
    Punct(char),
    Open(char),
    Close(char),
}

#[derive(Debug, Clone)]
pub(super) struct SourceToken {
    pub(super) kind: TokenKind,
    pub(super) byte_start: usize,
    pub(super) byte_end: usize,
}

#[derive(Debug)]
pub(super) struct TokenizeResult {
    pub(super) tokens: Vec<SourceToken>,
    /// `true` when at least one non-whitespace/non-comment token remained beyond
    /// [`MAX_STRUCTURAL_TOKENS`].
    pub(super) truncated: bool,
}

pub(super) fn tokenize_source(text: &str, skip_comments: bool, rust_mode: bool) -> TokenizeResult {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut truncated = false;
    let mut idx = 0usize;

    while idx < bytes.len() {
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
            let mut depth = 1usize;
            while idx.saturating_add(1) < bytes.len() && depth > 0 {
                if rust_mode
                    && bytes.get(idx) == Some(&b'/')
                    && bytes.get(idx.saturating_add(1)) == Some(&b'*')
                {
                    depth = depth.saturating_add(1);
                    idx = idx.saturating_add(2);
                } else if bytes.get(idx) == Some(&b'*')
                    && bytes.get(idx.saturating_add(1)) == Some(&b'/')
                {
                    depth = depth.saturating_sub(1);
                    idx = idx.saturating_add(2);
                } else {
                    idx = idx.saturating_add(1);
                }
            }
            if depth > 0 {
                idx = bytes.len();
            }
            continue;
        }

        if tokens.len() >= MAX_STRUCTURAL_TOKENS {
            truncated = true;
            break;
        }

        if rust_mode {
            if let Some(end) = try_lex_rust_raw_string(bytes, idx) {
                let slice = text.get(idx..end).unwrap_or("");
                tokens.push(SourceToken {
                    kind: TokenKind::StringLit(slice.to_owned()),
                    byte_start: idx,
                    byte_end: end,
                });
                idx = end;
                continue;
            }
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
        if byte == b'"' || (!rust_mode && byte == b'`') {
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

    TokenizeResult { tokens, truncated }
}

/// Lex Rust raw string literals (`r"..."`, `r#"..."#`, `br"..."`, `br#"..."#`, `cr"..."`,
/// `cr#"..."#`) without backslash escaping so `r"\"` and `r#"a " b"#` never desynchronize quote
/// lexing. Returns `None` for non-raw-string prefixes such as `r#ident` raw identifiers.
fn try_lex_rust_raw_string(bytes: &[u8], start: usize) -> Option<usize> {
    let hash_start = if bytes.get(start) == Some(&b'r') {
        start.saturating_add(1)
    } else if matches!(bytes.get(start), Some(b'b' | b'c'))
        && bytes.get(start.saturating_add(1)) == Some(&b'r')
    {
        start.saturating_add(2)
    } else {
        return None;
    };

    let mut cursor = hash_start;
    let mut hashes = 0usize;
    while bytes.get(cursor) == Some(&b'#') {
        hashes = hashes.saturating_add(1);
        cursor = cursor.saturating_add(1);
    }
    if bytes.get(cursor) != Some(&b'"') {
        return None;
    }

    cursor = cursor.saturating_add(1);
    while let Some(&next_b) = bytes.get(cursor) {
        cursor = cursor.saturating_add(1);
        if next_b == b'"' {
            let mut matched_hashes = 0usize;
            while matched_hashes < hashes
                && bytes.get(cursor.saturating_add(matched_hashes)) == Some(&b'#')
            {
                matched_hashes = matched_hashes.saturating_add(1);
            }
            if matched_hashes == hashes {
                return Some(cursor.saturating_add(hashes));
            }
        }
    }

    Some(bytes.len())
}

fn try_lex_char_literal(text: &str, bytes: &[u8], start: usize) -> Option<usize> {
    let after_open = start.saturating_add(1);
    let &first = bytes.get(after_open)?;
    if first == b'\\' {
        let esc = bytes.get(after_open.saturating_add(1)).copied()?;
        if matches!(esc, b'\'' | b'\\' | b'"') {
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
