//! Strict Hashline patch validator matching `oms-tool-edit` (`PUT` and `CUT` only).
//!
//! Accepts every valid form of `PUT` (range replace, block replace, insert before/after line,
//! insert after block, BOF `<1`, EOF `>$`, verbatim `+` payload rows, and anonymous/named
//! `@register` paste) and `CUT` (range or block cut with optional `@register`), plus optional
//! strictly balanced `*** Begin Patch` / `*** End Patch` envelopes.
//!
//! Fails closed (`CS-34`) on `REM`, `MV`, `*** Abort`, `apply_patch` file directives
//! (`*** Delete File:`, `*** Update File:`, `*** Add File:`, `*** Move to:`), unified diff
//! headers, bare `\r`, disallowed control characters, malformed `[PATH#TAG]` headers or tags,
//! empty `PUT` bodies, and any unrecognized directive.
//!
//! Encapsulated as a self-contained parser so it can be consolidated into `oms-sdk` alongside
//! `oms-tool-edit` in a follow-up change without duplicating grammar rules across repositories.

use std::collections::BTreeMap;

use crate::error::MiddlewareError;

const BEGIN_PATCH_MARKER: &str = "*** Begin Patch";
const END_PATCH_MARKER: &str = "*** End Patch";
const ABORT_MARKER: &str = "*** Abort";
const NEW_FILE_TAG: &str = "NEW";
const FILE_HASH_LENGTH: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
enum SectionTag {
    Hash(String),
    NewFile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PutTargetKind {
    Range,
    Block,
    AfterBlock,
    Gap,
}

/// Strictly parse a Hashline patch script, rejecting destructive or non-`PUT`/`CUT` operations,
/// and return every referenced section path in authored order.
pub(super) fn extract_hashline_patch_targets(
    patch_text: &str,
) -> Result<Vec<String>, MiddlewareError> {
    if contains_bare_cr(patch_text) {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: "patch".to_owned(),
            reason: "bare carriage-return (`\\r`) line breaks are forbidden in Plan Mode patches"
                .to_owned(),
        });
    }
    if contains_forbidden_patch_control_char(patch_text) {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: "patch".to_owned(),
            reason:
                "control characters and non-LF/CRLF line separators are forbidden in Plan Mode patches"
                    .to_owned(),
        });
    }

    let mut targets = Vec::new();
    let mut tag_by_path: BTreeMap<String, SectionTag> = BTreeMap::new();
    let mut saw_begin = false;
    let mut saw_end = false;
    let mut in_section = false;
    let mut pending_put_colon = false;
    let mut pending_put_has_payload = false;

    for raw_line in patch_text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);

        if line.starts_with('+') {
            if saw_end || !pending_put_colon {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: line.to_owned(),
                    reason: "unexpected `+` payload line outside a `PUT ...:` block".to_owned(),
                });
            }
            pending_put_has_payload = true;
            continue;
        }

        if pending_put_colon && !pending_put_has_payload {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: "patch".to_owned(),
                reason: "empty `PUT ...:` body (expected at least one `+` payload line)".to_owned(),
            });
        }
        pending_put_colon = false;
        pending_put_has_payload = false;

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed == ABORT_MARKER {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: trimmed.to_owned(),
                reason: "`*** Abort` marker rejected in Plan Mode patch".to_owned(),
            });
        }

        if trimmed == BEGIN_PATCH_MARKER {
            if saw_begin || in_section || !targets.is_empty() {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: trimmed.to_owned(),
                    reason: "duplicate or misplaced `*** Begin Patch` marker".to_owned(),
                });
            }
            saw_begin = true;
            continue;
        }

        if trimmed == END_PATCH_MARKER {
            if !saw_begin || saw_end {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: trimmed.to_owned(),
                    reason: "unmatched or duplicate `*** End Patch` marker".to_owned(),
                });
            }
            saw_end = true;
            in_section = false;
            continue;
        }

        if saw_end {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: trimmed.to_owned(),
                reason: "unexpected content after `*** End Patch`".to_owned(),
            });
        }

        if let Some((path, tag)) = try_parse_section_header(trimmed)? {
            if let Some(prev_tag) = tag_by_path.get(&path) {
                if prev_tag != &tag {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: path,
                        reason: "conflicting `#TAG` values for repeated section header".to_owned(),
                    });
                }
            } else {
                tag_by_path.insert(path.clone(), tag);
            }
            targets.push(path);
            in_section = true;
            continue;
        }

        if !in_section {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: trimmed.to_owned(),
                reason: "expected `[PATH#TAG]` file section header before patch operations"
                    .to_owned(),
            });
        }

        if let Some(had_colon) = parse_allowed_plan_op(trimmed)? {
            pending_put_colon = had_colon;
            pending_put_has_payload = false;
            continue;
        }

        return Err(MiddlewareError::PlanSandboxViolation {
            target: trimmed.to_owned(),
            reason:
                "only `PUT` and `CUT` Hashline operations are permitted in Plan Mode (`REM`, `MV`, and unknown directives are denied)"
                    .to_owned(),
        });
    }

    if pending_put_colon && !pending_put_has_payload {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: "patch".to_owned(),
            reason: "empty `PUT ...:` body (expected at least one `+` payload line)".to_owned(),
        });
    }

    if saw_begin && !saw_end {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: "patch".to_owned(),
            reason: "unterminated `*** Begin Patch` missing matching `*** End Patch`".to_owned(),
        });
    }

    if targets.is_empty() {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: "patch".to_owned(),
            reason: "patch contained no `[PATH#TAG]` section headers".to_owned(),
        });
    }

    Ok(targets)
}

fn try_parse_section_header(
    trimmed: &str,
) -> Result<Option<(String, SectionTag)>, MiddlewareError> {
    let Some(after_open) = trimmed.strip_prefix('[') else {
        return Ok(None);
    };
    let Some(raw_inner) = after_open.strip_suffix(']') else {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: trimmed.to_owned(),
            reason: "malformed section header in patch".to_owned(),
        });
    };
    let inner = raw_inner.trim();
    if inner.is_empty() {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: trimmed.to_owned(),
            reason: "empty section header `[]` in patch".to_owned(),
        });
    }

    let (path, raw_tag) = if inner.starts_with('"') {
        let (unescaped, rest) = parse_quoted_string(inner, trimmed)?;
        let rest = rest.trim();
        let Some(tag_part) = rest.strip_prefix('#') else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: trimmed.to_owned(),
                reason: "section header requires `#TAG` (`#NEW` or 4-hex snapshot hash)".to_owned(),
            });
        };
        (unescaped, tag_part)
    } else {
        if inner.contains('[') || inner.contains(']') {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: trimmed.to_owned(),
                reason: "malformed nested brackets in patch section header".to_owned(),
            });
        }
        let Some((path_part, tag_part)) = inner.rsplit_once('#') else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: trimmed.to_owned(),
                reason: "section header requires `#TAG` (`#NEW` or 4-hex snapshot hash)".to_owned(),
            });
        };
        (path_part.trim().to_owned(), tag_part)
    };

    if path.is_empty() {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: trimmed.to_owned(),
            reason: "empty target path in patch section header".to_owned(),
        });
    }

    let tag = parse_section_tag(raw_tag, trimmed)?;
    Ok(Some((path, tag)))
}

fn parse_section_tag(raw_tag: &str, header: &str) -> Result<SectionTag, MiddlewareError> {
    if raw_tag.eq_ignore_ascii_case(NEW_FILE_TAG) {
        return Ok(SectionTag::NewFile);
    }
    if raw_tag.len() == FILE_HASH_LENGTH && raw_tag.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Ok(SectionTag::Hash(raw_tag.to_ascii_uppercase()));
    }
    Err(MiddlewareError::PlanSandboxViolation {
        target: header.to_owned(),
        reason: format!(
            "invalid `#TAG` `{raw_tag}` in section header (expected 4 hex digits or `#NEW`)"
        ),
    })
}

/// Parse an operation line inside a section, allowing strictly `PUT` and `CUT` matching
/// `oms-tool-edit`. Returns:
/// - `Ok(Some(true))` for `PUT ...:` expecting `+` payload lines;
/// - `Ok(Some(false))` for register-paste `PUT` or `CUT` taking no `+` payload lines;
/// - `Ok(None)` when the line is not a `PUT` or `CUT` command (caller rejects fail-closed).
fn parse_allowed_plan_op(trimmed: &str) -> Result<Option<bool>, MiddlewareError> {
    if let Some(rest) = trimmed
        .strip_prefix("PUT ")
        .or_else(|| trimmed.strip_prefix("PUT\t"))
    {
        return parse_put_op(rest.trim(), trimmed).map(Some);
    }
    if let Some(rest) = trimmed
        .strip_prefix("CUT ")
        .or_else(|| trimmed.strip_prefix("CUT\t"))
    {
        parse_cut_op(rest.trim(), trimmed)?;
        return Ok(Some(false));
    }
    Ok(None)
}

fn parse_put_op(raw: &str, full_line: &str) -> Result<bool, MiddlewareError> {
    let (body, had_colon) = match raw.strip_suffix(':') {
        Some(before) => (before.trim_end(), true),
        None => (raw, false),
    };
    if body.is_empty() {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: full_line.to_owned(),
            reason: "missing locator in `PUT` operation".to_owned(),
        });
    }

    let parts: Vec<&str> = body.split_whitespace().collect();
    let (locator, register) = match parts.as_slice() {
        [loc] => (*loc, None),
        [loc, reg] => (*loc, Some(parse_register_name(reg, full_line)?)),
        _ => {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: full_line.to_owned(),
                reason: "unexpected extra tokens in `PUT` operation".to_owned(),
            });
        }
    };

    if register.is_some() && had_colon {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: full_line.to_owned(),
            reason: "register paste `PUT` must not end with `:`".to_owned(),
        });
    }

    let kind = parse_put_locator(locator, full_line)?;
    if !had_colon
        && matches!(kind, PutTargetKind::Range | PutTargetKind::Block)
        && register.is_none()
    {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: full_line.to_owned(),
            reason:
                "`PUT` over a line range or block requires a named `@register` or trailing `:` with `+` body lines"
                    .to_owned(),
        });
    }

    Ok(had_colon)
}

fn parse_cut_op(raw: &str, full_line: &str) -> Result<(), MiddlewareError> {
    if raw.ends_with(':') {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: full_line.to_owned(),
            reason: "`CUT` does not accept a trailing `:` or `+` payload lines".to_owned(),
        });
    }

    let parts: Vec<&str> = raw.split_whitespace().collect();
    let locator = match parts.as_slice() {
        [loc] => *loc,
        [loc, reg] => {
            parse_register_name(reg, full_line)?;
            *loc
        }
        _ => {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: full_line.to_owned(),
                reason: "unexpected extra tokens in `CUT` operation".to_owned(),
            });
        }
    };

    if let Some(num_str) = locator.strip_suffix('*') {
        parse_positive_line(num_str, full_line)?;
        return Ok(());
    }

    parse_inclusive_range(locator, full_line)
}

fn parse_put_locator(locator: &str, full_line: &str) -> Result<PutTargetKind, MiddlewareError> {
    if let Some(rest) = locator.strip_prefix('<') {
        if rest == "$" {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: full_line.to_owned(),
                reason: "invalid locator `<$`; use `>$` to append at EOF".to_owned(),
            });
        }
        parse_positive_line(rest, full_line)?;
        return Ok(PutTargetKind::Gap);
    }

    if let Some(rest) = locator.strip_prefix('>') {
        if rest == "$" {
            return Ok(PutTargetKind::Gap);
        }
        if let Some(num_str) = rest.strip_suffix('*') {
            parse_positive_line(num_str, full_line)?;
            return Ok(PutTargetKind::AfterBlock);
        }
        parse_positive_line(rest, full_line)?;
        return Ok(PutTargetKind::Gap);
    }

    if let Some(num_str) = locator.strip_suffix('*') {
        parse_positive_line(num_str, full_line)?;
        return Ok(PutTargetKind::Block);
    }

    parse_inclusive_range(locator, full_line)?;
    Ok(PutTargetKind::Range)
}

fn parse_inclusive_range(locator: &str, full_line: &str) -> Result<(), MiddlewareError> {
    let Some((lhs, rhs)) = locator.split_once(".=") else {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: full_line.to_owned(),
            reason: format!(
                "invalid locator `{locator}` (expected inclusive `N.=M` range or `N*` block)"
            ),
        });
    };
    let start = parse_positive_line(lhs, full_line)?;
    let end = parse_positive_line(rhs, full_line)?;
    if end < start {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: full_line.to_owned(),
            reason: format!("reversed line range `{start}.={end}`"),
        });
    }
    Ok(())
}

fn parse_positive_line(raw: &str, full_line: &str) -> Result<u32, MiddlewareError> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: full_line.to_owned(),
            reason: format!("expected 1-indexed line number, got `{raw}`"),
        });
    }
    let line: u32 = raw
        .parse()
        .map_err(|err| MiddlewareError::PlanSandboxViolation {
            target: full_line.to_owned(),
            reason: format!("invalid line number `{raw}`: {err}"),
        })?;
    if line == 0 {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: full_line.to_owned(),
            reason: "line numbers are 1-indexed (line 0 is invalid)".to_owned(),
        });
    }
    Ok(line)
}

fn parse_register_name<'a>(raw: &'a str, full_line: &str) -> Result<&'a str, MiddlewareError> {
    let Some(name) = raw.strip_prefix('@') else {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: full_line.to_owned(),
            reason: format!("expected `@register` name, got `{raw}`"),
        });
    };
    if name.is_empty()
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: full_line.to_owned(),
            reason: format!("invalid register name `{raw}`"),
        });
    }
    Ok(name)
}

fn parse_quoted_string<'a>(
    input: &'a str,
    header: &str,
) -> Result<(String, &'a str), MiddlewareError> {
    let Some(after_open) = input.strip_prefix('"') else {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: header.to_owned(),
            reason: "expected opening `\"` in quoted section header".to_owned(),
        });
    };
    let mut chars = after_open.chars();
    let mut out = String::new();
    let mut escaped = false;
    while let Some(ch) = chars.next() {
        if escaped {
            match ch {
                '"' | '\\' => out.push(ch),
                'n' => out.push('\n'),
                't' => out.push('\t'),
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            return Ok((out, chars.as_str()));
        }
        out.push(ch);
    }
    Err(MiddlewareError::PlanSandboxViolation {
        target: header.to_owned(),
        reason: "unterminated quoted string in section header".to_owned(),
    })
}

/// Returns `true` if `text` contains any `\r` byte not immediately followed by `\n`.
fn contains_bare_cr(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.iter().enumerate().any(|(idx, &byte)| {
        byte == b'\r' && idx.checked_add(1).and_then(|next| bytes.get(next)) != Some(&b'\n')
    })
}

/// Returns `true` if `text` contains any control character other than `\n`, `\r`, or `\t`,
/// or a Unicode line/paragraph separator (`U+2028` / `U+2029`).
fn contains_forbidden_patch_control_char(text: &str) -> bool {
    text.chars().any(|ch| {
        (ch.is_control() && !matches!(ch, '\n' | '\r' | '\t'))
            || matches!(ch, '\u{2028}' | '\u{2029}')
    })
}
