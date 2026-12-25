//! Fail-closed write-invocation argument, capability, tool-identifier, and Hashline patch
//! validation for [`super::PlanSandbox`] (`CS-34`).

use oms_contracts::{CapabilitySpec, RelativeResourcePath, ResourceHandleId};

use crate::error::MiddlewareError;

/// Standard JSON argument keys carrying a filesystem target path.
pub(crate) const PATH_ARG_KEYS: &[&str] = &["path", "file_path", "target_path", "plan_path"];

/// Destructive verb tokens denied in any segment of a Write tool identifier or `op` value.
const DESTRUCTIVE_TOKENS: &[&str] = &[
    "delete", "remove", "rm", "rename", "move", "mv", "unlink", "truncate", "rmdir", "erase",
    "purge", "destroy",
];

/// Argument keys that indicate a rename, move, delete, unlink, or truncate operation.
const FORBIDDEN_WRITE_ARG_KEYS: &[&str] = &[
    "move",
    "mv",
    "destination",
    "dest",
    "to",
    "new_path",
    "target",
    "rename_to",
    "delete",
    "remove",
    "unlink",
    "truncate",
    "rmdir",
    "erase",
    "purge",
    "destroy",
];

/// Strict fail-closed allowlist of top-level argument keys permitted for confined Plan Mode
/// write invocations (`CS-34`). Unknown or multi-target keys (e.g. `files`, `paths`, `edits`,
/// `diff`, `patches`, `targets`, `operations`, `changes`) are rejected fail-closed.
const ALLOWED_WRITE_ARG_KEYS: &[&str] = &[
    "path",
    "file_path",
    "target_path",
    "plan_path",
    "root_handle",
    "patch",
    "content",
    "create_parents",
    "overwrite",
    "old_text",
    "new_text",
    "old_string",
    "new_string",
    "replace_all",
    "expected_hash",
    "file_hash",
    "encoding",
    "line_ending",
    "op",
];

/// Scalar text-only argument keys permitted alongside a confined plan path.
const SCALAR_STRING_ARG_KEYS: &[&str] = &[
    "content",
    "old_text",
    "new_text",
    "old_string",
    "new_string",
    "expected_hash",
    "file_hash",
    "encoding",
    "line_ending",
];

/// Scalar boolean-only argument keys permitted alongside a confined plan path.
const SCALAR_BOOL_ARG_KEYS: &[&str] = &["create_parents", "overwrite", "replace_all"];

/// Non-destructive `op` values explicitly permitted when an `op` argument is supplied.
const ALLOWED_WRITE_OPS: &[&str] = &[
    "write", "create", "update", "edit", "replace", "patch", "append",
];

/// Recognized non-destructive Hashline edit commands permitted inside a `[PATH#TAG]` section.
const ALLOWED_HASHLINE_COMMANDS: &[&str] =
    &["PUT", "REP", "REPLACE", "INS", "INSERT", "APP", "APPEND"];

/// Unambiguous long destructive verbs caught even in compound all-lowercase identifiers
/// (e.g. `deletefile`, `filedelete`, `unlinkfile`, `truncatefile`).
const UNAMBIGUOUS_DESTRUCTIVE_SUBSTRINGS: &[&str] = &[
    "delete", "remove", "rename", "unlink", "truncate", "rmdir", "destroy",
];

/// Returns `true` if `tool_id` contains any destructive verb token across separator boundaries
/// (`/`, `:`, `.`, `_`, `-`, whitespace, `@`, `#`) or `camelCase`/`PascalCase` word boundaries.
pub(crate) fn is_destructive_tool_id(tool_id: &str) -> bool {
    tokenize_identifier(tool_id).iter().any(|token| {
        DESTRUCTIVE_TOKENS.contains(&token.as_str())
            || UNAMBIGUOUS_DESTRUCTIVE_SUBSTRINGS
                .iter()
                .any(|verb| token.starts_with(verb) || token.ends_with(verb))
    })
}

/// Split an identifier into lowercase semantic words across separators and camelCase boundaries.
fn tokenize_identifier(raw: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    for segment in raw.split(['/', ':', '.', '_', '-', ' ', '\t', '@', '#']) {
        if segment.is_empty() {
            continue;
        }
        let chars: Vec<char> = segment.chars().collect();
        let mut current = String::new();
        for (idx, &ch) in chars.iter().enumerate() {
            let prev = idx.checked_sub(1).and_then(|pos| chars.get(pos)).copied();
            let next = idx.checked_add(1).and_then(|pos| chars.get(pos)).copied();
            let starts_new_word = ch.is_ascii_uppercase()
                && !current.is_empty()
                && (prev.is_some_and(|prev_ch| {
                    prev_ch.is_ascii_lowercase() || prev_ch.is_ascii_digit()
                }) || (prev.is_some_and(|prev_ch| prev_ch.is_ascii_uppercase())
                    && next.is_some_and(|next_ch| next_ch.is_ascii_lowercase())));
            if starts_new_word {
                tokens.push(current);
                current = String::new();
            }
            current.push(ch.to_ascii_lowercase());
        }
        if !current.is_empty() {
            tokens.push(current);
        }
    }
    tokens
}

/// Validate top-level write arguments fail-closed against forbidden keys, strict key allowlist,
/// scalar payload types, and permitted `op` values.
pub(crate) fn validate_write_arguments(
    args_obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), MiddlewareError> {
    for forbidden_key in FORBIDDEN_WRITE_ARG_KEYS {
        if let Some(value) = args_obj.get(*forbidden_key) {
            let harmless_null = matches!(value, serde_json::Value::Null);
            if !harmless_null {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: (*forbidden_key).to_owned(),
                    reason: format!(
                        "argument `{forbidden_key}` is forbidden in Plan Mode (renames/moves/deletes/truncates denied)"
                    ),
                });
            }
        }
    }

    for (key, value) in args_obj {
        if !ALLOWED_WRITE_ARG_KEYS.contains(&key.as_str()) {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: key.clone(),
                reason: format!(
                    "argument `{key}` is not allowed for confined Plan Mode writes (unknown or multi-target keys fail closed)"
                ),
            });
        }
        if SCALAR_STRING_ARG_KEYS.contains(&key.as_str())
            && !matches!(
                value,
                serde_json::Value::String(_) | serde_json::Value::Null
            )
        {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: key.clone(),
                reason: format!("argument `{key}` must be a string or null"),
            });
        }
        if SCALAR_BOOL_ARG_KEYS.contains(&key.as_str())
            && !matches!(value, serde_json::Value::Bool(_) | serde_json::Value::Null)
        {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: key.clone(),
                reason: format!("argument `{key}` must be a boolean or null"),
            });
        }
    }

    if let Some(op_val) = args_obj.get("op") {
        match op_val {
            serde_json::Value::Null => {}
            serde_json::Value::String(op_str) => {
                let op_lower = op_str.trim().to_ascii_lowercase();
                if is_destructive_tool_id(&op_lower) {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: op_str.clone(),
                        reason: format!("operation `{op_str}` is forbidden in Plan Mode"),
                    });
                }
                if !ALLOWED_WRITE_OPS.contains(&op_lower.as_str()) {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: op_str.clone(),
                        reason: format!(
                            "unrecognized write operation `{op_str}` is denied fail-closed in Plan Mode"
                        ),
                    });
                }
            }
            _ => {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: "op".to_owned(),
                    reason: "argument `op` must be a string".to_owned(),
                });
            }
        }
    }

    Ok(())
}

/// Verify that all capabilities granted to a Plan Mode write invocation are confined strictly
/// to read-only capabilities or an exact-file `FsWrite` targeting `(sandbox_root_handle, relative_path)`.
pub(super) fn verify_granted_capabilities(
    sandbox_root_handle: &ResourceHandleId,
    relative_path: &RelativeResourcePath,
    capabilities: &[CapabilitySpec],
) -> Result<(), MiddlewareError> {
    for capability in capabilities {
        match capability {
            CapabilitySpec::FsRead { .. }
            | CapabilitySpec::SessionRead { .. }
            | CapabilitySpec::ArtifactRead { .. } => {}
            CapabilitySpec::FsWrite {
                root_handle,
                subpath,
                ..
            } => {
                if root_handle != sandbox_root_handle {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: root_handle.to_string(),
                        reason: format!(
                            "FsWrite capability targets `{root_handle}`, not plan sandbox `{sandbox_root_handle}`"
                        ),
                    });
                }
                if subpath.as_ref() != Some(relative_path) {
                    let actual = subpath
                        .as_ref()
                        .map_or_else(|| "<entire root>".to_owned(), ToString::to_string);
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: actual,
                        reason: format!(
                            "FsWrite capability must be narrowed to exact file `{relative_path}`"
                        ),
                    });
                }
            }
            CapabilitySpec::SessionAppend { .. }
            | CapabilitySpec::ProcessSpawn { .. }
            | CapabilitySpec::NetworkConnect { .. }
            | CapabilitySpec::SecretUse { .. }
            | CapabilitySpec::Delegate { .. } => {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: format!("{capability:?}"),
                    reason: "non-sandbox capability is forbidden in Plan Mode".to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// Strictly parse a `Hashline` patch script (`[PATH#TAG]` + non-destructive edit commands + `+`
/// payload lines) and extract every target path.
///
/// Fails closed (`CS-34`) on:
/// - bare carriage-return (`\r` not immediately followed by `\n`) line breaks, which OMS's
///   Hashline normalizer converts into `\n` and could otherwise smuggle directives inside `+`
///   payload lines or header tags;
/// - disallowed control characters (`NUL`, `VT`, `FF`, C0/C1 controls other than `\t`/`\n`/`\r\n`)
///   and Unicode line/paragraph separators (`U+2028`, `U+2029`);
/// - malformed `[PATH#TAG]` headers or invalid `#TAG` suffixes (empty, whitespace, control
///   characters, or non-identifier characters);
/// - `REM`, `MV`, and any other destructive patch commands;
/// - `apply_patch`-style `*** ...` directives (`*** Begin Patch`, `*** End Patch`,
///   `*** Delete File:`, `*** Update File:`, `*** Add File:`, `*** Move to:`, `*** Abort`);
/// - unified diff headers (`---`, `+++`, `diff --git`, `@@`);
/// - payload lines outside a valid section/edit command;
/// - any unrecognized non-`+` directive line.
pub(crate) fn extract_hashline_patch_targets(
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
    let mut in_section = false;
    let mut in_payload = false;

    for raw_line in patch_text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.starts_with('+') {
            if !in_payload {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: line.to_owned(),
                    reason: "unexpected `+` payload line outside a Hashline edit command"
                        .to_owned(),
                });
            }
            continue;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            in_payload = false;
            continue;
        }

        if let Some(after_open) = trimmed.strip_prefix('[') {
            let Some(inside) = after_open.strip_suffix(']') else {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: trimmed.to_owned(),
                    reason: "malformed section header in patch".to_owned(),
                });
            };
            if inside.contains('[') || inside.contains(']') {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: trimmed.to_owned(),
                    reason: "malformed nested brackets in patch section header".to_owned(),
                });
            }
            let raw_path = match inside.rsplit_once('#') {
                Some((path_part, tag)) => {
                    if !is_valid_hashline_tag(tag) {
                        return Err(MiddlewareError::PlanSandboxViolation {
                            target: trimmed.to_owned(),
                            reason: "invalid `#TAG` suffix in patch section header (must be non-empty ASCII alphanumeric, `_`, or `-` with no whitespace or control characters)".to_owned(),
                        });
                    }
                    path_part
                }
                None => inside,
            };
            let unquoted = raw_path
                .strip_prefix('"')
                .and_then(|rest| rest.strip_suffix('"'))
                .unwrap_or(raw_path);
            if unquoted.is_empty() {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: trimmed.to_owned(),
                    reason: "empty target path in patch section header".to_owned(),
                });
            }
            targets.push(unquoted.to_owned());
            in_section = true;
            in_payload = false;
            continue;
        }

        if trimmed.starts_with("***") {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: trimmed.to_owned(),
                reason: "non-Hashline `***` patch directives are forbidden in Plan Mode".to_owned(),
            });
        }

        let upper_head = trimmed
            .split(|ch: char| ch.is_whitespace() || ch == ':')
            .next()
            .map(str::to_ascii_uppercase);
        if matches!(
            upper_head.as_deref(),
            Some(
                "REM"
                    | "MV"
                    | "RM"
                    | "DELETE"
                    | "REMOVE"
                    | "RENAME"
                    | "MOVE"
                    | "UNLINK"
                    | "TRUNCATE"
            )
        ) {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: trimmed.to_owned(),
                reason:
                    "destructive patch operations (REM/MV/delete/rename) are forbidden in Plan Mode"
                        .to_owned(),
            });
        }

        if in_section && is_valid_hashline_edit_command(trimmed, upper_head.as_deref()) {
            in_payload = true;
            continue;
        }

        return Err(MiddlewareError::PlanSandboxViolation {
            target: trimmed.to_owned(),
            reason: "unrecognized patch directive rejected fail-closed in Plan Mode".to_owned(),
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

fn is_valid_hashline_edit_command(trimmed: &str, upper_head: Option<&str>) -> bool {
    let Some(verb) = upper_head else {
        return false;
    };
    if !ALLOWED_HASHLINE_COMMANDS.contains(&verb) {
        return false;
    }
    if !trimmed.ends_with(':') {
        return false;
    }
    let Some(rest) = trimmed.get(verb.len()..) else {
        return false;
    };
    // Must be `VERB:` or `VERB <anchor>:` with only anchor characters (no path separators or quotes).
    let valid_delim = rest.starts_with(':') || rest.starts_with(' ') || rest.starts_with('\t');
    valid_delim
        && rest.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b':' | b'<' | b'>' | b'.' | b',' | b'-' | b' ' | b'\t' | b'_'
                )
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

/// Validates a `[PATH#TAG]` suffix fail-closed: non-empty ASCII alphanumeric, `_`, or `-`
/// (rejecting empty tags, whitespace, control characters, quotes, and path/directive delimiters).
fn is_valid_hashline_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}
