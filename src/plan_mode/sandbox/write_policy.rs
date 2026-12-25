//! Fail-closed allow-list validation for confined Plan Mode write invocations (`CS-34`).

use oms_contracts::{CapabilitySpec, RelativeResourcePath, ResourceHandleId};

use crate::error::MiddlewareError;

/// Allowed top-level argument keys for `write_file` / `write` invocations.
const WRITE_FILE_ALLOWED_KEYS: &[&str] = &[
    "root_handle",
    "path",
    "content",
    "create_parents",
    "overwrite",
];

/// Allowed top-level argument keys for Hashline `edit` invocations.
const EDIT_ALLOWED_KEYS: &[&str] = &["root_handle", "patch"];

/// Destructive verb tokens denied in any segment of a Write tool identifier.
const DESTRUCTIVE_TOKENS: &[&str] = &[
    "delete", "remove", "rm", "rename", "move", "mv", "unlink", "truncate", "rmdir", "erase",
    "purge", "destroy",
];

/// Unambiguous long destructive verbs caught even in compound all-lowercase identifiers
/// (e.g. `deletefile`, `filedelete`, `unlinkfile`, `truncatefile`).
const UNAMBIGUOUS_DESTRUCTIVE_SUBSTRINGS: &[&str] = &[
    "delete", "remove", "rename", "unlink", "truncate", "rmdir", "destroy",
];

/// Returns `true` if `tool_id` contains any destructive verb token across separator boundaries
/// (`/`, `:`, `.`, `_`, `-`, whitespace, `@`, `#`) or `camelCase`/`PascalCase` word boundaries.
pub(super) fn is_destructive_tool_id(tool_id: &str) -> bool {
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

/// Validate top-level write arguments strictly against the `write_file` or `edit` allow-lists.
///
/// Accepts ONLY:
/// - `write_file` shape: keys subset of `["root_handle", "path", "content", "create_parents", "overwrite"]`;
/// - `edit` shape: keys subset of `["root_handle", "patch"]`.
///
/// Any unknown key, destructive/multi-target key, mixed `path` + `patch`, or mistyped scalar
/// fails closed.
pub(super) fn validate_write_arguments(
    args_obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), MiddlewareError> {
    let has_file_target = args_obj.contains_key("path");
    let has_hashline_patch = args_obj.contains_key("patch");
    let allowed_keys = match (has_file_target, has_hashline_patch) {
        (true, false) => WRITE_FILE_ALLOWED_KEYS,
        (false, true) => EDIT_ALLOWED_KEYS,
        (true, true) => {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: "patch".to_owned(),
                reason: "write arguments must not combine `path` and `patch` in one invocation"
                    .to_owned(),
            });
        }
        (false, false) => {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: "arguments".to_owned(),
                reason: "write arguments must include `path` (write_file) or `patch` (edit)"
                    .to_owned(),
            });
        }
    };

    for (key, value) in args_obj {
        if !allowed_keys.contains(&key.as_str()) {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: key.clone(),
                reason: format!(
                    "argument `{key}` is not allowed for confined Plan Mode writes (unknown or unsupported keys fail closed)"
                ),
            });
        }

        match key.as_str() {
            "root_handle" | "path" | "patch" => match value {
                serde_json::Value::String(_) => {}
                serde_json::Value::Null
                | serde_json::Value::Bool(_)
                | serde_json::Value::Number(_)
                | serde_json::Value::Array(_)
                | serde_json::Value::Object(_) => {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: key.clone(),
                        reason: format!("argument `{key}` must be a string"),
                    });
                }
            },
            "content" => match value {
                serde_json::Value::String(_) | serde_json::Value::Null => {}
                serde_json::Value::Bool(_)
                | serde_json::Value::Number(_)
                | serde_json::Value::Array(_)
                | serde_json::Value::Object(_) => {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: key.clone(),
                        reason: "argument `content` must be a string or null".to_owned(),
                    });
                }
            },
            "create_parents" | "overwrite" => match value {
                serde_json::Value::Bool(_) | serde_json::Value::Null => {}
                serde_json::Value::Number(_)
                | serde_json::Value::String(_)
                | serde_json::Value::Array(_)
                | serde_json::Value::Object(_) => {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: key.clone(),
                        reason: format!("argument `{key}` must be a boolean or null"),
                    });
                }
            },
            _ => {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: key.clone(),
                    reason: format!(
                        "argument `{key}` is not allowed for confined Plan Mode writes"
                    ),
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
