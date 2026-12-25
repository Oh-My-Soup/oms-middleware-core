//! Fail-closed allow-list validation for confined Plan Mode write invocations (`CS-34`).

use oms_contracts::{CapabilitySpec, RelativeResourcePath, ResourceHandleId};

use crate::error::MiddlewareError;

/// Allowed top-level argument keys for `write_file` invocations.
const WRITE_FILE_ALLOWED_KEYS: &[&str] = &[
    "root_handle",
    "path",
    "content",
    "create_parents",
    "overwrite",
];

/// Allowed top-level argument keys for Hashline `edit` invocations.
const EDIT_ALLOWED_KEYS: &[&str] = &["root_handle", "patch"];

/// Validate write tool identity and top-level arguments strictly against the `write_file` or
/// `edit` allow-lists.
///
/// Accepts ONLY:
/// - `tool_id == "write_file"` with `path` (and keys subset of `WRITE_FILE_ALLOWED_KEYS`);
/// - `tool_id == "edit"` with `patch` (and keys subset of `EDIT_ALLOWED_KEYS`).
///
/// Any other write tool name (including `clear_file`, `wipe`, `chmod`, `delete_file`, etc.),
/// cross-tool argument mismatch, unknown key, or mistyped scalar fails closed.
pub(super) fn validate_write_tool_and_arguments(
    tool_id: &str,
    args_obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), MiddlewareError> {
    let allowed_keys = match tool_id {
        "write_file" => {
            if !args_obj.contains_key("path") {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: "path".to_owned(),
                    reason: "`write_file` arguments must include `path`".to_owned(),
                });
            }
            WRITE_FILE_ALLOWED_KEYS
        }
        "edit" => {
            if !args_obj.contains_key("patch") {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: "patch".to_owned(),
                    reason: "`edit` arguments must include `patch`".to_owned(),
                });
            }
            EDIT_ALLOWED_KEYS
        }
        other => {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: other.to_owned(),
                reason: format!(
                    "tool `{other}` is not allowed for confined Plan Mode writes (only `write_file` and `edit` are permitted)"
                ),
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
