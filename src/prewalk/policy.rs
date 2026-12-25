//! Fail-closed armed plan-write confinement and R16 trusted handoff approval verification
//! for [`crate::PrewalkController`] (`R13`, `R16`, `CS-34`, `CS-85`).

use std::{
    ffi::OsStr,
    path::{Component, Path},
};

use oms_contracts::{
    ApprovalDecision, ApprovalRequest, ApprovalSeverity, ArtifactDigest, AuthorizationBinding,
    BranchId, CapabilitySpec, ContentDigest, ExecutionContextScope, LogicalCallId,
    RelativeResourcePath, ResourceHandleId, SessionId, SpeculationClass,
};
use oms_platform_fs_safe::{ConfinedRoot, FsSafeError};
#[cfg(target_os = "macos")]
use oms_platform_user::canonicalize;

use crate::{
    error::MiddlewareError,
    plan_mode::{
        DEFAULT_PLAN_SANDBOX_ROOT_HANDLE, LOCAL_PLAN_SCHEME, PlanApprovalEpochs,
        plan_sandbox_disk::verify_plan_file_not_symlink_under_dir,
        plan_sandbox_hashline::extract_hashline_patch_targets,
        plan_write_policy::validate_write_tool_and_arguments,
    },
    prewalk::PrewalkArtifact,
};

/// Logical tool identifier recorded on R16 prewalk handoff approval [`AuthorizationBinding`]s.
pub const PREWALK_APPROVAL_TOOL_ID: &str = "oms/prewalk/approve";

/// Verify whether a `SchedulingClass::Write` invocation during [`crate::PrewalkPhase::Armed`]
/// strictly targets ONLY `allowed_plan_write_path` within the bound `(session_id, branch_id)`
/// and pinned plan sandbox root handle, enforcing the same fail-closed safeguards as
/// [`crate::PlanSandbox`]:
/// - session/branch ownership check;
/// - pinned sandbox root handle distinct from `"workspace"` (defaults to `"plan-sandbox"`);
/// - destructive tool denial (`delete_file`, `fs_remove`, `fs_rename`, etc.);
/// - `granted_capabilities` confinement (every `FsWrite` pinned to `sandbox_root_handle` and
///   exact `expected_subpath`; no `SessionAppend`/`ProcessSpawn`/`NetworkConnect`/`SecretUse`/
///   `Delegate`);
/// - strict top-level argument key allowlist (rejecting extra/unknown/multi-target/forbidden keys);
/// - strict `args.root_handle` pinning to `sandbox_root_handle` across all path forms;
/// - strict Hashline `[PATH#TAG]` patch verification rejecting smuggling and destructive commands.
pub(super) fn permits_armed_plan_write(
    allowed_plan_write_path: &str,
    allowed_plan_root_handle: Option<&ResourceHandleId>,
    armed_session_id: SessionId,
    armed_branch_id: BranchId,
    invocation: &oms_contracts::ToolInvocation,
) -> Result<(), MiddlewareError> {
    if invocation.session_id != armed_session_id || invocation.branch_id != armed_branch_id {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: invocation.tool_id.clone(),
            reason:
                "prewalk plan write denied: invocation session/branch does not match armed prewalk session"
                    .to_owned(),
        });
    }

    let sandbox_root_handle = resolve_prewalk_sandbox_root_handle(allowed_plan_root_handle)?;
    let expected_subpath = validate_allowed_plan_path(allowed_plan_write_path)?;

    verify_prewalk_granted_capabilities(
        &sandbox_root_handle,
        &expected_subpath,
        &invocation.granted_capabilities,
    )?;

    let Some(args_obj) = invocation.arguments_json.as_object() else {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: invocation.tool_id.clone(),
            reason:
                "write tool arguments must be a JSON object targeting the exact allowed plan file"
                    .to_owned(),
        });
    };

    validate_write_tool_and_arguments(&invocation.tool_id, args_obj)?;

    let arg_root_handle = match args_obj.get("root_handle") {
        Some(serde_json::Value::String(raw)) => {
            let parsed = ResourceHandleId::new(raw.clone()).map_err(|err| {
                MiddlewareError::PlanSandboxViolation {
                    target: raw.clone(),
                    reason: err.to_string(),
                }
            })?;
            if parsed != sandbox_root_handle {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: raw.clone(),
                    reason: format!(
                        "root_handle `{parsed}` is read-only during Prewalk planning (only `{sandbox_root_handle}` is writable)"
                    ),
                });
            }
            Some(parsed)
        }
        Some(serde_json::Value::Null) | None => None,
        Some(_) => {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: "root_handle".to_owned(),
                reason: "argument `root_handle` must be a string".to_owned(),
            });
        }
    };

    let mut verified_any = false;

    if let Some(raw_val) = args_obj.get("path") {
        let Some(raw_path) = raw_val.as_str() else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: "path".to_owned(),
                reason: "argument `path` must be a string".to_owned(),
            });
        };
        verify_target_matches_allowed(
            raw_path,
            allowed_plan_write_path,
            &sandbox_root_handle,
            arg_root_handle.as_ref(),
        )?;
        verified_any = true;
    }

    if let Some(patch_val) = args_obj.get("patch") {
        let Some(patch_text) = patch_val.as_str() else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: "patch".to_owned(),
                reason: "argument `patch` must be a string".to_owned(),
            });
        };
        let patch_targets = extract_hashline_patch_targets(patch_text)?;
        for target in patch_targets {
            verify_target_matches_allowed(
                &target,
                allowed_plan_write_path,
                &sandbox_root_handle,
                arg_root_handle.as_ref(),
            )?;
            verified_any = true;
        }
    }

    if !verified_any {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: invocation.tool_id.clone(),
            reason: format!(
                "write tool `{}` did not declare a confined target matching `{allowed_plan_write_path}`",
                invocation.tool_id
            ),
        });
    }

    Ok(())
}

fn resolve_prewalk_sandbox_root_handle(
    configured: Option<&ResourceHandleId>,
) -> Result<ResourceHandleId, MiddlewareError> {
    let handle = match configured {
        Some(explicit) => explicit.clone(),
        None => ResourceHandleId::new(DEFAULT_PLAN_SANDBOX_ROOT_HANDLE).map_err(|err| {
            MiddlewareError::PlanSandboxViolation {
                target: DEFAULT_PLAN_SANDBOX_ROOT_HANDLE.to_owned(),
                reason: err.to_string(),
            }
        })?,
    };
    if handle.as_str().eq_ignore_ascii_case("workspace") {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: handle.to_string(),
            reason:
                "prewalk plan sandbox root_handle must be distinct from the read-only `workspace` handle"
                    .to_owned(),
        });
    }
    Ok(handle)
}

fn validate_allowed_plan_path(allowed: &str) -> Result<RelativeResourcePath, MiddlewareError> {
    if allowed.is_empty()
        || allowed.trim() != allowed
        || allowed
            .bytes()
            .any(|byte| byte == 0 || byte < 0x20 || byte == 0x7f)
        || allowed.ends_with('/')
        || allowed.ends_with('\\')
    {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: allowed.to_owned(),
            reason: "configured allowed_plan_write_path is malformed".to_owned(),
        });
    }

    if let Some(local_rest) = allowed.strip_prefix(LOCAL_PLAN_SCHEME) {
        if local_rest.contains('/')
            || local_rest.contains('\\')
            || local_rest.contains("..")
            || local_rest.contains(':')
        {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: allowed.to_owned(),
                reason: "configured local:// allowed_plan_write_path must be a single filename"
                    .to_owned(),
            });
        }
        return RelativeResourcePath::parse(local_rest).map_err(|err| {
            MiddlewareError::PlanSandboxViolation {
                target: allowed.to_owned(),
                reason: err.to_string(),
            }
        });
    }

    if allowed.contains("://") || has_dot_or_parent_segment(allowed) {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: allowed.to_owned(),
            reason:
                "configured allowed_plan_write_path must not use unsupported schemes or traversal"
                    .to_owned(),
        });
    }

    let candidate = Path::new(allowed);
    if candidate.is_absolute() {
        if !cfg!(windows) && allowed.contains('\\') {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: allowed.to_owned(),
                reason: "backslashes are forbidden in POSIX Prewalk plan paths".to_owned(),
            });
        }
        if candidate
            .components()
            .any(|comp| matches!(comp, Component::ParentDir | Component::CurDir))
        {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: allowed.to_owned(),
                reason: "configured absolute allowed_plan_write_path must not contain traversal segments"
                    .to_owned(),
            });
        }
        let file_name = candidate
            .file_name()
            .and_then(OsStr::to_str)
            .ok_or_else(|| MiddlewareError::PlanSandboxViolation {
                target: allowed.to_owned(),
                reason: "configured absolute allowed_plan_write_path must end in a valid filename"
                    .to_owned(),
            })?;
        RelativeResourcePath::parse(file_name).map_err(|err| {
            MiddlewareError::PlanSandboxViolation {
                target: allowed.to_owned(),
                reason: err.to_string(),
            }
        })
    } else {
        RelativeResourcePath::parse(allowed).map_err(|err| MiddlewareError::PlanSandboxViolation {
            target: allowed.to_owned(),
            reason: err.to_string(),
        })
    }
}

fn verify_prewalk_granted_capabilities(
    sandbox_root_handle: &ResourceHandleId,
    expected_subpath: &RelativeResourcePath,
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
                            "FsWrite capability targets `{root_handle}`, not prewalk plan sandbox `{sandbox_root_handle}`"
                        ),
                    });
                }
                if subpath.as_ref() != Some(expected_subpath) {
                    let actual = subpath
                        .as_ref()
                        .map_or_else(|| "<entire root>".to_owned(), ToString::to_string);
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: actual,
                        reason: format!(
                            "FsWrite capability must be narrowed to exact plan path `{expected_subpath}`"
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
                    reason: "non-sandbox capability is forbidden during Prewalk planning"
                        .to_owned(),
                });
            }
        }
    }
    Ok(())
}

fn verify_target_matches_allowed(
    raw_target: &str,
    allowed: &str,
    sandbox_root_handle: &ResourceHandleId,
    arg_root_handle: Option<&ResourceHandleId>,
) -> Result<(), MiddlewareError> {
    if raw_target.is_empty()
        || raw_target.trim() != raw_target
        || raw_target
            .bytes()
            .any(|byte| byte == 0 || byte < 0x20 || byte == 0x7f)
        || raw_target.ends_with('/')
        || raw_target.ends_with('\\')
        || has_dot_or_parent_segment(raw_target)
    {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: raw_target.to_owned(),
            reason: "target path contains invalid characters or traversal segments".to_owned(),
        });
    }

    if let Some(allowed_local_file) = allowed.strip_prefix(LOCAL_PLAN_SCHEME) {
        if raw_target == allowed {
            return Ok(());
        }
        if arg_root_handle == Some(sandbox_root_handle) && raw_target == allowed_local_file {
            return Ok(());
        }
        return Err(MiddlewareError::PlanSandboxViolation {
            target: raw_target.to_owned(),
            reason: format!(
                "only the exact active Prewalk plan file `{allowed}` is writable during Armed phase"
            ),
        });
    }

    let allowed_path = Path::new(allowed);
    if allowed_path.is_absolute() {
        if !cfg!(windows) && raw_target.contains('\\') {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: "backslashes are forbidden in POSIX Prewalk plan paths".to_owned(),
            });
        }
        if raw_target != allowed {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: format!(
                    "only the exact active Prewalk plan file `{allowed}` is writable during Armed phase"
                ),
            });
        }
        return verify_absolute_plan_path_on_disk(allowed_path, raw_target);
    }

    // Relative `allowed_plan_write_path` MUST explicitly pin `args.root_handle` to the confined
    // sandbox root handle: omitting `root_handle` defaults OMS file/edit tools to `"workspace"`,
    // which must remain strictly read-only throughout Prewalk planning.
    if arg_root_handle != Some(sandbox_root_handle) {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: raw_target.to_owned(),
            reason: format!(
                "relative Prewalk plan path `{allowed}` requires explicit root_handle `{sandbox_root_handle}` (omitted root_handle defaults to read-only `workspace`)"
            ),
        });
    }

    if raw_target == allowed {
        Ok(())
    } else {
        Err(MiddlewareError::PlanSandboxViolation {
            target: raw_target.to_owned(),
            reason: format!(
                "only the exact active Prewalk plan file `{allowed}` is writable during Armed phase"
            ),
        })
    }
}

/// Perform fail-closed on-disk ancestor and leaf symlink confinement checks for a configured
/// absolute `allowed_plan_write_path`, matching [`crate::PlanSandbox::resolve_writable_target`].
fn verify_absolute_plan_path_on_disk(
    allowed_path: &Path,
    raw_target: &str,
) -> Result<(), MiddlewareError> {
    let Some(parent) = allowed_path.parent() else {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: raw_target.to_owned(),
            reason: "configured absolute Prewalk plan path has no parent directory".to_owned(),
        });
    };
    let Some(file_name) = allowed_path.file_name().and_then(OsStr::to_str) else {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: raw_target.to_owned(),
            reason: "configured absolute Prewalk plan path has no valid UTF-8 filename".to_owned(),
        });
    };
    if let Some(confined_parent) = open_dir_rejecting_ancestor_symlinks(parent, raw_target, true)? {
        verify_plan_file_not_symlink_under_dir(&confined_parent, file_name, raw_target)?;
    }
    Ok(())
}

/// Open `dir` via [`ConfinedRoot::open`] while rejecting symlinks at `dir` or any non-root
/// ancestor (preserving trusted macOS `/var`, `/tmp`, `/etc` root symlinks).
fn open_dir_rejecting_ancestor_symlinks(
    dir: &Path,
    target_display: &str,
    allow_missing: bool,
) -> Result<Option<ConfinedRoot>, MiddlewareError> {
    let mut chain: Vec<&Path> = dir
        .ancestors()
        .filter(|anc| !anc.as_os_str().is_empty())
        .collect();
    chain.reverse();

    let Some((leaf_dir, strict_ancestors)) = chain.split_last() else {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: target_display.to_owned(),
            reason: "directory path has no inspectable components".to_owned(),
        });
    };

    for &ancestor in strict_ancestors {
        if ancestor.parent().is_none() {
            continue;
        }
        match ConfinedRoot::open(ancestor) {
            Ok(_opened) => {}
            Err(FsSafeError::SymlinkBlocked { .. }) if is_trusted_macos_root_symlink(ancestor) => {}
            Err(FsSafeError::NotFound { .. }) if allow_missing => return Ok(None),
            Err(err) => {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: target_display.to_owned(),
                    reason: format!(
                        "ancestor directory `{}` failed confinement check: {err}",
                        ancestor.display()
                    ),
                });
            }
        }
    }

    match ConfinedRoot::open(leaf_dir) {
        Ok(confined) => Ok(Some(confined)),
        Err(FsSafeError::SymlinkBlocked { .. }) if is_trusted_macos_root_symlink(leaf_dir) => {
            Err(MiddlewareError::PlanSandboxViolation {
                target: target_display.to_owned(),
                reason: "target directory must not itself be a symlink".to_owned(),
            })
        }
        Err(FsSafeError::NotFound { .. }) if allow_missing => Ok(None),
        Err(err) => Err(MiddlewareError::PlanSandboxViolation {
            target: target_display.to_owned(),
            reason: format!(
                "directory `{}` failed confinement check: {err}",
                leaf_dir.display()
            ),
        }),
    }
}

#[cfg(target_os = "macos")]
fn is_trusted_macos_root_symlink(path: &Path) -> bool {
    let expected = match path.to_str() {
        Some("/var") => Path::new("/private/var"),
        Some("/tmp") => Path::new("/private/tmp"),
        Some("/etc") => Path::new("/private/etc"),
        _ => return false,
    };
    canonicalize(path).is_ok_and(|resolved| resolved == expected)
}

#[cfg(not(target_os = "macos"))]
const fn is_trusted_macos_root_symlink(_path: &Path) -> bool {
    false
}

fn has_dot_or_parent_segment(raw: &str) -> bool {
    let without_scheme = raw.strip_prefix(LOCAL_PLAN_SCHEME).unwrap_or(raw);
    without_scheme
        .split(['/', '\\'])
        .any(|seg| seg == "." || seg == "..")
}

/// Construct the R16 [`AuthorizationBinding`] pinning a submitted Prewalk plan artifact's
/// exact [`ContentDigest`], `(session_id, branch_id)`, and live security epochs.
pub(super) fn build_prewalk_approval_binding(
    module_digest: ArtifactDigest,
    artifact: &PrewalkArtifact,
    session_id: SessionId,
    branch_id: BranchId,
    logical_call_id: LogicalCallId,
    epochs: PlanApprovalEpochs,
) -> AuthorizationBinding {
    AuthorizationBinding {
        module_digest,
        tool_id: PREWALK_APPROVAL_TOOL_ID.to_owned(),
        finalized_op_digest: artifact.content_digest.clone(),
        resolved_resource_ids: Vec::new(),
        logical_call_id,
        session_id,
        branch_id,
        lease_epoch: epochs.lease_epoch,
        policy_epoch: epochs.policy_epoch,
        capability_epoch: epochs.capability_epoch,
    }
}

/// Construct an R16 [`ApprovalRequest`] for delivery over [`oms_sdk::TrustedApprovalChannel`].
pub(super) fn build_prewalk_approval_request(
    proposal_id: &str,
    artifact: &PrewalkArtifact,
    session_id: SessionId,
    expected_binding: &AuthorizationBinding,
) -> ApprovalRequest {
    ApprovalRequest {
        approval_id: proposal_id.to_owned(),
        severity: ApprovalSeverity::Medium,
        summary: format!(
            "Approve Prewalk handoff for `{}` ({}) [{} step(s), sha256:{}]",
            artifact.title,
            artifact.plan_url,
            artifact.checklist_items.len(),
            artifact.content_digest.as_hex()
        ),
        requested_capabilities: vec![CapabilitySpec::SessionAppend {
            session_scope: Some(session_id),
        }],
        binding: expected_binding.clone(),
        speculation_class: SpeculationClass::None,
    }
}

/// Verify an R16 [`ApprovalDecision`] and expected [`ContentDigest`] fail-closed before
/// permitting `PlanReady -> HandedOff` under [`crate::PrewalkApprovalPolicy::RequireValidation`].
pub(super) fn verify_prewalk_approval_decision(
    expected_digest: &ContentDigest,
    artifact: &PrewalkArtifact,
    expected_binding: &AuthorizationBinding,
    session_id: SessionId,
    branch_id: BranchId,
    decision: &ApprovalDecision,
    live_epochs: PlanApprovalEpochs,
) -> Result<(), MiddlewareError> {
    if &artifact.content_digest != expected_digest {
        return Err(MiddlewareError::PlanApprovalRejected {
            reason:
                "prewalk plan digest mismatch: plan artifact changed before handoff approval (TOCTOU rejected)"
                    .to_owned(),
        });
    }

    let binding = match decision {
        ApprovalDecision::ApprovedOnce { binding, .. } => binding,
        ApprovalDecision::ApprovedForScope { binding, scope, .. } => {
            match scope {
                ExecutionContextScope::Session {
                    session_id: scope_session,
                    branch_id: scope_branch,
                } => {
                    if *scope_session != session_id || *scope_branch != branch_id {
                        return Err(MiddlewareError::PlanApprovalRejected {
                            reason:
                                "ApprovedForScope session/branch does not match pending prewalk plan"
                                    .to_owned(),
                        });
                    }
                }
                ExecutionContextScope::UserGlobal
                | ExecutionContextScope::Profile { .. }
                | ExecutionContextScope::Project { .. } => {
                    return Err(MiddlewareError::PlanApprovalRejected {
                        reason: format!(
                            "ApprovedForScope for prewalk handoff requires exact Session scope, got `{}`",
                            scope.scope_key()
                        ),
                    });
                }
            }
            binding
        }
        ApprovalDecision::Denied { reason, .. } => {
            return Err(MiddlewareError::PlanApprovalRejected {
                reason: format!("trusted approval channel denied prewalk handoff: {reason}"),
            });
        }
    };

    if binding != expected_binding {
        return Err(MiddlewareError::PlanApprovalRejected {
            reason:
                "prewalk approval binding does not match pending plan digest, identity, or epochs"
                    .to_owned(),
        });
    }
    if binding.finalized_op_digest != artifact.content_digest {
        return Err(MiddlewareError::PlanApprovalRejected {
            reason: "prewalk approval finalized_op_digest does not match plan content digest"
                .to_owned(),
        });
    }
    if binding.session_id != session_id || binding.branch_id != branch_id {
        return Err(MiddlewareError::PlanApprovalRejected {
            reason: "prewalk approval binding session/branch does not match pending plan"
                .to_owned(),
        });
    }
    if binding.lease_epoch != live_epochs.lease_epoch
        || binding.policy_epoch != live_epochs.policy_epoch
        || binding.capability_epoch != live_epochs.capability_epoch
    {
        return Err(MiddlewareError::PlanApprovalRejected {
            reason: "prewalk approval binding epochs are stale relative to live security epochs"
                .to_owned(),
        });
    }

    Ok(())
}
