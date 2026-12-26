//! Session-local writable plan sandbox path resolution and exact-file write confinement.
//!
//! Guarantees that while in Plan Mode (`PlanModeState::Planning`), the workspace root remains
//! strictly read-only while permitting non-destructive writes **only** to the exact active
//! session plan filename `<slug>-plan.md` paired with the sandbox `root_handle`. Internal
//! `local://` URIs, absolute paths, sibling files, subdirectories, traversal paths, leaf
//! symlinks, renames, deletes, multi-target arguments, and workspace paths all fail closed.

pub(crate) mod disk;
pub(crate) mod hashline;
pub(crate) mod write_policy;

use std::{
    ffi::OsStr,
    path::{Component, Path, PathBuf},
};

use oms_contracts::{RelativeResourcePath, ResourceHandleId, ToolInvocation};
use serde::Serialize;

use self::{
    disk::{
        canonicalize_dir, ensure_distinct_from_workspace, has_dot_or_parent_segment,
        open_sandbox_dir, validate_session_plan_dir, validate_workspace_root,
        verify_plan_file_not_symlink_under_dir,
    },
    hashline::extract_hashline_patch_targets,
    write_policy::{validate_write_tool_and_arguments, verify_granted_capabilities},
};
use crate::{error::MiddlewareError, plan_mode::slug::PlanSlug};

/// Default opaque resource handle scoping writes to the session-local plan sandbox directory.
///
/// Always distinct from `"workspace"` so workspace writes can never be conflated with the
/// session plan sandbox.
pub const DEFAULT_PLAN_SANDBOX_ROOT_HANDLE: &str = "plan-sandbox";

/// Confined session-local plan file location (`<slug>-plan.md` under `sandbox_root_handle`).
///
/// Always constructed with an explicit `workspace_root` check ensuring `session_plan_dir` is
/// strictly disjoint from the read-only workspace (`CS-34`). Deserialization is intentionally
/// omitted so unvalidated sandbox combinations cannot be constructed via serde.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PlanSandbox {
    slug: PlanSlug,
    local_url: String,
    relative_path: RelativeResourcePath,
    sandbox_root_handle: ResourceHandleId,
    session_plan_dir: PathBuf,
    resolved_file_path: PathBuf,
}

impl PlanSandbox {
    /// Construct a confined [`PlanSandbox`] for `<slug>-plan.md` inside `session_plan_dir`,
    /// enforcing that `session_plan_dir` is strictly disjoint from `workspace_root` (neither
    /// equal to, enclosing, nor located inside `workspace_root`, including through symlinks or
    /// cross-platform path aliases).
    ///
    /// Canonicalizes host-provided parent directories once at construction time so symlinked
    /// system parents (such as `/home -> /var/home` or `/var -> /private/var`) and execute-only
    /// parent directories work cleanly while rejecting symlinks at `session_plan_dir` itself or
    /// at the active plan file.
    pub fn new(
        session_plan_dir: impl Into<PathBuf>,
        workspace_root: &Path,
        slug: PlanSlug,
        sandbox_root_handle: ResourceHandleId,
    ) -> Result<Self, MiddlewareError> {
        let dir = session_plan_dir.into();
        validate_sandbox_root_handle(&sandbox_root_handle)?;
        validate_session_plan_dir(&dir)?;
        validate_workspace_root(workspace_root)?;
        let canonical_dir = ensure_distinct_from_workspace(&dir, workspace_root)?;

        let file_name = slug.plan_file_name();
        let relative_path = RelativeResourcePath::parse(&file_name)
            .map_err(|err| MiddlewareError::InvalidConstraint(err.to_string()))?;
        let local_url = slug.local_url();
        let resolved_file_path = canonical_dir.join(relative_path.as_str());

        Ok(Self {
            slug,
            local_url,
            relative_path,
            sandbox_root_handle,
            session_plan_dir: canonical_dir,
            resolved_file_path,
        })
    }

    /// Construct a workspace-confined [`PlanSandbox`] using [`DEFAULT_PLAN_SANDBOX_ROOT_HANDLE`].
    pub fn with_default_handle(
        session_plan_dir: impl Into<PathBuf>,
        workspace_root: &Path,
        slug: PlanSlug,
    ) -> Result<Self, MiddlewareError> {
        let handle = ResourceHandleId::new(DEFAULT_PLAN_SANDBOX_ROOT_HANDLE)
            .map_err(|err| MiddlewareError::InvalidConstraint(err.to_string()))?;
        Self::new(session_plan_dir, workspace_root, slug, handle)
    }

    /// Validated [`PlanSlug`] identifying this plan artifact.
    pub const fn slug(&self) -> &PlanSlug {
        &self.slug
    }

    /// Canonical `local://<slug>-plan.md` reference URL for read-path matching and metadata.
    pub fn local_url(&self) -> &str {
        &self.local_url
    }

    /// Exact filename `<slug>-plan.md` inside the session plan directory.
    pub fn file_name(&self) -> &str {
        self.relative_path.as_str()
    }

    /// Single-segment [`RelativeResourcePath`] for `<slug>-plan.md`.
    pub const fn relative_path(&self) -> &RelativeResourcePath {
        &self.relative_path
    }

    /// Opaque [`ResourceHandleId`] bound to the session plan directory.
    pub const fn sandbox_root_handle(&self) -> &ResourceHandleId {
        &self.sandbox_root_handle
    }

    /// Canonical confined session plan directory path.
    pub fn session_plan_dir(&self) -> &Path {
        &self.session_plan_dir
    }

    /// Resolved exact file path `<session_plan_dir>/<slug>-plan.md`.
    pub fn resolved_file_path(&self) -> &Path {
        &self.resolved_file_path
    }

    /// Verify that `raw_target` paired with `root_handle` strictly addresses ONLY
    /// `<slug>-plan.md` under `self.sandbox_root_handle`.
    ///
    /// Both `write_file` and `edit` require a relative filename paired with the sandbox
    /// `root_handle` and refuse internal `local://` URIs and absolute filesystem paths.
    /// Everything other than exact `<slug>-plan.md` + `Some(self.sandbox_root_handle)` fails
    /// closed with [`MiddlewareError::PlanSandboxViolation`].
    pub fn resolve_writable_target(
        &self,
        raw_target: &str,
        root_handle: Option<&ResourceHandleId>,
    ) -> Result<PathBuf, MiddlewareError> {
        if raw_target.is_empty() {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: "target path must not be empty".to_owned(),
            });
        }
        if raw_target.trim() != raw_target {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: "target path must not contain leading or trailing whitespace".to_owned(),
            });
        }
        if raw_target
            .bytes()
            .any(|byte| byte == 0 || byte < 0x20 || byte == 0x7f)
        {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: "target path must not contain NUL or control characters".to_owned(),
            });
        }
        let Some(handle) = root_handle else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: format!(
                    "missing `root_handle`: Plan Mode writes require `root_handle: \"{}\"` and path `{}`",
                    self.sandbox_root_handle, self.relative_path
                ),
            });
        };
        if handle != &self.sandbox_root_handle {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: format!(
                    "root_handle `{handle}` is read-only in Plan Mode (only `{}` is writable for `{}`)",
                    self.sandbox_root_handle, self.relative_path
                ),
            });
        }
        if raw_target.contains("://") || raw_target.starts_with("local:/") {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: format!(
                    "URI targets are rejected for writes; use `{}` with `root_handle` `{}`",
                    self.relative_path, self.sandbox_root_handle
                ),
            });
        }
        if Path::new(raw_target).is_absolute()
            || raw_target.starts_with('/')
            || raw_target.starts_with('\\')
        {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: format!(
                    "absolute paths are rejected for writes; use `{}` with `root_handle` `{}`",
                    self.relative_path, self.sandbox_root_handle
                ),
            });
        }

        let parsed = RelativeResourcePath::parse(raw_target).map_err(|err| {
            MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: err.to_string(),
            }
        })?;
        if parsed != self.relative_path {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: format!(
                    "only exact sandbox file `{}` is writable in Plan Mode",
                    self.relative_path
                ),
            });
        }

        self.resolve_checked_sandbox_target(raw_target)
    }

    /// Perform strict on-disk confinement verification when `session_plan_dir` exists on disk.
    ///
    /// Opens `session_plan_dir` via [`oms_platform_fs_safe::ConfinedRoot`], confirms `candidate`
    /// has zero `.`/`..` segments and resides directly inside the canonical `session_plan_dir`
    /// with exact filename `<slug>-plan.md`, and rejects any live or dangling symlink or
    /// non-regular file at `candidate`.
    pub fn verify_on_disk_confinement(&self, candidate: &Path) -> Result<PathBuf, MiddlewareError> {
        let target_display = candidate.display().to_string();
        if candidate.to_str().is_some_and(has_dot_or_parent_segment)
            || candidate
                .components()
                .any(|comp| matches!(comp, Component::ParentDir | Component::CurDir))
        {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason: "traversal segments (`.` or `..`) are forbidden".to_owned(),
            });
        }
        if candidate.file_name() != Some(OsStr::new(self.relative_path.as_str())) {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason: format!(
                    "filename must match exact active plan file `{}`",
                    self.relative_path
                ),
            });
        }

        let Some(confined_dir) = open_sandbox_dir(&self.session_plan_dir, &target_display, false)?
        else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason: "session plan directory does not exist".to_owned(),
            });
        };
        let canonical_dir = canonicalize_dir(
            &self.session_plan_dir,
            &target_display,
            "session plan directory",
        )?;
        if canonical_dir != self.session_plan_dir {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason: "session plan directory canonical path drifted from confined sandbox root"
                    .to_owned(),
            });
        }

        let Some(parent) = candidate.parent() else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason: "candidate path has no parent directory".to_owned(),
            });
        };
        if parent != canonical_dir {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason:
                    "candidate parent escapes or does not match canonical session plan directory"
                        .to_owned(),
            });
        }

        verify_plan_file_not_symlink_under_dir(
            &confined_dir,
            self.relative_path.as_str(),
            &target_display,
        )?;

        Ok(canonical_dir.join(self.relative_path.as_str()))
    }

    /// Evaluate whether a `SchedulingClass::Write` [`ToolInvocation`] strictly targets ONLY this
    /// exact active session plan file (`<slug>-plan.md` with `root_handle == sandbox_root_handle`)
    /// with non-destructive semantics and confined capabilities.
    ///
    /// Returns the canonical resolved [`PathBuf`] for the active plan file (never leaking
    /// Windows `\\?\` prefixes).
    pub fn permits_write_invocation(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<PathBuf, MiddlewareError> {
        verify_granted_capabilities(
            &self.sandbox_root_handle,
            &self.relative_path,
            &invocation.granted_capabilities,
        )?;

        let Some(args_obj) = invocation.arguments_json.as_object() else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: invocation.tool_id.clone(),
                reason: "write tool arguments must be a JSON object specifying the exact plan file"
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
                if parsed != self.sandbox_root_handle {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: raw.clone(),
                        reason: format!(
                            "root_handle `{parsed}` is read-only in Plan Mode (only `{}` is writable)",
                            self.sandbox_root_handle
                        ),
                    });
                }
                parsed
            }
            None => {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: "root_handle".to_owned(),
                    reason: format!(
                        "missing `root_handle`: Plan Mode writes require `root_handle: \"{}\"` and path `{}`",
                        self.sandbox_root_handle, self.relative_path
                    ),
                });
            }
            Some(
                serde_json::Value::Null
                | serde_json::Value::Bool(_)
                | serde_json::Value::Number(_)
                | serde_json::Value::Array(_)
                | serde_json::Value::Object(_),
            ) => {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: "root_handle".to_owned(),
                    reason: "argument `root_handle` must be a string".to_owned(),
                });
            }
        };

        let mut resolved_any: Option<PathBuf> = None;

        if let Some(raw_val) = args_obj.get("path") {
            let Some(raw_path) = raw_val.as_str() else {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: "path".to_owned(),
                    reason: "argument `path` must be a string".to_owned(),
                });
            };
            let resolved = self.resolve_writable_target(raw_path, Some(&arg_root_handle))?;
            resolved_any = Some(resolved);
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
                let resolved = self.resolve_writable_target(&target, Some(&arg_root_handle))?;
                resolved_any = Some(resolved);
            }
        }

        resolved_any.ok_or_else(|| MiddlewareError::PlanSandboxViolation {
            target: invocation.tool_id.clone(),
            reason: format!(
                "write tool `{}` did not declare a confined target matching `{}` with `root_handle` `{}`",
                invocation.tool_id, self.relative_path, self.sandbox_root_handle
            ),
        })
    }

    fn resolve_checked_sandbox_target(&self, raw_target: &str) -> Result<PathBuf, MiddlewareError> {
        let Some(confined_dir) = open_sandbox_dir(&self.session_plan_dir, raw_target, true)? else {
            return Ok(self.resolved_file_path.clone());
        };
        let canonical_dir =
            canonicalize_dir(&self.session_plan_dir, raw_target, "session plan directory")?;
        if canonical_dir != self.session_plan_dir {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: "session plan directory canonical path drifted from confined sandbox root"
                    .to_owned(),
            });
        }
        verify_plan_file_not_symlink_under_dir(
            &confined_dir,
            self.relative_path.as_str(),
            raw_target,
        )?;
        Ok(canonical_dir.join(self.relative_path.as_str()))
    }
}

fn validate_sandbox_root_handle(handle: &ResourceHandleId) -> Result<(), MiddlewareError> {
    if handle.as_str().eq_ignore_ascii_case("workspace") {
        return Err(MiddlewareError::InvalidConstraint(
            "plan sandbox root_handle must be distinct from the read-only `workspace` handle"
                .to_owned(),
        ));
    }
    Ok(())
}
