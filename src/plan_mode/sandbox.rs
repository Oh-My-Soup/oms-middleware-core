//! Session-local writable plan sandbox path resolution and exact-file write confinement
//! (`local://<slug>-plan.md`).
//!
//! Guarantees that while in Plan Mode (`PlanModeState::Planning`), the workspace root remains
//! strictly read-only while permitting non-destructive writes **only** to the exact active
//! session plan file inside `session_plan_dir`. Sibling files, subdirectories, traversal paths,
//! ancestor/leaf symlinks, renames, deletes, multi-target arguments, and workspace paths all fail
//! closed.

pub(crate) mod disk;
pub(crate) mod write_policy;

use std::{
    ffi::OsStr,
    path::{Component, Path, PathBuf},
};

use oms_contracts::{RelativeResourcePath, ResourceHandleId, ToolInvocation};
use serde::{Deserialize, Serialize};

use self::{
    disk::{
        canonicalize_dir, ensure_distinct_from_workspace, has_dot_or_parent_segment,
        open_dir_rejecting_ancestor_symlinks, validate_session_plan_dir, validate_workspace_root,
        verify_plan_file_not_symlink_under_dir,
    },
    write_policy::{
        PATH_ARG_KEYS, extract_hashline_patch_targets, is_destructive_tool_id,
        validate_write_arguments, verify_granted_capabilities,
    },
};
use crate::{
    error::MiddlewareError,
    plan_mode::slug::{LOCAL_PLAN_SCHEME, PlanSlug},
};

/// Default opaque resource handle scoping writes to the session-local plan sandbox directory.
///
/// Always distinct from `"workspace"` so workspace writes can never be conflated with the
/// session plan sandbox.
pub const DEFAULT_PLAN_SANDBOX_ROOT_HANDLE: &str = "plan-sandbox";

/// Confined session-local plan file location (`local://<slug>-plan.md`).
///
/// Workspace root stays strictly read-only in [`crate::ModeGateMiddleware`] while allowing
/// non-destructive writes **only** to this exact active session plan file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanSandbox {
    slug: PlanSlug,
    local_url: String,
    relative_path: RelativeResourcePath,
    sandbox_root_handle: ResourceHandleId,
    session_plan_dir: PathBuf,
    resolved_file_path: PathBuf,
}

impl PlanSandbox {
    /// Construct a confined [`PlanSandbox`] for `local://<slug>-plan.md` inside `session_plan_dir`.
    ///
    /// Fails closed if `session_plan_dir` is empty or contains NUL bytes / `.` / `..` segments,
    /// or if `sandbox_root_handle` is `"workspace"` (which must remain read-only in Plan Mode).
    pub fn new(
        session_plan_dir: impl Into<PathBuf>,
        slug: PlanSlug,
        sandbox_root_handle: ResourceHandleId,
    ) -> Result<Self, MiddlewareError> {
        let dir = session_plan_dir.into();
        validate_sandbox_root_handle(&sandbox_root_handle)?;
        validate_session_plan_dir(&dir)?;

        let file_name = slug.plan_file_name();
        let relative_path = RelativeResourcePath::parse(&file_name)
            .map_err(|err| MiddlewareError::InvalidConstraint(err.to_string()))?;
        let local_url = slug.local_url();
        let resolved_file_path = dir.join(relative_path.as_str());

        Ok(Self {
            slug,
            local_url,
            relative_path,
            sandbox_root_handle,
            session_plan_dir: dir,
            resolved_file_path,
        })
    }

    /// Construct a [`PlanSandbox`] using [`DEFAULT_PLAN_SANDBOX_ROOT_HANDLE`].
    pub fn with_default_handle(
        session_plan_dir: impl Into<PathBuf>,
        slug: PlanSlug,
    ) -> Result<Self, MiddlewareError> {
        let handle = ResourceHandleId::new(DEFAULT_PLAN_SANDBOX_ROOT_HANDLE)
            .map_err(|err| MiddlewareError::InvalidConstraint(err.to_string()))?;
        Self::new(session_plan_dir, slug, handle)
    }

    /// Construct a [`PlanSandbox`] while additionally enforcing that `session_plan_dir` is
    /// strictly disjoint from `workspace_root` (neither equal to, enclosing, nor located inside
    /// `workspace_root`, including through symlinks or cross-platform path aliases).
    pub fn new_confined_against_workspace(
        session_plan_dir: impl Into<PathBuf>,
        workspace_root: &Path,
        slug: PlanSlug,
        sandbox_root_handle: ResourceHandleId,
    ) -> Result<Self, MiddlewareError> {
        let dir = session_plan_dir.into();
        validate_sandbox_root_handle(&sandbox_root_handle)?;
        validate_session_plan_dir(&dir)?;
        validate_workspace_root(workspace_root)?;
        ensure_distinct_from_workspace(&dir, workspace_root)?;
        Self::new(dir, slug, sandbox_root_handle)
    }

    /// Validated [`PlanSlug`] identifying this plan artifact.
    pub const fn slug(&self) -> &PlanSlug {
        &self.slug
    }

    /// Canonical `local://<slug>-plan.md` URL for prompts and tool arguments.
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

    /// Confined session plan directory path.
    pub fn session_plan_dir(&self) -> &Path {
        &self.session_plan_dir
    }

    /// Resolved exact file path `<session_plan_dir>/<slug>-plan.md`.
    pub fn resolved_file_path(&self) -> &Path {
        &self.resolved_file_path
    }

    /// Resolve and verify that `raw_target` (with optional `root_handle`) points **strictly**
    /// to this exact active session plan file.
    ///
    /// Accepted forms:
    /// 1. `local://<slug>-plan.md` (with `root_handle` absent or equal to `sandbox_root_handle`).
    /// 2. `<slug>-plan.md` paired explicitly with `root_handle == Some(sandbox_root_handle)`.
    /// 3. Exact absolute path matching [`Self::resolved_file_path`] with zero `.`/`..` components
    ///    and no symlink (at leaf, parent, or any intermediate ancestor) on disk.
    ///
    /// Returns the canonical path (free of Windows `\\?\` verbatim prefixes via
    /// [`oms_platform_user::canonicalize`]) when `session_plan_dir` exists on disk, or
    /// [`Self::resolved_file_path`] when `session_plan_dir` has not yet been created.
    ///
    /// Everything else (sibling files, subdirectories, traversal `..`, bare relative paths
    /// without `sandbox_root_handle`, `"workspace"` handle, other URL schemes, `local://PLAN.md`,
    /// NUL/control bytes, symlinks at any component, or non-`NotFound` I/O errors) fails closed
    /// with [`MiddlewareError::PlanSandboxViolation`].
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
        if let Some(handle) = root_handle {
            if handle != &self.sandbox_root_handle {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: raw_target.to_owned(),
                    reason: format!(
                        "root_handle `{handle}` is read-only in Plan Mode (only `{}` is writable for `{}`)",
                        self.sandbox_root_handle, self.local_url
                    ),
                });
            }
        }

        if let Some(local_rest) = raw_target.strip_prefix(LOCAL_PLAN_SCHEME) {
            if local_rest.contains('/')
                || local_rest.contains('\\')
                || local_rest.contains("..")
                || local_rest.contains(':')
            {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: raw_target.to_owned(),
                    reason: "local:// write target must be a single filename without traversal or selectors".to_owned(),
                });
            }
            if local_rest != self.relative_path.as_str() {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: raw_target.to_owned(),
                    reason: format!(
                        "only the exact active plan file `{}` is writable in Plan Mode",
                        self.local_url
                    ),
                });
            }
            return self.resolve_checked_sandbox_target(raw_target);
        }

        if raw_target.contains("://") || raw_target.starts_with("local:/") {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: format!(
                    "unsupported or non-canonical URL target; use exact `{}`",
                    self.local_url
                ),
            });
        }

        if root_handle == Some(&self.sandbox_root_handle) {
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
            return self.resolve_checked_sandbox_target(raw_target);
        }

        if !cfg!(windows) && raw_target.contains('\\') {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: "backslashes are forbidden in POSIX plan write paths".to_owned(),
            });
        }
        if raw_target.ends_with('/') || raw_target.ends_with('\\') {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: "target path must reference a regular file, not a directory".to_owned(),
            });
        }

        let candidate = Path::new(raw_target);
        if !candidate.is_absolute() {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: format!(
                    "relative path targets the read-only workspace; write to `{}` instead",
                    self.local_url
                ),
            });
        }
        if has_dot_or_parent_segment(raw_target)
            || candidate
                .components()
                .any(|comp| matches!(comp, Component::ParentDir | Component::CurDir))
        {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: "traversal segments (`.` or `..`) are forbidden in Plan Mode".to_owned(),
            });
        }
        if candidate.file_name() != Some(OsStr::new(self.relative_path.as_str())) {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: format!(
                    "path does not match exact active session plan file `{}`",
                    self.resolved_file_path.display()
                ),
            });
        }

        let Some(candidate_parent) = candidate.parent() else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: "candidate path has no parent directory".to_owned(),
            });
        };

        // Check `session_plan_dir` and all of its ancestors fail-closed.
        let existing_sandbox_dir =
            open_dir_rejecting_ancestor_symlinks(&self.session_plan_dir, raw_target, true)?;
        if existing_sandbox_dir.is_some() {
            return self.verify_on_disk_confinement(candidate);
        }

        // `session_plan_dir` does not exist yet on disk; still verify all existing ancestors of
        // `candidate_parent` are symlink-free and require exact lexical equality.
        let _existing_candidate_parent =
            open_dir_rejecting_ancestor_symlinks(candidate_parent, raw_target, true)?;
        if candidate != self.resolved_file_path {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: format!(
                    "path does not match exact active session plan file `{}`",
                    self.resolved_file_path.display()
                ),
            });
        }
        Ok(self.resolved_file_path.clone())
    }

    /// Perform strict on-disk confinement verification when `session_plan_dir` exists on disk.
    ///
    /// Opens `session_plan_dir` and every ancestor component of both `session_plan_dir` and
    /// `candidate.parent()` via [`oms_platform_fs_safe::ConfinedRoot`], canonicalizes with
    /// [`oms_platform_user::canonicalize`] (stripping Windows `\\?\` verbatim prefixes per
    /// `CS-48`), rejects any symlink (including dangling symlinks) or non-regular file at
    /// `candidate`, and confirms `candidate` resolves strictly to
    /// `<canonical_session_plan_dir>/<slug>-plan.md`.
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

        let Some(confined_dir) =
            open_dir_rejecting_ancestor_symlinks(&self.session_plan_dir, &target_display, false)?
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

        let Some(parent) = candidate.parent() else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason: "candidate path has no parent directory".to_owned(),
            });
        };
        let _confined_parent =
            open_dir_rejecting_ancestor_symlinks(parent, &target_display, false)?;
        let canonical_parent = canonicalize_dir(parent, &target_display, "candidate parent")?;
        if canonical_parent != canonical_dir {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason: "candidate parent escapes the confined session plan directory".to_owned(),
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
    /// exact active session plan file with non-destructive semantics and confined capabilities.
    ///
    /// Returns the canonical resolved [`PathBuf`] for the active plan file (never leaking
    /// Windows `\\?\` prefixes).
    pub fn permits_write_invocation(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<PathBuf, MiddlewareError> {
        if is_destructive_tool_id(&invocation.tool_id) {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: invocation.tool_id.clone(),
                reason:
                    "deleting, removing, renaming, or truncating files is forbidden in Plan Mode"
                        .to_owned(),
            });
        }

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

        validate_write_arguments(args_obj)?;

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

        let mut resolved_any: Option<PathBuf> = None;

        for path_key in PATH_ARG_KEYS {
            if let Some(raw_val) = args_obj.get(*path_key) {
                let Some(raw_path) = raw_val.as_str() else {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: (*path_key).to_owned(),
                        reason: format!("argument `{path_key}` must be a string"),
                    });
                };
                let resolved = self.resolve_writable_target(raw_path, arg_root_handle.as_ref())?;
                resolved_any = Some(resolved);
            }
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
                let resolved = self.resolve_writable_target(&target, arg_root_handle.as_ref())?;
                if !target.starts_with(LOCAL_PLAN_SCHEME)
                    && arg_root_handle.as_ref() != Some(&self.sandbox_root_handle)
                    && resolved.to_str() != Some(target.as_str())
                {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target,
                        reason: format!(
                            "absolute path in patch header must match canonical plan path `{}`",
                            resolved.display()
                        ),
                    });
                }
                resolved_any = Some(resolved);
            }
        }

        resolved_any.ok_or_else(|| MiddlewareError::PlanSandboxViolation {
            target: invocation.tool_id.clone(),
            reason: format!(
                "write tool `{}` did not declare a confined target matching `{}`",
                invocation.tool_id, self.local_url
            ),
        })
    }

    /// Rewrite any non-canonical absolute path argument in `invocation.arguments_json` to
    /// `canonical_target`, returning `Ok(Some(rewritten_json))` when a rewrite is needed or
    /// `Ok(None)` when all arguments are already canonical/virtual.
    pub(crate) fn canonicalize_write_arguments(
        invocation: &ToolInvocation,
        canonical_target: &Path,
    ) -> Result<Option<serde_json::Value>, MiddlewareError> {
        let Some(args_obj) = invocation.arguments_json.as_object() else {
            return Ok(None);
        };
        let mut rewritten_obj: Option<serde_json::Map<String, serde_json::Value>> = None;

        for path_key in PATH_ARG_KEYS {
            let Some(raw_path) = args_obj.get(*path_key).and_then(serde_json::Value::as_str) else {
                continue;
            };
            if raw_path.starts_with(LOCAL_PLAN_SCHEME) || !Path::new(raw_path).is_absolute() {
                continue;
            }
            let Some(canonical_str) = canonical_target.to_str() else {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: raw_path.to_owned(),
                    reason: "canonical plan path is not valid UTF-8 and cannot be safely rewritten"
                        .to_owned(),
                });
            };
            if raw_path != canonical_str {
                let map = rewritten_obj.get_or_insert_with(|| args_obj.clone());
                map.insert(
                    (*path_key).to_owned(),
                    serde_json::Value::String(canonical_str.to_owned()),
                );
            }
        }

        Ok(rewritten_obj.map(serde_json::Value::Object))
    }

    fn resolve_checked_sandbox_target(&self, raw_target: &str) -> Result<PathBuf, MiddlewareError> {
        let Some(confined_dir) =
            open_dir_rejecting_ancestor_symlinks(&self.session_plan_dir, raw_target, true)?
        else {
            return Ok(self.resolved_file_path.clone());
        };
        verify_plan_file_not_symlink_under_dir(
            &confined_dir,
            self.relative_path.as_str(),
            raw_target,
        )?;
        let canonical_dir =
            canonicalize_dir(&self.session_plan_dir, raw_target, "session plan directory")?;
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
