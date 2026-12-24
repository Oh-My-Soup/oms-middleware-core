//! Session-local writable plan sandbox path resolution and exact-file write confinement
//! (`local://<slug>-plan.md`).
//!
//! Guarantees that while in Plan Mode (`PlanModeState::Planning`), the workspace root remains
//! strictly read-only while permitting non-destructive writes **only** to the exact active
//! session plan file inside `session_plan_dir`. Sibling files, subdirectories, traversal paths,
//! symlinks, renames, deletes, and workspace paths all fail closed.

use std::{
    ffi::OsStr,
    path::{Component, Path, PathBuf},
};

use oms_contracts::{CapabilitySpec, RelativeResourcePath, ResourceHandleId, ToolInvocation};
use serde::{Deserialize, Serialize};

use crate::{
    error::MiddlewareError,
    plan_mode::slug::{LOCAL_PLAN_SCHEME, PlanSlug},
};

/// Default opaque resource handle scoping writes to the session-local plan sandbox directory.
///
/// Always distinct from `"workspace"` so workspace writes can never be conflated with the
/// session plan sandbox.
pub const DEFAULT_PLAN_SANDBOX_ROOT_HANDLE: &str = "plan-sandbox";

/// Destructive tool name prefixes denied even when targeting the active plan file.
const DESTRUCTIVE_TOOL_PREFIXES: &[&str] = &[
    "delete", "remove", "rm", "rename", "move", "mv", "unlink", "truncate",
];

/// Argument keys that indicate a rename, move, or delete operation.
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
];

/// Standard JSON argument keys carrying a filesystem target path.
const PATH_ARG_KEYS: &[&str] = &["path", "file_path", "target_path", "plan_path"];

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
    /// distinct from `workspace_root` (and not an ancestor of `workspace_root`).
    pub fn new_confined_against_workspace(
        session_plan_dir: impl Into<PathBuf>,
        workspace_root: &Path,
        slug: PlanSlug,
        sandbox_root_handle: ResourceHandleId,
    ) -> Result<Self, MiddlewareError> {
        let dir = session_plan_dir.into();
        validate_session_plan_dir(&dir)?;
        if workspace_root.as_os_str().is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "workspace_root must not be empty".to_owned(),
            ));
        }
        if dir == workspace_root || workspace_root.starts_with(&dir) {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: dir.display().to_string(),
                reason: "session_plan_dir must not equal or enclose the read-only workspace root"
                    .to_owned(),
            });
        }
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
    ///    and no symlink escape on disk.
    ///
    /// Everything else (sibling files, subdirectories, traversal `..`, bare relative paths
    /// without `sandbox_root_handle`, `"workspace"` handle, other URL schemes, `local://PLAN.md`,
    /// NUL/control bytes, or symlinks) fails closed with [`MiddlewareError::PlanSandboxViolation`].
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
            self.reject_on_disk_symlinks(raw_target)?;
            return Ok(self.resolved_file_path.clone());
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
            self.reject_on_disk_symlinks(raw_target)?;
            return Ok(self.resolved_file_path.clone());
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

        let matches_exact = candidate == self.resolved_file_path
            || self.matches_canonical_disk_path(candidate, raw_target)?;
        if !matches_exact {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: format!(
                    "path does not match exact active session plan file `{}`",
                    self.resolved_file_path.display()
                ),
            });
        }

        self.reject_on_disk_symlinks(raw_target)?;
        Ok(self.resolved_file_path.clone())
    }

    /// Perform strict on-disk confinement verification when `session_plan_dir` exists on disk.
    ///
    /// Canonicalizes `session_plan_dir`, rejects any symlink (including dangling symlinks) at
    /// `candidate` or `session_plan_dir`, and confirms `candidate` resolves strictly to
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

        let dir_meta = std::fs::symlink_metadata(&self.session_plan_dir).map_err(|err| {
            MiddlewareError::PlanSandboxViolation {
                target: target_display.clone(),
                reason: format!("session plan directory cannot be inspected: {err}"),
            }
        })?;
        if dir_meta.file_type().is_symlink() || !dir_meta.file_type().is_dir() {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason: "session plan directory must be a real non-symlink directory".to_owned(),
            });
        }

        let canonical_dir = std::fs::canonicalize(&self.session_plan_dir).map_err(|err| {
            MiddlewareError::PlanSandboxViolation {
                target: target_display.clone(),
                reason: format!("cannot canonicalize session plan directory: {err}"),
            }
        })?;

        let Some(parent) = candidate.parent() else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason: "candidate path has no parent directory".to_owned(),
            });
        };
        let parent_meta = std::fs::symlink_metadata(parent).map_err(|err| {
            MiddlewareError::PlanSandboxViolation {
                target: target_display.clone(),
                reason: format!("candidate parent cannot be inspected: {err}"),
            }
        })?;
        if parent_meta.file_type().is_symlink() || !parent_meta.file_type().is_dir() {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason: "candidate parent must be a real non-symlink directory".to_owned(),
            });
        }
        let canonical_parent =
            std::fs::canonicalize(parent).map_err(|err| MiddlewareError::PlanSandboxViolation {
                target: target_display.clone(),
                reason: format!("cannot canonicalize candidate parent: {err}"),
            })?;
        if canonical_parent != canonical_dir {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: target_display,
                reason: "candidate parent escapes the confined session plan directory".to_owned(),
            });
        }

        match std::fs::symlink_metadata(candidate) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: target_display,
                        reason: "plan file must not be a symlink".to_owned(),
                    });
                }
                if !meta.file_type().is_file() {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: target_display,
                        reason: "plan file target must be a regular file".to_owned(),
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: target_display,
                    reason: format!("cannot inspect plan file candidate: {err}"),
                });
            }
        }

        Ok(canonical_dir.join(self.relative_path.as_str()))
    }

    /// Evaluate whether a `SchedulingClass::Write` [`ToolInvocation`] strictly targets ONLY this
    /// exact active session plan file with non-destructive semantics and confined capabilities.
    pub fn permits_write_invocation(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<PathBuf, MiddlewareError> {
        if is_destructive_tool_id(&invocation.tool_id) {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: invocation.tool_id.clone(),
                reason: "deleting, removing, or renaming files is forbidden in Plan Mode"
                    .to_owned(),
            });
        }

        self.verify_granted_capabilities(&invocation.granted_capabilities)?;

        let Some(args_obj) = invocation.arguments_json.as_object() else {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: invocation.tool_id.clone(),
                reason: "write tool arguments must be a JSON object specifying the exact plan file"
                    .to_owned(),
            });
        };

        for forbidden_key in FORBIDDEN_WRITE_ARG_KEYS {
            if let Some(value) = args_obj.get(*forbidden_key) {
                let harmless_false = matches!(value, serde_json::Value::Bool(false))
                    || matches!(value, serde_json::Value::Null);
                if !harmless_false {
                    return Err(MiddlewareError::PlanSandboxViolation {
                        target: (*forbidden_key).to_owned(),
                        reason: format!(
                            "argument `{forbidden_key}` is forbidden in Plan Mode (renames/moves/deletes denied)"
                        ),
                    });
                }
            }
        }

        if let Some(op_val) = args_obj.get("op") {
            let Some(op_str) = op_val.as_str() else {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: "op".to_owned(),
                    reason: "argument `op` must be a string".to_owned(),
                });
            };
            let op_lower = op_str.to_ascii_lowercase();
            if matches!(
                op_lower.as_str(),
                "delete" | "remove" | "rm" | "rename" | "move" | "mv"
            ) {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: op_str.to_owned(),
                    reason: format!("operation `{op_str}` is forbidden in Plan Mode"),
                });
            }
        }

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

    fn verify_granted_capabilities(
        &self,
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
                    if root_handle != &self.sandbox_root_handle {
                        return Err(MiddlewareError::PlanSandboxViolation {
                            target: root_handle.to_string(),
                            reason: format!(
                                "FsWrite capability targets `{root_handle}`, not plan sandbox `{}`",
                                self.sandbox_root_handle
                            ),
                        });
                    }
                    if subpath.as_ref() != Some(&self.relative_path) {
                        let actual = subpath
                            .as_ref()
                            .map_or_else(|| "<entire root>".to_owned(), ToString::to_string);
                        return Err(MiddlewareError::PlanSandboxViolation {
                            target: actual,
                            reason: format!(
                                "FsWrite capability must be narrowed to exact file `{}`",
                                self.relative_path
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

    fn reject_on_disk_symlinks(&self, raw_target: &str) -> Result<(), MiddlewareError> {
        if let Ok(meta) = std::fs::symlink_metadata(&self.session_plan_dir) {
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: raw_target.to_owned(),
                    reason: "session plan directory is a symlink or non-directory on disk"
                        .to_owned(),
                });
            }
        }
        if let Ok(meta) = std::fs::symlink_metadata(&self.resolved_file_path) {
            if meta.file_type().is_symlink() {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: raw_target.to_owned(),
                    reason: "active plan file path is a symlink on disk".to_owned(),
                });
            }
            if !meta.file_type().is_file() {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: raw_target.to_owned(),
                    reason: "active plan file path is not a regular file on disk".to_owned(),
                });
            }
        }
        Ok(())
    }

    fn matches_canonical_disk_path(
        &self,
        candidate: &Path,
        raw_target: &str,
    ) -> Result<bool, MiddlewareError> {
        if candidate.file_name() != Some(OsStr::new(self.relative_path.as_str())) {
            return Ok(false);
        }
        let Ok(canonical_dir) = std::fs::canonicalize(&self.session_plan_dir) else {
            return Ok(false);
        };
        let Some(parent) = candidate.parent() else {
            return Ok(false);
        };
        let Ok(parent_meta) = std::fs::symlink_metadata(parent) else {
            return Ok(false);
        };
        if parent_meta.file_type().is_symlink() {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: raw_target.to_owned(),
                reason: "candidate parent is a symlink".to_owned(),
            });
        }
        let Ok(canonical_parent) = std::fs::canonicalize(parent) else {
            return Ok(false);
        };
        Ok(canonical_parent == canonical_dir)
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

fn validate_session_plan_dir(dir: &Path) -> Result<(), MiddlewareError> {
    let raw = dir.as_os_str();
    if raw.is_empty() {
        return Err(MiddlewareError::InvalidConstraint(
            "session_plan_dir must not be empty".to_owned(),
        ));
    }
    if let Some(as_str) = raw.to_str() {
        if as_str.bytes().any(|byte| byte == 0) {
            return Err(MiddlewareError::InvalidConstraint(
                "session_plan_dir must not contain NUL bytes".to_owned(),
            ));
        }
        if has_dot_or_parent_segment(as_str) {
            return Err(MiddlewareError::InvalidConstraint(
                "session_plan_dir must not contain `.` or `..` segments".to_owned(),
            ));
        }
    }
    if dir
        .components()
        .any(|comp| matches!(comp, Component::ParentDir | Component::CurDir))
    {
        return Err(MiddlewareError::InvalidConstraint(
            "session_plan_dir must not contain `.` or `..` segments".to_owned(),
        ));
    }
    Ok(())
}

/// Checks raw path segments for `.` or `..` because `std::path::Path::components()` silently
/// strips interior `.` segments (e.g. `/a/./b`).
fn has_dot_or_parent_segment(raw_path: &str) -> bool {
    raw_path
        .split(['/', '\\'])
        .any(|segment| segment == "." || segment == "..")
}

fn is_destructive_tool_id(tool_id: &str) -> bool {
    let lower = tool_id.to_ascii_lowercase();
    DESTRUCTIVE_TOOL_PREFIXES.iter().any(|prefix| {
        lower == *prefix
            || lower.starts_with(&format!("{prefix}_"))
            || lower.starts_with(&format!("{prefix}-"))
    })
}

/// Extract every target path declared in a `Hashline` patch script (`[PATH#TAG]` / `[PATH]`)
/// while rejecting `REM`, `MV`, and malformed section headers fail-closed.
fn extract_hashline_patch_targets(patch_text: &str) -> Result<Vec<String>, MiddlewareError> {
    let mut targets = Vec::new();
    for raw_line in patch_text.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.starts_with('+') {
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed == "*** Begin Patch"
            || trimmed == "*** End Patch"
            || trimmed == "*** Abort"
        {
            continue;
        }

        let upper_head = trimmed
            .split_whitespace()
            .next()
            .map(str::to_ascii_uppercase);
        if matches!(upper_head.as_deref(), Some("REM" | "MV")) {
            return Err(MiddlewareError::PlanSandboxViolation {
                target: trimmed.to_owned(),
                reason: "REM and MV patch operations are forbidden in Plan Mode".to_owned(),
            });
        }

        if let Some(after_open) = trimmed.strip_prefix('[') {
            let Some(inside) = after_open.strip_suffix(']') else {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: trimmed.to_owned(),
                    reason: "malformed section header in patch".to_owned(),
                });
            };
            let raw_path = inside
                .rsplit_once('#')
                .map_or(inside, |(path_part, _tag)| path_part);
            let unquoted = raw_path
                .strip_prefix('"')
                .and_then(|rest| rest.strip_suffix('"'))
                .unwrap_or(raw_path);
            targets.push(unquoted.to_owned());
        }
    }

    if targets.is_empty() {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: "patch".to_owned(),
            reason: "patch contained no `[PATH#TAG]` section headers".to_owned(),
        });
    }
    Ok(targets)
}
