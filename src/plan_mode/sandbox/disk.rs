//! Handle-confined on-disk verification and workspace overlap validation for [`super::PlanSandbox`].
//!
//! Uses [`oms_platform_fs_safe::ConfinedRoot`] for symlink-safe directory/entry inspection and
//! [`oms_platform_user::canonicalize`] / [`oms_platform_user::shell_path`] so canonical paths
//! never leak Windows `\\?\` verbatim prefixes (`CS-19`, `CS-48`).

use std::{
    ffi::OsString,
    io,
    path::{Component, Path, PathBuf, Prefix},
};

use oms_platform_fs_safe::{ConfinedRoot, EntryKind, FsSafeError, names::may_be_same_name};
use oms_platform_user::{canonicalize, shell_path};

use crate::error::MiddlewareError;

/// Validate that `session_plan_dir` is non-empty and free of NUL bytes or `.`/`..` segments.
pub(super) fn validate_session_plan_dir(dir: &Path) -> Result<(), MiddlewareError> {
    validate_directory_path(dir, "session_plan_dir")
}

/// Validate that `workspace_root` is non-empty and free of NUL bytes or `.`/`..` segments.
pub(super) fn validate_workspace_root(workspace_root: &Path) -> Result<(), MiddlewareError> {
    validate_directory_path(workspace_root, "workspace_root")
}

fn validate_directory_path(dir: &Path, label: &str) -> Result<(), MiddlewareError> {
    let raw = dir.as_os_str();
    if raw.is_empty() {
        return Err(MiddlewareError::InvalidConstraint(format!(
            "{label} must not be empty"
        )));
    }
    if let Some(as_str) = raw.to_str() {
        if as_str.bytes().any(|byte| byte == 0) {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "{label} must not contain NUL bytes"
            )));
        }
        if has_dot_or_parent_segment(as_str) {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "{label} must not contain `.` or `..` segments"
            )));
        }
    }
    if dir
        .components()
        .any(|comp| matches!(comp, Component::ParentDir | Component::CurDir))
    {
        return Err(MiddlewareError::InvalidConstraint(format!(
            "{label} must not contain `.` or `..` segments"
        )));
    }
    Ok(())
}

/// Checks raw path segments for `.` or `..` because `std::path::Path::components()` silently
/// strips interior `.` segments (e.g. `/a/./b`).
pub(super) fn has_dot_or_parent_segment(raw_path: &str) -> bool {
    raw_path
        .split(['/', '\\'])
        .any(|segment| segment == "." || segment == "..")
}

/// Enforce fail-closed disjointness between `session_plan_dir` and `workspace_root`:
///
/// - Rejects `session_plan_dir == workspace_root`.
/// - Rejects `workspace_root` located inside `session_plan_dir`.
/// - Rejects `session_plan_dir` located inside `workspace_root`.
/// - Rejects symlinks (including dangling symlinks) at or above `session_plan_dir` and
///   symlinks or cross-platform aliases (macOS `/var` vs `/private/var`, Windows case
///   differences or `\\?\` verbatim prefixes) causing either path to overlap the other.
pub(super) fn ensure_distinct_from_workspace(
    session_plan_dir: &Path,
    workspace_root: &Path,
) -> Result<(), MiddlewareError> {
    let target_display = session_plan_dir.display().to_string();
    let dir_rooted = is_rooted_path(session_plan_dir);
    let workspace_rooted = is_rooted_path(workspace_root);
    if !dir_rooted || !workspace_rooted {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: target_display,
            reason: "session_plan_dir and workspace_root must both be absolute paths".to_owned(),
        });
    }

    if paths_overlap_lexically(session_plan_dir, workspace_root) {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: target_display,
            reason: "session_plan_dir must be strictly disjoint from the read-only workspace root"
                .to_owned(),
        });
    }

    // Reject symlinks (live or dangling) or unreadable/non-directory components in
    // `session_plan_dir` and all of its existing ancestors.
    let _existing_dir =
        open_dir_rejecting_ancestor_symlinks(session_plan_dir, &target_display, true)?;

    // Resolve both paths through their deepest existing ancestor via `oms_platform_user::canonicalize`
    // so symlinks (e.g. workspace_root -> session_plan_dir or ancestor symlink -> workspace_root)
    // and platform aliases (macOS `/var` vs `/private/var`, Windows `\\?\` or case) are detected
    // even when leaf subdirectories do not yet exist on disk.
    let canonical_dir = resolve_canonical_with_existing_ancestor(
        session_plan_dir,
        &target_display,
        "session_plan_dir",
    )?;
    let canonical_workspace = resolve_canonical_with_existing_ancestor(
        workspace_root,
        &target_display,
        "workspace_root",
    )?;

    if paths_overlap_lexically(&canonical_dir, &canonical_workspace) {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: target_display,
            reason:
                "canonical session_plan_dir overlaps or is contained within the read-only workspace root"
                    .to_owned(),
        });
    }

    Ok(())
}

/// Open `dir` as a [`ConfinedRoot`] after verifying that NO ancestor component (and not `dir`
/// itself) is an untrusted symlink or non-directory.
///
/// - When `allow_missing` is `true`, a missing component (`FsSafeError::NotFound`) returns
///   `Ok(None)` ONLY after every shallower existing ancestor has been verified symlink-free.
/// - Every non-`NotFound` error (`SymlinkBlocked`, `PermissionDenied`, `NotADirectory`,
///   `PathEscape`, `Io` including `ELOOP`, etc.) fails closed with
///   [`MiddlewareError::PlanSandboxViolation`], preserving the underlying error message (`CS-33`).
pub(super) fn open_dir_rejecting_ancestor_symlinks(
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
        // Pure filesystem roots (`/` on Unix, `C:\` on Windows) cannot be symlinks.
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

/// Inspect `relative_name` directly beneath an already-open [`ConfinedRoot`] without following
/// symlinks.
///
/// Permits either a missing file (`NotFound`, ready to be created) or an existing regular file.
/// Rejects live symlinks, dangling symlinks, directories, special files, and ALL non-`NotFound`
/// errors fail-closed (`CS-33`, `CS-34`).
pub(super) fn verify_plan_file_not_symlink_under_dir(
    confined_dir: &ConfinedRoot,
    relative_name: &str,
    target_display: &str,
) -> Result<(), MiddlewareError> {
    match confined_dir.stat_entry(relative_name) {
        Ok(info) => match info.kind {
            EntryKind::File => Ok(()),
            EntryKind::Symlink => Err(MiddlewareError::PlanSandboxViolation {
                target: target_display.to_owned(),
                reason: "active plan file path must not be a symlink on disk".to_owned(),
            }),
            EntryKind::Directory | EntryKind::Other => Err(MiddlewareError::PlanSandboxViolation {
                target: target_display.to_owned(),
                reason: "active plan file target must be a regular file on disk".to_owned(),
            }),
        },
        Err(FsSafeError::NotFound { .. }) => Ok(()),
        Err(FsSafeError::SymlinkBlocked { .. }) => Err(MiddlewareError::PlanSandboxViolation {
            target: target_display.to_owned(),
            reason: "active plan file path must not be a symlink on disk".to_owned(),
        }),
        Err(err) => Err(MiddlewareError::PlanSandboxViolation {
            target: target_display.to_owned(),
            reason: format!("cannot inspect active plan file candidate: {err}"),
        }),
    }
}

/// Canonicalize `dir` via [`oms_platform_user::canonicalize`] so Windows `\\?\` verbatim prefixes
/// are stripped (`CS-48`).
pub(super) fn canonicalize_dir(
    dir: &Path,
    target_display: &str,
    label: &str,
) -> Result<PathBuf, MiddlewareError> {
    canonicalize(dir).map_err(|err| MiddlewareError::PlanSandboxViolation {
        target: target_display.to_owned(),
        reason: format!("cannot canonicalize {label}: {err}"),
    })
}

fn resolve_canonical_with_existing_ancestor(
    path: &Path,
    target_display: &str,
    label: &str,
) -> Result<PathBuf, MiddlewareError> {
    let mut cursor = shell_path(path);
    let mut tail: Vec<OsString> = Vec::new();

    loop {
        match canonicalize(&cursor) {
            Ok(mut resolved) => {
                for segment in tail.into_iter().rev() {
                    resolved.push(segment);
                }
                return Ok(resolved);
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                // `canonicalize` reports `NotFound` for a dangling symlink as well as for a
                // genuinely missing path; probe with `ConfinedRoot::open` so a dangling symlink
                // is caught and rejected fail-closed instead of popped as a missing segment.
                match ConfinedRoot::open(&cursor) {
                    Err(FsSafeError::NotFound { .. }) => {}
                    Ok(_) => {
                        return Err(MiddlewareError::PlanSandboxViolation {
                            target: target_display.to_owned(),
                            reason: format!(
                                "{label} `{}` could not be canonicalized consistently",
                                cursor.display()
                            ),
                        });
                    }
                    Err(open_err) => {
                        return Err(MiddlewareError::PlanSandboxViolation {
                            target: target_display.to_owned(),
                            reason: format!(
                                "{label} `{}` failed confinement inspection: {open_err}",
                                cursor.display()
                            ),
                        });
                    }
                }
                let Some(file_name) = cursor.file_name().map(OsString::from) else {
                    // No ancestor exists on disk (e.g. synthetic cross-platform path in tests);
                    // fall back to normalized lexical path.
                    return Ok(shell_path(path));
                };
                let Some(parent) = cursor.parent().filter(|dir| !dir.as_os_str().is_empty()) else {
                    return Ok(shell_path(path));
                };
                tail.push(file_name);
                cursor = parent.to_path_buf();
            }
            Err(err) => {
                return Err(MiddlewareError::PlanSandboxViolation {
                    target: target_display.to_owned(),
                    reason: format!("cannot canonicalize {label} `{}`: {err}", cursor.display()),
                });
            }
        }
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum OverlapSegment {
    Root(String),
    Name(String),
    RawOs(OsString),
}

fn is_rooted_path(path: &Path) -> bool {
    if path.is_absolute() {
        return true;
    }
    let Some(text) = path.to_str() else {
        return false;
    };
    is_windows_style_rooted_str(text)
}

fn is_windows_style_rooted_str(text: &str) -> bool {
    if let Some(rest) = strip_windows_verbatim_prefix(text) {
        return is_windows_drive_rooted(rest) || rest.starts_with("UNC\\");
    }
    is_windows_drive_rooted(text) || text.starts_with(r"\\")
}

fn is_windows_drive_rooted(text: &str) -> bool {
    let bytes = text.as_bytes();
    matches!(
        (bytes.first(), bytes.get(1), bytes.get(2)),
        (Some(drive), Some(b':'), Some(b'\\' | b'/')) if drive.is_ascii_alphabetic()
    )
}

fn strip_windows_verbatim_prefix(text: &str) -> Option<&str> {
    text.strip_prefix(r"\\?\")
}

/// Compare two paths for containment/equality in EITHER direction (`left == right`,
/// `left` inside `right`, or `right` inside `left`), normalizing Windows `\\?\` verbatim
/// prefixes, drive-letter casing, macOS `/private/{var,tmp,etc}` aliases, and per-component
/// case/Unicode equivalence via [`oms_platform_fs_safe::names::may_be_same_name`] (`CS-48`).
pub(super) fn paths_overlap_lexically(left: &Path, right: &Path) -> bool {
    let left_segs = normalized_overlap_segments(left);
    let right_segs = normalized_overlap_segments(right);
    if left_segs.is_empty() || right_segs.is_empty() {
        return false;
    }
    left_segs
        .iter()
        .zip(right_segs.iter())
        .all(|(lhs, rhs)| overlap_segment_matches(lhs, rhs))
}

fn overlap_segment_matches(lhs: &OverlapSegment, rhs: &OverlapSegment) -> bool {
    match (lhs, rhs) {
        (OverlapSegment::Root(left_root), OverlapSegment::Root(right_root)) => {
            left_root == right_root
        }
        (OverlapSegment::Name(left_name), OverlapSegment::Name(right_name)) => {
            may_be_same_name(left_name, right_name)
        }
        (OverlapSegment::RawOs(left_raw), OverlapSegment::RawOs(right_raw)) => {
            left_raw == right_raw
        }
        _ => false,
    }
}

fn normalized_overlap_segments(path: &Path) -> Vec<OverlapSegment> {
    let cleaned = shell_path(path);
    if let Some(text) = cleaned.to_str() {
        if let Some(win_segments) = parse_windows_style_segments(text) {
            return win_segments;
        }
    }

    let mut segments = Vec::new();
    for component in cleaned.components() {
        match component {
            Component::Prefix(prefix) => {
                let root_label = match prefix.kind() {
                    Prefix::Disk(letter) | Prefix::VerbatimDisk(letter) => {
                        format!("disk:{}", char::from(letter).to_ascii_lowercase())
                    }
                    Prefix::UNC(server, share) | Prefix::VerbatimUNC(server, share) => {
                        format!(
                            "unc:{}/{}",
                            server.to_string_lossy().to_ascii_lowercase(),
                            share.to_string_lossy().to_ascii_lowercase()
                        )
                    }
                    _ => prefix.as_os_str().to_string_lossy().to_ascii_lowercase(),
                };
                segments.push(OverlapSegment::Root(root_label));
            }
            Component::RootDir => {
                if segments.is_empty() {
                    segments.push(OverlapSegment::Root("/".to_owned()));
                }
            }
            Component::Normal(name) => match name.to_str() {
                Some(utf8) => segments.push(OverlapSegment::Name(utf8.to_owned())),
                None => segments.push(OverlapSegment::RawOs(name.to_os_string())),
            },
            Component::CurDir | Component::ParentDir => {}
        }
    }

    fold_macos_private_root_alias(&mut segments);
    segments
}

fn parse_windows_style_segments(text: &str) -> Option<Vec<OverlapSegment>> {
    let stripped = strip_windows_verbatim_prefix(text).unwrap_or(text);
    let verbatim_unc_body = stripped
        .get(..4)
        .filter(|prefix| prefix.eq_ignore_ascii_case(r"unc\"))
        .and_then(|_| stripped.get(4..));
    let plain_unc_body = (!text.starts_with(r"\\?\"))
        .then(|| text.strip_prefix(r"\\"))
        .flatten();
    if let Some(unc_body) = verbatim_unc_body.or(plain_unc_body) {
        let mut parts = unc_body.split(['\\', '/']).filter(|part| !part.is_empty());
        let server = parts.next()?.to_ascii_lowercase();
        let share = parts.next()?.to_ascii_lowercase();
        let mut segments = vec![OverlapSegment::Root(format!("unc:{server}/{share}"))];
        for part in parts {
            segments.push(OverlapSegment::Name(part.to_owned()));
        }
        return Some(segments);
    }

    if is_windows_drive_rooted(stripped) {
        let drive_byte = *stripped.as_bytes().first()?;
        let drive = char::from(drive_byte).to_ascii_lowercase();
        let rest = stripped.get(3..).unwrap_or_default();
        let mut segments = vec![OverlapSegment::Root(format!("disk:{drive}"))];
        for part in rest.split(['\\', '/']).filter(|part| !part.is_empty()) {
            segments.push(OverlapSegment::Name(part.to_owned()));
        }
        return Some(segments);
    }

    None
}

fn fold_macos_private_root_alias(segments: &mut Vec<OverlapSegment>) {
    let is_private_alias = matches!(
        (segments.first(), segments.get(1), segments.get(2)),
        (
            Some(OverlapSegment::Root(root)),
            Some(OverlapSegment::Name(first)),
            Some(OverlapSegment::Name(second)),
        ) if root == "/"
            && first.eq_ignore_ascii_case("private")
            && (second.eq_ignore_ascii_case("var")
                || second.eq_ignore_ascii_case("tmp")
                || second.eq_ignore_ascii_case("etc"))
    );
    if is_private_alias {
        segments.remove(1);
    }
}
