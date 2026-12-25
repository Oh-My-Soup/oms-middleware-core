//! Deterministic autosave payload generation for approved plans (`.oms/plans/<slug>.md`).
//!
//! Generates pure validated payloads without performing direct host filesystem I/O so the
//! runtime persists approved plans strictly through authorized capability brokers.

use oms_contracts::{ContentDigest, RelativeResourcePath};
use serde::{Deserialize, Serialize};

use crate::{error::MiddlewareError, plan_mode::slug::PlanSlug};

/// Default workspace-relative directory where approved plans are autosaved.
pub const DEFAULT_PLAN_AUTOSAVE_DIR: &str = ".oms/plans";

/// Hard upper bound on collision-disambiguation suffixes (`<slug>-1.md`..`<slug>-1000.md`).
pub const MAX_AUTOSAVE_CANDIDATES: usize = 1_000;

/// Pure payload describing an approved plan ready to be saved under `.oms/plans/<slug>.md`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanAutosavePayload {
    /// Sanitized, cross-platform safe plan slug.
    pub slug: PlanSlug,
    /// Human-readable plan title.
    pub title: String,
    /// Validated workspace-relative destination path (default: `.oms/plans/<slug>.md`).
    pub relative_path: RelativeResourcePath,
    /// Full approved plan Markdown content.
    pub content: String,
    /// Cryptographic SHA-256 digest of `content`.
    pub content_digest: ContentDigest,
    /// Source `local://<slug>-plan.md` URL for provenance tracking.
    pub source_plan_url: String,
}

/// Sanitize a raw title or slug into a safe [`PlanSlug`] for `.oms/plans/<slug>.md`.
///
/// Rejects path separators (`/`, `\`), parent traversal (`..`), NUL bytes, reserved Windows
/// filenames, and empty stems fail-closed.
pub fn sanitize_autosave_slug(raw: &str) -> Result<PlanSlug, MiddlewareError> {
    PlanSlug::from_title(raw)
}

/// Build the validated workspace-relative autosave path `<dir>/<slug>.md`
/// (defaulting `<dir>` to `.oms/plans`).
pub fn autosave_relative_path(
    slug: &PlanSlug,
    autosave_dir: Option<&RelativeResourcePath>,
) -> Result<RelativeResourcePath, MiddlewareError> {
    autosave_candidate_path(slug, autosave_dir, 0)
}

/// Build a validated collision-free candidate path under `<dir>`:
/// - `collision_index == 0` -> `<dir>/<slug>.md`
/// - `collision_index == n` (`1..=MAX_AUTOSAVE_CANDIDATES`) -> `<dir>/<slug>-<n>.md`
///
/// Fails closed if `collision_index > MAX_AUTOSAVE_CANDIDATES` (`CS-37`).
pub fn autosave_candidate_path(
    slug: &PlanSlug,
    autosave_dir: Option<&RelativeResourcePath>,
    collision_index: usize,
) -> Result<RelativeResourcePath, MiddlewareError> {
    if collision_index > MAX_AUTOSAVE_CANDIDATES {
        return Err(MiddlewareError::InvalidConstraint(format!(
            "autosave collision index {collision_index} exceeds max {MAX_AUTOSAVE_CANDIDATES}"
        )));
    }
    let dir = autosave_dir.map_or(DEFAULT_PLAN_AUTOSAVE_DIR, RelativeResourcePath::as_str);
    let file_name = if collision_index == 0 {
        format!("{}.md", slug.as_str())
    } else {
        format!("{}-{collision_index}.md", slug.as_str())
    };
    let joined = if dir.is_empty() {
        file_name
    } else {
        format!("{dir}/{file_name}")
    };
    RelativeResourcePath::parse(joined)
        .map_err(|err| MiddlewareError::InvalidConstraint(err.to_string()))
}

impl PlanAutosavePayload {
    /// Construct a [`PlanAutosavePayload`] from an already-validated [`PlanSlug`] and non-empty
    /// plan content.
    pub fn build(
        slug: PlanSlug,
        title: impl Into<String>,
        content: impl Into<String>,
        source_plan_url: impl Into<String>,
        autosave_dir: Option<&RelativeResourcePath>,
    ) -> Result<Self, MiddlewareError> {
        let content = content.into();
        if content.trim().is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "cannot generate autosave payload for empty plan content".to_owned(),
            ));
        }
        let relative_path = autosave_relative_path(&slug, autosave_dir)?;
        let content_digest = ContentDigest::sha256_of(content.as_bytes());
        Ok(Self {
            slug,
            title: title.into(),
            relative_path,
            content,
            content_digest,
            source_plan_url: source_plan_url.into(),
        })
    }

    /// Sanitize `raw_title` into a safe slug and construct the `.oms/plans/<slug>.md` payload.
    pub fn from_title(
        raw_title: &str,
        content: impl Into<String>,
        source_plan_url: impl Into<String>,
        autosave_dir: Option<&RelativeResourcePath>,
    ) -> Result<Self, MiddlewareError> {
        let slug = sanitize_autosave_slug(raw_title)?;
        Self::build(
            slug,
            raw_title.trim(),
            content,
            source_plan_url,
            autosave_dir,
        )
    }

    /// Compute the `collision_index`-th exclusive-create candidate path in the same autosave dir.
    pub fn candidate_path(
        &self,
        collision_index: usize,
    ) -> Result<RelativeResourcePath, MiddlewareError> {
        let parent_dir = self
            .relative_path
            .as_str()
            .rsplit_once('/')
            .map_or_default(|(dir, _file)| dir);
        let dir_rel = RelativeResourcePath::parse(parent_dir)
            .map_err(|err| MiddlewareError::InvalidConstraint(err.to_string()))?;
        autosave_candidate_path(&self.slug, Some(&dir_rel), collision_index)
    }
}
