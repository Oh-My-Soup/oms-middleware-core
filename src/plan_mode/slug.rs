//! Validated plan slugs (`PlanSlug`) and human-readable plan title resolution.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize};

use crate::error::MiddlewareError;

/// Canonical internal URL scheme prefix for session-local plan files.
pub const LOCAL_PLAN_SCHEME: &str = "local://";

/// Canonical alias URL every session resolves to its active plan for read/compaction protection.
pub const LOCAL_PLAN_ALIAS_URL: &str = "local://PLAN.md";

/// Maximum byte length permitted for a [`PlanSlug`].
pub const MAX_PLAN_SLUG_LEN: usize = 64;

/// Maximum byte length permitted for a resolved human-readable plan title.
pub const MAX_PLAN_TITLE_LEN: usize = 160;

/// Reserved Windows device names that must never be used as cross-platform file stems.
const WINDOWS_RESERVED_NAMES: &[&str] = &[
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

/// Validated, bounded lowercase ASCII slug for a session plan file (`local://<slug>-plan.md`)
/// and its `.oms/plans/<slug>.md` autosave filename.
///
/// Accepts `1..=64` ASCII bytes starting and ending with `[a-z0-9]`, with `[a-z0-9_-]` inside,
/// and rejects path separators, traversal sequences, NUL bytes, and Windows reserved names
/// fail-closed on both construction and deserialization (`CS-34`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct PlanSlug(String);

impl PlanSlug {
    /// Strictly validate an already-normalized plan slug without rewriting unsafe input.
    pub fn parse(raw: impl AsRef<str>) -> Result<Self, MiddlewareError> {
        let slug = raw.as_ref();
        if slug.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "plan slug must not be empty".to_owned(),
            ));
        }
        if slug.len() > MAX_PLAN_SLUG_LEN {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "plan slug length {} exceeds max {MAX_PLAN_SLUG_LEN}",
                slug.len()
            )));
        }
        let bytes = slug.as_bytes();
        let (Some(&first), Some(&last)) = (bytes.first(), bytes.last()) else {
            return Err(MiddlewareError::InvalidConstraint(
                "plan slug must not be empty".to_owned(),
            ));
        };
        if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
            return Err(MiddlewareError::InvalidConstraint(
                "plan slug must start with a lowercase ASCII letter or digit".to_owned(),
            ));
        }
        if !last.is_ascii_lowercase() && !last.is_ascii_digit() {
            return Err(MiddlewareError::InvalidConstraint(
                "plan slug must end with a lowercase ASCII letter or digit".to_owned(),
            ));
        }
        if !bytes
            .iter()
            .all(|byte| matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_'))
        {
            return Err(MiddlewareError::InvalidConstraint(
                "plan slug must contain only lowercase ASCII letters, digits, `-`, or `_`"
                    .to_owned(),
            ));
        }
        if is_windows_reserved_stem(slug) {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "plan slug `{slug}` is a reserved cross-platform filename"
            )));
        }
        Ok(Self(slug.to_owned()))
    }

    /// Derive and sanitize a [`PlanSlug`] from a human-readable plan title.
    ///
    /// Fails closed if `raw` contains path separators (`/` or `\`), parent traversal (`..`),
    /// NUL bytes, or collapses to an empty or reserved stem. Strips trailing `.md` and a
    /// redundant trailing `-plan`/`_plan` suffix so `"auth-plan"` maps to `local://auth-plan.md`
    /// rather than `local://auth-plan-plan.md`.
    pub fn from_title(raw: &str) -> Result<Self, MiddlewareError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "plan title must not be empty".to_owned(),
            ));
        }
        if trimmed.bytes().any(|byte| byte == 0) {
            return Err(MiddlewareError::InvalidConstraint(
                "plan title must not contain NUL bytes".to_owned(),
            ));
        }
        if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") {
            return Err(MiddlewareError::InvalidConstraint(
                "plan title must not contain path separators or `..`".to_owned(),
            ));
        }

        let without_ext = strip_ascii_suffix_ignore_case(trimmed, ".md");
        let mut sanitized = String::with_capacity(without_ext.len().min(MAX_PLAN_SLUG_LEN));
        let mut prev_sep = false;

        for ch in without_ext.chars() {
            if ch.is_ascii_alphanumeric() {
                sanitized.push(ch.to_ascii_lowercase());
                prev_sep = false;
            } else if ch == '_' {
                if !sanitized.is_empty() && !prev_sep {
                    sanitized.push('_');
                    prev_sep = true;
                }
            } else if !sanitized.is_empty() && !prev_sep {
                sanitized.push('-');
                prev_sep = true;
            }
        }

        let trimmed_seps = sanitized.trim_matches(['-', '_']);
        let stripped_plan = strip_redundant_plan_suffix(trimmed_seps);
        let bounded = truncate_slug_at_boundary(stripped_plan, MAX_PLAN_SLUG_LEN);
        let final_slug = bounded.trim_matches(['-', '_']);
        if final_slug.is_empty() {
            return Err(MiddlewareError::InvalidConstraint(
                "plan title produced an empty slug after sanitization".to_owned(),
            ));
        }
        Self::parse(final_slug)
    }

    /// Borrow the validated slug text.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Exact session-local plan filename: `<slug>-plan.md`.
    pub fn plan_file_name(&self) -> String {
        format!("{}-plan.md", self.0)
    }

    /// Canonical internal URL for this session plan: `local://<slug>-plan.md`.
    pub fn local_url(&self) -> String {
        format!("{LOCAL_PLAN_SCHEME}{}-plan.md", self.0)
    }

    /// Humanized display title derived from this slug (e.g. `"auth-refactor"` -> `"Auth refactor"`).
    pub fn humanized_title(&self) -> String {
        let mut spaced = String::with_capacity(self.0.len());
        let mut prev_space = true;
        for ch in self.0.chars() {
            if ch == '-' || ch == '_' {
                if !prev_space {
                    spaced.push(' ');
                    prev_space = true;
                }
            } else {
                spaced.push(ch);
                prev_space = false;
            }
        }
        let cleaned = spaced.trim();
        let mut chars = cleaned.chars();
        match chars.next() {
            Some(first) => {
                let mut out = String::with_capacity(cleaned.len());
                out.push(first.to_ascii_uppercase());
                out.push_str(chars.as_str());
                out
            }
            None => String::new(),
        }
    }
}

impl AsRef<str> for PlanSlug {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PlanSlug {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for PlanSlug {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

/// Derive a clean, bounded plan title from (1) explicit `supplied_title`, (2) the first
/// level-1 Markdown heading `# ...` in `plan_content`, or (3) the humanized `fallback_slug`.
pub fn resolve_plan_title(
    supplied_title: Option<&str>,
    plan_content: &str,
    fallback_slug: &PlanSlug,
) -> String {
    if let Some(raw) = supplied_title {
        let candidate = sanitize_display_title(raw);
        if !candidate.is_empty() {
            return candidate;
        }
    }
    if let Some(heading) = first_level_one_heading(plan_content) {
        let candidate = sanitize_display_title(heading);
        if !candidate.is_empty() {
            return candidate;
        }
    }
    let humanized = fallback_slug.humanized_title();
    if humanized.is_empty() {
        "Plan".to_owned()
    } else {
        humanized
    }
}

fn is_windows_reserved_stem(stem: &str) -> bool {
    let lower = stem.to_ascii_lowercase();
    WINDOWS_RESERVED_NAMES.contains(&lower.as_str())
}

fn strip_ascii_suffix_ignore_case<'a>(input: &'a str, suffix: &str) -> &'a str {
    let suffix_len = suffix.len();
    if input.len() < suffix_len {
        return input;
    }
    let split_idx = input.len() - suffix_len;
    if !input.is_char_boundary(split_idx) {
        return input;
    }
    let (prefix, tail) = input.split_at(split_idx);
    if tail.eq_ignore_ascii_case(suffix) {
        prefix
    } else {
        input
    }
}

fn strip_redundant_plan_suffix(slug: &str) -> &str {
    for suffix in ["-plan", "_plan"] {
        if let Some(prefix) = slug.strip_suffix(suffix) {
            if !prefix.is_empty() {
                return prefix;
            }
        }
    }
    slug
}

fn truncate_slug_at_boundary(slug: &str, max_len: usize) -> &str {
    if slug.len() <= max_len {
        return slug;
    }
    let prefix = slug.get(..max_len).unwrap_or(slug);
    if let Some(cut) = prefix.rfind(['-', '_']) {
        if cut > 0 {
            return prefix.get(..cut).unwrap_or(prefix);
        }
    }
    prefix
}

/// Extract all ATX Markdown headings (`#`..`######`) while skipping fenced code blocks
/// (`` ``` `` and `~~~`), returning `(level, raw_heading_text)` pairs in document order.
pub(super) fn extract_markdown_headings(markdown: &str) -> Vec<(u8, &str)> {
    let mut headings = Vec::new();
    let mut open_fence: Option<(u8, usize)> = None;

    for raw_line in markdown.lines() {
        let trimmed = raw_line.trim();
        if let Some((fence_byte, fence_len)) = open_fence {
            let count = trimmed
                .bytes()
                .take_while(|&byte| byte == fence_byte)
                .count();
            if count >= fence_len
                && trimmed
                    .get(count..)
                    .is_some_and(|rest| rest.trim().is_empty())
            {
                open_fence = None;
            }
            continue;
        }
        if let Some(&first_byte) = trimmed.as_bytes().first() {
            if matches!(first_byte, b'`' | b'~') {
                let count = trimmed
                    .bytes()
                    .take_while(|&byte| byte == first_byte)
                    .count();
                if count >= 3 {
                    // Backtick info strings cannot contain backticks per CommonMark.
                    let rest = trimmed.get(count..).unwrap_or_default();
                    if first_byte == b'~' || !rest.contains('`') {
                        open_fence = Some((first_byte, count));
                        continue;
                    }
                }
            }
        }

        let hashes = trimmed.bytes().take_while(|byte| *byte == b'#').count();
        if (1..=6).contains(&hashes) {
            let rest = trimmed.get(hashes..).unwrap_or_default();
            if rest.starts_with([' ', '\t']) {
                let heading = rest.trim();
                if !heading.is_empty() {
                    if let Ok(level) = u8::try_from(hashes) {
                        headings.push((level, heading));
                    }
                }
            }
        }
    }

    headings
}

fn first_level_one_heading(plan_content: &str) -> Option<&str> {
    extract_markdown_headings(plan_content)
        .into_iter()
        .find_map(|(level, heading)| (level == 1).then_some(heading))
}

fn sanitize_display_title(raw: &str) -> String {
    let mut cleaned = String::new();
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch.is_control() {
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(ch);
            prev_space = false;
        }
        if cleaned.len() >= MAX_PLAN_TITLE_LEN {
            break;
        }
    }
    cleaned.trim().to_owned()
}
