//! Approved-plan handoff payloads and lightweight Markdown `ToC` extraction for execution
//! turns and subagents.

use std::fmt::{self, Write as _};

use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, ModuleIdentity, PromptContribution,
    PromptRegion, RelativeResourcePath, SessionId, TrustClass,
};
use serde::{Deserialize, Serialize};

use crate::plan_mode::slug::PlanSlug;

/// One Markdown heading entry extracted from an approved plan for `ToC` navigation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanHeading {
    /// Heading depth (`1..=6`).
    pub level: u8,
    /// Clean heading text with inline Markdown formatting stripped.
    pub title: String,
}

/// Immutable handoff payload passing an R16-approved plan into execution turns and subagents.
///
/// Only constructible from [`crate::ApprovedPlan`] (all fields are private and deserialization is
/// intentionally unimplemented), preventing unapproved draft plans from ever leaking into
/// execution or subagent contexts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ApprovedPlanHandoff {
    proposal_id: String,
    session_id: SessionId,
    branch_id: BranchId,
    slug: PlanSlug,
    title: String,
    /// Canonical `local://<slug>-plan.md` reference URL.
    plan_url: String,
    /// Full approved plan Markdown content.
    content: String,
    /// SHA-256 digest of `content` matching the R16 approval binding.
    content_digest: ContentDigest,
    /// Optional workspace-relative autosave target (`.oms/plans/<slug>.md`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    autosave_path: Option<RelativeResourcePath>,
    /// Protected plan paths to preserve across subsequent compactions.
    protected_plan_paths: Vec<String>,
    /// Approval timestamp in Unix milliseconds.
    approved_at_unix_ms: u64,
}

pub(super) struct ApprovedPlanHandoffParts {
    pub(super) proposal_id: String,
    pub(super) session_id: SessionId,
    pub(super) branch_id: BranchId,
    pub(super) slug: PlanSlug,
    pub(super) title: String,
    pub(super) plan_url: String,
    pub(super) content: String,
    pub(super) content_digest: ContentDigest,
    pub(super) autosave_path: Option<RelativeResourcePath>,
    pub(super) protected_plan_paths: Vec<String>,
    pub(super) approved_at_unix_ms: u64,
}

impl ApprovedPlanHandoff {
    pub(super) fn from_approved(parts: ApprovedPlanHandoffParts) -> Self {
        Self {
            proposal_id: parts.proposal_id,
            session_id: parts.session_id,
            branch_id: parts.branch_id,
            slug: parts.slug,
            title: parts.title,
            plan_url: parts.plan_url,
            content: parts.content,
            content_digest: parts.content_digest,
            autosave_path: parts.autosave_path,
            protected_plan_paths: parts.protected_plan_paths,
            approved_at_unix_ms: parts.approved_at_unix_ms,
        }
    }

    /// Proposal identifier of the approved plan.
    pub fn proposal_id(&self) -> &str {
        &self.proposal_id
    }

    /// Session identifier bound to the approved plan.
    pub const fn session_id(&self) -> SessionId {
        self.session_id
    }

    /// Branch identifier bound to the approved plan.
    pub const fn branch_id(&self) -> BranchId {
        self.branch_id
    }

    /// Validated [`PlanSlug`] of the approved plan.
    pub const fn slug(&self) -> &PlanSlug {
        &self.slug
    }

    /// Human-readable title of the approved plan.
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Canonical `local://<slug>-plan.md` reference URL.
    pub fn plan_url(&self) -> &str {
        &self.plan_url
    }

    /// Full approved plan Markdown content.
    pub fn content(&self) -> &str {
        &self.content
    }

    /// SHA-256 digest of `content` matching the R16 approval binding.
    pub const fn content_digest(&self) -> &ContentDigest {
        &self.content_digest
    }

    /// Optional workspace-relative autosave target (`.oms/plans/<slug>.md`).
    pub const fn autosave_path(&self) -> Option<&RelativeResourcePath> {
        self.autosave_path.as_ref()
    }

    /// Protected plan paths to preserve across subsequent compactions.
    pub fn protected_plan_paths(&self) -> &[String] {
        &self.protected_plan_paths
    }

    /// Approval timestamp in Unix milliseconds.
    pub const fn approved_at_unix_ms(&self) -> u64 {
        self.approved_at_unix_ms
    }

    /// Render a deterministic Markdown execution handoff block for the main execution turn.
    pub fn render_execution_prompt(&self) -> String {
        let mut out = String::new();
        push_line(&mut out, format_args!("## Approved Plan: {}", self.title));
        push_line(
            &mut out,
            format_args!(
                "- Plan reference: `{}` (digest: `sha256:{}`)",
                self.plan_url,
                self.content_digest.as_hex()
            ),
        );
        if let Some(autosave) = &self.autosave_path {
            push_line(
                &mut out,
                format_args!("- Saved copy: `{}`", autosave.as_str()),
            );
        }
        out.push_str("\nFollow the approved plan below when executing changes:\n\n");
        out.push_str(self.content.trim_end());
        out.push('\n');
        out
    }

    /// Render a concise overall-plan reference block suitable for subagent handoff context.
    pub fn render_subagent_prompt(&self) -> String {
        let mut out = String::new();
        push_line(
            &mut out,
            format_args!(
                "## Overall Session Plan (`{}` — {})",
                self.plan_url, self.title
            ),
        );
        out.push_str(self.content.trim_end());
        out.push('\n');
        out
    }

    /// Build a typed [`PromptContribution`] referencing this approved plan for `PromptPlanner`.
    pub fn to_prompt_contribution(
        &self,
        module_identity: ModuleIdentity,
        scope: ExecutionContextScope,
        placement: PromptRegion,
        priority: i32,
    ) -> PromptContribution {
        let rendered = self.render_execution_prompt();
        let rendered_digest = ContentDigest::sha256_of(rendered.as_bytes());
        let content_ref = BlobRef::from_sha256_digest(&rendered_digest);
        PromptContribution {
            module_identity,
            contribution_id: format!("plan-handoff-{}", self.slug.as_str()),
            placement,
            trust_class: TrustClass::TrustedStatic,
            priority,
            scope,
            content_ref,
            estimated_cost: (rendered.len() as u64).div_ceil(4).saturating_add(8),
            provenance: format!(
                "plan_handoff:{}:{}",
                self.slug.as_str(),
                self.content_digest.as_hex()
            ),
        }
    }

    /// Extract Markdown headings (`#`..`######`) with lightweight inline formatting stripped.
    pub fn table_of_contents(&self) -> Vec<PlanHeading> {
        let mut headings = Vec::new();
        let mut in_fence = false;
        for raw_line in self.content.lines() {
            let trimmed = raw_line.trim();
            if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
                in_fence = !in_fence;
                continue;
            }
            if in_fence {
                continue;
            }
            let hashes = trimmed.bytes().take_while(|byte| *byte == b'#').count();
            if (1..=6).contains(&hashes) {
                let rest = trimmed.get(hashes..).unwrap_or_default();
                if rest.starts_with([' ', '\t']) {
                    let title = strip_inline_markdown(rest.trim());
                    if !title.is_empty() {
                        if let Ok(level) = u8::try_from(hashes) {
                            headings.push(PlanHeading { level, title });
                        }
                    }
                }
            }
        }
        headings
    }
}

/// Strip lightweight inline Markdown formatting (links, code spans, bold/italic/strikethrough)
/// for readable plan table-of-contents titles while keeping `snake_case` identifiers intact.
pub fn strip_inline_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut idx = 0usize;

    while let Some(&ch) = chars.get(idx) {
        if ch == '!' && chars.get(idx.saturating_add(1)) == Some(&'[') {
            if let Some((label, next_idx)) = parse_markdown_link(&chars, idx.saturating_add(1)) {
                out.push_str(&label);
                idx = next_idx;
                continue;
            }
        }
        if ch == '[' {
            if let Some((label, next_idx)) = parse_markdown_link(&chars, idx) {
                out.push_str(&label);
                idx = next_idx;
                continue;
            }
        }
        if ch == '`' || ch == '*' || ch == '~' {
            idx = idx.saturating_add(1);
            continue;
        }
        if ch == '_' {
            let prev_word = idx
                .checked_sub(1)
                .and_then(|prev| chars.get(prev))
                .is_some_and(|prev_ch| prev_ch.is_alphanumeric() || *prev_ch == '_');
            let next_word = chars
                .get(idx.saturating_add(1))
                .is_some_and(|next_ch| next_ch.is_alphanumeric() || *next_ch == '_');
            if prev_word && next_word {
                out.push('_');
            }
            idx = idx.saturating_add(1);
            continue;
        }
        out.push(ch);
        idx = idx.saturating_add(1);
    }

    let mut collapsed = String::with_capacity(out.len());
    let mut prev_ws = true;
    for ch in out.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                collapsed.push(' ');
                prev_ws = true;
            }
        } else {
            collapsed.push(ch);
            prev_ws = false;
        }
    }
    collapsed.trim().to_owned()
}

fn parse_markdown_link(chars: &[char], open_bracket: usize) -> Option<(String, usize)> {
    let mut cursor = open_bracket.checked_add(1)?;
    let mut label = String::new();
    while let Some(&ch) = chars.get(cursor) {
        if ch == ']' {
            break;
        }
        label.push(ch);
        cursor = cursor.checked_add(1)?;
    }
    if chars.get(cursor) != Some(&']') {
        return None;
    }
    let after_bracket = cursor.checked_add(1)?;
    let close_delim = match chars.get(after_bracket) {
        Some(&'(') => ')',
        Some(&'[') => ']',
        _ => return None,
    };
    let mut end = after_bracket.checked_add(1)?;
    while let Some(&ch) = chars.get(end) {
        if ch == close_delim {
            return Some((label, end.checked_add(1)?));
        }
        end = end.checked_add(1)?;
    }
    None
}

fn push_line(out: &mut String, args: fmt::Arguments<'_>) {
    #[expect(
        clippy::let_underscore_must_use,
        reason = "writing into a String is infallible"
    )]
    let _ = out.write_fmt(args);
    out.push('\n');
}
