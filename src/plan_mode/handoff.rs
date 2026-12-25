//! Approved-plan handoff payloads and lightweight Markdown `ToC` extraction for execution
//! turns and subagents.

use std::fmt::{self, Write as _};

use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, ModuleIdentity, PromptContribution,
    PromptRegion, RelativeResourcePath, SessionId, TrustClass,
};
use serde::{Deserialize, Serialize};

use crate::plan_mode::{
    ApprovedPlan,
    protection::PlanCompactionProtection,
    slug::{PlanSlug, extract_markdown_headings},
};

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

impl ApprovedPlanHandoff {
    pub(super) fn from_approved(approved: &ApprovedPlan) -> Self {
        let autosave_path = approved
            .autosave_payload()
            .map(|payload| payload.relative_path.clone());
        let protection =
            PlanCompactionProtection::from_sandbox(approved.sandbox(), autosave_path.as_ref());
        Self {
            proposal_id: approved.proposal_id().to_owned(),
            session_id: approved.session_id(),
            branch_id: approved.branch_id(),
            slug: approved.sandbox().slug().clone(),
            title: approved.title().to_owned(),
            plan_url: approved.sandbox().local_url().to_owned(),
            content: approved.content().to_owned(),
            content_digest: approved.content_digest().clone(),
            autosave_path,
            protected_plan_paths: protection.protected_plan_paths,
            approved_at_unix_ms: approved.approved_at_unix_ms(),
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
        self.to_prompt_contribution_with_bytes(module_identity, scope, placement, priority)
            .0
    }

    /// Build a typed [`PromptContribution`] together with its exact UTF-8 payload bytes so a
    /// contribution blob loader can serve and SHA-256-verify the referenced content.
    pub fn to_prompt_contribution_with_bytes(
        &self,
        module_identity: ModuleIdentity,
        scope: ExecutionContextScope,
        placement: PromptRegion,
        priority: i32,
    ) -> (PromptContribution, Vec<u8>) {
        let rendered = self.render_execution_prompt();
        let bytes = rendered.into_bytes();
        let rendered_digest = ContentDigest::sha256_of(&bytes);
        let content_ref = BlobRef::from_sha256_digest(&rendered_digest);
        let contribution = PromptContribution {
            module_identity,
            contribution_id: format!("plan-handoff-{}", self.slug.as_str()),
            placement,
            trust_class: TrustClass::TrustedStatic,
            priority,
            scope,
            content_ref,
            estimated_cost: (bytes.len() as u64).div_ceil(4).saturating_add(8),
            provenance: format!(
                "plan_handoff:{}:{}",
                self.slug.as_str(),
                self.content_digest.as_hex()
            ),
        };
        (contribution, bytes)
    }

    /// Extract Markdown headings (`#`..`######`) with lightweight inline formatting stripped.
    pub fn table_of_contents(&self) -> Vec<PlanHeading> {
        extract_markdown_headings(&self.content)
            .into_iter()
            .filter_map(|(level, raw_title)| {
                let title = strip_inline_markdown(raw_title);
                (!title.is_empty()).then_some(PlanHeading { level, title })
            })
            .collect()
    }
}

/// Strip lightweight inline Markdown formatting (links, code spans, bold/italic/strikethrough)
/// for readable plan table-of-contents titles while keeping `snake_case` identifiers intact.
pub fn strip_inline_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut links = LinkScanner::new();
    // The link whose label is being read.
    let mut open_link: Option<Link> = None;
    let mut idx = 0usize;

    while let Some(&ch) = chars.get(idx) {
        if let Some(link) = open_link.filter(|link| link.label_end == idx) {
            open_link = None;
            idx = link.end;
            continue;
        }
        let bracket = if ch == '!' {
            idx.saturating_add(1)
        } else {
            idx
        };
        if open_link.is_none() && chars.get(bracket) == Some(&'[') {
            open_link = links.parse(&chars, bracket);
            if open_link.is_some() {
                idx = bracket.saturating_add(1);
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

/// A Markdown link or image: `[label](target)` or `[label][reference]`.
#[derive(Clone, Copy)]
struct Link {
    /// Index of the `]` that ends the label.
    label_end: usize,
    /// Index after the whole link.
    end: usize,
}

/// Finds the links of one text from left to right, and reads that text only once for all of them.
struct LinkScanner {
    labels: DelimiterScan,
    targets: DelimiterScan,
    references: DelimiterScan,
}

impl LinkScanner {
    const fn new() -> Self {
        Self {
            labels: DelimiterScan::new(']'),
            targets: DelimiterScan::new(')'),
            references: DelimiterScan::new(']'),
        }
    }

    /// The link whose label starts at `open_bracket`, which must not shrink from call to call.
    fn parse(&mut self, chars: &[char], open_bracket: usize) -> Option<Link> {
        let label_end = self.labels.find(chars, open_bracket.checked_add(1)?)?;
        let after_label = label_end.checked_add(1)?;
        let end = match chars.get(after_label)? {
            '(' => &mut self.targets,
            '[' => &mut self.references,
            _ => return None,
        }
        .find(chars, after_label.checked_add(1)?)?;
        Some(Link {
            label_end,
            end: end.checked_add(1)?,
        })
    }
}

/// Search for one delimiter that goes on where the last search stopped.
struct DelimiterScan {
    delimiter: char,
    position: usize,
}

impl DelimiterScan {
    const fn new(delimiter: char) -> Self {
        Self {
            delimiter,
            position: 0,
        }
    }

    /// Index of the first delimiter at or after `start`, which must not shrink from call to call.
    fn find(&mut self, chars: &[char], start: usize) -> Option<usize> {
        self.position = self.position.max(start);
        while *chars.get(self.position)? != self.delimiter {
            self.position = self.position.saturating_add(1);
        }
        Some(self.position)
    }
}

fn push_line(out: &mut String, args: fmt::Arguments<'_>) {
    if out.write_fmt(args).is_ok() {
        out.push('\n');
    }
}
