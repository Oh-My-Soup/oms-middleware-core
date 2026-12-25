//! Explicit `/shake [elide|images|thinking]` modes and deterministic [`ShakeDelta`] accounting.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    str::FromStr,
};

use oms_contracts::{CanonicalMessage, ContentDigest, ProjectionConstraints};
use serde::{Deserialize, Serialize};

use crate::{
    error::MiddlewareError,
    shake::{
        CompactionOverlay, EntryOverlayAction,
        cost::{
            estimate_message_bytes, estimate_message_cost, estimate_transcript_bytes,
            estimate_transcript_tokens,
        },
        projection::project_message_for_action,
    },
};

/// Exact placeholder written over a superseded read result (preserving atomic call pairing).
pub const SUPERSEDED_READ_NOTICE: &str = "[Superseded by a newer read or edit of this file]";

/// Exact placeholder written over a pruned contextually-useless tool result.
pub const USELESS_RESULT_NOTICE: &str = "[Uneventful result elided]";

/// Placeholder emitted when stripping images empties a message completely.
pub const IMAGE_REMOVED_NOTICE: &str = "[image removed by /shake images]";

/// Placeholder emitted when stripping unsigned reasoning empties a message completely.
pub const THINKING_REMOVED_NOTICE: &str = "[thinking removed by /shake thinking]";

/// Default number of newest transcript entries preserved verbatim during unbudgeted `/shake elide`.
pub const DEFAULT_SHAKE_PROTECT_RECENT_ENTRIES: usize = 2;

/// Explicit shake compaction mode matching `/shake [elide|images|thinking]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShakeMode {
    /// Surgical elision: stale-read superseding, useless-result pruning, and structural compaction.
    #[default]
    Elide,
    /// Strip `ImageRef` content blocks while keeping text and tool call/result pairing intact.
    Images,
    /// Drop unsigned reasoning blocks while preserving cryptographically signed reasoning verbatim.
    Thinking,
}

impl ShakeMode {
    /// Canonical lowercase slash-command mode name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Elide => "elide",
            Self::Images => "images",
            Self::Thinking => "thinking",
        }
    }

    /// Parse `/shake [elide|images|thinking]` arguments; empty input defaults to [`Self::Elide`].
    pub fn parse_slash_arg(raw: &str) -> Result<Self, MiddlewareError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Self::Elide);
        }
        Self::from_str(trimmed)
    }
}

impl fmt::Display for ShakeMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for ShakeMode {
    type Err = MiddlewareError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "elide" => Ok(Self::Elide),
            "images" => Ok(Self::Images),
            "thinking" => Ok(Self::Thinking),
            other => Err(MiddlewareError::InvalidConstraint(format!(
                "unknown /shake mode `{other}` (expected `elide`, `images`, or `thinking`)"
            ))),
        }
    }
}

/// Immutable per-entry edit recorded inside a [`ShakeDelta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ShakeEdit {
    /// Earlier read result replaced because a fresher read or edit to the same path exists.
    SupersededRead {
        entry_id: u64,
        path: String,
        superseded_by_entry_id: u64,
        tokens_saved: u64,
        bytes_saved: u64,
    },
    /// Contextually useless non-error tool result replaced with a compact notice.
    UselessResultPruned {
        entry_id: u64,
        tool_name: String,
        reason: String,
        tokens_saved: u64,
        bytes_saved: u64,
    },
    /// One or more `ImageRef` blocks stripped by `/shake images`.
    ImagesStripped {
        entry_id: u64,
        images_removed: usize,
        tokens_saved: u64,
        bytes_saved: u64,
    },
    /// Unsigned reasoning blocks stripped by `/shake thinking` (signed blocks preserved).
    ThinkingStripped {
        entry_id: u64,
        blocks_removed: usize,
        signed_blocks_kept: usize,
        tokens_saved: u64,
        bytes_saved: u64,
    },
    /// Dead-weight entry dropped completely during Stage 1.
    DeadWeightDropped {
        entry_id: u64,
        reason: String,
        tokens_saved: u64,
        bytes_saved: u64,
    },
    /// Oversized entry head/tail structurally trimmed during Stage 2.
    StructurallyTrimmed {
        entry_id: u64,
        tokens_saved: u64,
        bytes_saved: u64,
    },
    /// Atomic `(tool_call, tool_result)` exchange collapsed into a stub pair during Stage 3.
    AtomicExchangeCollapsed {
        group_entry_ids: Vec<u64>,
        tokens_saved: u64,
        bytes_saved: u64,
    },
    /// Long non-protected prose trimmed during Stage 4.
    DeepProseTrimmed {
        entry_id: u64,
        tokens_saved: u64,
        bytes_saved: u64,
    },
}

/// Deterministic accounting and replay delta emitted by a shake pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShakeDelta {
    pub mode: ShakeMode,
    pub source_revision: u64,
    pub recorded_at_unix_ms: u64,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub tokens_saved: u64,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub bytes_saved: u64,
    pub items_elided: usize,
    pub superseded_reads_elided: usize,
    pub useless_results_pruned: usize,
    pub images_removed: usize,
    pub thinking_blocks_removed: usize,
    pub thinking_blocks_kept: usize,
    pub tool_results_trimmed: usize,
    pub exchanges_collapsed: usize,
    pub prose_trimmed: usize,
    pub edits: Vec<ShakeEdit>,
    pub delta_digest: ContentDigest,
}

impl ShakeDelta {
    /// Returns `true` when no items were modified or elided by this shake pass.
    pub const fn is_noop(&self) -> bool {
        self.items_elided == 0 && self.edits.is_empty()
    }

    /// Render a concise single-line accounting summary for status bars or CLI output.
    pub fn format_summary(&self) -> String {
        if self.is_noop() {
            return format!(
                "shake ({}): nothing eligible to compact (retained {} tokens / {} bytes).",
                self.mode, self.tokens_after, self.bytes_after
            );
        }
        format!(
            "shake ({}): elided {} item(s), saved {} tokens ({} -> {}) and {} bytes ({} -> {}) [superseded_reads={}, useless={}, images={}, thinking_removed={}, thinking_kept={}, trimmed={}, collapsed={}, prose={}].",
            self.mode,
            self.items_elided,
            self.tokens_saved,
            self.tokens_before,
            self.tokens_after,
            self.bytes_saved,
            self.bytes_before,
            self.bytes_after,
            self.superseded_reads_elided,
            self.useless_results_pruned,
            self.images_removed,
            self.thinking_blocks_removed,
            self.thinking_blocks_kept,
            self.tool_results_trimmed,
            self.exchanges_collapsed,
            self.prose_trimmed,
        )
    }

    pub(super) fn finalize(mut self) -> Self {
        self.tokens_saved = self.tokens_before.saturating_sub(self.tokens_after);
        self.bytes_saved = self.bytes_before.saturating_sub(self.bytes_after);
        let digest_payload = serde_json::to_vec(&(
            self.mode,
            self.source_revision,
            self.tokens_before,
            self.tokens_after,
            self.bytes_before,
            self.bytes_after,
            self.items_elided,
            &self.edits,
        ))
        .unwrap_or_default();
        self.delta_digest = ContentDigest::sha256_of(&digest_payload);
        self
    }
}

/// Input parameters for [`crate::ShakeCompaction::shake_mode`].
#[derive(Debug, Clone)]
pub struct ShakeModeRequest {
    /// Explicit shake mode (`/shake [elide|images|thinking]`).
    pub mode: ShakeMode,
    /// Revision the caller observed when requesting shake.
    pub source_revision: u64,
    /// Authoritative current revision of the session transcript.
    pub current_revision: u64,
    /// Caller-supplied timestamp for deterministic [`ShakeDelta`] provenance.
    pub recorded_at_unix_ms: u64,
    /// Optional context token limit. When `Some(limit)` in [`ShakeMode::Elide`], runs the full
    /// 4-stage hysteresis compaction planner if stale/useless pruning alone does not reach 80%.
    pub context_limit: Option<u64>,
    /// Provider-supplied projection constraints (`protected_spans`, `atomic_exchange_groups`, etc.).
    pub constraints: ProjectionConstraints,
    /// Number of newest entries kept verbatim as active working state during unbudgeted elide.
    pub protect_recent_entries: usize,
    /// Tool names exempt from stale-read superseding and useless-result pruning (e.g. `"skill"`).
    pub protected_tools: BTreeSet<String>,
    /// Optional explicit dead-weight entry IDs eligible for Stage 1 removal.
    pub dead_weight_entry_ids: BTreeSet<u64>,
    /// Optional explicit per-entry token cost overrides keyed by `CanonicalMessage::entry_id`.
    pub entry_costs: BTreeMap<u64, u64>,
}

impl ShakeModeRequest {
    /// Construct a default [`ShakeModeRequest`] for `mode` at `revision`.
    pub fn new(mode: ShakeMode, revision: u64, recorded_at_unix_ms: u64) -> Self {
        Self {
            mode,
            source_revision: revision,
            current_revision: revision,
            recorded_at_unix_ms,
            context_limit: None,
            constraints: ProjectionConstraints::default(),
            protect_recent_entries: DEFAULT_SHAKE_PROTECT_RECENT_ENTRIES,
            protected_tools: BTreeSet::from(["skill".to_owned()]),
            dead_weight_entry_ids: BTreeSet::new(),
            entry_costs: BTreeMap::new(),
        }
    }
}

/// Immutable result produced by [`crate::ShakeCompaction::shake_mode`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShakeModeOutcome {
    pub mode: ShakeMode,
    /// Newly projected transcript slice (input messages are never mutated).
    pub projected_messages: Vec<CanonicalMessage>,
    /// Deterministic accounting and replay delta for this shake pass.
    pub delta: ShakeDelta,
    /// Underlying [`CompactionOverlay`] when budgeted 4-stage compaction executed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay: Option<CompactionOverlay>,
}

impl CompactionOverlay {
    /// Build a deterministic [`ShakeDelta`] accounting for tokens saved, bytes saved, and every
    /// item elided or transformed by this [`CompactionOverlay`] over `original`.
    pub fn to_shake_delta(
        &self,
        original: &[CanonicalMessage],
        recorded_at_unix_ms: u64,
    ) -> ShakeDelta {
        let projected = self.apply(original);
        let tokens_before = estimate_transcript_tokens(original).max(self.initial_cost);
        let tokens_after = estimate_transcript_tokens(&projected);
        let bytes_before = estimate_transcript_bytes(original);
        let bytes_after = estimate_transcript_bytes(&projected);

        let mut edits = Vec::new();
        let mut items_elided = 0usize;
        let mut tool_results_trimmed = 0usize;
        let mut exchanges_collapsed = 0usize;
        let mut prose_trimmed = 0usize;
        let mut collapsed_recorded = BTreeSet::new();

        for msg in original {
            let Some(action) = self.entry_actions.get(&msg.entry_id) else {
                continue;
            };
            let before_tokens = estimate_message_cost(msg);
            let before_bytes = estimate_message_bytes(msg);
            let after_msg = project_message_for_action(msg, action);
            let after_tokens = after_msg.as_ref().map_or(0, estimate_message_cost);
            let after_bytes = after_msg.as_ref().map_or(0, estimate_message_bytes);
            let tokens_saved = before_tokens.saturating_sub(after_tokens);
            let bytes_saved = before_bytes.saturating_sub(after_bytes);

            match action {
                EntryOverlayAction::Retained { .. } => {}
                EntryOverlayAction::DroppedDeadWeight { reason, .. } => {
                    items_elided = items_elided.saturating_add(1);
                    edits.push(ShakeEdit::DeadWeightDropped {
                        entry_id: msg.entry_id,
                        reason: reason.clone(),
                        tokens_saved,
                        bytes_saved,
                    });
                }
                EntryOverlayAction::StructurallyTrimmed { .. } => {
                    items_elided = items_elided.saturating_add(1);
                    tool_results_trimmed = tool_results_trimmed.saturating_add(1);
                    edits.push(ShakeEdit::StructurallyTrimmed {
                        entry_id: msg.entry_id,
                        tokens_saved,
                        bytes_saved,
                    });
                }
                EntryOverlayAction::CollapsedAtomicExchange {
                    group_entry_ids, ..
                } => {
                    if collapsed_recorded.insert(group_entry_ids.clone()) {
                        items_elided = items_elided.saturating_add(1);
                        exchanges_collapsed = exchanges_collapsed.saturating_add(1);
                        let mut grp_tokens_saved = 0u64;
                        let mut grp_bytes_saved = 0u64;
                        for &member_id in group_entry_ids {
                            if let Some(member_msg) =
                                original.iter().find(|cand| cand.entry_id == member_id)
                            {
                                let member_after = self
                                    .entry_actions
                                    .get(&member_id)
                                    .and_then(|act| project_message_for_action(member_msg, act));
                                grp_tokens_saved = grp_tokens_saved.saturating_add(
                                    estimate_message_cost(member_msg).saturating_sub(
                                        member_after.as_ref().map_or(0, estimate_message_cost),
                                    ),
                                );
                                grp_bytes_saved = grp_bytes_saved.saturating_add(
                                    estimate_message_bytes(member_msg).saturating_sub(
                                        member_after.as_ref().map_or(0, estimate_message_bytes),
                                    ),
                                );
                            }
                        }
                        edits.push(ShakeEdit::AtomicExchangeCollapsed {
                            group_entry_ids: group_entry_ids.clone(),
                            tokens_saved: grp_tokens_saved,
                            bytes_saved: grp_bytes_saved,
                        });
                    }
                }
                EntryOverlayAction::DeepProseTrimmed { .. } => {
                    items_elided = items_elided.saturating_add(1);
                    prose_trimmed = prose_trimmed.saturating_add(1);
                    edits.push(ShakeEdit::DeepProseTrimmed {
                        entry_id: msg.entry_id,
                        tokens_saved,
                        bytes_saved,
                    });
                }
            }
        }

        ShakeDelta {
            mode: ShakeMode::Elide,
            source_revision: self.source_revision,
            recorded_at_unix_ms,
            tokens_before,
            tokens_after,
            tokens_saved: 0,
            bytes_before,
            bytes_after,
            bytes_saved: 0,
            items_elided,
            superseded_reads_elided: 0,
            useless_results_pruned: 0,
            images_removed: 0,
            thinking_blocks_removed: 0,
            thinking_blocks_kept: 0,
            tool_results_trimmed,
            exchanges_collapsed,
            prose_trimmed,
            edits,
            delta_digest: ContentDigest::sha256_of(b""),
        }
        .finalize()
    }
}
