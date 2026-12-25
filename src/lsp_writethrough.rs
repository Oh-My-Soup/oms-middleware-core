//! Decoupled Post-Edit LSP Writethrough adapter (`[P1-09]`).
//!
//! Defines the zero-bloat [`PostEditDiagnosticsHook`] trait and [`LspWritethroughMiddleware`]
//! wrapper inside `oms-middleware-core` so `oms-middleware-core` takes ZERO Cargo dependency
//! on `oms-tool-lsp`, while `oms-next` wires its live LSP diagnostics ledger in ~10 lines.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{Arc, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, LogicalCallId, MiddlewareProposal,
    ModuleIdentity, PromptContribution, PromptRegion, SessionId, ToolInvocation, ToolOutput,
    TrustClass, TurnId,
};
use oms_sdk::{Middleware, SdkError, sanitize_terminal_text};
use serde::{Deserialize, Serialize};

use crate::path_extract::{MAX_EXTRACTED_PATHS, extract_paths_from_json};

/// Default maximum diagnostic lines surfaced per post-edit prompt contribution (`CS-37`).
pub const DEFAULT_MAX_POST_EDIT_DIAGNOSTICS: usize = 32;

/// Maximum pending edit invocations tracked between `before_tool_authorize` and completion (`CS-37`).
const MAX_PENDING_EDIT_TRACKERS: usize = 256;

/// Maximum queued post-edit prompt contributions per scope (`CS-37`).
const DEFAULT_MAX_LSP_QUEUED_PER_SCOPE: usize = 16;

/// Maximum queued post-edit prompt contributions globally (`CS-37`).
const DEFAULT_MAX_LSP_QUEUED_TOTAL: usize = 128;

/// Maximum cached rendered diagnostic blobs retained for `resolve_rendered_blob` (`CS-37`).
const MAX_RENDERED_BLOB_CACHE: usize = 128;

/// Lightweight diagnostic severity decoupled from `oms-tool-lsp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostEditDiagnosticSeverity {
    Error,
    Warning,
    Information,
    Hint,
}

impl PostEditDiagnosticSeverity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
            Self::Information => "info",
            Self::Hint => "hint",
        }
    }
}

/// Lightweight post-edit diagnostic record decoupled from `oms-tool-lsp`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostEditDiagnostic {
    pub relative_path: String,
    /// 1-based line number for display.
    pub line: u32,
    /// 1-based column number for display.
    pub column: u32,
    pub severity: PostEditDiagnosticSeverity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub message: String,
}

impl PostEditDiagnostic {
    /// Format a single sanitized diagnostic line (`path:line:col [severity] message`).
    pub fn format_line(&self) -> String {
        let clean_path = sanitize_terminal_text(&self.relative_path);
        let clean_msg = sanitize_terminal_text(self.message.trim());
        match &self.code {
            Some(code) if !code.trim().is_empty() => format!(
                "{clean_path}:{}:{} [{} {}] {clean_msg}",
                self.line,
                self.column,
                self.severity.as_str(),
                sanitize_terminal_text(code.trim())
            ),
            _ => format!(
                "{clean_path}:{}:{} [{}] {clean_msg}",
                self.line,
                self.column,
                self.severity.as_str()
            ),
        }
    }
}

/// One edited file target forwarded to [`PostEditDiagnosticsHook`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostEditFileTarget {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub turn_id: TurnId,
    pub logical_call_id: LogicalCallId,
    pub tool_id: String,
    pub path: String,
}

/// Diagnostics snapshot returned for one edited file by [`PostEditDiagnosticsHook`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostEditDiagnosticsReport {
    pub path: String,
    #[serde(default)]
    pub diagnostics: Vec<PostEditDiagnostic>,
    pub error_count: usize,
    pub warning_count: usize,
    #[serde(default)]
    pub timed_out: bool,
    #[serde(default)]
    pub incomplete: bool,
}

impl PostEditDiagnosticsReport {
    /// Construct a [`PostEditDiagnosticsReport`] with automatically tallied error/warning counts.
    pub fn from_diagnostics(path: impl Into<String>, diagnostics: Vec<PostEditDiagnostic>) -> Self {
        let mut error_count = 0usize;
        let mut warning_count = 0usize;
        for diag in &diagnostics {
            match diag.severity {
                PostEditDiagnosticSeverity::Error => {
                    error_count = error_count.saturating_add(1);
                }
                PostEditDiagnosticSeverity::Warning => {
                    warning_count = warning_count.saturating_add(1);
                }
                PostEditDiagnosticSeverity::Information | PostEditDiagnosticSeverity::Hint => {}
            }
        }
        Self {
            path: path.into(),
            diagnostics,
            error_count,
            warning_count,
            timed_out: false,
            incomplete: false,
        }
    }
}

/// Zero-bloat async hook notifying an LSP backend after file edits and fetching fresh diagnostics.
#[async_trait]
pub trait PostEditDiagnosticsHook: Send + Sync {
    async fn on_files_edited(
        &self,
        targets: &[PostEditFileTarget],
    ) -> Result<Vec<PostEditDiagnosticsReport>, SdkError>;
}

/// Configuration for [`LspWritethroughMiddleware`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspWritethroughConfig {
    /// Tool IDs considered file-mutating edits eligible for post-edit LSP writethrough.
    pub edit_tool_ids: BTreeSet<String>,
    /// Maximum diagnostic lines rendered into a single prompt contribution (`CS-37`).
    pub max_diagnostics_in_prompt: usize,
    /// Include `Warning` diagnostics in prompt contributions (`false` surfaces only `Error`s).
    pub include_warnings: bool,
    /// Placement region for emitted diagnostic [`PromptContribution`]s.
    pub prompt_placement: PromptRegion,
    /// Priority attached to emitted diagnostic [`PromptContribution`]s.
    pub prompt_priority: i32,
    /// When `true` (default), LSP backend errors are captured on [`LspWritethroughOutcome::hook_error`]
    /// rather than failing the already-completed edit call.
    pub fail_open_on_hook_error: bool,
}

impl Default for LspWritethroughConfig {
    fn default() -> Self {
        Self {
            edit_tool_ids: [
                "edit_file",
                "write_file",
                "patch_file",
                "apply_patch",
                "edit",
                "write",
                "fs_write",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            max_diagnostics_in_prompt: DEFAULT_MAX_POST_EDIT_DIAGNOSTICS,
            include_warnings: true,
            prompt_placement: PromptRegion::TurnLocalRecall,
            prompt_priority: 80,
            fail_open_on_hook_error: true,
        }
    }
}

/// Outcome returned by [`LspWritethroughMiddleware::after_tool_completed`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspWritethroughOutcome {
    pub inspected_paths: Vec<String>,
    pub reports: Vec<PostEditDiagnosticsReport>,
    pub total_errors: usize,
    pub total_warnings: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendered_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_contribution: Option<PromptContribution>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_error: Option<String>,
}

impl LspWritethroughOutcome {
    fn empty() -> Self {
        Self {
            inspected_paths: Vec::new(),
            reports: Vec::new(),
            total_errors: 0,
            total_warnings: 0,
            rendered_summary: None,
            prompt_contribution: None,
            hook_error: None,
        }
    }
}

type PendingEditKey = (SessionId, BranchId, LogicalCallId);

#[derive(Debug, Default)]
struct LspWritethroughState {
    pending_edits: BTreeMap<PendingEditKey, Vec<String>>,
    pending_order: VecDeque<PendingEditKey>,
    queued_contributions: VecDeque<PromptContribution>,
    rendered_blobs: BTreeMap<String, String>,
    rendered_blob_order: VecDeque<String>,
}

/// Decoupled Slot 5 [`Middleware`] that tracks edited file paths, triggers a
/// [`PostEditDiagnosticsHook`] after completed edits, and queues bounded diagnostic
/// [`PromptContribution`]s for the next turn.
pub struct LspWritethroughMiddleware {
    middleware_id: String,
    module_identity: ModuleIdentity,
    hook: Arc<dyn PostEditDiagnosticsHook>,
    config: LspWritethroughConfig,
    state: RwLock<LspWritethroughState>,
}

impl LspWritethroughMiddleware {
    /// Construct a new [`LspWritethroughMiddleware`] wrapping `hook`.
    pub fn new(
        module_identity: ModuleIdentity,
        hook: Arc<dyn PostEditDiagnosticsHook>,
        config: LspWritethroughConfig,
    ) -> Self {
        Self {
            middleware_id: "oms/middleware-core/lsp-writethrough".to_owned(),
            module_identity,
            hook,
            config,
            state: RwLock::new(LspWritethroughState::default()),
        }
    }

    /// Number of tracked in-flight edit invocations awaiting completion.
    pub fn pending_edit_count(&self) -> usize {
        self.state
            .read()
            .map_or(0, |guard| guard.pending_edits.len())
    }

    /// Number of buffered diagnostic [`PromptContribution`]s across all scopes.
    pub fn queued_contribution_count(&self) -> usize {
        self.state
            .read()
            .map_or(0, |guard| guard.queued_contributions.len())
    }

    /// Look up the rendered diagnostic text corresponding to an emitted [`BlobRef`].
    pub fn resolve_rendered_blob(&self, blob_ref: &BlobRef) -> Option<String> {
        self.state
            .read()
            .ok()
            .and_then(|guard| guard.rendered_blobs.get(blob_ref.as_str()).cloned())
    }

    /// Invoke post-edit LSP writethrough after a tool invocation completes.
    ///
    /// Skips errored tool outputs and non-edit tools cleanly; queues a bounded
    /// [`PromptContribution`] whenever diagnostics (errors, or warnings if enabled) are reported.
    pub async fn after_tool_completed(
        &self,
        invocation: &ToolInvocation,
        output: &ToolOutput,
    ) -> Result<LspWritethroughOutcome, SdkError> {
        let key: PendingEditKey = (
            invocation.session_id,
            invocation.branch_id,
            invocation.logical_call_id,
        );
        let tracked_paths = self
            .state
            .write()
            .ok()
            .and_then(|mut guard| {
                guard.pending_order.retain(|existing| existing != &key);
                guard.pending_edits.remove(&key)
            })
            .unwrap_or_default();

        if output.is_error || !self.config.edit_tool_ids.contains(&invocation.tool_id) {
            return Ok(LspWritethroughOutcome::empty());
        }

        let mut merged_paths = BTreeSet::new();
        for path in tracked_paths {
            if merged_paths.len() < MAX_EXTRACTED_PATHS {
                merged_paths.insert(path);
            }
        }
        for path in extract_paths_from_json(&invocation.arguments_json) {
            if merged_paths.len() < MAX_EXTRACTED_PATHS {
                merged_paths.insert(path);
            }
        }
        for path in extract_paths_from_json(&output.details_json) {
            if merged_paths.len() < MAX_EXTRACTED_PATHS {
                merged_paths.insert(path);
            }
        }

        if merged_paths.is_empty() {
            return Ok(LspWritethroughOutcome::empty());
        }

        let inspected_paths: Vec<String> = merged_paths.into_iter().collect();
        let targets: Vec<PostEditFileTarget> = inspected_paths
            .iter()
            .map(|path| PostEditFileTarget {
                session_id: invocation.session_id,
                branch_id: invocation.branch_id,
                turn_id: invocation.turn_id,
                logical_call_id: invocation.logical_call_id,
                tool_id: invocation.tool_id.clone(),
                path: path.clone(),
            })
            .collect();

        let reports = match self.hook.on_files_edited(&targets).await {
            Ok(reports) => reports,
            Err(err) => {
                if self.config.fail_open_on_hook_error {
                    return Ok(LspWritethroughOutcome {
                        inspected_paths,
                        reports: Vec::new(),
                        total_errors: 0,
                        total_warnings: 0,
                        rendered_summary: None,
                        prompt_contribution: None,
                        hook_error: Some(err.to_string()),
                    });
                }
                return Err(err);
            }
        };

        let mut total_errors = 0usize;
        let mut total_warnings = 0usize;
        let mut formatted_lines = Vec::new();
        let cap = self.config.max_diagnostics_in_prompt.max(1);

        for report in &reports {
            total_errors = total_errors.saturating_add(report.error_count);
            total_warnings = total_warnings.saturating_add(report.warning_count);
            for diag in &report.diagnostics {
                let include = match diag.severity {
                    PostEditDiagnosticSeverity::Error => true,
                    PostEditDiagnosticSeverity::Warning => self.config.include_warnings,
                    PostEditDiagnosticSeverity::Information | PostEditDiagnosticSeverity::Hint => {
                        false
                    }
                };
                if include && formatted_lines.len() < cap {
                    formatted_lines.push(diag.format_line());
                }
            }
        }

        if formatted_lines.is_empty() {
            return Ok(LspWritethroughOutcome {
                inspected_paths,
                reports,
                total_errors,
                total_warnings,
                rendered_summary: None,
                prompt_contribution: None,
                hook_error: None,
            });
        }

        let mut rendered = format!(
            "Post-edit LSP diagnostics ({total_errors} error(s), {total_warnings} warning(s)):"
        );
        for line in &formatted_lines {
            rendered.push_str("\n- ");
            rendered.push_str(line);
        }

        let digest = ContentDigest::sha256_of(rendered.as_bytes());
        let prefix = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
        let blob = BlobRef::new(format!("blob:lsp-diag:{prefix}"))?;
        let scope = ExecutionContextScope::Session {
            session_id: invocation.session_id,
            branch_id: invocation.branch_id,
        };
        let contribution = PromptContribution {
            module_identity: self.module_identity.clone(),
            contribution_id: format!("lsp-post-edit-{prefix}"),
            placement: self.config.prompt_placement,
            trust_class: TrustClass::TrustedStatic,
            priority: self.config.prompt_priority,
            scope,
            content_ref: blob.clone(),
            estimated_cost: (rendered.len() as u64).div_ceil(4).saturating_add(4),
            provenance: format!(
                "lsp_writethrough:call={}",
                invocation.logical_call_id.as_u64()
            ),
        };

        if let Ok(mut guard) = self.state.write() {
            let inner = &mut *guard;
            enqueue_bounded_contribution(
                &mut inner.queued_contributions,
                contribution.clone(),
                DEFAULT_MAX_LSP_QUEUED_PER_SCOPE,
                DEFAULT_MAX_LSP_QUEUED_TOTAL,
            );
            cache_rendered_blob(
                &mut inner.rendered_blobs,
                &mut inner.rendered_blob_order,
                blob.as_str(),
                rendered.clone(),
            );
        }

        Ok(LspWritethroughOutcome {
            inspected_paths,
            reports,
            total_errors,
            total_warnings,
            rendered_summary: Some(rendered),
            prompt_contribution: Some(contribution),
            hook_error: None,
        })
    }
}

#[async_trait]
impl Middleware for LspWritethroughMiddleware {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        if self.config.edit_tool_ids.contains(&invocation.tool_id) {
            let paths = extract_paths_from_json(&invocation.arguments_json);
            if !paths.is_empty() {
                let key: PendingEditKey = (
                    invocation.session_id,
                    invocation.branch_id,
                    invocation.logical_call_id,
                );
                if let Ok(mut guard) = self.state.write() {
                    if !guard.pending_edits.contains_key(&key) {
                        while guard.pending_edits.len() >= MAX_PENDING_EDIT_TRACKERS {
                            if let Some(oldest) = guard.pending_order.pop_front() {
                                guard.pending_edits.remove(&oldest);
                            } else {
                                break;
                            }
                        }
                        guard.pending_order.push_back(key);
                    }
                    guard.pending_edits.insert(key, paths);
                }
            }
        }
        Ok(MiddlewareProposal::AllowUnchanged)
    }

    async fn contribute_prompt(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        _scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let session_scope = ExecutionContextScope::Session {
            session_id,
            branch_id,
        };
        let mut guard = self
            .state
            .write()
            .map_err(|_| SdkError::Internal("LSP writethrough lock poisoned".into()))?;
        let mut matching = Vec::new();
        guard.queued_contributions.retain(|contrib| {
            if contrib.scope == session_scope {
                matching.push(contrib.clone());
                false
            } else {
                true
            }
        });
        Ok(matching)
    }
}

fn enqueue_bounded_contribution(
    queue: &mut VecDeque<PromptContribution>,
    contrib: PromptContribution,
    max_per_scope: usize,
    max_total: usize,
) {
    let mut scope_count = queue
        .iter()
        .filter(|queued| queued.scope == contrib.scope)
        .count();
    while scope_count >= max_per_scope {
        if let Some(pos) = queue
            .iter()
            .position(|queued| queued.scope == contrib.scope)
        {
            queue.remove(pos);
            scope_count = scope_count.saturating_sub(1);
        } else {
            break;
        }
    }
    while queue.len() >= max_total {
        queue.pop_front();
    }
    queue.push_back(contrib);
}

fn cache_rendered_blob(
    blobs: &mut BTreeMap<String, String>,
    order: &mut VecDeque<String>,
    key: &str,
    body: String,
) {
    if !blobs.contains_key(key) {
        while blobs.len() >= MAX_RENDERED_BLOB_CACHE {
            if let Some(oldest) = order.pop_front() {
                blobs.remove(&oldest);
            } else {
                break;
            }
        }
        order.push_back(key.to_owned());
    }
    blobs.insert(key.to_owned(), body);
}
