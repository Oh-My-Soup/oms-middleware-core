//! Decoupled Board Turf Write-Guard adapter (`[P1-09]`).
//!
//! Defines the zero-bloat [`TurfWriteGuardHook`] trait and [`BoardWriteGuardMiddleware`]
//! wrapper inside `oms-middleware-core` so `oms-middleware-core` takes ZERO Cargo dependency
//! on `oms-tool-board`, while `oms-next` wires its `BoardStore::may_write` check in ~10 lines.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{Arc, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, CapabilitySpec, ContentDigest, ExecutionContextScope, LogicalCallId,
    MiddlewareProposal, ModuleIdentity, PromptContribution, PromptRegion, SchedulingClass,
    SessionId, ToolInvocation, TrustClass, TurnId,
};
use oms_sdk::{Middleware, SdkError};
use serde::{Deserialize, Serialize};

use crate::path_extract::extract_paths_from_json;

/// Default scope prefix prepended to extracted file paths (matches `oms-tool-board`).
pub const DEFAULT_BOARD_SCOPE_PREFIX: &str = "file:";

/// Default fallback scope checked when a mutating tool does not specify explicit file paths.
pub const DEFAULT_BOARD_FALLBACK_SCOPE: &str = "board:*";

/// Maximum queued board-guard guidance contributions per scope (`CS-37`).
const MAX_GUARD_QUEUED_PER_SCOPE: usize = 16;

/// Maximum queued board-guard guidance contributions globally (`CS-37`).
const MAX_GUARD_QUEUED_TOTAL: usize = 128;

/// Maximum cached rendered guidance blobs (`CS-37`).
const MAX_GUARD_RENDERED_BLOBS: usize = 128;

/// Structured write-permission check request forwarded to [`TurfWriteGuardHook`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurfWriteRequest {
    pub session_id: SessionId,
    pub branch_id: BranchId,
    pub turn_id: TurnId,
    pub logical_call_id: LogicalCallId,
    pub tool_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_handle: Option<String>,
    pub target_scopes: Vec<String>,
    pub scheduling_class: SchedulingClass,
}

/// Lightweight governance block reason decoupled from `oms-tool-board`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TurfBlockKind {
    Halt {
        scope: String,
        halted_by: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    Dibs {
        holder: String,
        locked_scope: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expires_at_ms: Option<u64>,
    },
    Concern {
        holder: String,
        scope: String,
        reason: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        until_ms: Option<u64>,
    },
    AgentBanned {
        handle: String,
    },
    Other {
        reason: String,
    },
}

impl TurfBlockKind {
    pub fn describe(&self) -> String {
        match self {
            Self::Halt {
                scope,
                halted_by,
                reason,
            } => match reason {
                Some(detail) => format!("HALT on `{scope}` by `{halted_by}`: {detail}"),
                None => format!("HALT on `{scope}` by `{halted_by}`"),
            },
            Self::Dibs {
                holder,
                locked_scope,
                ..
            } => format!("DIBS lock on `{locked_scope}` held by `{holder}`"),
            Self::Concern {
                holder,
                scope,
                reason,
                ..
            } => format!("CONCERN hold on `{scope}` by `{holder}`: {reason}"),
            Self::AgentBanned { handle } => format!("agent `{handle}` is banned"),
            Self::Other { reason } => reason.clone(),
        }
    }
}

/// Decision returned by [`TurfWriteGuardHook::check_write`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurfWriteDecision {
    pub allowed: bool,
    pub hard_denial: bool,
    #[serde(default)]
    pub blocks: Vec<TurfBlockKind>,
    #[serde(default)]
    pub reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guidance_prompt: Option<String>,
}

impl TurfWriteDecision {
    /// Permit the mutating tool call unchanged.
    pub const fn allow() -> Self {
        Self {
            allowed: true,
            hard_denial: false,
            blocks: Vec::new(),
            reasons: Vec::new(),
            guidance_prompt: None,
        }
    }

    /// Deny the mutating tool call with structured turf block reasons.
    pub fn deny(blocks: Vec<TurfBlockKind>, reasons: Vec<String>, hard_denial: bool) -> Self {
        Self {
            allowed: false,
            hard_denial,
            blocks,
            reasons,
            guidance_prompt: None,
        }
    }

    /// Attach optional coordination guidance queued as a [`PromptContribution`] when blocked.
    pub fn with_guidance(mut self, guidance: impl Into<String>) -> Self {
        self.guidance_prompt = Some(guidance.into());
        self
    }
}

/// Zero-bloat async write-guard hook backed by a turf governance store (e.g. `oms-tool-board`).
#[async_trait]
pub trait TurfWriteGuardHook: Send + Sync {
    async fn check_write(&self, request: &TurfWriteRequest) -> Result<TurfWriteDecision, SdkError>;
}

/// Configuration for [`BoardWriteGuardMiddleware`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoardWriteGuardConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_handle: Option<String>,
    pub scope_prefix: String,
    pub fallback_scope_when_unknown: String,
    pub guarded_write_tools: BTreeSet<String>,
    pub guarded_exec_tools: BTreeSet<String>,
    /// Fail closed (`DenyEffect`) if the underlying hook returns an error (default `true`, `CS-34`).
    pub fail_closed_on_hook_error: bool,
    pub prompt_placement: PromptRegion,
    pub prompt_priority: i32,
}

impl Default for BoardWriteGuardConfig {
    fn default() -> Self {
        Self {
            agent_handle: None,
            scope_prefix: DEFAULT_BOARD_SCOPE_PREFIX.to_owned(),
            fallback_scope_when_unknown: DEFAULT_BOARD_FALLBACK_SCOPE.to_owned(),
            guarded_write_tools: [
                "write_file",
                "edit_file",
                "patch_file",
                "apply_patch",
                "delete_file",
                "rename_file",
                "write",
                "edit",
                "fs_write",
                "fs_remove",
                "fs_rename",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            guarded_exec_tools: ["shell", "bash", "exec", "run_command"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            fail_closed_on_hook_error: true,
            prompt_placement: PromptRegion::TurnLocalRecall,
            prompt_priority: 95,
        }
    }
}

#[derive(Debug, Default)]
struct BoardGuardState {
    tool_classes: BTreeMap<String, SchedulingClass>,
    queued_contributions: VecDeque<PromptContribution>,
    rendered_blobs: BTreeMap<String, String>,
    rendered_blob_order: VecDeque<String>,
}

/// Decoupled Slot 5 [`Middleware`] enforcing Board turf write governance (`HALT`, `DIBS`,
/// `CONCERN`, bans) before mutating or executing tools run.
pub struct BoardWriteGuardMiddleware {
    middleware_id: String,
    module_identity: ModuleIdentity,
    hook: Arc<dyn TurfWriteGuardHook>,
    config: BoardWriteGuardConfig,
    state: RwLock<BoardGuardState>,
}

impl BoardWriteGuardMiddleware {
    /// Construct a [`BoardWriteGuardMiddleware`] wrapping `hook`.
    pub fn new(
        module_identity: ModuleIdentity,
        hook: Arc<dyn TurfWriteGuardHook>,
        config: BoardWriteGuardConfig,
    ) -> Self {
        let mut tool_classes = BTreeMap::new();
        for read_tool in [
            "read_file",
            "list_dir",
            "grep",
            "find",
            "search",
            "glob",
            "read",
            "inspect",
        ] {
            tool_classes.insert(read_tool.to_owned(), SchedulingClass::Read);
        }
        for write_tool in &config.guarded_write_tools {
            tool_classes.insert(write_tool.clone(), SchedulingClass::Write);
        }
        for exec_tool in &config.guarded_exec_tools {
            tool_classes.insert(exec_tool.clone(), SchedulingClass::Exec);
        }

        Self {
            middleware_id: "oms/middleware-core/board-write-guard".to_owned(),
            module_identity,
            hook,
            config,
            state: RwLock::new(BoardGuardState {
                tool_classes,
                queued_contributions: VecDeque::new(),
                rendered_blobs: BTreeMap::new(),
                rendered_blob_order: VecDeque::new(),
            }),
        }
    }

    /// Register an explicit `tool_id -> SchedulingClass` override.
    pub fn register_tool_class(&self, tool_id: impl Into<String>, class: SchedulingClass) {
        if let Ok(mut guard) = self.state.write() {
            guard.tool_classes.insert(tool_id.into(), class);
        }
    }

    /// Number of queued governance guidance contributions across all scopes.
    pub fn queued_contribution_count(&self) -> usize {
        self.state
            .read()
            .map_or(0, |guard| guard.queued_contributions.len())
    }

    /// Look up the rendered guidance text associated with an emitted [`BlobRef`].
    pub fn resolve_rendered_blob(&self, blob_ref: &BlobRef) -> Option<String> {
        self.state
            .read()
            .ok()
            .and_then(|guard| guard.rendered_blobs.get(blob_ref.as_str()).cloned())
    }

    fn classify_invocation(&self, invocation: &ToolInvocation) -> SchedulingClass {
        let mut class = self
            .state
            .read()
            .ok()
            .and_then(|guard| guard.tool_classes.get(&invocation.tool_id).copied())
            .unwrap_or(SchedulingClass::Read);

        // Upgrade class whenever mutating or exec capabilities are granted (anti-spoofing).
        for capability in &invocation.granted_capabilities {
            let cap_class = capability_scheduling_class(capability);
            if class_rank(cap_class) > class_rank(class) {
                class = cap_class;
            }
        }
        class
    }

    fn build_target_scopes(&self, invocation: &ToolInvocation) -> Vec<String> {
        let paths = extract_paths_from_json(&invocation.arguments_json);
        if paths.is_empty() {
            return vec![self.config.fallback_scope_when_unknown.clone()];
        }
        paths
            .into_iter()
            .map(|path| {
                if path.contains(':') {
                    path
                } else {
                    format!("{}{path}", self.config.scope_prefix)
                }
            })
            .collect()
    }
}

#[async_trait]
impl Middleware for BoardWriteGuardMiddleware {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        let class = self.classify_invocation(invocation);
        if class == SchedulingClass::Read {
            return Ok(MiddlewareProposal::AllowUnchanged);
        }

        let target_scopes = self.build_target_scopes(invocation);
        let request = TurfWriteRequest {
            session_id: invocation.session_id,
            branch_id: invocation.branch_id,
            turn_id: invocation.turn_id,
            logical_call_id: invocation.logical_call_id,
            tool_id: invocation.tool_id.clone(),
            agent_handle: self.config.agent_handle.clone(),
            target_scopes,
            scheduling_class: class,
        };

        let decision = match self.hook.check_write(&request).await {
            Ok(decision) => decision,
            Err(err) => {
                if self.config.fail_closed_on_hook_error {
                    return Ok(MiddlewareProposal::DenyEffect {
                        reason: format!(
                            "Board turf write-guard failed closed for `{}`: {err}",
                            invocation.tool_id
                        ),
                        hard_denial: true,
                    });
                }
                return Ok(MiddlewareProposal::AllowUnchanged);
            }
        };

        if decision.allowed && decision.blocks.is_empty() {
            return Ok(MiddlewareProposal::AllowUnchanged);
        }

        let mut summary_parts = decision.reasons.clone();
        if summary_parts.is_empty() {
            summary_parts.extend(decision.blocks.iter().map(TurfBlockKind::describe));
        }
        let reason = if summary_parts.is_empty() {
            format!(
                "Board turf write-guard denied `{}` on {:?}",
                invocation.tool_id, request.target_scopes
            )
        } else {
            format!(
                "Board turf write-guard denied `{}`: {}",
                invocation.tool_id,
                summary_parts.join("; ")
            )
        };

        if let Some(guidance) = decision
            .guidance_prompt
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            let digest = ContentDigest::sha256_of(guidance.as_bytes());
            let prefix = digest.as_hex().get(..16).unwrap_or(digest.as_hex());
            if let Ok(blob) = BlobRef::new(format!("blob:board-guard:{prefix}")) {
                let scope = ExecutionContextScope::Session {
                    session_id: invocation.session_id,
                    branch_id: invocation.branch_id,
                };
                let contribution = PromptContribution {
                    module_identity: self.module_identity.clone(),
                    contribution_id: format!("board-guard-{prefix}"),
                    placement: self.config.prompt_placement,
                    trust_class: TrustClass::TrustedStatic,
                    priority: self.config.prompt_priority,
                    scope,
                    content_ref: blob.clone(),
                    estimated_cost: (guidance.len() as u64).div_ceil(4).saturating_add(4),
                    provenance: format!(
                        "board_write_guard:call={}",
                        invocation.logical_call_id.as_u64()
                    ),
                };
                if let Ok(mut guard) = self.state.write() {
                    let inner = &mut *guard;
                    enqueue_bounded_guard_contribution(
                        &mut inner.queued_contributions,
                        contribution,
                    );
                    cache_guard_blob(
                        &mut inner.rendered_blobs,
                        &mut inner.rendered_blob_order,
                        blob.as_str(),
                        guidance.to_owned(),
                    );
                }
            }
        }

        Ok(MiddlewareProposal::DenyEffect {
            reason,
            hard_denial: decision.hard_denial,
        })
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
            .map_err(|_| SdkError::Internal("board write-guard lock poisoned".into()))?;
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

const fn class_rank(class: SchedulingClass) -> u8 {
    match class {
        SchedulingClass::Read => 0,
        SchedulingClass::Write => 1,
        SchedulingClass::Exec => 2,
    }
}

fn capability_scheduling_class(root: &CapabilitySpec) -> SchedulingClass {
    let mut class = SchedulingClass::Read;
    let mut pending = vec![root];
    while let Some(cap) = pending.pop() {
        match cap {
            CapabilitySpec::FsRead { .. }
            | CapabilitySpec::SessionRead { .. }
            | CapabilitySpec::ArtifactRead { .. } => {}
            CapabilitySpec::FsWrite { .. } | CapabilitySpec::SessionAppend { .. } => {
                if class_rank(SchedulingClass::Write) > class_rank(class) {
                    class = SchedulingClass::Write;
                }
            }
            CapabilitySpec::ProcessSpawn { .. }
            | CapabilitySpec::NetworkConnect { .. }
            | CapabilitySpec::SecretUse { .. } => return SchedulingClass::Exec,
            CapabilitySpec::Delegate { delegatable, .. } => {
                if delegatable.is_empty() {
                    return SchedulingClass::Exec;
                }
                pending.extend(delegatable);
            }
        }
    }
    class
}

fn enqueue_bounded_guard_contribution(
    queue: &mut VecDeque<PromptContribution>,
    contrib: PromptContribution,
) {
    let mut scope_count = queue
        .iter()
        .filter(|queued| queued.scope == contrib.scope)
        .count();
    while scope_count >= MAX_GUARD_QUEUED_PER_SCOPE {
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
    while queue.len() >= MAX_GUARD_QUEUED_TOTAL {
        queue.pop_front();
    }
    queue.push_back(contrib);
}

fn cache_guard_blob(
    blobs: &mut BTreeMap<String, String>,
    order: &mut VecDeque<String>,
    key: &str,
    body: String,
) {
    if !blobs.contains_key(key) {
        while blobs.len() >= MAX_GUARD_RENDERED_BLOBS {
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
