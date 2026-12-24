//! Execution mode gate middleware (`ModeGateMiddleware`, implementing [`oms_sdk::Middleware`])
//! supporting `AgentMode::{Normal, Plan, Goal, Prewalk}` (RFC-0001 §4.4 Slot 5, R6, R15).
//!
//! # Guarantees
//! - **`AgentMode::Plan`**: denies ANY `SchedulingClass::Write | SchedulingClass::Exec` tool
//!   invocation via [`MiddlewareProposal::DenyEffect`] while permitting `SchedulingClass::Read`.
//!   Unregistered tools fail closed as `Exec` in `Plan` mode!
//! - **`AgentMode::Prewalk`**: permits read-only exploration, blocks mutations until a plan
//!   checklist is recorded, and tracks a deterministic [`PrewalkTransitionSignal`] once the
//!   plan checklist exists.
//! - **`AgentMode::Normal` / `AgentMode::Goal`**: permits authorized invocations while
//!   contributing mode guidance to `PromptPlanner`.

use std::{collections::BTreeMap, sync::RwLock};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, CapabilitySpec, ContentDigest, ExecutionContextScope, MiddlewareProposal,
    ModuleIdentity, PromptContribution, PromptRegion, SchedulingClass, SessionId, ToolDescriptor,
    ToolInvocation, TrustClass,
};
use oms_sdk::{Middleware, SdkError};
use serde::{Deserialize, Serialize};

/// Active agent execution mode enforced by [`ModeGateMiddleware`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentMode {
    /// Standard interactive execution mode (all authorized scheduling classes permitted).
    #[default]
    Normal,
    /// Read-only planning mode (`Write` and `Exec` denied; `Read` permitted).
    Plan,
    /// Autonomous goal-oriented execution mode.
    Goal,
    /// Pre-execution reconnaissance mode awaiting a structured plan checklist before transitioning.
    Prewalk,
}

/// Transition readiness signal tracked while in [`AgentMode::Prewalk`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewalkTransitionSignal {
    pub checklist_present: bool,
    pub checklist_item_count: usize,
    pub ready_to_transition: bool,
    pub suggested_next_mode: AgentMode,
}

#[derive(Debug)]
struct ModeGateState {
    mode: AgentMode,
    prewalk_checklist_items: usize,
    prewalk_target_mode: AgentMode,
    tool_classes: BTreeMap<String, SchedulingClass>,
}

/// Slot 5 [`Middleware`] enforcing [`AgentMode`] tool gating and `Prewalk` checklist transitions.
pub struct ModeGateMiddleware {
    middleware_id: String,
    module_identity: ModuleIdentity,
    state: RwLock<ModeGateState>,
}

impl ModeGateMiddleware {
    /// Create a [`ModeGateMiddleware`] starting in `initial_mode` with standard well-known
    /// tool scheduling classifications pre-registered.
    pub fn new(initial_mode: AgentMode, module_identity: ModuleIdentity) -> Self {
        let mut tool_classes = BTreeMap::new();
        // Common read-only tools.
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
        // Common write tools.
        for write_tool in [
            "write_file",
            "edit_file",
            "patch_file",
            "delete_file",
            "write",
            "edit",
        ] {
            tool_classes.insert(write_tool.to_owned(), SchedulingClass::Write);
        }
        // Common exec tools.
        for exec_tool in ["shell", "bash", "exec", "run_command"] {
            tool_classes.insert(exec_tool.to_owned(), SchedulingClass::Exec);
        }

        Self {
            middleware_id: "oms/middleware-core/mode-gate".to_owned(),
            module_identity,
            state: RwLock::new(ModeGateState {
                mode: initial_mode,
                prewalk_checklist_items: 0,
                prewalk_target_mode: AgentMode::Normal,
                tool_classes,
            }),
        }
    }

    /// Return the currently active [`AgentMode`].
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn mode(&self) -> AgentMode {
        self.state.read().expect("mode gate lock not poisoned").mode
    }

    /// Transition explicitly to `new_mode`.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn set_mode(&self, new_mode: AgentMode) {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        guard.mode = new_mode;
        if new_mode == AgentMode::Prewalk {
            guard.prewalk_checklist_items = 0;
        }
    }

    /// Configure the suggested next mode once `Prewalk` sees a checklist (defaults to `Normal`).
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn set_prewalk_target_mode(&self, target: AgentMode) {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        guard.prewalk_target_mode = target;
    }

    /// Register a tool's effective [`SchedulingClass`] from its [`ToolDescriptor`].
    ///
    /// Upgrades the declared `scheduling_class` when `required_capabilities` include mutating,
    /// network, secret, unrestricted process-spawn, or non-read delegation capabilities.
    /// Top-level `ProcessSpawn` scoped to explicit program handles without network access
    /// preserves the descriptor's declared class so confined read-only helper tools (such as
    /// read-only MCP bridges, LSP, and desktop observation) remain callable in read-only modes.
    pub fn register_tool_descriptor(&self, descriptor: &ToolDescriptor) {
        let mut effective = descriptor.scheduling_class;
        for capability in &descriptor.required_capabilities {
            if matches!(
                capability,
                CapabilitySpec::ProcessSpawn {
                    allowed_program_handles,
                    allow_network: false,
                } if !allowed_program_handles.is_empty()
            ) {
                continue;
            }
            effective = max_scheduling_class(effective, capability_scheduling_class(capability));
        }
        self.register_tool_class(&descriptor.tool_id, effective);
    }

    /// Register a `tool_id -> SchedulingClass` mapping for mode-gate evaluation.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn register_tool_class(&self, tool_id: impl Into<String>, class: SchedulingClass) {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        guard.tool_classes.insert(tool_id.into(), class);
    }

    /// Record that a structured plan checklist with `item_count` items now exists.
    ///
    /// Returns the updated [`PrewalkTransitionSignal`].
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn record_plan_checklist(&self, item_count: usize) -> PrewalkTransitionSignal {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        guard.prewalk_checklist_items = item_count;
        let checklist_present = item_count > 0;
        PrewalkTransitionSignal {
            checklist_present,
            checklist_item_count: item_count,
            ready_to_transition: guard.mode == AgentMode::Prewalk && checklist_present,
            suggested_next_mode: guard.prewalk_target_mode,
        }
    }

    /// Inspect current [`PrewalkTransitionSignal`] state.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn prewalk_signal(&self) -> PrewalkTransitionSignal {
        let guard = self.state.read().expect("mode gate lock not poisoned");
        let checklist_present = guard.prewalk_checklist_items > 0;
        PrewalkTransitionSignal {
            checklist_present,
            checklist_item_count: guard.prewalk_checklist_items,
            ready_to_transition: guard.mode == AgentMode::Prewalk && checklist_present,
            suggested_next_mode: guard.prewalk_target_mode,
        }
    }

    /// If currently in [`AgentMode::Prewalk`] and a plan checklist exists, transition to the
    /// configured target mode and return `Some(new_mode)`. Otherwise returns `None`.
    #[expect(
        clippy::expect_used,
        reason = "the lock can only be poisoned by an earlier panic"
    )]
    pub fn apply_prewalk_transition(&self) -> Option<AgentMode> {
        let mut guard = self.state.write().expect("mode gate lock not poisoned");
        if guard.mode == AgentMode::Prewalk && guard.prewalk_checklist_items > 0 {
            let next = guard.prewalk_target_mode;
            guard.mode = next;
            Some(next)
        } else {
            None
        }
    }

    fn classify_invocation_locked(
        state: &ModeGateState,
        invocation: &ToolInvocation,
    ) -> SchedulingClass {
        let mut class = if let Some(&registered) = state.tool_classes.get(&invocation.tool_id) {
            registered
        } else if invocation.granted_capabilities.is_empty() {
            // Fail closed for unrecognized tools in restricted modes.
            SchedulingClass::Exec
        } else {
            SchedulingClass::Read
        };

        // Always upgrade inferred scheduling class when granted capabilities include any
        // mutating, external-effect, or non-read delegated capability, even if `tool_id`
        // matches a built-in or registered read name.
        for capability in &invocation.granted_capabilities {
            class = max_scheduling_class(class, capability_scheduling_class(capability));
        }

        class
    }
}

const fn scheduling_class_rank(class: SchedulingClass) -> u8 {
    match class {
        SchedulingClass::Read => 0,
        SchedulingClass::Write => 1,
        SchedulingClass::Exec => 2,
    }
}

const fn max_scheduling_class(left: SchedulingClass, right: SchedulingClass) -> SchedulingClass {
    if scheduling_class_rank(left) >= scheduling_class_rank(right) {
        left
    } else {
        right
    }
}

fn capability_scheduling_class(root: &CapabilitySpec) -> SchedulingClass {
    let mut class = SchedulingClass::Read;
    let mut pending = vec![root];
    while let Some(capability) = pending.pop() {
        match capability {
            CapabilitySpec::FsRead { .. }
            | CapabilitySpec::SessionRead { .. }
            | CapabilitySpec::ArtifactRead { .. } => {}
            CapabilitySpec::FsWrite { .. } | CapabilitySpec::SessionAppend { .. } => {
                class = max_scheduling_class(class, SchedulingClass::Write);
            }
            CapabilitySpec::ProcessSpawn { .. }
            | CapabilitySpec::NetworkConnect { .. }
            | CapabilitySpec::SecretUse { .. } => {
                return SchedulingClass::Exec;
            }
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

#[async_trait]
impl Middleware for ModeGateMiddleware {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        let (mode, class, signal) = {
            let guard = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("mode gate lock poisoned".into()))?;
            let mode = guard.mode;
            let class = Self::classify_invocation_locked(&guard, invocation);
            let checklist_present = guard.prewalk_checklist_items > 0;
            let signal = PrewalkTransitionSignal {
                checklist_present,
                checklist_item_count: guard.prewalk_checklist_items,
                ready_to_transition: mode == AgentMode::Prewalk && checklist_present,
                suggested_next_mode: guard.prewalk_target_mode,
            };
            (mode, class, signal)
        };

        match mode {
            AgentMode::Plan => match class {
                SchedulingClass::Read => Ok(MiddlewareProposal::AllowUnchanged),
                SchedulingClass::Write | SchedulingClass::Exec => {
                    Ok(MiddlewareProposal::DenyEffect {
                        reason: format!(
                            "Plan mode denies {:?} tool `{}` (only SchedulingClass::Read is permitted)",
                            class, invocation.tool_id
                        ),
                        hard_denial: true,
                    })
                }
            },
            AgentMode::Prewalk => match class {
                SchedulingClass::Read => Ok(MiddlewareProposal::AllowUnchanged),
                SchedulingClass::Write | SchedulingClass::Exec => {
                    if signal.ready_to_transition {
                        Ok(MiddlewareProposal::DenyEffect {
                            reason: format!(
                                "Prewalk checklist is ready ({} items); transition from Prewalk to {:?} before running {:?} tool `{}`",
                                signal.checklist_item_count,
                                signal.suggested_next_mode,
                                class,
                                invocation.tool_id
                            ),
                            hard_denial: false,
                        })
                    } else {
                        Ok(MiddlewareProposal::DenyEffect {
                            reason: format!(
                                "Prewalk mode denies {:?} tool `{}` until a plan checklist exists",
                                class, invocation.tool_id
                            ),
                            hard_denial: true,
                        })
                    }
                }
            },
            AgentMode::Normal | AgentMode::Goal => Ok(MiddlewareProposal::AllowUnchanged),
        }
    }

    async fn contribute_prompt(
        &self,
        _session_id: SessionId,
        _branch_id: BranchId,
        scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let (mode, signal) = {
            let guard = self
                .state
                .read()
                .map_err(|_| SdkError::Internal("mode gate lock poisoned".into()))?;
            let mode = guard.mode;
            let checklist_present = guard.prewalk_checklist_items > 0;
            let signal = PrewalkTransitionSignal {
                checklist_present,
                checklist_item_count: guard.prewalk_checklist_items,
                ready_to_transition: mode == AgentMode::Prewalk && checklist_present,
                suggested_next_mode: guard.prewalk_target_mode,
            };
            (mode, signal)
        };

        let (id_suffix, text) = match mode {
            AgentMode::Normal => return Ok(Vec::new()),
            AgentMode::Plan => (
                "plan",
                "Active mode: PLAN. Only read-only exploration tools are permitted; write and exec tools are denied."
                    .to_owned(),
            ),
            AgentMode::Goal => (
                "goal",
                "Active mode: GOAL. Execute autonomously until the user's goal and verification criteria are fully satisfied."
                    .to_owned(),
            ),
            AgentMode::Prewalk => {
                if signal.ready_to_transition {
                    (
                        "prewalk-ready",
                        format!(
                            "Active mode: PREWALK (checklist ready: {} items; ready to transition to {:?}).",
                            signal.checklist_item_count, signal.suggested_next_mode
                        ),
                    )
                } else {
                    (
                        "prewalk",
                        "Active mode: PREWALK. Explore read-only and create a plan checklist before mutating state."
                            .to_owned(),
                    )
                }
            }
        };

        let digest = ContentDigest::sha256_of(text.as_bytes());
        #[expect(
            clippy::string_slice,
            reason = "a SHA-256 hex digest is 64 ASCII bytes"
        )]
        let blob = BlobRef::new(format!("blob:mode:{id_suffix}:{}", &digest.as_hex()[..16]))?;

        Ok(vec![PromptContribution {
            module_identity: self.module_identity.clone(),
            contribution_id: format!("mode-gate-{id_suffix}"),
            placement: PromptRegion::SystemInstructions,
            trust_class: TrustClass::TrustedStatic,
            priority: 100,
            scope: scope.clone(),
            content_ref: blob,
            estimated_cost: (text.len() as u64).div_ceil(4).saturating_add(4),
            provenance: format!("mode_gate:{id_suffix}"),
        }])
    }
}
