//! Security, fail-closed confinement, concurrency, and accounting invariant tests for
//! `GoalTool`, `GoalController`, `BoardWriteGuardMiddleware`, `PrewalkController`,
//! `TtsrRuleEngine`, `ShakeCompaction`, and `LoopController`.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalDecision, ApprovalRequest, ArtifactDigest, BranchId, CanonicalMessage, CapabilityEpoch,
    CapabilitySpec, ContentBlock, ContentDigest, ExecutionContextScope, ExecutionOwner,
    FsConstraints, LeaseEpoch, LogicalCallId, MessageRole, MiddlewareProposal, ModuleId,
    ModuleIdentity, ModuleTransport, PolicyEpoch, ProjectionConstraints, PublisherId,
    RelativeResourcePath, ResourceHandleId, SchedulingClass, SessionId, StoreTrustRootId,
    TargetTriple, ToolCallSpec, ToolInvocation, ToolOutcome, ToolOutput, ToolResultBlock, TurnId,
};
use oms_middleware_core::{
    AgentMode, AutoPrewalkPolicy, BoardWriteGuardConfig, BoardWriteGuardMiddleware,
    DEFAULT_BOARD_FALLBACK_SCOPE, GoalBudgetConfig, GoalContinuationDecision, GoalController,
    GoalStatus, GoalTool, GoalUsageDelta, GuidedGoalCheckpoint, GuidedGoalDraft, GuidedGoalPhase,
    GuidedGoalSession, LoopCommandOutcome, LoopConditionEvaluator, LoopConditionKind,
    LoopConditionSpec, LoopConfig, LoopController, LoopLimit, LoopStepDecision, MODULE_ID,
    MiddlewareError, PlanApprovalEpochs, PrewalkApprovalPolicy, PrewalkConfig, PrewalkController,
    PrewalkPhase, PrewalkSubmitOutcome, PrewalkTargetModel, RepeatMode, SUPERSEDED_READ_NOTICE,
    ShakeCompaction, ShakeMode, ShakeModeRequest, ShakeRequest, TtsrAction, TtsrGlobMatcher,
    TtsrJudgeRequest, TtsrJudgeVerdict, TtsrLimits, TtsrPatternKind, TtsrRuleEngine, TtsrRuleJudge,
    TtsrRuleSpec, TtsrStreamContext, TurfWriteDecision, TurfWriteGuardHook, TurfWriteRequest,
    USELESS_RESULT_NOTICE, estimate_transcript_tokens, fits_hysteresis_budget,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, FixedClock, Middleware, ProgressReporter,
    SdkError, Tool, ToolExecutionContext, TrustedApprovalChannel,
};
use tokio::sync::Barrier;

fn fixture_module_identity() -> ModuleIdentity {
    ModuleIdentity {
        store_trust_root_id: StoreTrustRootId::new("trust-root-dev").unwrap(),
        publisher_id: PublisherId::new("oms-dev").unwrap(),
        module_id: ModuleId::new(MODULE_ID).unwrap(),
        version: semver::Version::new(0, 1, 0),
        target_triple: TargetTriple::new("x86_64-unknown-linux-gnu").unwrap(),
        transport: ModuleTransport::StaticRust,
        artifact_digest: ArtifactDigest::sha256_of(b"oms-middleware-core"),
    }
}

fn make_invocation_scoped(
    tool_id: &str,
    arguments_json: serde_json::Value,
    session_id: SessionId,
    branch_id: BranchId,
) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::new(1),
        tool_id: tool_id.to_owned(),
        arguments_json,
        session_id,
        branch_id,
        turn_id: TurnId::initial(),
        binding: None,
        granted_capabilities: Vec::new(),
    }
}

fn make_invocation(tool_id: &str, arguments_json: serde_json::Value) -> ToolInvocation {
    make_invocation_scoped(
        tool_id,
        arguments_json,
        SessionId::initial(),
        BranchId::initial(),
    )
}

fn make_tool_ctx(call_id: u64) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("unit-test")),
        progress: ProgressReporter::noop(LogicalCallId::new(call_id)),
        cancel: CancelSignal::never(),
        earlier_settled: EarlierSettled::default(),
    }
}

fn text_message(entry_id: u64, role: MessageRole, text: &str) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: (entry_id > 1).then_some(entry_id - 1),
        turn_id: TurnId::new(entry_id),
        role,
        content: vec![ContentBlock::Text {
            text: text.to_owned(),
        }],
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn tool_call_message(
    entry_id: u64,
    call_id: u64,
    tool_name: &str,
    arguments_json: serde_json::Value,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: (entry_id > 1).then_some(entry_id - 1),
        turn_id: TurnId::new(entry_id),
        role: MessageRole::Assistant,
        content: vec![ContentBlock::ToolCall(ToolCallSpec {
            logical_call_id: LogicalCallId::new(call_id),
            provider_call_id: None,
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: tool_name.to_owned(),
            arguments_json,
        })],
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn tool_result_block(
    call_id: u64,
    tool_name: &str,
    text: &str,
    details_json: serde_json::Value,
    is_error: bool,
) -> ContentBlock {
    ContentBlock::ToolResult(ToolResultBlock {
        logical_call_id: LogicalCallId::new(call_id),
        provider_call_id: None,
        provider_item_id: None,
        tool_name: tool_name.to_owned(),
        outcome: ToolOutcome::Completed {
            output: ToolOutput {
                content_blocks: vec![ContentBlock::Text {
                    text: text.to_owned(),
                }],
                details_json,
                is_error,
                artifacts: Vec::new(),
            },
        },
    })
}

fn tool_result_message(
    entry_id: u64,
    call_id: u64,
    tool_name: &str,
    text: &str,
    details_json: serde_json::Value,
    is_error: bool,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: (entry_id > 1).then_some(entry_id - 1),
        turn_id: TurnId::new(entry_id),
        role: MessageRole::Tool,
        content: vec![tool_result_block(
            call_id,
            tool_name,
            text,
            details_json,
            is_error,
        )],
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

// ============================================================================
// GoalTool & GuidedGoalSession atomicity, ceiling enforcement & scope binding
// ============================================================================

#[tokio::test]
async fn goal_tool_blocks_budget_amplification_failed_create_mutation_and_cross_scope_ops() {
    let controller = GoalController::new(GoalBudgetConfig {
        max_tokens: Some(10_000),
        ..GoalBudgetConfig::default()
    })
    .unwrap();
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let tool = GoalTool::with_clock(controller.clone(), clock);

    let owner_session = SessionId::new(7);
    let owner_branch = BranchId::new(3);
    let foreign_session = SessionId::new(99);
    let foreign_branch = BranchId::new(88);

    // Untrusted LLM cannot amplify the operator's hard max_tokens ceiling.
    let amplified = tool
        .execute(
            make_invocation_scoped(
                "goal",
                serde_json::json!({
                    "op": "create",
                    "objective": "Bypass ceiling",
                    "token_budget": 50_000
                }),
                owner_session,
                owner_branch,
            ),
            make_tool_ctx(1),
        )
        .await;
    assert!(matches!(amplified, Err(SdkError::CapabilityDenied(_))));
    assert!(controller.current_goal().is_none());
    assert_eq!(controller.budget_config().max_tokens, Some(10_000));

    // Invalid create (empty objective) with tightened token_budget must not mutate budget config.
    let empty_obj = tool
        .execute(
            make_invocation_scoped(
                "goal",
                serde_json::json!({
                    "op": "create",
                    "objective": "   ",
                    "token_budget": 4_000
                }),
                owner_session,
                owner_branch,
            ),
            make_tool_ctx(2),
        )
        .await;
    assert!(matches!(empty_obj, Err(SdkError::InvalidArgument(_))));
    assert_eq!(controller.budget_config().max_tokens, Some(10_000));

    // Tightening below operator ceiling is permitted atomically when creating a fresh goal.
    tool.execute(
        make_invocation_scoped(
            "goal",
            serde_json::json!({
                "op": "create",
                "objective": "Ship hardened middleware",
                "token_budget": 6_000
            }),
            owner_session,
            owner_branch,
        ),
        make_tool_ctx(3),
    )
    .await
    .unwrap();
    assert_eq!(controller.budget_config().max_tokens, Some(6_000));

    // Exhaust the 6_000 token budget so the goal becomes BudgetLimited.
    let report = controller.record_usage(
        GoalUsageDelta {
            input_tokens: 6_000,
            ..GoalUsageDelta::default()
        },
        1_700_000_001_000,
    );
    assert!(report.budget_breach.is_some());
    assert_eq!(
        controller.current_goal().unwrap().status,
        GoalStatus::BudgetLimited
    );

    // Calling `create` while a BudgetLimited goal exists must fail WITHOUT mutating budget or
    // resurrecting the BudgetLimited goal!
    let resurrect_attempt = tool
        .execute(
            make_invocation_scoped(
                "goal",
                serde_json::json!({
                    "op": "create",
                    "objective": "Resurrect goal",
                    "token_budget": 9_000
                }),
                owner_session,
                owner_branch,
            ),
            make_tool_ctx(4),
        )
        .await;
    assert!(resurrect_attempt.is_err());
    assert_eq!(
        controller.current_goal().unwrap().status,
        GoalStatus::BudgetLimited
    );
    assert_eq!(controller.budget_config().max_tokens, Some(6_000));

    // GuidedGoalSession::confirm_and_activate is atomic: when a non-terminal goal exists, it
    // fails WITHOUT mutating controller budget or goal state!
    let mut guided = GuidedGoalSession::start_interview(Some("Another goal"), 100);
    guided
        .propose_checkpoint_plan(
            GuidedGoalDraft {
                objective: "Second guided goal".to_owned(),
                acceptance_criteria: vec![],
                suggested_budget: GoalBudgetConfig {
                    max_tokens: Some(99_000),
                    ..GoalBudgetConfig::default()
                },
                clarifying_questions: vec![],
                checkpoints: vec![GuidedGoalCheckpoint {
                    id: "cp-a".to_owned(),
                    title: "Verify".to_owned(),
                    verification: "cargo test".to_owned(),
                    completed: false,
                }],
            },
            200,
        )
        .unwrap();
    assert!(
        guided
            .confirm_and_activate(&controller, owner_session, owner_branch, 300)
            .is_err()
    );
    assert_eq!(guided.phase, GuidedGoalPhase::AwaitingConfirmation);
    assert_eq!(controller.budget_config().max_tokens, Some(6_000));
    assert_eq!(
        controller.current_goal().unwrap().status,
        GoalStatus::BudgetLimited
    );

    // Every non-create GoalTool operation rejects foreign session_id or foreign branch_id!
    let foreign_scopes = [
        (foreign_session, owner_branch),
        (owner_session, foreign_branch),
    ];
    let non_create_payloads = [
        serde_json::json!({ "op": "get" }),
        serde_json::json!({ "op": "milestone", "summary": "hijack" }),
        serde_json::json!({ "op": "blocker", "reason": "hijack" }),
        serde_json::json!({ "op": "complete", "summary": "hijack" }),
        serde_json::json!({ "op": "pause" }),
        serde_json::json!({ "op": "resume" }),
        serde_json::json!({ "op": "drop" }),
    ];
    for (sess, branch) in foreign_scopes {
        for payload in &non_create_payloads {
            let res = tool
                .execute(
                    make_invocation_scoped("goal", payload.clone(), sess, branch),
                    make_tool_ctx(5),
                )
                .await;
            assert!(
                matches!(res, Err(SdkError::CapabilityDenied(_))),
                "expected CapabilityDenied for foreign ({sess:?}, {branch:?}) op {payload}, got {res:?}"
            );
        }
    }

    // Owner can drop the goal and create a new goal without `token_budget`, restoring operator ceiling.
    tool.execute(
        make_invocation_scoped(
            "goal",
            serde_json::json!({ "op": "drop" }),
            owner_session,
            owner_branch,
        ),
        make_tool_ctx(6),
    )
    .await
    .unwrap();
    tool.execute(
        make_invocation_scoped(
            "goal",
            serde_json::json!({
                "op": "create",
                "objective": "Fresh goal"
            }),
            owner_session,
            owner_branch,
        ),
        make_tool_ctx(7),
    )
    .await
    .unwrap();
    assert_eq!(controller.budget_config().max_tokens, Some(10_000));
}

// ============================================================================
// GoalController::resume_goal circuit-breaker integrity & GuidedGoal phase gate
// ============================================================================

#[tokio::test]
async fn goal_resume_rejects_active_goal_preserves_stall_counter_and_guided_checkpoint_requires_committed()
 {
    let controller = GoalController::new(GoalBudgetConfig {
        max_consecutive_no_progress_turns: 2,
        ..GoalBudgetConfig::default()
    })
    .unwrap();
    let clock = Arc::new(FixedClock::new(10_000));
    let tool = GoalTool::with_clock(controller.clone(), clock);

    controller
        .create_goal(
            SessionId::initial(),
            BranchId::initial(),
            "Verify circuit breaker integrity",
            vec![],
            1_000,
        )
        .unwrap();

    // Stall turn 1 -> consecutive_no_progress_turns becomes 1.
    let stalled_turn = vec![text_message(1, MessageRole::Assistant, "still thinking")];
    assert!(matches!(
        controller.evaluate_turn_end(&stalled_turn, GoalUsageDelta::default(), 2_000),
        GoalContinuationDecision::Continue { .. }
    ));
    assert_eq!(
        controller
            .current_goal()
            .unwrap()
            .consecutive_no_progress_turns,
        1
    );

    // Repeating `goal { op: "resume" }` on an already-Active goal MUST fail closed and NEVER
    // reset `consecutive_no_progress_turns`!
    assert!(matches!(
        controller.resume_goal(2_100),
        Err(MiddlewareError::InvalidLifecycleTransition { .. })
    ));
    assert!(
        tool.execute(
            make_invocation("goal", serde_json::json!({ "op": "resume" })),
            make_tool_ctx(1),
        )
        .await
        .is_err()
    );
    assert_eq!(
        controller
            .current_goal()
            .unwrap()
            .consecutive_no_progress_turns,
        1
    );

    // Even pausing and resuming preserves `consecutive_no_progress_turns == 1` so pause/resume
    // loops cannot defeat the no-progress circuit breaker.
    controller.pause_goal(2_200).unwrap();
    let resumed = controller.resume_goal(2_300).unwrap();
    assert_eq!(resumed.status, GoalStatus::Active);
    assert_eq!(resumed.consecutive_no_progress_turns, 1);

    // Second stalled turn trips the circuit breaker!
    assert!(matches!(
        controller.evaluate_turn_end(&stalled_turn, GoalUsageDelta::default(), 3_000),
        GoalContinuationDecision::StopNoProgressCircuitBreaker {
            consecutive_stalls: 2,
            ..
        }
    ));
    assert_eq!(
        controller.current_goal().unwrap().status,
        GoalStatus::CircuitBroken
    );

    // GuidedGoalSession::mark_checkpoint_completed must require GuidedGoalPhase::Committed.
    let mut guided = GuidedGoalSession::start_interview(Some("Test checkpoints"), 100);
    assert!(matches!(
        guided.mark_checkpoint_completed("cp-1", 110),
        Err(MiddlewareError::InvalidLifecycleTransition { .. })
    ));
    guided
        .propose_checkpoint_plan(
            GuidedGoalDraft {
                objective: "Check phase enforcement".to_owned(),
                acceptance_criteria: vec![],
                suggested_budget: GoalBudgetConfig::default(),
                clarifying_questions: vec![],
                checkpoints: vec![GuidedGoalCheckpoint {
                    id: "cp-1".to_owned(),
                    title: "Step 1".to_owned(),
                    verification: "cargo test".to_owned(),
                    completed: false,
                }],
            },
            120,
        )
        .unwrap();
    assert_eq!(guided.phase, GuidedGoalPhase::AwaitingConfirmation);
    assert!(matches!(
        guided.mark_checkpoint_completed("cp-1", 130),
        Err(MiddlewareError::InvalidLifecycleTransition { .. })
    ));
    guided.cancel(140);
    assert!(matches!(
        guided.mark_checkpoint_completed("cp-1", 150),
        Err(MiddlewareError::InvalidLifecycleTransition { .. })
    ));
}

// ============================================================================
// BoardWriteGuardMiddleware fail-closed classification, path normalization & truncation
// ============================================================================

struct RecordingTurfHook {
    requests: Mutex<Vec<TurfWriteRequest>>,
}

#[async_trait]
impl TurfWriteGuardHook for RecordingTurfHook {
    async fn check_write(&self, request: &TurfWriteRequest) -> Result<TurfWriteDecision, SdkError> {
        self.requests.lock().unwrap().push(request.clone());
        Ok(TurfWriteDecision::allow())
    }
}

#[tokio::test]
async fn board_write_guard_blocks_unrecognized_tools_normalized_bypasses_namespace_spoofing_exec_decoys_and_truncation()
 {
    let hook = Arc::new(RecordingTurfHook {
        requests: Mutex::new(Vec::new()),
    });
    let guard = BoardWriteGuardMiddleware::new(
        fixture_module_identity(),
        Arc::clone(&hook) as Arc<dyn TurfWriteGuardHook>,
        BoardWriteGuardConfig::default(),
    );

    // 1. Unrecognized/namespaced tool with empty capabilities fails closed as Exec -> checked with board:*.
    let unknown_inv = make_invocation(
        "mcp:custom_fs/mutate",
        serde_json::json!({ "path": "src/core.rs" }),
    );
    let _ = guard.before_tool_authorize(&unknown_inv).await.unwrap();
    let req0 = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(req0.scheduling_class, SchedulingClass::Exec);
    assert!(req0.target_scopes.contains(&"file:src/core.rs".to_owned()));
    assert!(
        req0.target_scopes
            .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned())
    );

    // Unrecognized tool with explicit read-only FsRead capability stays Read and bypasses hook.
    let mut read_cap_inv = make_invocation("mcp:custom_fs/inspect", serde_json::json!({}));
    read_cap_inv.granted_capabilities = vec![CapabilitySpec::FsRead {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        subpath: None,
        constraints: FsConstraints::default(),
    }];
    assert_eq!(
        guard.before_tool_authorize(&read_cap_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    assert!(hook.requests.lock().unwrap().is_empty());

    // 2. Non-canonical path variants all normalize to `file:src/core.rs`.
    for raw_path in [
        "././src/core.rs",
        "src//core.rs",
        "src/./core.rs",
        "x/../src/core.rs",
        "./x/y/../../src//./core.rs",
    ] {
        let inv = make_invocation("edit_file", serde_json::json!({ "path": raw_path }));
        let _ = guard.before_tool_authorize(&inv).await.unwrap();
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert_eq!(
            req.target_scopes,
            vec!["file:src/core.rs".to_owned()],
            "raw path `{raw_path}` must normalize cleanly to `file:src/core.rs`"
        );
    }

    // Unresolved parent traversal escaping root also triggers fallback `board:*`.
    let escape_inv = make_invocation(
        "edit_file",
        serde_json::json!({ "path": "../sibling/src/core.rs" }),
    );
    let _ = guard.before_tool_authorize(&escape_inv).await.unwrap();
    let escape_req = hook.requests.lock().unwrap().pop().unwrap();
    assert!(
        escape_req
            .target_scopes
            .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned())
    );

    // 3. Untrusted colons cannot spoof Board namespaces or drop `file:` on Windows drive paths!
    let spoof_ns = make_invocation("edit_file", serde_json::json!({ "path": "agent:admin" }));
    let _ = guard.before_tool_authorize(&spoof_ns).await.unwrap();
    let spoof_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(spoof_req.target_scopes, vec!["file:agent:admin".to_owned()]);

    let win_drive = make_invocation(
        "edit_file",
        serde_json::json!({ "path": r"C:\repo\src\.\core.rs" }),
    );
    let _ = guard.before_tool_authorize(&win_drive).await.unwrap();
    let win_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        win_req.target_scopes,
        vec!["file:C:/repo/src/core.rs".to_owned()]
    );

    // 4. Exec tools (`shell`/`bash`) ALWAYS include `board:*` even when a decoy path key is present!
    let decoy_shell = make_invocation(
        "shell",
        serde_json::json!({
            "command": "sed -i 's/a/b/' src/core.rs",
            "path": "README.md"
        }),
    );
    let _ = guard.before_tool_authorize(&decoy_shell).await.unwrap();
    let shell_req = hook.requests.lock().unwrap().pop().unwrap();
    assert!(
        shell_req
            .target_scopes
            .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned())
    );
    assert!(
        shell_req
            .target_scopes
            .contains(&"file:README.md".to_owned())
    );

    // 5. > 64 distinct extracted paths triggers truncation and adds `board:*`!
    let many_paths: Vec<String> = (0..70).map(|idx| format!("src/file_{idx}.rs")).collect();
    let bulk_inv = make_invocation("apply_patch", serde_json::json!({ "paths": many_paths }));
    let _ = guard.before_tool_authorize(&bulk_inv).await.unwrap();
    let bulk_req = hook.requests.lock().unwrap().pop().unwrap();
    assert!(
        bulk_req
            .target_scopes
            .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned())
    );
}

// ============================================================================
// PrewalkController sandbox parity, offline provider check & R16 TOCTOU handoff
// ============================================================================

struct MockTrustedApprovalChannel {
    approve: bool,
    hard_denial: bool,
}

#[async_trait]
impl TrustedApprovalChannel for MockTrustedApprovalChannel {
    async fn request_approval(&self, req: ApprovalRequest) -> Result<ApprovalDecision, SdkError> {
        if self.approve {
            Ok(ApprovalDecision::ApprovedOnce {
                binding: req.binding,
                decided_at_unix_ms: 9_000,
            })
        } else {
            Ok(ApprovalDecision::Denied {
                reason: "rejected by human reviewer".to_owned(),
                hard_denial: self.hard_denial,
                decided_at_unix_ms: 9_000,
            })
        }
    }
}

#[tokio::test]
async fn prewalk_enforces_sandbox_write_policy_offline_provider_completeness_and_trusted_handoff() {
    let session = SessionId::new(11);
    let branch = BranchId::new(22);

    // 1. Offline mode fails closed whenever either planner or edit_target omits provider_id!
    let offline = PrewalkController::new(
        fixture_module_identity(),
        PrewalkConfig {
            offline_mode: true,
            ..PrewalkConfig::default()
        },
    );
    let with_prov = PrewalkTargetModel::new("opus", Some("anthropic".to_owned()), None).unwrap();
    let without_prov_a = PrewalkTargetModel::new("opus", None, None).unwrap();
    let without_prov_b = PrewalkTargetModel::new("sonnet", None, None).unwrap();

    assert!(
        offline
            .arm(
                session,
                branch,
                Some(with_prov.clone()),
                without_prov_b.clone(),
                100
            )
            .is_err()
    );
    assert!(
        offline
            .arm(
                session,
                branch,
                Some(without_prov_a.clone()),
                with_prov.clone(),
                100
            )
            .is_err()
    );
    assert!(
        offline
            .arm(session, branch, Some(without_prov_a), without_prov_b, 100)
            .is_err()
    );

    // 2. Armed plan-write confinement parity with Wave 1 PlanSandbox!
    let prewalk = PrewalkController::new(
        fixture_module_identity(),
        PrewalkConfig {
            auto_policy: AutoPrewalkPolicy::Off,
            approval_policy: PrewalkApprovalPolicy::RequireValidation,
            handoff_mode: AgentMode::Normal,
            offline_mode: false,
            allowed_plan_write_path: Some("local://feature-plan.md".to_owned()),
        },
    );
    let planner = PrewalkTargetModel::new("opus", Some("anthropic".to_owned()), None).unwrap();
    let editor = PrewalkTargetModel::new("sonnet", Some("anthropic".to_owned()), None).unwrap();
    prewalk
        .arm(session, branch, Some(planner), editor.clone(), 1_000)
        .unwrap();

    // Destructive tools are denied even when targeting the allowed plan path!
    for destructive_tool in ["delete_file", "fs_remove", "fs_rename"] {
        let inv = make_invocation_scoped(
            destructive_tool,
            serde_json::json!({ "path": "local://feature-plan.md" }),
            session,
            branch,
        );
        assert!(
            matches!(
                prewalk.before_tool_authorize(&inv).await.unwrap(),
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "destructive tool `{destructive_tool}` must be denied during Prewalk Armed"
        );
    }

    // Unknown/extra/multi-target keys are denied fail-closed!
    for bad_args in [
        serde_json::json!({ "path": "local://feature-plan.md", "extra_target": "src/lib.rs" }),
        serde_json::json!({ "path": "local://feature-plan.md", "paths": ["src/lib.rs"] }),
        serde_json::json!({ "path": "local://feature-plan.md", "op": "delete" }),
        serde_json::json!({ "path": "local://feature-plan.md", "root_handle": "workspace" }),
    ] {
        let inv = make_invocation_scoped("write_file", bad_args.clone(), session, branch);
        assert!(
            matches!(
                prewalk.before_tool_authorize(&inv).await.unwrap(),
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "bad args {bad_args} must fail closed"
        );
    }

    // Hashline multi-file smuggling inside `patch` is denied!
    let smuggled_patch = make_invocation_scoped(
        "edit_file",
        serde_json::json!({
            "patch": "[local://feature-plan.md#a1]\nPUT:\n+# Plan\n[src/lib.rs#b2]\nPUT:\n+// pwned\n"
        }),
        session,
        branch,
    );
    assert!(matches!(
        prewalk
            .before_tool_authorize(&smuggled_patch)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // Clean single-target Hashline patch targeting ONLY `local://feature-plan.md` is allowed!
    let clean_patch = make_invocation_scoped(
        "edit_file",
        serde_json::json!({
            "patch": "[local://feature-plan.md#a1]\nPUT:\n+# Plan\n+- [ ] step 1\n"
        }),
        session,
        branch,
    );
    assert_eq!(
        prewalk.before_tool_authorize(&clean_patch).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // Over-broad or workspace-scoped granted_capabilities are denied!
    let mut wide_cap_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({ "path": "local://feature-plan.md", "content": "# Plan" }),
        session,
        branch,
    );
    wide_cap_inv.granted_capabilities = vec![CapabilitySpec::FsWrite {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        subpath: None,
        max_write_bytes: None,
    }];
    assert!(matches!(
        prewalk.before_tool_authorize(&wide_cap_inv).await.unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // Exact confined sandbox capability is allowed!
    wide_cap_inv.granted_capabilities = vec![CapabilitySpec::FsWrite {
        root_handle: ResourceHandleId::new("plan-sandbox").unwrap(),
        subpath: Some(RelativeResourcePath::parse("feature-plan.md").unwrap()),
        max_write_bytes: Some(4096),
    }];
    assert_eq!(
        prewalk.before_tool_authorize(&wide_cap_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // Foreign session_id or branch_id is denied even for exact allowed plan path!
    let foreign_session_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({ "path": "local://feature-plan.md" }),
        SessionId::new(999),
        branch,
    );
    assert!(matches!(
        prewalk
            .before_tool_authorize(&foreign_session_inv)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));
    let foreign_branch_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({ "path": "local://feature-plan.md" }),
        session,
        BranchId::new(999),
    );
    assert!(matches!(
        prewalk
            .before_tool_authorize(&foreign_branch_inv)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // 3. Submit plan under RequireValidation -> R16 digest + binding + epoch verification!
    let live_epochs = PlanApprovalEpochs {
        lease_epoch: LeaseEpoch::new(2),
        policy_epoch: PolicyEpoch::new(3),
        capability_epoch: CapabilityEpoch::new(4),
    };
    let submitted = prewalk
        .submit_plan_artifact_with_epochs(
            Some("Hardened Plan"),
            "local://feature-plan.md",
            "# Hardened Plan\n- [ ] Step one\n",
            2_000,
            live_epochs,
            LogicalCallId::new(42),
        )
        .unwrap();
    let PrewalkSubmitOutcome::AwaitingApproval(artifact) = submitted else {
        panic!("expected AwaitingApproval");
    };
    let approval_req = prewalk.pending_approval_request().unwrap();

    // Wrong ContentDigest fails closed (prevents TOCTOU approval of modified plan)!
    let stale_digest = ContentDigest::sha256_of(b"different plan content");
    let valid_decision = ApprovalDecision::ApprovedOnce {
        binding: approval_req.binding.clone(),
        decided_at_unix_ms: 2_100,
    };
    assert!(matches!(
        prewalk.approve_handoff(&stale_digest, &valid_decision, live_epochs, 2_100),
        Err(MiddlewareError::PlanApprovalRejected { .. })
    ));

    // Stale epochs fail closed!
    let drifted_epochs = PlanApprovalEpochs {
        policy_epoch: PolicyEpoch::new(99),
        ..live_epochs
    };
    assert!(matches!(
        prewalk.approve_handoff(
            &artifact.content_digest,
            &valid_decision,
            drifted_epochs,
            2_100
        ),
        Err(MiddlewareError::PlanApprovalRejected { .. })
    ));

    // Broad ApprovedForScope(UserGlobal) fails closed!
    let broad_scope = ApprovalDecision::ApprovedForScope {
        binding: approval_req.binding.clone(),
        scope: ExecutionContextScope::UserGlobal,
        decided_at_unix_ms: 2_100,
    };
    assert!(matches!(
        prewalk.approve_handoff(&artifact.content_digest, &broad_scope, live_epochs, 2_100),
        Err(MiddlewareError::PlanApprovalRejected { .. })
    ));

    // Approval via TrustedApprovalChannel succeeds cleanly and hands off!
    let channel = MockTrustedApprovalChannel {
        approve: true,
        hard_denial: false,
    };
    let handoff = prewalk
        .review_handoff_via_trusted_channel(&channel, live_epochs, 2_200)
        .await
        .unwrap();
    assert_eq!(handoff.switch_to_model, editor);
    assert!(matches!(prewalk.phase(), PrewalkPhase::HandedOff { .. }));
}

// ============================================================================
// TtsrRuleEngine DenyEffect persistence, Rust lifetimes, leaves cap, sliding window & globs
// ============================================================================

struct AlwaysViolateJudge;

#[async_trait]
impl TtsrRuleJudge for AlwaysViolateJudge {
    async fn judge_rule(
        &self,
        _request: &TtsrJudgeRequest,
    ) -> Result<TtsrJudgeVerdict, MiddlewareError> {
        Ok(TtsrJudgeVerdict {
            violated: true,
            confidence_bps: 9_500,
            rationale: Some("violation detected".to_owned()),
        })
    }
}

#[tokio::test]
async fn ttsr_enforces_deny_rules_across_repeats_handles_rust_lifetimes_leaves_cap_sliding_window_and_nested_braces()
 {
    // 1. TtsrRuleSpec::new defaults to RepeatMode::EveryTurn (matching RepeatMode::default()).
    let default_spec = TtsrRuleSpec::new(
        "deny-secret-call",
        100,
        vec![TtsrPatternKind::Regex {
            pattern: r"forbidden_op".to_owned(),
        }],
        TtsrAction::DenyEffect {
            reason: "forbidden_op denied".to_owned(),
            hard_denial: true,
        },
    );
    assert_eq!(default_spec.repeat_mode, RepeatMode::default());

    // Even when explicitly marked RepeatMode::Once, a DenyEffect rule MUST NEVER stop blocking
    // on repeated or parallel same-turn calls!
    let mut engine = TtsrRuleEngine::new(
        fixture_module_identity(),
        TtsrLimits {
            max_input_bytes: 128,
            fail_closed_on_truncation: true,
            ..TtsrLimits::default()
        },
    )
    .with_judge(Arc::new(AlwaysViolateJudge));

    engine
        .add_rule_spec(default_spec.with_repeat_mode(RepeatMode::Once))
        .unwrap();
    engine
        .add_rule_spec(
            TtsrRuleSpec::new(
                "deny-rust-box-leak",
                90,
                vec![TtsrPatternKind::AstPattern {
                    pattern: "Box::leak($EXPR)".to_owned(),
                    languages: vec!["rs".to_owned()],
                }],
                TtsrAction::DenyEffect {
                    reason: "Box::leak forbidden".to_owned(),
                    hard_denial: true,
                },
            )
            .with_repeat_mode(RepeatMode::Once),
        )
        .unwrap();
    engine
        .add_rule_spec(
            TtsrRuleSpec::new(
                "deny-judge-always",
                80,
                vec![TtsrPatternKind::Judge {
                    question: "Is secret leaked?".to_owned(),
                    prefilter_regex: Some("secret_blob".to_owned()),
                    threshold_bps: 7_000,
                }],
                TtsrAction::DenyEffect {
                    reason: "judge denied secret leak".to_owned(),
                    hard_denial: true,
                },
            )
            .with_repeat_mode(RepeatMode::Once),
        )
        .unwrap();

    let inv = make_invocation("shell", serde_json::json!({ "cmd": "forbidden_op" }));
    for _ in 0..3 {
        assert!(matches!(
            engine.before_tool_authorize(&inv).await.unwrap(),
            MiddlewareProposal::DenyEffect {
                hard_denial: true,
                ..
            }
        ));
    }

    // DenyEffect judge rule also stays active across repeated evaluations!
    let judge_ctx = TtsrStreamContext::assistant_text(ExecutionContextScope::UserGlobal, true);
    let j1 = engine
        .evaluate_judged_output("secret_blob", &judge_ctx)
        .await
        .unwrap();
    let j2 = engine
        .evaluate_judged_output("secret_blob", &judge_ctx)
        .await
        .unwrap();
    assert_eq!(j1.matched_rule_ids, vec!["deny-judge-always"]);
    assert_eq!(j2.matched_rule_ids, vec!["deny-judge-always"]);

    // 2. Rust lifetimes (`'a`, `'b`, `'static`, `'outer:`) and unterminated `/*` block comments.
    let rust_with_lifetimes = make_invocation(
        "edit_file",
        serde_json::json!({
            "path": "src/lib.rs",
            "new_text": "fn f<'a, 'b: 'a>(x: &'a str) -> &'static str { let _c = 'z'; 'outer: loop { break 'outer; } Box::leak(Box::new(x)) }"
        }),
    );
    let rust_engine = {
        let mut eng = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default());
        eng.add_rule_spec(TtsrRuleSpec::new(
            "deny-box-leak",
            100,
            vec![TtsrPatternKind::AstPattern {
                pattern: "Box::leak($EXPR)".to_owned(),
                languages: vec!["rs".to_owned()],
            }],
            TtsrAction::DenyEffect {
                reason: "Box::leak forbidden".to_owned(),
                hard_denial: true,
            },
        ))
        .unwrap();
        eng.add_rule_spec(TtsrRuleSpec::new(
            "deny-ident-z",
            90,
            vec![TtsrPatternKind::AstPattern {
                pattern: "z".to_owned(),
                languages: vec!["rs".to_owned()],
            }],
            TtsrAction::DenyEffect {
                reason: "bare ident z".to_owned(),
                hard_denial: true,
            },
        ))
        .unwrap();
        eng
    };
    assert!(matches!(
        rust_engine
            .before_tool_authorize(&rust_with_lifetimes)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ref reason
        } if reason.contains("Box::leak")
    ));

    // Unterminated `/*` block comment must NOT leak its trailing byte `z` as a token!
    let unterminated_comment = make_invocation(
        "edit_file",
        serde_json::json!({
            "path": "src/lib.rs",
            "new_text": "/* unterminated comment z"
        }),
    );
    assert_eq!(
        rust_engine
            .before_tool_authorize(&unterminated_comment)
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // 3. 64 benign JSON string leaves + 65th malicious leaf triggers fail-closed truncation!
    let mut fields = serde_json::Map::new();
    for idx in 0..64 {
        fields.insert(
            format!("k{idx:02}"),
            serde_json::Value::String("ok".to_owned()),
        );
    }
    fields.insert(
        "zzz_payload".to_owned(),
        serde_json::Value::String("Box::leak(Box::new(1))".to_owned()),
    );
    let leaf_smuggle_inv = make_invocation("edit_file", serde_json::Value::Object(fields));
    let eval_leaves =
        rust_engine.evaluate_invocation(&leaf_smuggle_inv, &ExecutionContextScope::UserGlobal);
    assert!(eval_leaves.input_truncated);
    assert!(matches!(
        rust_engine
            .before_tool_authorize(&leaf_smuggle_inv)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // 4. Sliding-window stream scanning catches patterns arriving AFTER `max_input_bytes` (128)!
    let stream_ctx = TtsrStreamContext::assistant_text(ExecutionContextScope::UserGlobal, false);
    for _ in 0..4 {
        let benign = engine.ingest_stream_delta(&"a".repeat(50), &stream_ctx);
        assert_eq!(benign.matched_rule_ids, Vec::<String>::new());
    }
    // Now stream `"forbidden_op"` split across two deltas past byte 200 (> max_input_bytes = 128)!
    let part1 = engine.ingest_stream_delta("prefix forbidd", &stream_ctx);
    assert!(part1.buffer_truncated);
    let part2 = engine.ingest_stream_delta("en_op suffix", &stream_ctx);
    assert_eq!(part2.matched_rule_ids, vec!["deny-secret-call"]);
    assert!(part2.proposals.iter().any(|prop| matches!(
        prop,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    )));

    // A single delta exceeding `max_input_bytes` fails closed when deny rules are active!
    let huge_ctx = TtsrStreamContext::tool_call(
        "huge-single-delta",
        "shell",
        vec![],
        ExecutionContextScope::UserGlobal,
        false,
    );
    let huge_decision = engine.ingest_stream_delta(&"x".repeat(300), &huge_ctx);
    assert!(huge_decision.buffer_truncated);
    assert!(huge_decision.should_abort_and_rewind);
    assert!(huge_decision.proposals.iter().any(|prop| matches!(
        prop,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    )));

    // 5. Nested braces `{a,{b,c}}` and unmatched `}` fail closed in TtsrGlobMatcher!
    for bad_glob in ["{a,{b,c}}", "src/{a,{b,c}}.rs", "src/foo}.rs", "src/{a,b"] {
        assert!(
            matches!(
                TtsrGlobMatcher::parse(bad_glob),
                Err(MiddlewareError::InvalidConstraint(_))
            ),
            "expected malformed glob `{bad_glob}` to fail closed"
        );
    }
    let multi_seq = TtsrGlobMatcher::parse("{src,tests}/*.{rs,ts}").unwrap();
    assert!(multi_seq.matches_path("tests/app.ts"));
}

// ============================================================================
// ShakeCompaction multi-ToolResult isolation, active tail, entry_costs & ShakeDelta
// ============================================================================

#[test]
fn shake_elide_isolates_multi_tool_results_protects_tail_updates_entry_costs_and_avoids_delta_inflation()
 {
    let big_read_a = "old content of a.rs\n".repeat(30);
    let big_read_keep = "important content of keep.rs\n".repeat(30);
    let big_err = "fatal compiler error detail\n".repeat(20);
    let big_skill = "protected skill instructions\n".repeat(20);
    let big_zero_grep = "Searched 500 files, 0 matches found.\n".repeat(15);

    // Entry 2 packs FIVE distinct ToolResult blocks into one CanonicalMessage!
    let multi_result_msg = CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(2),
        role: MessageRole::Tool,
        content: vec![
            tool_result_block(
                10,
                "read_file",
                &big_read_a,
                serde_json::json!({ "path": "src/a.rs" }),
                false,
            ),
            tool_result_block(
                11,
                "read_file",
                &big_read_keep,
                serde_json::json!({ "path": "src/keep.rs" }),
                false,
            ),
            tool_result_block(
                12,
                "shell",
                &big_err,
                serde_json::json!({ "useless": true }),
                true,
            ),
            tool_result_block(
                13,
                "skill",
                &big_skill,
                serde_json::json!({ "useless": true }),
                false,
            ),
            tool_result_block(
                14,
                "grep",
                &big_zero_grep,
                serde_json::json!({ "match_count": 0 }),
                false,
            ),
        ],
        created_at_unix_ms: 1_700_000_000_002,
        injection_receipts: Vec::new(),
    };

    // Active tail entries (5 and 6) include a useless grep right at the tail that MUST stay
    // verbatim because `protect_recent_entries = 2`!
    let messages = vec![
        tool_call_message(
            1,
            10,
            "read_file",
            serde_json::json!({ "path": "src/a.rs" }),
        ),
        multi_result_msg.clone(),
        tool_call_message(
            3,
            20,
            "edit_file",
            serde_json::json!({ "path": "src/a.rs" }),
        ),
        tool_result_message(
            4,
            20,
            "edit_file",
            "updated a.rs",
            serde_json::json!({ "path": "src/a.rs" }),
            false,
        ),
        tool_call_message(5, 30, "grep", serde_json::json!({ "pattern": "tail" })),
        tool_result_message(
            6,
            30,
            "grep",
            &big_zero_grep,
            serde_json::json!({ "match_count": 0 }),
            false,
        ),
    ];

    let shaker = ShakeCompaction::default();
    let req = ShakeModeRequest::new(ShakeMode::Elide, 1, 1_700_000_010_000);
    let outcome = shaker.shake_mode(&messages, &req).unwrap();

    // Only block 0 (superseded a.rs) and block 4 (useless grep) inside entry 2 were replaced!
    assert_eq!(outcome.delta.superseded_reads_elided, 1);
    assert_eq!(outcome.delta.useless_results_pruned, 1);
    let proj_2 = outcome
        .projected_messages
        .iter()
        .find(|msg| msg.entry_id == 2)
        .unwrap();
    // Block 0 replaced with SUPERSEDED_READ_NOTICE.
    let ContentBlock::ToolResult(r0) = &proj_2.content[0] else {
        panic!("expected ToolResult at block 0");
    };
    let ToolOutcome::Completed { output: o0 } = &r0.outcome else {
        panic!("expected Completed");
    };
    assert!(
        matches!(&o0.content_blocks[0], ContentBlock::Text { text } if text.contains(SUPERSEDED_READ_NOTICE))
    );

    // Block 1 (unrelated read keep.rs), Block 2 (error shell with is_error: true), and Block 3
    // (protected `skill`) MUST remain 100% verbatim!
    assert_eq!(proj_2.content[1], multi_result_msg.content[1]);
    assert_eq!(proj_2.content[2], multi_result_msg.content[2]);
    assert_eq!(proj_2.content[3], multi_result_msg.content[3]);

    // Block 4 (useless grep) replaced with USELESS_RESULT_NOTICE.
    let ContentBlock::ToolResult(r4) = &proj_2.content[4] else {
        panic!("expected ToolResult at block 4");
    };
    let ToolOutcome::Completed { output: o4 } = &r4.outcome else {
        panic!("expected Completed");
    };
    assert!(
        matches!(&o4.content_blocks[0], ContentBlock::Text { text } if text == USELESS_RESULT_NOTICE)
    );

    // Active-tail entry 6 (within protect_recent_entries = 2) stayed 100% verbatim!
    let proj_6 = outcome
        .projected_messages
        .iter()
        .find(|msg| msg.entry_id == 6)
        .unwrap();
    assert_eq!(proj_6, &messages[5]);

    // 3. Budgeted Pass 2A honors caller `req.entry_costs` AND updates costs after Pass 1!
    let cost_msgs = vec![
        text_message(1, MessageRole::User, "short user text"),
        text_message(2, MessageRole::Assistant, "short assistant text"),
    ];
    let mut custom_cost_req = ShakeModeRequest::new(ShakeMode::Elide, 1, 1_700_000_020_000);
    custom_cost_req.context_limit = Some(500); // 80% target = 400
    custom_cost_req.protect_recent_entries = 0;
    // Custom entry costs (300 + 300 = 600 > 400) exceed budget even though estimator is ~20!
    custom_cost_req.entry_costs = BTreeMap::from([(1, 300), (2, 300)]);
    let custom_out = shaker.shake_mode(&cost_msgs, &custom_cost_req).unwrap();
    assert!(
        custom_out.overlay.is_some(),
        "Pass 2A must honor caller entry_costs when deciding whether to run"
    );

    // When Pass 1 elides a high-cost superseded read so adjusted cost drops below 80%, Pass 2A
    // must NOT forward stale pre-Pass-1 costs into `self.plan`!
    let pass1_msgs = vec![
        tool_call_message(1, 1, "read_file", serde_json::json!({ "path": "src/a.rs" })),
        tool_result_message(
            2,
            1,
            "read_file",
            &big_read_a,
            serde_json::json!({ "path": "src/a.rs" }),
            false,
        ),
        tool_call_message(3, 2, "edit_file", serde_json::json!({ "path": "src/a.rs" })),
        tool_result_message(
            4,
            2,
            "edit_file",
            "ok",
            serde_json::json!({ "path": "src/a.rs" }),
            false,
        ),
        text_message(5, MessageRole::User, "done"),
        text_message(6, MessageRole::Assistant, "verified"),
    ];
    let mut stale_cost_req = ShakeModeRequest::new(ShakeMode::Elide, 1, 1_700_000_030_000);
    stale_cost_req.context_limit = Some(500); // 80% target = 400
    // Entry 2 had custom cost 600 before Pass 1; after Pass 1 elision it drops to ~24, bringing
    // total well under 400 so Pass 2A should NOT need to run at all!
    stale_cost_req.entry_costs = BTreeMap::from([(2, 600)]);
    let stale_out = shaker.shake_mode(&pass1_msgs, &stale_cost_req).unwrap();
    assert_eq!(stale_out.delta.superseded_reads_elided, 1);
    assert!(
        stale_out.overlay.is_none(),
        "Pass 2A must not run on stale pre-Pass-1 entry_costs after Pass 1 resolved pressure"
    );
    assert!(fits_hysteresis_budget(stale_out.delta.tokens_after, 500));

    // 4. `CompactionOverlay::to_shake_delta` must NOT inflate `tokens_saved` when custom
    //    `entry_costs` exceed the estimator!
    let noop_req = ShakeRequest {
        source_revision: 1,
        current_revision: 1,
        context_limit: 1_000,
        constraints: ProjectionConstraints::default(),
        entry_costs: BTreeMap::from([(1, 400), (2, 400)]),
        dead_weight_entry_ids: BTreeSet::new(),
    };
    let noop_overlay = shaker.plan(&cost_msgs, &noop_req).unwrap();
    let noop_delta = noop_overlay.to_shake_delta(&cost_msgs, 1_700_000_040_000);
    assert_eq!(
        noop_delta.tokens_before,
        estimate_transcript_tokens(&cost_msgs)
    );
    assert_eq!(
        noop_delta.tokens_after,
        estimate_transcript_tokens(&cost_msgs)
    );
    assert_eq!(noop_delta.tokens_saved, 0);
}

// ============================================================================
// LoopController concurrent TOCTOU guard & zero-timeout validation
// ============================================================================

struct BarrierLoopEvaluator {
    barrier: Arc<Barrier>,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl LoopConditionEvaluator for BarrierLoopEvaluator {
    async fn evaluate(&self, _spec: &LoopConditionSpec) -> LoopCommandOutcome {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.barrier.wait().await;
        LoopCommandOutcome::Exited {
            exit_code: 0,
            stdout_excerpt: String::new(),
            stderr_excerpt: String::new(),
        }
    }
}

#[tokio::test]
async fn loop_controller_rejects_zero_timeout_and_enforces_hard_cap_under_concurrent_callers() {
    // 1. Reject timeout_ms == 0 in LoopConditionSpec::new and LoopConfig::validate.
    assert!(matches!(
        LoopConditionSpec::new(LoopConditionKind::While, "true", 0),
        Err(MiddlewareError::InvalidLoopCommand(_))
    ));
    let invalid_cfg = LoopConfig {
        condition: Some(LoopConditionSpec {
            kind: LoopConditionKind::While,
            command: "true".to_owned(),
            timeout_ms: 0,
        }),
        ..LoopConfig::default()
    };
    assert!(matches!(
        invalid_cfg.validate(),
        Err(MiddlewareError::InvalidLoopCommand(_))
    ));

    // 2. Concurrent callers crossing `.await` MUST NEVER exceed max_iterations / hard_max_iterations!
    let concurrency = 8usize;
    let barrier = Arc::new(Barrier::new(concurrency));
    let eval_calls = Arc::new(AtomicUsize::new(0));
    let evaluator = Arc::new(BarrierLoopEvaluator {
        barrier,
        calls: Arc::clone(&eval_calls),
    });

    let controller = Arc::new(
        LoopController::start(
            LoopConfig {
                limit: Some(LoopLimit::Iterations { max_iterations: 2 }),
                hard_max_iterations: 2,
                hard_max_duration_ms: None,
                condition: Some(
                    LoopConditionSpec::new(LoopConditionKind::While, "true", 5_000).unwrap(),
                ),
                prompt: Some("concurrent test".to_owned()),
            },
            1_000,
        )
        .unwrap(),
    );

    let mut handles = Vec::with_capacity(concurrency);
    for _ in 0..concurrency {
        let ctrl = Arc::clone(&controller);
        let eval = Arc::clone(&evaluator);
        handles.push(tokio::spawn(async move {
            ctrl.next_iteration(1_500, Some(eval.as_ref())).await
        }));
    }

    let mut granted = Vec::new();
    let mut stopped = 0usize;
    for handle in handles {
        match handle.await.unwrap() {
            LoopStepDecision::RunIteration { iteration, .. } => granted.push(iteration),
            LoopStepDecision::Stop { .. } => stopped = stopped.saturating_add(1),
        }
    }

    granted.sort_unstable();
    assert_eq!(granted, vec![1, 2]);
    assert_eq!(stopped, concurrency - 2);
    assert_eq!(controller.completed_iterations(), 2);
}
