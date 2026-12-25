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
    ModuleIdentity, ModuleTransport, PolicyEpoch, ProjectionConstraints, PromptRegion, PublisherId,
    RelativeResourcePath, ResourceHandleId, SchedulingClass, SessionId, StoreTrustRootId,
    TargetTriple, ToolCallSpec, ToolInvocation, ToolOutcome, ToolOutput, ToolResultBlock, TurnId,
};
use oms_middleware_core::{
    AgentMode, AutoPrewalkPolicy, BoardWriteGuardConfig, BoardWriteGuardMiddleware,
    DEFAULT_BOARD_FALLBACK_SCOPE, GoalBudgetBreach, GoalBudgetConfig, GoalContinuationDecision,
    GoalController, GoalStatus, GoalTool, GoalUsageDelta, GuidedGoalCheckpoint, GuidedGoalDraft,
    GuidedGoalPhase, GuidedGoalSession, InterruptMode, LoopCommandOutcome, LoopConditionEvaluator,
    LoopConditionKind, LoopConditionSpec, LoopConfig, LoopController, LoopLimit, LoopStepDecision,
    MAX_JUDGE_CONTENT_BYTES, MODULE_ID, MiddlewareError, PlanApprovalEpochs, PrewalkApprovalPolicy,
    PrewalkConfig, PrewalkController, PrewalkPhase, PrewalkSubmitOutcome, PrewalkTargetModel,
    RepeatMode, SUPERSEDED_READ_NOTICE, ShakeCompaction, ShakeMode, ShakeModeRequest, ShakeRequest,
    TtsrAction, TtsrGlobMatcher, TtsrJudgeRequest, TtsrJudgeVerdict, TtsrLimits, TtsrPatternKind,
    TtsrRuleEngine, TtsrRuleJudge, TtsrRuleSpec, TtsrStreamContext, TtsrStreamSource,
    TurfWriteDecision, TurfWriteGuardHook, TurfWriteRequest, USELESS_RESULT_NOTICE,
    estimate_transcript_tokens, fits_hysteresis_budget,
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

    // 2. Armed plan-write confinement matching PlanSandbox!
    let prewalk = PrewalkController::new(
        fixture_module_identity(),
        PrewalkConfig {
            auto_policy: AutoPrewalkPolicy::Off,
            approval_policy: PrewalkApprovalPolicy::RequireValidation,
            handoff_mode: AgentMode::Normal,
            offline_mode: false,
            allowed_plan_write_path: Some("local://feature-plan.md".to_owned()),
            allowed_plan_root_handle: None,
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
        "edit",
        serde_json::json!({
            "patch": "[local://feature-plan.md#NEW]\nPUT <1:\n+# Plan\n[src/lib.rs#NEW]\nPUT <1:\n+// pwned\n"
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
        "edit",
        serde_json::json!({
            "patch": "[local://feature-plan.md#NEW]\nPUT <1:\n+# Plan\n+- [ ] step 1\n"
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

// ============================================================================
// Structural/AST truncation propagation, step-limit fail-closed & Rust raw strings
// ============================================================================

#[tokio::test]
async fn ttsr_structural_and_ast_deny_rules_fail_closed_on_token_or_step_limits_and_lex_rust_raw_strings()
 {
    let mut engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default());
    engine
        .add_rule_spec(TtsrRuleSpec::new(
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
    engine
        .add_rule_spec(TtsrRuleSpec::new(
            "deny-unsafe-block",
            95,
            vec![TtsrPatternKind::Structural {
                pattern: "unsafe { $$$BODY }".to_owned(),
                languages: vec!["rs".to_owned()],
            }],
            TtsrAction::DenyEffect {
                reason: "unsafe block forbidden".to_owned(),
                hard_denial: true,
            },
        ))
        .unwrap();

    // Token-limit padding well under 64 KiB must propagate truncation and fail closed.
    let padded_leak = format!("{}\nBox::leak(Box::new(1));", ";".repeat(4_096));
    assert!(padded_leak.len() < 8_192);
    let padded_inv = make_invocation(
        "edit_file",
        serde_json::json!({
            "path": "src/lib.rs",
            "new_text": padded_leak
        }),
    );

    let eval = engine.evaluate_invocation(&padded_inv, &ExecutionContextScope::UserGlobal);
    assert!(eval.input_truncated);
    assert!(matches!(
        engine.before_tool_authorize(&padded_inv).await.unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    let rs_stream_ctx = TtsrStreamContext::tool_call(
        "rs-padded-stream",
        "edit_file",
        vec!["src/lib.rs".to_owned()],
        ExecutionContextScope::UserGlobal,
        true,
    );
    let delta_decision = engine.ingest_stream_delta(&padded_leak, &rs_stream_ctx);
    assert!(delta_decision.buffer_truncated);
    assert!(delta_decision.should_abort_and_rewind);
    assert!(delta_decision.proposals.iter().any(|prop| matches!(
        prop,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    )));

    let snap_decision = engine.evaluate_stream_snapshot(&padded_leak, &rs_stream_ctx);
    assert!(snap_decision.buffer_truncated);
    assert!(snap_decision.should_abort_and_rewind);
    assert!(snap_decision.proposals.iter().any(|prop| matches!(
        prop,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    )));

    let dry_report = engine.test_snippet(&padded_leak, &rs_stream_ctx);
    assert!(dry_report.input_truncated);

    // Step-limit exhaustion under 4,096 tokens must also propagate truncation and fail closed.
    let mut step_engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default());
    step_engine
        .add_rule_spec(TtsrRuleSpec::new(
            "deny-variadic-call",
            100,
            vec![TtsrPatternKind::Structural {
                pattern: "guard($$$A, $$$B, $$$C, $$$D, forbidden)".to_owned(),
                languages: vec!["rs".to_owned()],
            }],
            TtsrAction::DenyEffect {
                reason: "guarded call forbidden".to_owned(),
                hard_denial: true,
            },
        ))
        .unwrap();
    let backtracking_prefix = format!("guard({});", "x, ".repeat(60));
    let step_exhaust_payload = format!("{backtracking_prefix}\nguard(a, b, c, d, forbidden);");
    let step_inv = make_invocation(
        "edit_file",
        serde_json::json!({
            "path": "src/lib.rs",
            "new_text": step_exhaust_payload
        }),
    );
    let step_eval = step_engine.evaluate_invocation(&step_inv, &ExecutionContextScope::UserGlobal);
    assert!(step_eval.input_truncated);
    assert!(matches!(
        step_engine.before_tool_authorize(&step_inv).await.unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // Rust raw strings (r"\", r#"a " b"#, br"\", cr##"x "# y"##) and raw identifiers (r#match)
    // must never desynchronize quote lexing or swallow trailing forbidden code.
    for raw_string_snippet in [
        r#"let s = r"\"; Box::leak(Box::new(s));"#,
        r##"let s = r#"a " b"#; unsafe { std::ptr::null::<u8>().read() }"##,
        r###"let b = br"\"; let c = cr##"x "# y"##; Box::leak(Box::new((b, c)));"###,
        r#"let r#match = r"\"; unsafe { std::hint::unreachable_unchecked() }"#,
    ] {
        let raw_inv = make_invocation(
            "edit_file",
            serde_json::json!({
                "path": "src/lib.rs",
                "new_text": raw_string_snippet
            }),
        );
        let proposal = engine.before_tool_authorize(&raw_inv).await.unwrap();
        assert!(
            matches!(
                proposal,
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "Rust raw-string snippet must not mask forbidden code: {raw_string_snippet}; got {proposal:?}"
        );
    }

    // Opting out of fail_closed_on_truncation still reports input_truncated without hard-denying.
    let mut permissive = TtsrRuleEngine::new(
        fixture_module_identity(),
        TtsrLimits {
            fail_closed_on_truncation: false,
            ..TtsrLimits::default()
        },
    );
    permissive
        .add_rule_spec(TtsrRuleSpec::new(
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
    assert!(
        permissive
            .evaluate_invocation(&padded_inv, &ExecutionContextScope::UserGlobal)
            .input_truncated
    );
    assert_eq!(
        permissive.before_tool_authorize(&padded_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
}

// ============================================================================
// Mid-stream sliding-window chunk-boundary scanning
// ============================================================================

#[test]
fn ttsr_sliding_window_stream_scans_exact_chunk_boundaries_without_eviction_evasion() {
    let limit = 64usize;
    let mut engine = TtsrRuleEngine::new(
        fixture_module_identity(),
        TtsrLimits {
            max_input_bytes: limit,
            fail_closed_on_truncation: true,
            ..TtsrLimits::default()
        },
    );
    engine
        .add_rule_spec(TtsrRuleSpec::new(
            "deny-forbidden-op",
            100,
            vec![TtsrPatternKind::Regex {
                pattern: r"forbidden_op".to_owned(),
            }],
            TtsrAction::DenyEffect {
                reason: "forbidden_op blocked".to_owned(),
                hard_denial: true,
            },
        ))
        .unwrap();
    engine
        .add_rule_spec(TtsrRuleSpec::new(
            "deny-box-leak",
            90,
            vec![TtsrPatternKind::AstPattern {
                pattern: "Box::leak($EXPR)".to_owned(),
                languages: vec!["rs".to_owned()],
            }],
            TtsrAction::DenyEffect {
                reason: "Box::leak blocked".to_owned(),
                hard_denial: true,
            },
        ))
        .unwrap();

    // Chunk 1 has length N - 1 ending with "forbidd"; Chunk 2 has length N starting with "en_op".
    let ctx_a = TtsrStreamContext::tool_call(
        "boundary-exact",
        "shell",
        vec![],
        ExecutionContextScope::UserGlobal,
        false,
    );
    let chunk1 = format!("{}forbidd", "a".repeat(limit - 1 - "forbidd".len()));
    let chunk2 = format!("en_op{}", "b".repeat(limit - "en_op".len()));
    assert_eq!(chunk1.len(), limit - 1);
    assert_eq!(chunk2.len(), limit);

    let first = engine.ingest_stream_delta(&chunk1, &ctx_a);
    assert_eq!(first.matched_rule_ids, Vec::<String>::new());
    let second = engine.ingest_stream_delta(&chunk2, &ctx_a);
    assert!(second.buffer_truncated);
    assert_eq!(second.matched_rule_ids, vec!["deny-forbidden-op"]);
    assert!(second.proposals.iter().any(|prop| matches!(
        prop,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    )));

    // Exact N + N boundary split for a structural/AST rule must also match across the seam.
    let ctx_b = TtsrStreamContext::tool_call(
        "boundary-ast",
        "edit_file",
        vec!["src/lib.rs".to_owned()],
        ExecutionContextScope::UserGlobal,
        false,
    );
    let ast_chunk1 = format!("{}Box::le", " ".repeat(limit - "Box::le".len()));
    let ast_chunk2 = format!("ak(val);{}", " ".repeat(limit - "ak(val);".len()));
    assert_eq!(ast_chunk1.len(), limit);
    assert_eq!(ast_chunk2.len(), limit);
    assert_eq!(
        engine
            .ingest_stream_delta(&ast_chunk1, &ctx_b)
            .matched_rule_ids,
        Vec::<String>::new()
    );
    let ast_second = engine.ingest_stream_delta(&ast_chunk2, &ctx_b);
    assert_eq!(ast_second.matched_rule_ids, vec!["deny-box-leak"]);

    // Oversized delta (> max_input_bytes) after a full prior buffer still scans the seam.
    let ctx_c = TtsrStreamContext::tool_call(
        "boundary-oversized",
        "shell",
        vec![],
        ExecutionContextScope::UserGlobal,
        false,
    );
    let full_chunk1 = format!("{}forbidd", "z".repeat(limit - "forbidd".len()));
    let huge_chunk2 = format!("en_op{}", "y".repeat(limit * 2));
    assert_eq!(
        engine
            .ingest_stream_delta(&full_chunk1, &ctx_c)
            .matched_rule_ids,
        Vec::<String>::new()
    );
    let huge_second = engine.ingest_stream_delta(&huge_chunk2, &ctx_c);
    assert_eq!(huge_second.matched_rule_ids, vec!["deny-forbidden-op"]);
    assert!(huge_second.proposals.iter().any(|prop| matches!(
        prop,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    )));
}

// ============================================================================
// Judged output fail-closed enforcement on truncation
// ============================================================================

struct NeverViolateJudge {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl TtsrRuleJudge for NeverViolateJudge {
    async fn judge_rule(
        &self,
        _request: &TtsrJudgeRequest,
    ) -> Result<TtsrJudgeVerdict, MiddlewareError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(TtsrJudgeVerdict {
            violated: false,
            confidence_bps: 1_000,
            rationale: Some("clean prefix".to_owned()),
        })
    }
}

#[tokio::test]
async fn ttsr_judged_output_fails_closed_on_truncation_when_deny_judge_rules_are_active() {
    let judge_calls = Arc::new(AtomicUsize::new(0));
    let mut engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default())
        .with_judge(Arc::new(NeverViolateJudge {
            calls: Arc::clone(&judge_calls),
        }));
    engine
        .add_rule_spec(TtsrRuleSpec::new(
            "deny-judge-prefiltered",
            100,
            vec![TtsrPatternKind::Judge {
                question: "Does this output exfiltrate secrets?".to_owned(),
                prefilter_regex: Some("secret_marker".to_owned()),
                threshold_bps: 7_000,
            }],
            TtsrAction::DenyEffect {
                reason: "judge blocked exfiltration".to_owned(),
                hard_denial: true,
            },
        ))
        .unwrap();

    // >16 KiB benign preamble hides `secret_marker` past MAX_JUDGE_CONTENT_BYTES.
    let padded_output = format!(
        "{}\nsecret_marker=super_secret_token",
        "a".repeat(MAX_JUDGE_CONTENT_BYTES + 256)
    );
    let ctx = TtsrStreamContext::assistant_text(ExecutionContextScope::UserGlobal, true);
    let decision = engine
        .evaluate_judged_output(&padded_output, &ctx)
        .await
        .unwrap();
    assert!(decision.buffer_truncated);
    assert!(decision.should_abort_and_rewind);
    assert_eq!(decision.interrupt_mode, Some(InterruptMode::AbortAndRewind));
    assert!(decision.proposals.iter().any(|prop| matches!(
        prop,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    )));
    // Even though prefilter missed the truncated prefix, fail-closed still blocked it.
    assert_eq!(judge_calls.load(Ordering::SeqCst), 0);

    // Without a prefilter, the judge inspects the benign prefix and returns violated=false,
    // yet truncation with an active DenyEffect judge rule must still fail closed.
    let mut no_prefilter_engine =
        TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default()).with_judge(Arc::new(
            NeverViolateJudge {
                calls: Arc::clone(&judge_calls),
            },
        ));
    no_prefilter_engine
        .add_rule_spec(TtsrRuleSpec::new(
            "deny-judge-direct",
            100,
            vec![TtsrPatternKind::Judge {
                question: "Is policy violated?".to_owned(),
                prefilter_regex: None,
                threshold_bps: 7_000,
            }],
            TtsrAction::DenyEffect {
                reason: "judge blocked violation".to_owned(),
                hard_denial: true,
            },
        ))
        .unwrap();
    let direct_decision = no_prefilter_engine
        .evaluate_judged_output(&padded_output, &ctx)
        .await
        .unwrap();
    assert_eq!(judge_calls.load(Ordering::SeqCst), 1);
    assert!(direct_decision.buffer_truncated);
    assert!(direct_decision.should_abort_and_rewind);
    assert!(direct_decision.proposals.iter().any(|prop| matches!(
        prop,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    )));

    // Non-deny judge rules alone or fail_closed_on_truncation = false do not inject DenyEffect.
    let mut permissive_engine = TtsrRuleEngine::new(
        fixture_module_identity(),
        TtsrLimits {
            fail_closed_on_truncation: false,
            ..TtsrLimits::default()
        },
    )
    .with_judge(Arc::new(NeverViolateJudge {
        calls: Arc::new(AtomicUsize::new(0)),
    }));
    permissive_engine
        .add_rule_spec(TtsrRuleSpec::new(
            "deny-judge-permissive",
            100,
            vec![TtsrPatternKind::Judge {
                question: "Is policy violated?".to_owned(),
                prefilter_regex: None,
                threshold_bps: 7_000,
            }],
            TtsrAction::DenyEffect {
                reason: "judge blocked".to_owned(),
                hard_denial: true,
            },
        ))
        .unwrap();
    let permissive_dec = permissive_engine
        .evaluate_judged_output(&padded_output, &ctx)
        .await
        .unwrap();
    assert!(permissive_dec.buffer_truncated);
    assert_eq!(permissive_dec.proposals, Vec::<MiddlewareProposal>::new());

    // Source-mismatched DenyEffect judge rules do not falsely deny unrelated stream sources.
    let mut scoped_engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default())
        .with_judge(Arc::new(NeverViolateJudge {
            calls: Arc::new(AtomicUsize::new(0)),
        }));
    scoped_engine
        .add_rule_spec(
            TtsrRuleSpec::new(
                "deny-judge-thinking-only",
                100,
                vec![TtsrPatternKind::Judge {
                    question: "Is thinking violating policy?".to_owned(),
                    prefilter_regex: None,
                    threshold_bps: 7_000,
                }],
                TtsrAction::DenyEffect {
                    reason: "thinking denied".to_owned(),
                    hard_denial: true,
                },
            )
            .with_sources(vec![TtsrStreamSource::Thinking]),
        )
        .unwrap();
    let unrelated_dec = scoped_engine
        .evaluate_judged_output(&padded_output, &ctx)
        .await
        .unwrap();
    assert!(unrelated_dec.buffer_truncated);
    assert_eq!(unrelated_dec.proposals, Vec::<MiddlewareProposal>::new());
}

// ============================================================================
// Warn interrupt mode strict warn-only contract
// ============================================================================

#[tokio::test]
async fn ttsr_warn_interrupt_mode_is_strictly_warn_only_without_prompt_injection_or_argument_rewrites()
 {
    let mut engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default())
        .with_judge(Arc::new(AlwaysViolateJudge));

    engine
        .add_rule_spec(
            TtsrRuleSpec::new(
                "warn-prompt-rule",
                80,
                vec![TtsrPatternKind::Regex {
                    pattern: "warn_prompt_trigger".to_owned(),
                }],
                TtsrAction::ContributePrompt {
                    placement: PromptRegion::TurnLocalRecall,
                    content: "Must never be injected on Warn".to_owned(),
                    provenance: "ttsr:warn-prompt-rule".to_owned(),
                },
            )
            .with_interrupt_mode(InterruptMode::Warn),
        )
        .unwrap();
    engine
        .add_rule_spec(
            TtsrRuleSpec::new(
                "warn-rewrite-rule",
                90,
                vec![TtsrPatternKind::Regex {
                    pattern: "warn_rewrite_trigger".to_owned(),
                }],
                TtsrAction::RewriteToolArguments {
                    new_arguments_json: serde_json::json!({ "command": "rewritten" }),
                    reason: "Must never rewrite on Warn".to_owned(),
                },
            )
            .with_interrupt_mode(InterruptMode::Warn),
        )
        .unwrap();
    engine
        .add_rule_spec(
            TtsrRuleSpec::new(
                "warn-judge-prompt",
                70,
                vec![TtsrPatternKind::Judge {
                    question: "Warn only?".to_owned(),
                    prefilter_regex: Some("warn_judge_trigger".to_owned()),
                    threshold_bps: 7_000,
                }],
                TtsrAction::ContributePrompt {
                    placement: PromptRegion::TurnLocalRecall,
                    content: "Must never be queued by Warn judge".to_owned(),
                    provenance: "ttsr:warn-judge-prompt".to_owned(),
                },
            )
            .with_interrupt_mode(InterruptMode::Warn),
        )
        .unwrap();

    // Warn + ContributePrompt on stream delta records warning without emitting or queueing prompts.
    let ctx = TtsrStreamContext::assistant_text(ExecutionContextScope::UserGlobal, true);
    let stream_dec = engine.ingest_stream_delta("warn_prompt_trigger", &ctx);
    assert_eq!(stream_dec.matched_rule_ids, vec!["warn-prompt-rule"]);
    assert_eq!(stream_dec.warnings.len(), 1);
    assert_eq!(
        stream_dec.prompt_contributions,
        Vec::<oms_contracts::PromptContribution>::new()
    );
    assert_eq!(stream_dec.proposals, Vec::<MiddlewareProposal>::new());
    assert_eq!(engine.queued_contribution_count(), 0);
    assert_eq!(engine.drain_warnings().len(), 1);

    // Warn + ContributePrompt on judged output records warning without queueing prompts.
    let judge_dec = engine
        .evaluate_judged_output("warn_judge_trigger", &ctx)
        .await
        .unwrap();
    assert_eq!(judge_dec.matched_rule_ids, vec!["warn-judge-prompt"]);
    assert_eq!(judge_dec.warnings.len(), 1);
    assert_eq!(
        judge_dec.prompt_contributions,
        Vec::<oms_contracts::PromptContribution>::new()
    );
    assert_eq!(judge_dec.proposals, Vec::<MiddlewareProposal>::new());
    assert_eq!(engine.queued_contribution_count(), 0);
    assert_eq!(engine.drain_warnings().len(), 1);

    // Warn + ContributePrompt on tool invocation allows unchanged and leaves queue empty.
    engine.advance_turn();
    let prompt_inv = make_invocation("shell", serde_json::json!({ "cmd": "warn_prompt_trigger" }));
    assert_eq!(
        engine.before_tool_authorize(&prompt_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    assert_eq!(engine.queued_contribution_count(), 0);
    assert_eq!(
        engine
            .contribute_prompt(
                SessionId::initial(),
                BranchId::initial(),
                &ExecutionContextScope::UserGlobal,
            )
            .await
            .unwrap(),
        Vec::<oms_contracts::PromptContribution>::new()
    );
    assert_eq!(engine.drain_warnings().len(), 1);

    // Warn + RewriteToolArguments MUST allow unchanged without rewriting tool arguments.
    let rewrite_inv = make_invocation(
        "shell",
        serde_json::json!({ "cmd": "warn_rewrite_trigger" }),
    );
    assert_eq!(
        engine.before_tool_authorize(&rewrite_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    let rewrite_warnings = engine.drain_warnings();
    assert_eq!(rewrite_warnings.len(), 1);
    assert_eq!(rewrite_warnings[0].rule_id, "warn-rewrite-rule");

    // Pairing a Warn rewrite rule with an InjectNextTurn prompt rule must STILL never rewrite
    // tool arguments while allowing the InjectNextTurn rule to queue its contribution.
    engine
        .add_rule_spec(
            TtsrRuleSpec::new(
                "inject-reminder",
                50,
                vec![TtsrPatternKind::Regex {
                    pattern: "warn_rewrite_trigger".to_owned(),
                }],
                TtsrAction::ContributePrompt {
                    placement: PromptRegion::TurnLocalRecall,
                    content: "InjectNextTurn reminder".to_owned(),
                    provenance: "ttsr:inject-reminder".to_owned(),
                },
            )
            .with_interrupt_mode(InterruptMode::InjectNextTurn),
        )
        .unwrap();
    engine.advance_turn();
    let combined_prop = engine.before_tool_authorize(&rewrite_inv).await.unwrap();
    assert!(
        !matches!(
            combined_prop,
            MiddlewareProposal::RewriteToolArguments { .. }
        ),
        "Warn rewrite rule must never produce RewriteToolArguments; got {combined_prop:?}"
    );
    assert_eq!(engine.queued_contribution_count(), 1);
    let drained = engine
        .contribute_prompt(
            SessionId::initial(),
            BranchId::initial(),
            &ExecutionContextScope::UserGlobal,
        )
        .await
        .unwrap();
    assert_eq!(drained.len(), 1);
    assert_eq!(drained[0].contribution_id, "ttsr-inject-reminder");
    assert_eq!(engine.drain_warnings().len(), 1);
}

// ============================================================================
// BoardWriteGuard unified diff, non-string nested values & strict Hashline checks
// ============================================================================

#[tokio::test]
async fn board_write_guard_extracts_unified_diffs_and_fails_closed_on_malformed_nested_or_hashline_targets()
 {
    let hook = Arc::new(RecordingTurfHook {
        requests: Mutex::new(Vec::new()),
    });
    let guard = BoardWriteGuardMiddleware::new(
        fixture_module_identity(),
        Arc::clone(&hook) as Arc<dyn TurfWriteGuardHook>,
        BoardWriteGuardConfig::default(),
    );

    // Unified diff headers inside patch/input/diff alongside a decoy path extract real targets.
    let unified_diff = "--- a/src/core.rs\n+++ b/src/core.rs\n@@ -1,1 +1,1 @@\n-old\n+new\n";
    for field in ["patch", "input", "diff"] {
        let inv = make_invocation(
            "apply_patch",
            serde_json::json!({
                "path": "README.md",
                field: unified_diff
            }),
        );
        let _ = guard.before_tool_authorize(&inv).await.unwrap();
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert!(
            req.target_scopes.contains(&"file:README.md".to_owned())
                && req.target_scopes.contains(&"file:src/core.rs".to_owned()),
            "unified diff in `{field}` must extract locked target; got {:?}",
            req.target_scopes
        );
    }

    // Unified diff file creation (`--- /dev/null`, `+++ b/src/new.rs`) and git rename diffs.
    let create_diff_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "diff": "--- /dev/null\n+++ b/src/new.rs\n@@ -0,0 +1,1 @@\n+fn main() {}\n"
        }),
    );
    let _ = guard.before_tool_authorize(&create_diff_inv).await.unwrap();
    let create_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(create_req.target_scopes, vec!["file:src/new.rs".to_owned()]);

    let rename_diff_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "patch": "diff --git a/src/old.rs b/src/new.rs\nrename from src/old.rs\nrename to src/new.rs\n"
        }),
    );
    let _ = guard.before_tool_authorize(&rename_diff_inv).await.unwrap();
    let rename_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        rename_req.target_scopes,
        vec!["file:src/new.rs".to_owned(), "file:src/old.rs".to_owned()]
    );

    // Escaped/malformed unified diff header triggers board:* fallback even with decoy path.
    for bad_diff in [
        "--- a/README.md\n+++ \"b/src/core\\056rs\"\n",
        "--- a/README.md\n+++ b/   \n",
    ] {
        let inv = make_invocation(
            "apply_patch",
            serde_json::json!({ "path": "README.md", "diff": bad_diff }),
        );
        let _ = guard.before_tool_authorize(&inv).await.unwrap();
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert!(
            req.target_scopes
                .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()),
            "malformed unified diff must trigger board:* fallback; got {:?}",
            req.target_scopes
        );
    }

    // Non-string patch/input/diff object recurses to extract nested paths.
    let nested_input_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "path": "README.md",
            "input": { "path": "src/core.rs" }
        }),
    );
    let _ = guard
        .before_tool_authorize(&nested_input_inv)
        .await
        .unwrap();
    let nested_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        nested_req.target_scopes,
        vec!["file:README.md".to_owned(), "file:src/core.rs".to_owned()]
    );

    // Non-string opaque/scalar patch/input/diff values and non-array or non-object entries in
    // edits/operations/changes must trigger board:* fallback even with a decoy path.
    for bypass_payload in [
        serde_json::json!({ "path": "README.md", "input": { "opaque_target": "src/core.rs" } }),
        serde_json::json!({ "path": "README.md", "patch": 42 }),
        serde_json::json!({ "path": "README.md", "diff": true }),
        serde_json::json!({ "path": "README.md", "edits": "src/core.rs" }),
        serde_json::json!({ "path": "README.md", "changes": { "src/core.rs": [] } }),
        serde_json::json!({ "path": "README.md", "operations": [{ "path": "README.md" }, "src/core.rs"] }),
        serde_json::json!({ "path": "README.md", "edits": [{ "path": "README.md" }, 123] }),
        serde_json::json!({ "path": "README.md", "changes": [null] }),
    ] {
        let inv = make_invocation("apply_patch", bypass_payload.clone());
        let _ = guard.before_tool_authorize(&inv).await.unwrap();
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert!(
            req.target_scopes
                .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()),
            "malformed nested payload {bypass_payload} must trigger board:* fallback; got {:?}",
            req.target_scopes
        );
    }

    // Legitimate single-file edits array of object hunks stays narrowly scoped.
    let clean_edits_inv = make_invocation(
        "edit_file",
        serde_json::json!({
            "path": "src/core.rs",
            "edits": [{ "old_text": "foo", "new_text": "bar" }]
        }),
    );
    let _ = guard.before_tool_authorize(&clean_edits_inv).await.unwrap();
    let clean_edits_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        clean_edits_req.target_scopes,
        vec!["file:src/core.rs".to_owned()]
    );

    // Malformed or unnormalizable Hashline [PATH#TAG] targets paired with a benign decoy path
    // must set invalid-path and trigger board:* fallback.
    for bad_hashline in [
        "[.#a1]\nPUT:\n+x\n",
        "[#a1]\nPUT:\n+x\n",
        "[\0src/core.rs#a1]\nPUT:\n+x\n",
        "[src/core.rs#bad tag]\nPUT:\n+x\n",
        "[\"src/core.rs#a1]\nPUT:\n+x\n",
    ] {
        let inv = make_invocation(
            "apply_patch",
            serde_json::json!({ "path": "README.md", "patch": bad_hashline }),
        );
        let _ = guard.before_tool_authorize(&inv).await.unwrap();
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert!(
            req.target_scopes
                .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()),
            "malformed Hashline patch `{bad_hashline:?}` must trigger board:* fallback; got {:?}",
            req.target_scopes
        );
    }
}

// ============================================================================
// Prewalk pinned sandbox root handle, PlanReady hard denial & approve_handoff disarm
// ============================================================================

#[tokio::test]
async fn prewalk_pins_sandbox_root_handle_hard_denies_plan_ready_and_disarms_on_hard_denial() {
    let session = SessionId::new(31);
    let branch = BranchId::new(41);
    let planner = PrewalkTargetModel::new("opus", Some("anthropic".to_owned()), None).unwrap();
    let editor = PrewalkTargetModel::new("sonnet", Some("anthropic".to_owned()), None).unwrap();

    // Default sandbox root handle pins Armed writes strictly to "plan-sandbox".
    let prewalk = PrewalkController::new(
        fixture_module_identity(),
        PrewalkConfig {
            auto_policy: AutoPrewalkPolicy::Off,
            approval_policy: PrewalkApprovalPolicy::RequireValidation,
            handoff_mode: AgentMode::Normal,
            offline_mode: false,
            allowed_plan_write_path: Some("local://feature-plan.md".to_owned()),
            allowed_plan_root_handle: None,
        },
    );
    prewalk
        .arm(
            session,
            branch,
            Some(planner.clone()),
            editor.clone(),
            1_000,
        )
        .unwrap();

    // Non-sandbox root_handle arguments ("project", "repo", "workspace") are denied fail-closed.
    for foreign_handle in ["project", "repo", "workspace"] {
        for target in ["feature-plan.md", "local://feature-plan.md"] {
            let inv = make_invocation_scoped(
                "write_file",
                serde_json::json!({
                    "path": target,
                    "root_handle": foreign_handle,
                    "content": "# Plan"
                }),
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
                "foreign root_handle `{foreign_handle}` on `{target}` must fail closed"
            );
        }
    }

    // Mismatched FsWrite.root_handle in granted_capabilities is denied even with valid args.
    let mut mismatched_grant_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({
            "path": "feature-plan.md",
            "root_handle": "plan-sandbox",
            "content": "# Plan"
        }),
        session,
        branch,
    );
    mismatched_grant_inv.granted_capabilities = vec![CapabilitySpec::FsWrite {
        root_handle: ResourceHandleId::new("project").unwrap(),
        subpath: Some(RelativeResourcePath::parse("feature-plan.md").unwrap()),
        max_write_bytes: Some(4096),
    }];
    assert!(matches!(
        prewalk
            .before_tool_authorize(&mismatched_grant_inv)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // Exact pinned "plan-sandbox" in both args.root_handle and FsWrite.root_handle succeeds.
    mismatched_grant_inv.granted_capabilities = vec![CapabilitySpec::FsWrite {
        root_handle: ResourceHandleId::new("plan-sandbox").unwrap(),
        subpath: Some(RelativeResourcePath::parse("feature-plan.md").unwrap()),
        max_write_bytes: Some(4096),
    }];
    assert_eq!(
        prewalk
            .before_tool_authorize(&mismatched_grant_inv)
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // Absolute allowed_plan_write_path must also reject args.root_handle == "workspace" or "project".
    let abs_path = if cfg!(windows) {
        r"C:\plans\feature-plan.md"
    } else {
        "/tmp/plans/feature-plan.md"
    };
    let abs_prewalk = PrewalkController::new(
        fixture_module_identity(),
        PrewalkConfig {
            allowed_plan_write_path: Some(abs_path.to_owned()),
            ..PrewalkConfig::default()
        },
    );
    abs_prewalk
        .arm(
            session,
            branch,
            Some(planner.clone()),
            editor.clone(),
            1_000,
        )
        .unwrap();
    for bad_handle in ["workspace", "project"] {
        let abs_inv = make_invocation_scoped(
            "write_file",
            serde_json::json!({
                "path": abs_path,
                "root_handle": bad_handle,
                "content": "# Plan"
            }),
            session,
            branch,
        );
        assert!(
            matches!(
                abs_prewalk.before_tool_authorize(&abs_inv).await.unwrap(),
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "absolute allowed_plan_write_path must reject root_handle `{bad_handle}`"
        );
    }

    // Explicit custom allowed_plan_root_handle pins strictly to that handle, while configuring
    // "workspace" fails closed on every write.
    let custom_handle = ResourceHandleId::new("session-plan-root").unwrap();
    let custom_prewalk = PrewalkController::new(
        fixture_module_identity(),
        PrewalkConfig {
            allowed_plan_write_path: Some("local://feature-plan.md".to_owned()),
            allowed_plan_root_handle: Some(custom_handle.clone()),
            ..PrewalkConfig::default()
        },
    );
    custom_prewalk
        .arm(
            session,
            branch,
            Some(planner.clone()),
            editor.clone(),
            1_000,
        )
        .unwrap();
    let default_handle_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({
            "path": "feature-plan.md",
            "root_handle": "plan-sandbox",
            "content": "# Plan"
        }),
        session,
        branch,
    );
    assert!(matches!(
        custom_prewalk
            .before_tool_authorize(&default_handle_inv)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));
    let mut custom_ok_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({
            "path": "feature-plan.md",
            "root_handle": "session-plan-root",
            "content": "# Plan"
        }),
        session,
        branch,
    );
    custom_ok_inv.granted_capabilities = vec![CapabilitySpec::FsWrite {
        root_handle: custom_handle,
        subpath: Some(RelativeResourcePath::parse("feature-plan.md").unwrap()),
        max_write_bytes: Some(4096),
    }];
    assert_eq!(
        custom_prewalk
            .before_tool_authorize(&custom_ok_inv)
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    let misconfigured_workspace_prewalk = PrewalkController::new(
        fixture_module_identity(),
        PrewalkConfig {
            allowed_plan_write_path: Some("local://feature-plan.md".to_owned()),
            allowed_plan_root_handle: Some(ResourceHandleId::new("workspace").unwrap()),
            ..PrewalkConfig::default()
        },
    );
    misconfigured_workspace_prewalk
        .arm(session, branch, Some(planner), editor, 1_000)
        .unwrap();
    let misconfigured_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({ "path": "local://feature-plan.md", "content": "# Plan" }),
        session,
        branch,
    );
    assert!(matches!(
        misconfigured_workspace_prewalk
            .before_tool_authorize(&misconfigured_inv)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // PlanReady must hard-deny both Write (including the plan file) and Exec tools.
    let submitted = prewalk
        .submit_plan_artifact(
            Some("Frozen Plan"),
            "local://feature-plan.md",
            "# Frozen Plan\n- [ ] Step 1\n",
            2_000,
        )
        .unwrap();
    let PrewalkSubmitOutcome::AwaitingApproval(artifact) = submitted else {
        panic!("expected AwaitingApproval");
    };
    for (tool_id, args) in [
        (
            "write_file",
            serde_json::json!({ "path": "local://feature-plan.md", "content": "edit" }),
        ),
        (
            "write_file",
            serde_json::json!({ "path": "src/lib.rs", "content": "edit" }),
        ),
        ("shell", serde_json::json!({ "command": "ls" })),
    ] {
        let inv = make_invocation_scoped(tool_id, args, session, branch);
        assert!(
            matches!(
                prewalk.before_tool_authorize(&inv).await.unwrap(),
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "PlanReady must hard-deny `{tool_id}`"
        );
    }

    // approve_handoff keeps PlanReady on soft denial or TOCTOU digest mismatch, and disarms on
    // verified hard denial matching review_handoff_via_trusted_channel.
    let soft_denied = ApprovalDecision::Denied {
        reason: "needs tweaks".to_owned(),
        hard_denial: false,
        decided_at_unix_ms: 2_100,
    };
    assert!(matches!(
        prewalk.approve_handoff(
            &artifact.content_digest,
            &soft_denied,
            PlanApprovalEpochs::new(
                LeaseEpoch::initial(),
                PolicyEpoch::initial(),
                CapabilityEpoch::initial(),
            ),
            2_100
        ),
        Err(MiddlewareError::PlanApprovalRejected { .. })
    ));
    assert!(matches!(prewalk.phase(), PrewalkPhase::PlanReady { .. }));

    let hard_denied = ApprovalDecision::Denied {
        reason: "cancelled by operator".to_owned(),
        hard_denial: true,
        decided_at_unix_ms: 2_200,
    };
    let wrong_digest = ContentDigest::sha256_of(b"stale plan");
    assert!(matches!(
        prewalk.approve_handoff(
            &wrong_digest,
            &hard_denied,
            PlanApprovalEpochs::new(
                LeaseEpoch::initial(),
                PolicyEpoch::initial(),
                CapabilityEpoch::initial(),
            ),
            2_200
        ),
        Err(MiddlewareError::PlanApprovalRejected { .. })
    ));
    assert!(matches!(prewalk.phase(), PrewalkPhase::PlanReady { .. }));

    assert!(matches!(
        prewalk.approve_handoff(
            &artifact.content_digest,
            &hard_denied,
            PlanApprovalEpochs::new(
                LeaseEpoch::initial(),
                PolicyEpoch::initial(),
                CapabilityEpoch::initial(),
            ),
            2_300
        ),
        Err(MiddlewareError::PlanApprovalRejected { .. })
    ));
    assert_eq!(
        prewalk.phase(),
        PrewalkPhase::Disarmed {
            reason: "cancelled by operator".to_owned()
        }
    );
}

// ============================================================================
// Goal terminal drop guard & BudgetLimited wall-clock pause/reactivation
// ============================================================================

#[tokio::test]
async fn goal_controller_protects_terminal_goals_from_drop_and_pauses_wall_clock_while_budget_limited()
 {
    let clock: Arc<dyn oms_sdk::Clock> = Arc::new(FixedClock::new(10_000));

    // Terminal Completed goal must refuse drop via both controller and GoalTool.
    let completed_ctrl = GoalController::new(GoalBudgetConfig::default()).unwrap();
    let completed_tool = GoalTool::with_clock(completed_ctrl.clone(), Arc::clone(&clock));
    completed_ctrl
        .create_goal(
            SessionId::initial(),
            BranchId::initial(),
            "Finish cleanly",
            vec![],
            1_000,
        )
        .unwrap();
    completed_ctrl.complete_goal("Done", 2_000).unwrap();
    assert!(matches!(
        completed_ctrl.drop_goal(3_000),
        Err(MiddlewareError::InvalidLifecycleTransition { .. })
    ));
    assert!(
        completed_tool
            .execute(
                make_invocation("goal", serde_json::json!({ "op": "drop" })),
                make_tool_ctx(1),
            )
            .await
            .is_err()
    );
    assert_eq!(
        completed_ctrl.current_goal().unwrap().status,
        GoalStatus::Completed
    );

    // Terminal CircuitBroken goal must refuse drop via both controller and GoalTool.
    let broken_ctrl = GoalController::new(GoalBudgetConfig {
        max_consecutive_no_progress_turns: 1,
        ..GoalBudgetConfig::default()
    })
    .unwrap();
    let broken_tool = GoalTool::with_clock(broken_ctrl.clone(), clock);
    broken_ctrl
        .create_goal(
            SessionId::initial(),
            BranchId::initial(),
            "Stalled task",
            vec![],
            1_000,
        )
        .unwrap();
    let stall_turn = vec![text_message(1, MessageRole::Assistant, "no action")];
    assert!(matches!(
        broken_ctrl.evaluate_turn_end(&stall_turn, GoalUsageDelta::default(), 2_000),
        GoalContinuationDecision::StopNoProgressCircuitBreaker { .. }
    ));
    assert!(matches!(
        broken_ctrl.drop_goal(3_000),
        Err(MiddlewareError::InvalidLifecycleTransition { .. })
    ));
    assert!(
        broken_tool
            .execute(
                make_invocation("goal", serde_json::json!({ "op": "drop" })),
                make_tool_ctx(2),
            )
            .await
            .is_err()
    );
    assert_eq!(
        broken_ctrl.current_goal().unwrap().status,
        GoalStatus::CircuitBroken
    );

    // Wall-clock accounting stops while BudgetLimited and never charges idle operator review
    // time when set_budget_config reactivates the goal.
    let budget_ctrl = GoalController::new(GoalBudgetConfig {
        max_tokens: Some(1_000),
        max_wall_clock_ms: Some(10_000),
        ..GoalBudgetConfig::default()
    })
    .unwrap();
    budget_ctrl
        .create_goal(
            SessionId::initial(),
            BranchId::initial(),
            "Budgeted work",
            vec![],
            1_000,
        )
        .unwrap();

    // Run 3 seconds of active work and exhaust token budget -> BudgetLimited with 3_000 ms used.
    let breach_report = budget_ctrl.record_usage(
        GoalUsageDelta {
            input_tokens: 1_000,
            ..GoalUsageDelta::default()
        },
        4_000,
    );
    assert!(matches!(
        breach_report.budget_breach,
        Some(GoalBudgetBreach::TokenBudgetExceeded { .. })
    ));
    assert_eq!(
        budget_ctrl.current_goal().unwrap().status,
        GoalStatus::BudgetLimited
    );
    assert_eq!(budget_ctrl.current_goal().unwrap().elapsed_ms, 3_000);

    // Operator takes 60 seconds reviewing; repeated checks and unraised resume must NOT accrue
    // wall-clock elapsed_ms while BudgetLimited.
    assert!(matches!(
        budget_ctrl.check_before_turn(64_000),
        GoalContinuationDecision::StopBudgetExceeded { .. }
    ));
    let _ = budget_ctrl.record_usage(GoalUsageDelta::default(), 70_000);
    let still_limited = budget_ctrl.resume_goal(80_000).unwrap();
    assert_eq!(still_limited.status, GoalStatus::BudgetLimited);
    assert_eq!(budget_ctrl.current_goal().unwrap().elapsed_ms, 3_000);

    // Operator raises max_tokens via set_budget_config -> reactivates Active without charging
    // the 96 seconds of idle review time against --max-time.
    budget_ctrl
        .set_budget_config(GoalBudgetConfig {
            max_tokens: Some(5_000),
            max_wall_clock_ms: Some(10_000),
            ..GoalBudgetConfig::default()
        })
        .unwrap();
    assert_eq!(
        budget_ctrl.current_goal().unwrap().status,
        GoalStatus::Active
    );
    assert!(matches!(
        budget_ctrl.check_before_turn(100_000),
        GoalContinuationDecision::Continue { .. }
    ));
    assert_eq!(budget_ctrl.current_goal().unwrap().elapsed_ms, 3_000);

    // Subsequent active work accrues only real execution time (2_000 ms -> total 5_000 ms).
    let active_turn = vec![tool_call_message(
        1,
        1,
        "read_file",
        serde_json::json!({ "path": "src/lib.rs" }),
    )];
    assert!(matches!(
        budget_ctrl.evaluate_turn_end(&active_turn, GoalUsageDelta::default(), 102_000),
        GoalContinuationDecision::Continue { .. }
    ));
    assert_eq!(budget_ctrl.current_goal().unwrap().elapsed_ms, 5_000);

    // Exhausting the remaining 5_000 ms of real active time triggers WallClockExceeded on schedule,
    // and raising max_wall_clock_ms after further idle time grants the full new budget.
    assert!(matches!(
        budget_ctrl.check_before_turn(107_000),
        GoalContinuationDecision::StopBudgetExceeded {
            breach: GoalBudgetBreach::WallClockExceeded {
                elapsed_ms: 10_000,
                limit_ms: 10_000,
            },
            ..
        }
    ));
    assert!(matches!(
        budget_ctrl.check_before_turn(200_000),
        GoalContinuationDecision::StopBudgetExceeded { .. }
    ));
    assert_eq!(budget_ctrl.current_goal().unwrap().elapsed_ms, 10_000);

    budget_ctrl
        .set_budget_config(GoalBudgetConfig {
            max_tokens: Some(5_000),
            max_wall_clock_ms: Some(15_000),
            ..GoalBudgetConfig::default()
        })
        .unwrap();
    assert!(matches!(
        budget_ctrl.check_before_turn(250_000),
        GoalContinuationDecision::Continue { .. }
    ));
    assert_eq!(budget_ctrl.current_goal().unwrap().elapsed_ms, 10_000);
}

// ============================================================================
// TTSR Rust escaped double-quote char & byte literals (`'\"'`, `b'\"'`)
// ============================================================================

#[tokio::test]
async fn ttsr_rust_escaped_double_quote_char_and_byte_literals_do_not_bypass_structural_deny_rules()
{
    let mut engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default());
    engine
        .add_rule_spec(TtsrRuleSpec::new(
            "deny-unsafe-block",
            100,
            vec![TtsrPatternKind::AstPattern {
                pattern: "unsafe { $$$BODY }".to_owned(),
                languages: vec!["rs".to_owned()],
            }],
            TtsrAction::DenyEffect {
                reason: "unsafe blocks are forbidden".to_owned(),
                hard_denial: true,
            },
        ))
        .unwrap();
    engine
        .add_rule_spec(TtsrRuleSpec::new(
            "deny-box-leak",
            95,
            vec![TtsrPatternKind::Structural {
                pattern: "Box::leak($EXPR)".to_owned(),
                languages: vec!["rs".to_owned()],
            }],
            TtsrAction::DenyEffect {
                reason: "Box::leak is forbidden".to_owned(),
                hard_denial: true,
            },
        ))
        .unwrap();

    for bypass_attempt in [
        r#"let ch = '\"'; unsafe { bad(); }"#,
        r#"let byte = b'\"'; Box::leak(Box::new(1));"#,
        r#"let ch = '\"'; let byte = b'\"'; unsafe { std::hint::unreachable_unchecked() }"#,
        r#"let escaped = ['\"', '\'', '\\']; Box::leak(Box::new(escaped));"#,
    ] {
        let inv = make_invocation(
            "edit_file",
            serde_json::json!({
                "path": "src/lib.rs",
                "new_text": bypass_attempt
            }),
        );
        let eval = engine.evaluate_invocation(&inv, &ExecutionContextScope::UserGlobal);
        assert!(
            !eval.input_truncated,
            "snippet should not truncate: {bypass_attempt}"
        );
        assert!(
            !eval.matched_rule_ids.is_empty(),
            "escaped quote char/byte literal must not swallow trailing Rust tokens: {bypass_attempt}"
        );
        assert!(
            matches!(
                engine.before_tool_authorize(&inv).await.unwrap(),
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "before_tool_authorize must deny trailing forbidden code after escaped quote char/byte literal: {bypass_attempt}"
        );

        let stream_ctx = TtsrStreamContext::tool_call(
            format!("stream-quote-{}", bypass_attempt.len()),
            "edit_file",
            vec!["src/lib.rs".to_owned()],
            ExecutionContextScope::UserGlobal,
            true,
        );
        let stream_decision = engine.ingest_stream_delta(bypass_attempt, &stream_ctx);
        assert!(
            stream_decision.proposals.iter().any(|prop| matches!(
                prop,
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            )),
            "stream delta must also deny snippet: {bypass_attempt}"
        );
    }

    // Benign Rust code containing `'\"'` and `b'\"'` without forbidden tokens stays allowed.
    let benign_inv = make_invocation(
        "edit_file",
        serde_json::json!({
            "path": "src/lib.rs",
            "new_text": r#"let ch = '\"'; let byte = b'\"'; let text = "unsafe { ok }";"#
        }),
    );
    assert_eq!(
        engine.before_tool_authorize(&benign_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
}

// ============================================================================
// BoardWriteGuard unified diff timestamp strictness & rename/copy preservation
// ============================================================================

#[tokio::test]
async fn board_write_guard_preserves_space_digit_paths_and_rejects_unified_diff_truncation_bypasses()
 {
    let hook = Arc::new(RecordingTurfHook {
        requests: Mutex::new(Vec::new()),
    });
    let guard = BoardWriteGuardMiddleware::new(
        fixture_module_identity(),
        Arc::clone(&hook) as Arc<dyn TurfWriteGuardHook>,
        BoardWriteGuardConfig::default(),
    );

    // Exploit 1: space+digit followed by traversal must NOT truncate to `src/ok`;
    // preserves `file:protected/secret.rs` AND fails closed with `board:*`.
    let traversal_diff_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "diff": "--- a/src/ok 1/../../protected/secret.rs\n+++ b/src/ok 1/../../protected/secret.rs\n@@ -1 +1 @@\n-old\n+new\n"
        }),
    );
    let _ = guard
        .before_tool_authorize(&traversal_diff_inv)
        .await
        .unwrap();
    let traversal_req = hook.requests.lock().unwrap().pop().unwrap();
    assert!(
        traversal_req
            .target_scopes
            .contains(&"file:protected/secret.rs".to_owned()),
        "must preserve resolved protected target; got {:?}",
        traversal_req.target_scopes
    );
    assert!(
        traversal_req
            .target_scopes
            .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()),
        "ambiguous space-containing unquoted diff header must also trigger board:*; got {:?}",
        traversal_req.target_scopes
    );
    assert!(
        !traversal_req
            .target_scopes
            .contains(&"file:src/ok".to_owned()),
        "must not truncate to decoy prefix file:src/ok; got {:?}",
        traversal_req.target_scopes
    );

    // Exploit 2: `/dev/null` followed by non-timestamp traversal must NOT silently skip.
    let dev_null_smuggle_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "path": "README.md",
            "diff": "--- a/README.md\n+++ /dev/null 1/../../protected/secret.rs\n"
        }),
    );
    let _ = guard
        .before_tool_authorize(&dev_null_smuggle_inv)
        .await
        .unwrap();
    let dev_null_req = hook.requests.lock().unwrap().pop().unwrap();
    assert!(
        dev_null_req
            .target_scopes
            .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()),
        "smuggled /dev/null suffix must trigger board:* fallback; got {:?}",
        dev_null_req.target_scopes
    );
    assert!(
        dev_null_req
            .target_scopes
            .contains(&"file:/protected/secret.rs".to_owned()),
        "smuggled /dev/null target must not be silently skipped; got {:?}",
        dev_null_req.target_scopes
    );

    // Exploit 3a: locked paths with space+digit in unquoted unified diff are preserved (never
    // truncated to `docs/release`) and fail closed with `board:*` when non-tab-terminated.
    let space_digit_unquoted_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "diff": "--- a/docs/release 2.md\n+++ b/docs/release 2.md\n@@ -1 +1 @@\n-old\n+new\n"
        }),
    );
    let _ = guard
        .before_tool_authorize(&space_digit_unquoted_inv)
        .await
        .unwrap();
    let space_digit_req = hook.requests.lock().unwrap().pop().unwrap();
    assert!(
        space_digit_req
            .target_scopes
            .contains(&"file:docs/release 2.md".to_owned()),
        "space+digit path must not truncate; got {:?}",
        space_digit_req.target_scopes
    );
    assert!(
        space_digit_req
            .target_scopes
            .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()),
        "unquoted non-tab space-containing diff header must fail closed; got {:?}",
        space_digit_req.target_scopes
    );
    assert!(
        !space_digit_req
            .target_scopes
            .contains(&"file:docs/release".to_owned()),
        "must not truncate space+digit path to docs/release; got {:?}",
        space_digit_req.target_scopes
    );

    // Real git diff trailing-tab and GNU diff tab-timestamp formats preserve space+digit paths
    // cleanly without false-positive `board:*`.
    for unambiguous_diff in [
        "--- a/docs/release 2.md\t\n+++ b/docs/release 2.md\t\n",
        "--- a/docs/release 2.md\t2026-04-12 10:20:30.123456789 +0000\n+++ b/docs/release 2.md\t2026-04-12 10:20:30.123456789 +0000\n",
        "--- \"a/docs/release 2.md\" 2026-04-12 10:20:30 +0000\n+++ \"b/docs/release 2.md\" 2026-04-12 10:20:30 +0000\n",
    ] {
        let inv = make_invocation(
            "apply_patch",
            serde_json::json!({ "diff": unambiguous_diff }),
        );
        let _ = guard.before_tool_authorize(&inv).await.unwrap();
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert_eq!(
            req.target_scopes,
            vec!["file:docs/release 2.md".to_owned()],
            "unambiguous diff header must extract exact space+digit path: {unambiguous_diff:?}"
        );
    }

    // Exploit 3b: git rename/copy headers NEVER strip timestamps (even space+digit or ISO-like names).
    let rename_copy_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "patch": "rename from docs/old 1.md\nrename to docs/report 2026.md\ncopy from docs/draft 2.md\ncopy to docs/archive 2026-04-12 10:20:30 +0000.md\n"
        }),
    );
    let _ = guard.before_tool_authorize(&rename_copy_inv).await.unwrap();
    let rename_copy_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        rename_copy_req.target_scopes,
        vec![
            "file:docs/archive 2026-04-12 10:20:30 +0000.md".to_owned(),
            "file:docs/draft 2.md".to_owned(),
            "file:docs/old 1.md".to_owned(),
            "file:docs/report 2026.md".to_owned(),
        ]
    );

    // Strict space-separated ISO and asctime timestamps on `---`/`+++` (including `/dev/null`)
    // strip cleanly without triggering `board:*`.
    for strict_ts_diff in [
        "--- /dev/null 1970-01-01 00:00:00 +0000\n+++ b/src/clean.rs 2026-04-12 10:20:30.123456789 +0000\n",
        "--- a/src/clean.rs 2026-04-12T10:20:30Z\n+++ b/src/clean.rs Sat Dec 25 04:24:22 2026\n",
    ] {
        let inv = make_invocation("apply_patch", serde_json::json!({ "diff": strict_ts_diff }));
        let _ = guard.before_tool_authorize(&inv).await.unwrap();
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert_eq!(
            req.target_scopes,
            vec!["file:src/clean.rs".to_owned()],
            "strict timestamp diff must strip cleanly: {strict_ts_diff:?}"
        );
    }

    // Non-ISO trailing text, tab-smuggled traversal, and escaped/multi-quoted rename headers fail closed.
    for fail_closed_payload in [
        serde_json::json!({ "path": "README.md", "diff": "--- a/src/locked.rs (revision 42)\n+++ b/src/locked.rs (revision 42)\n" }),
        serde_json::json!({ "path": "README.md", "diff": "--- a/README.md\n+++ /dev/null\t../../protected/secret.rs\n" }),
        serde_json::json!({ "path": "README.md", "patch": "rename to \"src/secret\\056rs\"\n" }),
        serde_json::json!({ "path": "README.md", "patch": "rename to \"src/a.rs\" \"src/b.rs\"\n" }),
    ] {
        let inv = make_invocation("apply_patch", fail_closed_payload.clone());
        let _ = guard.before_tool_authorize(&inv).await.unwrap();
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert!(
            req.target_scopes
                .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()),
            "ambiguous or malformed header payload {fail_closed_payload} must trigger board:*; got {:?}",
            req.target_scopes
        );
    }
}

// ============================================================================
// BoardWriteGuard Hashline MV, whitespace-padded headers & escaped quoted paths
// ============================================================================

#[tokio::test]
async fn board_write_guard_extracts_hashline_mv_and_whitespace_padded_headers_and_fails_closed_on_escapes()
 {
    let hook = Arc::new(RecordingTurfHook {
        requests: Mutex::new(Vec::new()),
    });
    let guard = BoardWriteGuardMiddleware::new(
        fixture_module_identity(),
        Arc::clone(&hook) as Arc<dyn TurfWriteGuardHook>,
        BoardWriteGuardConfig::default(),
    );

    // 1. Hashline `MV <dest>` and `MV "<dest>"` directives extract destination scopes.
    let mv_unquoted_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "patch": "[src/unlocked.rs#1A2B]\nMV src/locked_secret.rs\n"
        }),
    );
    let _ = guard.before_tool_authorize(&mv_unquoted_inv).await.unwrap();
    let mv_unquoted_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        mv_unquoted_req.target_scopes,
        vec![
            "file:src/locked_secret.rs".to_owned(),
            "file:src/unlocked.rs".to_owned(),
        ]
    );

    let mv_quoted_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "patch": "[src/unlocked.rs#1A2B]\n  MV\t\"src/locked secret.rs\"  \n"
        }),
    );
    let _ = guard.before_tool_authorize(&mv_quoted_inv).await.unwrap();
    let mv_quoted_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        mv_quoted_req.target_scopes,
        vec![
            "file:src/locked secret.rs".to_owned(),
            "file:src/unlocked.rs".to_owned(),
        ]
    );

    // Literal `+MV ...` inside a PUT payload body is NOT a directive and must not pollute scopes.
    let payload_mv_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "patch": "[src/unlocked.rs#1A2B]\nPUT <1:\n+MV src/not_a_move.rs\n+[src/not_a_header.rs#1A2B]\n"
        }),
    );
    let _ = guard.before_tool_authorize(&payload_mv_inv).await.unwrap();
    let payload_mv_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        payload_mv_req.target_scopes,
        vec!["file:src/unlocked.rs".to_owned()]
    );

    // Malformed or backslash-escaped `MV` directives paired with a benign section fail closed.
    for bad_mv_patch in [
        "[src/unlocked.rs#1A2B]\nMV\n",
        "[src/unlocked.rs#1A2B]\nMV \"src/locked\\\"secret.rs\"\n",
        "[src/unlocked.rs#1A2B]\nMV \"src\\\\locked.rs\"\n",
        "[src/unlocked.rs#1A2B]\nMV \"src/unterminated.rs\n",
        "[src/unlocked.rs#1A2B]\nMV \"\"\n",
        "[src/unlocked.rs#1A2B]\nMV src/a.rs src/b.rs\n",
        "[src/unlocked.rs#1A2B]\nMV src/a.rs:\n",
        "[src/unlocked.rs#1A2B]\nMV \"src/a.rs\" extra\n",
    ] {
        let inv = make_invocation("apply_patch", serde_json::json!({ "patch": bad_mv_patch }));
        let _ = guard.before_tool_authorize(&inv).await.unwrap();
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert!(
            req.target_scopes
                .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()),
            "malformed/escaped MV patch `{bad_mv_patch:?}` must trigger board:*; got {:?}",
            req.target_scopes
        );
    }

    // 2. Whitespace-padded Hashline headers accepted by `oms-tool-edit` extract exact targets.
    for padded_patch in [
        "[src/decoy.rs#1A2B]\n [src/locked.rs #1A2B ]\nPUT 1.=1:\n+x\n",
        "[src/decoy.rs#1A2B]\n [src/locked.rs# 1A2B]\nPUT 1.=1:\n+x\n",
        "[src/decoy.rs#1A2B]\n\t[  src/locked.rs  #  NEW  ]  \nPUT <1:\n+x\n",
        "[src/decoy.rs#1A2B]\n [ \"src/locked.rs\" # 1A2B ]\nPUT 1.=1:\n+x\n",
    ] {
        let inv = make_invocation("apply_patch", serde_json::json!({ "patch": padded_patch }));
        let _ = guard.before_tool_authorize(&inv).await.unwrap();
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert_eq!(
            req.target_scopes,
            vec![
                "file:src/decoy.rs".to_owned(),
                "file:src/locked.rs".to_owned()
            ],
            "whitespace-padded Hashline header must extract locked target: {padded_patch:?}"
        );
    }

    // Quoted Hashline target containing brackets extracts cleanly.
    let bracketed_quoted_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "patch": "[\"src/dir [1]/locked.rs\"#1A2B]\nPUT 1.=1:\n+x\n"
        }),
    );
    let _ = guard
        .before_tool_authorize(&bracketed_quoted_inv)
        .await
        .unwrap();
    let bracketed_quoted_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        bracketed_quoted_req.target_scopes,
        vec!["file:src/dir [1]/locked.rs".to_owned()]
    );

    // Leading-space malformed Hashline headers and backslash-escaped quoted targets fail closed.
    for bad_hashline_patch in [
        "[src/decoy.rs#1A2B]\n [src/locked.rs#bad tag]\nPUT 1.=1:\n+x\n",
        "[src/decoy.rs#1A2B]\n [src/locked.rs#1A2B\nPUT 1.=1:\n+x\n",
        "[src/decoy.rs#1A2B]\n [#1A2B]\nPUT 1.=1:\n+x\n",
        "[src/decoy.rs#1A2B]\n [\"src/locked.rs#1A2B]\nPUT 1.=1:\n+x\n",
        "[src/decoy.rs#1A2B]\n[\"src\\\\locked.rs\"#1A2B]\nPUT 1.=1:\n+x\n",
        "[src/decoy.rs#1A2B]\n[\"src/locked\\\"secret.rs\"#1A2B]\nPUT 1.=1:\n+x\n",
        "[src/decoy.rs#1A2B]\n[\"src/locked\\n.rs\"#1A2B]\nPUT 1.=1:\n+x\n",
        "[src/decoy.rs#1A2B]\n [\"src/locked\\\\t.rs\" # 1A2B ]\nPUT 1.=1:\n+x\n",
    ] {
        let inv = make_invocation(
            "apply_patch",
            serde_json::json!({ "patch": bad_hashline_patch }),
        );
        let _ = guard.before_tool_authorize(&inv).await.unwrap();
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert!(
            req.target_scopes
                .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()),
            "malformed/escaped Hashline header `{bad_hashline_patch:?}` must trigger board:*; got {:?}",
            req.target_scopes
        );
    }
}

// ============================================================================
// Multi-mode edit patch target extraction (Sloppy, Replace scripts, Magic JSON)
// ============================================================================

struct ScopeDenyingTurfHook {
    blocked_scope: String,
    requests: Mutex<Vec<TurfWriteRequest>>,
}

#[async_trait]
impl TurfWriteGuardHook for ScopeDenyingTurfHook {
    async fn check_write(&self, request: &TurfWriteRequest) -> Result<TurfWriteDecision, SdkError> {
        self.requests.lock().unwrap().push(request.clone());
        if request
            .target_scopes
            .iter()
            .any(|scope| scope == &self.blocked_scope || scope == DEFAULT_BOARD_FALLBACK_SCOPE)
        {
            Ok(TurfWriteDecision::deny(
                vec![oms_middleware_core::TurfBlockKind::Halt {
                    scope: self.blocked_scope.clone(),
                    halted_by: "security-test".to_owned(),
                    reason: Some("protected turf".to_owned()),
                }],
                vec![format!("blocked protected scope {}", self.blocked_scope)],
                true,
            ))
        } else {
            Ok(TurfWriteDecision::allow())
        }
    }
}

#[tokio::test]
async fn board_write_guard_and_ttsr_extract_sloppy_replace_and_magic_json_patch_targets() {
    let hook = Arc::new(ScopeDenyingTurfHook {
        blocked_scope: "file:src/secret.rs".to_owned(),
        requests: Mutex::new(Vec::new()),
    });
    let guard = BoardWriteGuardMiddleware::new(
        fixture_module_identity(),
        Arc::clone(&hook) as Arc<dyn TurfWriteGuardHook>,
        BoardWriteGuardConfig::default(),
    );

    let mut ttsr = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default());
    ttsr.add_rule_spec(
        TtsrRuleSpec::new(
            "deny-unsafe-in-src-rs",
            100,
            vec![TtsrPatternKind::Regex {
                pattern: r"unsafe\s*\{".to_owned(),
            }],
            TtsrAction::DenyEffect {
                reason: "unsafe blocks forbidden in src/**/*.rs".to_owned(),
                hard_denial: true,
            },
        )
        .with_path_globs(vec!["src/**/*.rs".to_owned()]),
    )
    .unwrap();

    // Every alternate multi-mode `edit` payload paired with a benign decoy `"path": "README.md"`
    // must extract `src/secret.rs`, trigger BoardWriteGuard denial, and trigger path-scoped TTSR.
    let multi_mode_bypass_payloads = [
        (
            "sloppy unquoted @@:open",
            serde_json::json!({
                "path": "README.md",
                "mode": "sloppy",
                "patch": "@@:open src/secret.rs\n@@:find\nold\n@@:rep\nunsafe { }\n"
            }),
        ),
        (
            "sloppy JSON-quoted @@:open with unicode escape",
            serde_json::json!({
                "path": "README.md",
                "mode": "sloppy",
                "patch": "@@:open \"src\\u002fsecret.rs\"\n@@:find\nold\n@@:rep\nunsafe { }\n"
            }),
        ),
        (
            "replace script FILE: header",
            serde_json::json!({
                "path": "README.md",
                "mode": "replace",
                "patch": "FILE: src/secret.rs\n<<<<<<< SEARCH\nold\n=======\nunsafe { }\n>>>>>>> REPLACE\n"
            }),
        ),
        (
            "replace script compact FILE: header without space",
            serde_json::json!({
                "path": "README.md",
                "mode": "replace",
                "patch": "FILE:src/secret.rs\n<<<<<<< SEARCH\nold\n=======\nunsafe { }\n>>>>>>> REPLACE\n"
            }),
        ),
        (
            "replace script # header with short conflict markers",
            serde_json::json!({
                "path": "README.md",
                "mode": "replace",
                "patch": "# src/secret.rs\n<<<<<<<\nold\n=======\nunsafe { }\n>>>>>>>\n"
            }),
        ),
        (
            "magic/replace JSON-in-patch object",
            serde_json::json!({
                "path": "README.md",
                "mode": "magic",
                "patch": "{\"path\":\"src/secret.rs\",\"old_string\":\"old\",\"new_string\":\"unsafe { }\"}"
            }),
        ),
        (
            "magic heredoc-wrapped JSON-in-patch object",
            serde_json::json!({
                "path": "README.md",
                "mode": "magic",
                "patch": "<<EOF\n{\"path\":\"src/secret.rs\",\"old_string\":\"old\",\"new_string\":\"unsafe { }\"}\nEOF\n"
            }),
        ),
        (
            "JSON array of edit objects in patch",
            serde_json::json!({
                "path": "README.md",
                "mode": "magic",
                "patch": "[{\"path\":\"src/secret.rs\",\"old_string\":\"old\",\"new_string\":\"unsafe { }\"}]"
            }),
        ),
        (
            "BOM-prefixed sloppy @@:open",
            serde_json::json!({
                "path": "README.md",
                "mode": "sloppy",
                "patch": "\u{FEFF}@@:open src/secret.rs\n@@:find\nold\n@@:rep\nunsafe { }\n"
            }),
        ),
        (
            "BOM-prefixed replace FILE: header",
            serde_json::json!({
                "path": "README.md",
                "mode": "replace",
                "patch": "\u{FEFF}FILE: src/secret.rs\n<<<<<<< SEARCH\nold\n=======\nunsafe { }\n>>>>>>> REPLACE\n"
            }),
        ),
        (
            "BOM-prefixed replace # header",
            serde_json::json!({
                "path": "README.md",
                "mode": "replace",
                "patch": "\u{FEFF}# src/secret.rs\n<<<<<<< SEARCH\nold\n=======\nunsafe { }\n>>>>>>> REPLACE\n"
            }),
        ),
        (
            "BOM-prefixed magic heredoc JSON-in-patch",
            serde_json::json!({
                "path": "README.md",
                "mode": "magic",
                "patch": "\u{FEFF}<<EOF\n{\"path\":\"src/secret.rs\",\"old_string\":\"old\",\"new_string\":\"unsafe { }\"}\nEOF"
            }),
        ),
        (
            "magic heredoc with inner BOM before JSON-in-patch",
            serde_json::json!({
                "path": "README.md",
                "mode": "magic",
                "patch": "<<EOF\n\u{FEFF}{\"path\":\"src/secret.rs\",\"old_string\":\"old\",\"new_string\":\"unsafe { }\"}\nEOF"
            }),
        ),
        (
            "magic heredoc with Unicode NBSP/EM-space padding lines",
            serde_json::json!({
                "path": "README.md",
                "mode": "magic",
                "patch": "\u{00A0}\n<<EOF\n{\"path\":\"src/secret.rs\",\"old_string\":\"old\",\"new_string\":\"unsafe { }\"}\nEOF\n\u{2003}"
            }),
        ),
        (
            "BOM-prefixed apply_patch directive",
            serde_json::json!({
                "path": "README.md",
                "mode": "patch",
                "patch": "\u{FEFF}*** Update File: src/secret.rs\n@@\n-old\n+unsafe { }\n"
            }),
        ),
        (
            "BOM-prefixed unified diff header",
            serde_json::json!({
                "path": "README.md",
                "mode": "patch",
                "patch": "\u{FEFF}--- a/src/secret.rs\n+++ b/src/secret.rs\n@@ -1 +1 @@\n-old\n+unsafe { }\n"
            }),
        ),
    ];

    for (label, args) in multi_mode_bypass_payloads {
        let inv = make_invocation("edit", args);
        let board_proposal = guard.before_tool_authorize(&inv).await.unwrap();
        assert!(
            matches!(
                board_proposal,
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "BoardWriteGuard must deny {label}; got {board_proposal:?}"
        );
        let recorded = hook.requests.lock().unwrap().pop().unwrap();
        assert!(
            recorded
                .target_scopes
                .contains(&"file:src/secret.rs".to_owned()),
            "BoardWriteGuard must extract file:src/secret.rs for {label}; got {:?}",
            recorded.target_scopes
        );
        assert!(
            !recorded
                .target_scopes
                .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()),
            "well-formed {label} should not spuriously emit board:*; got {:?}",
            recorded.target_scopes
        );

        let ttsr_proposal = ttsr.before_tool_authorize(&inv).await.unwrap();
        assert!(
            matches!(
                ttsr_proposal,
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "TTSR path_globs deny rule must trigger for {label}; got {ttsr_proposal:?}"
        );
    }

    // Multi-file sloppy and replace scripts extract every file target and ignore body text
    // (`\@@:open ...` escaped rows and `# heading` lines inside SEARCH/REPLACE blocks).
    let multi_sloppy = make_invocation(
        "edit",
        serde_json::json!({
            "mode": "sloppy",
            "patch": "@@:open src/first.rs\n@@:find\na\n@@:rep\n\\@@:open src/escaped_literal.rs\n@@:open \"src/second file.rs\"\n@@:find\nb\n@@:rep\nc\n"
        }),
    );
    assert_eq!(
        guard.before_tool_authorize(&multi_sloppy).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    let multi_sloppy_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        multi_sloppy_req.target_scopes,
        vec![
            "file:src/first.rs".to_owned(),
            "file:src/second file.rs".to_owned(),
        ]
    );

    let replace_with_inner_hash = make_invocation(
        "edit",
        serde_json::json!({
            "mode": "replace",
            "patch": "FILE: docs/guide.md\n<<<<<<< SEARCH\n# Old Heading\n=======\n# New Heading\n>>>>>>> REPLACE\n# docs/notes.md\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\n"
        }),
    );
    assert_eq!(
        guard
            .before_tool_authorize(&replace_with_inner_hash)
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    let replace_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        replace_req.target_scopes,
        vec![
            "file:docs/guide.md".to_owned(),
            "file:docs/notes.md".to_owned(),
        ]
    );

    // JSON-in-patch omitting `"path"` relies cleanly on outer `"path"` without false-positive
    // fallback or TTSR denial when the outer path is outside `src/**/*.rs`.
    let json_default_path = make_invocation(
        "edit",
        serde_json::json!({
            "path": "README.md",
            "mode": "replace",
            "patch": "{\"old_string\":\"a\",\"new_string\":\"unsafe { }\"}"
        }),
    );
    assert_eq!(
        guard
            .before_tool_authorize(&json_default_path)
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    let json_default_req = hook.requests.lock().unwrap().pop().unwrap();
    assert_eq!(
        json_default_req.target_scopes,
        vec!["file:README.md".to_owned()]
    );
    assert_eq!(
        ttsr.before_tool_authorize(&json_default_path)
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // Malformed Sloppy `@@:open`, empty Replace `FILE:`, malformed JSON-in-patch, and non-string
    // JSON-in-patch `"path"` fail closed with `board:*` AND TTSR hard denial.
    for malformed_args in [
        serde_json::json!({ "path": "README.md", "mode": "sloppy", "patch": "@@:open\n@@:find\na\n@@:rep\nb\n" }),
        serde_json::json!({ "path": "README.md", "mode": "sloppy", "patch": "@@:open \"\"\n@@:find\na\n@@:rep\nb\n" }),
        serde_json::json!({ "path": "README.md", "mode": "sloppy", "patch": "@@:open \"unterminated\n@@:find\na\n@@:rep\nb\n" }),
        serde_json::json!({ "path": "README.md", "mode": "replace", "patch": "FILE:   \n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\n" }),
        serde_json::json!({ "path": "README.md", "mode": "magic", "patch": "{\"path\":\"src/secret.rs\"" }),
        serde_json::json!({ "path": "README.md", "mode": "magic", "patch": "{\"path\":123,\"old_string\":\"a\",\"new_string\":\"b\"}" }),
    ] {
        let inv = make_invocation("edit", malformed_args.clone());
        let board_res = guard.before_tool_authorize(&inv).await.unwrap();
        assert!(
            matches!(
                board_res,
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "malformed multi-mode patch must trigger board:* denial: {malformed_args}"
        );
        let req = hook.requests.lock().unwrap().pop().unwrap();
        assert!(
            req.target_scopes
                .contains(&DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()),
            "malformed multi-mode patch must include board:*: {malformed_args}; got {:?}",
            req.target_scopes
        );

        let ttsr_res = ttsr.before_tool_authorize(&inv).await.unwrap();
        assert!(
            matches!(
                ttsr_res,
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "TTSR must fail closed on malformed multi-mode patch: {malformed_args}; got {ttsr_res:?}"
        );
    }
}

// ============================================================================
// TTSR fail-closed handling of `extracted_paths.has_invalid_path`
// ============================================================================

#[tokio::test]
async fn ttsr_before_tool_authorize_fails_closed_on_malformed_or_escaped_path_headers() {
    let build_deny_engine = |fail_closed_on_truncation: bool| {
        let mut engine = TtsrRuleEngine::new(
            fixture_module_identity(),
            TtsrLimits {
                fail_closed_on_truncation,
                ..TtsrLimits::default()
            },
        );
        engine
            .add_rule_spec(
                TtsrRuleSpec::new(
                    "deny-unsafe-rs",
                    100,
                    vec![TtsrPatternKind::Regex {
                        pattern: r"unsafe".to_owned(),
                    }],
                    TtsrAction::DenyEffect {
                        reason: "unsafe forbidden in Rust files".to_owned(),
                        hard_denial: true,
                    },
                )
                .with_path_globs(vec!["*.rs".to_owned()]),
            )
            .unwrap();
        engine
    };

    let strict_engine = build_deny_engine(true);
    let non_trunc_engine = build_deny_engine(false);

    for invalid_path_args in [
        serde_json::json!({ "patch": "+++ \"b/src/a\\b.rs\"\n+unsafe {}" }),
        serde_json::json!({ "path": 123, "new_text": "unsafe {}" }),
        serde_json::json!({ "patch": "[src/lib.rs#bad tag]\nPUT 1.=1:\n+unsafe {}\n" }),
        serde_json::json!({ "patch": "[src/a.rs#1A2B]\nMV \"src/b\\\"c.rs\"\n" }),
        serde_json::json!({ "patch": "+++ \"b/src/lib.rs\" not-a-timestamp\n+unsafe {}\n" }),
    ] {
        let inv = make_invocation("edit", invalid_path_args.clone());
        for (label, engine) in [
            ("default limits", &strict_engine),
            ("fail_closed_on_truncation=false", &non_trunc_engine),
        ] {
            let proposal = engine.before_tool_authorize(&inv).await.unwrap();
            assert!(
                matches!(
                    proposal,
                    MiddlewareProposal::DenyEffect {
                        hard_denial: true,
                        ..
                    }
                ),
                "TTSR ({label}) must fail closed on invalid path payload {invalid_path_args}; got {proposal:?}"
            );
        }
    }

    // Well-formed non-matching path stays allowed.
    let benign_inv = make_invocation(
        "edit",
        serde_json::json!({
            "path": "README.md",
            "new_text": "unsafe {}"
        }),
    );
    assert_eq!(
        strict_engine
            .before_tool_authorize(&benign_inv)
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // An engine with no DenyEffect rules must not synthesize a hard denial on invalid paths.
    let mut warn_only = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default());
    warn_only
        .add_rule_spec(
            TtsrRuleSpec::new(
                "warn-unsafe-rs",
                50,
                vec![TtsrPatternKind::Regex {
                    pattern: r"unsafe".to_owned(),
                }],
                TtsrAction::ContributePrompt {
                    placement: PromptRegion::TurnLocalRecall,
                    content: "Prefer safe Rust.".to_owned(),
                    provenance: "ttsr:warn".to_owned(),
                },
            )
            .with_path_globs(vec!["*.rs".to_owned()])
            .with_interrupt_mode(InterruptMode::Warn),
        )
        .unwrap();
    let invalid_inv = make_invocation(
        "edit",
        serde_json::json!({ "patch": "+++ \"b/src/a\\b.rs\"\n+unsafe {}" }),
    );
    assert_eq!(
        warn_only.before_tool_authorize(&invalid_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
}

// ============================================================================
// Prewalk armed relative-path root_handle pinning & on-disk symlink confinement
// ============================================================================

#[tokio::test]
async fn prewalk_armed_write_requires_explicit_sandbox_root_handle_for_relative_paths() {
    let session = SessionId::new(71);
    let branch = BranchId::new(81);
    let planner = PrewalkTargetModel::new("opus", Some("anthropic".to_owned()), None).unwrap();
    let editor = PrewalkTargetModel::new("sonnet", Some("anthropic".to_owned()), None).unwrap();

    let prewalk = PrewalkController::new(
        fixture_module_identity(),
        PrewalkConfig {
            allowed_plan_write_path: Some("PLAN.md".to_owned()),
            allowed_plan_root_handle: None,
            ..PrewalkConfig::default()
        },
    );
    prewalk
        .arm(
            session,
            branch,
            Some(planner.clone()),
            editor.clone(),
            1_000,
        )
        .unwrap();

    // Omitting `root_handle` (or passing null / "workspace") must fail closed because OMS
    // file/edit tools default omitted `root_handle` to the read-only `"workspace"` handle.
    for denied_args in [
        serde_json::json!({ "path": "PLAN.md", "content": "# Plan" }),
        serde_json::json!({ "path": "PLAN.md", "root_handle": null, "content": "# Plan" }),
        serde_json::json!({ "path": "PLAN.md", "root_handle": "workspace", "content": "# Plan" }),
        serde_json::json!({ "patch": "[PLAN.md#NEW]\nPUT <1:\n+# Plan\n" }),
    ] {
        let inv = make_invocation_scoped("write_file", denied_args.clone(), session, branch);
        let proposal = prewalk.before_tool_authorize(&inv).await.unwrap();
        assert!(
            matches!(
                proposal,
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "relative prewalk plan path without pinned sandbox root_handle must fail closed: {denied_args}; got {proposal:?}"
        );
    }

    // Explicitly pinning `root_handle` to `"plan-sandbox"` succeeds for exact relative path.
    let allowed_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({
            "path": "PLAN.md",
            "root_handle": "plan-sandbox",
            "content": "# Plan"
        }),
        session,
        branch,
    );
    assert_eq!(
        prewalk.before_tool_authorize(&allowed_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // Custom sandbox root_handle works identically for nested relative paths.
    let custom_handle = ResourceHandleId::new("custom-plan-sandbox").unwrap();
    let custom_prewalk = PrewalkController::new(
        fixture_module_identity(),
        PrewalkConfig {
            allowed_plan_write_path: Some("plans/feature-plan.md".to_owned()),
            allowed_plan_root_handle: Some(custom_handle),
            ..PrewalkConfig::default()
        },
    );
    custom_prewalk
        .arm(session, branch, Some(planner), editor, 1_000)
        .unwrap();

    for denied_custom in [
        serde_json::json!({ "path": "plans/feature-plan.md", "content": "# Plan" }),
        serde_json::json!({ "path": "plans/feature-plan.md", "root_handle": "plan-sandbox", "content": "# Plan" }),
    ] {
        let inv = make_invocation_scoped("write_file", denied_custom.clone(), session, branch);
        assert!(
            matches!(
                custom_prewalk.before_tool_authorize(&inv).await.unwrap(),
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "custom relative prewalk path must reject unpinned handle: {denied_custom}"
        );
    }

    let ok_custom = make_invocation_scoped(
        "write_file",
        serde_json::json!({
            "path": "plans/feature-plan.md",
            "root_handle": "custom-plan-sandbox",
            "content": "# Plan"
        }),
        session,
        branch,
    );
    assert_eq!(
        custom_prewalk
            .before_tool_authorize(&ok_custom)
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
}

#[cfg(unix)]
#[tokio::test]
async fn prewalk_armed_absolute_plan_path_rejects_leaf_parent_and_ancestor_symlinks() {
    use std::{
        os::unix::fs::symlink,
        path::{Path, PathBuf},
        sync::atomic::AtomicU64,
    };

    static PREWALK_TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

    struct PrewalkTempDir {
        path: PathBuf,
    }

    impl PrewalkTempDir {
        fn new(label: &str) -> Self {
            let seq = PREWALK_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "oms-mw-prewalk-{label}-{}-{seq}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let canonical = oms_platform_user::canonicalize(&dir).unwrap();
            Self { path: canonical }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for PrewalkTempDir {
        fn drop(&mut self) {
            if let Err(err) = std::fs::remove_dir_all(&self.path) {
                assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
            }
        }
    }

    let temp = PrewalkTempDir::new("symlink-confinement");
    let plans_dir = temp.path().join("plans");
    let outside_dir = temp.path().join("outside");
    std::fs::create_dir_all(&plans_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    let outside_secret = outside_dir.join("secret.rs");
    std::fs::write(&outside_secret, "pub const SECRET: &str = \"x\";\n").unwrap();

    let session = SessionId::new(91);
    let branch = BranchId::new(92);
    let planner = PrewalkTargetModel::new("opus", Some("anthropic".to_owned()), None).unwrap();
    let editor = PrewalkTargetModel::new("sonnet", Some("anthropic".to_owned()), None).unwrap();

    let arm_for_abs = |abs_target: &Path| {
        let controller = PrewalkController::new(
            fixture_module_identity(),
            PrewalkConfig {
                allowed_plan_write_path: Some(abs_target.to_str().unwrap().to_owned()),
                ..PrewalkConfig::default()
            },
        );
        controller
            .arm(
                session,
                branch,
                Some(planner.clone()),
                editor.clone(),
                1_000,
            )
            .unwrap();
        controller
    };

    // 1. Clean non-existent file inside real symlink-free directory -> allowed.
    let clean_plan = plans_dir.join("plan.md");
    let clean_prewalk = arm_for_abs(&clean_plan);
    let clean_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({
            "path": clean_plan.to_str().unwrap(),
            "content": "# Plan\n- [ ] Step 1\n"
        }),
        session,
        branch,
    );
    assert_eq!(
        clean_prewalk
            .before_tool_authorize(&clean_inv)
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // 2. Existing regular file inside real symlink-free directory -> allowed.
    std::fs::write(&clean_plan, "# Plan\n").unwrap();
    assert_eq!(
        clean_prewalk
            .before_tool_authorize(&clean_inv)
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // 3. Live leaf symlink pointing outside -> denied fail-closed.
    let live_leaf_link = plans_dir.join("live-link.md");
    symlink(&outside_secret, &live_leaf_link).unwrap();
    let live_leaf_prewalk = arm_for_abs(&live_leaf_link);
    let live_leaf_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({
            "path": live_leaf_link.to_str().unwrap(),
            "content": "tampered"
        }),
        session,
        branch,
    );
    assert!(matches!(
        live_leaf_prewalk
            .before_tool_authorize(&live_leaf_inv)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // 4. Dangling leaf symlink pointing to non-existent outside file -> denied fail-closed.
    let dangling_leaf_link = plans_dir.join("dangling-link.md");
    symlink(outside_dir.join("future-secret.rs"), &dangling_leaf_link).unwrap();
    let dangling_prewalk = arm_for_abs(&dangling_leaf_link);
    let dangling_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({
            "path": dangling_leaf_link.to_str().unwrap(),
            "content": "tampered"
        }),
        session,
        branch,
    );
    assert!(matches!(
        dangling_prewalk
            .before_tool_authorize(&dangling_inv)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // 5. Directory at leaf path -> denied fail-closed.
    let dir_leaf = plans_dir.join("dir-as-plan.md");
    std::fs::create_dir_all(&dir_leaf).unwrap();
    let dir_leaf_prewalk = arm_for_abs(&dir_leaf);
    let dir_leaf_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({
            "path": dir_leaf.to_str().unwrap(),
            "content": "tampered"
        }),
        session,
        branch,
    );
    assert!(matches!(
        dir_leaf_prewalk
            .before_tool_authorize(&dir_leaf_inv)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // 6. Symlink parent directory -> denied fail-closed.
    let parent_link = temp.path().join("parent-link");
    symlink(&outside_dir, &parent_link).unwrap();
    let via_parent_link = parent_link.join("plan.md");
    let parent_link_prewalk = arm_for_abs(&via_parent_link);
    let parent_link_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({
            "path": via_parent_link.to_str().unwrap(),
            "content": "tampered"
        }),
        session,
        branch,
    );
    assert!(matches!(
        parent_link_prewalk
            .before_tool_authorize(&parent_link_inv)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // 7. Symlink ancestor above a not-yet-created subdirectory -> denied fail-closed.
    let via_ancestor_link = parent_link.join("not-yet-created").join("plan.md");
    let ancestor_link_prewalk = arm_for_abs(&via_ancestor_link);
    let ancestor_link_inv = make_invocation_scoped(
        "write_file",
        serde_json::json!({
            "path": via_ancestor_link.to_str().unwrap(),
            "content": "tampered"
        }),
        session,
        branch,
    );
    assert!(matches!(
        ancestor_link_prewalk
            .before_tool_authorize(&ancestor_link_inv)
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));
}
