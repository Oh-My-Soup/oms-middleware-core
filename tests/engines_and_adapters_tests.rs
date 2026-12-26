//! Behavior-named integration tests for Shake modes & delta accounting, TTSR mid-stream
//! and tool-call interception, Goal Mode controller & tool & guided checkpoints, Prewalk
//! controller & complexity classifier, Loop Mode controller, and decoupled LSP writethrough
//! & Board turf write-guard adapters.

#![forbid(unsafe_code)]

use std::{
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalDecision, ArtifactDigest, BlobRef, BranchId, CanonicalMessage, CapabilityEpoch,
    CapabilitySpec, ContentBlock, ExecutionContextScope, ExecutionOwner, LeaseEpoch, LogicalCallId,
    MessageRole, MiddlewareProposal, ModuleId, ModuleIdentity, ModuleTransport, PolicyEpoch,
    PromptRegion, PublisherId, ResourceHandleId, SessionId, SpanRange, StoreTrustRootId,
    TargetTriple, ThinkingEffort, ToolCallSpec, ToolInvocation, ToolOutcome, ToolOutput,
    ToolResultBlock, TurnId,
};
use oms_middleware_core::{
    AgentMode, AutoPrewalkPolicy, BoardWriteGuardConfig, BoardWriteGuardMiddleware,
    DEFAULT_BOARD_FALLBACK_SCOPE, DEFAULT_BOARD_SCOPE_PREFIX, GoalBudgetBreach, GoalBudgetConfig,
    GoalContinuationDecision, GoalController, GoalStatus, GoalTool, GoalUsageDelta,
    GuidedGoalCheckpoint, GuidedGoalDraft, GuidedGoalPhase, GuidedGoalSession,
    HeuristicPrewalkClassifier, IMAGE_REMOVED_NOTICE, InterruptMode, LoopCommandOutcome,
    LoopConditionEvaluator, LoopConditionKind, LoopConditionSpec, LoopConfig, LoopController,
    LoopLimit, LoopStepDecision, LoopStopReason, LspWritethroughConfig, LspWritethroughMiddleware,
    MICROS_PER_USD, MODULE_ID, MiddlewareError, PlanApprovalEpochs, PostEditDiagnostic,
    PostEditDiagnosticSeverity, PostEditDiagnosticsHook, PostEditDiagnosticsReport,
    PostEditFileTarget, PrewalkApprovalPolicy, PrewalkAutoOutcome, PrewalkClassificationDecision,
    PrewalkClassificationInput, PrewalkComplexityClassifier, PrewalkConfig, PrewalkController,
    PrewalkPhase, PrewalkRoute, PrewalkSubmitOutcome, PrewalkTargetModel, RepeatMode,
    SUPERSEDED_READ_NOTICE, ShakeCompaction, ShakeEdit, ShakeMode, ShakeModeRequest,
    THINKING_REMOVED_NOTICE, TtsrAction, TtsrGlobMatcher, TtsrJudgeRequest, TtsrJudgeVerdict,
    TtsrLimits, TtsrPatternKind, TtsrRuleEngine, TtsrRuleJudge, TtsrRuleSpec, TtsrStreamContext,
    TtsrStreamSource, TurfBlockKind, TurfWriteDecision, TurfWriteGuardHook, TurfWriteRequest,
    USELESS_RESULT_NOTICE, fits_hysteresis_budget, format_usd_micros, parse_duration_ms,
    parse_loop_command, parse_usd_micros,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, FixedClock, Middleware, ProgressReporter,
    SdkError, Tool, ToolExecutionContext,
};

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

fn tool_result_message(
    entry_id: u64,
    call_id: u64,
    tool_name: &str,
    output_text: &str,
    details_json: serde_json::Value,
    is_error: bool,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: (entry_id > 1).then_some(entry_id - 1),
        turn_id: TurnId::new(entry_id),
        role: MessageRole::Tool,
        content: vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: LogicalCallId::new(call_id),
            provider_call_id: None,
            provider_item_id: None,
            tool_name: tool_name.to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput {
                    content_blocks: vec![ContentBlock::Text {
                        text: output_text.to_owned(),
                    }],
                    details_json,
                    is_error,
                    artifacts: Vec::new(),
                },
            },
        })],
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn make_invocation(tool_id: &str, arguments_json: serde_json::Value) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::new(1),
        tool_id: tool_id.to_owned(),
        arguments_json,
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: None,
        granted_capabilities: Vec::new(),
    }
}

fn make_tool_ctx(call_id: u64) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new("unit-test")),
        progress: ProgressReporter::noop(LogicalCallId::new(call_id)),
        cancel: CancelSignal::never(),
        earlier_settled: EarlierSettled::default(),
    }
}

// ============================================================================
// 1. Shake Modes, Stale-Read Superseding, Useless Pruning & ShakeDelta
// ============================================================================

#[test]
fn shake_mode_parses_slash_arguments_and_rejects_unknown_modes() {
    assert_eq!(ShakeMode::parse_slash_arg("").unwrap(), ShakeMode::Elide);
    assert_eq!(
        ShakeMode::parse_slash_arg("  elide  ").unwrap(),
        ShakeMode::Elide
    );
    assert_eq!(
        ShakeMode::parse_slash_arg("IMAGES").unwrap(),
        ShakeMode::Images
    );
    assert_eq!(
        ShakeMode::from_str("thinking").unwrap(),
        ShakeMode::Thinking
    );
    assert!(matches!(
        ShakeMode::parse_slash_arg("aggressive"),
        Err(MiddlewareError::InvalidConstraint(_))
    ));
}

#[test]
fn shake_elide_supersedes_stale_reads_after_newer_read_or_edit_while_preserving_atomic_pairs() {
    let huge_old = "old line of source code\n".repeat(40);
    let huge_mid = "fresh line of source code\n".repeat(40);
    let messages = vec![
        // Read a.rs (entry 2) -> later superseded by successful edit_file to a.rs (entry 4)!
        tool_call_message(1, 1, "read_file", serde_json::json!({ "path": "src/a.rs" })),
        tool_result_message(
            2,
            1,
            "read_file",
            &huge_old,
            serde_json::json!({ "path": "src/a.rs" }),
            false,
        ),
        tool_call_message(
            3,
            2,
            "edit_file",
            serde_json::json!({ "path": "src/a.rs", "old": "a", "new": "b" }),
        ),
        tool_result_message(
            4,
            2,
            "edit_file",
            "edited src/a.rs",
            serde_json::json!({ "path": "src/a.rs" }),
            false,
        ),
        // Read b.rs:1-20 (entry 6) -> superseded by newer complete read of b.rs (entry 8)!
        tool_call_message(
            5,
            3,
            "read_file",
            serde_json::json!({ "path": "src/b.rs:1-20" }),
        ),
        tool_result_message(
            6,
            3,
            "read_file",
            &huge_old,
            serde_json::json!({ "path": "src/b.rs:1-20" }),
            false,
        ),
        tool_call_message(7, 4, "read_file", serde_json::json!({ "path": "src/b.rs" })),
        tool_result_message(
            8,
            4,
            "read_file",
            &huge_mid,
            serde_json::json!({ "path": "src/b.rs" }),
            false,
        ),
        // Read c.rs (entry 10) followed by a FAILED edit_file (entry 12) -> MUST NOT be superseded!
        tool_call_message(9, 5, "read_file", serde_json::json!({ "path": "src/c.rs" })),
        tool_result_message(
            10,
            5,
            "read_file",
            &huge_mid,
            serde_json::json!({ "path": "src/c.rs" }),
            false,
        ),
        tool_call_message(
            11,
            6,
            "edit_file",
            serde_json::json!({ "path": "src/c.rs" }),
        ),
        tool_result_message(
            12,
            6,
            "edit_file",
            "conflict: line mismatch",
            serde_json::json!({ "path": "src/c.rs" }),
            true,
        ),
        text_message(13, MessageRole::User, "continue working"),
        text_message(14, MessageRole::Assistant, "all checks looking good"),
    ];
    let snapshot_before = messages.clone();

    let shaker = ShakeCompaction::default();
    let mut req = ShakeModeRequest::new(ShakeMode::Elide, 3, 1_700_000_050_000);
    req.constraints.protected_spans.push(SpanRange {
        start_entry: 10,
        end_entry: 10,
    });
    let outcome = shaker.shake_mode(&messages, &req).unwrap();

    // Input transcript MUST never be mutated in place.
    assert_eq!(messages, snapshot_before);
    assert_eq!(outcome.mode, ShakeMode::Elide);
    assert_eq!(outcome.delta.superseded_reads_elided, 2);
    assert!(outcome.delta.tokens_saved > 0);
    assert!(outcome.delta.bytes_saved > 0);
    assert!(outcome.delta.items_elided >= 2);
    assert!(!outcome.delta.is_noop());

    // Entries 2 and 6 were replaced with lossless notices while preserving LogicalCallId pairing!
    let projected_2 = outcome
        .projected_messages
        .iter()
        .find(|msg| msg.entry_id == 2)
        .unwrap();
    match &projected_2.content[0] {
        ContentBlock::ToolResult(res) => {
            assert_eq!(res.logical_call_id, LogicalCallId::new(1));
            let ToolOutcome::Completed { output } = &res.outcome else {
                panic!("expected Completed tool output");
            };
            let ContentBlock::Text { text } = &output.content_blocks[0] else {
                panic!("expected text placeholder");
            };
            assert!(text.contains(SUPERSEDED_READ_NOTICE));
            assert!(text.contains("src/a.rs"));
        }
        other => panic!("expected ToolResult, got {other:?}"),
    }

    // Entry 10 (failed subsequent edit + protected span) stayed completely verbatim!
    let projected_10 = outcome
        .projected_messages
        .iter()
        .find(|msg| msg.entry_id == 10)
        .unwrap();
    assert_eq!(projected_10, &messages[9]);

    // Active working tail (entries 13 and 14) stayed completely verbatim!
    assert_eq!(outcome.projected_messages[12], messages[12]);
    assert_eq!(outcome.projected_messages[13], messages[13]);

    // Delta contains typed SupersededRead edits with accurate accounting.
    assert!(outcome.delta.edits.iter().any(|edit| matches!(
        edit,
        ShakeEdit::SupersededRead {
            entry_id: 2,
            superseded_by_entry_id: 4,
            ..
        }
    )));
    assert!(outcome.delta.edits.iter().any(|edit| matches!(
        edit,
        ShakeEdit::SupersededRead {
            entry_id: 6,
            superseded_by_entry_id: 8,
            ..
        }
    )));
}

#[test]
fn shake_elide_prunes_useless_and_zero_match_results_while_keeping_errors_and_active_tail() {
    let verbose_empty = "Searched 412 files across workspace; 0 matches found.\n".repeat(12);
    let messages = vec![
        tool_call_message(1, 1, "grep", serde_json::json!({ "pattern": "needle" })),
        tool_result_message(
            2,
            1,
            "grep",
            &verbose_empty,
            serde_json::json!({ "match_count": 0 }),
            false,
        ),
        tool_call_message(3, 2, "wait", serde_json::json!({ "ms": 500 })),
        tool_result_message(
            4,
            2,
            "wait",
            &"still waiting...\n".repeat(15),
            serde_json::json!({ "useless": true }),
            false,
        ),
        // Error result marked useless MUST NEVER be pruned!
        tool_call_message(5, 3, "shell", serde_json::json!({ "command": "false" })),
        tool_result_message(
            6,
            3,
            "shell",
            &"compiler error detail\n".repeat(12),
            serde_json::json!({ "useless": true }),
            true,
        ),
        text_message(7, MessageRole::User, "active working request"),
        text_message(8, MessageRole::Assistant, "active working reply"),
    ];

    let shaker = ShakeCompaction::default();
    let req = ShakeModeRequest::new(ShakeMode::Elide, 1, 1_700_000_060_000);
    let outcome = shaker.shake_mode(&messages, &req).unwrap();

    assert_eq!(outcome.delta.useless_results_pruned, 2);
    assert!(outcome.delta.tokens_saved > 0);
    assert!(outcome.delta.bytes_saved > 0);

    for pruned_id in [2u64, 4u64] {
        let msg = outcome
            .projected_messages
            .iter()
            .find(|cand| cand.entry_id == pruned_id)
            .unwrap();
        let ContentBlock::ToolResult(res) = &msg.content[0] else {
            panic!("expected ToolResult");
        };
        let ToolOutcome::Completed { output } = &res.outcome else {
            panic!("expected Completed");
        };
        assert_eq!(
            output.content_blocks,
            vec![ContentBlock::Text {
                text: USELESS_RESULT_NOTICE.to_owned()
            }]
        );
    }

    // Error result at entry 6 kept its error text (never classified as useless!).
    let err_msg = outcome
        .projected_messages
        .iter()
        .find(|cand| cand.entry_id == 6)
        .unwrap();
    let ContentBlock::ToolResult(res6) = &err_msg.content[0] else {
        panic!("expected ToolResult");
    };
    let ToolOutcome::Completed { output: out6 } = &res6.outcome else {
        panic!("expected Completed");
    };
    assert!(out6.is_error);
}

#[test]
fn shake_images_and_thinking_modes_preserve_signed_reasoning_and_report_delta() {
    let img_blob = BlobRef::new("blob:image:screenshot-01").unwrap();
    let img_only_msg = CanonicalMessage {
        entry_id: 1,
        parent_entry_id: None,
        turn_id: TurnId::new(1),
        role: MessageRole::User,
        content: vec![ContentBlock::ImageRef {
            blob_ref: img_blob.clone(),
            media_type: "image/png".to_owned(),
        }],
        created_at_unix_ms: 1_700_000_000_001,
        injection_receipts: Vec::new(),
    };
    let mixed_reasoning_msg = CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(2),
        role: MessageRole::Assistant,
        content: vec![
            ContentBlock::Reasoning {
                text: "unsigned scratchpad thought ".repeat(30),
                signature: None,
            },
            ContentBlock::Reasoning {
                text: "signed provider thought".to_owned(),
                signature: Some("sig_provider_verified_abc".to_owned()),
            },
            ContentBlock::Text {
                text: "Final concise answer.".to_owned(),
            },
        ],
        created_at_unix_ms: 1_700_000_000_002,
        injection_receipts: Vec::new(),
    };
    let tool_with_img = CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(3),
        role: MessageRole::Tool,
        content: vec![ContentBlock::ToolResult(ToolResultBlock {
            logical_call_id: LogicalCallId::new(9),
            provider_call_id: None,
            provider_item_id: None,
            tool_name: "screenshot".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput {
                    content_blocks: vec![ContentBlock::ImageRef {
                        blob_ref: img_blob,
                        media_type: "image/png".to_owned(),
                    }],
                    details_json: serde_json::Value::Null,
                    is_error: false,
                    artifacts: Vec::new(),
                },
            },
        })],
        created_at_unix_ms: 1_700_000_000_003,
        injection_receipts: Vec::new(),
    };
    let unsigned_only_assistant = CanonicalMessage {
        entry_id: 4,
        parent_entry_id: Some(3),
        turn_id: TurnId::new(4),
        role: MessageRole::Assistant,
        content: vec![ContentBlock::Reasoning {
            text: "aborted internal monologue ".repeat(25),
            signature: None,
        }],
        created_at_unix_ms: 1_700_000_000_004,
        injection_receipts: Vec::new(),
    };
    let messages = vec![
        img_only_msg,
        mixed_reasoning_msg,
        tool_with_img,
        unsigned_only_assistant,
    ];

    let shaker = ShakeCompaction::default();

    // 1. `/shake images` strips ImageRef from both user message and ToolResult.
    let img_req = ShakeModeRequest::new(ShakeMode::Images, 5, 1_700_000_070_000);
    let img_out = shaker.shake_mode(&messages, &img_req).unwrap();
    assert_eq!(img_out.delta.images_removed, 2);
    assert!(img_out.delta.bytes_saved > 0);
    assert!(matches!(
        &img_out.projected_messages[0].content[0],
        ContentBlock::Redacted { reason, .. } if reason == IMAGE_REMOVED_NOTICE
    ));

    // 2. `/shake thinking` removes unsigned reasoning while preserving signed reasoning verbatim!
    let think_req = ShakeModeRequest::new(ShakeMode::Thinking, 5, 1_700_000_080_000);
    let think_out = shaker.shake_mode(&messages, &think_req).unwrap();
    assert_eq!(think_out.delta.thinking_blocks_removed, 2);
    assert_eq!(think_out.delta.thinking_blocks_kept, 1);
    assert!(think_out.delta.tokens_saved > 0);
    assert!(think_out.delta.bytes_saved > 0);
    assert!(think_out.projected_messages[1].content.iter().any(|cb| {
        matches!(
            cb,
            ContentBlock::Reasoning {
                signature: Some(sig),
                ..
            } if sig == "sig_provider_verified_abc"
        )
    }));
    assert!(matches!(
        &think_out.projected_messages[3].content[0],
        ContentBlock::Redacted { reason, .. } if reason == THINKING_REMOVED_NOTICE
    ));

    // 3. Budgeted `/shake elide` meets 80% hysteresis and emits combined overlay + ShakeDelta!
    let long_messages = vec![
        text_message(1, MessageRole::User, &"historical context ".repeat(120)),
        text_message(2, MessageRole::Assistant, &"old details ".repeat(120)),
        text_message(3, MessageRole::User, "newest question"),
        text_message(4, MessageRole::Assistant, "newest answer"),
    ];
    let mut budgeted_req = ShakeModeRequest::new(ShakeMode::Elide, 9, 1_700_000_090_000);
    budgeted_req.context_limit = Some(400);
    let budgeted_out = shaker.shake_mode(&long_messages, &budgeted_req).unwrap();
    assert!(budgeted_out.overlay.is_some());
    assert!(fits_hysteresis_budget(budgeted_out.delta.tokens_after, 400));
    assert!(budgeted_out.delta.tokens_saved > 0);
    assert!(
        budgeted_out
            .delta
            .format_summary()
            .contains("shake (elide)")
    );
}

// ============================================================================
// 2. TTSR Mid-Stream & Tool Interception, RepeatMode, InterruptMode, Globs, AST & Judge
// ============================================================================

struct MockRuleJudge {
    calls: Arc<AtomicUsize>,
    violated: bool,
    confidence_bps: u16,
}

#[async_trait]
impl TtsrRuleJudge for MockRuleJudge {
    async fn judge_rule(
        &self,
        request: &TtsrJudgeRequest,
    ) -> Result<TtsrJudgeVerdict, MiddlewareError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(TtsrJudgeVerdict {
            violated: self.violated,
            confidence_bps: self.confidence_bps,
            rationale: Some(format!("judged `{}`", request.rule_id)),
        })
    }
}

#[test]
fn ttsr_stream_delta_buffers_isolate_sources_and_trigger_abort_and_rewind() {
    let mut engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default());
    engine
        .add_rule_spec(
            TtsrRuleSpec::new(
                "no-todo-placeholder",
                50,
                vec![TtsrPatternKind::Regex {
                    pattern: r"TODO:\s*implement\s+later".to_owned(),
                }],
                TtsrAction::ContributePrompt {
                    placement: PromptRegion::TurnLocalRecall,
                    content: "Do not leave TODO placeholders; implement completely.".to_owned(),
                    provenance: "ttsr:no-todo-placeholder".to_owned(),
                },
            )
            .with_sources(vec![TtsrStreamSource::AssistantText])
            .with_repeat_mode(RepeatMode::EveryTurn)
            .with_interrupt_mode(InterruptMode::AbortAndRewind),
        )
        .unwrap();

    let scope = ExecutionContextScope::Session {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
    };
    let text_ctx = TtsrStreamContext::assistant_text(scope.clone(), false);
    let thinking_ctx = TtsrStreamContext::thinking(scope, false);

    // Thinking stream does not trigger AssistantText-scoped rule and never bleeds into text buffer.
    let think_decision = engine.ingest_stream_delta("TODO: implement later", &thinking_ctx);
    assert_eq!(think_decision.matched_rule_ids, Vec::<String>::new());
    assert!(!think_decision.should_abort_and_rewind);

    // Split across two assistant text deltas: first delta alone does not match, second triggers AbortAndRewind!
    let first = engine.ingest_stream_delta("Here is the stub: TODO: imple", &text_ctx);
    assert_eq!(first.matched_rule_ids, Vec::<String>::new());

    let second = engine.ingest_stream_delta("ment later in follow-up.", &text_ctx);
    assert_eq!(second.matched_rule_ids, vec!["no-todo-placeholder"]);
    assert_eq!(second.interrupt_mode, Some(InterruptMode::AbortAndRewind));
    assert!(second.should_abort_and_rewind);
    assert!(second.matched_excerpts.contains_key("no-todo-placeholder"));
    assert_eq!(engine.queued_contribution_count(), 1);
}

fn regex_rule(id: &str, pattern: &str, action: TtsrAction) -> TtsrRuleSpec {
    let pattern = TtsrPatternKind::Regex {
        pattern: pattern.to_owned(),
    };
    TtsrRuleSpec::new(id, 10, vec![pattern], action)
}

#[tokio::test]
async fn ttsr_rewrites_every_matching_call_and_repeats_reminders_in_a_new_turn() {
    let safe = serde_json::json!({ "command": "echo refused" });
    let mut engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default());
    engine
        .add_rule_spec(
            regex_rule(
                "no-wipe",
                "rm -rf",
                TtsrAction::RewriteToolArguments {
                    new_arguments_json: safe.clone(),
                    reason: "never wipe".to_owned(),
                },
            )
            .with_repeat_mode(RepeatMode::Once),
        )
        .unwrap();
    engine
        .add_rule_spec(regex_rule(
            "remind",
            "cargo publish",
            TtsrAction::ContributePrompt {
                placement: PromptRegion::TurnLocalRecall,
                content: "Ask before a release.".to_owned(),
                provenance: "ttsr:remind".to_owned(),
            },
        ))
        .unwrap();

    let wipe = make_invocation("shell", serde_json::json!({ "command": "rm -rf /" }));
    for _ in 0..3 {
        assert!(matches!(
            engine.before_tool_authorize(&wipe).await.unwrap(),
            MiddlewareProposal::RewriteToolArguments { new_arguments_json, .. }
                if new_arguments_json == safe
        ));
    }

    let mut publish = make_invocation("shell", serde_json::json!({ "command": "cargo publish" }));
    for (turn, reminders) in [(1, 1), (1, 1), (2, 2)] {
        publish.turn_id = TurnId::new(turn);
        engine.before_tool_authorize(&publish).await.unwrap();
        assert_eq!(engine.queued_contribution_count(), reminders);
    }
}

#[test]
fn ttsr_refuses_a_judge_rule_that_nobody_could_judge() {
    let mut engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default());
    let judge = TtsrPatternKind::Judge {
        question: "Does this leak a secret?".to_owned(),
        prefilter_regex: None,
        threshold_bps: 7_000,
    };
    let rule = TtsrRuleSpec::new(
        "no-leak",
        10,
        vec![judge],
        TtsrAction::DenyEffect {
            reason: "leak".to_owned(),
            hard_denial: true,
        },
    );
    assert!(matches!(
        engine.add_rule_spec(rule),
        Err(MiddlewareError::InvalidRule { .. })
    ));
    assert!(!engine.has_deny_rules());
}

#[test]
fn ttsr_repeat_modes_enforce_once_every_turn_and_cooldown_across_turns() {
    let mut engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default());
    for (id, mode) in [
        ("rule-once", RepeatMode::Once),
        ("rule-every-turn", RepeatMode::EveryTurn),
        ("rule-cooldown", RepeatMode::Cooldown { turns: 3 }),
    ] {
        engine
            .add_rule_spec(
                TtsrRuleSpec::new(
                    id,
                    10,
                    vec![TtsrPatternKind::Regex {
                        pattern: "sentinel".to_owned(),
                    }],
                    TtsrAction::ContributePrompt {
                        placement: PromptRegion::TurnLocalRecall,
                        content: format!("reminder {id}"),
                        provenance: format!("ttsr:{id}"),
                    },
                )
                .with_repeat_mode(mode)
                .with_interrupt_mode(InterruptMode::InjectNextTurn),
            )
            .unwrap();
    }

    let ctx = TtsrStreamContext::assistant_text(ExecutionContextScope::UserGlobal, true);

    // Turn 0 first evaluation: all 3 fire.
    let turn0_first = engine.evaluate_stream_snapshot("sentinel", &ctx);
    assert_eq!(
        turn0_first.matched_rule_ids,
        vec!["rule-cooldown", "rule-every-turn", "rule-once"]
    );
    // Turn 0 second evaluation: none re-fire on the same turn!
    let turn0_second = engine.evaluate_stream_snapshot("sentinel", &ctx);
    assert_eq!(turn0_second.matched_rule_ids, Vec::<String>::new());

    // Turn 1: only `EveryTurn` fires; `Once` and `Cooldown(3)` stay suppressed.
    assert_eq!(engine.advance_turn(), 1);
    let turn1 = engine.evaluate_stream_snapshot("sentinel", &ctx);
    assert_eq!(turn1.matched_rule_ids, vec!["rule-every-turn"]);

    // Turn 2: still only `EveryTurn` (`Cooldown(3)` needs turn 3!).
    assert_eq!(engine.advance_turn(), 2);
    let turn2 = engine.evaluate_stream_snapshot("sentinel", &ctx);
    assert_eq!(turn2.matched_rule_ids, vec!["rule-every-turn"]);

    // Turn 3: `EveryTurn` AND `Cooldown(3)` fire; `Once` stays permanently suppressed!
    assert_eq!(engine.advance_turn(), 3);
    let turn3 = engine.evaluate_stream_snapshot("sentinel", &ctx);
    assert_eq!(
        turn3.matched_rule_ids,
        vec!["rule-cooldown", "rule-every-turn"]
    );
}

#[tokio::test]
async fn ttsr_interrupt_modes_globs_ast_patterns_judge_and_diagnostics_work_end_to_end() {
    // 1. Glob matcher verification (recursive **, braces, Windows separators, basename).
    let glob = TtsrGlobMatcher::parse("src/**/*.{rs,ts}").unwrap();
    assert!(glob.matches_path("src/lib.rs"));
    assert!(glob.matches_path("src\\nested\\deep\\app.ts"));
    assert!(!glob.matches_path("src/nested/app.py"));
    let basename_glob = TtsrGlobMatcher::parse("Cargo.toml").unwrap();
    assert!(basename_glob.matches_path("crates/core/Cargo.toml"));

    let judge_calls = Arc::new(AtomicUsize::new(0));
    let mut engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default())
        .with_judge(Arc::new(MockRuleJudge {
            calls: Arc::clone(&judge_calls),
            violated: true,
            confidence_bps: 8_500,
        }));

    // Rule A: AST pattern scoped to Rust files + AbortAndRewind on tool calls.
    engine
        .add_rule_spec(
            TtsrRuleSpec::new(
                "no-box-leak-rs",
                80,
                vec![TtsrPatternKind::AstPattern {
                    pattern: "Box::leak($EXPR)".to_owned(),
                    languages: vec!["rs".to_owned()],
                }],
                TtsrAction::ContributePrompt {
                    placement: PromptRegion::TurnLocalRecall,
                    content: "Avoid Box::leak in Rust modules.".to_owned(),
                    provenance: "ttsr:no-box-leak-rs".to_owned(),
                },
            )
            .with_description("Disallow Box::leak in Rust edits")
            .with_sources(vec![TtsrStreamSource::ToolCallArguments])
            .with_tool_filter(vec!["edit_file".to_owned()])
            .with_path_globs(vec!["src/**/*.rs".to_owned()])
            .with_repeat_mode(RepeatMode::EveryTurn)
            .with_interrupt_mode(InterruptMode::AbortAndRewind)
            .with_rule_source(".oms/rules/no-box-leak.md"),
        )
        .unwrap();

    // Rule B: Warn-only structural rule on JS/TS files.
    engine
        .add_rule_spec(
            TtsrRuleSpec::new(
                "warn-console-log",
                40,
                vec![TtsrPatternKind::Structural {
                    pattern: "console.log($$$ARGS)".to_owned(),
                    languages: vec!["ts".to_owned()],
                }],
                TtsrAction::ContributePrompt {
                    placement: PromptRegion::TurnLocalRecall,
                    content: "Prefer structured logger over console.log.".to_owned(),
                    provenance: "ttsr:warn-console-log".to_owned(),
                },
            )
            .with_description("Warn on console.log in TypeScript")
            .with_path_globs(vec!["src/**/*.ts".to_owned()])
            .with_repeat_mode(RepeatMode::EveryTurn)
            .with_interrupt_mode(InterruptMode::Warn),
        )
        .unwrap();

    // Rule C: Pluggable judge rule with prefilter regex.
    engine
        .add_rule_spec(
            TtsrRuleSpec::new(
                "judge-secret-leak",
                60,
                vec![TtsrPatternKind::Judge {
                    question: "Does this output leak raw credentials?".to_owned(),
                    prefilter_regex: Some("token|secret".to_owned()),
                    threshold_bps: 7_000,
                }],
                TtsrAction::ContributePrompt {
                    placement: PromptRegion::TurnLocalRecall,
                    content: "Never emit raw secrets in assistant replies.".to_owned(),
                    provenance: "ttsr:judge-secret-leak".to_owned(),
                },
            )
            .with_repeat_mode(RepeatMode::Once)
            .with_interrupt_mode(InterruptMode::Warn),
        )
        .unwrap();

    // Dry-run `test_snippet` MUST NOT mutate repeat history or warnings!
    let dry_ctx = TtsrStreamContext::tool_call(
        "dry",
        "edit_file",
        vec!["src/engine.rs".to_owned()],
        ExecutionContextScope::UserGlobal,
        true,
    );
    let report = engine.test_snippet(
        "// Box::leak(comment)\nlet p = Box :: leak ( val );",
        &dry_ctx,
    );
    assert_eq!(report.matched_rule_ids, vec!["no-box-leak-rs"]);
    assert_eq!(engine.list_rule_diagnostics()[0].trigger_count, 0);

    // Real Rust tool call triggers `no-box-leak-rs` -> AbortAndRewind (soft DenyEffect + queued prompt)!
    let rs_inv = make_invocation(
        "edit_file",
        serde_json::json!({
            "path": "src/engine.rs",
            "new_text": "let leaked = Box::leak(Box::new(42));"
        }),
    );
    let rs_prop = engine.before_tool_authorize(&rs_inv).await.unwrap();
    assert!(matches!(
        rs_prop,
        MiddlewareProposal::DenyEffect {
            hard_denial: false,
            ref reason
        } if reason.contains("no-box-leak-rs")
    ));
    let queued = engine
        .contribute_prompt(
            SessionId::initial(),
            BranchId::initial(),
            &ExecutionContextScope::UserGlobal,
        )
        .await
        .unwrap();
    assert_eq!(queued.len(), 1);
    assert_eq!(queued[0].contribution_id, "ttsr-no-box-leak-rs");

    // Comment-only `Box::leak` in Rust AST pattern does NOT match!
    engine.advance_turn();
    let comment_only = make_invocation(
        "edit_file",
        serde_json::json!({
            "path": "src/engine.rs",
            "new_text": "// Do not call Box::leak(val) here\nlet ok = 1;"
        }),
    );
    assert_eq!(
        engine.before_tool_authorize(&comment_only).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // TypeScript `console.log(...)` emits Warn without blocking execution!
    let ts_inv = make_invocation(
        "edit_file",
        serde_json::json!({
            "path": "src/app.ts",
            "new_text": "console . log ( 'hello', 123 );"
        }),
    );
    assert_eq!(
        engine.before_tool_authorize(&ts_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    let warnings = engine.drain_warnings();
    assert_eq!(warnings.len(), 1);
    assert_eq!(warnings[0].rule_id, "warn-console-log");

    // Pluggable judge skips when prefilter fails, then fires when prefilter matches!
    let text_ctx = TtsrStreamContext::assistant_text(ExecutionContextScope::UserGlobal, true);
    let skipped = engine
        .evaluate_judged_output("plain response with nothing suspicious", &text_ctx)
        .await
        .unwrap();
    assert_eq!(skipped.matched_rule_ids, Vec::<String>::new());
    assert_eq!(judge_calls.load(Ordering::SeqCst), 0);

    let judged = engine
        .evaluate_judged_output("Here is your token=abc123", &text_ctx)
        .await
        .unwrap();
    assert_eq!(judged.matched_rule_ids, vec!["judge-secret-leak"]);
    assert_eq!(judge_calls.load(Ordering::SeqCst), 1);

    // Diagnostics summary reflects live state and enable/disable toggles.
    engine.set_rule_enabled("warn-console-log", false).unwrap();
    let summary = engine.diagnostics_summary();
    assert_eq!(summary.total_rules, 3);
    assert_eq!(summary.enabled_rules, 2);
    assert_eq!(summary.disabled_rules, 1);
    assert!(summary.has_judge);
}

// ============================================================================
// 3. Goal Mode Controller, Progress Circuit Breaker, Budgets, GoalTool & Guided Goal
// ============================================================================

#[test]
fn goal_controller_continues_on_distinct_progress_and_trips_no_progress_circuit_breaker() {
    let controller = GoalController::new(GoalBudgetConfig {
        max_consecutive_no_progress_turns: 2,
        ..GoalBudgetConfig::default()
    })
    .unwrap();

    controller
        .create_goal(
            SessionId::initial(),
            BranchId::initial(),
            "Refactor middleware engines cleanly",
            vec!["all tests pass".to_owned()],
            1_000,
        )
        .unwrap();

    // Turn 1: distinct tool call -> Continue (stalls = 0).
    let turn_a = vec![
        tool_call_message(1, 1, "edit_file", serde_json::json!({ "path": "a.rs" })),
        tool_result_message(2, 1, "edit_file", "ok", serde_json::json!({}), false),
    ];
    let d1 = controller.evaluate_turn_end(&turn_a, GoalUsageDelta::default(), 2_000);
    assert!(matches!(
        d1,
        GoalContinuationDecision::Continue { turn_number: 1, .. }
    ));

    // Turn 2: identical repeated tool activity -> stall 1 (still below limit 2 -> Continue).
    let d2 = controller.evaluate_turn_end(&turn_a, GoalUsageDelta::default(), 3_000);
    assert!(matches!(
        d2,
        GoalContinuationDecision::Continue { turn_number: 2, .. }
    ));
    assert_eq!(
        controller
            .current_goal()
            .unwrap()
            .consecutive_no_progress_turns,
        1
    );

    // Recording a milestone resets stall count!
    controller
        .record_milestone("Implemented ShakeDelta", TurnId::new(3), 3_500)
        .unwrap();
    assert_eq!(
        controller
            .current_goal()
            .unwrap()
            .consecutive_no_progress_turns,
        0
    );

    // Turn 3 ends after that milestone -> counts as progress (stalls remain 0)!
    let empty_turn = vec![text_message(3, MessageRole::Assistant, "thinking about it")];
    let d3 = controller.evaluate_turn_end(&empty_turn, GoalUsageDelta::default(), 4_000);
    assert!(matches!(d3, GoalContinuationDecision::Continue { .. }));
    assert_eq!(
        controller
            .current_goal()
            .unwrap()
            .consecutive_no_progress_turns,
        0
    );

    // Next two consecutive empty turns without milestones trip the no-progress circuit breaker!
    let d4 = controller.evaluate_turn_end(&empty_turn, GoalUsageDelta::default(), 5_000);
    assert!(matches!(d4, GoalContinuationDecision::Continue { .. }));
    assert_eq!(
        controller
            .current_goal()
            .unwrap()
            .consecutive_no_progress_turns,
        1
    );

    let d5 = controller.evaluate_turn_end(&empty_turn, GoalUsageDelta::default(), 6_000);
    assert!(matches!(
        d5,
        GoalContinuationDecision::StopNoProgressCircuitBreaker {
            consecutive_stalls: 2,
            ..
        }
    ));
    assert_eq!(
        controller.current_goal().unwrap().status,
        GoalStatus::CircuitBroken
    );
}

#[test]
fn goal_controller_enforces_token_wall_clock_and_usd_cost_warn_and_max_cutoffs() {
    assert_eq!(parse_duration_ms("600").unwrap(), 600_000);
    assert_eq!(parse_duration_ms("10m").unwrap(), 600_000);
    assert_eq!(parse_duration_ms("1h30m").unwrap(), 5_400_000);
    assert!(parse_duration_ms("0").is_err());

    assert_eq!(parse_usd_micros("$1.50").unwrap(), 1_500_000);
    assert_eq!(parse_usd_micros("0.0025").unwrap(), 2_500);
    assert_eq!(format_usd_micros(1_500_000), "$1.50");
    assert_eq!(format_usd_micros(2_500), "$0.0025");
    assert!(parse_usd_micros("0").is_err());

    // 1. USD warn-cost fires ONCE, then max-cost stops execution!
    let cost_ctrl = GoalController::new(GoalBudgetConfig {
        warn_cost_micros_usd: Some(MICROS_PER_USD),    // $1.00
        max_cost_micros_usd: Some(2 * MICROS_PER_USD), // $2.00
        max_wall_clock_ms: Some(parse_duration_ms("10m").unwrap()),
        ..GoalBudgetConfig::default()
    })
    .unwrap();
    cost_ctrl
        .create_goal(
            SessionId::initial(),
            BranchId::initial(),
            "Ship feature",
            vec![],
            1_000,
        )
        .unwrap();

    let t1 = vec![tool_call_message(
        1,
        1,
        "read_file",
        serde_json::json!({ "path": "a.rs" }),
    )];
    let first = cost_ctrl.evaluate_turn_end(
        &t1,
        GoalUsageDelta {
            input_tokens: 500,
            output_tokens: 200,
            cache_write_tokens: 300,
            cache_read_tokens: 10_000, // excluded from billable new-work delta
            elapsed_ms: 1_000,
            cost_micros_usd: 1_200_000, // crosses $1.00 warn threshold!
        },
        2_000,
    );
    match first {
        GoalContinuationDecision::Continue { cost_warning, .. } => {
            assert!(cost_warning.is_some());
        }
        other => panic!("expected Continue with cost_warning, got {other:?}"),
    }
    assert_eq!(cost_ctrl.current_goal().unwrap().tokens_used, 1_000);

    // Second turn still below max_cost emits NO duplicate warning.
    let t2 = vec![tool_call_message(
        2,
        2,
        "read_file",
        serde_json::json!({ "path": "b.rs" }),
    )];
    let second = cost_ctrl.evaluate_turn_end(
        &t2,
        GoalUsageDelta {
            cost_micros_usd: 300_000,
            ..GoalUsageDelta::default()
        },
        3_000,
    );
    match second {
        GoalContinuationDecision::Continue { cost_warning, .. } => assert!(cost_warning.is_none()),
        other => panic!("expected Continue without second warning, got {other:?}"),
    }

    // Third turn crosses $2.00 hard max-cost cap!
    let t3 = vec![tool_call_message(
        3,
        3,
        "read_file",
        serde_json::json!({ "path": "c.rs" }),
    )];
    let third = cost_ctrl.evaluate_turn_end(
        &t3,
        GoalUsageDelta {
            cost_micros_usd: 600_000,
            ..GoalUsageDelta::default()
        },
        4_000,
    );
    assert!(matches!(
        third,
        GoalContinuationDecision::StopBudgetExceeded {
            breach: GoalBudgetBreach::CostCapExceeded { .. },
            ..
        }
    ));

    // 2. Wall-clock `--max-time` cutoff detected before next turn!
    let time_ctrl = GoalController::new(GoalBudgetConfig {
        max_wall_clock_ms: Some(5_000),
        ..GoalBudgetConfig::default()
    })
    .unwrap();
    time_ctrl
        .create_goal(
            SessionId::initial(),
            BranchId::initial(),
            "Timed goal",
            vec![],
            10_000,
        )
        .unwrap();
    let before = time_ctrl.check_before_turn(16_000);
    assert!(matches!(
        before,
        GoalContinuationDecision::StopBudgetExceeded {
            breach: GoalBudgetBreach::WallClockExceeded {
                elapsed_ms: 6_000,
                limit_ms: 5_000
            },
            ..
        }
    ));
}

#[tokio::test]
async fn goal_tool_and_guided_goal_manage_milestones_blockers_checkpoints_and_completion() {
    let controller = GoalController::new(GoalBudgetConfig::default()).unwrap();
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let tool = GoalTool::with_clock(controller.clone(), clock);

    // Capability scoping: `get` requires SessionRead, mutating ops require SessionAppend.
    assert_eq!(
        tool.invocation_capabilities(&serde_json::json!({ "op": "get" }))
            .unwrap(),
        vec![CapabilitySpec::SessionRead {
            session_scope: None
        }]
    );
    assert_eq!(
        tool.invocation_capabilities(&serde_json::json!({ "op": "milestone", "summary": "m1" }))
            .unwrap(),
        vec![CapabilitySpec::SessionAppend {
            session_scope: None
        }]
    );

    // Guided goal interview -> draft -> revision -> confirmation activates controller!
    let mut guided =
        GuidedGoalSession::start_interview(Some("Implement guided goal workflow"), 100);
    assert_eq!(guided.phase, GuidedGoalPhase::Interviewing);
    assert!(
        guided
            .render_interview_prompt()
            .contains("Implement guided goal workflow")
    );

    let draft = GuidedGoalDraft {
        objective: "Ship middleware behavior suite".to_owned(),
        acceptance_criteria: vec!["clippy clean".to_owned(), "tests green".to_owned()],
        suggested_budget: GoalBudgetConfig {
            max_tokens: Some(50_000),
            ..GoalBudgetConfig::default()
        },
        clarifying_questions: vec!["Target latency?".to_owned()],
        checkpoints: vec![
            GuidedGoalCheckpoint {
                id: "cp-1".to_owned(),
                title: "Shake + TTSR".to_owned(),
                verification: "cargo test".to_owned(),
                completed: false,
            },
            GuidedGoalCheckpoint {
                id: "cp-2".to_owned(),
                title: "Goal + Prewalk + Loop".to_owned(),
                verification: "cargo test".to_owned(),
                completed: false,
            },
        ],
    };
    guided.propose_checkpoint_plan(draft.clone(), 200).unwrap();
    assert_eq!(guided.phase, GuidedGoalPhase::AwaitingConfirmation);
    guided.request_revision("Add cost cap too", 250).unwrap();
    assert_eq!(guided.phase, GuidedGoalPhase::Interviewing);
    guided.propose_checkpoint_plan(draft, 300).unwrap();
    let activated = guided
        .confirm_and_activate(&controller, SessionId::initial(), BranchId::initial(), 350)
        .unwrap();
    assert_eq!(guided.phase, GuidedGoalPhase::Committed);
    assert_eq!(activated.status, GoalStatus::Active);

    guided.mark_checkpoint_completed("cp-1", 400).unwrap();
    assert_eq!(guided.checkpoint_progress(), (1, 2));

    // GoalTool records milestone, declares blocker (halting loop), resumes, and completes!
    let m_out = tool
        .execute(
            make_invocation(
                "goal",
                serde_json::json!({ "op": "milestone", "summary": "Completed checkpoint 1" }),
            ),
            make_tool_ctx(1),
        )
        .await
        .unwrap();
    assert!(!m_out.is_error);
    assert_eq!(controller.current_goal().unwrap().milestones.len(), 1);

    let b_out = tool
        .execute(
            make_invocation(
                "goal",
                serde_json::json!({
                    "op": "blocker",
                    "reason": "Awaiting credentials",
                    "requires_user_input": true
                }),
            ),
            make_tool_ctx(2),
        )
        .await
        .unwrap();
    assert!(!b_out.is_error);
    assert!(matches!(
        controller.check_before_turn(500),
        GoalContinuationDecision::StopBlocked { .. }
    ));

    tool.execute(
        make_invocation("goal", serde_json::json!({ "op": "resume" })),
        make_tool_ctx(3),
    )
    .await
    .unwrap();
    assert_eq!(
        controller.current_goal().unwrap().status,
        GoalStatus::Active
    );

    let c_out = tool
        .execute(
            make_invocation(
                "goal",
                serde_json::json!({ "op": "complete", "summary": "All gates passed" }),
            ),
            make_tool_ctx(4),
        )
        .await
        .unwrap();
    assert!(!c_out.is_error);
    assert_eq!(
        controller.current_goal().unwrap().status,
        GoalStatus::Completed
    );
    assert!(matches!(
        controller.check_before_turn(600),
        GoalContinuationDecision::StopCompleted { .. }
    ));
}

// ============================================================================
// 4. Prewalk Controller, Plan-Yolo Auto-Approve & Complexity Classifier
// ============================================================================

#[tokio::test]
async fn prewalk_controller_blocks_writes_during_planning_and_hands_off_after_validation() {
    let config = PrewalkConfig {
        auto_policy: AutoPrewalkPolicy::Off,
        approval_policy: PrewalkApprovalPolicy::RequireValidation,
        handoff_mode: AgentMode::Normal,
        offline_mode: false,
        allowed_plan_write_path: Some("local://feature-plan.md".to_owned()),
        allowed_plan_root_handle: None,
    };
    let prewalk = PrewalkController::new(fixture_module_identity(), config);

    let planner = PrewalkTargetModel::new(
        "claude-opus-4-6",
        Some("anthropic".to_owned()),
        Some(ThinkingEffort::High),
    )
    .unwrap();
    let editor = PrewalkTargetModel::new(
        "claude-sonnet-4-6",
        Some("anthropic".to_owned()),
        Some(ThinkingEffort::Medium),
    )
    .unwrap();

    prewalk
        .arm(
            SessionId::initial(),
            BranchId::initial(),
            Some(planner.clone()),
            editor.clone(),
            1_000,
        )
        .unwrap();
    assert!(matches!(prewalk.phase(), PrewalkPhase::Armed { .. }));

    // Read tool allowed, workspace write denied, exact plan file write allowed!
    assert_eq!(
        prewalk
            .before_tool_authorize(&make_invocation(
                "read_file",
                serde_json::json!({ "path": "src/lib.rs" })
            ))
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    assert!(matches!(
        prewalk
            .before_tool_authorize(&make_invocation(
                "write_file",
                serde_json::json!({ "path": "src/lib.rs" })
            ))
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));
    assert_eq!(
        prewalk
            .before_tool_authorize(&make_invocation(
                "write_file",
                serde_json::json!({ "path": "local://feature-plan.md" })
            ))
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // Submitting a plan without checklist items fails closed!
    assert!(
        prewalk
            .submit_plan_artifact(
                None,
                "local://feature-plan.md",
                "# Empty\nJust prose.",
                1_100
            )
            .is_err()
    );

    // Valid plan artifact moves Armed -> PlanReady (RequireValidation holds until approved).
    let plan_md = "# Engine Migration\n- [ ] Add ShakeDelta\n- [ ] Wire TTSR streams\n";
    let submitted = prewalk
        .submit_plan_artifact(None, "local://feature-plan.md", plan_md, 1_200)
        .unwrap();
    let PrewalkSubmitOutcome::AwaitingApproval(artifact) = submitted else {
        panic!("expected AwaitingApproval under RequireValidation");
    };

    // Frozen PlanReady denies even plan file writes until approved!
    assert!(matches!(
        prewalk
            .before_tool_authorize(&make_invocation(
                "write_file",
                serde_json::json!({ "path": "local://feature-plan.md" })
            ))
            .await
            .unwrap(),
        MiddlewareProposal::DenyEffect { .. }
    ));

    // Approving handoff with matching ContentDigest and R16 ApprovalDecision unblocks workspace edits!
    let approval_req = prewalk.pending_approval_request().unwrap();
    let decision = ApprovalDecision::ApprovedOnce {
        binding: approval_req.binding,
        decided_at_unix_ms: 1_300,
    };
    let handoff = prewalk
        .approve_handoff(
            &artifact.content_digest,
            &decision,
            PlanApprovalEpochs::new(
                LeaseEpoch::initial(),
                PolicyEpoch::initial(),
                CapabilityEpoch::initial(),
            ),
            1_300,
        )
        .unwrap();
    assert_eq!(handoff.switch_to_model, editor);
    assert_eq!(handoff.next_mode, AgentMode::Normal);
    assert!(!handoff.auto_approved_by_plan_yolo);
    assert_eq!(handoff.artifact.checklist_items.len(), 2);
    assert_eq!(
        prewalk
            .before_tool_authorize(&make_invocation(
                "write_file",
                serde_json::json!({ "path": "src/lib.rs" })
            ))
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // One-shot guarantee: cannot re-arm while HandedOff until reset_for_new_session!
    assert!(matches!(
        prewalk.arm(
            SessionId::initial(),
            BranchId::initial(),
            Some(planner.clone()),
            editor,
            1_400
        ),
        Err(MiddlewareError::InvalidLifecycleTransition { .. })
    ));
    assert_eq!(prewalk.reset_for_new_session(), Some(planner));
    assert_eq!(prewalk.phase(), PrewalkPhase::Idle);
}

#[tokio::test]
async fn prewalk_plan_yolo_auto_approves_and_classifier_routes_tasks() {
    let classifier = HeuristicPrewalkClassifier::default();

    let direct = classifier
        .classify(&PrewalkClassificationInput {
            request: "thanks".to_owned(),
            ..PrewalkClassificationInput::default()
        })
        .await
        .unwrap();
    assert_eq!(direct.route, PrewalkRoute::Direct);
    assert!(!direct.should_arm);

    let primary = classifier
        .classify(&PrewalkClassificationInput {
            request: "Debug intermittent flaky race condition in the daemon socket".to_owned(),
            ..PrewalkClassificationInput::default()
        })
        .await
        .unwrap();
    assert_eq!(primary.route, PrewalkRoute::Primary);
    assert!(!primary.should_arm);

    let refactor_input = PrewalkClassificationInput {
        request: "Refactor and migrate the middleware architecture across multiple files:\n1. Shake modes\n2. TTSR stream rules\n3. Goal controller\n4. Loop controller".to_owned(),
        estimated_touched_files: Some(6),
        ..PrewalkClassificationInput::default()
    };
    let prewalk_decision = classifier.classify(&refactor_input).await.unwrap();
    assert_eq!(prewalk_decision.route, PrewalkRoute::Prewalk);
    assert!(prewalk_decision.should_arm);

    // Probability calibration rejects uncalibrated answers fail-closed!
    assert!(
        PrewalkClassificationDecision::from_probabilities(
            PrewalkRoute::Prewalk,
            3_000,
            5_000,
            2_000,
            5_000,
            7_000,
            "inconsistent winner",
        )
        .is_err()
    );

    // AutoPrewalkPolicy::Escalate + PlanYoloAutoApprove arms automatically and auto-hands off!
    let yolo = PrewalkController::new(
        fixture_module_identity(),
        PrewalkConfig {
            auto_policy: AutoPrewalkPolicy::Escalate,
            approval_policy: PrewalkApprovalPolicy::PlanYoloAutoApprove,
            handoff_mode: AgentMode::Goal,
            offline_mode: false,
            allowed_plan_write_path: None,
            allowed_plan_root_handle: None,
        },
    );
    let planner = PrewalkTargetModel::new("opus", Some("anthropic".to_owned()), None).unwrap();
    let editor = PrewalkTargetModel::new("sonnet", Some("anthropic".to_owned()), None).unwrap();

    let auto_out = yolo
        .classify_and_maybe_arm(
            SessionId::initial(),
            BranchId::initial(),
            &refactor_input,
            Some(planner),
            editor.clone(),
            5_000,
        )
        .await
        .unwrap();
    assert!(matches!(
        auto_out,
        PrewalkAutoOutcome::Armed {
            escalated_to_planner: true,
            ..
        }
    ));

    let submitted = yolo
        .submit_plan_artifact(
            Some("Auto Yolo Plan"),
            "local://yolo-plan.md",
            "1. Update shake\n2. Update ttsr\n",
            5_500,
        )
        .unwrap();
    match submitted {
        PrewalkSubmitOutcome::HandedOff(handoff) => {
            assert!(handoff.auto_approved_by_plan_yolo);
            assert_eq!(handoff.switch_to_model, editor);
            assert_eq!(handoff.next_mode, AgentMode::Goal);
        }
        other @ PrewalkSubmitOutcome::AwaitingApproval(_) => {
            panic!("expected immediate HandedOff under plan-yolo, got {other:?}")
        }
    }
}

// ============================================================================
// 5. Loop Mode Command Parser & Bounded Controller
// ============================================================================

struct SequencedLoopEvaluator {
    outcomes: std::sync::Mutex<std::collections::VecDeque<LoopCommandOutcome>>,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl LoopConditionEvaluator for SequencedLoopEvaluator {
    async fn evaluate(&self, _spec: &LoopConditionSpec) -> LoopCommandOutcome {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.outcomes
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(LoopCommandOutcome::Exited {
                exit_code: 0,
                stdout_excerpt: String::new(),
                stderr_excerpt: String::new(),
            })
    }
}

#[test]
fn loop_command_parser_handles_counts_durations_conditions_and_rejects_malformed_flags() {
    let parsed_count = parse_loop_command("10 --until 'cargo test' fix failures").unwrap();
    assert_eq!(
        parsed_count.limit,
        Some(LoopLimit::Iterations { max_iterations: 10 })
    );
    assert_eq!(
        parsed_count
            .condition
            .as_ref()
            .map(|cond| (cond.kind, cond.command.as_str())),
        Some((LoopConditionKind::Until, "cargo test"))
    );
    assert_eq!(parsed_count.prompt.as_deref(), Some("fix failures"));

    let parsed_dur = parse_loop_command("1h30m --while=\"test -f .lock\" keep polling").unwrap();
    assert_eq!(
        parsed_dur.limit,
        Some(LoopLimit::Duration {
            duration_ms: 5_400_000
        })
    );
    assert_eq!(
        parsed_dur
            .condition
            .as_ref()
            .map(|cond| (cond.kind, cond.command.as_str())),
        Some((LoopConditionKind::While, "test -f .lock"))
    );
    assert_eq!(parsed_dur.prompt.as_deref(), Some("keep polling"));

    let parsed_prose = parse_loop_command("keep fixing lints").unwrap();
    assert_eq!(parsed_prose.limit, None);
    assert_eq!(parsed_prose.condition, None);
    assert_eq!(parsed_prose.prompt.as_deref(), Some("keep fixing lints"));

    for bad in [
        "0",
        "-5",
        "1.5h",
        "10d",
        "--unknown 'cmd'",
        "--while 'a' --until 'b'",
        "--until 'unterminated",
        "--while",
    ] {
        assert!(
            matches!(
                parse_loop_command(bad),
                Err(MiddlewareError::InvalidLoopCommand(_))
            ),
            "expected malformed loop command `{bad}` to fail"
        );
    }
}

#[tokio::test]
async fn loop_controller_enforces_count_duration_while_until_and_broken_condition_errors() {
    // 1. Iteration count termination.
    let parsed = parse_loop_command("2 iterate").unwrap();
    let count_loop = LoopController::from_parsed(parsed, 10, None, 1_000).unwrap();
    assert!(matches!(
        count_loop.next_iteration(1_100, None).await,
        LoopStepDecision::RunIteration {
            iteration: 1,
            remaining_iterations: Some(1),
            ..
        }
    ));
    assert!(matches!(
        count_loop.next_iteration(1_200, None).await,
        LoopStepDecision::RunIteration {
            iteration: 2,
            remaining_iterations: Some(0),
            ..
        }
    ));
    assert!(matches!(
        count_loop.next_iteration(1_300, None).await,
        LoopStepDecision::Stop {
            reason: LoopStopReason::IterationLimitReached {
                completed_iterations: 2
            }
        }
    ));
    assert!(!count_loop.is_active());

    // 2. Duration wall-clock guard stops BEFORE invoking condition evaluator!
    let eval_calls = Arc::new(AtomicUsize::new(0));
    let eval = SequencedLoopEvaluator {
        outcomes: std::sync::Mutex::new(std::collections::VecDeque::from([
            LoopCommandOutcome::Exited {
                exit_code: 1,
                stdout_excerpt: String::new(),
                stderr_excerpt: String::new(),
            },
            LoopCommandOutcome::Exited {
                exit_code: 0,
                stdout_excerpt: String::new(),
                stderr_excerpt: String::new(),
            },
        ])),
        calls: Arc::clone(&eval_calls),
    };
    let timed = LoopController::start(
        LoopConfig {
            limit: Some(LoopLimit::Duration { duration_ms: 5_000 }),
            hard_max_iterations: 50,
            hard_max_duration_ms: None,
            condition: Some(
                LoopConditionSpec::new(LoopConditionKind::Until, "cargo test", 5_000).unwrap(),
            ),
            prompt: Some("fix".to_owned()),
        },
        10_000,
    )
    .unwrap();
    // Already past 5s deadline -> stops immediately with 0 condition invocations!
    assert!(matches!(
        timed.next_iteration(15_000, Some(&eval)).await,
        LoopStepDecision::Stop {
            reason: LoopStopReason::DurationExpired {
                elapsed_ms: 5_000,
                limit_ms: 5_000
            }
        }
    ));
    assert_eq!(eval_calls.load(Ordering::SeqCst), 0);

    // 3. `--until`: exit 1 continues, exit 0 halts cleanly!
    let until_loop = LoopController::start(
        LoopConfig {
            condition: Some(
                LoopConditionSpec::new(LoopConditionKind::Until, "cargo test", 5_000).unwrap(),
            ),
            ..LoopConfig::default()
        },
        10_000,
    )
    .unwrap();
    assert!(matches!(
        until_loop.next_iteration(10_500, Some(&eval)).await,
        LoopStepDecision::RunIteration { iteration: 1, .. }
    ));
    assert!(matches!(
        until_loop.next_iteration(11_000, Some(&eval)).await,
        LoopStepDecision::Stop {
            reason: LoopStopReason::ConditionHalted { ref message }
        } if message.contains("satisfied")
    ));

    // 4. `--while`: exit 0 continues, exit 1 halts cleanly, exit 127 surfaces ConditionError!
    let while_eval = SequencedLoopEvaluator {
        outcomes: std::sync::Mutex::new(std::collections::VecDeque::from([
            LoopCommandOutcome::Exited {
                exit_code: 0,
                stdout_excerpt: String::new(),
                stderr_excerpt: String::new(),
            },
            LoopCommandOutcome::Exited {
                exit_code: 127,
                stdout_excerpt: String::new(),
                stderr_excerpt: "command not found".to_owned(),
            },
        ])),
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let while_loop = LoopController::start(
        LoopConfig {
            condition: Some(
                LoopConditionSpec::new(LoopConditionKind::While, "check-ready", 5_000).unwrap(),
            ),
            ..LoopConfig::default()
        },
        20_000,
    )
    .unwrap();
    assert!(matches!(
        while_loop.next_iteration(20_100, Some(&while_eval)).await,
        LoopStepDecision::RunIteration { iteration: 1, .. }
    ));
    assert!(matches!(
        while_loop.next_iteration(20_200, Some(&while_eval)).await,
        LoopStepDecision::Stop {
            reason: LoopStopReason::ConditionError { ref message }
        } if message.contains("exit 127") && message.contains("command not found")
    ));
}

// ============================================================================
// 6. Decoupled Post-Edit LSP Writethrough & Board Turf Write-Guard Adapters
// ============================================================================

struct MockPostEditLspHook {
    seen_targets: std::sync::Mutex<Vec<PostEditFileTarget>>,
    reports: Vec<PostEditDiagnosticsReport>,
    fail_with: Option<String>,
}

#[async_trait]
impl PostEditDiagnosticsHook for MockPostEditLspHook {
    async fn on_files_edited(
        &self,
        targets: &[PostEditFileTarget],
    ) -> Result<Vec<PostEditDiagnosticsReport>, SdkError> {
        self.seen_targets.lock().unwrap().extend_from_slice(targets);
        if let Some(err) = &self.fail_with {
            return Err(SdkError::Internal(err.clone()));
        }
        Ok(self.reports.clone())
    }
}

#[tokio::test]
async fn lsp_writethrough_tracks_edited_files_invokes_hook_and_queues_bounded_diagnostics() {
    let hook = Arc::new(MockPostEditLspHook {
        seen_targets: std::sync::Mutex::new(Vec::new()),
        reports: vec![PostEditDiagnosticsReport::from_diagnostics(
            "src/lib.rs",
            vec![
                PostEditDiagnostic {
                    relative_path: "src/lib.rs".to_owned(),
                    line: 42,
                    column: 9,
                    severity: PostEditDiagnosticSeverity::Error,
                    source: Some("rustc".to_owned()),
                    code: Some("E0308".to_owned()),
                    message: "mismatched types".to_owned(),
                },
                PostEditDiagnostic {
                    relative_path: "src/lib.rs".to_owned(),
                    line: 10,
                    column: 5,
                    severity: PostEditDiagnosticSeverity::Warning,
                    source: Some("rustc".to_owned()),
                    code: None,
                    message: "unused variable".to_owned(),
                },
            ],
        )],
        fail_with: None,
    });

    let mw = LspWritethroughMiddleware::new(
        fixture_module_identity(),
        Arc::clone(&hook) as Arc<dyn PostEditDiagnosticsHook>,
        LspWritethroughConfig::default(),
    );

    let edit_inv = make_invocation(
        "edit_file",
        serde_json::json!({ "path": "src/lib.rs", "old": "a", "new": "b" }),
    );
    assert_eq!(
        mw.before_tool_authorize(&edit_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    assert_eq!(mw.pending_edit_count(), 1);

    let outcome = mw
        .after_tool_completed(&edit_inv, &ToolOutput::text("edited"))
        .await
        .unwrap();
    assert_eq!(mw.pending_edit_count(), 0);
    assert_eq!(outcome.inspected_paths, vec!["src/lib.rs"]);
    assert_eq!(outcome.total_errors, 1);
    assert_eq!(outcome.total_warnings, 1);
    let contrib = outcome.prompt_contribution.as_ref().unwrap();
    let rendered_blob = mw.resolve_rendered_blob(&contrib.content_ref).unwrap();
    assert!(rendered_blob.contains("src/lib.rs:42:9 [error E0308] mismatched types"));
    assert!(rendered_blob.contains("src/lib.rs:10:5 [warning] unused variable"));

    // Drained via Middleware::contribute_prompt on matching session scope!
    let delivered = mw
        .contribute_prompt(
            SessionId::initial(),
            BranchId::initial(),
            &ExecutionContextScope::UserGlobal,
        )
        .await
        .unwrap();
    assert_eq!(delivered.len(), 1);
    assert_eq!(mw.queued_contribution_count(), 0);

    // Failed edit outputs MUST skip invoking the LSP hook!
    let prev_seen = hook.seen_targets.lock().unwrap().len();
    let _ = mw.before_tool_authorize(&edit_inv).await.unwrap();
    let err_outcome = mw
        .after_tool_completed(&edit_inv, &ToolOutput::error("write failed"))
        .await
        .unwrap();
    assert_eq!(err_outcome.inspected_paths, Vec::<String>::new());
    assert_eq!(hook.seen_targets.lock().unwrap().len(), prev_seen);

    // Fail-open captures hook error without crashing the already-completed edit.
    let failing_hook = Arc::new(MockPostEditLspHook {
        seen_targets: std::sync::Mutex::new(Vec::new()),
        reports: Vec::new(),
        fail_with: Some("lsp daemon unavailable".to_owned()),
    });
    let fail_open_mw = LspWritethroughMiddleware::new(
        fixture_module_identity(),
        failing_hook,
        LspWritethroughConfig {
            fail_open_on_hook_error: true,
            ..LspWritethroughConfig::default()
        },
    );
    let fail_open_res = fail_open_mw
        .after_tool_completed(&edit_inv, &ToolOutput::text("ok"))
        .await
        .unwrap();
    assert!(
        fail_open_res
            .hook_error
            .as_deref()
            .is_some_and(|msg| msg.contains("lsp daemon unavailable"))
    );
}

struct MockTurfGuardHook {
    seen_requests: std::sync::Mutex<Vec<TurfWriteRequest>>,
    decision: Result<TurfWriteDecision, String>,
}

#[async_trait]
impl TurfWriteGuardHook for MockTurfGuardHook {
    async fn check_write(&self, request: &TurfWriteRequest) -> Result<TurfWriteDecision, SdkError> {
        self.seen_requests.lock().unwrap().push(request.clone());
        match &self.decision {
            Ok(dec) => Ok(dec.clone()),
            Err(err) => Err(SdkError::Internal(err.clone())),
        }
    }
}

#[tokio::test]
async fn board_write_guard_enforces_dibs_halt_anti_spoofing_and_fails_closed_on_hook_error() {
    // 1. Active DIBS lock blocks edit_file and queues guidance prompt, while read_file bypasses hook.
    let dibs_hook = Arc::new(MockTurfGuardHook {
        seen_requests: std::sync::Mutex::new(Vec::new()),
        decision: Ok(TurfWriteDecision::deny(
            vec![TurfBlockKind::Dibs {
                holder: "agent-alpha".to_owned(),
                locked_scope: "file:src/core.rs".to_owned(),
                expires_at_ms: Some(1_700_000_500_000),
            }],
            Vec::new(),
            true,
        )
        .with_guidance("Coordinate with agent-alpha on the board before editing src/core.rs.")),
    });
    let guard = BoardWriteGuardMiddleware::new(
        fixture_module_identity(),
        Arc::clone(&dibs_hook) as Arc<dyn TurfWriteGuardHook>,
        BoardWriteGuardConfig {
            agent_handle: Some("agent-beta".to_owned()),
            ..BoardWriteGuardConfig::default()
        },
    );

    // Pure read-only tool bypasses the hook completely.
    let read_inv = make_invocation("read_file", serde_json::json!({ "path": "src/core.rs" }));
    assert_eq!(
        guard.before_tool_authorize(&read_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    assert!(dibs_hook.seen_requests.lock().unwrap().is_empty());

    // Mutating edit_file extracts `file:src/core.rs`, checks hook, returns DenyEffect + guidance!
    let edit_inv = make_invocation("edit_file", serde_json::json!({ "path": "src/core.rs" }));
    let edit_prop = guard.before_tool_authorize(&edit_inv).await.unwrap();
    assert!(matches!(
        edit_prop,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ref reason
        } if reason.contains("DIBS lock") && reason.contains("agent-alpha")
    ));
    assert_eq!(
        dibs_hook.seen_requests.lock().unwrap()[0].target_scopes,
        vec![format!("{DEFAULT_BOARD_SCOPE_PREFIX}src/core.rs")]
    );
    let guidance_contribs = guard
        .contribute_prompt(
            SessionId::initial(),
            BranchId::initial(),
            &ExecutionContextScope::UserGlobal,
        )
        .await
        .unwrap();
    assert_eq!(guidance_contribs.len(), 1);
    assert!(
        guard
            .resolve_rendered_blob(&guidance_contribs[0].content_ref)
            .unwrap()
            .contains("agent-alpha")
    );

    // Anti-spoofing: a `read_file` granted `FsWrite` capability MUST be checked by the turf guard!
    let mut spoofed = make_invocation("read_file", serde_json::json!({ "path": "src/core.rs" }));
    spoofed.granted_capabilities = vec![CapabilitySpec::FsWrite {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        subpath: None,
        max_write_bytes: Some(1024),
    }];
    assert!(matches!(
        guard.before_tool_authorize(&spoofed).await.unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // Exec tool without file paths checks fallback `board:*` scope!
    let shell_inv = make_invocation("shell", serde_json::json!({ "command": "cargo build" }));
    let _ = guard.before_tool_authorize(&shell_inv).await.unwrap();
    assert_eq!(
        dibs_hook
            .seen_requests
            .lock()
            .unwrap()
            .last()
            .unwrap()
            .target_scopes,
        vec![DEFAULT_BOARD_FALLBACK_SCOPE.to_owned()]
    );

    // 2. Hook error fails closed by default (`CS-34`).
    let failing_guard = BoardWriteGuardMiddleware::new(
        fixture_module_identity(),
        Arc::new(MockTurfGuardHook {
            seen_requests: std::sync::Mutex::new(Vec::new()),
            decision: Err("board sqlite locked".to_owned()),
        }),
        BoardWriteGuardConfig::default(),
    );
    assert!(matches!(
        failing_guard.before_tool_authorize(&edit_inv).await.unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ref reason
        } if reason.contains("failed closed") && reason.contains("board sqlite locked")
    ));
}

// ============================================================================
// 7. Additional Boundary, Concurrency-Safety & Fail-Closed Invariant Tests
// ============================================================================

#[test]
fn shake_mode_rejects_stale_revision_and_zero_context_limit() {
    let shaker = ShakeCompaction::default();
    let messages = vec![text_message(1, MessageRole::User, "hello")];

    let mut stale = ShakeModeRequest::new(ShakeMode::Images, 1, 100);
    stale.current_revision = 2;
    assert_eq!(
        shaker.shake_mode(&messages, &stale).unwrap_err(),
        MiddlewareError::StaleSourceRevision {
            expected: 1,
            current: 2
        }
    );

    let mut zero_limit = ShakeModeRequest::new(ShakeMode::Elide, 2, 100);
    zero_limit.context_limit = Some(0);
    assert!(matches!(
        shaker.shake_mode(&messages, &zero_limit),
        Err(MiddlewareError::InvalidConstraint(_))
    ));
}

#[test]
fn ttsr_stream_buffers_are_bounded_and_evict_oldest_streams() {
    let engine = TtsrRuleEngine::new(fixture_module_identity(), TtsrLimits::default());
    for idx in 0..80usize {
        let ctx = TtsrStreamContext::tool_call(
            format!("stream-{idx}"),
            "edit_file",
            vec![],
            ExecutionContextScope::UserGlobal,
            false,
        );
        let _ = engine.ingest_stream_delta("chunk", &ctx);
    }
    let summary = engine.diagnostics_summary();
    assert_eq!(
        summary.active_stream_buffers,
        oms_middleware_core::DEFAULT_MAX_STREAM_BUFFERS
    );
}

#[tokio::test]
async fn prewalk_enforces_offline_provider_guard_nudge_cap_and_suggest_policy() {
    let offline = PrewalkController::new(
        fixture_module_identity(),
        PrewalkConfig {
            auto_policy: AutoPrewalkPolicy::Suggest,
            approval_policy: PrewalkApprovalPolicy::RequireValidation,
            handoff_mode: AgentMode::Normal,
            offline_mode: true,
            allowed_plan_write_path: None,
            allowed_plan_root_handle: None,
        },
    );

    let anth = PrewalkTargetModel::new("opus", Some("anthropic".to_owned()), None).unwrap();
    let oai = PrewalkTargetModel::new("gpt-5", Some("openai".to_owned()), None).unwrap();

    // Cross-provider handoff rejected in offline mode.
    assert!(matches!(
        offline.arm(
            SessionId::initial(),
            BranchId::initial(),
            Some(anth.clone()),
            oai,
            100
        ),
        Err(MiddlewareError::InvalidConstraint(_))
    ));

    // Suggest policy classifies without arming!
    let input = PrewalkClassificationInput {
        request: "Refactor and implement module across multiple files".to_owned(),
        estimated_touched_files: Some(5),
        ..PrewalkClassificationInput::default()
    };
    let same_provider =
        PrewalkTargetModel::new("sonnet", Some("anthropic".to_owned()), None).unwrap();
    let suggested = offline
        .classify_and_maybe_arm(
            SessionId::initial(),
            BranchId::initial(),
            &input,
            Some(anth.clone()),
            same_provider.clone(),
            200,
        )
        .await
        .unwrap();
    assert!(matches!(suggested, PrewalkAutoOutcome::Suggested { .. }));
    assert_eq!(offline.phase(), PrewalkPhase::Idle);

    // Explicit arm allows bounded nudges (1 plan + 2 continue = 3 total, then None).
    offline
        .arm(
            SessionId::initial(),
            BranchId::initial(),
            Some(anth),
            same_provider,
            300,
        )
        .unwrap();
    assert!(offline.next_planning_nudge().is_some());
    assert!(offline.next_planning_nudge().is_some());
    assert!(offline.next_planning_nudge().is_some());
    assert!(offline.next_planning_nudge().is_none());
}

#[tokio::test]
async fn loop_controller_handles_missing_evaluator_timeout_abort_and_cancellation() {
    // Missing evaluator with condition configured fails closed with ConditionError.
    let cond_loop = LoopController::start(
        LoopConfig {
            condition: Some(
                LoopConditionSpec::new(LoopConditionKind::Until, "cargo test", 1_000).unwrap(),
            ),
            ..LoopConfig::default()
        },
        1_000,
    )
    .unwrap();
    assert!(matches!(
        cond_loop.next_iteration(1_100, None).await,
        LoopStepDecision::Stop {
            reason: LoopStopReason::ConditionError { .. }
        }
    ));

    // Timeout produces ConditionError distinct from Aborted.
    let timeout_eval = SequencedLoopEvaluator {
        outcomes: std::sync::Mutex::new(std::collections::VecDeque::from([
            LoopCommandOutcome::TimedOut,
        ])),
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let timeout_loop = LoopController::start(
        LoopConfig {
            condition: Some(
                LoopConditionSpec::new(LoopConditionKind::While, "slow-check", 2_000).unwrap(),
            ),
            ..LoopConfig::default()
        },
        1_000,
    )
    .unwrap();
    assert!(matches!(
        timeout_loop
            .next_iteration(1_100, Some(&timeout_eval))
            .await,
        LoopStepDecision::Stop {
            reason: LoopStopReason::ConditionError { ref message }
        } if message.contains("timed out after 2s")
    ));

    // Explicit cancel halts immediately.
    let cancellable = LoopController::start(LoopConfig::default(), 1_000).unwrap();
    cancellable.cancel();
    assert!(matches!(
        cancellable.next_iteration(1_100, None).await,
        LoopStepDecision::Stop {
            reason: LoopStopReason::CancelledByUser
        }
    ));
}

#[tokio::test]
async fn lsp_writethrough_extracts_apply_patch_paths_filters_warnings_and_supports_fail_closed() {
    let hook = Arc::new(MockPostEditLspHook {
        seen_targets: std::sync::Mutex::new(Vec::new()),
        reports: vec![PostEditDiagnosticsReport::from_diagnostics(
            "src/a.rs",
            vec![PostEditDiagnostic {
                relative_path: "src/a.rs".to_owned(),
                line: 1,
                column: 1,
                severity: PostEditDiagnosticSeverity::Warning,
                source: None,
                code: None,
                message: "unused import".to_owned(),
            }],
        )],
        fail_with: None,
    });

    // `include_warnings: false` suppresses warning-only contributions!
    let errors_only = LspWritethroughMiddleware::new(
        fixture_module_identity(),
        Arc::clone(&hook) as Arc<dyn PostEditDiagnosticsHook>,
        LspWritethroughConfig {
            include_warnings: false,
            ..LspWritethroughConfig::default()
        },
    );
    let patch_inv = make_invocation(
        "apply_patch",
        serde_json::json!({
            "patch": "*** Begin Patch\n*** Update File: src/a.rs\n*** Add File: src/b.rs\n*** End Patch"
        }),
    );
    let _ = errors_only.before_tool_authorize(&patch_inv).await.unwrap();
    let res = errors_only
        .after_tool_completed(&patch_inv, &ToolOutput::text("patched"))
        .await
        .unwrap();
    assert_eq!(res.inspected_paths, vec!["src/a.rs", "src/b.rs"]);
    assert_eq!(res.total_warnings, 1);
    assert!(res.prompt_contribution.is_none());

    // `fail_open_on_hook_error: false` propagates SdkError fail-closed!
    let strict_mw = LspWritethroughMiddleware::new(
        fixture_module_identity(),
        Arc::new(MockPostEditLspHook {
            seen_targets: std::sync::Mutex::new(Vec::new()),
            reports: Vec::new(),
            fail_with: Some("transport closed".to_owned()),
        }),
        LspWritethroughConfig {
            fail_open_on_hook_error: false,
            ..LspWritethroughConfig::default()
        },
    );
    assert!(
        strict_mw
            .after_tool_completed(&patch_inv, &ToolOutput::text("patched"))
            .await
            .is_err()
    );
}

#[tokio::test]
async fn board_write_guard_never_blocks_the_board_itself() {
    let hook = Arc::new(MockTurfGuardHook {
        seen_requests: std::sync::Mutex::new(Vec::new()),
        decision: Ok(TurfWriteDecision::deny(
            Vec::new(),
            vec!["locked".to_owned()],
            true,
        )),
    });
    let guard = BoardWriteGuardMiddleware::new(
        fixture_module_identity(),
        hook,
        BoardWriteGuardConfig::default(),
    );
    let drop_claim = make_invocation(
        "board",
        serde_json::json!({ "op": "post", "type": "DROP-DIBS", "path": "src/core.rs" }),
    );
    assert_eq!(
        guard.before_tool_authorize(&drop_claim).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
}

#[tokio::test]
async fn board_write_guard_allows_uncontested_writes_and_blocks_halt_concern_and_banned_agents() {
    let allow_guard = BoardWriteGuardMiddleware::new(
        fixture_module_identity(),
        Arc::new(MockTurfGuardHook {
            seen_requests: std::sync::Mutex::new(Vec::new()),
            decision: Ok(TurfWriteDecision::allow()),
        }),
        BoardWriteGuardConfig::default(),
    );
    let edit_inv = make_invocation("edit_file", serde_json::json!({ "path": "src/ok.rs" }));
    assert_eq!(
        allow_guard.before_tool_authorize(&edit_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    let halt_guard = BoardWriteGuardMiddleware::new(
        fixture_module_identity(),
        Arc::new(MockTurfGuardHook {
            seen_requests: std::sync::Mutex::new(Vec::new()),
            decision: Ok(TurfWriteDecision::deny(
                vec![
                    TurfBlockKind::Halt {
                        scope: "board:*".to_owned(),
                        halted_by: "moderator".to_owned(),
                        reason: Some("incident freeze".to_owned()),
                    },
                    TurfBlockKind::Concern {
                        holder: "reviewer".to_owned(),
                        scope: "file:src/ok.rs".to_owned(),
                        reason: "API break risk".to_owned(),
                        until_ms: None,
                    },
                    TurfBlockKind::AgentBanned {
                        handle: "rogue".to_owned(),
                    },
                ],
                Vec::new(),
                true,
            )),
        }),
        BoardWriteGuardConfig::default(),
    );
    let prop = halt_guard.before_tool_authorize(&edit_inv).await.unwrap();
    assert!(matches!(
        prop,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ref reason
        } if reason.contains("HALT") && reason.contains("CONCERN") && reason.contains("banned")
    ));
}
