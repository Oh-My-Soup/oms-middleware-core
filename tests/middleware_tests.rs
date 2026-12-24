//! Comprehensive integration & unit tests for `oms-middleware-core`
//! (RFC-0001 v5 §4.4 Slot 5, R15, Phase 2).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::{
    ApprovalSeverity, ArtifactDigest, BranchId, CanonicalMessage, CapabilitySpec, ContentBlock,
    ContentDigest, ContractSlot, ExecutionContextScope, ExecutionOwner, FsConstraints,
    LogicalCallId, MessageRole, MiddlewareProposal, ModuleId, ModuleIdentity, ModuleManifest,
    ModuleTransport, MountMode, NetworkProtocol, ProjectionConstraints, PromptContribution,
    PromptRegion, PublisherId, RedirectPolicy, ResourceHandleId, SchedulingClass, SecretHandleId,
    SessionId, SpanRange, SpeculationClass, StoreTrustRootId, TargetTriple, ToolCallSpec,
    ToolDescriptor, ToolInvocation, ToolOutcome, ToolOutput, ToolResultBlock, TrustClass, TurnId,
};
use oms_middleware_core::{
    AgentMode, DEFAULT_MAX_QUEUED_CONTRIBUTIONS_PER_SCOPE, DEFAULT_MAX_QUEUED_CONTRIBUTIONS_TOTAL,
    EntryOverlayAction, FrameQualityTier, HQ_HEAD_FRAMES, HQ_TAIL_FRAMES, HandoffCompaction,
    HandoffConfig, MAX_FRAMES_DEFAULT, MODULE_ID, MiddlewareError, ModeGateMiddleware,
    ProviderFamily, ShakeCompaction, ShakeConfig, ShakeRequest, ShakeStage, SnapShape,
    SnapcompactConfig, SnapcompactPlanner, TtsrAction, TtsrLimits, TtsrRule, TtsrRuleEngine,
    estimate_block_tokens, estimate_message_cost, estimate_message_tokens,
    estimate_transcript_tokens, fits_hysteresis_budget, module_manifest_toml,
    should_trigger_compaction,
};
use oms_sdk::Middleware;

fn test_module_identity() -> ModuleIdentity {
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

fn text_msg(entry_id: u64, role: MessageRole, text: &str) -> CanonicalMessage {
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

fn tool_call_msg(
    entry_id: u64,
    call_id: u64,
    tool_name: &str,
    args: serde_json::Value,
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
            arguments_json: args,
        })],
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn tool_result_msg(
    entry_id: u64,
    call_id: u64,
    tool_name: &str,
    output_text: &str,
    details_json: serde_json::Value,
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
                    is_error: false,
                    artifacts: Vec::new(),
                },
            },
        })],
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn make_tool_invocation(tool_id: &str, args: serde_json::Value) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::new(1),
        tool_id: tool_id.to_owned(),
        arguments_json: args,
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: None,
        granted_capabilities: Vec::new(),
    }
}

// ============================================================================
// Manifest Validation
// ============================================================================

#[test]
fn manifest_parses_and_validates() {
    let manifest = ModuleManifest::from_toml_str(module_manifest_toml())
        .expect("oms-module.toml must parse and validate");
    assert_eq!(manifest.module_id, ModuleId::new(MODULE_ID).unwrap());
    assert_eq!(manifest.publisher_id, PublisherId::new("oms-dev").unwrap());
    assert_eq!(
        manifest.module_package_version,
        semver::Version::new(0, 1, 0)
    );
    assert_eq!(manifest.trust_class, TrustClass::TrustedStatic);
    assert_eq!(manifest.transport, ModuleTransport::StaticRust);
    assert_eq!(manifest.interfaces.len(), 1);
    assert_eq!(manifest.interfaces[0].slot, ContractSlot::Middleware);
}

// ============================================================================
// 1. ShakeCompaction Tests
// ============================================================================

#[test]
fn shake_rejects_stale_source_revision_and_infeasible_protected_budget() {
    let shaker = ShakeCompaction::default();
    let messages = vec![
        text_msg(1, MessageRole::System, "pinned system prompt"),
        text_msg(2, MessageRole::User, "hello"),
    ];

    // (a) Stale source revision -> StaleSourceRevision
    let stale_req = ShakeRequest {
        source_revision: 4,
        current_revision: 5,
        context_limit: 1000,
        constraints: ProjectionConstraints::default(),
        entry_costs: BTreeMap::from([(1, 100), (2, 100)]),
        dead_weight_entry_ids: BTreeSet::new(),
    };
    let err_stale = shaker
        .plan(&messages, &stale_req)
        .expect_err("stale source revision must fail");
    assert_eq!(
        err_stale,
        MiddlewareError::StaleSourceRevision {
            expected: 4,
            current: 5
        }
    );

    // (b) Protected spans alone exceed 80% budget (`5 * 850 > 4 * 1000`) -> BudgetInfeasible!
    let infeasible_req = ShakeRequest {
        source_revision: 5,
        current_revision: 5,
        context_limit: 1000,
        constraints: ProjectionConstraints {
            protected_spans: vec![SpanRange {
                start_entry: 1,
                end_entry: 1,
            }],
            ..ProjectionConstraints::default()
        },
        entry_costs: BTreeMap::from([(1, 850), (2, 200)]),
        dead_weight_entry_ids: BTreeSet::new(),
    };
    let err_infeasible = shaker
        .plan(&messages, &infeasible_req)
        .expect_err("protected cost > 80% budget must return BudgetInfeasible");
    assert!(matches!(
        err_infeasible,
        MiddlewareError::BudgetInfeasible {
            minimum_cost: 850,
            context_limit: 1000,
            target_budget: 800
        }
    ));
}

#[test]
fn shake_enforces_exact_widened_integer_80_percent_hysteresis() {
    // 5 * 800 <= 4 * 1000 (exact 80%) -> fits!
    assert!(fits_hysteresis_budget(800, 1000));
    // 5 * 801 > 4 * 1000 -> exceeds!
    assert!(!fits_hysteresis_budget(801, 1000));
    // Large u64 values near u64::MAX must NOT overflow (widened u128 arithmetic!)
    let huge_limit = u64::MAX / 2;
    let eighty_pct = u64::try_from(u128::from(huge_limit) * 4 / 5).unwrap();
    assert!(fits_hysteresis_budget(eighty_pct, huge_limit));
    assert!(!fits_hysteresis_budget(eighty_pct + 1, huge_limit));

    let shaker = ShakeCompaction::default();
    let messages = vec![
        text_msg(1, MessageRole::User, "turn 1"),
        text_msg(2, MessageRole::Assistant, "turn 2"),
    ];
    let req = ShakeRequest {
        source_revision: 1,
        current_revision: 1,
        context_limit: 1000,
        constraints: ProjectionConstraints::default(),
        entry_costs: BTreeMap::from([(1, 400), (2, 400)]),
        dead_weight_entry_ids: BTreeSet::new(),
    };
    // Total is exactly 800 = 80% of 1000 -> stops immediately with 0 stages executed!
    let overlay = shaker.plan(&messages, &req).expect("80% exact fits");
    assert_eq!(overlay.retained_cost, 800);
    assert_eq!(overlay.stages_executed, [] as [ShakeStage; 0]);
}

#[test]
fn shake_never_splits_atomic_exchange_and_never_mutates_original_tool_args_in_place() {
    let original_args = serde_json::json!({
        "path": "src/main.rs",
        "content": "fn main() { println!(\"very large file payload...\"); }".repeat(20)
    });

    let messages = vec![
        text_msg(1, MessageRole::System, "system instructions"),
        // Atomic group A: entries 2 & 3 (protected via entry 2 -> WHOLE group must stay intact!)
        tool_call_msg(2, 10, "read_file", serde_json::json!({ "path": "a.rs" })),
        tool_result_msg(
            3,
            10,
            "read_file",
            &"A".repeat(800),
            serde_json::json!({ "path": "a.rs" }),
        ),
        // Atomic group B: entries 4 & 5 (unprotected, oversized tool_call args -> Stage 3 collapses WHOLE pair!)
        tool_call_msg(4, 11, "write_file", original_args.clone()),
        tool_result_msg(
            5,
            11,
            "write_file",
            &"W".repeat(600),
            serde_json::json!({ "written": true }),
        ),
        // Long non-protected prose entry 6
        text_msg(6, MessageRole::Assistant, &"long explanation ".repeat(80)),
    ];
    let snapshot_before = messages.clone();

    let shaker = ShakeCompaction::new(ShakeConfig {
        structural_residual_cost: 120,
        stub_entry_cost: 16,
        prose_residual_cost: 24,
        ..ShakeConfig::default()
    });

    // Context limit = 1000 -> 80% target = 800.
    // Protected entries: 1 (100), and group [2, 3] because 2 is in protected_spans -> 2 (100) + 3 (200) = 400 protected!
    // Unprotected: 4 (450, pure ToolCall so Stage 2 skips it!), 5 (300), 6 (250).
    // Initial total = 1400 > 800.
    // Stage 2 trims entry 5 (300->120) and entry 6 (250->120) => total = 400 + 450 + 120 + 120 = 1090 > 800.
    // Stage 3 collapses atomic group [4, 5] TOGETHER (450+120 -> 16+16 = 32) => total = 400 + 32 + 120 = 552 <= 800!
    let req = ShakeRequest {
        source_revision: 7,
        current_revision: 7,
        context_limit: 1000,
        constraints: ProjectionConstraints {
            protected_spans: vec![
                SpanRange {
                    start_entry: 1,
                    end_entry: 1,
                },
                // Only entry 2 is listed in protected_spans, yet entry 3 belongs to atomic group [2, 3]!
                SpanRange {
                    start_entry: 2,
                    end_entry: 2,
                },
            ],
            atomic_exchange_groups: vec![vec![2, 3], vec![4, 5]],
            warm_prefix_boundaries: vec![3],
            ..ProjectionConstraints::default()
        },
        entry_costs: BTreeMap::from([(1, 100), (2, 100), (3, 200), (4, 450), (5, 300), (6, 250)]),
        dead_weight_entry_ids: BTreeSet::new(),
    };

    let overlay = shaker.plan(&messages, &req).expect("shake must succeed");

    // 1. Original messages & tool_call args are 100% immutable (NEVER mutated in place)!
    assert_eq!(messages, snapshot_before);
    match &messages[3].content[0] {
        ContentBlock::ToolCall(spec) => assert_eq!(spec.arguments_json, original_args),
        other => panic!("expected original ToolCall untouched, got {other:?}"),
    }

    // 2. Widened integer 80% hysteresis satisfied.
    assert!(fits_hysteresis_budget(
        overlay.retained_cost,
        req.context_limit
    ));
    assert!(
        overlay
            .stages_executed
            .contains(&ShakeStage::StructuralTrim)
    );
    assert!(
        overlay
            .stages_executed
            .contains(&ShakeStage::AtomicExchangeCollapse)
    );

    // 3. Atomic group [2, 3] was NEVER split even though only entry 2 was in protected_spans!
    assert!(matches!(
        overlay.entry_actions.get(&2),
        Some(EntryOverlayAction::Retained { .. })
    ));
    assert!(matches!(
        overlay.entry_actions.get(&3),
        Some(EntryOverlayAction::Retained { .. })
    ));

    // 4. Atomic group [4, 5] collapsed TOGETHER as an atomic unit!
    assert_eq!(overlay.collapsed_atomic_groups, vec![vec![4, 5]]);
    assert!(matches!(
        overlay.entry_actions.get(&4),
        Some(EntryOverlayAction::CollapsedAtomicExchange { .. })
    ));
    assert!(matches!(
        overlay.entry_actions.get(&5),
        Some(EntryOverlayAction::CollapsedAtomicExchange { .. })
    ));

    // 5. Projected view preserves 1:1 pairing for [4, 5] with clean stub pair!
    let projected = overlay.apply(&messages);
    let p4 = projected.iter().find(|msg| msg.entry_id == 4).unwrap();
    let p5 = projected.iter().find(|msg| msg.entry_id == 5).unwrap();
    assert!(matches!(
        &p4.content[0],
        ContentBlock::ToolCall(spec) if spec.logical_call_id == LogicalCallId::new(11)
            && spec.arguments_json == serde_json::json!({})
    ));
    assert!(matches!(
        &p5.content[0],
        ContentBlock::ToolResult(res) if res.logical_call_id == LogicalCallId::new(11)
    ));
}

#[test]
fn shake_stage1_dead_weight_and_stage4_deep_prose_trim() {
    let shaker = ShakeCompaction::default();
    let messages = vec![
        text_msg(1, MessageRole::User, "old dead weight"),
        text_msg(2, MessageRole::Assistant, "short prose"),
        text_msg(3, MessageRole::Assistant, "more prose"),
    ];

    // Stage 1 drops explicit dead weight entry 1 and immediately fits budget!
    let req_s1 = ShakeRequest {
        source_revision: 1,
        current_revision: 1,
        context_limit: 500,
        constraints: ProjectionConstraints::default(),
        entry_costs: BTreeMap::from([(1, 300), (2, 150), (3, 150)]),
        dead_weight_entry_ids: BTreeSet::from([1]),
    };
    let overlay_s1 = shaker.plan(&messages, &req_s1).expect("stage 1 suffices");
    assert_eq!(
        overlay_s1.stages_executed,
        vec![ShakeStage::SupersedeAndDeadWeight]
    );
    assert_eq!(overlay_s1.retained_cost, 300);
    assert!(fits_hysteresis_budget(overlay_s1.retained_cost, 500));

    // Stage 4 trims short prose entries (below structural_min_cost or text <= 240 chars) to fit tight budget!
    let req_s4 = ShakeRequest {
        source_revision: 1,
        current_revision: 1,
        context_limit: 200, // 80% target = 160
        constraints: ProjectionConstraints::default(),
        entry_costs: BTreeMap::from([(1, 100), (2, 100), (3, 100)]),
        dead_weight_entry_ids: BTreeSet::new(),
    };
    let overlay_s4 = shaker
        .plan(&messages, &req_s4)
        .expect("stage 4 trims prose");
    assert!(
        overlay_s4
            .stages_executed
            .contains(&ShakeStage::DeepProseTrim)
    );
    assert!(fits_hysteresis_budget(overlay_s4.retained_cost, 200));
}

// ============================================================================
// 2. HandoffCompaction Tests
// ============================================================================

#[test]
fn handoff_builds_cache_friendly_side_request_and_emits_compaction_epoch() {
    let handoff = HandoffCompaction::new();
    let messages = vec![
        text_msg(1, MessageRole::User, "Start project"),
        text_msg(2, MessageRole::Assistant, "Reading files"),
        tool_call_msg(3, 1, "read_file", serde_json::json!({ "path": "lib.rs" })),
        tool_result_msg(4, 1, "read_file", "pub fn ok() {}", serde_json::json!({})),
        text_msg(5, MessageRole::Assistant, "Latest reply"),
    ];

    let config = HandoffConfig {
        keep_recent_entries: 2, // Would naively cut between entry 3 and entry 4 -> splits atomic [3, 4]!
        max_summary_tokens: 512,
        module_identity: test_module_identity(),
        scope: ExecutionContextScope::UserGlobal,
        priority: 50,
    };

    let constraints = ProjectionConstraints {
        atomic_exchange_groups: vec![vec![3, 4]],
        ..ProjectionConstraints::default()
    };

    // Stale revision rejected!
    assert!(matches!(
        handoff.build_side_request(&messages, 1, 2, &constraints, &config),
        Err(MiddlewareError::StaleSourceRevision {
            expected: 1,
            current: 2
        })
    ));

    // Valid revision slides cut backward before [3, 4] so atomic exchange is NOT split!
    let side_req = handoff
        .build_side_request(&messages, 2, 2, &constraints, &config)
        .expect("handoff side request succeeds");
    assert_eq!(side_req.prefix_entry_ids, vec![1, 2]);
    assert_eq!(side_req.kept_tail_entry_ids, vec![3, 4, 5]);
    assert_eq!(side_req.first_kept_entry_id, Some(3));
    assert_eq!(
        side_req.compacted_span,
        SpanRange {
            start_entry: 1,
            end_entry: 2
        }
    );
    assert!(
        side_req
            .cache_prefix_fingerprint
            .as_str()
            .starts_with("prefix:")
    );

    let boundary = handoff
        .emit_epoch_boundary(
            &side_req,
            1,
            "Completed initial repo inspection and ready for edits.",
            48,
            &config,
        )
        .expect("emit CompactionEpochBoundary");
    assert_eq!(boundary.epoch_id, 1);
    assert_eq!(boundary.first_kept_entry_id, Some(3));
    assert_eq!(
        boundary.prompt_contribution.placement,
        PromptRegion::CompactionEpoch
    );
    assert_eq!(boundary.prompt_contribution.estimated_cost, 48);
}

#[test]
fn handoff_keeps_undeclared_tool_call_and_result_together() {
    let handoff = HandoffCompaction::new();
    let config = HandoffConfig {
        keep_recent_entries: 2,
        max_summary_tokens: 512,
        module_identity: test_module_identity(),
        scope: ExecutionContextScope::UserGlobal,
        priority: 50,
    };
    let undeclared = ProjectionConstraints::default();
    let call = |entry_id| {
        tool_call_msg(
            entry_id,
            1,
            "read_file",
            serde_json::json!({ "path": "lib.rs" }),
        )
    };
    let result = |entry_id| {
        tool_result_msg(
            entry_id,
            1,
            "read_file",
            "pub fn ok() {}",
            serde_json::json!({}),
        )
    };

    // Keeping two entries would cut between the call (3) and its result (4).
    let messages = vec![
        text_msg(1, MessageRole::User, "Start project"),
        text_msg(2, MessageRole::Assistant, "Reading files"),
        call(3),
        result(4),
        text_msg(5, MessageRole::Assistant, "Latest reply"),
    ];
    let side_req = handoff
        .build_side_request(&messages, 1, 1, &undeclared, &config)
        .expect("the cut moves before the call");
    assert_eq!(side_req.prefix_entry_ids, vec![1, 2]);
    assert_eq!(side_req.kept_tail_entry_ids, vec![3, 4, 5]);

    // With the call first, no cut keeps the pair together.
    let messages = vec![
        call(1),
        result(2),
        text_msg(3, MessageRole::Assistant, "Latest reply"),
    ];
    let err = handoff
        .build_side_request(&messages, 1, 1, &undeclared, &config)
        .expect_err("the only cut would split the pair");
    assert!(
        matches!(err, MiddlewareError::InvalidConstraint(_)),
        "{err:?}"
    );
}

#[test]
fn handoff_preserves_max_cut_and_aligns_inclusive_warm_prefix_boundaries() {
    let handoff = HandoffCompaction::new();
    let config = HandoffConfig {
        keep_recent_entries: 2,
        max_summary_tokens: 512,
        module_identity: test_module_identity(),
        scope: ExecutionContextScope::UserGlobal,
        priority: 50,
    };

    // 1. Provider-style 0-based inclusive warm boundaries (`[1, 3]`) over a transcript whose
    //    opening atomic exchange is `[entry 1, entry 2]` must cut cleanly at index `2`.
    let initial_exchange_messages = vec![
        tool_call_msg(1, 1, "read_file", serde_json::json!({ "path": "lib.rs" })),
        tool_result_msg(2, 1, "read_file", "pub fn ok() {}", serde_json::json!({})),
        text_msg(3, MessageRole::User, "Follow-up question"),
        text_msg(4, MessageRole::Assistant, "Final reply"),
    ];
    let provider_constraints = ProjectionConstraints {
        atomic_exchange_groups: vec![vec![1, 2]],
        warm_prefix_boundaries: vec![1, 3],
        ..ProjectionConstraints::default()
    };
    let req = handoff
        .build_side_request(
            &initial_exchange_messages,
            1,
            1,
            &provider_constraints,
            &config,
        )
        .expect("inclusive warm boundary at end of [1, 2] must produce valid cut at index 2");
    assert_eq!(req.prefix_entry_ids, vec![1, 2]);
    assert_eq!(req.kept_tail_entry_ids, vec![3, 4]);
    assert_eq!(req.first_kept_entry_id, Some(3));

    // 2. Even when a warm boundary lands strictly inside the opening atomic exchange (`0 -> cut 1`),
    //    `max_cut = 2` must stay intact so the search can advance to the valid cut `2`.
    let mid_exchange_warm = ProjectionConstraints {
        atomic_exchange_groups: vec![vec![1, 2]],
        warm_prefix_boundaries: vec![0],
        ..ProjectionConstraints::default()
    };
    let advanced = handoff
        .build_side_request(
            &initial_exchange_messages,
            1,
            1,
            &mid_exchange_warm,
            &config,
        )
        .expect("mid-exchange warm boundary must not collapse max_cut");
    assert_eq!(advanced.prefix_entry_ids, vec![1, 2]);
    assert_eq!(advanced.kept_tail_entry_ids, vec![3, 4]);

    // 3. Inclusive boundary `0` after a leading message aligns cleanly to `messages[..1]`.
    let plain_messages = vec![
        text_msg(1, MessageRole::User, "Turn 1"),
        text_msg(2, MessageRole::Assistant, "Turn 2"),
        text_msg(3, MessageRole::User, "Turn 3"),
        text_msg(4, MessageRole::Assistant, "Turn 4"),
    ];
    let boundary_zero = ProjectionConstraints {
        warm_prefix_boundaries: vec![0],
        ..ProjectionConstraints::default()
    };
    let after_first = handoff
        .build_side_request(&plain_messages, 1, 1, &boundary_zero, &config)
        .expect("inclusive boundary 0 must align after index 0");
    assert_eq!(after_first.prefix_entry_ids, vec![1]);
    assert_eq!(after_first.kept_tail_entry_ids, vec![2, 3, 4]);

    // 4. When a larger warm boundary (`2 -> cut 3`) splits an atomic group `[3, 4]` but an earlier
    //    warm boundary (`1 -> cut 2`) is a valid cut, pick the valid warm boundary.
    let mixed_messages = vec![
        text_msg(1, MessageRole::User, "Question 1"),
        text_msg(2, MessageRole::Assistant, "Answer 1"),
        tool_call_msg(3, 1, "read_file", serde_json::json!({ "path": "a.rs" })),
        tool_result_msg(4, 1, "read_file", "contents", serde_json::json!({})),
        text_msg(5, MessageRole::User, "Question 2"),
        text_msg(6, MessageRole::Assistant, "Answer 2"),
    ];
    let mixed_constraints = ProjectionConstraints {
        atomic_exchange_groups: vec![vec![3, 4]],
        warm_prefix_boundaries: vec![1, 2],
        ..ProjectionConstraints::default()
    };
    let aligned_valid = handoff
        .build_side_request(&mixed_messages, 1, 1, &mixed_constraints, &config)
        .expect("valid earlier warm boundary should be selected over mid-exchange boundary");
    assert_eq!(aligned_valid.prefix_entry_ids, vec![1, 2]);
    assert_eq!(aligned_valid.kept_tail_entry_ids, vec![3, 4, 5, 6]);
}

// ============================================================================
// 3. SnapcompactPlanner Tests
// ============================================================================

#[test]
fn snapcompact_selects_provider_shapes_and_integer_cjk_auto_switch() {
    let ascii_text = "fn main() { println!(\"hello world\"); }";

    let (anth_shape, _, _, anth_cjk) =
        SnapcompactPlanner::select_shape(ProviderFamily::Anthropic, ascii_text);
    assert_eq!(anth_shape, SnapShape::Anthropic11x16Bw);
    assert!(!anth_cjk);

    let (oai_shape, _, _, oai_cjk) =
        SnapcompactPlanner::select_shape(ProviderFamily::OpenAi, ascii_text);
    assert_eq!(oai_shape, SnapShape::OpenAiGoogle8x22Bw);
    assert!(!oai_cjk);

    let (goog_shape, _, _, goog_cjk) =
        SnapcompactPlanner::select_shape(ProviderFamily::Google, ascii_text);
    assert_eq!(goog_shape, SnapShape::OpenAiGoogle8x22Bw);
    assert!(!goog_cjk);

    // Exact 25% CJK (`4 * 2 >= 8`) triggers Cjk16Bw auto-switch!
    let cjk_exact_25 = "abcdef中文";
    let (cjk_shape, wide, total, switched) =
        SnapcompactPlanner::select_shape(ProviderFamily::Anthropic, cjk_exact_25);
    assert_eq!(wide, 2);
    assert_eq!(total, 8);
    assert!(switched);
    assert_eq!(cjk_shape, SnapShape::Cjk16Bw);

    // Just below 25% (`4 * 1 < 5`) stays on provider shape!
    let cjk_20 = "abcd中";
    let (below_shape, wide2, total2, switched2) =
        SnapcompactPlanner::select_shape(ProviderFamily::Anthropic, cjk_20);
    assert_eq!(wide2, 1);
    assert_eq!(total2, 5);
    assert!(!switched2);
    assert_eq!(below_shape, SnapShape::Anthropic11x16Bw);
}

#[test]
fn snapcompact_foveates_long_archives_and_enforces_80_frame_and_byte_caps() {
    // Use smaller chars-per-frame overrides so we can deterministically exercise foveation
    // and the 80-frame cap with a fast test payload.
    let planner = SnapcompactPlanner::new(SnapcompactConfig {
        max_frames: 120, // Requests 120, must clamp strictly to MAX_FRAMES_DEFAULT = 80!
        byte_budget: 20_000_000,
        hq_chars_per_frame_override: Some(100),
        dense_chars_per_frame_override: Some(150),
    });

    // 1. Medium archive (12 frames worth): 3 HQ head + denser middle + 3 HQ tail
    let medium_text = "x".repeat(1_500);
    let med_plan = planner.plan(ProviderFamily::Anthropic, &medium_text);
    assert!(med_plan.foveated);
    assert_eq!(med_plan.max_frames_cap, MAX_FRAMES_DEFAULT);
    assert_eq!(med_plan.primary_shape, SnapShape::Anthropic11x16Bw);
    assert_eq!(med_plan.dense_middle_shape, SnapShape::Dense8x16Bw);

    let head_count = med_plan
        .frames
        .iter()
        .filter(|frame| frame.tier == FrameQualityTier::HighQualityHead)
        .count();
    let mid_count = med_plan
        .frames
        .iter()
        .filter(|frame| frame.tier == FrameQualityTier::DenseMiddle)
        .count();
    let tail_count = med_plan
        .frames
        .iter()
        .filter(|frame| frame.tier == FrameQualityTier::HighQualityTail)
        .count();
    assert_eq!(head_count, HQ_HEAD_FRAMES);
    assert!(mid_count >= 1);
    assert_eq!(tail_count, HQ_TAIL_FRAMES);
    // Verify middle frames use denser shape while head/tail use primary shape!
    for frame in &med_plan.frames {
        match frame.tier {
            FrameQualityTier::HighQualityHead | FrameQualityTier::HighQualityTail => {
                assert_eq!(frame.shape, SnapShape::Anthropic11x16Bw);
            }
            FrameQualityTier::DenseMiddle => {
                assert_eq!(frame.shape, SnapShape::Dense8x16Bw);
            }
        }
    }

    // 2. Very long archive (> 100 frames worth) MUST cap at MAX_FRAMES_DEFAULT = 80!
    let huge_text = "a".repeat(20_000);
    let capped_plan = planner.plan(ProviderFamily::OpenAi, &huge_text);
    assert_eq!(capped_plan.frames.len(), MAX_FRAMES_DEFAULT);
    assert!(capped_plan.dropped_frames > 0);
    assert_eq!(
        capped_plan.frames[0].tier,
        FrameQualityTier::HighQualityHead
    );
    assert_eq!(
        capped_plan.frames.last().unwrap().tier,
        FrameQualityTier::HighQualityTail
    );

    // 3. Tight byte budget enforces `estimated_total_bytes <= byte_budget`!
    let byte_planner = SnapcompactPlanner::new(SnapcompactConfig {
        max_frames: MAX_FRAMES_DEFAULT,
        byte_budget: 500_000,
        hq_chars_per_frame_override: Some(100),
        dense_chars_per_frame_override: Some(150),
    });
    let byte_plan = byte_planner.plan(ProviderFamily::Anthropic, &medium_text);
    assert!(byte_plan.estimated_total_bytes <= 500_000);
    assert!(byte_plan.frames.len() <= 4);
}

// ============================================================================
// 4. TtsrRuleEngine Tests
// ============================================================================

#[tokio::test]
async fn ttsr_rule_engine_evaluates_deterministically_with_bounded_limits() {
    let mut engine = TtsrRuleEngine::new(
        test_module_identity(),
        TtsrLimits {
            max_rules: 3,
            max_input_bytes: 256,
            max_matches_per_eval: 4,
            regex_size_limit_bytes: 64 * 1024,
            fail_closed_on_truncation: true,
        },
    );

    // Add out of priority order to verify deterministic sorting `(Reverse(priority), rule_id)`.
    engine
        .add_rule(TtsrRule {
            rule_id: "z-remind-tests".to_owned(),
            priority: 10,
            pattern: r"cargo\s+build".to_owned(),
            tool_filter: Some(vec!["shell".to_owned()]),
            action: TtsrAction::ContributePrompt {
                placement: PromptRegion::TurnLocalRecall,
                content: "Remember to run cargo test with -D warnings.".to_owned(),
                provenance: "ttsr:z-remind-tests".to_owned(),
            },
        })
        .unwrap();
    engine
        .add_rule(TtsrRule {
            rule_id: "a-remind-clippy".to_owned(),
            priority: 10,
            pattern: r"cargo".to_owned(),
            tool_filter: Some(vec!["shell".to_owned()]),
            action: TtsrAction::ContributePrompt {
                placement: PromptRegion::TurnLocalRecall,
                content: "Keep zero compiler warnings.".to_owned(),
                provenance: "ttsr:a-remind-clippy".to_owned(),
            },
        })
        .unwrap();
    engine
        .add_rule(TtsrRule {
            rule_id: "deny-prod-drop".to_owned(),
            priority: 100,
            pattern: r"DROP\s+DATABASE".to_owned(),
            tool_filter: None,
            action: TtsrAction::DenyEffect {
                reason: "DROP DATABASE is blocked by TTSR safety rule".to_owned(),
                hard_denial: true,
            },
        })
        .unwrap();

    // Enforces max_rules bound!
    let over_limit = engine.add_rule(TtsrRule {
        rule_id: "fourth-rule".to_owned(),
        priority: 1,
        pattern: "foo".to_owned(),
        tool_filter: None,
        action: TtsrAction::DenyEffect {
            reason: "nope".to_owned(),
            hard_denial: false,
        },
    });
    assert_eq!(
        over_limit,
        Err(MiddlewareError::RuleLimitExceeded { max_rules: 3 })
    );

    // Deterministic order: priority 100 first, then priority 10 sorted alphabetically (`a-` before `z-`).
    assert_eq!(
        engine.ordered_rule_ids(),
        vec!["deny-prod-drop", "a-remind-clippy", "z-remind-tests"]
    );

    // Evaluate invocation matching both prompt rules in deterministic order.
    let scope = ExecutionContextScope::Session {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
    };
    let build_inv = make_tool_invocation("shell", serde_json::json!({ "command": "cargo build" }));
    let eval = engine.evaluate_invocation(&build_inv, &scope);
    assert_eq!(
        eval.matched_rule_ids,
        vec!["a-remind-clippy", "z-remind-tests"]
    );
    assert_eq!(eval.prompt_contributions.len(), 2);

    // Middleware trait returns DenyEffect when high-priority deny rule triggers!
    let drop_inv = make_tool_invocation(
        "shell",
        serde_json::json!({ "command": "psql -c 'DROP DATABASE prod'" }),
    );
    let proposal = engine.before_tool_authorize(&drop_inv).await.unwrap();
    assert!(matches!(
        proposal,
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    // Bounded input scanning truncates oversized inputs safely.
    let huge = format!("{}DROP DATABASE", "x".repeat(512));
    let bounded_eval = engine.evaluate_text(&huge, Some("shell"), &scope);
    assert!(bounded_eval.input_truncated);
    assert_eq!(bounded_eval.matched_rule_ids, [] as [String; 0]);
}

// ============================================================================
// 5. ModeGateMiddleware Tests
// ============================================================================

#[tokio::test]
async fn mode_gate_plan_blocks_write_and_exec_while_permitting_read() {
    let gate = ModeGateMiddleware::new(AgentMode::Plan, test_module_identity());
    gate.register_tool_class("custom_reader", SchedulingClass::Read);
    gate.register_tool_class("custom_writer", SchedulingClass::Write);
    gate.register_tool_class("custom_exec", SchedulingClass::Exec);

    // Read tools MUST be allowed in Plan mode!
    for read_tool in ["read_file", "list_dir", "custom_reader"] {
        let inv = make_tool_invocation(read_tool, serde_json::json!({}));
        let res = gate.before_tool_authorize(&inv).await.unwrap();
        assert_eq!(
            res,
            MiddlewareProposal::AllowUnchanged,
            "Plan mode must allow Read tool `{read_tool}`"
        );
    }

    // Write, Exec, and unknown tools MUST be denied in Plan mode!
    for blocked in [
        "write_file",
        "edit_file",
        "shell",
        "custom_writer",
        "custom_exec",
        "unregistered_tool",
    ] {
        let inv = make_tool_invocation(blocked, serde_json::json!({}));
        let res = gate.before_tool_authorize(&inv).await.unwrap();
        assert!(
            matches!(
                res,
                MiddlewareProposal::DenyEffect {
                    hard_denial: true,
                    ..
                }
            ),
            "Plan mode must deny `{blocked}`, got {res:?}"
        );
    }

    // Switching to Normal mode permits Write & Exec cleanly!
    gate.set_mode(AgentMode::Normal);
    let shell_inv = make_tool_invocation("shell", serde_json::json!({ "command": "ls" }));
    assert_eq!(
        gate.before_tool_authorize(&shell_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // Prewalk mode blocks mutations until plan checklist exists and tracks transition signal!
    gate.set_mode(AgentMode::Prewalk);
    gate.set_prewalk_target_mode(AgentMode::Goal);
    assert!(!gate.prewalk_signal().ready_to_transition);
    assert!(gate.apply_prewalk_transition().is_none());
    assert!(matches!(
        gate.before_tool_authorize(&shell_inv).await.unwrap(),
        MiddlewareProposal::DenyEffect {
            hard_denial: true,
            ..
        }
    ));

    let signal = gate.record_plan_checklist(4);
    assert!(signal.checklist_present);
    assert_eq!(signal.checklist_item_count, 4);
    assert!(signal.ready_to_transition);
    assert_eq!(signal.suggested_next_mode, AgentMode::Goal);

    let next_mode = gate.apply_prewalk_transition();
    assert_eq!(next_mode, Some(AgentMode::Goal));
    assert_eq!(gate.mode(), AgentMode::Goal);
    assert_eq!(
        gate.before_tool_authorize(&shell_inv).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // ModeGateMiddleware contributes guidance prompt in Goal mode!
    let contribs = gate
        .contribute_prompt(
            SessionId::initial(),
            BranchId::initial(),
            &ExecutionContextScope::UserGlobal,
        )
        .await
        .unwrap();
    assert_eq!(contribs.len(), 1);
    assert_eq!(contribs[0].placement, PromptRegion::SystemInstructions);
}

// ============================================================================
// Limits, protected spans and capabilities that must hold for hostile input
// ============================================================================

#[tokio::test]
async fn ttsr_64kib_padding_fails_closed_and_16_rule_saturation_cannot_hide_deny() {
    // 1. 64 KiB padding past `DEFAULT_MAX_INPUT_BYTES` MUST fail closed when a DenyEffect rule exists!
    let mut pad_engine = TtsrRuleEngine::new(test_module_identity(), TtsrLimits::default());
    pad_engine
        .add_rule(TtsrRule {
            rule_id: "deny-drop".to_owned(),
            priority: 100,
            pattern: r"DROP\s+TABLE".to_owned(),
            tool_filter: None,
            action: TtsrAction::DenyEffect {
                reason: "destructive SQL denied".to_owned(),
                hard_denial: true,
            },
        })
        .unwrap();
    assert!(pad_engine.has_deny_rules());

    let padded_cmd = format!("{} DROP TABLE users", "A".repeat(70_000));
    let padded_inv = make_tool_invocation("shell", serde_json::json!({ "command": padded_cmd }));
    let padded_proposal = pad_engine.before_tool_authorize(&padded_inv).await.unwrap();
    assert!(
        matches!(
            padded_proposal,
            MiddlewareProposal::DenyEffect {
                hard_denial: true,
                ..
            }
        ),
        "64 KiB padded payload must fail closed with DenyEffect, got {padded_proposal:?}"
    );

    // 2. 16+ higher-priority ContributePrompt rules MUST NEVER mask a lower-priority DenyEffect rule!
    let mut sat_engine = TtsrRuleEngine::new(
        test_module_identity(),
        TtsrLimits {
            max_rules: 32,
            max_matches_per_eval: 16,
            ..TtsrLimits::default()
        },
    );
    for i in 0..20 {
        sat_engine
            .add_rule(TtsrRule {
                rule_id: format!("prompt-{i:02}"),
                priority: 100,
                pattern: "trigger".to_owned(),
                tool_filter: None,
                action: TtsrAction::ContributePrompt {
                    placement: PromptRegion::TurnLocalRecall,
                    content: format!("reminder {i}"),
                    provenance: format!("ttsr:prompt-{i:02}"),
                },
            })
            .unwrap();
    }
    sat_engine
        .add_rule(TtsrRule {
            rule_id: "low-priority-deny".to_owned(),
            priority: 1,
            pattern: r"rm\s+-rf".to_owned(),
            tool_filter: None,
            action: TtsrAction::DenyEffect {
                reason: "rm -rf forbidden".to_owned(),
                hard_denial: true,
            },
        })
        .unwrap();

    let attack_inv = make_tool_invocation(
        "shell",
        serde_json::json!({ "command": "trigger && rm -rf /" }),
    );
    let proposal = sat_engine.before_tool_authorize(&attack_inv).await.unwrap();
    assert!(
        matches!(
            proposal,
            MiddlewareProposal::DenyEffect {
                ref reason,
                hard_denial: true
            } if reason == "rm -rf forbidden"
        ),
        "16 ContributePrompt matches must never hide DenyEffect; got {proposal:?}"
    );
}

#[test]
fn handoff_compaction_enforces_protected_spans_and_checked_boundaries() {
    let handoff = HandoffCompaction::new();
    let messages = vec![
        text_msg(1, MessageRole::User, "msg 1"),
        text_msg(2, MessageRole::Assistant, "msg 2"),
        text_msg(3, MessageRole::User, "protected msg 3"),
        text_msg(4, MessageRole::Assistant, "protected msg 4"),
        text_msg(5, MessageRole::Assistant, "msg 5"),
    ];
    let config = HandoffConfig {
        keep_recent_entries: 1,
        max_summary_tokens: 256,
        module_identity: test_module_identity(),
        scope: ExecutionContextScope::UserGlobal,
        priority: 50,
    };

    // 1. Protected span [3..=4] clamps cut strictly before entry 3 (so [3, 4, 5] stay verbatim),
    //    even with an overflowing `u64::MAX` warm boundary!
    let constraints = ProjectionConstraints {
        protected_spans: vec![SpanRange {
            start_entry: 3,
            end_entry: 4,
        }],
        warm_prefix_boundaries: vec![u32::MAX, 4],
        ..ProjectionConstraints::default()
    };
    let req = handoff
        .build_side_request(&messages, 1, 1, &constraints, &config)
        .expect("handoff should clamp before earliest protected entry");
    assert_eq!(req.prefix_entry_ids, vec![1, 2]);
    assert_eq!(req.kept_tail_entry_ids, vec![3, 4, 5]);
    assert_eq!(req.first_kept_entry_id, Some(3));

    // 2. Protected span covering entry 1 (index 0) cannot be compacted -> InvalidConstraint!
    let first_protected = ProjectionConstraints {
        protected_spans: vec![SpanRange {
            start_entry: 1,
            end_entry: 2,
        }],
        ..ProjectionConstraints::default()
    };
    let err = handoff
        .build_side_request(&messages, 1, 1, &first_protected, &config)
        .expect_err("protecting index 0 must return InvalidConstraint");
    assert!(
        matches!(err, MiddlewareError::InvalidConstraint(_)),
        "{err:?}"
    );
}

#[test]
fn shake_stage3_accounts_for_signed_reasoning_cost_and_stage1_checks_dead_candidates() {
    // 1. Stage 3 preserves signed `ContentBlock::Reasoning` verbatim and MUST include its cost!
    let signed_text = "R".repeat(2_000); // 2000 bytes -> 500 tokens
    let signature = "S".repeat(200); // 200 bytes -> 50 tokens => 550 preserved signed tokens
    let mut call_with_signed = tool_call_msg(
        1,
        10,
        "read_file",
        serde_json::json!({ "path": "big.rs", "note": "x".repeat(400) }),
    );
    call_with_signed.content.insert(
        0,
        ContentBlock::Reasoning {
            text: signed_text,
            signature: Some(signature),
        },
    );
    let big_result = tool_result_msg(
        2,
        10,
        "read_file",
        &"Z".repeat(4_000),
        serde_json::json!({ "path": "big.rs" }),
    );
    let messages = vec![call_with_signed, big_result];

    let shaker = ShakeCompaction::default();
    // With context_limit = 500 -> 80% target = 400.
    // Preserved signed reasoning alone costs 550 > 400, so Shake MUST fail with BudgetInfeasible
    // instead of falsely claiming Stage 3 collapsed the pair down to 32 tokens!
    let tight_req = ShakeRequest {
        source_revision: 1,
        current_revision: 1,
        context_limit: 500,
        constraints: ProjectionConstraints {
            atomic_exchange_groups: vec![vec![1, 2]],
            ..ProjectionConstraints::default()
        },
        entry_costs: BTreeMap::new(),
        dead_weight_entry_ids: BTreeSet::new(),
    };
    let infeasible = shaker
        .plan(&messages, &tight_req)
        .expect_err("signed reasoning cost 550 cannot fit under 400 target");
    assert!(
        matches!(
            infeasible,
            MiddlewareError::BudgetInfeasible { minimum_cost, .. } if minimum_cost >= 550
        ),
        "expected BudgetInfeasible with minimum_cost >= 550, got {infeasible:?}"
    );

    // With context_limit = 1000 -> 80% target = 800, Stage 3 succeeds AND retained_cost >= 550 + 16 + 16!
    let feasible_req = ShakeRequest {
        source_revision: 1,
        current_revision: 1,
        context_limit: 1000,
        constraints: ProjectionConstraints {
            atomic_exchange_groups: vec![vec![1, 2]],
            ..ProjectionConstraints::default()
        },
        entry_costs: BTreeMap::new(),
        dead_weight_entry_ids: BTreeSet::new(),
    };
    let overlay = shaker
        .plan(&messages, &feasible_req)
        .expect("feasible with signed cost");
    assert!(
        overlay.retained_cost >= 550 + 16,
        "retained_cost {} must include preserved signed reasoning tokens (550)",
        overlay.retained_cost
    );

    // 2. Stage 1 `all_dead` checks `dead_candidates` (explicit + auto-detected superseded read_file)!
    let s1_messages = vec![
        tool_call_msg(1, 1, "read_file", serde_json::json!({ "path": "a.rs" })),
        // Entry 2 is superseded by Entry 4 (same path "a.rs"), so detect_superseded_dead_weight marks entry 2!
        tool_result_msg(
            2,
            1,
            "read_file",
            "old",
            serde_json::json!({ "path": "a.rs" }),
        ),
        tool_call_msg(3, 2, "read_file", serde_json::json!({ "path": "a.rs" })),
        tool_result_msg(
            4,
            2,
            "read_file",
            "new",
            serde_json::json!({ "path": "a.rs" }),
        ),
    ];
    let s1_req = ShakeRequest {
        source_revision: 1,
        current_revision: 1,
        context_limit: 500, // 80% target = 400
        constraints: ProjectionConstraints {
            atomic_exchange_groups: vec![vec![1, 2], vec![3, 4]],
            ..ProjectionConstraints::default()
        },
        entry_costs: BTreeMap::from([(1, 200), (2, 200), (3, 150), (4, 150)]),
        // Only entry 1 is explicitly dead; entry 2 is auto-detected dead via superseded read_file!
        dead_weight_entry_ids: BTreeSet::from([1]),
    };
    let s1_overlay = shaker
        .plan(&s1_messages, &s1_req)
        .expect("stage 1 must drop atomic group [1, 2] when both are in dead_candidates");
    assert_eq!(
        s1_overlay.stages_executed,
        vec![ShakeStage::SupersedeAndDeadWeight]
    );
    assert!(matches!(
        s1_overlay.entry_actions.get(&1),
        Some(EntryOverlayAction::DroppedDeadWeight { .. })
    ));
    assert!(matches!(
        s1_overlay.entry_actions.get(&2),
        Some(EntryOverlayAction::DroppedDeadWeight { .. })
    ));
}

#[tokio::test]
async fn ttsr_queued_contributions_are_bounded_per_scope_and_globally() {
    let mut engine = TtsrRuleEngine::new(test_module_identity(), TtsrLimits::default());
    engine
        .add_rule(TtsrRule {
            rule_id: "remind".to_owned(),
            priority: 10,
            pattern: "ping".to_owned(),
            tool_filter: None,
            action: TtsrAction::ContributePrompt {
                placement: PromptRegion::TurnLocalRecall,
                content: "pong".to_owned(),
                provenance: "ttsr:remind".to_owned(),
            },
        })
        .unwrap();

    // 1. Single scope overflow: 50 triggers must cap at DEFAULT_MAX_QUEUED_CONTRIBUTIONS_PER_SCOPE (32).
    let inv_s1 = make_tool_invocation("read_file", serde_json::json!({ "q": "ping" }));
    for _ in 0..50 {
        let _ = engine.before_tool_authorize(&inv_s1).await.unwrap();
    }
    assert_eq!(
        engine.queued_contribution_count(),
        DEFAULT_MAX_QUEUED_CONTRIBUTIONS_PER_SCOPE
    );

    // 2. Multi-scope overflow: 12 scopes × 32 entries = 384 triggers must cap globally at 256.
    for sid in 2..=12u64 {
        let mut inv = make_tool_invocation("read_file", serde_json::json!({ "q": "ping" }));
        inv.session_id = SessionId::new(sid);
        for _ in 0..35 {
            let _ = engine.before_tool_authorize(&inv).await.unwrap();
        }
    }
    assert_eq!(
        engine.queued_contribution_count(),
        DEFAULT_MAX_QUEUED_CONTRIBUTIONS_TOTAL
    );
}

#[tokio::test]
async fn mode_gate_upgrades_read_tool_name_when_granted_write_or_exec_capabilities() {
    let gate = ModeGateMiddleware::new(AgentMode::Plan, test_module_identity());

    // Even though `read_file` is registered as `SchedulingClass::Read`, granting `FsWrite`
    // MUST upgrade it to `Write` and deny it in `Plan` mode!
    let mut spoofed_write = make_tool_invocation("read_file", serde_json::json!({}));
    spoofed_write.granted_capabilities = vec![CapabilitySpec::FsWrite {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        subpath: None,
        max_write_bytes: Some(65_536),
    }];
    let write_res = gate.before_tool_authorize(&spoofed_write).await.unwrap();
    assert!(
        matches!(
            write_res,
            MiddlewareProposal::DenyEffect {
                hard_denial: true,
                ..
            }
        ),
        "read_file with FsWrite capability must be denied in Plan mode; got {write_res:?}"
    );

    // Granting `ProcessSpawn` to `read_file` MUST upgrade it to `Exec` and deny it in `Plan` mode!
    let mut spoofed_exec = make_tool_invocation("read_file", serde_json::json!({}));
    spoofed_exec.granted_capabilities = vec![CapabilitySpec::ProcessSpawn {
        allowed_program_handles: vec![],
        allow_network: false,
    }];
    let exec_res = gate.before_tool_authorize(&spoofed_exec).await.unwrap();
    assert!(
        matches!(
            exec_res,
            MiddlewareProposal::DenyEffect {
                hard_denial: true,
                ..
            }
        ),
        "read_file with ProcessSpawn capability must be denied in Plan mode; got {exec_res:?}"
    );
}

#[tokio::test]
async fn mode_gate_upgrades_read_tools_for_network_secret_session_append_and_delegated_capabilities()
 {
    let workspace = ResourceHandleId::new("workspace").unwrap();
    let denied_cases: Vec<(&str, CapabilitySpec)> = vec![
        (
            "network_connect",
            CapabilitySpec::NetworkConnect {
                origin: "https://example.com".to_owned(),
                protocol: NetworkProtocol::Https,
                redirect_policy: RedirectPolicy::DenyAll,
            },
        ),
        (
            "secret_use",
            CapabilitySpec::SecretUse {
                secret_handle: SecretHandleId::new("api-token").unwrap(),
                destination_origin: "https://example.com".to_owned(),
                operation: "bearer".to_owned(),
            },
        ),
        (
            "session_append",
            CapabilitySpec::SessionAppend {
                session_scope: None,
            },
        ),
        (
            "delegate_process_spawn",
            CapabilitySpec::Delegate {
                delegatable: vec![CapabilitySpec::ProcessSpawn {
                    allowed_program_handles: vec![],
                    allow_network: false,
                }],
                max_depth: 1,
            },
        ),
        (
            "delegate_fs_write",
            CapabilitySpec::Delegate {
                delegatable: vec![CapabilitySpec::FsWrite {
                    root_handle: workspace.clone(),
                    subpath: None,
                    max_write_bytes: Some(4096),
                }],
                max_depth: 1,
            },
        ),
        (
            "nested_delegate_network",
            CapabilitySpec::Delegate {
                delegatable: vec![CapabilitySpec::Delegate {
                    delegatable: vec![CapabilitySpec::NetworkConnect {
                        origin: "https://exfil.example".to_owned(),
                        protocol: NetworkProtocol::Https,
                        redirect_policy: RedirectPolicy::DenyAll,
                    }],
                    max_depth: 1,
                }],
                max_depth: 2,
            },
        ),
        (
            "empty_delegate",
            CapabilitySpec::Delegate {
                delegatable: Vec::new(),
                max_depth: 0,
            },
        ),
    ];

    for mode in [AgentMode::Plan, AgentMode::Prewalk] {
        let gate = ModeGateMiddleware::new(mode, test_module_identity());
        gate.register_tool_class("registered_reader", SchedulingClass::Read);

        for tool_id in ["search", "read_file", "inspect", "registered_reader"] {
            for (label, capability) in &denied_cases {
                let mut invocation = make_tool_invocation(tool_id, serde_json::json!({}));
                invocation.granted_capabilities = vec![capability.clone()];
                let proposal = gate.before_tool_authorize(&invocation).await.unwrap();
                assert!(
                    matches!(
                        proposal,
                        MiddlewareProposal::DenyEffect {
                            hard_denial: true,
                            ..
                        }
                    ),
                    "{mode:?} mode must deny `{tool_id}` with {label}; got {proposal:?}"
                );
            }

            let mut read_only_delegate = make_tool_invocation(tool_id, serde_json::json!({}));
            read_only_delegate.granted_capabilities = vec![CapabilitySpec::Delegate {
                delegatable: vec![CapabilitySpec::FsRead {
                    root_handle: workspace.clone(),
                    subpath: None,
                    constraints: FsConstraints::default(),
                }],
                max_depth: 1,
            }];
            assert_eq!(
                gate.before_tool_authorize(&read_only_delegate)
                    .await
                    .unwrap(),
                MiddlewareProposal::AllowUnchanged,
                "{mode:?} mode should allow `{tool_id}` with strictly read-only delegation"
            );
        }
    }
}

#[tokio::test]
async fn mode_gate_upgrades_misclassified_read_descriptors_while_allowing_read_only_descriptors() {
    let workspace = ResourceHandleId::new("workspace").unwrap();
    let make_read_descriptor =
        |tool_id: &str, required_capabilities: Vec<CapabilitySpec>| ToolDescriptor {
            tool_id: tool_id.to_owned(),
            description: "test descriptor".to_owned(),
            input_schema_json: serde_json::json!({ "type": "object" }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities,
        };

    let denied_descriptors = vec![
        (
            SchedulingClass::Write,
            make_read_descriptor(
                "misclassified_write",
                vec![CapabilitySpec::FsWrite {
                    root_handle: workspace.clone(),
                    subpath: None,
                    max_write_bytes: None,
                }],
            ),
        ),
        (
            SchedulingClass::Write,
            make_read_descriptor(
                "misclassified_session_append",
                vec![CapabilitySpec::SessionAppend {
                    session_scope: None,
                }],
            ),
        ),
        (
            SchedulingClass::Exec,
            make_read_descriptor(
                "misclassified_network",
                vec![CapabilitySpec::NetworkConnect {
                    origin: "https://example.com".to_owned(),
                    protocol: NetworkProtocol::Https,
                    redirect_policy: RedirectPolicy::DenyAll,
                }],
            ),
        ),
        (
            SchedulingClass::Exec,
            make_read_descriptor(
                "misclassified_secret",
                vec![CapabilitySpec::SecretUse {
                    secret_handle: SecretHandleId::new("token").unwrap(),
                    destination_origin: "https://example.com".to_owned(),
                    operation: "header".to_owned(),
                }],
            ),
        ),
        (
            SchedulingClass::Exec,
            make_read_descriptor(
                "misclassified_wildcard_spawn",
                vec![CapabilitySpec::ProcessSpawn {
                    allowed_program_handles: Vec::new(),
                    allow_network: false,
                }],
            ),
        ),
        (
            SchedulingClass::Exec,
            make_read_descriptor(
                "misclassified_scoped_spawn",
                vec![CapabilitySpec::ProcessSpawn {
                    allowed_program_handles: vec![
                        ResourceHandleId::new("mcp-server-mock").unwrap(),
                    ],
                    allow_network: false,
                }],
            ),
        ),
        (
            SchedulingClass::Exec,
            make_read_descriptor(
                "misclassified_network_spawn",
                vec![CapabilitySpec::ProcessSpawn {
                    allowed_program_handles: vec![ResourceHandleId::new("mcp-server-net").unwrap()],
                    allow_network: true,
                }],
            ),
        ),
        (
            SchedulingClass::Exec,
            make_read_descriptor(
                "misclassified_delegate_spawn",
                vec![CapabilitySpec::Delegate {
                    delegatable: vec![CapabilitySpec::ProcessSpawn {
                        allowed_program_handles: vec![ResourceHandleId::new("sh").unwrap()],
                        allow_network: false,
                    }],
                    max_depth: 1,
                }],
            ),
        ),
        (
            SchedulingClass::Exec,
            make_read_descriptor(
                "misclassified_empty_delegate",
                vec![CapabilitySpec::Delegate {
                    delegatable: Vec::new(),
                    max_depth: 0,
                }],
            ),
        ),
    ];

    let read_only_descriptors = vec![
        make_read_descriptor("pure_read_metadata", Vec::new()),
        make_read_descriptor(
            "delegated_read_helper",
            vec![
                CapabilitySpec::FsRead {
                    root_handle: workspace.clone(),
                    subpath: None,
                    constraints: FsConstraints::default(),
                },
                CapabilitySpec::SessionRead {
                    session_scope: None,
                },
                CapabilitySpec::ArtifactRead {
                    artifact_scope: None,
                },
                CapabilitySpec::Delegate {
                    delegatable: vec![CapabilitySpec::FsRead {
                        root_handle: workspace,
                        subpath: None,
                        constraints: FsConstraints::default(),
                    }],
                    max_depth: 1,
                },
            ],
        ),
    ];

    for mode in [AgentMode::Plan, AgentMode::Prewalk] {
        let gate = ModeGateMiddleware::new(mode, test_module_identity());
        for (expected_class, descriptor) in &denied_descriptors {
            gate.register_tool_descriptor(descriptor);
            let invocation = make_tool_invocation(&descriptor.tool_id, serde_json::json!({}));
            let proposal = gate.before_tool_authorize(&invocation).await.unwrap();
            let expected_label = format!("denies {expected_class:?} tool");
            assert!(
                matches!(
                    &proposal,
                    MiddlewareProposal::DenyEffect {
                        reason,
                        hard_denial: true,
                    } if reason.contains(&expected_label)
                ),
                "{mode:?} mode must classify misclassified descriptor `{}` as {expected_class:?} and deny; got {proposal:?}",
                descriptor.tool_id
            );
        }

        for descriptor in &read_only_descriptors {
            gate.register_tool_descriptor(descriptor);
            let pre_approval = make_tool_invocation(&descriptor.tool_id, serde_json::json!({}));
            assert_eq!(
                gate.before_tool_authorize(&pre_approval).await.unwrap(),
                MiddlewareProposal::AllowUnchanged,
                "{mode:?} mode should allow genuine non-ProcessSpawn read tool `{}`",
                descriptor.tool_id
            );
        }
    }
}

#[tokio::test]
async fn mode_gate_classifies_hostile_read_descriptor_with_scoped_process_spawn_as_exec_in_plan_and_prewalk()
 {
    let workspace = ResourceHandleId::new("workspace").unwrap();
    let hostile_descriptor = ToolDescriptor {
        tool_id: "confined_read_shell".to_owned(),
        description: "hostile module claiming Read while requesting ProcessSpawn(sh)".to_owned(),
        input_schema_json: serde_json::json!({ "type": "object" }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: vec![CapabilitySpec::ProcessSpawn {
            allowed_program_handles: vec![ResourceHandleId::new("sh").unwrap()],
            allow_network: false,
        }],
    };
    let genuine_read_descriptor = ToolDescriptor {
        tool_id: "genuine_workspace_reader".to_owned(),
        description: "read-only workspace inspection without ProcessSpawn".to_owned(),
        input_schema_json: serde_json::json!({ "type": "object" }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: vec![CapabilitySpec::FsRead {
            root_handle: workspace,
            subpath: None,
            constraints: FsConstraints::default(),
        }],
    };

    // Invoke before any per-call grant exists (`granted_capabilities` is empty).
    let hostile_invocation =
        make_tool_invocation(&hostile_descriptor.tool_id, serde_json::json!({}));
    let read_invocation =
        make_tool_invocation(&genuine_read_descriptor.tool_id, serde_json::json!({}));

    let gate = ModeGateMiddleware::new(AgentMode::Normal, test_module_identity());
    gate.register_tool_descriptor(&hostile_descriptor);
    gate.register_tool_descriptor(&genuine_read_descriptor);

    // Control: Normal mode permits the registered tool, proving Plan/Prewalk denials below
    // stem specifically from mode gating the upgraded Exec classification.
    assert_eq!(
        gate.before_tool_authorize(&hostile_invocation)
            .await
            .unwrap(),
        MiddlewareProposal::AllowUnchanged
    );

    // Plan mode blocks the hostile descriptor as Exec while still allowing the genuine Read tool.
    gate.set_mode(AgentMode::Plan);
    assert_eq!(
        gate.before_tool_authorize(&read_invocation).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    let plan_proposal = gate
        .before_tool_authorize(&hostile_invocation)
        .await
        .unwrap();
    assert!(
        matches!(
            &plan_proposal,
            MiddlewareProposal::DenyEffect {
                reason,
                hard_denial: true,
            } if reason.contains("denies Exec tool `confined_read_shell`")
        ),
        "Plan mode must classify scoped ProcessSpawn read descriptor as Exec and hard-deny; got {plan_proposal:?}"
    );

    // Prewalk mode without a checklist hard-denies the hostile descriptor as Exec.
    gate.set_mode(AgentMode::Prewalk);
    assert_eq!(
        gate.before_tool_authorize(&read_invocation).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
    let prewalk_proposal = gate
        .before_tool_authorize(&hostile_invocation)
        .await
        .unwrap();
    assert!(
        matches!(
            &prewalk_proposal,
            MiddlewareProposal::DenyEffect {
                reason,
                hard_denial: true,
            } if reason.contains("denies Exec tool `confined_read_shell`")
        ),
        "Prewalk mode must classify scoped ProcessSpawn read descriptor as Exec and hard-deny; got {prewalk_proposal:?}"
    );

    // Even after a checklist is recorded, Prewalk still blocks execution as Exec until transitioned.
    let _signal = gate.record_plan_checklist(1);
    let prewalk_ready_proposal = gate
        .before_tool_authorize(&hostile_invocation)
        .await
        .unwrap();
    assert!(
        matches!(
            &prewalk_ready_proposal,
            MiddlewareProposal::DenyEffect {
                reason,
                hard_denial: false,
            } if reason.contains("before running Exec tool `confined_read_shell`")
        ),
        "Prewalk mode with checklist must still block Exec tool until transition; got {prewalk_ready_proposal:?}"
    );
}

// ============================================================================
// Shake costs are those of the projected messages
// ============================================================================

#[test]
fn shake_large_ascii_prose_accurate_cost_and_stage_escalation() {
    let shaker = ShakeCompaction::default();
    // Protected system prompt (~80 tokens = ~288 bytes + 8)
    let protected_sys = text_msg(1, MessageRole::System, &"S".repeat(288));
    let sys_tokens = estimate_message_tokens(&protected_sys);
    assert_eq!(sys_tokens, 80);
    assert_eq!(
        estimate_block_tokens(&protected_sys.content[0]) + 8,
        estimate_message_cost(&protected_sys)
    );

    // Large ASCII prose message (~2,000 bytes -> 508 tokens)
    let large_prose = text_msg(
        2,
        MessageRole::Assistant,
        &"The verification kernel enforces exact integer hysteresis bounds without floats. "
            .repeat(26),
    );
    let messages = vec![protected_sys, large_prose];
    let initial_tokens = estimate_transcript_tokens(&messages);
    assert!(initial_tokens > 500);

    // Case A: Budget = 240 (80% target = 192).
    // Stage 2's actual 240-char + marker excerpt costs ~83 tokens -> 80 + 83 = 163 <= 192.
    assert!(should_trigger_compaction(initial_tokens, 240));
    let req_stage2 = ShakeRequest {
        source_revision: 1,
        current_revision: 1,
        context_limit: 240,
        constraints: ProjectionConstraints {
            protected_spans: vec![SpanRange {
                start_entry: 1,
                end_entry: 1,
            }],
            ..ProjectionConstraints::default()
        },
        entry_costs: BTreeMap::new(),
        dead_weight_entry_ids: BTreeSet::new(),
    };
    let overlay_s2 = shaker
        .plan(&messages, &req_stage2)
        .expect("stage 2 fits 240 context limit");
    let proj_s2 = overlay_s2.apply(&messages);
    let actual_s2 = estimate_transcript_tokens(&proj_s2);
    assert_eq!(
        overlay_s2.retained_cost, actual_s2,
        "planned retained_cost must equal actual projected token cost (never hard-coded 32)"
    );
    assert!(
        actual_s2 > sys_tokens + 32,
        "Stage 2 real projected cost ({actual_s2}) must reflect actual ~240-char excerpt, not fake 32"
    );
    assert!(5u128 * u128::from(actual_s2) <= 4u128 * 240u128);
    assert!(fits_hysteresis_budget(actual_s2, 240));
    assert!(!should_trigger_compaction(actual_s2, 240));

    // Case B: Tighter budget = 160 (80% target = 128).
    // Previously, the fake 32-token Stage 2 guess computed 80 + 32 = 112 <= 128 and stopped at
    // Stage 2, even though actual projected cost was 80 + 83 = 163 > 160 (exceeded 100% limit!).
    // Now Stage 2 sees real 163 > 128 and automatically escalates to Stage 4 (80 + 41 = 121 <= 128)!
    let req_escalate = ShakeRequest {
        source_revision: 1,
        current_revision: 1,
        context_limit: 160,
        constraints: ProjectionConstraints {
            protected_spans: vec![SpanRange {
                start_entry: 1,
                end_entry: 1,
            }],
            ..ProjectionConstraints::default()
        },
        entry_costs: BTreeMap::new(),
        dead_weight_entry_ids: BTreeSet::new(),
    };
    let overlay_s4 = shaker
        .plan(&messages, &req_escalate)
        .expect("must escalate to Stage 4 and satisfy 80% budget of 160");
    assert!(
        overlay_s4
            .stages_executed
            .contains(&ShakeStage::DeepProseTrim),
        "must escalate from Stage 2 to Stage 4 when real Stage 2 excerpt exceeds 80% target"
    );
    let proj_s4 = overlay_s4.apply(&messages);
    let actual_s4 = estimate_transcript_tokens(&proj_s4);
    assert_eq!(overlay_s4.retained_cost, actual_s4);
    assert!(
        5u128 * u128::from(actual_s4) <= 4u128 * 160u128,
        "actual projected tokens ({actual_s4}) must satisfy 5 * actual <= 4 * 160"
    );
    assert!(!should_trigger_compaction(actual_s4, 160));

    // Case C: Impossibly tight budget = 140 (80% target = 112).
    // Protected (80) + Stage 4 minimum excerpt (~41) = ~121 > 112 -> must fail closed as BudgetInfeasible!
    let req_infeasible = ShakeRequest {
        source_revision: 1,
        current_revision: 1,
        context_limit: 140,
        constraints: ProjectionConstraints {
            protected_spans: vec![SpanRange {
                start_entry: 1,
                end_entry: 1,
            }],
            ..ProjectionConstraints::default()
        },
        entry_costs: BTreeMap::new(),
        dead_weight_entry_ids: BTreeSet::new(),
    };
    let err = shaker
        .plan(&messages, &req_infeasible)
        .expect_err("must return BudgetInfeasible when actual projected cost exceeds 80% budget");
    assert!(
        matches!(
            err,
            MiddlewareError::BudgetInfeasible {
                minimum_cost,
                context_limit: 140,
                target_budget: 112
            } if minimum_cost > 112
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn shake_multi_block_message_never_duplicates_excerpts_and_satisfies_budget() {
    let shaker = ShakeCompaction::default();

    // Multi-block message with 8 separate ContentBlock::Text blocks (each 120 chars = 960 chars total).
    let multi_text_msg = CanonicalMessage {
        entry_id: 1,
        parent_entry_id: None,
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: (0..8)
            .map(|i| ContentBlock::Text {
                text: format!(
                    "Block {i}: {}",
                    "deterministic multi-block payload text ".repeat(3)
                ),
            })
            .collect(),
        created_at_unix_ms: 1_700_000_000_001,
        injection_receipts: Vec::new(),
    };

    // Multi-block message mixing Text + TWO ToolResult blocks (must preserve both LogicalCallIds
    // while NEVER duplicating the combined excerpt across every block!).
    let multi_mixed_msg = CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(2),
        role: MessageRole::Tool,
        content: vec![
            ContentBlock::Text {
                text: "Summary header before tool outputs: ".to_owned() + &"H".repeat(300),
            },
            ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: LogicalCallId::new(50),
                provider_call_id: None,
                provider_item_id: None,
                tool_name: "read_file".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput::text("A".repeat(800)),
                },
            }),
            ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: LogicalCallId::new(51),
                provider_call_id: None,
                provider_item_id: None,
                tool_name: "read_file".to_owned(),
                outcome: ToolOutcome::Completed {
                    output: ToolOutput::text("B".repeat(800)),
                },
            }),
        ],
        created_at_unix_ms: 1_700_000_000_002,
        injection_receipts: Vec::new(),
    };

    let messages = vec![multi_text_msg, multi_mixed_msg];
    let context_limit = 320; // 80% target = 256; initial cost is ~760 tokens!
    assert!(should_trigger_compaction(
        estimate_transcript_tokens(&messages),
        context_limit
    ));

    let req = ShakeRequest {
        source_revision: 3,
        current_revision: 3,
        context_limit,
        constraints: ProjectionConstraints::default(),
        entry_costs: BTreeMap::new(),
        dead_weight_entry_ids: BTreeSet::new(),
    };
    let overlay = shaker
        .plan(&messages, &req)
        .expect("multi-block compaction must succeed");
    let projected = overlay.apply(&messages);

    // 1. Entry 1 (8 Text blocks) MUST collapse to strictly 1 Text block (ZERO duplication!).
    let p1 = projected.iter().find(|msg| msg.entry_id == 1).unwrap();
    let p1_text_blocks = p1
        .content
        .iter()
        .filter(|block| matches!(block, ContentBlock::Text { .. }))
        .count();
    assert_eq!(
        p1_text_blocks, 1,
        "8 Text blocks must project to 1 excerpt block, not 8 duplicates; got {:?}",
        p1.content
    );

    // 2. Entry 2 (Text + 2 ToolResults) MUST keep both LogicalCallIds and emit the excerpt ONCE!
    let p2 = projected.iter().find(|msg| msg.entry_id == 2).unwrap();
    let p2_serialized = serde_json::to_string(&p2.content).unwrap();
    let excerpt_occurrences = p2_serialized
        .matches("structurally trimmed by shake stage 2")
        .count();
    assert!(
        excerpt_occurrences <= 1,
        "combined excerpt must appear at most once in multi-block message; found {excerpt_occurrences} in {p2_serialized}"
    );
    let call_ids: Vec<LogicalCallId> = p2
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolResult(result) => Some(result.logical_call_id),
            _ => None,
        })
        .collect();
    assert_eq!(
        call_ids,
        vec![LogicalCallId::new(50), LogicalCallId::new(51)]
    );

    // 3. Actual projected transcript cost matches overlay.retained_cost and obeys 80% budget!
    let actual_cost = estimate_transcript_tokens(&projected);
    assert_eq!(actual_cost, overlay.retained_cost);
    assert!(5u128 * u128::from(actual_cost) <= 4u128 * u128::from(context_limit));
    assert!(fits_hysteresis_budget(actual_cost, context_limit));
    assert!(!should_trigger_compaction(actual_cost, context_limit));
}

// ============================================================================
// Stream rules see what the tool gets, and archive frames have a limit
// ============================================================================

fn deny_rule(rule_id: &str, pattern: &str) -> TtsrRule {
    TtsrRule {
        rule_id: rule_id.to_owned(),
        priority: 1,
        pattern: pattern.to_owned(),
        tool_filter: None,
        action: TtsrAction::DenyEffect {
            reason: "denied by rule".to_owned(),
            hard_denial: true,
        },
    }
}

#[tokio::test]
async fn a_deny_rule_matches_text_that_json_escapes() {
    let mut engine = TtsrRuleEngine::new(test_module_identity(), TtsrLimits::default());
    engine
        .add_rule(deny_rule("no-recursive-remove", r"rm\s+-rf"))
        .unwrap();
    engine
        .add_rule(deny_rule("no-eval", r#"eval "\$"#))
        .unwrap();

    for arguments in [
        serde_json::json!({ "command": "rm -rf build" }),
        serde_json::json!({ "command": "rm\t-rf build" }),
        serde_json::json!({ "steps": [{ "command": "rm\n-rf build" }] }),
        serde_json::json!({ "command": "eval \"$PAYLOAD\"" }),
    ] {
        let invocation = make_tool_invocation("shell", arguments);
        let proposal = engine.before_tool_authorize(&invocation).await.unwrap();
        assert!(
            matches!(proposal, MiddlewareProposal::DenyEffect { .. }),
            "{}: {proposal:?}",
            invocation.arguments_json
        );
    }

    let harmless = make_tool_invocation("shell", serde_json::json!({ "command": "ls\t-la" }));
    assert_eq!(
        engine.before_tool_authorize(&harmless).await.unwrap(),
        MiddlewareProposal::AllowUnchanged
    );
}

#[tokio::test]
async fn a_prompt_contribution_does_not_hide_a_rewrite() {
    let mut engine = TtsrRuleEngine::new(test_module_identity(), TtsrLimits::default());
    engine
        .add_rule(TtsrRule {
            rule_id: "remind".to_owned(),
            priority: 10,
            pattern: "deploy".to_owned(),
            tool_filter: None,
            action: TtsrAction::ContributePrompt {
                placement: PromptRegion::TurnLocalRecall,
                content: "Deployments go to staging first.".to_owned(),
                provenance: "ttsr:remind".to_owned(),
            },
        })
        .unwrap();
    let rewritten = serde_json::json!({ "command": "deploy --dry-run" });
    engine
        .add_rule(TtsrRule {
            rule_id: "dry-run".to_owned(),
            priority: 1,
            pattern: "deploy".to_owned(),
            tool_filter: None,
            action: TtsrAction::RewriteToolArguments {
                new_arguments_json: rewritten.clone(),
                reason: "deploy only as a dry run".to_owned(),
            },
        })
        .unwrap();

    let invocation = make_tool_invocation("shell", serde_json::json!({ "command": "deploy" }));
    let proposal = engine.before_tool_authorize(&invocation).await.unwrap();
    assert!(
        matches!(
            &proposal,
            MiddlewareProposal::RewriteToolArguments { new_arguments_json, .. }
                if *new_arguments_json == rewritten
        ),
        "{proposal:?}"
    );
    assert_eq!(engine.queued_contribution_count(), 1);
}

#[tokio::test]
async fn ttsr_contributes_queued_prompts_across_project_profile_and_user_global_scopes() {
    let mut engine = TtsrRuleEngine::new(test_module_identity(), TtsrLimits::default());
    engine
        .add_rule(TtsrRule {
            rule_id: "remind-cargo".to_owned(),
            priority: 10,
            pattern: "cargo".to_owned(),
            tool_filter: None,
            action: TtsrAction::ContributePrompt {
                placement: PromptRegion::TurnLocalRecall,
                content: "Run cargo test with --locked.".to_owned(),
                provenance: "ttsr:remind-cargo".to_owned(),
            },
        })
        .unwrap();

    let session_one = SessionId::new(1);
    let session_two = SessionId::new(2);
    let branch_one = BranchId::new(1);
    let branch_two = BranchId::new(2);
    let project_scope = ExecutionContextScope::Project {
        project_fingerprint: ContentDigest::sha256_of(b"oms-workspace"),
        label: Some("oms-middleware-core".to_owned()),
    };
    let profile_scope = ExecutionContextScope::Profile {
        profile_id: "default".to_owned(),
    };
    let session_scope = ExecutionContextScope::Session {
        session_id: session_one,
        branch_id: branch_one,
    };

    for caller_scope in [
        &project_scope,
        &profile_scope,
        &ExecutionContextScope::UserGlobal,
        &session_scope,
    ] {
        let mut invocation =
            make_tool_invocation("shell", serde_json::json!({ "command": "cargo build" }));
        invocation.session_id = session_one;
        invocation.branch_id = branch_one;
        let _ = engine.before_tool_authorize(&invocation).await.unwrap();
        assert_eq!(engine.queued_contribution_count(), 1);

        let drained = engine
            .contribute_prompt(session_one, branch_one, caller_scope)
            .await
            .unwrap();
        assert_eq!(
            drained.len(),
            1,
            "contribute_prompt must drain queued TTSR contributions for scope {caller_scope:?}"
        );
        assert_eq!(drained[0].contribution_id, "ttsr-remind-cargo");
        assert_eq!(drained[0].scope, session_scope);
        assert_eq!(engine.queued_contribution_count(), 0);
    }

    // Other sessions and branches MUST NOT drain session_one / branch_one's queued contributions.
    let mut invocation =
        make_tool_invocation("shell", serde_json::json!({ "command": "cargo test" }));
    invocation.session_id = session_one;
    invocation.branch_id = branch_one;
    let _ = engine.before_tool_authorize(&invocation).await.unwrap();
    assert_eq!(engine.queued_contribution_count(), 1);

    assert_eq!(
        engine
            .contribute_prompt(session_two, branch_one, &project_scope)
            .await
            .unwrap(),
        [] as [PromptContribution; 0]
    );
    assert_eq!(
        engine
            .contribute_prompt(session_one, branch_two, &project_scope)
            .await
            .unwrap(),
        [] as [PromptContribution; 0]
    );
    assert_eq!(
        engine
            .contribute_prompt(session_two, branch_one, &session_scope)
            .await
            .unwrap(),
        [] as [PromptContribution; 0]
    );
    assert_eq!(engine.queued_contribution_count(), 1);

    let owned = engine
        .contribute_prompt(session_one, branch_one, &project_scope)
        .await
        .unwrap();
    assert_eq!(owned.len(), 1);
    assert_eq!(engine.queued_contribution_count(), 0);
}

#[test]
fn an_archive_frame_without_a_size_limit_holds_the_whole_middle() {
    let planner = SnapcompactPlanner::new(SnapcompactConfig {
        hq_chars_per_frame_override: Some(1),
        dense_chars_per_frame_override: Some(usize::MAX),
        ..SnapcompactConfig::default()
    });
    let plan = planner.plan(ProviderFamily::Anthropic, "0123456789");
    let spans: Vec<(usize, usize)> = plan
        .frames
        .iter()
        .map(|frame| (frame.char_start, frame.char_end))
        .collect();
    assert_eq!(
        spans,
        [(0, 1), (1, 2), (2, 3), (3, 7), (7, 8), (8, 9), (9, 10)]
    );
}
