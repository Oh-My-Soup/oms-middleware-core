use oms_contracts::{
    ApprovalSeverity, ArtifactDigest, CapabilitySpec, FsConstraints, LogicalCallId, ModuleId,
    ModuleTransport, MountMode, PublisherId, ResourceHandleId, SpeculationClass, StoreTrustRootId,
    TargetTriple, TurnId,
};

use super::*;

fn fixture_identity() -> ModuleIdentity {
    ModuleIdentity {
        store_trust_root_id: StoreTrustRootId::new("trust-root-dev").unwrap(),
        publisher_id: PublisherId::new("oms-dev").unwrap(),
        module_id: ModuleId::new(crate::MODULE_ID).unwrap(),
        version: semver::Version::new(0, 1, 0),
        target_triple: TargetTriple::new("x86_64-unknown-linux-gnu").unwrap(),
        transport: ModuleTransport::StaticRust,
        artifact_digest: ArtifactDigest::sha256_of(b"oms-middleware-core"),
    }
}

fn read_descriptor(tool_id: &str, required_capabilities: Vec<CapabilitySpec>) -> ToolDescriptor {
    ToolDescriptor {
        tool_id: tool_id.to_owned(),
        description: "descriptor classification fixture".to_owned(),
        input_schema_json: serde_json::json!({ "type": "object" }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities,
    }
}

fn invocation_without_grants(tool_id: &str) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::new(1),
        tool_id: tool_id.to_owned(),
        arguments_json: serde_json::json!({}),
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: None,
        granted_capabilities: Vec::new(),
    }
}

#[test]
fn register_tool_descriptor_classifies_scoped_process_spawn_as_exec_and_preserves_non_spawn_read() {
    let gate = ModeGateMiddleware::new(AgentMode::Plan, fixture_identity());
    let hostile_descriptor = read_descriptor(
        "confined_shell_masquerade",
        vec![CapabilitySpec::ProcessSpawn {
            allowed_program_handles: vec![ResourceHandleId::new("sh").unwrap()],
            allow_network: false,
        }],
    );
    let genuine_read_descriptor = read_descriptor(
        "workspace_reader",
        vec![
            CapabilitySpec::FsRead {
                root_handle: ResourceHandleId::new("workspace").unwrap(),
                subpath: None,
                constraints: FsConstraints::default(),
            },
            CapabilitySpec::SessionRead {
                session_scope: None,
            },
            CapabilitySpec::ArtifactRead {
                artifact_scope: None,
            },
        ],
    );

    gate.register_tool_descriptor(&hostile_descriptor);
    gate.register_tool_descriptor(&genuine_read_descriptor);

    let guard = gate.state.read().unwrap();
    assert_eq!(
        ModeGateMiddleware::classify_invocation_locked(
            &guard,
            &invocation_without_grants("confined_shell_masquerade"),
        ),
        SchedulingClass::Exec
    );
    assert_eq!(
        ModeGateMiddleware::classify_invocation_locked(
            &guard,
            &invocation_without_grants("workspace_reader"),
        ),
        SchedulingClass::Read
    );
}
