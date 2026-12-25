//! Shared fail-closed tool scheduling classification helpers (`CS-34`, `CS-85`).

use std::collections::BTreeMap;

use oms_contracts::{CapabilitySpec, SchedulingClass, ToolInvocation};

/// Ordering rank for [`SchedulingClass`] (`Read < Write < Exec`).
const fn scheduling_class_rank(class: SchedulingClass) -> u8 {
    match class {
        SchedulingClass::Read => 0,
        SchedulingClass::Write => 1,
        SchedulingClass::Exec => 2,
    }
}

/// Return the stricter (higher-risk) of two [`SchedulingClass`] values.
pub(crate) const fn max_scheduling_class(
    left: SchedulingClass,
    right: SchedulingClass,
) -> SchedulingClass {
    if scheduling_class_rank(left) >= scheduling_class_rank(right) {
        left
    } else {
        right
    }
}

/// Derive the worst-case [`SchedulingClass`] implied by a [`CapabilitySpec`] (recursing into
/// delegated capability sets and failing closed as [`SchedulingClass::Exec`] on empty delegation).
pub(crate) fn capability_scheduling_class(root: &CapabilitySpec) -> SchedulingClass {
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

/// Classify a [`ToolInvocation`] fail-closed using registered `tool_classes` and granted
/// capabilities.
///
/// Unrecognized or namespaced tools with empty `granted_capabilities` fail closed as
/// [`SchedulingClass::Exec`]; granted mutating or external-effect capabilities always upgrade
/// even known read tool names (anti-spoofing).
pub(crate) fn classify_tool_invocation(
    tool_classes: &BTreeMap<String, SchedulingClass>,
    invocation: &ToolInvocation,
) -> SchedulingClass {
    let mut class = if let Some(&registered) = tool_classes.get(&invocation.tool_id) {
        registered
    } else if invocation.granted_capabilities.is_empty() {
        SchedulingClass::Exec
    } else {
        SchedulingClass::Read
    };

    for capability in &invocation.granted_capabilities {
        class = max_scheduling_class(class, capability_scheduling_class(capability));
    }
    class
}
