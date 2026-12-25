//! Token estimates of content blocks, messages and transcripts, in integers only.

use oms_contracts::{CanonicalMessage, ContentBlock};

fn estimate_block_bytes(block: &ContentBlock) -> u64 {
    match block {
        ContentBlock::Text { text } => text.len() as u64,
        ContentBlock::Reasoning { text, signature } => {
            let mut bytes = text.len() as u64;
            if let Some(sig) = signature {
                bytes = bytes.saturating_add(sig.len() as u64);
            }
            bytes
        }
        ContentBlock::ToolCall(spec) => {
            let mut bytes = spec.tool_name.len() as u64;
            bytes = bytes.saturating_add(spec.arguments_json.to_string().len() as u64);
            bytes
        }
        ContentBlock::ToolResult(res) => {
            let mut bytes = res.tool_name.len() as u64;
            bytes = bytes.saturating_add(
                serde_json::to_string(&res.outcome).map_or(16, |json| json.len() as u64),
            );
            bytes
        }
        ContentBlock::ImageRef { blob_ref, .. } => {
            (blob_ref.as_str().len() as u64).saturating_add(64)
        }
        ContentBlock::ArtifactRef { blob_ref, .. } => {
            (blob_ref.as_str().len() as u64).saturating_add(32)
        }
        ContentBlock::Redacted { reason, .. } => reason.len() as u64,
    }
}

/// Deterministic integer token cost estimator for a single [`ContentBlock`] (zero floats):
/// `ceil(bytes / 4)`.
pub fn estimate_block_tokens(block: &ContentBlock) -> u64 {
    estimate_block_bytes(block).div_ceil(4)
}

/// Deterministic integer byte-size estimator for a [`CanonicalMessage`] (zero floats).
pub fn estimate_message_bytes(msg: &CanonicalMessage) -> u64 {
    let mut bytes: u64 = 0;
    for block in &msg.content {
        bytes = bytes.saturating_add(estimate_block_bytes(block));
    }
    bytes
}

/// Deterministic integer byte-size sum across an entire transcript slice (zero floats).
pub fn estimate_transcript_bytes(messages: &[CanonicalMessage]) -> u64 {
    messages
        .iter()
        .map(estimate_message_bytes)
        .fold(0u64, u64::saturating_add)
}

/// Deterministic integer token cost estimator for a [`CanonicalMessage`] (zero floats):
/// `ceil(bytes / 4) + 8`.
pub fn estimate_message_cost(msg: &CanonicalMessage) -> u64 {
    estimate_message_bytes(msg).div_ceil(4).saturating_add(8)
}

/// Alias for [`estimate_message_cost`], estimating tokens for a [`CanonicalMessage`].
pub fn estimate_message_tokens(msg: &CanonicalMessage) -> u64 {
    estimate_message_cost(msg)
}

/// Deterministic integer token cost sum across an entire transcript slice (zero floats).
pub fn estimate_transcript_tokens(messages: &[CanonicalMessage]) -> u64 {
    messages
        .iter()
        .map(estimate_message_cost)
        .fold(0u64, u64::saturating_add)
}
