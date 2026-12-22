//! What a compacted message looks like: excerpts, stubs and the blocks that replace the original.

use oms_contracts::{
    CanonicalMessage, ContentBlock, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock,
};

use super::{EntryOverlayAction, cost::estimate_message_cost};

pub(super) fn estimate_action_cost(msg: &CanonicalMessage, action: &EntryOverlayAction) -> u64 {
    match project_message_for_action(msg, action) {
        Some(projected) => estimate_message_cost(&projected),
        None => 0,
    }
}

pub(super) fn project_message_for_action(
    msg: &CanonicalMessage,
    action: &EntryOverlayAction,
) -> Option<CanonicalMessage> {
    match action {
        EntryOverlayAction::Retained { .. } => Some(msg.clone()),
        EntryOverlayAction::DroppedDeadWeight { .. } => None,
        EntryOverlayAction::StructurallyTrimmed { trimmed_text, .. } => {
            let mut cloned = msg.clone();
            cloned.content = project_structurally_trimmed_blocks(&msg.content, trimmed_text);
            Some(cloned)
        }
        EntryOverlayAction::CollapsedAtomicExchange { stub_note, .. } => {
            let mut cloned = msg.clone();
            cloned.content = project_collapsed_stub_blocks(&msg.content, stub_note);
            Some(cloned)
        }
        EntryOverlayAction::DeepProseTrimmed { trimmed_text, .. } => {
            let mut cloned = msg.clone();
            cloned.content = project_deep_trimmed_blocks(&msg.content, trimmed_text);
            Some(cloned)
        }
    }
}

pub(super) fn has_structurally_trimmable_content(
    msg: &CanonicalMessage,
    head_chars: usize,
    tail_chars: usize,
) -> bool {
    let mut total_text_chars: usize = 0;
    for block in &msg.content {
        match block {
            ContentBlock::ToolResult(_) => return true,
            ContentBlock::Text { text } => {
                total_text_chars = total_text_chars.saturating_add(text.chars().count());
            }
            // Never trim ToolCall args or signed Reasoning blocks in Stage 2!
            ContentBlock::ToolCall(_)
            | ContentBlock::Reasoning { .. }
            | ContentBlock::ImageRef { .. }
            | ContentBlock::ArtifactRef { .. }
            | ContentBlock::Redacted { .. } => {}
        }
    }
    total_text_chars > head_chars.saturating_add(tail_chars)
}

pub(super) fn has_deep_trimmable_prose(msg: &CanonicalMessage) -> bool {
    msg.content.iter().any(|block| match block {
        ContentBlock::Text { text } => !text.is_empty(),
        ContentBlock::Reasoning { signature, .. } => signature.is_none(),
        _ => false,
    })
}

fn truncate_chars_head(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

fn truncate_chars_tail(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_owned();
    }
    text.chars().skip(total - max_chars).collect()
}

pub(super) fn build_structural_head_tail(
    msg: &CanonicalMessage,
    head_chars: usize,
    tail_chars: usize,
) -> String {
    let mut joined = String::new();
    for block in &msg.content {
        match block {
            ContentBlock::Text { text } => {
                if !joined.is_empty() {
                    joined.push('\n');
                }
                joined.push_str(text);
            }
            ContentBlock::ToolResult(res) => {
                if let ToolOutcome::Completed { output } = &res.outcome {
                    for cb in &output.content_blocks {
                        if let ContentBlock::Text { text } = cb {
                            if !joined.is_empty() {
                                joined.push('\n');
                            }
                            joined.push_str(text);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let char_len = joined.chars().count();
    if char_len <= head_chars.saturating_add(tail_chars) {
        return joined;
    }
    let head = truncate_chars_head(&joined, head_chars);
    let tail = truncate_chars_tail(&joined, tail_chars);
    let omitted = char_len.saturating_sub(head_chars.saturating_add(tail_chars));
    format!("{head}\n[... {omitted} chars structurally trimmed by shake stage 2 ...]\n{tail}")
}

pub(super) fn build_prose_excerpt(msg: &CanonicalMessage, head_chars: usize) -> String {
    let mut joined = String::new();
    for block in &msg.content {
        if let ContentBlock::Text { text } = block {
            if !joined.is_empty() {
                joined.push('\n');
            }
            joined.push_str(text);
        }
    }
    if joined.chars().count() <= head_chars {
        return joined;
    }
    let head = truncate_chars_head(&joined, head_chars);
    format!("{head} [... trimmed by shake stage 4 ...]")
}

fn project_structurally_trimmed_blocks(
    blocks: &[ContentBlock],
    trimmed_text: &str,
) -> Vec<ContentBlock> {
    let mut out = Vec::with_capacity(blocks.len());
    let mut excerpt_emitted = false;
    let mut saw_text_block = false;

    for block in blocks {
        match block {
            // NEVER mutate ToolCall args or Reasoning blocks in Stage 2!
            ContentBlock::ToolCall(_) | ContentBlock::Reasoning { .. } => {
                out.push(block.clone());
            }
            ContentBlock::Text { .. } => {
                // Emit ONE collapsed Text excerpt per message rather than duplicating across blocks.
                if !saw_text_block {
                    saw_text_block = true;
                    excerpt_emitted = true;
                    out.push(ContentBlock::Text {
                        text: trimmed_text.to_owned(),
                    });
                }
            }
            ContentBlock::ToolResult(res) => {
                let mut updated = res.clone();
                if let ToolOutcome::Completed { output } = &mut updated.outcome {
                    let replacement = if excerpt_emitted {
                        "[see structurally trimmed excerpt above]".to_owned()
                    } else {
                        excerpt_emitted = true;
                        trimmed_text.to_owned()
                    };
                    output.content_blocks = vec![ContentBlock::Text { text: replacement }];
                    if serde_json::to_string(&output.details_json)
                        .is_ok_and(|json| json.len() > 256)
                    {
                        output.details_json = serde_json::Value::Null;
                    }
                }
                out.push(ContentBlock::ToolResult(updated));
            }
            other => out.push(other.clone()),
        }
    }

    out
}

fn project_collapsed_stub_blocks(blocks: &[ContentBlock], stub_note: &str) -> Vec<ContentBlock> {
    let has_tool_block = blocks.iter().any(|block| {
        matches!(
            block,
            ContentBlock::ToolCall(_) | ContentBlock::ToolResult(_)
        )
    });
    let mut out = Vec::with_capacity(blocks.len());
    let mut stub_note_emitted = false;
    let mut redacted_emitted = false;

    for block in blocks {
        match block {
            // Produce an emptied projected stub call (leaving original ToolCallSpec completely untouched).
            ContentBlock::ToolCall(spec) => {
                out.push(ContentBlock::ToolCall(ToolCallSpec {
                    logical_call_id: spec.logical_call_id,
                    provider_call_id: spec.provider_call_id.clone(),
                    provider_item_id: spec.provider_item_id.clone(),
                    execution_owner: spec.execution_owner,
                    tool_name: spec.tool_name.clone(),
                    arguments_json: serde_json::json!({}),
                }));
            }
            ContentBlock::ToolResult(res) => {
                let text = if stub_note_emitted {
                    "[collapsed]"
                } else {
                    stub_note_emitted = true;
                    stub_note
                };
                out.push(ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: res.logical_call_id,
                    provider_call_id: res.provider_call_id.clone(),
                    provider_item_id: res.provider_item_id.clone(),
                    tool_name: res.tool_name.clone(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput::text(text),
                    },
                }));
            }
            ContentBlock::Reasoning {
                signature: Some(_), ..
            } => out.push(block.clone()),
            _ => {
                if !has_tool_block && !redacted_emitted {
                    redacted_emitted = true;
                    out.push(ContentBlock::Redacted {
                        reason: stub_note.to_owned(),
                        digest: None,
                    });
                }
            }
        }
    }

    if out.is_empty() {
        out.push(ContentBlock::Redacted {
            reason: stub_note.to_owned(),
            digest: None,
        });
    }
    out
}

fn project_deep_trimmed_blocks(blocks: &[ContentBlock], trimmed_text: &str) -> Vec<ContentBlock> {
    let mut out = Vec::with_capacity(blocks.len());
    let mut emitted_text = false;

    for block in blocks {
        match block {
            ContentBlock::Text { .. } => {
                if !emitted_text {
                    emitted_text = true;
                    out.push(ContentBlock::Text {
                        text: trimmed_text.to_owned(),
                    });
                }
            }
            // Unsigned reasoning can be dropped whole in Stage 4; signed reasoning stays verbatim.
            ContentBlock::Reasoning {
                signature: None, ..
            } => {}
            other => out.push(other.clone()),
        }
    }

    if out.is_empty() {
        out.push(ContentBlock::Redacted {
            reason: "trimmed by shake stage 4".to_owned(),
            digest: None,
        });
    }
    out
}
