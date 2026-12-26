//! Plan Mode Hashline patch validation delegating to the canonical [`oms_sdk::hashline`] parser
//! (`CS-85`).
//!
//! Pre-screens for bare `\r` and disallowed control/Unicode line-separator characters, parses the
//! patch via [`oms_sdk::hashline::parse_patch`] and [`oms_sdk::hashline::PatchSection::parse_body`],
//! rejects any whole-file `REM` or `MV` operation, and returns every referenced section path for
//! exact-file sandbox confinement checks.

use oms_sdk::hashline::{FileOp, parse_patch};

use crate::error::MiddlewareError;

/// Parse a Hashline patch script via [`oms_sdk::hashline::parse_patch`], reject destructive
/// whole-file operations (`REM`, `MV`), and return every referenced section path in authored
/// order.
pub(crate) fn extract_hashline_patch_targets(
    patch_text: &str,
) -> Result<Vec<String>, MiddlewareError> {
    if contains_bare_cr(patch_text) {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: "patch".to_owned(),
            reason: "bare carriage-return (`\\r`) line breaks are forbidden in Plan Mode patches"
                .to_owned(),
        });
    }
    if contains_forbidden_patch_control_char(patch_text) {
        return Err(MiddlewareError::PlanSandboxViolation {
            target: "patch".to_owned(),
            reason:
                "control characters and non-LF/CRLF line separators are forbidden in Plan Mode patches"
                    .to_owned(),
        });
    }

    let patch = parse_patch(patch_text).map_err(|err| MiddlewareError::PlanSandboxViolation {
        target: "patch".to_owned(),
        reason: err.message,
    })?;

    let mut targets = Vec::with_capacity(patch.sections.len());
    for section in &patch.sections {
        let ops = section
            .parse_body()
            .map_err(|err| MiddlewareError::PlanSandboxViolation {
                target: section.path().to_owned(),
                reason: err.message,
            })?;
        if let Some(file_op) = ops.file_ops().first() {
            let op_name = match file_op {
                FileOp::Remove => "REM",
                FileOp::Move { .. } => "MV",
            };
            return Err(MiddlewareError::PlanSandboxViolation {
                target: section.path().to_owned(),
                reason: format!(
                    "`{op_name}` whole-file operation is forbidden in Plan Mode (only `PUT` and `CUT` are permitted)"
                ),
            });
        }
        targets.push(section.path().to_owned());
    }

    Ok(targets)
}

/// Returns `true` if `text` contains any `\r` byte not immediately followed by `\n`.
fn contains_bare_cr(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.iter().enumerate().any(|(idx, &byte)| {
        byte == b'\r' && idx.checked_add(1).and_then(|next| bytes.get(next)) != Some(&b'\n')
    })
}

/// Returns `true` if `text` contains any control character other than `\n`, `\r`, or `\t`,
/// or a Unicode line/paragraph separator (`U+2028` / `U+2029`).
fn contains_forbidden_patch_control_char(text: &str) -> bool {
    text.chars().any(|ch| {
        (ch.is_control() && !matches!(ch, '\n' | '\r' | '\t'))
            || matches!(ch, '\u{2028}' | '\u{2029}')
    })
}
