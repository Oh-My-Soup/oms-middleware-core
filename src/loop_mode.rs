//! Loop Mode controller (`LoopController`) for `/loop [count|duration] [--while|--until '<cmd>']`
//! with bounded iterations, wall-clock guard, and pluggable condition evaluator (`[P1-07]`).
//!
//! Faithful to `oh-my-soup`'s `modes/loop-limit.ts` and `modes/loop-condition.ts`:
//! - Exit status `0` = condition true (`--while` continues, `--until` halts cleanly).
//! - Exit status `1` = condition false (`--until` continues, `--while` halts cleanly).
//! - Any other exit status (`> 1` or `< 0`, e.g. `127`, `126`, `2`), timeout, or spawn
//!   failure is reported as a condition error rather than mistaken for finished work!

use std::sync::RwLock;

use async_trait::async_trait;
use oms_sdk::sanitize_terminal_text;
use serde::{Deserialize, Serialize};

use crate::error::MiddlewareError;

/// Default hard cap on iterations even for plain `/loop <prompt>` invocations (`CS-37`).
pub const DEFAULT_HARD_MAX_LOOP_ITERATIONS: u32 = 100;

/// Absolute maximum iteration count accepted by `/loop` (`CS-37`).
pub const MAX_LOOP_ITERATIONS: u32 = 1_000;

/// Absolute maximum duration budget accepted by `/loop` (24 hours in ms, `CS-37`).
pub const MAX_LOOP_DURATION_MS: u64 = 24 * 3_600 * 1_000;

/// Default per-check condition command timeout in milliseconds (30 seconds).
pub const DEFAULT_LOOP_CONDITION_TIMEOUT_MS: u64 = 30_000;

/// Maximum UTF-8 byte length of a `/loop --while|--until` command string (`CS-37`).
pub const MAX_LOOP_CONDITION_CMD_BYTES: usize = 4_096;

/// Maximum preview characters echoed back in condition status/error messages (`CS-37`).
const MAX_CONDITION_PREVIEW_CHARS: usize = 96;

const LOOP_USAGE: &str = "Usage: /loop [count|duration] [--while|--until '<command>'] [prompt]. Examples: /loop 10, /loop 10m, /loop 20 --until 'cargo test' fix the failing tests.";

/// Explicit iteration or wall-clock duration budget parsed from `/loop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LoopLimit {
    Iterations { max_iterations: u32 },
    Duration { duration_ms: u64 },
}

/// Polarity of a `/loop` continue-condition flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopConditionKind {
    /// Continue while the command exits `0`; halt cleanly on exit `1`.
    While,
    /// Continue while the command exits `1`; halt cleanly on exit `0`.
    Until,
}

impl LoopConditionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::While => "while",
            Self::Until => "until",
        }
    }
}

/// Validated continue-condition specification parsed from `--while` or `--until`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopConditionSpec {
    pub kind: LoopConditionKind,
    pub command: String,
    pub timeout_ms: u64,
}

impl LoopConditionSpec {
    /// Validate command bounds fail-closed (`CS-34`, `CS-37`).
    pub fn new(
        kind: LoopConditionKind,
        command: impl Into<String>,
        timeout_ms: u64,
    ) -> Result<Self, MiddlewareError> {
        let cmd = command.into();
        let trimmed = cmd.trim();
        if trimmed.is_empty() {
            return Err(MiddlewareError::InvalidLoopCommand(format!(
                "--{} needs a non-empty command",
                kind.as_str()
            )));
        }
        if trimmed.len() > MAX_LOOP_CONDITION_CMD_BYTES {
            return Err(MiddlewareError::InvalidLoopCommand(format!(
                "loop condition command length {} exceeds max {MAX_LOOP_CONDITION_CMD_BYTES} bytes",
                trimmed.len()
            )));
        }
        if trimmed.bytes().any(|byte| byte == 0) {
            return Err(MiddlewareError::InvalidLoopCommand(
                "loop condition command must not contain NUL bytes".to_owned(),
            ));
        }
        if timeout_ms == 0 || timeout_ms > MAX_LOOP_DURATION_MS {
            return Err(MiddlewareError::InvalidLoopCommand(format!(
                "loop condition timeout_ms must be within 1..={MAX_LOOP_DURATION_MS}"
            )));
        }
        Ok(Self {
            kind,
            command: trimmed.to_owned(),
            timeout_ms,
        })
    }

    /// Concise human-readable description with terminal control characters sanitized.
    pub fn describe(&self) -> String {
        format!(
            "{} `{}` succeeds",
            self.kind.as_str(),
            preview_sanitized(&self.command)
        )
    }
}

/// Parsed representation of `/loop [count|duration] [--while|--until '<cmd>'] [prompt]`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedLoopCommand {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<LoopLimit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<LoopConditionSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
}

/// Parse `/loop` arguments into an optional limit, optional `--while`/`--until` condition,
/// and optional inline prompt, failing closed on malformed limits or flags.
pub fn parse_loop_command(args: &str) -> Result<ParsedLoopCommand, MiddlewareError> {
    let trimmed = args.trim();
    if trimmed.is_empty() {
        return Ok(ParsedLoopCommand::default());
    }

    let (limit, after_limit) = take_loop_limit(trimmed)?;
    let (condition, after_condition) = take_loop_condition(after_limit)?;
    let prompt = (!after_condition.is_empty()).then(|| after_condition.to_owned());

    Ok(ParsedLoopCommand {
        limit,
        condition,
        prompt,
    })
}

/// Raw execution outcome returned by a pluggable [`LoopConditionEvaluator`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum LoopCommandOutcome {
    Exited {
        exit_code: i32,
        #[serde(default)]
        stdout_excerpt: String,
        #[serde(default)]
        stderr_excerpt: String,
    },
    TimedOut,
    Aborted,
    SpawnFailed {
        message: String,
    },
}

/// Interpreted verdict from evaluating a [`LoopConditionSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum LoopConditionVerdict {
    Continue,
    Halt { message: String },
    Error { message: String },
    Aborted,
}

/// Pluggable async evaluator for `/loop --while|--until '<cmd>'` commands.
///
/// Decoupled from raw process execution so `oms-next` wires its brokered shell runner while
/// unit tests inject deterministic mock evaluators without spawning OS subprocesses.
#[async_trait]
pub trait LoopConditionEvaluator: Send + Sync {
    async fn evaluate(&self, spec: &LoopConditionSpec) -> LoopCommandOutcome;
}

/// Deterministically map a [`LoopCommandOutcome`] onto a [`LoopConditionVerdict`].
pub fn interpret_condition_outcome(
    spec: &LoopConditionSpec,
    outcome: LoopCommandOutcome,
) -> LoopConditionVerdict {
    let quoted = format!("`{}`", preview_sanitized(&spec.command));
    match outcome {
        LoopCommandOutcome::TimedOut => LoopConditionVerdict::Error {
            message: format!(
                "Loop condition {quoted} timed out after {}. Loop mode disabled.",
                format_timeout_ms(spec.timeout_ms)
            ),
        },
        LoopCommandOutcome::Aborted => LoopConditionVerdict::Aborted,
        LoopCommandOutcome::SpawnFailed { message } => LoopConditionVerdict::Error {
            message: format!(
                "Loop condition {quoted} could not run: {}. Loop mode disabled.",
                preview_sanitized(&message)
            ),
        },
        LoopCommandOutcome::Exited { exit_code: 0, .. } => match spec.kind {
            LoopConditionKind::While => LoopConditionVerdict::Continue,
            LoopConditionKind::Until => LoopConditionVerdict::Halt {
                message: format!("Loop condition {quoted} is now satisfied. Loop mode disabled."),
            },
        },
        LoopCommandOutcome::Exited { exit_code: 1, .. } => match spec.kind {
            LoopConditionKind::Until => LoopConditionVerdict::Continue,
            LoopConditionKind::While => LoopConditionVerdict::Halt {
                message: format!("Loop condition {quoted} no longer holds. Loop mode disabled."),
            },
        },
        LoopCommandOutcome::Exited {
            exit_code,
            stdout_excerpt,
            stderr_excerpt,
        } => {
            let detail_raw = if stderr_excerpt.trim().is_empty() {
                &stdout_excerpt
            } else {
                &stderr_excerpt
            };
            let detail = first_non_empty_line(detail_raw)
                .map_or_default(|line| format!(": {}", preview_sanitized(line)));
            LoopConditionVerdict::Error {
                message: format!(
                    "Loop condition {quoted} failed (exit {exit_code}){detail}. Loop mode disabled."
                ),
            }
        }
    }
}

/// Configuration for [`LoopController`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<LoopLimit>,
    /// Mandatory bounded iteration ceiling (`1..=MAX_LOOP_ITERATIONS`, `CS-37`).
    pub hard_max_iterations: u32,
    /// Optional hard wall-clock guard in milliseconds enforced alongside any iteration limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hard_max_duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<LoopConditionSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            limit: None,
            hard_max_iterations: DEFAULT_HARD_MAX_LOOP_ITERATIONS,
            hard_max_duration_ms: None,
            condition: None,
            prompt: None,
        }
    }
}

impl LoopConfig {
    /// Validate all loop bounds fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), MiddlewareError> {
        if self.hard_max_iterations == 0 || self.hard_max_iterations > MAX_LOOP_ITERATIONS {
            return Err(MiddlewareError::InvalidLoopCommand(format!(
                "hard_max_iterations must be within 1..={MAX_LOOP_ITERATIONS}"
            )));
        }
        if let Some(limit) = self.limit {
            match limit {
                LoopLimit::Iterations { max_iterations } => {
                    if max_iterations == 0 || max_iterations > MAX_LOOP_ITERATIONS {
                        return Err(MiddlewareError::InvalidLoopCommand(format!(
                            "loop iteration count must be within 1..={MAX_LOOP_ITERATIONS}"
                        )));
                    }
                }
                LoopLimit::Duration { duration_ms } => {
                    if duration_ms == 0 || duration_ms > MAX_LOOP_DURATION_MS {
                        return Err(MiddlewareError::InvalidLoopCommand(format!(
                            "loop duration must be within 1..={MAX_LOOP_DURATION_MS} ms"
                        )));
                    }
                }
            }
        }
        if let Some(hard_ms) = self.hard_max_duration_ms {
            if hard_ms == 0 || hard_ms > MAX_LOOP_DURATION_MS {
                return Err(MiddlewareError::InvalidLoopCommand(format!(
                    "hard_max_duration_ms must be within 1..={MAX_LOOP_DURATION_MS} ms"
                )));
            }
        }
        if let Some(cond) = &self.condition {
            LoopConditionSpec::new(cond.kind, cond.command.clone(), cond.timeout_ms)?;
        }
        Ok(())
    }
}

/// Terminal reason explaining why [`LoopController`] stopped iterating.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum LoopStopReason {
    IterationLimitReached { completed_iterations: u32 },
    HardIterationCapReached { completed_iterations: u32 },
    DurationExpired { elapsed_ms: u64, limit_ms: u64 },
    ConditionHalted { message: String },
    ConditionError { message: String },
    Aborted,
    CancelledByUser,
}

/// Decision returned by [`LoopController::next_iteration`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum LoopStepDecision {
    RunIteration {
        iteration: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        remaining_iterations: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        remaining_ms: Option<u64>,
    },
    Stop {
        reason: LoopStopReason,
    },
}

/// Read-only status snapshot for TUI/CLI status lines.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopStatusSnapshot {
    pub active: bool,
    pub completed_iterations: u32,
    pub effective_max_iterations: u32,
    pub elapsed_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<LoopStopReason>,
}

#[derive(Debug)]
struct LoopInnerState {
    config: LoopConfig,
    started_at_unix_ms: u64,
    completed_iterations: u32,
    active: bool,
    stop_reason: Option<LoopStopReason>,
}

impl LoopInnerState {
    fn effective_max_iterations(&self) -> u32 {
        match self.config.limit {
            Some(LoopLimit::Iterations { max_iterations }) => {
                max_iterations.min(self.config.hard_max_iterations)
            }
            Some(LoopLimit::Duration { .. }) | None => self.config.hard_max_iterations,
        }
    }

    fn effective_duration_limit_ms(&self) -> Option<u64> {
        let user_dur = match self.config.limit {
            Some(LoopLimit::Duration { duration_ms }) => Some(duration_ms),
            _ => None,
        };
        match (user_dur, self.config.hard_max_duration_ms) {
            (Some(left), Some(right)) => Some(left.min(right)),
            (Some(left), None) => Some(left),
            (None, Some(right)) => Some(right),
            (None, None) => None,
        }
    }

    fn check_limits_locked(&mut self, now_unix_ms: u64) -> Option<LoopStopReason> {
        if !self.active {
            return Some(
                self.stop_reason
                    .clone()
                    .unwrap_or(LoopStopReason::CancelledByUser),
            );
        }

        let elapsed_ms = now_unix_ms.saturating_sub(self.started_at_unix_ms);
        if let Some(limit_ms) = self.effective_duration_limit_ms() {
            if elapsed_ms >= limit_ms {
                let reason = LoopStopReason::DurationExpired {
                    elapsed_ms,
                    limit_ms,
                };
                self.active = false;
                self.stop_reason = Some(reason.clone());
                return Some(reason);
            }
        }

        if let Some(LoopLimit::Iterations { max_iterations }) = self.config.limit {
            if self.completed_iterations >= max_iterations {
                let reason = LoopStopReason::IterationLimitReached {
                    completed_iterations: self.completed_iterations,
                };
                self.active = false;
                self.stop_reason = Some(reason.clone());
                return Some(reason);
            }
        }

        if self.completed_iterations >= self.config.hard_max_iterations {
            let reason = LoopStopReason::HardIterationCapReached {
                completed_iterations: self.completed_iterations,
            };
            self.active = false;
            self.stop_reason = Some(reason.clone());
            return Some(reason);
        }

        None
    }
}

/// Bounded `/loop` controller enforcing iteration caps, wall-clock deadlines, and
/// `--while` / `--until` continue conditions before each iteration.
pub struct LoopController {
    state: RwLock<LoopInnerState>,
}

impl LoopController {
    /// Start a new validated [`LoopController`] at `started_at_unix_ms`.
    pub fn start(config: LoopConfig, started_at_unix_ms: u64) -> Result<Self, MiddlewareError> {
        config.validate()?;
        Ok(Self {
            state: RwLock::new(LoopInnerState {
                config,
                started_at_unix_ms,
                completed_iterations: 0,
                active: true,
                stop_reason: None,
            }),
        })
    }

    /// Construct a [`LoopController`] directly from a [`ParsedLoopCommand`].
    pub fn from_parsed(
        parsed: ParsedLoopCommand,
        hard_max_iterations: u32,
        hard_max_duration_ms: Option<u64>,
        started_at_unix_ms: u64,
    ) -> Result<Self, MiddlewareError> {
        Self::start(
            LoopConfig {
                limit: parsed.limit,
                hard_max_iterations,
                hard_max_duration_ms,
                condition: parsed.condition,
                prompt: parsed.prompt,
            },
            started_at_unix_ms,
        )
    }

    /// Returns `true` while the loop has not yet stopped or been cancelled.
    pub fn is_active(&self) -> bool {
        self.state.read().is_ok_and(|guard| guard.active)
    }

    /// Number of iterations started/completed so far.
    pub fn completed_iterations(&self) -> u32 {
        self.state
            .read()
            .map_or(0, |guard| guard.completed_iterations)
    }

    /// Cancel the loop cleanly on user interrupt.
    pub fn cancel(&self) {
        if let Ok(mut guard) = self.state.write() {
            if guard.active {
                guard.active = false;
                guard.stop_reason = Some(LoopStopReason::CancelledByUser);
            }
        }
    }

    /// Inspect current status without advancing the loop.
    pub fn snapshot(&self, now_unix_ms: u64) -> LoopStatusSnapshot {
        let Ok(guard) = self.state.read() else {
            return LoopStatusSnapshot {
                active: false,
                completed_iterations: 0,
                effective_max_iterations: 0,
                elapsed_ms: 0,
                remaining_ms: None,
                condition_summary: None,
                stop_reason: None,
            };
        };
        let elapsed_ms = now_unix_ms.saturating_sub(guard.started_at_unix_ms);
        let remaining_ms = guard
            .effective_duration_limit_ms()
            .map(|limit| limit.saturating_sub(elapsed_ms));
        LoopStatusSnapshot {
            active: guard.active,
            completed_iterations: guard.completed_iterations,
            effective_max_iterations: guard.effective_max_iterations(),
            elapsed_ms,
            remaining_ms,
            condition_summary: guard
                .config
                .condition
                .as_ref()
                .map(LoopConditionSpec::describe),
            stop_reason: guard.stop_reason.clone(),
        }
    }

    /// Check wall-clock guard, iteration bounds, and optional `--while`/`--until` condition
    /// before admitting the next iteration.
    ///
    /// Releases internal locks before awaiting `evaluator.evaluate(...)`.
    pub async fn next_iteration(
        &self,
        now_unix_ms: u64,
        evaluator: Option<&dyn LoopConditionEvaluator>,
    ) -> LoopStepDecision {
        // Phase 1: check budget/wall-clock limits BEFORE running any condition command.
        let condition_to_eval = {
            let Ok(mut guard) = self.state.write() else {
                return LoopStepDecision::Stop {
                    reason: LoopStopReason::ConditionError {
                        message: "loop controller lock poisoned".to_owned(),
                    },
                };
            };
            if let Some(reason) = guard.check_limits_locked(now_unix_ms) {
                return LoopStepDecision::Stop { reason };
            }
            guard.config.condition.clone()
        };

        // Phase 2: evaluate optional `--while` / `--until` condition without holding lock.
        if let Some(spec) = condition_to_eval {
            let Some(eval) = evaluator else {
                let reason = LoopStopReason::ConditionError {
                    message: format!(
                        "Loop condition `{}` configured without a LoopConditionEvaluator (fail-closed).",
                        preview_sanitized(&spec.command)
                    ),
                };
                if let Ok(mut guard) = self.state.write() {
                    guard.active = false;
                    guard.stop_reason = Some(reason.clone());
                }
                return LoopStepDecision::Stop { reason };
            };
            let outcome = eval.evaluate(&spec).await;
            match interpret_condition_outcome(&spec, outcome) {
                LoopConditionVerdict::Continue => {}
                LoopConditionVerdict::Halt { message } => {
                    let reason = LoopStopReason::ConditionHalted { message };
                    if let Ok(mut guard) = self.state.write() {
                        guard.active = false;
                        guard.stop_reason = Some(reason.clone());
                    }
                    return LoopStepDecision::Stop { reason };
                }
                LoopConditionVerdict::Error { message } => {
                    let reason = LoopStopReason::ConditionError { message };
                    if let Ok(mut guard) = self.state.write() {
                        guard.active = false;
                        guard.stop_reason = Some(reason.clone());
                    }
                    return LoopStepDecision::Stop { reason };
                }
                LoopConditionVerdict::Aborted => {
                    let reason = LoopStopReason::Aborted;
                    if let Ok(mut guard) = self.state.write() {
                        guard.active = false;
                        guard.stop_reason = Some(reason.clone());
                    }
                    return LoopStepDecision::Stop { reason };
                }
            }
        }

        // Phase 3: re-verify active state AND hard iteration/duration bounds atomically
        // before committing the iteration counter (TOCTOU-free across concurrent callers).
        let Ok(mut guard) = self.state.write() else {
            return LoopStepDecision::Stop {
                reason: LoopStopReason::ConditionError {
                    message: "loop controller lock poisoned".to_owned(),
                },
            };
        };
        if let Some(reason) = guard.check_limits_locked(now_unix_ms) {
            return LoopStepDecision::Stop { reason };
        }
        guard.completed_iterations = guard.completed_iterations.saturating_add(1);
        let iteration = guard.completed_iterations;
        let max_iters = guard.effective_max_iterations();
        let remaining_iterations = Some(max_iters.saturating_sub(iteration));
        let elapsed_ms = now_unix_ms.saturating_sub(guard.started_at_unix_ms);
        let remaining_ms = guard
            .effective_duration_limit_ms()
            .map(|limit| limit.saturating_sub(elapsed_ms));

        LoopStepDecision::RunIteration {
            iteration,
            prompt: guard.config.prompt.clone(),
            remaining_iterations,
            remaining_ms,
        }
    }
}

fn take_loop_limit(input: &str) -> Result<(Option<LoopLimit>, &str), MiddlewareError> {
    let first_ws = input.find(char::is_whitespace);
    let (first_token, rest) = match first_ws {
        Some(pos) => (
            input.get(..pos).unwrap_or(input),
            input.get(pos..).unwrap_or("").trim_start(),
        ),
        None => (input, ""),
    };

    let first_byte = first_token.bytes().next();
    let looks_like_limit = match first_byte {
        Some(byte) if byte.is_ascii_digit() => true,
        Some(b'+' | b'-') => first_token
            .as_bytes()
            .get(1)
            .copied()
            .is_some_and(|second| second.is_ascii_digit()),
        _ => false,
    };
    if !looks_like_limit {
        return Ok((None, input));
    }

    let lower = first_token.to_ascii_lowercase();
    if lower.bytes().all(|byte| byte.is_ascii_digit()) {
        // Bare integer: duration if followed by a time unit token ("10 minutes"), else iteration count.
        if !rest.is_empty() {
            let unit_end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            let unit_tok = rest.get(..unit_end).unwrap_or("").to_ascii_lowercase();
            if let Some(unit_ms) = time_unit_ms(&unit_tok) {
                let amount = parse_positive_u64(&lower, "Loop duration must be positive.")?;
                let duration_ms = amount.checked_mul(unit_ms).ok_or_else(|| {
                    MiddlewareError::InvalidLoopCommand("Loop duration overflows.".to_owned())
                })?;
                if duration_ms > MAX_LOOP_DURATION_MS {
                    return Err(MiddlewareError::InvalidLoopCommand(format!(
                        "Loop duration exceeds max {MAX_LOOP_DURATION_MS} ms."
                    )));
                }
                let after_unit = rest.get(unit_end..).unwrap_or("").trim_start();
                return Ok((Some(LoopLimit::Duration { duration_ms }), after_unit));
            }
        }
        let amount = parse_positive_u64(&lower, "Loop count must be a positive integer.")?;
        let max_iterations = u32::try_from(amount).map_err(|_| {
            MiddlewareError::InvalidLoopCommand(format!(
                "Loop count must be within 1..={MAX_LOOP_ITERATIONS}."
            ))
        })?;
        if max_iterations > MAX_LOOP_ITERATIONS {
            return Err(MiddlewareError::InvalidLoopCommand(format!(
                "Loop count must be within 1..={MAX_LOOP_ITERATIONS}."
            )));
        }
        return Ok((Some(LoopLimit::Iterations { max_iterations }), rest));
    }

    if let Some(duration_ms) = parse_compound_loop_duration(&lower)? {
        return Ok((Some(LoopLimit::Duration { duration_ms }), rest));
    }

    Err(MiddlewareError::InvalidLoopCommand(LOOP_USAGE.to_owned()))
}

fn parse_compound_loop_duration(token: &str) -> Result<Option<u64>, MiddlewareError> {
    let bytes = token.as_bytes();
    if !bytes.first().is_some_and(u8::is_ascii_digit) {
        return Ok(None);
    }
    let mut idx = 0usize;
    let mut total_ms: u64 = 0;
    let mut segments = 0usize;

    while idx < bytes.len() {
        let num_start = idx;
        while bytes.get(idx).is_some_and(u8::is_ascii_digit) {
            idx = idx.saturating_add(1);
        }
        if idx == num_start {
            return Ok(None);
        }
        let unit_start = idx;
        while bytes.get(idx).is_some_and(u8::is_ascii_alphabetic) {
            idx = idx.saturating_add(1);
        }
        if idx == unit_start {
            return Ok(None);
        }
        let amount_str = token.get(num_start..unit_start).unwrap_or("");
        let unit_str = token.get(unit_start..idx).unwrap_or("");
        let Some(unit_ms) = time_unit_ms(unit_str) else {
            return Err(MiddlewareError::InvalidLoopCommand(
                "Loop duration unit must be seconds, minutes, or hours.".to_owned(),
            ));
        };
        let amount = parse_positive_u64(amount_str, "Loop duration must be positive.")?;
        let seg_ms = amount.checked_mul(unit_ms).ok_or_else(|| {
            MiddlewareError::InvalidLoopCommand("Loop duration overflows.".to_owned())
        })?;
        total_ms = total_ms.checked_add(seg_ms).ok_or_else(|| {
            MiddlewareError::InvalidLoopCommand("Loop duration overflows.".to_owned())
        })?;
        segments = segments.saturating_add(1);
    }

    if segments == 0 || total_ms == 0 {
        return Err(MiddlewareError::InvalidLoopCommand(
            "Loop duration must be positive.".to_owned(),
        ));
    }
    if total_ms > MAX_LOOP_DURATION_MS {
        return Err(MiddlewareError::InvalidLoopCommand(format!(
            "Loop duration exceeds max {MAX_LOOP_DURATION_MS} ms."
        )));
    }
    Ok(Some(total_ms))
}

fn time_unit_ms(unit: &str) -> Option<u64> {
    match unit {
        "s" | "sec" | "secs" | "second" | "seconds" => Some(1_000),
        "m" | "min" | "mins" | "minute" | "minutes" => Some(60_000),
        "h" | "hr" | "hrs" | "hour" | "hours" => Some(3_600_000),
        _ => None,
    }
}

fn parse_positive_u64(raw: &str, err_msg: &str) -> Result<u64, MiddlewareError> {
    let val = raw
        .parse::<u64>()
        .map_err(|_| MiddlewareError::InvalidLoopCommand(err_msg.to_owned()))?;
    if val == 0 {
        return Err(MiddlewareError::InvalidLoopCommand(err_msg.to_owned()));
    }
    Ok(val)
}

fn take_loop_condition(input: &str) -> Result<(Option<LoopConditionSpec>, &str), MiddlewareError> {
    let mut rest = input.trim_start();
    let mut condition: Option<LoopConditionSpec> = None;

    while rest.starts_with("--") {
        let name_end = rest
            .find(|ch: char| ch.is_whitespace() || ch == '=')
            .unwrap_or(rest.len());
        let name = rest.get(..name_end).unwrap_or("");
        let kind = match name {
            "--while" => LoopConditionKind::While,
            "--until" => LoopConditionKind::Until,
            other => {
                return Err(MiddlewareError::InvalidLoopCommand(format!(
                    "Unknown /loop flag {other}. {LOOP_USAGE}"
                )));
            }
        };
        if condition.is_some() {
            return Err(MiddlewareError::InvalidLoopCommand(
                "Use only one of --while or --until.".to_owned(),
            ));
        }

        let after_name = rest.get(name_end..).unwrap_or("");
        let value_text = after_name
            .strip_prefix('=')
            .unwrap_or(after_name)
            .trim_start();
        if value_text.is_empty() || value_text.starts_with('-') {
            return Err(MiddlewareError::InvalidLoopCommand(format!(
                "{name} needs a shell command. Quote it when it contains spaces: /loop {name} 'cargo test'."
            )));
        }
        let (word, remaining) = read_shell_word(value_text, name)?;
        let spec = LoopConditionSpec::new(kind, word, DEFAULT_LOOP_CONDITION_TIMEOUT_MS)?;
        condition = Some(spec);
        rest = remaining.trim_start();
    }

    Ok((condition, rest.trim()))
}

fn read_shell_word<'input>(
    input: &'input str,
    flag_name: &str,
) -> Result<(String, &'input str), MiddlewareError> {
    let mut chars = input.char_indices().peekable();
    let mut out = String::new();
    let mut quote: Option<char> = None;
    let mut end_idx = input.len();

    while let Some((idx, ch)) = chars.next() {
        match quote {
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    out.push(ch);
                }
            }
            Some('"') => {
                if ch == '"' {
                    quote = None;
                } else if ch == '\\' {
                    if let Some((_, escaped)) = chars.next() {
                        out.push(escaped);
                    } else {
                        return Err(MiddlewareError::InvalidLoopCommand(format!(
                            "{flag_name} has an unterminated quote."
                        )));
                    }
                } else {
                    out.push(ch);
                }
            }
            None => {
                if ch.is_whitespace() {
                    end_idx = idx;
                    break;
                }
                if ch == '\'' || ch == '"' {
                    quote = Some(ch);
                } else if ch == '\\' {
                    if let Some((_, escaped)) = chars.next() {
                        out.push(escaped);
                    } else {
                        out.push('\\');
                    }
                } else {
                    out.push(ch);
                }
            }
            Some(_) => {}
        }
    }

    if quote.is_some() {
        return Err(MiddlewareError::InvalidLoopCommand(format!(
            "{flag_name} has an unterminated quote."
        )));
    }
    let remainder = input.get(end_idx..).unwrap_or("");
    Ok((out, remainder))
}

fn preview_sanitized(raw: &str) -> String {
    let sanitized = sanitize_terminal_text(raw);
    let single_line = sanitized
        .split_whitespace()
        .collect::<Vec<&str>>()
        .join(" ");
    if single_line.chars().count() <= MAX_CONDITION_PREVIEW_CHARS {
        return single_line;
    }
    let prefix: String = single_line
        .chars()
        .take(MAX_CONDITION_PREVIEW_CHARS)
        .collect();
    format!("{prefix}...")
}

fn first_non_empty_line(raw: &str) -> Option<&str> {
    raw.lines().map(str::trim).find(|line| !line.is_empty())
}

fn format_timeout_ms(timeout_ms: u64) -> String {
    if timeout_ms > 0 && timeout_ms.is_multiple_of(1_000) {
        format!("{}s", timeout_ms / 1_000)
    } else {
        format!("{timeout_ms}ms")
    }
}
