//! Hard token, wall-clock (`--max-time`), and USD-cost (`--warn-cost`, `--max-cost`)
//! budget accounting for [`crate::GoalController`].
//!
//! All currency values use exact integer micro-dollars (`1 USD = 1_000_000 micros`) and
//! checked/saturating integer arithmetic (`CS-36`) so cost cutoffs are 100% deterministic.

use serde::{Deserialize, Serialize};

use crate::error::MiddlewareError;

/// Exact micro-dollars per US dollar (`$1.00 = 1_000_000` micro-USD).
pub const MICROS_PER_USD: u64 = 1_000_000;

/// Default maximum autonomous continuation turns per goal (`CS-37`).
pub const DEFAULT_MAX_GOAL_CONTINUATION_TURNS: u32 = 64;

/// Hard upper bound on autonomous continuation turns per goal (`CS-37`).
pub const MAX_GOAL_CONTINUATION_TURNS: u32 = 512;

/// Default consecutive no-progress turns before the circuit breaker trips.
pub const DEFAULT_NO_PROGRESS_LIMIT: u32 = 2;

/// Hard upper bound on wall-clock duration budgets (7 days in milliseconds, `CS-37`).
pub const MAX_GOAL_WALL_CLOCK_MS: u64 = 7 * 24 * 3_600 * 1_000;

/// Hard upper bound on parsed USD cost budgets ($100,000 in micro-USD, `CS-37`).
pub const MAX_GOAL_COST_MICROS_USD: u64 = 100_000 * MICROS_PER_USD;

/// Hard budget configuration for [`crate::GoalController`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalBudgetConfig {
    /// Optional hard token ceiling (`input + cache_write + output` delta).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// Optional hard wall-clock ceiling in milliseconds (`--max-time`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wall_clock_ms: Option<u64>,
    /// Optional one-shot warning threshold in micro-USD (`--warn-cost`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warn_cost_micros_usd: Option<u64>,
    /// Optional hard spend cutoff in micro-USD (`--max-cost`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_micros_usd: Option<u64>,
    /// Hard cap on autonomous continuation turns (`1..=MAX_GOAL_CONTINUATION_TURNS`).
    pub max_continuation_turns: u32,
    /// Consecutive no-progress continuation turns required to trip the circuit breaker (`>= 1`).
    pub max_consecutive_no_progress_turns: u32,
}

impl Default for GoalBudgetConfig {
    fn default() -> Self {
        Self {
            max_tokens: None,
            max_wall_clock_ms: None,
            warn_cost_micros_usd: None,
            max_cost_micros_usd: None,
            max_continuation_turns: DEFAULT_MAX_GOAL_CONTINUATION_TURNS,
            max_consecutive_no_progress_turns: DEFAULT_NO_PROGRESS_LIMIT,
        }
    }
}

impl GoalBudgetConfig {
    /// Validate all configured bounds fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), MiddlewareError> {
        if let Some(tokens) = self.max_tokens {
            if tokens == 0 {
                return Err(MiddlewareError::InvalidConstraint(
                    "goal max_tokens must be > 0".to_owned(),
                ));
            }
        }
        if let Some(wall_ms) = self.max_wall_clock_ms {
            if wall_ms == 0 || wall_ms > MAX_GOAL_WALL_CLOCK_MS {
                return Err(MiddlewareError::InvalidConstraint(format!(
                    "goal max_wall_clock_ms must be within 1..={MAX_GOAL_WALL_CLOCK_MS}"
                )));
            }
        }
        if let Some(warn_cost) = self.warn_cost_micros_usd {
            if warn_cost == 0 || warn_cost > MAX_GOAL_COST_MICROS_USD {
                return Err(MiddlewareError::InvalidConstraint(format!(
                    "goal warn_cost_micros_usd must be within 1..={MAX_GOAL_COST_MICROS_USD}"
                )));
            }
        }
        if let Some(max_cost) = self.max_cost_micros_usd {
            if max_cost == 0 || max_cost > MAX_GOAL_COST_MICROS_USD {
                return Err(MiddlewareError::InvalidConstraint(format!(
                    "goal max_cost_micros_usd must be within 1..={MAX_GOAL_COST_MICROS_USD}"
                )));
            }
        }
        if let (Some(warn_cost), Some(max_cost)) =
            (self.warn_cost_micros_usd, self.max_cost_micros_usd)
        {
            if warn_cost > max_cost {
                return Err(MiddlewareError::InvalidConstraint(format!(
                    "goal warn_cost ({}) must not exceed max_cost ({})",
                    format_usd_micros(warn_cost),
                    format_usd_micros(max_cost)
                )));
            }
        }
        if self.max_continuation_turns == 0
            || self.max_continuation_turns > MAX_GOAL_CONTINUATION_TURNS
        {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "goal max_continuation_turns must be within 1..={MAX_GOAL_CONTINUATION_TURNS}"
            )));
        }
        if self.max_consecutive_no_progress_turns == 0 {
            return Err(MiddlewareError::InvalidConstraint(
                "goal max_consecutive_no_progress_turns must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Incremental usage reported after a turn or tool step.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalUsageDelta {
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Cache-write tokens count toward goal token budgets (matching `oh-my-soup`'s `goalTokenDelta`).
    pub cache_write_tokens: u64,
    /// Cache-read tokens reuse warm prefixes and are excluded from new-work token delta.
    pub cache_read_tokens: u64,
    /// Additional wall-clock milliseconds to charge if explicit elapsed accounting is preferred
    /// over timestamp deltas (`0` means derive from `now_unix_ms`).
    pub elapsed_ms: u64,
    /// Incremental spend in micro-USD (`$1.00 = 1_000_000`).
    pub cost_micros_usd: u64,
}

impl GoalUsageDelta {
    /// Total billable new-work token delta (`input + cache_write + output`).
    pub const fn billable_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cache_write_tokens)
            .saturating_add(self.output_tokens)
    }
}

/// Structured hard budget breach that halts autonomous continuation immediately.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GoalBudgetBreach {
    TokenBudgetExceeded {
        used: u64,
        limit: u64,
    },
    WallClockExceeded {
        elapsed_ms: u64,
        limit_ms: u64,
    },
    CostCapExceeded {
        spent_micros_usd: u64,
        max_micros_usd: u64,
    },
    ContinuationTurnCapExceeded {
        turns: u32,
        max_turns: u32,
    },
}

impl GoalBudgetBreach {
    /// Render a clear human-readable budget-cutoff explanation.
    pub fn describe(&self) -> String {
        match self {
            Self::TokenBudgetExceeded { used, limit } => {
                format!("Goal token budget reached ({used} / {limit} tokens).")
            }
            Self::WallClockExceeded {
                elapsed_ms,
                limit_ms,
            } => {
                format!(
                    "Goal --max-time wall-clock budget reached ({elapsed_ms} ms / {limit_ms} ms)."
                )
            }
            Self::CostCapExceeded {
                spent_micros_usd,
                max_micros_usd,
            } => {
                format!(
                    "Goal --max-cost cap reached ({} / {}).",
                    format_usd_micros(*spent_micros_usd),
                    format_usd_micros(*max_micros_usd)
                )
            }
            Self::ContinuationTurnCapExceeded { turns, max_turns } => {
                format!("Goal continuation turn cap reached ({turns} / {max_turns} turns).")
            }
        }
    }
}

/// Result returned when flushing usage through [`crate::GoalController::record_usage`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalUsageReport {
    pub tokens_used: u64,
    pub elapsed_ms: u64,
    pub cost_micros_usd: u64,
    /// Emitted AT MOST ONCE when cumulative cost first reaches `warn_cost_micros_usd`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_warning: Option<String>,
    /// Populated when a hard token, wall-clock, or cost budget ceiling was reached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_breach: Option<GoalBudgetBreach>,
}

/// Parse a CLI `--max-time` duration string into milliseconds.
///
/// Accepts positive bare seconds (`"600"`), single-unit durations (`"30s"`, `"10m"`, `"2h"`),
/// or compound durations (`"1h30m"`, `"2m15s"`). Rejects zero, negative, fractional, or
/// overflowing inputs fail-closed.
pub fn parse_duration_ms(raw: &str) -> Result<u64, MiddlewareError> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return Err(MiddlewareError::InvalidConstraint(
            "duration must not be empty".to_owned(),
        ));
    }

    if trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
        let secs = trimmed.parse::<u64>().map_err(|_| {
            MiddlewareError::InvalidConstraint(format!("invalid duration seconds `{raw}`"))
        })?;
        if secs == 0 {
            return Err(MiddlewareError::InvalidConstraint(
                "duration must be > 0".to_owned(),
            ));
        }
        let ms = secs.checked_mul(1_000).ok_or_else(|| {
            MiddlewareError::InvalidConstraint(format!("duration `{raw}` overflows milliseconds"))
        })?;
        if ms > MAX_GOAL_WALL_CLOCK_MS {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "duration `{raw}` exceeds max {MAX_GOAL_WALL_CLOCK_MS} ms"
            )));
        }
        return Ok(ms);
    }

    let bytes = trimmed.as_bytes();
    let mut idx = 0usize;
    let mut total_ms: u64 = 0;
    let mut segments = 0usize;

    while idx < bytes.len() {
        let num_start = idx;
        while bytes.get(idx).is_some_and(u8::is_ascii_digit) {
            idx = idx.saturating_add(1);
        }
        if idx == num_start {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "invalid duration `{raw}`: expected positive seconds or e.g. `10m`, `1h30m`"
            )));
        }
        let amount = trimmed
            .get(num_start..idx)
            .ok_or_else(|| MiddlewareError::InvalidConstraint(format!("invalid duration `{raw}`")))?
            .parse::<u64>()
            .map_err(|_| {
                MiddlewareError::InvalidConstraint(format!("invalid duration amount in `{raw}`"))
            })?;
        if amount == 0 {
            return Err(MiddlewareError::InvalidConstraint(
                "duration components must be > 0".to_owned(),
            ));
        }

        let unit_start = idx;
        while bytes.get(idx).is_some_and(u8::is_ascii_alphabetic) {
            idx = idx.saturating_add(1);
        }
        let unit = trimmed.get(unit_start..idx).unwrap_or("");
        let unit_ms: u64 = match unit {
            "ms" => 1,
            "s" | "sec" | "secs" | "second" | "seconds" => 1_000,
            "m" | "min" | "mins" | "minute" | "minutes" => 60_000,
            "h" | "hr" | "hrs" | "hour" | "hours" => 3_600_000,
            _ => {
                return Err(MiddlewareError::InvalidConstraint(format!(
                    "unsupported duration unit `{unit}` in `{raw}` (expected ms, s, m, or h)"
                )));
            }
        };
        let part_ms = amount.checked_mul(unit_ms).ok_or_else(|| {
            MiddlewareError::InvalidConstraint(format!("duration `{raw}` overflows milliseconds"))
        })?;
        total_ms = total_ms.checked_add(part_ms).ok_or_else(|| {
            MiddlewareError::InvalidConstraint(format!("duration `{raw}` overflows milliseconds"))
        })?;
        segments = segments.saturating_add(1);
    }

    if segments == 0 || total_ms == 0 || total_ms > MAX_GOAL_WALL_CLOCK_MS {
        return Err(MiddlewareError::InvalidConstraint(format!(
            "duration `{raw}` out of allowed range 1..={MAX_GOAL_WALL_CLOCK_MS} ms"
        )));
    }
    Ok(total_ms)
}

/// Parse a CLI `--warn-cost` / `--max-cost` USD string (e.g. `"2.50"`, `"$0.05"`, `"10"`)
/// into exact integer micro-dollars (`1 USD = 1_000_000`) without floating-point rounding.
pub fn parse_usd_micros(raw: &str) -> Result<u64, MiddlewareError> {
    let trimmed = raw.trim();
    let unsigned = trimmed.strip_prefix('$').unwrap_or(trimmed).trim();
    if unsigned.is_empty() {
        return Err(MiddlewareError::InvalidConstraint(
            "USD cost must not be empty".to_owned(),
        ));
    }

    let (whole_str, frac_str) = match unsigned.split_once('.') {
        Some((whole, frac)) => {
            if frac.contains('.') {
                return Err(MiddlewareError::InvalidConstraint(format!(
                    "invalid USD amount `{raw}`"
                )));
            }
            (whole, frac)
        }
        None => (unsigned, ""),
    };

    if whole_str.is_empty() && frac_str.is_empty() {
        return Err(MiddlewareError::InvalidConstraint(format!(
            "invalid USD amount `{raw}`"
        )));
    }
    if !whole_str.bytes().all(|byte| byte.is_ascii_digit())
        || !frac_str.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err(MiddlewareError::InvalidConstraint(format!(
            "invalid USD amount `{raw}` (expected non-negative decimal USD)"
        )));
    }
    if frac_str.len() > 6 {
        return Err(MiddlewareError::InvalidConstraint(format!(
            "USD amount `{raw}` has more than 6 fractional digits"
        )));
    }

    let whole = if whole_str.is_empty() {
        0u64
    } else {
        whole_str.parse::<u64>().map_err(|_| {
            MiddlewareError::InvalidConstraint(format!("USD amount `{raw}` overflows"))
        })?
    };

    let mut frac_micros = 0u64;
    let mut scale = 100_000u64;
    for digit_byte in frac_str.bytes() {
        let digit = u64::from(digit_byte.saturating_sub(b'0'));
        frac_micros = frac_micros.saturating_add(digit.saturating_mul(scale));
        scale /= 10;
    }

    let total = whole
        .checked_mul(MICROS_PER_USD)
        .and_then(|val| val.checked_add(frac_micros))
        .ok_or_else(|| {
            MiddlewareError::InvalidConstraint(format!("USD amount `{raw}` overflows"))
        })?;
    if total == 0 || total > MAX_GOAL_COST_MICROS_USD {
        return Err(MiddlewareError::InvalidConstraint(format!(
            "USD amount `{raw}` must be > $0 and <= {}",
            format_usd_micros(MAX_GOAL_COST_MICROS_USD)
        )));
    }
    Ok(total)
}

/// Format integer micro-dollars deterministically (e.g. `1_500_000` -> `"$1.50"`, `2_500` -> `"$0.0025"`).
pub fn format_usd_micros(micros: u64) -> String {
    let dollars = micros / MICROS_PER_USD;
    let rem = micros % MICROS_PER_USD;
    if micros < 10_000 {
        let ten_thousandths = rem / 100;
        format!("${dollars}.{ten_thousandths:04}")
    } else {
        let cents = rem / 10_000;
        format!("${dollars}.{cents:02}")
    }
}
