//! Prewalk complexity & routing classifier (`auto-prewalk/classifier.ts` parity).
//!
//! Routes incoming user requests into:
//! - [`PrewalkRoute::Prewalk`]: front-loaded reasoning where a planning model drafts a
//!   checklist/plan before handing off execution to a faster edit model.
//! - [`PrewalkRoute::Primary`]: continuous high-complexity reasoning best kept on the primary model.
//! - [`PrewalkRoute::Direct`]: simple/low-signal requests that need no prewalk overhead.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::MiddlewareError;

/// Default minimum `P(prewalk)` in basis points (`7_000` = 0.70) required to auto-arm prewalk.
pub const AUTO_PREWALK_MIN_PROBABILITY_BPS: u16 = 7_000;

/// Maximum probability sum drift tolerated in basis points (`10` bps = 0.1%).
const PROBABILITY_SUM_TOLERANCE_BPS: u16 = 10;

/// Target route selected by a [`PrewalkComplexityClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrewalkRoute {
    Prewalk,
    Primary,
    Direct,
}

impl PrewalkRoute {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prewalk => "prewalk",
            Self::Primary => "primary",
            Self::Direct => "direct",
        }
    }
}

/// Input context evaluated by [`PrewalkComplexityClassifier`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewalkClassificationInput {
    pub request: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_request: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_response: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_touched_files: Option<usize>,
}

/// Validated calibrated routing decision emitted by [`PrewalkComplexityClassifier`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrewalkClassificationDecision {
    pub route: PrewalkRoute,
    pub prewalk_probability_bps: u16,
    pub primary_probability_bps: u16,
    pub direct_probability_bps: u16,
    pub confidence_bps: u16,
    /// `true` iff `route == Prewalk && prewalk_probability_bps >= min_probability_bps`.
    pub should_arm: bool,
    pub rationale: String,
}

impl PrewalkClassificationDecision {
    /// Validate probability calibration fail-closed (`sum ~= 10_000 bps` and winning route
    /// carries the maximum probability) before computing `should_arm`.
    pub fn from_probabilities(
        route: PrewalkRoute,
        prewalk_probability_bps: u16,
        primary_probability_bps: u16,
        direct_probability_bps: u16,
        confidence_bps: u16,
        min_probability_bps: u16,
        rationale: impl Into<String>,
    ) -> Result<Self, MiddlewareError> {
        if prewalk_probability_bps > 10_000
            || primary_probability_bps > 10_000
            || direct_probability_bps > 10_000
            || confidence_bps > 10_000
            || min_probability_bps > 10_000
        {
            return Err(MiddlewareError::InvalidConstraint(
                "prewalk classifier probabilities and confidence must be within 0..=10000 bps"
                    .to_owned(),
            ));
        }

        let sum = u32::from(prewalk_probability_bps)
            .saturating_add(u32::from(primary_probability_bps))
            .saturating_add(u32::from(direct_probability_bps));
        let diff = sum.abs_diff(10_000);
        if diff > u32::from(PROBABILITY_SUM_TOLERANCE_BPS) {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "prewalk classifier probabilities must sum to 10000 bps (got {sum})"
            )));
        }

        let winning_prob = match route {
            PrewalkRoute::Prewalk => prewalk_probability_bps,
            PrewalkRoute::Primary => primary_probability_bps,
            PrewalkRoute::Direct => direct_probability_bps,
        };
        let max_prob = prewalk_probability_bps
            .max(primary_probability_bps)
            .max(direct_probability_bps);
        if winning_prob < max_prob {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "prewalk classifier route `{}` probability {winning_prob} is lower than max {max_prob}",
                route.as_str()
            )));
        }

        let should_arm =
            route == PrewalkRoute::Prewalk && prewalk_probability_bps >= min_probability_bps;

        Ok(Self {
            route,
            prewalk_probability_bps,
            primary_probability_bps,
            direct_probability_bps,
            confidence_bps,
            should_arm,
            rationale: rationale.into(),
        })
    }
}

/// Pluggable complexity classifier deciding whether a task benefits from one-shot prewalk.
#[async_trait]
pub trait PrewalkComplexityClassifier: Send + Sync {
    async fn classify(
        &self,
        input: &PrewalkClassificationInput,
    ) -> Result<PrewalkClassificationDecision, MiddlewareError>;
}

/// Deterministic zero-I/O heuristic classifier for offline and default auto-prewalk routing.
#[derive(Debug, Clone)]
pub struct HeuristicPrewalkClassifier {
    min_probability_bps: u16,
}

impl Default for HeuristicPrewalkClassifier {
    fn default() -> Self {
        Self {
            min_probability_bps: AUTO_PREWALK_MIN_PROBABILITY_BPS,
        }
    }
}

impl HeuristicPrewalkClassifier {
    /// Construct a heuristic classifier with a custom arming threshold (`0..=10_000` bps).
    pub fn new(min_probability_bps: u16) -> Result<Self, MiddlewareError> {
        if min_probability_bps > 10_000 {
            return Err(MiddlewareError::InvalidConstraint(format!(
                "min_probability_bps {min_probability_bps} exceeds 10000"
            )));
        }
        Ok(Self {
            min_probability_bps,
        })
    }

    /// Evaluate the request synchronously.
    pub fn classify_sync(
        &self,
        input: &PrewalkClassificationInput,
    ) -> Result<PrewalkClassificationDecision, MiddlewareError> {
        let trimmed = input.request.trim();
        let lower = trimmed.to_ascii_lowercase();
        let word_count = trimmed.split_whitespace().count();

        // 1. Low-signal or very short acknowledgements -> Direct.
        if word_count <= 3
            || matches!(
                lower.as_str(),
                "ok" | "okay" | "yes" | "no" | "thanks" | "continue" | "go ahead" | "looks good"
            )
        {
            return PrewalkClassificationDecision::from_probabilities(
                PrewalkRoute::Direct,
                500,
                1_000,
                8_500,
                8_500,
                self.min_probability_bps,
                "short or low-signal request suited for direct execution",
            );
        }

        // 2. Open-ended debugging / root-cause investigation -> Primary (reasoning throughout).
        let investigation_signals = [
            "debug",
            "investigate",
            "intermittent",
            "flaky",
            "race condition",
            "why does",
            "root cause",
            "diagnose",
            "bisect",
        ]
        .iter()
        .filter(|kw| lower.contains(**kw))
        .count();

        // 3. Front-loaded multi-file implementation/refactor/migration signals -> Prewalk.
        let prewalk_signals = [
            "refactor",
            "migrate",
            "implement",
            "add support",
            "across",
            "multiple files",
            "architecture",
            "scaffold",
            "wire",
            "deliverables",
            "checklist",
            "step-by-step",
            "module",
        ]
        .iter()
        .filter(|kw| lower.contains(**kw))
        .count();

        let touched_files = input.estimated_touched_files.unwrap_or(0);
        let multi_line_spec = trimmed.lines().count() >= 4 || word_count >= 35;

        if investigation_signals > 0 && prewalk_signals == 0 && touched_files <= 2 {
            return PrewalkClassificationDecision::from_probabilities(
                PrewalkRoute::Primary,
                1_500,
                7_500,
                1_000,
                7_500,
                self.min_probability_bps,
                "exploratory debugging benefits from sustained primary-model reasoning",
            );
        }

        let signal_count = u16::try_from(prewalk_signals.min(4)).unwrap_or(4);
        let prewalk_score: u16 = signal_count
            .saturating_mul(1_500)
            .saturating_add(if touched_files >= 3 { 2_500 } else { 0 })
            .saturating_add(if multi_line_spec { 1_500 } else { 0 });

        if prewalk_score >= 3_000 {
            let prewalk_bps = (5_500u16.saturating_add(prewalk_score / 2)).min(9_200);
            let remaining = 10_000u16.saturating_sub(prewalk_bps);
            let primary_bps = remaining.saturating_mul(7) / 10;
            let direct_bps = remaining.saturating_sub(primary_bps);
            return PrewalkClassificationDecision::from_probabilities(
                PrewalkRoute::Prewalk,
                prewalk_bps,
                primary_bps,
                direct_bps,
                prewalk_bps,
                self.min_probability_bps,
                "structured multi-step/multi-file change benefits from upfront prewalk planning",
            );
        }

        // Default moderate question / single-file tweak -> Direct.
        PrewalkClassificationDecision::from_probabilities(
            PrewalkRoute::Direct,
            2_000,
            2_000,
            6_000,
            6_000,
            self.min_probability_bps,
            "localized request does not require upfront model handoff",
        )
    }
}

#[async_trait]
impl PrewalkComplexityClassifier for HeuristicPrewalkClassifier {
    async fn classify(
        &self,
        input: &PrewalkClassificationInput,
    ) -> Result<PrewalkClassificationDecision, MiddlewareError> {
        self.classify_sync(input)
    }
}
