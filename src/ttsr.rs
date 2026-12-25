//! Time-Traveling Stream Rules (`TtsrRuleEngine`) — deterministic, bounded regex/pattern
//! rule engine producing immutable [`MiddlewareProposal`]s and [`PromptContribution`]s
//! (RFC-0001 §4.4 Slot 5, R15).

use std::{cmp::Reverse, collections::VecDeque, sync::RwLock};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, BranchId, ContentDigest, ExecutionContextScope, MiddlewareProposal, ModuleIdentity,
    PromptContribution, PromptRegion, SessionId, ToolInvocation, TrustClass,
};
use oms_sdk::{Middleware, SdkError};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};

use crate::error::MiddlewareError;

/// Default maximum rules permitted in a single [`TtsrRuleEngine`].
pub const DEFAULT_MAX_RULES: usize = 64;

/// Default maximum UTF-8 bytes scanned per evaluation (64 KiB).
pub const DEFAULT_MAX_INPUT_BYTES: usize = 64 * 1024;

/// Default maximum matching rules collected per evaluation.
pub const DEFAULT_MAX_MATCHES_PER_EVAL: usize = 16;

/// Default compiled regex size cap (256 KiB).
pub const DEFAULT_REGEX_SIZE_LIMIT: usize = 256 * 1024;

/// Maximum queued prompt contributions retained across all scopes.
pub const DEFAULT_MAX_QUEUED_CONTRIBUTIONS_TOTAL: usize = 256;

/// Maximum queued prompt contributions retained for any single scope.
pub const DEFAULT_MAX_QUEUED_CONTRIBUTIONS_PER_SCOPE: usize = 32;

const fn default_fail_closed_on_truncation() -> bool {
    true
}

/// Bounded execution limits for [`TtsrRuleEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrLimits {
    pub max_rules: usize,
    pub max_input_bytes: usize,
    pub max_matches_per_eval: usize,
    pub regex_size_limit_bytes: usize,
    /// When `true` (default), `before_tool_authorize` fails closed with `DenyEffect`
    /// whenever input exceeds `max_input_bytes` (is truncated) and any `DenyEffect` rule is registered.
    #[serde(default = "default_fail_closed_on_truncation")]
    pub fail_closed_on_truncation: bool,
}

impl Default for TtsrLimits {
    fn default() -> Self {
        Self {
            max_rules: DEFAULT_MAX_RULES,
            max_input_bytes: DEFAULT_MAX_INPUT_BYTES,
            max_matches_per_eval: DEFAULT_MAX_MATCHES_PER_EVAL,
            regex_size_limit_bytes: DEFAULT_REGEX_SIZE_LIMIT,
            fail_closed_on_truncation: true,
        }
    }
}

/// Immutable action emitted when a [`TtsrRule`] matches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TtsrAction {
    /// Emit [`MiddlewareProposal::DenyEffect`].
    DenyEffect { reason: String, hard_denial: bool },
    /// Emit [`MiddlewareProposal::ContributePrompt`] + [`PromptContribution`].
    ContributePrompt {
        placement: PromptRegion,
        content: String,
        provenance: String,
    },
    /// Emit [`MiddlewareProposal::RewriteToolArguments`] (invalidates prior approvals per R15).
    RewriteToolArguments {
        new_arguments_json: serde_json::Value,
        reason: String,
    },
}

/// Declarative pattern/regex rule specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtsrRule {
    pub rule_id: String,
    /// Higher priority evaluates first; ties break lexicographically by `rule_id`.
    pub priority: i32,
    /// Regular expression pattern compiled with bounded size limits.
    pub pattern: String,
    /// Optional allow-list of `tool_id`s this rule applies to (`None` applies to all).
    #[serde(default)]
    pub tool_filter: Option<Vec<String>>,
    /// Immutable action produced on match.
    pub action: TtsrAction,
}

#[derive(Debug)]
struct CompiledTtsrRule {
    rule: TtsrRule,
    regex: Regex,
}

/// Result of evaluating text or a [`ToolInvocation`] against [`TtsrRuleEngine`].
#[derive(Debug, Clone, PartialEq)]
pub struct TtsrEvaluation {
    pub matched_rule_ids: Vec<String>,
    pub proposals: Vec<MiddlewareProposal>,
    pub prompt_contributions: Vec<PromptContribution>,
    pub input_truncated: bool,
}

/// Deterministic, bounded TTSR rule engine implementing [`oms_sdk::Middleware`].
pub struct TtsrRuleEngine {
    middleware_id: String,
    module_identity: ModuleIdentity,
    limits: TtsrLimits,
    rules: Vec<CompiledTtsrRule>,
    /// Bounded cache of triggered prompt contributions for `Middleware::contribute_prompt`.
    queued_contributions: RwLock<VecDeque<PromptContribution>>,
}

impl TtsrRuleEngine {
    /// Create a fresh bounded [`TtsrRuleEngine`].
    pub fn new(module_identity: ModuleIdentity, limits: TtsrLimits) -> Self {
        Self {
            middleware_id: "oms/middleware-core/ttsr".to_owned(),
            module_identity,
            limits,
            rules: Vec::new(),
            queued_contributions: RwLock::new(VecDeque::new()),
        }
    }

    /// Returns `true` if at least one [`TtsrAction::DenyEffect`] rule is registered.
    pub fn has_deny_rules(&self) -> bool {
        self.rules
            .iter()
            .any(|compiled| matches!(compiled.rule.action, TtsrAction::DenyEffect { .. }))
    }

    /// Current number of buffered prompt contributions across all scopes.
    pub fn queued_contribution_count(&self) -> usize {
        self.queued_contributions
            .read()
            .map_or(0, |queue| queue.len())
    }

    /// Register and compile a [`TtsrRule`], maintaining deterministic `(Reverse(priority), rule_id)` order.
    pub fn add_rule(&mut self, rule: TtsrRule) -> Result<(), MiddlewareError> {
        if self.rules.len() >= self.limits.max_rules {
            return Err(MiddlewareError::RuleLimitExceeded {
                max_rules: self.limits.max_rules,
            });
        }
        if rule.rule_id.trim().is_empty() {
            return Err(MiddlewareError::InvalidRule {
                rule_id: rule.rule_id,
                reason: "rule_id must not be empty".to_owned(),
            });
        }
        if self
            .rules
            .iter()
            .any(|compiled| compiled.rule.rule_id == rule.rule_id)
        {
            return Err(MiddlewareError::InvalidRule {
                rule_id: rule.rule_id,
                reason: "duplicate rule_id".to_owned(),
            });
        }

        let regex = RegexBuilder::new(&rule.pattern)
            .size_limit(self.limits.regex_size_limit_bytes)
            .dfa_size_limit(self.limits.regex_size_limit_bytes)
            .build()
            .map_err(|error| MiddlewareError::InvalidRule {
                rule_id: rule.rule_id.clone(),
                reason: format!("regex compilation failed: {error}"),
            })?;

        self.rules.push(CompiledTtsrRule { rule, regex });
        self.rules.sort_by(|left, right| {
            (Reverse(left.rule.priority), &left.rule.rule_id)
                .cmp(&(Reverse(right.rule.priority), &right.rule.rule_id))
        });
        Ok(())
    }

    /// Return ordered rule IDs in exact deterministic evaluation order.
    pub fn ordered_rule_ids(&self) -> Vec<&str> {
        self.rules
            .iter()
            .map(|compiled| compiled.rule.rule_id.as_str())
            .collect()
    }

    /// Evaluate arbitrary text against all rules with bounded scan length and match count.
    ///
    /// Security invariant: ALL [`TtsrAction::DenyEffect`] rules are evaluated FIRST without
    /// being subject to `max_matches_per_eval` saturation from non-deny rules.
    pub fn evaluate_text(
        &self,
        text: &str,
        tool_id: Option<&str>,
        scope: &ExecutionContextScope,
    ) -> TtsrEvaluation {
        self.evaluate_texts(&[text], tool_id, scope)
    }

    /// [`Self::evaluate_text`] for several forms of one input. A rule matches if it matches one.
    fn evaluate_texts(
        &self,
        texts: &[&str],
        tool_id: Option<&str>,
        scope: &ExecutionContextScope,
    ) -> TtsrEvaluation {
        let mut input_truncated = false;
        let bounded: Vec<&str> = texts
            .iter()
            .map(|text| {
                let (slice, truncated) = slice_utf8_bounded(text, self.limits.max_input_bytes);
                input_truncated |= truncated;
                slice
            })
            .collect();
        let matches_input = |compiled: &CompiledTtsrRule| -> bool {
            bounded.iter().any(|text| compiled.regex.is_match(text))
        };
        let mut matched_rule_ids = Vec::new();
        let mut proposals = Vec::new();
        let mut prompt_contributions = Vec::new();

        let matches_filter = |compiled: &CompiledTtsrRule| -> bool {
            if let Some(filter) = &compiled.rule.tool_filter {
                matches!(tool_id, Some(tid) if filter.iter().any(|allowed| allowed == tid))
            } else {
                true
            }
        };

        // Pass 1: Evaluate ALL `DenyEffect` rules first so non-deny matches can NEVER mask a deny rule.
        for compiled in &self.rules {
            let TtsrAction::DenyEffect {
                reason,
                hard_denial,
            } = &compiled.rule.action
            else {
                continue;
            };
            if !matches_filter(compiled) || !matches_input(compiled) {
                continue;
            }
            matched_rule_ids.push(compiled.rule.rule_id.clone());
            proposals.push(MiddlewareProposal::DenyEffect {
                reason: reason.clone(),
                hard_denial: *hard_denial,
            });
        }

        // Pass 2: Evaluate non-deny rules bounded by `max_matches_per_eval`.
        let mut non_deny_matches = 0usize;
        for compiled in &self.rules {
            if matches!(compiled.rule.action, TtsrAction::DenyEffect { .. }) {
                continue;
            }
            if non_deny_matches >= self.limits.max_matches_per_eval {
                break;
            }
            if !matches_filter(compiled) || !matches_input(compiled) {
                continue;
            }

            non_deny_matches += 1;
            matched_rule_ids.push(compiled.rule.rule_id.clone());
            match &compiled.rule.action {
                #[expect(
                    clippy::unreachable,
                    reason = "DenyEffect rules are skipped at the top of this loop"
                )]
                TtsrAction::DenyEffect { .. } => unreachable!("handled in pass 1"),
                TtsrAction::ContributePrompt {
                    placement,
                    content,
                    provenance,
                } => {
                    let digest = ContentDigest::sha256_of(content.as_bytes());
                    #[expect(
                        clippy::string_slice,
                        reason = "a SHA-256 hex digest is 64 ASCII bytes"
                    )]
                    #[expect(
                        clippy::expect_used,
                        reason = "the fallback is a non-empty literal well under the identifier length limit"
                    )]
                    let blob = BlobRef::new(format!(
                        "blob:ttsr:{}:{}",
                        compiled.rule.rule_id,
                        &digest.as_hex()[..16]
                    ))
                    .unwrap_or_else(|_| BlobRef::new("blob:ttsr:contribution").expect("valid"));
                    let contribution = PromptContribution {
                        module_identity: self.module_identity.clone(),
                        contribution_id: format!("ttsr-{}", compiled.rule.rule_id),
                        placement: *placement,
                        trust_class: TrustClass::TrustedStatic,
                        priority: compiled.rule.priority,
                        scope: scope.clone(),
                        content_ref: blob,
                        estimated_cost: (content.len() as u64).div_ceil(4).saturating_add(4),
                        provenance: provenance.clone(),
                    };
                    proposals.push(MiddlewareProposal::ContributePrompt(contribution.clone()));
                    prompt_contributions.push(contribution);
                }
                TtsrAction::RewriteToolArguments {
                    new_arguments_json,
                    reason,
                } => {
                    proposals.push(MiddlewareProposal::RewriteToolArguments {
                        new_arguments_json: new_arguments_json.clone(),
                        reason: reason.clone(),
                    });
                }
            }
        }

        TtsrEvaluation {
            matched_rule_ids,
            proposals,
            prompt_contributions,
            input_truncated,
        }
    }

    /// Evaluate a [`ToolInvocation`]'s serialized arguments against matching TTSR rules.
    ///
    /// JSON writes a tab as `\t` and a quote as `\"`, so `rm\s+-rf` would not see a command with a
    /// tab. The strings that JSON changes are therefore also matched as the tool gets them.
    pub fn evaluate_invocation(
        &self,
        invocation: &ToolInvocation,
        scope: &ExecutionContextScope,
    ) -> TtsrEvaluation {
        let serialized = invocation.arguments_json.to_string();
        let mut texts = vec![serialized.as_str()];
        collect_escaped_strings(&invocation.arguments_json, &mut texts);
        self.evaluate_texts(&texts, Some(&invocation.tool_id), scope)
    }
}

#[async_trait]
impl Middleware for TtsrRuleEngine {
    fn middleware_id(&self) -> &str {
        &self.middleware_id
    }

    async fn before_tool_authorize(
        &self,
        invocation: &ToolInvocation,
    ) -> Result<MiddlewareProposal, SdkError> {
        let scope = ExecutionContextScope::Session {
            session_id: invocation.session_id,
            branch_id: invocation.branch_id,
        };
        let eval = self.evaluate_invocation(invocation, &scope);

        if !eval.prompt_contributions.is_empty() {
            if let Ok(mut guard) = self.queued_contributions.write() {
                for contrib in eval.prompt_contributions {
                    enqueue_bounded_contribution(&mut guard, contrib);
                }
            }
        }

        // Security precedence: any DenyEffect takes precedence over rewrites/contributions.
        if let Some(deny) = eval
            .proposals
            .iter()
            .find(|proposal| matches!(proposal, MiddlewareProposal::DenyEffect { .. }))
        {
            return Ok(deny.clone());
        }

        // Fail closed when tool arguments exceed `max_input_bytes` while deny rules are active,
        // preventing padding-past-64KiB evasion of regex deny rules.
        if self.limits.fail_closed_on_truncation && eval.input_truncated && self.has_deny_rules() {
            return Ok(MiddlewareProposal::DenyEffect {
                reason: format!(
                    "TTSR tool argument payload exceeded max_input_bytes ({}) while deny rules are active (fail-closed)",
                    self.limits.max_input_bytes
                ),
                hard_denial: true,
            });
        }

        // Contributions wait in the queue for `contribute_prompt`, so none of them may take the
        // place of a rewrite.
        let is_rewrite = |proposal: &MiddlewareProposal| {
            matches!(proposal, MiddlewareProposal::RewriteToolArguments { .. })
        };
        let chosen = eval.proposals.iter().position(is_rewrite).unwrap_or(0);
        Ok(eval
            .proposals
            .into_iter()
            .nth(chosen)
            .unwrap_or(MiddlewareProposal::AllowUnchanged))
    }

    async fn contribute_prompt(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        _scope: &ExecutionContextScope,
    ) -> Result<Vec<PromptContribution>, SdkError> {
        let session_scope = ExecutionContextScope::Session {
            session_id,
            branch_id,
        };
        let mut guard = self
            .queued_contributions
            .write()
            .map_err(|_| SdkError::Internal("TTSR contribution lock poisoned".into()))?;
        let mut matching = Vec::new();
        guard.retain(|contrib| {
            if contrib.scope == session_scope {
                matching.push(contrib.clone());
                false
            } else {
                true
            }
        });
        Ok(matching)
    }
}

fn enqueue_bounded_contribution(
    queue: &mut VecDeque<PromptContribution>,
    contrib: PromptContribution,
) {
    // Enforce per-scope cap, evicting oldest entries for this scope first.
    let mut scope_count = queue
        .iter()
        .filter(|queued| queued.scope == contrib.scope)
        .count();
    while scope_count >= DEFAULT_MAX_QUEUED_CONTRIBUTIONS_PER_SCOPE {
        if let Some(pos) = queue
            .iter()
            .position(|queued| queued.scope == contrib.scope)
        {
            queue.remove(pos);
            scope_count -= 1;
        } else {
            break;
        }
    }
    // Enforce global cap across all scopes, evicting oldest entries overall.
    while queue.len() >= DEFAULT_MAX_QUEUED_CONTRIBUTIONS_TOTAL {
        queue.pop_front();
    }
    queue.push_back(contrib);
}

/// Add the keys and strings of `value` that JSON does not write as they are.
fn collect_escaped_strings<'value>(value: &'value serde_json::Value, out: &mut Vec<&'value str>) {
    let is_escaped = |text: &str| {
        text.bytes()
            .any(|byte| byte < b' ' || byte == b'"' || byte == b'\\')
    };
    match value {
        serde_json::Value::String(text) if is_escaped(text) => out.push(text),
        serde_json::Value::Array(items) => {
            for item in items {
                collect_escaped_strings(item, out);
            }
        }
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                if is_escaped(key) {
                    out.push(key);
                }
                collect_escaped_strings(child, out);
            }
        }
        _ => {}
    }
}

#[expect(
    clippy::string_slice,
    reason = "end is walked back to a char boundary at or below max_bytes < text.len()"
)]
fn slice_utf8_bounded(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], true)
}
