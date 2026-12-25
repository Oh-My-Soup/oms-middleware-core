//! Deterministic model-role enter/reconcile/exit transition calculations for Plan Mode.
//!
//! Entering Plan Mode switches to the configured plan role (default [`ModelRole::Plan`]) while
//! recording the prior [`ModelSelectionSnapshot`]. Exiting Plan Mode restores the prior model
//! and thinking effort deterministically (deferring mid-stream switches until turn completion).

use oms_contracts::{ModelRequestOptions, ModelRole};
use serde::{Deserialize, Serialize};

use crate::plan_mode::PlanModeSettings;

/// Snapshot of the session's active model and thinking effort captured before entering Plan Mode
/// so exiting Plan Mode restores it deterministically.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSelectionSnapshot {
    /// Canonical model identifier (e.g. `"anthropic/claude-sonnet-4-6"`).
    pub model_id: String,
    /// Optional logical [`ModelRole`] active when this snapshot was captured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<ModelRole>,
    /// Optional thinking effort level (e.g. `"medium"`, `"high"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_effort: Option<String>,
}

impl ModelSelectionSnapshot {
    /// Construct a [`ModelSelectionSnapshot`] for `model_id` with optional `role` and effort.
    pub fn new(
        model_id: impl Into<String>,
        role: Option<ModelRole>,
        thinking_effort: Option<String>,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            role,
            thinking_effort,
        }
    }
}

/// Thinking effort preference resolved for the Plan Mode target model (`CS-83`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source", content = "effort", rename_all = "snake_case")]
pub enum PlanThinkingEffort {
    /// No thinking effort preference configured for the plan role.
    #[default]
    Unspecified,
    /// Role default thinking effort applied when switching models, without overriding the
    /// active thinking effort if the session is already on the target model.
    RoleDefault(String),
    /// Explicit thinking effort override applied both when switching models and when the
    /// session is already on the target model.
    Explicit(String),
}

/// Target model resolved for the Plan Mode role (typically [`ModelRole::Plan`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedPlanModel {
    /// Canonical target model identifier for planning turns.
    pub model_id: String,
    /// Logical [`ModelRole`] that resolved this model (defaults to [`ModelRole::Plan`]).
    #[serde(default = "default_plan_role")]
    pub role: ModelRole,
    /// Thinking effort preference resolved for the plan role.
    #[serde(default)]
    pub thinking_effort: PlanThinkingEffort,
}

const fn default_plan_role() -> ModelRole {
    ModelRole::Plan
}

impl ResolvedPlanModel {
    /// Build a [`ResolvedPlanModel`] bound to [`ModelRole::Plan`].
    pub fn for_plan_role(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            role: ModelRole::Plan,
            thinking_effort: PlanThinkingEffort::Unspecified,
        }
    }

    /// Build a [`ResolvedPlanModel`] bound to a custom or explicit [`ModelRole`].
    pub fn for_role(role: ModelRole, model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            role,
            thinking_effort: PlanThinkingEffort::Unspecified,
        }
    }

    /// Attach a role-default thinking effort applied when switching models.
    pub fn with_role_default_thinking_effort(mut self, effort: impl Into<String>) -> Self {
        self.thinking_effort = PlanThinkingEffort::RoleDefault(effort.into());
        self
    }

    /// Attach an explicit thinking effort override for the plan role.
    pub fn with_explicit_thinking_effort(mut self, effort: impl Into<String>) -> Self {
        self.thinking_effort = PlanThinkingEffort::Explicit(effort.into());
        self
    }
}

/// Deterministic model/effort transition implied by entering, reconciling, or exiting Plan Mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanModelTransition {
    /// Active model and effort already match the desired target; no switch needed.
    None,
    /// Active model ID is unchanged; only apply the updated thinking effort.
    UpdateThinking {
        thinking_effort: Option<String>,
        deferred: bool,
    },
    /// Switch to the configured Plan Mode model (recording `previous_model` for exit restore).
    SwitchToPlanModel {
        target_role: ModelRole,
        target_model_id: String,
        thinking_effort: Option<String>,
        previous_model: Option<ModelSelectionSnapshot>,
        deferred: bool,
    },
    /// Restore the pre-plan model and thinking effort on Plan Mode exit.
    RestorePreviousModel {
        model: ModelSelectionSnapshot,
        deferred: bool,
    },
}

impl PlanModelTransition {
    /// Compute the deterministic model transition upon entering Plan Mode.
    ///
    /// - Switches to `resolved_plan` and captures `current` as `previous_model` when
    ///   `settings.restore_model_on_exit` is enabled, applying either [`PlanThinkingEffort::RoleDefault`]
    ///   or [`PlanThinkingEffort::Explicit`].
    /// - If already on the target model ID, applies only [`PlanThinkingEffort::Explicit`] when it
    ///   differs from the active effort (or returns [`Self::None`]).
    /// - Sets `deferred = true` whenever `is_streaming` is `true` so callers wait for turn end.
    pub fn calculate_enter(
        current: Option<&ModelSelectionSnapshot>,
        resolved_plan: Option<&ResolvedPlanModel>,
        settings: &PlanModeSettings,
        is_streaming: bool,
    ) -> Self {
        let Some(plan_model) = resolved_plan else {
            return Self::None;
        };
        if plan_model.model_id.trim().is_empty() {
            return Self::None;
        }

        if let Some(active) = current {
            if active.model_id == plan_model.model_id {
                return match &plan_model.thinking_effort {
                    PlanThinkingEffort::Explicit(effort)
                        if active.thinking_effort.as_deref() != Some(effort.as_str()) =>
                    {
                        Self::UpdateThinking {
                            thinking_effort: Some(effort.clone()),
                            deferred: is_streaming,
                        }
                    }
                    PlanThinkingEffort::Unspecified
                    | PlanThinkingEffort::RoleDefault(_)
                    | PlanThinkingEffort::Explicit(_) => Self::None,
                };
            }
        }

        let switch_effort = match &plan_model.thinking_effort {
            PlanThinkingEffort::Unspecified => None,
            PlanThinkingEffort::RoleDefault(effort) | PlanThinkingEffort::Explicit(effort) => {
                Some(effort.clone())
            }
        };

        let previous_model = settings
            .restore_model_on_exit
            .then(|| current.cloned())
            .flatten();

        Self::SwitchToPlanModel {
            target_role: plan_model.role.clone(),
            target_model_id: plan_model.model_id.clone(),
            thinking_effort: switch_effort,
            previous_model,
            deferred: is_streaming,
        }
    }

    /// Reconcile the active model when the `plan` role binding is reassigned mid-planning,
    /// preserving the original `pre_plan_model` captured at Plan Mode entry.
    pub fn calculate_reconcile(
        current: Option<&ModelSelectionSnapshot>,
        resolved_plan: Option<&ResolvedPlanModel>,
        pre_plan_model: Option<&ModelSelectionSnapshot>,
        settings: &PlanModeSettings,
        is_streaming: bool,
    ) -> Self {
        match Self::calculate_enter(current, resolved_plan, settings, is_streaming) {
            Self::SwitchToPlanModel {
                target_role,
                target_model_id,
                thinking_effort,
                deferred,
                ..
            } => Self::SwitchToPlanModel {
                target_role,
                target_model_id,
                thinking_effort,
                previous_model: settings
                    .restore_model_on_exit
                    .then(|| pre_plan_model.cloned())
                    .flatten(),
                deferred,
            },
            Self::None => Self::None,
            Self::UpdateThinking {
                thinking_effort,
                deferred,
            } => Self::UpdateThinking {
                thinking_effort,
                deferred,
            },
            Self::RestorePreviousModel { model, deferred } => {
                Self::RestorePreviousModel { model, deferred }
            }
        }
    }

    /// Compute the deterministic model transition upon exiting Plan Mode (via approval or cancel).
    ///
    /// Restores `pre_plan_model` when `settings.restore_model_on_exit` is `true` and `current`
    /// differs from `pre_plan_model`.
    pub fn calculate_exit(
        current: Option<&ModelSelectionSnapshot>,
        pre_plan_model: Option<&ModelSelectionSnapshot>,
        settings: &PlanModeSettings,
        is_streaming: bool,
    ) -> Self {
        if !settings.restore_model_on_exit {
            return Self::None;
        }
        let Some(previous) = pre_plan_model else {
            return Self::None;
        };
        if previous.model_id.trim().is_empty() {
            return Self::None;
        }

        if let Some(active) = current {
            if active.model_id == previous.model_id && active.role == previous.role {
                return if active.thinking_effort == previous.thinking_effort {
                    Self::None
                } else {
                    Self::UpdateThinking {
                        thinking_effort: previous.thinking_effort.clone(),
                        deferred: is_streaming,
                    }
                };
            }
        }

        Self::RestorePreviousModel {
            model: previous.clone(),
            deferred: is_streaming,
        }
    }

    /// Returns `true` when this transition must be deferred until the active streaming turn ends.
    pub const fn is_deferred(&self) -> bool {
        match self {
            Self::None => false,
            Self::UpdateThinking { deferred, .. }
            | Self::SwitchToPlanModel { deferred, .. }
            | Self::RestorePreviousModel { deferred, .. } => *deferred,
        }
    }

    /// Apply this transition's target [`ModelRole`] onto [`ModelRequestOptions`].
    ///
    /// When restoring a previous model that had no explicit role (`role == None`), clears any
    /// prior `ModelRole::Plan` back to `None`.
    pub fn apply_to_request_options(&self, options: ModelRequestOptions) -> ModelRequestOptions {
        match self {
            Self::SwitchToPlanModel { target_role, .. } => {
                options.with_model_role(target_role.clone())
            }
            Self::RestorePreviousModel { model, .. } => {
                let mut updated = options;
                updated.model_role.clone_from(&model.role);
                updated
            }
            Self::None | Self::UpdateThinking { .. } => options,
        }
    }
}
