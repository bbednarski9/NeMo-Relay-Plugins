// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded online regressors sharing request-time features and a log-seconds target.

mod linear;
mod rls;

use linear::LinearRegressor;
use rls::RlsRegressor;
use serde_json::{Map, Value, json};

pub(crate) const FEATURE_COUNT: usize = 8;
/// Normalized feature values; the first coordinate is the unit bias.
pub(crate) type Features = [f64; FEATURE_COUNT];
pub(crate) const FEATURE_NAMES: [&str; FEATURE_COUNT] = [
    "bias",
    "has_history",
    "last_gap_log1p",
    "ewma_gap_log1p",
    "sample_count_log1p",
    "turn_count_log1p",
    "session_age_log1p",
    "previous_response_log1p",
];
pub(crate) const FEATURE_SCHEMA: &str = "session_history_v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Optimizer {
    Sgd,
    Adagrad,
}

/// Settings shared by the linear reference and its bounded duration target.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LearnerConfig {
    pub(crate) optimizer: Optimizer,
    pub(crate) learning_rate: f64,
    pub(crate) l2: f64,
    pub(crate) huber_delta: f64,
    pub(crate) forgetting_factor: f64,
    pub(crate) initial_covariance: f64,
    pub(crate) max_target_seconds: f64,
}

impl Default for LearnerConfig {
    fn default() -> Self {
        Self {
            optimizer: Optimizer::Adagrad,
            learning_rate: 0.05,
            l2: 0.0001,
            huber_delta: 1.0,
            forgetting_factor: 0.995,
            initial_covariance: 10.0,
            max_target_seconds: 86_400.0,
        }
    }
}

impl LearnerConfig {
    pub(crate) fn validate(self) -> Result<(), String> {
        for (name, value) in [
            ("learning_rate", self.learning_rate),
            ("huber_delta", self.huber_delta),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(format!("learner.{name} must be finite and positive"));
            }
        }
        if !self.l2.is_finite() || self.l2 < 0.0 {
            return Err("learner.l2 must be finite and nonnegative".into());
        }
        if !self.forgetting_factor.is_finite()
            || self.forgetting_factor <= 0.0
            || self.forgetting_factor > 1.0
        {
            return Err("learner.forgetting_factor must be in (0, 1]".into());
        }
        if !self.initial_covariance.is_finite() || self.initial_covariance <= 0.0 {
            return Err("learner.initial_covariance must be finite and positive".into());
        }
        if !self.max_target_seconds.is_finite()
            || self.max_target_seconds < 1.0
            || self.max_target_seconds > u64::MAX as f64 / 1000.0
        {
            return Err(
                "learner.max_target_seconds must be between one and the timer range".into(),
            );
        }
        Ok(())
    }

    pub(crate) fn parse(values: &Map<String, Value>) -> Result<Self, String> {
        let mut config = Self::default();
        for (name, value) in values {
            if name == "optimizer" {
                config.optimizer = match value.as_str() {
                    Some("sgd") => Optimizer::Sgd,
                    Some("adagrad") => Optimizer::Adagrad,
                    _ => return Err("learner.optimizer must be sgd or adagrad".into()),
                };
                continue;
            }
            let field = match name.as_str() {
                "learning_rate" => &mut config.learning_rate,
                "l2" => &mut config.l2,
                "huber_delta" => &mut config.huber_delta,
                "forgetting_factor" => &mut config.forgetting_factor,
                "initial_covariance" => &mut config.initial_covariance,
                "max_target_seconds" => &mut config.max_target_seconds,
                _ => return Err(format!("unknown learner setting: {name}")),
            };
            *field = value
                .as_f64()
                .ok_or_else(|| format!("learner.{name} must be a number"))?;
        }
        config.validate()?;
        Ok(config)
    }

    pub(crate) fn as_json(self) -> Value {
        json!({
            "optimizer": match self.optimizer { Optimizer::Sgd => "sgd", Optimizer::Adagrad => "adagrad" },
            "learning_rate": self.learning_rate,
            "l2": self.l2,
            "huber_delta": self.huber_delta,
            "forgetting_factor": self.forgetting_factor,
            "initial_covariance": self.initial_covariance,
            "max_target_seconds": self.max_target_seconds,
        })
    }
}

/// Whether a complete synchronous update was applied or rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UpdateOutcome {
    Applied,
    Rejected,
}

impl UpdateOutcome {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Applied => "applied",
            Self::Rejected => "rejected",
        }
    }
}

/// A mutable predictor of log1p(gap_seconds), with explicit update acceptance.
/// Features are normalized to [0, 1], with a bias of one at index zero.
pub(crate) trait OnlineLearner: Send + std::fmt::Debug + 'static {
    /// Return a finite, nonnegative log-time estimate without changing the model.
    fn predict(&self, features: &Features) -> f64;
    /// Apply the complete example, or reject it without changing model state.
    fn update(&mut self, features: &Features, target: f64) -> UpdateOutcome;
    /// Cumulative accepted labels; rejected updates leave this count unchanged.
    fn samples(&self) -> u64;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LearnerKind {
    Linear,
    Rls,
}

/// Construct a configured built-in model after its settings have been validated.
pub(crate) fn build_learner(kind: LearnerKind, config: LearnerConfig) -> Box<dyn OnlineLearner> {
    match kind {
        LearnerKind::Linear => Box::new(LinearRegressor::new(config)),
        LearnerKind::Rls => Box::new(RlsRegressor::new(config)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_outcomes_have_distinct_stable_names() {
        for (outcome, name) in [
            (UpdateOutcome::Applied, "applied"),
            (UpdateOutcome::Rejected, "rejected"),
        ] {
            assert_eq!(outcome.as_str(), name);
        }
    }

    #[test]
    fn configuration_round_trips_and_preserves_explicit_settings() {
        let defaults = LearnerConfig::default().as_json();
        assert_eq!(
            LearnerConfig::parse(defaults.as_object().unwrap())
                .unwrap()
                .as_json(),
            defaults
        );
        let custom = json!({"optimizer": "sgd", "learning_rate": 0.01, "huber_delta": 0.9});
        let config = LearnerConfig::parse(custom.as_object().unwrap()).unwrap();
        assert_eq!(config.optimizer, Optimizer::Sgd);
        assert_eq!(config.learning_rate, 0.01);
        assert_eq!(config.huber_delta, 0.9);
    }

    #[test]
    fn invalid_settings_fail_before_a_model_is_built() {
        for value in [
            json!({"unknown": 1}),
            json!({"learning_rate": "0.1"}),
            json!({"optimizer": "other"}),
            json!({"learning_rate": 0}),
            json!({"max_target_seconds": f64::MAX}),
        ] {
            assert!(
                LearnerConfig::parse(value.as_object().unwrap()).is_err(),
                "{value}"
            );
        }
    }
}

#[cfg(test)]
mod optional_rls_config_tests {
    use super::*;

    #[test]
    fn learner_settings_round_trip_and_reject_invalid_values() {
        let settings = json!({"forgetting_factor": 0.995, "initial_covariance": 10.0});
        let config = LearnerConfig::parse(settings.as_object().unwrap()).unwrap();
        let encoded = config.as_json();
        for (key, value) in settings.as_object().unwrap() {
            assert_eq!(encoded[key], *value);
        }
        for invalid in [
            json!({"forgetting_factor":0}),
            json!({"forgetting_factor":1.1}),
            json!({"initial_covariance":0}),
        ] {
            assert!(LearnerConfig::parse(invalid.as_object().unwrap()).is_err());
        }
    }
}
