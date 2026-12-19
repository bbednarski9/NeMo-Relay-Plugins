// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded online regressors sharing request-time features and a log-seconds target.

mod linear;

use linear::LinearRegressor;
use serde_json::{Map, Value, json};

/// Preserve the original timing-history columns in order.
pub(crate) const HISTORY_FEATURE_COUNT: usize = 8;
/// Reserve a fixed one-hot category slot per configured harness.
pub(crate) const HARNESS_FEATURE_COUNT: usize = 8;
/// Keep the same width for experiments with and without the harness category.
pub(crate) const FEATURE_COUNT: usize = HISTORY_FEATURE_COUNT + HARNESS_FEATURE_COUNT;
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
    "harness_slot_0",
    "harness_slot_1",
    "harness_slot_2",
    "harness_slot_3",
    "harness_slot_4",
    "harness_slot_5",
    "harness_slot_6",
    "harness_slot_7",
];
pub(crate) const FEATURE_SCHEMA: &str = "session_history_harness_v2";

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
    pub(crate) max_target_seconds: f64,
}

impl Default for LearnerConfig {
    fn default() -> Self {
        Self {
            optimizer: Optimizer::Adagrad,
            learning_rate: 0.05,
            l2: 0.0001,
            huber_delta: 1.0,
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
}

/// Construct a configured built-in model after its settings have been validated.
pub(crate) fn build_learner(kind: LearnerKind, config: LearnerConfig) -> Box<dyn OnlineLearner> {
    match kind {
        LearnerKind::Linear => Box::new(LinearRegressor::new(config)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [LearnerKind; 1] = [LearnerKind::Linear];

    fn example_features() -> Features {
        let mut features = [0.0; FEATURE_COUNT];
        features[..HISTORY_FEATURE_COUNT]
            .copy_from_slice(&[1.0, 1.0, 0.2, 0.3, 0.1, 0.1, 0.1, 0.2]);
        features
    }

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

    #[test]
    fn harness_slots_distinguish_equal_history() {
        let mut first = example_features();
        let mut second = first;
        first[HISTORY_FEATURE_COUNT] = 1.0;
        second[HISTORY_FEATURE_COUNT + 1] = 1.0;
        assert_eq!(
            first[..HISTORY_FEATURE_COUNT],
            second[..HISTORY_FEATURE_COUNT]
        );
        for kind in KINDS {
            let mut learner = build_learner(kind, LearnerConfig::default());
            for index in 0..4096 {
                let (features, target) = if index % 2 == 0 {
                    (&first, 0.5)
                } else {
                    (&second, 2.5)
                };
                assert_eq!(learner.update(features, target), UpdateOutcome::Applied);
            }
            assert!((learner.predict(&first) - 0.5).abs() < 0.1, "{kind:?}");
            assert!((learner.predict(&second) - 2.5).abs() < 0.1, "{kind:?}");
            assert_eq!(learner.samples(), 4096);
        }
    }

    #[test]
    fn history_only_inputs_keep_the_same_reserved_feature_width() {
        let features = example_features();
        assert_eq!(FEATURE_COUNT, HISTORY_FEATURE_COUNT + HARNESS_FEATURE_COUNT);
        assert!(
            features[HISTORY_FEATURE_COUNT..]
                .iter()
                .all(|value| *value == 0.0)
        );
        assert_eq!(FEATURE_NAMES[HISTORY_FEATURE_COUNT], "harness_slot_0");
        assert_eq!(FEATURE_NAMES[FEATURE_COUNT - 1], "harness_slot_7");
    }
}
