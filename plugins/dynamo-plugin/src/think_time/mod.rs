// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded online regressors sharing request-time features and a log-seconds target.

mod linear;

use linear::LinearRegressor;
use std::sync::Arc;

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

/// A published model version whose predictions are unaffected by later learner updates.
pub(crate) trait PredictionModel: Send + Sync + std::fmt::Debug + 'static {
    /// Return a finite, nonnegative log-time estimate from this model version.
    fn predict(&self, features: &Features) -> f64;
    /// Accepted labels included in this model version.
    fn samples(&self) -> u64;
}

/// Whether an update was applied immediately, accepted for later work, or refused.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UpdateOutcome {
    Applied,
    Queued,
    QueueFull,
    Stopped,
    Rejected,
}

impl UpdateOutcome {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Applied => "applied",
            Self::Queued => "queued",
            Self::QueueFull => "queue_full",
            Self::Stopped => "stopped",
            Self::Rejected => "rejected",
        }
    }
}

/// A mutable predictor of log1p(gap_seconds), with explicit update acceptance.
/// Features are normalized to [0, 1], with a bias of one at index zero.
pub(crate) trait OnlineLearner: Send + std::fmt::Debug + 'static {
    /// Return a finite, nonnegative log-time estimate without changing the model.
    fn predict(&self, features: &Features) -> f64;
    /// Apply or enqueue an example; rejected updates leave model state unchanged.
    fn update(&mut self, features: &Features, target: f64) -> UpdateOutcome;
    /// Cumulative accepted labels; rejected updates leave this count unchanged.
    fn samples(&self) -> u64;
    /// Capture parameters and label count together, independently of future updates.
    fn snapshot(&self) -> Arc<dyn PredictionModel>;
}

// Wrapping the clone keeps prediction methods distinct from the mutable learner API.
#[derive(Debug)]
struct FrozenModel<T>(T);

impl<T: OnlineLearner + Sync> PredictionModel for FrozenModel<T> {
    fn predict(&self, features: &Features) -> f64 {
        OnlineLearner::predict(&self.0, features)
    }

    fn samples(&self) -> u64 {
        OnlineLearner::samples(&self.0)
    }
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

    fn example_features() -> Features {
        [1.0, 1.0, 0.2, 0.3, 0.1, 0.1, 0.1, 0.2]
    }

    const KINDS: [LearnerKind; 1] = [LearnerKind::Linear];

    #[test]
    fn published_snapshots_keep_parameters_and_sample_count_after_later_updates() {
        let features = example_features();
        for kind in KINDS {
            let mut learner = build_learner(kind, LearnerConfig::default());
            let frozen = learner.snapshot();
            let initial = frozen.predict(&features);
            assert_eq!(frozen.samples(), 0);
            for _ in 0..128 {
                assert_eq!(learner.update(&features, 3.0), UpdateOutcome::Applied);
            }
            let current = learner.snapshot();
            assert_eq!(current.samples(), 128);
            assert!((current.predict(&features) - initial).abs() > 0.001);
            assert_eq!(frozen.samples(), 0);
            assert_eq!(frozen.predict(&features), initial);
        }
    }

    #[test]
    fn snapshots_are_shareable_while_the_owned_learner_changes() {
        let features = example_features();
        let mut learner = build_learner(LearnerKind::Linear, LearnerConfig::default());
        let frozen = learner.snapshot();
        let initial = frozen.predict(&features);
        let barrier = Arc::new(std::sync::Barrier::new(5));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let snapshot = Arc::clone(&frozen);
            let ready = Arc::clone(&barrier);
            readers.push(std::thread::spawn(move || {
                ready.wait();
                for _ in 0..10000 {
                    assert_eq!(snapshot.predict(&features), initial);
                    assert_eq!(snapshot.samples(), 0);
                }
            }));
        }
        barrier.wait();
        for _ in 0..512 {
            assert_eq!(learner.update(&features, 2.5), UpdateOutcome::Applied);
        }
        for reader in readers {
            reader.join().expect("snapshot reader");
        }
        assert_eq!(learner.snapshot().samples(), 512);
        assert_eq!(frozen.samples(), 0);
    }

    #[test]
    fn rejected_updates_do_not_advance_or_change_a_published_model() {
        let features = example_features();
        for kind in KINDS {
            let mut learner = build_learner(kind, LearnerConfig::default());
            assert_eq!(learner.update(&features, 2.0), UpdateOutcome::Applied);
            let before = learner.snapshot();
            assert_eq!(learner.update(&features, f64::NAN), UpdateOutcome::Rejected);
            let after = learner.snapshot();
            assert_eq!(after.samples(), before.samples());
            assert_eq!(after.predict(&features), before.predict(&features));
        }
    }

    #[test]
    fn update_outcomes_have_distinct_stable_names() {
        for (outcome, name) in [
            (UpdateOutcome::Applied, "applied"),
            (UpdateOutcome::Queued, "queued"),
            (UpdateOutcome::QueueFull, "queue_full"),
            (UpdateOutcome::Stopped, "stopped"),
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
