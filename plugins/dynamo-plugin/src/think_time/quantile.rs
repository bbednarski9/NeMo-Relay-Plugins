// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Online linear quantile regression on log-transformed think time.

use super::linear::{bounded_prediction, dot, update_weights, valid_target};
use super::{FEATURE_COUNT, Features, LearnerConfig, OnlineLearner, UpdateOutcome};

/// A pooled conditional quantile model trained by the pinball subgradient.
#[derive(Clone, Debug)]
pub(crate) struct QuantileRegressor {
    config: LearnerConfig,
    weights: Features,
    squared_gradients: Features,
    samples: u64,
}

impl QuantileRegressor {
    pub(crate) fn new(config: LearnerConfig) -> Self {
        let mut weights = [0.0; FEATURE_COUNT];
        weights[0] = 2.0_f64.ln().min(config.max_target_seconds.ln_1p());
        Self {
            config,
            weights,
            squared_gradients: [0.0; FEATURE_COUNT],
            samples: 0,
        }
    }
}

impl OnlineLearner for QuantileRegressor {
    fn predict(&self, features: &Features) -> f64 {
        bounded_prediction(&self.weights, features, &self.config)
    }

    fn update(&mut self, features: &Features, target: f64) -> UpdateOutcome {
        let Some(target) = valid_target(features, target, &self.config) else {
            return UpdateOutcome::Rejected;
        };
        let prediction = dot(&self.weights, features);
        if !prediction.is_finite() {
            return UpdateOutcome::Rejected;
        }
        let gradient = if prediction < target {
            -self.config.quantile
        } else if prediction > target {
            1.0 - self.config.quantile
        } else {
            // Zero is a valid subgradient at the nondifferentiable point.
            0.0
        };
        if update_weights(
            &mut self.weights,
            &mut self.squared_gradients,
            features,
            gradient,
            &self.config,
        ) {
            self.samples = self.samples.saturating_add(1);
            UpdateOutcome::Applied
        } else {
            UpdateOutcome::Rejected
        }
    }

    fn samples(&self) -> u64 {
        self.samples
    }
}

#[cfg(test)]
mod tests {
    use super::super::Optimizer;
    use super::*;

    fn features(value: f64) -> Features {
        let mut features = [0.0; FEATURE_COUNT];
        features[0] = 1.0;
        features[1] = value;
        features
    }

    #[test]
    fn pinball_moves_in_correct_direction_with_asymmetric_steps() {
        let mut model = QuantileRegressor::new(LearnerConfig {
            optimizer: Optimizer::Sgd,
            learning_rate: 0.1,
            l2: 0.0,
            quantile: 0.8,
            ..LearnerConfig::default()
        });
        let initial = model.weights[0];
        model.update(&features(0.0), initial + 1.0);
        assert!((model.weights[0] - initial - 0.08).abs() < 1e-12);
        model.update(&features(0.0), 0.0);
        assert!((model.weights[0] - initial - 0.06).abs() < 1e-12);
    }

    #[test]
    fn both_optimizers_learn_context_quantiles() {
        for optimizer in [Optimizer::Sgd, Optimizer::Adagrad] {
            let mut model = QuantileRegressor::new(LearnerConfig {
                optimizer,
                learning_rate: match optimizer {
                    Optimizer::Sgd => 0.005,
                    Optimizer::Adagrad => 0.1,
                },
                l2: 0.0,
                quantile: 0.8,
                ..LearnerConfig::default()
            });
            // A fixed generator gives both contexts uniform residuals without sorted-label bias.
            let mut seed = 17_u64;
            for _ in 0..25_000 {
                for (context, location) in [(0.0, 0.2), (1.0, 1.2)] {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let residual = (seed >> 11) as f64 / (1_u64 << 53) as f64;
                    model.update(&features(context), location + residual);
                }
            }
            for (context, location) in [(0.0, 0.2), (1.0, 1.2)] {
                let prediction = model.predict(&features(context));
                let coverage = (0..20)
                    .filter(|index| location + (*index as f64 + 0.5) / 20.0 <= prediction)
                    .count() as f64
                    / 20.0;
                assert!((coverage - 0.8).abs() <= 0.1, "coverage={coverage}");
            }
        }
    }

    #[test]
    fn outlier_magnitude_does_not_change_pinball_gradient() {
        let config = LearnerConfig {
            optimizer: Optimizer::Sgd,
            learning_rate: 0.1,
            l2: 0.0,
            quantile: 0.5,
            ..LearnerConfig::default()
        };
        let mut moderate = QuantileRegressor::new(config);
        let mut extreme = moderate.clone();
        moderate.update(&features(0.5), 2.0);
        extreme.update(&features(0.5), f64::MAX);
        assert_eq!(moderate.weights, extreme.weights);
    }

    #[test]
    fn rejects_invalid_samples_and_handles_zero_gradient() {
        let mut model = QuantileRegressor::new(LearnerConfig::default());
        let initial = model.weights;
        for target in [f64::NAN, f64::INFINITY, -1.0] {
            assert_eq!(
                model.update(&features(0.5), target),
                UpdateOutcome::Rejected
            );
        }
        for feature in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert_eq!(
                model.update(&features(feature), 1.0),
                UpdateOutcome::Rejected
            );
            assert!(model.predict(&features(feature)).is_finite());
        }
        assert_eq!(model.samples(), 0);
        assert_eq!(model.weights, initial);
        assert_eq!(
            model.update(&features(0.0), 2.0_f64.ln()),
            UpdateOutcome::Applied
        );
        assert_eq!(model.weights, initial);
        assert_eq!(model.samples(), 1);
    }
}
