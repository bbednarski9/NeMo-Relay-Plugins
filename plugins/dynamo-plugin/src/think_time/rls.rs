// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Discounted recursive ridge regression for log-transformed request gaps.

use super::{FEATURE_COUNT, Features, LearnerConfig, OnlineLearner, UpdateOutcome};

type Matrix = [[f64; FEATURE_COUNT]; FEATURE_COUNT];

/// Full-matrix least squares with a fixed prior that prevents covariance windup.
/// Each update uses an O(d³) Cholesky solve at the fixed feature-vector width.
#[derive(Clone, Debug)]
pub(crate) struct RlsRegressor {
    weights: Features,
    precision: Matrix,
    rhs: Features,
    forgetting_factor: f64,
    ridge: f64,
    max_target: f64,
    samples: u64,
}

impl RlsRegressor {
    /// Initialize a one-second forecast using configuration validated by the caller.
    pub(crate) fn new(config: LearnerConfig) -> Self {
        let mut weights = [0.0; FEATURE_COUNT];
        weights[0] = 2.0_f64.ln();
        let ridge = 1.0 / config.initial_covariance;
        let mut precision = [[0.0_f64; FEATURE_COUNT]; FEATURE_COUNT];
        for (index, row) in precision.iter_mut().enumerate() {
            row[index] = ridge;
        }
        Self {
            weights,
            precision,
            rhs: weights.map(|weight| ridge * weight),
            forgetting_factor: config.forgetting_factor,
            ridge,
            max_target: config.max_target_seconds.ln_1p(),
            samples: 0,
        }
    }
}

impl OnlineLearner for RlsRegressor {
    fn predict(&self, features: &Features) -> f64 {
        let estimate = dot(&self.weights, features);
        if estimate.is_finite() {
            estimate.clamp(0.0, self.max_target)
        } else {
            2.0_f64.ln().min(self.max_target)
        }
    }

    fn update(&mut self, features: &Features, target: f64) -> UpdateOutcome {
        if !target.is_finite() || target < 0.0 || features.iter().any(|value| !value.is_finite()) {
            return UpdateOutcome::Rejected;
        }
        let target = target.min(self.max_target);

        // Minimize sum(lambda^(t-i) * (y_i - x_i'w)^2) + ridge * ||w - prior||².
        // Replenishing the fixed prior keeps unobserved directions well-conditioned.
        let anchor = (1.0 - self.forgetting_factor) * self.ridge;
        let mut precision = self.precision;
        let mut rhs = self.rhs;
        for i in 0..FEATURE_COUNT {
            let prior = if i == 0 { 2.0_f64.ln() } else { 0.0 };
            rhs[i] = self
                .forgetting_factor
                .mul_add(self.rhs[i], features[i].mul_add(target, anchor * prior));
            for j in 0..=i {
                let diagonal = if i == j { anchor } else { 0.0 };
                let value = self.forgetting_factor.mul_add(
                    self.precision[i][j],
                    features[i].mul_add(features[j], diagonal),
                );
                precision[i][j] = value;
                precision[j][i] = value;
            }
        }

        // Commit all state together; a nonfinite or nonpositive candidate changes nothing.
        if let Some(weights) = solve(&precision, &rhs) {
            self.weights = weights;
            self.precision = precision;
            self.rhs = rhs;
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

fn dot(left: &Features, right: &Features) -> f64 {
    left.iter()
        .zip(right)
        .fold(0.0, |sum, (a, b)| a.mul_add(*b, sum))
}

/// Solve the symmetric positive-definite normal equations without forming an inverse.
fn solve(matrix: &Matrix, rhs: &Features) -> Option<Features> {
    let mut factor = [[0.0_f64; FEATURE_COUNT]; FEATURE_COUNT];
    for i in 0..FEATURE_COUNT {
        for j in 0..=i {
            let mut value = matrix[i][j];
            for (left, right) in factor[i][..j].iter().zip(&factor[j][..j]) {
                value = (-left).mul_add(*right, value);
            }
            if !value.is_finite() {
                return None;
            }
            factor[i][j] = if i == j {
                if value <= 0.0 {
                    return None;
                }
                value.sqrt()
            } else {
                value / factor[j][j]
            };
        }
    }

    let mut forward = [0.0_f64; FEATURE_COUNT];
    for i in 0..FEATURE_COUNT {
        let mut value = rhs[i];
        for j in 0..i {
            value = (-factor[i][j]).mul_add(forward[j], value);
        }
        forward[i] = value / factor[i][i];
    }
    let mut weights = [0.0_f64; FEATURE_COUNT];
    for i in (0..FEATURE_COUNT).rev() {
        let mut value = forward[i];
        for j in i + 1..FEATURE_COUNT {
            value = (-factor[j][i]).mul_add(weights[j], value);
        }
        weights[i] = value / factor[i][i];
    }
    weights
        .iter()
        .all(|value| value.is_finite())
        .then_some(weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(forgetting_factor: f64) -> LearnerConfig {
        LearnerConfig {
            forgetting_factor,
            ..LearnerConfig::default()
        }
    }

    fn features(first: f64, second: f64) -> Features {
        let mut result = [0.0; FEATURE_COUNT];
        result[0] = 1.0;
        result[1] = first;
        result[2] = second;
        result
    }

    #[test]
    fn stationary_fit_recovers_a_known_multifeature_linear_target() {
        let mut learner = RlsRegressor::new(config(1.0));
        for index in 0..2000 {
            let x = (index % 17) as f64 / 8.0 - 1.0;
            let z = (index % 13) as f64 / 6.0 - 1.0;
            learner.update(&features(x, z), 1.5 + 0.7 * x - 0.3 * z);
        }
        for (x, z) in [(-0.75, 0.2), (0.0, -0.9), (0.8, 0.75)] {
            let expected = 1.5 + 0.7 * x - 0.3 * z;
            assert!((learner.predict(&features(x, z)) - expected).abs() < 0.001);
        }
        assert_eq!(learner.samples(), 2000);
    }

    #[test]
    fn recursive_updates_match_the_batch_discounted_ridge_solution() {
        let lambda: f64 = 0.8;
        let mut learner = RlsRegressor::new(config(lambda));
        let data = [(-1.0, 0.4), (0.2, 1.4), (0.9, 2.1)];
        let ridge = 1.0 / config(lambda).initial_covariance;
        let (mut a00, mut a01, mut a11) = (ridge, 0.0, ridge);
        let (mut b0, mut b1) = (ridge * 2.0_f64.ln(), 0.0);
        for (index, (x, y)) in data.iter().enumerate() {
            learner.update(&features(*x, 0.0), *y);
            let weight = lambda.powi((data.len() - index - 1) as i32);
            a00 += weight;
            a01 += weight * x;
            a11 += weight * x * x;
            b0 += weight * y;
            b1 += weight * x * y;
        }
        let determinant = a00 * a11 - a01 * a01;
        assert!((learner.weights[0] - (b0 * a11 - b1 * a01) / determinant).abs() < 1e-10);
        assert!((learner.weights[1] - (b1 * a00 - b0 * a01) / determinant).abs() < 1e-10);
    }

    #[test]
    fn forgetting_adapts_after_a_regime_change() {
        let input = features(0.0, 0.0);
        let mut forgetting = RlsRegressor::new(config(0.95));
        let mut stationary = RlsRegressor::new(config(1.0));
        for target in std::iter::repeat_n(1.0, 200).chain(std::iter::repeat_n(3.0, 200)) {
            forgetting.update(&input, target);
            stationary.update(&input, target);
        }
        let recent_error = (forgetting.predict(&input) - 3.0).abs();
        let historical_error = (stationary.predict(&input) - 3.0).abs();
        assert!(recent_error < 0.02);
        assert!(recent_error < historical_error / 10.0);
    }

    #[test]
    fn dependent_features_do_not_cause_windup_or_freeze_learning() {
        let input = [1.0; FEATURE_COUNT];
        let mut learner = RlsRegressor::new(config(0.995));
        for _ in 0..10000 {
            learner.update(&input, 2.0);
            assert!(learner.predict(&input).is_finite());
        }
        assert_eq!(learner.samples(), 10000);
        assert!((learner.predict(&input) - 2.0).abs() < 0.001);
        for _ in 0..1000 {
            learner.update(&input, 4.0);
        }
        assert_eq!(learner.samples(), 11000);
        assert!((learner.predict(&input) - 4.0).abs() < 0.02);
        assert!(
            learner
                .precision
                .iter()
                .flatten()
                .all(|value| value.is_finite())
        );
    }

    #[test]
    fn lambda_one_retains_the_fixed_prior_in_unobserved_directions() {
        let input = features(0.0, 0.0);
        let mut learner = RlsRegressor::new(config(1.0));
        for _ in 0..1000 {
            learner.update(&input, 1.25);
        }
        assert_eq!(learner.samples(), 1000);
        let expected = (1250.0 + 0.1 * 2.0_f64.ln()) / 1000.1;
        assert!((learner.predict(&input) - expected).abs() < 1e-10);
        assert_eq!(learner.precision[1][1], 0.1);
    }

    #[test]
    fn invalid_examples_and_overflowing_updates_preserve_the_model() {
        let input = features(0.5, -0.25);
        let mut learner = RlsRegressor::new(config(0.995));
        assert_eq!(learner.update(&input, 1.5), UpdateOutcome::Applied);
        let original = learner.clone();
        for target in [f64::NAN, f64::INFINITY, -1.0] {
            assert_eq!(learner.update(&input, target), UpdateOutcome::Rejected);
        }
        for value in [f64::NAN, f64::INFINITY, 1e308] {
            assert_eq!(
                learner.update(&features(value, 0.0), 1.5),
                UpdateOutcome::Rejected
            );
        }
        assert_eq!(learner.weights, original.weights);
        assert_eq!(learner.precision, original.precision);
        assert_eq!(learner.rhs, original.rhs);
        assert_eq!(learner.samples(), original.samples());
        assert!(learner.predict(&features(f64::NAN, 0.0)).is_finite());
    }
}
