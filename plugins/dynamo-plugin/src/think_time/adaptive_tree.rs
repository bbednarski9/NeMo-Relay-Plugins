// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded histogram regression tree with Hoeffding-style split decisions and
//! upward Page–Hinkley loss resets; this is not the full ADWIN-based HATR algorithm.

use super::{FEATURE_COUNT, Features, LearnerConfig, OnlineLearner, UpdateOutcome};

const BINS: usize = 8;
const MAX_DEPTH: usize = 4;
const PH_MIN_SAMPLES: u64 = 64;
const PH_DELTA: f64 = 0.005;

/// Stable mergeable moments for targets normalized into [0, 1].
#[derive(Clone, Copy, Debug, Default)]
struct Moments {
    count: u64,
    mean: f64,
    m2: f64,
}

impl Moments {
    fn observe(&mut self, target: f64) {
        self.count = self.count.saturating_add(1);
        let delta = target - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 = (self.m2 + delta * (target - self.mean)).max(0.0);
    }

    fn merged(self, other: Self) -> Self {
        if self.count == 0 {
            return other;
        }
        if other.count == 0 {
            return self;
        }
        let total = self.count as f64 + other.count as f64;
        let delta = other.mean - self.mean;
        Self {
            count: self.count.saturating_add(other.count),
            mean: self.mean + delta * other.count as f64 / total,
            m2: self.m2 + other.m2 + delta * delta * self.count as f64 * other.count as f64 / total,
        }
    }

    fn variance(self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            (self.m2 / self.count as f64).clamp(0.0, 0.25)
        }
    }
}

#[derive(Debug)]
struct Leaf {
    prediction: Moments,
    observations: Moments,
    histograms: [[Moments; BINS]; FEATURE_COUNT],
}

impl Leaf {
    fn new(prediction: Moments) -> Self {
        Self {
            prediction,
            observations: Moments::default(),
            histograms: [[Moments::default(); BINS]; FEATURE_COUNT],
        }
    }

    fn observe(&mut self, features: &Features, target: f64) {
        self.prediction.observe(target);
        self.observations.observe(target);
        for (feature, bins) in self.histograms.iter_mut().enumerate() {
            let bin = ((features[feature] * BINS as f64) as usize).min(BINS - 1);
            bins[bin].observe(target);
        }
    }

    fn best_split(&self, minimum: u64) -> Option<(SplitCandidate, f64)> {
        let mut best: Option<SplitCandidate> = None;
        let mut second_gain: f64 = 0.0;
        let parent_variance = self.observations.variance();
        let count = self.observations.count as f64;
        for (feature, bins) in self.histograms.iter().enumerate() {
            let mut suffix = [Moments::default(); BINS];
            for bin in (0..BINS).rev() {
                suffix[bin] = if bin == BINS - 1 {
                    bins[bin]
                } else {
                    bins[bin].merged(suffix[bin + 1])
                };
            }
            let mut left = Moments::default();
            for bin in 0..BINS - 1 {
                left = left.merged(bins[bin]);
                let right = suffix[bin + 1];
                // Empty bins would repeat an identical partition and create false ties.
                if bins[bin].count == 0 || left.count < minimum || right.count < minimum {
                    continue;
                }
                let remaining = (left.count as f64 * left.variance()
                    + right.count as f64 * right.variance())
                    / count;
                let gain = (parent_variance - remaining).max(0.0);
                if best.as_ref().is_none_or(|candidate| gain > candidate.gain) {
                    second_gain = best.as_ref().map_or(0.0, |candidate| candidate.gain);
                    best = Some(SplitCandidate {
                        feature,
                        threshold: (bin + 1) as f64 / BINS as f64,
                        gain,
                        left,
                        right,
                    });
                } else {
                    second_gain = second_gain.max(gain);
                }
            }
        }
        best.map(|candidate| (candidate, second_gain))
    }
}

#[derive(Clone, Copy, Debug)]
struct SplitCandidate {
    feature: usize,
    threshold: f64,
    gain: f64,
    left: Moments,
    right: Moments,
}

#[derive(Debug)]
enum Node {
    Leaf {
        depth: usize,
        data: Box<Leaf>,
    },
    Split {
        feature: usize,
        threshold: f64,
        left: usize,
        right: usize,
    },
}

/// One-sided Page–Hinkley test for a sustained increase in pre-update absolute error.
#[derive(Debug, Default)]
struct PageHinkley {
    samples: u64,
    mean: f64,
    cumulative: f64,
    minimum: f64,
}

impl PageHinkley {
    fn observe(&mut self, loss: f64, threshold: f64) -> bool {
        self.samples = self.samples.saturating_add(1);
        self.mean += (loss - self.mean) / self.samples as f64;
        self.cumulative += loss - self.mean - PH_DELTA;
        self.minimum = self.minimum.min(self.cumulative);
        self.samples >= PH_MIN_SAMPLES && self.cumulative - self.minimum > threshold
    }
}

/// Fixed-bin tree with mean leaves and a hard limit of 31 nodes.
#[derive(Debug)]
pub(crate) struct AdaptiveTreeRegressor {
    nodes: Vec<Node>,
    max_depth: usize,
    grace_period: u64,
    minimum: u64,
    confidence: f64,
    tie_threshold: f64,
    drift_threshold: f64,
    target_bound: f64,
    drift: PageHinkley,
    seen: u64,
    drift_resets: u64,
}

impl AdaptiveTreeRegressor {
    pub(super) fn new(config: LearnerConfig) -> Self {
        Self {
            nodes: vec![Node::Leaf {
                depth: 0,
                data: Box::new(Leaf::new(Moments::default())),
            }],
            max_depth: config.tree_max_depth.min(MAX_DEPTH),
            grace_period: config.tree_grace_period.max(1),
            minimum: config.tree_min_leaf_samples.max(1),
            confidence: config.tree_split_confidence.clamp(f64::MIN_POSITIVE, 1.0),
            tie_threshold: config.tree_tie_threshold,
            drift_threshold: config.tree_drift_threshold,
            target_bound: config.max_target_seconds.max(1.0).ln_1p(),
            drift: PageHinkley::default(),
            seen: 0,
            drift_resets: 0,
        }
    }

    fn leaf_index(&self, features: &Features) -> usize {
        let mut index = 0;
        while let Node::Split {
            feature,
            threshold,
            left,
            right,
        } = &self.nodes[index]
        {
            index = if features[*feature] < *threshold {
                *left
            } else {
                *right
            };
        }
        index
    }

    fn reset(&mut self) {
        self.nodes.clear();
        self.nodes.push(Node::Leaf {
            depth: 0,
            data: Box::new(Leaf::new(Moments::default())),
        });
        self.drift = PageHinkley::default();
        self.drift_resets = self.drift_resets.saturating_add(1);
    }
}

impl OnlineLearner for AdaptiveTreeRegressor {
    fn predict(&self, features: &Features) -> f64 {
        if !valid_features(features) {
            return std::f64::consts::LN_2;
        }
        match &self.nodes[self.leaf_index(features)] {
            Node::Leaf { data, .. } => data.prediction.mean * self.target_bound,
            Node::Split { .. } => 0.0,
        }
    }

    fn update(&mut self, features: &Features, target: f64) -> UpdateOutcome {
        if !target.is_finite() || target < 0.0 || !valid_features(features) {
            return UpdateOutcome::Rejected;
        }
        let target = (target / self.target_bound).clamp(0.0, 1.0);
        let prediction = self.predict(features) / self.target_bound;
        if self
            .drift
            .observe((target - prediction).abs(), self.drift_threshold)
        {
            self.reset();
        }
        self.seen = self.seen.saturating_add(1);
        let index = self.leaf_index(features);
        let split = match &mut self.nodes[index] {
            Node::Leaf { depth, data } => {
                data.observe(features, target);
                if *depth >= self.max_depth || data.observations.count % self.grace_period != 0 {
                    return UpdateOutcome::Applied;
                }
                data.best_split(self.minimum)
                    .and_then(|(candidate, second)| {
                        // Normalized variance reduction lies in [0, 1/4]. Fixed bins make
                        // this a Hoeffding-style rule, not a full HATR confidence guarantee.
                        let epsilon = 0.25
                            * (-self.confidence.ln() / (2.0 * data.observations.count as f64))
                                .sqrt();
                        (candidate.gain > 1e-12
                            && (candidate.gain - second > epsilon || epsilon < self.tie_threshold))
                            .then_some((*depth + 1, candidate))
                    })
            }
            Node::Split { .. } => None,
        };
        if let Some((depth, candidate)) = split {
            let left = self.nodes.len();
            self.nodes.push(Node::Leaf {
                depth,
                data: Box::new(Leaf::new(candidate.left)),
            });
            let right = self.nodes.len();
            self.nodes.push(Node::Leaf {
                depth,
                data: Box::new(Leaf::new(candidate.right)),
            });
            self.nodes[index] = Node::Split {
                feature: candidate.feature,
                threshold: candidate.threshold,
                left,
                right,
            };
        }
        UpdateOutcome::Applied
    }

    fn samples(&self) -> u64 {
        self.seen
    }
}

fn valid_features(features: &Features) -> bool {
    features
        .iter()
        .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn features(value: f64) -> Features {
        let mut features = [0.0; FEATURE_COUNT];
        features[0] = 1.0;
        features[1] = value;
        features
    }

    #[test]
    fn piecewise_targets_grow_a_tree_and_beat_the_global_mean() {
        let config = LearnerConfig::default();
        let bound = config.max_target_seconds.ln_1p();
        let mut tree = AdaptiveTreeRegressor::new(config);
        for index in 0..2048 {
            let value = (index % 32) as f64 / 31.0;
            tree.update(
                &features(value),
                if value < 0.5 { 0.1 } else { 0.9 } * bound,
            );
        }
        let mut error = 0.0;
        for index in 0..32 {
            let value = index as f64 / 31.0;
            let target = if value < 0.5 { 0.1 } else { 0.9 };
            error += (tree.predict(&features(value)) / bound - target).powi(2);
        }
        assert!(tree.nodes.len() > 1);
        assert!(error / 32.0 < 0.02, "piecewise MSE = {}", error / 32.0);
        assert_eq!(tree.samples(), 2048);
    }

    #[test]
    fn constant_targets_remain_finite_without_useless_splits() {
        let config = LearnerConfig::default();
        let target = config.max_target_seconds.ln_1p() * 0.4;
        let mut tree = AdaptiveTreeRegressor::new(config);
        for index in 0..1024 {
            assert_eq!(
                tree.update(&features((index % 8) as f64 / 7.0), target),
                UpdateOutcome::Applied
            );
        }
        assert_eq!(tree.nodes.len(), 1);
        assert!((tree.predict(&features(0.5)) - target).abs() < 1e-10);
        assert_eq!(tree.predict(&features(f64::NAN)), std::f64::consts::LN_2);
        assert_eq!(
            tree.update(&features(0.0), f64::INFINITY),
            UpdateOutcome::Rejected
        );
        assert_eq!(
            tree.update(&features(f64::NAN), target),
            UpdateOutcome::Rejected
        );
        assert_eq!(tree.update(&features(1.5), target), UpdateOutcome::Rejected);
        assert_eq!(tree.samples(), 1024);
    }

    #[test]
    fn page_hinkley_resets_after_a_regime_change() {
        let config = LearnerConfig::default();
        let bound = config.max_target_seconds.ln_1p();
        let mut tree = AdaptiveTreeRegressor::new(config);
        for _ in 0..1024 {
            tree.update(&features(0.5), bound * 0.1);
        }
        let before = tree.drift_resets;
        for _ in 0..256 {
            assert_eq!(
                tree.update(&features(0.5), bound * 0.9),
                UpdateOutcome::Applied
            );
        }
        assert!(tree.drift_resets > before);
        assert!((tree.predict(&features(0.5)) / bound - 0.9).abs() < 0.05);
        assert_eq!(tree.samples(), 1280);
    }

    #[test]
    fn depth_and_histogram_storage_remain_bounded() {
        let mut tree = AdaptiveTreeRegressor::new(LearnerConfig::default());
        for index in 0..20_000 {
            let value = (index % 64) as f64 / 63.0;
            tree.update(&features(value), value * tree.target_bound);
        }
        assert!(tree.nodes.len() <= 31);
        assert!(tree.nodes.iter().all(|node| match node {
            Node::Leaf { depth, .. } => *depth <= MAX_DEPTH,
            Node::Split { .. } => true,
        }));
        assert!(tree.predict(&features(f64::INFINITY)).is_finite());
    }
}
