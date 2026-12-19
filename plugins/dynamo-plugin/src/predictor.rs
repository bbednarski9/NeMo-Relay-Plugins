// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-time forecasts of the idle gap after that request's response completes.

use std::collections::{HashMap, VecDeque};

use crate::harness::{HarnessMedians, MEDIAN_WINDOW, validate_harnesses};
use crate::think_time::{
    FEATURE_COUNT, Features, HISTORY_FEATURE_COUNT, LearnerConfig, LearnerKind, OnlineLearner,
    UpdateOutcome, build_learner,
};

const MAX_INFLIGHT_PER_SESSION: usize = 64;
const RECENT_REQUESTS: usize = 32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PredictionMode {
    Fixed,
    LastGap,
    Ewma,
    GlobalMedian,
    HarnessMedian,
    Linear,
}

impl PredictionMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::LastGap => "last_gap",
            Self::Ewma => "ewma",
            Self::GlobalMedian => "global_median",
            Self::HarnessMedian => "harness_median",
            Self::Linear => "linear",
        }
    }

    pub(crate) fn learner_kind(self) -> Option<LearnerKind> {
        match self {
            Self::Linear => Some(LearnerKind::Linear),
            _ => None,
        }
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.as_str() == value)
    }

    pub(crate) const ALL: [Self; 6] = [
        Self::Fixed,
        Self::LastGap,
        Self::Ewma,
        Self::GlobalMedian,
        Self::HarnessMedian,
        Self::Linear,
    ];
}

#[derive(Clone, Debug)]
pub(crate) struct PredictorConfig {
    pub(crate) mode: PredictionMode,
    pub(crate) alpha: f64,
    pub(crate) min_samples: u64,
    pub(crate) max_sessions: usize,
    pub(crate) idle_timeout_ms: u64,
    pub(crate) fixed_ms: f64,
    pub(crate) learner: LearnerConfig,
    pub(crate) harnesses: Vec<String>,
    pub(crate) harness_feature: bool,
}

impl Default for PredictorConfig {
    fn default() -> Self {
        Self {
            mode: PredictionMode::Fixed,
            alpha: 0.2,
            min_samples: 3,
            max_sessions: 4096,
            idle_timeout_ms: 86_400_000,
            fixed_ms: 1000.0,
            learner: LearnerConfig::default(),
            harnesses: Vec::new(),
            harness_feature: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Prediction {
    pub(crate) estimate_ms: f64,
    pub(crate) samples: u64,
    pub(crate) mode: PredictionMode,
    pub(crate) source: &'static str,
}

/// An opaque lifecycle identity; old callbacks cannot complete a replacement session.
#[derive(Debug)]
pub(crate) struct RequestToken {
    session: String,
    request: String,
    nonce: u64,
}

#[derive(Debug, Default)]
pub(crate) struct ArrivalSnapshot {
    pub(crate) token: Option<RequestToken>,
    pub(crate) prior_request_id: Option<String>,
    pub(crate) prior_prediction: Option<Prediction>,
    pub(crate) observed_gap_ms: Option<u64>,
    /// Signed prediction minus observation, computed before the learner updates.
    pub(crate) error_ms: Option<f64>,
    pub(crate) new_prediction: Option<Prediction>,
    pub(crate) skip_reason: Option<&'static str>,
    pub(crate) update_status: Option<UpdateOutcome>,
    pub(crate) training_target_capped: bool,
    pub(crate) harness_index: Option<usize>,
    pub(crate) prior_harness_index: Option<usize>,
}

impl ArrivalSnapshot {
    /// Whether this arrival resolved the preceding response's gap.
    pub(crate) fn gap_observed(&self) -> bool {
        self.observed_gap_ms.is_some()
    }

    /// Whether the learner applied this observation immediately.
    pub(crate) fn model_updated(&self) -> bool {
        self.update_status == Some(UpdateOutcome::Applied)
    }
}

#[derive(Debug, Default)]
pub(crate) struct CompletionSnapshot {
    pub(crate) pending_prediction: Option<Prediction>,
    pub(crate) skip_reason: Option<&'static str>,
}

#[derive(Debug)]
struct ActiveRequest {
    nonce: u64,
    arrived_at_ms: u64,
    prediction: Option<Prediction>,
    features: Option<Features>,
    harness_index: Option<usize>,
}

#[derive(Debug)]
struct PendingGap {
    request: String,
    completed_at_ms: u64,
    prediction: Option<Prediction>,
    features: Option<Features>,
    harness_index: Option<usize>,
}

#[derive(Debug, Default)]
struct Session {
    active: HashMap<String, ActiveRequest>,
    recent_requests: VecDeque<String>,
    pending: Option<PendingGap>,
    last_event_ms: u64,
    samples: u64,
    last_gap_ms: f64,
    ewma_gap_ms: f64,
    overlapping: bool,
    capacity_exceeded: bool,
    created_at_ms: Option<u64>,
    turns: u64,
    last_response_ms: u64,
}

impl Session {
    fn remember(&mut self, request: &str) {
        if self.recent_requests.len() == RECENT_REQUESTS {
            self.recent_requests.pop_front();
        }
        self.recent_requests.push_back(request.to_owned());
    }

    fn observe(&mut self, gap_ms: u64, alpha: f64) {
        let value = gap_ms as f64;
        self.ewma_gap_ms = if self.samples == 0 {
            value
        } else {
            self.ewma_gap_ms + alpha * (value - self.ewma_gap_ms)
        };
        self.samples = self.samples.saturating_add(1);
        self.last_gap_ms = value;
    }

    fn predict(&self, config: &PredictorConfig) -> Option<Prediction> {
        let estimate_ms = match config.mode {
            PredictionMode::Fixed => config.fixed_ms,
            _ if self.samples < config.min_samples => return None,
            PredictionMode::LastGap => self.last_gap_ms,
            PredictionMode::Ewma => self.ewma_gap_ms,
            _ => return None,
        };
        Some(Prediction {
            estimate_ms,
            samples: self.samples,
            mode: config.mode,
            source: if config.mode == PredictionMode::Fixed {
                "fixed"
            } else {
                "session_history"
            },
        })
    }

    /// Fixed transforms bound feature memory and avoid fitting a scaler on future data.
    fn features(&self, at_ms: u64, config: LearnerConfig) -> Features {
        let time_scale = config.max_target_seconds.ln_1p();
        let time_feature = |value_ms: f64| (value_ms / 1000.0).ln_1p().min(time_scale) / time_scale;
        let mut features = [0.0; FEATURE_COUNT];
        features[..HISTORY_FEATURE_COUNT].copy_from_slice(&[
            1.0,
            if self.samples > 0 { 1.0 } else { 0.0 },
            time_feature(self.last_gap_ms),
            time_feature(self.ewma_gap_ms),
            (self.samples as f64).ln_1p().min(1001.0_f64.ln()) / 1001.0_f64.ln(),
            (self.turns as f64).ln_1p().min(1001.0_f64.ln()) / 1001.0_f64.ln(),
            time_feature(at_ms.saturating_sub(self.created_at_ms.unwrap_or(at_ms)) as f64),
            time_feature(self.last_response_ms as f64),
        ]);
        features
    }
}

#[derive(Debug)]
pub(crate) struct ThinkTimePredictor {
    config: PredictorConfig,
    sessions: HashMap<String, Session>,
    next_nonce: u64,
    learner: Option<Box<dyn OnlineLearner>>,
    medians: HarnessMedians,
}

impl ThinkTimePredictor {
    pub(crate) fn new(config: PredictorConfig) -> Result<Self, String> {
        Self::with_learner(config, None)
    }

    /// Inject an owned model, or pass None to select the configured built-in learner.
    /// Baseline modes reject an injected model; session tracking remains predictor-owned.
    pub(crate) fn with_learner(
        config: PredictorConfig,
        learner: Option<Box<dyn OnlineLearner>>,
    ) -> Result<Self, String> {
        config.learner.validate()?;
        validate_harnesses(&config.harnesses)?;
        if config.harness_feature && config.harnesses.is_empty() {
            return Err("harness_feature requires at least one configured harness".into());
        }
        if matches!(
            config.mode,
            PredictionMode::GlobalMedian | PredictionMode::HarnessMedian
        ) && config.min_samples > MEDIAN_WINDOW as u64
        {
            return Err(format!(
                "median modes require min_samples <= {MEDIAN_WINDOW}"
            ));
        }
        if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha > 1.0 {
            return Err("alpha must be finite and in (0, 1]".into());
        }
        if config.min_samples == 0 || config.max_sessions == 0 || config.idle_timeout_ms == 0 {
            return Err("min_samples, max_sessions and idle_timeout_ms must be positive".into());
        }
        if !config.fixed_ms.is_finite() || config.fixed_ms < 0.0 {
            return Err("fixed_ms must be finite and nonnegative".into());
        }
        if learner.is_some() && config.mode.learner_kind().is_none() {
            return Err("an injected learner requires a contextual prediction mode".into());
        }
        let learner = learner.or_else(|| {
            config
                .mode
                .learner_kind()
                .map(|kind| build_learner(kind, config.learner))
        });
        Ok(Self {
            config,
            sessions: HashMap::new(),
            next_nonce: 1,
            learner,
            medians: HarnessMedians::default(),
        })
    }

    /// Resolve the prior gap, then freeze a forecast for the incoming request's future gap.
    pub(crate) fn on_arrival(
        &mut self,
        session: &str,
        request: &str,
        at_ms: u64,
    ) -> ArrivalSnapshot {
        self.on_arrival_with_harness(session, request, at_ms, None)
    }

    /// Resolve the prior request under its original harness before predicting the current request.
    pub(crate) fn on_arrival_with_harness(
        &mut self,
        session: &str,
        request: &str,
        at_ms: u64,
        harness: Option<&str>,
    ) -> ArrivalSnapshot {
        if session.is_empty() || request.is_empty() {
            return ArrivalSnapshot {
                skip_reason: Some("missing_identity"),
                ..ArrivalSnapshot::default()
            };
        }
        self.expire_idle(at_ms);
        let Some(next_nonce) = self.next_nonce.checked_add(1) else {
            return ArrivalSnapshot {
                skip_reason: Some("token_capacity"),
                ..ArrivalSnapshot::default()
            };
        };
        let nonce = self.next_nonce;
        self.next_nonce = next_nonce;
        self.make_room(session);
        let harness_index = harness.and_then(|label| {
            self.config
                .harnesses
                .iter()
                .position(|known| known == label)
        });
        let state = self.sessions.entry(session.to_owned()).or_default();
        if state.active.contains_key(request) || state.recent_requests.iter().any(|r| r == request)
        {
            return ArrivalSnapshot {
                skip_reason: Some("duplicate_arrival"),
                ..ArrivalSnapshot::default()
            };
        }
        state.remember(request);
        if state.capacity_exceeded || state.active.len() >= MAX_INFLIGHT_PER_SESSION {
            // Unknown completions from overflow cannot establish a later clean pairing.
            state.capacity_exceeded = true;
            state.pending = None;
            state.last_event_ms = state.last_event_ms.max(at_ms);
            return ArrivalSnapshot {
                skip_reason: Some("inflight_capacity"),
                ..ArrivalSnapshot::default()
            };
        }

        state.created_at_ms.get_or_insert(at_ms);
        state.turns = state.turns.saturating_add(1);
        let mut snapshot = ArrivalSnapshot {
            harness_index,
            ..ArrivalSnapshot::default()
        };
        let mut captured_features = None;
        if at_ms < state.last_event_ms {
            state.pending = None;
            state.overlapping = true;
            snapshot.skip_reason = Some("out_of_order");
        } else if !state.active.is_empty() || state.overlapping {
            state.pending = None;
            state.overlapping = true;
            snapshot.skip_reason = Some("overlap");
        } else {
            if let Some(pending) = state.pending.take() {
                let gap = at_ms - pending.completed_at_ms;
                snapshot.prior_request_id = Some(pending.request);
                snapshot.prior_harness_index = pending.harness_index;
                snapshot.error_ms = pending
                    .prediction
                    .as_ref()
                    .map(|p| p.estimate_ms - gap as f64);
                snapshot.prior_prediction = pending.prediction;
                snapshot.observed_gap_ms = Some(gap);
                // A later header must not relabel the gap predicted by the previous request.
                self.medians.observe(pending.harness_index, gap);
                if let (Some(model), Some(features)) = (&mut self.learner, pending.features) {
                    let seconds = gap as f64 / 1000.0;
                    let target = seconds.min(self.config.learner.max_target_seconds).ln_1p();
                    let outcome = model.update(&features, target);
                    snapshot.update_status = Some(outcome);
                    snapshot.training_target_capped =
                        seconds > self.config.learner.max_target_seconds;
                }
                state.observe(gap, self.config.alpha);
            }
            if let Some(model) = &self.learner {
                let mut features = state.features(at_ms, self.config.learner);
                if self.config.harness_feature
                    && let Some(index) = harness_index
                {
                    features[HISTORY_FEATURE_COUNT + index] = 1.0;
                }
                // The vector belongs to this request; keep it until its future gap is revealed.
                captured_features = Some(features);
                // Synchronous ownership keeps this prediction and sample count consistent.
                let samples = model.samples();
                if samples >= self.config.min_samples {
                    let log_estimate = model.predict(&features);
                    if log_estimate.is_finite() && log_estimate >= 0.0 {
                        let estimate_ms = log_estimate
                            .min(self.config.learner.max_target_seconds.ln_1p())
                            .exp_m1()
                            * 1000.0;
                        snapshot.new_prediction = Some(Prediction {
                            estimate_ms,
                            samples,
                            mode: self.config.mode,
                            source: "learner",
                        });
                    } else {
                        snapshot.skip_reason = Some("invalid_prediction");
                    }
                }
            } else if matches!(
                self.config.mode,
                PredictionMode::GlobalMedian | PredictionMode::HarnessMedian
            ) {
                let index = if self.config.mode == PredictionMode::HarnessMedian {
                    harness_index
                } else {
                    None
                };
                snapshot.new_prediction =
                    self.medians
                        .predict(index, self.config.min_samples)
                        .map(|median| Prediction {
                            estimate_ms: median.estimate_ms,
                            samples: median.samples,
                            mode: self.config.mode,
                            source: median.source,
                        });
            } else {
                snapshot.new_prediction = state.predict(&self.config);
            }
        }
        state.last_event_ms = state.last_event_ms.max(at_ms);
        state.active.insert(
            request.to_owned(),
            ActiveRequest {
                nonce,
                arrived_at_ms: at_ms,
                prediction: snapshot.new_prediction.clone(),
                features: captured_features,
                harness_index,
            },
        );
        snapshot.token = Some(RequestToken {
            session: session.to_owned(),
            request: request.to_owned(),
            nonce,
        });
        snapshot
    }

    /// Record only successful completion; the prediction remains the one issued at arrival.
    pub(crate) fn on_completion(&mut self, token: &RequestToken, at_ms: u64) -> CompletionSnapshot {
        let Some(state) = self.sessions.get_mut(&token.session) else {
            return CompletionSnapshot {
                skip_reason: Some("stale_completion"),
                ..CompletionSnapshot::default()
            };
        };
        let Some(active) = state.active.get(&token.request) else {
            return CompletionSnapshot {
                skip_reason: Some("stale_completion"),
                ..CompletionSnapshot::default()
            };
        };
        if active.nonce != token.nonce {
            return CompletionSnapshot {
                skip_reason: Some("stale_completion"),
                ..CompletionSnapshot::default()
            };
        }
        let active = state.active.remove(&token.request);
        let Some(active) = active else {
            return CompletionSnapshot::default();
        };
        let invalid_time = at_ms < state.last_event_ms || at_ms < active.arrived_at_ms;
        state.last_event_ms = state.last_event_ms.max(at_ms);
        if invalid_time || state.overlapping || state.capacity_exceeded {
            state.pending = None;
            if state.active.is_empty() {
                state.overlapping = false;
            }
            return CompletionSnapshot {
                skip_reason: Some(if invalid_time {
                    "out_of_order"
                } else if state.capacity_exceeded {
                    "inflight_capacity"
                } else {
                    "overlap"
                }),
                ..CompletionSnapshot::default()
            };
        }
        state.last_response_ms = at_ms - active.arrived_at_ms;
        state.pending = Some(PendingGap {
            request: token.request.clone(),
            completed_at_ms: at_ms,
            prediction: active.prediction.clone(),
            features: active.features,
            harness_index: active.harness_index,
        });
        CompletionSnapshot {
            pending_prediction: active.prediction,
            skip_reason: None,
        }
    }

    /// Suppress a failed, cancelled or dropped request's future observation.
    pub(crate) fn on_abort(&mut self, token: &RequestToken, at_ms: u64) {
        let Some(state) = self.sessions.get_mut(&token.session) else {
            return;
        };
        if state
            .active
            .get(&token.request)
            .is_none_or(|r| r.nonce != token.nonce)
        {
            return;
        }
        state.active.remove(&token.request);
        state.pending = None;
        state.last_event_ms = state.last_event_ms.max(at_ms);
        if state.active.is_empty() {
            state.overlapping = false;
        }
    }

    /// A session's unobserved final gap is censored, rather than a zero-duration sample.
    pub(crate) fn close_session(&mut self, session: &str) {
        self.sessions.remove(session);
    }

    fn expire_idle(&mut self, now_ms: u64) {
        let timeout = self.config.idle_timeout_ms;
        self.sessions.retain(|_, state| {
            !state.active.is_empty()
                || now_ms < state.last_event_ms
                || now_ms - state.last_event_ms < timeout
        });
    }

    fn make_room(&mut self, session: &str) {
        if self.sessions.contains_key(session) || self.sessions.len() < self.config.max_sessions {
            return;
        }
        // Prefer idle state, but bound memory even when all retained sessions are active.
        // Break equal-time ties by session ID so retention does not depend on hash order.
        let victim = self
            .sessions
            .iter()
            .min_by_key(|&(key, state)| {
                (!state.active.is_empty(), state.last_event_ms, key.as_str())
            })
            .map(|(key, _)| key.clone());
        if let Some(victim) = victim {
            self.sessions.remove(&victim);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct RecordingLearner {
        labels: std::sync::Arc<std::sync::Mutex<Vec<(Features, f64)>>>,
    }

    impl OnlineLearner for RecordingLearner {
        fn predict(&self, _: &Features) -> f64 {
            (1.0 + self.samples() as f64).ln_1p()
        }

        fn update(&mut self, features: &Features, target: f64) -> UpdateOutcome {
            self.labels.lock().unwrap().push((*features, target));
            UpdateOutcome::Applied
        }

        fn samples(&self) -> u64 {
            self.labels.lock().unwrap().len() as u64
        }
    }

    /// An unfamiliar model receives frozen features only after the next gap becomes observable.
    #[test]
    fn injected_learner_uses_the_shared_delayed_label_lifecycle() {
        use std::sync::{Arc, Mutex};

        let labels = Arc::new(Mutex::new(Vec::new()));
        let model = RecordingLearner {
            labels: Arc::clone(&labels),
        };
        let mut predictor = ThinkTimePredictor::with_learner(
            PredictorConfig {
                mode: PredictionMode::Linear,
                ..PredictorConfig::default()
            },
            Some(Box::new(model)),
        )
        .unwrap();
        let mut arrival = predictor.on_arrival("session", "first", 0);
        assert!(arrival.new_prediction.is_none());
        assert!(labels.lock().unwrap().is_empty());
        for (index, completed, next_arrival, gap) in
            [(0, 10, 110, 100), (1, 120, 320, 200), (2, 330, 630, 300)]
        {
            let frozen = predictor.sessions["session"]
                .active
                .values()
                .next()
                .unwrap()
                .features
                .unwrap();
            predictor.on_completion(arrival.token.as_ref().unwrap(), completed);
            assert_eq!(labels.lock().unwrap().len(), index);
            arrival = predictor.on_arrival("session", &format!("next-{index}"), next_arrival);
            assert!(arrival.model_updated());
            let recorded = labels.lock().unwrap();
            assert_eq!(recorded[index].0, frozen);
            assert_eq!(recorded[index].1, (gap as f64 / 1000.0).ln_1p());
        }
        let issued = arrival.new_prediction.clone().unwrap();
        assert_eq!(issued.samples, 3);
        assert!((issued.estimate_ms - 4000.0).abs() < 1e-9);
        predictor.on_completion(arrival.token.as_ref().unwrap(), 640);
        let next = predictor.on_arrival("session", "last", 1040);
        assert_eq!(next.prior_prediction, Some(issued.clone()));
        assert_eq!(next.error_ms, Some(issued.estimate_ms - 400.0));
        assert!((next.new_prediction.unwrap().estimate_ms - 5000.0).abs() < 1e-9);
    }

    #[derive(Debug)]
    struct ConstantLearner(f64);

    impl OnlineLearner for ConstantLearner {
        fn predict(&self, _: &Features) -> f64 {
            self.0
        }
        fn update(&mut self, _: &Features, _: f64) -> UpdateOutcome {
            UpdateOutcome::Rejected
        }
        fn samples(&self) -> u64 {
            3
        }
    }

    #[test]
    fn injected_models_cannot_replace_baselines_or_bypass_prediction_limits() {
        for mode in [
            PredictionMode::Fixed,
            PredictionMode::LastGap,
            PredictionMode::Ewma,
        ] {
            assert!(
                ThinkTimePredictor::with_learner(
                    PredictorConfig {
                        mode,
                        ..PredictorConfig::default()
                    },
                    Some(Box::new(ConstantLearner(1.0))),
                )
                .is_err()
            );
        }
        for value in [f64::NAN, f64::INFINITY, -1.0, f64::MAX] {
            let mut predictor = ThinkTimePredictor::with_learner(
                PredictorConfig {
                    mode: PredictionMode::Linear,
                    learner: LearnerConfig {
                        max_target_seconds: 2.0,
                        ..LearnerConfig::default()
                    },
                    ..PredictorConfig::default()
                },
                Some(Box::new(ConstantLearner(value))),
            )
            .unwrap();
            let result = predictor.on_arrival("new-session", "first", 0);
            if value == f64::MAX {
                assert!((result.new_prediction.unwrap().estimate_ms - 2000.0).abs() < 1e-9);
            } else {
                assert!(result.new_prediction.is_none());
                assert_eq!(result.skip_reason, Some("invalid_prediction"));
            }
        }
    }

    /// Observing a gap and accepting it for model training are independent outcomes.
    #[test]
    fn rejected_update_keeps_the_observation_and_original_forecast() {
        let mut predictor = ThinkTimePredictor::with_learner(
            PredictorConfig {
                mode: PredictionMode::Linear,
                ..PredictorConfig::default()
            },
            Some(Box::new(ConstantLearner(2.0_f64.ln()))),
        )
        .unwrap();
        let first = predictor.on_arrival("s", "first", 0);
        predictor.on_completion(first.token.as_ref().unwrap(), 10);
        let next = predictor.on_arrival("s", "next", 110);

        assert!(next.gap_observed());
        assert_eq!(next.observed_gap_ms, Some(100));
        assert_eq!(next.prior_prediction, first.new_prediction);
        assert!((next.error_ms.unwrap() - 900.0).abs() < 1e-9);
        assert_eq!(next.update_status, Some(UpdateOutcome::Rejected));
        assert!(!next.model_updated());
        assert_eq!(predictor.sessions["s"].samples, 1);
        assert_eq!(next.new_prediction.unwrap().samples, 3);
    }

    /// Interleaved independent sessions must resolve each gap exactly once under shared updates.
    #[test]
    fn concurrent_sessions_keep_lifecycle_and_model_counts_consistent() {
        use std::sync::{Arc, Mutex};
        use std::thread;

        for mode in LEARNED_MODES {
            let predictor = ThinkTimePredictor::new(PredictorConfig {
                mode,
                ..PredictorConfig::default()
            })
            .unwrap();
            let shared = Arc::new(Mutex::new((predictor, 0_u64)));
            let threads = (0..8)
                .map(|index| {
                    let shared = Arc::clone(&shared);
                    thread::spawn(move || {
                        let session = format!("session-{index}");
                        for request in 0..64 {
                            let token = {
                                let mut guard = shared.lock().unwrap();
                                let (predictor, clock) = &mut *guard;
                                *clock += 1;
                                predictor
                                    .on_arrival(&session, &request.to_string(), *clock)
                                    .token
                                    .unwrap()
                            };
                            thread::yield_now();
                            let mut guard = shared.lock().unwrap();
                            let (predictor, clock) = &mut *guard;
                            *clock += 10;
                            assert!(
                                predictor
                                    .on_completion(&token, *clock)
                                    .skip_reason
                                    .is_none()
                            );
                        }
                    })
                })
                .collect::<Vec<_>>();
            for thread in threads {
                thread.join().unwrap();
            }
            let mut guard = shared.lock().unwrap();
            let (predictor, clock) = &mut *guard;
            *clock += 1;
            let prediction = predictor
                .on_arrival("new-session", "probe", *clock)
                .new_prediction
                .unwrap();
            assert_eq!(prediction.samples, 8 * 63);
            assert!(prediction.estimate_ms.is_finite());
        }
    }

    fn predictor(mode: PredictionMode) -> ThinkTimePredictor {
        ThinkTimePredictor::new(PredictorConfig {
            mode,
            min_samples: 1,
            ..PredictorConfig::default()
        })
        .unwrap()
    }

    fn start(p: &mut ThinkTimePredictor, session: &str, request: &str, at: u64) -> RequestToken {
        p.on_arrival(session, request, at).token.unwrap()
    }

    #[test]
    fn scores_frozen_prediction_before_learning_the_new_gap() {
        let mut p = predictor(PredictionMode::Ewma);
        let a = start(&mut p, "s", "a", 0);
        p.on_completion(&a, 100);
        let b = p.on_arrival("s", "b", 1100);
        assert_eq!(b.observed_gap_ms, Some(1000));
        assert!(b.prior_prediction.is_none());
        assert_eq!(b.new_prediction.as_ref().unwrap().estimate_ms, 1000.0);
        let completed = p.on_completion(b.token.as_ref().unwrap(), 1200);
        assert_eq!(completed.pending_prediction, b.new_prediction);
        let c = p.on_arrival("s", "c", 4200);
        assert_eq!(c.prior_request_id.as_deref(), Some("b"));
        assert_eq!(c.prior_prediction.unwrap().estimate_ms, 1000.0);
        assert_eq!(c.error_ms, Some(-2000.0));
        assert_eq!(c.new_prediction.unwrap().estimate_ms, 1400.0);
    }

    #[test]
    fn last_gap_and_fixed_are_distinct_baselines() {
        for (mode, expected) in [
            (PredictionMode::Fixed, 1000.0),
            (PredictionMode::LastGap, 700.0),
        ] {
            let mut p = predictor(mode);
            let a = start(&mut p, "s", "a", 0);
            p.on_completion(&a, 10);
            let b = p.on_arrival("s", "b", 710);
            assert_eq!(b.new_prediction.unwrap().estimate_ms, expected);
        }
    }

    #[test]
    fn warmup_is_explicit_and_sessions_do_not_share_observations() {
        let mut p = ThinkTimePredictor::new(PredictorConfig {
            mode: PredictionMode::Ewma,
            min_samples: 2,
            ..PredictorConfig::default()
        })
        .unwrap();
        let a = start(&mut p, "s", "a", 0);
        p.on_completion(&a, 10);
        let b = p.on_arrival("s", "b", 110);
        assert!(b.new_prediction.is_none());
        p.on_completion(b.token.as_ref().unwrap(), 120);
        assert!(p.on_arrival("other", "x", 125).observed_gap_ms.is_none());
        let c = p.on_arrival("s", "c", 220);
        assert_eq!(c.new_prediction.unwrap().samples, 2);
    }

    #[test]
    fn overlapping_requests_require_a_new_clean_measurement_epoch() {
        let mut p = predictor(PredictionMode::Ewma);
        let a = start(&mut p, "s", "a", 0);
        let b = p.on_arrival("s", "b", 10);
        assert_eq!(b.skip_reason, Some("overlap"));
        assert_eq!(p.on_completion(&a, 20).skip_reason, Some("overlap"));
        p.on_completion(b.token.as_ref().unwrap(), 30);
        let c = p.on_arrival("s", "c", 40);
        assert!(!c.gap_observed());
        p.on_completion(c.token.as_ref().unwrap(), 50);
        assert_eq!(p.on_arrival("s", "d", 60).observed_gap_ms, Some(10));
    }

    #[test]
    fn abort_and_session_end_do_not_create_training_labels() {
        let mut p = predictor(PredictionMode::Ewma);
        let a = start(&mut p, "s", "a", 0);
        p.on_abort(&a, 10);
        assert_eq!(
            p.on_completion(&a, 11).skip_reason,
            Some("stale_completion")
        );
        let b = p.on_arrival("s", "b", 20);
        assert!(!b.gap_observed());
        p.on_completion(b.token.as_ref().unwrap(), 30);
        p.close_session("s");
        assert!(!p.on_arrival("s", "c", 40).gap_observed());
    }

    #[test]
    fn expiry_drops_censored_gap_but_does_not_expire_active_generation() {
        let mut p = ThinkTimePredictor::new(PredictorConfig {
            mode: PredictionMode::Ewma,
            idle_timeout_ms: 100,
            ..PredictorConfig::default()
        })
        .unwrap();
        let a = start(&mut p, "s", "a", 0);
        start(&mut p, "other", "x", 500);
        assert!(p.on_completion(&a, 1000).skip_reason.is_none());
        assert!(p.on_arrival("s", "b", 1100).observed_gap_ms.is_none());
    }

    #[test]
    fn duplicate_and_reordered_events_cannot_create_a_negative_or_repeated_label() {
        let mut p = predictor(PredictionMode::Ewma);
        let a = start(&mut p, "s", "a", 10);
        assert_eq!(
            p.on_arrival("s", "a", 11).skip_reason,
            Some("duplicate_arrival")
        );
        p.on_completion(&a, 20);
        assert_eq!(
            p.on_completion(&a, 21).skip_reason,
            Some("stale_completion")
        );
        let b = p.on_arrival("s", "b", 15);
        assert_eq!(b.skip_reason, Some("out_of_order"));
        assert!(!b.gap_observed());
        p.on_completion(b.token.as_ref().unwrap(), 30);
        assert!(!p.on_arrival("s", "c", 40).gap_observed());
    }

    #[test]
    fn eviction_and_reused_identity_reject_late_completion_tokens() {
        let mut p = ThinkTimePredictor::new(PredictorConfig {
            max_sessions: 1,
            ..PredictorConfig::default()
        })
        .unwrap();
        let old = start(&mut p, "s", "a", 0);
        start(&mut p, "other", "x", 1);
        let new = start(&mut p, "s", "a", 2);
        assert_eq!(
            p.on_completion(&old, 3).skip_reason,
            Some("stale_completion")
        );
        assert!(p.on_completion(&new, 4).skip_reason.is_none());
        assert_eq!(p.on_arrival("s", "b", 5).observed_gap_ms, Some(1));
        assert_eq!(p.sessions.len(), 1);
    }

    /// Equal-time eviction must retain the same sessions across modes and insertion orders.
    #[test]
    fn eviction_breaks_equal_time_ties_by_session_id() {
        for mode in PredictionMode::ALL {
            for active in [false, true] {
                for sessions in [["b", "a"], ["a", "b"]] {
                    let mut p = ThinkTimePredictor::new(PredictorConfig {
                        mode,
                        max_sessions: 2,
                        ..PredictorConfig::default()
                    })
                    .unwrap();
                    let tokens = sessions.map(|session| start(&mut p, session, "first", 0));
                    if !active {
                        for token in tokens {
                            p.on_completion(&token, 10);
                        }
                    }
                    start(&mut p, "new", "first", 20);
                    assert!(!p.sessions.contains_key("a"));
                    assert!(p.sessions.contains_key("b"));
                    assert_eq!(p.sessions.len(), 2);
                }
            }
        }
    }

    #[test]
    fn overlapping_capacity_fails_closed_until_state_expires() {
        let mut p = predictor(PredictionMode::Ewma);
        let mut tokens = Vec::new();
        for i in 0..MAX_INFLIGHT_PER_SESSION {
            tokens.push(start(&mut p, "s", &i.to_string(), i as u64));
        }
        let overflow = p.on_arrival("s", "overflow", 100);
        assert_eq!(overflow.skip_reason, Some("inflight_capacity"));
        assert!(overflow.token.is_none());
        for token in tokens {
            p.on_completion(&token, 200);
        }
        assert_eq!(
            p.on_arrival("s", "later", 300).skip_reason,
            Some("inflight_capacity")
        );
        assert!(p.sessions["s"].active.len() <= MAX_INFLIGHT_PER_SESSION);
    }

    #[test]
    fn valid_zero_gap_is_not_confused_with_overlap() {
        let mut p = predictor(PredictionMode::LastGap);
        let a = start(&mut p, "s", "a", 0);
        p.on_completion(&a, 10);
        let b = p.on_arrival("s", "b", 10);
        assert_eq!(b.observed_gap_ms, Some(0));
        assert_eq!(b.new_prediction.unwrap().estimate_ms, 0.0);
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        assert!(
            ThinkTimePredictor::new(PredictorConfig {
                alpha: f64::NAN,
                ..PredictorConfig::default()
            })
            .is_err()
        );
        assert!(
            ThinkTimePredictor::new(PredictorConfig {
                max_sessions: 0,
                ..PredictorConfig::default()
            })
            .is_err()
        );
    }

    const LEARNED_MODES: [PredictionMode; 1] = [PredictionMode::Linear];

    fn learned_predictor(mode: PredictionMode) -> ThinkTimePredictor {
        ThinkTimePredictor::new(PredictorConfig {
            mode,
            min_samples: 3,
            ..PredictorConfig::default()
        })
        .unwrap()
    }

    // Distinct sessions supply real delayed labels without giving any one session a history.
    fn warm_pooled_model(p: &mut ThinkTimePredictor) {
        for index in 0..3 {
            let session = format!("warm-{index}");
            let at = index * 2000;
            let request = start(p, &session, "first", at);
            p.on_completion(&request, at + 10);
            let next = p.on_arrival(&session, "next", at + 1010);
            assert!(next.model_updated());
            if index < 2 {
                assert!(next.new_prediction.is_none());
            } else {
                assert_eq!(next.new_prediction.as_ref().unwrap().samples, 3);
            }
            p.on_abort(next.token.as_ref().unwrap(), at + 1020);
        }
    }

    #[test]
    fn learned_modes_share_warmup_across_sessions_without_inventing_session_history() {
        for mode in LEARNED_MODES {
            let mut p = learned_predictor(mode);
            warm_pooled_model(&mut p);
            let cold = p.on_arrival("new-session", "first", 6000);
            assert!(cold.observed_gap_ms.is_none());
            assert!(!cold.model_updated());
            assert_eq!(p.sessions["new-session"].samples, 0);
            let prediction = cold.new_prediction.unwrap();
            assert_eq!(prediction.samples, 3);
            assert_eq!(prediction.mode, mode);
            assert!(prediction.estimate_ms.is_finite());
        }
    }

    #[test]
    fn training_uses_request_time_features_before_response_duration_and_future_gap_are_known() {
        use crate::think_time::Optimizer;

        let config = PredictorConfig {
            mode: PredictionMode::Linear,
            min_samples: 3,
            learner: LearnerConfig {
                optimizer: Optimizer::Sgd,
                learning_rate: 0.1,
                l2: 0.0,
                ..LearnerConfig::default()
            },
            ..PredictorConfig::default()
        };
        let mut short_responses = ThinkTimePredictor::new(config.clone()).unwrap();
        let mut long_responses = ThinkTimePredictor::new(config).unwrap();
        // The traces differ only in response durations, not forecast-time inputs or gap labels.
        for (p, response_duration) in [(&mut short_responses, 10), (&mut long_responses, 10_000)] {
            for index in 0..3 {
                let session = format!("context-{index}");
                let arrived_at = index * 20_000;
                let first = start(p, &session, "first", arrived_at);
                let frozen = p.sessions[&session].active["first"].features.unwrap();
                assert_eq!(frozen[7], 0.0);
                p.on_completion(&first, arrived_at + response_duration);
                assert_eq!(
                    p.sessions[&session].pending.as_ref().unwrap().features,
                    Some(frozen)
                );
                let next = p.on_arrival(&session, "next", arrived_at + response_duration + 500);
                let current = p.sessions[&session].active["next"].features.unwrap();
                assert!(current[7] > frozen[7]);
                assert_ne!(current, frozen);
                assert!(next.model_updated());
                p.on_abort(
                    next.token.as_ref().unwrap(),
                    arrived_at + response_duration + 501,
                );
            }
        }
        let short = short_responses.on_arrival("held-out", "first", 100_000);
        let long = long_responses.on_arrival("held-out", "first", 100_000);
        assert_eq!(short.new_prediction, long.new_prediction);
    }

    #[test]
    fn learned_modes_score_the_issued_forecast_after_other_sessions_update_the_model() {
        for mode in LEARNED_MODES {
            let mut p = learned_predictor(mode);
            warm_pooled_model(&mut p);
            let original = p.on_arrival("waiting", "first", 10_000);
            let issued = original.new_prediction.unwrap();
            p.on_completion(original.token.as_ref().unwrap(), 10_010);
            for index in 0..3 {
                let session = format!("interleaved-{index}");
                let at = 11_000 + index * 1000;
                let request = start(&mut p, &session, "first", at);
                p.on_completion(&request, at + 10);
                let next = p.on_arrival(&session, "next", at + 510);
                assert!(next.model_updated());
                p.on_abort(next.token.as_ref().unwrap(), at + 520);
            }
            let updated = p
                .on_arrival("probe", "first", 14_000)
                .new_prediction
                .unwrap();
            assert_ne!(updated.estimate_ms, issued.estimate_ms);
            let resolved = p.on_arrival("waiting", "next", 20_010);
            assert_eq!(resolved.prior_request_id.as_deref(), Some("first"));
            assert_eq!(resolved.prior_prediction.as_ref(), Some(&issued));
            assert_eq!(resolved.observed_gap_ms, Some(10_000));
            assert_eq!(resolved.error_ms, Some(issued.estimate_ms - 10_000.0));
            assert_eq!(resolved.new_prediction.unwrap().samples, 7);
        }
    }

    #[test]
    fn learned_modes_do_not_train_on_aborts_overlap_or_closed_session_tails() {
        for mode in LEARNED_MODES {
            let mut p = learned_predictor(mode);
            warm_pooled_model(&mut p);
            let aborted = start(&mut p, "aborted", "first", 6000);
            p.on_abort(&aborted, 6010);
            let after_abort = p.on_arrival("aborted", "next", 6500);
            assert!(!after_abort.gap_observed());
            assert!(!after_abort.model_updated());
            assert_eq!(after_abort.new_prediction.unwrap().samples, 3);

            let first = start(&mut p, "overlap", "first", 7000);
            let overlapping = p.on_arrival("overlap", "second", 7010);
            p.on_completion(&first, 7020);
            p.on_completion(overlapping.token.as_ref().unwrap(), 7030);
            let clean = p.on_arrival("overlap", "clean", 7100);
            assert!(!clean.gap_observed());
            assert!(!clean.model_updated());
            assert_eq!(clean.new_prediction.unwrap().samples, 3);

            let final_request = start(&mut p, "closed", "first", 8000);
            p.on_completion(&final_request, 8010);
            p.close_session("closed");
            let reopened = p.on_arrival("closed", "next", 9000);
            assert!(!reopened.gap_observed());
            assert!(!reopened.model_updated());
            assert_eq!(reopened.new_prediction.unwrap().samples, 3);
        }
    }

    #[test]
    fn learned_modes_report_raw_gap_error_when_training_target_is_capped() {
        for mode in LEARNED_MODES {
            let mut p = ThinkTimePredictor::new(PredictorConfig {
                mode,
                min_samples: 3,
                learner: LearnerConfig {
                    max_target_seconds: 2.0,
                    ..LearnerConfig::default()
                },
                ..PredictorConfig::default()
            })
            .unwrap();
            warm_pooled_model(&mut p);
            let current = p.on_arrival("capped", "first", 6000);
            let issued = current.new_prediction.unwrap();
            p.on_completion(current.token.as_ref().unwrap(), 6010);
            let next = p.on_arrival("capped", "next", 12_010);
            assert_eq!(next.observed_gap_ms, Some(6000));
            assert_eq!(next.error_ms, Some(issued.estimate_ms - 6000.0));
            assert!(next.training_target_capped);
            assert!(next.model_updated());
            let prediction = next.new_prediction.unwrap();
            assert_eq!(prediction.samples, 4);
            assert!(prediction.estimate_ms <= 2000.0 + 1e-9);
        }
    }

    #[test]
    fn harness_median_uses_group_then_global_without_session_warmup() {
        let mut predictor = ThinkTimePredictor::new(PredictorConfig {
            mode: PredictionMode::HarnessMedian,
            min_samples: 1,
            harnesses: vec!["codex".into(), "mini-swe".into()],
            ..PredictorConfig::default()
        })
        .unwrap();
        let first = predictor.on_arrival_with_harness("a", "a", 0, Some("codex"));
        assert!(first.new_prediction.is_none());
        predictor.on_completion(first.token.as_ref().unwrap(), 10);
        let second = predictor.on_arrival_with_harness("a", "b", 110, Some("codex"));
        assert_eq!(second.new_prediction.unwrap().source, "harness_median");
        for (index, label) in [Some("mini-swe"), None, Some("unknown")]
            .into_iter()
            .enumerate()
        {
            let forecast = predictor
                .on_arrival_with_harness(&format!("probe-{index}"), "a", 120, label)
                .new_prediction
                .unwrap();
            assert_eq!(forecast.source, "global_median");
            assert_eq!(forecast.estimate_ms, 100.0);
        }
    }

    /// The current header cannot assign a completed gap to a new harness.
    #[test]
    fn median_cohort_is_frozen_when_the_request_arrives() {
        let mut predictor = ThinkTimePredictor::new(PredictorConfig {
            mode: PredictionMode::HarnessMedian,
            min_samples: 1,
            harnesses: vec!["codex".into(), "mini-swe".into()],
            ..PredictorConfig::default()
        })
        .unwrap();
        let first = predictor.on_arrival_with_harness("s", "a", 0, Some("codex"));
        predictor.on_completion(first.token.as_ref().unwrap(), 10);
        let next = predictor.on_arrival_with_harness("s", "b", 110, Some("mini-swe"));
        assert_eq!(next.harness_index, Some(1));
        assert_eq!(next.prior_harness_index, Some(0));
        assert_eq!(
            predictor.medians.predict(Some(0), 1).unwrap().source,
            "harness_median"
        );
        assert_eq!(
            predictor.medians.predict(Some(1), 1).unwrap().source,
            "global_median"
        );
    }

    #[test]
    fn harness_features_and_gap_cohorts_are_frozen_at_request_arrival() {
        use std::sync::{Arc, Mutex};

        let labels = Arc::new(Mutex::new(Vec::new()));
        let mut predictor = ThinkTimePredictor::with_learner(
            PredictorConfig {
                mode: PredictionMode::Linear,
                min_samples: 1,
                harnesses: vec!["codex".into(), "mini-swe".into()],
                harness_feature: true,
                ..PredictorConfig::default()
            },
            Some(Box::new(RecordingLearner {
                labels: Arc::clone(&labels),
            })),
        )
        .unwrap();
        let first = predictor.on_arrival_with_harness("s", "a", 0, Some("codex"));
        assert_eq!(first.harness_index, Some(0));
        predictor.on_completion(first.token.as_ref().unwrap(), 10);
        let next = predictor.on_arrival_with_harness("s", "b", 110, Some("mini-swe"));
        assert_eq!(next.harness_index, Some(1));
        assert_eq!(next.prior_harness_index, Some(0));
        let recorded = labels.lock().unwrap();
        let frozen = recorded[0].0;
        assert_eq!(frozen[HISTORY_FEATURE_COUNT], 1.0);
        assert_eq!(frozen[HISTORY_FEATURE_COUNT + 1], 0.0);
        let current = predictor.sessions["s"].active["b"].features.unwrap();
        assert_eq!(current[HISTORY_FEATURE_COUNT], 0.0);
        assert_eq!(current[HISTORY_FEATURE_COUNT + 1], 1.0);
        assert_eq!(
            predictor.medians.predict(Some(0), 1).unwrap().source,
            "harness_median"
        );
        assert_eq!(
            predictor.medians.predict(Some(1), 1).unwrap().source,
            "global_median"
        );
    }

    #[test]
    fn optional_harness_features_do_not_guess_missing_or_unknown_labels() {
        for (enabled, label, expected_index) in [
            (false, Some("codex"), Some(0)),
            (true, None, None),
            (true, Some("unknown"), None),
            (true, Some("Codex"), None),
        ] {
            let mut predictor = ThinkTimePredictor::new(PredictorConfig {
                mode: PredictionMode::Linear,
                harnesses: vec!["codex".into()],
                harness_feature: enabled,
                ..PredictorConfig::default()
            })
            .unwrap();
            let arrival = predictor.on_arrival_with_harness("s", "a", 0, label);
            assert_eq!(arrival.harness_index, expected_index);
            let features = predictor.sessions["s"].active["a"].features.unwrap();
            assert!(
                features[HISTORY_FEATURE_COUNT..]
                    .iter()
                    .all(|value| *value == 0.0)
            );
        }
    }
}
