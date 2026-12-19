// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo timing hints, with optional estimates of the gap after a response.

mod harness;
mod predictor;
mod think_time;

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Instant;

use futures::Stream;
use nemo_relay_plugin::{
    ConfigDiagnostic, DiagnosticLevel, Json, LlmInputStream, LlmJsonAsyncStream, LlmRequest,
    LlmRequestInterceptOutcome, Plugin, PluginContext, PluginError, PluginFuture, PluginRuntime,
};
use serde_json::{Map, json};

use think_time::{FEATURE_NAMES, FEATURE_SCHEMA, LearnerConfig};

use predictor::{
    ArrivalSnapshot, Prediction, PredictionMode, PredictorConfig, RequestToken, ThinkTimePredictor,
};

const NEXT_THINK_TIME: &str = "x-dynamo-next-think-time";
const HARNESS: &str = "x-nemo-relay-harness";
const SESSION_ID: &str = "x-dynamo-session-id";
const SESSION_FINAL: &str = "x-dynamo-session-final";
const FIXED_SECONDS: &str = "1";

struct DynamoPlugin;

/// Fixed mode keeps the original header-only path. Learned modes default to shadow.
struct Config {
    predictor: PredictorConfig,
    shadow: bool,
}

fn parse_config(values: &Map<String, Json>) -> Result<Config, String> {
    for key in values.keys() {
        if !matches!(
            key.as_str(),
            "mode"
                | "shadow"
                | "alpha"
                | "min_samples"
                | "learner"
                | "harnesses"
                | "harness_feature"
        ) {
            return Err(format!("Unknown Dynamo plugin setting: {key}"));
        }
    }
    let mut predictor = PredictorConfig::default();
    if let Some(mode) = values.get("mode") {
        predictor.mode = mode
            .as_str()
            .and_then(PredictionMode::parse)
            .ok_or("unknown prediction mode; see the plugin schema")?;
    }
    if let Some(alpha) = values.get("alpha") {
        predictor.alpha = alpha.as_f64().ok_or("alpha must be a number")?;
    }
    if let Some(samples) = values.get("min_samples") {
        predictor.min_samples = samples
            .as_u64()
            .ok_or("min_samples must be a positive integer")?;
    }
    if let Some(learner) = values.get("learner") {
        predictor.learner =
            LearnerConfig::parse(learner.as_object().ok_or("learner must be an object")?)?;
    }
    if let Some(labels) = values.get("harnesses") {
        predictor.harnesses = labels
            .as_array()
            .ok_or("harnesses must be an array of strings")?
            .iter()
            .map(|label| {
                label
                    .as_str()
                    .map(str::to_owned)
                    .ok_or("harnesses must contain strings")
            })
            .collect::<Result<_, _>>()?;
    }
    if let Some(value) = values.get("harness_feature") {
        predictor.harness_feature = value.as_bool().ok_or("harness_feature must be a boolean")?;
    }
    let shadow = match values.get("shadow") {
        None => true,
        Some(value) => value.as_bool().ok_or("shadow must be a boolean")?,
    };
    ThinkTimePredictor::new(predictor.clone())?;
    Ok(Config { predictor, shadow })
}

/// Replace every case variant without changing content or unrelated headers.
fn set_next_think_time(headers: &mut Map<String, Json>, seconds: &str) {
    headers.retain(|key, _| !key.eq_ignore_ascii_case(NEXT_THINK_TIME));
    headers.insert(NEXT_THINK_TIME.into(), Json::String(seconds.into()));
}

/// Ambiguous or invalid identities must not combine unrelated sessions.
fn unique_header<'a>(headers: &'a Map<String, Json>, name: &str) -> Option<&'a str> {
    let mut matches = headers
        .iter()
        .filter(|(key, _)| key.eq_ignore_ascii_case(name));
    let (_, value) = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    let value = value.as_str()?;
    if value.trim().is_empty() || value.len() > 1024 || value.chars().any(char::is_control) {
        return None;
    }
    Some(value)
}

fn prediction_json(prediction: Option<&Prediction>) -> Json {
    prediction.map_or(Json::Null, |value| {
        json!({"estimate_ms": value.estimate_ms, "samples": value.samples,
            "mode": value.mode.as_str(), "source": value.source,
            "model_version": value.mode.learner_kind().map(|_| value.samples)})
    })
}

/// Close known-final sessions before forwarding, so a late callback cannot erase a newer run.
fn observe_arrival(
    predictor: &mut ThinkTimePredictor,
    session: &str,
    call_id: &str,
    at_ms: u64,
    session_final: bool,
    harness: Option<&str>,
) -> Option<ArrivalSnapshot> {
    if session_final {
        predictor.close_session(session);
        None
    } else {
        Some(match harness {
            Some(label) => predictor.on_arrival_with_harness(session, call_id, at_ms, Some(label)),
            None => predictor.on_arrival(session, call_id, at_ms),
        })
    }
}

/// State belongs to this installed component, rather than a serving worker.
struct ObservationState {
    predictor: Mutex<ThinkTimePredictor>,
    runtime: PluginRuntime,
    config: Config,
    started: Instant,
    next_call: AtomicU64,
}

impl ObservationState {
    fn new(config: Config, context: &PluginContext<'_>) -> nemo_relay_plugin::Result<Self> {
        let predictor = ThinkTimePredictor::new(config.predictor.clone())?;
        Ok(Self {
            predictor: Mutex::new(predictor),
            runtime: context.runtime(),
            config,
            started: Instant::now(),
            next_call: AtomicU64::new(1),
        })
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn with_predictor<T>(&self, callback: impl FnOnce(&mut ThinkTimePredictor) -> T) -> T {
        let mut predictor = match self.predictor.lock() {
            Ok(predictor) => predictor,
            Err(poisoned) => poisoned.into_inner(),
        };
        callback(&mut predictor)
    }

    /// A failed metadata mark must not fail or modify inference.
    fn emit(&self, name: &str, data: Json) {
        let _ = self.runtime.emit_mark(name, Some(&data), None);
    }

    fn begin(self: Arc<Self>, request: &mut LlmRequest) -> CompletionGuard {
        let call_id = self.next_call.fetch_add(1, Ordering::Relaxed).to_string();
        let at_ms = self.now_ms();
        let session = unique_header(&request.headers, SESSION_ID).map(str::to_owned);
        let session_final = unique_header(&request.headers, SESSION_FINAL)
            .is_some_and(|value| value.eq_ignore_ascii_case("true"));
        let harness = unique_header(&request.headers, HARNESS);
        let arrival = session.as_deref().and_then(|session| {
            self.with_predictor(|predictor| {
                observe_arrival(predictor, session, &call_id, at_ms, session_final, harness)
            })
        });
        let prediction = arrival
            .as_ref()
            .and_then(|value| value.new_prediction.as_ref());
        let seconds = if self.config.shadow {
            FIXED_SECONDS.to_owned()
        } else {
            prediction.map_or_else(
                || FIXED_SECONDS.to_owned(),
                |value| (value.estimate_ms / 1000.0).to_string(),
            )
        };
        set_next_think_time(&mut request.headers, &seconds);
        self.emit("dynamo.next_think_time.prediction", json!({
            "call_id": call_id,
            "at_ms": at_ms,
            "timing_basis": "relay_execution_boundary",
            "prediction_target": "gap_after_current_response",
            "mode": self.config.predictor.mode.as_str(),
            "feature_schema": self.config.predictor.mode.learner_kind().map(|_| FEATURE_SCHEMA),
            "harness": arrival.as_ref().and_then(|value| value.harness_index)
                .and_then(|index| self.config.predictor.harnesses.get(index)),
            "prior_harness": arrival.as_ref().and_then(|value| value.prior_harness_index)
                .and_then(|index| self.config.predictor.harnesses.get(index)),
            "harness_feature": self.config.predictor.harness_feature,
            "shadow": self.config.shadow,
            "header_seconds": seconds,
            "header_source": if self.config.shadow { "fixed_shadow" }
                else if prediction.is_some() { "learned" } else { "fixed_fallback" },
            "new_prediction": prediction_json(prediction),
            "prior_prediction": prediction_json(arrival.as_ref().and_then(|value| value.prior_prediction.as_ref())),
            "prior_call_id": arrival.as_ref().and_then(|value| value.prior_request_id.as_ref()),
            "observed_gap_ms": arrival.as_ref().and_then(|value| value.observed_gap_ms),
            "error_ms": arrival.as_ref().and_then(|value| value.error_ms),
            "error_target": "prior_prediction",
            "learned": arrival.as_ref().is_some_and(|value| value.gap_observed()),
            "model_updated": arrival.as_ref().is_some_and(|value| value.model_updated()),
            "update_status": arrival.as_ref().and_then(|value| value.update_status.map(think_time::UpdateOutcome::as_str)),
            "training_target_capped": arrival.as_ref().is_some_and(|value| value.training_target_capped),
            "skip_reason": if session.is_none() { Some("missing_or_ambiguous_session") }
                else if session_final { Some("session_final") }
                else { arrival.as_ref().and_then(|value| value.skip_reason) },
        }));
        CompletionGuard {
            state: self,
            call_id,
            token: arrival.and_then(|value| value.token),
            session_final,
            finished: false,
        }
    }
}

/// A dropped or failed request censors its gap instead of inventing a label.
struct CompletionGuard {
    state: Arc<ObservationState>,
    call_id: String,
    token: Option<RequestToken>,
    session_final: bool,
    finished: bool,
}

impl CompletionGuard {
    fn complete(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        let at_ms = self.state.now_ms();
        let completion = self.token.as_ref().map(|token| {
            self.state
                .with_predictor(|predictor| predictor.on_completion(token, at_ms))
        });
        self.state.emit("dynamo.next_think_time.completion", json!({
            "call_id": self.call_id,
            "at_ms": at_ms,
            "timing_basis": "relay_execution_boundary",
            "pending_prediction": prediction_json(completion.as_ref().and_then(|value| value.pending_prediction.as_ref())),
            "session_final": self.session_final,
            "skip_reason": completion.as_ref().and_then(|value| value.skip_reason),
        }));
    }

    fn abort(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        let at_ms = self.state.now_ms();
        if let Some(token) = &self.token {
            self.state
                .with_predictor(|predictor| predictor.on_abort(token, at_ms));
        }
        self.state.emit(
            "dynamo.next_think_time.aborted",
            json!({
                "call_id": self.call_id, "at_ms": at_ms, "censored": true,
            }),
        );
    }
}

impl Drop for CompletionGuard {
    fn drop(&mut self) {
        self.abort();
    }
}

fn error_payload(value: &Json) -> bool {
    matches!(
        value.get("status").and_then(Json::as_str),
        Some("failed" | "cancelled")
    ) || value.get("error").is_some_and(|error| !error.is_null())
        || matches!(
            value.get("type").and_then(Json::as_str),
            Some("error" | "response.failed")
        )
}

type CloseFuture = Pin<Box<dyn Future<Output = nemo_relay_plugin::Result<()>> + Send>>;

/// Forward chunks immediately. Successful EOF must also close the downstream source.
struct ObservedStream {
    source: Option<LlmInputStream>,
    closing: Option<CloseFuture>,
    observation: CompletionGuard,
    terminal: bool,
}

impl Stream for ObservedStream {
    type Item = nemo_relay_plugin::Result<Json>;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if this.terminal {
                return Poll::Ready(None);
            }
            if let Some(closing) = &mut this.closing {
                let result = match closing.as_mut().poll(context) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(result) => result,
                };
                this.closing = None;
                this.terminal = true;
                return match result {
                    Ok(()) => {
                        this.observation.complete();
                        Poll::Ready(None)
                    }
                    Err(error) => {
                        this.observation.abort();
                        Poll::Ready(Some(Err(error)))
                    }
                };
            }
            let Some(source) = &mut this.source else {
                this.observation.abort();
                this.terminal = true;
                return Poll::Ready(None);
            };
            match Pin::new(source).poll_next(context) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(Ok(chunk))) => {
                    if error_payload(&chunk) {
                        this.observation.abort();
                    }
                    return Poll::Ready(Some(Ok(chunk)));
                }
                Poll::Ready(Some(Err(error))) => {
                    this.observation.abort();
                    this.source = None;
                    this.terminal = true;
                    return Poll::Ready(Some(Err(error)));
                }
                Poll::Ready(None) => {
                    if let Some(mut source) = this.source.take() {
                        this.closing = Some(Box::pin(async move { source.close().await }));
                    }
                }
            }
        }
    }
}

impl Plugin for DynamoPlugin {
    fn plugin_kind(&self) -> &str {
        "nvidia.dynamo"
    }

    fn allows_multiple_components(&self) -> bool {
        false
    }

    fn validate(&self, config: &Map<String, Json>) -> Vec<ConfigDiagnostic> {
        match parse_config(config) {
            Ok(_) => Vec::new(),
            Err(message) => vec![ConfigDiagnostic {
                level: DiagnosticLevel::Error,
                code: "dynamo.invalid_config".into(),
                component: None,
                field: None,
                message,
            }],
        }
    }

    fn register<'a>(
        &'a self,
        config: &'a Map<String, Json>,
        context: &'a mut PluginContext<'_>,
    ) -> PluginFuture<'a, ()> {
        Box::pin(async move {
            let config = parse_config(config).map_err(PluginError::InvalidConfig)?;
            if config.predictor.mode == PredictionMode::Fixed {
                context.register_llm_request_intercept(
                    "dynamo_headers",
                    0,
                    false,
                    |_, mut request, annotated| async move {
                        set_next_think_time(&mut request.headers, FIXED_SECONDS);
                        Ok(LlmRequestInterceptOutcome::new(request, annotated))
                    },
                )?;
                return Ok(());
            }
            let state = Arc::new(ObservationState::new(config, context)?);
            state.emit(
                "dynamo.next_think_time.configuration",
                json!({
                    "mode": state.config.predictor.mode.as_str(),
                    "feature_schema": FEATURE_SCHEMA,
                    "features": FEATURE_NAMES,
                    "target": if state.config.predictor.mode.learner_kind().is_some() { "log1p_seconds" } else { "milliseconds" },
                    "harnesses": state.config.predictor.harnesses,
                    "harness_feature": state.config.predictor.harness_feature,
                    "median_window": harness::MEDIAN_WINDOW,
                    "learner": state.config.predictor.learner.as_json(),
                    "update_policy": "synchronous_session_history",
                }),
            );
            let unary_state = Arc::clone(&state);
            context.register_llm_execution_intercept(
                "dynamo_next_think_time",
                0,
                move |_, mut request, _, next| {
                    let state = Arc::clone(&unary_state);
                    async move {
                        let mut observation = state.begin(&mut request);
                        match next.call(request).await {
                            Ok(response) => {
                                if error_payload(&response) {
                                    observation.abort();
                                } else {
                                    observation.complete();
                                }
                                Ok(response)
                            }
                            Err(error) => {
                                observation.abort();
                                Err(error)
                            }
                        }
                    }
                },
            )?;
            context.register_llm_stream_execution_intercept(
                "dynamo_next_think_time_stream",
                0,
                move |_, mut request, _, next| {
                    let state = Arc::clone(&state);
                    async move {
                        let observation = state.begin(&mut request);
                        let source = next.open(request).await?;
                        Ok(Box::pin(ObservedStream {
                            source: Some(source),
                            closing: None,
                            observation,
                            terminal: false,
                        }) as LlmJsonAsyncStream)
                    }
                },
            )?;
            Ok(())
        })
    }
}

nemo_relay_plugin::nemo_relay_plugin!(kind = "nvidia.dynamo", || DynamoPlugin);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaces_all_spellings_and_preserves_other_headers() {
        let mut headers = json!({
            "X-Dynamo-Next-Think-Time": "9", NEXT_THINK_TIME: "3", "x-request-id": "abc",
        });
        set_next_think_time(headers.as_object_mut().unwrap(), FIXED_SECONDS);
        assert_eq!(
            headers,
            json!({NEXT_THINK_TIME: "1", "x-request-id": "abc"})
        );
    }

    /// Responses failures can use a successful HTTP status without an error object.
    #[test]
    fn responses_terminal_status_classifies_failure_without_rejecting_token_limits() {
        for status in ["failed", "cancelled"] {
            assert!(error_payload(&json!({
                "id": "resp-failed", "object": "response", "status": status,
                "error": null, "output": [],
            })));
        }
        assert!(!error_payload(&json!({
            "id": "resp-incomplete", "object": "response", "status": "incomplete",
            "error": null, "output": [],
            "incomplete_details": {"reason": "max_output_tokens"},
        })));
    }

    #[test]
    fn fixed_is_default_and_learned_modes_default_to_shadow() {
        assert_eq!(
            parse_config(&Map::new()).unwrap().predictor.mode,
            PredictionMode::Fixed
        );
        let config = parse_config(json!({"mode": "ewma"}).as_object().unwrap()).unwrap();
        assert!(config.shadow);
        assert_eq!(config.predictor.mode, PredictionMode::Ewma);
    }

    #[test]
    fn rejects_invalid_or_unknown_settings() {
        for value in [
            json!({"mode":"other"}),
            json!({"shadow":1}),
            json!({"alpha":0}),
            json!({"min_samples":0}),
            json!({"unexpected":true}),
            json!({"harness_feature":true}),
            json!({"harness_feature":"true"}),
        ] {
            assert!(parse_config(value.as_object().unwrap()).is_err());
        }
    }

    /// Synchronous prediction uses no plugin-owned training runtime.
    #[test]
    fn synchronous_modes_need_no_background_runtime() {
        for mode in PredictionMode::ALL {
            let values = json!({"mode":mode.as_str()});
            assert!(
                DynamoPlugin
                    .executor_config_for_component(values.as_object().unwrap())
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn all_modes_accept_valid_shared_learner_settings() {
        for mode in PredictionMode::ALL {
            let value = json!({"mode":mode.as_str(), "learner":{
                "optimizer":"sgd", "learning_rate":0.02,
            }});
            let config = parse_config(value.as_object().unwrap()).unwrap();
            assert_eq!(config.predictor.mode, mode);
            assert_eq!(config.predictor.learner.learning_rate, 0.02);
        }
        assert!(parse_config(json!({"learner":[]}).as_object().unwrap()).is_err());
        assert!(parse_config(json!({"learner":{"unknown":1}}).as_object().unwrap()).is_err());
    }

    #[test]
    fn session_identity_requires_one_unambiguous_text_header() {
        for headers in [
            json!({}),
            json!({SESSION_ID:""}),
            json!({SESSION_ID:"  "}),
            json!({SESSION_ID:7}),
            json!({SESSION_ID:"a", "X-Dynamo-Session-ID":"b"}),
        ] {
            assert!(unique_header(headers.as_object().unwrap(), SESSION_ID).is_none());
        }
        let headers = json!({"X-Dynamo-Session-ID":"one"});
        assert_eq!(
            unique_header(headers.as_object().unwrap(), SESSION_ID),
            Some("one")
        );
    }

    #[test]
    fn final_arrival_censors_prior_gap_and_has_no_late_completion_token() {
        let mut predictor = ThinkTimePredictor::new(PredictorConfig::default()).unwrap();
        let first = observe_arrival(&mut predictor, "session", "first", 0, false, None).unwrap();
        predictor.on_completion(first.token.as_ref().unwrap(), 10);
        assert!(observe_arrival(&mut predictor, "session", "final", 20, true, None).is_none());
        let next = observe_arrival(&mut predictor, "session", "new", 30, false, None).unwrap();
        assert!(next.observed_gap_ms.is_none());
        assert!(!next.gap_observed());
    }

    #[test]
    fn configured_harness_header_maps_only_known_unambiguous_labels() {
        let value = json!({"mode":"harness_median", "harnesses":["codex", "mini-swe"]});
        let config = parse_config(value.as_object().unwrap()).unwrap();
        let mut predictor = ThinkTimePredictor::new(config.predictor).unwrap();
        for (index, headers, expected) in [
            (0, json!({"X-Nemo-Relay-Harness":"codex"}), Some(0)),
            (
                1,
                json!({HARNESS:"codex", "X-Nemo-Relay-Harness":"mini-swe"}),
                None,
            ),
            (2, json!({HARNESS:7}), None),
            (3, json!({HARNESS:"unknown"}), None),
            (4, json!({}), None),
        ] {
            let arrival = observe_arrival(
                &mut predictor,
                &index.to_string(),
                "a",
                0,
                false,
                unique_header(headers.as_object().unwrap(), HARNESS),
            )
            .unwrap();
            assert_eq!(arrival.harness_index, expected);
        }
    }
}
