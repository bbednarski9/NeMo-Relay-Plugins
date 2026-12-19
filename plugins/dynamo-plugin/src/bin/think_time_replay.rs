// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Replay recorded request times without reading prompts or using future gap labels.

#[path = "../harness.rs"]
#[allow(
    dead_code,
    reason = "Replay shares the live harness vocabulary validation."
)]
mod harness;
// The native plugin is cdylib-only, so the CLI reuses its private source modules.
#[path = "../predictor.rs"]
#[allow(
    dead_code,
    reason = "The shared core also exposes lifecycle metadata for the live plugin."
)]
mod predictor;
#[path = "../think_time/mod.rs"]
#[allow(
    dead_code,
    reason = "The shared model module also exposes diagnostics used by the live plugin."
)]
mod think_time;

use predictor::{
    ArrivalSnapshot, PredictionMode, PredictorConfig, RequestToken, ThinkTimePredictor,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use think_time::{FEATURE_NAMES, FEATURE_SCHEMA, LearnerConfig};

const USAGE: &str = "think_time_replay --input TRACE.json --output SUMMARY.json [--alpha 0.2] [--min-samples 3] [--learner-config CONFIG.json] [--harnesses codex,mini-swe] [--harness-feature true|false] [--score-sessions SESSIONS.json]";

struct Arguments {
    input: PathBuf,
    output: PathBuf,
    alpha: f64,
    min_samples: u64,
    learner_config: Option<PathBuf>,
    harnesses: Vec<String>,
    harness_feature: bool,
    score_sessions: Option<PathBuf>,
}

struct Request {
    session: String,
    id: String,
    arrival_ms: u64,
    completion_ms: u64,
    failed: bool,
    harness: Option<String>,
}

#[derive(Default)]
struct ReplayOptions {
    harnesses: Vec<String>,
    harness_feature: bool,
    score_sessions: Option<HashSet<String>>,
}

impl ReplayOptions {
    fn scores(&self, session: &str) -> bool {
        self.score_sessions
            .as_ref()
            .is_none_or(|sessions| sessions.contains(session))
    }
}

#[derive(Default)]
struct Metrics {
    count: u64,
    absolute_error_sum: f64,
    signed_error_sum: f64,
    positive_gap_count: u64,
    within_half: u64,
    over: u64,
    under: u64,
}

impl Metrics {
    fn record(&mut self, error_ms: f64, actual_ms: u64) {
        self.count += 1;
        self.absolute_error_sum += error_ms.abs();
        self.signed_error_sum += error_ms;
        if actual_ms > 0 {
            self.positive_gap_count += 1;
            self.within_half += u64::from(error_ms.abs() <= actual_ms as f64 * 0.5);
        }
        self.over += u64::from(error_ms > 0.0);
        self.under += u64::from(error_ms < 0.0);
    }

    fn summary(&self) -> Value {
        json!({
            "count": self.count,
            "mae_ms": ratio(self.absolute_error_sum, self.count),
            "mean_signed_error_ms": ratio(self.signed_error_sum, self.count),
            "positive_gaps_for_relative_error": self.positive_gap_count,
            "within_50_percent_count": self.within_half,
            "within_50_percent_fraction": ratio(self.within_half as f64, self.positive_gap_count),
            "overprediction_count": self.over,
            "underprediction_count": self.under,
            "exact_count": self.count - self.over - self.under,
        })
    }
}

/// Match each core observation to the evaluator's independently established request pair.
#[derive(Default)]
struct CoreCoverage {
    observed_gaps: u64,
    missing_evaluation_pairs: u64,
}

impl CoreCoverage {
    fn record(&mut self, snapshot: &ArrivalSnapshot, expected: Option<(&str, u64)>) {
        self.observed_gaps += u64::from(snapshot.gap_observed());
        if let Some((request, gap_ms)) = expected {
            let matches = snapshot.prior_request_id.as_deref() == Some(request)
                && snapshot.observed_gap_ms == Some(gap_ms);
            self.missing_evaluation_pairs += u64::from(!matches);
        }
    }
}

fn ratio(numerator: f64, denominator: u64) -> Option<f64> {
    (denominator > 0).then(|| numerator / denominator as f64)
}

fn arguments() -> Result<Option<Arguments>, String> {
    let mut args = env::args().skip(1);
    let (mut input, mut output, mut learner_config) = (None, None, None);
    let (mut alpha, mut min_samples) = (0.2, 3);
    let (mut harnesses, mut harness_feature, mut score_sessions) = (Vec::new(), false, None);
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            println!("{USAGE}");
            return Ok(None);
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--input" => input = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--learner-config" => learner_config = Some(PathBuf::from(value)),
            "--harnesses" => harnesses = value.split(',').map(str::to_owned).collect(),
            "--harness-feature" => {
                harness_feature = value
                    .parse::<bool>()
                    .map_err(|_| "--harness-feature must be true or false")?;
            }
            "--score-sessions" => score_sessions = Some(PathBuf::from(value)),
            "--alpha" => alpha = value.parse().map_err(|_| "invalid --alpha")?,
            "--min-samples" => {
                min_samples = value.parse().map_err(|_| "invalid --min-samples")?;
            }
            _ => return Err(format!("unknown argument: {flag}")),
        }
    }
    let input = input.ok_or("--input is required")?;
    let output = output.ok_or("--output is required")?;
    Ok(Some(Arguments {
        input,
        output,
        alpha,
        min_samples,
        learner_config,
        harnesses,
        harness_feature,
        score_sessions,
    }))
}

fn text(row: &Value, field: &str) -> Result<String, String> {
    row.get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(str::to_owned)
        .ok_or_else(|| format!("missing or empty {field}"))
}

fn milliseconds(row: &Value, field: &str) -> Result<u64, String> {
    let value = row
        .get(field)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("missing or nonnumeric {field}"))?;
    if !value.is_finite() || value < 0.0 || value.round() >= u64::MAX as f64 {
        return Err(format!("invalid {field}"));
    }
    Ok(value.round() as u64)
}

fn request(row: &Value) -> Result<Request, String> {
    let arrival_ms = milliseconds(row, "request_received_ms")?;
    let completion_ms = arrival_ms
        .checked_add(milliseconds(row, "total_time_ms")?)
        .ok_or("completion timestamp overflow")?;
    let status = row.get("status").and_then(Value::as_str).unwrap_or("");
    let finish = row
        .pointer("/finish_reason_metadata/finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("");
    let failed = row.get("error").is_some_and(|error| !error.is_null())
        || row
            .get("http_status")
            .and_then(Value::as_u64)
            .is_some_and(|status| status >= 400)
        || matches!(
            status,
            "error" | "failed" | "cancelled" | "canceled" | "aborted"
        )
        || matches!(finish, "error" | "cancelled" | "canceled" | "abort");
    Ok(Request {
        session: text(row, "session_id")?,
        id: text(row, "request_id")?,
        arrival_ms,
        completion_ms,
        failed,
        harness: match row.get("harness") {
            None | Some(Value::Null) => None,
            Some(Value::String(label)) if !label.trim().is_empty() => Some(label.clone()),
            _ => return Err("harness must be a nonempty string or null when supplied".into()),
        },
    })
}

/// Evaluator state has no model TTL: session expiry must not hide a forecast's error.
#[derive(Default)]
struct PairingState {
    active: HashSet<usize>,
    overlapping: bool,
    pending: Option<usize>,
}

struct EvaluationPairs {
    prior: Vec<Option<usize>>,
    censored: Vec<usize>,
}

/// Find clean serial pairs independently of learner warmup, capacity, expiry or predictions.
fn evaluation_pairs(requests: &[Request], events: &[(u64, u8, usize)]) -> EvaluationPairs {
    let mut states = HashMap::<&str, PairingState>::new();
    let mut prior = vec![None; requests.len()];
    for &(_, order, index) in events {
        let request = &requests[index];
        let state = states.entry(&request.session).or_default();
        if order == 1 {
            if state.active.is_empty() && !state.overlapping {
                prior[index] = state.pending.take();
            } else {
                state.pending = None;
                state.overlapping = true;
            }
            state.active.insert(index);
        } else {
            state.active.remove(&index);
            if request.failed || state.overlapping {
                state.pending = None;
                if state.active.is_empty() {
                    state.overlapping = false;
                }
            } else {
                state.pending = Some(index);
            }
        }
    }
    EvaluationPairs {
        prior,
        censored: states.values().filter_map(|state| state.pending).collect(),
    }
}

#[cfg(test)]
fn replay(rows: &[Value], alpha: f64, min_samples: u64) -> Result<Value, String> {
    replay_config(rows, alpha, min_samples, LearnerConfig::default())
}

#[cfg(test)]
fn replay_config(
    rows: &[Value],
    alpha: f64,
    min_samples: u64,
    learner: LearnerConfig,
) -> Result<Value, String> {
    replay_options(rows, alpha, min_samples, learner, &ReplayOptions::default())
}

fn replay_options(
    rows: &[Value],
    alpha: f64,
    min_samples: u64,
    learner: LearnerConfig,
    options: &ReplayOptions,
) -> Result<Value, String> {
    let modes = PredictionMode::ALL;
    let ewma_index = modes
        .iter()
        .position(|mode| *mode == PredictionMode::Ewma)
        .ok_or("EWMA reference is missing")?;
    let mut predictors = modes
        .map(|mode| {
            ThinkTimePredictor::new(PredictorConfig {
                mode,
                alpha,
                min_samples,
                learner,
                harnesses: options.harnesses.clone(),
                harness_feature: options.harness_feature,
                ..PredictorConfig::default()
            })
        })
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let mut requests = Vec::new();
    let mut identities = HashSet::new();
    let mut sessions = HashSet::new();
    let mut session_harnesses = HashMap::new();
    for (index, row) in rows.iter().enumerate() {
        // Dropping a malformed middle request could join gaps that were never adjacent.
        let request = request(row).map_err(|reason| format!("trace row {index}: {reason}"))?;
        if !identities.insert((request.session.clone(), request.id.clone())) {
            return Err(format!("trace row {index}: duplicate session/request ID"));
        }
        sessions.insert(request.session.clone());
        if let Some(label) = &request.harness
            && options.harnesses.contains(label)
            && let Some(previous) = session_harnesses.insert(request.session.clone(), label.clone())
            && previous != *label
        {
            return Err(format!(
                "trace row {index}: session ID has inconsistent harness labels"
            ));
        }
        requests.push(request);
    }
    if let Some(scored) = &options.score_sessions {
        if scored.is_empty() {
            return Err("score-sessions must contain at least one session ID".into());
        }
        let mut missing = scored.difference(&sessions).cloned().collect::<Vec<_>>();
        missing.sort();
        if !missing.is_empty() {
            return Err(format!(
                "score-sessions contains unknown session IDs: {}",
                missing.join(", ")
            ));
        }
    }
    let common_modes = (0..modes.len()).collect::<Vec<_>>();

    // Finish earlier requests before same-time arrivals. Zero-duration requests must arrive first.
    let mut events = Vec::with_capacity(requests.len() * 2);
    for (index, request) in requests.iter().enumerate() {
        events.push((request.arrival_ms, 1_u8, index));
        let order = if request.arrival_ms == request.completion_ms {
            2
        } else {
            0
        };
        events.push((request.completion_ms, order, index));
    }
    events.sort_unstable();
    let pairs = evaluation_pairs(&requests, &events);
    let mut tokens: Vec<Vec<Option<RequestToken>>> = (0..requests.len())
        .map(|_| (0..modes.len()).map(|_| None).collect())
        .collect();
    let mut forecasts = vec![vec![None; modes.len()]; requests.len()];
    let mut forecast_reasons = vec![vec![None; modes.len()]; requests.len()];
    let mut available_metrics: Vec<Metrics> = modes.iter().map(|_| Metrics::default()).collect();
    let mut delivered_metrics: Vec<Metrics> = modes.iter().map(|_| Metrics::default()).collect();
    let mut common_metrics: Vec<Metrics> = modes.iter().map(|_| Metrics::default()).collect();
    let mut model_updates = vec![0_u64; modes.len()];
    let mut core_coverage: Vec<CoreCoverage> =
        modes.iter().map(|_| CoreCoverage::default()).collect();
    let mut capped_targets = vec![0_u64; modes.len()];
    let mut fallback_reasons = vec![BTreeMap::<String, u64>::new(); modes.len()];
    let mut observed_gaps = 0_u64;
    let mut all_observed_gaps = 0_u64;
    let mut common_cohort_request_indices = Vec::new();
    let mut over_target_cap = 0_u64;
    let mut skips = BTreeMap::<String, u64>::new();

    for (at_ms, order, index) in events {
        let request = &requests[index];
        if order == 1 {
            // Score forecasts frozen on the preceding dispatch before revealing the label to models.
            if pairs.prior[index].is_some() {
                all_observed_gaps += 1;
            }
            if let Some(prior) = pairs.prior[index]
                && options.scores(&request.session)
            {
                let actual_ms = at_ms - requests[prior].completion_ms;
                observed_gaps += 1;
                over_target_cap +=
                    u64::from(actual_ms as f64 / 1000.0 > learner.max_target_seconds);
                let common = common_modes
                    .iter()
                    .all(|mode| forecasts[prior][*mode].is_some());
                if common {
                    common_cohort_request_indices.push(prior);
                }
                for mode in 0..modes.len() {
                    let forecast: Option<f64> = forecasts[prior][mode];
                    if let Some(estimate_ms) = forecast {
                        let error_ms = estimate_ms - actual_ms as f64;
                        available_metrics[mode].record(error_ms, actual_ms);
                        if common {
                            common_metrics[mode].record(error_ms, actual_ms);
                        }
                    } else {
                        let reason = forecast_reasons[prior][mode].unwrap_or("warmup");
                        *fallback_reasons[mode].entry(reason.to_owned()).or_default() += 1;
                    }
                    delivered_metrics[mode]
                        .record(forecast.unwrap_or(1000.0) - actual_ms as f64, actual_ms);
                }
            }
            for (mode, predictor) in predictors.iter_mut().enumerate() {
                let snapshot = predictor.on_arrival_with_harness(
                    &request.session,
                    &request.id,
                    at_ms,
                    request.harness.as_deref(),
                );
                if options.scores(&request.session) {
                    let expected = pairs.prior[index].map(|prior| {
                        (
                            requests[prior].id.as_str(),
                            at_ms - requests[prior].completion_ms,
                        )
                    });
                    core_coverage[mode].record(&snapshot, expected);
                }
                model_updates[mode] += u64::from(snapshot.model_updated());
                tokens[index][mode] = snapshot.token;
                forecasts[index][mode] = snapshot
                    .new_prediction
                    .map(|prediction| prediction.estimate_ms);
                forecast_reasons[index][mode] = snapshot.skip_reason;
                capped_targets[mode] += u64::from(snapshot.training_target_capped);
                if options.scores(&request.session)
                    && mode == ewma_index
                    && let Some(reason) = snapshot.skip_reason
                {
                    *skips.entry(reason.to_owned()).or_default() += 1;
                }
            }
        } else {
            for (mode, predictor) in predictors.iter_mut().enumerate() {
                if let Some(token) = &tokens[index][mode] {
                    if request.failed {
                        predictor.on_abort(token, at_ms);
                    } else {
                        predictor.on_completion(token, at_ms);
                    }
                }
            }
        }
    }

    // End-of-file discards outstanding forecasts; it never supplies a zero-gap label.
    for predictor in &mut predictors {
        for session in &sessions {
            predictor.close_session(session);
        }
    }
    let comparisons = modes.iter().enumerate().map(|(index, mode)| {
        let available = available_metrics[index].count;
        let censored = pairs.censored.iter().filter(|prior| options.scores(&requests[**prior].session) && forecasts[**prior][index].is_some()).count();
        (mode.as_str().to_string(), json!({
            "available_predictions_on_observed_gaps": available,
            "coverage": ratio(available as f64, observed_gaps),
            "fallback_predictions_on_observed_gaps": observed_gaps - available,
            "fallback_reasons": fallback_reasons[index],
            "available_only": available_metrics[index].summary(),
            "delivered_hint_all_valid_gaps": delivered_metrics[index].summary(),
            "same_eligible_cohort": common_metrics[index].summary(),
            "core_observed_gaps": core_coverage[index].observed_gaps,
            "evaluated_gaps_missing_from_core_state": core_coverage[index].missing_evaluation_pairs,
            "model_updates": model_updates[index],
            "training_targets_capped": capped_targets[index],
            "right_censored_forecasts": censored,
        }))
    }).collect::<serde_json::Map<_, _>>();
    let ewma_censored = pairs
        .censored
        .iter()
        .filter(|prior| {
            options.scores(&requests[**prior].session) && forecasts[**prior][ewma_index].is_some()
        })
        .count();
    Ok(json!({
        "schema_version": 3,
        "timing": "arrival=request_received_ms; completion=arrival+total_time_ms; rounded to milliseconds",
        "prediction_target": "gap from this request's completion to this session's next arrival",
        "configuration": {
            "alpha": alpha, "min_samples": min_samples, "fixed_ms": 1000,
            "learner": learner.as_json(),
            "harnesses": options.harnesses,
            "harness_feature": options.harness_feature,
        },
        "evaluation": {
            "score_sessions": options.score_sessions.as_ref().map(|sessions| {
                let mut ids = sessions.iter().cloned().collect::<Vec<_>>(); ids.sort(); ids
            }),
            "scoring": "only selected session IDs; all past clean labels still update predictors",
            "holdout_kind": if options.score_sessions.is_some() { "session_disjoint_prequential" } else { "none" },
        },
        "feature_schema": FEATURE_SCHEMA,
        "feature_names": FEATURE_NAMES,
        "delivery_policy": "active_forecast_when_available_else_one_second",
        "delivery_evaluation": {"shadow": false, "hypothetical": true},
        "input_requests": rows.len(),
        "replayed_requests": requests.len(),
        "session_count": sessions.len(),
        "scored_session_count": sessions.iter().filter(|session| options.scores(session)).count(),
        "failed_requests": requests.iter().filter(|request| request.failed).count(),
        "observed_gaps": observed_gaps,
        "all_observed_gaps": all_observed_gaps,
        "observed_gaps_above_training_target_cap": over_target_cap,
        "ewma_cold_start_gaps": fallback_reasons[ewma_index].get("warmup").copied().unwrap_or(0),
        "same_eligible_cohort_count": common_metrics[ewma_index].count,
        "common_cohort_request_indices": common_cohort_request_indices,
        "common_cohort_index_basis": "zero-based source request index in the input JSON array; forecast issued before its following gap",
        "common_cohort_modes": common_modes.iter().map(|index| modes[*index].as_str()).collect::<Vec<_>>(),
        "completed_sessions_without_following_arrival": pairs.censored.iter().filter(|prior| options.scores(&requests[**prior].session)).count(),
        "right_censored_ewma_forecasts": ewma_censored,
        "arrival_skip_reasons": skips,
        "comparisons": comparisons,
        "limitations": [
            "Chronological replay of observed timing; scoring may select session-disjoint roots, with no policy intervention.",
            "All past clean labels update predictors, including earlier labels from scored sessions; this is prequential evaluation, not a frozen-model holdout.",
            "Model-update and capped-training-target counts include all sessions; error metrics and core-observation counts use scored sessions.",
            "Updates are synchronous; live training queue delay, saturation and dropped labels are not simulated.",
            "Evaluation forecasts survive model expiry/eviction; all clean serial gaps remain in the denominator.",
            "Final requests are right-censored; no next-gap label is invented.",
            "A cancelled or truncated trace can omit later arrivals and failures.",
            "A single session has correlated turns and cannot establish generalization.",
            "Within-50-percent is an error tolerance on positive gaps, not classification accuracy.",
            "Delivered-hint metrics include the fixed one-second fallback when a forecast was unavailable.",
            "Delivery evaluation assumes shadow=false; the plugin defaults to shadow=true. These are hypothetical active hints, not measured live header changes.",
            "Training targets may be capped; scoring always uses the uncapped observed gap.",
            "These numbers do not measure task quality, cache savings or serving latency improvements."
        ]
    }))
}

/// Protect the source files before truncating the already-open summary destination.
fn write_summary(arguments: &Arguments, bytes: &[u8]) -> Result<(), String> {
    let sources = std::iter::once(&arguments.input)
        .chain(arguments.learner_config.iter())
        .chain(arguments.score_sessions.iter())
        .map(|path| {
            let mut options = fs::OpenOptions::new();
            options.read(true);
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                // Deny write access through every alias while the source handle is open.
                options.share_mode(1); // FILE_SHARE_READ
            }
            options.open(path).map_err(|error| error.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&arguments.output)
        .map_err(|error| error.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let destination = output.metadata().map_err(|error| error.to_string())?;
        for source in &sources {
            let source = source.metadata().map_err(|error| error.to_string())?;
            if source.dev() == destination.dev() && source.ino() == destination.ino() {
                return Err("input/configuration and output must be different files".into());
            }
        }
    }
    output.set_len(0).map_err(|error| error.to_string())?;
    output.write_all(bytes).map_err(|error| error.to_string())?;
    drop(sources);
    Ok(())
}

fn run() -> Result<(), String> {
    let Some(mut arguments) = arguments()? else {
        return Ok(());
    };
    let contents = fs::read(&arguments.input).map_err(|error| error.to_string())?;
    let rows: Value = serde_json::from_slice(&contents).map_err(|error| error.to_string())?;
    let rows = rows
        .as_array()
        .ok_or("input must be a JSON array of request traces")?;
    let learner = if let Some(path) = &arguments.learner_config {
        let bytes = fs::read(path).map_err(|error| error.to_string())?;
        let value: Value = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
        LearnerConfig::parse(
            value
                .as_object()
                .ok_or("learner configuration must be a JSON object")?,
        )?
    } else {
        LearnerConfig::default()
    };
    let score_sessions = if let Some(path) = &arguments.score_sessions {
        let bytes = fs::read(path).map_err(|error| error.to_string())?;
        let value: Value = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
        let ids = value
            .as_array()
            .ok_or("score-sessions must be a JSON array of session IDs")?;
        let mut selected = HashSet::new();
        for id in ids {
            let id = id
                .as_str()
                .filter(|id| !id.trim().is_empty())
                .ok_or("score-sessions must contain nonempty string session IDs")?;
            if !selected.insert(id.to_owned()) {
                return Err("score-sessions must not repeat a session ID".into());
            }
        }
        Some(selected)
    } else {
        None
    };
    let options = ReplayOptions {
        harnesses: std::mem::take(&mut arguments.harnesses),
        harness_feature: arguments.harness_feature,
        score_sessions,
    };
    let summary = replay_options(
        rows,
        arguments.alpha,
        arguments.min_samples,
        learner,
        &options,
    )?;
    let mut bytes = serde_json::to_vec_pretty(&summary).map_err(|error| error.to_string())?;
    bytes.push(b'\n');
    write_summary(&arguments, &bytes)?;
    println!("{}", summary);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary_arguments() -> (PathBuf, Arguments) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);
        let relative = PathBuf::from(format!(
            ".think-time-replay-output-{}-{}",
            std::process::id(),
            NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed)
        ));
        let directory = env::current_dir().unwrap().join(&relative);
        fs::create_dir(&directory).unwrap();
        let arguments = Arguments {
            input: directory.join("trace.json"),
            output: directory.join("summary.json"),
            alpha: 0.2,
            min_samples: 3,
            learner_config: Some(directory.join("settings.json")),
            harnesses: Vec::new(),
            harness_feature: false,
            score_sessions: None,
        };
        fs::write(&arguments.input, b"trace").unwrap();
        fs::write(arguments.learner_config.as_ref().unwrap(), b"learner").unwrap();
        (relative, arguments)
    }

    #[test]
    fn output_aliases_preserve_the_input_and_learner_configuration() {
        let (directory, mut arguments) = summary_arguments();
        let assert_preserved = |arguments: &Arguments| {
            assert!(write_summary(arguments, b"summary").is_err());
            assert_eq!(fs::read(&arguments.input).unwrap(), b"trace");
            assert_eq!(
                fs::read(arguments.learner_config.as_ref().unwrap()).unwrap(),
                b"learner"
            );
        };
        for source in [
            arguments.input.clone(),
            arguments.learner_config.clone().unwrap(),
        ] {
            // The absolute source and relative destination identify the same file.
            arguments.output = directory.join(source.file_name().unwrap());
            assert_preserved(&arguments);

            arguments.output = directory.join("hard-link.json");
            fs::hard_link(&source, &arguments.output).unwrap();
            assert_preserved(&arguments);
            fs::remove_file(&arguments.output).unwrap();

            #[cfg(unix)]
            {
                arguments.output = directory.join("symlink.json");
                std::os::unix::fs::symlink(&source, &arguments.output).unwrap();
                assert_preserved(&arguments);
                fs::remove_file(&arguments.output).unwrap();
            }
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn summary_output_can_be_created_and_replaced() {
        let (directory, mut arguments) = summary_arguments();
        arguments.learner_config = None;
        write_summary(&arguments, b"first summary").unwrap();
        assert_eq!(fs::read(&arguments.output).unwrap(), b"first summary");
        write_summary(&arguments, b"next").unwrap();
        assert_eq!(fs::read(&arguments.output).unwrap(), b"next");
        assert_eq!(fs::read(&arguments.input).unwrap(), b"trace");
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn forecasts_are_scored_only_when_the_next_arrival_reveals_the_gap() {
        let rows = (0..5)
            .map(|index| {
                json!({
                    "session_id": "example", "request_id": format!("r{index}"),
                    "request_received_ms": index * 2000, "total_time_ms": 1000,
                })
            })
            .collect::<Vec<_>>();
        let summary = replay(&rows, 0.2, 3).expect("valid replay");
        assert_eq!(summary["observed_gaps"], 4);
        assert_eq!(summary["same_eligible_cohort_count"], 1);
        assert_eq!(summary["completed_sessions_without_following_arrival"], 1);
        for mode in ["fixed", "last_gap", "ewma"] {
            assert_eq!(
                summary["comparisons"][mode]["same_eligible_cohort"]["mae_ms"],
                0.0
            );
        }
    }

    #[test]
    fn malformed_timing_does_not_enter_the_learner() {
        let rows = vec![json!({
            "session_id": "example", "request_id": "bad",
            "request_received_ms": 10, "total_time_ms": -1,
        })];
        assert!(replay(&rows, 0.2, 3).is_err());
    }

    #[test]
    fn an_unseen_gap_does_not_improve_its_own_forecast() {
        let rows = [0, 2000, 5000, 9000, 14000]
            .into_iter()
            .enumerate()
            .map(|(index, arrival)| {
                json!({
                    "session_id": "example", "request_id": format!("r{index}"),
                    "request_received_ms": arrival, "total_time_ms": 1000,
                })
            })
            .collect::<Vec<_>>();
        let summary = replay(&rows, 0.2, 3).expect("valid replay");
        // Three completed labels give 1560 ms; the fourth unseen gap is 4000 ms.
        let mae = summary["comparisons"]["ewma"]["same_eligible_cohort"]["mae_ms"]
            .as_f64()
            .expect("one eligible prediction");
        assert!((mae - 2440.0).abs() < 0.0001);
    }

    #[test]
    fn zero_duration_requests_arrive_before_their_own_completion() {
        let rows = (0..3)
            .map(|index| {
                json!({
                    "session_id": "example", "request_id": format!("r{index}"),
                    "request_received_ms": index * 1000, "total_time_ms": 0,
                })
            })
            .collect::<Vec<_>>();
        let summary = replay(&rows, 0.2, 1).expect("valid replay");
        assert_eq!(summary["observed_gaps"], 2);
        assert_eq!(summary["same_eligible_cohort_count"], 1);
        assert_eq!(
            summary["comparisons"]["ewma"]["same_eligible_cohort"]["mae_ms"],
            0.0
        );
    }

    #[test]
    fn zero_gap_labels_are_excluded_from_relative_error_denominator() {
        let mut metrics = Metrics::default();
        metrics.record(0.0, 0);
        let summary = metrics.summary();
        assert_eq!(summary["count"], 1);
        assert_eq!(summary["positive_gaps_for_relative_error"], 0);
        assert_eq!(summary["within_50_percent_fraction"], Value::Null);
    }

    #[test]
    fn duplicate_requests_are_rejected_before_learning() {
        let row = json!({
            "session_id": "example", "request_id": "same",
            "request_received_ms": 0, "total_time_ms": 100,
        });
        let error = replay(&[row.clone(), row], 0.2, 1).expect_err("duplicate request");
        assert!(error.contains("duplicate session/request ID"));
    }

    #[test]
    fn overlaps_and_aborted_rows_do_not_supply_completion_labels() {
        let mut rows = [0, 500, 2000, 4000, 6000, 8000]
            .into_iter()
            .enumerate()
            .map(|(index, arrival)| {
                json!({
                    "session_id": "example", "request_id": format!("r{index}"),
                    "request_received_ms": arrival, "total_time_ms": 1000,
                })
            })
            .collect::<Vec<_>>();
        rows[2]["status"] = json!("aborted");
        let summary = replay(&rows, 0.2, 1).expect("valid replay");
        assert_eq!(summary["failed_requests"], 1);
        assert_eq!(summary["arrival_skip_reasons"]["overlap"], 1);
        assert_eq!(summary["observed_gaps"], 2);
        assert_eq!(summary["same_eligible_cohort_count"], 1);
    }

    #[test]
    fn interleaved_sessions_have_independent_warmup_and_estimates() {
        let mut rows = (0..5)
            .map(|index| {
                json!({
                    "session_id": "a", "request_id": format!("a{index}"),
                    "request_received_ms": index * 2000, "total_time_ms": 1000,
                })
            })
            .collect::<Vec<_>>();
        rows.extend(
            [500, 8500, 10000]
                .into_iter()
                .enumerate()
                .map(|(index, arrival)| {
                    json!({
                        "session_id": "b", "request_id": format!("b{index}"),
                        "request_received_ms": arrival, "total_time_ms": 1000,
                    })
                }),
        );
        let summary = replay(&rows, 0.2, 3).expect("valid replay");
        assert_eq!(summary["session_count"], 2);
        assert_eq!(summary["observed_gaps"], 6);
        assert_eq!(summary["ewma_cold_start_gaps"], 5);
        assert_eq!(summary["same_eligible_cohort_count"], 1);
        assert_eq!(
            summary["comparisons"]["ewma"]["same_eligible_cohort"]["mae_ms"],
            0.0
        );
    }

    #[test]
    fn all_modes_report_the_same_delivery_denominator() {
        let rows = (0..5)
            .map(|index| {
                json!({
                    "session_id": "example", "request_id": format!("r{index}"),
                    "request_received_ms": index * 2000, "total_time_ms": 1000,
                })
            })
            .collect::<Vec<_>>();
        let summary = replay(&rows, 0.2, 3).expect("valid replay");
        assert_eq!(
            summary["comparisons"]
                .as_object()
                .expect("comparisons")
                .len(),
            PredictionMode::ALL.len()
        );
        for mode in PredictionMode::ALL {
            let result = &summary["comparisons"][mode.as_str()];
            assert_eq!(result["delivered_hint_all_valid_gaps"]["count"], 4);
            assert_eq!(result["same_eligible_cohort"]["count"], 1);
            assert_eq!(
                result["available_only"]["count"],
                result["available_predictions_on_observed_gaps"]
            );
            if mode.learner_kind().is_some() {
                assert_eq!(result["model_updates"], 4);
            }
        }
    }

    #[test]
    fn evaluator_retains_a_frozen_forecast_after_the_core_idle_timeout() {
        let rows = [0, 2000, 4000, 6000, 86_407_001_u64]
            .into_iter()
            .enumerate()
            .map(|(index, arrival)| {
                json!({
                    "session_id": "example", "request_id": format!("r{index}"),
                    "request_received_ms": arrival, "total_time_ms": 1000,
                })
            })
            .collect::<Vec<_>>();
        let summary = replay(&rows, 0.2, 3).expect("valid replay");
        assert_eq!(summary["observed_gaps"], 4);
        assert_eq!(summary["same_eligible_cohort_count"], 1);
        assert_eq!(summary["observed_gaps_above_training_target_cap"], 1);
        let ewma = &summary["comparisons"]["ewma"];
        assert_eq!(ewma["core_observed_gaps"], 3);
        assert_eq!(ewma["evaluated_gaps_missing_from_core_state"], 1);
        assert!(
            ewma["available_only"]["mae_ms"]
                .as_f64()
                .expect("scored gap")
                > 86_000_000.0
        );
        assert_eq!(ewma["delivered_hint_all_valid_gaps"]["count"], 4);
    }

    #[test]
    fn evaluator_retains_forecasts_when_other_sessions_evict_the_core_state() {
        let mut rows = vec![
            json!({"session_id":"a","request_id":"a1","request_received_ms":0,"total_time_ms":1000}),
            json!({"session_id":"a","request_id":"a2","request_received_ms":2000,"total_time_ms":1000}),
        ];
        rows.extend((0..4096).map(|index| {
            json!({
                "session_id": format!("other{index}"), "request_id": "only",
                "request_received_ms": 4000 + index * 2, "total_time_ms": 1,
            })
        }));
        rows.push(json!({"session_id":"a","request_id":"a3","request_received_ms":14000,"total_time_ms":1000}));
        let summary = replay(&rows, 0.2, 1).expect("valid replay");
        assert_eq!(summary["observed_gaps"], 2);
        assert_eq!(summary["same_eligible_cohort_count"], 1);
        let ewma = &summary["comparisons"]["ewma"];
        assert_eq!(ewma["core_observed_gaps"], 1);
        assert_eq!(ewma["available_only"]["mae_ms"], 10000.0);
    }

    /// An unrelated core label must not cancel a missing evaluator-approved pair.
    #[test]
    fn missing_pairs_are_counted_per_arrival_after_eviction() {
        let mut rows = vec![
            json!({"session_id":"a","request_id":"a1","request_received_ms":0,"total_time_ms":1}),
            json!({"session_id":"a","request_id":"a2","request_received_ms":2,"total_time_ms":1}),
            json!({"session_id":"b","request_id":"b1","request_received_ms":10,"total_time_ms":100000}),
        ];
        rows.extend((0..4094).map(|index| {
            json!({
                "session_id":format!("filler{index}"),"request_id":"first",
                "request_received_ms":20 + index,"total_time_ms":100000,
            })
        }));
        rows.extend([
            json!({"session_id":"new","request_id":"n1","request_received_ms":5000,"total_time_ms":100000}),
            json!({"session_id":"a","request_id":"a3","request_received_ms":5001,"total_time_ms":1}),
            json!({"session_id":"b","request_id":"b2","request_received_ms":5003,"total_time_ms":1}),
            json!({"session_id":"b","request_id":"b3","request_received_ms":5005,"total_time_ms":1}),
        ]);
        let summary = replay(&rows, 0.2, 1).expect("valid replay");
        assert_eq!(summary["observed_gaps"], 2);
        for mode in PredictionMode::ALL {
            let result = &summary["comparisons"][mode.as_str()];
            assert_eq!(result["core_observed_gaps"], 2);
            assert_eq!(result["evaluated_gaps_missing_from_core_state"], 1);
        }
    }

    #[test]
    fn pooled_models_can_predict_a_new_session_while_session_baselines_are_cold() {
        let mut rows = (0..4)
            .map(|index| {
                json!({
                    "session_id": "a", "request_id": format!("a{index}"),
                    "request_received_ms": index * 2000, "total_time_ms": 1000,
                })
            })
            .collect::<Vec<_>>();
        rows.extend([
            json!({"session_id":"b","request_id":"b1","request_received_ms":8000,"total_time_ms":1000}),
            json!({"session_id":"b","request_id":"b2","request_received_ms":10000,"total_time_ms":1000}),
        ]);
        let summary = replay(&rows, 0.2, 3).expect("valid replay");
        assert_eq!(summary["comparisons"]["ewma"]["available_only"]["count"], 0);
        for mode in PredictionMode::ALL
            .into_iter()
            .filter(|mode| mode.learner_kind().is_some())
            .map(PredictionMode::as_str)
        {
            assert_eq!(summary["comparisons"][mode]["available_only"]["count"], 1);
            assert_eq!(
                summary["comparisons"][mode]["delivered_hint_all_valid_gaps"]["count"],
                4
            );
        }
    }

    #[test]
    fn malformed_identity_and_timing_tuples_are_rejected() {
        let good = json!({
            "session_id":"example", "request_id":"request",
            "request_received_ms":1000, "total_time_ms":100,
        });
        for (field, value) in [
            ("session_id", json!("")),
            ("request_id", Value::Null),
            ("request_received_ms", json!(-1)),
            ("total_time_ms", json!("100")),
            ("request_received_ms", json!(1e30)),
        ] {
            let mut bad = good.clone();
            bad[field] = value;
            assert!(replay(&[bad], 0.2, 3).is_err(), "invalid field {field}");
        }
    }

    #[test]
    fn learner_settings_and_feature_contract_are_reported() {
        let settings = json!({"optimizer":"sgd", "huber_delta":0.9, "learning_rate":0.01});
        let learner =
            LearnerConfig::parse(settings.as_object().expect("settings")).expect("valid settings");
        let summary = replay_config(&[], 0.2, 3, learner).expect("valid replay");
        assert_eq!(summary["configuration"]["learner"]["huber_delta"], 0.9);
        assert_eq!(summary["configuration"]["learner"]["optimizer"], "sgd");
        assert_eq!(summary["feature_schema"], FEATURE_SCHEMA);
        assert_eq!(
            summary["feature_names"].as_array().expect("features").len(),
            think_time::FEATURE_COUNT
        );
    }

    #[test]
    fn capped_training_targets_do_not_cap_the_evaluation_gap() {
        let rows = (0..5)
            .map(|index| {
                json!({
                    "session_id":"example", "request_id":format!("r{index}"),
                    "request_received_ms":index * 3000, "total_time_ms":1000,
                })
            })
            .collect::<Vec<_>>();
        let learner = LearnerConfig {
            max_target_seconds: 1.0,
            ..LearnerConfig::default()
        };
        let summary = replay_config(&rows, 0.2, 3, learner).expect("valid replay");
        assert_eq!(summary["observed_gaps_above_training_target_cap"], 4);
        for mode in PredictionMode::ALL
            .into_iter()
            .filter(|mode| mode.learner_kind().is_some())
            .map(PredictionMode::as_str)
        {
            let result = &summary["comparisons"][mode];
            assert_eq!(result["training_targets_capped"], 4);
            assert!(
                result["available_only"]["mae_ms"]
                    .as_f64()
                    .expect("scored prediction")
                    >= 999.999
            );
        }
    }

    fn harness_options(feature: bool, score_sessions: Option<&[&str]>) -> ReplayOptions {
        ReplayOptions {
            harnesses: vec!["codex".into(), "mini-swe".into()],
            harness_feature: feature,
            score_sessions: score_sessions.map(|ids| ids.iter().map(|id| (*id).into()).collect()),
        }
    }

    fn two_harness_rows() -> Vec<Value> {
        [("training", "codex", 0), ("held-out", "mini-swe", 20_000)]
            .into_iter()
            .flat_map(|(session, harness, start)| {
                (0..6).map(move |index| {
                    json!({
                        "session_id": session, "request_id": format!("r{index}"),
                        "harness": harness, "request_received_ms": start + index * 2000,
                        "total_time_ms": 1000,
                    })
                })
            })
            .collect()
    }

    #[test]
    fn held_out_scoring_keeps_chronological_training_and_exact_source_indices() {
        let rows = two_harness_rows();
        let all = replay_options(
            &rows,
            0.2,
            3,
            LearnerConfig::default(),
            &harness_options(true, None),
        )
        .expect("all sessions");
        let held_out = replay_options(
            &rows,
            0.2,
            3,
            LearnerConfig::default(),
            &harness_options(true, Some(&["held-out"])),
        )
        .expect("held-out sessions");
        assert_eq!(held_out["observed_gaps"], 5);
        assert_eq!(held_out["all_observed_gaps"], 10);
        assert_eq!(held_out["scored_session_count"], 1);
        assert_eq!(held_out["common_cohort_request_indices"], json!([9, 10]));
        for mode in PredictionMode::ALL {
            assert_eq!(
                held_out["comparisons"][mode.as_str()]["model_updates"],
                all["comparisons"][mode.as_str()]["model_updates"]
            );
        }
        // The pooled learner can use earlier training-session labels on the first held-out request.
        assert_eq!(
            held_out["comparisons"]["linear"]["available_only"]["count"],
            5
        );
        assert_eq!(
            held_out["comparisons"]["ewma"]["available_only"]["count"],
            2
        );
    }

    #[test]
    fn absent_and_unknown_harnesses_use_the_same_zero_features_and_global_fallback() {
        let mut rows = two_harness_rows();
        for row in &mut rows {
            row.as_object_mut().expect("row").remove("harness");
        }
        let absent = replay_options(
            &rows,
            0.2,
            3,
            LearnerConfig::default(),
            &harness_options(true, None),
        )
        .expect("missing labels");
        for row in &mut rows {
            row["harness"] = json!("unconfigured");
        }
        let unknown = replay_options(
            &rows,
            0.2,
            3,
            LearnerConfig::default(),
            &harness_options(true, None),
        )
        .expect("unknown labels");
        let disabled = replay_options(
            &rows,
            0.2,
            3,
            LearnerConfig::default(),
            &harness_options(false, None),
        )
        .expect("disabled labels");
        assert_eq!(absent["comparisons"], unknown["comparisons"]);
        assert_eq!(unknown["comparisons"], disabled["comparisons"]);
        assert_eq!(
            unknown["comparisons"]["harness_median"],
            unknown["comparisons"]["global_median"]
        );
    }

    #[test]
    fn fixed_vocabulary_rejects_duplicates_and_cross_harness_session_aliases() {
        let mut options = harness_options(true, None);
        options.harnesses.push("codex".into());
        assert!(replay_options(&[], 0.2, 3, LearnerConfig::default(), &options).is_err());
        let mut rows = two_harness_rows();
        rows[1]["harness"] = json!("mini-swe");
        assert!(
            replay_options(
                &rows,
                0.2,
                3,
                LearnerConfig::default(),
                &harness_options(true, None)
            )
            .expect_err("aliased session")
            .contains("inconsistent harness")
        );
        rows[1]["harness"] = Value::Null;
        assert!(
            replay_options(
                &rows,
                0.2,
                3,
                LearnerConfig::default(),
                &harness_options(true, None)
            )
            .is_ok()
        );
    }

    #[test]
    fn empty_or_unknown_scoring_roots_are_rejected() {
        let rows = two_harness_rows();
        for ids in [&[][..], &["absent"][..]] {
            assert!(
                replay_options(
                    &rows,
                    0.2,
                    3,
                    LearnerConfig::default(),
                    &harness_options(true, Some(ids))
                )
                .is_err()
            );
        }
    }

    #[test]
    fn outcome_fields_never_become_predictor_features() {
        let rows = two_harness_rows();
        let expected = replay_options(
            &rows,
            0.2,
            3,
            LearnerConfig::default(),
            &harness_options(true, Some(&["held-out"])),
        )
        .expect("plain trace");
        let annotated = rows
            .into_iter()
            .enumerate()
            .map(|(index, mut row)| {
                row["task_success"] = json!(index.is_multiple_of(2));
                row["verifier_score"] = json!(index as f64 / 10.0);
                row["future_gap_ms"] = json!(999_999);
                row
            })
            .collect::<Vec<_>>();
        let actual = replay_options(
            &annotated,
            0.2,
            3,
            LearnerConfig::default(),
            &harness_options(true, Some(&["held-out"])),
        )
        .expect("extra outcome fields");
        assert_eq!(expected, actual);
    }

    #[test]
    fn median_forecasts_do_not_see_the_gap_they_are_scored_against() {
        let rows = [0, 2000, 12000]
            .into_iter()
            .enumerate()
            .map(|(index, arrival)| {
                json!({
                    "session_id":"serial", "request_id":format!("r{index}"), "harness":"codex",
                    "request_received_ms":arrival, "total_time_ms":1000,
                })
            })
            .collect::<Vec<_>>();
        let summary = replay_options(
            &rows,
            0.2,
            1,
            LearnerConfig::default(),
            &harness_options(true, None),
        )
        .expect("median replay");
        for mode in ["global_median", "harness_median"] {
            assert_eq!(summary["comparisons"][mode]["available_only"]["count"], 1);
            assert_eq!(
                summary["comparisons"][mode]["available_only"]["mae_ms"],
                8000.0
            );
        }
    }
}
