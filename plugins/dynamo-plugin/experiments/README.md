<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Offline next think time experiments

This tool predicts the idle gap from the end of a response to the next request
in the same session. It replays saved timings without making model calls or
changing Dynamo. The installed Relay plugin can use the same four predictors.
Replay does not include live transport or plugin overhead.

## Prediction timing

```text
Request N arrives
    -> Score the prediction for the gap after response N-1
    -> Update the predictor using that now-observed gap
    -> Save a prediction and inputs for the gap after response N
Response N finishes successfully
    -> Record its completion time
Request N+1 arrives
    -> Reveal the actual gap after response N
```

The current response's duration and future tool results are unavailable when
its prediction is made. Inputs use the previous valid gap, recent gap average,
number of observations, turn count, session age and previous response duration.
A bias and a history-available flag complete the eight-field input vector.

The core keeps each issued forecast and its inputs until its target is known.
Failed calls and ambiguous overlaps do not create invented labels. The final
request has no observed next gap; it is not assigned a zero-duration label.
Session state is bounded, with a 24-hour idle timeout. The evaluator retains
issued forecasts separately so state expiry or eviction cannot hide long gaps.

## Predictors

| Mode | Estimate |
| --- | --- |
| `fixed` | One second, matching the installed plugin's control. |
| `last_gap` | This session's latest valid gap. |
| `ewma` | A smoothed average of this session's gaps. |
| `linear` | A linear model with Huber loss to limit outlier gradients. |

EWMA means exponentially weighted moving average. Its default update is
`estimate += 0.2 * (actual_gap - estimate)`. Last-gap and EWMA history belongs
to each session. The linear model shares training across sessions. It uses
session history as input rather than learning a session ID.

Contextual learners fit `log1p(gap_seconds)` and convert predictions back to
seconds. This estimates a typical gap, not automatically an arithmetic mean.
Training targets and predictions are capped at 86,400 seconds by default;
evaluation retains the actual duration and counts capped training targets.

## Run a replay

From the repository root:

```sh
cargo +1.96.1 run --locked --release \
  --manifest-path plugins/dynamo-plugin/Cargo.toml \
  --bin think_time_replay -- \
  --input plugins/dynamo-plugin/experiments/example-trace.json \
  --output /tmp/think-time-summary.json
```

The input is a JSON array. Every request needs `session_id`, `request_id`,
`request_received_ms` and `total_time_ms`. Timing values are nonnegative
milliseconds on one shared timeline. Request IDs must be unique within a
session. Independent agent branches need distinct session IDs. For an aborted
request, set `status` to `aborted` and use its abort time for the duration.
Malformed records are rejected rather than silently joining unrelated gaps.
The output can replace a separate summary file, but cannot refer to the input
or learner configuration through another path, symlink or hard link.

The tool orders arrivals and completions across all sessions. At the same
timestamp, completed calls come before new arrivals. Zero-duration calls arrive
before their own completion; ambiguous simultaneous calls count as overlaps.
Each prediction is scored before its actual gap updates the model. Replay updates run
synchronously for repeatable results; there is no background training queue,
network transport or live serving-policy intervention.

Use `--alpha 0.2` and `--min-samples 3` to set smoothing and warmup. Contextual
learners count training observations across sessions. For learner settings,
pass `--learner-config /absolute/path/to/settings.json`, for example:

```json
{"optimizer": "sgd", "learning_rate": 0.02, "huber_delta": 0.5}
```

The output records the feature schema, complete learner settings, update
counts and prediction metrics. Missing core observations are counted by matching
each expected request pair, so unrelated observations cannot cancel them out.
Eviction ties use session IDs to keep repeated replays consistent. The output
contains no prompts or model responses.

## Read the results

- **Mean absolute error:** average prediction error in milliseconds.
- **Within 50%:** for positive gaps, `abs(prediction - actual) <= 0.5 * actual`.
- **Coverage:** how often a prediction was available before its label arrived.
- **Signed error:** separates overestimates from underestimates.
- **Common-cohort error:** compares all predictors on the same eligible gaps.
- **All-gap error:** includes the hypothetical one-second fallback during
  warmup. It describes active forecast delivery, not a deployed learned mode.

Report coverage and cold starts alongside error. A predictor should not look
better just because it skipped difficult gaps. Separate failed and overlapping
calls from valid labels. Freeze settings before evaluation, collect independent
sessions and keep related task attempts in the same training or test group.
One repetitive session cannot establish general prediction quality.

Accurate predictions do not by themselves establish cache savings. A serving
consumer must use the hint before we can measure changes to retention,
admission, memory use or request latency.

## Median controls

Replay includes `global_median` and `harness_median`. Without per-request harness
labels the latter uses the global fallback, so both produce the same estimate.
The live plugin can group its median through an explicit configured harness
header. These controls store up to 256 raw-millisecond observations per window.

## Compare with and without harness identity

Add an optional `"harness": "codex"` field to each trace row. Use explicit labels
from a fixed vocabulary. A missing label stays unknown, even if a later turn
has a label. Session IDs must be globally unique across harnesses and runs.
Keep all branches of the same task in the same data split when collecting
training and evaluation sessions.

The comparison runs the same trace and compiled predictor twice, toggling only
the harness feature. The eight timing inputs, learner settings and 16-input
shape stay fixed. Median baselines use the configured harness in both runs;
`global_median` versus `harness_median` tests grouping separately.

First build the release replay binary:

```sh
cargo +1.96.1 build --locked --release \
  --manifest-path plugins/dynamo-plugin/Cargo.toml --bin think_time_replay
```

Put the held-out session IDs in a JSON array, then run:

```sh
python3 plugins/dynamo-plugin/experiments/compare_harness.py \
  --replay-bin plugins/dynamo-plugin/target/release/think_time_replay \
  --input /absolute/path/to/multi-harness-trace.json \
  --score-sessions /absolute/path/to/held-out-session-ids.json \
  --harnesses codex,mini-swe \
  --output-dir /absolute/path/to/harness-comparison
```

Each scored harness needs a separate earlier training session with explicit
labels, successful calls and no overlapping requests. The runner checks that
both runs score the exact same nonempty set of forecast indices. It saves
both summaries and their error differences. Negative MAE change means the
harness input reduced mean absolute error on that set of gaps.

The shared set requires every mode to have a prediction. This excludes early
turns while session-history baselines warm up. The report also includes each
variant's coverage and errors across all valid gaps, with the one-second
fallback included, so cold-start behavior remains visible.

This is a held-out-session comparison with online updates: each prediction
uses only already-revealed labels, including earlier labels from evaluation
sessions. It does not freeze the learner during evaluation. Choose settings
and vocabulary before examining held-out errors. Compare coverage as well as
error, and collect multiple independent tasks per harness. Different tasks
can otherwise make a harness look informative for the wrong reason.

For a wiring check, generate synthetic training and held-out sessions:

```sh
python3 plugins/dynamo-plugin/experiments/make_harness_fixture.py \
  --output-dir /absolute/path/to/synthetic-harness
```

Use its `synthetic-harness-trace.json` and `synthetic-score-sessions.json` with
`--harnesses codex,mini-swe` in the comparison command. These artificial gaps
can check that grouping works. They do not show accuracy on real workloads,
cache savings or serving improvements. Our existing Codex-only traces cannot
measure differences between harnesses.
