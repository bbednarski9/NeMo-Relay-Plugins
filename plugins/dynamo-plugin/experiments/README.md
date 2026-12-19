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
| `adaptive_tree` | A bounded histogram regression tree with loss-based drift resets. |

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

## Adaptive regression tree

Select `adaptive_tree` to test this optional learner. A bounded histogram regression tree with loss-based drift resets. It tests nonlinear timing patterns while limiting depth to four and state to 31 nodes. It is an experimental bounded tree, not a full adaptive random forest.

Its settings are `tree_max_depth=4`, `tree_grace_period=64`, `tree_min_leaf_samples=16`, `tree_split_confidence=0.00001`, `tree_tie_threshold=0.05`, `tree_drift_threshold=5.0`. Keep settings fixed while comparing it with
the linear reference on the same observed gaps.
