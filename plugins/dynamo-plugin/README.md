<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dynamo next think time

The default sends the fixed `x-dynamo-next-think-time: 1` header. Experimental
modes predict the gap after the current response, before the session's next
request. They run on the CPU inside Relay and need no Dynamo Rust dependency.

| Mode | Estimate |
| --- | --- |
| `fixed` | Fixed one-second control. |
| `last_gap` | This session's latest valid gap. |
| `ewma` | Smoothed average of this session's valid gaps. |
| `linear` | Shared linear reference with Huber loss on log-time. |
| `adaptive_tree` | A bounded histogram regression tree with loss-based drift resets. |

## Configuration

```toml
mode = "linear"
shadow = true
min_samples = 3

[learner]
optimizer = "adagrad"
learning_rate = 0.05
```

`alpha` sets EWMA smoothing and defaults to 0.2. `min_samples` defaults to three.
Contextual learning counts valid gaps across sessions. Until a prediction is
available, delivery uses the fixed one-second fallback.

`shadow = true` records forecasts while sending the fixed one-second control.
It is a fixed-hint reference, not behavior-neutral observation once a serving
consumer acts on that header. `shadow = false` sends usable predictions.
The plugin replaces any existing next-think-time header. Hint precedence and
unknown/fallback behavior must be agreed with the consumer before broader use.

The linear model fits `log1p(gap_seconds)` and converts back to seconds. This is
a typical gap, not automatically an arithmetic expected duration. The default
training target and prediction cap is 86,400 seconds. Actual evaluation gaps
remain uncapped.

## Session measurements

Relay uses the resolved outbound `x-dynamo-session-id`. HTTP clients should
send `x-nemo-relay-session-id` to Relay. Each independent agent branch needs
a distinct ID. Keep one session's lifecycle on one Relay component instance.

Each arrival resolves the previous successful response's gap, scores the
saved forecast, and predicts the gap after the upcoming response. Streaming
completion requires successful EOF and source close. Failed, cancelled,
overlapping or unobserved calls do not create made-up labels. Failure statuses
inside successful HTTP responses are treated as failures too. Timings describe Relay's
execution boundary, not exact GPU completion timestamps.

State is bounded to 4,096 sessions with a 24-hour idle timeout. This timeout
cleans up Relay measurements; it is not a Dynamo cache TTL. An explicit
`x-dynamo-session-final: true` discards local state and its pending label.
This does not itself release or move Dynamo's KV cache.

Prediction and updates run synchronously while session bookkeeping is ordered.
The reference model is small, but full request overhead still needs measurement.
There is no plugin-owned training worker or update queue in this version.

Prediction records include the issued estimate, eventual observed gap, source,
model sample count, update outcome and skipped-observation reason. Restarting
Relay clears history and shared learning. The plugin leaves message content
and response chunks unchanged.

## Validation and use

```sh
RUSTUP_TOOLCHAIN=1.96.1 uv run --locked python -m scripts.plugins run dynamo-plugin
```

This runs release tests, packaging and the installed-bundle smoke test on the
current platform. It does not publish a release or test cache policy effects.
Enable the resulting bundle using Relay's plugin commands in the repository
README. See [offline experiments](experiments/README.md) for replay commands.

A compatible serving consumer must use the hint to establish any admission,
retention, offload or latency effect. This plugin supplies predictions and
local observations; it does not manage workers or physical KV cache.

## Adaptive regression tree

Select `adaptive_tree` to test this optional learner. A bounded histogram regression tree with loss-based drift resets. It tests nonlinear timing patterns while limiting depth to four and state to 31 nodes. It is an experimental bounded tree, not a full adaptive random forest.

Its settings are `tree_max_depth=4`, `tree_grace_period=64`, `tree_min_leaf_samples=16`, `tree_split_confidence=0.00001`, `tree_tie_threshold=0.05`, `tree_drift_threshold=5.0`. Keep settings fixed while comparing it with
the linear reference on the same observed gaps.
