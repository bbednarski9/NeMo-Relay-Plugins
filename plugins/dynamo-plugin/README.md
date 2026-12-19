<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dynamo request headers

Enable `nvidia.dynamo` to send this HTTP header with outbound model requests:

```http
x-dynamo-next-think-time: 1
```

The value is the estimated number of seconds until the session's next request.
This first version always sends one second. It keeps no session history and
requires no Dynamo library or service.

Relay runs the plugin before it sends a model request. The plugin replaces
any existing value for this header, regardless of capitalization. It leaves
the message body and other headers alone. It applies to all model destinations
in its scope, so enable it where you want to send this hint.

## Prediction interface

The internal `think_time` namespace contains a small predictor interface and
its private linear reference implementation. Predictions and labels use
`log1p(seconds)`. A single `update` method reports whether the complete example
was applied or rejected, without inferring acceptance from a counter.

Tests cover the optimizer arithmetic, bounded inputs and preservation of both
weights and optimizer history when a later coordinate overflows.

These APIs do not change the installed plugin: it still sends the fixed
one-second header and exposes no prediction settings.

## Build and test

From the repository root, run:

```sh
uv run --locked python -m scripts.plugins run dynamo-plugin
```

The smoke test installs the bundle in an isolated Relay configuration. It
sends a chat request to a local test server and checks the header it receives.

## Enable the plugin

From the directory containing the unpacked bundle's manifest, run:

```sh
nemo-relay plugins validate ./relay-plugin.toml
nemo-relay plugins add --user ./relay-plugin.toml
nemo-relay plugins enable nvidia.dynamo
```

Follow [Relay's plugin trust instructions](../../README.md#install-and-enable-a-plugin)
for your build. The plugin starts disabled and has no extra settings.
Use `nemo-relay plugins disable nvidia.dynamo` to stop adding the header.
