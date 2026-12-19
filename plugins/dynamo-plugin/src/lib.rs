// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(test)]
mod think_time;

#[cfg(test)]
mod predictor;

use nemo_relay_plugin::{Json, LlmRequestInterceptOutcome, Plugin, PluginContext, PluginFuture};
use serde_json::Map;

const NEXT_THINK_TIME: &str = "x-dynamo-next-think-time";

struct DynamoPlugin;

fn set_next_think_time(headers: &mut Map<String, Json>) {
    // HTTP field names are case insensitive, but the SDK's JSON keys are not.
    headers.retain(|key, _| !key.eq_ignore_ascii_case(NEXT_THINK_TIME));
    headers.insert(NEXT_THINK_TIME.into(), Json::String("1".into()));
}

impl Plugin for DynamoPlugin {
    fn plugin_kind(&self) -> &str {
        "nvidia.dynamo"
    }

    fn allows_multiple_components(&self) -> bool {
        false
    }

    fn register<'a>(
        &'a self,
        _config: &'a Map<String, Json>,
        context: &'a mut PluginContext<'_>,
    ) -> PluginFuture<'a, ()> {
        Box::pin(async move {
            context.register_llm_request_intercept(
                "dynamo_headers",
                0,
                false,
                |_, mut request, annotated| async move {
                    set_next_think_time(&mut request.headers);
                    Ok(LlmRequestInterceptOutcome::new(request, annotated))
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
    use serde_json::json;

    #[test]
    fn replaces_all_spellings_and_preserves_other_headers() {
        let mut headers = json!({
            "X-Dynamo-Next-Think-Time": "9",
            "x-dynamo-next-think-time": "3",
            "x-request-id": "abc"
        });
        set_next_think_time(headers.as_object_mut().unwrap());
        assert_eq!(
            headers,
            json!({"x-dynamo-next-think-time": "1", "x-request-id": "abc"})
        );
    }
}
