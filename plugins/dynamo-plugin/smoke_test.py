# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the actual headers received by an upstream model server."""

import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, os.environ["REPO_DIR"])
from scripts.smoke import installed_relay_gateway, json_http_fixture, post_json


def smoke(bundle: Path, relay: Path):
    response = {
        "id": "smoke",
        "object": "chat.completion",
        "created": 1,
        "model": "fixture-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "bundle-smoke-ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    request = {
        "model": "smoke-model",
        "temperature": 0,
        "messages": [{"role": "user", "content": "hello"}],
    }
    with json_http_fixture(response) as provider:
        upstream = provider.url + "/v1"
        with installed_relay_gateway(
            bundle,
            relay,
            {},
            gateway_args=("--openai-base-url", upstream),
            approve_artifact=True,
        ) as gateway:
            body = post_json(gateway.url + "/v1/chat/completions", request)
            if body["choices"][0]["message"]["content"] != "bundle-smoke-ok":
                raise AssertionError("gateway did not return the fixture response")
            [(payload, headers)] = provider.calls
            if payload["messages"] != request["messages"]:
                raise AssertionError("unexpected change to messages")
            values = headers.get_all("x-dynamo-next-think-time")
            if values != ["1"]:
                raise AssertionError(f"expected a single one-second hint, got {values!r}")
    learned_smoke(bundle, relay, response, request)
    harness_median_smoke(bundle, relay, response, request)
    pooled_learner_smoke(bundle, relay, response, request)
    streaming_smoke(bundle, relay, response, request)


def session_request(url, body, session, *, final=False, harness=None):
    """Send a stable explicit session identity through the installed gateway."""
    headers = {"Content-Type": "application/json", "x-nemo-relay-session-id": session}
    if harness is not None:
        headers["x-nemo-relay-harness"] = harness
    if final:
        headers["x-dynamo-session-final"] = "true"
    return Request(url, data=json.dumps(body).encode(), headers=headers)


def learned_smoke(bundle, relay, response, request):
    """Check learning, session isolation, terminal resets and shadow delivery."""
    for shadow in (False, True):
        with json_http_fixture(response) as provider:
            with installed_relay_gateway(
                bundle,
                relay,
                {"mode": "last_gap", "shadow": shadow, "min_samples": 1},
                gateway_args=("--openai-base-url", provider.url + "/v1"),
                approve_artifact=True,
            ) as gateway:
                url = gateway.url + "/v1/chat/completions"

                def send(session="known-session", final=False):
                    with urlopen(
                        session_request(url, request, session, final=final), timeout=30
                    ) as r:
                        actual = json.load(r)
                    if actual["choices"][0]["message"] != response["choices"][0]["message"]:
                        raise AssertionError("learned mode changed the model response")
                    return provider.calls[-1][1].get_all("x-dynamo-next-think-time")

                if send() != ["1"]:
                    raise AssertionError("a cold session must use the one-second fallback")
                started = time.monotonic()
                time.sleep(0.08)
                second = send()
                if shadow:
                    if second != ["1"]:
                        raise AssertionError("shadow mode must keep the fixed hint")
                elif (
                    len(second or []) != 1
                    or not 0.04 <= float(second[0]) < 0.5 + time.monotonic() - started
                ):
                    raise AssertionError(
                        f"learned hint did not reflect the observed gap: {second!r}"
                    )
                if send("other-session") != ["1"]:
                    identities = [
                        headers.get("x-dynamo-session-id") for _, headers in provider.calls
                    ]
                    raise AssertionError(
                        f"a different session inherited learned history: {identities!r}"
                    )
                send(final=True)
                if send() != ["1"]:
                    raise AssertionError("a known session end did not discard the old session")


def harness_median_smoke(bundle, relay, response, request):
    """Prove the installed gateway carries harness metadata and keeps cohorts distinct."""
    with json_http_fixture(response) as provider:
        with installed_relay_gateway(
            bundle,
            relay,
            {
                "mode": "harness_median",
                "shadow": False,
                "min_samples": 1,
                "harnesses": ["codex", "mini-swe"],
            },
            gateway_args=("--openai-base-url", provider.url + "/v1"),
            approve_artifact=True,
        ) as gateway:
            url = gateway.url + "/v1/chat/completions"

            def send(session, harness=None):
                with urlopen(
                    session_request(url, request, session, harness=harness), timeout=30
                ) as r:
                    actual = json.load(r)
                if actual["choices"][0]["message"] != response["choices"][0]["message"]:
                    raise AssertionError("harness metadata changed the model response")
                values = provider.calls[-1][1].get_all("x-dynamo-next-think-time")
                if len(values or []) != 1:
                    raise AssertionError(f"expected exactly one harness-based hint: {values!r}")
                return float(values[0])

            if send("fast", "codex") != 1:
                raise AssertionError("empty median windows must use the fixed fallback")
            time.sleep(0.04)
            fast = send("fast", "codex")
            # A fresh session with a known group reuses that group's median immediately.
            if send("fast-probe", "codex") != fast:
                raise AssertionError("a new session did not reuse its harness median")
            send("slow", "mini-swe")
            time.sleep(fast + 0.1)
            slow = send("slow", "mini-swe")
            if slow <= fast:
                raise AssertionError("distinct harness gaps were combined")
            if send("another-fast-probe", "codex") != fast:
                raise AssertionError("one harness changed the other harness's median")
            unknown = send("unknown", "new-harness")
            missing = send("missing")
            if unknown != missing or not fast < unknown < slow:
                raise AssertionError("unknown and missing labels must use the same global median")


def pooled_learner_smoke(bundle, relay, response, request):
    """Each model must send a bounded learned hint and reuse learning across sessions."""
    cases = [(mode, False) for mode in ("linear",)]
    cases.append(("linear", True))
    for mode, shadow in cases:
        with json_http_fixture(response) as provider:
            with installed_relay_gateway(
                bundle,
                relay,
                {"mode": mode, "shadow": shadow, "min_samples": 3},
                gateway_args=("--openai-base-url", provider.url + "/v1"),
                approve_artifact=True,
            ) as gateway:
                url = gateway.url + "/v1/chat/completions"

                def send(session):
                    # Unique mock content joins upstream observations safely during a burst.
                    messages = [{"role": "user", "content": f"hello {session}"}]
                    body = {**request, "messages": messages}
                    with urlopen(session_request(url, body, session), timeout=30) as r:
                        actual = json.load(r)
                    if actual["choices"][0]["message"] != response["choices"][0]["message"]:
                        raise AssertionError(f"{mode} changed the model response")
                    matching = [
                        headers
                        for payload, headers in provider.calls
                        if payload["messages"] == messages
                    ]
                    if not matching:
                        raise AssertionError(f"{mode} changed the request messages")
                    values = matching[-1].get_all("x-dynamo-next-think-time")
                    if len(values or []) != 1:
                        raise AssertionError(f"{mode} must send one hint, got {values!r}")
                    hint = float(values[0])
                    if not math.isfinite(hint) or not 0 <= hint <= 86400:
                        raise AssertionError(f"{mode} sent an invalid hint: {values!r}")
                    return hint

                if send("training-session") != 1:
                    raise AssertionError(f"{mode} must start with the fixed fallback")
                for _ in range(3):
                    time.sleep(0.03)
                    learned = send("training-session")
                if shadow:
                    if learned != 1 or send("new-session") != 1:
                        raise AssertionError("shadow learner must keep the fixed hint")
                    continue

                if learned == 1 or send("new-session") == 1:
                    raise AssertionError(f"{mode} did not deliver learned and pooled hints")

                if mode == "linear":
                    # Two rounds reveal independent gaps under concurrent requests.
                    sessions = [f"burst-session-{index}" for index in range(8)]
                    with ThreadPoolExecutor(max_workers=8) as executor:
                        list(executor.map(send, sessions))
                        time.sleep(0.03)
                        list(executor.map(send, sessions))


@contextmanager
def held_stream_fixture(response):
    """Hold provider EOF until the client proves it received the first chunk."""
    fixture = SimpleNamespace(calls=[], release=threading.Event(), error_sent=threading.Event())

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fixture.calls.append((payload, self.headers))
            if not payload.get("stream"):
                body = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def chunk(delta, finish=None):
                data = {
                    "id": "stream-smoke",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "fixture-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())
                self.wfile.flush()

            chunk({"role": "assistant", "content": "first-piece"})
            if not fixture.release.wait(timeout=15):
                return
            if payload.get("messages", [{}])[-1].get("content") == "fail-stream":
                self.wfile.write(b'data: {"error":{"message":"fixture stream failed"}}\n\n')
                self.wfile.flush()
                fixture.error_sent.set()
                return
            chunk({"content": "last-piece"}, "stop")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    fixture.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield fixture
    finally:
        fixture.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def streaming_smoke(bundle, relay, response, request):
    """A live stream must forward before EOF and measure its gap after EOF."""
    with held_stream_fixture(response) as provider:
        with installed_relay_gateway(
            bundle,
            relay,
            {"mode": "last_gap", "shadow": False, "min_samples": 1},
            gateway_args=("--openai-base-url", provider.url + "/v1"),
            approve_artifact=True,
        ) as gateway:
            url = gateway.url + "/v1/chat/completions"
            with urlopen(
                session_request(url, {**request, "stream": True}, "stream"), timeout=20
            ) as r:
                while True:
                    line = r.readline()
                    if not line:
                        raise AssertionError("stream ended before its first chunk")
                    if b"first-piece" in line:
                        break
                # An open-time completion bug would include this hold in the learned gap.
                time.sleep(0.8)
                provider.release.set()
                if b"last-piece" not in r.read():
                    raise AssertionError("stream did not forward its final chunk")
            received_eof = time.monotonic()
            time.sleep(0.05)
            with urlopen(session_request(url, request, "stream"), timeout=30) as r:
                json.load(r)
            hint = provider.calls[-1][1].get_all("x-dynamo-next-think-time")
            upper = time.monotonic() - received_eof + 0.4
            if len(hint or []) != 1 or not 0.02 <= float(hint[0]) < upper:
                raise AssertionError(f"stream timing did not start at successful EOF: {hint!r}")
            failed = {
                **request,
                "stream": True,
                "messages": [{"role": "user", "content": "fail-stream"}],
            }
            try:
                with urlopen(session_request(url, failed, "failed-stream"), timeout=20) as r:
                    r.read()
            except HTTPError:
                pass
            if not provider.error_sent.wait(timeout=5):
                raise AssertionError("provider did not emit the stream error under test")
            if not any(
                payload.get("stream")
                and payload.get("messages", [{}])[-1].get("content") == "fail-stream"
                for payload, _ in provider.calls
            ):
                raise AssertionError("failed-stream request never reached the provider")
            time.sleep(0.05)
            with urlopen(session_request(url, request, "failed-stream"), timeout=30) as r:
                json.load(r)
            if provider.calls[-1][1].get_all("x-dynamo-next-think-time") != ["1"]:
                raise AssertionError("a failed stream supplied a successful gap label")


if __name__ == "__main__":
    smoke(Path(os.environ["BUNDLE_DIR"]), Path(os.environ["RELAY_BIN"]))
