#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a fixed harness input on the same chronological, held-out session gaps."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any


def load_json(path: Path) -> Any:
    """Read an experiment input without changing it."""
    return json.loads(path.read_text())


def successful(row: dict[str, Any]) -> bool:
    """Exclude the error and abort markers recognized by the replay reader."""
    metadata = row.get("finish_reason_metadata")
    finish = metadata.get("finish_reason") if isinstance(metadata, dict) else None
    http_status = row.get("http_status")
    return (
        row.get("error") is None
        and not (isinstance(http_status, (int, float)) and http_status >= 400)
        and row.get("status") not in ("error", "failed", "cancelled", "canceled", "aborted")
        and finish not in ("error", "cancelled", "canceled", "abort")
    )


def rounded_ms(value: float | int) -> int:
    """Match replay's nonnegative f64 rounding, including half-millisecond ties."""
    number = float(value)
    whole = int(number)
    return whole + int(number - whole >= 0.5)


def training_root(records: list[dict[str, Any]], cutoff: float | int, harnesses: list[str]) -> bool:
    """Conservatively require a fully labeled, successful, serial root before scoring."""
    label = records[0].get("harness")
    if (
        len(records) < 2 or label not in harnesses
        or any(row.get("harness") != label or not successful(row) for row in records)
    ):
        return False
    times = sorted(
        (rounded_ms(row["request_received_ms"]), rounded_ms(row["request_received_ms"]) + rounded_ms(row["total_time_ms"]))
        for row in records
    )
    return max(end for _, end in times) < rounded_ms(cutoff) and all(
        following[0] > prior[0] and following[0] >= prior[1]
        for prior, following in zip(times, times[1:])
    )


def validate_inputs(
    rows: Any, selected: Any, harnesses: list[str]
) -> dict[str, Any]:
    """Require session-disjoint roots and earlier training traffic for both harnesses."""
    if not 2 <= len(harnesses) <= 8 or len(set(harnesses)) != len(harnesses):
        raise ValueError("--harnesses must list two to eight unique labels")
    if any(re.fullmatch(r"[a-z0-9_.-]{1,64}", label) is None for label in harnesses):
        raise ValueError("harness labels must use 1..64 lowercase ASCII letters, digits, -_.")
    if not isinstance(rows, list) or not rows:
        raise ValueError("input must be a nonempty JSON array")
    if (
        not isinstance(selected, list)
        or not selected
        or any(not isinstance(item, str) or not item.strip() for item in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("score-sessions must be a nonempty array of unique session IDs")
    sessions: dict[str, list[dict[str, Any]]] = {}
    labels: dict[str, str] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {index} is not an object")
        session = row.get("session_id")
        if not isinstance(session, str) or not session.strip():
            raise ValueError(f"row {index} has no session ID")
        arrival, duration = row.get("request_received_ms"), row.get("total_time_ms")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or value < 0 or value >= 2**64 or not math.isfinite(value)
            for value in (arrival, duration)
        ):
            raise ValueError(f"row {index} has invalid timing")
        label = row.get("harness")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError(f"row {index} has an invalid harness label")
        if label in harnesses:
            if session in labels and labels[session] != label:
                raise ValueError(f"session {session!r} appears under multiple known harnesses")
            labels[session] = label
        sessions.setdefault(session, []).append(row)
    scored = set(selected)
    missing = scored.difference(sessions)
    if missing:
        raise ValueError(f"score-sessions has unknown IDs: {sorted(missing)}")
    # Do not infer a missing row label from another turn, even in a known session.
    scored_labels = {
        row.get("harness") for session in scored for row in sessions[session]
    }
    if not scored_labels.issubset(set(harnesses)):
        raise ValueError("every scored request must carry an explicitly recognized harness")
    if len(scored_labels) < 2:
        raise ValueError("held-out sessions must include at least two known harnesses")
    first_scored = min(row["request_received_ms"] for session in scored for row in sessions[session])
    training = {
        session: records
        for session, records in sessions.items()
        if session not in scored
        and training_root(records, first_scored, harnesses)
    }
    training_harnesses = {labels.get(session) for session in training}
    if not scored_labels.issubset(training_harnesses):
        raise ValueError("each scored harness needs a separate fully labeled, successful, serial training session ending before scoring starts")
    return {
        "training_session_ids_before_scoring": sorted(training),
        "scored_session_ids": sorted(scored),
        "scored_harnesses": sorted(scored_labels),
        "first_scored_arrival_ms": first_scored,
        "evaluation": "session-disjoint prequential: all earlier clean labels may update later forecasts",
    }


def compare_summaries(without: dict[str, Any], with_harness: dict[str, Any]) -> dict[str, Any]:
    """Refuse an error comparison unless both runs scored exactly the same forecasts."""
    cohort = without.get("common_cohort_request_indices")
    other_cohort = with_harness.get("common_cohort_request_indices")
    if (
        not isinstance(cohort, list)
        or not cohort
        or any(type(index) is not int or index < 0 for index in cohort)
        or cohort != other_cohort
    ):
        raise ValueError("with/without replay must have the same nonempty common-cohort request indices")
    if without.get("common_cohort_modes") != with_harness.get("common_cohort_modes"):
        raise ValueError("with/without replay used different common-cohort modes")
    if without.get("observed_gaps") != with_harness.get("observed_gaps"):
        raise ValueError("with/without replay used different observed-gap denominators")
    if any(without.get(key) != with_harness.get(key) for key in ("feature_schema", "feature_names")):
        raise ValueError("with/without replay used different feature layouts")
    left_config, right_config = without["configuration"].copy(), with_harness["configuration"].copy()
    if left_config.pop("harness_feature", None) is not False or right_config.pop("harness_feature", None) is not True:
        raise ValueError("expected harness_feature=false then true")
    if left_config != right_config or without.get("evaluation") != with_harness.get("evaluation"):
        raise ValueError("with/without replay changed settings beyond the harness feature")
    if set(without["comparisons"]) != set(with_harness["comparisons"]):
        raise ValueError("with/without replay used different learners")
    comparisons = {}
    for mode, left in without["comparisons"].items():
        right = with_harness["comparisons"][mode]
        left_common, right_common = left["same_eligible_cohort"], right["same_eligible_cohort"]
        if left_common["count"] != len(cohort) or right_common["count"] != len(cohort):
            raise ValueError(f"{mode} has an inconsistent common-cohort count")
        comparisons[mode] = {
            "without_harness": left_common,
            "with_harness": right_common,
            "mae_change_ms": right_common["mae_ms"] - left_common["mae_ms"],
            "without_harness_all_valid_gaps": left["delivered_hint_all_valid_gaps"],
            "with_harness_all_valid_gaps": right["delivered_hint_all_valid_gaps"],
            "all_valid_gaps_mae_change_ms": right["delivered_hint_all_valid_gaps"]["mae_ms"] - left["delivered_hint_all_valid_gaps"]["mae_ms"],
            "without_coverage": left["coverage"],
            "with_coverage": right["coverage"],
        }
    return {
        "schema_version": 1,
        "common_cohort_request_indices": cohort,
        "common_cohort_count": len(cohort),
        "common_cohort_index_basis": without["common_cohort_index_basis"],
        "observed_gaps": without["observed_gaps"],
        "comparisons": comparisons,
        "interpretation": "Negative MAE change favors the harness input on this cohort; no policy was changed.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-bin", type=Path, required=True, help="already compiled release replay binary")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--score-sessions", type=Path, required=True)
    parser.add_argument("--harnesses", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--min-samples", type=int, default=3)
    parser.add_argument("--learner-config", type=Path)
    args = parser.parse_args()
    try:
        vocabulary = args.harnesses.split(",")
        split = validate_inputs(load_json(args.input), load_json(args.score_sessions), vocabulary)
        outputs = {name: args.output_dir / f"{name}.json" for name in ("without-harness", "with-harness", "harness-ablation")}
        inputs = [args.input, args.score_sessions, args.replay_bin]
        if args.learner_config is not None:
            inputs.append(args.learner_config)
        if {path.resolve() for path in inputs} & {path.resolve() for path in outputs.values()}:
            raise ValueError("output files must not replace an experiment input")
        # Resolve once and reuse this exact compiled executable for both runs.
        binary = args.replay_bin.resolve(strict=True)
        hashes = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for enabled, name in [(False, "without-harness"), (True, "with-harness")]:
            if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in hashes.items()):
                raise ValueError("replay executable or experiment inputs changed between comparisons")
            command = [str(binary), "--input", str(args.input.resolve()), "--output", str(outputs[name].resolve()),
                       "--harnesses", args.harnesses, "--harness-feature", str(enabled).lower(),
                       "--score-sessions", str(args.score_sessions.resolve()), "--alpha", str(args.alpha),
                       "--min-samples", str(args.min_samples)]
            if args.learner_config is not None:
                command.extend(["--learner-config", str(args.learner_config.resolve())])
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in hashes.items()):
            raise ValueError("replay executable or experiment inputs changed during comparisons")
        result = compare_summaries(load_json(outputs["without-harness"]), load_json(outputs["with-harness"]))
        result["split"] = split
        result["sha256"] = hashes
        result["limitations"] = [
            "Hyperparameters and vocabulary must be fixed before inspecting held-out errors.",
            "Scored session IDs are disjoint from the earlier training roots, but earlier scored labels still update later forecasts.",
            "The training gate conservatively requires complete roots with explicit matching harness labels, successful requests, and no overlaps.",
            "Median baselines always use their configured cohort; the toggle changes the pooled learners' input only.",
            "Synthetic inputs demonstrate wiring and cannot establish workload generalization.",
            "This comparison measures prediction error, not task quality, cache-policy benefit or serving performance.",
        ]
        outputs["harness-ablation"].write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"summary": str(outputs["harness-ablation"]), "common_cohort_count": result["common_cohort_count"]}))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
