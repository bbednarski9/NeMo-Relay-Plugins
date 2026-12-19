#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create an artificial two-harness wiring check, not benchmark evidence."""

import argparse
import json
from pathlib import Path


def main() -> None:
    """Give each session a distinct ID and finish training roots before held-out roots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows, scored = [], []
    cursor = 0
    for phase, count, turns in [("train", 32, 2), ("held-out", 4, 6)]:
        for index in range(count):
            for harness, gap in [("codex", 200), ("mini-swe", 8000)]:
                session = f"synthetic-{phase}-{harness}-{index}"
                if phase == "held-out":
                    scored.append(session)
                for turn in range(turns):
                    rows.append({
                        "session_id": session, "request_id": f"r{turn}",
                        "harness": harness, "request_received_ms": cursor,
                        "total_time_ms": 100,
                    })
                    cursor += 100 + gap
                cursor += 1000
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "synthetic-harness-trace.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output_dir / "synthetic-score-sessions.json").write_text(json.dumps(scored, indent=2) + "\n")
    print(json.dumps({"synthetic": True, "requests": len(rows), "held_out_sessions": len(scored)}))


if __name__ == "__main__":
    main()
