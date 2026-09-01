#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Aggregate paired 1x1 profile deltas by M/K/N shape."""

import argparse
import csv
import signal
import sys
from collections import defaultdict
from pathlib import Path

from analyze_pointwise_shapes import parse_profile, parse_state


def aggregate(
    state: Path, profiles: list[Path]
) -> dict[tuple[int, int, int], float]:
    nodes = parse_state(state)
    totals: dict[tuple[int, int, int], float] = defaultdict(float)
    for profile in profiles:
        for row in parse_profile(profile):
            shape = nodes.get(row["node"])
            if shape is None:
                continue
            key = (int(shape["m"]), int(shape["k"]), int(shape["n"]))
            totals[key] += float(row["avg_ms"]) / len(profiles)
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare paired pointwise profiles by M/K/N shape"
    )
    parser.add_argument("state", type=Path)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    baseline = aggregate(args.state, args.baseline)
    candidate = aggregate(args.state, args.candidate)
    rows = []
    for shape in baseline.keys() | candidate.keys():
        baseline_ms = baseline.get(shape, 0.0)
        candidate_ms = candidate.get(shape, 0.0)
        delta_ms = candidate_ms - baseline_ms
        speedup_pct = (
            100.0 * (baseline_ms - candidate_ms) / baseline_ms
            if baseline_ms
            else 0.0
        )
        rows.append(
            {
                "m": shape[0],
                "k": shape[1],
                "n": shape[2],
                "baseline_ms": f"{baseline_ms:.6f}",
                "candidate_ms": f"{candidate_ms:.6f}",
                "delta_ms": f"{delta_ms:.6f}",
                "speedup_pct": f"{speedup_pct:.6f}",
            }
        )
    rows.sort(key=lambda row: abs(float(row["delta_ms"])), reverse=True)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys() if rows else [])
    if rows:
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    raise SystemExit(main())
