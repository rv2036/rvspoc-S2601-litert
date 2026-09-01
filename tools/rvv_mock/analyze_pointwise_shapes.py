#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Join benchmark_model state dumps with per-op profiles for 1x1 tuning."""

import argparse
import csv
import re
import signal
import sys
from pathlib import Path


TENSOR_RE = re.compile(
    r"^Tensor\s+(\d+)\s+.*?\s(\[[0-9, -]+\])\s+\[[0-9, )-]+$"
)
NODE_RE = re.compile(
    r"^Node\s+(\d+)\s+Operator Builtin Code\s+\d+\s+(\S+)\s"
)
INPUT_RE = re.compile(r"^\s+\d+ Input Tensors:\[([^]]*)\]")
PROFILE_NODE_RE = re.compile(r":(\d+)$")


def parse_shape(value: str) -> tuple[int, ...]:
    return tuple(int(dimension) for dimension in value.strip("[]").split(","))


def parse_state(path: Path) -> dict[int, dict[str, object]]:
    lines = path.read_text(errors="replace").splitlines()
    tensor_shapes: dict[int, tuple[int, ...]] = {}
    for line in lines:
        match = TENSOR_RE.match(line)
        if match:
            tensor_shapes[int(match.group(1))] = parse_shape(match.group(2))

    nodes: dict[int, dict[str, object]] = {}
    for index, line in enumerate(lines):
        node_match = NODE_RE.match(line)
        if not node_match or node_match.group(2) != "CONV_2D":
            continue
        input_match = INPUT_RE.match(lines[index + 1])
        if not input_match:
            continue
        inputs = [int(value) for value in input_match.group(1).split(",")]
        if len(inputs) < 2:
            continue
        input_shape = tensor_shapes.get(inputs[0])
        filter_shape = tensor_shapes.get(inputs[1])
        if (
            input_shape is None
            or filter_shape is None
            or len(input_shape) != 4
            or len(filter_shape) != 4
            or filter_shape[1:3] != (1, 1)
        ):
            continue
        nodes[int(node_match.group(1))] = {
            "m": input_shape[0] * input_shape[1] * input_shape[2],
            "k": filter_shape[3],
            "n": filter_shape[0],
        }
    return nodes


def parse_profile(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(errors="replace").splitlines()
    regular_start = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("Operator-wise Profiling Info for Regular")
    )
    run_order = next(
        index
        for index in range(regular_start, len(lines))
        if "Run Order" in lines[index]
    )
    top_start = next(
        index
        for index in range(run_order + 1, len(lines))
        if "Top by Computation Time" in lines[index]
    )
    rows = []
    for values in csv.reader(lines[run_order + 2 : top_start - 1]):
        if len(values) < 8 or values[0].strip() != "CONV_2D":
            continue
        name = values[7].strip()
        node_match = PROFILE_NODE_RE.search(name)
        if node_match:
            rows.append(
                {
                    "node": int(node_match.group(1)),
                    "avg_ms": float(values[2]),
                    "name": name,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Map 1x1 CONV_2D profile times to M/K/N shapes"
    )
    parser.add_argument("state", type=Path)
    parser.add_argument("profiles", type=Path, nargs="+")
    args = parser.parse_args()

    nodes = parse_state(args.state)
    writer = csv.DictWriter(
        sys.stdout,
        fieldnames=["profile", "node", "m", "k", "n", "avg_ms", "name"],
    )
    writer.writeheader()
    for profile in args.profiles:
        for row in parse_profile(profile):
            shape = nodes.get(row["node"])
            if shape is not None:
                writer.writerow({"profile": profile.name, **row, **shape})
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    raise SystemExit(main())
