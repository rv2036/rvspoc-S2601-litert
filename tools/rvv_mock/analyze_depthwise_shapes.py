#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Join benchmark_model state dumps with depthwise per-node profiles."""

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
OUTPUT_RE = re.compile(r"^\s+\d+ Output Tensors:\[([^]]*)\]")
PROFILE_NODE_RE = re.compile(r":(\d+)$")


def parse_shape(value: str) -> tuple[int, ...]:
    return tuple(int(dimension) for dimension in value.strip("[]").split(","))


def parse_state(path: Path) -> dict[int, dict[str, int]]:
    lines = path.read_text(errors="replace").splitlines()
    tensor_shapes: dict[int, tuple[int, ...]] = {}
    for line in lines:
        match = TENSOR_RE.match(line)
        if match:
            tensor_shapes[int(match.group(1))] = parse_shape(match.group(2))

    nodes: dict[int, dict[str, int]] = {}
    for index, line in enumerate(lines):
        node_match = NODE_RE.match(line)
        if not node_match or node_match.group(2) != "DEPTHWISE_CONV_2D":
            continue
        input_match = INPUT_RE.match(lines[index + 1])
        output_match = OUTPUT_RE.match(lines[index + 2])
        if not input_match or not output_match:
            continue
        inputs = [int(value) for value in input_match.group(1).split(",")]
        outputs = [int(value) for value in output_match.group(1).split(",")]
        if len(inputs) < 2 or not outputs:
            continue
        input_shape = tensor_shapes.get(inputs[0])
        filter_shape = tensor_shapes.get(inputs[1])
        output_shape = tensor_shapes.get(outputs[0])
        if any(shape is None or len(shape) != 4
               for shape in (input_shape, filter_shape, output_shape)):
            continue
        nodes[int(node_match.group(1))] = {
            "input_h": input_shape[1],
            "input_w": input_shape[2],
            "output_h": output_shape[1],
            "output_w": output_shape[2],
            "channels": input_shape[3],
            "filter_h": filter_shape[1],
            "filter_w": filter_shape[2],
        }
    return nodes


def parse_profile(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(errors="replace").splitlines()
    regular_start = next(
        index for index, line in enumerate(lines)
        if line.startswith("Operator-wise Profiling Info for Regular")
    )
    run_order = next(
        index for index in range(regular_start, len(lines))
        if "Run Order" in lines[index]
    )
    top_start = next(
        index for index in range(run_order + 1, len(lines))
        if "Top by Computation Time" in lines[index]
    )
    rows = []
    for values in csv.reader(lines[run_order + 2:top_start - 1]):
        if len(values) < 8 or values[0].strip() != "DEPTHWISE_CONV_2D":
            continue
        name = values[7].strip()
        node_match = PROFILE_NODE_RE.search(name)
        if node_match:
            rows.append({
                "node": int(node_match.group(1)),
                "avg_ms": float(values[2]),
                "name": name,
            })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Map depthwise profile times to input/output/filter shapes"
    )
    parser.add_argument("state", type=Path)
    parser.add_argument("profiles", type=Path, nargs="+")
    args = parser.parse_args()

    nodes = parse_state(args.state)
    fieldnames = [
        "profile", "node", "input_h", "input_w", "output_h", "output_w",
        "channels", "filter_h", "filter_w", "avg_ms", "name",
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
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
