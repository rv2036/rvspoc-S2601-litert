#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

import argparse
import csv
import hashlib
import math
from pathlib import Path


LOCKED_OUTPUTS = {
    "mobilenet_v1_fp32":
        "10c40dc116d736e29f64be62559be9ce6cc5e721da37b462074c9eeb33c1553c",
    "mobilenet_v1_u8":
        "170913161a731d2aa80b8856366a2f2b34857879572bf14ee8d4ca90ac22eb76",
    "mobilenet_v2_fp32":
        "219647be6fe9800f5d70cc365ced76863c940a8e2da6668fab0419af69fa97e9",
    "mobilenet_v2_u8":
        "78391a20e0347a888009858424d941ea77ba6ba7a60ea55ab7c2565a6c4ce690",
    "efficientnet_lite0_fp32":
        "21d3b11fee0d2f4f6253e48d621ea58ef19bcec727c82dcb8da99af88f38dcce",
    "efficientnet_lite0_int8":
        "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometric_mean_us(rows: dict[str, dict[str, str]]) -> float:
    values = [float(rows[model]["avg_us"]) for model in LOCKED_OUTPUTS]
    return math.exp(sum(math.log(value) for value in values) / len(values))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a six-model A210 final candidate"
    )
    parser.add_argument("summary", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--stability-limit", type=float, default=1.03)
    parser.add_argument("--baseline-summary", type=Path)
    args = parser.parse_args()

    with args.summary.open(newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    by_model = {row["model"]: row for row in rows}
    missing = sorted(set(LOCKED_OUTPUTS) - set(by_model))
    extra = sorted(set(by_model) - set(LOCKED_OUTPUTS))
    if missing or extra:
        raise RuntimeError(f"Model set mismatch: missing={missing}, extra={extra}")

    geo_us = geometric_mean_us(by_model)
    max_p95 = max(float(by_model[model]["p95_over_avg"])
                  for model in LOCKED_OUTPUTS)
    mismatches = []
    for model, expected in LOCKED_OUTPUTS.items():
        output_path = args.output_dir / f"{model}.output.bin"
        if not output_path.exists():
            mismatches.append(f"{model}:missing")
            continue
        actual = sha256(output_path)
        if actual != expected:
            mismatches.append(f"{model}:{actual}")

    correctness = not mismatches
    stable = max_p95 <= args.stability_limit
    stage_34 = correctness and stable and geo_us <= 34_000.0
    stage_32 = correctness and stable and geo_us <= 32_000.0
    comparison = ""
    if args.baseline_summary is not None:
        with args.baseline_summary.open(newline="") as baseline_file:
            baseline_rows = {
                row["model"]: row for row in csv.DictReader(baseline_file)
            }
        if set(baseline_rows) != set(LOCKED_OUTPUTS):
            raise RuntimeError("Baseline summary model set mismatch")
        baseline_geo_us = geometric_mean_us(baseline_rows)
        gain_pct = (baseline_geo_us - geo_us) / baseline_geo_us * 100.0
        comparison = (
            f",baseline_geo_ms={baseline_geo_us / 1000.0:.6f},"
            f"vs_baseline_pct={gain_pct:.6f}"
        )
    print(
        f"FINAL,geo_ms={geo_us / 1000.0:.6f},"
        f"max_p95_over_avg={max_p95:.6f},"
        f"outputs_exact={'yes' if correctness else 'no'},"
        f"stage34={'PASS' if stage_34 else 'MISS'},"
        f"stage32={'PASS' if stage_32 else 'MISS'}{comparison}"
    )
    if mismatches:
        print("MISMATCH," + ",".join(mismatches))
    if not correctness or not stable:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
