#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PairStage:
    directory: str
    candidate: str
    env_key: str
    env_value: str


PAIR_STAGES = {
    "lmul8_pixels": PairStage(
        "lmul8-pixels", "pixels3",
        "TFLITE_RVV_POINTWISE_F32_LMUL8_PIXELS", "3"
    ),
    "negative_shift": PairStage(
        "negative-shift", "requant_on",
        "TFLITE_RVV_REQUANT_NEGATIVE_SHIFT", "1"
    ),
    "sliding_x": PairStage(
        "sliding-x", "sliding_on",
        "TFLITE_RVV_DEPTHWISE_SLIDING_X", "1"
    ),
    "panel_pack": PairStage(
        "panel-pack", "panel_on",
        "TFLITE_RVV_POINTWISE_F32_PANEL_PACK", "1"
    ),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as input_file:
        return list(csv.DictReader(input_file))


def aggregate_gain(gains: list[float]) -> float:
    ratios = [1.0 - gain / 100.0 for gain in gains]
    if any(ratio <= 0.0 for ratio in ratios):
        raise RuntimeError("Invalid pair gain of 100% or greater")
    return (1.0 - math.exp(sum(math.log(ratio) for ratio in ratios) /
                           len(ratios))) * 100.0


def decide(gain: float, min_model_gain: float, max_p95: float,
           outputs_equal: bool, accept_gain: float) -> tuple[str, str]:
    if not outputs_equal:
        return "REJECT", "output_mismatch"
    if max_p95 > 1.03:
        return "REJECT", "p95_over_avg"
    if min_model_gain < -2.0:
        return "REJECT", "model_regression_over_2pct"
    if gain >= accept_gain:
        return "ACCEPT", "stable_gain"
    if gain > 0.0:
        return "RETEST", "positive_but_below_noise_gate"
    return "REJECT", "non_positive_gain"


def evaluate_pair_stage(name: str, root: Path, spec: PairStage,
                        accept_gain: float) -> dict[str, str] | None:
    path = root / spec.directory / "pairs.csv"
    if not path.exists():
        return None
    rows = [row for row in read_csv(path)
            if row["variant"] == spec.candidate]
    if not rows:
        raise RuntimeError(f"Missing {spec.candidate} rows in {path}")
    gains = [float(row["vs_baseline_pct"]) for row in rows]
    gain = aggregate_gain(gains)
    max_p95 = max(float(row["max_p95_over_avg"]) for row in rows)
    outputs_equal = all(row["all_outputs_equal"] == "yes" for row in rows)
    decision, reason = decide(
        gain, min(gains), max_p95, outputs_equal, accept_gain
    )
    return {
        "stage": name,
        "candidate": spec.candidate,
        "models": str(len(rows)),
        "aggregate_gain_pct": f"{gain:.6f}",
        "min_model_gain_pct": f"{min(gains):.6f}",
        "max_p95_over_avg": f"{max_p95:.6f}",
        "outputs_equal": "yes" if outputs_equal else "no",
        "decision": decision,
        "reason": reason,
        "env": f"{spec.env_key}={spec.env_value}",
    }


def evaluate_center(root: Path, accept_gain: float) -> dict[str, str] | None:
    path = root / "u8-center" / "palindrome.csv"
    if not path.exists():
        return None
    rows = read_csv(path)
    gains = [float(row["center_on_gain_pct"]) for row in rows]
    gain = aggregate_gain(gains)
    max_p95 = max(float(row["max_p95_over_avg"]) for row in rows)
    outputs_equal = all(row["outputs_equal"] == "yes" for row in rows)
    decision, reason = decide(
        gain, min(gains), max_p95, outputs_equal, accept_gain
    )
    return {
        "stage": "u8_center",
        "candidate": "center_on",
        "models": str(len(rows)),
        "aggregate_gain_pct": f"{gain:.6f}",
        "min_model_gain_pct": f"{min(gains):.6f}",
        "max_p95_over_avg": f"{max_p95:.6f}",
        "outputs_equal": "yes" if outputs_equal else "no",
        "decision": decision,
        "reason": reason,
        "env": "TFLITE_RVV_UINT8_CENTER_INPUT=1",
    }


def evaluate_partition(root: Path) -> dict[str, str] | None:
    path = root / "partition" / "pairs.csv"
    if not path.exists():
        return None
    rows = read_csv(path)
    non_baseline = [row for row in rows if row["variant"] != "n_k16"]
    if not non_baseline:
        raise RuntimeError(f"No partition alternatives in {path}")
    best = max(non_baseline, key=lambda row: float(row["vs_baseline_pct"]))
    return {
        "stage": "partition",
        "candidate": best["variant"],
        "models": "1",
        "aggregate_gain_pct": best["vs_baseline_pct"],
        "min_model_gain_pct": best["vs_baseline_pct"],
        "max_p95_over_avg": best["max_p95_over_avg"],
        "outputs_equal": best["all_outputs_equal"],
        "decision": "INFORM",
        "reason": "requires_shape_gate_before_combining",
        "env": "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate isolated A210 candidate palindrome A/B stages"
    )
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--accept-gain-pct", type=float, default=0.5)
    args = parser.parse_args()

    decisions = []
    for name, spec in PAIR_STAGES.items():
        row = evaluate_pair_stage(
            name, args.result_root, spec, args.accept_gain_pct
        )
        if row is not None:
            decisions.append(row)
    center = evaluate_center(args.result_root, args.accept_gain_pct)
    if center is not None:
        decisions.append(center)
    partition = evaluate_partition(args.result_root)
    if partition is not None:
        decisions.append(partition)
    if not decisions:
        raise RuntimeError(f"No completed stages under {args.result_root}")

    decisions.sort(key=lambda row: row["stage"])
    decision_path = args.result_root / "decisions.csv"
    fieldnames = list(decisions[0])
    with decision_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(decisions)

    winners_path = args.result_root / "winners.env"
    winners = [row["env"] for row in decisions
               if row["decision"] == "ACCEPT" and row["env"]]
    winners_path.write_text("".join(f"{winner}\n" for winner in winners))
    for row in decisions:
        print(
            f"DECISION,{row['stage']},candidate={row['candidate']},"
            f"gain_pct={row['aggregate_gain_pct']},"
            f"min_model_gain_pct={row['min_model_gain_pct']},"
            f"p95_over_avg={row['max_p95_over_avg']},"
            f"outputs_equal={row['outputs_equal']},"
            f"decision={row['decision']},reason={row['reason']}"
        )
    print(f"WROTE,{decision_path},rows={len(decisions)}")
    print(f"WROTE,{winners_path},winners={len(winners)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
