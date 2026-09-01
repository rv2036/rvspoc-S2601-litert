#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

import argparse
import csv
import hashlib
from pathlib import Path


ARMS = ("center_on_a", "center_off_a", "center_off_b", "center_on_b")


def read_summary(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    return {row["model"]: row for row in rows}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize a UINT8 center-input on/off/off/on A210 run"
    )
    parser.add_argument("result_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    summaries = {
        arm: read_summary(args.result_root / arm / "summary.csv")
        for arm in ARMS
    }
    model_sets = {frozenset(summary) for summary in summaries.values()}
    if len(model_sets) != 1:
        raise RuntimeError("Palindrome arms contain different model sets")

    rows = []
    for model in sorted(next(iter(model_sets))):
        arm_rows = {arm: summaries[arm][model] for arm in ARMS}
        on_mean = sum(
            float(arm_rows[arm]["avg_us"])
            for arm in ("center_on_a", "center_on_b")
        ) / 2.0
        off_mean = sum(
            float(arm_rows[arm]["avg_us"])
            for arm in ("center_off_a", "center_off_b")
        ) / 2.0
        output_paths = {
            arm: args.result_root / arm / "4t" / f"{model}.output.bin"
            for arm in ARMS
        }
        output_hashes = {arm: sha256(path) for arm, path in output_paths.items()}
        outputs_equal = len(set(output_hashes.values())) == 1
        rows.append(
            {
                "model": model,
                "center_on_mean_us": f"{on_mean:.6f}",
                "center_off_mean_us": f"{off_mean:.6f}",
                "center_on_gain_pct": f"{(off_mean - on_mean) / off_mean * 100:.6f}",
                "max_p95_over_avg": f"{max(float(row['p95_over_avg']) for row in arm_rows.values()):.6f}",
                "outputs_equal": "yes" if outputs_equal else "no",
                "output_sha256": next(iter(output_hashes.values())) if outputs_equal else "",
            }
        )

    fieldnames = list(rows[0])
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"PALINDROME,{row['model']},gain_pct={row['center_on_gain_pct']},"
            f"p95_over_avg={row['max_p95_over_avg']},"
            f"outputs_equal={row['outputs_equal']}"
        )
    print(f"WROTE,{args.output},rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
