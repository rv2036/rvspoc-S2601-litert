#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

import argparse
import csv
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as input_file:
        return list(csv.DictReader(input_file))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare A210 kernel variants from per-variant summary.csv files"
    )
    parser.add_argument("result_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", default="pointwise_tile4")
    args = parser.parse_args()

    variant_rows: dict[str, list[dict[str, str]]] = {}
    for summary_path in sorted(args.result_root.glob("*/summary.csv")):
        variant_rows[summary_path.parent.name] = read_rows(summary_path)
    if args.baseline not in variant_rows:
        raise RuntimeError(f"Missing baseline variant: {args.baseline}")

    baseline = {
        (row["model"], row["threads"]): float(row["avg_us"])
        for row in variant_rows[args.baseline]
    }
    rows = []
    for variant, summaries in variant_rows.items():
        for summary in summaries:
            key = (summary["model"], summary["threads"])
            if key not in baseline:
                raise RuntimeError(f"No baseline row for {key}")
            average = float(summary["avg_us"])
            baseline_average = baseline[key]
            rows.append(
                {
                    "variant": variant,
                    "model": summary["model"],
                    "threads": summary["threads"],
                    "avg_us": summary["avg_us"],
                    "p95_us": summary["p95_us"],
                    "p95_over_avg": summary["p95_over_avg"],
                    "vs_baseline_pct": (
                        f"{(baseline_average - average) / baseline_average * 100:.3f}"
                    ),
                }
            )

    rows.sort(key=lambda row: (row["model"], float(row["avg_us"])))
    fieldnames = [
        "variant",
        "model",
        "threads",
        "avg_us",
        "p95_us",
        "p95_over_avg",
        "vs_baseline_pct",
    ]
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    for model in sorted({row["model"] for row in rows}):
        winner = min(
            (row for row in rows if row["model"] == model),
            key=lambda row: float(row["avg_us"]),
        )
        print(
            f"WINNER,{model},variant={winner['variant']},"
            f"avg_us={winner['avg_us']},vs_baseline_pct={winner['vs_baseline_pct']}"
        )
    print(f"WROTE,{args.output},rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
