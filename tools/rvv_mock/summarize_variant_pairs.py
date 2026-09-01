#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

import argparse
import csv
import hashlib
from pathlib import Path


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as input_file:
        return {row["model"]: row for row in csv.DictReader(input_file)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize forward/reverse A210 variant pairs"
    )
    parser.add_argument("result_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--threads", default="4")
    args = parser.parse_args()

    arm_dirs = sorted(
        path for path in args.result_root.iterdir()
        if path.is_dir() and path.name.endswith(("_a", "_b"))
    )
    variants = sorted({path.name[:-2] for path in arm_dirs})
    if args.baseline not in variants:
        raise RuntimeError(f"Missing baseline pair: {args.baseline}")
    for variant in variants:
        for suffix in ("a", "b"):
            if not (args.result_root / f"{variant}_{suffix}").is_dir():
                raise RuntimeError(f"Missing arm: {variant}_{suffix}")

    summaries = {
        arm.name: read_rows(arm / "summary.csv") for arm in arm_dirs
    }
    model_sets = {frozenset(rows) for rows in summaries.values()}
    if len(model_sets) != 1:
        raise RuntimeError("Variant arms contain different model sets")
    models = sorted(next(iter(model_sets)))

    pair_means: dict[tuple[str, str], float] = {}
    for variant in variants:
        for model in models:
            pair_means[(variant, model)] = sum(
                float(summaries[f"{variant}_{suffix}"][model]["avg_us"])
                for suffix in ("a", "b")
            ) / 2.0

    rows = []
    for model in models:
        output_hashes = []
        for arm in summaries:
            output_hashes.append(
                sha256(
                    args.result_root / arm / f"{args.threads}t" /
                    f"{model}.output.bin"
                )
            )
        all_outputs_equal = len(set(output_hashes)) == 1
        baseline_mean = pair_means[(args.baseline, model)]
        for variant in variants:
            pair_mean = pair_means[(variant, model)]
            arm_rows = [
                summaries[f"{variant}_{suffix}"][model]
                for suffix in ("a", "b")
            ]
            rows.append(
                {
                    "model": model,
                    "variant": variant,
                    "pair_mean_us": f"{pair_mean:.6f}",
                    "vs_baseline_pct": f"{(baseline_mean - pair_mean) / baseline_mean * 100:.6f}",
                    "max_p95_over_avg": f"{max(float(row['p95_over_avg']) for row in arm_rows):.6f}",
                    "all_outputs_equal": "yes" if all_outputs_equal else "no",
                    "output_sha256": output_hashes[0] if all_outputs_equal else "",
                }
            )

    fieldnames = list(rows[0])
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"PAIR,{row['model']},variant={row['variant']},"
            f"vs_baseline_pct={row['vs_baseline_pct']},"
            f"p95_over_avg={row['max_p95_over_avg']},"
            f"outputs_equal={row['all_outputs_equal']}"
        )
    print(f"WROTE,{args.output},rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
