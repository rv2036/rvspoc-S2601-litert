#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

import argparse
import csv
from pathlib import Path


SUMMARY_MARKER = "Summary by node type"
COLD_OPERATORS = {"ADD", "QUANTIZE", "AVERAGE_POOL_2D"}


def parse_summary(path: Path) -> list[dict[str, str]]:
    text = path.read_text(errors="replace")
    marker_index = text.rfind(SUMMARY_MARKER)
    if marker_index < 0:
        raise RuntimeError(f"No operator summary in {path}")
    lines = text[marker_index:].splitlines()
    header_index = next(
        index for index, line in enumerate(lines) if line.startswith("node type,")
    )
    rows = []
    for values in csv.reader(lines[header_index + 1 :]):
        if len(values) < 4 or not values[0].strip():
            break
        rows.append(
            {
                "operator": values[0].strip(),
                "count": values[1].strip(),
                "avg_ms": values[2].strip(),
                "percent": values[3].strip().removesuffix("%"),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate LiteRT per-op profiles and gate cold-operator work"
    )
    parser.add_argument("profile_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, default=3.0)
    args = parser.parse_args()

    output_rows = []
    for profile_path in sorted(args.profile_root.rglob("*.profile.csv")):
        model = profile_path.name.removesuffix(".profile.csv")
        for summary in parse_summary(profile_path):
            percent = float(summary["percent"])
            is_cold_candidate = summary["operator"] in COLD_OPERATORS
            output_rows.append(
                {
                    "profile": str(profile_path.relative_to(args.profile_root)),
                    "model": model,
                    **summary,
                    "decision": (
                        "OPTIMIZE"
                        if is_cold_candidate and percent >= args.threshold
                        else "DEFER"
                        if is_cold_candidate
                        else "HOT_PATH"
                    ),
                }
            )

    fieldnames = [
        "profile",
        "model",
        "operator",
        "count",
        "avg_ms",
        "percent",
        "decision",
    ]
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    for row in output_rows:
        if row["operator"] in COLD_OPERATORS:
            print(
                f"GATE,{row['model']},{row['operator']},"
                f"percent={row['percent']},decision={row['decision']}"
            )
    print(f"WROTE,{args.output},rows={len(output_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
