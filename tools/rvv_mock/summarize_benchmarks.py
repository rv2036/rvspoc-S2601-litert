#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

import argparse
import csv
import re
from pathlib import Path


TIMING_RE = re.compile(
    r"count=(?P<count>\d+).*?avg=(?P<avg>[0-9.eE+-]+)"
    r".*?std=(?P<std>[0-9.eE+-]+).*?median=(?P<p50>[0-9.eE+-]+)"
    r".*?p95=(?P<p95>[0-9.eE+-]+)"
)
INIT_RE = re.compile(r"Inference timings in us: Init: (?P<init>[0-9.eE+-]+)")
MEMORY_RE = re.compile(
    r"Memory footprint delta.*?init=(?P<init>[0-9.eE+-]+)"
    r" overall=(?P<overall>[0-9.eE+-]+)"
)

# Best comparable latency reported by public PR #2 on SpacemiT K3 (VLEN=256).
# MobileNet V1 UINT8 is deliberately compared against the faster public INT8
# row, making the quantized victory condition stricter than like-for-like.
PUBLIC_BEST_US = {
    ("mobilenet_v1_fp32", "1"): 204_000.0,
    ("mobilenet_v1_fp32", "4"): 53_000.0,
    ("mobilenet_v1_fp32", "8"): 37_000.0,
    ("mobilenet_v1_u8", "1"): 238_000.0,
    ("mobilenet_v1_u8", "4"): 67_000.0,
    ("mobilenet_v1_u8", "8"): 40_000.0,
    ("mobilenet_v2_fp32", "1"): 168_000.0,
    ("mobilenet_v2_fp32", "4"): 45_000.0,
    ("mobilenet_v2_fp32", "8"): 29_000.0,
    ("mobilenet_v2_u8", "1"): 243_000.0,
    ("mobilenet_v2_u8", "4"): 70_000.0,
    ("mobilenet_v2_u8", "8"): 47_000.0,
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize benchmark_model logs into an A210 result CSV"
    )
    parser.add_argument("result_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    rows = []
    for log_path in sorted(args.result_root.glob("*t/*.log")):
        text = log_path.read_text(errors="replace")
        timing_matches = list(TIMING_RE.finditer(text))
        init_match = INIT_RE.search(text)
        memory_match = MEMORY_RE.search(text)
        if not timing_matches:
            raise RuntimeError(f"No multi-run timing summary in {log_path}")
        timing = timing_matches[-1].groupdict()
        avg_us = float(timing["avg"])
        p95_us = float(timing["p95"])
        model = log_path.stem
        threads = log_path.parent.name.removesuffix("t")
        public_best_us = PUBLIC_BEST_US.get((model, threads))
        rows.append(
            {
                "model": model,
                "threads": threads,
                "runs": timing["count"],
                "avg_us": timing["avg"],
                "p50_us": timing["p50"],
                "p95_us": timing["p95"],
                "std_us": timing["std"],
                "p95_over_avg": f"{p95_us / avg_us:.6f}",
                "throughput_fps": f"{1_000_000.0 / avg_us:.6f}",
                "init_us": init_match.group("init") if init_match else "",
                "memory_init_mb": (
                    memory_match.group("init") if memory_match else ""
                ),
                "memory_overall_mb": (
                    memory_match.group("overall") if memory_match else ""
                ),
                "public_best_us": (
                    f"{public_best_us:.0f}" if public_best_us else ""
                ),
                "beats_public_best": (
                    "yes" if public_best_us and avg_us < public_best_us
                    else "no" if public_best_us else "n/a"
                ),
                "lead_over_public_pct": (
                    f"{(public_best_us - avg_us) / public_best_us * 100:.3f}"
                    if public_best_us else ""
                ),
            }
        )

    fieldnames = [
        "model",
        "threads",
        "runs",
        "avg_us",
        "p50_us",
        "p95_us",
        "std_us",
        "p95_over_avg",
        "throughput_fps",
        "init_us",
        "memory_init_mb",
        "memory_overall_mb",
        "public_best_us",
        "beats_public_best",
        "lead_over_public_pct",
    ]
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"WROTE,{args.output},rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
