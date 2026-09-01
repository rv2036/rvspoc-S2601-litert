#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Summarize RISC-V output against the x86 reference for one model run.

Reports the deviation, the Top-1/Top-5 agreement, and — crucially — the x86
Top-1 margin.  A quantized model fed synthetic noise routinely has a top-2
margin of one quantization level, and then a 1-2 LSB deviation reorders the
argmax without saying anything about real accuracy.  The margin is printed so
a Top-1 disagreement can be read in that context instead of at face value.
"""
import argparse
import pathlib
import struct
import sys


def load(path: pathlib.Path, dtype: str):
    raw = path.read_bytes()
    if dtype == "f32":
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    if dtype == "u8":
        return list(raw)
    if dtype == "i8":
        return [v - 256 if v > 127 else v for v in raw]
    raise ValueError(dtype)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dtype", choices=["f32", "u8", "i8"])
    parser.add_argument("reference", type=pathlib.Path)
    parser.add_argument("actual", type=pathlib.Path)
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    ref = load(args.reference, args.dtype)
    act = load(args.actual, args.dtype)
    if len(ref) != len(act):
        print(f"SIZE_MISMATCH,{args.label}")
        return 1

    deviations = [abs(a - b) for a, b in zip(ref, act)]
    max_dev = max(deviations)
    mean_dev = sum(deviations) / len(deviations)
    order_ref = sorted(range(len(ref)), key=lambda i: -ref[i])
    order_act = sorted(range(len(act)), key=lambda i: -act[i])
    top1_same = order_ref[0] == order_act[0]
    top5_overlap = len(set(order_ref[:5]) & set(order_act[:5]))
    margin = ref[order_ref[0]] - ref[order_ref[1]]

    print(f"{args.label},max_dev={max_dev:g},mean_dev={mean_dev:g},"
          f"top1_same={'yes' if top1_same else 'NO'},"
          f"top5_overlap={top5_overlap}/5,"
          f"x86_top1_margin={margin:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
