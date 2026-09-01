#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

import argparse
import array
import math
from pathlib import Path


def read_values(path: Path, dtype: str):
    if dtype == "f32":
        values = array.array("f")
        with path.open("rb") as input_file:
            values.fromfile(input_file, path.stat().st_size // values.itemsize)
        return values
    if dtype == "i8":
        values = array.array("b")
        with path.open("rb") as input_file:
            values.fromfile(input_file, path.stat().st_size)
        return values
    return path.read_bytes()


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare LiteRT output tensors")
    parser.add_argument("dtype", choices=("f32", "i8", "u8"))
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--max-error", type=float)
    args = parser.parse_args()

    reference = read_values(args.reference, args.dtype)
    actual = read_values(args.actual, args.dtype)
    if len(reference) != len(actual):
        print(f"FAIL,size,reference={len(reference)},actual={len(actual)}")
        return 1

    errors = [abs(float(expected) - float(observed))
              for expected, observed in zip(reference, actual)]
    max_error = max(errors, default=0.0)
    mean_error = sum(errors) / len(errors) if errors else 0.0
    different = sum(error != 0 for error in errors)
    reference_top1 = max(range(len(reference)), key=reference.__getitem__)
    actual_top1 = max(range(len(actual)), key=actual.__getitem__)
    threshold = args.max_error
    if threshold is None:
        threshold = 1.0e-5 if args.dtype == "f32" else 3.0
    passed = max_error <= threshold and reference_top1 == actual_top1
    print(
        f"{'PASS' if passed else 'FAIL'},dtype={args.dtype},count={len(errors)},"
        f"different={different},max_error={max_error},mean_error={mean_error},"
        f"reference_top1={reference_top1},actual_top1={actual_top1},"
        f"threshold={threshold}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
