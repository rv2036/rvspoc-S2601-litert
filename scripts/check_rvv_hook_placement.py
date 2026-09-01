#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Verify every RVV hook sits inside the function it is meant to accelerate.

A hook that lands in a neighbouring function can still compile when the two
share parameter names, and it then silently computes the wrong operator.  That
happened once in this project (a Mul hook landed inside AddElementwise), so
placement is checked mechanically rather than by eye.
"""
import pathlib
import re
import sys

FILES = [
    "tflite/kernels/internal/optimized/optimized_ops.h",
    "tflite/kernels/internal/optimized/integer_ops/mul.h",
    "tflite/kernels/internal/optimized/integer_ops/pooling.h",
    "tflite/kernels/internal/optimized/integer_ops/add.h",
    "tflite/kernels/internal/optimized/integer_ops/lut.h",
    "tflite/kernels/internal/optimized/integer_ops/mean.h",
    "tflite/kernels/internal/optimized/reduce.h",
    "tflite/kernels/internal/optimized/resize_bilinear.h",
    "tflite/kernels/internal/optimized/integer_ops/depthwise_conv.h",
    "tflite/kernels/internal/optimized/integer_ops/depthwise_conv_hybrid.h",
]
# hook symbol fragment -> fragment required in the enclosing function signature
EXPECT = {
    "MulElementwiseF32": "MulElementwise",
    "MulScalarBroadcastF32": "MulSimpleBroadcast",
    "MulElementwiseQuantized": "MulElementwise",
    "MaximumElementwiseInt8": "MaximumElementwise",
    "MinimumElementwiseInt8": "MinimumElementwise",
    "MaximumScalarBroadcastInt8": "MaximumScalarBroadcast",
    "MinimumScalarBroadcastInt8": "MinimumScalarBroadcast",
    "DequantizeRvv": "Dequantize",
    "HardSwishF32": "HardSwish",
    "PReluElementWiseF32": "PReluElementWise",
    "PReluScalarBroadcastF32": "PReluScalarBroadcast",
    "ArgMaxVectorF32Rvv": "ArgMaxVector",
    "ArgMinVectorF32Rvv": "ArgMinVector",
    "ArgMaxVectorInt8Rvv": "ArgMaxVector",
    "ArgMinVectorInt8Rvv": "ArgMinVector",
    "MaxPoolAccumulateInt8": "MaxPool",
    "ClampStoreInt8": "MaxPool",
    "AveragePoolAccumulateInt8": "AveragePool",
    "AveragePoolFinalizeInt8": "AveragePool",
    "LookupTableRvv": "LookupTable",
    "MeanImplRvv": "MeanImpl",
    "SoftmaxRowRvv": "Softmax",
    "LogisticInt16Rvv": "Logistic",
    "TanhInt16Rvv": "Tanh",
    "Activation16bitPrecisionRvv": "16bitPrecision",
    "LstmCellInt16Rvv": "LstmCell",
    "ShuffledFullyConnectedWorkerImplRvv": "ShuffledFullyConnectedWorkerImpl",
    "ResizeBilinearAccumulateRvv": "ResizeBilinearKernel",
    "ResizeBilinearKernel2x2Rvv": "ResizeBilinearKernel2x2",
    "DepthwiseHybridAccumPixelRvv": "QuantizedDepthwiseConvAccumRowGeneric",
    "DepthwiseHybridStoreRvv": "DoDepthwiseConvHybridGeneral",
}


def main() -> int:
    problems = []
    checked = 0
    for name in FILES:
        path = pathlib.Path(name)
        if not path.exists():
            problems.append(f"missing file {name}")
            continue
        lines = path.read_text().split("\n")
        for index, line in enumerate(lines):
            for symbol, expected in EXPECT.items():
                if f"rvv::{symbol}" not in line:
                    continue
                enclosing = None
                for back in range(index, -1, -1):
                    if re.match(r"^(inline|template|static)?\s*\w[\w:<>* ]*\w\(",
                                lines[back]) and not lines[back].startswith(" "):
                        enclosing = lines[back]
                        break
                checked += 1
                if enclosing is None or expected not in enclosing:
                    problems.append(
                        f"{name}:{index + 1}: rvv::{symbol} expected inside "
                        f"{expected}(), found in {(enclosing or '?').strip()[:70]}")
    print(f"checked {checked} RVV hook call sites")
    for problem in problems:
        print(f"  BAD  {problem}")
    if problems:
        return 1
    print("all RVV hooks are inside their intended functions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
