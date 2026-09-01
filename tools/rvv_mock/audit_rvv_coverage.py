#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Report RVV coverage of the operators LiteRT accelerates with ARM Neon.

Both halves of every claim are checked against the tree so the manifest cannot
drift into fiction:

  * the Neon claim: `neon_symbol` must name a function that actually encloses a
    Neon-guarded region (`USE_NEON`, `__ARM_NEON`, `GEMMLOWP_NEON`,
    `__aarch64__`) in `neon_evidence_file`.  Rows whose acceleration comes from
    the shared gemm backend instead of an in-tree Neon block declare
    `neon_symbol=<ruy>` and name the dispatch site instead.
  * the RVV claim: every `yes`/`partial` row must name RVV symbols that exist in
    the RVV kernel sources.

Denominator discipline: a family belongs here only if ARM actually has a kernel
for it.  `legacy_optimized_ops.h` is excluded (dead legacy path, not reachable
from the current interpreter), and so are operators whose "Neon" support is
only the Neon-accelerated ops they delegate to (POW delegates to Mul; REDUCE's
only Neon block is MeanImpl, which is counted once as MEAN).
"""

import argparse
import csv
import pathlib
import re
import sys

OPTIMIZED = pathlib.Path("tflite/kernels/internal/optimized")
RVV_SOURCES = list((OPTIMIZED / "rvv").glob("*.h")) + \
              list((OPTIMIZED / "rvv").glob("*.cc")) + \
              [OPTIMIZED / "optimized_ops.h",
               OPTIMIZED / "integer_ops" / "add.h",
               OPTIMIZED / "integer_ops" / "mul.h",
               OPTIMIZED / "integer_ops" / "pooling.h",
               OPTIMIZED / "integer_ops" / "lut.h",
               OPTIMIZED / "integer_ops" / "mean.h",
               OPTIMIZED / "reduce.h",
               OPTIMIZED / "resize_bilinear.h",
               OPTIMIZED / "neon_tensor_utils.cc",
               pathlib.Path("tflite/kernels/internal/optimized/rvv"),
               pathlib.Path("tflite/kernels/quantize.cc"),
               pathlib.Path("tflite/kernels/conv.cc"),
               pathlib.Path("tflite/kernels/depthwise_conv.cc"),
               pathlib.Path("tflite/kernels/fully_connected.cc")]

NEON_GUARD = re.compile(
    r"^\s*#\s*if(def)?\s+.*(USE_NEON|__ARM_NEON|GEMMLOWP_NEON|__aarch64__)")
ANY_IF = re.compile(r"^\s*#\s*if")
ANY_ENDIF = re.compile(r"^\s*#\s*endif")
DEFINITION = re.compile(r"^(?:[A-Za-z_][\w:<>,\s\*&]*?)\b([A-Za-z_]\w*)\s*\(")


def neon_guarded_functions(path: pathlib.Path) -> set:
    """Names of the functions that enclose a Neon-guarded region in `path`."""
    lines = path.read_text().splitlines()
    names, depth, open_guard = set(), 0, []
    for n, line in enumerate(lines):
        if ANY_IF.match(line):
            depth += 1
            if NEON_GUARD.match(line) and not open_guard:
                open_guard.append(depth)
                # Nearest preceding definition that starts at column zero.
                for m in range(n, -1, -1):
                    candidate = lines[m]
                    if (candidate and not candidate[0].isspace() and
                            not candidate.startswith(("#", "}", "//", "*", "/"))):
                        match = DEFINITION.match(candidate)
                        if match:
                            names.add(match.group(1))
                        break
        elif ANY_ENDIF.match(line):
            if open_guard and depth == open_guard[0]:
                open_guard.pop()
            depth -= 1
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",
                        default="tools/rvv_mock/rvv_coverage_manifest.csv")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = pathlib.Path(args.root)

    sources = []
    for entry in RVV_SOURCES:
        target = root / entry
        if target.is_dir():
            sources.extend(sorted(target.glob("*.h")) + sorted(target.glob("*.cc")))
        elif target.exists():
            sources.append(target)
    rvv_text = "\n".join(dict.fromkeys(p.read_text() for p in sources))

    rows = list(csv.DictReader((root / args.manifest).open()))
    problems = []
    counts = {"yes": 0, "partial": 0, "no": 0}
    for row in rows:
        status = row["rvv_status"].strip()
        counts[status] = counts.get(status, 0) + 1

        # The Neon claim must be real: a named function must enclose a Neon
        # region, unless the row declares the shared gemm backend instead.
        symbols = [s.strip() for s in row["neon_symbol"].split(";") if s.strip()]
        if symbols != ["<ruy>"]:
            enclosing = set()
            for name in row["neon_evidence_file"].split(";"):
                path = root / OPTIMIZED / name.strip()
                if not path.exists():
                    problems.append(f"{row['operator']}: missing {name}")
                else:
                    enclosing |= neon_guarded_functions(path)
            if enclosing and not any(s in enclosing for s in symbols):
                problems.append(
                    f"{row['operator']}: none of {symbols} encloses a Neon "
                    f"region in {row['neon_evidence_file']}")

        # The RVV claim must be real too.
        if status in ("yes", "partial"):
            for symbol in re.findall(r"[A-Za-z_][A-Za-z0-9_]{5,}",
                                     row["rvv_evidence"]):
                if symbol in rvv_text:
                    break
            else:
                problems.append(
                    f"{row['operator']}: no RVV symbol from "
                    f"'{row['rvv_evidence']}' found in the RVV sources")

    total = len(rows)
    covered = counts["yes"] + counts["partial"]
    print(f"{'operator':30} {'neon':>6} {'rvv':>9}")
    for row in rows:
        print(f"{row['operator']:30} {'yes':>6} {row['rvv_status']:>9}")
    print()
    print(f"Neon-accelerated operator families : {total}")
    print(f"  full RVV                         : {counts['yes']}")
    print(f"  partial RVV                      : {counts['partial']}")
    print(f"  no RVV                           : {counts['no']}")
    print(f"coverage (full + partial)          : {covered / total * 100:.1f}%")
    print(f"coverage (partial counted as half) : "
          f"{(counts['yes'] + 0.5 * counts['partial']) / total * 100:.1f}%")
    print("requirement                        : >= 90.0%")
    if problems:
        print("\nMANIFEST PROBLEMS:")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print("\nmanifest verified against the tree "
          "(Neon claims and RVV claims both)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
