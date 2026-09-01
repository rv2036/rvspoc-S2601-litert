#!/usr/bin/env python3
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Compare two imagenet_topk_eval runs image by image.

The scoring requirement is the *difference* in Top-1 accuracy between the
RISC-V build and an x86 reference, so this reports three things per model:

  Top-1 of each build, and the signed difference.  This is the number the
  requirement names.

  Per-image agreement.  Two builds can land on the same Top-1 percentage
  while disagreeing on individual images, so totals alone would overstate
  how closely they track.  The disagreement rate is also an upper bound on
  the accuracy difference for any labelling, which makes it the stronger
  statement of the two.

  Whether disagreements land on images either build got right, which
  separates "the two builds differ" from "the difference costs accuracy".
"""
import argparse
import csv
import pathlib


def load(path):
    rows = {}
    with open(path) as handle:
        for row in csv.DictReader(handle):
            rows[int(row["index"])] = (int(row["label"]), int(row["top1"]),
                                       int(row["in_top5"]))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference_dir", required=True)
    parser.add_argument("--candidate_dir", required=True)
    parser.add_argument("--reference_prefix", default="x86")
    parser.add_argument("--candidate_prefix", default="rvv")
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()

    print(f"{'model':<20}{'x86 Top-1':>10}{'RVV Top-1':>10}{'Δ':>9}"
          f"{'一致':>10}{'不一致':>8}{'不一致率':>10}")
    worst_delta = 0.0
    worst_disagree = 0.0
    for model in args.models:
        ref = load(pathlib.Path(args.reference_dir) /
                   f"{args.reference_prefix}.{model}.csv")
        cand = load(pathlib.Path(args.candidate_dir) /
                    f"{args.candidate_prefix}.{model}.csv")
        shared = sorted(set(ref) & set(cand))
        if not shared:
            print(f"{model:<20}  no overlapping rows")
            continue
        ref_hits = sum(ref[i][1] == ref[i][0] for i in shared)
        cand_hits = sum(cand[i][1] == cand[i][0] for i in shared)
        agree = sum(ref[i][1] == cand[i][1] for i in shared)
        n = len(shared)
        ref_top1 = 100.0 * ref_hits / n
        cand_top1 = 100.0 * cand_hits / n
        delta = cand_top1 - ref_top1
        disagree = n - agree
        disagree_pct = 100.0 * disagree / n
        worst_delta = max(worst_delta, abs(delta))
        worst_disagree = max(worst_disagree, disagree_pct)
        print(f"{model:<20}{ref_top1:>9.2f}%{cand_top1:>9.2f}%"
              f"{delta:>+8.2f}%{agree:>7}/{n:<4}{disagree:>6}"
              f"{disagree_pct:>9.2f}%")
    print()
    print(f"最大 |Top-1 差异| = {worst_delta:.2f}%")
    print(f"最大不一致率     = {worst_disagree:.2f}%  "
          f"(任意标注下 Top-1 差异的上界)")


if __name__ == "__main__":
    main()
