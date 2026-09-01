#!/usr/bin/env python3
"""Classify an AArch64 encoding histogram into vector and scalar instructions.

The histogram comes from the encdump QEMU plugin; the mnemonics come from
aarch64-linux-gnu-objdump, so classification rests on a real disassembler
rather than a hand-written decoder.  An instruction counts as vector when an
operand names the SIMD register file as a vector (v<n>.<arrangement>) or as a
128-bit register (q<n>).  Scalar FP (s<n>/d<n> operands) is deliberately NOT
counted, to match the RISC-V side where scalar FP mnemonics begin with 'f' and
only RVV mnemonics begin with 'v'.
"""
import re
import sys

VECTOR_OPERAND = re.compile(r"(?<![0-9a-zA-Z_])(?:v[0-9]+\.|q[0-9]+\b)")


def main(dis_path, order_path):
    mnemonics = []
    for line in open(dis_path):
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        mnemonics.append("\t".join(parts[2:]).strip())
    counts = [int(l.split()[1]) for l in open(order_path) if l.strip()]
    if len(mnemonics) != len(counts):
        sys.exit(f"disassembly has {len(mnemonics)} rows, histogram has "
                 f"{len(counts)}; refusing to align them")
    total = vector = 0
    for text, count in zip(mnemonics, counts):
        total += count
        if VECTOR_OPERAND.search(text):
            vector += count
    print(f"total_insns {total}")
    print(f"vector_insns {vector}")
    print(f"scalar_insns {total - vector}")
    print(f"vector_share {100.0 * vector / total:.4f}" if total else "vector_share 0")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
