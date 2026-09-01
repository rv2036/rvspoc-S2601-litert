#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Differential test for the RVV int16 fixed-point
# kernels against the scalar arithmetic LiteRT's own tail loops perform.
# Every kernel is required to be bit-identical, at VLEN 128, 256 and 512.
set -euo pipefail

fp_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fp_repo_root="$(cd "${fp_script_dir}/.." && pwd)"
fp_cxx="${RVSPOC_RISCV_CXX:-riscv64-linux-gnu-g++}"
fp_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
fp_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
fp_gemmlowp="${RVSPOC_GEMMLOWP_DIR:-${fp_repo_root}/build-host/gemmlowp}"
fp_tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "${fp_tmp_dir}"' EXIT

if [[ ! -d "${fp_gemmlowp}" ]]; then
  echo "Missing gemmlowp headers: ${fp_gemmlowp}" >&2
  echo "Run 'scripts/build_litert_riscv.sh host' first." >&2
  exit 1
fi

fp_status=0
# Both -O2 and -O3 are exercised.  A GCC 13 register-allocation fault in this
# project produced correct results at -O2 and wrong ones at -O3 from identical
# source, so testing only one level is not enough; the shipped build uses -O3.
for fp_opt in -O2 -O3; do
fp_binary="${fp_tmp_dir}/fixedpoint_test${fp_opt}"
"${fp_cxx}" -std=c++17 "${fp_opt}" -DNDEBUG -march=rv64gcv -mabi=lp64d -no-pie \
  -DTFLITE_RVV_STANDALONE=1 -I"${fp_repo_root}" -I"${fp_gemmlowp}" \
  "${fp_repo_root}/tools/rvv_mock/fixedpoint_test.cc" \
  "${fp_repo_root}/tflite/kernels/internal/common.cc" \
  -o "${fp_binary}"

for fp_vlen in 128 256 512; do
  fp_output="$("${fp_qemu}" -cpu "rv64,v=true,vlen=${fp_vlen},vext_spec=v1.0" \
    -L "${fp_sysroot}" "${fp_binary}")" || fp_status=1
  echo "opt=${fp_opt},vlen=${fp_vlen},${fp_output}"
  [[ "${fp_output}" == ALL_PASS* ]] || fp_status=1
done
done
exit "${fp_status}"
