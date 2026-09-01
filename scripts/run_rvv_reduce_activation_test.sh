#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Differential test for the RVV lookup-table, mean and softmax
# kernels against the scalar arithmetic LiteRT's own tail loops perform.
# Every kernel is required to be bit-identical, at VLEN 128, 256 and 512.
set -euo pipefail

ra_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ra_repo_root="$(cd "${ra_script_dir}/.." && pwd)"
ra_cxx="${RVSPOC_RISCV_CXX:-riscv64-linux-gnu-g++}"
ra_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
ra_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
ra_gemmlowp="${RVSPOC_GEMMLOWP_DIR:-${ra_repo_root}/build-host/gemmlowp}"
ra_tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "${ra_tmp_dir}"' EXIT

if [[ ! -d "${ra_gemmlowp}" ]]; then
  echo "Missing gemmlowp headers: ${ra_gemmlowp}" >&2
  echo "Run 'scripts/build_litert_riscv.sh host' first." >&2
  exit 1
fi

ra_status=0
# Both -O2 and -O3 are exercised.  A GCC 13 register-allocation fault in this
# project produced correct results at -O2 and wrong ones at -O3 from identical
# source, so testing only one level is not enough; the shipped build uses -O3.
for ra_opt in -O2 -O3; do
ra_binary="${ra_tmp_dir}/reduce_activation_test${ra_opt}"
"${ra_cxx}" -std=c++17 "${ra_opt}" -DNDEBUG -march=rv64gcv -mabi=lp64d -no-pie \
  -DTFLITE_RVV_STANDALONE=1 -I"${ra_repo_root}" -I"${ra_gemmlowp}" \
  "${ra_repo_root}/tools/rvv_mock/reduce_activation_test.cc" \
  "${ra_repo_root}/tflite/kernels/internal/common.cc" \
  -o "${ra_binary}"

for ra_vlen in 128 256 512; do
  ra_output="$("${ra_qemu}" -cpu "rv64,v=true,vlen=${ra_vlen},vext_spec=v1.0" \
    -L "${ra_sysroot}" "${ra_binary}")" || ra_status=1
  echo "opt=${ra_opt},vlen=${ra_vlen},${ra_output}"
  [[ "${ra_output}" == ALL_PASS* ]] || ra_status=1
done
done
exit "${ra_status}"
