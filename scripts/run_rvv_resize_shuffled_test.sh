#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Differential test for the RVV bilinear-resize and shuffled fully-connected
# kernels against the scalar arithmetic LiteRT's own tail loops perform.
# Every kernel is required to be bit-identical, at VLEN 128, 256 and 512.
set -euo pipefail

rs_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rs_repo_root="$(cd "${rs_script_dir}/.." && pwd)"
rs_cxx="${RVSPOC_RISCV_CXX:-riscv64-linux-gnu-g++}"
rs_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
rs_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
rs_gemmlowp="${RVSPOC_GEMMLOWP_DIR:-${rs_repo_root}/build-host/gemmlowp}"
rs_tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "${rs_tmp_dir}"' EXIT

if [[ ! -d "${rs_gemmlowp}" ]]; then
  echo "Missing gemmlowp headers: ${rs_gemmlowp}" >&2
  echo "Run 'scripts/build_litert_riscv.sh host' first." >&2
  exit 1
fi

rs_status=0
# Both -O2 and -O3 are exercised.  A GCC 13 register-allocation fault in this
# project produced correct results at -O2 and wrong ones at -O3 from identical
# source, so testing only one level is not enough; the shipped build uses -O3.
for rs_opt in -O2 -O3; do
rs_binary="${rs_tmp_dir}/resize_shuffled_test${rs_opt}"
"${rs_cxx}" -std=c++17 "${rs_opt}" -DNDEBUG -march=rv64gcv -mabi=lp64d -no-pie \
  -DTFLITE_RVV_STANDALONE=1 -I"${rs_repo_root}" -I"${rs_gemmlowp}" \
  "${rs_repo_root}/tools/rvv_mock/resize_shuffled_test.cc" \
  "${rs_repo_root}/tflite/kernels/internal/common.cc" \
  -o "${rs_binary}"

for rs_vlen in 128 256 512; do
  rs_output="$("${rs_qemu}" -cpu "rv64,v=true,vlen=${rs_vlen},vext_spec=v1.0" \
    -L "${rs_sysroot}" "${rs_binary}")" || rs_status=1
  echo "opt=${rs_opt},vlen=${rs_vlen},${rs_output}"
  [[ "${rs_output}" == ALL_PASS* ]] || rs_status=1
done
done
exit "${rs_status}"
