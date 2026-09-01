#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Differential test for the RVV elementwise / pooling / quantized-multiply
# kernels against the scalar arithmetic LiteRT's own tail loops perform.
# Every kernel is required to be bit-identical, at VLEN 128, 256 and 512.
set -euo pipefail

ew_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ew_repo_root="$(cd "${ew_script_dir}/.." && pwd)"
ew_cxx="${RVSPOC_RISCV_CXX:-riscv64-linux-gnu-g++}"
ew_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
ew_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
ew_gemmlowp="${RVSPOC_GEMMLOWP_DIR:-${ew_repo_root}/build-host/gemmlowp}"
ew_tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "${ew_tmp_dir}"' EXIT

if [[ ! -d "${ew_gemmlowp}" ]]; then
  echo "Missing gemmlowp headers: ${ew_gemmlowp}" >&2
  echo "Run 'scripts/build_litert_riscv.sh host' first." >&2
  exit 1
fi

ew_status=0
# Both -O2 and -O3 are exercised.  A GCC 13 register-allocation fault in this
# project produced correct results at -O2 and wrong ones at -O3 from identical
# source, so testing only one level is not enough; the shipped build uses -O3.
for ew_opt in -O2 -O3; do
ew_binary="${ew_tmp_dir}/elementwise_test${ew_opt}"
"${ew_cxx}" -std=c++17 "${ew_opt}" -DNDEBUG -march=rv64gcv -mabi=lp64d -no-pie \
  -DTFLITE_RVV_STANDALONE=1 -I"${ew_repo_root}" -I"${ew_gemmlowp}" \
  "${ew_repo_root}/tools/rvv_mock/elementwise_test.cc" \
  "${ew_repo_root}/tflite/kernels/internal/common.cc" \
  -o "${ew_binary}"

for ew_vlen in 128 256 512; do
  ew_output="$("${ew_qemu}" -cpu "rv64,v=true,vlen=${ew_vlen},vext_spec=v1.0" \
    -L "${ew_sysroot}" "${ew_binary}")" || ew_status=1
  echo "opt=${ew_opt},vlen=${ew_vlen},${ew_output}"
  [[ "${ew_output}" == ALL_PASS* ]] || ew_status=1
done
done
exit "${ew_status}"
