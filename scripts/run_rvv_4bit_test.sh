#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Differential test for the RVV 4-bit fully-connected kernels against the reference
# implementations they replace.  Integer routines must be bit-identical; the
# float reductions are reassociated by vectorization -- as Neon's are -- and are
# held to a tight relative bound instead.
set -euo pipefail

fb_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fb_repo_root="$(cd "${fb_script_dir}/.." && pwd)"
fb_cxx="${RVSPOC_RISCV_CXX:-riscv64-linux-gnu-g++}"
fb_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
fb_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
fb_gemmlowp="${RVSPOC_GEMMLOWP_DIR:-${fb_repo_root}/build-host/gemmlowp}"
fb_tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "${fb_tmp_dir}"' EXIT

if [[ ! -d "${fb_gemmlowp}" ]]; then
  echo "Missing gemmlowp headers: ${fb_gemmlowp}" >&2
  echo "Run 'scripts/build_litert_riscv.sh host' first." >&2
  exit 1
fi

fb_status=0
# Both -O2 and -O3, for the reason recorded in the other RVV test scripts.
for fb_opt in -O2 -O3; do
fb_binary="${fb_tmp_dir}/fully_connected_4bit_test${fb_opt}"
"${fb_cxx}" -std=c++17 "${fb_opt}" -DNDEBUG -march=rv64gcv -mabi=lp64d -no-pie \
  -DTFLITE_RVV_STANDALONE=1 -I"${fb_repo_root}" -I"${fb_gemmlowp}" \
  "${fb_repo_root}/tools/rvv_mock/fully_connected_4bit_test.cc" \
  "${fb_repo_root}/tflite/kernels/internal/optimized/4bit/fully_connected_reference.cc" \
  "${fb_repo_root}/tflite/kernels/internal/common.cc" \
  -o "${fb_binary}"

for fb_vlen in 128 256 512; do
  fb_output="$("${fb_qemu}" -cpu "rv64,v=true,vlen=${fb_vlen},vext_spec=v1.0" \
    -L "${fb_sysroot}" "${fb_binary}" | tr '\n' ',')" || fb_status=1
  echo "opt=${fb_opt},vlen=${fb_vlen},${fb_output}"
  [[ "${fb_output}" == *ALL_PASS* ]] || fb_status=1
done
done
exit "${fb_status}"
