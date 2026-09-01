#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Differential test for the RVV tensor_utils routines against the portable
# implementations they replace.  Integer routines must be bit-identical; the
# float reductions are reassociated by vectorization -- as Neon's are -- and are
# held to a tight relative bound instead.
set -euo pipefail

tu_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tu_repo_root="$(cd "${tu_script_dir}/.." && pwd)"
tu_cxx="${RVSPOC_RISCV_CXX:-riscv64-linux-gnu-g++}"
tu_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
tu_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
tu_gemmlowp="${RVSPOC_GEMMLOWP_DIR:-${tu_repo_root}/build-host/gemmlowp}"
tu_tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "${tu_tmp_dir}"' EXIT

if [[ ! -d "${tu_gemmlowp}" ]]; then
  echo "Missing gemmlowp headers: ${tu_gemmlowp}" >&2
  echo "Run 'scripts/build_litert_riscv.sh host' first." >&2
  exit 1
fi

tu_status=0
# Both -O2 and -O3, for the reason recorded in the other RVV test scripts.
for tu_opt in -O2 -O3; do
tu_binary="${tu_tmp_dir}/tensor_utils_test${tu_opt}"
"${tu_cxx}" -std=c++17 "${tu_opt}" -DNDEBUG -march=rv64gcv -mabi=lp64d -no-pie \
  -DTFLITE_RVV_STANDALONE=1 -I"${tu_repo_root}" -I"${tu_gemmlowp}" \
  "${tu_repo_root}/tools/rvv_mock/tensor_utils_test.cc" \
  "${tu_repo_root}/tflite/kernels/internal/optimized/rvv/rvv_tensor_utils.cc" \
  "${tu_repo_root}/tflite/kernels/internal/reference/portable_tensor_utils.cc" \
  "${tu_repo_root}/tflite/kernels/internal/common.cc" \
  -o "${tu_binary}"

for tu_vlen in 128 256 512; do
  tu_output="$("${tu_qemu}" -cpu "rv64,v=true,vlen=${tu_vlen},vext_spec=v1.0" \
    -L "${tu_sysroot}" "${tu_binary}" | tr '\n' ',')" || tu_status=1
  echo "opt=${tu_opt},vlen=${tu_vlen},${tu_output}"
  [[ "${tu_output}" == *ALL_PASS* ]] || tu_status=1
done
done
exit "${tu_status}"
