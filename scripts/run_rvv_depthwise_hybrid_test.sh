#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Differential test for the RVV hybrid depthwise kernels against the scalar loops
# implementations they replace.  Integer routines must be bit-identical; the
# float reductions are reassociated by vectorization -- as Neon's are -- and are
# held to a tight relative bound instead.
set -euo pipefail

dh_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dh_repo_root="$(cd "${dh_script_dir}/.." && pwd)"
dh_cxx="${RVSPOC_RISCV_CXX:-riscv64-linux-gnu-g++}"
dh_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
dh_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
dh_gemmlowp="${RVSPOC_GEMMLOWP_DIR:-${dh_repo_root}/build-host/gemmlowp}"
dh_tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "${dh_tmp_dir}"' EXIT

if [[ ! -d "${dh_gemmlowp}" ]]; then
  echo "Missing gemmlowp headers: ${dh_gemmlowp}" >&2
  echo "Run 'scripts/build_litert_riscv.sh host' first." >&2
  exit 1
fi

dh_status=0
# Both -O2 and -O3, for the reason recorded in the other RVV test scripts.
for dh_opt in -O2 -O3; do
dh_binary="${dh_tmp_dir}/depthwise_hybrid_test${dh_opt}"
"${dh_cxx}" -std=c++17 "${dh_opt}" -DNDEBUG -march=rv64gcv -mabi=lp64d -no-pie \
  -DTFLITE_RVV_STANDALONE=1 -I"${dh_repo_root}" -I"${dh_gemmlowp}" \
  "${dh_repo_root}/tools/rvv_mock/depthwise_hybrid_test.cc" \
  "${dh_repo_root}/tflite/kernels/internal/common.cc" \
  -o "${dh_binary}"

for dh_vlen in 128 256 512; do
  dh_output="$("${dh_qemu}" -cpu "rv64,v=true,vlen=${dh_vlen},vext_spec=v1.0" \
    -L "${dh_sysroot}" "${dh_binary}" | tr '\n' ',')" || dh_status=1
  echo "opt=${dh_opt},vlen=${dh_vlen},${dh_output}"
  [[ "${dh_output}" == *ALL_PASS* ]] || dh_status=1
done
done
exit "${dh_status}"
