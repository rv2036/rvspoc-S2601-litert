#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

requant_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
requant_repo_root="$(cd "${requant_script_dir}/.." && pwd)"
requant_build_dir="${requant_repo_root}/build-rvv-mock"
requant_mode="${1:-qemu}"
requant_elements="${RVV_REQUANT_ELEMENTS:-262144}"
requant_iterations="${RVV_REQUANT_ITERATIONS:-20}"

cmake -S "${requant_repo_root}/tools/rvv_mock" -B "${requant_build_dir}" \
  -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="${requant_repo_root}/cmake/toolchains/riscv64-linux-gnu-rvv.cmake" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "${requant_build_dir}" --target rvv_requant_bench --parallel

case "${requant_mode}" in
  qemu)
    requant_runner=(
      qemu-riscv64
      -cpu "rv64,v=true,vlen=${RVV_VLEN:-256},vext_spec=v1.0"
      -L /usr/riscv64-linux-gnu
    )
    ;;
  native)
    requant_runner=()
    ;;
  *)
    echo "Usage: $0 [qemu|native]" >&2
    exit 2
    ;;
esac

"${requant_runner[@]}" "${requant_build_dir}/rvv_requant_bench" \
  "${requant_elements}" "${requant_iterations}"
