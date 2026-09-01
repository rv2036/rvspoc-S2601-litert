#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
build_dir="${repo_root}/build-rvv-mock"
quick_arg="${1:-}"

cmake --fresh -S "${repo_root}/tools/rvv_mock" -B "${build_dir}" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="${repo_root}/cmake/toolchains/riscv64-linux-gnu-rvv.cmake" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "${build_dir}" --parallel

for vlen in 128 256 512; do
  echo "Running RVV mock with VLEN=${vlen}"
  qemu-riscv64 \
    -cpu "rv64,v=true,vlen=${vlen},vext_spec=v1.0" \
    -L /usr/riscv64-linux-gnu \
    "${build_dir}/rvv_mock" "${quick_arg}"
done
