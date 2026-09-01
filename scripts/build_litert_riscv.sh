#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
host_build="${repo_root}/build-host"
target_build="${repo_root}/build-rv64"
scalar_build="${repo_root}/build-rv64-scalar"
jobs="${LITERT_BUILD_JOBS:-$(nproc)}"
mode="${1:-all}"

configure_host() {
  cmake -S "${repo_root}/tflite" -B "${host_build}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/usr/bin/gcc \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    -DTFLITE_ENABLE_BENCHMARK_MODEL=ON \
    -DTFLITE_ENABLE_XNNPACK=OFF \
    -DTFLITE_ENABLE_GPU=OFF \
    -DTFLITE_ENABLE_RUY=ON \
    -DTFLITE_ENABLE_NNAPI=OFF
  cmake --build "${host_build}" --target benchmark_model flatc \
    --parallel "${jobs}"
}

configure_riscv() {
  local build_dir="${1}"
  local toolchain="${2}"
  local host_flatc="${host_build}/_deps/flatbuffers-build/flatc"
  local host_protoc="${host_build}/_deps/protobuf-build/protoc-3.21.9.0"
  if [[ ! -x "${host_flatc}" || ! -x "${host_protoc}" ]]; then
    echo "Host flatc/protoc are missing. Run '$0 host' first." >&2
    exit 1
  fi

  cmake -S "${repo_root}/tflite" -B "${build_dir}" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="${repo_root}/cmake/toolchains/${toolchain}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DTENSORFLOW_SOURCE_DIR="${host_build}/tensorflow-src" \
    -DTFLITE_HOST_TOOLS_DIR="${host_build}/_deps/flatbuffers-build" \
    -DTFLITE_HOST_PROTOC="${host_protoc}" \
    -DTFLITE_ENABLE_BENCHMARK_MODEL=ON \
    -DTFLITE_ENABLE_XNNPACK=OFF \
    -DTFLITE_ENABLE_GPU=OFF \
    -DTFLITE_ENABLE_RUY=ON \
    -DTFLITE_ENABLE_NNAPI=OFF \
    -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
    "-DFETCHCONTENT_SOURCE_DIR_ABSEIL-CPP=${host_build}/abseil-cpp" \
    -DFETCHCONTENT_SOURCE_DIR_CPUINFO="${host_build}/cpuinfo" \
    -DFETCHCONTENT_SOURCE_DIR_EIGEN="${host_build}/eigen" \
    -DFETCHCONTENT_SOURCE_DIR_FARMHASH="${host_build}/farmhash" \
    -DFETCHCONTENT_SOURCE_DIR_FFT2D="${host_build}/fft2d" \
    -DFETCHCONTENT_SOURCE_DIR_FLATBUFFERS="${host_build}/flatbuffers" \
    -DFETCHCONTENT_SOURCE_DIR_GEMMLOWP="${host_build}/gemmlowp" \
    -DFETCHCONTENT_SOURCE_DIR_ML_DTYPES="${host_build}/ml_dtypes" \
    -DFETCHCONTENT_SOURCE_DIR_PROTOBUF="${host_build}/protobuf" \
    -DFETCHCONTENT_SOURCE_DIR_RUY="${host_build}/ruy"
  cmake --build "${build_dir}" --target benchmark_model \
    --parallel "${jobs}"
}

case "${mode}" in
  host)
    configure_host
    ;;
  riscv)
    configure_riscv "${target_build}" riscv64-linux-gnu-rvv.cmake
    ;;
  scalar)
    configure_riscv "${scalar_build}" riscv64-linux-gnu-scalar.cmake
    ;;
  all)
    configure_host
    configure_riscv "${scalar_build}" riscv64-linux-gnu-scalar.cmake
    configure_riscv "${target_build}" riscv64-linux-gnu-rvv.cmake
    ;;
  *)
    echo "Usage: $0 [host|scalar|riscv|all]" >&2
    exit 2
    ;;
esac
