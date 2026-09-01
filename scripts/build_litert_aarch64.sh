#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Configure and build the ARM Neon reference benchmark_model from the same
# LiteRT source tree as the RISC-V build.
#
# This build is a *measurement reference only*: it lets the upstream Neon
# kernels be compared against the RVV ones on identical source and identical
# models.  It is not part of the contest deliverable and carries none of the
# RVV tuning options, because none of them apply to aarch64.
#
#   scripts/build_litert_aarch64.sh <build-dir> [extra cmake -D flags...]
set -euo pipefail

neon_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
neon_repo_root="$(cd "${neon_script_dir}/.." && pwd)"
neon_build="${1:?usage: build_litert_aarch64.sh BUILD_DIR [-Dopt=ON ...]}"
shift
neon_host="${neon_repo_root}/build-host"
neon_jobs="${LITERT_BUILD_JOBS:-$(nproc)}"

for neon_required in \
    "${neon_host}/_deps/flatbuffers-build/flatc" \
    "${neon_host}/_deps/protobuf-build/protoc-3.21.9.0" \
    "${neon_host}/tensorflow-src"; do
  if [[ ! -e "${neon_required}" ]]; then
    echo "Missing host artifact: ${neon_required}" >&2
    echo "Run 'scripts/build_litert_riscv.sh host' first." >&2
    exit 1
  fi
done

cmake -S "${neon_repo_root}/tflite" -B "${neon_build}" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="${neon_repo_root}/cmake/toolchains/aarch64-linux-gnu-neon.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" \
  -DTENSORFLOW_SOURCE_DIR="${neon_host}/tensorflow-src" \
  -DTFLITE_HOST_TOOLS_DIR="${neon_host}/_deps/flatbuffers-build" \
  -DTFLITE_HOST_PROTOC="${neon_host}/_deps/protobuf-build/protoc-3.21.9.0" \
  -DTFLITE_ENABLE_BENCHMARK_MODEL=ON \
  -DTFLITE_ENABLE_XNNPACK=OFF \
  -DTFLITE_ENABLE_GPU=OFF \
  -DTFLITE_ENABLE_RUY=ON \
  -DTFLITE_ENABLE_NNAPI=OFF \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  "-DFETCHCONTENT_SOURCE_DIR_ABSEIL-CPP=${neon_host}/abseil-cpp" \
  -DFETCHCONTENT_SOURCE_DIR_CPUINFO="${neon_host}/cpuinfo" \
  -DFETCHCONTENT_SOURCE_DIR_EIGEN="${neon_host}/eigen" \
  -DFETCHCONTENT_SOURCE_DIR_FARMHASH="${neon_host}/farmhash" \
  -DFETCHCONTENT_SOURCE_DIR_FFT2D="${neon_host}/fft2d" \
  -DFETCHCONTENT_SOURCE_DIR_FLATBUFFERS="${neon_host}/flatbuffers" \
  -DFETCHCONTENT_SOURCE_DIR_GEMMLOWP="${neon_host}/gemmlowp" \
  -DFETCHCONTENT_SOURCE_DIR_ML_DTYPES="${neon_host}/ml_dtypes" \
  -DFETCHCONTENT_SOURCE_DIR_PROTOBUF="${neon_host}/protobuf" \
  -DFETCHCONTENT_SOURCE_DIR_RUY="${neon_host}/ruy" \
  "$@"
cmake --build "${neon_build}" --target benchmark_model \
  --parallel "${neon_jobs}"
echo "BINARY,${neon_build}/tools/benchmark/benchmark_model"
echo "SHA256,$(sha256sum "${neon_build}/tools/benchmark/benchmark_model" | awk '{print $1}')"
