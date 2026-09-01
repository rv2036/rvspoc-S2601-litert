#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Configure and build one A210 (C906-tuned RV64GCV) benchmark_model candidate
# from a clean build directory, with the accepted option set plus whatever extra
# -D flags the caller adds.  Used to reproduce a locked binary and to produce a
# new candidate under the identical configuration.
#
#   scripts/build_candidate_c906.sh <build-dir> [extra cmake -D flags...]
set -euo pipefail

candidate_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
candidate_repo_root="$(cd "${candidate_script_dir}/.." && pwd)"
candidate_build="${1:?usage: build_candidate_c906.sh BUILD_DIR [-Dopt=ON ...]}"
shift
candidate_host="${candidate_repo_root}/build-host"
candidate_jobs="${LITERT_BUILD_JOBS:-$(nproc)}"

for candidate_required in \
    "${candidate_host}/_deps/flatbuffers-build/flatc" \
    "${candidate_host}/_deps/protobuf-build/protoc-3.21.9.0" \
    "${candidate_host}/tensorflow-src"; do
  if [[ ! -e "${candidate_required}" ]]; then
    echo "Missing host artifact: ${candidate_required}" >&2
    echo "Run 'scripts/build_litert_riscv.sh host' first." >&2
    exit 1
  fi
done

cmake -S "${candidate_repo_root}/tflite" -B "${candidate_build}" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="${candidate_repo_root}/cmake/toolchains/riscv64-linux-gnu-rvv.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -mtune=thead-c906" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -mtune=thead-c906" \
  -DTENSORFLOW_SOURCE_DIR="${candidate_host}/tensorflow-src" \
  -DTFLITE_HOST_TOOLS_DIR="${candidate_host}/_deps/flatbuffers-build" \
  -DTFLITE_HOST_PROTOC="${candidate_host}/_deps/protobuf-build/protoc-3.21.9.0" \
  -DTFLITE_ENABLE_BENCHMARK_MODEL=ON \
  -DTFLITE_ENABLE_XNNPACK=OFF \
  -DTFLITE_ENABLE_GPU=OFF \
  -DTFLITE_ENABLE_RUY=ON \
  -DTFLITE_ENABLE_NNAPI=OFF \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  "-DFETCHCONTENT_SOURCE_DIR_ABSEIL-CPP=${candidate_host}/abseil-cpp" \
  -DFETCHCONTENT_SOURCE_DIR_CPUINFO="${candidate_host}/cpuinfo" \
  -DFETCHCONTENT_SOURCE_DIR_EIGEN="${candidate_host}/eigen" \
  -DFETCHCONTENT_SOURCE_DIR_FARMHASH="${candidate_host}/farmhash" \
  -DFETCHCONTENT_SOURCE_DIR_FFT2D="${candidate_host}/fft2d" \
  -DFETCHCONTENT_SOURCE_DIR_FLATBUFFERS="${candidate_host}/flatbuffers" \
  -DFETCHCONTENT_SOURCE_DIR_GEMMLOWP="${candidate_host}/gemmlowp" \
  -DFETCHCONTENT_SOURCE_DIR_ML_DTYPES="${candidate_host}/ml_dtypes" \
  -DFETCHCONTENT_SOURCE_DIR_PROTOBUF="${candidate_host}/protobuf" \
  -DFETCHCONTENT_SOURCE_DIR_RUY="${candidate_host}/ruy" \
  -DTFLITE_RVV_DEPTHWISE_SIFIVE7=ON \
  -DTFLITE_RVV_F32_DEPTHWISE_SIFIVE7=ON \
  -DTFLITE_RVV_INT8_DEPTHWISE_FULL_ACTIVATION_FASTPATH=ON \
  -DTFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT=ON \
  -DTFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT=ON \
  -DTFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_EDGES_EXACT=ON \
  -DTFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_TAIL2=ON \
  -DTFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5=ON \
  -DTFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_EDGES=ON \
  -DTFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_WIDTH7=ON \
  -DTFLITE_RVV_INT8_DEPTHWISE_WIDTH7_TAIL3=ON \
  -DTFLITE_RVV_INT8_FULL_ACTIVATION_FASTPATH=ON \
  -DTFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT=ON \
  -DTFLITE_RVV_INT8_REQUANT_PAIR_BLOCKS=ON \
  -DTFLITE_RVV_INT8_REQUANT_QUAD_BLOCKS=ON \
  -DTFLITE_RVV_INT8_REQUANT_TRIPLE_BLOCKS=ON \
  -DTFLITE_RVV_INT8_REQUANT_UNROLL=2 \
  -DTFLITE_RVV_INT8_REUSE_SCRATCH=OFF \
  -DTFLITE_RVV_INT8_SKIP_SCRATCH_ZERO=ON \
  -DTFLITE_RVV_INT8_STACK_SCRATCH=ON \
  -DTFLITE_RVV_REQUANT_NEGATIVE_PREBIAS_ALL=ON \
  -DTFLITE_RVV_UINT8_DEPTHWISE_PIXEL_BLOCKS=ON \
  "$@"
cmake --build "${candidate_build}" --target benchmark_model \
  --parallel "${candidate_jobs}"
echo "BINARY,${candidate_build}/tools/benchmark/benchmark_model"
echo "SHA256,$(sha256sum "${candidate_build}/tools/benchmark/benchmark_model" | awk '{print $1}')"
