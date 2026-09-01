#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

kblock_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
kblock_repo_root="$(cd "${kblock_script_dir}/.." && pwd)"
kblock_binary="${BENCHMARK_MODEL:-${kblock_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
kblock_threads="${A210_F32_KBLOCK_THREADS:-4}"
kblock_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
kblock_result_root="${A210_F32_KBLOCK_RESULT_ROOT:-${kblock_repo_root}/benchmark-results/a210-f32-kblock-panel-${kblock_stamp}}"
kblock_arms=(
  auto_a k16_a k32_a k64_a k128_a full_a
  full_b k128_b k64_b k32_b k16_b auto_b
)

if [[ ! -x "${kblock_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${kblock_binary}" >&2
  exit 1
fi
if [[ "${kblock_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${kblock_result_root}"
{
  echo "utc=${kblock_stamp}"
  echo "benchmark_model=${kblock_binary}"
  echo "benchmark_sha256=$(sha256sum "${kblock_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${kblock_result_root}/system.txt"

for kblock_arm in "${kblock_arms[@]}"; do
  kblock_variant="${kblock_arm%_[ab]}"
  case "${kblock_variant}" in
    auto) kblock_value=-1 ;;
    k16) kblock_value=16 ;;
    k32) kblock_value=32 ;;
    k64) kblock_value=64 ;;
    k128) kblock_value=128 ;;
    full) kblock_value=-2 ;;
  esac
  kblock_arm_dir="${kblock_result_root}/${kblock_arm}"
  echo "ARM,${kblock_arm},kblock=${kblock_value}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL=-1 \
    TFLITE_RVV_POINTWISE_K_BLOCK="${kblock_value}" \
    TFLITE_RVV_POINTWISE_F32_PARTITION=-1 \
    TFLITE_RVV_POINTWISE_F32_CACHE_LMUL=8 \
    TFLITE_RVV_POINTWISE_F32_LMUL8_PIXELS=3 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PACK=1 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PARTIAL=0 \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    BENCHMARK_MODEL="${kblock_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_fp32" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${kblock_arm_dir}/${kblock_threads}t" \
    "${kblock_script_dir}/run_model_suite.sh" native "${kblock_threads}" &
  kblock_suite_pid=$!
  "${kblock_script_dir}/sample_a210_telemetry.sh" \
    "${kblock_suite_pid}" >"${kblock_arm_dir}.telemetry.log" &
  kblock_telemetry_pid=$!
  set +e
  wait "${kblock_suite_pid}"
  kblock_suite_status=$?
  wait "${kblock_telemetry_pid}"
  kblock_telemetry_status=$?
  set -e
  if [[ ${kblock_suite_status} -ne 0 ||
        ${kblock_telemetry_status} -ne 0 ]]; then
    echo "A210 FP32 K-block arm failed: ${kblock_arm}" >&2
    exit 1
  fi
  python3 "${kblock_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${kblock_arm_dir}" "${kblock_arm_dir}/summary.csv"
done

python3 "${kblock_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${kblock_result_root}" "${kblock_result_root}/pairs.csv" \
  --baseline auto --threads "${kblock_threads}"
echo "DONE,result_root=${kblock_result_root}"
