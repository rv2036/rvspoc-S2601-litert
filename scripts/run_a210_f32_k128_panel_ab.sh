#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

k128_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
k128_repo_root="$(cd "${k128_script_dir}/.." && pwd)"
k128_binary="${BENCHMARK_MODEL:-${k128_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
k128_threads="${A210_F32_K128_THREADS:-4}"
k128_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
k128_result_root="${A210_F32_K128_RESULT_ROOT:-${k128_repo_root}/benchmark-results/a210-f32-k128-panel-${k128_stamp}}"
k128_arms=(k128_a auto_a auto_b k128_b)

if [[ ! -x "${k128_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${k128_binary}" >&2
  exit 1
fi
if [[ "${k128_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${k128_result_root}"
{
  echo "utc=${k128_stamp}"
  echo "benchmark_model=${k128_binary}"
  echo "benchmark_sha256=$(sha256sum "${k128_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${k128_result_root}/system.txt"

for k128_arm in "${k128_arms[@]}"; do
  k128_variant="${k128_arm%_[ab]}"
  case "${k128_variant}" in
    auto) k128_value=-1 ;;
    k128) k128_value=128 ;;
  esac
  k128_arm_dir="${k128_result_root}/${k128_arm}"
  echo "ARM,${k128_arm},kblock=${k128_value}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL=-1 \
    TFLITE_RVV_POINTWISE_K_BLOCK="${k128_value}" \
    TFLITE_RVV_POINTWISE_F32_PARTITION=-1 \
    TFLITE_RVV_POINTWISE_F32_CACHE_LMUL=8 \
    TFLITE_RVV_POINTWISE_F32_LMUL8_PIXELS=3 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PACK=1 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PARTIAL=0 \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    BENCHMARK_MODEL="${k128_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_fp32 mobilenet_v2_fp32 efficientnet_lite0_fp32" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${k128_arm_dir}/${k128_threads}t" \
    "${k128_script_dir}/run_model_suite.sh" native "${k128_threads}" &
  k128_suite_pid=$!
  "${k128_script_dir}/sample_a210_telemetry.sh" \
    "${k128_suite_pid}" >"${k128_arm_dir}.telemetry.log" &
  k128_telemetry_pid=$!
  set +e
  wait "${k128_suite_pid}"
  k128_suite_status=$?
  wait "${k128_telemetry_pid}"
  k128_telemetry_status=$?
  set -e
  if [[ ${k128_suite_status} -ne 0 ||
        ${k128_telemetry_status} -ne 0 ]]; then
    echo "A210 FP32 K128 arm failed: ${k128_arm}" >&2
    exit 1
  fi
  python3 "${k128_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${k128_arm_dir}" "${k128_arm_dir}/summary.csv"
done

python3 "${k128_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${k128_result_root}" "${k128_result_root}/pairs.csv" \
  --baseline auto --threads "${k128_threads}"
echo "DONE,result_root=${k128_result_root}"
