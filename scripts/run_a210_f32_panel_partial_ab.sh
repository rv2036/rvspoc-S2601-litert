#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

partial_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
partial_repo_root="$(cd "${partial_script_dir}/.." && pwd)"
partial_binary="${BENCHMARK_MODEL:-${partial_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
partial_threads="${A210_F32_PARTIAL_THREADS:-4}"
partial_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
partial_result_root="${A210_F32_PARTIAL_RESULT_ROOT:-${partial_repo_root}/benchmark-results/a210-f32-panel-partial-${partial_stamp}}"
partial_arms=(partial_on_a partial_off_a partial_off_b partial_on_b)

if [[ ! -x "${partial_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${partial_binary}" >&2
  exit 1
fi
if [[ "${partial_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${partial_result_root}"
{
  echo "utc=${partial_stamp}"
  echo "benchmark_model=${partial_binary}"
  echo "benchmark_sha256=$(sha256sum "${partial_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${partial_result_root}/system.txt"

for partial_arm in "${partial_arms[@]}"; do
  partial_variant="${partial_arm%_[ab]}"
  case "${partial_variant}" in
    partial_off) partial_enabled=0 ;;
    partial_on) partial_enabled=1 ;;
  esac
  partial_arm_dir="${partial_result_root}/${partial_arm}"
  echo "ARM,${partial_arm},f32_panel_partial=${partial_enabled}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL=-1 \
    TFLITE_RVV_POINTWISE_K_BLOCK=-1 \
    TFLITE_RVV_POINTWISE_F32_PARTITION=-1 \
    TFLITE_RVV_POINTWISE_F32_CACHE_LMUL=8 \
    TFLITE_RVV_POINTWISE_F32_LMUL8_PIXELS=2 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PACK=1 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PARTIAL="${partial_enabled}" \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    BENCHMARK_MODEL="${partial_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_fp32 mobilenet_v2_fp32 efficientnet_lite0_fp32" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${partial_arm_dir}/${partial_threads}t" \
    "${partial_script_dir}/run_model_suite.sh" native \
    "${partial_threads}" &
  partial_suite_pid=$!
  "${partial_script_dir}/sample_a210_telemetry.sh" \
    "${partial_suite_pid}" >"${partial_arm_dir}.telemetry.log" &
  partial_telemetry_pid=$!
  set +e
  wait "${partial_suite_pid}"
  partial_suite_status=$?
  wait "${partial_telemetry_pid}"
  partial_telemetry_status=$?
  set -e
  if [[ ${partial_suite_status} -ne 0 ||
        ${partial_telemetry_status} -ne 0 ]]; then
    echo "A210 FP32 partial-panel arm failed: ${partial_arm}" >&2
    exit 1
  fi
  python3 "${partial_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${partial_arm_dir}" "${partial_arm_dir}/summary.csv"
done

python3 "${partial_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${partial_result_root}" "${partial_result_root}/pairs.csv" \
  --baseline partial_off --threads "${partial_threads}"
echo "DONE,result_root=${partial_result_root}"
