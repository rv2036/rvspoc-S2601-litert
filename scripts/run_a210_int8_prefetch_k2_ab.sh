#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

int8_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
int8_repo_root="$(cd "${int8_script_dir}/.." && pwd)"
int8_binary="${BENCHMARK_MODEL:-${int8_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
int8_threads="${A210_INT8_TUNING_THREADS:-4}"
int8_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
int8_result_root="${A210_INT8_TUNING_RESULT_ROOT:-${int8_repo_root}/benchmark-results/a210-int8-prefetch-k2-${int8_stamp}}"
int8_arms=(baseline_a candidate_a candidate_b baseline_b)

if [[ ! -x "${int8_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${int8_binary}" >&2
  exit 1
fi

mkdir -p "${int8_result_root}"
{
  echo "utc=${int8_stamp}"
  echo "benchmark_model=${int8_binary}"
  echo "benchmark_sha256=$(sha256sum "${int8_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${int8_result_root}/system.txt"

for int8_arm in "${int8_arms[@]}"; do
  int8_variant="${int8_arm%_[ab]}"
  case "${int8_variant}" in
    baseline) int8_k_unroll=-1; int8_prefetch=0 ;;
    candidate) int8_k_unroll=2; int8_prefetch=4 ;;
    *) echo "Unknown INT8 variant: ${int8_variant}" >&2; exit 2 ;;
  esac
  int8_arm_dir="${int8_result_root}/${int8_arm}"
  echo "ARM,${int8_arm},k_unroll=${int8_k_unroll},prefetch=${int8_prefetch}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL="${int8_k_unroll}" \
    TFLITE_RVV_POINTWISE_FUSED_REQUANT=1 \
    TFLITE_RVV_POINTWISE_QUANT_PANEL_PACK=1 \
    TFLITE_RVV_POINTWISE_PREFETCH="${int8_prefetch}" \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    BENCHMARK_MODEL="${int8_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="efficientnet_lite0_int8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${int8_arm_dir}/${int8_threads}t" \
    "${int8_script_dir}/run_model_suite.sh" native "${int8_threads}" &
  int8_suite_pid=$!
  "${int8_script_dir}/sample_a210_telemetry.sh" "${int8_suite_pid}" \
    >"${int8_arm_dir}.telemetry.log" &
  int8_telemetry_pid=$!
  set +e
  wait "${int8_suite_pid}"
  int8_suite_status=$?
  wait "${int8_telemetry_pid}"
  int8_telemetry_status=$?
  set -e
  if [[ ${int8_suite_status} -ne 0 || ${int8_telemetry_status} -ne 0 ]]; then
    echo "A210 signed-INT8 tuning arm failed: ${int8_arm}" >&2
    exit 1
  fi
  python3 "${int8_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${int8_arm_dir}" "${int8_arm_dir}/summary.csv"
done

python3 "${int8_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${int8_result_root}" "${int8_result_root}/pairs.csv" \
  --baseline baseline --threads "${int8_threads}"
echo "DONE,result_root=${int8_result_root}"
