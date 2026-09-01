#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

sliding_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sliding_repo_root="$(cd "${sliding_script_dir}/.." && pwd)"
sliding_binary="${BENCHMARK_MODEL:-${sliding_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
sliding_threads="${A210_SLIDING_THREADS:-4}"
sliding_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
sliding_result_root="${A210_SLIDING_RESULT_ROOT:-${sliding_repo_root}/benchmark-results/a210-depthwise-sliding-x-${sliding_stamp}}"
sliding_arms=(sliding_on_a sliding_off_a sliding_off_b sliding_on_b)

if [[ ! -x "${sliding_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${sliding_binary}" >&2
  exit 1
fi
if [[ "${sliding_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${sliding_result_root}"
{
  echo "utc=${sliding_stamp}"
  echo "benchmark_model=${sliding_binary}"
  echo "benchmark_sha256=$(sha256sum "${sliding_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-disabled}"
} >"${sliding_result_root}/system.txt"

for sliding_arm in "${sliding_arms[@]}"; do
  sliding_variant="${sliding_arm%_[ab]}"
  case "${sliding_variant}" in
    sliding_on) sliding_enabled=1 ;;
    sliding_off) sliding_enabled=0 ;;
  esac
  sliding_arm_dir="${sliding_result_root}/${sliding_arm}"
  echo "ARM,${sliding_arm},depthwise_sliding_x=${sliding_enabled}"
  env \
    TFLITE_RVV_DEPTHWISE=1 \
    TFLITE_RVV_DEPTHWISE_X_TILE=-1 \
    TFLITE_RVV_DEPTHWISE_SLIDING_X="${sliding_enabled}" \
    TFLITE_RVV_REQUANT=1 \
    BENCHMARK_MODEL="${sliding_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="efficientnet_lite0_int8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${sliding_arm_dir}/${sliding_threads}t" \
    "${sliding_script_dir}/run_model_suite.sh" native \
      "${sliding_threads}" &
  sliding_suite_pid=$!
  "${sliding_script_dir}/sample_a210_telemetry.sh" \
    "${sliding_suite_pid}" >"${sliding_arm_dir}.telemetry.log" &
  sliding_telemetry_pid=$!
  set +e
  wait "${sliding_suite_pid}"
  sliding_suite_status=$?
  wait "${sliding_telemetry_pid}"
  sliding_telemetry_status=$?
  set -e
  if [[ ${sliding_suite_status} -ne 0 ||
        ${sliding_telemetry_status} -ne 0 ]]; then
    echo "A210 depthwise sliding-X arm failed: ${sliding_arm}" >&2
    exit 1
  fi
  python3 "${sliding_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${sliding_arm_dir}" "${sliding_arm_dir}/summary.csv"
done

python3 "${sliding_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${sliding_result_root}" "${sliding_result_root}/pairs.csv" \
  --baseline sliding_off --threads "${sliding_threads}"
echo "DONE,result_root=${sliding_result_root}"
