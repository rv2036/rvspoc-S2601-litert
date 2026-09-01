#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

center_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
center_repo_root="$(cd "${center_script_dir}/.." && pwd)"
center_binary="${BENCHMARK_MODEL:-${center_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
center_threads="${A210_CENTER_THREADS:-4}"
center_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
center_result_root="${A210_CENTER_RESULT_ROOT:-${center_repo_root}/benchmark-results/a210-u8-center-${center_stamp}}"
center_variable="${A210_U8_CENTER_VARIABLE:-TFLITE_RVV_UINT8_CENTER_INPUT}"
center_on_value="${A210_U8_CENTER_ON_VALUE:-1}"
center_arms=(center_on_a center_off_a center_off_b center_on_b)

if [[ ! -x "${center_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${center_binary}" >&2
  exit 1
fi
if [[ "${center_threads}" != "4" ]]; then
  echo "The palindrome summarizer currently requires A210_CENTER_THREADS=4" >&2
  exit 2
fi

mkdir -p "${center_result_root}"
{
  echo "utc=${center_stamp}"
  echo "benchmark_model=${center_binary}"
  echo "benchmark_sha256=$(sha256sum "${center_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "center_variable=${center_variable}"
  echo "center_on_value=${center_on_value}"
} >"${center_result_root}/system.txt"

for center_arm in "${center_arms[@]}"; do
  case "${center_arm}" in
    center_on_a|center_on_b)
      center_enabled="${center_on_value}"
      ;;
    center_off_a|center_off_b)
      center_enabled=0
      ;;
  esac
  center_arm_dir="${center_result_root}/${center_arm}"
  echo "ARM,${center_arm},center_input=${center_enabled}"
  env \
    "${center_variable}=${center_enabled}" \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL=-1 \
    TFLITE_RVV_POINTWISE_K_BLOCK=-1 \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    TFLITE_RVV_POINTWISE_FUSED_REQUANT=1 \
    TFLITE_RVV_REQUANT=1 \
    BENCHMARK_MODEL="${center_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_u8 mobilenet_v2_u8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${center_arm_dir}/${center_threads}t" \
    "${center_script_dir}/run_model_suite.sh" native "${center_threads}" &
  center_suite_pid=$!
  "${center_script_dir}/sample_a210_telemetry.sh" "${center_suite_pid}" \
    >"${center_arm_dir}.telemetry.log" &
  center_telemetry_pid=$!
  set +e
  wait "${center_suite_pid}"
  center_suite_status=$?
  wait "${center_telemetry_pid}"
  center_telemetry_status=$?
  set -e
  if [[ ${center_suite_status} -ne 0 || ${center_telemetry_status} -ne 0 ]]; then
    echo "A210 UINT8 center-input arm failed: ${center_arm}" >&2
    exit 1
  fi
  python3 "${center_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${center_arm_dir}" "${center_arm_dir}/summary.csv"
done

python3 "${center_repo_root}/tools/rvv_mock/summarize_palindrome.py" \
  "${center_result_root}" "${center_result_root}/palindrome.csv"
echo "DONE,result_root=${center_result_root}"
