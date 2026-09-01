#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

dw_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dw_repo_root="$(cd "${dw_script_dir}/.." && pwd)"
dw_binary="${BENCHMARK_MODEL:-${dw_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
dw_threads="${A210_INT8_DW_THREADS:-4}"
dw_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
dw_result_root="${A210_INT8_DW_RESULT_ROOT:-${dw_repo_root}/benchmark-results/a210-int8-depthwise-lmul2x8-${dw_stamp}}"
dw_arms=(tile4_a tile8_a tile8_b tile4_b)

if [[ ! -x "${dw_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${dw_binary}" >&2
  exit 1
fi
if [[ "${dw_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${dw_result_root}"
{
  echo "utc=${dw_stamp}"
  echo "benchmark_model=${dw_binary}"
  echo "benchmark_sha256=$(sha256sum "${dw_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-disabled}"
} >"${dw_result_root}/system.txt"

for dw_arm in "${dw_arms[@]}"; do
  dw_variant="${dw_arm%_[ab]}"
  case "${dw_variant}" in
    tile4) dw_x_tile=4 ;;
    tile8) dw_x_tile=8 ;;
    *) echo "Unknown INT8 depthwise variant: ${dw_variant}" >&2; exit 2 ;;
  esac
  dw_arm_dir="${dw_result_root}/${dw_arm}"
  echo "ARM,${dw_arm},x_tile=${dw_x_tile}"
  env \
    TFLITE_RVV_DEPTHWISE=1 \
    TFLITE_RVV_DEPTHWISE_X_TILE="${dw_x_tile}" \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    TFLITE_RVV_REQUANT=1 \
    BENCHMARK_MODEL="${dw_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="efficientnet_lite0_int8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${dw_arm_dir}/${dw_threads}t" \
    "${dw_script_dir}/run_model_suite.sh" native "${dw_threads}" &
  dw_suite_pid=$!
  "${dw_script_dir}/sample_a210_telemetry.sh" "${dw_suite_pid}" \
    >"${dw_arm_dir}.telemetry.log" &
  dw_telemetry_pid=$!
  set +e
  wait "${dw_suite_pid}"
  dw_suite_status=$?
  wait "${dw_telemetry_pid}"
  dw_telemetry_status=$?
  set -e
  if [[ ${dw_suite_status} -ne 0 || ${dw_telemetry_status} -ne 0 ]]; then
    echo "A210 INT8 depthwise LMUL2x8 arm failed: ${dw_arm}" >&2
    exit 1
  fi
  python3 "${dw_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${dw_arm_dir}" "${dw_arm_dir}/summary.csv"
done

python3 "${dw_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${dw_result_root}" "${dw_result_root}/pairs.csv" \
  --baseline tile4 --threads "${dw_threads}"
echo "DONE,result_root=${dw_result_root}"
