#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

ab_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ab_repo_root="$(cd "${ab_script_dir}/.." && pwd)"
ab_binary="${BENCHMARK_MODEL:-${ab_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
ab_threads="${A210_DW_NEGSHIFT_THREADS:-4}"
ab_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
ab_result_root="${A210_DW_NEGSHIFT_RESULT_ROOT:-${ab_repo_root}/benchmark-results/a210-int8-depthwise-negshift-${ab_stamp}}"
ab_arms=(on_a off_a off_b on_b)

if [[ ! -x "${ab_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${ab_binary}" >&2
  exit 1
fi
if [[ "${ab_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${ab_result_root}"
{
  echo "utc=${ab_stamp}"
  echo "benchmark_model=${ab_binary}"
  echo "benchmark_sha256=$(sha256sum "${ab_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${ab_result_root}/system.txt"

for ab_arm in "${ab_arms[@]}"; do
  ab_variant="${ab_arm%_[ab]}"
  case "${ab_variant}" in
    on) ab_enabled=1 ;;
    off) ab_enabled=0 ;;
    *) echo "Unknown depthwise requant variant: ${ab_variant}" >&2; exit 2 ;;
  esac
  ab_arm_dir="${ab_result_root}/${ab_arm}"
  echo "ARM,${ab_arm},depthwise_negative_shift_requant=${ab_enabled}"
  env \
    TFLITE_RVV_DEPTHWISE_NEGATIVE_SHIFT_REQUANT="${ab_enabled}" \
    BENCHMARK_MODEL="${ab_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${A210_DW_NEGSHIFT_LABELS:-efficientnet_lite0_int8}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${ab_arm_dir}/${ab_threads}t" \
    "${ab_script_dir}/run_model_suite.sh" native "${ab_threads}" &
  ab_suite_pid=$!
  "${ab_script_dir}/sample_a210_telemetry.sh" "${ab_suite_pid}" \
    >"${ab_arm_dir}.telemetry.log" &
  ab_telemetry_pid=$!
  set +e
  wait "${ab_suite_pid}"
  ab_suite_status=$?
  wait "${ab_telemetry_pid}"
  ab_telemetry_status=$?
  set -e
  if [[ ${ab_suite_status} -ne 0 || ${ab_telemetry_status} -ne 0 ]]; then
    echo "A210 depthwise negative-shift arm failed: ${ab_arm}" >&2
    exit 1
  fi
  python3 "${ab_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${ab_arm_dir}" "${ab_arm_dir}/summary.csv"
done

python3 "${ab_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${ab_result_root}" "${ab_result_root}/pairs.csv" \
  --baseline off --threads "${ab_threads}"
echo "DONE,result_root=${ab_result_root}"
