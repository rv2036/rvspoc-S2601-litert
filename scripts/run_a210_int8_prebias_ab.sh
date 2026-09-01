#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

int8_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
int8_repo_root="$(cd "${int8_script_dir}/.." && pwd)"
int8_old_binary="${A210_INT8_OLD_BINARY:-${int8_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-u8-p7-prebias-r29}"
int8_new_binary="${A210_INT8_PREBIAS_BINARY:-${int8_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-int8-prebias-r30}"
int8_threads="${A210_INT8_PREBIAS_THREADS:-4}"
int8_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
int8_result_root="${A210_INT8_PREBIAS_RESULT_ROOT:-${int8_repo_root}/benchmark-results/a210-int8-prebias-${int8_stamp}}"
int8_labels="${A210_INT8_PREBIAS_LABELS:-efficientnet_lite0_int8}"
int8_arms=(old_a prebias_a prebias_b old_b)

for int8_binary in "${int8_old_binary}" "${int8_new_binary}"; do
  if [[ ! -x "${int8_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${int8_binary}" >&2
    exit 1
  fi
done
if [[ "${int8_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${int8_result_root}"
{
  echo "utc=${int8_stamp}"
  echo "old_binary=${int8_old_binary}"
  echo "old_sha256=$(sha256sum "${int8_old_binary}" | awk '{print $1}')"
  echo "prebias_binary=${int8_new_binary}"
  echo "prebias_sha256=$(sha256sum "${int8_new_binary}" | awk '{print $1}')"
  echo "labels=${int8_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${int8_result_root}/system.txt"

for int8_arm in "${int8_arms[@]}"; do
  int8_variant="${int8_arm%_[ab]}"
  case "${int8_variant}" in
    old) int8_binary="${int8_old_binary}" ;;
    prebias) int8_binary="${int8_new_binary}" ;;
    *) echo "Unknown INT8 prebias variant: ${int8_variant}" >&2; exit 2 ;;
  esac
  int8_arm_dir="${int8_result_root}/${int8_arm}"
  echo "ARM,${int8_arm},binary=${int8_binary}"
  env \
    BENCHMARK_MODEL="${int8_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${int8_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${int8_arm_dir}/${int8_threads}t" \
    "${int8_script_dir}/run_model_suite.sh" native "${int8_threads}" &
  int8_suite_pid=$!
  "${int8_script_dir}/sample_a210_telemetry.sh" \
    "${int8_suite_pid}" >"${int8_arm_dir}.telemetry.log" &
  int8_telemetry_pid=$!
  set +e
  wait "${int8_suite_pid}"
  int8_suite_status=$?
  wait "${int8_telemetry_pid}"
  int8_telemetry_status=$?
  set -e
  if [[ ${int8_suite_status} -ne 0 || ${int8_telemetry_status} -ne 0 ]]; then
    echo "A210 INT8 prebias arm failed: ${int8_arm}" >&2
    exit 1
  fi
  python3 "${int8_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${int8_arm_dir}" "${int8_arm_dir}/summary.csv"
done

python3 "${int8_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${int8_result_root}" "${int8_result_root}/pairs.csv" \
  --baseline old --threads "${int8_threads}"
echo "DONE,result_root=${int8_result_root}"
