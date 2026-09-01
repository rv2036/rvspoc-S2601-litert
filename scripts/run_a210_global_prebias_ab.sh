#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

global_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
global_repo_root="$(cd "${global_script_dir}/.." && pwd)"
global_old_binary="${A210_GLOBAL_PREBIAS_OLD_BINARY:-${global_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-int8-prebias-r30}"
global_new_binary="${A210_GLOBAL_PREBIAS_BINARY:-${global_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-global-prebias-r31}"
global_threads="${A210_GLOBAL_PREBIAS_THREADS:-4}"
global_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
global_result_root="${A210_GLOBAL_PREBIAS_RESULT_ROOT:-${global_repo_root}/benchmark-results/a210-global-prebias-${global_stamp}}"
global_labels="${A210_GLOBAL_PREBIAS_LABELS:-mobilenet_v1_u8 mobilenet_v2_u8 efficientnet_lite0_int8}"
global_arms=(old_a global_a global_b old_b)

for global_binary in "${global_old_binary}" "${global_new_binary}"; do
  if [[ ! -x "${global_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${global_binary}" >&2
    exit 1
  fi
done
if [[ "${global_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${global_result_root}"
{
  echo "utc=${global_stamp}"
  echo "old_binary=${global_old_binary}"
  echo "old_sha256=$(sha256sum "${global_old_binary}" | awk '{print $1}')"
  echo "global_binary=${global_new_binary}"
  echo "global_sha256=$(sha256sum "${global_new_binary}" | awk '{print $1}')"
  echo "labels=${global_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${global_result_root}/system.txt"

for global_arm in "${global_arms[@]}"; do
  global_variant="${global_arm%_[ab]}"
  case "${global_variant}" in
    old) global_binary="${global_old_binary}" ;;
    global) global_binary="${global_new_binary}" ;;
    *) echo "Unknown global prebias variant: ${global_variant}" >&2; exit 2 ;;
  esac
  global_arm_dir="${global_result_root}/${global_arm}"
  echo "ARM,${global_arm},binary=${global_binary}"
  env \
    BENCHMARK_MODEL="${global_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${global_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${global_arm_dir}/${global_threads}t" \
    "${global_script_dir}/run_model_suite.sh" native "${global_threads}" &
  global_suite_pid=$!
  "${global_script_dir}/sample_a210_telemetry.sh" \
    "${global_suite_pid}" >"${global_arm_dir}.telemetry.log" &
  global_telemetry_pid=$!
  set +e
  wait "${global_suite_pid}"
  global_suite_status=$?
  wait "${global_telemetry_pid}"
  global_telemetry_status=$?
  set -e
  if [[ ${global_suite_status} -ne 0 ||
        ${global_telemetry_status} -ne 0 ]]; then
    echo "A210 global prebias arm failed: ${global_arm}" >&2
    exit 1
  fi
  python3 "${global_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${global_arm_dir}" "${global_arm_dir}/summary.csv"
done

python3 "${global_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${global_result_root}" "${global_result_root}/pairs.csv" \
  --baseline old --threads "${global_threads}"
echo "DONE,result_root=${global_result_root}"
