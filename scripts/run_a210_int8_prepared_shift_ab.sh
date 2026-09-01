#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

shift_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
shift_repo_root="$(cd "${shift_script_dir}/.." && pwd)"
shift_old_binary="${A210_PREPARED_SHIFT_OLD_BINARY:-${shift_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-global-prebias-r31}"
shift_new_binary="${A210_PREPARED_SHIFT_BINARY:-${shift_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-prepared-shift-r33}"
shift_threads="${A210_PREPARED_SHIFT_THREADS:-4}"
shift_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
shift_result_root="${A210_PREPARED_SHIFT_RESULT_ROOT:-${shift_repo_root}/benchmark-results/a210-int8-prepared-shift-${shift_stamp}}"
shift_labels="${A210_PREPARED_SHIFT_LABELS:-efficientnet_lite0_int8}"
shift_arms=(old_a prepared_a prepared_b old_b)

for shift_binary in "${shift_old_binary}" "${shift_new_binary}"; do
  if [[ ! -x "${shift_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${shift_binary}" >&2
    exit 1
  fi
done
if [[ "${shift_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${shift_result_root}"
{
  echo "utc=${shift_stamp}"
  echo "old_binary=${shift_old_binary}"
  echo "old_sha256=$(sha256sum "${shift_old_binary}" | awk '{print $1}')"
  echo "prepared_binary=${shift_new_binary}"
  echo "prepared_sha256=$(sha256sum "${shift_new_binary}" | awk '{print $1}')"
  echo "labels=${shift_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${shift_result_root}/system.txt"

for shift_arm in "${shift_arms[@]}"; do
  shift_variant="${shift_arm%_[ab]}"
  case "${shift_variant}" in
    old) shift_binary="${shift_old_binary}" ;;
    prepared) shift_binary="${shift_new_binary}" ;;
    *) echo "Unknown prepared-shift variant: ${shift_variant}" >&2; exit 2 ;;
  esac
  shift_arm_dir="${shift_result_root}/${shift_arm}"
  echo "ARM,${shift_arm},binary=${shift_binary}"
  env \
    BENCHMARK_MODEL="${shift_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${shift_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${shift_arm_dir}/${shift_threads}t" \
    "${shift_script_dir}/run_model_suite.sh" native "${shift_threads}" &
  shift_suite_pid=$!
  "${shift_script_dir}/sample_a210_telemetry.sh" \
    "${shift_suite_pid}" >"${shift_arm_dir}.telemetry.log" &
  shift_telemetry_pid=$!
  set +e
  wait "${shift_suite_pid}"
  shift_suite_status=$?
  wait "${shift_telemetry_pid}"
  shift_telemetry_status=$?
  set -e
  if [[ ${shift_suite_status} -ne 0 || ${shift_telemetry_status} -ne 0 ]]; then
    echo "A210 prepared-shift arm failed: ${shift_arm}" >&2
    exit 1
  fi
  python3 "${shift_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${shift_arm_dir}" "${shift_arm_dir}/summary.csv"
done

python3 "${shift_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${shift_result_root}" "${shift_result_root}/pairs.csv" \
  --baseline old --threads "${shift_threads}"
echo "DONE,result_root=${shift_result_root}"
