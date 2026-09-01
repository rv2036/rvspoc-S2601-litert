#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

unroll_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
unroll_repo_root="$(cd "${unroll_script_dir}/.." && pwd)"
unroll_old_binary="${A210_REQUANT_UNROLL_OLD_BINARY:-${unroll_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-requant-pair-r34}"
unroll_new_binary="${A210_REQUANT_UNROLL_BINARY:-${unroll_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-requant-unroll2-r35}"
unroll_threads="${A210_REQUANT_UNROLL_THREADS:-4}"
unroll_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
unroll_result_root="${A210_REQUANT_UNROLL_RESULT_ROOT:-${unroll_repo_root}/benchmark-results/a210-int8-requant-unroll-${unroll_stamp}}"
unroll_labels="${A210_REQUANT_UNROLL_LABELS:-efficientnet_lite0_int8}"
unroll_arms=(old_a unroll2_a unroll2_b old_b)

for unroll_binary in "${unroll_old_binary}" "${unroll_new_binary}"; do
  if [[ ! -x "${unroll_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${unroll_binary}" >&2
    exit 1
  fi
done
if [[ "${unroll_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${unroll_result_root}"
{
  echo "utc=${unroll_stamp}"
  echo "old_binary=${unroll_old_binary}"
  echo "old_sha256=$(sha256sum "${unroll_old_binary}" | awk '{print $1}')"
  echo "unroll2_binary=${unroll_new_binary}"
  echo "unroll2_sha256=$(sha256sum "${unroll_new_binary}" | awk '{print $1}')"
  echo "labels=${unroll_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${unroll_result_root}/system.txt"

for unroll_arm in "${unroll_arms[@]}"; do
  unroll_variant="${unroll_arm%_[ab]}"
  case "${unroll_variant}" in
    old) unroll_binary="${unroll_old_binary}" ;;
    unroll2) unroll_binary="${unroll_new_binary}" ;;
    *) echo "Unknown requant-unroll variant: ${unroll_variant}" >&2; exit 2 ;;
  esac
  unroll_arm_dir="${unroll_result_root}/${unroll_arm}"
  echo "ARM,${unroll_arm},binary=${unroll_binary}"
  env \
    BENCHMARK_MODEL="${unroll_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${unroll_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${unroll_arm_dir}/${unroll_threads}t" \
    "${unroll_script_dir}/run_model_suite.sh" native "${unroll_threads}" &
  unroll_suite_pid=$!
  "${unroll_script_dir}/sample_a210_telemetry.sh" \
    "${unroll_suite_pid}" >"${unroll_arm_dir}.telemetry.log" &
  unroll_telemetry_pid=$!
  set +e
  wait "${unroll_suite_pid}"
  unroll_suite_status=$?
  wait "${unroll_telemetry_pid}"
  unroll_telemetry_status=$?
  set -e
  if [[ ${unroll_suite_status} -ne 0 ||
        ${unroll_telemetry_status} -ne 0 ]]; then
    echo "A210 requant-unroll arm failed: ${unroll_arm}" >&2
    exit 1
  fi
  python3 "${unroll_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${unroll_arm_dir}" "${unroll_arm_dir}/summary.csv"
done

python3 "${unroll_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${unroll_result_root}" "${unroll_result_root}/pairs.csv" \
  --baseline old --threads "${unroll_threads}"
echo "DONE,result_root=${unroll_result_root}"
