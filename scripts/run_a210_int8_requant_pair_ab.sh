#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

pair_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pair_repo_root="$(cd "${pair_script_dir}/.." && pwd)"
pair_old_binary="${A210_REQUANT_PAIR_OLD_BINARY:-${pair_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-prepared-shift-r33}"
pair_new_binary="${A210_REQUANT_PAIR_BINARY:-${pair_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-requant-pair-r34}"
pair_threads="${A210_REQUANT_PAIR_THREADS:-4}"
pair_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
pair_result_root="${A210_REQUANT_PAIR_RESULT_ROOT:-${pair_repo_root}/benchmark-results/a210-int8-requant-pair-${pair_stamp}}"
pair_labels="${A210_REQUANT_PAIR_LABELS:-efficientnet_lite0_int8}"
pair_arms=(old_a paired_a paired_b old_b)

for pair_binary in "${pair_old_binary}" "${pair_new_binary}"; do
  if [[ ! -x "${pair_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${pair_binary}" >&2
    exit 1
  fi
done
if [[ "${pair_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${pair_result_root}"
{
  echo "utc=${pair_stamp}"
  echo "old_binary=${pair_old_binary}"
  echo "old_sha256=$(sha256sum "${pair_old_binary}" | awk '{print $1}')"
  echo "paired_binary=${pair_new_binary}"
  echo "paired_sha256=$(sha256sum "${pair_new_binary}" | awk '{print $1}')"
  echo "labels=${pair_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${pair_result_root}/system.txt"

for pair_arm in "${pair_arms[@]}"; do
  pair_variant="${pair_arm%_[ab]}"
  case "${pair_variant}" in
    old) pair_binary="${pair_old_binary}" ;;
    paired) pair_binary="${pair_new_binary}" ;;
    *) echo "Unknown requant-pair variant: ${pair_variant}" >&2; exit 2 ;;
  esac
  pair_arm_dir="${pair_result_root}/${pair_arm}"
  echo "ARM,${pair_arm},binary=${pair_binary}"
  env \
    BENCHMARK_MODEL="${pair_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${pair_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${pair_arm_dir}/${pair_threads}t" \
    "${pair_script_dir}/run_model_suite.sh" native "${pair_threads}" &
  pair_suite_pid=$!
  "${pair_script_dir}/sample_a210_telemetry.sh" \
    "${pair_suite_pid}" >"${pair_arm_dir}.telemetry.log" &
  pair_telemetry_pid=$!
  set +e
  wait "${pair_suite_pid}"
  pair_suite_status=$?
  wait "${pair_telemetry_pid}"
  pair_telemetry_status=$?
  set -e
  if [[ ${pair_suite_status} -ne 0 || ${pair_telemetry_status} -ne 0 ]]; then
    echo "A210 requant-pair arm failed: ${pair_arm}" >&2
    exit 1
  fi
  python3 "${pair_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${pair_arm_dir}" "${pair_arm_dir}/summary.csv"
done

python3 "${pair_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${pair_result_root}" "${pair_result_root}/pairs.csv" \
  --baseline old --threads "${pair_threads}"
echo "DONE,result_root=${pair_result_root}"
