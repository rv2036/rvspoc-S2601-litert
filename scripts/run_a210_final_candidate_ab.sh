#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

final_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
final_repo_root="$(cd "${final_script_dir}/.." && pwd)"
final_accepted_binary="${A210_FINAL_ACCEPTED_BINARY:-${final_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-accepted-24.088}"
final_candidate_binary="${A210_FINAL_CANDIDATE_BINARY:-${final_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-prepared-shift-r33}"
final_threads="${A210_FINAL_THREADS:-4}"
final_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
final_result_root="${A210_FINAL_RESULT_ROOT:-${final_repo_root}/benchmark-results/a210-final-candidate-${final_stamp}}"
final_labels="${A210_FINAL_LABELS:-}"
final_arms=(accepted_a candidate_a candidate_b accepted_b)

for final_binary in "${final_accepted_binary}" "${final_candidate_binary}"; do
  if [[ ! -x "${final_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${final_binary}" >&2
    exit 1
  fi
done
if [[ "${final_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${final_result_root}"
{
  echo "utc=${final_stamp}"
  echo "accepted_binary=${final_accepted_binary}"
  echo "accepted_sha256=$(sha256sum "${final_accepted_binary}" | awk '{print $1}')"
  echo "candidate_binary=${final_candidate_binary}"
  echo "candidate_sha256=$(sha256sum "${final_candidate_binary}" | awk '{print $1}')"
  echo "labels=${final_labels:-all_six_models}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${final_result_root}/system.txt"

for final_arm in "${final_arms[@]}"; do
  final_variant="${final_arm%_[ab]}"
  case "${final_variant}" in
    accepted) final_binary="${final_accepted_binary}" ;;
    candidate) final_binary="${final_candidate_binary}" ;;
    *) echo "Unknown final candidate variant: ${final_variant}" >&2; exit 2 ;;
  esac
  final_arm_dir="${final_result_root}/${final_arm}"
  echo "ARM,${final_arm},binary=${final_binary}"
  env \
    BENCHMARK_MODEL="${final_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${final_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${final_arm_dir}/${final_threads}t" \
    "${final_script_dir}/run_model_suite.sh" native "${final_threads}" &
  final_suite_pid=$!
  "${final_script_dir}/sample_a210_telemetry.sh" \
    "${final_suite_pid}" >"${final_arm_dir}.telemetry.log" &
  final_telemetry_pid=$!
  set +e
  wait "${final_suite_pid}"
  final_suite_status=$?
  wait "${final_telemetry_pid}"
  final_telemetry_status=$?
  set -e
  if [[ ${final_suite_status} -ne 0 ||
        ${final_telemetry_status} -ne 0 ]]; then
    echo "A210 final candidate arm failed: ${final_arm}" >&2
    exit 1
  fi
  python3 "${final_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${final_arm_dir}" "${final_arm_dir}/summary.csv"
done

python3 "${final_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${final_result_root}" "${final_result_root}/pairs.csv" \
  --baseline accepted --threads "${final_threads}"
echo "DONE,result_root=${final_result_root}"
