#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

stack_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stack_repo_root="$(cd "${stack_script_dir}/.." && pwd)"
stack_old_binary="${A210_STACK_SCRATCH_OLD_BINARY:-${stack_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-requant-nozero-r38}"
stack_new_binary="${A210_STACK_SCRATCH_BINARY:-${stack_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-stack-scratch-r39}"
stack_old_expected_sha256="${A210_STACK_SCRATCH_OLD_SHA256:-f64a02b96c5c10b675ce5c90ded1d1e3cf95d41508c5d0f936136093d8c7f71c}"
stack_new_expected_sha256="${A210_STACK_SCRATCH_SHA256:-73b0a6fc663c9a6d93cd1a527c848f4ddb25e6b8c895d01974aa3501e952517c}"
stack_threads="${A210_STACK_SCRATCH_THREADS:-4}"
stack_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
stack_result_root="${A210_STACK_SCRATCH_RESULT_ROOT:-${stack_repo_root}/benchmark-results/a210-int8-stack-scratch-${stack_stamp}}"
stack_labels="${A210_STACK_SCRATCH_LABELS:-efficientnet_lite0_int8}"
stack_arms=(old_a stack_a stack_b old_b)
stack_limit_kib="$(ulimit -s)"

for stack_binary in "${stack_old_binary}" "${stack_new_binary}"; do
  if [[ ! -x "${stack_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${stack_binary}" >&2
    exit 1
  fi
done
stack_old_actual_sha256="$(sha256sum "${stack_old_binary}" | awk '{print $1}')"
stack_new_actual_sha256="$(sha256sum "${stack_new_binary}" | awk '{print $1}')"
if [[ "${stack_old_actual_sha256}" != "${stack_old_expected_sha256}" ]]; then
  echo "Unexpected r38 SHA-256: ${stack_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${stack_new_actual_sha256}" != "${stack_new_expected_sha256}" ]]; then
  echo "Unexpected r39 SHA-256: ${stack_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${stack_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi
if [[ "${stack_limit_kib}" =~ ^[0-9]+$ ]] &&
   (( stack_limit_kib < 256 )); then
  echo "Stack limit below the 256 KiB safety floor: ${stack_limit_kib}" >&2
  exit 1
fi

mkdir -p "${stack_result_root}"
{
  echo "utc=${stack_stamp}"
  echo "old_binary=${stack_old_binary}"
  echo "old_sha256=${stack_old_actual_sha256}"
  echo "stack_binary=${stack_new_binary}"
  echo "stack_sha256=${stack_new_actual_sha256}"
  echo "stack_limit_kib=${stack_limit_kib}"
  echo "kernel_stack_scratch_limit_bytes=32768"
  echo "target_max_stack_scratch_bytes=26880"
  echo "labels=${stack_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${stack_result_root}/system.txt"

for stack_arm in "${stack_arms[@]}"; do
  stack_variant="${stack_arm%_[ab]}"
  case "${stack_variant}" in
    old) stack_binary="${stack_old_binary}" ;;
    stack) stack_binary="${stack_new_binary}" ;;
    *) echo "Unknown stack-scratch variant: ${stack_variant}" >&2; exit 2 ;;
  esac
  stack_arm_dir="${stack_result_root}/${stack_arm}"
  echo "ARM,${stack_arm},binary=${stack_binary}"
  env \
    BENCHMARK_MODEL="${stack_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${stack_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${stack_arm_dir}/${stack_threads}t" \
    "${stack_script_dir}/run_model_suite.sh" native "${stack_threads}" &
  stack_suite_pid=$!
  "${stack_script_dir}/sample_a210_telemetry.sh" \
    "${stack_suite_pid}" >"${stack_arm_dir}.telemetry.log" &
  stack_telemetry_pid=$!
  set +e
  wait "${stack_suite_pid}"
  stack_suite_status=$?
  wait "${stack_telemetry_pid}"
  stack_telemetry_status=$?
  set -e
  if [[ ${stack_suite_status} -ne 0 ||
        ${stack_telemetry_status} -ne 0 ]]; then
    echo "A210 stack-scratch arm failed: ${stack_arm}" >&2
    exit 1
  fi
  python3 "${stack_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${stack_arm_dir}" "${stack_arm_dir}/summary.csv"
done

python3 "${stack_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${stack_result_root}" "${stack_result_root}/pairs.csv" \
  --baseline old --threads "${stack_threads}"
if awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${stack_result_root}/pairs.csv"; then
  :
else
  echo "A210 stack-scratch arms produced different model outputs" >&2
  exit 1
fi
if [[ "${stack_labels}" == "efficientnet_lite0_int8" ]]; then
  stack_output_sha256="$(sha256sum \
    "${stack_result_root}/old_a/${stack_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${stack_output_sha256}" != \
        "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${stack_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${stack_result_root}"
