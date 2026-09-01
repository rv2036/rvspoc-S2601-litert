#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

fullact_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fullact_repo_root="$(cd "${fullact_script_dir}/.." && pwd)"
fullact_old_binary="${A210_FULL_ACTIVATION_OLD_BINARY:-${fullact_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-stack-scratch-r39}"
fullact_new_binary="${A210_FULL_ACTIVATION_BINARY:-${fullact_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-full-activation-r40}"
fullact_old_expected_sha256="${A210_FULL_ACTIVATION_OLD_SHA256:-73b0a6fc663c9a6d93cd1a527c848f4ddb25e6b8c895d01974aa3501e952517c}"
fullact_new_expected_sha256="${A210_FULL_ACTIVATION_SHA256:-ff91a9f10a75dfeee72792fec54fa8708e4d9a5d561fe3a41ba8a45fb0b4edf3}"
fullact_threads="${A210_FULL_ACTIVATION_THREADS:-4}"
fullact_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
fullact_result_root="${A210_FULL_ACTIVATION_RESULT_ROOT:-${fullact_repo_root}/benchmark-results/a210-int8-full-activation-${fullact_stamp}}"
fullact_labels="${A210_FULL_ACTIVATION_LABELS:-efficientnet_lite0_int8}"
fullact_arms=(old_a fullact_a fullact_b old_b)

for fullact_binary in "${fullact_old_binary}" "${fullact_new_binary}"; do
  if [[ ! -x "${fullact_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${fullact_binary}" >&2
    exit 1
  fi
done
fullact_old_actual_sha256="$(sha256sum "${fullact_old_binary}" | awk '{print $1}')"
fullact_new_actual_sha256="$(sha256sum "${fullact_new_binary}" | awk '{print $1}')"
if [[ "${fullact_old_actual_sha256}" != "${fullact_old_expected_sha256}" ]]; then
  echo "Unexpected r39 SHA-256: ${fullact_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${fullact_new_actual_sha256}" != "${fullact_new_expected_sha256}" ]]; then
  echo "Unexpected r40 SHA-256: ${fullact_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${fullact_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${fullact_result_root}"
{
  echo "utc=${fullact_stamp}"
  echo "old_binary=${fullact_old_binary}"
  echo "old_sha256=${fullact_old_actual_sha256}"
  echo "fullact_binary=${fullact_new_binary}"
  echo "fullact_sha256=${fullact_new_actual_sha256}"
  echo "target_signed_pointwise_layers=32"
  echo "target_signed_p6_layers=31"
  echo "target_nonfull_activation_layers=0"
  echo "estimated_removed_vector_clamps=486472"
  echo "labels=${fullact_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${fullact_result_root}/system.txt"

for fullact_arm in "${fullact_arms[@]}"; do
  fullact_variant="${fullact_arm%_[ab]}"
  case "${fullact_variant}" in
    old) fullact_binary="${fullact_old_binary}" ;;
    fullact) fullact_binary="${fullact_new_binary}" ;;
    *) echo "Unknown full-activation variant: ${fullact_variant}" >&2; exit 2 ;;
  esac
  fullact_arm_dir="${fullact_result_root}/${fullact_arm}"
  echo "ARM,${fullact_arm},binary=${fullact_binary}"
  env \
    BENCHMARK_MODEL="${fullact_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${fullact_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${fullact_arm_dir}/${fullact_threads}t" \
    "${fullact_script_dir}/run_model_suite.sh" native "${fullact_threads}" &
  fullact_suite_pid=$!
  "${fullact_script_dir}/sample_a210_telemetry.sh" \
    "${fullact_suite_pid}" >"${fullact_arm_dir}.telemetry.log" &
  fullact_telemetry_pid=$!
  set +e
  wait "${fullact_suite_pid}"
  fullact_suite_status=$?
  wait "${fullact_telemetry_pid}"
  fullact_telemetry_status=$?
  set -e
  if [[ ${fullact_suite_status} -ne 0 ||
        ${fullact_telemetry_status} -ne 0 ]]; then
    echo "A210 full-activation arm failed: ${fullact_arm}" >&2
    exit 1
  fi
  python3 "${fullact_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${fullact_arm_dir}" "${fullact_arm_dir}/summary.csv"
done

python3 "${fullact_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${fullact_result_root}" "${fullact_result_root}/pairs.csv" \
  --baseline old --threads "${fullact_threads}"
if ! awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${fullact_result_root}/pairs.csv"; then
  echo "A210 full-activation arms produced different model outputs" >&2
  exit 1
fi
if [[ "${fullact_labels}" == "efficientnet_lite0_int8" ]]; then
  fullact_output_sha256="$(sha256sum \
    "${fullact_result_root}/old_a/${fullact_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${fullact_output_sha256}" != \
        "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${fullact_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${fullact_result_root}"
