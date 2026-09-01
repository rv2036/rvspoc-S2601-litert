#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

fused_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fused_repo_root="$(cd "${fused_script_dir}/.." && pwd)"
fused_old_binary="${A210_DEPTHWISE_FUSED_OLD_BINARY:-${fused_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-prepared-shift-r44}"
fused_new_binary="${A210_DEPTHWISE_FUSED_BINARY:-${fused_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-fused-requant-r45}"
fused_old_expected_sha256="${A210_DEPTHWISE_FUSED_OLD_SHA256:-2f427d9dd63dd9f807d8a13b8eaabe6ca552c991acde34e2e4bb4fface7b2622}"
fused_new_expected_sha256="${A210_DEPTHWISE_FUSED_SHA256:-98445c9b9b4898f9846e4220d6ccb632e16034a9a53ec4550d6b8a32b758c1d5}"
fused_threads="${A210_DEPTHWISE_FUSED_THREADS:-4}"
fused_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
fused_result_root="${A210_DEPTHWISE_FUSED_RESULT_ROOT:-${fused_repo_root}/benchmark-results/a210-int8-depthwise-fused-requant-${fused_stamp}}"
fused_labels="${A210_DEPTHWISE_FUSED_LABELS:-efficientnet_lite0_int8}"
fused_arms=(r44_a fused_a fused_b r44_b)
fused_stack_limit_kib="$(ulimit -s)"

for fused_binary in "${fused_old_binary}" "${fused_new_binary}"; do
  if [[ ! -x "${fused_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${fused_binary}" >&2
    exit 1
  fi
done
fused_old_actual_sha256="$(sha256sum "${fused_old_binary}" | awk '{print $1}')"
fused_new_actual_sha256="$(sha256sum "${fused_new_binary}" | awk '{print $1}')"
if [[ "${fused_old_actual_sha256}" != "${fused_old_expected_sha256}" ]]; then
  echo "Unexpected r44 SHA-256: ${fused_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${fused_new_actual_sha256}" != "${fused_new_expected_sha256}" ]]; then
  echo "Unexpected r45 SHA-256: ${fused_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${fused_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi
if [[ "${fused_stack_limit_kib}" =~ ^[0-9]+$ ]] &&
   (( fused_stack_limit_kib < 256 )); then
  echo "Stack limit below the 256 KiB safety floor: ${fused_stack_limit_kib}" >&2
  exit 1
fi

mkdir -p "${fused_result_root}"
{
  echo "utc=${fused_stamp}"
  echo "r44_binary=${fused_old_binary}"
  echo "r44_sha256=${fused_old_actual_sha256}"
  echo "fused_binary=${fused_new_binary}"
  echo "fused_sha256=${fused_new_actual_sha256}"
  echo "stack_limit_kib=${fused_stack_limit_kib}"
  echo "signed_depthwise_layers=16"
  echo "uint8_depthwise_layers_untouched=30"
  echo "scratch_vector_ops_removed_per_inference=288316"
  echo "metadata_vector_loads_removed_per_inference=212436"
  echo "labels=${fused_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${fused_result_root}/system.txt"

for fused_arm in "${fused_arms[@]}"; do
  fused_variant="${fused_arm%_[ab]}"
  case "${fused_variant}" in
    r44) fused_binary="${fused_old_binary}" ;;
    fused) fused_binary="${fused_new_binary}" ;;
    *) echo "Unknown depthwise fused-requant variant: ${fused_variant}" >&2; exit 2 ;;
  esac
  fused_arm_dir="${fused_result_root}/${fused_arm}"
  echo "ARM,${fused_arm},binary=${fused_binary}"
  env \
    BENCHMARK_MODEL="${fused_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${fused_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${fused_arm_dir}/${fused_threads}t" \
    "${fused_script_dir}/run_model_suite.sh" native "${fused_threads}" &
  fused_suite_pid=$!
  "${fused_script_dir}/sample_a210_telemetry.sh" \
    "${fused_suite_pid}" >"${fused_arm_dir}.telemetry.log" &
  fused_telemetry_pid=$!
  set +e
  wait "${fused_suite_pid}"
  fused_suite_status=$?
  wait "${fused_telemetry_pid}"
  fused_telemetry_status=$?
  set -e
  if [[ ${fused_suite_status} -ne 0 || ${fused_telemetry_status} -ne 0 ]]; then
    echo "A210 depthwise fused-requant arm failed: ${fused_arm}" >&2
    exit 1
  fi
  python3 "${fused_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${fused_arm_dir}" "${fused_arm_dir}/summary.csv"
done

python3 "${fused_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${fused_result_root}" "${fused_result_root}/pairs.csv" \
  --baseline r44 --threads "${fused_threads}"
if ! awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${fused_result_root}/pairs.csv"; then
  echo "A210 depthwise fused-requant arms produced different outputs" >&2
  exit 1
fi

if [[ "${fused_labels}" == "efficientnet_lite0_int8" ]]; then
  fused_actual_output_sha256="$(sha256sum \
    "${fused_result_root}/r44_a/${fused_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${fused_actual_output_sha256}" != "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${fused_actual_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${fused_result_root}"
