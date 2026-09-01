#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

tail2_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tail2_repo_root="$(cd "${tail2_script_dir}/.." && pwd)"
tail2_old_binary="${A210_DEPTHWISE_TAIL2_OLD_BINARY:-${tail2_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-tail3-r49}"
tail2_new_binary="${A210_DEPTHWISE_TAIL2_BINARY:-${tail2_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-tail2-r50}"
tail2_old_expected_sha256="${A210_DEPTHWISE_TAIL2_OLD_SHA256:-14c2b192e62f1c105f704666566ebdf1b97f93d9c5019ab000c78f9274951b22}"
tail2_new_expected_sha256="${A210_DEPTHWISE_TAIL2_SHA256:-5e118d006cb887637c2cdcd0b7d9afb60205d98e4c3117277227b780397daec5}"
tail2_threads="${A210_DEPTHWISE_TAIL2_THREADS:-4}"
tail2_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
tail2_result_root="${A210_DEPTHWISE_TAIL2_RESULT_ROOT:-${tail2_repo_root}/benchmark-results/a210-int8-depthwise-tail2-${tail2_stamp}}"
tail2_labels="${A210_DEPTHWISE_TAIL2_LABELS:-efficientnet_lite0_int8}"
tail2_arms=(r49_a tail2_a tail2_b r49_b)
tail2_stack_limit_kib="$(ulimit -s)"

for tail2_binary in "${tail2_old_binary}" "${tail2_new_binary}"; do
  if [[ ! -x "${tail2_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${tail2_binary}" >&2
    exit 1
  fi
done
tail2_old_actual_sha256="$(sha256sum "${tail2_old_binary}" | awk '{print $1}')"
tail2_new_actual_sha256="$(sha256sum "${tail2_new_binary}" | awk '{print $1}')"
if [[ "${tail2_old_actual_sha256}" != "${tail2_old_expected_sha256}" ]]; then
  echo "Unexpected r49 SHA-256: ${tail2_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${tail2_new_actual_sha256}" != "${tail2_new_expected_sha256}" ]]; then
  echo "Unexpected r50 SHA-256: ${tail2_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${tail2_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi
if [[ "${tail2_stack_limit_kib}" =~ ^[0-9]+$ ]] &&
   (( tail2_stack_limit_kib < 256 )); then
  echo "Stack limit below the 256 KiB safety floor: ${tail2_stack_limit_kib}" >&2
  exit 1
fi

mkdir -p "${tail2_result_root}"
{
  echo "utc=${tail2_stamp}"
  echo "r49_binary=${tail2_old_binary}"
  echo "r49_sha256=${tail2_old_actual_sha256}"
  echo "tail2_binary=${tail2_new_binary}"
  echo "tail2_sha256=${tail2_new_actual_sha256}"
  echo "stack_limit_kib=${tail2_stack_limit_kib}"
  echo "eligible_layers=3"
  echo "eligible_output_elements=357504"
  echo "eligible_signed_depthwise_output_fraction=0.1550"
  echo "eligible_signed_depthwise_mac_fraction=0.2588"
  echo "removed_row_accumulator_updates_fraction=0.1625"
  echo "labels=${tail2_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-100}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${tail2_result_root}/system.txt"

for tail2_arm in "${tail2_arms[@]}"; do
  tail2_variant="${tail2_arm%_[ab]}"
  case "${tail2_variant}" in
    r49) tail2_binary="${tail2_old_binary}" ;;
    tail2) tail2_binary="${tail2_new_binary}" ;;
    *) echo "Unknown depthwise tail2 variant: ${tail2_variant}" >&2; exit 2 ;;
  esac
  tail2_arm_dir="${tail2_result_root}/${tail2_arm}"
  echo "ARM,${tail2_arm},binary=${tail2_binary}"
  env \
    BENCHMARK_MODEL="${tail2_binary}" \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${tail2_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-100}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${tail2_arm_dir}/${tail2_threads}t" \
    "${tail2_script_dir}/run_model_suite.sh" native "${tail2_threads}" &
  tail2_suite_pid=$!
  "${tail2_script_dir}/sample_a210_telemetry.sh" \
    "${tail2_suite_pid}" >"${tail2_arm_dir}.telemetry.log" &
  tail2_telemetry_pid=$!
  set +e
  wait "${tail2_suite_pid}"
  tail2_suite_status=$?
  wait "${tail2_telemetry_pid}"
  tail2_telemetry_status=$?
  set -e
  if [[ ${tail2_suite_status} -ne 0 || ${tail2_telemetry_status} -ne 0 ]]; then
    echo "A210 depthwise tail2 arm failed: ${tail2_arm}" >&2
    exit 1
  fi
  python3 "${tail2_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${tail2_arm_dir}" "${tail2_arm_dir}/summary.csv"
done

python3 "${tail2_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${tail2_result_root}" "${tail2_result_root}/pairs.csv" \
  --baseline r49 --threads "${tail2_threads}"
if ! awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${tail2_result_root}/pairs.csv"; then
  echo "A210 depthwise tail2 arms produced different outputs" >&2
  exit 1
fi

if [[ "${tail2_labels}" == "efficientnet_lite0_int8" ]]; then
  tail2_actual_output_sha256="$(sha256sum \
    "${tail2_result_root}/r49_a/${tail2_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${tail2_actual_output_sha256}" != "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${tail2_actual_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${tail2_result_root}"
