#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

tail3_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tail3_repo_root="$(cd "${tail3_script_dir}/.." && pwd)"
tail3_old_binary="${A210_DEPTHWISE_TAIL3_OLD_BINARY:-${tail3_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-width7-r48}"
tail3_new_binary="${A210_DEPTHWISE_TAIL3_BINARY:-${tail3_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-tail3-r49}"
tail3_old_expected_sha256="${A210_DEPTHWISE_TAIL3_OLD_SHA256:-b1918b695fa9abe52d4619995bd2a4cfeaa241226b6cddb2d9da3c99577384a3}"
tail3_new_expected_sha256="${A210_DEPTHWISE_TAIL3_SHA256:-14c2b192e62f1c105f704666566ebdf1b97f93d9c5019ab000c78f9274951b22}"
tail3_threads="${A210_DEPTHWISE_TAIL3_THREADS:-4}"
tail3_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
tail3_result_root="${A210_DEPTHWISE_TAIL3_RESULT_ROOT:-${tail3_repo_root}/benchmark-results/a210-int8-depthwise-tail3-${tail3_stamp}}"
tail3_labels="${A210_DEPTHWISE_TAIL3_LABELS:-efficientnet_lite0_int8}"
tail3_arms=(r48_a tail3_a tail3_b r48_b)
tail3_stack_limit_kib="$(ulimit -s)"

for tail3_binary in "${tail3_old_binary}" "${tail3_new_binary}"; do
  if [[ ! -x "${tail3_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${tail3_binary}" >&2
    exit 1
  fi
done
tail3_old_actual_sha256="$(sha256sum "${tail3_old_binary}" | awk '{print $1}')"
tail3_new_actual_sha256="$(sha256sum "${tail3_new_binary}" | awk '{print $1}')"
if [[ "${tail3_old_actual_sha256}" != "${tail3_old_expected_sha256}" ]]; then
  echo "Unexpected r48 SHA-256: ${tail3_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${tail3_new_actual_sha256}" != "${tail3_new_expected_sha256}" ]]; then
  echo "Unexpected r49 SHA-256: ${tail3_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${tail3_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi
if [[ "${tail3_stack_limit_kib}" =~ ^[0-9]+$ ]] &&
   (( tail3_stack_limit_kib < 256 )); then
  echo "Stack limit below the 256 KiB safety floor: ${tail3_stack_limit_kib}" >&2
  exit 1
fi

mkdir -p "${tail3_result_root}"
{
  echo "utc=${tail3_stamp}"
  echo "r48_binary=${tail3_old_binary}"
  echo "r48_sha256=${tail3_old_actual_sha256}"
  echo "tail3_binary=${tail3_new_binary}"
  echo "tail3_sha256=${tail3_new_actual_sha256}"
  echo "stack_limit_kib=${tail3_stack_limit_kib}"
  echo "eligible_layers=3"
  echo "eligible_output_elements=169344"
  echo "eligible_signed_depthwise_mac_fraction=0.1226"
  echo "removed_tail_accumulator_updates_fraction=0.1250"
  echo "labels=${tail3_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-100}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${tail3_result_root}/system.txt"

for tail3_arm in "${tail3_arms[@]}"; do
  tail3_variant="${tail3_arm%_[ab]}"
  case "${tail3_variant}" in
    r48) tail3_binary="${tail3_old_binary}" ;;
    tail3) tail3_binary="${tail3_new_binary}" ;;
    *) echo "Unknown depthwise tail3 variant: ${tail3_variant}" >&2; exit 2 ;;
  esac
  tail3_arm_dir="${tail3_result_root}/${tail3_arm}"
  echo "ARM,${tail3_arm},binary=${tail3_binary}"
  env \
    BENCHMARK_MODEL="${tail3_binary}" \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${tail3_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-100}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${tail3_arm_dir}/${tail3_threads}t" \
    "${tail3_script_dir}/run_model_suite.sh" native "${tail3_threads}" &
  tail3_suite_pid=$!
  "${tail3_script_dir}/sample_a210_telemetry.sh" \
    "${tail3_suite_pid}" >"${tail3_arm_dir}.telemetry.log" &
  tail3_telemetry_pid=$!
  set +e
  wait "${tail3_suite_pid}"
  tail3_suite_status=$?
  wait "${tail3_telemetry_pid}"
  tail3_telemetry_status=$?
  set -e
  if [[ ${tail3_suite_status} -ne 0 || ${tail3_telemetry_status} -ne 0 ]]; then
    echo "A210 depthwise tail3 arm failed: ${tail3_arm}" >&2
    exit 1
  fi
  python3 "${tail3_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${tail3_arm_dir}" "${tail3_arm_dir}/summary.csv"
done

python3 "${tail3_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${tail3_result_root}" "${tail3_result_root}/pairs.csv" \
  --baseline r48 --threads "${tail3_threads}"
if ! awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${tail3_result_root}/pairs.csv"; then
  echo "A210 depthwise tail3 arms produced different outputs" >&2
  exit 1
fi

if [[ "${tail3_labels}" == "efficientnet_lite0_int8" ]]; then
  tail3_actual_output_sha256="$(sha256sum \
    "${tail3_result_root}/r48_a/${tail3_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${tail3_actual_output_sha256}" != "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${tail3_actual_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${tail3_result_root}"
