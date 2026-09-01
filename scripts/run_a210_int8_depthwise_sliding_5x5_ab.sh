#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

sliding_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sliding_repo_root="$(cd "${sliding_script_dir}/.." && pwd)"
sliding_old_binary="${A210_DEPTHWISE_SLIDING5_OLD_BINARY:-${sliding_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-fused-requant-r45}"
sliding_new_binary="${A210_DEPTHWISE_SLIDING5_BINARY:-${sliding_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-sliding-5x5-r46}"
sliding_old_expected_sha256="${A210_DEPTHWISE_SLIDING5_OLD_SHA256:-98445c9b9b4898f9846e4220d6ccb632e16034a9a53ec4550d6b8a32b758c1d5}"
sliding_new_expected_sha256="${A210_DEPTHWISE_SLIDING5_SHA256:-e55dbc6f011d35483052a4863dd0d42e242d59f422d062789c89283ef5df0101}"
sliding_threads="${A210_DEPTHWISE_SLIDING5_THREADS:-4}"
sliding_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
sliding_result_root="${A210_DEPTHWISE_SLIDING5_RESULT_ROOT:-${sliding_repo_root}/benchmark-results/a210-int8-depthwise-sliding-5x5-${sliding_stamp}}"
sliding_labels="${A210_DEPTHWISE_SLIDING5_LABELS:-efficientnet_lite0_int8}"
sliding_arms=(r45_a sliding5_a sliding5_b r45_b)
sliding_stack_limit_kib="$(ulimit -s)"

for sliding_binary in "${sliding_old_binary}" "${sliding_new_binary}"; do
  if [[ ! -x "${sliding_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${sliding_binary}" >&2
    exit 1
  fi
done
sliding_old_actual_sha256="$(sha256sum "${sliding_old_binary}" | awk '{print $1}')"
sliding_new_actual_sha256="$(sha256sum "${sliding_new_binary}" | awk '{print $1}')"
if [[ "${sliding_old_actual_sha256}" != "${sliding_old_expected_sha256}" ]]; then
  echo "Unexpected r45 SHA-256: ${sliding_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${sliding_new_actual_sha256}" != "${sliding_new_expected_sha256}" ]]; then
  echo "Unexpected r46 SHA-256: ${sliding_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${sliding_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi
if [[ "${sliding_stack_limit_kib}" =~ ^[0-9]+$ ]] &&
   (( sliding_stack_limit_kib < 256 )); then
  echo "Stack limit below the 256 KiB safety floor: ${sliding_stack_limit_kib}" >&2
  exit 1
fi

mkdir -p "${sliding_result_root}"
{
  echo "utc=${sliding_stamp}"
  echo "r45_binary=${sliding_old_binary}"
  echo "r45_sha256=${sliding_old_actual_sha256}"
  echo "sliding5_binary=${sliding_new_binary}"
  echo "sliding5_sha256=${sliding_new_actual_sha256}"
  echo "stack_limit_kib=${sliding_stack_limit_kib}"
  echo "eligible_layers=4"
  echo "eligible_output_elements=545664"
  echo "interior_output_elements=338688"
  echo "interior_depthwise_mac_fraction=0.2452"
  echo "interior_input_vectors_per_filter_row_r45=20"
  echo "interior_input_vectors_per_filter_row_r46=8"
  echo "labels=${sliding_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${sliding_result_root}/system.txt"

for sliding_arm in "${sliding_arms[@]}"; do
  sliding_variant="${sliding_arm%_[ab]}"
  case "${sliding_variant}" in
    r45) sliding_binary="${sliding_old_binary}" ;;
    sliding5) sliding_binary="${sliding_new_binary}" ;;
    *) echo "Unknown depthwise sliding-5x5 variant: ${sliding_variant}" >&2; exit 2 ;;
  esac
  sliding_arm_dir="${sliding_result_root}/${sliding_arm}"
  echo "ARM,${sliding_arm},binary=${sliding_binary}"
  env \
    BENCHMARK_MODEL="${sliding_binary}" \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${sliding_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${sliding_arm_dir}/${sliding_threads}t" \
    "${sliding_script_dir}/run_model_suite.sh" native "${sliding_threads}" &
  sliding_suite_pid=$!
  "${sliding_script_dir}/sample_a210_telemetry.sh" \
    "${sliding_suite_pid}" >"${sliding_arm_dir}.telemetry.log" &
  sliding_telemetry_pid=$!
  set +e
  wait "${sliding_suite_pid}"
  sliding_suite_status=$?
  wait "${sliding_telemetry_pid}"
  sliding_telemetry_status=$?
  set -e
  if [[ ${sliding_suite_status} -ne 0 || ${sliding_telemetry_status} -ne 0 ]]; then
    echo "A210 depthwise sliding-5x5 arm failed: ${sliding_arm}" >&2
    exit 1
  fi
  python3 "${sliding_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${sliding_arm_dir}" "${sliding_arm_dir}/summary.csv"
done

python3 "${sliding_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${sliding_result_root}" "${sliding_result_root}/pairs.csv" \
  --baseline r45 --threads "${sliding_threads}"
if ! awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${sliding_result_root}/pairs.csv"; then
  echo "A210 depthwise sliding-5x5 arms produced different outputs" >&2
  exit 1
fi

if [[ "${sliding_labels}" == "efficientnet_lite0_int8" ]]; then
  sliding_actual_output_sha256="$(sha256sum \
    "${sliding_result_root}/r45_a/${sliding_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${sliding_actual_output_sha256}" != "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${sliding_actual_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${sliding_result_root}"
