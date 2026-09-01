#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

width7_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
width7_repo_root="$(cd "${width7_script_dir}/.." && pwd)"
width7_old_binary="${A210_DEPTHWISE_WIDTH7_OLD_BINARY:-${width7_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-sliding-5x5-edges-r47}"
width7_new_binary="${A210_DEPTHWISE_WIDTH7_BINARY:-${width7_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-width7-r48}"
width7_old_expected_sha256="${A210_DEPTHWISE_WIDTH7_OLD_SHA256:-d6acb19267883fe6b76e3dde4a98a58a7c25eab3f507e81947e8e17eec5c6c2b}"
width7_new_expected_sha256="${A210_DEPTHWISE_WIDTH7_SHA256:-b1918b695fa9abe52d4619995bd2a4cfeaa241226b6cddb2d9da3c99577384a3}"
width7_threads="${A210_DEPTHWISE_WIDTH7_THREADS:-4}"
width7_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
width7_result_root="${A210_DEPTHWISE_WIDTH7_RESULT_ROOT:-${width7_repo_root}/benchmark-results/a210-int8-depthwise-width7-${width7_stamp}}"
width7_labels="${A210_DEPTHWISE_WIDTH7_LABELS:-efficientnet_lite0_int8}"
width7_arms=(r47_a width7_a width7_b r47_b)
width7_stack_limit_kib="$(ulimit -s)"

for width7_binary in "${width7_old_binary}" "${width7_new_binary}"; do
  if [[ ! -x "${width7_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${width7_binary}" >&2
    exit 1
  fi
done
width7_old_actual_sha256="$(sha256sum "${width7_old_binary}" | awk '{print $1}')"
width7_new_actual_sha256="$(sha256sum "${width7_new_binary}" | awk '{print $1}')"
if [[ "${width7_old_actual_sha256}" != "${width7_old_expected_sha256}" ]]; then
  echo "Unexpected r47 SHA-256: ${width7_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${width7_new_actual_sha256}" != "${width7_new_expected_sha256}" ]]; then
  echo "Unexpected r48 SHA-256: ${width7_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${width7_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi
if [[ "${width7_stack_limit_kib}" =~ ^[0-9]+$ ]] &&
   (( width7_stack_limit_kib < 256 )); then
  echo "Stack limit below the 256 KiB safety floor: ${width7_stack_limit_kib}" >&2
  exit 1
fi

mkdir -p "${width7_result_root}"
{
  echo "utc=${width7_stamp}"
  echo "r47_binary=${width7_old_binary}"
  echo "r47_sha256=${width7_old_actual_sha256}"
  echo "width7_binary=${width7_new_binary}"
  echo "width7_sha256=${width7_new_actual_sha256}"
  echo "stack_limit_kib=${width7_stack_limit_kib}"
  echo "eligible_layers=3"
  echo "eligible_output_elements=169344"
  echo "eligible_signed_depthwise_output_fraction=0.0734"
  echo "eligible_signed_depthwise_mac_fraction=0.1226"
  echo "labels=${width7_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${width7_result_root}/system.txt"

for width7_arm in "${width7_arms[@]}"; do
  width7_variant="${width7_arm%_[ab]}"
  case "${width7_variant}" in
    r47) width7_binary="${width7_old_binary}" ;;
    width7) width7_binary="${width7_new_binary}" ;;
    *) echo "Unknown depthwise width-7 variant: ${width7_variant}" >&2; exit 2 ;;
  esac
  width7_arm_dir="${width7_result_root}/${width7_arm}"
  echo "ARM,${width7_arm},binary=${width7_binary}"
  env \
    BENCHMARK_MODEL="${width7_binary}" \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${width7_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${width7_arm_dir}/${width7_threads}t" \
    "${width7_script_dir}/run_model_suite.sh" native "${width7_threads}" &
  width7_suite_pid=$!
  "${width7_script_dir}/sample_a210_telemetry.sh" \
    "${width7_suite_pid}" >"${width7_arm_dir}.telemetry.log" &
  width7_telemetry_pid=$!
  set +e
  wait "${width7_suite_pid}"
  width7_suite_status=$?
  wait "${width7_telemetry_pid}"
  width7_telemetry_status=$?
  set -e
  if [[ ${width7_suite_status} -ne 0 || ${width7_telemetry_status} -ne 0 ]]; then
    echo "A210 depthwise width-7 arm failed: ${width7_arm}" >&2
    exit 1
  fi
  python3 "${width7_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${width7_arm_dir}" "${width7_arm_dir}/summary.csv"
done

python3 "${width7_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${width7_result_root}" "${width7_result_root}/pairs.csv" \
  --baseline r47 --threads "${width7_threads}"
if ! awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${width7_result_root}/pairs.csv"; then
  echo "A210 depthwise width-7 arms produced different outputs" >&2
  exit 1
fi

if [[ "${width7_labels}" == "efficientnet_lite0_int8" ]]; then
  width7_actual_output_sha256="$(sha256sum \
    "${width7_result_root}/r47_a/${width7_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${width7_actual_output_sha256}" != "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${width7_actual_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${width7_result_root}"
