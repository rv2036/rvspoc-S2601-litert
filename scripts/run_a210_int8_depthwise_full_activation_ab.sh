#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

depth_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
depth_repo_root="$(cd "${depth_script_dir}/.." && pwd)"
depth_old_binary="${A210_DEPTHWISE_FULLACT_OLD_BINARY:-${depth_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-requant-quad-r42}"
depth_new_binary="${A210_DEPTHWISE_FULLACT_BINARY:-${depth_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-full-activation-r43}"
depth_old_expected_sha256="${A210_DEPTHWISE_FULLACT_OLD_SHA256:-b7ed4ece1f64540d95fba98ec7f1fa72a85527e998127e6e0dec42b662652795}"
depth_new_expected_sha256="${A210_DEPTHWISE_FULLACT_SHA256:-80ef507eb495266716a39da7870e068e6cddd6b723faf7eddf36f9535a689c00}"
depth_threads="${A210_DEPTHWISE_FULLACT_THREADS:-4}"
depth_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
depth_result_root="${A210_DEPTHWISE_FULLACT_RESULT_ROOT:-${depth_repo_root}/benchmark-results/a210-int8-depthwise-full-activation-${depth_stamp}}"
depth_labels="${A210_DEPTHWISE_FULLACT_LABELS:-efficientnet_lite0_int8}"
depth_arms=(r42_a fullact_a fullact_b r42_b)
depth_stack_limit_kib="$(ulimit -s)"

for depth_binary in "${depth_old_binary}" "${depth_new_binary}"; do
  if [[ ! -x "${depth_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${depth_binary}" >&2
    exit 1
  fi
done
depth_old_actual_sha256="$(sha256sum "${depth_old_binary}" | awk '{print $1}')"
depth_new_actual_sha256="$(sha256sum "${depth_new_binary}" | awk '{print $1}')"
if [[ "${depth_old_actual_sha256}" != "${depth_old_expected_sha256}" ]]; then
  echo "Unexpected r42 SHA-256: ${depth_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${depth_new_actual_sha256}" != "${depth_new_expected_sha256}" ]]; then
  echo "Unexpected r43 SHA-256: ${depth_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${depth_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi
if [[ "${depth_stack_limit_kib}" =~ ^[0-9]+$ ]] &&
   (( depth_stack_limit_kib < 256 )); then
  echo "Stack limit below the 256 KiB safety floor: ${depth_stack_limit_kib}" >&2
  exit 1
fi

mkdir -p "${depth_result_root}"
{
  echo "utc=${depth_stamp}"
  echo "r42_binary=${depth_old_binary}"
  echo "r42_sha256=${depth_old_actual_sha256}"
  echo "fullact_binary=${depth_new_binary}"
  echo "fullact_sha256=${depth_new_actual_sha256}"
  echo "stack_limit_kib=${depth_stack_limit_kib}"
  echo "target_signed_depthwise_layers=16"
  echo "uint8_depthwise_layers_untouched=30"
  echo "audited_nonfull_activation_layers=0"
  echo "efficientnet_removed_vector_clamps=288316"
  echo "labels=${depth_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${depth_result_root}/system.txt"

for depth_arm in "${depth_arms[@]}"; do
  depth_variant="${depth_arm%_[ab]}"
  case "${depth_variant}" in
    r42) depth_binary="${depth_old_binary}" ;;
    fullact) depth_binary="${depth_new_binary}" ;;
    *) echo "Unknown depthwise full-activation variant: ${depth_variant}" >&2; exit 2 ;;
  esac
  depth_arm_dir="${depth_result_root}/${depth_arm}"
  echo "ARM,${depth_arm},binary=${depth_binary}"
  env \
    BENCHMARK_MODEL="${depth_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${depth_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${depth_arm_dir}/${depth_threads}t" \
    "${depth_script_dir}/run_model_suite.sh" native "${depth_threads}" &
  depth_suite_pid=$!
  "${depth_script_dir}/sample_a210_telemetry.sh" \
    "${depth_suite_pid}" >"${depth_arm_dir}.telemetry.log" &
  depth_telemetry_pid=$!
  set +e
  wait "${depth_suite_pid}"
  depth_suite_status=$?
  wait "${depth_telemetry_pid}"
  depth_telemetry_status=$?
  set -e
  if [[ ${depth_suite_status} -ne 0 || ${depth_telemetry_status} -ne 0 ]]; then
    echo "A210 depthwise full-activation arm failed: ${depth_arm}" >&2
    exit 1
  fi
  python3 "${depth_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${depth_arm_dir}" "${depth_arm_dir}/summary.csv"
done

python3 "${depth_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${depth_result_root}" "${depth_result_root}/pairs.csv" \
  --baseline r42 --threads "${depth_threads}"
if ! awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${depth_result_root}/pairs.csv"; then
  echo "A210 depthwise full-activation arms produced different outputs" >&2
  exit 1
fi

if [[ "${depth_labels}" == "efficientnet_lite0_int8" ]]; then
  depth_actual_output_sha256="$(sha256sum \
    "${depth_result_root}/r42_a/${depth_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${depth_actual_output_sha256}" != "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${depth_actual_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${depth_result_root}"
