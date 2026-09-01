#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

edges_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
edges_repo_root="$(cd "${edges_script_dir}/.." && pwd)"
edges_old_binary="${A210_DEPTHWISE_EDGES_EXACT_OLD_BINARY:-${edges_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-tail2-r50}"
edges_new_binary="${A210_DEPTHWISE_EDGES_EXACT_BINARY:-${edges_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-edges-exact-r51}"
edges_old_expected_sha256="${A210_DEPTHWISE_EDGES_EXACT_OLD_SHA256:-5e118d006cb887637c2cdcd0b7d9afb60205d98e4c3117277227b780397daec5}"
edges_new_expected_sha256="${A210_DEPTHWISE_EDGES_EXACT_SHA256:-5fb67e9bb181a8f0ddc02e159cd61d4f3ed5d16bd2057a5d43f5e8565c2cc2cf}"
edges_threads="${A210_DEPTHWISE_EDGES_EXACT_THREADS:-4}"
edges_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
edges_result_root="${A210_DEPTHWISE_EDGES_EXACT_RESULT_ROOT:-${edges_repo_root}/benchmark-results/a210-int8-depthwise-edges-exact-${edges_stamp}}"
edges_labels="${A210_DEPTHWISE_EDGES_EXACT_LABELS:-efficientnet_lite0_int8}"
edges_arms=(r50_a edges_exact_a edges_exact_b r50_b)
edges_stack_limit_kib="$(ulimit -s)"

for edges_binary in "${edges_old_binary}" "${edges_new_binary}"; do
  if [[ ! -x "${edges_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${edges_binary}" >&2
    exit 1
  fi
done
edges_old_actual_sha256="$(sha256sum "${edges_old_binary}" | awk '{print $1}')"
edges_new_actual_sha256="$(sha256sum "${edges_new_binary}" | awk '{print $1}')"
if [[ "${edges_old_actual_sha256}" != "${edges_old_expected_sha256}" ]]; then
  echo "Unexpected r50 SHA-256: ${edges_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${edges_new_actual_sha256}" != "${edges_new_expected_sha256}" ]]; then
  echo "Unexpected r51 SHA-256: ${edges_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${edges_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi
if [[ "${edges_stack_limit_kib}" =~ ^[0-9]+$ ]] &&
   (( edges_stack_limit_kib < 256 )); then
  echo "Stack limit below the 256 KiB safety floor: ${edges_stack_limit_kib}" >&2
  exit 1
fi

mkdir -p "${edges_result_root}"
{
  echo "utc=${edges_stamp}"
  echo "r50_binary=${edges_old_binary}"
  echo "r50_sha256=${edges_old_actual_sha256}"
  echo "edges_exact_binary=${edges_new_binary}"
  echo "edges_exact_sha256=${edges_new_actual_sha256}"
  echo "stack_limit_kib=${edges_stack_limit_kib}"
  echo "eligible_layers=4"
  echo "eligible_output_elements=545664"
  echo "eligible_signed_depthwise_output_fraction=0.2366"
  echo "eligible_signed_depthwise_mac_fraction=0.3950"
  echo "labels=${edges_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-100}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${edges_result_root}/system.txt"

for edges_arm in "${edges_arms[@]}"; do
  edges_variant="${edges_arm%_[ab]}"
  case "${edges_variant}" in
    r50) edges_binary="${edges_old_binary}" ;;
    edges_exact) edges_binary="${edges_new_binary}" ;;
    *) echo "Unknown depthwise exact-edges variant: ${edges_variant}" >&2; exit 2 ;;
  esac
  edges_arm_dir="${edges_result_root}/${edges_arm}"
  echo "ARM,${edges_arm},binary=${edges_binary}"
  env \
    BENCHMARK_MODEL="${edges_binary}" \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${edges_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-100}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${edges_arm_dir}/${edges_threads}t" \
    "${edges_script_dir}/run_model_suite.sh" native "${edges_threads}" &
  edges_suite_pid=$!
  "${edges_script_dir}/sample_a210_telemetry.sh" \
    "${edges_suite_pid}" >"${edges_arm_dir}.telemetry.log" &
  edges_telemetry_pid=$!
  set +e
  wait "${edges_suite_pid}"
  edges_suite_status=$?
  wait "${edges_telemetry_pid}"
  edges_telemetry_status=$?
  set -e
  if [[ ${edges_suite_status} -ne 0 || ${edges_telemetry_status} -ne 0 ]]; then
    echo "A210 depthwise exact-edges arm failed: ${edges_arm}" >&2
    exit 1
  fi
  python3 "${edges_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${edges_arm_dir}" "${edges_arm_dir}/summary.csv"
done

python3 "${edges_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${edges_result_root}" "${edges_result_root}/pairs.csv" \
  --baseline r50 --threads "${edges_threads}"
if ! awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${edges_result_root}/pairs.csv"; then
  echo "A210 depthwise exact-edges arms produced different outputs" >&2
  exit 1
fi

if [[ "${edges_labels}" == "efficientnet_lite0_int8" ]]; then
  edges_actual_output_sha256="$(sha256sum \
    "${edges_result_root}/r50_a/${edges_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${edges_actual_output_sha256}" != "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${edges_actual_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${edges_result_root}"
