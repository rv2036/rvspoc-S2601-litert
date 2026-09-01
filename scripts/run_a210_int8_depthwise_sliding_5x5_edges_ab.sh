#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

edge_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
edge_repo_root="$(cd "${edge_script_dir}/.." && pwd)"
edge_old_binary="${A210_DEPTHWISE_SLIDING5_EDGES_OLD_BINARY:-${edge_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-sliding-5x5-r46}"
edge_new_binary="${A210_DEPTHWISE_SLIDING5_EDGES_BINARY:-${edge_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-depthwise-sliding-5x5-edges-r47}"
edge_old_expected_sha256="${A210_DEPTHWISE_SLIDING5_EDGES_OLD_SHA256:-e55dbc6f011d35483052a4863dd0d42e242d59f422d062789c89283ef5df0101}"
edge_new_expected_sha256="${A210_DEPTHWISE_SLIDING5_EDGES_SHA256:-d6acb19267883fe6b76e3dde4a98a58a7c25eab3f507e81947e8e17eec5c6c2b}"
edge_threads="${A210_DEPTHWISE_SLIDING5_EDGES_THREADS:-4}"
edge_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
edge_result_root="${A210_DEPTHWISE_SLIDING5_EDGES_RESULT_ROOT:-${edge_repo_root}/benchmark-results/a210-int8-depthwise-sliding-5x5-edges-${edge_stamp}}"
edge_labels="${A210_DEPTHWISE_SLIDING5_EDGES_LABELS:-efficientnet_lite0_int8}"
edge_arms=(r46_a edges_a edges_b r46_b)
edge_stack_limit_kib="$(ulimit -s)"

for edge_binary in "${edge_old_binary}" "${edge_new_binary}"; do
  if [[ ! -x "${edge_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${edge_binary}" >&2
    exit 1
  fi
done
edge_old_actual_sha256="$(sha256sum "${edge_old_binary}" | awk '{print $1}')"
edge_new_actual_sha256="$(sha256sum "${edge_new_binary}" | awk '{print $1}')"
if [[ "${edge_old_actual_sha256}" != "${edge_old_expected_sha256}" ]]; then
  echo "Unexpected r46 SHA-256: ${edge_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${edge_new_actual_sha256}" != "${edge_new_expected_sha256}" ]]; then
  echo "Unexpected r47 SHA-256: ${edge_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${edge_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi
if [[ "${edge_stack_limit_kib}" =~ ^[0-9]+$ ]] &&
   (( edge_stack_limit_kib < 256 )); then
  echo "Stack limit below the 256 KiB safety floor: ${edge_stack_limit_kib}" >&2
  exit 1
fi

mkdir -p "${edge_result_root}"
{
  echo "utc=${edge_stamp}"
  echo "r46_binary=${edge_old_binary}"
  echo "r46_sha256=${edge_old_actual_sha256}"
  echo "edges_binary=${edge_new_binary}"
  echo "edges_sha256=${edge_new_actual_sha256}"
  echo "stack_limit_kib=${edge_stack_limit_kib}"
  echo "eligible_layers=7"
  echo "eligible_output_elements=715008"
  echo "eligible_signed_depthwise_output_fraction=0.3100"
  echo "eligible_signed_depthwise_mac_fraction=0.5176"
  echo "horizontal_tile_coverage=all"
  echo "labels=${edge_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${edge_result_root}/system.txt"

for edge_arm in "${edge_arms[@]}"; do
  edge_variant="${edge_arm%_[ab]}"
  case "${edge_variant}" in
    r46) edge_binary="${edge_old_binary}" ;;
    edges) edge_binary="${edge_new_binary}" ;;
    *) echo "Unknown depthwise sliding-5x5 edge variant: ${edge_variant}" >&2; exit 2 ;;
  esac
  edge_arm_dir="${edge_result_root}/${edge_arm}"
  echo "ARM,${edge_arm},binary=${edge_binary}"
  env \
    BENCHMARK_MODEL="${edge_binary}" \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${edge_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${edge_arm_dir}/${edge_threads}t" \
    "${edge_script_dir}/run_model_suite.sh" native "${edge_threads}" &
  edge_suite_pid=$!
  "${edge_script_dir}/sample_a210_telemetry.sh" \
    "${edge_suite_pid}" >"${edge_arm_dir}.telemetry.log" &
  edge_telemetry_pid=$!
  set +e
  wait "${edge_suite_pid}"
  edge_suite_status=$?
  wait "${edge_telemetry_pid}"
  edge_telemetry_status=$?
  set -e
  if [[ ${edge_suite_status} -ne 0 || ${edge_telemetry_status} -ne 0 ]]; then
    echo "A210 depthwise sliding-5x5 edge arm failed: ${edge_arm}" >&2
    exit 1
  fi
  python3 "${edge_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${edge_arm_dir}" "${edge_arm_dir}/summary.csv"
done

python3 "${edge_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${edge_result_root}" "${edge_result_root}/pairs.csv" \
  --baseline r46 --threads "${edge_threads}"
if ! awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${edge_result_root}/pairs.csv"; then
  echo "A210 depthwise sliding-5x5 edge arms produced different outputs" >&2
  exit 1
fi

if [[ "${edge_labels}" == "efficientnet_lite0_int8" ]]; then
  edge_actual_output_sha256="$(sha256sum \
    "${edge_result_root}/r46_a/${edge_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${edge_actual_output_sha256}" != "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${edge_actual_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${edge_result_root}"
