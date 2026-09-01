#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

quant_panel_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
quant_panel_repo_root="$(cd "${quant_panel_script_dir}/.." && pwd)"
quant_panel_binary="${BENCHMARK_MODEL:-${quant_panel_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
quant_panel_threads="${A210_QUANT_PANEL_THREADS:-4}"
quant_panel_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
quant_panel_result_root="${A210_QUANT_PANEL_RESULT_ROOT:-${quant_panel_repo_root}/benchmark-results/a210-quant-panel-pack-${quant_panel_stamp}}"
quant_panel_arms=(quant_panel_on_a quant_panel_off_a quant_panel_off_b quant_panel_on_b)

if [[ ! -x "${quant_panel_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${quant_panel_binary}" >&2
  exit 1
fi
if [[ "${quant_panel_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${quant_panel_result_root}"
{
  echo "utc=${quant_panel_stamp}"
  echo "benchmark_model=${quant_panel_binary}"
  echo "benchmark_sha256=$(sha256sum "${quant_panel_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${quant_panel_result_root}/system.txt"

for quant_panel_arm in "${quant_panel_arms[@]}"; do
  quant_panel_variant="${quant_panel_arm%_[ab]}"
  case "${quant_panel_variant}" in
    quant_panel_off) quant_panel_enabled=0 ;;
    quant_panel_on) quant_panel_enabled=1 ;;
  esac
  quant_panel_arm_dir="${quant_panel_result_root}/${quant_panel_arm}"
  echo "ARM,${quant_panel_arm},quant_panel_pack=${quant_panel_enabled}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL=-1 \
    TFLITE_RVV_POINTWISE_K_BLOCK=-1 \
    TFLITE_RVV_POINTWISE_FUSED_REQUANT=1 \
    TFLITE_RVV_POINTWISE_QUANT_PANEL_PACK="${quant_panel_enabled}" \
    TFLITE_RVV_REQUANT=1 \
    TFLITE_RVV_REQUANT_NEGATIVE_SHIFT=0 \
    TFLITE_RVV_UINT8_CENTER_INPUT=0 \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    BENCHMARK_MODEL="${quant_panel_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_u8 mobilenet_v2_u8 efficientnet_lite0_int8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${quant_panel_arm_dir}/${quant_panel_threads}t" \
    "${quant_panel_script_dir}/run_model_suite.sh" native \
    "${quant_panel_threads}" &
  quant_panel_suite_pid=$!
  "${quant_panel_script_dir}/sample_a210_telemetry.sh" \
    "${quant_panel_suite_pid}" >"${quant_panel_arm_dir}.telemetry.log" &
  quant_panel_telemetry_pid=$!
  set +e
  wait "${quant_panel_suite_pid}"
  quant_panel_suite_status=$?
  wait "${quant_panel_telemetry_pid}"
  quant_panel_telemetry_status=$?
  set -e
  if [[ ${quant_panel_suite_status} -ne 0 ||
        ${quant_panel_telemetry_status} -ne 0 ]]; then
    echo "A210 quantized panel-pack arm failed: ${quant_panel_arm}" >&2
    exit 1
  fi
  python3 "${quant_panel_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${quant_panel_arm_dir}" "${quant_panel_arm_dir}/summary.csv"
done

python3 "${quant_panel_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${quant_panel_result_root}" "${quant_panel_result_root}/pairs.csv" \
  --baseline quant_panel_off --threads "${quant_panel_threads}"
echo "DONE,result_root=${quant_panel_result_root}"
