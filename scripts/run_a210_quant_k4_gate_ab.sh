#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

gate_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
gate_repo_root="$(cd "${gate_script_dir}/.." && pwd)"
gate_binary="${BENCHMARK_MODEL:-${gate_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
gate_threads="${A210_QUANT_K4_GATE_THREADS:-4}"
gate_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
gate_result_root="${A210_QUANT_K4_GATE_RESULT_ROOT:-${gate_repo_root}/benchmark-results/a210-quant-k4-gate-${gate_stamp}}"
gate_arms=(k2_a gate_a gate_b k2_b)

if [[ ! -x "${gate_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${gate_binary}" >&2
  exit 1
fi
if [[ "${gate_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${gate_result_root}"
{
  echo "utc=${gate_stamp}"
  echo "benchmark_model=${gate_binary}"
  echo "benchmark_sha256=$(sha256sum "${gate_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${gate_result_root}/system.txt"

for gate_arm in "${gate_arms[@]}"; do
  gate_variant="${gate_arm%_[ab]}"
  case "${gate_variant}" in
    k2) gate_unroll=2 ;;
    gate) gate_unroll=-1 ;;
    *) echo "Unknown quant K-unroll gate variant: ${gate_variant}" >&2; exit 2 ;;
  esac
  gate_arm_dir="${gate_result_root}/${gate_arm}"
  echo "ARM,${gate_arm},k_unroll=${gate_unroll}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL="${gate_unroll}" \
    TFLITE_RVV_POINTWISE_K_BLOCK=-1 \
    TFLITE_RVV_POINTWISE_FUSED_REQUANT=1 \
    TFLITE_RVV_POINTWISE_QUANT_PANEL_PACK=1 \
    TFLITE_RVV_QUANT_CHANNEL_SPLIT=-1 \
    TFLITE_RVV_REQUANT=1 \
    TFLITE_RVV_REQUANT_NEGATIVE_SHIFT=0 \
    TFLITE_RVV_UINT8_CENTER_INPUT=0 \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    BENCHMARK_MODEL="${gate_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_u8 mobilenet_v2_u8 efficientnet_lite0_int8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${gate_arm_dir}/${gate_threads}t" \
    "${gate_script_dir}/run_model_suite.sh" native "${gate_threads}" &
  gate_suite_pid=$!
  "${gate_script_dir}/sample_a210_telemetry.sh" "${gate_suite_pid}" \
    >"${gate_arm_dir}.telemetry.log" &
  gate_telemetry_pid=$!
  set +e
  wait "${gate_suite_pid}"
  gate_suite_status=$?
  wait "${gate_telemetry_pid}"
  gate_telemetry_status=$?
  set -e
  if [[ ${gate_suite_status} -ne 0 || ${gate_telemetry_status} -ne 0 ]]; then
    echo "A210 quantized K4-gate arm failed: ${gate_arm}" >&2
    exit 1
  fi
  python3 "${gate_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${gate_arm_dir}" "${gate_arm_dir}/summary.csv"
done

python3 "${gate_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${gate_result_root}" "${gate_result_root}/pairs.csv" \
  --baseline k2 --threads "${gate_threads}"
echo "DONE,result_root=${gate_result_root}"
