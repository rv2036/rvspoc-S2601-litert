#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

k4_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
k4_repo_root="$(cd "${k4_script_dir}/.." && pwd)"
k4_binary="${BENCHMARK_MODEL:-${k4_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
k4_threads="${A210_QUANT_K4_THREADS:-4}"
k4_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
k4_result_root="${A210_QUANT_K4_RESULT_ROOT:-${k4_repo_root}/benchmark-results/a210-quant-k4-${k4_stamp}}"
k4_arms=(k2_a k4_a k4_b k2_b)

if [[ ! -x "${k4_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${k4_binary}" >&2
  exit 1
fi
if [[ "${k4_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${k4_result_root}"
{
  echo "utc=${k4_stamp}"
  echo "benchmark_model=${k4_binary}"
  echo "benchmark_sha256=$(sha256sum "${k4_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${k4_result_root}/system.txt"

for k4_arm in "${k4_arms[@]}"; do
  k4_variant="${k4_arm%_[ab]}"
  case "${k4_variant}" in
    k2) k4_unroll=2 ;;
    k4) k4_unroll=4 ;;
    *) echo "Unknown quant K-unroll variant: ${k4_variant}" >&2; exit 2 ;;
  esac
  k4_arm_dir="${k4_result_root}/${k4_arm}"
  echo "ARM,${k4_arm},k_unroll=${k4_unroll}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL="${k4_unroll}" \
    TFLITE_RVV_POINTWISE_K_BLOCK=-1 \
    TFLITE_RVV_POINTWISE_FUSED_REQUANT=1 \
    TFLITE_RVV_POINTWISE_QUANT_PANEL_PACK=1 \
    TFLITE_RVV_QUANT_CHANNEL_SPLIT=-1 \
    TFLITE_RVV_REQUANT=1 \
    TFLITE_RVV_REQUANT_NEGATIVE_SHIFT=0 \
    TFLITE_RVV_UINT8_CENTER_INPUT=0 \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    BENCHMARK_MODEL="${k4_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_u8 mobilenet_v2_u8 efficientnet_lite0_int8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${k4_arm_dir}/${k4_threads}t" \
    "${k4_script_dir}/run_model_suite.sh" native "${k4_threads}" &
  k4_suite_pid=$!
  "${k4_script_dir}/sample_a210_telemetry.sh" "${k4_suite_pid}" \
    >"${k4_arm_dir}.telemetry.log" &
  k4_telemetry_pid=$!
  set +e
  wait "${k4_suite_pid}"
  k4_suite_status=$?
  wait "${k4_telemetry_pid}"
  k4_telemetry_status=$?
  set -e
  if [[ ${k4_suite_status} -ne 0 || ${k4_telemetry_status} -ne 0 ]]; then
    echo "A210 quantized K-unroll arm failed: ${k4_arm}" >&2
    exit 1
  fi
  python3 "${k4_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${k4_arm_dir}" "${k4_arm_dir}/summary.csv"
done

python3 "${k4_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${k4_result_root}" "${k4_result_root}/pairs.csv" \
  --baseline k2 --threads "${k4_threads}"
echo "DONE,result_root=${k4_result_root}"
