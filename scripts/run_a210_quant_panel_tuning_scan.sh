#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

scan_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
scan_repo_root="$(cd "${scan_script_dir}/.." && pwd)"
scan_binary="${BENCHMARK_MODEL:-${scan_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
scan_threads="${A210_QUANT_TUNING_THREADS:-4}"
scan_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
scan_result_root="${A210_QUANT_TUNING_RESULT_ROOT:-${scan_repo_root}/benchmark-results/a210-quant-panel-tuning-${scan_stamp}}"
scan_variants=(auto k1 k2 split0 split1 prefetch4 prefetch8 prefetch16 prefetch32)
scan_arms=()
for scan_variant in "${scan_variants[@]}"; do
  scan_arms+=("${scan_variant}_a")
done
for ((scan_index=${#scan_variants[@]} - 1; scan_index >= 0; --scan_index)); do
  scan_arms+=("${scan_variants[${scan_index}]}_b")
done

if [[ ! -x "${scan_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${scan_binary}" >&2
  exit 1
fi
if [[ "${scan_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${scan_result_root}"
{
  echo "utc=${scan_stamp}"
  echo "benchmark_model=${scan_binary}"
  echo "benchmark_sha256=$(sha256sum "${scan_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "variants=${scan_variants[*]}"
} >"${scan_result_root}/system.txt"

for scan_arm in "${scan_arms[@]}"; do
  scan_variant="${scan_arm%_[ab]}"
  scan_k_unroll=-1
  scan_channel_split=-1
  scan_prefetch=0
  case "${scan_variant}" in
    auto) ;;
    k1) scan_k_unroll=1 ;;
    k2) scan_k_unroll=2 ;;
    split0) scan_channel_split=0 ;;
    split1) scan_channel_split=1 ;;
    prefetch4) scan_prefetch=4 ;;
    prefetch8) scan_prefetch=8 ;;
    prefetch16) scan_prefetch=16 ;;
    prefetch32) scan_prefetch=32 ;;
    *) echo "Unknown scan variant: ${scan_variant}" >&2; exit 2 ;;
  esac
  scan_arm_dir="${scan_result_root}/${scan_arm}"
  echo "ARM,${scan_arm},k_unroll=${scan_k_unroll},channel_split=${scan_channel_split},prefetch=${scan_prefetch}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL="${scan_k_unroll}" \
    TFLITE_RVV_POINTWISE_K_BLOCK=-1 \
    TFLITE_RVV_POINTWISE_FUSED_REQUANT=1 \
    TFLITE_RVV_POINTWISE_QUANT_PANEL_PACK=1 \
    TFLITE_RVV_QUANT_CHANNEL_SPLIT="${scan_channel_split}" \
    TFLITE_RVV_REQUANT=1 \
    TFLITE_RVV_REQUANT_NEGATIVE_SHIFT=0 \
    TFLITE_RVV_UINT8_CENTER_INPUT=0 \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    TFLITE_RVV_POINTWISE_PREFETCH="${scan_prefetch}" \
    BENCHMARK_MODEL="${scan_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_u8 mobilenet_v2_u8 efficientnet_lite0_int8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${scan_arm_dir}/${scan_threads}t" \
    "${scan_script_dir}/run_model_suite.sh" native "${scan_threads}" &
  scan_suite_pid=$!
  "${scan_script_dir}/sample_a210_telemetry.sh" "${scan_suite_pid}" \
    >"${scan_arm_dir}.telemetry.log" &
  scan_telemetry_pid=$!
  set +e
  wait "${scan_suite_pid}"
  scan_suite_status=$?
  wait "${scan_telemetry_pid}"
  scan_telemetry_status=$?
  set -e
  if [[ ${scan_suite_status} -ne 0 || ${scan_telemetry_status} -ne 0 ]]; then
    echo "A210 quantized panel tuning arm failed: ${scan_arm}" >&2
    exit 1
  fi
  python3 "${scan_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${scan_arm_dir}" "${scan_arm_dir}/summary.csv"
done

python3 "${scan_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${scan_result_root}" "${scan_result_root}/pairs.csv" \
  --baseline auto --threads "${scan_threads}"
echo "DONE,result_root=${scan_result_root}"
