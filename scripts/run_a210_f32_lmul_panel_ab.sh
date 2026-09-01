#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

lmul_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lmul_repo_root="$(cd "${lmul_script_dir}/.." && pwd)"
lmul_binary="${BENCHMARK_MODEL:-${lmul_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
lmul_threads="${A210_F32_LMUL_THREADS:-4}"
lmul_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
lmul_result_root="${A210_F32_LMUL_RESULT_ROOT:-${lmul_repo_root}/benchmark-results/a210-f32-lmul-panel-${lmul_stamp}}"
lmul_arms=(lmul8_a lmul4_a lmul4_b lmul8_b)

if [[ ! -x "${lmul_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${lmul_binary}" >&2
  exit 1
fi

mkdir -p "${lmul_result_root}"
{
  echo "utc=${lmul_stamp}"
  echo "benchmark_model=${lmul_binary}"
  echo "benchmark_sha256=$(sha256sum "${lmul_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${lmul_result_root}/system.txt"

for lmul_arm in "${lmul_arms[@]}"; do
  lmul_variant="${lmul_arm%_[ab]}"
  case "${lmul_variant}" in
    lmul8) lmul_value=8 ;;
    lmul4) lmul_value=4 ;;
    *) echo "Unknown FP32 LMUL variant: ${lmul_variant}" >&2; exit 2 ;;
  esac
  lmul_arm_dir="${lmul_result_root}/${lmul_arm}"
  echo "ARM,${lmul_arm},cache_lmul=${lmul_value}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_BLOCK=-1 \
    TFLITE_RVV_POINTWISE_F32_CACHE_LMUL="${lmul_value}" \
    TFLITE_RVV_POINTWISE_F32_LMUL8_PIXELS=3 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PACK=1 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PARTIAL=0 \
    BENCHMARK_MODEL="${lmul_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_fp32 mobilenet_v2_fp32 efficientnet_lite0_fp32" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${lmul_arm_dir}/${lmul_threads}t" \
    "${lmul_script_dir}/run_model_suite.sh" native "${lmul_threads}" &
  lmul_suite_pid=$!
  "${lmul_script_dir}/sample_a210_telemetry.sh" "${lmul_suite_pid}" \
    >"${lmul_arm_dir}.telemetry.log" &
  lmul_telemetry_pid=$!
  set +e
  wait "${lmul_suite_pid}"
  lmul_suite_status=$?
  wait "${lmul_telemetry_pid}"
  lmul_telemetry_status=$?
  set -e
  if [[ ${lmul_suite_status} -ne 0 || ${lmul_telemetry_status} -ne 0 ]]; then
    echo "A210 FP32 LMUL arm failed: ${lmul_arm}" >&2
    exit 1
  fi
  python3 "${lmul_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${lmul_arm_dir}" "${lmul_arm_dir}/summary.csv"
done

python3 "${lmul_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${lmul_result_root}" "${lmul_result_root}/pairs.csv" \
  --baseline lmul8 --threads "${lmul_threads}"
echo "DONE,result_root=${lmul_result_root}"
