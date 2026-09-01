#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

lmul_pixels_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lmul_pixels_repo_root="$(cd "${lmul_pixels_script_dir}/.." && pwd)"
lmul_pixels_binary="${BENCHMARK_MODEL:-${lmul_pixels_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
lmul_pixels_threads="${A210_LMUL8_PIXELS_THREADS:-4}"
lmul_pixels_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
lmul_pixels_result_root="${A210_LMUL8_PIXELS_RESULT_ROOT:-${lmul_pixels_repo_root}/benchmark-results/a210-f32-lmul8-pixels-${lmul_pixels_stamp}}"
lmul_pixels_arms=(pixels3_a pixels2_a pixels2_b pixels3_b)

if [[ ! -x "${lmul_pixels_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${lmul_pixels_binary}" >&2
  exit 1
fi
if [[ "${lmul_pixels_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${lmul_pixels_result_root}"
{
  echo "utc=${lmul_pixels_stamp}"
  echo "benchmark_model=${lmul_pixels_binary}"
  echo "benchmark_sha256=$(sha256sum "${lmul_pixels_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${lmul_pixels_result_root}/system.txt"

for lmul_pixels_arm in "${lmul_pixels_arms[@]}"; do
  lmul_pixels_variant="${lmul_pixels_arm%_[ab]}"
  case "${lmul_pixels_variant}" in
    pixels2) lmul_pixels_count=2 ;;
    pixels3) lmul_pixels_count=3 ;;
  esac
  lmul_pixels_arm_dir="${lmul_pixels_result_root}/${lmul_pixels_arm}"
  echo "ARM,${lmul_pixels_arm},pixels=${lmul_pixels_count}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL=-1 \
    TFLITE_RVV_POINTWISE_K_BLOCK=-1 \
    TFLITE_RVV_POINTWISE_F32_PARTITION=-1 \
    TFLITE_RVV_POINTWISE_F32_CACHE_LMUL=8 \
    TFLITE_RVV_POINTWISE_F32_LMUL8_PIXELS="${lmul_pixels_count}" \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    BENCHMARK_MODEL="${lmul_pixels_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_fp32 mobilenet_v2_fp32 efficientnet_lite0_fp32" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${lmul_pixels_arm_dir}/${lmul_pixels_threads}t" \
    "${lmul_pixels_script_dir}/run_model_suite.sh" native \
      "${lmul_pixels_threads}" &
  lmul_pixels_suite_pid=$!
  "${lmul_pixels_script_dir}/sample_a210_telemetry.sh" \
    "${lmul_pixels_suite_pid}" >"${lmul_pixels_arm_dir}.telemetry.log" &
  lmul_pixels_telemetry_pid=$!
  set +e
  wait "${lmul_pixels_suite_pid}"
  lmul_pixels_suite_status=$?
  wait "${lmul_pixels_telemetry_pid}"
  lmul_pixels_telemetry_status=$?
  set -e
  if [[ ${lmul_pixels_suite_status} -ne 0 ||
        ${lmul_pixels_telemetry_status} -ne 0 ]]; then
    echo "A210 LMUL8 pixel arm failed: ${lmul_pixels_arm}" >&2
    exit 1
  fi
  python3 "${lmul_pixels_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${lmul_pixels_arm_dir}" "${lmul_pixels_arm_dir}/summary.csv"
done

python3 "${lmul_pixels_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${lmul_pixels_result_root}" "${lmul_pixels_result_root}/pairs.csv" \
  --baseline pixels2 --threads "${lmul_pixels_threads}"
echo "DONE,result_root=${lmul_pixels_result_root}"
