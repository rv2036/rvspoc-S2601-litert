#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

slide_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
slide_repo_root="$(cd "${slide_script_dir}/.." && pwd)"
slide_binary="${BENCHMARK_MODEL:-${slide_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
slide_threads="${A210_F32_SLIDE_THREADS:-4}"
slide_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
slide_result_root="${A210_F32_SLIDE_RESULT_ROOT:-${slide_repo_root}/benchmark-results/a210-f32-depthwise-slide-x2-${slide_stamp}}"
slide_arms=(tile1_a tile2_a tile2_b tile1_b)

if [[ ! -x "${slide_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${slide_binary}" >&2
  exit 1
fi
if [[ "${slide_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${slide_result_root}"
{
  echo "utc=${slide_stamp}"
  echo "benchmark_model=${slide_binary}"
  echo "benchmark_sha256=$(sha256sum "${slide_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${slide_result_root}/system.txt"

for slide_arm in "${slide_arms[@]}"; do
  slide_variant="${slide_arm%_[ab]}"
  case "${slide_variant}" in
    tile1) slide_x_tile=1 ;;
    tile2) slide_x_tile=2 ;;
    *) echo "Unknown slide variant: ${slide_variant}" >&2; exit 2 ;;
  esac
  slide_arm_dir="${slide_result_root}/${slide_arm}"
  echo "ARM,${slide_arm},x_tile=${slide_x_tile}"
  env \
    TFLITE_RVV_DEPTHWISE=1 \
    TFLITE_RVV_DEPTHWISE_X_TILE="${slide_x_tile}" \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    BENCHMARK_MODEL="${slide_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_fp32 mobilenet_v2_fp32" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${slide_arm_dir}/${slide_threads}t" \
    "${slide_script_dir}/run_model_suite.sh" native "${slide_threads}" &
  slide_suite_pid=$!
  "${slide_script_dir}/sample_a210_telemetry.sh" "${slide_suite_pid}" \
    >"${slide_arm_dir}.telemetry.log" &
  slide_telemetry_pid=$!
  set +e
  wait "${slide_suite_pid}"
  slide_suite_status=$?
  wait "${slide_telemetry_pid}"
  slide_telemetry_status=$?
  set -e
  if [[ ${slide_suite_status} -ne 0 || ${slide_telemetry_status} -ne 0 ]]; then
    echo "A210 FP32 depthwise slide-x2 arm failed: ${slide_arm}" >&2
    exit 1
  fi
  python3 "${slide_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${slide_arm_dir}" "${slide_arm_dir}/summary.csv"
done

python3 "${slide_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${slide_result_root}" "${slide_result_root}/pairs.csv" \
  --baseline tile1 --threads "${slide_threads}"
echo "DONE,result_root=${slide_result_root}"
