#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

pixels_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pixels_repo_root="$(cd "${pixels_script_dir}/.." && pwd)"
pixels_binary="${BENCHMARK_MODEL:-${pixels_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
pixels_threads="${A210_INT8_PIXELS_THREADS:-4}"
pixels_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
pixels_result_root="${A210_INT8_PIXELS_RESULT_ROOT:-${pixels_repo_root}/benchmark-results/a210-int8-pointwise-pixels-${pixels_stamp}}"
read -r -a pixels_arms <<<"${A210_INT8_PIXELS_ARMS:-auto_a p4_a p4_b auto_b}"

if [[ ! -x "${pixels_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${pixels_binary}" >&2
  exit 1
fi
if [[ "${pixels_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${pixels_result_root}"
{
  echo "utc=${pixels_stamp}"
  echo "benchmark_model=${pixels_binary}"
  echo "benchmark_sha256=$(sha256sum "${pixels_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${pixels_result_root}/system.txt"

for pixels_arm in "${pixels_arms[@]}"; do
  pixels_variant="${pixels_arm%_[ab]}"
  case "${pixels_variant}" in
    auto) pixels_count=0; pixels_fused=1 ;;
    p4) pixels_count=4; pixels_fused=1 ;;
    p6) pixels_count=6; pixels_fused=0 ;;
    *) echo "Unknown signed INT8 pointwise variant: ${pixels_variant}" >&2; exit 2 ;;
  esac
  pixels_arm_dir="${pixels_result_root}/${pixels_arm}"
  echo "ARM,${pixels_arm},pixels=${pixels_count},fused_requant=${pixels_fused}"
  env \
    TFLITE_RVV_INT8_POINTWISE_PIXELS="${pixels_count}" \
    TFLITE_RVV_POINTWISE_FUSED_REQUANT="${pixels_fused}" \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_REQUANT=1 \
    BENCHMARK_MODEL="${pixels_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="efficientnet_lite0_int8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${pixels_arm_dir}/${pixels_threads}t" \
    "${pixels_script_dir}/run_model_suite.sh" native "${pixels_threads}" &
  pixels_suite_pid=$!
  "${pixels_script_dir}/sample_a210_telemetry.sh" "${pixels_suite_pid}" \
    >"${pixels_arm_dir}.telemetry.log" &
  pixels_telemetry_pid=$!
  set +e
  wait "${pixels_suite_pid}"
  pixels_suite_status=$?
  wait "${pixels_telemetry_pid}"
  pixels_telemetry_status=$?
  set -e
  if [[ ${pixels_suite_status} -ne 0 || ${pixels_telemetry_status} -ne 0 ]]; then
    echo "A210 signed INT8 pointwise pixels arm failed: ${pixels_arm}" >&2
    exit 1
  fi
  python3 "${pixels_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${pixels_arm_dir}" "${pixels_arm_dir}/summary.csv"
done

python3 "${pixels_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${pixels_result_root}" "${pixels_result_root}/pairs.csv" \
  --baseline p4 --threads "${pixels_threads}"
echo "DONE,result_root=${pixels_result_root}"
