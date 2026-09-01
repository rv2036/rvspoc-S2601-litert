#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

pixels_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pixels_repo_root="$(cd "${pixels_script_dir}/.." && pwd)"
pixels_binary="${BENCHMARK_MODEL:-${pixels_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
pixels_threads="${A210_POINTWISE_PIXELS_THREADS:-4}"
pixels_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
pixels_result_root="${A210_POINTWISE_PIXELS_RESULT_ROOT:-${pixels_repo_root}/benchmark-results/a210-u8-pointwise-pixels-${pixels_stamp}}"
read -r -a pixels_variants <<<"${A210_POINTWISE_PIXELS_VARIANTS:-accepted adaptive p7}"
pixels_arms=()
for pixels_variant in "${pixels_variants[@]}"; do
  pixels_arms+=("${pixels_variant}_a")
done
for ((pixels_index=${#pixels_variants[@]} - 1; pixels_index >= 0; --pixels_index)); do
  pixels_arms+=("${pixels_variants[${pixels_index}]}_b")
done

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
  echo "variants=${pixels_variants[*]}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${pixels_result_root}/system.txt"

for pixels_arm in "${pixels_arms[@]}"; do
  pixels_variant="${pixels_arm%_[ab]}"
  case "${pixels_variant}" in
    accepted) pixels_value=0 ;;
    adaptive) pixels_value=-1 ;;
    p5) pixels_value=5 ;;
    p6) pixels_value=6 ;;
    p7) pixels_value=7 ;;
    *) echo "Unknown pointwise pixels variant: ${pixels_variant}" >&2; exit 2 ;;
  esac
  pixels_arm_dir="${pixels_result_root}/${pixels_arm}"
  echo "ARM,${pixels_arm},pixels=${pixels_value}"
  env \
    TFLITE_RVV_UINT8_POINTWISE_PIXELS="${pixels_value}" \
    BENCHMARK_MODEL="${pixels_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_u8 mobilenet_v2_u8 efficientnet_lite0_int8" \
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
    echo "A210 pointwise pixels arm failed: ${pixels_arm}" >&2
    exit 1
  fi
  python3 "${pixels_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${pixels_arm_dir}" "${pixels_arm_dir}/summary.csv"
done

python3 "${pixels_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${pixels_result_root}" "${pixels_result_root}/pairs.csv" \
  --baseline accepted --threads "${pixels_threads}"
echo "DONE,result_root=${pixels_result_root}"
