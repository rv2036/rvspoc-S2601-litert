#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

panel_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
panel_repo_root="$(cd "${panel_script_dir}/.." && pwd)"
panel_binary="${BENCHMARK_MODEL:-${panel_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
panel_threads="${A210_F32_PANEL_THREADS:-4}"
panel_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
panel_result_root="${A210_F32_PANEL_RESULT_ROOT:-${panel_repo_root}/benchmark-results/a210-f32-panel-pack-${panel_stamp}}"
panel_arms=(panel_on_a panel_off_a panel_off_b panel_on_b)

if [[ ! -x "${panel_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${panel_binary}" >&2
  exit 1
fi
if [[ "${panel_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${panel_result_root}"
{
  echo "utc=${panel_stamp}"
  echo "benchmark_model=${panel_binary}"
  echo "benchmark_sha256=$(sha256sum "${panel_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${panel_result_root}/system.txt"

for panel_arm in "${panel_arms[@]}"; do
  panel_variant="${panel_arm%_[ab]}"
  case "${panel_variant}" in
    panel_off) panel_enabled=0 ;;
    panel_on) panel_enabled=1 ;;
  esac
  panel_arm_dir="${panel_result_root}/${panel_arm}"
  echo "ARM,${panel_arm},panel_pack=${panel_enabled}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL=-1 \
    TFLITE_RVV_POINTWISE_K_BLOCK=-1 \
    TFLITE_RVV_POINTWISE_F32_PARTITION=-1 \
    TFLITE_RVV_POINTWISE_F32_CACHE_LMUL=8 \
    TFLITE_RVV_POINTWISE_F32_LMUL8_PIXELS=2 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PACK="${panel_enabled}" \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    BENCHMARK_MODEL="${panel_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_fp32 mobilenet_v2_fp32 efficientnet_lite0_fp32" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${panel_arm_dir}/${panel_threads}t" \
    "${panel_script_dir}/run_model_suite.sh" native "${panel_threads}" &
  panel_suite_pid=$!
  "${panel_script_dir}/sample_a210_telemetry.sh" \
    "${panel_suite_pid}" >"${panel_arm_dir}.telemetry.log" &
  panel_telemetry_pid=$!
  set +e
  wait "${panel_suite_pid}"
  panel_suite_status=$?
  wait "${panel_telemetry_pid}"
  panel_telemetry_status=$?
  set -e
  if [[ ${panel_suite_status} -ne 0 ||
        ${panel_telemetry_status} -ne 0 ]]; then
    echo "A210 FP32 panel-pack arm failed: ${panel_arm}" >&2
    exit 1
  fi
  python3 "${panel_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${panel_arm_dir}" "${panel_arm_dir}/summary.csv"
done

python3 "${panel_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${panel_result_root}" "${panel_result_root}/pairs.csv" \
  --baseline panel_off --threads "${panel_threads}"
echo "DONE,result_root=${panel_result_root}"
