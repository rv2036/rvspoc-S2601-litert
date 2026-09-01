#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

partition_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
partition_repo_root="$(cd "${partition_script_dir}/.." && pwd)"
partition_binary="${BENCHMARK_MODEL:-${partition_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
partition_threads="${A210_F32_PARTITION_THREADS:-4}"
partition_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
partition_result_root="${A210_F32_PARTITION_RESULT_ROOT:-${partition_repo_root}/benchmark-results/a210-f32-partition-${partition_stamp}}"
partition_arms=(
  n_k16_a m_k16_a m_full_a n_full_a
  n_full_b m_full_b m_k16_b n_k16_b
)

if [[ ! -x "${partition_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${partition_binary}" >&2
  exit 1
fi
if [[ "${partition_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${partition_result_root}"
{
  echo "utc=${partition_stamp}"
  echo "benchmark_model=${partition_binary}"
  echo "benchmark_sha256=$(sha256sum "${partition_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${partition_result_root}/system.txt"

for partition_arm in "${partition_arms[@]}"; do
  partition_variant="${partition_arm%_[ab]}"
  case "${partition_variant}" in
    n_k16)
      partition_mode=1
      partition_kblock=16
      ;;
    m_k16)
      partition_mode=0
      partition_kblock=16
      ;;
    n_full)
      partition_mode=1
      partition_kblock=-2
      ;;
    m_full)
      partition_mode=0
      partition_kblock=-2
      ;;
  esac
  partition_arm_dir="${partition_result_root}/${partition_arm}"
  echo "ARM,${partition_arm},partition=${partition_mode},kblock=${partition_kblock}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL=-1 \
    TFLITE_RVV_POINTWISE_K_BLOCK="${partition_kblock}" \
    TFLITE_RVV_POINTWISE_F32_PARTITION="${partition_mode}" \
    TFLITE_RVV_POINTWISE_F32_CACHE_LMUL=8 \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    BENCHMARK_MODEL="${partition_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_fp32" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${partition_arm_dir}/${partition_threads}t" \
    "${partition_script_dir}/run_model_suite.sh" native "${partition_threads}" &
  partition_suite_pid=$!
  "${partition_script_dir}/sample_a210_telemetry.sh" "${partition_suite_pid}" \
    >"${partition_arm_dir}.telemetry.log" &
  partition_telemetry_pid=$!
  set +e
  wait "${partition_suite_pid}"
  partition_suite_status=$?
  wait "${partition_telemetry_pid}"
  partition_telemetry_status=$?
  set -e
  if [[ ${partition_suite_status} -ne 0 || ${partition_telemetry_status} -ne 0 ]]; then
    echo "A210 FP32 partition arm failed: ${partition_arm}" >&2
    exit 1
  fi
  python3 "${partition_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${partition_arm_dir}" "${partition_arm_dir}/summary.csv"
done

python3 "${partition_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${partition_result_root}" "${partition_result_root}/pairs.csv" \
  --baseline n_k16 --threads "${partition_threads}"
echo "DONE,result_root=${partition_result_root}"
