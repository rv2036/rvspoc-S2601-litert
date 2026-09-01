#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

ab_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ab_repo_root="$(cd "${ab_script_dir}/.." && pwd)"
ab_binary="${BENCHMARK_MODEL:-${ab_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
ab_threads="${A210_AB_THREADS:-8}"
ab_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
ab_result_root="${A210_AB_RESULT_ROOT:-${ab_repo_root}/benchmark-results/a210-ab-${ab_stamp}}"
ab_variant_list="${A210_AB_VARIANTS:-adaptive kblock0 kblock32 kblock64 kblock128 prefetch2 prefetch4 prefetch8 pointwise_tile8 no_pointwise no_requant no_depthwise no_direct no_fc}"

if [[ ! -x "${ab_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${ab_binary}" >&2
  exit 1
fi
if [[ ! "${ab_threads}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid A210_AB_THREADS: ${ab_threads}" >&2
  exit 2
fi

mkdir -p "${ab_result_root}"
{
  echo "utc=${ab_stamp}"
  echo "benchmark_model=${ab_binary}"
  echo "benchmark_sha256=$(sha256sum "${ab_binary}" | awk '{print $1}')"
  echo "threads=${ab_threads}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-unbound}"
  echo "variants=${ab_variant_list}"
  uname -a
  lscpu
} >"${ab_result_root}/system.txt"

for ab_variant in ${ab_variant_list}; do
  ab_env=(
    TFLITE_RVV_POINTWISE=1
    TFLITE_RVV_DIRECT=1
    TFLITE_RVV_DEPTHWISE=1
    TFLITE_RVV_FC=1
    TFLITE_RVV_REQUANT=1
    TFLITE_RVV_POINTWISE_TILE=4
    TFLITE_RVV_POINTWISE_K_UNROLL=1
    TFLITE_RVV_POINTWISE_K_BLOCK=-1
    TFLITE_RVV_POINTWISE_PREFETCH=0
  )
  case "${ab_variant}" in
    adaptive)
      ;;
    kblock0)
      ab_env+=(TFLITE_RVV_POINTWISE_K_BLOCK=0)
      ;;
    kblock32)
      ab_env+=(TFLITE_RVV_POINTWISE_K_BLOCK=32)
      ;;
    kblock64)
      ab_env+=(TFLITE_RVV_POINTWISE_K_BLOCK=64)
      ;;
    kblock128)
      ab_env+=(TFLITE_RVV_POINTWISE_K_BLOCK=128)
      ;;
    pointwise_tile8)
      ab_env+=(TFLITE_RVV_POINTWISE_TILE=8)
      ;;
    prefetch2)
      ab_env+=(TFLITE_RVV_POINTWISE_PREFETCH=2)
      ;;
    prefetch4)
      ab_env+=(TFLITE_RVV_POINTWISE_PREFETCH=4)
      ;;
    prefetch8)
      ab_env+=(TFLITE_RVV_POINTWISE_PREFETCH=8)
      ;;
    no_pointwise)
      ab_env+=(TFLITE_RVV_POINTWISE=0)
      ;;
    no_requant)
      ab_env+=(TFLITE_RVV_REQUANT=0)
      ;;
    no_depthwise)
      ab_env+=(TFLITE_RVV_DEPTHWISE=0)
      ;;
    no_direct)
      ab_env+=(TFLITE_RVV_DIRECT=0)
      ;;
    no_fc)
      ab_env+=(TFLITE_RVV_FC=0)
      ;;
    *)
      echo "Unknown A210 A/B variant: ${ab_variant}" >&2
      exit 2
      ;;
  esac

  ab_variant_dir="${ab_result_root}/${ab_variant}"
  echo "VARIANT,${ab_variant},env=${ab_env[*]}"
  env "${ab_env[@]}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-10}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-3}" \
    MODEL_BENCH_RESULT_DIR="${ab_variant_dir}/${ab_threads}t" \
    "${ab_script_dir}/run_model_suite.sh" native "${ab_threads}" &
  ab_suite_pid=$!
  "${ab_script_dir}/sample_a210_telemetry.sh" "${ab_suite_pid}" \
    >"${ab_variant_dir}.telemetry.log" &
  ab_telemetry_pid=$!
  set +e
  wait "${ab_suite_pid}"
  ab_suite_status=$?
  wait "${ab_telemetry_pid}"
  ab_telemetry_status=$?
  set -e
  if [[ ${ab_suite_status} -ne 0 || ${ab_telemetry_status} -ne 0 ]]; then
    echo "A210 A/B variant failed: ${ab_variant}" >&2
    exit 1
  fi
  python3 "${ab_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${ab_variant_dir}" "${ab_variant_dir}/summary.csv"
done

python3 "${ab_repo_root}/tools/rvv_mock/summarize_ab.py" \
  "${ab_result_root}" "${ab_result_root}/comparison.csv"
python3 "${ab_repo_root}/tools/rvv_mock/analyze_operator_profiles.py" \
  "${ab_result_root}" "${ab_result_root}/operator-summary.csv"

echo "DONE,result_root=${ab_result_root}"
