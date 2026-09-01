#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

negshift_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
negshift_repo_root="$(cd "${negshift_script_dir}/.." && pwd)"
negshift_binary="${BENCHMARK_MODEL:-${negshift_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
negshift_threads="${A210_NEGSHIFT_THREADS:-4}"
negshift_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
negshift_result_root="${A210_NEGSHIFT_RESULT_ROOT:-${negshift_repo_root}/benchmark-results/a210-negative-shift-requant-${negshift_stamp}}"
negshift_arms=(requant_on_a requant_off_a requant_off_b requant_on_b)

if [[ ! -x "${negshift_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${negshift_binary}" >&2
  exit 1
fi
if [[ "${negshift_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${negshift_result_root}"
{
  echo "utc=${negshift_stamp}"
  echo "benchmark_model=${negshift_binary}"
  echo "benchmark_sha256=$(sha256sum "${negshift_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${negshift_result_root}/system.txt"

for negshift_arm in "${negshift_arms[@]}"; do
  negshift_variant="${negshift_arm%_[ab]}"
  case "${negshift_variant}" in
    requant_on) negshift_enabled=1 ;;
    requant_off) negshift_enabled=0 ;;
  esac
  negshift_arm_dir="${negshift_result_root}/${negshift_arm}"
  echo "ARM,${negshift_arm},negative_shift_requant=${negshift_enabled}"
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL=-1 \
    TFLITE_RVV_POINTWISE_K_BLOCK=-1 \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    TFLITE_RVV_POINTWISE_FUSED_REQUANT=1 \
    TFLITE_RVV_REQUANT=1 \
    TFLITE_RVV_REQUANT_NEGATIVE_SHIFT="${negshift_enabled}" \
    BENCHMARK_MODEL="${negshift_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_u8 mobilenet_v2_u8 efficientnet_lite0_int8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${negshift_arm_dir}/${negshift_threads}t" \
    "${negshift_script_dir}/run_model_suite.sh" native \
      "${negshift_threads}" &
  negshift_suite_pid=$!
  "${negshift_script_dir}/sample_a210_telemetry.sh" \
    "${negshift_suite_pid}" >"${negshift_arm_dir}.telemetry.log" &
  negshift_telemetry_pid=$!
  set +e
  wait "${negshift_suite_pid}"
  negshift_suite_status=$?
  wait "${negshift_telemetry_pid}"
  negshift_telemetry_status=$?
  set -e
  if [[ ${negshift_suite_status} -ne 0 ||
        ${negshift_telemetry_status} -ne 0 ]]; then
    echo "A210 negative-shift requant arm failed: ${negshift_arm}" >&2
    exit 1
  fi
  python3 "${negshift_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${negshift_arm_dir}" "${negshift_arm_dir}/summary.csv"
done

python3 "${negshift_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${negshift_result_root}" "${negshift_result_root}/pairs.csv" \
  --baseline requant_off --threads "${negshift_threads}"
echo "DONE,result_root=${negshift_result_root}"
