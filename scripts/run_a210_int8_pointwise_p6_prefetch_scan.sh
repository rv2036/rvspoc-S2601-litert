#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

p6_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
p6_repo_root="$(cd "${p6_script_dir}/.." && pwd)"
p6_binary="${BENCHMARK_MODEL:-${p6_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
p6_threads="${A210_INT8_P6_PREFETCH_THREADS:-4}"
p6_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
p6_result_root="${A210_INT8_P6_PREFETCH_RESULT_ROOT:-${p6_repo_root}/benchmark-results/a210-int8-p6-prefetch-${p6_stamp}}"
p6_arms=(pf4_a pf0_a pf2_a pf8_a pf16_a pf16_b pf8_b pf2_b pf0_b pf4_b)

if [[ ! -x "${p6_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${p6_binary}" >&2
  exit 1
fi
if [[ "${p6_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${p6_result_root}"
{
  echo "utc=${p6_stamp}"
  echo "benchmark_model=${p6_binary}"
  echo "benchmark_sha256=$(sha256sum "${p6_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${p6_result_root}/system.txt"

for p6_arm in "${p6_arms[@]}"; do
  p6_variant="${p6_arm%_[ab]}"
  p6_prefetch="${p6_variant#pf}"
  p6_arm_dir="${p6_result_root}/${p6_arm}"
  echo "ARM,${p6_arm},prefetch=${p6_prefetch}"
  env \
    TFLITE_RVV_INT8_POINTWISE_PIXELS=0 \
    TFLITE_RVV_POINTWISE_INT8_PREFETCH="${p6_prefetch}" \
    BENCHMARK_MODEL="${p6_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS=efficientnet_lite0_int8 \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${p6_arm_dir}/${p6_threads}t" \
    "${p6_script_dir}/run_model_suite.sh" native "${p6_threads}" &
  p6_suite_pid=$!
  "${p6_script_dir}/sample_a210_telemetry.sh" "${p6_suite_pid}" \
    >"${p6_arm_dir}.telemetry.log" &
  p6_telemetry_pid=$!
  set +e
  wait "${p6_suite_pid}"
  p6_suite_status=$?
  wait "${p6_telemetry_pid}"
  p6_telemetry_status=$?
  set -e
  if [[ ${p6_suite_status} -ne 0 || ${p6_telemetry_status} -ne 0 ]]; then
    echo "A210 signed INT8 P6 prefetch arm failed: ${p6_arm}" >&2
    exit 1
  fi
  python3 "${p6_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${p6_arm_dir}" "${p6_arm_dir}/summary.csv"
done

python3 "${p6_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${p6_result_root}" "${p6_result_root}/pairs.csv" \
  --baseline pf4 --threads "${p6_threads}"
echo "DONE,result_root=${p6_result_root}"
