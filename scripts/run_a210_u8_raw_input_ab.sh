#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

u8raw_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
u8raw_repo_root="$(cd "${u8raw_script_dir}/.." && pwd)"
u8raw_binary="${BENCHMARK_MODEL:-${u8raw_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
u8raw_threads="${A210_U8RAW_THREADS:-4}"
u8raw_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
u8raw_result_root="${A210_U8RAW_RESULT_ROOT:-${u8raw_repo_root}/benchmark-results/a210-u8-raw-input-${u8raw_stamp}}"
u8raw_arms=(raw_a base_a base_b raw_b)

if [[ ! -x "${u8raw_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${u8raw_binary}" >&2
  exit 1
fi
if [[ "${u8raw_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${u8raw_result_root}"
{
  echo "utc=${u8raw_stamp}"
  echo "benchmark_model=${u8raw_binary}"
  echo "benchmark_sha256=$(sha256sum "${u8raw_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${u8raw_result_root}/system.txt"

for u8raw_arm in "${u8raw_arms[@]}"; do
  u8raw_variant="${u8raw_arm%_[ab]}"
  case "${u8raw_variant}" in
    base) u8raw_enable=0 ;;
    raw)  u8raw_enable=1 ;;
  esac
  u8raw_arm_dir="${u8raw_result_root}/${u8raw_arm}"
  echo "ARM,${u8raw_arm},raw_input=${u8raw_enable}"
  # Only the kernel under test is overridden; every other knob keeps the
  # dispatcher's shipped defaults, so the baseline arm is the delivered
  # configuration rather than a hand-pinned one.
  env \
    TFLITE_RVV_UINT8_POINTWISE_RAW_INPUT="${u8raw_enable}" \
    BENCHMARK_MODEL="${u8raw_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_u8 mobilenet_v2_u8 efficientnet_lite0_int8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${u8raw_arm_dir}/${u8raw_threads}t" \
    "${u8raw_script_dir}/run_model_suite.sh" native \
      "${u8raw_threads}" &
  u8raw_suite_pid=$!
  "${u8raw_script_dir}/sample_a210_telemetry.sh" \
    "${u8raw_suite_pid}" >"${u8raw_arm_dir}.telemetry.log" &
  u8raw_telemetry_pid=$!
  set +e
  wait "${u8raw_suite_pid}"
  u8raw_suite_status=$?
  wait "${u8raw_telemetry_pid}"
  u8raw_telemetry_status=$?
  set -e
  if [[ ${u8raw_suite_status} -ne 0 ||
        ${u8raw_telemetry_status} -ne 0 ]]; then
    echo "A210 uint8 raw-input arm failed: ${u8raw_arm}" >&2
    exit 1
  fi
  python3 "${u8raw_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${u8raw_arm_dir}" "${u8raw_arm_dir}/summary.csv"
done

python3 "${u8raw_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${u8raw_result_root}" "${u8raw_result_root}/pairs.csv" \
  --baseline base --threads "${u8raw_threads}"
echo "DONE,result_root=${u8raw_result_root}"
