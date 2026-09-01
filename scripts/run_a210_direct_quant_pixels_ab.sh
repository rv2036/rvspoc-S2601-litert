#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

direct_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
direct_repo_root="$(cd "${direct_script_dir}/.." && pwd)"
direct_binary="${BENCHMARK_MODEL:-${direct_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
direct_threads="${A210_DIRECT_QUANT_THREADS:-4}"
direct_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
direct_result_root="${A210_DIRECT_QUANT_RESULT_ROOT:-${direct_repo_root}/benchmark-results/a210-direct-quant-pixels-${direct_stamp}}"
direct_arms=(p4_a p6_a p6_b p4_b)

if [[ ! -x "${direct_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${direct_binary}" >&2
  exit 1
fi
if [[ "${direct_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${direct_result_root}"
{
  echo "utc=${direct_stamp}"
  echo "benchmark_model=${direct_binary}"
  echo "benchmark_sha256=$(sha256sum "${direct_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${direct_result_root}/system.txt"

for direct_arm in "${direct_arms[@]}"; do
  direct_variant="${direct_arm%_[ab]}"
  case "${direct_variant}" in
    p4) direct_pixels=4 ;;
    p6) direct_pixels=6 ;;
    *) echo "Unknown direct quantized variant: ${direct_variant}" >&2; exit 2 ;;
  esac
  direct_arm_dir="${direct_result_root}/${direct_arm}"
  echo "ARM,${direct_arm},direct_quant_pixels=${direct_pixels}"
  env \
    TFLITE_RVV_DIRECT_QUANT_PIXELS="${direct_pixels}" \
    BENCHMARK_MODEL="${direct_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="mobilenet_v1_u8 mobilenet_v2_u8 efficientnet_lite0_int8" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${direct_arm_dir}/${direct_threads}t" \
    "${direct_script_dir}/run_model_suite.sh" native "${direct_threads}" &
  direct_suite_pid=$!
  "${direct_script_dir}/sample_a210_telemetry.sh" "${direct_suite_pid}" \
    >"${direct_arm_dir}.telemetry.log" &
  direct_telemetry_pid=$!
  set +e
  wait "${direct_suite_pid}"
  direct_suite_status=$?
  wait "${direct_telemetry_pid}"
  direct_telemetry_status=$?
  set -e
  if [[ ${direct_suite_status} -ne 0 || ${direct_telemetry_status} -ne 0 ]]; then
    echo "A210 direct quantized arm failed: ${direct_arm}" >&2
    exit 1
  fi
  python3 "${direct_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${direct_arm_dir}" "${direct_arm_dir}/summary.csv"
done

python3 "${direct_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${direct_result_root}" "${direct_result_root}/pairs.csv" \
  --baseline p4 --threads "${direct_threads}"
echo "DONE,result_root=${direct_result_root}"
