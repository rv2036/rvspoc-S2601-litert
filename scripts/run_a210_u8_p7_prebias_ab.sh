#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

prebias_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
prebias_repo_root="$(cd "${prebias_script_dir}/.." && pwd)"
prebias_old_binary="${A210_P7_OLD_BINARY:-${prebias_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-u8-p7-r28}"
prebias_new_binary="${A210_P7_PREBIAS_BINARY:-${prebias_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-u8-p7-prebias-r29}"
prebias_threads="${A210_P7_PREBIAS_THREADS:-4}"
prebias_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
prebias_result_root="${A210_P7_PREBIAS_RESULT_ROOT:-${prebias_repo_root}/benchmark-results/a210-u8-p7-prebias-${prebias_stamp}}"
prebias_labels="${A210_P7_PREBIAS_LABELS:-mobilenet_v1_u8 mobilenet_v2_u8}"
prebias_arms=(old_a prebias_a prebias_b old_b)

for prebias_binary in "${prebias_old_binary}" "${prebias_new_binary}"; do
  if [[ ! -x "${prebias_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${prebias_binary}" >&2
    exit 1
  fi
done
if [[ "${prebias_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${prebias_result_root}"
{
  echo "utc=${prebias_stamp}"
  echo "old_binary=${prebias_old_binary}"
  echo "old_sha256=$(sha256sum "${prebias_old_binary}" | awk '{print $1}')"
  echo "prebias_binary=${prebias_new_binary}"
  echo "prebias_sha256=$(sha256sum "${prebias_new_binary}" | awk '{print $1}')"
  echo "pointwise_pixels=7"
  echo "labels=${prebias_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${prebias_result_root}/system.txt"

for prebias_arm in "${prebias_arms[@]}"; do
  prebias_variant="${prebias_arm%_[ab]}"
  case "${prebias_variant}" in
    old) prebias_binary="${prebias_old_binary}" ;;
    prebias) prebias_binary="${prebias_new_binary}" ;;
    *) echo "Unknown P7 prebias variant: ${prebias_variant}" >&2; exit 2 ;;
  esac
  prebias_arm_dir="${prebias_result_root}/${prebias_arm}"
  echo "ARM,${prebias_arm},binary=${prebias_binary}"
  env \
    TFLITE_RVV_UINT8_POINTWISE_PIXELS=7 \
    BENCHMARK_MODEL="${prebias_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${prebias_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${prebias_arm_dir}/${prebias_threads}t" \
    "${prebias_script_dir}/run_model_suite.sh" native \
      "${prebias_threads}" &
  prebias_suite_pid=$!
  "${prebias_script_dir}/sample_a210_telemetry.sh" \
    "${prebias_suite_pid}" >"${prebias_arm_dir}.telemetry.log" &
  prebias_telemetry_pid=$!
  set +e
  wait "${prebias_suite_pid}"
  prebias_suite_status=$?
  wait "${prebias_telemetry_pid}"
  prebias_telemetry_status=$?
  set -e
  if [[ ${prebias_suite_status} -ne 0 ||
        ${prebias_telemetry_status} -ne 0 ]]; then
    echo "A210 P7 prebias arm failed: ${prebias_arm}" >&2
    exit 1
  fi
  python3 "${prebias_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${prebias_arm_dir}" "${prebias_arm_dir}/summary.csv"
done

python3 "${prebias_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${prebias_result_root}" "${prebias_result_root}/pairs.csv" \
  --baseline old --threads "${prebias_threads}"
echo "DONE,result_root=${prebias_result_root}"
