#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

tune_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tune_repo_root="$(cd "${tune_script_dir}/.." && pwd)"
tune_c906_binary="${A210_TUNE_C906_BINARY:-${tune_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
tune_sifive7_binary="${A210_TUNE_SIFIVE7_BINARY:-${tune_repo_root}/build-rv64/tools/benchmark/benchmark_model-sifive7}"
tune_threads="${A210_BINARY_TUNE_THREADS:-4}"
tune_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
tune_result_root="${A210_BINARY_TUNE_RESULT_ROOT:-${tune_repo_root}/benchmark-results/a210-binary-tune-${tune_stamp}}"
tune_arms=(c906_a sifive7_a sifive7_b c906_b)

for tune_binary in "${tune_c906_binary}" "${tune_sifive7_binary}"; do
  if [[ ! -x "${tune_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${tune_binary}" >&2
    exit 1
  fi
done
if [[ "${tune_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${tune_result_root}"
{
  echo "utc=${tune_stamp}"
  echo "c906_binary=${tune_c906_binary}"
  echo "c906_sha256=$(sha256sum "${tune_c906_binary}" | awk '{print $1}')"
  echo "sifive7_binary=${tune_sifive7_binary}"
  echo "sifive7_sha256=$(sha256sum "${tune_sifive7_binary}" | awk '{print $1}')"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-50}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
} >"${tune_result_root}/system.txt"

for tune_arm in "${tune_arms[@]}"; do
  tune_variant="${tune_arm%_[ab]}"
  case "${tune_variant}" in
    c906) tune_binary="${tune_c906_binary}" ;;
    sifive7) tune_binary="${tune_sifive7_binary}" ;;
    *) echo "Unknown binary tuning variant: ${tune_variant}" >&2; exit 2 ;;
  esac
  tune_arm_dir="${tune_result_root}/${tune_arm}"
  echo "ARM,${tune_arm},binary=${tune_binary}"
  env \
    BENCHMARK_MODEL="${tune_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${A210_BINARY_TUNE_LABELS:-}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-50}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_RESULT_DIR="${tune_arm_dir}/${tune_threads}t" \
    "${tune_script_dir}/run_model_suite.sh" native "${tune_threads}" &
  tune_suite_pid=$!
  "${tune_script_dir}/sample_a210_telemetry.sh" "${tune_suite_pid}" \
    >"${tune_arm_dir}.telemetry.log" &
  tune_telemetry_pid=$!
  set +e
  wait "${tune_suite_pid}"
  tune_suite_status=$?
  wait "${tune_telemetry_pid}"
  tune_telemetry_status=$?
  set -e
  if [[ ${tune_suite_status} -ne 0 || ${tune_telemetry_status} -ne 0 ]]; then
    echo "A210 binary tuning arm failed: ${tune_arm}" >&2
    exit 1
  fi
  python3 "${tune_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${tune_arm_dir}" "${tune_arm_dir}/summary.csv"
done

python3 "${tune_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${tune_result_root}" "${tune_result_root}/pairs.csv" \
  --baseline c906 --threads "${tune_threads}"
echo "DONE,result_root=${tune_result_root}"
