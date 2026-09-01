#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

scratch_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
scratch_repo_root="$(cd "${scratch_script_dir}/.." && pwd)"
scratch_old_binary="${A210_SCRATCH_ZERO_OLD_BINARY:-${scratch_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-requant-triple-r37}"
scratch_new_binary="${A210_SCRATCH_ZERO_BINARY:-${scratch_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-requant-nozero-r38}"
scratch_old_expected_sha256="${A210_SCRATCH_ZERO_OLD_SHA256:-9ce3e09c8a305efe59ff95bc2fac7feb6130d6026a05dc549f9167e94e24f81b}"
scratch_new_expected_sha256="${A210_SCRATCH_ZERO_SHA256:-f64a02b96c5c10b675ce5c90ded1d1e3cf95d41508c5d0f936136093d8c7f71c}"
scratch_threads="${A210_SCRATCH_ZERO_THREADS:-4}"
scratch_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
scratch_result_root="${A210_SCRATCH_ZERO_RESULT_ROOT:-${scratch_repo_root}/benchmark-results/a210-int8-scratch-zero-${scratch_stamp}}"
scratch_labels="${A210_SCRATCH_ZERO_LABELS:-efficientnet_lite0_int8}"
scratch_arms=(old_a nozero_a nozero_b old_b)

for scratch_binary in "${scratch_old_binary}" "${scratch_new_binary}"; do
  if [[ ! -x "${scratch_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${scratch_binary}" >&2
    exit 1
  fi
done
scratch_old_actual_sha256="$(sha256sum "${scratch_old_binary}" | awk '{print $1}')"
scratch_new_actual_sha256="$(sha256sum "${scratch_new_binary}" | awk '{print $1}')"
if [[ "${scratch_old_actual_sha256}" != "${scratch_old_expected_sha256}" ]]; then
  echo "Unexpected r37 SHA-256: ${scratch_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${scratch_new_actual_sha256}" != "${scratch_new_expected_sha256}" ]]; then
  echo "Unexpected r38 SHA-256: ${scratch_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${scratch_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${scratch_result_root}"
{
  echo "utc=${scratch_stamp}"
  echo "old_binary=${scratch_old_binary}"
  echo "old_sha256=${scratch_old_actual_sha256}"
  echo "nozero_binary=${scratch_new_binary}"
  echo "nozero_sha256=${scratch_new_actual_sha256}"
  echo "labels=${scratch_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${scratch_result_root}/system.txt"

for scratch_arm in "${scratch_arms[@]}"; do
  scratch_variant="${scratch_arm%_[ab]}"
  case "${scratch_variant}" in
    old) scratch_binary="${scratch_old_binary}" ;;
    nozero) scratch_binary="${scratch_new_binary}" ;;
    *) echo "Unknown scratch-zero variant: ${scratch_variant}" >&2; exit 2 ;;
  esac
  scratch_arm_dir="${scratch_result_root}/${scratch_arm}"
  echo "ARM,${scratch_arm},binary=${scratch_binary}"
  env \
    BENCHMARK_MODEL="${scratch_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${scratch_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${scratch_arm_dir}/${scratch_threads}t" \
    "${scratch_script_dir}/run_model_suite.sh" native "${scratch_threads}" &
  scratch_suite_pid=$!
  "${scratch_script_dir}/sample_a210_telemetry.sh" \
    "${scratch_suite_pid}" >"${scratch_arm_dir}.telemetry.log" &
  scratch_telemetry_pid=$!
  set +e
  wait "${scratch_suite_pid}"
  scratch_suite_status=$?
  wait "${scratch_telemetry_pid}"
  scratch_telemetry_status=$?
  set -e
  if [[ ${scratch_suite_status} -ne 0 ||
        ${scratch_telemetry_status} -ne 0 ]]; then
    echo "A210 scratch-zero arm failed: ${scratch_arm}" >&2
    exit 1
  fi
  python3 "${scratch_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${scratch_arm_dir}" "${scratch_arm_dir}/summary.csv"
done

python3 "${scratch_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${scratch_result_root}" "${scratch_result_root}/pairs.csv" \
  --baseline old --threads "${scratch_threads}"
if awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${scratch_result_root}/pairs.csv"; then
  :
else
  echo "A210 scratch-zero arms produced different model outputs" >&2
  exit 1
fi
if [[ "${scratch_labels}" == "efficientnet_lite0_int8" ]]; then
  scratch_output_sha256="$(sha256sum \
    "${scratch_result_root}/old_a/${scratch_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${scratch_output_sha256}" != \
        "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${scratch_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${scratch_result_root}"
