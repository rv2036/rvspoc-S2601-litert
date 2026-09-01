#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

group_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
group_repo_root="$(cd "${group_script_dir}/.." && pwd)"
group_old_binary="${A210_REQUANT_GROUP_OLD_BINARY:-${group_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-requant-unroll2-r35}"
group_new_binary="${A210_REQUANT_GROUP_BINARY:-${group_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-requant-triple-r37}"
group_old_expected_sha256="${A210_REQUANT_GROUP_OLD_SHA256:-560a537f6e561570b6016a3cd9332de84b4c5daf674820efe9886a47cd86a081}"
group_new_expected_sha256="${A210_REQUANT_GROUP_SHA256:-9ce3e09c8a305efe59ff95bc2fac7feb6130d6026a05dc549f9167e94e24f81b}"
group_threads="${A210_REQUANT_GROUP_THREADS:-4}"
group_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
group_result_root="${A210_REQUANT_GROUP_RESULT_ROOT:-${group_repo_root}/benchmark-results/a210-int8-requant-group-${group_stamp}}"
group_labels="${A210_REQUANT_GROUP_LABELS:-efficientnet_lite0_int8}"
group_arms=(old_a triple_a triple_b old_b)

for group_binary in "${group_old_binary}" "${group_new_binary}"; do
  if [[ ! -x "${group_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${group_binary}" >&2
    exit 1
  fi
done
group_old_actual_sha256="$(sha256sum "${group_old_binary}" | awk '{print $1}')"
group_new_actual_sha256="$(sha256sum "${group_new_binary}" | awk '{print $1}')"
if [[ "${group_old_actual_sha256}" != "${group_old_expected_sha256}" ]]; then
  echo "Unexpected r35 SHA-256: ${group_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${group_new_actual_sha256}" != "${group_new_expected_sha256}" ]]; then
  echo "Unexpected r37 SHA-256: ${group_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${group_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi

mkdir -p "${group_result_root}"
{
  echo "utc=${group_stamp}"
  echo "old_binary=${group_old_binary}"
  echo "old_sha256=${group_old_actual_sha256}"
  echo "triple_binary=${group_new_binary}"
  echo "triple_sha256=${group_new_actual_sha256}"
  echo "labels=${group_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${group_result_root}/system.txt"

for group_arm in "${group_arms[@]}"; do
  group_variant="${group_arm%_[ab]}"
  case "${group_variant}" in
    old) group_binary="${group_old_binary}" ;;
    triple) group_binary="${group_new_binary}" ;;
    *) echo "Unknown requant-group variant: ${group_variant}" >&2; exit 2 ;;
  esac
  group_arm_dir="${group_result_root}/${group_arm}"
  echo "ARM,${group_arm},binary=${group_binary}"
  env \
    BENCHMARK_MODEL="${group_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${group_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${group_arm_dir}/${group_threads}t" \
    "${group_script_dir}/run_model_suite.sh" native "${group_threads}" &
  group_suite_pid=$!
  "${group_script_dir}/sample_a210_telemetry.sh" \
    "${group_suite_pid}" >"${group_arm_dir}.telemetry.log" &
  group_telemetry_pid=$!
  set +e
  wait "${group_suite_pid}"
  group_suite_status=$?
  wait "${group_telemetry_pid}"
  group_telemetry_status=$?
  set -e
  if [[ ${group_suite_status} -ne 0 ||
        ${group_telemetry_status} -ne 0 ]]; then
    echo "A210 requant-group arm failed: ${group_arm}" >&2
    exit 1
  fi
  python3 "${group_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${group_arm_dir}" "${group_arm_dir}/summary.csv"
done

python3 "${group_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${group_result_root}" "${group_result_root}/pairs.csv" \
  --baseline old --threads "${group_threads}"
if awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${group_result_root}/pairs.csv"; then
  :
else
  echo "A210 requant-group arms produced different model outputs" >&2
  exit 1
fi
if [[ "${group_labels}" == "efficientnet_lite0_int8" ]]; then
  group_output_sha256="$(sha256sum \
    "${group_result_root}/old_a/${group_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${group_output_sha256}" != \
        "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${group_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${group_result_root}"
