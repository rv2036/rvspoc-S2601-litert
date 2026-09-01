#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

quad_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
quad_repo_root="$(cd "${quad_script_dir}/.." && pwd)"
quad_old_binary="${A210_REQUANT_QUAD_OLD_BINARY:-${quad_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-full-activation-r40}"
quad_new_binary="${A210_REQUANT_QUAD_BINARY:-${quad_repo_root}/build-rv64-c906/tools/benchmark/benchmark_model-candidate-requant-quad-r42}"
quad_old_expected_sha256="${A210_REQUANT_QUAD_OLD_SHA256:-ff91a9f10a75dfeee72792fec54fa8708e4d9a5d561fe3a41ba8a45fb0b4edf3}"
quad_new_expected_sha256="${A210_REQUANT_QUAD_SHA256:-b7ed4ece1f64540d95fba98ec7f1fa72a85527e998127e6e0dec42b662652795}"
quad_threads="${A210_REQUANT_QUAD_THREADS:-4}"
quad_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
quad_result_root="${A210_REQUANT_QUAD_RESULT_ROOT:-${quad_repo_root}/benchmark-results/a210-int8-requant-quad-${quad_stamp}}"
quad_labels="${A210_REQUANT_QUAD_LABELS:-efficientnet_lite0_int8}"
quad_arms=(old_a quad_a quad_b old_b)
quad_stack_limit_kib="$(ulimit -s)"

for quad_binary in "${quad_old_binary}" "${quad_new_binary}"; do
  if [[ ! -x "${quad_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${quad_binary}" >&2
    exit 1
  fi
done
quad_old_actual_sha256="$(sha256sum "${quad_old_binary}" | awk '{print $1}')"
quad_new_actual_sha256="$(sha256sum "${quad_new_binary}" | awk '{print $1}')"
if [[ "${quad_old_actual_sha256}" != "${quad_old_expected_sha256}" ]]; then
  echo "Unexpected r40 SHA-256: ${quad_old_actual_sha256}" >&2
  exit 1
fi
if [[ "${quad_new_actual_sha256}" != "${quad_new_expected_sha256}" ]]; then
  echo "Unexpected r42 SHA-256: ${quad_new_actual_sha256}" >&2
  exit 1
fi
if [[ "${quad_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi
if [[ "${quad_stack_limit_kib}" =~ ^[0-9]+$ ]] &&
   (( quad_stack_limit_kib < 256 )); then
  echo "Stack limit below the 256 KiB safety floor: ${quad_stack_limit_kib}" >&2
  exit 1
fi

mkdir -p "${quad_result_root}"
{
  echo "utc=${quad_stamp}"
  echo "old_binary=${quad_old_binary}"
  echo "old_sha256=${quad_old_actual_sha256}"
  echo "quad_binary=${quad_new_binary}"
  echo "quad_sha256=${quad_new_actual_sha256}"
  echo "stack_limit_kib=${quad_stack_limit_kib}"
  echo "kernel_stack_scratch_limit_bytes=36864"
  echo "target_max_stack_scratch_bytes=35840"
  echo "triple_metadata_groups=12332"
  echo "quad_metadata_groups=8928"
  echo "labels=${quad_labels}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-30}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}"
} >"${quad_result_root}/system.txt"

for quad_arm in "${quad_arms[@]}"; do
  quad_variant="${quad_arm%_[ab]}"
  case "${quad_variant}" in
    old) quad_binary="${quad_old_binary}" ;;
    quad) quad_binary="${quad_new_binary}" ;;
    *) echo "Unknown requant-quad variant: ${quad_variant}" >&2; exit 2 ;;
  esac
  quad_arm_dir="${quad_result_root}/${quad_arm}"
  echo "ARM,${quad_arm},binary=${quad_binary}"
  env \
    BENCHMARK_MODEL="${quad_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${quad_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${quad_arm_dir}/${quad_threads}t" \
    "${quad_script_dir}/run_model_suite.sh" native "${quad_threads}" &
  quad_suite_pid=$!
  "${quad_script_dir}/sample_a210_telemetry.sh" \
    "${quad_suite_pid}" >"${quad_arm_dir}.telemetry.log" &
  quad_telemetry_pid=$!
  set +e
  wait "${quad_suite_pid}"
  quad_suite_status=$?
  wait "${quad_telemetry_pid}"
  quad_telemetry_status=$?
  set -e
  if [[ ${quad_suite_status} -ne 0 || ${quad_telemetry_status} -ne 0 ]]; then
    echo "A210 requant-quad arm failed: ${quad_arm}" >&2
    exit 1
  fi
  python3 "${quad_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${quad_arm_dir}" "${quad_arm_dir}/summary.csv"
done

python3 "${quad_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${quad_result_root}" "${quad_result_root}/pairs.csv" \
  --baseline old --threads "${quad_threads}"
if ! awk -F, 'NR > 1 && $6 != "yes" {bad = 1} END {exit bad ? 1 : 0}' \
  "${quad_result_root}/pairs.csv"; then
  echo "A210 requant-quad arms produced different model outputs" >&2
  exit 1
fi
if [[ "${quad_labels}" == "efficientnet_lite0_int8" ]]; then
  quad_output_sha256="$(sha256sum \
    "${quad_result_root}/old_a/${quad_threads}t/efficientnet_lite0_int8.output.bin" | \
    awk '{print $1}')"
  if [[ "${quad_output_sha256}" != \
        "cad4ef9d4aeb18af4255bd6295654ab5cbd2221d72109b27c339d88d484a8bc1" ]]; then
    echo "Unexpected EfficientNet INT8 output SHA-256: ${quad_output_sha256}" >&2
    exit 1
  fi
fi
echo "DONE,result_root=${quad_result_root}"
