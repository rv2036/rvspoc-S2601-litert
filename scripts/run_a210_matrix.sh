#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

a210_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
a210_repo_root="$(cd "${a210_script_dir}/.." && pwd)"
a210_binary="${BENCHMARK_MODEL:-${a210_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
a210_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
a210_result_root="${A210_RESULT_ROOT:-${a210_repo_root}/benchmark-results/a210-${a210_stamp}}"
a210_thread_list="${A210_THREAD_LIST:-1 4 8}"

if [[ ! -x "${a210_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${a210_binary}" >&2
  exit 1
fi

mkdir -p "${a210_result_root}"
{
  echo "utc=${a210_stamp}"
  echo "benchmark_model=${a210_binary}"
  echo "benchmark_sha256=$(sha256sum "${a210_binary}" | awk '{print $1}')"
  uname -a
  lscpu
  for a210_capacity_path in /sys/devices/system/cpu/cpu[0-9]*/cpu_capacity; do
    [[ -r "${a210_capacity_path}" ]] || continue
    echo "${a210_capacity_path}=$(<"${a210_capacity_path}")"
  done
  for a210_governor_path in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
    [[ -r "${a210_governor_path}" ]] || continue
    echo "${a210_governor_path}=$(<"${a210_governor_path}")"
  done
  riscv64-unknown-linux-gnu-g++ --version 2>/dev/null || true
  riscv64-linux-gnu-g++ --version 2>/dev/null || true
} >"${a210_result_root}/system.txt"

for a210_threads in ${a210_thread_list}; do
  if [[ ! "${a210_threads}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid thread count in A210_THREAD_LIST: ${a210_threads}" >&2
    exit 2
  fi
  a210_case_dir="${a210_result_root}/${a210_threads}t"
  case "${a210_threads}" in
    1)
      a210_cpuset="${A210_CPUSET_1:-4}"
      ;;
    4)
      a210_cpuset="${A210_CPUSET_4:-4-7}"
      ;;
    8)
      a210_cpuset="${A210_CPUSET_8:-0-7}"
      ;;
    *)
      a210_cpuset="${MODEL_BENCH_CPUSET:-}"
      ;;
  esac
  MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-30}" \
  MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-5}" \
  MODEL_BENCH_CPUSET="${a210_cpuset}" \
  MODEL_BENCH_RESULT_DIR="${a210_case_dir}" \
    "${a210_script_dir}/run_model_suite.sh" native "${a210_threads}" &
  a210_suite_pid=$!
  "${a210_script_dir}/sample_a210_telemetry.sh" "${a210_suite_pid}" \
    >"${a210_case_dir}.telemetry.log" &
  a210_telemetry_pid=$!
  set +e
  wait "${a210_suite_pid}"
  a210_suite_status=$?
  wait "${a210_telemetry_pid}"
  a210_telemetry_status=$?
  set -e
  if [[ ${a210_suite_status} -ne 0 ]]; then
    echo "A210 benchmark failed for ${a210_threads} threads" >&2
    exit "${a210_suite_status}"
  fi
  if [[ ${a210_telemetry_status} -ne 0 ]]; then
    echo "A210 telemetry failed for ${a210_threads} threads" >&2
    exit "${a210_telemetry_status}"
  fi
done

python3 "${a210_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
  "${a210_result_root}" "${a210_result_root}/summary.csv"
python3 "${a210_repo_root}/tools/rvv_mock/analyze_operator_profiles.py" \
  "${a210_result_root}" "${a210_result_root}/operator-summary.csv"

echo "DONE,result_root=${a210_result_root}"
