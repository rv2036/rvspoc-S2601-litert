#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Generic N-binary palindrome A/B ladder for the A210 board.
#
# Each variant is described as "name=/path/to/benchmark_model".  Arms run in
# forward order (`*_a`) and then in reverse order (`*_b`), so every variant is
# measured once early and once late.  That cancels monotonic drift in the same
# way the existing two-variant ABBA scripts do, while letting one reservation
# compare a whole chain of candidate revisions against the locked binary.
set -euo pipefail

ladder_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ladder_repo_root="$(cd "${ladder_script_dir}/.." && pwd)"
ladder_threads="${A210_LADDER_THREADS:-4}"
ladder_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
ladder_result_root="${A210_LADDER_RESULT_ROOT:-${ladder_repo_root}/benchmark-results/a210-binary-ladder-${ladder_stamp}}"
ladder_labels="${A210_LADDER_LABELS:-}"
ladder_baseline="${A210_LADDER_BASELINE:-}"
ladder_stack_limit_kib="$(ulimit -s)"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 name=binary [name=binary ...]" >&2
  exit 2
fi
if [[ "${ladder_threads}" != "4" ]]; then
  echo "The paired summarizer currently requires four threads" >&2
  exit 2
fi
if [[ "${ladder_stack_limit_kib}" =~ ^[0-9]+$ ]] &&
   (( ladder_stack_limit_kib < 256 )); then
  echo "Stack limit below the 256 KiB safety floor: ${ladder_stack_limit_kib}" >&2
  exit 1
fi

# A spec is "name=binary" with optional "+VAR=VALUE" suffixes, so one ELF can
# also be compared against itself under different runtime switches.
ladder_names=()
ladder_binaries=()
ladder_envs=()
for ladder_spec in "$@"; do
  ladder_name="${ladder_spec%%=*}"
  ladder_rest="${ladder_spec#*=}"
  ladder_binary="${ladder_rest%%+*}"
  if [[ "${ladder_rest}" == *+* ]]; then
    ladder_env="${ladder_rest#*+}"
  else
    ladder_env=""
  fi
  if [[ -z "${ladder_name}" || "${ladder_name}" == "${ladder_spec}" ]]; then
    echo "Malformed variant spec: ${ladder_spec}" >&2
    exit 2
  fi
  if [[ ! "${ladder_name}" =~ ^[A-Za-z0-9]([A-Za-z0-9_]*[A-Za-z0-9])?$ ]]; then
    echo "Variant name must be alphanumeric/underscore: ${ladder_name}" >&2
    exit 2
  fi
  if [[ "${ladder_name}" == *_a || "${ladder_name}" == *_b ]]; then
    echo "Variant name must not end in _a or _b: ${ladder_name}" >&2
    exit 2
  fi
  if [[ ! -x "${ladder_binary}" ]]; then
    echo "Missing RISC-V benchmark binary: ${ladder_binary}" >&2
    exit 1
  fi
  if [[ -n "${ladder_env}" ]]; then
    while IFS= read -r ladder_pair; do
      [[ -z "${ladder_pair}" ]] && continue
      if [[ ! "${ladder_pair}" =~ ^TFLITE_RVV_[A-Z0-9_]+=-?[0-9]+$ ]]; then
        echo "Unsafe ladder override: ${ladder_pair}" >&2
        exit 2
      fi
    done < <(tr '+' '\n' <<<"${ladder_env}")
  fi
  ladder_names+=("${ladder_name}")
  ladder_binaries+=("${ladder_binary}")
  ladder_envs+=("${ladder_env}")
done
ladder_baseline="${ladder_baseline:-${ladder_names[0]}}"

mkdir -p "${ladder_result_root}"
{
  echo "utc=${ladder_stamp}"
  echo "uname=$(uname -a)"
  echo "stack_limit_kib=${ladder_stack_limit_kib}"
  echo "threads=${ladder_threads}"
  echo "baseline=${ladder_baseline}"
  echo "labels=${ladder_labels:-all_six}"
  echo "cpuset=${MODEL_BENCH_CPUSET:-4-7}"
  echo "runs=${MODEL_BENCH_RUNS:-100}"
  echo "warmup_runs=${MODEL_BENCH_WARMUP_RUNS:-10}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-disabled}"
  for ladder_index in "${!ladder_names[@]}"; do
    echo "variant=${ladder_names[${ladder_index}]}"
    echo "  binary=${ladder_binaries[${ladder_index}]}"
    echo "  sha256=$(sha256sum "${ladder_binaries[${ladder_index}]}" | awk '{print $1}')"
    echo "  overrides=${ladder_envs[${ladder_index}]:-none}"
  done
  lscpu 2>/dev/null || true
} >"${ladder_result_root}/system.txt"

# Forward pass over the variants, then the exact reverse order.
ladder_arms=()
for ladder_index in "${!ladder_names[@]}"; do
  ladder_arms+=("${ladder_index}:a")
done
for (( ladder_index = ${#ladder_names[@]} - 1; ladder_index >= 0; ladder_index-- )); do
  ladder_arms+=("${ladder_index}:b")
done

run_ladder_arm() {
  local arm_index="$1"
  local arm_suffix="$2"
  local arm_name="${ladder_names[${arm_index}]}_${arm_suffix}"
  local arm_binary="${ladder_binaries[${arm_index}]}"
  local arm_dir="${ladder_result_root}/${arm_name}"
  local arm_overrides=()
  if [[ -n "${ladder_envs[${arm_index}]}" ]]; then
    while IFS= read -r arm_pair; do
      [[ -z "${arm_pair}" ]] && continue
      arm_overrides+=("${arm_pair}")
    done < <(tr '+' '\n' <<<"${ladder_envs[${arm_index}]}")
  fi
  echo "ARM,${arm_name},binary=${arm_binary},overrides=${ladder_envs[${arm_index}]:-none}"
  # Pin the same accepted runtime configuration for every arm, matching
  # run_a210_candidate_tournament.sh, so only the binary differs.
  env \
    TFLITE_RVV_POINTWISE=1 \
    TFLITE_RVV_DIRECT=1 \
    TFLITE_RVV_DEPTHWISE=1 \
    TFLITE_RVV_FC=1 \
    TFLITE_RVV_F32_ADD=1 \
    TFLITE_RVV_REQUANT=1 \
    TFLITE_RVV_POINTWISE_FUSED_REQUANT=1 \
    TFLITE_RVV_QUANTIZE_REQUANT=1 \
    TFLITE_RVV_POINTWISE_TILE=4 \
    TFLITE_RVV_POINTWISE_K_UNROLL=-1 \
    TFLITE_RVV_POINTWISE_K_BLOCK=-1 \
    TFLITE_RVV_POINTWISE_F32_CACHE_LMUL=8 \
    TFLITE_RVV_POINTWISE_PREFETCH=0 \
    TFLITE_RVV_POINTWISE_F32_PARTITION=-1 \
    TFLITE_RVV_QUANT_CHANNEL_SPLIT=-1 \
    TFLITE_RVV_DEPTHWISE_X_TILE=-1 \
    TFLITE_RVV_QUANTIZE_THREADS=-1 \
    TFLITE_RVV_UINT8_CENTER_INPUT=0 \
    TFLITE_RVV_POINTWISE_F32_LMUL8_PIXELS=3 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PACK=1 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PARTIAL=0 \
    TFLITE_RVV_POINTWISE_QUANT_PANEL_PACK=1 \
    TFLITE_RVV_REQUANT_NEGATIVE_SHIFT=0 \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    BENCHMARK_MODEL="${arm_binary}" \
    MODEL_BENCH_CPUSET="${MODEL_BENCH_CPUSET:-4-7}" \
    MODEL_BENCH_LABELS="${ladder_labels}" \
    MODEL_BENCH_RUNS="${MODEL_BENCH_RUNS:-100}" \
    MODEL_BENCH_WARMUP_RUNS="${MODEL_BENCH_WARMUP_RUNS:-10}" \
    MODEL_BENCH_PERF_EVENTS="${MODEL_BENCH_PERF_EVENTS:-cycles,instructions,L1-dcache-loads,L1-dcache-load-misses}" \
    MODEL_BENCH_RESULT_DIR="${arm_dir}/${ladder_threads}t" \
    "${arm_overrides[@]}" \
    "${ladder_script_dir}/run_model_suite.sh" native "${ladder_threads}" &
  local suite_pid=$!
  "${ladder_script_dir}/sample_a210_telemetry.sh" \
    "${suite_pid}" >"${arm_dir}.telemetry.log" &
  local telemetry_pid=$!
  set +e
  wait "${suite_pid}"
  local suite_status=$?
  wait "${telemetry_pid}"
  local telemetry_status=$?
  set -e
  if [[ ${suite_status} -ne 0 || ${telemetry_status} -ne 0 ]]; then
    echo "A210 ladder arm failed: ${arm_name}" >&2
    return 1
  fi
  python3 "${ladder_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${arm_dir}" "${arm_dir}/summary.csv"
}

for ladder_arm in "${ladder_arms[@]}"; do
  run_ladder_arm "${ladder_arm%%:*}" "${ladder_arm##*:}"
done

python3 "${ladder_repo_root}/tools/rvv_mock/summarize_variant_pairs.py" \
  "${ladder_result_root}" "${ladder_result_root}/pairs.csv" \
  --baseline "${ladder_baseline}" --threads "${ladder_threads}"
echo "DONE,result_root=${ladder_result_root}"
