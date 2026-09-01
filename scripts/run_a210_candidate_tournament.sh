#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

tournament_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tournament_repo_root="$(cd "${tournament_script_dir}/.." && pwd)"
tournament_binary="${BENCHMARK_MODEL:-${tournament_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
tournament_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
tournament_root="${A210_TOURNAMENT_RESULT_ROOT:-${tournament_repo_root}/benchmark-results/a210-candidate-tournament-${tournament_stamp}}"
tournament_stages="${A210_TOURNAMENT_STAGES:-lmul8 center negshift sliding partition panel}"
tournament_runs="${MODEL_BENCH_RUNS:-50}"
tournament_warmup="${MODEL_BENCH_WARMUP_RUNS:-10}"
tournament_cpuset="${MODEL_BENCH_CPUSET:-4-7}"
tournament_accept_gain="${A210_TOURNAMENT_ACCEPT_GAIN_PCT:-0.5}"

if [[ ! -x "${tournament_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${tournament_binary}" >&2
  exit 1
fi
if [[ "$(uname -m)" != "riscv64" &&
      "${A210_TOURNAMENT_ALLOW_NON_RISCV:-0}" != "1" ]]; then
  echo "This tournament must run natively on the reserved RISC-V board" >&2
  exit 2
fi

mkdir -p "${tournament_root}"
{
  echo "utc=${tournament_stamp}"
  echo "uname=$(uname -a)"
  echo "benchmark_model=${tournament_binary}"
  echo "benchmark_sha256=$(sha256sum "${tournament_binary}" | awk '{print $1}')"
  echo "cpuset=${tournament_cpuset}"
  echo "stages=${tournament_stages}"
  echo "runs=${tournament_runs}"
  echo "warmup_runs=${tournament_warmup}"
  echo "accept_gain_pct=${tournament_accept_gain}"
  echo "perf_events=${MODEL_BENCH_PERF_EVENTS:-disabled}"
  if command -v readelf >/dev/null; then
    readelf -A "${tournament_binary}" 2>/dev/null || true
  elif command -v riscv64-linux-gnu-readelf >/dev/null; then
    riscv64-linux-gnu-readelf -A "${tournament_binary}" 2>/dev/null || true
  fi
  lscpu 2>/dev/null || true
} >"${tournament_root}/system.txt"

set_stable_environment() {
  export TFLITE_RVV_POINTWISE=1
  export TFLITE_RVV_DIRECT=1
  export TFLITE_RVV_DEPTHWISE=1
  export TFLITE_RVV_FC=1
  export TFLITE_RVV_F32_ADD=1
  export TFLITE_RVV_REQUANT=1
  export TFLITE_RVV_POINTWISE_FUSED_REQUANT=1
  export TFLITE_RVV_QUANTIZE_REQUANT=1
  export TFLITE_RVV_POINTWISE_TILE=4
  export TFLITE_RVV_POINTWISE_K_UNROLL=-1
  export TFLITE_RVV_POINTWISE_K_BLOCK=-1
  export TFLITE_RVV_POINTWISE_F32_CACHE_LMUL=8
  export TFLITE_RVV_POINTWISE_PREFETCH=0
  export TFLITE_RVV_POINTWISE_F32_PARTITION=-1
  export TFLITE_RVV_QUANT_CHANNEL_SPLIT=-1
  export TFLITE_RVV_DEPTHWISE_X_TILE=-1
  export TFLITE_RVV_QUANTIZE_THREADS=-1
  export TFLITE_RVV_UINT8_CENTER_INPUT=0
  export TFLITE_RVV_POINTWISE_F32_LMUL8_PIXELS=3
  export TFLITE_RVV_POINTWISE_F32_PANEL_PACK=1
  export TFLITE_RVV_POINTWISE_F32_PANEL_PARTIAL=0
  export TFLITE_RVV_POINTWISE_QUANT_PANEL_PACK=1
  export TFLITE_RVV_REQUANT_NEGATIVE_SHIFT=0
  export TFLITE_RVV_DEPTHWISE_SLIDING_X=1
}

run_six_model_suite() {
  local suite_name="$1"
  local suite_root="$2"
  local suite_runs="$3"
  local suite_warmup="$4"
  echo "SIX_MODEL_START,${suite_name},result=${suite_root},runs=${suite_runs}"
  BENCHMARK_MODEL="${tournament_binary}" \
  MODEL_BENCH_CPUSET="${tournament_cpuset}" \
  MODEL_BENCH_LABELS="" \
  MODEL_BENCH_RUNS="${suite_runs}" \
  MODEL_BENCH_WARMUP_RUNS="${suite_warmup}" \
  MODEL_BENCH_RESULT_DIR="${suite_root}/4t" \
    "${tournament_script_dir}/run_model_suite.sh" native 4 &
  local suite_pid=$!
  "${tournament_script_dir}/sample_a210_telemetry.sh" "${suite_pid}" \
    >"${suite_root}.telemetry.log" &
  local telemetry_pid=$!
  set +e
  wait "${suite_pid}"
  local suite_status=$?
  wait "${telemetry_pid}"
  local telemetry_status=$?
  set -e
  if [[ ${suite_status} -ne 0 || ${telemetry_status} -ne 0 ]]; then
    echo "A210 ${suite_name} six-model suite failed" >&2
    exit 1
  fi
  python3 "${tournament_repo_root}/tools/rvv_mock/summarize_benchmarks.py" \
    "${suite_root}" "${suite_root}/summary.csv"
  echo "SIX_MODEL_DONE,${suite_name}"
}

set_stable_environment
baseline_root="${tournament_root}/baseline"
run_six_model_suite baseline "${baseline_root}" \
  "${A210_TOURNAMENT_BASELINE_RUNS:-50}" \
  "${A210_TOURNAMENT_BASELINE_WARMUP_RUNS:-10}"
python3 "${tournament_repo_root}/tools/rvv_mock/evaluate_final_candidate.py" \
  "${baseline_root}/summary.csv" "${baseline_root}/4t"

stage_selected() {
  [[ " ${tournament_stages} " == *" $1 "* ]]
}

run_isolated_stage() {
  local stage_name="$1"
  local stage_script="$2"
  local result_variable="$3"
  local result_directory="$4"
  echo "STAGE_START,${stage_name},result=${result_directory}"
  env \
    TFLITE_RVV_UINT8_CENTER_INPUT=0 \
    TFLITE_RVV_POINTWISE_F32_LMUL8_PIXELS=3 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PACK=1 \
    TFLITE_RVV_POINTWISE_F32_PANEL_PARTIAL=0 \
    TFLITE_RVV_POINTWISE_QUANT_PANEL_PACK=1 \
    TFLITE_RVV_REQUANT_NEGATIVE_SHIFT=0 \
    TFLITE_RVV_DEPTHWISE_SLIDING_X=1 \
    TFLITE_RVV_POINTWISE_F32_PARTITION=-1 \
    BENCHMARK_MODEL="${tournament_binary}" \
    MODEL_BENCH_CPUSET="${tournament_cpuset}" \
    MODEL_BENCH_RUNS="${tournament_runs}" \
    MODEL_BENCH_WARMUP_RUNS="${tournament_warmup}" \
    "${result_variable}=${result_directory}" \
    bash "${tournament_script_dir}/${stage_script}"
  echo "STAGE_DONE,${stage_name}"
}

if stage_selected lmul8; then
  run_isolated_stage lmul8_pixels run_a210_f32_lmul8_pixels_ab.sh \
    A210_LMUL8_PIXELS_RESULT_ROOT "${tournament_root}/lmul8-pixels"
fi
if stage_selected center; then
  run_isolated_stage u8_center run_a210_u8_center_ab.sh \
    A210_CENTER_RESULT_ROOT "${tournament_root}/u8-center"
fi
if stage_selected negshift; then
  run_isolated_stage negative_shift \
    run_a210_negative_shift_requant_ab.sh A210_NEGSHIFT_RESULT_ROOT \
    "${tournament_root}/negative-shift"
fi
if stage_selected sliding; then
  run_isolated_stage sliding_x run_a210_depthwise_sliding_x_ab.sh \
    A210_SLIDING_RESULT_ROOT "${tournament_root}/sliding-x"
fi
if stage_selected partition; then
  run_isolated_stage partition run_a210_f32_partition_ab.sh \
    A210_F32_PARTITION_RESULT_ROOT "${tournament_root}/partition"
fi
if stage_selected panel; then
  run_isolated_stage panel_pack run_a210_f32_panel_pack_ab.sh \
    A210_F32_PANEL_RESULT_ROOT "${tournament_root}/panel-pack"
fi

python3 "${tournament_repo_root}/tools/rvv_mock/summarize_candidate_tournament.py" \
  "${tournament_root}" --accept-gain-pct "${tournament_accept_gain}"

set_stable_environment
while IFS='=' read -r winner_key winner_value; do
  [[ -z "${winner_key}" ]] && continue
  case "${winner_key}" in
    TFLITE_RVV_*) export "${winner_key}=${winner_value}" ;;
    *)
      echo "Unsafe winner key: ${winner_key}" >&2
      exit 2
      ;;
  esac
done <"${tournament_root}/winners.env"
env | LC_ALL=C sort | sed -n '/^TFLITE_RVV_/p' \
  >"${tournament_root}/final-env.txt"

final_root="${tournament_root}/final"
run_six_model_suite final "${final_root}" \
  "${A210_TOURNAMENT_FINAL_RUNS:-100}" \
  "${A210_TOURNAMENT_FINAL_WARMUP_RUNS:-10}"
python3 "${tournament_repo_root}/tools/rvv_mock/evaluate_final_candidate.py" \
  "${final_root}/summary.csv" "${final_root}/4t" \
  --baseline-summary "${baseline_root}/summary.csv"
echo "DONE,result_root=${tournament_root}"
