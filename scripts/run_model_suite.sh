#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

suite_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
suite_repo_root="$(cd "${suite_script_dir}/.." && pwd)"
suite_mode="${1:-qemu}"
suite_threads="${2:-4}"
suite_binary="${BENCHMARK_MODEL:-${suite_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
suite_vlen="${RVV_VLEN:-}"
suite_runs="${MODEL_BENCH_RUNS:-1}"
suite_warmup_runs="${MODEL_BENCH_WARMUP_RUNS:-1}"
suite_result_dir="${MODEL_BENCH_RESULT_DIR:-${suite_repo_root}/benchmark-results/suite-${suite_mode}-${suite_threads}t}"
suite_cpuset="${MODEL_BENCH_CPUSET:-}"
suite_perf_events="${MODEL_BENCH_PERF_EVENTS:-}"
suite_label_filter="${MODEL_BENCH_LABELS:-}"

if [[ ! -x "${suite_binary}" ]]; then
  echo "Missing benchmark binary: ${suite_binary}" >&2
  exit 1
fi

case "${suite_mode}" in
  qemu)
    suite_vlen="${suite_vlen:-256}"
    suite_runner=(qemu-riscv64 -cpu "rv64,v=true,vlen=${suite_vlen},vext_spec=v1.0" -L /usr/riscv64-linux-gnu)
    ;;
  native)
    # Native VLEN is a hardware property.  Do not label it with the QEMU
    # default when RVV_VLEN was not explicitly supplied.
    suite_vlen="${suite_vlen:-hardware}"
    suite_runner=()
    if [[ -n "${suite_cpuset}" ]]; then
      if ! command -v taskset >/dev/null; then
        echo "MODEL_BENCH_CPUSET requires taskset" >&2
        exit 1
      fi
      suite_runner+=(taskset -c "${suite_cpuset}")
    fi
    if [[ -n "${suite_perf_events}" ]] && ! command -v perf >/dev/null; then
      echo "MODEL_BENCH_PERF_EVENTS requires perf" >&2
      exit 1
    fi
    ;;
  *)
    echo "Usage: $0 [qemu|native] [threads]" >&2
    exit 2
    ;;
esac

mkdir -p "${suite_result_dir}"
truncate -s $((224 * 224 * 3 * 4)) "${suite_result_dir}/input_f32_224.bin"
truncate -s $((224 * 224 * 3)) "${suite_result_dir}/input_u8_224.bin"

suite_labels=(
  mobilenet_v1_fp32
  mobilenet_v1_u8
  mobilenet_v2_fp32
  mobilenet_v2_u8
  efficientnet_lite0_fp32
  efficientnet_lite0_int8
)
suite_models=(
  mobilenet_v1_1.0_224.tflite
  mobilenet_v1_1.0_224_quant.tflite
  mobilenet_v2_1.0_224.tflite
  mobilenet_v2_1.0_224_quant.tflite
  efficientnet-lite0/efficientnet-lite0-fp32.tflite
  efficientnet-lite0/efficientnet-lite0-int8.tflite
)
suite_inputs=(
  input_f32_224.bin
  input_u8_224.bin
  input_f32_224.bin
  input_u8_224.bin
  input_f32_224.bin
  input_u8_224.bin
)
suite_input_layers=(input input input input images images)
suite_selected_labels=()

for suite_index in "${!suite_labels[@]}"; do
  suite_label="${suite_labels[${suite_index}]}"
  if [[ -n "${suite_label_filter}" &&
        " ${suite_label_filter} " != *" ${suite_label} "* ]]; then
    continue
  fi
  suite_selected_labels+=("${suite_label}")
  suite_model="${suite_repo_root}/models/${suite_models[${suite_index}]}"
  suite_input="${suite_result_dir}/${suite_inputs[${suite_index}]}"
  suite_input_layer="${suite_input_layers[${suite_index}]}"
  if [[ ! -f "${suite_model}" ]]; then
    echo "Missing model: ${suite_model}" >&2
    exit 1
  fi

  echo "RUN,${suite_label},mode=${suite_mode},threads=${suite_threads},vlen=${suite_vlen},cpuset=${suite_cpuset:-unbound},perf=${suite_perf_events:-disabled}"
  suite_model_runner=("${suite_runner[@]}")
  if [[ "${suite_mode}" == "native" && -n "${suite_perf_events}" ]]; then
    suite_model_runner+=(
      perf stat --no-big-num -x ';' -e "${suite_perf_events}"
      -o "${suite_result_dir}/${suite_label}.perf.csv" --
    )
  fi
  "${suite_model_runner[@]}" "${suite_binary}" \
    --graph="${suite_model}" \
    --num_threads="${suite_threads}" \
    --num_runs="${suite_runs}" \
    --min_secs=0 \
    --max_secs=300 \
    --warmup_runs="${suite_warmup_runs}" \
    --warmup_min_secs=0 \
    --input_layer="${suite_input_layer}" \
    --input_layer_shape=1,224,224,3 \
    --input_layer_value_files="${suite_input_layer}:${suite_input}" \
    --output_filepath="${suite_result_dir}/${suite_label}.output.bin" \
    --enable_op_profiling=true \
    --op_profiling_output_mode=csv \
    --op_profiling_output_file="${suite_result_dir}/${suite_label}.profile.csv" \
    2>&1 | tee "${suite_result_dir}/${suite_label}.log"
done

if [[ ${#suite_selected_labels[@]} -eq 0 ]]; then
  echo "MODEL_BENCH_LABELS selected no known models: ${suite_label_filter}" >&2
  exit 2
fi

echo "SUMMARY,result_dir=${suite_result_dir}"
for suite_label in "${suite_selected_labels[@]}"; do
  suite_timing="$(sed -n 's/.*Inference (avg): \([^ ]*\).*/\1/p' "${suite_result_dir}/${suite_label}.log" | tail -1)"
  echo "RESULT,${suite_label},avg_us=${suite_timing:-missing}"
done
