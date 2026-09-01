#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

correctness_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
correctness_repo_root="$(cd "${correctness_script_dir}/.." && pwd)"
correctness_scalar_binary="${SCALAR_BENCHMARK_MODEL:-${correctness_repo_root}/build-rv64-scalar/tools/benchmark/benchmark_model}"
correctness_rvv_binary="${BENCHMARK_MODEL:-${correctness_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
correctness_result_dir="${MODEL_CORRECTNESS_RESULT_DIR:-${correctness_repo_root}/benchmark-results/correctness}"
correctness_threads="${MODEL_CORRECTNESS_THREADS:-1}"

for correctness_binary in "${correctness_scalar_binary}" "${correctness_rvv_binary}"; do
  if [[ ! -x "${correctness_binary}" ]]; then
    echo "Missing benchmark binary: ${correctness_binary}" >&2
    exit 1
  fi
done

mkdir -p "${correctness_result_dir}/scalar"
truncate -s $((224 * 224 * 3 * 4)) "${correctness_result_dir}/input_f32_224.bin"
truncate -s $((224 * 224 * 3)) "${correctness_result_dir}/input_u8_224.bin"

correctness_labels=(
  mobilenet_v1_fp32
  mobilenet_v1_u8
  mobilenet_v2_fp32
  mobilenet_v2_u8
  efficientnet_lite0_fp32
  efficientnet_lite0_int8
)
correctness_models=(
  mobilenet_v1_1.0_224.tflite
  mobilenet_v1_1.0_224_quant.tflite
  mobilenet_v2_1.0_224.tflite
  mobilenet_v2_1.0_224_quant.tflite
  efficientnet-lite0/efficientnet-lite0-fp32.tflite
  efficientnet-lite0/efficientnet-lite0-int8.tflite
)
correctness_inputs=(
  input_f32_224.bin
  input_u8_224.bin
  input_f32_224.bin
  input_u8_224.bin
  input_f32_224.bin
  input_u8_224.bin
)
correctness_input_layers=(input input input input images images)
correctness_dtypes=(f32 u8 f32 u8 f32 i8)
correctness_max_errors=(2e-6 2 2e-6 3 1e-6 1)

run_model() {
  local runner_kind="$1"
  local binary="$2"
  local cpu="$3"
  local model="$4"
  local input_layer="$5"
  local input_file="$6"
  local output_file="$7"
  local runner=(qemu-riscv64 -L /usr/riscv64-linux-gnu)
  if [[ "${runner_kind}" == "rvv" ]]; then
    runner+=( -cpu "${cpu}" )
  fi
  "${runner[@]}" "${binary}" \
    --graph="${model}" \
    --num_threads="${correctness_threads}" \
    --num_runs=1 \
    --min_secs=0 \
    --max_secs=300 \
    --warmup_runs=0 \
    --warmup_min_secs=0 \
    --input_layer="${input_layer}" \
    --input_layer_shape=1,224,224,3 \
    --input_layer_value_files="${input_layer}:${input_file}" \
    --output_filepath="${output_file}" >/dev/null
}

for correctness_index in "${!correctness_labels[@]}"; do
  correctness_label="${correctness_labels[${correctness_index}]}"
  correctness_model="${correctness_repo_root}/models/${correctness_models[${correctness_index}]}"
  correctness_input="${correctness_result_dir}/${correctness_inputs[${correctness_index}]}"
  correctness_input_layer="${correctness_input_layers[${correctness_index}]}"
  if [[ ! -f "${correctness_model}" ]]; then
    echo "Missing model: ${correctness_model}" >&2
    exit 1
  fi
  echo "REFERENCE,${correctness_label},isa=rv64gc"
  run_model scalar "${correctness_scalar_binary}" "" "${correctness_model}" \
    "${correctness_input_layer}" "${correctness_input}" \
    "${correctness_result_dir}/scalar/${correctness_label}.bin"
done

for correctness_vlen in 128 256 512; do
  correctness_vlen_dir="${correctness_result_dir}/vlen-${correctness_vlen}"
  mkdir -p "${correctness_vlen_dir}"
  for correctness_index in "${!correctness_labels[@]}"; do
    correctness_label="${correctness_labels[${correctness_index}]}"
    correctness_model="${correctness_repo_root}/models/${correctness_models[${correctness_index}]}"
    correctness_input="${correctness_result_dir}/${correctness_inputs[${correctness_index}]}"
    correctness_input_layer="${correctness_input_layers[${correctness_index}]}"
    correctness_output="${correctness_vlen_dir}/${correctness_label}.bin"
    echo "RUN,${correctness_label},vlen=${correctness_vlen}"
    run_model rvv "${correctness_rvv_binary}" \
      "rv64,v=true,vlen=${correctness_vlen},vext_spec=v1.0" \
      "${correctness_model}" "${correctness_input_layer}" \
      "${correctness_input}" "${correctness_output}"
    python3 "${correctness_repo_root}/tools/rvv_mock/compare_outputs.py" \
      "${correctness_dtypes[${correctness_index}]}" \
      "${correctness_result_dir}/scalar/${correctness_label}.bin" \
      "${correctness_output}" \
      --max-error "${correctness_max_errors[${correctness_index}]}"
  done
done

echo "DONE,result_dir=${correctness_result_dir}"
