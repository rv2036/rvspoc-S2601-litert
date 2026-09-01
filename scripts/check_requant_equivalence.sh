#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

equiv_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
equiv_repo_root="$(cd "${equiv_script_dir}/.." && pwd)"
equiv_binary="${BENCHMARK_MODEL:-${equiv_repo_root}/build-rv64/tools/benchmark/benchmark_model}"
equiv_result_dir="${REQUANT_EQUIV_RESULT_DIR:-${equiv_repo_root}/benchmark-results/requant-equivalence}"

if [[ ! -x "${equiv_binary}" ]]; then
  echo "Missing RISC-V benchmark binary: ${equiv_binary}" >&2
  exit 1
fi

mkdir -p "${equiv_result_dir}"
truncate -s $((224 * 224 * 3)) "${equiv_result_dir}/input_u8_224.bin"

equiv_labels=(mobilenet_v1_u8 mobilenet_v2_u8 efficientnet_lite0_int8)
equiv_models=(
  mobilenet_v1_1.0_224_quant.tflite
  mobilenet_v2_1.0_224_quant.tflite
  efficientnet-lite0/efficientnet-lite0-int8.tflite
)
equiv_input_layers=(input input images)

for equiv_vlen in 128 256 512; do
  for equiv_index in "${!equiv_labels[@]}"; do
    equiv_label="${equiv_labels[${equiv_index}]}"
    equiv_model="${equiv_repo_root}/models/${equiv_models[${equiv_index}]}"
    equiv_input_layer="${equiv_input_layers[${equiv_index}]}"
    for equiv_mode in scalar vector; do
      equiv_enabled=0
      [[ "${equiv_mode}" == "vector" ]] && equiv_enabled=1
      equiv_output="${equiv_result_dir}/${equiv_label}.vlen-${equiv_vlen}.${equiv_mode}.bin"
      TFLITE_RVV_REQUANT="${equiv_enabled}" qemu-riscv64 \
        -cpu "rv64,v=true,vlen=${equiv_vlen},vext_spec=v1.0" \
        -L /usr/riscv64-linux-gnu \
        "${equiv_binary}" \
        --graph="${equiv_model}" \
        --num_threads=1 \
        --num_runs=1 \
        --min_secs=0 \
        --max_secs=300 \
        --warmup_runs=0 \
        --warmup_min_secs=0 \
        --input_layer="${equiv_input_layer}" \
        --input_layer_shape=1,224,224,3 \
        --input_layer_value_files="${equiv_input_layer}:${equiv_result_dir}/input_u8_224.bin" \
        --output_filepath="${equiv_output}" >/dev/null
    done
    equiv_scalar_output="${equiv_result_dir}/${equiv_label}.vlen-${equiv_vlen}.scalar.bin"
    equiv_vector_output="${equiv_result_dir}/${equiv_label}.vlen-${equiv_vlen}.vector.bin"
    if ! cmp -s "${equiv_scalar_output}" "${equiv_vector_output}"; then
      echo "FAIL,${equiv_label},vlen=${equiv_vlen},requant_outputs_differ" >&2
      exit 1
    fi
    echo "PASS,${equiv_label},vlen=${equiv_vlen},sha256=$(sha256sum "${equiv_vector_output}" | awk '{print $1}')"
  done
done

echo "DONE,result_dir=${equiv_result_dir}"
