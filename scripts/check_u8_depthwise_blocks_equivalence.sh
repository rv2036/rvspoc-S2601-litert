#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Verify that the blocked uint8 depthwise schedule matches the one-pixel scratch
# schedule byte for byte, under QEMU at VLEN 128/256/512.  Both paths feed the
# same RequantizeUInt8ExactRvv, so any difference is a bug.
set -euo pipefail

u8_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
u8_repo_root="$(cd "${u8_script_dir}/.." && pwd)"
u8_binary="${BENCHMARK_MODEL:?set BENCHMARK_MODEL to the candidate binary}"
u8_result_dir="${U8_BLOCKS_RESULT_DIR:-${u8_repo_root}/benchmark-results/u8-depthwise-blocks-equivalence}"
u8_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"

if [[ ! -x "${u8_binary}" ]]; then
  echo "Missing benchmark binary: ${u8_binary}" >&2
  exit 1
fi

mkdir -p "${u8_result_dir}"
truncate -s $((224 * 224 * 3)) "${u8_result_dir}/input_u8_224.bin"
truncate -s $((224 * 224 * 3 * 4)) "${u8_result_dir}/input_f32_224.bin"

# The two uint8 models exercise the blocked path; EfficientNet INT8 and the
# FP32 models are controls that must be untouched by it.
u8_labels=(mobilenet_v1_u8 mobilenet_v2_u8 efficientnet_lite0_int8 mobilenet_v1_fp32)
u8_models=(
  mobilenet_v1_1.0_224_quant.tflite
  mobilenet_v2_1.0_224_quant.tflite
  efficientnet-lite0/efficientnet-lite0-int8.tflite
  mobilenet_v1_1.0_224.tflite
)
u8_input_layers=(input input images input)
u8_inputs=(input_u8_224.bin input_u8_224.bin input_u8_224.bin input_f32_224.bin)

u8_status=0
for u8_index in "${!u8_labels[@]}"; do
  u8_label="${u8_labels[${u8_index}]}"
  for u8_vlen in 128 256 512; do
    u8_hashes=()
    # one-pixel scratch schedule, then blocked schedules of 2 and 4 pixels
    for u8_tile in 1 2 4; do
      u8_output="${u8_result_dir}/${u8_label}.vlen${u8_vlen}.tile${u8_tile}.bin"
      TFLITE_RVV_UINT8_DEPTHWISE_X_TILE="${u8_tile}" \
      qemu-riscv64 -cpu "rv64,v=true,vlen=${u8_vlen},vext_spec=v1.0" \
        -L "${u8_sysroot}" "${u8_binary}" \
        --graph="${u8_repo_root}/models/${u8_models[${u8_index}]}" \
        --num_threads=1 --num_runs=1 --min_secs=0 --max_secs=600 \
        --warmup_runs=0 --warmup_min_secs=0 \
        --input_layer="${u8_input_layers[${u8_index}]}" \
        --input_layer_shape=1,224,224,3 \
        --input_layer_value_files="${u8_input_layers[${u8_index}]}:${u8_result_dir}/${u8_inputs[${u8_index}]}" \
        --output_filepath="${u8_output}" \
        >"${u8_result_dir}/${u8_label}.vlen${u8_vlen}.tile${u8_tile}.log" 2>&1
      u8_hashes+=("$(sha256sum "${u8_output}" | awk '{print $1}')")
    done
    if [[ "${u8_hashes[0]}" == "${u8_hashes[1]}" &&
          "${u8_hashes[0]}" == "${u8_hashes[2]}" ]]; then
      echo "OK,${u8_label},vlen=${u8_vlen},sha256=${u8_hashes[0]}"
    else
      echo "MISMATCH,${u8_label},vlen=${u8_vlen},tile1=${u8_hashes[0]},tile2=${u8_hashes[1]},tile4=${u8_hashes[2]}" >&2
      u8_status=1
    fi
  done
done
exit "${u8_status}"
