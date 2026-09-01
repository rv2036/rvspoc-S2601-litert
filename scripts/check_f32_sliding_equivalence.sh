#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Verify that the FP32 5x5 rolling-window depthwise path produces bit-identical
# output to the generic tiled path, under QEMU at VLEN 128/256/512.  The rolling
# path keeps the generic accumulation order, so any difference is a bug rather
# than an accepted rounding change.
set -euo pipefail

sliding_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sliding_repo_root="$(cd "${sliding_script_dir}/.." && pwd)"
sliding_binary="${BENCHMARK_MODEL:?set BENCHMARK_MODEL to the candidate binary}"
sliding_result_dir="${F32_SLIDING_RESULT_DIR:-${sliding_repo_root}/benchmark-results/f32-sliding-equivalence}"
sliding_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"

if [[ ! -x "${sliding_binary}" ]]; then
  echo "Missing benchmark binary: ${sliding_binary}" >&2
  exit 1
fi

mkdir -p "${sliding_result_dir}"
truncate -s $((224 * 224 * 3 * 4)) "${sliding_result_dir}/input_f32_224.bin"

# Every FP32 model runs: EfficientNet exercises the 5x5 rolling path, while the
# two MobileNets are controls that must be untouched by it.
sliding_labels=(efficientnet_lite0_fp32 mobilenet_v1_fp32 mobilenet_v2_fp32)
sliding_models=(
  efficientnet-lite0/efficientnet-lite0-fp32.tflite
  mobilenet_v1_1.0_224.tflite
  mobilenet_v2_1.0_224.tflite
)
sliding_input_layers=(images input input)

sliding_status=0
for sliding_index in "${!sliding_labels[@]}"; do
  sliding_label="${sliding_labels[${sliding_index}]}"
  for sliding_vlen in 128 256 512; do
    sliding_hashes=()
    # off / interior only / interior plus padding and tail blocks
    for sliding_switch in 0:0 1:0 1:1; do
      sliding_main="${sliding_switch%%:*}"
      sliding_edges="${sliding_switch##*:}"
      sliding_output="${sliding_result_dir}/${sliding_label}.vlen${sliding_vlen}.sw${sliding_main}${sliding_edges}.bin"
      TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5="${sliding_main}" \
      TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5_EDGES="${sliding_edges}" \
      qemu-riscv64 -cpu "rv64,v=true,vlen=${sliding_vlen},vext_spec=v1.0" \
        -L "${sliding_sysroot}" "${sliding_binary}" \
        --graph="${sliding_repo_root}/models/${sliding_models[${sliding_index}]}" \
        --num_threads=1 --num_runs=1 --min_secs=0 --max_secs=300 \
        --warmup_runs=0 --warmup_min_secs=0 \
        --input_layer="${sliding_input_layers[${sliding_index}]}" \
        --input_layer_shape=1,224,224,3 \
        --input_layer_value_files="${sliding_input_layers[${sliding_index}]}:${sliding_result_dir}/input_f32_224.bin" \
        --output_filepath="${sliding_output}" \
        >"${sliding_result_dir}/${sliding_label}.vlen${sliding_vlen}.sw${sliding_main}${sliding_edges}.log" 2>&1
      sliding_hashes+=("$(sha256sum "${sliding_output}" | awk '{print $1}')")
    done
    if [[ "${sliding_hashes[0]}" == "${sliding_hashes[1]}" &&
          "${sliding_hashes[0]}" == "${sliding_hashes[2]}" ]]; then
      echo "OK,${sliding_label},vlen=${sliding_vlen},sha256=${sliding_hashes[0]}"
    else
      echo "MISMATCH,${sliding_label},vlen=${sliding_vlen},off=${sliding_hashes[0]},interior=${sliding_hashes[1]},edges=${sliding_hashes[2]}" >&2
      sliding_status=1
    fi
  done
done
exit "${sliding_status}"
