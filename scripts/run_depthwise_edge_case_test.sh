#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Differential edge-case sweep for the depthwise kernels.  Each runtime-switch
# setting runs the whole shape sweep into one blob; the optimized schedules must
# be bit-identical to the reference ones, so the blobs have to match exactly.
#
# Covers CLAUDE.md's required cases: degenerate and tiny inputs, channel counts
# that are not vector-length multiples, block-boundary widths, VALID and SAME
# padding, stride 1 and 2, and misaligned input/filter/bias/output pointers.
set -euo pipefail

edge_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
edge_repo_root="$(cd "${edge_script_dir}/.." && pwd)"
edge_cxx="${RVSPOC_RISCV_CXX:-riscv64-linux-gnu-g++}"
edge_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
edge_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
edge_tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "${edge_tmp_dir}"' EXIT

edge_binary="${edge_tmp_dir}/depthwise_edge_case_test"
"${edge_cxx}" -std=c++17 -O2 -DNDEBUG -march=rv64gcv -mabi=lp64d \
  -mtune=thead-c906 -no-pie \
  -DTFLITE_RVV_STANDALONE=1 \
  -DTFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5=1 \
  -DTFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5_EDGES=1 \
  -DTFLITE_RVV_UINT8_DEPTHWISE_PIXEL_BLOCKS=1 \
  -I"${edge_repo_root}" \
  "${edge_repo_root}/tools/rvv_mock/depthwise_edge_case_test.cc" \
  -o "${edge_binary}"

# dtype:label:environment assignments; the first entry of each dtype is the
# reference every later entry is compared against.
edge_configurations=(
  "f32:reference:TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5=0 TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5_EDGES=0"
  "f32:interior:TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5=1 TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5_EDGES=0"
  "f32:edges:TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5=1 TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5_EDGES=1"
  "u8:reference:TFLITE_RVV_UINT8_DEPTHWISE_X_TILE=1"
  "u8:tile2:TFLITE_RVV_UINT8_DEPTHWISE_X_TILE=2"
  "u8:tile4:TFLITE_RVV_UINT8_DEPTHWISE_X_TILE=4"
)

edge_status=0
for edge_vlen in 128 256 512; do
  declare -A edge_reference=()
  for edge_configuration in "${edge_configurations[@]}"; do
    edge_dtype="${edge_configuration%%:*}"
    edge_rest="${edge_configuration#*:}"
    edge_label="${edge_rest%%:*}"
    edge_environment="${edge_rest#*:}"
    edge_blob="${edge_tmp_dir}/${edge_dtype}-${edge_label}-${edge_vlen}.bin"
    edge_cases="$(env ${edge_environment} \
      "${edge_qemu}" -cpu "rv64,v=true,vlen=${edge_vlen},vext_spec=v1.0" \
      -L "${edge_sysroot}" "${edge_binary}" "${edge_dtype}" "${edge_blob}")"
    if [[ "${edge_label}" == "reference" ]]; then
      edge_reference["${edge_dtype}"]="${edge_blob}"
      echo "REFERENCE,${edge_dtype},vlen=${edge_vlen},${edge_cases},sha256=$(sha256sum "${edge_blob}" | awk '{print $1}')"
      continue
    fi
    if cmp -s "${edge_reference[${edge_dtype}]}" "${edge_blob}"; then
      echo "OK,${edge_dtype},${edge_label},vlen=${edge_vlen},${edge_cases}"
    else
      echo "MISMATCH,${edge_dtype},${edge_label},vlen=${edge_vlen},bytes_differing=$(cmp -l "${edge_reference[${edge_dtype}]}" "${edge_blob}" | wc -l)" >&2
      edge_status=1
    fi
  done
done
exit "${edge_status}"
