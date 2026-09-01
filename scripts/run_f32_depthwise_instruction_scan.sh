#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Per-shape guest instruction counts for the FP32 depthwise kernel, mirroring
# run_int8_depthwise_instruction_scan.sh.  QEMU's -dfilter restricts the
# execution trace to the kernel's own address range, so the numbers isolate the
# kernel from the rest of the process.
set -euo pipefail

f32_scan_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
f32_scan_repo_root="$(cd "${f32_scan_script_dir}/.." && pwd)"
f32_scan_cxx="${RVSPOC_RISCV_CXX:-riscv64-linux-gnu-g++}"
f32_scan_nm="${RVSPOC_RISCV_NM:-riscv64-linux-gnu-nm}"
f32_scan_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
f32_scan_tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "${f32_scan_tmp_dir}"' EXIT

f32_scan_harness="${f32_scan_repo_root}/tools/rvv_mock/f32_depthwise_instruction_bench.cc"
# EfficientNet-Lite0's 5x5 stride-1 SAME-pad depthwise shapes, plus a 3x3
# control that the rolling window must never touch.
read -r -a f32_scan_shapes <<<"${RVSPOC_F32_DEPTHWISE_SCAN_SHAPES:-28:28:240:5 14:14:480:5 14:14:672:5 7:7:1152:5 14:14:480:3}"
read -r -a f32_scan_variants <<<"${RVSPOC_F32_DEPTHWISE_SCAN_VARIANTS:-baseline:0:0 interior:1:0 edges:1:1}"
f32_scan_iterations="${RVSPOC_F32_DEPTHWISE_SCAN_ITERATIONS:-1}"

symbol_range() {
  local binary="$1"
  local pattern="$2"
  # Restrict to text symbols: --size-sort otherwise returns the kernel's
  # one-byte function-local statics before the function itself.
  "${f32_scan_nm}" -S --size-sort "${binary}" | c++filt |
    awk -v pattern="${pattern}" \
      '$3 ~ /^[WTt]$/ && index($0, pattern) {print $1, $2; exit}'
}

echo "shape,variant,iterations,kernel_instructions,total_instructions,checksum"
for f32_scan_spec in "${f32_scan_variants[@]}"; do
  f32_scan_variant="${f32_scan_spec%%:*}"
  IFS=: read -r _ f32_scan_sliding f32_scan_edges <<<"${f32_scan_spec}"
  f32_scan_binary="${f32_scan_tmp_dir}/f32_depthwise_${f32_scan_variant}"
  f32_scan_compile_options=(
    -std=c++17 -O3 -DNDEBUG -march=rv64gcv -mabi=lp64d
    -mtune=thead-c906 -no-pie
    -DTFLITE_RVV_STANDALONE=1
    -DTFLITE_RVV_DEPTHWISE_INSTRUCTION_SCAN=1
  )
  if [[ "${f32_scan_sliding}" == "1" ]]; then
    f32_scan_compile_options+=(-DTFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5=1)
  fi
  if [[ "${f32_scan_edges}" == "1" ]]; then
    f32_scan_compile_options+=(-DTFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5_EDGES=1)
  fi
  "${f32_scan_cxx}" "${f32_scan_compile_options[@]}" -I"${f32_scan_repo_root}" \
    "${f32_scan_harness}" -o "${f32_scan_binary}"

  # The kernel spans the generic rows function plus, when compiled in, the two
  # rolling-window instantiations; all of them are counted together.
  f32_scan_ranges=()
  while read -r f32_scan_start_hex f32_scan_size_hex; do
    [[ -z "${f32_scan_start_hex:-}" ]] && continue
    printf -v f32_scan_end_hex '%x' \
      "$((16#${f32_scan_start_hex} + 16#${f32_scan_size_hex} - 1))"
    f32_scan_ranges+=("0x${f32_scan_start_hex}..0x${f32_scan_end_hex}")
  done < <(
    symbol_range "${f32_scan_binary}" "DepthwiseConv3x3F32Rows"
    if [[ "${f32_scan_sliding}" == "1" ]]; then
      symbol_range "${f32_scan_binary}" "DepthwiseConvF32Sliding5x5Block<false>"
    fi
    if [[ "${f32_scan_edges}" == "1" ]]; then
      symbol_range "${f32_scan_binary}" "DepthwiseConvF32Sliding5x5Block<true>"
    fi
  )
  if [[ ${#f32_scan_ranges[@]} -eq 0 ]]; then
    echo "Unable to locate the FP32 depthwise kernel symbols" >&2
    exit 1
  fi
  f32_scan_filter="$(IFS=,; echo "${f32_scan_ranges[*]}")"

  for f32_scan_shape in "${f32_scan_shapes[@]}"; do
    IFS=: read -r f32_scan_height f32_scan_width f32_scan_channels \
      f32_scan_filter_size <<<"${f32_scan_shape}"
    f32_scan_log="${f32_scan_tmp_dir}/${f32_scan_shape}-${f32_scan_variant}.log"
    f32_scan_total_log="${f32_scan_tmp_dir}/${f32_scan_shape}-${f32_scan_variant}-total.log"
    f32_scan_output="$(${f32_scan_qemu} -one-insn-per-tb -d exec,nochain \
      -dfilter "${f32_scan_filter}" -D "${f32_scan_log}" \
      -cpu rv64,v=true,vlen=128,vext_spec=v1.0 \
      -L /usr/riscv64-linux-gnu "${f32_scan_binary}" \
      "${f32_scan_height}" "${f32_scan_width}" "${f32_scan_channels}" \
      "${f32_scan_filter_size}" "${f32_scan_iterations}")"
    f32_scan_instructions="$(grep -c '^Trace ' "${f32_scan_log}" || true)"
    f32_scan_total_output="$(${f32_scan_qemu} -one-insn-per-tb -d exec,nochain \
      -D "${f32_scan_total_log}" \
      -cpu rv64,v=true,vlen=128,vext_spec=v1.0 \
      -L /usr/riscv64-linux-gnu "${f32_scan_binary}" \
      "${f32_scan_height}" "${f32_scan_width}" "${f32_scan_channels}" \
      "${f32_scan_filter_size}" "${f32_scan_iterations}")"
    f32_scan_total_instructions="$(grep -c '^Trace ' "${f32_scan_total_log}" || true)"
    f32_scan_checksum="$(sed -n 's/.*checksum=//p' <<<"${f32_scan_output}")"
    f32_scan_total_checksum="$(sed -n 's/.*checksum=//p' \
      <<<"${f32_scan_total_output}")"
    if [[ "${f32_scan_checksum}" != "${f32_scan_total_checksum}" ]]; then
      echo "Filtered and total runs produced different checksums" >&2
      exit 1
    fi
    echo "h${f32_scan_height}_w${f32_scan_width}_c${f32_scan_channels}_f${f32_scan_filter_size},${f32_scan_variant},${f32_scan_iterations},${f32_scan_instructions},${f32_scan_total_instructions},${f32_scan_checksum}"
  done
done
