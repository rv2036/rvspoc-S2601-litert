#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Per-shape guest instruction counts for the uint8 depthwise kernel, mirroring
# run_int8_depthwise_instruction_scan.sh.  QEMU's -dfilter restricts the
# execution trace to the kernel's own address range, so the numbers isolate the
# kernel from the rest of the process.
set -euo pipefail

u8_scan_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
u8_scan_repo_root="$(cd "${u8_scan_script_dir}/.." && pwd)"
u8_scan_cxx="${RVSPOC_RISCV_CXX:-riscv64-linux-gnu-g++}"
u8_scan_nm="${RVSPOC_RISCV_NM:-riscv64-linux-gnu-nm}"
u8_scan_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
u8_scan_tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "${u8_scan_tmp_dir}"' EXIT

u8_scan_harness="${u8_scan_repo_root}/tools/rvv_mock/u8_depthwise_instruction_bench.cc"
# MobileNet's stride-1 uint8 depthwise shapes.
read -r -a u8_scan_shapes <<<"${RVSPOC_U8_DEPTHWISE_SCAN_SHAPES:-112:112:32:3 56:56:128:3 28:28:256:3 14:14:512:3 7:7:1024:3}"
# variant:tile -- tile 1 is the one-pixel scratch schedule
read -r -a u8_scan_variants <<<"${RVSPOC_U8_DEPTHWISE_SCAN_VARIANTS:-tile1:1 tile2:2 tile4:4}"
u8_scan_iterations="${RVSPOC_U8_DEPTHWISE_SCAN_ITERATIONS:-1}"

symbol_range() {
  local binary="$1"
  local pattern="$2"
  # Restrict to text symbols: --size-sort otherwise returns the kernel's
  # one-byte function-local statics before the function itself.
  "${u8_scan_nm}" -S --size-sort "${binary}" | c++filt |
    awk -v pattern="${pattern}" \
      '$3 ~ /^[WTt]$/ && index($0, pattern) {print $1, $2; exit}'
}

echo "shape,variant,iterations,kernel_instructions,total_instructions,checksum"
for u8_scan_spec in "${u8_scan_variants[@]}"; do
  u8_scan_variant="${u8_scan_spec%%:*}"
  IFS=: read -r _ u8_scan_tile <<<"${u8_scan_spec}"
  u8_scan_binary="${u8_scan_tmp_dir}/u8_depthwise_${u8_scan_variant}"
  u8_scan_compile_options=(
    -std=c++17 -O3 -DNDEBUG -march=rv64gcv -mabi=lp64d
    -mtune=thead-c906 -no-pie
    -DTFLITE_RVV_STANDALONE=1
    -DTFLITE_RVV_DEPTHWISE_INSTRUCTION_SCAN=1
    -DTFLITE_RVV_UINT8_DEPTHWISE_PIXEL_BLOCKS=1
  )
  "${u8_scan_cxx}" "${u8_scan_compile_options[@]}" -I"${u8_scan_repo_root}" \
    "${u8_scan_harness}" -o "${u8_scan_binary}"

  # The kernel spans the dispatching rows function and the blocked schedule.
  u8_scan_ranges=()
  while read -r u8_scan_start_hex u8_scan_size_hex; do
    [[ -z "${u8_scan_start_hex:-}" ]] && continue
    printf -v u8_scan_end_hex '%x' \
      "$((16#${u8_scan_start_hex} + 16#${u8_scan_size_hex} - 1))"
    u8_scan_ranges+=("0x${u8_scan_start_hex}..0x${u8_scan_end_hex}")
  done < <(
    symbol_range "${u8_scan_binary}" "DepthwiseConv3x3UInt8Rows"
    symbol_range "${u8_scan_binary}" "DepthwiseConvUInt8PixelBlockedRows"
  )
  if [[ ${#u8_scan_ranges[@]} -eq 0 ]]; then
    echo "Unable to locate the FP32 depthwise kernel symbols" >&2
    exit 1
  fi
  u8_scan_filter="$(IFS=,; echo "${u8_scan_ranges[*]}")"

  for u8_scan_shape in "${u8_scan_shapes[@]}"; do
    IFS=: read -r u8_scan_height u8_scan_width u8_scan_channels \
      u8_scan_filter_size <<<"${u8_scan_shape}"
    u8_scan_log="${u8_scan_tmp_dir}/${u8_scan_shape}-${u8_scan_variant}.log"
    u8_scan_total_log="${u8_scan_tmp_dir}/${u8_scan_shape}-${u8_scan_variant}-total.log"
    u8_scan_output="$(TFLITE_RVV_UINT8_DEPTHWISE_X_TILE="${u8_scan_tile}" \
      ${u8_scan_qemu} -one-insn-per-tb -d exec,nochain \
      -dfilter "${u8_scan_filter}" -D "${u8_scan_log}" \
      -cpu rv64,v=true,vlen=128,vext_spec=v1.0 \
      -L /usr/riscv64-linux-gnu "${u8_scan_binary}" \
      "${u8_scan_height}" "${u8_scan_width}" "${u8_scan_channels}" \
      "${u8_scan_filter_size}" "${u8_scan_iterations}")"
    u8_scan_instructions="$(grep -c '^Trace ' "${u8_scan_log}" || true)"
    u8_scan_total_output="$(TFLITE_RVV_UINT8_DEPTHWISE_X_TILE="${u8_scan_tile}" \
      ${u8_scan_qemu} -one-insn-per-tb -d exec,nochain \
      -D "${u8_scan_total_log}" \
      -cpu rv64,v=true,vlen=128,vext_spec=v1.0 \
      -L /usr/riscv64-linux-gnu "${u8_scan_binary}" \
      "${u8_scan_height}" "${u8_scan_width}" "${u8_scan_channels}" \
      "${u8_scan_filter_size}" "${u8_scan_iterations}")"
    u8_scan_total_instructions="$(grep -c '^Trace ' "${u8_scan_total_log}" || true)"
    u8_scan_checksum="$(sed -n 's/.*checksum=//p' <<<"${u8_scan_output}")"
    u8_scan_total_checksum="$(sed -n 's/.*checksum=//p' \
      <<<"${u8_scan_total_output}")"
    if [[ "${u8_scan_checksum}" != "${u8_scan_total_checksum}" ]]; then
      echo "Filtered and total runs produced different checksums" >&2
      exit 1
    fi
    echo "h${u8_scan_height}_w${u8_scan_width}_c${u8_scan_channels}_f${u8_scan_filter_size},${u8_scan_variant},${u8_scan_iterations},${u8_scan_instructions},${u8_scan_total_instructions},${u8_scan_checksum}"
  done
done
