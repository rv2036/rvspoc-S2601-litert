#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

scan_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
scan_repo_root="$(cd "${scan_script_dir}/.." && pwd)"
scan_cxx="${RVSPOC_RISCV_CXX:-riscv64-linux-gnu-g++}"
scan_nm="${RVSPOC_RISCV_NM:-riscv64-linux-gnu-nm}"
scan_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
scan_tmp_dir="$(mktemp -d)"
trap 'rm -rf -- "${scan_tmp_dir}"' EXIT

scan_harness="${scan_repo_root}/tools/rvv_mock/int8_depthwise_instruction_bench.cc"
read -r -a scan_shapes <<<"${RVSPOC_INT8_DEPTHWISE_SCAN_SHAPES:-7:7:32:3 7:7:96:3 7:7:144:5 14:14:240:5}"
read -r -a scan_variants <<<"${RVSPOC_INT8_DEPTHWISE_SCAN_VARIANTS:-baseline:0:0:0:0:0:0:0:0:0 fullact:1:0:0:0:0:0:0:0:0}"
scan_iterations="${RVSPOC_INT8_DEPTHWISE_SCAN_ITERATIONS:-1}"

echo "shape,variant,calls,range_instructions,total_instructions,checksum"
for scan_spec in "${scan_variants[@]}"; do
  scan_variant="${scan_spec%%:*}"
  IFS=: read -r _ scan_full_activation scan_prepared_shift scan_fused_requant \
    scan_sliding_5x5 scan_sliding_5x5_edges scan_sliding_5x5_width7 \
    scan_width7_tail3 scan_samepad_tail2 scan_samepad_edges_exact \
    <<<"${scan_spec}"
  scan_binary="${scan_tmp_dir}/int8_depthwise_${scan_variant}"
  scan_compile_options=(
    -std=c++17 -O3 -DNDEBUG -march=rv64gcv -mabi=lp64d
    -mtune=sifive-7-series -no-pie
    -DTFLITE_RVV_STANDALONE=1
    -DTFLITE_RVV_DEPTHWISE_INSTRUCTION_SCAN=1
    -DTFLITE_RVV_REQUANT_NEGATIVE_PREBIAS=1
  )
  if [[ "${scan_full_activation}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_DEPTHWISE_FULL_ACTIVATION_FASTPATH=1
    )
  fi
  if [[ "${scan_prepared_shift}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT=1
    )
  fi
  if [[ "${scan_fused_requant}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT=1
    )
  fi
  if [[ "${scan_sliding_5x5}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5=1
    )
  fi
  if [[ "${scan_sliding_5x5_edges}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_EDGES=1
    )
  fi
  if [[ "${scan_sliding_5x5_width7}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_WIDTH7=1
    )
  fi
  if [[ "${scan_width7_tail3}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_DEPTHWISE_WIDTH7_TAIL3=1
    )
  fi
  if [[ "${scan_samepad_tail2}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_TAIL2=1
    )
  fi
  if [[ "${scan_samepad_edges_exact}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_EDGES_EXACT=1
    )
  fi
  "${scan_cxx}" "${scan_compile_options[@]}" -I"${scan_repo_root}" \
    "${scan_harness}" -o "${scan_binary}"

  for scan_shape in "${scan_shapes[@]}"; do
    IFS=: read -r scan_height scan_width scan_channels scan_filter \
      <<<"${scan_shape}"
    scan_symbol_pattern="DepthwiseConvInt8PixelBlockedRows"
    if [[ "${scan_sliding_5x5}" == "1" ]]; then
      if [[ "${scan_sliding_5x5_width7}" == "1" ]]; then
        if [[ "${scan_samepad_edges_exact}" == "1" &&
              "${scan_filter}" == "5" && "${scan_width}" == "7" ]]; then
          scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<true, true, false, false>'
        elif [[ "${scan_samepad_edges_exact}" == "1" &&
                "${scan_filter}" == "5" && "${scan_width}" -ge 10 ]]; then
          scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<true, false, false, true>'
        elif [[ "${scan_samepad_edges_exact}" == "1" &&
                "${scan_filter}" == "5" ]]; then
          scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<true, false, false, false>'
        elif [[ "${scan_samepad_edges_exact}" == "1" ]]; then
          scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<false, false, false, false>'
        elif [[ "${scan_samepad_tail2}" == "1" &&
              "${scan_filter}" == "5" && "${scan_width}" == "7" ]]; then
          scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<true, true, false>'
        elif [[ "${scan_samepad_tail2}" == "1" &&
                "${scan_filter}" == "5" && "${scan_width}" -ge 6 ]] &&
             (( scan_width % 4 == 2 )); then
          scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<true, false, true>'
        elif [[ "${scan_samepad_tail2}" == "1" &&
                "${scan_filter}" == "5" ]]; then
          scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<true, false, false>'
        elif [[ "${scan_samepad_tail2}" == "1" ]]; then
          scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<false, false, false>'
        elif [[ "${scan_filter}" == "5" && "${scan_width}" == "7" ]]; then
          scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<true, true>'
        elif [[ "${scan_filter}" == "5" &&
                ( "${scan_width}" -ge 10 ||
                  "${scan_sliding_5x5_edges}" == "1" ) ]]; then
          scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<true, false>'
        else
          scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<false, false>'
        fi
      elif [[ "${scan_filter}" == "5" &&
              ( "${scan_width}" -ge 10 ||
                "${scan_sliding_5x5_edges}" == "1" ) ]]; then
        scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<true>'
      else
        scan_symbol_pattern='DepthwiseConvInt8PixelBlockedRows<false>'
      fi
    fi
    scan_symbol="$(${scan_nm} -S --size-sort "${scan_binary}" | c++filt | \
      awk -v pattern="${scan_symbol_pattern}" \
        'index($0, pattern) {print $1, $2; exit}')"
    read -r scan_start_hex scan_size_hex <<<"${scan_symbol}"
    if [[ -z "${scan_start_hex:-}" || -z "${scan_size_hex:-}" ]]; then
      echo "Unable to locate ${scan_symbol_pattern}" >&2
      exit 1
    fi
    printf -v scan_end_hex '%x' \
      "$((16#${scan_start_hex} + 16#${scan_size_hex} - 1))"
    scan_log="${scan_tmp_dir}/${scan_shape}-${scan_variant}.log"
    scan_total_log="${scan_tmp_dir}/${scan_shape}-${scan_variant}-total.log"
    scan_output="$(${scan_qemu} -one-insn-per-tb -d exec,nochain \
      -dfilter "0x${scan_start_hex}..0x${scan_end_hex}" -D "${scan_log}" \
      -cpu rv64,v=true,vlen=128,vext_spec=v1.0 \
      -L /usr/riscv64-linux-gnu "${scan_binary}" \
      "${scan_height}" "${scan_width}" "${scan_channels}" "${scan_filter}" \
      "${scan_iterations}")"
    scan_instructions="$(rg -c '^Trace ' "${scan_log}")"
    scan_total_output="$(${scan_qemu} -one-insn-per-tb -d exec,nochain \
      -D "${scan_total_log}" \
      -cpu rv64,v=true,vlen=128,vext_spec=v1.0 \
      -L /usr/riscv64-linux-gnu "${scan_binary}" \
      "${scan_height}" "${scan_width}" "${scan_channels}" "${scan_filter}" \
      "${scan_iterations}")"
    scan_total_instructions="$(rg -c '^Trace ' "${scan_total_log}")"
    scan_checksum="$(sed -n 's/.*checksum=//p' <<<"${scan_output}")"
    scan_total_checksum="$(sed -n 's/.*checksum=//p' \
      <<<"${scan_total_output}")"
    if [[ "${scan_checksum}" != "${scan_total_checksum}" ]]; then
      echo "Filtered and total instruction runs produced different checksums" >&2
      exit 1
    fi
    echo "h${scan_height}_w${scan_width}_c${scan_channels}_f${scan_filter},${scan_variant},${scan_iterations},${scan_instructions},${scan_total_instructions},${scan_checksum}"
  done
done
