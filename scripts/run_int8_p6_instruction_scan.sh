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

scan_harness="${scan_repo_root}/tools/rvv_mock/int8_p6_instruction_bench.cc"
scan_kernel="${scan_repo_root}/tflite/kernels/internal/optimized/rvv/rvv_gemm_c906_i6.cc"
read -r -a scan_shapes <<<"${RVSPOC_INT8_P6_SCAN_SHAPES:-14:16 49:16 196:16 14:32 196:672}"
read -r -a scan_variants <<<"${RVSPOC_INT8_P6_SCAN_VARIANTS:-
  pair_u1:1:0:0:0:0:0:0
  pair_u2:2:0:0:0:0:0:0
  pair_u2_nozero:2:0:0:1:0:0:0
  pair_u4:4:0:0:0:0:0:0
  triple_u2:2:1:0:0:0:0:0
  triple_u2_nozero:2:1:0:1:0:0:0
  triple_u2_reuse:2:1:0:1:1:0:0
  triple_u2_stack:2:1:0:1:0:1:0
  triple_u2_stack_fullact:2:1:0:1:0:1:1
  quad_u2_stack_fullact:2:1:1:1:0:1:1
}"
scan_iterations="${RVSPOC_INT8_P6_SCAN_ITERATIONS:-2}"
if [[ ! "${scan_iterations}" =~ ^[1-9][0-9]*$ ]]; then
  echo "RVSPOC_INT8_P6_SCAN_ITERATIONS must be a positive integer" >&2
  exit 2
fi

echo "shape,variant,calls,range_instructions,total_instructions,checksum"
for scan_spec in "${scan_variants[@]}"; do
  scan_variant="${scan_spec%%:*}"
  scan_remainder="${scan_spec#*:}"
  scan_unroll="${scan_remainder%%:*}"
  scan_remainder="${scan_remainder#*:}"
  scan_triple="${scan_remainder%%:*}"
  scan_remainder="${scan_remainder#*:}"
  scan_quad="${scan_remainder%%:*}"
  scan_remainder="${scan_remainder#*:}"
  scan_skip_zero="${scan_remainder%%:*}"
  scan_remainder="${scan_remainder#*:}"
  scan_reuse="${scan_remainder%%:*}"
  scan_remainder="${scan_remainder#*:}"
  scan_stack="${scan_remainder%%:*}"
  scan_full_activation="${scan_remainder##*:}"
  scan_binary="${scan_tmp_dir}/int8_p6_${scan_variant}"
  scan_compile_options=(
    -std=c++17 -O3 -DNDEBUG -march=rv64gcv -mabi=lp64d
    -mtune=thead-c906 -no-pie
    -DTFLITE_RVV_REQUANT_NEGATIVE_PREBIAS=1
    -DTFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT=1
    -DTFLITE_RVV_INT8_REQUANT_PAIR_BLOCKS=1
    -DTFLITE_RVV_INT8_REQUANT_UNROLL="${scan_unroll}"
  )
  if [[ "${scan_triple}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_REQUANT_TRIPLE_BLOCKS=1
    )
  fi
  if [[ "${scan_quad}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_REQUANT_QUAD_BLOCKS=1
    )
  fi
  if [[ "${scan_skip_zero}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_SKIP_SCRATCH_ZERO=1
    )
  fi
  if [[ "${scan_reuse}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_REUSE_SCRATCH=1
    )
  fi
  if [[ "${scan_stack}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_STACK_SCRATCH=1
    )
  fi
  if [[ "${scan_full_activation}" == "1" ]]; then
    scan_compile_options+=(
      -DTFLITE_RVV_INT8_FULL_ACTIVATION_FASTPATH=1
    )
  fi
  "${scan_cxx}" "${scan_compile_options[@]}" -I"${scan_repo_root}" \
    "${scan_harness}" "${scan_kernel}" -o "${scan_binary}"

  scan_symbol="$(${scan_nm} -S --size-sort "${scan_binary}" | c++filt | \
    awk '/PointwiseInt8Pixels6RangeImpl/ {print $1, $2; exit}')"
  read -r scan_start_hex scan_size_hex <<<"${scan_symbol}"
  if [[ -z "${scan_start_hex:-}" || -z "${scan_size_hex:-}" ]]; then
    echo "Unable to locate PointwiseInt8Pixels6RangeImpl" >&2
    exit 1
  fi
  printf -v scan_end_hex '%x' \
    "$((16#${scan_start_hex} + 16#${scan_size_hex} - 1))"

  for scan_shape in "${scan_shapes[@]}"; do
    scan_pixels="${scan_shape%%:*}"
    scan_channels="${scan_shape##*:}"
    scan_log="${scan_tmp_dir}/${scan_shape}-${scan_variant}.log"
    scan_total_log="${scan_tmp_dir}/${scan_shape}-${scan_variant}-total.log"
    scan_output="$(${scan_qemu} -one-insn-per-tb -d exec,nochain \
      -dfilter "0x${scan_start_hex}..0x${scan_end_hex}" -D "${scan_log}" \
      -cpu rv64,v=true,vlen=128,vext_spec=v1.0 \
      -L /usr/riscv64-linux-gnu "${scan_binary}" \
      "${scan_pixels}" 1 "${scan_channels}" "${scan_iterations}")"
    scan_instructions="$(rg -c '^Trace ' "${scan_log}")"
    scan_total_output="$(${scan_qemu} -one-insn-per-tb -d exec,nochain \
      -D "${scan_total_log}" \
      -cpu rv64,v=true,vlen=128,vext_spec=v1.0 \
      -L /usr/riscv64-linux-gnu "${scan_binary}" \
      "${scan_pixels}" 1 "${scan_channels}" "${scan_iterations}")"
    scan_total_instructions="$(rg -c '^Trace ' "${scan_total_log}")"
    scan_checksum="$(sed -n 's/.*checksum=//p' <<<"${scan_output}")"
    scan_total_checksum="$(sed -n 's/.*checksum=//p' \
      <<<"${scan_total_output}")"
    if [[ "${scan_checksum}" != "${scan_total_checksum}" ]]; then
      echo "Filtered and total instruction runs produced different checksums" >&2
      exit 1
    fi
    echo "p${scan_pixels}_n${scan_channels},${scan_variant},${scan_iterations},${scan_instructions},${scan_total_instructions},${scan_checksum}"
  done
done
