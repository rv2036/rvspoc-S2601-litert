#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Compare the RISC-V build against the x86 host build, which is the reference
# the task statement names for model-level accuracy.
#
# Inputs are deterministic pseudo-random tensors rather than a constant fill:
# a zero-filled image drives most of a network into a single activation regime
# and hides numeric differences, so it is far too weak a probe for an accuracy
# claim.  Several independent inputs are used per model.
#
# Reported per model and per input: max/mean absolute deviation from the x86
# reference, and whether the Top-1 class agrees.
set -euo pipefail

x86_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
x86_repo_root="$(cd "${x86_script_dir}/.." && pwd)"
x86_reference="${X86_BENCHMARK_MODEL:-${x86_repo_root}/build-host/tools/benchmark/benchmark_model}"
x86_target="${BENCHMARK_MODEL:?set BENCHMARK_MODEL to the RISC-V binary}"
x86_result_dir="${X86_REFERENCE_RESULT_DIR:-${x86_repo_root}/benchmark-results/x86-reference}"
x86_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
x86_qemu="${RVSPOC_QEMU:-qemu-riscv64}"
x86_vlens="${X86_REFERENCE_VLENS:-128 256 512}"
x86_inputs="${X86_REFERENCE_INPUTS:-4}"

for x86_binary in "${x86_reference}" "${x86_target}"; do
  if [[ ! -x "${x86_binary}" ]]; then
    echo "Missing benchmark binary: ${x86_binary}" >&2
    exit 1
  fi
done
mkdir -p "${x86_result_dir}"

python3 - "${x86_result_dir}" "${x86_inputs}" <<'PYGEN'
import pathlib, struct, sys
out = pathlib.Path(sys.argv[1]); count = int(sys.argv[2])
for seed in range(count):
    state = 0x2545F491 + seed * 0x9E3779B1
    f32 = bytearray(); u8 = bytearray()
    for _ in range(224 * 224 * 3):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        bits = (state >> 33) & 0xFFFFFFFF
        # Spread over a realistic activation range rather than a constant fill.
        f32 += struct.pack("<f", (bits % 20001) / 10000.0 - 1.0)
        u8.append(bits % 256)
    (out / f"input_f32_{seed}.bin").write_bytes(bytes(f32))
    (out / f"input_u8_{seed}.bin").write_bytes(bytes(u8))
print(f"generated {count} input pairs", file=sys.stderr)
PYGEN

x86_labels=(mobilenet_v1_fp32 mobilenet_v1_u8 mobilenet_v2_fp32 mobilenet_v2_u8
            efficientnet_lite0_fp32 efficientnet_lite0_int8)
x86_models=(mobilenet_v1_1.0_224.tflite mobilenet_v1_1.0_224_quant.tflite
            mobilenet_v2_1.0_224.tflite mobilenet_v2_1.0_224_quant.tflite
            efficientnet-lite0/efficientnet-lite0-fp32.tflite
            efficientnet-lite0/efficientnet-lite0-int8.tflite)
x86_layers=(input input input input images images)
x86_kinds=(f32 u8 f32 u8 f32 u8)
x86_dtypes=(f32 u8 f32 u8 f32 i8)

run_model() {  # runner_prefix binary model layer input output
  local -n prefix=$1
  "${prefix[@]}" "$2" --graph="$3" --num_threads=1 --num_runs=1 --min_secs=0 \
    --max_secs=900 --warmup_runs=0 --warmup_min_secs=0 --input_layer="$4" \
    --input_layer_shape=1,224,224,3 --input_layer_value_files="$4:$5" \
    --output_filepath="$6" >/dev/null 2>&1
}

x86_status=0
for x86_index in "${!x86_labels[@]}"; do
  x86_label="${x86_labels[${x86_index}]}"
  x86_model="${x86_repo_root}/models/${x86_models[${x86_index}]}"
  x86_layer="${x86_layers[${x86_index}]}"
  for x86_seed in $(seq 0 $((x86_inputs - 1))); do
    x86_input="${x86_result_dir}/input_${x86_kinds[${x86_index}]}_${x86_seed}.bin"
    x86_ref_out="${x86_result_dir}/${x86_label}.seed${x86_seed}.x86.bin"
    native=()
    run_model native "${x86_reference}" "${x86_model}" "${x86_layer}" \
      "${x86_input}" "${x86_ref_out}"
    for x86_vlen in ${x86_vlens}; do
      x86_rv_out="${x86_result_dir}/${x86_label}.seed${x86_seed}.rv${x86_vlen}.bin"
      rv=("${x86_qemu}" -cpu "rv64,v=true,vlen=${x86_vlen},vext_spec=v1.0"
          -L "${x86_sysroot}")
      run_model rv "${x86_target}" "${x86_model}" "${x86_layer}" \
        "${x86_input}" "${x86_rv_out}"
      python3 "${x86_repo_root}/tools/rvv_mock/summarize_x86_reference.py" \
        "${x86_dtypes[${x86_index}]}" "${x86_ref_out}" "${x86_rv_out}" \
        --label "${x86_label},seed=${x86_seed},vlen=${x86_vlen}" || x86_status=1
    done
  done
done
exit "${x86_status}"
