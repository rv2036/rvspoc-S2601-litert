#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Collect the QEMU comparison table for the FP32 5x5 rolling-window depthwise
# path: guest instructions, memory accesses, modelled cache behaviour and
# syscall counts, with the runtime switch off and on inside one ELF.
#
# QEMU is a functional simulator; these counts select candidates worth board
# time and are never quoted as hardware speedups.
set -euo pipefail

metrics_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
metrics_repo_root="$(cd "${metrics_script_dir}/.." && pwd)"
metrics_binary="${BENCHMARK_MODEL:?set BENCHMARK_MODEL}"
# QEMU built from source with --enable-plugins; the distribution qemu-user
# packages are built without TCG plugin support.  Override QEMU_ROOT to point
# at your own build tree.
QEMU_ROOT="${QEMU_ROOT:-${HOME}/qemu-8.2.1}"
metrics_qemu="${RVV_QEMU:-${QEMU_ROOT}/res/qemu-riscv64}"
metrics_plugin_dir="${RVV_QEMU_PLUGINS:-${QEMU_ROOT}/res}"
metrics_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
metrics_vlen="${RVV_VLEN:-128}"
metrics_result_dir="${QEMU_METRICS_RESULT_DIR:-${metrics_repo_root}/benchmark-results/qemu-f32-sliding-r52}"
metrics_model="${QEMU_METRICS_MODEL:-efficientnet-lite0/efficientnet-lite0-fp32.tflite}"
metrics_input_layer="${QEMU_METRICS_INPUT_LAYER:-images}"

# Cache model parameters are recorded explicitly: these are simulated results
# for this configuration, not A210/LX5000 PMU measurements.
metrics_icache="${QEMU_ICACHE:-32768}"
metrics_dcache="${QEMU_DCACHE:-32768}"
metrics_blksize="${QEMU_CACHE_BLOCK:-64}"
metrics_assoc="${QEMU_CACHE_ASSOC:-4}"
metrics_evict="${QEMU_CACHE_EVICT:-lru}"

mkdir -p "${metrics_result_dir}"
truncate -s $((224 * 224 * 3 * 4)) "${metrics_result_dir}/input_f32_224.bin"

{
  echo "qemu=$("${metrics_qemu}" --version | head -1)"
  echo "binary=${metrics_binary}"
  echo "binary_sha256=$(sha256sum "${metrics_binary}" | awk '{print $1}')"
  echo "binary_text_data_bss=$(riscv64-linux-gnu-size "${metrics_binary}" | tail -1)"
  echo "cpu=rv64,v=true,vlen=${metrics_vlen},vext_spec=v1.0"
  echo "model=${metrics_model}"
  echo "threads=1 runs=1 warmup=0"
  echo "icache_bytes=${metrics_icache} dcache_bytes=${metrics_dcache}"
  echo "cache_block_bytes=${metrics_blksize} associativity=${metrics_assoc}"
  echo "cache_eviction=${metrics_evict} l2=disabled"
} >"${metrics_result_dir}/config.txt"

run_with_plugin() {
  local switch_value="$1"
  local tag="$2"
  local plugin_argument="$3"
  local log="${metrics_result_dir}/${tag}.sw${switch_value//:/}.log"
  TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5="${switch_value%%:*}" \
  TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5_EDGES="${switch_value##*:}" \
  "${metrics_qemu}" -plugin "${plugin_argument}" -d plugin \
    -cpu "rv64,v=true,vlen=${metrics_vlen},vext_spec=v1.0" \
    -L "${metrics_sysroot}" "${metrics_binary}" \
    --graph="${metrics_repo_root}/models/${metrics_model}" \
    --num_threads=1 --num_runs=1 --min_secs=0 --max_secs=3600 \
    --warmup_runs=0 --warmup_min_secs=0 \
    --input_layer="${metrics_input_layer}" \
    --input_layer_shape=1,224,224,3 \
    --input_layer_value_files="${metrics_input_layer}:${metrics_result_dir}/input_f32_224.bin" \
    >"${log}" 2>&1
  echo "${log}"
}

# off, interior only, interior plus padding and tail blocks
for metrics_switch in 0:0 1:0 1:1; do
  echo "COLLECT,switch=${metrics_switch},insn"
  run_with_plugin "${metrics_switch}" insn \
    "${metrics_plugin_dir}/tests/plugin/libinsn.so" >/dev/null
  echo "COLLECT,switch=${metrics_switch},mem"
  run_with_plugin "${metrics_switch}" mem \
    "${metrics_plugin_dir}/tests/plugin/libmem.so,inline=true,callback=true" >/dev/null
  echo "COLLECT,switch=${metrics_switch},syscall"
  run_with_plugin "${metrics_switch}" syscall \
    "${metrics_plugin_dir}/tests/plugin/libsyscall.so" >/dev/null
  echo "COLLECT,switch=${metrics_switch},cache"
  run_with_plugin "${metrics_switch}" cache \
    "${metrics_plugin_dir}/contrib/plugins/libcache.so,icachesize=${metrics_icache},dcachesize=${metrics_dcache},iblksize=${metrics_blksize},dblksize=${metrics_blksize},iassoc=${metrics_assoc},dassoc=${metrics_assoc},evict=${metrics_evict},cores=1" \
    >/dev/null
done

echo "DONE,result_dir=${metrics_result_dir}"
