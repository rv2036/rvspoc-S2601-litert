#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# QEMU comparison table for the blocked uint8 depthwise schedule: guest
# instructions, memory accesses, modelled cache behaviour and syscall counts,
# with the pixel tile switched inside one ELF.
#
# QEMU is a functional simulator; these counts select candidates worth board
# time and are never quoted as hardware speedups.
set -euo pipefail

u8m_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
u8m_repo_root="$(cd "${u8m_script_dir}/.." && pwd)"
u8m_binary="${BENCHMARK_MODEL:?set BENCHMARK_MODEL}"
# QEMU built from source with --enable-plugins; the distribution qemu-user
# packages are built without TCG plugin support.  Override QEMU_ROOT to point
# at your own build tree.
QEMU_ROOT="${QEMU_ROOT:-${HOME}/qemu-8.2.1}"
u8m_qemu="${RVV_QEMU:-${QEMU_ROOT}/res/qemu-riscv64}"
u8m_plugins="${RVV_QEMU_PLUGINS:-${QEMU_ROOT}/res}"
u8m_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
u8m_vlen="${RVV_VLEN:-128}"
u8m_model="${QEMU_METRICS_MODEL:-mobilenet_v2_1.0_224_quant.tflite}"
u8m_result_dir="${QEMU_METRICS_RESULT_DIR:-${u8m_repo_root}/benchmark-results/qemu-u8-depthwise-r54}"

u8m_icache="${QEMU_ICACHE:-32768}"
u8m_dcache="${QEMU_DCACHE:-32768}"
u8m_block="${QEMU_CACHE_BLOCK:-64}"
u8m_assoc="${QEMU_CACHE_ASSOC:-4}"
u8m_evict="${QEMU_CACHE_EVICT:-lru}"

mkdir -p "${u8m_result_dir}"
truncate -s $((224 * 224 * 3)) "${u8m_result_dir}/input_u8_224.bin"
{
  echo "qemu=$("${u8m_qemu}" --version | head -1)"
  echo "binary=${u8m_binary}"
  echo "binary_sha256=$(sha256sum "${u8m_binary}" | awk '{print $1}')"
  echo "cpu=rv64,v=true,vlen=${u8m_vlen},vext_spec=v1.0"
  echo "model=${u8m_model}"
  echo "threads=1 runs=1 warmup=0"
  echo "icache_bytes=${u8m_icache} dcache_bytes=${u8m_dcache}"
  echo "cache_block_bytes=${u8m_block} associativity=${u8m_assoc}"
  echo "cache_eviction=${u8m_evict} l2=disabled"
} >"${u8m_result_dir}/config.txt"

run_with_plugin() {
  local tile="$1"
  local tag="$2"
  local plugin="$3"
  TFLITE_RVV_UINT8_DEPTHWISE_X_TILE="${tile}" \
  "${u8m_qemu}" -plugin "${plugin}" -d plugin \
    -cpu "rv64,v=true,vlen=${u8m_vlen},vext_spec=v1.0" \
    -L "${u8m_sysroot}" "${u8m_binary}" \
    --graph="${u8m_repo_root}/models/${u8m_model}" \
    --num_threads=1 --num_runs=1 --min_secs=0 --max_secs=3600 \
    --warmup_runs=0 --warmup_min_secs=0 \
    --input_layer=input --input_layer_shape=1,224,224,3 \
    --input_layer_value_files="input:${u8m_result_dir}/input_u8_224.bin" \
    >"${u8m_result_dir}/${tag}.tile${tile}.log" 2>&1
}

for u8m_tile in 1 4; do
  echo "COLLECT,tile=${u8m_tile},insn"
  run_with_plugin "${u8m_tile}" insn "${u8m_plugins}/tests/plugin/libinsn.so"
  echo "COLLECT,tile=${u8m_tile},mem"
  run_with_plugin "${u8m_tile}" mem \
    "${u8m_plugins}/tests/plugin/libmem.so,inline=true,callback=true"
  echo "COLLECT,tile=${u8m_tile},syscall"
  run_with_plugin "${u8m_tile}" syscall "${u8m_plugins}/tests/plugin/libsyscall.so"
  echo "COLLECT,tile=${u8m_tile},cache"
  run_with_plugin "${u8m_tile}" cache \
    "${u8m_plugins}/contrib/plugins/libcache.so,icachesize=${u8m_icache},dcachesize=${u8m_dcache},iblksize=${u8m_block},dblksize=${u8m_block},iassoc=${u8m_assoc},dassoc=${u8m_assoc},evict=${u8m_evict},cores=1"
done
echo "DONE,result_dir=${u8m_result_dir}"
