#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Sweep runtime knobs of one ELF and report simulated cache behaviour for each,
# to screen memory-locality candidates before spending an A210 A/B slot.
#
# Two things about the numbers, both measured rather than assumed:
#   * Within one invocation the model is deterministic: the same configuration
#     run twice gives byte-identical counts.
#   * Across invocations there is roughly 0.4% drift, because the QEMU log path
#     and environment change the process layout and therefore which addresses
#     collide.  Every arm below is therefore run inside this one invocation
#     with equal-length labels, and only differences above ~1% are meaningful.
#
# SIMULATED misses under the printed model.  Not A210 PMU data, and this
# project has twice seen a QEMU improvement invert on hardware: a win here is a
# reason to run a board A/B, never a substitute for one.
set -euo pipefail

sw_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
sw_repo_root="$(cd "${sw_script_dir}/.." && pwd)"
# QEMU built from source with --enable-plugins; the distribution qemu-user
# packages are built without TCG plugin support.  Override QEMU_ROOT to point
# at your own build tree.
QEMU_ROOT="${QEMU_ROOT:-${HOME}/qemu-8.2.1}"
sw_qemu="${RVV_QEMU:-${QEMU_ROOT}/res/qemu-riscv64}"
sw_plugins="${RVV_QEMU_PLUGINS:-${QEMU_ROOT}/res/contrib/plugins}"
sw_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
sw_binary="${BENCHMARK_MODEL:?set BENCHMARK_MODEL}"
sw_vlen="${QEMU_VLEN:-128}"
sw_model="${CACHE_SWEEP_MODEL:-mobilenet_v1_1.0_224.tflite}"
sw_l2="${QEMU_L2:-}"          # empty = no L2; otherwise size in bytes
sw_l2assoc="${QEMU_L2_ASSOC:-8}"
sw_l2block="${QEMU_L2_BLOCK:-64}"
sw_plugin_args="icachesize=32768,dcachesize=32768,iblksize=64,dblksize=64,iassoc=4,dassoc=4,evict=lru,cores=1"
sw_l2_desc="disabled"
if [[ -n "${sw_l2}" ]]; then
  sw_plugin_args="${sw_plugin_args},l2cachesize=${sw_l2},l2blksize=${sw_l2block},l2assoc=${sw_l2assoc}"
  sw_l2_desc="size=${sw_l2},assoc=${sw_l2assoc},block=${sw_l2block}"
fi
sw_out="$(mktemp -d)"
trap 'rm -rf -- "${sw_out}"' EXIT

echo "cache_model,icache=32768,dcache=32768,block=64,assoc=4,evict=lru,cores=1,l2=${sw_l2_desc}"
echo "binary_sha256=$(sha256sum "${sw_binary}" | awk '{print $1}')"
echo "model=${sw_model} vlen=${sw_vlen}"
echo "config,d_accesses,d_misses,dmiss_rate,l2_accesses,l2_misses"

# Equal-length labels keep the log path the same length across arms.
while IFS='|' read -r sw_label sw_env; do
  [[ -z "${sw_label}" ]] && continue
  read -r -a sw_env_array <<<"${sw_env}"
  env "${sw_env_array[@]}" \
    "${sw_qemu}" -cpu "rv64,v=true,vlen=${sw_vlen},vext_spec=v1.0" \
    -L "${sw_sysroot}" \
    -plugin "${sw_plugins}/libcache.so,${sw_plugin_args}" \
    -d plugin -D "${sw_out}/${sw_label}.log" \
    "${sw_binary}" --graph="${sw_repo_root}/models/${sw_model}" \
    --num_threads=1 --num_runs=1 --warmup_runs=0 --warmup_min_secs=0 \
    --min_secs=0 --max_secs=7200 >/dev/null 2>&1 || true
  # Row layout (contrib/plugins/cache.c log_stats):
  #   core, d_acc, d_miss, dmiss_rate, i_acc, i_miss, imiss_rate,
  #   [l2_acc, l2_miss, l2_miss_rate]
  awk -v c="${sw_label}" '$1=="0" && $2 ~ /^[0-9]+$/ {
      printf "%s,%s,%s,%s,%s,%s\n", c, $2, $3, $4,
             (NF>=9 ? $8 : "NA"), (NF>=9 ? $9 : "NA"); exit }' \
    "${sw_out}/${sw_label}.log"
done <<CONFIGS
${CACHE_SWEEP_CONFIGS:-ship_default__|TFLITE_RVV_CACHE_SWEEP=0
kblock_128____|TFLITE_RVV_POINTWISE_K_BLOCK=128
kblock_64_____|TFLITE_RVV_POINTWISE_K_BLOCK=64
kblock_32_____|TFLITE_RVV_POINTWISE_K_BLOCK=32
ship_default_2|TFLITE_RVV_CACHE_SWEEP=1}
CONFIGS
