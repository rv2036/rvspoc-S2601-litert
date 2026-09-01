#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Whole-model simulated cache metrics for two runtime configurations of the
# same ELF.  Used to screen memory-locality candidates before spending an A210
# A/B slot on them: a candidate that does not improve modelled D-cache misses
# has no mechanism to improve hardware latency either, and can be dropped
# locally.
#
# These are SIMULATED misses under the cache model printed in the header.  They
# are not A210 PMU data and do not predict A210 latency -- this project has
# twice recorded a QEMU improvement that inverted on hardware.  A positive
# result here is a reason to run a board A/B, never a substitute for one.
#
#   ARM_A_ENV / ARM_B_ENV  space separated VAR=VALUE applied to each arm
#   ARM_A_NAME / ARM_B_NAME  labels
set -euo pipefail

cab_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cab_repo_root="$(cd "${cab_script_dir}/.." && pwd)"
# QEMU built from source with --enable-plugins; the distribution qemu-user
# packages are built without TCG plugin support.  Override QEMU_ROOT to point
# at your own build tree.
QEMU_ROOT="${QEMU_ROOT:-${HOME}/qemu-8.2.1}"
cab_qemu="${RVV_QEMU:-${QEMU_ROOT}/res/qemu-riscv64}"
cab_plugins="${RVV_QEMU_PLUGINS:-${QEMU_ROOT}/res/contrib/plugins}"
cab_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
cab_binary="${BENCHMARK_MODEL:?set BENCHMARK_MODEL}"
cab_vlen="${QEMU_VLEN:-128}"
cab_icache="${QEMU_ICACHE:-32768}"
cab_dcache="${QEMU_DCACHE:-32768}"
cab_block="${QEMU_CACHE_BLOCK:-64}"
cab_assoc="${QEMU_CACHE_ASSOC:-4}"
cab_evict="${QEMU_CACHE_EVICT:-lru}"
cab_out="${CACHE_AB_RESULT_DIR:-${cab_repo_root}/benchmark-results/qemu-cache-ab}"
cab_a_name="${ARM_A_NAME:-arm_a}"
cab_b_name="${ARM_B_NAME:-arm_b}"

if [[ ! -x "${cab_qemu}" ]]; then
  echo "Missing plugin-capable QEMU: ${cab_qemu}" >&2
  exit 2
fi
mkdir -p "${cab_out}"

echo "cache_model,icache=${cab_icache},dcache=${cab_dcache},block=${cab_block},assoc=${cab_assoc},evict=${cab_evict},l2=disabled,cores=1"
echo "binary_sha256=$(sha256sum "${cab_binary}" | awk '{print $1}')"
echo "vlen=${cab_vlen}"
echo "arm_a=${cab_a_name} env=[${ARM_A_ENV:-}]"
echo "arm_b=${cab_b_name} env=[${ARM_B_ENV:-}]"
echo "model,arm,d_accesses,d_misses,dmiss_rate,i_misses"

read -r -a cab_labels <<<"${CACHE_AB_LABELS:-mobilenet_v1_fp32}"
read -r -a cab_models <<<"${CACHE_AB_MODELS:-mobilenet_v1_1.0_224.tflite}"

for cab_index in "${!cab_labels[@]}"; do
  for cab_arm in a b; do
    if [[ "${cab_arm}" == a ]]; then
      cab_name="${cab_a_name}"; read -r -a cab_env <<<"${ARM_A_ENV:-}"
    else
      cab_name="${cab_b_name}"; read -r -a cab_env <<<"${ARM_B_ENV:-}"
    fi
    cab_log="${cab_out}/${cab_labels[${cab_index}]}.${cab_name}.log"
    env "${cab_env[@]}" \
      "${cab_qemu}" -cpu "rv64,v=true,vlen=${cab_vlen},vext_spec=v1.0" \
      -L "${cab_sysroot}" \
      -plugin "${cab_plugins}/libcache.so,icachesize=${cab_icache},dcachesize=${cab_dcache},iblksize=${cab_block},dblksize=${cab_block},iassoc=${cab_assoc},dassoc=${cab_assoc},evict=${cab_evict},cores=1" \
      -d plugin -D "${cab_log}" \
      "${cab_binary}" \
      --graph="${cab_repo_root}/models/${cab_models[${cab_index}]}" \
      --num_threads=1 --num_runs=1 --warmup_runs=0 --warmup_min_secs=0 \
      --min_secs=0 --max_secs=7200 >/dev/null 2>&1 || true
    awk -v m="${cab_labels[${cab_index}]}" -v n="${cab_name}" \
      '$1=="0" && $2 ~ /^[0-9]+$/ {printf "%s,%s,%s,%s,%s,%s\n", m, n, $2, $3, $4, $6; exit}' \
      "${cab_log}"
  done
done
