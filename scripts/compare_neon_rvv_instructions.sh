#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Compare the ARM Neon and RISC-V RVV builds of the *same* LiteRT source on the
# *same* models, by guest dynamic instruction count and vector-instruction
# share under each architecture's QEMU user-mode.
#
# Why instruction counts and not time: neither build runs on native silicon
# here, and QEMU wall-clock reflects TCG translation cost, not the target CPU.
# Guest instruction counts and the scalar/vector split are architecture-level
# facts that QEMU reproduces faithfully, so they support an honest statement
# about how completely each ISA's vector unit is being used.  They do NOT
# support any claim about relative speed on real hardware, and none is made.
#
# Requires: aarch64-linux-gnu-g++ plus *plugin-capable* qemu-aarch64 and
# qemu-riscv64 builds.  The Debian/Ubuntu qemu-user packages are built without
# TCG plugin support and reject -plugin with "unknown option", so the binaries
# default to the local source builds; override with NEON_QEMU / RVV_QEMU.
set -euo pipefail

cmp_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cmp_repo_root="$(cd "${cmp_script_dir}/.." && pwd)"
cmp_arm_build="${NEON_BUILD_DIR:-${cmp_repo_root}/build-aarch64-neon}"
cmp_rvv_binary="${BENCHMARK_MODEL:-${cmp_repo_root}/build-rv64-cov4/tools/benchmark/benchmark_model}"
cmp_arm_sysroot="${NEON_SYSROOT:-/usr/aarch64-linux-gnu}"
cmp_rvv_sysroot="${RVV_SYSROOT:-/usr/riscv64-linux-gnu}"
# QEMU built from source with --enable-plugins; the distribution qemu-user
# packages are built without TCG plugin support.  Override QEMU_ROOT to point
# at your own build tree.
QEMU_ROOT="${QEMU_ROOT:-${HOME}/qemu-8.2.1}"
cmp_plugins="${QEMU_PLUGIN_DIR:-${QEMU_ROOT}/res/tests/plugin}"
cmp_arm_qemu="${NEON_QEMU:-qemu-aarch64}"
cmp_vecshare="${VECSHARE_PLUGIN:-${cmp_repo_root}/build-host/qemu-plugins/vecshare.so}"
cmp_encdump="${ENCDUMP_PLUGIN:-${cmp_repo_root}/build-host/qemu-plugins/encdump.so}"
cmp_rvv_qemu="${RVV_QEMU:-${QEMU_ROOT}/res/qemu-riscv64}"
cmp_out="${NEON_RVV_RESULT_DIR:-${cmp_repo_root}/benchmark-results/neon-vs-rvv}"

for cmp_tool in aarch64-linux-gnu-g++ "${cmp_arm_qemu}" "${cmp_rvv_qemu}"; do
  if ! command -v "${cmp_tool}" >/dev/null 2>&1; then
    echo "Missing ${cmp_tool}." >&2
    echo "Install with: sudo apt-get install -y g++-aarch64-linux-gnu qemu-user" >&2
    exit 2
  fi
done
# A qemu-user built without --enable-plugins accepts no -plugin flag and would
# otherwise silently yield an empty log, which used to be reported as zero
# instructions.  Reject such a binary up front instead.
for cmp_tool in "${cmp_arm_qemu}" "${cmp_rvv_qemu}"; do
  if "${cmp_tool}" -plugin "${cmp_plugins}/libinsn.so" -version 2>&1 |
       grep -q "unknown option 'plugin'"; then
    echo "${cmp_tool} was built without TCG plugin support." >&2
    echo "Rebuild QEMU with --enable-plugins, or set NEON_QEMU / RVV_QEMU." >&2
    exit 2
  fi
done
for cmp_plugin in "${cmp_vecshare}" "${cmp_encdump}"; do
  if [[ ! -f "${cmp_plugin}" ]]; then
    echo "Missing ${cmp_plugin}; build it with scripts/build_qemu_plugins.sh." >&2
    exit 2
  fi
done
if [[ ! -f "${cmp_plugins}/libinsn.so" ]]; then
  echo "Missing ${cmp_plugins}/libinsn.so; set QEMU_PLUGIN_DIR." >&2
  exit 2
fi
if [[ ! -x "${cmp_arm_build}/tools/benchmark/benchmark_model" ]]; then
  echo "Missing the Neon build: ${cmp_arm_build}/tools/benchmark/benchmark_model" >&2
  echo "Build it first with scripts/build_litert_aarch64.sh" >&2
  exit 2
fi
mkdir -p "${cmp_out}"

cmp_labels=(mobilenet_v1_fp32 mobilenet_v1_u8 mobilenet_v2_fp32 mobilenet_v2_u8
            efficientnet_lite0_fp32 efficientnet_lite0_int8)
cmp_models=(mobilenet_v1_1.0_224.tflite mobilenet_v1_1.0_224_quant.tflite
            mobilenet_v2_1.0_224.tflite mobilenet_v2_1.0_224_quant.tflite
            efficientnet-lite0/efficientnet-lite0-fp32.tflite
            efficientnet-lite0/efficientnet-lite0-int8.tflite)

count_instructions() {  # qemu binary sysroot cpu model outfile
  local qemu="$1" binary="$2" sysroot="$3" cpu="$4" model="$5" out="$6"
  "${qemu}" -cpu "${cpu}" -L "${sysroot}" \
    -plugin "${cmp_plugins}/libinsn.so" -d plugin -D "${out}" \
    "${binary}" --graph="${model}" --num_threads=1 --num_runs=1 \
    --warmup_runs=0 --warmup_min_secs=0 --min_secs=0 --max_secs=3600 \
    >/dev/null 2>&1 || true
  local count
  # libinsn.so writes "cpu 0 insns: N" then "total insns: N"; anchor on the
  # total line and take its last field.  Scanning for the first numeric field
  # of any /insns/ line picks up the CPU index instead.
  count="$(awk '/^total insns:/ {print $NF}' "${out}" 2>/dev/null)"
  if [[ -z "${count}" ]]; then
    echo "No instruction count in ${out}; the run or the plugin failed." >&2
    exit 1
  fi
  echo "${count}"
}

# Vector share.  On RISC-V, in-plugin disassembly works, so vecshare.so
# classifies directly.  On AArch64 this QEMU has no capstone and
# qemu_plugin_insn_disas() returns an empty string, so encdump.so dumps a
# histogram of executed 32-bit encodings and objdump classifies them offline.
# Both paths end up classifying real disassembler mnemonics.
vector_share_rvv() {  # model outstem
  "${cmp_rvv_qemu}" -cpu "rv64,v=true,vlen=128,vext_spec=v1.0" \
    -L "${cmp_rvv_sysroot}" -plugin "${cmp_vecshare},out=$2.vec" \
    "${cmp_rvv_binary}" --graph="$1" --num_threads=1 --num_runs=1 \
    --warmup_runs=0 --warmup_min_secs=0 --min_secs=0 --max_secs=3600 \
    >/dev/null 2>&1
  cat "$2.vec"
}

vector_share_neon() {  # model outstem
  "${cmp_arm_qemu}" -cpu max -L "${cmp_arm_sysroot}" \
    -plugin "${cmp_encdump},out=$2.enc" \
    "${cmp_arm_build}/tools/benchmark/benchmark_model" --graph="$1" \
    --num_threads=1 --num_runs=1 --warmup_runs=0 --warmup_min_secs=0 \
    --min_secs=0 --max_secs=3600 >/dev/null 2>&1
  python3 - "$2" <<'PYEOF'
import pathlib, struct, sys
# The stem already ends in ".neon", so suffixes are appended as text; pathlib's
# with_suffix() would replace ".neon" instead of adding to it.
stem = sys.argv[1]
rows = sorted((int(w, 16), int(c)) for w, c in
              (l.split() for l in pathlib.Path(stem + ".enc").read_text().split("\n") if l.strip()))
pathlib.Path(stem + ".enc.bin").write_bytes(b"".join(struct.pack("<I", w) for w, _ in rows))
pathlib.Path(stem + ".enc.order").write_text("\n".join(f"{w:08x} {c}" for w, c in rows))
PYEOF
  aarch64-linux-gnu-objdump -b binary -m aarch64 -D "$2.enc.bin" > "$2.enc.dis"
  python3 "${cmp_script_dir}/classify_aarch64.py" "$2.enc.dis" "$2.enc.order"
}

field() { awk -v k="$2" '$1 == k {print $2}' <<<"$1"; }

echo "model,arch,guest_instructions,vector_instructions,scalar_instructions,vector_share_pct"
for cmp_index in "${!cmp_labels[@]}"; do
  cmp_label="${cmp_labels[${cmp_index}]}"
  cmp_model="${cmp_repo_root}/models/${cmp_models[${cmp_index}]}"
  cmp_arm_count="$(count_instructions "${cmp_arm_qemu}" \
    "${cmp_arm_build}/tools/benchmark/benchmark_model" "${cmp_arm_sysroot}" \
    "max" "${cmp_model}" "${cmp_out}/${cmp_label}.neon.insn")"
  cmp_rvv_count="$(count_instructions "${cmp_rvv_qemu}" "${cmp_rvv_binary}" \
    "${cmp_rvv_sysroot}" "rv64,v=true,vlen=128,vext_spec=v1.0" "${cmp_model}" \
    "${cmp_out}/${cmp_label}.rvv.insn")"
  cmp_arm_vec="$(vector_share_neon "${cmp_model}" "${cmp_out}/${cmp_label}.neon")"
  cmp_rvv_vec="$(vector_share_rvv "${cmp_model}" "${cmp_out}/${cmp_label}.rvv")"
  echo "${cmp_label},neon,${cmp_arm_count},$(field "${cmp_arm_vec}" vector_insns),$(field "${cmp_arm_vec}" scalar_insns),$(field "${cmp_arm_vec}" vector_share)"
  echo "${cmp_label},rvv,${cmp_rvv_count},$(field "${cmp_rvv_vec}" vector_insns),$(field "${cmp_rvv_vec}" scalar_insns),$(field "${cmp_rvv_vec}" vector_share)"
done
