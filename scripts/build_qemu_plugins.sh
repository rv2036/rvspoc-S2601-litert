#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
#
# Build the two QEMU TCG plugins this project uses for the ARM Neon / RISC-V
# RVV instruction comparison.  They are plain C against the stable
# qemu-plugin.h ABI, so one .so serves every target.
set -euo pipefail

plug_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
plug_repo_root="$(cd "${plug_script_dir}/.." && pwd)"
# QEMU built from source with --enable-plugins; the distribution qemu-user
# packages are built without TCG plugin support.  Override QEMU_ROOT to point
# at your own build tree.
QEMU_ROOT="${QEMU_ROOT:-${HOME}/qemu-8.2.1}"
plug_qemu_src="${QEMU_SOURCE_DIR:-${QEMU_ROOT}}"
plug_out="${QEMU_PLUGIN_BUILD_DIR:-${plug_repo_root}/build-host/qemu-plugins}"

if [[ ! -f "${plug_qemu_src}/include/qemu/qemu-plugin.h" ]]; then
  echo "No qemu-plugin.h under ${plug_qemu_src}; set QEMU_SOURCE_DIR." >&2
  exit 2
fi
mkdir -p "${plug_out}"

for plug_name in vecshare encdump pcprofile; do
  # qemu/ctype.h shadows the libc header on this include path, so the plugin
  # sources avoid <ctype.h> entirely; see the comment in vecshare.c.
  gcc -shared -fPIC -O2 -Wall \
    -o "${plug_out}/${plug_name}.so" \
    "${plug_repo_root}/tools/rvv_mock/qemu_plugins/${plug_name}.c" \
    -I"${plug_qemu_src}/include/qemu" -I"${plug_qemu_src}/include" \
    $(pkg-config --cflags glib-2.0)
  echo "built ${plug_out}/${plug_name}.so"
done
