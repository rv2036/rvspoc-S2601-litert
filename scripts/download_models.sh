#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

model_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model_repo_root="$(cd "${model_script_dir}/.." && pwd)"
model_dir="${MODEL_DIR:-${model_repo_root}/models}"
archive_dir="${model_dir}/.downloads"

mkdir -p "${model_dir}" "${archive_dir}"

download_and_extract() {
  local label="$1"
  local url="$2"
  local target="$3"
  local archive="${archive_dir}/${label}.tgz"
  if [[ -f "${target}" ]]; then
    echo "SKIP,${label},target=${target}"
    return
  fi
  echo "DOWNLOAD,${label},url=${url}"
  curl -fL --retry 3 --connect-timeout 20 -o "${archive}" "${url}"
  tar -xzf "${archive}" -C "${model_dir}"
}

verify_model() {
  local expected="$1"
  local target="$2"
  if [[ ! -f "${target}" ]]; then
    echo "Missing extracted model: ${target}" >&2
    exit 1
  fi
  local digest
  digest="$(sha256sum "${target}")"
  digest="${digest%% *}"
  if [[ "${digest}" != "${expected}" ]]; then
    echo "SHA-256 mismatch: ${target}" >&2
    echo "expected=${expected}" >&2
    echo "actual=${digest}" >&2
    exit 1
  fi
  echo "VERIFY,${target},sha256=${digest}"
}

download_and_extract \
  mobilenet_v1_fp32 \
  https://storage.googleapis.com/download.tensorflow.org/models/mobilenet_v1_2018_08_02/mobilenet_v1_1.0_224.tgz \
  "${model_dir}/mobilenet_v1_1.0_224.tflite"
download_and_extract \
  mobilenet_v1_quant \
  https://storage.googleapis.com/download.tensorflow.org/models/mobilenet_v1_2018_08_02/mobilenet_v1_1.0_224_quant.tgz \
  "${model_dir}/mobilenet_v1_1.0_224_quant.tflite"
download_and_extract \
  mobilenet_v2_fp32 \
  https://storage.googleapis.com/download.tensorflow.org/models/tflite_11_05_08/mobilenet_v2_1.0_224.tgz \
  "${model_dir}/mobilenet_v2_1.0_224.tflite"
download_and_extract \
  mobilenet_v2_quant \
  https://storage.googleapis.com/download.tensorflow.org/models/tflite_11_05_08/mobilenet_v2_1.0_224_quant.tgz \
  "${model_dir}/mobilenet_v2_1.0_224_quant.tflite"
download_and_extract \
  efficientnet_lite0 \
  https://storage.googleapis.com/cloud-tpu-checkpoints/efficientnet/lite/efficientnet-lite0.tar.gz \
  "${model_dir}/efficientnet-lite0/efficientnet-lite0-fp32.tflite"

verify_model d95b3c5ea86750cef882fa867ca357dfe4d265d0b80b67e83277a0bda310cfbb \
  "${model_dir}/mobilenet_v1_1.0_224.tflite"
verify_model ecc3a67c47c5a609ec35f6a58a7d97532834e43df4cb7d3f1204a8164b7d20dd \
  "${model_dir}/mobilenet_v1_1.0_224_quant.tflite"
verify_model 9f3bc29e38e90842a852bfed957dbf5e36f2d97a91dd17736b1e5c0aca8d3303 \
  "${model_dir}/mobilenet_v2_1.0_224.tflite"
verify_model f08d447cde49b4e0446428aa921aff0a14ea589fa9c5817b31f83128e9a43c1d \
  "${model_dir}/mobilenet_v2_1.0_224_quant.tflite"
verify_model b92051d5c20200b39fcedb59c1d2e8942bb44aa8b950e6d75c8c9accebdad600 \
  "${model_dir}/efficientnet-lite0/efficientnet-lite0-fp32.tflite"
verify_model 31c18ecf5cfb7bddf182e450e4029834271fc70e15b5fae6ddb5995ac2a6de51 \
  "${model_dir}/efficientnet-lite0/efficientnet-lite0-int8.tflite"

echo "DONE,model_dir=${model_dir}"
