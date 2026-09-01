/* Copyright 2026 The LiteRT Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// Differential test for the RVV 4-bit fully-connected kernels against the
// reference implementations they stand in for.  Bit-identical is required:
// the accumulation is integer, and the dequantize multiplies are in the same
// order as the reference loop.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "tflite/kernels/internal/optimized/4bit/fully_connected_reference_impl.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_fully_connected_4bit.h"

namespace {

namespace rvv = tflite::optimized_4bit::rvv;

int failures = 0;

void Report(const char* name, int variant, bool ok) {
  if (!ok) {
    std::printf("FAIL,%s,variant=%d\n", name, variant);
    ++failures;
  }
}

uint32_t Next(uint32_t* state) {
  *state = *state * 1664525u + 1013904223u;
  return *state >> 8;
}

}  // namespace

int main() {
  if (!rvv::RvvSupports4Bit()) {
    std::printf("FAIL,vlen_too_small_for_16_lanes\n");
    return 1;
  }
  struct Case {
    int lhs_rows, cols, rhs_rows;
  };
  // lhs rows are a multiple of 4 and cols a multiple of 32, as the packed
  // layout guarantees; rhs rows are the batch dimension.
  const Case kCases[] = {
      {4, 32, 1},   {4, 64, 1},   {8, 32, 1},   {8, 128, 1},  {16, 64, 1},
      {32, 256, 1}, {64, 512, 1}, {4, 32, 2},   {12, 96, 3},  {128, 1024, 1},
  };
  int variant = 0;
  for (const Case& c : kCases) {
    uint32_t state = 4001u + variant;
    std::vector<uint8_t> lhs(static_cast<size_t>(c.lhs_rows) * c.cols / 2);
    std::vector<int8_t> rhs(static_cast<size_t>(c.rhs_rows) * c.cols);
    for (auto& v : lhs) v = static_cast<uint8_t>(Next(&state));
    for (auto& v : rhs) v = static_cast<int8_t>(Next(&state));
    const int dst_rows = c.rhs_rows;
    const int dst_cols = c.lhs_rows;
    std::vector<int32_t> want(static_cast<size_t>(dst_rows) * dst_cols, 0);
    std::vector<int32_t> got(want.size(), 0);

    tflite::optimized_4bit::ReferenceRunKernel<4, 1, 32>(
        lhs.data(), rhs.data(), want.data(), c.lhs_rows, c.cols, c.rhs_rows,
        c.cols, dst_rows, dst_cols);
    rvv::RvvRunKernel4x1x32(lhs.data(), rhs.data(), got.data(), c.lhs_rows,
                            c.cols, c.rhs_rows, c.cols, dst_rows, dst_cols);
    Report("run_kernel_4x1x32", variant,
           std::memcmp(want.data(), got.data(),
                       want.size() * sizeof(int32_t)) == 0);

    // Unpack and the bias assignment, over the same shapes.
    const int num_units = c.lhs_rows;
    std::vector<float> scaling(dst_rows), filter(num_units), bias(num_units);
    for (auto& v : scaling) v = static_cast<float>(Next(&state) % 997) / 1000.0f;
    for (auto& v : filter) v = static_cast<float>(Next(&state) % 991) / 1000.0f;
    for (auto& v : bias) v = static_cast<float>(Next(&state) % 501) / 100.0f - 2.5f;

    std::vector<float> uwant(static_cast<size_t>(dst_rows) * num_units, 0.25f);
    std::vector<float> ugot = uwant;
    tflite::optimized_4bit::ReferenceUnpack<4, 1>(
        uwant.data(), want.data(), dst_rows, num_units, scaling.data(),
        filter.data(), dst_rows, dst_cols);
    rvv::RvvUnpack4x1(ugot.data(), got.data(), dst_rows, num_units,
                      scaling.data(), filter.data(), dst_rows, dst_cols);
    Report("unpack_4x1", variant,
           std::memcmp(uwant.data(), ugot.data(),
                       uwant.size() * sizeof(float)) == 0);

    std::vector<int32_t> offsets(dst_rows);
    for (auto& v : offsets) v = static_cast<int32_t>(Next(&state) % 4001) - 2000;
    std::vector<float> bwant(static_cast<size_t>(dst_rows) * num_units, 0.0f);
    std::vector<float> bgot = bwant;
    for (int with_bias = 0; with_bias < 2; ++with_bias) {
      const float* bias_ptr = with_bias ? bias.data() : nullptr;
      tflite::optimized_4bit::ReferenceAssignBiasAndComputeOffsets(
          offsets.data(), scaling.data(), filter.data(), bias_ptr,
          bwant.data(), num_units, dst_rows);
      rvv::RvvAssignBiasAndComputeOffsets(offsets.data(), scaling.data(),
                                          filter.data(), bias_ptr, bgot.data(),
                                          num_units, dst_rows);
      Report("assign_bias_and_compute_offsets", variant,
             std::memcmp(bwant.data(), bgot.data(),
                         bwant.size() * sizeof(float)) == 0);
    }
    ++variant;
  }
  if (failures == 0) {
    std::printf("ALL_PASS\n");
    return 0;
  }
  std::printf("FAILURES,%d\n", failures);
  return 1;
}
