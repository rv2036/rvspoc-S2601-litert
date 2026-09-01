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

// Differential test for the RVV hybrid depthwise kernels against the scalar
// loops in integer_ops/depthwise_conv{,_hybrid}.h, transcribed below.  Both
// are required to be bit-identical.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "tflite/kernels/internal/optimized/rvv/rvv_depthwise_hybrid.h"

namespace {

namespace rvv = tflite::optimized_ops::rvv;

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
  const int kDepths[] = {1,  2,  3,  4,   7,   8,   15,  16,  17,  31, 32,
                         33, 63, 64, 65,  96,  127, 128, 129, 320, 1280};
  int variant = 0;
  for (int depth : kDepths) {
    uint32_t state = 616u + variant;
    std::vector<int8_t> input(depth), filter(depth);
    std::vector<int32_t> want(depth), got(depth);
    for (int i = 0; i < depth; ++i) {
      input[i] = static_cast<int8_t>(Next(&state));
      filter[i] = static_cast<int8_t>(Next(&state));
      want[i] = got[i] = static_cast<int32_t>(Next(&state) % 100001) - 50000;
    }
    const int16_t input_offset = static_cast<int16_t>(Next(&state) % 256) - 128;

    // Scalar reference: the depth_multiplier == 1 body of
    // QuantizedDepthwiseConvAccumRowGeneric.
    for (int ic = 0; ic < depth; ++ic) {
      const int16_t input_val = input[ic] + input_offset;
      const int16_t filter_val = filter[ic];
      want[ic] += static_cast<int32_t>(filter_val) * input_val;
    }
    rvv::DepthwiseHybridAccumPixelRvv(input.data(), filter.data(), input_offset,
                                      depth, got.data());
    Report("hybrid_accum_pixel", variant,
           std::memcmp(want.data(), got.data(),
                       depth * sizeof(int32_t)) == 0);

    // The dequantizing store, over several output-pixel counts.
    for (int pixels : {1, 2, 3, 8}) {
      const int output_depth = depth;
      std::vector<int32_t> acc(static_cast<size_t>(pixels) * output_depth);
      std::vector<float> scales(output_depth), bias(output_depth);
      for (auto& v : acc) {
        v = static_cast<int32_t>(Next(&state) % 200001) - 100000;
      }
      for (int i = 0; i < output_depth; ++i) {
        scales[i] = static_cast<float>(Next(&state) % 997) / 100000.0f;
        bias[i] = static_cast<float>(Next(&state) % 2001) / 100.0f - 10.0f;
      }
      const float input_scale = 0.0137f;
      const float lo = -6.0f, hi = 6.0f;
      std::vector<float> swant(acc.size(), 0.0f), sgot(acc.size(), 0.0f);
      for (int c = 0; c < output_depth; ++c) {
        for (int n = 0; n < pixels; ++n) {
          const int loc = n * output_depth + c;
          float value = acc[loc] * input_scale * scales[c];
          value += bias[c];
          value = std::max(value, lo);
          value = std::min(value, hi);
          swant[loc] = value;
        }
      }
      rvv::DepthwiseHybridStoreRvv(acc.data(), output_depth, pixels,
                                   input_scale, scales.data(), bias.data(), lo,
                                   hi, sgot.data());
      Report("hybrid_store", variant,
             std::memcmp(swant.data(), sgot.data(),
                         swant.size() * sizeof(float)) == 0);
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
