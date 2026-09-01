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

// Differential test for the RVV bilinear-resize and shuffled fully-connected
// kernels against the scalar code they stand in for.  Comparison is on exact
// representation.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "tflite/kernels/internal/common.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_resize.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_shuffled_fc.h"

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

// ---------------------------------------------------------------------------
// ResizeBilinearKernel: output[c] += input[c] * scale.
//
// The reference multiply-add is written as std::fma because that is what both
// sides actually compute: Neon's vmlaq_n_f32 is fused on AArch64, and the
// scalar `*output_ptr += *input_ptr * scale` contracts to fmadd under the
// project's default -ffp-contract=fast.  The unfused value is computed too, so
// that a build which ever stopped contracting would show up here as a failure
// rather than as a silent difference in model output.

void TestResizeAccumulate() {
  const int kDepths[] = {0,  1,  2,  3,   4,   7,   8,   15,  16, 17,
                         31, 32, 33, 63,  64,  65,  127, 128, 129,
                         255, 256, 320, 1001, 1280};
  uint32_t state = 555;
  int variant = 0;
  for (int depth : kDepths) {
    std::vector<float> input(depth), want(depth), got(depth), unfused(depth);
    const float scale = static_cast<float>(Next(&state) % 1000) / 997.0f;
    for (int i = 0; i < depth; ++i) {
      input[i] = static_cast<float>(Next(&state) % 20001) / 10000.0f - 1.0f;
      const float accumulator =
          static_cast<float>(Next(&state) % 20001) / 10000.0f - 1.0f;
      want[i] = std::fma(input[i], scale, accumulator);
      unfused[i] = accumulator + input[i] * scale;
      got[i] = accumulator;
    }
    const int done =
        rvv::ResizeBilinearAccumulateRvv(input.data(), depth, scale,
                                         got.data());
    Report("resize_accumulate", variant,
           done == depth && std::memcmp(want.data(), got.data(),
                                        depth * sizeof(float)) == 0);
    if (depth > 0 &&
        std::memcmp(want.data(), unfused.data(), depth * sizeof(float)) != 0) {
      std::printf("NOTE,resize_accumulate,variant=%d,"
                  "fused and unfused references differ\n", variant);
    }
    ++variant;
  }
}

void TestResizeKernel2x2() {
  const int kDepths[] = {1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32,
                         33, 63, 64, 65, 127, 128, 129, 320, 1280};
  uint32_t state = 4242;
  int variant = 0;
  for (int depth : kDepths) {
    // A 2x2 input patch and the 2x2 output patch it expands to, laid out with
    // the same strides the caller uses.
    const int input_x_offset = depth;
    const int input_y_offset = 2 * depth;
    const int output_x_offset = depth;
    const int output_y_offset = 2 * depth;
    std::vector<float> input(4 * depth);
    for (auto& value : input) {
      value = static_cast<float>(Next(&state) % 20001) / 10000.0f - 1.0f;
    }
    std::vector<float> want(4 * depth, 0.0f), got(4 * depth, 0.0f);
    for (int ch = 0; ch < depth; ++ch) {
      const float x0y0 = input[ch];
      const float x1y0 = input[ch + input_x_offset];
      const float x0y1 = input[ch + input_y_offset];
      const float x1y1 = input[ch + input_x_offset + input_y_offset];
      want[ch] = x0y0;
      want[ch + output_x_offset] = (x0y0 + x1y0) / 2;
      const float output = (x0y0 + x0y1) / 2;
      want[ch + output_y_offset] = output;
      want[ch + output_x_offset + output_y_offset] =
          (output + ((x1y0 + x1y1) / 2)) / 2;
    }
    const int done = rvv::ResizeBilinearKernel2x2Rvv(
        input.data(), input_x_offset, input_y_offset, depth, got.data(),
        output_x_offset, output_y_offset);
    Report("resize_2x2", variant,
           done == depth && std::memcmp(want.data(), got.data(),
                                        want.size() * sizeof(float)) == 0);
    ++variant;
  }
}

// ---------------------------------------------------------------------------
// ShuffledFullyConnectedWorkerImpl.  The reference below is the `#else` branch
// of that function, transcribed.

void ShuffledReference(const uint8_t* workspace, const int8_t* weights_data,
                       int batches, int output_depth, int output_stride,
                       int accum_depth, const int32_t* bias_data,
                       int32_t output_multiplier, int output_shift,
                       int16_t* output_data) {
  const int8_t* weights = weights_data;
  const int8_t* input = reinterpret_cast<const int8_t*>(workspace);
  if (batches == 1) {
    for (int c = 0; c < output_depth; c += 4) {
      int32_t accum[4] = {0};
      for (int d = 0; d < accum_depth; d += 16) {
        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 16; j++) {
            accum[i] += (*weights++) * input[d + j];
          }
        }
      }
      for (int i = 0; i < 4; i++) {
        int acc = accum[i] + bias_data[c + i];
        acc = tflite::MultiplyByQuantizedMultiplier(acc, output_multiplier,
                                                    output_shift);
        acc = std::max(acc, -32768);
        acc = std::min(acc, 32767);
        output_data[c + i] = acc;
      }
    }
    return;
  }
  for (int c = 0; c < output_depth; c += 4) {
    const int8_t* input_ptr = input;
    int32_t accum[4][4] = {};
    for (int d = 0; d < accum_depth; d += 16) {
      for (int i = 0; i < 4; i++) {
        for (int b = 0; b < 4; b++) {
          for (int j = 0; j < 16; j++) {
            accum[i][b] += weights[16 * i + j] * input_ptr[16 * b + j];
          }
        }
      }
      input_ptr += 64;
      weights += 64;
    }
    for (int i = 0; i < 4; i++) {
      for (int b = 0; b < 4; b++) {
        int acc = accum[i][b] + bias_data[c + i];
        acc = tflite::MultiplyByQuantizedMultiplier(acc, output_multiplier,
                                                    output_shift);
        acc = std::max(acc, -32768);
        acc = std::min(acc, 32767);
        output_data[c + i + b * output_stride] = acc;
      }
    }
  }
}

void TestShuffledFullyConnected() {
  struct Case {
    int batches, output_depth, accum_depth, shift;
    int32_t multiplier;
  };
  const Case kCases[] = {
      {1, 4, 16, -7, 1073741824},    {1, 8, 32, -9, 1717986918},
      {1, 64, 64, -12, 2000000000},  {1, 128, 1024, -10, 1234567890},
      {4, 4, 16, -7, 1073741824},    {4, 8, 32, -8, 1600000000},
      {4, 64, 256, -11, 1999999999}, {4, 32, 1024, -6, 900000000},
      {1, 16, 16, 1, 1073741824},    {4, 16, 48, 2, 1073741824},
  };
  int variant = 0;
  for (const Case& c : kCases) {
    uint32_t state = 31337u + variant;
    std::vector<uint8_t> workspace(static_cast<size_t>(c.accum_depth) *
                                   c.batches);
    std::vector<int8_t> weights(static_cast<size_t>(c.output_depth) *
                                c.accum_depth);
    std::vector<int32_t> bias(c.output_depth);
    for (auto& v : workspace) v = static_cast<uint8_t>(Next(&state));
    for (auto& v : weights) v = static_cast<int8_t>(Next(&state));
    for (auto& v : bias) v = static_cast<int32_t>(Next(&state) % 4001) - 2000;
    const int output_stride = c.output_depth;
    std::vector<int16_t> want(static_cast<size_t>(output_stride) * c.batches,
                              0),
        got(static_cast<size_t>(output_stride) * c.batches, 0);

    ShuffledReference(workspace.data(), weights.data(), c.batches,
                      c.output_depth, output_stride, c.accum_depth, bias.data(),
                      c.multiplier, c.shift, want.data());
    const bool handled = rvv::ShuffledFullyConnectedWorkerImplRvv(
        workspace.data(), weights.data(), c.batches, c.output_depth,
        output_stride, c.accum_depth, bias.data(), c.multiplier, c.shift,
        got.data());
    Report("shuffled_fully_connected", variant,
           handled && std::memcmp(want.data(), got.data(),
                                  want.size() * sizeof(int16_t)) == 0);
    ++variant;
  }
}

}  // namespace

int main() {
  TestResizeAccumulate();
  TestResizeKernel2x2();
  TestShuffledFullyConnected();
  if (failures == 0) {
    std::printf("ALL_PASS\n");
    return 0;
  }
  std::printf("FAILURES,%d\n", failures);
  return 1;
}
