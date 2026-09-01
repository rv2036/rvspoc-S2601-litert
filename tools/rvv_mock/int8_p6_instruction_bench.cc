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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace tflite {
namespace optimized_ops {
namespace rvv {

void PointwiseConvInt8Pixels6RangeC906(
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    const int32_t* output_multiplier, const int* output_shift,
    const uint16_t* output_right_shift, int pixel_start, int pixel_end,
    int input_depth, int output_depth, int output_channel_start,
    int output_channel_end, int input_offset, int output_offset,
    int activation_min, int activation_max, int8_t* output);

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

namespace {

uint64_t Checksum(const std::vector<int8_t>& values) {
  uint64_t checksum = 0;
  for (int8_t value : values) {
    checksum = checksum * UINT64_C(1315423911) +
               static_cast<uint8_t>(value);
  }
  return checksum;
}

}  // namespace

int main(int argc, char** argv) {
  const int pixel_count = argc > 1 ? std::atoi(argv[1]) : 196;
  const int input_depth = argc > 2 ? std::atoi(argv[2]) : 1;
  const int output_depth = argc > 3 ? std::atoi(argv[3]) : 672;
  const int iterations = argc > 4 ? std::atoi(argv[4]) : 2;
  if (pixel_count <= 0 || input_depth <= 0 || output_depth <= 0 ||
      iterations <= 0) {
    std::cerr << "Usage: int8_p6_instruction_bench pixels input_depth "
                 "output_depth [iterations]\n";
    return 2;
  }

  std::vector<int8_t> input(pixel_count * input_depth);
  std::vector<int8_t> packed_weights(output_depth * input_depth);
  std::vector<int32_t> bias(output_depth);
  std::vector<int32_t> multiplier(output_depth);
  std::vector<int> shift(output_depth);
  std::vector<uint16_t> right_shift(output_depth);
  std::vector<int8_t> output(pixel_count * output_depth);

  for (int pixel = 0; pixel < pixel_count; ++pixel) {
    for (int k = 0; k < input_depth; ++k) {
      input[pixel * input_depth + k] =
          static_cast<int8_t>(((pixel * 17 + k * 29) % 255) - 127);
    }
  }
  constexpr int kPanelChannels = 16;
  for (int panel_start = 0; panel_start < output_depth;
       panel_start += kPanelChannels) {
    const int panel_width =
        std::min(kPanelChannels, output_depth - panel_start);
    for (int k = 0; k < input_depth; ++k) {
      for (int lane = 0; lane < panel_width; ++lane) {
        const int channel = panel_start + lane;
        packed_weights[panel_start * input_depth + k * panel_width + lane] =
            static_cast<int8_t>(((channel * 13 + k * 7) % 15) - 7);
      }
    }
  }
  for (int channel = 0; channel < output_depth; ++channel) {
    bias[channel] = (channel % 31) - 15;
    multiplier[channel] = INT32_C(1073741824) + (channel % 257) * 4096;
    shift[channel] = -2 - channel % 11;
    right_shift[channel] = static_cast<uint16_t>(-shift[channel]);
  }

  auto run = [&] {
    tflite::optimized_ops::rvv::PointwiseConvInt8Pixels6RangeC906(
        input.data(), packed_weights.data(), bias.data(), multiplier.data(),
        shift.data(), right_shift.data(), 0, pixel_count, input_depth,
        output_depth, 0, output_depth, 0, 0, -128, 127, output.data());
  };

  // Multiple calls expose both first-call setup and warm steady state.  The
  // default remains two for the locked r34-r38 instruction tables; larger
  // values isolate thread-local scratch reuse from process startup.
  for (int iteration = 0; iteration < iterations; ++iteration) run();
  std::cout << "RESULT,pixels=" << pixel_count
            << ",input_depth=" << input_depth
            << ",output_depth=" << output_depth
            << ",iterations=" << iterations
            << ",checksum=" << Checksum(output) << '\n';
  return 0;
}
