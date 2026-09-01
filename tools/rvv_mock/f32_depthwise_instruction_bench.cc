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
#include <cstring>
#include <iostream>
#include <vector>

#include "tflite/kernels/internal/optimized/rvv/rvv_depthwise.h"

namespace {

__attribute__((noinline)) uint64_t Checksum(const std::vector<float> &values) {
  uint64_t checksum = 0;
  for (float value : values) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    checksum = checksum * UINT64_C(1315423911) + bits;
  }
  return checksum;
}

} // namespace

int main(int argc, char **argv) {
  const int height = argc > 1 ? std::atoi(argv[1]) : 14;
  const int width = argc > 2 ? std::atoi(argv[2]) : 14;
  const int channels = argc > 3 ? std::atoi(argv[3]) : 240;
  const int filter_size = argc > 4 ? std::atoi(argv[4]) : 5;
  const int iterations = argc > 5 ? std::atoi(argv[5]) : 1;
  if (height <= 0 || width <= 0 || channels <= 0 ||
      (filter_size != 3 && filter_size != 5) || iterations <= 0) {
    std::cerr << "Usage: f32_depthwise_instruction_bench height width "
                 "channels filter_size [iterations]\n";
    return 2;
  }

  // Stride 1 with SAME padding, matching EfficientNet-Lite0's 5x5 blocks.
  const tflite::optimized_ops::rvv::Depthwise3x3Params params{
      height, width,           channels,        height,      width,      1,
      1,      filter_size / 2, filter_size / 2, filter_size, filter_size};
  std::vector<float> input(static_cast<size_t>(height) * width * channels);
  std::vector<float> filter(static_cast<size_t>(filter_size) * filter_size *
                            channels);
  std::vector<float> bias(channels);
  std::vector<float> output(static_cast<size_t>(height) * width * channels);
  for (size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<float>((index * 29 + 17) % 255) * 0.0125f - 1.5f;
  }
  for (size_t index = 0; index < filter.size(); ++index) {
    filter[index] = static_cast<float>((index * 13 + 7) % 61) * 0.011f - 0.33f;
  }
  for (size_t index = 0; index < bias.size(); ++index) {
    bias[index] = static_cast<float>((index * 7 + 3) % 19) * 0.05f - 0.4f;
  }

  for (int iteration = 0; iteration < iterations; ++iteration) {
    tflite::optimized_ops::rvv::DepthwiseConv3x3F32Rows(
        params, input.data(), filter.data(), bias.data(), 0.0f, 6.0f, 0,
        params.output_height, output.data());
  }

  std::cout << "shape=" << height << "x" << width << "x" << channels
            << " filter=" << filter_size << " iterations=" << iterations
            << " checksum=" << Checksum(output) << "\n";
  return 0;
}
