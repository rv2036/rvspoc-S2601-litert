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

#include "tflite/kernels/internal/optimized/rvv/rvv_depthwise.h"

namespace {

__attribute__((noinline)) uint64_t Checksum(const std::vector<uint8_t> &values) {
  uint64_t checksum = 0;
  for (uint8_t value : values) {
    checksum = checksum * UINT64_C(1315423911) + value;
  }
  return checksum;
}

} // namespace

int main(int argc, char **argv) {
  const int height = argc > 1 ? std::atoi(argv[1]) : 56;
  const int width = argc > 2 ? std::atoi(argv[2]) : 56;
  const int channels = argc > 3 ? std::atoi(argv[3]) : 128;
  const int filter_size = argc > 4 ? std::atoi(argv[4]) : 3;
  const int iterations = argc > 5 ? std::atoi(argv[5]) : 1;
  if (height <= 0 || width <= 0 || channels <= 0 ||
      (filter_size != 3 && filter_size != 5) || iterations <= 0) {
    std::cerr << "Usage: u8_depthwise_instruction_bench height width channels "
                 "filter_size [iterations]\n";
    return 2;
  }

  const tflite::optimized_ops::rvv::Depthwise3x3Params params{
      height, width,           channels,        height,      width,      1,
      1,      filter_size / 2, filter_size / 2, filter_size, filter_size};
  std::vector<uint8_t> input(static_cast<size_t>(height) * width * channels);
  std::vector<uint8_t> filter(static_cast<size_t>(filter_size) * filter_size *
                              channels);
  std::vector<int32_t> bias(channels);
  std::vector<uint8_t> output(static_cast<size_t>(height) * width * channels);
  for (size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<uint8_t>((index * 29 + 17) % 255);
  }
  for (size_t index = 0; index < filter.size(); ++index) {
    filter[index] = static_cast<uint8_t>((index * 13 + 7) % 255);
  }
  for (size_t index = 0; index < bias.size(); ++index) {
    bias[index] = static_cast<int32_t>((index * 7 + 3) % 4096) - 2048;
  }

  // Representative MobileNet uint8 quantization parameters.
  const int input_offset = -128;
  const int filter_offset = -128;
  const int32_t output_multiplier = 1181116006;
  const int output_shift = -8;
  const int output_offset = 0;

  for (int iteration = 0; iteration < iterations; ++iteration) {
    tflite::optimized_ops::rvv::DepthwiseConv3x3UInt8Rows(
        params, input.data(), filter.data(), bias.data(), input_offset,
        filter_offset, output_multiplier, output_shift, output_offset, 0, 255,
        0, params.output_height, output.data());
  }

  std::cout << "shape=" << height << "x" << width << "x" << channels
            << " filter=" << filter_size << " iterations=" << iterations
            << " checksum=" << Checksum(output) << "\n";
  return 0;
}
