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

__attribute__((noinline)) uint64_t Checksum(const std::vector<int8_t> &values) {
  uint64_t checksum = 0;
  for (int8_t value : values) {
    checksum = checksum * UINT64_C(1315423911) + static_cast<uint8_t>(value);
  }
  return checksum;
}

} // namespace

int main(int argc, char **argv) {
  const int height = argc > 1 ? std::atoi(argv[1]) : 7;
  const int width = argc > 2 ? std::atoi(argv[2]) : 7;
  const int channels = argc > 3 ? std::atoi(argv[3]) : 96;
  const int filter_size = argc > 4 ? std::atoi(argv[4]) : 3;
  const int iterations = argc > 5 ? std::atoi(argv[5]) : 1;
  if (height <= 0 || width <= 0 || channels <= 0 ||
      (filter_size != 3 && filter_size != 5) || iterations <= 0) {
    std::cerr << "Usage: int8_depthwise_instruction_bench height width "
                 "channels filter_size [iterations]\n";
    return 2;
  }

  const tflite::optimized_ops::rvv::Depthwise3x3Params params{
      height, width,           channels,        height,      width,      1,
      1,      filter_size / 2, filter_size / 2, filter_size, filter_size};
  std::vector<int8_t> input(height * width * channels);
  std::vector<int8_t> filter(filter_size * filter_size * channels);
  std::vector<int32_t> bias(channels);
  std::vector<int32_t> multiplier(channels);
  std::vector<int> shift(channels);
  std::vector<uint16_t> right_shift(channels);
  std::vector<int8_t> output(height * width * channels);
  for (size_t index = 0; index < input.size(); ++index) {
    input[index] = static_cast<int8_t>((index * 29 + 17) % 255 - 127);
  }
  for (size_t index = 0; index < filter.size(); ++index) {
    filter[index] = static_cast<int8_t>((index * 13 + 5) % 15 - 7);
  }
  for (int channel = 0; channel < channels; ++channel) {
    bias[channel] = channel % 31 - 15;
    multiplier[channel] = INT32_C(1073741824) + (channel % 257) * 4096;
    shift[channel] = -2 - channel % 11;
    right_shift[channel] = static_cast<uint16_t>(-shift[channel]);
  }
  // Keep setup identical between the baseline and prepared-shift binaries.
  // Production computes this immutable array once in Prepare, outside timed
  // inference; the scanner compares only the worker that consumes it.
  asm volatile("" : : "r"(right_shift.data()) : "memory");

  for (int iteration = 0; iteration < iterations; ++iteration) {
    tflite::optimized_ops::rvv::DepthwiseConv3x3Int8Rows(
        params, input.data(), filter.data(), bias.data(), /*input_offset=*/3,
        multiplier.data(), shift.data(), /*output_offset=*/-17,
        /*activation_min=*/-128, /*activation_max=*/127,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
        right_shift.data(),
#endif
        /*output_y_start=*/0, /*output_y_end=*/height, output.data());
  }
  std::cout << "RESULT,height=" << height << ",width=" << width
            << ",channels=" << channels << ",filter=" << filter_size
            << ",iterations=" << iterations << ",checksum=" << Checksum(output)
            << '\n';
  return 0;
}
