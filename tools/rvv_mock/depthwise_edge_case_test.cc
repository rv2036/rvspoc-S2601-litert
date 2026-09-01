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

// Sweeps the FP32 and uint8 depthwise kernels over shapes that stress block
// boundaries, vector-length remainders, padding and pointer alignment, and
// writes every result to one blob.  The caller runs this binary once per
// runtime-switch setting and compares the blobs: the optimized schedules are
// required to be bit-identical to the reference ones, so any difference is a
// bug rather than an accepted rounding change.
//
// The switches are read through function-local statics, so a single process
// cannot exercise two settings; comparing whole-run blobs across processes is
// what makes this a valid differential test.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tflite/kernels/internal/optimized/rvv/rvv_depthwise.h"

namespace {

using tflite::optimized_ops::rvv::Depthwise3x3Params;

// Channel counts around and between vector-length multiples, including ones
// smaller than a single vector.
const int kChannels[] = {1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 48, 96};
// Spatial sizes that land on, just before and just after four-pixel block
// boundaries, down to degenerate 1x1.
const int kSizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 16};

int Clamp(int value, int low, int high) {
  return value < low ? low : (value > high ? high : value);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "Usage: depthwise_edge_case_test f32|u8 out.bin\n");
    return 2;
  }
  const bool test_f32 = std::strcmp(argv[1], "f32") == 0;
  std::FILE* blob = std::fopen(argv[2], "wb");
  if (blob == nullptr) {
    std::fprintf(stderr, "Cannot open %s\n", argv[2]);
    return 2;
  }

  long cases = 0;
  for (int filter_size : {3, 5}) {
    for (int stride : {1, 2}) {
      for (int pad : {filter_size / 2, 0}) {
        for (int size : kSizes) {
          for (int channels : kChannels) {
            // Skip shapes the caller could never produce.
            const int output_size = (size + 2 * pad - filter_size) / stride + 1;
            if (output_size <= 0) continue;
            // Offsetting by one element leaves natural element alignment but
            // breaks any assumption of vector-sized alignment.
            for (int misalign : {0, 1}) {
              const Depthwise3x3Params params{
                  size,   size,        channels, output_size, output_size,
                  stride, stride,      pad,      pad,         filter_size,
                  filter_size};
              const size_t input_elements =
                  static_cast<size_t>(size) * size * channels;
              const size_t filter_elements =
                  static_cast<size_t>(filter_size) * filter_size * channels;
              const size_t output_elements =
                  static_cast<size_t>(output_size) * output_size * channels;

              if (test_f32) {
                std::vector<float> input(input_elements + 4);
                std::vector<float> filter(filter_elements + 4);
                std::vector<float> bias(channels + 4);
                std::vector<float> output(output_elements + 4, 0.0f);
                for (size_t i = 0; i < input_elements; ++i) {
                  input[i + misalign] =
                      static_cast<float>((i * 29 + 17) % 255) * 0.013f - 1.7f;
                }
                for (size_t i = 0; i < filter_elements; ++i) {
                  filter[i + misalign] =
                      static_cast<float>((i * 13 + 7) % 61) * 0.011f - 0.31f;
                }
                for (int i = 0; i < channels; ++i) {
                  bias[i + misalign] =
                      static_cast<float>((i * 7 + 3) % 19) * 0.05f - 0.4f;
                }
                tflite::optimized_ops::rvv::DepthwiseConv3x3F32Rows(
                    params, input.data() + misalign, filter.data() + misalign,
                    bias.data() + misalign, 0.0f, 6.0f, 0,
                    params.output_height, output.data() + misalign);
                std::fwrite(output.data() + misalign, sizeof(float),
                            output_elements, blob);
              } else {
                std::vector<uint8_t> input(input_elements + 4);
                std::vector<uint8_t> filter(filter_elements + 4);
                std::vector<int32_t> bias(channels + 4);
                std::vector<uint8_t> output(output_elements + 4, 0);
                for (size_t i = 0; i < input_elements; ++i) {
                  input[i + misalign] = static_cast<uint8_t>((i * 29 + 17) % 255);
                }
                for (size_t i = 0; i < filter_elements; ++i) {
                  filter[i + misalign] = static_cast<uint8_t>((i * 13 + 7) % 255);
                }
                for (int i = 0; i < channels; ++i) {
                  bias[i + misalign] =
                      static_cast<int32_t>((i * 7 + 3) % 4096) - 2048;
                }
                tflite::optimized_ops::rvv::DepthwiseConv3x3UInt8Rows(
                    params, input.data() + misalign, filter.data() + misalign,
                    bias.data() + misalign, -128, -128, 1181116006, -8, 0,
                    Clamp(0, 0, 255), Clamp(255, 0, 255), 0,
                    params.output_height, output.data() + misalign);
                std::fwrite(output.data() + misalign, sizeof(uint8_t),
                            output_elements, blob);
              }
              ++cases;
            }
          }
        }
      }
    }
  }
  std::fclose(blob);
  std::printf("cases=%ld\n", cases);
  return 0;
}
