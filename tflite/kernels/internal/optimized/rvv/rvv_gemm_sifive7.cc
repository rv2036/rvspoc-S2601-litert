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

#include <cstdint>
#include <cstdlib>

#include "tflite/kernels/cpu_backend_context.h"

#if defined(__riscv_vector)
extern "C" void tflite_rvv_uint8_sifive7_force_link() {}
#endif

namespace tflite {
namespace optimized_ops {
namespace rvv {

#if defined(__riscv_vector)

void PointwiseConvUInt8ThreadedSifive7Pixels5(
    const uint8_t* input, const uint8_t* packed_weights, const int32_t* bias,
    int pixel_count, int input_depth, int output_depth, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max, uint8_t* output,
    CpuBackendContext* cpu_backend_context);

void PointwiseConvUInt8ThreadedSifive7Pixels6(
    const uint8_t* input, const uint8_t* packed_weights, const int32_t* bias,
    int pixel_count, int input_depth, int output_depth, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max, uint8_t* output,
    CpuBackendContext* cpu_backend_context);

void PointwiseConvUInt8ThreadedSifive7Pixels7(
    const uint8_t* input, const uint8_t* packed_weights, const int32_t* bias,
    int pixel_count, int input_depth, int output_depth, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max, uint8_t* output,
    CpuBackendContext* cpu_backend_context);

void PointwiseConvUInt8Threaded(
    const uint8_t* input, const uint8_t* packed_weights, const int32_t* bias,
    int pixel_count, int input_depth, int output_depth, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max, uint8_t* output,
    CpuBackendContext* cpu_backend_context) {
  // Keep the accepted P5/P6 shape policy as the default while permitting a
  // same-ELF P7 board scan.  Dispatch once per operator rather than branching
  // in the MAC loop, and keep every choice independent of model/node identity.
  static const int pixel_override = [] {
    const char* value = std::getenv("TFLITE_RVV_UINT8_POINTWISE_PIXELS");
    if (value == nullptr || value[0] == '\0' || value[1] != '\0') return -1;
    const int configured = value[0] - '0';
    return configured == 0 || (configured >= 5 && configured <= 7)
               ? configured
               : -1;
  }();
  size_t vector_length_bytes;
  asm volatile("csrr %0, vlenb" : "=r"(vector_length_bytes));
  // Seven LMUL4 accumulators plus one LMUL2 weight vector fit the 32-register
  // A210 vector file without a MAC-loop spill.  On the four-core contest
  // setup, the square/doubling projections below also split into worker pixel
  // counts divisible by seven, removing the scalar tail left by P5.  Keep the
  // gate shape based and VLEN specific; value 0 restores the accepted P5/P6
  // policy for a same-ELF board comparison.
  const bool use_p7_shape =
      pixel_override < 0 && vector_length_bytes == 16 &&
      pixel_count % 7 == 0 && input_depth >= 128 && output_depth >= 128 &&
      (output_depth == input_depth || output_depth == 2 * input_depth);
  auto kernel = pixel_override == 7
                    ? PointwiseConvUInt8ThreadedSifive7Pixels7
                : pixel_override == 6
                    ? PointwiseConvUInt8ThreadedSifive7Pixels6
                : pixel_override == 5
                    ? PointwiseConvUInt8ThreadedSifive7Pixels5
                : use_p7_shape
                    ? PointwiseConvUInt8ThreadedSifive7Pixels7
                : (pixel_count <= 64 || input_depth <= 24 ||
                   output_depth <= 24)
                    ? PointwiseConvUInt8ThreadedSifive7Pixels6
                    : PointwiseConvUInt8ThreadedSifive7Pixels5;
  kernel(
      input, packed_weights, bias, pixel_count, input_depth, output_depth,
      input_offset, filter_offset, output_multiplier, output_shift,
      output_offset, activation_min, activation_max, output,
      cpu_backend_context);
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite
