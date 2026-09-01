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

#define PointwiseConvUInt8Threaded \
  PointwiseConvUInt8ThreadedSifive7Pixels5Impl
#include "tflite/kernels/internal/optimized/rvv/rvv_gemm.h"
#undef PointwiseConvUInt8Threaded

namespace tflite {
namespace optimized_ops {
namespace rvv {

#if defined(__riscv_vector)

void PointwiseConvUInt8ThreadedSifive7Pixels5(
    const uint8_t* input, const uint8_t* packed_weights, const int32_t* bias,
    int pixel_count, int input_depth, int output_depth, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max, uint8_t* output,
    CpuBackendContext* cpu_backend_context) {
  PointwiseConvUInt8ThreadedSifive7Pixels5Impl(
      input, packed_weights, bias, pixel_count, input_depth, output_depth,
      input_offset, filter_offset, output_multiplier, output_shift,
      output_offset, activation_min, activation_max, output,
      cpu_backend_context);
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite
