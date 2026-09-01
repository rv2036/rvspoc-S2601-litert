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

#include "tflite/kernels/cpu_backend_context.h"

// Give the header-inline implementation a private name in this translation
// unit. The externally visible wrapper below overrides only the FP32 entry
// point and dispatches between two compiler-codegen variants by tensor shape;
// UINT8/INT8 depthwise kernels remain untouched.
#define DepthwiseConv3x3F32Threaded \
  DepthwiseConv3x3F32ThreadedSifive7Impl
#include "tflite/kernels/internal/optimized/rvv/rvv_depthwise.h"
#undef DepthwiseConv3x3F32Threaded

#if defined(__riscv_vector)
extern "C" void tflite_rvv_f32_depthwise_sifive7_force_link() {}
#endif

namespace tflite {
namespace optimized_ops {
namespace rvv {

#if defined(__riscv_vector)

void DepthwiseConv3x3F32Threaded(
    const Depthwise3x3Params& params, const float* input, const float* filter,
    const float* bias, float activation_min, float activation_max,
    float* output, CpuBackendContext* cpu_backend_context) {
  // MobileNetV1's power-of-two channels favor the ordinary weak-inline
  // codegen, while the shared C32 stem and non-power-of-two expansion shapes
  // favor the isolated -fno-weak copy. Keep this shape based and independent
  // of model or node identity.
  if (params.channels != 32 &&
      (params.channels & (params.channels - 1)) == 0) {
    DepthwiseConv3x3F32ThreadedSifive7Fallback(
        params, input, filter, bias, activation_min, activation_max, output,
        cpu_backend_context);
    return;
  }
  DepthwiseConv3x3F32ThreadedSifive7Impl(
      params, input, filter, bias, activation_min, activation_max, output,
      cpu_backend_context);
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite
