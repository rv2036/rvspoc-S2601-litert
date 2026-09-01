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

#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_RESIZE_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_RESIZE_H_

// RVV 1.0 counterparts of the float bilinear-resize kernels LiteRT accelerates
// with ARM Neon.  The Neon blocks step through fixed 32/16/8/4-channel tiers
// with a scalar remainder; the RVV loops are vsetvl-driven and need only one.
//
// Halving is written as a multiply by 0.5f, which is exact for every finite
// float and therefore identical to the scalar `/ 2`.

#include <cstdint>

#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace tflite {
namespace optimized_ops {
namespace rvv {

#if defined(__riscv_vector)

// output[c] += input[c] * scale, matching resize_bilinear::ResizeBilinearKernel.
//
// The multiply-add is fused, which is what the Neon block does (vmlaq_n_f32 is
// an FMA on AArch64) and what the scalar loop compiles to under the project's
// default -ffp-contract=fast.  resize_bilinear_test.cc pins that equivalence.
inline int ResizeBilinearAccumulateRvv(const float* input_ptr, int depth,
                                       float scale, float* output_ptr) {
  int i = 0;
  while (i < depth) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(depth - i));
    __riscv_vse32_v_f32m8(
        output_ptr + i,
        __riscv_vfmacc_vf_f32m8(__riscv_vle32_v_f32m8(output_ptr + i, vl),
                                scale,
                                __riscv_vle32_v_f32m8(input_ptr + i, vl), vl),
        vl);
    i += static_cast<int>(vl);
  }
  return i;
}

// The four output pixels of resize_bilinear::ResizeBilinearKernel2x2.
// `input_ptr` addresses (batch, y0, x0, 0) and `output_ptr` (batch, y, x, 0).
inline int ResizeBilinearKernel2x2Rvv(const float* input_ptr,
                                      int input_x_offset, int input_y_offset,
                                      int depth, float* output_ptr,
                                      int output_x_offset,
                                      int output_y_offset) {
  int i = 0;
  while (i < depth) {
    const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(depth - i));
    const vfloat32m4_t x0y0 = __riscv_vle32_v_f32m4(input_ptr + i, vl);
    const vfloat32m4_t x1y0 =
        __riscv_vle32_v_f32m4(input_ptr + i + input_x_offset, vl);
    const vfloat32m4_t x0y1 =
        __riscv_vle32_v_f32m4(input_ptr + i + input_y_offset, vl);
    const vfloat32m4_t x1y1 = __riscv_vle32_v_f32m4(
        input_ptr + i + input_x_offset + input_y_offset, vl);

    // Top left corner.
    __riscv_vse32_v_f32m4(output_ptr + i, x0y0, vl);
    // Top right corner.
    __riscv_vse32_v_f32m4(
        output_ptr + i + output_x_offset,
        __riscv_vfmul_vf_f32m4(__riscv_vfadd_vv_f32m4(x0y0, x1y0, vl), 0.5f,
                               vl),
        vl);
    // Bottom left corner.
    const vfloat32m4_t bottom_left = __riscv_vfmul_vf_f32m4(
        __riscv_vfadd_vv_f32m4(x0y0, x0y1, vl), 0.5f, vl);
    __riscv_vse32_v_f32m4(output_ptr + i + output_y_offset, bottom_left, vl);
    // Bottom right corner.
    __riscv_vse32_v_f32m4(
        output_ptr + i + output_x_offset + output_y_offset,
        __riscv_vfmul_vf_f32m4(
            __riscv_vfadd_vv_f32m4(
                bottom_left,
                __riscv_vfmul_vf_f32m4(__riscv_vfadd_vv_f32m4(x1y0, x1y1, vl),
                                       0.5f, vl),
                vl),
            0.5f, vl),
        vl);
    i += static_cast<int>(vl);
  }
  return i;
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_RESIZE_H_
