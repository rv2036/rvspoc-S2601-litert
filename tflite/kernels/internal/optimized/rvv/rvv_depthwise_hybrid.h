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

#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_DEPTHWISE_HYBRID_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_DEPTHWISE_HYBRID_H_

// RVV 1.0 counterparts of the two Neon blocks in the hybrid depthwise
// convolution (integer_ops/depthwise_conv_hybrid.h):
//
//   * the row accumulation, which on ARM is a table of fixed input-depth /
//     depth-multiplier specializations selected at run time.  Rather than
//     transliterate twenty shape-specific kernels, the RVV path vectorizes the
//     channel loop of the *general* accumulator for the depth_multiplier == 1
//     case -- which is what every depthwise layer in the contest models uses --
//     and adapts to VLEN instead of to a fixed lane count.
//   * the dequantizing store, which turns the int32 accumulators into floats.
//
// Both are exact.  The accumulation is integer; the store follows the scalar
// multiply order, `acc * input_scale * per_channel_scale`, rather than the
// Neon block's `acc * per_channel_scale * input_scale` -- float multiplication
// is commutative but not associative, and the scalar loop is the reference.

#include <cstdint>

#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace tflite {
namespace optimized_ops {
namespace rvv {

#if defined(__riscv_vector)

// acc_buffer[c] += filter[c] * (input[c] + input_offset), for one output
// pixel's worth of channels.  Mirrors the inner two loops of
// QuantizedDepthwiseConvAccumRowGeneric with depth_multiplier == 1.
inline void DepthwiseHybridAccumPixelRvv(const int8_t* input_ptr,
                                         const int8_t* filter_ptr,
                                         int16_t input_offset, int input_depth,
                                         int32_t* acc_buffer_ptr) {
  int c = 0;
  while (c < input_depth) {
    const size_t vl = __riscv_vsetvl_e8m1(static_cast<size_t>(input_depth - c));
    const vint16m2_t input_val = __riscv_vadd_vx_i16m2(
        __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(input_ptr + c, vl), vl),
        input_offset, vl);
    const vint16m2_t filter_val =
        __riscv_vsext_vf2_i16m2(__riscv_vle8_v_i8m1(filter_ptr + c, vl), vl);
    __riscv_vse32_v_i32m4(
        acc_buffer_ptr + c,
        __riscv_vadd_vv_i32m4(__riscv_vle32_v_i32m4(acc_buffer_ptr + c, vl),
                              __riscv_vwmul_vv_i32m4(input_val, filter_val, vl),
                              vl),
        vl);
    c += static_cast<int>(vl);
  }
}

// output[loc] = clamp(acc[loc] * input_scale * per_channel_scale[c] + bias[c]).
// `count` output pixels share the channel block starting at `c`, strided by
// output_depth, which is how the caller walks the accumulator buffer.
inline void DepthwiseHybridStoreRvv(const int32_t* acc_buffer, int output_depth,
                                    int num_output_pixels, float input_scale,
                                    const float* per_channel_scales,
                                    const float* bias_data,
                                    float output_activation_min,
                                    float output_activation_max,
                                    float* output_ptr) {
  int c = 0;
  while (c < output_depth) {
    const size_t vl =
        __riscv_vsetvl_e32m4(static_cast<size_t>(output_depth - c));
    const vfloat32m4_t channel_scale =
        __riscv_vle32_v_f32m4(per_channel_scales + c, vl);
    const vfloat32m4_t bias = __riscv_vle32_v_f32m4(bias_data + c, vl);
    for (int n = 0; n < num_output_pixels; ++n) {
      const int loc = n * output_depth + c;
      // The scalar reference is `acc * input_scale * per_channel_scales[c]`
      // followed by `+= bias`, which the compiler contracts into an fma.
      vfloat32m4_t value = __riscv_vfmacc_vv_f32m4(
          bias,
          __riscv_vfmul_vf_f32m4(
              __riscv_vfcvt_f_x_v_f32m4(
                  __riscv_vle32_v_i32m4(acc_buffer + loc, vl), vl),
              input_scale, vl),
          channel_scale, vl);
      value = __riscv_vfmax_vf_f32m4(value, output_activation_min, vl);
      value = __riscv_vfmin_vf_f32m4(value, output_activation_max, vl);
      __riscv_vse32_v_f32m4(output_ptr + loc, value, vl);
    }
    c += static_cast<int>(vl);
  }
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_DEPTHWISE_HYBRID_H_
