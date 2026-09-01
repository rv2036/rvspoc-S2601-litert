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

#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_REDUCE_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_REDUCE_H_

// RVV 1.0 counterpart of the Neon block in MeanImpl (reduce.h for uint8,
// integer_ops/mean.h for int8): the mean over height and width of a 4-D
// NHWC tensor, reduced to one value per channel.
//
// The Neon block fixes a 16-channel step and keeps four int32x4 accumulators.
// The RVV loop is vsetvl-driven instead, so it adapts to VLEN and needs no
// separate remainder path; the caller's scalar loop only runs when this
// routine is compiled out.
//
// Bit-exactness: the accumulation is an integer sum, so ordering is
// irrelevant, and the requantization reuses the exact helper that reproduces
// gemmlowp's rounding rather than RVV's native round-to-nearest-up.

#include <cstdint>
#include <type_traits>

#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace tflite {
namespace optimized_ops {
namespace rvv {

#if defined(__riscv_vector)

// Sums input[b][h][w][d] over h and w for d in [start_depth, end_depth), then
// requantizes, biases, clamps and narrows to the output type.  `input_base`
// already points at element (b, 0, 0, 0); channels are contiguous and the
// (h, w) stride is `depth`.
template <typename T>
inline void MeanImplRvv(const T* input_base, int depth, int input_height,
                        int input_width, int32_t multiplier, int shift,
                        int32_t bias, int32_t activation_min,
                        int32_t activation_max, int start_depth,
                        int end_depth, T* output_base) {
  static_assert(std::is_same<T, int8_t>::value ||
                    std::is_same<T, uint8_t>::value,
                "MeanImplRvv handles the 8-bit quantized types only");
  const unsigned long previous_rounding_mode = SetRvvRoundToNearestUp();
  const int spatial_size = input_height * input_width;
  int out_d = start_depth;
  while (out_d < end_depth) {
    const size_t vl =
        __riscv_vsetvl_e32m4(static_cast<size_t>(end_depth - out_d));
    vint32m4_t accumulator = __riscv_vmv_v_x_i32m4(0, vl);
    const T* pixel = input_base + out_d;
    for (int i = 0; i < spatial_size; ++i) {
      if constexpr (std::is_same<T, int8_t>::value) {
        const vint8m1_t raw = __riscv_vle8_v_i8m1(
            reinterpret_cast<const int8_t*>(pixel), vl);
        accumulator = __riscv_vwadd_wv_i32m4(
            accumulator, __riscv_vsext_vf2_i16m2(raw, vl), vl);
      } else {
        const vuint8m1_t raw = __riscv_vle8_v_u8m1(
            reinterpret_cast<const uint8_t*>(pixel), vl);
        accumulator = __riscv_vwadd_wv_i32m4(
            accumulator,
            __riscv_vreinterpret_v_u16m2_i16m2(
                __riscv_vzext_vf2_u16m2(raw, vl)),
            vl);
      }
      pixel += depth;
    }

    accumulator =
        MultiplyByQuantizedMultiplierExactRvv(accumulator, multiplier, shift, vl);
    accumulator = __riscv_vadd_vx_i32m4(accumulator, bias, vl);
    accumulator = __riscv_vmax_vx_i32m4(accumulator, activation_min, vl);
    accumulator = __riscv_vmin_vx_i32m4(accumulator, activation_max, vl);

    // The clamp above already put every lane inside the output range, so the
    // two narrowing steps cannot lose information.
    const vint16m2_t narrowed16 =
        __riscv_vncvt_x_x_w_i16m2(accumulator, vl);
    const vint8m1_t narrowed8 = __riscv_vncvt_x_x_w_i8m1(narrowed16, vl);
    if constexpr (std::is_same<T, int8_t>::value) {
      __riscv_vse8_v_i8m1(reinterpret_cast<int8_t*>(output_base) + out_d,
                          narrowed8, vl);
    } else {
      __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t*>(output_base) + out_d,
                          __riscv_vreinterpret_v_i8m1_u8m1(narrowed8), vl);
    }
    out_d += static_cast<int>(vl);
  }
  RestoreRvvRoundingMode(previous_rounding_mode);
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_REDUCE_H_
