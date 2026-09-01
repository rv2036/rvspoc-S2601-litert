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

#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_SHUFFLED_FC_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_SHUFFLED_FC_H_

// RVV 1.0 counterpart of the Neon block in
// optimized_ops::ShuffledFullyConnectedWorkerImpl.
//
// The shuffled layout is inherently 16 wide: weights arrive as 4x16 int8
// blocks and, for the four-batch case, inputs as 4x16 blocks too.  The Neon
// block matches that with int8x16 registers; RVV sets vl to 16, which every
// conforming VLEN >= 128 supplies for e8m1.  Should a target ever fail to,
// the routine reports that it did nothing and the scalar path runs.
//
// Only the dot products are vectorized.  The per-output requantization is four
// values per 4-channel block, so it stays in scalar code and calls the very
// same MultiplyByQuantizedMultiplier the reference does -- exactness there is
// then not something that has to be argued.

#include <algorithm>
#include <cstdint>

#include "tflite/kernels/internal/common.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace tflite {
namespace optimized_ops {
namespace rvv {

#if defined(__riscv_vector)

// Sum over 16 lanes of weights[j] * input[j], accumulated into `total`.
inline vint32m1_t ShuffledDot16(const int8_t* weights, vint8m1_t input,
                                vint32m1_t total) {
  return __riscv_vwredsum_vs_i16m2_i32m1(
      __riscv_vwmul_vv_i16m2(__riscv_vle8_v_i8m1(weights, 16), input, 16),
      total, 16);
}

inline int16_t ShuffledRequantize(int32_t accumulator, int32_t bias,
                                  int32_t output_multiplier,
                                  int output_shift) {
  int32_t value = MultiplyByQuantizedMultiplier(accumulator + bias,
                                                output_multiplier,
                                                output_shift);
  value = std::max(value, -32768);
  value = std::min(value, 32767);
  return static_cast<int16_t>(value);
}

// Returns true when the block was handled.
inline bool ShuffledFullyConnectedWorkerImplRvv(
    const uint8_t* shuffled_input_workspace_data,
    const int8_t* shuffled_weights_data, int batches, int output_depth,
    int output_stride, int accum_depth, const int32_t* bias_data,
    int32_t output_multiplier, int output_shift, int16_t* output_data) {
  if (__riscv_vsetvl_e8m1(16) != 16) return false;
  // Both the weights and the workspace were pre-xored with 0x80 by the
  // caller, so reinterpreting as int8 is the zero-point subtraction.
  const int8_t* weights = shuffled_weights_data;
  const int8_t* input =
      reinterpret_cast<const int8_t*>(shuffled_input_workspace_data);

  if (batches == 1) {
    for (int c = 0; c < output_depth; c += 4) {
      vint32m1_t accumulator0 = __riscv_vmv_v_x_i32m1(0, 1);
      vint32m1_t accumulator1 = __riscv_vmv_v_x_i32m1(0, 1);
      vint32m1_t accumulator2 = __riscv_vmv_v_x_i32m1(0, 1);
      vint32m1_t accumulator3 = __riscv_vmv_v_x_i32m1(0, 1);
      for (int d = 0; d < accum_depth; d += 16) {
        const vint8m1_t input_block = __riscv_vle8_v_i8m1(input + d, 16);
        accumulator0 = ShuffledDot16(weights + 0, input_block, accumulator0);
        accumulator1 = ShuffledDot16(weights + 16, input_block, accumulator1);
        accumulator2 = ShuffledDot16(weights + 32, input_block, accumulator2);
        accumulator3 = ShuffledDot16(weights + 48, input_block, accumulator3);
        weights += 64;
      }
      const int32_t sums[4] = {__riscv_vmv_x_s_i32m1_i32(accumulator0),
                               __riscv_vmv_x_s_i32m1_i32(accumulator1),
                               __riscv_vmv_x_s_i32m1_i32(accumulator2),
                               __riscv_vmv_x_s_i32m1_i32(accumulator3)};
      for (int i = 0; i < 4; ++i) {
        output_data[c + i] = ShuffledRequantize(
            sums[i], bias_data[c + i], output_multiplier, output_shift);
      }
    }
    return true;
  }

  if (batches == 4) {
    for (int c = 0; c < output_depth; c += 4) {
      const int8_t* const block_weights = weights;
      // One pass per batch, four accumulators at a time.  Holding all sixteen
      // would need sixteen named vectors -- arrays of RVV types are not a
      // thing -- and long vector live ranges have already proven fragile with
      // this compiler; the weights re-read is cheap next to that risk.
      for (int b = 0; b < 4; ++b) {
        weights = block_weights;
        vint32m1_t accumulator0 = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t accumulator1 = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t accumulator2 = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t accumulator3 = __riscv_vmv_v_x_i32m1(0, 1);
        for (int d = 0; d < accum_depth; d += 16) {
          const vint8m1_t input_block =
              __riscv_vle8_v_i8m1(input + 4 * d + 16 * b, 16);
          accumulator0 = ShuffledDot16(weights + 0, input_block, accumulator0);
          accumulator1 = ShuffledDot16(weights + 16, input_block, accumulator1);
          accumulator2 = ShuffledDot16(weights + 32, input_block, accumulator2);
          accumulator3 = ShuffledDot16(weights + 48, input_block, accumulator3);
          weights += 64;
        }
        const int32_t sums[4] = {__riscv_vmv_x_s_i32m1_i32(accumulator0),
                                 __riscv_vmv_x_s_i32m1_i32(accumulator1),
                                 __riscv_vmv_x_s_i32m1_i32(accumulator2),
                                 __riscv_vmv_x_s_i32m1_i32(accumulator3)};
        for (int i = 0; i < 4; ++i) {
          output_data[c + i + b * output_stride] = ShuffledRequantize(
              sums[i], bias_data[c + i], output_multiplier, output_shift);
        }
      }
    }
    return true;
  }
  return false;
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_SHUFFLED_FC_H_
