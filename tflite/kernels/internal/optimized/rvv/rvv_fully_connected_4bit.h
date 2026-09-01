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

#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_FULLY_CONNECTED_4BIT_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_FULLY_CONNECTED_4BIT_H_

// RVV 1.0 counterparts of the 4-bit fully-connected kernels LiteRT accelerates
// with ARM Neon (optimized/4bit/neon_fully_connected.h).
//
// The packed layout is fixed by the format, not by the vector length: a 4x32
// filter block stores 32 nibbles per row as 16 bytes, the high nibble holding
// element n and the low nibble element n + 16.  The dot product therefore
// splits cleanly at i = 16 into two 16-lane halves, which every VLEN >= 128
// supplies for e8m1.  Integer accumulation makes the split order-independent,
// so the result is bit-identical to the reference loop.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace tflite {
namespace optimized_4bit {
namespace rvv {

#if defined(__riscv_vector)

// True when this hardware can supply the 16 lanes the packed format needs.
inline bool RvvSupports4Bit() { return __riscv_vsetvl_e8m1(16) == 16; }

// optimized_4bit::RunKernel<4, 1, 32>.
inline void RvvRunKernel4x1x32(const uint8_t* lhs, const int8_t* rhs,
                               int32_t* dst, int lhs_layout_rows,
                               int lhs_layout_cols, int rhs_layout_rows,
                               int rhs_layout_cols, int dst_layout_rows,
                               int dst_layout_cols) {
  constexpr int kRowsLeft = 4;
  constexpr int kCols = 32;
  const int clamped_end_row = std::min(lhs_layout_rows, dst_layout_cols);
  const int clamped_end_col = std::min(rhs_layout_rows, dst_layout_rows);
  const int outer_rows = (clamped_end_row + kRowsLeft - 1) / kRowsLeft;
  const int depth =
      std::min(lhs_layout_cols / kCols, rhs_layout_cols / kCols);
  int32_t* element_ptr = dst;

  for (int i = 0; i < outer_rows; ++i) {
    const uint8_t* lhs_row = lhs + i * kRowsLeft * lhs_layout_cols / 2;
    for (int j = 0; j < clamped_end_col; ++j) {
      const uint8_t* lhs_val = lhs_row;
      const int8_t* rhs_val = rhs + j * rhs_layout_cols;
      vint32m1_t accumulator0 = __riscv_vmv_v_x_i32m1(0, 1);
      vint32m1_t accumulator1 = __riscv_vmv_v_x_i32m1(0, 1);
      vint32m1_t accumulator2 = __riscv_vmv_v_x_i32m1(0, 1);
      vint32m1_t accumulator3 = __riscv_vmv_v_x_i32m1(0, 1);
      for (int k = 0; k < depth; ++k) {
        // The 32 rhs values of this block, split at the nibble boundary.
        const vint8m1_t rhs_high = __riscv_vle8_v_i8m1(rhs_val, 16);
        const vint8m1_t rhs_low = __riscv_vle8_v_i8m1(rhs_val + 16, 16);
        rhs_val += kCols;
        // One packed lhs row is 16 bytes: high nibbles are elements 0..15,
        // low nibbles are elements 16..31.
#define TFLITE_RVV_4BIT_ROW(ACC)                                          \
  {                                                                       \
    const vuint8m1_t packed = __riscv_vle8_v_u8m1(lhs_val, 16);           \
    lhs_val += kCols / 2;                                                 \
    ACC = __riscv_vwredsum_vs_i16m2_i32m1(                                \
        __riscv_vwmulsu_vv_i16m2(                                         \
            rhs_high, __riscv_vsrl_vx_u8m1(packed, 4, 16), 16),           \
        ACC, 16);                                                         \
    ACC = __riscv_vwredsum_vs_i16m2_i32m1(                                \
        __riscv_vwmulsu_vv_i16m2(                                         \
            rhs_low, __riscv_vand_vx_u8m1(packed, 15, 16), 16),           \
        ACC, 16);                                                         \
  }
        TFLITE_RVV_4BIT_ROW(accumulator0)
        TFLITE_RVV_4BIT_ROW(accumulator1)
        TFLITE_RVV_4BIT_ROW(accumulator2)
        TFLITE_RVV_4BIT_ROW(accumulator3)
#undef TFLITE_RVV_4BIT_ROW
      }
      *element_ptr++ = __riscv_vmv_x_s_i32m1_i32(accumulator0);
      *element_ptr++ = __riscv_vmv_x_s_i32m1_i32(accumulator1);
      *element_ptr++ = __riscv_vmv_x_s_i32m1_i32(accumulator2);
      *element_ptr++ = __riscv_vmv_x_s_i32m1_i32(accumulator3);
    }
  }
}

// optimized_4bit::Unpack<4, 1>.  The scalar loop accumulates
// `dst * scale * filter_scale` into output_ptr one element at a time; the
// multiplies here are in the same order and each output element is touched
// once per outer row, so no reassociation occurs.
inline void RvvUnpack4x1(float* output_ptr, const int32_t* dst, int batch_size,
                         int num_units, const float* scaling_factors,
                         const float* filter_scales, int dst_layout_rows,
                         int dst_layout_cols) {
  constexpr int kDepth = 4;
  const int outer_cols = dst_layout_cols / kDepth;
  const int32_t* dst_ptr = dst;
  int unit = 0;
  for (int outer_col = 0; outer_col < outer_cols; ++outer_col, unit += kDepth) {
    float* tmp_output_ptr = output_ptr + unit;
    const int len = num_units - unit < kDepth ? num_units - unit : kDepth;
    const float* scaling_factors_ptr = scaling_factors;
    for (int outer_row = 0; outer_row < dst_layout_rows; ++outer_row) {
      const float scale = *scaling_factors_ptr;
      const float* filter_scales_ptr = filter_scales + unit;
      int i = 0;
      while (i < len) {
        const size_t vl = __riscv_vsetvl_e32m1(static_cast<size_t>(len - i));
        const vfloat32m1_t product = __riscv_vfmul_vv_f32m1(
            __riscv_vfmul_vf_f32m1(
                __riscv_vfcvt_f_x_v_f32m1(
                    __riscv_vle32_v_i32m1(dst_ptr + i, vl), vl),
                scale, vl),
            __riscv_vle32_v_f32m1(filter_scales_ptr + i, vl), vl);
        __riscv_vse32_v_f32m1(
            tmp_output_ptr + i,
            __riscv_vfadd_vv_f32m1(
                __riscv_vle32_v_f32m1(tmp_output_ptr + i, vl), product, vl),
            vl);
        i += static_cast<int>(vl);
      }
      dst_ptr += kDepth;
      ++scaling_factors_ptr;
      tmp_output_ptr += num_units;
    }
  }
}

// optimized_4bit::AssignBiasAndComputeOffsets.
inline void RvvAssignBiasAndComputeOffsets(const int32_t* input_offsets,
                                           const float* batch_scales,
                                           const float* filter_scales,
                                           const float* bias_ptr,
                                           float* output_ptr, int output_depth,
                                           int batch_size) {
  for (int b = 0; b < batch_size; ++b) {
    const float value = *input_offsets++ * *batch_scales++;
    int i = 0;
    while (i < output_depth) {
      const size_t vl =
          __riscv_vsetvl_e32m8(static_cast<size_t>(output_depth - i));
      // With a bias the reference computes `(val * filter) + bias`, which the
      // compiler contracts into a single fused multiply-add; vfmacc is that
      // same operation.  Without a bias it is a plain multiply.
      vfloat32m8_t scaled;
      if (bias_ptr != nullptr) {
        scaled = __riscv_vfmacc_vf_f32m8(
            __riscv_vle32_v_f32m8(bias_ptr + i, vl), value,
            __riscv_vle32_v_f32m8(filter_scales + i, vl), vl);
      } else {
        scaled = __riscv_vfmul_vf_f32m8(
            __riscv_vle32_v_f32m8(filter_scales + i, vl), value, vl);
      }
      __riscv_vse32_v_f32m8(output_ptr + i, scaled, vl);
      i += static_cast<int>(vl);
    }
    output_ptr += output_depth;
  }
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_4bit
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_FULLY_CONNECTED_4BIT_H_
