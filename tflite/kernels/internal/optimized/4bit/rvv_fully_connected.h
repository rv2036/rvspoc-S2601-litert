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

#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_4BIT_RVV_FULLY_CONNECTED_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_4BIT_RVV_FULLY_CONNECTED_H_

#if defined(__riscv_vector)

#include <algorithm>
#include <cstdint>

#include "tflite/kernels/internal/optimized/4bit/fully_connected_reference_impl.h"
#include "tflite/kernels/internal/optimized/rvv_ops.h"

namespace tflite {
namespace optimized_4bit {

inline int GetMaxSupportedRows() { return 1; }

inline void PackInner(const int8_t* src, uint8_t* box, int src_rows,
                      int src_cols, int outer_row, int outer_col,
                      int outer_rows, int outer_cols, int inner_rows,
                      int inner_cols) {
  ReferencePackInner(src, box, src_rows, src_cols, outer_row, outer_col,
                     outer_rows, outer_cols, inner_rows, inner_cols);
}

inline void Prepack(uint8_t* dest, const int8_t* tensor, int layout_rows,
                    int layout_cols, int src_rows, int src_cols, int width,
                    int depth) {
  ReferencePrepack(dest, tensor, layout_rows, layout_cols, src_rows, src_cols,
                   width, depth);
}

inline void BatchQuantizeFloats4Bit(const float* float_data_ptr, int n_batch,
                                    int n_data, int8_t* quantized_data_ptr,
                                    float* scaling_factors, int width,
                                    int depth, int32_t* input_offsets) {
  ReferenceBatchQuantizeFloats4Bit(float_data_ptr, n_batch, n_data,
                                   quantized_data_ptr, scaling_factors, width,
                                   depth, input_offsets);
}

inline void AssignBiasAndComputeOffsets(const int32_t* input_offsets,
                                        const float* batch_scales,
                                        float* filter_scales,
                                        const float* bias_ptr,
                                        float* output_ptr, int output_depth,
                                        int batch_size) {
  for (int batch = 0; batch < batch_size; ++batch) {
    const float scale = input_offsets[batch] * batch_scales[batch];
    if (bias_ptr != nullptr) {
      optimized_ops::rvv::CopyFloat(output_depth, bias_ptr, output_ptr);
      optimized_ops::rvv::MulAddScalarFloat(
          output_depth, filter_scales, scale, output_ptr);
    } else {
      optimized_ops::rvv::MulScalarFloat(output_depth, scale, filter_scales,
                                          output_ptr);
    }
    output_ptr += output_depth;
  }
}

template <int Depth, int Width>
void Unpack(float* output_ptr, const int32_t* dst, int batch_size,
            int num_units, const float* scaling_factors,
            const float* filter_scales, int dst_layout_rows,
            int dst_layout_cols) {
  ReferenceUnpack<Depth, Width>(output_ptr, dst, batch_size, num_units,
                                scaling_factors, filter_scales,
                                dst_layout_rows, dst_layout_cols);
}

template <int RowsLeft, int RowsRight, int Cols>
void RunKernel(const uint8_t* lhs, const int8_t* rhs, int32_t* dst,
               int lhs_layout_rows, int lhs_layout_cols, int rhs_layout_rows,
               int rhs_layout_cols, int dst_layout_rows,
               int dst_layout_cols) {
  ReferenceRunKernel<RowsLeft, RowsRight, Cols>(
      lhs, rhs, dst, lhs_layout_rows, lhs_layout_cols, rhs_layout_rows,
      rhs_layout_cols, dst_layout_rows, dst_layout_cols);
}

template <>
inline void Unpack<4, 1>(float* output_ptr, const int32_t* dst,
                         int batch_size, int num_units,
                         const float* scaling_factors,
                         const float* filter_scales, int dst_layout_rows,
                         int dst_layout_cols) {
  (void)batch_size;
  const int outer_rows = dst_layout_rows;
  const int outer_cols = dst_layout_cols / 4;
  const int32_t* packed = dst;
  for (int outer_col = 0; outer_col < outer_cols; ++outer_col) {
    const int unit = outer_col * 4;
    const int length = std::min(num_units - unit, 4);
    float* output = output_ptr + unit;
    for (int outer_row = 0; outer_row < outer_rows; ++outer_row) {
      optimized_ops::rvv::MulAddScaledInt32ToFloat(
          length, packed, filter_scales + unit, scaling_factors[outer_row],
          output);
      packed += 4;
      output += num_units;
    }
  }
}

template <>
inline void RunKernel<4, 1, 32>(
    const uint8_t* lhs, const int8_t* rhs, int32_t* dst, int lhs_layout_rows,
    int lhs_layout_cols, int rhs_layout_rows, int rhs_layout_cols,
    int dst_layout_rows, int dst_layout_cols) {
  const int output_rows = std::min(lhs_layout_rows, dst_layout_cols);
  const int output_cols = std::min(rhs_layout_rows, dst_layout_rows);
  const int outer_rows = (output_rows + 3) / 4;
  const int depth = std::min(lhs_layout_cols, rhs_layout_cols) / 32;
  int32_t* output = dst;
  for (int row_block = 0; row_block < outer_rows; ++row_block) {
    const uint8_t* lhs_block = lhs + row_block * 4 * lhs_layout_cols / 2;
    for (int col = 0; col < output_cols; ++col) {
      int32_t accumulators[4] = {};
      const uint8_t* packed_weights = lhs_block;
      const int8_t* input = rhs + col * rhs_layout_cols;
      for (int depth_block = 0; depth_block < depth; ++depth_block) {
        for (int row = 0; row < 4; ++row) {
          accumulators[row] += optimized_ops::rvv::DotProductPacked4Bit(
              16, packed_weights + row * 16, input);
        }
        packed_weights += 4 * 16;
        input += 32;
      }
      for (int row = 0; row < 4; ++row) {
        *output++ = accumulators[row];
      }
    }
  }
}

inline void RunAndUnpack(int rhs_width, const uint8_t* lhs, const int8_t* rhs,
                         int32_t* dst, int output_depth, int batch_size,
                         int lhs_layout_rows, int lhs_layout_cols,
                         int rhs_layout_rows, int rhs_layout_cols,
                         int dst_layout_rows, int dst_layout_cols,
                         float* output_ptr, const float* scaling_factors,
                         const float* filter_scales) {
  (void)rhs_width;
  RunKernel<4, 1, 32>(lhs, rhs, dst, lhs_layout_rows, lhs_layout_cols,
                      rhs_layout_rows, rhs_layout_cols, dst_layout_rows,
                      dst_layout_cols);
  Unpack<4, 1>(output_ptr, dst, batch_size, output_depth, scaling_factors,
               filter_scales, dst_layout_rows, dst_layout_cols);
}

}  // namespace optimized_4bit
}  // namespace tflite

#endif  // defined(__riscv_vector)

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_4BIT_RVV_FULLY_CONNECTED_H_
