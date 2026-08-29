/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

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
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_PORTABLE_TENSOR_UTILS_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_PORTABLE_TENSOR_UTILS_H_

#include <cmath>
#include <cstring>
#include <limits>

#include "tflite/kernels/internal/reference/portable_tensor_utils_impl.h"

#if defined(__riscv_vector)
#include "tflite/kernels/internal/common.h"
#include "tflite/kernels/internal/optimized/rvv_ops.h"
#endif

#if defined(_MSC_VER)
#define __restrict__ __restrict
#endif

namespace tflite {
namespace tensor_utils {

// Check if all entries of a vector are zero for float.
bool IsZeroVector(const float* vector, int v_size) {
#if defined(__riscv_vector)
  return optimized_ops::rvv::IsZeroFloat(v_size, vector);
#else
  return PortableIsZeroVector(vector, v_size);
#endif
}

// Check if all entries of a vector are zero for int8_t.
bool IsZeroVector(const int8_t* vector, int v_size) {
#if defined(__riscv_vector)
  return optimized_ops::rvv::IsZeroInt8(v_size, vector);
#else
  return PortableIsZeroVector(vector, v_size);
#endif
}

void SymmetricQuantizeFloats(const float* values, int size,
                             int8_t* quantized_values, float min_value,
                             float max_value, float* scaling_factor);

void SymmetricQuantizeFloats(const float* values, const int size,
                             int8_t* quantized_values, float* min, float* max,
                             float* scaling_factor) {
#if defined(__riscv_vector)
  optimized_ops::rvv::MinMaxFloat(size, values, false, min, max);
  SymmetricQuantizeFloats(values, size, quantized_values, *min, *max,
                          scaling_factor);
#else
  PortableSymmetricQuantizeFloats(values, size, quantized_values, min, max,
                                  scaling_factor);
#endif
}

void SymmetricQuantizeFloats(const float* values, const int size,
                             int8_t* quantized_values, float min_value,
                             float max_value, float* scaling_factor) {
#if defined(__riscv_vector)
  constexpr int32_t kScale = 127;
  const float range = std::max(std::abs(min_value), std::abs(max_value));
  if (range == 0.0f) {
    std::memset(quantized_values, 0, size * sizeof(int8_t));
    *scaling_factor = 1.0f;
    return;
  }
  *scaling_factor = range / kScale;
  optimized_ops::rvv::QuantizeInt8RoundAway(
      size, values, kScale / range, 0, -kScale, kScale, quantized_values);
#else
  PortableSymmetricQuantizeFloats(values, size, quantized_values, min_value,
                                  max_value, scaling_factor);
#endif
}

void AsymmetricQuantizeFloats(const float* values, const int size,
                              int8_t* quantized_values, float* scaling_factor,
                              int32_t* offset) {
#if defined(__riscv_vector)
  constexpr int32_t kMinScale = -128;
  constexpr int32_t kMaxScale = 127;
  float rmin;
  float rmax;
  optimized_ops::rvv::MinMaxFloat(size, values, true, &rmin, &rmax);
  if (rmin == rmax) {
    std::memset(quantized_values, 0, size * sizeof(int8_t));
    *scaling_factor = 1.0f;
    *offset = 0;
    return;
  }
  const double scale = (static_cast<double>(rmax) - rmin) /
                       (kMaxScale - kMinScale);
  const double zero_point_from_min = kMinScale - rmin / scale;
  const double zero_point_from_max = kMaxScale - rmax / scale;
  const double min_error = std::abs(static_cast<double>(kMinScale)) +
                           std::abs(rmin / scale);
  const double max_error = std::abs(static_cast<double>(kMaxScale)) +
                           std::abs(rmax / scale);
  const double zero_point =
      min_error < max_error ? zero_point_from_min : zero_point_from_max;
  if (zero_point <= kMinScale) {
    *offset = kMinScale;
  } else if (zero_point >= kMaxScale) {
    *offset = kMaxScale;
  } else {
    *offset = static_cast<int8_t>(std::round(zero_point));
  }
  *scaling_factor = static_cast<float>(scale);
  optimized_ops::rvv::QuantizeInt8RoundAway(
      size, values, 1.0f / *scaling_factor, *offset, kMinScale, kMaxScale,
      quantized_values);
#else
  PortableAsymmetricQuantizeFloats(values, size, quantized_values,
                                   scaling_factor, offset);
#endif
}

void MatrixBatchVectorMultiplyAccumulate(const float* matrix, int m_rows,
                                         int m_cols, const float* vector,
                                         int n_batch, float* result) {
#if defined(__riscv_vector)
  for (int batch = 0; batch < n_batch; ++batch) {
    for (int row = 0; row < m_rows; ++row) {
      result[batch * m_rows + row] += optimized_ops::rvv::DotProductFloat(
          m_cols, matrix + row * m_cols, vector + batch * m_cols);
    }
  }
#else
  PortableMatrixBatchVectorMultiplyAccumulate(matrix, m_rows, m_cols, vector,
                                              n_batch, result);
#endif
}

void MatrixBatchVectorMultiplyAccumulate(const int8_t* __restrict__ matrix,
                                         const int m_rows, const int m_cols,
                                         const int8_t* __restrict__ vector,
                                         const float* scaling_factors,
                                         int n_batch,
                                         float* __restrict__ result) {
#if defined(__riscv_vector)
  for (int batch = 0; batch < n_batch; ++batch) {
    for (int row = 0; row < m_rows; ++row) {
      const int32_t dot_product = optimized_ops::rvv::DotProductInt8(
          m_cols, matrix + row * m_cols, vector + batch * m_cols);
      result[batch * m_rows + row] += dot_product * scaling_factors[batch];
    }
  }
#else
  PortableMatrixBatchVectorMultiplyAccumulate(matrix, m_rows, m_cols, vector,
                                              scaling_factors, n_batch, result);
#endif
}

void MatrixBatchVectorMultiplyAccumulate(
    const int8_t* __restrict__ matrix, const int m_rows, const int m_cols,
    const int8_t* __restrict__ vectors, const float* scaling_factors,
    int n_batch, float* __restrict__ result, const float* per_channel_scale,
    const int32_t* input_offset, int32_t* scratch, int32_t* row_sums,
    bool* compute_row_sums, CpuBackendContext* context) {
#if defined(__riscv_vector)
  if (input_offset == nullptr) {
    MatrixBatchVectorMultiplyAccumulate(matrix, m_rows, m_cols, vectors,
                                        scaling_factors, n_batch, result);
    return;
  }
  if (compute_row_sums == nullptr || *compute_row_sums) {
    for (int row = 0; row < m_rows; ++row) {
      row_sums[row] =
          optimized_ops::rvv::SumInt8(m_cols, matrix + row * m_cols);
    }
    if (compute_row_sums != nullptr) {
      *compute_row_sums = false;
    }
  }
  for (int batch = 0; batch < n_batch; ++batch) {
    for (int row = 0; row < m_rows; ++row) {
      int32_t dot_product = optimized_ops::rvv::DotProductInt8(
          m_cols, matrix + row * m_cols, vectors + batch * m_cols);
      dot_product -= row_sums[row] * input_offset[batch];
      float scale = scaling_factors[batch];
      if (per_channel_scale != nullptr) {
        scale *= per_channel_scale[row];
      }
      result[batch * m_rows + row] += dot_product * scale;
    }
  }
#else
  PortableMatrixBatchVectorMultiplyAccumulate(
      matrix, m_rows, m_cols, vectors, scaling_factors, n_batch, result,
      per_channel_scale, input_offset, scratch, row_sums, compute_row_sums,
      context);
#endif
}

void MatrixBatchVectorMultiplyAccumulate(const int8_t* __restrict__ matrix,
                                         const int m_rows, const int m_cols,
                                         const int8_t* __restrict__ vector,
                                         const float* scaling_factors,
                                         int n_batch, int32_t* scratch,
                                         float* __restrict__ result,
                                         CpuBackendContext* context) {
#if defined(__riscv_vector)
  MatrixBatchVectorMultiplyAccumulate(matrix, m_rows, m_cols, vector,
                                      scaling_factors, n_batch, result);
#else
  PortableMatrixBatchVectorMultiplyAccumulate(matrix, m_rows, m_cols, vector,
                                              scaling_factors, n_batch, result);
#endif
}

void SparseMatrixBatchVectorMultiplyAccumulate1x4(
    const float* __restrict__ matrix, const int32_t* __restrict__ segments,
    const int32_t* __restrict__ indices, int m_rows, int m_cols,
    const float* __restrict__ vector, int n_batch, float* __restrict__ result) {
#if defined(__riscv_vector)
  constexpr int kBlockSize = 4;
  for (int batch = 0; batch < n_batch; ++batch) {
    const float* matrix_ptr = matrix;
    for (int row = 0; row < m_rows; ++row) {
      float dot_product = 0.0f;
      for (int i = segments[row]; i < segments[row + 1]; ++i) {
        const float* vector_block =
            vector + batch * m_cols + indices[i] * kBlockSize;
        dot_product += optimized_ops::rvv::DotProductFloat(
            kBlockSize, matrix_ptr, vector_block);
        matrix_ptr += kBlockSize;
      }
      result[batch * m_rows + row] += dot_product;
    }
  }
#else
  PortableSparseMatrixBatchVectorMultiplyAccumulate1x4(
      matrix, segments, indices, m_rows, m_cols, vector, n_batch, result);
#endif
}

void SparseMatrixBatchVectorMultiplyAccumulate(
    const float* __restrict__ matrix, const uint8_t* __restrict__ ledger,
    int m_rows, int m_cols, const float* __restrict__ vector, int n_batch,
    float* __restrict__ result) {
#if defined(__riscv_vector)
  constexpr int kBlockSize = 16;
  for (int batch = 0; batch < n_batch; ++batch) {
    const float* matrix_ptr = matrix;
    const uint8_t* ledger_ptr = ledger;
    for (int row = 0; row < m_rows; ++row) {
      float dot_product = 0.0f;
      const int block_count = *ledger_ptr++;
      for (int block = 0; block < block_count; ++block) {
        const float* vector_block =
            vector + batch * m_cols + *ledger_ptr++ * kBlockSize;
        dot_product += optimized_ops::rvv::DotProductFloat(
            kBlockSize, matrix_ptr, vector_block);
        matrix_ptr += kBlockSize;
      }
      result[batch * m_rows + row] += dot_product;
    }
  }
#else
  PortableSparseMatrixBatchVectorMultiplyAccumulate(
      matrix, ledger, m_rows, m_cols, vector, n_batch, result);
#endif
}

void SparseMatrixBatchVectorMultiplyAccumulate1x16(
    const int8_t* __restrict__ matrix, const int32_t* __restrict__ segments,
    const int32_t* __restrict__ indices, int m_rows, int m_cols,
    const int8_t* __restrict__ vector, const int32_t* __restrict__ bias_vector,
    int n_batch, const int32_t input_offset, const int32_t output_multiplier,
    const int32_t output_shift, const int32_t* per_channel_scale,
    const int32_t* per_channel_shift, const int32_t output_offset,
    const int32_t output_activation_min, const int32_t output_activation_max,

    int8_t* __restrict__ result) {
#if defined(__riscv_vector)
  constexpr int kBlockSize = 16;
  for (int batch = 0; batch < n_batch; ++batch) {
    const int8_t* matrix_ptr = matrix;
    for (int row = 0; row < m_rows; ++row) {
      int32_t dot_product = 0;
      int32_t row_sum = 0;
      for (int i = segments[row]; i < segments[row + 1]; ++i) {
        const int8_t* vector_block =
            vector + batch * m_cols + indices[i] * kBlockSize;
        dot_product += optimized_ops::rvv::DotProductInt8(
            kBlockSize, matrix_ptr, vector_block);
        row_sum += optimized_ops::rvv::SumInt8(kBlockSize, matrix_ptr);
        matrix_ptr += kBlockSize;
      }
      const int32_t bias = bias_vector != nullptr ? bias_vector[row] : 0;
      dot_product += bias + input_offset * row_sum;
      dot_product = MultiplyByQuantizedMultiplier(
          dot_product,
          per_channel_scale != nullptr ? per_channel_scale[row]
                                       : output_multiplier,
          per_channel_shift != nullptr ? per_channel_shift[row]
                                       : output_shift);
      dot_product += output_offset;
      result[batch * m_rows + row] =
          static_cast<int8_t>(ActivationFunctionWithMinMax(
              dot_product, output_activation_min, output_activation_max));
    }
  }
#else
  PortableSparseMatrixBatchVectorMultiplyAccumulate1x16(
      matrix, segments, indices, m_rows, m_cols, vector, bias_vector, n_batch,
      input_offset, output_multiplier, output_shift, per_channel_scale,
      per_channel_shift, output_offset, output_activation_min,
      output_activation_max, result);
#endif
}

void SparseMatrixBatchVectorMultiplyAccumulate(
    const int8_t* __restrict__ matrix, const uint8_t* ledger, const int m_rows,
    const int m_cols, const int8_t* __restrict__ vectors,
    const float* scaling_factors, int n_batch, float* __restrict__ result,
    const float* per_channel_scale) {
#if defined(__riscv_vector)
  constexpr int kBlockSize = 16;
  for (int batch = 0; batch < n_batch; ++batch) {
    const int8_t* matrix_ptr = matrix;
    const uint8_t* ledger_ptr = ledger;
    for (int row = 0; row < m_rows; ++row) {
      int32_t dot_product = 0;
      const int block_count = *ledger_ptr++;
      for (int block = 0; block < block_count; ++block) {
        const int8_t* vector_block =
            vectors + batch * m_cols + *ledger_ptr++ * kBlockSize;
        dot_product += optimized_ops::rvv::DotProductInt8(
            kBlockSize, matrix_ptr, vector_block);
        matrix_ptr += kBlockSize;
      }
      float scale = scaling_factors[batch];
      if (per_channel_scale != nullptr) {
        scale *= per_channel_scale[row];
      }
      result[batch * m_rows + row] += dot_product * scale;
    }
  }
#else
  PortableSparseMatrixBatchVectorMultiplyAccumulate(
      matrix, ledger, m_rows, m_cols, vectors, scaling_factors, n_batch, result,
      per_channel_scale);
#endif
}

void MatrixBatchVectorMultiplyAccumulate(
    const int8_t* input, const int32_t* bias,
    const int8_t* input_to_gate_weights, int32_t multiplier, int32_t shift,
    int32_t n_batch, int32_t n_input, int32_t n_output, int32_t output_zp,
    int32_t* scratch, int16_t* output, CpuBackendContext* context) {
#if defined(__riscv_vector)
  for (int batch = 0; batch < n_batch; ++batch) {
    for (int row = 0; row < n_output; ++row) {
      int32_t value = bias[row] + optimized_ops::rvv::DotProductInt8(
                                      n_input, input + batch * n_input,
                                      input_to_gate_weights + row * n_input);
      value = MultiplyByQuantizedMultiplier(value, multiplier, shift);
      value += output_zp + output[batch * n_output + row];
      value = std::min<int32_t>(std::numeric_limits<int16_t>::max(),
                                std::max<int32_t>(
                                    std::numeric_limits<int16_t>::min(),
                                    value));
      output[batch * n_output + row] = static_cast<int16_t>(value);
    }
  }
#else
  PortableMatrixBatchVectorMultiplyAccumulate(
      input, bias, input_to_gate_weights, multiplier, shift, n_batch, n_input,
      n_output, output_zp, scratch, output, context);
#endif
}

void MatrixBatchVectorMultiplyAccumulate(
    const int8_t* input, const int32_t* bias,
    const int8_t* input_to_gate_weights, int32_t multiplier, int32_t shift,
    int32_t n_batch, int32_t n_input, int32_t n_output, int32_t output_zp,
    int32_t* scratch, int8_t* output, CpuBackendContext* context) {
#if defined(__riscv_vector)
  for (int batch = 0; batch < n_batch; ++batch) {
    for (int row = 0; row < n_output; ++row) {
      int32_t value = bias[row] + optimized_ops::rvv::DotProductInt8(
                                      n_input, input + batch * n_input,
                                      input_to_gate_weights + row * n_input);
      value = MultiplyByQuantizedMultiplier(value, multiplier, shift);
      value += output_zp + output[batch * n_output + row];
      value = std::min<int32_t>(std::numeric_limits<int8_t>::max(),
                                std::max<int32_t>(
                                    std::numeric_limits<int8_t>::min(), value));
      output[batch * n_output + row] = static_cast<int8_t>(value);
    }
  }
#else
  PortableMatrixBatchVectorMultiplyAccumulate(
      input, bias, input_to_gate_weights, multiplier, shift, n_batch, n_input,
      n_output, output_zp, scratch, output, context);
#endif
}

void MatrixScalarMultiplyAccumulate(const int8_t* matrix, int32_t scalar,
                                    int32_t n_row, int32_t n_col,
                                    int32_t* output) {
#if defined(__riscv_vector)
  for (int row = 0; row < n_row; ++row) {
    output[row] += optimized_ops::rvv::SumInt8(n_col, matrix + row * n_col) *
                   scalar;
  }
#else
  PortableMatrixScalarMultiplyAccumulate(matrix, scalar, n_row, n_col, output);
#endif
}

void MatrixBatchVectorMultiply(const int8_t* input, int32_t input_zeropoint,
                               const int8_t* input_to_gate_weights,
                               int32_t input_to_gate_effective_scale_a,
                               int32_t input_to_gate_effective_scale_b,
                               int32_t n_batch, int32_t n_input, int32_t n_cell,
                               int8_t* gate_output, int8_t gate_output_zp) {
  PortableMatrixBatchVectorMultiply(
      input, input_zeropoint, input_to_gate_weights,
      input_to_gate_effective_scale_a, input_to_gate_effective_scale_b, n_batch,
      n_input, n_cell, gate_output, gate_output_zp);
}

void MatrixBatchVectorMultiply(const int16_t* hidden,
                               const int8_t* hidden_to_output_weights,
                               int32_t proj_effective_scale_a,
                               int32_t proj_effective_scale_b,
                               const int32_t* gate_bias, int32_t n_batch,
                               int32_t n_hidden, int32_t n_output,
                               int32_t output_zp, int8_t* proj_output) {
  PortableMatrixBatchVectorMultiply(hidden, hidden_to_output_weights,
                                    proj_effective_scale_a,
                                    proj_effective_scale_b, gate_bias, n_batch,
                                    n_hidden, n_output, output_zp, proj_output);
}

void ApplyLayerNorm(const int16_t* input, const int16_t* layer_norm_weights,
                    const int32_t* bias, int32_t layer_norm_scale_a,
                    int32_t layer_norm_scale_b, int32_t variance_limit,
                    int n_batch, int n_input, int16_t* output) {
#if defined(__riscv_vector)
  constexpr int32_t kTwoToPower20 = 1 << 20;
  for (int batch = 0; batch < n_batch; ++batch) {
    int64_t sum;
    int64_t sum_square;
    optimized_ops::rvv::SumAndSquareInt16(
        n_input, input + batch * n_input, &sum, &sum_square);
    const int32_t mean =
        static_cast<int32_t>(sum * 1024 / n_input);
    const int32_t variance_factor = kTwoToPower20 / n_input;
    const int64_t variance =
        sum_square * variance_factor - static_cast<int64_t>(mean) * mean;
    int32_t scaled_variance =
        static_cast<int32_t>(variance / kTwoToPower20);
    if (scaled_variance < 1) {
      scaled_variance = variance_limit;
    }
    int32_t inverse_stddev_multiplier;
    int inverse_stddev_shift;
    GetInvSqrtQuantizedMultiplierExp(scaled_variance, /*reverse_shift=*/-1,
                                     &inverse_stddev_multiplier,
                                     &inverse_stddev_shift);
    for (int j = 0; j < n_input; ++j) {
      const int index = batch * n_input + j;
      const int32_t shifted = 1024 * static_cast<int32_t>(input[index]) - mean;
      const int32_t rescaled = MultiplyByQuantizedMultiplier(
          shifted, inverse_stddev_multiplier, inverse_stddev_shift);
      const int64_t weighted =
          static_cast<int64_t>(rescaled) * layer_norm_weights[j] + bias[j];
      const int32_t rounded = static_cast<int32_t>(
          (weighted > 0 ? weighted + 512 : weighted - 512) / 1024);
      int32_t value = MultiplyByQuantizedMultiplier(
          rounded, layer_norm_scale_a, layer_norm_scale_b + 12);
      value = std::min(
          std::max(static_cast<int32_t>(
                       std::numeric_limits<int16_t>::min()),
                   value),
          static_cast<int32_t>(std::numeric_limits<int16_t>::max()));
      output[index] = static_cast<int16_t>(value);
    }
  }
#else
  PortableApplyLayerNorm(input, layer_norm_weights, bias, layer_norm_scale_a,
                         layer_norm_scale_b, variance_limit, n_batch, n_input,
                         output);
#endif
}

void ApplyLayerNormFloat(const int16_t* input,
                         const int16_t* layer_norm_weights,
                         int32_t layer_norm_scale_a, int32_t layer_norm_scale_b,
                         const int32_t* bias, int n_batch, int n_input,
                         int16_t* output) {
  PortableApplyLayerNormFloat(input, layer_norm_weights, layer_norm_scale_a,
                              layer_norm_scale_b, bias, n_batch, n_input,
                              output);
}

void ApplySigmoid(const int16_t* input, int32_t n_batch, int32_t n_input,
                  int16_t* output) {
  PortableApplySigmoid(input, n_batch, n_input, output);
}

void ApplySigmoidFloat(const int16_t* input, int32_t n_batch, int32_t n_input,
                       int16_t* output) {
  PortableApplySigmoidFloat(input, n_batch, n_input, output);
}

void ApplyTanh(int32_t integer_bits, const int16_t* input, int32_t n_batch,
               int32_t n_input, int16_t* output) {
  PortableApplyTanh(integer_bits, input, n_batch, n_input, output);
}

void ApplyTanhFloat(const int16_t* input, int32_t n_batch, int32_t n_input,
                    int32_t integer_bits, int16_t* output) {
  PortableApplyTanhFloat(input, n_batch, n_input, integer_bits, output);
}

void CwiseMul(const int16_t* input_1, const int16_t* input_2, int n_batch,
              int n_input, int shift, int16_t* output) {
#if defined(__riscv_vector)
  optimized_ops::rvv::MultiplyInt16RoundingDivideByPOT(
      static_cast<size_t>(n_batch) * n_input, input_1, input_2, shift, output);
#else
  PortableCwiseMul(input_1, input_2, n_batch, n_input, shift, output);
#endif
}

void CwiseMul(const int16_t* input_1, const int16_t* input_2,
              int32_t multiplier, int32_t shift, int32_t n_batch,
              int32_t n_input, int32_t output_zp, int8_t* output) {
#if defined(__riscv_vector)
  optimized_ops::rvv::MultiplyInt16ToInt8(
      static_cast<size_t>(n_batch) * n_input, input_1, input_2, multiplier,
      shift, output_zp, output);
#else
  PortableCwiseMul(input_1, input_2, multiplier, shift, n_batch, n_input,
                   output_zp, output);
#endif
}

void CwiseAdd(const int16_t* input_1, const int16_t* input_2, int n_batch,
              int n_input, int16_t* output) {
#if defined(__riscv_vector)
  optimized_ops::rvv::AddSaturatingInt16(
      static_cast<size_t>(n_batch) * n_input, input_1, input_2, output);
#else
  PortableCwiseAdd(input_1, input_2, n_batch, n_input, output);
#endif
}

void CwiseClipping(float* vector, const int v_size,
                   const float clipping_value) {
#if defined(__riscv_vector)
  optimized_ops::rvv::ClampFloatInPlace(v_size, clipping_value, vector);
#else
  PortableCwiseClipping(vector, v_size, clipping_value);
#endif
}

void CwiseClipping(int16_t* vector, const int v_size,
                   const int16_t clipping_value) {
#if defined(__riscv_vector)
  optimized_ops::rvv::ClampInt16InPlace(v_size, clipping_value, vector);
#else
  PortableCwiseClipping(vector, v_size, clipping_value);
#endif
}

void CwiseClipping(int8_t* vector, const int v_size,
                   const int8_t clipping_value) {
#if defined(__riscv_vector)
  optimized_ops::rvv::ClampInt8(v_size, vector, -clipping_value,
                                clipping_value, vector);
#else
  PortableCwiseClipping(vector, v_size, clipping_value);
#endif
}

void VectorBatchVectorCwiseProductAccumulate(const int16_t* vector, int v_size,
                                             const int16_t* batch_vector,
                                             int n_batch, int32_t multiplier,
                                             int shift, int16_t* result) {
#if defined(__riscv_vector)
  for (int batch = 0; batch < n_batch; ++batch) {
    optimized_ops::rvv::MultiplyAccumulateInt16(
        v_size, vector, batch_vector + batch * v_size, multiplier, shift,
        result + batch * v_size);
  }
#else
  PortableVectorBatchVectorCwiseProductAccumulate(
      vector, v_size, batch_vector, n_batch, multiplier, shift, result);
#endif
}

float VectorVectorDotProduct(const float* vector1, const float* vector2,
                             int v_size) {
#if defined(__riscv_vector)
  return optimized_ops::rvv::DotProductFloat(v_size, vector1, vector2);
#else
  return PortableVectorVectorDotProduct(vector1, vector2, v_size);
#endif
}

void BatchVectorBatchVectorDotProduct(const int16_t* vector1,
                                      const int16_t* vector2, int v_size,
                                      int n_batch, int32_t* result) {
  PortableBatchVectorBatchVectorDotProduct(vector1, vector2, v_size, n_batch,
                                           result);
}

void Sub1Vector(const float* vector, int v_size, float* result) {
#if defined(__riscv_vector)
  optimized_ops::rvv::SubFromOneFloat(v_size, vector, result);
#else
  PortableSub1Vector(vector, v_size, result);
#endif
}

void Sub1Vector(const int16_t* vector, int v_size, int16_t* result) {
#if defined(__riscv_vector)
  optimized_ops::rvv::SubFromOneInt16(v_size, vector, result);
#else
  PortableSub1Vector(vector, v_size, result);
#endif
}

// Multiply all elements of vector with a scalar.
void VectorScalarMultiply(const int8_t* vector, int v_size, float scale,
                          float* result) {
#if defined(__riscv_vector)
  optimized_ops::rvv::ScaleInt8ToFloat(v_size, vector, scale, result);
#else
  PortableVectorScalarMultiply(vector, v_size, scale, result);
#endif
}

void ReductionSumVector(const float* input_vector, float* output_vector,
                        int output_size, int reduction_size) {
#if defined(__riscv_vector)
  for (int output = 0; output < output_size; ++output) {
    output_vector[output] = optimized_ops::rvv::SumFloat(
        reduction_size, input_vector + output * reduction_size);
  }
#else
  PortableReductionSumVector(input_vector, output_vector, output_size,
                             reduction_size);
#endif
}

void ReductionSumVector(const int32_t* input_vector, int32_t* output_vector,
                        int output_size, int reduction_size) {
  PortableReductionSumVector(input_vector, output_vector, output_size,
                             reduction_size);
}

void ReductionSumVector(const int8_t* input_vector, int32_t* output_vector,
                        int output_size, int reduction_size) {
#if defined(__riscv_vector)
  for (int output = 0; output < output_size; ++output) {
    output_vector[output] = optimized_ops::rvv::SumInt8(
        reduction_size, input_vector + output * reduction_size);
  }
#else
  PortableReductionSumVector(input_vector, output_vector, output_size,
                             reduction_size);
#endif
}

void MeanStddevNormalization(const float* input_vector, float* output_vector,
                             int v_size, int n_batch) {
#if defined(__riscv_vector)
  constexpr float kNormalizationConstant = 1e-8f;
  for (int batch = 0; batch < n_batch; ++batch) {
    const float mean =
        optimized_ops::rvv::SumFloat(v_size, input_vector) / v_size;
    const float variance = optimized_ops::rvv::SumSquaredDifferenceFloat(
                               v_size, input_vector, mean) /
                           v_size;
    const float inverse_stddev =
        1.0f / std::sqrt(variance + kNormalizationConstant);
    optimized_ops::rvv::NormalizeFloat(v_size, input_vector, mean,
                                       inverse_stddev, output_vector);
    input_vector += v_size;
    output_vector += v_size;
  }
#else
  PortableMeanStddevNormalization(input_vector, output_vector, v_size, n_batch);
#endif
}

void TwoGateSaturatingAdd(const int8_t* input, int8_t input_zp,
                          const int8_t* recurrent, int8_t recurrent_zp,
                          int32_t input_effective_scale_a,
                          int32_t input_effective_scale_b,
                          int32_t recurrent_effective_scale_a,
                          int32_t recurrent_effective_scale_b, int32_t n_batch,
                          int32_t n_cell, int16_t* output) {
  PortableTwoGateSaturatingAdd(
      input, input_zp, recurrent, recurrent_zp, input_effective_scale_a,
      input_effective_scale_b, recurrent_effective_scale_a,
      recurrent_effective_scale_b, n_batch, n_cell, output);
}

}  // namespace tensor_utils
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_PORTABLE_TENSOR_UTILS_H_
