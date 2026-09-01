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

#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_TENSOR_UTILS_IMPL_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_TENSOR_UTILS_IMPL_H_

#include <cstdint>

namespace tflite {
namespace tensor_utils {

#if defined(__riscv_vector)

void RvvMatrixBatchVectorMultiplyAccumulate(const float* matrix, int m_rows,
                                            int m_cols, const float* vector,
                                            int n_batch, float* result);

void RvvMatrixScalarMultiplyAccumulate(const int8_t* matrix, int32_t scalar,
                                       int32_t n_row, int32_t n_col,
                                       int32_t* output);

void RvvApplySigmoid(const int16_t* input, int32_t n_batch, int32_t n_input,
                     int16_t* output);

void RvvApplyTanh(int32_t integer_bits, const int16_t* input, int32_t n_batch,
                  int32_t n_input, int16_t* output);

void RvvCwiseMul(const int16_t* input_1, const int16_t* input_2, int n_batch,
                 int n_input, int shift, int16_t* output);

void RvvCwiseMul(const int16_t* input_1, const int16_t* input_2,
                 int32_t multiplier, int32_t shift, int32_t n_batch,
                 int32_t n_input, int32_t output_zp, int8_t* output);

void RvvCwiseAdd(const int16_t* input_1, const int16_t* input_2, int n_batch,
                 int n_input, int16_t* output);

void RvvCwiseClipping(float* vector, const int v_size,
                      const float clipping_value);
void RvvCwiseClipping(int16_t* vector, const int v_size,
                      const int16_t clipping_value);
void RvvCwiseClipping(int8_t* vector, const int v_size,
                      const int8_t clipping_value);

void RvvVectorBatchVectorCwiseProductAccumulate(const int16_t* vector,
                                                int v_size,
                                                const int16_t* batch_vector,
                                                int n_batch,
                                                int32_t multiplier, int shift,
                                                int16_t* result);

float RvvVectorVectorDotProduct(const float* vector1, const float* vector2,
                                int v_size);

void RvvSub1Vector(const float* vector, int v_size, float* result);
void RvvSub1Vector(const int16_t* vector, int v_size, int16_t* result);

bool RvvIsZeroVector(const float* vector, int v_size);
bool RvvIsZeroVector(const int8_t* vector, int v_size);

void RvvVectorScalarMultiply(const int8_t* vector, int v_size, float scale,
                             float* result);

void RvvSymmetricQuantizeFloats(const float* values, int size,
                                int8_t* quantized_values, float* min_value,
                                float* max_value, float* scaling_factor);
void RvvSymmetricQuantizeFloats(const float* values, int size,
                                int8_t* quantized_values, float min_value,
                                float max_value, float* scaling_factor);

void RvvReductionSumVector(const float* input_vector, float* output_vector,
                           int output_size, int reduction_size);
void RvvReductionSumVector(const int8_t* input_vector, int32_t* output_vector,
                           int output_size, int reduction_size);

void RvvMeanStddevNormalization(const float* __restrict__ input_vector,
                                float* __restrict__ output_vector, int v_size,
                                int n_batch);

#endif  // defined(__riscv_vector)

}  // namespace tensor_utils
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_TENSOR_UTILS_IMPL_H_
