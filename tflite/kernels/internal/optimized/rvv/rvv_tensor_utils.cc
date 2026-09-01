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

#include "tflite/kernels/internal/optimized/rvv/rvv_tensor_utils_impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "tflite/kernels/internal/common.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_fixedpoint.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>

namespace tflite {
namespace tensor_utils {

namespace {
namespace rvv = optimized_ops::rvv;

// Sum of vector1[i] * vector2[i], accumulated in element order.
//
// Float reductions cannot be both vectorized and bit-identical to the portable
// loop: that loop is a sequential chain which GCC contracts into fmadd, and
// vectorizing a reduction necessarily reassociates it.  Neon's implementation
// of these same functions reassociates too, so this matches the accuracy
// posture of the kernel being ported rather than falling short of it.  The
// reduction below is nevertheless the *ordered* one (vfredosum), which keeps
// the result deterministic and independent of VLEN -- a tree reduction would
// give different answers on different hardware.
inline float OrderedDotProduct(const float* vector1, const float* vector2,
                               int v_size) {
  vfloat32m1_t accumulator = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  int i = 0;
  while (i < v_size) {
    const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(v_size - i));
    accumulator = __riscv_vfredosum_vs_f32m4_f32m1(
        __riscv_vfmul_vv_f32m4(__riscv_vle32_v_f32m4(vector1 + i, vl),
                               __riscv_vle32_v_f32m4(vector2 + i, vl), vl),
        accumulator, vl);
    i += static_cast<int>(vl);
  }
  return __riscv_vfmv_f_s_f32m1_f32(accumulator);
}

inline float OrderedSum(const float* vector, int v_size) {
  vfloat32m1_t accumulator = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  int i = 0;
  while (i < v_size) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(v_size - i));
    accumulator = __riscv_vfredosum_vs_f32m8_f32m1(
        __riscv_vle32_v_f32m8(vector + i, vl), accumulator, vl);
    i += static_cast<int>(vl);
  }
  return __riscv_vfmv_f_s_f32m1_f32(accumulator);
}

}  // namespace

void RvvMatrixBatchVectorMultiplyAccumulate(const float* matrix, int m_rows,
                                            int m_cols, const float* vector,
                                            int n_batch, float* result) {
  float* result_in_batch = result;
  for (int b = 0; b < n_batch; b++) {
    const float* matrix_ptr = matrix;
    const float* vector_in_batch = vector + b * m_cols;
    for (int r = 0; r < m_rows; r++) {
      *result_in_batch += OrderedDotProduct(matrix_ptr, vector_in_batch,
                                            m_cols);
      matrix_ptr += m_cols;
      ++result_in_batch;
    }
  }
}

void RvvMatrixScalarMultiplyAccumulate(const int8_t* matrix, int32_t scalar,
                                       int32_t n_row, int32_t n_col,
                                       int32_t* output) {
  for (int i = 0; i < n_row; ++i) {
    vint32m1_t accumulator = __riscv_vmv_v_x_i32m1(0, 1);
    int j = 0;
    while (j < n_col) {
      const size_t vl = __riscv_vsetvl_e8m2(static_cast<size_t>(n_col - j));
      accumulator = __riscv_vwredsum_vs_i16m4_i32m1(
          __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(matrix + j, vl), vl),
          accumulator, vl);
      j += static_cast<int>(vl);
    }
    output[i] += __riscv_vmv_x_s_i32m1_i32(accumulator) * scalar;
    matrix += n_col;
  }
}

void RvvApplySigmoid(const int16_t* input, int32_t n_batch, int32_t n_input,
                     int16_t* output) {
  const int size = n_batch * n_input;
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(size - i));
    __riscv_vse16_v_i16m1(
        output + i,
        rvv::Logistic<3>(__riscv_vle16_v_i16m1(input + i, vl), vl), vl);
    i += static_cast<int>(vl);
  }
}

namespace {

template <int kIntegerBits>
void ApplyTanhImpl(const int16_t* input, int size, int16_t* output) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(size - i));
    __riscv_vse16_v_i16m1(
        output + i,
        rvv::Tanh<kIntegerBits>(__riscv_vle16_v_i16m1(input + i, vl), vl), vl);
    i += static_cast<int>(vl);
  }
}

}  // namespace

void RvvApplyTanh(int32_t integer_bits, const int16_t* input, int32_t n_batch,
                  int32_t n_input, int16_t* output) {
  const int size = n_batch * n_input;
  switch (integer_bits) {
    case 0: ApplyTanhImpl<0>(input, size, output); break;
    case 1: ApplyTanhImpl<1>(input, size, output); break;
    case 2: ApplyTanhImpl<2>(input, size, output); break;
    case 3: ApplyTanhImpl<3>(input, size, output); break;
    case 4: ApplyTanhImpl<4>(input, size, output); break;
    case 5: ApplyTanhImpl<5>(input, size, output); break;
    case 6: ApplyTanhImpl<6>(input, size, output); break;
    default: return;
  }
}

void RvvCwiseMul(const int16_t* input_1, const int16_t* input_2, int n_batch,
                 int n_input, int shift, int16_t* output) {
  const int size = n_batch * n_input;
  const unsigned long previous_rounding_mode = rvv::SetRvvRoundToNearestUp();
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e16m2(static_cast<size_t>(size - i));
    // The scalar reference multiplies into int32 and then applies gemmlowp's
    // RoundingDivideByPOT, whose negative halfway case differs from RVV's
    // round-to-nearest-up by one; the saturating decrement moves exactly that.
    vint32m4_t product =
        __riscv_vwmul_vv_i32m4(__riscv_vle16_v_i16m2(input_1 + i, vl),
                               __riscv_vle16_v_i16m2(input_2 + i, vl), vl);
    if (shift > 0) {
      const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(product, 0, vl);
      product = __riscv_vssub_vx_i32m4_m(negative, product, 1, vl);
      product = __riscv_vssra_vx_i32m4(product, shift, vl);
    }
    // static_cast<int16_t> of the reference truncates rather than saturates.
    __riscv_vse16_v_i16m2(output + i, __riscv_vncvt_x_x_w_i16m2(product, vl),
                          vl);
    i += static_cast<int>(vl);
  }
  rvv::RestoreRvvRoundingMode(previous_rounding_mode);
}

void RvvCwiseMul(const int16_t* input_1, const int16_t* input_2,
                 int32_t multiplier, int32_t shift, int32_t n_batch,
                 int32_t n_input, int32_t output_zp, int8_t* output) {
  const int size = n_batch * n_input;
  const unsigned long previous_rounding_mode = rvv::SetRvvRoundToNearestUp();
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e16m2(static_cast<size_t>(size - i));
    vint32m4_t value =
        __riscv_vwmul_vv_i32m4(__riscv_vle16_v_i16m2(input_1 + i, vl),
                               __riscv_vle16_v_i16m2(input_2 + i, vl), vl);
    value = rvv::MultiplyByQuantizedMultiplierExactRvv(value, multiplier,
                                                       shift, vl);
    value = __riscv_vadd_vx_i32m4(value, output_zp, vl);
    value = __riscv_vmax_vx_i32m4(__riscv_vmin_vx_i32m4(value, 127, vl), -128,
                                  vl);
    __riscv_vse8_v_i8m1(
        output + i,
        __riscv_vncvt_x_x_w_i8m1(__riscv_vncvt_x_x_w_i16m2(value, vl), vl),
        vl);
    i += static_cast<int>(vl);
  }
  rvv::RestoreRvvRoundingMode(previous_rounding_mode);
}

void RvvCwiseAdd(const int16_t* input_1, const int16_t* input_2, int n_batch,
                 int n_input, int16_t* output) {
  const int size = n_batch * n_input;
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e16m8(static_cast<size_t>(size - i));
    // The reference widens to int32, adds and clamps to the int16 range, which
    // is exactly a saturating int16 add.
    __riscv_vse16_v_i16m8(
        output + i,
        __riscv_vsadd_vv_i16m8(__riscv_vle16_v_i16m8(input_1 + i, vl),
                               __riscv_vle16_v_i16m8(input_2 + i, vl), vl),
        vl);
    i += static_cast<int>(vl);
  }
}

void RvvCwiseClipping(float* vector, const int v_size,
                      const float clipping_value) {
  int i = 0;
  while (i < v_size) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(v_size - i));
    vfloat32m8_t value = __riscv_vle32_v_f32m8(vector + i, vl);
    value = __riscv_vfmin_vf_f32m8(value, clipping_value, vl);
    value = __riscv_vfmax_vf_f32m8(value, -clipping_value, vl);
    __riscv_vse32_v_f32m8(vector + i, value, vl);
    i += static_cast<int>(vl);
  }
}

void RvvCwiseClipping(int16_t* vector, const int v_size,
                      const int16_t clipping_value) {
  int i = 0;
  while (i < v_size) {
    const size_t vl = __riscv_vsetvl_e16m8(static_cast<size_t>(v_size - i));
    vint16m8_t value = __riscv_vle16_v_i16m8(vector + i, vl);
    value = __riscv_vmin_vx_i16m8(value, clipping_value, vl);
    value = __riscv_vmax_vx_i16m8(value, static_cast<int16_t>(-clipping_value),
                                  vl);
    __riscv_vse16_v_i16m8(vector + i, value, vl);
    i += static_cast<int>(vl);
  }
}

void RvvCwiseClipping(int8_t* vector, const int v_size,
                      const int8_t clipping_value) {
  int i = 0;
  while (i < v_size) {
    const size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(v_size - i));
    vint8m8_t value = __riscv_vle8_v_i8m8(vector + i, vl);
    value = __riscv_vmin_vx_i8m8(value, clipping_value, vl);
    value = __riscv_vmax_vx_i8m8(value, static_cast<int8_t>(-clipping_value),
                                 vl);
    __riscv_vse8_v_i8m8(vector + i, value, vl);
    i += static_cast<int>(vl);
  }
}

void RvvVectorBatchVectorCwiseProductAccumulate(const int16_t* vector,
                                                int v_size,
                                                const int16_t* batch_vector,
                                                int n_batch,
                                                int32_t multiplier, int shift,
                                                int16_t* result) {
  const unsigned long previous_rounding_mode = rvv::SetRvvRoundToNearestUp();
  for (int b = 0; b < n_batch; b++) {
    int v = 0;
    while (v < v_size) {
      const size_t vl = __riscv_vsetvl_e16m2(static_cast<size_t>(v_size - v));
      vint32m4_t product = __riscv_vwmul_vv_i32m4(
          __riscv_vle16_v_i16m2(vector + v, vl),
          __riscv_vle16_v_i16m2(batch_vector + v, vl), vl);
      product = rvv::MultiplyByQuantizedMultiplierExactRvv(product, multiplier,
                                                           shift, vl);
      product = __riscv_vwadd_wv_i32m4(
          product, __riscv_vle16_v_i16m2(result + v, vl), vl);
      product = __riscv_vmax_vx_i32m4(
          __riscv_vmin_vx_i32m4(product, 32767, vl), -32768, vl);
      __riscv_vse16_v_i16m2(result + v, __riscv_vncvt_x_x_w_i16m2(product, vl),
                            vl);
      v += static_cast<int>(vl);
    }
    batch_vector += v_size;
    result += v_size;
  }
  rvv::RestoreRvvRoundingMode(previous_rounding_mode);
}

float RvvVectorVectorDotProduct(const float* vector1, const float* vector2,
                                int v_size) {
  return OrderedDotProduct(vector1, vector2, v_size);
}

void RvvSub1Vector(const float* vector, int v_size, float* result) {
  int i = 0;
  while (i < v_size) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(v_size - i));
    __riscv_vse32_v_f32m8(
        result + i,
        __riscv_vfrsub_vf_f32m8(__riscv_vle32_v_f32m8(vector + i, vl), 1.0f,
                                vl),
        vl);
    i += static_cast<int>(vl);
  }
}

void RvvSub1Vector(const int16_t* vector, int v_size, int16_t* result) {
  int i = 0;
  while (i < v_size) {
    const size_t vl = __riscv_vsetvl_e16m8(static_cast<size_t>(v_size - i));
    __riscv_vse16_v_i16m8(
        result + i,
        __riscv_vrsub_vx_i16m8(__riscv_vle16_v_i16m8(vector + i, vl),
                               static_cast<int16_t>(32767), vl),
        vl);
    i += static_cast<int>(vl);
  }
}

bool RvvIsZeroVector(const float* vector, int v_size) {
  int i = 0;
  while (i < v_size) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(v_size - i));
    // The reference compares against 0.0f, so -0.0f counts as zero and a NaN
    // does not; vmfne reproduces both.
    if (__riscv_vfirst_m_b4(
            __riscv_vmfne_vf_f32m8_b4(__riscv_vle32_v_f32m8(vector + i, vl), 0.0f,
                                   vl),
            vl) >= 0) {
      return false;
    }
    i += static_cast<int>(vl);
  }
  return true;
}

bool RvvIsZeroVector(const int8_t* vector, int v_size) {
  int i = 0;
  while (i < v_size) {
    const size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(v_size - i));
    if (__riscv_vfirst_m_b1(
            __riscv_vmsne_vx_i8m8_b1(__riscv_vle8_v_i8m8(vector + i, vl), 0,
                                     vl),
            vl) >= 0) {
      return false;
    }
    i += static_cast<int>(vl);
  }
  return true;
}

void RvvVectorScalarMultiply(const int8_t* vector, int v_size, float scale,
                             float* result) {
  int i = 0;
  while (i < v_size) {
    const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(v_size - i));
    __riscv_vse32_v_f32m4(
        result + i,
        __riscv_vfmul_vf_f32m4(
            __riscv_vfcvt_f_x_v_f32m4(
                __riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1(vector + i, vl),
                                        vl),
                vl),
            scale, vl),
        vl);
    i += static_cast<int>(vl);
  }
}

void RvvSymmetricQuantizeFloats(const float* values, int size,
                                int8_t* quantized_values, float* min_value,
                                float* max_value, float* scaling_factor) {
  if (size == 0) {
    // std::minmax_element on an empty range returns the end iterator; the
    // portable code would read past it, so there is nothing to match here and
    // the caller never asks for it.  Keep the pointers untouched.
    *scaling_factor = 1;
    return;
  }
  vfloat32m1_t running_min = __riscv_vfmv_s_f_f32m1(values[0], 1);
  vfloat32m1_t running_max = __riscv_vfmv_s_f_f32m1(values[0], 1);
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size - i));
    const vfloat32m8_t chunk = __riscv_vle32_v_f32m8(values + i, vl);
    running_min = __riscv_vfredmin_vs_f32m8_f32m1(chunk, running_min, vl);
    running_max = __riscv_vfredmax_vs_f32m8_f32m1(chunk, running_max, vl);
    i += static_cast<int>(vl);
  }
  *min_value = __riscv_vfmv_f_s_f32m1_f32(running_min);
  *max_value = __riscv_vfmv_f_s_f32m1_f32(running_max);
  RvvSymmetricQuantizeFloats(values, size, quantized_values, *min_value,
                             *max_value, scaling_factor);
}

void RvvSymmetricQuantizeFloats(const float* values, int size,
                                int8_t* quantized_values, float min_value,
                                float max_value, float* scaling_factor) {
  const int32_t kScale = 127;
  const float range = std::max(std::abs(min_value), std::abs(max_value));
  if (range == 0) {
    memset(quantized_values, 0, size * sizeof(int8_t));
    *scaling_factor = 1;
    return;
  }
  *scaling_factor = range / kScale;
  const float scaling_factor_inv = kScale / range;
  // TfLiteRound is round-half-away-from-zero, which is what frm = RMM gives.
  const unsigned long previous_rounding_mode =
      rvv::SetFpRoundToNearestMaxMagnitude();
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(size - i));
    vint32m4_t quantized = __riscv_vfcvt_x_f_v_i32m4(
        __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(values + i, vl),
                               scaling_factor_inv, vl),
        vl);
    quantized = __riscv_vmax_vx_i32m4(
        __riscv_vmin_vx_i32m4(quantized, kScale, vl), -kScale, vl);
    __riscv_vse8_v_i8m1(
        quantized_values + i,
        __riscv_vncvt_x_x_w_i8m1(__riscv_vncvt_x_x_w_i16m2(quantized, vl), vl),
        vl);
    i += static_cast<int>(vl);
  }
  rvv::RestoreFpRoundingMode(previous_rounding_mode);
}

void RvvReductionSumVector(const float* input_vector, float* output_vector,
                           int output_size, int reduction_size) {
  for (int o = 0; o < output_size; o++) {
    output_vector[o] = OrderedSum(input_vector, reduction_size);
    input_vector += reduction_size;
  }
}

void RvvReductionSumVector(const int8_t* input_vector, int32_t* output_vector,
                           int output_size, int reduction_size) {
  for (int o = 0; o < output_size; o++) {
    vint32m1_t accumulator = __riscv_vmv_v_x_i32m1(0, 1);
    int r = 0;
    while (r < reduction_size) {
      const size_t vl =
          __riscv_vsetvl_e8m2(static_cast<size_t>(reduction_size - r));
      accumulator = __riscv_vwredsum_vs_i16m4_i32m1(
          __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(input_vector + r, vl),
                                  vl),
          accumulator, vl);
      r += static_cast<int>(vl);
    }
    output_vector[o] = __riscv_vmv_x_s_i32m1_i32(accumulator);
    input_vector += reduction_size;
  }
}

void RvvMeanStddevNormalization(const float* __restrict__ input_vector,
                                float* __restrict__ output_vector, int v_size,
                                int n_batch) {
  for (int batch = 0; batch < n_batch; ++batch) {
    const float mean = OrderedSum(input_vector, v_size) / v_size;
    vfloat32m1_t sum_diff_sq = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    int i = 0;
    while (i < v_size) {
      const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(v_size - i));
      const vfloat32m4_t diff = __riscv_vfsub_vf_f32m4(
          __riscv_vle32_v_f32m4(input_vector + i, vl), mean, vl);
      sum_diff_sq = __riscv_vfredosum_vs_f32m4_f32m1(
          __riscv_vfmul_vv_f32m4(diff, diff, vl), sum_diff_sq, vl);
      i += static_cast<int>(vl);
    }
    const float variance = __riscv_vfmv_f_s_f32m1_f32(sum_diff_sq) / v_size;
    constexpr float kNormalizationConstant = 1e-8f;
    const float stddev_inv =
        1.0f / std::sqrt(variance + kNormalizationConstant);
    i = 0;
    while (i < v_size) {
      const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(v_size - i));
      __riscv_vse32_v_f32m8(
          output_vector + i,
          __riscv_vfmul_vf_f32m8(
              __riscv_vfsub_vf_f32m8(
                  __riscv_vle32_v_f32m8(input_vector + i, vl), mean, vl),
              stddev_inv, vl),
          vl);
      i += static_cast<int>(vl);
    }
    input_vector += v_size;
    output_vector += v_size;
  }
}

}  // namespace tensor_utils
}  // namespace tflite

#endif  // defined(__riscv_vector)
