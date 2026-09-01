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

#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_ELEMENTWISE_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_ELEMENTWISE_H_

// RVV 1.0 counterparts of the elementwise kernels that LiteRT already
// accelerates with ARM Neon.  Each routine mirrors the Neon block it sits next
// to: it consumes a prefix of the flat range and returns how many elements it
// handled, leaving the existing scalar loop to finish any remainder.  Unlike
// the Neon blocks these loops are vsetvl-driven, so they are vector-length
// agnostic and normally consume the whole range in one pass.
//
// All routines here are exact: they perform the same arithmetic in the same
// order as the scalar reference, so results are bit-identical rather than
// merely close.

#include <algorithm>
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

// output = clamp(input1 * input2), matching MulElementwise for float.
inline int MulElementwiseF32(int size, const float* input1_data,
                             const float* input2_data,
                             float activation_min, float activation_max,
                             float* output_data) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size - i));
    vfloat32m8_t product = __riscv_vfmul_vv_f32m8(
        __riscv_vle32_v_f32m8(input1_data + i, vl),
        __riscv_vle32_v_f32m8(input2_data + i, vl), vl);
    product = __riscv_vfmax_vf_f32m8(product, activation_min, vl);
    product = __riscv_vfmin_vf_f32m8(product, activation_max, vl);
    __riscv_vse32_v_f32m8(output_data + i, product, vl);
    i += static_cast<int>(vl);
  }
  return i;
}

// output = clamp(input * scalar), matching MulSimpleBroadcast for float.
inline int MulScalarBroadcastF32(int size, const float* input_data,
                                 float scalar, float activation_min,
                                 float activation_max, float* output_data) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size - i));
    vfloat32m8_t product = __riscv_vfmul_vf_f32m8(
        __riscv_vle32_v_f32m8(input_data + i, vl), scalar, vl);
    product = __riscv_vfmax_vf_f32m8(product, activation_min, vl);
    product = __riscv_vfmin_vf_f32m8(product, activation_max, vl);
    __riscv_vse32_v_f32m8(output_data + i, product, vl);
    i += static_cast<int>(vl);
  }
  return i;
}

// Elementwise maximum/minimum for signed 8-bit data.
inline int MaximumElementwiseInt8(int size, const int8_t* input1_data,
                                  const int8_t* input2_data,
                                  int8_t* output_data) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size - i));
    __riscv_vse8_v_i8m8(
        output_data + i,
        __riscv_vmax_vv_i8m8(__riscv_vle8_v_i8m8(input1_data + i, vl),
                             __riscv_vle8_v_i8m8(input2_data + i, vl), vl),
        vl);
    i += static_cast<int>(vl);
  }
  return i;
}

inline int MinimumElementwiseInt8(int size, const int8_t* input1_data,
                                  const int8_t* input2_data,
                                  int8_t* output_data) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size - i));
    __riscv_vse8_v_i8m8(
        output_data + i,
        __riscv_vmin_vv_i8m8(__riscv_vle8_v_i8m8(input1_data + i, vl),
                             __riscv_vle8_v_i8m8(input2_data + i, vl), vl),
        vl);
    i += static_cast<int>(vl);
  }
  return i;
}

inline int MaximumScalarBroadcastInt8(int size, const int8_t* input_data,
                                      int8_t scalar, int8_t* output_data) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size - i));
    __riscv_vse8_v_i8m8(
        output_data + i,
        __riscv_vmax_vx_i8m8(__riscv_vle8_v_i8m8(input_data + i, vl), scalar,
                             vl),
        vl);
    i += static_cast<int>(vl);
  }
  return i;
}

inline int MinimumScalarBroadcastInt8(int size, const int8_t* input_data,
                                      int8_t scalar, int8_t* output_data) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size - i));
    __riscv_vse8_v_i8m8(
        output_data + i,
        __riscv_vmin_vx_i8m8(__riscv_vle8_v_i8m8(input_data + i, vl), scalar,
                             vl),
        vl);
    i += static_cast<int>(vl);
  }
  return i;
}

// output = static_cast<float>(scale * (input - zero_point)), matching the
// scalar Dequantize reference exactly.
//
// Note the precision detail: LiteRT's scalar tail multiplies by the *double*
// scale and rounds once to float, while the Neon block multiplies by a float
// copy of the scale.  Those two disagree by up to one ULP, so on ARM the
// vectorized prefix and the scalar remainder of the same call can differ.  RVV
// has hardware double, so this path keeps the double multiply and stays
// bit-identical to the reference for every element instead of inheriting that
// discrepancy.
template <typename T>
inline int DequantizeRvv(int size, const T* input_data, int32_t zero_point,
                         double scale, float* output_data) {
  static_assert(sizeof(T) == 1, "Dequantize helper handles 8-bit input");
  constexpr bool kSigned = std::is_signed<T>::value;
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e64m8(static_cast<size_t>(size - i));
    vint32m4_t widened;
    if (kSigned) {
      widened = __riscv_vsext_vf4_i32m4(
          __riscv_vle8_v_i8m1(reinterpret_cast<const int8_t*>(input_data) + i,
                              vl),
          vl);
    } else {
      widened = __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf4_u32m4(
          __riscv_vle8_v_u8m1(reinterpret_cast<const uint8_t*>(input_data) + i,
                              vl),
          vl));
    }
    widened = __riscv_vsub_vx_i32m4(widened, zero_point, vl);
    const vfloat64m8_t promoted = __riscv_vfwcvt_f_x_v_f64m8(widened, vl);
    const vfloat64m8_t scaled =
        __riscv_vfmul_vf_f64m8(promoted, scale, vl);
    __riscv_vse32_v_f32m4(output_data + i,
                          __riscv_vfncvt_f_f_w_f32m4(scaled, vl), vl);
    i += static_cast<int>(vl);
  }
  return i;
}


// ---------------------------------------------------------------------------
// Pooling helpers.  These mirror the Neon blocks inside the int8 pooling
// kernels, which accumulate a filter window across a channel tranche and then
// clamp on the way out.  Each returns the number of channels consumed so the
// existing scalar loop finishes any remainder.

// acc[c] = max(acc[c], input[c]) for a signed 8-bit tranche.
inline int MaxPoolAccumulateInt8(int count, const int8_t* input_data,
                                 int8_t* acc) {
  int c = 0;
  while (c < count) {
    const size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(count - c));
    __riscv_vse8_v_i8m8(acc + c,
                        __riscv_vmax_vv_i8m8(__riscv_vle8_v_i8m8(acc + c, vl),
                                             __riscv_vle8_v_i8m8(
                                                 input_data + c, vl),
                                             vl),
                        vl);
    c += static_cast<int>(vl);
  }
  return c;
}

// acc[c] += input[c], widening signed 8-bit input into int32 accumulators.
inline int AveragePoolAccumulateInt8(int count, const int8_t* input_data,
                                     int32_t* acc) {
  int c = 0;
  while (c < count) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(count - c));
    const vint32m8_t widened =
        __riscv_vsext_vf4_i32m8(__riscv_vle8_v_i8m2(input_data + c, vl), vl);
    __riscv_vse32_v_i32m8(
        acc + c,
        __riscv_vadd_vv_i32m8(__riscv_vle32_v_i32m8(acc + c, vl), widened, vl),
        vl);
    c += static_cast<int>(vl);
  }
  return c;
}

// Clamp an int8 accumulator tranche into the activation range and store it.
inline int ClampStoreInt8(int count, const int8_t* acc, int8_t activation_min,
                          int8_t activation_max, int8_t* output_data) {
  int c = 0;
  while (c < count) {
    const size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(count - c));
    vint8m8_t values = __riscv_vle8_v_i8m8(acc + c, vl);
    values = __riscv_vmin_vx_i8m8(values, activation_max, vl);
    values = __riscv_vmax_vx_i8m8(values, activation_min, vl);
    __riscv_vse8_v_i8m8(output_data + c, values, vl);
    c += static_cast<int>(vl);
  }
  return c;
}

// Round-to-nearest-away-from-zero division of the pooling accumulator by the
// window size, then clamp and narrow.  The rounding is written exactly as the
// scalar reference does it, including the sign-dependent bias.
inline int AveragePoolFinalizeInt8(int count, const int32_t* acc,
                                   int32_t filter_count,
                                   int8_t activation_min, int8_t activation_max,
                                   int8_t* output_data) {
  const int32_t half = filter_count / 2;
  int c = 0;
  while (c < count) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(count - c));
    const vint32m8_t values = __riscv_vle32_v_i32m8(acc + c, vl);
    const vbool4_t positive = __riscv_vmsgt_vx_i32m8_b4(values, 0, vl);
    const vint32m8_t biased = __riscv_vadd_vx_i32m8_mu(
        positive, __riscv_vsub_vx_i32m8(values, half, vl), values, half, vl);
    const vint32m8_t quotient = __riscv_vdiv_vx_i32m8(biased, filter_count, vl);
    vint32m8_t clamped =
        __riscv_vmax_vx_i32m8(quotient, activation_min, vl);
    clamped = __riscv_vmin_vx_i32m8(clamped, activation_max, vl);
    __riscv_vse8_v_i8m2(
        output_data + c,
        __riscv_vncvt_x_x_w_i8m2(__riscv_vncvt_x_x_w_i16m4(clamped, vl), vl),
        vl);
    c += static_cast<int>(vl);
  }
  return c;
}


// ---------------------------------------------------------------------------
// Quantized multiply.  Mirrors the scalar reference exactly:
//   out = clamp(output_offset + requant((in1 + off1) * (in2 + off2)))
// The requantization reuses MultiplyByQuantizedMultiplierExactRvv, the same
// exact vsmul/vssra sequence the accepted convolution kernels use, so the
// rounding matches the scalar MultiplyByQuantizedMultiplier bit for bit.
//
// Offsets are bounded to +/-255 by the caller's DCHECKs, so the widened product
// stays far inside int32 and cannot overflow.
template <typename T>
inline int MulElementwiseQuantized(int size, const T* input1_data,
                                   const T* input2_data, int32_t input1_offset,
                                   int32_t input2_offset,
                                   int32_t output_offset, int32_t multiplier,
                                   int shift, int32_t activation_min,
                                   int32_t activation_max, T* output_data) {
  static_assert(sizeof(T) == 1, "quantized multiply handles 8-bit data");
  constexpr bool kSigned = std::is_signed<T>::value;
  const unsigned long previous_rounding_mode = SetRvvRoundToNearestUp();
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(size - i));
    vint32m4_t lhs;
    vint32m4_t rhs;
    if (kSigned) {
      lhs = __riscv_vsext_vf4_i32m4(
          __riscv_vle8_v_i8m1(
              reinterpret_cast<const int8_t*>(input1_data) + i, vl), vl);
      rhs = __riscv_vsext_vf4_i32m4(
          __riscv_vle8_v_i8m1(
              reinterpret_cast<const int8_t*>(input2_data) + i, vl), vl);
    } else {
      lhs = __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf4_u32m4(
          __riscv_vle8_v_u8m1(
              reinterpret_cast<const uint8_t*>(input1_data) + i, vl), vl));
      rhs = __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf4_u32m4(
          __riscv_vle8_v_u8m1(
              reinterpret_cast<const uint8_t*>(input2_data) + i, vl), vl));
    }
    lhs = __riscv_vadd_vx_i32m4(lhs, input1_offset, vl);
    rhs = __riscv_vadd_vx_i32m4(rhs, input2_offset, vl);
    vint32m4_t result = MultiplyByQuantizedMultiplierExactRvv(
        __riscv_vmul_vv_i32m4(lhs, rhs, vl), multiplier, shift, vl);
    result = __riscv_vadd_vx_i32m4(result, output_offset, vl);
    result = __riscv_vmax_vx_i32m4(result, activation_min, vl);
    result = __riscv_vmin_vx_i32m4(result, activation_max, vl);
    // The clamped value already fits the output type, so the narrowing is a
    // pure truncation and the signed/unsigned bit patterns agree.
    const vint8m1_t narrow = __riscv_vncvt_x_x_w_i8m1(
        __riscv_vncvt_x_x_w_i16m2(result, vl), vl);
    if (kSigned) {
      __riscv_vse8_v_i8m1(reinterpret_cast<int8_t*>(output_data) + i, narrow,
                          vl);
    } else {
      __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t*>(output_data) + i,
                          __riscv_vreinterpret_v_i8m1_u8m1(narrow), vl);
    }
    i += static_cast<int>(vl);
  }
  RestoreRvvRoundingMode(previous_rounding_mode);
  return i;
}


// out = (x * 1/6) * clamp(x + 3, 0, 6), the float HardSwish the Neon block
// computes in exactly this order.
inline int HardSwishF32(int size, const float* input_data, float* output_data) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size - i));
    const vfloat32m8_t in = __riscv_vle32_v_f32m8(input_data + i, vl);
    const vfloat32m8_t scaled =
        __riscv_vfmul_vf_f32m8(in, 1.0f / 6.0f, vl);
    vfloat32m8_t reluish = __riscv_vfadd_vf_f32m8(in, 3.0f, vl);
    reluish = __riscv_vfmax_vf_f32m8(reluish, 0.0f, vl);
    reluish = __riscv_vfmin_vf_f32m8(reluish, 6.0f, vl);
    __riscv_vse32_v_f32m8(output_data + i,
                          __riscv_vfmul_vv_f32m8(scaled, reluish, vl), vl);
    i += static_cast<int>(vl);
  }
  return i;
}

// out = x >= 0 ? x : x * alpha, elementwise PReLU for float.
inline int PReluElementWiseF32(int size, const float* input_data,
                               const float* alpha_data, float* output_data) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size - i));
    const vfloat32m8_t in = __riscv_vle32_v_f32m8(input_data + i, vl);
    const vfloat32m8_t scaled = __riscv_vfmul_vv_f32m8(
        in, __riscv_vle32_v_f32m8(alpha_data + i, vl), vl);
    // Select the unscaled input wherever it is non-negative.
    const vbool4_t non_negative = __riscv_vmfge_vf_f32m8_b4(in, 0.0f, vl);
    __riscv_vse32_v_f32m8(
        output_data + i, __riscv_vmerge_vvm_f32m8(scaled, in, non_negative, vl),
        vl);
    i += static_cast<int>(vl);
  }
  return i;
}

// out = x >= 0 ? x : x * alpha, with a single broadcast alpha.
inline int PReluScalarBroadcastF32(int size, const float* input_data,
                                   float alpha, float* output_data) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size - i));
    const vfloat32m8_t in = __riscv_vle32_v_f32m8(input_data + i, vl);
    const vfloat32m8_t scaled = __riscv_vfmul_vf_f32m8(in, alpha, vl);
    const vbool4_t non_negative = __riscv_vmfge_vf_f32m8_b4(in, 0.0f, vl);
    __riscv_vse32_v_f32m8(
        output_data + i, __riscv_vmerge_vvm_f32m8(scaled, in, non_negative, vl),
        vl);
    i += static_cast<int>(vl);
  }
  return i;
}


// ---------------------------------------------------------------------------
// 256-entry byte lookup table.  The Neon block loads the whole table into 16
// vector registers and uses vtbl; RVV indexes memory directly with a unit-EEW
// indexed load, so the table stays where it is and no register budget is spent
// on it.  `lut` is indexed by the raw byte, and an indexed load takes a byte
// offset, so the loaded vector *is* the index vector with no scaling.
inline int LookupTableRvv(const uint8_t* input_data, int num_elements,
                          const uint8_t* lut, uint8_t* output_data) {
  int i = 0;
  while (i < num_elements) {
    const size_t vl =
        __riscv_vsetvl_e8m4(static_cast<size_t>(num_elements - i));
    const vuint8m4_t index = __riscv_vle8_v_u8m4(input_data + i, vl);
    __riscv_vse8_v_u8m4(output_data + i,
                        __riscv_vluxei8_v_u8m4(lut, index, vl), vl);
    i += static_cast<int>(vl);
  }
  return i;
}


// ---------------------------------------------------------------------------
// ArgMax / ArgMin.  The scalar reference scans with a strict comparison, so on
// ties it keeps the *first* index; these reductions reproduce that by finding
// the extreme value and then the lowest index attaining it.
//
// NaN handling also matches: a strict `>` never lets NaN win, and RVV's
// vfredmax follows IEEE maximumNumber so it ignores NaN too.  If every element
// is NaN nothing compares equal to the reduced value, and both implementations
// fall back to index 0.

inline int ArgMaxVectorF32Rvv(const float* input_data, int size) {
  size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size));
  vfloat32m1_t accumulator = __riscv_vfmv_v_f_f32m1(input_data[0], 1);
  int i = 0;
  while (i < size) {
    vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size - i));
    accumulator = __riscv_vfredmax_vs_f32m8_f32m1(
        __riscv_vle32_v_f32m8(input_data + i, vl), accumulator, vl);
    i += static_cast<int>(vl);
  }
  const float max_value = __riscv_vfmv_f_s_f32m1_f32(accumulator);
  i = 0;
  while (i < size) {
    vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size - i));
    const vbool4_t equal = __riscv_vmfeq_vf_f32m8_b4(
        __riscv_vle32_v_f32m8(input_data + i, vl), max_value, vl);
    const long first = __riscv_vfirst_m_b4(equal, vl);
    if (first >= 0) return i + static_cast<int>(first);
    i += static_cast<int>(vl);
  }
  return 0;
}

inline int ArgMinVectorF32Rvv(const float* input_data, int size) {
  size_t vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size));
  vfloat32m1_t accumulator = __riscv_vfmv_v_f_f32m1(input_data[0], 1);
  int i = 0;
  while (i < size) {
    vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size - i));
    accumulator = __riscv_vfredmin_vs_f32m8_f32m1(
        __riscv_vle32_v_f32m8(input_data + i, vl), accumulator, vl);
    i += static_cast<int>(vl);
  }
  const float min_value = __riscv_vfmv_f_s_f32m1_f32(accumulator);
  i = 0;
  while (i < size) {
    vl = __riscv_vsetvl_e32m8(static_cast<size_t>(size - i));
    const vbool4_t equal = __riscv_vmfeq_vf_f32m8_b4(
        __riscv_vle32_v_f32m8(input_data + i, vl), min_value, vl);
    const long first = __riscv_vfirst_m_b4(equal, vl);
    if (first >= 0) return i + static_cast<int>(first);
    i += static_cast<int>(vl);
  }
  return 0;
}

inline int ArgMaxVectorInt8Rvv(const int8_t* input_data, int size) {
  size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size));
  vint8m1_t accumulator = __riscv_vmv_v_x_i8m1(input_data[0], 1);
  int i = 0;
  while (i < size) {
    vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size - i));
    accumulator = __riscv_vredmax_vs_i8m8_i8m1(
        __riscv_vle8_v_i8m8(input_data + i, vl), accumulator, vl);
    i += static_cast<int>(vl);
  }
  const int8_t max_value = __riscv_vmv_x_s_i8m1_i8(accumulator);
  i = 0;
  while (i < size) {
    vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size - i));
    const vbool1_t equal = __riscv_vmseq_vx_i8m8_b1(
        __riscv_vle8_v_i8m8(input_data + i, vl), max_value, vl);
    const long first = __riscv_vfirst_m_b1(equal, vl);
    if (first >= 0) return i + static_cast<int>(first);
    i += static_cast<int>(vl);
  }
  return 0;
}

inline int ArgMinVectorInt8Rvv(const int8_t* input_data, int size) {
  size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size));
  vint8m1_t accumulator = __riscv_vmv_v_x_i8m1(input_data[0], 1);
  int i = 0;
  while (i < size) {
    vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size - i));
    accumulator = __riscv_vredmin_vs_i8m8_i8m1(
        __riscv_vle8_v_i8m8(input_data + i, vl), accumulator, vl);
    i += static_cast<int>(vl);
  }
  const int8_t min_value = __riscv_vmv_x_s_i8m1_i8(accumulator);
  i = 0;
  while (i < size) {
    vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size - i));
    const vbool1_t equal = __riscv_vmseq_vx_i8m8_b1(
        __riscv_vle8_v_i8m8(input_data + i, vl), min_value, vl);
    const long first = __riscv_vfirst_m_b1(equal, vl);
    if (first >= 0) return i + static_cast<int>(first);
    i += static_cast<int>(vl);
  }
  return 0;
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_ELEMENTWISE_H_
