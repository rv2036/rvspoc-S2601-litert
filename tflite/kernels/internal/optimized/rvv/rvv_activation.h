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

#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_ACTIVATION_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_ACTIVATION_H_

// RVV 1.0 counterparts of the activation kernels LiteRT accelerates with
// ARM Neon.
//
// Softmax note.  ARM has two quantized softmax kernels: the uint16 lookup
// table one (SoftmaxInt8LUT, aarch64+clang only) and the float lookup table
// one (Softmax) that every other target runs.  The two are *not* numerically
// equivalent, so these routines vectorize the second -- the one RISC-V
// actually executes -- and stay bit-identical to it rather than importing the
// aarch64 approximation and silently changing model output.
//
// Bit-exactness of the normalizer is the delicate part: a float sum is not
// associative, so a tree reduction would not reproduce the scalar loop.
// vfredosum is specified to accumulate in element order starting from the
// scalar operand, which is exactly what the scalar loop does.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_fixedpoint.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace tflite {
namespace optimized_ops {
namespace rvv {

#if defined(__riscv_vector)

// max over a row of quantized values, as an int32.
template <typename In>
inline int32_t SoftmaxFindMaxRvv(const In* input_data, int size) {
  static_assert(std::is_same<In, int8_t>::value ||
                    std::is_same<In, uint8_t>::value,
                "SoftmaxFindMaxRvv handles the 8-bit quantized types only");
  int i = 0;
  if constexpr (std::is_same<In, int8_t>::value) {
    vint8m1_t accumulator =
        __riscv_vmv_v_x_i8m1(std::numeric_limits<int8_t>::min(), 1);
    while (i < size) {
      const size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size - i));
      accumulator = __riscv_vredmax_vs_i8m8_i8m1(
          __riscv_vle8_v_i8m8(reinterpret_cast<const int8_t*>(input_data) + i,
                              vl),
          accumulator, vl);
      i += static_cast<int>(vl);
    }
    return static_cast<int32_t>(__riscv_vmv_x_s_i8m1_i8(accumulator));
  } else {
    vuint8m1_t accumulator = __riscv_vmv_v_x_u8m1(0, 1);
    while (i < size) {
      const size_t vl = __riscv_vsetvl_e8m8(static_cast<size_t>(size - i));
      accumulator = __riscv_vredmaxu_vs_u8m8_u8m1(
          __riscv_vle8_v_u8m8(reinterpret_cast<const uint8_t*>(input_data) + i,
                              vl),
          accumulator, vl);
      i += static_cast<int>(vl);
    }
    return static_cast<int32_t>(__riscv_vmv_x_s_u8m1_u8(accumulator));
  }
}

// Gathers `table_offset[input_data[j]]` for a chunk and returns it.
//
// For int8 the scalar index is signed and reaches back before `table_offset`,
// but an indexed load takes an *unsigned* byte offset, so the base is shifted
// down by 128 elements and the index shifted up by 128 to match.  Both forms
// address the same float, and the shifted base stays inside the 256-entry
// table for every possible max value: table_offset is &table[255 - max_val]
// with max_val in [-128, 127], so table_offset - 128 is &table[127 - max_val],
// i.e. &table[0] .. &table[255].
inline vfloat32m4_t SoftmaxGatherInt8(const int8_t* input_data,
                                      const float* table_offset, size_t vl) {
  const vint32m4_t index = __riscv_vadd_vx_i32m4(
      __riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1(input_data, vl), vl), 128,
      vl);
  const vuint32m4_t byte_offset = __riscv_vsll_vx_u32m4(
      __riscv_vreinterpret_v_i32m4_u32m4(index), 2, vl);
  return __riscv_vluxei32_v_f32m4(table_offset - 128, byte_offset, vl);
}

inline vfloat32m4_t SoftmaxGatherUInt8(const uint8_t* input_data,
                                       const float* table_offset, size_t vl) {
  const vuint32m4_t byte_offset = __riscv_vsll_vx_u32m4(
      __riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(input_data, vl), vl), 2, vl);
  return __riscv_vluxei32_v_f32m4(table_offset, byte_offset, vl);
}

// sum over j of table_offset[input_data[j]], accumulated in element order so
// the float rounding matches the scalar loop exactly.
template <typename In>
inline float SoftmaxSumExpRvv(const In* input_data, int size,
                              const float* table_offset) {
  vfloat32m1_t accumulator = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(size - i));
    vfloat32m4_t values;
    if constexpr (std::is_same<In, int8_t>::value) {
      values = SoftmaxGatherInt8(
          reinterpret_cast<const int8_t*>(input_data) + i, table_offset, vl);
    } else {
      values = SoftmaxGatherUInt8(
          reinterpret_cast<const uint8_t*>(input_data) + i, table_offset, vl);
    }
    accumulator = __riscv_vfredosum_vs_f32m4_f32m1(values, accumulator, vl);
    i += static_cast<int>(vl);
  }
  return __riscv_vfmv_f_s_f32m1_f32(accumulator);
}

// Normalizes and quantizes one row.  `Out` selects the rounding rule the
// scalar code uses: QuantizeSoftmaxOutput is specialized for uint8 on
// non-aarch64 targets to truncate after adding a half, while every other type
// goes through std::round and then adds the zero point.
template <typename In, typename Out>
inline void SoftmaxNormalizeRvv(const In* input_data, int size,
                                const float* table_offset, float inv_sum_exp,
                                int32_t zero_point, int32_t clamp_min,
                                int32_t clamp_max, Out* output_data) {
  constexpr bool kTruncateAfterHalf = std::is_same<Out, uint8_t>::value;
  unsigned long previous_rounding_mode = 0;
  if constexpr (!kTruncateAfterHalf) {
    previous_rounding_mode = SetFpRoundToNearestMaxMagnitude();
  }
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(size - i));
    vfloat32m4_t values;
    if constexpr (std::is_same<In, int8_t>::value) {
      values = SoftmaxGatherInt8(
          reinterpret_cast<const int8_t*>(input_data) + i, table_offset, vl);
    } else {
      values = SoftmaxGatherUInt8(
          reinterpret_cast<const uint8_t*>(input_data) + i, table_offset, vl);
    }
    values = __riscv_vfmul_vf_f32m4(values, inv_sum_exp, vl);

    vint32m4_t quantized;
    if constexpr (kTruncateAfterHalf) {
      // static_cast<int32_t>(prob_rescaled + 0.5f)
      quantized = __riscv_vfcvt_rtz_x_f_v_i32m4(
          __riscv_vfadd_vf_f32m4(values, 0.5f, vl), vl);
    } else {
      // static_cast<int32_t>(std::round(prob_rescaled)) + zero_point
      quantized = __riscv_vadd_vx_i32m4(
          __riscv_vfcvt_x_f_v_i32m4(values, vl), zero_point, vl);
    }
    quantized = __riscv_vmin_vx_i32m4(quantized, clamp_max, vl);
    quantized = __riscv_vmax_vx_i32m4(quantized, clamp_min, vl);

    const vint8m1_t narrowed = __riscv_vncvt_x_x_w_i8m1(
        __riscv_vncvt_x_x_w_i16m2(quantized, vl), vl);
    if constexpr (std::is_same<Out, int8_t>::value) {
      __riscv_vse8_v_i8m1(reinterpret_cast<int8_t*>(output_data) + i, narrowed,
                          vl);
    } else {
      __riscv_vse8_v_u8m1(reinterpret_cast<uint8_t*>(output_data) + i,
                          __riscv_vreinterpret_v_i8m1_u8m1(narrowed), vl);
    }
    i += static_cast<int>(vl);
  }
  if constexpr (!kTruncateAfterHalf) {
    RestoreFpRoundingMode(previous_rounding_mode);
  }
}


// One row of optimized_ops::Softmax for the quantized types.  Returns false
// for any other instantiation of that template so the scalar loops still run.
template <typename In, typename Out>
inline bool SoftmaxRowRvv(const In* input_data, int last_dim,
                          const float* table, float scale, int32_t zero_point,
                          Out* output_data) {
  if constexpr ((std::is_same<In, int8_t>::value ||
                 std::is_same<In, uint8_t>::value) &&
                (std::is_same<Out, int8_t>::value ||
                 std::is_same<Out, uint8_t>::value)) {
    const int32_t max_val = SoftmaxFindMaxRvv<In>(input_data, last_dim);
    const float* table_offset =
        &table[std::numeric_limits<uint8_t>::max() - max_val];
    const float sum_exp =
        SoftmaxSumExpRvv<In>(input_data, last_dim, table_offset);
    const float inv_sum_exp = 1.0f / (sum_exp * scale);
    SoftmaxNormalizeRvv<In, Out>(input_data, last_dim, table_offset,
                                 inv_sum_exp, zero_point,
                                 std::numeric_limits<Out>::min(),
                                 std::numeric_limits<Out>::max(), output_data);
    return true;
  } else {
    (void)input_data;
    (void)last_dim;
    (void)table;
    (void)scale;
    (void)zero_point;
    (void)output_data;
    return false;
  }
}


// ---------------------------------------------------------------------------
// Logistic and tanh.
//
// These mirror the GEMMLOWP_NEON blocks, which evaluate gemmlowp's int16
// fixed-point logistic/tanh on eight lanes at a time.  The RVV routines call
// the transcription in rvv_fixedpoint.h, which is checked exhaustively against
// gemmlowp over the whole int16 domain.

// optimized_ops::Logistic(const LogisticParams&, ..., const int16_t*, ...):
// Q3 in, Q0 out.
inline int LogisticInt16Rvv(const int16_t* input_data, int size,
                            int16_t* output_data) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(size - i));
    __riscv_vse16_v_i16m1(
        output_data + i,
        Logistic<3>(__riscv_vle16_v_i16m1(input_data + i, vl), vl), vl);
    i += static_cast<int>(vl);
  }
  return i;
}

// optimized_ops::Tanh(const TanhParams&, ..., const int16_t*, ...).  The
// caller has already checked that input_left_shift is 0 or 1; a shift of one
// is applied with the same saturating rounding multiply the Neon block uses.
inline int TanhInt16Rvv(const int16_t* input_data, int size,
                        int input_left_shift, int16_t* output_data) {
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(size - i));
    vint16m1_t input = __riscv_vle16_v_i16m1(input_data + i, vl);
    if (input_left_shift == 1) {
      input = SaturatingShiftLeft(input, 1, vl);
    }
    __riscv_vse16_v_i16m1(output_data + i, Tanh<3>(input, vl), vl);
    i += static_cast<int>(vl);
  }
  return i;
}

// The body shared by the four {Logistic,Tanh}16bitPrecision kernels: rescale
// the centred input into Q4, evaluate, and divide back down.
template <bool kIsTanh, int kResultShift>
inline vint16m1_t Activation16bitPrecisionCore(vint16m1_t centered,
                                               int input_left_shift,
                                               int16_t input_multiplier,
                                               size_t vl) {
  // static_cast<int16_t>(input_val_centered * (1 << input_left_shift)) is a
  // wrapping multiply in the scalar code, which is what vsll does.
  const vint16m1_t rescaled = FixedPointMul(
      __riscv_vsll_vx_i16m1(centered, input_left_shift, vl), input_multiplier,
      vl);
  if constexpr (kIsTanh) {
    return RoundingDivideByPot(Tanh<4>(rescaled, vl), kResultShift, vl);
  } else {
    return RoundingDivideByPot(Logistic<4>(rescaled, vl), kResultShift, vl);
  }
}

// One vectorized pass of a {Logistic,Tanh}16bitPrecision kernel.
//
//   kIsTanh          selects the transcendental and, with it, kResultShift
//                    (7 for logistic, 8 for tanh).
//   kInclusiveRange  matches the comparison the scalar tail uses for the
//                    saturating range: Tanh/Int8 clamps at `<=` and `>=`,
//                    every other variant at `<` and `>`.
//   output_offset    is subtracted-or-added zero point: -output_zero_point for
//                    Logistic/Int8, +output_zero_point for Tanh/UInt8, and
//                    zero for the other two.
//
// The scalar tail finishes with `if (v == kOutMax + 1) v = kOutMax;` and
// asserts the lower bound already holds, so clamping to the output range
// reproduces it exactly.
template <typename T, bool kIsTanh, int kResultShift, bool kInclusiveRange>
inline int Activation16bitPrecisionRvv(const T* input_data, int size,
                                       int32_t input_zero_point,
                                       int32_t input_range_radius,
                                       int16_t input_multiplier,
                                       int input_left_shift,
                                       int16_t output_offset,
                                       T* output_data) {
  constexpr int16_t kOutMin = std::numeric_limits<T>::min();
  constexpr int16_t kOutMax = std::numeric_limits<T>::max();
  const int16_t radius = static_cast<int16_t>(input_range_radius);
  const int16_t zero_point = static_cast<int16_t>(input_zero_point);

  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(size - i));
    vint16m1_t widened;
    if constexpr (std::is_same<T, int8_t>::value) {
      widened = __riscv_vsext_vf2_i16m1(
          __riscv_vle8_v_i8mf2(reinterpret_cast<const int8_t*>(input_data) + i,
                               vl),
          vl);
    } else {
      widened = __riscv_vreinterpret_v_u16m1_i16m1(__riscv_vzext_vf2_u16m1(
          __riscv_vle8_v_u8mf2(
              reinterpret_cast<const uint8_t*>(input_data) + i, vl),
          vl));
    }
    const vint16m1_t centered =
        __riscv_vsub_vx_i16m1(widened, zero_point, vl);

    vbool16_t below, above;
    if constexpr (kInclusiveRange) {
      below = __riscv_vmsle_vx_i16m1_b16(centered,
                                         static_cast<int16_t>(-radius), vl);
      above = __riscv_vmsge_vx_i16m1_b16(centered, radius, vl);
    } else {
      below = __riscv_vmslt_vx_i16m1_b16(centered,
                                         static_cast<int16_t>(-radius), vl);
      above = __riscv_vmsgt_vx_i16m1_b16(centered, radius, vl);
    }

    vint16m1_t result = __riscv_vadd_vx_i16m1(
        Activation16bitPrecisionCore<kIsTanh, kResultShift>(
            centered, input_left_shift, input_multiplier, vl),
        output_offset, vl);
    result = __riscv_vmax_vx_i16m1(
        __riscv_vmin_vx_i16m1(result, kOutMax, vl), kOutMin, vl);
    result = __riscv_vmerge_vxm_i16m1(result, kOutMin, below, vl);
    result = __riscv_vmerge_vxm_i16m1(result, kOutMax, above, vl);

    const vint8mf2_t narrowed = __riscv_vncvt_x_x_w_i8mf2(result, vl);
    if constexpr (std::is_same<T, int8_t>::value) {
      __riscv_vse8_v_i8mf2(reinterpret_cast<int8_t*>(output_data) + i,
                           narrowed, vl);
    } else {
      __riscv_vse8_v_u8mf2(reinterpret_cast<uint8_t*>(output_data) + i,
                           __riscv_vreinterpret_v_i8mf2_u8mf2(narrowed), vl);
    }
    i += static_cast<int>(vl);
  }
  return i;
}


// ---------------------------------------------------------------------------
// LSTM cell.
//
// A transcription of the GEMMLOWP_NEON block in optimized_ops::LstmCell: four
// gates evaluated with the fixed-point logistic/tanh above, the internal
// multiply-add on the cell state, and the 8-bit output activation.  Every step
// is one of the primitives in rvv_fixedpoint.h, so the whole cell inherits the
// exhaustive check those have against gemmlowp.
template <int kStateIntegerBits>
inline int LstmCellInt16Rvv(const int16_t* input_gate_input,
                            const int16_t* input_modulation_gate_input,
                            const int16_t* forget_gate_input,
                            const int16_t* output_gate_input,
                            const int16_t* prev_state, int size,
                            int16_t* output_state, uint8_t* output_activ) {
  // Deliberately two passes rather than one.  Evaluating all four gates and
  // the output activation in a single body keeps five vectors live across
  // several hundred instructions of fixed-point evaluation, and GCC 13
  // miscompiles that: the results then depend on the optimization level (-O0
  // agrees with gemmlowp, -O1/-O2/-O3 do not, and -O3 differs from -O2).  The
  // same register-allocation fragility was hit once before in this project, in
  // the uint8 depthwise kernel.  Staging the new cell state through the output
  // buffer it has to be written to anyway keeps each body down to a couple of
  // live vectors and costs no extra memory.
  int i = 0;
  while (i < size) {
    const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(size - i));
    const vint16m1_t input_times_input_modulation = FixedPointMul(
        Logistic<3>(__riscv_vle16_v_i16m1(input_gate_input + i, vl), vl),
        Tanh<3>(__riscv_vle16_v_i16m1(input_modulation_gate_input + i, vl), vl),
        vl);
    const vint16m1_t prev_state_times_forget_state = FixedPointMul(
        Logistic<3>(__riscv_vle16_v_i16m1(forget_gate_input + i, vl), vl),
        __riscv_vle16_v_i16m1(prev_state + i, vl), vl);
    // Rescale<kStateIntegerBits> of a Q0 value is a divide by that many bits.
    __riscv_vse16_v_i16m1(
        output_state + i,
        __riscv_vsadd_vv_i16m1(
            RoundingDivideByPot(input_times_input_modulation,
                                kStateIntegerBits, vl),
            prev_state_times_forget_state, vl),
        vl);
    i += static_cast<int>(vl);
  }

  // Pass 2: the output activation.  The output gate is staged through a small
  // stack tile so that nothing stays live across the tanh evaluation either.
  // Holding even one vector across it is enough to break at -O3, while -O2
  // survives -- another reason not to trust the allocator here.
  constexpr int kGateTile = 128;
  int16_t gate_scratch[kGateTile];
  for (int base = 0; base < size; base += kGateTile) {
    const int count = std::min(kGateTile, size - base);
    int j = 0;
    while (j < count) {
      const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(count - j));
      __riscv_vse16_v_i16m1(
          gate_scratch + j,
          Logistic<3>(
              __riscv_vle16_v_i16m1(output_gate_input + base + j, vl), vl),
          vl);
      j += static_cast<int>(vl);
    }
    j = 0;
    while (j < count) {
      const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(count - j));
      // Rescale<3> for the last tanh, exactly as the comment in
      // optimized_ops.h explains; the state stored above is the unrescaled one.
      const vint16m1_t output_activ_int16 = FixedPointMul(
          Tanh<3>(SaturatingShiftLeft(
                      __riscv_vle16_v_i16m1(output_state + base + j, vl),
                      kStateIntegerBits - 3, vl),
                  vl),
          __riscv_vle16_v_i16m1(gate_scratch + j, vl), vl);
      // vqmovn_s16: saturating narrow.  The shift is zero, so no bits are
      // discarded and the rounding mode cannot affect the result.
      const vint8mf2_t narrowed = __riscv_vnclip_wx_i8mf2(
          RoundingDivideByPot(output_activ_int16, 8, vl), 0, vl);
      __riscv_vse8_v_u8mf2(
          output_activ + base + j,
          __riscv_vadd_vx_u8mf2(__riscv_vreinterpret_v_i8mf2_u8mf2(narrowed),
                                128, vl),
          vl);
      j += static_cast<int>(vl);
    }
  }
  return i;
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_ACTIVATION_H_
