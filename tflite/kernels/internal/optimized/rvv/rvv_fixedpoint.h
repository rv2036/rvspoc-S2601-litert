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

#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_FIXEDPOINT_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_FIXEDPOINT_H_

// RVV 1.0 port of the int16 gemmlowp fixed-point routines that LiteRT's
// logistic, tanh and LSTM kernels evaluate.
//
// gemmlowp expresses those routines once, generically over a SIMD raw type,
// and specializes a handful of primitives per ISA (fixedpoint_neon.h,
// fixedpoint_sse.h, ...).  That mechanism is not reusable here: RVV vector
// types are sizeless, so they cannot be the `tRawType` member of the
// FixedPoint class template.  The algorithms are therefore transcribed
// directly, one RVV routine per gemmlowp routine, in the same order and with
// the same intermediate roundings, so results are bit-identical to the scalar
// path rather than merely close.  rvv_fixedpoint_test.cc checks that against
// gemmlowp itself.
//
// Two roundings need care, because RVV's fixed-point instructions round
// halfway cases *up* while gemmlowp rounds them away from zero:
//
//   * vsmul is exactly SaturatingRoundingDoublingHighMul.  The two agree on
//     every input including the halfway ones: for a product -s with
//     s = 2^15 q + r, gemmlowp yields -(q + [r >= 2^14+1]) and so does
//     round-to-nearest-up.  It also saturates the same single overflow case.
//   * vssra is *not* RoundingDivideByPOT.  gemmlowp keeps a negative exact
//     half at the lower quotient; round-to-nearest-up raises it.  Saturating
//     subtraction of one from the negative lanes before the shift moves
//     exactly that tie and nothing else, the same correction the int32
//     requantizers in rvv_common.h use.
//
// LMUL is 1 throughout.  These kernels are not on the critical path of any
// contest model, and the expression graph keeps many values live at once;
// GCC 13 has been observed in this project to mis-spill wide RVV live ranges,
// so the register budget is kept generous on purpose.

#include <cstdint>

#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

namespace tflite {
namespace optimized_ops {
namespace rvv {

// Reproduces gemmlowp::RescaleConstantInitializer<FixedPoint<int16_t, _>>:
// the int32 constants in fixedpoint.h are rounded down to int16 with
// RoundingDivideByPOT by 16.  Deriving them here keeps the literals identical
// to gemmlowp's, so the two cannot drift apart.
constexpr int16_t RescaleConstantToInt16(int32_t value) {
  return static_cast<int16_t>(
      (value >> 16) +
      (((value & 0xffff) > (0x7fff + (value < 0 ? 1 : 0))) ? 1 : 0));
}

#if defined(__riscv_vector)

// --- primitives -----------------------------------------------------------

// gemmlowp::SaturatingRoundingDoublingHighMul for int16.
inline vint16m1_t FixedPointMul(vint16m1_t a, vint16m1_t b, size_t vl) {
  return __riscv_vsmul_vv_i16m1(a, b, vl);
}

inline vint16m1_t FixedPointMul(vint16m1_t a, int16_t b, size_t vl) {
  return __riscv_vsmul_vx_i16m1(a, b, vl);
}

// gemmlowp::RoundingDivideByPOT for int16.
inline vint16m1_t RoundingDivideByPot(vint16m1_t x, int exponent, size_t vl) {
  if (exponent <= 0) return x;
  const vbool16_t negative = __riscv_vmslt_vx_i16m1_b16(x, 0, vl);
  return __riscv_vssra_vx_i16m1(
      __riscv_vssub_vx_i16m1_m(negative, x, 1, vl), exponent, vl);
}

// gemmlowp::SaturatingRoundingMultiplyByPOT for a positive exponent.
inline vint16m1_t SaturatingShiftLeft(vint16m1_t x, int exponent, size_t vl) {
  if (exponent <= 0) return RoundingDivideByPot(x, -exponent, vl);
  const int16_t threshold =
      static_cast<int16_t>((1 << (15 - exponent)) - 1);
  const vbool16_t too_high = __riscv_vmsgt_vx_i16m1_b16(x, threshold, vl);
  const vbool16_t too_low =
      __riscv_vmslt_vx_i16m1_b16(x, static_cast<int16_t>(-threshold), vl);
  vint16m1_t result = __riscv_vsll_vx_i16m1(x, exponent, vl);
  result = __riscv_vmerge_vxm_i16m1(result, int16_t{INT16_MAX}, too_high, vl);
  return __riscv_vmerge_vxm_i16m1(result, int16_t{INT16_MIN}, too_low, vl);
}

// gemmlowp::RoundingHalfSum for int16: (a + b) / 2 with halfway cases rounded
// away from zero.  Widening keeps the sum exact, which both makes the sign
// test unambiguous and removes any dependence on vxrm.
inline vint16m1_t RoundingHalfSum(vint16m1_t a, vint16m1_t b, size_t vl) {
  const vint32m2_t sum = __riscv_vwadd_vv_i32m2(a, b, vl);
  vint32m2_t half =
      __riscv_vsra_vx_i32m2(__riscv_vadd_vx_i32m2(sum, 1, vl), 1, vl);
  const vbool16_t negative_odd = __riscv_vmand_mm_b16(
      __riscv_vmslt_vx_i32m2_b16(sum, 0, vl),
      __riscv_vmsne_vx_i32m2_b16(__riscv_vand_vx_i32m2(sum, 1, vl), 0, vl), vl);
  half = __riscv_vsub_vx_i32m2_m(negative_odd, half, 1, vl);
  return __riscv_vncvt_x_x_w_i16m1(half, vl);
}

// --- exp ------------------------------------------------------------------

// gemmlowp::exp_on_interval_between_negative_one_quarter_and_0_excl, on Q0.
inline vint16m1_t ExpOnIntervalBetweenNegativeOneQuarterAndZero(vint16m1_t a,
                                                               size_t vl) {
  constexpr int16_t kConstantTerm = RescaleConstantToInt16(1895147668);
  constexpr int16_t kConstantOneOverThree = RescaleConstantToInt16(715827883);
  // Taylor expansion around -1/8; in Q0 that offset is 1 << 12.
  const vint16m1_t x = __riscv_vadd_vx_i16m1(a, int16_t{1} << 12, vl);
  const vint16m1_t x2 = FixedPointMul(x, x, vl);
  const vint16m1_t x3 = FixedPointMul(x2, x, vl);
  const vint16m1_t x4 = FixedPointMul(x2, x2, vl);
  const vint16m1_t x4_over_4 = RoundingDivideByPot(x4, 2, vl);
  const vint16m1_t series = RoundingDivideByPot(
      __riscv_vadd_vv_i16m1(
          FixedPointMul(__riscv_vadd_vv_i16m1(x4_over_4, x3, vl),
                        kConstantOneOverThree, vl),
          x2, vl),
      1, vl);
  return __riscv_vsadd_vx_i16m1(
      FixedPointMul(__riscv_vadd_vv_i16m1(x, series, vl), kConstantTerm, vl),
      kConstantTerm, vl);
}

// One step of gemmlowp's GEMMLOWP_EXP_BARREL_SHIFTER.  A function template
// rather than a lambda: RVV vector types are sizeless, and a lambda capture of
// one is not something to rely on.
template <int kIntegerBits, int kExponent, int32_t kMultiplierInt32>
inline vint16m1_t ExpBarrelShifter(vint16m1_t result, vint16m1_t remainder,
                                   size_t vl) {
  if constexpr (kIntegerBits > kExponent) {
    constexpr int16_t kMultiplier = RescaleConstantToInt16(kMultiplierInt32);
    constexpr int16_t kBit =
        static_cast<int16_t>(int32_t{1} << (15 - kIntegerBits + kExponent));
    const vbool16_t selected = __riscv_vmsne_vx_i16m1_b16(
        __riscv_vand_vx_i16m1(remainder, kBit, vl), 0, vl);
    return __riscv_vmerge_vvm_i16m1(
        result, FixedPointMul(result, kMultiplier, vl), selected, vl);
  } else {
    (void)remainder;
    (void)vl;
    return result;
  }
}

// gemmlowp::exp_on_negative_values for Q<kIntegerBits> input, Q0 result.
template <int kIntegerBits>
inline vint16m1_t ExpOnNegativeValues(vint16m1_t a, size_t vl) {
  constexpr int kFractionalBits = 15 - kIntegerBits;
  constexpr int16_t kOneQuarter = int16_t{1} << (kFractionalBits - 2);
  constexpr int16_t kMask = static_cast<int16_t>(kOneQuarter - 1);

  const vint16m1_t a_mod_quarter_minus_one_quarter = __riscv_vsub_vx_i16m1(
      __riscv_vand_vx_i16m1(a, kMask, vl), kOneQuarter, vl);
  vint16m1_t result = ExpOnIntervalBetweenNegativeOneQuarterAndZero(
      SaturatingShiftLeft(a_mod_quarter_minus_one_quarter, kIntegerBits, vl),
      vl);
  const vint16m1_t remainder =
      __riscv_vsub_vv_i16m1(a_mod_quarter_minus_one_quarter, a, vl);

  // The barrel shifter: multiply in exp(-2^k) for every set bit of the
  // remainder.  Exactly gemmlowp's GEMMLOWP_EXP_BARREL_SHIFTER, with the same
  // Q0 constants and the same `kIntegerBits > Exponent` guard.
  result = ExpBarrelShifter<kIntegerBits, -2, 1672461947>(  // exp(-1/4)
      result, remainder, vl);
  result = ExpBarrelShifter<kIntegerBits, -1, 1302514674>(  // exp(-1/2)
      result, remainder, vl);
  result = ExpBarrelShifter<kIntegerBits, 0, 790015084>(  // exp(-1)
      result, remainder, vl);
  result = ExpBarrelShifter<kIntegerBits, 1, 290630308>(  // exp(-2)
      result, remainder, vl);
  result = ExpBarrelShifter<kIntegerBits, 2, 39332535>(  // exp(-4)
      result, remainder, vl);
  result = ExpBarrelShifter<kIntegerBits, 3, 720401>(  // exp(-8)
      result, remainder, vl);
  result = ExpBarrelShifter<kIntegerBits, 4, 242>(  // exp(-16)
      result, remainder, vl);

  if (kIntegerBits > 5) {
    constexpr int32_t kClampB = kIntegerBits > 5 ? 36 - kIntegerBits : 0;
    const int16_t clamp = RescaleConstantToInt16(-(int32_t{1} << kClampB));
    result = __riscv_vmerge_vxm_i16m1(
        result, 0, __riscv_vmslt_vx_i16m1_b16(a, clamp, vl), vl);
  }
  // exp(0) is one exactly; Q0 One() is INT16_MAX.
  return __riscv_vmerge_vxm_i16m1(
      result, int16_t{INT16_MAX}, __riscv_vmseq_vx_i16m1_b16(a, 0, vl),
      vl);
}

// --- reciprocal helpers ---------------------------------------------------

// The shared Newton-Raphson body of gemmlowp's
// one_over_one_plus_x_for_x_in_0_1 and one_minus_x_over_one_plus_x_for_x_in_0_1:
// both compute the same Q2 `x`, and differ only in how they finish.
inline vint16m1_t NewtonRaphsonReciprocalQ2(vint16m1_t a, size_t vl) {
  constexpr int16_t kFortyEightOverSeventeen =
      RescaleConstantToInt16(1515870810);
  constexpr int16_t kNegThirtyTwoOverSeventeen =
      RescaleConstantToInt16(-1010580540);
  constexpr int16_t kQ2One = int16_t{1} << 13;

  const vint16m1_t half_denominator =
      RoundingHalfSum(a, __riscv_vmv_v_x_i16m1(int16_t{INT16_MAX}, vl), vl);
  vint16m1_t x = __riscv_vadd_vx_i16m1(
      FixedPointMul(half_denominator, kNegThirtyTwoOverSeventeen, vl),
      kFortyEightOverSeventeen, vl);
  for (int i = 0; i < 3; ++i) {
    const vint16m1_t one_minus_half_denominator_times_x = __riscv_vsub_vv_i16m1(
        __riscv_vmv_v_x_i16m1(kQ2One, vl),
        FixedPointMul(half_denominator, x, vl), vl);
    // x * one_minus is Q4; Rescale<2> shifts it back by two bits.
    x = __riscv_vadd_vv_i16m1(
        x,
        SaturatingShiftLeft(
            FixedPointMul(x, one_minus_half_denominator_times_x, vl), 2, vl),
        vl);
  }
  return x;
}

// gemmlowp::one_over_one_plus_x_for_x_in_0_1: Q2 -> Q1 (ExactMulByPot<-1>)
// -> Q0 (Rescale<0>), i.e. a single saturating shift left by one.
inline vint16m1_t OneOverOnePlusXForXInZeroOne(vint16m1_t a, size_t vl) {
  return SaturatingShiftLeft(NewtonRaphsonReciprocalQ2(a, vl), 1, vl);
}

// gemmlowp::one_minus_x_over_one_plus_x_for_x_in_0_1: Rescale<0>(x - Q2One).
inline vint16m1_t OneMinusXOverOnePlusXForXInZeroOne(vint16m1_t a, size_t vl) {
  constexpr int16_t kQ2One = int16_t{1} << 13;
  return SaturatingShiftLeft(
      __riscv_vsub_vx_i16m1(NewtonRaphsonReciprocalQ2(a, vl), kQ2One, vl), 2,
      vl);
}

// --- logistic and tanh ----------------------------------------------------

// gemmlowp::logistic for Q<kIntegerBits> input, Q0 result.
template <int kIntegerBits>
inline vint16m1_t Logistic(vint16m1_t a, size_t vl) {
  constexpr int16_t kOneHalf = RescaleConstantToInt16(int32_t{1} << 30);
  const vbool16_t positive = __riscv_vmsgt_vx_i16m1_b16(a, 0, vl);
  const vbool16_t zero = __riscv_vmseq_vx_i16m1_b16(a, 0, vl);
  const vint16m1_t abs_input =
      __riscv_vmerge_vvm_i16m1(__riscv_vneg_v_i16m1(a, vl), a, positive, vl);
  const vint16m1_t result_if_positive = OneOverOnePlusXForXInZeroOne(
      ExpOnNegativeValues<kIntegerBits>(__riscv_vneg_v_i16m1(abs_input, vl),
                                        vl),
      vl);
  const vint16m1_t result_if_negative = __riscv_vsub_vv_i16m1(
      __riscv_vmv_v_x_i16m1(int16_t{INT16_MAX}, vl), result_if_positive, vl);
  const vint16m1_t selected = __riscv_vmerge_vvm_i16m1(
      result_if_negative, result_if_positive, positive, vl);
  return __riscv_vmerge_vxm_i16m1(selected, kOneHalf, zero, vl);
}

// gemmlowp::tanh for Q<kIntegerBits> input, Q0 result.  ExactMulByPot<1> only
// reinterprets the value with one more integer bit, so the exponential is
// evaluated at kIntegerBits + 1.
template <int kIntegerBits>
inline vint16m1_t Tanh(vint16m1_t a, size_t vl) {
  const vbool16_t negative = __riscv_vmslt_vx_i16m1_b16(a, 0, vl);
  const vbool16_t zero = __riscv_vmseq_vx_i16m1_b16(a, 0, vl);
  const vint16m1_t n =
      __riscv_vmerge_vvm_i16m1(__riscv_vneg_v_i16m1(a, vl), a, negative, vl);
  const vint16m1_t t = OneMinusXOverOnePlusXForXInZeroOne(
      ExpOnNegativeValues<kIntegerBits + 1>(n, vl), vl);
  const vint16m1_t selected =
      __riscv_vmerge_vvm_i16m1(t, __riscv_vneg_v_i16m1(t, vl), negative, vl);
  return __riscv_vmerge_vxm_i16m1(selected, 0, zero, vl);
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_FIXEDPOINT_H_
