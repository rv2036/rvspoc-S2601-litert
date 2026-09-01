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

// Differential test for the RVV int16 fixed-point routines against gemmlowp's
// own scalar implementation -- the very code the kernels being accelerated
// call.  The int16 domain is small enough to test exhaustively, so every one
// of the 65536 inputs is checked for every routine and every integer-bits
// setting LiteRT instantiates.

#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <vector>


#include "fixedpoint/fixedpoint.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_activation.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_fixedpoint.h"

namespace {

namespace rvv = tflite::optimized_ops::rvv;

constexpr int kDomain = 65536;
int failures = 0;

std::vector<int16_t> AllInt16() {
  std::vector<int16_t> values(kDomain);
  for (int i = 0; i < kDomain; ++i) {
    values[i] = static_cast<int16_t>(i - 32768);
  }
  return values;
}

void Compare(const char* name, const std::vector<int16_t>& input,
             const std::vector<int16_t>& want,
             const std::vector<int16_t>& got) {
  int mismatches = 0;
  int first = -1;
  for (int i = 0; i < kDomain; ++i) {
    if (want[i] != got[i]) {
      if (first < 0) first = i;
      ++mismatches;
    }
  }
  if (mismatches != 0) {
    std::printf("FAIL,%s,mismatches=%d,first_input=%d,want=%d,got=%d\n", name,
                mismatches, static_cast<int>(input[first]),
                static_cast<int>(want[first]), static_cast<int>(got[first]));
    ++failures;
  }
}

template <int kIntegerBits>
void TestLogistic(const std::vector<int16_t>& input) {
  using F = gemmlowp::FixedPoint<std::int16_t, kIntegerBits>;
  std::vector<int16_t> want(kDomain), got(kDomain);
  for (int i = 0; i < kDomain; ++i) {
    want[i] = gemmlowp::logistic(F::FromRaw(input[i])).raw();
  }
  for (int i = 0; i < kDomain;) {
    const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(kDomain - i));
    __riscv_vse16_v_i16m1(
        got.data() + i,
        rvv::Logistic<kIntegerBits>(
            __riscv_vle16_v_i16m1(input.data() + i, vl), vl),
        vl);
    i += static_cast<int>(vl);
  }
  char name[64];
  std::snprintf(name, sizeof(name), "logistic_q%d", kIntegerBits);
  Compare(name, input, want, got);
}

template <int kIntegerBits>
void TestTanh(const std::vector<int16_t>& input) {
  using F = gemmlowp::FixedPoint<std::int16_t, kIntegerBits>;
  std::vector<int16_t> want(kDomain), got(kDomain);
  for (int i = 0; i < kDomain; ++i) {
    want[i] = gemmlowp::tanh(F::FromRaw(input[i])).raw();
  }
  for (int i = 0; i < kDomain;) {
    const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(kDomain - i));
    __riscv_vse16_v_i16m1(
        got.data() + i,
        rvv::Tanh<kIntegerBits>(__riscv_vle16_v_i16m1(input.data() + i, vl),
                                vl),
        vl);
    i += static_cast<int>(vl);
  }
  char name[64];
  std::snprintf(name, sizeof(name), "tanh_q%d", kIntegerBits);
  Compare(name, input, want, got);
}

template <int kIntegerBits>
void TestExp(const std::vector<int16_t>& input) {
  using F = gemmlowp::FixedPoint<std::int16_t, kIntegerBits>;
  std::vector<int16_t> want(kDomain), got(kDomain);
  for (int i = 0; i < kDomain; ++i) {
    want[i] = gemmlowp::exp_on_negative_values(F::FromRaw(input[i])).raw();
  }
  for (int i = 0; i < kDomain;) {
    const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(kDomain - i));
    __riscv_vse16_v_i16m1(
        got.data() + i,
        rvv::ExpOnNegativeValues<kIntegerBits>(
            __riscv_vle16_v_i16m1(input.data() + i, vl), vl),
        vl);
    i += static_cast<int>(vl);
  }
  char name[64];
  std::snprintf(name, sizeof(name), "exp_on_negative_values_q%d", kIntegerBits);
  Compare(name, input, want, got);
}

// ---------------------------------------------------------------------------
// The four {Logistic,Tanh}16bitPrecision kernels.
//
// The scalar sides below are transcriptions of the leftover loops in
// optimized_ops.h, which are the reference the Neon blocks are written
// against.  The input domain of a quantized activation is only 256 values
// wide, so it is covered exhaustively for every parameter set.

struct ActivationParams {
  int32_t input_zero_point;
  int32_t input_range_radius;
  int32_t input_multiplier;
  int input_left_shift;
};

const ActivationParams kActivationParams[] = {
    {0, 128, 1652769792, 0},   {128, 100, 1652769792, 1},
    {-128, 64, 1073741824, 2}, {12, 255, 2147483647, 0},
    {-5, 1, 32767, 3},         {200, 300, 800000000, 1},
};

template <typename T, bool kIsTanh>
void TestActivation16bit(const ActivationParams& p, int variant) {
  using FixedPoint4 = gemmlowp::FixedPoint<std::int16_t, 4>;
  using FixedPoint0 = gemmlowp::FixedPoint<std::int16_t, 0>;
  constexpr bool kSigned = std::is_same<T, int8_t>::value;
  constexpr int32_t kOutMin = std::numeric_limits<T>::min();
  constexpr int32_t kOutMax = std::numeric_limits<T>::max();
  constexpr int kResultShift = kIsTanh ? 8 : 7;
  // Tanh/Int8 is the one variant whose range test is inclusive; and the zero
  // point is applied by Logistic/Int8 (subtracted) and Tanh/UInt8 (added).
  constexpr bool kInclusiveRange = kIsTanh && kSigned;
  const int16_t output_zero_point = kSigned ? 128 : 128;
  const int16_t offset = (!kIsTanh && kSigned)    ? -output_zero_point
                         : (kIsTanh && !kSigned)  ? output_zero_point
                                                  : 0;

  const int kSize = 256;
  std::vector<T> input(kSize), want(kSize), got(kSize, static_cast<T>(0));
  for (int i = 0; i < kSize; ++i) {
    input[i] = static_cast<T>(kSigned ? i - 128 : i);
  }
  for (int i = 0; i < kSize; ++i) {
    const int16_t centered =
        static_cast<int16_t>(input[i]) - p.input_zero_point;
    const bool below = kInclusiveRange ? (centered <= -p.input_range_radius)
                                       : (centered < -p.input_range_radius);
    const bool above = kInclusiveRange ? (centered >= p.input_range_radius)
                                       : (centered > p.input_range_radius);
    if (below) {
      want[i] = static_cast<T>(kOutMin);
    } else if (above) {
      want[i] = static_cast<T>(kOutMax);
    } else {
      const int16_t rescaled = gemmlowp::SaturatingRoundingDoublingHighMul(
          static_cast<int16_t>(centered * (1 << p.input_left_shift)),
          static_cast<int16_t>(p.input_multiplier));
      const FixedPoint0 f0 =
          kIsTanh ? gemmlowp::tanh(FixedPoint4::FromRaw(rescaled))
                  : gemmlowp::logistic(FixedPoint4::FromRaw(rescaled));
      int16_t value = gemmlowp::RoundingDivideByPOT(f0.raw(), kResultShift);
      value += offset;
      if (value == kOutMax + 1) value = kOutMax;
      want[i] = static_cast<T>(value);
    }
  }

  rvv::Activation16bitPrecisionRvv<T, kIsTanh, kResultShift, kInclusiveRange>(
      input.data(), kSize, p.input_zero_point, p.input_range_radius,
      static_cast<int16_t>(p.input_multiplier), p.input_left_shift, offset,
      got.data());

  int mismatches = 0, first = -1;
  for (int i = 0; i < kSize; ++i) {
    if (want[i] != got[i]) {
      if (first < 0) first = i;
      ++mismatches;
    }
  }
  if (mismatches != 0) {
    std::printf("FAIL,%s%s,variant=%d,mismatches=%d,input=%d,want=%d,got=%d\n",
                kIsTanh ? "tanh16bit_" : "logistic16bit_",
                kSigned ? "int8" : "uint8", variant, mismatches,
                static_cast<int>(input[first]), static_cast<int>(want[first]),
                static_cast<int>(got[first]));
    ++failures;
  }
}

// The int16 entry points, exhaustively over the whole input domain.
void TestLogisticInt16(const std::vector<int16_t>& input) {
  using F0 = gemmlowp::FixedPoint<std::int16_t, 0>;
  using F3 = gemmlowp::FixedPoint<std::int16_t, 3>;
  std::vector<int16_t> want(kDomain), got(kDomain);
  for (int i = 0; i < kDomain; ++i) {
    want[i] = F0(gemmlowp::logistic(F3::FromRaw(input[i]))).raw();
  }
  rvv::LogisticInt16Rvv(input.data(), kDomain, got.data());
  Compare("logistic_int16_entry", input, want, got);
}

void TestTanhInt16(const std::vector<int16_t>& input, int input_left_shift) {
  using F0 = gemmlowp::FixedPoint<std::int16_t, 0>;
  using F3 = gemmlowp::FixedPoint<std::int16_t, 3>;
  std::vector<int16_t> want(kDomain), got(kDomain);
  for (int i = 0; i < kDomain; ++i) {
    const int16_t raw =
        input_left_shift == 1
            ? gemmlowp::SaturatingRoundingMultiplyByPOT<1>(input[i])
            : input[i];
    want[i] = F0(gemmlowp::tanh(F3::FromRaw(raw))).raw();
  }
  rvv::TanhInt16Rvv(input.data(), kDomain, input_left_shift, got.data());
  Compare(input_left_shift == 1 ? "tanh_int16_entry_shift1"
                                : "tanh_int16_entry_shift0",
          input, want, got);
}

// ---------------------------------------------------------------------------
// LstmCell.

template <int kStateIntegerBits>
void TestLstmCell(int size, int variant) {
  using F0 = gemmlowp::FixedPoint<std::int16_t, 0>;
  using F3 = gemmlowp::FixedPoint<std::int16_t, 3>;
  using FS = gemmlowp::FixedPoint<std::int16_t, kStateIntegerBits>;

  uint32_t state = 987u + variant * 17u;
  auto next16 = [&state]() {
    state = state * 1664525u + 1013904223u;
    return static_cast<int16_t>((state >> 8) & 0xffff);
  };
  std::vector<int16_t> input_gate(size), modulation(size), forget(size),
      output_gate(size), prev_state(size);
  for (int i = 0; i < size; ++i) {
    input_gate[i] = next16();
    modulation[i] = next16();
    forget[i] = next16();
    output_gate[i] = next16();
    prev_state[i] = next16();
  }
  std::vector<int16_t> want_state(size), got_state(size);
  std::vector<uint8_t> want_activ(size), got_activ(size);

  for (int i = 0; i < size; ++i) {
    const F0 input_gate_output = gemmlowp::logistic(F3::FromRaw(input_gate[i]));
    const F0 modulation_output = gemmlowp::tanh(F3::FromRaw(modulation[i]));
    const F0 forget_output = gemmlowp::logistic(F3::FromRaw(forget[i]));
    const F0 output_gate_output =
        gemmlowp::logistic(F3::FromRaw(output_gate[i]));
    const F0 input_times_modulation = input_gate_output * modulation_output;
    const FS previous = FS::FromRaw(prev_state[i]);
    const FS previous_times_forget = forget_output * previous;
    const FS new_state = gemmlowp::SaturatingAdd(
        gemmlowp::Rescale<kStateIntegerBits>(input_times_modulation),
        previous_times_forget);
    const F3 new_state_f3 = gemmlowp::Rescale<3>(new_state);
    const F0 output_activ = output_gate_output * gemmlowp::tanh(new_state_f3);
    want_state[i] = new_state.raw();
    const int16_t rescaled =
        gemmlowp::RoundingDivideByPOT(output_activ.raw(), 8);
    const int8_t saturated = static_cast<int8_t>(
        std::min<int16_t>(127, std::max<int16_t>(-128, rescaled)));
    want_activ[i] = static_cast<uint8_t>(128 + saturated);
  }

  rvv::LstmCellInt16Rvv<kStateIntegerBits>(
      input_gate.data(), modulation.data(), forget.data(), output_gate.data(),
      prev_state.data(), size, got_state.data(), got_activ.data());

  bool ok = true;
  for (int i = 0; i < size; ++i) {
    if (want_state[i] != got_state[i] || want_activ[i] != got_activ[i]) {
      if (ok) {
        std::printf(
            "FAIL,lstm_cell_q%d,variant=%d,index=%d,want_state=%d,"
            "got_state=%d,want_activ=%d,got_activ=%d\n",
            kStateIntegerBits, variant, i, static_cast<int>(want_state[i]),
            static_cast<int>(got_state[i]), static_cast<int>(want_activ[i]),
            static_cast<int>(got_activ[i]));
        ++failures;
      }
      ok = false;
    }
  }
}

}  // namespace

int main() {
  const std::vector<int16_t> input = AllInt16();
  // The integer-bits settings LiteRT instantiates: Q3 for the int16 activation
  // kernels and LstmCell, Q4 for Logistic16bitPrecision / Tanh16bitPrecision,
  // plus the Q4/Q5 exponentials tanh reaches through ExactMulByPot<1>.
  TestExp<3>(input);
  TestExp<4>(input);
  TestExp<5>(input);
  TestLogistic<3>(input);
  TestLogistic<4>(input);
  TestTanh<3>(input);
  TestTanh<4>(input);
  TestLogisticInt16(input);
  TestTanhInt16(input, 0);
  TestTanhInt16(input, 1);
  for (int variant = 0;
       variant < static_cast<int>(sizeof(kActivationParams) /
                                  sizeof(kActivationParams[0]));
       ++variant) {
    const ActivationParams& p = kActivationParams[variant];
    TestActivation16bit<int8_t, false>(p, variant);
    TestActivation16bit<uint8_t, false>(p, variant);
    TestActivation16bit<int8_t, true>(p, variant);
    TestActivation16bit<uint8_t, true>(p, variant);
  }
  // StateIntegerBits values LiteRT instantiates LstmCell with, over sizes that
  // straddle the vector-length boundaries for VLEN 128/256/512.
  int lstm_variant = 0;
  for (int size : {1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 129, 1024}) {
    TestLstmCell<4>(size, lstm_variant);
    TestLstmCell<3>(size, lstm_variant);
    TestLstmCell<5>(size, lstm_variant);
    ++lstm_variant;
  }
  if (failures == 0) {
    std::printf("ALL_PASS\n");
    return 0;
  }
  std::printf("FAILURES,%d\n", failures);
  return 1;
}
