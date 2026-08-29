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
#include "tflite/kernels/internal/optimized/rvv_ops.h"

#include "tflite/kernels/internal/common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

namespace tflite {
namespace optimized_ops {
namespace {

#if defined(__riscv_vector)

constexpr size_t kTestSize = 37;

float Clamp(float value, float lower, float upper) {
  return std::min(upper, std::max(lower, value));
}

template <typename T, typename U>
T Clamp(U value, T lower, T upper) {
  return std::min(upper, std::max(lower, static_cast<T>(value)));
}

TEST(RvvOpsTest, ElementwiseKernelsHandleTailAndClamping) {
  std::array<float, kTestSize> lhs;
  std::array<float, kTestSize> rhs;
  std::array<float, kTestSize> output;
  for (size_t i = 0; i < kTestSize; ++i) {
    lhs[i] = static_cast<float>(static_cast<int>(i) - 18) * 0.25f;
    rhs[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * 0.5f;
  }

  rvv::AddFloat(kTestSize, lhs.data(), rhs.data(), -2.0f, 3.0f,
                output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i], Clamp(lhs[i] + rhs[i], -2.0f, 3.0f));
  }

  rvv::AddScalarFloat(kTestSize, 0.75f, lhs.data(), -1.0f, 2.0f,
                      output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i], Clamp(lhs[i] + 0.75f, -1.0f, 2.0f));
  }

  rvv::MulFloat(kTestSize, lhs.data(), rhs.data(), -4.0f, 4.0f,
                output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i], Clamp(lhs[i] * rhs[i], -4.0f, 4.0f));
  }

  rvv::MulScalarFloat(kTestSize, -1.25f, lhs.data(), -3.0f, 3.0f,
                      output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i], Clamp(lhs[i] * -1.25f, -3.0f, 3.0f));
  }
}

TEST(RvvOpsTest, Int32MultiplyHandlesTailAndClamping) {
  std::array<int32_t, kTestSize> lhs;
  std::array<int32_t, kTestSize> rhs;
  std::array<int32_t, kTestSize> output;
  for (size_t i = 0; i < kTestSize; ++i) {
    lhs[i] = static_cast<int32_t>(i) - 18;
    rhs[i] = static_cast<int32_t>(i % 7) - 3;
  }

  rvv::MulInt32(kTestSize, lhs.data(), rhs.data(), -20, 20, output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], std::min(20, std::max(-20, lhs[i] * rhs[i])));
  }
}

TEST(RvvOpsTest, QuantizedUint8ArithmeticMatchesScalar) {
  std::array<uint8_t, kTestSize> lhs;
  std::array<uint8_t, kTestSize> rhs;
  std::array<uint8_t, kTestSize> output;
  for (size_t i = 0; i < kTestSize; ++i) {
    lhs[i] = static_cast<uint8_t>((i * 43 + 11) & 255);
    rhs[i] = static_cast<uint8_t>((i * 71 + 29) & 255);
  }
  constexpr int32_t kInput1Multiplier = 1879048192;
  constexpr int kInput1Shift = -2;
  constexpr int32_t kInput2Multiplier = 1610612736;
  constexpr int kInput2Shift = -3;
  constexpr int32_t kOutputMultiplier = 1342177280;
  constexpr int kOutputShift = -4;
  constexpr int kInput1Offset = -123;
  constexpr int kInput2Offset = -117;
  constexpr int kLeftShift = 2;
  constexpr int kOutputOffset = 129;
  constexpr int kOutputMin = 7;
  constexpr int kOutputMax = 241;

  auto expected_add = [&](uint8_t a, uint8_t b) {
    const int32_t scaled_a = tflite::MultiplyByQuantizedMultiplier(
        (static_cast<int32_t>(a) + kInput1Offset) * (1 << kLeftShift),
        kInput1Multiplier, kInput1Shift);
    const int32_t scaled_b = tflite::MultiplyByQuantizedMultiplier(
        (static_cast<int32_t>(b) + kInput2Offset) * (1 << kLeftShift),
        kInput2Multiplier, kInput2Shift);
    int32_t value = tflite::MultiplyByQuantizedMultiplier(
                        scaled_a + scaled_b, kOutputMultiplier, kOutputShift) +
                    kOutputOffset;
    return static_cast<uint8_t>(
        std::min(kOutputMax, std::max(kOutputMin, value)));
  };
  rvv::AddUint8(kTestSize, lhs.data(), rhs.data(), kInput1Offset,
                kInput2Offset, kLeftShift, kInput1Multiplier, kInput1Shift,
                kInput2Multiplier, kInput2Shift, kOutputMultiplier,
                kOutputShift, kOutputOffset, kOutputMin, kOutputMax,
                output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], expected_add(lhs[i], rhs[i]));
  }
  rvv::AddScalarUint8(
      kTestSize, lhs[5], rhs.data(), kInput1Offset, kInput2Offset, kLeftShift,
      kInput1Multiplier, kInput1Shift, kInput2Multiplier, kInput2Shift,
      kOutputMultiplier, kOutputShift, kOutputOffset, kOutputMin, kOutputMax,
      output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], expected_add(lhs[5], rhs[i]));
  }

  auto expected_mul = [&](uint8_t a, uint8_t b) {
    const int32_t product = (static_cast<int32_t>(a) + kInput1Offset) *
                            (static_cast<int32_t>(b) + kInput2Offset);
    int32_t value = tflite::MultiplyByQuantizedMultiplier(
                        product, kOutputMultiplier, kOutputShift) +
                    kOutputOffset;
    return static_cast<uint8_t>(
        std::min(kOutputMax, std::max(kOutputMin, value)));
  };
  rvv::MulUint8(kTestSize, lhs.data(), rhs.data(), kInput1Offset,
                kInput2Offset, kOutputMultiplier, kOutputShift, kOutputOffset,
                kOutputMin, kOutputMax, output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], expected_mul(lhs[i], rhs[i]));
  }
  rvv::MulScalarUint8(kTestSize, lhs[9], rhs.data(), kInput1Offset,
                      kInput2Offset, kOutputMultiplier, kOutputShift,
                      kOutputOffset, kOutputMin, kOutputMax, output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], expected_mul(lhs[9], rhs[i]));
  }
}

TEST(RvvOpsTest, HardSwishMatchesScalarFormula) {
  std::array<float, kTestSize> input;
  std::array<float, kTestSize> output;
  for (size_t i = 0; i < kTestSize; ++i) {
    input[i] = static_cast<float>(static_cast<int>(i) - 18) * 0.25f;
  }

  rvv::HardSwishFloat(kTestSize, input.data(), output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    const float expected =
        input[i] * std::min(6.0f, std::max(0.0f, input[i] + 3.0f)) *
        (1.0f / 6.0f);
    EXPECT_NEAR(output[i], expected, 1e-6f);
  }
}

TEST(RvvOpsTest, PReluKernelsHandleTail) {
  std::array<float, kTestSize> input;
  std::array<float, kTestSize> alpha;
  std::array<float, kTestSize> output;
  for (size_t i = 0; i < kTestSize; ++i) {
    input[i] = static_cast<float>(static_cast<int>(i) - 18) * 0.25f;
    alpha[i] = 0.05f * static_cast<float>((i % 5) + 1);
  }

  rvv::PReluScalarFloat(kTestSize, 0.2f, input.data(), output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i], input[i] >= 0.0f ? input[i] : input[i] * 0.2f);
  }

  rvv::PReluFloat(kTestSize, alpha.data(), input.data(), output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i],
                    input[i] >= 0.0f ? input[i] : input[i] * alpha[i]);
  }
}

TEST(RvvOpsTest, Int8MinMaxKernelsHandleTail) {
  std::array<int8_t, kTestSize> lhs;
  std::array<int8_t, kTestSize> rhs;
  std::array<int8_t, kTestSize> output;
  for (size_t i = 0; i < kTestSize; ++i) {
    lhs[i] = static_cast<int8_t>(static_cast<int>(i) - 18);
    rhs[i] = static_cast<int8_t>(12 - static_cast<int>(i));
  }

  rvv::MaximumInt8(kTestSize, lhs.data(), rhs.data(), output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], std::max(lhs[i], rhs[i]));
  }
  rvv::MaximumScalarInt8(kTestSize, 3, lhs.data(), output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], std::max<int8_t>(lhs[i], 3));
  }
  rvv::MinimumInt8(kTestSize, lhs.data(), rhs.data(), output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], std::min(lhs[i], rhs[i]));
  }
  rvv::MinimumScalarInt8(kTestSize, -3, lhs.data(), output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], std::min<int8_t>(lhs[i], -3));
  }

  auto accumulator = lhs;
  rvv::MaximumInt8InPlace(kTestSize, rhs.data(), accumulator.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(accumulator[i], std::max(lhs[i], rhs[i]));
  }
  rvv::ClampInt8(kTestSize, accumulator.data(), -7, 9, output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i],
              std::min<int8_t>(9, std::max<int8_t>(-7, accumulator[i])));
  }
}

TEST(RvvOpsTest, Int8PoolingAccumulatorHandlesTail) {
  std::array<int8_t, kTestSize> input;
  std::array<int32_t, kTestSize> accumulator;
  for (size_t i = 0; i < kTestSize; ++i) {
    input[i] = static_cast<int8_t>(static_cast<int>(i % 19) - 9);
    accumulator[i] = static_cast<int32_t>(i) * 13 - 100;
  }
  const auto initial = accumulator;

  rvv::AccumulateInt8ToInt32(kTestSize, input.data(), accumulator.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(accumulator[i], initial[i] + input[i]);
  }
}

TEST(RvvOpsTest, Int8MultiplyWideningHandlesTail) {
  std::array<int8_t, kTestSize> lhs;
  std::array<int8_t, kTestSize> rhs;
  std::array<int32_t, kTestSize> output;
  for (size_t i = 0; i < kTestSize; ++i) {
    lhs[i] = static_cast<int8_t>(static_cast<int>(i) - 18);
    rhs[i] = static_cast<int8_t>(static_cast<int>(i % 13) - 6);
  }
  rvv::MultiplyInt8ToInt32(kTestSize, lhs.data(), 7, rhs.data(), -4,
                           output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], (static_cast<int32_t>(lhs[i]) + 7) *
                             (static_cast<int32_t>(rhs[i]) - 4));
  }
  rvv::MultiplyScalarInt8ToInt32(kTestSize, -11, rhs.data(), 3,
                                 output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], -11 * (static_cast<int32_t>(rhs[i]) + 3));
  }
  rvv::WidenInt8ToInt32(kTestSize, lhs.data(), -17, output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], static_cast<int32_t>(lhs[i]) - 17);
  }
}

TEST(RvvOpsTest, QuantizedRowSumsHandleTailAndStride) {
  constexpr int kRows = 5;
  constexpr int kStride = 41;
  std::array<int8_t, kRows * kStride> input_i8;
  std::array<uint8_t, kRows * kStride> input_u8;
  std::array<int32_t, kTestSize> output;
  for (size_t i = 0; i < input_i8.size(); ++i) {
    input_i8[i] = static_cast<int8_t>(static_cast<int>(i % 29) - 14);
    input_u8[i] = static_cast<uint8_t>((i * 7) % 251);
  }

  rvv::SumInt8Rows(kTestSize, input_i8.data(), kRows, kStride,
                   output.data());
  for (size_t column = 0; column < kTestSize; ++column) {
    int32_t expected = 0;
    for (int row = 0; row < kRows; ++row) {
      expected += input_i8[row * kStride + column];
    }
    EXPECT_EQ(output[column], expected);
  }
  rvv::SumUint8Rows(kTestSize, input_u8.data(), kRows, kStride,
                    output.data());
  for (size_t column = 0; column < kTestSize; ++column) {
    int32_t expected = 0;
    for (int row = 0; row < kRows; ++row) {
      expected += input_u8[row * kStride + column];
    }
    EXPECT_EQ(output[column], expected);
  }
}

TEST(RvvOpsTest, Uint8PoolingPrimitivesHandleTail) {
  std::array<uint8_t, kTestSize> input;
  std::array<uint8_t, kTestSize> accumulator;
  std::array<uint8_t, kTestSize> output;
  for (size_t i = 0; i < kTestSize; ++i) {
    input[i] = static_cast<uint8_t>((i * 17) % 251);
    accumulator[i] = static_cast<uint8_t>((i * 11) % 239);
  }
  const auto initial = accumulator;

  rvv::MaximumUint8InPlace(kTestSize, input.data(), accumulator.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(accumulator[i], std::max(input[i], initial[i]));
  }
  rvv::ClampUint8(kTestSize, accumulator.data(), 37, 193, output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i],
              std::min<uint8_t>(193, std::max<uint8_t>(37, accumulator[i])));
  }

  std::array<uint32_t, kTestSize> sum;
  for (size_t i = 0; i < kTestSize; ++i) {
    sum[i] = static_cast<uint32_t>(i) * 23;
  }
  const auto initial_sum = sum;
  rvv::AccumulateUint8ToUint32(kTestSize, input.data(), sum.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(sum[i], initial_sum[i] + input[i]);
  }
}

TEST(RvvOpsTest, DequantizeKernelsHandleTail) {
  std::array<int8_t, kTestSize> input_i8;
  std::array<uint8_t, kTestSize> input_u8;
  std::array<int16_t, kTestSize> input_i16;
  std::array<float, kTestSize> output;
  for (size_t i = 0; i < kTestSize; ++i) {
    input_i8[i] = static_cast<int8_t>(static_cast<int>(i) - 18);
    input_u8[i] = static_cast<uint8_t>((i * 17) % 251);
    input_i16[i] = static_cast<int16_t>(static_cast<int>(i) * 29 - 400);
  }

  rvv::DequantizeInt8(kTestSize, input_i8.data(), -3, 0.125f, output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i],
                    (static_cast<int32_t>(input_i8[i]) + 3) * 0.125f);
  }
  rvv::DequantizeUint8(kTestSize, input_u8.data(), 127, 0.25f,
                       output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i],
                    (static_cast<int32_t>(input_u8[i]) - 127) * 0.25f);
  }
  rvv::DequantizeInt16(kTestSize, input_i16.data(), 11, 0.0625f,
                       output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i],
                    (static_cast<int32_t>(input_i16[i]) - 11) * 0.0625f);
  }
}

TEST(RvvOpsTest, DepthwisePrimitivesHandleTail) {
  std::array<float, kTestSize> input;
  std::array<float, kTestSize> filter;
  std::array<float, kTestSize> accumulator;
  for (size_t i = 0; i < kTestSize; ++i) {
    input[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.25f;
    filter[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.125f;
    accumulator[i] = static_cast<float>(i) * 0.0625f;
  }
  const auto initial = accumulator;

  rvv::MulAddFloat(kTestSize, input.data(), filter.data(), accumulator.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(accumulator[i], initial[i] + input[i] * filter[i]);
  }

  const auto after_elementwise = accumulator;
  rvv::MulAddScalarFloat(kTestSize, input.data(), 0.375f,
                         accumulator.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(accumulator[i],
                    after_elementwise[i] + input[i] * 0.375f);
  }

  std::array<float, kTestSize> output;
  rvv::ClampFloat(kTestSize, accumulator.data(), -1.0f, 1.0f,
                  output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i], Clamp(accumulator[i], -1.0f, 1.0f));
  }

  rvv::CopyFloat(kTestSize, input.data(), output.data());
  EXPECT_EQ(output, input);
}

TEST(RvvOpsTest, QuantizedDepthwisePrimitiveHandlesTail) {
  std::array<int8_t, kTestSize> input;
  std::array<int8_t, kTestSize> filter;
  std::array<int32_t, kTestSize> accumulator;
  for (size_t i = 0; i < kTestSize; ++i) {
    input[i] = static_cast<int8_t>(static_cast<int>(i % 23) - 11);
    filter[i] = static_cast<int8_t>(static_cast<int>(i % 13) - 6);
    accumulator[i] = static_cast<int32_t>(i) * 17 - 101;
  }
  const auto initial = accumulator;

  rvv::MulAddInt8WithOffset(kTestSize, input.data(), -9, filter.data(),
                            accumulator.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(accumulator[i],
              initial[i] + (static_cast<int32_t>(input[i]) - 9) *
                               static_cast<int32_t>(filter[i]));
  }
}

TEST(RvvOpsTest, HybridDepthwiseOutputHandlesTail) {
  std::array<int32_t, kTestSize> accumulator;
  std::array<float, kTestSize> channel_scale;
  std::array<float, kTestSize> bias;
  std::array<float, kTestSize> output;
  for (size_t i = 0; i < kTestSize; ++i) {
    accumulator[i] = static_cast<int32_t>(i) * 31 - 400;
    channel_scale[i] = static_cast<float>((i % 7) + 1) * 0.03125f;
    bias[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.125f;
  }

  rvv::ScaleBiasClampInt32ToFloat(
      kTestSize, accumulator.data(), channel_scale.data(), 0.0625f,
      bias.data(), -2.0f, 3.0f, output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    const float expected = Clamp(accumulator[i] * 0.0625f * channel_scale[i] +
                                     bias[i],
                                 -2.0f, 3.0f);
    EXPECT_FLOAT_EQ(output[i], expected);
  }
}

TEST(RvvOpsTest, LookupTableHandlesTailAndFullIndexRange) {
  std::array<uint8_t, 256> table;
  std::array<uint8_t, kTestSize> input;
  std::array<uint8_t, kTestSize> output;
  for (size_t i = 0; i < table.size(); ++i) {
    table[i] = static_cast<uint8_t>((i * 197 + 43) & 0xff);
  }
  for (size_t i = 0; i < kTestSize; ++i) {
    input[i] = static_cast<uint8_t>((i * 239 + 251) & 0xff);
  }

  rvv::LookupTableUint8(kTestSize, input.data(), table.data(), output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], table[input[i]]);
  }
  rvv::XorUint8(kTestSize, input.data(), 0x80, output.data());
  uint8_t expected_max = 0;
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output[i], static_cast<uint8_t>(input[i] ^ 0x80));
    expected_max =
        std::max(expected_max, static_cast<uint8_t>(input[i] ^ 0x80));
  }
  EXPECT_EQ(rvv::MaxXorUint8(kTestSize, input.data(), 0x80), expected_max);
}

TEST(RvvOpsTest, AffineQuantizeHandlesTailAndSaturation) {
  std::array<float, kTestSize> input;
  std::array<int8_t, kTestSize> output_i8;
  std::array<uint8_t, kTestSize> output_u8;
  std::array<int16_t, kTestSize> output_i16;
  for (size_t i = 0; i < kTestSize; ++i) {
    input[i] = static_cast<float>(static_cast<int>(i) - 18) * 3.25f;
  }

  rvv::AffineQuantizeInt8(kTestSize, input.data(), 0.25f, -3,
                          output_i8.data());
  rvv::AffineQuantizeUint8(kTestSize, input.data(), 0.5f, 127,
                           output_u8.data());
  rvv::AffineQuantizeInt16(kTestSize, input.data(), 0.015625f, 11,
                           output_i16.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output_i8[i], Clamp<int32_t>(
                                std::nearbyint(input[i] / 0.25f) - 3, -128,
                                127));
    EXPECT_EQ(output_u8[i], Clamp<int32_t>(
                                 std::nearbyint(input[i] / 0.5f) + 127, 0,
                                 255));
    EXPECT_EQ(output_i16[i],
              Clamp<int32_t>(std::nearbyint(input[i] / 0.015625f) + 11,
                             -32768, 32767));
  }
}

TEST(RvvOpsTest, ArgMinMaxPreservesFirstTieIndex) {
  std::array<float, kTestSize> input_float;
  std::array<int8_t, kTestSize> input_i8;
  std::array<uint8_t, kTestSize> input_u8;
  for (size_t i = 0; i < kTestSize; ++i) {
    input_float[i] = static_cast<float>(static_cast<int>(i % 17) - 8);
    input_i8[i] = static_cast<int8_t>(static_cast<int>(i % 23) - 11);
    input_u8[i] = static_cast<uint8_t>((i * 7) % 191);
  }
  input_float[5] = input_float[29] = -100.0f;
  input_float[7] = input_float[31] = 100.0f;
  input_i8[6] = input_i8[35] = 127;
  input_u8[4] = input_u8[34] = 255;

  EXPECT_EQ(rvv::ArgMinFloat(kTestSize, input_float.data()), 5);
  EXPECT_EQ(rvv::ArgMaxFloat(kTestSize, input_float.data()), 7);
  EXPECT_EQ(rvv::ArgMaxInt8(kTestSize, input_i8.data()), 6);
  EXPECT_EQ(rvv::ArgMaxUint8(kTestSize, input_u8.data()), 4);
}

TEST(RvvOpsTest, ResizeBilinear2x2HandlesTail) {
  std::array<float, kTestSize> top_left;
  std::array<float, kTestSize> top_right;
  std::array<float, kTestSize> bottom_left;
  std::array<float, kTestSize> bottom_right;
  std::array<float, kTestSize> output_tl;
  std::array<float, kTestSize> output_tr;
  std::array<float, kTestSize> output_bl;
  std::array<float, kTestSize> output_br;
  for (size_t i = 0; i < kTestSize; ++i) {
    top_left[i] = static_cast<float>(i) * 0.25f;
    top_right[i] = top_left[i] + 1.0f;
    bottom_left[i] = top_left[i] + 2.0f;
    bottom_right[i] = top_left[i] + 4.0f;
  }
  rvv::ResizeBilinear2x2Float(
      kTestSize, top_left.data(), top_right.data(), bottom_left.data(),
      bottom_right.data(), output_tl.data(), output_tr.data(), output_bl.data(),
      output_br.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    const float tr = (top_left[i] + top_right[i]) * 0.5f;
    const float bl = (top_left[i] + bottom_left[i]) * 0.5f;
    const float br =
        (bl + (top_right[i] + bottom_right[i]) * 0.5f) * 0.5f;
    EXPECT_FLOAT_EQ(output_tl[i], top_left[i]);
    EXPECT_FLOAT_EQ(output_tr[i], tr);
    EXPECT_FLOAT_EQ(output_bl[i], bl);
    EXPECT_FLOAT_EQ(output_br[i], br);
  }
}

TEST(RvvOpsTest, TensorUtilityKernelsHandleTail) {
  std::array<float, kTestSize> lhs;
  std::array<float, kTestSize> rhs;
  std::array<float, kTestSize> output;
  std::array<int8_t, kTestSize> input_i8;
  std::array<int8_t, kTestSize> weights_i8;
  std::array<int16_t, kTestSize> lhs_i16;
  std::array<int16_t, kTestSize> rhs_i16;
  std::array<int16_t, kTestSize> output_i16;
  float dot = 0.0f;
  int32_t dot_i8 = 0;
  int32_t sum_i8 = 0;
  for (size_t i = 0; i < kTestSize; ++i) {
    lhs[i] = static_cast<float>(static_cast<int>(i) - 18) * 0.125f;
    rhs[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.25f;
    input_i8[i] = static_cast<int8_t>(static_cast<int>(i % 29) - 14);
    weights_i8[i] = static_cast<int8_t>(static_cast<int>(i % 13) - 6);
    lhs_i16[i] = i % 3 == 0 ? 32000 : static_cast<int16_t>(i * 100 - 1800);
    rhs_i16[i] = i % 3 == 0 ? 1000 : static_cast<int16_t>(900 - i * 50);
    dot += lhs[i] * rhs[i];
    dot_i8 += static_cast<int32_t>(input_i8[i]) * weights_i8[i];
    sum_i8 += input_i8[i];
  }

  EXPECT_NEAR(rvv::DotProductFloat(kTestSize, lhs.data(), rhs.data()), dot,
              1e-5f);
  EXPECT_EQ(rvv::DotProductInt8(kTestSize, input_i8.data(), weights_i8.data()),
            dot_i8);
  EXPECT_EQ(rvv::SumInt8(kTestSize, input_i8.data()), sum_i8);

  rvv::SubFromOneFloat(kTestSize, lhs.data(), output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i], 1.0f - lhs[i]);
  }
  rvv::ScaleInt8ToFloat(kTestSize, input_i8.data(), 0.25f, output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i], input_i8[i] * 0.25f);
  }

  rvv::AddSaturatingInt16(kTestSize, lhs_i16.data(), rhs_i16.data(),
                          output_i16.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    const int32_t sum = static_cast<int32_t>(lhs_i16[i]) + rhs_i16[i];
    EXPECT_EQ(output_i16[i], std::min(32767, std::max(-32768, sum)));
  }
  rvv::ClampInt16InPlace(kTestSize, 1200, output_i16.data());
  for (int16_t value : output_i16) {
    EXPECT_LE(value, 1200);
    EXPECT_GE(value, -1200);
  }

  std::array<float, kTestSize> zero_float{};
  std::array<int8_t, kTestSize> zero_i8{};
  zero_float[4] = -0.0f;
  EXPECT_TRUE(rvv::IsZeroFloat(kTestSize, zero_float.data()));
  EXPECT_TRUE(rvv::IsZeroInt8(kTestSize, zero_i8.data()));
  zero_float[31] = 0.5f;
  zero_i8[35] = -1;
  EXPECT_FALSE(rvv::IsZeroFloat(kTestSize, zero_float.data()));
  EXPECT_FALSE(rvv::IsZeroInt8(kTestSize, zero_i8.data()));

  rvv::SubFromOneInt16(kTestSize, lhs_i16.data(), output_i16.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(output_i16[i], static_cast<int16_t>(32767 ^ lhs_i16[i]));
  }

  float minimum;
  float maximum;
  rvv::MinMaxFloat(kTestSize, lhs.data(), false, &minimum, &maximum);
  EXPECT_FLOAT_EQ(minimum, *std::min_element(lhs.begin(), lhs.end()));
  EXPECT_FLOAT_EQ(maximum, *std::max_element(lhs.begin(), lhs.end()));
  std::array<float, 7> rounding_input = {
      -200.0f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 200.0f};
  std::array<int8_t, 7> rounding_output;
  rvv::QuantizeInt8RoundAway(rounding_input.size(), rounding_input.data(),
                             1.0f, 0, -127, 127,
                             rounding_output.data());
  const std::array<int8_t, 7> expected_rounding = {
      -127, -3, -2, -1, 1, 2, 127};
  EXPECT_EQ(rounding_output, expected_rounding);

  const float mean = rvv::SumFloat(kTestSize, lhs.data()) / kTestSize;
  float expected_squared_difference = 0.0f;
  for (float value : lhs) {
    const float difference = value - mean;
    expected_squared_difference += difference * difference;
  }
  EXPECT_NEAR(rvv::SumSquaredDifferenceFloat(kTestSize, lhs.data(), mean),
              expected_squared_difference, 1e-5f);
  rvv::NormalizeFloat(kTestSize, lhs.data(), mean, 0.25f, output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i], (lhs[i] - mean) * 0.25f);
  }

  int64_t sum_i16;
  int64_t sum_square_i16;
  rvv::SumAndSquareInt16(kTestSize, lhs_i16.data(), &sum_i16,
                          &sum_square_i16);
  int64_t expected_sum_i16 = 0;
  int64_t expected_sum_square_i16 = 0;
  for (int16_t value : lhs_i16) {
    expected_sum_i16 += value;
    expected_sum_square_i16 += static_cast<int32_t>(value) * value;
  }
  EXPECT_EQ(sum_i16, expected_sum_i16);
  EXPECT_EQ(sum_square_i16, expected_sum_square_i16);

  std::array<uint8_t, 16> packed_4bit;
  std::array<int8_t, 32> input_4bit;
  int32_t expected_4bit_dot = 0;
  for (size_t i = 0; i < packed_4bit.size(); ++i) {
    const uint8_t upper = static_cast<uint8_t>((i * 5) & 15);
    const uint8_t lower = static_cast<uint8_t>((15 - i) & 15);
    packed_4bit[i] = static_cast<uint8_t>((upper << 4) | lower);
    input_4bit[i] = static_cast<int8_t>(static_cast<int>(i) - 8);
    input_4bit[i + 16] = static_cast<int8_t>(7 - static_cast<int>(i));
    expected_4bit_dot += upper * input_4bit[i] + lower * input_4bit[i + 16];
  }
  EXPECT_EQ(rvv::DotProductPacked4Bit(packed_4bit.size(),
                                      packed_4bit.data(), input_4bit.data()),
            expected_4bit_dot);

  std::array<uint8_t, kTestSize> requantized_u8;
  std::array<int8_t, kTestSize> requantized_i8;
  constexpr int32_t kRequantMultiplier = 1879048192;
  constexpr int kRequantShift = -3;
  rvv::RequantizeInt8(kTestSize, input_i8.data(), kRequantMultiplier,
                      kRequantShift, -7, 113, 0, 255,
                      reinterpret_cast<int8_t*>(requantized_u8.data()));
  rvv::RequantizeUint8(kTestSize,
                       reinterpret_cast<const uint8_t*>(weights_i8.data()),
                       kRequantMultiplier, kRequantShift, 129, -11, -128, 127,
                       reinterpret_cast<uint8_t*>(requantized_i8.data()));
  for (size_t i = 0; i < kTestSize; ++i) {
    int32_t expected_u8 = tflite::MultiplyByQuantizedMultiplier(
                              static_cast<int32_t>(input_i8[i]) + 7,
                              kRequantMultiplier, kRequantShift) +
                          113;
    expected_u8 = std::min(255, std::max(0, expected_u8));
    EXPECT_EQ(requantized_u8[i], expected_u8);
    int32_t expected_i8 = tflite::MultiplyByQuantizedMultiplier(
                              static_cast<uint8_t>(weights_i8[i]) - 129,
                              kRequantMultiplier, kRequantShift) -
                          11;
    expected_i8 = std::min(127, std::max(-128, expected_i8));
    EXPECT_EQ(requantized_i8[i], expected_i8);
  }

  std::array<uint8_t, kTestSize> uint8_lhs;
  std::array<uint8_t, kTestSize> uint8_rhs;
  std::array<int32_t, kTestSize> uint8_accumulator;
  std::array<uint8_t, kTestSize> int32_to_uint8;
  for (size_t i = 0; i < kTestSize; ++i) {
    uint8_lhs[i] = static_cast<uint8_t>((i * 41) & 255);
    uint8_rhs[i] = static_cast<uint8_t>((i * 67 + 3) & 255);
    uint8_accumulator[i] = static_cast<int32_t>(i * 100 - 1700);
  }
  const auto initial_uint8_accumulator = uint8_accumulator;
  rvv::MulAddUint8WithOffsets(kTestSize, uint8_lhs.data(), -127,
                              uint8_rhs.data(), -113,
                              uint8_accumulator.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(uint8_accumulator[i],
              initial_uint8_accumulator[i] +
                  (static_cast<int32_t>(uint8_lhs[i]) - 127) *
                      (static_cast<int32_t>(uint8_rhs[i]) - 113));
  }
  auto broadcast_accumulator = initial_uint8_accumulator;
  rvv::MulAddUint8BroadcastWithOffsets(
      kTestSize, 211, -127, uint8_rhs.data(), -113,
      broadcast_accumulator.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_EQ(broadcast_accumulator[i],
              initial_uint8_accumulator[i] +
                  (211 - 127) *
                      (static_cast<int32_t>(uint8_rhs[i]) - 113));
  }
  rvv::RequantizeInt32ToUint8(
      kTestSize, uint8_accumulator.data(), kRequantMultiplier, kRequantShift,
      127, 3, 249, int32_to_uint8.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    int32_t expected = tflite::MultiplyByQuantizedMultiplier(
                           uint8_accumulator[i], kRequantMultiplier,
                           kRequantShift) +
                       127;
    expected = std::min(249, std::max(3, expected));
    EXPECT_EQ(int32_to_uint8[i], expected);
  }

  constexpr int kRows = 7;
  constexpr int kChannels = 5;
  std::array<int32_t, kRows * kChannels> per_channel_input;
  std::array<int8_t, kRows * kChannels> per_channel_i8{};
  std::array<int16_t, kRows * kChannels> per_channel_i16{};
  for (size_t i = 0; i < per_channel_input.size(); ++i) {
    per_channel_input[i] = static_cast<int32_t>(i * 1927 - 31000);
  }
  rvv::RequantizePerChannelInt32ToInt8(
      kRows, kChannels, per_channel_input.data() + 2, kRequantMultiplier,
      kRequantShift, -3, -117, 109, per_channel_i8.data() + 2);
  rvv::RequantizePerChannelInt32ToInt16(
      kRows, kChannels, per_channel_input.data() + 3, kRequantMultiplier,
      kRequantShift, 17, -23000, 24000, per_channel_i16.data() + 3);
  for (int row = 0; row < kRows; ++row) {
    const int i8_index = row * kChannels + 2;
    int32_t expected_i8 = tflite::MultiplyByQuantizedMultiplier(
                              per_channel_input[i8_index], kRequantMultiplier,
                              kRequantShift) -
                          3;
    expected_i8 = std::min(109, std::max(-117, expected_i8));
    EXPECT_EQ(per_channel_i8[i8_index], expected_i8);
    const int i16_index = row * kChannels + 3;
    int32_t expected_i16 = tflite::MultiplyByQuantizedMultiplier(
                               per_channel_input[i16_index],
                               kRequantMultiplier, kRequantShift) +
                           17;
    expected_i16 = std::min(24000, std::max(-23000, expected_i16));
    EXPECT_EQ(per_channel_i16[i16_index], expected_i16);
  }

  rvv::MultiplyInt16RoundingDivideByPOT(
      kTestSize, lhs_i16.data(), rhs_i16.data(), 7, output_i16.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    const int32_t product =
        static_cast<int32_t>(lhs_i16[i]) * rhs_i16[i];
    constexpr int32_t kMask = (1 << 7) - 1;
    const int32_t remainder = product & kMask;
    const int32_t threshold = (kMask >> 1) + (product < 0 ? 1 : 0);
    const int32_t expected =
        (product >> 7) + (remainder > threshold ? 1 : 0);
    EXPECT_EQ(output_i16[i], static_cast<int16_t>(expected));
  }

  constexpr int32_t kMultiplier = 1879048192;
  constexpr int kShift = -3;
  std::array<int8_t, kTestSize> product_i8;
  std::array<int16_t, kTestSize> accumulated = lhs_i16;
  rvv::MultiplyInt16ToInt8(kTestSize, lhs_i16.data(), rhs_i16.data(),
                            kMultiplier, kShift, -3, product_i8.data());
  rvv::MultiplyAccumulateInt16(kTestSize, lhs_i16.data(), rhs_i16.data(),
                                kMultiplier, kShift, accumulated.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    const int32_t product =
        static_cast<int32_t>(lhs_i16[i]) * rhs_i16[i];
    int32_t scaled = static_cast<int32_t>(
        (static_cast<int64_t>(product) * kMultiplier + (int64_t{1} << 30)) >>
        31);
    constexpr int32_t kScaleMask = (1 << 3) - 1;
    const int32_t remainder = scaled & kScaleMask;
    const int32_t threshold =
        (kScaleMask >> 1) + (scaled < 0 ? 1 : 0);
    scaled = (scaled >> 3) + (remainder > threshold ? 1 : 0);
    EXPECT_EQ(product_i8[i],
              std::min(127, std::max(-128, scaled - 3)));
    EXPECT_EQ(accumulated[i],
              std::min(32767, std::max(-32768, scaled + lhs_i16[i])));
  }
}

#else

TEST(RvvOpsTest, RequiresRvvTarget) { GTEST_SKIP(); }

#endif  // defined(__riscv_vector)

}  // namespace
}  // namespace optimized_ops
}  // namespace tflite
