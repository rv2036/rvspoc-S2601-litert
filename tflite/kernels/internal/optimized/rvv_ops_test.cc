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

  std::array<float, kTestSize> output;
  rvv::ClampFloat(kTestSize, accumulator.data(), -1.0f, 1.0f,
                  output.data());
  for (size_t i = 0; i < kTestSize; ++i) {
    EXPECT_FLOAT_EQ(output[i], Clamp(accumulator[i], -1.0f, 1.0f));
  }

  rvv::CopyFloat(kTestSize, input.data(), output.data());
  EXPECT_EQ(output, input);
}

#else

TEST(RvvOpsTest, RequiresRvvTarget) { GTEST_SKIP(); }

#endif  // defined(__riscv_vector)

}  // namespace
}  // namespace optimized_ops
}  // namespace tflite
