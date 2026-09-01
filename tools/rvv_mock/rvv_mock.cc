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
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_depthwise.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_gemm.h"
#include "tools/rvv_mock/scalar_kernels.h"

namespace {

using tflite::optimized_ops::rvv::Depthwise3x3Params;
using tflite::optimized_ops::rvv::DirectConv2DParams;

std::mt19937 &Rng() {
  static std::mt19937 rng(0x52565631);
  return rng;
}

template <typename T>
void FillInteger(std::vector<T> *values, int low, int high) {
  std::uniform_int_distribution<int> dist(low, high);
  for (T &value : *values)
    value = static_cast<T>(dist(Rng()));
}

void FillFloat(std::vector<float> *values) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (float &value : *values)
    value = dist(Rng());
}

bool CheckFloat(const std::vector<float> &expected,
                const std::vector<float> &actual, const std::string &label) {
  float max_relative_error = 0.0f;
  for (size_t i = 0; i < expected.size(); ++i) {
    const float absolute_error = std::abs(expected[i] - actual[i]);
    const float scale = std::max(1.0f, std::abs(expected[i]));
    max_relative_error = std::max(max_relative_error, absolute_error / scale);
    if (absolute_error / scale > 1.0e-5f) {
      std::cerr << "FAIL," << label << ",index=" << i
                << ",expected=" << expected[i] << ",actual=" << actual[i]
                << ",relative_error=" << absolute_error / scale << '\n';
      return false;
    }
  }
  std::cout << "PASS," << label << ",max_relative_error=" << max_relative_error
            << '\n';
  return true;
}

bool CheckInt32(const std::vector<int32_t> &expected,
                const std::vector<int32_t> &actual, const std::string &label) {
  for (size_t i = 0; i < expected.size(); ++i) {
    if (expected[i] != actual[i]) {
      std::cerr << "FAIL," << label << ",index=" << i
                << ",expected=" << expected[i] << ",actual=" << actual[i]
                << '\n';
      return false;
    }
  }
  std::cout << "PASS," << label << ",max_lsb_error=0\n";
  return true;
}

bool TestPointwiseF32(int pixels, int input_depth, int output_depth) {
  std::vector<float> input(pixels * input_depth);
  std::vector<float> weights(output_depth * input_depth);
  std::vector<float> reference_weights(weights.size());
  std::vector<float> packed_weights(weights.size());
  std::vector<float> bias(output_depth);
  std::vector<float> expected(pixels * output_depth);
  std::vector<float> actual(expected.size());
  FillFloat(&input);
  FillFloat(&weights);
  FillFloat(&bias);
  tflite::optimized_ops::rvv::PackPointwiseWeights(
      weights.data(), output_depth, input_depth, reference_weights.data());
  if (tflite::optimized_ops::rvv::UsePointwiseF32PanelPack(pixels, input_depth,
                                                           output_depth)) {
    tflite::optimized_ops::rvv::PackPointwiseWeightsPanel(
        weights.data(), output_depth, input_depth,
        tflite::optimized_ops::rvv::PointwiseF32PanelChannels(),
        packed_weights.data());
  } else {
    packed_weights = reference_weights;
  }
  rvv_mock::PointwiseConvF32Scalar(input.data(), reference_weights.data(),
                                   bias.data(), pixels, input_depth,
                                   output_depth, -6.0f, 6.0f, expected.data());
  tflite::optimized_ops::rvv::PointwiseConvF32(
      input.data(), packed_weights.data(), bias.data(), pixels, input_depth,
      output_depth, -6.0f, 6.0f, actual.data());
  return CheckFloat(expected, actual,
                    "pointwise_f32_" + std::to_string(pixels) + "x" +
                        std::to_string(input_depth) + "x" +
                        std::to_string(output_depth));
}

bool TestPointwiseInt8(int pixels, int input_depth, int output_depth) {
  std::vector<int8_t> input(pixels * input_depth);
  std::vector<int8_t> weights(output_depth * input_depth);
  std::vector<int8_t> reference_weights(weights.size());
  std::vector<int8_t> packed_weights(weights.size());
  std::vector<int32_t> bias(output_depth);
  std::vector<int32_t> expected(pixels * output_depth);
  std::vector<int32_t> actual(expected.size());
  FillInteger(&input, -128, 127);
  FillInteger(&weights, -127, 127);
  FillInteger(&bias, -10000, 10000);
  tflite::optimized_ops::rvv::PackPointwiseWeights(
      weights.data(), output_depth, input_depth, reference_weights.data());
  if (tflite::optimized_ops::rvv::UsePointwiseQuantPanelPack(input_depth,
                                                             output_depth)) {
    tflite::optimized_ops::rvv::PackPointwiseWeightsPanel(
        weights.data(), output_depth, input_depth,
        tflite::optimized_ops::rvv::PointwiseQuantPanelChannels(),
        packed_weights.data());
  } else {
    packed_weights = reference_weights;
  }
  rvv_mock::PointwiseConvInt8ToInt32Scalar(
      input.data(), reference_weights.data(), bias.data(), pixels, input_depth,
      output_depth, 3, -2, expected.data());
  tflite::optimized_ops::rvv::PointwiseConvInt8ToInt32(
      input.data(), packed_weights.data(), bias.data(), pixels, input_depth,
      output_depth, 3, -2, actual.data());
  const std::string label = "pointwise_int8_" + std::to_string(pixels) + "x" +
                            std::to_string(input_depth) + "x" +
                            std::to_string(output_depth);
  if (!CheckInt32(expected, actual, label))
    return false;

#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  std::vector<int32_t> multipliers(output_depth);
  std::vector<int> shifts(output_depth);
  std::vector<int8_t> expected_quantized(expected.size());
  std::vector<int8_t> actual_quantized(expected.size());
  const int32_t multiplier_values[] = {1073741824, 1431655765, 1908874353,
                                       2147483647};
  for (int channel = 0; channel < output_depth; ++channel) {
    multipliers[channel] = multiplier_values[channel % 4];
    shifts[channel] = -8 - channel % 8;
  }
  for (int pixel = 0; pixel < pixels; ++pixel) {
    for (int channel = 0; channel < output_depth; ++channel) {
      int32_t value =
          tflite::optimized_ops::rvv::MultiplyByQuantizedMultiplierExact(
              expected[pixel * output_depth + channel], multipliers[channel],
              shifts[channel]) -
          3;
      value = std::min(107, std::max(-101, value));
      expected_quantized[pixel * output_depth + channel] =
          static_cast<int8_t>(value);
    }
  }
  const tflite::optimized_ops::rvv::PointwiseInt8FusedRequantParams params{
      multipliers.data(), shifts.data(),          true, -3, -101, 107,
      output_depth,       actual_quantized.data()};
  const unsigned long previous_rounding_mode =
      tflite::optimized_ops::rvv::SetRvvRoundToNearestUp();
  tflite::optimized_ops::rvv::PointwiseConvInt8ToInt32Impl<true>(
      input.data(), packed_weights.data(), bias.data(), pixels, input_depth,
      output_depth, 3, -2, nullptr, 0, output_depth, &params);
  tflite::optimized_ops::rvv::RestoreRvvRoundingMode(previous_rounding_mode);
  if (expected_quantized != actual_quantized) {
    for (size_t index = 0; index < expected_quantized.size(); ++index) {
      if (expected_quantized[index] != actual_quantized[index]) {
        std::cerr << "FAIL," << label << "_negative_shift_fused,index=" << index
                  << ",expected=" << static_cast<int>(expected_quantized[index])
                  << ",actual=" << static_cast<int>(actual_quantized[index])
                  << '\n';
        for (int pixel = 0; pixel < std::min(4, pixels); ++pixel) {
          std::cerr << "  pixel=" << pixel << ",channel=0,expected="
                    << static_cast<int>(
                           expected_quantized[pixel * output_depth])
                    << ",actual="
                    << static_cast<int>(actual_quantized[pixel * output_depth])
                    << '\n';
        }
        break;
      }
    }
    return false;
  }
  std::cout << "PASS," << label << "_negative_shift_fused,max_lsb_error=0\n";
#endif
  return true;
}

bool TestPointwiseUInt8(int pixels, int input_depth, int output_depth) {
  std::vector<uint8_t> input(pixels * input_depth);
  std::vector<uint8_t> weights(output_depth * input_depth);
  std::vector<uint8_t> reference_weights(weights.size());
  std::vector<uint8_t> packed_weights(weights.size());
  std::vector<int32_t> bias(output_depth);
  std::vector<int32_t> expected(pixels * output_depth);
  std::vector<int32_t> actual(expected.size());
  FillInteger(&input, 0, 255);
  FillInteger(&weights, 0, 255);
  FillInteger(&bias, -10000, 10000);
  tflite::optimized_ops::rvv::PackPointwiseWeights(
      weights.data(), output_depth, input_depth, reference_weights.data());
  if (tflite::optimized_ops::rvv::UsePointwiseQuantPanelPack(input_depth,
                                                             output_depth)) {
    tflite::optimized_ops::rvv::PackPointwiseWeightsPanel(
        weights.data(), output_depth, input_depth,
        tflite::optimized_ops::rvv::PointwiseQuantPanelChannels(),
        packed_weights.data());
  } else {
    packed_weights = reference_weights;
  }
  rvv_mock::PointwiseConvUInt8ToInt32Scalar(
      input.data(), reference_weights.data(), bias.data(), pixels, input_depth,
      output_depth, -123, -119, expected.data());
  tflite::optimized_ops::rvv::PointwiseConvUInt8ToInt32(
      input.data(), packed_weights.data(), bias.data(), pixels, input_depth,
      output_depth, -123, -119, actual.data());
  return CheckInt32(expected, actual,
                    "pointwise_uint8_" + std::to_string(pixels) + "x" +
                        std::to_string(input_depth) + "x" +
                        std::to_string(output_depth));
}

bool TestRequantizeInt8() {
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  constexpr int kRepeats = 5;
  std::vector<int8_t> input(256 * kRepeats);
  std::vector<int8_t> expected(input.size());
  std::vector<int8_t> actual(input.size());
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<int8_t>((i % 256) - 128);
  }
  for (const int32_t multiplier :
       {1073741824, 1431655765, 1908874353, 2147483647}) {
    for (const int shift : {2, 1, 0, -1, -7, -15}) {
      for (const int32_t input_zero_point : {-128, -17, 0, 93, 127}) {
        for (const int32_t output_zero_point : {-128, -9, 0, 71, 127}) {
          for (size_t i = 0; i < input.size(); ++i) {
            const int32_t centered =
                static_cast<int32_t>(input[i]) - input_zero_point;
            const int32_t scaled =
                tflite::optimized_ops::rvv::MultiplyByQuantizedMultiplierExact(
                    centered, multiplier, shift) +
                output_zero_point;
            expected[i] =
                static_cast<int8_t>(std::min(127, std::max(-128, scaled)));
          }
          tflite::optimized_ops::rvv::RequantizeInt8ToInt8ExactRvv(
              input.data(), input.size(), -input_zero_point, multiplier, shift,
              output_zero_point, actual.data());
          if (expected != actual) {
            for (size_t i = 0; i < input.size(); ++i) {
              if (expected[i] != actual[i]) {
                std::cerr << "FAIL,requantize_int8,index=" << i
                          << ",multiplier=" << multiplier << ",shift=" << shift
                          << ",input_zero_point=" << input_zero_point
                          << ",output_zero_point=" << output_zero_point
                          << ",expected=" << static_cast<int>(expected[i])
                          << ",actual=" << static_cast<int>(actual[i]) << '\n';
                return false;
              }
            }
          }
        }
      }
    }
  }
  std::cout << "PASS,requantize_int8,all_input_values_and_parameters\n";
#endif
  return true;
}

bool TestRequantizeUInt8ToInt8() {
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  constexpr int kRepeats = 5;
  std::vector<uint8_t> input(256 * kRepeats);
  std::vector<int8_t> expected(input.size());
  std::vector<int8_t> actual(input.size());
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<uint8_t>(i % 256);
  }
  for (const int32_t multiplier :
       {1073741824, 1431655765, 1908874353, 2147483647}) {
    for (const int shift : {2, 1, 0, -1, -7, -15}) {
      for (const int32_t input_zero_point : {0, 17, 93, 128, 255}) {
        for (const int32_t output_zero_point : {-128, -9, 0, 71, 127}) {
          for (size_t i = 0; i < input.size(); ++i) {
            const int32_t centered =
                static_cast<int32_t>(input[i]) - input_zero_point;
            const int32_t scaled =
                tflite::optimized_ops::rvv::MultiplyByQuantizedMultiplierExact(
                    centered, multiplier, shift) +
                output_zero_point;
            expected[i] =
                static_cast<int8_t>(std::min(127, std::max(-128, scaled)));
          }
          tflite::optimized_ops::rvv::RequantizeUInt8ToInt8ExactRvv(
              input.data(), input.size(), -input_zero_point, multiplier, shift,
              output_zero_point, actual.data());
          if (expected != actual) {
            for (size_t i = 0; i < input.size(); ++i) {
              if (expected[i] != actual[i]) {
                std::cerr << "FAIL,requantize_uint8_to_int8,index=" << i
                          << ",multiplier=" << multiplier << ",shift=" << shift
                          << ",input_zero_point=" << input_zero_point
                          << ",output_zero_point=" << output_zero_point
                          << ",expected=" << static_cast<int>(expected[i])
                          << ",actual=" << static_cast<int>(actual[i]) << '\n';
                return false;
              }
            }
          }
        }
      }
    }
  }
  std::cout
      << "PASS,requantize_uint8_to_int8,all_input_values_and_parameters\n";
#endif
  return true;
}

bool TestNegativeShiftRequant() {
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  constexpr size_t kSize = 4099;
  constexpr int32_t kOutputOffset = -3;
  constexpr int32_t kInt8Min = -101;
  constexpr int32_t kInt8Max = 107;
  std::vector<int32_t> input(kSize);
  std::vector<int32_t> multipliers(kSize);
  std::vector<int> shifts(kSize);
  std::vector<int8_t> expected_int8(kSize);
  std::vector<int8_t> actual_int8(kSize);
  const int32_t multiplier_values[] = {1073741824, 1431655765, 1908874353,
                                       2147483647};
  for (size_t index = 0; index < kSize; ++index) {
    multipliers[index] = multiplier_values[index % 4];
    shifts[index] = -1 - static_cast<int>(index % 24);
    const int32_t target = static_cast<int32_t>(index % 241) - 120;
    input[index] =
        static_cast<int32_t>(static_cast<int64_t>(target) << -shifts[index]);
    int32_t value =
        tflite::optimized_ops::rvv::MultiplyByQuantizedMultiplierExact(
            input[index], multipliers[index], shifts[index]) +
        kOutputOffset;
    value = std::min(kInt8Max, std::max(kInt8Min, value));
    expected_int8[index] = static_cast<int8_t>(value);
  }
  const unsigned long previous_rounding_mode =
      tflite::optimized_ops::rvv::SetRvvRoundToNearestUp();
  size_t offset = 0;
  while (offset < kSize) {
    const size_t vl = __riscv_vsetvl_e8m1(kSize - offset);
    const vint32m4_t values = __riscv_vle32_v_i32m4(input.data() + offset, vl);
    tflite::optimized_ops::rvv::RequantizeInt8PerChannelNegativeShiftExactRvv(
        values, multipliers.data() + offset, shifts.data() + offset,
        kOutputOffset, kInt8Min, kInt8Max, actual_int8.data() + offset, vl);
    offset += vl;
  }
  if (expected_int8 != actual_int8) {
    std::cerr << "FAIL,negative_shift_requant_int8\n";
    tflite::optimized_ops::rvv::RestoreRvvRoundingMode(previous_rounding_mode);
    return false;
  }

  std::vector<uint8_t> expected_uint8(kSize);
  std::vector<uint8_t> actual_uint8(kSize);
  for (const int right_shift : {1, 5, 11, 24}) {
    const int32_t multiplier = multiplier_values[right_shift % 4];
    for (size_t index = 0; index < kSize; ++index) {
      int32_t value =
          tflite::optimized_ops::rvv::MultiplyByQuantizedMultiplierExact(
              input[index], multiplier, -right_shift) +
          129;
      value = std::min(241, std::max(7, value));
      expected_uint8[index] = static_cast<uint8_t>(value);
    }
    offset = 0;
    while (offset < kSize) {
      const size_t vl = __riscv_vsetvl_e8m1(kSize - offset);
      const vint32m4_t values =
          __riscv_vle32_v_i32m4(input.data() + offset, vl);
      tflite::optimized_ops::rvv::RequantizeUInt8NegativeShiftExactRvv(
          values, multiplier, right_shift, 129, 7, 241,
          actual_uint8.data() + offset, vl);
      offset += vl;
    }
    if (expected_uint8 != actual_uint8) {
      std::cerr << "FAIL,negative_shift_requant_uint8,right_shift="
                << right_shift << '\n';
      tflite::optimized_ops::rvv::RestoreRvvRoundingMode(
          previous_rounding_mode);
      return false;
    }
  }
  tflite::optimized_ops::rvv::RestoreRvvRoundingMode(previous_rounding_mode);
  std::cout << "PASS,negative_shift_requant,int8_per_channel_and_uint8\n";
#endif
  return true;
}

bool TestDirectConvF32(const DirectConv2DParams &params) {
  const int filter_depth =
      params.filter_height * params.filter_width * params.input_depth;
  std::vector<float> input(params.input_height * params.input_width *
                           params.input_depth);
  std::vector<float> weights(params.output_depth * filter_depth);
  std::vector<float> packed_weights(weights.size());
  std::vector<float> bias(params.output_depth);
  std::vector<float> expected(params.output_height * params.output_width *
                              params.output_depth);
  std::vector<float> actual(expected.size());
  FillFloat(&input);
  FillFloat(&weights);
  FillFloat(&bias);
  tflite::optimized_ops::rvv::PackPointwiseWeights(
      weights.data(), params.output_depth, filter_depth, packed_weights.data());
  rvv_mock::DirectConv2DF32Scalar(params, input.data(), packed_weights.data(),
                                  bias.data(), -6.0f, 6.0f, expected.data());
  tflite::optimized_ops::rvv::DirectConv2DF32(
      params, input.data(), packed_weights.data(), bias.data(), -6.0f, 6.0f,
      actual.data());
  return CheckFloat(expected, actual,
                    "direct_conv_f32_" + std::to_string(params.filter_height) +
                        "x" + std::to_string(params.filter_width) + "_c" +
                        std::to_string(params.input_depth) + "to" +
                        std::to_string(params.output_depth));
}

bool TestDirectConvInt8(const DirectConv2DParams &params) {
  const int filter_depth =
      params.filter_height * params.filter_width * params.input_depth;
  std::vector<int8_t> input(params.input_height * params.input_width *
                            params.input_depth);
  std::vector<int8_t> weights(params.output_depth * filter_depth);
  std::vector<int8_t> packed_weights(weights.size());
  std::vector<int32_t> bias(params.output_depth);
  std::vector<int32_t> expected(params.output_height * params.output_width *
                                params.output_depth);
  std::vector<int32_t> actual(expected.size());
  FillInteger(&input, -128, 127);
  FillInteger(&weights, -127, 127);
  FillInteger(&bias, -10000, 10000);
  tflite::optimized_ops::rvv::PackPointwiseWeights(
      weights.data(), params.output_depth, filter_depth, packed_weights.data());
  rvv_mock::DirectConv2DInt8ToInt32Scalar(params, input.data(),
                                          packed_weights.data(), bias.data(), 7,
                                          expected.data());
  tflite::optimized_ops::rvv::DirectConv2DInt8ToInt32(
      params, input.data(), packed_weights.data(), bias.data(), 7,
      actual.data());
  return CheckInt32(expected, actual,
                    "direct_conv_int8_" + std::to_string(params.filter_height) +
                        "x" + std::to_string(params.filter_width) + "_c" +
                        std::to_string(params.input_depth) + "to" +
                        std::to_string(params.output_depth));
}

bool TestDirectConvUInt8(const DirectConv2DParams &params) {
  const int filter_depth =
      params.filter_height * params.filter_width * params.input_depth;
  std::vector<uint8_t> input(params.input_height * params.input_width *
                             params.input_depth);
  std::vector<uint8_t> weights(params.output_depth * filter_depth);
  std::vector<uint8_t> packed_weights(weights.size());
  std::vector<int32_t> bias(params.output_depth);
  std::vector<int32_t> expected(params.output_height * params.output_width *
                                params.output_depth);
  std::vector<int32_t> actual(expected.size());
  FillInteger(&input, 0, 255);
  FillInteger(&weights, 0, 255);
  FillInteger(&bias, -10000, 10000);
  tflite::optimized_ops::rvv::PackPointwiseWeights(
      weights.data(), params.output_depth, filter_depth, packed_weights.data());
  rvv_mock::DirectConv2DUInt8ToInt32Scalar(params, input.data(),
                                           packed_weights.data(), bias.data(),
                                           -123, -119, expected.data());
  tflite::optimized_ops::rvv::DirectConv2DUInt8ToInt32(
      params, input.data(), packed_weights.data(), bias.data(), -123, -119,
      actual.data());
  return CheckInt32(expected, actual,
                    "direct_conv_uint8_" +
                        std::to_string(params.filter_height) + "x" +
                        std::to_string(params.filter_width) + "_c" +
                        std::to_string(params.input_depth) + "to" +
                        std::to_string(params.output_depth));
}

bool TestDepthwiseF32(const Depthwise3x3Params &params) {
  std::vector<float> input(params.input_height * params.input_width *
                           params.channels);
  std::vector<float> filter(params.filter_height * params.filter_width *
                            params.channels);
  std::vector<float> bias(params.channels);
  std::vector<float> expected(params.output_height * params.output_width *
                              params.channels);
  std::vector<float> actual(expected.size());
  FillFloat(&input);
  FillFloat(&filter);
  FillFloat(&bias);
  rvv_mock::DepthwiseConv3x3F32Scalar(params, input.data(), filter.data(),
                                      bias.data(), -6.0f, 6.0f,
                                      expected.data());
  tflite::optimized_ops::rvv::DepthwiseConv3x3F32(params, input.data(),
                                                  filter.data(), bias.data(),
                                                  -6.0f, 6.0f, actual.data());
  return CheckFloat(expected, actual,
                    "depthwise_f32_c" + std::to_string(params.channels) + "_s" +
                        std::to_string(params.stride_width));
}

bool TestDepthwiseInt8(const Depthwise3x3Params &params) {
  std::vector<int8_t> input(params.input_height * params.input_width *
                            params.channels);
  std::vector<int8_t> filter(params.filter_height * params.filter_width *
                             params.channels);
  std::vector<int32_t> bias(params.channels);
  std::vector<int32_t> expected(params.output_height * params.output_width *
                                params.channels);
  std::vector<int32_t> actual(expected.size());
  FillInteger(&input, -128, 127);
  FillInteger(&filter, -127, 127);
  FillInteger(&bias, -10000, 10000);
  rvv_mock::DepthwiseConv3x3Int8ToInt32Scalar(
      params, input.data(), filter.data(), bias.data(), 5, -3, expected.data());
  tflite::optimized_ops::rvv::DepthwiseConv3x3Int8ToInt32(
      params, input.data(), filter.data(), bias.data(), 5, -3, actual.data());
  return CheckInt32(expected, actual,
                    "depthwise_int8_c" + std::to_string(params.channels) +
                        "_s" + std::to_string(params.stride_width));
}

bool TestDepthwiseInt8Quantized(const Depthwise3x3Params &params) {
  std::vector<int8_t> input(params.input_height * params.input_width *
                            params.channels);
  std::vector<int8_t> filter(params.filter_height * params.filter_width *
                             params.channels);
  std::vector<int32_t> bias(params.channels);
  std::vector<int32_t> accumulators(params.output_height * params.output_width *
                                    params.channels);
  std::vector<int32_t> multipliers(params.channels);
  std::vector<int> shifts(params.channels);
  std::vector<int8_t> expected(accumulators.size());
  std::vector<int8_t> actual(accumulators.size());
  FillInteger(&input, -128, 127);
  FillInteger(&filter, -127, 127);
  FillInteger(&bias, -10000, 10000);
  rvv_mock::DepthwiseConv3x3Int8ToInt32Scalar(params, input.data(),
                                              filter.data(), bias.data(), 5, 0,
                                              accumulators.data());
  const int32_t multiplier_values[] = {1073741824, 1431655765, 1908874353,
                                       2147483647};
  for (int channel = 0; channel < params.channels; ++channel) {
    multipliers[channel] = multiplier_values[channel % 4];
    shifts[channel] = -4 - channel % 12;
  }
  for (size_t index = 0; index < accumulators.size(); ++index) {
    const int channel = static_cast<int>(index % params.channels);
    int32_t value =
        tflite::optimized_ops::rvv::MultiplyByQuantizedMultiplierExact(
            accumulators[index], multipliers[channel], shifts[channel]) -
        3;
    value = std::min(107, std::max(-101, value));
    expected[index] = static_cast<int8_t>(value);
  }
  tflite::optimized_ops::rvv::DepthwiseConv3x3Int8Rows(
      params, input.data(), filter.data(), bias.data(), 5, multipliers.data(),
      shifts.data(), -3, -101, 107, 0, params.output_height, actual.data());
  const std::string label =
      "depthwise_int8_quantized_c" + std::to_string(params.channels) + "_s" +
      std::to_string(params.stride_width) + "_sliding_x" +
      std::to_string(tflite::optimized_ops::rvv::GetRuntimeConfig()
                         .depthwise_sliding_x_enabled);
  for (size_t index = 0; index < expected.size(); ++index) {
    if (expected[index] != actual[index]) {
      std::cerr << "FAIL," << label << ",index=" << index
                << ",expected=" << static_cast<int>(expected[index])
                << ",actual=" << static_cast<int>(actual[index]) << '\n';
      return false;
    }
  }
  std::cout << "PASS," << label << ",max_lsb_error=0\n";
  return true;
}

template <typename Function>
double BenchmarkMs(Function function, int iterations) {
  function();
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i)
    function();
  const auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(end - start).count() /
         iterations;
}

void BenchmarkPointwiseF32(bool quick) {
  constexpr int kPixels = 28 * 28;
  constexpr int kInputDepth = 128;
  constexpr int kOutputDepth = 256;
  const int iterations = quick ? 1 : 3;
  std::vector<float> input(kPixels * kInputDepth);
  std::vector<float> weights(kOutputDepth * kInputDepth);
  std::vector<float> packed(weights.size());
  std::vector<float> bias(kOutputDepth);
  std::vector<float> output(kPixels * kOutputDepth);
  FillFloat(&input);
  FillFloat(&weights);
  FillFloat(&bias);
  tflite::optimized_ops::rvv::PackPointwiseWeights(weights.data(), kOutputDepth,
                                                   kInputDepth, packed.data());
  const double scalar_ms = BenchmarkMs(
      [&] {
        rvv_mock::PointwiseConvF32Scalar(
            input.data(), packed.data(), bias.data(), kPixels, kInputDepth,
            kOutputDepth, 0.0f, 6.0f, output.data());
      },
      iterations);
  const double rvv_ms = BenchmarkMs(
      [&] {
        tflite::optimized_ops::rvv::PointwiseConvF32(
            input.data(), packed.data(), bias.data(), kPixels, kInputDepth,
            kOutputDepth, 0.0f, 6.0f, output.data());
      },
      iterations);
  std::cout << "BENCH,pointwise_f32_784x128x256,scalar_ms=" << scalar_ms
            << ",rvv_ms=" << rvv_ms << ",speedup=" << scalar_ms / rvv_ms
            << '\n';
}

void BenchmarkPointwiseUInt8(bool quick) {
  constexpr int kPixels = 14 * 14;
  constexpr int kInputDepth = 256;
  constexpr int kOutputDepth = 512;
  const int iterations = quick ? 1 : 5;
  std::vector<uint8_t> input(kPixels * kInputDepth);
  std::vector<uint8_t> weights(kOutputDepth * kInputDepth);
  std::vector<uint8_t> packed(weights.size());
  std::vector<int32_t> bias(kOutputDepth);
  std::vector<int32_t> output(kPixels * kOutputDepth);
  FillInteger(&input, 0, 255);
  FillInteger(&weights, 0, 255);
  FillInteger(&bias, -10000, 10000);
  tflite::optimized_ops::rvv::PackPointwiseWeights(weights.data(), kOutputDepth,
                                                   kInputDepth, packed.data());
  const double rvv_ms = BenchmarkMs(
      [&] {
        tflite::optimized_ops::rvv::PointwiseConvUInt8ToInt32(
            input.data(), packed.data(), bias.data(), kPixels, kInputDepth,
            kOutputDepth, -123, -119, output.data());
      },
      iterations);
  std::cout << "BENCH,pointwise_uint8_196x256x512,center_input="
            << tflite::optimized_ops::rvv::GetRuntimeConfig()
                   .uint8_center_input_enabled
            << ",rvv_ms=" << rvv_ms << '\n';
}

void BenchmarkDepthwiseF32(bool quick) {
  const Depthwise3x3Params params{/*input_height=*/56,
                                  /*input_width=*/56,
                                  /*channels=*/128,
                                  /*output_height=*/56,
                                  /*output_width=*/56,
                                  /*stride_height=*/1,
                                  /*stride_width=*/1,
                                  /*pad_height=*/1,
                                  /*pad_width=*/1};
  const int iterations = quick ? 1 : 5;
  std::vector<float> input(params.input_height * params.input_width *
                           params.channels);
  std::vector<float> filter(9 * params.channels);
  std::vector<float> bias(params.channels);
  std::vector<float> output(params.output_height * params.output_width *
                            params.channels);
  FillFloat(&input);
  FillFloat(&filter);
  FillFloat(&bias);
  const double scalar_ms = BenchmarkMs(
      [&] {
        rvv_mock::DepthwiseConv3x3F32Scalar(params, input.data(), filter.data(),
                                            bias.data(), 0.0f, 6.0f,
                                            output.data());
      },
      iterations);
  const double rvv_ms = BenchmarkMs(
      [&] {
        tflite::optimized_ops::rvv::DepthwiseConv3x3F32(
            params, input.data(), filter.data(), bias.data(), 0.0f, 6.0f,
            output.data());
      },
      iterations);
  std::cout << "BENCH,depthwise_f32_56x56x128,scalar_ms=" << scalar_ms
            << ",rvv_ms=" << rvv_ms << ",speedup=" << scalar_ms / rvv_ms
            << '\n';
}

void BenchmarkDepthwiseInt8(bool quick) {
  const Depthwise3x3Params params{/*input_height=*/56,
                                  /*input_width=*/56,
                                  /*channels=*/128,
                                  /*output_height=*/56,
                                  /*output_width=*/56,
                                  /*stride_height=*/1,
                                  /*stride_width=*/1,
                                  /*pad_height=*/1,
                                  /*pad_width=*/1};
  const int iterations = quick ? 1 : 5;
  std::vector<int8_t> input(params.input_height * params.input_width *
                            params.channels);
  std::vector<int8_t> filter(9 * params.channels);
  std::vector<int32_t> bias(params.channels);
  std::vector<int32_t> multipliers(params.channels, 1908874353);
  std::vector<int> shifts(params.channels, -8);
  std::vector<int8_t> output(params.output_height * params.output_width *
                             params.channels);
  FillInteger(&input, -128, 127);
  FillInteger(&filter, -127, 127);
  FillInteger(&bias, -10000, 10000);
  const double rvv_ms = BenchmarkMs(
      [&] {
        tflite::optimized_ops::rvv::DepthwiseConv3x3Int8Rows(
            params, input.data(), filter.data(), bias.data(), 5,
            multipliers.data(), shifts.data(), -3, -101, 107, 0,
            params.output_height, output.data());
      },
      iterations);
  std::cout << "BENCH,depthwise_int8_56x56x128,sliding_x="
            << tflite::optimized_ops::rvv::GetRuntimeConfig()
                   .depthwise_sliding_x_enabled
            << ",rvv_ms=" << rvv_ms << '\n';
}

} // namespace

int main(int argc, char **argv) {
  const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
  std::cout << "ENV,vlenb=" << tflite::optimized_ops::rvv::VectorLengthBytes()
            << ",vlen_bits="
            << tflite::optimized_ops::rvv::VectorLengthBytes() * 8 << '\n';

  bool passed = true;
  passed &= TestPointwiseF32(7, 13, 19);
  passed &= TestPointwiseF32(8, 32, 65);
  passed &= TestPointwiseF32(5, 128, 129);
  passed &= TestPointwiseF32(7, 13, 32);
  passed &= TestPointwiseInt8(7, 13, 19);
  passed &= TestPointwiseInt8(8, 32, 65);
  passed &= TestPointwiseInt8(1, 32, 65);
  passed &= TestPointwiseUInt8(7, 13, 19);
  passed &= TestPointwiseUInt8(8, 32, 65);
  passed &= TestRequantizeInt8();
  passed &= TestRequantizeUInt8ToInt8();
  passed &= TestNegativeShiftRequant();
  const DirectConv2DParams direct_conv{/*input_height=*/9,
                                       /*input_width=*/11,
                                       /*input_depth=*/3,
                                       /*output_height=*/5,
                                       /*output_width=*/6,
                                       /*output_depth=*/33,
                                       /*filter_height=*/3,
                                       /*filter_width=*/3,
                                       /*stride_height=*/2,
                                       /*stride_width=*/2,
                                       /*pad_height=*/1,
                                       /*pad_width=*/1};
  passed &= TestDirectConvF32(direct_conv);
  passed &= TestDirectConvInt8(direct_conv);
  passed &= TestDirectConvUInt8(direct_conv);

  const Depthwise3x3Params stride1{/*input_height=*/7,
                                   /*input_width=*/9,
                                   /*channels=*/19,
                                   /*output_height=*/7,
                                   /*output_width=*/9,
                                   /*stride_height=*/1,
                                   /*stride_width=*/1,
                                   /*pad_height=*/1,
                                   /*pad_width=*/1};
  const Depthwise3x3Params stride2{/*input_height=*/8,
                                   /*input_width=*/10,
                                   /*channels=*/65,
                                   /*output_height=*/4,
                                   /*output_width=*/5,
                                   /*stride_height=*/2,
                                   /*stride_width=*/2,
                                   /*pad_height=*/1,
                                   /*pad_width=*/1};
  const Depthwise3x3Params filter5x5{/*input_height=*/7,
                                     /*input_width=*/7,
                                     /*channels=*/33,
                                     /*output_height=*/7,
                                     /*output_width=*/7,
                                     /*stride_height=*/1,
                                     /*stride_width=*/1,
                                     /*pad_height=*/2,
                                     /*pad_width=*/2,
                                     /*filter_height=*/5,
                                     /*filter_width=*/5};
  passed &= TestDepthwiseF32(stride1);
  passed &= TestDepthwiseF32(stride2);
  passed &= TestDepthwiseF32(filter5x5);
  passed &= TestDepthwiseInt8(stride1);
  passed &= TestDepthwiseInt8(stride2);
  passed &= TestDepthwiseInt8(filter5x5);
  passed &= TestDepthwiseInt8Quantized(stride1);

  if (!passed)
    return EXIT_FAILURE;
  BenchmarkPointwiseF32(quick);
  BenchmarkPointwiseUInt8(quick);
  BenchmarkDepthwiseF32(quick);
  BenchmarkDepthwiseInt8(quick);
  return EXIT_SUCCESS;
}
