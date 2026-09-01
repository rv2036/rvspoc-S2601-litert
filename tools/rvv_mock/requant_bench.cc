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
#include <riscv_vector.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"

namespace {

using tflite::optimized_ops::rvv::MultiplyByQuantizedMultiplierExact;

void SetRoundingMode(unsigned int mode) {
  asm volatile("csrw vxrm, %0" : : "r"(mode));
}

void RequantVector(const int32_t* input, const int32_t* multipliers,
                   int32_t* output, size_t size, int shift,
                   unsigned int rounding_mode) {
  SetRoundingMode(rounding_mode);
  size_t offset = 0;
  while (offset < size) {
    const size_t vl = __riscv_vsetvl_e32m4(size - offset);
    vint32m4_t values = __riscv_vle32_v_i32m4(input + offset, vl);
    const vint32m4_t multiplier =
        __riscv_vle32_v_i32m4(multipliers + offset, vl);
    if (shift > 0) {
      values = __riscv_vsll_vx_i32m4(values, shift, vl);
    }
    values = __riscv_vsmul_vv_i32m4(values, multiplier, vl);
    if (shift < 0) {
      values = __riscv_vssra_vx_i32m4(values, -shift, vl);
    }
    __riscv_vse32_v_i32m4(output + offset, values, vl);
    offset += vl;
  }
}

void RequantVectorExact(const int32_t* input, const int32_t* multipliers,
                        int32_t* output, size_t size, int shift) {
  SetRoundingMode(0);
  size_t offset = 0;
  while (offset < size) {
    const size_t vl = __riscv_vsetvl_e32m4(size - offset);
    vint32m4_t values = __riscv_vle32_v_i32m4(input + offset, vl);
    const vint32m4_t multiplier =
        __riscv_vle32_v_i32m4(multipliers + offset, vl);
    if (shift > 0) {
      values = __riscv_vsll_vx_i32m4(values, shift, vl);
    }
    values = __riscv_vsmul_vv_i32m4(values, multiplier, vl);
    if (shift < 0) {
      const int right_shift = -shift;
      const int32_t remainder_mask =
          static_cast<int32_t>((static_cast<uint64_t>(1) << right_shift) - 1);
      const int32_t halfway =
          static_cast<int32_t>(static_cast<uint32_t>(1) << (right_shift - 1));
      const vint32m4_t remainder =
          __riscv_vand_vx_i32m4(values, remainder_mask, vl);
      const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
      const vbool8_t exact_half =
          __riscv_vmseq_vx_i32m4_b8(remainder, halfway, vl);
      const vbool8_t correct = __riscv_vmand_mm_b8(negative, exact_half, vl);
      values = __riscv_vssra_vx_i32m4(values, right_shift, vl);
      values = __riscv_vsub_vx_i32m4_m(correct, values, 1, vl);
    }
    __riscv_vse32_v_i32m4(output + offset, values, vl);
    offset += vl;
  }
}

void RequantVectorExactPrebias(const int32_t* input,
                               const int32_t* multipliers, int32_t* output,
                               size_t size, int shift) {
  SetRoundingMode(0);
  size_t offset = 0;
  while (offset < size) {
    const size_t vl = __riscv_vsetvl_e32m4(size - offset);
    vint32m4_t values = __riscv_vle32_v_i32m4(input + offset, vl);
    const vint32m4_t multiplier =
        __riscv_vle32_v_i32m4(multipliers + offset, vl);
    if (shift > 0) {
      values = __riscv_vsll_vx_i32m4(values, shift, vl);
    }
    values = __riscv_vsmul_vv_i32m4(values, multiplier, vl);
    if (shift < 0) {
      const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
      values = __riscv_vssub_vx_i32m4_m(negative, values, 1, vl);
      values = __riscv_vssra_vx_i32m4(values, -shift, vl);
    }
    __riscv_vse32_v_i32m4(output + offset, values, vl);
    offset += vl;
  }
}

void RequantVectorExactPerLane(const int32_t* input, const int32_t* multipliers,
                               const int32_t* shifts, int32_t* output,
                               size_t size) {
  SetRoundingMode(0);
  size_t offset = 0;
  while (offset < size) {
    const size_t vl = __riscv_vsetvl_e32m4(size - offset);
    vint32m4_t values = __riscv_vle32_v_i32m4(input + offset, vl);
    const vint32m4_t multiplier =
        __riscv_vle32_v_i32m4(multipliers + offset, vl);
    const vint32m4_t lane_shift = __riscv_vle32_v_i32m4(shifts + offset, vl);
    const vint32m4_t left_shift = __riscv_vmax_vx_i32m4(lane_shift, 0, vl);
    const vuint32m4_t left_shift_u =
        __riscv_vreinterpret_v_i32m4_u32m4(left_shift);
    values = __riscv_vsll_vv_i32m4(values, left_shift_u, vl);
    values = __riscv_vsmul_vv_i32m4(values, multiplier, vl);

    vint32m4_t right_shift = __riscv_vrsub_vx_i32m4(lane_shift, 0, vl);
    right_shift = __riscv_vmax_vx_i32m4(right_shift, 0, vl);
    const vuint32m4_t right_shift_u =
        __riscv_vreinterpret_v_i32m4_u32m4(right_shift);
    const vint32m4_t ones = __riscv_vmv_v_x_i32m4(1, vl);
    vint32m4_t remainder_mask = __riscv_vsll_vv_i32m4(ones, right_shift_u, vl);
    remainder_mask = __riscv_vsub_vx_i32m4(remainder_mask, 1, vl);
    const vint32m4_t remainder =
        __riscv_vand_vv_i32m4(values, remainder_mask, vl);
    vint32m4_t half_shift = __riscv_vsub_vx_i32m4(right_shift, 1, vl);
    half_shift = __riscv_vmax_vx_i32m4(half_shift, 0, vl);
    const vuint32m4_t half_shift_u =
        __riscv_vreinterpret_v_i32m4_u32m4(half_shift);
    const vint32m4_t halfway = __riscv_vsll_vv_i32m4(ones, half_shift_u, vl);
    const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
    const vbool8_t exact_half =
        __riscv_vmseq_vv_i32m4_b8(remainder, halfway, vl);
    const vbool8_t has_right_shift =
        __riscv_vmsgt_vx_i32m4_b8(right_shift, 0, vl);
    vbool8_t correct = __riscv_vmand_mm_b8(negative, exact_half, vl);
    correct = __riscv_vmand_mm_b8(correct, has_right_shift, vl);
    values = __riscv_vssra_vv_i32m4(values, right_shift_u, vl);
    values = __riscv_vsub_vx_i32m4_m(correct, values, 1, vl);
    __riscv_vse32_v_i32m4(output + offset, values, vl);
    offset += vl;
  }
}

void NarrowVector(const int32_t* input, int8_t* output, size_t size,
                  unsigned int rounding_mode) {
  SetRoundingMode(rounding_mode);
  size_t offset = 0;
  while (offset < size) {
    const size_t vl = __riscv_vsetvl_e8m1(size - offset);
    const vint32m4_t wide = __riscv_vle32_v_i32m4(input + offset, vl);
    const vint16m2_t half = __riscv_vnclip_wx_i16m2(wide, 7, vl);
    const vint8m1_t narrow = __riscv_vnclip_wx_i8m1(half, 7, vl);
    __riscv_vse8_v_i8m1(output + offset, narrow, vl);
    offset += vl;
  }
}

__attribute__((noinline, optimize("no-tree-vectorize"))) void RequantScalar(
    const int32_t* input, const int32_t* multipliers, int32_t* output,
    size_t size, int shift) {
  for (size_t index = 0; index < size; ++index) {
    output[index] = MultiplyByQuantizedMultiplierExact(
        input[index], multipliers[index], shift);
  }
}

template <typename Function>
double TimeMilliseconds(Function function, int iterations) {
  const auto start = std::chrono::steady_clock::now();
  for (int iteration = 0; iteration < iterations; ++iteration) function();
  const auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(end - start).count() /
         iterations;
}

uint64_t Checksum(const std::vector<int32_t>& values) {
  uint64_t checksum = 0;
  for (int32_t value : values) {
    checksum = checksum * 1315423911u + static_cast<uint32_t>(value);
  }
  return checksum;
}

uint64_t Checksum(const std::vector<int8_t>& values) {
  uint64_t checksum = 0;
  for (int8_t value : values) {
    checksum = checksum * 1315423911u + static_cast<uint8_t>(value);
  }
  return checksum;
}

}  // namespace

int main(int argc, char** argv) {
  const size_t element_count =
      argc > 1 ? static_cast<size_t>(std::strtoull(argv[1], nullptr, 10))
               : 262144;
  const int iterations = argc > 2 ? std::atoi(argv[2]) : 20;
  if (element_count == 0 || iterations <= 0) {
    std::cerr << "Usage: rvv_requant_bench [elements] [iterations]\n";
    return 2;
  }

  std::mt19937 rng(0x52565154);
  std::uniform_int_distribution<int32_t> input_distribution(
      std::numeric_limits<int32_t>::min() + 1,
      std::numeric_limits<int32_t>::max());
  std::uniform_int_distribution<int32_t> multiplier_distribution(1 << 29,
                                                                 INT32_MAX);
  std::vector<int32_t> input(element_count);
  std::vector<int32_t> multipliers(element_count);
  std::vector<int32_t> expected(element_count);
  std::vector<int32_t> actual(element_count);
  std::vector<int32_t> shifts(element_count);
  std::vector<int8_t> narrowed(element_count);
  for (size_t index = 0; index < element_count; ++index) {
    input[index] = input_distribution(rng);
    multipliers[index] = multiplier_distribution(rng);
    shifts[index] = 3 - static_cast<int32_t>(index % 19);
  }

  std::cout << "ENV,vlenb=" << tflite::optimized_ops::rvv::VectorLengthBytes()
            << ",elements=" << element_count << ",iterations=" << iterations
            << '\n';
  for (int shift : {3, 1, 0, -1, -7, -15}) {
    for (size_t index = 0; index < element_count; ++index) {
      expected[index] = MultiplyByQuantizedMultiplierExact(
          input[index], multipliers[index], shift);
    }
    for (unsigned int mode = 0; mode < 4; ++mode) {
      RequantVector(input.data(), multipliers.data(), actual.data(),
                    element_count, shift, mode);
      size_t mismatches = 0;
      uint64_t max_error = 0;
      for (size_t index = 0; index < element_count; ++index) {
        if (expected[index] != actual[index]) ++mismatches;
        const int64_t difference = static_cast<int64_t>(expected[index]) -
                                   static_cast<int64_t>(actual[index]);
        const uint64_t error =
            static_cast<uint64_t>(difference < 0 ? -difference : difference);
        if (error > max_error) max_error = error;
      }
      std::cout << "VALIDATE,vsmul_vssra,shift=" << shift << ",vxrm=" << mode
                << ",mismatches=" << mismatches << ",max_error=" << max_error
                << '\n';
    }
    RequantVectorExact(input.data(), multipliers.data(), actual.data(),
                       element_count, shift);
    size_t exact_mismatches = 0;
    for (size_t index = 0; index < element_count; ++index) {
      if (expected[index] != actual[index]) ++exact_mismatches;
    }
    std::cout << "VALIDATE,vsmul_vssra_corrected,shift=" << shift
              << ",mismatches=" << exact_mismatches << '\n';
    RequantVectorExactPrebias(input.data(), multipliers.data(), actual.data(),
                              element_count, shift);
    size_t prebias_mismatches = 0;
    for (size_t index = 0; index < element_count; ++index) {
      if (expected[index] != actual[index]) ++prebias_mismatches;
    }
    std::cout << "VALIDATE,vsmul_vssra_prebias,shift=" << shift
              << ",mismatches=" << prebias_mismatches << '\n';
  }
  for (size_t index = 0; index < element_count; ++index) {
    expected[index] = MultiplyByQuantizedMultiplierExact(
        input[index], multipliers[index], shifts[index]);
  }
  RequantVectorExactPerLane(input.data(), multipliers.data(), shifts.data(),
                            actual.data(), element_count);
  size_t per_lane_mismatches = 0;
  for (size_t index = 0; index < element_count; ++index) {
    if (expected[index] != actual[index]) ++per_lane_mismatches;
  }
  std::cout << "VALIDATE,vsmul_vssra_per_lane,mismatches="
            << per_lane_mismatches << '\n';
  const int benchmark_shift = -7;
  const double scalar_ms = TimeMilliseconds(
      [&] {
        RequantScalar(input.data(), multipliers.data(), actual.data(),
                      element_count, benchmark_shift);
      },
      iterations);
  const uint64_t scalar_checksum = Checksum(actual);
  const double vector_ms = TimeMilliseconds(
      [&] {
        RequantVector(input.data(), multipliers.data(), actual.data(),
                      element_count, benchmark_shift, 0);
      },
      iterations);
  const uint64_t vector_checksum = Checksum(actual);
  const double exact_vector_ms = TimeMilliseconds(
      [&] {
        RequantVectorExact(input.data(), multipliers.data(), actual.data(),
                           element_count, benchmark_shift);
      },
      iterations);
  const uint64_t exact_vector_checksum = Checksum(actual);
  const double prebias_vector_ms = TimeMilliseconds(
      [&] {
        RequantVectorExactPrebias(input.data(), multipliers.data(),
                                  actual.data(), element_count,
                                  benchmark_shift);
      },
      iterations);
  const uint64_t prebias_vector_checksum = Checksum(actual);
  const double narrow_ms = TimeMilliseconds(
      [&] { NarrowVector(input.data(), narrowed.data(), element_count, 0); },
      iterations);
  const uint64_t narrow_checksum = Checksum(narrowed);

  std::cout << "BENCH,scalar_exact,ms=" << scalar_ms
            << ",checksum=" << scalar_checksum << '\n';
  std::cout << "BENCH,vsmul_vssra_rnu,ms=" << vector_ms
            << ",checksum=" << vector_checksum << '\n';
  std::cout << "BENCH,vsmul_vssra_corrected,ms=" << exact_vector_ms
            << ",checksum=" << exact_vector_checksum << '\n';
  std::cout << "BENCH,vsmul_vssra_prebias,ms=" << prebias_vector_ms
            << ",checksum=" << prebias_vector_checksum << '\n';
  std::cout << "BENCH,vnclip_x2_rnu,ms=" << narrow_ms
            << ",checksum=" << narrow_checksum << '\n';
  return 0;
}
