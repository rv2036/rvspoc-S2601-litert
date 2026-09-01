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

// Differential test for the RVV lookup-table, mean and softmax kernels against
// the scalar arithmetic the corresponding LiteRT kernels perform.  Every
// kernel here is required to be bit-identical, including the float normalizer
// of softmax, so floats are compared on their exact representation.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "tflite/kernels/internal/common.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_activation.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_elementwise.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_reduce.h"

namespace {

namespace rvv = tflite::optimized_ops::rvv;

int failures = 0;

void Report(const char* name, int variant, bool ok) {
  if (!ok) {
    std::printf("FAIL,%s,variant=%d\n", name, variant);
    ++failures;
  }
}

// A cheap reproducible generator; the exact stream does not matter as long as
// it is identical between the two implementations under test.
uint32_t Next(uint32_t* state) {
  *state = *state * 1664525u + 1013904223u;
  return *state >> 8;
}

// ---------------------------------------------------------------------------
// LUT

void TestLookupTable() {
  const int kSizes[] = {0, 1, 2, 3, 7, 15, 16, 17, 31, 63, 64, 65,
                        127, 128, 129, 255, 256, 257, 511, 1000, 4096};
  uint32_t state = 12345;
  uint8_t table[256];
  for (int i = 0; i < 256; ++i) table[i] = static_cast<uint8_t>(Next(&state));
  int variant = 0;
  for (int size : kSizes) {
    std::vector<uint8_t> input(size), want(size), got(size, 0);
    for (int i = 0; i < size; ++i) {
      input[i] = static_cast<uint8_t>(Next(&state));
      want[i] = table[input[i]];
    }
    const int done =
        rvv::LookupTableRvv(input.data(), size, table, got.data());
    Report("lut", variant++,
           done == size &&
               std::memcmp(want.data(), got.data(), size) == 0);
  }
}

// ---------------------------------------------------------------------------
// Mean

template <typename T>
void TestMeanFor(int depth, int height, int width, int32_t multiplier,
                 int shift, int32_t bias, int variant) {
  constexpr int32_t kMin = std::numeric_limits<T>::min();
  constexpr int32_t kMax = std::numeric_limits<T>::max();
  uint32_t state = 777u + variant;
  std::vector<T> input(static_cast<size_t>(height) * width * depth);
  for (auto& value : input) {
    value = static_cast<T>(Next(&state));
  }
  std::vector<T> want(depth, 0), got(depth, 0);

  for (int d = 0; d < depth; ++d) {
    int acc = 0;
    for (int h = 0; h < height; ++h) {
      for (int w = 0; w < width; ++w) {
        acc += input[(static_cast<size_t>(h) * width + w) * depth + d];
      }
    }
    acc = tflite::MultiplyByQuantizedMultiplier(acc, multiplier, shift);
    acc += bias;
    acc = std::min(std::max(acc, kMin), kMax);
    want[d] = static_cast<T>(acc);
  }

  rvv::MeanImplRvv<T>(input.data(), depth, height, width, multiplier, shift,
                      bias, kMin, kMax, 0, depth, got.data());
  Report(std::is_same<T, int8_t>::value ? "mean_int8" : "mean_uint8", variant,
         std::memcmp(want.data(), got.data(), depth * sizeof(T)) == 0);

  // A partial channel range must leave the untouched lanes alone; that is how
  // the threaded MeanWorkerTask splits the work.
  if (depth >= 8) {
    std::vector<T> partial(depth, static_cast<T>(0x5a));
    const int start = 3, end = depth - 2;
    rvv::MeanImplRvv<T>(input.data(), depth, height, width, multiplier, shift,
                        bias, kMin, kMax, start, end, partial.data());
    bool ok = true;
    for (int d = 0; d < depth; ++d) {
      const T expected =
          (d >= start && d < end) ? want[d] : static_cast<T>(0x5a);
      if (partial[d] != expected) ok = false;
    }
    Report(std::is_same<T, int8_t>::value ? "mean_int8_range"
                                          : "mean_uint8_range",
           variant, ok);
  }
}

void TestMean() {
  struct Case {
    int depth, height, width, shift;
    int32_t multiplier, bias;
  };
  // Shifts on both sides of zero, depths around the VLEN boundaries, and the
  // 7x7 / 3x3 spatial shapes the contest models actually reduce over.
  const Case kCases[] = {
      {1, 1, 1, -1, 1073741824, 0},      {3, 7, 7, -8, 1717986918, 5},
      {8, 7, 7, -6, 1500000000, -3},     {16, 3, 3, -12, 2000000000, 0},
      {17, 7, 7, -9, 1234567890, 11},    {32, 7, 7, -7, 1073741824, -7},
      {33, 2, 5, -3, 900000000, 2},      {64, 7, 7, -10, 1999999999, 0},
      {96, 7, 7, -11, 1111111111, 4},    {128, 7, 7, -9, 1600000000, -9},
      {129, 1, 9, -5, 1073741825, 1},    {256, 7, 7, -13, 2100000000, 0},
      {320, 7, 7, -8, 1300000000, 6},    {1280, 7, 7, -12, 1789569706, -2},
      {24, 7, 7, 1, 1073741824, 0},      {40, 4, 4, 2, 1200000000, 3},
  };
  int variant = 0;
  for (const Case& c : kCases) {
    TestMeanFor<int8_t>(c.depth, c.height, c.width, c.multiplier, c.shift,
                        c.bias, variant);
    TestMeanFor<uint8_t>(c.depth, c.height, c.width, c.multiplier, c.shift,
                         c.bias, variant);
    ++variant;
  }
}

// ---------------------------------------------------------------------------
// Softmax
//
// The scalar side below is a transcription of optimized_ops::Softmax for the
// quantized types, including the non-aarch64 QuantizeSoftmaxOutput rule.

template <typename Out>
int32_t QuantizeSoftmaxOutputScalar(float prob_rescaled, int32_t zero_point) {
  if (std::is_same<Out, uint8_t>::value) {
    return static_cast<int32_t>(prob_rescaled + 0.5f);
  }
  return static_cast<int32_t>(std::round(prob_rescaled)) + zero_point;
}

template <typename In, typename Out>
void TestSoftmaxFor(int last_dim, float scale, int32_t zero_point,
                    int variant) {
  uint32_t state = 4242u + variant * 31u;
  std::vector<In> input(last_dim);
  for (auto& value : input) value = static_cast<In>(Next(&state));

  // params.table is the 256-entry exp() table PopulateSoftmaxLookupTable
  // fills; its exact contents do not matter to the comparison, only that both
  // sides read the same array.
  // Over-allocated: for int8 the base pointer &table[255 - max_val] can sit up
  // to 128 entries past the meaningful 256, and only the first 256 entries are
  // ever dereferenced.  The padding keeps the pointer arithmetic in bounds
  // here even though the kernel under test never reads it.
  std::vector<float> table(384);
  for (int i = 0; i < 256; ++i) {
    table[i] = std::exp(-scale * static_cast<float>(255 - i));
  }

  const int32_t clamp_max = std::numeric_limits<Out>::max();
  const int32_t clamp_min = std::numeric_limits<Out>::min();

  int32_t want_max = std::numeric_limits<In>::min();
  for (int j = 0; j < last_dim; ++j) {
    want_max = std::max(want_max, static_cast<int32_t>(input[j]));
  }
  const int32_t got_max = rvv::SoftmaxFindMaxRvv<In>(input.data(), last_dim);
  Report("softmax_max", variant, want_max == got_max);

  const int32_t max_uint8 = std::numeric_limits<uint8_t>::max();
  // Exactly how optimized_ops::Softmax forms it.  Because want_max is the row
  // maximum, 255 - want_max + input[j] stays inside [0, 255] for both In
  // types, even though the base pointer itself can sit past the table.
  const float* table_offset = &table[max_uint8 - want_max];

  float want_sum = 0.0f;
  for (int j = 0; j < last_dim; ++j) want_sum += table_offset[input[j]];
  const float got_sum =
      rvv::SoftmaxSumExpRvv<In>(input.data(), last_dim, table_offset);
  Report("softmax_sum", variant,
         std::memcmp(&want_sum, &got_sum, sizeof(float)) == 0);

  const float inv_sum_exp = 1.0f / (want_sum * scale);
  std::vector<Out> want(last_dim), got(last_dim, static_cast<Out>(0));
  for (int j = 0; j < last_dim; ++j) {
    const float prob_rescaled = table_offset[input[j]] * inv_sum_exp;
    const int32_t prob_quantized =
        QuantizeSoftmaxOutputScalar<Out>(prob_rescaled, zero_point);
    want[j] = static_cast<Out>(
        std::max(std::min(clamp_max, prob_quantized), clamp_min));
  }
  rvv::SoftmaxNormalizeRvv<In, Out>(input.data(), last_dim, table_offset,
                                    inv_sum_exp, zero_point, clamp_min,
                                    clamp_max, got.data());
  Report("softmax_normalize", variant,
         std::memcmp(want.data(), got.data(), last_dim * sizeof(Out)) == 0);
}

void TestSoftmax() {
  const int kDims[] = {1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64,
                       65, 127, 128, 129, 255, 256, 1001, 1024};
  int variant = 0;
  for (int dim : kDims) {
    TestSoftmaxFor<int8_t, int8_t>(dim, 0.05f, -128, variant);
    TestSoftmaxFor<uint8_t, uint8_t>(dim, 0.05f, 0, variant);
    ++variant;
  }
}

}  // namespace

int main() {
  TestLookupTable();
  TestMean();
  TestSoftmax();
  if (failures == 0) {
    std::printf("ALL_PASS\n");
    return 0;
  }
  std::printf("FAILURES,%d\n", failures);
  return 1;
}
