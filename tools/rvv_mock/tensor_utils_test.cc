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

// Differential test for the RVV tensor_utils routines against the portable
// implementations they replace.
//
// Integer routines are required to be bit-identical.  Float *reductions* are
// not: the portable loops are sequential fmadd chains, and vectorizing a
// reduction reassociates it -- exactly as the Neon implementations of the same
// functions do.  Those are checked for a tight relative bound instead, and the
// observed worst case is printed so a regression in accuracy shows up as a
// number rather than as silence.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "tflite/kernels/internal/optimized/rvv/rvv_tensor_utils_impl.h"
#include "tflite/kernels/internal/reference/portable_tensor_utils_impl.h"

namespace {

namespace tu = tflite::tensor_utils;

int failures = 0;
double worst_relative = 0.0;

void Report(const char* name, int variant, bool ok) {
  if (!ok) {
    std::printf("FAIL,%s,variant=%d\n", name, variant);
    ++failures;
  }
}

uint32_t Next(uint32_t* state) {
  *state = *state * 1664525u + 1013904223u;
  return *state >> 8;
}

float NextFloat(uint32_t* state) {
  return static_cast<float>(Next(state) % 20001) / 10000.0f - 1.0f;
}

// Relative agreement, for the reassociated float reductions only.
bool CloseEnough(const float* want, const float* got, int size,
                 double tolerance) {
  bool ok = true;
  for (int i = 0; i < size; ++i) {
    const double scale = std::max(1e-6, std::fabs(static_cast<double>(want[i])));
    const double relative = std::fabs(static_cast<double>(want[i]) -
                                      static_cast<double>(got[i])) / scale;
    worst_relative = std::max(worst_relative, relative);
    if (!(relative <= tolerance)) ok = false;
  }
  return ok;
}

const int kSizes[] = {1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33,
                      63, 64, 65, 127, 128, 129, 255, 256, 1000};

// --- exact integer routines -------------------------------------------------

void TestIntegerRoutines() {
  int variant = 0;
  for (int size : kSizes) {
    uint32_t state = 991u + variant;

    // Sub1Vector (int16)
    {
      std::vector<int16_t> in(size), want(size), got(size);
      for (auto& v : in) v = static_cast<int16_t>(Next(&state));
      tu::PortableSub1Vector(in.data(), size, want.data());
      tu::RvvSub1Vector(in.data(), size, got.data());
      Report("sub1vector_int16", variant,
             std::memcmp(want.data(), got.data(), size * 2) == 0);
    }
    // CwiseAdd / CwiseMul / clipping on int16
    {
      std::vector<int16_t> a(size), b(size), want(size), got(size);
      for (int i = 0; i < size; ++i) {
        a[i] = static_cast<int16_t>(Next(&state));
        b[i] = static_cast<int16_t>(Next(&state));
      }
      tu::PortableCwiseAdd(a.data(), b.data(), 1, size, want.data());
      tu::RvvCwiseAdd(a.data(), b.data(), 1, size, got.data());
      Report("cwise_add_int16", variant,
             std::memcmp(want.data(), got.data(), size * 2) == 0);

      for (int shift : {0, 1, 7, 15, 30}) {
        tu::PortableCwiseMul(a.data(), b.data(), 1, size, shift, want.data());
        tu::RvvCwiseMul(a.data(), b.data(), 1, size, shift, got.data());
        Report("cwise_mul_int16", variant,
               std::memcmp(want.data(), got.data(), size * 2) == 0);
      }

      std::vector<int8_t> want8(size), got8(size);
      for (int shift : {-8, -3, 0, 2}) {
        tu::PortableCwiseMul(a.data(), b.data(), 1717986918, shift, 1, size, -5,
                             want8.data());
        tu::RvvCwiseMul(a.data(), b.data(), 1717986918, shift, 1, size, -5,
                        got8.data());
        Report("cwise_mul_int16_to_int8", variant,
               std::memcmp(want8.data(), got8.data(), size) == 0);
      }

      std::vector<int16_t> clip_want = a, clip_got = a;
      tu::PortableCwiseClipping(clip_want.data(), size, int16_t{1000});
      tu::RvvCwiseClipping(clip_got.data(), size, int16_t{1000});
      Report("cwise_clipping_int16", variant,
             std::memcmp(clip_want.data(), clip_got.data(), size * 2) == 0);
    }
    // int8 vectors
    {
      std::vector<int8_t> in(size), clip_want(size), clip_got(size);
      for (auto& v : in) v = static_cast<int8_t>(Next(&state));
      clip_want = in;
      clip_got = in;
      tu::PortableCwiseClipping(clip_want.data(), size, int8_t{40});
      tu::RvvCwiseClipping(clip_got.data(), size, int8_t{40});
      Report("cwise_clipping_int8", variant,
             std::memcmp(clip_want.data(), clip_got.data(), size) == 0);

      Report("is_zero_vector_int8", variant,
             tu::PortableIsZeroVector(in.data(), size) ==
                 tu::RvvIsZeroVector(in.data(), size));
      std::vector<int8_t> zeros(size, 0);
      Report("is_zero_vector_int8_all_zero", variant,
             tu::PortableIsZeroVector(zeros.data(), size) ==
                 tu::RvvIsZeroVector(zeros.data(), size));

      std::vector<float> want(size), got(size);
      tu::PortableVectorScalarMultiply(in.data(), size, 0.0125f, want.data());
      tu::RvvVectorScalarMultiply(in.data(), size, 0.0125f, got.data());
      Report("vector_scalar_multiply", variant,
             std::memcmp(want.data(), got.data(), size * sizeof(float)) == 0);

      std::vector<int32_t> rwant(4, 0), rgot(4, 0);
      if (size % 4 == 0 || size >= 4) {
        const int reduction = size / 4 > 0 ? size / 4 : 1;
        rwant.assign(4, 0);
        rgot.assign(4, 0);
        tu::PortableReductionSumVector(in.data(), rwant.data(), 4, reduction);
        tu::RvvReductionSumVector(in.data(), rgot.data(), 4, reduction);
        Report("reduction_sum_int8", variant,
               std::memcmp(rwant.data(), rgot.data(), 4 * 4) == 0);
      }

      std::vector<int32_t> mwant(4, 7), mgot(4, 7);
      const int cols = size;
      std::vector<int8_t> matrix(static_cast<size_t>(cols) * 4);
      for (auto& v : matrix) v = static_cast<int8_t>(Next(&state));
      tu::PortableMatrixScalarMultiplyAccumulate(matrix.data(), -3, 4, cols,
                                                 mwant.data());
      tu::RvvMatrixScalarMultiplyAccumulate(matrix.data(), -3, 4, cols,
                                            mgot.data());
      Report("matrix_scalar_multiply_accumulate", variant,
             std::memcmp(mwant.data(), mgot.data(), 4 * 4) == 0);
    }
    // Sigmoid / tanh on int16, and the batched cwise product.
    {
      std::vector<int16_t> in(size), want(size), got(size);
      for (auto& v : in) v = static_cast<int16_t>(Next(&state));
      tu::PortableApplySigmoid(in.data(), 1, size, want.data());
      tu::RvvApplySigmoid(in.data(), 1, size, got.data());
      Report("apply_sigmoid", variant,
             std::memcmp(want.data(), got.data(), size * 2) == 0);
      for (int bits = 0; bits <= 6; ++bits) {
        tu::PortableApplyTanh(bits, in.data(), 1, size, want.data());
        tu::RvvApplyTanh(bits, in.data(), 1, size, got.data());
        Report("apply_tanh", variant,
               std::memcmp(want.data(), got.data(), size * 2) == 0);
      }

      std::vector<int16_t> batch(size), rwant(size), rgot(size);
      for (int i = 0; i < size; ++i) {
        batch[i] = static_cast<int16_t>(Next(&state));
        rwant[i] = rgot[i] = static_cast<int16_t>(Next(&state));
      }
      tu::PortableVectorBatchVectorCwiseProductAccumulate(
          in.data(), size, batch.data(), 1, 1717986918, -6, rwant.data());
      tu::RvvVectorBatchVectorCwiseProductAccumulate(
          in.data(), size, batch.data(), 1, 1717986918, -6, rgot.data());
      Report("vector_batch_vector_cwise_product_accumulate", variant,
             std::memcmp(rwant.data(), rgot.data(), size * 2) == 0);
    }
    // Float elementwise routines are exact: no reduction is involved.
    {
      std::vector<float> in(size), want(size), got(size);
      for (auto& v : in) v = NextFloat(&state);
      tu::PortableSub1Vector(in.data(), size, want.data());
      tu::RvvSub1Vector(in.data(), size, got.data());
      Report("sub1vector_float", variant,
             std::memcmp(want.data(), got.data(), size * sizeof(float)) == 0);

      std::vector<float> clip_want = in, clip_got = in;
      tu::PortableCwiseClipping(clip_want.data(), size, 0.25f);
      tu::RvvCwiseClipping(clip_got.data(), size, 0.25f);
      Report("cwise_clipping_float", variant,
             std::memcmp(clip_want.data(), clip_got.data(),
                         size * sizeof(float)) == 0);

      Report("is_zero_vector_float", variant,
             tu::PortableIsZeroVector(in.data(), size) ==
                 tu::RvvIsZeroVector(in.data(), size));

      std::vector<int8_t> qwant(size), qgot(size);
      float wmin, wmax, wscale, gmin, gmax, gscale;
      tu::PortableSymmetricQuantizeFloats(in.data(), size, qwant.data(), &wmin,
                                          &wmax, &wscale);
      tu::RvvSymmetricQuantizeFloats(in.data(), size, qgot.data(), &gmin, &gmax,
                                     &gscale);
      Report("symmetric_quantize_floats", variant,
             wmin == gmin && wmax == gmax && wscale == gscale &&
                 std::memcmp(qwant.data(), qgot.data(), size) == 0);
    }
    ++variant;
  }
}

// --- reassociated float reductions -----------------------------------------

void TestFloatReductions() {
  int variant = 0;
  // 1e-5 relative is far tighter than the task statement's operator-level
  // requirement and is where a genuine mistake, as opposed to reassociation,
  // would land.
  const double kTolerance = 1e-5;
  for (int size : kSizes) {
    uint32_t state = 2024u + variant;
    std::vector<float> a(size), b(size);
    for (int i = 0; i < size; ++i) {
      a[i] = NextFloat(&state);
      b[i] = NextFloat(&state);
    }
    const float want_dot = tu::PortableVectorVectorDotProduct(a.data(),
                                                              b.data(), size);
    const float got_dot = tu::RvvVectorVectorDotProduct(a.data(), b.data(),
                                                        size);
    Report("vector_vector_dot_product", variant,
           CloseEnough(&want_dot, &got_dot, 1, kTolerance));

    const int rows = 4;
    std::vector<float> matrix(static_cast<size_t>(rows) * size);
    for (auto& v : matrix) v = NextFloat(&state);
    std::vector<float> want(rows, 0.5f), got(rows, 0.5f);
    tu::PortableMatrixBatchVectorMultiplyAccumulate(matrix.data(), rows, size,
                                                    a.data(), 1, want.data());
    tu::RvvMatrixBatchVectorMultiplyAccumulate(matrix.data(), rows, size,
                                               a.data(), 1, got.data());
    Report("matrix_batch_vector_multiply_accumulate", variant,
           CloseEnough(want.data(), got.data(), rows, kTolerance));

    std::vector<float> rwant(4), rgot(4);
    const int reduction = std::max(1, size / 4);
    std::vector<float> flat(static_cast<size_t>(reduction) * 4);
    for (auto& v : flat) v = NextFloat(&state);
    tu::PortableReductionSumVector(flat.data(), rwant.data(), 4, reduction);
    tu::RvvReductionSumVector(flat.data(), rgot.data(), 4, reduction);
    Report("reduction_sum_float", variant,
           CloseEnough(rwant.data(), rgot.data(), 4, kTolerance));

    std::vector<float> nwant(size), ngot(size);
    tu::PortableMeanStddevNormalization(a.data(), nwant.data(), size, 1);
    tu::RvvMeanStddevNormalization(a.data(), ngot.data(), size, 1);
    Report("mean_stddev_normalization", variant,
           CloseEnough(nwant.data(), ngot.data(), size, kTolerance));
    ++variant;
  }
}

}  // namespace

int main() {
  TestIntegerRoutines();
  TestFloatReductions();
  std::printf("worst_relative_float_reduction=%.3g\n", worst_relative);
  if (failures == 0) {
    std::printf("ALL_PASS\n");
    return 0;
  }
  std::printf("FAILURES,%d\n", failures);
  return 1;
}
