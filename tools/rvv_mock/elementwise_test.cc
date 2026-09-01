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

// Differential test for the RVV elementwise kernels against the scalar
// arithmetic LiteRT's own tail loops perform.  Every kernel here is required to
// be bit-identical, so the comparison is on exact representation, not epsilon.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "tflite/kernels/internal/common.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_elementwise.h"

namespace {

namespace rvv = tflite::optimized_ops::rvv;

// Sizes around zero, one, and vector-length boundaries for VLEN 128/256/512.
const int kSizes[] = {0,  1,  2,  3,   4,   7,   8,   15,  16,  17,  31,
                      32, 33, 63, 64,  65,  127, 128, 129, 255, 256, 257,
                      511, 512, 513, 1000, 4096};

int failures = 0;

void Report(const char* name, int size, bool ok) {
  if (!ok) {
    std::printf("FAIL,%s,size=%d\n", name, size);
    ++failures;
  }
}

bool SameFloat(const std::vector<float>& a, const std::vector<float>& b) {
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

float Clamp(float v, float lo, float hi) {
  return std::min(std::max(v, lo), hi);
}

}  // namespace

int main() {
  for (int size : kSizes) {
    // ---- float multiply with fused activation ----
    {
      std::vector<float> a(size), b(size), want(size), got(size, -1.0f);
      for (int i = 0; i < size; ++i) {
        a[i] = static_cast<float>((i * 37 + 11) % 251) * 0.031f - 3.9f;
        b[i] = static_cast<float>((i * 53 + 7) % 241) * 0.017f - 2.1f;
      }
      const float lo = -2.0f, hi = 5.0f;
      for (int i = 0; i < size; ++i) want[i] = Clamp(a[i] * b[i], lo, hi);
      const int done =
          rvv::MulElementwiseF32(size, a.data(), b.data(), lo, hi, got.data());
      Report("MulElementwiseF32", size, done == size && SameFloat(want, got));
    }
    // ---- float multiply by a broadcast scalar ----
    {
      std::vector<float> b(size), want(size), got(size, -1.0f);
      const float scalar = 0.37f;
      for (int i = 0; i < size; ++i) {
        b[i] = static_cast<float>((i * 53 + 7) % 241) * 0.017f - 2.1f;
      }
      const float lo = -1.5f, hi = 4.0f;
      for (int i = 0; i < size; ++i) want[i] = Clamp(scalar * b[i], lo, hi);
      const int done = rvv::MulScalarBroadcastF32(size, b.data(), scalar, lo,
                                                  hi, got.data());
      Report("MulScalarBroadcastF32", size, done == size && SameFloat(want, got));
    }
    // ---- int8 maximum / minimum, elementwise and broadcast ----
    {
      std::vector<int8_t> a(size), b(size), want(size), got(size, 0);
      for (int i = 0; i < size; ++i) {
        a[i] = static_cast<int8_t>((i * 29 + 17) % 255 - 128);
        b[i] = static_cast<int8_t>((i * 61 + 5) % 255 - 128);
      }
      for (int i = 0; i < size; ++i) want[i] = std::max(a[i], b[i]);
      int done = rvv::MaximumElementwiseInt8(size, a.data(), b.data(), got.data());
      Report("MaximumElementwiseInt8", size, done == size && want == got);

      for (int i = 0; i < size; ++i) want[i] = std::min(a[i], b[i]);
      done = rvv::MinimumElementwiseInt8(size, a.data(), b.data(), got.data());
      Report("MinimumElementwiseInt8", size, done == size && want == got);

      const int8_t scalar = -7;
      for (int i = 0; i < size; ++i) want[i] = std::max(scalar, b[i]);
      done = rvv::MaximumScalarBroadcastInt8(size, b.data(), scalar, got.data());
      Report("MaximumScalarBroadcastInt8", size, done == size && want == got);

      for (int i = 0; i < size; ++i) want[i] = std::min(scalar, b[i]);
      done = rvv::MinimumScalarBroadcastInt8(size, b.data(), scalar, got.data());
      Report("MinimumScalarBroadcastInt8", size, done == size && want == got);
    }
    // ---- dequantize, both signednesses, against the double reference ----
    {
      const double scale = 0.0235294122248888;
      const int32_t zero_point = -17;
      std::vector<int8_t> qs(size);
      std::vector<uint8_t> qu(size);
      std::vector<float> want(size), got(size, -1.0f);
      for (int i = 0; i < size; ++i) {
        qs[i] = static_cast<int8_t>((i * 29 + 17) % 255 - 128);
        qu[i] = static_cast<uint8_t>((i * 29 + 17) % 255);
      }
      for (int i = 0; i < size; ++i) {
        want[i] = static_cast<float>(scale * (static_cast<int32_t>(qs[i]) -
                                              zero_point));
      }
      int done = rvv::DequantizeRvv<int8_t>(size, qs.data(), zero_point, scale,
                                            got.data());
      Report("DequantizeInt8", size, done == size && SameFloat(want, got));

      for (int i = 0; i < size; ++i) {
        want[i] = static_cast<float>(scale * (static_cast<int32_t>(qu[i]) -
                                              zero_point));
      }
      done = rvv::DequantizeRvv<uint8_t>(size, qu.data(), zero_point, scale,
                                         got.data());
      Report("DequantizeUInt8", size, done == size && SameFloat(want, got));
    }
    // ---- int8 pooling helpers ----
    {
      std::vector<int8_t> in(size), acc(size), want(size), got(size);
      for (int i = 0; i < size; ++i) {
        in[i] = static_cast<int8_t>((i * 29 + 17) % 255 - 128);
        acc[i] = static_cast<int8_t>((i * 43 + 3) % 255 - 128);
      }
      // max-pool accumulate
      want = acc;
      for (int i = 0; i < size; ++i) want[i] = std::max(want[i], in[i]);
      got = acc;
      int done = rvv::MaxPoolAccumulateInt8(size, in.data(), got.data());
      Report("MaxPoolAccumulateInt8", size, done == size && want == got);

      // clamp-and-store
      const int8_t lo = -100, hi = 90;
      for (int i = 0; i < size; ++i) {
        int8_t a = acc[i];
        a = std::min<int8_t>(a, hi);
        a = std::max<int8_t>(a, lo);
        want[i] = a;
      }
      std::fill(got.begin(), got.end(), 0);
      done = rvv::ClampStoreInt8(size, acc.data(), lo, hi, got.data());
      Report("ClampStoreInt8", size, done == size && want == got);

      // average-pool accumulate into int32
      std::vector<int32_t> acc32(size), want32(size);
      for (int i = 0; i < size; ++i) acc32[i] = (i * 131 + 7) % 4001 - 2000;
      want32 = acc32;
      for (int i = 0; i < size; ++i) want32[i] += in[i];
      std::vector<int32_t> got32 = acc32;
      done = rvv::AveragePoolAccumulateInt8(size, in.data(), got32.data());
      Report("AveragePoolAccumulateInt8", size,
             done == size && want32 == got32);

      // average-pool finalize: sign-dependent rounding, clamp, narrow
      for (int filter_count : {1, 3, 4, 9, 25}) {
        for (int i = 0; i < size; ++i) {
          int32_t v = acc32[i];
          int16_t a = v > 0 ? (v + filter_count / 2) / filter_count
                            : (v - filter_count / 2) / filter_count;
          a = std::max<int16_t>(a, lo);
          a = std::min<int16_t>(a, hi);
          want[i] = static_cast<int8_t>(a);
        }
        std::fill(got.begin(), got.end(), 0);
        done = rvv::AveragePoolFinalizeInt8(size, acc32.data(), filter_count,
                                            lo, hi, got.data());
        Report("AveragePoolFinalizeInt8", size, done == size && want == got);
      }
    }
    // ---- quantized multiply, both signednesses ----
    {
      struct Case { int32_t mult; int shift; };
      const Case cases[] = {{1073741824, -1}, {1518500250, -8}, {2147483647, 0},
                            {1131376742, 3}, {1073741824, -15}};
      for (const Case& c : cases) {
        {  // uint8
          std::vector<uint8_t> a(size), b(size), want(size), got(size, 0);
          for (int i = 0; i < size; ++i) {
            a[i] = static_cast<uint8_t>((i * 29 + 17) % 256);
            b[i] = static_cast<uint8_t>((i * 61 + 5) % 256);
          }
          const int32_t o1 = -128, o2 = -128, oo = 7, lo = 0, hi = 255;
          for (int i = 0; i < size; ++i) {
            const int32_t v1 = o1 + a[i], v2 = o2 + b[i];
            const int32_t r =
                oo + tflite::MultiplyByQuantizedMultiplier(v1 * v2, c.mult,
                                                           c.shift);
            want[i] = static_cast<uint8_t>(std::min(hi, std::max(lo, r)));
          }
          const int done = rvv::MulElementwiseQuantized<uint8_t>(
              size, a.data(), b.data(), o1, o2, oo, c.mult, c.shift, lo, hi,
              got.data());
          Report("MulElementwiseUInt8", size, done == size && want == got);
        }
        {  // int8
          std::vector<int8_t> a(size), b(size), want(size), got(size, 0);
          for (int i = 0; i < size; ++i) {
            a[i] = static_cast<int8_t>((i * 29 + 17) % 255 - 128);
            b[i] = static_cast<int8_t>((i * 61 + 5) % 255 - 128);
          }
          const int32_t o1 = 3, o2 = -5, oo = -11, lo = -128, hi = 127;
          for (int i = 0; i < size; ++i) {
            const int32_t v1 = o1 + a[i], v2 = o2 + b[i];
            const int32_t r =
                oo + tflite::MultiplyByQuantizedMultiplier(v1 * v2, c.mult,
                                                           c.shift);
            want[i] = static_cast<int8_t>(std::min(hi, std::max(lo, r)));
          }
          const int done = rvv::MulElementwiseQuantized<int8_t>(
              size, a.data(), b.data(), o1, o2, oo, c.mult, c.shift, lo, hi,
              got.data());
          Report("MulElementwiseInt8", size, done == size && want == got);
        }
      }
    }
    // ---- ArgMax / ArgMin, including tie and NaN behaviour ----
    if (size > 0) {
      std::vector<float> f(size);
      std::vector<int8_t> q(size);
      for (int i = 0; i < size; ++i) {
        f[i] = static_cast<float>((i * 37 + 11) % 251) * 0.031f - 3.9f;
        q[i] = static_cast<int8_t>((i * 29 + 17) % 255 - 128);
      }
      auto ref_argmax_f = [&](const std::vector<float>& v) {
        int idx = 0; float best = v[0];
        for (int i = 1; i < (int)v.size(); ++i) if (v[i] > best) { best = v[i]; idx = i; }
        return idx; };
      auto ref_argmin_f = [&](const std::vector<float>& v) {
        int idx = 0; float best = v[0];
        for (int i = 1; i < (int)v.size(); ++i) if (v[i] < best) { best = v[i]; idx = i; }
        return idx; };
      Report("ArgMaxVectorF32", size,
             rvv::ArgMaxVectorF32Rvv(f.data(), size) == ref_argmax_f(f));
      Report("ArgMinVectorF32", size,
             rvv::ArgMinVectorF32Rvv(f.data(), size) == ref_argmin_f(f));
      // Duplicated maxima must resolve to the first index.
      if (size >= 4) {
        std::vector<float> t(f);
        t[size / 2] = 99.0f; t[size - 1] = 99.0f; t[1] = 99.0f;
        Report("ArgMaxVectorF32Tie", size,
               rvv::ArgMaxVectorF32Rvv(t.data(), size) == ref_argmax_f(t));
      }
      // All-NaN must fall back to index 0, matching the strict comparison.
      {
        std::vector<float> n(size, std::numeric_limits<float>::quiet_NaN());
        Report("ArgMaxVectorF32AllNaN", size,
               rvv::ArgMaxVectorF32Rvv(n.data(), size) == ref_argmax_f(n));
      }
      int idx = 0; int8_t best = q[0];
      for (int i = 1; i < size; ++i) if (q[i] > best) { best = q[i]; idx = i; }
      Report("ArgMaxVectorInt8", size,
             rvv::ArgMaxVectorInt8Rvv(q.data(), size) == idx);
      idx = 0; best = q[0];
      for (int i = 1; i < size; ++i) if (q[i] < best) { best = q[i]; idx = i; }
      Report("ArgMinVectorInt8", size,
             rvv::ArgMinVectorInt8Rvv(q.data(), size) == idx);
    }
  }
  std::printf("%s,failures=%d\n", failures == 0 ? "ALL_PASS" : "FAILED",
              failures);
  return failures == 0 ? 0 : 1;
}
