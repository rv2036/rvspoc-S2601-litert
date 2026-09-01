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
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"

#ifndef TFLITE_RVV_INT8_REQUANT_PAIR_BLOCKS
#define TFLITE_RVV_INT8_REQUANT_PAIR_BLOCKS 0
#endif

#ifndef TFLITE_RVV_INT8_REQUANT_TRIPLE_BLOCKS
#define TFLITE_RVV_INT8_REQUANT_TRIPLE_BLOCKS 0
#endif

#ifndef TFLITE_RVV_INT8_REQUANT_QUAD_BLOCKS
#define TFLITE_RVV_INT8_REQUANT_QUAD_BLOCKS 0
#endif

#ifndef TFLITE_RVV_INT8_REQUANT_UNROLL
#define TFLITE_RVV_INT8_REQUANT_UNROLL 1
#endif

#ifndef TFLITE_RVV_INT8_SKIP_SCRATCH_ZERO
#define TFLITE_RVV_INT8_SKIP_SCRATCH_ZERO 0
#endif

#ifndef TFLITE_RVV_INT8_REUSE_SCRATCH
#define TFLITE_RVV_INT8_REUSE_SCRATCH 0
#endif

#ifndef TFLITE_RVV_INT8_STACK_SCRATCH
#define TFLITE_RVV_INT8_STACK_SCRATCH 0
#endif

#ifndef TFLITE_RVV_INT8_FULL_ACTIVATION_FASTPATH
#define TFLITE_RVV_INT8_FULL_ACTIVATION_FASTPATH 0
#endif

#if defined(__GNUC__)
#define TFLITE_RVV_INT8_P6_TEXT \
  __attribute__((section(".rvv_int8_p6"), noinline))
#else
#define TFLITE_RVV_INT8_P6_TEXT
#endif

namespace tflite {
namespace optimized_ops {
namespace rvv {

#if defined(__riscv_vector)

namespace {

constexpr int kPixelBlock = 7;
constexpr int kPanelChannels = 16;

#if TFLITE_RVV_INT8_SKIP_SCRATCH_ZERO
struct UninitializedScratchDeleter {
  size_t bytes;

  void operator()(int32_t* pointer) const noexcept {
    ::operator delete(pointer, bytes);
  }
};

#if TFLITE_RVV_INT8_REUSE_SCRATCH
class ThreadLocalAccumulatorScratch {
 public:
  ThreadLocalAccumulatorScratch() = default;
  ThreadLocalAccumulatorScratch(const ThreadLocalAccumulatorScratch&) = delete;
  ThreadLocalAccumulatorScratch& operator=(
      const ThreadLocalAccumulatorScratch&) = delete;

  ~ThreadLocalAccumulatorScratch() {
    if (data_ != nullptr) ::operator delete(data_, capacity_bytes_);
  }

  int32_t* Get(size_t required_bytes) {
    if (required_bytes > capacity_bytes_) {
      int32_t* replacement =
          static_cast<int32_t*>(::operator new(required_bytes));
      if (data_ != nullptr) ::operator delete(data_, capacity_bytes_);
      data_ = replacement;
      capacity_bytes_ = required_bytes;
    }
    return data_;
  }

 private:
  int32_t* data_ = nullptr;
  size_t capacity_bytes_ = 0;
};

thread_local ThreadLocalAccumulatorScratch g_accumulator_scratch;
#endif
#endif

struct PointwiseInt8Pixels6Params {
  const int8_t* input;
  const int8_t* packed_weights;
  const int32_t* bias;
  const int32_t* output_multiplier;
  const int* output_shift;
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
  const uint16_t* output_right_shift;
#endif
  int input_depth;
  int output_depth;
  int input_offset;
  int filter_offset;
  int output_offset;
  int activation_min;
  int activation_max;
  int prefetch_distance;
  bool unroll_k2;
  bool all_shifts_negative;
  int8_t* output;
};

TFLITE_RVV_INT8_P6_TEXT void PointwiseInt8Pixels6Accumulate(
    const PointwiseInt8Pixels6Params& params, const int8_t* input,
    int block_pixels, int output_channel_start, int output_channel_end,
    int32_t* accumulators) {
  const int channel_count = output_channel_end - output_channel_start;
  if (block_pixels == kPixelBlock) {
    int channel = output_channel_start;
    while (channel < output_channel_end) {
      const size_t vl = __riscv_vsetvl_e16m2(
          static_cast<size_t>(output_channel_end - channel));
      const int panel_start = channel / kPanelChannels * kPanelChannels;
      const int panel_width =
          std::min(kPanelChannels, params.output_depth - panel_start);
      const int8_t* channel_weights =
          params.packed_weights + panel_start * params.input_depth +
          (channel - panel_start);
      const vint32m4_t initial =
          params.bias ? __riscv_vle32_v_i32m4(params.bias + channel, vl)
                      : __riscv_vmv_v_x_i32m4(0, vl);
      vint32m4_t acc0 = initial;
      vint32m4_t acc1 = initial;
      vint32m4_t acc2 = initial;
      vint32m4_t acc3 = initial;
      vint32m4_t acc4 = initial;
      vint32m4_t acc5 = initial;
      vint32m4_t acc6 = initial;
      auto accumulate_k = [&](int k) {
        if (params.prefetch_distance > 0 &&
            k + params.prefetch_distance < params.input_depth) {
          __builtin_prefetch(
              channel_weights +
                  (k + params.prefetch_distance) * panel_width,
              0, 3);
        }
        vint8m1_t weights8 = __riscv_vle8_v_i8m1(
            channel_weights + k * panel_width, vl);
        vint16m2_t weights16 = __riscv_vsext_vf2_i16m2(weights8, vl);
        if (params.filter_offset != 0) {
          weights16 = __riscv_vadd_vx_i16m2(
              weights16, static_cast<int16_t>(params.filter_offset), vl);
        }
        const int16_t input0 = static_cast<int16_t>(
            static_cast<int>(input[0 * params.input_depth + k]) +
            params.input_offset);
        const int16_t input1 = static_cast<int16_t>(
            static_cast<int>(input[1 * params.input_depth + k]) +
            params.input_offset);
        const int16_t input2 = static_cast<int16_t>(
            static_cast<int>(input[2 * params.input_depth + k]) +
            params.input_offset);
        const int16_t input3 = static_cast<int16_t>(
            static_cast<int>(input[3 * params.input_depth + k]) +
            params.input_offset);
        const int16_t input4 = static_cast<int16_t>(
            static_cast<int>(input[4 * params.input_depth + k]) +
            params.input_offset);
        const int16_t input5 = static_cast<int16_t>(
            static_cast<int>(input[5 * params.input_depth + k]) +
            params.input_offset);
        const int16_t input6 = static_cast<int16_t>(
            static_cast<int>(input[6 * params.input_depth + k]) +
            params.input_offset);
        acc0 = __riscv_vwmacc_vx_i32m4(acc0, input0, weights16, vl);
        acc1 = __riscv_vwmacc_vx_i32m4(acc1, input1, weights16, vl);
        acc2 = __riscv_vwmacc_vx_i32m4(acc2, input2, weights16, vl);
        acc3 = __riscv_vwmacc_vx_i32m4(acc3, input3, weights16, vl);
        acc4 = __riscv_vwmacc_vx_i32m4(acc4, input4, weights16, vl);
        acc5 = __riscv_vwmacc_vx_i32m4(acc5, input5, weights16, vl);
        acc6 = __riscv_vwmacc_vx_i32m4(acc6, input6, weights16, vl);
      };
      int k = 0;
      if (params.unroll_k2) {
        for (; k + 1 < params.input_depth; k += 2) {
          accumulate_k(k);
          accumulate_k(k + 1);
        }
      }
      for (; k < params.input_depth; ++k) accumulate_k(k);
      const int local_channel = channel - output_channel_start;
      __riscv_vse32_v_i32m4(accumulators + 0 * channel_count + local_channel,
                            acc0, vl);
      __riscv_vse32_v_i32m4(accumulators + 1 * channel_count + local_channel,
                            acc1, vl);
      __riscv_vse32_v_i32m4(accumulators + 2 * channel_count + local_channel,
                            acc2, vl);
      __riscv_vse32_v_i32m4(accumulators + 3 * channel_count + local_channel,
                            acc3, vl);
      __riscv_vse32_v_i32m4(accumulators + 4 * channel_count + local_channel,
                            acc4, vl);
      __riscv_vse32_v_i32m4(accumulators + 5 * channel_count + local_channel,
                            acc5, vl);
      __riscv_vse32_v_i32m4(accumulators + 6 * channel_count + local_channel,
                            acc6, vl);
      channel += static_cast<int>(vl);
    }
    return;
  }

  for (int pixel = 0; pixel < block_pixels; ++pixel) {
    int channel = output_channel_start;
    while (channel < output_channel_end) {
      const size_t vl = __riscv_vsetvl_e16m2(
          static_cast<size_t>(output_channel_end - channel));
      const int panel_start = channel / kPanelChannels * kPanelChannels;
      const int panel_width =
          std::min(kPanelChannels, params.output_depth - panel_start);
      const int8_t* channel_weights =
          params.packed_weights + panel_start * params.input_depth +
          (channel - panel_start);
      vint32m4_t acc =
          params.bias ? __riscv_vle32_v_i32m4(params.bias + channel, vl)
                      : __riscv_vmv_v_x_i32m4(0, vl);
      for (int k = 0; k < params.input_depth; ++k) {
        vint8m1_t weights8 = __riscv_vle8_v_i8m1(
            channel_weights + k * panel_width, vl);
        vint16m2_t weights16 = __riscv_vsext_vf2_i16m2(weights8, vl);
        if (params.filter_offset != 0) {
          weights16 = __riscv_vadd_vx_i16m2(
              weights16, static_cast<int16_t>(params.filter_offset), vl);
        }
        const int16_t input_value = static_cast<int16_t>(
            static_cast<int>(input[pixel * params.input_depth + k]) +
            params.input_offset);
        acc = __riscv_vwmacc_vx_i32m4(acc, input_value, weights16, vl);
      }
      __riscv_vse32_v_i32m4(
          accumulators + pixel * channel_count +
              (channel - output_channel_start),
          acc, vl);
      channel += static_cast<int>(vl);
    }
  }
}

TFLITE_RVV_INT8_P6_TEXT void PointwiseInt8Pixels6RangeImpl(
    const PointwiseInt8Pixels6Params& params, int pixel_start, int pixel_end,
    int output_channel_start, int output_channel_end) {
  const int channel_count = output_channel_end - output_channel_start;
  constexpr int kRequantPixelBlock =
      TFLITE_RVV_INT8_REQUANT_QUAD_BLOCKS
          ? 4 * kPixelBlock
          : TFLITE_RVV_INT8_REQUANT_TRIPLE_BLOCKS
          ? 3 * kPixelBlock
          : (TFLITE_RVV_INT8_REQUANT_PAIR_BLOCKS ? 2 * kPixelBlock
                                                 : kPixelBlock);
#if TFLITE_RVV_INT8_SKIP_SCRATCH_ZERO
  // Every element consumed below is first overwritten by
  // PointwiseInt8Pixels6Accumulate.  Avoid value-initializing the temporary:
  // std::vector would emit a full-buffer memset on every task invocation.
  const size_t accumulator_bytes =
      sizeof(int32_t) * kRequantPixelBlock * channel_count;
#if TFLITE_RVV_INT8_STACK_SCRATCH
  constexpr size_t kMaxStackScratchBytes =
      TFLITE_RVV_INT8_REQUANT_QUAD_BLOCKS ? 36 * 1024 : 32 * 1024;
  std::unique_ptr<int32_t, UninitializedScratchDeleter> heap_accumulators(
      nullptr, UninitializedScratchDeleter{0});
  int32_t* accumulators;
  if (accumulator_bytes <= kMaxStackScratchBytes) {
    accumulators =
        static_cast<int32_t*>(__builtin_alloca(accumulator_bytes));
  } else {
    heap_accumulators =
        std::unique_ptr<int32_t, UninitializedScratchDeleter>(
            static_cast<int32_t*>(::operator new(accumulator_bytes)),
            UninitializedScratchDeleter{accumulator_bytes});
    accumulators = heap_accumulators.get();
  }
#define TFLITE_RVV_INT8_ACCUMULATOR_DATA() accumulators
#elif TFLITE_RVV_INT8_REUSE_SCRATCH
  int32_t* accumulators = g_accumulator_scratch.Get(accumulator_bytes);
#define TFLITE_RVV_INT8_ACCUMULATOR_DATA() accumulators
#else
  std::unique_ptr<int32_t, UninitializedScratchDeleter> accumulators(
      static_cast<int32_t*>(::operator new(accumulator_bytes)),
      UninitializedScratchDeleter{accumulator_bytes});
#define TFLITE_RVV_INT8_ACCUMULATOR_DATA() accumulators.get()
#endif
#else
  std::vector<int32_t> accumulators(kRequantPixelBlock * channel_count);
#define TFLITE_RVV_INT8_ACCUMULATOR_DATA() accumulators.data()
#endif
#if !TFLITE_SINGLE_ROUNDING
  const unsigned long previous_rounding_mode = SetRvvRoundToNearestUp();
#endif
  for (int pixel = pixel_start; pixel < pixel_end;
       pixel += kRequantPixelBlock) {
    int block_pixels = std::min(kPixelBlock, pixel_end - pixel);
    PointwiseInt8Pixels6Accumulate(
        params, params.input + pixel * params.input_depth, block_pixels,
        output_channel_start, output_channel_end,
        TFLITE_RVV_INT8_ACCUMULATOR_DATA());
#if TFLITE_RVV_INT8_REQUANT_PAIR_BLOCKS
    const int second_block_pixels =
        std::min(kPixelBlock, pixel_end - pixel - block_pixels);
    if (second_block_pixels > 0) {
      PointwiseInt8Pixels6Accumulate(
          params,
          params.input + (pixel + block_pixels) * params.input_depth,
          second_block_pixels, output_channel_start, output_channel_end,
          TFLITE_RVV_INT8_ACCUMULATOR_DATA() +
              block_pixels * channel_count);
      block_pixels += second_block_pixels;
    }
#endif
#if TFLITE_RVV_INT8_REQUANT_TRIPLE_BLOCKS
    const int third_block_pixels =
        std::min(kPixelBlock, pixel_end - pixel - block_pixels);
    if (third_block_pixels > 0) {
      PointwiseInt8Pixels6Accumulate(
          params,
          params.input + (pixel + block_pixels) * params.input_depth,
          third_block_pixels, output_channel_start, output_channel_end,
          TFLITE_RVV_INT8_ACCUMULATOR_DATA() +
              block_pixels * channel_count);
      block_pixels += third_block_pixels;
    }
#endif
#if TFLITE_RVV_INT8_REQUANT_QUAD_BLOCKS
    const int fourth_block_pixels =
        std::min(kPixelBlock, pixel_end - pixel - block_pixels);
    if (fourth_block_pixels > 0) {
      PointwiseInt8Pixels6Accumulate(
          params,
          params.input + (pixel + block_pixels) * params.input_depth,
          fourth_block_pixels, output_channel_start, output_channel_end,
          TFLITE_RVV_INT8_ACCUMULATOR_DATA() +
              block_pixels * channel_count);
      block_pixels += fourth_block_pixels;
    }
#endif
#if !TFLITE_SINGLE_ROUNDING
    if (params.all_shifts_negative) {
      int local_channel = 0;
      while (local_channel < channel_count) {
        const size_t vl = __riscv_vsetvl_e8m1(channel_count - local_channel);
        const int global_channel = output_channel_start + local_channel;
        const vint32m4_t multipliers = __riscv_vle32_v_i32m4(
            params.output_multiplier + global_channel, vl);
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT && \
    TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS
        const vuint16m2_t right_shift_u16 = __riscv_vle16_v_u16m2(
            params.output_right_shift + global_channel, vl);
#else
        const vint32m4_t lane_shift = __riscv_vle32_v_i32m4(
            reinterpret_cast<const int32_t*>(params.output_shift) +
                global_channel,
            vl);
        const vint32m4_t right_shift =
            __riscv_vrsub_vx_i32m4(lane_shift, 0, vl);
        const vuint32m4_t right_shift_u =
            __riscv_vreinterpret_v_i32m4_u32m4(right_shift);
        const vuint16m2_t right_shift_u16 =
            __riscv_vnclipu_wx_u16m2(right_shift_u, 0, vl);
#endif
#if !TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS
        const vint32m4_t ones = __riscv_vmv_v_x_i32m4(1, vl);
        vint32m4_t remainder_mask =
            __riscv_vsll_vv_i32m4(ones, right_shift_u, vl);
        remainder_mask =
            __riscv_vsub_vx_i32m4(remainder_mask, 1, vl);
        const vint32m4_t half_shift =
            __riscv_vsub_vx_i32m4(right_shift, 1, vl);
        const vuint32m4_t half_shift_u =
            __riscv_vreinterpret_v_i32m4_u32m4(half_shift);
        const vint32m4_t halfway =
            __riscv_vsll_vv_i32m4(ones, half_shift_u, vl);
#endif

#if TFLITE_RVV_INT8_REQUANT_UNROLL == 2
#pragma GCC unroll 2
#elif TFLITE_RVV_INT8_REQUANT_UNROLL == 4
#pragma GCC unroll 4
#endif
        for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
          vint32m4_t values = __riscv_vle32_v_i32m4(
              TFLITE_RVV_INT8_ACCUMULATOR_DATA() +
                  block_pixel * channel_count +
                  local_channel,
              vl);
          values = __riscv_vsmul_vv_i32m4(values, multipliers, vl);
#if TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS
          // With RNU, saturating (x - 1) on negative lanes before a real
          // right shift is exactly the old negative-half correction.  Doing
          // it before narrowing also removes the remainder/halfway vectors.
          const vbool8_t negative =
              __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
          values = __riscv_vssub_vx_i32m4_m(negative, values, 1, vl);
          vint16m2_t half =
              __riscv_vnclip_wv_i16m2(values, right_shift_u16, vl);
#else
          const vint32m4_t remainder =
              __riscv_vand_vv_i32m4(values, remainder_mask, vl);
          const vbool8_t negative =
              __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
          const vbool8_t exact_half =
              __riscv_vmseq_vv_i32m4_b8(remainder, halfway, vl);
          const vbool8_t correct =
              __riscv_vmand_mm_b8(negative, exact_half, vl);
          vint16m2_t half =
              __riscv_vnclip_wv_i16m2(values, right_shift_u16, vl);
          // Saturation before the int8 activation clamp is exact: output_offset
          // is itself int8-sized, so a true shifted value outside int16 cannot
          // return to the int8 activation interval.  Saturating arithmetic also
          // prevents the negative-half correction from wrapping at INT16_MIN.
          half = __riscv_vssub_vx_i16m2_m(correct, half, 1, vl);
#endif
          half = __riscv_vsadd_vx_i16m2(
              half, static_cast<int16_t>(params.output_offset), vl);
#if !TFLITE_RVV_INT8_FULL_ACTIVATION_FASTPATH
          half = __riscv_vmax_vx_i16m2(
              half, static_cast<int16_t>(params.activation_min), vl);
          half = __riscv_vmin_vx_i16m2(
              half, static_cast<int16_t>(params.activation_max), vl);
#endif
          const vint8m1_t narrow =
              __riscv_vnclip_wx_i8m1(half, 0, vl);
          __riscv_vse8_v_i8m1(
              params.output + (pixel + block_pixel) * params.output_depth +
                  global_channel,
              narrow, vl);
        }
        local_channel += static_cast<int>(vl);
      }
      continue;
    }

    int local_channel = 0;
    while (local_channel < channel_count) {
      const size_t vl = __riscv_vsetvl_e8m1(channel_count - local_channel);
      const int global_channel = output_channel_start + local_channel;
      const vint32m4_t multipliers = __riscv_vle32_v_i32m4(
          params.output_multiplier + global_channel, vl);
      const vint32m4_t lane_shift = __riscv_vle32_v_i32m4(
          reinterpret_cast<const int32_t*>(params.output_shift) +
              global_channel,
          vl);
      const vint32m4_t left_shift =
          __riscv_vmax_vx_i32m4(lane_shift, 0, vl);
      const vuint32m4_t left_shift_u =
          __riscv_vreinterpret_v_i32m4_u32m4(left_shift);
      vint32m4_t right_shift =
          __riscv_vrsub_vx_i32m4(lane_shift, 0, vl);
      right_shift = __riscv_vmax_vx_i32m4(right_shift, 0, vl);
      const vuint32m4_t right_shift_u =
          __riscv_vreinterpret_v_i32m4_u32m4(right_shift);
#if TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS
      const vbool8_t has_right_shift =
          __riscv_vmsgt_vx_i32m4_b8(right_shift, 0, vl);
#else
      const vint32m4_t ones = __riscv_vmv_v_x_i32m4(1, vl);
      vint32m4_t remainder_mask =
          __riscv_vsll_vv_i32m4(ones, right_shift_u, vl);
      remainder_mask =
          __riscv_vsub_vx_i32m4(remainder_mask, 1, vl);
      vint32m4_t half_shift =
          __riscv_vsub_vx_i32m4(right_shift, 1, vl);
      half_shift = __riscv_vmax_vx_i32m4(half_shift, 0, vl);
      const vuint32m4_t half_shift_u =
          __riscv_vreinterpret_v_i32m4_u32m4(half_shift);
      const vint32m4_t halfway =
          __riscv_vsll_vv_i32m4(ones, half_shift_u, vl);
      const vbool8_t has_right_shift =
          __riscv_vmsgt_vx_i32m4_b8(right_shift, 0, vl);
#endif

      for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
        vint32m4_t values = __riscv_vle32_v_i32m4(
            TFLITE_RVV_INT8_ACCUMULATOR_DATA() +
                block_pixel * channel_count + local_channel,
            vl);
        values = __riscv_vsll_vv_i32m4(values, left_shift_u, vl);
        values = __riscv_vsmul_vv_i32m4(values, multipliers, vl);
#if TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS
        // Mixed shifts require the additional predicate: lanes with a zero
        // or left shift must not receive the negative pre-bias.
        const vbool8_t negative =
            __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
        const vbool8_t adjust =
            __riscv_vmand_mm_b8(negative, has_right_shift, vl);
        values = __riscv_vssub_vx_i32m4_m(adjust, values, 1, vl);
        values = __riscv_vssra_vv_i32m4(values, right_shift_u, vl);
#else
        const vint32m4_t remainder =
            __riscv_vand_vv_i32m4(values, remainder_mask, vl);
        const vbool8_t negative =
            __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
        const vbool8_t exact_half =
            __riscv_vmseq_vv_i32m4_b8(remainder, halfway, vl);
        vbool8_t correct =
            __riscv_vmand_mm_b8(negative, exact_half, vl);
        correct =
            __riscv_vmand_mm_b8(correct, has_right_shift, vl);
        values = __riscv_vssra_vv_i32m4(values, right_shift_u, vl);
        values = __riscv_vsub_vx_i32m4_m(correct, values, 1, vl);
#endif
        values =
            __riscv_vadd_vx_i32m4(values, params.output_offset, vl);
#if !TFLITE_RVV_INT8_FULL_ACTIVATION_FASTPATH
        values =
            __riscv_vmax_vx_i32m4(values, params.activation_min, vl);
        values =
            __riscv_vmin_vx_i32m4(values, params.activation_max, vl);
#endif
        const vint16m2_t half =
            __riscv_vnclip_wx_i16m2(values, 0, vl);
        const vint8m1_t narrow =
            __riscv_vnclip_wx_i8m1(half, 0, vl);
        __riscv_vse8_v_i8m1(
            params.output + (pixel + block_pixel) * params.output_depth +
                global_channel,
            narrow, vl);
      }
      local_channel += static_cast<int>(vl);
    }
#else
    for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
      for (int local_channel = 0; local_channel < channel_count;
           ++local_channel) {
        const int channel = output_channel_start + local_channel;
        int32_t value = MultiplyByQuantizedMultiplierExact(
            TFLITE_RVV_INT8_ACCUMULATOR_DATA()
                [block_pixel * channel_count + local_channel],
            params.output_multiplier[channel], params.output_shift[channel]);
        value = std::max(value + params.output_offset,
                         params.activation_min);
        value = std::min(value, params.activation_max);
        params.output[(pixel + block_pixel) * params.output_depth + channel] =
            static_cast<int8_t>(value);
      }
    }
#endif
  }
#if !TFLITE_SINGLE_ROUNDING
  RestoreRvvRoundingMode(previous_rounding_mode);
#endif
#undef TFLITE_RVV_INT8_ACCUMULATOR_DATA
}

}  // namespace

TFLITE_RVV_INT8_P6_TEXT void PointwiseConvInt8Pixels6RangeC906(
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    const int32_t* output_multiplier, const int* output_shift,
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
    const uint16_t* output_right_shift,
#endif
    int pixel_start,
    int pixel_end, int input_depth, int output_depth,
    int output_channel_start, int output_channel_end, int input_offset,
    int output_offset, int activation_min, int activation_max,
    int8_t* output) {
  static const int prefetch_distance = [] {
    const int configured =
        ReadRuntimeInt("TFLITE_RVV_POINTWISE_INT8_PREFETCH", -1);
    return configured >= 0 && configured <= 64 ? configured : 4;
  }();
  static const bool unroll_k2 =
      ReadRuntimeInt("TFLITE_RVV_POINTWISE_K_UNROLL", -1) != 1;
  const PointwiseInt8Pixels6Params params{
      input, packed_weights, bias, output_multiplier, output_shift,
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
      output_right_shift,
#endif
      input_depth, output_depth, input_offset, /*filter_offset=*/0,
      output_offset, activation_min, activation_max, prefetch_distance,
      unroll_k2,
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
      output_right_shift != nullptr,
#else
      std::all_of(output_shift + output_channel_start,
                  output_shift + output_channel_end,
                  [](int shift) { return shift < 0; }),
#endif
      output};
  PointwiseInt8Pixels6RangeImpl(params, pixel_start, pixel_end,
                                output_channel_start, output_channel_end);
}

#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#undef TFLITE_RVV_INT8_P6_TEXT
