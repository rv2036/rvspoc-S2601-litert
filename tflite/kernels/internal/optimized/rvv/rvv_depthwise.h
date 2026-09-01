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
#ifndef TFLITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_DEPTHWISE_H_
#define TFLITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_DEPTHWISE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#if !defined(TFLITE_RVV_STANDALONE)
#include "tflite/kernels/cpu_backend_threadpool.h"
#include "tflite/kernels/internal/common.h"
#endif
#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"

#if TFLITE_SINGLE_ROUNDING && TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT
// The fused path implements the double-rounding reference contract.  Keep a
// build that explicitly selects single rounding on the inherited scratch path.
#undef TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT
#define TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT 0
#endif
#line 29
namespace tflite {
namespace optimized_ops {
namespace rvv {

#if defined(__GNUC__) && TFLITE_RVV_DEPTHWISE_INSTRUCTION_SCAN
#define TFLITE_RVV_DEPTHWISE_SCAN_NOINLINE __attribute__((noinline))
#else
#define TFLITE_RVV_DEPTHWISE_SCAN_NOINLINE
#endif

struct Depthwise3x3Params {
  int input_height;
  int input_width;
  int channels;
  int output_height;
  int output_width;
  int stride_height;
  int stride_width;
  int pad_height;
  int pad_width;
  int filter_height = 3;
  int filter_width = 3;
};

#if TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5 && defined(__riscv_vector)
// Compute four adjacent float outputs of a 5x5 stride-1 depthwise filter while
// rolling one shared input window forward.  A four-output row spans eight input
// columns, so the generic tiled schedule reloads every interior column up to
// five times.  Four LMUL=4 accumulators plus four live LMUL=4 inputs and one
// filter vector would need nine register groups, one more than the eight the
// 32-register file provides, so this path drops to LMUL=2.  On a VLEN=128 core
// the narrower groups cost no extra multiply-accumulate cycles while cutting
// input load traffic from 5C to 2C elements per output pixel and filter row.
//
// The accumulation order is identical to the generic path (bias, then filter_y
// ascending, then filter_x ascending), so both produce bit-identical floats.
//
// kExactEdges additionally covers blocks whose eight-column span runs past a
// SAME-padding boundary.  Out-of-range columns are neither loaded nor
// accumulated: substituting a zero vector would be cheaper to schedule but is
// not bit-exact, because fma(0, w, -0.0) yields +0.0 while the generic path
// leaves the accumulator at -0.0.  The column validity flags are block
// invariants, so the guards hoist out of the channel and filter_y loops.
template <bool kExactEdges>
TFLITE_RVV_DEPTHWISE_SCAN_NOINLINE inline void DepthwiseConvF32Sliding5x5Block(
    const Depthwise3x3Params& params, const float* input, const float* filter,
    const float* bias, float activation_min, float activation_max, int out_y,
    int out_x, int input_y_origin, int block_input_x, float* output) {
  bool column_valid[8];
  if constexpr (kExactEdges) {
    for (int column = 0; column < 8; ++column) {
      const int in_x = block_input_x + column;
      column_valid[column] = in_x >= 0 && in_x < params.input_width;
    }
  } else {
    for (int column = 0; column < 8; ++column) column_valid[column] = true;
  }
  int channel = 0;
  while (channel < params.channels) {
    const size_t vl =
        __riscv_vsetvl_e32m2(static_cast<size_t>(params.channels - channel));
    const vfloat32m2_t initial =
        bias ? __riscv_vle32_v_f32m2(bias + channel, vl)
             : __riscv_vfmv_v_f_f32m2(0.0f, vl);
    vfloat32m2_t acc0 = initial;
    vfloat32m2_t acc1 = initial;
    vfloat32m2_t acc2 = initial;
    vfloat32m2_t acc3 = initial;
    for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
      const int in_y = input_y_origin + filter_y;
      if (in_y < 0 || in_y >= params.input_height) continue;
      const float* input_row =
          input +
          (in_y * params.input_width + block_input_x) * params.channels +
          channel;
      const float* filter_row =
          filter + filter_y * params.filter_width * params.channels + channel;
      const vfloat32m2_t unused = __riscv_vfmv_v_f_f32m2(0.0f, vl);
      auto load_input = [&](int x) {
        if constexpr (kExactEdges) {
          if (!column_valid[x]) return unused;
        }
        return __riscv_vle32_v_f32m2(input_row + x * params.channels, vl);
      };
      vfloat32m2_t input0 = load_input(0);
      vfloat32m2_t input1 = load_input(1);
      vfloat32m2_t input2 = load_input(2);
      vfloat32m2_t input3 = load_input(3);
      auto accumulate = [&](int filter_x) {
        const vfloat32m2_t filter_values =
            __riscv_vle32_v_f32m2(filter_row + filter_x * params.channels, vl);
        // Output pixel p consumes input column p + filter_x of the block span.
        if (!kExactEdges || column_valid[filter_x]) {
          acc0 = __riscv_vfmacc_vv_f32m2(acc0, input0, filter_values, vl);
        }
        if (!kExactEdges || column_valid[filter_x + 1]) {
          acc1 = __riscv_vfmacc_vv_f32m2(acc1, input1, filter_values, vl);
        }
        if (!kExactEdges || column_valid[filter_x + 2]) {
          acc2 = __riscv_vfmacc_vv_f32m2(acc2, input2, filter_values, vl);
        }
        if (!kExactEdges || column_valid[filter_x + 3]) {
          acc3 = __riscv_vfmacc_vv_f32m2(acc3, input3, filter_values, vl);
        }
      };
      auto roll = [&](int next_x) {
        input0 = input1;
        input1 = input2;
        input2 = input3;
        input3 = load_input(next_x);
      };
      accumulate(0);
      roll(4);
      accumulate(1);
      roll(5);
      accumulate(2);
      roll(6);
      accumulate(3);
      roll(7);
      accumulate(4);
    }
    float* output_ptr =
        output + (out_y * params.output_width + out_x) * params.channels +
        channel;
    auto store = [&](vfloat32m2_t acc, int pixel) {
      acc = __riscv_vfmax_vf_f32m2(acc, activation_min, vl);
      acc = __riscv_vfmin_vf_f32m2(acc, activation_max, vl);
      __riscv_vse32_v_f32m2(output_ptr + pixel * params.channels, acc, vl);
    };
    store(acc0, 0);
    store(acc1, 1);
    store(acc2, 2);
    store(acc3, 3);
    channel += static_cast<int>(vl);
  }
}
#endif  // TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5 && defined(__riscv_vector)

TFLITE_RVV_DEPTHWISE_SCAN_NOINLINE inline void DepthwiseConv3x3F32Rows(
    const Depthwise3x3Params& params, const float* input, const float* filter,
    const float* bias, float activation_min, float activation_max,
    int output_y_start, int output_y_end, float* output) {
#if defined(__riscv_vector)
  static const int requested_x_tile =
      ReadRuntimeInt("TFLITE_RVV_DEPTHWISE_X_TILE", -1);
  const int x_tile = requested_x_tile == 1
                         ? 1
                         : requested_x_tile == 2
                               ? 2
                               : requested_x_tile >= 4
                                     ? 4
                                     : (params.filter_height == 5 &&
                                                params.filter_width == 5
                                            ? 4
                                            : 1);
#if TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5
  // Read locally rather than through RuntimeConfig: the shared struct is used
  // by every kernel translation unit, so adding a field there would perturb
  // unrelated code even when this path is compiled out.
  static const bool sliding_5x5_enabled =
      ReadRuntimeInt("TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5",
                     VectorLengthBytes() == 16 ? 1 : 0) != 0;
#if TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5_EDGES
  static const bool edges_enabled =
      ReadRuntimeInt("TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5_EDGES",
                     VectorLengthBytes() == 16 ? 1 : 0) != 0;
#endif
#endif
  if (x_tile == 1) {
    for (int out_y = output_y_start; out_y < output_y_end; ++out_y) {
      const int input_y_origin =
          out_y * params.stride_height - params.pad_height;
      for (int out_x = 0; out_x < params.output_width; ++out_x) {
        const int input_x_origin =
            out_x * params.stride_width - params.pad_width;
        int channel = 0;
        while (channel < params.channels) {
          const size_t vl = __riscv_vsetvl_e32m4(
              static_cast<size_t>(params.channels - channel));
          vfloat32m4_t acc =
              bias ? __riscv_vle32_v_f32m4(bias + channel, vl)
                   : __riscv_vfmv_v_f_f32m4(0.0f, vl);
          // Both pointers advance by exactly `channels` per filter_x, so the
          // index form recomputes -- inside the innermost loop -- a product
          // that is just an increment.  GCC emitted three integer multiplies
          // and eight more address instructions for every single MAC here;
          // multiplies are multi-cycle on the C906.  Hoisting the row bases
          // and the horizontal bounds leaves the loop with two loads, one
          // fused multiply-add, and two pointer bumps.  Same loads in the same
          // order, so results are bit-identical.
          const int filter_x_begin = std::max(0, -input_x_origin);
          const int filter_x_end =
              std::min(params.filter_width,
                       params.input_width - input_x_origin);
          for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
            const int in_y = input_y_origin + filter_y;
            if (in_y < 0 || in_y >= params.input_height) continue;
            const float* input_ptr =
                input +
                (in_y * params.input_width + input_x_origin + filter_x_begin) *
                    params.channels +
                channel;
            const float* filter_ptr =
                filter +
                (filter_y * params.filter_width + filter_x_begin) *
                    params.channels +
                channel;
            for (int filter_x = filter_x_begin; filter_x < filter_x_end;
                 ++filter_x) {
              acc = __riscv_vfmacc_vv_f32m4(
                  acc, __riscv_vle32_v_f32m4(input_ptr, vl),
                  __riscv_vle32_v_f32m4(filter_ptr, vl), vl);
              input_ptr += params.channels;
              filter_ptr += params.channels;
            }
          }
          acc = __riscv_vfmax_vf_f32m4(acc, activation_min, vl);
          acc = __riscv_vfmin_vf_f32m4(acc, activation_max, vl);
          __riscv_vse32_v_f32m4(
              output + (out_y * params.output_width + out_x) *
                           params.channels +
                  channel,
              acc, vl);
          channel += static_cast<int>(vl);
        }
      }
    }
    return;
  }
#else
  const int x_tile = 1;
#endif
  for (int out_y = output_y_start; out_y < output_y_end; ++out_y) {
    const int input_y_origin = out_y * params.stride_height - params.pad_height;
    for (int out_x = 0; out_x < params.output_width; out_x += x_tile) {
      const int block_pixels = std::min(x_tile, params.output_width - out_x);
      int channel = 0;
#if defined(__riscv_vector)
#if TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5
      if (sliding_5x5_enabled && block_pixels == 4 &&
          params.filter_width == 5 && params.filter_height == 5 &&
          params.stride_width == 1) {
        const int block_input_x = out_x - params.pad_width;
        if (block_input_x >= 0 && block_input_x + 7 < params.input_width) {
          // Fully interior block: no column guards at all.
          DepthwiseConvF32Sliding5x5Block<false>(
              params, input, filter, bias, activation_min, activation_max,
              out_y, out_x, input_y_origin, block_input_x, output);
          continue;
        }
#if TFLITE_RVV_F32_DEPTHWISE_SLIDING_5X5_EDGES
        // Padding and tail blocks still share one rolling window; the guards
        // are block invariants, so only genuinely present columns are loaded
        // and only in-range products are accumulated.
        if (edges_enabled && block_input_x + 7 >= 0 &&
            block_input_x < params.input_width) {
          DepthwiseConvF32Sliding5x5Block<true>(
              params, input, filter, bias, activation_min, activation_max,
              out_y, out_x, input_y_origin, block_input_x, output);
          continue;
        }
#endif
      }
#endif
      while (channel < params.channels) {
        const size_t vl = __riscv_vsetvl_e32m4(
            static_cast<size_t>(params.channels - channel));
        const vfloat32m4_t initial =
            bias ? __riscv_vle32_v_f32m4(bias + channel, vl)
                 : __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t acc0 = initial;
        vfloat32m4_t acc1 = initial;
        vfloat32m4_t acc2 = initial;
        vfloat32m4_t acc3 = initial;
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int in_y = input_y_origin + filter_y;
          if (in_y < 0 || in_y >= params.input_height) continue;
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            const float* filter_ptr =
                filter +
                (filter_y * params.filter_width + filter_x) * params.channels +
                channel;
            const vfloat32m4_t filter_values =
                __riscv_vle32_v_f32m4(filter_ptr, vl);
            const int in_x0 =
                out_x * params.stride_width - params.pad_width + filter_x;
            if (in_x0 >= 0 && in_x0 < params.input_width) {
              const float* input_ptr0 =
                  input + (in_y * params.input_width + in_x0) *
                              params.channels +
                  channel;
              acc0 = __riscv_vfmacc_vv_f32m4(
                  acc0, __riscv_vle32_v_f32m4(input_ptr0, vl), filter_values,
                  vl);
            }
            const int in_x1 = in_x0 + params.stride_width;
            if (block_pixels > 1 && in_x1 >= 0 && in_x1 < params.input_width) {
              const float* input_ptr1 =
                  input + (in_y * params.input_width + in_x1) *
                              params.channels +
                  channel;
              acc1 = __riscv_vfmacc_vv_f32m4(
                  acc1, __riscv_vle32_v_f32m4(input_ptr1, vl), filter_values,
                  vl);
            }
            const int in_x2 = in_x1 + params.stride_width;
            if (block_pixels > 2 && in_x2 >= 0 && in_x2 < params.input_width) {
              const float* input_ptr2 =
                  input + (in_y * params.input_width + in_x2) *
                              params.channels +
                  channel;
              acc2 = __riscv_vfmacc_vv_f32m4(
                  acc2, __riscv_vle32_v_f32m4(input_ptr2, vl), filter_values,
                  vl);
            }
            const int in_x3 = in_x2 + params.stride_width;
            if (block_pixels > 3 && in_x3 >= 0 && in_x3 < params.input_width) {
              const float* input_ptr3 =
                  input + (in_y * params.input_width + in_x3) *
                              params.channels +
                  channel;
              acc3 = __riscv_vfmacc_vv_f32m4(
                  acc3, __riscv_vle32_v_f32m4(input_ptr3, vl), filter_values,
                  vl);
            }
          }
        }
        acc0 = __riscv_vfmax_vf_f32m4(acc0, activation_min, vl);
        acc0 = __riscv_vfmin_vf_f32m4(acc0, activation_max, vl);
        __riscv_vse32_v_f32m4(
            output + (out_y * params.output_width + out_x) * params.channels +
                channel,
            acc0, vl);
        if (block_pixels > 1) {
          acc1 = __riscv_vfmax_vf_f32m4(acc1, activation_min, vl);
          acc1 = __riscv_vfmin_vf_f32m4(acc1, activation_max, vl);
          __riscv_vse32_v_f32m4(
              output + (out_y * params.output_width + out_x + 1) *
                           params.channels +
                  channel,
              acc1, vl);
        }
        if (block_pixels > 2) {
          acc2 = __riscv_vfmax_vf_f32m4(acc2, activation_min, vl);
          acc2 = __riscv_vfmin_vf_f32m4(acc2, activation_max, vl);
          __riscv_vse32_v_f32m4(
              output + (out_y * params.output_width + out_x + 2) *
                           params.channels +
                  channel,
              acc2, vl);
        }
        if (block_pixels > 3) {
          acc3 = __riscv_vfmax_vf_f32m4(acc3, activation_min, vl);
          acc3 = __riscv_vfmin_vf_f32m4(acc3, activation_max, vl);
          __riscv_vse32_v_f32m4(
              output + (out_y * params.output_width + out_x + 3) *
                           params.channels +
                  channel,
              acc3, vl);
        }
        channel += static_cast<int>(vl);
      }
#else
      const int input_x_origin =
          out_x * params.stride_width - params.pad_width;
      for (; channel < params.channels; ++channel) {
        float acc = bias ? bias[channel] : 0.0f;
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int in_y = input_y_origin + filter_y;
          if (in_y < 0 || in_y >= params.input_height) continue;
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            const int in_x = input_x_origin + filter_x;
            if (in_x < 0 || in_x >= params.input_width) continue;
            acc += input[(in_y * params.input_width + in_x) * params.channels +
                         channel] *
                   filter[(filter_y * params.filter_width + filter_x) *
                              params.channels +
                          channel];
          }
        }
        output[(out_y * params.output_width + out_x) * params.channels +
               channel] =
            std::min(std::max(acc, activation_min), activation_max);
      }
#endif
    }
  }
}

inline void DepthwiseConv3x3F32(const Depthwise3x3Params& params,
                                const float* input, const float* filter,
                                const float* bias, float activation_min,
                                float activation_max, float* output) {
  DepthwiseConv3x3F32Rows(params, input, filter, bias, activation_min,
                          activation_max, 0, params.output_height, output);
}

#if !defined(TFLITE_RVV_STANDALONE)
class DepthwiseConv3x3F32Task : public cpu_backend_threadpool::Task {
 public:
  DepthwiseConv3x3F32Task(const Depthwise3x3Params& params, const float* input,
                          const float* filter, const float* bias,
                          float activation_min, float activation_max,
                          int output_y_start, int output_y_end, float* output)
      : params_(params),
        input_(input),
        filter_(filter),
        bias_(bias),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_y_start_(output_y_start),
        output_y_end_(output_y_end),
        output_(output) {}

  void Run() override {
    DepthwiseConv3x3F32Rows(params_, input_, filter_, bias_, activation_min_,
                            activation_max_, output_y_start_, output_y_end_,
                            output_);
  }

 private:
  const Depthwise3x3Params& params_;
  const float* input_;
  const float* filter_;
  const float* bias_;
  float activation_min_;
  float activation_max_;
  int output_y_start_;
  int output_y_end_;
  float* output_;
};

inline void DepthwiseConv3x3F32Threaded(
    const Depthwise3x3Params& params, const float* input, const float* filter,
    const float* bias, float activation_min, float activation_max,
    float* output, CpuBackendContext* cpu_backend_context) {
  const int thread_count =
      std::min(std::max(1, cpu_backend_context->max_num_threads()),
               params.output_height);
  if (thread_count <= 1) {
    DepthwiseConv3x3F32(params, input, filter, bias, activation_min,
                        activation_max, output);
    return;
  }

  std::vector<DepthwiseConv3x3F32Task> tasks;
  tasks.reserve(thread_count);
  int output_y_start = 0;
  for (int task = 0; task < thread_count; ++task) {
    const int output_y_end =
        output_y_start +
        (params.output_height - output_y_start) / (thread_count - task);
    tasks.emplace_back(params, input, filter, bias, activation_min,
                       activation_max, output_y_start, output_y_end, output);
    output_y_start = output_y_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
}

// Optional out-of-line compiler-scheduled copies used by the A210 shape
// dispatcher.
void DepthwiseConv3x3F32ThreadedSifive7(
    const Depthwise3x3Params& params, const float* input, const float* filter,
    const float* bias, float activation_min, float activation_max,
    float* output, CpuBackendContext* cpu_backend_context);
void DepthwiseConv3x3F32ThreadedSifive7Fallback(
    const Depthwise3x3Params& params, const float* input, const float* filter,
    const float* bias, float activation_min, float activation_max,
    float* output, CpuBackendContext* cpu_backend_context);
#endif

inline void DepthwiseConv3x3Int8ToInt32(const Depthwise3x3Params& params,
                                        const int8_t* input,
                                        const int8_t* filter,
                                        const int32_t* bias, int input_offset,
                                        int filter_offset, int32_t* output) {
  for (int out_y = 0; out_y < params.output_height; ++out_y) {
    const int input_y_origin = out_y * params.stride_height - params.pad_height;
    for (int out_x = 0; out_x < params.output_width; ++out_x) {
      const int input_x_origin = out_x * params.stride_width - params.pad_width;
      int channel = 0;
#if defined(__riscv_vector)
      while (channel < params.channels) {
        const size_t vl = __riscv_vsetvl_e16m2(
            static_cast<size_t>(params.channels - channel));
        vint32m4_t acc = bias ? __riscv_vle32_v_i32m4(bias + channel, vl)
                              : __riscv_vmv_v_x_i32m4(0, vl);
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int in_y = input_y_origin + filter_y;
          if (in_y < 0 || in_y >= params.input_height) continue;
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            const int in_x = input_x_origin + filter_x;
            if (in_x < 0 || in_x >= params.input_width) continue;
            const int8_t* input_ptr =
                input + (in_y * params.input_width + in_x) * params.channels +
                channel;
            const int8_t* filter_ptr =
                filter +
                (filter_y * params.filter_width + filter_x) * params.channels +
                channel;
            const vint8m1_t input8 = __riscv_vle8_v_i8m1(input_ptr, vl);
            const vint8m1_t filter8 = __riscv_vle8_v_i8m1(filter_ptr, vl);
            vint16m2_t input16 = __riscv_vsext_vf2_i16m2(input8, vl);
            vint16m2_t filter16 = __riscv_vsext_vf2_i16m2(filter8, vl);
            if (input_offset != 0) {
              input16 = __riscv_vadd_vx_i16m2(
                  input16, static_cast<int16_t>(input_offset), vl);
            }
            if (filter_offset != 0) {
              filter16 = __riscv_vadd_vx_i16m2(
                  filter16, static_cast<int16_t>(filter_offset), vl);
            }
            acc = __riscv_vwmacc_vv_i32m4(acc, input16, filter16, vl);
          }
        }
        int32_t* output_ptr =
            output + (out_y * params.output_width + out_x) * params.channels +
            channel;
        __riscv_vse32_v_i32m4(output_ptr, acc, vl);
        channel += static_cast<int>(vl);
      }
#else
      for (; channel < params.channels; ++channel) {
        int32_t acc = bias ? bias[channel] : 0;
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int in_y = input_y_origin + filter_y;
          if (in_y < 0 || in_y >= params.input_height) continue;
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            const int in_x = input_x_origin + filter_x;
            if (in_x < 0 || in_x >= params.input_width) continue;
            const int input_value =
                input[(in_y * params.input_width + in_x) * params.channels +
                      channel] +
                input_offset;
            const int filter_value =
                filter[(filter_y * params.filter_width + filter_x) *
                           params.channels +
                       channel] +
                filter_offset;
            acc += input_value * filter_value;
          }
        }
        output[(out_y * params.output_width + out_x) * params.channels +
               channel] = acc;
      }
#endif
    }
  }
}

#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_WIDTH7
#if TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_TAIL2
#if TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_EDGES_EXACT
template <bool kSliding5x5, bool kWidth7Specialized,
          bool kSamePadTail2Specialized,
          bool kSamePadEdgesExactSpecialized>
#else
template <bool kSliding5x5, bool kWidth7Specialized,
          bool kSamePadTail2Specialized>
#endif
#else
template <bool kSliding5x5, bool kWidth7Specialized>
#endif
#else
template <bool kSliding5x5>
#endif
#endif
TFLITE_RVV_DEPTHWISE_SCAN_NOINLINE inline void
DepthwiseConvInt8PixelBlockedRows(
    const Depthwise3x3Params& params, const int8_t* input,
    const int8_t* filter, const int32_t* bias, int input_offset,
    const int32_t* output_multiplier, const int* output_shift,
    int output_offset, int activation_min, int activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
    const uint16_t* output_right_shift,
#endif
    int output_y_start, int output_y_end, int x_tile, int8_t* output) {
#if !TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT
  std::vector<int32_t> accumulators(x_tile * params.channels);
#endif
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5
  const bool sliding_5x5_enabled =
      kSliding5x5 && GetRuntimeConfig().depthwise_sliding_x_enabled;
#endif
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  const bool use_vector_requant = GetRuntimeConfig().vector_requant_enabled;
  const unsigned long previous_rounding_mode =
      use_vector_requant ? SetRvvRoundToNearestUp() : 0;
#endif
  for (int out_y = output_y_start; out_y < output_y_end; ++out_y) {
    const int input_y_origin = out_y * params.stride_height - params.pad_height;
    for (int out_x = 0; out_x < params.output_width; out_x += x_tile) {
      const int block_pixels = std::min(x_tile, params.output_width - out_x);
      int channel = 0;
#if defined(__riscv_vector)
      while (channel < params.channels) {
        const size_t vl = __riscv_vsetvl_e16m2(
            static_cast<size_t>(params.channels - channel));
        const vint32m4_t initial =
            bias ? __riscv_vle32_v_i32m4(bias + channel, vl)
                 : __riscv_vmv_v_x_i32m4(0, vl);
        vint32m4_t acc0 = initial;
        vint32m4_t acc1 = initial;
        vint32m4_t acc2 = initial;
        vint32m4_t acc3 = initial;
        const int block_input_x =
            out_x * params.stride_width - params.pad_width;
        const bool use_sliding_x =
            GetRuntimeConfig().depthwise_sliding_x_enabled &&
            block_pixels == 4 && params.filter_width == 3 &&
            params.stride_width == 1 && block_input_x >= 0 &&
            block_input_x + 5 < params.input_width;
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5
        const bool use_sliding_x5 =
            sliding_5x5_enabled && block_pixels == 4 && block_input_x >= 0 &&
            block_input_x + 7 < params.input_width;
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_EDGES
        const bool use_sliding_x5_edge =
            sliding_5x5_enabled && !use_sliding_x5 && block_pixels > 0;
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_WIDTH7
        const bool use_sliding_x5_width7 =
            kWidth7Specialized && use_sliding_x5_edge &&
            params.input_width == 7 &&
            params.output_width == 7 && params.pad_width == 2 &&
            ((out_x == 0 && block_pixels == 4) ||
             (out_x == 4 && block_pixels == 3));
#endif
#if TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_TAIL2
        const bool use_sliding_x5_samepad_tail2 =
            kSamePadTail2Specialized && use_sliding_x5_edge &&
            block_pixels == 2 && params.pad_width == 2 &&
            params.input_width == params.output_width &&
            out_x + 2 == params.output_width && block_input_x >= 0;
#endif
#if TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_EDGES_EXACT
        const bool use_sliding_x5_samepad_edges_exact =
            kSamePadEdgesExactSpecialized && use_sliding_x5_edge &&
            params.input_width >= 6 && params.pad_width == 2 &&
            params.input_width == params.output_width &&
            (out_x == 0 || out_x + block_pixels == params.output_width);
#endif
#endif
#endif
#line 461
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int in_y = input_y_origin + filter_y;
          if (in_y < 0 || in_y >= params.input_height) continue;
          if (use_sliding_x) {
            // Four adjacent 3x3 outputs cover only six unique input columns.
            // Keep those widened inputs live while streaming the three filter
            // vectors, cutting input loads, sign extensions and zero-point
            // additions from 12 to 6 per filter row.  The live set is exactly
            // four LMUL4 accumulators + six LMUL2 inputs + one LMUL2 filter.
            const int8_t* input_row =
                input + (in_y * params.input_width + block_input_x) *
                            params.channels +
                channel;
            auto load_input = [&](int x) {
              vint16m2_t values = __riscv_vsext_vf2_i16m2(
                  __riscv_vle8_v_i8m1(
                      input_row + x * params.channels, vl),
                  vl);
              if (input_offset != 0) {
                values = __riscv_vadd_vx_i16m2(
                    values, static_cast<int16_t>(input_offset), vl);
              }
              return values;
            };
            const vint16m2_t input0 = load_input(0);
            const vint16m2_t input1 = load_input(1);
            const vint16m2_t input2 = load_input(2);
            const vint16m2_t input3 = load_input(3);
            const vint16m2_t input4 = load_input(4);
            const vint16m2_t input5 = load_input(5);

            const int8_t* filter_row =
                filter + filter_y * params.filter_width * params.channels +
                channel;
            const vint16m2_t filter0 = __riscv_vsext_vf2_i16m2(
                __riscv_vle8_v_i8m1(filter_row, vl), vl);
            acc0 = __riscv_vwmacc_vv_i32m4(acc0, input0, filter0, vl);
            acc1 = __riscv_vwmacc_vv_i32m4(acc1, input1, filter0, vl);
            acc2 = __riscv_vwmacc_vv_i32m4(acc2, input2, filter0, vl);
            acc3 = __riscv_vwmacc_vv_i32m4(acc3, input3, filter0, vl);

            const vint16m2_t filter1 = __riscv_vsext_vf2_i16m2(
                __riscv_vle8_v_i8m1(filter_row + params.channels, vl), vl);
            acc0 = __riscv_vwmacc_vv_i32m4(acc0, input1, filter1, vl);
            acc1 = __riscv_vwmacc_vv_i32m4(acc1, input2, filter1, vl);
            acc2 = __riscv_vwmacc_vv_i32m4(acc2, input3, filter1, vl);
            acc3 = __riscv_vwmacc_vv_i32m4(acc3, input4, filter1, vl);

            const vint16m2_t filter2 = __riscv_vsext_vf2_i16m2(
                __riscv_vle8_v_i8m1(filter_row + 2 * params.channels, vl),
                vl);
            acc0 = __riscv_vwmacc_vv_i32m4(acc0, input2, filter2, vl);
            acc1 = __riscv_vwmacc_vv_i32m4(acc1, input3, filter2, vl);
            acc2 = __riscv_vwmacc_vv_i32m4(acc2, input4, filter2, vl);
            acc3 = __riscv_vwmacc_vv_i32m4(acc3, input5, filter2, vl);
            continue;
          }
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5
          if constexpr (kSliding5x5) {
            if (use_sliding_x5) {
            // A four-output 5x5 row spans eight input columns.  Keeping all
            // eight LMUL2 inputs live would exceed the 32-register budget
            // beside four LMUL4 accumulators.  Retain only the four inputs
            // consumed by the current filter vector and roll in one new
            // column for each following filter position.
            const int8_t* input_row =
                input + (in_y * params.input_width + block_input_x) *
                            params.channels +
                channel;
            auto load_input = [&](int x) {
              vint16m2_t values = __riscv_vsext_vf2_i16m2(
                  __riscv_vle8_v_i8m1(
                      input_row + x * params.channels, vl),
                  vl);
              if (input_offset != 0) {
                values = __riscv_vadd_vx_i16m2(
                    values, static_cast<int16_t>(input_offset), vl);
              }
              return values;
            };
            vint16m2_t input0 = load_input(0);
            vint16m2_t input1 = load_input(1);
            vint16m2_t input2 = load_input(2);
            vint16m2_t input3 = load_input(3);
            const int8_t* filter_row =
                filter + filter_y * params.filter_width * params.channels +
                channel;
            auto accumulate = [&](int filter_x) {
              const vint16m2_t filter16 = __riscv_vsext_vf2_i16m2(
                  __riscv_vle8_v_i8m1(
                      filter_row + filter_x * params.channels, vl),
                  vl);
              acc0 = __riscv_vwmacc_vv_i32m4(acc0, input0, filter16, vl);
              acc1 = __riscv_vwmacc_vv_i32m4(acc1, input1, filter16, vl);
              acc2 = __riscv_vwmacc_vv_i32m4(acc2, input2, filter16, vl);
              acc3 = __riscv_vwmacc_vv_i32m4(acc3, input3, filter16, vl);
            };
            accumulate(0);
            input0 = input1;
            input1 = input2;
            input2 = input3;
            input3 = load_input(4);
            accumulate(1);
            input0 = input1;
            input1 = input2;
            input2 = input3;
            input3 = load_input(5);
            accumulate(2);
            input0 = input1;
            input1 = input2;
            input2 = input3;
            input3 = load_input(6);
            accumulate(3);
            input0 = input1;
            input1 = input2;
            input2 = input3;
            input3 = load_input(7);
            accumulate(4);
              continue;
            }
          }
#endif
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_EDGES
#if TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_EDGES_EXACT
          if constexpr (kSliding5x5 && kSamePadEdgesExactSpecialized) {
            if (use_sliding_x5_samepad_edges_exact) {
              // SAME padding has two horizontal zero columns at either edge.
              // Load only real input columns and issue only MACs whose input
              // and output both exist.  This removes three padding-only MACs
              // from each full edge block and subsumes the exact tail3/tail2
              // schedules at the right edge.
              const int8_t* input_row =
                  input + in_y * params.input_width * params.channels +
                  channel;
              auto load_input = [&](int input_x) {
                vint16m2_t values = __riscv_vsext_vf2_i16m2(
                    __riscv_vle8_v_i8m1(
                        input_row + input_x * params.channels, vl),
                    vl);
                if (input_offset != 0) {
                  values = __riscv_vadd_vx_i16m2(
                      values, static_cast<int16_t>(input_offset), vl);
                }
                return values;
              };
              const int8_t* filter_row =
                  filter + filter_y * params.filter_width * params.channels +
                  channel;
              auto load_filter = [&](int filter_x) {
                return __riscv_vsext_vf2_i16m2(
                    __riscv_vle8_v_i8m1(
                        filter_row + filter_x * params.channels, vl),
                    vl);
              };
              if (out_x == 0) {
                const vint16m2_t input0 = load_input(0);
                const vint16m2_t input1 = load_input(1);
                const vint16m2_t input2 = load_input(2);
                const vint16m2_t input3 = load_input(3);
                const vint16m2_t input4 = load_input(4);
                const vint16m2_t input5 = load_input(5);
                const vint16m2_t filter0 = load_filter(0);
                acc2 =
                    __riscv_vwmacc_vv_i32m4(acc2, input0, filter0, vl);
                acc3 =
                    __riscv_vwmacc_vv_i32m4(acc3, input1, filter0, vl);
                const vint16m2_t filter1 = load_filter(1);
                acc1 =
                    __riscv_vwmacc_vv_i32m4(acc1, input0, filter1, vl);
                acc2 =
                    __riscv_vwmacc_vv_i32m4(acc2, input1, filter1, vl);
                acc3 =
                    __riscv_vwmacc_vv_i32m4(acc3, input2, filter1, vl);
                const vint16m2_t filter2 = load_filter(2);
                acc0 =
                    __riscv_vwmacc_vv_i32m4(acc0, input0, filter2, vl);
                acc1 =
                    __riscv_vwmacc_vv_i32m4(acc1, input1, filter2, vl);
                acc2 =
                    __riscv_vwmacc_vv_i32m4(acc2, input2, filter2, vl);
                acc3 =
                    __riscv_vwmacc_vv_i32m4(acc3, input3, filter2, vl);
                const vint16m2_t filter3 = load_filter(3);
                acc0 =
                    __riscv_vwmacc_vv_i32m4(acc0, input1, filter3, vl);
                acc1 =
                    __riscv_vwmacc_vv_i32m4(acc1, input2, filter3, vl);
                acc2 =
                    __riscv_vwmacc_vv_i32m4(acc2, input3, filter3, vl);
                acc3 =
                    __riscv_vwmacc_vv_i32m4(acc3, input4, filter3, vl);
                const vint16m2_t filter4 = load_filter(4);
                acc0 =
                    __riscv_vwmacc_vv_i32m4(acc0, input2, filter4, vl);
                acc1 =
                    __riscv_vwmacc_vv_i32m4(acc1, input3, filter4, vl);
                acc2 =
                    __riscv_vwmacc_vv_i32m4(acc2, input4, filter4, vl);
                acc3 =
                    __riscv_vwmacc_vv_i32m4(acc3, input5, filter4, vl);
              } else {
                const int input_x = block_input_x;
                const vint16m2_t input0 = load_input(input_x);
                const vint16m2_t input1 = load_input(input_x + 1);
                const vint16m2_t input2 = load_input(input_x + 2);
                const vint16m2_t filter0 = load_filter(0);
                acc0 =
                    __riscv_vwmacc_vv_i32m4(acc0, input0, filter0, vl);
                if (block_pixels > 1) {
                  acc1 =
                      __riscv_vwmacc_vv_i32m4(acc1, input1, filter0, vl);
                }
                if (block_pixels > 2) {
                  acc2 =
                      __riscv_vwmacc_vv_i32m4(acc2, input2, filter0, vl);
                }
                vint16m2_t input3 = __riscv_vmv_v_x_i16m2(0, vl);
                if (block_pixels > 1) {
                  input3 = load_input(input_x + 3);
                }
                if (block_pixels > 3) {
                  acc3 =
                      __riscv_vwmacc_vv_i32m4(acc3, input3, filter0, vl);
                }
                const vint16m2_t filter1 = load_filter(1);
                acc0 =
                    __riscv_vwmacc_vv_i32m4(acc0, input1, filter1, vl);
                if (block_pixels > 1) {
                  acc1 =
                      __riscv_vwmacc_vv_i32m4(acc1, input2, filter1, vl);
                }
                if (block_pixels > 2) {
                  acc2 =
                      __riscv_vwmacc_vv_i32m4(acc2, input3, filter1, vl);
                }
                vint16m2_t input4 = __riscv_vmv_v_x_i16m2(0, vl);
                if (block_pixels > 2) {
                  input4 = load_input(input_x + 4);
                }
                if (block_pixels > 3) {
                  acc3 =
                      __riscv_vwmacc_vv_i32m4(acc3, input4, filter1, vl);
                }
                const vint16m2_t filter2 = load_filter(2);
                acc0 =
                    __riscv_vwmacc_vv_i32m4(acc0, input2, filter2, vl);
                if (block_pixels > 1) {
                  acc1 =
                      __riscv_vwmacc_vv_i32m4(acc1, input3, filter2, vl);
                }
                if (block_pixels > 2) {
                  acc2 =
                      __riscv_vwmacc_vv_i32m4(acc2, input4, filter2, vl);
                }
                vint16m2_t input5 = __riscv_vmv_v_x_i16m2(0, vl);
                if (block_pixels > 3) {
                  input5 = load_input(input_x + 5);
                  acc3 =
                      __riscv_vwmacc_vv_i32m4(acc3, input5, filter2, vl);
                }
                if (block_pixels > 1) {
                  const vint16m2_t filter3 = load_filter(3);
                  acc0 =
                      __riscv_vwmacc_vv_i32m4(acc0, input3, filter3, vl);
                  if (block_pixels > 2) {
                    acc1 = __riscv_vwmacc_vv_i32m4(
                        acc1, input4, filter3, vl);
                  }
                  if (block_pixels > 3) {
                    acc2 = __riscv_vwmacc_vv_i32m4(
                        acc2, input5, filter3, vl);
                  }
                }
                if (block_pixels > 2) {
                  const vint16m2_t filter4 = load_filter(4);
                  acc0 =
                      __riscv_vwmacc_vv_i32m4(acc0, input4, filter4, vl);
                  if (block_pixels > 3) {
                    acc1 = __riscv_vwmacc_vv_i32m4(
                        acc1, input5, filter4, vl);
                  }
                }
              }
              continue;
            }
          }
#endif
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_WIDTH7
          if constexpr (kSliding5x5 && kWidth7Specialized) {
            if (use_sliding_x5_width7) {
              // EfficientNet's final three 5x5 layers are width 7 with SAME
              // padding.  Their two horizontal blocks always have the exact
              // layouts below, so avoid repeating two bounds checks for each
              // of the eight rolling columns.
              const int8_t* input_row =
                  input + in_y * params.input_width * params.channels +
                  channel;
              auto load_input = [&](int input_x) {
                vint16m2_t values = __riscv_vsext_vf2_i16m2(
                    __riscv_vle8_v_i8m1(
                        input_row + input_x * params.channels, vl),
                    vl);
                if (input_offset != 0) {
                  values = __riscv_vadd_vx_i16m2(
                      values, static_cast<int16_t>(input_offset), vl);
                }
                return values;
              };
              const int8_t* filter_row =
                  filter + filter_y * params.filter_width * params.channels +
                  channel;
              if (out_x == 0) {
                vint16m2_t input0 = __riscv_vmv_v_x_i16m2(0, vl);
                vint16m2_t input1 = __riscv_vmv_v_x_i16m2(0, vl);
                vint16m2_t input2 = load_input(0);
                vint16m2_t input3 = load_input(1);
                auto accumulate = [&](int filter_x) {
                  const vint16m2_t filter16 = __riscv_vsext_vf2_i16m2(
                      __riscv_vle8_v_i8m1(
                          filter_row + filter_x * params.channels, vl),
                      vl);
                  acc0 =
                      __riscv_vwmacc_vv_i32m4(acc0, input0, filter16, vl);
                  acc1 =
                      __riscv_vwmacc_vv_i32m4(acc1, input1, filter16, vl);
                  acc2 =
                      __riscv_vwmacc_vv_i32m4(acc2, input2, filter16, vl);
                  acc3 =
                      __riscv_vwmacc_vv_i32m4(acc3, input3, filter16, vl);
                };
                accumulate(0);
                input0 = input1;
                input1 = input2;
                input2 = input3;
                input3 = load_input(2);
                accumulate(1);
                input0 = input1;
                input1 = input2;
                input2 = input3;
                input3 = load_input(3);
                accumulate(2);
                input0 = input1;
                input1 = input2;
                input2 = input3;
                input3 = load_input(4);
                accumulate(3);
                input0 = input1;
                input1 = input2;
                input2 = input3;
                input3 = load_input(5);
                accumulate(4);
              } else {
                vint16m2_t input0 = load_input(2);
                vint16m2_t input1 = load_input(3);
                vint16m2_t input2 = load_input(4);
                vint16m2_t input3 = load_input(5);
                auto accumulate = [&](int filter_x) {
                  const vint16m2_t filter16 = __riscv_vsext_vf2_i16m2(
                      __riscv_vle8_v_i8m1(
                          filter_row + filter_x * params.channels, vl),
                      vl);
                  acc0 =
                      __riscv_vwmacc_vv_i32m4(acc0, input0, filter16, vl);
                  acc1 =
                      __riscv_vwmacc_vv_i32m4(acc1, input1, filter16, vl);
                  acc2 =
                      __riscv_vwmacc_vv_i32m4(acc2, input2, filter16, vl);
#if !TFLITE_RVV_INT8_DEPTHWISE_WIDTH7_TAIL3
                  acc3 =
                      __riscv_vwmacc_vv_i32m4(acc3, input3, filter16, vl);
#endif
                };
                accumulate(0);
                input0 = input1;
                input1 = input2;
                input2 = input3;
                input3 = load_input(6);
                accumulate(1);
                input0 = input1;
                input1 = input2;
                input2 = input3;
                input3 = __riscv_vmv_v_x_i16m2(0, vl);
                accumulate(2);
                input0 = input1;
                input1 = input2;
                input2 = input3;
                accumulate(3);
                input0 = input1;
                input1 = input2;
                input2 = input3;
                accumulate(4);
              }
              continue;
            }
          }
#endif
#if TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_TAIL2
          if constexpr (kSliding5x5 && kSamePadTail2Specialized) {
            if (use_sliding_x5_samepad_tail2) {
              // The last two SAME-padded outputs consume only four real
              // input columns.  Accumulate the seven non-zero horizontal
              // products directly instead of updating four accumulators at
              // all five filter positions.
              const int8_t* input_row =
                  input + (in_y * params.input_width + block_input_x) *
                              params.channels +
                  channel;
              auto load_input = [&](int x) {
                vint16m2_t values = __riscv_vsext_vf2_i16m2(
                    __riscv_vle8_v_i8m1(
                        input_row + x * params.channels, vl),
                    vl);
                if (input_offset != 0) {
                  values = __riscv_vadd_vx_i16m2(
                      values, static_cast<int16_t>(input_offset), vl);
                }
                return values;
              };
              const vint16m2_t input0 = load_input(0);
              const vint16m2_t input1 = load_input(1);
              const vint16m2_t input2 = load_input(2);
              const vint16m2_t input3 = load_input(3);
              const int8_t* filter_row =
                  filter + filter_y * params.filter_width * params.channels +
                  channel;
              auto load_filter = [&](int filter_x) {
                return __riscv_vsext_vf2_i16m2(
                    __riscv_vle8_v_i8m1(
                        filter_row + filter_x * params.channels, vl),
                    vl);
              };
              const vint16m2_t filter0 = load_filter(0);
              acc0 = __riscv_vwmacc_vv_i32m4(acc0, input0, filter0, vl);
              acc1 = __riscv_vwmacc_vv_i32m4(acc1, input1, filter0, vl);
              const vint16m2_t filter1 = load_filter(1);
              acc0 = __riscv_vwmacc_vv_i32m4(acc0, input1, filter1, vl);
              acc1 = __riscv_vwmacc_vv_i32m4(acc1, input2, filter1, vl);
              const vint16m2_t filter2 = load_filter(2);
              acc0 = __riscv_vwmacc_vv_i32m4(acc0, input2, filter2, vl);
              acc1 = __riscv_vwmacc_vv_i32m4(acc1, input3, filter2, vl);
              const vint16m2_t filter3 = load_filter(3);
              acc0 = __riscv_vwmacc_vv_i32m4(acc0, input3, filter3, vl);
              continue;
            }
          }
#endif
          if constexpr (kSliding5x5) {
            if (use_sliding_x5_edge) {
              // Padding represents the input zero point, hence a zero after
              // input_offset has been applied.  Build the same eight-column
              // rolling window as the interior kernel, substituting a zero
              // vector for columns outside the input.  Tail blocks may
              // compute unused accumulators, but never store them.
              auto load_input = [&](int x) {
                const int input_x = block_input_x + x;
                if (input_x < 0 || input_x >= params.input_width) {
                  return __riscv_vmv_v_x_i16m2(0, vl);
                }
                const int8_t* input_ptr =
                    input + (in_y * params.input_width + input_x) *
                                params.channels +
                    channel;
                vint16m2_t values = __riscv_vsext_vf2_i16m2(
                    __riscv_vle8_v_i8m1(input_ptr, vl), vl);
                if (input_offset != 0) {
                  values = __riscv_vadd_vx_i16m2(
                      values, static_cast<int16_t>(input_offset), vl);
                }
                return values;
              };
              vint16m2_t input0 = load_input(0);
              vint16m2_t input1 = load_input(1);
              vint16m2_t input2 = load_input(2);
              vint16m2_t input3 = load_input(3);
              const int8_t* filter_row =
                  filter + filter_y * params.filter_width * params.channels +
                  channel;
              auto accumulate = [&](int filter_x) {
                const vint16m2_t filter16 = __riscv_vsext_vf2_i16m2(
                    __riscv_vle8_v_i8m1(
                        filter_row + filter_x * params.channels, vl),
                    vl);
                acc0 = __riscv_vwmacc_vv_i32m4(acc0, input0, filter16, vl);
                acc1 = __riscv_vwmacc_vv_i32m4(acc1, input1, filter16, vl);
                acc2 = __riscv_vwmacc_vv_i32m4(acc2, input2, filter16, vl);
                acc3 = __riscv_vwmacc_vv_i32m4(acc3, input3, filter16, vl);
              };
              accumulate(0);
              input0 = input1;
              input1 = input2;
              input2 = input3;
              input3 = load_input(4);
              accumulate(1);
              input0 = input1;
              input1 = input2;
              input2 = input3;
              input3 = load_input(5);
              accumulate(2);
              input0 = input1;
              input1 = input2;
              input2 = input3;
              input3 = load_input(6);
              accumulate(3);
              input0 = input1;
              input1 = input2;
              input2 = input3;
              input3 = load_input(7);
              accumulate(4);
              continue;
            }
          }
#endif
#line 512
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            const int8_t* filter_ptr =
                filter + (filter_y * params.filter_width + filter_x) *
                             params.channels +
                channel;
            const vint16m2_t filter16 = __riscv_vsext_vf2_i16m2(
                __riscv_vle8_v_i8m1(filter_ptr, vl), vl);
            const int in_x0 =
                out_x * params.stride_width - params.pad_width + filter_x;
            if (in_x0 >= 0 && in_x0 < params.input_width) {
              const int8_t* input_ptr0 =
                  input + (in_y * params.input_width + in_x0) *
                              params.channels +
                  channel;
              vint16m2_t input16 = __riscv_vsext_vf2_i16m2(
                  __riscv_vle8_v_i8m1(input_ptr0, vl), vl);
              if (input_offset != 0) {
                input16 = __riscv_vadd_vx_i16m2(
                    input16, static_cast<int16_t>(input_offset), vl);
              }
              acc0 = __riscv_vwmacc_vv_i32m4(acc0, input16, filter16, vl);
            }
            const int in_x1 = in_x0 + params.stride_width;
            if (block_pixels > 1 && in_x1 >= 0 && in_x1 < params.input_width) {
              const int8_t* input_ptr1 =
                  input + (in_y * params.input_width + in_x1) *
                              params.channels +
                  channel;
              vint16m2_t input16 = __riscv_vsext_vf2_i16m2(
                  __riscv_vle8_v_i8m1(input_ptr1, vl), vl);
              if (input_offset != 0) {
                input16 = __riscv_vadd_vx_i16m2(
                    input16, static_cast<int16_t>(input_offset), vl);
              }
              acc1 = __riscv_vwmacc_vv_i32m4(acc1, input16, filter16, vl);
            }
            const int in_x2 = in_x1 + params.stride_width;
            if (block_pixels > 2 && in_x2 >= 0 && in_x2 < params.input_width) {
              const int8_t* input_ptr2 =
                  input + (in_y * params.input_width + in_x2) *
                              params.channels +
                  channel;
              vint16m2_t input16 = __riscv_vsext_vf2_i16m2(
                  __riscv_vle8_v_i8m1(input_ptr2, vl), vl);
              if (input_offset != 0) {
                input16 = __riscv_vadd_vx_i16m2(
                    input16, static_cast<int16_t>(input_offset), vl);
              }
              acc2 = __riscv_vwmacc_vv_i32m4(acc2, input16, filter16, vl);
            }
            const int in_x3 = in_x2 + params.stride_width;
            if (block_pixels > 3 && in_x3 >= 0 && in_x3 < params.input_width) {
              const int8_t* input_ptr3 =
                  input + (in_y * params.input_width + in_x3) *
                              params.channels +
                  channel;
              vint16m2_t input16 = __riscv_vsext_vf2_i16m2(
                  __riscv_vle8_v_i8m1(input_ptr3, vl), vl);
              if (input_offset != 0) {
                input16 = __riscv_vadd_vx_i16m2(
                    input16, static_cast<int16_t>(input_offset), vl);
              }
              acc3 = __riscv_vwmacc_vv_i32m4(acc3, input16, filter16, vl);
            }
          }
        }
#if TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT
        const vint32m4_t multipliers = __riscv_vle32_v_i32m4(
            output_multiplier + channel, vl);
        const vuint16m2_t right_shift_u16 =
            __riscv_vle16_v_u16m2(output_right_shift + channel, vl);
        auto requantize = [&](vint32m4_t values, int pixel) {
          RequantizeInt8PreparedRightShiftVectorsExactRvv(
              values, multipliers, right_shift_u16, output_offset,
              output + (out_y * params.output_width + out_x + pixel) *
                           params.channels +
                  channel,
              vl);
        };
        requantize(acc0, 0);
        if (block_pixels > 1) requantize(acc1, 1);
        if (block_pixels > 2) requantize(acc2, 2);
        if (block_pixels > 3) requantize(acc3, 3);
#else
        __riscv_vse32_v_i32m4(accumulators.data() + channel, acc0, vl);
        if (block_pixels > 1) {
          __riscv_vse32_v_i32m4(
              accumulators.data() + params.channels + channel, acc1, vl);
        }
        if (block_pixels > 2) {
          __riscv_vse32_v_i32m4(
              accumulators.data() + 2 * params.channels + channel, acc2, vl);
        }
        if (block_pixels > 3) {
          __riscv_vse32_v_i32m4(
              accumulators.data() + 3 * params.channels + channel, acc3, vl);
        }
#endif
        channel += static_cast<int>(vl);
      }
#endif
#if !TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT
      for (int pixel = 0; pixel < block_pixels; ++pixel) {
        int8_t* output_ptr =
            output + (out_y * params.output_width + out_x + pixel) *
                         params.channels;
        const int32_t* pixel_accumulators =
            accumulators.data() + pixel * params.channels;
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
        if (use_vector_requant) {
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
          int channel = 0;
          while (channel < params.channels) {
            const size_t vl = __riscv_vsetvl_e8m1(params.channels - channel);
            const vint32m4_t values = __riscv_vle32_v_i32m4(
                pixel_accumulators + channel, vl);
            RequantizeInt8PerChannelPreparedRightShiftExactRvv(
                values, output_multiplier + channel,
                output_right_shift + channel, output_offset,
                output_ptr + channel, vl);
            channel += static_cast<int>(vl);
          }
#else
          RequantizeInt8PerChannelExactRvv(
              pixel_accumulators, 1, params.channels, output_multiplier,
              output_shift, output_offset, activation_min, activation_max,
              output_ptr, false);
#endif
          continue;
        }
#endif
        for (int output_channel = 0; output_channel < params.channels;
             ++output_channel) {
          int32_t value = MultiplyByQuantizedMultiplierExact(
              pixel_accumulators[output_channel],
              output_multiplier[output_channel], output_shift[output_channel]);
          value += output_offset;
          value = std::max(value, activation_min);
          value = std::min(value, activation_max);
          output_ptr[output_channel] = static_cast<int8_t>(value);
        }
      }
#endif
    }
  }
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  if (use_vector_requant) {
    RestoreRvvRoundingMode(previous_rounding_mode);
  }
#endif
}

inline void DepthwiseConv3x3Int8Rows(
    const Depthwise3x3Params& params, const int8_t* input, const int8_t* filter,
    const int32_t* bias, int input_offset, const int32_t* output_multiplier,
    const int* output_shift, int output_offset, int activation_min,
    int activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
    const uint16_t* output_right_shift,
#endif
    int output_y_start, int output_y_end, int8_t* output) {
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING && \
    TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT
  const bool use_vector_requant = GetRuntimeConfig().vector_requant_enabled;
#endif
#if defined(__riscv_vector)
  static const int requested_x_tile =
      ReadRuntimeInt("TFLITE_RVV_DEPTHWISE_X_TILE", -1);
  const int x_tile = requested_x_tile == 1
                         ? 1
                         : requested_x_tile == 2
                               ? 2
                               : requested_x_tile >= 4
                                     ? 4
                                     : (VectorLengthBytes() == 16
                                            ? 4
                                            : (params.filter_height == 5 &&
                                                       params.filter_width == 5
                                                   ? 2
                                                   : 1));
  if (x_tile > 1) {
#if TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT
    if (use_vector_requant) {
#endif
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5
    if (params.filter_width == 5 && params.stride_width == 1 &&
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_EDGES
        params.input_width >= 1) {
#else
        params.input_width >= 10) {
#endif
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_WIDTH7
#if TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_TAIL2
#if TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_EDGES_EXACT
      if (params.input_width == 7 && params.output_width == 7 &&
          params.pad_width == 2) {
        DepthwiseConvInt8PixelBlockedRows<true, true, false, false>(
            params, input, filter, bias, input_offset, output_multiplier,
            output_shift, output_offset, activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
            output_right_shift,
#endif
            output_y_start, output_y_end, x_tile, output);
      } else if (params.input_width >= 10 &&
          params.output_width == params.input_width &&
          params.pad_width == 2) {
        DepthwiseConvInt8PixelBlockedRows<true, false, false, true>(
            params, input, filter, bias, input_offset, output_multiplier,
            output_shift, output_offset, activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
            output_right_shift,
#endif
            output_y_start, output_y_end, x_tile, output);
      } else {
        DepthwiseConvInt8PixelBlockedRows<true, false, false, false>(
            params, input, filter, bias, input_offset, output_multiplier,
            output_shift, output_offset, activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
            output_right_shift,
#endif
            output_y_start, output_y_end, x_tile, output);
      }
#else
      if (params.input_width == 7 && params.output_width == 7 &&
          params.pad_width == 2) {
        DepthwiseConvInt8PixelBlockedRows<true, true, false>(
            params, input, filter, bias, input_offset, output_multiplier,
            output_shift, output_offset, activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
            output_right_shift,
#endif
            output_y_start, output_y_end, x_tile, output);
      } else if (params.input_width >= 6 &&
                 params.input_width % 4 == 2 &&
                 params.output_width == params.input_width &&
                 params.pad_width == 2) {
        DepthwiseConvInt8PixelBlockedRows<true, false, true>(
            params, input, filter, bias, input_offset, output_multiplier,
            output_shift, output_offset, activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
            output_right_shift,
#endif
            output_y_start, output_y_end, x_tile, output);
      } else {
        DepthwiseConvInt8PixelBlockedRows<true, false, false>(
            params, input, filter, bias, input_offset, output_multiplier,
            output_shift, output_offset, activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
            output_right_shift,
#endif
            output_y_start, output_y_end, x_tile, output);
      }
#endif
#else
      if (params.input_width == 7 && params.output_width == 7 &&
          params.pad_width == 2) {
        DepthwiseConvInt8PixelBlockedRows<true, true>(
            params, input, filter, bias, input_offset, output_multiplier,
            output_shift, output_offset, activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
            output_right_shift,
#endif
            output_y_start, output_y_end, x_tile, output);
      } else {
        DepthwiseConvInt8PixelBlockedRows<true, false>(
            params, input, filter, bias, input_offset, output_multiplier,
            output_shift, output_offset, activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
            output_right_shift,
#endif
            output_y_start, output_y_end, x_tile, output);
      }
#endif
#else
      DepthwiseConvInt8PixelBlockedRows<true>(
          params, input, filter, bias, input_offset, output_multiplier,
          output_shift, output_offset, activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
          output_right_shift,
#endif
          output_y_start, output_y_end, x_tile, output);
#endif
    } else {
#if TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_WIDTH7
#if TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_TAIL2
#if TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_EDGES_EXACT
      DepthwiseConvInt8PixelBlockedRows<false, false, false, false>(
#else
      DepthwiseConvInt8PixelBlockedRows<false, false, false>(
#endif
#else
      DepthwiseConvInt8PixelBlockedRows<false, false>(
#endif
#else
      DepthwiseConvInt8PixelBlockedRows<false>(
#endif
          params, input, filter, bias, input_offset, output_multiplier,
          output_shift, output_offset, activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
          output_right_shift,
#endif
          output_y_start, output_y_end, x_tile, output);
    }
#else
    DepthwiseConvInt8PixelBlockedRows(
        params, input, filter, bias, input_offset, output_multiplier,
        output_shift, output_offset, activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
        output_right_shift,
#endif
        output_y_start, output_y_end, x_tile, output);
#endif
    return;
#if TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT
    }
#endif
  }
#endif
  std::vector<int32_t> accumulators(params.channels);
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
#if !TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT
  const bool use_vector_requant = GetRuntimeConfig().vector_requant_enabled;
#endif
  const unsigned long previous_rounding_mode =
      use_vector_requant ? SetRvvRoundToNearestUp() : 0;
#endif
  for (int out_y = output_y_start; out_y < output_y_end; ++out_y) {
    const int input_y_origin = out_y * params.stride_height - params.pad_height;
    for (int out_x = 0; out_x < params.output_width; ++out_x) {
      const int input_x_origin = out_x * params.stride_width - params.pad_width;
      int channel = 0;
#if defined(__riscv_vector)
      while (channel < params.channels) {
        const size_t vl = __riscv_vsetvl_e16m2(
            static_cast<size_t>(params.channels - channel));
        vint32m4_t acc = bias ? __riscv_vle32_v_i32m4(bias + channel, vl)
                              : __riscv_vmv_v_x_i32m4(0, vl);
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int in_y = input_y_origin + filter_y;
          if (in_y < 0 || in_y >= params.input_height) continue;
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            const int in_x = input_x_origin + filter_x;
            if (in_x < 0 || in_x >= params.input_width) continue;
            const int8_t* input_ptr =
                input + (in_y * params.input_width + in_x) * params.channels +
                channel;
            const int8_t* filter_ptr =
                filter +
                (filter_y * params.filter_width + filter_x) * params.channels +
                channel;
            const vint8m1_t input8 = __riscv_vle8_v_i8m1(input_ptr, vl);
            const vint8m1_t filter8 = __riscv_vle8_v_i8m1(filter_ptr, vl);
            vint16m2_t input16 = __riscv_vsext_vf2_i16m2(input8, vl);
            const vint16m2_t filter16 = __riscv_vsext_vf2_i16m2(filter8, vl);
            if (input_offset != 0) {
              input16 = __riscv_vadd_vx_i16m2(
                  input16, static_cast<int16_t>(input_offset), vl);
            }
            acc = __riscv_vwmacc_vv_i32m4(acc, input16, filter16, vl);
          }
        }
        __riscv_vse32_v_i32m4(accumulators.data() + channel, acc, vl);
        channel += static_cast<int>(vl);
      }
#else
      for (; channel < params.channels; ++channel) {
        int32_t acc = bias ? bias[channel] : 0;
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int in_y = input_y_origin + filter_y;
          if (in_y < 0 || in_y >= params.input_height) continue;
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            const int in_x = input_x_origin + filter_x;
            if (in_x < 0 || in_x >= params.input_width) continue;
            const int input_value =
                input[(in_y * params.input_width + in_x) * params.channels +
                      channel] +
                input_offset;
            const int filter_value =
                filter[(filter_y * params.filter_width + filter_x) *
                           params.channels +
                       channel];
            acc += input_value * filter_value;
          }
        }
        accumulators[channel] = acc;
      }
#endif
      int8_t* output_ptr =
          output + (out_y * params.output_width + out_x) * params.channels;
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
      if (use_vector_requant) {
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
        int channel = 0;
        while (channel < params.channels) {
          const size_t vl = __riscv_vsetvl_e8m1(params.channels - channel);
          const vint32m4_t values = __riscv_vle32_v_i32m4(
              accumulators.data() + channel, vl);
          RequantizeInt8PerChannelPreparedRightShiftExactRvv(
              values, output_multiplier + channel, output_right_shift + channel,
              output_offset, output_ptr + channel, vl);
          channel += static_cast<int>(vl);
        }
#else
        RequantizeInt8PerChannelExactRvv(
            accumulators.data(), 1, params.channels, output_multiplier,
            output_shift, output_offset, activation_min, activation_max,
            output_ptr, false);
#endif
        continue;
      }
#endif
      for (int output_channel = 0; output_channel < params.channels;
           ++output_channel) {
        int32_t value = MultiplyByQuantizedMultiplierExact(
            accumulators[output_channel], output_multiplier[output_channel],
            output_shift[output_channel]);
        value += output_offset;
        value = std::max(value, activation_min);
        value = std::min(value, activation_max);
        output_ptr[output_channel] = static_cast<int8_t>(value);
      }
    }
  }
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  if (use_vector_requant) {
    RestoreRvvRoundingMode(previous_rounding_mode);
  }
#endif
}

#if !defined(TFLITE_RVV_STANDALONE)
class DepthwiseConv3x3Int8Task : public cpu_backend_threadpool::Task {
 public:
  DepthwiseConv3x3Int8Task(const Depthwise3x3Params& params,
                           const int8_t* input, const int8_t* filter,
                           const int32_t* bias, int input_offset,
                           const int32_t* output_multiplier,
                           const int* output_shift, int output_offset,
                           int activation_min, int activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
                           const uint16_t* output_right_shift,
#endif
                           int output_y_start, int output_y_end, int8_t* output)
      : params_(params),
        input_(input),
        filter_(filter),
        bias_(bias),
        input_offset_(input_offset),
        output_multiplier_(output_multiplier),
        output_shift_(output_shift),
        output_offset_(output_offset),
        activation_min_(activation_min),
        activation_max_(activation_max),
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
        output_right_shift_(output_right_shift),
#endif
        output_y_start_(output_y_start),
        output_y_end_(output_y_end),
        output_(output) {}

  void Run() override {
    DepthwiseConv3x3Int8Rows(params_, input_, filter_, bias_, input_offset_,
                             output_multiplier_, output_shift_, output_offset_,
                             activation_min_, activation_max_,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
                             output_right_shift_,
#endif
                             output_y_start_, output_y_end_, output_);
  }

 private:
  const Depthwise3x3Params& params_;
  const int8_t* input_;
  const int8_t* filter_;
  const int32_t* bias_;
  int input_offset_;
  const int32_t* output_multiplier_;
  const int* output_shift_;
  int output_offset_;
  int activation_min_;
  int activation_max_;
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
  const uint16_t* output_right_shift_;
#endif
  int output_y_start_;
  int output_y_end_;
  int8_t* output_;
};

inline void DepthwiseConv3x3Int8Threaded(
    const Depthwise3x3Params& params, const int8_t* input, const int8_t* filter,
    const int32_t* bias, int input_offset, const int32_t* output_multiplier,
    const int* output_shift, int output_offset, int activation_min,
    int activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
    const uint16_t* output_right_shift,
#endif
    int8_t* output,
    CpuBackendContext* cpu_backend_context) {
  const int thread_count =
      std::min(std::max(1, cpu_backend_context->max_num_threads()),
               params.output_height);
  if (thread_count <= 1) {
    DepthwiseConv3x3Int8Rows(params, input, filter, bias, input_offset,
                             output_multiplier, output_shift, output_offset,
                             activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
                             output_right_shift,
#endif
                             0,
                             params.output_height, output);
    return;
  }

  std::vector<DepthwiseConv3x3Int8Task> tasks;
  tasks.reserve(thread_count);
  int output_y_start = 0;
  for (int task = 0; task < thread_count; ++task) {
    const int output_y_end =
        output_y_start +
        (params.output_height - output_y_start) / (thread_count - task);
    tasks.emplace_back(params, input, filter, bias, input_offset,
                       output_multiplier, output_shift, output_offset,
                       activation_min, activation_max,
#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
                       output_right_shift,
#endif
                       output_y_start,
                       output_y_end, output);
    output_y_start = output_y_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
}

#endif  // !defined(TFLITE_RVV_STANDALONE)

#if TFLITE_RVV_UINT8_DEPTHWISE_PIXEL_BLOCKS && defined(__riscv_vector) && \
    !TFLITE_SINGLE_ROUNDING
// Compute up to four adjacent uint8 outputs per pass so each filter vector is
// loaded, widened and offset once per block instead of once per output pixel.
//
// The signed INT8 kernel has blocked this way for a while; uint8 kept the
// one-pixel schedule.  The register budget is the same as the signed path and
// unlike FP32's: four i32m4 accumulators (16 registers), one i16m2 filter (2)
// and up to four i16m2 inputs (8) need 26 of 32, whereas FP32's four m4
// accumulators plus an m4 filter and m4 inputs need 36 -- which is why FP32
// 3x3 measured slower when blocked and stays at tile 1 on A210.
//
// Accumulation order per output pixel is unchanged (bias, then filter_y
// ascending, then filter_x ascending) and the accumulators are handed to the
// same RequantizeUInt8ExactRvv used by the scratch path, so results are
// bit-identical; blocking only removes redundant filter widening and the
// int32 scratch round trip.
TFLITE_RVV_DEPTHWISE_SCAN_NOINLINE inline void
DepthwiseConvUInt8PixelBlockedRows(
    const Depthwise3x3Params& params, const uint8_t* input,
    const uint8_t* filter, const int32_t* bias, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max,
    int output_y_start, int output_y_end, int x_tile, uint8_t* output) {
  // One i32m4 group holds VLEN/8 elements, so 128 covers VLEN up to 1024; the
  // caller keeps this path gated to VLEN 128 hardware.
  static constexpr int kBlockScratchStride = 128;
  int32_t block_scratch[4 * kBlockScratchStride];
  const unsigned long previous_rounding_mode = SetRvvRoundToNearestUp();
  for (int out_y = output_y_start; out_y < output_y_end; ++out_y) {
    const int input_y_origin = out_y * params.stride_height - params.pad_height;
    for (int out_x = 0; out_x < params.output_width; out_x += x_tile) {
      const int block_pixels = std::min(x_tile, params.output_width - out_x);
      int channel = 0;
      while (channel < params.channels) {
        const size_t vl = __riscv_vsetvl_e16m2(
            static_cast<size_t>(params.channels - channel));
        const vint32m4_t initial =
            bias ? __riscv_vle32_v_i32m4(bias + channel, vl)
                 : __riscv_vmv_v_x_i32m4(0, vl);
        vint32m4_t acc0 = initial;
        vint32m4_t acc1 = initial;
        vint32m4_t acc2 = initial;
        vint32m4_t acc3 = initial;
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int in_y = input_y_origin + filter_y;
          if (in_y < 0 || in_y >= params.input_height) continue;
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            // Block invariant: widen and offset the filter once for up to four
            // output pixels instead of repeating it for every one of them.
            const uint8_t* filter_ptr =
                filter +
                (filter_y * params.filter_width + filter_x) * params.channels +
                channel;
            vint16m2_t filter16 = __riscv_vreinterpret_v_u16m2_i16m2(
                __riscv_vzext_vf2_u16m2(__riscv_vle8_v_u8m1(filter_ptr, vl),
                                        vl));
            if (filter_offset != 0) {
              filter16 = __riscv_vadd_vx_i16m2(
                  filter16, static_cast<int16_t>(filter_offset), vl);
            }
            const int in_x_base =
                out_x * params.stride_width - params.pad_width + filter_x;
            // Take and return the accumulator by value.  Binding a
            // reference to an RVV vector type breaks once the compiler has to
            // spill four live i32m4 accumulators, which silently corrupted the
            // four-pixel block while two-pixel blocks still matched.
            auto accumulate = [&](vint32m4_t acc, int pixel) -> vint32m4_t {
              const int in_x = in_x_base + pixel * params.stride_width;
              if (in_x < 0 || in_x >= params.input_width) return acc;
              const uint8_t* input_ptr =
                  input +
                  (in_y * params.input_width + in_x) * params.channels +
                  channel;
              vint16m2_t input16 = __riscv_vreinterpret_v_u16m2_i16m2(
                  __riscv_vzext_vf2_u16m2(__riscv_vle8_v_u8m1(input_ptr, vl),
                                          vl));
              if (input_offset != 0) {
                input16 = __riscv_vadd_vx_i16m2(
                    input16, static_cast<int16_t>(input_offset), vl);
              }
              return __riscv_vwmacc_vv_i32m4(acc, input16, filter16, vl);
            };
            acc0 = accumulate(acc0, 0);
            if (block_pixels > 1) acc1 = accumulate(acc1, 1);
            if (block_pixels > 2) acc2 = accumulate(acc2, 2);
            if (block_pixels > 3) acc3 = accumulate(acc3, 3);
          }
        }
        // Hand the accumulators to the requantizer through a small bounded
        // stack buffer instead of keeping all four live across the call.  The
        // requantizer needs mask registers and temporaries of its own, and at
        // four live i32m4 accumulators GCC mis-spilled the last two: pixels 2
        // and 3 of every block came out wrong in one build while the same
        // source was correct in another.  Spilling explicitly makes the
        // schedule independent of the register allocator, and the buffer stays
        // L1-resident so it costs far less than the filter reloads it saves.
        __riscv_vse32_v_i32m4(block_scratch + 0 * kBlockScratchStride, acc0,
                              vl);
        if (block_pixels > 1) {
          __riscv_vse32_v_i32m4(block_scratch + 1 * kBlockScratchStride, acc1,
                                vl);
        }
        if (block_pixels > 2) {
          __riscv_vse32_v_i32m4(block_scratch + 2 * kBlockScratchStride, acc2,
                                vl);
        }
        if (block_pixels > 3) {
          __riscv_vse32_v_i32m4(block_scratch + 3 * kBlockScratchStride, acc3,
                                vl);
        }
        for (int pixel = 0; pixel < block_pixels; ++pixel) {
          RequantizeUInt8ExactRvv(
              __riscv_vle32_v_i32m4(
                  block_scratch + pixel * kBlockScratchStride, vl),
              output_multiplier, output_shift, output_offset, activation_min,
              activation_max,
              output +
                  (out_y * params.output_width + out_x + pixel) *
                      params.channels +
                  channel,
              vl);
        }
        channel += static_cast<int>(vl);
      }
    }
  }
  RestoreRvvRoundingMode(previous_rounding_mode);
}
#endif  // TFLITE_RVV_UINT8_DEPTHWISE_PIXEL_BLOCKS

TFLITE_RVV_DEPTHWISE_SCAN_NOINLINE inline void DepthwiseConv3x3UInt8Rows(
    const Depthwise3x3Params& params, const uint8_t* input,
    const uint8_t* filter, const int32_t* bias, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max,
    int output_y_start, int output_y_end, uint8_t* output) {
#if TFLITE_RVV_UINT8_DEPTHWISE_PIXEL_BLOCKS && defined(__riscv_vector) && \
    !TFLITE_SINGLE_ROUNDING
  static const int requested_uint8_x_tile =
      ReadRuntimeInt("TFLITE_RVV_UINT8_DEPTHWISE_X_TILE", -1);
  const int uint8_x_tile =
      requested_uint8_x_tile >= 1
          ? std::min(requested_uint8_x_tile, 4)
          : (VectorLengthBytes() == 16 ? 4 : 1);
  // The blocked schedule needs the exact vector requantizer, and its bounded
  // block buffer holds one i32m4 group (VLEN/8 elements) per pixel, so it is
  // limited to VLEN <= 1024.
  if (uint8_x_tile > 1 && GetRuntimeConfig().vector_requant_enabled &&
      VectorLengthBytes() <= 128) {
    DepthwiseConvUInt8PixelBlockedRows(
        params, input, filter, bias, input_offset, filter_offset,
        output_multiplier, output_shift, output_offset, activation_min,
        activation_max, output_y_start, output_y_end, uint8_x_tile, output);
    return;
  }
#endif
  std::vector<int32_t> accumulators(params.channels);
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  const bool use_vector_requant = GetRuntimeConfig().vector_requant_enabled;
  const unsigned long previous_rounding_mode =
      use_vector_requant ? SetRvvRoundToNearestUp() : 0;
#endif
  for (int out_y = output_y_start; out_y < output_y_end; ++out_y) {
    const int input_y_origin = out_y * params.stride_height - params.pad_height;
    for (int out_x = 0; out_x < params.output_width; ++out_x) {
      const int input_x_origin = out_x * params.stride_width - params.pad_width;
      int channel = 0;
#if defined(__riscv_vector)
      while (channel < params.channels) {
        const size_t vl = __riscv_vsetvl_e16m2(
            static_cast<size_t>(params.channels - channel));
        vint32m4_t acc = bias ? __riscv_vle32_v_i32m4(bias + channel, vl)
                              : __riscv_vmv_v_x_i32m4(0, vl);
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int in_y = input_y_origin + filter_y;
          if (in_y < 0 || in_y >= params.input_height) continue;
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            const int in_x = input_x_origin + filter_x;
            if (in_x < 0 || in_x >= params.input_width) continue;
            const uint8_t* input_ptr =
                input + (in_y * params.input_width + in_x) * params.channels +
                channel;
            const uint8_t* filter_ptr =
                filter +
                (filter_y * params.filter_width + filter_x) * params.channels +
                channel;
            const vuint8m1_t input8 = __riscv_vle8_v_u8m1(input_ptr, vl);
            const vuint8m1_t filter8 = __riscv_vle8_v_u8m1(filter_ptr, vl);
            const vuint16m2_t input_u16 = __riscv_vzext_vf2_u16m2(input8, vl);
            const vuint16m2_t filter_u16 = __riscv_vzext_vf2_u16m2(filter8, vl);
            vint16m2_t input16 = __riscv_vreinterpret_v_u16m2_i16m2(input_u16);
            vint16m2_t filter16 =
                __riscv_vreinterpret_v_u16m2_i16m2(filter_u16);
            if (input_offset != 0) {
              input16 = __riscv_vadd_vx_i16m2(
                  input16, static_cast<int16_t>(input_offset), vl);
            }
            if (filter_offset != 0) {
              filter16 = __riscv_vadd_vx_i16m2(
                  filter16, static_cast<int16_t>(filter_offset), vl);
            }
            acc = __riscv_vwmacc_vv_i32m4(acc, input16, filter16, vl);
          }
        }
        __riscv_vse32_v_i32m4(accumulators.data() + channel, acc, vl);
        channel += static_cast<int>(vl);
      }
#else
      for (; channel < params.channels; ++channel) {
        int32_t acc = bias ? bias[channel] : 0;
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int in_y = input_y_origin + filter_y;
          if (in_y < 0 || in_y >= params.input_height) continue;
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            const int in_x = input_x_origin + filter_x;
            if (in_x < 0 || in_x >= params.input_width) continue;
            const int input_value =
                input[(in_y * params.input_width + in_x) * params.channels +
                      channel] +
                input_offset;
            const int filter_value =
                filter[(filter_y * params.filter_width + filter_x) *
                           params.channels +
                       channel] +
                filter_offset;
            acc += input_value * filter_value;
          }
        }
        accumulators[channel] = acc;
      }
#endif
      uint8_t* output_ptr =
          output + (out_y * params.output_width + out_x) * params.channels;
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
      if (use_vector_requant) {
        RequantizeUInt8ExactRvv(accumulators.data(), params.channels,
                                output_multiplier, output_shift, output_offset,
                                activation_min, activation_max, output_ptr,
                                false);
        continue;
      }
#endif
      for (int output_channel = 0; output_channel < params.channels;
           ++output_channel) {
        int32_t value = MultiplyByQuantizedMultiplierExact(
            accumulators[output_channel], output_multiplier, output_shift);
        value += output_offset;
        value = std::max(value, activation_min);
        value = std::min(value, activation_max);
        output_ptr[output_channel] = static_cast<uint8_t>(value);
      }
    }
  }
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  if (use_vector_requant) {
    RestoreRvvRoundingMode(previous_rounding_mode);
  }
#endif
}
#if !defined(TFLITE_RVV_STANDALONE)

class DepthwiseConv3x3UInt8Task : public cpu_backend_threadpool::Task {
 public:
  DepthwiseConv3x3UInt8Task(const Depthwise3x3Params& params,
                            const uint8_t* input, const uint8_t* filter,
                            const int32_t* bias, int input_offset,
                            int filter_offset, int32_t output_multiplier,
                            int output_shift, int output_offset,
                            int activation_min, int activation_max,
                            int output_y_start, int output_y_end,
                            uint8_t* output)
      : params_(params),
        input_(input),
        filter_(filter),
        bias_(bias),
        input_offset_(input_offset),
        filter_offset_(filter_offset),
        output_multiplier_(output_multiplier),
        output_shift_(output_shift),
        output_offset_(output_offset),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_y_start_(output_y_start),
        output_y_end_(output_y_end),
        output_(output) {}

  void Run() override {
    DepthwiseConv3x3UInt8Rows(params_, input_, filter_, bias_, input_offset_,
                              filter_offset_, output_multiplier_, output_shift_,
                              output_offset_, activation_min_, activation_max_,
                              output_y_start_, output_y_end_, output_);
  }

 private:
  const Depthwise3x3Params& params_;
  const uint8_t* input_;
  const uint8_t* filter_;
  const int32_t* bias_;
  int input_offset_;
  int filter_offset_;
  int32_t output_multiplier_;
  int output_shift_;
  int output_offset_;
  int activation_min_;
  int activation_max_;
  int output_y_start_;
  int output_y_end_;
  uint8_t* output_;
};

inline void DepthwiseConv3x3UInt8Threaded(
    const Depthwise3x3Params& params, const uint8_t* input,
    const uint8_t* filter, const int32_t* bias, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max, uint8_t* output,
    CpuBackendContext* cpu_backend_context) {
  const int thread_count =
      std::min(std::max(1, cpu_backend_context->max_num_threads()),
               params.output_height);
  if (thread_count <= 1) {
    DepthwiseConv3x3UInt8Rows(params, input, filter, bias, input_offset,
                              filter_offset, output_multiplier, output_shift,
                              output_offset, activation_min, activation_max, 0,
                              params.output_height, output);
    return;
  }

  std::vector<DepthwiseConv3x3UInt8Task> tasks;
  tasks.reserve(thread_count);
  int output_y_start = 0;
  for (int task = 0; task < thread_count; ++task) {
    const int output_y_end =
        output_y_start +
        (params.output_height - output_y_start) / (thread_count - task);
    tasks.emplace_back(params, input, filter, bias, input_offset, filter_offset,
                       output_multiplier, output_shift, output_offset,
                       activation_min, activation_max, output_y_start,
                       output_y_end, output);
    output_y_start = output_y_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
}
#endif

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#undef TFLITE_RVV_DEPTHWISE_SCAN_NOINLINE

#endif  // TFLITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_DEPTHWISE_H_
