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
#ifndef TFLITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_GEMM_H_
#define TFLITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_GEMM_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#if !defined(TFLITE_RVV_STANDALONE)
#include "tflite/kernels/cpu_backend_threadpool.h"
#include "tflite/kernels/internal/common.h"
#endif
#include "tflite/kernels/internal/optimized/rvv/rvv_common.h"

#ifndef TFLITE_RVV_UINT8_POINTWISE_PIXELS
#define TFLITE_RVV_UINT8_POINTWISE_PIXELS 4
#endif

#ifndef TFLITE_RVV_UINT8_CENTER_INPUT_SUPPORT
#define TFLITE_RVV_UINT8_CENTER_INPUT_SUPPORT 1
#endif

#if TFLITE_RVV_UINT8_POINTWISE_PIXELS < 4 || \
    TFLITE_RVV_UINT8_POINTWISE_PIXELS > 7
#error "TFLITE_RVV_UINT8_POINTWISE_PIXELS must be between 4 and 7"
#endif

namespace tflite {
namespace optimized_ops {
namespace rvv {

// Packs weights from [output_depth, input_depth] to
// [input_depth, output_depth]. The latter layout makes output channels
// contiguous and lets one RVV load feed four output pixels.
template <typename T>
inline void PackPointwiseWeights(const T* weights, int output_depth,
                                 int input_depth, T* packed_weights) {
  for (int k = 0; k < input_depth; ++k) {
    for (int m = 0; m < output_depth; ++m) {
      packed_weights[k * output_depth + m] = weights[m * input_depth + k];
    }
  }
}

// Packs [N,K] weights into consecutive [N-panel,K,N-lane] panels.  For the
// A210 FP32 LMUL8 kernel a panel contains 32 output channels, so consecutive K
// rows are 128 bytes apart instead of N*4 bytes apart.  This avoids the 4 KiB
// stride and cache-set aliasing of the ordinary [K,N] layout on N=1024 layers.
template <typename T>
inline void PackPointwiseWeightsPanel(const T* weights, int output_depth,
                                      int input_depth, int panel_channels,
                                      T* packed_weights) {
  int packed_offset = 0;
  for (int panel_start = 0; panel_start < output_depth;
       panel_start += panel_channels) {
    const int panel_width =
        std::min(panel_channels, output_depth - panel_start);
    for (int k = 0; k < input_depth; ++k) {
      for (int lane = 0; lane < panel_width; ++lane) {
        packed_weights[packed_offset++] =
            weights[(panel_start + lane) * input_depth + k];
      }
    }
  }
}

template <typename T>
inline const T* PointwisePanelChannelWeights(
    const T* packed_weights, int channel, int input_depth, int output_depth,
    int panel_channels, int* weight_k_stride) {
  const int panel_start = channel / panel_channels * panel_channels;
  const int panel_width =
      std::min(panel_channels, output_depth - panel_start);
  *weight_k_stride = panel_width;
  return packed_weights + panel_start * input_depth +
         (channel - panel_start);
}

struct DirectConv2DParams {
  int input_height;
  int input_width;
  int input_depth;
  int output_height;
  int output_width;
  int output_depth;
  int filter_height;
  int filter_width;
  int stride_height;
  int stride_width;
  int pad_height;
  int pad_width;
};

inline void DirectConv2DF32Rows(const DirectConv2DParams& params,
                                const float* input, const float* packed_weights,
                                const float* bias, float activation_min,
                                float activation_max, int output_y_start,
                                int output_y_end, float* output) {
#if defined(__riscv_vector)
  static const bool use_lmul8_tile3 =
      ReadRuntimeInt("TFLITE_RVV_DIRECT_F32_LMUL8",
                     VectorLengthBytes() == 16 ? 1 : 0) != 0;
#endif
  for (int output_y = output_y_start; output_y < output_y_end; ++output_y) {
    const int input_y_origin =
        output_y * params.stride_height - params.pad_height;
#if defined(__riscv_vector)
    if (use_lmul8_tile3) {
      // Three LMUL8 accumulators plus one LMUL8 weight vector exactly fill the
      // architectural register file.  The stem has N=32 on all target models,
      // so this halves channel-loop overhead while reusing each weight across
      // three adjacent output pixels.
      for (int output_x = 0; output_x < params.output_width; output_x += 3) {
        const int block_pixels = std::min(3, params.output_width - output_x);
        int output_channel = 0;
        while (output_channel < params.output_depth) {
          const size_t vl = __riscv_vsetvl_e32m8(
              static_cast<size_t>(params.output_depth - output_channel));
          const vfloat32m8_t initial =
              bias ? __riscv_vle32_v_f32m8(bias + output_channel, vl)
                   : __riscv_vfmv_v_f_f32m8(0.0f, vl);
          vfloat32m8_t acc0 = initial;
          vfloat32m8_t acc1 = initial;
          vfloat32m8_t acc2 = initial;
          for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
            const int input_y = input_y_origin + filter_y;
            if (input_y < 0 || input_y >= params.input_height) continue;
            for (int filter_x = 0; filter_x < params.filter_width;
                 ++filter_x) {
              const int filter_base =
                  (filter_y * params.filter_width + filter_x) *
                  params.input_depth;
              for (int input_channel = 0;
                   input_channel < params.input_depth; ++input_channel) {
                const vfloat32m8_t weights = __riscv_vle32_v_f32m8(
                    packed_weights +
                        (filter_base + input_channel) * params.output_depth +
                        output_channel,
                    vl);
                const int input_x0 = output_x * params.stride_width -
                                     params.pad_width + filter_x;
                if (input_x0 >= 0 && input_x0 < params.input_width) {
                  acc0 = __riscv_vfmacc_vf_f32m8(
                      acc0,
                      input[(input_y * params.input_width + input_x0) *
                                params.input_depth +
                            input_channel],
                      weights, vl);
                }
                const int input_x1 = input_x0 + params.stride_width;
                if (block_pixels > 1 && input_x1 >= 0 &&
                    input_x1 < params.input_width) {
                  acc1 = __riscv_vfmacc_vf_f32m8(
                      acc1,
                      input[(input_y * params.input_width + input_x1) *
                                params.input_depth +
                            input_channel],
                      weights, vl);
                }
                const int input_x2 = input_x1 + params.stride_width;
                if (block_pixels > 2 && input_x2 >= 0 &&
                    input_x2 < params.input_width) {
                  acc2 = __riscv_vfmacc_vf_f32m8(
                      acc2,
                      input[(input_y * params.input_width + input_x2) *
                                params.input_depth +
                            input_channel],
                      weights, vl);
                }
              }
            }
          }
          acc0 = __riscv_vfmax_vf_f32m8(acc0, activation_min, vl);
          acc0 = __riscv_vfmin_vf_f32m8(acc0, activation_max, vl);
          __riscv_vse32_v_f32m8(
              output +
                  (output_y * params.output_width + output_x) *
                      params.output_depth +
                  output_channel,
              acc0, vl);
          if (block_pixels > 1) {
            acc1 = __riscv_vfmax_vf_f32m8(acc1, activation_min, vl);
            acc1 = __riscv_vfmin_vf_f32m8(acc1, activation_max, vl);
            __riscv_vse32_v_f32m8(
                output +
                    (output_y * params.output_width + output_x + 1) *
                        params.output_depth +
                    output_channel,
                acc1, vl);
          }
          if (block_pixels > 2) {
            acc2 = __riscv_vfmax_vf_f32m8(acc2, activation_min, vl);
            acc2 = __riscv_vfmin_vf_f32m8(acc2, activation_max, vl);
            __riscv_vse32_v_f32m8(
                output +
                    (output_y * params.output_width + output_x + 2) *
                        params.output_depth +
                    output_channel,
                acc2, vl);
          }
          output_channel += static_cast<int>(vl);
        }
      }
      continue;
    }
    for (int output_x = 0; output_x < params.output_width; output_x += 4) {
      const int block_pixels = std::min(4, params.output_width - output_x);
      int output_channel = 0;
      while (output_channel < params.output_depth) {
        const size_t vl = __riscv_vsetvl_e32m4(
            static_cast<size_t>(params.output_depth - output_channel));
        const vfloat32m4_t initial =
            bias ? __riscv_vle32_v_f32m4(bias + output_channel, vl)
                 : __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t acc0 = initial;
        vfloat32m4_t acc1 = initial;
        vfloat32m4_t acc2 = initial;
        vfloat32m4_t acc3 = initial;
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int input_y = input_y_origin + filter_y;
          if (input_y < 0 || input_y >= params.input_height) continue;
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            const int filter_base =
                (filter_y * params.filter_width + filter_x) *
                params.input_depth;
            for (int input_channel = 0; input_channel < params.input_depth;
                 ++input_channel) {
              const vfloat32m4_t weights = __riscv_vle32_v_f32m4(
                  packed_weights +
                      (filter_base + input_channel) * params.output_depth +
                      output_channel,
                  vl);
              const int input_x0 =
                  output_x * params.stride_width - params.pad_width + filter_x;
              if (input_x0 >= 0 && input_x0 < params.input_width) {
                acc0 = __riscv_vfmacc_vf_f32m4(
                    acc0,
                    input[(input_y * params.input_width + input_x0) *
                              params.input_depth +
                          input_channel],
                    weights, vl);
              }
              const int input_x1 = input_x0 + params.stride_width;
              if (block_pixels > 1 && input_x1 >= 0 &&
                  input_x1 < params.input_width) {
                acc1 = __riscv_vfmacc_vf_f32m4(
                    acc1,
                    input[(input_y * params.input_width + input_x1) *
                              params.input_depth +
                          input_channel],
                    weights, vl);
              }
              const int input_x2 = input_x1 + params.stride_width;
              if (block_pixels > 2 && input_x2 >= 0 &&
                  input_x2 < params.input_width) {
                acc2 = __riscv_vfmacc_vf_f32m4(
                    acc2,
                    input[(input_y * params.input_width + input_x2) *
                              params.input_depth +
                          input_channel],
                    weights, vl);
              }
              const int input_x3 = input_x2 + params.stride_width;
              if (block_pixels > 3 && input_x3 >= 0 &&
                  input_x3 < params.input_width) {
                acc3 = __riscv_vfmacc_vf_f32m4(
                    acc3,
                    input[(input_y * params.input_width + input_x3) *
                              params.input_depth +
                          input_channel],
                    weights, vl);
              }
            }
          }
        }
        acc0 = __riscv_vfmax_vf_f32m4(acc0, activation_min, vl);
        acc0 = __riscv_vfmin_vf_f32m4(acc0, activation_max, vl);
        __riscv_vse32_v_f32m4(output +
                                  (output_y * params.output_width + output_x) *
                                      params.output_depth +
                                  output_channel,
                              acc0, vl);
        if (block_pixels > 1) {
          acc1 = __riscv_vfmax_vf_f32m4(acc1, activation_min, vl);
          acc1 = __riscv_vfmin_vf_f32m4(acc1, activation_max, vl);
          __riscv_vse32_v_f32m4(
              output +
                  (output_y * params.output_width + output_x + 1) *
                      params.output_depth +
                  output_channel,
              acc1, vl);
        }
        if (block_pixels > 2) {
          acc2 = __riscv_vfmax_vf_f32m4(acc2, activation_min, vl);
          acc2 = __riscv_vfmin_vf_f32m4(acc2, activation_max, vl);
          __riscv_vse32_v_f32m4(
              output +
                  (output_y * params.output_width + output_x + 2) *
                      params.output_depth +
                  output_channel,
              acc2, vl);
        }
        if (block_pixels > 3) {
          acc3 = __riscv_vfmax_vf_f32m4(acc3, activation_min, vl);
          acc3 = __riscv_vfmin_vf_f32m4(acc3, activation_max, vl);
          __riscv_vse32_v_f32m4(
              output +
                  (output_y * params.output_width + output_x + 3) *
                      params.output_depth +
                  output_channel,
              acc3, vl);
        }
        output_channel += static_cast<int>(vl);
      }
    }
#else
    for (int output_x = 0; output_x < params.output_width; ++output_x) {
      const int input_x_origin =
          output_x * params.stride_width - params.pad_width;
      for (int output_channel = 0; output_channel < params.output_depth;
           ++output_channel) {
        float acc = bias ? bias[output_channel] : 0.0f;
        for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
          const int input_y = input_y_origin + filter_y;
          if (input_y < 0 || input_y >= params.input_height) continue;
          for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
            const int input_x = input_x_origin + filter_x;
            if (input_x < 0 || input_x >= params.input_width) continue;
            const int input_base =
                (input_y * params.input_width + input_x) * params.input_depth;
            const int filter_base =
                (filter_y * params.filter_width + filter_x) *
                params.input_depth;
            for (int input_channel = 0; input_channel < params.input_depth;
                 ++input_channel) {
              acc += input[input_base + input_channel] *
                     packed_weights[(filter_base + input_channel) *
                                        params.output_depth +
                                    output_channel];
            }
          }
        }
        output[(output_y * params.output_width + output_x) *
                   params.output_depth +
               output_channel] =
            std::min(std::max(acc, activation_min), activation_max);
      }
    }
#endif
  }
}

inline void DirectConv2DF32(const DirectConv2DParams& params,
                            const float* input, const float* packed_weights,
                            const float* bias, float activation_min,
                            float activation_max, float* output) {
  DirectConv2DF32Rows(params, input, packed_weights, bias, activation_min,
                      activation_max, 0, params.output_height, output);
}

#if !defined(TFLITE_RVV_STANDALONE)
class DirectConv2DF32Task : public cpu_backend_threadpool::Task {
 public:
  DirectConv2DF32Task(const DirectConv2DParams& params, const float* input,
                      const float* packed_weights, const float* bias,
                      float activation_min, float activation_max,
                      int output_y_start, int output_y_end, float* output)
      : params_(params),
        input_(input),
        packed_weights_(packed_weights),
        bias_(bias),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_y_start_(output_y_start),
        output_y_end_(output_y_end),
        output_(output) {}

  void Run() override {
    DirectConv2DF32Rows(params_, input_, packed_weights_, bias_,
                        activation_min_, activation_max_, output_y_start_,
                        output_y_end_, output_);
  }

 private:
  const DirectConv2DParams& params_;
  const float* input_;
  const float* packed_weights_;
  const float* bias_;
  float activation_min_;
  float activation_max_;
  int output_y_start_;
  int output_y_end_;
  float* output_;
};

inline void DirectConv2DF32Threaded(const DirectConv2DParams& params,
                                    const float* input,
                                    const float* packed_weights,
                                    const float* bias, float activation_min,
                                    float activation_max, float* output,
                                    CpuBackendContext* cpu_backend_context) {
  const int thread_count =
      std::min(std::max(1, cpu_backend_context->max_num_threads()),
               params.output_height);
  if (thread_count <= 1) {
    DirectConv2DF32(params, input, packed_weights, bias, activation_min,
                    activation_max, output);
    return;
  }

  std::vector<DirectConv2DF32Task> tasks;
  tasks.reserve(thread_count);
  int output_y_start = 0;
  for (int task = 0; task < thread_count; ++task) {
    const int output_y_end =
        output_y_start +
        (params.output_height - output_y_start) / (thread_count - task);
    tasks.emplace_back(params, input, packed_weights, bias, activation_min,
                       activation_max, output_y_start, output_y_end, output);
    output_y_start = output_y_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
}
#endif

// Computes one direct-convolution output pixel. Packed weights are laid out as
// [filter_height * filter_width * input_depth, output_depth], allowing a
// contiguous vector load across output channels for every scalar input.
inline void DirectConv2DInt8PixelToInt32(const DirectConv2DParams& params,
                                         const int8_t* input,
                                         const int8_t* packed_weights,
                                         const int32_t* bias, int input_offset,
                                         int output_y, int output_x,
                                         int32_t* output) {
  const int input_y_origin =
      output_y * params.stride_height - params.pad_height;
  const int input_x_origin = output_x * params.stride_width - params.pad_width;
  int output_channel = 0;
#if defined(__riscv_vector)
  while (output_channel < params.output_depth) {
    const size_t vl = __riscv_vsetvl_e16m2(
        static_cast<size_t>(params.output_depth - output_channel));
    vint32m4_t acc = bias ? __riscv_vle32_v_i32m4(bias + output_channel, vl)
                          : __riscv_vmv_v_x_i32m4(0, vl);
    for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
      const int input_y = input_y_origin + filter_y;
      if (input_y < 0 || input_y >= params.input_height) continue;
      for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
        const int input_x = input_x_origin + filter_x;
        if (input_x < 0 || input_x >= params.input_width) continue;
        const int input_base =
            (input_y * params.input_width + input_x) * params.input_depth;
        const int filter_base =
            (filter_y * params.filter_width + filter_x) * params.input_depth;
        for (int input_channel = 0; input_channel < params.input_depth;
             ++input_channel) {
          const vint8m1_t weights8 = __riscv_vle8_v_i8m1(
              packed_weights +
                  (filter_base + input_channel) * params.output_depth +
                  output_channel,
              vl);
          const vint16m2_t weights16 = __riscv_vsext_vf2_i16m2(weights8, vl);
          const int16_t input_value = static_cast<int16_t>(
              static_cast<int>(input[input_base + input_channel]) +
              input_offset);
          acc = __riscv_vwmacc_vx_i32m4(acc, input_value, weights16, vl);
        }
      }
    }
    __riscv_vse32_v_i32m4(output + output_channel, acc, vl);
    output_channel += static_cast<int>(vl);
  }
#else
  for (; output_channel < params.output_depth; ++output_channel) {
    int32_t acc = bias ? bias[output_channel] : 0;
    for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
      const int input_y = input_y_origin + filter_y;
      if (input_y < 0 || input_y >= params.input_height) continue;
      for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
        const int input_x = input_x_origin + filter_x;
        if (input_x < 0 || input_x >= params.input_width) continue;
        const int input_base =
            (input_y * params.input_width + input_x) * params.input_depth;
        const int filter_base =
            (filter_y * params.filter_width + filter_x) * params.input_depth;
        for (int input_channel = 0; input_channel < params.input_depth;
             ++input_channel) {
          const int input_value =
              input[input_base + input_channel] + input_offset;
          const int filter_value =
              packed_weights[(filter_base + input_channel) *
                                 params.output_depth +
                             output_channel];
          acc += input_value * filter_value;
        }
      }
    }
    output[output_channel] = acc;
  }
#endif
}

inline int DirectQuantPixelBlock() {
  static const int configured = ReadRuntimeInt(
      "TFLITE_RVV_DIRECT_QUANT_PIXELS", VectorLengthBytes() == 16 ? 6 : 4);
  return configured == 6 ? 6 : 4;
}

// Computes up to six horizontally adjacent output pixels while sharing each
// packed-weight vector load. This is especially valuable for the 224x224
// stride-two stem convolution, whose input depth is only three.
inline void DirectConv2DInt8PixelBlockToInt32(
    const DirectConv2DParams& params, const int8_t* input,
    const int8_t* packed_weights, const int32_t* bias, int input_offset,
    int output_y, int output_x_start, int block_pixels, int32_t* output) {
#if defined(__riscv_vector)
  const int input_y_origin =
      output_y * params.stride_height - params.pad_height;
  int output_channel = 0;
  while (output_channel < params.output_depth) {
    const size_t vl = __riscv_vsetvl_e16m2(
        static_cast<size_t>(params.output_depth - output_channel));
    const vint32m4_t initial =
        bias ? __riscv_vle32_v_i32m4(bias + output_channel, vl)
             : __riscv_vmv_v_x_i32m4(0, vl);
    vint32m4_t acc0 = initial;
    vint32m4_t acc1 = initial;
    vint32m4_t acc2 = initial;
    vint32m4_t acc3 = initial;
    vint32m4_t acc4 = initial;
    vint32m4_t acc5 = initial;
    for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
      const int input_y = input_y_origin + filter_y;
      if (input_y < 0 || input_y >= params.input_height) continue;
      for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
        const int filter_base =
            (filter_y * params.filter_width + filter_x) * params.input_depth;
        for (int input_channel = 0; input_channel < params.input_depth;
             ++input_channel) {
          const vint8m1_t weights8 = __riscv_vle8_v_i8m1(
              packed_weights +
                  (filter_base + input_channel) * params.output_depth +
                  output_channel,
              vl);
          const vint16m2_t weights16 = __riscv_vsext_vf2_i16m2(weights8, vl);
          const int input_x0 = output_x_start * params.stride_width -
                               params.pad_width + filter_x;
          if (input_x0 >= 0 && input_x0 < params.input_width) {
            const int16_t input0 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x0) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc0 = __riscv_vwmacc_vx_i32m4(acc0, input0, weights16, vl);
          }
          const int input_x1 = input_x0 + params.stride_width;
          if (block_pixels > 1 && input_x1 >= 0 &&
              input_x1 < params.input_width) {
            const int16_t input1 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x1) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc1 = __riscv_vwmacc_vx_i32m4(acc1, input1, weights16, vl);
          }
          const int input_x2 = input_x1 + params.stride_width;
          if (block_pixels > 2 && input_x2 >= 0 &&
              input_x2 < params.input_width) {
            const int16_t input2 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x2) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc2 = __riscv_vwmacc_vx_i32m4(acc2, input2, weights16, vl);
          }
          const int input_x3 = input_x2 + params.stride_width;
          if (block_pixels > 3 && input_x3 >= 0 &&
              input_x3 < params.input_width) {
            const int16_t input3 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x3) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc3 = __riscv_vwmacc_vx_i32m4(acc3, input3, weights16, vl);
          }
          const int input_x4 = input_x3 + params.stride_width;
          if (block_pixels > 4 && input_x4 >= 0 &&
              input_x4 < params.input_width) {
            const int16_t input4 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x4) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc4 = __riscv_vwmacc_vx_i32m4(acc4, input4, weights16, vl);
          }
          const int input_x5 = input_x4 + params.stride_width;
          if (block_pixels > 5 && input_x5 >= 0 &&
              input_x5 < params.input_width) {
            const int16_t input5 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x5) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc5 = __riscv_vwmacc_vx_i32m4(acc5, input5, weights16, vl);
          }
        }
      }
    }
    __riscv_vse32_v_i32m4(output + output_channel, acc0, vl);
    if (block_pixels > 1) {
      __riscv_vse32_v_i32m4(output + params.output_depth + output_channel, acc1,
                            vl);
    }
    if (block_pixels > 2) {
      __riscv_vse32_v_i32m4(output + 2 * params.output_depth + output_channel,
                            acc2, vl);
    }
    if (block_pixels > 3) {
      __riscv_vse32_v_i32m4(output + 3 * params.output_depth + output_channel,
                            acc3, vl);
    }
    if (block_pixels > 4) {
      __riscv_vse32_v_i32m4(output + 4 * params.output_depth + output_channel,
                            acc4, vl);
    }
    if (block_pixels > 5) {
      __riscv_vse32_v_i32m4(output + 5 * params.output_depth + output_channel,
                            acc5, vl);
    }
    output_channel += static_cast<int>(vl);
  }
#else
  for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
    DirectConv2DInt8PixelToInt32(params, input, packed_weights, bias,
                                 input_offset, output_y,
                                 output_x_start + block_pixel,
                                 output + block_pixel * params.output_depth);
  }
#endif
}

inline void DirectConv2DInt8ToInt32(const DirectConv2DParams& params,
                                    const int8_t* input,
                                    const int8_t* packed_weights,
                                    const int32_t* bias, int input_offset,
                                    int32_t* output) {
  const int pixel_block = DirectQuantPixelBlock();
  for (int output_y = 0; output_y < params.output_height; ++output_y) {
    for (int output_x = 0; output_x < params.output_width;
         output_x += pixel_block) {
      const int block_pixels =
          std::min(pixel_block, params.output_width - output_x);
      DirectConv2DInt8PixelBlockToInt32(
          params, input, packed_weights, bias, input_offset, output_y, output_x,
          block_pixels,
          output + (output_y * params.output_width + output_x) *
                       params.output_depth);
    }
  }
}

inline void DirectConv2DUInt8PixelToInt32(const DirectConv2DParams& params,
                                          const uint8_t* input,
                                          const uint8_t* packed_weights,
                                          const int32_t* bias, int input_offset,
                                          int filter_offset, int output_y,
                                          int output_x, int32_t* output) {
  const int input_y_origin =
      output_y * params.stride_height - params.pad_height;
  const int input_x_origin = output_x * params.stride_width - params.pad_width;
  int output_channel = 0;
#if defined(__riscv_vector)
  while (output_channel < params.output_depth) {
    const size_t vl = __riscv_vsetvl_e16m2(
        static_cast<size_t>(params.output_depth - output_channel));
    vint32m4_t acc = bias ? __riscv_vle32_v_i32m4(bias + output_channel, vl)
                          : __riscv_vmv_v_x_i32m4(0, vl);
    for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
      const int input_y = input_y_origin + filter_y;
      if (input_y < 0 || input_y >= params.input_height) continue;
      for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
        const int input_x = input_x_origin + filter_x;
        if (input_x < 0 || input_x >= params.input_width) continue;
        const int input_base =
            (input_y * params.input_width + input_x) * params.input_depth;
        const int filter_base =
            (filter_y * params.filter_width + filter_x) * params.input_depth;
        for (int input_channel = 0; input_channel < params.input_depth;
             ++input_channel) {
          const vuint8m1_t weights8 = __riscv_vle8_v_u8m1(
              packed_weights +
                  (filter_base + input_channel) * params.output_depth +
                  output_channel,
              vl);
          const vuint16m2_t weights_u16 = __riscv_vzext_vf2_u16m2(weights8, vl);
          vint16m2_t weights16 =
              __riscv_vreinterpret_v_u16m2_i16m2(weights_u16);
          if (filter_offset != 0) {
            weights16 = __riscv_vadd_vx_i16m2(
                weights16, static_cast<int16_t>(filter_offset), vl);
          }
          const int16_t input_value = static_cast<int16_t>(
              static_cast<int>(input[input_base + input_channel]) +
              input_offset);
          acc = __riscv_vwmacc_vx_i32m4(acc, input_value, weights16, vl);
        }
      }
    }
    __riscv_vse32_v_i32m4(output + output_channel, acc, vl);
    output_channel += static_cast<int>(vl);
  }
#else
  for (; output_channel < params.output_depth; ++output_channel) {
    int32_t acc = bias ? bias[output_channel] : 0;
    for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
      const int input_y = input_y_origin + filter_y;
      if (input_y < 0 || input_y >= params.input_height) continue;
      for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
        const int input_x = input_x_origin + filter_x;
        if (input_x < 0 || input_x >= params.input_width) continue;
        const int input_base =
            (input_y * params.input_width + input_x) * params.input_depth;
        const int filter_base =
            (filter_y * params.filter_width + filter_x) * params.input_depth;
        for (int input_channel = 0; input_channel < params.input_depth;
             ++input_channel) {
          const int input_value =
              input[input_base + input_channel] + input_offset;
          const int filter_value =
              packed_weights[(filter_base + input_channel) *
                                 params.output_depth +
                             output_channel] +
              filter_offset;
          acc += input_value * filter_value;
        }
      }
    }
    output[output_channel] = acc;
  }
#endif
}

inline void DirectConv2DUInt8PixelBlockToInt32(
    const DirectConv2DParams& params, const uint8_t* input,
    const uint8_t* packed_weights, const int32_t* bias, int input_offset,
    int filter_offset, int output_y, int output_x_start, int block_pixels,
    int32_t* output) {
#if defined(__riscv_vector)
  const int input_y_origin =
      output_y * params.stride_height - params.pad_height;
  int output_channel = 0;
  while (output_channel < params.output_depth) {
    const size_t vl = __riscv_vsetvl_e16m2(
        static_cast<size_t>(params.output_depth - output_channel));
    const vint32m4_t initial =
        bias ? __riscv_vle32_v_i32m4(bias + output_channel, vl)
             : __riscv_vmv_v_x_i32m4(0, vl);
    vint32m4_t acc0 = initial;
    vint32m4_t acc1 = initial;
    vint32m4_t acc2 = initial;
    vint32m4_t acc3 = initial;
    vint32m4_t acc4 = initial;
    vint32m4_t acc5 = initial;
    for (int filter_y = 0; filter_y < params.filter_height; ++filter_y) {
      const int input_y = input_y_origin + filter_y;
      if (input_y < 0 || input_y >= params.input_height) continue;
      for (int filter_x = 0; filter_x < params.filter_width; ++filter_x) {
        const int filter_base =
            (filter_y * params.filter_width + filter_x) * params.input_depth;
        for (int input_channel = 0; input_channel < params.input_depth;
             ++input_channel) {
          const vuint8m1_t weights8 = __riscv_vle8_v_u8m1(
              packed_weights +
                  (filter_base + input_channel) * params.output_depth +
                  output_channel,
              vl);
          const vuint16m2_t weights_u16 = __riscv_vzext_vf2_u16m2(weights8, vl);
          vint16m2_t weights16 =
              __riscv_vreinterpret_v_u16m2_i16m2(weights_u16);
          if (filter_offset != 0) {
            weights16 = __riscv_vadd_vx_i16m2(
                weights16, static_cast<int16_t>(filter_offset), vl);
          }
          const int input_x0 = output_x_start * params.stride_width -
                               params.pad_width + filter_x;
          if (input_x0 >= 0 && input_x0 < params.input_width) {
            const int16_t input0 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x0) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc0 = __riscv_vwmacc_vx_i32m4(acc0, input0, weights16, vl);
          }
          const int input_x1 = input_x0 + params.stride_width;
          if (block_pixels > 1 && input_x1 >= 0 &&
              input_x1 < params.input_width) {
            const int16_t input1 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x1) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc1 = __riscv_vwmacc_vx_i32m4(acc1, input1, weights16, vl);
          }
          const int input_x2 = input_x1 + params.stride_width;
          if (block_pixels > 2 && input_x2 >= 0 &&
              input_x2 < params.input_width) {
            const int16_t input2 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x2) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc2 = __riscv_vwmacc_vx_i32m4(acc2, input2, weights16, vl);
          }
          const int input_x3 = input_x2 + params.stride_width;
          if (block_pixels > 3 && input_x3 >= 0 &&
              input_x3 < params.input_width) {
            const int16_t input3 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x3) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc3 = __riscv_vwmacc_vx_i32m4(acc3, input3, weights16, vl);
          }
          const int input_x4 = input_x3 + params.stride_width;
          if (block_pixels > 4 && input_x4 >= 0 &&
              input_x4 < params.input_width) {
            const int16_t input4 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x4) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc4 = __riscv_vwmacc_vx_i32m4(acc4, input4, weights16, vl);
          }
          const int input_x5 = input_x4 + params.stride_width;
          if (block_pixels > 5 && input_x5 >= 0 &&
              input_x5 < params.input_width) {
            const int16_t input5 = static_cast<int16_t>(
                static_cast<int>(
                    input[(input_y * params.input_width + input_x5) *
                              params.input_depth +
                          input_channel]) +
                input_offset);
            acc5 = __riscv_vwmacc_vx_i32m4(acc5, input5, weights16, vl);
          }
        }
      }
    }
    __riscv_vse32_v_i32m4(output + output_channel, acc0, vl);
    if (block_pixels > 1) {
      __riscv_vse32_v_i32m4(output + params.output_depth + output_channel, acc1,
                            vl);
    }
    if (block_pixels > 2) {
      __riscv_vse32_v_i32m4(output + 2 * params.output_depth + output_channel,
                            acc2, vl);
    }
    if (block_pixels > 3) {
      __riscv_vse32_v_i32m4(output + 3 * params.output_depth + output_channel,
                            acc3, vl);
    }
    if (block_pixels > 4) {
      __riscv_vse32_v_i32m4(output + 4 * params.output_depth + output_channel,
                            acc4, vl);
    }
    if (block_pixels > 5) {
      __riscv_vse32_v_i32m4(output + 5 * params.output_depth + output_channel,
                            acc5, vl);
    }
    output_channel += static_cast<int>(vl);
  }
#else
  for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
    DirectConv2DUInt8PixelToInt32(params, input, packed_weights, bias,
                                  input_offset, filter_offset, output_y,
                                  output_x_start + block_pixel,
                                  output + block_pixel * params.output_depth);
  }
#endif
}

inline void DirectConv2DUInt8ToInt32(const DirectConv2DParams& params,
                                     const uint8_t* input,
                                     const uint8_t* packed_weights,
                                     const int32_t* bias, int input_offset,
                                     int filter_offset, int32_t* output) {
  const int pixel_block = DirectQuantPixelBlock();
  for (int output_y = 0; output_y < params.output_height; ++output_y) {
    for (int output_x = 0; output_x < params.output_width;
         output_x += pixel_block) {
      const int block_pixels =
          std::min(pixel_block, params.output_width - output_x);
      DirectConv2DUInt8PixelBlockToInt32(
          params, input, packed_weights, bias, input_offset, filter_offset,
          output_y, output_x, block_pixels,
          output + (output_y * params.output_width + output_x) *
                       params.output_depth);
    }
  }
}

#if !defined(TFLITE_RVV_STANDALONE)
inline void DirectConv2DInt8Rows(
    const DirectConv2DParams& params, const int8_t* input,
    const int8_t* packed_weights, const int32_t* bias, int input_offset,
    const int32_t* output_multiplier, const int* output_shift,
    int output_offset, int activation_min, int activation_max,
    int output_y_start, int output_y_end, int8_t* output) {
  const int pixel_block = DirectQuantPixelBlock();
  std::vector<int32_t> accumulators(pixel_block * params.output_depth);
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  const bool use_vector_requant = GetRuntimeConfig().vector_requant_enabled;
  const unsigned long previous_rounding_mode =
      use_vector_requant ? SetRvvRoundToNearestUp() : 0;
#endif
  for (int output_y = output_y_start; output_y < output_y_end; ++output_y) {
    for (int output_x = 0; output_x < params.output_width;
         output_x += pixel_block) {
      const int block_pixels =
          std::min(pixel_block, params.output_width - output_x);
      DirectConv2DInt8PixelBlockToInt32(params, input, packed_weights, bias,
                                        input_offset, output_y, output_x,
                                        block_pixels, accumulators.data());
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
      if (use_vector_requant) {
        RequantizeInt8PerChannelExactRvv(
            accumulators.data(), block_pixels, params.output_depth,
            output_multiplier, output_shift, output_offset, activation_min,
            activation_max,
            output + (output_y * params.output_width + output_x) *
                         params.output_depth,
            false);
        continue;
      }
#endif
      for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
        int8_t* output_ptr =
            output + (output_y * params.output_width + output_x + block_pixel) *
                         params.output_depth;
        for (int output_channel = 0; output_channel < params.output_depth;
             ++output_channel) {
          int32_t value = MultiplyByQuantizedMultiplierExact(
              accumulators[block_pixel * params.output_depth + output_channel],
              output_multiplier[output_channel], output_shift[output_channel]);
          value += output_offset;
          value = std::max(value, activation_min);
          value = std::min(value, activation_max);
          output_ptr[output_channel] = static_cast<int8_t>(value);
        }
      }
    }
  }
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  if (use_vector_requant) {
    RestoreRvvRoundingMode(previous_rounding_mode);
  }
#endif
}

class DirectConv2DInt8Task : public cpu_backend_threadpool::Task {
 public:
  DirectConv2DInt8Task(const DirectConv2DParams& params, const int8_t* input,
                       const int8_t* packed_weights, const int32_t* bias,
                       int input_offset, const int32_t* output_multiplier,
                       const int* output_shift, int output_offset,
                       int activation_min, int activation_max,
                       int output_y_start, int output_y_end, int8_t* output)
      : params_(params),
        input_(input),
        packed_weights_(packed_weights),
        bias_(bias),
        input_offset_(input_offset),
        output_multiplier_(output_multiplier),
        output_shift_(output_shift),
        output_offset_(output_offset),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_y_start_(output_y_start),
        output_y_end_(output_y_end),
        output_(output) {}

  void Run() override {
    DirectConv2DInt8Rows(params_, input_, packed_weights_, bias_, input_offset_,
                         output_multiplier_, output_shift_, output_offset_,
                         activation_min_, activation_max_, output_y_start_,
                         output_y_end_, output_);
  }

 private:
  const DirectConv2DParams& params_;
  const int8_t* input_;
  const int8_t* packed_weights_;
  const int32_t* bias_;
  int input_offset_;
  const int32_t* output_multiplier_;
  const int* output_shift_;
  int output_offset_;
  int activation_min_;
  int activation_max_;
  int output_y_start_;
  int output_y_end_;
  int8_t* output_;
};

inline void DirectConv2DInt8Threaded(
    const DirectConv2DParams& params, const int8_t* input,
    const int8_t* packed_weights, const int32_t* bias, int input_offset,
    const int32_t* output_multiplier, const int* output_shift,
    int output_offset, int activation_min, int activation_max, int8_t* output,
    CpuBackendContext* cpu_backend_context) {
  const int thread_count =
      std::min(std::max(1, cpu_backend_context->max_num_threads()),
               params.output_height);
  if (thread_count <= 1) {
    DirectConv2DInt8Rows(params, input, packed_weights, bias, input_offset,
                         output_multiplier, output_shift, output_offset,
                         activation_min, activation_max, 0,
                         params.output_height, output);
    return;
  }

  std::vector<DirectConv2DInt8Task> tasks;
  tasks.reserve(thread_count);
  int output_y_start = 0;
  for (int task = 0; task < thread_count; ++task) {
    const int output_y_end =
        output_y_start +
        (params.output_height - output_y_start) / (thread_count - task);
    tasks.emplace_back(params, input, packed_weights, bias, input_offset,
                       output_multiplier, output_shift, output_offset,
                       activation_min, activation_max, output_y_start,
                       output_y_end, output);
    output_y_start = output_y_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
}

inline void DirectConv2DUInt8Rows(
    const DirectConv2DParams& params, const uint8_t* input,
    const uint8_t* packed_weights, const int32_t* bias, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max,
    int output_y_start, int output_y_end, uint8_t* output) {
  const int pixel_block = DirectQuantPixelBlock();
  std::vector<int32_t> accumulators(pixel_block * params.output_depth);
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  const bool use_vector_requant = GetRuntimeConfig().vector_requant_enabled;
  const unsigned long previous_rounding_mode =
      use_vector_requant ? SetRvvRoundToNearestUp() : 0;
#endif
  for (int output_y = output_y_start; output_y < output_y_end; ++output_y) {
    for (int output_x = 0; output_x < params.output_width;
         output_x += pixel_block) {
      const int block_pixels =
          std::min(pixel_block, params.output_width - output_x);
      DirectConv2DUInt8PixelBlockToInt32(
          params, input, packed_weights, bias, input_offset, filter_offset,
          output_y, output_x, block_pixels, accumulators.data());
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
      if (use_vector_requant) {
        RequantizeUInt8ExactRvv(
            accumulators.data(), block_pixels * params.output_depth,
            output_multiplier, output_shift, output_offset, activation_min,
            activation_max,
            output + (output_y * params.output_width + output_x) *
                         params.output_depth,
            false);
        continue;
      }
#endif
      for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
        uint8_t* output_ptr =
            output + (output_y * params.output_width + output_x + block_pixel) *
                         params.output_depth;
        for (int output_channel = 0; output_channel < params.output_depth;
             ++output_channel) {
          int32_t value = MultiplyByQuantizedMultiplierExact(
              accumulators[block_pixel * params.output_depth + output_channel],
              output_multiplier, output_shift);
          value += output_offset;
          value = std::max(value, activation_min);
          value = std::min(value, activation_max);
          output_ptr[output_channel] = static_cast<uint8_t>(value);
        }
      }
    }
  }
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  if (use_vector_requant) {
    RestoreRvvRoundingMode(previous_rounding_mode);
  }
#endif
}

class DirectConv2DUInt8Task : public cpu_backend_threadpool::Task {
 public:
  DirectConv2DUInt8Task(const DirectConv2DParams& params, const uint8_t* input,
                        const uint8_t* packed_weights, const int32_t* bias,
                        int input_offset, int filter_offset,
                        int32_t output_multiplier, int output_shift,
                        int output_offset, int activation_min,
                        int activation_max, int output_y_start,
                        int output_y_end, uint8_t* output)
      : params_(params),
        input_(input),
        packed_weights_(packed_weights),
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
    DirectConv2DUInt8Rows(
        params_, input_, packed_weights_, bias_, input_offset_, filter_offset_,
        output_multiplier_, output_shift_, output_offset_, activation_min_,
        activation_max_, output_y_start_, output_y_end_, output_);
  }

 private:
  const DirectConv2DParams& params_;
  const uint8_t* input_;
  const uint8_t* packed_weights_;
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

inline void DirectConv2DUInt8Threaded(
    const DirectConv2DParams& params, const uint8_t* input,
    const uint8_t* packed_weights, const int32_t* bias, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max, uint8_t* output,
    CpuBackendContext* cpu_backend_context) {
  const int thread_count =
      std::min(std::max(1, cpu_backend_context->max_num_threads()),
               params.output_height);
  if (thread_count <= 1) {
    DirectConv2DUInt8Rows(params, input, packed_weights, bias, input_offset,
                          filter_offset, output_multiplier, output_shift,
                          output_offset, activation_min, activation_max, 0,
                          params.output_height, output);
    return;
  }

  std::vector<DirectConv2DUInt8Task> tasks;
  tasks.reserve(thread_count);
  int output_y_start = 0;
  for (int task = 0; task < thread_count; ++task) {
    const int output_y_end =
        output_y_start +
        (params.output_height - output_y_start) / (thread_count - task);
    tasks.emplace_back(params, input, packed_weights, bias, input_offset,
                       filter_offset, output_multiplier, output_shift,
                       output_offset, activation_min, activation_max,
                       output_y_start, output_y_end, output);
    output_y_start = output_y_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
}
#endif

// Computes a pointwise convolution represented as:
//   input:          [pixel_count, input_depth]
//   packed_weights: [input_depth, output_depth]
//   output:         [pixel_count, output_depth]
// Four pixels are accumulated together to amortize packed-weight loads.
inline void PointwiseConvF32Tile8(const float* input,
                                  const float* packed_weights,
                                  const float* bias, int pixel_count,
                                  int input_depth, int output_depth,
                                  float activation_min, float activation_max,
                                  float* output) {
#if defined(__riscv_vector)
  int pixel = 0;
  const int eight_pixel_limit = pixel_count - pixel_count % 8;
  const int prefetch_distance = GetRuntimeConfig().pointwise_prefetch_distance;
  for (; pixel < eight_pixel_limit; pixel += 8) {
    int channel = 0;
    while (channel < output_depth) {
      const size_t vl =
          __riscv_vsetvl_e32m2(static_cast<size_t>(output_depth - channel));
      const vfloat32m2_t initial =
          bias ? __riscv_vle32_v_f32m2(bias + channel, vl)
               : __riscv_vfmv_v_f_f32m2(0.0f, vl);
      vfloat32m2_t acc0 = initial;
      vfloat32m2_t acc1 = initial;
      vfloat32m2_t acc2 = initial;
      vfloat32m2_t acc3 = initial;
      vfloat32m2_t acc4 = initial;
      vfloat32m2_t acc5 = initial;
      vfloat32m2_t acc6 = initial;
      vfloat32m2_t acc7 = initial;
      auto accumulate_k = [&](int k) {
        if (prefetch_distance > 0 && k + prefetch_distance < input_depth) {
          __builtin_prefetch(
              packed_weights + (k + prefetch_distance) * output_depth + channel,
              0, 3);
        }
        const vfloat32m2_t weights = __riscv_vle32_v_f32m2(
            packed_weights + k * output_depth + channel, vl);
        acc0 = __riscv_vfmacc_vf_f32m2(
            acc0, input[(pixel + 0) * input_depth + k], weights, vl);
        acc1 = __riscv_vfmacc_vf_f32m2(
            acc1, input[(pixel + 1) * input_depth + k], weights, vl);
        acc2 = __riscv_vfmacc_vf_f32m2(
            acc2, input[(pixel + 2) * input_depth + k], weights, vl);
        acc3 = __riscv_vfmacc_vf_f32m2(
            acc3, input[(pixel + 3) * input_depth + k], weights, vl);
        acc4 = __riscv_vfmacc_vf_f32m2(
            acc4, input[(pixel + 4) * input_depth + k], weights, vl);
        acc5 = __riscv_vfmacc_vf_f32m2(
            acc5, input[(pixel + 5) * input_depth + k], weights, vl);
        acc6 = __riscv_vfmacc_vf_f32m2(
            acc6, input[(pixel + 6) * input_depth + k], weights, vl);
        acc7 = __riscv_vfmacc_vf_f32m2(
            acc7, input[(pixel + 7) * input_depth + k], weights, vl);
      };
      int k = 0;
      if (GetRuntimeConfig().pointwise_k_unroll == 2) {
        for (; k + 1 < input_depth; k += 2) {
          accumulate_k(k);
          accumulate_k(k + 1);
        }
      }
      for (; k < input_depth; ++k) {
        accumulate_k(k);
      }
      acc0 = __riscv_vfmax_vf_f32m2(acc0, activation_min, vl);
      acc1 = __riscv_vfmax_vf_f32m2(acc1, activation_min, vl);
      acc2 = __riscv_vfmax_vf_f32m2(acc2, activation_min, vl);
      acc3 = __riscv_vfmax_vf_f32m2(acc3, activation_min, vl);
      acc4 = __riscv_vfmax_vf_f32m2(acc4, activation_min, vl);
      acc5 = __riscv_vfmax_vf_f32m2(acc5, activation_min, vl);
      acc6 = __riscv_vfmax_vf_f32m2(acc6, activation_min, vl);
      acc7 = __riscv_vfmax_vf_f32m2(acc7, activation_min, vl);
      acc0 = __riscv_vfmin_vf_f32m2(acc0, activation_max, vl);
      acc1 = __riscv_vfmin_vf_f32m2(acc1, activation_max, vl);
      acc2 = __riscv_vfmin_vf_f32m2(acc2, activation_max, vl);
      acc3 = __riscv_vfmin_vf_f32m2(acc3, activation_max, vl);
      acc4 = __riscv_vfmin_vf_f32m2(acc4, activation_max, vl);
      acc5 = __riscv_vfmin_vf_f32m2(acc5, activation_max, vl);
      acc6 = __riscv_vfmin_vf_f32m2(acc6, activation_max, vl);
      acc7 = __riscv_vfmin_vf_f32m2(acc7, activation_max, vl);
      __riscv_vse32_v_f32m2(output + (pixel + 0) * output_depth + channel, acc0,
                            vl);
      __riscv_vse32_v_f32m2(output + (pixel + 1) * output_depth + channel, acc1,
                            vl);
      __riscv_vse32_v_f32m2(output + (pixel + 2) * output_depth + channel, acc2,
                            vl);
      __riscv_vse32_v_f32m2(output + (pixel + 3) * output_depth + channel, acc3,
                            vl);
      __riscv_vse32_v_f32m2(output + (pixel + 4) * output_depth + channel, acc4,
                            vl);
      __riscv_vse32_v_f32m2(output + (pixel + 5) * output_depth + channel, acc5,
                            vl);
      __riscv_vse32_v_f32m2(output + (pixel + 6) * output_depth + channel, acc6,
                            vl);
      __riscv_vse32_v_f32m2(output + (pixel + 7) * output_depth + channel, acc7,
                            vl);
      channel += static_cast<int>(vl);
    }
  }
  for (; pixel < pixel_count; ++pixel) {
    int channel = 0;
    while (channel < output_depth) {
      const size_t vl =
          __riscv_vsetvl_e32m2(static_cast<size_t>(output_depth - channel));
      vfloat32m2_t acc = bias ? __riscv_vle32_v_f32m2(bias + channel, vl)
                              : __riscv_vfmv_v_f_f32m2(0.0f, vl);
      for (int k = 0; k < input_depth; ++k) {
        const vfloat32m2_t weights = __riscv_vle32_v_f32m2(
            packed_weights + k * output_depth + channel, vl);
        acc = __riscv_vfmacc_vf_f32m2(acc, input[pixel * input_depth + k],
                                      weights, vl);
      }
      acc = __riscv_vfmax_vf_f32m2(acc, activation_min, vl);
      acc = __riscv_vfmin_vf_f32m2(acc, activation_max, vl);
      __riscv_vse32_v_f32m2(output + pixel * output_depth + channel, acc, vl);
      channel += static_cast<int>(vl);
    }
  }
#else
  for (int pixel = 0; pixel < pixel_count; ++pixel) {
    for (int channel = 0; channel < output_depth; ++channel) {
      float acc = bias ? bias[channel] : 0.0f;
      for (int k = 0; k < input_depth; ++k) {
        acc += input[pixel * input_depth + k] *
               packed_weights[k * output_depth + channel];
      }
      output[pixel * output_depth + channel] =
          std::min(std::max(acc, activation_min), activation_max);
    }
  }
#endif
}

__attribute__((noinline)) inline int SelectPointwiseF32KBlock(
    int pixel_count, int input_depth, int output_depth) {
  const int configured = GetRuntimeConfig().pointwise_k_block;
  if (configured == -2) return input_depth;
  if (configured >= 0) return configured;
  if (VectorLengthBytes() == 16) {
    // Once weights are packed into 32-channel panels, larger K slabs win on
    // the A210 MobileNet-style wide projections.  The old K=16/64 choices
    // were needed to contain the [K,N] cache-set conflicts; with a contiguous
    // panel they only multiply partial-output load/store traffic.  Keep this
    // shape based so unrelated V2/EfficientNet projections retain their
    // measured automatic choices, and disabling panel packing restores the
    // original policy.
    const bool use_panel_k128 =
        GetRuntimeConfig().f32_panel_pack_enabled &&
        GetRuntimeConfig().pointwise_tile == 4 &&
        output_depth % static_cast<int>(2 * VectorLengthBytes()) == 0;
    if (use_panel_k128) {
      if (pixel_count == 784 && output_depth == 256 &&
          (input_depth == 128 || input_depth == 256)) {
        return input_depth;
      }
      if (pixel_count == 196 && output_depth == 512 &&
          (input_depth == 256 || input_depth == 512)) {
        // GCC folds both input-depth cases to the same K=256 return and makes
        // this selector twelve bytes shorter than the previous K=128 policy.
        // Keep those twelve bytes here so every later quantized hot loop keeps
        // its measured address/alignment.  These three architectural NOPs run
        // only for the five target layers and are negligible beside K=512.
#if defined(__riscv)
#if defined(PointwiseConvUInt8Threaded)
        asm volatile(".4byte 0x00000013\n\t"
                     ".4byte 0x00000013\n\t"
                     ".4byte 0x00000013");
#else
        asm volatile(".4byte 0x00000013\n\t"
                     ".4byte 0x00000013\n\t"
                     ".2byte 0x0001");
#endif
#endif
        return 256;
      }
      if (pixel_count == 49 && output_depth == 1024 &&
          (input_depth == 512 || input_depth == 1024)) {
        return 128;
      }
    }
    // LMUL=8 doubles the output-channel span relative to the LMUL=4 cache
    // kernel.  A210 profiles therefore favor smaller K slabs for these hot
    // MobileNetV1 projections: the wider weight stream stays in the private
    // cache and partial-output traffic is still small at M=49/196.  Keep the
    // gate exact so other VLENs and unrelated shapes retain their established
    // defaults.
    if (pixel_count == 49 && output_depth == 1024 &&
        (input_depth == 512 || input_depth == 1024)) {
      return 16;
    }
    if (pixel_count == 196 && input_depth == 256 && output_depth == 512) {
      return 16;
    }
    // At this spatial size, the LMUL=8 cache kernel avoids twice as many
    // weight-vector instructions as the unblocked LMUL=4 path without making
    // the partial-output traffic significant.
    if (pixel_count == 3136 && input_depth == 128 && output_depth == 128) {
      return 128;
    }
  }
  if (VectorLengthBytes() != 16 || pixel_count >= 2048) {
    return 0;
  }
  // Classifier heads have too few pixel tiles to occupy the A210 cores. A
  // small K block selects the channel-partitioned kernel and bounds each
  // worker's weight/input working set.
  if (pixel_count <= 4) {
    return input_depth >= 128 && output_depth >= 256 ? 16 : 0;
  }
  const int64_t weight_elements =
      static_cast<int64_t>(input_depth) * output_depth;
  if (pixel_count >= 512) {
    return weight_elements >= 32768 ? 64 : 0;
  }
  if (pixel_count >= 128) {
    // These shapes exceed the private L1 when a worker traverses all of K.
    // Keep the input slab resident while each worker advances over its
    // disjoint output-channel slice.
    if (input_depth >= 512 && output_depth >= 512) return 16;
    if (input_depth <= 112 && output_depth >= 384) return 128;
    if (input_depth >= 256 && output_depth >= 256) return 32;
    if (input_depth >= 128) return 128;
    return 0;
  }
  // Small-spatial wide projections reuse their packed output panel better at
  // K=128 on A210.  This covers EfficientNet-Lite0's K=192/N=1152 tail
  // expansions and K=320/N=1280 head while retaining the existing exact
  // classifier and large-spatial policies above.
  if (output_depth >= 1024 && input_depth <= 320) return 128;
  return input_depth >= 128 ? 128 : 0;
}

inline bool UsePointwiseF32KUnroll2(int input_depth, int output_depth) {
  const int configured = GetRuntimeConfig().pointwise_k_unroll;
  if (configured >= 0) return configured == 2;
  // A210 benefits on wide identity/doubling projections. The same scheduling
  // increases register/cache pressure on MobileNetV2 and EfficientNet expand,
  // project, and head shapes, so keep the automatic gate deliberately narrow
  // and retain 1/2 as explicit A/B overrides.
  return VectorLengthBytes() == 16 && input_depth >= 256 &&
         (output_depth == input_depth || output_depth == 2 * input_depth);
}

inline bool UsePointwiseQuantKUnroll2(int input_depth, int output_depth) {
  const int configured = GetRuntimeConfig().pointwise_k_unroll;
  if (configured >= 0) return configured == 2;
  // The contiguous A210 panel removes the cache-set stalls that previously
  // made K=1 preferable for some wide heads.  A paired three-model scan with
  // panel packing enabled found K=2 faster for UINT8 and signed INT8 alike.
  if (VectorLengthBytes() == 16 &&
      GetRuntimeConfig().quant_panel_pack_enabled) {
    return true;
  }
  // A210 profiling shows K=2 helps the regular expand/project layers and the
  // 1024x1024 V1 tail, but hurts wide heads such as 320x1280 and the
  // 512x1024 doubling projection. Keep those N>=1024, K<1024 shapes on K=1.
  return VectorLengthBytes() == 16 &&
         (output_depth < 1024 || input_depth >= 1024);
}

inline int PointwiseInt8PrefetchDistance(bool panel_packed) {
  static const int configured = [] {
    const int value =
        ReadRuntimeInt("TFLITE_RVV_POINTWISE_INT8_PREFETCH", -1);
    return value >= -1 && value <= 64 ? value : -1;
  }();
  if (configured >= 0) return configured;
  // With signed INT8, a short software look-ahead hides the remaining panel
  // stream latency on A210.  Keep this separate from UINT8: the same global
  // prefetch distances regressed MobileNetV1 UINT8 in the paired board scan.
  if (VectorLengthBytes() == 16 && panel_packed) return 4;
  return GetRuntimeConfig().pointwise_prefetch_distance;
}

inline bool UsePointwiseF32CacheLmul8() {
  static const int configured =
      ReadRuntimeInt("TFLITE_RVV_POINTWISE_F32_CACHE_LMUL", -1);
  if (configured == 4) return false;
  if (configured == 8) return true;
  return VectorLengthBytes() == 16;
}

inline int PointwiseF32CacheLmul8Pixels() {
  static const int configured =
      ReadRuntimeInt("TFLITE_RVV_POINTWISE_F32_LMUL8_PIXELS",
                     VectorLengthBytes() == 16 ? 3 : 2);
  return configured == 3 ? 3 : 2;
}

// Skips the per-element input-offset add when the offset is already zero.
// On by default; the switch exists so the two can be A/B'd inside one ELF,
// without the code-layout confound of comparing two binaries.
inline bool UsePointwiseUInt8RawInput() {
  static const bool configured =
      ReadRuntimeInt("TFLITE_RVV_UINT8_POINTWISE_RAW_INPUT", 1) != 0;
  return configured;
}

inline int PointwiseF32PanelChannels() {
  // e32,m8 exposes 2*vlenb lanes: 32 FP32 output channels on A210.
  return static_cast<int>(2 * VectorLengthBytes());
}

inline bool UsePointwiseF32PanelPack(int pixel_count, int input_depth,
                                     int output_depth) {
  const int panel_channels = PointwiseF32PanelChannels();
  return GetRuntimeConfig().f32_panel_pack_enabled &&
         GetRuntimeConfig().pointwise_enabled &&
         GetRuntimeConfig().pointwise_tile == 4 &&
         VectorLengthBytes() == 16 && UsePointwiseF32CacheLmul8() &&
         panel_channels > 0 &&
         (output_depth % panel_channels == 0 ||
          GetRuntimeConfig().f32_panel_partial_enabled) &&
         SelectPointwiseF32KBlock(pixel_count, input_depth, output_depth) > 0;
}

inline int PointwiseQuantPanelChannels() {
  // e16,m2 exposes vlenb lanes: 16 quantized output channels on A210.
  return static_cast<int>(VectorLengthBytes());
}

inline bool UsePointwiseQuantPanelPack(int input_depth, int output_depth) {
  const int panel_channels = PointwiseQuantPanelChannels();
  return GetRuntimeConfig().quant_panel_pack_enabled &&
         GetRuntimeConfig().pointwise_enabled &&
         GetRuntimeConfig().pointwise_tile == 4 &&
         VectorLengthBytes() == 16 && panel_channels > 0 &&
         input_depth > 0 && output_depth > 0;
}

// An LMUL=8, two-pixel variant for A/B testing wide cache-blocked FP32
// pointwise layers. It preserves the K accumulation order while doubling the
// output-channel span of each vector instruction relative to LMUL=4 x 4.
inline void PointwiseConvF32CacheBlockedLmul8(
    const float* input, const float* packed_weights, const float* bias,
    int pixel_count, int input_depth, int output_depth, int k_block,
    float activation_min, float activation_max, float* output,
    int output_channel_start, int output_channel_end) {
#if defined(__riscv_vector)
  const bool panel_packed =
      UsePointwiseF32PanelPack(pixel_count, input_depth, output_depth);
  for (int k_start = 0; k_start < input_depth; k_start += k_block) {
    const int k_end = std::min(input_depth, k_start + k_block);
    const bool first_k_block = k_start == 0;
    const bool last_k_block = k_end == input_depth;
    int channel = output_channel_start;
    while (channel < output_channel_end) {
      const size_t vl = __riscv_vsetvl_e32m8(
          static_cast<size_t>(output_channel_end - channel));
      int weight_k_stride = output_depth;
      const float* channel_weights = panel_packed
          ? PointwisePanelChannelWeights(
                packed_weights, channel, input_depth, output_depth,
                PointwiseF32PanelChannels(), &weight_k_stride)
          : packed_weights + channel;
      int pixel = 0;
      const int two_pixel_limit = pixel_count - pixel_count % 2;
      for (; pixel < two_pixel_limit; pixel += 2) {
        vfloat32m8_t acc0 =
            first_k_block
                ? (bias ? __riscv_vle32_v_f32m8(bias + channel, vl)
                        : __riscv_vfmv_v_f_f32m8(0.0f, vl))
                : __riscv_vle32_v_f32m8(
                      output + (pixel + 0) * output_depth + channel, vl);
        vfloat32m8_t acc1 =
            first_k_block
                ? acc0
                : __riscv_vle32_v_f32m8(
                      output + (pixel + 1) * output_depth + channel, vl);
        // Row cursors instead of input[(pixel + i) * input_depth + k]; see
        // the note in PointwiseConvF32CacheBlockedLmul8Tile3.  Same loads in
        // the same order, so bit-identical.
        const float* input_row0 = input + (pixel + 0) * input_depth + k_start;
        const float* input_row1 = input_row0 + input_depth;
        for (int k = k_start; k < k_end; ++k) {
          const vfloat32m8_t weights = __riscv_vle32_v_f32m8(
              channel_weights + k * weight_k_stride, vl);
          acc0 = __riscv_vfmacc_vf_f32m8(acc0, *input_row0++, weights, vl);
          acc1 = __riscv_vfmacc_vf_f32m8(acc1, *input_row1++, weights, vl);
        }
        if (last_k_block) {
          acc0 = __riscv_vfmax_vf_f32m8(acc0, activation_min, vl);
          acc1 = __riscv_vfmax_vf_f32m8(acc1, activation_min, vl);
          acc0 = __riscv_vfmin_vf_f32m8(acc0, activation_max, vl);
          acc1 = __riscv_vfmin_vf_f32m8(acc1, activation_max, vl);
        }
        __riscv_vse32_v_f32m8(
            output + (pixel + 0) * output_depth + channel, acc0, vl);
        __riscv_vse32_v_f32m8(
            output + (pixel + 1) * output_depth + channel, acc1, vl);
      }
      for (; pixel < pixel_count; ++pixel) {
        vfloat32m8_t acc =
            first_k_block
                ? (bias ? __riscv_vle32_v_f32m8(bias + channel, vl)
                        : __riscv_vfmv_v_f_f32m8(0.0f, vl))
                : __riscv_vle32_v_f32m8(
                      output + pixel * output_depth + channel, vl);
        for (int k = k_start; k < k_end; ++k) {
          const vfloat32m8_t weights = __riscv_vle32_v_f32m8(
              channel_weights + k * weight_k_stride, vl);
          acc = __riscv_vfmacc_vf_f32m8(
              acc, input[pixel * input_depth + k], weights, vl);
        }
        if (last_k_block) {
          acc = __riscv_vfmax_vf_f32m8(acc, activation_min, vl);
          acc = __riscv_vfmin_vf_f32m8(acc, activation_max, vl);
        }
        __riscv_vse32_v_f32m8(output + pixel * output_depth + channel, acc,
                              vl);
      }
      channel += static_cast<int>(vl);
    }
  }
#endif
}

// Three LMUL=8 accumulators plus one LMUL=8 weight vector occupy exactly the
// 32 architectural vector registers.  This is the maximum spill-free pixel
// reuse possible at LMUL=8; keep it behind a runtime A/B switch until A210
// measurements establish the instruction-scheduling tradeoff.
inline void PointwiseConvF32CacheBlockedLmul8Tile3(
    const float* input, const float* packed_weights, const float* bias,
    int pixel_count, int input_depth, int output_depth, int k_block,
    float activation_min, float activation_max, float* output,
    int output_channel_start, int output_channel_end) {
#if defined(__riscv_vector)
  const bool panel_packed =
      UsePointwiseF32PanelPack(pixel_count, input_depth, output_depth);
  for (int k_start = 0; k_start < input_depth; k_start += k_block) {
    const int k_end = std::min(input_depth, k_start + k_block);
    const bool first_k_block = k_start == 0;
    const bool last_k_block = k_end == input_depth;
    int channel = output_channel_start;
    while (channel < output_channel_end) {
      const size_t vl = __riscv_vsetvl_e32m8(
          static_cast<size_t>(output_channel_end - channel));
      int weight_k_stride = output_depth;
      const float* channel_weights = panel_packed
          ? PointwisePanelChannelWeights(
                packed_weights, channel, input_depth, output_depth,
                PointwiseF32PanelChannels(), &weight_k_stride)
          : packed_weights + channel;
      int pixel = 0;
      const int three_pixel_limit = pixel_count - pixel_count % 3;
      for (; pixel < three_pixel_limit; pixel += 3) {
        vfloat32m8_t acc0 =
            first_k_block
                ? (bias ? __riscv_vle32_v_f32m8(bias + channel, vl)
                        : __riscv_vfmv_v_f_f32m8(0.0f, vl))
                : __riscv_vle32_v_f32m8(
                      output + (pixel + 0) * output_depth + channel, vl);
        vfloat32m8_t acc1 =
            first_k_block
                ? acc0
                : __riscv_vle32_v_f32m8(
                      output + (pixel + 1) * output_depth + channel, vl);
        vfloat32m8_t acc2 =
            first_k_block
                ? acc0
                : __riscv_vle32_v_f32m8(
                      output + (pixel + 2) * output_depth + channel, vl);
        // Walk the three input rows with their own cursors instead of
        // indexing input[(pixel + i) * input_depth + k].  RISC-V has no
        // indexed scalar load, so with the index form GCC rematerializes the
        // two sibling row addresses from a base and two stride registers on
        // every iteration: three adds out of a thirteen-instruction loop that
        // is, on MobileNetV1 FP32, 47.7% of all instructions the model
        // executes.  The arithmetic is unchanged -- same loads, same order --
        // so results stay bit-identical.
        const float* input_row0 = input + (pixel + 0) * input_depth + k_start;
        const float* input_row1 = input_row0 + input_depth;
        const float* input_row2 = input_row1 + input_depth;
        for (int k = k_start; k < k_end; ++k) {
          const vfloat32m8_t weights = __riscv_vle32_v_f32m8(
              channel_weights + k * weight_k_stride, vl);
          acc0 = __riscv_vfmacc_vf_f32m8(acc0, *input_row0++, weights, vl);
          acc1 = __riscv_vfmacc_vf_f32m8(acc1, *input_row1++, weights, vl);
          acc2 = __riscv_vfmacc_vf_f32m8(acc2, *input_row2++, weights, vl);
        }
        if (last_k_block) {
          acc0 = __riscv_vfmax_vf_f32m8(acc0, activation_min, vl);
          acc1 = __riscv_vfmax_vf_f32m8(acc1, activation_min, vl);
          acc2 = __riscv_vfmax_vf_f32m8(acc2, activation_min, vl);
          acc0 = __riscv_vfmin_vf_f32m8(acc0, activation_max, vl);
          acc1 = __riscv_vfmin_vf_f32m8(acc1, activation_max, vl);
          acc2 = __riscv_vfmin_vf_f32m8(acc2, activation_max, vl);
        }
        __riscv_vse32_v_f32m8(
            output + (pixel + 0) * output_depth + channel, acc0, vl);
        __riscv_vse32_v_f32m8(
            output + (pixel + 1) * output_depth + channel, acc1, vl);
        __riscv_vse32_v_f32m8(
            output + (pixel + 2) * output_depth + channel, acc2, vl);
      }
      for (; pixel < pixel_count; ++pixel) {
        vfloat32m8_t acc =
            first_k_block
                ? (bias ? __riscv_vle32_v_f32m8(bias + channel, vl)
                        : __riscv_vfmv_v_f_f32m8(0.0f, vl))
                : __riscv_vle32_v_f32m8(
                      output + pixel * output_depth + channel, vl);
        for (int k = k_start; k < k_end; ++k) {
          const vfloat32m8_t weights = __riscv_vle32_v_f32m8(
              channel_weights + k * weight_k_stride, vl);
          acc = __riscv_vfmacc_vf_f32m8(
              acc, input[pixel * input_depth + k], weights, vl);
        }
        if (last_k_block) {
          acc = __riscv_vfmax_vf_f32m8(acc, activation_min, vl);
          acc = __riscv_vfmin_vf_f32m8(acc, activation_max, vl);
        }
        __riscv_vse32_v_f32m8(output + pixel * output_depth + channel, acc,
                              vl);
      }
      channel += static_cast<int>(vl);
    }
  }
#endif
}

// Cache-block K for weight matrices that exceed the shared L2.  Keep the
// input K slab outermost so it can be reused across every channel vector owned
// by a worker while it is still resident in the private L1. Partial sums are
// spilled to the final output between K blocks.
inline void PointwiseConvF32CacheBlocked(
    const float* input, const float* packed_weights, const float* bias,
    int pixel_count, int input_depth, int output_depth, int k_block,
    float activation_min, float activation_max, float* output,
    int output_channel_start, int output_channel_end) {
#if defined(__riscv_vector)
  for (int k_start = 0; k_start < input_depth; k_start += k_block) {
    const int k_end = std::min(input_depth, k_start + k_block);
    const bool first_k_block = k_start == 0;
    const bool last_k_block = k_end == input_depth;
    int channel = output_channel_start;
    while (channel < output_channel_end) {
      const size_t vl = __riscv_vsetvl_e32m4(
          static_cast<size_t>(output_channel_end - channel));
      int pixel = 0;
      const int four_pixel_limit = pixel_count - pixel_count % 4;
      for (; pixel < four_pixel_limit; pixel += 4) {
        vfloat32m4_t acc0 =
            first_k_block
                ? (bias ? __riscv_vle32_v_f32m4(bias + channel, vl)
                        : __riscv_vfmv_v_f_f32m4(0.0f, vl))
                : __riscv_vle32_v_f32m4(
                      output + (pixel + 0) * output_depth + channel, vl);
        vfloat32m4_t acc1 =
            first_k_block
                ? acc0
                : __riscv_vle32_v_f32m4(
                      output + (pixel + 1) * output_depth + channel, vl);
        vfloat32m4_t acc2 =
            first_k_block
                ? acc0
                : __riscv_vle32_v_f32m4(
                      output + (pixel + 2) * output_depth + channel, vl);
        vfloat32m4_t acc3 =
            first_k_block
                ? acc0
                : __riscv_vle32_v_f32m4(
                      output + (pixel + 3) * output_depth + channel, vl);
        int k = k_start;
        if (UsePointwiseF32KUnroll2(input_depth, output_depth)) {
          for (; k + 1 < k_end; k += 2) {
            const vfloat32m4_t weights0 = __riscv_vle32_v_f32m4(
                packed_weights + k * output_depth + channel, vl);
            const vfloat32m4_t weights1 = __riscv_vle32_v_f32m4(
                packed_weights + (k + 1) * output_depth + channel, vl);
            acc0 = __riscv_vfmacc_vf_f32m4(
                acc0, input[(pixel + 0) * input_depth + k], weights0, vl);
            acc1 = __riscv_vfmacc_vf_f32m4(
                acc1, input[(pixel + 1) * input_depth + k], weights0, vl);
            acc2 = __riscv_vfmacc_vf_f32m4(
                acc2, input[(pixel + 2) * input_depth + k], weights0, vl);
            acc3 = __riscv_vfmacc_vf_f32m4(
                acc3, input[(pixel + 3) * input_depth + k], weights0, vl);
            acc0 = __riscv_vfmacc_vf_f32m4(
                acc0, input[(pixel + 0) * input_depth + k + 1], weights1, vl);
            acc1 = __riscv_vfmacc_vf_f32m4(
                acc1, input[(pixel + 1) * input_depth + k + 1], weights1, vl);
            acc2 = __riscv_vfmacc_vf_f32m4(
                acc2, input[(pixel + 2) * input_depth + k + 1], weights1, vl);
            acc3 = __riscv_vfmacc_vf_f32m4(
                acc3, input[(pixel + 3) * input_depth + k + 1], weights1, vl);
          }
        }
        for (; k < k_end; ++k) {
          const vfloat32m4_t weights = __riscv_vle32_v_f32m4(
              packed_weights + k * output_depth + channel, vl);
          acc0 = __riscv_vfmacc_vf_f32m4(
              acc0, input[(pixel + 0) * input_depth + k], weights, vl);
          acc1 = __riscv_vfmacc_vf_f32m4(
              acc1, input[(pixel + 1) * input_depth + k], weights, vl);
          acc2 = __riscv_vfmacc_vf_f32m4(
              acc2, input[(pixel + 2) * input_depth + k], weights, vl);
          acc3 = __riscv_vfmacc_vf_f32m4(
              acc3, input[(pixel + 3) * input_depth + k], weights, vl);
        }
        if (last_k_block) {
          acc0 = __riscv_vfmax_vf_f32m4(acc0, activation_min, vl);
          acc1 = __riscv_vfmax_vf_f32m4(acc1, activation_min, vl);
          acc2 = __riscv_vfmax_vf_f32m4(acc2, activation_min, vl);
          acc3 = __riscv_vfmax_vf_f32m4(acc3, activation_min, vl);
          acc0 = __riscv_vfmin_vf_f32m4(acc0, activation_max, vl);
          acc1 = __riscv_vfmin_vf_f32m4(acc1, activation_max, vl);
          acc2 = __riscv_vfmin_vf_f32m4(acc2, activation_max, vl);
          acc3 = __riscv_vfmin_vf_f32m4(acc3, activation_max, vl);
        }
        __riscv_vse32_v_f32m4(
            output + (pixel + 0) * output_depth + channel, acc0, vl);
        __riscv_vse32_v_f32m4(
            output + (pixel + 1) * output_depth + channel, acc1, vl);
        __riscv_vse32_v_f32m4(
            output + (pixel + 2) * output_depth + channel, acc2, vl);
        __riscv_vse32_v_f32m4(
            output + (pixel + 3) * output_depth + channel, acc3, vl);
      }
      for (; pixel < pixel_count; ++pixel) {
        vfloat32m4_t acc =
            first_k_block
                ? (bias ? __riscv_vle32_v_f32m4(bias + channel, vl)
                        : __riscv_vfmv_v_f_f32m4(0.0f, vl))
                : __riscv_vle32_v_f32m4(
                      output + pixel * output_depth + channel, vl);
        for (int k = k_start; k < k_end; ++k) {
          const vfloat32m4_t weights = __riscv_vle32_v_f32m4(
              packed_weights + k * output_depth + channel, vl);
          acc = __riscv_vfmacc_vf_f32m4(
              acc, input[pixel * input_depth + k], weights, vl);
        }
        if (last_k_block) {
          acc = __riscv_vfmax_vf_f32m4(acc, activation_min, vl);
          acc = __riscv_vfmin_vf_f32m4(acc, activation_max, vl);
        }
        __riscv_vse32_v_f32m4(output + pixel * output_depth + channel, acc,
                              vl);
      }
      channel += static_cast<int>(vl);
    }
  }
#endif
}

inline void PointwiseConvF32(const float* input, const float* packed_weights,
                             const float* bias, int pixel_count,
                             int input_depth, int output_depth,
                             float activation_min, float activation_max,
                             float* output, int output_channel_start = 0,
                             int output_channel_end = -1) {
#if defined(__riscv_vector)
  if (output_channel_end < 0) output_channel_end = output_depth;
  if (GetRuntimeConfig().pointwise_tile == 8) {
    PointwiseConvF32Tile8(input, packed_weights, bias, pixel_count, input_depth,
                          output_depth, activation_min, activation_max, output);
    return;
  }
  const int pointwise_k_block =
      SelectPointwiseF32KBlock(pixel_count, input_depth, output_depth);
  if (pointwise_k_block > 0) {
    if (UsePointwiseF32CacheLmul8()) {
      if (PointwiseF32CacheLmul8Pixels() == 3) {
        PointwiseConvF32CacheBlockedLmul8Tile3(
            input, packed_weights, bias, pixel_count, input_depth,
            output_depth, pointwise_k_block, activation_min, activation_max,
            output, output_channel_start, output_channel_end);
      } else {
        PointwiseConvF32CacheBlockedLmul8(
            input, packed_weights, bias, pixel_count, input_depth,
            output_depth, pointwise_k_block, activation_min, activation_max,
            output, output_channel_start, output_channel_end);
      }
    } else {
      PointwiseConvF32CacheBlocked(
          input, packed_weights, bias, pixel_count, input_depth, output_depth,
          pointwise_k_block, activation_min, activation_max, output,
          output_channel_start, output_channel_end);
    }
    return;
  }
  int pixel = 0;
  const int four_pixel_limit = pixel_count - pixel_count % 4;
  const int prefetch_distance = GetRuntimeConfig().pointwise_prefetch_distance;
  for (; pixel < four_pixel_limit; pixel += 4) {
    int channel = output_channel_start;
    while (channel < output_channel_end) {
      const size_t vl =
          __riscv_vsetvl_e32m4(
              static_cast<size_t>(output_channel_end - channel));
      vfloat32m4_t acc0 = bias ? __riscv_vle32_v_f32m4(bias + channel, vl)
                               : __riscv_vfmv_v_f_f32m4(0.0f, vl);
      vfloat32m4_t acc1 = acc0;
      vfloat32m4_t acc2 = acc0;
      vfloat32m4_t acc3 = acc0;
      // Row cursors instead of input[(pixel + i) * input_depth + k]; see the
      // note in PointwiseConvF32CacheBlockedLmul8Tile3.  Same loads in the
      // same order, so bit-identical.
      const float* input_row0 = input + (pixel + 0) * input_depth;
      const float* input_row1 = input_row0 + input_depth;
      const float* input_row2 = input_row1 + input_depth;
      const float* input_row3 = input_row2 + input_depth;
      for (int k = 0; k < input_depth; ++k) {
        if (prefetch_distance > 0 && k + prefetch_distance < input_depth) {
          __builtin_prefetch(
              packed_weights + (k + prefetch_distance) * output_depth +
                  channel,
              0, 3);
        }
        const vfloat32m4_t weights = __riscv_vle32_v_f32m4(
            packed_weights + k * output_depth + channel, vl);
        acc0 = __riscv_vfmacc_vf_f32m4(acc0, *input_row0++, weights, vl);
        acc1 = __riscv_vfmacc_vf_f32m4(acc1, *input_row1++, weights, vl);
        acc2 = __riscv_vfmacc_vf_f32m4(acc2, *input_row2++, weights, vl);
        acc3 = __riscv_vfmacc_vf_f32m4(acc3, *input_row3++, weights, vl);
      }
      acc0 = __riscv_vfmax_vf_f32m4(acc0, activation_min, vl);
      acc1 = __riscv_vfmax_vf_f32m4(acc1, activation_min, vl);
      acc2 = __riscv_vfmax_vf_f32m4(acc2, activation_min, vl);
      acc3 = __riscv_vfmax_vf_f32m4(acc3, activation_min, vl);
      acc0 = __riscv_vfmin_vf_f32m4(acc0, activation_max, vl);
      acc1 = __riscv_vfmin_vf_f32m4(acc1, activation_max, vl);
      acc2 = __riscv_vfmin_vf_f32m4(acc2, activation_max, vl);
      acc3 = __riscv_vfmin_vf_f32m4(acc3, activation_max, vl);
      __riscv_vse32_v_f32m4(output + (pixel + 0) * output_depth + channel, acc0,
                            vl);
      __riscv_vse32_v_f32m4(output + (pixel + 1) * output_depth + channel, acc1,
                            vl);
      __riscv_vse32_v_f32m4(output + (pixel + 2) * output_depth + channel, acc2,
                            vl);
      __riscv_vse32_v_f32m4(output + (pixel + 3) * output_depth + channel, acc3,
                            vl);
      channel += static_cast<int>(vl);
    }
  }
  for (; pixel < pixel_count; ++pixel) {
    int channel = output_channel_start;
    while (channel < output_channel_end) {
      const size_t vl =
          __riscv_vsetvl_e32m4(
              static_cast<size_t>(output_channel_end - channel));
      vfloat32m4_t acc = bias ? __riscv_vle32_v_f32m4(bias + channel, vl)
                              : __riscv_vfmv_v_f_f32m4(0.0f, vl);
      for (int k = 0; k < input_depth; ++k) {
        const vfloat32m4_t weights = __riscv_vle32_v_f32m4(
            packed_weights + k * output_depth + channel, vl);
        acc = __riscv_vfmacc_vf_f32m4(acc, input[pixel * input_depth + k],
                                      weights, vl);
      }
      acc = __riscv_vfmax_vf_f32m4(acc, activation_min, vl);
      acc = __riscv_vfmin_vf_f32m4(acc, activation_max, vl);
      __riscv_vse32_v_f32m4(output + pixel * output_depth + channel, acc, vl);
      channel += static_cast<int>(vl);
    }
  }
#else
  for (int pixel = 0; pixel < pixel_count; ++pixel) {
    if (output_channel_end < 0) output_channel_end = output_depth;
    for (int channel = output_channel_start; channel < output_channel_end;
         ++channel) {
      float acc = bias ? bias[channel] : 0.0f;
      for (int k = 0; k < input_depth; ++k) {
        acc += input[pixel * input_depth + k] *
               packed_weights[k * output_depth + channel];
      }
      output[pixel * output_depth + channel] =
          std::min(std::max(acc, activation_min), activation_max);
    }
  }
#endif
}

#if !defined(TFLITE_RVV_STANDALONE)
class PointwiseConvF32Task : public cpu_backend_threadpool::Task {
 public:
  PointwiseConvF32Task(const float* input, const float* packed_weights,
                       const float* bias, int pixel_start, int pixel_end,
                       int input_depth, int output_depth, float activation_min,
                       float activation_max, float* output)
      : input_(input),
        packed_weights_(packed_weights),
        bias_(bias),
        pixel_start_(pixel_start),
        pixel_end_(pixel_end),
        input_depth_(input_depth),
        output_depth_(output_depth),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_(output) {}

  void Run() override {
    PointwiseConvF32(input_ + pixel_start_ * input_depth_, packed_weights_,
                     bias_, pixel_end_ - pixel_start_, input_depth_,
                     output_depth_, activation_min_, activation_max_,
                     output_ + pixel_start_ * output_depth_);
  }

 private:
  const float* input_;
  const float* packed_weights_;
  const float* bias_;
  int pixel_start_;
  int pixel_end_;
  int input_depth_;
  int output_depth_;
  float activation_min_;
  float activation_max_;
  float* output_;
};

class PointwiseConvF32ChannelTask : public cpu_backend_threadpool::Task {
 public:
  PointwiseConvF32ChannelTask(
      const float* input, const float* packed_weights, const float* bias,
      int pixel_count, int input_depth, int output_depth,
      int output_channel_start, int output_channel_end, float activation_min,
      float activation_max, float* output)
      : input_(input),
        packed_weights_(packed_weights),
        bias_(bias),
        pixel_count_(pixel_count),
        input_depth_(input_depth),
        output_depth_(output_depth),
        output_channel_start_(output_channel_start),
        output_channel_end_(output_channel_end),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_(output) {}

  void Run() override {
    PointwiseConvF32(input_, packed_weights_, bias_, pixel_count_, input_depth_,
                     output_depth_, activation_min_, activation_max_, output_,
                     output_channel_start_, output_channel_end_);
  }

 private:
  const float* input_;
  const float* packed_weights_;
  const float* bias_;
  int pixel_count_;
  int input_depth_;
  int output_depth_;
  int output_channel_start_;
  int output_channel_end_;
  float activation_min_;
  float activation_max_;
  float* output_;
};

inline void PointwiseConvF32Threaded(const float* input,
                                     const float* packed_weights,
                                     const float* bias, int pixel_count,
                                     int input_depth, int output_depth,
                                     float activation_min, float activation_max,
                                     float* output,
                                     CpuBackendContext* cpu_backend_context) {
#if defined(__riscv) && !defined(PointwiseConvUInt8Threaded)
  // Requiring enough N tasks lets GCC simplify the channel-partition branch
  // by 66 bytes.  Preserve the accepted ELF layout so this FP32-only policy
  // change cannot move the later quantized hot loops.  This is only 33 cheap
  // instructions per pointwise operator, far below one microsecond per model.
  asm volatile(".rept 16\n\t"
               ".4byte 0x00000013\n\t"
               ".endr\n\t"
               ".2byte 0x0001\n\t"
               ".2byte 0x0001");
#endif
  const int pixel_tile = GetRuntimeConfig().pointwise_tile;
  const int max_threads =
      std::max(1, cpu_backend_context->max_num_threads());
  const int pixel_blocks = (pixel_count + pixel_tile - 1) / pixel_tile;
  const int selected_k_block =
      SelectPointwiseF32KBlock(pixel_count, input_depth, output_depth);
  const bool panel_packed =
      UsePointwiseF32PanelPack(pixel_count, input_depth, output_depth);
  const int channel_block = std::max(
      1, panel_packed ? PointwiseF32PanelChannels()
                      : static_cast<int>(VectorLengthBytes()));
  const int channel_blocks =
      (output_depth + channel_block - 1) / channel_block;
  const bool too_few_pixel_tasks = pixel_blocks < max_threads;
  static const int partition_mode = [] {
    const int configured =
        ReadRuntimeInt("TFLITE_RVV_POINTWISE_F32_PARTITION", -1);
    return configured == 0 || configured == 1 ? configured : -1;
  }();
  const bool force_pixel_partition = partition_mode == 0;
  const bool force_channel_partition = partition_mode == 1;
  const bool use_channel_partition =
      !force_pixel_partition &&
      (force_channel_partition || selected_k_block > 0 ||
       too_few_pixel_tasks);
  if (pixel_tile == 4 && max_threads > 1 && channel_blocks >= max_threads &&
      use_channel_partition) {
    // Partition N (output channels), not M (pixels).  Every worker consumes a
    // disjoint weight slice, avoiding replication of the much larger packed
    // weight matrix across the A210 cores' private L1 caches.  This also keeps
    // all workers busy for classifier heads where M has fewer tiles than the
    // thread count but N is large.
    const int thread_count = std::min(max_threads, channel_blocks);
    if (thread_count > 1) {
      std::vector<PointwiseConvF32ChannelTask> tasks;
      tasks.reserve(thread_count);
      int block_start = 0;
      for (int task = 0; task < thread_count; ++task) {
        const int block_end =
            block_start +
            (channel_blocks - block_start) / (thread_count - task);
        tasks.emplace_back(
            input, packed_weights, bias, pixel_count, input_depth, output_depth,
            block_start * channel_block,
            std::min(output_depth, block_end * channel_block), activation_min,
            activation_max, output);
        block_start = block_end;
      }
      cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                      cpu_backend_context);
      return;
    }
  }
  // Split on complete microkernel tiles so each worker retains packed-weight
  // reuse. Writes remain disjoint and require no merge.
  const int thread_count = std::min(max_threads, pixel_blocks);
  if (thread_count <= 1) {
    PointwiseConvF32(input, packed_weights, bias, pixel_count, input_depth,
                     output_depth, activation_min, activation_max, output);
    return;
  }

  std::vector<PointwiseConvF32Task> tasks;
  tasks.reserve(thread_count);
  int block_start = 0;
  for (int task = 0; task < thread_count; ++task) {
    const int block_end =
        block_start + (pixel_blocks - block_start) / (thread_count - task);
    const int pixel_start = block_start * pixel_tile;
    const int pixel_end = std::min(pixel_count, block_end * pixel_tile);
    tasks.emplace_back(input, packed_weights, bias, pixel_start, pixel_end,
                       input_depth, output_depth, activation_min,
                       activation_max, output);
    block_start = block_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
}

#endif

// INT8 accumulation stage for pointwise convolution. Requantization is kept
// separate so this kernel can be verified exactly before selecting the fastest
// A210-specific fixed-point rounding sequence.
inline void PointwiseConvInt8ToInt32Tile8(const int8_t* input,
                                          const int8_t* packed_weights,
                                          const int32_t* bias, int pixel_count,
                                          int input_depth, int output_depth,
                                          int input_offset, int filter_offset,
                                          int32_t* output) {
#if defined(__riscv_vector)
  int pixel = 0;
  const int eight_pixel_limit = pixel_count - pixel_count % 8;
  const bool use_k_unroll2 =
      UsePointwiseQuantKUnroll2(input_depth, output_depth);
  const bool panel_packed =
      UsePointwiseQuantPanelPack(input_depth, output_depth);
  const int prefetch_distance = PointwiseInt8PrefetchDistance(panel_packed);
  const int panel_channels = PointwiseQuantPanelChannels();
  for (; pixel < eight_pixel_limit; pixel += 8) {
    int channel = 0;
    while (channel < output_depth) {
      const size_t vl =
          __riscv_vsetvl_e16m1(static_cast<size_t>(output_depth - channel));
      int weight_k_stride = output_depth;
      const int8_t* channel_weights = panel_packed
          ? PointwisePanelChannelWeights(
                packed_weights, channel, input_depth, output_depth,
                panel_channels, &weight_k_stride)
          : packed_weights + channel;
      const vint32m2_t initial = bias
                                     ? __riscv_vle32_v_i32m2(bias + channel, vl)
                                     : __riscv_vmv_v_x_i32m2(0, vl);
      vint32m2_t acc0 = initial;
      vint32m2_t acc1 = initial;
      vint32m2_t acc2 = initial;
      vint32m2_t acc3 = initial;
      vint32m2_t acc4 = initial;
      vint32m2_t acc5 = initial;
      vint32m2_t acc6 = initial;
      vint32m2_t acc7 = initial;
      auto accumulate_k = [&](int k) {
        if (prefetch_distance > 0 && k + prefetch_distance < input_depth) {
          __builtin_prefetch(
              channel_weights +
                  (k + prefetch_distance) * weight_k_stride,
              0, 3);
        }
        vint8mf2_t weights8 = __riscv_vle8_v_i8mf2(
            channel_weights + k * weight_k_stride, vl);
        vint16m1_t weights16 = __riscv_vsext_vf2_i16m1(weights8, vl);
        if (filter_offset != 0) {
          weights16 = __riscv_vadd_vx_i16m1(
              weights16, static_cast<int16_t>(filter_offset), vl);
        }
        const int16_t input0 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 0) * input_depth + k]) +
            input_offset);
        const int16_t input1 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 1) * input_depth + k]) +
            input_offset);
        const int16_t input2 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 2) * input_depth + k]) +
            input_offset);
        const int16_t input3 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 3) * input_depth + k]) +
            input_offset);
        const int16_t input4 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 4) * input_depth + k]) +
            input_offset);
        const int16_t input5 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 5) * input_depth + k]) +
            input_offset);
        const int16_t input6 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 6) * input_depth + k]) +
            input_offset);
        const int16_t input7 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 7) * input_depth + k]) +
            input_offset);
        acc0 = __riscv_vwmacc_vx_i32m2(acc0, input0, weights16, vl);
        acc1 = __riscv_vwmacc_vx_i32m2(acc1, input1, weights16, vl);
        acc2 = __riscv_vwmacc_vx_i32m2(acc2, input2, weights16, vl);
        acc3 = __riscv_vwmacc_vx_i32m2(acc3, input3, weights16, vl);
        acc4 = __riscv_vwmacc_vx_i32m2(acc4, input4, weights16, vl);
        acc5 = __riscv_vwmacc_vx_i32m2(acc5, input5, weights16, vl);
        acc6 = __riscv_vwmacc_vx_i32m2(acc6, input6, weights16, vl);
        acc7 = __riscv_vwmacc_vx_i32m2(acc7, input7, weights16, vl);
      };
      int k = 0;
      if (use_k_unroll2) {
        for (; k + 1 < input_depth; k += 2) {
          accumulate_k(k);
          accumulate_k(k + 1);
        }
      }
      for (; k < input_depth; ++k) {
        accumulate_k(k);
      }
      __riscv_vse32_v_i32m2(output + (pixel + 0) * output_depth + channel, acc0,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 1) * output_depth + channel, acc1,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 2) * output_depth + channel, acc2,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 3) * output_depth + channel, acc3,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 4) * output_depth + channel, acc4,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 5) * output_depth + channel, acc5,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 6) * output_depth + channel, acc6,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 7) * output_depth + channel, acc7,
                            vl);
      channel += static_cast<int>(vl);
    }
  }
  for (; pixel < pixel_count; ++pixel) {
    int channel = 0;
    while (channel < output_depth) {
      const size_t vl =
          __riscv_vsetvl_e16m1(static_cast<size_t>(output_depth - channel));
      int weight_k_stride = output_depth;
      const int8_t* channel_weights = panel_packed
          ? PointwisePanelChannelWeights(
                packed_weights, channel, input_depth, output_depth,
                panel_channels, &weight_k_stride)
          : packed_weights + channel;
      vint32m2_t acc = bias ? __riscv_vle32_v_i32m2(bias + channel, vl)
                            : __riscv_vmv_v_x_i32m2(0, vl);
      for (int k = 0; k < input_depth; ++k) {
        vint8mf2_t weights8 = __riscv_vle8_v_i8mf2(
            channel_weights + k * weight_k_stride, vl);
        vint16m1_t weights16 = __riscv_vsext_vf2_i16m1(weights8, vl);
        if (filter_offset != 0) {
          weights16 = __riscv_vadd_vx_i16m1(
              weights16, static_cast<int16_t>(filter_offset), vl);
        }
        const int16_t input_value = static_cast<int16_t>(
            static_cast<int>(input[pixel * input_depth + k]) + input_offset);
        acc = __riscv_vwmacc_vx_i32m2(acc, input_value, weights16, vl);
      }
      __riscv_vse32_v_i32m2(output + pixel * output_depth + channel, acc, vl);
      channel += static_cast<int>(vl);
    }
  }
#else
  for (int pixel = 0; pixel < pixel_count; ++pixel) {
    for (int channel = 0; channel < output_depth; ++channel) {
      int32_t acc = bias ? bias[channel] : 0;
      for (int k = 0; k < input_depth; ++k) {
        acc += (input[pixel * input_depth + k] + input_offset) *
               (packed_weights[k * output_depth + channel] + filter_offset);
      }
      output[pixel * output_depth + channel] = acc;
    }
  }
#endif
}

struct PointwiseInt8FusedRequantParams {
  const int32_t* multipliers;
  const int* shifts;
  bool all_shifts_negative;
  int32_t output_offset;
  int32_t activation_min;
  int32_t activation_max;
  int output_stride;
  int8_t* output;
};

template <bool kNegativeShiftRequant>
inline void PointwiseConvInt8ToInt32Impl(
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    int pixel_count, int input_depth, int output_depth, int input_offset,
    int filter_offset, int32_t* output, int output_channel_start,
    int output_channel_end,
    const PointwiseInt8FusedRequantParams* fused_requant) {
#if defined(__riscv_vector)
  if (output_channel_end < 0) output_channel_end = output_depth;
  const bool panel_packed =
      UsePointwiseQuantPanelPack(input_depth, output_depth);
  const int panel_channels = PointwiseQuantPanelChannels();
  if (GetRuntimeConfig().pointwise_tile == 8 && output_channel_start == 0 &&
      output_channel_end == output_depth && fused_requant == nullptr) {
    PointwiseConvInt8ToInt32Tile8(input, packed_weights, bias, pixel_count,
                                  input_depth, output_depth, input_offset,
                                  filter_offset, output);
    // Prevent the same scalable-vector sibling-call miscompile documented in
    // the UINT8 wrapper below.
    asm volatile("" ::: "memory");
    return;
  }
  const int local_output_depth =
      output_channel_end - output_channel_start;
  auto store = [&](vint32m4_t values, int pixel, int channel, size_t vl) {
#if !TFLITE_SINGLE_ROUNDING
    if (fused_requant != nullptr) {
      if constexpr (kNegativeShiftRequant) {
        RequantizeInt8PerChannelNegativeShiftExactRvv(
            values, fused_requant->multipliers + channel,
            fused_requant->shifts + channel, fused_requant->output_offset,
            fused_requant->activation_min, fused_requant->activation_max,
            fused_requant->output + pixel * fused_requant->output_stride +
                channel,
            vl);
        return;
      }
      RequantizeInt8PerChannelExactRvv(
          values, fused_requant->multipliers + channel,
          fused_requant->shifts + channel, fused_requant->output_offset,
          fused_requant->activation_min, fused_requant->activation_max,
          fused_requant->output + pixel * fused_requant->output_stride +
              channel,
          vl);
      return;
    }
#endif
    __riscv_vse32_v_i32m4(
        output + pixel * local_output_depth +
            (channel - output_channel_start),
        values, vl);
  };
  constexpr int kPixelBlock = 4;
  int pixel = 0;
  const int blocked_pixel_limit = pixel_count - pixel_count % kPixelBlock;
  const int prefetch_distance = PointwiseInt8PrefetchDistance(panel_packed);
  for (; pixel < blocked_pixel_limit; pixel += kPixelBlock) {
    int channel = output_channel_start;
    while (channel < output_channel_end) {
      const size_t vl =
          __riscv_vsetvl_e16m2(
              static_cast<size_t>(output_channel_end - channel));
      int weight_k_stride = output_depth;
      const int8_t* channel_weights = panel_packed
          ? PointwisePanelChannelWeights(
                packed_weights, channel, input_depth, output_depth,
                panel_channels, &weight_k_stride)
          : packed_weights + channel;
      vint32m4_t acc0 = bias ? __riscv_vle32_v_i32m4(bias + channel, vl)
                             : __riscv_vmv_v_x_i32m4(0, vl);
      vint32m4_t acc1 = acc0;
      vint32m4_t acc2 = acc0;
      vint32m4_t acc3 = acc0;
      auto accumulate_k = [&](int k) {
        if (prefetch_distance > 0 && k + prefetch_distance < input_depth) {
          __builtin_prefetch(
              channel_weights +
                  (k + prefetch_distance) * weight_k_stride,
              0, 3);
        }
        vint8m1_t weights8 = __riscv_vle8_v_i8m1(
            channel_weights + k * weight_k_stride, vl);
        vint16m2_t weights16 = __riscv_vsext_vf2_i16m2(weights8, vl);
        if (filter_offset != 0) {
          weights16 = __riscv_vadd_vx_i16m2(
              weights16, static_cast<int16_t>(filter_offset), vl);
        }
        const int16_t input0 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 0) * input_depth + k]) +
            input_offset);
        const int16_t input1 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 1) * input_depth + k]) +
            input_offset);
        const int16_t input2 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 2) * input_depth + k]) +
            input_offset);
        const int16_t input3 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 3) * input_depth + k]) +
            input_offset);
        acc0 = __riscv_vwmacc_vx_i32m4(acc0, input0, weights16, vl);
        acc1 = __riscv_vwmacc_vx_i32m4(acc1, input1, weights16, vl);
        acc2 = __riscv_vwmacc_vx_i32m4(acc2, input2, weights16, vl);
        acc3 = __riscv_vwmacc_vx_i32m4(acc3, input3, weights16, vl);
      };
      int k = 0;
      if (UsePointwiseQuantKUnroll2(input_depth, output_depth)) {
        for (; k + 1 < input_depth; k += 2) {
          accumulate_k(k);
          accumulate_k(k + 1);
        }
      }
      for (; k < input_depth; ++k) {
        accumulate_k(k);
      }
      store(acc0, pixel + 0, channel, vl);
      store(acc1, pixel + 1, channel, vl);
      store(acc2, pixel + 2, channel, vl);
      store(acc3, pixel + 3, channel, vl);
      channel += static_cast<int>(vl);
    }
  }
  for (; pixel < pixel_count; ++pixel) {
    int channel = output_channel_start;
    while (channel < output_channel_end) {
      const size_t vl =
          __riscv_vsetvl_e16m2(
              static_cast<size_t>(output_channel_end - channel));
      int weight_k_stride = output_depth;
      const int8_t* channel_weights = panel_packed
          ? PointwisePanelChannelWeights(
                packed_weights, channel, input_depth, output_depth,
                panel_channels, &weight_k_stride)
          : packed_weights + channel;
      vint32m4_t acc = bias ? __riscv_vle32_v_i32m4(bias + channel, vl)
                            : __riscv_vmv_v_x_i32m4(0, vl);
      for (int k = 0; k < input_depth; ++k) {
        vint8m1_t weights8 = __riscv_vle8_v_i8m1(
            channel_weights + k * weight_k_stride, vl);
        vint16m2_t weights16 = __riscv_vsext_vf2_i16m2(weights8, vl);
        if (filter_offset != 0) {
          weights16 = __riscv_vadd_vx_i16m2(
              weights16, static_cast<int16_t>(filter_offset), vl);
        }
        const int16_t input_value = static_cast<int16_t>(
            static_cast<int>(input[pixel * input_depth + k]) + input_offset);
        acc = __riscv_vwmacc_vx_i32m4(acc, input_value, weights16, vl);
      }
      store(acc, pixel, channel, vl);
      channel += static_cast<int>(vl);
    }
  }
#else
  if (output_channel_end < 0) output_channel_end = output_depth;
  const int local_output_depth =
      output_channel_end - output_channel_start;
  for (int pixel = 0; pixel < pixel_count; ++pixel) {
    for (int channel = output_channel_start; channel < output_channel_end;
         ++channel) {
      int32_t acc = bias ? bias[channel] : 0;
      for (int k = 0; k < input_depth; ++k) {
        const int input_value = input[pixel * input_depth + k] + input_offset;
        const int weight_value =
            packed_weights[k * output_depth + channel] + filter_offset;
        acc += input_value * weight_value;
      }
      output[pixel * local_output_depth +
             (channel - output_channel_start)] = acc;
    }
  }
#endif
}

inline void PointwiseConvInt8ToInt32(
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    int pixel_count, int input_depth, int output_depth, int input_offset,
    int filter_offset, int32_t* output, int output_channel_start = 0,
    int output_channel_end = -1,
    const PointwiseInt8FusedRequantParams* fused_requant = nullptr) {
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  if (fused_requant != nullptr && fused_requant->all_shifts_negative) {
    PointwiseConvInt8ToInt32Impl<true>(
        input, packed_weights, bias, pixel_count, input_depth, output_depth,
        input_offset, filter_offset, output, output_channel_start,
        output_channel_end, fused_requant);
    return;
  }
#endif
  PointwiseConvInt8ToInt32Impl<false>(
      input, packed_weights, bias, pixel_count, input_depth, output_depth,
      input_offset, filter_offset, output, output_channel_start,
      output_channel_end, fused_requant);
}

#if !defined(TFLITE_RVV_STANDALONE)
inline int PointwiseInt8PixelBlock() {
  const int configured = GetRuntimeConfig().pointwise_tile;
  return configured;
}

inline void PointwiseConvInt8(
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    const int32_t* output_multiplier, const int* output_shift, int pixel_count,
    int input_depth, int output_depth, int input_offset, int filter_offset,
    int output_offset, int activation_min, int activation_max, int8_t* output) {
  const int pixel_tile = PointwiseInt8PixelBlock();
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  if (pixel_tile == 4 &&
      GetRuntimeConfig().vector_requant_enabled &&
      GetRuntimeConfig().fused_pointwise_requant_enabled) {
    const bool all_shifts_negative =
        GetRuntimeConfig().negative_shift_requant_enabled &&
        std::all_of(output_shift, output_shift + output_depth,
                    [](int shift) { return shift < 0; });
    const unsigned long previous_rounding_mode = SetRvvRoundToNearestUp();
    const PointwiseInt8FusedRequantParams fused_requant{
        output_multiplier, output_shift, all_shifts_negative, output_offset,
        activation_min, activation_max, output_depth, output};
    PointwiseConvInt8ToInt32(
        input, packed_weights, bias, pixel_count, input_depth, output_depth,
        input_offset, filter_offset, nullptr, 0, output_depth, &fused_requant);
    RestoreRvvRoundingMode(previous_rounding_mode);
    return;
  }
#endif
  std::vector<int32_t> accumulators(pixel_tile * output_depth);
  for (int pixel = 0; pixel < pixel_count; pixel += pixel_tile) {
    const int block_pixels = std::min(pixel_tile, pixel_count - pixel);
    PointwiseConvInt8ToInt32(input + pixel * input_depth, packed_weights, bias,
                             block_pixels, input_depth, output_depth,
                             input_offset, filter_offset, accumulators.data());
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
    if (GetRuntimeConfig().vector_requant_enabled) {
      RequantizeInt8PerChannelExactRvv(
          accumulators.data(), block_pixels, output_depth, output_multiplier,
          output_shift, output_offset, activation_min, activation_max,
          output + pixel * output_depth);
      continue;
    }
#endif
    for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
      for (int channel = 0; channel < output_depth; ++channel) {
        int32_t value = MultiplyByQuantizedMultiplierExact(
            accumulators[block_pixel * output_depth + channel],
            output_multiplier[channel], output_shift[channel]);
        value += output_offset;
        value = std::max(value, activation_min);
        value = std::min(value, activation_max);
        output[(pixel + block_pixel) * output_depth + channel] =
            static_cast<int8_t>(value);
      }
    }
  }
}

inline void PointwiseConvInt8ChannelRange(
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    const int32_t* output_multiplier, const int* output_shift, int pixel_count,
    int input_depth, int output_depth, int output_channel_start,
    int output_channel_end, int input_offset, int filter_offset,
    int output_offset, int activation_min, int activation_max, int8_t* output) {
  const int channel_count = output_channel_end - output_channel_start;
  const int pixel_tile = PointwiseInt8PixelBlock();
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  if (pixel_tile == 4 &&
      GetRuntimeConfig().vector_requant_enabled &&
      GetRuntimeConfig().fused_pointwise_requant_enabled) {
    const bool all_shifts_negative =
        GetRuntimeConfig().negative_shift_requant_enabled &&
        std::all_of(output_shift + output_channel_start,
                    output_shift + output_channel_end,
                    [](int shift) { return shift < 0; });
    const unsigned long previous_rounding_mode = SetRvvRoundToNearestUp();
    const PointwiseInt8FusedRequantParams fused_requant{
        output_multiplier, output_shift, all_shifts_negative, output_offset,
        activation_min, activation_max, output_depth, output};
    PointwiseConvInt8ToInt32(
        input, packed_weights, bias, pixel_count, input_depth, output_depth,
        input_offset, filter_offset, nullptr, output_channel_start,
        output_channel_end, &fused_requant);
    RestoreRvvRoundingMode(previous_rounding_mode);
    return;
  }
#endif
  std::vector<int32_t> accumulators(pixel_tile * channel_count);
  for (int pixel_start = 0; pixel_start < pixel_count;
       pixel_start += pixel_tile) {
    const int block_pixels =
        std::min(pixel_tile, pixel_count - pixel_start);
    PointwiseConvInt8ToInt32(
        input + pixel_start * input_depth, packed_weights, bias, block_pixels,
        input_depth, output_depth, input_offset, filter_offset,
        accumulators.data(), output_channel_start, output_channel_end);
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
    if (GetRuntimeConfig().vector_requant_enabled) {
      for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
        RequantizeInt8PerChannelExactRvv(
            accumulators.data() + block_pixel * channel_count, 1,
            channel_count, output_multiplier + output_channel_start,
            output_shift + output_channel_start, output_offset, activation_min,
            activation_max,
            output + (pixel_start + block_pixel) * output_depth +
                output_channel_start);
      }
      continue;
    }
#endif
    for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
      for (int local_channel = 0; local_channel < channel_count;
           ++local_channel) {
        const int channel = output_channel_start + local_channel;
        int32_t value = MultiplyByQuantizedMultiplierExact(
            accumulators[block_pixel * channel_count + local_channel],
            output_multiplier[channel], output_shift[channel]);
        value += output_offset;
        value = std::max(value, activation_min);
        value = std::min(value, activation_max);
        output[(pixel_start + block_pixel) * output_depth + channel] =
            static_cast<int8_t>(value);
      }
    }
  }
}

#if defined(__riscv_vector)
void PointwiseConvInt8Pixels6RangeC906(
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    const int32_t* output_multiplier, const int* output_shift,
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
    const uint16_t* output_right_shift,
#endif
    int pixel_start,
    int pixel_end, int input_depth, int output_depth,
    int output_channel_start, int output_channel_end, int input_offset,
    int output_offset, int activation_min, int activation_max,
    int8_t* output);

constexpr int kPointwiseInt8Pixels6FilterSentinel =
    std::numeric_limits<int>::min();
#endif

class PointwiseConvInt8Task : public cpu_backend_threadpool::Task {
 public:
  PointwiseConvInt8Task(const int8_t* input, const int8_t* packed_weights,
                        const int32_t* bias, const int32_t* output_multiplier,
                        const int* output_shift, int pixel_start, int pixel_end,
                        int input_depth, int output_depth, int input_offset,
                        int filter_offset, int output_offset,
                        int activation_min, int activation_max, int8_t* output)
      : input_(input),
        packed_weights_(packed_weights),
        bias_(bias),
        output_multiplier_(output_multiplier),
        output_shift_(output_shift),
        pixel_start_(pixel_start),
        pixel_end_(pixel_end),
        input_depth_(input_depth),
        output_depth_(output_depth),
        input_offset_(input_offset),
        filter_offset_(filter_offset),
        output_offset_(output_offset),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_(output) {}

  void Run() override {
    PointwiseConvInt8(input_ + pixel_start_ * input_depth_, packed_weights_,
                      bias_, output_multiplier_, output_shift_,
                      pixel_end_ - pixel_start_, input_depth_, output_depth_,
                      input_offset_, filter_offset_, output_offset_,
                      activation_min_, activation_max_,
                      output_ + pixel_start_ * output_depth_);
  }

 private:
  const int8_t* input_;
  const int8_t* packed_weights_;
  const int32_t* bias_;
  const int32_t* output_multiplier_;
  const int* output_shift_;
  int pixel_start_;
  int pixel_end_;
  int input_depth_;
  int output_depth_;
  int input_offset_;
  int filter_offset_;
  int output_offset_;
  int activation_min_;
  int activation_max_;
  int8_t* output_;
};

class PointwiseConvInt8ChannelTask : public cpu_backend_threadpool::Task {
 public:
  PointwiseConvInt8ChannelTask(
      const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
      const int32_t* output_multiplier, const int* output_shift,
      int pixel_count, int input_depth, int output_depth,
      int output_channel_start, int output_channel_end, int input_offset,
      int filter_offset, int output_offset, int activation_min,
      int activation_max, int8_t* output)
      : input_(input),
        packed_weights_(packed_weights),
        bias_(bias),
        output_multiplier_(output_multiplier),
        output_shift_(output_shift),
        pixel_count_(pixel_count),
        input_depth_(input_depth),
        output_depth_(output_depth),
        output_channel_start_(output_channel_start),
        output_channel_end_(output_channel_end),
        input_offset_(input_offset),
        filter_offset_(filter_offset),
        output_offset_(output_offset),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_(output) {}

  void Run() override {
    PointwiseConvInt8ChannelRange(
        input_, packed_weights_, bias_, output_multiplier_, output_shift_,
        pixel_count_, input_depth_, output_depth_, output_channel_start_,
        output_channel_end_, input_offset_, filter_offset_, output_offset_,
        activation_min_, activation_max_, output_);
  }

 private:
  const int8_t* input_;
  const int8_t* packed_weights_;
  const int32_t* bias_;
  const int32_t* output_multiplier_;
  const int* output_shift_;
  int pixel_count_;
  int input_depth_;
  int output_depth_;
  int output_channel_start_;
  int output_channel_end_;
  int input_offset_;
  int filter_offset_;
  int output_offset_;
  int activation_min_;
  int activation_max_;
  int8_t* output_;
};

#if defined(__riscv_vector)
bool TryPointwiseConvInt8ThreadedC906Pixels6(
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    const int32_t* output_multiplier, const int* output_shift,
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
    const uint16_t* output_right_shift,
#endif
    int pixel_count,
    int input_depth, int output_depth, int input_offset, int filter_offset,
    int output_offset, int activation_min, int activation_max, int8_t* output,
    CpuBackendContext* cpu_backend_context);
#endif

inline void PointwiseConvInt8Threaded(
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    const int32_t* output_multiplier, const int* output_shift,
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
    const uint16_t* output_right_shift,
#endif
    int pixel_count,
    int input_depth, int output_depth, int input_offset, int filter_offset,
    int output_offset, int activation_min, int activation_max, int8_t* output,
    CpuBackendContext* cpu_backend_context) {
#if defined(__riscv_vector)
  if (TryPointwiseConvInt8ThreadedC906Pixels6(
          input, packed_weights, bias, output_multiplier, output_shift,
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
          output_right_shift,
#endif
          pixel_count, input_depth, output_depth, input_offset, filter_offset,
          output_offset, activation_min, activation_max, output,
          cpu_backend_context)) {
    return;
  }
#endif
  const int pixel_tile = PointwiseInt8PixelBlock();
  const int pixel_blocks = (pixel_count + pixel_tile - 1) / pixel_tile;
  const int max_threads =
      std::max(1, cpu_backend_context->max_num_threads());
  static const int channel_split_mode =
      ReadRuntimeInt("TFLITE_RVV_QUANT_CHANNEL_SPLIT", -1);
  const bool force_channel_split = channel_split_mode > 0;
  const bool disable_channel_split = channel_split_mode == 0;
  const bool channel_split_shape =
      pixel_count <= 4 ||
      (pixel_count <= 64 && output_depth >= 256) ||
      (pixel_count <= 256 && output_depth >= 384) ||
      (force_channel_split && pixel_count <= 512);
  if (!disable_channel_split && VectorLengthBytes() == 16 &&
      channel_split_shape && output_depth >= 256 && max_threads > 1) {
    const int channel_block = 16;
    const int channel_blocks =
        (output_depth + channel_block - 1) / channel_block;
    const int channel_threads = std::min(max_threads, channel_blocks);
    std::vector<PointwiseConvInt8ChannelTask> channel_tasks;
    channel_tasks.reserve(channel_threads);
    int block_start = 0;
    for (int task = 0; task < channel_threads; ++task) {
      const int block_end =
          block_start +
          (channel_blocks - block_start) / (channel_threads - task);
      channel_tasks.emplace_back(
          input, packed_weights, bias, output_multiplier, output_shift,
          pixel_count, input_depth, output_depth, block_start * channel_block,
          std::min(output_depth, block_end * channel_block), input_offset,
          filter_offset, output_offset, activation_min, activation_max,
          output);
      block_start = block_end;
    }
    cpu_backend_threadpool::Execute(channel_tasks.size(), channel_tasks.data(),
                                    cpu_backend_context);
    return;
  }
  const int thread_count = std::min(max_threads, pixel_blocks);
  if (thread_count <= 1) {
    PointwiseConvInt8(input, packed_weights, bias, output_multiplier,
                      output_shift, pixel_count, input_depth, output_depth,
                      input_offset, filter_offset, output_offset,
                      activation_min, activation_max, output);
    return;
  }

  std::vector<PointwiseConvInt8Task> tasks;
  tasks.reserve(thread_count);
  int block_start = 0;
  for (int task = 0; task < thread_count; ++task) {
    const int block_end =
        block_start + (pixel_blocks - block_start) / (thread_count - task);
    const int pixel_start = block_start * pixel_tile;
    const int pixel_end = std::min(pixel_count, block_end * pixel_tile);
    tasks.emplace_back(input, packed_weights, bias, output_multiplier,
                       output_shift, pixel_start, pixel_end, input_depth,
                       output_depth, input_offset, filter_offset,
                       output_offset, activation_min, activation_max, output);
    block_start = block_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
}

inline void FullyConnectedF32ChannelRange(
    const float* input, const float* weights, const float* bias, int batches,
    int input_depth, int output_depth, int channel_start, int channel_end,
    float activation_min, float activation_max, float* output) {
  for (int batch = 0; batch < batches; ++batch) {
    const float* batch_input = input + batch * input_depth;
    int channel = channel_start;
#if defined(__riscv_vector)
    const size_t vlmax = __riscv_vsetvlmax_e32m8();
    for (; channel + 1 < channel_end; channel += 2) {
      const float* weights0 = weights + channel * input_depth;
      const float* weights1 = weights0 + input_depth;
      vfloat32m8_t acc0 = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
      vfloat32m8_t acc1 = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
      int k = 0;
      for (; k + static_cast<int>(vlmax) <= input_depth;
           k += static_cast<int>(vlmax)) {
        const vfloat32m8_t input_values =
            __riscv_vle32_v_f32m8(batch_input + k, vlmax);
        const vfloat32m8_t weights0_values =
            __riscv_vle32_v_f32m8(weights0 + k, vlmax);
        acc0 = __riscv_vfmacc_vv_f32m8(acc0, input_values, weights0_values,
                                       vlmax);
        const vfloat32m8_t weights1_values =
            __riscv_vle32_v_f32m8(weights1 + k, vlmax);
        acc1 = __riscv_vfmacc_vv_f32m8(acc1, input_values, weights1_values,
                                       vlmax);
      }
      const vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
      vfloat32m1_t reduced0 =
          __riscv_vfredusum_vs_f32m8_f32m1(acc0, zero, vlmax);
      vfloat32m1_t reduced1 =
          __riscv_vfredusum_vs_f32m8_f32m1(acc1, zero, vlmax);
      float sum0 = __riscv_vfmv_f_s_f32m1_f32(reduced0);
      float sum1 = __riscv_vfmv_f_s_f32m1_f32(reduced1);
      if (k < input_depth) {
        const size_t vl = __riscv_vsetvl_e32m8(input_depth - k);
        const vfloat32m8_t input_values =
            __riscv_vle32_v_f32m8(batch_input + k, vl);
        const vfloat32m8_t product0 = __riscv_vfmul_vv_f32m8(
            input_values, __riscv_vle32_v_f32m8(weights0 + k, vl), vl);
        const vfloat32m8_t product1 = __riscv_vfmul_vv_f32m8(
            input_values, __riscv_vle32_v_f32m8(weights1 + k, vl), vl);
        reduced0 = __riscv_vfredusum_vs_f32m8_f32m1(product0, zero, vl);
        reduced1 = __riscv_vfredusum_vs_f32m8_f32m1(product1, zero, vl);
        sum0 += __riscv_vfmv_f_s_f32m1_f32(reduced0);
        sum1 += __riscv_vfmv_f_s_f32m1_f32(reduced1);
      }
      sum0 += bias ? bias[channel] : 0.0f;
      sum1 += bias ? bias[channel + 1] : 0.0f;
      output[batch * output_depth + channel] =
          std::min(std::max(sum0, activation_min), activation_max);
      output[batch * output_depth + channel + 1] =
          std::min(std::max(sum1, activation_min), activation_max);
    }
#endif
    for (; channel < channel_end; ++channel) {
      float acc = bias ? bias[channel] : 0.0f;
      const float* channel_weights = weights + channel * input_depth;
      for (int k = 0; k < input_depth; ++k) {
        acc += batch_input[k] * channel_weights[k];
      }
      output[batch * output_depth + channel] =
          std::min(std::max(acc, activation_min), activation_max);
    }
  }
}

class FullyConnectedF32Task : public cpu_backend_threadpool::Task {
 public:
  FullyConnectedF32Task(const float* input, const float* weights,
                        const float* bias, int batches, int input_depth,
                        int output_depth, int channel_start, int channel_end,
                        float activation_min, float activation_max,
                        float* output)
      : input_(input),
        weights_(weights),
        bias_(bias),
        batches_(batches),
        input_depth_(input_depth),
        output_depth_(output_depth),
        channel_start_(channel_start),
        channel_end_(channel_end),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_(output) {}

  void Run() override {
    FullyConnectedF32ChannelRange(
        input_, weights_, bias_, batches_, input_depth_, output_depth_,
        channel_start_, channel_end_, activation_min_, activation_max_, output_);
  }

 private:
  const float* input_;
  const float* weights_;
  const float* bias_;
  int batches_;
  int input_depth_;
  int output_depth_;
  int channel_start_;
  int channel_end_;
  float activation_min_;
  float activation_max_;
  float* output_;
};

inline void FullyConnectedF32Threaded(
    const float* input, const float* weights, const float* bias, int batches,
    int input_depth, int output_depth, float activation_min,
    float activation_max, float* output,
    CpuBackendContext* cpu_backend_context) {
  const int max_threads =
      std::max(1, cpu_backend_context->max_num_threads());
  const int channel_pairs = (output_depth + 1) / 2;
  const int thread_count = std::min(max_threads, channel_pairs);
  if (thread_count <= 1) {
    FullyConnectedF32ChannelRange(
        input, weights, bias, batches, input_depth, output_depth, 0,
        output_depth, activation_min, activation_max, output);
    return;
  }

  std::vector<FullyConnectedF32Task> tasks;
  tasks.reserve(thread_count);
  int pair_start = 0;
  for (int task = 0; task < thread_count; ++task) {
    const int pair_end =
        pair_start + (channel_pairs - pair_start) / (thread_count - task);
    tasks.emplace_back(input, weights, bias, batches, input_depth, output_depth,
                       pair_start * 2, std::min(output_depth, pair_end * 2),
                       activation_min, activation_max, output);
    pair_start = pair_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
}

inline void FullyConnectedInt8ChannelRange(
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    int batches, int input_depth, int output_depth, int channel_start,
    int channel_end, int input_offset, int filter_offset,
    const int32_t* per_channel_multiplier, const int* per_channel_shift,
    int32_t output_multiplier, int output_shift, int output_offset,
    int activation_min, int activation_max, int8_t* output
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
    , const uint16_t* prepared_right_shift = nullptr
#endif
    ) {
#if defined(__riscv_vector)
  if (filter_offset == kPointwiseInt8Pixels6FilterSentinel) {
    PointwiseConvInt8Pixels6RangeC906(
        input, packed_weights, bias, per_channel_multiplier,
        per_channel_shift,
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
        prepared_right_shift,
#endif
        0, batches, input_depth, output_depth,
        channel_start, channel_end, input_offset, output_offset,
        activation_min, activation_max, output);
    return;
  }
#endif
  std::vector<int32_t> accumulators(channel_end - channel_start);
  for (int batch = 0; batch < batches; ++batch) {
    int channel = channel_start;
#if defined(__riscv_vector)
    while (channel < channel_end) {
      const size_t vl =
          __riscv_vsetvl_e16m2(static_cast<size_t>(channel_end - channel));
      vint32m4_t acc = bias ? __riscv_vle32_v_i32m4(bias + channel, vl)
                            : __riscv_vmv_v_x_i32m4(0, vl);
      for (int k = 0; k < input_depth; ++k) {
        vint8m1_t weights8 = __riscv_vle8_v_i8m1(
            packed_weights + k * output_depth + channel, vl);
        vint16m2_t weights16 = __riscv_vsext_vf2_i16m2(weights8, vl);
        if (filter_offset != 0) {
          weights16 = __riscv_vadd_vx_i16m2(
              weights16, static_cast<int16_t>(filter_offset), vl);
        }
        const int16_t input_value = static_cast<int16_t>(
            static_cast<int>(input[batch * input_depth + k]) + input_offset);
        acc = __riscv_vwmacc_vx_i32m4(acc, input_value, weights16, vl);
      }
      __riscv_vse32_v_i32m4(accumulators.data() + channel - channel_start, acc,
                            vl);
      channel += static_cast<int>(vl);
    }
#else
    for (; channel < channel_end; ++channel) {
      int32_t acc = bias ? bias[channel] : 0;
      for (int k = 0; k < input_depth; ++k) {
        acc += (input[batch * input_depth + k] + input_offset) *
               (packed_weights[k * output_depth + channel] + filter_offset);
      }
      accumulators[channel - channel_start] = acc;
    }
#endif
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
    if (GetRuntimeConfig().vector_requant_enabled &&
        per_channel_multiplier != nullptr && per_channel_shift != nullptr) {
      RequantizeInt8PerChannelExactRvv(
          accumulators.data(), 1, channel_end - channel_start,
          per_channel_multiplier + channel_start,
          per_channel_shift + channel_start, output_offset, activation_min,
          activation_max, output + batch * output_depth + channel_start);
      continue;
    }
#endif
    for (channel = channel_start; channel < channel_end; ++channel) {
      const int32_t multiplier = per_channel_multiplier
                                     ? per_channel_multiplier[channel]
                                     : output_multiplier;
      const int shift =
          per_channel_shift ? per_channel_shift[channel] : output_shift;
      int32_t value = MultiplyByQuantizedMultiplierExact(
          accumulators[channel - channel_start], multiplier, shift);
      value += output_offset;
      value = std::max(value, activation_min);
      value = std::min(value, activation_max);
      output[batch * output_depth + channel] = static_cast<int8_t>(value);
    }
  }
}

class FullyConnectedInt8Task : public cpu_backend_threadpool::Task {
 public:
  FullyConnectedInt8Task(const int8_t* input, const int8_t* packed_weights,
                         const int32_t* bias, int batches, int input_depth,
                         int output_depth, int channel_start, int channel_end,
                         int input_offset, int filter_offset,
                         const int32_t* per_channel_multiplier,
                         const int* per_channel_shift,
                         int32_t output_multiplier, int output_shift,
                         int output_offset, int activation_min,
                         int activation_max, int8_t* output
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
                         , const uint16_t* prepared_right_shift = nullptr
#endif
                         )
      : input_(input),
        packed_weights_(packed_weights),
        bias_(bias),
        batches_(batches),
        input_depth_(input_depth),
        output_depth_(output_depth),
        channel_start_(channel_start),
        channel_end_(channel_end),
        input_offset_(input_offset),
        filter_offset_(filter_offset),
        per_channel_multiplier_(per_channel_multiplier),
        per_channel_shift_(per_channel_shift),
        output_multiplier_(output_multiplier),
        output_shift_(output_shift),
        output_offset_(output_offset),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_(output)
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
        , prepared_right_shift_(prepared_right_shift)
#endif
        {}

  void Run() override {
    FullyConnectedInt8ChannelRange(
        input_, packed_weights_, bias_, batches_, input_depth_, output_depth_,
        channel_start_, channel_end_, input_offset_, filter_offset_,
        per_channel_multiplier_, per_channel_shift_, output_multiplier_,
        output_shift_, output_offset_, activation_min_, activation_max_,
        output_
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
        , prepared_right_shift_
#endif
        );
  }

 private:
  const int8_t* input_;
  const int8_t* packed_weights_;
  const int32_t* bias_;
  int batches_;
  int input_depth_;
  int output_depth_;
  int channel_start_;
  int channel_end_;
  int input_offset_;
  int filter_offset_;
  const int32_t* per_channel_multiplier_;
  const int* per_channel_shift_;
  int32_t output_multiplier_;
  int output_shift_;
  int output_offset_;
  int activation_min_;
  int activation_max_;
  int8_t* output_;
#if TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
  const uint16_t* prepared_right_shift_;
#endif
};

inline void FullyConnectedInt8Threaded(
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    int batches, int input_depth, int output_depth, int input_offset,
    int filter_offset, const int32_t* per_channel_multiplier,
    const int* per_channel_shift, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max, int8_t* output,
    CpuBackendContext* cpu_backend_context) {
  const int vector_channels =
      std::max(1, static_cast<int>(VectorLengthBytes()));
  const int channel_blocks =
      (output_depth + vector_channels - 1) / vector_channels;
  const int thread_count = std::min(
      std::max(1, cpu_backend_context->max_num_threads()), channel_blocks);
  if (thread_count <= 1) {
    FullyConnectedInt8ChannelRange(
        input, packed_weights, bias, batches, input_depth, output_depth, 0,
        output_depth, input_offset, filter_offset, per_channel_multiplier,
        per_channel_shift, output_multiplier, output_shift, output_offset,
        activation_min, activation_max, output);
    return;
  }

  std::vector<FullyConnectedInt8Task> tasks;
  tasks.reserve(thread_count);
  int block_start = 0;
  for (int task = 0; task < thread_count; ++task) {
    const int block_end =
        block_start + (channel_blocks - block_start) / (thread_count - task);
    const int channel_start = block_start * vector_channels;
    const int channel_end = std::min(output_depth, block_end * vector_channels);
    tasks.emplace_back(input, packed_weights, bias, batches, input_depth,
                       output_depth, channel_start, channel_end, input_offset,
                       filter_offset, per_channel_multiplier, per_channel_shift,
                       output_multiplier, output_shift, output_offset,
                       activation_min, activation_max, output);
    block_start = block_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
}
#endif

inline void PointwiseConvUInt8ToInt32Tile8(const uint8_t* input,
                                           const uint8_t* packed_weights,
                                           const int32_t* bias, int pixel_count,
                                           int input_depth, int output_depth,
                                           int input_offset, int filter_offset,
                                           int32_t* output) {
#if defined(__riscv_vector)
  int pixel = 0;
  const int eight_pixel_limit = pixel_count - pixel_count % 8;
  const int prefetch_distance = GetRuntimeConfig().pointwise_prefetch_distance;
  // Resolve the runtime override before any vector accumulator becomes live.
  // Otherwise GCC has to preserve an LMUL=2 value across the function-local
  // static initialization path in GetRuntimeConfig(), creating whole-register
  // spills in the inner channel loop.
  const bool use_k_unroll2 =
      UsePointwiseQuantKUnroll2(input_depth, output_depth);
  const bool panel_packed =
      UsePointwiseQuantPanelPack(input_depth, output_depth);
  const int panel_channels = PointwiseQuantPanelChannels();
  for (; pixel < eight_pixel_limit; pixel += 8) {
    int channel = 0;
    while (channel < output_depth) {
      const size_t vl =
          __riscv_vsetvl_e16m1(static_cast<size_t>(output_depth - channel));
      int weight_k_stride = output_depth;
      const uint8_t* channel_weights = panel_packed
          ? PointwisePanelChannelWeights(
                packed_weights, channel, input_depth, output_depth,
                panel_channels, &weight_k_stride)
          : packed_weights + channel;
      const vint32m2_t initial = bias
                                     ? __riscv_vle32_v_i32m2(bias + channel, vl)
                                     : __riscv_vmv_v_x_i32m2(0, vl);
      vint32m2_t acc0 = initial;
      vint32m2_t acc1 = initial;
      vint32m2_t acc2 = initial;
      vint32m2_t acc3 = initial;
      vint32m2_t acc4 = initial;
      vint32m2_t acc5 = initial;
      vint32m2_t acc6 = initial;
      vint32m2_t acc7 = initial;
      auto accumulate_k = [&](int k) {
        if (prefetch_distance > 0 && k + prefetch_distance < input_depth) {
          __builtin_prefetch(
              channel_weights +
                  (k + prefetch_distance) * weight_k_stride,
              0, 3);
        }
        const vuint8mf2_t weights8 = __riscv_vle8_v_u8mf2(
            channel_weights + k * weight_k_stride, vl);
        const vuint16m1_t weights_u16 = __riscv_vzext_vf2_u16m1(weights8, vl);
        vint16m1_t weights16 = __riscv_vreinterpret_v_u16m1_i16m1(weights_u16);
        if (filter_offset != 0) {
          weights16 = __riscv_vadd_vx_i16m1(
              weights16, static_cast<int16_t>(filter_offset), vl);
        }
        const int16_t input0 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 0) * input_depth + k]) +
            input_offset);
        const int16_t input1 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 1) * input_depth + k]) +
            input_offset);
        const int16_t input2 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 2) * input_depth + k]) +
            input_offset);
        const int16_t input3 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 3) * input_depth + k]) +
            input_offset);
        const int16_t input4 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 4) * input_depth + k]) +
            input_offset);
        const int16_t input5 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 5) * input_depth + k]) +
            input_offset);
        const int16_t input6 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 6) * input_depth + k]) +
            input_offset);
        const int16_t input7 = static_cast<int16_t>(
            static_cast<int>(input[(pixel + 7) * input_depth + k]) +
            input_offset);
        acc0 = __riscv_vwmacc_vx_i32m2(acc0, input0, weights16, vl);
        acc1 = __riscv_vwmacc_vx_i32m2(acc1, input1, weights16, vl);
        acc2 = __riscv_vwmacc_vx_i32m2(acc2, input2, weights16, vl);
        acc3 = __riscv_vwmacc_vx_i32m2(acc3, input3, weights16, vl);
        acc4 = __riscv_vwmacc_vx_i32m2(acc4, input4, weights16, vl);
        acc5 = __riscv_vwmacc_vx_i32m2(acc5, input5, weights16, vl);
        acc6 = __riscv_vwmacc_vx_i32m2(acc6, input6, weights16, vl);
        acc7 = __riscv_vwmacc_vx_i32m2(acc7, input7, weights16, vl);
      };
      int k = 0;
      if (use_k_unroll2) {
        for (; k + 1 < input_depth; k += 2) {
          accumulate_k(k);
          accumulate_k(k + 1);
        }
      }
      for (; k < input_depth; ++k) {
        accumulate_k(k);
      }
      __riscv_vse32_v_i32m2(output + (pixel + 0) * output_depth + channel, acc0,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 1) * output_depth + channel, acc1,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 2) * output_depth + channel, acc2,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 3) * output_depth + channel, acc3,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 4) * output_depth + channel, acc4,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 5) * output_depth + channel, acc5,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 6) * output_depth + channel, acc6,
                            vl);
      __riscv_vse32_v_i32m2(output + (pixel + 7) * output_depth + channel, acc7,
                            vl);
      channel += static_cast<int>(vl);
    }
  }
  for (; pixel < pixel_count; ++pixel) {
    int channel = 0;
    while (channel < output_depth) {
      const size_t vl =
          __riscv_vsetvl_e16m1(static_cast<size_t>(output_depth - channel));
      int weight_k_stride = output_depth;
      const uint8_t* channel_weights = panel_packed
          ? PointwisePanelChannelWeights(
                packed_weights, channel, input_depth, output_depth,
                panel_channels, &weight_k_stride)
          : packed_weights + channel;
      vint32m2_t acc = bias ? __riscv_vle32_v_i32m2(bias + channel, vl)
                            : __riscv_vmv_v_x_i32m2(0, vl);
      for (int k = 0; k < input_depth; ++k) {
        const vuint8mf2_t weights8 = __riscv_vle8_v_u8mf2(
            channel_weights + k * weight_k_stride, vl);
        const vuint16m1_t weights_u16 = __riscv_vzext_vf2_u16m1(weights8, vl);
        vint16m1_t weights16 = __riscv_vreinterpret_v_u16m1_i16m1(weights_u16);
        if (filter_offset != 0) {
          weights16 = __riscv_vadd_vx_i16m1(
              weights16, static_cast<int16_t>(filter_offset), vl);
        }
        const int16_t input_value = static_cast<int16_t>(
            static_cast<int>(input[pixel * input_depth + k]) + input_offset);
        acc = __riscv_vwmacc_vx_i32m2(acc, input_value, weights16, vl);
      }
      __riscv_vse32_v_i32m2(output + pixel * output_depth + channel, acc, vl);
      channel += static_cast<int>(vl);
    }
  }
#else
  for (int pixel = 0; pixel < pixel_count; ++pixel) {
    for (int channel = 0; channel < output_depth; ++channel) {
      int32_t acc = bias ? bias[channel] : 0;
      for (int k = 0; k < input_depth; ++k) {
        acc += (input[pixel * input_depth + k] + input_offset) *
               (packed_weights[k * output_depth + channel] + filter_offset);
      }
      output[pixel * output_depth + channel] = acc;
    }
  }
#endif
}

struct PointwiseUInt8FusedRequantParams {
  int32_t multiplier;
  int shift;
  bool shift_is_negative;
  int32_t output_offset;
  int32_t activation_min;
  int32_t activation_max;
  int output_stride;
  uint8_t* output;
};

#if defined(__riscv_vector)
// Converts a contiguous pixel block from uint8 to centered int16 once.  The
// pointwise MAC then reuses these values for every output-channel vector
// instead of repeating the zero-point add N/VL times.
inline void CenterPointwiseUInt8Input(const uint8_t* input, int element_count,
                                      int input_offset, int16_t* centered) {
  int offset = 0;
  while (offset < element_count) {
    const size_t vl = __riscv_vsetvl_e16m4(
        static_cast<size_t>(element_count - offset));
    const vuint8m2_t bytes = __riscv_vle8_v_u8m2(input + offset, vl);
    const vuint16m4_t wide = __riscv_vzext_vf2_u16m4(bytes, vl);
    vint16m4_t values = __riscv_vreinterpret_v_u16m4_i16m4(wide);
    values = __riscv_vadd_vx_i16m4(
        values, static_cast<int16_t>(input_offset), vl);
    __riscv_vse16_v_i16m4(centered + offset, values, vl);
    offset += static_cast<int>(vl);
  }
}
#endif

template <bool kNegativeShiftRequant>
inline void PointwiseConvUInt8ToInt32Impl(
    const uint8_t* input, const uint8_t* packed_weights, const int32_t* bias,
    int pixel_count, int input_depth, int output_depth, int input_offset,
    int filter_offset, int32_t* output, int output_channel_start,
    int output_channel_end,
    const PointwiseUInt8FusedRequantParams* fused_requant) {
#if defined(__riscv_vector)
  if (output_channel_end < 0) output_channel_end = output_depth;
  const bool panel_packed =
      UsePointwiseQuantPanelPack(input_depth, output_depth);
  const int panel_channels = PointwiseQuantPanelChannels();
  if (GetRuntimeConfig().pointwise_tile == 8 && output_channel_start == 0 &&
      output_channel_end == output_depth && fused_requant == nullptr) {
    PointwiseConvUInt8ToInt32Tile8(input, packed_weights, bias, pixel_count,
                                   input_depth, output_depth, input_offset,
                                   filter_offset, output);
    // Keep this as an ordinary call.  GCC 14 can otherwise form a sibling
    // tail call from this scalable-vector stack frame and reuse the same
    // temporary register for both the callee address and the dynamic stack
    // adjustment, producing `jr zero` when VLEN is wider than 128 bits.
    asm volatile("" ::: "memory");
    return;
  }
  const int local_output_depth =
      output_channel_end - output_channel_start;
  auto store = [&](vint32m4_t values, int pixel, int channel, size_t vl) {
#if !TFLITE_SINGLE_ROUNDING
    if (fused_requant != nullptr) {
      if constexpr (kNegativeShiftRequant) {
        RequantizeUInt8NegativeShiftExactRvv(
            values, fused_requant->multiplier, -fused_requant->shift,
            fused_requant->output_offset, fused_requant->activation_min,
            fused_requant->activation_max,
            fused_requant->output + pixel * fused_requant->output_stride +
                channel,
            vl);
        return;
      }
      RequantizeUInt8ExactRvv(
          values, fused_requant->multiplier, fused_requant->shift,
          fused_requant->output_offset, fused_requant->activation_min,
          fused_requant->activation_max,
          fused_requant->output + pixel * fused_requant->output_stride +
              channel,
          vl);
      return;
    }
#endif
    __riscv_vse32_v_i32m4(
        output + pixel * local_output_depth +
            (channel - output_channel_start),
        values, vl);
  };
  constexpr int kPixelBlock = TFLITE_RVV_UINT8_POINTWISE_PIXELS;
  int pixel = 0;
  const int blocked_pixel_limit = pixel_count - pixel_count % kPixelBlock;
  const int prefetch_distance = GetRuntimeConfig().pointwise_prefetch_distance;
#if TFLITE_RVV_UINT8_CENTER_INPUT_SUPPORT
  const bool center_input_once =
      GetRuntimeConfig().uint8_center_input_enabled && input_offset != 0;
  static thread_local std::vector<int16_t> centered_input_scratch;
  if (center_input_once &&
      centered_input_scratch.size() <
          static_cast<size_t>(kPixelBlock * input_depth)) {
    centered_input_scratch.resize(kPixelBlock * input_depth);
  }
  int16_t* const centered_input_scratch_data =
      centered_input_scratch.data();
#else
  constexpr bool center_input_once = false;
  int16_t* const centered_input_scratch_data = nullptr;
#endif
  // The caller folds the input offset away upstream, so input_offset arrives
  // as zero in the shipped configuration -- yet the k loop still adds it and
  // still narrows the sum to int16_t, because both are runtime values the
  // compiler cannot fold away.  When the offset is zero the raw byte is
  // already the value vwmacc needs, and uint8 widens into int16_t without a
  // narrowing conversion, so the load stands alone.  That removes an addw and
  // an slliw/sraiw pair per pixel per k -- three of the eight scalar
  // instructions in the hottest loop of this kernel.
  //
  // Adding zero and sign-extending a value that is already in range are both
  // identities, so results are bit-identical; the differential tests check
  // that rather than taking it on trust.  A non-zero offset keeps the original
  // path.
  const bool use_raw_input = UsePointwiseUInt8RawInput() &&
                             !center_input_once && input_offset == 0;
  for (; pixel < blocked_pixel_limit; pixel += kPixelBlock) {
    const int16_t* centered_input = nullptr;
    if (center_input_once) {
      CenterPointwiseUInt8Input(input + pixel * input_depth,
                                kPixelBlock * input_depth, input_offset,
                                centered_input_scratch_data);
      centered_input = centered_input_scratch_data;
    }
    int channel = output_channel_start;
    while (channel < output_channel_end) {
      const size_t vl =
          __riscv_vsetvl_e16m2(
              static_cast<size_t>(output_channel_end - channel));
      int weight_k_stride = output_depth;
      const uint8_t* channel_weights = panel_packed
          ? PointwisePanelChannelWeights(
                packed_weights, channel, input_depth, output_depth,
                panel_channels, &weight_k_stride)
          : packed_weights + channel;
      vint32m4_t acc0 = bias ? __riscv_vle32_v_i32m4(bias + channel, vl)
                             : __riscv_vmv_v_x_i32m4(0, vl);
      vint32m4_t acc1 = acc0;
      vint32m4_t acc2 = acc0;
      vint32m4_t acc3 = acc0;
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 5
      vint32m4_t acc4 = acc0;
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 6
      vint32m4_t acc5 = acc0;
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 7
      vint32m4_t acc6 = acc0;
#endif
      auto accumulate_values = [&](int k, int16_t input0, int16_t input1,
                                   int16_t input2, int16_t input3
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 5
                                   , int16_t input4
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 6
                                   , int16_t input5
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 7
                                   , int16_t input6
#endif
                                   ) {
        if (prefetch_distance > 0 && k + prefetch_distance < input_depth) {
          __builtin_prefetch(
              channel_weights +
                  (k + prefetch_distance) * weight_k_stride,
              0, 3);
        }
        const vuint8m1_t weights8 = __riscv_vle8_v_u8m1(
            channel_weights + k * weight_k_stride, vl);
        const vuint16m2_t weights_u16 = __riscv_vzext_vf2_u16m2(weights8, vl);
        vint16m2_t weights16 = __riscv_vreinterpret_v_u16m2_i16m2(weights_u16);
        if (filter_offset != 0) {
          weights16 = __riscv_vadd_vx_i16m2(
              weights16, static_cast<int16_t>(filter_offset), vl);
        }
        acc0 = __riscv_vwmacc_vx_i32m4(acc0, input0, weights16, vl);
        acc1 = __riscv_vwmacc_vx_i32m4(acc1, input1, weights16, vl);
        acc2 = __riscv_vwmacc_vx_i32m4(acc2, input2, weights16, vl);
        acc3 = __riscv_vwmacc_vx_i32m4(acc3, input3, weights16, vl);
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 5
        acc4 = __riscv_vwmacc_vx_i32m4(acc4, input4, weights16, vl);
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 6
        acc5 = __riscv_vwmacc_vx_i32m4(acc5, input5, weights16, vl);
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 7
        acc6 = __riscv_vwmacc_vx_i32m4(acc6, input6, weights16, vl);
#endif
      };
      auto run_k_loop = [&](auto&& accumulate_k) {
        int k = 0;
        if (UsePointwiseQuantKUnroll2(input_depth, output_depth)) {
          for (; k + 1 < input_depth; k += 2) {
            accumulate_k(k);
            accumulate_k(k + 1);
          }
        }
        for (; k < input_depth; ++k) accumulate_k(k);
      };
      if (center_input_once) {
        auto accumulate_centered = [&](int k) {
          accumulate_values(k, centered_input[0 * input_depth + k],
                            centered_input[1 * input_depth + k],
                            centered_input[2 * input_depth + k],
                            centered_input[3 * input_depth + k]
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 5
                            , centered_input[4 * input_depth + k]
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 6
                            , centered_input[5 * input_depth + k]
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 7
                            , centered_input[6 * input_depth + k]
#endif
                            );
        };
        run_k_loop(accumulate_centered);
      } else if (use_raw_input) {
        // The offset is already in the seed, so vwmacc takes the raw byte.
        // uint8 zero-extends into int16_t without a narrowing conversion, so
        // this compiles to the load alone.
        auto accumulate_prebiased = [&](int k) {
          accumulate_values(
              k,
              static_cast<int16_t>(input[(pixel + 0) * input_depth + k]),
              static_cast<int16_t>(input[(pixel + 1) * input_depth + k]),
              static_cast<int16_t>(input[(pixel + 2) * input_depth + k]),
              static_cast<int16_t>(input[(pixel + 3) * input_depth + k])
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 5
              , static_cast<int16_t>(input[(pixel + 4) * input_depth + k])
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 6
              , static_cast<int16_t>(input[(pixel + 5) * input_depth + k])
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 7
              , static_cast<int16_t>(input[(pixel + 6) * input_depth + k])
#endif
              );
        };
        run_k_loop(accumulate_prebiased);
      } else {
        auto accumulate_raw = [&](int k) {
          accumulate_values(
              k,
              static_cast<int16_t>(
                  static_cast<int>(
                      input[(pixel + 0) * input_depth + k]) +
                  input_offset),
              static_cast<int16_t>(
                  static_cast<int>(
                      input[(pixel + 1) * input_depth + k]) +
                  input_offset),
              static_cast<int16_t>(
                  static_cast<int>(
                      input[(pixel + 2) * input_depth + k]) +
                  input_offset),
              static_cast<int16_t>(
                  static_cast<int>(
                      input[(pixel + 3) * input_depth + k]) +
                  input_offset)
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 5
              , static_cast<int16_t>(
                  static_cast<int>(
                      input[(pixel + 4) * input_depth + k]) +
                  input_offset)
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 6
              , static_cast<int16_t>(
                  static_cast<int>(
                      input[(pixel + 5) * input_depth + k]) +
                  input_offset)
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 7
              , static_cast<int16_t>(
                  static_cast<int>(
                      input[(pixel + 6) * input_depth + k]) +
                  input_offset)
#endif
              );
        };
        run_k_loop(accumulate_raw);
      }
      store(acc0, pixel + 0, channel, vl);
      store(acc1, pixel + 1, channel, vl);
      store(acc2, pixel + 2, channel, vl);
      store(acc3, pixel + 3, channel, vl);
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 5
      store(acc4, pixel + 4, channel, vl);
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 6
      store(acc5, pixel + 5, channel, vl);
#endif
#if TFLITE_RVV_UINT8_POINTWISE_PIXELS >= 7
      store(acc6, pixel + 6, channel, vl);
#endif
      channel += static_cast<int>(vl);
    }
  }
  for (; pixel < pixel_count; ++pixel) {
    int channel = output_channel_start;
    while (channel < output_channel_end) {
      const size_t vl =
          __riscv_vsetvl_e16m2(
              static_cast<size_t>(output_channel_end - channel));
      int weight_k_stride = output_depth;
      const uint8_t* channel_weights = panel_packed
          ? PointwisePanelChannelWeights(
                packed_weights, channel, input_depth, output_depth,
                panel_channels, &weight_k_stride)
          : packed_weights + channel;
      vint32m4_t acc = bias ? __riscv_vle32_v_i32m4(bias + channel, vl)
                            : __riscv_vmv_v_x_i32m4(0, vl);
      for (int k = 0; k < input_depth; ++k) {
        const vuint8m1_t weights8 = __riscv_vle8_v_u8m1(
            channel_weights + k * weight_k_stride, vl);
        const vuint16m2_t weights_u16 = __riscv_vzext_vf2_u16m2(weights8, vl);
        vint16m2_t weights16 = __riscv_vreinterpret_v_u16m2_i16m2(weights_u16);
        if (filter_offset != 0) {
          weights16 = __riscv_vadd_vx_i16m2(
              weights16, static_cast<int16_t>(filter_offset), vl);
        }
        const int16_t input_value = static_cast<int16_t>(
            static_cast<int>(input[pixel * input_depth + k]) + input_offset);
        acc = __riscv_vwmacc_vx_i32m4(acc, input_value, weights16, vl);
      }
      store(acc, pixel, channel, vl);
      channel += static_cast<int>(vl);
    }
  }
#else
  if (output_channel_end < 0) output_channel_end = output_depth;
  const int local_output_depth =
      output_channel_end - output_channel_start;
  for (int pixel = 0; pixel < pixel_count; ++pixel) {
    for (int channel = output_channel_start; channel < output_channel_end;
         ++channel) {
      int32_t acc = bias ? bias[channel] : 0;
      for (int k = 0; k < input_depth; ++k) {
        const int input_value = input[pixel * input_depth + k] + input_offset;
        const int weight_value =
            packed_weights[k * output_depth + channel] + filter_offset;
        acc += input_value * weight_value;
      }
      output[pixel * local_output_depth +
             (channel - output_channel_start)] = acc;
    }
  }
#endif
}

inline void PointwiseConvUInt8ToInt32(
    const uint8_t* input, const uint8_t* packed_weights, const int32_t* bias,
    int pixel_count, int input_depth, int output_depth, int input_offset,
    int filter_offset, int32_t* output, int output_channel_start = 0,
    int output_channel_end = -1,
    const PointwiseUInt8FusedRequantParams* fused_requant = nullptr) {
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  if (fused_requant != nullptr && fused_requant->shift_is_negative) {
    PointwiseConvUInt8ToInt32Impl<true>(
        input, packed_weights, bias, pixel_count, input_depth, output_depth,
        input_offset, filter_offset, output, output_channel_start,
        output_channel_end, fused_requant);
    return;
  }
#endif
  PointwiseConvUInt8ToInt32Impl<false>(
      input, packed_weights, bias, pixel_count, input_depth, output_depth,
      input_offset, filter_offset, output, output_channel_start,
      output_channel_end, fused_requant);
}

#if !defined(TFLITE_RVV_STANDALONE)
inline void PointwiseConvUInt8(const uint8_t* input,
                               const uint8_t* packed_weights,
                               const int32_t* bias, int pixel_count,
                               int input_depth, int output_depth,
                               int input_offset, int filter_offset,
                               int32_t output_multiplier, int output_shift,
                               int output_offset, int activation_min,
                               int activation_max, uint8_t* output) {
  const int pixel_tile = GetRuntimeConfig().pointwise_tile;
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  if (pixel_tile == 4 && GetRuntimeConfig().vector_requant_enabled &&
      GetRuntimeConfig().fused_pointwise_requant_enabled) {
    const unsigned long previous_rounding_mode = SetRvvRoundToNearestUp();
    const PointwiseUInt8FusedRequantParams fused_requant{
        output_multiplier, output_shift,
        GetRuntimeConfig().negative_shift_requant_enabled && output_shift < 0,
        output_offset, activation_min, activation_max, output_depth, output};
    PointwiseConvUInt8ToInt32(
        input, packed_weights, bias, pixel_count, input_depth, output_depth,
        input_offset, filter_offset, nullptr, 0, output_depth, &fused_requant);
    RestoreRvvRoundingMode(previous_rounding_mode);
    return;
  }
#endif
  std::vector<int32_t> accumulators(pixel_tile * output_depth);
  for (int pixel = 0; pixel < pixel_count; pixel += pixel_tile) {
    const int block_pixels = std::min(pixel_tile, pixel_count - pixel);
    PointwiseConvUInt8ToInt32(input + pixel * input_depth, packed_weights, bias,
                              block_pixels, input_depth, output_depth,
                              input_offset, filter_offset, accumulators.data());
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
    if (GetRuntimeConfig().vector_requant_enabled) {
      RequantizeUInt8ExactRvv(accumulators.data(), block_pixels * output_depth,
                              output_multiplier, output_shift, output_offset,
                              activation_min, activation_max,
                              output + pixel * output_depth);
      continue;
    }
#endif
    for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
      for (int channel = 0; channel < output_depth; ++channel) {
        int32_t value = MultiplyByQuantizedMultiplierExact(
            accumulators[block_pixel * output_depth + channel],
            output_multiplier, output_shift);
        value += output_offset;
        value = std::max(value, activation_min);
        value = std::min(value, activation_max);
        output[(pixel + block_pixel) * output_depth + channel] =
            static_cast<uint8_t>(value);
      }
    }
  }
}

inline void PointwiseConvUInt8ChannelRange(
    const uint8_t* input, const uint8_t* packed_weights, const int32_t* bias,
    int pixel_count, int input_depth, int output_depth,
    int output_channel_start, int output_channel_end, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max,
    uint8_t* output) {
  const int channel_count = output_channel_end - output_channel_start;
  const int pixel_tile = GetRuntimeConfig().pointwise_tile;
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
  if (pixel_tile == 4 && GetRuntimeConfig().vector_requant_enabled &&
      GetRuntimeConfig().fused_pointwise_requant_enabled) {
    const unsigned long previous_rounding_mode = SetRvvRoundToNearestUp();
    const PointwiseUInt8FusedRequantParams fused_requant{
        output_multiplier, output_shift,
        GetRuntimeConfig().negative_shift_requant_enabled && output_shift < 0,
        output_offset, activation_min, activation_max, output_depth, output};
    PointwiseConvUInt8ToInt32(
        input, packed_weights, bias, pixel_count, input_depth, output_depth,
        input_offset, filter_offset, nullptr, output_channel_start,
        output_channel_end, &fused_requant);
    RestoreRvvRoundingMode(previous_rounding_mode);
    return;
  }
#endif
  std::vector<int32_t> accumulators(pixel_tile * channel_count);
  for (int pixel_start = 0; pixel_start < pixel_count;
       pixel_start += pixel_tile) {
    const int block_pixels =
        std::min(pixel_tile, pixel_count - pixel_start);
    PointwiseConvUInt8ToInt32(
        input + pixel_start * input_depth, packed_weights, bias, block_pixels,
        input_depth, output_depth, input_offset, filter_offset,
        accumulators.data(), output_channel_start, output_channel_end);
#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
    if (GetRuntimeConfig().vector_requant_enabled) {
      for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
        RequantizeUInt8ExactRvv(
            accumulators.data() + block_pixel * channel_count, channel_count,
            output_multiplier, output_shift, output_offset, activation_min,
            activation_max,
            output + (pixel_start + block_pixel) * output_depth +
                output_channel_start);
      }
      continue;
    }
#endif
    for (int block_pixel = 0; block_pixel < block_pixels; ++block_pixel) {
      for (int local_channel = 0; local_channel < channel_count;
           ++local_channel) {
        int32_t value = MultiplyByQuantizedMultiplierExact(
            accumulators[block_pixel * channel_count + local_channel],
            output_multiplier, output_shift);
        value += output_offset;
        value = std::max(value, activation_min);
        value = std::min(value, activation_max);
        output[(pixel_start + block_pixel) * output_depth +
               output_channel_start + local_channel] =
            static_cast<uint8_t>(value);
      }
    }
  }
}

class PointwiseConvUInt8Task : public cpu_backend_threadpool::Task {
 public:
  PointwiseConvUInt8Task(const uint8_t* input, const uint8_t* packed_weights,
                         const int32_t* bias, int pixel_start, int pixel_end,
                         int input_depth, int output_depth, int input_offset,
                         int filter_offset, int32_t output_multiplier,
                         int output_shift, int output_offset,
                         int activation_min, int activation_max,
                         uint8_t* output)
      : input_(input),
        packed_weights_(packed_weights),
        bias_(bias),
        pixel_start_(pixel_start),
        pixel_end_(pixel_end),
        input_depth_(input_depth),
        output_depth_(output_depth),
        input_offset_(input_offset),
        filter_offset_(filter_offset),
        output_multiplier_(output_multiplier),
        output_shift_(output_shift),
        output_offset_(output_offset),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_(output) {}

  void Run() override {
    PointwiseConvUInt8(input_ + pixel_start_ * input_depth_, packed_weights_,
                       bias_, pixel_end_ - pixel_start_, input_depth_,
                       output_depth_, input_offset_, filter_offset_,
                       output_multiplier_, output_shift_, output_offset_,
                       activation_min_, activation_max_,
                       output_ + pixel_start_ * output_depth_);
  }

 private:
  const uint8_t* input_;
  const uint8_t* packed_weights_;
  const int32_t* bias_;
  int pixel_start_;
  int pixel_end_;
  int input_depth_;
  int output_depth_;
  int input_offset_;
  int filter_offset_;
  int32_t output_multiplier_;
  int output_shift_;
  int output_offset_;
  int activation_min_;
  int activation_max_;
  uint8_t* output_;
};

class PointwiseConvUInt8ChannelTask : public cpu_backend_threadpool::Task {
 public:
  PointwiseConvUInt8ChannelTask(
      const uint8_t* input, const uint8_t* packed_weights,
      const int32_t* bias, int pixel_count, int input_depth, int output_depth,
      int output_channel_start, int output_channel_end, int input_offset,
      int filter_offset, int32_t output_multiplier, int output_shift,
      int output_offset, int activation_min, int activation_max,
      uint8_t* output)
      : input_(input),
        packed_weights_(packed_weights),
        bias_(bias),
        pixel_count_(pixel_count),
        input_depth_(input_depth),
        output_depth_(output_depth),
        output_channel_start_(output_channel_start),
        output_channel_end_(output_channel_end),
        input_offset_(input_offset),
        filter_offset_(filter_offset),
        output_multiplier_(output_multiplier),
        output_shift_(output_shift),
        output_offset_(output_offset),
        activation_min_(activation_min),
        activation_max_(activation_max),
        output_(output) {}

  void Run() override {
    PointwiseConvUInt8ChannelRange(
        input_, packed_weights_, bias_, pixel_count_, input_depth_,
        output_depth_, output_channel_start_, output_channel_end_,
        input_offset_, filter_offset_, output_multiplier_, output_shift_,
        output_offset_, activation_min_, activation_max_, output_);
  }

 private:
  const uint8_t* input_;
  const uint8_t* packed_weights_;
  const int32_t* bias_;
  int pixel_count_;
  int input_depth_;
  int output_depth_;
  int output_channel_start_;
  int output_channel_end_;
  int input_offset_;
  int filter_offset_;
  int32_t output_multiplier_;
  int output_shift_;
  int output_offset_;
  int activation_min_;
  int activation_max_;
  uint8_t* output_;
};

inline void PointwiseConvUInt8Threaded(
    const uint8_t* input, const uint8_t* packed_weights, const int32_t* bias,
    int pixel_count, int input_depth, int output_depth, int input_offset,
    int filter_offset, int32_t output_multiplier, int output_shift,
    int output_offset, int activation_min, int activation_max, uint8_t* output,
    CpuBackendContext* cpu_backend_context) {
  const int pixel_tile = GetRuntimeConfig().pointwise_tile;
  const int pixel_blocks = (pixel_count + pixel_tile - 1) / pixel_tile;
  const int max_threads =
      std::max(1, cpu_backend_context->max_num_threads());
  static const int channel_split_mode =
      ReadRuntimeInt("TFLITE_RVV_QUANT_CHANNEL_SPLIT", -1);
  const bool force_channel_split = channel_split_mode > 0;
  const bool disable_channel_split = channel_split_mode == 0;
  const bool channel_split_shape =
      pixel_count <= 4 ||
      (pixel_count <= 64 && output_depth >= 256) ||
      (pixel_count <= 256 && output_depth >= 384) ||
      (force_channel_split && pixel_count <= 512);
  if (!disable_channel_split && VectorLengthBytes() == 16 &&
      channel_split_shape && output_depth >= 256 && max_threads > 1) {
    const int channel_block = 16;
    const int channel_blocks =
        (output_depth + channel_block - 1) / channel_block;
    const int channel_threads = std::min(max_threads, channel_blocks);
    std::vector<PointwiseConvUInt8ChannelTask> channel_tasks;
    channel_tasks.reserve(channel_threads);
    int block_start = 0;
    for (int task = 0; task < channel_threads; ++task) {
      const int block_end =
          block_start +
          (channel_blocks - block_start) / (channel_threads - task);
      channel_tasks.emplace_back(
          input, packed_weights, bias, pixel_count, input_depth, output_depth,
          block_start * channel_block,
          std::min(output_depth, block_end * channel_block), input_offset,
          filter_offset, output_multiplier, output_shift, output_offset,
          activation_min, activation_max, output);
      block_start = block_end;
    }
    cpu_backend_threadpool::Execute(channel_tasks.size(), channel_tasks.data(),
                                    cpu_backend_context);
    return;
  }
  const int thread_count = std::min(max_threads, pixel_blocks);
  if (thread_count <= 1) {
    PointwiseConvUInt8(input, packed_weights, bias, pixel_count, input_depth,
                       output_depth, input_offset, filter_offset,
                       output_multiplier, output_shift, output_offset,
                       activation_min, activation_max, output);
    return;
  }

  std::vector<PointwiseConvUInt8Task> tasks;
  tasks.reserve(thread_count);
  int block_start = 0;
  for (int task = 0; task < thread_count; ++task) {
    const int block_end =
        block_start + (pixel_blocks - block_start) / (thread_count - task);
    const int pixel_start = block_start * pixel_tile;
    const int pixel_end = std::min(pixel_count, block_end * pixel_tile);
    tasks.emplace_back(input, packed_weights, bias, pixel_start, pixel_end,
                       input_depth, output_depth, input_offset, filter_offset,
                       output_multiplier, output_shift, output_offset,
                       activation_min, activation_max, output);
    block_start = block_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
}
#endif

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#endif  // TFLITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_GEMM_H_
