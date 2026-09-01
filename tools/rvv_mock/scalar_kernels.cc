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
#include "tools/rvv_mock/scalar_kernels.h"

#include <algorithm>

namespace rvv_mock {

void DirectConv2DF32Scalar(
    const tflite::optimized_ops::rvv::DirectConv2DParams& params,
    const float* input, const float* packed_weights, const float* bias,
    float activation_min, float activation_max, float* output) {
  for (int output_y = 0; output_y < params.output_height; ++output_y) {
    const int input_y_origin =
        output_y * params.stride_height - params.pad_height;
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
  }
}

void DirectConv2DInt8ToInt32Scalar(
    const tflite::optimized_ops::rvv::DirectConv2DParams& params,
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    int input_offset, int32_t* output) {
  for (int output_y = 0; output_y < params.output_height; ++output_y) {
    const int input_y_origin =
        output_y * params.stride_height - params.pad_height;
    for (int output_x = 0; output_x < params.output_width; ++output_x) {
      const int input_x_origin =
          output_x * params.stride_width - params.pad_width;
      for (int output_channel = 0; output_channel < params.output_depth;
           ++output_channel) {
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
                (filter_y * params.filter_width + filter_x) *
                params.input_depth;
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
        output[(output_y * params.output_width + output_x) *
                   params.output_depth +
               output_channel] = acc;
      }
    }
  }
}

void DirectConv2DUInt8ToInt32Scalar(
    const tflite::optimized_ops::rvv::DirectConv2DParams& params,
    const uint8_t* input, const uint8_t* packed_weights, const int32_t* bias,
    int input_offset, int filter_offset, int32_t* output) {
  for (int output_y = 0; output_y < params.output_height; ++output_y) {
    const int input_y_origin =
        output_y * params.stride_height - params.pad_height;
    for (int output_x = 0; output_x < params.output_width; ++output_x) {
      const int input_x_origin =
          output_x * params.stride_width - params.pad_width;
      for (int output_channel = 0; output_channel < params.output_depth;
           ++output_channel) {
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
                (filter_y * params.filter_width + filter_x) *
                params.input_depth;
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
        output[(output_y * params.output_width + output_x) *
                   params.output_depth +
               output_channel] = acc;
      }
    }
  }
}

void PointwiseConvF32Scalar(const float* input, const float* packed_weights,
                            const float* bias, int pixel_count, int input_depth,
                            int output_depth, float activation_min,
                            float activation_max, float* output) {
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
}

void PointwiseConvInt8ToInt32Scalar(const int8_t* input,
                                    const int8_t* packed_weights,
                                    const int32_t* bias, int pixel_count,
                                    int input_depth, int output_depth,
                                    int input_offset, int filter_offset,
                                    int32_t* output) {
  for (int pixel = 0; pixel < pixel_count; ++pixel) {
    for (int channel = 0; channel < output_depth; ++channel) {
      int32_t acc = bias ? bias[channel] : 0;
      for (int k = 0; k < input_depth; ++k) {
        const int input_value = input[pixel * input_depth + k] + input_offset;
        const int weight_value =
            packed_weights[k * output_depth + channel] + filter_offset;
        acc += input_value * weight_value;
      }
      output[pixel * output_depth + channel] = acc;
    }
  }
}

void PointwiseConvUInt8ToInt32Scalar(const uint8_t* input,
                                     const uint8_t* packed_weights,
                                     const int32_t* bias, int pixel_count,
                                     int input_depth, int output_depth,
                                     int input_offset, int filter_offset,
                                     int32_t* output) {
  for (int pixel = 0; pixel < pixel_count; ++pixel) {
    for (int channel = 0; channel < output_depth; ++channel) {
      int32_t acc = bias ? bias[channel] : 0;
      for (int k = 0; k < input_depth; ++k) {
        const int input_value = input[pixel * input_depth + k] + input_offset;
        const int weight_value =
            packed_weights[k * output_depth + channel] + filter_offset;
        acc += input_value * weight_value;
      }
      output[pixel * output_depth + channel] = acc;
    }
  }
}

void DepthwiseConv3x3F32Scalar(
    const tflite::optimized_ops::rvv::Depthwise3x3Params& params,
    const float* input, const float* filter, const float* bias,
    float activation_min, float activation_max, float* output) {
  for (int out_y = 0; out_y < params.output_height; ++out_y) {
    const int input_y_origin = out_y * params.stride_height - params.pad_height;
    for (int out_x = 0; out_x < params.output_width; ++out_x) {
      const int input_x_origin = out_x * params.stride_width - params.pad_width;
      for (int channel = 0; channel < params.channels; ++channel) {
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
    }
  }
}

void DepthwiseConv3x3Int8ToInt32Scalar(
    const tflite::optimized_ops::rvv::Depthwise3x3Params& params,
    const int8_t* input, const int8_t* filter, const int32_t* bias,
    int input_offset, int filter_offset, int32_t* output) {
  for (int out_y = 0; out_y < params.output_height; ++out_y) {
    const int input_y_origin = out_y * params.stride_height - params.pad_height;
    for (int out_x = 0; out_x < params.output_width; ++out_x) {
      const int input_x_origin = out_x * params.stride_width - params.pad_width;
      for (int channel = 0; channel < params.channels; ++channel) {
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
    }
  }
}

}  // namespace rvv_mock
