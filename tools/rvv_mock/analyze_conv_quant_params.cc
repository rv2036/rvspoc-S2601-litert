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
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "tflite/schema/schema_generated.h"

namespace {

int QuantizeMultiplierShift(double multiplier) {
  if (multiplier == 0.0) return 0;
  int shift = 0;
  const double fraction = std::frexp(multiplier, &shift);
  int64_t fixed = static_cast<int64_t>(std::round(fraction * (1LL << 31)));
  if (fixed == (1LL << 31)) ++shift;
  return shift < -31 ? 0 : shift;
}

tflite::BuiltinOperator GetBuiltinCode(const tflite::OperatorCode* code) {
  return std::max(
      code->builtin_code(),
      static_cast<tflite::BuiltinOperator>(code->deprecated_builtin_code()));
}

double FirstScale(const tflite::Tensor* tensor) {
  const auto* quantization = tensor->quantization();
  if (quantization == nullptr || quantization->scale() == nullptr ||
      quantization->scale()->size() == 0) {
    return 0.0;
  }
  return quantization->scale()->Get(0);
}

int FirstZeroPoint(const tflite::Tensor* tensor) {
  const auto* quantization = tensor->quantization();
  if (quantization == nullptr || quantization->zero_point() == nullptr ||
      quantization->zero_point()->size() == 0) {
    return 0;
  }
  return static_cast<int>(quantization->zero_point()->Get(0));
}

struct ActivationRange {
  int type_min;
  int type_max;
  int activation_min;
  int activation_max;
};

ActivationRange GetActivationRange(
    tflite::TensorType type, tflite::ActivationFunctionType activation,
    double scale, int zero_point) {
  const int type_min =
      type == tflite::TensorType_INT8 ? -128 : 0;
  const int type_max =
      type == tflite::TensorType_INT8 ? 127 : 255;
  auto quantize = [&](double value) {
    return zero_point + static_cast<int>(std::round(value / scale));
  };
  int activation_min = type_min;
  int activation_max = type_max;
  if (activation == tflite::ActivationFunctionType_RELU ||
      activation == tflite::ActivationFunctionType_RELU6) {
    activation_min = std::max(type_min, quantize(0.0));
  } else if (activation == tflite::ActivationFunctionType_RELU_N1_TO_1) {
    activation_min = std::max(type_min, quantize(-1.0));
  }
  if (activation == tflite::ActivationFunctionType_RELU6) {
    activation_max = std::min(type_max, quantize(6.0));
  } else if (activation ==
             tflite::ActivationFunctionType_RELU_N1_TO_1) {
    activation_max = std::min(type_max, quantize(1.0));
  }
  return {type_min, type_max, activation_min, activation_max};
}

int Dimension(const tflite::Tensor* tensor, int index) {
  return tensor->shape()->Get(index);
}

}  // namespace

int main(int argc, char** argv) {
  const bool analyze_depthwise =
      argc == 3 && std::string(argv[1]) == "--depthwise";
  if (argc != 2 && !analyze_depthwise) {
    std::cerr << "Usage: analyze_conv_quant_params [--depthwise] "
                 "model.tflite\n";
    return 2;
  }
  const char* model_path = analyze_depthwise ? argv[2] : argv[1];
  std::ifstream stream(model_path, std::ios::binary);
  if (!stream) {
    std::cerr << "Cannot open " << model_path << '\n';
    return 2;
  }
  const std::vector<char> bytes((std::istreambuf_iterator<char>(stream)),
                                std::istreambuf_iterator<char>());
  flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
  if (!tflite::VerifyModelBuffer(verifier)) {
    std::cerr << "Invalid TFLite model\n";
    return 2;
  }

  const tflite::Model* model = tflite::GetModel(bytes.data());
  const auto* subgraph = model->subgraphs()->Get(0);
  const auto* tensors = subgraph->tensors();
  std::map<int, int64_t> weighted_shift_counts;
  std::map<int, int64_t> channel_shift_counts;
  int64_t total_output_elements = 0;
  int64_t uniform_vl16_output_elements = 0;
  std::cout << "node,m,k,n,input_h,input_w,output_h,output_w,filter_h,"
               "filter_w,stride_h,stride_w,type,activation,output_scale,"
               "output_zero_point,"
               "activation_min,activation_max,min_is_type_min,max_is_type_max,"
               "channels,distinct_shifts,min_shift,max_shift,"
               "dominant_shift,dominant_channels,output_elements,"
               "uniform_vl16_blocks,vl16_blocks,uniform_vl16_channels,"
               "uniform_vl16_output_elements\n";
  for (uint32_t node = 0; node < subgraph->operators()->size(); ++node) {
    const auto* operation = subgraph->operators()->Get(node);
    const auto* code = model->operator_codes()->Get(operation->opcode_index());
    const tflite::BuiltinOperator expected_operator =
        analyze_depthwise ? tflite::BuiltinOperator_DEPTHWISE_CONV_2D
                          : tflite::BuiltinOperator_CONV_2D;
    if (GetBuiltinCode(code) != expected_operator ||
        operation->inputs()->size() < 2 ||
        operation->outputs()->size() < 1) {
      continue;
    }
    const auto* input = tensors->Get(operation->inputs()->Get(0));
    const auto* filter = tensors->Get(operation->inputs()->Get(1));
    const auto* output = tensors->Get(operation->outputs()->Get(0));
    if (input->type() == tflite::TensorType_FLOAT32 ||
        input->shape()->size() != 4 || filter->shape()->size() != 4 ||
        output->shape()->size() != 4 ||
        (!analyze_depthwise &&
         (Dimension(filter, 1) != 1 || Dimension(filter, 2) != 1))) {
      continue;
    }
    const double input_scale = FirstScale(input);
    const double output_scale = FirstScale(output);
    const int output_zero_point = FirstZeroPoint(output);
    tflite::ActivationFunctionType activation =
        tflite::ActivationFunctionType_NONE;
    int stride_height = 1;
    int stride_width = 1;
    if (analyze_depthwise) {
      const auto* options =
          operation->builtin_options_as_DepthwiseConv2DOptions();
      if (options != nullptr) {
        activation = options->fused_activation_function();
        stride_height = options->stride_h();
        stride_width = options->stride_w();
      }
    } else {
      const auto* options = operation->builtin_options_as_Conv2DOptions();
      if (options != nullptr) {
        activation = options->fused_activation_function();
        stride_height = options->stride_h();
        stride_width = options->stride_w();
      }
    }
    const ActivationRange activation_range = GetActivationRange(
        output->type(), activation, output_scale, output_zero_point);
    const auto* filter_scales = filter->quantization()->scale();
    if (input_scale == 0.0 || output_scale == 0.0 ||
        filter_scales == nullptr || filter_scales->size() == 0) {
      continue;
    }
    const int m = Dimension(output, 0) * Dimension(output, 1) *
                  Dimension(output, 2);
    const int k = analyze_depthwise
                      ? Dimension(filter, 1) * Dimension(filter, 2)
                      : Dimension(filter, 3);
    const int n = analyze_depthwise ? Dimension(output, 3)
                                    : Dimension(filter, 0);
    std::map<int, int> shifts;
    std::vector<int> channel_shifts(n);
    for (int channel = 0; channel < n; ++channel) {
      const uint32_t scale_index = filter_scales->size() == 1 ? 0 : channel;
      const double real_multiplier =
          input_scale * filter_scales->Get(scale_index) / output_scale;
      channel_shifts[channel] = QuantizeMultiplierShift(real_multiplier);
      ++shifts[channel_shifts[channel]];
    }
    const auto dominant = std::max_element(
        shifts.begin(), shifts.end(),
        [](const auto& lhs, const auto& rhs) { return lhs.second < rhs.second; });
    const int64_t output_elements = static_cast<int64_t>(m) * n;
    int uniform_blocks = 0;
    int total_blocks = 0;
    int uniform_channels = 0;
    for (int channel = 0; channel < n; channel += 16) {
      const int block_end = std::min(channel + 16, n);
      ++total_blocks;
      if (std::all_of(channel_shifts.begin() + channel,
                      channel_shifts.begin() + block_end,
                      [&](int shift) {
                        return shift == channel_shifts[channel];
                      })) {
        ++uniform_blocks;
        uniform_channels += block_end - channel;
      }
    }
    total_output_elements += output_elements;
    uniform_vl16_output_elements += static_cast<int64_t>(m) * uniform_channels;
    for (const auto& [shift, count] : shifts) {
      channel_shift_counts[shift] += count;
      weighted_shift_counts[shift] += static_cast<int64_t>(m) * count;
    }
    std::cout << node << ',' << m << ',' << k << ',' << n << ','
              << Dimension(input, 1) << ',' << Dimension(input, 2) << ','
              << Dimension(output, 1) << ',' << Dimension(output, 2) << ','
              << Dimension(filter, 1) << ',' << Dimension(filter, 2) << ','
              << stride_height << ',' << stride_width << ','
              << tflite::EnumNameTensorType(output->type()) << ','
              << tflite::EnumNameActivationFunctionType(activation) << ','
              << std::setprecision(9) << output_scale << ','
              << output_zero_point << ',' << activation_range.activation_min
              << ',' << activation_range.activation_max << ','
              << (activation_range.activation_min == activation_range.type_min)
              << ','
              << (activation_range.activation_max == activation_range.type_max)
              << ',' << n << ','
              << shifts.size() << ',' << shifts.begin()->first << ','
              << shifts.rbegin()->first << ',' << dominant->first << ','
              << dominant->second << ',' << output_elements << ','
              << uniform_blocks << ',' << total_blocks << ','
              << uniform_channels << ','
              << static_cast<int64_t>(m) * uniform_channels << '\n';
  }
  std::cerr << "vl16_summary,total_output_elements,uniform_output_elements,"
               "uniform_fraction\n";
  std::cerr << "vl16_summary," << total_output_elements << ','
            << uniform_vl16_output_elements << ',' << std::setprecision(9)
            << (total_output_elements == 0
                    ? 0.0
                    : static_cast<double>(uniform_vl16_output_elements) /
                          total_output_elements)
            << '\n';
  std::cerr << "shift,channels,output_elements\n";
  for (const auto& [shift, channels] : channel_shift_counts) {
    std::cerr << shift << ',' << channels << ',' << weighted_shift_counts[shift]
              << '\n';
  }
  return 0;
}
