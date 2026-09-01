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
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "flatbuffers/flatbuffer_builder.h"
#include "tflite/schema/schema_generated.h"

namespace {

tflite::BuiltinOperator GetBuiltinCode(const tflite::OperatorCodeT &code) {
  return std::max(code.builtin_code, static_cast<tflite::BuiltinOperator>(
                                         code.deprecated_builtin_code));
}

bool IsPointwiseInt8Conv(const tflite::ModelT &model,
                         const tflite::SubGraphT &subgraph,
                         const tflite::OperatorT &operation) {
  if (operation.opcode_index >= model.operator_codes.size() ||
      GetBuiltinCode(*model.operator_codes[operation.opcode_index]) !=
          tflite::BuiltinOperator_CONV_2D ||
      operation.inputs.size() < 2 || operation.outputs.empty()) {
    return false;
  }
  const int filter_index = operation.inputs[1];
  const int output_index = operation.outputs[0];
  if (filter_index < 0 || output_index < 0 ||
      static_cast<size_t>(filter_index) >= subgraph.tensors.size() ||
      static_cast<size_t>(output_index) >= subgraph.tensors.size()) {
    return false;
  }
  const tflite::TensorT &filter = *subgraph.tensors[filter_index];
  const tflite::TensorT &output = *subgraph.tensors[output_index];
  return filter.shape.size() == 4 && filter.shape[1] == 1 &&
         filter.shape[2] == 1 && output.type == tflite::TensorType_INT8;
}

bool IsDepthwiseInt8Conv(const tflite::ModelT &model,
                         const tflite::SubGraphT &subgraph,
                         const tflite::OperatorT &operation) {
  if (operation.opcode_index >= model.operator_codes.size() ||
      GetBuiltinCode(*model.operator_codes[operation.opcode_index]) !=
          tflite::BuiltinOperator_DEPTHWISE_CONV_2D ||
      operation.inputs.size() < 2 || operation.outputs.empty()) {
    return false;
  }
  const int filter_index = operation.inputs[1];
  const int output_index = operation.outputs[0];
  if (filter_index < 0 || output_index < 0 ||
      static_cast<size_t>(filter_index) >= subgraph.tensors.size() ||
      static_cast<size_t>(output_index) >= subgraph.tensors.size()) {
    return false;
  }
  const tflite::TensorT &filter = *subgraph.tensors[filter_index];
  const tflite::TensorT &output = *subgraph.tensors[output_index];
  return filter.type == tflite::TensorType_INT8 &&
         output.type == tflite::TensorType_INT8;
}

bool ScaleFilterAndBias(tflite::SubGraphT *subgraph,
                        tflite::OperatorT *operation,
                        const char *operator_name) {
  constexpr float kScaleFactor = 33554432.0f; // 2^25.
  for (int input_position : {1, 2}) {
    if (static_cast<size_t>(input_position) >= operation->inputs.size()) {
      continue;
    }
    const int tensor_index = operation->inputs[input_position];
    if (tensor_index < 0 ||
        static_cast<size_t>(tensor_index) >= subgraph->tensors.size()) {
      continue;
    }
    tflite::TensorT &tensor = *subgraph->tensors[tensor_index];
    if (tensor.quantization == nullptr || tensor.quantization->scale.empty()) {
      std::cerr << operator_name << " filter/bias is missing scales\n";
      return false;
    }
    for (float &scale : tensor.quantization->scale) {
      scale *= kScaleFactor;
    }
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4) {
    std::cerr << "Usage: make_narrow_activation_model input.tflite "
                 "output.tflite "
                 "[narrow-activation|narrow-depthwise|positive-shift|"
                 "positive-depthwise-shift]\n";
    return 2;
  }
  const std::string mode = argc == 4 ? argv[3] : "narrow-activation";
  if (mode != "narrow-activation" && mode != "narrow-depthwise" &&
      mode != "positive-shift" && mode != "positive-depthwise-shift") {
    std::cerr << "Unknown mode: " << mode << '\n';
    return 2;
  }
  std::ifstream input_stream(argv[1], std::ios::binary);
  if (!input_stream) {
    std::cerr << "Cannot open " << argv[1] << '\n';
    return 2;
  }
  const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(input_stream),
                                   std::istreambuf_iterator<char>()};
  flatbuffers::Verifier verifier(bytes.data(), bytes.size());
  if (!tflite::VerifyModelBuffer(verifier)) {
    std::cerr << "Invalid TFLite model\n";
    return 2;
  }

  std::unique_ptr<tflite::ModelT> model = tflite::UnPackModel(bytes.data());
  int changed = 0;
  for (auto &subgraph : model->subgraphs) {
    for (auto &operation : subgraph->operators) {
      const bool select_depthwise =
          mode == "narrow-depthwise" || mode == "positive-depthwise-shift";
      if (select_depthwise) {
        if (!IsDepthwiseInt8Conv(*model, *subgraph, *operation))
          continue;
        if (mode == "narrow-depthwise") {
          tflite::DepthwiseConv2DOptionsT *options =
              operation->builtin_options.AsDepthwiseConv2DOptions();
          if (options == nullptr) {
            std::cerr << "Depthwise Conv2D is missing DepthwiseConv2DOptions\n";
            return 2;
          }
          options->fused_activation_function =
              tflite::ActivationFunctionType_RELU_N1_TO_1;
        } else if (!ScaleFilterAndBias(subgraph.get(), operation.get(),
                                       "Depthwise")) {
          return 2;
        }
      } else {
        if (!IsPointwiseInt8Conv(*model, *subgraph, *operation))
          continue;
        tflite::Conv2DOptionsT *options =
            operation->builtin_options.AsConv2DOptions();
        if (options == nullptr) {
          std::cerr << "Pointwise Conv2D is missing Conv2DOptions\n";
          return 2;
        }
        if (mode == "narrow-activation") {
          options->fused_activation_function =
              tflite::ActivationFunctionType_RELU_N1_TO_1;
        } else if (!ScaleFilterAndBias(subgraph.get(), operation.get(),
                                       "Pointwise")) {
          return 2;
        }
      }
      ++changed;
    }
  }
  if (changed == 0) {
    std::cerr << "No matching INT8 convolution operators found\n";
    return 2;
  }

  flatbuffers::FlatBufferBuilder builder(bytes.size());
  tflite::FinishModelBuffer(builder, tflite::Model::Pack(builder, model.get()));
  std::ofstream output_stream(argv[2], std::ios::binary | std::ios::trunc);
  output_stream.write(
      reinterpret_cast<const char *>(builder.GetBufferPointer()),
      static_cast<std::streamsize>(builder.GetSize()));
  if (!output_stream) {
    std::cerr << "Cannot write " << argv[2] << '\n';
    return 2;
  }
  std::cout << "mode=" << mode << ",changed_conv=" << changed << '\n';
  return 0;
}
