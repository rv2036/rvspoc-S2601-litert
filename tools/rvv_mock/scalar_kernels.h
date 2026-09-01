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
#ifndef LITERT_TOOLS_RVV_MOCK_SCALAR_KERNELS_H_
#define LITERT_TOOLS_RVV_MOCK_SCALAR_KERNELS_H_

#include <cstdint>

#include "tflite/kernels/internal/optimized/rvv/rvv_depthwise.h"
#include "tflite/kernels/internal/optimized/rvv/rvv_gemm.h"

namespace rvv_mock {

void DirectConv2DF32Scalar(
    const tflite::optimized_ops::rvv::DirectConv2DParams& params,
    const float* input, const float* packed_weights, const float* bias,
    float activation_min, float activation_max, float* output);

void DirectConv2DInt8ToInt32Scalar(
    const tflite::optimized_ops::rvv::DirectConv2DParams& params,
    const int8_t* input, const int8_t* packed_weights, const int32_t* bias,
    int input_offset, int32_t* output);

void DirectConv2DUInt8ToInt32Scalar(
    const tflite::optimized_ops::rvv::DirectConv2DParams& params,
    const uint8_t* input, const uint8_t* packed_weights, const int32_t* bias,
    int input_offset, int filter_offset, int32_t* output);

void PointwiseConvF32Scalar(const float* input, const float* packed_weights,
                            const float* bias, int pixel_count, int input_depth,
                            int output_depth, float activation_min,
                            float activation_max, float* output);

void PointwiseConvInt8ToInt32Scalar(const int8_t* input,
                                    const int8_t* packed_weights,
                                    const int32_t* bias, int pixel_count,
                                    int input_depth, int output_depth,
                                    int input_offset, int filter_offset,
                                    int32_t* output);

void PointwiseConvUInt8ToInt32Scalar(const uint8_t* input,
                                     const uint8_t* packed_weights,
                                     const int32_t* bias, int pixel_count,
                                     int input_depth, int output_depth,
                                     int input_offset, int filter_offset,
                                     int32_t* output);

void DepthwiseConv3x3F32Scalar(
    const tflite::optimized_ops::rvv::Depthwise3x3Params& params,
    const float* input, const float* filter, const float* bias,
    float activation_min, float activation_max, float* output);

void DepthwiseConv3x3Int8ToInt32Scalar(
    const tflite::optimized_ops::rvv::Depthwise3x3Params& params,
    const int8_t* input, const int8_t* filter, const int32_t* bias,
    int input_offset, int filter_offset, int32_t* output);

}  // namespace rvv_mock

#endif  // LITERT_TOOLS_RVV_MOCK_SCALAR_KERNELS_H_
