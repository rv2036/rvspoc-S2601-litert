# Copyright 2026 The LiteRT Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.16)
project(litert_rvv_mock LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(LITERT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

add_library(rvv_scalar OBJECT scalar_kernels.cc)
target_include_directories(rvv_scalar PRIVATE "${LITERT_ROOT}")
target_compile_definitions(rvv_scalar PRIVATE TFLITE_RVV_STANDALONE=1)
target_compile_options(rvv_scalar PRIVATE
  -O3
  -DNDEBUG
  -march=rv64gc
  -mabi=lp64d
  -fno-tree-vectorize
)

add_executable(rvv_mock rvv_mock.cc $<TARGET_OBJECTS:rvv_scalar>)
target_include_directories(rvv_mock PRIVATE "${LITERT_ROOT}")
target_compile_definitions(rvv_mock PRIVATE TFLITE_RVV_STANDALONE=1)
target_compile_options(rvv_mock PRIVATE -O3 -DNDEBUG -Wall -Wextra)

add_executable(rvv_requant_bench requant_bench.cc)
target_include_directories(rvv_requant_bench PRIVATE "${LITERT_ROOT}")
target_compile_definitions(rvv_requant_bench PRIVATE TFLITE_RVV_STANDALONE=1)
target_compile_options(rvv_requant_bench PRIVATE -O3 -DNDEBUG -Wall -Wextra)

add_executable(analyze_conv_quant_params analyze_conv_quant_params.cc)
target_include_directories(analyze_conv_quant_params PRIVATE
  "${LITERT_ROOT}"
  "${LITERT_ROOT}/build-host/flatbuffers/include"
)
target_compile_options(analyze_conv_quant_params PRIVATE
  -O2 -DNDEBUG -Wall -Wextra
)

add_executable(make_narrow_activation_model make_narrow_activation_model.cc)
target_include_directories(make_narrow_activation_model PRIVATE
  "${LITERT_ROOT}"
  "${LITERT_ROOT}/build-host/flatbuffers/include"
)
target_compile_options(make_narrow_activation_model PRIVATE
  -O2 -DNDEBUG -Wall -Wextra
)
