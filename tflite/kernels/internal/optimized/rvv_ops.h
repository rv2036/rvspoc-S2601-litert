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
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_OPS_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_OPS_H_

#if defined(__riscv_vector)

#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>

// LLVM 15 ships the ratified RVV 1.0 ISA with the pre-0.12 intrinsic spelling.
// Keep that compiler usable while preferring the standardized __riscv_ names
// implemented by current GCC and Clang releases.
#if defined(__clang__) && __clang_major__ < 17
#define __riscv_vsetvl_e32m1 vsetvl_e32m1
#define __riscv_vle32_v_f32m1 vle32_v_f32m1
#define __riscv_vle32_v_i32m1 vle32_v_i32m1
#define __riscv_vse32_v_f32m1 vse32_v_f32m1
#define __riscv_vse32_v_i32m1 vse32_v_i32m1
#define __riscv_vfadd_vf_f32m1 vfadd_vf_f32m1
#define __riscv_vfadd_vv_f32m1 vfadd_vv_f32m1
#define __riscv_vfmax_vf_f32m1 vfmax_vf_f32m1
#define __riscv_vfmin_vf_f32m1 vfmin_vf_f32m1
#define __riscv_vfmacc_vv_f32m1 vfmacc_vv_f32m1
#define __riscv_vfmul_vf_f32m1 vfmul_vf_f32m1
#define __riscv_vfmul_vv_f32m1 vfmul_vv_f32m1
#define __riscv_vmax_vx_i32m1 vmax_vx_i32m1
#define __riscv_vmin_vx_i32m1 vmin_vx_i32m1
#define __riscv_vmul_vv_i32m1 vmul_vv_i32m1
#endif

namespace tflite {
namespace optimized_ops {
namespace rvv {

// These kernels deliberately use strip-mined loops instead of assuming a
// particular vector width. The hardware-selected vl therefore handles VLEN
// 128, 256, 512, and larger implementations without runtime dispatch tables.

inline vfloat32m1_t Clamp(vfloat32m1_t value, float activation_min,
                          float activation_max, size_t vl) {
  value = __riscv_vfmax_vf_f32m1(value, activation_min, vl);
  return __riscv_vfmin_vf_f32m1(value, activation_max, vl);
}

inline void AddFloat(size_t size, const float* input1, const float* input2,
                     float activation_min, float activation_max,
                     float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t lhs = __riscv_vle32_v_f32m1(input1, vl);
    const vfloat32m1_t rhs = __riscv_vle32_v_f32m1(input2, vl);
    const vfloat32m1_t result = Clamp(
        __riscv_vfadd_vv_f32m1(lhs, rhs, vl), activation_min, activation_max,
        vl);
    __riscv_vse32_v_f32m1(output, result, vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void AddScalarFloat(size_t size, float scalar, const float* input,
                           float activation_min, float activation_max,
                           float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    const vfloat32m1_t result = Clamp(
        __riscv_vfadd_vf_f32m1(value, scalar, vl), activation_min,
        activation_max, vl);
    __riscv_vse32_v_f32m1(output, result, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void MulFloat(size_t size, const float* input1, const float* input2,
                     float activation_min, float activation_max,
                     float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t lhs = __riscv_vle32_v_f32m1(input1, vl);
    const vfloat32m1_t rhs = __riscv_vle32_v_f32m1(input2, vl);
    const vfloat32m1_t result = Clamp(
        __riscv_vfmul_vv_f32m1(lhs, rhs, vl), activation_min, activation_max,
        vl);
    __riscv_vse32_v_f32m1(output, result, vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void MulScalarFloat(size_t size, float scalar, const float* input,
                           float activation_min, float activation_max,
                           float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    const vfloat32m1_t result = Clamp(
        __riscv_vfmul_vf_f32m1(value, scalar, vl), activation_min,
        activation_max, vl);
    __riscv_vse32_v_f32m1(output, result, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void MulInt32(size_t size, const int32_t* input1,
                     const int32_t* input2, int32_t activation_min,
                     int32_t activation_max, int32_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vint32m1_t lhs = __riscv_vle32_v_i32m1(input1, vl);
    const vint32m1_t rhs = __riscv_vle32_v_i32m1(input2, vl);
    vint32m1_t result = __riscv_vmul_vv_i32m1(lhs, rhs, vl);
    result = __riscv_vmax_vx_i32m1(result, activation_min, vl);
    result = __riscv_vmin_vx_i32m1(result, activation_max, vl);
    __riscv_vse32_v_i32m1(output, result, vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void MulAddFloat(size_t size, const float* input1, const float* input2,
                        float* accumulator) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t lhs = __riscv_vle32_v_f32m1(input1, vl);
    const vfloat32m1_t rhs = __riscv_vle32_v_f32m1(input2, vl);
    vfloat32m1_t acc = __riscv_vle32_v_f32m1(accumulator, vl);
    acc = __riscv_vfmacc_vv_f32m1(acc, lhs, rhs, vl);
    __riscv_vse32_v_f32m1(accumulator, acc, vl);
    input1 += vl;
    input2 += vl;
    accumulator += vl;
    size -= vl;
  }
}

inline void ClampFloat(size_t size, const float* input, float activation_min,
                       float activation_max, float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    __riscv_vse32_v_f32m1(
        output, Clamp(value, activation_min, activation_max, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void CopyFloat(size_t size, const float* input, float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    __riscv_vse32_v_f32m1(output, value, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void HardSwishFloat(size_t size, const float* input, float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    vfloat32m1_t reluish = __riscv_vfadd_vf_f32m1(value, 3.0f, vl);
    reluish = __riscv_vfmax_vf_f32m1(reluish, 0.0f, vl);
    reluish = __riscv_vfmin_vf_f32m1(reluish, 6.0f, vl);
    const vfloat32m1_t scaled =
        __riscv_vfmul_vf_f32m1(value, 1.0f / 6.0f, vl);
    const vfloat32m1_t result =
        __riscv_vfmul_vv_f32m1(scaled, reluish, vl);
    __riscv_vse32_v_f32m1(output, result, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#if defined(__clang__) && __clang_major__ < 17
#undef __riscv_vsetvl_e32m1
#undef __riscv_vle32_v_f32m1
#undef __riscv_vle32_v_i32m1
#undef __riscv_vse32_v_f32m1
#undef __riscv_vse32_v_i32m1
#undef __riscv_vfadd_vf_f32m1
#undef __riscv_vfadd_vv_f32m1
#undef __riscv_vfmax_vf_f32m1
#undef __riscv_vfmin_vf_f32m1
#undef __riscv_vfmacc_vv_f32m1
#undef __riscv_vfmul_vf_f32m1
#undef __riscv_vfmul_vv_f32m1
#undef __riscv_vmax_vx_i32m1
#undef __riscv_vmin_vx_i32m1
#undef __riscv_vmul_vv_i32m1
#endif

#endif  // defined(__riscv_vector)

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_OPS_H_
