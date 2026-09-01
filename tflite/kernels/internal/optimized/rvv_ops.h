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
#define __riscv_vsetvl_e32m2 vsetvl_e32m2
#define __riscv_vsetvl_e32m4 vsetvl_e32m4
#define __riscv_vsetvl_e8m1 vsetvl_e8m1
#define __riscv_vsetvl_e8mf4 vsetvl_e8mf4
#define __riscv_vsetvl_e16mf2 vsetvl_e16mf2
#define __riscv_vle8_v_i8mf4 vle8_v_i8mf4
#define __riscv_vle8_v_i8m1 vle8_v_i8m1
#define __riscv_vle8_v_i8mf2 vle8_v_i8mf2
#define __riscv_vle8_v_u8mf4 vle8_v_u8mf4
#define __riscv_vle8_v_u8m1 vle8_v_u8m1
#define __riscv_vle16_v_i16mf2 vle16_v_i16mf2
#define __riscv_vle16_v_i16m2 vle16_v_i16m2
#define __riscv_vle32_v_f32m1 vle32_v_f32m1
#define __riscv_vle32_v_f32m4 vle32_v_f32m4
#define __riscv_vle32_v_i32m1 vle32_v_i32m1
#define __riscv_vle32_v_i32m2 vle32_v_i32m2
#define __riscv_vle32_v_u32m1 vle32_v_u32m1
#define __riscv_vlse32_v_i32m1 vlse32_v_i32m1
#define __riscv_vluxei8_v_u8m1 vluxei8_v_u8m1
#define __riscv_vse8_v_i8m1 vse8_v_i8m1
#define __riscv_vse8_v_i8mf4 vse8_v_i8mf4
#define __riscv_vse8_v_i8mf2 vse8_v_i8mf2
#define __riscv_vse8_v_u8m1 vse8_v_u8m1
#define __riscv_vse16_v_i16mf2 vse16_v_i16mf2
#define __riscv_vse32_v_f32m1 vse32_v_f32m1
#define __riscv_vse32_v_f32m4 vse32_v_f32m4
#define __riscv_vse32_v_i32m1 vse32_v_i32m1
#define __riscv_vse32_v_i32m2 vse32_v_i32m2
#define __riscv_vse32_v_u32m1 vse32_v_u32m1
#define __riscv_vsse8_v_i8mf4 vsse8_v_i8mf4
#define __riscv_vsse16_v_i16mf2 vsse16_v_i16mf2
#define __riscv_vfadd_vf_f32m1 vfadd_vf_f32m1
#define __riscv_vfadd_vv_f32m1 vfadd_vv_f32m1
#define __riscv_vfrsub_vf_f32m1 vfrsub_vf_f32m1
#define __riscv_vfsub_vf_f32m1 vfsub_vf_f32m1
#define __riscv_vadd_vv_i32m1 vadd_vv_i32m1
#define __riscv_vadd_vv_i32m2 vadd_vv_i32m2
#define __riscv_vsub_vv_i32m1 vsub_vv_i32m1
#define __riscv_vadd_vv_u32m1 vadd_vv_u32m1
#define __riscv_vadd_vx_i32m1 vadd_vx_i32m1
#define __riscv_vadd_vx_i32m2 vadd_vx_i32m2
#define __riscv_vadd_vx_i16mf2 vadd_vx_i16mf2
#define __riscv_vadd_vx_i16m1 vadd_vx_i16m1
#define __riscv_vfcvt_f_x_v_f32m1 vfcvt_f_x_v_f32m1
#define __riscv_vfcvt_f_x_v_f32m4 vfcvt_f_x_v_f32m4
#define __riscv_vfcvt_x_f_v_i32m1 vfcvt_x_f_v_i32m1
#define __riscv_vfcvt_rtz_x_f_v_i32m1 vfcvt_rtz_x_f_v_i32m1
#define __riscv_vfmax_vf_f32m1 vfmax_vf_f32m1
#define __riscv_vfmin_vf_f32m1 vfmin_vf_f32m1
#define __riscv_vfmacc_vv_f32m1 vfmacc_vv_f32m1
#define __riscv_vfmacc_vf_f32m1 vfmacc_vf_f32m1
#define __riscv_vfmul_vf_f32m1 vfmul_vf_f32m1
#define __riscv_vfmul_vf_f32m4 vfmul_vf_f32m4
#define __riscv_vfmul_vv_f32m1 vfmul_vv_f32m1
#define __riscv_vfmv_f_s_f32m1_f32 vfmv_f_s_f32m1_f32
#define __riscv_vfmv_v_f_f32m1 vfmv_v_f_f32m1
#define __riscv_vfredmax_vs_f32m1_f32m1(values, seed, vl) \
  vfredmax_vs_f32m1_f32m1(seed, values, seed, vl)
#define __riscv_vfredmax_vs_f32m4_f32m1(values, seed, vl) \
  vfredmax_vs_f32m4_f32m1(seed, values, seed, vl)
#define __riscv_vfredmin_vs_f32m1_f32m1(values, seed, vl) \
  vfredmin_vs_f32m1_f32m1(seed, values, seed, vl)
#define __riscv_vfredosum_vs_f32m1_f32m1(values, seed, vl) \
  vfredosum_vs_f32m1_f32m1(seed, values, seed, vl)
#define __riscv_vmerge_vvm_f32m1(op1, op2, mask, vl) \
  vmerge_vvm_f32m1(mask, op1, op2, vl)
#define __riscv_vmerge_vvm_i32m1(op1, op2, mask, vl) \
  vmerge_vvm_i32m1(mask, op1, op2, vl)
#define __riscv_vmerge_vvm_i32m2(op1, op2, mask, vl) \
  vmerge_vvm_i32m2(mask, op1, op2, vl)
#define __riscv_vmfge_vf_f32m1_b32 vmfge_vf_f32m1_b32
#define __riscv_vmflt_vf_f32m1_b32 vmflt_vf_f32m1_b32
#define __riscv_vmfne_vf_f32m1_b32 vmfne_vf_f32m1_b32
#define __riscv_vfirst_m_b32 vfirst_m_b32
#define __riscv_vmax_vv_i8m1 vmax_vv_i8m1
#define __riscv_vmax_vx_i8m1 vmax_vx_i8m1
#define __riscv_vmax_vx_i32m1 vmax_vx_i32m1
#define __riscv_vmax_vx_i32m2 vmax_vx_i32m2
#define __riscv_vmin_vv_i8m1 vmin_vv_i8m1
#define __riscv_vmin_vx_i8m1 vmin_vx_i8m1
#define __riscv_vmin_vx_i32m1 vmin_vx_i32m1
#define __riscv_vmin_vx_i32m2 vmin_vx_i32m2
#define __riscv_vmul_vv_i32m1 vmul_vv_i32m1
#define __riscv_vmul_vx_i32m1 vmul_vx_i32m1
#define __riscv_vmacc_vv_i32m1 vmacc_vv_i32m1
#define __riscv_vwmacc_vv_i32m1 vwmacc_vv_i32m1
#define __riscv_vwmacc_vv_i32m2 vwmacc_vv_i32m2
#define __riscv_vmv_v_x_i32m1 vmv_v_x_i32m1
#define __riscv_vmv_v_x_i32m2 vmv_v_x_i32m2
#define __riscv_vmv_v_x_i64m1 vmv_v_x_i64m1
#define __riscv_vmv_v_x_i8m1 vmv_v_x_i8m1
#define __riscv_vmv_x_s_i32m1_i32 vmv_x_s_i32m1_i32
#define __riscv_vmv_x_s_i64m1_i64 vmv_x_s_i64m1_i64
#define __riscv_vmv_x_s_i8m1_i8 vmv_x_s_i8m1_i8
#define __riscv_vmv_v_x_u8m1 vmv_v_x_u8m1
#define __riscv_vmv_x_s_u8m1_u8 vmv_x_s_u8m1_u8
#define __riscv_vredmax_vs_i8m1_i8m1(values, seed, vl) \
  vredmax_vs_i8m1_i8m1(seed, values, seed, vl)
#define __riscv_vredmaxu_vs_u8m1_u8m1(values, seed, vl) \
  vredmaxu_vs_u8m1_u8m1(seed, values, seed, vl)
#define __riscv_vredsum_vs_i32m1_i32m1(values, seed, vl) \
  vredsum_vs_i32m1_i32m1(seed, values, seed, vl)
#define __riscv_vwredsum_vs_i32m1_i64m1(values, seed, vl) \
  vwredsum_vs_i32m1_i64m1(seed, values, seed, vl)
#define __riscv_vreinterpret_v_u32m1_i32m1 vreinterpret_v_u32m1_i32m1
#define __riscv_vreinterpret_v_u32m4_i32m4 vreinterpret_v_u32m4_i32m4
#define __riscv_vreinterpret_v_i32m1_u32m1 vreinterpret_v_i32m1_u32m1
#define __riscv_vsext_vf2_i32m1 vsext_vf2_i32m1
#define __riscv_vsext_vf2_i32m4 vsext_vf2_i32m4
#define __riscv_vsext_vf2_i16mf2 vsext_vf2_i16mf2
#define __riscv_vsext_vf2_i16m1 vsext_vf2_i16m1
#define __riscv_vsext_vf4_i32m1 vsext_vf4_i32m1
#define __riscv_vsext_vf4_i32m2 vsext_vf4_i32m2
#define __riscv_vsext_vf4_i32m4 vsext_vf4_i32m4
#define __riscv_vsub_vx_i32m1 vsub_vx_i32m1
#define __riscv_vsub_vx_i32m4 vsub_vx_i32m4
#define __riscv_vnsra_wx_i16mf2 vnsra_wx_i16mf2
#define __riscv_vnsra_wx_i16m1 vnsra_wx_i16m1
#define __riscv_vnsra_wx_i8mf4 vnsra_wx_i8mf4
#define __riscv_vnsra_wx_i8mf2 vnsra_wx_i8mf2
#define __riscv_vnsra_wx_i32m1 vnsra_wx_i32m1
#define __riscv_vnsra_wx_i32m2 vnsra_wx_i32m2
#define __riscv_vmaxu_vv_u8m1 vmaxu_vv_u8m1
#define __riscv_vmaxu_vx_u8m1 vmaxu_vx_u8m1
#define __riscv_vminu_vx_u8m1 vminu_vx_u8m1
#define __riscv_vzext_vf4_u32m1 vzext_vf4_u32m1
#define __riscv_vzext_vf4_u32m4 vzext_vf4_u32m4
#define __riscv_vsrl_vx_u8mf4 vsrl_vx_u8mf4
#define __riscv_vand_vx_u8mf4 vand_vx_u8mf4
#define __riscv_vxor_vx_u8m1 vxor_vx_u8m1
#define __riscv_vwmul_vv_i32m1 vwmul_vv_i32m1
#define __riscv_vand_vx_i32m1 vand_vx_i32m1
#define __riscv_vand_vx_i32m2 vand_vx_i32m2
#define __riscv_vand_vv_i32m1 vand_vv_i32m1
#define __riscv_vsra_vx_i32m1 vsra_vx_i32m1
#define __riscv_vsra_vx_i32m2 vsra_vx_i32m2
#define __riscv_vsra_vv_i32m1 vsra_vv_i32m1
#define __riscv_vmslt_vx_i32m1_b32 vmslt_vx_i32m1_b32
#define __riscv_vmslt_vx_i32m2_b16 vmslt_vx_i32m2_b16
#define __riscv_vmsgt_vv_i32m1_b32 vmsgt_vv_i32m1_b32
#define __riscv_vmsgt_vv_i32m2_b16 vmsgt_vv_i32m2_b16
#define __riscv_vsll_vx_i32m1 vsll_vx_i32m1
#define __riscv_vsll_vx_i32m2 vsll_vx_i32m2
#define __riscv_vsll_vv_i32m1 vsll_vv_i32m1
#define __riscv_vwmul_vx_i64m2 vwmul_vx_i64m2
#define __riscv_vwmul_vx_i64m4 vwmul_vx_i64m4
#define __riscv_vwmul_vv_i64m2 vwmul_vv_i64m2
#define __riscv_vadd_vx_i64m2 vadd_vx_i64m2
#define __riscv_vadd_vx_i64m4 vadd_vx_i64m4
#define __riscv_vsadd_vv_i16mf2 vsadd_vv_i16mf2
#define __riscv_vmax_vx_i16mf2 vmax_vx_i16mf2
#define __riscv_vmin_vx_i16mf2 vmin_vx_i16mf2
#define __riscv_vxor_vx_i16mf2 vxor_vx_i16mf2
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

inline void LookupTableUint8(size_t size, const uint8_t* input,
                             const uint8_t* table, uint8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e8m1(size);
    const vuint8m1_t index = __riscv_vle8_v_u8m1(input, vl);
    const vuint8m1_t value = __riscv_vluxei8_v_u8m1(table, index, vl);
    __riscv_vse8_v_u8m1(output, value, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void XorUint8(size_t size, const uint8_t* input, uint8_t mask,
                     uint8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e8m1(size);
    const vuint8m1_t value = __riscv_vxor_vx_u8m1(
        __riscv_vle8_v_u8m1(input, vl), mask, vl);
    __riscv_vse8_v_u8m1(output, value, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline uint8_t MaxXorUint8(size_t size, const uint8_t* input, uint8_t mask) {
  vuint8m1_t seed = __riscv_vmv_v_x_u8m1(0, 1);
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e8m1(size);
    const vuint8m1_t value = __riscv_vxor_vx_u8m1(
        __riscv_vle8_v_u8m1(input, vl), mask, vl);
    seed = __riscv_vredmaxu_vs_u8m1_u8m1(value, seed, vl);
    input += vl;
    size -= vl;
  }
  return __riscv_vmv_x_s_u8m1_u8(seed);
}

inline size_t ArgMinFloat(size_t size, const float* input) {
  float best = input[0];
  size_t best_index = 0;
  size_t base = 1;
  while (base < size) {
    const size_t vl = __riscv_vsetvl_e32m1(size - base);
    const vfloat32m1_t values = __riscv_vle32_v_f32m1(input + base, vl);
    const vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(best, vl);
    const float chunk_best = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m1_f32m1(values, seed, vl));
    if (chunk_best < best) {
      for (size_t lane = 0; lane < vl; ++lane) {
        if (input[base + lane] == chunk_best) {
          best = chunk_best;
          best_index = base + lane;
          break;
        }
      }
    }
    base += vl;
  }
  return best_index;
}

inline size_t ArgMaxFloat(size_t size, const float* input) {
  float best = input[0];
  size_t best_index = 0;
  size_t base = 1;
  while (base < size) {
    // A wider group amortizes vsetvl and reduction overhead for the short,
    // contiguous class-score rows commonly consumed by postprocessing.
    const size_t vl = __riscv_vsetvl_e32m4(size - base);
    const vfloat32m4_t values = __riscv_vle32_v_f32m4(input + base, vl);
    const vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(best, vl);
    const float chunk_best = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmax_vs_f32m4_f32m1(values, seed, vl));
    if (chunk_best > best) {
      for (size_t lane = 0; lane < vl; ++lane) {
        if (input[base + lane] == chunk_best) {
          best = chunk_best;
          best_index = base + lane;
          break;
        }
      }
    }
    base += vl;
  }
  return best_index;
}

inline size_t ArgMaxInt8(size_t size, const int8_t* input) {
  int8_t best = input[0];
  size_t best_index = 0;
  size_t base = 1;
  while (base < size) {
    const size_t vl = __riscv_vsetvl_e8m1(size - base);
    const vint8m1_t values = __riscv_vle8_v_i8m1(input + base, vl);
    const vint8m1_t seed = __riscv_vmv_v_x_i8m1(best, vl);
    const int8_t chunk_best = __riscv_vmv_x_s_i8m1_i8(
        __riscv_vredmax_vs_i8m1_i8m1(values, seed, vl));
    if (chunk_best > best) {
      for (size_t lane = 0; lane < vl; ++lane) {
        if (input[base + lane] == chunk_best) {
          best = chunk_best;
          best_index = base + lane;
          break;
        }
      }
    }
    base += vl;
  }
  return best_index;
}

inline size_t ArgMaxUint8(size_t size, const uint8_t* input) {
  uint8_t best = input[0];
  size_t best_index = 0;
  size_t base = 1;
  while (base < size) {
    const size_t vl = __riscv_vsetvl_e8m1(size - base);
    const vuint8m1_t values = __riscv_vle8_v_u8m1(input + base, vl);
    const vuint8m1_t seed = __riscv_vmv_v_x_u8m1(best, vl);
    const uint8_t chunk_best = __riscv_vmv_x_s_u8m1_u8(
        __riscv_vredmaxu_vs_u8m1_u8m1(values, seed, vl));
    if (chunk_best > best) {
      for (size_t lane = 0; lane < vl; ++lane) {
        if (input[base + lane] == chunk_best) {
          best = chunk_best;
          best_index = base + lane;
          break;
        }
      }
    }
    base += vl;
  }
  return best_index;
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

inline void MulScalarFloat(size_t size, float scalar, const float* input,
                           float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    __riscv_vse32_v_f32m1(
        output, __riscv_vfmul_vf_f32m1(value, scalar, vl), vl);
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

inline void MultiplyInt8ToInt32(size_t size, const int8_t* input1,
                                int32_t input1_offset, const int8_t* input2,
                                int32_t input2_offset, int32_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t lhs = __riscv_vsext_vf4_i32m1(
        __riscv_vle8_v_i8mf4(input1, vl), vl);
    vint32m1_t rhs = __riscv_vsext_vf4_i32m1(
        __riscv_vle8_v_i8mf4(input2, vl), vl);
    lhs = __riscv_vadd_vx_i32m1(lhs, input1_offset, vl);
    rhs = __riscv_vadd_vx_i32m1(rhs, input2_offset, vl);
    __riscv_vse32_v_i32m1(output,
                           __riscv_vmul_vv_i32m1(lhs, rhs, vl), vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void MulAddInt8WithOffset(size_t size, const int8_t* input,
                                 int32_t input_offset, const int8_t* filter,
                                 int32_t* accumulator) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m2(size);
    vint16m1_t input_value = __riscv_vsext_vf2_i16m1(
        __riscv_vle8_v_i8mf2(input, vl), vl);
    const vint16m1_t filter_value = __riscv_vsext_vf2_i16m1(
        __riscv_vle8_v_i8mf2(filter, vl), vl);
    input_value = __riscv_vadd_vx_i16m1(input_value, input_offset, vl);
    vint32m2_t acc = __riscv_vle32_v_i32m2(accumulator, vl);
    acc = __riscv_vwmacc_vv_i32m2(acc, input_value, filter_value, vl);
    __riscv_vse32_v_i32m2(accumulator, acc, vl);
    input += vl;
    filter += vl;
    accumulator += vl;
    size -= vl;
  }
}

inline void MulAddInt8WithOffsetMulti(
    size_t depth, int num_pixels, const int8_t* input, int32_t input_offset,
    ptrdiff_t input_pixel_stride, const int8_t* filter,
    int32_t* accumulator, ptrdiff_t accumulator_pixel_stride) {
  size_t channel = 0;
  while (channel < depth) {
    const size_t vl = __riscv_vsetvl_e32m2(depth - channel);
    const vint16m1_t filter_value = __riscv_vsext_vf2_i16m1(
        __riscv_vle8_v_i8mf2(filter + channel, vl), vl);
    for (int pixel = 0; pixel < num_pixels; ++pixel) {
      vint16m1_t input_value = __riscv_vsext_vf2_i16m1(
          __riscv_vle8_v_i8mf2(
              input + pixel * input_pixel_stride + channel, vl),
          vl);
      input_value =
          __riscv_vadd_vx_i16m1(input_value, input_offset, vl);
      int32_t* pixel_accumulator =
          accumulator + pixel * accumulator_pixel_stride + channel;
      vint32m2_t acc =
          __riscv_vle32_v_i32m2(pixel_accumulator, vl);
      acc =
          __riscv_vwmacc_vv_i32m2(acc, input_value, filter_value, vl);
      __riscv_vse32_v_i32m2(pixel_accumulator, acc, vl);
    }
    channel += vl;
  }
}

inline void MulAddUint8WithOffsets(size_t size, const uint8_t* input,
                                   int32_t input_offset,
                                   const uint8_t* filter,
                                   int32_t filter_offset,
                                   int32_t* accumulator) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t input_value = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(input, vl), vl));
    vint32m1_t filter_value = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(filter, vl), vl));
    input_value = __riscv_vadd_vx_i32m1(input_value, input_offset, vl);
    filter_value = __riscv_vadd_vx_i32m1(filter_value, filter_offset, vl);
    vint32m1_t acc = __riscv_vle32_v_i32m1(accumulator, vl);
    acc = __riscv_vmacc_vv_i32m1(acc, input_value, filter_value, vl);
    __riscv_vse32_v_i32m1(accumulator, acc, vl);
    input += vl;
    filter += vl;
    accumulator += vl;
    size -= vl;
  }
}

inline void MulAddUint8BroadcastWithOffsets(size_t size, uint8_t input,
                                            int32_t input_offset,
                                            const uint8_t* filter,
                                            int32_t filter_offset,
                                            int32_t* accumulator) {
  const int32_t input_value = static_cast<int32_t>(input) + input_offset;
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t filter_value = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(filter, vl), vl));
    filter_value = __riscv_vadd_vx_i32m1(filter_value, filter_offset, vl);
    vint32m1_t acc = __riscv_vle32_v_i32m1(accumulator, vl);
    acc = __riscv_vadd_vv_i32m1(
        acc, __riscv_vmul_vx_i32m1(filter_value, input_value, vl), vl);
    __riscv_vse32_v_i32m1(accumulator, acc, vl);
    filter += vl;
    accumulator += vl;
    size -= vl;
  }
}

inline void CopyInt32(size_t size, const int32_t* input, int32_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    __riscv_vse32_v_i32m1(
        output, __riscv_vle32_v_i32m1(input, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void ScaleBiasClampInt32ToFloat(
    size_t size, const int32_t* accumulator, const float* channel_scale,
    float input_scale, const float* bias, float activation_min,
    float activation_max, float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vfloat32m1_t value = __riscv_vfcvt_f_x_v_f32m1(
        __riscv_vle32_v_i32m1(accumulator, vl), vl);
    value = __riscv_vfmul_vf_f32m1(value, input_scale, vl);
    value = __riscv_vfmul_vv_f32m1(
        value, __riscv_vle32_v_f32m1(channel_scale, vl), vl);
    value = __riscv_vfadd_vv_f32m1(
        value, __riscv_vle32_v_f32m1(bias, vl), vl);
    __riscv_vse32_v_f32m1(
        output, Clamp(value, activation_min, activation_max, vl), vl);
    accumulator += vl;
    channel_scale += vl;
    bias += vl;
    output += vl;
    size -= vl;
  }
}

inline void MulAddScaledInt32ToFloat(size_t size, const int32_t* input,
                                     const float* channel_scale,
                                     float scalar, float* accumulator) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vfloat32m1_t value = __riscv_vfcvt_f_x_v_f32m1(
        __riscv_vle32_v_i32m1(input, vl), vl);
    value = __riscv_vfmul_vf_f32m1(value, scalar, vl);
    value = __riscv_vfmul_vv_f32m1(
        value, __riscv_vle32_v_f32m1(channel_scale, vl), vl);
    value = __riscv_vfadd_vv_f32m1(
        value, __riscv_vle32_v_f32m1(accumulator, vl), vl);
    __riscv_vse32_v_f32m1(accumulator, value, vl);
    input += vl;
    channel_scale += vl;
    accumulator += vl;
    size -= vl;
  }
}

inline void WidenInt8ToInt32(size_t size, const int8_t* input,
                             int32_t offset, int32_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t value = __riscv_vsext_vf4_i32m1(
        __riscv_vle8_v_i8mf4(input, vl), vl);
    value = __riscv_vadd_vx_i32m1(value, offset, vl);
    __riscv_vse32_v_i32m1(output, value, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void MultiplyScalarInt8ToInt32(size_t size, int32_t input1,
                                      const int8_t* input2,
                                      int32_t input2_offset,
                                      int32_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t rhs = __riscv_vsext_vf4_i32m1(
        __riscv_vle8_v_i8mf4(input2, vl), vl);
    rhs = __riscv_vadd_vx_i32m1(rhs, input2_offset, vl);
    __riscv_vse32_v_i32m1(output,
                           __riscv_vmul_vx_i32m1(rhs, input1, vl), vl);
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

inline void MulAddScalarFloat(size_t size, const float* input, float scalar,
                              float* accumulator) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    vfloat32m1_t acc = __riscv_vle32_v_f32m1(accumulator, vl);
    acc = __riscv_vfmacc_vf_f32m1(acc, scalar, value, vl);
    __riscv_vse32_v_f32m1(accumulator, acc, vl);
    input += vl;
    accumulator += vl;
    size -= vl;
  }
}

inline void ResizeBilinear2x2Float(size_t size, const float* top_left,
                                   const float* top_right,
                                   const float* bottom_left,
                                   const float* bottom_right,
                                   float* output_top_left,
                                   float* output_top_right,
                                   float* output_bottom_left,
                                   float* output_bottom_right) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t tl = __riscv_vle32_v_f32m1(top_left, vl);
    const vfloat32m1_t tr_input = __riscv_vle32_v_f32m1(top_right, vl);
    const vfloat32m1_t bl_input = __riscv_vle32_v_f32m1(bottom_left, vl);
    const vfloat32m1_t br_input = __riscv_vle32_v_f32m1(bottom_right, vl);
    const vfloat32m1_t tr = __riscv_vfmul_vf_f32m1(
        __riscv_vfadd_vv_f32m1(tl, tr_input, vl), 0.5f, vl);
    const vfloat32m1_t bl = __riscv_vfmul_vf_f32m1(
        __riscv_vfadd_vv_f32m1(tl, bl_input, vl), 0.5f, vl);
    const vfloat32m1_t right_average = __riscv_vfmul_vf_f32m1(
        __riscv_vfadd_vv_f32m1(tr_input, br_input, vl), 0.5f, vl);
    const vfloat32m1_t br = __riscv_vfmul_vf_f32m1(
        __riscv_vfadd_vv_f32m1(bl, right_average, vl), 0.5f, vl);
    __riscv_vse32_v_f32m1(output_top_left, tl, vl);
    __riscv_vse32_v_f32m1(output_top_right, tr, vl);
    __riscv_vse32_v_f32m1(output_bottom_left, bl, vl);
    __riscv_vse32_v_f32m1(output_bottom_right, br, vl);
    top_left += vl;
    top_right += vl;
    bottom_left += vl;
    bottom_right += vl;
    output_top_left += vl;
    output_top_right += vl;
    output_bottom_left += vl;
    output_bottom_right += vl;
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

inline void PReluScalarFloat(size_t size, float alpha, const float* input,
                             float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    const vfloat32m1_t scaled =
        __riscv_vfmul_vf_f32m1(value, alpha, vl);
    const vbool32_t nonnegative =
        __riscv_vmfge_vf_f32m1_b32(value, 0.0f, vl);
    const vfloat32m1_t result =
        __riscv_vmerge_vvm_f32m1(scaled, value, nonnegative, vl);
    __riscv_vse32_v_f32m1(output, result, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void PReluFloat(size_t size, const float* alpha, const float* input,
                       float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    const vfloat32m1_t slope = __riscv_vle32_v_f32m1(alpha, vl);
    const vfloat32m1_t scaled =
        __riscv_vfmul_vv_f32m1(value, slope, vl);
    const vbool32_t nonnegative =
        __riscv_vmfge_vf_f32m1_b32(value, 0.0f, vl);
    const vfloat32m1_t result =
        __riscv_vmerge_vvm_f32m1(scaled, value, nonnegative, vl);
    __riscv_vse32_v_f32m1(output, result, vl);
    alpha += vl;
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void MaximumInt8(size_t size, const int8_t* input1,
                        const int8_t* input2, int8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e8m1(size);
    const vint8m1_t lhs = __riscv_vle8_v_i8m1(input1, vl);
    const vint8m1_t rhs = __riscv_vle8_v_i8m1(input2, vl);
    __riscv_vse8_v_i8m1(output, __riscv_vmax_vv_i8m1(lhs, rhs, vl), vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void MaximumInt8InPlace(size_t size, const int8_t* input,
                               int8_t* accumulator) {
  MaximumInt8(size, input, accumulator, accumulator);
}

inline void MaximumScalarInt8(size_t size, int8_t scalar,
                              const int8_t* input, int8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e8m1(size);
    const vint8m1_t value = __riscv_vle8_v_i8m1(input, vl);
    __riscv_vse8_v_i8m1(output, __riscv_vmax_vx_i8m1(value, scalar, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void MinimumInt8(size_t size, const int8_t* input1,
                        const int8_t* input2, int8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e8m1(size);
    const vint8m1_t lhs = __riscv_vle8_v_i8m1(input1, vl);
    const vint8m1_t rhs = __riscv_vle8_v_i8m1(input2, vl);
    __riscv_vse8_v_i8m1(output, __riscv_vmin_vv_i8m1(lhs, rhs, vl), vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void MinimumScalarInt8(size_t size, int8_t scalar,
                              const int8_t* input, int8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e8m1(size);
    const vint8m1_t value = __riscv_vle8_v_i8m1(input, vl);
    __riscv_vse8_v_i8m1(output, __riscv_vmin_vx_i8m1(value, scalar, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void ClampInt8(size_t size, const int8_t* input,
                      int8_t activation_min, int8_t activation_max,
                      int8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e8m1(size);
    vint8m1_t value = __riscv_vle8_v_i8m1(input, vl);
    value = __riscv_vmax_vx_i8m1(value, activation_min, vl);
    value = __riscv_vmin_vx_i8m1(value, activation_max, vl);
    __riscv_vse8_v_i8m1(output, value, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline float DotProductFloat(size_t size, const float* input1,
                             const float* input2) {
  float sum = 0.0f;
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t lhs = __riscv_vle32_v_f32m1(input1, vl);
    const vfloat32m1_t rhs = __riscv_vle32_v_f32m1(input2, vl);
    const vfloat32m1_t product = __riscv_vfmul_vv_f32m1(lhs, rhs, vl);
    const vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(sum, vl);
    sum = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredosum_vs_f32m1_f32m1(product, seed, vl));
    input1 += vl;
    input2 += vl;
    size -= vl;
  }
  return sum;
}

inline float SumFloat(size_t size, const float* input) {
  float sum = 0.0f;
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t values = __riscv_vle32_v_f32m1(input, vl);
    const vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(sum, vl);
    sum = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredosum_vs_f32m1_f32m1(values, seed, vl));
    input += vl;
    size -= vl;
  }
  return sum;
}

inline float SumSquaredDifferenceFloat(size_t size, const float* input,
                                       float mean) {
  float sum = 0.0f;
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vfloat32m1_t difference = __riscv_vle32_v_f32m1(input, vl);
    difference = __riscv_vfsub_vf_f32m1(difference, mean, vl);
    const vfloat32m1_t squared =
        __riscv_vfmul_vv_f32m1(difference, difference, vl);
    const vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(sum, vl);
    sum = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredosum_vs_f32m1_f32m1(squared, seed, vl));
    input += vl;
    size -= vl;
  }
  return sum;
}

inline void NormalizeFloat(size_t size, const float* input, float mean,
                           float inverse_stddev, float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    value = __riscv_vfsub_vf_f32m1(value, mean, vl);
    value = __riscv_vfmul_vf_f32m1(value, inverse_stddev, vl);
    __riscv_vse32_v_f32m1(output, value, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void MinMaxFloat(size_t size, const float* input, bool include_zero,
                        float* min_value, float* max_value) {
  float minimum = include_zero ? 0.0f : input[0];
  float maximum = include_zero ? 0.0f : input[0];
  size_t base = include_zero ? 0 : 1;
  while (base < size) {
    const size_t vl = __riscv_vsetvl_e32m1(size - base);
    const vfloat32m1_t values = __riscv_vle32_v_f32m1(input + base, vl);
    const vfloat32m1_t min_seed = __riscv_vfmv_v_f_f32m1(minimum, vl);
    const vfloat32m1_t max_seed = __riscv_vfmv_v_f_f32m1(maximum, vl);
    minimum = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmin_vs_f32m1_f32m1(values, min_seed, vl));
    maximum = __riscv_vfmv_f_s_f32m1_f32(
        __riscv_vfredmax_vs_f32m1_f32m1(values, max_seed, vl));
    base += vl;
  }
  *min_value = minimum;
  *max_value = maximum;
}

inline void QuantizeInt8RoundAway(size_t size, const float* input,
                                  float inverse_scale, int32_t zero_point,
                                  int32_t min_value, int32_t max_value,
                                  int8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    value = __riscv_vfmul_vf_f32m1(value, inverse_scale, vl);
    const vbool32_t negative =
        __riscv_vmflt_vf_f32m1_b32(value, 0.0f, vl);
    const vfloat32m1_t positive_half =
        __riscv_vfmv_v_f_f32m1(0.5f, vl);
    const vfloat32m1_t negative_half =
        __riscv_vfmv_v_f_f32m1(-0.5f, vl);
    const vfloat32m1_t adjustment = __riscv_vmerge_vvm_f32m1(
        positive_half, negative_half, negative, vl);
    value = __riscv_vfadd_vv_f32m1(value, adjustment, vl);
    vint32m1_t quantized = __riscv_vfcvt_rtz_x_f_v_i32m1(value, vl);
    quantized = __riscv_vadd_vx_i32m1(quantized, zero_point, vl);
    quantized = __riscv_vmax_vx_i32m1(quantized, min_value, vl);
    quantized = __riscv_vmin_vx_i32m1(quantized, max_value, vl);
    const vint16mf2_t narrowed16 =
        __riscv_vnsra_wx_i16mf2(quantized, 0, vl);
    const vint8mf4_t narrowed8 =
        __riscv_vnsra_wx_i8mf4(narrowed16, 0, vl);
    __riscv_vse8_v_i8mf4(output, narrowed8, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline int32_t SumInt8(size_t size, const int8_t* input) {
  int32_t sum = 0;
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vint8mf4_t values = __riscv_vle8_v_i8mf4(input, vl);
    const vint32m1_t wide = __riscv_vsext_vf4_i32m1(values, vl);
    const vint32m1_t seed = __riscv_vmv_v_x_i32m1(sum, vl);
    sum = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m1_i32m1(wide, seed, vl));
    input += vl;
    size -= vl;
  }
  return sum;
}

inline int32_t DotProductInt8(size_t size, const int8_t* input1,
                              const int8_t* input2) {
  int32_t sum = 0;
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vint32m1_t lhs = __riscv_vsext_vf4_i32m1(
        __riscv_vle8_v_i8mf4(input1, vl), vl);
    const vint32m1_t rhs = __riscv_vsext_vf4_i32m1(
        __riscv_vle8_v_i8mf4(input2, vl), vl);
    const vint32m1_t product = __riscv_vmul_vv_i32m1(lhs, rhs, vl);
    const vint32m1_t seed = __riscv_vmv_v_x_i32m1(sum, vl);
    sum = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m1_i32m1(product, seed, vl));
    input1 += vl;
    input2 += vl;
    size -= vl;
  }
  return sum;
}

inline int32_t DotProductPacked4Bit(size_t packed_size,
                                    const uint8_t* packed_weights,
                                    const int8_t* input) {
  int32_t sum = 0;
  size_t offset = 0;
  while (offset < packed_size) {
    const size_t vl = __riscv_vsetvl_e8mf4(packed_size - offset);
    const vuint8mf4_t packed =
        __riscv_vle8_v_u8mf4(packed_weights + offset, vl);
    const vuint8mf4_t upper = __riscv_vsrl_vx_u8mf4(packed, 4, vl);
    const vuint8mf4_t lower = __riscv_vand_vx_u8mf4(packed, 15, vl);
    const vint32m1_t upper_wide = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(upper, vl));
    const vint32m1_t lower_wide = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(lower, vl));
    const vint32m1_t upper_input = __riscv_vsext_vf4_i32m1(
        __riscv_vle8_v_i8mf4(input + offset, vl), vl);
    const vint32m1_t lower_input = __riscv_vsext_vf4_i32m1(
        __riscv_vle8_v_i8mf4(input + packed_size + offset, vl), vl);
    vint32m1_t product =
        __riscv_vmul_vv_i32m1(upper_wide, upper_input, vl);
    product = __riscv_vmacc_vv_i32m1(product, lower_wide, lower_input, vl);
    const vint32m1_t seed = __riscv_vmv_v_x_i32m1(sum, vl);
    sum = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m1_i32m1(product, seed, vl));
    offset += vl;
  }
  return sum;
}

inline void SumAndSquareInt16(size_t size, const int16_t* input,
                              int64_t* sum, int64_t* sum_square) {
  int64_t total = 0;
  int64_t total_square = 0;
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e16mf2(size);
    const vint16mf2_t values = __riscv_vle16_v_i16mf2(input, vl);
    const vint32m1_t wide = __riscv_vsext_vf2_i32m1(values, vl);
    const vint32m1_t square = __riscv_vwmul_vv_i32m1(values, values, vl);
    const vint64m1_t sum_seed = __riscv_vmv_v_x_i64m1(total, 1);
    const vint64m1_t square_seed =
        __riscv_vmv_v_x_i64m1(total_square, 1);
    total = __riscv_vmv_x_s_i64m1_i64(
        __riscv_vwredsum_vs_i32m1_i64m1(wide, sum_seed, vl));
    total_square = __riscv_vmv_x_s_i64m1_i64(
        __riscv_vwredsum_vs_i32m1_i64m1(square, square_seed, vl));
    input += vl;
    size -= vl;
  }
  *sum = total;
  *sum_square = total_square;
}

inline void SubFromOneFloat(size_t size, const float* input, float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    __riscv_vse32_v_f32m1(
        output, __riscv_vfrsub_vf_f32m1(value, 1.0f, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void ScaleInt8ToFloat(size_t size, const int8_t* input, float scale,
                             float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vint8mf4_t value = __riscv_vle8_v_i8mf4(input, vl);
    const vint32m1_t wide = __riscv_vsext_vf4_i32m1(value, vl);
    const vfloat32m1_t converted = __riscv_vfcvt_f_x_v_f32m1(wide, vl);
    __riscv_vse32_v_f32m1(
        output, __riscv_vfmul_vf_f32m1(converted, scale, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void ClampFloatInPlace(size_t size, float limit, float* data) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(data, vl);
    __riscv_vse32_v_f32m1(data, Clamp(value, -limit, limit, vl), vl);
    data += vl;
    size -= vl;
  }
}

inline void ClampInt16InPlace(size_t size, int16_t limit, int16_t* data) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e16mf2(size);
    vint16mf2_t value = __riscv_vle16_v_i16mf2(data, vl);
    value = __riscv_vmax_vx_i16mf2(value, -static_cast<int32_t>(limit), vl);
    value = __riscv_vmin_vx_i16mf2(value, limit, vl);
    __riscv_vse16_v_i16mf2(data, value, vl);
    data += vl;
    size -= vl;
  }
}

inline void AddSaturatingInt16(size_t size, const int16_t* input1,
                               const int16_t* input2, int16_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e16mf2(size);
    const vint16mf2_t lhs = __riscv_vle16_v_i16mf2(input1, vl);
    const vint16mf2_t rhs = __riscv_vle16_v_i16mf2(input2, vl);
    __riscv_vse16_v_i16mf2(output, __riscv_vsadd_vv_i16mf2(lhs, rhs, vl),
                           vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline vint32m1_t RoundingDivideByPOT(vint32m1_t value, int exponent,
                                      size_t vl) {
  const int32_t mask =
      static_cast<int32_t>((uint32_t{1} << exponent) - 1);
  const int32_t positive_threshold = mask >> 1;
  const vbool32_t negative =
      __riscv_vmslt_vx_i32m1_b32(value, 0, vl);
  const vint32m1_t positive =
      __riscv_vmv_v_x_i32m1(positive_threshold, vl);
  const vint32m1_t negative_value =
      __riscv_vmv_v_x_i32m1(positive_threshold + 1, vl);
  const vint32m1_t threshold = __riscv_vmerge_vvm_i32m1(
      positive, negative_value, negative, vl);
  const vint32m1_t remainder = __riscv_vand_vx_i32m1(value, mask, vl);
  const vbool32_t increment =
      __riscv_vmsgt_vv_i32m1_b32(remainder, threshold, vl);
  const vint32m1_t quotient =
      __riscv_vsra_vx_i32m1(value, exponent, vl);
  const vint32m1_t incremented =
      __riscv_vadd_vx_i32m1(quotient, 1, vl);
  return __riscv_vmerge_vvm_i32m1(quotient, incremented, increment, vl);
}

inline vint32m2_t RoundingDivideByPOT(vint32m2_t value, int exponent,
                                      size_t vl) {
  const int32_t mask = static_cast<int32_t>((uint32_t{1} << exponent) - 1);
  const int32_t positive_threshold = mask >> 1;
  const vbool16_t negative = __riscv_vmslt_vx_i32m2_b16(value, 0, vl);
  const vint32m2_t positive =
      __riscv_vmv_v_x_i32m2(positive_threshold, vl);
  const vint32m2_t negative_value =
      __riscv_vmv_v_x_i32m2(positive_threshold + 1, vl);
  const vint32m2_t threshold = __riscv_vmerge_vvm_i32m2(
      positive, negative_value, negative, vl);
  const vint32m2_t remainder = __riscv_vand_vx_i32m2(value, mask, vl);
  const vbool16_t increment =
      __riscv_vmsgt_vv_i32m2_b16(remainder, threshold, vl);
  const vint32m2_t quotient =
      __riscv_vsra_vx_i32m2(value, exponent, vl);
  return __riscv_vmerge_vvm_i32m2(
      quotient, __riscv_vadd_vx_i32m2(quotient, 1, vl), increment, vl);
}

inline vint32m1_t MultiplyByQuantizedMultiplier(vint32m1_t value,
                                                 int32_t multiplier,
                                                 int shift, size_t vl) {
  const int left_shift = shift > 0 ? shift : 0;
  const int right_shift = shift > 0 ? 0 : -shift;
  if (left_shift != 0) {
    value = __riscv_vsll_vx_i32m1(value, left_shift, vl);
  }
  vint64m2_t product = __riscv_vwmul_vx_i64m2(value, multiplier, vl);
  product = __riscv_vadd_vx_i64m2(product, int64_t{1} << 30, vl);
  value = __riscv_vnsra_wx_i32m1(product, 31, vl);
  return RoundingDivideByPOT(value, right_shift, vl);
}

inline vint32m2_t MultiplyByQuantizedMultiplier(vint32m2_t value,
                                                 int32_t multiplier,
                                                 int shift, size_t vl) {
  const int left_shift = shift > 0 ? shift : 0;
  const int right_shift = shift > 0 ? 0 : -shift;
  if (left_shift != 0) {
    value = __riscv_vsll_vx_i32m2(value, left_shift, vl);
  }
  vint64m4_t product = __riscv_vwmul_vx_i64m4(value, multiplier, vl);
  product = __riscv_vadd_vx_i64m4(product, int64_t{1} << 30, vl);
  value = __riscv_vnsra_wx_i32m2(product, 31, vl);
  return RoundingDivideByPOT(value, right_shift, vl);
}

inline vint32m1_t MultiplyByQuantizedMultiplier(vint32m1_t value,
                                                 vint32m1_t multiplier,
                                                 int shift, size_t vl) {
  const int left_shift = shift > 0 ? shift : 0;
  const int right_shift = shift > 0 ? 0 : -shift;
  if (left_shift != 0) {
    value = __riscv_vsll_vx_i32m1(value, left_shift, vl);
  }
  vint64m2_t product = __riscv_vwmul_vv_i64m2(value, multiplier, vl);
  product = __riscv_vadd_vx_i64m2(product, int64_t{1} << 30, vl);
  value = __riscv_vnsra_wx_i32m1(product, 31, vl);
  return RoundingDivideByPOT(value, right_shift, vl);
}

inline vint32m1_t MultiplyByQuantizedMultiplier(vint32m1_t value,
                                                 vint32m1_t multiplier,
                                                 vint32m1_t shift,
                                                 size_t vl) {
  const vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
  const vint32m1_t left_shift = __riscv_vmax_vx_i32m1(shift, 0, vl);
  const vint32m1_t right_shift = __riscv_vmax_vx_i32m1(
      __riscv_vsub_vv_i32m1(zero, shift, vl), 0, vl);
  value = __riscv_vsll_vv_i32m1(
      value, __riscv_vreinterpret_v_i32m1_u32m1(left_shift), vl);
  vint64m2_t product = __riscv_vwmul_vv_i64m2(value, multiplier, vl);
  product = __riscv_vadd_vx_i64m2(product, int64_t{1} << 30, vl);
  value = __riscv_vnsra_wx_i32m1(product, 31, vl);

  const vuint32m1_t right_shift_unsigned =
      __riscv_vreinterpret_v_i32m1_u32m1(right_shift);
  const vint32m1_t mask = __riscv_vadd_vx_i32m1(
      __riscv_vsll_vv_i32m1(__riscv_vmv_v_x_i32m1(1, vl),
                             right_shift_unsigned, vl),
      -1, vl);
  const vint32m1_t negative_bit = __riscv_vand_vx_i32m1(
      __riscv_vsra_vx_i32m1(value, 31, vl), 1, vl);
  const vint32m1_t threshold = __riscv_vadd_vv_i32m1(
      __riscv_vsra_vx_i32m1(mask, 1, vl), negative_bit, vl);
  const vint32m1_t remainder =
      __riscv_vand_vv_i32m1(value, mask, vl);
  const vint32m1_t quotient =
      __riscv_vsra_vv_i32m1(value, right_shift_unsigned, vl);
  const vbool32_t increment =
      __riscv_vmsgt_vv_i32m1_b32(remainder, threshold, vl);
  return __riscv_vmerge_vvm_i32m1(
      quotient, __riscv_vadd_vx_i32m1(quotient, 1, vl), increment, vl);
}

inline void StoreUint8FromInt32(uint8_t* output, vint32m1_t value,
                                size_t vl) {
  const vint16mf2_t narrowed16 =
      __riscv_vnsra_wx_i16mf2(value, 0, vl);
  __riscv_vse8_v_i8mf4(
      reinterpret_cast<int8_t*>(output),
      __riscv_vnsra_wx_i8mf4(narrowed16, 0, vl), vl);
}

inline void StoreInt8FromInt32(int8_t* output, vint32m1_t value, size_t vl) {
  const vint16mf2_t narrowed16 = __riscv_vnsra_wx_i16mf2(value, 0, vl);
  __riscv_vse8_v_i8mf4(output,
                        __riscv_vnsra_wx_i8mf4(narrowed16, 0, vl), vl);
}

inline void StoreInt8FromInt32(int8_t* output, vint32m2_t value, size_t vl) {
  const vint16m1_t narrowed16 = __riscv_vnsra_wx_i16m1(value, 0, vl);
  __riscv_vse8_v_i8mf2(output,
                        __riscv_vnsra_wx_i8mf2(narrowed16, 0, vl), vl);
}

inline void RequantizePerChannelContiguousInt32ToInt8(
    int channels, int rows, const int32_t* input, const int32_t* multiplier,
    const int32_t* shift, int32_t output_zero_point, int32_t output_min,
    int32_t output_max, int8_t* output) {
  for (int row = 0; row < rows; ++row) {
    int channel = 0;
    while (channel < channels) {
      const size_t vl = __riscv_vsetvl_e32m1(channels - channel);
      vint32m1_t value = __riscv_vle32_v_i32m1(
          input + row * channels + channel, vl);
      const vint32m1_t multipliers =
          __riscv_vle32_v_i32m1(multiplier + channel, vl);
      const vint32m1_t shifts =
          __riscv_vle32_v_i32m1(shift + channel, vl);
      value = MultiplyByQuantizedMultiplier(value, multipliers, shifts, vl);
      value = __riscv_vadd_vx_i32m1(value, output_zero_point, vl);
      value = __riscv_vmax_vx_i32m1(value, output_min, vl);
      value = __riscv_vmin_vx_i32m1(value, output_max, vl);
      StoreInt8FromInt32(output + row * channels + channel, value, vl);
      channel += vl;
    }
  }
}

inline void AddInt8(size_t size, const int8_t* input1,
                    const int8_t* input2, int32_t input1_offset,
                    int32_t input2_offset, int left_shift,
                    int32_t input1_multiplier, int input1_shift,
                    int32_t input2_multiplier, int input2_shift,
                    int32_t output_multiplier, int output_shift,
                    int32_t output_offset, int32_t output_min,
                    int32_t output_max, int8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m2(size);
    vint32m2_t lhs = __riscv_vsext_vf4_i32m2(
        __riscv_vle8_v_i8mf2(input1, vl), vl);
    vint32m2_t rhs = __riscv_vsext_vf4_i32m2(
        __riscv_vle8_v_i8mf2(input2, vl), vl);
    lhs = __riscv_vsll_vx_i32m2(
        __riscv_vadd_vx_i32m2(lhs, input1_offset, vl), left_shift, vl);
    rhs = __riscv_vsll_vx_i32m2(
        __riscv_vadd_vx_i32m2(rhs, input2_offset, vl), left_shift, vl);
    lhs = MultiplyByQuantizedMultiplier(lhs, input1_multiplier, input1_shift,
                                        vl);
    rhs = MultiplyByQuantizedMultiplier(rhs, input2_multiplier, input2_shift,
                                        vl);
    vint32m2_t value = MultiplyByQuantizedMultiplier(
        __riscv_vadd_vv_i32m2(lhs, rhs, vl), output_multiplier, output_shift,
        vl);
    value = __riscv_vadd_vx_i32m2(value, output_offset, vl);
    value = __riscv_vmax_vx_i32m2(value, output_min, vl);
    value = __riscv_vmin_vx_i32m2(value, output_max, vl);
    StoreInt8FromInt32(output, value, vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void AddScalarInt8(
    size_t size, int8_t input1, const int8_t* input2,
    int32_t input1_offset, int32_t input2_offset, int left_shift,
    int32_t input1_multiplier, int input1_shift, int32_t input2_multiplier,
    int input2_shift, int32_t output_multiplier, int output_shift,
    int32_t output_offset, int32_t output_min, int32_t output_max,
    int8_t* output) {
  const int32_t lhs_raw =
      (static_cast<int32_t>(input1) + input1_offset) *
      (int32_t{1} << left_shift);
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m2(size);
    const vint32m2_t lhs = MultiplyByQuantizedMultiplier(
        __riscv_vmv_v_x_i32m2(lhs_raw, vl), input1_multiplier, input1_shift,
        vl);
    vint32m2_t rhs = __riscv_vsext_vf4_i32m2(
        __riscv_vle8_v_i8mf2(input2, vl), vl);
    rhs = __riscv_vsll_vx_i32m2(
        __riscv_vadd_vx_i32m2(rhs, input2_offset, vl), left_shift, vl);
    rhs = MultiplyByQuantizedMultiplier(rhs, input2_multiplier, input2_shift,
                                        vl);
    vint32m2_t value = MultiplyByQuantizedMultiplier(
        __riscv_vadd_vv_i32m2(rhs, lhs, vl), output_multiplier, output_shift,
        vl);
    value = __riscv_vadd_vx_i32m2(value, output_offset, vl);
    value = __riscv_vmax_vx_i32m2(value, output_min, vl);
    value = __riscv_vmin_vx_i32m2(value, output_max, vl);
    StoreInt8FromInt32(output, value, vl);
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void AddUint8(size_t size, const uint8_t* input1,
                     const uint8_t* input2, int32_t input1_offset,
                     int32_t input2_offset, int left_shift,
                     int32_t input1_multiplier, int input1_shift,
                     int32_t input2_multiplier, int input2_shift,
                     int32_t output_multiplier, int output_shift,
                     int32_t output_offset, int32_t output_min,
                     int32_t output_max, uint8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t lhs = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(input1, vl), vl));
    vint32m1_t rhs = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(input2, vl), vl));
    lhs = __riscv_vsll_vx_i32m1(
        __riscv_vadd_vx_i32m1(lhs, input1_offset, vl), left_shift, vl);
    rhs = __riscv_vsll_vx_i32m1(
        __riscv_vadd_vx_i32m1(rhs, input2_offset, vl), left_shift, vl);
    lhs = MultiplyByQuantizedMultiplier(lhs, input1_multiplier, input1_shift,
                                        vl);
    rhs = MultiplyByQuantizedMultiplier(rhs, input2_multiplier, input2_shift,
                                        vl);
    vint32m1_t value = MultiplyByQuantizedMultiplier(
        __riscv_vadd_vv_i32m1(lhs, rhs, vl), output_multiplier, output_shift,
        vl);
    value = __riscv_vadd_vx_i32m1(value, output_offset, vl);
    value = __riscv_vmax_vx_i32m1(value, output_min, vl);
    value = __riscv_vmin_vx_i32m1(value, output_max, vl);
    StoreUint8FromInt32(output, value, vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void AddScalarUint8(
    size_t size, uint8_t input1, const uint8_t* input2,
    int32_t input1_offset, int32_t input2_offset, int left_shift,
    int32_t input1_multiplier, int input1_shift, int32_t input2_multiplier,
    int input2_shift, int32_t output_multiplier, int output_shift,
    int32_t output_offset, int32_t output_min, int32_t output_max,
    uint8_t* output) {
  const int32_t lhs_raw =
      (static_cast<int32_t>(input1) + input1_offset) *
      (int32_t{1} << left_shift);
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vint32m1_t lhs = MultiplyByQuantizedMultiplier(
        __riscv_vmv_v_x_i32m1(lhs_raw, vl), input1_multiplier, input1_shift,
        vl);
    vint32m1_t rhs = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(input2, vl), vl));
    rhs = __riscv_vsll_vx_i32m1(
        __riscv_vadd_vx_i32m1(rhs, input2_offset, vl), left_shift, vl);
    rhs = MultiplyByQuantizedMultiplier(rhs, input2_multiplier, input2_shift,
                                        vl);
    vint32m1_t value = MultiplyByQuantizedMultiplier(
        __riscv_vadd_vv_i32m1(rhs, lhs, vl), output_multiplier, output_shift,
        vl);
    value = __riscv_vadd_vx_i32m1(value, output_offset, vl);
    value = __riscv_vmax_vx_i32m1(value, output_min, vl);
    value = __riscv_vmin_vx_i32m1(value, output_max, vl);
    StoreUint8FromInt32(output, value, vl);
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void MulUint8(size_t size, const uint8_t* input1,
                     const uint8_t* input2, int32_t input1_offset,
                     int32_t input2_offset, int32_t output_multiplier,
                     int output_shift, int32_t output_offset,
                     int32_t output_min, int32_t output_max, uint8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t lhs = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(input1, vl), vl));
    vint32m1_t rhs = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(input2, vl), vl));
    lhs = __riscv_vadd_vx_i32m1(lhs, input1_offset, vl);
    rhs = __riscv_vadd_vx_i32m1(rhs, input2_offset, vl);
    vint32m1_t value = MultiplyByQuantizedMultiplier(
        __riscv_vmul_vv_i32m1(lhs, rhs, vl), output_multiplier, output_shift,
        vl);
    value = __riscv_vadd_vx_i32m1(value, output_offset, vl);
    value = __riscv_vmax_vx_i32m1(value, output_min, vl);
    value = __riscv_vmin_vx_i32m1(value, output_max, vl);
    StoreUint8FromInt32(output, value, vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void MulScalarUint8(size_t size, uint8_t input1,
                           const uint8_t* input2, int32_t input1_offset,
                           int32_t input2_offset, int32_t output_multiplier,
                           int output_shift, int32_t output_offset,
                           int32_t output_min, int32_t output_max,
                           uint8_t* output) {
  const int32_t lhs = static_cast<int32_t>(input1) + input1_offset;
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t rhs = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(input2, vl), vl));
    rhs = __riscv_vadd_vx_i32m1(rhs, input2_offset, vl);
    vint32m1_t value = MultiplyByQuantizedMultiplier(
        __riscv_vmul_vx_i32m1(rhs, lhs, vl), output_multiplier, output_shift,
        vl);
    value = __riscv_vadd_vx_i32m1(value, output_offset, vl);
    value = __riscv_vmax_vx_i32m1(value, output_min, vl);
    value = __riscv_vmin_vx_i32m1(value, output_max, vl);
    StoreUint8FromInt32(output, value, vl);
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void MultiplyInt16RoundingDivideByPOT(size_t size,
                                             const int16_t* input1,
                                             const int16_t* input2,
                                             int exponent, int16_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e16mf2(size);
    const vint16mf2_t lhs = __riscv_vle16_v_i16mf2(input1, vl);
    const vint16mf2_t rhs = __riscv_vle16_v_i16mf2(input2, vl);
    const vint32m1_t product = __riscv_vwmul_vv_i32m1(lhs, rhs, vl);
    const vint32m1_t rounded = RoundingDivideByPOT(product, exponent, vl);
    __riscv_vse16_v_i16mf2(
        output, __riscv_vnsra_wx_i16mf2(rounded, 0, vl), vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void MultiplyInt16ToInt8(size_t size, const int16_t* input1,
                                const int16_t* input2, int32_t multiplier,
                                int shift, int32_t output_zero_point,
                                int8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e16mf2(size);
    const vint32m1_t product = __riscv_vwmul_vv_i32m1(
        __riscv_vle16_v_i16mf2(input1, vl),
        __riscv_vle16_v_i16mf2(input2, vl), vl);
    vint32m1_t value =
        MultiplyByQuantizedMultiplier(product, multiplier, shift, vl);
    value = __riscv_vadd_vx_i32m1(value, output_zero_point, vl);
    value = __riscv_vmax_vx_i32m1(value, -128, vl);
    value = __riscv_vmin_vx_i32m1(value, 127, vl);
    const vint16mf2_t narrowed16 =
        __riscv_vnsra_wx_i16mf2(value, 0, vl);
    __riscv_vse8_v_i8mf4(
        output, __riscv_vnsra_wx_i8mf4(narrowed16, 0, vl), vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline void MultiplyAccumulateInt16(size_t size, const int16_t* input1,
                                    const int16_t* input2,
                                    int32_t multiplier, int shift,
                                    int16_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e16mf2(size);
    const vint32m1_t product = __riscv_vwmul_vv_i32m1(
        __riscv_vle16_v_i16mf2(input1, vl),
        __riscv_vle16_v_i16mf2(input2, vl), vl);
    vint32m1_t value =
        MultiplyByQuantizedMultiplier(product, multiplier, shift, vl);
    value = __riscv_vadd_vv_i32m1(
        value, __riscv_vsext_vf2_i32m1(
                   __riscv_vle16_v_i16mf2(output, vl), vl),
        vl);
    value = __riscv_vmax_vx_i32m1(value, -32768, vl);
    value = __riscv_vmin_vx_i32m1(value, 32767, vl);
    __riscv_vse16_v_i16mf2(
        output, __riscv_vnsra_wx_i16mf2(value, 0, vl), vl);
    input1 += vl;
    input2 += vl;
    output += vl;
    size -= vl;
  }
}

inline vint32m1_t Requantize(vint32m1_t value, int32_t input_zero_point,
                             int32_t multiplier, int shift,
                             int32_t output_zero_point, int32_t output_min,
                             int32_t output_max, size_t vl) {
  value = __riscv_vsub_vx_i32m1(value, input_zero_point, vl);
  value = MultiplyByQuantizedMultiplier(value, multiplier, shift, vl);
  value = __riscv_vadd_vx_i32m1(value, output_zero_point, vl);
  value = __riscv_vmax_vx_i32m1(value, output_min, vl);
  return __riscv_vmin_vx_i32m1(value, output_max, vl);
}

inline void RequantizeInt8(size_t size, const int8_t* input,
                           int32_t multiplier, int shift,
                           int32_t input_zero_point,
                           int32_t output_zero_point, int32_t output_min,
                           int32_t output_max, int8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t value = __riscv_vsext_vf4_i32m1(
        __riscv_vle8_v_i8mf4(input, vl), vl);
    value = Requantize(value, input_zero_point, multiplier, shift,
                       output_zero_point, output_min, output_max, vl);
    const vint16mf2_t narrowed16 =
        __riscv_vnsra_wx_i16mf2(value, 0, vl);
    __riscv_vse8_v_i8mf4(
        output, __riscv_vnsra_wx_i8mf4(narrowed16, 0, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void RequantizeUint8(size_t size, const uint8_t* input,
                            int32_t multiplier, int shift,
                            int32_t input_zero_point,
                            int32_t output_zero_point, int32_t output_min,
                            int32_t output_max, uint8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t value = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(__riscv_vle8_v_u8mf4(input, vl), vl));
    value = Requantize(value, input_zero_point, multiplier, shift,
                       output_zero_point, output_min, output_max, vl);
    const vint16mf2_t narrowed16 =
        __riscv_vnsra_wx_i16mf2(value, 0, vl);
    __riscv_vse8_v_i8mf4(
        reinterpret_cast<int8_t*>(output),
        __riscv_vnsra_wx_i8mf4(narrowed16, 0, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void RequantizeInt32ToUint8(size_t size, const int32_t* input,
                                   int32_t multiplier, int shift,
                                   int32_t output_zero_point,
                                   int32_t output_min, int32_t output_max,
                                   uint8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t value = __riscv_vle32_v_i32m1(input, vl);
    value = Requantize(value, 0, multiplier, shift, output_zero_point,
                       output_min, output_max, vl);
    const vint16mf2_t narrowed16 =
        __riscv_vnsra_wx_i16mf2(value, 0, vl);
    __riscv_vse8_v_i8mf4(
        reinterpret_cast<int8_t*>(output),
        __riscv_vnsra_wx_i8mf4(narrowed16, 0, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void RequantizePerChannelInt32ToInt8(
    size_t rows, ptrdiff_t row_stride, const int32_t* input,
    int32_t multiplier, int shift, int32_t output_zero_point,
    int32_t output_min, int32_t output_max, int8_t* output) {
  const ptrdiff_t input_stride = row_stride * sizeof(int32_t);
  while (rows != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(rows);
    vint32m1_t value = __riscv_vlse32_v_i32m1(input, input_stride, vl);
    value = Requantize(value, 0, multiplier, shift, output_zero_point,
                       output_min, output_max, vl);
    const vint16mf2_t narrowed16 =
        __riscv_vnsra_wx_i16mf2(value, 0, vl);
    __riscv_vsse8_v_i8mf4(
        output, row_stride,
        __riscv_vnsra_wx_i8mf4(narrowed16, 0, vl), vl);
    input += vl * row_stride;
    output += vl * row_stride;
    rows -= vl;
  }
}

inline void RequantizePerChannelInt32ToInt16(
    size_t rows, ptrdiff_t row_stride, const int32_t* input,
    int32_t multiplier, int shift, int32_t output_zero_point,
    int32_t output_min, int32_t output_max, int16_t* output) {
  const ptrdiff_t input_stride = row_stride * sizeof(int32_t);
  const ptrdiff_t output_stride = row_stride * sizeof(int16_t);
  while (rows != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(rows);
    vint32m1_t value = __riscv_vlse32_v_i32m1(input, input_stride, vl);
    value = Requantize(value, 0, multiplier, shift, output_zero_point,
                       output_min, output_max, vl);
    __riscv_vsse16_v_i16mf2(
        output, output_stride, __riscv_vnsra_wx_i16mf2(value, 0, vl), vl);
    input += vl * row_stride;
    output += vl * row_stride;
    rows -= vl;
  }
}

inline bool IsZeroFloat(size_t size, const float* input) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
    if (__riscv_vfirst_m_b32(
            __riscv_vmfne_vf_f32m1_b32(value, 0.0f, vl), vl) >= 0) {
      return false;
    }
    input += vl;
    size -= vl;
  }
  return true;
}

inline bool IsZeroInt8(size_t size, const int8_t* input) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e8m1(size);
    const vuint8m1_t value =
        __riscv_vle8_v_u8m1(reinterpret_cast<const uint8_t*>(input), vl);
    const vuint8m1_t seed = __riscv_vmv_v_x_u8m1(0, vl);
    if (__riscv_vmv_x_s_u8m1_u8(
            __riscv_vredmaxu_vs_u8m1_u8m1(value, seed, vl)) != 0) {
      return false;
    }
    input += vl;
    size -= vl;
  }
  return true;
}

inline void SubFromOneInt16(size_t size, const int16_t* input,
                            int16_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e16mf2(size);
    const vint16mf2_t value = __riscv_vle16_v_i16mf2(input, vl);
    __riscv_vse16_v_i16mf2(
        output, __riscv_vxor_vx_i16mf2(value, 32767, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void AccumulateInt8ToInt32(size_t size, const int8_t* input,
                                  int32_t* accumulator) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vint8mf4_t narrow = __riscv_vle8_v_i8mf4(input, vl);
    const vint32m1_t value = __riscv_vsext_vf4_i32m1(narrow, vl);
    const vint32m1_t acc = __riscv_vle32_v_i32m1(accumulator, vl);
    __riscv_vse32_v_i32m1(accumulator,
                           __riscv_vadd_vv_i32m1(acc, value, vl), vl);
    input += vl;
    accumulator += vl;
    size -= vl;
  }
}

inline void SumInt8Rows(size_t size, const int8_t* input, int rows,
                        ptrdiff_t row_stride, int32_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);
    const int8_t* row = input;
    for (int i = 0; i < rows; ++i) {
      const vint8mf4_t narrow = __riscv_vle8_v_i8mf4(row, vl);
      sum = __riscv_vadd_vv_i32m1(
          sum, __riscv_vsext_vf4_i32m1(narrow, vl), vl);
      row += row_stride;
    }
    __riscv_vse32_v_i32m1(output, sum, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void MaximumUint8InPlace(size_t size, const uint8_t* input,
                                uint8_t* accumulator) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e8m1(size);
    const vuint8m1_t value = __riscv_vle8_v_u8m1(input, vl);
    const vuint8m1_t acc = __riscv_vle8_v_u8m1(accumulator, vl);
    __riscv_vse8_v_u8m1(accumulator,
                         __riscv_vmaxu_vv_u8m1(acc, value, vl), vl);
    input += vl;
    accumulator += vl;
    size -= vl;
  }
}

inline void AccumulateUint8ToUint32(size_t size, const uint8_t* input,
                                    uint32_t* accumulator) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vuint8mf4_t narrow = __riscv_vle8_v_u8mf4(input, vl);
    const vuint32m1_t value = __riscv_vzext_vf4_u32m1(narrow, vl);
    const vuint32m1_t acc = __riscv_vle32_v_u32m1(accumulator, vl);
    __riscv_vse32_v_u32m1(accumulator,
                           __riscv_vadd_vv_u32m1(acc, value, vl), vl);
    input += vl;
    accumulator += vl;
    size -= vl;
  }
}

inline void SumUint8Rows(size_t size, const uint8_t* input, int rows,
                         ptrdiff_t row_stride, int32_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);
    const uint8_t* row = input;
    for (int i = 0; i < rows; ++i) {
      const vuint8mf4_t narrow = __riscv_vle8_v_u8mf4(row, vl);
      const vuint32m1_t extended = __riscv_vzext_vf4_u32m1(narrow, vl);
      sum = __riscv_vadd_vv_i32m1(
          sum, __riscv_vreinterpret_v_u32m1_i32m1(extended), vl);
      row += row_stride;
    }
    __riscv_vse32_v_i32m1(output, sum, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void ClampUint8(size_t size, const uint8_t* input,
                       uint8_t activation_min, uint8_t activation_max,
                       uint8_t* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e8m1(size);
    vuint8m1_t value = __riscv_vle8_v_u8m1(input, vl);
    value = __riscv_vmaxu_vx_u8m1(value, activation_min, vl);
    value = __riscv_vminu_vx_u8m1(value, activation_max, vl);
    __riscv_vse8_v_u8m1(output, value, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void DequantizeInt8(size_t size, const int8_t* input,
                           int32_t zero_point, float scale, float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m4(size);
    const vint8m1_t narrow = __riscv_vle8_v_i8m1(input, vl);
    vint32m4_t value = __riscv_vsext_vf4_i32m4(narrow, vl);
    value = __riscv_vsub_vx_i32m4(value, zero_point, vl);
    const vfloat32m4_t converted = __riscv_vfcvt_f_x_v_f32m4(value, vl);
    __riscv_vse32_v_f32m4(
        output, __riscv_vfmul_vf_f32m4(converted, scale, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void DequantizeUint8(size_t size, const uint8_t* input,
                            int32_t zero_point, float scale, float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m4(size);
    const vuint8m1_t narrow = __riscv_vle8_v_u8m1(input, vl);
    const vuint32m4_t extended = __riscv_vzext_vf4_u32m4(narrow, vl);
    vint32m4_t value = __riscv_vreinterpret_v_u32m4_i32m4(extended);
    value = __riscv_vsub_vx_i32m4(value, zero_point, vl);
    const vfloat32m4_t converted = __riscv_vfcvt_f_x_v_f32m4(value, vl);
    __riscv_vse32_v_f32m4(
        output, __riscv_vfmul_vf_f32m4(converted, scale, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void DequantizeInt16(size_t size, const int16_t* input,
                            int32_t zero_point, float scale, float* output) {
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m4(size);
    const vint16m2_t narrow = __riscv_vle16_v_i16m2(input, vl);
    vint32m4_t value = __riscv_vsext_vf2_i32m4(narrow, vl);
    value = __riscv_vsub_vx_i32m4(value, zero_point, vl);
    const vfloat32m4_t converted = __riscv_vfcvt_f_x_v_f32m4(value, vl);
    __riscv_vse32_v_f32m4(
        output, __riscv_vfmul_vf_f32m4(converted, scale, vl), vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline vint32m1_t AffineQuantizeToInt32(const float* input,
                                        float inverse_scale,
                                        int32_t zero_point, int32_t min_value,
                                        int32_t max_value, size_t vl) {
  vfloat32m1_t value = __riscv_vle32_v_f32m1(input, vl);
  value = __riscv_vfmul_vf_f32m1(value, inverse_scale, vl);
  vint32m1_t quantized = __riscv_vfcvt_x_f_v_i32m1(value, vl);
  quantized = __riscv_vadd_vx_i32m1(quantized, zero_point, vl);
  quantized = __riscv_vmax_vx_i32m1(quantized, min_value, vl);
  return __riscv_vmin_vx_i32m1(quantized, max_value, vl);
}

inline void AffineQuantizeInt8(size_t size, const float* input, float scale,
                               int32_t zero_point, int8_t* output) {
  const float inverse_scale = 1.0f / scale;
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vint32m1_t value = AffineQuantizeToInt32(
        input, inverse_scale, zero_point, -128, 127, vl);
    const vint16mf2_t narrowed16 = __riscv_vnsra_wx_i16mf2(value, 0, vl);
    const vint8mf4_t narrowed8 =
        __riscv_vnsra_wx_i8mf4(narrowed16, 0, vl);
    __riscv_vse8_v_i8mf4(output, narrowed8, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void AffineQuantizeUint8(size_t size, const float* input, float scale,
                                int32_t zero_point, uint8_t* output) {
  const float inverse_scale = 1.0f / scale;
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vint32m1_t value = AffineQuantizeToInt32(
        input, inverse_scale, zero_point, 0, 255, vl);
    const vint16mf2_t narrowed16 = __riscv_vnsra_wx_i16mf2(value, 0, vl);
    const vint8mf4_t narrowed8 =
        __riscv_vnsra_wx_i8mf4(narrowed16, 0, vl);
    __riscv_vse8_v_i8mf4(reinterpret_cast<int8_t*>(output), narrowed8, vl);
    input += vl;
    output += vl;
    size -= vl;
  }
}

inline void AffineQuantizeInt16(size_t size, const float* input, float scale,
                                int32_t zero_point, int16_t* output) {
  const float inverse_scale = 1.0f / scale;
  while (size != 0) {
    const size_t vl = __riscv_vsetvl_e32m1(size);
    const vint32m1_t value = AffineQuantizeToInt32(
        input, inverse_scale, zero_point, -32768, 32767, vl);
    __riscv_vse16_v_i16mf2(
        output, __riscv_vnsra_wx_i16mf2(value, 0, vl), vl);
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
#undef __riscv_vsetvl_e32m2
#undef __riscv_vsetvl_e32m4
#undef __riscv_vsetvl_e8m1
#undef __riscv_vsetvl_e8mf4
#undef __riscv_vsetvl_e16mf2
#undef __riscv_vle8_v_i8mf4
#undef __riscv_vle8_v_i8m1
#undef __riscv_vle8_v_i8mf2
#undef __riscv_vle8_v_u8mf4
#undef __riscv_vle8_v_u8m1
#undef __riscv_vle16_v_i16mf2
#undef __riscv_vle16_v_i16m2
#undef __riscv_vle32_v_f32m1
#undef __riscv_vle32_v_i32m1
#undef __riscv_vle32_v_i32m2
#undef __riscv_vle32_v_u32m1
#undef __riscv_vluxei8_v_u8m1
#undef __riscv_vse8_v_i8m1
#undef __riscv_vse8_v_i8mf4
#undef __riscv_vse8_v_i8mf2
#undef __riscv_vse8_v_u8m1
#undef __riscv_vse16_v_i16mf2
#undef __riscv_vse32_v_f32m1
#undef __riscv_vse32_v_f32m4
#undef __riscv_vse32_v_i32m1
#undef __riscv_vse32_v_i32m2
#undef __riscv_vse32_v_u32m1
#undef __riscv_vfadd_vf_f32m1
#undef __riscv_vfadd_vv_f32m1
#undef __riscv_vfrsub_vf_f32m1
#undef __riscv_vfsub_vf_f32m1
#undef __riscv_vadd_vv_i32m1
#undef __riscv_vadd_vv_i32m2
#undef __riscv_vsub_vv_i32m1
#undef __riscv_vadd_vv_u32m1
#undef __riscv_vadd_vx_i32m1
#undef __riscv_vadd_vx_i32m2
#undef __riscv_vadd_vx_i16mf2
#undef __riscv_vadd_vx_i16m1
#undef __riscv_vfcvt_f_x_v_f32m1
#undef __riscv_vfcvt_f_x_v_f32m4
#undef __riscv_vfcvt_x_f_v_i32m1
#undef __riscv_vfcvt_rtz_x_f_v_i32m1
#undef __riscv_vfmax_vf_f32m1
#undef __riscv_vfmin_vf_f32m1
#undef __riscv_vfmacc_vv_f32m1
#undef __riscv_vfmacc_vf_f32m1
#undef __riscv_vfmul_vf_f32m1
#undef __riscv_vfmul_vf_f32m4
#undef __riscv_vfmul_vv_f32m1
#undef __riscv_vfmv_f_s_f32m1_f32
#undef __riscv_vfmv_v_f_f32m1
#undef __riscv_vfredmax_vs_f32m1_f32m1
#undef __riscv_vfredmin_vs_f32m1_f32m1
#undef __riscv_vfredosum_vs_f32m1_f32m1
#undef __riscv_vmerge_vvm_f32m1
#undef __riscv_vmerge_vvm_i32m1
#undef __riscv_vmerge_vvm_i32m2
#undef __riscv_vmfge_vf_f32m1_b32
#undef __riscv_vmflt_vf_f32m1_b32
#undef __riscv_vmfne_vf_f32m1_b32
#undef __riscv_vfirst_m_b32
#undef __riscv_vmax_vv_i8m1
#undef __riscv_vmax_vx_i8m1
#undef __riscv_vmax_vx_i32m1
#undef __riscv_vmax_vx_i32m2
#undef __riscv_vmin_vv_i8m1
#undef __riscv_vmin_vx_i8m1
#undef __riscv_vmin_vx_i32m1
#undef __riscv_vmin_vx_i32m2
#undef __riscv_vmul_vv_i32m1
#undef __riscv_vmul_vx_i32m1
#undef __riscv_vmacc_vv_i32m1
#undef __riscv_vwmacc_vv_i32m1
#undef __riscv_vwmacc_vv_i32m2
#undef __riscv_vmv_v_x_i32m1
#undef __riscv_vmv_v_x_i32m2
#undef __riscv_vmv_v_x_i64m1
#undef __riscv_vmv_v_x_i8m1
#undef __riscv_vmv_x_s_i32m1_i32
#undef __riscv_vmv_x_s_i64m1_i64
#undef __riscv_vmv_x_s_i8m1_i8
#undef __riscv_vmv_v_x_u8m1
#undef __riscv_vmv_x_s_u8m1_u8
#undef __riscv_vredmax_vs_i8m1_i8m1
#undef __riscv_vredmaxu_vs_u8m1_u8m1
#undef __riscv_vredsum_vs_i32m1_i32m1
#undef __riscv_vwredsum_vs_i32m1_i64m1
#undef __riscv_vreinterpret_v_u32m1_i32m1
#undef __riscv_vreinterpret_v_u32m4_i32m4
#undef __riscv_vreinterpret_v_i32m1_u32m1
#undef __riscv_vsext_vf2_i32m1
#undef __riscv_vsext_vf2_i32m4
#undef __riscv_vsext_vf2_i16mf2
#undef __riscv_vsext_vf2_i16m1
#undef __riscv_vsext_vf4_i32m1
#undef __riscv_vsext_vf4_i32m2
#undef __riscv_vsext_vf4_i32m4
#undef __riscv_vsub_vx_i32m1
#undef __riscv_vsub_vx_i32m4
#undef __riscv_vnsra_wx_i16mf2
#undef __riscv_vnsra_wx_i16m1
#undef __riscv_vnsra_wx_i8mf4
#undef __riscv_vnsra_wx_i8mf2
#undef __riscv_vnsra_wx_i32m1
#undef __riscv_vnsra_wx_i32m2
#undef __riscv_vmaxu_vv_u8m1
#undef __riscv_vmaxu_vx_u8m1
#undef __riscv_vminu_vx_u8m1
#undef __riscv_vzext_vf4_u32m1
#undef __riscv_vzext_vf4_u32m4
#undef __riscv_vsrl_vx_u8mf4
#undef __riscv_vand_vx_u8mf4
#undef __riscv_vwmul_vv_i32m1
#undef __riscv_vand_vx_i32m1
#undef __riscv_vand_vx_i32m2
#undef __riscv_vand_vv_i32m1
#undef __riscv_vsra_vx_i32m1
#undef __riscv_vsra_vx_i32m2
#undef __riscv_vsra_vv_i32m1
#undef __riscv_vmslt_vx_i32m1_b32
#undef __riscv_vmslt_vx_i32m2_b16
#undef __riscv_vmsgt_vv_i32m1_b32
#undef __riscv_vmsgt_vv_i32m2_b16
#undef __riscv_vsll_vx_i32m1
#undef __riscv_vsll_vx_i32m2
#undef __riscv_vsll_vv_i32m1
#undef __riscv_vwmul_vx_i64m2
#undef __riscv_vwmul_vx_i64m4
#undef __riscv_vadd_vx_i64m2
#undef __riscv_vadd_vx_i64m4
#undef __riscv_vsadd_vv_i16mf2
#undef __riscv_vmax_vx_i16mf2
#undef __riscv_vmin_vx_i16mf2
#undef __riscv_vxor_vx_i16mf2
#endif

#endif  // defined(__riscv_vector)

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_OPTIMIZED_RVV_OPS_H_
