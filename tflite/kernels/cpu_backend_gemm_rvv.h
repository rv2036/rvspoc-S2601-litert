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

#ifndef TENSORFLOW_LITE_KERNELS_CPU_BACKEND_GEMM_RVV_H_
#define TENSORFLOW_LITE_KERNELS_CPU_BACKEND_GEMM_RVV_H_

#if defined(__riscv_vector)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <riscv_vector.h>

#include "tflite/kernels/cpu_backend_context.h"
#include "tflite/kernels/cpu_backend_gemm_params.h"
#include "tflite/kernels/cpu_backend_threadpool.h"
#include "tflite/kernels/internal/optimized/rvv_ops.h"

// LLVM 15 implements RVV 1.0 with the pre-0.12 intrinsic spelling. Keep the
// same source usable with that compiler and with current GCC/Clang releases.
#if defined(__clang__) && __clang_major__ < 17
#define TFLITE_RVV_VSETVL_E32M1 vsetvl_e32m1
#define TFLITE_RVV_VSETVL_E32M2 vsetvl_e32m2
#define TFLITE_RVV_VSETVLMAX_E32M1 vsetvlmax_e32m1
#define TFLITE_RVV_VLE32_F32M1 vle32_v_f32m1
#define TFLITE_RVV_VLE32_F32M2 vle32_v_f32m2
#define TFLITE_RVV_VLE32_I32M1 vle32_v_i32m1
#define TFLITE_RVV_VLE8_I8MF4 vle8_v_i8mf4
#define TFLITE_RVV_VLE8_U8MF4 vle8_v_u8mf4
#define TFLITE_RVV_VLSE32_F32M1 vlse32_v_f32m1
#define TFLITE_RVV_VLSE8_I8MF4 vlse8_v_i8mf4
#define TFLITE_RVV_VLSE8_U8MF4 vlse8_v_u8mf4
#define TFLITE_RVV_VLSE32_F32M2 vlse32_v_f32m2
#define TFLITE_RVV_VSE8_I8MF4 vse8_v_i8mf4
#define TFLITE_RVV_VSE8_U8MF4 vse8_v_u8mf4
#define TFLITE_RVV_VSE32_I32M1 vse32_v_i32m1
#define TFLITE_RVV_VSE32_F32M1 vse32_v_f32m1
#define TFLITE_RVV_VSE32_F32M2 vse32_v_f32m2
#define TFLITE_RVV_VFMACC_VF_F32M1 vfmacc_vf_f32m1
#define TFLITE_RVV_VFMACC_VF_F32M2 vfmacc_vf_f32m2
#define TFLITE_RVV_VFMACC_VV_F32M1 vfmacc_vv_f32m1
#define TFLITE_RVV_VMACC_VX_I32M1 vmacc_vx_i32m1
#define TFLITE_RVV_VWMACC_VX_I32M1 vwmacc_vx_i32m1
#define TFLITE_RVV_VMV_V_X_I32M1 vmv_v_x_i32m1
#define TFLITE_RVV_VADD_VV_I32M1 vadd_vv_i32m1
#define TFLITE_RVV_VADD_VX_I32M1 vadd_vx_i32m1
#define TFLITE_RVV_VSUB_VX_I32M1 vsub_vx_i32m1
#define TFLITE_RVV_VMAX_VX_I32M1 vmax_vx_i32m1
#define TFLITE_RVV_VMIN_VX_I32M1 vmin_vx_i32m1
#define TFLITE_RVV_VREINTERPRET_U32M1_I32M1 vreinterpret_v_u32m1_i32m1
#define TFLITE_RVV_VSEXT_VF4_I32M1 vsext_vf4_i32m1
#define TFLITE_RVV_VSEXT_VF2_I16MF2 vsext_vf2_i16mf2
#define TFLITE_RVV_VZEXT_VF4_U32M1 vzext_vf4_u32m1
#define TFLITE_RVV_VFMV_V_F_F32M1 vfmv_v_f_f32m1
#define TFLITE_RVV_VFMV_V_F_F32M2 vfmv_v_f_f32m2
#define TFLITE_RVV_VFMV_F_S_F32M1_F32 vfmv_f_s_f32m1_f32
#define TFLITE_RVV_VFREDOSUM_F32M1(values, seed, vl) \
  vfredosum_vs_f32m1_f32m1(seed, values, seed, vl)
#define TFLITE_RVV_VFMAX_VF_F32M1 vfmax_vf_f32m1
#define TFLITE_RVV_VFMAX_VF_F32M2 vfmax_vf_f32m2
#define TFLITE_RVV_VFMIN_VF_F32M1 vfmin_vf_f32m1
#define TFLITE_RVV_VFMIN_VF_F32M2 vfmin_vf_f32m2
#else
#define TFLITE_RVV_VSETVL_E32M1 __riscv_vsetvl_e32m1
#define TFLITE_RVV_VSETVL_E32M2 __riscv_vsetvl_e32m2
#define TFLITE_RVV_VSETVLMAX_E32M1 __riscv_vsetvlmax_e32m1
#define TFLITE_RVV_VLE32_F32M1 __riscv_vle32_v_f32m1
#define TFLITE_RVV_VLE32_F32M2 __riscv_vle32_v_f32m2
#define TFLITE_RVV_VLE32_I32M1 __riscv_vle32_v_i32m1
#define TFLITE_RVV_VLE8_I8MF4 __riscv_vle8_v_i8mf4
#define TFLITE_RVV_VLE8_U8MF4 __riscv_vle8_v_u8mf4
#define TFLITE_RVV_VLSE32_F32M1 __riscv_vlse32_v_f32m1
#define TFLITE_RVV_VLSE8_I8MF4 __riscv_vlse8_v_i8mf4
#define TFLITE_RVV_VLSE8_U8MF4 __riscv_vlse8_v_u8mf4
#define TFLITE_RVV_VLSE32_F32M2 __riscv_vlse32_v_f32m2
#define TFLITE_RVV_VSE8_I8MF4 __riscv_vse8_v_i8mf4
#define TFLITE_RVV_VSE8_U8MF4 __riscv_vse8_v_u8mf4
#define TFLITE_RVV_VSE32_I32M1 __riscv_vse32_v_i32m1
#define TFLITE_RVV_VSE32_F32M1 __riscv_vse32_v_f32m1
#define TFLITE_RVV_VSE32_F32M2 __riscv_vse32_v_f32m2
#define TFLITE_RVV_VFMACC_VF_F32M1 __riscv_vfmacc_vf_f32m1
#define TFLITE_RVV_VFMACC_VF_F32M2 __riscv_vfmacc_vf_f32m2
#define TFLITE_RVV_VFMACC_VV_F32M1 __riscv_vfmacc_vv_f32m1
#define TFLITE_RVV_VMACC_VX_I32M1 __riscv_vmacc_vx_i32m1
#define TFLITE_RVV_VWMACC_VX_I32M1 __riscv_vwmacc_vx_i32m1
#define TFLITE_RVV_VMV_V_X_I32M1 __riscv_vmv_v_x_i32m1
#define TFLITE_RVV_VADD_VV_I32M1 __riscv_vadd_vv_i32m1
#define TFLITE_RVV_VADD_VX_I32M1 __riscv_vadd_vx_i32m1
#define TFLITE_RVV_VSUB_VX_I32M1 __riscv_vsub_vx_i32m1
#define TFLITE_RVV_VMAX_VX_I32M1 __riscv_vmax_vx_i32m1
#define TFLITE_RVV_VMIN_VX_I32M1 __riscv_vmin_vx_i32m1
#define TFLITE_RVV_VREINTERPRET_U32M1_I32M1 \
  __riscv_vreinterpret_v_u32m1_i32m1
#define TFLITE_RVV_VSEXT_VF4_I32M1 __riscv_vsext_vf4_i32m1
#define TFLITE_RVV_VSEXT_VF2_I16MF2 __riscv_vsext_vf2_i16mf2
#define TFLITE_RVV_VZEXT_VF4_U32M1 __riscv_vzext_vf4_u32m1
#define TFLITE_RVV_VFMV_V_F_F32M1 __riscv_vfmv_v_f_f32m1
#define TFLITE_RVV_VFMV_V_F_F32M2 __riscv_vfmv_v_f_f32m2
#define TFLITE_RVV_VFMV_F_S_F32M1_F32 __riscv_vfmv_f_s_f32m1_f32
#define TFLITE_RVV_VFREDOSUM_F32M1(values, seed, vl) \
  __riscv_vfredosum_vs_f32m1_f32m1(values, seed, vl)
#define TFLITE_RVV_VFMAX_VF_F32M1 __riscv_vfmax_vf_f32m1
#define TFLITE_RVV_VFMAX_VF_F32M2 __riscv_vfmax_vf_f32m2
#define TFLITE_RVV_VFMIN_VF_F32M1 __riscv_vfmin_vf_f32m1
#define TFLITE_RVV_VFMIN_VF_F32M2 __riscv_vfmin_vf_f32m2
#endif

namespace tflite {
namespace cpu_backend_gemm {
namespace detail {

inline vfloat32m1_t RvvFloatGemmClamp(vfloat32m1_t value, float clamp_min,
                                      float clamp_max, size_t vl) {
  value = TFLITE_RVV_VFMIN_VF_F32M1(value, clamp_max, vl);
  return TFLITE_RVV_VFMAX_VF_F32M1(value, clamp_min, vl);
}

inline vfloat32m2_t RvvFloatGemmClamp(vfloat32m2_t value, float clamp_min,
                                      float clamp_max, size_t vl) {
  value = TFLITE_RVV_VFMIN_VF_F32M2(value, clamp_max, vl);
  return TFLITE_RVV_VFMAX_VF_F32M2(value, clamp_min, vl);
}

inline float RvvFloatGemmReduce(vfloat32m1_t value, size_t vl) {
  const vfloat32m1_t seed = TFLITE_RVV_VFMV_V_F_F32M1(0.0f, vl);
  return TFLITE_RVV_VFMV_F_S_F32M1_F32(
      TFLITE_RVV_VFREDOSUM_F32M1(value, seed, vl));
}

// Four rows by four columns with contiguous vector loads along the reduction
// dimension. Compared with vectorizing the output rows using strided loads,
// this reuses both weight and input vectors while keeping all memory accesses
// sequential.
inline void RvvFloatGemm4x4(const MatrixParams<float>& lhs_params,
                            const float* lhs_data,
                            const MatrixParams<float>& rhs_params,
                            const float* rhs_data,
                            const MatrixParams<float>& dst_params,
                            float* dst_data,
                            const GemmParams<float, float>& params, int row,
                            int col) {
  const int rows = lhs_params.rows;
  const int depth = lhs_params.cols;
  const size_t vlmax = TFLITE_RVV_VSETVLMAX_E32M1();
  vfloat32m1_t acc00 = TFLITE_RVV_VFMV_V_F_F32M1(0.0f, vlmax);
  vfloat32m1_t acc01 = acc00;
  vfloat32m1_t acc02 = acc00;
  vfloat32m1_t acc03 = acc00;
  vfloat32m1_t acc10 = acc00;
  vfloat32m1_t acc11 = acc00;
  vfloat32m1_t acc12 = acc00;
  vfloat32m1_t acc13 = acc00;
  vfloat32m1_t acc20 = acc00;
  vfloat32m1_t acc21 = acc00;
  vfloat32m1_t acc22 = acc00;
  vfloat32m1_t acc23 = acc00;
  vfloat32m1_t acc30 = acc00;
  vfloat32m1_t acc31 = acc00;
  vfloat32m1_t acc32 = acc00;
  vfloat32m1_t acc33 = acc00;
  int k = 0;
  for (; k + static_cast<int>(vlmax) <= depth; k += vlmax) {
    const vfloat32m1_t lhs0 =
        TFLITE_RVV_VLE32_F32M1(lhs_data + (row + 0) * depth + k, vlmax);
    const vfloat32m1_t lhs1 =
        TFLITE_RVV_VLE32_F32M1(lhs_data + (row + 1) * depth + k, vlmax);
    const vfloat32m1_t lhs2 =
        TFLITE_RVV_VLE32_F32M1(lhs_data + (row + 2) * depth + k, vlmax);
    const vfloat32m1_t lhs3 =
        TFLITE_RVV_VLE32_F32M1(lhs_data + (row + 3) * depth + k, vlmax);
    const vfloat32m1_t rhs0 =
        TFLITE_RVV_VLE32_F32M1(rhs_data + (col + 0) * depth + k, vlmax);
    const vfloat32m1_t rhs1 =
        TFLITE_RVV_VLE32_F32M1(rhs_data + (col + 1) * depth + k, vlmax);
    const vfloat32m1_t rhs2 =
        TFLITE_RVV_VLE32_F32M1(rhs_data + (col + 2) * depth + k, vlmax);
    const vfloat32m1_t rhs3 =
        TFLITE_RVV_VLE32_F32M1(rhs_data + (col + 3) * depth + k, vlmax);
    acc00 = TFLITE_RVV_VFMACC_VV_F32M1(acc00, lhs0, rhs0, vlmax);
    acc01 = TFLITE_RVV_VFMACC_VV_F32M1(acc01, lhs0, rhs1, vlmax);
    acc02 = TFLITE_RVV_VFMACC_VV_F32M1(acc02, lhs0, rhs2, vlmax);
    acc03 = TFLITE_RVV_VFMACC_VV_F32M1(acc03, lhs0, rhs3, vlmax);
    acc10 = TFLITE_RVV_VFMACC_VV_F32M1(acc10, lhs1, rhs0, vlmax);
    acc11 = TFLITE_RVV_VFMACC_VV_F32M1(acc11, lhs1, rhs1, vlmax);
    acc12 = TFLITE_RVV_VFMACC_VV_F32M1(acc12, lhs1, rhs2, vlmax);
    acc13 = TFLITE_RVV_VFMACC_VV_F32M1(acc13, lhs1, rhs3, vlmax);
    acc20 = TFLITE_RVV_VFMACC_VV_F32M1(acc20, lhs2, rhs0, vlmax);
    acc21 = TFLITE_RVV_VFMACC_VV_F32M1(acc21, lhs2, rhs1, vlmax);
    acc22 = TFLITE_RVV_VFMACC_VV_F32M1(acc22, lhs2, rhs2, vlmax);
    acc23 = TFLITE_RVV_VFMACC_VV_F32M1(acc23, lhs2, rhs3, vlmax);
    acc30 = TFLITE_RVV_VFMACC_VV_F32M1(acc30, lhs3, rhs0, vlmax);
    acc31 = TFLITE_RVV_VFMACC_VV_F32M1(acc31, lhs3, rhs1, vlmax);
    acc32 = TFLITE_RVV_VFMACC_VV_F32M1(acc32, lhs3, rhs2, vlmax);
    acc33 = TFLITE_RVV_VFMACC_VV_F32M1(acc33, lhs3, rhs3, vlmax);
  }

  float result[4][4] = {
      {RvvFloatGemmReduce(acc00, vlmax), RvvFloatGemmReduce(acc01, vlmax),
       RvvFloatGemmReduce(acc02, vlmax), RvvFloatGemmReduce(acc03, vlmax)},
      {RvvFloatGemmReduce(acc10, vlmax), RvvFloatGemmReduce(acc11, vlmax),
       RvvFloatGemmReduce(acc12, vlmax), RvvFloatGemmReduce(acc13, vlmax)},
      {RvvFloatGemmReduce(acc20, vlmax), RvvFloatGemmReduce(acc21, vlmax),
       RvvFloatGemmReduce(acc22, vlmax), RvvFloatGemmReduce(acc23, vlmax)},
      {RvvFloatGemmReduce(acc30, vlmax), RvvFloatGemmReduce(acc31, vlmax),
       RvvFloatGemmReduce(acc32, vlmax), RvvFloatGemmReduce(acc33, vlmax)}};
  for (; k < depth; ++k) {
    for (int r = 0; r < 4; ++r) {
      const float lhs = lhs_data[(row + r) * depth + k];
      for (int c = 0; c < 4; ++c) {
        result[r][c] += lhs * rhs_data[(col + c) * depth + k];
      }
    }
  }
  for (int r = 0; r < 4; ++r) {
    const float bias = params.bias ? params.bias[row + r] : 0.0f;
    for (int c = 0; c < 4; ++c) {
      const float value = std::max(
          params.clamp_min, std::min(params.clamp_max, result[r][c] + bias));
      dst_data[(col + c) * rows + row + r] = value;
    }
  }
}

inline void RvvFloatGemm4Cols(const MatrixParams<float>& lhs_params,
                              const float* lhs_data,
                              const MatrixParams<float>& rhs_params,
                              const float* rhs_data,
                              const MatrixParams<float>& dst_params,
                              float* dst_data,
                              const GemmParams<float, float>& params,
                              int col) {
  int row = 0;
  for (; row + 4 <= lhs_params.rows; row += 4) {
    RvvFloatGemm4x4(lhs_params, lhs_data, rhs_params, rhs_data, dst_params,
                    dst_data, params, row, col);
  }
  for (; row < lhs_params.rows; ++row) {
    for (int c = 0; c < 4; ++c) {
      float value = params.bias ? params.bias[row] : 0.0f;
      for (int k = 0; k < lhs_params.cols; ++k) {
        value += lhs_data[row * lhs_params.cols + k] *
                 rhs_data[(col + c) * rhs_params.rows + k];
      }
      dst_data[(col + c) * dst_params.rows + row] =
          std::max(params.clamp_min, std::min(params.clamp_max, value));
    }
  }
}

// Computes a row block of LHS times eight adjacent RHS columns. Vector lanes
// represent output rows. This avoids horizontal reductions, reuses each LHS
// load across eight columns, and writes each column contiguously. vsetvl makes
// the kernel independent of the hardware VLEN.
inline void RvvFloatGemm8Cols(const MatrixParams<float>& lhs_params,
                              const float* lhs_data,
                              const MatrixParams<float>& rhs_params,
                              const float* rhs_data,
                              const MatrixParams<float>& dst_params,
                              float* dst_data,
                              const GemmParams<float, float>& params,
                              int col) {
  const int rows = lhs_params.rows;
  const int depth = lhs_params.cols;
  for (int row = 0; row < rows;) {
    const size_t vl = TFLITE_RVV_VSETVL_E32M1(rows - row);
    const vfloat32m1_t initial =
        params.bias ? TFLITE_RVV_VLE32_F32M1(params.bias + row, vl)
                    : TFLITE_RVV_VFMV_V_F_F32M1(0.0f, vl);
    vfloat32m1_t acc0 = initial;
    vfloat32m1_t acc1 = initial;
    vfloat32m1_t acc2 = initial;
    vfloat32m1_t acc3 = initial;
    vfloat32m1_t acc4 = initial;
    vfloat32m1_t acc5 = initial;
    vfloat32m1_t acc6 = initial;
    vfloat32m1_t acc7 = initial;
    const float* rhs0 = rhs_data + (col + 0) * depth;
    const float* rhs1 = rhs_data + (col + 1) * depth;
    const float* rhs2 = rhs_data + (col + 2) * depth;
    const float* rhs3 = rhs_data + (col + 3) * depth;
    const float* rhs4 = rhs_data + (col + 4) * depth;
    const float* rhs5 = rhs_data + (col + 5) * depth;
    const float* rhs6 = rhs_data + (col + 6) * depth;
    const float* rhs7 = rhs_data + (col + 7) * depth;
    const float* lhs = lhs_data + row * depth;
    for (int k = 0; k < depth; ++k) {
      const vfloat32m1_t weights =
          TFLITE_RVV_VLE32_F32M1(lhs + k * vl, vl);
      acc0 = TFLITE_RVV_VFMACC_VF_F32M1(acc0, rhs0[k], weights, vl);
      acc1 = TFLITE_RVV_VFMACC_VF_F32M1(acc1, rhs1[k], weights, vl);
      acc2 = TFLITE_RVV_VFMACC_VF_F32M1(acc2, rhs2[k], weights, vl);
      acc3 = TFLITE_RVV_VFMACC_VF_F32M1(acc3, rhs3[k], weights, vl);
      acc4 = TFLITE_RVV_VFMACC_VF_F32M1(acc4, rhs4[k], weights, vl);
      acc5 = TFLITE_RVV_VFMACC_VF_F32M1(acc5, rhs5[k], weights, vl);
      acc6 = TFLITE_RVV_VFMACC_VF_F32M1(acc6, rhs6[k], weights, vl);
      acc7 = TFLITE_RVV_VFMACC_VF_F32M1(acc7, rhs7[k], weights, vl);
    }
    acc0 = RvvFloatGemmClamp(acc0, params.clamp_min, params.clamp_max, vl);
    acc1 = RvvFloatGemmClamp(acc1, params.clamp_min, params.clamp_max, vl);
    acc2 = RvvFloatGemmClamp(acc2, params.clamp_min, params.clamp_max, vl);
    acc3 = RvvFloatGemmClamp(acc3, params.clamp_min, params.clamp_max, vl);
    acc4 = RvvFloatGemmClamp(acc4, params.clamp_min, params.clamp_max, vl);
    acc5 = RvvFloatGemmClamp(acc5, params.clamp_min, params.clamp_max, vl);
    acc6 = RvvFloatGemmClamp(acc6, params.clamp_min, params.clamp_max, vl);
    acc7 = RvvFloatGemmClamp(acc7, params.clamp_min, params.clamp_max, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 0) * dst_params.rows + row,
                           acc0, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 1) * dst_params.rows + row,
                           acc1, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 2) * dst_params.rows + row,
                           acc2, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 3) * dst_params.rows + row,
                           acc3, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 4) * dst_params.rows + row,
                           acc4, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 5) * dst_params.rows + row,
                           acc5, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 6) * dst_params.rows + row,
                           acc6, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 7) * dst_params.rows + row,
                           acc7, vl);
    row += vl;
  }
}

inline void RvvFloatGemm16Cols(const MatrixParams<float>& lhs_params,
                               const float* lhs_data,
                               const MatrixParams<float>& rhs_params,
                               const float* rhs_data,
                               const MatrixParams<float>& dst_params,
                               float* dst_data,
                               const GemmParams<float, float>& params,
                               int col) {
  const int rows = lhs_params.rows;
  const int depth = lhs_params.cols;
  for (int row = 0; row < rows;) {
    const size_t vl = TFLITE_RVV_VSETVL_E32M1(rows - row);
    const vfloat32m1_t initial =
        params.bias ? TFLITE_RVV_VLE32_F32M1(params.bias + row, vl)
                    : TFLITE_RVV_VFMV_V_F_F32M1(0.0f, vl);
    vfloat32m1_t acc0 = initial;
    vfloat32m1_t acc1 = initial;
    vfloat32m1_t acc2 = initial;
    vfloat32m1_t acc3 = initial;
    vfloat32m1_t acc4 = initial;
    vfloat32m1_t acc5 = initial;
    vfloat32m1_t acc6 = initial;
    vfloat32m1_t acc7 = initial;
    vfloat32m1_t acc8 = initial;
    vfloat32m1_t acc9 = initial;
    vfloat32m1_t acc10 = initial;
    vfloat32m1_t acc11 = initial;
    vfloat32m1_t acc12 = initial;
    vfloat32m1_t acc13 = initial;
    vfloat32m1_t acc14 = initial;
    vfloat32m1_t acc15 = initial;
    const float* lhs = lhs_data + row * depth;
    for (int k = 0; k < depth; ++k) {
      const vfloat32m1_t weights =
          TFLITE_RVV_VLE32_F32M1(lhs + k * vl, vl);
      acc0 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc0, rhs_data[(col + 0) * depth + k], weights, vl);
      acc1 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc1, rhs_data[(col + 1) * depth + k], weights, vl);
      acc2 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc2, rhs_data[(col + 2) * depth + k], weights, vl);
      acc3 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc3, rhs_data[(col + 3) * depth + k], weights, vl);
      acc4 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc4, rhs_data[(col + 4) * depth + k], weights, vl);
      acc5 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc5, rhs_data[(col + 5) * depth + k], weights, vl);
      acc6 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc6, rhs_data[(col + 6) * depth + k], weights, vl);
      acc7 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc7, rhs_data[(col + 7) * depth + k], weights, vl);
      acc8 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc8, rhs_data[(col + 8) * depth + k], weights, vl);
      acc9 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc9, rhs_data[(col + 9) * depth + k], weights, vl);
      acc10 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc10, rhs_data[(col + 10) * depth + k], weights, vl);
      acc11 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc11, rhs_data[(col + 11) * depth + k], weights, vl);
      acc12 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc12, rhs_data[(col + 12) * depth + k], weights, vl);
      acc13 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc13, rhs_data[(col + 13) * depth + k], weights, vl);
      acc14 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc14, rhs_data[(col + 14) * depth + k], weights, vl);
      acc15 = TFLITE_RVV_VFMACC_VF_F32M1(
          acc15, rhs_data[(col + 15) * depth + k], weights, vl);
    }
    acc0 = RvvFloatGemmClamp(acc0, params.clamp_min, params.clamp_max, vl);
    acc1 = RvvFloatGemmClamp(acc1, params.clamp_min, params.clamp_max, vl);
    acc2 = RvvFloatGemmClamp(acc2, params.clamp_min, params.clamp_max, vl);
    acc3 = RvvFloatGemmClamp(acc3, params.clamp_min, params.clamp_max, vl);
    acc4 = RvvFloatGemmClamp(acc4, params.clamp_min, params.clamp_max, vl);
    acc5 = RvvFloatGemmClamp(acc5, params.clamp_min, params.clamp_max, vl);
    acc6 = RvvFloatGemmClamp(acc6, params.clamp_min, params.clamp_max, vl);
    acc7 = RvvFloatGemmClamp(acc7, params.clamp_min, params.clamp_max, vl);
    acc8 = RvvFloatGemmClamp(acc8, params.clamp_min, params.clamp_max, vl);
    acc9 = RvvFloatGemmClamp(acc9, params.clamp_min, params.clamp_max, vl);
    acc10 = RvvFloatGemmClamp(acc10, params.clamp_min, params.clamp_max, vl);
    acc11 = RvvFloatGemmClamp(acc11, params.clamp_min, params.clamp_max, vl);
    acc12 = RvvFloatGemmClamp(acc12, params.clamp_min, params.clamp_max, vl);
    acc13 = RvvFloatGemmClamp(acc13, params.clamp_min, params.clamp_max, vl);
    acc14 = RvvFloatGemmClamp(acc14, params.clamp_min, params.clamp_max, vl);
    acc15 = RvvFloatGemmClamp(acc15, params.clamp_min, params.clamp_max, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 0) * rows + row, acc0, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 1) * rows + row, acc1, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 2) * rows + row, acc2, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 3) * rows + row, acc3, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 4) * rows + row, acc4, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 5) * rows + row, acc5, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 6) * rows + row, acc6, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 7) * rows + row, acc7, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 8) * rows + row, acc8, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 9) * rows + row, acc9, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 10) * rows + row, acc10, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 11) * rows + row, acc11, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 12) * rows + row, acc12, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 13) * rows + row, acc13, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 14) * rows + row, acc14, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + (col + 15) * rows + row, acc15, vl);
    row += vl;
  }
}

inline void RvvFloatGemm1Col(const MatrixParams<float>& lhs_params,
                             const float* lhs_data,
                             const MatrixParams<float>& rhs_params,
                             const float* rhs_data,
                             const MatrixParams<float>& dst_params,
                             float* dst_data,
                             const GemmParams<float, float>& params,
                             int col) {
  const int rows = lhs_params.rows;
  const int depth = lhs_params.cols;
  const float* rhs = rhs_data + col * depth;
  for (int row = 0; row < rows;) {
    const size_t vl = TFLITE_RVV_VSETVL_E32M1(rows - row);
    vfloat32m1_t acc =
        params.bias ? TFLITE_RVV_VLE32_F32M1(params.bias + row, vl)
                    : TFLITE_RVV_VFMV_V_F_F32M1(0.0f, vl);
    const float* lhs = lhs_data + row * depth;
    for (int k = 0; k < depth; ++k) {
      const vfloat32m1_t weights =
          TFLITE_RVV_VLE32_F32M1(lhs + k * vl, vl);
      acc = TFLITE_RVV_VFMACC_VF_F32M1(acc, rhs[k], weights, vl);
    }
    acc = RvvFloatGemmClamp(acc, params.clamp_min, params.clamp_max, vl);
    TFLITE_RVV_VSE32_F32M1(dst_data + col * dst_params.rows + row, acc, vl);
    row += vl;
  }
}

inline void RvvFloatGemmRange(const MatrixParams<float>& lhs_params,
                              const float* lhs_data,
                              const MatrixParams<float>& rhs_params,
                              const float* rhs_data,
                              const MatrixParams<float>& dst_params,
                              float* dst_data,
                              const GemmParams<float, float>& params,
                              int col_start, int col_end, bool use_wide_tile) {
  int col = col_start;
  if (use_wide_tile) {
    for (; col + 16 <= col_end; col += 16) {
      RvvFloatGemm16Cols(lhs_params, lhs_data, rhs_params, rhs_data, dst_params,
                         dst_data, params, col);
    }
  }
  for (; col + 8 <= col_end; col += 8) {
    RvvFloatGemm8Cols(lhs_params, lhs_data, rhs_params, rhs_data, dst_params,
                      dst_data, params, col);
  }
  for (; col < col_end; ++col) {
    RvvFloatGemm1Col(lhs_params, lhs_data, rhs_params, rhs_data, dst_params,
                     dst_data, params, col);
  }
}

class RvvFloatGemmTask : public cpu_backend_threadpool::Task {
 public:
  RvvFloatGemmTask(const MatrixParams<float>& lhs_params,
                   const float* lhs_data,
                   const MatrixParams<float>& rhs_params,
                   const float* rhs_data,
                   const MatrixParams<float>& dst_params, float* dst_data,
                   const GemmParams<float, float>& params, int col_start,
                   int col_end)
      : lhs_params_(lhs_params),
        lhs_data_(lhs_data),
        rhs_params_(rhs_params),
        rhs_data_(rhs_data),
        dst_params_(dst_params),
        dst_data_(dst_data),
        params_(params),
        col_start_(col_start),
        col_end_(col_end) {}

  void Run() override {
    RvvFloatGemmRange(lhs_params_, lhs_data_, rhs_params_, rhs_data_,
                      dst_params_, dst_data_, params_, col_start_, col_end_,
                      false);
  }

 private:
  const MatrixParams<float>& lhs_params_;
  const float* lhs_data_;
  const MatrixParams<float>& rhs_params_;
  const float* rhs_data_;
  const MatrixParams<float>& dst_params_;
  float* dst_data_;
  const GemmParams<float, float>& params_;
  int col_start_;
  int col_end_;
};

inline vint32m1_t RvvLoadStridedUint8AsInt32(const uint8_t* data,
                                             ptrdiff_t stride,
                                             int32_t zero_point, size_t vl) {
  const vuint8mf4_t narrow = TFLITE_RVV_VLSE8_U8MF4(data, stride, vl);
  vint32m1_t wide = TFLITE_RVV_VREINTERPRET_U32M1_I32M1(
      TFLITE_RVV_VZEXT_VF4_U32M1(narrow, vl));
  return TFLITE_RVV_VSUB_VX_I32M1(wide, zero_point, vl);
}

inline vint32m1_t RvvLoadUint8AsInt32(const uint8_t* data,
                                      int32_t zero_point, size_t vl) {
  const vuint8mf4_t narrow = TFLITE_RVV_VLE8_U8MF4(data, vl);
  vint32m1_t wide = TFLITE_RVV_VREINTERPRET_U32M1_I32M1(
      TFLITE_RVV_VZEXT_VF4_U32M1(narrow, vl));
  return TFLITE_RVV_VSUB_VX_I32M1(wide, zero_point, vl);
}

inline vint32m1_t RvvFinalizeUint8Gemm(
    vint32m1_t value, const MatrixParams<uint8_t>& dst_params,
    const GemmParams<int32_t, uint8_t>& params, size_t vl) {
  value = optimized_ops::rvv::MultiplyByQuantizedMultiplier(
      value, params.multiplier_fixedpoint, params.multiplier_exponent, vl);
  value = TFLITE_RVV_VADD_VX_I32M1(value, dst_params.zero_point, vl);
  value = TFLITE_RVV_VMAX_VX_I32M1(value, params.clamp_min, vl);
  return TFLITE_RVV_VMIN_VX_I32M1(value, params.clamp_max, vl);
}

inline void RvvUint8Gemm8Cols(const MatrixParams<uint8_t>& lhs_params,
                              const uint8_t* lhs_data,
                              const MatrixParams<uint8_t>& rhs_params,
                              const uint8_t* rhs_data,
                              const MatrixParams<uint8_t>& dst_params,
                              uint8_t* dst_data,
                              const GemmParams<int32_t, uint8_t>& params,
                              int col) {
  const int rows = lhs_params.rows;
  const int depth = lhs_params.cols;
  for (int row = 0; row < rows;) {
    const size_t vl = TFLITE_RVV_VSETVL_E32M1(rows - row);
    const vint32m1_t initial =
        params.bias ? TFLITE_RVV_VLE32_I32M1(params.bias + row, vl)
                    : TFLITE_RVV_VMV_V_X_I32M1(0, vl);
    vint32m1_t acc0 = initial;
    vint32m1_t acc1 = initial;
    vint32m1_t acc2 = initial;
    vint32m1_t acc3 = initial;
    vint32m1_t acc4 = initial;
    vint32m1_t acc5 = initial;
    vint32m1_t acc6 = initial;
    vint32m1_t acc7 = initial;
    const uint8_t* rhs0 = rhs_data + (col + 0) * depth;
    const uint8_t* rhs1 = rhs_data + (col + 1) * depth;
    const uint8_t* rhs2 = rhs_data + (col + 2) * depth;
    const uint8_t* rhs3 = rhs_data + (col + 3) * depth;
    const uint8_t* rhs4 = rhs_data + (col + 4) * depth;
    const uint8_t* rhs5 = rhs_data + (col + 5) * depth;
    const uint8_t* rhs6 = rhs_data + (col + 6) * depth;
    const uint8_t* rhs7 = rhs_data + (col + 7) * depth;
    const uint8_t* lhs = lhs_data + row * depth;
    for (int k = 0; k < depth; ++k) {
      const vint32m1_t weights = RvvLoadUint8AsInt32(
          lhs + k * vl, lhs_params.zero_point, vl);
      acc0 = TFLITE_RVV_VMACC_VX_I32M1(
          acc0, static_cast<int32_t>(rhs0[k]) - rhs_params.zero_point, weights,
          vl);
      acc1 = TFLITE_RVV_VMACC_VX_I32M1(
          acc1, static_cast<int32_t>(rhs1[k]) - rhs_params.zero_point, weights,
          vl);
      acc2 = TFLITE_RVV_VMACC_VX_I32M1(
          acc2, static_cast<int32_t>(rhs2[k]) - rhs_params.zero_point, weights,
          vl);
      acc3 = TFLITE_RVV_VMACC_VX_I32M1(
          acc3, static_cast<int32_t>(rhs3[k]) - rhs_params.zero_point, weights,
          vl);
      acc4 = TFLITE_RVV_VMACC_VX_I32M1(
          acc4, static_cast<int32_t>(rhs4[k]) - rhs_params.zero_point, weights,
          vl);
      acc5 = TFLITE_RVV_VMACC_VX_I32M1(
          acc5, static_cast<int32_t>(rhs5[k]) - rhs_params.zero_point, weights,
          vl);
      acc6 = TFLITE_RVV_VMACC_VX_I32M1(
          acc6, static_cast<int32_t>(rhs6[k]) - rhs_params.zero_point, weights,
          vl);
      acc7 = TFLITE_RVV_VMACC_VX_I32M1(
          acc7, static_cast<int32_t>(rhs7[k]) - rhs_params.zero_point, weights,
          vl);
    }
    acc0 = RvvFinalizeUint8Gemm(acc0, dst_params, params, vl);
    acc1 = RvvFinalizeUint8Gemm(acc1, dst_params, params, vl);
    acc2 = RvvFinalizeUint8Gemm(acc2, dst_params, params, vl);
    acc3 = RvvFinalizeUint8Gemm(acc3, dst_params, params, vl);
    acc4 = RvvFinalizeUint8Gemm(acc4, dst_params, params, vl);
    acc5 = RvvFinalizeUint8Gemm(acc5, dst_params, params, vl);
    acc6 = RvvFinalizeUint8Gemm(acc6, dst_params, params, vl);
    acc7 = RvvFinalizeUint8Gemm(acc7, dst_params, params, vl);
    optimized_ops::rvv::StoreUint8FromInt32(
        dst_data + (col + 0) * dst_params.rows + row, acc0, vl);
    optimized_ops::rvv::StoreUint8FromInt32(
        dst_data + (col + 1) * dst_params.rows + row, acc1, vl);
    optimized_ops::rvv::StoreUint8FromInt32(
        dst_data + (col + 2) * dst_params.rows + row, acc2, vl);
    optimized_ops::rvv::StoreUint8FromInt32(
        dst_data + (col + 3) * dst_params.rows + row, acc3, vl);
    optimized_ops::rvv::StoreUint8FromInt32(
        dst_data + (col + 4) * dst_params.rows + row, acc4, vl);
    optimized_ops::rvv::StoreUint8FromInt32(
        dst_data + (col + 5) * dst_params.rows + row, acc5, vl);
    optimized_ops::rvv::StoreUint8FromInt32(
        dst_data + (col + 6) * dst_params.rows + row, acc6, vl);
    optimized_ops::rvv::StoreUint8FromInt32(
        dst_data + (col + 7) * dst_params.rows + row, acc7, vl);
    row += vl;
  }
}

inline void RvvUint8Gemm1Col(const MatrixParams<uint8_t>& lhs_params,
                             const uint8_t* lhs_data,
                             const MatrixParams<uint8_t>& rhs_params,
                             const uint8_t* rhs_data,
                             const MatrixParams<uint8_t>& dst_params,
                             uint8_t* dst_data,
                             const GemmParams<int32_t, uint8_t>& params,
                             int col) {
  const int rows = lhs_params.rows;
  const int depth = lhs_params.cols;
  const uint8_t* rhs = rhs_data + col * depth;
  for (int row = 0; row < rows;) {
    const size_t vl = TFLITE_RVV_VSETVL_E32M1(rows - row);
    vint32m1_t acc =
        params.bias ? TFLITE_RVV_VLE32_I32M1(params.bias + row, vl)
                    : TFLITE_RVV_VMV_V_X_I32M1(0, vl);
    const uint8_t* lhs = lhs_data + row * depth;
    for (int k = 0; k < depth; ++k) {
      const vint32m1_t weights = RvvLoadUint8AsInt32(
          lhs + k * vl, lhs_params.zero_point, vl);
      acc = TFLITE_RVV_VMACC_VX_I32M1(
          acc, static_cast<int32_t>(rhs[k]) - rhs_params.zero_point, weights,
          vl);
    }
    acc = RvvFinalizeUint8Gemm(acc, dst_params, params, vl);
    optimized_ops::rvv::StoreUint8FromInt32(
        dst_data + col * dst_params.rows + row, acc, vl);
    row += vl;
  }
}

inline void RvvUint8GemmRange(const MatrixParams<uint8_t>& lhs_params,
                              const uint8_t* lhs_data,
                              const MatrixParams<uint8_t>& rhs_params,
                              const uint8_t* rhs_data,
                              const MatrixParams<uint8_t>& dst_params,
                              uint8_t* dst_data,
                              const GemmParams<int32_t, uint8_t>& params,
                              int col_start, int col_end) {
  int col = col_start;
  for (; col + 8 <= col_end; col += 8) {
    RvvUint8Gemm8Cols(lhs_params, lhs_data, rhs_params, rhs_data, dst_params,
                      dst_data, params, col);
  }
  for (; col < col_end; ++col) {
    RvvUint8Gemm1Col(lhs_params, lhs_data, rhs_params, rhs_data, dst_params,
                     dst_data, params, col);
  }
}

class RvvUint8GemmTask : public cpu_backend_threadpool::Task {
 public:
  RvvUint8GemmTask(const MatrixParams<uint8_t>& lhs_params,
                   const uint8_t* lhs_data,
                   const MatrixParams<uint8_t>& rhs_params,
                   const uint8_t* rhs_data,
                   const MatrixParams<uint8_t>& dst_params, uint8_t* dst_data,
                   const GemmParams<int32_t, uint8_t>& params, int col_start,
                   int col_end)
      : lhs_params_(lhs_params),
        lhs_data_(lhs_data),
        rhs_params_(rhs_params),
        rhs_data_(rhs_data),
        dst_params_(dst_params),
        dst_data_(dst_data),
        params_(params),
        col_start_(col_start),
        col_end_(col_end) {}

  void Run() override {
    RvvUint8GemmRange(lhs_params_, lhs_data_, rhs_params_, rhs_data_,
                      dst_params_, dst_data_, params_, col_start_, col_end_);
  }

 private:
  const MatrixParams<uint8_t>& lhs_params_;
  const uint8_t* lhs_data_;
  const MatrixParams<uint8_t>& rhs_params_;
  const uint8_t* rhs_data_;
  const MatrixParams<uint8_t>& dst_params_;
  uint8_t* dst_data_;
  const GemmParams<int32_t, uint8_t>& params_;
  int col_start_;
  int col_end_;
};

using Int8PerRowGemmParams =
    GemmParams<int32_t, int8_t,
               QuantizationFlavor::kIntegerWithPerRowMultiplier>;

inline vint32m1_t RvvFinalizeInt8PerRowGemm(
    vint32m1_t value, vint32m1_t multiplier, vint32m1_t shift,
    const MatrixParams<int8_t>& dst_params,
    const Int8PerRowGemmParams& params, size_t vl) {
  value = optimized_ops::rvv::MultiplyByQuantizedMultiplier(
      value, multiplier, shift, vl);
  value = TFLITE_RVV_VADD_VX_I32M1(value, dst_params.zero_point, vl);
  value = TFLITE_RVV_VMAX_VX_I32M1(value, params.clamp_min, vl);
  return TFLITE_RVV_VMIN_VX_I32M1(value, params.clamp_max, vl);
}

inline vint32m1_t RvvLoadStridedInt8AsInt32(const int8_t* data,
                                            ptrdiff_t stride,
                                            int32_t zero_point, size_t vl) {
  vint32m1_t wide = TFLITE_RVV_VSEXT_VF4_I32M1(
      TFLITE_RVV_VLSE8_I8MF4(data, stride, vl), vl);
  return TFLITE_RVV_VSUB_VX_I32M1(wide, zero_point, vl);
}

// The accumulation is vectorized over output rows. Requantization remains
// scalar because int8 convolution has an independent multiplier and exponent
// for every output row. The arithmetic work is dominated by the dot products,
// and keeping the per-row parameters scalar avoids any VLEN assumptions.
inline void RvvInt8PerRowGemm8Cols(
    const MatrixParams<int8_t>& lhs_params, const int8_t* lhs_data,
    const MatrixParams<int8_t>& rhs_params, const int8_t* rhs_data,
    const MatrixParams<int8_t>& dst_params, int8_t* dst_data,
    const Int8PerRowGemmParams& params, int col) {
  const int rows = lhs_params.rows;
  const int depth = lhs_params.cols;
  for (int row = 0; row < rows;) {
    const size_t vl = TFLITE_RVV_VSETVL_E32M1(rows - row);
    const vint32m1_t initial =
        params.bias ? TFLITE_RVV_VLE32_I32M1(params.bias + row, vl)
                    : TFLITE_RVV_VMV_V_X_I32M1(0, vl);
    vint32m1_t acc0 = initial;
    vint32m1_t acc1 = initial;
    vint32m1_t acc2 = initial;
    vint32m1_t acc3 = initial;
    vint32m1_t acc4 = initial;
    vint32m1_t acc5 = initial;
    vint32m1_t acc6 = initial;
    vint32m1_t acc7 = initial;
    const int8_t* rhs0 = rhs_data + (col + 0) * depth;
    const int8_t* rhs1 = rhs_data + (col + 1) * depth;
    const int8_t* rhs2 = rhs_data + (col + 2) * depth;
    const int8_t* rhs3 = rhs_data + (col + 3) * depth;
    const int8_t* rhs4 = rhs_data + (col + 4) * depth;
    const int8_t* rhs5 = rhs_data + (col + 5) * depth;
    const int8_t* rhs6 = rhs_data + (col + 6) * depth;
    const int8_t* rhs7 = rhs_data + (col + 7) * depth;
    const int8_t* lhs = lhs_data + row * depth;
    for (int k = 0; k < depth; ++k) {
      const vint16mf2_t weights = TFLITE_RVV_VSEXT_VF2_I16MF2(
          TFLITE_RVV_VLE8_I8MF4(lhs + k * vl, vl), vl);
      acc0 = TFLITE_RVV_VWMACC_VX_I32M1(
          acc0, static_cast<int16_t>(rhs0[k]), weights, vl);
      acc1 = TFLITE_RVV_VWMACC_VX_I32M1(
          acc1, static_cast<int16_t>(rhs1[k]), weights, vl);
      acc2 = TFLITE_RVV_VWMACC_VX_I32M1(
          acc2, static_cast<int16_t>(rhs2[k]), weights, vl);
      acc3 = TFLITE_RVV_VWMACC_VX_I32M1(
          acc3, static_cast<int16_t>(rhs3[k]), weights, vl);
      acc4 = TFLITE_RVV_VWMACC_VX_I32M1(
          acc4, static_cast<int16_t>(rhs4[k]), weights, vl);
      acc5 = TFLITE_RVV_VWMACC_VX_I32M1(
          acc5, static_cast<int16_t>(rhs5[k]), weights, vl);
      acc6 = TFLITE_RVV_VWMACC_VX_I32M1(
          acc6, static_cast<int16_t>(rhs6[k]), weights, vl);
      acc7 = TFLITE_RVV_VWMACC_VX_I32M1(
          acc7, static_cast<int16_t>(rhs7[k]), weights, vl);
    }
    const vint32m1_t multiplier = TFLITE_RVV_VLE32_I32M1(
        params.multiplier_fixedpoint_perchannel + row, vl);
    const vint32m1_t shift = TFLITE_RVV_VLE32_I32M1(
        params.multiplier_exponent_perchannel + row, vl);
    acc0 = RvvFinalizeInt8PerRowGemm(acc0, multiplier, shift, dst_params,
                                     params, vl);
    acc1 = RvvFinalizeInt8PerRowGemm(acc1, multiplier, shift, dst_params,
                                     params, vl);
    acc2 = RvvFinalizeInt8PerRowGemm(acc2, multiplier, shift, dst_params,
                                     params, vl);
    acc3 = RvvFinalizeInt8PerRowGemm(acc3, multiplier, shift, dst_params,
                                     params, vl);
    acc4 = RvvFinalizeInt8PerRowGemm(acc4, multiplier, shift, dst_params,
                                     params, vl);
    acc5 = RvvFinalizeInt8PerRowGemm(acc5, multiplier, shift, dst_params,
                                     params, vl);
    acc6 = RvvFinalizeInt8PerRowGemm(acc6, multiplier, shift, dst_params,
                                     params, vl);
    acc7 = RvvFinalizeInt8PerRowGemm(acc7, multiplier, shift, dst_params,
                                     params, vl);
    optimized_ops::rvv::StoreInt8FromInt32(
        dst_data + (col + 0) * dst_params.rows + row, acc0, vl);
    optimized_ops::rvv::StoreInt8FromInt32(
        dst_data + (col + 1) * dst_params.rows + row, acc1, vl);
    optimized_ops::rvv::StoreInt8FromInt32(
        dst_data + (col + 2) * dst_params.rows + row, acc2, vl);
    optimized_ops::rvv::StoreInt8FromInt32(
        dst_data + (col + 3) * dst_params.rows + row, acc3, vl);
    optimized_ops::rvv::StoreInt8FromInt32(
        dst_data + (col + 4) * dst_params.rows + row, acc4, vl);
    optimized_ops::rvv::StoreInt8FromInt32(
        dst_data + (col + 5) * dst_params.rows + row, acc5, vl);
    optimized_ops::rvv::StoreInt8FromInt32(
        dst_data + (col + 6) * dst_params.rows + row, acc6, vl);
    optimized_ops::rvv::StoreInt8FromInt32(
        dst_data + (col + 7) * dst_params.rows + row, acc7, vl);
    row += vl;
  }
}

inline void RvvInt8PerRowGemm16Cols(
    const MatrixParams<int8_t>& lhs_params, const int8_t* lhs_data,
    const MatrixParams<int8_t>& rhs_params, const int8_t* rhs_data,
    const MatrixParams<int8_t>& dst_params, int8_t* dst_data,
    const Int8PerRowGemmParams& params, int col, int32_t* scratch,
    size_t scratch_stride) {
  const int rows = lhs_params.rows;
  const int depth = lhs_params.cols;
  const ptrdiff_t lhs_stride = static_cast<ptrdiff_t>(depth);
  for (int row = 0; row < rows;) {
    const size_t vl = TFLITE_RVV_VSETVL_E32M1(rows - row);
    const vint32m1_t initial =
        params.bias ? TFLITE_RVV_VLE32_I32M1(params.bias + row, vl)
                    : TFLITE_RVV_VMV_V_X_I32M1(0, vl);
    vint32m1_t acc0 = initial;
    vint32m1_t acc1 = initial;
    vint32m1_t acc2 = initial;
    vint32m1_t acc3 = initial;
    vint32m1_t acc4 = initial;
    vint32m1_t acc5 = initial;
    vint32m1_t acc6 = initial;
    vint32m1_t acc7 = initial;
    vint32m1_t acc8 = initial;
    vint32m1_t acc9 = initial;
    vint32m1_t acc10 = initial;
    vint32m1_t acc11 = initial;
    vint32m1_t acc12 = initial;
    vint32m1_t acc13 = initial;
    vint32m1_t acc14 = initial;
    vint32m1_t acc15 = initial;
    const int8_t* lhs = lhs_data + row * depth;
    for (int k = 0; k < depth; ++k) {
      const vint32m1_t weights = RvvLoadStridedInt8AsInt32(
          lhs + k, lhs_stride, lhs_params.zero_point, vl);
      acc0 = TFLITE_RVV_VMACC_VX_I32M1(
          acc0, static_cast<int32_t>(rhs_data[(col + 0) * depth + k]) -
                    rhs_params.zero_point,
          weights, vl);
      acc1 = TFLITE_RVV_VMACC_VX_I32M1(
          acc1, static_cast<int32_t>(rhs_data[(col + 1) * depth + k]) -
                    rhs_params.zero_point,
          weights, vl);
      acc2 = TFLITE_RVV_VMACC_VX_I32M1(
          acc2, static_cast<int32_t>(rhs_data[(col + 2) * depth + k]) -
                    rhs_params.zero_point,
          weights, vl);
      acc3 = TFLITE_RVV_VMACC_VX_I32M1(
          acc3, static_cast<int32_t>(rhs_data[(col + 3) * depth + k]) -
                    rhs_params.zero_point,
          weights, vl);
      acc4 = TFLITE_RVV_VMACC_VX_I32M1(
          acc4, static_cast<int32_t>(rhs_data[(col + 4) * depth + k]) -
                    rhs_params.zero_point,
          weights, vl);
      acc5 = TFLITE_RVV_VMACC_VX_I32M1(
          acc5, static_cast<int32_t>(rhs_data[(col + 5) * depth + k]) -
                    rhs_params.zero_point,
          weights, vl);
      acc6 = TFLITE_RVV_VMACC_VX_I32M1(
          acc6, static_cast<int32_t>(rhs_data[(col + 6) * depth + k]) -
                    rhs_params.zero_point,
          weights, vl);
      acc7 = TFLITE_RVV_VMACC_VX_I32M1(
          acc7, static_cast<int32_t>(rhs_data[(col + 7) * depth + k]) -
                    rhs_params.zero_point,
          weights, vl);
      acc8 = TFLITE_RVV_VMACC_VX_I32M1(
          acc8, static_cast<int32_t>(rhs_data[(col + 8) * depth + k]) -
                    rhs_params.zero_point,
          weights, vl);
      acc9 = TFLITE_RVV_VMACC_VX_I32M1(
          acc9, static_cast<int32_t>(rhs_data[(col + 9) * depth + k]) -
                    rhs_params.zero_point,
          weights, vl);
      acc10 = TFLITE_RVV_VMACC_VX_I32M1(
          acc10, static_cast<int32_t>(rhs_data[(col + 10) * depth + k]) -
                     rhs_params.zero_point,
          weights, vl);
      acc11 = TFLITE_RVV_VMACC_VX_I32M1(
          acc11, static_cast<int32_t>(rhs_data[(col + 11) * depth + k]) -
                     rhs_params.zero_point,
          weights, vl);
      acc12 = TFLITE_RVV_VMACC_VX_I32M1(
          acc12, static_cast<int32_t>(rhs_data[(col + 12) * depth + k]) -
                     rhs_params.zero_point,
          weights, vl);
      acc13 = TFLITE_RVV_VMACC_VX_I32M1(
          acc13, static_cast<int32_t>(rhs_data[(col + 13) * depth + k]) -
                     rhs_params.zero_point,
          weights, vl);
      acc14 = TFLITE_RVV_VMACC_VX_I32M1(
          acc14, static_cast<int32_t>(rhs_data[(col + 14) * depth + k]) -
                     rhs_params.zero_point,
          weights, vl);
      acc15 = TFLITE_RVV_VMACC_VX_I32M1(
          acc15, static_cast<int32_t>(rhs_data[(col + 15) * depth + k]) -
                     rhs_params.zero_point,
          weights, vl);
    }
    TFLITE_RVV_VSE32_I32M1(scratch + 0 * scratch_stride, acc0, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 1 * scratch_stride, acc1, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 2 * scratch_stride, acc2, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 3 * scratch_stride, acc3, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 4 * scratch_stride, acc4, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 5 * scratch_stride, acc5, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 6 * scratch_stride, acc6, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 7 * scratch_stride, acc7, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 8 * scratch_stride, acc8, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 9 * scratch_stride, acc9, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 10 * scratch_stride, acc10, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 11 * scratch_stride, acc11, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 12 * scratch_stride, acc12, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 13 * scratch_stride, acc13, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 14 * scratch_stride, acc14, vl);
    TFLITE_RVV_VSE32_I32M1(scratch + 15 * scratch_stride, acc15, vl);
    for (size_t lane = 0; lane < vl; ++lane) {
      const int output_row = row + lane;
      for (int c = 0; c < 16; ++c) {
        int32_t value = scratch[c * scratch_stride + lane];
        value = MultiplyByQuantizedMultiplier(
            value, params.multiplier_fixedpoint_perchannel[output_row],
            params.multiplier_exponent_perchannel[output_row]);
        value += dst_params.zero_point;
        value = std::max<int32_t>(
            params.clamp_min, std::min<int32_t>(params.clamp_max, value));
        dst_data[(col + c) * dst_params.rows + output_row] =
            static_cast<int8_t>(value);
      }
    }
    row += vl;
  }
}

inline void RvvInt8PerRowGemmRange(
    const MatrixParams<int8_t>& lhs_params, const int8_t* lhs_data,
    const MatrixParams<int8_t>& rhs_params, const int8_t* rhs_data,
    const MatrixParams<int8_t>& dst_params, int8_t* dst_data,
    const Int8PerRowGemmParams& params, int col_start, int col_end) {
  int col = col_start;
  for (; col + 8 <= col_end; col += 8) {
    RvvInt8PerRowGemm8Cols(lhs_params, lhs_data, rhs_params, rhs_data,
                           dst_params, dst_data, params, col);
  }
  for (; col < col_end; ++col) {
    const int depth = lhs_params.cols;
    const int8_t* rhs = rhs_data + col * depth;
    for (int row = 0; row < lhs_params.rows;) {
      const size_t vl = TFLITE_RVV_VSETVL_E32M1(lhs_params.rows - row);
      vint32m1_t acc =
          params.bias ? TFLITE_RVV_VLE32_I32M1(params.bias + row, vl)
                      : TFLITE_RVV_VMV_V_X_I32M1(0, vl);
      const int8_t* lhs = lhs_data + row * depth;
      for (int k = 0; k < depth; ++k) {
        const vint16mf2_t weights = TFLITE_RVV_VSEXT_VF2_I16MF2(
            TFLITE_RVV_VLE8_I8MF4(lhs + k * vl, vl), vl);
        acc = TFLITE_RVV_VWMACC_VX_I32M1(
            acc, static_cast<int16_t>(rhs[k]), weights, vl);
      }
      const vint32m1_t multiplier = TFLITE_RVV_VLE32_I32M1(
          params.multiplier_fixedpoint_perchannel + row, vl);
      const vint32m1_t shift = TFLITE_RVV_VLE32_I32M1(
          params.multiplier_exponent_perchannel + row, vl);
      acc = RvvFinalizeInt8PerRowGemm(acc, multiplier, shift, dst_params,
                                      params, vl);
      optimized_ops::rvv::StoreInt8FromInt32(
          dst_data + col * dst_params.rows + row, acc, vl);
      row += vl;
    }
  }
}

class RvvInt8PerRowGemmTask : public cpu_backend_threadpool::Task {
 public:
  RvvInt8PerRowGemmTask(
      const MatrixParams<int8_t>& lhs_params, const int8_t* lhs_data,
      const MatrixParams<int8_t>& rhs_params, const int8_t* rhs_data,
      const MatrixParams<int8_t>& dst_params, int8_t* dst_data,
      const Int8PerRowGemmParams& params, int col_start, int col_end)
      : lhs_params_(lhs_params),
        lhs_data_(lhs_data),
        rhs_params_(rhs_params),
        rhs_data_(rhs_data),
        dst_params_(dst_params),
        dst_data_(dst_data),
        params_(params),
        col_start_(col_start),
        col_end_(col_end) {}

  void Run() override {
    RvvInt8PerRowGemmRange(lhs_params_, lhs_data_, rhs_params_, rhs_data_,
                           dst_params_, dst_data_, params_, col_start_,
                           col_end_);
  }

 private:
  const MatrixParams<int8_t>& lhs_params_;
  const int8_t* lhs_data_;
  const MatrixParams<int8_t>& rhs_params_;
  const int8_t* rhs_data_;
  const MatrixParams<int8_t>& dst_params_;
  int8_t* dst_data_;
  const Int8PerRowGemmParams& params_;
  int col_start_;
  int col_end_;
};

struct RvvPackedInt8Lhs {
  const int8_t* source = nullptr;
  const CpuBackendContext* context = nullptr;
  int rows = 0;
  int cols = 0;
  size_t vlmax = 0;
  std::vector<int8_t> data;
  std::vector<int32_t> row_sums;
};

inline void RvvPackInt8Lhs(const MatrixParams<int8_t>& lhs_params,
                           const int8_t* lhs_data,
                           RvvPackedInt8Lhs* packed) {
  packed->source = lhs_data;
  packed->rows = lhs_params.rows;
  packed->cols = lhs_params.cols;
  packed->vlmax = TFLITE_RVV_VSETVLMAX_E32M1();
  packed->data.resize(static_cast<size_t>(lhs_params.rows) * lhs_params.cols);
  packed->row_sums.resize(lhs_params.rows);
  for (int row = 0; row < lhs_params.rows;) {
    const size_t vl = TFLITE_RVV_VSETVL_E32M1(lhs_params.rows - row);
    vint32m1_t sum = TFLITE_RVV_VMV_V_X_I32M1(0, vl);
    for (int k = 0; k < lhs_params.cols; ++k) {
      const vint8mf4_t weights = TFLITE_RVV_VLSE8_I8MF4(
          lhs_data + row * lhs_params.cols + k, lhs_params.cols, vl);
      TFLITE_RVV_VSE8_I8MF4(
          packed->data.data() + row * lhs_params.cols + k * vl, weights, vl);
      sum = TFLITE_RVV_VADD_VV_I32M1(
          sum, TFLITE_RVV_VSEXT_VF4_I32M1(weights, vl), vl);
    }
    TFLITE_RVV_VSE32_I32M1(packed->row_sums.data() + row, sum, vl);
    row += vl;
  }
}

struct RvvPackedFloatLhs {
  const float* source = nullptr;
  const CpuBackendContext* context = nullptr;
  int rows = 0;
  int cols = 0;
  size_t vlmax = 0;
  std::vector<float> data;
};

struct RvvPackedUint8Lhs {
  const uint8_t* source = nullptr;
  const CpuBackendContext* context = nullptr;
  int rows = 0;
  int cols = 0;
  size_t vlmax = 0;
  std::vector<uint8_t> data;
};

inline void RvvPackUint8Lhs(const MatrixParams<uint8_t>& lhs_params,
                            const uint8_t* lhs_data,
                            RvvPackedUint8Lhs* packed) {
  packed->source = lhs_data;
  packed->rows = lhs_params.rows;
  packed->cols = lhs_params.cols;
  packed->vlmax = TFLITE_RVV_VSETVLMAX_E32M1();
  packed->data.resize(static_cast<size_t>(lhs_params.rows) * lhs_params.cols);
  for (int row = 0; row < lhs_params.rows;) {
    const size_t vl = TFLITE_RVV_VSETVL_E32M1(lhs_params.rows - row);
    for (int k = 0; k < lhs_params.cols; ++k) {
      const vuint8mf4_t weights = TFLITE_RVV_VLSE8_U8MF4(
          lhs_data + row * lhs_params.cols + k, lhs_params.cols, vl);
      TFLITE_RVV_VSE8_U8MF4(
          packed->data.data() + row * lhs_params.cols + k * vl, weights, vl);
    }
    row += vl;
  }
}

inline void RvvPackFloatLhs(const MatrixParams<float>& lhs_params,
                            const float* lhs_data,
                            RvvPackedFloatLhs* packed) {
  packed->source = lhs_data;
  packed->rows = lhs_params.rows;
  packed->cols = lhs_params.cols;
  packed->vlmax = TFLITE_RVV_VSETVLMAX_E32M1();
  packed->data.resize(static_cast<size_t>(lhs_params.rows) * lhs_params.cols);
  for (int row = 0; row < lhs_params.rows;) {
    const size_t vl = TFLITE_RVV_VSETVL_E32M1(lhs_params.rows - row);
    for (int k = 0; k < lhs_params.cols; ++k) {
      const vfloat32m1_t weights = TFLITE_RVV_VLSE32_F32M1(
          lhs_data + row * lhs_params.cols + k,
          static_cast<ptrdiff_t>(lhs_params.cols) * sizeof(float), vl);
      TFLITE_RVV_VSE32_F32M1(
          packed->data.data() + row * lhs_params.cols + k * vl, weights, vl);
    }
    row += vl;
  }
}

template <typename LhsScalar, typename RhsScalar, typename AccumScalar,
          typename DstScalar, QuantizationFlavor quantization_flavor>
inline bool TryRvvGemm(
    const MatrixParams<LhsScalar>& lhs_params, const LhsScalar* lhs_data,
    const MatrixParams<RhsScalar>& rhs_params, const RhsScalar* rhs_data,
    const MatrixParams<DstScalar>& dst_params, DstScalar* dst_data,
    const GemmParams<AccumScalar, DstScalar, quantization_flavor>& params,
    CpuBackendContext* context) {
  return false;
}

inline bool TryRvvGemm(const MatrixParams<float>& lhs_params,
                       const float* lhs_data,
                       const MatrixParams<float>& rhs_params,
                       const float* rhs_data,
                       const MatrixParams<float>& dst_params, float* dst_data,
                       const GemmParams<float, float>& params,
                       CpuBackendContext* context) {
  if (lhs_params.order != Order::kRowMajor ||
      rhs_params.order != Order::kColMajor ||
      dst_params.order != Order::kColMajor || lhs_params.rows < 4 ||
      lhs_params.cols < 8 || rhs_params.cols < 1) {
    return false;
  }

  RvvPackedFloatLhs local_packed;
  const RvvPackedFloatLhs* packed = &local_packed;
  if (lhs_params.cache_policy == CachePolicy::kNeverCache) {
    RvvPackFloatLhs(lhs_params, lhs_data, &local_packed);
  } else {
    static thread_local std::vector<RvvPackedFloatLhs> cache;
    packed = nullptr;
    const size_t vlmax = TFLITE_RVV_VSETVLMAX_E32M1();
    for (const auto& entry : cache) {
      if (entry.source == lhs_data && entry.context == context &&
          entry.rows == lhs_params.rows &&
          entry.cols == lhs_params.cols && entry.vlmax == vlmax) {
        packed = &entry;
        break;
      }
    }
    if (!packed) {
      if (cache.size() >= 256) cache.clear();
      cache.emplace_back();
      RvvPackFloatLhs(lhs_params, lhs_data, &cache.back());
      cache.back().context = context;
      packed = &cache.back();
    }
  }

  const int tile_count = (rhs_params.cols + 7) / 8;
  const int thread_count =
      std::max(1, std::min(context->max_num_threads(), tile_count));
  if (thread_count == 1) {
    RvvFloatGemmRange(lhs_params, packed->data.data(), rhs_params, rhs_data,
                      dst_params, dst_data, params, 0, rhs_params.cols, true);
    return true;
  }

  std::vector<RvvFloatGemmTask> tasks;
  tasks.reserve(thread_count);
  const int tiles_per_task = (tile_count + thread_count - 1) / thread_count;
  int tile_start = 0;
  for (int i = 0; i < thread_count && tile_start < tile_count; ++i) {
    const int tile_end = std::min(tile_count, tile_start + tiles_per_task);
    tasks.emplace_back(lhs_params, packed->data.data(), rhs_params, rhs_data,
                       dst_params, dst_data, params, tile_start * 8,
                       std::min(rhs_params.cols, tile_end * 8));
    tile_start = tile_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(), context);
  return true;
}

inline bool TryRvvGemm(
    const MatrixParams<uint8_t>& lhs_params, const uint8_t* lhs_data,
    const MatrixParams<uint8_t>& rhs_params, const uint8_t* rhs_data,
    const MatrixParams<uint8_t>& dst_params, uint8_t* dst_data,
    const GemmParams<int32_t, uint8_t>& params, CpuBackendContext* context) {
  if (lhs_params.order != Order::kRowMajor ||
      rhs_params.order != Order::kColMajor ||
      dst_params.order != Order::kColMajor || lhs_params.rows < 4 ||
      lhs_params.cols < 8 || rhs_params.cols < 1) {
    return false;
  }
  RvvPackedUint8Lhs local_packed;
  const RvvPackedUint8Lhs* packed = &local_packed;
  if (lhs_params.cache_policy == CachePolicy::kNeverCache) {
    RvvPackUint8Lhs(lhs_params, lhs_data, &local_packed);
  } else {
    static thread_local std::vector<RvvPackedUint8Lhs> cache;
    packed = nullptr;
    const size_t vlmax = TFLITE_RVV_VSETVLMAX_E32M1();
    for (const auto& entry : cache) {
      if (entry.source == lhs_data && entry.context == context &&
          entry.rows == lhs_params.rows &&
          entry.cols == lhs_params.cols && entry.vlmax == vlmax) {
        packed = &entry;
        break;
      }
    }
    if (!packed) {
      if (cache.size() >= 256) cache.clear();
      cache.emplace_back();
      RvvPackUint8Lhs(lhs_params, lhs_data, &cache.back());
      cache.back().context = context;
      packed = &cache.back();
    }
  }
  const int tile_count = (rhs_params.cols + 7) / 8;
  const int thread_count =
      std::max(1, std::min(context->max_num_threads(), tile_count));
  if (thread_count == 1) {
    RvvUint8GemmRange(lhs_params, packed->data.data(), rhs_params, rhs_data,
                      dst_params, dst_data, params, 0, rhs_params.cols);
    return true;
  }
  std::vector<RvvUint8GemmTask> tasks;
  tasks.reserve(thread_count);
  const int tiles_per_task = (tile_count + thread_count - 1) / thread_count;
  int tile_start = 0;
  for (int i = 0; i < thread_count && tile_start < tile_count; ++i) {
    const int tile_end = std::min(tile_count, tile_start + tiles_per_task);
    tasks.emplace_back(lhs_params, packed->data.data(), rhs_params, rhs_data,
                       dst_params, dst_data, params, tile_start * 8,
                       std::min(rhs_params.cols, tile_end * 8));
    tile_start = tile_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(), context);
  return true;
}

inline bool TryRvvGemm(
    const MatrixParams<int8_t>& lhs_params, const int8_t* lhs_data,
    const MatrixParams<int8_t>& rhs_params, const int8_t* rhs_data,
    const MatrixParams<int8_t>& dst_params, int8_t* dst_data,
    const Int8PerRowGemmParams& params, CpuBackendContext* context) {
  if (lhs_params.order != Order::kRowMajor ||
      rhs_params.order != Order::kColMajor ||
      dst_params.order != Order::kColMajor || lhs_params.rows < 4 ||
      lhs_params.cols < 8 || rhs_params.cols < 1 ||
      lhs_params.zero_point != 0) {
    return false;
  }
  Int8PerRowGemmParams adjusted_params = params;
  RvvPackedInt8Lhs local_packed;
  const RvvPackedInt8Lhs* packed = &local_packed;
  if (lhs_params.cache_policy == CachePolicy::kNeverCache) {
    RvvPackInt8Lhs(lhs_params, lhs_data, &local_packed);
  } else {
    static thread_local std::vector<RvvPackedInt8Lhs> cache;
    packed = nullptr;
    const size_t vlmax = TFLITE_RVV_VSETVLMAX_E32M1();
    for (const auto& entry : cache) {
      if (entry.source == lhs_data && entry.context == context &&
          entry.rows == lhs_params.rows &&
          entry.cols == lhs_params.cols && entry.vlmax == vlmax) {
        packed = &entry;
        break;
      }
    }
    if (!packed) {
      if (cache.size() >= 256) cache.clear();
      cache.emplace_back();
      RvvPackInt8Lhs(lhs_params, lhs_data, &cache.back());
      cache.back().context = context;
      packed = &cache.back();
    }
  }
  std::vector<int32_t> adjusted_bias;
  if (rhs_params.zero_point != 0) {
    adjusted_bias.resize(lhs_params.rows);
    for (int row = 0; row < lhs_params.rows; ++row) {
      adjusted_bias[row] = (params.bias ? params.bias[row] : 0) -
                           rhs_params.zero_point * packed->row_sums[row];
    }
    adjusted_params.bias = adjusted_bias.data();
  }
  const int tile_count = (rhs_params.cols + 7) / 8;
  const int thread_count =
      std::max(1, std::min(context->max_num_threads(), tile_count));
  if (thread_count == 1) {
    RvvInt8PerRowGemmRange(lhs_params, packed->data.data(), rhs_params, rhs_data,
                           dst_params, dst_data, adjusted_params, 0,
                           rhs_params.cols);
    return true;
  }
  std::vector<RvvInt8PerRowGemmTask> tasks;
  tasks.reserve(thread_count);
  const int tiles_per_task = (tile_count + thread_count - 1) / thread_count;
  int tile_start = 0;
  for (int i = 0; i < thread_count && tile_start < tile_count; ++i) {
    const int tile_end = std::min(tile_count, tile_start + tiles_per_task);
    tasks.emplace_back(lhs_params, packed->data.data(), rhs_params, rhs_data,
                       dst_params, dst_data, adjusted_params, tile_start * 8,
                       std::min(rhs_params.cols, tile_end * 8));
    tile_start = tile_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(), context);
  return true;
}

}  // namespace detail
}  // namespace cpu_backend_gemm
}  // namespace tflite

#undef TFLITE_RVV_VSETVL_E32M1
#undef TFLITE_RVV_VSETVL_E32M2
#undef TFLITE_RVV_VSETVLMAX_E32M1
#undef TFLITE_RVV_VLE32_F32M1
#undef TFLITE_RVV_VLE32_F32M2
#undef TFLITE_RVV_VLE32_I32M1
#undef TFLITE_RVV_VLE8_I8MF4
#undef TFLITE_RVV_VLE8_U8MF4
#undef TFLITE_RVV_VLSE32_F32M1
#undef TFLITE_RVV_VLSE8_I8MF4
#undef TFLITE_RVV_VLSE8_U8MF4
#undef TFLITE_RVV_VLSE32_F32M2
#undef TFLITE_RVV_VSE8_I8MF4
#undef TFLITE_RVV_VSE8_U8MF4
#undef TFLITE_RVV_VSE32_I32M1
#undef TFLITE_RVV_VSE32_F32M1
#undef TFLITE_RVV_VSE32_F32M2
#undef TFLITE_RVV_VFMACC_VF_F32M1
#undef TFLITE_RVV_VFMACC_VF_F32M2
#undef TFLITE_RVV_VFMACC_VV_F32M1
#undef TFLITE_RVV_VMACC_VX_I32M1
#undef TFLITE_RVV_VWMACC_VX_I32M1
#undef TFLITE_RVV_VMV_V_X_I32M1
#undef TFLITE_RVV_VADD_VV_I32M1
#undef TFLITE_RVV_VADD_VX_I32M1
#undef TFLITE_RVV_VSUB_VX_I32M1
#undef TFLITE_RVV_VMAX_VX_I32M1
#undef TFLITE_RVV_VMIN_VX_I32M1
#undef TFLITE_RVV_VREINTERPRET_U32M1_I32M1
#undef TFLITE_RVV_VSEXT_VF4_I32M1
#undef TFLITE_RVV_VSEXT_VF2_I16MF2
#undef TFLITE_RVV_VZEXT_VF4_U32M1
#undef TFLITE_RVV_VFMV_V_F_F32M1
#undef TFLITE_RVV_VFMV_V_F_F32M2
#undef TFLITE_RVV_VFMV_F_S_F32M1_F32
#undef TFLITE_RVV_VFREDOSUM_F32M1
#undef TFLITE_RVV_VFMAX_VF_F32M1
#undef TFLITE_RVV_VFMAX_VF_F32M2
#undef TFLITE_RVV_VFMIN_VF_F32M1
#undef TFLITE_RVV_VFMIN_VF_F32M2

#endif  // defined(__riscv_vector)

#endif  // TENSORFLOW_LITE_KERNELS_CPU_BACKEND_GEMM_RVV_H_
