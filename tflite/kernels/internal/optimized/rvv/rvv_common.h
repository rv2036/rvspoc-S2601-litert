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
#ifndef TFLITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_COMMON_H_
#define TFLITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_COMMON_H_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif

#ifndef TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS
#define TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS 0
#endif

#ifndef TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT
#define TFLITE_RVV_INT8_PREPARED_RIGHT_SHIFT 0
#endif

#ifndef TFLITE_RVV_INT8_DEPTHWISE_FULL_ACTIVATION_FASTPATH
#define TFLITE_RVV_INT8_DEPTHWISE_FULL_ACTIVATION_FASTPATH 0
#endif

#ifndef TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
#define TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT 0
#endif

#ifndef TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT
#define TFLITE_RVV_INT8_DEPTHWISE_FUSED_REQUANT 0
#endif

#ifndef TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5
#define TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5 0
#endif

#ifndef TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_EDGES
#define TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_EDGES 0
#endif

#ifndef TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_WIDTH7
#define TFLITE_RVV_INT8_DEPTHWISE_SLIDING_5X5_WIDTH7 0
#endif

#ifndef TFLITE_RVV_INT8_DEPTHWISE_WIDTH7_TAIL3
#define TFLITE_RVV_INT8_DEPTHWISE_WIDTH7_TAIL3 0
#endif

#ifndef TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_TAIL2
#define TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_TAIL2 0
#endif

#ifndef TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_EDGES_EXACT
#define TFLITE_RVV_INT8_DEPTHWISE_SAMEPAD_EDGES_EXACT 0
#endif
#line 43
namespace tflite {
namespace optimized_ops {
namespace rvv {

struct RuntimeConfig {
  bool pointwise_enabled;
  bool direct_enabled;
  bool depthwise_enabled;
  bool fully_connected_enabled;
  bool vector_requant_enabled;
  bool fused_pointwise_requant_enabled;
  bool quantize_requant_enabled;
  bool negative_shift_requant_enabled;
  bool uint8_center_input_enabled;
  bool f32_panel_pack_enabled;
  bool f32_panel_partial_enabled;
  bool quant_panel_pack_enabled;
  bool depthwise_sliding_x_enabled;
  int pointwise_tile;
  int pointwise_k_unroll;
  int pointwise_k_block;
  int pointwise_prefetch_distance;
};

inline bool ReadRuntimeFlag(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr || value[0] != '0';
}

inline int ReadRuntimeInt(const char* name, int default_value) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') return default_value;
  char* end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0') return default_value;
  return static_cast<int>(parsed);
}

inline size_t VectorLengthBytes() {
#if defined(__riscv_vector)
  size_t vlenb;
  asm volatile("csrr %0, vlenb" : "=r"(vlenb));
  return vlenb;
#else
  return 0;
#endif
}

inline const RuntimeConfig& GetRuntimeConfig() {
  static const RuntimeConfig config = [] {
    // A210 exposes VLEN=128.  On that machine the LMUL=4, four-pixel kernel
    // is substantially faster than the LMUL=2, eight-pixel kernel across all
    // six contest models.  Keep the wider-VLEN default used by QEMU while
    // selecting the measured A210 winner automatically.
    const int default_pointwise_tile = VectorLengthBytes() <= 16 ? 4 : 8;
    int pointwise_tile = ReadRuntimeInt("TFLITE_RVV_POINTWISE_TILE",
                                        default_pointwise_tile);
    if (pointwise_tile != 4 && pointwise_tile != 8) {
      pointwise_tile = default_pointwise_tile;
    }
    int prefetch_distance = ReadRuntimeInt("TFLITE_RVV_POINTWISE_PREFETCH", 0);
    if (prefetch_distance < 0 || prefetch_distance > 64) {
      prefetch_distance = 0;
    }
    int pointwise_k_unroll =
        ReadRuntimeInt("TFLITE_RVV_POINTWISE_K_UNROLL", -1);
    if (pointwise_k_unroll != -1 && pointwise_k_unroll != 1 &&
        pointwise_k_unroll != 2) {
      pointwise_k_unroll = -1;
    }
    int pointwise_k_block =
        ReadRuntimeInt("TFLITE_RVV_POINTWISE_K_BLOCK", -1);
    if (pointwise_k_block != -2 && pointwise_k_block != -1 &&
        pointwise_k_block != 0 &&
        pointwise_k_block != 16 && pointwise_k_block != 24 &&
        pointwise_k_block != 32 && pointwise_k_block != 64 &&
        pointwise_k_block != 128) {
      pointwise_k_block = -1;
    }
    return RuntimeConfig{
        ReadRuntimeFlag("TFLITE_RVV_POINTWISE"),
        ReadRuntimeFlag("TFLITE_RVV_DIRECT"),
        ReadRuntimeFlag("TFLITE_RVV_DEPTHWISE"),
        ReadRuntimeFlag("TFLITE_RVV_FC"),
        ReadRuntimeFlag("TFLITE_RVV_REQUANT"),
        ReadRuntimeFlag("TFLITE_RVV_POINTWISE_FUSED_REQUANT"),
        ReadRuntimeInt("TFLITE_RVV_QUANTIZE_REQUANT", 1) != 0,
        ReadRuntimeInt("TFLITE_RVV_REQUANT_NEGATIVE_SHIFT", 0) != 0,
        ReadRuntimeInt("TFLITE_RVV_UINT8_CENTER_INPUT", 0) != 0,
        ReadRuntimeInt("TFLITE_RVV_POINTWISE_F32_PANEL_PACK",
                       VectorLengthBytes() == 16 ? 1 : 0) != 0,
        ReadRuntimeInt("TFLITE_RVV_POINTWISE_F32_PANEL_PARTIAL", 0) != 0,
        ReadRuntimeInt("TFLITE_RVV_POINTWISE_QUANT_PANEL_PACK",
                       VectorLengthBytes() == 16 ? 1 : 0) != 0,
        ReadRuntimeInt("TFLITE_RVV_DEPTHWISE_SLIDING_X",
                       VectorLengthBytes() == 16 ? 1 : 0) != 0,
        pointwise_tile,
        pointwise_k_unroll,
        pointwise_k_block,
        prefetch_distance,
    };
  }();
  return config;
}

// An inline equivalent of LiteRT's noinline scalar helper. Keeping this exact
// implementation next to the RVV kernels removes one function call per output
// element while preserving both supported LiteRT rounding modes. It remains
// available to the standalone requant validator as well.
inline int32_t MultiplyByQuantizedMultiplierExact(int32_t x,
                                                  int32_t quantized_multiplier,
                                                  int shift) {
#if TFLITE_SINGLE_ROUNDING
  const int64_t total_shift = 31 - shift;
  const int64_t round = static_cast<int64_t>(1) << (total_shift - 1);
  const int64_t result =
      (x * static_cast<int64_t>(quantized_multiplier) + round) >> total_shift;
  return static_cast<int32_t>(result);
#else
  const int left_shift = shift > 0 ? shift : 0;
  const int right_shift = shift > 0 ? 0 : -shift;
  const int32_t shifted_x = x * (1 << left_shift);
  const bool overflow = shifted_x == quantized_multiplier &&
                        shifted_x == std::numeric_limits<int32_t>::min();
  const int64_t product = static_cast<int64_t>(shifted_x) *
                          static_cast<int64_t>(quantized_multiplier);
  const int64_t nudge = product >= 0 ? (static_cast<int64_t>(1) << 30)
                                     : (1 - (static_cast<int64_t>(1) << 30));
  int32_t value = overflow
                      ? std::numeric_limits<int32_t>::max()
                      : static_cast<int32_t>((product + nudge) /
                                             (static_cast<int64_t>(1) << 31));
  const int32_t mask =
      static_cast<int32_t>((static_cast<int64_t>(1) << right_shift) - 1);
  const int32_t remainder = value & mask;
  const int32_t threshold = (mask >> 1) + (value < 0 ? 1 : 0);
  return (value >> right_shift) + (remainder > threshold ? 1 : 0);
#endif
}

#if defined(__riscv_vector) && !TFLITE_SINGLE_ROUNDING
inline unsigned long SetRvvRoundToNearestUp() {
  unsigned long previous_rounding_mode;
  const unsigned long round_to_nearest_up = 0;
  asm volatile("csrrw %0, vxrm, %1"
               : "=r"(previous_rounding_mode)
               : "r"(round_to_nearest_up));
  return previous_rounding_mode;
}

inline void RestoreRvvRoundingMode(unsigned long rounding_mode) {
  asm volatile("csrw vxrm, %0" : : "r"(rounding_mode));
}

inline vint32m4_t MultiplyByQuantizedMultiplierExactRvv(
    vint32m4_t values, int32_t quantized_multiplier, int shift, size_t vl) {
  if (shift > 0) {
    values = __riscv_vsll_vx_i32m4(values, shift, vl);
  }
  values = __riscv_vsmul_vx_i32m4(values, quantized_multiplier, vl);
  if (shift < 0) {
    const int right_shift = -shift;
#if TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS
    // RNU increments a discarded value exactly at half.  Gemmlowp instead
    // rounds negative ties away from zero.  Saturating-subtracting one from
    // every negative lane before vssra changes only that tie decision:
    //   rem == 0: subtraction wraps the residue to D-1 and the RNU increment
    //             restores the original quotient;
    //   rem > 0:  (rem - 1) >= D/2 iff rem > D/2.
    // Saturation keeps INT32_MIN unchanged; it is divisible by every power of
    // two shift used here.  This is byte-exact with the remainder correction
    // below while removing its LMUL4 temporary vector.
    const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
    values = __riscv_vssub_vx_i32m4_m(negative, values, 1, vl);
    values = __riscv_vssra_vx_i32m4(values, right_shift, vl);
#else
    const int32_t remainder_mask =
        static_cast<int32_t>((static_cast<uint64_t>(1) << right_shift) - 1);
    const int32_t halfway =
        static_cast<int32_t>(static_cast<uint32_t>(1) << (right_shift - 1));
    const vint32m4_t remainder =
        __riscv_vand_vx_i32m4(values, remainder_mask, vl);
    const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
    const vbool8_t exact_half =
        __riscv_vmseq_vx_i32m4_b8(remainder, halfway, vl);
    const vbool8_t correct = __riscv_vmand_mm_b8(negative, exact_half, vl);
    values = __riscv_vssra_vx_i32m4(values, right_shift, vl);
    values = __riscv_vsub_vx_i32m4_m(correct, values, 1, vl);
#endif
  }
  return values;
}

// All convolution multipliers in the six contest models have strictly
// negative shifts.  Keeping that invariant explicit removes the unused left
// shift path and lets the compiler destroy the accumulator earlier, reducing
// LMUL=4 register pressure in the fused four-pixel pointwise kernel.
inline vint32m4_t MultiplyByQuantizedMultiplierNegativeShiftExactRvv(
    vint32m4_t values, int32_t quantized_multiplier, int right_shift,
    size_t vl) {
  values = __riscv_vsmul_vx_i32m4(values, quantized_multiplier, vl);
#if TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS
  const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
  values = __riscv_vssub_vx_i32m4_m(negative, values, 1, vl);
  return __riscv_vssra_vx_i32m4(values, right_shift, vl);
#else
  const int32_t remainder_mask = static_cast<int32_t>(
      (static_cast<uint64_t>(1) << right_shift) - 1);
  const int32_t halfway = static_cast<int32_t>(
      static_cast<uint32_t>(1) << (right_shift - 1));
  const vint32m4_t remainder =
      __riscv_vand_vx_i32m4(values, remainder_mask, vl);
  const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
  const vbool8_t exact_half =
      __riscv_vmseq_vx_i32m4_b8(remainder, halfway, vl);
  const vbool8_t correct = __riscv_vmand_mm_b8(negative, exact_half, vl);
  values = __riscv_vssra_vx_i32m4(values, right_shift, vl);
  return __riscv_vsub_vx_i32m4_m(correct, values, 1, vl);
#endif
}

// Requantize an accumulator vector already resident in registers.  The
// pointwise kernels use these overloads to avoid an int32 scratch store/load
// round trip between MAC and output quantization.
inline void RequantizeUInt8ExactRvv(
    vint32m4_t values, int32_t quantized_multiplier, int shift,
    int32_t output_offset, int32_t activation_min, int32_t activation_max,
    uint8_t* output, size_t vl) {
  values = MultiplyByQuantizedMultiplierExactRvv(
      values, quantized_multiplier, shift, vl);
  values = __riscv_vadd_vx_i32m4(values, output_offset, vl);
  values = __riscv_vmax_vx_i32m4(values, activation_min, vl);
  values = __riscv_vmin_vx_i32m4(values, activation_max, vl);
  const vuint32m4_t unsigned_values =
      __riscv_vreinterpret_v_i32m4_u32m4(values);
  const vuint16m2_t half = __riscv_vnclipu_wx_u16m2(unsigned_values, 0, vl);
  const vuint8m1_t narrow = __riscv_vnclipu_wx_u8m1(half, 0, vl);
  __riscv_vse8_v_u8m1(output, narrow, vl);
}

inline void RequantizeUInt8NegativeShiftExactRvv(
    vint32m4_t values, int32_t quantized_multiplier, int right_shift,
    int32_t output_offset, int32_t activation_min, int32_t activation_max,
    uint8_t* output, size_t vl) {
  values = MultiplyByQuantizedMultiplierNegativeShiftExactRvv(
      values, quantized_multiplier, right_shift, vl);
  values = __riscv_vadd_vx_i32m4(values, output_offset, vl);
  values = __riscv_vmax_vx_i32m4(values, activation_min, vl);
  values = __riscv_vmin_vx_i32m4(values, activation_max, vl);
  const vuint32m4_t unsigned_values =
      __riscv_vreinterpret_v_i32m4_u32m4(values);
  const vuint16m2_t half = __riscv_vnclipu_wx_u16m2(unsigned_values, 0, vl);
  const vuint8m1_t narrow = __riscv_vnclipu_wx_u8m1(half, 0, vl);
  __riscv_vse8_v_u8m1(output, narrow, vl);
}

inline void RequantizeInt8ExactRvv(
    vint32m4_t values, int32_t quantized_multiplier, int shift,
    int32_t output_offset, int32_t activation_min, int32_t activation_max,
    int8_t* output, size_t vl) {
  values = MultiplyByQuantizedMultiplierExactRvv(
      values, quantized_multiplier, shift, vl);
  values = __riscv_vadd_vx_i32m4(values, output_offset, vl);
  values = __riscv_vmax_vx_i32m4(values, activation_min, vl);
  values = __riscv_vmin_vx_i32m4(values, activation_max, vl);
  const vint16m2_t half = __riscv_vnclip_wx_i16m2(values, 0, vl);
  const vint8m1_t narrow = __riscv_vnclip_wx_i8m1(half, 0, vl);
  __riscv_vse8_v_i8m1(output, narrow, vl);
}

// Exact int8-to-int8 requantization for QUANTIZE. Loading at SEW=8 with
// LMUL=1 and widening twice produces the LMUL=4 accumulator shape consumed by
// the same exact fixed-point helper used by the convolution kernels.
inline void RequantizeInt8ToInt8ExactRvv(
    const int8_t* input, size_t size, int32_t input_offset,
    int32_t quantized_multiplier, int shift, int32_t output_offset,
    int8_t* output) {
  const unsigned long previous_rounding_mode = SetRvvRoundToNearestUp();
  size_t offset = 0;
  while (offset < size) {
    const size_t vl = __riscv_vsetvl_e8m1(size - offset);
    const vint8m1_t bytes = __riscv_vle8_v_i8m1(input + offset, vl);
    const vint16m2_t half = __riscv_vsext_vf2_i16m2(bytes, vl);
    vint32m4_t values = __riscv_vsext_vf2_i32m4(half, vl);
    values = __riscv_vadd_vx_i32m4(values, input_offset, vl);
    RequantizeInt8ExactRvv(values, quantized_multiplier, shift, output_offset,
                           std::numeric_limits<int8_t>::min(),
                           std::numeric_limits<int8_t>::max(), output + offset,
                           vl);
    offset += vl;
  }
  RestoreRvvRoundingMode(previous_rounding_mode);
}

inline void RequantizeUInt8ToInt8ExactRvv(
    const uint8_t* input, size_t size, int32_t input_offset,
    int32_t quantized_multiplier, int shift, int32_t output_offset,
    int8_t* output) {
  const unsigned long previous_rounding_mode = SetRvvRoundToNearestUp();
  size_t offset = 0;
  while (offset < size) {
    const size_t vl = __riscv_vsetvl_e8m1(size - offset);
    const vuint8m1_t bytes = __riscv_vle8_v_u8m1(input + offset, vl);
    const vuint16m2_t half = __riscv_vzext_vf2_u16m2(bytes, vl);
    const vuint32m4_t wide = __riscv_vzext_vf2_u32m4(half, vl);
    vint32m4_t values = __riscv_vreinterpret_v_u32m4_i32m4(wide);
    values = __riscv_vadd_vx_i32m4(values, input_offset, vl);
    RequantizeInt8ExactRvv(values, quantized_multiplier, shift, output_offset,
                           std::numeric_limits<int8_t>::min(),
                           std::numeric_limits<int8_t>::max(), output + offset,
                           vl);
    offset += vl;
  }
  RestoreRvvRoundingMode(previous_rounding_mode);
}

inline void RequantizeUInt8ExactRvv(const int32_t* input, size_t size,
                                    int32_t quantized_multiplier, int shift,
                                    int32_t output_offset,
                                    int32_t activation_min,
                                    int32_t activation_max, uint8_t* output,
                                    bool manage_rounding_mode = true) {
  const unsigned long previous_rounding_mode =
      manage_rounding_mode ? SetRvvRoundToNearestUp() : 0;
  size_t offset = 0;
  while (offset < size) {
    const size_t vl = __riscv_vsetvl_e8m1(size - offset);
    vint32m4_t values = __riscv_vle32_v_i32m4(input + offset, vl);
    RequantizeUInt8ExactRvv(values, quantized_multiplier, shift, output_offset,
                            activation_min, activation_max, output + offset,
                            vl);
    offset += vl;
  }
  if (manage_rounding_mode) {
    RestoreRvvRoundingMode(previous_rounding_mode);
  }
}

inline void RequantizeInt8PerChannelExactRvv(
    vint32m4_t values, const int32_t* quantized_multipliers,
    const int* shifts, int32_t output_offset, int32_t activation_min,
    int32_t activation_max, int8_t* output, size_t vl) {
  const vint32m4_t multipliers =
      __riscv_vle32_v_i32m4(quantized_multipliers, vl);
  const vint32m4_t lane_shift = __riscv_vle32_v_i32m4(
      reinterpret_cast<const int32_t*>(shifts), vl);
  const vint32m4_t left_shift = __riscv_vmax_vx_i32m4(lane_shift, 0, vl);
  const vuint32m4_t left_shift_u =
      __riscv_vreinterpret_v_i32m4_u32m4(left_shift);
  values = __riscv_vsll_vv_i32m4(values, left_shift_u, vl);
  values = __riscv_vsmul_vv_i32m4(values, multipliers, vl);

  vint32m4_t right_shift = __riscv_vrsub_vx_i32m4(lane_shift, 0, vl);
  right_shift = __riscv_vmax_vx_i32m4(right_shift, 0, vl);
  const vuint32m4_t right_shift_u =
      __riscv_vreinterpret_v_i32m4_u32m4(right_shift);
#if TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS
  // Apply the exact pre-bias only to negative lanes that also have a real
  // right shift.  The extra shift predicate keeps this generic mixed-shift
  // helper correct when a lane's shift is zero or positive.
  const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
  const vbool8_t has_right_shift =
      __riscv_vmsgt_vx_i32m4_b8(right_shift, 0, vl);
  const vbool8_t adjust =
      __riscv_vmand_mm_b8(negative, has_right_shift, vl);
  values = __riscv_vssub_vx_i32m4_m(adjust, values, 1, vl);
  values = __riscv_vssra_vv_i32m4(values, right_shift_u, vl);
#else
  const vint32m4_t ones = __riscv_vmv_v_x_i32m4(1, vl);
  vint32m4_t remainder_mask =
      __riscv_vsll_vv_i32m4(ones, right_shift_u, vl);
  remainder_mask = __riscv_vsub_vx_i32m4(remainder_mask, 1, vl);
  const vint32m4_t remainder =
      __riscv_vand_vv_i32m4(values, remainder_mask, vl);
  vint32m4_t half_shift = __riscv_vsub_vx_i32m4(right_shift, 1, vl);
  half_shift = __riscv_vmax_vx_i32m4(half_shift, 0, vl);
  const vuint32m4_t half_shift_u =
      __riscv_vreinterpret_v_i32m4_u32m4(half_shift);
  const vint32m4_t halfway = __riscv_vsll_vv_i32m4(ones, half_shift_u, vl);
  const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
  const vbool8_t exact_half =
      __riscv_vmseq_vv_i32m4_b8(remainder, halfway, vl);
  const vbool8_t has_right_shift =
      __riscv_vmsgt_vx_i32m4_b8(right_shift, 0, vl);
  vbool8_t correct = __riscv_vmand_mm_b8(negative, exact_half, vl);
  correct = __riscv_vmand_mm_b8(correct, has_right_shift, vl);
  values = __riscv_vssra_vv_i32m4(values, right_shift_u, vl);
  values = __riscv_vsub_vx_i32m4_m(correct, values, 1, vl);
#endif
  values = __riscv_vadd_vx_i32m4(values, output_offset, vl);
#if !TFLITE_RVV_INT8_DEPTHWISE_FULL_ACTIVATION_FASTPATH
  values = __riscv_vmax_vx_i32m4(values, activation_min, vl);
  values = __riscv_vmin_vx_i32m4(values, activation_max, vl);
#endif
  const vint16m2_t half = __riscv_vnclip_wx_i16m2(values, 0, vl);
  const vint8m1_t narrow = __riscv_vnclip_wx_i8m1(half, 0, vl);
  __riscv_vse8_v_i8m1(output, narrow, vl);
}

#if TFLITE_RVV_INT8_DEPTHWISE_PREPARED_RIGHT_SHIFT
#if !TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS
#error "Prepared depthwise right shifts require exact negative pre-bias"
#endif
inline void RequantizeInt8PreparedRightShiftVectorsExactRvv(
    vint32m4_t values, vint32m4_t multipliers,
    vuint16m2_t right_shift_u16, int32_t output_offset, int8_t* output,
    size_t vl) {
  values = __riscv_vsmul_vv_i32m4(values, multipliers, vl);
  const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
  values = __riscv_vssub_vx_i32m4_m(negative, values, 1, vl);
  // RNU vnclip.wv performs the exact prepared right shift while narrowing.
  // A value saturated outside int16 cannot return to the int8 interval after
  // adding an int8-sized zero point, so moving the narrowing before the add
  // preserves the full-range result.
  vint16m2_t half =
      __riscv_vnclip_wv_i16m2(values, right_shift_u16, vl);
  half = __riscv_vsadd_vx_i16m2(
      half, static_cast<int16_t>(output_offset), vl);
  const vint8m1_t narrow = __riscv_vnclip_wx_i8m1(half, 0, vl);
  __riscv_vse8_v_i8m1(output, narrow, vl);
}

inline void RequantizeInt8PerChannelPreparedRightShiftExactRvv(
    vint32m4_t values, const int32_t* quantized_multipliers,
    const uint16_t* right_shifts, int32_t output_offset, int8_t* output,
    size_t vl) {
  const vint32m4_t multipliers =
      __riscv_vle32_v_i32m4(quantized_multipliers, vl);
  const vuint16m2_t right_shift_u16 =
      __riscv_vle16_v_u16m2(right_shifts, vl);
  RequantizeInt8PreparedRightShiftVectorsExactRvv(
      values, multipliers, right_shift_u16, output_offset, output, vl);
}
#endif

inline void RequantizeInt8PerChannelNegativeShiftExactRvv(
    vint32m4_t values, const int32_t* quantized_multipliers,
    const int* shifts, int32_t output_offset, int32_t activation_min,
    int32_t activation_max, int8_t* output, size_t vl) {
  const vint32m4_t multipliers =
      __riscv_vle32_v_i32m4(quantized_multipliers, vl);
  const vint32m4_t lane_shift = __riscv_vle32_v_i32m4(
      reinterpret_cast<const int32_t*>(shifts), vl);
  // Retain the baseline's zero-valued left-shift vector and identity shift.
  // Besides making this helper structurally equivalent to the proven generic
  // path, the explicit data move keeps an LMUL=4 accumulator away from v0
  // before the rounding masks redefine v0 in GCC's four-pixel kernel.
  const vint32m4_t left_shift =
      __riscv_vmax_vx_i32m4(lane_shift, 0, vl);
  const vuint32m4_t left_shift_u =
      __riscv_vreinterpret_v_i32m4_u32m4(left_shift);
  values = __riscv_vsll_vv_i32m4(values, left_shift_u, vl);
  values = __riscv_vsmul_vv_i32m4(values, multipliers, vl);

  vint32m4_t right_shift = __riscv_vrsub_vx_i32m4(lane_shift, 0, vl);
  right_shift = __riscv_vmax_vx_i32m4(right_shift, 0, vl);
  const vuint32m4_t right_shift_u =
      __riscv_vreinterpret_v_i32m4_u32m4(right_shift);
#if TFLITE_RVV_REQUANT_NEGATIVE_PREBIAS
  // Every lane has a strictly negative quantization shift.  Pre-biasing
  // negative values is byte-exact with the remainder/halfway correction and
  // removes four live LMUL4 temporaries from pointwise requantization.
  const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
  values = __riscv_vssub_vx_i32m4_m(negative, values, 1, vl);
  values = __riscv_vssra_vv_i32m4(values, right_shift_u, vl);
#else
  const vint32m4_t ones = __riscv_vmv_v_x_i32m4(1, vl);
  vint32m4_t remainder_mask =
      __riscv_vsll_vv_i32m4(ones, right_shift_u, vl);
  remainder_mask = __riscv_vsub_vx_i32m4(remainder_mask, 1, vl);
  const vint32m4_t remainder =
      __riscv_vand_vv_i32m4(values, remainder_mask, vl);
  vint32m4_t half_shift = __riscv_vsub_vx_i32m4(right_shift, 1, vl);
  half_shift = __riscv_vmax_vx_i32m4(half_shift, 0, vl);
  const vuint32m4_t half_shift_u =
      __riscv_vreinterpret_v_i32m4_u32m4(half_shift);
  const vint32m4_t halfway =
      __riscv_vsll_vv_i32m4(ones, half_shift_u, vl);
  const vbool8_t negative = __riscv_vmslt_vx_i32m4_b8(values, 0, vl);
  const vbool8_t exact_half =
      __riscv_vmseq_vv_i32m4_b8(remainder, halfway, vl);
  // Every lane has right_shift > 0.  The generic helper additionally computes
  // that predicate and ANDs it into this mask; omitting those two operations
  // is the only deliberate instruction-level difference in this candidate.
  const vbool8_t correct = __riscv_vmand_mm_b8(negative, exact_half, vl);
  values = __riscv_vssra_vv_i32m4(values, right_shift_u, vl);
  values = __riscv_vsub_vx_i32m4_m(correct, values, 1, vl);
#endif
  values = __riscv_vadd_vx_i32m4(values, output_offset, vl);
  values = __riscv_vmax_vx_i32m4(values, activation_min, vl);
  values = __riscv_vmin_vx_i32m4(values, activation_max, vl);
  const vint16m2_t half = __riscv_vnclip_wx_i16m2(values, 0, vl);
  const vint8m1_t narrow = __riscv_vnclip_wx_i8m1(half, 0, vl);
  __riscv_vse8_v_i8m1(output, narrow, vl);
}

inline void RequantizeInt8PerChannelExactRvv(
    const int32_t* input, int rows, int channels,
    const int32_t* quantized_multipliers, const int* shifts,
    int32_t output_offset, int32_t activation_min, int32_t activation_max,
    int8_t* output, bool manage_rounding_mode = true) {
  static_assert(sizeof(int) == sizeof(int32_t),
                "RVV requant expects 32-bit channel shifts");
  const unsigned long previous_rounding_mode =
      manage_rounding_mode ? SetRvvRoundToNearestUp() : 0;
  for (int row = 0; row < rows; ++row) {
    int channel = 0;
    while (channel < channels) {
      const size_t vl = __riscv_vsetvl_e8m1(channels - channel);
      vint32m4_t values =
          __riscv_vle32_v_i32m4(input + row * channels + channel, vl);
      RequantizeInt8PerChannelExactRvv(
          values, quantized_multipliers + channel, shifts + channel,
          output_offset, activation_min, activation_max,
          output + row * channels + channel, vl);
      channel += static_cast<int>(vl);
    }
  }
  if (manage_rounding_mode) {
    RestoreRvvRoundingMode(previous_rounding_mode);
  }
}
#endif

#if defined(__riscv_vector)
// Scalar float-to-int conversions in the kernels we mirror use std::round,
// which rounds halfway cases away from zero.  RVV's vfcvt.x.f.v takes its
// rounding from the dynamic `frm` CSR, and GCC 13 does not yet expose the
// `_rm` intrinsic overloads, so the mode is set explicitly around the
// conversion.  Adding 0.5 and truncating is *not* an equivalent substitute:
// for a float just below a half-way point the addition itself rounds up.
inline unsigned long SetFpRoundToNearestMaxMagnitude() {
  unsigned long previous_rounding_mode;
  asm volatile("fsrmi %0, 4" : "=r"(previous_rounding_mode));
  return previous_rounding_mode;
}

inline void RestoreFpRoundingMode(unsigned long rounding_mode) {
  asm volatile("fsrm %0" : : "r"(rounding_mode));
}
#endif  // defined(__riscv_vector)

}  // namespace rvv
}  // namespace optimized_ops
}  // namespace tflite

#endif  // TFLITE_KERNELS_INTERNAL_OPTIMIZED_RVV_RVV_COMMON_H_
