# Copyright 2026 The LiteRT Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

set(RISCV64_TOOLCHAIN_ROOT "" CACHE PATH
    "Root of the RISC-V GNU toolchain (the bin directory is optional)")
set(RISCV64_TOOLCHAIN_PREFIX "riscv64-unknown-linux-gnu" CACHE STRING
    "GNU target prefix; use riscv64-linux-gnu for Debian/Ubuntu toolchains")
set(TFLITE_RISCV_ARCH "rv64gcv" CACHE STRING
    "RISC-V ISA passed to -march")
set(TFLITE_RISCV_ABI "lp64d" CACHE STRING
    "RISC-V ABI passed to -mabi")
set(RISCV64_SYSROOT "" CACHE PATH
    "Optional target sysroot override")

set(_riscv64_bin_hint "${RISCV64_TOOLCHAIN_ROOT}")
if(RISCV64_TOOLCHAIN_ROOT)
  if(EXISTS "${RISCV64_TOOLCHAIN_ROOT}/bin")
    set(_riscv64_bin_hint "${RISCV64_TOOLCHAIN_ROOT}/bin")
  endif()
endif()

if(NOT CMAKE_C_COMPILER)
  find_program(_riscv64_c_compiler
    NAMES "${RISCV64_TOOLCHAIN_PREFIX}-gcc"
    HINTS "${_riscv64_bin_hint}"
    REQUIRED)
  set(CMAKE_C_COMPILER "${_riscv64_c_compiler}" CACHE FILEPATH "" FORCE)
endif()
if(NOT CMAKE_CXX_COMPILER)
  find_program(_riscv64_cxx_compiler
    NAMES "${RISCV64_TOOLCHAIN_PREFIX}-g++"
    HINTS "${_riscv64_bin_hint}"
    REQUIRED)
  set(CMAKE_CXX_COMPILER "${_riscv64_cxx_compiler}" CACHE FILEPATH "" FORCE)
endif()
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES
  CMAKE_C_COMPILER
  CMAKE_CXX_COMPILER
  RISCV64_TOOLCHAIN_ROOT
  RISCV64_TOOLCHAIN_PREFIX
  TFLITE_RISCV_ARCH
  TFLITE_RISCV_ABI
  RISCV64_SYSROOT)

set(_riscv64_arch_flags
    "-march=${TFLITE_RISCV_ARCH} -mabi=${TFLITE_RISCV_ABI}")
set(CMAKE_C_FLAGS_INIT "${_riscv64_arch_flags}")
set(CMAKE_CXX_FLAGS_INIT "${_riscv64_arch_flags}")

# Programs such as flatc must run on the build host. Libraries and headers,
# however, must come from the target toolchain when it provides a sysroot.
set(_riscv64_sysroot "${RISCV64_SYSROOT}")
if(NOT _riscv64_sysroot)
  execute_process(
    COMMAND "${CMAKE_C_COMPILER}" -print-sysroot
    OUTPUT_VARIABLE _riscv64_sysroot
    OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
if(_riscv64_sysroot AND NOT _riscv64_sysroot STREQUAL "/")
  set(CMAKE_SYSROOT "${_riscv64_sysroot}")
  list(APPEND CMAKE_FIND_ROOT_PATH "${_riscv64_sysroot}")
endif()
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
