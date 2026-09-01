# S2602 LiteRT RVV 验证与复现说明

本文记录本分支的 RISC-V Vector 构建、专项正确性测试和模型性能测试方法。性能结果采用本分支与同源标量构建的对照。

## 提交信息

- 基线：赛事指定 LiteRT `2.1.4`
- 分支：`s2602-rvv`
- 验证提交：`12f2e306553bedca50950025171da3758d8f2acd`
- 作者：Zhuozhao Xia `<i@xiazhuozhao.com>`

## 验证环境

- 真机：MUSE Pi Pro，RISC-V 64 位，RVV 1.0，VLEN=256
- 操作系统：Bianbu Star 2.1，Linux 6.6.63，glibc 2.39
- 编译器：GNU GCC 16.1，`riscv64-unknown-linux-gnu`
- 模拟器：QEMU 8.2.9 user mode，VLEN=128/256/512
- 性能模式：4 线程，预热 3 次后连续运行 10 次；结果取两轮统计值的中位数

赛事验证平台为 A210；MUSE Pi Pro 仅为提交前真机验证环境，代码不限定该板卡。构建依赖 CMake、C++17、主机可执行的 flatc，以及源码树自带或 CMake 获取的 FlatBuffers、gemmlowp 和 GoogleTest。所有命令均以普通用户执行，不依赖 root 权限。模型文件路径应替换为本地合法取得的 `.tflite` 文件。

## 交叉构建

仓库提供 `tflite/tools/cmake/riscv64-linux-gnu.toolchain.cmake`。先在主机端准备可执行的 `flatc`，然后执行：

```sh
cmake -S tflite -B build-rvv \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=tflite/tools/cmake/riscv64-linux-gnu.toolchain.cmake \
  -DRISCV64_TOOLCHAIN_ROOT=/path/to/riscv-toolchain \
  -DTFLITE_HOST_TOOLS_DIR=/path/to/host-tools \
  -DTFLITE_RISCV_ARCH=rv64gcv \
  -DTFLITE_RISCV_ABI=lp64d \
  -DTFLITE_ENABLE_XNNPACK=OFF \
  -DTFLITE_ENABLE_RUY=OFF \
  -DTFLITE_ENABLE_GPU=OFF \
  -DTFLITE_ENABLE_BENCHMARK_MODEL=ON
cmake --build build-rvv --target tensorflow-lite benchmark_model -j
```

标量对照采用同一提交、同一编译器和相同 CMake 选项，仅将 `TFLITE_RISCV_ARCH` 改为 `rv64gc`，并为标量目标加入 `-fno-tree-vectorize`。这样避免用自动向量化污染基线。

## 安装与部署

性能验证不需要把 LiteRT 安装到系统目录。将静态库、benchmark 和模型复制到普通用户目录即可：

```sh
mkdir -p stage/lib stage/bin
cp build-rvv/libtensorflow-lite.a stage/lib/
cp build-rvv/tools/benchmark/benchmark_model stage/bin/
sha256sum stage/lib/libtensorflow-lite.a stage/bin/benchmark_model
readelf -h stage/bin/benchmark_model
readelf -A stage/bin/benchmark_model
scp -r stage /path/to/models muse-pi-pro:/path/to/validation/
```

目标机只运行 `benchmark_model` 时不需要主机端 `flatc`；`flatc` 仅是交叉构建依赖。当前动态链接产物需要目标机提供兼容版本的 glibc、`libatomic`、`libstdc++` 和 `libgcc_s`，可用 `readelf -d stage/bin/benchmark_model | grep NEEDED` 复核。部署标量与 RVV 二进制时应使用不同文件名，并同时记录二进制和模型的 SHA-256，防止 A/B 测试误用产物。

## 专项正确性测试

专项测试覆盖量化、反量化、算术、激活、归约、深度卷积、全连接、4-bit 和 argmax 等 RVV 路径。可用已构建的 `libtensorflow-lite.a` 编译：

```sh
riscv64-unknown-linux-gnu-g++ \
  -O2 -std=gnu++17 -march=rv64gcv -mabi=lp64d -pthread \
  -I. -I/path/to/gemmlowp \
  -I/path/to/googletest/include -I/path/to/googletest \
  tflite/kernels/internal/optimized/rvv_ops_test.cc \
  /path/to/googletest/src/gtest-all.cc \
  /path/to/googletest/src/gtest_main.cc \
  build-rvv/libtensorflow-lite.a -ldl -o rvv_ops_test
```

QEMU 运行方式：

```sh
for bits in 128 256 512; do
  qemu-riscv64 -cpu rv64,v=true,vlen=${bits},elen=64,vext_spec=v1.0 \
    -L /path/to/riscv/sysroot ./rvv_ops_test
done
```

| 平台 | VLEN | 结果 |
|---|---:|---:|
| QEMU | 128 | 19/19 通过 |
| QEMU | 256 | 19/19 通过 |
| QEMU | 512 | 19/19 通过 |
| MUSE Pi Pro 真机 | 256 | 19/19 通过 |

这些测试将 RVV 输出与标量参考公式逐元素比较，并覆盖不能整除 VLEN 的尾部长度。

## 模型性能复现

将两个构建目录中的 `tools/benchmark/benchmark_model` 和模型复制到同一设备，固定同一 CPU 核后分别执行：

```sh
taskset -c 4-7 ./benchmark_model \
  --graph=/path/to/model.tflite \
  --num_threads=4 --warmup_runs=3 --num_runs=10
```

MUSE Pi Pro 实测结果如下。平均延迟单位为毫秒，加速比为 `标量 / RVV`。

| 模型 | 标量平均延迟 | RVV 平均延迟 | RVV P50 | RVV P95 | 加速比 |
|---|---:|---:|---:|---:|---:|
| MobileNetV1 FP32 | 712.750 | 610.837 | 609.823 | 630.486 | 1.17x |
| MobileNetV1 UINT8 | 367.736 | 67.129 | 66.869 | 68.542 | 5.48x |
| MobileNetV2 FP32 | 471.986 | 338.218 | 334.524 | 354.485 | 1.40x |
| MobileNetV2 UINT8 | 291.210 | 48.848 | 48.635 | 49.727 | 5.96x |
| EfficientDet-Lite0 INT8 | 4296.045 | 165.909 | 164.463 | 172.258 | 25.89x |

稳定性、吞吐和资源指标如下。吞吐按 `1000 / 平均延迟` 计算，初始化与 footprint 取 `benchmark_model` 输出。

| 模型 | FPS | std (ms) | P95/avg | 初始化 (ms) | Overall footprint (MiB) |
|---|---:|---:|---:|---:|---:|
| MobileNetV1 FP32 | 1.637 | 11.762 | 1.032 | 5.252 | 42.816 |
| MobileNetV1 UINT8 | 14.897 | 0.659 | 1.021 | 4.183 | 11.750 |
| MobileNetV2 FP32 | 2.956 | 9.353 | 1.048 | 3.932 | 38.344 |
| MobileNetV2 UINT8 | 20.472 | 0.514 | 1.018 | 5.771 | 10.750 |
| EfficientDet-Lite0 INT8 | 6.027 | 2.991 | 1.038 | 15.751 | 22.021 |

每一行都使用相同模型文件、线程数、预热次数、运行次数和设备状态。`benchmark_model` 负责测量运行时延迟；算子数值正确性由上一节的专项对照测试验证。模型级 Top-1 精度验证必须使用相同的官方评测数据集：FP32 对 x86 参考的允许差异为 0.1%，INT8 为 1%；算子容差分别为相对误差 `1e-5` 和差值 1 LSB。本文不以无标签的性能输入代替模型精度数据。

模型级验收应另外记录数据集名称与版本、样本数、预处理和量化参数、模型 SHA-256、x86/ARM 参考输出以及 RVV 指标。MobileNetV1/V2 使用同一 ImageNet 验证集计算 Top-1，EfficientDet-Lite0 使用同一 COCO 验证集和相同后处理参数计算检测指标。ARM Neon 延迟对比也必须固定模型、线程数、预热/运行次数和计时边界；不同微架构的绝对延迟应单独报告，不能混入本分支同机标量/RVV加速比。

## RVV 覆盖审计口径

题面要求“已有 ARM Neon/SVE 优化的算子中，至少 90%”提供 RVV 实现。本审计以 `v2.1.4` 的 `tflite/kernels/internal/optimized` 中具有 ARM Neon 条件实现的内核族为分母，将同一算子的架构拆分文件、声明文件和 3x3 特化合并为一个族，排除 CPU 能力探测、测试文件和仅转发的兼容头。按此口径共有 14 个内核族，14 个均至少有一条显式 RVV intrinsic 路径，静态族覆盖率为 **14/14（100%）**。

| ARM 优化内核族 | RVV 对应位置 | 状态 |
|---|---|---|
| 4-bit fully connected | `optimized/4bit/rvv_fully_connected.h`、`fully_connected_4bit.h` | 已覆盖 |
| float depthwise convolution | `depthwiseconv_float.h` | 已覆盖 |
| uint8 depthwise convolution（含 3x3 特化） | `depthwiseconv_uint8.h` | 已覆盖 |
| quantized add | `integer_ops/add.h` | 已覆盖 |
| integer depthwise convolution | `integer_ops/depthwise_conv.h` | 已覆盖 |
| hybrid depthwise convolution | `integer_ops/depthwise_conv_hybrid.h` | 已覆盖 |
| lookup table | `integer_ops/lut.h` | 已覆盖 |
| quantized mean | `integer_ops/mean.h` | 已覆盖 |
| quantized multiply | `integer_ops/mul.h` | 已覆盖 |
| quantized pooling | `integer_ops/pooling.h` | 已覆盖 |
| tensor utilities | `reference/portable_tensor_utils.h`、`rvv_ops.h` | 已覆盖 |
| common optimized elementwise/reduction helpers | `optimized_ops.h`、`rvv_ops.h` | 已覆盖 |
| reduce | `reduce.h` | 已覆盖 |
| resize bilinear | `resize_bilinear.h` | 已覆盖 |

当前基线的该目录没有独立 SVE 内核族，因此分母来自 Neon 路径。排除专项测试文件后，本分支在 `tflite/kernels` 下有 20 个生产源文件或头文件包含 RVV 条件路径；专项测试包含 19 个实际执行用例和 1 个非 RVV 构建保护性跳过用例。复核命令如下：

```sh
rg -l '__riscv_vector|TFLITE_RISCV|rvv::|Rvv|RVV' \
  tflite/kernels --glob '*.{h,cc}' \
  | rg -v 'rvv_ops_test.cc' | sort
rg -n '^TEST\(' tflite/kernels/internal/optimized/rvv_ops_test.cc
```

14/14 是算子内核族覆盖率，不是所有模板实例、数据类型或形状的动态向量化比例。20 个生产文件用于定位实现，19 项测试用于验证量化/反量化、算术、激活、归约、深度卷积、全连接、4-bit、查表、resize 和 argmin/argmax 等已接入路径；文件数和测试数均不参与覆盖率计算。

## 可移植性

实现使用 RVV 1.0 intrinsic 和运行时 `vl`，不依赖 MUSE Pi Pro 或 SpacemiT 专用指令。VLEN 128、256 和 512 的一致结果验证了尾部处理与向量长度无关。性能数字受 CPU 微架构、频率和内存影响，因此只在相同环境中比较标量与 RVV。

## AI 使用说明

开发过程中使用 AI 辅助梳理热点、代码草拟、生成测试候选、交叉编译排障和整理文档。按新增代码、测试和文档工作量估算，AI 辅助占比约 90%。所有修改、QEMU/真机测试、结果复核与提交均由作者完成。
