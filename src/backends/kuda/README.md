# KUDA 兼容后端

本目录保留 `origin/KUDA` 的 v12 调度器、CPU 参考实现、SM2/SM3/SM4/SM9 内核、测试和基准，来源提交为 `e6fa990c5f5da7e2130002bb2c1d79d3837e80da`。兼容库在自己的 `include/` 和 `src/` 内编译。应用通过 `target_link_libraries(app PRIVATE OpenSMX::kuda)` 使用 v12 头文件和调度器。v12 与主库含有同名 C++ 符号且 ABI 不同，两者需要使用独立的可执行文件。

## 纯 KUDA

以下命令在仓库根目录执行。示例选择 RTX 5060 Ti 对应的 SM 120。按实际硬件设置 `GUOMI_KUDA_ARCHITECTURES`。

```sh
cmake -S . -B build-kuda -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_KUDA=ON \
  -DGUOMI_KUDA_NVCC=/usr/local/cuda/bin/nvcc -DGUOMI_KUDA_ARCHITECTURES=120
cmake --build build-kuda --target test_all bench_all bench_e2e -j4
GUOMI_GPU_BACKEND=kuda ./build-kuda/test_all
./build-kuda/bench_all --backend kuda --algo all --runs 10
GUOMI_GPU_BACKEND=kuda ./build-kuda/bench_e2e --runs 10
```

纯 KUDA 模式仅启用 C 和 C++ 编译语言，应用无需链接 `libcudart`。默认 Linux BSP 运行时加载 `libcuda.so.1`。离线编译器和 Python 只负责生成和内嵌设备模块。可用 `cmake -S src/backends/kuda` 单独配置兼容工程，此时仍需指定 `-DGUOMI_ENABLE_CUDA=OFF` 进入纯 KUDA 模式。

## CUDA 和 KUDA 共存

```sh
cmake -S . -B build-dual -DGUOMI_ENABLE_CUDA=ON -DGUOMI_ENABLE_KUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-dual --target kuda_test_all kuda_bench_all kuda_bench_e2e -j4
GUOMI_GPU_BACKEND=kuda ./build-dual/kuda_test_all
./build-dual/kuda_bench_all --backend cuda --runs 10
./build-dual/kuda_bench_all --backend kuda --runs 10
GUOMI_GPU_BACKEND=kuda ./build-dual/kuda_bench_e2e --runs 10
```

带 `kuda_` 前缀的程序通过 v12 调度器切换 CUDA 和 KUDA。自动选择时优先 CUDA。主项目同名无前缀程序仍使用主项目自己的实现。另可在纯 KUDA 模式设置 `GUOMI_KUDA_PREFIXED_TARGETS=ON` 使用带前缀的目标名。

## 外部模块与 BSP

- `GUOMI_KUDA_EMBED_MODULES=OFF` 允许构建只含宿主代码的纯 KUDA 库。运行时用环境变量 `GUOMI_KUDA_MODULE_DIR` 指向设备模块目录。模块基名为 `guomi_sm2`、`guomi_sm3`、`guomi_sm4`、`guomi_sm9`、`guomi_sm9_api`。每个模块按 `.kfatbin`、`.fatbin`、`.cubin` 的顺序查找，外部文件优先于内嵌版本。默认内嵌构建也会生成 `build-kuda/kuda_modules/`。
- `GUOMI_KUDA_EXTERNAL_DIR` 指向含 `include/kuda.h` 和 `libkuda.a` 或 `lib/libkuda.a` 的外部 SDK。`GUOMI_KUDA_BSP_LIB` 可指定配套 BSP 静态库，也可单独替换随附核心的默认 BSP。
- 本目录的 v12 代码使用 [MIT 许可证](LICENSE)。随附的 [EwokOS libkuda](../../../third_party/kuda/UPSTREAM.md) 使用 [Apache 2.0 许可证](../../../third_party/kuda/LICENSE)。
