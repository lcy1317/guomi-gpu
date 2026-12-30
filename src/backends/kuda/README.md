# OpenSMX v15 的 KUDA 后端

KUDA 与 CUDA 共用主库的 SM2、SM3、SM4、SM9 设备源码、C99 / C++17 接口、调度器和 `GpuWorkspace`。构建时选择一个后端。未启用 KUDA 时，默认 CUDA 构建不编译或链接 libkuda。

## 构建与测试

在仓库根目录执行以下命令。示例使用 Linux、RTX 5060 Ti 和 CUDA Toolkit 13.2，其他 NVIDIA GPU 请修改目标架构。

```sh
cmake -S . -B build/kuda-v15 -DGUOMI_ENABLE_KUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DGUOMI_BUILD_OPENSSL_DIFF=ON
cmake --build build/kuda-v15 --parallel 6
ctest --test-dir build/kuda-v15 --output-on-failure
build/kuda-v15/bench_all --runs 10 --json build/kuda-v15/device.jsonl
build/kuda-v15/bench_e2e --runs 10 --json build/kuda-v15/e2e.jsonl
python3 tests/test_consumer_install.py --build-dir build/kuda-v15
```

默认使用可见设备 0。设置 `GUOMI_KUDA_DEVICE` 可在进程首次调用前选择另一张卡，每个进程使用一个设备。安装时为各后端指定不同前缀。应用链接 `OpenSMX::opensmx`、单算法组件或 `OpenSMX::c_api`，用 `OPENSMX_KUDA_ENABLED` 或 `opensmx_has_component("kuda")` 检查构建，用 `BackendSelector::is_available(BackendType::Kuda)` 确认设备可用。

调度器可按批量选择 CPU 参考实现。强制指定后端时，将 `force_backend` 字段设为 C++ 的 `BackendType::Kuda` 或 C 的 `OPENSMX_BACKEND_KUDA`。检查调度结果中的后端可确认实际执行路径。与 CUDA 相同，部分大批量 SM3 / SM4 主机接口可使用 CPU SIMD 协同计算。配置时传入 `-DGUOMI_ENABLE_HOST_ASSIST=OFF` 可关闭协同，设备驻留基准始终只测 GPU。

## 执行路径和迁移

- nvcc 生成内嵌的原生 cubin。仅 KUDA 构建的私有编译参数将主机调用绑定到适配层。应用本身不需要包含 `redirect.h`。
- `modules.cpp` 注册设备模块，首次调用时由随附的 [EwokOS libkuda](../../../third_party/kuda/UPSTREAM.md) 加载，使用 `kuLaunchKernel` 提交。`bridge.c` 提供 Linux NVIDIA BSP。`host.cpp` 通过 NVIDIA Driver API 管理页锁定内存、流和事件。运行需 `libcuda.so.1`，无需 `libcudart`。
- 当前 OpenSMX 适配范围为 Linux 上的 NVIDIA GPU。其他 KUDA 平台和 CPU 模拟器不在这一构建的支持范围内。
- 从旧版迁移时请使用全新构建目录，移除独立 `OpenSMX::kuda` 目标、带前缀程序、外置模块和自定义 BSP 的选项。原有 `GUOMI_KUDA_NVCC` 和 `GUOMI_KUDA_ARCHITECTURES` 仍可用，推荐使用上面的 CMake 标准参数。
- 驱动适配代码保留 [MIT 许可](LICENSE)。随附 libkuda 使用 [Apache 2.0 许可](../../../third_party/kuda/LICENSE)。
