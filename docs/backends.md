# 多后端构建与验证

同一份源码可以生成多个相互独立的构建目录。每个 v15 主库选择一个加速器 SDK，保留 CPU 参考实现。CUDA、MACA 和 CANN 共享 C++ 头文件、C99 ABI、工作区、调度器、校准工具与测试入口。驱动、设备编译器、内核和目标架构由各自的构建目录管理。

## 构建选择

从仓库根目录执行表中的配置命令，再执行 `cmake --build <目录> --parallel 8`。表中架构以 RTX 5060 Ti、Ascend 910B2、MetaX C550 为例。

| 后端 | 配置命令 | 编译要求 |
| --- | --- | --- |
| CUDA | `cmake -S . -B build/cuda -DCMAKE_CUDA_ARCHITECTURES=120` | 默认后端，使用 CUDA Toolkit，SM 120 推荐 CUDA 13 |
| CPU | `cmake -S . -B build/cpu -DGUOMI_ENABLE_CUDA=OFF` | C++17，支持各算法的 CPU 参考子集 |
| CANN | `cmake -S . -B build/cann -DGUOMI_ENABLE_CANN=ON -DGUOMI_CANN_ARCH=dav-2201` | 先加载昇腾工具链环境，检查 `ASCEND_HOME_PATH`、`bisheng` 和 ACL |
| MACA | `cmake -S . -B build/maca -DGUOMI_ENABLE_MACA=ON -DGUOMI_MACA_PATH=/opt/maca -DGUOMI_MACA_ARCH=native` | MACA SDK、`mxcc` 与 SDK 中的 cu-bridge |
| KUDA | `cmake -S . -B build/kuda -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_KUDA=ON -DGUOMI_KUDA_ARCHITECTURES=120 -DGUOMI_KUDA_NVCC=/usr/local/cuda/bin/nvcc` | 兼容库使用离线设备编译器和 Driver API，见 [KUDA 配置](../src/backends/kuda/README.md) |

全新目录选择 CANN 或 MACA 会自动关闭 CUDA 默认值。旧构建目录中的 CMake 选项会保留，同时启用两种主库 SDK 会在配置时失败。每个后端应使用独立安装前缀，避免同名库和配置文件互相覆盖。

主库使用 `BackendSelector::primary_gpu_backend()` 获取编译时选定的加速器 ID，使用 `is_available()` 检查设备可用性。CPU 构建的兼容 ID 为 CUDA，可用性返回 false。`GUOMI_GPU_BACKEND` 可指定 `cpu` 或已编译的 `cuda`、`maca`、`cann`（别名 `ascend`）。旧接口名中的 `_cuda` 以及 C99 的 `opensmx_query_cuda_device` 沿用原有 ABI，查询当前主库的设备。使用 `opensmx_has_component` 或安装包中的 `OPENSMX_CUDA_ENABLED`、`OPENSMX_CANN_ENABLED`、`OPENSMX_MACA_ENABLED` 区分构建。

KUDA 沿用 v12 的调度器和 API。通过 `add_subdirectory` 引入工程时，可单独链接 `OpenSMX::kuda`。v12 与 v15 的 ABI 有差异，同一个可执行文件只链接其中一套。纯 KUDA 模式的主库仍为 CPU 构建，KUDA 程序用 `test_all`、`bench_all` 和 `bench_e2e`。同时选用 CUDA 和 KUDA 时，兼容程序名加 `kuda_` 前缀，只有这组程序支持运行时切换 CUDA 与 KUDA。v15 工作区、C99 接口、HMAC 与 GCM 的能力矩阵只适用于主库。

## 对齐范围与历史数据

- 基线为 main `6a709c0`。保留 v15 CUDA 设备代码、多架构编译参数与原有 NVIDIA 数据。
- CANN 来自 `98dadc5`。SM2 消息签验使用工作区。签名和公钥派生将含私钥数据的临时区放在受清理的缓冲区内。工作区在同一 ACL 上下文内按需共享 8 MiB 只读零缓冲，清理大块私密数据时优先使用设备内复制，分配或复制失败时回退到填零。SM4-GCM 主机按分片长度复用 GHASH 权重。SM9 独立接口允许每线程按完整主公钥复用经设备校验的公开预计算表，签名和加密各最多 128 KiB。显式工作区继续独立管理缓存。
- MACA 来自 `889b1f0`。SM2 消息签验与 CANN 共用工作区入口。SM4-GCM 主机合并最多需要两种长度的权重。x86-64 上的 SM9 独立接口复用 v15 的主公钥校验和公开配对代码，保留原设备回退。SM2 与 SM4-GCM 在传输前检查工作区对齐及总长度。
- KUDA 来自 `e6fa990`，保留模块加载方式、第三方来源和许可。OpenCL 仍为预留接口。

[Ascend 910B2](../benchmarks/results/v13_2_ascend910b2_report.md) 和 [MetaX C550](../benchmarks/results/v13_2_metax_c550_report.md) 的报告与配套原始数据来自 **v13.2**。

合并版 v15 与原分支 v13.2 的新对照见 [910B2 实测](../benchmarks/results/v15_0_ascend910b2_report.md) 和 [C550 实测](../benchmarks/results/v15_0_c550_report.md)。两台设备均使用原生工具链，先测原版，再测合并版。每张卡有 39 项端到端测试、96 条配对工作区记录和 5 个算子的本机校准。校准数据仅供参考，部署时应重新运行校准。

## 设备验收

以下命令适用于启用全部算法的 v15 加速器构建。按需修改第一行。运行时保持设备空闲，各项测试串行执行，避免编译等主机负载影响端到端统计。

```bash
b=build/cann
set -e
cmake --build "$b" --parallel 8
ctest --test-dir "$b" --output-on-failure
python3 tests/test_consumer_install.py --build-dir "$b"
out=$(mktemp -d "$b/results.XXXXXXXX")
"$b/bench_all" --runs 10 --json "$out/all.jsonl"
"$b/bench_e2e" --runs 10 --json "$out/e2e.jsonl"
"$b/bench_workspace" --blocks 8 --threads 4 --csv "$out/workspace.csv"
"$b/opensmx_calibrate" --out "$out/calibration.json"
```

检查设备名称、版本、每行 `verified=true`、`runs=10` 和原始样本数量。原始 v13.2 内核 JSONL 为 CANN 28 行、MACA 36 行，两个端到端文件各含 21 行批处理和 18 行单操作。比较时按设备、层次、操作、内核路径、批量及有效载荷对齐，在相同设备与工具链上交错运行旧版和新版。原始记录与看板统计的子集分别保留。KUDA v12 使用独立的文本报告格式。
