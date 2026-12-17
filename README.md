# OpenSMX (`guomi-gpu`)

**简体中文** | [English](README_EN.md)

面向 ISO/IEC 与 GB/T 国家密码标准（**SM2 / SM3 / SM4 / SM9**）的模块化 C++17 / C99 / CUDA 批量密码计算库，支持按算法独立构建与标准 CMake 安装（`find_package(OpenSMX)`、`pkg-config`）、稳定 C99 ABI（`OpenSMX::c_api`）、可复用多流 GPU 工作区（`GpuWorkspace`）、按机器校准的 CPU/GPU 动态调度器（`DynamicDispatcher`），以及常驻 CPU 参考实现（`OpenCL` / `KUDA` 预留 HAL Stub，标注 `[Planned]`）。

- **当前版本**：`v13.1`（接口健全性与代码清理更新：剥离已安装头文件中的 9 个内部基准驱动声明，实现 `49/49` C++ 运行时声明与 `54/54` C99 ABI 符号 100% 可链接审计；`DynamicDispatcher` 保存真实 `cpu_p95_us` 并区分执行路径来源 `cpu_backend`/`gpu_path` 与严格 CSV/JSON 校验；无 GPU 时 `test_stability_soak` 返回 CTest 跳过码 `77` 且 `opensmx_calibrate` 实时校准返回非零；修复 `pkg-config --libs opensmx` 直链静态库；新增正式 `bench_workspace` 复现工具与 `compare_baselines.py` 负载字节语义校验；清理 28 个未使用遗留内核、4 个冗余单算法基准包装与 2.8 MB 弃用截图；历史版本见 [`v13.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v13.0)、[`v12.5`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.5)、[`v12.4`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.4) 至 [`v12.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.0)） · **开源许可**：[MIT License](LICENSE.txt)（[`LICENSE`](LICENSE)）
- **已验证工具链**：
  - `sm_120`（RTX 5060 Ti, 16 GB）：**CUDA 13.2.78** + GCC 13.3 + CMake ≥ 3.18
  - `sm_89`（RTX 4090, 24 GB）：**CUDA 12.9.86** + CMake ≥ 3.18 *（注：CUDA 12.9.86 的 `ptxas` 编译 `sm9_api_cuda.cu` 的 `sm_120` 目标时会触发段错误，因此默认 CMake 在 CUDA `< 13.0` 时选择 `80;86;89;90`，在 CUDA `>= 13.0` 时选择 `80;86;89;90;100;120`，显式传入 `-DCMAKE_CUDA_ARCHITECTURES` 时始终尊重用户配置。）*
  - 纯 CPU 构建（`-DGUOMI_ENABLE_CUDA=OFF`）：无需 CUDA Toolkit 即可编译链接并通过 CTest `cpu_smoke`、`v13_engineering`（检测到 Python 3 时同时运行 `baseline_comparator_controls`）。
- **模块化构建与工程验证（`v13.1`）**：
  - **按需编译与 100% 头文件可链接**：仅启用 SM3（`-DGUOMI_ENABLE_SM3=ON -DGUOMI_ENABLE_SM2=OFF -DGUOMI_ENABLE_SM4=OFF -DGUOMI_ENABLE_SM9=OFF`）时，`libopensmx_core.a` + `libopensmx_sm3.a` 合计约 **`401 KiB`**，经 `nm` 审计零 SM2/SM4/SM9 与基准驱动符号；[`tests/test_consumer_install.py`](tests/test_consumer_install.py) 逐一核验已安装 `sm2.h`/`sm3.h`/`sm4.h`/`sm9.h` 全部 **`49/49`** 个非内联声明可从安装前缀无错链接，以及 `libopensmx_c.so` 精确导出全部 **`54/54`** 个 `opensmx_*` 符号且零 C++ 符号泄漏。
  - **可复用多流工作区与持久化缓存（正式 `bench_workspace` 8 区块交替配对实测，逐轮全量输出校验）**：`GpuWorkspace`（每实例独立非阻塞 `cudaStream_t` + 256B 对齐显存/锁页内存池 + SM9 主公钥表缓存，永不调用全局 `cudaDeviceSynchronize()`）在 RTX 5060 Ti 上实测：SM3（`N=1024 × 1 KiB`）单流 **`1.49×`**（`198.3 -> 133.7 µs/batch`）、4 流并发 **`3.76×`**（`6.13M -> 23.26M op/s`，注：多流 SM3 受宿主机内存/PCIe 拓扑影响，不同平台收益存在差异）；SM9-IBS 验签（`N=64`）单流 **`2.11×`**（`14.60 -> 6.94 ms/batch`）、4 流并发 **`8.44×`**（`4,385 -> 37,024 op/s`，在多平台均稳定复现主公钥表缓存收益）。
  - **长期多流稳定性与自动化验证**：CUDA 完整构建向 CTest 注册 `cpu_smoke`、`v13_engineering`（含 70 µs P95 预算与执行路径隔离回归、畸形 CSV/JSON 与跨机元数据负对照）、`compliance_all`（`37` 项标准检查）、`v13_stability_soak`（4 流并发循环执行 SM3+SM4+SM2+SM9 并逐轮校验，稳态工作区池新增分配 `0` 次、采样可用显存净下降 `0 bytes`、含 16 轮工作区创建/销毁压力检验；无 GPU 时返回退出码 `77` 记为 `Skipped`）、`integration_demo` 与 `baseline_comparator_controls`（41 项对照，含 T1 负载字节数语义检查）；开启可选依赖后新增 `gmssl_interop`（[GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) `20` 项互操作检查）与 `openssl_diff`（OpenSSL 3.x 独立跨库差分测试）。
- **主机端到端 Tier-3 实测（RTX 5060 Ti, `v12.4`，3 独立进程中位数）**：SM2 64B 原文批量签名 **`6.85M op/s`**（区间 `6.81M–6.92M`，`N=4,096`，中位批时延 `0.60 ms`，单条 `N=1` 为 `296.1 µs`）、验签 **`4.57M op/s`**，完整填充 1 KiB SM3 达 **`106.34 Gb/s`**（区间 `104.92–108.07 Gb/s`，`N=65,536`）；同主机 1 KiB SM3 配对实验中，相对 8 性能核 OpenSSL 3 的首次中位交叉区间为 **`N=256–512`**，峰值 **`4.12×`**（`N=16,384`）。
- **12-GPU 历史矩阵与离线看板**：归档自 `v12.0` 的 12 款 NVIDIA GPU 实测矩阵（`sm_86`、`sm_89`、`sm_100`、`sm_120`，360 行 = `204` 行 Tier-1 + `156` 行 Tier-2）· **[在线交互看板](https://lcy1317.github.io/guomi-gpu/)** · [明细 CSV](benchmarks/results/guomi_v12_gpu_matrix.csv)。

---

## 1. 快速开始

```bash
# 1. GPU 编译（已验证组合：RTX 5060 Ti / sm_120 + CUDA 13.2.78）
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc
cmake --build build -j$(nproc)

#    （Ada sm_89 + CUDA 12.9.86 请传 -DCMAKE_CUDA_ARCHITECTURES=89；
#      不传时默认按 CUDA 版本选择 80;86;89;90 或 80;86;89;90;100;120）

# 2. 运行 CTest 自动化验证
ctest --test-dir build --output-on-failure

# 3. 性能基准与结构化 JSONL 日志输出（每次在独立目录归档，避免重复运行时冷启动追加叠加；写盘或路径错误返回非零）
OUT_DIR=$(mktemp -d ./opensmx-run.XXXXXXXX)
./build/bench_all --runs 10 --json "$OUT_DIR/bench_all.jsonl"
#    三独立进程 Tier-3 稳态归档（90 行 = 3 × 30）与 3×7 独立进程冷启动归档（21 行）：
for p in 1 2 3; do
  ./build/bench_e2e --runs 10 --json "$OUT_DIR/e2e_p${p}.jsonl"
  cat "$OUT_DIR/e2e_p${p}.jsonl" >> "$OUT_DIR/bench_e2e.jsonl"
  for op in sm3 sm4_ctr sm4_ecb sm2_keygen sm9_ibs_keygen sm9_ibe_keygen sm9_ka_keygen; do
    ./build/bench_e2e --cold "$op" --json "$OUT_DIR/cold.jsonl"
  done
done
python3 - "$OUT_DIR" <<'PY'
import collections, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for name, rows_n, pids_n in [("bench_all", 32, 1), ("bench_e2e", 90, 3), ("cold", 21, 21)]:
    rows = [json.loads(l) for l in (root / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    counts = collections.Counter((r["tier"], r["operation"]) for r in rows)
    assert len(rows) == rows_n and len({r["pid"] for r in rows}) == pids_n
    assert set(counts.values()) == {1 if rows_n == 32 else 3} and all(r["verified"] is True for r in rows)
    print(name, rows_n, pids_n, "PASS")
PY
python3 scripts/compare_baselines.py --jsonl "$OUT_DIR/bench_all.jsonl" --gpu-short "RTX 5060 Ti"

# 4. 纯 CPU 参考辅助构建（无 CUDA 依赖）
cmake -B build_cpu -DGUOMI_ENABLE_CUDA=OFF
cmake --build build_cpu -j$(nproc)
ctest --test-dir build_cpu --output-on-failure

# 5. （可选）GmSSL 3.x 互操作、OpenSSL 3 差分测试与三进程配对 CPU-vs-GPU 交叉基准
#    注：若环境中激活了含旧版 OpenSSL 1.1.x 的 Conda，请在干净系统 PATH 与全新构建目录中配置：
#    env -i PATH=/usr/bin:/bin:/usr/local/cuda-13.2/bin HOME="$HOME" \
cmake -B build_ext -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DGUOMI_GMSSL_DIR=/path/to/GmSSL \
      -DGUOMI_BUILD_CROSSOVER_BENCH=ON -DGUOMI_BUILD_OPENSSL_DIFF=ON
cmake --build build_ext -j$(nproc)
ctest --test-dir build_ext --output-on-failure

#    三进程配对 SM3 交叉实验（共 1,287 行；请按本机 P 核拓扑设置 OMP_PLACES，避免对整进程 taskset 抢占 CUDA 线程）
export OMP_PROC_BIND=close OMP_PLACES="{0},{1},{2},{3},{4},{5},{6},{7}" OMP_WAIT_POLICY=ACTIVE
./build_ext/bench_crossover --mode paired_sm3 --threads 8 --proc 1 --reps 11 --csv paired_sm3.csv
for p in 2 3; do
  ./build_ext/bench_crossover --mode paired_sm3 --threads 8 --proc "$p" --reps 11 \
    --csv paired_sm3.csv --append --no-header
done
python3 scripts/verify_paired_csv.py paired_sm3.csv

#    SM2 / SM9-IBS 批量延迟扫描（含逐次原始耗时导出与每轮计时外校验）
./build_ext/bench_crossover --mode batch_sweep --reps 31 \
  --csv batch_sweep.csv --raw-csv batch_sweep_raw.csv

# 6. 模块化裁剪、标准安装、find_package(OpenSMX)、pkg-config 与独立消费者测试（v13.1）
#    6a. 仅构建并安装 SM3 组件（不编译 SM2/SM4/SM9 及基准驱动）
cmake -B build_sm3 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/tmp/opensmx_sm3 \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DGUOMI_ENABLE_SM3=ON -DGUOMI_ENABLE_SM2=OFF -DGUOMI_ENABLE_SM4=OFF -DGUOMI_ENABLE_SM9=OFF \
      -DGUOMI_BUILD_TESTS=OFF -DGUOMI_BUILD_BENCHMARKS=OFF -DGUOMI_BUILD_EXAMPLES=OFF
cmake --build build_sm3 -j$(nproc) && cmake --install build_sm3

#    6b. 安装完整库与稳定 C99 ABI（含 OpenSMXConfig.cmake、opensmx.pc、opensmx-c.pc）
cmake --install build --prefix /tmp/opensmx_prefix
#    支持 pkg-config 直接编译链接（C++17 静态库与纯 C99 动态库均无需 --static）：
#      PKG_CONFIG_PATH=/tmp/opensmx_prefix/lib/pkgconfig c++ -std=c++17 app.cpp $(pkg-config --cflags --libs opensmx)
#      PKG_CONFIG_PATH=/tmp/opensmx_prefix/lib/pkgconfig cc  -std=c99   app.c   $(pkg-config --cflags --libs opensmx-c)

#    6c. 运行端到端库外消费者验证（49/49 头文件链接 + 54/54 C99 ABI + SM3-only 符号审计 + pkg-config）
#        自动从 build/CMakeCache.txt 继承 nvcc，亦可显式传 --cuda-compiler /path/to/nvcc
python3 tests/test_consumer_install.py --cuda-arch 120 --build-dir build

#    6d. 本机 CPU/GPU 交叉校准、配对工作区对照与多流稳定性长测
./build/opensmx_calibrate --reps 7 --budget-us 1000 --out opensmx_profile.json
./build/bench_workspace --blocks 8 --csv workspace_paired.csv
./build/test_stability_soak --seconds 15 --streams 4
```

### 1.1 模块化组件与外部集成（`v13.1`）

外部工程可通过 `find_package(OpenSMX 13.0 REQUIRED COMPONENTS ...)` 或 `pkg-config` 按需链接，无需拉入未使用的密码算法或基准驱动：

| CMake Target | 产物 | 包含能力 |
| :--- | :--- | :--- |
| `OpenSMX::core` | `libopensmx_core.a` | HAL、后端探测、`Status`/`VerifyCode`、`GpuWorkspace`、`DynamicDispatcher` 核心（零算法依赖） |
| `OpenSMX::sm3` | `libopensmx_sm3.a` | SM3 CPU 参考、生产 CUDA API（同步/异步）、SM3 动态调度与本机校准 |
| `OpenSMX::sm4` | `libopensmx_sm4.a` | SM4-CTR/ECB CPU 参考、生产 CUDA API（同步/异步）、SM4 动态调度与本机校准 |
| `OpenSMX::sm2` | `libopensmx_sm2.a` | SM2 密钥/签验（同步/异步）、DER-to-bitmap 批量验签（`Valid=1` / `InvalidSig=0` / `InvalidDer=2`）、$Z_A$ 与 DER 编解码（依赖 `OpenSMX::sm3`） |
| `OpenSMX::sm9` | `libopensmx_sm9.a` | SM9 `H1` / IBS / IBE-KEM / KA 生产 CUDA API、`GpuWorkspace` 主公钥（`P_pub_s`/`P_pub_e`）持久化表缓存 |
| `OpenSMX::c_api` | `libopensmx_c.so` *(SOVERSION 1)* | 稳定 C99 ABI（[`include/guomi_gpu/opensmx_c.h`](include/guomi_gpu/opensmx_c.h)），仅导出 `opensmx_*` 符号，支持纯 C99/Rust/Go/Python FFI，配套 `opensmx-c.pc` |
| `OpenSMX::opensmx` | INTERFACE 聚合目标 | 聚合所有已启用的 C++ 组件（并保留 `guomi_gpu` 兼容目标） |

---

## 2. 性能实测与测量口径

所有基准严格区分为三层口径：
- **Tier 1（`bench_all`）**：显存驻留纯内核吞吐（不含 PCIe 传输；预计算表在计时外构建并单独报告表体积与构建耗时）。
- **Tier 2（`bench_all`）**：显存驻留完整标准流程（含 SM3 填充及 SM9 完整 `H1/H2/KDF`；明确区分公钥点缓存与计时内从零计算 `Full H1+P/QB`）。
- **Tier 3（`bench_e2e`、`bench_crossover`）**：主机到主机公开 C++17 API 端到端调用（含 PCIe H2D/D2H、同步及所需 OS CSPRNG）。公开 API **不在调用间常驻多 GB 基准表**（SM2 使用 15.94 KiB 编译期 comb 表；SM9 在调用内按操作动态启用瞬态小表并在返回前释放：IBS 签名在 `n >= 16` 启用 GT 表，IBS 验签在 `n >= 16` 启用 GT 表并在 `n >= 32` 另启用 P2 表，IBE 封装在 `n >= 16` 启用 GT 表并在 `n >= 32` 另启用 P1 表）。所有 `bench_all` / `bench_e2e` 计时输出均在缓冲区复写与 JSONL 写盘**之前**直接校验（含 SM2 全部点乘与 SM9 全部 7 项 Tier-1 原语的抽样 GPU 参考内核核对），并如实记录 `verified`、`verify_method`、`n_checked`、`n_attempted`、`n_roundtrip_checked`、`runs`、`checked_runs`、`tamper_checked` 与 `includes_csprng`（`bench_e2e` 每进程校验最后一次留存批 `checked_runs=1`，`bench_crossover` 逐次校验每次计时调用）。

### 2.1 RTX 5060 Ti Tier 3：主机端到端公开 API（`v12.4`，3 独立进程中位数，每进程 10 轮稳态 `steady_clock`）

原始逐进程与逐轮 JSONL 归档于 [`benchmarks/results/v12_4_bench_e2e_5060ti.jsonl`](benchmarks/results/v12_4_bench_e2e_5060ti.jsonl)（90 行 = 3 进程 × 30 项）。下表吞吐与单条摊销基于各进程批均值，单条列为独立 `N=1` 工作负载进程中位数；单进程 10 轮下最近秩 p95 即样本最大值。

| 端到端任务（公开 API） | 批量规模 ($N$) | 中位 / p95 (ms) | 单条摊销 (µs) | 单条 $N=1$ (µs) | 3 进程中位吞吐（区间） | CV |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **SM3 完整消息含填充** (`hash_messages_batch_cuda`) | `65,536 × 1 KiB` | `4.96 / 5.48` | `0.077` | `80.1` | **106.34 Gb/s** *(104.92–108.07)* | `4.67%` |
| **SM4-CTR128 流式** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M 块) | `9.70 / 10.19` | `0.0023` | `53.7` *(1 KiB)* | **55.06 Gb/s** *(54.26–55.84)* | `1.82%` |
| **SM4-ECB 标准** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M 块) | `9.63 / 9.95` | `0.0023` | `53.5` *(1 KiB)* | **55.59 Gb/s** *(54.83–55.59)* | `1.10%` |
| **SM2 原文签名 64B（Raw）** (`sign_messages_batch_cuda`) | `4,096 × 64 B` | `0.60 / 0.61` | `0.146` | `296.1` | **6.85M op/s** *(6.81M–6.92M)* | `0.92%` |
| **SM2 原文验签 64B（Raw）** (`verify_messages_batch_cuda`) | `4,096 × 64 B` | `0.90 / 0.93` | `0.219` | `757.6` | **4.57M op/s** *(4.57M–4.57M)* | `1.46%` |
| **SM2 原文签名 + DER** | `4,096 × 64 B` | `0.71 / 0.72` | `0.173` | `295.0` | **5.78M op/s** *(5.77M–5.80M)* | `0.66%` |
| **SM2 DER + 原文验签** | `4,096 × 64 B` | `0.93 / 0.95` | `0.228` | `747.7` | **4.38M op/s** *(4.37M–4.40M)* | `0.66%` |
| **SM9-IBS KeyGen** | `1,024` 独立 ID | `1.16 / 1.18` | `1.134` | `693.1` | **881.6K op/s** *(879.7K–881.7K)* | `0.51%` |
| **SM9-IBS Sign** | `1,024 × 64 B` | `8.69 / 8.70` | `8.483` | `9,509.9` | **117.9K op/s** *(117.4K–118.0K)* | `0.10%` |
| **SM9-IBS Verify** *（含 $G_2$ 检）* | `1,024 × 64 B` | `14.53 / 14.59` | `14.188` | `15,418.1` | **70.5K op/s** *(70.1K–70.6K)* | `0.29%` |
| **SM9-IBE KEM Encap** | `1,024` (32B key) | `9.01 / 9.05` | `8.808` | `9,473.2` | **113.5K op/s** *(113.5K–113.6K)* | `0.16%` |
| **SM9-IBE KEM Decap** *（含 $G_2$ 检）* | `1,024` (32B key) | `5.82 / 5.84` | `5.684` | `5,916.2` | **175.9K op/s** *(175.5K–175.9K)* | `0.11%` |
| **SM9-KA MsgExch** | `1,024` 独立 ID | `1.74 / 1.74` | `1.699` | `1,237.0` | **588.6K op/s** *(587.1K–588.7K)* | `0.14%` |
| **SM9-KA SKeyGen（发起方，$G_2$ 检）** | `1,024` (32B key) | `16.97 / 17.06` | `16.520` | `17,151.4` | **60.5K op/s** *(60.2K–60.6K)* | `0.69%` |
| **SM9-KA SKeyGen（响应方，$G_2$ 检）** | `1,024` (32B key) | `16.84 / 16.95` | `16.465` | `17,414.8` | **60.7K op/s** *(60.6K–60.8K)* | `0.31%` |

- **全新进程真冷启动（3 进程中位数与区间，归档于 [`benchmarks/results/v12_4_cold_5060ti.jsonl`](benchmarks/results/v12_4_cold_5060ti.jsonl)，含 CUDA 上下文初始化，全项 PASS）**：`sm3` `92.55 ms` (`91.44–95.50`) · `sm4_ctr` `86.22 ms` (`85.76–86.34`) · `sm4_ecb` `85.66 ms` (`84.59–87.59`) · `sm2_keygen` `110.56 ms` (`108.20–116.50`) · `sm9_ibs_keygen` `132.68 ms` (`115.59–140.59`) · `sm9_ibe_keygen` `133.90 ms` (`115.16–135.00`) · `sm9_ka_keygen` `136.37 ms` (`117.24–136.40`)。
- **同主机配对 CPU-vs-GPU SM3 交叉实验（[`benchmarks/results/v12_4_paired_sm3_5060ti.csv`](benchmarks/results/v12_4_paired_sm3_5060ti.csv)，1,287 行 = 3 进程 × 13 批量 × 11 轮 × 3 方法，RTX 5060 Ti + Core Ultra 7 265K 8 性能核 0–7 `OMP_PROC_BIND=close` + `OMP_WAIT_POLICY=ACTIVE`，OpenSSL 3.0.13）**：交叉区间按 CPU/GPU 中位耗时对比判定，加速比取 33 次试验内 `CPU_us / GPU_us` 逐对比值的中位数。`N <= 256` 时 8 线程 OpenSSL 更快（`N=256` 为 `68.4 µs` vs `112.8 µs`，GPU 胜 `0/33`）；首次中位交叉区间为 **`N=256–512`**（`N=512` 为 `132.1 µs` vs `136.9 µs`，GPU 胜 `30/33`，逐对中位倍率 `1.04×`）；`N >= 1,024` 起 GPU 胜 `33/33`（`N=1,024` 为 `1.70×`），本组所测离散批量中观测到的最大逐对中位倍率为 **`4.12×`（`N=16,384`：`1.01 ms` vs `4.11 ms`，相对单线程 CPU `31.19×`）**，`N=65,536` 为 `2.82×`（相对单线程 CPU `21.91×`）。
- **批量延迟扫描与 SM9 瞬态表门槛（[`benchmarks/results/v12_4_batch_sweep_5060ti.csv`](benchmarks/results/v12_4_batch_sweep_5060ti.csv) 与逐次原始样本 [`v12_4_batch_sweep_raw_5060ti.csv`](benchmarks/results/v12_4_batch_sweep_raw_5060ti.csv)）**：SM2 64B 签名由 `N=1` 的 `294.4 µs`（p95 `300.0 µs`）至 `N=4,096` 仅增至 `582.6 µs`（p95 `595.5 µs`，摊销 `0.14 µs/条`）；SM9-IBS 签名在 `n=16` 启用瞬态 GT 表时由 `N=15` 的 `10.18 ms` 降至 `N=16` 的 `8.54 ms`（`-16.2%`），在 `N=31 -> 32` 保持平稳（`8.55 ms`）。

### 2.2 RTX 3080 (10 GB, `sm_86`, 68 SMs) 归档 Tier-1 对照（`v12.0` 矩阵）

GAPS 论文（*Cybersecurity* 2024，Table 3–4）在 **RTX 3080 (10 GB, 68 SMs)** 上评测了 SM9 原语。在 10 GB RTX 3080（总显存 `< 11,264 MiB`）上，OpenSMX 自动启用 **`G1 w=22`**（705 MiB）、**`G2 w=22`**（768 MiB），并在可用显存 `>= 6,500 MiB`（`6.35 GiB`）时启用 **`GT25`**（4.51 GiB，否则降级至 `GT22` 1.125 GiB）。下表源自归档矩阵 [`guomi_v12_gpu_matrix.csv`](benchmarks/results/guomi_v12_gpu_matrix.csv)，严格区分**同型号文献参考值**与**同卡实测开源基线**，且不对工作负载/模式不等价项（如 `SM3 Multi-Block` vs 64B 压缩、`SM4-ECB` vs CTR）计算倍率：

| Tier-1 算子（RTX 3080 实际执行路径） | 对照基线（口径） | **OpenSMX 实测（RTX 3080）** | 比值 | 延迟 (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SM9 Pairing `e(P1, P2)`** *(Coop3)* | 158,991.15 op/s *(GAPS T4, 同型号文献)* | **940,585 op/s** | **5.92×** | 222.09 | 0.340% |
| **SM9 G1 PM (GLV)** | 2,585,630.99 op/s *(GAPS T4, 同型号文献)* | **15,526,108 op/s** | **6.00×** | 26.91 | 0.098% |
| **SM9 G1 fixed PM (`w=22`, 705 MiB)** | 26,870,530.82 op/s *(GAPS T4, 同型号文献)* | **200,795,759 op/s** | **7.47×** | 11.79 | 1.468% |
| **SM9 G2 PM (GLS)** | 633,402.68 op/s *(GAPS T4, 同型号文献)* | **5,748,410 op/s** | **9.08×** | 72.68 | 0.047% |
| **SM9 G2 fixed PM (`w=22`, 768 MiB)** | 5,189,675.14 op/s *(GAPS T4, 同型号文献)* | **65,078,013 op/s** | **12.54×** | 27.82 | 3.319% |
| **SM9 GT Exp (GLS)** | 313,821.32 op/s *(GAPS T4, 同型号文献)* | **4,116,273 op/s** | **13.12×** | 50.75 | 0.347% |
| **SM9 GT fixed Exp (`GT25`, 4.51 GiB)** | 936,094.84 op/s *(GAPS T4, 同型号文献)* | **29,524,239 op/s** | **31.54×** | 30.66 | 0.516% |
| **SM2 摘要签名 (`w=24`, 5.00 GiB)** | 8,211,450.5 op/s *(gECC, 同卡实测)* | **296,674,005 op/s** | **36.13×** | 15.02 | 0.063% |
| **SM2 Fixed PMul (`w=24`)** | 8,279,557.5 op/s *(gECC, 同卡实测)* | **289,285,366 op/s** | **34.94×** | 15.41 | 0.071% |
| **SM2 Verify (`0-inv`)** | 3,081,098.4 op/s *(gECC, 同卡实测)* | **11,604,556 op/s** | **3.77×** | 48.00 | 0.722% |
| **SM2 Unknown PMul** | 4,615,493.8 op/s *(gECC, 同卡实测)* | **12,172,924 op/s** | **2.64×** | 91.52 | 0.331% |
| **SM3 64B Block (64 MiB)** | 252.01 Gbps *(firefrogliu 64B, 同卡实测)* | **2,700.51 Gbps** | **10.72×** | 0.199 | 0.566% |
| **SM3 Multi-Block (425 MiB)** | — *(1 KiB 多块与 64B 基线口径不同)* | **3,075.08 Gbps** | — | 1.159 | 0.074% |
| **SM4-CTR (0-BC 32KB)** | 1,203.32 Gbps *(caixianzhang CTR, 同卡实测)* | **1,763.24 Gbps** | **1.47×** | 0.526 | 0.107% |

> **口径说明**：（1）Tier-1 SM2 摘要签名预生成设备端摘要/nonce、使用 5.00 GiB（5,124 MiB）`w=24` 固定表并复用密钥预处理逆元，与 2.1 节主机端完整消息签名口径不同；（2）`caixianzhang/SM4-GCM` 仅测其共享内存 SM4-CTR 内核（不含 GHASH）；（3）历史 `v12.0` 第三方对照的原始构建提交号未在当时归档，建议以 2.1 节可完全复放的公开 API 与 OpenSSL 3 配对实验作为主复现路径。

### 2.3 RTX 5060 Ti Tier-1/Tier-2 复测（`v12.4`）

在 16 GB RTX 5060 Ti（`sm_120`, CUDA 13.2.78）上运行 `bench_all --runs 10 --json benchmarks/results/v12_4_bench_all_5060ti.jsonl`，实际执行 `G1-w26`（8,625 MiB / 8.42 GiB，门槛总显存 `>= 11,264 MiB`）、`G2-w26+J12`（11,795 MiB / 11.52 GiB，门槛可用显存 `>= 13,200 MiB` = `12.89 GiB`）、`GT26J`（14,237 MiB / 13.90 GiB，门槛可用显存 `>= 14,400 MiB` = `14.06 GiB`）与 `360 MiB` SM3 Multi-Block，全部 30 项共同算子与 `v12.0` 归档矩阵最大绝对偏差约 `1.17%`（其中 29/30 项在 `0.59%` 以内；如 SM2 Sign `264.5M op/s`、SM2 Verify `11.28M op/s`、SM3 Multi-Block `2,837.6 Gbps`、SM4-CTR BS32 `1,494.4 Gbps`、SM9 Pairing `1.471M op/s`、G2 fixed PM `69.16M op/s`、GT fixed Exp `33.96M op/s`）。

---

## 3. 12 款 NVIDIA GPU 归档单卡实测矩阵（`sm_86`–`sm_120`）

- **完整数据与离线看板**：**[在线交互看板](https://lcy1317.github.io/guomi-gpu/)** · [360 行明细 CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [`docs/index.html`](docs/index.html)
- **说明**：归档自 `v12.0`（共 360 行 = `204` 行 Tier-1 原语 + `156` 行 Tier-2 显存驻留方案），含 7 款裸机与 5 款云端实例。受频点、功耗墙与显存带宽差异影响，`sm_120` 各型号单 SM 吞吐存在 `1.21×–1.31×` 波动；不同宿主机/驱动的 RTX 4090 复测在显存带宽受限内核上也观测到约 9%–13% 差异（计算受限内核为 +2%–5%），请使用 `--json` 记录完整硬件与逐轮原始耗时。

| GPU 型号 | 环境 | 架构 / SMs / VRAM | SM3 Multi | SM4-CTR 最强 | SM2 摘要签名 | SM2 Verify | SM9 Pairing | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | Vast.ai (340W) | `sm_86` · 68 · 10GB | **3,075.1 Gbps** | **1,763.2 Gbps** | **296.7M** | **11.60M** | **0.94M** | **0.91M** / `0.89M` |
| **RTX 4060 Ti** | 裸机 | `sm_89` · 34 · 8GB | **2,021.6 Gbps** | **995.9 Gbps** | **150.4M** | **7.38M** | **0.96M** | **0.90M** / `0.88M` |
| **RTX 4070 SUPER** | 裸机 | `sm_89` · 56 · 12GB | **3,227.1 Gbps** | **1,665.2 Gbps** | **274.0M** | **14.34M** | **1.84M** | **1.74M** / `1.70M` |
| **RTX 4080 SUPER** | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,805.1 Gbps** | **2,424.5 Gbps** | **362.6M** | **20.40M** | **2.55M** | **2.43M** / `2.36M` |
| **RTX 4090** | 裸机 | `sm_89` · 128 · 24GB | **6,813.9 Gbps** | **3,597.9 Gbps** | **537.9M** | **29.10M** | **3.80M** | **3.62M** / `3.50M` |
| **RTX 5060** | 裸机 | `sm_120` · 30 · 8GB | **2,146.7 Gbps** | **1,231.2 Gbps** | **224.0M** | **8.99M** | **1.18M** | **1.11M** / `1.08M` |
| **RTX 5060 Ti** | 裸机 | `sm_120` · 36 · 16GB | **2,843.1 Gbps** | **1,494.5 Gbps** | **265.0M** | **11.28M** | **1.47M** | **1.40M** / `1.36M` |
| **RTX 5070** | Vast.ai (200W) | `sm_120` · 48 · 12GB | **3,755.0 Gbps** | **2,056.6 Gbps** | **379.0M** | **15.21M** | **1.97M** | **1.87M** / `1.82M` |
| **RTX 5070 Ti** | 裸机 | `sm_120` · 70 · 16GB | **5,234.5 Gbps** | **2,813.2 Gbps** | **491.0M** | **20.89M** | **2.73M** | **2.57M** / `2.49M` |
| **RTX 5080** | 裸机 | `sm_120` · 84 · 16GB | **5,764.1 Gbps** | **3,221.6 Gbps** | **523.3M** | **23.56M** | **3.05M** | **2.85M** / `2.78M` |
| **RTX 5090** | Vast.ai (600W) | `sm_120` · 170 · 32GB | **11,066.4 Gbps** | **5,734.3 Gbps** | **1,022.2M** | **43.64M** | **5.61M** | **5.44M** / `5.13M` |
| **B200** | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,222.1 Gbps** | **4,648.1 Gbps** | **751.9M** | **24.03M** | **3.45M** | **3.29M** / `3.20M` |

---

## 4. 后端能力矩阵、标准测试向量来源与安全边界

### 4.1 后端能力矩阵

| 后端 | 编译条件 | 可调用能力 | 自动化验证 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| `cuda` | `-DGUOMI_ENABLE_CUDA=ON` | 完整 SM2、SM3、SM4（`CTR128`/`CTR32`, `ECB`）、SM9（`H1`、IBS、IBE-KEM、KA）批量接口 | `test_all`（37 内部检查）、`demo_guomi`、可选 `gmssl_interop`（20 项）与 `openssl_diff` | **已实现** |
| `cpu` | 始终编译（`ON`/`OFF`） | `sm3_cpu`、`sm4_set_key_cpu`、`sm4_ecb_block_cpu`、`sm4_ctr_init`、SM2 `compute_za_cpu[_checked]`、`compute_msg_digest_cpu[_checked]`、严格 DER 编解码 | `test_cpu_smoke`、`baseline_comparator_controls` | **参考辅助** |
| `opencl` | Stub 编译 | `is_available()` 返回 `false` | `test_all` 探测 | 计划中 |
| `kuda` | `main` 为 Stub；实验分支见 `KUDA` | `main` 上 `is_available()` 返回 `false` | `test_all` 探测 | 计划中 |

### 4.2 标准测试向量溯源与接口契约

- **标准测试向量定位**：SM3 使用 **GB/T 32905-2016 附录 A** 示例 1 (`"abc"`) 与示例 2 (64B)；SM4 使用 **GB/T 32907-2016 附录 A** 示例 1 及 1,000,000 次迭代示例 2；SM2 使用 **GB/T 32918.2-2016 / GB/T 32918.5-2017**（SM2P256V1 参数与签名示例，并经 OpenSSL 3 与 GmSSL 3 互操作交叉验证）；SM9 使用 **GB/T 38635.2-2020 / GM/T 0044.5-2016 附录 A–D** 的配对 `e(P1, P2)`、`g = e(P1, P_pub_s)`、IBS、IBE-KEM 与 KA 标准向量。
- **缓冲容量与编码契约**：公开 C++17 接口采用调用者分配主机缓冲；SM2 公钥为 64 字节原始 `x||y`（无 `0x04` 前缀），SM9 $G_1$/$G_2$ 点为带 `0x04` 前缀的 65/129 字节未压缩编码；SM2 DER 签名典型长度 70–72 字节（按 X.690 去除前导零时可更短）；SM9 `klen` 范围为 `1 <= klen <= INT_MAX`（受批量内存上限约束）。`hash_messages_batch_cuda` 校验必需指针、位长上限及 `offset + length` 加法溢出，调用者须保证已分配内存覆盖所有声明跨度。
- **敏感缓冲 RAII 清理与 SM4 原子性**：标记为敏感的缓冲（主机临时标量、SM4 轮密钥及设备敏感缓冲）在 RAII 析构时执行尽力清零（best-effort cleanup）；`sm4_ctr_crypt_cuda` 独立 `Sm4CtrState` 线程安全，遇参数错误、计数溢出或 D2H 前 CUDA 失败时保持状态与输出缓冲（含原地 `in == out`）不变。
- **已知边界**：整体 GPU 公开 API **尚未**经过形式化常量时间或物理侧信道评估；SM4-GCM/CCM（RFC 8998 TLS 1.3 必需）与 SM2 密钥交换尚未实现。

---

## 5. 许可证、推荐引用与参考文献

- **开源许可**：采用标准 **[MIT License](LICENSE.txt)**（与 [`LICENSE`](LICENSE) 一致）。
- **推荐引用**：若在学术论文或评测中使用 OpenSMX（`guomi-gpu`），建议引用本仓库（`https://github.com/lcy1317/guomi-gpu`，版本 `v12.4`）。

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Q. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO 22(3), Article 84, pp. 84:1–84:27 (2025). https://doi.org/10.1145/3736176
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES 2019(3), 340–398 (2019).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation 82(281), 555–579 (2013); K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO 2003, pp. 349–365.
5. 中国国家标准：**GB/T 32905-2016**（SM3）· **GB/T 32907-2016**（SM4）· **GB/T 17964-2021**（工作模式）· **GB/T 32918.2-2016 / 32918.5-2017**（SM2 数字签名）· **GB/T 38635.2-2020 / GM/T 0044.5-2016**（SM9）。
