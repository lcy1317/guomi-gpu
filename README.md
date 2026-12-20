# OpenSMX (`guomi-gpu`)

**简体中文** | [English](README_EN.md)

面向 ISO/IEC 与 GB/T 国家密码标准（**SM2 / SM3 / SM4 / SM9**）的模块化 C++17 / C99 / CUDA 批量密码计算库，支持按算法独立构建与标准 CMake 安装（`find_package(OpenSMX)`、`pkg-config`）、稳定 C99 ABI（`OpenSMX::c_api`）、可复用多流 GPU 工作区（`GpuWorkspace`）、按机器校准的 CPU/GPU 动态调度器（`DynamicDispatcher`），以及常驻 CPU 参考实现（华为昇腾 **Ascend 910B2 / CANN** 后端维护于独立 [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) 分支；沐曦曦云 **MetaX C550 / MACA** 后端维护于独立 [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) 分支；`OpenCL` / `KUDA` 在 `main` 上保留预留 HAL Stub，标注 `[Planned]`）。

- **当前版本**：`v13.2.0`（标准对齐与 AEAD/MAC 补强版本：在 `v13.1` 模块化工程底座上完整新增 **SM4-GCM 认证加密（AEAD，单流 + 多密钥批量）** 与 **SM3-HMAC（共享密钥 + 多密钥批量）** 的 CPU 参考实现、生产级 CUDA 同步/异步内核、`GpuWorkspace` 每密钥 GHASH 表缓存、`DynamicDispatcher` 动态调度、`opensmx_calibrate` 校准与向后兼容的 `SOVERSION 1` C99 ABI；`71/71` 已安装 C++ 运行时声明与 `69/69` 稳定 C99 ABI 100% 可链接审计，全 5 项新增/升级对称算子在 RTX 5060 Ti 上达到 **`95.27%–96.87%`** 第一性原理硅片屋顶线（均值 **`96.21%`**）；历史版本见 [`v13.1`](https://github.com/lcy1317/guomi-gpu/releases/tag/v13.1)、[`v13.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v13.0)、[`v12.5`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.5) 至 [`v12.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.0)） · **开源许可**：[MIT License](LICENSE.txt)（[`LICENSE`](LICENSE)）
- **已验证工具链**：
  - `sm_120`（RTX 5060 Ti, 16 GB）：**CUDA 13.2.78** + GCC 13.3 + CMake ≥ 3.18
  - `sm_89`（RTX 4090, 24 GB）：**CUDA 12.9.86** + CMake ≥ 3.18 *（注：CUDA 12.9.86 的 `ptxas` 编译 `sm9_api_cuda.cu` 的 `sm_120` 目标时会触发段错误，因此默认 CMake 在 CUDA `< 13.0` 时选择 `80;86;89;90`，在 CUDA `>= 13.0` 时选择 `80;86;89;90;100;120`，显式传入 `-DCMAKE_CUDA_ARCHITECTURES` 时始终尊重用户配置。）*
  - 纯 CPU 构建（`-DGUOMI_ENABLE_CUDA=OFF`）：无需 CUDA Toolkit 即可编译链接并通过 CTest `cpu_smoke`、`v13_engineering`（检测到 Python 3 时同时运行 `baseline_comparator_controls`）。
  - 华为昇腾 `dav-2201`（Ascend 910B2, 64 GiB HBM2e，独立 [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) 分支）：**CANN 9.0.0** + `bisheng` + GCC 12.3.1（openEuler 24.03 `aarch64`）。
  - 沐曦曦云 `xcore1002`（MetaX C550, 64 GiB HBM2e，独立 [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) 分支）：**MACA 3.10.2**（`mxcc` `-offload-arch native`）+ GCC 13.3 + Ninja（Ubuntu Linux `x86_64`）。默认 `main` 分支保持零 CANN / 零 MACA 依赖的原生 CUDA / CPU 构建。
- **模块化构建与工程验证（`v13.2`）**：
  - **按需编译与 100% 头文件可链接**：仅启用 SM3（`-DGUOMI_ENABLE_SM3=ON -DGUOMI_ENABLE_SM2=OFF -DGUOMI_ENABLE_SM4=OFF -DGUOMI_ENABLE_SM9=OFF`）时经 `nm` 审计零 SM2/SM4/SM9 与基准驱动符号（`15/15` SM3+HMAC 声明独立可链接）；[`tests/test_consumer_install.py`](tests/test_consumer_install.py) 逐一核验已安装 `sm2.h`/`sm3.h`/`sm4.h`/`sm9.h` 全部 **`71/71`** 个非内联声明可从安装前缀无错链接，以及 `libopensmx_c.so.13.2.0`（`SOVERSION 1`）精确导出全部 **`69/69`** 个 `opensmx_*` 符号且零 C++ 符号泄漏。
  - **可复用多流工作区与持久化缓存（[`benchmarks/results/v13_2_workspace_5060ti.csv`](benchmarks/results/v13_2_workspace_5060ti.csv)，`bench_workspace` 8 区块交替配对实测，逐轮全量输出校验）**：`GpuWorkspace`（每实例独立非阻塞 `cudaStream_t` + 256B 对齐显存/锁页内存池 + SM4-GCM 每密钥 76 KiB GHASH/BS32 表缓存 + SM9 主公钥表缓存，永不调用全局 `cudaDeviceSynchronize()`）在 RTX 5060 Ti 上实测：SM3（`N=1024 × 1 KiB`）单流 **`1.55×`**（`181.9 -> 117.8 µs/batch`）、4 流并发 **`3.02×`**（`7.15M -> 21.62M op/s`，注：多流 SM3 受宿主机内存/PCIe 拓扑影响，不同平台收益存在差异）；**SM4-GCM（`1 MiB` 单流 AEAD）**单流 **`1.29×`**（`900.4 -> 701.1 µs/batch`）、4 流并发 **`1.50×`**（`2,885 -> 4,315 op/s`，稳态 0 分配）；SM9-IBS 验签（`N=64`）单流 **`2.11×`**（`14.54 -> 6.91 ms/batch`）、4 流并发 **`8.47×`**（`4,401 -> 37,259 op/s`）。本机 5 算子（含 `sm3_hmac` 交叉点 `32` 条、`sm4_gcm` 交叉点 `256` 块 = `4 KiB`）校准归档于 [`benchmarks/results/v13_2_calibration_5060ti.json`](benchmarks/results/v13_2_calibration_5060ti.json)。
  - **长期多流稳定性与自动化验证**：CUDA 完整构建向 CTest 注册 `cpu_smoke`、`v13_engineering`（含 SM3-HMAC / SM4-GCM 异步工作区与密钥切换、70 µs P95 预算与执行路径隔离回归、畸形 CSV/JSON 与跨机元数据负对照）、`compliance_all`（**`41`** 项标准检查，含 RFC 8998 / Wycheproof / 边界 IV·AAD·Tag·RUP 检验）、`v13_stability_soak`（15s 4 流并发完成 `5,879` 轮 SM3+SM3-HMAC+SM4-CTR/GCM+SM2+SM9 全校验周期，`p50 10.41 ms / p99 10.80 ms`，稳态工作区池新增分配 `0` 次、采样可用显存净下降 `0 bytes`、含 16 轮创建/销毁压力检验；无 GPU 时返回退出码 `77` 记为 `Skipped`）、`integration_demo` 与 `baseline_comparator_controls`（41 项对照，含 T1/T2 负载字节数语义检查）；开启可选依赖后新增 `gmssl_interop`（[GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) **`24`** 项互操作检查，含 SM3-HMAC 与 SM4-GCM 双向互验）与 `openssl_diff`（OpenSSL 3.x 独立跨库差分测试，含 `EVP_MAC`/`EVP_sm4_gcm` 差分校验）。
- **主机端到端 Tier-3 实测（RTX 5060 Ti, `v13.2`）**：SM3 1 KiB 完整填充 **`118.43 Gb/s`**、**SM3-HMAC 共享密钥 `120.14 Gb/s`** / **多密钥 `109.91 Gb/s`**（`N=65,536 × 1 KiB`）；**SM4-GCM 单流加密 `50.58 Gb/s` / 解密 `50.17 Gb/s`**（`64 MiB`）、**SM4-GCM 多密钥批量加密 `50.01 Gb/s` / 解密 `50.48 Gb/s`**（`16,384 × 1 KiB`）；SM2 64B 原文批量签名 **`6.86M op/s`**（`v13.1` 3 进程中位 `6.88M op/s`，`N=4,096`，中位批时延 `0.60 ms`）、验签 **`4.54M op/s`**；同主机 1 KiB SM3 配对实验中，相对 8 性能核 OpenSSL 3 的首次中位交叉区间为 **`N=256–512`**（`N=512` 胜率 `33/33`），峰值 **`4.22×`**（`N=16,384`）。
- **14 加速器全量实测矩阵与双前端看板**：覆盖 12 款 NVIDIA GPU（`sm_86`、`sm_89`、`sm_100`、`sm_120`，360 行 = `204` 行 Tier-1 + `156` 行 Tier-2，**全部 12 卡均已完成 `v13.1` 统一复测**）、华为昇腾 **Ascend 910B2**（独立 `CANN` 分支，24 项 10-run 实测，仅使用 48 个 AIV 向量核、未使用 24 个 AIC 矩阵核，48 核 AIV 综合经验屋顶线 **95.49%**）及沐曦曦云 **MetaX C550**（独立 `MACA` 分支，30 项 10-run 实测，104 APs 第一性原理 24 算子综合经验屋顶线 **95.02%**，看板合计 **14 加速器 / 414 行**）· **[在线交互看板](https://lcy1317.github.io/guomi-gpu/)** · [NVIDIA 12-GPU 明细 CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [Ascend 910B2 完整报告 (`CANN` 分支)](https://github.com/lcy1317/guomi-gpu/blob/CANN/benchmarks/results/v13_1_ascend910b2_report.md) · [MetaX C550 完整报告 (`MACA` 分支)](https://github.com/lcy1317/guomi-gpu/blob/MACA/benchmarks/results/v13_1_metax_c550_report.md)。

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
#    三独立进程 Tier-3 稳态归档（117 行 = 3 × 39）与 3×7 独立进程冷启动归档（21 行）：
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
for name, rows_n, pids_n in [("bench_all", 36, 1), ("bench_e2e", 117, 3), ("cold", 21, 21)]:
    rows = [json.loads(l) for l in (root / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    counts = collections.Counter((r["tier"], r["operation"]) for r in rows)
    assert len(rows) == rows_n and len({r["pid"] for r in rows}) == pids_n
    assert set(counts.values()) == {1 if rows_n == 36 else 3} and all(r["verified"] is True for r in rows)
    print(name, rows_n, pids_n, "PASS")
PY
# 若在其他型号 GPU 上运行，请将 --gpu-short 替换为对应型号简称（如 "RTX 4090"）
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
#    支持 pkg-config 直接编译链接（先导出 PKG_CONFIG_PATH，再执行编译；C++17 静态库与纯 C99 动态库均无需 --static）：
#      export PKG_CONFIG_PATH=/tmp/opensmx_prefix/lib/pkgconfig
#      c++ -std=c++17 app.cpp $(pkg-config --cflags --libs opensmx)
#      cc  -std=c99   app.c   $(pkg-config --cflags --libs opensmx-c)

#    6c. 运行端到端库外消费者验证（71/71 头文件链接 + 69/69 C99 ABI + SM3-only 符号审计 + pkg-config）
#        自动从 build/CMakeCache.txt 继承 nvcc，亦可显式传 --cuda-compiler /path/to/nvcc
python3 tests/test_consumer_install.py --cuda-arch 120 --build-dir build

#    6d. 本机 CPU/GPU 交叉校准、配对工作区对照与多流稳定性长测
./build/opensmx_calibrate --reps 7 --budget-us 1000 --out opensmx_profile.json
./build/bench_workspace --blocks 8 --csv workspace_paired.csv
./build/test_stability_soak --seconds 15 --streams 4
```

### 1.1 模块化组件与外部集成（`v13.2`）

外部工程可通过 `find_package(OpenSMX 13.2 REQUIRED COMPONENTS ...)` 或 `pkg-config` 按需链接，无需拉入未使用的密码算法或基准驱动：

| CMake Target | 产物 | 包含能力 |
| :--- | :--- | :--- |
| `OpenSMX::core` | `libopensmx_core.a` | HAL、后端探测、`Status`/`VerifyCode`、`GpuWorkspace`（含 SM4-GCM / SM9 表缓存）、`DynamicDispatcher` 核心（零算法依赖） |
| `OpenSMX::sm3` | `libopensmx_sm3.a` | SM3 + **SM3-HMAC**（单条/共享密钥批量/多密钥批量）CPU 参考、生产 CUDA API（同步/异步）、动态调度与本机校准 |
| `OpenSMX::sm4` | `libopensmx_sm4.a` | SM4-CTR/ECB + **SM4-GCM AEAD**（单流任意 IV/AAD/Tag 与多密钥批量、RUP 安全解密）CPU 参考、生产 CUDA API（同步/异步）、动态调度与本机校准 |
| `OpenSMX::sm2` | `libopensmx_sm2.a` | SM2 密钥/签验（同步/异步）、DER-to-bitmap 批量验签（`Valid=1` / `InvalidSig=0` / `InvalidDer=2`）、$Z_A$ 与 DER 编解码（依赖 `OpenSMX::sm3`） |
| `OpenSMX::sm9` | `libopensmx_sm9.a` | SM9 `H1` / IBS / IBE-KEM / KA 生产 CUDA API、`GpuWorkspace` 主公钥（`P_pub_s`/`P_pub_e`）持久化表缓存 |
| `OpenSMX::c_api` | `libopensmx_c.so` *(SOVERSION 1)* | 稳定 C99 ABI（[`include/guomi_gpu/opensmx_c.h`](include/guomi_gpu/opensmx_c.h)，`69` 个 `opensmx_*` 符号，含 SM3-HMAC 与 SM4-GCM 同步/工作区接口），零 C++ 符号泄漏，支持纯 C99/Rust/Go/Python FFI，配套 `opensmx-c.pc` |
| `OpenSMX::opensmx` | INTERFACE 聚合目标 | 聚合所有已启用的 C++ 组件（并保留 `guomi_gpu` 兼容目标） |

---

## 2. 性能实测与测量口径

所有基准严格区分为三层口径：
- **Tier 1（`bench_all`）**：显存驻留纯内核吞吐（不含 PCIe 传输；预计算表在计时外构建并单独报告表体积与构建耗时）。
- **Tier 2（`bench_all`）**：显存驻留完整标准流程（含 SM3 填充及 SM9 完整 `H1/H2/KDF`；明确区分公钥点缓存与计时内从零计算 `Full H1+P/QB`）。
- **Tier 3（`bench_e2e`、`bench_crossover`）**：主机到主机公开 C++17 API 端到端调用（含 PCIe H2D/D2H、同步及所需 OS CSPRNG）。公开 API **不在调用间常驻多 GB 基准表**（SM2 使用 15.94 KiB 编译期 comb 表；SM9 在调用内按操作动态启用瞬态小表并在返回前释放：IBS 签名在 `n >= 16` 启用 GT 表，IBS 验签在 `n >= 16` 启用 GT 表并在 `n >= 32` 另启用 P2 表，IBE 封装在 `n >= 16` 启用 GT 表并在 `n >= 32` 另启用 P1 表）。所有 `bench_all` / `bench_e2e` 计时输出均在缓冲区复写与 JSONL 写盘**之前**直接校验（含 SM2 全部点乘与 SM9 全部 7 项 Tier-1 原语的抽样 GPU 参考内核核对），并如实记录 `verified`、`verify_method`、`n_checked`、`n_attempted`、`n_roundtrip_checked`、`runs`、`checked_runs`、`tamper_checked` 与 `includes_csprng`（`bench_e2e` 每进程校验最后一次留存批 `checked_runs=1`，`bench_crossover` 逐次校验每次计时调用）。

### 2.1 RTX 5060 Ti Tier 3：主机端到端公开 API（`v13.1`，3 独立进程中位数，每进程 10 轮稳态 `steady_clock`）

原始逐进程与逐轮 JSONL 归档于 [`benchmarks/results/v13_1_bench_e2e_5060ti.jsonl`](benchmarks/results/v13_1_bench_e2e_5060ti.jsonl)（90 行 = 3 进程 × 30 项）。下表吞吐与单条摊销基于各进程批均值，单条列为独立 `N=1` 工作负载进程中位数；单进程 10 轮下最近秩 p95 即样本最大值。

| 端到端任务（公开 API） | 批量规模 ($N$) | 中位 / p95 (ms) | 单条摊销 (µs) | 单条 $N=1$ (µs) | 3 进程中位吞吐（区间） | CV |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **SM3 完整消息含填充** (`hash_messages_batch_cuda`) | `65,536 × 1 KiB` | `4.93 / 5.48` | `0.076` | `79.8` | **107.30 Gb/s** *(106.45–109.75)* | `4.17%` |
| **SM4-CTR128 流式** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M 块) | `9.67 / 10.14` | `0.0023` | `53.6` *(1 KiB)* | **55.10 Gb/s** *(55.07–55.12)* | `1.81%` |
| **SM4-ECB 标准** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M 块) | `9.63 / 9.79` | `0.0023` | `53.4` *(1 KiB)* | **55.65 Gb/s** *(55.34–55.89)* | `0.91%` |
| **SM2 原文签名 64B（Raw）** (`sign_messages_batch_cuda`) | `4,096 × 64 B` | `0.60 / 0.61` | `0.145` | `294.0` | **6.88M op/s** *(6.86M–6.90M)* | `0.84%` |
| **SM2 原文验签 64B（Raw）** (`verify_messages_batch_cuda`) | `4,096 × 64 B` | `0.90 / 0.92` | `0.219` | `746.1` | **4.58M op/s** *(4.57M–4.58M)* | `1.07%` |
| **SM2 原文签名 + DER** | `4,096 × 64 B` | `0.72 / 0.72` | `0.174` | `294.5` | **5.75M op/s** *(5.71M–5.77M)* | `0.66%` |
| **SM2 DER + 原文验签** | `4,096 × 64 B` | `0.93 / 0.94` | `0.228` | `750.9` | **4.39M op/s** *(4.37M–4.39M)* | `0.35%` |
| **SM9-IBS KeyGen** | `1,024` 独立 ID | `1.16 / 1.18` | `1.136` | `693.0` | **880.1K op/s** *(877.8K–880.9K)* | `0.50%` |
| **SM9-IBS Sign** | `1,024 × 64 B` | `8.68 / 8.70` | `8.482` | `9,480.1` | **117.9K op/s** *(117.9K–117.9K)* | `0.09%` |
| **SM9-IBS Verify** *（含 $G_2$ 检）* | `1,024 × 64 B` | `14.51 / 14.61` | `14.182` | `15,489.6` | **70.5K op/s** *(70.5K–70.6K)* | `0.32%` |
| **SM9-IBE KEM Encap** | `1,024` (32B key) | `9.01 / 9.03` | `8.799` | `9,430.6` | **113.6K op/s** *(113.6K–113.7K)* | `0.14%` |
| **SM9-IBE KEM Decap** *（含 $G_2$ 检）* | `1,024` (32B key) | `5.82 / 5.84` | `5.685` | `5,915.8` | **175.9K op/s** *(175.6K–175.9K)* | `0.12%` |
| **SM9-KA MsgExch** | `1,024` 独立 ID | `1.74 / 1.75` | `1.701` | `1,237.2` | **587.9K op/s** *(585.7K–588.5K)* | `0.11%` |
| **SM9-KA SKeyGen（发起方，$G_2$ 检）** | `1,024` (32B key) | `17.00 / 17.12` | `16.612` | `17,141.2` | **60.2K op/s** *(60.2K–60.6K)* | `0.42%` |
| **SM9-KA SKeyGen（响应方，$G_2$ 检）** | `1,024` (32B key) | `16.87 / 16.94` | `16.469` | `17,399.2` | **60.7K op/s** *(60.6K–60.7K)* | `0.21%` |

- **全新进程真冷启动（3 进程中位数与区间，归档于 [`benchmarks/results/v13_1_cold_5060ti.jsonl`](benchmarks/results/v13_1_cold_5060ti.jsonl)，含 CUDA 上下文初始化，全项 PASS）**：`sm3` `95.34 ms` (`92.33–96.28`) · `sm4_ctr` `85.77 ms` (`84.97–86.34`) · `sm4_ecb` `85.52 ms` (`85.17–85.70`) · `sm2_keygen` `91.15 ms` (`88.96–93.73`) · `sm9_ibs_keygen` `130.98 ms` (`116.39–133.31`) · `sm9_ibe_keygen` `134.13 ms` (`133.75–135.61`) · `sm9_ka_keygen` `134.60 ms` (`119.47–136.80`)。
- **同主机配对 CPU-vs-GPU SM3 交叉实验（[`benchmarks/results/v13_1_paired_sm3_5060ti.csv`](benchmarks/results/v13_1_paired_sm3_5060ti.csv)，1,287 行 = 3 进程 × 13 批量 × 11 轮 × 3 方法，RTX 5060 Ti + Core Ultra 7 265K 8 性能核 0–7 `OMP_PROC_BIND=close` + `OMP_WAIT_POLICY=ACTIVE`，OpenSSL 3.0.13）**：交叉区间按 CPU/GPU 中位耗时对比判定，加速比取 33 次试验内 `CPU_us / GPU_us` 逐对比值的中位数。`N <= 256` 时 8 线程 OpenSSL 更快（`N=256` 为 `68.7 µs` vs `112.8 µs`，GPU 胜 `0/33`）；首次中位交叉区间为 **`N=256–512`**（`N=512` 为 `132.5 µs` vs `140.9 µs`，GPU 胜 **`33/33`**，逐对中位倍率 `1.06×`）；`N >= 512` 起 GPU 全胜 `33/33`（`N=1,024` 为 `1.72×`），本组所测离散批量中观测到的最大逐对中位倍率为 **`4.22×`（`N=16,384`：`1.02 ms` vs `4.26 ms`，相对单线程 CPU `30.67×`）**，`N=65,536` 为 `2.95×`（相对单线程 CPU `21.63×`）。
- **批量延迟扫描与 SM9 瞬态表门槛（[`benchmarks/results/v13_1_batch_sweep_5060ti.csv`](benchmarks/results/v13_1_batch_sweep_5060ti.csv) 与逐次原始样本 [`v13_1_batch_sweep_raw_5060ti.csv`](benchmarks/results/v13_1_batch_sweep_raw_5060ti.csv)）**：SM2 64B 签名由 `N=1` 的 `293.3 µs`（p95 `297.9 µs`）至 `N=4,096` 仅增至 `579.5 µs`（p95 `585.9 µs`，摊销 `0.14 µs/条`）；SM9-IBS 签名在 `n=16` 启用瞬态 GT 表时由 `N=15` 的 `10.19 ms` 降至 `N=16` 的 `8.54 ms`（`-16.2%`），在 `N=31 -> 32` 保持平稳（`8.55 ms`）。

### 2.2 RTX 3080 (10 GB, `sm_86`, 68 SMs) `v13.1` Tier-1 对照

GAPS 论文（*Cybersecurity* 2024，Table 3–4）在 **RTX 3080 (10 GB, 68 SMs)** 上评测了 SM9 原语。在 10 GB RTX 3080（总显存 `< 11,264 MiB`）上，OpenSMX 自动启用 **`G1 w=22`**（705 MiB）、**`G2 w=22`**（768 MiB），并在可用显存 `>= 6,500 MiB`（`6.35 GiB`）时启用 **`GT25`**（4.51 GiB，否则降级至 `GT22` 1.125 GiB）。下表源自 `v13.1` 实测矩阵 [`guomi_v12_gpu_matrix.csv`](benchmarks/results/guomi_v12_gpu_matrix.csv)，严格区分**同型号文献参考值**与**同型号已验证开源基线**，且不对工作负载/模式不等价项（如 `SM3 Multi-Block` vs 64B 压缩、`SM4-ECB` vs CTR）计算倍率：

| Tier-1 算子（RTX 3080 实际执行路径） | 对照基线（口径） | **OpenSMX `v13.1` 实测（RTX 3080）** | 比值 | 延迟 (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SM9 Pairing `e(P1, P2)`** *(Coop3)* | 158,991.15 op/s *(GAPS T4, 同型号文献)* | **942,712 op/s** | **5.93×** | 221.59 | 0.271% |
| **SM9 G1 PM (GLV)** | 2,585,630.99 op/s *(GAPS T4, 同型号文献)* | **15,420,317 op/s** | **5.96×** | 27.09 | 0.057% |
| **SM9 G1 fixed PM (`w=22`, 705 MiB)** | 26,870,530.82 op/s *(GAPS T4, 同型号文献)* | **202,360,361 op/s** | **7.53×** | 11.70 | 1.184% |
| **SM9 G2 PM (GLS)** | 633,402.68 op/s *(GAPS T4, 同型号文献)* | **5,714,782 op/s** | **9.02×** | 73.11 | 0.056% |
| **SM9 G2 fixed PM (`w=22`, 768 MiB)** | 5,189,675.14 op/s *(GAPS T4, 同型号文献)* | **66,536,203 op/s** | **12.82×** | 27.21 | 2.874% |
| **SM9 GT Exp (GLS)** | 313,821.32 op/s *(GAPS T4, 同型号文献)* | **4,089,869 op/s** | **13.03×** | 51.08 | 0.083% |
| **SM9 GT fixed Exp (`GT25`, 4.51 GiB)** | 936,094.84 op/s *(GAPS T4, 同型号文献)* | **29,834,023 op/s** | **31.87×** | 30.34 | 0.046% |
| **SM2 摘要签名 (`w=24`, 5.00 GiB)** | 8,211,450.5 op/s *(gECC, 同型号基线)* | **294,918,880 op/s** | **35.92×** | 15.11 | 0.044% |
| **SM2 Fixed PMul (`w=24`)** | 8,279,557.5 op/s *(gECC, 同型号基线)* | **290,160,417 op/s** | **35.05×** | 15.36 | 0.017% |
| **SM2 Verify (`0-inv`)** | 3,081,098.4 op/s *(gECC, 同型号基线)* | **11,520,152 op/s** | **3.74×** | 48.35 | 0.931% |
| **SM2 Unknown PMul** | 4,615,493.8 op/s *(gECC, 同型号基线)* | **12,122,293 op/s** | **2.63×** | 91.91 | 0.221% |
| **SM3 64B Block (64 MiB)** | 252.01 Gbps *(firefrogliu 64B, 同型号基线)* | **2,748.20 Gbps** | **10.91×** | 0.195 | 0.572% |
| **SM3 Multi-Block (425 MiB)** | — *(1 KiB 多块与 64B 基线口径不同)* | **3,186.53 Gbps** | — | 1.119 | 1.159% |
| **SM4-CTR (0-BC 32KB)** | 1,203.32 Gbps *(caixianzhang CTR, 同型号基线)* | **1,765.93 Gbps** | **1.47×** | 0.525 | 0.698% |

> **口径说明**：（1）Tier-1 SM2 摘要签名预生成设备端摘要/nonce、使用 5.00 GiB（5,124 MiB）`w=24` 固定表并复用密钥预处理逆元，与 2.1 节主机端完整消息签名口径不同；（2）`caixianzhang/SM4-GCM` 仅测其共享内存 SM4-CTR 内核（不含 GHASH）；（3）历史 `v12.0` 第三方对照的原始构建提交号未在当时归档，建议以 2.1 节可完全复放的公开 API 与 OpenSSL 3 配对实验作为主复现路径。

### 2.3 RTX 5060 Ti Tier-1/Tier-2/Tier-3 `v13.2` 实测与第一性原理屋顶线

在 16 GB RTX 5060 Ti（`sm_120`, 36 SMs, CUDA 13.2.78，孤立读写 HBM 实测 `384.4 GB/s`）上运行 `bench_all --runs 10 --json benchmarks/results/v13_2_bench_all_5060ti.jsonl`（**36/36 全验**）与 `bench_e2e --runs 10 --json benchmarks/results/v13_2_bench_e2e_5060ti.jsonl`（**39/39 全验**）：

- **原有 30 项共同算子零退化**：沿用 `G1-w26`（8,625 MiB）、`G2-w26+J12`（11,795 MiB）、`GT26J`（14,237 MiB）与 `360 MiB` SM3 Multi-Block（`v13.1` 24 项去重经验屋顶线均值 **`95.32%`**；`v13.2` 复测 SM2 Sign `265.3M op/s`、SM2 Verify `11.28M op/s`、SM3 Multi-Block `2,843.1 Gbps`、SM4-CTR BS32 `1,493.7 Gbps`、SM9 Pairing `1.475M op/s`、G2 fixed PM `69.21M op/s`、GT fixed Exp `34.03M op/s`）。
- **`v13.2` 新增 SM4-GCM（AEAD）与批量 SM3-HMAC 微架构与第一性原理硅片屋顶线**：
  - **SM3 Full-Msg / SM3-HMAC（共享密钥与多密钥）**：采用 128B 完整 L2 缓存行 Warp 协作加载（`ld.global.L1::no_allocate.L2::evict_first.v4.b64`）+ 0-Bank-Conflict `swiz4` 共享内存转置 + Dual-DC FMA-pipe SM3 压缩（0 字节栈帧、0 寄存器溢出），将 `SM3 Full-Msg Padded (1024B)` 较 `v13.1`（`1,036 Gbps`）提升 **`2.43×`**。
  - **SM4-GCM 单流 AEAD**：Hopper/Blackwell（`sm_90+`）专用路径将 32 轮 Bitsliced-32 `U_MASK` 放入 32 KiB 发射级常量参数区（`__grid_constant__`）以消除 BS32 对共享内存端口的竞争，配合 96 KiB 共享内存（64 KiB `M_H64` AoS `uint4` 查找表 + 32 KiB 双级乒乓 `cp.async` DMA 流水线）与独立 1-CTA 尾块内核；Ampere/Ada（`sm_80..89`）自动回退 92 KiB 通用共享内存实现，全架构 fatbin 无缝兼容。
  - **SM4-GCM 多密钥批量 AEAD**：单线程多报文独立密钥路径采用 0-BC `sT[256][32]` ILP2 SM4 加密 + 256-bit `LDG/STG` + 3-bit 掩码 `clmul16` 2 路延迟归约 Karatsuba `GF(2^128)` 乘法；批量解密严格满足 RUP 安全（先常量时间验证 Tag 再解密，校验失败条目自动清零 `pt_out`）。

| `v13.2` 算子（RTX 5060 Ti, 10-run 均值） | 规模 / 每报文开销 | Tier-2 实测吞吐 | 延迟 (ms) / CV | 0-HBM 计算 UB *(vs HBM UB)* | 第一性原理 `% of UB` | Tier-3 端到端 (`bench_e2e`, $N=1$) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **SM3 Full-Msg Padded** *(升级)* | `256K × 1 KiB` (17 压) | **2,514.27 Gbps** | `0.854` / `0.57%` | `2,603.63 Gbps` *(2,982.1)* | **96.57%** | **118.43 Gb/s** (`78 µs`) |
| **SM3-HMAC Shared-Key** *(新增)* | `256K × 1 KiB` (18 压) | **2,342.57 Gbps** | `0.917` / `0.03%` | `2,458.98 Gbps` *(2,982.1)* | **95.27%** | **120.14 Gb/s** (`80 µs`) |
| **SM3-HMAC Multi-Key** *(新增)* | `256K × 1 KiB` (20 压) | **2,133.28 Gbps** | `1.007` / `0.09%` | `2,213.08 Gbps` *(2,894.1)* | **96.39%** | **109.91 Gb/s** (`—`) |
| **SM4-GCM Single-Stream AEAD** *(新增)* | `108 MiB` 随机负载 | **1,225.94 Gbps** | `0.739` / `0.86%` | `1,265.60 Gbps` *(1,537.7)* | **96.87%** | **50.58 / 50.17 Gb/s** 密/解 (`96 / 94 µs`) |
| **SM4-GCM Batch Multi-Key** *(新增)* | `65,536 × 1 KiB` 独立密钥 | **603.51 Gbps** | `0.890` / `0.16%` | `629.07 Gbps` *(1,482.7)* | **95.94%** | **50.01 / 50.48 Gb/s** 密/解 (`16 MiB`) |

> **屋顶线口径说明**：5 项新增/升级算子在 RTX 5060 Ti 上均为计算受限（0-HBM 孤立计算上限均低于 HBM 带宽上限），实测吞吐严格 `<= 100%` 上限，5 项均值达 **`96.21%`**（范围 `95.27%–96.87%`）；所有 SM4-GCM 计时均在 100% 伪随机负载上完成，并在计时外执行全量 CPU 参考比对与篡改拒绝检验。

---

## 3. 12 款 NVIDIA GPU `v13.1` 全量实测矩阵（`sm_86`–`sm_120`）

- **完整数据与双前端看板**：**[在线交互看板](https://lcy1317.github.io/guomi-gpu/)** · [360 行明细 CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [`docs/index.html`](docs/index.html)
- **说明**：全部 **12 款 GPU（共 360 行 = `204` 行 Tier-1 原语 + `156` 行 Tier-2 显存驻留方案）均已基于 `v13.1` 全量实测并校验通过**（7 款裸机 + 5 款云端实例）。受频点、功耗墙与显存带宽差异影响，`sm_120` 各型号单 SM 吞吐存在 `1.21×–1.31×` 波动；不同宿主机/驱动的 RTX 4090 复测在显存带宽受限内核上也观测到约 9%–13% 差异（计算受限内核为 +2%–5%），请使用 `--json` 记录完整硬件与逐轮原始耗时。

| GPU 型号 | 环境 | 架构 / SMs / VRAM | SM3 Multi | SM4-CTR 最强 | SM2 摘要签名 | SM2 Verify | SM9 Pairing | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | Vast.ai (320W) | `sm_86` · 68 · 10GB | **3,186.5 Gbps** | **1,765.9 Gbps** | **294.9M** | **11.52M** | **0.94M** | **0.91M** / `0.89M` |
| **RTX 4060 Ti** | 裸机 | `sm_89` · 34 · 8GB | **2,062.8 Gbps** | **1,007.6 Gbps** | **169.0M** | **8.47M** | **1.09M** | **1.04M** / `1.01M` |
| **RTX 4070 SUPER** | 裸机 | `sm_89` · 56 · 12GB | **3,220.2 Gbps** | **1,741.0 Gbps** | **274.3M** | **14.34M** | **1.84M** | **1.75M** / `1.71M` |
| **RTX 4080 SUPER** | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,823.2 Gbps** | **2,527.8 Gbps** | **359.5M** | **20.65M** | **2.61M** | **2.47M** / `2.41M` |
| **RTX 4090** | 裸机 | `sm_89` · 128 · 24GB | **6,897.8 Gbps** | **3,701.4 Gbps** | **531.9M** | **29.95M** | **3.92M** | **3.74M** / `3.58M` |
| **RTX 5060** | 裸机 | `sm_120` · 30 · 8GB | **2,155.4 Gbps** | **1,237.1 Gbps** | **223.4M** | **9.07M** | **1.18M** | **1.12M** / `1.08M` |
| **RTX 5060 Ti** | 裸机 | `sm_120` · 36 · 16GB | **2,837.7 Gbps** | **1,495.0 Gbps** | **264.9M** | **11.28M** | **1.47M** | **1.40M** / `1.35M` |
| **RTX 5070** | Vast.ai (180W) | `sm_120` · 48 · 12GB | **3,451.7 Gbps** | **1,950.4 Gbps** | **335.6M** | **14.07M** | **1.85M** | **1.74M** / `1.70M` |
| **RTX 5070 Ti** | 裸机 | `sm_120` · 70 · 16GB | **5,150.9 Gbps** | **2,825.9 Gbps** | **481.7M** | **20.61M** | **2.71M** | **2.54M** / `2.47M` |
| **RTX 5080** | 裸机 | `sm_120` · 84 · 16GB | **5,692.1 Gbps** | **3,205.9 Gbps** | **519.1M** | **23.23M** | **3.03M** | **2.84M** / `2.76M` |
| **RTX 5090** | Vast.ai (500W) | `sm_120` · 170 · 32GB | **10,596.3 Gbps** | **5,890.8 Gbps** | **868.5M** | **42.57M** | **5.74M** | **5.44M** / `5.23M` |
| **B200** | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,251.9 Gbps** | **4,531.6 Gbps** | **752.9M** | **24.02M** | **3.45M** | **3.29M** / `3.20M` |

### 3.1 华为昇腾 Ascend 910B2 NPU（独立 `CANN` 分支 · 纯 AIV 向量核实现）

- **分支隔离策略**：华为昇腾 Ascend C / CANN 后端完整维护在独立 [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) 分支（提供与 CUDA 后端一致的 C++17 公开接口、多流 `GpuWorkspace`、`DynamicDispatcher` 与 C99 ABI），默认 `main` 分支保持零 CANN 依赖的原生 CUDA / CPU 构建，二者共用统一的交互看板数据展示（[`docs/index.html`](docs/index.html) / [在线看板](https://lcy1317.github.io/guomi-gpu/#sec-ascend)）。
- **架构与矩阵核（AIC）使用边界**：Ascend 910B2（`dav-2201` @ 1.80 GHz）采用 **48 个 AI Vector（AIV）向量核 + 24 个 AI Cube（AIC）矩阵核** 的分离式达芬奇架构。当前 `CANN` 后端**仅在全部 48 个 AIV 向量核上满核执行，未启用 24 个 AIC 矩阵核（AIC 利用率为 0%）**——原因在于 SM3/SM4 的位运算与 S-Box 查表，以及 SM2/SM9 的 256-bit 精确大数模算术无法直接映射至 FP16/BF16/INT8 脉动矩阵乘法单元（利用 INT8 Cube 协同加速大数多项式乘法属于后续跨核协同研究方向）。因此，下表给出的 **95.49%** 综合屋顶线利用率严格对应 **48 核 AIV 实测孤立原语上限**（48 AIV `int32` 向量乘实测峰值 `2.60 TOPS`，192 MiB 共享 L2 实测 `6,119.2 GB/s`，64 GiB HBM2e 实测 `1,322.3 GB/s`），并不代表整卡含 AIC 矩阵单元的 TDP 满载。
- **验证与复现**（需先切换至 `CANN` 分支并在安装 CANN 9.0.0 的昇腾设备上编译）：

```bash
git checkout CANN
cmake -B build_cann -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_CANN=ON -DGUOMI_CANN_ARCH=dav-2201
cmake --build build_cann -j$(nproc)
ctest --test-dir build_cann --output-on-failure   # 6/6 CTest PASS（含 33/33 合规检查与 4 流稳定性长测）
```

- **Ascend 910B2 实测汇总（`v13.1.1` · CANN 9.0.0 · 48 AIV · 10 轮均值，完整 24 算子与 Tier-3 报告见 [`v13_1_ascend910b2_report.md`](https://github.com/lcy1317/guomi-gpu/blob/CANN/benchmarks/results/v13_1_ascend910b2_report.md)）**：
  - 全 24 项算子均严格 `<= 97.75%` 48-AIV 孤立硬件上限，综合均值 **`95.49%`**（相对初版移植最高 **`3.33×`**），不与 NVIDIA 同卡 CUDA 基线混算加速比：

| 算法族 | 算子数 | 关键实测吞吐（48 AIV, 10-run 均值） | 48-AIV 硬件 UB 均值（区间） |
| :--- | :---: | :--- | :---: |
| **SM4** | 2 | CTR **`189.10 Gbps`** (`97.47%`) · ECB **`185.36 Gbps`** (`95.94%`) | **96.70%** (`95.94%–97.47%`) |
| **SM3** | 3 | Multi-Block **`282.31 Gbps`** (`97.07%`) · 1 KiB Padded **`253.32 Gbps`** (`97.43%`) · 64B **`250.06 Gbps`** (`95.81%`) | **96.77%** (`95.81%–97.43%`) |
| **SM2** | 4 | Sign **`9.39M op/s`** (`90.39%`) · Fixed PMul **`9.27M`** (`88.21%`) · Unknown PMul **`598.8K`** (`97.61%`) · Verify **`559.3K`** (`96.32%`) | **93.13%** (`88.21%–97.61%`) |
| **SM9 Core** | 7 | Pairing **`84.98K op/s`** (`96.95%`) · `G1` Fix **`7.32M`** / GLV **`707.3K`** · `G2` Fix **`2.39M`** (`97.75%`) / GLS **`329.0K`** · `GT` Fix **`1.14M`** / GLS **`191.5K`** | **95.88%** (`90.38%–97.75%`) |
| **SM9 Schemes** | 8 | IBS KeyGen **`6.45M`** / Sign **`431.0K`** / Verify **`78.41K`** (`Full 75.56K`) · IBE KeyGen **`2.29M`** / Encap **`431.6K`** (`Full 402.3K`) / Decap **`84.76K`** | **95.56%** (`90.22%–97.40%`) |
| **Tier-3 E2E & Workspace** | 14 | 公开 API 端到端 30/30 校验（SM3 1 KiB **`75.75 Gbps`**、SM4-CTR **`44.62 Gbps`**、SM2 原文签名 **`435.1K op/s`**）；`GpuWorkspace` SM3 单/4 流 **`1.356× / 1.310×`**（稳态 0 分配）；4 流长测 0 HBM 泄漏 | **综合 95.49%** (24 项) |

### 3.2 沐曦曦云 MetaX C550 GPU（独立 `MACA` 分支 · MACA 3.10.2）

- **分支隔离策略**：沐曦曦云 MetaX MACA GPU 后端完整维护在独立 [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) 分支（提供与 CUDA 后端一致的 C++17 公开接口、全部 30 项 Tier-1/Tier-2 算子、多流 `GpuWorkspace`、`DynamicDispatcher` 与 C99 ABI），默认 `main` 分支保持零 MACA 依赖的原生 CUDA / CPU 构建，三分支共用统一的交互看板数据展示（[`docs/index.html`](docs/index.html) / [在线看板](https://lcy1317.github.io/guomi-gpu/#sec-maca)）。
- **硬件架构与第一性原理屋顶线口径**：MetaX C550（`xcore1002`）具备 **104 个 AP（每 AP 4 个 PEU，主频 1.60 GHz，原生 wave64 执行）**、**8.0 MiB 共享 L2**（孤立只读带宽实测 `4,228.39 GB/s`）与 **64 GiB HBM2e**（只读流带宽实测 `1,612.45 GB/s`、读写拷贝 `1,408.71 GB/s`）。下表 24 项规范去重算子的硬件上限（UB）全部由同机独立微基准测试直接测量（零人工经验系数），全部 24 项均严格 `<= 98.66%` UB，综合均值 **`95.02%`**（不与 NVIDIA 同卡 CUDA 基线混算加速比）。
- **验证与复现**（需先切换至 `MACA` 分支并在安装 MACA 3.10.2 SDK 的曦云设备上编译）：

```bash
git checkout MACA
cmake -B build_maca -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_MACA=ON
cmake --build build_maca -j$(nproc)
ctest --test-dir build_maca --output-on-failure   # 6/6 CTest PASS（含 37/37 合规检查 [0 SKIP] 与 15s 4 流稳定性长测）
```

- **MetaX C550 实测汇总（`v13.1.1` · MACA 3.10.2 · 104 APs · 10 轮均值，完整 30 算子与 Tier-3 报告见 [`v13_1_metax_c550_report.md`](https://github.com/lcy1317/guomi-gpu/blob/MACA/benchmarks/results/v13_1_metax_c550_report.md)）**：

| 算法族 | 算子数 | 关键实测吞吐（104 APs, 10-run 均值） | 第一性原理硬件 UB 均值（区间） |
| :--- | :---: | :--- | :---: |
| **SM4** | 2 *(+2 BS32)* | CTR **`2,125.55 Gbps`** (`95.50%`) · ECB **`2,124.73 Gbps`** (`95.46%`)；BS32 CTR `1,614.94` / ECB `1,446.25 Gbps` | **95.48%** (`95.46%–95.50%`) |
| **SM3** | 2 *(+1 1KiB)* | 64B **`2,358.21 Gbps`** (`95.51%`, `1.08×`) · Multi-Block **`2,659.03 Gbps`** (`95.44%`) · 1 KiB Padded **`2,378.94 Gbps`** (`90.72%`) | **95.47%** (`95.44%–95.51%`) |
| **SM2** | 4 | Sign **`203.25M op/s`** (`90.30%`) · Fixed PMul **`170.49M`** (`88.52%`) · Unknown PMul **`8.92M`** (`96.22%`) · Verify **`8.57M`** (`95.15%`) | **92.55%** (`88.52%–96.22%`) |
| **SM9 Core** | 7 | Pairing **`1.377M op/s`** (`98.66%`, `1.19×`) · `G1` Fix **`200.73M`** / GLV **`14.17M`** · `G2` Fix **`76.53M`** / GLS **`5.29M`** · `GT` Fix **`32.83M`** / GLS **`3.36M`** (`95.04%`, `1.82×`) | **95.12%** (`92.70%–98.66%`) |
| **SM9 Schemes** | 9 *(+3 Full)* | IBS KeyGen **`178.02M`** / Sign **`9.89M`** / Verify **`1.306M`** (`Full 1.265M`) · IBE KeyGen **`72.44M`** / Encap **`9.89M`** (`Full 8.65M`) / Decap **`1.367M`** (`98.26%`) · KA KeyGen **`72.45M`** / MsgExch **`14.17M`** (`Full 13.07M`) / SKeyGen **`940.2K`** (`1.37×`) | **95.83%** (`93.79%–98.26%`) |
| **Tier-3 E2E & Workspace** | 30 | 公开 API 端到端 30/30 校验（SM3 1 KiB **`72.61 Gbps`**、SM4-CTR **`47.93 Gbps`**、SM2 原文签名 **`1.92M op/s`**、验签 **`817.1K op/s`**）；`GpuWorkspace` SM3 单/4 流 **`1.46× / 5.98×`**、SM9-IBS 验签单/4 流 **`1.91× / 7.61×`**（稳态 0 分配）；15s 4 流长测 569 周期 0 HBM 泄漏 | **综合 95.02%** (24 项规范集) |

---

## 4. 后端能力矩阵、标准测试向量来源与安全边界

### 4.1 后端能力矩阵

| 后端 | 编译条件 | 可调用能力 | 自动化验证 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| `cuda` | `-DGUOMI_ENABLE_CUDA=ON`（`main` 默认） | 完整 SM2（含 DER-to-bitmap 批验签）、SM3 + **SM3-HMAC**（共享/多密钥批量）、SM4（`CTR128`/`CTR32`, `ECB`, **单流/多密钥批量 `GCM` AEAD**）、SM9（`H1`、IBS、IBE-KEM、KA）同步/异步批量接口，`GpuWorkspace` 多流工作区与 SM4-GCM / SM9 表缓存，`OpenSMX::c_api` C99 ABI（`69` 符号） | `test_all`（41 项）、`test_v13_engineering`、`test_stability_soak`、`demo_guomi`、`test_consumer_install.py`（71/71 头文件 + 69/69 ABI）、可选 `gmssl_interop`（24 项）与 `openssl_diff` | **已实现** |
| `cann` | 独立 [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) 分支（`-DGUOMI_ENABLE_CANN=ON -DGUOMI_ENABLE_CUDA=OFF`；`main` 不包含） | 完整 SM2、SM3、SM4、SM9（`H1`、IBS、IBE-KEM、KA）同步/异步批量接口、多流 `GpuWorkspace` 与 SM9 主公钥缓存、`OpenSMX::c_api` C99 ABI（**仅使用 48 AIV 向量核，未使用 24 AIC 矩阵核**） | `6/6` CTest PASS（`compliance_all` 33/33、4 流稳定性长测 0 HBM 泄漏）+ `3/3` 纯 CPU 回归 | **独立分支已实现** |
| `maca` | 独立 [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) 分支（`-DGUOMI_ENABLE_MACA=ON -DGUOMI_ENABLE_CUDA=OFF`；`main` 不包含） | 完整 SM2（含 DER-to-bitmap 批验签）、SM3、SM4（`CTR128`/`CTR32`, `ECB`）、SM9（`H1`、IBS、IBE-KEM、KA）同步/异步批量接口、多流 `GpuWorkspace` 与 SM9 主公钥缓存、`OpenSMX::c_api` C99 ABI | `6/6` CTest PASS（`compliance_all` 37/37 [0 SKIP]、15s 4 流稳定性长测 569 周期 0 HBM 泄漏）+ `3/3` 纯 CPU 回归 | **独立分支已实现** |
| `cpu` | 始终编译（`ON`/`OFF`） | `sm3_cpu`、`hash_messages_batch_cpu`、**`sm3_hmac_cpu` / `hmac_*_batch_cpu`**、`sm4_set_key_cpu`、`sm4_ecb_block_cpu`、`sm4_ctr_*_cpu`、`sm4_ecb_crypt_cpu`、**`sm4_gcm_encrypt/decrypt_cpu[_batch]`**、SM2 `compute_za_cpu[_checked]`、`compute_msg_digest_cpu[_checked]`、严格 DER 编解码、`DynamicDispatcher` | `test_cpu_smoke`、`test_v13_engineering`、`baseline_comparator_controls`（41 项） | **参考实现** |
| `opencl` | Stub 编译 | `is_available()` 返回 `false` | `test_all` 探测 | 计划中 |
| `kuda` | `main` 为 Stub；实验分支见 `KUDA` | `main` 上 `is_available()` 返回 `false` | `test_all` 探测 | 计划中 |

### 4.2 标准对齐分层、测试向量溯源与安全边界

- **2026 国密标准三层对齐边界**：
  - **算法与工作模式层（OpenSMX `v13.2.0` 原生实现）**：SM3（**GB/T 32905-2016**）、**SM3-HMAC**（**RFC 2104** / **GB/T 15852.2-2012** / **RFC 8998**，对应 **GB/T 33560-2026** 标识 `1.2.156.10197.1.401.2`）、SM4（**GB/T 32907-2016**）、SM4-CTR/ECB 与 **SM4-GCM AEAD**（**GB/T 17964-2021** / **NIST SP 800-38D** / **RFC 8998**，对应 **GB/T 33560-2026** 标识 `1.2.156.10197.1.104.8`）、SM2 数字签名（**GB/T 32918.2-2016 / 32918.5-2017**）与 SM9（**GB/T 38635.2-2020**）。
  - **上层标识与 ASN.1 信封协议层（由调用方协议栈负责）**：密码应用 OID 编码（**GB/T 33560-2026**）、SM2 密码消息语法（**GB/T 35275-2026**，含 `DigestedData`/`AuthEnvelopedData` v2）、SM9 密码消息语法（**GB/T 47471-2026**）以及 TLS 1.3 握手记录层封装（**RFC 8998**）属于上层协议与 PKI 栈职责，可直接调用本库底层的 SM4-GCM / SM3-HMAC / SM2 / SM9 原语构建。
- **标准测试向量定位**：SM3 使用 **GB/T 32905-2016 附录 A** 示例 1 (`"abc"`) 与示例 2 (64B)；**SM3-HMAC** 覆盖 **RFC 2104** / **Wycheproof** 边界向量（0B/32B/64B/>64B 长密钥、空消息与跨块填充），并与 OpenSSL 3 `EVP_MAC` 及 GmSSL 3 `sm3_hmac` 双向交叉验证；SM4 使用 **GB/T 32907-2016 附录 A** 示例 1 及 1,000,000 次迭代示例 2；**SM4-GCM** 使用 **RFC 8998 Appendix A.1** 与 **GB/T 36624-2018 附录 C.5** 标准向量，覆盖任意 IV（含非 12B IV）、大 AAD（≥ 16 KiB 走 GPU GHASH）、全部 7 种合法 Tag 长度（`{4,8,12,13,14,15,16}`）、严格 $(2^{36}-32)$ 字节上限以及 OpenSSL 3 / GmSSL 3 双向互操作；SM2 使用 **GB/T 32918.2-2016 / GB/T 32918.5-2017**；SM9 使用 **GB/T 38635.2-2020 / GM/T 0044.5-2016 附录 A–D**。
- **缓冲容量、编码契约与原子性 / RUP 安全**：公开 C++17 接口采用调用者分配主机缓冲；SM2 公钥为 64 字节原始 `x||y`（无 `0x04` 前缀），SM9 $G_1$/$G_2$ 点为带 `0x04` 前缀的 65/129 字节未压缩编码；SM2 DER 签名典型长度 70–72 字节；SM9 `klen` 范围为 `1 <= klen <= INT_MAX`。标记为敏感的缓冲（主机临时标量、SM4 轮密钥、HMAC 密钥状态及设备敏感缓冲）在 RAII 析构时执行尽力清零（best-effort cleanup）；`sm4_ctr_crypt_cuda` 遇错误时保持状态与输出缓冲不变；**`sm4_gcm_decrypt_cuda` 在返回 `Status::VerifyFailed` 前不向主机 `pt_out` 写入任何未认证明文并清零设备端暂存显存；`sm4_gcm_decrypt_batch_cuda` 严格采用 RUP 安全顺序（先常量时间校验 Tag 再执行 CTR 解密，失败条目清零 `pt_out` 跨度）。**
- **已知边界**：整体 GPU/NPU 公开 API **尚未**经过形式化常量时间或物理侧信道评估；SM4-CCM、SM2 密钥交换以及上层 CMS/ASN.1 消息信封格式（GB/T 35275-2026 / GB/T 47471-2026）不在当前库范围内；`CANN` 分支的 Ascend 910B2 后端目前仅使用 48 个 AIV 向量核，未使用 24 个 AIC 矩阵核。

---

## 5. 许可证、推荐引用与参考文献

- **开源许可**：采用标准 **[MIT License](LICENSE.txt)**（与 [`LICENSE`](LICENSE) 一致）。
- **推荐引用**：若在学术论文或评测中使用 OpenSMX（`guomi-gpu`），建议引用本仓库（`https://github.com/lcy1317/guomi-gpu`，版本 `v13.2.0`）。

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Q. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO 22(3), Article 84, pp. 84:1–84:27 (2025). https://doi.org/10.1145/3736176
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES 2019(3), 340–398 (2019).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation 82(281), 555–579 (2013); K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO 2003, pp. 349–365.
5. 中国国家标准与 IETF/NIST 规范：**GB/T 32905-2016**（SM3）· **GB/T 15852.2-2012 / RFC 2104**（HMAC）· **GB/T 32907-2016**（SM4）· **GB/T 17964-2021 / NIST SP 800-38D / RFC 8998**（分组密码工作模式与 SM4-GCM AEAD）· **GB/T 32918.2-2016 / 32918.5-2017**（SM2）· **GB/T 38635.2-2020 / GM/T 0044.5-2016**（SM9）· **GB/T 33560-2026**（密码应用标识对照）。
