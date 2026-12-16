# OpenSMX (`guomi-gpu`)

**简体中文** | [English](README_EN.md)

面向 ISO/IEC 与 GB/T 国家密码标准（**SM2 / SM3 / SM4 / SM9**）的高性能 C++17 / CUDA 批量密码计算库，提供 CUDA GPU 后端、常驻编译的 CPU 参考辅助函数（`SM3`、`SM4` 块运算与 CTR 初始化、`SM2` $Z_A$ 及严格 ITU-T X.690 DER 编解码）和主机端可调用批量 API（`OpenCL` / `KUDA` 预留 HAL Stub，标注 `[Planned]`）。

- **当前版本**：`v12.2`（历史版本见 [`v12.1`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.1) 与 [`v12.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.0)） · **开源许可**：[MIT License](LICENSE.txt)（[`LICENSE`](LICENSE)）
- **已验证工具链**：
  - `sm_120`（RTX 5060 Ti, 16 GB）：**CUDA 13.2.78** + GCC 13.3 + CMake ≥ 3.18
  - `sm_89`（RTX 4090, 24 GB）：**CUDA 12.9.86** + CMake ≥ 3.18 *（注：CUDA 12.9.86 的 `ptxas` 编译 `sm9_api_cuda.cu` 的 `sm_120` 目标时会触发段错误，因此默认 CMake 在 CUDA `< 13.0` 时选择 `80;86;89;90`，在 CUDA `>= 13.0` 时选择 `80;86;89;90;100;120`，显式传入 `-DCMAKE_CUDA_ARCHITECTURES` 时始终尊重用户配置。）*
  - 纯 CPU 构建（`-DGUOMI_ENABLE_CUDA=OFF`）：无需 CUDA Toolkit 即可编译链接并通过 CTest `cpu_smoke`。
- **合规验证与跨库互操作**：CTest 注册 `cpu_smoke`、`compliance_all`（`test_all` 共 `37` 项检查：`35` 项全卡必测 + `2` 项高显存 SM9 预计算表检查，显存不足时显式输出 `SKIP` 与门槛）、`integration_demo`，以及可选的 `20` 项 [GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) 双向互操作与负例拒绝测试。
- **主机端到端 Tier-3 实测（RTX 5060 Ti, `v12.2`）**：SM2 64B 原文批量签名 **`6.96M op/s`**（`N=4,096`，中位批时延 `0.59 ms`，摊销 `0.144 µs/条`，单条 `N=1` 为 `294.7 µs`）、验签 **`4.58M op/s`**，完整填充 1 KiB SM3 达 **`106.84 Gb/s`**（`N=65,536`）；同主机 1 KiB SM3 配对实验中，相对 8 核绑核 OpenSSL 3 的批大小交叉区间为 **`N=256–512`**。
- **12-GPU 矩阵与离线看板**：覆盖 12 款 NVIDIA GPU（`sm_86`、`sm_89`、`sm_100`、`sm_120`，360 行实测，Tier-1 CUDA 内核与 `v12.0` 一致）· **[在线交互看板](https://lcy1317.github.io/guomi-gpu/)** · [明细 CSV](benchmarks/results/guomi_v12_gpu_matrix.csv)。

---

## 1. 快速开始

```bash
# 1. GPU 编译（已验证组合：RTX 5060 Ti / sm_120 + CUDA 13.2.78）
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc
cmake --build build -j$(nproc)

#    （Ada sm_89 + CUDA 12.9.86 请传 -DCMAKE_CUDA_ARCHITECTURES=89；
#      不传时默认按 CUDA 版本选择 80;86;89;90 或 80;86;89;90;100;120）

# 2. 运行 CTest 自动化验证（cpu_smoke / compliance_all / integration_demo）
ctest --test-dir build --output-on-failure

# 3. 性能基准与结构化 JSONL 日志输出
./build/bench_all --runs 10 --json bench_all.jsonl
./build/bench_e2e --runs 10 --json bench_e2e.jsonl
./build/bench_e2e --cold sm2_keygen   # 全新进程真冷启动：sm3|sm4_ctr|sm4_ecb|sm2_keygen|sm9_{ibs,ibe,ka}_keygen
python3 scripts/compare_baselines.py --jsonl bench_all.jsonl --gpu-short "RTX 5060 Ti"

# 4. 纯 CPU 参考辅助构建（无 CUDA 依赖）
cmake -B build_cpu -DGUOMI_ENABLE_CUDA=OFF
cmake --build build_cpu -j$(nproc)
ctest --test-dir build_cpu --output-on-failure

# 5. （可选）GmSSL 3.x 双向互操作（20 项）与 OpenSSL 3 配对 CPU-vs-GPU 交叉基准
cmake -B build -DGUOMI_GMSSL_DIR=/path/to/GmSSL -DGUOMI_BUILD_CROSSOVER_BENCH=ON
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
OMP_PROC_BIND=true OMP_PLACES="{0}:8:1" OMP_WAIT_POLICY=ACTIVE \
  ./build/bench_crossover --mode paired_sm3 --threads 8 --reps 11 --csv paired_sm3.csv
./build/bench_crossover --mode batch_sweep --reps 31 --csv batch_sweep.csv
```

---

## 2. 性能实测与测量口径

所有基准严格区分为三层口径：
- **Tier 1（`bench_all`）**：显存驻留纯内核吞吐（不含 PCIe 传输；预计算表在计时外构建并单独报告表体积与构建耗时）。
- **Tier 2（`bench_all`）**：显存驻留完整标准流程（含 SM3 填充及 SM9 完整 `H1/H2/KDF`；明确区分公钥点缓存与计时内从零计算 `Full H1+P/QB`）。
- **Tier 3（`bench_e2e`、`bench_crossover`）**：主机到主机公开 C++17 API 端到端调用（含 PCIe H2D/D2H、同步及所需 OS CSPRNG）。公开 API **不在调用间常驻多 GB 基准表**（SM2 使用 15.94 KiB 编译期 comb 表；SM9 在 `n >= 16/32` 时于单次调用内临时分配小表并在返回前释放）。输入去重断言、CPU 参考抽检与篡改拒绝测试严格位于**计时窗口之外**；仅明确标注 `+DER` / `DER+` 的行计入 DER 编解码开销。

### 2.1 RTX 5060 Ti Tier 3：主机端到端公开 API（`v12.2`，10 轮稳态，单调 `steady_clock`）

| 端到端任务（公开 API） | 批量规模 ($N$) | 中位 / p95 (ms) | 单条摊销 (µs) | 单条请求 $N=1$ (µs) | 稳态吞吐 | CV |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **SM3 完整消息含填充** (`hash_messages_batch_cuda`) | `65,536 × 1 KiB` | `4.89 / 5.79` | `0.077` | `79.6` | **106.84 Gb/s** | `5.98%` |
| **SM4-CTR128 流式** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M 块) | `9.67 / 9.83` | `0.0023` | `53.7` *(1 KiB)* | **55.65 Gb/s** | `0.99%` |
| **SM4-ECB 标准** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M 块) | `9.57 / 9.75` | `0.0023` | `53.9` *(1 KiB)* | **55.98 Gb/s** | `0.68%` |
| **SM2 原文签名 64B（Raw）** (`sign_messages_batch_cuda`) | `4,096 × 64 B` | `0.59 / 0.60` | `0.144` | `294.7` | **6,957,742 op/s** | `0.91%` |
| **SM2 原文验签 64B（Raw）** (`verify_messages_batch_cuda`) | `4,096 × 64 B` | `0.89 / 0.92` | `0.218` | `755.9` | **4,577,001 op/s** | `1.24%` |
| **SM2 原文签名 + DER** | `4,096 × 64 B` | `0.70 / 0.71` | `0.172` | `294.1` | **5,825,833 op/s** | `0.90%` |
| **SM2 DER + 原文验签** | `4,096 × 64 B` | `0.93 / 0.94` | `0.228` | `757.3` | **4,393,849 op/s** | `0.51%` |
| **SM9-IBS KeyGen** | `1,024` 独立 ID | `1.16 / 1.17` | `1.134` | `694.5` | **882,069 op/s** | `0.48%` |
| **SM9-IBS Sign** | `1,024 × 64 B` | `8.67 / 8.70` | `8.471` | `9,444` | **118,055 op/s** | `0.13%` |
| **SM9-IBS Verify** *（含 $G_2$ 检）* | `1,024 × 64 B` | `14.50 / 14.59` | `14.178` | `15,373` | **70,534 op/s** | `0.29%` |
| **SM9-IBE KEM Encap** | `1,024` (32B key) | `9.00 / 9.03` | `8.791` | `9,515` | **113,755 op/s** | `0.19%` |
| **SM9-IBE KEM Decap** *（含 $G_2$ 检）* | `1,024` (32B key) | `5.82 / 5.83` | `5.683` | `5,913` | **175,956 op/s** | `0.09%` |
| **SM9-KA MsgExch** | `1,024` 独立 ID | `1.74 / 1.75` | `1.701` | `1,237` | **587,833 op/s** | `0.11%` |
| **SM9-KA SessionKey（主/从，$G_2$ 检）** | `1,024` (32B key) | `16.95 / 16.81` | `16.53 / 16.41` | `17.1 / 17.4 ms` | **60,484 / 60,931 op/s** | `0.70 / 0.10%` |

- **全新进程真冷启动（`./build/bench_e2e --cold <op>`，含 CUDA 上下文初始化，全项 PASS）**：`sm3` `85.87 ms` · `sm4_ctr` `86.98 ms` · `sm4_ecb` `85.88 ms` · `sm2_keygen` `94.06 ms` · `sm9_ibs_keygen` `115.92 ms` · `sm9_ibe_keygen` `120.77 ms` · `sm9_ka_keygen` `117.46 ms`。
- **同主机配对 CPU-vs-GPU SM3 交叉实验（`bench_crossover --mode paired_sm3`，RTX 5060 Ti + Intel Core Ultra 7 265K，8 性能核 1:1 绑核，`OMP_WAIT_POLICY=ACTIVE`，OpenSSL 3.0.13，每点 33 轮随机顺序配对且全量校验）**：`N <= 256` 时 8 线程 OpenSSL 更快（`N=256` 为 `67.5 µs` vs `112.9 µs`，GPU 胜 `0/33`）；首次中位交叉出现在 `N=256–512`（`N=512` 为 `132.2 µs` vs `137.9 µs`，GPU 胜 `30/33`）；`N=1,024` 起 GPU 全胜 `33/33`（`164.3 µs` vs `279.5 µs`，`1.70×`），`N=8,192` 达 `3.88×`，`N=65,536` 为 `2.82×`（相对单线程 CPU `21.2×`）。原始数据见 [`benchmarks/results/v12_2_paired_sm3_5060ti.csv`](benchmarks/results/v12_2_paired_sm3_5060ti.csv)。

### 2.2 RTX 3080 (10 GB, `sm_86`, 68 SMs) Tier-1 基线对照

GAPS 论文（*Cybersecurity* 2024，Table 3–4）在 **RTX 3080 (10 GB, 68 SMs)** 上评测了 SM9 原语。在 10 GB RTX 3080（显存 `< 11 GiB`）上，OpenSMX 实际执行路径为 **`G1 w=22`**（705 MiB）、**`G2 w=22`**（768 MiB）、**`GT25`**（4.51 GiB）与 **`SM3 Multi-Block (425 MiB)`**（`68 × 1,280 × 5 × 1,024 B`）。下表严格区分**同型号文献参考值（GAPS Table 4）**与**同卡实测开源基线**：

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
| **SM3 Multi-Block (425 MiB)** | 252.01 Gbps *(firefrogliu, 同卡实测)* | **3,075.08 Gbps** | **12.20×** | 1.159 | 0.074% |
| **SM3 64B Block (64 MiB)** | 252.01 Gbps *(firefrogliu, 同卡实测)* | **2,700.51 Gbps** | **10.72×** | 0.199 | 0.566% |
| **SM4-CTR (0-BC 32KB)** | 1,203.32 Gbps *(caixianzhang CTR, 同卡实测)* | **1,763.24 Gbps** | **1.47×** | 0.526 | 0.107% |

> **口径说明**：（1）Tier-1 SM2 摘要签名预生成设备端摘要/nonce、使用 5.00 GiB（5,124 MiB）`w=24` 固定表并复用密钥预处理逆元，与 2.1 节主机端完整消息签名口径不同；（2）`caixianzhang/SM4-GCM` 仅测其共享内存 SM4-CTR 内核（不含 GHASH）；（3）与 GAPS Table 4 的文献比值仍受批大小、预计算表与频点差异影响。

### 2.3 RTX 5060 Ti Tier-1/Tier-2 实测与经验 Roofline 参考（`v12.2`）

在 16 GB RTX 5060 Ti（`sm_120`, CUDA 13.2.78）上运行 `bench_all --runs 10 --json benchmarks/results/v12_2_bench_all_5060ti.jsonl`，实际路径为 `G1-w26`（8,625 MiB / 8.42 GiB）、`G2-w26+J12`（11,795 MiB / 11.52 GiB）、`GT26J`（14,237 MiB / 13.90 GiB）与 `360 MiB` SM3 Multi-Block，全部 30 项算子与 `v12.0` 矩阵偏差均 `<= 0.51%`（SM2 Sign `263.7M op/s`、SM2 Verify `11.28M op/s`、SM3 Multi-Block `2,836.4 Gbps`、SM4-CTR BS32 `1,493.9 Gbps`、SM9 Pairing `1.469M op/s`、G2 fixed PM `69.10M op/s`、GT fixed Exp `33.82M op/s`）。

> **经验 Roofline 说明**：此前 `v12.0` 文档曾在 30 项算子中选取 24 项子集对照自定义经验上限（均值 `95.35%`，未计入完整填充 SM3、SM4-CTR 0-BC、SM4-ECB BS32 及 3 项 Full H1 SM9 行）。由于 G2 PM 标定从 `20.38e9 / 3,785`（`5.384M`）调整为 `21.50e9 / 3,648`（`5.894M`）使该项名义上限抬升 `+9.46%`，该模型仅作内部工程诊断参考，不再作为对外主要评测指标。

---

## 3. 12 款 NVIDIA GPU 单卡实测矩阵（`sm_86`–`sm_120`）

- **完整数据与离线看板**：**[在线交互看板](https://lcy1317.github.io/guomi-gpu/)** · [360 行明细 CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [`docs/index.html`](docs/index.html)
- **说明**：采集自 `v12.0`（Tier-1 CUDA 内核与 `v12.2` 相同），含 7 款裸机与 5 款云端实例（`360/360` 校验通过）。受频点、功耗墙与显存带宽差异影响，`sm_120` 各型号单 SM 吞吐存在 `1.21×–1.31×` 波动；不同宿主机/驱动的 RTX 4090 复测在显存带宽受限内核上也观测到约 9%–13% 差异（计算受限内核为 +2%–5%），因此请使用 `--json` 记录完整硬件与逐轮原始耗时。

| GPU 型号 | 环境 | 架构 / SMs / VRAM | SM3 Multi (同卡) | SM4 最强 (同卡) | SM2 摘要签名 (同卡) | SM2 Verify (同卡) | SM9 Pairing | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | Vast.ai (340W) | `sm_86` · 68 · 10GB | **3,075.1 Gbps** (12.20×) | **1,763.2 Gbps** (1.47×) | **296.7M** (36.1×) | **11.60M** (3.77×) | **0.94M** (5.92× vs GAPS T4) | **0.91M** / `0.89M` |
| **RTX 4060 Ti** | 裸机 | `sm_89` · 34 · 8GB | **2,021.6 Gbps** (8.86×) | **995.9 Gbps** (1.16×) | **150.4M** (29.6×) | **7.38M** (4.11×) | **0.96M** | **0.90M** / `0.88M` |
| **RTX 4070 SUPER** | 裸机 | `sm_89` · 56 · 12GB | **3,227.1 Gbps** (9.09×) | **1,665.2 Gbps** (1.13×) | **274.0M** (27.1×) | **14.34M** (4.28×) | **1.84M** | **1.74M** / `1.70M` |
| **RTX 4080 SUPER** | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,805.1 Gbps** (9.93×) | **2,424.5 Gbps** (1.22×) | **362.6M** (26.1×) | **20.40M** (4.46×) | **2.55M** | **2.43M** / `2.36M` |
| **RTX 4090** | 裸机 | `sm_89` · 128 · 24GB | **6,813.9 Gbps** (12.30×) | **3,597.9 Gbps** (1.17×) | **537.9M** (32.1×) | **29.10M** (4.34×) | **3.80M** | **3.62M** / `3.50M` |
| **RTX 5060** | 裸机 | `sm_120` · 30 · 8GB | **2,146.7 Gbps** (7.17×) | **1,231.2 Gbps** (1.61×) | **224.0M** (39.9×) | **8.99M** (4.30×) | **1.18M** | **1.11M** / `1.08M` |
| **RTX 5060 Ti** | 裸机 | `sm_120` · 36 · 16GB | **2,843.1 Gbps** (8.12×) | **1,494.5 Gbps** (1.60×) | **265.0M** (35.7×) | **11.28M** (4.46×) | **1.47M** | **1.40M** / `1.36M` |
| **RTX 5070** | Vast.ai (200W) | `sm_120` · 48 · 12GB | **3,755.0 Gbps** (6.52×) | **2,056.6 Gbps** (1.63×) | **379.0M** (37.5×) | **15.21M** (4.16×) | **1.97M** | **1.87M** / `1.82M` |
| **RTX 5070 Ti** | 裸机 | `sm_120` · 70 · 16GB | **5,234.5 Gbps** (9.68×) | **2,813.2 Gbps** (1.62×) | **491.0M** (39.2×) | **20.89M** (4.68×) | **2.73M** | **2.57M** / `2.49M` |
| **RTX 5080** | 裸机 | `sm_120` · 84 · 16GB | **5,764.1 Gbps** (8.94×) | **3,221.6 Gbps** (1.56×) | **523.3M** (37.0×) | **23.56M** (4.84×) | **3.05M** | **2.85M** / `2.78M` |
| **RTX 5090** | Vast.ai (600W) | `sm_120` · 170 · 32GB | **11,066.4 Gbps** (11.98×) | **5,734.3 Gbps** (1.71×) | **1,022.2M** (40.8×) | **43.64M** (5.16×) | **5.61M** | **5.44M** / `5.13M` |
| **B200** | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,222.1 Gbps** (2.47×) | **4,648.1 Gbps** (1.81×) | **751.9M** (28.1×) | **24.03M** (2.99×) | **3.45M** | **3.29M** / `3.20M` |

---

## 4. 后端能力矩阵与安全边界

### 4.1 后端能力矩阵

| 后端 | 编译条件 | 可调用能力 | 自动化验证 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| `cuda` | `-DGUOMI_ENABLE_CUDA=ON` | 完整 SM2、SM3、SM4（`CTR128`/`CTR32`, `ECB`）、SM9（`H1`、IBS、IBE-KEM、KA）批量接口 | `test_all`（37 项）、`demo_guomi`、`test_gmssl_interop`（20 项） | **已实现** |
| `cpu` | 始终编译（`ON`/`OFF`） | `sm3_cpu`、`sm4_set_key_cpu`、`sm4_ecb_block_cpu`、`sm4_ctr_init`、SM2 `compute_za_cpu`、`compute_msg_digest_cpu`、严格 DER 编解码 | `test_cpu_smoke`（CTest） | **参考辅助** |
| `opencl` | Stub 编译 | `is_available()` 返回 `false` | `test_all` 探测 | 计划中 |
| `kuda` | `main` 为 Stub；实验分支见 `KUDA` | `main` 上 `is_available()` 返回 `false` | `test_all` 探测 | 计划中 |

### 4.2 工程安全契约与已知边界

- **敏感缓冲 RAII 清理**：主机临时随机标量（`h_k`、`h_r`）、SM4 轮密钥（`rk_arg`）及设备敏感缓冲（`CudaBuffer(..., true)`）均由 RAII 守卫（`SecureZeroGuard`、`SecureByteVector`）管理，任意错误返回路径均确保清零。
- **SM4 流式失败原子性与并发约束**：不同线程可并发操作各自的 `Sm4CtrState` 实例；共享同一实例需外部同步。遇到非法参数、计数溢出或 D2H 前的 CUDA 失败时，`sm4_ctr_crypt_cuda` 保证 `Sm4CtrState` 与输出缓冲（含原地 `in == out`）保持未修改状态。
- **侧信道与协议范围**：尽管 `divsteps2` 为常量时间模逆，但 SM2 梳表查表与整体 GPU 公开 API **尚未**经过形式化常量时间或物理侧信道评估；SM4-GCM/CCM（RFC 8998 TLS 1.3 必需）与 SM2 密钥交换尚未实现。

---

## 5. 许可证、推荐引用与参考文献

- **开源许可**：采用标准 **[MIT License](LICENSE.txt)**（与 [`LICENSE`](LICENSE) 一致）。
- **推荐引用**：若在学术论文或评测中使用 OpenSMX（`guomi-gpu`），建议引用本仓库（`https://github.com/lcy1317/guomi-gpu`，版本 `v12.2`）。

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Q. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO 22(3), Article 84, pp. 84:1–84:27 (2025). https://doi.org/10.1145/3736176
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES 2019(3), 340–398 (2019).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation 82(281), 555–579 (2013); K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO 2003, pp. 349–365.
5. 中国国家标准：**GB/T 32905-2016**（SM3）· **GB/T 32907-2016**（SM4）· **GB/T 17964-2021**（工作模式）· **GB/T 32918.2-2016**（SM2 数字签名）· **GB/T 38635.2-2020**（SM9）。
