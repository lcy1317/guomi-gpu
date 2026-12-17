# OpenSMX (`guomi-gpu`)

**简体中文** | [English](README_EN.md)

面向 ISO/IEC 与 GB/T 国家密码标准（**SM2 / SM3 / SM4 / SM9**）的 C++17 / CUDA 批量密码计算库，提供 CUDA GPU 后端、常驻编译的 CPU 参考辅助函数（`SM3`、`SM4` 块运算与 CTR 初始化、`SM2` $Z_A$ 及严格 ITU-T X.690 DER 编解码）和主机端可调用批量 API（`OpenCL` / `KUDA` 预留 HAL Stub，标注 `[Planned]`）。

- **当前版本**：`v12.3`（历史版本见 [`v12.2`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.2)、[`v12.1`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.1) 与 [`v12.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.0)） · **开源许可**：[MIT License](LICENSE.txt)（[`LICENSE`](LICENSE)）
- **已验证工具链**：
  - `sm_120`（RTX 5060 Ti, 16 GB）：**CUDA 13.2.78** + GCC 13.3 + CMake ≥ 3.18
  - `sm_89`（RTX 4090, 24 GB）：**CUDA 12.9.86** + CMake ≥ 3.18 *（注：CUDA 12.9.86 的 `ptxas` 编译 `sm9_api_cuda.cu` 的 `sm_120` 目标时会触发段错误，因此默认 CMake 在 CUDA `< 13.0` 时选择 `80;86;89;90`，在 CUDA `>= 13.0` 时选择 `80;86;89;90;100;120`，显式传入 `-DCMAKE_CUDA_ARCHITECTURES` 时始终尊重用户配置。）*
  - 纯 CPU 构建（`-DGUOMI_ENABLE_CUDA=OFF`）：无需 CUDA Toolkit 即可编译链接并通过 CTest `cpu_smoke` 与 `baseline_comparator_controls`。
- **合规验证与跨库互操作**：CUDA 构建默认向 CTest 注册 `cpu_smoke`、`baseline_comparator_controls`（13 项基线比对器负对照）、`compliance_all` 与 `integration_demo`；开启可选依赖后新增 `gmssl_interop`（[GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) 共 `20` 项协议互操作、编码与负例拒绝检查）与 `openssl_diff`（OpenSSL 3.x 独立跨库差分测试）。`test_all` 内部共执行 `37` 项检查（`7` SM2 + `5` SM3 + `8` SM4 + `17` SM9，含 `2` 项高显存 SM9 预计算表检查，显存不足时显式输出 `PASS`/`SKIP`/`FAIL` 计数）。
- **主机端到端 Tier-3 实测（RTX 5060 Ti, `v12.3`，3 独立进程中位数）**：SM2 64B 原文批量签名 **`6.77M op/s`**（区间 `6.35M–6.79M`，`N=4,096`，中位批时延 `0.60 ms`，单条 `N=1` 为 `297.1 µs`）、验签 **`4.56M op/s`**，完整填充 1 KiB SM3 达 **`84.79 Gb/s`**（区间 `83.38–101.43 Gb/s`，`N=65,536`）；同主机 1 KiB SM3 配对实验中，相对 8 核绑核 OpenSSL 3 的首次中位交叉区间为 **`N=256–512`**。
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

# 3. 性能基准与结构化 JSONL 日志输出（先完成验证再写入记录；写盘或路径错误返回非零）
./build/bench_all --runs 10 --json bench_all.jsonl
./build/bench_e2e --runs 10 --json bench_e2e.jsonl
./build/bench_e2e --cold sm2_keygen --json cold.jsonl  # sm3|sm4_ctr|sm4_ecb|sm2_keygen|sm9_{ibs,ibe,ka}_keygen
python3 scripts/compare_baselines.py --jsonl bench_all.jsonl --gpu-short "RTX 5060 Ti"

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

#    三进程配对 SM3 交叉实验（共 1,287 行；请按本机物理 CPU 拓扑调整 OMP_PLACES 首核编号）
export OMP_PROC_BIND=true OMP_PLACES="{0}:8:1" OMP_WAIT_POLICY=ACTIVE
./build_ext/bench_crossover --mode paired_sm3 --threads 8 --proc 1 --reps 11 --csv paired_sm3.csv
for p in 2 3; do
  ./build_ext/bench_crossover --mode paired_sm3 --threads 8 --proc "$p" --reps 11 \
    --csv paired_sm3.csv --append --no-header
done
python3 scripts/verify_paired_csv.py paired_sm3.csv

#    SM2 / SM9-IBS 批量延迟扫描（含逐次原始耗时导出与每轮计时外校验）
./build_ext/bench_crossover --mode batch_sweep --reps 31 \
  --csv batch_sweep.csv --raw-csv batch_sweep_raw.csv
```

---

## 2. 性能实测与测量口径

所有基准严格区分为三层口径：
- **Tier 1（`bench_all`）**：显存驻留纯内核吞吐（不含 PCIe 传输；预计算表在计时外构建并单独报告表体积与构建耗时）。
- **Tier 2（`bench_all`）**：显存驻留完整标准流程（含 SM3 填充及 SM9 完整 `H1/H2/KDF`；明确区分公钥点缓存与计时内从零计算 `Full H1+P/QB`）。
- **Tier 3（`bench_e2e`、`bench_crossover`）**：主机到主机公开 C++17 API 端到端调用（含 PCIe H2D/D2H、同步及所需 OS CSPRNG）。公开 API **不在调用间常驻多 GB 基准表**（SM2 使用 15.94 KiB 编译期 comb 表；SM9 在调用内按操作动态启用瞬态小表并在返回前释放：IBS 签名在 `n >= 16` 启用 GT 表，IBS 验签在 `n >= 16` 启用 GT 表并在 `n >= 32` 另启用 P2 表，IBE 封装在 `n >= 16` 启用 GT 表并在 `n >= 32` 另启用 P1 表）。输入去重、CPU 参考核对与篡改拒绝检查严格位于**计时窗口之外**，且 JSONL 记录**仅在校验完成后提交**，如实记录 `verified`、`verify_method`、`n_checked`、`n_roundtrip_checked`、`tamper_checked` 与 `includes_csprng`。

### 2.1 RTX 5060 Ti Tier 3：主机端到端公开 API（`v12.3`，3 独立进程中位数，每进程 10 轮稳态 `steady_clock`）

原始逐进程与逐轮 JSONL 归档于 [`benchmarks/results/v12_3_bench_e2e_5060ti.jsonl`](benchmarks/results/v12_3_bench_e2e_5060ti.jsonl)（90 行 = 3 进程 × 30 项）。下表吞吐与单条摊销基于各进程批均值，单条列为独立 `N=1` 工作负载进程中位数；单进程 10 轮下最近秩 p95 即样本最大值。

| 端到端任务（公开 API） | 批量规模 ($N$) | 中位 / p95 (ms) | 单条摊销 (µs) | 单条 $N=1$ (µs) | 3 进程中位吞吐（区间） | CV |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **SM3 完整消息含填充** (`hash_messages_batch_cuda`) | `65,536 × 1 KiB` | `6.30 / 6.51` | `0.097` | `79.4` | **84.79 Gb/s** *(83.38–101.43)* | `6.38%` |
| **SM4-CTR128 流式** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M 块) | `11.44 / 11.64` | `0.0027` | `54.0` *(1 KiB)* | **46.68 Gb/s** *(46.51–53.72)* | `2.10%` |
| **SM4-ECB 标准** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M 块) | `11.28 / 11.53` | `0.0027` | `53.3` *(1 KiB)* | **47.38 Gb/s** *(47.29–52.50)* | `1.40%` |
| **SM2 原文签名 64B（Raw）** (`sign_messages_batch_cuda`) | `4,096 × 64 B` | `0.60 / 0.63` | `0.148` | `297.1` | **6.77M op/s** *(6.35M–6.79M)* | `1.77%` |
| **SM2 原文验签 64B（Raw）** (`verify_messages_batch_cuda`) | `4,096 × 64 B` | `0.90 / 0.93` | `0.219` | `754.9` | **4.56M op/s** *(4.55M–4.56M)* | `1.49%` |
| **SM2 原文签名 + DER** | `4,096 × 64 B` | `0.73 / 0.75` | `0.179` | `293.6` | **5.60M op/s** *(5.57M–5.68M)* | `1.25%` |
| **SM2 DER + 原文验签** | `4,096 × 64 B` | `0.94 / 0.94` | `0.229` | `755.6` | **4.37M op/s** *(4.37M–4.38M)* | `0.39%` |
| **SM9-IBS KeyGen** | `1,024` 独立 ID | `1.16 / 1.18` | `1.137` | `693.0` | **879.8K op/s** *(877.3K–881.1K)* | `0.62%` |
| **SM9-IBS Sign** | `1,024 × 64 B` | `8.69 / 8.71` | `8.487` | `9,454.5` | **117.8K op/s** *(117.8K–117.9K)* | `0.11%` |
| **SM9-IBS Verify** *（含 $G_2$ 检）* | `1,024 × 64 B` | `14.50 / 14.63` | `14.174` | `15,343.4` | **70.6K op/s** *(70.5K–70.6K)* | `0.32%` |
| **SM9-IBE KEM Encap** | `1,024` (32B key) | `9.02 / 9.04` | `8.807` | `9,482.5` | **113.5K op/s** *(113.5K–113.6K)* | `0.15%` |
| **SM9-IBE KEM Decap** *（含 $G_2$ 检）* | `1,024` (32B key) | `5.82 / 5.85` | `5.686` | `5,915.5` | **175.9K op/s** *(175.8K–176.0K)* | `0.15%` |
| **SM9-KA MsgExch** | `1,024` 独立 ID | `1.74 / 1.75` | `1.702` | `1,238.1` | **587.4K op/s** *(586.5K–589.7K)* | `0.20%` |
| **SM9-KA SKeyGen（发起方，$G_2$ 检）** | `1,024` (32B key) | `16.99 / 17.16` | `16.555` | `17,150.2` | **60.4K op/s** *(60.3K–60.6K)* | `0.72%` |
| **SM9-KA SKeyGen（响应方，$G_2$ 检）** | `1,024` (32B key) | `16.84 / 16.96` | `16.461` | `17,403.3` | **60.7K op/s** *(60.7K–60.8K)* | `0.28%` |

- **全新进程真冷启动（3 进程中位数与区间，归档于 [`benchmarks/results/v12_3_cold_5060ti.jsonl`](benchmarks/results/v12_3_cold_5060ti.jsonl)，含 CUDA 上下文初始化，全项 PASS）**：`sm3` `87.54 ms` (`86.77–90.26`) · `sm4_ctr` `94.05 ms` (`91.58–94.28`) · `sm4_ecb` `93.41 ms` (`91.51–94.78`) · `sm2_keygen` `93.43 ms` (`92.49–104.58`) · `sm9_ibs_keygen` `120.81 ms` (`118.26–136.03`) · `sm9_ibe_keygen` `118.56 ms` (`118.36–119.83`) · `sm9_ka_keygen` `119.83 ms` (`118.19–120.22`)。
- **同主机配对 CPU-vs-GPU SM3 交叉实验（[`benchmarks/results/v12_3_paired_sm3_5060ti.csv`](benchmarks/results/v12_3_paired_sm3_5060ti.csv)，1,287 行 = 3 进程 × 13 批量 × 11 轮 × 3 方法，RTX 5060 Ti + Core Ultra 7 265K 8 性能核 0–7 绑核，`OMP_WAIT_POLICY=ACTIVE`，OpenSSL 3.0.13）**：在每次配对试验内计算 `CPU_us / GPU_us` 并取 33 次试验的逐对比值中位数。`N <= 256` 时 8 线程 OpenSSL 更快（`N=256` 为 `68.8 µs` vs `114.5 µs`，GPU 胜 `0/33`）；首次中位交叉区间为 **`N=256–512`**（`N=512` 为 `137.9 µs` vs `148.0 µs`，GPU 胜 `29/33`，逐对中位倍率 `1.05×`）；`N >= 1,024` 起 GPU 胜 `33/33`（`N=1,024` 为 `1.61×`），本组所测离散批量中观测到的最大逐对中位倍率为 **`2.87×`（`N=8,192`）**，`N=65,536` 为 `2.53×`（相对单线程 CPU `19.09×`）。注：分页主机内存 H2D 吞吐受宿主机内存带宽与调度状态影响显著，同一平台不同时段下 SM3 T3 曾在 `83–107 Gb/s` 区间波动。
- **批量延迟扫描与 SM9 瞬态表门槛（[`benchmarks/results/v12_3_batch_sweep_5060ti.csv`](benchmarks/results/v12_3_batch_sweep_5060ti.csv) 与逐次原始样本 [`v12_3_batch_sweep_raw_5060ti.csv`](benchmarks/results/v12_3_batch_sweep_raw_5060ti.csv)）**：SM2 64B 签名由 `N=1` 的 `297.2 µs`（p95 `307.3 µs`）至 `N=4,096` 仅增至 `596.2 µs`（p95 `604.1 µs`，摊销 `0.146 µs/条`）；SM9-IBS 签名在 `n=16` 触发瞬态 GT 表后由 `N=15` 的 `10.19 ms` 降至 `N=16` 的 `8.54 ms`（`-16.2%`），而在 `N=31 -> 32` 保持平稳（`8.55 ms`）。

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

### 2.3 RTX 5060 Ti Tier-1/Tier-2 复测（`v12.3`）

在 16 GB RTX 5060 Ti（`sm_120`, CUDA 13.2.78）上运行 `bench_all --runs 10 --json benchmarks/results/v12_3_bench_all_5060ti.jsonl`，实际执行 `G1-w26`（8,625 MiB / 8.42 GiB，门槛总显存 `>= 11,264 MiB`）、`G2-w26+J12`（11,795 MiB / 11.52 GiB，门槛可用显存 `>= 13,200 MiB` = `12.89 GiB`）、`GT26J`（14,237 MiB / 13.90 GiB，门槛可用显存 `>= 14,400 MiB` = `14.06 GiB`）与 `360 MiB` SM3 Multi-Block，全部 30 项共同算子与 `v12.0` 归档矩阵偏差均 `<= 0.84%`（SM2 Sign `266.5M op/s`、SM2 Verify `11.29M op/s`、SM3 Multi-Block `2,853.6 Gbps`、SM4-CTR BS32 `1,493.0 Gbps`、SM9 Pairing `1.476M op/s`、G2 fixed PM `69.42M op/s`、GT fixed Exp `34.00M op/s`）。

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
- **敏感缓冲 RAII 清理与 SM4 原子性**：主机临时随机标量、SM4 轮密钥及设备敏感缓冲均由 RAII 守卫自动清零；`sm4_ctr_crypt_cuda` 独立 `Sm4CtrState` 线程安全，遇参数错误、计数溢出或 D2H 前 CUDA 失败时保持状态与输出缓冲（含原地 `in == out`）不变。
- **已知边界**：整体 GPU 公开 API **尚未**经过形式化常量时间或物理侧信道评估；SM4-GCM/CCM（RFC 8998 TLS 1.3 必需）与 SM2 密钥交换尚未实现。

---

## 5. 许可证、推荐引用与参考文献

- **开源许可**：采用标准 **[MIT License](LICENSE.txt)**（与 [`LICENSE`](LICENSE) 一致）。
- **推荐引用**：若在学术论文或评测中使用 OpenSMX（`guomi-gpu`），建议引用本仓库（`https://github.com/lcy1317/guomi-gpu`，版本 `v12.3`）。

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Q. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO 22(3), Article 84, pp. 84:1–84:27 (2025). https://doi.org/10.1145/3736176
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES 2019(3), 340–398 (2019).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation 82(281), 555–579 (2013); K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO 2003, pp. 349–365.
5. 中国国家标准：**GB/T 32905-2016**（SM3）· **GB/T 32907-2016**（SM4）· **GB/T 17964-2021**（工作模式）· **GB/T 32918.2-2016 / 32918.5-2017**（SM2 数字签名）· **GB/T 38635.2-2020 / GM/T 0044.5-2016**（SM9）。
