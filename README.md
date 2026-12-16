# guomi-gpu

**简体中文** | [English](README_EN.md)

> **开源与署名声明**：本项目供有 SM（国密）计算优化需求的人使用，基于 [MIT License](LICENSE) 开源。任何使用、修改、集成或再分发**不得声称自研**，必须明确标注原始来源（`guomi-gpu` / `lcy1317`）并保留原始版权与许可声明。

面向国密核心算法（**SM2 / SM3 / SM4 / SM9**）的高性能 GPU 加速框架，提供 **CUDA** 主力后端、**KUDA** 跨硬件 Driver API 后端（基于 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos.projects/tree/main/kuda)，纯 KUDA 构建**零 `libcudart` 依赖**，支持外部卡 BSP 与 `.kfatbin`/`.fatbin`/`.cubin` 运行时加载）、**CPU** 参考对拍后端与面向应用集成的 GB/T 标准 C++ 批量 API（`OpenCL` 已预留 HAL 接口，标注 `[待完成]`）。

- **当前版本**：`v12.0` (`KUDA` 分支) · **开源协议**：[MIT License](LICENSE)（内嵌上游 `libkuda` 核心遵循 [Apache-2.0](third_party/kuda/LICENSE)）· **支持架构**：`sm_80 / sm_86 / sm_89 / sm_90 / sm_100 / sm_120` + 外部 KUDA BSP 目标卡
- **合规与验证**：`35/35` 独立 GM/T 标准向量与安全边界测试 PASS（CUDA 与纯 KUDA 均 35/35 全过，含 Wuille-Maxwell `divsteps2`、SM2 零模逆伪造防护与严格 DER、SM9 精确 Frobenius $G_2$ 子群校验与吸收零 `ZZZ==0` 精确 XYZZ、SM4 无锁 `CTR128`/`CTR32`）；内置 `20/20` GmSSL 3.x 跨库双向互操作套件与全量批输出校验
- **核心性能（RTX 5060 Ti, 10 轮静置）**：原生 CUDA 达 v12.0 更严上限 **`95.35%` UB**（24 项去重）/ **`95.51%` UB**（25 项兼容）；**纯 KUDA 后端（零 `libcudart`）全 32 项算子几何平均达原生 CUDA 的 `99.90%`（区间 `98.35%–101.57%`），达成 `95.27%` / `95.40%` UB**（SM2 Sign `267.96M op/s`、Pairing `1.474M op/s`、SM3 Multi-Block `2,842.48 Gbps`、SM4-ECB `1,502.15 Gbps`、SM4-CTR BS32 `1,486.17 Gbps`）
- **全域实测矩阵**：全部 **12 款 GPU**（**7 款自有裸机 + 5 款 Vast.ai 云端参考**）均已统一升级至 **`v12.0`** 完成 `360/360` 全算子实测与 `35/35` 合规校验；含同款 **RTX 3080 (`sm_86`, 68 SMs)** 直接同卡对拍 GAPS 论文 Table 4（Pairing **`5.92×`**，GT fixed **`31.54×`**）· **[在线交互看板](https://lcy1317.github.io/guomi-gpu/)**

---

## 1. 快速开始

```bash
export PATH=/usr/local/cuda/bin:$PATH

# 1. 编译：默认同时启用 CUDA + KUDA 双后端（运行时可通过 --backend / GUOMI_GPU_BACKEND 切换）
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 1b. 纯 KUDA 构建（完全不链接 libcudart，仅通过上游 libkuda + BSP 驱动执行）
cmake -B build_kuda -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_KUDA=ON -DGUOMI_KUDA_ARCHITECTURES=120
cmake --build build_kuda -j$(nproc)
ldd ./build_kuda/bench_all   # 确认零 libcudart 依赖

# 1c. 外部硬件卡 / EwokOS KUDA BSP 部署（支持运行时替换 .kfatbin/.fatbin/.cubin）
#   cmake -B build_ext -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_KUDA=ON \
#         -DGUOMI_KUDA_EMBED_MODULES=OFF \
#         -DGUOMI_KUDA_EXTERNAL_DIR=/path/to/ewokos/kuda \
#         -DGUOMI_KUDA_BSP_LIB=/path/to/libkudabsp.a
#   GUOMI_KUDA_MODULE_DIR=/path/to/card_modules ./build_ext/test_all

# 2. 标准合规与安全边界测试（35 项）+ 应用集成示例
./build_kuda/test_all
./build_kuda/demo_guomi

# 3. 性能基准：Tier-1/2 内核与协议 + Tier-3 主机端到端 + 全新进程真冷启动
./build/bench_all --backend kuda --runs 10    # 或直接运行 ./build_kuda/bench_all --runs 10
./build_kuda/bench_e2e --runs 10
./build_kuda/bench_e2e --cold sm2_keygen      # 可选: sm3|sm4_ctr|sm4_ecb|sm2_keygen|sm9_{ibs,ibe,ka}_keygen

# 4. （可选）GmSSL 3.x 双向跨库互操作测试套件
cmake -B build -DGUOMI_GMSSL_DIR=/path/to/GmSSL
cmake --build build --target test_gmssl_interop -j$(nproc)
./build/test_gmssl_interop
```

---

## 2. 性能实测（RTX 5060 Ti `sm_120`, v12.0）

性能按三层口径分别报告：
- **Tier 1**：显存驻留纯内核吞吐（`bench_all`）。
- **Tier 2**：显存驻留完整标准流程（含 SM3 填充、SM9 完整 `H1/H2/KDF`；透明区分缓存公钥点 `cached P_ver/Q_B` 与计时内从零计算 `Full H1+P/QB`）。
- **Tier 3**：主机到主机公开 API 端到端（`bench_e2e`，含 OS CSPRNG、H2D/D2H、同步与编解码，**0 MB 常驻预计算表**，强制运行时去重断言与篡改拒绝校验）。

> **口径说明**：GAPS 论文 (*Cybersecurity* 2024) 实验硬件为 **RTX 3080 (10GB, 68 SMs)**，其 **Table 4** 为底层椭圆曲线与配对原语、**Table 2** 为含主机分配与 PCIe 的完整协议端到端请求（Table 1 为开销分析、Table 3 为硬件配置）。为消除跨代硬件差异，**SM9 与 GAPS 论文的同卡直比结果已由下方 2.2 节同款 RTX 3080 (`sm_86`, 68 SMs) 实测替代作为论文对照基准**；2.1 节保留 RTX 5060 Ti 10 轮静置理论上限 (`% of UB`) 完整评估，不对 SM9 协议方案混算跨口径倍率。SM4-CTR BS32 对照两个基线，均值同时报告 24 项去重与 25 项兼容结果；SM4-GCM 尚未实现。

### 2.1 RTX 5060 Ti Tier 1 / Tier 2：理论上限达成度与同卡基线（10 轮均值）

| 算法族 | 算子与测量边界 | 开源 / 论文参考 | **v12.0 实测** | v12 严标 `UB` | `% of UB` | 倍率参考 | CV |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 原语** | **Pairing `e(P1, P2)`** *(Tier-1, 奇偶分轨 + 6-mul `exp_t`)* | 158,991.15 op/s *(GAPS T4, 3080)* | **1,469,159 op/s** | 1,512,913 op/s | **97.11%** | 9.24× *(跨卡; 3080 同卡见 2.2)* | 0.027% |
| **SM9 原语** | **G1 PM (GLV, L2 驻留表)** *(Tier-1)* | 2,585,631 op/s *(GAPS T4, 3080)* | **12,589,810 op/s** | 13,337,469 op/s | **94.39%** | 4.87× *(跨卡; 3080 同卡见 2.2)* | 0.009% |
| **SM9 原语** | **G1 fixed PM (`w=26`, 256b LDG)** *(Tier-1)* | 26,870,531 op/s *(GAPS T4, 3080)* | **200,292,692 op/s** | 211,406,096 op/s | **94.74%** | 7.45× *(跨卡; 3080 同卡见 2.2)* | 0.238% |
| **SM9 原语** | **G2 PM (GLS, `G2JacW` + 奇偶分轨)** *(Tier-1)* | 633,403 op/s *(GAPS T4, 3080)* | **5,728,952 op/s** | 5,893,640 op/s | **97.21%** | 9.04× *(跨卡; 3080 同卡见 2.2)* | 0.177% |
| **SM9 原语** | **G2 fixed PM (`w26+J12`, 256b LDG)** *(Tier-1)* | 5,189,675 op/s *(GAPS T4, 3080)* | **69,337,850 op/s** | 69,850,552 op/s | **99.27%** | 13.36× *(跨卡; 3080 同卡见 2.2)* | 0.133% |
| **SM9 原语** | **GT Exp (GLS, 融合 Torus)** *(Tier-1)* | 313,821 op/s *(GAPS T4, 3080)* | **3,445,926 op/s** | 3,730,696 op/s | **92.37%** | 10.98× *(跨卡; 3080 同卡见 2.2)* | 0.057% |
| **SM9 原语** | **GT fixed Exp (`GT26J` 融合 OCC=12)** *(Tier-1)* | 936,095 op/s *(GAPS T4, 3080)* | **33,932,534 op/s** | 38,949,275 op/s | **87.12%** | 36.25× *(跨卡; 3080 同卡见 2.2)* | 0.396% |
| **SM9 协议** | **SM9-IBS KeyGen** *(Tier-2)* | 2,038,071 op/s *(GAPS T2)* | **178,226,265 op/s** | 188,266,200 op/s | **94.67%** | *跨口径* | 0.049% |
| **SM9 协议** | **SM9-IBS Sign** *(Tier-2, 完整 384B H2)* | 248,240 op/s *(GAPS T2)* | **9,188,999 op/s** | 10,170,293 op/s | **90.35%** | *跨口径* | 0.015% |
| **SM9 协议** | **SM9-IBS Verify (cached `P_ver`)** *(Tier-2)* | 88,025 op/s *(GAPS T2)* | **1,400,741 op/s** | 1,454,373 op/s | **96.31%** | *跨口径* | 0.014% |
| **SM9 协议** | **SM9-IBS Verify (Full `H1+P`)** *(Tier-2, 另列)* | 88,025 op/s *(GAPS T2)* | **1,355,902 op/s** | — | — | *跨口径* | 0.038% |
| **SM9 协议** | **SM9-IBE KeyGen** *(Tier-2)* | 550,718 op/s *(GAPS T2)* | **66,447,817 op/s** | 67,124,571 op/s | **98.99%** | *跨口径* | 0.030% |
| **SM9 协议** | **SM9-IBE KEM Encap (cached `Q_B`)** *(Tier-2)* | 238,001 op/s *(GAPS T2)* | **9,178,325 op/s** | 10,189,573 op/s | **90.08%** | *跨口径* | 0.027% |
| **SM9 协议** | **SM9-IBE KEM Encap (Full `H1+QB`)** *(Tier-2, 另列)* | 238,001 op/s *(GAPS T2)* | **8,219,592 op/s** | — | — | *跨口径* | 0.033% |
| **SM9 协议** | **SM9-IBE KEM Decap** *(Tier-2, 完整 KDF)* | 148,261 op/s *(GAPS T2)* | **1,463,233 op/s** | 1,512,274 op/s | **96.76%** | *跨口径* | 0.026% |
| **SM9 协议** | **SM9-KA KeyGen** *(Tier-2)* | 550,348 op/s *(GAPS T2)* | **66,479,033 op/s** | 67,124,571 op/s | **99.04%** | *跨口径* | 0.237% |
| **SM9 协议** | **SM9-KA MsgExch (cached `Q_B`)** *(Tier-2)* | 1,137,015 op/s *(GAPS T2)* | **12,589,195 op/s** | 13,337,469 op/s | **94.39%** | *跨口径* | 0.013% |
| **SM9 协议** | **SM9-KA MsgExch (Full `H1+QB`)** *(Tier-2, 另列)* | 1,137,015 op/s *(GAPS T2)* | **11,654,498 op/s** | — | — | *跨口径* | 0.013% |
| **SM9 协议** | **SM9-KA SKeyGen** *(Tier-2, 双边 KDF)* | 77,997 op/s *(GAPS T2)* | **986,724 op/s** | 1,050,010 op/s | **93.97%** | *跨口径* | 0.052% |
| **SM2 曲线** | **SM2 Sign** *(Tier-1, 奇偶分轨 + R64 延迟进位, 1.18M 独立密钥)* | 7,431,141 op/s *(gECC)* | **265,040,411 op/s** | 269,342,981 op/s | **98.40%** | **35.67×** | 0.182% |
| **SM2 曲线** | **SM2 Verify** *(Tier-1, 零模逆+伪造防护)* | 2,529,196 op/s *(gECC)* | **11,284,824 op/s** | 11,541,652 op/s | **97.77%** | **4.46×** | 0.028% |
| **SM2 曲线** | **SM2 Fixed PMul** *(Tier-1, `w=24` 5.12GB, 256b LDG)* | 6,144,491 op/s *(gECC)* | **262,901,251 op/s** | 276,926,270 op/s | **94.94%** | **42.79×** | 0.114% |
| **SM2 曲线** | **SM2 Unknown PMul** *(Tier-1, L2 驻留表)* | 3,932,695 op/s *(gECC)* | **11,785,967 op/s** | 12,089,066 op/s | **97.49%** | **3.00×** | 0.012% |
| **SM3 杂凑** | **SM3 64B 整块压缩 (64 MiB)** *(Tier-1, 256b evict-first)* | 350.27 Gbps *(firefrogliu)* | **2,117.91 Gbps** | 2,269.65 Gbps | **93.31%** | **6.05×** | 0.690% |
| **SM3 杂凑** | **SM3 多块合并压缩 (360 MiB)** *(Tier-1, 双常数纯 UR + FMA-SS1)* | 350.27 Gbps *(firefrogliu)* | **2,843.06 Gbps** | 3,028.68 Gbps | **93.87%** | **8.12×** | 0.135% |
| **SM3 完整** | **SM3 完整消息含填充 (1024B × 256K)** *(Tier-2, 另列)* | 350.27 Gbps *(firefrogliu)* | **1,037.87 Gbps** | — | — | **2.96×** | 0.117% |
| **SM4 分组** | **SM4-CTR BS32 (108 MiB)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,494.45 Gbps** | 1,507.33 Gbps | **99.15%** | **1.60×** | 0.143% |
| **SM4 分组** | **SM4-ECB 0-BC (108 MiB, 256b LDG/STG)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,479.00 Gbps** | 1,527.84 Gbps | **96.80%** | **1.58×** | 0.150% |
| **SM4 分组** | **SM4-CTR BS32 对照 Const 基线** *(去重计入上行)* | 54.87 Gbps *(BESTICSP)* | **1,494.45 Gbps** | 1,507.33 Gbps | **99.15%** | **27.24×** | 0.143% |
| **汇总** | **24 项去重独立算子 / 25 项兼容均值（全项 ≤100%）** | — | **v12.0** | — | **95.35% / 95.51%** | **8.08×** *(15 项)* | — |

> **v12.0 更严理论上限 (`UB`) 重标定说明**：v12.0 通过**奇偶分轨（Even/Odd Parity-Split）大数乘/平方/约减**、**SM2 R64 延迟进位**、**Blackwell 256-bit `L2::evict_first` / `L1::no_allocate`**、**L2 驻留 16-项预计算表**、**融合 `OCC=12` GT Torus** 与**双常数纯 `UR` FMA-SS1 SM3**，全面抬升实测吞吐并**同步收紧硬件与算法天花板（零放宽）**：`SM9 FpM-eq: 20.38 → 21.50 Gmul/s`（+5.5%）、`SM2 FpM-eq: 32.50 → 33.39 Gmul/s`（+2.7%）、`G2 PM: 3,785 → 3,648 M-eq`（20-MR 延迟混加 + 8-MR 预计算）、`KeyGen 标量准备: 14.0 → 12.5 M-eq`（`LOP3/SHF = 6.359 TOPS` 与 `GDDR7 = 425.56 RO / 381.96 RW GB/s` 不变）。在更严 v12 尺下，**24/24 算子全部严格 ≤100%**（区间 `87.12%–99.27%`），24 项去重综合达 **`95.35%`** / 25 项兼容 **`95.51%`**（沿用 v11 基线尺达 `99.47% / 99.46%`）。

### 2.2 同卡 RTX 3080 (`sm_86`, 68 SMs) vs GAPS 论文 Table 4 直接对拍（零代差）

为与 GAPS 论文（*Cybersecurity* 2024，Table 3 硬件配置为 **RTX 3080 10GB, 68 SMs**）实现严格同卡对照，在同款 10GB 标准 340W **RTX 3080 (`sm_86`, 68 SMs, CUDA 12.8)** 上完成全量 `v12.0` 实测（`35/35` 合规 PASS + 全批验证 PASS）：

| SM9 核心原语 (Tier-1) | GAPS Table 4 (RTX 3080, 68 SMs) | **guomi-gpu v12.0 (RTX 3080, 68 SMs)** | **同卡实测加速比** | 提升幅度 | 延迟 (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pairing `e(P1, P2)`** | 158,991.15 op/s | **940,585 op/s** | **5.92×** | `+491.6%` | 222.09 | 0.340% |
| **G1 PM (GLV)** | 2,585,630.99 op/s | **15,526,108 op/s** | **6.00×** | `+500.5%` | 26.91 | 0.098% |
| **G1 fixed PM (`w=26`)** | 26,870,530.82 op/s | **200,795,759 op/s** | **7.47×** | `+647.3%` | 11.79 | 1.468% |
| **G2 PM (GLS)** | 633,402.68 op/s | **5,748,410 op/s** | **9.08×** | `+807.5%` | 72.68 | 0.047% |
| **G2 fixed PM (`w26+J12`)** | 5,189,675.14 op/s | **65,078,013 op/s** | **12.54×** | `+1154.0%` | 27.82 | 3.319% |
| **GT Exp (GLS)** | 313,821.32 op/s | **4,116,273 op/s** | **13.12×** | `+1211.7%` | 50.75 | 0.347% |
| **GT fixed Exp (`GT26J`)** | 936,094.84 op/s | **29,524,239 op/s** | **31.54×** | `+3054.0%` | 30.66 | 0.516% |

> **同卡 RTX 3080 其余算法族全量实测（详见第 3 节与 360 行 CSV）**：SM2 Sign **`296.7M op/s`**（**`36.13×`** vs 同卡 gECC）、Fixed PMul **`289.3M`**（**`34.94×`**）、Verify **`11.60M`**（**`3.77×`**）；SM3 Multi-Block **`3,075.1 Gbps`**（**`12.20×`** vs 同卡 firefrogliu）；SM4-CTR (0-BC 32KB) **`1,763.2 Gbps`**（**`1.47×`** vs caixianzhang / **`24.64×`** vs BESTICSP）；SM9-IBS Verify Tier-2 **`906.4K / 889.7K op/s`**（cached / Full `H1+P`），全部 `35/35` 与批输出校验 PASS。

### 2.3 RTX 5060 Ti Tier 3：主机到主机端到端（0 MB 常驻表，10 轮均值）

| 端到端任务（公开 API） | 批量规模 | 进程内首调 (`1st`) | 10 轮稳态均值 (`CV%`) | 稳态吞吐 | 单条时延 / 带宽 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **SM3 完整消息含填充** (`hash_messages_batch_cuda`) | `65,536 × 1024B` (64 MiB) | `75.48 ms` | `5.00 ms` (`1.75%`) | **13,111,936 msg/s** | **107.41 Gbps** |
| **SM4-CTR128 流式** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M 块) | `10.36 ms` | `9.75 ms` (`1.57%`) | **430.19 Mblk/s** | **55.06 Gbps** |
| **SM4-ECB 标准** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M 块) | `9.63 ms` | `9.63 ms` (`0.96%`) | **435.66 Mblk/s** | **55.76 Gbps** |
| **SM2 原文签名 Raw 64B** (`sign_messages_batch_cuda`) | `4,096 × 64B` *(独立密钥/ID)* | `0.69 ms` | `0.59 ms` (`0.81%`) | **6,939,304 op/s** | `0.144 µs/op` |
| **SM2 原文验签 Raw 64B** (`verify_messages_batch_cuda`) | `4,096 × 64B` *(独立密钥/ID)* | `1.31 ms` | `0.90 ms` (`1.10%`) | **4,561,162 op/s** | `0.219 µs/op` |
| **SM2 原文签名 + DER** | `4,096 × 64B` *(独立密钥/ID)* | `(warm)` | `0.71 ms` (`0.67%`) | **5,775,484 op/s** | `0.173 µs/op` |
| **SM2 DER + 原文验签** | `4,096 × 64B` *(独立密钥/ID)* | `(warm)` | `0.93 ms` (`0.42%`) | **4,397,877 op/s** | `0.227 µs/op` |
| **SM9-IBS KeyGen** (`sm9_ibs_keygen_batch_cuda`) | `1,024` 独立 ID | `1.46 ms` | `1.17 ms` (`0.57%`) | **877,374 op/s** | `1.140 µs/op` |
| **SM9-IBS Sign** (`sm9_ibs_sign_batch_cuda`) | `1,024 × 64B` | `11.46 ms` | `8.72 ms` (`0.13%`) | **117,490 op/s** | `8.511 µs/op` |
| **SM9-IBS Verify** (`sm9_ibs_verify_batch_cuda`, 含 $G_2$ 检) | `1,024 × 64B` | `16.45 ms` | `14.58 ms` (`0.41%`) | **70,219 op/s** | `14.241 µs/op` |
| **SM9-IBE KEM Encap** (`sm9_ibe_kem_encap_batch_cuda`) | `1,024` (32B key) | `9.75 ms` | `9.04 ms` (`0.22%`) | **113,272 op/s** | `8.828 µs/op` |
| **SM9-IBE KEM Decap** (`sm9_ibe_kem_decap_batch_cuda`, 含 $G_2$ 检) | `1,024` (32B key) | `6.79 ms` | `5.84 ms` (`0.13%`) | **175,250 op/s** | `5.706 µs/op` |
| **SM9-KA MsgExch** (`sm9_ka_msg_exchange_batch_cuda`) | `1,024` 独立 ID | `1.82 ms` | `1.75 ms` (`0.13%`) | **585,808 op/s** | `1.707 µs/op` |
| **SM9-KA Initiator / Responder** (`sm9_ka_session_key_batch_cuda`, 含 $G_2$ 检) | `1,024` (32B key) | `18.01 ms` / `(warm)` | `16.95` / `16.96 ms` | **60,424 / 60,394 op/s** | `16.55 / 16.56 µs/op` |

> **全新进程真冷启动（`./build/bench_e2e --cold <op>`，含 CUDA 上下文初始化，均 PASS）**：`sm3` `86.43 ms` · `sm4_ctr` `87.83 ms` · `sm4_ecb` `85.78 ms` · `sm2_keygen` `94.27 ms` · `sm9_ibs_keygen` `118.33 ms` · `sm9_ibe_keygen` `127.13 ms` · `sm9_ka_keygen` `120.01 ms`。

---

## 3. 12-GPU 全域对比与交互看板（全量 v12.0）

- **完整数据与可视化**：**[在线交互对比看板 (`lcy1317.github.io/guomi-gpu`)](https://lcy1317.github.io/guomi-gpu/)** · [360 行明细 CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [本地离线页面 (`docs/index.html`)](docs/index.html)
- **口径标注**：全部 12 款 GPU（**7 款自有裸机 + 5 款 Vast.ai 云端参考**）均已完成 **`v12.0`** 统一实测，覆盖全部 30 项算子（360/360 行均通过 35/35 合规测试与批输出校验，0 缺失项）；标注 `Vast.ai` 的 5 卡受租赁宿主机功耗墙/散热/虚拟化影响，**仅作同实例相对基线倍率及同卡 RTX 3080 对照 GAPS 论文参考**。

| GPU 型号 | 版本 | 测试环境 | 架构 / SMs / VRAM | SM3 Multi (同卡) | SM4 最强 (同卡) | SM2 Sign (同卡) | SM2 Verify (同卡) | SM9 Pairing (vs GAPS T4) | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | `v12.0` | Vast.ai (340W) | `sm_86` · 68 · 10GB | **3,075.1 Gbps** (12.20×) | **1,763.2 Gbps** (1.47×) | **296.7M** (36.1×) | **11.60M** (3.77×) | **0.94M** (**5.92× 同卡**) | **0.91M** / `0.89M` |
| **RTX 4060 Ti** | `v12.0` | 自有实测 | `sm_89` · 34 · 8GB | **2,021.6 Gbps** (8.86×) | **995.9 Gbps** (1.16×) | **150.4M** (29.6×) | **7.38M** (4.11×) | **0.96M** (6.03×) | **0.90M** / `0.88M` |
| **RTX 4070 SUPER** | `v12.0` | 自有实测 | `sm_89` · 56 · 12GB | **3,227.1 Gbps** (9.09×) | **1,665.2 Gbps** (1.13×) | **274.0M** (27.1×) | **14.34M** (4.28×) | **1.84M** (11.58×) | **1.74M** / `1.70M` |
| **RTX 4080 SUPER** | `v12.0` | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,805.1 Gbps** (9.93×) | **2,424.5 Gbps** (1.22×) | **362.6M** (26.1×) | **20.40M** (4.46×) | **2.55M** (16.03×) | **2.43M** / `2.36M` |
| **RTX 4090** | `v12.0` | 自有实测 | `sm_89` · 128 · 24GB | **6,813.9 Gbps** (12.30×) | **3,597.9 Gbps** (1.17×) | **537.9M** (32.1×) | **29.10M** (4.34×) | **3.80M** (23.90×) | **3.62M** / `3.50M` |
| **RTX 5060** | `v12.0` | 自有实测 | `sm_120` · 30 · 8GB | **2,146.7 Gbps** (7.17×) | **1,231.2 Gbps** (1.61×) | **224.0M** (39.9×) | **8.99M** (4.30×) | **1.18M** (7.42×) | **1.11M** / `1.08M` |
| **RTX 5060 Ti** | `v12.0` | 自有实测 | `sm_120` · 36 · 16GB | **2,843.1 Gbps** (8.12×) | **1,494.5 Gbps** (1.60×) | **265.0M** (35.7×) | **11.28M** (4.46×) | **1.47M** (9.24×) | **1.40M** / `1.36M` |
| **RTX 5070** | `v12.0` | Vast.ai (200W) | `sm_120` · 48 · 12GB | **3,755.0 Gbps** (6.52×) | **2,056.6 Gbps** (1.63×) | **379.0M** (37.5×) | **15.21M** (4.16×) | **1.97M** (12.40×) | **1.87M** / `1.82M` |
| **RTX 5070 Ti** | `v12.0` | 自有实测 | `sm_120` · 70 · 16GB | **5,234.5 Gbps** (9.68×) | **2,813.2 Gbps** (1.62×) | **491.0M** (39.2×) | **20.89M** (4.68×) | **2.73M** (17.17×) | **2.57M** / `2.49M` |
| **RTX 5080** | `v12.0` | 自有实测 | `sm_120` · 84 · 16GB | **5,764.1 Gbps** (8.94×) | **3,221.6 Gbps** (1.56×) | **523.3M** (37.0×) | **23.56M** (4.84×) | **3.05M** (19.18×) | **2.85M** / `2.78M` |
| **RTX 5090** | `v12.0` | Vast.ai (600W) | `sm_120` · 170 · 32GB | **11,066.4 Gbps** (11.98×) | **5,734.3 Gbps** (1.71×) | **1022.2M** (40.8×) | **43.64M** (5.16×) | **5.61M** (35.29×) | **5.44M** / `5.13M` |
| **B200** | `v12.0` | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,222.1 Gbps** (2.47×) | **4,648.1 Gbps** (1.81×) | **751.9M** (28.1×) | **24.03M** (2.99×) | **3.45M** (21.70×) | **3.29M** / `3.20M` |

[![guomi-gpu 12-GPU 全域对比看板预览](docs/preview_dashboard.png)](https://lcy1317.github.io/guomi-gpu/)

---

## 4. 公开 API、项目结构与多后端状态

### 4.1 公开 C++ API（示例见 [`examples/demo_guomi.cpp`](examples/demo_guomi.cpp)）
- **SM2**（[`include/guomi_gpu/sm2.h`](include/guomi_gpu/sm2.h)）：摘要级（`sign_digests_batch_cuda` / `verify_digests_batch_cuda`）与原文级（`sign_messages_batch_cuda` / `verify_messages_batch_cuda`，内置 GPU 批量 `ZA+SM3`、8-bit 固定基梳表、无偏 OS CSPRNG、零模逆伪造防护与严格 ITU-T X.690 DER 编解码）。
- **SM3**（[`include/guomi_gpu/sm3.h`](include/guomi_gpu/sm3.h)）：`hash_messages_batch_cuda` 支持任意/混合字节长度批量完整消息哈希（含 `0x80` 与 64 位位长填充）。
- **SM4**（[`include/guomi_gpu/sm4.h`](include/guomi_gpu/sm4.h)）：线程安全 `sm4_ctr_crypt_cuda`（显式区分 `CtrMode::CTR128` 与 `CtrMode::CTR32`，支持任意字节尾部、分段流式状态与计数溢出拦截）及 `sm4_ecb_crypt_cuda`。
- **SM9**（[`include/guomi_gpu/sm9.h`](include/guomi_gpu/sm9.h)）：完整 GB/T 38635.2 `sm9_h1_batch_cuda`、IBS 签验、IBE KEM 封装/解封装（任意 `klen`）与 KA 双边密钥协商，内置常量时间模逆、`t1==0` 拦截与精确 Frobenius $G_2$ 子群校验。

### 4.2 后端状态与目录结构

| 后端 | 目标平台 | 说明 | 状态 |
| :--- | :--- | :--- | :---: |
| `cuda` | NVIDIA GPU (`sm_80..sm_120`) | 奇偶分轨 `mul/sqr/mont_red`、R64 延迟进位、L2 驻留表、融合 `OCC=12` Torus、256-bit `LDG/STG`、双常数纯 `UR` SM3、91-LOP3 BS32 | **已完成** |
| `kuda` | 异构 / 外部加速卡 & Linux NV Driver | 基于上游 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos.projects/tree/main/kuda) `libkuda` Driver API（纯 KUDA 构建零 `libcudart`、142 个短 `extern "C"` 内核、零 `cudaMemcpyToSymbol`、支持 `GUOMI_KUDA_MODULE_DIR` 与外部 BSP）；RTX 5060 Ti 32 项算子几何平均达原生 CUDA **`99.90%`**（`95.27%` UB） | **已完成** |
| `cpu` | x86_64 / ARM64 | SM3/SM4 参考实现及 SM2 `ZA`/DER 主机端辅助对拍 | **已完成** |
| `opencl` | AMD / Intel / ARM GPU | 跨厂商 OpenCL 内核（已预留 HAL Stub） | 待完成 |

```text
guomi-gpu/
├── include/guomi_gpu/          # backend.h, guomi_all.h, sm2.h, sm3.h, sm4.h, sm9.h
├── third_party/kuda/           # 上游 EwokOS libkuda 核心源码（Apache-2.0，含 sm_100/sm_120 补丁说明）
├── scripts/embed_fatbin.py     # 离线 .fatbin/.kfatbin/.cubin 嵌入式 C 数组生成脚本
├── src/
│   ├── core/                   # backend_selector.cpp, backend_dispatch.cpp, algorithm_registry.cpp, gpu_launch.h, bench_utils.h
│   └── backends/
│       ├── cuda/{sm2,sm3,sm4,sm9}/   # 三模式共享内核与宿主逻辑（CUDA / KUDA_DEVICE_ONLY / KUDA_HOST_ONLY）
│       ├── kuda/                     # kuda_bsp_nvdriver.c, kuda_runtime.{h,cpp}, kuda_compat.h, kuda_sm{2,3,4,9,9_api}.cpp
│       ├── cpu/{sm2_cpu,sm3_sm4_cpu}.cpp  # CPU 参考对拍实现
│       └── opencl/                   # [待完成] OpenCL HAL Stub
├── examples/demo_guomi.cpp     # SM2 / SM3 / SM4 / SM9 最小应用集成示例
├── tests/                      # test_all.cu (35 项合规与边界测试), test_gmssl_interop.cu (20 项)
├── benchmarks/                 # bench_all.cu, bench_e2e.cu, 各算法独立基准与 results/*.csv
└── docs/index.html             # 零依赖 12-GPU 交互对比看板（360 行全量数据）
```

### 4.3 KUDA vs 原生 CUDA 同卡对标（RTX 5060 Ti `sm_120`, 10 轮均值）

纯 KUDA 构建（`-DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_KUDA=ON`，`ldd` 验证零 `libcudart`）在本地 RTX 5060 Ti 上通过全部 `35/35` 合规测试、`bench_e2e` 全量校验与 `GUOMI_KUDA_MODULE_DIR` 外部模块加载验证，32 项 Tier-1/2 算子几何平均达原生 CUDA `v12.0` 的 **`99.90%`**（区间 `98.35%–101.57%`，v12 严标 `95.27%` Dedup / `95.40%` Compat UB）：

| 代表算子 | 原生 CUDA v12.0 | **纯 KUDA (零 `libcudart`)** | KUDA / CUDA |
| :--- | ---: | ---: | ---: |
| **SM2 Sign** *(Tier-1)* | 265,040,411 op/s | **267,962,744 op/s** | `+1.10%` |
| **SM2 Fixed PMul** *(Tier-1)* | 262,901,251 op/s | **263,244,316 op/s** | `+0.13%` |
| **SM2 Verify** *(Tier-1)* | 11,284,824 op/s | **11,181,610 op/s** | `-0.91%` |
| **SM2 Unknown PMul** *(Tier-1)* | 11,785,967 op/s | **11,658,356 op/s** | `-1.08%` |
| **SM3 64B Batch (64 MiB)** *(Tier-1)* | 2,117.91 Gbps | **2,136.54 Gbps** | `+0.88%` |
| **SM3 Multi-Block (360 MiB)** *(Tier-1)* | 2,843.06 Gbps | **2,842.48 Gbps** | `-0.02%` |
| **SM4-CTR Bitsliced-32 (108 MiB)** *(Tier-1)* | 1,494.45 Gbps | **1,486.17 Gbps** | `-0.55%` |
| **SM4-ECB 0-BC 32KB (108 MiB)** *(Tier-1)* | 1,479.00 Gbps | **1,502.15 Gbps** | `+1.57%` |
| **SM9 Pairing `e(P1, P2)`** *(Tier-1)* | 1,469,159 op/s | **1,474,204 op/s** | `+0.34%` |
| **SM9 G1 PM / G1 fixed PM** *(Tier-1)* | 12.59M / 200.29M | **12.49M / 196.99M** | `-0.76% / -1.65%` |
| **SM9 G2 PM / G2 fixed PM** *(Tier-1)* | 5.729M / 69.34M | **5.738M / 69.35M** | `+0.16% / +0.02%` |
| **SM9 GT Exp / GT fixed Exp** *(Tier-1)* | 3.446M / 33.93M | **3.462M / 34.03M** | `+0.47% / +0.29%` |
| **SM9-IBS Verify (Full `H1+P`)** *(Tier-2)* | 1,355,902 op/s | **1,360,806 op/s** | `+0.36%` |
| **SM9-IBE Decap / SM9-KA SKeyGen** *(Tier-2)* | 1.463M / 986.7K | **1.468M / 988.4K** | `+0.35% / +0.17%` |
| **全 32 项算子几何平均 & v12 严标 UB** | `95.35%` Dedup UB | **`95.27%` Dedup UB** | **`99.90%`** |

---

## 5. 合规验证与开源基线

| 验证项 | 入口 | 覆盖范围与结果 |
| :--- | :--- | :--- |
| **标准向量与边界反例** | `test_all` (**35/35 PASS**) | GB/T 32905 / 32907 / 32918.2 / 38635.2 标准向量（含完整 384B `e(P1,P2)` 与 `g`）、`divsteps2` >600 步反例、SM2 `p-n` 伪造与严格 DER、SM9 8,192 点对拍 + XYZZ `H==0` + Karabina `det==0` + `T13` $G_2$ 子群拦截 + `t1==0` 拒绝 |
| **跨库双向互操作** | `test_gmssl_interop` | 对接 [GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) 的 20 项双向互操作与篡改拒绝套件（安装 GmSSL 后通过 `-DGUOMI_GMSSL_DIR` 编译运行） |
| **跑分后实输出校验** | `bench_all` & `bench_e2e` | 全范围独立随机输入与运行时去重断言；SM2 `589K` 验签、SM3/SM4 CPU 对拍、SM9 IBS/IBE/KA 全量 `442K–884K` 批验证及 7 项 `--cold` 校验 |

**同机 RTX 5060 Ti 开源基线对照**：
- **SM2**：[CGCL-codes/gECC](https://github.com/CGCL-codes/gECC) (*ACM TACO* 2025) — Sign `7.43M` / Verify `2.53M` / Fixed `6.14M` / Unknown `3.93M op/s`
- **SM3**：[firefrogliu/sm3_gpu_cpu](https://github.com/firefrogliu/sm3_gpu_cpu) — `350.27 Gbps`
- **SM4**：[caixianzhang/SM4-GCM](https://github.com/caixianzhang/SM4-GCM) — `934.89 Gbps`；[BESTICSP/SM4-CTR](https://github.com/BESTICSP/SM4-CTR) — `54.87 Gbps`
- **SM9**：GAPS 论文 (*Cybersecurity* 2024, RTX 3080 68 SMs) Table 4 原语 & Table 2 协议数据；同款 **RTX 3080 (`sm_86`, 68 SMs)** 直接同卡实测 `v12.0` Pairing `940,585` vs `158,991.15 op/s`（**`5.92×`**）、GT fixed Exp **`31.54×`**（全 7 项原语 `5.92×–31.54×`）

---

## 6. 开源声明、许可证与参考文献

- **开源许可与署名声明**：本项目基于 **[MIT License](LICENSE)** 开源。任何个人、团队或机构在使用、修改、二次开发、集成或再分发本项目（全部或部分代码、算法实现及性能数据）时，**不得声称自研**，必须明确标注原始来源（`guomi-gpu` / `lcy1317`），并完整保留原始版权声明与 [MIT License](LICENSE) 许可文本。
- **后续规划**：OpenCL 跨厂商后端、SM4-GCM 认证加密及 Python / Go 绑定（KUDA 后端已在 `KUDA` 分支完成并验证）。
- **第三方组件致谢**：KUDA 核心层取自 [MisaZhu/ewokos.projects/kuda](https://github.com/MisaZhu/ewokos.projects/tree/main/kuda)（Apache-2.0 协议，详见 [`third_party/kuda/UPSTREAM.md`](third_party/kuda/UPSTREAM.md)）。

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO, 2025.
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES, 2019 (and Wuille/Maxwell `divsteps2` bounds).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation, 2013; K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO, 2003.
5. 中国国家标准：**GB/T 32905 (SM3)** · **GB/T 32907 (SM4)** · **GB/T 17964** · **GB/T 32918.2 (SM2)** · **GB/T 38635.2 (SM9)**。
