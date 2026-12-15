# guomi-gpu

**简体中文** | [English](README_EN.md)

> **定位与声明**：本项目**非学术工作**，供有 SM（国密）计算优化需求的人使用。项目基于 [MIT License](LICENSE) 开源，任何使用、修改、集成或再分发**不得声称自研**，必须明确标注原始来源（`guomi-gpu` / `lcy1317`）并保留原始版权与许可声明。

面向国密核心算法（**SM2 / SM3 / SM4 / SM9**）的高性能 GPU 加速框架，提供 **CUDA** 主力后端、**CPU** 参考对拍后端与面向应用集成的 GB/T 标准 C++ 批量 API（`OpenCL` / `KUDA` 已预留 HAL 接口，标注 `[待完成]`）。

- **当前版本**：`v10.0` · **开源协议**：[MIT License](LICENSE) · **支持架构**：`sm_80 / sm_86 / sm_89 / sm_90 / sm_100 / sm_120`
- **合规与验证**：`35/35` 独立 GM/T 标准向量与安全边界测试 PASS（含 Wuille-Maxwell `divsteps2`、SM2 零模逆伪造防护与严格 DER、SM9 精确 Frobenius $G_2$ 子群校验与吸收零 `ZZZ==0` 精确 XYZZ、SM4 无锁 `CTR128`/`CTR32`）；内置 `20/20` GmSSL 3.x 跨库双向互操作套件与全量批输出校验
- **核心性能（RTX 5060 Ti, 10 轮静置）**：严格理论上限达成度 **`96.91%` UB**（24 项去重）/ **`96.99%` UB**（25 项兼容）；Tier-3 主机端到端（0 MB 常驻表）SM2 签名 **`6.76M op/s`**、验签 **`4.32M op/s`**，SM3 完整填充消息 Tier-2 达 **`1,045.04 Gbps`**
- **全域实测矩阵**：全部 **12 款 GPU**（**7 款自有裸机 + 5 款 Vast.ai 云端参考**）均已统一升级至 **`v10.0`** 完成 `360/360` 全算子实测与 `35/35` 合规校验；含同款 **RTX 3080 (`sm_86`, 68 SMs)** 直接同卡对拍 GAPS 论文 Table 4（Pairing **`5.13×`**，GT fixed **`34.33×`**）· **[在线交互看板](https://lcy1317.github.io/guomi-gpu/)**

---

## 1. 快速开始

```bash
export PATH=/usr/local/cuda/bin:$PATH

# 1. 编译（无需外部依赖；多架构支持 80;86;89;90;100;120）
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 2. 标准合规与安全边界测试（35 项）+ 应用集成示例
./build/test_all
./build/demo_guomi

# 3. 性能基准：Tier-1/2 内核与协议 + Tier-3 主机端到端 + 全新进程真冷启动
./build/bench_all --runs 10
./build/bench_e2e --runs 10
./build/bench_e2e --cold sm2_keygen   # 可选: sm3|sm4_ctr|sm4_ecb|sm2_keygen|sm9_{ibs,ibe,ka}_keygen

# 4. （可选）GmSSL 3.x 双向跨库互操作测试套件
cmake -B build -DGUOMI_GMSSL_DIR=/path/to/GmSSL
cmake --build build --target test_gmssl_interop -j$(nproc)
./build/test_gmssl_interop
```

---

## 2. 性能实测（RTX 5060 Ti `sm_120`, v10.0）

性能按三层口径分别报告：
- **Tier 1**：显存驻留纯内核吞吐（`bench_all`）。
- **Tier 2**：显存驻留完整标准流程（含 SM3 填充、SM9 完整 `H1/H2/KDF`；透明区分缓存公钥点 `cached P_ver/Q_B` 与计时内从零计算 `Full H1+P/QB`）。
- **Tier 3**：主机到主机公开 API 端到端（`bench_e2e`，含 OS CSPRNG、H2D/D2H、同步与编解码，**0 MB 常驻预计算表**，强制运行时去重断言与篡改拒绝校验）。

> **口径说明**：GAPS 论文 (*Cybersecurity* 2024) 实验硬件为 **RTX 3080 (10GB, 68 SMs)**，其 **Table 4** 为底层椭圆曲线与配对原语、**Table 2** 为含主机分配与 PCIe 的完整协议端到端请求（Table 1 为开销分析、Table 3 为硬件配置）。为消除跨代硬件差异，**SM9 与 GAPS 论文的同卡直比结果已由下方 2.2 节同款 RTX 3080 (`sm_86`, 68 SMs) 实测替代作为论文对照基准**；2.1 节保留 RTX 5060 Ti 10 轮静置理论上限 (`% of UB`) 完整评估，不对 SM9 协议方案混算跨口径倍率。SM4-CTR BS32 对照两个基线，均值同时报告 24 项去重与 25 项兼容结果；SM4-GCM 尚未实现。

### 2.1 RTX 5060 Ti Tier 1 / Tier 2：理论上限达成度与同卡基线（10 轮均值）

| 算法族 | 算子与测量边界 | 开源 / 论文参考 | **v10.0 实测** | 理论上限 (`UB`) | `% of UB` | 倍率参考 | CV |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 原语** | **Pairing `e(P1, P2)`** *(Tier-1)* | 158,991.15 op/s *(GAPS T4, 3080)* | **1,263,950 op/s** | 1,377,120 op/s | **91.78%** | 7.95× *(跨卡; 3080 同卡见 2.2)* | 0.233% |
| **SM9 原语** | **G1 PM (GLV)** *(Tier-1)* | 2,585,631 op/s *(GAPS T4, 3080)* | **12,067,080 op/s** | 12,642,680 op/s | **95.45%** | 4.67× *(跨卡; 3080 同卡见 2.2)* | 0.212% |
| **SM9 原语** | **G1 fixed PM (`w=26`)** *(Tier-1)* | 26,870,531 op/s *(GAPS T4, 3080)* | **187,904,969 op/s** | 200,393,314 op/s | **93.77%** | 6.99× *(跨卡; 3080 同卡见 2.2)* | 0.282% |
| **SM9 原语** | **G2 PM (GLS)** *(Tier-1)* | 633,403 op/s *(GAPS T4, 3080)* | **5,194,457 op/s** | 5,241,770 op/s | **99.10%** | 8.20× *(跨卡; 3080 同卡见 2.2)* | 0.173% |
| **SM9 原语** | **G2 fixed PM (`w26+J12`)** *(Tier-1)* | 5,189,675 op/s *(GAPS T4, 3080)* | **64,114,312 op/s** | 53,730,556 op/s | **119.33%** | 12.35× *(跨卡; 3080 同卡见 2.2)* | 0.207% |
| **SM9 原语** | **GT Exp (GLS)** *(Tier-1)* | 313,821 op/s *(GAPS T4, 3080)* | **3,051,175 op/s** | 3,536,353 op/s | **86.28%** | 9.72× *(跨卡; 3080 同卡见 2.2)* | 0.137% |
| **SM9 原语** | **GT fixed Exp (`GT26J`)** *(Tier-1)* | 936,095 op/s *(GAPS T4, 3080)* | **31,834,481 op/s** | 32,555,911 op/s | **97.78%** | 34.01× *(跨卡; 3080 同卡见 2.2)* | 0.277% |
| **SM9 协议** | **SM9-IBS KeyGen** *(Tier-2)* | 2,038,071 op/s *(GAPS T2)* | **167,863,158 op/s** | 176,145,203 op/s | **95.30%** | *跨口径* | 0.045% |
| **SM9 协议** | **SM9-IBS Sign** *(Tier-2, 完整 384B H2)* | 248,240 op/s *(GAPS T2)* | **8,722,965 op/s** | 9,314,442 op/s | **93.65%** | *跨口径* | 0.186% |
| **SM9 协议** | **SM9-IBS Verify (cached `P_ver`)** *(Tier-2)* | 88,025 op/s *(GAPS T2)* | **1,201,803 op/s** | 1,319,521 op/s | **91.08%** | *跨口径* | 0.330% |
| **SM9 协议** | **SM9-IBS Verify (Full `H1+P`)** *(Tier-2, 另列)* | 88,025 op/s *(GAPS T2)* | **1,165,548 op/s** | — | — | *跨口径* | 0.432% |
| **SM9 协议** | **SM9-IBE KeyGen** *(Tier-2)* | 550,718 op/s *(GAPS T2)* | **61,516,370 op/s** | 51,817,951 op/s | **118.72%** | *跨口径* | 0.076% |
| **SM9 协议** | **SM9-IBE KEM Encap (cached `Q_B`)** *(Tier-2)* | 238,001 op/s *(GAPS T2)* | **8,692,641 op/s** | 9,331,502 op/s | **93.15%** | *跨口径* | 0.159% |
| **SM9 协议** | **SM9-IBE KEM Encap (Full `H1+QB`)** *(Tier-2, 另列)* | 238,001 op/s *(GAPS T2)* | **7,825,896 op/s** | — | — | *跨口径* | 0.151% |
| **SM9 协议** | **SM9-IBE KEM Decap** *(Tier-2, 完整 KDF)* | 148,261 op/s *(GAPS T2)* | **1,252,885 op/s** | 1,376,562 op/s | **91.02%** | *跨口径* | 0.385% |
| **SM9 协议** | **SM9-KA KeyGen** *(Tier-2)* | 550,348 op/s *(GAPS T2)* | **61,654,417 op/s** | 51,817,951 op/s | **118.98%** | *跨口径* | 0.276% |
| **SM9 协议** | **SM9-KA MsgExch (cached `Q_B`)** *(Tier-2)* | 1,137,015 op/s *(GAPS T2)* | **12,038,607 op/s** | 12,642,680 op/s | **95.22%** | *跨口径* | 0.102% |
| **SM9 协议** | **SM9-KA MsgExch (Full `H1+QB`)** *(Tier-2, 另列)* | 1,137,015 op/s *(GAPS T2)* | **11,258,657 op/s** | — | — | *跨口径* | 0.062% |
| **SM9 协议** | **SM9-KA SKeyGen** *(Tier-2, 双边 KDF)* | 77,997 op/s *(GAPS T2)* | **858,108 op/s** | 964,140 op/s | **89.00%** | *跨口径* | 0.241% |
| **SM2 曲线** | **SM2 Sign** *(Tier-1, 摘要级, 1.18M 独立密钥)* | 7,431,141 op/s *(gECC)* | **248,165,447 op/s** | 264,069,676 op/s | **93.98%** | **33.40×** | 0.087% |
| **SM2 曲线** | **SM2 Verify** *(Tier-1, 零模逆+伪造防护)* | 2,529,196 op/s *(gECC)* | **10,596,799 op/s** | 11,234,013 op/s | **94.33%** | **4.19×** | 0.044% |
| **SM2 曲线** | **SM2 Fixed PMul** *(Tier-1, `w=24` 5.12GB, 建表 81.0ms)* | 6,144,491 op/s *(gECC)* | **254,077,265 op/s** | 271,222,126 op/s | **93.68%** | **41.35×** | 0.113% |
| **SM2 曲线** | **SM2 Unknown PMul** *(Tier-1)* | 3,932,695 op/s *(gECC)* | **11,192,958 op/s** | 11,766,836 op/s | **95.12%** | **2.85×** | 0.042% |
| **SM3 杂凑** | **SM3 64B 整块压缩 (64 MiB)** *(Tier-1, 无填充)* | 350.27 Gbps *(firefrogliu)* | **2,119.38 Gbps** | 2,269.65 Gbps | **93.38%** | **6.05×** | 0.417% |
| **SM3 杂凑** | **SM3 多块合并压缩 (360 MiB)** *(Tier-1, 无填充)* | 350.27 Gbps *(firefrogliu)* | **2,751.32 Gbps** | 3,028.68 Gbps | **90.84%** | **7.85×** | 0.082% |
| **SM3 完整** | **SM3 完整消息含填充 (1024B × 256K)** *(Tier-2, 另列)* | 350.27 Gbps *(firefrogliu)* | **1,045.04 Gbps** | — | — | **2.98×** | 0.149% |
| **SM4 分组** | **SM4-CTR BS32 (108 MiB)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,493.67 Gbps** | 1,507.33 Gbps | **99.09%** | **1.60×** | 0.161% |
| **SM4 分组** | **SM4-ECB 0-BC (108 MiB)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,462.76 Gbps** | 1,527.84 Gbps | **95.74%** | **1.56×** | 0.142% |
| **SM4 分组** | **SM4-CTR BS32 对照 Const 基线** *(去重计入上行)* | 54.87 Gbps *(BESTICSP)* | **1,493.67 Gbps** | 1,507.33 Gbps | **99.09%** | **27.22×** | 0.161% |
| **汇总** | **24 项去重独立算子 / 25 项兼容均值** | — | **v10.0** | — | **96.91% / 96.99%** | **12.18×** *(15 项)* | — |

### 2.2 同卡 RTX 3080 (`sm_86`, 68 SMs) vs GAPS 论文 Table 4 直接对拍（零代差）

为与 GAPS 论文（*Cybersecurity* 2024，Table 3 硬件配置为 **RTX 3080 10GB, 68 SMs**）实现严格同卡对照，在同款 10GB 满血 380W **RTX 3080 (`sm_86`, 68 SMs, CUDA 12.8)** 上完成全量 `v10.0` 实测（`35/35` 合规 PASS + 全批验证 PASS）：

| SM9 核心原语 (Tier-1) | GAPS Table 4 (RTX 3080, 68 SMs) | **guomi-gpu v10.0 (RTX 3080, 68 SMs)** | **同卡实测加速比** | 提升幅度 | 延迟 (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pairing `e(P1, P2)`** | 158,991.15 op/s | **815,453 op/s** | **5.13×** | `+412.9%` | 256.17 | 0.058% |
| **G1 PM (GLV)** | 2,585,630.99 op/s | **14,640,159 op/s** | **5.66×** | `+466.2%` | 28.54 | 1.526% |
| **G1 fixed PM (`w=26`)** | 26,870,530.82 op/s | **203,531,654 op/s** | **7.57×** | `+657.5%` | 11.63 | 0.401% |
| **G2 PM (GLS)** | 633,402.68 op/s | **3,356,219 op/s** | **5.30×** | `+429.9%` | 124.48 | 0.018% |
| **G2 fixed PM (`w26+J12`)** | 5,189,675.14 op/s | **31,938,627 op/s** | **6.15×** | `+515.4%` | 56.68 | 0.038% |
| **GT Exp (GLS)** | 313,821.32 op/s | **3,823,834 op/s** | **12.18×** | `+1118.5%` | 54.63 | 0.250% |
| **GT fixed Exp (`GT26J`)** | 936,094.84 op/s | **32,134,237 op/s** | **34.33×** | `+3332.8%` | 28.17 | 1.083% |

> **同卡 RTX 3080 其余算法族全量实测（详见第 3 节与 360 行 CSV）**：SM2 Sign **`307.4M op/s`**（**`36.73×`** vs 同卡 gECC）、Fixed PMul **`291.4M`**（**`34.59×`**）、Verify **`11.26M`**（**`3.48×`**）；SM3 Multi-Block **`3,451.3 Gbps`**（**`13.65×`** vs 同卡 firefrogliu）；SM4-CTR 0-BC **`1,869.9 Gbps`**（**`1.49×`** vs caixianzhang / **`25.18×`** vs BESTICSP）；SM9-IBS Verify Tier-2 **`791.1K / 773.9K op/s`**（cached / Full `H1+P`），Tier-3 0 MB 常驻表 E2E 全部验证 PASS。

### 2.3 RTX 5060 Ti Tier 3：主机到主机端到端（0 MB 常驻表，10 轮均值）

| 端到端任务（公开 API） | 批量规模 | 进程内首调 (`1st`) | 10 轮稳态均值 (`CV%`) | 稳态吞吐 | 单条时延 / 带宽 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **SM3 完整消息含填充** (`hash_messages_batch_cuda`) | `65,536 × 1024B` (64 MiB) | `71.85 ms` | `4.90 ms` (`2.00%`) | **13,384,745 msg/s** | **109.65 Gbps** |
| **SM4-CTR128 流式** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M 块) | `11.03 ms` | `9.73 ms` (`2.69%`) | **431.28 Mblk/s** | **55.20 Gbps** |
| **SM4-ECB 标准** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M 块) | `9.66 ms` | `9.62 ms` (`1.53%`) | **436.05 Mblk/s** | **55.81 Gbps** |
| **SM2 原文签名 Raw 64B** (`sign_messages_batch_cuda`) | `4,096 × 64B` *(独立密钥/ID)* | `0.69 ms` | `0.61 ms` (`0.87%`) | **6,762,685 op/s** | `0.148 µs/op` |
| **SM2 原文验签 Raw 64B** (`verify_messages_batch_cuda`) | `4,096 × 64B` *(独立密钥/ID)* | `1.38 ms` | `0.95 ms` (`1.32%`) | **4,315,153 op/s** | `0.232 µs/op` |
| **SM2 原文签名 + DER** | `4,096 × 64B` *(独立密钥/ID)* | `(warm)` | `0.72 ms` (`1.17%`) | **5,672,135 op/s** | `0.176 µs/op` |
| **SM2 DER + 原文验签** | `4,096 × 64B` *(独立密钥/ID)* | `(warm)` | `0.98 ms` (`0.40%`) | **4,173,696 op/s** | `0.240 µs/op` |
| **SM9-IBS KeyGen** (`sm9_ibs_keygen_batch_cuda`) | `1,024` 独立 ID | `1.83 ms` | `1.51 ms` (`0.39%`) | **678,789 op/s** | `1.473 µs/op` |
| **SM9-IBS Sign** (`sm9_ibs_sign_batch_cuda`) | `1,024 × 64B` | `13.12 ms` | `10.26 ms` (`0.10%`) | **99,771 op/s** | `10.023 µs/op` |
| **SM9-IBS Verify** (`sm9_ibs_verify_batch_cuda`, 含 $G_2$ 检) | `1,024 × 64B` | `19.39 ms` | `17.50 ms` (`0.19%`) | **58,516 op/s** | `17.089 µs/op` |
| **SM9-IBE KEM Encap** (`sm9_ibe_kem_encap_batch_cuda`) | `1,024` (32B key) | `11.52 ms` | `10.78 ms` (`0.29%`) | **94,955 op/s** | `10.531 µs/op` |
| **SM9-IBE KEM Decap** (`sm9_ibe_kem_decap_batch_cuda`, 含 $G_2$ 检) | `1,024` (32B key) | `8.09 ms` | `6.98 ms` (`0.09%`) | **146,642 op/s** | `6.819 µs/op` |
| **SM9-KA MsgExch** (`sm9_ka_msg_exchange_batch_cuda`) | `1,024` 独立 ID | `2.25 ms` | `2.17 ms` (`0.08%`) | **471,236 op/s** | `2.122 µs/op` |
| **SM9-KA Initiator / Responder** (`sm9_ka_session_key_batch_cuda`, 含 $G_2$ 检) | `1,024` (32B key) | `21.76 ms` / `(warm)` | `20.67` / `20.62 ms` | **49,541 / 49,664 op/s** | `20.19 / 20.14 µs/op` |

> **全新进程真冷启动（`./build/bench_e2e --cold <op>`，含 CUDA 上下文初始化，均 PASS）**：`sm3` `85.68 ms` · `sm4_ctr` `86.34 ms` · `sm4_ecb` `86.07 ms` · `sm2_keygen` `91.30 ms` · `sm9_ibs_keygen` `116.14 ms` · `sm9_ibe_keygen` `116.21 ms` · `sm9_ka_keygen` `128.95 ms`。

---

## 3. 12-GPU 全域对比与交互看板（全量 v10.0）

- **完整数据与可视化**：**[在线交互对比看板 (`lcy1317.github.io/guomi-gpu`)](https://lcy1317.github.io/guomi-gpu/)** · [360 行明细 CSV](benchmarks/results/guomi_v9_gpu_matrix.csv) · [本地离线页面 (`docs/index.html`)](docs/index.html)
- **口径标注**：全部 12 款 GPU（**7 款自有裸机 + 5 款 Vast.ai 云端参考**）均已完成 **`v10.0`** 统一实测，覆盖全部 30 项算子（360/360 行均通过 35/35 合规测试与批输出校验，0 缺失项）；标注 `Vast.ai` 的 5 卡受租赁宿主机功耗墙/散热/虚拟化影响，**仅作同实例相对基线倍率及同卡 RTX 3080 对照 GAPS 论文参考**。

| GPU 型号 | 版本 | 测试环境 | 架构 / SMs / VRAM | SM3 Multi (同卡) | SM4 最强 (同卡) | SM2 Sign (同卡) | SM2 Verify (同卡) | SM9 Pairing (vs GAPS T4) | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | `v10.0` | Vast.ai (380W) | `sm_86` · 68 · 10GB | **3,451.3 Gbps** (13.65×) | **1,869.9 Gbps** (1.49×) | **307.4M** (36.7×) | **11.26M** (3.48×) | **0.82M** (**5.13× 同卡**) | **0.79M** / `0.77M` |
| **RTX 4060 Ti** | `v10.0` | 自有实测 | `sm_89` · 34 · 8GB | **1,987.0 Gbps** (8.70×) | **1,008.6 Gbps** (1.18×) | **139.1M** (27.4×) | **6.64M** (3.71×) | **0.85M** (5.32×) | **0.80M** / `0.78M` |
| **RTX 4070 SUPER** | `v10.0` | 自有实测 | `sm_89` · 56 · 12GB | **3,224.4 Gbps** (9.08×) | **1,759.1 Gbps** (1.20×) | **267.8M** (26.5×) | **12.93M** (3.86×) | **1.58M** (9.92×) | **1.50M** / `1.46M` |
| **RTX 4080 SUPER** | `v10.0` | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,738.5 Gbps** (10.13×) | **2,586.1 Gbps** (1.55×) | **369.3M** (29.2×) | **15.96M** (3.88×) | **1.89M** (11.86×) | **1.80M** / `1.75M` |
| **RTX 4090** | `v10.0` | 自有实测 | `sm_89` · 128 · 24GB | **6,889.4 Gbps** (12.44×) | **3,716.7 Gbps** (1.21×) | **554.2M** (33.1×) | **27.23M** (4.06×) | **3.43M** (21.60×) | **3.30M** / `3.16M` |
| **RTX 5060** | `v10.0` | 自有实测 | `sm_120` · 30 · 8GB | **2,087.0 Gbps** (6.97×) | **1,229.5 Gbps** (1.60×) | **202.8M** (36.1×) | **8.36M** (4.00×) | **0.99M** (6.24×) | **0.95M** / `0.92M` |
| **RTX 5060 Ti** | `v10.0` | 自有实测 | `sm_120` · 36 · 16GB | **2,751.3 Gbps** (7.85×) | **1,493.7 Gbps** (1.60×) | **248.2M** (33.4×) | **10.60M** (4.19×) | **1.26M** (7.95×) | **1.20M** / `1.17M` |
| **RTX 5070** | `v10.0` | Vast.ai (250W) | `sm_120` · 48 · 12GB | **3,753.8 Gbps** (6.57×) | **2,060.1 Gbps** (1.62×) | **360.1M** (34.8×) | **14.70M** (3.93×) | **1.71M** (10.78×) | **1.63M** / `1.59M` |
| **RTX 5070 Ti** | `v10.0` | 自有实测 | `sm_120` · 70 · 16GB | **5,133.0 Gbps** (9.49×) | **2,832.1 Gbps** (1.63×) | **450.7M** (36.0×) | **19.50M** (4.37×) | **2.35M** (14.75×) | **2.23M** / `2.16M` |
| **RTX 5080** | `v10.0` | 自有实测 | `sm_120` · 84 · 16GB | **5,540.3 Gbps** (8.59×) | **3,169.9 Gbps** (1.53×) | **476.9M** (33.7×) | **21.19M** (4.35×) | **2.57M** (16.15×) | **2.43M** / `2.37M` |
| **RTX 5090** | `v10.0` | Vast.ai (600W) | `sm_120` · 170 · 32GB | **12,214.8 Gbps** (12.88×) | **6,075.1 Gbps** (1.41×) | **958.4M** (35.0×) | **44.68M** (4.75×) | **5.32M** (33.44×) | **5.08M** / `4.92M` |
| **B200** | `v10.0` | Vast.ai (910W) | `sm_100` · 148 · 178GB | **6,859.5 Gbps** (2.23×) | **2,896.5 Gbps** (1.13×) | **629.2M** (24.7×) | **20.57M** (2.77×) | **2.50M** (15.74×) | **2.40M** / `2.35M` |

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
| `cuda` | NVIDIA GPU (`sm_80..sm_120`) | `8×32 MAD96`、Wuille-Maxwell `divsteps2`、3-Lane Coop3、Voronoi CVP `GT26J`、91-LOP3 BS32 | **已完成** |
| `cpu` | x86_64 / ARM64 | SM3/SM4 参考实现及 SM2 `ZA`/DER 主机端辅助对拍 | **已完成** |
| `opencl` | AMD / Intel / ARM GPU | 跨厂商 OpenCL 内核（已预留 HAL Stub） | 待完成 |
| `kuda` | 异构 / 边缘设备 | 基于 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 的兼容层（已预留 HAL Stub） | 待完成 |

```text
guomi-gpu/
├── include/guomi_gpu/          # backend.h, guomi_all.h, sm2.h, sm3.h, sm4.h, sm9.h
├── src/
│   ├── core/                   # backend_selector.cpp, algorithm_registry.cpp, bench_utils.h
│   └── backends/
│       ├── cuda/{sm2,sm3,sm4,sm9}/   # CUDA 内核与公开 API 实现（含 sm2_g_comb.cuh）
│       ├── cpu/sm3_sm4_cpu.cpp       # CPU 参考对拍实现
│       └── {opencl,kuda}/            # [待完成] 跨后端 HAL Stub
├── examples/demo_guomi.cpp     # SM2 / SM3 / SM4 / SM9 最小应用集成示例
├── tests/                      # test_all.cu (35 项合规与边界测试), test_gmssl_interop.cu (20 项)
├── benchmarks/                 # bench_all.cu, bench_e2e.cu, 各算法独立基准与 results/*.csv
└── docs/index.html             # 零依赖 12-GPU 交互对比看板（360 行全量数据）
```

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
- **SM9**：GAPS 论文 (*Cybersecurity* 2024, RTX 3080 68 SMs) Table 4 原语 & Table 2 协议数据；同款 **RTX 3080 (`sm_86`, 68 SMs)** 直接同卡实测 Pairing `815,453` vs `158,991.15 op/s`（**`5.13×`**）、GT fixed Exp **`34.33×`**（全 7 项原语 `5.13×–34.33×`）

---

## 6. 开源声明、许可证与参考文献

- **定位声明**：本项目**非学术工作**，仅供有 SM（国密）计算优化需求的工程人员与开发者使用，不作为学术论文或学术基准发布。
- **开源许可与署名声明**：本项目基于 **[MIT License](LICENSE)** 开源。任何个人、团队或机构在使用、修改、二次开发、集成或再分发本项目（全部或部分代码、算法实现及性能数据）时，**不得声称自研**，必须明确标注原始来源（`guomi-gpu` / `lcy1317`），并完整保留原始版权声明与 [MIT License](LICENSE) 许可文本。
- **后续规划**：OpenCL 跨厂商后端、KUDA 兼容层、SM4-GCM 认证加密及 Python / Go 绑定。

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO, 2025.
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES, 2019 (and Wuille/Maxwell `divsteps2` bounds).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation, 2013; K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO, 2003.
5. 中国国家标准：**GB/T 32905 (SM3)** · **GB/T 32907 (SM4)** · **GB/T 17964** · **GB/T 32918.2 (SM2)** · **GB/T 38635.2 (SM9)**。
