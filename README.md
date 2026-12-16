# guomi-gpu

**简体中文** | [English](README_EN.md)

> **定位与声明**：本项目**非学术工作**，供有 SM（国密）计算优化需求的人使用。项目基于 [MIT License](LICENSE) 开源，任何使用、修改、集成或再分发**不得声称自研**，必须明确标注原始来源（`guomi-gpu` / `lcy1317`）并保留原始版权与许可声明。

面向国密核心算法（**SM2 / SM3 / SM4 / SM9**）的高性能 GPU 加速框架，提供 **CUDA** 主力后端、**CPU** 参考对拍后端与面向应用集成的 GB/T 标准 C++ 批量 API（`OpenCL` / `KUDA` 已预留 HAL 接口，标注 `[待完成]`）。

- **当前版本**：`v11.0` · **开源协议**：[MIT License](LICENSE) · **支持架构**：`sm_80 / sm_86 / sm_89 / sm_90 / sm_100 / sm_120`
- **合规与验证**：`35/35` 独立 GM/T 标准向量与安全边界测试 PASS（含 Wuille-Maxwell `divsteps2`、SM2 零模逆伪造防护与严格 DER、SM9 精确 Frobenius $G_2$ 子群校验与吸收零 `ZZZ==0` 精确 XYZZ、SM4 无锁 `CTR128`/`CTR32`）；内置 `20/20` GmSSL 3.x 跨库双向互操作套件与全量批输出校验
- **核心性能（RTX 5060 Ti, 10 轮静置）**：重标定 v11.0 第一性原理理论上限达成度 **`94.14%` UB**（24 项去重，全部 ≤100%）/ **`94.33%` UB**（25 项兼容；沿用 v6.0 旧尺为 `98.37% / 98.40%`）；Tier-3 主机端到端（0 MB 常驻表）SM2 签名 **`6.40M op/s`**、验签 **`4.22M op/s`**，SM3 完整填充消息 Tier-2 达 **`1,045.08 Gbps`**
- **全域实测矩阵**：全部 **12 款 GPU**（**7 款自有裸机 + 5 款 Vast.ai 云端参考**）均已统一升级至 **`v11.0`** 完成 `360/360` 全算子实测与 `35/35` 合规校验；含同款 **RTX 3080 (`sm_86`, 68 SMs)** 直接同卡对拍 GAPS 论文 Table 4（Pairing **`5.12×`**，GT fixed **`32.77×`**）· **[在线交互看板](https://lcy1317.github.io/guomi-gpu/)**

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

## 2. 性能实测（RTX 5060 Ti `sm_120`, v11.0）

性能按三层口径分别报告：
- **Tier 1**：显存驻留纯内核吞吐（`bench_all`）。
- **Tier 2**：显存驻留完整标准流程（含 SM3 填充、SM9 完整 `H1/H2/KDF`；透明区分缓存公钥点 `cached P_ver/Q_B` 与计时内从零计算 `Full H1+P/QB`）。
- **Tier 3**：主机到主机公开 API 端到端（`bench_e2e`，含 OS CSPRNG、H2D/D2H、同步与编解码，**0 MB 常驻预计算表**，强制运行时去重断言与篡改拒绝校验）。

> **口径说明**：GAPS 论文 (*Cybersecurity* 2024) 实验硬件为 **RTX 3080 (10GB, 68 SMs)**，其 **Table 4** 为底层椭圆曲线与配对原语、**Table 2** 为含主机分配与 PCIe 的完整协议端到端请求（Table 1 为开销分析、Table 3 为硬件配置）。为消除跨代硬件差异，**SM9 与 GAPS 论文的同卡直比结果已由下方 2.2 节同款 RTX 3080 (`sm_86`, 68 SMs) 实测替代作为论文对照基准**；2.1 节保留 RTX 5060 Ti 10 轮静置理论上限 (`% of UB`) 完整评估，不对 SM9 协议方案混算跨口径倍率。SM4-CTR BS32 对照两个基线，均值同时报告 24 项去重与 25 项兼容结果；SM4-GCM 尚未实现。

### 2.1 RTX 5060 Ti Tier 1 / Tier 2：理论上限达成度与同卡基线（10 轮均值）

| 算法族 | 算子与测量边界 | 开源 / 论文参考 | **v11.0 实测** | 重标定 `UB` | `% of UB` | 倍率参考 | CV |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 原语** | **Pairing `e(P1, P2)`** *(Tier-1, 6-mul `exp_t`)* | 158,991.15 op/s *(GAPS T4, 3080)* | **1,336,457 op/s** | 1,434,100 op/s | **93.19%** | 8.41× *(跨卡; 3080 同卡见 2.2)* | 0.040% |
| **SM9 原语** | **G1 PM (GLV)** *(Tier-1)* | 2,585,631 op/s *(GAPS T4, 3080)* | **12,105,459 op/s** | 12,642,680 op/s | **95.75%** | 4.68× *(跨卡; 3080 同卡见 2.2)* | 0.238% |
| **SM9 原语** | **G1 fixed PM (`w=26`)** *(Tier-1)* | 26,870,531 op/s *(GAPS T4, 3080)* | **190,285,154 op/s** | 200,393,314 op/s | **94.96%** | 7.08× *(跨卡; 3080 同卡见 2.2)* | 0.295% |
| **SM9 原语** | **G2 PM (GLS, `G2JacW`)** *(Tier-1)* | 633,403 op/s *(GAPS T4, 3080)* | **5,205,786 op/s** | 5,384,412 op/s | **96.68%** | 8.22× *(跨卡; 3080 同卡见 2.2)* | 0.204% |
| **SM9 原语** | **G2 fixed PM (`w26+J12`)** *(Tier-1)* | 5,189,675 op/s *(GAPS T4, 3080)* | **64,733,523 op/s** | 66,211,826 op/s | **97.77%** | 12.47× *(跨卡; 3080 同卡见 2.2)* | 0.230% |
| **SM9 原语** | **GT Exp (GLS)** *(Tier-1)* | 313,821 op/s *(GAPS T4, 3080)* | **3,085,226 op/s** | 3,536,353 op/s | **87.24%** | 9.83× *(跨卡; 3080 同卡见 2.2)* | 0.065% |
| **SM9 原语** | **GT fixed Exp (`GT26J`)** *(Tier-1)* | 936,095 op/s *(GAPS T4, 3080)* | **32,216,549 op/s** | 36,920,290 op/s | **87.26%** | 34.42× *(跨卡; 3080 同卡见 2.2)* | 0.389% |
| **SM9 协议** | **SM9-IBS KeyGen** *(Tier-2)* | 2,038,071 op/s *(GAPS T2)* | **169,594,393 op/s** | 176,145,203 op/s | **96.28%** | *跨口径* | 0.039% |
| **SM9 协议** | **SM9-IBS Sign** *(Tier-2, 完整 384B H2)* | 248,240 op/s *(GAPS T2)* | **8,731,906 op/s** | 9,640,492 op/s | **90.58%** | *跨口径* | 0.225% |
| **SM9 协议** | **SM9-IBS Verify (cached `P_ver`)** *(Tier-2)* | 88,025 op/s *(GAPS T2)* | **1,266,680 op/s** | 1,378,611 op/s | **91.88%** | *跨口径* | 0.025% |
| **SM9 协议** | **SM9-IBS Verify (Full `H1+P`)** *(Tier-2, 另列)* | 88,025 op/s *(GAPS T2)* | **1,233,360 op/s** | — | — | *跨口径* | 0.047% |
| **SM9 协议** | **SM9-IBE KeyGen** *(Tier-2)* | 550,718 op/s *(GAPS T2)* | **62,090,683 op/s** | 63,331,262 op/s | **98.04%** | *跨口径* | 0.056% |
| **SM9 协议** | **SM9-IBE KEM Encap (cached `Q_B`)** *(Tier-2)* | 238,001 op/s *(GAPS T2)* | **8,709,973 op/s** | 9,658,768 op/s | **90.18%** | *跨口径* | 0.092% |
| **SM9 协议** | **SM9-IBE KEM Encap (Full `H1+QB`)** *(Tier-2, 另列)* | 238,001 op/s *(GAPS T2)* | **7,850,961 op/s** | — | — | *跨口径* | 0.173% |
| **SM9 协议** | **SM9-IBE KEM Decap** *(Tier-2, 完整 KDF)* | 148,261 op/s *(GAPS T2)* | **1,330,161 op/s** | 1,433,495 op/s | **92.79%** | *跨口径* | 0.074% |
| **SM9 协议** | **SM9-KA KeyGen** *(Tier-2)* | 550,348 op/s *(GAPS T2)* | **62,168,018 op/s** | 63,331,262 op/s | **98.16%** | *跨口径* | 0.275% |
| **SM9 协议** | **SM9-KA MsgExch (cached `Q_B`)** *(Tier-2)* | 1,137,015 op/s *(GAPS T2)* | **12,105,448 op/s** | 12,642,680 op/s | **95.75%** | *跨口径* | 0.270% |
| **SM9 协议** | **SM9-KA MsgExch (Full `H1+QB`)** *(Tier-2, 另列)* | 1,137,015 op/s *(GAPS T2)* | **11,271,358 op/s** | — | — | *跨口径* | 0.106% |
| **SM9 协议** | **SM9-KA SKeyGen** *(Tier-2, 双边 KDF)* | 77,997 op/s *(GAPS T2)* | **894,580 op/s** | 995,312 op/s | **89.88%** | *跨口径* | 0.027% |
| **SM2 曲线** | **SM2 Sign** *(Tier-1, 摘要级, 1.18M 独立密钥)* | 7,431,141 op/s *(gECC)* | **256,199,601 op/s** | 264,069,676 op/s | **97.02%** | **34.48×** | 0.158% |
| **SM2 曲线** | **SM2 Verify** *(Tier-1, 零模逆+伪造防护)* | 2,529,196 op/s *(gECC)* | **10,706,493 op/s** | 11,234,013 op/s | **95.30%** | **4.23×** | 0.045% |
| **SM2 曲线** | **SM2 Fixed PMul** *(Tier-1, `w=24` 5.12GB, 建表 81.1ms)* | 6,144,491 op/s *(gECC)* | **254,782,899 op/s** | 271,222,126 op/s | **93.94%** | **41.47×** | 0.058% |
| **SM2 曲线** | **SM2 Unknown PMul** *(Tier-1)* | 3,932,695 op/s *(gECC)* | **11,185,802 op/s** | 11,766,836 op/s | **95.06%** | **2.84×** | 0.024% |
| **SM3 杂凑** | **SM3 64B 整块压缩 (64 MiB)** *(Tier-1, 无填充)* | 350.27 Gbps *(firefrogliu)* | **2,129.17 Gbps** | 2,269.65 Gbps | **93.81%** | **6.08×** | 0.322% |
| **SM3 杂凑** | **SM3 多块合并压缩 (360 MiB)** *(Tier-1, 无填充)* | 350.27 Gbps *(firefrogliu)* | **2,762.40 Gbps** | 3,028.68 Gbps | **91.21%** | **7.89×** | 0.060% |
| **SM3 完整** | **SM3 完整消息含填充 (1024B × 256K)** *(Tier-2, 另列)* | 350.27 Gbps *(firefrogliu)* | **1,045.08 Gbps** | — | — | **2.98×** | 0.107% |
| **SM4 分组** | **SM4-CTR BS32 (108 MiB)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,493.01 Gbps** | 1,507.33 Gbps | **99.05%** | **1.60×** | 0.142% |
| **SM4 分组** | **SM4-ECB 0-BC (108 MiB, 256b LDG/STG)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,489.49 Gbps** | 1,527.84 Gbps | **97.49%** | **1.59×** | 0.109% |
| **SM4 分组** | **SM4-CTR BS32 对照 Const 基线** *(去重计入上行)* | 54.87 Gbps *(BESTICSP)* | **1,493.01 Gbps** | 1,507.33 Gbps | **99.05%** | **27.21×** | 0.142% |
| **汇总** | **24 项去重独立算子 / 25 项兼容均值（全项 ≤100%）** | — | **v11.0** | — | **94.14% / 94.33%** | **7.71×** *(15 项)* | — |

> **v11.0 理论上限 (`UB`) 重标定说明**：保留 RTX 5060 Ti (`sm_120`, 36 SMs, `2.76 GHz` P0) 硬件实测管线天花板不变（`SM9 FpM-eq = 20.38 Gmul/s`、`SM2 FpM-eq = 32.50 Gmul/s`、`LOP3/SHF = 6.359 TOPS`、`GDDR7 = 425.56 RO / 381.96 RW GB/s`），仅同步更新 v6.0 以来**算法计算量实质下降的 4 项 SM9 原语及其累加协议**的最小计算量 $C_{\min}$：`G2 fixed PM`（`w=22` → `w26+J12` 10 步 + 18-MR 延迟减：`379.3 → 307.8 M-eq`）、`GT fixed Exp`（`w=22` → `GT26J` Voronoi CVP 17 次 `fp6_mul`：`626 → 552 M-eq`）、`G2 PM`（`G2JacW` 12-MR 倍点 + 63-bit 紧基：`3,888 → 3,785 M-eq`）、`Pairing`（3× 6-mul `{1,3,7}` `exp_t`：`14,799 → 14,211 M-eq`），重标定后 **24/24 算子全部严格 ≤100%**（区间 `87.24%–99.05%`）。

### 2.2 同卡 RTX 3080 (`sm_86`, 68 SMs) vs GAPS 论文 Table 4 直接对拍（零代差）

为与 GAPS 论文（*Cybersecurity* 2024，Table 3 硬件配置为 **RTX 3080 10GB, 68 SMs**）实现严格同卡对照，在同款 10GB 标准 320W **RTX 3080 (`sm_86`, 68 SMs, CUDA 12.8)** 上完成全量 `v11.0` 实测（`35/35` 合规 PASS + 全批验证 PASS）：

| SM9 核心原语 (Tier-1) | GAPS Table 4 (RTX 3080, 68 SMs) | **guomi-gpu v11.0 (RTX 3080, 68 SMs)** | **同卡实测加速比** | 提升幅度 | 延迟 (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pairing `e(P1, P2)`** | 158,991.15 op/s | **813,679 op/s** | **5.12×** | `+411.8%` | 256.73 | 0.092% |
| **G1 PM (GLV)** | 2,585,630.99 op/s | **13,615,255 op/s** | **5.27×** | `+426.6%` | 30.69 | 0.409% |
| **G1 fixed PM (`w=26`)** | 26,870,530.82 op/s | **185,723,694 op/s** | **6.91×** | `+591.2%` | 12.75 | 0.617% |
| **G2 PM (GLS)** | 633,402.68 op/s | **3,370,047 op/s** | **5.32×** | `+432.1%` | 123.97 | 0.028% |
| **G2 fixed PM (`w26+J12`)** | 5,189,675.14 op/s | **31,880,466 op/s** | **6.14×** | `+514.3%` | 56.79 | 0.055% |
| **GT Exp (GLS)** | 313,821.32 op/s | **3,526,411 op/s** | **11.24×** | `+1023.7%` | 59.24 | 0.289% |
| **GT fixed Exp (`GT26J`)** | 936,094.84 op/s | **30,679,970 op/s** | **32.77×** | `+3177.4%` | 29.51 | 1.025% |

> **同卡 RTX 3080 其余算法族全量实测（详见第 3 节与 360 行 CSV）**：SM2 Sign **`277.5M op/s`**（**`33.95×`** vs 同卡 gECC）、Fixed PMul **`265.4M`**（**`32.17×`**）、Verify **`10.48M`**（**`3.43×`**）；SM3 Multi-Block **`3,123.0 Gbps`**（**`12.37×`** vs 同卡 firefrogliu）；SM4-ECB (0-BC 32KB) **`1,796.1 Gbps`**（**`1.48×`** vs caixianzhang / **`25.06×`** vs BESTICSP）；SM9-IBS Verify Tier-2 **`790.4K / 772.0K op/s`**（cached / Full `H1+P`），全部 `35/35` 与批输出校验 PASS。

### 2.3 RTX 5060 Ti Tier 3：主机到主机端到端（0 MB 常驻表，10 轮均值）

| 端到端任务（公开 API） | 批量规模 | 进程内首调 (`1st`) | 10 轮稳态均值 (`CV%`) | 稳态吞吐 | 单条时延 / 带宽 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **SM3 完整消息含填充** (`hash_messages_batch_cuda`) | `65,536 × 1024B` (64 MiB) | `85.41 ms` | `5.70 ms` (`1.99%`) | **11,487,629 msg/s** | **94.11 Gbps** |
| **SM4-CTR128 流式** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M 块) | `11.34 ms` | `10.51 ms` (`1.10%`) | **399.01 Mblk/s** | **51.07 Gbps** |
| **SM4-ECB 标准** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M 块) | `10.35 ms` | `10.50 ms` (`1.08%`) | **399.35 Mblk/s** | **51.12 Gbps** |
| **SM2 原文签名 Raw 64B** (`sign_messages_batch_cuda`) | `4,096 × 64B` *(独立密钥/ID)* | `0.74 ms` | `0.64 ms` (`1.21%`) | **6,397,383 op/s** | `0.156 µs/op` |
| **SM2 原文验签 Raw 64B** (`verify_messages_batch_cuda`) | `4,096 × 64B` *(独立密钥/ID)* | `1.41 ms` | `0.97 ms` (`1.22%`) | **4,220,728 op/s** | `0.237 µs/op` |
| **SM2 原文签名 + DER** | `4,096 × 64B` *(独立密钥/ID)* | `(warm)` | `0.76 ms` (`0.46%`) | **5,372,583 op/s** | `0.186 µs/op` |
| **SM2 DER + 原文验签** | `4,096 × 64B` *(独立密钥/ID)* | `(warm)` | `1.01 ms` (`0.26%`) | **4,061,386 op/s** | `0.246 µs/op` |
| **SM9-IBS KeyGen** (`sm9_ibs_keygen_batch_cuda`) | `1,024` 独立 ID | `1.87 ms` | `1.51 ms` (`0.50%`) | **679,673 op/s** | `1.471 µs/op` |
| **SM9-IBS Sign** (`sm9_ibs_sign_batch_cuda`) | `1,024 × 64B` | `13.23 ms` | `10.26 ms` (`0.13%`) | **99,758 op/s** | `10.024 µs/op` |
| **SM9-IBS Verify** (`sm9_ibs_verify_batch_cuda`, 含 $G_2$ 检) | `1,024 × 64B` | `19.42 ms` | `17.44 ms` (`0.20%`) | **58,722 op/s** | `17.030 µs/op` |
| **SM9-IBE KEM Encap** (`sm9_ibe_kem_encap_batch_cuda`) | `1,024` (32B key) | `11.49 ms` | `10.72 ms` (`0.14%`) | **95,551 op/s** | `10.466 µs/op` |
| **SM9-IBE KEM Decap** (`sm9_ibe_kem_decap_batch_cuda`, 含 $G_2$ 检) | `1,024` (32B key) | `8.16 ms` | `6.95 ms` (`0.08%`) | **147,271 op/s** | `6.790 µs/op` |
| **SM9-KA MsgExch** (`sm9_ka_msg_exchange_batch_cuda`) | `1,024` 独立 ID | `2.24 ms` | `2.16 ms` (`0.14%`) | **473,452 op/s** | `2.112 µs/op` |
| **SM9-KA Initiator / Responder** (`sm9_ka_session_key_batch_cuda`, 含 $G_2$ 检) | `1,024` (32B key) | `21.83 ms` / `(warm)` | `20.50` / `20.63 ms` | **49,946 / 49,644 op/s** | `20.02 / 20.14 µs/op` |

> **全新进程真冷启动（`./build/bench_e2e --cold <op>`，含 CUDA 上下文初始化，均 PASS）**：`sm3` `87.62 ms` · `sm4_ctr` `86.63 ms` · `sm4_ecb` `86.87 ms` · `sm2_keygen` `91.25 ms` · `sm9_ibs_keygen` `114.55 ms` · `sm9_ibe_keygen` `115.76 ms` · `sm9_ka_keygen` `132.74 ms`。

---

## 3. 12-GPU 全域对比与交互看板（全量 v11.0）

- **完整数据与可视化**：**[在线交互对比看板 (`lcy1317.github.io/guomi-gpu`)](https://lcy1317.github.io/guomi-gpu/)** · [360 行明细 CSV](benchmarks/results/guomi_v9_gpu_matrix.csv) · [本地离线页面 (`docs/index.html`)](docs/index.html)
- **口径标注**：全部 12 款 GPU（**7 款自有裸机 + 5 款 Vast.ai 云端参考**）均已完成 **`v11.0`** 统一实测，覆盖全部 30 项算子（360/360 行均通过 35/35 合规测试与批输出校验，0 缺失项）；标注 `Vast.ai` 的 5 卡受租赁宿主机功耗墙/散热/虚拟化影响，**仅作同实例相对基线倍率及同卡 RTX 3080 对照 GAPS 论文参考**。

| GPU 型号 | 版本 | 测试环境 | 架构 / SMs / VRAM | SM3 Multi (同卡) | SM4 最强 (同卡) | SM2 Sign (同卡) | SM2 Verify (同卡) | SM9 Pairing (vs GAPS T4) | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | `v11.0` | Vast.ai (320W) | `sm_86` · 68 · 10GB | **3,123.0 Gbps** (12.37×) | **1,796.1 Gbps** (1.48×) | **277.5M** (34.0×) | **10.48M** (3.43×) | **0.81M** (**5.12× 同卡**) | **0.79M** / `0.77M` |
| **RTX 4060 Ti** | `v11.0` | 自有实测 | `sm_89` · 34 · 8GB | **1,964.5 Gbps** (8.60×) | **1,005.7 Gbps** (1.17×) | **140.0M** (27.5×) | **6.60M** (3.68×) | **0.83M** (5.20×) | **0.79M** / `0.77M` |
| **RTX 4070 SUPER** | `v11.0` | 自有实测 | `sm_89` · 56 · 12GB | **3,228.2 Gbps** (9.09×) | **1,747.9 Gbps** (1.19×) | **286.6M** (28.4×) | **13.05M** (3.89×) | **1.60M** (10.07×) | **1.53M** / `1.48M` |
| **RTX 4080 SUPER** | `v11.0` | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,816.5 Gbps** (9.85×) | **2,535.5 Gbps** (1.25×) | **385.2M** (27.6×) | **18.64M** (4.03×) | **2.23M** (14.05×) | **2.13M** / `2.07M` |
| **RTX 4090** | `v11.0` | 自有实测 | `sm_89` · 128 · 24GB | **6,890.7 Gbps** (12.44×) | **3,687.6 Gbps** (1.20×) | **587.7M** (35.1×) | **26.91M** (4.01×) | **3.35M** (21.05×) | **3.23M** / `3.08M` |
| **RTX 5060** | `v11.0` | 自有实测 | `sm_120` · 30 · 8GB | **2,137.8 Gbps** (7.14×) | **1,228.5 Gbps** (1.60×) | **210.3M** (37.5×) | **8.56M** (4.10×) | **1.07M** (6.72×) | **1.01M** / `0.98M` |
| **RTX 5060 Ti** | `v11.0` | 自有实测 | `sm_120` · 36 · 16GB | **2,762.4 Gbps** (7.89×) | **1,493.0 Gbps** (1.60×) | **256.2M** (34.5×) | **10.71M** (4.23×) | **1.34M** (8.41×) | **1.27M** / `1.23M` |
| **RTX 5070** | `v11.0` | Vast.ai (180W) | `sm_120` · 48 · 12GB | **3,542.1 Gbps** (6.03×) | **2,007.9 Gbps** (1.58×) | **325.8M** (34.2×) | **13.64M** (3.93×) | **1.71M** (10.77×) | **1.62M** / `1.58M` |
| **RTX 5070 Ti** | `v11.0` | 自有实测 | `sm_120` · 70 · 16GB | **5,093.3 Gbps** (9.42×) | **2,832.6 Gbps** (1.63×) | **461.1M** (36.9×) | **19.83M** (4.44×) | **2.46M** (15.46×) | **2.33M** / `2.26M` |
| **RTX 5080** | `v11.0` | 自有实测 | `sm_120` · 84 · 16GB | **5,601.1 Gbps** (8.69×) | **3,188.6 Gbps** (1.54×) | **493.1M** (34.8×) | **21.55M** (4.42×) | **2.72M** (17.14×) | **2.57M** / `2.51M` |
| **RTX 5090** | `v11.0` | Vast.ai (600W) | `sm_120` · 170 · 32GB | **12,359.4 Gbps** (13.08×) | **6,030.7 Gbps** (1.39×) | **999.0M** (35.9×) | **46.03M** (4.87×) | **5.83M** (36.68×) | **5.56M** / `5.36M` |
| **B200** | `v11.0` | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **7,912.3 Gbps** (2.34×) | **4,672.8 Gbps** (1.82×) | **629.7M** (23.4×) | **21.24M** (2.63×) | **2.95M** (18.58×) | **2.83M** / `2.74M` |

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
- **SM9**：GAPS 论文 (*Cybersecurity* 2024, RTX 3080 68 SMs) Table 4 原语 & Table 2 协议数据；同款 **RTX 3080 (`sm_86`, 68 SMs)** 直接同卡实测 `v11.0` Pairing `813,679` vs `158,991.15 op/s`（**`5.12×`**）、GT fixed Exp **`32.77×`**（全 7 项原语 `5.12×–32.77×`）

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
