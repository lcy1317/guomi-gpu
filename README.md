# guomi-gpu

> 面向国密核心算法（**SM2 / SM3 / SM4 / SM9**）的极致性能异构 GPU 加速框架，支持 **CUDA / OpenCL / KUDA / CPU** 多后端内核动态选择与统一算法管线调度。
>
> **当前版本**：**v6.0**（`CUDA 主力后端 + CPU 参考对拍 + 全套 SM2/SM3/SM4/SM9 已完成并通过全部 25 项 GM/T 官方标准向量、Divsteps-30 边界校验与 8,192 点逐比特一致性校验`；`OpenCL` 与 `KUDA` 跨硬件后端已预留 HAL 抽象与 CMake 开关，标注 `[待完成]`）。

---

## 1. v6.0 综合优化战绩与理论 Upper Bound 达成度（RTX 5060 Ti）

以 **v5.0**（已较 v1.0 提速 `3.28×`、较开源/GAPS 领先 `21.60×`）为基线，**v6.0** 首先对 NVIDIA GeForce RTX 5060 Ti（Blackwell CC 12.0 / `sm_120`，36 SMs）的全部底层硬件执行管线（`IADD3` / `LOP3` / `SHF` / `IMAD.WIDE.U32` / `GDDR7`）进行了第一性原理微基准标定，基于各算法严格必需的 CUDA 指令数量与访存字节数推导出 **25 项算子的第一性原理理论上限（Theoretical Upper Bound, `UB`）**，随后精准消除 v5.0 在 **SM9 配对与 $\mathbb{F}_{p^{12}}$ 扩域塔** 上的局部栈 L1 抖动与寄存器瓶颈（**8-Warp/SM 零 Bank 冲突 SoA 共享内存 Miller Loop + 3-Lane Warp 协同 Lazy-6 $\mathbb{F}_{p^6}/\mathbb{F}_{p^{12}}$ 引擎 + 单核 L2 驻留融合 `GT Exp` + `OCC=12` 低寄存器 Karabina / G2 + 2-Wave 零栈 SM2**），将全套国密算法推至硅片理论上限：

- **第一性原理理论上限（`UB`）达成度（RTX 5060 Ti `sm_120`）**：
  - **全部 25 项算子平均达成理论 `UB` 的 `87.41%`**（范围 **`75.8% – 99.1%`**；其中 **9 项 ≥ 90% UB**、**22 项 ≥ 80% UB**）；
  - **分族 `UB` 达成度**：
    - **SM4 (3 项)**：均值 **`97.99%` of UB**（`SM4-CTR BS32` **`99.1%`**, `SM4-ECB 0-BC` **`95.7%`**, `ncu` 硬件 Compute/Memory SOL **`95.3%–98.1%`**）；
    - **SM3 (2 项)**：均值 **`90.50%` of UB**（`64B-block` **`93.2%`**, `Multi-Block` **`87.8%`**, `ncu` SOL **`86.0%–88.2%`**）；
    - **SM2 (4 项)**：均值 **`89.73%` of UB**（`Unknown PMul` **`91.4%`**, `Verify` **`91.2%`**, `Sign` **`89.4%`**, `Fixed PMul` **`86.9%`**）；
    - **SM9 (16 项)**：均值 **`84.47%` of UB**（`G2 fixed PM` **`95.8%`**, `IBE/KA KeyGen` **`94.9%`**, `G2 PM` **`89.7%`**, `G1 fixed PM` **`87.9%`**, `Pairing` **`83.0%`**）；
- **v6.0 相对 v5.0 的核心突破（10 轮干净实测均值，极低 CV `0.028%–0.481%`）**：
  - **SM9 配对与 $\mathbb{F}_{p^{12}}$ 重负载 5 项平均再提速 `+12.92%`**：
    - **GT Exp (GLS)**：`2,347,549` → **`2,681,537 op/s`**（**`+14.23%`**，**8.54× GAPS**，`ncu` SM **`99.85%`**，单核 23.73 MiB 100% L2 驻留融合 3-Lane 协同 Lazy-6）；
    - **SM9-IBE Decap**：`1,007,549` → **`1,137,849 op/s`**（**`+12.93%`**，**7.67× GAPS**）；
    - **Pairing `e(P1, P2)`**：`1,012,616` → **`1,142,612 op/s`**（**`+12.84%`**，**7.19× GAPS**，站稳 **114 万次/秒**）；
    - **SM9-KA SKeyGen**：`689,144` → **`774,833 op/s`**（**`+12.43%`**，**9.93× GAPS**）；
    - **SM9-IBS Verify**：`964,578` → **`1,081,893 op/s`**（**`+12.16%`**，**12.29× GAPS**，首次突破 **108 万次/秒**）；
    - **G2 PM (GLS)**：`4,614,222` → **`4,702,068 op/s`**（**`+1.90%`**，**7.42× GAPS**，`89.7%` of UB）；
  - **全量 16 项 SM9 算术平均 `+4.01%`**（几何 **`+3.84%`**）；**全部 25 项算术平均 `+2.55%`**（几何 **`+2.42%`**）；
  - **累计跨越（v6.0 相对 v1.0 与开源/论文）**：全部 25 项相对 v1.0 算术平均 **`3.35×`（`+235.35%`）**、几何平均 **`2.97×`（`+197.45%`）**；相对开源 SOTA / GAPS 论文算术平均 **`21.79×`**、几何平均 **`11.79×`**，最高达 **89.39× GAPS（SM9-KA KeyGen）**、**89.29× GAPS（SM9-IBE KeyGen）**、**74.94× GAPS（SM9-IBS KeyGen）**、**38.36× gECC（SM2 Fixed PMul）**、**31.77× gECC（SM2 Sign）**、**27.24× BESTICSP（SM4-CTR BS32）**、**7.59× firefrogliu（SM3）**！
- **硬件 SM 占用率（Nsight Compute `ncu` 2026.2.1.0 全量实测）**：
  - 全部 **25 / 25** 项基准算子硬件 `sm__cycles_active.avg.pct_of_peak_sustained_elapsed`（多核管线按实测内核耗时加权）均严格 **≥ 99.11%**（范围 **99.11%–99.91%**，全量均值 **99.56%**，其中 SM9 16 项均值 **99.59%**）。
- **标准合规性与 100% 零水分评测**：
  - 全部 **25 / 25** 项 **GM/T 0002 / 0003 / 0004 / 0044** 官方标准向量、Divsteps-30 边界对拍及 8,192 点逐比特一致性测试 100% PASS；
  - SM2 批量 **589,824 / 589,824** 条独立随机签名 GPU 端全部验签 VALID；SM4 严格采用 **108 MiB 真伪随机明文**。

---

## 2. 第一性原理 CUDA 计算量理论 Upper Bound（`UB`）建模与标定

### 2.1 RTX 5060 Ti (`sm_120`, 36 SMs) 底层硬件执行管线微基准标定

通过独立微基准内核（纯寄存器依赖拆散循环 + 零计算流式访存内核）并结合 `ncu` 硬件计数器，标定出 RTX 5060 Ti 在满载稳态 P0 Boost 频率（`f ≈ 2.76 GHz`，`ncu` 锁频 `2.56–2.57 GHz`）下的真实物理管线天花板：

| 硬件执行管线 / 原语 | `sm_120` 单 SM 吞吐 | 全卡 36 SMs 物理天花板 (`2.76 GHz` P0) | 用途与说明 |
| :--- | ---: | ---: | :--- |
| **`IADD3`** (3 输入 32-bit 加法) | `128 ops/clk/SM` | **`12.718 TOPS`** (`4,608 ops/clk`) | 进位链、域加减、SM3 模加 |
| **`LOP3.B32` / `SHF` / `IMAD32`** | `64 ops/clk/SM` | **`6.359 TOPS`** (`2,304 ops/clk`) | SM3 循环移位与逻辑函数、SM4 比特切片 `91-LOP3` S-box |
| **`IMAD.WIDE.U32`** (`32×32→64` 乘加) | `32 ops/clk/SM` | **`3.180 TOPS`** (`1,152 ops/clk`) | 256-bit `8×32` Comba / Montgomery 域乘核心瓶颈管线 |
| **SM9 $\mathbb{F}_q$ `fp_mul` / `fp_sqr` 标定天花板** | `136` / `108` `IMAD.WIDE` + 进位 | **`20.38 Gmul/s`** / **`25.80 Gsqr/s`** | 含完整进位链与模 $q$ 条件减（纯 `IMAD.WIDE` 管线密度 `87.2%`） |
| **SM2 $\mathbb{F}_p$ `fp_mul` / `fp_sqr` 标定天花板** | `64` / `44` `IMAD.WIDE` + `R64` Solinas | **`32.50 Gmul/s`** / **`43.95 Gsqr/s`** | 零乘 Solinas 约减使单次域乘仅需 `64` 条 `IMAD.WIDE` |
| **GDDR7 显存带宽天花板** (标称 448 GB/s) | — | **只读 `425.56 GB/s`** (`3,404.5 Gbps`)<br>**双向读写 `381.96 GB/s`** (`1,527.8 Gbps` 对称吞吐) | 零密码学裸对拷实测物理上限；约束 SM4 双向与 SM3 64B 块 |

### 2.2 各国密算法最小必需 CUDA 计算量与 Roofline 上界公式

对任意算子 $A$，其第一性原理理论上限定义为计算上界与显存带宽上界的较小值：
$$\text{UB}(A) = \min\!\left(\frac{R_{\text{compute}}}{C_{\min}(A)},\;\frac{\text{BW}_{\text{DRAM}}}{B_{\min}(A)}\right)$$

- **SM9 算子（以标定 `SM9 FpM-eq = 20.38 Gmul/s` 计，严格计入全部必需域加/减与扩域塔运算）**：
  - 基础扩域成本：`fp2_mul_in = 3.43 M-eq`，`fp2_sqr_in = 2.34 M-eq`，`fp6_mul (Karatsuba) = 23.64 M-eq`，`fp6_mul_coop3 (Lazy-6, 6 MontRed, 30/32 lanes) = 19.0 M-eq`，`fp12_mul_sparse = 39.3 M-eq`，`fp12_mul_coop3 = 59.7 M-eq`，`fp12_sqr_cyc_coop3 = 23.3 M-eq`，`fp12_sqr_kara = 14.9 M-eq`，`divsteps-30 inv ≈ 34 M-eq`。
  - **Pairing `e(P1, P2)`**：Miller Loop（65 `line_dbl` + 12 `line_add` + 64 `fp12_sqr` + 76 `fp12_mul_sparse` = `7,968 M-eq`）+ Final Exp（Easy `160` + `3×` Karabina/Coop3 `exp_t` `5,748` + Scott 合并 `923`）= **`14,799 M-eq`** → **`UB = 1,377,120 op/s`**（v6.0 实测 `1,142,612 op/s` = **`83.0%`**）。
  - **G1 PM (`1,612 M-eq`) / G1 fixed PM (`101.7 M-eq`) / G2 PM (`3,888 M-eq`) / G2 fixed PM (`379.3 M-eq`) / GT Exp (`5,763 M-eq`) / GT fixed Exp (`626 M-eq`)**：均按实际窗口与分解公式严格累加。
- **SM2 算子（以标定 `SM2 FpM-eq = 32.50 Gmul/s` 计）**：
  - **SM2 Verify (`2,893 M2-eq`)** & **Unknown PMul (`2,762 M2-eq`)**：`16P` 预计算 `264` + 250 次 `a=-3` 倍点 (`7.74 M2-eq`) + 50/61 次混合点加 (`11.13 M2-eq`) → **`UB = 11.23M / 11.77M op/s`**（v6.0 达成 **`91.2% / 91.4%`**！）。
  - **SM2 Sign / Fixed PMul**：2 阶段管线理论下界 $t_{\min} = C_{s1}/R_{\text{SM2}} + B_{s2}/\text{BW}_{\text{RW}}$（`90.4 M2-eq + 384 B` / `92.6 M2-eq + 320 B`）→ **`UB = 264.1M / 271.2M op/s`**（v6.0 达成 **`89.4% / 86.9%`**）。
- **SM3 / SM4 算子**：
  - **SM3**：单 64B 块需 `~1,075` 条 64-wide `SHF/LOP3` 指令（计算上界 `6.359e12 / 1,075 × 512b = 3,028.7 Gbps`）；64B 独立块需 `64B 读 + 32B 写 = 96B/blk`（带宽上界 `425.56 / 96 × 512b = 2,269.7 Gbps`）→ v6.0 分别达成 **`93.2%`** 与 **`87.8%`**（与 `ncu` 实测 `86.0% / 88.2%` SOL 高度吻合）。
  - **SM4**：双向读写 `32B/blk` 带宽上界 **`1,527.8 Gbps`**；`91-LOP3` BS32 每块需 `~540` 条 `LOP3`（计算上界 **`1,507.3 Gbps`**）→ v6.0 `SM4-CTR BS32` 达成 **`99.1%` of UB**（`ncu` Compute SOL **`98.1%`**），`SM4-ECB 0-BC` 达成 **`95.7%` of UB**（`ncu` SOL **`95.3%`**）。

> **为什么 SM9 平均处于 `84.5%` of UB（部分重扩域内核处于 `75.8%–83.0%`），而 SM2/SM3/SM4 已达 `89.7%–98.0%`？**
> 在 Blackwell `sm_120` 架构上，`SM4`/`SM3`/`SM2` 均可在 **16–32 warps/SM** 且 **0 溢出**下运行，完全隐藏长延迟与管线气泡；而 SM9 $\mathbb{F}_{p^{12}}$（单元素 384 B = 96 个 32-bit 寄存器）受限于每线程 255 寄存器硬上限，即便采用 v6.0 8-Warp SoA SMEM 与 3-Lane Warp 协同，也只能以 **8–12 warps/SM** 驻留，同时 `IMAD.WIDE` (`32-wide`) 与 `IADD3` 进位链/`SHFL.SYNC`/`LDS` 之间存在约 10%–18% 不可消除的指令级依赖与访存延迟气泡。v6.0 通过消除局部栈 L1 抖动与 2.43 GiB DRAM 查表，已将 `Pairing` 从 v5.0 的 `73.5%` 推升至 **`83.0%` of UB**，`GT Exp` 从 `66.4%` 推升至 **`75.8%` of UB**，全套 25 项均值达 **`87.41%` of UB**。

---

## 3. 全套国密算法完整对比大表（开源 / GAPS · v1.0–v5.0 · v6.0 优化版 · 理论 `UB` 达成度）

> **测试平台**：NVIDIA GeForce RTX 5060 Ti（Blackwell CC 12.0 / `sm_120`，36 SMs / 4,608 CUDA Cores，L2 32 MiB，16 GiB GDDR7 448 GB/s，CUDA 13.2.78，`ncu` 2026.2.1.0，10 轮干净实测均值）。
> **说明**：SM9 论文基线为 GAPS（*Cybersecurity* 2024，RTX 3080 68 SMs）；SM2 / SM3 / SM4 开源基线均拉取源码并在**同一张 RTX 5060 Ti** 上编译同机实测。

| 算法族 | 算子 / 密码方案 | 开源最优 / GAPS 论文 | `guomi-gpu` v1.0 | `guomi-gpu` v4.0 | `guomi-gpu` v5.0 基线 | **`guomi-gpu` v6.0 优化版** | **v6.0 相对 v5.0** | **理论上限 (`UB`)** | **达成 `% of UB`** | **v6.0 相对开源 / GAPS** | v6.0 CV | `ncu` SM 活跃率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 曲线** | **Pairing `e(P1, P2)`** | 158,991 op/s *(GAPS)* | 550,071 op/s | 1,003,827 op/s | 1,012,616 op/s | **1,142,612 op/s** | **+12.84%** | **1,377,120 op/s** | **83.0%** | **7.19×** | 0.054% | **99.11%** |
| **SM9 曲线** | **G1 PM (L2 驻留符号 `w=5` GLV)** | 2,585,631 op/s *(GAPS)* | 3,792,569 op/s | 9,750,904 op/s | 10,271,014 op/s | **10,260,994 op/s** | **-0.10%** | **12,642,680 op/s** | **81.2%** | **3.97×** | 0.087% | **99.75%** |
| **SM9 曲线** | **G1 fixed PM (`w=26` SoA XYZZ+Div30)** | 26,870,531 op/s *(GAPS)* | 40,096,641 op/s | 171,979,601 op/s | 175,900,395 op/s | **176,071,891 op/s** | **+0.10%** | **200,393,314 op/s** | **87.9%** | **6.55×** | 0.295% | **99.80%** |
| **SM9 曲线** | **G2 PM (4D-GLS OCC12 Split+Div30)** | 633,403 op/s *(GAPS)* | 1,336,025 op/s | 4,538,433 op/s | 4,614,222 op/s | **4,702,068 op/s** | **+1.90%** | **5,241,770 op/s** | **89.7%** | **7.42×** | 0.056% | **99.31%** |
| **SM9 曲线** | **G2 fixed PM (`w=22` SoA XYZZ+Div30)** | 5,189,675 op/s *(GAPS)* | 12,487,925 op/s | 50,493,546 op/s | 51,676,380 op/s | **51,480,229 op/s** | **-0.38%** | **53,730,556 op/s** | **95.8%** | **9.92×** | 0.145% | **99.91%** |
| **SM9 曲线** | **GT Exp (4D-GLS L2融合 3-Lane Coop3)** | 313,821 op/s *(GAPS)* | 459,853 op/s | 2,332,861 op/s | 2,347,549 op/s | **2,681,537 op/s** | **+14.23%** | **3,536,353 op/s** | **75.8%** | **8.54×** | 0.194% | **99.85%** |
| **SM9 曲线** | **GT fixed Exp (零溢出 `T2`+Coop3 Prep)** | 936,095 op/s *(GAPS)* | 5,834,762 op/s | 23,038,195 op/s | 24,641,598 op/s | **24,673,316 op/s** | **+0.13%** | **32,555,911 op/s** | **75.8%** | **26.36×** | 0.031% | **99.49%** |
| **SM9 方案** | **SM9-IBS KeyGen** | 2,038,071 op/s *(GAPS)* | 28,003,551 op/s | 140,608,588 op/s | 152,956,340 op/s | **152,733,129 op/s** | **-0.15%** | **176,145,203 op/s** | **86.7%** | **74.94×** | 0.028% | **99.80%** |
| **SM9 方案** | **SM9-IBS Sign** | 248,240 op/s *(GAPS)* | 2,240,623 op/s | 7,025,997 op/s | 7,497,130 op/s | **7,413,779 op/s** | **-1.11%** | **9,314,442 op/s** | **79.6%** | **29.87×** | 0.073% | **99.67%** |
| **SM9 方案** | **SM9-IBS Verify** | 88,025 op/s *(GAPS)* | 487,079 op/s | 951,414 op/s | 964,578 op/s | **1,081,893 op/s** | **+12.16%** | **1,319,521 op/s** | **82.0%** | **12.29×** | 0.189% | **99.13%** |
| **SM9 方案** | **SM9-IBE KeyGen** | 550,718 op/s *(GAPS)* | 10,719,448 op/s | 47,097,798 op/s | 49,293,453 op/s | **49,172,911 op/s** | **-0.24%** | **51,817,951 op/s** | **94.9%** | **89.29×** | 0.176% | **99.90%** |
| **SM9 方案** | **SM9-IBE Encap** | 238,001 op/s *(GAPS)* | 2,104,309 op/s | 7,064,326 op/s | 7,537,837 op/s | **7,473,921 op/s** | **-0.85%** | **9,331,502 op/s** | **80.1%** | **31.40×** | 0.083% | **99.70%** |
| **SM9 方案** | **SM9-IBE Decap** | 148,261 op/s *(GAPS)* | 545,881 op/s | 995,953 op/s | 1,007,549 op/s | **1,137,849 op/s** | **+12.93%** | **1,376,562 op/s** | **82.7%** | **7.67×** | 0.086% | **99.11%** |
| **SM9 方案** | **SM9-KA KeyGen** | 550,348 op/s *(GAPS)* | 10,659,263 op/s | 46,978,796 op/s | 49,145,341 op/s | **49,197,323 op/s** | **+0.11%** | **51,817,951 op/s** | **94.9%** | **89.39×** | 0.142% | **99.90%** |
| **SM9 方案** | **SM9-KA MsgExch** | 1,137,015 op/s *(GAPS)* | 3,791,896 op/s | 9,685,446 op/s | 10,236,210 op/s | **10,249,689 op/s** | **+0.13%** | **12,642,680 op/s** | **81.1%** | **9.01×** | 0.100% | **99.75%** |
| **SM9 方案** | **SM9-KA SKeyGen** | 77,997 op/s *(GAPS)* | 234,174 op/s | 680,059 op/s | 689,144 op/s | **774,833 op/s** | **+12.43%** | **964,140 op/s** | **80.4%** | **9.93×** | 0.122% | **99.31%** |
| **SM2 椭圆曲线** | **SM2 Sign (2-Wave L2-2K+Solinas Div30)** | 7,431,141 op/s *(gECC)* | 62,879,967 op/s | 219,587,663 op/s | 235,662,040 op/s | **236,102,845 op/s** | **+0.19%** | **264,069,676 op/s** | **89.4%** | **31.77×** | 0.079% | **99.19%** |
| **SM2 椭圆曲线** | **SM2 Verify (L1-Prefetch Split+Div30)** | 2,529,196 op/s *(gECC)* | 4,639,359 op/s | 10,006,162 op/s | 10,271,482 op/s | **10,243,640 op/s** | **-0.27%** | **11,234,013 op/s** | **91.2%** | **4.05×** | 0.059% | **99.84%** |
| **SM2 椭圆曲线** | **SM2 Fixed PMul (2-Wave L2-2K+Div30)** | 6,144,491 op/s *(gECC)* | 65,788,986 op/s | 229,515,493 op/s | 235,206,433 op/s | **235,681,876 op/s** | **+0.20%** | **271,222,126 op/s** | **86.9%** | **38.36×** | 0.142% | **99.12%** |
| **SM2 椭圆曲线** | **SM2 Unknown PMul (K=32 Cached Div30)** | 3,932,695 op/s *(gECC)* | 4,626,240 op/s | 10,384,278 op/s | 10,755,807 op/s | **10,756,799 op/s** | **+0.01%** | **11,766,836 op/s** | **91.4%** | **2.74×** | 0.043% | **99.86%** |
| **SM3 杂凑** | **SM3 64B-block 批处理 (64 MiB)** | 350.27 Gbps *(firefrogliu)* | 2,107.57 Gbps | 2,114.12 Gbps | 2,105.86 Gbps | **2,114.86 Gbps** | **+0.43%** | **2,269.65 Gbps** | **93.2%** | **6.04×** | 0.481% | **99.22%** |
| **SM3 杂凑** | **SM3 多块合并流 (360 MiB, FMA双发)** | 350.27 Gbps *(firefrogliu)* | 2,475.71 Gbps | 2,687.20 Gbps | 2,688.51 Gbps | **2,659.75 Gbps** | **-1.07%** | **3,028.68 Gbps** | **87.8%** | **7.59×** | 0.059% | **99.72%** |
| **SM4 分组密码** | **SM4-CTR 最强 (91-LOP3 BS32)** | 934.89 Gbps *(caixianzhang)* | 989.71 Gbps | 1,495.79 Gbps | 1,494.19 Gbps | **1,494.48 Gbps** | **+0.02%** | **1,507.33 Gbps** | **99.1%** | **1.60×** | 0.177% | **99.55%** |
| **SM4 分组密码** | **SM4-ECB 最强 (0-BC 流式步长1)** | 934.89 Gbps *(caixianzhang)* | 973.01 Gbps | 1,451.84 Gbps | 1,460.94 Gbps | **1,461.53 Gbps** | **+0.04%** | **1,527.84 Gbps** | **95.7%** | **1.56×** | 0.141% | **99.41%** |
| **SM4 分组密码** | **SM4-CTR Bitsliced-32 (恒定时间)** | 54.87 Gbps *(BESTICSP)* | 182.98 Gbps | 1,495.79 Gbps | 1,494.19 Gbps | **1,494.48 Gbps** | **+0.02%** | **1,507.33 Gbps** | **99.1%** | **27.24×** | 0.177% | **99.55%** |
| **分族小结** | **SM9 (16 项) · SM2 (4 项) · SM3 (2 项) · SM4 (3 项)** | — | v1.0 | v4.0 | v5.0 | **SM9 `+4.01%` (配对/GT 5 项 `+12.92%`) · SM2 `+0.03%` · SM4 `+0.03%`** | **重负载大幅跃升** | 第一性原理精确建模 | **SM4 `98.0%` · SM3 `90.5%` · SM2 `89.7%` · SM9 `84.5%`** | 全面领先开源/论文 | — | **99.11%–99.91%** |
| **全量综合汇总** | **全部 25 项基准算子综合均值** | 开源最优 / GAPS | `guomi-gpu` v1.0 | `guomi-gpu` v4.0 | `guomi-gpu` v5.0 | **`guomi-gpu` v6.0** | **算术 `+2.55%` / 几何 `+2.42%`** | **25 项全覆盖** | **均值 `87.41%` (9/25 ≥90%, 22/25 ≥80%)** | **算术 `21.79×` / 几何 `11.79×`（最高 `89.39×`）** | **极低 CV** | **均值 `99.56%` (25/25 ≥99.11%)** |

---

## 4. v6.0 核心架构与 Blackwell `sm_120` 微架构突破详解

### 4.1 8-Warp/SM 零 Bank 冲突 SoA 共享内存 Miller Loop（`sm9_v6_coop.cuh`）
- **根因诊断（`ncu` X 光定位）**：v5.0 `k_sm9_miller_v4` 虽仅读取 192 B 输入 `(P, Q)`，但因将 `Fp12&`/`Fp6&` 传入 `__noinline__` 子函数产生了 **`2,144 B/线程`（`548 KiB/SM`）局部 ABI 栈帧**，将 128 KiB L1 缓存彻底打穿至 L2（`Mem SOL = 41.15%`, `Long Scoreboard = 0.73`）。
- **v6.0 解法**：
  - 将 Miller 累加器 `f` 置入 **零 Bank 冲突 SoA 共享内存 `s_f[96 * 64]`**（每 64 线程块 `24,576 B`，配合 `cudaFuncAttributePreferredSharedMemoryCarveout = 100`，精确避开 Blackwell 每块 1 KiB SMEM 保留上限，`4 块 × 24 KiB = 96 KiB/SM` 达成**满载 8 Warps/SM**）；
  - 在 `fp12_sqr_zstack_64` 与分阶段零溢出 `fp12_mul_sparse_zstack_64` 中直接内联 `fp6_mul_in_v6` / `fp6_mul_01_in_v6` / `fp6_mul_1_in_v6`，将 `Mem SOL` 从 `41.15%` 断崖式压降至 **`15.32%`**，单 Miller Loop 提速 **`+18.1%`**，直接驱动 **Pairing (`+12.84%`, `1.143M op/s`)、IBE Decap (`+12.93%`, `1.138M op/s`)、IBS Verify (`+12.16%`, `1.082M op/s`)** 全线突破！

### 4.2 3-Lane Warp 协同 Lazy-6 $\mathbb{F}_{p^6}/\mathbb{F}_{p^{12}}$ 引擎与单核 L2 驻留融合 `GT Exp`
- **3-Lane 协同 Lazy-6（`fp6_mul_coop3_lo` / `fp6_sqr_coop3_lo` / `fp12_sqr_cyc_coop3_lo` / `fp12_mul_coop3_ni`）**：
  - 每 3 个相邻线程（`r = 0, 1, 2`，30/32 活跃 Lane = 每 Warp 10 个并发算子，无死锁 `__shfl_sync(0x3FFFFFFFu, ...)` 寄存器直连）协同持有一个 $\mathbb{F}_{p^6}$ 或 $\mathbb{F}_{p^{12}}$ 元素，将单线程 255 寄存器压力削减至 **168 寄存器（`OCC = 12 Warps/SM`，并行度 `+50%`）**；
  - 利用 17-Word 有符号 `U544` 累加器实现 **Lazy-6 延迟约减**（每次 $\mathbb{F}_{p^6}$ 乘仅需 **6 次** Montgomery 约减而非 12 次，每次 $\mathbb{F}_{p^{12}}$ 乘节省 **18 次** Montgomery 约减），直接加速 `k_exp_t_p3_coop3` (`+15.0%`)、`k_fe_combine_coop3` (`+19.6%`)、`k_gt_torus_prep_full/w0_coop3` (`0 B` 溢出)。
- **单核持久化 L2 驻留融合 `GT Exp (GLS)` & `SM9-KA SKeyGen` Stage 3**：
  - 将 v5.0 分离式 `pre + loop`（需读写 `2.43 GiB` 查表显存 + `10.87 GiB` 冷表读取）融合为 **单次启动 432 个常驻 Warp（`4,320` 永久槽位，总表容量 `23.73 MiB ≤ 32 MiB L2`，`OCC = 12`，`0 B` 溢出）**；
  - 彻底消除全部表 DRAM 写入与冷读，将 **GT Exp (GLS)** 推升 **`+14.23%`** 至 **`2,681,537 op/s`**（`ncu` SM 活跃率高达 **`99.85%`**），同步带动 **SM9-KA SKeyGen** 跃升 **`+12.43%`** 至 **`774,833 op/s`**！

### 4.3 `OCC=12` 低寄存器 Karabina / G2 与 SoA XYZZ / 2-Wave SM2
- **低寄存器 `fp4_sqr_lo`（峰值 68 寄存器 vs 102）+ `k_exp_t_p1_v6` (`OCC=12`)**：38 步 Karabina 压缩平方在 12 Warps/SM 下运行，`3×` 调用单次配对再提速 `+6.3%`。
- **G2 Unknown PM (`OCC=12` 内联 `g2_dbl_lo_in`/`g2_add_mixed_lo_in`)**：`G2 PM (GLS)` 提速 `+1.90%` 至 **`4,702,068 op/s`（`89.7%` of UB）**；G1/G2 Fixed PM 全面切换 SoA `d_ZZ`/`d_ZZZ` + `K=32` `divsteps-30`，`G2 fixed PM` 达成 **`95.8%` of UB**（`99.91%` `ncu` SM%）。
- **SM2（GM/T 0003-2012）**：2-Wave L2 分块零栈 `Sign`/`Fixed PMul`（`TILE = 589,824`，Stage 2 精确 2 个完整 Wave，`99.12%–99.19%` SM%）、Verify `L1` 预取与 Unknown PMul `K=32` 缓存 `divsteps-30`，全族 4 项均达 **`86.9%–91.4%` of UB**。
- **SM3 / SM4**：Blackwell ALU+FMA 双发 SM3 达 **`2,659.75 Gbps` / `2,114.86 Gbps`（`90.5%` of UB）**；91-LOP3 恒定时间 Bitsliced-32 SM4-CTR 达 **`1,494.48 Gbps`（`99.1%` of UB, `98.1%` Compute SOL）**，步长 1 流式 0-BC SM4-ECB 达 **`1,461.53 Gbps`（`95.7%` of UB）**。

### 4.4 v6.0 探索与证伪记录（避免盲目引入负优化）

| 候选方向 | 原型实测结果（均 `bad=0`） | 结论与根因 |
| :--- | :--- | :--- |
| **8-Warp SoA SMEM Miller Loop (`k_sm9_miller_v6`)** | **`+18.1%`**（`Mem SOL: 41.2% → 15.3%`） | **✅ 采纳** — 消除 `548 KiB/SM` 局部栈 L1 抖动，驱动 Pairing `+12.84%` |
| **3-Lane Coop3 Lazy-6 + 单核 23.73 MiB L2 融合 `GT Exp`** | `GT Exp` **`+14.23%`**，`fe_combine` **`+19.6%`**，`exp_t_p3` **`+15.0%`** | **✅ 采纳** — 减半 MontRed + `OCC=12` + 消除 `13.3 GiB` DRAM 查表 |
| **`OCC=12` `fp4_sqr_lo` Karabina & 内联 G2 PM** | `exp_t_p1` **`+6.3%`**，`G2 PM` **`+1.90%`** | **✅ 采纳** — 提升 SM 驻留 Warp 50% |
| **3-Lane Coop3 应用于 Miller Loop / `k_gt_torus_s1`** | Miller `-19.7%`；`GT fixed` `-8.7%` | **❌ 放弃** — `fp6_mul_01` 原版已为 Lazy-6；`Torus s1` 随机查 1.125 GiB 表时 10 算子/Warp 会使 MLP 减半 |
| **2-Lane Coop2 应用于 Miller Loop / G2 PM** | `-30%` 至 `-70%` | **❌ 放弃** — AoS SMEM 16-way Bank 冲突与 168-reg 溢出、分支分歧 |

---

## 5. 总体 GPU 路径架构与后端选择

整体架构按 **“统一对外接口 → 后端选择器（BackendSelector）与硬件抽象层（HAL）→ 核心国密算法路径 → 多计算后端内核”** 分层解耦：

```mermaid
flowchart TD
    subgraph L1["1. 统一 C/C++ 接口与评测套件 [已完成]"]
        API["include/guomi_gpu/ (backend.h / sm9.h / guomi_all.h)"]
        TEST["tests/test_all (25 项 GM/T 0002/0003/0004/0044 合规、Div30 与 8192 点逐比特校验)"]
        BENCH["benchmarks/ (bench_sm9 / bench_sm234 压测套件)"]
    end

    subgraph L2["2. 后端选择与统一抽象层 (Backend HAL) [已完成]"]
        SEL["BackendSelector (Auto / Cuda / Kuda / OpenCL / Cpu 探测与路由)"]
        L2C["Warp 级持久化 Work-Stealing & L2 驻留工作池 (25/25 项 ncu SM ≥ 99.11%)"]
    end

    subgraph L3["3. 核心国密算法路径 [CUDA v6.0 已完成, 均值 87.4% UB]"]
        SM2["SM2 路径: 8×32 MAD96 + R64 & 零乘 Solinas Div30 / 2-Wave L2-2K Sign & Fixed / L1-Prefetch Verify"]
        SM3["SM3 路径: 16-Word 滚动寄存器 + Blackwell ALU/FMA 双发压缩 (90.5% UB)"]
        SM4["SM4 路径: 91-LOP3 Bitsliced-32 CTR (99.1% UB) & 32-Bank 0-BC 步长1 流式 ECB (95.7% UB)"]
        SM9["SM9 路径: 8-Warp SoA SMEM Miller / 3-Lane Coop3 Lazy-6 Fp6/Fp12 / L2融合 GT Exp / Div30"]
    end

    subgraph L4["4. 多内核计算后端"]
        CUDA["CUDA Backend [已完成] (NVIDIA PTX/SASS / ncu SM 均值 99.56%)"]
        CPU["CPU Fallback Backend [已完成] (标准参考对拍)"]
        OCL["OpenCL Backend [待完成] (AMD / Intel / ARM 跨平台路径)"]
        KUDA["KUDA Backend [待完成] (EwokOS 跨硬件 CUDA 兼容层)"]
    end

    API --> SEL
    TEST & BENCH --> API
    SEL --> L2C
    L2C --> SM2 & SM3 & SM4 & SM9
    SM2 & SM3 & SM4 & SM9 --> CUDA & CPU
    SEL -.-> OCL & KUDA
```

### 5.1 多后端支持状态

| 后端标识 | 目标硬件与生态 | 定位与特点 | 状态 |
| :--- | :--- | :--- | :--- |
| `cuda` | NVIDIA GPU（Volta / Ampere / Ada / Hopper / Blackwell `sm_120`） | 纯 PTX `8×32 MAD96` Comba、`divsteps-30`、8-Warp SoA SMEM Miller、3-Lane Coop3 Lazy-6 扩域塔、L2 驻留融合 `GT Exp` 与 Warp Work-Stealing | **`[已完成]`** |
| `cpu` | x86_64 / ARM64 | 零 PCIe 延迟回退路径，用于标准测试向量逐字节对拍 | **`[已完成]`** |
| `opencl` | AMD / Intel / ARM Mali / 通用 GPU | Khronos 开放标准跨厂商内核路径（已预留 HAL Stub 与 CMake 开关） | `[待完成]` |
| `kuda` | NVIDIA / Qualcomm Adreno / Broadcom 及边缘/国产异构路径 | 基于 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 的 CUDA 兼容层（已预留 HAL Stub 与 CMake 开关） | `[待完成]` |

### 5.2 代码目录结构

```text
guomi-gpu/
├── CMakeLists.txt                      # CMake 多后端构建配置（支持 CUDA / OpenCL / KUDA 开关）
├── include/guomi_gpu/
│   ├── backend.h                       # BackendSelector 与设备能力枚举 API
│   ├── sm9.h                           # SM9 验证与基准测试接口
│   └── guomi_all.h                     # SM2 / SM3 / SM4 CUDA 与 CPU 统一接口
├── src/
│   ├── core/
│   │   ├── backend_selector.cpp        # 运行时多后端自动探测与显式路由
│   │   └── bench_utils.h               # CUDA Event 计时、CV 统计与 Persisting L2 启停管理
│   └── backends/
│       ├── cuda/
│       │   ├── sm9_fp.cuh              # SM9_P256 纯 PTX 8×32 MAD96 Comba + U544 延迟塔 + Divsteps-30 模逆 (q/N)
│       │   ├── sm9_curve.cuh           # Costello 线算术、内联 Karabina 平方、T2 环面 Frobenius、XYZZ 与纯寄存器 SM3 H1_32
│       │   ├── sm9_v6_coop.cuh         # v6.0: 8-Warp SoA SMEM Miller、3-Lane Coop3 Lazy-6 Fp6/Fp12、L2融合 GT Exp 与 OCC=12 G2/Karabina
│       │   ├── sm9_cuda.cu             # SM9 1.14M 配对/解封、2.68M L2融合 GT Exp、SoA XYZZ 与 IBS/IBE/KA 全套管线
│       │   ├── sm2_cuda.cu             # SM2 8×32 MAD96 + R64 & 零乘 Solinas Divsteps-30、2-Wave L2-2K Sign/Fixed 与 Split w=5
│       │   ├── sm3_cuda.cu             # SM3 Blackwell ALU+FMA 双发 16-word 滚动压缩内核
│       │   └── sm4_cuda.cu             # SM4 91-LOP3 Bitsliced-32 CTR 与 32-Bank 0-BC 步长1 流式 ECB 双内核
│       ├── cpu/sm3_sm4_cpu.cpp         # CPU 参考实现与对拍基线
│       ├── opencl/opencl_stub.cpp      # [待完成] OpenCL 后端 HAL Stub
│       └── kuda/kuda_stub.cpp          # [待完成] KUDA 跨硬件后端 HAL Stub
├── tests/test_all.cu                   # GM/T 0002 / 0003 / 0004 / 0044 全量 25 项自动化测试
└── benchmarks/
    ├── bench_sm9.cu                    # SM9 全部 16 项算子与方案压测程序
    └── bench_sm234.cu                  # SM2 / SM3 / SM4 全量压测程序
```

---

## 6. 全网开源国密 CUDA 仓库普查清单

| 算法 | 搜罗到的 GitHub 开源仓库 | 同机 RTX 5060 Ti 实测结果与技术路线 |
| :--- | :--- | :--- |
| **SM2** | [CGCL-codes/gECC](https://github.com/CGCL-codes/gECC) (ACM TACO 2025)、[RapidsAtHKUST/RapidEC](https://github.com/RapidsAtHKUST/RapidEC) (SC'22)、[HareInWeed/gec](https://github.com/HareInWeed/gec)、[changbird/GPUCrypto](https://github.com/changbird/GPUCrypto) | `gECC` 为开源最强基线（Sign 7.43M / Verify 2.53M / Fixed 6.14M / Unknown 3.93M op/s）；`RapidEC` 为 0.87M Sign / 0.32M Verify |
| **SM3** | [firefrogliu/sm3_gpu_cpu](https://github.com/firefrogliu/sm3_gpu_cpu)、[hashcat/hashcat](https://github.com/hashcat/hashcat) | `firefrogliu/sm3_gpu_cpu` 实测 350.27 Gbps (43.78 GB/s, CV 0.426%) |
| **SM4** | [caixianzhang/SM4-GCM](https://github.com/caixianzhang/SM4-GCM) (`SM4_GCM_space`)、[BESTICSP/SM4-CTR](https://github.com/BESTICSP/SM4-CTR)、[sydnash/sm4_cuda_ctr](https://github.com/sydnash/sm4_cuda_ctr)、[RanTao123/cuda_sm4](https://github.com/RanTao123/cuda_sm4)、[sunm1996/SM4cuda](https://github.com/sunm1996/SM4cuda)、[yuxudong1512025/sm4](https://github.com/yuxudong1512025/sm4) | `caixianzhang`（Shared T-table）实测 934.89 Gbps 为开源最强；`BESTICSP` / `sydnash`（Const S-box）实测 54.87 Gbps |
| **SM9** | [mason568/SM9-CUDA](https://github.com/mason568/SM9-CUDA)、GAPS 论文 (*Cybersecurity* 2024) | `mason568/SM9-CUDA` 仅含 MIRACL CPU C 代码与 PDF，无 `.cu` GPU 内核；GAPS 论文未开源代码，以其 Table 2 / Table 4 官方数据对标 |

---

## 7. 编译、合规测试与基准复现

### 7.1 编译构建（CUDA 12/13 + CMake >= 3.18）

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j8
```

> 非 RTX 50 系列 GPU 请将 `-DCMAKE_CUDA_ARCHITECTURES` 替换为对应计算能力（如 RTX 4090 为 `89`，RTX 3080/3090 为 `86`，A100 为 `80`）。

### 7.2 运行 GM/T 标准合规校验

```bash
./build/test_all
```

覆盖全部 **25 项国密标准向量与逐比特数学一致性测试**：
- **GM/T 0004-2012 (SM3)**：`"abc"` 及 `16x"abcd"` 向量与 CPU 双端对拍
- **GM/T 0002-2016 (SM4)**：单轮 ECB、1,000,000 次迭代 ECB、128 块 CTR 与 128 块 ECB（0-BC 32KB 流式与 91-LOP3 Bitsliced-32 均与 CPU 逐字节一致）
- **GM/T 0003-2012 (SM2)**：`8×32 MAD96` + `R64` Solinas 固定基点乘（`w=24` `XYZZ`）与未知点乘（`w=5`）`[dA]G == PA`、Appendix A.2 签名 `(r, s)`、零模逆验签、Solinas `divsteps-30` vs Fermat 边界逐比特校验（基准中额外执行 589,824 条独立随机签名全量 GPU 验签）
- **GM/T 0044-2016 (SM9)**：双线性检验 $e(2P_1, P_2) == e(P_1, P_2)^2$、标准 $e(P_1, P_2)$、纯寄存器 `H1_32 == Ref H1`、`divsteps-30` `fp_inv`/`fn_inv` vs Fermat 边界逐比特校验、8,192 组随机标量逐比特对拍（`G1 w=26 XYZZ` / `G1 L2-w5` / `G2 w=22 XYZZ` / `G2 Split` / `GT Torus w=22` / `GT Torus w0-only` / `GT L2-Fused Coop3` / `v6.0 SoA-SMEM + Coop3 Pairing`）、Appendix A 精确 $g = e(P_1, P_{\text{pub-s}})$

### 7.3 运行性能基准与 `ncu` SM 活跃率复现

```bash
# 运行 SM9 全部 16 项算子与方案压测（10 轮均值，对标 GAPS 论文）
./build/bench_sm9 10

# 运行 SM2 / SM3 / SM4 全量压测（10 轮均值，对标 gECC / firefrogliu / caixianzhang）
./build/bench_sm234 10

# 使用 Nsight Compute 验证全量 25 项硬件 SM 活跃占用率 (≥99.11%) 与 SOL%
ncu --metrics sm__cycles_active.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum --csv \
    ./build/bench_sm234 1

ncu --metrics sm__cycles_active.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum --csv \
    ./build/bench_sm9 1
```

---

## 8. 开发路线图（Roadmap）

- [x] **Phase 0：架构设计与全网调研** — 完成多后端内核选择架构设计（CUDA / OpenCL / KUDA / CPU）及主流开源国密 CUDA 仓库同机建档
- [x] **Phase 1：工程骨架、BackendSelector 与 CPU 参考对拍** — 落地 CMake 构建系统、`BackendSelector` 运行时探测与 `test_all` 全套 GM/T 测试框架
- [x] **Phase 2：CUDA v1.0 全套国密落地（SM9 / SM2 / SM3 / SM4）** — 全部 16 项 SM9 超越 GAPS，SM2/SM3/SM4 全面超越开源最优，SM 占用 >99%
- [x] **Phase 3：CUDA v2.0 微架构重构（相对 v1.0 算术均值 `+69.94%`）** — 512 位延迟约减扩域塔、Karabina 压缩平方、原地 15 项仿射 GLV/GLS、纯 PTX Solinas SM2、ALU+FMA 双发 SM3、Bitsliced-32 SM4
- [x] **Phase 4：CUDA v3.0 跨代算术与高基数管线突破（相对 v2.0 算术均值 `+51.46%`）** — Comba `9×29`、零进位 `w=22` 表、91-LOP3 SM4-CTR 与 32-Bank 0-BC SM4-ECB
- [x] **Phase 5：CUDA v4.0 原生 `8×32 MAD96` 域引擎与环面压缩体系（相对 v3.0 全量 `+29.99%`）** — `8×32 MAD96` Comba + `R64` Solinas + `U544` 延迟扩域塔、`w=26`/`w=24` `XYZZ`、射影环面 $T_2(\mathbb{F}_{p^6})$ 与 Warp Work-Stealing
- [x] **Phase 6：CUDA v5.0 `divsteps-30` 与 L2 驻留 `w=5`（相对 v4.0 全量 `+3.09%`，非对称 20 项全胜）** — Warp 早退 `divsteps-30`、`18 MiB` L2 驻留 `G1 PM`、零溢出 `torus_mul_mixed_v5`、SM9 Pairing & IBE Decap 双破百万
- [x] **Phase 7：CUDA v6.0 第一性原理理论 `UB` 建模与 SM9 协同引擎突破（配对/GT 重负载 5 项 `+12.92%`，全量 25 项平均达成 `87.41%` of `UB`，`ncu` SM 均值 `99.56%`）**
  - 完成 RTX 5060 Ti (`sm_120`) 全管线微基准标定与 25 项第一性原理 CUDA 计算量理论上限（`UB`）建模；落地 **8-Warp/SM 零 Bank 冲突 SoA SMEM Miller Loop**（Pairing **`1.143M op/s`**, `+12.84%`）、**3-Lane Warp 协同 Lazy-6 $\mathbb{F}_{p^6}/\mathbb{F}_{p^{12}}$ 引擎**、**单核 23.73 MiB L2 驻留融合 `GT Exp`**（**`2.682M op/s`**, `+14.23%`, `99.85%` SM%）、**`OCC=12` 低寄存器 Karabina / G2** 与 **2-Wave 零栈 SM2**，SM4/SM3/SM2/SM9 分别达成 `98.0% / 90.5% / 89.7% / 84.5%` of UB，25/25 项 `ncu` SM 活跃率严格 **≥ 99.11%**
- [ ] **Phase 8：OpenCL 跨厂商后端落地** `[待完成]` — 将有限域/扩域算术与 SM3/SM4 内核移植至 OpenCL 后端，支持 AMD / Intel / ARM GPU
- [ ] **Phase 9：KUDA 跨路径适配与生态集成** `[待完成]` — 接入 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 跨硬件 CUDA 兼容后端，支持边缘与国产异构 GPU，并提供 C / Python / Go / GmSSL Engine 绑定

---

## 9. 参考文献

1. Wenhan Xu, Hui Ma, Rui Zhang. **"GAPS: GPU-accelerated processing service for SM9."** *Cybersecurity*, Vol. 7, Article 29, Springer, 2024.
2. Xiong et al. **"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."** *ACM Transactions on Architecture and Code Optimization (TACO)*, 2025.
3. D. J. Bernstein, B.-Y. Yang. **"Fast constant-time gcd computation and modular inversion."** *IACR Transactions on Cryptographic Hardware and Embedded Systems (CHES)*, 2019.
4. Feng et al. **"Accelerating Elliptic Curve Digital Signature Algorithms on GPUs (RapidEC)."** *SC'22*, 2022.
5. K. Karabina. **"Squaring in Cyclotomic Subgroups."** *Mathematics of Computation*, 2013.
6. C. Costello, T. Lange, M. Naehrig. **"Faster Pairing Computations on Curves with High-Degree Twists."** *PKC 2010*, LNCS 6056, 2010.
7. K. Rubin, A. Silverberg. **"Torus-Based Cryptography."** *CRYPTO 2003*, LNCS 2729, 2003.
8. **"HI-SM3: High-Performance Implementation of SM3 Hash Function on Heterogeneous GPUs."** *SciOpen*.
9. Miao et al. **"Bit-Sliced Implementation of SM4 and New Performance Records."**
10. EwokOS / KUDA Project: [MisaZhu/ewokos](https://github.com/MisaZhu/ewokos).
11. National Cryptography Administration of China Standards: **GM/T 0002-2016 (SM4)**, **GM/T 0003-2012 (SM2)**, **GM/T 0004-2012 (SM3)**, **GM/T 0044-2016 (SM9)**.
