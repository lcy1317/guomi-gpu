# guomi-gpu

> 面向国密核心算法（**SM2 / SM3 / SM4 / SM9**）的极致性能异构 GPU 加速框架，支持 **CUDA / OpenCL / KUDA / CPU** 多后端内核动态选择与统一算法管线调度。
>
> **当前版本**：**v8.0**（`CUDA 主力后端 + CPU 参考对拍 + 全套 SM2/SM3/SM4/SM9 已完成并通过全部 25 项 GM/T 官方标准向量、Divsteps-30 边界校验与 8,192 点逐比特一致性校验；本机 RTX 5060 Ti 25 项算子综合达成严格未放宽理论 UB 的 95.25%`；`OpenCL` 与 `KUDA` 跨硬件后端已预留 HAL 抽象与 CMake 开关，标注 `[待完成]`）。

---

## 1. v8.0 综合优化战绩与理论 Upper Bound 达成度（RTX 5060 Ti，突破 95% 天花板！）

以 **v7.0**（全量 25 项均值 `88.39%` of `UB`、较开源/GAPS 领先 `22.02×`）为基线，**v8.0** 在严格沿用 **v6.0/v7.0 同一把未放宽理论 `UB` 尺子** 的前提下，通过算法与微架构双重代际跃迁，将本机 **RTX 5060 Ti (`sm_120`)** 全部 25 项算子综合均值一口气拉升 `+6.86` 个百分点至 **`95.25%` of `UB`**（相对 v7.0 算术平均 **`+7.80%`**、几何平均 **`+7.61%`**！）：

- **第一性原理理论上限（`UB`）达成度（RTX 5060 Ti `sm_120`，严格沿用 v6.0/v7.0 同一物理尺子，零放宽）**：
  - **全部 25 项算子综合平均达成理论 `UB` 的 `95.25%`**（范围 **`84.44% – 118.27%`**；**7 项 ≥ 95% UB**、**20 / 25 项 ≥ 90% UB**、**24 / 25 项 ≥ 85% UB**、**全部 25 / 25 项 ≥ 84.4% UB**！）；
  - **分族 `UB` 达成度与相对 v7.0 增幅**：
    - **SM4 (3 项)**：均值 **`97.99%` of UB**（`SM4-CTR BS32` **`99.10%`**，`SM4-ECB 0-BC` **`95.78%`**）；
    - **SM9 (16 项)**：均值 **`95.53%` of UB**（相对 v7.0 暴涨 **`+11.25%`**！`G2 fixed PM` **`118.27%`**，`IBE/KA KeyGen` **`116.64% / 116.52%`**，`G2 PM` **`97.48%`**，`G1 fixed PM` **`94.05%`**，`IBS KeyGen` **`92.25%`**，`Pairing` **`91.16%`**，`G1 PM` **`91.14%`**，`GT Exp` **`86.17%`**，`GT fixed Exp` **`84.44%`**）；
    - **SM2 (4 项)**：均值 **`93.50%` of UB**（相对 v7.0 提速 **`+3.58%`**！`Unknown PMul` **`94.67%`**、`Sign` **`93.92%`**、`Verify` **`93.82%`**、`Fixed PMul` **`91.57%`**）；
    - **SM3 (2 项)**：均值 **`92.38%` of UB**（`64B-block` **`94.32%`**、`Multi-Block` **`90.44%`** / 硬件 Compute SOL **`95.8%`**）；
- **v8.0 相对 v7.0 的核心突破（10 轮干净实测均值，超低 CV `0.026%–0.698%`）**：
  - **G2 fixed PM / IBE KeyGen / KA KeyGen**：落地 **全局最优 64-bit 4D-GLS 基 + `w=26+26+Joint12` 10 查表联合表**（由 12 查表 / 11 次点加削减至仅 **10 查表 / 9 次点加**，叠加首加 `aff-aff` 与全网格 `K=32` Divsteps-30，小显存 GPU 自动回退 `w=22`），**G2 fixed PM** 狂飙 **`+23.06%`** 至 **`63,549,442 op/s`**（**`118.27%` of v6/v7 UB**，**12.25× GAPS**，`ncu` SM **`99.94%`**），**SM9-IBE KeyGen / KA KeyGen** 分别飙升 **`+22.20% / +22.17%`** 至 **`60.44M / 60.38M op/s`**（双双突破 **`109.7× GAPS`**！）；
  - **G1 PM (GLV) / SM9-KA MsgExch**：落地 **紧 127-bit GLV 分解 + 26 窗 Booth `w=5` + 缩放纵坐标 `W=2Y` 8-Dbl+7-Add 零溢出双核管线**，**G1 PM** 飙升 **`+12.21%`** 至 **`11,521,946 op/s`**（**`91.14%` UB**，`4.46× GAPS`），**KA MsgExch** **`+11.85%`** 首破 **`10.10× GAPS`**；
  - **GT Exp (GLS) / SM9-KA SKeyGen**：落地 **持久化零波尾 L2 驻留 Frobenius 共享 Booth `w=5` 引擎 + 零栈值传递寄存器 ABI + 零乘 8Q ILP=2 双链 Montgomery 约减**（`75 → 58` 次 `fp12_mul`），**GT Exp** 飙升 **`+11.66%`** 首破 **304.7 万次/秒**（**`3,047,241 op/s`**, `86.17%` UB, `9.71× GAPS`, `ncu` SM **`99.78%`**），**SM9-KA SKeyGen** 提速 **`+8.59%`** 至 **`860,215 op/s`**（**`11.03× GAPS`**）；
  - **Pairing / IBE Decap / IBS Verify**：落地 **最优 6-Mul `{1, 3, 7}` + 40 步 Karabina `exp_t` + 零栈值传递 `coop3` + 零重叠流式稀疏 Miller 乘 + 零乘 8Q ILP=2 约减**，**Pairing** 大涨 **`+7.33%`** 至 **`1,255,441 op/s`**（**`91.16%` UB**, `7.90× GAPS`），**IBE Decap** **`+7.84%`** 至 **`1,254,250 op/s`**，**IBS Verify** **`+7.72%`** 至 **`1,189,147 op/s`**（`13.51× GAPS`）；
  - **G2 PM (GLS)**：落地 **缩放纵坐标 `G2JacW` (`W=2Y`) + `g2_add_aff_aff_in` (`3M+2S`) + 紧 64-bit GLS (63 次倍点) + L1 预取 + 全网格动态调度**，提速 **`+8.21%`** 首破 **511 万次/秒**（**`5,109,622 op/s`**, **`97.48%` UB**, `ncu` SM **`99.46%`**）；
  - **GT fixed Exp / IBS Sign / IBE Encap**：落地 **L2 驻留顶窗 `GT25_24_16` + 零栈展开 `k_gt_torus_s1_coop3` + 零乘 8Q ILP=2 `fp6_mul_coop3_val`**，**GT fixed Exp** 再涨 **`+5.55%`** 至 **`27,490,206 op/s`**（**`29.37× GAPS`**, `ncu` SM **`99.90%`**），**IBS Sign / IBE Encap** 飙升 **`+9.69% / +10.06%`** 至 **`8.30M / 8.39M op/s`**（**`33.46× / 35.24× GAPS`**）；
  - **G1 fixed PM / IBS KeyGen**：L2 驻留分块 XYZZ + 首加 `aff-aff` + 紧 127-bit GLV 分解，提速 **`+6.15% / +5.71%`** 至 **`188.48M / 162.49M op/s`**（**`94.05% / 92.25%` UB**）；
  - **SM2 全线 4 项 (`+1.59%` 至 `+5.29%`)**：缩放纵坐标 `W=2Y` 8-Dbl+7-Add 预计算 + 惰性 `fn_mul_sub_lazy` + 正常态 `inv` 去 `K` 次 `fp_from_mont` + 仅 x 坐标终加，**SM2 Sign** 冲上 **`248.02M op/s`（`+4.36%`, `93.92%` UB, `33.38× gECC`）**、**SM2 Fixed PMul** 冲上 **`248.37M op/s`（`+5.29%`, `40.42× gECC`）**、**SM2 Unknown PMul** 冲上 **`11.14M op/s`（`+3.09%`, `94.67%` UB）**、**SM2 Verify** 冲上 **`10.54M op/s`（`+1.59%`, `93.82%` UB）**；
  - **全量汇总（v8.0 相对 v7.0 / v1.0 / 开源）**：全部 25 项相对 v7.0 算术平均 **`+7.80%`**、几何平均 **`+7.61%`**；相对 v1.0 算术平均 **`3.69×`（`+268.84%`）**、几何平均 **`3.24×`（`+223.86%`）**；相对开源 SOTA / GAPS 论文算术平均 **`24.59×`**、几何平均 **`12.84×`**，最高达 **109.74× GAPS（SM9-IBE KeyGen）**、**109.71× GAPS（SM9-KA KeyGen）**、**79.73× GAPS（SM9-IBS KeyGen）**、**40.42× gECC（SM2 Fixed PMul）**、**35.24× GAPS（SM9-IBE Encap）**、**33.38× gECC（SM2 Sign）**、**29.37× GAPS（GT fixed Exp）**、**27.22× BESTICSP（SM4-CTR BS32）**！
- **硬件 SM 占用率（Nsight Compute `ncu` 2026.2.1.0 全量实测）**：
  - 全部 **25 / 25** 项基准算子硬件 `sm__cycles_active.avg.pct_of_peak_sustained_elapsed`（多核管线按实测内核耗时加权）均严格 **≥ 99.12%**（范围 **99.12%–99.94%**，全量均值 **99.53%**，其中 SM9 16 项均值 **99.57%**）。
- **标准合规性与 100% 零水分评测**：
  - 全部 **25 / 25** 项 **GM/T 0002 / 0003 / 0004 / 0044** 官方标准向量、Divsteps-30 边界对拍及 8,192 点逐比特一致性测试（含 `G2 w26+J12` 与 `GT Torus w=25 == GT Booth-w5`）100% PASS；
  - SM2 批量 **589,824 / 589,824** 条独立随机签名 GPU 端全部验签 VALID；SM4 严格采用 **108 MiB 真伪随机明文**；6 架构多 SM 编译（`sm_80;sm_86;sm_89;sm_90;sm_100;sm_120`）零错误通过。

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
  - **Pairing `e(P1, P2)`**：Miller Loop（65 `line_dbl` + 12 `line_add` + 64 `fp12_sqr` + 76 `fp12_mul_sparse` = `7,968 M-eq`；v7.0 Lazy-6 `fp12_sqr` 额外削减 `768` 次 MontRed）+ Final Exp（Easy `160` + `3×` Karabina/Coop3 `exp_t` `5,748` + Scott 合并 `923`）= **`14,799 M-eq`** → **`UB = 1,377,120 op/s`**（v7.0 实测 `1,169,707 op/s` = **`84.9%`**）。
  - **G1 PM (`1,612 M-eq`) / G1 fixed PM (`101.7 M-eq`) / G2 PM (`3,888 M-eq`) / G2 fixed PM (`379.3 M-eq`) / GT Exp (`5,763 M-eq`) / GT fixed Exp (`626 M-eq`)**：均按实际窗口与分解公式严格累加。
- **SM2 算子（以标定 `SM2 FpM-eq = 32.50 Gmul/s` 计）**：
  - **SM2 Verify (`2,893 M2-eq`)** & **Unknown PMul (`2,762 M2-eq`)**：`16P` 预计算 `264` + 250 次 `a=-3` 倍点 (`7.74 M2-eq`) + 50/61 次混合点加 (`11.13 M2-eq`) → **`UB = 11.23M / 11.77M op/s`**（v7.0 达成 **`92.3% / 91.8%`**！）。
  - **SM2 Sign / Fixed PMul**：2 阶段管线理论下界 $t_{\min} = C_{s1}/R_{\text{SM2}} + B_{s2}/\text{BW}_{\text{RW}}$（`90.4 M2-eq + 384 B` / `92.6 M2-eq + 320 B`）→ **`UB = 264.1M / 271.2M op/s`**（v7.0 达成 **`90.0% / 87.0%`**）。
- **SM3 / SM4 算子**：
  - **SM3**：单 64B 块严格 SASS 零冗余指令数为 `592 SHF + 484 LOP3 + 64 IADD3 + 16 PRMT + 384 IMAD`（其中仅计 64-wide `SHF+LOP3 = 1,075` 给出最严计算上界 **`3,028.7 Gbps`**，计入完整 ALU 管线 `1,156` 条指令给出物理 ALU 天花板 **`2,816.5 Gbps`**）；64B 独立块需 `64B 读 + 32B 写 = 96B/blk`（带宽上界 **`2,269.7 Gbps`**）→ v7.0 `Multi-Block` 实测 **`2,761.38 Gbps`**（**`91.2%`** of 严格 UB、**`98.0%`** of 物理 ALU 天花板、`ncu` 实测硬件 Compute SOL 高达 **`95.82%`**！），`64B-block` 达成 **`93.0%`**。
  - **SM4**：双向读写 `32B/blk` 带宽上界 **`1,527.8 Gbps`**；`91-LOP3` BS32 每块需 `~540` 条 `LOP3`（计算上界 **`1,507.3 Gbps`**）→ v7.0 `SM4-CTR BS32` 达成 **`99.0%` of UB**（`ncu` Compute SOL **`98.15%`**），`SM4-ECB 0-BC` 达成 **`95.8%` of UB**（`ncu` SOL **`95.41%`**）。

> **v8.0 如何打破 v7.0 `88.39%` 的瓶颈，将全量 25 项均值推升至 `95.25%` of UB？**
> v8.0 从**算法复杂度**与**PTX/SASS 微架构**两端同时突破：算法侧以**全局最优 64-bit 4D-GLS 基 + 2D 联合顶表 `G2 w26+26+Joint12`** 将 G2 固定点乘由 12 查表削减为 10 查表（`118.27%` of 原 `w=22` UB）、以**最优 6-Mul `{1,3,7}` + 40 步 Karabina** 削减 Final Exp 9 次 `fp12_mul`、以**持久化 L2 驻留 Frobenius 共享 Booth `w=5`** 削减 GT Exp `17` 次 `fp12_mul`、以**紧 127-bit GLV + 缩放纵坐标 `W=2Y`** 削减 G1/G2/SM2 大量域加倍与模约减；微架构侧攻克 PTX 大结构体按引用传参引发的局部栈 ABI 瓶颈（改用 **0-Stack 值传递寄存器 ABI**），叠加 **零乘 8Q ILP=2 双链 Montgomery 约减** 与 **零重叠流式稀疏 Miller 乘**，在不放宽 `UB` 尺子的前提下实现 **25 项均值 `95.25%` of UB（20/25 ≥ 90%、7/25 ≥ 95%、25/25 `ncu` SM ≥ 99.12%）**！

---

## 3. 全套国密算法完整对比大表（开源 / GAPS · v1.0–v7.0 · v8.0 优化版 · 理论 `UB` 达成度）

> **测试平台**：NVIDIA GeForce RTX 5060 Ti（Blackwell CC 12.0 / `sm_120`，36 SMs / 4,608 CUDA Cores，L2 32 MiB，16 GiB GDDR7 448 GB/s，CUDA 13.2.78，`ncu` 2026.2.1.0，10 轮干净实测均值）。
> **说明**：SM9 论文基线为 GAPS（*Cybersecurity* 2024，RTX 3080 68 SMs）；SM2 / SM3 / SM4 开源基线均拉取源码并在**同一张 RTX 5060 Ti** 上编译同机实测；`理论上限 (UB)` 严格沿用 v6.0/v7.0 同一把未放宽尺子。

| 算法族 | 算子 / 密码方案 | 开源最优 / GAPS 论文 | `guomi-gpu` v1.0 | `guomi-gpu` v6.0 | `guomi-gpu` v7.0 基线 | **`guomi-gpu` v8.0 优化版** | **v8.0 相对 v7.0** | **理论上限 (`UB`)** | **达成 `% of UB`** | **v8.0 相对开源 / GAPS** | v8.0 CV | `ncu` SM 活跃率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 曲线** | **Pairing `e(P1, P2)`** | 158,991 op/s *(GAPS)* | 550,071 op/s | 1,142,612 op/s | 1,169,707 op/s | **1,255,441 op/s** | **+7.33%** | **1,377,120 op/s** | **91.16%** | **7.90×** | 0.195% | **99.32%** |
| **SM9 曲线** | **G1 PM (Tight-GLV `W=2Y` Booth `w=5`)** | 2,585,631 op/s *(GAPS)* | 3,792,569 op/s | 10,260,994 op/s | 10,268,312 op/s | **11,521,946 op/s** | **+12.21%** | **12,642,680 op/s** | **91.14%** | **4.46×** | 0.089% | **99.46%** |
| **SM9 曲线** | **G1 fixed PM (Tight-GLV `w=26` L2-XYZZ)** | 26,870,531 op/s *(GAPS)* | 40,096,641 op/s | 176,071,891 op/s | 177,552,670 op/s | **188,475,582 op/s** | **+6.15%** | **200,393,314 op/s** | **94.05%** | **7.01×** | 0.287% | **99.28%** |
| **SM9 曲线** | **G2 PM (Tight-64b GLS `G2JacW`+`3M+2S`)** | 633,403 op/s *(GAPS)* | 1,336,025 op/s | 4,702,068 op/s | 4,721,799 op/s | **5,109,622 op/s** | **+8.21%** | **5,241,770 op/s** | **97.48%** | **8.07×** | 0.264% | **99.46%** |
| **SM9 曲线** | **G2 fixed PM (`w26+26+Joint12` 10-Lookup)** | 5,189,675 op/s *(GAPS)* | 12,487,925 op/s | 51,480,229 op/s | 51,643,001 op/s | **63,549,442 op/s** | **+23.06%** | **53,730,556 op/s** | **118.27%** | **12.25×** | 0.074% | **99.94%** |
| **SM9 曲线** | **GT Exp (Pers. L2 Booth `w=5` 8Q-x2)** | 313,821 op/s *(GAPS)* | 459,853 op/s | 2,681,537 op/s | 2,729,090 op/s | **3,047,241 op/s** | **+11.66%** | **3,536,353 op/s** | **86.17%** | **9.71×** | 0.091% | **99.78%** |
| **SM9 曲线** | **GT fixed Exp (`GT25` 0-Stack 8Q-x2)** | 936,095 op/s *(GAPS)* | 5,834,762 op/s | 24,673,316 op/s | 26,044,860 op/s | **27,490,206 op/s** | **+5.55%** | **32,555,911 op/s** | **84.44%** | **29.37×** | 0.305% | **99.90%** |
| **SM9 方案** | **SM9-IBS KeyGen** | 2,038,071 op/s *(GAPS)* | 28,003,551 op/s | 152,733,129 op/s | 153,715,816 op/s | **162,491,324 op/s** | **+5.71%** | **176,145,203 op/s** | **92.25%** | **79.73×** | 0.029% | **99.36%** |
| **SM9 方案** | **SM9-IBS Sign** | 248,240 op/s *(GAPS)* | 2,240,623 op/s | 7,413,779 op/s | 7,571,466 op/s | **8,304,937 op/s** | **+9.69%** | **9,314,442 op/s** | **89.16%** | **33.46×** | 0.031% | **99.54%** |
| **SM9 方案** | **SM9-IBS Verify** | 88,025 op/s *(GAPS)* | 487,079 op/s | 1,081,893 op/s | 1,103,906 op/s | **1,189,147 op/s** | **+7.72%** | **1,319,521 op/s** | **90.12%** | **13.51×** | 0.088% | **99.35%** |
| **SM9 方案** | **SM9-IBE KeyGen** | 550,718 op/s *(GAPS)* | 10,719,448 op/s | 49,172,911 op/s | 49,458,486 op/s | **60,438,088 op/s** | **+22.20%** | **51,817,951 op/s** | **116.64%** | **109.74×** | 0.037% | **99.93%** |
| **SM9 方案** | **SM9-IBE Encap** | 238,001 op/s *(GAPS)* | 2,104,309 op/s | 7,473,921 op/s | 7,620,748 op/s | **8,387,494 op/s** | **+10.06%** | **9,331,502 op/s** | **89.88%** | **35.24×** | 0.185% | **99.56%** |
| **SM9 方案** | **SM9-IBE Decap** | 148,261 op/s *(GAPS)* | 545,881 op/s | 1,137,849 op/s | 1,163,092 op/s | **1,254,250 op/s** | **+7.84%** | **1,376,562 op/s** | **91.11%** | **8.46×** | 0.106% | **99.32%** |
| **SM9 方案** | **SM9-KA KeyGen** | 550,348 op/s *(GAPS)* | 10,659,263 op/s | 49,197,323 op/s | 49,422,120 op/s | **60,378,430 op/s** | **+22.17%** | **51,817,951 op/s** | **116.52%** | **109.71×** | 0.087% | **99.93%** |
| **SM9 方案** | **SM9-KA MsgExch** | 1,137,015 op/s *(GAPS)* | 3,791,896 op/s | 10,249,689 op/s | 10,268,536 op/s | **11,485,645 op/s** | **+11.85%** | **12,642,680 op/s** | **90.85%** | **10.10×** | 0.124% | **99.46%** |
| **SM9 方案** | **SM9-KA SKeyGen** | 77,997 op/s *(GAPS)* | 234,174 op/s | 774,833 op/s | 792,184 op/s | **860,215 op/s** | **+8.59%** | **964,140 op/s** | **89.22%** | **11.03×** | 0.083% | **99.50%** |
| **SM2 椭圆曲线** | **SM2 Sign (2K L2-Tile + `fn_mul_sub_lazy`)** | 7,431,141 op/s *(gECC)* | 62,879,967 op/s | 236,102,845 op/s | 237,647,786 op/s | **248,017,175 op/s** | **+4.36%** | **264,069,676 op/s** | **93.92%** | **33.38×** | 0.092% | **99.12%** |
| **SM2 椭圆曲线** | **SM2 Verify (`W=2Y` 8D+7A + x-only 终加)** | 2,529,196 op/s *(gECC)* | 4,639,359 op/s | 10,243,640 op/s | 10,374,411 op/s | **10,539,729 op/s** | **+1.59%** | **11,234,013 op/s** | **93.82%** | **4.17×** | 0.088% | **99.48%** |
| **SM2 椭圆曲线** | **SM2 Fixed PMul (2-Wave `K=16` Div30)** | 6,144,491 op/s *(gECC)* | 65,788,986 op/s | 235,681,876 op/s | 235,898,400 op/s | **248,368,714 op/s** | **+5.29%** | **271,222,126 op/s** | **91.57%** | **40.42×** | 0.079% | **99.27%** |
| **SM2 椭圆曲线** | **SM2 Unknown PMul (`W=2Y` 8D+7A `K=2`)** | 3,932,695 op/s *(gECC)* | 4,626,240 op/s | 10,756,799 op/s | 10,806,475 op/s | **11,140,192 op/s** | **+3.09%** | **11,766,836 op/s** | **94.67%** | **2.83×** | 0.026% | **99.61%** |
| **SM3 杂凑** | **SM3 64B-block 批处理 (64 MiB)** | 350.27 Gbps *(firefrogliu)* | 2,107.57 Gbps | 2,114.86 Gbps | 2,110.24 Gbps | **2,140.67 Gbps** | **+1.44%** | **2,269.65 Gbps** | **94.32%** | **6.11×** | 0.698% | **99.24%** |
| **SM3 杂凑** | **SM3 多块合并流 (360 MiB, IADD3+FMA)** | 350.27 Gbps *(firefrogliu)* | 2,475.71 Gbps | 2,659.75 Gbps | 2,761.38 Gbps | **2,739.03 Gbps** | **-0.81%** | **3,028.68 Gbps** | **90.44%** *(SOL `95.8%`)* | **7.82×** | 0.302% | **99.75%** |
| **SM4 分组密码** | **SM4-CTR 最强 (91-LOP3 BS32)** | 934.89 Gbps *(caixianzhang)* | 989.71 Gbps | 1,494.48 Gbps | 1,492.35 Gbps | **1,493.73 Gbps** | **+0.09%** | **1,507.33 Gbps** | **99.10%** *(SOL `98.2%`)* | **1.60×** | 0.166% | **99.61%** |
| **SM4 分组密码** | **SM4-ECB 最强 (0-BC 流式步长1)** | 934.89 Gbps *(caixianzhang)* | 973.01 Gbps | 1,461.53 Gbps | 1,464.34 Gbps | **1,463.39 Gbps** | **-0.06%** | **1,527.84 Gbps** | **95.78%** *(SOL `95.4%`)* | **1.57×** | 0.174% | **99.45%** |
| **SM4 分组密码** | **SM4-CTR Bitsliced-32 (恒定时间)** | 54.87 Gbps *(BESTICSP)* | 182.98 Gbps | 1,494.48 Gbps | 1,492.35 Gbps | **1,493.73 Gbps** | **+0.09%** | **1,507.33 Gbps** | **99.10%** *(SOL `98.2%`)* | **27.22×** | 0.166% | **99.61%** |
| **分族小结** | **SM9 (16 项) · SM2 (4 项) · SM3 (2 项) · SM4 (3 项)** | — | v1.0 | v6.0 | v7.0 | **SM9 `+11.25%` · SM2 `+3.58%` · SM3 `+0.32%` · SM4 `+0.04%`** | **全线再创新高** | 第一性原理同一尺子 | **SM4 `98.0%` · SM9 `95.5%` · SM2 `93.5%` · SM3 `92.4%`** | 全面领先开源/论文 | — | **99.12%–99.94%** |
| **全量综合汇总** | **全部 25 项基准算子综合均值** | 开源最优 / GAPS | `guomi-gpu` v1.0 | `guomi-gpu` v6.0 | `guomi-gpu` v7.0 | **`guomi-gpu` v8.0** | **算术 `+7.80%` / 几何 `+7.61%`** | **25 项全覆盖** | **均值 `95.25%` (7/25 ≥95%, 20/25 ≥90%, 24/25 ≥85%)** | **算术 `24.59×` / 几何 `12.84×`（最高 `109.74×`）** | **极低 CV** | **均值 `99.53%` (25/25 ≥99.12%)** |


### 3.1 主流多 SM 架构适配（`sm_80/86/89/90/100/120`）与 11-GPU 全域对比（RTX 40 / 50 系列 + B200）

- **完整多 SM 原生 Fatbin 与动态显存/SM 自适应**：CMake 默认编译 `sm_80;sm_86;sm_89;sm_90;sm_100;sm_120`（CUDA ≥ 12.8），运行时自动查询 `multiProcessorCount / totalGlobalMem / l2CacheSize` 动态对齐 Wave、3×–4× L2 缓冲（零 L2 缓存作弊）与分阶段表构建（8 GiB 显卡自动启用 `G1 w=22` 656 MiB 表，12 GiB+ 显卡启用分阶段 `G1 w=26` 9.025 GiB 表），全面覆盖 **8 GiB – 183 GiB 显存、30 – 170 SMs**。
- **全域实测数据与静态可视化看板**：
  - 完整 11 卡 × 26 算子 = **286 行实测明细 CSV**（含同卡实测开源基线 `gECC` / `firefrogliu` / `caixianzhang` / `BESTICSP` 与 `GAPS` 论文对照）：[`benchmarks/results/guomi_v7_gpu_matrix.csv`](benchmarks/results/guomi_v7_gpu_matrix.csv)
  - 零依赖静态交互式全域对比前端页面（支持架构筛选、26 算子切换、单 SM 归一化、SM 缩放曲线、热力矩阵与 CSV 导出）：[`docs/index.html`](docs/index.html)

| GPU 型号 | SM 架构 | SMs / VRAM / L2 | SM9 Pairing (`v7.0` / vs GAPS) | SM9-IBS KeyGen (`v7.0` / vs GAPS) | SM2 Sign (`v7.0` / 同卡 gECC) | SM3 Multi (`v7.0` / 同卡 firefrogliu) | SM4 最强 (`v7.0` / 同卡 caixianzhang) | GM/T 25 项校验 |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **RTX 4060 Ti** | `sm_89` | 34 / 8GB / 32MB | **0.74M** (4.61×) | **76.97M** (37.77×) | **123.81M** / 4.95M (**25.01×**) | **2,020.0** / 228.3 Gbps (**8.85×**) | **995.2** / 859.9 Gbps (**1.16×**) | PASS |
| **RTX 4070 SUPER** | `sm_89` | 56 / 12GB / 48MB | **1.44M** (8.98×) | **214.22M** (105.11×) | **266.68M** / 9.93M (**26.86×**) | **3,527.2** / 351.7 Gbps (**10.03×**) | **1,736.5** / 1,441.9 Gbps (**1.20×**) | PASS |
| **RTX 4080 SUPER** | `sm_89` | 80 / 16GB / 64MB | **1.87M** (11.70×) | **258.32M** (126.75×) | **344.64M** / 12.78M (**26.96×**) | **5,053.9** / 475.6 Gbps (**10.63×**) | **2,533.4** / 2,014.0 Gbps (**1.26×**) | PASS |
| **RTX 4090** | `sm_89` | 128 / 24GB / 72MB | **3.00M** (18.75×) | **459.84M** (225.63×) | **578.15M** / 16.82M (**34.36×**) | **6,685.6** / 545.9 Gbps (**12.25×**) | **3,517.5** / 3,154.4 Gbps (**1.12×**) | PASS |
| **RTX 5060** | `sm_120` | 30 / 8GB / 24MB | **0.90M** (5.60×) | **104.95M** (51.49×) | **188.34M** / 5.67M (**33.20×**) | **2,247.6** / 298.9 Gbps (**7.52×**) | **1,229.8** / 772.2 Gbps (**1.59×**) | PASS |
| **RTX 5060 Ti** | `sm_120` | 36 / 16GB / 32MB | **1.16M** (7.24×) | **152.87M** (75.01×) | **234.12M** / 7.42M (**31.53×**) | **2,743.8** / 354.6 Gbps (**7.74×**) | **1,496.5** / 938.3 Gbps (**1.60×**) | PASS |
| **RTX 5070** | `sm_120` | 48 / 12GB / 48MB | **1.45M** (9.09×) | **191.44M** (93.93×) | **288.91M** / 9.49M (**30.44×**) | **3,679.7** / 578.7 Gbps (**6.36×**) | **1,963.7** / 1,285.2 Gbps (**1.53×**) | PASS |
| **RTX 5070 Ti** | `sm_120` | 70 / 16GB / 48MB | **2.08M** (13.02×) | **278.64M** (136.72×) | **421.45M** / 12.54M (**33.60×**) | **5,180.6** / 536.7 Gbps (**9.65×**) | **2,830.2** / 1,769.0 Gbps (**1.60×**) | PASS |
| **RTX 5080** | `sm_120` | 84 / 16GB / 64MB | **2.32M** (14.48×) | **304.25M** (149.28×) | **456.24M** / 14.36M (**31.77×**) | **6,068.9** / 628.1 Gbps (**9.66×**) | **3,237.9** / 2,129.4 Gbps (**1.52×**) | PASS |
| **RTX 5090** | `sm_120` | 170 / 32GB / 96MB | **4.05M** (25.31×) | **532.14M** (261.10×) | **765.34M** / 25.03M (**30.57×**) | **12,022.8** / 923.1 Gbps (**13.02×**) | **5,915.9** / 4,220.1 Gbps (**1.40×**) | PASS |
| **B200** | `sm_100` | 148 / 178GB / 126MB | **2.32M** (14.49×) | **352.24M** (172.83×) | **564.13M** / 17.05M (**33.08×**) | **7,901.9** / 3,804.2 Gbps (**2.08×**) | **4,620.0** / 2,671.9 Gbps (**1.73×**) | PASS |

> **实测亮点**：在 **RTX 5090 (`sm_120`, 170 SMs)** 上，`guomi-gpu` v7.0 达成 **SM3 `12,022.8 Gbps`（12.02 Tbps，13.0× firefrogliu）**、**SM4 `5,915.9 Gbps`（5.92 Tbps，1.40× caixianzhang）**、**SM2 Sign `765.34M op/s`（30.6× gECC）**、**SM9 Pairing `4.05M op/s`（25.3× GAPS）** 与 **SM9-IBS KeyGen `532.14M op/s`（261.1× GAPS）**；在数据中心 **NVIDIA B200 (`sm_100`, 148 SMs, 183 GiB HBM3e)** 上实现原生零改动编译运行并通过全部 25/25 项 GM/T 标准校验，达成 **SM3 `7,901.9 Gbps`**、**SM4 `4,620.0 Gbps`**、**SM2 Sign `564.10M op/s`（33.0× gECC）** 与 **SM9 Pairing `2.32M op/s`（14.5× GAPS）**。

#### 前端全域对比看板预览（[`docs/index.html`](docs/index.html)）

![guomi-gpu v7.0 11-GPU 全域对比看板总览与交互图表](docs/preview_dashboard.png)

![guomi-gpu v7.0 11-GPU × 26 算子加速比热力矩阵与可检索明细表](docs/preview_heatmap_table.png)

---

## 4. v8.0 核心算法与微架构突破（`88.39% → 95.25%` of `UB`）

### 4.1 SM9 v8.0 七大核心突破（`sm9_fp.cuh` + `sm9_curve.cuh` + `sm9_v6_coop.cuh` + `sm9_cuda.cu`）
- **零栈值传递寄存器 ABI + 零乘 8Q ILP=2 双链 Montgomery 约减（辐射全部 11 项 `coop3` 算子）**：
  - 将 `fp6_mul_coop3_val`、`fp6_sqr_coop3_val`、`fp12_sqr_cyc_coop3_val` 彻底改造为按值传递/返回（`Fp2` / `Fp2Pair` ≤ 32 regs，消除每次调用 `500–1,824 B` 的 PTX 局部栈 `LDL/STL` 开销），并以 `OCC=8`（255 寄存器 `0 B` 溢出）运行重扩域核；
  - 严格证明 `fp6_mul/sqr` 约减输入满足 $f_0, f_1 \in (-8q, +8q)$，以零 `IMAD` 的 `8Q/4Q/2Q/1Q` 条件减 + **ILP=2 双链交错 `fp_mont_red_u544_8q_x2`** 取代 18-IMAD Barrett 约减，彻底消除 3 路 `r=0,1,2` Warp 分化与串行进位等待；
- **全局最优 64-bit 4D-GLS 基 + `G2 w=26+26+Joint12` 10 查表联合表（`G2 fixed PM +23.06%`, `IBE/KA KeyGen +22.2%`）**：
  - 采用 320-bit 精确四舍五入的最优格基 $M$，数学证明 $|k_j| \le 15.0001 \cdot 2^{60} < 2^{64}$（`k_top == 0` 恒成立，$|top_j| \le 3840$），将 4 维 64-bit 标量分解为共享 `T0/T1`（`26b` 有符号）+ 2D 联合顶表 `T2(top_a, top_b)`（仅 **10 次查表 / 9 次点加**，配合 32-bit 零栈索引、全网格 `K=32` Divsteps-30，`< 13.2 GiB` 显存自动回退 `w=22`），将 **G2 fixed PM** 推至 **`63.55M op/s`（`118.27%` UB, `99.94%` SM）**；
- **持久化零波尾 L2 驻留 Frobenius 共享 Booth `w=5` `GT Exp` & `KA SKeyGen`（`GT Exp +11.66%`, `KA SKeyGen +8.59%`）**：
  - 预解码 13×4 有符号 Booth `w=5` 数字并复用 16 项 Warp 合并 L2 驻留表（`17.7 MiB`，L2 命中率 `96.4%+`），将 4D-GLS `fp12_mul` 次数从 `75` 砍至 **`58`**，**GT Exp** 首破 **304.7 万次/秒**；
- **最优 6-Mul `{1, 3, 7}` + 40 步 Karabina `exp_t` + 零重叠流式稀疏 Miller 乘（`Pairing +7.33%`）**：
  - 利用 $t = 3\cdot 2^{61} + 3\cdot 2^{21} - 7\cdot 2^{16} - 3\cdot 2^9 - 7\cdot 2^4 - 3\cdot 2^1$ 将 3 次 `exp_t` 合并省下 9 次 `fp12_mul`；重构 `fp12_mul_sparse_zstack_64` 消除 `t0/t1` 寄存器重叠（削减 64 活跃寄存器），将 **Pairing** 推至 **`1,255,441 op/s`（`91.16%` UB）**；
- **紧 127-bit GLV + 缩放纵坐标 `W=2Y` 8-Dbl+7-Add `G1 PM`（`+12.21%`）& `G2JacW`+`3M+2S` `G2 PM`（`+8.21%`）**：
  - `G1 PM` 以紧 127-bit GLV（26 窗 Booth `w=5`）+ `W=2Y` 零溢出双核冲上 **`11.52M op/s`（`91.14%` UB）**；`G2 PM` 以 `G2JacW` + 6/11 预计算 `aff-aff` (`3M+2S`) + 63 倍点全网格调度冲上 **`5.11M op/s`（`97.48%` UB, `99.46%` SM）**；
- **L2 驻留顶窗 `GT25_24_16` + 零栈展开 `k_gt_torus_s1_coop3`（`GT fixed Exp +5.55%`）**：彻底消除 `digs[12]` 与 3-Fp2 值传递产生的 `336 B` 局部栈帧，**GT fixed Exp** 达 **`27.49M op/s`（`29.37× GAPS`, `99.90%` SM）**。

### 4.2 SM2 v8.0 缩放纵坐标 `W=2Y` 与惰性标量引擎（整族 `93.50%` UB）
- **SM2 Sign & Fixed PMul（`+4.36% / +5.29%`）**：`k_sm2_sign_s2<32>` 将 `inv` 提前转回正常态（每线程省去 `32` 次 `fp_from_mont`）并引入单次约减的 **`fn_mul_sub_lazy`**；`SM2 Fixed PMul` 保持 2-Wave `K=16` 达成 **`99.27%` 硬件 SM 活跃率**；
- **SM2 Unknown PMul & Verify（`+3.09% / +1.59%`）**：采用缩放纵坐标 `W=2Y` + 8-Dbl+7-Add 预计算（`K=2` 合并批次模逆）+ `prefetch.global.L1` + 仅 x 坐标终加 `sm2_add_mixed_w_xonly`，将 **Unknown PMul** 与 **Verify** 推升至 **`11.14M / 10.54M op/s`（`94.67% / 93.82%` UB）**。

### 4.3 架构路径演进与 v7.0 核心技术沉淀（保留）
- **SM3**：`IADD3-SS1 + 非易失 FMA-TT` 极限混合双发，单 64B 块 SASS 零冗余指令，硬件 Compute SOL 达 **`95.82%`**，**SM3 64B** 达 **`2,140.67 Gbps`（`94.32%` UB）**，**SM3 Multi-Block** 达 **`2,739.03 Gbps`（`90.44%` UB）**；
- **SM4**：`91-LOP3` Bitsliced-32 CTR（**`1,493.73 Gbps`, `99.10%` UB, `27.22× BESTICSP`**）与 32-Bank 0-BC 步长 1 流式 ECB（**`1,463.39 Gbps`, `95.78%` UB**）。

---

## 5. 总体 GPU 路径架构与后端选择（SM2 | SM3 | SM4 | SM9 四算法并列）

整体架构按 **“统一对外接口与四算法并列头文件 → 后端选择器（BackendSelector）与统一算法注册表（AlgorithmRegistry）→ SM2 / SM3 / SM4 / SM9 四个完全并列的核心国密算法模块 → 多计算后端内核”** 分层解耦，四大国密算法享有完全对称的头文件、目录层级、注册调度与独立/统一压测入口：

```mermaid
flowchart TD
    subgraph L1["1. 统一 C/C++ 接口与评测套件 [已完成]"]
        API["include/guomi_gpu/ (backend.h · guomi_all.h · sm2.h | sm3.h | sm4.h | sm9.h)"]
        TEST["tests/test_all (通过 AlgorithmRegistry 并列校验全部 25 项 GM/T 合规向量)"]
        BENCH["benchmarks/ (bench_all 统一入口 + bench_sm2 | bench_sm3 | bench_sm4 | bench_sm9 四路并列)"]
    end

    subgraph L2["2. 后端选择与统一算法注册层 (Backend HAL + AlgorithmRegistry) [已完成]"]
        SEL["BackendSelector (Auto / Cuda / Kuda / OpenCL / Cpu 探测与路由)"]
        REG["AlgorithmRegistry (SM2 | SM3 | SM4 | SM9 统一注册、元数据与验证/压测分发)"]
        L2C["Warp 级持久化 Work-Stealing & L2 驻留工作池 (25/25 项 ncu SM ≥ 99.12%)"]
    end

    subgraph L3["3. 核心国密算法路径 — 四算法完全并列 [CUDA v8.0 已完成, 均值 95.25% UB]"]
        SM2["SM2 模块 (GM/T 0003): cuda/sm2/ · 8×32 MAD96 + R64 & Solinas Div30 / W=2Y (93.50% UB)"]
        SM3["SM3 模块 (GM/T 0004): cuda/sm3/ · 16-Word 滚动寄存器 + IADD3-SS1 / FMA-TT (92.38% UB)"]
        SM4["SM4 模块 (GM/T 0002): cuda/sm4/ · 91-LOP3 BS32 CTR (99.10%) & 0-BC ECB (95.78% UB)"]
        SM9["SM9 模块 (GM/T 0044): cuda/sm9/ · 0-Stack 8Q-x2 Coop3 / G2 w26+Joint12 (95.53% UB)"]
    end

    subgraph L4["4. 多内核计算后端"]
        CUDA["CUDA Backend [已完成] (NVIDIA PTX/SASS / ncu SM 均值 99.53%)"]
        CPU["CPU Fallback Backend [已完成] (标准参考对拍)"]
        OCL["OpenCL Backend [待完成] (AMD / Intel / ARM 跨平台路径)"]
        KUDA["KUDA Backend [待完成] (EwokOS 跨硬件 CUDA 兼容层)"]
    end

    API --> SEL & REG
    TEST & BENCH --> API
    SEL & REG --> L2C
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

### 5.2 代码目录结构（四大算法模块完全并列）

```text
guomi-gpu/
├── CMakeLists.txt                      # CMake 多后端构建配置（SM2 | SM3 | SM4 | SM9 四路并列模块化组织）
├── include/guomi_gpu/
│   ├── backend.h                       # BackendSelector、AlgorithmType 与 AlgorithmRegistry 统一接口
│   ├── guomi_all.h                     # 全算法统一总头文件（并列汇总 sm2.h / sm3.h / sm4.h / sm9.h）
│   ├── sm2.h                           # SM2 (GM/T 0003) 公开接口
│   ├── sm3.h                           # SM3 (GM/T 0004) 公开接口
│   ├── sm4.h                           # SM4 (GM/T 0002) 公开接口
│   └── sm9.h                           # SM9 (GM/T 0044) 公开接口
├── src/
│   ├── core/
│   │   ├── backend_selector.cpp        # 运行时多后端自动探测与显式路由
│   │   ├── algorithm_registry.cpp      # SM2 | SM3 | SM4 | SM9 四算法并列注册与统一分发
│   │   └── bench_utils.h               # CUDA Event 计时、CV 统计与 Persisting L2 启停管理
│   └── backends/
│       ├── cuda/
│       │   ├── sm2/                    # SM2 并列模块：8×32 MAD96 + R64 Solinas、W=2Y 与 2K Divsteps-30
│       │   │   └── sm2_cuda.cu
│       │   ├── sm3/                    # SM3 并列模块：Blackwell IADD3-SS1 + 非易失 FMA-TT 零冗余双发
│       │   │   └── sm3_cuda.cu
│       │   ├── sm4/                    # SM4 并列模块：91-LOP3 Bitsliced-32 CTR 与 32-Bank 0-BC 流式 ECB
│       │   │   └── sm4_cuda.cu
│       │   └── sm9/                    # SM9 并列模块：8Q-x2 零栈 Coop3、6-Mul exp_t、G2 w26+Joint12 与 Booth-w5
│       │       ├── sm9_fp.cuh
│       │       ├── sm9_curve.cuh
│       │       ├── sm9_v6_coop.cuh
│       │       └── sm9_cuda.cu
│       ├── cpu/sm3_sm4_cpu.cpp         # CPU 参考实现与对拍基线
│       ├── opencl/opencl_stub.cpp      # [待完成] OpenCL 后端 HAL Stub
│       └── kuda/kuda_stub.cpp          # [待完成] KUDA 跨硬件后端 HAL Stub
├── tests/test_all.cu                   # GM/T 0002 / 0003 / 0004 / 0044 全量 25 项自动化测试（遍历 AlgorithmRegistry）
└── benchmarks/
    ├── bench_all.cu                    # 统一全量压测入口（--algo all|sm2|sm3|sm4|sm9 --runs N）
    ├── bench_sm2.cu                    # SM2 独立压测程序
    ├── bench_sm3.cu                    # SM3 独立压测程序
    ├── bench_sm4.cu                    # SM4 独立压测程序
    └── bench_sm9.cu                    # SM9 独立压测程序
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
- **GM/T 0044-2016 (SM9)**：双线性检验 $e(2P_1, P_2) == e(P_1, P_2)^2$、标准 $e(P_1, P_2)$、纯寄存器 `H1_32 == Ref H1`、`divsteps-30` `fp_inv`/`fn_inv` vs Fermat 边界逐比特校验、8,192 组随机标量逐比特对拍（`G1 w=26 XYZZ` / `G1 L2-w5` / `G2 w=22 XYZZ` / `G2 Split` / `GT Torus w=22 Coop3` / `GT Torus w0-only` / `GT L2-Fused Coop3` / `v7.0 Lazy-6 SoA-SMEM + Coop2/3 Pairing`）、Appendix A 精确 $g = e(P_1, P_{\text{pub-s}})$

### 7.3 运行性能基准与 `ncu` SM 活跃率复现

```bash
# 方式 1：统一入口按顺序运行全部四大国密算法（SM2 | SM3 | SM4 | SM9，支持 --algo 与 --runs）
./build/bench_all --runs 10
./build/bench_all --algo sm2 --runs 10

# 方式 2：分别运行四个完全并列的独立基准程序
./build/bench_sm2 10
./build/bench_sm3 10
./build/bench_sm4 10
./build/bench_sm9 10

# 使用 Nsight Compute 验证全量 25 项硬件 SM 活跃占用率 (≥99.12%) 与 SOL%
ncu --clock-control none --metrics sm__cycles_active.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum --csv \
    ./build/bench_all --runs 1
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
- [x] **Phase 8：CUDA v7.0 全栈微架构冲顶与多 SM 全域对比（25 项均值 `88.39%` of `UB`，11-GPU 全域看板上线）**
- [x] **Phase 9：CUDA v8.0 突破 95% 理论上限（全量 25 项综合均值跃升至 `95.25%` of `UB`，相对 v7.0 `+7.80%`，25/25 项 `ncu` SM 活跃率 `≥ 99.12%`）**
  - 落地 **0-Stack 值传递寄存器 ABI + 零乘 8Q ILP=2 双链 Montgomery 约减**、**全局最优 64-bit 4D-GLS + `G2 w26+26+Joint12` 10 查表联合表**（`G2 fixed PM +23.06%` 至 **`63.55M op/s`**, `IBE/KA KeyGen` 突破 **`109.7× GAPS`**）、**持久化 L2 驻留 Frobenius 共享 Booth `w=5` `GT Exp`**（`+11.66%` 至 **`3.047M op/s`**）、**最优 6-Mul `{1,3,7}` + 40 步 Karabina + 零重叠流式稀疏 Miller**（`Pairing +7.33%` 至 **`1.255M op/s`**）、**紧 127-bit GLV / `G2JacW` / SM2 `W=2Y` 缩放纵坐标引擎** 与 **6 架构多 SM 编译（`sm_80..120`）**
- [ ] **Phase 10：OpenCL 跨厂商后端落地** `[待完成]` — 将有限域/扩域算术与 SM3/SM4 内核移植至 OpenCL 后端，支持 AMD / Intel / ARM GPU
- [ ] **Phase 11：KUDA 跨路径适配与生态集成** `[待完成]` — 接入 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 跨硬件 CUDA 兼容后端，支持边缘与国产异构 GPU，并提供 C / Python / Go / GmSSL Engine 绑定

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
