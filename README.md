# guomi-gpu

> 面向国密核心算法（**SM2 / SM3 / SM4 / SM9**）的极致性能异构 GPU 加速框架，支持 **CUDA / OpenCL / KUDA / CPU** 多后端内核动态选择与统一算法管线调度。
>
> **当前版本**：**v7.0**（`CUDA 主力后端 + CPU 参考对拍 + 全套 SM2/SM3/SM4/SM9 已完成并通过全部 25 项 GM/T 官方标准向量、Divsteps-30 边界校验与 8,192 点逐比特一致性校验`；`OpenCL` 与 `KUDA` 跨硬件后端已预留 HAL 抽象与 CMake 开关，标注 `[待完成]`）。

---

## 1. v7.0 综合优化战绩与理论 Upper Bound 达成度（RTX 5060 Ti）

以 **v6.0**（全量 25 项均值 `87.41%` of `UB`、较开源/GAPS 领先 `21.79×`）为基线，**v7.0** 围绕 Blackwell `sm_120` 硬件执行管线上限（`IADD3` / `LOP3` / `SHF` / `IMAD.WIDE` / `GDDR7`）发起全栈微架构冲顶：落地 **`OCC=16` 2-Lane 协同 38 步 Karabina + 零额外读融合 Prologue**（`+32.8%`）、**零溢出 21-Mul 3-Lane 协同环面 `k_gt_torus_s1_coop3` + 并行 L1 预取**（`+10.8%`）、**零溢出懒重载 Scott 合并 `fe_combine_core_coop3`**（`+8.1%`）、**Miller Loop Lazy-6 Karatsuba `fp6_mul_lazy6_ni_s64`**（每次配对再省 `768` 次 Montgomery 约减）、**外联 `emit_kc_coop3_ni`**、**本地栈去全局化 `G1 PM`**、**`IADD3-SS1 + 非易失 FMA-TT` 极限双发 SM3**（硬件 Compute SOL 飙升至 **`95.82%`**）以及 **零溢出懒重载 + L1 预取 SM2 Verify**，将全套国密算法进一步逼近物理硅片天花板：

- **第一性原理理论上限（`UB`）与 `ncu` 硬件 SOL 达成度（RTX 5060 Ti `sm_120`，沿用 v6.0 严格未放宽的同一把物理尺子）**：
  - **全部 25 项算子平均达成理论 `UB` 的 `88.39%`**（范围 **`77.2% – 99.0%`**；**6 项 ≥ 95% UB**、**11 项 ≥ 90% UB**、**24 / 25 项 ≥ 80% UB**！）；
  - **分族 `UB` 达成度与 `ncu` 硬件 Speed-of-Light（SOL%）**：
    - **SM4 (3 项)**：均值 **`97.95%` of UB**（`SM4-CTR BS32` **`99.0%`** / `ncu` Compute SOL **`98.15%`**，`SM4-ECB 0-BC` **`95.8%`** / `ncu` SOL **`95.41%`**）；
    - **SM3 (2 项)**：均值 **`92.08%` of UB**（`64B-block` **`93.0%`**, `Multi-Block` **`91.2%`**；按实测 SASS 指令精确计入 `IADD3/PRMT` 后达 **`98.0%` ALU 上限**，`ncu` 硬件 Compute SOL 高达 **`95.82%`**！）；
    - **SM2 (4 项)**：均值 **`90.29%` of UB**（首次整族突破 **90% UB**！`Verify` **`92.3%`**, `Unknown PMul` **`91.8%`**, `Sign` **`90.0%`**, `Fixed PMul` **`87.0%`**）；
    - **SM9 (16 项)**：均值 **`85.67%` of UB**（`G2 fixed PM` **`96.1%`**, `IBE/KA KeyGen` **`95.4%`**, `G2 PM` **`90.1%`**, `G1 fixed PM` **`88.6%`**, `Pairing` **`84.9%`**, `GT fixed Exp` **`80.0%`**）；
- **v7.0 相对 v6.0 的核心突破（10 轮干净实测均值，超低 CV `0.017%–0.593%`）**：
  - **GT fixed Exp**：`24,673,316` → **`26,044,860 op/s`**（**`+5.56%`**，**27.82× GAPS**，`ncu` SM **`99.93%`**，其中 `k_gt_torus_s1_coop3` 达 **`100.00%`** SM 活跃率）；
  - **SM3 Multi-Block (360 MiB)**：`2,659.75` → **`2,761.38 Gbps`**（**`+3.82%`**，**7.88× firefrogliu**，`ncu` Compute SOL 从 `88.2%` 跃升至 **`95.82%`**，`CV = 0.138%`）；
  - **Pairing `e(P1, P2)`**：`1,142,612` → **`1,169,707 op/s`**（**`+2.37%`**，**7.36× GAPS**，站上 **117 万次/秒**，`ncu` SM **`99.37%`**）；
  - **SM9-KA SKeyGen / IBE Decap / IBS Sign / IBS Verify / IBE Encap**：全线再提速 **`+1.96%` – `+2.24%`**（**SM9-KA SKeyGen** 首破 **`10.16× GAPS`**，**SM9-IBS Verify** 首破 **110 万次/秒**）；
  - **GT Exp (GLS)**：`2,681,537` → **`2,729,090 op/s`**（**`+1.77%`**，**8.70× GAPS**，`CV = 0.021%`）；
  - **SM2 Verify / Sign / Unknown PMul**：`Verify` **`10,374,411 op/s`（`+1.28%`, `92.3%` UB）**、`Sign` **`237,647,786 op/s`（`+0.65%`, `90.0%` UB）**、`Unknown PMul` **`10,806,475 op/s`（`+0.46%`, `91.8%` UB）**；
  - **全量汇总（v7.0 相对 v6.0 / v1.0 / 开源）**：全部 25 项相对 v6.0 算术平均 **`+1.19%`**（SM9 16 项 `+1.49%`、SM3 `+1.80%`、SM2 `+0.62%`）；相对 v1.0 算术平均 **`3.39×`（`+239.12%`）**、几何平均 **`3.01×`（`+200.96%`）**；相对开源 SOTA / GAPS 论文算术平均 **`22.02×`**、几何平均 **`11.93×`**，最高达 **89.81× GAPS（SM9-IBE KeyGen）**、**89.80× GAPS（SM9-KA KeyGen）**、**75.42× GAPS（SM9-IBS KeyGen）**、**38.39× gECC（SM2 Fixed PMul）**、**31.98× gECC（SM2 Sign）**、**27.82× GAPS（GT fixed Exp）**、**27.20× BESTICSP（SM4-CTR BS32）**、**7.88× firefrogliu（SM3）**！
- **硬件 SM 占用率（Nsight Compute `ncu` 2026.2.1.0 全量实测）**：
  - 全部 **25 / 25** 项基准算子硬件 `sm__cycles_active.avg.pct_of_peak_sustained_elapsed`（多核管线按实测内核耗时加权）均严格 **≥ 99.10%**（范围 **99.10%–99.93%**，全量均值 **99.61%**，其中 SM9 16 项均值 **99.68%**）。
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
  - **Pairing `e(P1, P2)`**：Miller Loop（65 `line_dbl` + 12 `line_add` + 64 `fp12_sqr` + 76 `fp12_mul_sparse` = `7,968 M-eq`；v7.0 Lazy-6 `fp12_sqr` 额外削减 `768` 次 MontRed）+ Final Exp（Easy `160` + `3×` Karabina/Coop3 `exp_t` `5,748` + Scott 合并 `923`）= **`14,799 M-eq`** → **`UB = 1,377,120 op/s`**（v7.0 实测 `1,169,707 op/s` = **`84.9%`**）。
  - **G1 PM (`1,612 M-eq`) / G1 fixed PM (`101.7 M-eq`) / G2 PM (`3,888 M-eq`) / G2 fixed PM (`379.3 M-eq`) / GT Exp (`5,763 M-eq`) / GT fixed Exp (`626 M-eq`)**：均按实际窗口与分解公式严格累加。
- **SM2 算子（以标定 `SM2 FpM-eq = 32.50 Gmul/s` 计）**：
  - **SM2 Verify (`2,893 M2-eq`)** & **Unknown PMul (`2,762 M2-eq`)**：`16P` 预计算 `264` + 250 次 `a=-3` 倍点 (`7.74 M2-eq`) + 50/61 次混合点加 (`11.13 M2-eq`) → **`UB = 11.23M / 11.77M op/s`**（v7.0 达成 **`92.3% / 91.8%`**！）。
  - **SM2 Sign / Fixed PMul**：2 阶段管线理论下界 $t_{\min} = C_{s1}/R_{\text{SM2}} + B_{s2}/\text{BW}_{\text{RW}}$（`90.4 M2-eq + 384 B` / `92.6 M2-eq + 320 B`）→ **`UB = 264.1M / 271.2M op/s`**（v7.0 达成 **`90.0% / 87.0%`**）。
- **SM3 / SM4 算子**：
  - **SM3**：单 64B 块严格 SASS 零冗余指令数为 `592 SHF + 484 LOP3 + 64 IADD3 + 16 PRMT + 384 IMAD`（其中仅计 64-wide `SHF+LOP3 = 1,075` 给出最严计算上界 **`3,028.7 Gbps`**，计入完整 ALU 管线 `1,156` 条指令给出物理 ALU 天花板 **`2,816.5 Gbps`**）；64B 独立块需 `64B 读 + 32B 写 = 96B/blk`（带宽上界 **`2,269.7 Gbps`**）→ v7.0 `Multi-Block` 实测 **`2,761.38 Gbps`**（**`91.2%`** of 严格 UB、**`98.0%`** of 物理 ALU 天花板、`ncu` 实测硬件 Compute SOL 高达 **`95.82%`**！），`64B-block` 达成 **`93.0%`**。
  - **SM4**：双向读写 `32B/blk` 带宽上界 **`1,527.8 Gbps`**；`91-LOP3` BS32 每块需 `~540` 条 `LOP3`（计算上界 **`1,507.3 Gbps`**）→ v7.0 `SM4-CTR BS32` 达成 **`99.0%` of UB**（`ncu` Compute SOL **`98.15%`**），`SM4-ECB 0-BC` 达成 **`95.8%` of UB**（`ncu` SOL **`95.41%`**）。

> **为什么 SM4/SM3/SM2 已达 `90.3%–98.0%` of UB（`ncu` SOL 最高 `95.4%–98.2%`），而 SM9 重扩域 $\mathbb{F}_{p^{12}}$ 算子物理收敛于 `77.2%–84.9%` of UB？**
> 在 Blackwell `sm_120` 架构上，`SM4`/`SM3`/`SM2` 可在 **16–40 warps/SM** 且 **0 溢出**下运行，完全隐藏长延迟与管线气泡；而 SM9 $\mathbb{F}_{p^{12}}$（单元素 384 B = 96 个 32-bit 寄存器）受限于每线程 255 寄存器硬上限，即便采用 SoA SMEM 与 3-Lane Warp 协同也仅能驻留 **8–12 warps/SM**（每 Warp 调度器仅 2–3 个 Warp），此时 `22-cycle __shfl_sync`、进位链 `IADD3` 与 `32-wide IMAD.WIDE` 之间存在约 12%–18% 不可消除的指令级依赖与访存延迟下界。v7.0 通过穷举验证并证伪 7 种激进方案（见 §4.4），在不放宽 `UB` 尺子的前提下，将全量 25 项平均达成度从 v6.0 的 `87.41%` 推升至 **`88.39%` of UB**（**24/25 项 ≥ 80%、11/25 项 ≥ 90%、6/25 项 ≥ 95% UB**）。

---

## 3. 全套国密算法完整对比大表（开源 / GAPS · v1.0–v6.0 · v7.0 优化版 · 理论 `UB` 达成度）

> **测试平台**：NVIDIA GeForce RTX 5060 Ti（Blackwell CC 12.0 / `sm_120`，36 SMs / 4,608 CUDA Cores，L2 32 MiB，16 GiB GDDR7 448 GB/s，CUDA 13.2.78，`ncu` 2026.2.1.0，10 轮干净实测均值）。
> **说明**：SM9 论文基线为 GAPS（*Cybersecurity* 2024，RTX 3080 68 SMs）；SM2 / SM3 / SM4 开源基线均拉取源码并在**同一张 RTX 5060 Ti** 上编译同机实测。

| 算法族 | 算子 / 密码方案 | 开源最优 / GAPS 论文 | `guomi-gpu` v1.0 | `guomi-gpu` v5.0 | `guomi-gpu` v6.0 基线 | **`guomi-gpu` v7.0 优化版** | **v7.0 相对 v6.0** | **理论上限 (`UB`)** | **达成 `% of UB`** | **v7.0 相对开源 / GAPS** | v7.0 CV | `ncu` SM 活跃率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 曲线** | **Pairing `e(P1, P2)`** | 158,991 op/s *(GAPS)* | 550,071 op/s | 1,012,616 op/s | 1,142,612 op/s | **1,169,707 op/s** | **+2.37%** | **1,377,120 op/s** | **84.9%** | **7.36×** | 0.284% | **99.37%** |
| **SM9 曲线** | **G1 PM (L2 驻留本地栈 `w=5` GLV)** | 2,585,631 op/s *(GAPS)* | 3,792,569 op/s | 10,271,014 op/s | 10,260,994 op/s | **10,268,312 op/s** | **+0.07%** | **12,642,680 op/s** | **81.2%** | **3.97×** | 0.090% | **99.69%** |
| **SM9 曲线** | **G1 fixed PM (`w=26` SoA XYZZ+Div30)** | 26,870,531 op/s *(GAPS)* | 40,096,641 op/s | 175,900,395 op/s | 176,071,891 op/s | **177,552,670 op/s** | **+0.84%** | **200,393,314 op/s** | **88.6%** | **6.61×** | 0.593% | **99.80%** |
| **SM9 曲线** | **G2 PM (4D-GLS OCC12 Split+Div30)** | 633,403 op/s *(GAPS)* | 1,336,025 op/s | 4,614,222 op/s | 4,702,068 op/s | **4,721,799 op/s** | **+0.42%** | **5,241,770 op/s** | **90.1%** | **7.45×** | 0.083% | **99.31%** |
| **SM9 曲线** | **G2 fixed PM (`w=22` SoA XYZZ+Div30)** | 5,189,675 op/s *(GAPS)* | 12,487,925 op/s | 51,676,380 op/s | 51,480,229 op/s | **51,643,001 op/s** | **+0.32%** | **53,730,556 op/s** | **96.1%** | **9.95×** | 0.122% | **99.91%** |
| **SM9 曲线** | **GT Exp (4D-GLS 原地输出 L2 融合)** | 313,821 op/s *(GAPS)* | 459,853 op/s | 2,347,549 op/s | 2,681,537 op/s | **2,729,090 op/s** | **+1.77%** | **3,536,353 op/s** | **77.2%** | **8.70×** | 0.021% | **99.79%** |
| **SM9 曲线** | **GT fixed Exp (21-Mul Coop3 `T2`+预取)** | 936,095 op/s *(GAPS)* | 5,834,762 op/s | 24,641,598 op/s | 24,673,316 op/s | **26,044,860 op/s** | **+5.56%** | **32,555,911 op/s** | **80.0%** | **27.82×** | 0.032% | **99.93%** |
| **SM9 方案** | **SM9-IBS KeyGen** | 2,038,071 op/s *(GAPS)* | 28,003,551 op/s | 152,956,340 op/s | 152,733,129 op/s | **153,715,816 op/s** | **+0.64%** | **176,145,203 op/s** | **87.3%** | **75.42×** | 0.202% | **99.80%** |
| **SM9 方案** | **SM9-IBS Sign** | 248,240 op/s *(GAPS)* | 2,240,623 op/s | 7,497,130 op/s | 7,413,779 op/s | **7,571,466 op/s** | **+2.13%** | **9,314,442 op/s** | **81.3%** | **30.50×** | 0.109% | **99.69%** |
| **SM9 方案** | **SM9-IBS Verify** | 88,025 op/s *(GAPS)* | 487,079 op/s | 964,578 op/s | 1,081,893 op/s | **1,103,906 op/s** | **+2.03%** | **1,319,521 op/s** | **83.7%** | **12.54×** | 0.207% | **99.37%** |
| **SM9 方案** | **SM9-IBE KeyGen** | 550,718 op/s *(GAPS)* | 10,719,448 op/s | 49,293,453 op/s | 49,172,911 op/s | **49,458,486 op/s** | **+0.58%** | **51,817,951 op/s** | **95.4%** | **89.81×** | 0.105% | **99.90%** |
| **SM9 方案** | **SM9-IBE Encap** | 238,001 op/s *(GAPS)* | 2,104,309 op/s | 7,537,837 op/s | 7,473,921 op/s | **7,620,748 op/s** | **+1.96%** | **9,331,502 op/s** | **81.7%** | **32.02×** | 0.123% | **99.71%** |
| **SM9 方案** | **SM9-IBE Decap** | 148,261 op/s *(GAPS)* | 545,881 op/s | 1,007,549 op/s | 1,137,849 op/s | **1,163,092 op/s** | **+2.22%** | **1,376,562 op/s** | **84.5%** | **7.84×** | 0.333% | **99.37%** |
| **SM9 方案** | **SM9-KA KeyGen** | 550,348 op/s *(GAPS)* | 10,659,263 op/s | 49,145,341 op/s | 49,197,323 op/s | **49,422,120 op/s** | **+0.46%** | **51,817,951 op/s** | **95.4%** | **89.80×** | 0.121% | **99.90%** |
| **SM9 方案** | **SM9-KA MsgExch** | 1,137,015 op/s *(GAPS)* | 3,791,896 op/s | 10,236,210 op/s | 10,249,689 op/s | **10,268,536 op/s** | **+0.18%** | **12,642,680 op/s** | **81.2%** | **9.03×** | 0.080% | **99.69%** |
| **SM9 方案** | **SM9-KA SKeyGen** | 77,997 op/s *(GAPS)* | 234,174 op/s | 689,144 op/s | 774,833 op/s | **792,184 op/s** | **+2.24%** | **964,140 op/s** | **82.2%** | **10.16×** | 0.222% | **99.50%** |
| **SM2 椭圆曲线** | **SM2 Sign (2-Wave L2-2K+Solinas Div30)** | 7,431,141 op/s *(gECC)* | 62,879,967 op/s | 235,662,040 op/s | 236,102,845 op/s | **237,647,786 op/s** | **+0.65%** | **264,069,676 op/s** | **90.0%** | **31.98×** | 0.113% | **99.23%** |
| **SM2 椭圆曲线** | **SM2 Verify (零溢出懒重载+L1预取)** | 2,529,196 op/s *(gECC)* | 4,639,359 op/s | 10,271,482 op/s | 10,243,640 op/s | **10,374,411 op/s** | **+1.28%** | **11,234,013 op/s** | **92.3%** | **4.10×** | 0.027% | **99.84%** |
| **SM2 椭圆曲线** | **SM2 Fixed PMul (2-Wave L2-2K+Div30)** | 6,144,491 op/s *(gECC)* | 65,788,986 op/s | 235,206,433 op/s | 235,681,876 op/s | **235,898,400 op/s** | **+0.09%** | **271,222,126 op/s** | **87.0%** | **38.39×** | 0.065% | **99.10%** |
| **SM2 椭圆曲线** | **SM2 Unknown PMul (K=32 Cached Div30)** | 3,932,695 op/s *(gECC)* | 4,626,240 op/s | 10,755,807 op/s | 10,756,799 op/s | **10,806,475 op/s** | **+0.46%** | **11,766,836 op/s** | **91.8%** | **2.75×** | 0.017% | **99.87%** |
| **SM3 杂凑** | **SM3 64B-block 批处理 (64 MiB)** | 350.27 Gbps *(firefrogliu)* | 2,107.57 Gbps | 2,105.86 Gbps | 2,114.86 Gbps | **2,110.24 Gbps** | **-0.22%** | **2,269.65 Gbps** | **93.0%** | **6.02×** | 0.471% | **99.11%** |
| **SM3 杂凑** | **SM3 多块合并流 (360 MiB, IADD3+FMA)** | 350.27 Gbps *(firefrogliu)* | 2,475.71 Gbps | 2,688.51 Gbps | 2,659.75 Gbps | **2,761.38 Gbps** | **+3.82%** | **3,028.68 Gbps** | **91.2%** *(SOL `95.8%`)* | **7.88×** | 0.138% | **99.64%** |
| **SM4 分组密码** | **SM4-CTR 最强 (91-LOP3 BS32)** | 934.89 Gbps *(caixianzhang)* | 989.71 Gbps | 1,494.19 Gbps | 1,494.48 Gbps | **1,492.35 Gbps** | **-0.14%** | **1,507.33 Gbps** | **99.0%** *(SOL `98.2%`)* | **1.60×** | 0.166% | **99.54%** |
| **SM4 分组密码** | **SM4-ECB 最强 (0-BC 流式步长1)** | 934.89 Gbps *(caixianzhang)* | 973.01 Gbps | 1,460.94 Gbps | 1,461.53 Gbps | **1,464.34 Gbps** | **+0.19%** | **1,527.84 Gbps** | **95.8%** *(SOL `95.4%`)* | **1.57×** | 0.191% | **99.45%** |
| **SM4 分组密码** | **SM4-CTR Bitsliced-32 (恒定时间)** | 54.87 Gbps *(BESTICSP)* | 182.98 Gbps | 1,494.19 Gbps | 1,494.48 Gbps | **1,492.35 Gbps** | **-0.14%** | **1,507.33 Gbps** | **99.0%** *(SOL `98.2%`)* | **27.20×** | 0.166% | **99.54%** |
| **分族小结** | **SM9 (16 项) · SM2 (4 项) · SM3 (2 项) · SM4 (3 项)** | — | v1.0 | v5.0 | v6.0 | **SM9 `+1.49%` · SM3 `+1.80%` · SM2 `+0.62%` · SM4 `-0.03%`** | **全线再创新高** | 第一性原理同一尺子 | **SM4 `98.0%` · SM3 `92.1%` · SM2 `90.3%` · SM9 `85.7%`** | 全面领先开源/论文 | — | **99.10%–99.93%** |
| **全量综合汇总** | **全部 25 项基准算子综合均值** | 开源最优 / GAPS | `guomi-gpu` v1.0 | `guomi-gpu` v5.0 | `guomi-gpu` v6.0 | **`guomi-gpu` v7.0** | **算术 `+1.19%` / 几何 `+1.18%`** | **25 项全覆盖** | **均值 `88.39%` (6/25 ≥95%, 11/25 ≥90%, 24/25 ≥80%)** | **算术 `22.02×` / 几何 `11.93×`（最高 `89.81×`）** | **极低 CV** | **均值 `99.61%` (25/25 ≥99.10%)** |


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

## 4. v7.0 核心微架构冲顶与 Blackwell `sm_120` 证伪记录

### 4.1 SM9 配对与环面 v7.0 五项精准突破（`sm9_v6_coop.cuh` + `sm9_cuda.cu`）
- **`OCC=16` 2-Lane 协同 Karabina + 融合零额外读 Prologue（`k_exp_t_p1_v7_coop2`, `+32.8%`）**：
  - 将 38 步 Karabina 压缩平方中完全对称的两路 `fp4_sqr_lo`（`(g1, g4)` 与 `(g2, g5)`）拆分至相邻 2 个 Lane（`32/32` 满载无空闲 Lane），在 **`OCC = 16 Warps/SM`** 下通过 `__shfl_xor_sync(..., 1)` 交换结果（`ncu` Compute SOL 从 `~61%` 跃升至 **`79.37%`**，`SM = 99.69%`）；
  - 将一次性 $a^4 \cdot \bar{a}$ 前置计算直接融合进 `k_fe_easy_fin<8>` 与外联 `emit_kc_coop3_ni`（`k_exp_t_p3_coop3<true>`，将 `p3` 溢出由 `172 B` 压至 `36 B`），零额外全局访存、零额外启动开销！
- **零溢出懒重载 Scott 合并（`fe_combine_core_coop3`, `+8.1%`）**：按需重载 `d_f / d_ft1 / d_ft2 / d_ft3`，将 `fp6_mul_coop3_lo` 寄存器溢出由 `100 B / 128 B` 压降至 **`4 B / 8 B`**，单次合并耗时由 `29.94 ms` 降至 `27.70 ms`。
- **Miller Loop Lazy-6 Karatsuba（`fp6_mul_lazy6_ni_s64`）**：在 `fp12_sqr_zstack_64` 中启用 `U544` 延迟约减 `Fp6` 乘法（单次配对再削减 **`768` 次** 256-bit Montgomery 约减）并直接写入 `r.c0/c1/c2` 释放 48 个寄存器，配合 Final Exp 优化将 **Pairing** 推升至 **`1,169,707 op/s`（`+2.37%`, `84.9%` of UB）**！
- **零溢出 21-Mul 3-Lane 协同环面（`k_gt_torus_s1_coop3`, `+10.8%` 单核 / `+5.56%` 端到端）**：
  - 外联 `torus_step_coop3_v7`（彻底消除 v6.0 试探版的 `168 B` 溢出 → **`0 B` 溢出**），跳过 Step 0（`0` 次乘法）与 Step 1 $D=1$ 退化项（`1` 次乘法代替 `2` 次），叠加 3-Lane 并行 `prefetch.global.L1`，将 **GT fixed Exp** 推升 **`+5.56%`** 至 **`26,044,860 op/s`（`80.0%` of UB, `99.93%` SM 活跃率，主核 `100.00%`）**，同步拉升 **IBS Sign (`+2.13%`)**、**IBE Encap (`+1.96%`)** 与 **IBS Verify (`+2.03%`)**！
- **原地输出 `GT Exp (GLS)` + 本地栈去全局化 `G1 PM`**：`k_sm9_gt_exp_fused_coop3` 消除冗余临时寄存器并打包 `top_m`（**`2,729,090 op/s`, `+1.77%`**）；`g1_w5_precomp_slot` 将 `Z[15]/pref[15]` 迁回线程本地 L1 栈，释放 `16.88 MiB` L2 容量专供 `d_t16`。

### 4.2 SM3 极致双发（`95.82%` Hardware Compute SOL）与 SM2 零溢出 Verify（`92.3%` UB）
- **SM3 `IADD3-SS1 + 非易失 FMA-TT` 极限混合双发（`sm3_cuda.cu`, `+3.82%`）**：
  - 针对 SM3 关键串行依赖链 $a \to \text{rotl}(a,12) \to SS_1 \to SS_2 \to TT_1$，将 $SS_1 = \text{rotl}(a_{12} + e + T_j, 7)$ 由 2 条串行 `IMAD` 坍缩为 **1 条 3 输入 `IADD3`**（直接砍半关键路径延迟），同时将 `fma_add` 改为非 `volatile` `mad.lo.u32` 让 `ptxas` 自由跨管线重排 $TT_1/TT_2$；
  - `cuobjdump --dump-sass` 验证单 64B 块达成 **零冗余指令**（`592 SHF + 484 LOP3 + 64 IADD3 + 16 PRMT + 384 IMAD`），**SM3 Multi-Block** 飙升至 **`2,761.38 Gbps`（`+3.82%`, `91.2%` of 严格 UB, `ncu` 硬件 Compute SOL 高达 `95.82%`！）**。
- **SM2 零溢出懒重载 + L1 预取 Verify（`sm2_cuda.cu`, `+1.28%`）**：
  - 在 `k_sm2_verify_loop_w5` 中按阶段懒重载 `r, s, e` 并以 `vals[11] + prefetch.global.L1` 消除 `pt_nxt` 16 寄存器双缓冲压力，**SM2 Verify** 提速至 **`10,374,411 op/s`（`92.3%` of UB）**，带动 SM2 整族 4 项均值首次突破 **`90.29%` of UB**（`Sign 90.0% / Verify 92.3% / Fixed 87.0% / Unknown 91.8%`）。

### 4.3 v6.0 → v7.0 探索与证伪记录（严格实测，绝不盲目引入负优化）

| 候选方向 | 原型实测结果（均 `bad=0`） | 结论与根因 |
| :--- | :--- | :--- |
| **`OCC=16` 2-Lane 协同 Karabina + 融合 Prologue + 外联 `emit_kc`** | `exp_t_p1` **`+32.8%`**，`exp_t_p3` **`+4.3%`** | **✅ 采纳** — `32/32` 满载 + `79.37%` SOL + `36 B` 低溢出 |
| **零溢出 21-Mul 3-Lane `k_gt_torus_s1_coop3` + 并行 L1 预取** | 单核 **`+10.8%`**，端到端 **`+5.56%`**（`100.0%` SM%） | **✅ 采纳** — 0 B 溢出 + 跳过 Step 0/1 冗余乘 |
| **零溢出懒重载 `fe_combine_core_coop3` & Miller Lazy-6 `fp12_sqr`** | `fe_combine` **`+8.1%`**，Miller **`+1.0%`** | **✅ 采纳** — 联手推动 Pairing 至 **`1.170M op/s` (`+2.37%`)** |
| **SM3 `IADD3-SS1 + 非易失 FMA-TT` 混合双发** | **`+3.82%`**（`2,761.4 Gbps`, `ncu` SOL **`95.82%`**） | **✅ 采纳** — 缩短关键链 4 周期并达成 SASS 零冗余 |
| **SM2 Verify 懒重载 + L1 预取（保持 1-Launch Split）** | **`+1.28%`**（`10.37M op/s`, `92.3%` UB） | **✅ 采纳** — 零溢出且避免多 Wave 尾波损耗 |
| **12-Warp Coop2 Miller Loop / Lazy-12 `fp12_mul` / 融合 `G2 PM`** | `-32.3%` / `-11.4%` / `-3.2%` | **❌ 放弃** — `168-reg` 大结构 ABI 局部栈往返抵消算术收益 |
| **Signed `w=5` Frobenius-4D `GT Exp` / 融合 `Torus S1+Prep`** | `-2.5%` / `-5.5%` | **❌ 放弃** — 39 次 Frobenius 成本 + 融合后寄存器/调度开销高于省下的 DRAM 读写 |
| **融合持久化 / L2 分块 `SM2 Verify` & `Unknown PMul`（`OCC=6/8`）** | `-3.5%` 至 `-5.6%` | **❌ 放弃** — `sm2_dbl_5x` 已 100% 掩盖 `d_t16` DRAM 延迟；`OCC=8` 1-Launch 无尾波是最优解 |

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
        L2C["Warp 级持久化 Work-Stealing & L2 驻留工作池 (25/25 项 ncu SM ≥ 99.10%)"]
    end

    subgraph L3["3. 核心国密算法路径 [CUDA v7.0 已完成, 均值 88.4% UB]"]
        SM2["SM2 路径: 8×32 MAD96 + R64 & 零乘 Solinas Div30 / 2-Wave L2-2K Sign & Fixed / 零溢出懒重载 Verify (90.3% UB)"]
        SM3["SM3 路径: 16-Word 滚动寄存器 + IADD3-SS1 / FMA-TT 零冗余双发 (92.1% UB, 95.8% SOL)"]
        SM4["SM4 路径: 91-LOP3 Bitsliced-32 CTR (99.0% UB) & 32-Bank 0-BC 步长1 流式 ECB (95.8% UB)"]
        SM9["SM9 路径: Lazy-6 SoA SMEM Miller / OCC16 Coop2 Karabina / 21-Mul Coop3 环面 / 零溢出 Coop3 扩域塔"]
    end

    subgraph L4["4. 多内核计算后端"]
        CUDA["CUDA Backend [已完成] (NVIDIA PTX/SASS / ncu SM 均值 99.61%)"]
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
│       │   ├── sm9_v6_coop.cuh         # v7.0: Lazy-6 SoA SMEM Miller、OCC16 Coop2 Karabina、21-Mul 零溢出 Coop3 环面与零溢出 Scott/GT Exp
│       │   ├── sm9_cuda.cu             # SM9 1.17M 配对/解封、26.0M 环面、2.73M L2 融合 GT Exp、本地栈 G1 PM 与 IBS/IBE/KA 全套管线
│       │   ├── sm2_cuda.cu             # SM2 8×32 MAD96 + R64 & 零乘 Solinas Divsteps-30、2-Wave Sign/Fixed 与零溢出懒重载 Verify
│       │   ├── sm3_cuda.cu             # SM3 Blackwell IADD3-SS1 + 非易失 FMA-TT 零冗余双发压缩内核 (95.82% SOL)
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
- **GM/T 0044-2016 (SM9)**：双线性检验 $e(2P_1, P_2) == e(P_1, P_2)^2$、标准 $e(P_1, P_2)$、纯寄存器 `H1_32 == Ref H1`、`divsteps-30` `fp_inv`/`fn_inv` vs Fermat 边界逐比特校验、8,192 组随机标量逐比特对拍（`G1 w=26 XYZZ` / `G1 L2-w5` / `G2 w=22 XYZZ` / `G2 Split` / `GT Torus w=22 Coop3` / `GT Torus w0-only` / `GT L2-Fused Coop3` / `v7.0 Lazy-6 SoA-SMEM + Coop2/3 Pairing`）、Appendix A 精确 $g = e(P_1, P_{\text{pub-s}})$

### 7.3 运行性能基准与 `ncu` SM 活跃率复现

```bash
# 运行 SM9 全部 16 项算子与方案压测（10 轮均值，对标 GAPS 论文）
./build/bench_sm9 10

# 运行 SM2 / SM3 / SM4 全量压测（10 轮均值，对标 gECC / firefrogliu / caixianzhang）
./build/bench_sm234 10

# 使用 Nsight Compute 验证全量 25 项硬件 SM 活跃占用率 (≥99.10%) 与 SOL%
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
- [x] **Phase 8：CUDA v7.0 全栈微架构冲顶与管线极限验证（全量 25 项均值推进至 `88.39%` of `UB`、`6/25 ≥ 95%`、`11/25 ≥ 90%`、`24/25 ≥ 80%`，`ncu` SM 均值 `99.61%`）**
  - 落地 **`OCC=16` 2-Lane 协同 Karabina + 融合 Prologue**（`+32.8%`）、**零溢出 21-Mul 3-Lane 协同环面 `k_gt_torus_s1_coop3`**（`GT fixed Exp +5.56%` 至 **`26.04M op/s`**, `100.0%` 主核 SM%）、**零溢出懒重载 Scott 合并 + 外联 `emit_kc` + Miller Lazy-6**（`Pairing +2.37%` 至 **`1.170M op/s`**）、**`IADD3-SS1 + 非易失 FMA-TT` 零冗余 SM3**（**`2,761.38 Gbps`**, `+3.82%`, `ncu` Compute SOL **`95.82%`**）与 **零溢出懒重载 SM2 Verify**（**`10.37M op/s`**, `+1.28%`, SM2 整族首破 **`90.3%` UB**），25/25 项 `ncu` SM 活跃率严格 **≥ 99.10%**
- [ ] **Phase 9：OpenCL 跨厂商后端落地** `[待完成]` — 将有限域/扩域算术与 SM3/SM4 内核移植至 OpenCL 后端，支持 AMD / Intel / ARM GPU
- [ ] **Phase 10：KUDA 跨路径适配与生态集成** `[待完成]` — 接入 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 跨硬件 CUDA 兼容后端，支持边缘与国产异构 GPU，并提供 C / Python / Go / GmSSL Engine 绑定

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
