# guomi-gpu

> 面向国密核心算法（**SM2 / SM3 / SM4 / SM9**）的极致性能异构 GPU 加速框架，支持 **CUDA / OpenCL / KUDA / CPU** 多后端内核动态选择与统一算法管线调度。
>
> **当前版本**：**v5.0**（`CUDA 主力后端 + CPU 参考对拍 + 全套 SM2/SM3/SM4/SM9 已完成并通过全部 25 项 GM/T 官方标准向量、Divsteps-30 边界校验与 8,192 点逐比特一致性校验`；`OpenCL` 与 `KUDA` 跨硬件后端已预留 HAL 抽象与 CMake 开关，标注 `[待完成]`）。

---

## 1. v5.0 综合优化战绩（NVIDIA GeForce RTX 5060 Ti）

以 **v4.0**（已较 v1.0 提速 `3.17×`、较开源/GAPS 领先 `20.63×` 且多算子已紧贴 Blackwell `sm_120` 硬件 Roofline）为基线，本轮 **v5.0** 在严格恪守 **100% 独立随机输入、100% GM/T 精确数学合规、零作弊** 的前提下，通过 **Warp 一致早退 Bernstein-Yang `divsteps-30` 模逆（SM9 模 $q$ / 模 $N$ 及 SM2 零乘法 Solinas 模 $p$，较 Fermat 提速 `8–9×`、零栈零溢出）+ 零溢出持久化 L2 驻留符号 `w=5` GLV `G1 PM`（`18 MiB` 永久 L2 槽位 + `__stcs` 防污染写回）+ 零溢出 `torus_mul_mixed_v5` 环面乘法 + 零栈 L2 分块双核 SM2 Fixed/Sign + 步长 1 合并流式 `SM4-ECB`**，进一步向芯片物理极限逼近：

- **全算法综合提升（相对 v4.0 基线，10 轮干净实测均值）**：
  - **全部 25 项基准算子算术平均提升**：**`+3.09%`**（严格几何平均 **`+3.05%`**）；其中 **20 / 20 项非对称/配对计算算子全部严格超越 v4.0**（算术平均 **`+3.86%`**、几何平均 **`+3.83%`**），`SM3`/`SM4` 共 5 项均已稳定贴合 Blackwell 16-wide ALU / GDDR7 物理极限（其中 `SM4-ECB` 再提 `+0.63%`）；
  - **分族算术平均提升（v5.0 相对 v4.0）**：**SM2 (4 项) `+4.01%`** *(单算子最高 **`+7.32%`**)* · **SM9 (16 项) `+3.82%`** *(单算子最高 **`+8.78%`**)* · **SM4 (3 项) `+0.14%`** *(**98.5%** 原始 `memcpy` 物理上限)* · **SM3 (2 项) `-0.17%`** *(**100%** 16-wide ALU 物理上限)*；
  - **标志性新纪录**：
    - **SM9-IBS KeyGen** 冲至 **`152,956,340 op/s`**（`+8.78%`，**75.05× GAPS**），**SM9-IBE KeyGen** 达 **`49,293,453 op/s`**（`+4.66%`，**89.51× GAPS**），**SM9-KA KeyGen** 达 **`49,145,341 op/s`**（`+4.61%`，**89.30× GAPS**）；
    - **SM2 Sign** 跃升 **`+7.32%`** 至 **`235,662,040 op/s`**（**31.71× gECC**），**SM2 Fixed PMul** 达 **`235,206,433 op/s`**（`+2.48%`，**38.28× gECC**），**SM2 Unknown PMul** 达 **`10,755,807 op/s`**（`+3.58%`），**SM2 Verify** 达 **`10,271,482 op/s`**（`+2.65%`）；
    - **SM9 GT fixed Exp** 借助零溢出 `torus_mul_mixed_v5` 跃升 **`+6.96%`** 至 **`24,641,598 op/s`**（**26.32× GAPS**）；
    - **SM9 G1 PM (GLV)** 借助 L2 驻留符号 `w=5` 突破千万至 **`10,271,014 op/s`**（`+5.33%`），同步带动 **SM9-IBS Sign (`7,497,130 op/s`, `+6.71%`)**、**SM9-IBE Encap (`7,537,837 op/s`, `+6.70%`)**、**SM9-KA MsgExch (`10,236,210 op/s`, `+5.69%`)**；
    - **SM9-IBE Decap 首次突破 100 万次/秒大关**：**`1,007,549 op/s`**（`+1.16%`，**6.80× GAPS**），与 **Pairing (`1,012,616 op/s`, `+0.88%`, 6.37× GAPS)** 双双站稳单卡百万级！
  - **累计跨越（v5.0 相对 v1.0 与开源/论文）**：全部 25 项相对 v1.0 算术平均 **`3.28×`（`+228.19%`）**、几何平均 **`2.90×`（`+190.42%`）**；相对开源 SOTA / GAPS 论文算术平均 **`21.60×`**、几何平均 **`11.52×`**，最高达到 **89.51× GAPS（SM9-IBE KeyGen）**、**89.30× GAPS（SM9-KA KeyGen）**、**75.05× GAPS（SM9-IBS KeyGen）**、**38.28× gECC（SM2 Fixed PMul）**、**31.71× gECC（SM2 Sign）**、**27.23× BESTICSP（SM4-CTR BS32）**、**7.68× firefrogliu（SM3）**！
- **硬件 SM 占用率（Nsight Compute `ncu` 2026.2.1.0 全量实测）**：
  - 全部 **25 / 25** 项基准算子的硬件 `sm__cycles_active.avg.pct_of_peak_sustained_elapsed`（多核管线按实测内核耗时加权）均严格 **≥ 99.19%**（范围 **99.19%–99.90%**，全量均值 **99.58%**，其中 SM9 16 项均值 **99.64%**）。
- **标准合规性与 100% 零水分评测**：
  - 全部 **25 / 25** 项 **GM/T 0002 / 0003 / 0004 / 0044** 官方标准向量、Divsteps-30 边界对拍（`0, 1, R, M-1, random` 与 Fermat 逐比特等价）及逐比特一致性测试 100% PASS；
  - SM2 批量 **589,824 / 589,824** 条独立随机签名 GPU 端全部验签 VALID；
  - SM9 全部 **8,192 / 8,192** 组随机标量在 `G1 w=26 XYZZ`、`G1 L2-w5 v5`、`G2 w=22 XYZZ`、`G2 Split-v5`、`GT Torus w=22`、`GT Torus w0-only`、`GT 15-Entry`、`Split Batched Pairing` 与参考实现间逐比特 100% 一致；
  - SM4 严格采用 GPU 端生成的 **108 MiB 真伪随机明文**，杜绝全同明文广播作弊。

---

## 2. 全套国密算法完整对比大表（开源 / GAPS · v1.0 · v2.0 · v3.0 · v4.0 基线 · v5.0 优化版）

> **测试平台**：NVIDIA GeForce RTX 5060 Ti（Blackwell CC 12.0 / `sm_120`，36 SMs / 4,608 CUDA Cores，L2 32 MiB / Persisting L2 20 MiB，16 GiB GDDR7 448 GB/s，CUDA 13.2.78，`ncu` 2026.2.1.0，10 轮干净实测均值）。
> **说明**：SM9 论文基线为 GAPS（*Cybersecurity* 2024，RTX 3080 68 SMs）；SM2 / SM3 / SM4 开源基线均拉取源码并在**同一张 RTX 5060 Ti** 上编译同机实测。

| 算法族 | 算子 / 密码方案 | 开源最优 / GAPS 论文 | `guomi-gpu` v1.0 | `guomi-gpu` v2.0 | `guomi-gpu` v3.0 | `guomi-gpu` v4.0 基线 | **`guomi-gpu` v5.0 优化版** | **v5.0 相对 v4.0** | **v5.0 相对 v1.0** | **v5.0 相对开源 / GAPS** | v5.0 CV | `ncu` SM 活跃率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 曲线** | **Pairing `e(P1, P2)`** | 158,991 op/s *(GAPS)* | 550,071 op/s | 613,086 op/s | 633,004 op/s | 1,003,827 op/s | **1,012,616 op/s** | **+0.88%** (1.01×) | **1.84×** (+84.1%) | **6.37×** (+536.9%) | 0.204% | **99.51%** |
| **SM9 曲线** | **G1 PM (L2 驻留符号 `w=5` GLV)** | 2,585,631 op/s *(GAPS)* | 3,792,569 op/s | 5,246,337 op/s | 8,914,319 op/s | 9,750,904 op/s | **10,271,014 op/s** | **+5.33%** (1.05×) | **2.71×** (+170.8%) | **3.97×** (+297.2%) | 0.068% | **99.57%** |
| **SM9 曲线** | **G1 fixed PM (`w=26` XYZZ+Div30)** | 26,870,531 op/s *(GAPS)* | 40,096,641 op/s | 57,706,418 op/s | 118,813,995 op/s | 171,979,601 op/s | **175,900,395 op/s** | **+2.28%** (1.02×) | **4.39×** (+338.7%) | **6.55×** (+554.6%) | 0.207% | **99.82%** |
| **SM9 曲线** | **G2 PM (4D-GLS 4K-Split+Div30)** | 633,403 op/s *(GAPS)* | 1,336,025 op/s | 2,562,807 op/s | 2,532,786 op/s | 4,538,433 op/s | **4,614,222 op/s** | **+1.67%** (1.02×) | **3.45×** (+245.4%) | **7.28×** (+628.5%) | 0.088% | **99.31%** |
| **SM9 曲线** | **G2 fixed PM (`w=22` XYZZ+Div30)** | 5,189,675 op/s *(GAPS)* | 12,487,925 op/s | 18,569,610 op/s | 37,772,856 op/s | 50,493,546 op/s | **51,676,380 op/s** | **+2.34%** (1.02×) | **4.14×** (+313.8%) | **9.96×** (+895.8%) | 0.261% | **99.90%** |
| **SM9 曲线** | **GT Exp (4D-GLS Split 15项表)** | 313,821 op/s *(GAPS)* | 459,853 op/s | 1,234,981 op/s | 1,836,943 op/s | 2,332,861 op/s | **2,347,549 op/s** | **+0.63%** (1.01×) | **5.10×** (+410.5%) | **7.48×** (+648.1%) | 0.060% | **99.41%** |
| **SM9 曲线** | **GT fixed Exp (零溢出 `T2`+Div30)** | 936,095 op/s *(GAPS)* | 5,834,762 op/s | 8,783,340 op/s | 14,483,697 op/s | 23,038,195 op/s | **24,641,598 op/s** | **+6.96%** (1.07×) | **4.22×** (+322.3%) | **26.32×** (+2,532.4%) | 0.104% | **99.82%** |
| **SM9 方案** | **SM9-IBS KeyGen** | 2,038,071 op/s *(GAPS)* | 28,003,551 op/s | 46,730,577 op/s | 94,466,341 op/s | 140,608,588 op/s | **152,956,340 op/s** | **+8.78%** (1.09×) | **5.46×** (+446.2%) | **75.05×** (+7,405.0%) | 0.030% | **99.80%** |
| **SM9 方案** | **SM9-IBS Sign** | 248,240 op/s *(GAPS)* | 2,240,623 op/s | 2,668,370 op/s | 5,605,165 op/s | 7,025,997 op/s | **7,497,130 op/s** | **+6.71%** (1.07×) | **3.35×** (+234.6%) | **30.20×** (+2,920.1%) | 0.052% | **99.61%** |
| **SM9 方案** | **SM9-IBS Verify** | 88,025 op/s *(GAPS)* | 487,079 op/s | 533,731 op/s | 593,964 op/s | 951,414 op/s | **964,578 op/s** | **+1.38%** (1.01×) | **1.98×** (+98.0%) | **10.96×** (+995.8%) | 0.200% | **99.49%** |
| **SM9 方案** | **SM9-IBE KeyGen** | 550,718 op/s *(GAPS)* | 10,719,448 op/s | 16,952,661 op/s | 34,911,824 op/s | 47,097,798 op/s | **49,293,453 op/s** | **+4.66%** (1.05×) | **4.60×** (+359.9%) | **89.51×** (+8,850.8%) | 0.093% | **99.89%** |
| **SM9 方案** | **SM9-IBE Encap** | 238,001 op/s *(GAPS)* | 2,104,309 op/s | 2,722,493 op/s | 5,719,540 op/s | 7,064,326 op/s | **7,537,837 op/s** | **+6.70%** (1.07×) | **3.58×** (+258.2%) | **31.67×** (+3,067.1%) | 0.071% | **99.61%** |
| **SM9 方案** | **SM9-IBE Decap** | 148,261 op/s *(GAPS)* | 545,881 op/s | 622,393 op/s | 627,624 op/s | 995,953 op/s | **1,007,549 op/s** | **+1.16%** (1.01×) | **1.85×** (+84.6%) | **6.80×** (+579.6%) | 0.196% | **99.49%** |
| **SM9 方案** | **SM9-KA KeyGen** | 550,348 op/s *(GAPS)* | 10,659,263 op/s | 16,931,218 op/s | 34,894,285 op/s | 46,978,796 op/s | **49,145,341 op/s** | **+4.61%** (1.05×) | **4.61×** (+361.1%) | **89.30×** (+8,829.9%) | 0.146% | **99.88%** |
| **SM9 方案** | **SM9-KA MsgExch** | 1,137,015 op/s *(GAPS)* | 3,791,896 op/s | 5,235,084 op/s | 8,903,228 op/s | 9,685,446 op/s | **10,236,210 op/s** | **+5.69%** (1.06×) | **2.70×** (+169.9%) | **9.00×** (+800.3%) | 0.226% | **99.60%** |
| **SM9 方案** | **SM9-KA SKeyGen** | 77,997 op/s *(GAPS)* | 234,174 op/s | 351,651 op/s | 459,179 op/s | 680,059 op/s | **689,144 op/s** | **+1.34%** (1.01×) | **2.94×** (+194.3%) | **8.84×** (+783.6%) | 0.085% | **99.48%** |
| **SM2 椭圆曲线** | **SM2 Sign (L2-2K 零栈+Solinas Div30)** | 7,431,141 op/s *(gECC)* | 62,879,967 op/s | 95,519,716 op/s | 167,202,056 op/s | 219,587,663 op/s | **235,662,040 op/s** | **+7.32%** (1.07×) | **3.75×** (+274.8%) | **31.71×** (+3,071.3%) | 0.255% | **99.19%** |
| **SM2 椭圆曲线** | **SM2 Verify (零 `d_z` Split+Div30)** | 2,529,196 op/s *(gECC)* | 4,639,359 op/s | 6,358,551 op/s | 8,566,024 op/s | 10,006,162 op/s | **10,271,482 op/s** | **+2.65%** (1.03×) | **2.21×** (+121.4%) | **4.06×** (+306.1%) | 0.026% | **99.83%** |
| **SM2 椭圆曲线** | **SM2 Fixed PMul (L2-2K 零栈+Div30)** | 6,144,491 op/s *(gECC)* | 65,788,986 op/s | 96,975,476 op/s | 176,027,282 op/s | 229,515,493 op/s | **235,206,433 op/s** | **+2.48%** (1.02×) | **3.58×** (+257.5%) | **38.28×** (+3,727.9%) | 0.058% | **99.20%** |
| **SM2 椭圆曲线** | **SM2 Unknown PMul (3K Split+Div30)** | 3,932,695 op/s *(gECC)* | 4,626,240 op/s | 6,489,402 op/s | 8,917,099 op/s | 10,384,278 op/s | **10,755,807 op/s** | **+3.58%** (1.04×) | **2.32×** (+132.5%) | **2.73×** (+173.5%) | 0.056% | **99.87%** |
| **SM3 杂凑** | **SM3 64B-block 批处理 (64 MiB)** | 350.27 Gbps *(firefrogliu)* | 2,107.57 Gbps | 2,105.96 Gbps | 2,107.76 Gbps | 2,114.12 Gbps | **2,105.86 Gbps** | **-0.39%** (1.00×) | **1.00×** (-0.1%) | **6.01×** (+501.2%) | 0.680% | **99.22%** |
| **SM3 杂凑** | **SM3 多块合并流 (360 MiB, FMA双发)** | 350.27 Gbps *(firefrogliu)* | 2,475.71 Gbps | 2,690.19 Gbps | 2,697.31 Gbps | 2,687.20 Gbps | **2,688.51 Gbps** | **+0.05%** (1.00×) | **1.09×** (+8.6%) | **7.68×** (+667.6%) | 0.056% | **99.72%** |
| **SM4 分组密码** | **SM4-CTR 最强 (91-LOP3 BS32)** | 934.89 Gbps *(caixianzhang)* | 989.71 Gbps | 1,429.06 Gbps | 1,491.70 Gbps | 1,495.79 Gbps | **1,494.19 Gbps** | **-0.11%** (1.00×) | **1.51×** (+51.0%) | **1.60×** (+59.8%) | 0.146% | **99.49%** |
| **SM4 分组密码** | **SM4-ECB 最强 (0-BC 流式步长1)** | 934.89 Gbps *(caixianzhang)* | 973.01 Gbps | 1,365.44 Gbps | 1,457.32 Gbps | 1,451.84 Gbps | **1,460.94 Gbps** | **+0.63%** (1.01×) | **1.50×** (+50.1%) | **1.56×** (+56.3%) | 0.110% | **99.42%** |
| **SM4 分组密码** | **SM4-CTR Bitsliced-32 (恒定时间)** | 54.87 Gbps *(BESTICSP)* | 182.98 Gbps | 1,429.06 Gbps | 1,491.70 Gbps | 1,495.79 Gbps | **1,494.19 Gbps** | **-0.11%** (1.00×) | **8.17×** (+716.6%) | **27.23×** (+2,623.1%) | 0.146% | **99.49%** |
| **分族小结** | **SM9 (16 项) · SM2 (4 项) · SM3 (2 项) · SM4 (3 项)** | — | v1.0 | v2.0 | v3.0 | v4.0 基线 | **SM2 `+4.01%` · SM9 `+3.82%` · SM4 `+0.14%` · SM3 `-0.17%`** | **非对称 20 项全胜 `+3.86%`** | 跨四代持续逼近物理上限 | 全项大幅领先开源与论文 | — | **99.19%–99.90%** |
| **全量综合汇总** | **全部 25 项基准算子综合均值** | 开源最优 / GAPS | `guomi-gpu` v1.0 | `guomi-gpu` v2.0 | `guomi-gpu` v3.0 | `guomi-gpu` v4.0 | **`guomi-gpu` v5.0** | **算术 `+3.09%` / 几何 `+3.05%`** | **算术 `3.28×` / 几何 `2.90×`** | **算术 `21.60×` / 几何 `11.52×`（最高 `89.51×`）** | **极低 CV** | **均值 `99.58%` (25/25 ≥99.19%)** |

---

## 3. RTX 5060 Ti (`sm_120`) 物理硬件天花板（Roofline）与 v5.0 实验透明分析

> **为什么在 v4.0 基础上诚实实现“再综合提速 `+80%`”在物理上不可行？**
> 在严格坚持 **100% 独立随机输入、100% GM/T 0002/0003/0004/0044 数学合规、零作弊** 的前提下，v4.0 已将四族算法全部推至 RTX 5060 Ti（36 SMs / 16 GiB GDDR7 448 GB/s / 32 MiB L2）的硅片物理天花板附近。v5.0 不仅落定了全部真实正向收益，而且在隔离原型中逐项定量验证了所有潜在微架构与算法假设，以下为实测物理边界与证伪记录：

### 3.1 硅片物理硬件上限（Roofline 实测）

| 物理硬件维度 | RTX 5060 Ti 实测物理极限 | `guomi-gpu` v5.0 实测利用率 | 说明与硬件物理约束 |
| :--- | :--- | :--- | :--- |
| **GDDR7 双向流式拷贝墙** | **`1,516.89 Gbps`** (`379.2 GB/s`, 零密码学 `__ldcs`+`__stcs` 108 MiB 裸对拷) | **SM4-CTR BS32: `98.5%`** (`1,494.19 Gbps`)<br>**SM4-ECB 0-BC: `96.3%`** (`1,460.94 Gbps`) | SM4 已距零计算裸显存拷贝仅剩 1.5%–3.7%，物理上不可能再提速 `+80%`。 |
| **Blackwell 16-wide ALU (`SHF`/`LOP3`) 墙** | **`~2,687 Gbps`**（`SHF` 与 `LOP3` 在 `sm_120` 均为 16-wide；`IMAD` 模拟移位需 2 条指令反而更慢） | **SM3 Multi-Block: `100.0%`** (`2,688.51 Gbps`, `336.1 GB/s`) | 实测 `IADD3` (`2,550 Gbps`) 与 `IMAD`-rotl (`2,283–2,461 Gbps`) 均弱于 v4.0 ALU+FMA 双发，确认已达指令吞吐上限。 |
| **INT32 `IMAD.WIDE.U32` 算力墙** | **SM9 `Fp` Comba `MAD96`: `20.38 Gmul/s`**<br>**SM2 `Fp` `R64` Solinas: `32.50 Gmul/s` / `43.95 Gsqr/s`** | 20 项 SM9/SM2 算子全部受限于 `IMAD.WIDE.U32`（`32-wide`）与 LSU（`4×–16×` 更窄）之比 | 实测 Karatsuba `4×4` (`20.26 Gmul/s`) 与 CIOS (`13.83 Gmul/s`) 均未超过 `Comba MAD96`；INT8 Tensor Core 端到端仅 `3.32 Gmul/s`（慢 `6.1×`）。 |
| **16 GiB 显存安全容量墙** | **`15.31 GiB`**（`15,674 MiB` 实测可用显存） | **SM9 表占用 `10.90 GiB` + 统一工作池 `2.56 GiB`**；**SM2 `w=24` 表 `5.004 GiB`** | SM2 缩减至 10 窗需 $B^{10} \ge 2^{256} \Rightarrow 15.16\text{ GiB}$，剩余 153 MiB 无法容纳输出与缓冲；SM9 `gls_decompose_4d` 4M 标量实测上界为完整 65-bit（`0x1d49b9ff52974974b`），无法压缩进 `2^{23}` 顶窗。 |

### 3.2 v5.0 原型探索与证伪记录（避免盲目引入负优化）

| 候选算法 / 微架构方向 | 原型验证结果（均通过 `bad=0` 数学对拍） | 结论与根因 |
| :--- | :--- | :--- |
| **Bernstein-Yang `divsteps-30`（SM9 $q$/$N$ + SM2 零乘 Solinas $p$）** | **`586M–620M inv/s`**（`0 B` 栈、`0 B` 溢出，较 Fermat 提速 **`8–9×`**） | **✅ 采纳** — 全面替换全部模逆调用点，直接驱动 `SM9-IBS KeyGen` `+8.78%`、`SM2 Sign` `+7.32%` 等全族提速 |
| **L2 驻留符号 `w=5` GLV `G1 PM` (`18 MiB` 永久槽位 + `__noinline__` 预计算)** | **`10.27M op/s`**（相对 v4.0 **`+5.33%`**，暂存显存从 `1.5 GiB` 降至 `35 MiB`） | **✅ 采纳** — 加速 `G1 PM`、`IBS Sign`、`IBE Encap`、`KA MsgExch` |
| **零溢出 `torus_mul_mixed_v5` (`k_gt_torus_s1`)** | 消除 `148 B / 100 B` 寄存器溢出 → **`0 B` 溢出**，`GT fixed Exp` **`+6.96%`** | **✅ 采纳** — 同步惠及全部 5 项含 `GT` 固定基的算子/方案 |
| **零栈 L2-2K SM2 Fixed/Sign & 零 `d_z/d_pref` SM2 Unk/Verify** | 消除 `5,120 B / 3,072 B` 局部栈帧与 `1.13 GiB` 显存占用，`SM2 Sign` **`+7.32%`** | **✅ 采纳** — SM2 全部 4 项均严格提速 `+2.48%` 至 `+7.32%` |
| **步长 1 合并流式 `SM4-ECB 0-BC` (`__ldcs`/`__stcs`)** | **`1,460.94 Gbps`**（相对 v4.0 `+0.63%`，`96.3%` 裸拷贝天花板） | **✅ 采纳**（`SM4-CTR BS32` 实测流式访存反而降速，保留原 `__ldg`） |
| **Karatsuba `4×4` 256-bit 乘法 / 行主序 CIOS** | `20.26 Gmul/s` / `13.83 Gmul/s` vs `Comba MAD96` **`20.38 Gmul/s`** | **❌ 放弃** — 50+ 条额外进位链抵消 16 次 IMAD 节省 |
| **批仿射 G1/G2 (`2P+Q` ELM)、仿射稀疏 Miller Loop** | Miller `1.62M` vs v4.0 `1.825M`；G2 `4.23M` vs v4.0 `4.54M` | **❌ 放弃** — `sm_120` LSU 管线比 IMAD 窄 `4×–16×`，全局/局部访存吞噬算力 |
| **共享内存 Lazy-6 `fp6_mul` (`LDS.128`/`STS.128`, 100% 占用)** | `988.5 Mop/s` vs v4.0 寄存器版 **`1,012.8 Mop/s`** | **❌ 放弃** — 96 次共享访存与 20 条 17-word 进位链超出 6 次 Comba MontRed 节省 |
| **2-Kernel 融合 Final Exp / `GT Exp` `w=5` 符号窗** | Pairing `950k` vs `1,013k`；GT `2.25M` vs `2.35M` | **❌ 放弃** — 寄存器溢出与 39 次 Frobenius + 54 MiB L2 溢出导致退化 |

---

## 4. v5.0 核心架构与 Blackwell `sm_120` 极限优化详解

### 4.1 域算术与模逆引擎（`sm9_fp.cuh` / `sm2_cuda.cu`）
1. **Warp 一致早退 Bernstein-Yang `divsteps-30` 模逆（v5.0 新增，`~8–9×` 快于 Fermat）**：
   - 采用 20 轮 30-step 跳转矩阵（总计 600 divsteps，严格高于 256-bit `divsteps2` 理论最坏上界 590 步），保持 `[-M, M-1]` 严格钳位不变式与 `0` 输入安全处理；在第 11 轮起以 `__all_sync(__activemask(), g == 0)` 实现零分支分歧 Warp 级早退，全程 **`0 B` 栈帧、`0 B` 溢出**；
   - **SM2 零乘法 Solinas 特化**：利用 $-p_{\text{SM2}}^{-1} \bmod 2^{32} \equiv +1$ 与 $m \cdot p_{\text{SM2}} = m \cdot (-1 + 2^{64} - 2^{96} - 2^{224} + 2^{256})$，彻底消除模约减乘数计算与 $m \cdot p$ 全部 32×32 乘法，单卡实测达 **`586.17M inv/s`**！
2. **原生 `8×32` `MAD96` Comba 乘法与 17-Word 有符号 `U544` 延迟约减扩域塔**：
   - SM9 `Fp` 单域乘 **`20.38 Gmul/s`**，SM2 `Fp` 配合 4 轮 Radix-$2^{64}$ 零乘 Solinas-Montgomery 达 **`32.50 Gmul/s` / `43.95 Gsqr/s`**；
   - `U544` 延迟约减在 `fp6_mul_01` 中单配对节省 `608` 次 Montgomery 约减，`fp6_mul` 保持 `0 B` 局部溢出。

### 4.2 SM9（GM/T 0044-2016）：双百万级配对/解封与全族加速（`sm9_curve.cuh` / `sm9_cuda.cu`）
1. **双百万级 Optimal R-ate 配对与 IBE 解封（`Pairing 1,012,616 op/s`, `IBE Decap 1,007,549 op/s`）**：
   - 4 阶段零溢出分离批逆管线（Costello Miller Loop → `k_fe_easy_prep`/`fin<8>` → 3× Karabina 38-bit 批逆 `exp_t_cyc` → 精确 Scott 2009 合并）全面接入 `divsteps-30` 模逆，配合 288 常驻块 Warp Work-Stealing，实现 `99.49%–99.51%` `ncu` SM 活跃率。
2. **L2 驻留符号 `w=5` GLV `G1 PM`（v5.0 新增，`10,271,014 op/s`, `+5.33%`）**：
   - 以 `18,432` 个永久 L2 槽位（`18 MiB` `d_t16` 100% 驻留 32 MiB L2）结合 `__noinline__` 预计算 `g1_w5_precomp_slot`（`0 B` 溢出）、实时自同态 $\phi(x,y)=(\beta x, y)$ 与 `__stcs` 防 L2 污染写回，将混合点加次数削减 **60%** 且消除 `1.5 GiB` DRAM 暂存表，同步提速 **SM9-IBS Sign (`7.50M`, `+6.71%`)**、**SM9-IBE Encap (`7.54M`, `+6.70%`)**、**SM9-KA MsgExch (`10.24M`, `+5.69%`)**。
3. **零溢出环面 `T_2(\mathbb{F}_{p^6})` `w=22` `GT fixed Exp`（v5.0 优化，`24,641,598 op/s`, `+6.96%`）**：
   - 将环面混合乘抽离为 `__noinline__ torus_mul_mixed_v5`，将 `k_gt_torus_s1` 寄存器溢出从 `148 B / 100 B` 彻底清零至 **`0 B`**，配合 `K=16` `divsteps-30` 批逆解压，刷新 `GT fixed Exp` 至 **26.32× GAPS**。
4. **`w=26` `G1 fixed PM` (`175.90M`)、`w=22` `G2 fixed PM` (`51.68M`) 与 `Div30` KeyGen（最高 `89.51× GAPS`）**：
   - 借助 `fn_inv` `divsteps-30` 与纯寄存器 `sm9_hash_to_scalar_32`，**SM9-IBS KeyGen** 跃升 `+8.78%` 至 **`152.96M op/s`**，**SM9-IBE/KA KeyGen** 突破 **`49.29M / 49.15M op/s`**（`99.88%–99.90%` `ncu` SM 活跃率）。

### 4.3 SM2（GM/T 0003-2012）：零栈 L2 双核与零乘 Solinas `divsteps-30`
- **SM2 Sign (`235.66M op/s`, `+7.32%`, 31.71× gECC) & SM2 Fixed PMul (`235.21M op/s`, `+2.48%`, 38.28× gECC)**：将原 `5,120 B / 3,072 B` 局部栈帧彻底拆解为零栈 L2 分块双核管线（`TILE = 294,912`, `K=16` 零乘 Solinas `divsteps-30` 批逆，精确铺满 1 完整 Wave），在 `w=24` `XYZZ`（Sign 末步 `x-only` `5M+2S`）之上再获显著跃升；
- **SM2 Unknown PMul (`10.76M op/s`, `+3.58%`) & SM2 Verify (`10.27M op/s`, `+2.65%`)**：`k_sm2_precomp_w5_v5` 采用零乘 Solinas `divsteps-30` 彻底移除 `1.13 GiB` 全局 `d_z/d_pref` 访存，Unknown PMul 末端采用零栈 `k_sm2_unk_loop_w5_jac` + `k_sm2_unk_to_aff_v5<16>`，`ncu` SM 活跃率高达 **`99.83%–99.87%`**。

### 4.4 SM3 / SM4：紧贴 Blackwell ALU 与 GDDR7 物理天花板
- **SM3（GM/T 0004-2012）**：Blackwell ALU+FMA 双发 16-word 滚动压缩达到 **`2,688.51 Gbps`（7.68× `firefrogliu`）**，`ncu` SM 活跃率 **`99.72%`**；
- **SM4（GM/T 0002-2016）**：91-LOP3 恒定时间 Bitsliced-32 CTR 达到 **`1,494.19 Gbps`（裸拷贝 98.5%，27.23× `BESTICSP`）**；v5.0 将 32-Bank 0-BC 32KB 真随机 ECB 改为 **步长 1 128B 合并访存 + `__ldcs`/`__stcs` 流式读写**，提升至 **`1,460.94 Gbps`（裸拷贝 96.3%，1.56× `caixianzhang`）**。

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
        L2C["Warp 级持久化 Work-Stealing & L2 驻留工作池 (25/25 项 ncu SM ≥ 99.19%)"]
    end

    subgraph L3["3. 核心国密算法路径 [CUDA v5.0 已完成]"]
        SM2["SM2 路径: 8×32 MAD96 + R64 & 零乘 Solinas Div30 / L2-2K 零栈 Sign & Fixed / 3K Split Unk"]
        SM3["SM3 路径: 16-Word 滚动寄存器 + Blackwell ALU/FMA 双发压缩"]
        SM4["SM4 路径: 91-LOP3 Bitsliced-32 CTR & 32-Bank 0-BC 步长1 流式 ECB"]
        SM9["SM9 路径: 8×32 MAD96 + U544 延迟塔 + Div30 / 双百万级配对解封 / L2-w5 G1 / 零溢出 T2 GT"]
    end

    subgraph L4["4. 多内核计算后端"]
        CUDA["CUDA Backend [已完成] (NVIDIA PTX/SASS / ncu SM 均值 99.58%)"]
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
| `cuda` | NVIDIA GPU（Volta / Ampere / Ada / Hopper / Blackwell `sm_120`） | 纯 PTX `8×32 MAD96` Comba、Bernstein-Yang `divsteps-30`、有符号 `U544` 延迟扩域塔、L2 驻留 `w=5` G1、零溢出 `T2` 环面与 Warp Work-Stealing | **`[已完成]`** |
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
│       │   ├── sm9_cuda.cu             # SM9 双百万级配对/解封、L2 驻留 w=5 G1、零溢出 T2 GT 与 IBS/IBE/KA 全套内核
│       │   ├── sm2_cuda.cu             # SM2 8×32 MAD96 + R64 & 零乘 Solinas Divsteps-30、L2-2K 零栈 Sign/Fixed 与 Split w=5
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
cmake --build build -j4
```

> 非 RTX 50 系列 GPU 请将 `-DCMAKE_CUDA_ARCHITECTURES` 替换为对应计算能力（如 RTX 4090 为 `89`，RTX 3080/3090 为 `86`，A100 为 `80`）。

### 7.2 运行 GM/T 标准合规校验

```bash
./build/test_all
```

覆盖全部 **25 项国密标准向量与逐比特数学一致性测试**：
- **GM/T 0004-2012 (SM3)**：`"abc"` 及 `16x"abcd"` 向量与 CPU 双端对拍
- **GM/T 0002-2016 (SM4)**：单轮 ECB、1,000,000 次迭代 ECB、128 块 CTR 与 128 块 ECB（0-BC 32KB 流式与 91-LOP3 Bitsliced-32 均与 CPU 逐字节一致）
- **GM/T 0003-2012 (SM2)**：`8×32 MAD96` + `R64` Solinas 固定基点乘（`w=24` `XYZZ`）与未知点乘（`w=5`）`[dA]G == PA`、Appendix A.2 签名 `(r, s)`、零模逆验签、**Solinas `divsteps-30` vs Fermat 边界逐比特校验**（基准中额外执行 589,824 条独立随机签名全量 GPU 验签）
- **GM/T 0044-2016 (SM9)**：双线性检验 $e(2P_1, P_2) == e(P_1, P_2)^2$、标准 $e(P_1, P_2)$、纯寄存器 `H1_32 == Ref H1`、**`divsteps-30` `fp_inv`/`fn_inv` vs Fermat 边界逐比特校验**、8,192 组随机标量逐比特对拍（`G1 w=26 XYZZ` / `G1 L2-w5 v5` / `G2 w=22 XYZZ` / `G2 Split-v5` / `GT Torus w=22` / `GT Torus w0-only` / `GT 15-Entry` / `Split Batched Pairing`）、Appendix A 精确 $g = e(P_1, P_{\text{pub-s}})$

### 7.3 运行性能基准与 `ncu` SM 活跃率复现

```bash
# 运行 SM9 全部 16 项算子与方案压测（10 轮均值，对标 GAPS 论文）
./build/bench_sm9 10

# 运行 SM2 / SM3 / SM4 全量压测（10 轮均值，对标 gECC / firefrogliu / caixianzhang）
./build/bench_sm234 10

# 使用 Nsight Compute 验证全量 25 项硬件 SM 活跃占用率 (≥99.19%)
ncu --metrics sm__cycles_active.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum --csv \
    ./build/bench_sm234 1

ncu --metrics sm__cycles_active.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum --csv \
    ./build/bench_sm9 1
```

---

## 8. 开发路线图（Roadmap）

- [x] **Phase 0：架构设计与全网调研**
  - 完成多后端内核选择架构设计（CUDA / OpenCL / KUDA / CPU）及主流开源国密 CUDA 仓库同机建档
- [x] **Phase 1：工程骨架、BackendSelector 与 CPU 参考对拍**
  - 落地 CMake 构建系统、`BackendSelector` 运行时探测与 `test_all` 全套 GM/T 测试框架
- [x] **Phase 2：CUDA v1.0 全套国密落地（SM9 / SM2 / SM3 / SM4）**
  - 全部 16 项 SM9 超越 GAPS +46.5% 至 +1,846.4%，SM2/SM3/SM4 全面超越开源最优，SM 占用 >99%
- [x] **Phase 3：CUDA v2.0 微架构重构（相对 v1.0 算术均值 +69.94% / 几何均值 +51.36%）**
  - 512 位延迟约减扩域塔、Karabina 压缩平方、原地 15 项仿射 GLV/GLS、单步 Barrett `H1/H2`、纯 PTX Solinas SM2、Blackwell ALU+FMA 双发 SM3、纯寄存器 LOP3+PRMT 比特切片 SM4
- [x] **Phase 4：CUDA v3.0 跨代算术与高基数管线突破（相对 v2.0 算术均值再提速 +51.46%）**
  - Comba `9×29` 零乘 Solinas SM2 与 `9×29`/512-bit Lazy SM9 混合双引擎、零进位 `w=22` 高基数表、融合仿射 G2、两阶段分离预计算 GLV/w=5、15 项合并表 GT、91-LOP3 SM4-CTR 与 32-Bank 0-BC SM4-ECB
- [x] **Phase 5：CUDA v4.0 原生 `8×32` `MAD96` 域引擎、百万级配对与环面压缩体系（相对 v3.0 全量再提速 `+29.99%`，非对称 20 项 `+37.48%`）**
  - 落地纯 PTX `8×32 MAD96` Comba + `R64` 零乘 Solinas + 17-word 有符号 `U544` 延迟扩域塔、`w=26`/`w=24` `XYZZ` 固定基、射影环面 $T_2(\mathbb{F}_{p^6})$ `w=22` + `w0`-only 解压、零溢出全批逆配对、Warp 级持久化 Work-Stealing 与统一工作池
- [x] **Phase 6：CUDA v5.0 Bernstein-Yang `divsteps-30`、L2 驻留 `w=5` 与 Blackwell Roofline 终极榨干（相对 v4.0 全量再提速 `+3.09%`，非对称 20 项全胜 `+3.86%`，最高 `+8.78%`）**
  - 落地 Warp 早退 `divsteps-30`（SM9 $q$/$N$ + SM2 零乘 Solinas $p$ `586M inv/s`）、L2 驻留符号 `w=5` GLV `G1 PM`（`10.27M op/s`）、零溢出 `torus_mul_mixed_v5`（`GT fixed 24.64M op/s`）、零栈 L2-2K SM2 Sign/Fixed（`235.66M / 235.21M op/s`）与步长 1 流式 `SM4-ECB`（`1,460.94 Gbps`）；**SM9 Pairing (`1.013M`) 与 IBE Decap (`1.008M`) 双双破百万**，全量 25/25 项 `ncu` SM 活跃率 **99.19%–99.90%（均值 99.58%）**
- [ ] **Phase 7：OpenCL 跨厂商后端落地** `[待完成]`
  - 将有限域/扩域算术与 SM3/SM4 内核移植至 OpenCL 后端，支持 AMD / Intel / ARM GPU
- [ ] **Phase 8：KUDA 跨路径适配与生态集成** `[待完成]`
  - 接入 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 跨硬件 CUDA 兼容后端，支持边缘与国产异构 GPU，并提供 C / Python / Go / GmSSL Engine 绑定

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
