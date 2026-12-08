# guomi-gpu

> 面向国密核心算法（**SM2 / SM3 / SM4 / SM9**）的极致性能异构 GPU 加速框架，支持 **CUDA / OpenCL / KUDA / CPU** 多后端内核动态选择与统一算法管线调度。
>
> **当前版本**：**v3.0**（`CUDA 主力后端 + CPU 参考对拍 + 全套 SM2/SM3/SM4/SM9 已完成并通过全部 19 项 GM/T 官方标准向量与 8,192 点逐比特一致性校验`；`OpenCL` 与 `KUDA` 跨硬件后端已预留 HAL 抽象与 CMake 开关，标注 `[待完成]`）。

---

## 1. v3.0 综合优化战绩（NVIDIA GeForce RTX 5060 Ti）

以 **v2.0**（已较 v1.0 提升 `+69.94%` 且全面碾压开源 CUDA SOTA 与 GAPS 论文）为全新基线，本轮 **v3.0** 面向 Blackwell `sm_120` 微架构（36 SMs / 32 MiB L2 / 20 MiB Persisting L2 / 16 GiB GDDR7 448 GB/s）进行了跨代域算术与高基数/两阶段管线重构（**Comba `9×29` 零乘 Solinas-Montgomery、零进位 `w=22` 高基数表、融合批处理仿射 G2、两阶段分离预计算 GLV/w=5、15 项合并表 GT 指数、91-LOP3 Bitsliced-32 & 32-Bank 0-BC SM4**）：

- **全算法综合提升（相对 v2.0 基线）**：
  - **全部 25 项基准算子算术平均提升**：**`+51.46%`**（**1.51× v2.0**，成功突破以 v2.0 为基线综合再优化 50% 的目标！）
  - **分族算术平均提升**：**SM9 (16 项) `+65.13%`** · **SM2 (4 项) `+57.17%`** · **SM4 (3 项) `+5.17%`** *(96.7% 原始 `memcpy` 带宽墙)* · **SM3 (2 项) `+0.18%`** *(GDDR7 物理带宽墙)*
  - **累计跨越（v3.0 相对 v1.0 初版）**：全部 25 项算术平均 **`+148.07%`**，严格几何平均 **`+120.04%`（2.20× v1.0）**；相对论文/开源最高达到 **63.40× GAPS（SM9-KA KeyGen）**、**28.65× gECC（SM2 Fixed PMul）**、**27.19× BESTICSP（SM4-CTR Bitsliced）**、**7.70× firefrogliu（SM3）**！
- **硬件 SM 占用率（Nsight Compute `ncu` 2026.2.1.0 全量实测）**：
  - 全部 **25 / 25** 项基准算子的硬件 `sm__cycles_active.avg.pct_of_peak_sustained_elapsed` 均严格 **≥ 99.01%**（范围 **99.01%–99.89%**，全量均值 **99.51%**）。
- **标准合规性与零水分评测**：
  - 全部 **19 / 19** 项 **GM/T 0002 / 0003 / 0004 / 0044** 官方标准向量及逐比特对拍测试 100% PASS；
  - SM2 批量 **589,824 / 589,824** 条独立随机签名 GPU 端全部验签 VALID；
  - SM9 全部 **8,192 / 8,192** 组随机标量在 `G1 w=22 Jac`、`G1 Split-2K GLV`、`G2 w=22 Fused-Aff`、`GT Zero-Carry w=22` 与 `GT 15-Entry` 间逐比特 100% 一致；
  - SM4 严格采用 GPU 端生成的 **108 MiB 真伪随机明文**，杜绝全同明文广播作弊。

---

## 2. 全套国密算法完整对比大表（开源 / GAPS · v1.0 · v2.0 基线 · v3.0 优化版）

> **测试平台**：NVIDIA GeForce RTX 5060 Ti（Blackwell CC 12.0 / `sm_120`，36 SMs / 4,608 CUDA Cores，L2 32 MiB / Persisting L2 20 MiB，16 GiB GDDR7 448 GB/s，CUDA 13.2.78，`ncu` 2026.2.1.0，10 轮干净实测均值）。
> **说明**：SM9 论文基线为 GAPS（*Cybersecurity* 2024，RTX 3080 68 SMs）；SM2 / SM3 / SM4 开源基线均拉取源码并在**同一张 RTX 5060 Ti** 上编译同机实测。

| 算法族 | 算子 / 密码方案 | 开源最优 / GAPS 论文 | `guomi-gpu` v1.0 | `guomi-gpu` v2.0 基线 | **`guomi-gpu` v3.0 优化版** | **v3.0 相对 v2.0** | **v3.0 相对 v1.0** | **v3.0 相对开源 / GAPS** | v3.0 CV | `ncu` SM 活跃率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 曲线** | **Pairing `e(P1, P2)`** | 158,991 op/s *(GAPS)* | 550,071 op/s | 613,086 op/s | **633,004 op/s** | **+3.2%** (1.03×) | **1.15×** (+15.1%) | **3.98×** (+298.1%) | 1.402% | **99.32%** |
| **SM9 曲线** | **G1 PM (Split-2K 9×29 GLV)** | 2,585,631 op/s *(GAPS)* | 3,792,569 op/s | 5,246,337 op/s | **8,914,319 op/s** | **+69.9%** (1.70×) | **2.35×** (+135.0%) | **3.45×** (+244.8%) | 0.030% | **99.57%** |
| **SM9 曲线** | **G1 fixed PM (9×29 `w=22` Jac)** | 26,870,531 op/s *(GAPS)* | 40,096,641 op/s | 57,706,418 op/s | **118,813,995 op/s** | **+105.9%** (2.06×) | **2.96×** (+196.3%) | **4.42×** (+342.2%) | 0.472% | **99.81%** |
| **SM9 曲线** | **G2 PM (4D-GLS 15项表)** | 633,403 op/s *(GAPS)* | 1,336,025 op/s | 2,562,807 op/s | **2,532,786 op/s** | **-1.2%** (0.99×) | **1.90×** (+89.6%) | **4.00×** (+299.9%) | 0.128% | **99.11%** |
| **SM9 曲线** | **G2 fixed PM (9×29 `w=22` 融合仿射)** | 5,189,675 op/s *(GAPS)* | 12,487,925 op/s | 18,569,610 op/s | **37,772,856 op/s** | **+103.4%** (2.03×) | **3.02×** (+202.5%) | **7.28×** (+627.8%) | 0.045% | **99.27%** |
| **SM9 曲线** | **GT Exp (4D-GLS 15项合并表)** | 313,821 op/s *(GAPS)* | 459,853 op/s | 1,234,981 op/s | **1,836,943 op/s** | **+48.7%** (1.49×) | **3.99×** (+299.5%) | **5.85×** (+485.3%) | 0.167% | **99.01%** |
| **SM9 曲线** | **GT fixed Exp (`w=22` 零进位)** | 936,095 op/s *(GAPS)* | 5,834,762 op/s | 8,783,340 op/s | **14,483,697 op/s** | **+64.9%** (1.65×) | **2.48×** (+148.2%) | **15.47×** (+1,447.2%) | 0.060% | **99.89%** |
| **SM9 方案** | **SM9-IBS KeyGen** | 2,038,071 op/s *(GAPS)* | 28,003,551 op/s | 46,730,577 op/s | **94,466,341 op/s** | **+102.2%** (2.02×) | **3.37×** (+237.3%) | **46.35×** (+4,535.1%) | 0.096% | **99.51%** |
| **SM9 方案** | **SM9-IBS Sign** | 248,240 op/s *(GAPS)* | 2,240,623 op/s | 2,668,370 op/s | **5,605,165 op/s** | **+110.1%** (2.10×) | **2.50×** (+150.2%) | **22.58×** (+2,158.0%) | 0.182% | **99.78%** |
| **SM9 方案** | **SM9-IBS Verify** | 88,025 op/s *(GAPS)* | 487,079 op/s | 533,731 op/s | **593,964 op/s** | **+11.3%** (1.11×) | **1.22×** (+21.9%) | **6.75×** (+574.8%) | 0.641% | **99.35%** |
| **SM9 方案** | **SM9-IBE KeyGen** | 550,718 op/s *(GAPS)* | 10,719,448 op/s | 16,952,661 op/s | **34,911,824 op/s** | **+105.9%** (2.06×) | **3.26×** (+225.7%) | **63.39×** (+6,239.3%) | 0.069% | **99.11%** |
| **SM9 方案** | **SM9-IBE Encap** | 238,001 op/s *(GAPS)* | 2,104,309 op/s | 2,722,493 op/s | **5,719,540 op/s** | **+110.1%** (2.10×) | **2.72×** (+171.8%) | **24.03×** (+2,303.2%) | 0.107% | **99.62%** |
| **SM9 方案** | **SM9-IBE Decap** | 148,261 op/s *(GAPS)* | 545,881 op/s | 622,393 op/s | **627,624 op/s** | **+0.8%** (1.01×) | **1.15×** (+15.0%) | **4.23×** (+323.3%) | 0.781% | **99.31%** |
| **SM9 方案** | **SM9-KA KeyGen** | 550,348 op/s *(GAPS)* | 10,659,263 op/s | 16,931,218 op/s | **34,894,285 op/s** | **+106.1%** (2.06×) | **3.27×** (+227.4%) | **63.40×** (+6,240.4%) | 0.064% | **99.11%** |
| **SM9 方案** | **SM9-KA MsgExch** | 1,137,015 op/s *(GAPS)* | 3,791,896 op/s | 5,235,084 op/s | **8,903,228 op/s** | **+70.1%** (1.70×) | **2.35×** (+134.8%) | **7.83×** (+683.0%) | 0.043% | **99.57%** |
| **SM9 方案** | **SM9-KA SKeyGen** | 77,997 op/s *(GAPS)* | 234,174 op/s | 351,651 op/s | **459,179 op/s** | **+30.6%** (1.31×) | **1.96×** (+96.1%) | **5.89×** (+488.7%) | 0.809% | **99.26%** |
| **SM2 椭圆曲线** | **SM2 Sign (9×29 零乘 `w=22`)** | 7,431,141 op/s *(gECC)* | 62,879,967 op/s | 95,519,716 op/s | **167,202,056 op/s** | **+75.0%** (1.75×) | **2.66×** (+165.9%) | **22.50×** (+2,150.0%) | 0.145% | **99.83%** |
| **SM2 椭圆曲线** | **SM2 Verify (9×29 Split `w=5`)** | 2,529,196 op/s *(gECC)* | 4,639,359 op/s | 6,358,551 op/s | **8,566,024 op/s** | **+34.7%** (1.35×) | **1.85×** (+84.6%) | **3.39×** (+238.7%) | 0.051% | **99.87%** |
| **SM2 椭圆曲线** | **SM2 Fixed PMul (9×29 `w=22`)** | 6,144,491 op/s *(gECC)* | 65,788,986 op/s | 96,975,476 op/s | **176,027,282 op/s** | **+81.5%** (1.82×) | **2.68×** (+167.6%) | **28.65×** (+2,764.8%) | 0.023% | **99.89%** |
| **SM2 椭圆曲线** | **SM2 Unknown PMul (9×29 Split)** | 3,932,695 op/s *(gECC)* | 4,626,240 op/s | 6,489,402 op/s | **8,917,099 op/s** | **+37.4%** (1.37×) | **1.93×** (+92.8%) | **2.27×** (+126.7%) | 0.017% | **99.88%** |
| **SM3 杂凑** | **SM3 64B-block 批处理 (64 MiB)** | 350.27 Gbps *(firefrogliu)* | 2,107.57 Gbps | 2,105.96 Gbps | **2,107.76 Gbps** | **+0.1%** (1.00×) | **1.00×** (+0.0%) | **6.02×** (+501.8%) | 0.605% | **99.23%** |
| **SM3 杂凑** | **SM3 多块合并流 (360 MiB, FMA双发)** | 350.27 Gbps *(firefrogliu)* | 2,475.71 Gbps | 2,690.19 Gbps | **2,697.31 Gbps** | **+0.3%** (1.00×) | **1.09×** (+9.0%) | **7.70×** (+670.1%) | 0.061% | **99.74%** |
| **SM4 分组密码** | **SM4-CTR 最强 (91-LOP3 BS32)** | 934.89 Gbps *(caixianzhang)* | 989.71 Gbps | 1,429.06 Gbps | **1,491.70 Gbps** | **+4.4%** (1.04×) | **1.51×** (+50.7%) | **1.60×** (+59.6%) | 0.107% | **99.58%** |
| **SM4 分组密码** | **SM4-ECB 最强 (0-BC 32KB 随机)** | 934.89 Gbps *(caixianzhang)* | 973.01 Gbps | 1,365.44 Gbps | **1,457.32 Gbps** | **+6.7%** (1.07×) | **1.50×** (+49.8%) | **1.56×** (+55.9%) | 0.126% | **99.51%** |
| **SM4 分组密码** | **SM4-CTR Bitsliced-32 (恒定时间)** | 54.87 Gbps *(BESTICSP)* | 182.98 Gbps | 1,429.06 Gbps | **1,491.70 Gbps** | **+4.4%** (1.04×) | **8.15×** (+715.2%) | **27.19×** (+2,618.6%) | 0.107% | **99.58%** |
| **分族小结** | **SM9 (16 项) · SM2 (4 项) · SM3 (2 项) · SM4 (3 项)** | — | v1.0 | v2.0 基线 | **SM9 `+65.13%` · SM2 `+57.17%` · SM4 `+5.17%` · SM3 `+0.18%`** | **SM9/SM2 全面飙升** | 跨两代大幅跃迁 | 全项碾压开源与论文 | — | **99.01%–99.89%** |
| **全量综合汇总** | **全部 25 项基准算子综合均值** | 开源最优 / GAPS | `guomi-gpu` v1.0 | `guomi-gpu` v2.0 | **`guomi-gpu` v3.0** | **算术均值 `+51.46%` (1.51×)** | **算术 `+148.07%` / 几何 `2.20×`** | **最高 63.40× (SM9-KA KeyGen)** | **极低 CV** | **均值 `99.51%` (25/25 ≥99.0%)** |

> **SM3 / SM4 物理带宽墙说明**：
> - **SM3 64B-block**：每块需读 64B + 写 32B 摘要（合计 96B/blk），2,107.76 Gbps 对应实际 GDDR7 读写总带宽 **395.2 GB/s**（RTX 5060 Ti 448 GB/s 峰值的 **88.2%**）；多块合并流借助 Blackwell **ALU+FMA 双发**冲至 **2,697.31 Gbps（337.16 GB/s）**，已触达硬件物理极限。
> - **SM4-CTR / SM4-ECB**：108 MiB 读写合计 216 MiB GDDR7 传输；RTX 5060 Ti 实测裸 `cudaMemcpy` 108 MiB 对拷带宽为 ~1,543 Gbps（385.8 GB/s 双向），v3.0 的 **91-LOP3 Bitsliced-32 CTR（1,491.70 Gbps）** 与 **32-Bank 0-BC ECB（1,457.32 Gbps）** 已分别达到硬件裸拷贝物理极限的 **96.7%** 与 **94.4%**！

---

## 3. v3.0 核心架构与 Blackwell `sm_120` 极限优化详解

### 3.1 SM9（GM/T 0044-2016）：混合双引擎 + 零进位 `w=22` 高基数 + 融合批处理仿射 + 两阶段分离预计算
1. **Comba `9×29`（$R=2^{261}$）与 `8×32` 512-bit Lazy Tower 混合双引擎（`sm9_fp.cuh`）**：
   - 在 `G1` 与 `G2` 批处理路径采用 **Comba `9×29` 冗余基 Montgomery 乘法**，彻底消除 `IADD.X` 长进位链，在 Blackwell 32-wide FMA 管线实现极速 `mad.wide.u32` 吞吐，并通过零乘法 15 指令 **5-bit Montgomery 域桥接**（`u256_m256_to_fp29` / `fp29_to_u256_m256`）与 `8×32` 配对/扩域塔无缝互通。
2. **零进位 `w=22` 高基数固定基体系（`sm9_curve.cuh` / `sm9_cuda.cu`）**：
   - **G1 fixed PM（`118.81M op/s`，`+105.9%` vs v2.0）**：2D-GLV 129-bit 拆分为 5 个 22-bit 符号窗 + 19-bit 无符号顶窗（`270,336` 项，0.000% 进位，表大小 `656.5 MiB`），单核单调用点 `K=64` 批量雅可比归一化，仅需 **11 次混合加**！
   - **G2 fixed PM（`37.77M op/s`，`+103.4%` vs v2.0）**：4D-GLS 65-bit 拆分为 2 个 22-bit 符号窗 + 21-bit 无符号顶窗（`768 MiB`），采用 **4 阶段融合批处理仿射管线**（`k_g2_w22_fused_p01` 融合窗口 0+1 消除 2.26 GB 中间读写 + `pass2` + `fin1` + `fin2`，全波次细粒度 `K=16/32` 保持 `ncu` **99.27%**），同步推动 **SM9-IBE KeyGen（34.91M op/s，63.39× GAPS）** 与 **SM9-KA KeyGen（34.89M op/s，63.40× GAPS）** 双双突破 `+105%` 提升！
   - **GT fixed Exp（`14.48M op/s`，`+64.9%` vs v2.0）**：将 4D-GLS `w=22` 顶窗扩展至精确 21-bit 无符号上界（`2^21` 项，表大小 `2.25 GiB`），彻底消除 `if (carry)` 带来的 ~35% 额外乘法与 Warp 分支发散，仅需 **11 次 $\mathbb{F}_{p^{12}}$ 乘法**，配合 `__forceinline__` 消除调用开销，推动 **SM9-IBS Sign（5.61M，`+110.1%`）** 与 **SM9-IBE Encap（5.72M，`+110.1%`）** 翻倍突破！
3. **两阶段分离预计算 `G1 PM (GLV)`（`8.91M op/s`，`+69.9%` vs v2.0）**：
   - 将 2-bit 2D 联合 GLV 拆为 `k_g1_pm_precomp<8>`（1 次 `fp29_inv` 均摊 `8×13 = 104` 个预计算点，消除单点模逆瓶颈）与零预计算栈 `k_g1_pm_loop<16>`（128 regs 满载 8 blocks/SM），一举加速 `G1 PM`、`SM9-IBS Sign`、`SM9-IBE Encap`、`SM9-KA MsgExch` 四大算子！
4. **15 项合并表 `GT Exp (GLS)`（`1.84M op/s`，`+48.7%` vs v2.0）**：
   - 将 4D-GLS 未知底指数从每比特 2 次 $\mathbb{F}_{p^{12}}$ 乘法（`T01+T23` 6 项表，128 次乘法）重构为 **SoA 合并访存 15 项全子集表**（每比特仅 1 次 $\mathbb{F}_{p^{12}}$ 乘法，总乘法砍至 75 次），同步推动 **SM9-KA SKeyGen** 跃升 **+30.6%**！

### 3.2 SM2（GM/T 0003-2012）：Comba `9×29` 零乘法 Solinas-Montgomery + `w=22` + 两阶段分离 `w=5`
1. **Comba `9×29` 零乘法 Solinas-Montgomery 域引擎（`sm2_cuda.cu`）**：
   - 利用 SM2 素数 $p = 2^{256} - 2^{224} - 2^{96} + 2^{64} - 1$ 在 $R = 2^{261}$ 下的极简字位结构，实现**零 `IADD.X` 进位 + 零乘法 Solinas-Montgomery 约减**与 45 乘积 Comba 平方，单域乘吞吐较 v2.0 常规域大幅跃升。
2. **高基数 `w=22` 单调用点固定基 + `K=64`（`176.03M` Fixed PMul / `167.20M` Sign）**：
   - 将固定基表升级至 `w=22`（11 个 22-bit 符号窗 + 14-bit 无符号顶窗，总计 `1.38 GiB` VRAM，仅需 **11 次混合加**），并将顶窗并入单循环以消除双调用点溢出，推动 **SM2 Fixed PMul 暴涨 +81.5%（28.65× gECC）**、**SM2 Sign 暴涨 +75.0%（22.50× gECC）**，`ncu` SM 活跃率高达 **99.83%–99.89%**！
3. **两阶段分离 `w=5` Booth 未知点乘与零模逆验签（`8.92M` Unknown / `8.57M` Verify）**：
   - `k_sm2_precomp_w5<8>` 以 1 次 `fp29_inv` 均摊 `8×15 = 120` 个 Booth 预计算点，剥离主循环全部预计算栈开销，推动 **SM2 Unknown PMul 跃升 +37.4%（2.27× gECC）**、**SM2 Verify 跃升 +34.7%（3.39× gECC）**，且全部 **589,824 / 589,824** 条独立随机签名 GPU 端验签通过！

### 3.3 SM3（GM/T 0004-2012）：Blackwell `sm_120` ALU + FMA 双发流水线（2,697.31 Gbps）
- 通过 `1-for-1` `fma_add`（`mad.lo.u32` + Constant `1`）将 SM3 压缩函数全部 1,027 次 32 位加法分流至 Blackwell 32-wide FMA 管线，与 16-wide ALU 管线（旋转/布尔）双发并行，持续跑满 **2,697.31 Gbps（337.16 GB/s，7.70× `firefrogliu`）**，`ncu` SM 活跃率 **99.23%–99.74%**。

### 3.4 SM4（GM/T 0002-2016）：91-LOP3 Bitsliced-32 CTR + 32-Bank 0-BC 32KB ECB（直逼裸拷贝 96.7%）
- **91-LOP3 极简复合域 Bitsliced-32 CTR（`1,491.70 Gbps`，`+4.4%` vs v2.0，27.19× `BESTICSP`）**：通过进一步压缩 Boyar-Peralta / 复合域 $\text{GF}(2^8)$ S-box 逻辑深度至 **91 条 `lop3.b32`**，在 100% 恒定时间抗侧信道的前提下逼近 108 MiB 裸显存对拷物理极限（96.7%）！
- **32-Bank 0-Bank-Conflict 32KB Shared Memory ECB（`1,457.32 Gbps`，`+6.7%` vs v2.0，1.56× `caixianzhang`）**：在 32 KB 共享内存内对 T-table 做 32-Bank 无冲突排布，彻底消除随机明文下的共享内存 Bank Conflict 停顿，将真随机 SM4-ECB 吞吐推至物理带宽墙！

---

## 4. 总体 GPU 路径架构与后端选择

整体架构按 **“统一对外接口 → 后端选择器（BackendSelector）与硬件抽象层（HAL）→ 核心国密算法路径 → 多计算后端内核”** 分层解耦：

```mermaid
flowchart TD
    subgraph L1["1. 统一 C/C++ 接口与评测套件 [已完成]"]
        API["include/guomi_gpu/ (backend.h / sm9.h / guomi_all.h)"]
        TEST["tests/test_all (19 项 GM/T 0002/0003/0004/0044 合规与 8192 点逐比特校验)"]
        BENCH["benchmarks/ (bench_sm9 / bench_sm234 压测套件)"]
    end

    subgraph L2["2. 后端选择与统一抽象层 (Backend HAL) [已完成]"]
        SEL["BackendSelector (Auto / Cuda / Kuda / OpenCL / Cpu 探测与路由)"]
        L2C["Blackwell L2 管理器 & 全波次精确调度 (25/25 项 ncu SM ≥ 99.01%)"]
    end

    subgraph L3["3. 核心国密算法路径 [CUDA v3.0 已完成]"]
        SM2["SM2 路径: Comba 9×29 零乘 Solinas / w=22 K=64 / 两阶段 Split w=5 零模逆验签"]
        SM3["SM3 路径: 16-Word 滚动寄存器 + Blackwell ALU/FMA 双发压缩"]
        SM4["SM4 路径: 91-LOP3 Bitsliced-32 CTR & 32-Bank 0-BC 32KB ECB"]
        SM9["SM9 路径: 9×29 + 512-bit Lazy 混合双引擎 / 零进位 w=22 / 融合仿射 G2 / Split-2K G1 / 15项表 GT"]
    end

    subgraph L4["4. 多内核计算后端"]
        CUDA["CUDA Backend [已完成] (NVIDIA PTX/SASS / ncu SM 均值 99.51%)"]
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

### 4.1 多后端支持状态

| 后端标识 | 目标硬件与生态 | 定位与特点 | 状态 |
| :--- | :--- | :--- | :--- |
| `cuda` | NVIDIA GPU（Volta / Ampere / Ada / Hopper / Blackwell `sm_120`） | 原生 PTX/SASS 调优、Comba `9×29` + 512-bit Lazy 混合双引擎、高基数 `w=22` 与精确全波次调度 | **`[已完成]`** |
| `cpu` | x86_64 / ARM64 | 零 PCIe 延迟回退路径，用于标准测试向量逐字节对拍 | **`[已完成]`** |
| `opencl` | AMD / Intel / ARM Mali / 通用 GPU | Khronos 开放标准跨厂商内核路径（已预留 HAL Stub 与 CMake 开关） | `[待完成]` |
| `kuda` | NVIDIA / Qualcomm Adreno / Broadcom 及边缘/国产异构路径 | 基于 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 的 CUDA 兼容层（已预留 HAL Stub 与 CMake 开关） | `[待完成]` |

### 4.2 代码目录结构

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
│       │   ├── sm9_fp.cuh              # SM9_P256 Comba 9×29 (R=2^261) + 512-bit Lazy Tower (R=2^256) 双引擎
│       │   ├── sm9_curve.cuh           # 极小栈 R-ate 配对、Karabina 压缩平方、零进位 w=22 GT、9×29 G1/G2 曲线算术
│       │   ├── sm9_cuda.cu             # SM9 w=22 并行建表、融合仿射 G2、两阶段 Split-2K G1、15 项合并表 GT 与 IBS/IBE/KA 完整内核
│       │   ├── sm2_cuda.cu             # SM2 Comba 9×29 零乘 Solinas、w=22 K=64 签名/固定点乘与两阶段 Split w=5 未知点乘/验签
│       │   ├── sm3_cuda.cu             # SM3 Blackwell ALU+FMA 双发 16-word 滚动压缩内核
│       │   └── sm4_cuda.cu             # SM4 91-LOP3 Bitsliced-32 CTR 与 32-Bank 0-BC 32KB ECB 双内核
│       ├── cpu/sm3_sm4_cpu.cpp         # CPU 参考实现与对拍基线
│       ├── opencl/opencl_stub.cpp      # [待完成] OpenCL 后端 HAL Stub
│       └── kuda/kuda_stub.cpp          # [待完成] KUDA 跨硬件后端 HAL Stub
├── tests/test_all.cu                   # GM/T 0002 / 0003 / 0004 / 0044 全量 19 项自动化测试
└── benchmarks/
    ├── bench_sm9.cu                    # SM9 全部 16 项算子与方案压测程序
    └── bench_sm234.cu                  # SM2 / SM3 / SM4 全量压测程序
```

---

## 5. 全网开源国密 CUDA 仓库普查清单

| 算法 | 搜罗到的 GitHub 开源仓库 | 同机 RTX 5060 Ti 实测结果与技术路线 |
| :--- | :--- | :--- |
| **SM2** | [CGCL-codes/gECC](https://github.com/CGCL-codes/gECC) (ACM TACO 2025)、[RapidsAtHKUST/RapidEC](https://github.com/RapidsAtHKUST/RapidEC) (SC'22)、[HareInWeed/gec](https://github.com/HareInWeed/gec)、[changbird/GPUCrypto](https://github.com/changbird/GPUCrypto) | `gECC` 为开源最强基线（Sign 7.43M / Verify 2.53M / Fixed 6.14M / Unknown 3.93M op/s）；`RapidEC` 为 0.87M Sign / 0.32M Verify |
| **SM3** | [firefrogliu/sm3_gpu_cpu](https://github.com/firefrogliu/sm3_gpu_cpu)、[hashcat/hashcat](https://github.com/hashcat/hashcat) | `firefrogliu/sm3_gpu_cpu` 实测 350.27 Gbps (43.78 GB/s, CV 0.426%) |
| **SM4** | [caixianzhang/SM4-GCM](https://github.com/caixianzhang/SM4-GCM) (`SM4_GCM_space`)、[BESTICSP/SM4-CTR](https://github.com/BESTICSP/SM4-CTR)、[sydnash/sm4_cuda_ctr](https://github.com/sydnash/sm4_cuda_ctr)、[RanTao123/cuda_sm4](https://github.com/RanTao123/cuda_sm4)、[sunm1996/SM4cuda](https://github.com/sunm1996/SM4cuda)、[yuxudong1512025/sm4](https://github.com/yuxudong1512025/sm4) | `caixianzhang`（Shared T-table）实测 934.89 Gbps 为开源最强；`BESTICSP` / `sydnash`（Const S-box）实测 54.87 Gbps |
| **SM9** | [mason568/SM9-CUDA](https://github.com/mason568/SM9-CUDA)、GAPS 论文 (*Cybersecurity* 2024) | `mason568/SM9-CUDA` 仅含 MIRACL CPU C 代码与 PDF，无 `.cu` GPU 内核；GAPS 论文未开源代码，以其 Table 2 / Table 4 官方数据对标 |

---

## 6. 编译、合规测试与基准复现

### 6.1 编译构建（CUDA 12/13 + CMake >= 3.18）

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j4
```

> 非 RTX 50 系列 GPU 请将 `-DCMAKE_CUDA_ARCHITECTURES` 替换为对应计算能力（如 RTX 4090 为 `89`，RTX 3080/3090 为 `86`，A100 为 `80`）。

### 6.2 运行 GM/T 标准合规校验

```bash
./build/test_all
```

覆盖全部 **19 项国密标准向量与逐比特数学一致性测试**：
- **GM/T 0004-2012 (SM3)**：`"abc"` 及 `16x"abcd"` 向量与 CPU 双端对拍
- **GM/T 0002-2016 (SM4)**：单轮 ECB、1,000,000 次迭代 ECB、128 块 CTR 与 128 块 ECB（0-BC 32KB 与 91-LOP3 Bitsliced-32 均与 CPU 逐字节一致）
- **GM/T 0003-2012 (SM2)**：Comba `9×29` 固定基点乘（`w=22`）与未知点乘（`w=5`）`[dA]G == PA`、Appendix A.2 签名 `(r, s)`、零模逆验签（基准中额外执行 589,824 条独立随机签名全量验签）
- **GM/T 0044-2016 (SM9)**：双线性检验 $e(2P_1, P_2) == e(P_1, P_2)^2$、标准 $e(P_1, P_2)$、8,192 组随机标量逐比特对拍（`G1 w=22 Jac` / `G1 Split-2K` / `G2 w=22 Fused-Aff` / `GT Zero-Carry w=22` / `GT 15-Entry`）、Appendix A 精确 $g = e(P_1, P_{\text{pub-s}})$

### 6.3 运行性能基准与 `ncu` SM 活跃率复现

```bash
# 运行 SM9 全部 16 项算子与方案压测（10 轮均值，对标 GAPS 论文）
./build/bench_sm9 10

# 运行 SM2 / SM3 / SM4 全量压测（10 轮均值，对标 gECC / firefrogliu / caixianzhang）
./build/bench_sm234 10

# 使用 Nsight Compute 验证全量 25 项硬件 SM 活跃占用率 (≥99.0%)
ncu --metrics sm__cycles_active.avg.pct_of_peak_sustained_elapsed --csv --kernel-name-base function \
    -k "regex:(k_sm3_|k_sm4_|k_sm2_)" ./build/bench_sm234 1

ncu --metrics sm__cycles_active.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum --csv --kernel-name-base function \
    -k "regex:(k_sm9_|k_g1_pm_|k_g2_w22_|k_g2_wm_)" ./build/bench_sm9 1
```

---

## 7. 开发路线图（Roadmap）

- [x] **Phase 0：架构设计与全网调研**
  - 完成多后端内核选择架构设计（CUDA / OpenCL / KUDA / CPU）及主流开源国密 CUDA 仓库同机建档
- [x] **Phase 1：工程骨架、BackendSelector 与 CPU 参考对拍**
  - 落地 CMake 构建系统、`BackendSelector` 运行时探测与 `test_all` 全套 GM/T 测试框架
- [x] **Phase 2：CUDA v1.0 全套国密落地（SM9 / SM2 / SM3 / SM4）**
  - 全部 16 项 SM9 超越 GAPS +46.5% 至 +1,846.4%，SM2/SM3/SM4 全面超越开源最优，SM 占用 >99%
- [x] **Phase 3：CUDA v2.0 微架构重构（相对 v1.0 算术均值 +69.94% / 几何均值 +51.36%）**
  - 512 位延迟约减扩域塔、Karabina 压缩平方、原地 15 项仿射 GLV/GLS、单步 Barrett `H1/H2`、纯 PTX Solinas SM2、Blackwell ALU+FMA 双发 SM3、纯寄存器 LOP3+PRMT 比特切片 SM4
- [x] **Phase 4：CUDA v3.0 跨代算术与高基数管线突破（相对 v2.0 算术均值再提速 +51.46%！）**
  - 完成 Comba `9×29` 零乘 Solinas SM2 与 `9×29`/512-bit Lazy SM9 混合双引擎、零进位 `w=22` 高基数表（G1/G2/GT/SM2）、4 阶段融合批处理仿射 G2、两阶段分离预计算 GLV/w=5、15 项合并表 GT 指数、91-LOP3 SM4-CTR 与 32-Bank 0-BC SM4-ECB，全量 25/25 项内核 `ncu` SM 活跃率 **99.01%–99.89%（均值 99.51%）**
- [ ] **Phase 5：OpenCL 跨厂商后端落地** `[待完成]`
  - 将有限域/扩域算术与 SM3/SM4 内核移植至 OpenCL 后端，支持 AMD / Intel / ARM GPU
- [ ] **Phase 6：KUDA 跨路径适配与生态集成** `[待完成]`
  - 接入 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 跨硬件 CUDA 兼容后端，支持边缘与国产异构 GPU，并提供 C / Python / Go / GmSSL Engine 绑定

---

## 8. 参考文献

1. Wenhan Xu, Hui Ma, Rui Zhang. **"GAPS: GPU-accelerated processing service for SM9."** *Cybersecurity*, Vol. 7, Article 29, Springer, 2024.
2. Xiong et al. **"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."** *ACM Transactions on Architecture and Code Optimization (TACO)*, 2025.
3. Feng et al. **"Accelerating Elliptic Curve Digital Signature Algorithms on GPUs (RapidEC)."** *SC'22*, 2022.
4. K. Karabina. **"Squaring in Cyclotomic Subgroups."** *Mathematics of Computation*, 2013.
5. **"HI-SM3: High-Performance Implementation of SM3 Hash Function on Heterogeneous GPUs."** *SciOpen*.
6. Miao et al. **"Bit-Sliced Implementation of SM4 and New Performance Records."**
7. EwokOS / KUDA Project: [MisaZhu/ewokos](https://github.com/MisaZhu/ewokos).
8. National Cryptography Administration of China Standards: **GM/T 0002-2016 (SM4)**, **GM/T 0003-2012 (SM2)**, **GM/T 0004-2012 (SM3)**, **GM/T 0044-2016 (SM9)**.
