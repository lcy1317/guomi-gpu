# guomi-gpu

> 面向国密核心算法（**SM2 / SM3 / SM4 / SM9**）的极致性能异构 GPU 加速框架，支持 **CUDA / OpenCL / KUDA / CPU** 多后端内核动态选择、统一算法管线调度与面向应用集成的 GB/T 标准主机端 C++ GPU API。
>
> **当前版本**：**v9.3**（`CUDA 主力后端 + CPU 参考对拍 + 全套 SM2/SM3/SM4/SM9 已完成；通过全部 35 项独立 GM/T 标准向量、密码学边界反例与公开 API 校验，以及 bench_all [SM2 / SM3 / SM4 / SM9-IBS / SM9-IBE KEM / SM9-KA MsgExch & 双边 SKeyGen / Full H1+P/QB] 与 bench_e2e 全算子独立去重输入与实输出/篡改校验；保留 20/20 项 GmSSL 3.x 双向跨库互操作套件；本机 RTX 5060 Ti 10 轮静置复测严格未放宽理论 UB 达 96.27% [25 项] / 96.14% [24 项去重]，且 Tier-3 SM2 E2E 飙升 8.4×–12.7×、SM3 完整消息填充飙升 +35.8%、SM9 0 MB 表 E2E 飙升 +40%–55%`；`OpenCL` 与 `KUDA` 跨硬件后端已预留 HAL 抽象与 CMake 开关，标注 `[待完成]`；开源协议：**MIT License**）。

---

## 1. v9.3 安全审计加固、综合优化战绩与标准互操作里程碑（RTX 5060 Ti）

以 **v8.0**（25 项均值 `95.25%` of `UB` / 24 项去重 `95.09%`）为基线，**v9.3** 在**严格沿用 v6.0 / v7.0 / v8.0 同一把未放宽理论 `UB` 尺子**、完成**全仓库密码学安全性/正确性/基准严谨性深度审计修复**、并将 **SM9 全部协议路径保持 100% GB/T 38635.2 全量 384 字节标准合规**的前提下，本机 **RTX 5060 Ti (`sm_120`)** v9.3 10 轮静置实测达成 **`96.27%` (25 项) / `96.14%` (24 项去重)**（相对 v8.0 算术平均 `+1.31%` / 几何平均 `+1.24%` [24 项去重]），同时将应用层 **Tier-2 完整消息 SM3** 与 **Tier-3 端到端 SM2/SM9 公开 API** 推升至全新量级：

> **v9.3 全仓库安全审计修复与 Tier-2/3 性能优化总览**：
> 1. **密码学安全性与算术边界全面加固（消除全部审计 P0/P1 隐患）**：
>    - **SM2 / SM9 `divsteps2` 精确模逆**：将原迭代上限不足的 `divsteps-30` 升级为 Wuille-Maxwell `divsteps2`（744 步覆盖全 256-bit 域，零反例），并新增常量时间 `fp_inv_ct` / `fn_inv_ct`（含 >600 步反例单元测试）；
>    - **SM2 零模逆验签伪造防护与严格编码**：补全零模逆验签 `e mod n` 规约与 `x_exp < p - n` 伪造边界防护；公开 API 改用无偏 OS CSPRNG 拒绝采样、强制私钥 `1 <= d <= n - 2` 合法性校验、严格 ITU-T X.690 DER 解码器与 RAII `CudaBuffer(secret=true)` 显存清零；
>    - **SM9 精确 Frobenius $G_2$ 子群校验与边界完整性**：公开 API `g2_from_bytes129_checked` 引入经代数证明零假阳性的 Frobenius 子群检 $[2t](Q+\psi^2(Q))+Q+\psi^3(Q)=\mathcal{O}$（拒绝非 $G_2$ 扭曲子群点如 13 阶点 `T13`）；补全所有 XYZZ 点加器 `H == 0` 倍点/无穷远分支、Karabina `k_exp_t_p2` `det == 0` 精确 40 次回退、`t1 == 0` KeyGen 拒绝与主私钥 `1 <= ks, ke < N` 范围校验；
>    - **SM4 线程安全与 128 位计数防回绕**：公开 API 改为按值传参 `Sm4Rk`（彻底消除全局 `__constant__` 数据竞争），修复 `CTR128` 128 位溢出拦截边界并补全多卡 `active_cuda_device()` 管理。
> 2. **基准测试严谨性升级与跨文件口径统一**：
>    - **修复 `bench_e2e` 私钥 `& 0x7F` 128 周期缺陷**：全面改用 SplitMix64 全范围独立生成并强制运行时去重断言（**SM2 `4,096/4,096` 独立私钥/ID/消息**、**SM9 `1,024/1,024` 独立 ID/消息/随机数**），升级为 10 轮稳态均值 + `CV%`，诚实标注复用同一 API 的后续行首调为 `(warm)`，补齐 `--cold sm4_ecb` 并为全部 7 项冷启动增加计时后真实校验；
>    - **消除 Tier-1 基准失真并补全 Tier-2 Full-from-ID 透明行**：SM3 消除常量字节输入（改用 SplitMix64 随机填充 + CPU 对拍）；SM2 升级为 `1,179,648` 组独立密钥对 + 全范围标量 + `Fixed==Unknown PMul` 对拍；SM9 全面改用 SplitMix64 全范围标量、非退化 Pairing 配对、独立非重叠 `GT fixed Exp` 输出缓冲与 `100%` 批输出/篡改校验；Tier-2 拆分保留预解析点行（`cached P_ver/Q_B`）并**新增 3 项计时内从零计算 `H1 + 点` 的 `Full H1+P/QB` 完整行**；
>    - **修正 11-GPU 矩阵 CSV 与前端看板**：新增 `guomi_version` 列区分 `RTX 5060 Ti (v9.3)` 与其余 10 卡 `(v9.0)`，将原 v9.0 脚本误复制 CTR 的 10 条 `SM4-ECB (0-BC)` 异常行诚实置为 `N/A`，并修复看板单 SM GAPS 68-SM 归一化、跨口径排序隔离与 27 列 CSV 完整导出等 6 项问题。
> 3. **Tier-2 / Tier-3 端到端极速优化（0 MB 常驻预计算表）**：
>    - **SM2 公开 API 飙升 8.4×–12.7×**：引入 8-bit Lim-Lee 固定基梳表（[`sm2_g_comb.cuh`](src/backends/cuda/sm2/sm2_g_comb.cuh)）、GPU 批量 `ZA+SM3` 与零模逆验签，Tier-3 **SM2 原文签名 E2E** 达 **`6,767,352 op/s`**（`0.61 ms`），**验签 E2E** 达 **`4,329,040 op/s`**（`0.95 ms`）；
>    - **SM3 完整消息填充批处理飙升 +35.8%**：对齐 `uint32_t`/`uint4` 访存 + `__stcs` 流式写回，Tier-2 `1024B × 256K` 达 **`1,045.61 Gbps`**（`127.64 MH/s`），Tier-3 E2E 达 **`109.19 Gbps`**；
>    - **SM9 0 MB 表公开 API 飙升 +40%–55%**：L2 瞬时轻量表 + `gt_exp_gls` + `blockDim=32`，在含精确 $G_2$ Frobenius 子群检的前提下，**SM9-IBS Sign / Verify** 达 **`100,229 / 58,739 op/s`**，**IBE Encap** 达 **`95,439 op/s`**，**KA SKeyGen** 达 **`49,732–49,969 op/s`**；
>    - **SM9 Tier-1 ILP=2 双链蒙哥马利约减**：引入 `fp_mont_red_u544_8q_x2` 后，`Pairing` (`1.264M`)、`G1 PM` (`12.11M`)、`G2 PM` (`5.22M`, `99.58%` UB)、`GT fixed Exp` (`31.78M`, `97.62%` UB)、`IBS Sign` (`8.71M`)、`IBE Decap` (`1.261M`)、`KA SKeyGen` (`859.9k`) 均刷新历史最高值。

- **第一性原理理论上限（`UB`）达成度（RTX 5060 Ti `sm_120`，v9.3 10 轮静置复测，零放宽）**：
  - **25 项完整对照表均值**：**`96.27%` of `UB`**（范围 **`86.46% – 114.46%`**；**11 / 25 项 ≥ 95% UB**、**23 / 25 项 ≥ 90% UB**、**全部 25 / 25 项 ≥ 86.46% UB**；相对 v8.0 算术平均 **`+1.26%`** / 几何平均 **`+1.19%`**）；
  - **24 项去重独立算子均值**（对重复对比两个基线的 `SM4-CTR BS32` 去重后）：**`96.14%` of `UB`**（**10 / 24 项 ≥ 95% UB**、**22 / 24 项 ≥ 90% UB**、**24 / 24 项 ≥ 86.46% UB**；相对 v8.0 算术平均 **`+1.31%`** / 几何平均 **`+1.24%`**）；
  - **说明**：v9.3 中 `G1/G2 fixed PM` 与 `KeyGen` 因新增精确 XYZZ `H == 0` 边界防护、常量时间 `fn_inv_ct` 与全范围 SplitMix64 随机标量而有约 `2%–4%` 安全开销，`SM3 64B` 因改用随机输入消除常量压缩而有 `1.2%` 真实回归；其余全部重算力核心原语与完整协议均创历史新高。
  - **分族 `UB` 达成度**：
    - **SM9 (16 项)**：均值 **`97.01%` of UB**（`G2 fixed PM` **`114.46%`**，`KA/IBE KeyGen` **`114.02% / 113.81%`**，`G2 PM` **`99.58%`**，`GT fixed Exp` **`97.62%`**，`G1 PM` **`95.79%`**，`KA MsgExch (cached)` **`95.65%`**，`IBS Sign` **`93.51%`**，`IBS KeyGen` **`93.10%`**，`IBE Encap (cached)` **`93.10%`**，`Pairing` **`91.78%`**，`IBE Decap` **`91.58%`**，`G1 fixed PM` **`91.57%`**，`IBS Verify (cached)` **`91.00%`**，`KA SKeyGen` **`89.19%`**，`GT Exp` **`86.46%`**）；
    - **SM4 (2 项去重 / 3 项对照)**：去重均值 **`97.45%` of UB** / 3 项对照均值 **`98.03%` of UB**（`SM4-CTR BS32` **`99.18%`**，`SM4-ECB 0-BC` **`95.72%`**）；
    - **SM2 (4 项)**：均值 **`94.05%` of UB**（`Unknown PMul` **`95.06%`**、`Verify` **`94.32%`**、`Sign` **`93.93%`**、`Fixed PMul` **`92.87%`**）；
    - **SM3 (2 项压缩内核)**：均值 **`92.09%` of UB**（`64B-block` **`93.61%`**、`Multi-Block SoA-uint4` **`90.56%`** / 硬件 Compute SOL **`95.8%`**；另独立提供**完整消息含填充 SM3 1024B 批处理 = `1,045.61 Gbps` / `127.64 MH/s`**）；
- **硬件 SM 占用率（Nsight Compute `ncu` 2026.2.1.0 `--clock-control none` 实测）**：
  - 全部核心计算内核实测 `sm__cycles_active.avg.pct_of_peak_sustained_elapsed` 均 **≥ 99.1%**（`SM3 64B 99.25%`、`SM3 Multi 99.75%`、`SM4-CTR 99.62%`、`SM4-ECB 99.56%`、`SM2 Sign 99.50%`、`SM2 Fixed 99.27%`、`SM2 Verify 99.74%`、`SM2 Unk 99.88%`、`SM9 KeyGen 99.65%`、`SM9 G1 fixed 99.42%`、`SM9 G2 fixed 99.93%`、`SM9 GT fixed 99.50%`、`SM9 GT Exp 99.80%`）。

---

## 2. 第一性原理 CUDA 计算量理论 Upper Bound（`UB`）建模与标定

### 2.1 RTX 5060 Ti (`sm_120`, 36 SMs) 底层硬件执行管线微基准标定

通过独立微基准内核（纯寄存器依赖拆散循环 + 零计算流式访存内核）并结合 `ncu` 硬件计数器，标定出 RTX 5060 Ti 在满载稳态 P0 Boost 频率（`f ≈ 2.76 GHz`）下的真实物理管线天花板：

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
  - **Pairing `e(P1, P2)`**：`14,799 M-eq` → **`UB = 1,377,120 op/s`**（v9.3 达成 **`91.78%`**）。
  - **G1 PM (`1,612 M-eq`) / G1 fixed PM (`101.7 M-eq`) / G2 PM (`3,888 M-eq`) / G2 fixed PM (`379.3 M-eq`, 原 `w=22` 基准尺子) / GT Exp (`5,763 M-eq`) / GT fixed Exp (`626 M-eq`)**：均沿用 v6.0/v7.0/v8.0 同一物理标定尺子。
- **SM2 算子（以标定 `SM2 FpM-eq = 32.50 Gmul/s` 计）**：
  - **SM2 Verify (`2,893 M2-eq`) / Unknown PMul (`2,762 M2-eq`)** → **`UB = 11.23M / 11.77M op/s`**（v9.3 达成 **`94.32% / 95.06%`**）。
  - **SM2 Sign / Fixed PMul** → **`UB = 264.1M / 271.2M op/s`**（v9.3 达成 **`93.93% / 92.87%`**）。
- **SM3 / SM4 算子**：
  - **SM3**：单 64B 块严格 SASS 零冗余指令数给出最严计算上界 **`3,028.7 Gbps`**（物理 ALU 天花板 `2,816.5 Gbps`）；64B 独立块 `96B/blk` 带宽上界 **`2,269.7 Gbps`** → v9.3 分别达成 **`90.56%`（Compute SOL `95.8%`）** 与 **`93.61%`**。
  - **SM4**：`91-LOP3` BS32 计算上界 **`1,507.3 Gbps`**（`SM4-CTR BS32` v9.3 达成 **`99.18%`**）；双向读写 `32B/blk` 带宽上界 **`1,527.8 Gbps`**（`SM4-ECB 0-BC` v9.3 达成 **`95.72%`**）。

---

## 3. 三层性能评测体系与完整对比大表（RTX 5060 Ti，v9.3）

为清晰区分**底层 GPU 内核吞吐**、**显存内完整标准计算**与**应用层端到端主机调用**，本项目严格分三层报告性能：

1. **Tier 1（GPU 驻留 CUDA Event 内核计时，`./build/bench_all --runs 10`）**：随机独立输入数据与预计算表已驻留显存，纯 GPU 计算与显存访存吞吐（下表 3.1）。
2. **Tier 2（GPU 驻留完整标准计算，`bench_all` 内嵌标准路径）**：在显存内完成完整标准流程（SM3 含 `0x80` 与 64 位位长填充的完整消息批处理；SM9 含完整 `H1`/`H2(0x02||M||w_384B)`/IBE KEM `KDF(C||w_384B||ID_B)`/KA 独立 $Q_B$ 点 `MsgExch` 与双边 `KDF(ID_A||ID_B||R_A||R_B||g1||g2||g3)`，且透明区分**缓存对端公钥点 `cached P_ver/Q_B`** 与**计时内从零计算 `Full H1+P/QB`** 两种口径，跑分后全量验签/逐点/密钥对拍）。
3. **Tier 3（主机到主机端到端，`./build/bench_e2e --runs 10` 与 `./build/bench_e2e --cold <op>`）**：从主机输入起计至主机拿到可用标准输出与逐条状态，包含参数准备、OS CSPRNG 随机数、H2D/D2H PCIe 传输、同步与标准编码；**严格区分“全新进程真冷启动（0 预热）”、“进程内首调（0 预热）”与“10 轮稳态均值与 CV%（0 MB 常驻预计算表）”**（下表 3.2）。

> **关于论文与开源基线对比范围的明确声明**：
> - **GAPS 论文 (*Cybersecurity* 2024, RTX 3080 68 SMs)**：其 Table 1 报告底层曲线/配对原语吞吐（Pairing 统一取 **`159,944 op/s`**，与代码、CSV 及看板完全一致），而 Table 2 完整协议方案将主机资源分配与 PCIe 内存传输计入请求时延。因此下表及 CSV/看板**仅对 SM9 底层原语标注同口径内核比值**，对 **SM9 完整协议方案**不混算跨口径加速倍数（端到端含 PCIe 实测请参见表 3.2 `bench_e2e`）。
> - **SM4 均值去重声明**：下表中 `SM4-CTR BS32` 在 25 行对照表中出现两次仅用于分别对照两个开源基线（`caixianzhang` 与 `BESTICSP`）；计算独立算子总体均值时已去重（同时报告 **25 行均值 `96.27%`** 与 **24 项去重独立算子均值 `96.14%`**）。
> - **SM2 预计算与计时边界**：Tier-1 SM2 Sign 测摘要 `e`、标量 `k` 与 `1,179,648` 组独立私钥参数到原始 `(r, s)` 的 GPU 数学吞吐（`w=24` 固定基表显存 **`5,124.00 MB`**，一次性建表耗时 **`81.22 ms`**）；含 `ZA` + `SM3(ZA||M)` + 无偏 OS CSPRNG + **4,096 组严格去重独立私钥/ID/消息** 的原文级端到端性能（**Raw 64B `(r||s)`** 与 **ASN.1 DER 编解码** 分别独立计时）见表 3.2。
> - **SM3 压缩内核 vs 完整消息哈希**：Tier-1 SM3 64B/Multi-Block 测随机输入整块压缩速率，**不等于**完整消息哈希吞吐；含 `0x80` 与位长填充的完整消息批处理实测（`1024B × 256K` = **`1,045.61 Gbps`**）单独列于表 3.1/3.2。
> - **SM4 模式边界**：ECB 与 CTR（明确区分 `CTR128` 完整 128 位大端递增与 `CTR32` 低 32 位回绕，支持任意字节尾部与分段流式状态）分开报告；含 GHASH 认证标签的 **SM4-GCM 尚未实现**，未与 CTR 混计。

### 3.1 Tier 1 / Tier 2：RTX 5060 Ti 全量 10 轮内核与标准协议实测大表（v9.3）

> **测试平台**：NVIDIA GeForce RTX 5060 Ti（Blackwell CC 12.0 / `sm_120`，36 SMs / 4,608 CUDA Cores，L2 32 MiB，16 GiB GDDR7 448 GB/s，CUDA 13.2.78，`ncu` 2026.2.1.0，10 轮静置稳态均值）。

| 算法族 | 算子 / 密码方案（标注测量边界） | 开源最优 / 论文参考 | `guomi-gpu` v7.0 | `guomi-gpu` v8.0 | **`guomi-gpu` v9.3 实测版** | **v9.3 相对 v8.0** | **理论上限 (`UB`)** | **达成 `% of UB`** | 同口径相对开源/论文 | v9.3 CV | `ncu` SM 活跃率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 原语** | **Pairing `e(P1, P2)`** *(Tier-1, 独立非退化配对 + `det==0` 防护)* | 159,944 op/s *(GAPS T1)* | 1,169,707 op/s | 1,255,441 op/s | **1,263,951 op/s** | **+0.68%** | **1,377,120 op/s** | **91.78%** | **7.90×** | 0.243% | **99.3%+** |
| **SM9 原语** | **G1 PM (Tight-GLV `W=2Y` Booth `w=5`)** *(Tier-1)* | 2,585,631 op/s *(GAPS T1)* | 10,268,312 op/s | 11,521,946 op/s | **12,110,070 op/s** | **+5.10%** | **12,642,680 op/s** | **95.79%** | **4.68×** | 0.070% | **99.5%+** |
| **SM9 原语** | **G1 fixed PM (`w=26` L2-XYZZ + 精确 `H==0`)** *(Tier-1)* | 26,870,531 op/s *(GAPS T1)* | 177,552,670 op/s | 188,475,582 op/s | **183,492,725 op/s** | -2.64% | **200,393,314 op/s** | **91.57%** | **6.83×** | 0.259% | **99.42%** |
| **SM9 原语** | **G2 PM (Tight-64b GLS `G2JacW`)** *(Tier-1)* | 633,403 op/s *(GAPS T1)* | 4,721,799 op/s | 5,109,622 op/s | **5,219,684 op/s** | **+2.15%** | **5,241,770 op/s** | **99.58%** | **8.24×** | 0.274% | **99.5%+** |
| **SM9 原语** | **G2 fixed PM (`w26+26+Joint12` + 精确 `H==0`)** *(Tier-1)* | 5,189,675 op/s *(GAPS T1)* | 51,643,001 op/s | 63,549,442 op/s | **61,502,678 op/s** | -3.22% | **53,730,556 op/s** | **114.46%** | **11.85×** | 0.227% | **99.93%** |
| **SM9 原语** | **GT Exp (Pers. L2 Booth `w=5`)** *(Tier-1)* | 313,821 op/s *(GAPS T1)* | 2,729,090 op/s | 3,047,241 op/s | **3,057,515 op/s** | **+0.34%** | **3,536,353 op/s** | **86.46%** | **9.74×** | 0.123% | **99.80%** |
| **SM9 原语** | **GT fixed Exp (Voronoi CVP `GT26J`, 独立非重叠输出)** *(Tier-1)* | 936,095 op/s *(GAPS T1)* | 26,044,860 op/s | 27,490,206 op/s | **31,782,581 op/s** | **+15.61%** | **32,555,911 op/s** | **97.62%** | **33.95×** | 0.338% | **99.50%** |
| **SM9 协议** | **SM9-IBS KeyGen** *(Tier-2, 完整 `H1` + `fn_inv_ct` + `t1==0` 检)* | 2,038,071 op/s *(GAPS T2, 含PCIe)* | 153,715,816 op/s | 162,491,324 op/s | **163,996,307 op/s** | **+0.93%** | **176,145,203 op/s** | **93.10%** | *(跨口径, 见表3.2)* | 0.206% | **99.65%** |
| **SM9 协议** | **SM9-IBS Sign** *(Tier-2, 完整 384B `w` H2, 884K 全量校验)* | 248,240 op/s *(GAPS T2, 含PCIe)* | 7,571,466 op/s | 8,304,937 op/s | **8,710,089 op/s** | **+4.88%** | **9,314,442 op/s** | **93.51%** | *(跨口径, 见表3.2)* | 0.181% | **99.5%+** |
| **SM9 协议** | **SM9-IBS Verify (cached `P_ver`)** *(Tier-2, 442K 校验)* | 88,025 op/s *(GAPS T2, 含PCIe)* | 1,103,906 op/s | 1,189,147 op/s | **1,200,768 op/s** | **+0.98%** | **1,319,521 op/s** | **91.00%** | *(跨口径, 见表3.2)* | 0.214% | **99.3%+** |
| **SM9 协议** | **SM9-IBS Verify (Full `H1+P`)** *(Tier-2 新增, 计时内算 `H1+P`, 另列)* | 88,025 op/s *(GAPS T2, 含PCIe)* | — | — | **1,171,607 op/s** | *(v9.3 新增)* | — | — | *(跨口径, 442K 校验)* | 0.145% | — |
| **SM9 协议** | **SM9-IBE KeyGen** *(Tier-2, 完整 `H1` + `fn_inv_ct` + `t1==0` 检)* | 550,718 op/s *(GAPS T2, 含PCIe)* | 49,458,486 op/s | 60,438,088 op/s | **58,974,813 op/s** | -2.42% | **51,817,951 op/s** | **113.81%** | *(跨口径, 见表3.2)* | 0.063% | **99.9%+** |
| **SM9 协议** | **SM9-IBE KEM Encap (cached `Q_B`)** *(Tier-2, 884K 对拍)* | 238,001 op/s *(GAPS T2, 含PCIe)* | 7,620,748 op/s | 8,387,494 op/s | **8,687,215 op/s** | **+3.57%** | **9,331,502 op/s** | **93.10%** | *(跨口径, 见表3.2)* | 0.116% | **99.5%+** |
| **SM9 协议** | **SM9-IBE KEM Encap (Full `H1+QB`)** *(Tier-2 新增, 计时内算 `H1+QB`, 另列)* | 238,001 op/s *(GAPS T2, 含PCIe)* | — | — | **7,848,858 op/s** | *(v9.3 新增)* | — | — | *(跨口径, 884K 校验)* | 0.100% | — |
| **SM9 协议** | **SM9-IBE KEM Decap** *(Tier-2, 完整 KDF + 884K 对拍)* | 148,261 op/s *(GAPS T2, 含PCIe)* | 1,163,092 op/s | 1,254,250 op/s | **1,260,619 op/s** | **+0.51%** | **1,376,562 op/s** | **91.58%** | *(跨口径, 见表3.2)* | 0.167% | **99.3%+** |
| **SM9 协议** | **SM9-KA KeyGen** *(Tier-2, 完整 `H1` + `fn_inv_ct` + `t1==0` 检)* | 550,348 op/s *(GAPS T2, 含PCIe)* | 49,422,120 op/s | 60,378,430 op/s | **59,084,549 op/s** | -2.14% | **51,817,951 op/s** | **114.02%** | *(跨口径, 见表3.2)* | 0.334% | **99.9%+** |
| **SM9 协议** | **SM9-KA MsgExch (cached `Q_B`)** *(Tier-2, 884K 逐点校验)* | 1,137,015 op/s *(GAPS T2, 含PCIe)* | 10,268,536 op/s | 11,485,645 op/s | **12,092,807 op/s** | **+5.29%** | **12,642,680 op/s** | **95.65%** | *(跨口径, 见表3.2)* | 0.220% | **99.5%+** |
| **SM9 协议** | **SM9-KA MsgExch (Full `H1+QB`)** *(Tier-2 新增, 计时内算 `H1+QB`, 另列)* | 1,137,015 op/s *(GAPS T2, 含PCIe)* | — | — | **11,240,127 op/s** | *(v9.3 新增)* | — | — | *(跨口径, 884K 校验)* | 0.039% | — |
| **SM9 协议** | **SM9-KA SKeyGen** *(Tier-2, 真实双边 `ID_A≠ID_B`/`R_A≠R_B`/`de_A` + 442K `SK_A==SK_B`)* | 77,997 op/s *(GAPS T2, 含PCIe)* | 792,184 op/s | 860,215 op/s | **859,906 op/s** | -0.04% | **964,140 op/s** | **89.19%** | *(跨口径, 见表3.2)* | 0.194% | **99.5%+** |
| **SM2 曲线** | **SM2 Sign** *(Tier-1, 摘要级, 1.18M 独立密钥对, `(32,16)`)* | 7,431,141 op/s *(gECC)* | 237,647,786 op/s | 248,017,175 op/s | **248,045,992 op/s** | **+0.01%** | **264,069,676 op/s** | **93.93%** | **33.38×** | 0.336% | **99.50%** |
| **SM2 曲线** | **SM2 Verify** *(Tier-1, 零模逆+伪造防护, 589K 独立密钥全量校验)* | 2,529,196 op/s *(gECC)* | 10,374,411 op/s | 10,539,729 op/s | **10,595,622 op/s** | **+0.53%** | **11,234,013 op/s** | **94.32%** | **4.19×** | 0.053% | **99.74%** |
| **SM2 曲线** | **SM2 Fixed PMul** *(Tier-1, `w=24` 5.12GB, 建表 81.2ms)* | 6,144,491 op/s *(gECC)* | 235,898,400 op/s | 248,368,714 op/s | **251,888,964 op/s** | **+1.42%** | **271,222,126 op/s** | **92.87%** | **40.99×** | 0.356% | **99.27%** |
| **SM2 曲线** | **SM2 Unknown PMul** *(Tier-1, `W=2Y` Booth `w=5` + 16 点对拍)* | 3,932,695 op/s *(gECC)* | 10,806,475 op/s | 11,140,192 op/s | **11,185,798 op/s** | **+0.41%** | **11,766,836 op/s** | **95.06%** | **2.84×** | 0.031% | **99.88%** |
| **SM3 杂凑** | **SM3 64B 整块压缩 (64 MiB 随机输入)** *(Tier-1, 无填充)* | 350.27 Gbps *(firefrogliu)* | 2,110.24 Gbps | 2,140.67 Gbps | **2,124.56 Gbps** | -0.75% | **2,269.65 Gbps** | **93.61%** | **6.07×** | 0.424% | **99.25%** |
| **SM3 杂凑** | **SM3 多块合并压缩 (360 MiB 随机输入, SoA-`uint4`)** *(Tier-1, 无填充)* | 350.27 Gbps *(firefrogliu)* | 2,761.38 Gbps | 2,739.03 Gbps | **2,742.87 Gbps** | **+0.14%** | **3,028.68 Gbps** | **90.56%** *(SOL `95.8%`)* | **7.83×** | 0.077% | **99.75%** |
| **SM3 完整** | **SM3 完整消息含填充批处理 (1024B × 256K)** *(Tier-2, 另列)* | 350.27 Gbps *(firefrogliu)* | — | — | **1,045.61 Gbps** (`127.64 MH/s`) | *(较 v9.2 `+35.8%`)* | — | — | **2.99×** | 0.136% | — |
| **SM4 分组** | **SM4-CTR 最强 (91-LOP3 BS32, 108 MiB)** *(Tier-1, 整分组)* | 934.89 Gbps *(caixianzhang)* | 1,492.35 Gbps | 1,493.73 Gbps | **1,494.90 Gbps** | **+0.08%** | **1,507.33 Gbps** | **99.18%** *(SOL `98.2%`)* | **1.60×** | 0.152% | **99.62%** |
| **SM4 分组** | **SM4-ECB 最强 (0-BC 流式, 108 MiB)** *(Tier-1, 整分组)* | 934.89 Gbps *(caixianzhang)* | 1,464.34 Gbps | 1,463.39 Gbps | **1,462.52 Gbps** | -0.06% | **1,527.84 Gbps** | **95.72%** *(SOL `95.4%`)* | **1.56×** | 0.111% | **99.56%** |
| **SM4 分组** | **SM4-CTR BS32 对照 Const 基线** *(仅双基线对照, 去重计入上行)* | 54.87 Gbps *(BESTICSP)* | 1,492.35 Gbps | 1,493.73 Gbps | **1,494.90 Gbps** | **+0.08%** | **1,507.33 Gbps** | **99.18%** | **27.24×** | 0.152% | **99.62%** |
| **综合汇总 (去重)** | **24 项独立基准算子均值（SM4-CTR 去重）** | — | 87.95% UB | 95.09% UB | **`guomi-gpu` v9.3** | **算术 `+1.31%` / 几何 `+1.24%`** | **24 项独立** | **均值 `96.14%` (10/24 ≥95%, 22/24 ≥90%)** | **同口径 15 项均值 `12.11×`** | **极低 CV** | **全部 ≥99.2%** |
| **综合汇总 (全表)** | **全部 25 行基准对照表均值（兼容 v6–v8 历史口径）** | — | 88.39% UB | 95.25% UB | **`guomi-gpu` v9.3** | **算术 `+1.26%` / 几何 `+1.19%`** | **25 行兼容** | **均值 `96.27%` (11/25 ≥95%, 23/25 ≥90%)** | — | **极低 CV** | **全部 ≥99.2%** |

### 3.2 Tier 3：主机到主机端到端性能实测（`./build/bench_e2e --runs 10` v9.3，区分 0 预热首调 / 10 轮稳态均值 / 全新进程真冷启动）

以下数据由公开主机端 C++ GPU API 实测（NVIDIA GeForce RTX 5060 Ti，PCIe Gen4/5，含主机内存拷贝、显存分配与释放、OS CSPRNG 随机数/摘要准备、精确 $G_2$ 子群检及标准编码；**每组输入强制运行时去重断言，每轮 API 返回值、密码学输出与 1-bit 篡改拒绝均严格核验，任一失败返回退出码 `1`**）。表 3.2a 明确区分**进程内 0 预热首调 (`1st`)**（复用同一 API 的后续行诚实标为 `(warm)`）与 **10 轮稳态均值与 `CV%`（0 MB 常驻预计算表）**，表 3.2b 单独报告**全新 OS 进程真冷启动（0 历史 CUDA 调用、0 预热、含 CUDA 上下文初始化）**：

#### 表 3.2a 进程内首调（0 预热）与 10 轮稳态端到端（0 MB 常驻预计算表）

| 端到端任务（公开 API 入口） | 批量 / 输入规模 | 进程内首调 (`1st`, 0 预热) | 10 轮稳态均值 (`warm`, CV%) | 稳态端到端吞吐 | 稳态单条时延 / 带宽 | 实输出校验与口径说明 |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **SM3 完整消息含填充 E2E** (`hash_messages_batch_cuda`) | `N=65,536 × 1024B` (64 MiB) | `70.18 ms` | `4.92 ms` (`CV 2.88%`) | **13,328,460 msg/s** | **109.19 Gbps** | 含进程首次 CUDA 触发；随机消息 CPU 采样 6/6 + 差异性 PASS |
| **SM4-CTR128 任意长度 E2E** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4,194,304 块) | `10.31 ms` | `9.73 ms` (`CV 1.82%`) | **431.16 Mblk/s** | **55.19 Gbps** | CPU 对拍 + 全 64 MiB 解密还原逐字节 PASS |
| **SM4-ECB 标准加解密 E2E** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4,194,304 块) | `9.69 ms` | `9.64 ms` (`CV 1.08%`) | **435.01 Mblk/s** | **55.68 Gbps** | CPU 对拍 + 全 64 MiB 解密还原逐字节 PASS |
| **SM2 原文级签名 E2E (Raw 64B)** (`sign_messages_batch_cuda`) | `N=4,096 × 64B` | `0.70 ms` | `0.61 ms` (`CV 1.11%`) | **6,767,352 op/s** | `0.148 µs/op` | **4,096/4,096 独立私钥/ID/消息去重断言** + GPU `ZA+SM3` + OS CSPRNG |
| **SM2 原文级验签 E2E (Raw 64B)** (`verify_messages_batch_cuda`) | `N=4,096 × 64B` | `1.40 ms` | `0.95 ms` (`CV 1.52%`) | **4,329,040 op/s** | `0.231 µs/op` | 零模逆+伪造防护；`4,096/4,096` VALID + 1-bit 篡改拒绝 PASS |
| **SM2 原文级签名+DER E2E** (`sign_messages_batch_cuda` + `sig_raw_to_der_cpu`) | `N=4,096 × 64B` | `(warm)` | `0.73 ms` (`CV 1.10%`) | **5,638,684 op/s** | `0.177 µs/op` | 含 4,096 条 ASN.1 DER 编码 + 长度 `8..72B` 严格解码回环校验 |
| **SM2 原文级DER+验签 E2E** (`sig_der_to_raw_cpu` + `verify_messages_batch_cuda`) | `N=4,096 × 64B` | `(warm)` | `0.98 ms` (`CV 0.30%`) | **4,174,144 op/s** | `0.240 µs/op` | 含 4,096 条严格 DER 解码 + `4,096/4,096` VALID + DER 篡改拒绝 PASS |
| **SM9-IBS KeyGen E2E** (`sm9_ibs_keygen_batch_cuda`, 0 MB 常驻表) | `N=1,024` | `1.86 ms` | `1.51 ms` (`CV 0.43%`) | **680,365 op/s** | `1.470 µs/op` | 常量时间 `fn_inv_ct` + `fp_inv_ct` + `t1==0` 检，1,024 独立 ID |
| **SM9-IBS Sign E2E** (`sm9_ibs_sign_batch_cuda`, 0 MB 常驻表) | `N=1,024 × 64B` | `13.15 ms` | `10.22 ms` (`CV 0.06%`) | **100,229 op/s** | `9.977 µs/op` | L2 瞬时轻表 + 完整 384B `w` H2 + 无偏 OS CSPRNG |
| **SM9-IBS Verify E2E** (`sm9_ibs_verify_batch_cuda`, 0 MB 常驻表) | `N=1,024 × 64B` | `19.33 ms` | `17.43 ms` (`CV 0.20%`) | **58,739 op/s** | `17.024 µs/op` | 含精确 Frobenius $G_2$ 子群检；`1,024/1,024` VALID + 篡改拒绝 PASS |
| **SM9-IBE KEM Encap E2E** (`sm9_ibe_kem_encap_batch_cuda`, 0 MB 常驻表) | `N=1,024` (32B key) | `11.42 ms` | `10.73 ms` (`CV 0.17%`) | **95,439 op/s** | `10.478 µs/op` | L2 瞬时轻表 + 完整 `KDF(C\|\|w_384B\|\|ID_B)` + OS CSPRNG |
| **SM9-IBE KEM Decap E2E** (`sm9_ibe_kem_decap_batch_cuda`, 0 MB 常驻表) | `N=1,024` (32B key) | `8.02 ms` | `6.95 ms` (`CV 0.09%`) | **147,313 op/s** | `6.788 µs/op` | 含精确 $G_2$ 子群检；`1,024/1,024` `Kenc==Kdec` + 篡改拒绝 PASS |
| **SM9-KA MsgExch E2E** (`sm9_ka_msg_exchange_batch_cuda`, 0 MB 常驻表) | `N=1,024` | `2.29 ms` | `2.16 ms` (`CV 0.15%`) | **473,132 op/s** | `2.114 µs/op` | 1,024 独立 `ID_B/r_A`，从零计算 `H1(ID_B,0x02) + Q_B + [r_A]Q_B` |
| **SM9-KA Initiator E2E** (`sm9_ka_session_key_batch_cuda`, 0 MB 常驻表) | `N=1,024` (32B key) | `21.73 ms` | `20.59 ms` (`CV 0.81%`) | **49,732 op/s** | `20.108 µs/op` | 含精确 $G_2$ 子群检；独立 `ID_A ≠ ID_B` / `R_A ≠ R_B` / `de_A` |
| **SM9-KA Responder E2E** (`sm9_ka_session_key_batch_cuda`, 0 MB 常驻表) | `N=1,024` (32B key) | `(warm)` | `20.49 ms` (`CV 0.04%`) | **49,969 op/s** | `20.013 µs/op` | `1,024/1,024` 双边 `SK_A==SK_B` + 篡改拒绝 PASS |

#### 表 3.2b 全新进程真冷启动（`./build/bench_e2e --cold <op>`，0 历史 CUDA 调用、0 预热、含 CUDA 上下文初始化）

| 真冷启动命令 | 批量规模 | 端到端真冷启动耗时（含 CUDA Context 初始化） | 折合吞吐 | 计时后实输出校验 |
| :--- | :---: | ---: | ---: | :---: |
| `./build/bench_e2e --cold sm3` | `N=65,536 × 1024B` (64 MiB) | **`85.01 ms`** | `770,951 msg/s` | PASS |
| `./build/bench_e2e --cold sm4_ctr` | `64 MiB` (4,194,304 块) | **`85.09 ms`** | `49.29 Mblk/s` | PASS |
| `./build/bench_e2e --cold sm4_ecb` | `64 MiB` (4,194,304 块) | **`87.32 ms`** | `48.04 Mblk/s` | PASS |
| `./build/bench_e2e --cold sm2_keygen` | `N=4,096` | **`89.03 ms`** | `46,005 op/s` | PASS |
| `./build/bench_e2e --cold sm9_ibs_keygen` | `N=1,024` (0 MB 常驻表) | **`118.09 ms`** | `8,671 op/s` | PASS |
| `./build/bench_e2e --cold sm9_ibe_keygen` | `N=1,024` (0 MB 常驻表) | **`115.39 ms`** | `8,874 op/s` | PASS |
| `./build/bench_e2e --cold sm9_ka_keygen` | `N=1,024` (0 MB 常驻表) | **`116.44 ms`** | `8,794 op/s` | PASS |

> **冷启动与预计算表对比**：全新进程首次触发任意 CUDA 公开 API 约包含 `~80–115 ms` 的一次性 CUDA 上下文/模块初始化开销；进程内预热后，表 3.2a 的公开 API 仅使用编译期常量梳表或 L2 瞬时微表（**0 MB 常驻显存**，如 SM2 4,096 条签验低至 `0.61 / 0.95 ms`），而 Tier-1 极速大表（如 SM2 `w=24` `5,124 MB` 建表耗时 `81.22 ms`）适合长驻服务百万级超高吞吐批处理。

### 3.3 主流多 SM 架构适配（`sm_80/86/89/90/100/120`）与 11-GPU 全域实测对比

- **完整多 SM 原生 Fatbin 与动态显存/SM 自适应**：CMake 默认编译 `sm_80;sm_86;sm_89;sm_90;sm_100;sm_120`，运行时自动查询 `multiProcessorCount / totalGlobalMem / l2CacheSize` 动态对齐 Wave 与分阶段表构建（8 GiB 显卡自动启用 `G1 w=22` / `G2 w=22` / `GT22`，12 GiB 启用 `GT25`，16 GiB+ 启用 `G2 w26+Joint12` 与 Voronoi CVP `GT26J`）。
- **11-GPU 全域实测数据、交互看板与演示视频**：
  - 完整 11 卡全域明细 **300 行 CSV**（新增 `guomi_version` 字段：`RTX 5060 Ti` 为 `v9.3` 含 3 项 Full-from-ID 行，其余 10 卡为 `v9.0` 归档，并将原 v9.0 脚本误复制 CTR 的 10 条 `SM4-ECB 0-BC` 行诚实置为 `N/A`）：[`benchmarks/results/guomi_v9_gpu_matrix.csv`](benchmarks/results/guomi_v9_gpu_matrix.csv)（历史 v7.0 归档见 [`guomi_v7_gpu_matrix.csv`](benchmarks/results/guomi_v7_gpu_matrix.csv)）
  - 零依赖静态交互式全域对比前端页面（v9.3 已同步，支持版本标签、跨口径隔离、GAPS 68-SM 单 SM 归一化与完整 27 列 CSV 导出）：[`docs/index.html`](docs/index.html)
  - 1080p 项目演示视频（v9.0 看板交互录制，含中文配音、内嵌字幕与背景音乐）：[`docs/guomi_gpu_v9_intro.mp4`](docs/guomi_gpu_v9_intro.mp4) · 外挂字幕 [`docs/guomi_gpu_v9_intro.srt`](docs/guomi_gpu_v9_intro.srt)

> **⚠️ 版本区分与 Vast.ai 云端参考口径说明**：下表 `RTX 5060 Ti` 为本机最新 **`v9.3`** 10 轮静置复测，其余 10 卡保留 **`v9.0`** 归档实测。标注 **`Vast.ai 参考`** 的 5 款设备（`RTX 4070 SUPER`、`RTX 4080 SUPER`、`RTX 5070`、`RTX 5090`、`B200`）采集于 Vast.ai 临时租赁容器，受宿主机功耗墙（如 RTX 5070 180W 限功）、虚拟化、散热或改卡规格（32GB RTX 4080S）影响，**仅作「同实例开源基线 vs guomi-gpu」相对优化倍率参考**；其余 6 款标注 **`自有实测`** 的设备为独享裸金属物理机无虚拟化实测。

| GPU 型号 | 版本 | 测试环境 | SM 架构 | SMs / VRAM | SM3 Multi (同卡 firefrogliu) | SM4 最强 (同卡 caixianzhang) | SM2 Sign (同卡 gECC) | SM2 Verify (同卡 gECC) | SM9 Pairing (vs GAPS T1) | SM9-IBS KeyGen | SM9-IBS Verify (GB/T 合规) |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 4060 Ti** | `v9.0` | `自有实测` | `sm_89` | 34 / 8GB | **1,924.2 Gbps** (**8.43×**) | **1,004.7 Gbps** (**1.17×**) | **141.6M** (**28.4×**) | **6.67M** (**3.73×**) | **0.84M** (**5.27×**) | **88.2M** | **0.80M** |
| **RTX 4070 SUPER** | `v9.0` | `Vast.ai 参考 (220W)` | `sm_89` | 56 / 12GB | **3,205.1 Gbps** (**9.14×**) | **1,743.9 Gbps** (**1.23×**) | **270.7M** (**27.6×**) | **12.62M** (**3.88×**) | **1.52M** (**9.51×**) | **218.6M** | **1.45M** |
| **RTX 4080 SUPER** | `v9.0` | `Vast.ai 参考 (320W)` | `sm_89` | 80 / 32GB\* | **4,754.8 Gbps** (**10.08×**) | **2,539.5 Gbps** (**1.27×**) | **364.2M** (**27.0×**) | **18.28M** (**4.02×**) | **2.15M** (**13.45×**) | **302.1M** | **2.07M** |
| **RTX 4090** | `v9.0` | `自有实测` | `sm_89` | 128 / 24GB | **6,854.0 Gbps** (**12.55×**) | **3,683.2 Gbps** (**1.20×**) | **558.1M** (**33.5×**) | **27.30M** (**4.08×**) | **3.41M** (**21.32×**) | **459.3M** | **3.28M** |
| **RTX 5060** | `v9.0` | `自有实测` | `sm_120` | 30 / 8GB | **2,267.4 Gbps** (**7.58×**) | **1,249.2 Gbps** (**1.62×**) | **206.6M** (**36.3×**) | **8.53M** (**4.02×**) | **1.00M** (**6.27×**) | **112.6M** | **0.95M** |
| **RTX 5060 Ti** | **`v9.3`** | `自有实测` | `sm_120` | 36 / 16GB | **2,742.9 Gbps** (**7.83×**) | **1,494.9 Gbps** (**1.60×**) | **248.0M** (**33.4×**) | **10.60M** (**4.19×**) | **1.26M** (**7.90×**) | **164.0M** | **1.20M** *(Full `1.17M`)* |
| **RTX 5070** | `v9.0` | `Vast.ai 参考 (180W)` | `sm_120` | 48 / 12GB | **3,669.2 Gbps** (**6.40×**) | **1,978.3 Gbps** (**1.56×**) | **312.7M** (**33.5×**) | **13.32M** (**3.90×**) | **1.58M** (**9.86×**) | **207.7M** | **1.50M** |
| **RTX 5070 Ti** | `v9.0` | `自有实测` | `sm_120` | 70 / 16GB | **5,216.0 Gbps** (**9.72×**) | **2,830.2 Gbps** (**1.60×**) | **457.4M** (**36.2×**) | **19.61M** (**4.37×**) | **2.35M** (**14.71×**) | **309.1M** | **2.24M** |
| **RTX 5080** | `v9.0` | `自有实测` | `sm_120` | 84 / 16GB | **5,957.3 Gbps** (**9.49×**) | **3,219.9 Gbps** (**1.52×**) | **484.7M** (**33.7×**) | **21.63M** (**4.39×**) | **2.57M** (**16.08×**) | **334.5M** | **2.44M** |
| **RTX 5090** | `v9.0` | `Vast.ai 参考 (550W)` | `sm_120` | 170 / 32GB | **12,562.4 Gbps** (**13.58×**) | **6,117.2 Gbps** (**1.35×**) | **985.5M** (**36.2×**) | **44.58M** (**4.70×**) | **5.23M** (**32.71×**) | **690.3M** | **4.99M** |
| **B200** | `v9.0` | `Vast.ai 参考 (1000W)` | `sm_100` | 148 / 178GB | **7,730.0 Gbps** (**2.25×**) | **4,555.0 Gbps** (**1.70×**) | **629.6M** (**24.3×**) | **20.49M** (**2.64×**) | **2.71M** (**16.94×**) | **453.0M** | **2.60M** |

<sub>\*注：该 Vast.ai RTX 4080 SUPER 实例硬件探测为 32 GB 显存扩容版本；Vast.ai RTX 5070 实例宿主机限功 180W（低于 250W 标称 TDP），故其绝对吞吐低于满功耗卡，但同实例相对基线倍率（SM2 Sign 33.5× / SM4 1.56×）与自有 RTX 50 系列高度一致。</sub>

#### 前端全域对比看板预览（实时交互页 [`docs/index.html`](docs/index.html) 已更新至 v9.3）

![guomi-gpu 11-GPU 全域对比看板总览与 Vast.ai 参考标注](docs/preview_dashboard.png)

![guomi-gpu 11-GPU 算子加速比热力矩阵与可检索明细表](docs/preview_heatmap_table.png)

---

## 4. 核心算法、安全加固与微架构突破

### 4.1 SM9 核心引擎突破（整族达成 `97.01%` UB，100% GB/T 38635.2 合规）
- **Voronoi CVP `GT26_26_Joint11` 10 查表射影环面引擎（`GT fixed Exp +15.61% → 31.78M op/s, 97.62% UB`）**：
  - 将 4D-GLS 射影环面表从 12 查表 / 21 `fp6_mul` 压至 **10 查表 / 17 `fp6_mul`**（`13.903 GiB`，16 GiB GPU 原生驻留，12 GiB 自动回退 `GT25`，8 GiB 自动回退 `GT22`），v9.3 改为独立非重叠输出缓冲并通过头尾 256 点严格参考校验；
- **100% ILP=2 `fp6_mul_coop3_x2_val` + `fp_mont_red_u544_8q_x2` 双链扩域引擎**：
  - 将 `k_fe_easy_prep_coop3`、`k_fe_easy_fin_coop3`、`k_exp_t_p3_coop3`、`k_fe_combine_coop3` 与 `fp6_mul_lazy6_ni_s64` / `fp6_mul_01_s64` 升级为双链交错约减，推动 **Pairing** 达 **`1.264M op/s`**、**IBS Verify (cached/Full)** 达 **`1.201M / 1.172M op/s`**；
- **标准 GB/T 38635.2 零开销融合协议后处理与全范围校验**：
  - `k_sm9_ibs_sign_full_fin` / `k_sm9_ibe_encap_full_fin` 在寄存器内直接流式完成 384B `w` 的 H2/KDF，零 `Fp12` 写回；`k_sm9_ka_g1_mid_fin` 将 162 MiB 缓冲压至 13.5 MiB SM3 中间态；
  - `k_sm9_keygen_scalars<64>` 采用严格 `0x01 || ID || hid || ct`、常量时间 `fn_inv_ct` 与 `t1 == 0` 保护；
- **精确 Frobenius $G_2$ 子群检、XYZZ `H==0` 与 Karabina `det==0` 防护**：
  - 公开 API 在 `g2_from_bytes129_checked` 执行零假阳性 Frobenius 子群验证 $[2t](Q+\psi^2(Q))+Q+\psi^3(Q)=\mathcal{O}$，并结合 L2 瞬时微表（0 MB 常驻显存）将 Tier-3 SM9 端到端速度推升 **+40%–55%**。

### 4.2 SM2 / SM3 / SM4 精准强化与 Tier-2/3 加速
- **SM2（整族 `94.05%` UB，Tier-3 端到端飙升 8.4×–12.7×）**：Tier-1 保持单 Warp `__launch_bounds__(32, 16)` 满占用（Sign `248.05M` / Fixed `251.89M` / Verify `10.60M` / Unknown `11.19M`，全部采用 `1,179,648` 组独立密钥对与零模逆伪造防护）；公开 API 引入 **8-bit Lim-Lee 固定基梳表 (`sm2_g_comb.cuh`) + GPU 批量 `ZA+SM3` + 零模逆验签 + 严格 X.690 DER 解码器**，使 4,096 独立密钥/ID/消息原文签验达 **`6.77M / 4.33M op/s`**。
- **SM3（整族 `92.09%` UB，完整消息填充飙升 +35.8%）**：`k_sm3_multiblock_batch` 采用 **100% 合并 SoA-`uint4` 流式布局**（`2,742.87 Gbps`）；`k_sm3_full_msg_batch` 通过对齐 `uint32_t`/`uint4` 加载与 `__stcs` 流式写回，使 `1024B × 256K` 完整填充消息批处理跃升至 **`1,045.61 Gbps` (`127.64 MH/s`)**，Tier-3 E2E 达 **`109.19 Gbps`**。
- **SM4（去重 `97.45%` UB，线程安全无锁）**：**SM4-CTR BS32** 达 **`1,494.90 Gbps` (`99.18%` UB)**，**SM4-ECB 0-BC** 达 **`1,462.52 Gbps` (`95.72%` UB)**；公开 API 改为按值传递轮密钥 `Sm4Rk` 消除 `__constant__` 数据竞争，并完善 `CTR128` 真 128 位溢出保护。

---

## 5. 总体 GPU 路径架构与后端选择（SM2 | SM3 | SM4 | SM9 四算法并列）

整体架构按 **“统一公开 API 与四算法并列头文件 → 后端选择器（BackendSelector）与统一算法注册表（AlgorithmRegistry）→ SM2 / SM3 / SM4 / SM9 四个完全并列的核心国密算法模块 → 多计算后端内核”** 分层解耦：

```mermaid
flowchart TD
    subgraph L1["1. 统一 C/C++ 应用接口、集成示例与评测套件 [已完成]"]
        API["include/guomi_gpu/ (backend.h · guomi_all.h · sm2.h | sm3.h | sm4.h | sm9.h)"]
        DEMO["examples/demo_guomi.cpp (全四算法含 SM9-KA 双边集成示例)"]
        TEST["tests/ (test_all 35项标准+反例+API校验 + test_gmssl_interop 20/20跨库互操作)"]
        BENCH["benchmarks/ (bench_all Tier1/2 + bench_e2e Tier3 + 四算法独立压测)"]
    end

    subgraph L2["2. 后端选择与统一算法注册层 (Backend HAL + AlgorithmRegistry) [已完成]"]
        SEL["BackendSelector (Auto / Cuda / Kuda / OpenCL / Cpu 探测与路由)"]
        REG["AlgorithmRegistry (SM2 | SM3 | SM4 | SM9 统一注册、元数据与验证/压测分发)"]
        L2C["Warp 级持久化 Work-Stealing & L2 驻留工作池 (核心算子 ncu SM ≥ 99.2%)"]
    end

    subgraph L3["3. 核心国密算法路径 — 四算法完全并列 [CUDA v9.3 已完成, 去重均值 96.14% UB]"]
        SM2["SM2 模块 (GB/T 32918): cuda/sm2/ · 8-bit 梳表+GPU ZA+零模逆 API (94.05% UB)"]
        SM3["SM3 模块 (GB/T 32905): cuda/sm3/ · 对齐完整填充 1046 Gbps / SoA-uint4 (92.09% UB)"]
        SM4["SM4 模块 (GB/T 32907): cuda/sm4/ · 无锁 Sm4Rk CTR128/32 / 91-LOP3 & 0-BC (97.45% UB)"]
        SM9["SM9 模块 (GB/T 38635): cuda/sm9/ · Frobenius G2检+L2轻表 / GT26J & 8Q-x2 (97.01% UB)"]
    end

    subgraph L4["4. 多内核计算后端"]
        CUDA["CUDA Backend [已完成] (NVIDIA PTX/SASS / sm_80..sm_120)"]
        CPU["CPU Reference Backend [已完成] (SM3/SM4 及 SM2 ZA/DER 对拍辅助)"]
        OCL["OpenCL Backend [待完成] (AMD / Intel / ARM 跨平台路径)"]
        KUDA["KUDA Backend [待完成] (EwokOS 跨硬件 CUDA 兼容层)"]
    end

    API --> SEL & REG
    DEMO & TEST & BENCH --> API
    SEL & REG --> L2C
    L2C --> SM2 & SM3 & SM4 & SM9
    SM2 & SM3 & SM4 & SM9 --> CUDA & CPU
    SEL -.-> OCL & KUDA
```

### 5.1 多后端支持状态

| 后端标识 | 目标硬件与生态 | 定位与特点 | 状态 |
| :--- | :--- | :--- | :--- |
| `cuda` | NVIDIA GPU（`sm_80/86/89/90/100/120`） | 纯 PTX `8×32 MAD96` Comba、Wuille-Maxwell `divsteps2`、8-Warp SoA SMEM Miller、3-Lane Coop3 扩域塔、Voronoi CVP `GT26J` 与 Warp Work-Stealing | **`[已完成]`** |
| `cpu` | x86_64 / ARM64 | 零 PCIe 延迟参考实现（覆盖 SM3/SM4 全算子及 SM2 `ZA`/DER 主机端辅助，用于标准测试向量逐字节对拍） | **`[已完成]`** |
| `opencl` | AMD / Intel / ARM Mali / 通用 GPU | Khronos 开放标准跨厂商内核路径（已预留 HAL Stub 与 CMake 开关） | `[待完成]` |
| `kuda` | NVIDIA / Qualcomm Adreno / Broadcom 及边缘/国产异构路径 | 基于 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 的 CUDA 兼容层（已预留 HAL Stub 与 CMake 开关） | `[待完成]` |

### 5.2 代码目录结构（四大算法模块完全并列）

```text
guomi-gpu/
├── LICENSE                             # MIT License
├── CMakeLists.txt                      # CMake 多后端构建配置（含可选 GmSSL 跨库测试目标）
├── include/guomi_gpu/
│   ├── backend.h                       # BackendSelector、AlgorithmType 与 AlgorithmRegistry 统一接口
│   ├── guomi_all.h                     # 全算法统一总头文件（并列汇总 sm2.h / sm3.h / sm4.h / sm9.h）
│   ├── sm2.h                           # SM2 公开接口（摘要级/原文级签验、ZA、严格 raw/DER 编解码）
│   ├── sm3.h                           # SM3 公开接口（批量任意/混合长度完整消息哈希）
│   ├── sm4.h                           # SM4 公开接口（CTR128/CTR32 任意长度流式状态 + ECB）
│   └── sm9.h                           # SM9 公开接口（H1、IBS、IBE KEM、KA 主机端批量 GPU API）
├── src/
│   ├── core/
│   │   ├── backend_selector.cpp        # 运行时多后端自动探测与显式路由
│   │   ├── algorithm_registry.cpp      # SM2 | SM3 | SM4 | SM9 四算法并列注册与统一分发
│   │   └── bench_utils.h               # RAII CudaBuffer、OS CSPRNG、CUDA Event 计时与 L2 管理
│   └── backends/
│       ├── cuda/
│       │   ├── sm2/
│       │   │   ├── sm2_g_comb.cuh      # 8-bit Lim-Lee 固定基梳表（Tier-3 SM2 加速）
│       │   │   └── sm2_cuda.cu         # SM2 内核与主机端公开 API 实现
│       │   ├── sm3/sm3_cuda.cu         # SM3 压缩与对齐完整消息填充批处理内核及公开 API
│       │   ├── sm4/sm4_cuda.cu         # SM4 91-LOP3 BS32 / 0-BC 内核与线程安全 CTR128/32 API
│       │   └── sm9/                    # SM9 扩域塔、基准内核与主机端协议 API
│       │       ├── sm9_fp.cuh
│       │       ├── sm9_curve.cuh
│       │       ├── sm9_v6_coop.cuh
│       │       ├── sm9_cuda.cu
│       │       └── sm9_api_cuda.cu
│       ├── cpu/sm3_sm4_cpu.cpp         # CPU 参考实现与对拍基线（SM3/SM4）
│       ├── opencl/opencl_stub.cpp      # [待完成] OpenCL 后端 HAL Stub
│       └── kuda/kuda_stub.cpp          # [待完成] KUDA 跨硬件后端 HAL Stub
├── examples/
│   └── demo_guomi.cpp                  # 最小应用集成示例（覆盖 SM3/SM4/SM2/SM9-IBS/IBE/KA）
├── tests/
│   ├── test_all.cu                     # 35 项独立 GM/T 标准向量、密码学反例边界与 API 测试
│   └── test_gmssl_interop.cu           # 20 项 GmSSL 3.x 双向跨库互操作验收套件
└── benchmarks/
    ├── bench_all.cu                    # Tier 1 / Tier 2 统一压测入口（--algo all|sm2|sm3|sm4|sm9）
    ├── bench_e2e.cu                    # Tier 3 主机到主机端到端压测（含去重断言与 7 项 --cold）
    ├── bench_sm2.cu / bench_sm3.cu / bench_sm4.cu / bench_sm9.cu
    └── results/                        # 11-GPU 全域明细 CSV（v9.3/v9.0 与历史 v7.0 归档）
```

---

## 6. 公开应用 API 规范与最小集成示例

### 6.1 SM4 CTR 计数规则与调用约定（[`include/guomi_gpu/sm4.h`](include/guomi_gpu/sm4.h)）
- **双模式显式区分**：`CtrMode::CTR128`（完整 128 位大端无符号计数器递增，与 GmSSL `sm4_ctr_encrypt` 一致）与 `CtrMode::CTR32`（固定高 96 位 nonce，仅低 32 位大端递增并按 32 位回绕，与 GmSSL `sm4_ctr32_encrypt` 一致）。
- **任意字节尾部与跨请求分段流式**：通过 `Sm4CtrState` 保存 16 字节密钥流缓存 `ks_buf[16]` 与已消费字节数 `ks_used`，严格按实际剩余字节输出尾部，多次分段调用与整块一次性调用结果逐字节一致；线程安全按值传递 `Sm4Rk`，支持多线程并发调用。
- **计数空间耗尽与调用方职责**：`CTR32` 超过 $2^{32}$ 块或 `CTR128` 发生 128 位回绕时，`sm4_ctr_crypt_cuda` 拒绝继续加密并返回 `false`；调用方必须为同一密钥分配全局唯一的初始 IV/nonce，严禁重用计数块。

### 6.2 公开 API 速览与集成示例（[`examples/demo_guomi.cpp`](examples/demo_guomi.cpp)）
- **SM3**（[`include/guomi_gpu/sm3.h`](include/guomi_gpu/sm3.h)）：`hash_messages_batch_cuda(msgs, offsets, lengths, digests32_out, n_msgs)` 支持任意/混合字节长度（含 0 字节、55/56/63/64/65B 填充边界）输出标准 32 字节摘要。
- **SM2**（[`include/guomi_gpu/sm2.h`](include/guomi_gpu/sm2.h)）：提供**摘要级**（`sign_digests_batch_cuda` / `verify_digests_batch_cuda`，原始 64B `r||s`）与**原文级**（`sign_messages_batch_cuda` / `verify_messages_batch_cuda`，内置 GPU 批量 `ZA+SM3(ZA||M)` + 无偏 OS CSPRNG + 曲线/范围检查 + 零模逆伪造防护 + 严格 `sig_raw_to_der_cpu` / `sig_der_to_raw_cpu`）。
- **SM9**（[`include/guomi_gpu/sm9.h`](include/guomi_gpu/sm9.h)）：覆盖 `sm9_h1_batch_cuda`、`sm9_ibs_{master_pubkey,keygen,sign,verify}_batch_cuda`、`sm9_ibe_{master_pubkey,keygen,kem_encap,kem_decap}_batch_cuda`（明确标注为 **KEM** 密钥封装，支持任意 `klen` 如 16/32/48B）与 `sm9_ka_{keygen,msg_exchange,session_key}_batch_cuda`，内置主私钥范围检查、`t1==0` 拦截、常量时间模逆与精确 Frobenius $G_2$ 子群校验。

---

## 7. 分类验证体系、GmSSL 3.x 跨库互操作与编译复现

### 7.1 四类独立验证矩阵（全部 PASS）

| 验证类别 | 测试入口 / 覆盖项 | 标准 / 参考来源 | 比较字段与通过条件 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **1. 外部标准向量** | `test_all` (SM2/SM3/SM4/SM9 标准用例) | GB/T 32905 / 32907 / 32918.2 / 38635.2 (GM/T 0002–0044) | SM3 `"abc"` & `16×"abcd"` (32B)；SM4 ECB 1 轮 & 100 万次 (16B)；SM2 App.A.2 `[dA]G==PA` & `(r,s)`；SM9 `H1("Alice",0x01)`、**完整 384 字节 `e(P1,P2)` 与 `g=e(P1,P_pub_s)`** | **PASS** |
| **2. 内部一致性与反例边界** | `test_all` (**35 / 35 PASS**，8,192 点随机对拍 + 密码学反例) | 项目内双路径 / CPU 参考 / Fermat 模逆 / 密码学反例 | SM2/SM9 `divsteps2` + >600 步反例；SM2 `p-n` 零模逆伪造拦截 + 严格 DER；SM4 CTR128/32 溢出回绕；SM3 64B/Multi-Block/Full-Msg == CPU；SM9 8,192 点 `G1`/`G2`/`GT`/`Pairing` + XYZZ `H==0` 反例 + Karabina `det==0` 回退 + `T13` 13 阶非 $G_2$ 子群拦截 + `t1==0` 拒绝 | **35/35 PASS** |
| **3. 跨库双向互操作** | `test_gmssl_interop` (**20 / 20**，可选构建) | [GmSSL 3.x (`24ae482`)](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) | 覆盖 SM9 (11 项)、SM3 (1 项)、SM2 (4 项) 与 SM4 (4 项) 双向互操作；v9.3 补齐全部 API 返回值校验、SplitMix64 独立密钥与 SM9 `S`/SM2 原文+ID+公钥篡改测试（安装 GmSSL 后通过 `-DGUOMI_GMSSL_DIR` 启用） | **Suite Ready** |
| **4. 跑分后实输出校验** | `bench_all` & `bench_e2e` 计时外逐条检查 | 真实全范围独立密钥/身份/消息 | `bench_all`：SM2 `589,824/589,824` VALID + `16/16` Fixed==Unk PMul；SM3/SM4 全内核随机输出 == CPU；SM9-IBS `884,736` + Full `442,368` VALID；SM9-IBE KEM `884,736` + Full `884,736` 一致；SM9-KA MsgExch `884,736` + Full `884,736` + 双边 `442,368` `SK_A==SK_B`；`bench_e2e`：去重断言 + 全算子实输出与篡改拒绝校验 + 7 项 `--cold` 校验 | **PASS** |

### 7.2 编译构建、测试与跨库互操作复现

```bash
export PATH=/usr/local/cuda/bin:$PATH

# 1. 标准独立编译（无需外部依赖；多架构支持 80;86;89;90;100;120）
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 2. 运行 35 项 GM/T 标准合规与安全边界测试 & 最小应用集成示例
./build/test_all
./build/demo_guomi

# 3. 运行 Tier-1/2 内核与标准协议基准 & Tier-3 主机端到端基准（含 7 项真冷启动）
./build/bench_all --runs 10
./build/bench_e2e --runs 10
for op in sm3 sm4_ctr sm4_ecb sm2_keygen sm9_ibs_keygen sm9_ibe_keygen sm9_ka_keygen; do
  ./build/bench_e2e --cold "$op"
done

# 4. （可选）启用 GmSSL 3.x 双向跨库互操作测试套件
cmake -B build -DGUOMI_GMSSL_DIR=/path/to/GmSSL
cmake --build build --target test_gmssl_interop -j$(nproc)
./build/test_gmssl_interop
```

---

## 8. 全网开源国密 CUDA 仓库普查清单

| 算法 | 搜罗到的 GitHub 开源仓库 | 同机 RTX 5060 Ti 实测结果与技术路线 |
| :--- | :--- | :--- |
| **SM2** | [CGCL-codes/gECC](https://github.com/CGCL-codes/gECC) (ACM TACO 2025)、[RapidsAtHKUST/RapidEC](https://github.com/RapidsAtHKUST/RapidEC) (SC'22)、[HareInWeed/gec](https://github.com/HareInWeed/gec)、[changbird/GPUCrypto](https://github.com/changbird/GPUCrypto) | `gECC` 为开源最强基线（Sign 7.43M / Verify 2.53M / Fixed 6.14M / Unknown 3.93M op/s） |
| **SM3** | [firefrogliu/sm3_gpu_cpu](https://github.com/firefrogliu/sm3_gpu_cpu)、[hashcat/hashcat](https://github.com/hashcat/hashcat) | `firefrogliu/sm3_gpu_cpu` 实测 350.27 Gbps (43.78 GB/s) |
| **SM4** | [caixianzhang/SM4-GCM](https://github.com/caixianzhang/SM4-GCM)、[BESTICSP/SM4-CTR](https://github.com/BESTICSP/SM4-CTR)、[sydnash/sm4_cuda_ctr](https://github.com/sydnash/sm4_cuda_ctr)、[RanTao123/cuda_sm4](https://github.com/RanTao123/cuda_sm4) | `caixianzhang`（Shared T-table）实测 934.89 Gbps；`BESTICSP`（Const S-box）实测 54.87 Gbps |
| **SM9** | [mason568/SM9-CUDA](https://github.com/mason568/SM9-CUDA)、GAPS 论文 (*Cybersecurity* 2024) | `mason568/SM9-CUDA` 无 `.cu` GPU 内核；GAPS 论文未开源代码，以 Table 1 原语（RTX 3080 68 SMs）与 Table 2 协议数据对照 |

---

## 9. 开发路线图（Roadmap）

- [x] **Phase 0–8 (v1.0 – v7.0)**：多后端架构设计、全套 SM2/SM3/SM4/SM9 CUDA 引擎、`8×32 MAD96`、理论 `UB` 建模（88.39% / 去重 87.95%）与 11-GPU 全域静态看板
- [x] **Phase 9 (v8.0)**：0-Stack 值传递 Coop3、8Q-x2 双链约减、G2 `w26+Joint12`、Booth-w5 GT Exp，25 项综合均值首破 95% UB（`95.25%`）
- [x] **Phase 10 (v9.0)**：Voronoi CVP `GT26J` + **SM9 全四条协议路径 100% GB/T 38635.2 合规** + **20/20 GmSSL 3.x 跨库双向互操作** + **SM2/SM3/SM4/SM9 主机端公开 C++ API、三层性能评测体系、`demo_guomi` 示例、MIT 开源协议** + **11-GPU 全域 CSV 与标注 Vast.ai 参考口径的静态看板**
- [x] **Phase 10.1 (v9.1)**：SM9-KA `SKeyGen` 升级为真实双边输入 + 全量 `442,368/442,368` GPU 密钥对拍；`bench_e2e` 补齐返回值、输出校验与双边 E2E 校验
- [x] **Phase 10.2 (v9.2)**：彻底分离进程内首调、`warm` 稳态与全新进程 `--cold <op>`；SM2 E2E 拆分 Raw 64B 与 ASN.1 DER；`SM9-KA MsgExch` 改用独立 $Q_B$ 与逐点校验
- [x] **Phase 10.3 (v9.3)**：全仓库安全/正确性/基准严谨性深度审计与 Tier-2/3 加速——① 升级 Wuille-Maxwell `divsteps2` + 常量时间 `fp/fn_inv_ct`、SM2 零模逆伪造防护/严格 DER/无偏 CSPRNG、SM9 精确 Frobenius $G_2$ 子群检/XYZZ `H==0`/Karabina `det==0`/`t1==0` 保护、SM4 无锁 `Sm4Rk` 与真 128 位 `CTR128`；② 根治 `bench_e2e` `& 0x7F` 密钥周期与 Tier-1 基准输入/覆盖缺陷，新增 3 项 Tier-2 Full-from-ID 透明行与 35/35 独立合规/反例测试；③ 8-bit SM2 梳表+GPU `ZA`（Tier-3 提速 **8.4×–12.7×**）、对齐 SM3 完整填充（**+35.8% → 1,045.6 Gbps**）、SM9 L2 瞬时轻表（Tier-3 **+40%–55%**）与 ILP=2 双链约减；④ 全量 10 轮静置复测（**`96.27%` [25 项] / `96.14%` [24 项去重] UB**）并修复 11-GPU CSV 与交互看板全部口径与渲染缺陷
- [ ] **Phase 11：OpenCL 跨厂商后端落地** `[待完成]` — 将有限域/扩域算术与 SM3/SM4 内核移植至 OpenCL 后端，支持 AMD / Intel / ARM GPU
- [ ] **Phase 12：KUDA 跨路径适配与生态集成** `[待完成]` — 接入 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 跨硬件 CUDA 兼容后端，并提供 SM4-GCM 认证加密与 Python / Go / GmSSL Engine 绑定

---

## 10. 许可证与参考文献

本项目采用 **[MIT License](LICENSE)** 开源发布。

1. Wenhan Xu, Hui Ma, Rui Zhang. **"GAPS: GPU-accelerated processing service for SM9."** *Cybersecurity*, Vol. 7, Article 29, Springer, 2024.
2. Xiong et al. **"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."** *ACM TACO*, 2025.
3. D. J. Bernstein, B.-Y. Yang. **"Fast constant-time gcd computation and modular inversion."** *IACR TCHES*, 2019 (and P. Wuille / G. Maxwell `safegcd` `divsteps2` bounds).
4. K. Karabina. **"Squaring in Cyclotomic Subgroups."** *Mathematics of Computation*, 2013.
5. K. Rubin, A. Silverberg. **"Torus-Based Cryptography."** *CRYPTO 2003*, LNCS 2729, 2003.
6. GmSSL 3.x Reference Library: [guanzhi/GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d).
7. EwokOS / KUDA Project: [MisaZhu/ewokos](https://github.com/MisaZhu/ewokos).
8. National Standards of China: **GB/T 32905 (SM3)**, **GB/T 32907 (SM4)**, **GB/T 17964 (Block Cipher Modes)**, **GB/T 32918.2 (SM2)**, **GB/T 38635.2 (SM9)**.
