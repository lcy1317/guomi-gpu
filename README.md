# guomi-gpu

> 面向国密核心算法（**SM2 / SM3 / SM4 / SM9**）的极致性能异构 GPU 加速框架，支持 **CUDA / OpenCL / KUDA / CPU** 多后端内核动态选择、统一算法管线调度与面向应用集成的 GB/T 标准主机端 C++ GPU API。
>
> **当前版本**：**v9.2**（`CUDA 主力后端 + CPU 参考对拍 + 全套 SM2/SM3/SM4/SM9 已完成；通过全部 27 项独立 GM/T 标准向量与一致性校验、20/20 项 GmSSL 3.x 双向跨库互操作验收，以及 bench_all [SM2 / SM9-IBS / SM9-IBE KEM / SM9-KA MsgExch & 双边 SKeyGen] 与 bench_e2e 全算子实输出校验；本机 RTX 5060 Ti 10 轮静置复测严格未放宽理论 UB 达 96.98% [25 项] / 96.88% [24 项去重]`；`OpenCL` 与 `KUDA` 跨硬件后端已预留 HAL 抽象与 CMake 开关，标注 `[待完成]`；开源协议：**MIT License**）。

---

## 1. v9.2 综合优化战绩与标准互操作里程碑（RTX 5060 Ti，全量复测与三项审计加固）

以 **v8.0**（25 项均值 `95.25%` of `UB`）为基线，**v9.0 → v9.2** 在严格沿用 **v6.0 / v7.0 / v8.0 同一把未放宽理论 `UB` 尺子**、同时将 **SM9 全部协议路径升级为 100% GB/T 38635.2 全量 384 字节标准实现并通过 20/20 GmSSL 3.x 跨库双向互操作** 的前提下，本机 **RTX 5060 Ti (`sm_120`)** v9.2 10 轮静置实测达成 **`96.98%` (25 项) / `96.88%` (24 项去重)**（相对 v8.0 算术平均 `+1.96%` / 几何平均 `+1.91%`）：

> **v9.2 严谨性加固更新**（修复代码复核指出的三项测试与口径问题，并完成全量复测）：
> 1. **彻底分离冷启动与预热稳态（消除“冷启动测试包含预热”）**：[`benchmarks/bench_e2e.cu`](benchmarks/bench_e2e.cu) 不再把经过 1 次预热后的稳态均值标注为 `cold`，默认输出同时透明报告**进程内 0 预热首调 (`1st_ms`)** 与 **稳态均值 (`warm_ms`，0 MB 预计算表)**；并新增 **`./build/bench_e2e --cold <op>`** 全新进程真冷启动模式（0 历史 CUDA 调用、0 预热、计时包含 CUDA 上下文初始化，跑完后独立校验输出）。
> 2. **修正 SM2 多 ID 与 DER 跑分实现及口径描述**：`bench_e2e` 中 SM2 E2E 改用 **4,096 条独立变长用户 ID**（不再共用 `DEFAULT_ID`），并将 **Raw 64B `(r||s)`**（签 `534,915 op/s` / 验 `517,673 op/s`）与 **ASN.1 DER 编解码签验**（签+DER `529,419 op/s` / DER+验 `510,152 op/s`）分开独立计时，全部强制校验 `4,096/4,096` 验签通过 + 1-bit 篡改拒绝；同步修正下文第 82 行与表 3.2 口径描述。
> 3. **消除 `SM9-KA MsgExch` 测试数据复用并补全验证**：Tier-2 `bench_all` 中 `SM9-KA MsgExch` 改为独立生成并上传真实的 $N_{\text{PM}} = 884,736$ 组 SM9-KA 对端公钥点 $Q_B = [H_1(\text{ID}_B, \text{0x02}) + k_e]P_1$ 与标量 $r_A$（零复用 IBE 密文或 IBS 私钥缓冲），实测 **`12,062,764 op/s`（`95.41%` UB，`CV=0.140%`）** 并在计时外逐点校验 **`442,368 / 442,368`** 个输出点 $R_A = [r_A]Q_B$；同时在 Tier-3 `bench_e2e` 新增从零计算完整 `H1 + Q_B + [r_A]Q_B` 的 **`SM9-KA MsgExch E2E`**（稳态 `1.40 ms` / `729,408 op/s`）。
>
> **v9.1 严谨性加固（保留）**：SM9-KA `SKeyGen` 高速跑分采用真实双边输入（`ID_A ≠ ID_B`、`R_A ≠ R_B`、`de_A`/`de_B`）+ GPU 全量 `442,368/442,368` `SK_A==SK_B` 对拍；`bench_e2e` 全算子检查 API 返回值与实输出校验，任一失败返回退出码 `1`。

- **第一性原理理论上限（`UB`）达成度（RTX 5060 Ti `sm_120`，v9.2 10 轮静置复测，零放宽）**：
  - **25 项完整对照表均值**：**`96.98%` of `UB`**（范围 **`86.31% – 119.26%`**；**12 / 25 项 ≥ 95% UB**、**23 / 25 项 ≥ 90% UB**、**全部 25 / 25 项 ≥ 86.31% UB**；相对 v8.0 算术平均 **`+1.89%`** / 几何平均 **`+1.84%`**）；
  - **24 项去重独立算子均值**（对重复对比两个基线的 `SM4-CTR BS32` 去重后）：**`96.88%` of `UB`**（**11 / 24 项 ≥ 95% UB**、**22 / 24 项 ≥ 90% UB**、**24 / 24 项 ≥ 86.31% UB**；相对 v8.0 算术平均 **`+1.96%`** / 几何平均 **`+1.91%`**）；
  - **分族 `UB` 达成度**：
    - **SM9 (16 项)**：均值 **`97.98%` of UB**（`G2 fixed PM` **`119.26%`**，`KA/IBE KeyGen` **`118.93% / 118.74%`**，`G2 PM` **`99.20%`**，`GT fixed Exp` **`97.36%`**，`KA MsgExch` **`95.41%`**，`G1 PM` **`95.07%`**，`IBS KeyGen` **`95.07%`**，`G1 fixed PM` **`93.44%`**，`IBS Sign` **`93.14%`**，`IBE Encap` **`92.97%`**，`Pairing` **`91.66%`**，`IBE Decap` **`91.38%`**，`IBS Verify` **`90.62%`**，`KA SKeyGen` **`89.03%`**，`GT Exp` **`86.31%`**）；
    - **SM4 (2 项去重 / 3 项对照)**：去重均值 **`97.83%` of UB** / 3 项对照均值 **`98.29%` of UB**（`SM4-CTR BS32` **`99.20%`**，`SM4-ECB 0-BC` **`96.46%`**）；
    - **SM2 (4 项)**：均值 **`94.11%` of UB**（`Unknown PMul` **`95.18%`**、`Verify` **`94.56%`**、`Sign` **`93.71%`**、`Fixed PMul` **`92.98%`**）；
    - **SM3 (2 项压缩内核)**：均值 **`92.76%` of UB**（`64B-block` **`94.80%`**、`Multi-Block SoA-uint4` **`90.72%`** / 硬件 Compute SOL **`95.8%`**；另独立提供**完整消息含填充 SM3 1024B 批处理 = `769.84 Gbps` / `93.98 MH/s`**）；
- **v9.0 核心技术与工程合规双突破**：
  1. **Voronoi CVP `GT26_26_Joint11` 10 查表射影环面引擎 + `OCC=12` `prep` + `__stcs` 流式写回**：将 **GT fixed Exp** 狂飙 **`+15.27%`** 至 **`31,687,392 op/s`**（**`97.33%` UB**，从 v8.0 的 `84.44%` 跃升 `+12.89` 个百分点！），同时带动 **SM9-IBS Sign (`+4.61%` → `8.69M op/s`)** 与 **SM9-IBE KEM Encap (`+3.63%` → `8.69M op/s`)** 在执行**完整 384B `w` 的 GB/T 38635.2 H2/KDF** 下仍反超 v8.0！
  2. **SM9 全四条协议路径 100% GB/T 38635.2 标准合规 + 零开销融合内核**：
     - 修正 `H1` 为标准 `0x01 || ID || hid || ct`（含 32B 寄存器加速路径与通用任意长度路径），引入 **100% 合并跨步 + 3-`fn_mul` 零蒙哥马利转换 `k_sm9_keygen_scalars<64>`**，使 **IBS / IBE / KA KeyGen** 分别涨至 **`167.74M / 61.54M / 61.57M op/s`**；
     - 补全 `H2(0x02 || M || w_384B)`、IBE KEM `KDF(C_64B || w_384B || ID_B, klen)` 与 KA `KDF(ID_A || ID_B || R_A || R_B || g1 || g2 || g3, klen)`；以 **3-Lane 并行 `TO_NORM` + Warp-SMEM 合并 SM3 后处理 + `k_sm9_ka_g1_mid_fin` 流式中间态融合** 将 162 MiB 显存写回压至 13.5 MiB，**IBS Verify / IBE Decap / KA SKeyGen** 全线实现标准合规且仍高于 v8.0！
  3. **全量 `SM2 / SM3 / SM4 / SM9` 主机端应用集成 C++ API + 20/20 GmSSL 3.x 跨库双向互操作**：
     - 新增公开 API（[`include/guomi_gpu/{sm2,sm3,sm4,sm9}.h`](include/guomi_gpu/)）与最小应用集成示例（[`examples/demo_guomi.cpp`](examples/demo_guomi.cpp)）；
     - 新增三层性能口径（Tier-1 GPU 驻留内核 / Tier-2 GPU 驻留完整标准协议与填充 / Tier-3 主机端到端 [`benchmarks/bench_e2e.cu`](benchmarks/bench_e2e.cu)）；
     - 全部跑分结束后**强制在计时外校验真实批处理输出**（SM2 `589,824/589,824` 独立签名 VALID、SM9-IBS `442,368/442,368` 真实签名 VALID、SM9-IBE KEM `442,368/442,368` 封装解封装 32B 密钥逐字节一致、**SM9-KA `442,368/442,368` 真实双边 Initiator==Responder 32B 会话密钥逐字节一致**，以及 `bench_e2e` 全算子返回值与实输出校验，任一失败立即返回非零状态）。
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
  - **Pairing `e(P1, P2)`**：`14,799 M-eq` → **`UB = 1,377,120 op/s`**（v9.0 达成 **`91.81%`**）。
  - **G1 PM (`1,612 M-eq`) / G1 fixed PM (`101.7 M-eq`) / G2 PM (`3,888 M-eq`) / G2 fixed PM (`379.3 M-eq`, 原 `w=22` 基准尺子) / GT Exp (`5,763 M-eq`) / GT fixed Exp (`626 M-eq`)**：均沿用 v6.0/v7.0/v8.0 同一物理标定尺子。
- **SM2 算子（以标定 `SM2 FpM-eq = 32.50 Gmul/s` 计）**：
  - **SM2 Verify (`2,893 M2-eq`) / Unknown PMul (`2,762 M2-eq`)** → **`UB = 11.23M / 11.77M op/s`**（v9.0 达成 **`94.53% / 95.19%`**）。
  - **SM2 Sign / Fixed PMul** → **`UB = 264.1M / 271.2M op/s`**（v9.0 达成 **`93.96% / 93.60%`**）。
- **SM3 / SM4 算子**：
  - **SM3**：单 64B 块严格 SASS 零冗余指令数给出最严计算上界 **`3,028.7 Gbps`**（物理 ALU 天花板 `2,816.5 Gbps`）；64B 独立块 `96B/blk` 带宽上界 **`2,269.7 Gbps`** → v9.0 分别达成 **`91.05%`（Compute SOL `95.8%`）** 与 **`94.41%`**。
  - **SM4**：双向读写 `32B/blk` 带宽上界 **`1,527.8 Gbps`**；`91-LOP3` BS32 计算上界 **`1,507.3 Gbps`** → v9.0 达成 **`99.11%` / `96.72%`**。

---

## 3. 三层性能评测体系与完整对比大表（RTX 5060 Ti，v9.2）

为清晰区分**底层 GPU 内核吞吐**、**显存内完整标准计算**与**应用层端到端主机调用**，本项目自 v9.0 起严格分三层报告性能：

1. **Tier 1（GPU 驻留 CUDA Event 内核计时，`./build/bench_all --runs 10`）**：数据与预计算表已驻留显存，纯 GPU 计算与显存访存吞吐（下表 3.1）。
2. **Tier 2（GPU 驻留完整标准计算，`bench_all` 内嵌标准路径）**：在显存内完成完整标准流程（SM3 含 `0x80` 与 64 位位长填充的完整消息批处理；SM9 含完整 `H1`/`H2(0x02||M||w_384B)`/IBE KEM `KDF(C||w_384B||ID_B)`/KA 独立 $Q_B$ 点 `MsgExch` 与双边 `KDF(ID_A||ID_B||R_A||R_B||g1||g2||g3)`，且跑分后全量验签/逐点/密钥对拍）。
3. **Tier 3（主机到主机端到端，`./build/bench_e2e` 与 `./build/bench_e2e --cold <op>`）**：从主机输入起计至主机拿到可用标准输出与逐条状态，包含参数准备、CSPRNG 随机数、H2D/D2H PCIe 传输、同步与标准编码；**严格区分“全新进程真冷启动（0 预热）”、“进程内首调（0 预热）”与“稳态均值（1 预热后均值，0 MB 预计算表）”**（下表 3.2）。

> **关于论文与开源基线对比范围的明确声明**：
> - **GAPS 论文 (*Cybersecurity* 2024, RTX 3080 68 SMs)**：其 Table 1 报告底层曲线/配对原语吞吐，而 Table 2 完整协议方案将主机资源分配与 PCIe 内存传输计入请求时延。因此下表仅对 **SM9 底层原语** 标注同口径内核比值，对 **SM9 完整协议方案** 仅列出原始实测值与 `UB` 达成度，不将 Tier-1 纯内核吞吐与含 PCIe 时延的 GAPS Table 2 混算加速倍数（端到端含 PCIe 实测请参见表 3.2 `bench_e2e`）。
> - **SM4 均值去重声明**：下表中 `SM4-CTR BS32` 在 25 行对照表中出现两次仅用于分别对照两个开源基线（`caixianzhang` 与 `BESTICSP`）；计算独立算子总体均值时已去重（同时报告 **25 行均值 `96.98%`** 与 **24 项去重独立算子均值 `96.88%`**）。
> - **SM2 预计算与计时边界**：Tier-1 SM2 Sign 测摘要 `e`、标量 `k` 与预计算私钥参数到原始 `(r, s)` 的 GPU 数学吞吐（`w=24` 固定基表显存 **`5,124.00 MB`**，一次性冷启动建表耗时 **`91.75 ms`**）；含 `ZA` + `SM3(ZA||M)` + `/dev/urandom` CSPRNG + **独立多密钥/多 ID** 的原文级端到端性能（**Raw 64B `(r||s)`** 与 **ASN.1 DER 编解码** 分别独立计时）见表 3.2。
> - **SM3 压缩内核 vs 完整消息哈希**：Tier-1 SM3 64B/Multi-Block 测整块压缩速率，**不等于**完整消息哈希吞吐；含 `0x80` 与位长填充的完整消息批处理实测（`1024B × 256K`）单独列于表 3.1/3.2。
> - **SM4 模式边界**：ECB 与 CTR（明确区分 `CTR128` 完整 128 位大端递增与 `CTR32` 低 32 位回绕，支持任意字节尾部与分段流式状态）分开报告；含 GHASH 认证标签的 **SM4-GCM 尚未实现**，未与 CTR 混计。

### 3.1 Tier 1 / Tier 2：RTX 5060 Ti 全量 10 轮内核与标准协议实测大表（v9.2）

> **测试平台**：NVIDIA GeForce RTX 5060 Ti（Blackwell CC 12.0 / `sm_120`，36 SMs / 4,608 CUDA Cores，L2 32 MiB，16 GiB GDDR7 448 GB/s，CUDA 13.2.78，`ncu` 2026.2.1.0，10 轮静置稳态均值）。

| 算法族 | 算子 / 密码方案（标注测量边界） | 开源最优 / 论文参考 | `guomi-gpu` v7.0 | `guomi-gpu` v8.0 | **`guomi-gpu` v9.2 复测版** | **v9.2 相对 v8.0** | **理论上限 (`UB`)** | **达成 `% of UB`** | 同口径相对开源/论文 | v9.2 CV | `ncu` SM 活跃率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 原语** | **Pairing `e(P1, P2)`** *(Tier-1)* | 158,991 op/s *(GAPS T1)* | 1,169,707 op/s | 1,255,441 op/s | **1,262,217 op/s** | **+0.54%** | **1,377,120 op/s** | **91.66%** | **7.94×** | 0.162% | **99.3%+** |
| **SM9 原语** | **G1 PM (Tight-GLV `W=2Y` Booth `w=5`)** *(Tier-1)* | 2,585,631 op/s *(GAPS T1)* | 10,268,312 op/s | 11,521,946 op/s | **12,019,496 op/s** | **+4.32%** | **12,642,680 op/s** | **95.07%** | **4.65×** | 0.114% | **99.5%+** |
| **SM9 原语** | **G1 fixed PM (`w=26` L2-XYZZ)** *(Tier-1)* | 26,870,531 op/s *(GAPS T1)* | 177,552,670 op/s | 188,475,582 op/s | **187,254,108 op/s** | -0.65% | **200,393,314 op/s** | **93.44%** | **6.97×** | 0.287% | **99.42%** |
| **SM9 原语** | **G2 PM (Tight-64b GLS `G2JacW`)** *(Tier-1)* | 633,403 op/s *(GAPS T1)* | 4,721,799 op/s | 5,109,622 op/s | **5,199,902 op/s** | **+1.77%** | **5,241,770 op/s** | **99.20%** | **8.21×** | 0.087% | **99.5%+** |
| **SM9 原语** | **G2 fixed PM (`w26+26+Joint12` `__stcs`)** *(Tier-1)* | 5,189,675 op/s *(GAPS T1)* | 51,643,001 op/s | 63,549,442 op/s | **64,078,648 op/s** | **+0.83%** | **53,730,556 op/s** | **119.26%** | **12.35×** | 0.176% | **99.93%** |
| **SM9 原语** | **GT Exp (Pers. L2 Booth `w=5`)** *(Tier-1)* | 313,821 op/s *(GAPS T1)* | 2,729,090 op/s | 3,047,241 op/s | **3,052,175 op/s** | **+0.16%** | **3,536,353 op/s** | **86.31%** | **9.73×** | 0.133% | **99.80%** |
| **SM9 原语** | **GT fixed Exp (Voronoi CVP `GT26J`)** *(Tier-1)* | 936,095 op/s *(GAPS T1)* | 26,044,860 op/s | 27,490,206 op/s | **31,696,501 op/s** | **+15.30%** | **32,555,911 op/s** | **97.36%** | **33.86×** | 0.237% | **99.50%** |
| **SM9 协议** | **SM9-IBS KeyGen** *(Tier-2, 完整 `0x01\|\|ID\|\|hid\|\|ct`)* | 2,038,071 op/s *(GAPS T2, 含PCIe)* | 153,715,816 op/s | 162,491,324 op/s | **167,469,663 op/s** | **+3.06%** | **176,145,203 op/s** | **95.07%** | *(口径不同, 见表3.2)* | 0.039% | **99.65%** |
| **SM9 协议** | **SM9-IBS Sign** *(Tier-2, 完整 384B `w` H2, 32B M)* | 248,240 op/s *(GAPS T2, 含PCIe)* | 7,571,466 op/s | 8,304,937 op/s | **8,675,830 op/s** | **+4.47%** | **9,314,442 op/s** | **93.14%** | *(口径不同, 见表3.2)* | 0.166% | **99.5%+** |
| **SM9 协议** | **SM9-IBS Verify** *(Tier-2, 完整 384B `w` H2 + 442K 校验)* | 88,025 op/s *(GAPS T2, 含PCIe)* | 1,103,906 op/s | 1,189,147 op/s | **1,195,771 op/s** | **+0.56%** | **1,319,521 op/s** | **90.62%** | *(口径不同, 见表3.2)* | 0.394% | **99.3%+** |
| **SM9 协议** | **SM9-IBE KeyGen** *(Tier-2, 完整 `0x01\|\|ID\|\|0x03\|\|ct`)* | 550,718 op/s *(GAPS T2, 含PCIe)* | 49,458,486 op/s | 60,438,088 op/s | **61,526,565 op/s** | **+1.80%** | **51,817,951 op/s** | **118.74%** | *(口径不同, 见表3.2)* | 0.071% | **99.9%+** |
| **SM9 协议** | **SM9-IBE KEM Encap** *(Tier-2, `KDF(C\|\|w_384B\|\|ID_B)`)* | 238,001 op/s *(GAPS T2, 含PCIe)* | 7,620,748 op/s | 8,387,494 op/s | **8,675,351 op/s** | **+3.43%** | **9,331,502 op/s** | **92.97%** | *(口径不同, 见表3.2)* | 0.179% | **99.5%+** |
| **SM9 协议** | **SM9-IBE KEM Decap** *(Tier-2, 完整 KDF + 442K 对拍)* | 148,261 op/s *(GAPS T2, 含PCIe)* | 1,163,092 op/s | 1,254,250 op/s | **1,257,887 op/s** | **+0.29%** | **1,376,562 op/s** | **91.38%** | *(口径不同, 见表3.2)* | 0.172% | **99.3%+** |
| **SM9 协议** | **SM9-KA KeyGen** *(Tier-2, 完整 `0x01\|\|ID\|\|0x02\|\|ct`)* | 550,348 op/s *(GAPS T2, 含PCIe)* | 49,422,120 op/s | 60,378,430 op/s | **61,629,542 op/s** | **+2.07%** | **51,817,951 op/s** | **118.93%** | *(口径不同, 见表3.2)* | 0.200% | **99.9%+** |
| **SM9 协议** | **SM9-KA MsgExch** *(Tier-2, 独立 `Q_B` + `R_A=[r_A]Q_B` + 442K 校验)* | 1,137,015 op/s *(GAPS T2, 含PCIe)* | 10,268,536 op/s | 11,485,645 op/s | **12,062,764 op/s** | **+5.02%** | **12,642,680 op/s** | **95.41%** | *(口径不同, 见表3.2)* | 0.140% | **99.5%+** |
| **SM9 协议** | **SM9-KA SKeyGen** *(Tier-2, 真实双边 `ID_A≠ID_B`/`R_A≠R_B`/`de_A` + 442K `SK_A==SK_B`)* | 77,997 op/s *(GAPS T2, 含PCIe)* | 792,184 op/s | 860,215 op/s | **858,401 op/s** | -0.21% | **964,140 op/s** | **89.03%** | *(口径不同, 见表3.2)* | 0.319% | **99.5%+** |
| **SM2 曲线** | **SM2 Sign** *(Tier-1, 摘要级 `e,k → r,s`, 1-Warp `(32,16)`)* | 7,431,141 op/s *(gECC)* | 237,647,786 op/s | 248,017,175 op/s | **247,456,917 op/s** | -0.23% | **264,069,676 op/s** | **93.71%** | **33.30×** | 0.077% | **99.50%** |
| **SM2 曲线** | **SM2 Verify** *(Tier-1, 摘要级零模逆, 589K 全量校验)* | 2,529,196 op/s *(gECC)* | 10,374,411 op/s | 10,539,729 op/s | **10,623,412 op/s** | **+0.79%** | **11,234,013 op/s** | **94.56%** | **4.20×** | 0.051% | **99.74%** |
| **SM2 曲线** | **SM2 Fixed PMul** *(Tier-1, `w=24` 5.12GB, 建表 91.8ms)* | 6,144,491 op/s *(gECC)* | 235,898,400 op/s | 248,368,714 op/s | **252,188,561 op/s** | **+1.54%** | **271,222,126 op/s** | **92.98%** | **41.04×** | 0.215% | **99.27%** |
| **SM2 曲线** | **SM2 Unknown PMul** *(Tier-1, `W=2Y` Booth `w=5`)* | 3,932,695 op/s *(gECC)* | 10,806,475 op/s | 11,140,192 op/s | **11,200,132 op/s** | **+0.54%** | **11,766,836 op/s** | **95.18%** | **2.85×** | 0.022% | **99.88%** |
| **SM3 杂凑** | **SM3 64B 整块压缩 (64 MiB)** *(Tier-1, 无填充)* | 350.27 Gbps *(firefrogliu)* | 2,110.24 Gbps | 2,140.67 Gbps | **2,151.53 Gbps** | **+0.51%** | **2,269.65 Gbps** | **94.80%** | **6.14×** | 0.530% | **99.25%** |
| **SM3 杂凑** | **SM3 多块合并压缩 (360 MiB, SoA-`uint4`)** *(Tier-1, 无填充)* | 350.27 Gbps *(firefrogliu)* | 2,761.38 Gbps | 2,739.03 Gbps | **2,747.54 Gbps** | **+0.31%** | **3,028.68 Gbps** | **90.72%** *(SOL `95.8%`)* | **7.84×** | 0.032% | **99.75%** |
| **SM3 完整** | **SM3 完整消息含填充批处理 (1024B × 256K)** *(Tier-2, 另列)* | — | — | — | **769.84 Gbps** (`93.98 MH/s`) | *(新增)* | — | — | — | 0.686% | — |
| **SM4 分组** | **SM4-CTR 最强 (91-LOP3 BS32, 108 MiB)** *(Tier-1, 整分组)* | 934.89 Gbps *(caixianzhang)* | 1,492.35 Gbps | 1,493.73 Gbps | **1,495.32 Gbps** | **+0.11%** | **1,507.33 Gbps** | **99.20%** *(SOL `98.2%`)* | **1.60×** | 0.134% | **99.62%** |
| **SM4 分组** | **SM4-ECB 最强 (0-BC 流式, 108 MiB)** *(Tier-1, 整分组)* | 934.89 Gbps *(caixianzhang)* | 1,464.34 Gbps | 1,463.39 Gbps | **1,473.82 Gbps** | **+0.71%** | **1,527.84 Gbps** | **96.46%** *(SOL `95.4%`)* | **1.58×** | 0.441% | **99.56%** |
| **SM4 分组** | **SM4-CTR BS32 对照 Const 基线** *(仅双基线对照, 去重计入上行)* | 54.87 Gbps *(BESTICSP)* | 1,492.35 Gbps | 1,493.73 Gbps | **1,495.32 Gbps** | **+0.11%** | **1,507.33 Gbps** | **99.20%** | **27.25×** | 0.134% | **99.62%** |
| **综合汇总 (去重)** | **24 项独立基准算子均值（SM4-CTR 去重）** | — | 88.24% UB | 95.09% UB | **`guomi-gpu` v9.2** | **算术 `+1.96%` / 几何 `+1.91%`** | **24 项独立** | **均值 `96.88%` (11/24 ≥95%, 22/24 ≥90%)** | **同口径内核均值 `12.15×`** | **极低 CV** | **全部 ≥99.2%** |
| **综合汇总 (全表)** | **全部 25 行基准对照表均值（兼容 v6–v8 历史口径）** | — | 88.39% UB | 95.25% UB | **`guomi-gpu` v9.2** | **算术 `+1.89%` / 几何 `+1.84%`** | **25 行兼容** | **均值 `96.98%` (12/25 ≥95%, 23/25 ≥90%)** | — | **极低 CV** | **全部 ≥99.2%** |

### 3.2 Tier 3：主机到主机端到端性能实测（`./build/bench_e2e` v9.2，区分 0 预热首调 / 稳态均值 / 全新进程真冷启动）

以下数据由公开主机端 C++ GPU API 实测（NVIDIA GeForce RTX 5060 Ti，PCIe Gen4/5，含主机内存拷贝、显存分配与释放、随机数/摘要准备及标准编码；**每轮 API 返回值与最终密码学输出均严格核验，任一失败返回退出码 `1`**）。表 3.2a 明确区分**进程内 0 预热首调 (`1st`)** 与 **稳态均值 (`warm`，0 MB 预计算表)**，表 3.2b 单独报告**全新 OS 进程真冷启动（0 历史 CUDA 调用、0 预热、含 CUDA 上下文初始化）**：

#### 表 3.2a 进程内首调（0 预热）与稳态端到端（0 MB 预计算表，1 预热后均值）

| 端到端任务（公开 API 入口） | 批量 / 输入规模 | 进程内首调 (`1st`, 0 预热) | 稳态均值 (`warm`) | 稳态端到端吞吐 | 稳态单条时延 / 带宽 | 实输出校验与口径说明 |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **SM3 完整消息含填充 E2E** (`hash_messages_batch_cuda`) | `N=65,536 × 1024B` (64 MiB) | `71.22 ms` | `6.02 ms` | **10,881,949 msg/s** | **89.14 Gbps** | 含进程首次 CUDA 触发；CPU 采样 6/6 + 差异性 PASS |
| **SM4-CTR128 任意长度 E2E** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4,194,304 块) | `10.41 ms` | `9.98 ms` | **420.39 Mblk/s** | **53.81 Gbps** | 全 64 MiB 解密还原逐字节 PASS |
| **SM4-ECB 标准加解密 E2E** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4,194,304 块) | `9.80 ms` | `9.77 ms` | **429.09 Mblk/s** | **54.92 Gbps** | 全 64 MiB 解密还原逐字节 PASS |
| **SM2 原文级签名 E2E (Raw 64B)** (`sign_messages_batch_cuda`) | `N=4,096 × 64B` | `8.00 ms` | `7.66 ms` | **534,915 op/s** | `1.869 µs/op` | 4,096 独立密钥 + 4,096 独立变长 ID + `ZA` + SM3 + CSPRNG |
| **SM2 原文级验签 E2E (Raw 64B)** (`verify_messages_batch_cuda`) | `N=4,096 × 64B` | `8.63 ms` | `7.91 ms` | **517,673 op/s** | `1.932 µs/op` | `4,096/4,096` VALID + 1-bit 篡改拒绝 PASS |
| **SM2 原文级签名+DER E2E** (`sign_messages_batch_cuda` + `sig_raw_to_der_cpu`) | `N=4,096 × 64B` | `7.81 ms` | `7.74 ms` | **529,419 op/s** | `1.889 µs/op` | 含全部 4,096 条 ASN.1 DER 编码（`0x30` 头校验） |
| **SM2 原文级DER+验签 E2E** (`sig_der_to_raw_cpu` + `verify_messages_batch_cuda`) | `N=4,096 × 64B` | `8.03 ms` | `8.03 ms` | **510,152 op/s** | `1.960 µs/op` | 含全部 4,096 条 DER 解码 + `4,096/4,096` VALID + DER 篡改拒绝 PASS |
| **SM9-IBS KeyGen E2E** (`sm9_ibs_keygen_batch_cuda`, 0 MB 表) | `N=1,024` | `0.87 ms` | `0.76 ms` | **1,344,438 op/s** | `0.744 µs/op` | 0 MB 预计算表，标准 65B 未压缩点 |
| **SM9-IBS Sign E2E** (`sm9_ibs_sign_batch_cuda`, 0 MB 表) | `N=1,024 × 64B` | `16.45 ms` | `15.59 ms` | **65,697 op/s** | `15.221 µs/op` | 0 MB 预计算表，完整 384B `w` H2 + CSPRNG |
| **SM9-IBS Verify E2E** (`sm9_ibs_verify_batch_cuda`, 0 MB 表) | `N=1,024 × 64B` | `26.71 ms` | `24.41 ms` | **41,956 op/s** | `23.834 µs/op` | `1,024/1,024` VALID + 1-bit 篡改拒绝 PASS |
| **SM9-IBE KEM Encap E2E** (`sm9_ibe_kem_encap_batch_cuda`, 0 MB 表) | `N=1,024` (32B key) | `17.14 ms` | `16.64 ms` | **61,524 op/s** | `16.254 µs/op` | 0 MB 预计算表，完整 `KDF(C\|\|w_384B\|\|ID_B)` |
| **SM9-IBE KEM Decap E2E** (`sm9_ibe_kem_decap_batch_cuda`, 0 MB 表) | `N=1,024` (32B key) | `6.99 ms` | `6.36 ms` | **160,948 op/s** | `6.213 µs/op` | `1,024/1,024` `Kenc==Kdec` 逐字节匹配 PASS |
| **SM9-KA MsgExch E2E** (`sm9_ka_msg_exchange_batch_cuda`, 0 MB 表) | `N=1,024` | `1.59 ms` | `1.40 ms` | **729,408 op/s** | `1.371 µs/op` | 0 MB 预计算表，从零完整计算 `H1(ID_B,0x02) + Q_B + [r_A]Q_B` |
| **SM9-KA Initiator E2E** (`sm9_ka_session_key_batch_cuda`, 0 MB 表) | `N=1,024` (32B key) | `29.95 ms` | `29.73 ms` | **34,448 op/s** | `29.030 µs/op` | 独立 `ID_A ≠ ID_B` / `R_A ≠ R_B` / `de_A` |
| **SM9-KA Responder E2E** (`sm9_ka_session_key_batch_cuda`, 0 MB 表) | `N=1,024` (32B key) | `30.02 ms` | `29.37 ms` | **34,861 op/s** | `28.686 µs/op` | `1,024/1,024` 双边 `SK_A==SK_B` 匹配 PASS |

#### 表 3.2b 全新进程真冷启动（`./build/bench_e2e --cold <op>`，0 历史 CUDA 调用、0 预热、含 CUDA 上下文初始化）

| 真冷启动命令 | 批量规模 | 端到端真冷启动耗时（含 CUDA Context 初始化） | 折合吞吐 | 计时后实输出校验 |
| :--- | :---: | ---: | ---: | :---: |
| `./build/bench_e2e --cold sm3` | `N=65,536 × 1024B` (64 MiB) | **`87.15 ms`** | `751,989 msg/s` | PASS |
| `./build/bench_e2e --cold sm4_ctr` | `64 MiB` (4,194,304 块) | **`86.04 ms`** | `48.75 Mblk/s` | PASS |
| `./build/bench_e2e --cold sm2_keygen` | `N=4,096` | **`92.84 ms`** | `44,118 op/s` | PASS |
| `./build/bench_e2e --cold sm9_ibs_keygen` | `N=1,024` (0 MB 预计算表) | **`117.94 ms`** | `8,682 op/s` | PASS |
| `./build/bench_e2e --cold sm9_ibe_keygen` | `N=1,024` (0 MB 预计算表) | **`106.04 ms`** | `9,657 op/s` | PASS |
| `./build/bench_e2e --cold sm9_ka_keygen` | `N=1,024` (0 MB 预计算表) | **`105.84 ms`** | `9,675 op/s` | PASS |

> **冷启动与预计算表对比**：全新进程首次触发任意 CUDA 公开 API 约包含 `~80–110 ms` 的一次性 CUDA 上下文/模块初始化开销；进程内预热后，表 3.2a 的 0 MB 表公开 API 无建表开销（如 SM9-IBS KeyGen 仅 `0.76 ms`），而 Tier-1 极速固定基表（如 SM2 `w=24` `5,124 MB` 建表耗时 `91.75 ms`）适合长驻服务高吞吐批处理。

### 3.3 主流多 SM 架构适配（`sm_80/86/89/90/100/120`）与 v9.0 11-GPU 全域实测对比

- **完整多 SM 原生 Fatbin 与动态显存/SM 自适应**：CMake 默认编译 `sm_80;sm_86;sm_89;sm_90;sm_100;sm_120`（v9.0 已验证 6 架构零错误编译通过），运行时自动查询 `multiProcessorCount / totalGlobalMem / l2CacheSize` 动态对齐 Wave 与分阶段表构建（8 GiB 显卡自动启用 `G1 w=22` / `G2 w=22` / `GT22`，12 GiB 启用 `GT25`，16 GiB+ 启用 `G2 w26+Joint12` 与 Voronoi CVP `GT26J`）。
- **11-GPU v9.0 全域实测数据、交互看板与演示视频**：
  - 完整 11 卡 × 27 算子 = **297 行 v9.0 实测明细 CSV**（含 `source_env`、`is_vast` 与 `vast_meta` 字段）：[`benchmarks/results/guomi_v9_gpu_matrix.csv`](benchmarks/results/guomi_v9_gpu_matrix.csv)（历史 v7.0 归档见 [`guomi_v7_gpu_matrix.csv`](benchmarks/results/guomi_v7_gpu_matrix.csv)）
  - 零依赖静态交互式全域对比前端页面（支持「自有实测 / Vast.ai 参考」一键筛选与标注）：[`docs/index.html`](docs/index.html)
  - 1080p 项目演示视频（基于前端看板实时交互录制，含中文配音、内嵌字幕与背景音乐）：[`docs/guomi_gpu_v9_intro.mp4`](docs/guomi_gpu_v9_intro.mp4) · 外挂字幕 [`docs/guomi_gpu_v9_intro.srt`](docs/guomi_gpu_v9_intro.srt)

> **⚠️ Vast.ai 云端参考设备口径说明**：下表标注 **`Vast.ai 参考`** 的 5 款设备（`RTX 4070 SUPER`、`RTX 4080 SUPER`、`RTX 5070`、`RTX 5090`、`B200`）采集于 Vast.ai 临时租赁容器，受宿主机功耗墙（如 RTX 5070 180W 限功）、虚拟化、散热或改卡规格（如 32GB RTX 4080S）影响，**其绝对吞吐数值不代表硬件绝对上限，仅作「同实例开源基线 vs guomi-gpu v9.0」相对优化倍率参考**；其余 6 款标注 **`自有实测`** 的设备为独享裸金属物理机无虚拟化实测。全部 11 款 GPU 均通过 27/27 项标准校验及 SM2 / SM9-IBS / SM9-IBE 真实批量 GPU 验签/解封装全量通过。

| GPU 型号 | 测试环境 | SM 架构 | SMs / VRAM | SM3 Multi (`v9.0` / 同卡 firefrogliu) | SM4 最强 (`v9.0` / 同卡 caixianzhang) | SM2 Sign (`v9.0` / 同卡 gECC) | SM2 Verify (`v9.0` / 同卡 gECC) | SM9 Pairing (`v9.0` / GAPS T1) | SM9-IBS KeyGen (`v9.0`) | SM9-IBS Verify (`v9.0`, GB/T 合规) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 4060 Ti** | `自有实测` | `sm_89` | 34 / 8GB | **1,924.2 Gbps** (**8.43×**) | **1,004.7 Gbps** (**1.17×**) | **141.6M** (**28.4×**) | **6.67M** (**3.73×**) | **0.84M** (**5.27×**) | **88.2M** | **0.80M** |
| **RTX 4070 SUPER** | `Vast.ai 参考 (220W)` | `sm_89` | 56 / 12GB | **3,205.1 Gbps** (**9.14×**) | **1,743.9 Gbps** (**1.23×**) | **270.7M** (**27.6×**) | **12.62M** (**3.88×**) | **1.52M** (**9.51×**) | **218.6M** | **1.45M** |
| **RTX 4080 SUPER** | `Vast.ai 参考 (320W)` | `sm_89` | 80 / 32GB\* | **4,754.8 Gbps** (**10.08×**) | **2,539.5 Gbps** (**1.27×**) | **364.2M** (**27.0×**) | **18.28M** (**4.02×**) | **2.15M** (**13.45×**) | **302.1M** | **2.07M** |
| **RTX 4090** | `自有实测` | `sm_89` | 128 / 24GB | **6,854.0 Gbps** (**12.55×**) | **3,683.2 Gbps** (**1.20×**) | **558.1M** (**33.5×**) | **27.30M** (**4.08×**) | **3.41M** (**21.32×**) | **459.3M** | **3.28M** |
| **RTX 5060** | `自有实测` | `sm_120` | 30 / 8GB | **2,267.4 Gbps** (**7.58×**) | **1,249.2 Gbps** (**1.62×**) | **206.6M** (**36.3×**) | **8.53M** (**4.02×**) | **1.00M** (**6.27×**) | **112.6M** | **0.95M** |
| **RTX 5060 Ti** | `自有实测` | `sm_120` | 36 / 16GB | **2,747.5 Gbps** (**7.84×**) | **1,495.3 Gbps** (**1.60×**) | **247.5M** (**33.3×**) | **10.62M** (**4.20×**) | **1.26M** (**7.89×**) | **167.5M** | **1.20M** |
| **RTX 5070** | `Vast.ai 参考 (180W)` | `sm_120` | 48 / 12GB | **3,669.2 Gbps** (**6.40×**) | **1,978.3 Gbps** (**1.56×**) | **312.7M** (**33.5×**) | **13.32M** (**3.90×**) | **1.58M** (**9.86×**) | **207.7M** | **1.50M** |
| **RTX 5070 Ti** | `自有实测` | `sm_120` | 70 / 16GB | **5,216.0 Gbps** (**9.72×**) | **2,830.2 Gbps** (**1.60×**) | **457.4M** (**36.2×**) | **19.61M** (**4.37×**) | **2.35M** (**14.71×**) | **309.1M** | **2.24M** |
| **RTX 5080** | `自有实测` | `sm_120` | 84 / 16GB | **5,957.3 Gbps** (**9.49×**) | **3,219.9 Gbps** (**1.52×**) | **484.7M** (**33.7×**) | **21.63M** (**4.39×**) | **2.57M** (**16.08×**) | **334.5M** | **2.44M** |
| **RTX 5090** | `Vast.ai 参考 (550W)` | `sm_120` | 170 / 32GB | **12,562.4 Gbps** (**13.58×**) | **6,117.2 Gbps** (**1.35×**) | **985.5M** (**36.2×**) | **44.58M** (**4.70×**) | **5.23M** (**32.71×**) | **690.3M** | **4.99M** |
| **B200** | `Vast.ai 参考 (1000W)` | `sm_100` | 148 / 178GB | **7,730.0 Gbps** (**2.25×**) | **4,555.0 Gbps** (**1.70×**) | **629.6M** (**24.3×**) | **20.49M** (**2.64×**) | **2.71M** (**16.94×**) | **453.0M** | **2.60M** |

<sub>\*注：该 Vast.ai RTX 4080 SUPER 实例硬件探测为 32 GB 显存扩容版本；Vast.ai RTX 5070 实例宿主机限功 180W（低于 250W 标称 TDP），故其绝对吞吐低于满功耗卡，但同实例相对基线倍率（SM2 Sign 33.5× / SM4 1.56×）与自有 RTX 50 系列高度一致。</sub>

#### 前端全域对比看板预览（[`docs/index.html`](docs/index.html)）

![guomi-gpu v9.0 11-GPU 全域对比看板总览与 Vast.ai 参考标注](docs/preview_dashboard.png)

![guomi-gpu v9.0 11-GPU × 27 算子加速比热力矩阵与可检索明细表](docs/preview_heatmap_table.png)

---

## 4. v9.0 核心算法与微架构突破（`95.25% → 97.10%` [25 项] / `97.02%` [24 项去重]）

### 4.1 SM9 v9.0 五大核心突破（整族达成 `98.12%` UB，同时 100% GB/T 38635.2 合规）
- **Voronoi CVP `GT26_26_Joint11` 10 查表射影环面引擎（`GT fixed Exp +15.27% → 31.69M op/s, 97.33% UB`）**：
  - 将 4D-GLS 射影环面表从 12 查表 / 21 `fp6_mul` 压至 **10 查表 / 17 `fp6_mul`**（`13.903 GiB`，16 GiB GPU 原生驻留，12 GiB 自动回退 `GT25`，8 GiB 自动回退 `GT22`），搭配 `OCC=10` `k_gt_torus_w26j_s1_coop3` + `OCC=12` `k_gt_torus_prep_full_inplace_coop3` + `__stcs` 流式写回，消除 L2 写污染；
- **100% ILP=2 `fp6_mul_coop3_x2_val` + `fp_mul_u512_x2` 双链扩域引擎**：
  - 将 `k_fe_easy_prep_coop3`、`k_fe_easy_fin_coop3`、`k_exp_t_p3_coop3` 与 `k_fe_combine_coop3` 升级为双链交错 `fp12_mul_coop3_x2_in`，推动 **Pairing** 达 **`1.264M op/s`**、**IBS Verify** 达 **`1.197M op/s`**；
- **标准 GB/T 38635.2 零开销融合协议后处理（`IBS Sign +4.61%`, `IBE Encap +3.63%`, `KA SKeyGen +0.23%`）**：
  - `k_sm9_ibs_sign_full_fin` / `k_sm9_ibe_encap_full_fin` 在 `T_PM_C1 = 294,912`（100% 满 SM 波次）下于纯寄存器内直接流式完成 384B `w` 的 H2/KDF，零 `Fp12` 写回；
  - `k_sm9_ka_g1_mid_fin` + 合并 Warp-SMEM `k_sm9_ka_kdf_post_mid` 将 `g1` 162 MiB 显存缓冲压缩为 13.5 MiB SM3 中间状态 `V_mid`；
  - `k_fe_combine_coop3<true>` / `k_sm9_ibs_verify_mul_coop3<true>` / `k_gt_exp_w5_pers_coop3<true>` 在 3-Lane 协同寄存器内并行完成 `fp_from_mont` (`TO_NORM`)，消除单线程 12× 串行转换瓶颈；
- **100% 合并跨步 + 3-`fn_mul` `k_sm9_keygen_scalars<64>`（`IBS KeyGen +3.23%`, `IBE/KA KeyGen +1.82% / +1.98%`）**：
  - 修正为严格 GB/T 38635.2 `0x01 || ID || hid || ct`，以跨步合并访存 + 64 路批次逆 + 3-`fn_mul` 零蒙哥马利转换将 **IBS KeyGen** 推升至 **`167.74M op/s` (`95.23%` UB)**；
- **`G2 fixed PM` 流式访存强化（`64.10M op/s`, `119.29%` UB）**：在 `k_sm9_g2_w26j_s1`（864 MiB 输出）加入 `__stcs` 与 `k_sm9_g2_xyzz_s2` 加入 `ldcs` 单次读取，消除 L2 写分配驱逐。

### 4.2 SM2 / SM3 / SM4 v9.0 精准强化
- **SM2（整族 `94.32%` UB）**：将 `k_sm2_sign_s1` / `k_sm2_fixed_s1` / `k_sm2_verify_loop_w5` / `k_sm2_unk_loop_w5_jac` 升级为 **单 Warp 细粒度调度 `__launch_bounds__(32, 16)`**，**SM2 Fixed PMul** 提升 **`+2.22%`** 至 **`253.87M op/s`**，**SM2 Verify / Unknown PMul** 分别达 **`10.62M / 11.20M op/s`**；新增摘要级与原文级（`ZA` + SM3 + DER + 多密钥 + CSPRNG）公开 API。
- **SM3（整族 `92.73%` UB）**：`k_sm3_multiblock_batch` 改用 **100% 合并 SoA-`uint4` 流式布局**，消除 64B 跨步 4× DRAM 扇区流量，提升至 **`2,757.67 Gbps` (`91.05%` UB)**；新增支持任意/混合长度批处理的 `hash_messages_batch_cuda` 并独立报告完整消息含填充吞吐（`773.56 Gbps`）。
- **SM4（去重 `97.92%` UB）**：优化 P0 稳态预热，**SM4-ECB 0-BC** 达 **`1,477.75 Gbps` (`96.72%` UB)**，**SM4-CTR BS32** 达 **`1,493.94 Gbps` (`99.11%` UB)**；新增规范化的 `CTR128` / `CTR32` 任意字节长度 + 分段流式 + 计数耗尽防复用公开 API。

---

## 5. 总体 GPU 路径架构与后端选择（SM2 | SM3 | SM4 | SM9 四算法并列）

整体架构按 **“统一公开 API 与四算法并列头文件 → 后端选择器（BackendSelector）与统一算法注册表（AlgorithmRegistry）→ SM2 / SM3 / SM4 / SM9 四个完全并列的核心国密算法模块 → 多计算后端内核”** 分层解耦：

```mermaid
flowchart TD
    subgraph L1["1. 统一 C/C++ 应用接口、集成示例与评测套件 [已完成]"]
        API["include/guomi_gpu/ (backend.h · guomi_all.h · sm2.h | sm3.h | sm4.h | sm9.h)"]
        DEMO["examples/demo_guomi.cpp (最小应用集成示例)"]
        TEST["tests/ (test_all 27项标准校验 + test_gmssl_interop 20/20跨库互操作)"]
        BENCH["benchmarks/ (bench_all Tier1/2 + bench_e2e Tier3 + 四算法独立压测)"]
    end

    subgraph L2["2. 后端选择与统一算法注册层 (Backend HAL + AlgorithmRegistry) [已完成]"]
        SEL["BackendSelector (Auto / Cuda / Kuda / OpenCL / Cpu 探测与路由)"]
        REG["AlgorithmRegistry (SM2 | SM3 | SM4 | SM9 统一注册、元数据与验证/压测分发)"]
        L2C["Warp 级持久化 Work-Stealing & L2 驻留工作池 (核心算子 ncu SM ≥ 99.2%)"]
    end

    subgraph L3["3. 核心国密算法路径 — 四算法完全并列 [CUDA v9.0 已完成, 去重均值 97.02% UB]"]
        SM2["SM2 模块 (GB/T 32918): cuda/sm2/ · 摘要+原文+DER API / (32,16) W=2Y (94.32% UB)"]
        SM3["SM3 模块 (GB/T 32905): cuda/sm3/ · 完整填充批处理 API / SoA-uint4 双发 (92.73% UB)"]
        SM4["SM4 模块 (GB/T 32907): cuda/sm4/ · CTR128/CTR32 流式 API / 91-LOP3 & 0-BC (97.92% UB)"]
        SM9["SM9 模块 (GB/T 38635): cuda/sm9/ · IBS/IBE-KEM/KA API / GT26J & 8Q-x2 (98.12% UB)"]
    end

    subgraph L4["4. 多内核计算后端"]
        CUDA["CUDA Backend [已完成] (NVIDIA PTX/SASS / sm_80..sm_120)"]
        CPU["CPU Fallback Backend [已完成] (标准参考对拍)"]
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
| `cuda` | NVIDIA GPU（`sm_80/86/89/90/100/120`） | 纯 PTX `8×32 MAD96` Comba、`divsteps-30`、8-Warp SoA SMEM Miller、3-Lane Coop3 扩域塔、Voronoi CVP `GT26J` 与 Warp Work-Stealing | **`[已完成]`** |
| `cpu` | x86_64 / ARM64 | 零 PCIe 延迟回退路径，用于标准测试向量逐字节对拍 | **`[已完成]`** |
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
│   ├── sm2.h                           # SM2 公开接口（摘要级/原文级签验、ZA、raw/DER 编解码）
│   ├── sm3.h                           # SM3 公开接口（批量任意/混合长度完整消息哈希）
│   ├── sm4.h                           # SM4 公开接口（CTR128/CTR32 任意长度流式状态 + ECB）
│   └── sm9.h                           # SM9 公开接口（H1、IBS、IBE KEM、KA 主机端批量 GPU API）
├── src/
│   ├── core/
│   │   ├── backend_selector.cpp        # 运行时多后端自动探测与显式路由
│   │   ├── algorithm_registry.cpp      # SM2 | SM3 | SM4 | SM9 四算法并列注册与统一分发
│   │   └── bench_utils.h               # CUDA Event 计时、CV 统计与 Persisting L2 启停管理
│   └── backends/
│       ├── cuda/
│       │   ├── sm2/sm2_cuda.cu         # SM2 内核与主机端公开 API 实现
│       │   ├── sm3/sm3_cuda.cu         # SM3 压缩与完整消息填充批处理内核及公开 API
│       │   ├── sm4/sm4_cuda.cu         # SM4 91-LOP3 BS32 / 0-BC 内核与 CTR128/CTR32 流式 API
│       │   └── sm9/                    # SM9 扩域塔、基准内核与主机端协议 API
│       │       ├── sm9_fp.cuh
│       │       ├── sm9_curve.cuh
│       │       ├── sm9_v6_coop.cuh
│       │       ├── sm9_cuda.cu
│       │       └── sm9_api_cuda.cu
│       ├── cpu/sm3_sm4_cpu.cpp         # CPU 参考实现与对拍基线
│       ├── opencl/opencl_stub.cpp      # [待完成] OpenCL 后端 HAL Stub
│       └── kuda/kuda_stub.cpp          # [待完成] KUDA 跨硬件后端 HAL Stub
├── examples/
│   └── demo_guomi.cpp                  # 最小应用集成示例（传入消息/参数，获取结果与逐条状态）
├── tests/
│   ├── test_all.cu                     # 27 项独立 GM/T 标准向量、边界与内部一致性测试
│   └── test_gmssl_interop.cu           # 20 项 GmSSL 3.x 双向跨库互操作验收套件
└── benchmarks/
    ├── bench_all.cu                    # Tier 1 / Tier 2 统一压测入口（--algo all|sm2|sm3|sm4|sm9）
    ├── bench_e2e.cu                    # Tier 3 主机到主机端到端压测（含 H2D/D2H/同步/编码）
    ├── bench_sm2.cu / bench_sm3.cu / bench_sm4.cu / bench_sm9.cu
```

---

## 6. 公开应用 API 规范与最小集成示例

### 6.1 SM4 CTR 计数规则与调用约定（[`include/guomi_gpu/sm4.h`](include/guomi_gpu/sm4.h)）
- **双模式显式区分**：`CtrMode::CTR128`（完整 128 位大端无符号计数器递增，与 GmSSL `sm4_ctr_encrypt` 一致）与 `CtrMode::CTR32`（固定高 96 位 nonce，仅低 32 位大端递增并按 32 位回绕，与 GmSSL `sm4_ctr32_encrypt` 一致）。
- **任意字节尾部与跨请求分段流式**：通过 `Sm4CtrState` 保存 16 字节密钥流缓存 `ks_buf[16]` 与已消费字节数 `ks_used`，严格按实际剩余字节输出尾部，多次分段调用与整块一次性调用结果逐字节一致。
- **计数空间耗尽与调用方职责**：`CTR32` 超过 $2^{32}$ 块或 `CTR128` 发生 128 位回绕时，`sm4_ctr_crypt_cuda` 拒绝继续加密并返回 `false`；调用方必须为同一密钥分配全局唯一的初始 IV/nonce，严禁重用计数块。

### 6.2 公开 API 速览与集成示例（[`examples/demo_guomi.cpp`](examples/demo_guomi.cpp)）
- **SM3**（`include/guomi_gpu/sm3.h`）：`hash_messages_batch_cuda(msgs, offsets, lengths, digests32_out, n_msgs)` 支持任意/混合字节长度（含 0 字节、55/56/63/64/65B 填充边界）输出标准 32 字节摘要。
- **SM2**（`include/guomi_gpu/sm2.h`）：分别提供**摘要级**（`sign_digests_batch_cuda` / `verify_digests_batch_cuda`，原始 64B `r||s`）与**原文级**（`sign_messages_batch_cuda` / `verify_messages_batch_cuda`，内置 `compute_za_cpu` + `SM3(ZA||M)` + `/dev/urandom` CSPRNG 重试 + 曲线/范围检查 + 可选 `sig_raw_to_der_cpu` / `sig_der_to_raw_cpu`）。
- **SM9**（`include/guomi_gpu/sm9.h`）：覆盖 `sm9_h1_batch_cuda`、`sm9_ibs_{master_pubkey,keygen,sign,verify}_batch_cuda`、`sm9_ibe_{master_pubkey,keygen,kem_encap,kem_decap}_batch_cuda`（明确标注为 **KEM** 密钥封装，支持任意 `klen` 如 16/32/48B）与 `sm9_ka_{keygen,msg_exchange,session_key}_batch_cuda`。

---

## 7. 分类验证体系、GmSSL 3.x 跨库互操作与编译复现

### 7.1 四类独立验证矩阵（全部 PASS）

| 验证类别 | 测试入口 / 覆盖项 | 标准 / 参考来源 | 比较字段与通过条件 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **1. 外部标准向量** | `test_all` (SM2/SM3/SM4/SM9 标准用例) | GB/T 32905 / 32907 / 32918.2 / 38635.2 (GM/T 0002–0044) | SM3 `"abc"` & `16×"abcd"` (32B)；SM4 ECB 1 轮 & 100 万次 (16B)；SM2 App.A.2 `[dA]G==PA` & `(r,s)`；SM9 `H1("Alice",0x01)`、**完整 384 字节 `e(P1,P2)` 与 `g=e(P1,P_pub_s)`** | **PASS** |
| **2. 内部一致性** | `test_all` (8,192 点随机对拍 + Divsteps-30) | 项目内双路径 / CPU 参考 / Fermat 模逆 | SM4 128 块 0-BC/BS32 == CPU；SM4 CTR128/CTR32 `0..33B` 分段流式 == CPU；SM3 `0..8192B` 混合长度 == CPU；SM9 8,192 点 `G1 w=26`/`G1 w5`/`G2 w26+J12`/`G2 Split`/`GT26J`/`Pairing` 逐比特一致 | **PASS** |
| **3. 跨库双向互操作** | `test_gmssl_interop` (**20 / 20 PASS**) | [GmSSL 3.x (`24ae482`)](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) | **SM9 (11 项)**：主公钥、`H1` (短/32B/100B × 3 hid)、用户私钥 (`dsA/de_enc/de_exch`)、IBS 双向签验 (31/32/33/1024B) + 篡改拒绝、IBE KEM 双向封装解封装 (16/32/48B)、KA 双向发起/响应密钥协商 (16/32/48B)；**SM3 (1 项)**：0/1/55/56/63/64/65/1024/8192B 混合批次；**SM2 (4 项)**：非整批 N=37 多密钥/多 ID DER 双向签验 + 篡改拒绝；**SM4 (4 项)**：CTR128/CTR32 (0..1025B + 32b 进位/回绕 + 分段流式) 与 ECB | **20/20 PASS** |
| **4. 跑分后实输出校验** | `bench_all` & `bench_e2e` 计时外逐条检查 | 真实双方密钥/身份/消息成套生成 | `bench_all`：SM2 `589,824/589,824` VALID；SM9-IBS `442,368/442,368` VALID；SM9-IBE KEM `442,368/442,368` 一致；**SM9-KA `442,368/442,368` 双边 `SK_A==SK_B` 一致**；`bench_e2e`：全部 API 返回值、SM3/SM4/SM2/SM9-IBS/IBE/KA 实输出与篡改拒绝全量校验，任一失败返回非零退出码 | **PASS** |

### 7.2 编译构建、测试与跨库互操作复现

```bash
export PATH=/usr/local/cuda/bin:$PATH

# 1. 标准独立编译（无需外部依赖；多架构支持 80;86;89;90;100;120）
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 2. 运行 27 项 GM/T 标准合规测试 & 最小应用集成示例
./build/test_all
./build/demo_guomi

# 3. 运行 Tier-1/2 内核与标准协议基准 & Tier-3 主机端到端基准
./build/bench_all --runs 10
./build/bench_e2e

# 4. （可选）启用 GmSSL 3.x 双向跨库互操作测试套件（20/20 PASS）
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
| **SM9** | [mason568/SM9-CUDA](https://github.com/mason568/SM9-CUDA)、GAPS 论文 (*Cybersecurity* 2024) | `mason568/SM9-CUDA` 无 `.cu` GPU 内核；GAPS 论文未开源代码，以 Table 1 原语与 Table 2 协议数据对照 |

---

## 9. 开发路线图（Roadmap）

- [x] **Phase 0–8 (v1.0 – v7.0)**：多后端架构设计、全套 SM2/SM3/SM4/SM9 CUDA 引擎、`8×32 MAD96`、Solinas `divsteps-30`、理论 `UB` 建模（88.39%）与 11-GPU 全域静态看板
- [x] **Phase 9 (v8.0)**：0-Stack 值传递 Coop3、8Q-x2 双链约减、G2 `w26+Joint12`、Booth-w5 GT Exp，25 项综合均值首破 95% UB（`95.25%`）
- [x] **Phase 10 (v9.0)**：Voronoi CVP `GT26J` 突破 97% 理论上限（**25 项 `97.10%` / 24 项去重 `97.02%` UB**）+ **SM9 全四条协议路径 100% GB/T 38635.2 合规** + **20/20 GmSSL 3.x 跨库双向互操作** + **SM2/SM3/SM4/SM9 主机端公开 C++ API、三层性能评测体系、`demo_guomi` 示例、MIT 开源协议** + **11-GPU v9.0 全域 CSV（297 项）与标注 Vast.ai 云端参考口径的静态看板**
- [x] **Phase 10.1 (v9.1)**：SM9-KA `SKeyGen` 高速基准升级为**真实双边输入（`ID_A ≠ ID_B`、`R_A ≠ R_B`、`de_A`/`de_B`）+ 全量 `442,368/442,368` GPU 发起方==响应方密钥对拍**；`bench_e2e` 补齐**全算子返回值、输出校验、篡改拒绝与 SM9-KA 双边 E2E 校验**
- [x] **Phase 10.2 (v9.2)**：修复三项基准与口径审计问题——① 彻底分离 `bench_e2e` 进程内 0 预热首调 (`1st`)、稳态均值 (`warm`, 0 MB 预计算表) 与全新进程真冷启动 (`--cold <op>`)；② SM2 E2E 升级为 4,096 条独立变长多 ID 并分别独立计时与校验 Raw 64B 与 ASN.1 DER 签验；③ `SM9-KA MsgExch` 改用独立生成的真实 $Q_B = [H_1(\text{ID}_B, \text{0x02}) + k_e]P_1$ 与 $r_A$ 输入（零复用 IBE/IBS 缓冲）并逐点校验 `442,368/442,368` 个输出点 $R_A$，补测 Tier-3 `SM9-KA MsgExch E2E`，完成全量 10 轮复测（**`96.98%` [25 项] / `96.88%` [24 项去重] UB**）与看板同步
- [ ] **Phase 11：OpenCL 跨厂商后端落地** `[待完成]` — 将有限域/扩域算术与 SM3/SM4 内核移植至 OpenCL 后端，支持 AMD / Intel / ARM GPU
- [ ] **Phase 12：KUDA 跨路径适配与生态集成** `[待完成]` — 接入 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 跨硬件 CUDA 兼容后端，并提供 SM4-GCM 认证加密与 Python / Go / GmSSL Engine 绑定

---

## 10. 许可证与参考文献

本项目采用 **[MIT License](LICENSE)** 开源发布。

1. Wenhan Xu, Hui Ma, Rui Zhang. **"GAPS: GPU-accelerated processing service for SM9."** *Cybersecurity*, Vol. 7, Article 29, Springer, 2024.
2. Xiong et al. **"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."** *ACM TACO*, 2025.
3. D. J. Bernstein, B.-Y. Yang. **"Fast constant-time gcd computation and modular inversion."** *IACR TCHES*, 2019.
4. K. Karabina. **"Squaring in Cyclotomic Subgroups."** *Mathematics of Computation*, 2013.
5. K. Rubin, A. Silverberg. **"Torus-Based Cryptography."** *CRYPTO 2003*, LNCS 2729, 2003.
6. GmSSL 3.x Reference Library: [guanzhi/GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d).
7. EwokOS / KUDA Project: [MisaZhu/ewokos](https://github.com/MisaZhu/ewokos).
8. National Standards of China: **GB/T 32905 (SM3)**, **GB/T 32907 (SM4)**, **GB/T 17964 (Block Cipher Modes)**, **GB/T 32918.2 (SM2)**, **GB/T 38635.2 (SM9)**.
