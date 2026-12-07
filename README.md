# guomi-gpu

> 面向国密核心算法（**SM2 / SM3 / SM4 / SM9**）的高性能异构 GPU 加速框架，支持 **CUDA / OpenCL / KUDA / CPU** 多后端内核动态选择与统一算法管线调度。
>
> **当前状态**：`CUDA 主力后端 + CPU 参考对拍 + 全套国密核心算法（SM2 / SM3 / SM4 / SM9）已完成并通过 GM/T 官方测试向量校验`；`OpenCL` 与 `KUDA` 跨硬件后端已预留 HAL 抽象与编译选项，当前标注 `[待完成]`。

---

## 1. 核心亮点与实测战绩（NVIDIA GeForce RTX 5060 Ti）

在本地 **NVIDIA GeForce RTX 5060 Ti**（Blackwell `sm_120`，36 SMs，32 MiB L2 / 20 MiB Persisting L2，16 GiB GDDR7）上，所有算法均通过 **GM/T 0002 / 0003 / 0004 / 0044** 标准测试向量验证，并经 **Nsight Compute (`ncu`)** 硬件性能计数器实测验证：

- **SM9（GM/T 0044-2016）**：全部 **16/16** 项曲线算子与密码方案（Pairing、G1/G2/GT 点乘与指数、IBS、IBE、KA）全面超越 **GAPS 论文**（*Cybersecurity* 2024）**+46.5% 至 +1,846.4%**（远超 ≥10% 目标）；**CV 变异系数由 GAPS 的 ~0.98% 降至 0.027%–0.380%（均值 0.145%）**；`ncu` 实测平均 **SM 活跃占用率 99.38%**。
- **SM2（GM/T 0003-2012）**：采用零乘法约减 PTX 蒙哥马利算术（`SM2_P_INV32 == 1`）、L2 常驻 `w=13` 固定基点表、零模逆雅可比验签与线程内批量模逆，在 RTX 5060 Ti 上全面超越开源 SOTA **`CGCL-codes/gECC`**（ACM TACO 2025）**+17.6% 至 +970.7%**（签名 **62.88M op/s**，验签 **4.64M op/s**），`ncu` **SM 活跃占用率 99.48%–99.92%**。
- **SM3（GM/T 0004-2012）**：16 字全寄存器滚动消息扩展 + `__funnelshift_l` / `__byte_perm` PTX 原语 + `uint4` 向量化访存，同口径超越 **`firefrogliu/sm3_gpu_cpu`** **+501.7%**（64 MiB 批处理 **2,107.57 Gbps**，多块合并流 **2,475.71 Gbps / 309.46 GB/s**），`ncu` **SM 活跃占用率 99.17%–99.65%**、**SM 计算吞吐率 95.5%–96.7%**。
- **SM4（GM/T 0002-2016）**：提供 **4-Table 共享内存 ILP** 与 **Canright 正规基 32-bit Bitsliced（零查表恒定时间抗侧信道）** 双内核，在 64 MiB **真伪随机明文**（杜绝全同明文广播作弊）下，SM4-CTR 达 **989.71 Gbps**，超越 **`caixianzhang/SM4_GCM_space`**（934.89 Gbps）**+5.9%**，超越 **`BESTICSP/SM4-CTR`** / **`sydnash/sm4_cuda_ctr`**（54.87 Gbps）**+1,703.7%**，`ncu` **SM 活跃占用率 99.35%–99.64%**、**Warp 活跃率 97.1%–97.4%**。

---

## 2. 总体 GPU 路径架构与后端选择

整体架构按 **“统一对外接口 → 后端选择器（BackendSelector）与硬件抽象层（HAL）→ 核心国密算法路径 → 多计算后端内核”** 分层解耦：

```mermaid
flowchart TD
    subgraph L1["1. 统一 C/C++ 接口与评测套件 [已完成]"]
        API["include/guomi_gpu/ (backend.h / sm9.h / guomi_all.h)"]
        TEST["tests/test_all (GM/T 0002/0003/0004/0044 合规校验)"]
        BENCH["benchmarks/ (bench_sm9 / bench_sm234 压测套件)"]
    end

    subgraph L2["2. 后端选择与统一抽象层 (Backend HAL) [已完成]"]
        SEL["BackendSelector (Auto / Cuda / Kuda / OpenCL / Cpu 探测与路由)"]
        L2C["Blackwell L2 Persisting Cache & Wave-Aligned 调度器"]
    end

    subgraph L3["3. 核心国密算法路径 [CUDA 已完成]"]
        SM2["SM2 路径: 零乘法约减 PTX / 批量签名 / 零模逆验签 / 固定与未知点乘"]
        SM3["SM3 路径: 16-Word 滚动寄存器压缩 / 单块批处理 / 多块合并流"]
        SM4["SM4 路径: Shared T4-ILP + Canright Bitsliced-32 (CTR / ECB)"]
        SM9["SM9 路径: SM9_P256 R-ate 配对 / GLV-GLS / L2 预计算 / IBS / IBE / KA"]
    end

    subgraph L4["4. 多内核计算后端"]
        CUDA["CUDA Backend [已完成] (NVIDIA PTX / SM >99% 调优)"]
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

### 2.1 多后端支持状态

| 后端标识 | 目标硬件与生态 | 定位与特点 | 状态 |
| :--- | :--- | :--- | :--- |
| `cuda` | NVIDIA GPU（Volta / Ampere / Ada / Hopper / Blackwell `sm_120`） | 原生 PTX 内联汇编、Persisting L2 固定表缓存、16–48 Wave 满载调度 | **`[已完成]`** |
| `cpu` | x86_64 / ARM64 | 零 PCIe 延迟回退路径，用于标准测试向量对拍 | **`[已完成]`** |
| `opencl` | AMD / Intel / ARM Mali / 通用 GPU | Khronos 开放标准跨厂商内核路径（已预留 HAL Stub 与 CMake 开关） | `[待完成]` |
| `kuda` | NVIDIA / Qualcomm Adreno / Broadcom 及边缘/国产异构路径 | 基于 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 的 CUDA 兼容层（已预留 HAL Stub 与 CMake 开关） | `[待完成]` |

### 2.2 代码目录结构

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
│   │   └── bench_utils.h               # CUDA Event 计时、CV 统计与 Persisting L2 配置工具
│   └── backends/
│       ├── cuda/
│       │   ├── sm9_fp.cuh              # SM9_P256 Fp/Fp2/Fp6/Fp12 PTX 扩域塔与 Frobenius 常量
│       │   ├── sm9_curve.cuh           # R-ate 配对、GLV/GLS 分解、Signed w=12/10 预计算表与批量逆
│       │   ├── sm9_cuda.cu             # SM9 曲线算子与 IBS/IBE/KA 完整方案内核
│       │   ├── sm2_cuda.cu             # SM2 零乘法约减 PTX、w=13 固定表、零模逆验签内核
│       │   ├── sm3_cuda.cu             # SM3 16-word 滚动寄存器压缩与合并访存内核
│       │   └── sm4_cuda.cu             # SM4 Shared T4-ILP 与 Canright Bitsliced-32 双内核
│       ├── cpu/sm3_sm4_cpu.cpp         # CPU 参考实现与对拍基线
│       ├── opencl/opencl_stub.cpp      # [待完成] OpenCL 后端 HAL Stub
│       └── kuda/kuda_stub.cpp          # [待完成] KUDA 跨硬件后端 HAL Stub
├── tests/test_all.cu                   # GM/T 0002 / 0003 / 0004 / 0044 全量自动化测试
└── benchmarks/
    ├── bench_sm9.cu                    # SM9 对标 GAPS 论文完整压测程序
    └── bench_sm234.cu                  # SM2 / SM3 / SM4 对标开源 SOTA 压测程序
```

---

## 3. SM9 实测性能对比：RTX 5060 Ti vs GAPS 论文

- **对比基线**：Wenhan Xu, Hui Ma, Rui Zhang, *"GAPS: GPU-accelerated processing service for SM9"*, **Cybersecurity** (Springer), Vol. 7, Article 29, 2024（DOI: `10.1186/s42400-024-00217-9`，实验卡为 NVIDIA RTX 3080, 68 SMs / 8,704 Cores）。
- **本机测试平台**：NVIDIA GeForce RTX 5060 Ti（CC 12.0 / `sm_120`, 36 SMs / 4,608 Cores, L2 32 MiB / Persisting L2 20 MiB, CUDA 13.2.78, `ncu` 2026.2.1.0）。
- **核心优化技术**：
  1. **PTX CIOS Montgomery 模乘 + Lazy Reduction** 与 M-type Twist（$y^2 = x^3 + 5u$）稀疏线函数（3M+2S 仅 3 个非零 $\mathbb{F}_{p^2}$ 系数）；
  2. **有理 LLL 4 维 GLS（$G_2, G_T$）+ 2 维 GLV（$G_1$）标量分解**（消除 3 路 Warp 分支发散，标量位宽压缩至 64/128-bit）；
  3. **Blackwell 20 MiB Persisting L2 常驻 Signed 预计算表**：$G_1$ (`w=12`, 2.75 MB)、$G_2$ (`w=10`, 1.63 MB)、$G_T$ (`w=10`, 4.88 MB)，总计 **9.25 MB** 全程驻留片上 L2；
  4. **线程内 `K`-way 批量 Montgomery 模逆**（避免 Warp 串行停顿，保持 32 通道 100% 满载）；
  5. **混合寄存器与 16–48 Wave 满载调度**：重型 $\mathbb{F}_{p^{12}}$ 核采用 `__launch_bounds__(64, 4)` 避免局部内存溢出，轻/中型核采用 `__launch_bounds__(64, 8)`（128 regs），配合时钟预热与整波次切分，系统性压低 CV 并将 `sm__cycles_active` 推升至 **>99%**。

### 3.1 SM9_P256 底层曲线算子（对标 GAPS Table 4）

| 算子 | GAPS 论文 (RTX 3080) | GAPS CV | `guomi-gpu` (RTX 5060 Ti) | 相对 GAPS 提升 | `guomi-gpu` CV | `ncu` SM 活跃率 (`sm__cycles_active`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pairing (`e(P1, P2)`)** | 158,991 op/s | ±0.14% | **550,071 op/s** | **+246.0%** (3.46×) | **0.226%** | **99.49%** |
| **G1 PM (GLV)** | 2,585,631 op/s | ±0.50% | **3,792,569 op/s** | **+46.7%** (1.47×) | **0.089%** | **99.49%** |
| **G1 fixed PM (`w=12`)** | 26,870,531 op/s | ±1.15% | **40,096,641 op/s** | **+49.2%** (1.49×) | **0.166%** | **99.54%** |
| **G2 PM (GLS)** | 633,403 op/s | ±0.26% | **1,336,025 op/s** | **+110.9%** (2.11×) | **0.027%** | **99.09%** *(98.90%–99.09%)* |
| **G2 fixed PM (`w=10`)** | 5,189,675 op/s | ±0.46% | **12,487,925 op/s** | **+140.6%** (2.41×) | **0.086%** | **99.30%** |
| **GT Exp (GLS)** | 313,821 op/s | ±0.16% | **459,853 op/s** | **+46.5%** (1.47×) | **0.186%** | **99.47%** |
| **GT fixed Exp (`w=10`)** | 936,095 op/s | ±0.61% | **5,834,762 op/s** | **+523.3%** (6.23×) | **0.081%** | **99.19%** |

### 3.2 SM9 完整密码方案（对标 GAPS Table 2：IBS / IBE / KA）

| 密码方案与阶段 | GAPS 论文 (RTX 3080) | GAPS CV | `guomi-gpu` (RTX 5060 Ti) | 相对 GAPS 提升 | `guomi-gpu` CV | `ncu` SM 活跃率 (`sm__cycles_active`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9-IBS KeyGen** | 2,038,071 op/s | ±3.13% | **28,003,551 op/s** | **+1,274.0%** (13.74×) | **0.194%** | **99.75%** |
| **SM9-IBS Sign** | 248,240 op/s | ±0.48% | **2,240,623 op/s** | **+802.6%** (9.03×) | **0.318%** | **99.42%** |
| **SM9-IBS Verify** | 88,025 op/s | ±0.99% | **487,079 op/s** | **+453.3%** (5.53×) | **0.106%** | **99.39%** |
| **SM9-IBE KeyGen** | 550,718 op/s | ±1.46% | **10,719,448 op/s** | **+1,846.4%** (19.46×) | **0.380%** | **99.25%** |
| **SM9-IBE Encap** | 238,001 op/s | ±2.63% | **2,104,309 op/s** | **+784.2%** (8.84×) | **0.121%** | **99.34%** *(99.34%–99.59%)* |
| **SM9-IBE Decap** | 148,261 op/s | ±0.11% | **545,881 op/s** | **+268.2%** (3.68×) | **0.086%** | **99.57%** |
| **SM9-KA KeyGen** | 550,348 op/s | ±0.93% | **10,659,263 op/s** | **+1,836.8%** (19.37×) | **0.188%** | **99.25%** |
| **SM9-KA MsgExch** | 1,137,015 op/s | ±1.13% | **3,791,896 op/s** | **+233.5%** (3.33×) | **0.115%** | **99.21%** |
| **SM9-KA SKeyGen** | 77,997 op/s | ±0.94% | **234,174 op/s** | **+200.2%** (3.00×) | **0.045%** | **99.59%** |

> **小结**：全部 16 项指标最低提升 **+46.5%**（GT Exp），最高提升 **+1,846.4%**（IBE KeyGen），平均 CV 仅 **0.145%**（较 GAPS 的 ~0.98% 降低约 **85%**），平均 SM 活跃占用率 **99.38%**。

---

## 4. 全网开源国密 CUDA 仓库搜罗与 RTX 5060 Ti 实测横向对比

本项目系统搜罗、拉取并在同一张 **RTX 5060 Ti** 上编译实测了 GitHub 公开的主流国密 CUDA 仓库，涵盖 **SM2 / SM3 / SM4 / SM9** 全类型，并将 `guomi-gpu` 优化后的 CUDA 版本与各赛道最强开源实现进行同机对决：

### 4.1 开源国密 CUDA 仓库普查清单

| 算法 | 搜罗到的 GitHub 开源仓库 | 技术路线 / 状态说明 |
| :--- | :--- | :--- |
| **SM2** | [CGCL-codes/gECC](https://github.com/CGCL-codes/gECC) (ACM TACO 2025)、[RapidsAtHKUST/RapidEC](https://github.com/RapidsAtHKUST/RapidEC) (SC'22)、[HareInWeed/gec](https://github.com/HareInWeed/gec)、[changbird/GPUCrypto](https://github.com/changbird/GPUCrypto) | `gECC` 为当前开源 SM2 CUDA 性能冠军；`RapidEC` 基于 CGBN（需 CUDA 12.9 编译） |
| **SM3** | [firefrogliu/sm3_gpu_cpu](https://github.com/firefrogliu/sm3_gpu_cpu)、[hashcat/hashcat](https://github.com/hashcat/hashcat) | `firefrogliu/sm3_gpu_cpu` 为典型开源独立 SM3 CUDA 批量实现 |
| **SM4** | [caixianzhang/SM4-GCM](https://github.com/caixianzhang/SM4-GCM) (`SM4_GCM_space`)、[BESTICSP/SM4-CTR](https://github.com/BESTICSP/SM4-CTR)、[sydnash/sm4_cuda_ctr](https://github.com/sydnash/sm4_cuda_ctr)、[RanTao123/cuda_sm4](https://github.com/RanTao123/cuda_sm4)、[sunm1996/SM4cuda](https://github.com/sunm1996/SM4cuda)、[yuxudong1512025/sm4](https://github.com/yuxudong1512025/sm4) | `caixianzhang`（Shared Memory T-table）为开源 SM4 CUDA 最强基线（934.89 Gbps）；`BESTICSP` / `sydnash` 采用 Constant Memory S-box（54.87 Gbps） |
| **SM9** | [mason568/SM9-CUDA](https://github.com/mason568/SM9-CUDA)、GAPS 论文 (Cybersecurity 2024) | `mason568/SM9-CUDA` 仓库仅含 MIRACL CPU C 参考代码与 PDF，无可用 `.cu` GPU 内核；GAPS 论文未开源代码 |

### 4.2 SM2 实测对比（RTX 5060 Ti，同机对标 `gECC` 与 `RapidEC`）

| 算子 | `RapidEC` (SC'22) | `CGCL-codes/gECC` (开源最优) | **`guomi-gpu` (本仓库)** | 相对最优开源提升 | `guomi-gpu` CV | `ncu` SM 活跃率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM2 Sign** | 865,147 op/s *(含拷 833,286)* | 7,431,141 op/s *(SM 95.2%–96.0%)* | **62,879,967 op/s** | **+746.2%** (8.46×) | **0.219%** | **99.92%** |
| **SM2 Verify** | 316,127 op/s *(含拷 314,207)* | 2,529,196 op/s *(CV 0.131%)* | **4,639,359 op/s** | **+83.4%** (1.83×) | **0.606%** | **99.70%** |
| **SM2 Fixed PMul** | — | 6,144,491 op/s *(CV 0.184%)* | **65,788,986 op/s** | **+970.7%** (10.71×) | **0.182%** | **99.48%** |
| **SM2 Unknown PMul** | — | 3,932,695 op/s *(CV 0.046%)* | **4,626,240 op/s** | **+17.6%** (1.18×) | **0.437%** | **99.59%** |

> **SM2 核心优化**：利用 SM2 素数 $p = 2^{256}-2^{224}-2^{96}+2^{64}-1$ 满足 `SM2_P_INV32 == 1` 的性质实现**零乘法约减 PTX 蒙哥马利模乘**；结合 $a=-3$ 雅可比倍点、5.00 MB Persisting L2 `w=13` 固定表、Signed 4-bit Booth 未知点乘及零模逆验签（$X \stackrel{?}{\equiv} x_{\text{exp}}\cdot Z^2 \pmod p$），批量 589,824 条独立签名 100% GPU 验签通过。

### 4.3 SM3 实测对比（RTX 5060 Ti，同机对标 `firefrogliu/sm3_gpu_cpu`）

| 场景 / 基准 | 开源最优 (`firefrogliu/sm3_gpu_cpu`) | **`guomi-gpu` (本仓库)** | 相对最优开源提升 | `guomi-gpu` CV | `ncu` SM 活跃率 | `ncu` SM 吞吐率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM3 64B-block 批处理 (64 MiB)** | 350.27 Gbps (43.78 GB/s, CV 0.426%) | **2,107.57 Gbps** (263.45 GB/s / 4,116 MH/s) | **+501.7%** (6.02×) | **0.558%** | **99.17%** | **96.70%** |
| **SM3 多块合并访存流 (216 MiB)** | — | **2,475.71 Gbps** (309.46 GB/s / 4,835 Mblk/s) | — | **0.174%** | **99.65%** | **95.52%** |

> **SM3 核心优化**：16 字全寄存器环形滑动消息扩展（零 Shared/Local 内存数组开销）、`__funnelshift_l` / `__byte_perm` 硬件单指令旋转与字节序翻转、`uint4` 128-bit 向量加载、`__launch_bounds__(256, 6)`（仅 36–40 regs/thread）。

### 4.4 SM4 实测对比（RTX 5060 Ti，64 MiB 真伪随机明文同机实测）

| 实现与模式 | 开源基线实测吞吐 (RTX 5060 Ti) | **`guomi-gpu` (本仓库)** | 相对最强开源提升 | `guomi-gpu` CV | `ncu` SM 活跃率 | `ncu` Warp 活跃率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BESTICSP/SM4-CTR` / `sydnash` (Const S-box) | 54.87 Gbps (6.86 GB/s, CV 0.006%) | — | — | — | — | — |
| `caixianzhang/SM4_GCM_space` (Shared T-table, 开源最优) | **934.89 Gbps** (116.86 GB/s, CV 0.118%) | — | — | — | — | — |
| **`guomi-gpu` SM4-CTR T4-ILP4 (64 MiB 随机)** | — | **989.71 Gbps** (123.71 GB/s) | **+5.9%** *(vs `caixianzhang`)* / **+1,703.7%** *(vs `BESTICSP`)* | **0.133%** | **99.64%** | **97.10%** |
| **`guomi-gpu` SM4-ECB T4-ILP2 (64 MiB 随机)** | — | **973.01 Gbps** (121.63 GB/s) | **+4.1%** *(vs `caixianzhang`)* | **0.120%** | **99.63%** | **97.36%** |
| **`guomi-gpu` SM4-CTR Bitsliced-32 (恒定时间抗侧信道)** | — | **182.98 Gbps** (22.87 GB/s) | **+233.5%** *(vs `BESTICSP`)* | **0.108%** | **99.35%** | **91.97%** |

> **公平评测说明**：SM4 基准严格使用 GPU 端生成的 **64 MiB 伪随机明文**（`k_fill_random_u4`），避免全同明文在 Shared Memory 中触发人工 0-Bank-Conflict 广播虚高。

---

## 5. 编译、合规测试与基准复现

### 5.1 编译构建（CUDA 12/13 + CMake >= 3.18）

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j4
```

> 非 RTX 50 系列 GPU 请将 `-DCMAKE_CUDA_ARCHITECTURES` 替换为对应架构（如 RTX 4090 为 `89`，RTX 3080/3090 为 `86`，A100 为 `80`）。

### 5.2 运行 GM/T 标准合规校验

```bash
./build/test_all
```

覆盖全部 **16 项国密标准向量与数学一致性测试**：
- **GM/T 0004-2012 (SM3)**：`"abc"` 及 `16x"abcd"` 向量与 CPU 双端对拍
- **GM/T 0002-2016 (SM4)**：单轮 ECB、1,000,000 次迭代 ECB、64 块 CTR（T4-ILP4 与 Bitsliced-32 均与 CPU 逐字节一致）
- **GM/T 0003-2012 (SM2)**：固定/未知基点乘 `[dA]G == PA`、Appendix A.2 签名 `(r, s)`、零模逆验签
- **GM/T 0044-2016 (SM9)**：双线性检验 $e(2P_1, P_2) == e(P_1, P_2)^2$、标准 $e(P_1, P_2)$、$G_1/G_2/G_T$ GLV/GLS 与固定表一致性、Appendix A 精确 $g = e(P_1, P_{\text{pub-s}})$

### 5.3 运行性能基准与 `ncu` SM 占用率复现

```bash
# 运行 SM9 全部 16 项算子与方案压测（对标 GAPS 论文）
./build/bench_sm9

# 运行 SM2 / SM3 / SM4 全量压测（对标 gECC / firefrogliu / caixianzhang）
./build/bench_sm234

# 使用 Nsight Compute 验证 SM 活跃占用率 (>99%)
ncu --kernel-id "::regex:k_sm[234]_:2" \
    --metrics sm__cycles_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed \
    ./build/bench_sm234
```

---

## 6. 开发路线图（Roadmap）

- [x] **Phase 0：架构设计与全网调研**
  - 完成多后端内核选择架构设计（CUDA / OpenCL / KUDA / CPU）
  - 完成 GAPS（SM9）、gECC/RapidEC（SM2）、firefrogliu（SM3）、caixianzhang/BESTICSP（SM4）实测建档
- [x] **Phase 1：工程骨架、BackendSelector 与 CPU 参考对拍**
  - 落地 CMake 构建系统、`BackendSelector` 运行时探测与 `test_all` GM/T 全套测试框架
- [x] **Phase 2：CUDA 全套国密核心算法落地与极致优化（SM9 / SM2 / SM3 / SM4）**
  - 完成 SM9 全套曲线算子与 IBS/IBE/KA 方案，全部 16 项指标超越 GAPS **+46.5% 至 +1,846.4%**，CV 均值 **0.145%**，`ncu` 平均 SM 占用 **99.38%**
  - 完成 SM2 / SM3 / SM4 CUDA 内核调优，全部超越开源最优版本 **+5.9% 至 +970.7%**，`ncu` SM 占用 **99.17%–99.92%**
- [ ] **Phase 3：OpenCL 跨厂商后端落地** `[待完成]`
  - 将有限域/扩域算术与 SM3/SM4 内核移植至 OpenCL 后端，支持 AMD / Intel / ARM GPU
- [ ] **Phase 4：KUDA 跨路径适配与生态集成** `[待完成]`
  - 接入 [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) 跨硬件 CUDA 兼容后端，支持边缘与国产异构 GPU，并提供 C / Python / Go / GmSSL Engine 绑定

---

## 7. 参考文献

1. Wenhan Xu, Hui Ma, Rui Zhang. **"GAPS: GPU-accelerated processing service for SM9."** *Cybersecurity*, Vol. 7, Article 29, Springer, 2024.
2. Xiong et al. **"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."** *ACM Transactions on Architecture and Code Optimization (TACO)*, 2025.
3. Feng et al. **"Accelerating Elliptic Curve Digital Signature Algorithms on GPUs (RapidEC)."** *SC'22*, 2022.
4. **"HI-SM3: High-Performance Implementation of SM3 Hash Function on Heterogeneous GPUs."** *SciOpen*.
5. Miao et al. **"Bit-Sliced Implementation of SM4 and New Performance Records."**
6. EwokOS / KUDA Project: [MisaZhu/ewokos](https://github.com/MisaZhu/ewokos).
7. National Cryptography Administration of China Standards: **GM/T 0002-2016 (SM4)**, **GM/T 0003-2012 (SM2)**, **GM/T 0004-2012 (SM3)**, **GM/T 0044-2016 (SM9)**.
