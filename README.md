# guomi-gpu

> 面向国密核心算法（SM2 / SM3 / SM4 / SM9）的高性能异构 GPU 加速框架，支持 **CUDA / OpenCL / KUDA** 多后端内核动态选择与统一算法管线调度。
>
> **当前状态**：`架构设计与性能建模阶段` — 下文中所有标注 `[待完成]` 的代码模块与后端实现均处于规划中，尚未落地代码。

---

## 1. 项目愿景与设计目标

国密标准算法（SM2、SM3、SM4、SM9）在政务云、金融密码机、物联网（IoT）网关与车联网（IoV）认证等高并发场景下，纯 CPU 实现面临严重的吞吐瓶颈（尤其是涉及双线性对的 SM9 与大规模批量验签的 SM2）。`guomi-gpu` 旨在构建一套**计算后端与密码算法解耦**的 GPU 加速路径架构：

1. **多后端内核选择（Backend Agnostic Dispatch）** `[待完成]`
   - **CUDA 后端**：面向 NVIDIA GPU（Ampere / Ada / Hopper 等），提供 PTX 级大整数算术、Warp 级无分支优化与极致吞吐基线。
   - **OpenCL 后端**：面向 AMD / Intel / ARM 及通用异构 GPU，提供开放标准的跨平台移植能力。
   - **KUDA 后端**：适配新兴跨硬件兼容框架 **KUDA**（源自 EwokOS 生态的 CUDA 源码级兼容层），打通 NVIDIA、Qualcomm Adreno、Broadcom 及边缘端/国产异构 GPU 路径，降低多硬件生态锁死与算子重写成本。
   - **CPU Fallback 后端**：负责极低并发场景的微秒/毫秒级低延迟直通，同时作为所有 GPU 内核的国密标准测试向量对拍基线。
2. **核心国密算法全路径覆盖** `[待完成]`
   - 完整覆盖 **SM2**（椭圆曲线公钥）、**SM3**（杂凑）、**SM4**（分组对称）与 **SM9**（标识密码与双线性对），并预留 **ZUC** 等扩展路径。
3. **异构流水线与批处理优化** `[待完成]`
   - 借鉴 GAPS 异构服务架构，支持“低并发 CPU 直通 + 高并发 GPU 自动合批（Batching）”，结合 Pinned Memory 内存池、多流异步重叠（H2D / Kernel / D2H Overlap）及预计算资源缓存，系统性缓解 PCIe 带宽与串行依赖瓶颈。

---

## 2. 总体 GPU 路径架构 `[待完成]`

整体架构按**“应用接口层 → 异构调度与批处理层 → 核心国密算法与算子路径 → 后端选择与统一硬件抽象层（HAL）→ 具体 GPU/CPU 内核后端”**五层解耦设计：

```mermaid
flowchart TD
    subgraph L1["1. 应用接口与适配层 [待完成]"]
        API["统一 C/C++ API (同步 / 异步批处理)"]
        BIND["语言绑定 & 引擎适配 (Go / Python / Rust / GmSSL Engine)"]
    end

    subgraph L2["2. 异构调度与批处理引擎 [待完成]"]
        DISP["负载感知路由 (低并发 → CPU / 高并发 → GPU 批处理)"]
        PIPE["多流流水线调度 (Pinned Memory + H2D/Compute/D2H 重叠)"]
        CACHE["预计算与资源缓存 (基点倍点表 / SM9 固定配对参数缓存)"]
    end

    subgraph L3["3. 核心国密算法路径 [待完成]"]
        SM2["SM2 路径: 批量签名 / 验签 / 加解密 / 密钥交换"]
        SM3["SM3 路径: 多流批量杂凑 / Merkle 并行 / HMAC-SM3"]
        SM4["SM4 路径: Bitslicing & T-Table (ECB/CTR/GCM/XTS)"]
        SM9["SM9 路径: R-ate 双线性对 / 密钥生成 / IBS / IBE / KA"]
        PRIM["共享密码学底层原语: 256-bit Montgomery 模算术 / 扩域塔 Fp→Fp12 / ECC 点运算"]
    end

    subgraph L4["4. 内核选择与统一后端抽象层 (Backend HAL) [待完成]"]
        SEL["BackendSelector (设备探测 / 显式指定 / 算子回退策略)"]
        HAL["统一抽象接口 (DeviceContext / Buffer / Stream / KernelLauncher)"]
    end

    subgraph L5["5. 多内核计算后端 [待完成]"]
        CUDA["CUDA Backend (NVIDIA PTX / Warp 优化)"]
        OCL["OpenCL Backend (跨厂商标准内核 / 模板代码生成)"]
        KUDA["KUDA Backend (跨路径 CUDA 兼容层: NVIDIA / Adreno / 边缘异构 GPU)"]
        CPU["CPU Fallback Backend (GmSSL 对拍 & 零星低延迟路径)"]
    end

    API --> DISP
    BIND --> API
    DISP --> PIPE
    DISP --> CPU
    PIPE --> CACHE
    CACHE --> SM2 & SM3 & SM4 & SM9
    SM2 & SM9 --> PRIM
    SM2 & SM3 & SM4 & SM9 --> SEL
    SEL --> HAL
    HAL --> CUDA & OCL & KUDA & CPU
```

### 2.1 内核选择策略（Kernel & Backend Selection） `[待完成]`

运行时与编译期均支持灵活切换计算后端，优先级与路由策略如下：

| 后端标识 | 目标硬件与生态 | 定位与特点 | 选型策略 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| `cuda` | NVIDIA GPU (Volta / Ampere / Ada / Hopper) | 原生 PTX 内联汇编、Warp Shuffle、极致寄存器调度 | NVIDIA 环境下默认首选，提供性能上限 | `[待完成]` |
| `opencl` | AMD / Intel / ARM Mali / 通用 GPU | Khronos 开放标准，支持离线/JIT 编译与模板化内核生成 | 非 NVIDIA 桌面/服务器 GPU 通用路径 | `[待完成]` |
| `kuda` | 兼容 NVIDIA / Qualcomm Adreno / Broadcom 及边缘/国产异构路径 | 基于 KUDA 的 CUDA Driver API 源码级兼容层，一套内核跨多硬件路径复用 | 打破单一厂商锁定、统一边缘端与异构卡路径 | `[待完成]` |
| `cpu` | x86_64 / ARM64 (SIMD / AES-NI / SM3-NI / SM4-NI) | 无 PCIe 拷贝开销，单请求低延迟（`< 4 ms`） | 小批量/无 GPU 环境的自动回退与正确性基准 | `[待完成]` |

**选择方式规划** `[待完成]`：
- **自动探测（`Backend::Auto`）**：启动时按硬件与驱动可用性探测（默认优先级 `CUDA > KUDA > OpenCL > CPU`），并结合当前请求批量大小（`batch_size`）决定走 CPU 直通还是 GPU 批处理。
- **显式指定（`Backend::Cuda` / `Backend::OpenCL` / `Backend::Kuda` / `Backend::Cpu`）**：允许通过初始化配置或环境变量（如 `GUOMI_GPU_BACKEND=kuda`）强制锁定内核路径，便于跨后端基准评测与兼容性验证。
- **同源内核复用机制**：参考 `filecoin-project/ec-gpu` 的跨 CUDA/OpenCL 代码生成思想，并结合 KUDA 对 CUDA 语法的兼容特性，将有限域算术、SM4 Bitslicing 逻辑门与 SM3 压缩轮函数抽象为可复用内核模板，最大化减少三端重复维护成本。

### 2.2 核心国密算法路径设计 `[待完成]`

| 算法模块 | 遵循标准 | 重点加速算子 | 核心 GPU 优化路线 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **SM2** | GM/T 0003-2012 | 批量签名、批量验签、点乘（Scalar Mult）、密钥交换 | 256-bit 快速模乘（FPMUL / 伪梅森素数约减）、固定基点预计算窗口、消除 NAF 分支发散（参考 `gECC` / `RapidEC`）、批量 Montgomery 模逆 | `[待完成]` |
| **SM3** | GM/T 0004-2012 | 批量多消息杂凑（MS/MM 模式）、Merkle Tree、HMAC-SM3 | 寄存器内全展开 64 轮压缩函数、消除全局内存随机访问、多 CUDA/OpenCL Stream 重叠掩盖 PCIe 传输瓶颈（参考 `HI-SM3`） | `[待完成]` |
| **SM4** | GM/T 0002-2016 | ECB / CTR / CBC(解密) / XTS / GCM 并行加解密 | **双内核策略**：大批量优先采用寄存器 **Bitslicing（位切片）** 将 S-box 转为纯位运算逻辑电路（零 Bank Conflict、天然抗缓存侧信道）；常规场景支持 Shared Memory 无冲突 T-Table | `[待完成]` |
| **SM9** | GM/T 0044-2016 / ISO/IEC 14888-3 | `SM9_P256` BN 曲线 R-ate 双线性对、G1/G2 点乘、私钥生成、IBS、IBE、KA | $\mathbb{F}_p \to \mathbb{F}_{p^2} \to \mathbb{F}_{p^6} \to \mathbb{F}_{p^{12}}$ 扩域塔 Lazy Reduction、Miller 循环批处理与寄存器压缩、固定参数预计算缓存、CPU/GPU 混合低延迟+高吞吐分流（参考 **GAPS**） | `[待完成]` |
| **扩展路径** | GM/T 0001 (ZUC) 等 | 序列密码密钥流批量生成 | 预留 `algorithms/zuc` 扩展槽位 | `[待完成]` |

---

## 3. 规划目录结构 `[待完成]`

```text
guomi-gpu/
├── README.md                         # 架构设计、调研总结与性能预期（当前已完成）
├── CMakeLists.txt                    # [待完成] 顶层构建配置（可选启用 CUDA / OpenCL / KUDA）
├── include/
│   └── guomi_gpu/                    # [待完成] 对外统一 C/C++ 头文件与 Backend 配置枚举
│       ├── backend.h                 # [待完成] 内核选择与设备能力查询 API
│       ├── sm2.h                     # [待完成] SM2 批处理与单次接口
│       ├── sm3.h                     # [待完成] SM3 批处理与流式接口
│       ├── sm4.h                     # [待完成] SM4 多工作模式接口
│       └── sm9.h                     # [待完成] SM9 配对 / IBS / IBE / KA 接口
├── src/
│   ├── core/                         # [待完成] BackendRegistry、异构调度器、内存池、多流流水线
│   ├── primitives/                   # [待完成] 跨后端大整数/有限域/扩域塔/ECC 通用内核模板
│   ├── backends/
│   │   ├── cuda/                     # [待完成] NVIDIA CUDA 后端实现与 PTX 优化内核
│   │   ├── opencl/                   # [待完成] OpenCL 后端实现与 .cl 内核生成
│   │   ├── kuda/                     # [待完成] KUDA 跨硬件兼容后端适配层
│   │   └── cpu/                      # [待完成] CPU 回退路径与标准对拍实现
│   └── algorithms/
│       ├── sm2/                      # [待完成] SM2 算法管线编排
│       ├── sm3/                      # [待完成] SM3 算法管线编排
│       ├── sm4/                      # [待完成] SM4 算法管线编排
│       └── sm9/                      # [待完成] SM9 双线性对与标识密码服务管线
├── tests/                            # [待完成] GM/T 官方测试向量校验与多后端一致性测试
├── benchmarks/                       # [待完成] 吞吐（ops/s, Gbps）、端到端 PCIe 与时延压测套件
└── docs/                             # [待完成] 各算法算子细化设计与 KUDA 移植笔记
```

---

## 4. 前沿论文与 GitHub 开源仓库调研

为制定客观、可落地的架构与优化效率目标，本项目调研了代表性国密 GPU 加速论文及开源实现：

### 4.1 重点论文调研（含 GAPS 与 SM9 / SM2 / SM3 / SM4 加速研究）

1. **SM9 — GAPS 论文（核心参考）**
   - **论文**：Wenhan Xu, Hui Ma, Rui Zhang, *"GAPS: GPU-accelerated processing service for SM9"*, **Cybersecurity** (Springer), Vol. 7, Article 29, 2024.
   - **核心贡献**：针对 SM9 标识密码中计算开销极大的 `SM9_P256` 双线性对（Bilinear Pairing）与椭圆曲线点乘，提出了首个实用化的 CPU/GPU 异构密码即服务（CaaS）框架：
     - **异构分流**：CPU 处理零星请求以保证低时延（空闲模式下单请求延迟 `< 4 ms`），GPU 针对大并发请求进行合批（Batching）以充分释放 SIMT 算力；
     - **底层优化**：面向 SIMT 架构重构有限域与扩域运算，结合预计算（Precomputation）与资源缓存（Resource Caching）减少重复配对计算与显存访问。
   - **实测性能指标**：
     - 双线性对（Pairing）：**158,991 pairings/s**
     - 曲线点乘（Point Multiplication）：**2,585,630 ops/s**
     - 私钥批量生成（Private Key Gen）：**2,038,071 keys/s**
     - SM9 签名（IBS）：**248,239 sigs/s**；SM9 加解密（IBE）：**238,001 ciphertexts/s**
     - 综合服务请求（SM9-KA / IBS / IBE）：**77,797 ~ 1,137,015 req/s**。

2. **SM2 — gECC (ACM TACO 2025) & RapidEC (SC'22)**
   - **RapidEC**（Feng et al., SC'22）：在 NVIDIA A100 上实现 SM2 签名 **~3.38M ops/s**、SM2 验签 **~773,481 ops/s**。
   - **gECC**（Xiong et al., ACM TACO 2025）：针对多标量乘 NAF 编码导致的 Warp 分支发散问题与模乘（FPMUL）进行重构，在 NVIDIA A100 上将 SM2 验签提升至 **~4,372,853 ops/s**（较 RapidEC 提升约 **5.65×**）。
   - **Xidian (JEIT 2022)**：在 RTX 3090 上结合费马小定理模逆与底层指令优化，SM2 验签达 **3.46M ops/s**、预计算基点签名达 **76.09M ops/s**。

3. **SM3 — HI-SM3 与 CUDA 多流并行分析**
   - **HI-SM3**：在 NVIDIA RTX 4090 上达到 **454.74 GB/s**（较高端多核服务器 CPU 提升 **>150×**），在海光 DCU 上达 **113.77 GB/s**，在低功耗嵌入式 GPU（<40W）上达 **5.90 GB/s**。
   - **CUDA SM3 并行瓶颈研究**：纯核函数计算吞吐可逼近 **~8,500 Gbps**，但计入 CPU↔GPU PCIe 传输后系统端到端吞吐受限于 **~166.42 Gbps**。这直接验证了本架构中**异步多流重叠与片上算子融合**的必要性。

4. **SM4 — Bitslicing 位切片与多流密码服务**
   - 早期 CUDA 并行实现与开源基线（如 `BESTICSP/SM4-CTR`、`Li et al.`、`Cheng et al.`）吞吐在 **14.2 ~ 76.9 Gbps**（较串行 CPU 加速约 **40×+**）。
   - 结合 **Bitslicing 位切片**（Miao et al. SM4 Bitslicing；Hajihassani et al., IEEE TPDS）将 S-box 查表转化为 32/64 位寄存器纯位逻辑指令，消除 Shared Memory Bank Conflict 与缓存侧信道风险；在 RTX 3090 / 4090 / A100 级别 GPU 上，纯核函数大批量 CTR/ECB 吞吐可达 **百 Gbps 至 1+ Tbps** 量级（端到端同样受限于 PCIe 4.0/5.0 带宽）。

### 4.2 代表性 GitHub 开源仓库参考

| 仓库 | 领域与定位 | 对 `guomi-gpu` 的架构参考价值 |
| :--- | :--- | :--- |
| [guanzhi/GmSSL](https://github.com/guanzhi/GmSSL) | 国密全栈 C 库（SM2/SM3/SM4/SM9/ZUC） | 标准测试向量、协议封装与 CPU 基线对拍参考 |
| [emmansun/gmsm](https://github.com/emmansun/gmsm) | 高性能 Go 国密库（支持 SIMD / AES-NI / SM3-NI / SM4-NI） | 高阶 CPU 指令集基线对比与密码学细节校验 |
| [RapidsAtHKUST/RapidEC](https://github.com/RapidsAtHKUST/RapidEC) | SC'22 GPU ECC/SM2 CUDA 加速框架 | GPU 批量签名/验签线程映射与 GMP/CUDA 混合管线参考 |
| [HareInWeed/gec](https://github.com/HareInWeed/gec) | CUDA 椭圆曲线库（支持 `sm2` / `secp256k1`） | 256-bit 有限域模算术与点运算 CUDA 内核实现参考 |
| [filecoin-project/ec-gpu](https://github.com/filecoin-project/ec-gpu) | 面向 CUDA 与 OpenCL 的有限域/椭圆曲线内核代码生成器 | **多后端同源模板生成架构**的核心灵感来源 |
| [BESTICSP/SM4-CTR](https://github.com/BESTICSP/SM4-CTR) | CUDA 并行 SM4-CTR 参考实现 | 线程块布局（128–512 threads）与基础 SM4 并行基线 |
| [hashcat/hashcat](https://github.com/hashcat/hashcat) | OpenCL / CUDA 双后端密码杂凑引擎（含 SM3） | OpenCL 与 CUDA 双端 SM3 内核跨平台调优参考 |
| [MisaZhu/ewokos](https://github.com/MisaZhu/ewokos) (**KUDA**) | 微内核 OS 与 CUDA 兼容异构计算框架 KUDA | `backends/kuda` 跨厂商（NVIDIA / Adreno / 边缘 GPU）路径适配目标 |

---

## 5. 预期优化效率与性能目标（估算模型）

> 说明：以下预期指标综合上述论文（GAPS / gECC / RapidEC / HI-SM3 / SM4 Bitslicing）与开源基线推演得出，实际表现取决于目标 GPU 架构（以中高端卡 **RTX 3090 / RTX 4090 / A100** 为参照档位）、批量大小（`batch_size`）及 PCIe 代际（Gen4 x16 双向约 250–500 Gbps，Gen5 翻倍）。

### 5.1 各核心国密算法预期吞吐与加速比（CUDA 主力后端）

| 算法 | 核心场景 | 常规 CPU 参考基线（单核 ~ 多核） | 预期纯核函数吞吐（Kernel-Only） | 预期端到端吞吐（含 PCIe / 合批） | 相对多核 CPU 预期加速比 | 核心制约因素与优化抓手 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SM2** | 批量验签（Verify） | ~3k – 50k ops/s | **1.5M – 4.0M+ ops/s** | **1.2M – 3.5M ops/s** | **40× – 120×** | 256-bit 模乘效率与 Warp 分支发散；采用无分支标量乘 + 批量模逆 |
| **SM2** | 批量签名（Sign，固定基点预计算） | ~10k – 150k ops/s | **3.0M – 20M+ ops/s** | **2.5M – 15M ops/s** | **50× – 150×** | 预计算窗口表缓存命中率与寄存器占用平衡 |
| **SM3** | 批量多消息杂凑（大块数据） | ~0.5 – 3 GB/s（多核） | **300 – 1,000+ GB/s** | **18 – 45 GB/s（~150–360 Gbps）** | **15× – 80×**（纯核 **>150×**） | **PCIe 传输为首要瓶颈**；多流异步重叠 + 算子融合（如 SM3+SM2/SM9 片上串联） |
| **SM4** | CTR / ECB / XTS 批量加解密 | ~1 – 15 Gbps（含 SIMD） | **300 Gbps – 1.2 Tbps**（Bitsliced） | **100 – 320 Gbps** | **15× – 80×**（纯核 **>100×**） | Bitslicing 消除查表冲突，端到端受限于 PCIe 带宽与 Pinned 内存拷贝 |
| **SM9** | `SM9_P256` 双线性对（Pairing） | ~0.3k – 4k pairings/s | **100k – 180k pairings/s** | **90k – 160k pairings/s** | **30× – 100×** | $\mathbb{F}_{p^{12}}$ 扩域寄存器压力与 Miller 循环串行依赖；合批 + Lazy Reduction |
| **SM9** | 私钥生成 / IBS / IBE 服务 | ~0.5k – 10k req/s | 私钥 **1.5M – 2.2M/s**<br>IBS/IBE **180k – 260k/s** | 综合 **80k – 1.0M+ req/s**<br>（单请求 CPU 直通 `< 4 ms`） | **40× – 150×** | 借鉴 GAPS：预计算配对参数缓存 + CPU/GPU 动态负载分流 |

### 5.2 多内核后端预期效率对比

| 后端路径 | 相对 CUDA 同硬件预期效率 | 适用定位与权衡 |
| :--- | :--- | :--- |
| **CUDA** `[待完成]` | **100%（基准线）** | PTX 级 `mad.cc` / `addc` 大整数进位链支持最完善，SM2 / SM9 模算术效率最高 |
| **OpenCL** `[待完成]` | **~70% – 90%** | SM3 / SM4 位运算与规整并行效率接近 CUDA（~80%–90%）；SM2 / SM9 因缺乏显式进位汇编原语，大整数算术略低（~65%–80%） |
| **KUDA** `[待完成]` | **~60% – 85%**（随兼容层演进提升） | 优先解决**跨厂商硬件兼容与源码复用**（一次编写，跑通 NVIDIA / Adreno / 边缘异构路径），预期在对称/杂凑算子率先逼近原生后端，ECC/Pairing 随驱动与编译器优化逐步逼近 |
| **CPU Fallback** `[待完成]` | 延迟优先（`< 4 ms`） | 小批量（如 `batch_size < 64`）避免 PCIe 启动延迟，与 GPU 形成异构互补 |

---

## 6. 开发路线图（Roadmap）

- [x] **Phase 0：架构设计与性能建模**
  - 完成多后端内核选择架构设计（CUDA / OpenCL / KUDA / CPU）
  - 完成 GAPS（SM9）、gECC/RapidEC（SM2）、HI-SM3（SM3）、SM4 Bitslicing 及开源仓库调研，确立预期效率目标
- [ ] **Phase 1：工程骨架与后端抽象层（HAL）** `[待完成]`
  - 搭建 CMake 多后端条件编译系统与 `BackendSelector` 运行时路由
  - 实现 `CPU Fallback` 后端与 GM/T 官方测试向量对拍框架
  - 打通 `CUDA` 与 `OpenCL` 基础设备管理、Pinned Memory 内存池与多流调度
- [ ] **Phase 2：对称与杂凑路径落地（SM4 / SM3）** `[待完成]`
  - 实现 SM4 Bitslicing 与 T-Table 双内核（ECB / CTR / GCM）
  - 实现 SM3 批量多流杂凑内核，完成 PCIe H2D/Compute/D2H 重叠优化与端到端基准测试
- [ ] **Phase 3：非对称与双线性对路径落地（SM2 / SM9）** `[待完成]`
  - 实现 256-bit Montgomery 模算术与无分支 SM2 批量签名/验签内核
  - 实现 SM9 `SM9_P256` 扩域塔、R-ate 双线性对、预计算缓存及 GAPS 风格 CPU/GPU 混合调度
- [ ] **Phase 4：KUDA 跨路径适配与生态集成** `[待完成]`
  - 接入 `backends/kuda` 兼容后端，完成跨 GPU 硬件路径验证与性能对比报告
  - 提供 C API、Python/Go 绑定及 GmSSL 加速引擎适配

---

## 7. 参考文献

1. Wenhan Xu, Hui Ma, Rui Zhang. **"GAPS: GPU-accelerated processing service for SM9."** *Cybersecurity*, Vol. 7, Article 29, Springer, 2024.
2. Xiong et al. **"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."** *ACM Transactions on Architecture and Code Optimization (TACO)*, 2025.
3. Feng et al. **"Accelerating Elliptic Curve Digital Signature Algorithms on GPUs (RapidEC)."** *SC'22: International Conference for High Performance Computing, Networking, Storage and Analysis*, 2022.
4. **"HI-SM3: High-Performance Implementation of SM3 Hash Function on Heterogeneous GPUs."** *SciOpen*.
5. **"A CUDA-based parallel optimized method for SM3 algorithm."** *Semantic Scholar*.
6. Miao et al. **"Bit-Sliced Implementation of SM4 and New Performance Records."**
7. Cheng et al. **"High-Performance Symmetric Cryptography Server with GPU Acceleration."**
8. Hajihassani et al. **"Fast AES Implementation: A High-Throughput Bitsliced Approach."** *IEEE TPDS*.
9. EwokOS / KUDA Project: [MisaZhu/ewokos](https://github.com/MisaZhu/ewokos).
10. National Cryptography Administration of China Standards: **GM/T 0002-2016 (SM4)**, **GM/T 0003-2012 (SM2)**, **GM/T 0004-2012 (SM3)**, **GM/T 0044-2016 (SM9)**.
