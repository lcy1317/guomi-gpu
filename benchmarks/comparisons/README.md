# OpenSMX v15 开源项目对照

**[12 款 GPU 的同卡对照](fleet/README.md)** · [跨机交互页](../../docs/fleet.html) · [288 组同卡数据](../../docs/fleet.csv)。下文详列 RTX 5060 Ti 专项，包含跨机表共用的 24 组数据，另有 Triton 和 CPU 对照。

[按工作负载查看](../../docs/compare.html) · [同卡 GPU CSV](../../docs/compare-gpu.csv) · [全部 CSV](../../docs/compare.csv) · [原始测量](rtx5060ti/raw/) · [独立复测](rtx5060ti/repeat/) · [运行环境](rtx5060ti/system.txt) · [复现脚本](replay/replay.sh)

2026-12-28 在同一台 RTX 5060 Ti 16 GB 和 Core Ultra 7 265K 主机上测试 [OpenSMX 33930e8](https://github.com/lcy1317/guomi-gpu/tree/33930e8da5ea956460b69a081cfc0a7d621d6123)。Release，sm_120，CUDA 13.2.78，驱动 595.84，GCC 13.3。共 10 个外部项目，8 个在 GPU 上实测，3 个提供 CPU 对照，GmSSL 同时覆盖 GPU 与 CPU。163 行中有 27 行同卡、136 行同机 CPU。**每行只回答一个工作负载的问题**。同一算法的显存内实现、主机接口和协同构建各自统计。

## 按项目选对照

| 项目和源码 | 可以回答的问题 | 实测行数 | 原始记录示例 |
|---|---|---:|---|
| [firefrogliu/sm3_gpu_cpu · f7bccb3](https://github.com/firefrogliu/sm3_gpu_cpu/tree/f7bccb3340c159a23a344cfae2d9fb971a0ed771/gpu_sm3) | 同一张卡上，SM3 单块压缩、完整摘要、加上拷贝分别多快？ | 3 | [批量封装](replay/sm3_pair.cu) · [第 1 组](rtx5060ti/raw/sm3-pair1.csv) |
| [sydnash/sm4_cuda_ctr · e2d29f0](https://github.com/sydnash/sm4_cuda_ctr/tree/e2d29f0869500518aaf62c4e5e3ce34f9e8ca576) | 单密钥 SM4-CTR32 计算和公开接口差多少？主机协同有多少收益？ | 6 | [64 MiB 关协同](rtx5060ti/raw/sm4-64m-1.csv) · [开协同](rtx5060ti/raw/assisted/sm4-64m-1.csv) |
| [lwzhenglittle/triton-crypto-kernels · 958272e](https://github.com/lwzhenglittle/triton-crypto-kernels/tree/958272eef7084aca21523e70ff2d73a2a87caaa4) | GPU 上的 Triton 版 SM3，单块、完整摘要、加上拷贝 | 3 | [驱动](gpu/triton/triton_pair.py) · [第 1 组](rtx5060ti/raw/triton1.csv) |
| [guanzhi/GmSSL · 24ae482](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) · OpenCL | 同一张 NVIDIA GPU 上 SM3 与 SM4-CTR32 的表现 | 7 | [SM3](rtx5060ti/raw/gmssl_sm3_cl1.csv) · [SM4](rtx5060ti/raw/gmssl-cl-64m-1.csv) · [GPU 身份](rtx5060ti/raw/gmssl-cl-64m-1.log) |
| [sunm1996/SM4cuda · 1c6f796](https://github.com/sunm1996/SM4cuda/tree/1c6f79685ac9a1b082b89582153a80235afda610) | SM4-ECB，64 和 108 MiB | 2 | [三方轮测](rtx5060ti/raw/ecb-64m-1.csv) |
| [BESTICSP/SM4-CTR · f265433](https://github.com/BESTICSP/SM4-CTR/tree/f265433f88926d99e3c55311c4ab9c311d9cc2d2) | 仓库内的 SM4-ECB 内核，64 和 108 MiB | 2 | [三方轮测](rtx5060ti/raw/ecb-108m-1.csv) |
| [waderwu/guomi · 0b78526](https://github.com/waderwu/guomi/tree/0b78526ea42913a95ce4152ed6a59d01fd875f9d) | SM4-ECB，64 和 108 MiB | 2 | [64 MiB](rtx5060ti/raw/waderwu-64m-1.csv) |
| [caixianzhang/SM4-GCM · b271885](https://github.com/caixianzhang/SM4-GCM/tree/b271885bcc42de2a965f8384025465828a9bc61a) | 仅加密内核，CTR32 大端适配，64 和 108 MiB | 2 | [适配代码](gpu/caictr/prepare.py) · [64 MiB](rtx5060ti/raw/cai-64m-1.csv) |
| [openssl/openssl · 3.0.13](https://github.com/openssl/openssl/tree/openssl-3.0.13) | SM2 摘要验签和 SM3 批量摘要从哪个批量开始超过本机 CPU？ | 126 | [SM2 CPU](rtx5060ti/raw/sm2-cpu.csv) · [SM2 GPU](rtx5060ti/raw/sm2-gpu.csv) · [SM3](rtx5060ti/raw/unbound-hybrid/crossover1.csv) |
| [guanzhi/GmSSL · 24ae482](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) | CPU 库处理单条与批量 SM4-GCM、SM9-IBS 验签时表现如何？ | 8 | [GCM](rtx5060ti/raw/gcm1.csv) · [SM9](rtx5060ti/raw/sm9.jsonl) |
| [emmansun/gmsm · v0.45.7](https://github.com/emmansun/gmsm/tree/v0.45.7) | 同一批 SM4-GCM 数据，换成 Go 的汇编实现会怎样？ | 2 | [GCM](rtx5060ti/raw/gmsm1.csv) · [执行路径](rtx5060ti/raw/gmsm1.log) · [依赖校验](gmsm/go.sum) |

### 同卡 GPU 结果怎么读

在测试的 27 组中，OpenSMX 吞吐均高于同轮对照。25 组关闭主机协同。仅 2 组与 sydnash 的公开接口对照开启主机协同。下表按工作负载列出对照方吞吐最高的一组，并使用该组配对的 OpenSMX 耗时。所有这些组均关闭主机协同。

| 输入及计时范围 | 对照方 | OpenSMX Gb/s | 对照方 Gb/s | 吞吐比 | 3 个进程的吞吐比范围 |
|---|---|---:|---:|---:|---:|
| SM3 预填充单块 | lwzhenglittle/triton-crypto-kernels · Triton/CUDA | 1,969.73 | 1,668.46 | 1.18× | 1.175–1.186× |
| SM3 1 KiB 显存内 | guanzhi/GmSSL · OpenCL | 2,203.32 | 585.47 | 3.76× | 3.759–3.770× |
| SM3 1 KiB 含拷贝 | lwzhenglittle/triton-crypto-kernels · Triton/CUDA | 130.23 | 107.39 | 1.21× | 1.208–1.213× |
| SM4-ECB 64 MiB 显存内 | sunm1996/SM4cuda · CUDA | 1,492.24 | 928.30 | 1.61× | 1.605–1.608× |
| SM4-ECB 108 MiB 显存内 | sunm1996/SM4cuda · CUDA | 1,477.25 | 941.10 | 1.57× | 1.565–1.572× |
| SM4-CTR32 64 MiB 显存内，大端适配 | caixianzhang/SM4-GCM · CUDA | 1,504.21 | 1,007.67 | 1.49× | 1.488–1.497× |
| SM4-CTR32 108 MiB 显存内，大端适配 | caixianzhang/SM4-GCM · CUDA | 1,479.68 | 1,020.82 | 1.45× | 1.448–1.452× |

- **SM3** 每组输入合计 64 MiB。单块组是 1,048,576 条 55 B 消息提前填充至 64 B，按填充后大小计吞吐。完整摘要组是 65,536 条独立的 1 KiB 消息，计入填充。每次结果均与 OpenSSL 的 32 B 摘要全量核对。三组驱动分别配对计时，传输封装的开销可能不同。
- **Triton** 使用 PyTorch 2.13.0+cu130、Triton 3.7.1、NumPy 2.5.5。先用上游公开接口校验，再调用原始内核（BLOCK 128，4 warps）。预分配双方缓冲区，提前准备 8 B 长度常量。完整摘要包括输入填充，双向拷贝使用同一套 PyTorch 操作。排除 JIT 和分配。
- **OpenCL** 要求 NVIDIA GPU 名称和 PCI 总线与 CUDA 一致。GmSSL 的 [SM3 源文件](https://github.com/guanzhi/GmSSL/blob/24ae482701a7b124826c382fffc55c19f76d475d/src/sm3_cl.c)提供设备函数，[本项目的批量入口](gpu/triton/gmssl_sm3_cl.cu)按每工作项一条消息调用，工作组大小 128。SM4 使用 [GmSSL 原始内核](https://github.com/guanzhi/GmSSL/blob/24ae482701a7b124826c382fffc55c19f76d475d/src/sm4_cl.c)，工作组大小 32。64 MiB CTR32 仅计内核时 26.43×，双方预分配并计入上传和下载后 1.99×。
- **SM4-ECB** 从 BESTICSP 和 sunm1996 提取 ECB 内核，按原平台字长将 unsigned long 映射为 uint32_t，仅保留设备版加密例程。输入输出字节序转换在计时外。两者实现结构相近，与 OpenSMX 按 6 种顺序轮换，每种顺序每进程测 2 次。waderwu 直接调用原 CUDA 内核，单独配对。这里只评价分组加密吞吐。
- **SM4-CTR32** 低 32 位按大端计数，无回绕。caixianzhang 仅使用「仅加密」目录的内核，适配器将写入计数器的低位字转换为大端，该转换计入内核时间。没有测它的 GHASH、认证标签或完整 GCM。所有 SM4 同卡测试均逐字节核对 OpenSSL 密文。

### 重新编译后的复测

6 个新增驱动在独立目录中重新编译，另外运行 3 个进程，每进程 12 轮，保留 [18 组复测记录](rtx5060ti/repeat/)。这 18 组仍由 OpenSMX 领先，按 `abs(repeat_speedup / speedup - 1)` 计算，倍率相对变化最大为 1.37%。初测和复测各自计算吞吐与倍率，未选择较快值。CSV 的 `repeat_opensmx_rate`、`repeat_baseline_rate`、`repeat_speedup` 为第二次结果，空白代表本轮没有复测。复测不增加工作负载数量。

### SM4-GCM 同一负载对多库

| 载荷 | CPU 对照 | CPU 吞吐 | 同轮 OpenSMX 吞吐 | 吞吐比 |
|---|---|---:|---:|---:|
| 单条 1 MiB | GmSSL，单线程 | 0.72 Gb/s | 23.80 Gb/s | 33.12× |
| 单条 1 MiB | gmsm，1 个 Go 协程 | 5.07 Gb/s | 24.03 Gb/s | 4.74× |
| 16,384 × 1 KiB | GmSSL，20 线程 | 6.47 Gb/s | 55.76 Gb/s | 8.62× |
| 16,384 × 1 KiB | gmsm，20 个 Go 协程 | 31.39 Gb/s | 55.15 Gb/s | 1.76× |

[原生 C++ 驱动](replay/gcm.cpp)和 [Go 驱动](gmsm/main.go)各自测量 OpenSMX 和对照实现。两个驱动采用相同的 C++ 输入生成方式、种子和轮次，输出目标预分配。每条独立 16 B 密钥、12 B IV、13 B AAD、16 B 标签。各自计入密钥准备，OpenSMX 包含主机与设备之间的传输，关闭主机协同。Go 通过一次 cgo 调用提交整批 GPU 请求。每次核对全部密文及标签，吞吐仅计净荷。两个 OpenSMX 数字来自两轮独立配对。

GmSSL 3.3.0-dev.1183 使用 Release、`-O3 -march=native`，SM4 AVX2 构建选项开启，AESNI 关闭。Go 1.26.1 的 gmsm 使用 `*sm4.gcmAsm`，按 1 或 20 设置 GOMAXPROCS，批量时使用 20 个 goroutine。CPU 工作者数量不代表每个工作者独占一个物理核。两个 CPU 构建都只代表这里实测的版本和调用方式。

### 其余实测范围

- **SM3 与 firefrogliu 同卡**。保留上游摘要例程，使用一线程一消息的批处理索引。64 B 行是 55 B 消息预填充后的单块压缩，按 64 B 计量。1 KiB 完整摘要包括填充，显存内 6.38×，同一预分配分页内存封装计入传输后 1.31×。两侧每次核对全部 OpenSSL 摘要。
- **SM4-CTR32 与 sydnash 同卡**。单密钥，低 32 位大端计数，无回绕。显存内比较原始 CUDA 内核，公开接口计入密钥、IV、分配、拷贝、计算、同步和清理。每次完整核对 OpenSSL 密文。64 MiB 显存内 27.47×，主机接口关协同 2.31×，默认协同 4.80×。开协同的数字包含 CPU 算力。
- **SM3 主机接口**。使用仓库的 `bench_crossover`，每条 1 KiB。默认构建、不绑核，64 条输给单线程 OpenSSL，128 条开始在抽测点胜出。65,536 条默认协同时，紧密绑核与不绑核分别为 32.42 和 2.80 ms。两组都在明细中，不能把切换点推广到其他主机。
- **SM2 摘要验签**。同一批 OpenSSL 生成的公开样本，OpenSSL 预导入公钥和 DER，OpenSMX 含主机传输。都不计 ZA、消息哈希、签名生成和 DER 编码。CPU 和 GPU 分进程，计时轮按条检查有效签名，另测一半无效的混合样本。8,192 和 65,536 条只测 20 线程 CPU。每次复现生成新样本。
- **SM9-IBS 验签**。每条 12 B 身份、64 B 消息，原始签名，包含消息处理、主机准备和传输。计时外生成密钥及签名并核验无效样本。固定主公钥时 OpenSMX 可复用公开配对，GmSSL 的标准接口按条计算。1,024 条时的 344.60× 是两套接口的整批收益。另列单条固定与交替两把主公钥的结果。

### 统计与校验

吞吐比为对照方批耗时中位数除以 OpenSMX 批耗时中位数。两侧的 P95 独立取最近秩，吞吐为同一净荷或操作数除以各自中位数。1 Gb/s 为十进制十亿比特每秒，1 MiB 为 2²⁰ 字节。日志中的均值与逐轮比值中位数仅供复核。同卡组另列 process_ratio_min 和 process_ratio_max。每进程 12 轮独立计算倍率，取 3 个值的最小和最大值。该范围只描述这 3 个进程的观察值，合并 36 轮后计算的倍率可能落在范围外。各组负载不同，部分行共用 OpenSMX 样本，不汇总成综合倍数。

| 计时项 | 每进程预热 | 进程数 × 正式轮数 | 计时范围 |
|---|---:|---:|---|
| 同卡 SM3、SM4 | 4 | 3 × 12 | 显存内用 CUDA Event 或 OpenCL 事件起止时间，拷贝和主机接口用墙钟。各实现轮换先后 |
| 两组 GCM | 3 | 各 3 × 10 | 配对墙钟，交替先后 |
| SM3 与 OpenSSL | 3 | 3 × 11 | 按批量随机顺序，三种路径每轮随机排列 |
| SM2 | 3 | 1 × 10 | 分进程墙钟 |
| SM9 | 单条 4，批量 3 | 单条 1 × 21，批量 1 × 10 | 分实现墙钟 |

OpenMP 使用 `OMP_DYNAMIC=FALSE`、`OMP_WAIT_POLICY=PASSIVE`。CSV 中 `host_assist` 表示 OpenSMX 构建选项，开启时大批量主机接口才可能分派 CPU 计算。关闭时仍有常规的主机准备。数据目录中的 [raw](rtx5060ti/raw) 和 [assisted](rtx5060ti/raw/assisted) 分别是关闭和开启构建，SM3 的 `crossover` 为紧密绑核。对应不绑核组为 [unbound-gpu](rtx5060ti/raw/unbound-gpu) 和 [unbound-hybrid](rtx5060ti/raw/unbound-hybrid)。

<a id="references"></a>
## 其他 GPU 实现、论文与未纳入的项目

| 来源 | 已有信息 | 在本页的处理 |
|---|---|---|
| [gECC BK3 · 322c1c1](https://github.com/CGCL-codes/gECC/tree/322c1c143d6a886747308f5b4d88603d6e30a48a) | 取 OpenSSL 生成的前 1,024 个有效公开样本重复至 65,536 条，测试 SM2 摘要验签 | [本地驱动](gpu/gecc/gecc_check.cu)在有效样本检查阶段[结果与预期不符](rtx5060ti/gecc-check.log)。尚未排除适配问题，未计时，不推断上游实现原因 |
| [SM2_History CUDA](https://github.com/liupengbo0726-star/SM2_History/blob/ae2f2988fc6f648770873e6195484ff03139cac2/SM2_DFP_NEW_TWO/test/test.cu#L122-L150) 和 [HIP/DCU](https://github.com/liupengbo0726-star/SM2_History/blob/ae2f2988fc6f648770873e6195484ff03139cac2/SM2_DCU/test/test.cpp#L99-L136) | 双标量运算示例返回坐标 | 无同口径的完整验签计时 |
| [meshplus/crypto-gm](https://github.com/meshplus/crypto-gm) | CUDA 路径依赖外部动态库 | 未运行，未计入源码复测 |
| [SM9-CUDA master](https://github.com/mason568/SM9-CUDA/tree/45ccacc42dbd9d46053f51da4c9caa399d506365) 和 [main](https://github.com/mason568/SM9-CUDA/tree/73884c56b06649e857e39151e72693ccbab2f2b9) | 检查的 master 主要为 C、MIRACL 及笔记，main 为说明及许可证 | 未找到可复现的 CUDA 版 SM9 验签 |
| [HI-SM3](https://jcst.ict.ac.cn/article/doi/10.1007/s11390-025-4285-7) | SM3 GPU 论文，可参考 CUDA 与 HIP 路径 | 设备和统计口径不同，不混入本机实测 |
| [CGCL-codes/gECC](https://github.com/CGCL-codes/gECC) | [旧矩阵](../results/guomi_v12_gpu_matrix.csv)中 RTX 5060 Ti 的显存内 SM2 曲线验签 4.48×，摘要签名 37.61× | 旧版第三方提交未归档，v15 复用了分母。签名使用约 5 GiB 表及预计算，和本轮主机接口分开 |
| [firefrogliu](https://github.com/firefrogliu/sm3_gpu_cpu) | 历史单块比值 6.04× | 本轮固定版本重新封装后测得 2.60×，两者保留各自出处 |
| [caixianzhang/SM4-GCM](https://github.com/caixianzhang/SM4-GCM) 与 [BESTICSP/SM4-CTR](https://github.com/BESTICSP/SM4-CTR) | [历史硬件看板](../../docs/index.html#sec-baseline)的 SM4-CTR 内核参考 | 本次单独复测 CTR32 大端适配版和 ECB，不沿用历史分母 |
| [RapidEC · 5d15dab](https://github.com/RapidsAtHKUST/RapidEC/tree/5d15dab15813066c4593e9e0492113a65e92ceb3) | 本机 [1,024 条](rtx5060ti/rapidec-1024.log)和 [4,096 条](rtx5060ti/rapidec-4096.log)混合样本结果与预期不一致 | 尚未定位原因，整组未列倍率。复现脚本只重测纳入的项目 |
| [GAPS 论文表 4](https://doi.org/10.1186/s42400-024-00217-9) | RTX 3080 的 SM9 原语数据 | 单列论文参考，不计入开源项目数量 |

## 重算与复现

在仓库根目录，Python 3 标准库可离线复核所有配对统计和网页数据。该命令不运行 GPU。

```bash
python3 benchmarks/comparisons/export.py --check
# 可选，创建可转发的离线包。解压后打开 docs/fleet.html 或 docs/compare.html
python3 benchmarks/comparisons/export.py --check --bundle opensmx-v15.zip
```

省略 `--check` 将从归档重新生成 `docs/compare*.csv`、`docs/fleet*.csv` 和两页对应的 `*-data.js`。浏览器可直接打开 `docs/compare.html` 或 `docs/fleet.html`，无需 HTTP 服务。复核脚本检查各组轮数、校验结果和有效耗时。原始记录和指标页保持分离。

在本机同类环境下重新测量使用独立的新目录。请确保 Git 能访问固定提交，Linux x86-64 具备 CUDA 13.2、CMake、GCC/G++、OpenMP、OpenSSL 3 开发包、Go 1.26.1、Python 3、curl 和 tar。运行时使用 GPU 0，建议其余 GPU 任务空闲。

```bash
out="/tmp/opensmx-comparison-$(date +%s)"
bash benchmarks/comparisons/replay/replay.sh "$out"
bash benchmarks/comparisons/gpu/run.sh "$out"
```

两个脚本均可加第二个参数 `build-only` 只编译。第一步复测原有的 145 组。脚本下载固定源码并校验哈希。离线可设置 `SOURCE_CACHE` 指向含 `sm3.cu`、`sm3.h`、`sm4_cuda.cu`、`sm4_cuda.h` 的目录，`GMSSL_TAR` 指向该版本源码归档，并准备好 Go 模块缓存。没有 Go 时可用 `WITH_GMSM=0` 仅复测前四个项目。新测量输出到 `$out/raw` 和 `$out/summary.csv`，不会替换本次归档。第三方源码和编译产物留在独立目录中。仅重测新增 18 组时，第一步带 `build-only`，第二步正常运行。

第二步用 [gpu/run.sh](gpu/run.sh) 编译另 6 个驱动，复测新增 18 组。需要 NVIDIA OpenCL 运行时与头文件，以及安装了 PyTorch、Triton 和 NumPy 的 Python 环境，可用 `TRITON_PYTHON` 指定解释器。缺少系统 OpenCL 头文件时脚本在测试目录内解包已校验的头文件。单次重跑选择新目录，结果保存在 `$out/raw`，合并汇总在 `$out/gpu-extra/summary.csv`，保留第一步汇总。

离线编译扩展组时，`GPU_SOURCE_CACHE` 平铺 `BESTICSP-kernel.cu`、`sunm1996-kernel.cu`、`GPU_SM4.cu`、`GPU_SM4.h`、`sm4cuda.cu`、`sm4cuda.cuh`。`OPENCL_INCLUDE` 指含 `CL/cl.h` 的目录，`TRITON_SM3_CACHE` 指含固定版本 `triton_crypto/` 的目录。下载与离线缓存执行相同的源码哈希检查。
