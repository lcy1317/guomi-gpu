# OpenSMX (`guomi-gpu`)

[![OpenSMX CI](https://github.com/lcy1317/guomi-gpu/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lcy1317/guomi-gpu/actions/workflows/ci.yml)

**简体中文** | [English](README_EN.md) · [开源项目实测对比](#开源项目对比)

面向 ISO/IEC 与 GB/T 国家密码标准（**SM2 / SM3 / SM4 / SM9**）的模块化 C++17 / C99 / CUDA 批量密码计算库，支持按算法独立构建与标准 CMake 安装（`find_package(OpenSMX)`、`pkg-config`）、稳定 C99 ABI（`OpenSMX::c_api`）、可复用多流 GPU 工作区（`GpuWorkspace`）、按机器校准的 CPU/GPU 动态调度器（`DynamicDispatcher`），以及常驻 CPU 参考实现。同一源码树支持 CUDA、昇腾 CANN、沐曦 MACA 和 [KUDA（Linux / NVIDIA）](src/backends/kuda/README.md)。详见[多后端构建和验证](docs/backends.md)。

- **当前版本**：`v15.0.0`（SM9 折叠 Bernstein-Yang `mod_inv_divsteps` + 8-warp `k_miller_small<true>` + 6-lane 96-reg `k_small_sq40` + 2-lane `subgroup_dbl`、SM2 `sm_120` 4-role 融合 `k_sm2_sign_messages<128>` + 每上下文 2 MiB 清零暂存 `Sm2Temporary`，以及 SM3/SM4 大批量分页主机接口可选 `GUOMI_ENABLE_HOST_ASSIST` AVX2/GFNI/VPCLMULQDQ 协同[默认 ON，可 `-DGUOMI_ENABLE_HOST_ASSIST=OFF` 关闭，Tier-1/2 永不使用]：Tier-1 上 **`G1 fixed PM`** `+0.85%` 至 **`207.99M op/s`**（`97.32%` UB）、**`SM9-IBS KeyGen`** `+0.85%` 至 **`184.94M op/s`**（`96.19%` UB），严格沿用 `v14.6` 收紧上限（`0` 项超 `100%`、零放宽）下 **29 项综合屋顶线升至 `95.97%`、24 项规范均值首达 `96.00%`、5 项 AEAD/MAC 均值 `95.83%`**（全项 `[91.31%, 99.06%]`，SM9 均值跨过 96% 达 **`96.05%`**）；Tier-3 纯 GPU 推动 **SM2 原文签名 `19.68M` (`1.27×`) / Sign+DER `16.11M` (`1.21×`)**、**SM2 原文验签 `17.80M` (`1.18×`) / DER+验签 `16.91M` (`1.15×`)**、**SM9-IBE Decap `506.0K` (`1.17×`, `N=1` `2.03 ms` = `1.21×`)**、**SM9-IBS Verify `494.2K` (`1.10×`, `N=1` `1.95 ms` = `1.14×`)**、**SM9-KA SKeyGen `342.9K / 346.0K` (`1.06×`, `N=1` `2.19 / 2.18 ms` = `1.21×`)** 与 **SM9-IBS KeyGen `6.59M` (`1.05×`)**；默认 `GUOMI_ENABLE_HOST_ASSIST=ON`（Core Ultra 7 265K 20 线程）下大批量分页 **SM3 Full `202.25 Gbps`（`OFF 159.72`） / SM3-HMAC `207.96 / 187.10 Gbps`（`OFF 162.53 / 142.11`）**、**SM4-ECB `199.44 Gbps`（`OFF 76.53`） / SM4-CTR `162.46 Gbps`（`OFF 68.94`） / SM4-GCM Single `137.20 / 133.32 Gbps`（`OFF 73.67 / 67.00`） / Batch `111.35 / 137.69 Gbps`（`OFF 61.20 / 61.84`）**；保持 `SOVERSION 1` 向后兼容 C99 ABI，`71/71` C++ 声明与 `69/69` C99 符号 100% 可链接；历史版本见 [`v14.6`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.6)、[`v14.5`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.5)、[`v14.4`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.4) 至 [`v12.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.0)） · **开源许可**：[MIT License](LICENSE.txt)（[`LICENSE`](LICENSE)）
- **已验证工具链**：
  - `sm_120`（RTX 5060 Ti, 16 GB）：**CUDA 13.2.78** + GCC 13.3 + CMake ≥ 3.18
  - `sm_89`（RTX 4090, 24 GB）：**CUDA 12.9.86** + CMake ≥ 3.18 *（注：CUDA 12.9.86 的 `ptxas` 编译 `sm9_api_cuda.cu` 的 `sm_120` 目标时会触发段错误，因此默认 CMake 在 CUDA `< 13.0` 时选择 `80;86;89;90`，在 CUDA `>= 13.0` 时选择 `80;86;89;90;100;120`，显式传入 `-DCMAKE_CUDA_ARCHITECTURES` 时始终尊重用户配置。）*
  - 纯 CPU 构建（`-DGUOMI_ENABLE_CUDA=OFF`）：无需 CUDA Toolkit 即可编译链接并通过 CTest `cpu_smoke`、`v13_engineering`（检测到 Python 3 时同时运行 `baseline_comparator_controls`）。
  - 华为昇腾 `dav-2201`（Ascend 910B2, 64 GiB HBM2e）：**CANN 9.0.0** + `bisheng` + GCC 12.3.1（openEuler 24.03 `aarch64`）。
  - 沐曦曦云 `xcore1002`（MetaX C550, 64 GiB HBM2e）：**MACA 3.10.2**（`mxcc` `-offload-arch native`）+ GCC 13.3 + Ninja（Ubuntu Linux `x86_64`）。默认 CMake 构建保持零 CANN / 零 MACA 依赖的原生 CUDA / CPU 配置，CANN 与 MACA 均在同一源码树按需启用（见 [`docs/backends.md`](docs/backends.md)）。
- **模块化构建与工程验证（`v15.0`）**：
  - **按需编译与 100% 头文件可链接**：仅启用 SM3（`-DGUOMI_ENABLE_SM3=ON -DGUOMI_ENABLE_SM2=OFF -DGUOMI_ENABLE_SM4=OFF -DGUOMI_ENABLE_SM9=OFF`）时经 `nm` 审计零 SM2/SM4/SM9 与基准驱动符号（`15/15` SM3+HMAC 声明独立可链接）；[`tests/test_consumer_install.py`](tests/test_consumer_install.py) 逐一核验已安装 `sm2.h`/`sm3.h`/`sm4.h`/`sm9.h` 全部 **`71/71`** 个非内联声明可从安装前缀无错链接，以及 `libopensmx_c.so.15.0.0`（`SOVERSION 1`）精确导出全部 **`69/69`** 个 `opensmx_*` 符号且零 C++ 符号泄漏。
  - **可复用多流工作区与持久化缓存（[`benchmarks/results/v15_0_workspace_5060ti.csv`](benchmarks/results/v15_0_workspace_5060ti.csv)，`bench_workspace` 8 区块交替配对实测，逐轮全量输出校验）**：`GpuWorkspace`（每实例独立非阻塞 `cudaStream_t` + 256B 对齐显存/锁页内存池 + SM4-GCM 每密钥 76 KiB GHASH/BS32 表缓存 + SM9 主公钥表缓存，永不调用全局 `cudaDeviceSynchronize()`）在 RTX 5060 Ti 上实测：SM3（`N=1024 × 1 KiB`）单流 **`1.54×`**（`180.3 -> 117.2 µs/batch`）、4 流并发 **`3.10×`**（`7.03M -> 21.78M op/s`，注：多流 SM3 受宿主机内存/PCIe 拓扑影响，不同平台收益存在差异）；**SM4-GCM（`1 MiB` 单流 AEAD）**单流 **`287.2 µs/batch`**（较 `v13.2` `701.1 µs` 提速 **`2.44×`**，相对 legacy `450.3 µs` 配对 **`1.57×`**）、4 流并发 **`2.06×`**（`3,123 -> 6,447 op/s`，稳态 0 分配）；SM9-IBS 验签（`N=64`）在 `v15.0` 独立接口进一步凭借 8-warp `k_miller_small<true>` 与 96-reg `k_small_sq40` 将单流独立耗时降至 `2.00 ms` 后，单流工作区（沿用单线程配对路径，`6.91 ms/batch`）相对独立接口呈 `0.29×`，而 **4 流并发仍快 `1.14×`**（`32,838 -> 37,300 op/s`，稳态 0 分配、320/320 首次 MPK 命中）。本机 5 算子校准归档于 [`benchmarks/results/v15_0_calibration_5060ti.json`](benchmarks/results/v15_0_calibration_5060ti.json)。
  - **长期多流稳定性与自动化验证**：CUDA 完整构建向 CTest 注册 `cpu_smoke`、`v13_engineering`（含 SM2 稀疏/空跨度回退、DER 边界/重叠、`511/512/513` 与 `2047/2048/2049` 并行取样边界、SM2 128–4,608 公钥缓存轮换与非法点拒绝、SM3 `Packed32` 多密钥流水线与 ≥32 MiB 重叠尾部校验、SM4 32 MiB+ 全双工/分段 CTR32/CTR128 进位与耗尽保护、密集等长 `8,197 × 1 KiB` 批量 GCM 篡改与失败项清零、非均匀 GCM 分区及 `batch_workspace_size` 溢出守卫、SM9 30 对/块协作配对边界拒绝位图、KA `1..1024` vs `1025` 2-pass G1 并行一致性、IBS/IBE 主公钥交替与换钥校验、IBE 解封装 `2048/2049` 协作阈值与非法尾点/私钥防泄漏及首次 MPK 命中等回归测试）、`compliance_all`（**`41`** 项标准检查，含 RFC 8998 / Wycheproof / 边界 IV·AAD·Tag·RUP 检验）、`v13_stability_soak`（4 流并发全校验长测，稳态工作区池新增分配 `0` 次、采样可用显存净下降 `0 bytes`、含 16 轮创建/销毁压力检验；无 GPU 时返回退出码 `77` 记为 `Skipped`）、`integration_demo` 与 `baseline_comparator_controls`（41 项对照，含 T1/T2 负载字节数语义检查）；开启可选依赖后新增 `gmssl_interop`（[GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) **`24`** 项互操作检查，含 SM3-HMAC 与 SM4-GCM 双向互验）与 `openssl_diff`（OpenSSL 3.x 独立跨库差分测试，已在 `GUOMI_ENABLE_HOST_ASSIST=ON` 与 `OFF` 双配置下全部通过）。
- **主机端到端 Tier-3 实测（RTX 5060 Ti + Core Ultra 7 265K 20 线程, `v15.0`，标注 `OFF` 为关闭 `GUOMI_ENABLE_HOST_ASSIST` 纯 CUDA 对照）**：SM3 1 KiB 完整填充 **`202.25 Gb/s`**（`OFF 159.72`）、**SM3-HMAC 共享密钥 `207.96 Gb/s`**（`OFF 162.53`） / **多密钥 `187.10 Gb/s`**（`OFF 142.11`，`N=65,536 × 1 KiB`）；**SM4-CTR128 64 MiB `162.46 Gb/s`**（`OFF 68.94`）、**SM4-ECB 64 MiB `199.44 Gb/s`**（`OFF 76.53`）、**SM4-GCM 单流加密 `137.20 Gb/s` / 解密 `133.32 Gb/s`**（`OFF 73.67 / 67.00`，`64 MiB`）、**SM4-GCM 多密钥批量加密 `111.35 Gb/s` / 解密 `137.69 Gb/s`**（`OFF 61.20 / 61.84`，`16,384 × 1 KiB`）；以下 SM2 与 SM9 均为**纯 GPU 执行**：**SM2 64B 原文批量签名 `19.68M op/s`**（**`1.27×`**，Sign+DER **`16.11M op/s`** = **`1.21×`**，`N=1` `178 µs`）、**验签 `17.80M op/s`**（**`1.18×`**，DER+Verify **`16.91M op/s`** = **`1.15×`**，`N=1` `607 µs`）；**SM9-IBS KeyGen `6.59M op/s`**（**`1.05×`**，`N=1` **`142 µs`**）、**SM9-IBS Sign `911.2K op/s`**（`OFF 975.0K`，`N=1` `0.86 ms`）、**SM9-IBS Verify `494.2K op/s`**（**`1.10×`**，`N=1` **`1.95 ms`** = **`1.14×`**）、**SM9-IBE Encap `1.58M op/s`**（`1.02×`，`N=1` **`0.41 ms`**）、**SM9-IBE Decap `506.0K op/s`**（**`1.17×`**，`N=1` **`2.03 ms`** = **`1.21×`**）、**SM9-KA MsgExch `4.30M op/s`**（`1.03×`，`N=1` **`192 µs`**）、**SM9-KA SKeyGen `342.9K / 346.0K op/s`**（**`1.06× / 1.06×`**，`N=1` **`2.19 / 2.18 ms`** = **`1.21× / 1.22×`**）；同主机 1 KiB SM3 配对实验中，相对 8 性能核 OpenSSL 3 的首次中位交叉区间为 **`N=256–512`**（`N=512` 胜率 `33/33`），峰值 **`4.22×`**（`N=16,384`）。
- **14 加速器全量实测矩阵与双前端看板（全 12 款 NVIDIA GPU `v15.0` · 昇腾 910B2 / 曦云 C550 `v13.2`）**：覆盖全部 **12 款 NVIDIA GPU**（`sm_86`、`sm_89`、`sm_100`、`sm_120`，408 行 = `204` 行 Tier-1 + `204` 行 Tier-2，**12/12 均已完成 `v15.0` 全量 10-run 校验复测**，含 RTX 5090 SM2 Sign **`1,057.9M op/s`** / SM3 Multi **`12,085.4 Gbps`** / Pairing **`6.57M op/s`**、RTX 3080 同卡对比 GAPS Table 4 **`5.89×–34.29×`** [Pairing **`6.00×`**]，并在全域复测中定位修复了 CUDA 13.2 `ptxas` 在 `sm_86`/`sm_89` 下对 `k_sm9_miller_v6` 的栈指针序言下沉缺陷）、华为昇腾 **Ascend 910B2**（`CANN` 历史基线 `v13.2`，28 项 10-run 实测，仅使用 48 个 AIV 向量核、未使用 24 个 AIC 矩阵核，26 项测得 UB 算子综合经验屋顶线 **95.60%**，含 SM3-HMAC `97.57% / 96.99%` UB 与 SM4-GCM `125.45 / 32.41 Gbps`）及沐曦曦云 **MetaX C550**（`MACA` 历史基线 `v13.2`，34 项 10-run 实测，104 APs 26 项综合屋顶线 **94.89%**、SM4-GCM 双算子均值 **97.26%** UB，看板合计 **14 加速器 / 470 行**）· **[在线交互看板](https://lcy1317.github.io/guomi-gpu/)** · [NVIDIA 12-GPU 明细 CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [Ascend 910B2 历史报告](benchmarks/results/v13_2_ascend910b2_report.md) · [MetaX C550 历史报告](benchmarks/results/v13_2_metax_c550_report.md)。

## 开源项目对比

### 12 款 GPU 同卡实测

[交互全景表](docs/fleet.html) · [288 组实测 CSV](docs/fleet.csv) · [各负载最快对照 CSV](docs/fleet-best.csv) · [分卡结果、原始记录与复现](benchmarks/comparisons/fleet/README.md)

2026-12-28，在 **7 张裸机 GPU 和 5 张 Vast.ai 实例 GPU** 上，分别用同一张卡比较 OpenSMX v15 和 7 个开源项目。每组测 36 轮，逐轮核验输出。每张卡按负载选吞吐最高的对照，保留同组 OpenSMX 成绩。OpenSMX 在 **154/156** 个组合中领先，逐项目统计为 **286/288** 组。

| 显存内负载 | 各卡最快实测对照 | 12 卡倍率范围 | 倍率中位数 |
|---|---|---:|---:|
| SM3 完整摘要，65,536 × 1 KiB | GmSSL OpenCL | 1.69–5.03× | **3.31×** |
| SM4-ECB，64 MiB | sunm1996/SM4cuda | 1.13–1.61× | **1.46×** |
| SM4-CTR32，64 MiB | caixianzhang/SM4-GCM 加密内核，大端适配 | 1.16–1.52× | **1.43×** |

显存内 192 组全部领先。两组落后均出现在 RTX 4080 SUPER 的 108 MiB SM4-CTR32 主机接口，相对 sydnash 关协同为 0.79×，开协同为 0.70×。换机后两项为 1.55× 和 1.56×。4070 SUPER 在同一张裸机卡上解除 810 MHz 显存锁，保留 145 W 上限，SM3 完整摘要从 239.89 增至 2,896.62 Gb/s。主表保留原始配置，[48 组复测另列](benchmarks/comparisons/fleet/README.md#显存解锁与换机复测)。

### 本机 RTX 5060 Ti 专项

[在线交互对比](https://lcy1317.github.io/guomi-gpu/compare.html) · [本地页面](docs/compare.html) · [27 组 GPU 结果](docs/compare-gpu.csv) · [全部 163 组 CSV](docs/compare.csv) · [源码版本、原始数据与复现方法](benchmarks/comparisons/README.md)

在本机 **RTX 5060 Ti 16 GB + Core Ultra 7 265K** 上对照 10 个外部项目。其中 8 个运行在同一张 GPU 上，3 个提供 CPU 对照，GmSSL 两端都测。倍率为每行 OpenSMX 吞吐除以对照吞吐。

### 同卡 GPU 对照

以下按工作负载分组，组内按对照方的吞吐从高到低排列。每组关闭 CPU 协同，测 36 轮，逐字节核对 OpenSSL 输出。SM3 为 65,536 条独立的 1 KiB 消息，SM4 为 64 MiB 单密钥加密。只计显存内计算。

| 同卡项目 | 工作负载 | OpenSMX v15 | 对照方 | 吞吐比 |
|---|---|---:|---:|---:|
| [guanzhi/GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) · OpenCL | SM3 完整摘要 | 2,203.32 Gb/s | 585.47 Gb/s | 3.76× |
| [lwzhenglittle/triton-crypto-kernels](https://github.com/lwzhenglittle/triton-crypto-kernels/tree/958272eef7084aca21523e70ff2d73a2a87caaa4) · Triton/CUDA | SM3 完整摘要 | 2,171.95 Gb/s | 484.78 Gb/s | 4.48× |
| [firefrogliu/sm3_gpu_cpu](https://github.com/firefrogliu/sm3_gpu_cpu/tree/f7bccb3340c159a23a344cfae2d9fb971a0ed771) · CUDA | SM3 完整摘要 | 2,221.12 Gb/s | 348.09 Gb/s | 6.38× |
| [sunm1996/SM4cuda](https://github.com/sunm1996/SM4cuda/tree/1c6f79685ac9a1b082b89582153a80235afda610) · CUDA | SM4-ECB | 1,492.24 Gb/s | 928.30 Gb/s | 1.61× |
| [BESTICSP/SM4-CTR](https://github.com/BESTICSP/SM4-CTR/tree/f265433f88926d99e3c55311c4ab9c311d9cc2d2) · CUDA | SM4-ECB | 1,492.24 Gb/s | 53.74 Gb/s | 27.77× |
| [waderwu/guomi](https://github.com/waderwu/guomi/tree/0b78526ea42913a95ce4152ed6a59d01fd875f9d) · CUDA | SM4-ECB | 1,507.73 Gb/s | 24.92 Gb/s | 60.49× |
| [caixianzhang/SM4-GCM](https://github.com/caixianzhang/SM4-GCM/tree/b271885bcc42de2a965f8384025465828a9bc61a) · CUDA | SM4-CTR32 大端适配 | 1,504.21 Gb/s | 1,007.67 Gb/s | 1.49× |
| [guanzhi/GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) · OpenCL | SM4-CTR32 | 1,462.83 Gb/s | 55.35 Gb/s | 26.43× |
| [sydnash/sm4_cuda_ctr](https://github.com/sydnash/sm4_cuda_ctr/tree/e2d29f0869500518aaf62c4e5e3ce34f9e8ca576) · CUDA | SM4-CTR32 | 1,506.71 Gb/s | 54.85 Gb/s | 27.47× |

GmSSL 的 SM3 设备函数和 firefrogliu 使用本项目的批量入口。BESTICSP 与 sunm1996 的 ECB 内核结构相近，两者共用同轮 OpenSMX 计时。caixianzhang 仅测 CTR32 加密，计入字节序适配，不含 GCM 认证。新增 18 组在独立目录重新编译和复测后仍全部领先，两轮倍率的最大相对变化为 1.37%。[复测记录](benchmarks/comparisons/rtx5060ti/repeat/)

### 含传输和主机接口的对照

| 对照项目 | 工作负载与配置 | OpenSMX v15 | 对照方 | 吞吐比 |
|---|---|---:|---:|---:|
| [guanzhi/GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) · OpenCL | SM3 完整摘要，65,536 × 1 KiB，含双向传输 | 114.09 Gb/s | 99.10 Gb/s | 1.15× |
| [lwzhenglittle/triton-crypto-kernels](https://github.com/lwzhenglittle/triton-crypto-kernels/tree/958272eef7084aca21523e70ff2d73a2a87caaa4) · Triton/CUDA | 相同批量，含 PyTorch 双向传输 | 130.23 Gb/s | 107.39 Gb/s | 1.21× |
| [firefrogliu/sm3_gpu_cpu](https://github.com/firefrogliu/sm3_gpu_cpu/tree/f7bccb3340c159a23a344cfae2d9fb971a0ed771) · CUDA | SM3 完整摘要，65,536 × 1 KiB，同一拷贝封装 | 130.38 Gb/s | 99.71 Gb/s | 1.31× |
| [guanzhi/GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) · OpenCL | SM4-CTR32，64 MiB，预分配，含双向传输 | 56.54 Gb/s | 28.40 Gb/s | 1.99× |
| [sydnash/sm4_cuda_ctr](https://github.com/sydnash/sm4_cuda_ctr/tree/e2d29f0869500518aaf62c4e5e3ce34f9e8ca576) · CUDA | SM4-CTR32，64 MiB，关 CPU 协同 | 64.02 Gb/s | 27.76 Gb/s | 2.31× |
| [OpenSSL 3.0.13](https://github.com/openssl/openssl/tree/openssl-3.0.13) · CPU 20 线程 | SM2 摘要验签，65,536 条 | 9,438,538 次/s | 92,242 次/s | 102.32× |
| [GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) · CPU 20 线程 | SM4-GCM，16,384 × 1 KiB，独立密钥 | 55.76 Gb/s | 6.47 Gb/s | 8.62× |
| [gmsm v0.45.7](https://github.com/emmansun/gmsm/tree/v0.45.7) · 20 个 Go 协程 | 同一 SM4-GCM 输入序列 | 55.15 Gb/s | 31.39 Gb/s | 1.76× |
| GmSSL · CPU 20 线程 | SM9-IBS 验签，固定主公钥，1,024 条 | 495,014 次/s | 1,436 次/s | 344.60× |
| OpenSSL · CPU 单线程 | SM3，64 × 1 KiB，默认构建 | 3.51 Gb/s | 4.09 Gb/s | 0.86× |

两组 GCM 各自复测 OpenSMX，逐条核对密文和标签。SM9 批量接口可复用公开配对，倍率包含这部分收益。小批量 SM3 在本机由 CPU 单线程胜出。同型号历史基线、论文和未通过本次校验的项目[单独列出](benchmarks/comparisons/README.md#references)。

---

## 1. 快速开始

[GitHub Actions](https://github.com/lcy1317/guomi-gpu/actions/workflows/ci.yml) 在每次推送和 PR 更新时自动运行，也可手动触发。CPU 任务运行单元测试，检查安装后的 C99 / C++17 接口和已发布的基准数据。另三项任务编译、链接并检查四个算法模块的 GPU 机器码，覆盖 CUDA 12.9（`sm_89`）、CUDA 13.2（`sm_120`）和 KUDA（NVCC 13.2，`sm_120`）。GPU 运行测试、性能测量及 MACA、CANN 验证需在对应设备上另行执行。

**大批量主机 API 的 CPU 用量**　当前源码默认启用 `GUOMI_ENABLE_HOST_ASSIST`。Linux x86-64 上，CUDA 负责前段，CPU 可同时计算互不重叠的后段。工作线程最多 19 个，另留一个逻辑核供调用方使用。若需把 CPU 留给其他服务，配置时加 `-DGUOMI_ENABLE_HOST_ASSIST=OFF` 即可关闭 SM3 和 SM4 的协同计算。设备驻留的 Tier-1 和 Tier-2 测试不使用该路径。比较主机端到端 Tier-3 时请记录 CPU 型号、可用核心和构建开关。下方 2.3 节 `v15.0.0` 归档同时披露了默认开启 `GUOMI_ENABLE_HOST_ASSIST=ON`（Core Ultra 7 265K 20 线程）与关闭 `OFF` 两组 Tier-3 实测对照。

- SM3 使用 AVX2，要求普通分页内存、至少 16,384 条紧密排列的等长消息、每条长度为 128 字节的倍数且合计至少 32 MiB。支持哈希、共享密钥 HMAC 和每条使用独立 32 字节密钥的紧密布局 HMAC。
- SM4 还需要 GFNI、PCLMUL 和 VPCLMULQDQ。输入输出分离时，可处理至少 32 MiB 的 ECB、CTR 和单条 GCM，以及至少 8 MiB、4,096 条的密集等长 GCM 批次（每条 256 至 16,384 字节，长度为 128 字节的倍数）。单条 GCM 解密在完整标签通过后才写出明文。批量解密逐条验证，失败项清零。
- 进程可用的逻辑核少于 10 个、指令集不满足或辅助线程正忙时沿用原有 CUDA 路径。SM2 同步批量签验接口还会按需为每个 CUDA 上下文保留最多 2 MiB 临时显存，使用后清零。显式工作区接口仍使用调用方提供的工作区。

```bash
# 1. GPU 编译（已验证组合：RTX 5060 Ti / sm_120 + CUDA 13.2.78）
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc
cmake --build build -j$(nproc)

#    （Ada sm_89 + CUDA 12.9.86 请传 -DCMAKE_CUDA_ARCHITECTURES=89；
#      不传时默认按 CUDA 版本选择 80;86;89;90 或 80;86;89;90;100;120）

# 2. 运行 CTest 自动化验证
ctest --test-dir build --output-on-failure

# 3. 性能基准与结构化 JSONL 日志输出（每次在独立目录归档，避免重复运行时冷启动追加叠加；写盘或路径错误返回非零）
OUT_DIR=$(mktemp -d ./opensmx-run.XXXXXXXX)
./build/bench_all --runs 10 --json "$OUT_DIR/bench_all.jsonl"
#    三独立进程 Tier-3 稳态归档（117 行 = 3 × 39）与 3×7 独立进程冷启动归档（21 行）：
for p in 1 2 3; do
  ./build/bench_e2e --runs 10 --json "$OUT_DIR/e2e_p${p}.jsonl"
  cat "$OUT_DIR/e2e_p${p}.jsonl" >> "$OUT_DIR/bench_e2e.jsonl"
  for op in sm3 sm4_ctr sm4_ecb sm2_keygen sm9_ibs_keygen sm9_ibe_keygen sm9_ka_keygen; do
    ./build/bench_e2e --cold "$op" --json "$OUT_DIR/cold.jsonl"
  done
done
python3 - "$OUT_DIR" <<'PY'
import collections, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for name, rows_n, pids_n in [("bench_all", 36, 1), ("bench_e2e", 117, 3), ("cold", 21, 21)]:
    rows = [json.loads(l) for l in (root / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    counts = collections.Counter((r["tier"], r["operation"]) for r in rows)
    assert len(rows) == rows_n and len({r["pid"] for r in rows}) == pids_n
    assert set(counts.values()) == {1 if rows_n == 36 else 3} and all(r["verified"] is True for r in rows)
    print(name, rows_n, pids_n, "PASS")
PY
# 若在其他型号 GPU 上运行，请将 --gpu-short 替换为对应型号简称（如 "RTX 4090"）
python3 scripts/compare_baselines.py --jsonl "$OUT_DIR/bench_all.jsonl" --gpu-short "RTX 5060 Ti"

# 4. 纯 CPU 参考辅助构建（无 CUDA 依赖）
cmake -B build_cpu -DGUOMI_ENABLE_CUDA=OFF
cmake --build build_cpu -j$(nproc)
ctest --test-dir build_cpu --output-on-failure

# 5. （可选）GmSSL 3.x 互操作、OpenSSL 3 差分测试与三进程配对 CPU-vs-GPU 交叉基准
#    注：若环境中激活了含旧版 OpenSSL 1.1.x 的 Conda，请在干净系统 PATH 与全新构建目录中配置：
#    env -i PATH=/usr/bin:/bin:/usr/local/cuda-13.2/bin HOME="$HOME" \
cmake -B build_ext -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DGUOMI_GMSSL_DIR=/path/to/GmSSL \
      -DGUOMI_BUILD_CROSSOVER_BENCH=ON -DGUOMI_BUILD_OPENSSL_DIFF=ON
cmake --build build_ext -j$(nproc)
ctest --test-dir build_ext --output-on-failure

#    三进程配对 SM3 交叉实验（共 1,287 行；请按本机 P 核拓扑设置 OMP_PLACES，避免对整进程 taskset 抢占 CUDA 线程）
export OMP_PROC_BIND=close OMP_PLACES="{0},{1},{2},{3},{4},{5},{6},{7}" OMP_WAIT_POLICY=ACTIVE
./build_ext/bench_crossover --mode paired_sm3 --threads 8 --proc 1 --reps 11 --csv paired_sm3.csv
for p in 2 3; do
  ./build_ext/bench_crossover --mode paired_sm3 --threads 8 --proc "$p" --reps 11 \
    --csv paired_sm3.csv --append --no-header
done
python3 scripts/verify_paired_csv.py paired_sm3.csv

#    SM2 / SM9-IBS 批量延迟扫描（含逐次原始耗时导出与每轮计时外校验）
./build_ext/bench_crossover --mode batch_sweep --reps 31 \
  --csv batch_sweep.csv --raw-csv batch_sweep_raw.csv

# 6. 模块化裁剪、标准安装、find_package(OpenSMX)、pkg-config 与独立消费者测试（v14.2）
#    6a. 仅构建并安装 SM3 组件（不编译 SM2/SM4/SM9 及基准驱动）
cmake -B build_sm3 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/tmp/opensmx_sm3 \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DGUOMI_ENABLE_SM3=ON -DGUOMI_ENABLE_SM2=OFF -DGUOMI_ENABLE_SM4=OFF -DGUOMI_ENABLE_SM9=OFF \
      -DGUOMI_BUILD_TESTS=OFF -DGUOMI_BUILD_BENCHMARKS=OFF -DGUOMI_BUILD_EXAMPLES=OFF
cmake --build build_sm3 -j$(nproc) && cmake --install build_sm3

#    6b. 安装完整库与稳定 C99 ABI（含 OpenSMXConfig.cmake、opensmx.pc、opensmx-c.pc）
cmake --install build --prefix /tmp/opensmx_prefix
#    支持 pkg-config 直接编译链接（先导出 PKG_CONFIG_PATH，再执行编译；C++17 静态库与纯 C99 动态库均无需 --static）：
#      export PKG_CONFIG_PATH=/tmp/opensmx_prefix/lib/pkgconfig
#      c++ -std=c++17 app.cpp $(pkg-config --cflags --libs opensmx)
#      cc  -std=c99   app.c   $(pkg-config --cflags --libs opensmx-c)

#    6c. 运行端到端库外消费者验证（71/71 头文件链接 + 69/69 C99 ABI + SM3-only 符号审计 + pkg-config）
#        自动从 build/CMakeCache.txt 继承 nvcc，亦可显式传 --cuda-compiler /path/to/nvcc
python3 tests/test_consumer_install.py --cuda-arch 120 --build-dir build

#    6d. 本机 CPU/GPU 交叉校准、配对工作区对照与多流稳定性长测
./build/opensmx_calibrate --reps 7 --budget-us 1000 --out opensmx_profile.json
./build/bench_workspace --blocks 8 --csv workspace_paired.csv
./build/test_stability_soak --seconds 15 --streams 4
```

### 1.1 模块化组件与外部集成（`v15.0`）

外部工程可通过 `find_package(OpenSMX 15.0 REQUIRED COMPONENTS ...)` 或 `pkg-config` 按需链接，无需拉入未使用的密码算法或基准驱动：

| CMake Target | 产物 | 包含能力 |
| :--- | :--- | :--- |
| `OpenSMX::core` | `libopensmx_core.a` | HAL、后端探测、`Status`/`VerifyCode`、`GpuWorkspace`（含 SM4-GCM / SM9 表缓存）、`DynamicDispatcher` 核心（零算法依赖） |
| `OpenSMX::sm3` | `libopensmx_sm3.a` | SM3 + **SM3-HMAC**（单条/共享密钥批量/多密钥批量）CPU 参考、生产 CUDA API（同步/异步）、动态调度与本机校准 |
| `OpenSMX::sm4` | `libopensmx_sm4.a` | SM4-CTR/ECB + **SM4-GCM AEAD**（单流任意 IV/AAD/Tag 与多密钥批量、RUP 安全解密）CPU 参考、生产 CUDA API（同步/异步）、动态调度与本机校准 |
| `OpenSMX::sm2` | `libopensmx_sm2.a` | SM2 密钥/签验（同步/异步）、DER-to-bitmap 批量验签（`Valid=1` / `InvalidSig=0` / `InvalidDer=2`）、$Z_A$ 与 DER 编解码（依赖 `OpenSMX::sm3`） |
| `OpenSMX::sm9` | `libopensmx_sm9.a` | SM9 `H1` / IBS / IBE-KEM / KA 生产 CUDA API、`GpuWorkspace` 主公钥（`P_pub_s`/`P_pub_e`）持久化表缓存 |
| `OpenSMX::c_api` | `libopensmx_c.so` *(SOVERSION 1)* | 稳定 C99 ABI（[`include/guomi_gpu/opensmx_c.h`](include/guomi_gpu/opensmx_c.h)，`69` 个 `opensmx_*` 符号，含 SM3-HMAC 与 SM4-GCM 同步/工作区接口），零 C++ 符号泄漏，支持纯 C99/Rust/Go/Python FFI，配套 `opensmx-c.pc` |
| `OpenSMX::opensmx` | INTERFACE 聚合目标 | 聚合所有已启用的 C++ 组件（并保留 `guomi_gpu` 兼容目标） |

---

## 2. 性能实测与测量口径

所有基准严格区分为三层口径：
- **Tier 1（`bench_all`）**：显存驻留纯内核吞吐（不含 PCIe 传输；预计算表在计时外构建并单独报告表体积与构建耗时）。
- **Tier 2（`bench_all`）**：显存驻留完整标准流程（含 SM3 填充及 SM9 完整 `H1/H2/KDF`；明确区分公钥点缓存与计时内从零计算 `Full H1+P/QB`）。
- **Tier 3（`bench_e2e`、`bench_crossover`）**：主机到主机公开 C++17 API 端到端调用（含 PCIe H2D/D2H、同步及所需 OS CSPRNG）。公开 API **不在调用间常驻多 GB 基准表**。当前源码使用 [SM2 双 comb 表](scripts/generate_sm2_comb.py)（31.875 KiB）和 [SM9 公开 P1/P2 窗口表](scripts/generate_sm9_window_bases.py)（59,456 字节）。构建时有 Python 3.8 及以上版本时，CMake 另生成 1,472.5 KiB 的 SM2 定基表和 264 KiB 的 SM9 P1 表，缺少 Python 时使用内置表。SM9 独立接口从单条请求起按需构建与主公钥相关的 GT 表，工作区可跨调用复用。独立 IBS 验签和 KA 会话密钥生成在主公钥验证通过后并行计算相互独立的配对，批量上限为 8,192 条，额外配对结果最多占用 6 MiB。超出上限或无法分配配对缓存时使用串行路径。下方 RTX 5060 Ti 2.3 节归档对应 `v15.0.0`。所有 `bench_all` / `bench_e2e` 计时输出均在缓冲区复写与 JSONL 写盘**之前**直接校验（含 SM2 全部点乘与 SM9 全部 7 项 Tier-1 原语的抽样 GPU 参考内核核对），并如实记录 `verified`、`verify_method`、`n_checked`、`n_attempted`、`n_roundtrip_checked`、`runs`、`checked_runs`、`tamper_checked` 与 `includes_csprng`（`bench_e2e` 每进程校验最后一次留存批 `checked_runs=1`，`bench_crossover` 逐次校验每次计时调用）。
- **SM2 消息签验**对连续定长的 ID 或消息只传步长，连续变长数据传偏移数组。稀疏、重叠或含空记录的输入继续传完整偏移和长度。验签点乘直接使用后续点加所需的坐标表示。
- **SM9 公开主公钥**在支持 `unsigned __int128` 的 x86-64 主机上可由 CPU 计算配对和 13×16 项临时 GT 表。适用范围包括独立 IBS 签名、最多 8,192 条的 IBE 封装，以及下述小批量验签和密钥协商。IBS 走主机路径时，CPU 完整检查公开主公钥的编码、坐标、曲线方程和子群归属。变时主机运算只接收公开点，表按调用重建，耗时计入 Tier 3。
- **独立 SM9 接口的公钥复用**。上述主机路径按线程为签名和加密各保留最近一个通过校验的主公钥及其 384 字节配对值。每次调用都校验主公钥，按完整坐标匹配，换钥时重新配对。GT 窗口表每次重建。单次调用内，最多 1,024 条的 KA 消息交换和 IBE 封装还可共用临时 G1 窗口表。私钥、随机标量和调用结果不进入公钥缓存。同一主公钥的连续调用和轮换主公钥的耗时应分开比较。
- **签名及封装的系统随机数** Linux x86-64 上，SM2 消息签名从 2,048 条起可在上传和计算摘要时并行取样，按批量和可用 CPU 数启动至多 12 个辅助线程。调用线程可接手未领取的任务。SM9 从 512 条起可并行取样。每个标量仍使用独立的系统随机数和拒绝采样，临时秘密数据在本次调用结束前清零。
- **大批量主机传输** 支持 AVX2 的 Linux x86-64 主机上，至少 32 MiB 的连续定长 SM3、HMAC，以及输入输出分离的 SM4 CTR 和 GCM 解密可使用三个可复用的辅助线程。进程有两份 3 MiB 暂存区，归还前清零。主程序可跨调用保留锁页注册。调用方已锁页或线程池忙时沿用原传输路径。
- **SM9 小批量配对**适用于独立 IBE 解封装（最多 2,048 条），以及可用主机公开配对时的 IBS 验签（最多 2,048 条）和 KA 会话密钥生成（最多 1,024 条，每条两次配对）。[协作内核](src/backends/cuda/sm9/sm9_small_pairing.cu)每个线程块处理最多 30 对点。一个 warp 计算线函数，另外三个 warp 同时处理上一步的结果。每次调用额外申请的临时池小于 7.2 MiB，释放前清零。超过门槛或临时池显存不足时沿用原路径。GT 幂运算根据批量与 SM 数选择每组一个或两个 warp。KA 消息生成在 1,024 条以内可将固定基点乘与公钥建表并行，临时显存最多增加 768 KiB。工作区缓存策略保持不变。
- **大批量公开接口** SM 12.0 上，SM2 验签每组 128 条，组数不超过 SM 数时可重叠计算摘要和两个点乘。CUDA 12.8 及以上能取得上下文唯一编号时，128 至 4,608 条的批量可按需申请至多 72 MiB 公钥点表，随上下文销毁释放，独立于工作区统计。进程最多记录 32 个上下文编号。无可用槽位、占用冲突或显存不足时沿用普通点乘。每次仍检查公钥有效性并按批内位置比对完整坐标。固定公钥受益最大，换钥时先用普通点乘，重复出现时重建对应槽位。首次建表和频繁换钥可能更慢。表中不保存签名、摘要、私钥或验签结果。
- **SM4 传输** 输入输出互不重叠时，32 MiB 以上的独立 ECB 和使用自有流的 GCM 加密可按 2 MiB 分块，重叠上传、计算和回传。批量 GCM 在至少 4,096 条、总载荷至少 8 MiB、消息等长连续时按完整消息分块。单条 GCM 解密仍先验标签再回传明文。调用方提供的流保留原执行顺序。

### 2.1 RTX 5060 Ti Tier 3：主机端到端公开 API（`v13.1`，3 独立进程中位数，每进程 10 轮稳态 `steady_clock`）

原始逐进程与逐轮 JSONL 归档于 [`benchmarks/results/v13_1_bench_e2e_5060ti.jsonl`](benchmarks/results/v13_1_bench_e2e_5060ti.jsonl)（90 行 = 3 进程 × 30 项）。下表吞吐与单条摊销基于各进程批均值，单条列为独立 `N=1` 工作负载进程中位数；单进程 10 轮下最近秩 p95 即样本最大值。

| 端到端任务（公开 API） | 批量规模 ($N$) | 中位 / p95 (ms) | 单条摊销 (µs) | 单条 $N=1$ (µs) | 3 进程中位吞吐（区间） | CV |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **SM3 完整消息含填充** (`hash_messages_batch_cuda`) | `65,536 × 1 KiB` | `4.93 / 5.48` | `0.076` | `79.8` | **107.30 Gb/s** *(106.45–109.75)* | `4.17%` |
| **SM4-CTR128 流式** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M 块) | `9.67 / 10.14` | `0.0023` | `53.6` *(1 KiB)* | **55.10 Gb/s** *(55.07–55.12)* | `1.81%` |
| **SM4-ECB 标准** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M 块) | `9.63 / 9.79` | `0.0023` | `53.4` *(1 KiB)* | **55.65 Gb/s** *(55.34–55.89)* | `0.91%` |
| **SM2 原文签名 64B（Raw）** (`sign_messages_batch_cuda`) | `4,096 × 64 B` | `0.60 / 0.61` | `0.145` | `294.0` | **6.88M op/s** *(6.86M–6.90M)* | `0.84%` |
| **SM2 原文验签 64B（Raw）** (`verify_messages_batch_cuda`) | `4,096 × 64 B` | `0.90 / 0.92` | `0.219` | `746.1` | **4.58M op/s** *(4.57M–4.58M)* | `1.07%` |
| **SM2 原文签名 + DER** | `4,096 × 64 B` | `0.72 / 0.72` | `0.174` | `294.5` | **5.75M op/s** *(5.71M–5.77M)* | `0.66%` |
| **SM2 DER + 原文验签** | `4,096 × 64 B` | `0.93 / 0.94` | `0.228` | `750.9` | **4.39M op/s** *(4.37M–4.39M)* | `0.35%` |
| **SM9-IBS KeyGen** | `1,024` 独立 ID | `1.16 / 1.18` | `1.136` | `693.0` | **880.1K op/s** *(877.8K–880.9K)* | `0.50%` |
| **SM9-IBS Sign** | `1,024 × 64 B` | `8.68 / 8.70` | `8.482` | `9,480.1` | **117.9K op/s** *(117.9K–117.9K)* | `0.09%` |
| **SM9-IBS Verify** *（含 $G_2$ 检）* | `1,024 × 64 B` | `14.51 / 14.61` | `14.182` | `15,489.6` | **70.5K op/s** *(70.5K–70.6K)* | `0.32%` |
| **SM9-IBE KEM Encap** | `1,024` (32B key) | `9.01 / 9.03` | `8.799` | `9,430.6` | **113.6K op/s** *(113.6K–113.7K)* | `0.14%` |
| **SM9-IBE KEM Decap** *（含 $G_2$ 检）* | `1,024` (32B key) | `5.82 / 5.84` | `5.685` | `5,915.8` | **175.9K op/s** *(175.6K–175.9K)* | `0.12%` |
| **SM9-KA MsgExch** | `1,024` 独立 ID | `1.74 / 1.75` | `1.701` | `1,237.2` | **587.9K op/s** *(585.7K–588.5K)* | `0.11%` |
| **SM9-KA SKeyGen（发起方，$G_2$ 检）** | `1,024` (32B key) | `17.00 / 17.12` | `16.612` | `17,141.2` | **60.2K op/s** *(60.2K–60.6K)* | `0.42%` |
| **SM9-KA SKeyGen（响应方，$G_2$ 检）** | `1,024` (32B key) | `16.87 / 16.94` | `16.469` | `17,399.2` | **60.7K op/s** *(60.6K–60.7K)* | `0.21%` |

- **全新进程真冷启动（3 进程中位数与区间，归档于 [`benchmarks/results/v13_1_cold_5060ti.jsonl`](benchmarks/results/v13_1_cold_5060ti.jsonl)，含 CUDA 上下文初始化，全项 PASS）**：`sm3` `95.34 ms` (`92.33–96.28`) · `sm4_ctr` `85.77 ms` (`84.97–86.34`) · `sm4_ecb` `85.52 ms` (`85.17–85.70`) · `sm2_keygen` `91.15 ms` (`88.96–93.73`) · `sm9_ibs_keygen` `130.98 ms` (`116.39–133.31`) · `sm9_ibe_keygen` `134.13 ms` (`133.75–135.61`) · `sm9_ka_keygen` `134.60 ms` (`119.47–136.80`)。
- **同主机配对 CPU-vs-GPU SM3 交叉实验（[`benchmarks/results/v13_1_paired_sm3_5060ti.csv`](benchmarks/results/v13_1_paired_sm3_5060ti.csv)，1,287 行 = 3 进程 × 13 批量 × 11 轮 × 3 方法，RTX 5060 Ti + Core Ultra 7 265K 8 性能核 0–7 `OMP_PROC_BIND=close` + `OMP_WAIT_POLICY=ACTIVE`，OpenSSL 3.0.13）**：交叉区间按 CPU/GPU 中位耗时对比判定，加速比取 33 次试验内 `CPU_us / GPU_us` 逐对比值的中位数。`N <= 256` 时 8 线程 OpenSSL 更快（`N=256` 为 `68.7 µs` vs `112.8 µs`，GPU 胜 `0/33`）；首次中位交叉区间为 **`N=256–512`**（`N=512` 为 `132.5 µs` vs `140.9 µs`，GPU 胜 **`33/33`**，逐对中位倍率 `1.06×`）；`N >= 512` 起 GPU 全胜 `33/33`（`N=1,024` 为 `1.72×`），本组所测离散批量中观测到的最大逐对中位倍率为 **`4.22×`（`N=16,384`：`1.02 ms` vs `4.26 ms`，相对单线程 CPU `30.67×`）**，`N=65,536` 为 `2.95×`（相对单线程 CPU `21.63×`）。
- **批量延迟扫描与 SM9 瞬态表门槛（[`benchmarks/results/v13_1_batch_sweep_5060ti.csv`](benchmarks/results/v13_1_batch_sweep_5060ti.csv) 与逐次原始样本 [`v13_1_batch_sweep_raw_5060ti.csv`](benchmarks/results/v13_1_batch_sweep_raw_5060ti.csv)）**：SM2 64B 签名由 `N=1` 的 `293.3 µs`（p95 `297.9 µs`）至 `N=4,096` 仅增至 `579.5 µs`（p95 `585.9 µs`，摊销 `0.14 µs/条`）；SM9-IBS 签名在 `n=16` 启用瞬态 GT 表时由 `N=15` 的 `10.19 ms` 降至 `N=16` 的 `8.54 ms`（`-16.2%`），在 `N=31 -> 32` 保持平稳（`8.55 ms`）。

### 2.2 RTX 3080 (10 GB, `sm_86`, 68 SMs) `v15.0` Tier-1 与 AEAD/MAC 对照

GAPS 论文（*Cybersecurity* 2024，Table 3–4）在 **RTX 3080 (10 GB, 68 SMs)** 上评测了 SM9 原语。在 10 GB RTX 3080（总显存 `< 11,264 MiB`）上，OpenSMX 自动启用 **`G1 w=22`**（705 MiB）、**`G2 w=22`**（768 MiB），并在可用显存 `>= 6,500 MiB`（`6.35 GiB`）时启用 **`GT25`**（4.51 GiB，否则降级至 `GT22` 1.125 GiB）。下表源自 `v15.0` 全量复测矩阵 [`guomi_v12_gpu_matrix.csv`](benchmarks/results/guomi_v12_gpu_matrix.csv)（Vast.ai Quebec, CA, 320W），严格区分**同型号文献参考值**与**同型号已验证开源基线**，且不对工作负载/模式不等价项（如 `SM3 Multi-Block`、SM3-HMAC 与 SM4-GCM）计算倍率：

| 算子（RTX 3080 实际执行路径） | 对照基线（口径） | **OpenSMX `v15.0` 实测（RTX 3080）** | 比值 | 延迟 (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SM9 Pairing `e(P1, P2)`** *(Coop3)* | 158,991.15 op/s *(GAPS T4, 同型号文献)* | **953,873 op/s** | **6.00×** | 219.00 | 0.064% |
| **SM9 G1 PM (GLV)** | 2,585,630.99 op/s *(GAPS T4, 同型号文献)* | **15,234,623 op/s** | **5.89×** | 27.42 | 0.099% |
| **SM9 G1 fixed PM (`w=22`, 705 MiB)** | 26,870,530.82 op/s *(GAPS T4, 同型号文献)* | **198,329,864 op/s** | **7.38×** | 11.94 | 1.053% |
| **SM9 G2 PM (GLS)** | 633,402.68 op/s *(GAPS T4, 同型号文献)* | **4,848,194 op/s** | **7.65×** | 86.17 | 0.040% |
| **SM9 G2 fixed PM (`w=22`, 768 MiB)** | 5,189,675.14 op/s *(GAPS T4, 同型号文献)* | **60,977,510 op/s** | **11.75×** | 29.69 | 6.052% |
| **SM9 GT Exp (GLS)** | 313,821.32 op/s *(GAPS T4, 同型号文献)* | **4,060,065 op/s** | **12.94×** | 51.45 | 0.205% |
| **SM9 GT fixed Exp (`GT25`, 4.51 GiB)** | 936,094.84 op/s *(GAPS T4, 同型号文献)* | **32,098,784 op/s** | **34.29×** | 28.20 | 0.234% |
| **SM2 摘要签名 (`w=24`, 5.00 GiB)** | 8,211,450.5 op/s *(gECC, 同型号基线)* | **294,237,143 op/s** | **35.83×** | 15.15 | 0.070% |
| **SM2 Fixed PMul (`w=24`)** | 8,279,557.5 op/s *(gECC, 同型号基线)* | **284,310,764 op/s** | **34.34×** | 15.67 | 0.053% |
| **SM2 Verify (`0-inv`)** | 3,081,098.4 op/s *(gECC, 同型号基线)* | **11,319,903 op/s** | **3.67×** | 49.21 | 1.159% |
| **SM2 Unknown PMul** | 4,615,493.8 op/s *(gECC, 同型号基线)* | **11,869,773 op/s** | **2.57×** | 93.86 | 0.518% |
| **SM3 64B Block (64 MiB)** | 252.01 Gbps *(firefrogliu 64B, 同型号基线)* | **2,650.47 Gbps** | **10.52×** | 0.203 | 0.313% |
| **SM3 Multi-Block (425 MiB)** | — *(1 KiB 多块与 64B 基线口径不同)* | **3,052.49 Gbps** | — | 1.168 | 2.333% |
| **SM3-HMAC Shared / Multi (1 KiB)** *(T2)* | — *(无同口径 CUDA HMAC 基线)* | **2,672.23 / 2,391.28 Gbps** | — | 0.804 / 0.898 | 0.080% / 0.054% |
| **SM4-CTR (0-BC 32KB)** | 1,203.32 Gbps *(caixianzhang CTR, 同型号基线)* | **1,904.36 Gbps** | **1.58×** | 0.487 | 0.098% |
| **SM4-GCM Single / Batch (AEAD)** *(T2)* | — *(含 GHASH，与纯 CTR 口径不同)* | **1,516.88 / 780.31 Gbps** | — | 0.611 / 0.688 | 0.415% / 0.238% |

> **口径说明**：（1）Tier-1 SM2 摘要签名预生成设备端摘要/nonce、使用 5.00 GiB（5,124 MiB）`w=24` 固定表并复用密钥预处理逆元，与 2.1 节主机端完整消息签名口径不同；（2）`caixianzhang/SM4-GCM` 仅测其共享内存 SM4-CTR 内核（不含 GHASH）；（3）历史 `v12.0` 第三方对照的原始构建提交号未在当时归档，建议以 2.1 节可完全复放的公开 API 与 OpenSSL 3 配对实验作为主复现路径。

### 2.3 RTX 5060 Ti Tier-1/Tier-2/Tier-3 `v15.0` 实测与严格第一性原理屋顶线

在 16 GB RTX 5060 Ti（`sm_120`, 36 SMs, CUDA 13.2.78；宿主机 Intel Core Ultra 7 265K 20 线程；实测持续 Boost 中位主频 **`2,790 MHz`**，GDDR7 纯只读 `423.21 GB/s`、纯只写 `424.03 GB/s` → 单向叠加 `1,694.49 Gbps`，`.cs` 拷贝 `385.81 GB/s`；实测孤立配对模乘 `R_SM2 = 34.34 Gmul/s`、对齐 `2,790 MHz` `R_SM9 = 21.73 Gmul/s`）上运行 `bench_all --runs 10 --json benchmarks/results/v15_0_bench_all_5060ti.jsonl`（**36/36 全验**，纯显存驻留 GPU 执行、不使用 Host-Assist，含 SM4-GCM Batch `65,536/65,536` 全量 CPU 校验 + 篡改检验）与 `bench_e2e --runs 10 --json benchmarks/results/v15_0_bench_e2e_5060ti.jsonl`（**39/39 全验**，下表同时列示关闭 `GUOMI_ENABLE_HOST_ASSIST=OFF` 的纯 CUDA 对照）：

- **29 项综合屋顶线（严格沿用 `v14.6` 收紧上限，`0` 项超 `100%`、零放宽，24 项规范均值首达 `96.00%`）**：`v15.0` 未修改任何一条上限，全部 29 项算子均严格落于 `v14.6` 收紧屋顶线内（`[91.31%, 99.06%]`，`0` 项突破 `100%`）。受益于 `sm9_fp.cuh` 中折叠 Bernstein-Yang `mod_inv_divsteps`，`G1 fixed PM` 跃升 **`+0.85%` 至 `207.99M op/s`**（`97.32%` UB）、`SM9-IBS KeyGen` 跃升 **`+0.85%` 至 `184.94M op/s`**（`96.19%` UB），推动 **SM9 全 16 项均值跨过 96% 达 `96.05%`**，**24 项规范去重均值达 `96.00%`** [`91.31%–98.67%`]，**5 项 AEAD/MAC 均值 `95.83%`** [`91.54%–99.06%`]，**29 项综合均值 `95.97%`**。
- **`v15.0` 核心微架构与端到端升级（叠加 `v14.0`–`v14.6`）**：
  - **SM9 折叠 `mod_inv_divsteps` + 8-Warp `k_miller_small<true>` + 6-Lane 96-Reg `k_small_sq40` + 2-Lane `subgroup_dbl`**：[sm9_fp.cuh](src/backends/cuda/sm9/sm9_fp.cuh) 将每步 Bernstein-Yang `swap-negate-add` 折叠为单条掩码 `±` 更新（零分支、位级等价），推升 Tier-1 **`G1 fixed PM` `+0.85%` 至 `207.99M`** 与 **`IBS KeyGen` `+0.85%` 至 `184.94M`**；Tier-3 纯 GPU 小批量配对在单 SM ≤ 1 块时启用 2 生产 + 6 消费 warp `k_miller_small<true>`（将线函数两半与消费端 `Fp12` 平方重叠），`k_small_sq40` 升级为 6-lane（96 regs / 0 spill），`g2_is_in_subgroup<true>` 升级为双 lane 协作倍点——推动 **SM9-IBE Decap `1.17×` 至 `506.0K op/s`**（`N=1` **`2.03 ms`** = `1.21×`）、**SM9-IBS Verify `1.10×` 至 `494.2K`**（`N=1` **`1.95 ms`** = `1.14×`）、**SM9-KA SKeyGen `1.06×` 至 `342.9K / 346.0K`**（`N=1` **`2.19 / 2.18 ms`** = `1.21× / 1.22×`）与 **SM9-IBS KeyGen `1.05×` 至 `6.59M`**。
  - **SM2 `sm_120` 4-Role 融合签名 `k_sm2_sign_messages<128>` + 2 MiB 按上下文暂存 `Sm2Temporary`**：[sm2_api_cuda.cu](src/backends/cuda/sm2/sm2_api_cuda.cu) 在 `sm_120` 上以 4 组 128 线程（`125` 寄存器 / `0` spill）并行执行私钥准备、消息摘要与 `[k]G` 低/高半窗点乘，并在同步批签验中按需借用每上下文 2 MiB 暂存区（释放前同步清零、故障即退役）——纯 GPU 推动 **SM2 原文签名 `1.27×` 至 `19.68M op/s`**（Sign+DER `16.11M` = `1.21×`）与 **SM2 原文验签 `1.18×` 至 `17.80M op/s`**（DER+验签 `16.91M` = `1.15×`）。
  - **SM3 / SM4 大批量分页主机接口可选 `GUOMI_ENABLE_HOST_ASSIST`（默认 ON，支持 `-DGUOMI_ENABLE_HOST_ASSIST=OFF` 关闭）**：[cuda_host_batch.h](src/core/cuda_host_batch.h)、[sm3_host_avx2.cpp](src/backends/cuda/sm3/sm3_host_avx2.cpp)（8-way AVX2 SM3/HMAC）与 [sm4_host_blocks.cpp](src/backends/cuda/sm4/sm4_host_blocks.cpp)（AVX2+GFNI 仿射 S-Box + VPCLMULQDQ 8 块 GHASH，单条 GCM 仍严格验完完整标签再释放明文、批量 GCM 逐条校验并清零失败项）仅在 Tier-3 大批量普通分页内存上与 CUDA 切分互不重叠后段——在 Core Ultra 7 265K 20 线程主机上推动 **SM3 Full `202.25 Gbps`（`OFF 159.72`） / SM3-HMAC `207.96 / 187.10 Gbps`（`OFF 162.53 / 142.11`）**、**SM4-ECB `199.44 Gbps`（`OFF 76.53`） / SM4-CTR `162.46 Gbps`（`OFF 68.94`） / SM4-GCM Single `137.20 / 133.32 Gbps`（`OFF 73.67 / 67.00`） / Batch `111.35 / 137.69 Gbps`（`OFF 61.20 / 61.84`）**。

| `v15.0` 算子（RTX 5060 Ti, 10-run 均值） | 规模 / 每报文开销 | Tier-1/2 纯 GPU 实测 *(vs v14.6)* | 延迟 (ms) / CV | 严格 UB（沿用 `v14.6`） | 第一性原理 `% of UB` | Tier-3 端到端 (`bench_e2e`, 默认 / `OFF` 对照) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **SM2 Sign / Verify** *(T1)* | `9.44M` / `590K` (`w=24`) | **279.51M / 11.32M** *(-0.39% / +0.04%)* | `33.76 / 52.10` | `283.28M / 11.87M` | **98.67% / 95.37%** | **Sign `19.68M` (1.27×) / Ver `17.80M` (1.18×)** *(纯 GPU)* |
| **SM3 Full-Msg Padded** *(T2)* | `256K × 1 KiB` (17 压) | **2,552.12 Gbps** *(+0.83%)* | `0.841` / `0.15%` | `2,603.65 Gbps` *(0-HBM)* | **98.02%** | **202.25 Gb/s** (`1.25×` · `OFF 159.72`, `N=1 71 µs`) |
| **SM3-HMAC Shared-Key** *(T2)* | `256K × 1 KiB` (18 压) | **2,435.81 Gbps** *(-0.10%)* | `0.882` / `0.16%` | `2,458.88 Gbps` *(0-HBM)* | **99.06%** | **207.96 Gb/s** (`1.26×` · `OFF 162.53`, `N=1 72 µs`) |
| **SM3-HMAC Multi-Key** *(T2)* | `256K × 1 KiB` (20 压) | **2,169.27 Gbps** *(+0.55%)* | `0.990` / `0.08%` | `2,213.08 Gbps` *(0-HBM)* | **98.02%** | **187.10 Gb/s** (`1.28×` · `OFF 142.11`) |
| **SM4-GCM Single-Stream AEAD** *(T2)* | `108 MiB` 随机负载 | **1,303.14 Gbps** *(-0.10%)* | `0.695` / `0.68%` | `1,423.64 Gbps` *(0-HBM)* | **91.54%** | **137.20 / 133.32 Gb/s** 密/解 (`OFF 73.67 / 67.00`) |
| **SM4-GCM Batch Multi-Key** *(T2)* | `65,536 × 1 KiB` 独立密钥 | **780.03 Gbps** *(-0.46%)* | `0.688` / `0.46%` | `843.11 Gbps` *(0-HBM)* | **92.52%** | **111.35 / 137.69 Gb/s** 密/解 (`OFF 61.20 / 61.84`) |
| **SM4-CTR / ECB (BS32)** *(T1)* | `108 MiB` 随机负载 | **1,624.13 / 1,584.69 Gbps** | `0.558 / 0.572` | `1,702.94 / 1,634.28` | **95.37% / 96.97%** | **162.46 / 199.44 Gb/s** (`OFF 68.94 / 76.53`) |
| **SM9 G1 Fix / G2 Fix / Pairing** | `4.72M` / `3.54M` / `442K` | **207.99M (+0.85%) / 72.73M / 1.532M** | `22.7 / 48.7 / 288.8` | `213.70M / 73.94M / 1.560M` | **97.32% / 98.36% / 98.20%** | **Decap `506K` (1.17×) / Ver `494K` (1.10×) / KA `4.30M`** *(纯 GPU)* |

> **屋顶线与校验口径说明**：`v15.0` 严格沿用 `v14.6` 在 `2,790 MHz` 基线上收紧的全部 29 项上限（零放宽、`0` 项超 `100%`），24 项规范均值首达 **`96.00%`**（SM2 `96.72%`、SM3 全 5 项 `96.63%` [24 项 2 项 `94.02%`]、SM9 `96.05%`、SM4 全 4 项 `94.10%` [24 项 2 项 `96.17%`]）、5 项 AEAD/MAC 均值 **`95.83%`**、29 项综合均值 **`95.97%`**（全项严格落于 **`[91.31%, 99.06%]`**）。`v15_0_bench_all_5060ti.jsonl` 与 `v15_0_bench_e2e_5060ti.jsonl` 中 SM4-GCM 均于计时外执行**100% 全量 CPU 参考比对与篡改拒绝检验**（`cpu_ref_full+tamper`）。

---

## 3. 12 款 NVIDIA GPU 实测矩阵（`sm_86`–`sm_120` · 全 12 卡 `v15.0` 全量复测）

- **完整数据与双前端看板**：**[在线交互看板](https://lcy1317.github.io/guomi-gpu/)** · [408 行明细 CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [`docs/index.html`](docs/index.html)
- **说明**：全部 **12 款 NVIDIA GPU**（7 款自有裸机 + 5 款云端实例，共 408 行 = `204` 行 Tier-1 原语 + `204` 行 Tier-2 显存驻留方案/AEAD/HMAC）均已完成 **`v15.0` 全 34 算子 10-run 全校验复测**（修复 `k_sm9_miller_v6` 在 `sm_86`/`sm_89` 下的 `ptxas` 栈序言下沉缺陷并通过全 6 架构 SASS 审计）。受频点、功耗墙与显存带宽差异影响，同架构不同实例间存在一定性能浮动，请使用 `--json` 记录完整硬件与逐轮原始耗时。

| GPU 型号 | 环境 | 架构 / SMs / VRAM | SM3 Multi | SM4-CTR 最强 | SM2 摘要签名 | SM2 Verify | SM9 Pairing | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | Vast.ai (320W) | `sm_86` · 68 · 10GB | **3,052.5 Gbps** | **1,904.4 Gbps** | **294.2M** | **11.32M** | **0.95M** | **0.93M** / `0.91M` |
| **RTX 4060 Ti** | 裸机 | `sm_89` · 34 · 8GB | **1,326.2 Gbps** | **964.0 Gbps** | **127.6M** | **7.06M** | **0.93M** | **0.88M** / `0.86M` |
| **RTX 4070 SUPER** | 裸机 | `sm_89` · 56 · 12GB | **3,527.3 Gbps** | **1,726.8 Gbps** | **278.5M** | **14.40M** | **1.87M** | **1.78M** / `1.74M` |
| **RTX 4080 SUPER** | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,811.8 Gbps** | **2,522.8 Gbps** | **372.1M** | **18.95M** | **2.42M** | **2.31M** / `2.25M` |
| **RTX 4090** | 裸机 | `sm_89` · 128 · 24GB | **6,909.0 Gbps** | **3,628.2 Gbps** | **540.1M** | **30.08M** | **4.02M** | **3.85M** / `3.68M` |
| **RTX 5060** | 裸机 | `sm_120` · 30 · 8GB | **2,240.3 Gbps** | **1,354.3 Gbps** | **230.1M** | **9.08M** | **1.23M** | **1.16M** / `1.13M` |
| **RTX 5060 Ti** | 裸机 | `sm_120` · 36 · 16GB | **2,870.1 Gbps** | **1,624.1 Gbps** | **279.5M** | **11.32M** | **1.53M** | **1.45M** / `1.41M` |
| **RTX 5070** | Vast.ai (180W) | `sm_120` · 48 · 12GB | **3,571.6 Gbps** | **2,156.9 Gbps** | **352.9M** | **14.54M** | **1.96M** | **1.86M** / `1.80M` |
| **RTX 5070 Ti** | 裸机 | `sm_120` · 70 · 16GB | **5,198.2 Gbps** | **3,054.3 Gbps** | **492.5M** | **20.64M** | **2.83M** | **2.68M** / `2.59M` |
| **RTX 5080** | 裸机 | `sm_120` · 84 · 16GB | **5,721.7 Gbps** | **3,446.9 Gbps** | **546.5M** | **23.32M** | **3.16M** | **3.00M** / `2.90M` |
| **RTX 5090** | Vast.ai (575W) | `sm_120` · 170 · 32GB | **12,085.4 Gbps** | **5,876.3 Gbps** | **1,057.9M** | **47.63M** | **6.57M** | **6.26M** / `6.01M` |
| **B200** | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,232.8 Gbps** | **4,924.9 Gbps** | **756.1M** | **24.03M** | **3.61M** | **3.45M** / `3.34M` |

**12 款 NVIDIA GPU AEAD / HMAC 与 1 KiB 完整填充实测（Tier-2，10 轮均值，Gbps · 全 12 卡 `v15.0`）**：

| GPU 型号 | SM3 Full-Msg (1 KiB) | SM3-HMAC Shared (1 KiB) | SM3-HMAC Multi (1 KiB) | SM4-GCM Single-Stream | SM4-GCM Batch (1 KiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | **2,775.9** | **2,672.2** | **2,391.3** | **1,516.9** | **780.3** |
| **RTX 4060 Ti** | **1,250.1** | **1,140.2** | **1,200.6** | **660.6** | **632.6** |
| **RTX 4070 SUPER** | **3,386.8** | **3,253.4** | **2,962.6** | **1,549.5** | **877.1** |
| **RTX 4080 SUPER** | **4,520.5** | **4,332.6** | **4,031.0** | **2,260.8** | **1,364.4** |
| **RTX 4090** | **6,355.4** | **5,992.1** | **5,744.2** | **3,299.6** | **1,601.7** |
| **RTX 5060** | **1,940.1** | **1,830.6** | **1,648.9** | **1,065.9** | **647.5** |
| **RTX 5060 Ti** | **2,552.1** | **2,435.8** | **2,169.3** | **1,303.1** | **780.0** |
| **RTX 5070** | **3,182.7** | **3,070.8** | **2,667.9** | **1,682.0** | **1,044.8** |
| **RTX 5070 Ti** | **4,515.8** | **4,395.5** | **3,923.3** | **2,358.2** | **1,367.1** |
| **RTX 5080** | **4,996.3** | **4,864.3** | **4,390.1** | **2,734.0** | **1,502.1** |
| **RTX 5090** | **9,821.7** | **9,726.9** | **8,805.7** | **4,970.6** | **2,257.6** |
| **B200** | **7,181.3** | **6,824.6** | **6,027.8** | **2,993.5** | **1,708.9** |

### 3.1 华为昇腾 Ascend 910B2 NPU（`CANN` 历史基线 · 纯 AIV 向量核实现 · `v13.2`）

- **当前实现**在 SM2 签名与公钥派生时清理包含私密数据的临时区。SM9 可复用已验证主公钥生成的公开表。参见[910B2 合并版 v15 与 v13.2 同卡对照](benchmarks/results/v15_0_ascend910b2_report.md)。下表保留原 v13.2 结果。
- **架构与矩阵核（AIC）使用边界**：Ascend 910B2（`dav-2201` @ 1.80 GHz）采用 **48 个 AI Vector（AIV）向量核 + 24 个 AI Cube（AIC）矩阵核** 的分离式达芬奇架构。当前 `CANN` 后端**仅在全部 48 个 AIV 向量核上满核执行，未启用 24 个 AIC 矩阵核（AIC 利用率为 0%）**——原因在于 SM3/SM4 的位运算与 S-Box 查表，以及 SM2/SM9 的 256-bit 精确大数模算术无法直接映射至 FP16/BF16/INT8 脉动矩阵乘法单元（利用 INT8 Cube 协同加速大数多项式乘法属于后续跨核协同研究方向）。因此，下表给出的 **95.60%** 综合屋顶线利用率严格对应 **48 核 AIV 实测孤立原语上限**（48 AIV `int32` 向量乘实测峰值 `2.60 TOPS`，192 MiB 共享 L2 实测 `6,119.2 GB/s`，64 GiB HBM2e 实测 `1,322.3 GB/s`），并不代表整卡含 AIC 矩阵单元的 TDP 满载。
- **构建与验证**请先在当前终端配置 CANN 9.0.0 环境。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -B build_cann -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_CANN=ON -DGUOMI_CANN_ARCH=dav-2201
cmake --build build_cann -j$(nproc)
ctest --test-dir build_cann --output-on-failure
```

- **Ascend 910B2 实测汇总（`v13.2.0` · CANN 9.0.0 · 48 AIV · 10 轮均值，完整 28 算子与 39 项 Tier-3 报告见 [`v13_2_ascend910b2_report.md`](benchmarks/results/v13_2_ascend910b2_report.md)）**：
  - 26 项具备独立硬件上限的算子（原 24 项 + 2 项 SM3-HMAC）均严格 `<= 97.81%` 48-AIV 孤立上限，综合均值 **`95.60%`**（原 24 项均值 `95.46%`）；新增 2 项 SM4-GCM 算子以实测绝对吞吐如实列报（不捏造未测 UB），且不与 NVIDIA 同卡 CUDA 基线混算加速比：

| 算法族 | 算子数 | 关键实测吞吐（48 AIV, 10-run 均值） | 48-AIV 硬件 UB 均值（区间） |
| :--- | :---: | :--- | :---: |
| **SM4 & SM4-GCM** | 4 | CTR **`188.91 Gbps`** (`97.37%`) · ECB **`185.22 Gbps`** (`95.87%`) · **GCM Single `125.45 Gbps`** (CTR `97.4%` + 48-AIV VecGHASH) · **GCM Batch `32.41 Gbps`** (`2.48×` 2D 跨步 DMA) | **96.62%** (CTR/ECB) *(GCM 绝对值实测)* |
| **SM3 & SM3-HMAC** | 5 | Multi-Block **`282.00 Gbps`** (`96.96%`) · 1 KiB Padded **`253.61 Gbps`** (`97.54%`) · 64B **`247.39 Gbps`** (`94.78%`) · **HMAC Shared `240.27 Gbps`** (**`97.57%`**) · **HMAC Multi `215.98 Gbps`** (**`96.99%`**) | **96.77%** (`94.78%–97.57%`) |
| **SM2** | 4 | Sign **`9.39M op/s`** (`90.39%`) · Fixed PMul **`9.26M`** (`88.17%`) · Unknown PMul **`599.1K`** (`97.66%`) · Verify **`559.0K`** (`96.27%`) | **93.12%** (`88.17%–97.66%`) |
| **SM9 Core** | 7 | Pairing **`84.97K op/s`** (`96.94%`) · `G1` Fix **`7.32M`** / GLV **`706.1K`** · `G2` Fix **`2.39M`** (`97.81%`) / GLS **`328.9K`** · `GT` Fix **`1.14M`** / GLS **`191.7K`** | **95.91%** (`90.43%–97.81%`) |
| **SM9 Schemes** | 8 | IBS KeyGen **`6.44M`** / Sign **`431.2K`** / Verify **`78.40K`** (`Full 75.57K`) · IBE KeyGen **`2.29M`** / Encap **`431.7K`** (`Full 402.5K`) / Decap **`84.86K`** | **95.59%** (`90.20%–97.40%`) |
| **Tier-3 E2E & Workspace** | 39 | 公开 API 端到端 39/39 校验（SM3 1 KiB **`69.23`**、**SM3-HMAC `68.27 / 46.37`**、SM4-CTR **`37.35`**、**SM4-GCM Single `32.55 / 33.28`**、**Batch `12.53 / 11.82 Gbps`**、SM2 签名 **`454.4K op/s`**）；`GpuWorkspace` SM3 单/4 流 **`1.460× / 1.369×`**、**SM4-GCM 单/4 流 `1.700× / 1.610×`**（稳态 0 分配） | **综合 95.60%** (26 项测得 UB · 28/28 全验) |

### 3.2 沐曦曦云 MetaX C550 GPU（`MACA` 历史基线 · MACA 3.10.2 · `v13.2`）

- **当前实现**采用 v15 的主机 GHASH 合并算法与 x86-64 SM9 公开配对实现。参见[C550 合并版 v15 与 v13.2 同卡对照](benchmarks/results/v15_0_c550_report.md)。下表保留原 v13.2 结果。
- **硬件架构与第一性原理屋顶线口径**：MetaX C550（`xcore1002`）具备 **104 个 AP（每 AP 4 个 PEU，主频 1.60 GHz，原生 wave64 执行）**、**8.0 MiB 共享 L2**（孤立只读带宽实测 `4,228.39 GB/s`）与 **64 GiB HBM2e**（只读流带宽实测 `1,612.45 GB/s`、读写拷贝 `1,408.71 GB/s`）。下表全部硬件上限（UB）均由同机独立微基准直接测量（零人工经验系数）：原 24 项规范算子均值 **`94.69%`**，2 项新增 **SM4-GCM AEAD** 算子分别达 **`96.63%`**（52 KiB LDS OptD，`+58.2%` vs BS32）与 **`97.88%`**（64 KiB 0-BC 零溢出 Shoup4，`3.04×` vs Karatsuba），**26 项综合均值 `94.89%`**（全项 `<= 98.58%` UB；SM3-HMAC 达 `100.5% / 101.0%` 理想压缩次数缩放，零包装开销），不与 NVIDIA 同卡 CUDA 基线混算加速比。
- **构建与验证**请先在当前终端配置 MACA 3.10.2 环境。

```bash
export PATH=/opt/maca/bin:$PATH
cmake -B build_maca -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_MACA=ON
cmake --build build_maca -j$(nproc)
ctest --test-dir build_maca --output-on-failure
```

- **MetaX C550 实测汇总（`v13.2.0` · MACA 3.10.2 · 104 APs · 10 轮均值，完整 34 算子与 39 项 Tier-3 报告见 [`v13_2_metax_c550_report.md`](benchmarks/results/v13_2_metax_c550_report.md)）**：

| 算法族 | 算子数 | 关键实测吞吐（104 APs, 10-run 均值） | 第一性原理硬件 UB 均值（区间） |
| :--- | :---: | :--- | :---: |
| **SM4 & SM4-GCM** | 4 *(+2 BS32)* | CTR **`2,108.41 Gbps`** (`94.73%`) · ECB **`2,111.24 Gbps`** (`94.86%`) · **GCM Single `1,054.29 Gbps`** (**`96.63%`**) · **GCM Batch `397.78 Gbps`** (**`97.88%`**, `3.04×`)；BS32 `1,622.9 / 1,451.3 Gbps` | **CTR/ECB 94.79% · GCM 97.26%** (`94.73%–97.88%`) |
| **SM3 & SM3-HMAC** | 5 | 64B **`2,291.72 Gbps`** (`92.82%`) · Multi-Block **`2,648.25 Gbps`** (`95.05%`) · 1 KiB Padded **`2,263.83 Gbps`** (`86.33%` 0-LDS) · **HMAC Shared `2,148.50 Gbps`** (`100.5%` 压缩缩放) · **HMAC Multi `1,943.25 Gbps`** (`101.0%`) | **93.93%** (T1) · **86.75% / 87.18%** (0-LDS ALU) |
| **SM2** | 4 | Sign **`202.75M op/s`** (`90.08%`) · Fixed PMul **`169.93M`** (`88.23%`) · Unknown PMul **`8.90M`** (`96.06%`) · Verify **`8.55M`** (`94.93%`) | **92.32%** (`88.23%–96.06%`) |
| **SM9 Core** | 7 | Pairing **`1.375M op/s`** (`98.58%`) · `G1` Fix **`200.32M`** / GLV **`14.13M`** · `G2` Fix **`76.40M`** / GLS **`5.30M`** · `GT` Fix **`32.73M`** / GLS **`3.36M`** | **94.98%** (`92.80%–98.58%`) |
| **SM9 Schemes** | 9 *(+3 Full)* | IBS KeyGen **`177.86M`** / Sign **`9.86M`** / Verify **`1.305M`** (`Full 1.266M`) · IBE KeyGen **`72.31M`** / Encap **`9.86M`** (`Full 8.57M`) / Decap **`1.366M`** (`98.16%`) · KA KeyGen **`72.41M`** / MsgExch **`14.14M`** (`Full 13.04M`) / SKeyGen **`938.8K`** | **95.67%** (`93.62%–98.16%`) |
| **Tier-3 E2E & Workspace** | 39 | 公开 API 端到端 39/39 校验（SM3 1 KiB **`58.94`**、**SM3-HMAC `58.99 / 54.50`**、SM4-CTR **`31.75`**、**SM4-GCM Single `23.01 / 23.02`**、**Batch `26.83 / 26.40 Gbps`**、SM2 签名 **`1.95M op/s`**）；`GpuWorkspace` SM3 单/4 流 **`1.328× / 5.526×`**、**SM4-GCM `1.414× / 1.932×`**、SM9-IBS 验签 **`1.909× / 3.824×`**（稳态 0 分配） | **综合 94.89%** (26 项含 GCM · 34/34 全验) |

---

## 4. 后端能力矩阵、标准测试向量来源与安全边界

### 4.1 后端能力矩阵

| 后端 | 编译条件 | 可调用能力 | 自动化验证 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| `cuda` | `-DGUOMI_ENABLE_CUDA=ON`（`main` 默认） | 完整 SM2（含 DER-to-bitmap 批验签）、SM3 + **SM3-HMAC**（共享/多密钥批量）、SM4（`CTR128`/`CTR32`, `ECB`, **单流/多密钥批量 `GCM` AEAD**）、SM9（`H1`、IBS、IBE-KEM、KA）同步/异步批量接口，`GpuWorkspace` 多流工作区与 SM4-GCM / SM9 表缓存，`OpenSMX::c_api` C99 ABI（`69` 符号） | `test_all`（41 项）、`test_v13_engineering`、`test_stability_soak`、`demo_guomi`、`test_consumer_install.py`（71/71 头文件 + 69/69 ABI）、可选 `gmssl_interop`（24 项）与 `openssl_diff` | **已实现** |
| `cann` | `-DGUOMI_ENABLE_CANN=ON` | 完整 SM2、SM3 + **SM3-HMAC**、SM4（`CTR`/`ECB` + **单流/批量 `GCM` AEAD**）、SM9（`H1`、IBS、IBE-KEM、KA）同步/异步批量接口、多流 `GpuWorkspace` 与 SM9 主公钥缓存、`OpenSMX::c_api` C99 ABI（`69` 符号，**仅使用 48 AIV 向量核，未使用 24 AIC 矩阵核**） | `ctest`, `bench_all`, `bench_e2e` | 按需编译 |
| `maca` | `-DGUOMI_ENABLE_MACA=ON` | 完整 SM2（含 DER-to-bitmap 批验签）、SM3 + **SM3-HMAC**、SM4（`CTR128`/`CTR32`, `ECB`, **单流/批量 `GCM` AEAD**）、SM9（`H1`、IBS、IBE-KEM、KA）同步/异步批量接口、多流 `GpuWorkspace` 与 SM4-GCM/SM9 缓存、`OpenSMX::c_api` C99 ABI（`69` 符号） | `ctest`, `bench_all`, `bench_e2e` | 按需编译 |
| `cpu` | 始终编译（`ON`/`OFF`） | `sm3_cpu`、`hash_messages_batch_cpu`、**`sm3_hmac_cpu` / `hmac_*_batch_cpu`**、`sm4_set_key_cpu`、`sm4_ecb_block_cpu`、`sm4_ctr_*_cpu`、`sm4_ecb_crypt_cpu`、**`sm4_gcm_encrypt/decrypt_cpu[_batch]`**、SM2 `compute_za_cpu[_checked]`、`compute_msg_digest_cpu[_checked]`、严格 DER 编解码、`DynamicDispatcher` | `test_cpu_smoke`、`test_v13_engineering`、`baseline_comparator_controls`（41 项） | **参考实现** |
| `opencl` | Stub 编译 | `is_available()` 返回 `false` | `test_all` 探测 | 计划中 |
| `kuda` | `-DGUOMI_ENABLE_KUDA=ON` | [v15 主库](src/backends/kuda/README.md)，通过 libkuda 加载和启动 SM2、SM3、SM4、SM9 内核，复用 C99 / C++17 接口与工作区 | `ctest`、`bench_all`、`bench_e2e` | 按需编译 |

### 4.2 标准对齐分层、测试向量溯源与安全边界

- **2026 国密标准三层对齐边界**：
  - **算法与工作模式层（OpenSMX `v15.0.0` 原生实现）**：SM3（**GB/T 32905-2016**）、**SM3-HMAC**（**RFC 2104** / **GB/T 15852.2-2012** / **RFC 8998**，对应 **GB/T 33560-2026** 标识 `1.2.156.10197.1.401.2`）、SM4（**GB/T 32907-2016**）、SM4-CTR/ECB 与 **SM4-GCM AEAD**（**GB/T 17964-2021** / **NIST SP 800-38D** / **RFC 8998**，对应 **GB/T 33560-2026** 标识 `1.2.156.10197.1.104.8`）、SM2 数字签名（**GB/T 32918.2-2016 / 32918.5-2017**）与 SM9（**GB/T 38635.2-2020**）。
  - **上层标识与 ASN.1 信封协议层（由调用方协议栈负责）**：密码应用 OID 编码（**GB/T 33560-2026**）、SM2 密码消息语法（**GB/T 35275-2026**，含 `DigestedData`/`AuthEnvelopedData` v2）、SM9 密码消息语法（**GB/T 47471-2026**）以及 TLS 1.3 握手记录层封装（**RFC 8998**）属于上层协议与 PKI 栈职责，可直接调用本库底层的 SM4-GCM / SM3-HMAC / SM2 / SM9 原语构建。
- **标准测试向量定位**：SM3 使用 **GB/T 32905-2016 附录 A** 示例 1 (`"abc"`) 与示例 2 (64B)；**SM3-HMAC** 覆盖 **RFC 2104** / **Wycheproof** 边界向量（0B/32B/64B/>64B 长密钥、空消息与跨块填充），并与 OpenSSL 3 `EVP_MAC` 及 GmSSL 3 `sm3_hmac` 双向交叉验证；SM4 使用 **GB/T 32907-2016 附录 A** 示例 1 及 1,000,000 次迭代示例 2；**SM4-GCM** 使用 **RFC 8998 Appendix A.1** 与 **GB/T 36624-2018 附录 C.5** 标准向量，覆盖任意 IV（含非 12B IV）、大 AAD（≥ 16 KiB 走 GPU GHASH）、全部 7 种合法 Tag 长度（`{4,8,12,13,14,15,16}`）、严格 $(2^{36}-32)$ 字节上限以及 OpenSSL 3 / GmSSL 3 双向互操作；SM2 使用 **GB/T 32918.2-2016 / GB/T 32918.5-2017**；SM9 使用 **GB/T 38635.2-2020 / GM/T 0044.5-2016 附录 A–D**。
- **缓冲容量、编码契约与原子性 / RUP 安全**：公开 C++17 接口采用调用者分配主机缓冲；SM2 公钥为 64 字节原始 `x||y`（无 `0x04` 前缀），SM9 $G_1$/$G_2$ 点为带 `0x04` 前缀的 65/129 字节未压缩编码；SM2 DER 签名典型长度 70–72 字节；SM9 `klen` 范围为 `1 <= klen <= INT_MAX`。标记为敏感的缓冲（主机临时标量、SM4 轮密钥、HMAC 密钥状态及设备敏感缓冲）在 RAII 析构时执行尽力清零（best-effort cleanup）；`sm4_ctr_crypt_cuda` 失败时保持状态不变。首次回传前的失败保持输出缓冲不变，回传中途失败可能留下部分输出。**`sm4_gcm_decrypt_cuda` 在返回 `Status::VerifyFailed` 前不向主机 `pt_out` 写入任何未认证明文并清零设备端暂存显存；`sm4_gcm_decrypt_batch_cuda` 严格采用 RUP 安全顺序（先常量时间校验 Tag 再执行 CTR 解密，失败条目清零 `pt_out` 跨度）。**
- **已知边界**：整体 GPU/NPU 公开 API **尚未**经过形式化常量时间或物理侧信道评估；SM4-CCM、SM2 密钥交换以及上层 CMS/ASN.1 消息信封格式（GB/T 35275-2026 / GB/T 47471-2026）不在当前库范围内；`CANN` 的 Ascend 910B2 后端目前仅使用 48 个 AIV 向量核，未使用 24 个 AIC 矩阵核。

---

## 5. 许可证、推荐引用与参考文献

- **开源许可**：采用标准 **[MIT License](LICENSE.txt)**（与 [`LICENSE`](LICENSE) 一致）。
- **推荐引用**：若在学术论文或评测中使用 OpenSMX（`guomi-gpu`），建议引用本仓库（`https://github.com/lcy1317/guomi-gpu`，版本 `v15.0.0`）。

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Q. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO 22(3), Article 84, pp. 84:1–84:27 (2025). https://doi.org/10.1145/3736176
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES 2019(3), 340–398 (2019).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation 82(281), 555–579 (2013); K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO 2003, pp. 349–365.
5. 中国国家标准与 IETF/NIST 规范：**GB/T 32905-2016**（SM3）· **GB/T 15852.2-2012 / RFC 2104**（HMAC）· **GB/T 32907-2016**（SM4）· **GB/T 17964-2021 / NIST SP 800-38D / RFC 8998**（分组密码工作模式与 SM4-GCM AEAD）· **GB/T 32918.2-2016 / 32918.5-2017**（SM2）· **GB/T 38635.2-2020 / GM/T 0044.5-2016**（SM9）· **GB/T 33560-2026**（密码应用标识对照）。
