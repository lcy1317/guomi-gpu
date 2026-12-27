# OpenSMX (`guomi-gpu`)

**简体中文** | [English](README_EN.md)

面向 ISO/IEC 与 GB/T 国家密码标准（**SM2 / SM3 / SM4 / SM9**）的模块化 C++17 / C99 / CUDA 批量密码计算库，支持按算法独立构建与标准 CMake 安装（`find_package(OpenSMX)`、`pkg-config`）、稳定 C99 ABI（`OpenSMX::c_api`）、可复用多流 GPU 工作区（`GpuWorkspace`）、按机器校准的 CPU/GPU 动态调度器（`DynamicDispatcher`），以及常驻 CPU 参考实现（华为昇腾 **Ascend 910B2 / CANN** 后端维护于独立 [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) 分支；沐曦曦云 **MetaX C550 / MACA** 后端维护于独立 [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) 分支；`OpenCL` / `KUDA` 在 `main` 上保留预留 HAL Stub，标注 `[Planned]`）。

- **当前版本**：`v14.5.0`（SM2 消除 `d_dA_inv1d_R` + `.L2::64B`、SM9 `uint4` SMEM + 配对 `fp4_sqr_x2`、公开主公钥复用 + 双 4-lane `Ppub` G1 窗口表、3 线程 OS CSPRNG 并发取样及 AVX2 非时序 3 MiB 主机暂存版：Tier-1 上 **`SM2 Sign`** 飙升 `+5.08%` 至 **`280.65M op/s`** [突破 `v14.4` 上限达 `103.10%`，`SM2 Fixed PMul` `+5.77%` 至 **`279.72M op/s`**]，**`SM9 Pairing`** 跃升 `+2.95%` 至 **`1.531M op/s`** [突破 `v14.4` 上限达 `100.12%`，`SM9-IBE Decap` `+3.05%` 至 `1.525M`、`SM9-KA SKeyGen` 至 `1.030M`]；Tier-3 新增独立公开主公钥单条复用 + 双 4-lane `Ppub` G1 窗口表、稀疏小批量 Miller `small_mul01` + `k_small_sq40`、SM2 3 线程并行取样及 AVX2 非时序主机暂存 [`cuda_host_transfer.h`](src/core/cuda_host_transfer.h)，推动 **SM9-KA MsgExch 狂飙 `2.55×` 至 `3.31M op/s`** [`N=1` **`246 µs`** = **`3.03×`**]、**SM9-IBE Encap `1.81×` 至 `1.22M op/s`** [`N=1` **`624 µs`** = **`2.00×`**]、**SM9-IBS Sign `1.22×` 至 `746.7K op/s`** [`N=1` **`1.17 ms`** = **`1.23×`**]、**SM9-KA SKeyGen `1.20× / 1.20×` 至 `289.4K / 291.8K op/s`**、**SM9-IBS Verify / IBE Decap `1.07× / 1.07×` 至 `363.6K / 430.1K op/s`**、**SM2 Raw Sign `1.08×` 至 `9.75M` / Sign+DER `1.17×` 至 `9.86M op/s`**、**SM3-HMAC Shared `135.48 Gbps` (`1.08×`) / Multi `127.89 Gbps` (`1.10×`)** 与 **SM4-CTR `61.38 Gbps` (`1.12×`) / SM4-GCM 解密 `60.86 Gbps` (`1.14×`)**；保持 `SOVERSION 1` 向后兼容 C99 ABI，`71/71` C++ 声明与 `69/69` C99 符号 100% 可链接；RTX 5060 Ti 严格按实测 `R_SM2 = 34.34 Gmul/s`、SM2 Sign `89.9 M2-eq + 352B` 及实测 `fp12_mul_sparse_v11` 延迟归约 `13,934 M-eq` 上调上限后，全 29 项屋顶线严格落于 **`[90.13%, 99.10%]`**（`0` 项超 `100%`），24 项规范均值 **`95.45%`**、5 项 AEAD/MAC 均值 **`95.54%`**、29 项综合均值 **`95.47%`**；历史版本见 [`v14.4`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.4)、[`v14.3`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.3)、[`v14.2`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.2)、[`v14.1`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.1)、[`v14.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.0)、[`v13.2`](https://github.com/lcy1317/guomi-gpu/releases/tag/v13.2) 至 [`v12.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.0)） · **开源许可**：[MIT License](LICENSE.txt)（[`LICENSE`](LICENSE)）
- **已验证工具链**：
  - `sm_120`（RTX 5060 Ti, 16 GB）：**CUDA 13.2.78** + GCC 13.3 + CMake ≥ 3.18
  - `sm_89`（RTX 4090, 24 GB）：**CUDA 12.9.86** + CMake ≥ 3.18 *（注：CUDA 12.9.86 的 `ptxas` 编译 `sm9_api_cuda.cu` 的 `sm_120` 目标时会触发段错误，因此默认 CMake 在 CUDA `< 13.0` 时选择 `80;86;89;90`，在 CUDA `>= 13.0` 时选择 `80;86;89;90;100;120`，显式传入 `-DCMAKE_CUDA_ARCHITECTURES` 时始终尊重用户配置。）*
  - 纯 CPU 构建（`-DGUOMI_ENABLE_CUDA=OFF`）：无需 CUDA Toolkit 即可编译链接并通过 CTest `cpu_smoke`、`v13_engineering`（检测到 Python 3 时同时运行 `baseline_comparator_controls`）。
  - 华为昇腾 `dav-2201`（Ascend 910B2, 64 GiB HBM2e，独立 [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) 分支）：**CANN 9.0.0** + `bisheng` + GCC 12.3.1（openEuler 24.03 `aarch64`）。
  - 沐曦曦云 `xcore1002`（MetaX C550, 64 GiB HBM2e，独立 [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) 分支）：**MACA 3.10.2**（`mxcc` `-offload-arch native`）+ GCC 13.3 + Ninja（Ubuntu Linux `x86_64`）。默认 `main` 分支保持零 CANN / 零 MACA 依赖的原生 CUDA / CPU 构建。
- **模块化构建与工程验证（`v14.5`）**：
  - **按需编译与 100% 头文件可链接**：仅启用 SM3（`-DGUOMI_ENABLE_SM3=ON -DGUOMI_ENABLE_SM2=OFF -DGUOMI_ENABLE_SM4=OFF -DGUOMI_ENABLE_SM9=OFF`）时经 `nm` 审计零 SM2/SM4/SM9 与基准驱动符号（`15/15` SM3+HMAC 声明独立可链接）；[`tests/test_consumer_install.py`](tests/test_consumer_install.py) 逐一核验已安装 `sm2.h`/`sm3.h`/`sm4.h`/`sm9.h` 全部 **`71/71`** 个非内联声明可从安装前缀无错链接，以及 `libopensmx_c.so.14.5.0`（`SOVERSION 1`）精确导出全部 **`69/69`** 个 `opensmx_*` 符号且零 C++ 符号泄漏。
  - **可复用多流工作区与持久化缓存（[`benchmarks/results/v14_5_workspace_5060ti.csv`](benchmarks/results/v14_5_workspace_5060ti.csv)，`bench_workspace` 8 区块交替配对实测，逐轮全量输出校验）**：`GpuWorkspace`（每实例独立非阻塞 `cudaStream_t` + 256B 对齐显存/锁页内存池 + SM4-GCM 每密钥 76 KiB GHASH/BS32 表缓存 + SM9 主公钥表缓存，永不调用全局 `cudaDeviceSynchronize()`）在 RTX 5060 Ti 上实测：SM3（`N=1024 × 1 KiB`）单流 **`1.53×`**（`181.0 -> 118.0 µs/batch`）、4 流并发 **`3.11×`**（`7.04M -> 21.88M op/s`，注：多流 SM3 受宿主机内存/PCIe 拓扑影响，不同平台收益存在差异）；**SM4-GCM（`1 MiB` 单流 AEAD）**单流 **`289.8 µs/batch`**（较 `v13.2` `701.1 µs` 提速 **`2.42×`**，相对 legacy `449.1 µs` 配对 **`1.55×`**）、4 流并发 **`2.06×`**（`3,098 -> 6,396 op/s`，稳态 0 分配）；SM9-IBS 验签（`N=64`）在 `v14.5` 独立接口进一步凭借稀疏小批量 `small_mul01` + `k_small_sq40` 将单流独立耗时降至 `2.91 ms` 后，单流工作区（沿用单线程配对路径，`6.94 ms/batch`）相对独立接口呈 `0.42×`，而 **4 流并发仍快 `1.65×`**（`22,448 -> 37,118 op/s`，稳态 0 分配、320/320 首次 MPK 命中）。本机 5 算子校准归档于 [`benchmarks/results/v14_5_calibration_5060ti.json`](benchmarks/results/v14_5_calibration_5060ti.json)。
  - **长期多流稳定性与自动化验证**：CUDA 完整构建向 CTest 注册 `cpu_smoke`、`v13_engineering`（含 SM2 稀疏/空跨度回退、DER 边界/重叠、`511/512/513` 与 `2047/2048/2049` 并行取样边界、SM3 `Packed32` 多密钥流水线与 ≥32 MiB 重叠尾部校验、SM4 32 MiB+ 分块与非均匀 GCM 分区、SM9 30 对/块协作配对边界拒绝位图、KA `1..1024` vs `1025` G1 窗口表一致性、IBS/IBE 主公钥交替与换钥校验、IBE 解封装 `2048/2049` 协作阈值与非法尾点/私钥防泄漏及首次 MPK 命中等回归测试）、`compliance_all`（**`41`** 项标准检查，含 RFC 8998 / Wycheproof / 边界 IV·AAD·Tag·RUP 检验）、`v13_stability_soak`（4 流并发全校验长测，稳态工作区池新增分配 `0` 次、采样可用显存净下降 `0 bytes`、含 16 轮创建/销毁压力检验；无 GPU 时返回退出码 `77` 记为 `Skipped`）、`integration_demo` 与 `baseline_comparator_controls`（41 项对照，含 T1/T2 负载字节数语义检查）；开启可选依赖后新增 `gmssl_interop`（[GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) **`24`** 项互操作检查，含 SM3-HMAC 与 SM4-GCM 双向互验）与 `openssl_diff`（OpenSSL 3.x 独立跨库差分测试，含 `EVP_MAC`/`EVP_sm4_gcm` 与跨双流阈值稠密批量 GCM 差分校验）。
- **主机端到端 Tier-3 实测（RTX 5060 Ti, `v14.5`）**：SM3 1 KiB 完整填充 **`129.15 Gb/s`**（`1.06×`）、**SM3-HMAC 共享密钥 `135.48 Gb/s`**（`1.08×`） / **多密钥 `127.89 Gb/s`**（`1.10×`，`N=65,536 × 1 KiB`）；**SM4-CTR128 64 MiB `61.38 Gb/s`**（`1.12×`）、**SM4-ECB 64 MiB `66.02 Gb/s`**、**SM4-GCM 单流加密 `64.21 Gb/s` / 解密 `60.86 Gb/s`**（`1.14×`，`64 MiB`）、**SM4-GCM 多密钥批量加密 `53.84 Gb/s` / 解密 `54.91 Gb/s`**（`16,384 × 1 KiB`）；**SM2 64B 原文批量签名 `9.75M op/s`**（**`1.08×`**，Sign+DER **`9.86M op/s`** = **`1.17×`**，`N=1` `214 µs`）、**验签 `5.83M op/s`**（DER+Verify **`5.76M op/s`**，`N=1` `606 µs`）；**SM9-IBS KeyGen `4.99M op/s`**（`5.67×` vs `v13.2`，`N=1` `189 µs`）、**SM9-IBS Sign `746.7K op/s`**（**`1.22×`** vs `v14.4`，`N=1` `1.17 ms` = **`1.23×`**）、**SM9-IBS Verify `363.6K op/s`**（**`1.07×`** vs `v14.4` / **`5.16×`** vs `v13.2`，`N=1` `2.80 ms`）、**SM9-IBE Encap `1.22M op/s`**（**`1.81×`**，`N=1` `624 µs` = **`2.00×`**）、**SM9-IBE Decap `430.1K op/s`**（**`1.07×`**，`N=1` `2.46 ms`）、**SM9-KA MsgExch `3.31M op/s`**（**`2.55×`**，`N=1` `246 µs` = **`3.03×`**）、**SM9-KA SKeyGen `289.4K / 291.8K op/s`**（**`1.20× / 1.20×`**，`N=1` `2.96 / 2.95 ms` = **`1.21× / 1.20×`**）；同主机 1 KiB SM3 配对实验中，相对 8 性能核 OpenSSL 3 的首次中位交叉区间为 **`N=256–512`**（`N=512` 胜率 `33/33`），峰值 **`4.22×`**（`N=16,384`）。
- **14 加速器全量实测矩阵与双前端看板（RTX 5060 Ti `v14.5` · 其余 13 加速器 `v13.2`）**：覆盖 12 款 NVIDIA GPU（`sm_86`、`sm_89`、`sm_100`、`sm_120`，408 行 = `204` 行 Tier-1 + `204` 行 Tier-2，其中本地裸机 **RTX 5060 Ti 已更新 `v14.5` 实测**，其余 11 款 NVIDIA GPU 如实保留 `v13.2` 实测标签）、华为昇腾 **Ascend 910B2**（独立 `CANN` 分支 `v13.2`，28 项 10-run 实测，仅使用 48 个 AIV 向量核、未使用 24 个 AIC 矩阵核，26 项测得 UB 算子综合经验屋顶线 **95.60%**，含 SM3-HMAC `97.57% / 96.99%` UB 与 SM4-GCM `125.45 / 32.41 Gbps`）及沐曦曦云 **MetaX C550**（独立 `MACA` 分支 `v13.2`，34 项 10-run 实测，104 APs 26 项综合屋顶线 **94.89%**、SM4-GCM 双算子均值 **97.26%** UB，看板合计 **14 加速器 / 470 行**）· **[在线交互看板](https://lcy1317.github.io/guomi-gpu/)** · [NVIDIA 12-GPU 明细 CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [Ascend 910B2 完整报告 (`CANN` 分支)](https://github.com/lcy1317/guomi-gpu/blob/CANN/benchmarks/results/v13_2_ascend910b2_report.md) · [MetaX C550 完整报告 (`MACA` 分支)](https://github.com/lcy1317/guomi-gpu/blob/MACA/benchmarks/results/v13_2_metax_c550_report.md)。

---

## 1. 快速开始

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

### 1.1 模块化组件与外部集成（`v14.2`）

外部工程可通过 `find_package(OpenSMX 14.2 REQUIRED COMPONENTS ...)` 或 `pkg-config` 按需链接，无需拉入未使用的密码算法或基准驱动：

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
- **Tier 3（`bench_e2e`、`bench_crossover`）**：主机到主机公开 C++17 API 端到端调用（含 PCIe H2D/D2H、同步及所需 OS CSPRNG）。公开 API **不在调用间常驻多 GB 基准表**。当前源码使用 [SM2 双 comb 表](scripts/generate_sm2_comb.py)（31.875 KiB）和 [SM9 公开 P1/P2 窗口表](scripts/generate_sm9_window_bases.py)（59,456 字节），均在编译期生成。SM9 独立接口从单条请求起按需构建与主公钥相关的 GT 表，工作区可跨调用复用。独立 IBS 验签和 KA 会话密钥生成在主公钥验证通过后并行计算相互独立的配对，批量上限为 8,192 条，额外配对结果最多占用 6 MiB。超出上限或无法分配配对缓存时使用串行路径。下方 RTX 5060 Ti 2.3 节归档对应 `v14.5.0`。所有 `bench_all` / `bench_e2e` 计时输出均在缓冲区复写与 JSONL 写盘**之前**直接校验（含 SM2 全部点乘与 SM9 全部 7 项 Tier-1 原语的抽样 GPU 参考内核核对），并如实记录 `verified`、`verify_method`、`n_checked`、`n_attempted`、`n_roundtrip_checked`、`runs`、`checked_runs`、`tamper_checked` 与 `includes_csprng`（`bench_e2e` 每进程校验最后一次留存批 `checked_runs=1`，`bench_crossover` 逐次校验每次计时调用）。
- **SM2 消息签验**对连续定长的 ID 或消息只传步长，连续变长数据传偏移数组。稀疏、重叠或含空记录的输入继续传完整偏移和长度。验签点乘直接使用后续点加所需的坐标表示。
- **SM9 公开主公钥**在支持 `unsigned __int128` 的 x86-64 主机上可由 CPU 计算配对和 13×16 项临时 GT 表。适用范围包括独立 IBS 签名、最多 8,192 条的 IBE 封装，以及下述小批量验签和密钥协商。IBS 走主机路径时，CPU 完整检查公开主公钥的编码、坐标、曲线方程和子群归属。变时主机运算只接收公开点，表按调用重建，耗时计入 Tier 3。
- **独立 SM9 接口的公钥复用**。上述主机路径按线程为签名和加密各保留最近一个通过校验的主公钥及其 384 字节配对值。每次调用都校验主公钥，按完整坐标匹配，换钥时重新配对。GT 窗口表每次重建。单次调用内，最多 1,024 条的 KA 消息交换和 IBE 封装还可共用临时 G1 窗口表。私钥、随机标量和调用结果不进入公钥缓存。同一主公钥的连续调用和轮换主公钥的耗时应分开比较。
- **签名及封装的系统随机数**。Linux x86-64 上，SM2 消息签名从 2,048 条起可在上传和计算摘要时并行取样。进程按需启动至多三个可复用的辅助线程，短暂轮询后休眠。并发调用未取得线程池时在调用线程取样。SM9 批量取样从 32 条起将拒绝后的重取合并为每次 64 个候选值。每个标量仍独立取样，保留原有重试上限，所有临时随机数在本次调用结束前清零。
- **大批量主机传输**。在支持 AVX2 的 Linux x86-64 主机上，至少 32 MiB 的连续定长 SM3、HMAC 及不重叠的 SM4 CTR 和 GCM 解密可以使用一条辅助线程和一份 3 MiB 的暂存区。SM3 上传使用四个 512 KiB 槽位，每两块并行填充，上传完成后在回传摘要时清零。SM4 上传使用三个 1 MiB 槽位，回传使用三个 512 KiB 槽位。最多同时占用两份暂存区，主程序可跨调用保留锁页注册。每次归还前清零。调用方已锁页、暂存区不可用或不满足分块条件时使用原传输路径。GCM 解密仍在标签验证成功后才回传明文。
- **SM9 小批量配对**适用于独立 IBE 解封装（最多 2,048 条），以及可用主机公开配对时的 IBS 验签（最多 2,048 条）和 KA 会话密钥生成（最多 1,024 条，每条两次配对）。[协作内核](src/backends/cuda/sm9/sm9_small_pairing.cu)每个线程块处理最多 30 对点。一个 warp 计算线函数，另外三个 warp 同时处理上一步的结果。每次调用额外申请的临时池小于 7.2 MiB，释放前清零。超过门槛或临时池显存不足时沿用原路径。独立接口的固定基 P1 点乘和表驱动 GT 幂运算仍可在最多 1,024 条时使用四线程协作，工作区缓存策略保持不变。
- **大批量公开接口**。SM 12.0 上，SM2 验签按每组 128 条分配，组数不超过 SM 数量时并行计算两个点乘。独立 SM9 IBE 封装在主公钥验证后可并行生成密文点与配对表，发生重试时使用新随机数重新计算密文点。
- **SM4 传输**。在输入输出互不重叠时，32 MiB 及以上的独立 ECB 和使用自有流的 GCM 加密可按 16 MiB 分块，并在调用内使用一个辅助主机线程回传结果。GCM 单条解密仍先验标签。自有流的批量 GCM 在至少 4,096 条、总载荷至少 8 MiB、消息等长连续且输入输出分离时可分两组传输。调用方提供的流保留原来的执行顺序。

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

### 2.2 RTX 3080 (10 GB, `sm_86`, 68 SMs) `v13.2` Tier-1 与 AEAD/MAC 对照

GAPS 论文（*Cybersecurity* 2024，Table 3–4）在 **RTX 3080 (10 GB, 68 SMs)** 上评测了 SM9 原语。在 10 GB RTX 3080（总显存 `< 11,264 MiB`）上，OpenSMX 自动启用 **`G1 w=22`**（705 MiB）、**`G2 w=22`**（768 MiB），并在可用显存 `>= 6,500 MiB`（`6.35 GiB`）时启用 **`GT25`**（4.51 GiB，否则降级至 `GT22` 1.125 GiB）。下表源自 `v13.2` 全量复测矩阵 [`guomi_v12_gpu_matrix.csv`](benchmarks/results/guomi_v12_gpu_matrix.csv)（Vast.ai Spain, 320W），严格区分**同型号文献参考值**与**同型号已验证开源基线**，且不对工作负载/模式不等价项（如 `SM3 Multi-Block`、SM3-HMAC 与 SM4-GCM）计算倍率：

| 算子（RTX 3080 实际执行路径） | 对照基线（口径） | **OpenSMX `v13.2` 实测（RTX 3080）** | 比值 | 延迟 (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SM9 Pairing `e(P1, P2)`** *(Coop3)* | 158,991.15 op/s *(GAPS T4, 同型号文献)* | **898,851 op/s** | **5.65×** | 232.40 | 0.060% |
| **SM9 G1 PM (GLV)** | 2,585,630.99 op/s *(GAPS T4, 同型号文献)* | **15,105,871 op/s** | **5.84×** | 27.66 | 0.057% |
| **SM9 G1 fixed PM (`w=22`, 705 MiB)** | 26,870,530.82 op/s *(GAPS T4, 同型号文献)* | **197,082,495 op/s** | **7.33×** | 12.01 | 0.050% |
| **SM9 G2 PM (GLS)** | 633,402.68 op/s *(GAPS T4, 同型号文献)* | **5,489,836 op/s** | **8.67×** | 76.10 | 0.046% |
| **SM9 G2 fixed PM (`w=22`, 768 MiB)** | 5,189,675.14 op/s *(GAPS T4, 同型号文献)* | **62,837,527 op/s** | **12.11×** | 28.81 | 11.504% |
| **SM9 GT Exp (GLS)** | 313,821.32 op/s *(GAPS T4, 同型号文献)* | **3,955,284 op/s** | **12.60×** | 52.81 | 1.490% |
| **SM9 GT fixed Exp (`GT25`, 4.51 GiB)** | 936,094.84 op/s *(GAPS T4, 同型号文献)* | **29,359,212 op/s** | **31.36×** | 30.83 | 0.152% |
| **SM2 摘要签名 (`w=24`, 5.00 GiB)** | 8,211,450.5 op/s *(gECC, 同型号基线)* | **289,101,904 op/s** | **35.21×** | 15.41 | 0.360% |
| **SM2 Fixed PMul (`w=24`)** | 8,279,557.5 op/s *(gECC, 同型号基线)* | **282,493,472 op/s** | **34.12×** | 15.78 | 0.089% |
| **SM2 Verify (`0-inv`)** | 3,081,098.4 op/s *(gECC, 同型号基线)* | **11,288,593 op/s** | **3.66×** | 49.35 | 0.578% |
| **SM2 Unknown PMul** | 4,615,493.8 op/s *(gECC, 同型号基线)* | **11,848,658 op/s** | **2.57×** | 94.03 | 0.364% |
| **SM3 64B Block (64 MiB)** | 252.01 Gbps *(firefrogliu 64B, 同型号基线)* | **2,713.14 Gbps** | **10.77×** | 0.198 | 0.662% |
| **SM3 Multi-Block (425 MiB)** | — *(1 KiB 多块与 64B 基线口径不同)* | **3,056.20 Gbps** | — | 1.167 | 0.172% |
| **SM3-HMAC Shared / Multi (1 KiB)** *(T2)* | — *(无同口径 CUDA HMAC 基线)* | **2,705.80 / 2,471.86 Gbps** | — | 0.794 / 0.869 | 1.854% / 0.465% |
| **SM4-CTR (0-BC 32KB)** | 1,203.32 Gbps *(caixianzhang CTR, 同型号基线)* | **1,722.17 Gbps** | **1.43×** | 0.538 | 0.287% |
| **SM4-GCM Single / Batch (AEAD)** *(T2)* | — *(含 GHASH，与纯 CTR 口径不同)* | **1,435.22 / 638.60 Gbps** | — | 0.646 / 0.841 | 1.184% / 0.161% |

> **口径说明**：（1）Tier-1 SM2 摘要签名预生成设备端摘要/nonce、使用 5.00 GiB（5,124 MiB）`w=24` 固定表并复用密钥预处理逆元，与 2.1 节主机端完整消息签名口径不同；（2）`caixianzhang/SM4-GCM` 仅测其共享内存 SM4-CTR 内核（不含 GHASH）；（3）历史 `v12.0` 第三方对照的原始构建提交号未在当时归档，建议以 2.1 节可完全复放的公开 API 与 OpenSSL 3 配对实验作为主复现路径。

### 2.3 RTX 5060 Ti Tier-1/Tier-2/Tier-3 `v14.5` 实测与严格重校准第一性原理屋顶线

在 16 GB RTX 5060 Ti（`sm_120`, 36 SMs, CUDA 13.2.78；实测持续 Boost 中位主频 **`2,790 MHz`** [289/460 采样]，GDDR7 纯只读 `423.21 GB/s`、纯只写 `424.03 GB/s` → 单向叠加 `1,694.49 Gbps`，`.cs` 拷贝 `385.81 GB/s`；实测孤立配对模乘 `R_SM2 = 34.34 Gmul/s` [单流 `34.08 Gmul/s`]、对齐 `2,790 MHz` `R_SM9 = 21.73 Gmul/s`）上运行 `bench_all --runs 10 --json benchmarks/results/v14_5_bench_all_5060ti.jsonl`（**36/36 全验**，含 SM4-GCM Batch `65,536/65,536` 全量 CPU 校验 + 篡改检验）与 `bench_e2e --runs 10 --json benchmarks/results/v14_5_bench_e2e_5060ti.jsonl`（**39/39 全验**）：

- **29 项综合重校准屋顶线（`SM2 Sign` 与 `SM9 Pairing` 双双突破旧上限后严格收紧，全项 `[90.13%, 99.10%]`）**：`v14.5` 在 `v14.4` 统一 `2.79 GHz` 上限下有 **2 项算子突破 `100%`**——**`SM2 Sign`**（`280.65M op/s` = 旧上限 **`103.10%`**，`SM2 Fixed PMul` 达 `99.94%`）与 **`SM9 Pairing`**（`1.531M op/s` = 旧上限 **`100.12%`**，`SM9-IBE Decap` 达 `99.75%`）。严格按第一性原理仅向上收紧上限（绝不放宽）：（1）以 CUDA 13.2.78 实测配对 `fp_mul_x2` 更新 `R_SM2`（`33.75 -> 34.34 Gmul/s`），并按 `k_sm2_sign_s2` 消除 `d_dA_inv1d_R` 扣减 `-32 B` 与 `-0.5 M2-eq`（`90.4 M2-eq + 384 B -> 89.9 M2-eq + 352 B`，`SM2 Sign` UB 上调至 `283.28M`、`Fixed PMul` 至 `283.63M`）；（2）按 `0-HBM` 实测延迟归约 `fp12_mul_sparse_zstack_64_v11`（`35.35 M-eq` vs 非延迟教科书 `39.00 M-eq`，`76` 次调用净省 `277 M-eq`）将 `Pairing` 下界严格收紧至 `13,934 M-eq`（UB `1.560M`，并同步加法传播至 `IBE Decap`、`IBS Verify` 与 `KA SKeyGen`）。收紧后 **24 项规范去重均值 `95.45%`** [`90.13%–99.07%`]，**5 项 AEAD/MAC 均值 `95.54%`** [`90.46%–99.10%`]，**29 项综合均值 `95.47%`**（`0` 项超过 `100%`）。
- **`v14.5` 核心微架构与端到端升级（叠加 `v14.0`–`v14.4`）**：
  - **SM2 Tier-1 消除 `d_dA_inv1d_R` + `.L2::64B` 预取 & Tier-3 3 线程并行 CSPRNG**：`k_sm2_sign_s2` 改写 `s = (k + r)·(1 + dA)⁻¹ − r mod n` 彻底消除 `d_dA_inv1d_R`（省 32 B HBM 读与 1 次 256-bit 乘），`sm_100+` `ldcs_aff` 首载追加 `.L2::64B` 扇区预取——**Tier-1 `SM2 Sign` `+5.08%` 达 `280.65M op/s`**（`99.07%` UB）、**`SM2 Fixed PMul` `+5.77%` 达 `279.72M op/s`**（`98.62%` UB）；Tier-3 `Sm2BatchRandom` 在 `N >= 2,048` 时以至多 3 个可复用辅助线程（含 `getpid()` fork 防护）与上传/摘要重叠采样——推动 **SM2 Raw Sign `1.08×` 至 `9.75M op/s`**、**Sign+DER `1.17×` 至 `9.86M op/s`**。
  - **SM9 Tier-1 `uint4` SMEM + 配对 `fp4_sqr_x2` & Tier-3 主公钥复用 + 双 4-lane `Ppub` G1 窗口表 + 稀疏小批量**：`k_sm9_miller_v6` 将 SMEM 升级为 4×16B `uint4` 向量读写并外提 `neg_yP`/`x3P`，`k_exp_t_p1_v7_coop2` 改用配对归约 `fp4_sqr_x2`（`OCC=12`，`0` spill）——**Tier-1 `Pairing` `+2.95%` 达 `1.531M op/s`**（`98.17%` UB）、**`IBE Decap` `+3.05%` 达 `1.525M`**、**`IBS Verify` `+2.66%` 达 `1.453M`**、**`KA SKeyGen` `+2.03%` 达 `1.030M`**；Tier-3 新增单条已验公开主公钥线程复用、主机 `public_g1_windows` + GPU `k_sm9_public_g1_batch` 双 4-lane 窗口点乘及稀疏 `small_mul01` + `k_small_sq40`——推动 **KA MsgExch `2.55×` 至 `3.31M op/s`**（`N=1` `246 µs` = **`3.03×`**）、**IBE Encap `1.81×` 至 `1.22M op/s`**（`N=1` `624 µs` = **`2.00×`**）、**IBS Sign `1.22×` 至 `746.7K op/s`**、**KA SKeyGen `1.20×` 至 `289.4K / 291.8K op/s`**、**IBS Verify / IBE Decap `1.07×`**。
  - **SM3 / SM4 AVX2 非时序 3 MiB 主机暂存流水 [`cuda_host_transfer.h`](src/core/cuda_host_transfer.h)**：32 MiB 以上未锁页主机传输采用 AVX2 `_mm256_stream_si256` + 1 辅助线程分槽拷贝并在归还前清零（SM3 4×512 KiB 成对上传并与回传摘要重叠清零；SM4 3×1 MiB 上传 + 3×512 KiB 回传，GCM 解密仍在验签通过后回传）——推动 Tier-3 **SM3 Full `129.15 Gbps` (`1.06×`)**、**SM3-HMAC Shared `135.48 Gbps` (`1.08×`) / Multi `127.89 Gbps` (`1.10×`)**、**SM4-CTR `61.38 Gbps` (`1.12×`)** 与 **SM4-GCM 解密 `60.86 Gbps` (`1.14×`)**。

| `v14.5` 算子（RTX 5060 Ti, 10-run 均值） | 规模 / 每报文开销 | Tier-1/2 实测吞吐 *(vs v14.4)* | 延迟 (ms) / CV | 严格重校准 UB | 第一性原理 `% of UB` | Tier-3 端到端 (`bench_e2e`, $N=1$) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **SM2 Sign / Fixed PMul** *(T1)* | `9.44M` (`w=24`, 5.0 GiB) | **280.65M / 279.72M** *(+5.08% / +5.77%)* | `33.63 / 33.74` | `283.28M / 283.63M` | **99.07% / 98.62%** | **Sign `9.75M` (1.08×) / +DER `9.86M` (1.17×)** (`214 µs`) |
| **SM3 Full-Msg Padded** *(T2)* | `256K × 1 KiB` (17 压) | **2,540.68 Gbps** *(+0.31%)* | `0.845` / `0.14%` | `2,603.65 Gbps` *(0-HBM)* | **97.58%** | **129.15 Gb/s** (`1.06×`, `70 µs`) |
| **SM3-HMAC Shared-Key** *(T2)* | `256K × 1 KiB` (18 压) | **2,436.76 Gbps** *(+0.44%)* | `0.881` / `0.81%` | `2,458.88 Gbps` *(0-HBM)* | **99.10%** | **135.48 Gb/s** (`1.08×`, `71 µs`) |
| **SM3-HMAC Multi-Key** *(T2)* | `256K × 1 KiB` (20 压) | **2,157.14 Gbps** *(+0.13%)* | `0.996` / `0.14%` | `2,213.08 Gbps` *(0-HBM)* | **97.47%** | **127.89 Gb/s** (`1.10×`, `—`) |
| **SM4-GCM Single-Stream AEAD** *(T2)* | `108 MiB` 随机负载 | **1,287.87 Gbps** *(-2.21%)* | `0.703` / `1.76%` | `1,423.64 Gbps` *(0-HBM)* | **90.46%** | **64.21 / 60.86 Gb/s** 密/解 (`解 1.14×`, `94/93 µs`) |
| **SM4-GCM Batch Multi-Key** *(T2)* | `65,536 × 1 KiB` 独立密钥 | **784.65 Gbps** *(+0.43%)* | `0.684` / `0.38%` | `843.11 Gbps` *(0-HBM)* | **93.07%** | **53.84 / 54.91 Gb/s** 密/解 (`16 MiB`) |
| **SM4-CTR / ECB (BS32)** *(T1)* | `108 MiB` 随机负载 | **1,623.57 / 1,584.13 Gbps** | `0.558 / 0.572` | `1,702.94 / 1,634.28` | **95.34% / 96.93%** | **61.38 (`1.12×`) / 66.02 Gb/s** (`53 / 53 µs`) |
| **SM9 Pairing / KA SKey / GT** | `442K` / `442K` / `1.47M` | **1.531M (+2.95%) / 1.030M (+2.03%) / 36.21M** | `288.9 / 429.7 / 40.7` | `1.560M / 1.076M / 39.37M` | **98.17% / 95.69% / 91.97%** | **KA `3.31M` (2.55×) / Encap `1.22M` (1.81×) / SKey `291K` (1.20×)** |

> **屋顶线与校验口径说明**：`v14.5` 在 `2,790 MHz` 基线上严格收紧 `R_SM2 = 34.34 Gmul/s`、SM2 Sign `89.9 M2-eq + 352 B` 及 Pairing 延迟稀疏归约 `13,934 M-eq`（其余沿用 `R_SM9 = 21.73 Gmul/s`、KeyGen `11.34 M-eq` 与 `v14.2` 0-HBM 墙），24 项规范均值 **`95.45%`**（SM2 `96.96%`、SM3 全 5 项 `96.40%` [24 项 2 项 `93.92%`]、SM9 `95.18%`、SM4 全 4 项 `93.95%` [24 项 2 项 `96.14%`]）、5 项 AEAD/MAC 均值 **`95.54%`**、29 项综合均值 **`95.47%`**（全项严格落于 **`[90.13%, 99.10%]`**，`0` 项超 `100%`）。`v14_5_bench_all_5060ti.jsonl` 与 `v14_5_bench_e2e_5060ti.jsonl` 中 SM4-GCM 均于计时外执行**100% 全量 CPU 参考比对与篡改拒绝检验**（`cpu_ref_full+tamper`）。

---

## 3. 12 款 NVIDIA GPU 实测矩阵（`sm_86`–`sm_120` · RTX 5060 Ti `v14.5` / 其余 11 卡 `v13.2`）

- **完整数据与双前端看板**：**[在线交互看板](https://lcy1317.github.io/guomi-gpu/)** · [408 行明细 CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [`docs/index.html`](docs/index.html)
- **说明**：12 款 NVIDIA GPU（共 408 行 = `204` 行 Tier-1 原语 + `204` 行 Tier-2 显存驻留方案/AEAD/HMAC）中，本地裸机 **RTX 5060 Ti 已更新为 `v14.5` 全 34 算子实测**，其余 11 款 NVIDIA GPU（6 款自有裸机 + 5 款云端实例）均如实保留 `v13.2` 实测数据与版本标签。受频点、功耗墙与显存带宽差异影响，同架构不同实例间存在一定性能浮动，请使用 `--json` 记录完整硬件与逐轮原始耗时。

| GPU 型号 | 环境 | 架构 / SMs / VRAM | SM3 Multi | SM4-CTR 最强 | SM2 摘要签名 | SM2 Verify | SM9 Pairing | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | Vast.ai (320W) | `sm_86` · 68 · 10GB | **3,056.2 Gbps** | **1,722.2 Gbps** | **289.1M** | **11.29M** | **0.90M** | **0.89M** / `0.83M` |
| **RTX 4060 Ti** | 裸机 | `sm_89` · 34 · 8GB | **1,321.9 Gbps** | **1,028.3 Gbps** | **134.1M** | **7.14M** | **0.93M** | **0.88M** / `0.86M` |
| **RTX 4070 SUPER** | 裸机 | `sm_89` · 56 · 12GB | **3,527.1 Gbps** | **1,748.2 Gbps** | **273.8M** | **14.36M** | **1.84M** | **1.75M** / `1.70M` |
| **RTX 4080 SUPER** | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,800.0 Gbps** | **2,525.5 Gbps** | **367.2M** | **19.63M** | **2.47M** | **2.37M** / `2.28M` |
| **RTX 4090** | 裸机 | `sm_89` · 128 · 24GB | **6,900.3 Gbps** | **3,674.7 Gbps** | **531.9M** | **29.99M** | **3.90M** | **3.73M** / `3.57M` |
| **RTX 5060** | 裸机 | `sm_120` · 30 · 8GB | **2,245.7 Gbps** | **1,237.1 Gbps** | **224.9M** | **9.08M** | **1.18M** | **1.12M** / `1.08M` |
| **RTX 5060 Ti** *(v14.5)* | 裸机 | `sm_120` · 36 · 16GB | **2,861.1 Gbps** | **1,623.6 Gbps** | **280.6M** | **11.32M** | **1.53M** | **1.45M** / `1.41M` |
| **RTX 5070** | Vast.ai (180W) | `sm_120` · 48 · 12GB | **3,546.1 Gbps** | **1,979.2 Gbps** | **341.8M** | **14.32M** | **1.86M** | **1.76M** / `1.71M` |
| **RTX 5070 Ti** | 裸机 | `sm_120` · 70 · 16GB | **5,167.1 Gbps** | **2,829.9 Gbps** | **479.0M** | **20.58M** | **2.69M** | **2.54M** / `2.47M` |
| **RTX 5080** | 裸机 | `sm_120` · 84 · 16GB | **5,663.7 Gbps** | **3,189.4 Gbps** | **516.4M** | **23.13M** | **2.99M** | **2.85M** / `2.76M` |
| **RTX 5090** | Vast.ai (520W) | `sm_120` · 170 · 32GB | **11,235.4 Gbps** | **6,266.2 Gbps** | **934.9M** | **45.97M** | **6.15M** | **5.82M** / `5.61M` |
| **B200** | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,255.6 Gbps** | **4,530.7 Gbps** | **753.2M** | **24.05M** | **3.45M** | **3.30M** / `3.20M` |

**12 款 NVIDIA GPU AEAD / HMAC 与 1 KiB 完整填充实测（Tier-2，10 轮均值，Gbps · RTX 5060 Ti `v14.5` / 其余 `v13.2`）**：

| GPU 型号 | SM3 Full-Msg (1 KiB) | SM3-HMAC Shared (1 KiB) | SM3-HMAC Multi (1 KiB) | SM4-GCM Single-Stream | SM4-GCM Batch (1 KiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | **2,767.0** | **2,705.8** | **2,471.9** | **1,435.2** | **638.6** |
| **RTX 4060 Ti** | **1,189.2** | **1,184.1** | **1,125.4** | **693.0** | **509.3** |
| **RTX 4070 SUPER** | **3,386.9** | **3,232.2** | **2,966.7** | **1,599.6** | **752.0** |
| **RTX 4080 SUPER** | **4,550.6** | **4,417.3** | **4,148.2** | **2,331.0** | **1,013.4** |
| **RTX 4090** | **6,372.7** | **6,010.2** | **5,712.3** | **3,300.2** | **1,466.4** |
| **RTX 5060** | **1,929.8** | **1,781.8** | **1,640.4** | **996.2** | **535.5** |
| **RTX 5060 Ti** *(v14.5)* | **2,540.7** | **2,436.8** | **2,157.1** | **1,287.9** | **784.7** |
| **RTX 5070** | **3,132.5** | **2,951.6** | **2,710.8** | **1,559.7** | **797.5** |
| **RTX 5070 Ti** | **4,465.1** | **4,179.0** | **3,875.8** | **2,200.9** | **1,110.8** |
| **RTX 5080** | **4,939.8** | **4,640.4** | **4,329.6** | **2,524.3** | **1,119.2** |
| **RTX 5090** | **9,407.2** | **8,945.0** | **8,373.4** | **4,888.3** | **2,078.1** |
| **B200** | **7,215.1** | **6,847.5** | **6,084.5** | **2,724.9** | **1,431.7** |

### 3.1 华为昇腾 Ascend 910B2 NPU（独立 `CANN` 分支 · 纯 AIV 向量核实现 · `v13.2`）

- **分支隔离策略**：华为昇腾 Ascend C / CANN 后端完整维护在独立 [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) 分支（`v13.2.0` 已与 CUDA 后端同步补齐 **SM4-GCM AEAD** 与 **SM3-HMAC** 同步/异步公开接口、多流 `GpuWorkspace`、`DynamicDispatcher` 与 69 符号 C99 ABI），默认 `main` 分支保持零 CANN 依赖的原生 CUDA / CPU 构建，二者共用统一的交互看板数据展示（[`docs/index.html`](docs/index.html) / [在线看板](https://lcy1317.github.io/guomi-gpu/#sec-ascend)）。
- **架构与矩阵核（AIC）使用边界**：Ascend 910B2（`dav-2201` @ 1.80 GHz）采用 **48 个 AI Vector（AIV）向量核 + 24 个 AI Cube（AIC）矩阵核** 的分离式达芬奇架构。当前 `CANN` 后端**仅在全部 48 个 AIV 向量核上满核执行，未启用 24 个 AIC 矩阵核（AIC 利用率为 0%）**——原因在于 SM3/SM4 的位运算与 S-Box 查表，以及 SM2/SM9 的 256-bit 精确大数模算术无法直接映射至 FP16/BF16/INT8 脉动矩阵乘法单元（利用 INT8 Cube 协同加速大数多项式乘法属于后续跨核协同研究方向）。因此，下表给出的 **95.60%** 综合屋顶线利用率严格对应 **48 核 AIV 实测孤立原语上限**（48 AIV `int32` 向量乘实测峰值 `2.60 TOPS`，192 MiB 共享 L2 实测 `6,119.2 GB/s`，64 GiB HBM2e 实测 `1,322.3 GB/s`），并不代表整卡含 AIC 矩阵单元的 TDP 满载。
- **验证与复现**（需先切换至 `CANN` 分支并在安装 CANN 9.0.0 的昇腾设备上编译）：

```bash
git checkout CANN
cmake -B build_cann -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_CANN=ON -DGUOMI_CANN_ARCH=dav-2201
cmake --build build_cann -j$(nproc)
ctest --test-dir build_cann --output-on-failure   # 6/6 CTest PASS（含 SM3-HMAC / SM4-GCM 全量合规与 4 流稳定性长测）
```

- **Ascend 910B2 实测汇总（`v13.2.0` · CANN 9.0.0 · 48 AIV · 10 轮均值，完整 28 算子与 39 项 Tier-3 报告见 [`v13_2_ascend910b2_report.md`](https://github.com/lcy1317/guomi-gpu/blob/CANN/benchmarks/results/v13_2_ascend910b2_report.md)）**：
  - 26 项具备独立硬件上限的算子（原 24 项 + 2 项 SM3-HMAC）均严格 `<= 97.81%` 48-AIV 孤立上限，综合均值 **`95.60%`**（原 24 项均值 `95.46%`）；新增 2 项 SM4-GCM 算子以实测绝对吞吐如实列报（不捏造未测 UB），且不与 NVIDIA 同卡 CUDA 基线混算加速比：

| 算法族 | 算子数 | 关键实测吞吐（48 AIV, 10-run 均值） | 48-AIV 硬件 UB 均值（区间） |
| :--- | :---: | :--- | :---: |
| **SM4 & SM4-GCM** | 4 | CTR **`188.91 Gbps`** (`97.37%`) · ECB **`185.22 Gbps`** (`95.87%`) · **GCM Single `125.45 Gbps`** (CTR `97.4%` + 48-AIV VecGHASH) · **GCM Batch `32.41 Gbps`** (`2.48×` 2D 跨步 DMA) | **96.62%** (CTR/ECB) *(GCM 绝对值实测)* |
| **SM3 & SM3-HMAC** | 5 | Multi-Block **`282.00 Gbps`** (`96.96%`) · 1 KiB Padded **`253.61 Gbps`** (`97.54%`) · 64B **`247.39 Gbps`** (`94.78%`) · **HMAC Shared `240.27 Gbps`** (**`97.57%`**) · **HMAC Multi `215.98 Gbps`** (**`96.99%`**) | **96.77%** (`94.78%–97.57%`) |
| **SM2** | 4 | Sign **`9.39M op/s`** (`90.39%`) · Fixed PMul **`9.26M`** (`88.17%`) · Unknown PMul **`599.1K`** (`97.66%`) · Verify **`559.0K`** (`96.27%`) | **93.12%** (`88.17%–97.66%`) |
| **SM9 Core** | 7 | Pairing **`84.97K op/s`** (`96.94%`) · `G1` Fix **`7.32M`** / GLV **`706.1K`** · `G2` Fix **`2.39M`** (`97.81%`) / GLS **`328.9K`** · `GT` Fix **`1.14M`** / GLS **`191.7K`** | **95.91%** (`90.43%–97.81%`) |
| **SM9 Schemes** | 8 | IBS KeyGen **`6.44M`** / Sign **`431.2K`** / Verify **`78.40K`** (`Full 75.57K`) · IBE KeyGen **`2.29M`** / Encap **`431.7K`** (`Full 402.5K`) / Decap **`84.86K`** | **95.59%** (`90.20%–97.40%`) |
| **Tier-3 E2E & Workspace** | 39 | 公开 API 端到端 39/39 校验（SM3 1 KiB **`69.23`**、**SM3-HMAC `68.27 / 46.37`**、SM4-CTR **`37.35`**、**SM4-GCM Single `32.55 / 33.28`**、**Batch `12.53 / 11.82 Gbps`**、SM2 签名 **`454.4K op/s`**）；`GpuWorkspace` SM3 单/4 流 **`1.460× / 1.369×`**、**SM4-GCM 单/4 流 `1.700× / 1.610×`**（稳态 0 分配） | **综合 95.60%** (26 项测得 UB · 28/28 全验) |

### 3.2 沐曦曦云 MetaX C550 GPU（独立 `MACA` 分支 · MACA 3.10.2 · `v13.2`）

- **分支隔离策略**：沐曦曦云 MetaX MACA GPU 后端完整维护在独立 [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) 分支（`v13.2.0` 提供与 CUDA 后端完全对齐的 C++17 公开接口、全部 34 项 Tier-1/Tier-2 算子含 **SM4-GCM AEAD** 与 **SM3-HMAC**、多流 `GpuWorkspace`、`DynamicDispatcher` 与 69 符号 C99 ABI），默认 `main` 分支保持零 MACA 依赖的原生 CUDA / CPU 构建，三分支共用统一的交互看板数据展示（[`docs/index.html`](docs/index.html) / [在线看板](https://lcy1317.github.io/guomi-gpu/#sec-maca)）。
- **硬件架构与第一性原理屋顶线口径**：MetaX C550（`xcore1002`）具备 **104 个 AP（每 AP 4 个 PEU，主频 1.60 GHz，原生 wave64 执行）**、**8.0 MiB 共享 L2**（孤立只读带宽实测 `4,228.39 GB/s`）与 **64 GiB HBM2e**（只读流带宽实测 `1,612.45 GB/s`、读写拷贝 `1,408.71 GB/s`）。下表全部硬件上限（UB）均由同机独立微基准直接测量（零人工经验系数）：原 24 项规范算子均值 **`94.69%`**，2 项新增 **SM4-GCM AEAD** 算子分别达 **`96.63%`**（52 KiB LDS OptD，`+58.2%` vs BS32）与 **`97.88%`**（64 KiB 0-BC 零溢出 Shoup4，`3.04×` vs Karatsuba），**26 项综合均值 `94.89%`**（全项 `<= 98.58%` UB；SM3-HMAC 达 `100.5% / 101.0%` 理想压缩次数缩放，零包装开销），不与 NVIDIA 同卡 CUDA 基线混算加速比。
- **验证与复现**（需先切换至 `MACA` 分支并在安装 MACA 3.10.2 SDK 的曦云设备上编译）：

```bash
git checkout MACA
cmake -B build_maca -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_MACA=ON
cmake --build build_maca -j$(nproc)
ctest --test-dir build_maca --output-on-failure   # 6/6 CTest PASS（含 41/41 合规检查 [0 SKIP] 与 4 流稳定性长测）
```

- **MetaX C550 实测汇总（`v13.2.0` · MACA 3.10.2 · 104 APs · 10 轮均值，完整 34 算子与 39 项 Tier-3 报告见 [`v13_2_metax_c550_report.md`](https://github.com/lcy1317/guomi-gpu/blob/MACA/benchmarks/results/v13_2_metax_c550_report.md)）**：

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
| `cann` | 独立 [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) 分支（`-DGUOMI_ENABLE_CANN=ON -DGUOMI_ENABLE_CUDA=OFF`；`main` 不包含） | 完整 SM2、SM3 + **SM3-HMAC**、SM4（`CTR`/`ECB` + **单流/批量 `GCM` AEAD**）、SM9（`H1`、IBS、IBE-KEM、KA）同步/异步批量接口、多流 `GpuWorkspace` 与 SM9 主公钥缓存、`OpenSMX::c_api` C99 ABI（`69` 符号，**仅使用 48 AIV 向量核，未使用 24 AIC 矩阵核**） | `6/6` CTest PASS（`compliance_all` 含 SM3-HMAC / SM4-GCM 0 FAIL、4 流稳定性长测 0 HBM 泄漏）+ `3/3` 纯 CPU 回归 | **独立分支已实现** |
| `maca` | 独立 [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) 分支（`-DGUOMI_ENABLE_MACA=ON -DGUOMI_ENABLE_CUDA=OFF`；`main` 不包含） | 完整 SM2（含 DER-to-bitmap 批验签）、SM3 + **SM3-HMAC**、SM4（`CTR128`/`CTR32`, `ECB`, **单流/批量 `GCM` AEAD**）、SM9（`H1`、IBS、IBE-KEM、KA）同步/异步批量接口、多流 `GpuWorkspace` 与 SM4-GCM/SM9 缓存、`OpenSMX::c_api` C99 ABI（`69` 符号） | `6/6` CTest PASS（`compliance_all` 41/41 [0 SKIP]、4 流稳定性长测 0 HBM 泄漏）+ `3/3` 纯 CPU 回归 | **独立分支已实现** |
| `cpu` | 始终编译（`ON`/`OFF`） | `sm3_cpu`、`hash_messages_batch_cpu`、**`sm3_hmac_cpu` / `hmac_*_batch_cpu`**、`sm4_set_key_cpu`、`sm4_ecb_block_cpu`、`sm4_ctr_*_cpu`、`sm4_ecb_crypt_cpu`、**`sm4_gcm_encrypt/decrypt_cpu[_batch]`**、SM2 `compute_za_cpu[_checked]`、`compute_msg_digest_cpu[_checked]`、严格 DER 编解码、`DynamicDispatcher` | `test_cpu_smoke`、`test_v13_engineering`、`baseline_comparator_controls`（41 项） | **参考实现** |
| `opencl` | Stub 编译 | `is_available()` 返回 `false` | `test_all` 探测 | 计划中 |
| `kuda` | `main` 为 Stub；实验分支见 `KUDA` | `main` 上 `is_available()` 返回 `false` | `test_all` 探测 | 计划中 |

### 4.2 标准对齐分层、测试向量溯源与安全边界

- **2026 国密标准三层对齐边界**：
  - **算法与工作模式层（OpenSMX `v14.5.0` 原生实现）**：SM3（**GB/T 32905-2016**）、**SM3-HMAC**（**RFC 2104** / **GB/T 15852.2-2012** / **RFC 8998**，对应 **GB/T 33560-2026** 标识 `1.2.156.10197.1.401.2`）、SM4（**GB/T 32907-2016**）、SM4-CTR/ECB 与 **SM4-GCM AEAD**（**GB/T 17964-2021** / **NIST SP 800-38D** / **RFC 8998**，对应 **GB/T 33560-2026** 标识 `1.2.156.10197.1.104.8`）、SM2 数字签名（**GB/T 32918.2-2016 / 32918.5-2017**）与 SM9（**GB/T 38635.2-2020**）。
  - **上层标识与 ASN.1 信封协议层（由调用方协议栈负责）**：密码应用 OID 编码（**GB/T 33560-2026**）、SM2 密码消息语法（**GB/T 35275-2026**，含 `DigestedData`/`AuthEnvelopedData` v2）、SM9 密码消息语法（**GB/T 47471-2026**）以及 TLS 1.3 握手记录层封装（**RFC 8998**）属于上层协议与 PKI 栈职责，可直接调用本库底层的 SM4-GCM / SM3-HMAC / SM2 / SM9 原语构建。
- **标准测试向量定位**：SM3 使用 **GB/T 32905-2016 附录 A** 示例 1 (`"abc"`) 与示例 2 (64B)；**SM3-HMAC** 覆盖 **RFC 2104** / **Wycheproof** 边界向量（0B/32B/64B/>64B 长密钥、空消息与跨块填充），并与 OpenSSL 3 `EVP_MAC` 及 GmSSL 3 `sm3_hmac` 双向交叉验证；SM4 使用 **GB/T 32907-2016 附录 A** 示例 1 及 1,000,000 次迭代示例 2；**SM4-GCM** 使用 **RFC 8998 Appendix A.1** 与 **GB/T 36624-2018 附录 C.5** 标准向量，覆盖任意 IV（含非 12B IV）、大 AAD（≥ 16 KiB 走 GPU GHASH）、全部 7 种合法 Tag 长度（`{4,8,12,13,14,15,16}`）、严格 $(2^{36}-32)$ 字节上限以及 OpenSSL 3 / GmSSL 3 双向互操作；SM2 使用 **GB/T 32918.2-2016 / GB/T 32918.5-2017**；SM9 使用 **GB/T 38635.2-2020 / GM/T 0044.5-2016 附录 A–D**。
- **缓冲容量、编码契约与原子性 / RUP 安全**：公开 C++17 接口采用调用者分配主机缓冲；SM2 公钥为 64 字节原始 `x||y`（无 `0x04` 前缀），SM9 $G_1$/$G_2$ 点为带 `0x04` 前缀的 65/129 字节未压缩编码；SM2 DER 签名典型长度 70–72 字节；SM9 `klen` 范围为 `1 <= klen <= INT_MAX`。标记为敏感的缓冲（主机临时标量、SM4 轮密钥、HMAC 密钥状态及设备敏感缓冲）在 RAII 析构时执行尽力清零（best-effort cleanup）；`sm4_ctr_crypt_cuda` 遇错误时保持状态与输出缓冲不变；**`sm4_gcm_decrypt_cuda` 在返回 `Status::VerifyFailed` 前不向主机 `pt_out` 写入任何未认证明文并清零设备端暂存显存；`sm4_gcm_decrypt_batch_cuda` 严格采用 RUP 安全顺序（先常量时间校验 Tag 再执行 CTR 解密，失败条目清零 `pt_out` 跨度）。**
- **已知边界**：整体 GPU/NPU 公开 API **尚未**经过形式化常量时间或物理侧信道评估；SM4-CCM、SM2 密钥交换以及上层 CMS/ASN.1 消息信封格式（GB/T 35275-2026 / GB/T 47471-2026）不在当前库范围内；`CANN` 分支的 Ascend 910B2 后端目前仅使用 48 个 AIV 向量核，未使用 24 个 AIC 矩阵核。

---

## 5. 许可证、推荐引用与参考文献

- **开源许可**：采用标准 **[MIT License](LICENSE.txt)**（与 [`LICENSE`](LICENSE) 一致）。
- **推荐引用**：若在学术论文或评测中使用 OpenSMX（`guomi-gpu`），建议引用本仓库（`https://github.com/lcy1317/guomi-gpu`，版本 `v14.5.0`）。

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Q. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO 22(3), Article 84, pp. 84:1–84:27 (2025). https://doi.org/10.1145/3736176
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES 2019(3), 340–398 (2019).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation 82(281), 555–579 (2013); K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO 2003, pp. 349–365.
5. 中国国家标准与 IETF/NIST 规范：**GB/T 32905-2016**（SM3）· **GB/T 15852.2-2012 / RFC 2104**（HMAC）· **GB/T 32907-2016**（SM4）· **GB/T 17964-2021 / NIST SP 800-38D / RFC 8998**（分组密码工作模式与 SM4-GCM AEAD）· **GB/T 32918.2-2016 / 32918.5-2017**（SM2）· **GB/T 38635.2-2020 / GM/T 0044.5-2016**（SM9）· **GB/T 33560-2026**（密码应用标识对照）。
