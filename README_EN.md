# guomi-gpu

[简体中文](README.md) | **English**

> **License & Attribution Notice**: Provided for engineers and practitioners who have SM (Chinese commercial cryptography) computation optimization needs. Released under the [MIT License](LICENSE): any use, modification, integration, or redistribution **must NOT claim this project as self-developed / original in-house work**, and **must clearly attribute the original source (`guomi-gpu` / `lcy1317`)** while retaining the original copyright and license notice.

High-performance GPU acceleration framework for core SM cryptographic algorithms (**SM2 / SM3 / SM4 / SM9**), providing a primary **CUDA** backend, a cross-hardware **KUDA** Driver API backend (based on [EwokOS/KUDA](https://github.com/MisaZhu/ewokos.projects/tree/main/kuda), with **zero `libcudart` linkage** in pure-KUDA builds and pluggable external-card BSP / `.kfatbin`/`.fatbin`/`.cubin` loading), a **CPU** reference verification backend, and GB/T-compliant C++ batch APIs (`OpenCL` HAL stub reserved and marked `[Planned]`).

- **Version**: `v12.0` (`KUDA` branch) · **License**: [MIT License](LICENSE) (vendored upstream `libkuda` core under [Apache-2.0](third_party/kuda/LICENSE)) · **Architectures**: `sm_80 / sm_86 / sm_89 / sm_90 / sm_100 / sm_120` + external KUDA BSP cards
- **Compliance & Verification**: `35/35` independent GM/T standard vector & security boundary tests PASS on both native CUDA and pure KUDA (including Wuille-Maxwell `divsteps2`, SM2 zero-inverse forgery guards & strict DER, SM9 exact Frobenius $G_2$ subgroup checks & absorbing-zero `ZZZ==0` XYZZ, thread-safe SM4 `CTR128`/`CTR32`); includes a `20/20` GmSSL 3.x bidirectional interop suite and full post-benchmark batch verification
- **Core Performance (RTX 5060 Ti, 10 idle runs)**: Native CUDA attains **`95.35%` UB** (24 deduplicated ops) / **`95.51%` UB** (25-op compat); **Pure KUDA (zero `libcudart`) achieves `99.90%` geometric mean parity vs native CUDA across all 32 ops (`98.35%–101.57%`) and `95.27%` / `95.40%` UB** (SM2 Sign `267.96M op/s`, Pairing `1.474M op/s`, SM3 Multi-Block `2,842.48 Gbps`, SM4-ECB `1,502.15 Gbps`, SM4-CTR BS32 `1,486.17 Gbps`)
- **12-GPU Fleet Matrix**: All **12 GPUs** (**7 Dedicated Bare-Metal + 5 Vast.ai Reference**) unified at **`v12.0`** with `360/360` verified matrix rows and `35/35` compliance PASS — including an identical **RTX 3080 (`sm_86`, 68 SMs)** directly benchmarked against GAPS Table 4 (**`5.92×`** Pairing, **`31.54×`** GT fixed) · **[Live Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)**

---

## 1. Quick Start

```bash
export PATH=/usr/local/cuda/bin:$PATH

# 1. Build: unified dual CUDA + KUDA backend (runtime switch via --backend / GUOMI_GPU_BACKEND)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 1b. Pure-KUDA build (ZERO libcudart linked; runs solely through upstream libkuda + BSP)
cmake -B build_kuda -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_KUDA=ON -DGUOMI_KUDA_ARCHITECTURES=120
cmake --build build_kuda -j$(nproc)
ldd ./build_kuda/bench_all   # verifies zero libcudart dependency

# 1c. External hardware card / EwokOS KUDA BSP build (runtime .kfatbin/.fatbin/.cubin loading)
#   cmake -B build_ext -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_KUDA=ON \
#         -DGUOMI_KUDA_EMBED_MODULES=OFF \
#         -DGUOMI_KUDA_EXTERNAL_DIR=/path/to/ewokos/kuda \
#         -DGUOMI_KUDA_BSP_LIB=/path/to/libkudabsp.a
#   GUOMI_KUDA_MODULE_DIR=/path/to/card_modules ./build_ext/test_all

# 2. Compliance & security boundary suite (35 tests) + minimal integration demo
./build_kuda/test_all
./build_kuda/demo_guomi

# 3. Benchmarks: Tier-1/2 kernels & schemes + Tier-3 host E2E + true cold start
./build/bench_all --backend kuda --runs 10    # or ./build_kuda/bench_all --runs 10
./build_kuda/bench_e2e --runs 10
./build_kuda/bench_e2e --cold sm2_keygen      # options: sm3|sm4_ctr|sm4_ecb|sm2_keygen|sm9_{ibs,ibe,ka}_keygen

# 4. (Optional) GmSSL 3.x bidirectional interop suite
cmake -B build -DGUOMI_GMSSL_DIR=/path/to/GmSSL
cmake --build build --target test_gmssl_interop -j$(nproc)
./build/test_gmssl_interop
```

---

## 2. Benchmarks (RTX 5060 Ti `sm_120`, v12.0)

Results are reported strictly across three measurement tiers:
- **Tier 1**: Device-resident raw kernel throughput (`bench_all`).
- **Tier 2**: Device-resident full standard flows (including SM3 padding and full SM9 `H1/H2/KDF`; transparently separating cached public points `cached P_ver/Q_B` from timed from-ID `Full H1+P/QB`).
- **Tier 3**: Host-to-host public API end-to-end (`bench_e2e`, including OS CSPRNG, H2D/D2H, synchronization, and encoding/decoding, **0 MB resident precomputed tables**, runtime distinctness assertions, and tamper-rejection checks).

> **Methodology Note**: The GAPS paper (*Cybersecurity* 2024) evaluated SM9 on an **RTX 3080 (10GB, 68 SMs)**, where **Table 4** reports core curve & pairing primitives and **Table 2** reports end-to-end scheme requests including host allocation and PCIe transfers (Table 1 covers cost breakdown and Table 3 lists hardware). To eliminate generational hardware differences, **Section 2.2 replaces the primary GAPS paper comparison with direct same-GPU RTX 3080 (`sm_86`, 68 SMs) measurements**; Section 2.1 preserves the 10-run RTX 5060 Ti strict theoretical upper bound (`% of UB`) evaluation without mixing ratios across SM9 scheme scopes. SM4-CTR BS32 is compared against two baselines; summary UB means report both the 24-op deduplicated and 25-op compatible averages. SM4-GCM is not yet implemented.

### 2.1 RTX 5060 Ti Tier 1 / Tier 2: Theoretical UB Attainment & Same-GPU Baselines (10-Run Mean)

| Family | Operator & Measurement Boundary | Open-Source / Paper Ref | **v12.0 Measured** | Stricter v12 `UB` | `% of UB` | Ratio Ref | CV |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 Core** | **Pairing `e(P1, P2)`** *(Tier-1, Parity-Split + 6-mul `exp_t`)* | 158,991.15 op/s *(GAPS T4, 3080)* | **1,469,159 op/s** | 1,512,913 op/s | **97.11%** | 9.24× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.027% |
| **SM9 Core** | **G1 PM (GLV, L2-pinned table)** *(Tier-1)* | 2,585,631 op/s *(GAPS T4, 3080)* | **12,589,810 op/s** | 13,337,469 op/s | **94.39%** | 4.87× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.009% |
| **SM9 Core** | **G1 fixed PM (`w=26`, 256b LDG)** *(Tier-1)* | 26,870,531 op/s *(GAPS T4, 3080)* | **200,292,692 op/s** | 211,406,096 op/s | **94.74%** | 7.45× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.238% |
| **SM9 Core** | **G2 PM (GLS, `G2JacW` + Parity-Split)** *(Tier-1)* | 633,403 op/s *(GAPS T4, 3080)* | **5,728,952 op/s** | 5,893,640 op/s | **97.21%** | 9.04× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.177% |
| **SM9 Core** | **G2 fixed PM (`w26+J12`, 256b LDG)** *(Tier-1)* | 5,189,675 op/s *(GAPS T4, 3080)* | **69,337,850 op/s** | 69,850,552 op/s | **99.27%** | 13.36× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.133% |
| **SM9 Core** | **GT Exp (GLS, Fused Torus)** *(Tier-1)* | 313,821 op/s *(GAPS T4, 3080)* | **3,445,926 op/s** | 3,730,696 op/s | **92.37%** | 10.98× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.057% |
| **SM9 Core** | **GT fixed Exp (`GT26J` Fused OCC=12)** *(Tier-1)* | 936,095 op/s *(GAPS T4, 3080)* | **33,932,534 op/s** | 38,949,275 op/s | **87.12%** | 36.25× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.396% |
| **SM9 Schemes** | **SM9-IBS KeyGen** *(Tier-2)* | 2,038,071 op/s *(GAPS T2)* | **178,226,265 op/s** | 188,266,200 op/s | **94.67%** | *Cross-scope* | 0.049% |
| **SM9 Schemes** | **SM9-IBS Sign** *(Tier-2, full 384B H2)* | 248,240 op/s *(GAPS T2)* | **9,188,999 op/s** | 10,170,293 op/s | **90.35%** | *Cross-scope* | 0.015% |
| **SM9 Schemes** | **SM9-IBS Verify (cached `P_ver`)** *(Tier-2)* | 88,025 op/s *(GAPS T2)* | **1,400,741 op/s** | 1,454,373 op/s | **96.31%** | *Cross-scope* | 0.014% |
| **SM9 Schemes** | **SM9-IBS Verify (Full `H1+P`)** *(Tier-2, sep.)* | 88,025 op/s *(GAPS T2)* | **1,355,902 op/s** | — | — | *Cross-scope* | 0.038% |
| **SM9 Schemes** | **SM9-IBE KeyGen** *(Tier-2)* | 550,718 op/s *(GAPS T2)* | **66,447,817 op/s** | 67,124,571 op/s | **98.99%** | *Cross-scope* | 0.030% |
| **SM9 Schemes** | **SM9-IBE KEM Encap (cached `Q_B`)** *(Tier-2)* | 238,001 op/s *(GAPS T2)* | **9,178,325 op/s** | 10,189,573 op/s | **90.08%** | *Cross-scope* | 0.027% |
| **SM9 Schemes** | **SM9-IBE KEM Encap (Full `H1+QB`)** *(Tier-2, sep.)* | 238,001 op/s *(GAPS T2)* | **8,219,592 op/s** | — | — | *Cross-scope* | 0.033% |
| **SM9 Schemes** | **SM9-IBE KEM Decap** *(Tier-2, full KDF)* | 148,261 op/s *(GAPS T2)* | **1,463,233 op/s** | 1,512,274 op/s | **96.76%** | *Cross-scope* | 0.026% |
| **SM9 Schemes** | **SM9-KA KeyGen** *(Tier-2)* | 550,348 op/s *(GAPS T2)* | **66,479,033 op/s** | 67,124,571 op/s | **99.04%** | *Cross-scope* | 0.237% |
| **SM9 Schemes** | **SM9-KA MsgExch (cached `Q_B`)** *(Tier-2)* | 1,137,015 op/s *(GAPS T2)* | **12,589,195 op/s** | 13,337,469 op/s | **94.39%** | *Cross-scope* | 0.013% |
| **SM9 Schemes** | **SM9-KA MsgExch (Full `H1+QB`)** *(Tier-2, sep.)* | 1,137,015 op/s *(GAPS T2)* | **11,654,498 op/s** | — | — | *Cross-scope* | 0.013% |
| **SM9 Schemes** | **SM9-KA SKeyGen** *(Tier-2, bilateral KDF)* | 77,997 op/s *(GAPS T2)* | **986,724 op/s** | 1,050,010 op/s | **93.97%** | *Cross-scope* | 0.052% |
| **SM2 Curve** | **SM2 Sign** *(Tier-1, Parity-Split + R64 Deferred-Carry, 1.18M distinct keys)* | 7,431,141 op/s *(gECC)* | **265,040,411 op/s** | 269,342,981 op/s | **98.40%** | **35.67×** | 0.182% |
| **SM2 Curve** | **SM2 Verify** *(Tier-1, 0-inv + forgery guard)* | 2,529,196 op/s *(gECC)* | **11,284,824 op/s** | 11,541,652 op/s | **97.77%** | **4.46×** | 0.028% |
| **SM2 Curve** | **SM2 Fixed PMul** *(Tier-1, `w=24` 5.12GB, 256b LDG)* | 6,144,491 op/s *(gECC)* | **262,901,251 op/s** | 276,926,270 op/s | **94.94%** | **42.79×** | 0.114% |
| **SM2 Curve** | **SM2 Unknown PMul** *(Tier-1, L2-pinned table)* | 3,932,695 op/s *(gECC)* | **11,785,967 op/s** | 12,089,066 op/s | **97.49%** | **3.00×** | 0.012% |
| **SM3 Hash** | **SM3 64B Block Compress (64 MiB)** *(Tier-1, 256b evict-first)* | 350.27 Gbps *(firefrogliu)* | **2,117.91 Gbps** | 2,269.65 Gbps | **93.31%** | **6.05×** | 0.690% |
| **SM3 Hash** | **SM3 Multi-Block Coalesced (360 MiB)** *(Tier-1, Dual-DC UR + FMA-SS1)* | 350.27 Gbps *(firefrogliu)* | **2,843.06 Gbps** | 3,028.68 Gbps | **93.87%** | **8.12×** | 0.135% |
| **SM3 Full** | **SM3 Full-Msg Padded (1024B × 256K)** *(Tier-2, sep.)* | 350.27 Gbps *(firefrogliu)* | **1,037.87 Gbps** | — | — | **2.96×** | 0.117% |
| **SM4 Cipher** | **SM4-CTR BS32 (108 MiB)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,494.45 Gbps** | 1,507.33 Gbps | **99.15%** | **1.60×** | 0.143% |
| **SM4 Cipher** | **SM4-ECB 0-BC (108 MiB, 256b LDG/STG)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,479.00 Gbps** | 1,527.84 Gbps | **96.80%** | **1.58×** | 0.150% |
| **SM4 Cipher** | **SM4-CTR BS32 vs Const Ref** *(deduped into above)* | 54.87 Gbps *(BESTICSP)* | **1,494.45 Gbps** | 1,507.33 Gbps | **99.15%** | **27.24×** | 0.143% |
| **Summary** | **24 Deduplicated Ops / 25-Op Compat Mean (All ≤100%)** | — | **v12.0** | — | **95.35% / 95.51%** | **8.08×** *(15 ops)* | — |

> **v12.0 Stricter Theoretical Upper Bound (`UB`) Recalibration Note**: `v12.0` introduces **Even/Odd Parity-Split `mul/sqr/mont_red`**, **SM2 R64 Deferred-Carry**, **Blackwell 256-bit `L2::evict_first` / `L1::no_allocate`**, **L2-pinned 16-entry tables**, **Fused `OCC=12` GT Torus**, and **Dual-DC `UR`-pure FMA-SS1 SM3**, raising measured throughput while **strictly tightening hardware & algorithmic ceilings (zero lowered bounds)**: `SM9 FpM-eq: 20.38 → 21.50 Gmul/s` (+5.5%), `SM2 FpM-eq: 32.50 → 33.39 Gmul/s` (+2.7%), `G2 PM: 3,785 → 3,648 M-eq` (20-MR lazy mixed-add + 8-MR precomp), and `KeyGen scalar prep: 14.0 → 12.5 M-eq` (`LOP3/SHF = 6.359 TOPS` and `GDDR7 = 425.56 RO / 381.96 RW GB/s` unchanged). Under this stricter v12 ruler, **all 24/24 operators remain strictly ≤100%** (`87.12%–99.27%`) with **`95.35%` 24-op dedup / `95.51%` 25-op compat** (`99.47% / 99.46%` on the prior v11 ruler).

### 2.2 Same-GPU RTX 3080 (`sm_86`, 68 SMs) vs GAPS Table 4 (Apples-to-Apples)

To match the exact GAPS (*Cybersecurity* 2024, Table 3) GPU hardware (**RTX 3080 10GB, 68 SMs**), we benchmarked the full `v12.0` suite on an identical stock 340W **RTX 3080 (`sm_86`, 68 SMs, CUDA 12.8)** (`35/35` compliance PASS + all batch checks PASS):

| SM9 Core Primitive (Tier-1) | GAPS Table 4 (RTX 3080, 68 SMs) | **guomi-gpu v12.0 (RTX 3080, 68 SMs)** | **Same-GPU Speedup** | Gain | Latency (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pairing `e(P1, P2)`** | 158,991.15 op/s | **940,585 op/s** | **5.92×** | `+491.6%` | 222.09 | 0.340% |
| **G1 PM (GLV)** | 2,585,630.99 op/s | **15,526,108 op/s** | **6.00×** | `+500.5%` | 26.91 | 0.098% |
| **G1 fixed PM (`w=26`)** | 26,870,530.82 op/s | **200,795,759 op/s** | **7.47×** | `+647.3%` | 11.79 | 1.468% |
| **G2 PM (GLS)** | 633,402.68 op/s | **5,748,410 op/s** | **9.08×** | `+807.5%` | 72.68 | 0.047% |
| **G2 fixed PM (`w26+J12`)** | 5,189,675.14 op/s | **65,078,013 op/s** | **12.54×** | `+1154.0%` | 27.82 | 3.319% |
| **GT Exp (GLS)** | 313,821.32 op/s | **4,116,273 op/s** | **13.12×** | `+1211.7%` | 50.75 | 0.347% |
| **GT fixed Exp (`GT26J`)** | 936,094.84 op/s | **29,524,239 op/s** | **31.54×** | `+3054.0%` | 30.66 | 0.516% |

> **Full RTX 3080 Same-GPU Results (see Section 3 & 360-row CSV)**: SM2 Sign **`296.7M op/s`** (**`36.13×`** vs same-GPU gECC), Fixed PMul **`289.3M`** (**`34.94×`**), Verify **`11.60M`** (**`3.77×`**); SM3 Multi-Block **`3,075.1 Gbps`** (**`12.20×`** vs firefrogliu); SM4-CTR (0-BC 32KB) **`1,763.2 Gbps`** (**`1.47×`** vs caixianzhang / **`24.64×`** vs BESTICSP); SM9-IBS Verify Tier-2 **`906.4K / 889.7K op/s`** (cached / Full `H1+P`), all `35/35` & batch checks PASS.

### 2.3 RTX 5060 Ti Tier 3: Host-to-Host End-to-End (0 MB Resident Tables, 10-Run Mean)

| End-to-End Workload (Public API) | Batch Size | 1st In-Proc Call | 10-Run Steady Mean (`CV%`) | Steady Throughput | Latency / Bandwidth |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **SM3 Full Padded Messages** (`hash_messages_batch_cuda`) | `65,536 × 1024B` (64 MiB) | `75.48 ms` | `5.00 ms` (`1.75%`) | **13,111,936 msg/s** | **107.41 Gbps** |
| **SM4-CTR128 Streaming** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M blks) | `10.36 ms` | `9.75 ms` (`1.57%`) | **430.19 Mblk/s** | **55.06 Gbps** |
| **SM4-ECB Standard** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M blks) | `9.63 ms` | `9.63 ms` (`0.96%`) | **435.66 Mblk/s** | **55.76 Gbps** |
| **SM2 Raw-Msg Sign 64B** (`sign_messages_batch_cuda`) | `4,096 × 64B` *(distinct keys/IDs)* | `0.69 ms` | `0.59 ms` (`0.81%`) | **6,939,304 op/s** | `0.144 µs/op` |
| **SM2 Raw-Msg Verify 64B** (`verify_messages_batch_cuda`) | `4,096 × 64B` *(distinct keys/IDs)* | `1.31 ms` | `0.90 ms` (`1.10%`) | **4,561,162 op/s** | `0.219 µs/op` |
| **SM2 Raw-Msg Sign + DER** | `4,096 × 64B` *(distinct keys/IDs)* | `(warm)` | `0.71 ms` (`0.67%`) | **5,775,484 op/s** | `0.173 µs/op` |
| **SM2 DER + Raw-Msg Verify** | `4,096 × 64B` *(distinct keys/IDs)* | `(warm)` | `0.93 ms` (`0.42%`) | **4,397,877 op/s** | `0.227 µs/op` |
| **SM9-IBS KeyGen** (`sm9_ibs_keygen_batch_cuda`) | `1,024` distinct IDs | `1.46 ms` | `1.17 ms` (`0.57%`) | **877,374 op/s** | `1.140 µs/op` |
| **SM9-IBS Sign** (`sm9_ibs_sign_batch_cuda`) | `1,024 × 64B` | `11.46 ms` | `8.72 ms` (`0.13%`) | **117,490 op/s** | `8.511 µs/op` |
| **SM9-IBS Verify** (`sm9_ibs_verify_batch_cuda`, incl. $G_2$ chk) | `1,024 × 64B` | `16.45 ms` | `14.58 ms` (`0.41%`) | **70,219 op/s** | `14.241 µs/op` |
| **SM9-IBE KEM Encap** (`sm9_ibe_kem_encap_batch_cuda`) | `1,024` (32B key) | `9.75 ms` | `9.04 ms` (`0.22%`) | **113,272 op/s** | `8.828 µs/op` |
| **SM9-IBE KEM Decap** (`sm9_ibe_kem_decap_batch_cuda`, incl. $G_2$ chk) | `1,024` (32B key) | `6.79 ms` | `5.84 ms` (`0.13%`) | **175,250 op/s** | `5.706 µs/op` |
| **SM9-KA MsgExch** (`sm9_ka_msg_exchange_batch_cuda`) | `1,024` distinct IDs | `1.82 ms` | `1.75 ms` (`0.13%`) | **585,808 op/s** | `1.707 µs/op` |
| **SM9-KA Initiator / Responder** (`sm9_ka_session_key_batch_cuda`, incl. $G_2$ chk) | `1,024` (32B key) | `18.01 ms` / `(warm)` | `16.95` / `16.96 ms` | **60,424 / 60,394 op/s** | `16.55 / 16.56 µs/op` |

> **Fresh-Process True Cold Start (`./build/bench_e2e --cold <op>`, incl. CUDA context init, all PASS)**: `sm3` `86.43 ms` · `sm4_ctr` `87.83 ms` · `sm4_ecb` `85.78 ms` · `sm2_keygen` `94.27 ms` · `sm9_ibs_keygen` `118.33 ms` · `sm9_ibe_keygen` `127.13 ms` · `sm9_ka_keygen` `120.01 ms`.

---

## 3. 12-GPU Cross-Architecture Matrix & Interactive Dashboard (Full v12.0)

- **Full Dataset & Visualization**: **[Live Interactive Dashboard (`lcy1317.github.io/guomi-gpu`)](https://lcy1317.github.io/guomi-gpu/)** · [360-Row Matrix CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [Local Offline Page (`docs/index.html`)](docs/index.html)
- **Environment Note**: All 12 GPUs (**7 Dedicated Bare-Metal + 5 Vast.ai Reference**) have been uniformly benchmarked on **`v12.0`** across all 30 operators (`360/360` rows verified, `35/35` compliance PASS, zero `N/A` rows). The 5 `Vast.ai` entries serve **strictly as same-instance relative speedup & identical RTX 3080 vs GAPS paper references**.

| GPU Model | Version | Environment | Arch / SMs / VRAM | SM3 Multi (same GPU) | SM4 Best (same GPU) | SM2 Sign (same GPU) | SM2 Verify (same GPU) | SM9 Pairing (vs GAPS T4) | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | `v12.0` | Vast.ai (340W) | `sm_86` · 68 · 10GB | **3,075.1 Gbps** (12.20×) | **1,763.2 Gbps** (1.47×) | **296.7M** (36.1×) | **11.60M** (3.77×) | **0.94M** (**5.92× same-GPU**) | **0.91M** / `0.89M` |
| **RTX 4060 Ti** | `v12.0` | Bare-Metal | `sm_89` · 34 · 8GB | **2,021.6 Gbps** (8.86×) | **995.9 Gbps** (1.16×) | **150.4M** (29.6×) | **7.38M** (4.11×) | **0.96M** (6.03×) | **0.90M** / `0.88M` |
| **RTX 4070 SUPER** | `v12.0` | Bare-Metal | `sm_89` · 56 · 12GB | **3,227.1 Gbps** (9.09×) | **1,665.2 Gbps** (1.13×) | **274.0M** (27.1×) | **14.34M** (4.28×) | **1.84M** (11.58×) | **1.74M** / `1.70M` |
| **RTX 4080 SUPER** | `v12.0` | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,805.1 Gbps** (9.93×) | **2,424.5 Gbps** (1.22×) | **362.6M** (26.1×) | **20.40M** (4.46×) | **2.55M** (16.03×) | **2.43M** / `2.36M` |
| **RTX 4090** | `v12.0` | Bare-Metal | `sm_89` · 128 · 24GB | **6,813.9 Gbps** (12.30×) | **3,597.9 Gbps** (1.17×) | **537.9M** (32.1×) | **29.10M** (4.34×) | **3.80M** (23.90×) | **3.62M** / `3.50M` |
| **RTX 5060** | `v12.0` | Bare-Metal | `sm_120` · 30 · 8GB | **2,146.7 Gbps** (7.17×) | **1,231.2 Gbps** (1.61×) | **224.0M** (39.9×) | **8.99M** (4.30×) | **1.18M** (7.42×) | **1.11M** / `1.08M` |
| **RTX 5060 Ti** | `v12.0` | Bare-Metal | `sm_120` · 36 · 16GB | **2,843.1 Gbps** (8.12×) | **1,494.5 Gbps** (1.60×) | **265.0M** (35.7×) | **11.28M** (4.46×) | **1.47M** (9.24×) | **1.40M** / `1.36M` |
| **RTX 5070** | `v12.0` | Vast.ai (200W) | `sm_120` · 48 · 12GB | **3,755.0 Gbps** (6.52×) | **2,056.6 Gbps** (1.63×) | **379.0M** (37.5×) | **15.21M** (4.16×) | **1.97M** (12.40×) | **1.87M** / `1.82M` |
| **RTX 5070 Ti** | `v12.0` | Bare-Metal | `sm_120` · 70 · 16GB | **5,234.5 Gbps** (9.68×) | **2,813.2 Gbps** (1.62×) | **491.0M** (39.2×) | **20.89M** (4.68×) | **2.73M** (17.17×) | **2.57M** / `2.49M` |
| **RTX 5080** | `v12.0` | Bare-Metal | `sm_120` · 84 · 16GB | **5,764.1 Gbps** (8.94×) | **3,221.6 Gbps** (1.56×) | **523.3M** (37.0×) | **23.56M** (4.84×) | **3.05M** (19.18×) | **2.85M** / `2.78M` |
| **RTX 5090** | `v12.0` | Vast.ai (600W) | `sm_120` · 170 · 32GB | **11,066.4 Gbps** (11.98×) | **5,734.3 Gbps** (1.71×) | **1022.2M** (40.8×) | **43.64M** (5.16×) | **5.61M** (35.29×) | **5.44M** / `5.13M` |
| **B200** | `v12.0` | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,222.1 Gbps** (2.47×) | **4,648.1 Gbps** (1.81×) | **751.9M** (28.1×) | **24.03M** (2.99×) | **3.45M** (21.70×) | **3.29M** / `3.20M` |

[![guomi-gpu 12-GPU Interactive Dashboard Preview](docs/preview_dashboard.png)](https://lcy1317.github.io/guomi-gpu/)

---

## 4. Public C++ API, Project Layout & Backends

### 4.1 Public C++ API (see [`examples/demo_guomi.cpp`](examples/demo_guomi.cpp))
- **SM2** ([`include/guomi_gpu/sm2.h`](include/guomi_gpu/sm2.h)): Digest-level (`sign_digests_batch_cuda` / `verify_digests_batch_cuda`) and message-level (`sign_messages_batch_cuda` / `verify_messages_batch_cuda`) APIs with batched GPU `ZA+SM3`, 8-bit fixed-base comb table, unbiased OS CSPRNG, zero-inverse forgery guards, and strict ITU-T X.690 DER codecs.
- **SM3** ([`include/guomi_gpu/sm3.h`](include/guomi_gpu/sm3.h)): `hash_messages_batch_cuda` supporting arbitrary / mixed-length batched messages with full `0x80` + 64-bit length padding.
- **SM4** ([`include/guomi_gpu/sm4.h`](include/guomi_gpu/sm4.h)): Thread-safe `sm4_ctr_crypt_cuda` (explicit `CtrMode::CTR128` vs `CtrMode::CTR32`, arbitrary trailing bytes, resumable streaming counter state, and overflow rejection) plus `sm4_ecb_crypt_cuda`.
- **SM9** ([`include/guomi_gpu/sm9.h`](include/guomi_gpu/sm9.h)): Full GB/T 38635.2 `sm9_h1_batch_cuda`, IBS sign/verify, IBE KEM encap/decap (arbitrary `klen`), and bilateral KA key exchange with constant-time modular inversion, `t1==0` guards, and exact Frobenius $G_2$ subgroup validation.

### 4.2 Backend Status & Directory Structure

| Backend | Target Platform | Notes | Status |
| :--- | :--- | :--- | :---: |
| `cuda` | NVIDIA GPU (`sm_80..sm_120`) | Parity-Split `mul/sqr/mont_red`, R64 Deferred-Carry, L2-pinned tables, Fused `OCC=12` Torus, 256-bit `LDG/STG`, Dual-DC `UR` SM3, 91-LOP3 BS32 | **Completed** |
| `kuda` | Heterogeneous / External Cards & Linux NV Driver | Upstream [EwokOS/KUDA](https://github.com/MisaZhu/ewokos.projects/tree/main/kuda) `libkuda` Driver API (zero `libcudart` in pure-KUDA builds, 142 short `extern "C"` kernels, zero `cudaMemcpyToSymbol`, runtime `GUOMI_KUDA_MODULE_DIR` & external BSP); RTX 5060 Ti 32-op geometric mean **`99.90%`** of native CUDA (`95.27%` UB) | **Completed** |
| `cpu` | x86_64 / ARM64 | Reference SM3/SM4 implementations and host-side SM2 `ZA`/DER verification helpers | **Completed** |
| `opencl` | AMD / Intel / ARM GPU | Cross-vendor OpenCL kernels (HAL stub reserved) | Planned |

```text
guomi-gpu/
├── include/guomi_gpu/          # backend.h, guomi_all.h, sm2.h, sm3.h, sm4.h, sm9.h
├── third_party/kuda/           # Upstream EwokOS libkuda core (Apache-2.0, incl. sm_100/sm_120 patch notes)
├── scripts/embed_fatbin.py     # Offline .fatbin/.kfatbin/.cubin C-array embedder
├── src/
│   ├── core/                   # backend_selector.cpp, backend_dispatch.cpp, algorithm_registry.cpp, gpu_launch.h, bench_utils.h
│   └── backends/
│       ├── cuda/{sm2,sm3,sm4,sm9}/   # 3-mode shared kernels & host orchestration (CUDA / KUDA_DEVICE_ONLY / KUDA_HOST_ONLY)
│       ├── kuda/                     # kuda_bsp_nvdriver.c, kuda_runtime.{h,cpp}, kuda_compat.h, kuda_sm{2,3,4,9,9_api}.cpp
│       ├── cpu/{sm2_cpu,sm3_sm4_cpu}.cpp  # CPU reference verification backend
│       └── opencl/                   # [Planned] OpenCL HAL stub
├── examples/demo_guomi.cpp     # Minimal SM2 / SM3 / SM4 / SM9 integration example
├── tests/                      # test_all.cu (35 compliance/edge tests), test_gmssl_interop.cu (20 tests)
├── benchmarks/                 # bench_all.cu, bench_e2e.cu, standalone benches & results/*.csv
└── docs/index.html             # Zero-dependency 12-GPU interactive comparison dashboard (360 rows)
```

### 4.3 Pure KUDA vs Native CUDA Parity (RTX 5060 Ti `sm_120`, 10-Run Mean)

Pure-KUDA builds (`-DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_KUDA=ON`, verified zero `libcudart` via `ldd`) pass all `35/35` compliance tests, `bench_e2e`, and `GUOMI_KUDA_MODULE_DIR` disk-loaded module checks, achieving **`99.90%` geometric mean parity** across all 32 Tier-1/2 operators (`98.35%–101.57%`, stricter v12 UB **`95.27%`** Dedup / **`95.40%`** Compat):

| Representative Operator | Native CUDA v12.0 | **Pure KUDA (0 `libcudart`)** | KUDA / CUDA |
| :--- | ---: | ---: | ---: |
| **SM2 Sign** *(Tier-1)* | 265,040,411 op/s | **267,962,744 op/s** | `+1.10%` |
| **SM2 Fixed PMul** *(Tier-1)* | 262,901,251 op/s | **263,244,316 op/s** | `+0.13%` |
| **SM2 Verify** *(Tier-1)* | 11,284,824 op/s | **11,181,610 op/s** | `-0.91%` |
| **SM2 Unknown PMul** *(Tier-1)* | 11,785,967 op/s | **11,658,356 op/s** | `-1.08%` |
| **SM3 64B Batch (64 MiB)** *(Tier-1)* | 2,117.91 Gbps | **2,136.54 Gbps** | `+0.88%` |
| **SM3 Multi-Block (360 MiB)** *(Tier-1)* | 2,843.06 Gbps | **2,842.48 Gbps** | `-0.02%` |
| **SM4-CTR Bitsliced-32 (108 MiB)** *(Tier-1)* | 1,494.45 Gbps | **1,486.17 Gbps** | `-0.55%` |
| **SM4-ECB 0-BC 32KB (108 MiB)** *(Tier-1)* | 1,479.00 Gbps | **1,502.15 Gbps** | `+1.57%` |
| **SM9 Pairing `e(P1, P2)`** *(Tier-1)* | 1,469,159 op/s | **1,474,204 op/s** | `+0.34%` |
| **SM9 G1 PM / G1 fixed PM** *(Tier-1)* | 12.59M / 200.29M | **12.49M / 196.99M** | `-0.76% / -1.65%` |
| **SM9 G2 PM / G2 fixed PM** *(Tier-1)* | 5.729M / 69.34M | **5.738M / 69.35M** | `+0.16% / +0.02%` |
| **SM9 GT Exp / GT fixed Exp** *(Tier-1)* | 3.446M / 33.93M | **3.462M / 34.03M** | `+0.47% / +0.29%` |
| **SM9-IBS Verify (Full `H1+P`)** *(Tier-2)* | 1,355,902 op/s | **1,360,806 op/s** | `+0.36%` |
| **SM9-IBE Decap / SM9-KA SKeyGen** *(Tier-2)* | 1.463M / 986.7K | **1.468M / 988.4K** | `+0.35% / +0.17%` |
| **32-Op GeoMean & Stricter v12 UB** | `95.35%` Dedup UB | **`95.27%` Dedup UB** | **`99.90%`** |

---

## 5. Compliance Verification & Open-Source Baselines

| Suite | Entry Point | Coverage & Status |
| :--- | :--- | :--- |
| **Standard Vectors & Edge Cases** | `test_all` (**35/35 PASS**) | GB/T 32905 / 32907 / 32918.2 / 38635.2 vectors (incl. full 384B `e(P1,P2)` & `g`), `divsteps2` >600-step stress tests, SM2 `p-n` forgery & strict DER, SM9 8,192-pair cross-check + XYZZ `H==0` + Karabina `det==0` + `T13` $G_2$ subgroup rejection + `t1==0` guard |
| **Cross-Library Interop** | `test_gmssl_interop` | 20 bidirectional interop & tamper-rejection tests against [GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) (build with `-DGUOMI_GMSSL_DIR`) |
| **Post-Benchmark Validation** | `bench_all` & `bench_e2e` | Full-range distinct random inputs with runtime distinctness assertions; SM2 `589K` verify check, SM3/SM4 CPU cross-check, SM9 IBS/IBE/KA full `442K–884K` batch checks, and 7 `--cold` checks |

**Same-GPU Open-Source Baselines (RTX 5060 Ti)**:
- **SM2**: [CGCL-codes/gECC](https://github.com/CGCL-codes/gECC) (*ACM TACO* 2025) — Sign `7.43M` / Verify `2.53M` / Fixed `6.14M` / Unknown `3.93M op/s`
- **SM3**: [firefrogliu/sm3_gpu_cpu](https://github.com/firefrogliu/sm3_gpu_cpu) — `350.27 Gbps`
- **SM4**: [caixianzhang/SM4-GCM](https://github.com/caixianzhang/SM4-GCM) — `934.89 Gbps`; [BESTICSP/SM4-CTR](https://github.com/BESTICSP/SM4-CTR) — `54.87 Gbps`
- **SM9**: GAPS (*Cybersecurity* 2024, RTX 3080 68 SMs) Table 4 primitives & Table 2 scheme results; direct same-GPU **RTX 3080 (`sm_86`, 68 SMs)** `v12.0` run achieves Pairing `940,585` vs `158,991.15 op/s` (**`5.92×`**) and GT fixed Exp **`31.54×`** (`5.92×–31.54×` across all 7 primitives)

---

## 6. License, Attribution Notice & References

- **Open-Source License & Attribution**: Licensed under the **[MIT License](LICENSE)**. Any individual, team, or organization using, modifying, integrating, or redistributing this project (in whole or in part, including source code, algorithmic implementations, or benchmark data) **must NOT claim it as self-developed / original in-house work**, and **must clearly attribute the original source (`guomi-gpu` / `lcy1317`)** while preserving the original copyright and [MIT License](LICENSE) notice.
- **Roadmap**: OpenCL cross-vendor backend, SM4-GCM authenticated encryption, and Python / Go bindings (KUDA backend completed and verified on the `KUDA` branch).
- **Third-Party Attribution**: The vendored KUDA core originates from [MisaZhu/ewokos.projects/kuda](https://github.com/MisaZhu/ewokos.projects/tree/main/kuda) (Apache-2.0; see [`third_party/kuda/UPSTREAM.md`](third_party/kuda/UPSTREAM.md)).

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO, 2025.
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES, 2019 (and Wuille/Maxwell `divsteps2` bounds).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation, 2013; K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO, 2003.
5. Chinese National Standards: **GB/T 32905 (SM3)** · **GB/T 32907 (SM4)** · **GB/T 17964** · **GB/T 32918.2 (SM2)** · **GB/T 38635.2 (SM9)**.
