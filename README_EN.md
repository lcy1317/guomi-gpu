# guomi-gpu

[简体中文](README.md) | **English**

> **Scope & Attribution Notice**: This project is **NOT an academic work**; it is provided for engineers and practitioners who have SM (Chinese commercial cryptography) computation optimization needs. Released under the [MIT License](LICENSE): any use, modification, integration, or redistribution **must NOT claim this project as self-developed / original in-house work**, and **must clearly attribute the original source (`guomi-gpu` / `lcy1317`)** while retaining the original copyright and license notice.

High-performance GPU acceleration framework for core SM cryptographic algorithms (**SM2 / SM3 / SM4 / SM9**), providing a primary **CUDA** backend, a **CPU** reference verification backend, and GB/T-compliant C++ batch APIs for application integration (`OpenCL` / `KUDA` HAL stubs reserved and marked `[Planned]`).

- **Version**: `v10.0` · **License**: [MIT License](LICENSE) · **Architectures**: `sm_80 / sm_86 / sm_89 / sm_90 / sm_100 / sm_120`
- **Compliance & Verification**: `35/35` independent GM/T standard vector & security boundary tests PASS (including Wuille-Maxwell `divsteps2`, SM2 zero-inverse forgery guards & strict DER, SM9 exact Frobenius $G_2$ subgroup checks & absorbing-zero `ZZZ==0` XYZZ, thread-safe SM4 `CTR128`/`CTR32`); includes a `20/20` GmSSL 3.x bidirectional interop suite and full post-benchmark batch verification
- **Core Performance (RTX 5060 Ti, 10 idle runs)**: **`96.91%` UB** (24 deduplicated ops) / **`96.99%` UB** (25-op compat) against strict theoretical upper bounds; Tier-3 host-to-host E2E (0 MB resident tables) reaches **`6.76M op/s`** SM2 sign, **`4.32M op/s`** SM2 verify, and **`1,045.04 Gbps`** Tier-2 padded SM3
- **12-GPU Fleet Matrix**: All **12 GPUs** (**7 Dedicated Bare-Metal + 5 Vast.ai Reference**) unified at **`v10.0`** with `360/360` verified matrix rows and `35/35` compliance PASS — including an identical **RTX 3080 (`sm_86`, 68 SMs)** directly benchmarked against GAPS Table 4 (**`5.13×`** Pairing, **`34.33×`** GT fixed) · **[Live Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)**

---

## 1. Quick Start

```bash
export PATH=/usr/local/cuda/bin:$PATH

# 1. Build (zero external dependencies; multi-arch 80;86;89;90;100;120 supported)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j$(nproc)

# 2. Compliance & security boundary suite (35 tests) + minimal integration demo
./build/test_all
./build/demo_guomi

# 3. Benchmarks: Tier-1/2 kernels & schemes + Tier-3 host E2E + true cold start
./build/bench_all --runs 10
./build/bench_e2e --runs 10
./build/bench_e2e --cold sm2_keygen   # options: sm3|sm4_ctr|sm4_ecb|sm2_keygen|sm9_{ibs,ibe,ka}_keygen

# 4. (Optional) GmSSL 3.x bidirectional interop suite
cmake -B build -DGUOMI_GMSSL_DIR=/path/to/GmSSL
cmake --build build --target test_gmssl_interop -j$(nproc)
./build/test_gmssl_interop
```

---

## 2. Benchmarks (RTX 5060 Ti `sm_120`, v10.0)

Results are reported strictly across three measurement tiers:
- **Tier 1**: Device-resident raw kernel throughput (`bench_all`).
- **Tier 2**: Device-resident full standard flows (including SM3 padding and full SM9 `H1/H2/KDF`; transparently separating cached public points `cached P_ver/Q_B` from timed from-ID `Full H1+P/QB`).
- **Tier 3**: Host-to-host public API end-to-end (`bench_e2e`, including OS CSPRNG, H2D/D2H, synchronization, and encoding/decoding, **0 MB resident precomputed tables**, runtime distinctness assertions, and tamper-rejection checks).

> **Methodology Note**: The GAPS paper (*Cybersecurity* 2024) evaluated SM9 on an **RTX 3080 (10GB, 68 SMs)**, where **Table 4** reports core curve & pairing primitives and **Table 2** reports end-to-end scheme requests including host allocation and PCIe transfers (Table 1 covers cost breakdown and Table 3 lists hardware). To eliminate generational hardware differences, **Section 2.2 replaces the primary GAPS paper comparison with direct same-GPU RTX 3080 (`sm_86`, 68 SMs) measurements**; Section 2.1 preserves the 10-run RTX 5060 Ti strict theoretical upper bound (`% of UB`) evaluation without mixing ratios across SM9 scheme scopes. SM4-CTR BS32 is compared against two baselines; summary UB means report both the 24-op deduplicated and 25-op compatible averages. SM4-GCM is not yet implemented.

### 2.1 RTX 5060 Ti Tier 1 / Tier 2: Theoretical UB Attainment & Same-GPU Baselines (10-Run Mean)

| Family | Operator & Measurement Boundary | Open-Source / Paper Ref | **v10.0 Measured** | Theoretical `UB` | `% of UB` | Ratio Ref | CV |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 Core** | **Pairing `e(P1, P2)`** *(Tier-1)* | 158,991.15 op/s *(GAPS T4, 3080)* | **1,263,950 op/s** | 1,377,120 op/s | **91.78%** | 7.95× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.233% |
| **SM9 Core** | **G1 PM (GLV)** *(Tier-1)* | 2,585,631 op/s *(GAPS T4, 3080)* | **12,067,080 op/s** | 12,642,680 op/s | **95.45%** | 4.67× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.212% |
| **SM9 Core** | **G1 fixed PM (`w=26`)** *(Tier-1)* | 26,870,531 op/s *(GAPS T4, 3080)* | **187,904,969 op/s** | 200,393,314 op/s | **93.77%** | 6.99× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.282% |
| **SM9 Core** | **G2 PM (GLS)** *(Tier-1)* | 633,403 op/s *(GAPS T4, 3080)* | **5,194,457 op/s** | 5,241,770 op/s | **99.10%** | 8.20× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.173% |
| **SM9 Core** | **G2 fixed PM (`w26+J12`)** *(Tier-1)* | 5,189,675 op/s *(GAPS T4, 3080)* | **64,114,312 op/s** | 53,730,556 op/s | **119.33%** | 12.35× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.207% |
| **SM9 Core** | **GT Exp (GLS)** *(Tier-1)* | 313,821 op/s *(GAPS T4, 3080)* | **3,051,175 op/s** | 3,536,353 op/s | **86.28%** | 9.72× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.137% |
| **SM9 Core** | **GT fixed Exp (`GT26J`)** *(Tier-1)* | 936,095 op/s *(GAPS T4, 3080)* | **31,834,481 op/s** | 32,555,911 op/s | **97.78%** | 34.01× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.277% |
| **SM9 Schemes** | **SM9-IBS KeyGen** *(Tier-2)* | 2,038,071 op/s *(GAPS T2)* | **167,863,158 op/s** | 176,145,203 op/s | **95.30%** | *Cross-scope* | 0.045% |
| **SM9 Schemes** | **SM9-IBS Sign** *(Tier-2, full 384B H2)* | 248,240 op/s *(GAPS T2)* | **8,722,965 op/s** | 9,314,442 op/s | **93.65%** | *Cross-scope* | 0.186% |
| **SM9 Schemes** | **SM9-IBS Verify (cached `P_ver`)** *(Tier-2)* | 88,025 op/s *(GAPS T2)* | **1,201,803 op/s** | 1,319,521 op/s | **91.08%** | *Cross-scope* | 0.330% |
| **SM9 Schemes** | **SM9-IBS Verify (Full `H1+P`)** *(Tier-2, sep.)* | 88,025 op/s *(GAPS T2)* | **1,165,548 op/s** | — | — | *Cross-scope* | 0.432% |
| **SM9 Schemes** | **SM9-IBE KeyGen** *(Tier-2)* | 550,718 op/s *(GAPS T2)* | **61,516,370 op/s** | 51,817,951 op/s | **118.72%** | *Cross-scope* | 0.076% |
| **SM9 Schemes** | **SM9-IBE KEM Encap (cached `Q_B`)** *(Tier-2)* | 238,001 op/s *(GAPS T2)* | **8,692,641 op/s** | 9,331,502 op/s | **93.15%** | *Cross-scope* | 0.159% |
| **SM9 Schemes** | **SM9-IBE KEM Encap (Full `H1+QB`)** *(Tier-2, sep.)* | 238,001 op/s *(GAPS T2)* | **7,825,896 op/s** | — | — | *Cross-scope* | 0.151% |
| **SM9 Schemes** | **SM9-IBE KEM Decap** *(Tier-2, full KDF)* | 148,261 op/s *(GAPS T2)* | **1,252,885 op/s** | 1,376,562 op/s | **91.02%** | *Cross-scope* | 0.385% |
| **SM9 Schemes** | **SM9-KA KeyGen** *(Tier-2)* | 550,348 op/s *(GAPS T2)* | **61,654,417 op/s** | 51,817,951 op/s | **118.98%** | *Cross-scope* | 0.276% |
| **SM9 Schemes** | **SM9-KA MsgExch (cached `Q_B`)** *(Tier-2)* | 1,137,015 op/s *(GAPS T2)* | **12,038,607 op/s** | 12,642,680 op/s | **95.22%** | *Cross-scope* | 0.102% |
| **SM9 Schemes** | **SM9-KA MsgExch (Full `H1+QB`)** *(Tier-2, sep.)* | 1,137,015 op/s *(GAPS T2)* | **11,258,657 op/s** | — | — | *Cross-scope* | 0.062% |
| **SM9 Schemes** | **SM9-KA SKeyGen** *(Tier-2, bilateral KDF)* | 77,997 op/s *(GAPS T2)* | **858,108 op/s** | 964,140 op/s | **89.00%** | *Cross-scope* | 0.241% |
| **SM2 Curve** | **SM2 Sign** *(Tier-1, digest, 1.18M distinct keys)* | 7,431,141 op/s *(gECC)* | **248,165,447 op/s** | 264,069,676 op/s | **93.98%** | **33.40×** | 0.087% |
| **SM2 Curve** | **SM2 Verify** *(Tier-1, 0-inv + forgery guard)* | 2,529,196 op/s *(gECC)* | **10,596,799 op/s** | 11,234,013 op/s | **94.33%** | **4.19×** | 0.044% |
| **SM2 Curve** | **SM2 Fixed PMul** *(Tier-1, `w=24` 5.12GB, 81.0ms build)* | 6,144,491 op/s *(gECC)* | **254,077,265 op/s** | 271,222,126 op/s | **93.68%** | **41.35×** | 0.113% |
| **SM2 Curve** | **SM2 Unknown PMul** *(Tier-1)* | 3,932,695 op/s *(gECC)* | **11,192,958 op/s** | 11,766,836 op/s | **95.12%** | **2.85×** | 0.042% |
| **SM3 Hash** | **SM3 64B Block Compress (64 MiB)** *(Tier-1, unpadded)* | 350.27 Gbps *(firefrogliu)* | **2,119.38 Gbps** | 2,269.65 Gbps | **93.38%** | **6.05×** | 0.417% |
| **SM3 Hash** | **SM3 Multi-Block Coalesced (360 MiB)** *(Tier-1, unpadded)* | 350.27 Gbps *(firefrogliu)* | **2,751.32 Gbps** | 3,028.68 Gbps | **90.84%** | **7.85×** | 0.082% |
| **SM3 Full** | **SM3 Full-Msg Padded (1024B × 256K)** *(Tier-2, sep.)* | 350.27 Gbps *(firefrogliu)* | **1,045.04 Gbps** | — | — | **2.98×** | 0.149% |
| **SM4 Cipher** | **SM4-CTR BS32 (108 MiB)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,493.67 Gbps** | 1,507.33 Gbps | **99.09%** | **1.60×** | 0.161% |
| **SM4 Cipher** | **SM4-ECB 0-BC (108 MiB)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,462.76 Gbps** | 1,527.84 Gbps | **95.74%** | **1.56×** | 0.142% |
| **SM4 Cipher** | **SM4-CTR BS32 vs Const Ref** *(deduped into above)* | 54.87 Gbps *(BESTICSP)* | **1,493.67 Gbps** | 1,507.33 Gbps | **99.09%** | **27.22×** | 0.161% |
| **Summary** | **24 Deduplicated Ops / 25-Op Compat Mean** | — | **v10.0** | — | **96.91% / 96.99%** | **12.18×** *(15 ops)* | — |

### 2.2 Same-GPU RTX 3080 (`sm_86`, 68 SMs) vs GAPS Table 4 (Apples-to-Apples)

To match the exact GAPS (*Cybersecurity* 2024, Table 3) GPU hardware (**RTX 3080 10GB, 68 SMs**), we benchmarked the full `v10.0` suite on an identical full-power 380W **RTX 3080 (`sm_86`, 68 SMs, CUDA 12.8)** (`35/35` compliance PASS + all batch checks PASS):

| SM9 Core Primitive (Tier-1) | GAPS Table 4 (RTX 3080, 68 SMs) | **guomi-gpu v10.0 (RTX 3080, 68 SMs)** | **Same-GPU Speedup** | Gain | Latency (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pairing `e(P1, P2)`** | 158,991.15 op/s | **815,453 op/s** | **5.13×** | `+412.9%` | 256.17 | 0.058% |
| **G1 PM (GLV)** | 2,585,630.99 op/s | **14,640,159 op/s** | **5.66×** | `+466.2%` | 28.54 | 1.526% |
| **G1 fixed PM (`w=26`)** | 26,870,530.82 op/s | **203,531,654 op/s** | **7.57×** | `+657.5%` | 11.63 | 0.401% |
| **G2 PM (GLS)** | 633,402.68 op/s | **3,356,219 op/s** | **5.30×** | `+429.9%` | 124.48 | 0.018% |
| **G2 fixed PM (`w26+J12`)** | 5,189,675.14 op/s | **31,938,627 op/s** | **6.15×** | `+515.4%` | 56.68 | 0.038% |
| **GT Exp (GLS)** | 313,821.32 op/s | **3,823,834 op/s** | **12.18×** | `+1118.5%` | 54.63 | 0.250% |
| **GT fixed Exp (`GT26J`)** | 936,094.84 op/s | **32,134,237 op/s** | **34.33×** | `+3332.8%` | 28.17 | 1.083% |

> **Full RTX 3080 Same-GPU Results (see Section 3 & 360-row CSV)**: SM2 Sign **`307.4M op/s`** (**`36.73×`** vs same-GPU gECC), Fixed PMul **`291.4M`** (**`34.59×`**), Verify **`11.26M`** (**`3.48×`**); SM3 Multi-Block **`3,451.3 Gbps`** (**`13.65×`** vs firefrogliu); SM4-CTR 0-BC **`1,869.9 Gbps`** (**`1.49×`** vs caixianzhang / **`25.18×`** vs BESTICSP); SM9-IBS Verify Tier-2 **`791.1K / 773.9K op/s`** (cached / Full `H1+P`), with all Tier-3 0 MB table E2E checks PASS.

### 2.3 RTX 5060 Ti Tier 3: Host-to-Host End-to-End (0 MB Resident Tables, 10-Run Mean)

| End-to-End Workload (Public API) | Batch Size | 1st In-Proc Call | 10-Run Steady Mean (`CV%`) | Steady Throughput | Latency / Bandwidth |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **SM3 Full Padded Messages** (`hash_messages_batch_cuda`) | `65,536 × 1024B` (64 MiB) | `71.85 ms` | `4.90 ms` (`2.00%`) | **13,384,745 msg/s** | **109.65 Gbps** |
| **SM4-CTR128 Streaming** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M blks) | `11.03 ms` | `9.73 ms` (`2.69%`) | **431.28 Mblk/s** | **55.20 Gbps** |
| **SM4-ECB Standard** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M blks) | `9.66 ms` | `9.62 ms` (`1.53%`) | **436.05 Mblk/s** | **55.81 Gbps** |
| **SM2 Raw-Msg Sign 64B** (`sign_messages_batch_cuda`) | `4,096 × 64B` *(distinct keys/IDs)* | `0.69 ms` | `0.61 ms` (`0.87%`) | **6,762,685 op/s** | `0.148 µs/op` |
| **SM2 Raw-Msg Verify 64B** (`verify_messages_batch_cuda`) | `4,096 × 64B` *(distinct keys/IDs)* | `1.38 ms` | `0.95 ms` (`1.32%`) | **4,315,153 op/s** | `0.232 µs/op` |
| **SM2 Raw-Msg Sign + DER** | `4,096 × 64B` *(distinct keys/IDs)* | `(warm)` | `0.72 ms` (`1.17%`) | **5,672,135 op/s** | `0.176 µs/op` |
| **SM2 DER + Raw-Msg Verify** | `4,096 × 64B` *(distinct keys/IDs)* | `(warm)` | `0.98 ms` (`0.40%`) | **4,173,696 op/s** | `0.240 µs/op` |
| **SM9-IBS KeyGen** (`sm9_ibs_keygen_batch_cuda`) | `1,024` distinct IDs | `1.83 ms` | `1.51 ms` (`0.39%`) | **678,789 op/s** | `1.473 µs/op` |
| **SM9-IBS Sign** (`sm9_ibs_sign_batch_cuda`) | `1,024 × 64B` | `13.12 ms` | `10.26 ms` (`0.10%`) | **99,771 op/s** | `10.023 µs/op` |
| **SM9-IBS Verify** (`sm9_ibs_verify_batch_cuda`, incl. $G_2$ chk) | `1,024 × 64B` | `19.39 ms` | `17.50 ms` (`0.19%`) | **58,516 op/s** | `17.089 µs/op` |
| **SM9-IBE KEM Encap** (`sm9_ibe_kem_encap_batch_cuda`) | `1,024` (32B key) | `11.52 ms` | `10.78 ms` (`0.29%`) | **94,955 op/s** | `10.531 µs/op` |
| **SM9-IBE KEM Decap** (`sm9_ibe_kem_decap_batch_cuda`, incl. $G_2$ chk) | `1,024` (32B key) | `8.09 ms` | `6.98 ms` (`0.09%`) | **146,642 op/s** | `6.819 µs/op` |
| **SM9-KA MsgExch** (`sm9_ka_msg_exchange_batch_cuda`) | `1,024` distinct IDs | `2.25 ms` | `2.17 ms` (`0.08%`) | **471,236 op/s** | `2.122 µs/op` |
| **SM9-KA Initiator / Responder** (`sm9_ka_session_key_batch_cuda`, incl. $G_2$ chk) | `1,024` (32B key) | `21.76 ms` / `(warm)` | `20.67` / `20.62 ms` | **49,541 / 49,664 op/s** | `20.19 / 20.14 µs/op` |

> **Fresh-Process True Cold Start (`./build/bench_e2e --cold <op>`, incl. CUDA context init, all PASS)**: `sm3` `85.68 ms` · `sm4_ctr` `86.34 ms` · `sm4_ecb` `86.07 ms` · `sm2_keygen` `91.30 ms` · `sm9_ibs_keygen` `116.14 ms` · `sm9_ibe_keygen` `116.21 ms` · `sm9_ka_keygen` `128.95 ms`.

---

## 3. 12-GPU Cross-Architecture Matrix & Interactive Dashboard (Full v10.0)

- **Full Dataset & Visualization**: **[Live Interactive Dashboard (`lcy1317.github.io/guomi-gpu`)](https://lcy1317.github.io/guomi-gpu/)** · [360-Row Matrix CSV](benchmarks/results/guomi_v9_gpu_matrix.csv) · [Local Offline Page (`docs/index.html`)](docs/index.html)
- **Environment Note**: All 12 GPUs (**7 Dedicated Bare-Metal + 5 Vast.ai Reference**) have been uniformly benchmarked on **`v10.0`** across all 30 operators (`360/360` rows verified, `35/35` compliance PASS, zero `N/A` rows). The 5 `Vast.ai` entries serve **strictly as same-instance relative speedup & identical RTX 3080 vs GAPS paper references**.

| GPU Model | Version | Environment | Arch / SMs / VRAM | SM3 Multi (same GPU) | SM4 Best (same GPU) | SM2 Sign (same GPU) | SM2 Verify (same GPU) | SM9 Pairing (vs GAPS T4) | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | `v10.0` | Vast.ai (380W) | `sm_86` · 68 · 10GB | **3,451.3 Gbps** (13.65×) | **1,869.9 Gbps** (1.49×) | **307.4M** (36.7×) | **11.26M** (3.48×) | **0.82M** (**5.13× same-GPU**) | **0.79M** / `0.77M` |
| **RTX 4060 Ti** | `v10.0` | Bare-Metal | `sm_89` · 34 · 8GB | **1,987.0 Gbps** (8.70×) | **1,008.6 Gbps** (1.18×) | **139.1M** (27.4×) | **6.64M** (3.71×) | **0.85M** (5.32×) | **0.80M** / `0.78M` |
| **RTX 4070 SUPER** | `v10.0` | Bare-Metal | `sm_89` · 56 · 12GB | **3,224.4 Gbps** (9.08×) | **1,759.1 Gbps** (1.20×) | **267.8M** (26.5×) | **12.93M** (3.86×) | **1.58M** (9.92×) | **1.50M** / `1.46M` |
| **RTX 4080 SUPER** | `v10.0` | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,738.5 Gbps** (10.13×) | **2,586.1 Gbps** (1.55×) | **369.3M** (29.2×) | **15.96M** (3.88×) | **1.89M** (11.86×) | **1.80M** / `1.75M` |
| **RTX 4090** | `v10.0` | Bare-Metal | `sm_89` · 128 · 24GB | **6,889.4 Gbps** (12.44×) | **3,716.7 Gbps** (1.21×) | **554.2M** (33.1×) | **27.23M** (4.06×) | **3.43M** (21.60×) | **3.30M** / `3.16M` |
| **RTX 5060** | `v10.0` | Bare-Metal | `sm_120` · 30 · 8GB | **2,087.0 Gbps** (6.97×) | **1,229.5 Gbps** (1.60×) | **202.8M** (36.1×) | **8.36M** (4.00×) | **0.99M** (6.24×) | **0.95M** / `0.92M` |
| **RTX 5060 Ti** | `v10.0` | Bare-Metal | `sm_120` · 36 · 16GB | **2,751.3 Gbps** (7.85×) | **1,493.7 Gbps** (1.60×) | **248.2M** (33.4×) | **10.60M** (4.19×) | **1.26M** (7.95×) | **1.20M** / `1.17M` |
| **RTX 5070** | `v10.0` | Vast.ai (250W) | `sm_120` · 48 · 12GB | **3,753.8 Gbps** (6.57×) | **2,060.1 Gbps** (1.62×) | **360.1M** (34.8×) | **14.70M** (3.93×) | **1.71M** (10.78×) | **1.63M** / `1.59M` |
| **RTX 5070 Ti** | `v10.0` | Bare-Metal | `sm_120` · 70 · 16GB | **5,133.0 Gbps** (9.49×) | **2,832.1 Gbps** (1.63×) | **450.7M** (36.0×) | **19.50M** (4.37×) | **2.35M** (14.75×) | **2.23M** / `2.16M` |
| **RTX 5080** | `v10.0` | Bare-Metal | `sm_120` · 84 · 16GB | **5,540.3 Gbps** (8.59×) | **3,169.9 Gbps** (1.53×) | **476.9M** (33.7×) | **21.19M** (4.35×) | **2.57M** (16.15×) | **2.43M** / `2.37M` |
| **RTX 5090** | `v10.0` | Vast.ai (600W) | `sm_120` · 170 · 32GB | **12,214.8 Gbps** (12.88×) | **6,075.1 Gbps** (1.41×) | **958.4M** (35.0×) | **44.68M** (4.75×) | **5.32M** (33.44×) | **5.08M** / `4.92M` |
| **B200** | `v10.0` | Vast.ai (910W) | `sm_100` · 148 · 178GB | **6,859.5 Gbps** (2.23×) | **2,896.5 Gbps** (1.13×) | **629.2M** (24.7×) | **20.57M** (2.77×) | **2.50M** (15.74×) | **2.40M** / `2.35M` |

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
| `cuda` | NVIDIA GPU (`sm_80..sm_120`) | `8×32 MAD96`, Wuille-Maxwell `divsteps2`, 3-Lane Coop3, Voronoi CVP `GT26J`, 91-LOP3 BS32 | **Completed** |
| `cpu` | x86_64 / ARM64 | Reference SM3/SM4 implementations and host-side SM2 `ZA`/DER verification helpers | **Completed** |
| `opencl` | AMD / Intel / ARM GPU | Cross-vendor OpenCL kernels (HAL stub reserved) | Planned |
| `kuda` | Heterogeneous / Edge | Compatibility layer based on [EwokOS/KUDA](https://github.com/MisaZhu/ewokos) (HAL stub reserved) | Planned |

```text
guomi-gpu/
├── include/guomi_gpu/          # backend.h, guomi_all.h, sm2.h, sm3.h, sm4.h, sm9.h
├── src/
│   ├── core/                   # backend_selector.cpp, algorithm_registry.cpp, bench_utils.h
│   └── backends/
│       ├── cuda/{sm2,sm3,sm4,sm9}/   # CUDA kernels & public APIs (incl. sm2_g_comb.cuh)
│       ├── cpu/sm3_sm4_cpu.cpp       # CPU reference verification backend
│       └── {opencl,kuda}/            # [Planned] Cross-backend HAL stubs
├── examples/demo_guomi.cpp     # Minimal SM2 / SM3 / SM4 / SM9 integration example
├── tests/                      # test_all.cu (35 compliance/edge tests), test_gmssl_interop.cu (20 tests)
├── benchmarks/                 # bench_all.cu, bench_e2e.cu, standalone benches & results/*.csv
└── docs/index.html             # Zero-dependency 12-GPU interactive comparison dashboard (360 rows)
```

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
- **SM9**: GAPS (*Cybersecurity* 2024, RTX 3080 68 SMs) Table 4 primitives & Table 2 scheme results; direct same-GPU **RTX 3080 (`sm_86`, 68 SMs)** v10.0 run achieves Pairing `815,453` vs `158,991.15 op/s` (**`5.13×`**) and GT fixed Exp **`34.33×`** (`5.13×–34.33×` across all 7 primitives)

---

## 6. License, Attribution Notice & References

- **Non-Academic Scope**: This project is **NOT an academic work**; it is provided solely for engineers and practitioners who need SM cryptographic computation optimization, and is not published as an academic paper or academic benchmark.
- **Open-Source License & Attribution**: Licensed under the **[MIT License](LICENSE)**. Any individual, team, or organization using, modifying, integrating, or redistributing this project (in whole or in part, including source code, algorithmic implementations, or benchmark data) **must NOT claim it as self-developed / original in-house work**, and **must clearly attribute the original source (`guomi-gpu` / `lcy1317`)** while preserving the original copyright and [MIT License](LICENSE) notice.
- **Roadmap**: OpenCL cross-vendor backend, KUDA compatibility layer, SM4-GCM authenticated encryption, and Python / Go bindings.

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO, 2025.
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES, 2019 (and Wuille/Maxwell `divsteps2` bounds).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation, 2013; K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO, 2003.
5. Chinese National Standards: **GB/T 32905 (SM3)** · **GB/T 32907 (SM4)** · **GB/T 17964** · **GB/T 32918.2 (SM2)** · **GB/T 38635.2 (SM9)**.
