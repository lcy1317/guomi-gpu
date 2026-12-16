# guomi-gpu

[简体中文](README.md) | **English**

> **Scope & Attribution Notice**: This project is **NOT an academic work**; it is provided for engineers and practitioners who have SM (Chinese commercial cryptography) computation optimization needs. Released under the [MIT License](LICENSE): any use, modification, integration, or redistribution **must NOT claim this project as self-developed / original in-house work**, and **must clearly attribute the original source (`guomi-gpu` / `lcy1317`)** while retaining the original copyright and license notice.

High-performance GPU acceleration framework for core SM cryptographic algorithms (**SM2 / SM3 / SM4 / SM9**), providing a primary **CUDA** backend, a **CPU** reference verification backend, and GB/T-compliant C++ batch APIs for application integration (`OpenCL` / `KUDA` HAL stubs reserved and marked `[Planned]`).

- **Version**: `v11.0` · **License**: [MIT License](LICENSE) · **Architectures**: `sm_80 / sm_86 / sm_89 / sm_90 / sm_100 / sm_120`
- **Compliance & Verification**: `35/35` independent GM/T standard vector & security boundary tests PASS (including Wuille-Maxwell `divsteps2`, SM2 zero-inverse forgery guards & strict DER, SM9 exact Frobenius $G_2$ subgroup checks & absorbing-zero `ZZZ==0` XYZZ, thread-safe SM4 `CTR128`/`CTR32`); includes a `20/20` GmSSL 3.x bidirectional interop suite and full post-benchmark batch verification
- **Core Performance (RTX 5060 Ti, 10 idle runs)**: **`94.14%` UB** (24 deduplicated ops, all ≤100%) / **`94.33%` UB** (25-op compat; `98.37% / 98.40%` on legacy v6.0 ruler) under recalibrated v11.0 first-principles bounds; Tier-3 host E2E (0 MB resident tables) reaches **`6.40M op/s`** SM2 sign, **`4.22M op/s`** SM2 verify, and **`1,045.08 Gbps`** Tier-2 padded SM3
- **12-GPU Fleet Matrix**: All **12 GPUs** (**7 Dedicated Bare-Metal + 5 Vast.ai Reference**) unified at **`v11.0`** with `360/360` verified matrix rows and `35/35` compliance PASS — including an identical **RTX 3080 (`sm_86`, 68 SMs)** directly benchmarked against GAPS Table 4 (**`5.12×`** Pairing, **`32.77×`** GT fixed) · **[Live Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)**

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

## 2. Benchmarks (RTX 5060 Ti `sm_120`, v11.0)

Results are reported strictly across three measurement tiers:
- **Tier 1**: Device-resident raw kernel throughput (`bench_all`).
- **Tier 2**: Device-resident full standard flows (including SM3 padding and full SM9 `H1/H2/KDF`; transparently separating cached public points `cached P_ver/Q_B` from timed from-ID `Full H1+P/QB`).
- **Tier 3**: Host-to-host public API end-to-end (`bench_e2e`, including OS CSPRNG, H2D/D2H, synchronization, and encoding/decoding, **0 MB resident precomputed tables**, runtime distinctness assertions, and tamper-rejection checks).

> **Methodology Note**: The GAPS paper (*Cybersecurity* 2024) evaluated SM9 on an **RTX 3080 (10GB, 68 SMs)**, where **Table 4** reports core curve & pairing primitives and **Table 2** reports end-to-end scheme requests including host allocation and PCIe transfers (Table 1 covers cost breakdown and Table 3 lists hardware). To eliminate generational hardware differences, **Section 2.2 replaces the primary GAPS paper comparison with direct same-GPU RTX 3080 (`sm_86`, 68 SMs) measurements**; Section 2.1 preserves the 10-run RTX 5060 Ti strict theoretical upper bound (`% of UB`) evaluation without mixing ratios across SM9 scheme scopes. SM4-CTR BS32 is compared against two baselines; summary UB means report both the 24-op deduplicated and 25-op compatible averages. SM4-GCM is not yet implemented.

### 2.1 RTX 5060 Ti Tier 1 / Tier 2: Theoretical UB Attainment & Same-GPU Baselines (10-Run Mean)

| Family | Operator & Measurement Boundary | Open-Source / Paper Ref | **v11.0 Measured** | Recalibrated `UB` | `% of UB` | Ratio Ref | CV |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SM9 Core** | **Pairing `e(P1, P2)`** *(Tier-1, 6-mul `exp_t`)* | 158,991.15 op/s *(GAPS T4, 3080)* | **1,336,457 op/s** | 1,434,100 op/s | **93.19%** | 8.41× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.040% |
| **SM9 Core** | **G1 PM (GLV)** *(Tier-1)* | 2,585,631 op/s *(GAPS T4, 3080)* | **12,105,459 op/s** | 12,642,680 op/s | **95.75%** | 4.68× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.238% |
| **SM9 Core** | **G1 fixed PM (`w=26`)** *(Tier-1)* | 26,870,531 op/s *(GAPS T4, 3080)* | **190,285,154 op/s** | 200,393,314 op/s | **94.96%** | 7.08× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.295% |
| **SM9 Core** | **G2 PM (GLS, `G2JacW`)** *(Tier-1)* | 633,403 op/s *(GAPS T4, 3080)* | **5,205,786 op/s** | 5,384,412 op/s | **96.68%** | 8.22× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.204% |
| **SM9 Core** | **G2 fixed PM (`w26+J12`)** *(Tier-1)* | 5,189,675 op/s *(GAPS T4, 3080)* | **64,733,523 op/s** | 66,211,826 op/s | **97.77%** | 12.47× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.230% |
| **SM9 Core** | **GT Exp (GLS)** *(Tier-1)* | 313,821 op/s *(GAPS T4, 3080)* | **3,085,226 op/s** | 3,536,353 op/s | **87.24%** | 9.83× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.065% |
| **SM9 Core** | **GT fixed Exp (`GT26J`)** *(Tier-1)* | 936,095 op/s *(GAPS T4, 3080)* | **32,216,549 op/s** | 36,920,290 op/s | **87.26%** | 34.42× *(cross-GPU; same-GPU 3080 in §2.2)* | 0.389% |
| **SM9 Schemes** | **SM9-IBS KeyGen** *(Tier-2)* | 2,038,071 op/s *(GAPS T2)* | **169,594,393 op/s** | 176,145,203 op/s | **96.28%** | *Cross-scope* | 0.039% |
| **SM9 Schemes** | **SM9-IBS Sign** *(Tier-2, full 384B H2)* | 248,240 op/s *(GAPS T2)* | **8,731,906 op/s** | 9,640,492 op/s | **90.58%** | *Cross-scope* | 0.225% |
| **SM9 Schemes** | **SM9-IBS Verify (cached `P_ver`)** *(Tier-2)* | 88,025 op/s *(GAPS T2)* | **1,266,680 op/s** | 1,378,611 op/s | **91.88%** | *Cross-scope* | 0.025% |
| **SM9 Schemes** | **SM9-IBS Verify (Full `H1+P`)** *(Tier-2, sep.)* | 88,025 op/s *(GAPS T2)* | **1,233,360 op/s** | — | — | *Cross-scope* | 0.047% |
| **SM9 Schemes** | **SM9-IBE KeyGen** *(Tier-2)* | 550,718 op/s *(GAPS T2)* | **62,090,683 op/s** | 63,331,262 op/s | **98.04%** | *Cross-scope* | 0.056% |
| **SM9 Schemes** | **SM9-IBE KEM Encap (cached `Q_B`)** *(Tier-2)* | 238,001 op/s *(GAPS T2)* | **8,709,973 op/s** | 9,658,768 op/s | **90.18%** | *Cross-scope* | 0.092% |
| **SM9 Schemes** | **SM9-IBE KEM Encap (Full `H1+QB`)** *(Tier-2, sep.)* | 238,001 op/s *(GAPS T2)* | **7,850,961 op/s** | — | — | *Cross-scope* | 0.173% |
| **SM9 Schemes** | **SM9-IBE KEM Decap** *(Tier-2, full KDF)* | 148,261 op/s *(GAPS T2)* | **1,330,161 op/s** | 1,433,495 op/s | **92.79%** | *Cross-scope* | 0.074% |
| **SM9 Schemes** | **SM9-KA KeyGen** *(Tier-2)* | 550,348 op/s *(GAPS T2)* | **62,168,018 op/s** | 63,331,262 op/s | **98.16%** | *Cross-scope* | 0.275% |
| **SM9 Schemes** | **SM9-KA MsgExch (cached `Q_B`)** *(Tier-2)* | 1,137,015 op/s *(GAPS T2)* | **12,105,448 op/s** | 12,642,680 op/s | **95.75%** | *Cross-scope* | 0.270% |
| **SM9 Schemes** | **SM9-KA MsgExch (Full `H1+QB`)** *(Tier-2, sep.)* | 1,137,015 op/s *(GAPS T2)* | **11,271,358 op/s** | — | — | *Cross-scope* | 0.106% |
| **SM9 Schemes** | **SM9-KA SKeyGen** *(Tier-2, bilateral KDF)* | 77,997 op/s *(GAPS T2)* | **894,580 op/s** | 995,312 op/s | **89.88%** | *Cross-scope* | 0.027% |
| **SM2 Curve** | **SM2 Sign** *(Tier-1, digest, 1.18M distinct keys)* | 7,431,141 op/s *(gECC)* | **256,199,601 op/s** | 264,069,676 op/s | **97.02%** | **34.48×** | 0.158% |
| **SM2 Curve** | **SM2 Verify** *(Tier-1, 0-inv + forgery guard)* | 2,529,196 op/s *(gECC)* | **10,706,493 op/s** | 11,234,013 op/s | **95.30%** | **4.23×** | 0.045% |
| **SM2 Curve** | **SM2 Fixed PMul** *(Tier-1, `w=24` 5.12GB, 81.1ms build)* | 6,144,491 op/s *(gECC)* | **254,782,899 op/s** | 271,222,126 op/s | **93.94%** | **41.47×** | 0.058% |
| **SM2 Curve** | **SM2 Unknown PMul** *(Tier-1)* | 3,932,695 op/s *(gECC)* | **11,185,802 op/s** | 11,766,836 op/s | **95.06%** | **2.84×** | 0.024% |
| **SM3 Hash** | **SM3 64B Block Compress (64 MiB)** *(Tier-1, unpadded)* | 350.27 Gbps *(firefrogliu)* | **2,129.17 Gbps** | 2,269.65 Gbps | **93.81%** | **6.08×** | 0.322% |
| **SM3 Hash** | **SM3 Multi-Block Coalesced (360 MiB)** *(Tier-1, unpadded)* | 350.27 Gbps *(firefrogliu)* | **2,762.40 Gbps** | 3,028.68 Gbps | **91.21%** | **7.89×** | 0.060% |
| **SM3 Full** | **SM3 Full-Msg Padded (1024B × 256K)** *(Tier-2, sep.)* | 350.27 Gbps *(firefrogliu)* | **1,045.08 Gbps** | — | — | **2.98×** | 0.107% |
| **SM4 Cipher** | **SM4-CTR BS32 (108 MiB)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,493.01 Gbps** | 1,507.33 Gbps | **99.05%** | **1.60×** | 0.142% |
| **SM4 Cipher** | **SM4-ECB 0-BC (108 MiB, 256b LDG/STG)** *(Tier-1)* | 934.89 Gbps *(caixianzhang)* | **1,489.49 Gbps** | 1,527.84 Gbps | **97.49%** | **1.59×** | 0.109% |
| **SM4 Cipher** | **SM4-CTR BS32 vs Const Ref** *(deduped into above)* | 54.87 Gbps *(BESTICSP)* | **1,493.01 Gbps** | 1,507.33 Gbps | **99.05%** | **27.21×** | 0.142% |
| **Summary** | **24 Deduplicated Ops / 25-Op Compat Mean (All ≤100%)** | — | **v11.0** | — | **94.14% / 94.33%** | **7.71×** *(15 ops)* | — |

> **v11.0 Theoretical Upper Bound (`UB`) Recalibration Note**: Hardware pipeline ceilings for RTX 5060 Ti (`sm_120`, 36 SMs, `2.76 GHz` P0) remain unchanged (`SM9 FpM-eq = 20.38 Gmul/s`, `SM2 FpM-eq = 32.50 Gmul/s`, `LOP3/SHF = 6.359 TOPS`, `GDDR7 = 425.56 RO / 381.96 RW GB/s`); only the minimum operation counts $C_{\min}$ of the **4 SM9 primitives whose algorithms materially improved since v6.0** (and their exact additive schemes) are updated: `G2 fixed PM` (`w=22` → `w26+J12` 10-step 18-MR: `379.3 → 307.8 M-eq`), `GT fixed Exp` (`w=22` → `GT26J` 17 `fp6_mul`: `626 → 552 M-eq`), `G2 PM` (`G2JacW` 12-MR dbl + 63-bit tight basis: `3,888 → 3,785 M-eq`), and `Pairing` (3× 6-mul `{1,3,7}` `exp_t`: `14,799 → 14,211 M-eq`), bringing **all 24/24 operators strictly ≤100%** (`87.24%–99.05%`).

### 2.2 Same-GPU RTX 3080 (`sm_86`, 68 SMs) vs GAPS Table 4 (Apples-to-Apples)

To match the exact GAPS (*Cybersecurity* 2024, Table 3) GPU hardware (**RTX 3080 10GB, 68 SMs**), we benchmarked the full `v11.0` suite on an identical stock 320W **RTX 3080 (`sm_86`, 68 SMs, CUDA 12.8)** (`35/35` compliance PASS + all batch checks PASS):

| SM9 Core Primitive (Tier-1) | GAPS Table 4 (RTX 3080, 68 SMs) | **guomi-gpu v11.0 (RTX 3080, 68 SMs)** | **Same-GPU Speedup** | Gain | Latency (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pairing `e(P1, P2)`** | 158,991.15 op/s | **813,679 op/s** | **5.12×** | `+411.8%` | 256.73 | 0.092% |
| **G1 PM (GLV)** | 2,585,630.99 op/s | **13,615,255 op/s** | **5.27×** | `+426.6%` | 30.69 | 0.409% |
| **G1 fixed PM (`w=26`)** | 26,870,530.82 op/s | **185,723,694 op/s** | **6.91×** | `+591.2%` | 12.75 | 0.617% |
| **G2 PM (GLS)** | 633,402.68 op/s | **3,370,047 op/s** | **5.32×** | `+432.1%` | 123.97 | 0.028% |
| **G2 fixed PM (`w26+J12`)** | 5,189,675.14 op/s | **31,880,466 op/s** | **6.14×** | `+514.3%` | 56.79 | 0.055% |
| **GT Exp (GLS)** | 313,821.32 op/s | **3,526,411 op/s** | **11.24×** | `+1023.7%` | 59.24 | 0.289% |
| **GT fixed Exp (`GT26J`)** | 936,094.84 op/s | **30,679,970 op/s** | **32.77×** | `+3177.4%` | 29.51 | 1.025% |

> **Full RTX 3080 Same-GPU Results (see Section 3 & 360-row CSV)**: SM2 Sign **`277.5M op/s`** (**`33.95×`** vs same-GPU gECC), Fixed PMul **`265.4M`** (**`32.17×`**), Verify **`10.48M`** (**`3.43×`**); SM3 Multi-Block **`3,123.0 Gbps`** (**`12.37×`** vs firefrogliu); SM4-ECB (0-BC 32KB) **`1,796.1 Gbps`** (**`1.48×`** vs caixianzhang / **`25.06×`** vs BESTICSP); SM9-IBS Verify Tier-2 **`790.4K / 772.0K op/s`** (cached / Full `H1+P`), all `35/35` & batch checks PASS.

### 2.3 RTX 5060 Ti Tier 3: Host-to-Host End-to-End (0 MB Resident Tables, 10-Run Mean)

| End-to-End Workload (Public API) | Batch Size | 1st In-Proc Call | 10-Run Steady Mean (`CV%`) | Steady Throughput | Latency / Bandwidth |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **SM3 Full Padded Messages** (`hash_messages_batch_cuda`) | `65,536 × 1024B` (64 MiB) | `85.41 ms` | `5.70 ms` (`1.99%`) | **11,487,629 msg/s** | **94.11 Gbps** |
| **SM4-CTR128 Streaming** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M blks) | `11.34 ms` | `10.51 ms` (`1.10%`) | **399.01 Mblk/s** | **51.07 Gbps** |
| **SM4-ECB Standard** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M blks) | `10.35 ms` | `10.50 ms` (`1.08%`) | **399.35 Mblk/s** | **51.12 Gbps** |
| **SM2 Raw-Msg Sign 64B** (`sign_messages_batch_cuda`) | `4,096 × 64B` *(distinct keys/IDs)* | `0.74 ms` | `0.64 ms` (`1.21%`) | **6,397,383 op/s** | `0.156 µs/op` |
| **SM2 Raw-Msg Verify 64B** (`verify_messages_batch_cuda`) | `4,096 × 64B` *(distinct keys/IDs)* | `1.41 ms` | `0.97 ms` (`1.22%`) | **4,220,728 op/s** | `0.237 µs/op` |
| **SM2 Raw-Msg Sign + DER** | `4,096 × 64B` *(distinct keys/IDs)* | `(warm)` | `0.76 ms` (`0.46%`) | **5,372,583 op/s** | `0.186 µs/op` |
| **SM2 DER + Raw-Msg Verify** | `4,096 × 64B` *(distinct keys/IDs)* | `(warm)` | `1.01 ms` (`0.26%`) | **4,061,386 op/s** | `0.246 µs/op` |
| **SM9-IBS KeyGen** (`sm9_ibs_keygen_batch_cuda`) | `1,024` distinct IDs | `1.87 ms` | `1.51 ms` (`0.50%`) | **679,673 op/s** | `1.471 µs/op` |
| **SM9-IBS Sign** (`sm9_ibs_sign_batch_cuda`) | `1,024 × 64B` | `13.23 ms` | `10.26 ms` (`0.13%`) | **99,758 op/s** | `10.024 µs/op` |
| **SM9-IBS Verify** (`sm9_ibs_verify_batch_cuda`, incl. $G_2$ chk) | `1,024 × 64B` | `19.42 ms` | `17.44 ms` (`0.20%`) | **58,722 op/s** | `17.030 µs/op` |
| **SM9-IBE KEM Encap** (`sm9_ibe_kem_encap_batch_cuda`) | `1,024` (32B key) | `11.49 ms` | `10.72 ms` (`0.14%`) | **95,551 op/s** | `10.466 µs/op` |
| **SM9-IBE KEM Decap** (`sm9_ibe_kem_decap_batch_cuda`, incl. $G_2$ chk) | `1,024` (32B key) | `8.16 ms` | `6.95 ms` (`0.08%`) | **147,271 op/s** | `6.790 µs/op` |
| **SM9-KA MsgExch** (`sm9_ka_msg_exchange_batch_cuda`) | `1,024` distinct IDs | `2.24 ms` | `2.16 ms` (`0.14%`) | **473,452 op/s** | `2.112 µs/op` |
| **SM9-KA Initiator / Responder** (`sm9_ka_session_key_batch_cuda`, incl. $G_2$ chk) | `1,024` (32B key) | `21.83 ms` / `(warm)` | `20.50` / `20.63 ms` | **49,946 / 49,644 op/s** | `20.02 / 20.14 µs/op` |

> **Fresh-Process True Cold Start (`./build/bench_e2e --cold <op>`, incl. CUDA context init, all PASS)**: `sm3` `87.62 ms` · `sm4_ctr` `86.63 ms` · `sm4_ecb` `86.87 ms` · `sm2_keygen` `91.25 ms` · `sm9_ibs_keygen` `114.55 ms` · `sm9_ibe_keygen` `115.76 ms` · `sm9_ka_keygen` `132.74 ms`.

---

## 3. 12-GPU Cross-Architecture Matrix & Interactive Dashboard (Full v11.0)

- **Full Dataset & Visualization**: **[Live Interactive Dashboard (`lcy1317.github.io/guomi-gpu`)](https://lcy1317.github.io/guomi-gpu/)** · [360-Row Matrix CSV](benchmarks/results/guomi_v9_gpu_matrix.csv) · [Local Offline Page (`docs/index.html`)](docs/index.html)
- **Environment Note**: All 12 GPUs (**7 Dedicated Bare-Metal + 5 Vast.ai Reference**) have been uniformly benchmarked on **`v11.0`** across all 30 operators (`360/360` rows verified, `35/35` compliance PASS, zero `N/A` rows). The 5 `Vast.ai` entries serve **strictly as same-instance relative speedup & identical RTX 3080 vs GAPS paper references**.

| GPU Model | Version | Environment | Arch / SMs / VRAM | SM3 Multi (same GPU) | SM4 Best (same GPU) | SM2 Sign (same GPU) | SM2 Verify (same GPU) | SM9 Pairing (vs GAPS T4) | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | `v11.0` | Vast.ai (320W) | `sm_86` · 68 · 10GB | **3,123.0 Gbps** (12.37×) | **1,796.1 Gbps** (1.48×) | **277.5M** (34.0×) | **10.48M** (3.43×) | **0.81M** (**5.12× same-GPU**) | **0.79M** / `0.77M` |
| **RTX 4060 Ti** | `v11.0` | Bare-Metal | `sm_89` · 34 · 8GB | **1,964.5 Gbps** (8.60×) | **1,005.7 Gbps** (1.17×) | **140.0M** (27.5×) | **6.60M** (3.68×) | **0.83M** (5.20×) | **0.79M** / `0.77M` |
| **RTX 4070 SUPER** | `v11.0` | Bare-Metal | `sm_89` · 56 · 12GB | **3,228.2 Gbps** (9.09×) | **1,747.9 Gbps** (1.19×) | **286.6M** (28.4×) | **13.05M** (3.89×) | **1.60M** (10.07×) | **1.53M** / `1.48M` |
| **RTX 4080 SUPER** | `v11.0` | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,816.5 Gbps** (9.85×) | **2,535.5 Gbps** (1.25×) | **385.2M** (27.6×) | **18.64M** (4.03×) | **2.23M** (14.05×) | **2.13M** / `2.07M` |
| **RTX 4090** | `v11.0` | Bare-Metal | `sm_89` · 128 · 24GB | **6,890.7 Gbps** (12.44×) | **3,687.6 Gbps** (1.20×) | **587.7M** (35.1×) | **26.91M** (4.01×) | **3.35M** (21.05×) | **3.23M** / `3.08M` |
| **RTX 5060** | `v11.0` | Bare-Metal | `sm_120` · 30 · 8GB | **2,137.8 Gbps** (7.14×) | **1,228.5 Gbps** (1.60×) | **210.3M** (37.5×) | **8.56M** (4.10×) | **1.07M** (6.72×) | **1.01M** / `0.98M` |
| **RTX 5060 Ti** | `v11.0` | Bare-Metal | `sm_120` · 36 · 16GB | **2,762.4 Gbps** (7.89×) | **1,493.0 Gbps** (1.60×) | **256.2M** (34.5×) | **10.71M** (4.23×) | **1.34M** (8.41×) | **1.27M** / `1.23M` |
| **RTX 5070** | `v11.0` | Vast.ai (180W) | `sm_120` · 48 · 12GB | **3,542.1 Gbps** (6.03×) | **2,007.9 Gbps** (1.58×) | **325.8M** (34.2×) | **13.64M** (3.93×) | **1.71M** (10.77×) | **1.62M** / `1.58M` |
| **RTX 5070 Ti** | `v11.0` | Bare-Metal | `sm_120` · 70 · 16GB | **5,093.3 Gbps** (9.42×) | **2,832.6 Gbps** (1.63×) | **461.1M** (36.9×) | **19.83M** (4.44×) | **2.46M** (15.46×) | **2.33M** / `2.26M` |
| **RTX 5080** | `v11.0` | Bare-Metal | `sm_120` · 84 · 16GB | **5,601.1 Gbps** (8.69×) | **3,188.6 Gbps** (1.54×) | **493.1M** (34.8×) | **21.55M** (4.42×) | **2.72M** (17.14×) | **2.57M** / `2.51M` |
| **RTX 5090** | `v11.0` | Vast.ai (600W) | `sm_120` · 170 · 32GB | **12,359.4 Gbps** (13.08×) | **6,030.7 Gbps** (1.39×) | **999.0M** (35.9×) | **46.03M** (4.87×) | **5.83M** (36.68×) | **5.56M** / `5.36M` |
| **B200** | `v11.0` | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **7,912.3 Gbps** (2.34×) | **4,672.8 Gbps** (1.82×) | **629.7M** (23.4×) | **21.24M** (2.63×) | **2.95M** (18.58×) | **2.83M** / `2.74M` |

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
- **SM9**: GAPS (*Cybersecurity* 2024, RTX 3080 68 SMs) Table 4 primitives & Table 2 scheme results; direct same-GPU **RTX 3080 (`sm_86`, 68 SMs)** `v11.0` run achieves Pairing `813,679` vs `158,991.15 op/s` (**`5.12×`**) and GT fixed Exp **`32.77×`** (`5.12×–32.77×` across all 7 primitives)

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
