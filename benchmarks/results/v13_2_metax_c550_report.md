# OpenSMX v13.2.0 — MetaX C550 (MACA 3.10.2) Optimization & First-Principles Roofline Report

## 1. Platform Specification & Standalone Silicon Microbenchmark Ceilings

All measurements were collected on a single **MetaX C550** (`xcore1002`) GPU under Ubuntu Linux (`x86_64`) using **MACA SDK 3.10.2** (`mxcc` LLVM-based MACA compiler with `-offload-arch native -O3 -std=c++17`, GCC 13.3.0, CMake + Ninja).

### 1.1 Hardware Architectural Baselines

| Hardware Parameter / Microbenchmark | Measured Value | Notes |
| --- | --- | --- |
| Compute Architecture | `xcore1002` (104 APs × 4 PEUs/AP @ 1.60 GHz) | Native wave64 execution, max 32 waves/AP (8/PEU), 512 VGPRs/PEU |
| Memory Hierarchy | 64 GiB HBM2e + 8.0 MiB Shared L2 + 32 KiB L1/AP | 128-byte cacheline granularity, 16-bank LDS |
| HBM2e Read-Only Bandwidth | 1,612.45 GB/s | Multi-AP read-only streaming sweep |
| HBM2e Device-to-Device Copy (RW) | 1,408.71 GB/s | Streaming `uint4` copy (`1,395.02 GB/s` @ 520 MiB) |
| Shared L2 Cache Read-Only Bandwidth (4 MiB) | 4,228.39 GB/s | L2-resident read-only microbenchmark |
| Empty Kernel Launch Latency | 4.268 µs | Null MACA kernel dispatch |

### 1.2 Standalone Cryptographic Silicon Ceilings (Roofline Inputs)

Every Upper Bound (UB) in Section 4 is derived strictly from isolated standalone microbenchmarks measured directly on MetaX C550 silicon (104 APs @ 1.60 GHz, zero synthetic scaling factors):

- **SM4 & SM4-GCM AEAD (`v13.2` additions, 104 APs)**:
  - 0-HBM 16-bank `1tbl-ILP2` `uint4×2` (`bs=512`): **`2,225.75 Gbps`** (CTR / ECB).
  - **SM4-GCM Single-Stream OptD (0-HBM, 52 KiB LDS = 16 KiB `sT[256][16]` + 32 KiB `sM8[8][256]` + 4 KiB `sM4[16][16]` + 128 B `s_rk[32]`, `bs=512`)**: **`1,091.02 Gbps`** (`0.900 ms` / 117 MiB; HBM RW floor = `1,408.71 GB/s` → strictly compute-bound).
  - **SM4-GCM Batch Multi-Key (isolated looped-Shoup4 64 KiB 0-BC LDS body, pure-ALU 4-bit GF($2^{128}$) reduction, `bs=192`)**: **`406.41 Gbps`** (`1.610 ms` / 78 MiB; zero-overhead 4-word outer loop avoids L1 instruction-cache thrashing observed when unrolling all 31 Shoup4 nibbles).
- **SM3 & SM3-HMAC (`v13.2` additions, 104 APs)**:
  - 0-HBM pure ALU 64-round rolling compression (`92` VGPRs): **`2,786.21 Gbps`** → pure zero-transpose ALU bounds by compression count: 16/17 (`2,622.32 Gbps`), 16/18 (`2,476.63 Gbps`), 16/20 (`2,228.97 Gbps`).
  - Isolated direct-`__ldg` 64B-block kernel (64 MiB R + 32 MiB W): **`2,468.98 Gbps`**.
- **SM2 & SM9 Isolated Primitives**: Unchanged from `v13.1` (`fp_mul = 0.03414 ns` SM2 / `0.03329 ns` SM9; 5.12 GiB random gather `3.947 ns`; `miller_v6 = 416.67 ns`; `G1/G2/GT` tables `8.63 / 11.80 / 13.90 GiB`).

---

## 2. MACA Backend Architecture & `v13.2` Optimization Highlights

The MetaX MACA backend is isolated on the dedicated `MACA` branch (`-DGUOMI_ENABLE_MACA=ON -DGUOMI_ENABLE_CUDA=OFF`, compiling via `mxcc -x maca -offload-arch native`) with zero impact on the default `main` CUDA/CPU build. Building on the `v13.1` wave64 SM2/SM3/SM4/SM9 foundation, `v13.2.0` adds full **GB/T 36624 / RFC 8998 SM4-GCM AEAD** and **GB/T 33560-2026 SM3-HMAC** support across C++17 sync/async APIs, `GpuWorkspace`, `DynamicDispatcher`, and the 69-symbol C99 ABI (`libopensmx_c.so.13.2.0`):

1. **SM4-GCM Single-Stream OptD (`sm4_api_cuda.cu`, `sm4_cuda.cu`)**: Replaced BS32+SMEM (`666.29 Gbps`) with a 52 KiB LDS OptD fused CTR+GHASH kernel (`512` threads/block, `grid = 104`, `16` logical 32-lane sub-warps/AP) combining 16-bank SM4 T-table `sT[256][16]`, 32 KiB 8-bit `sM8[8][256]` + 4 KiB 4-bit `sM4[16][16]` LDS.128 GHASH lookups, overlapped HBM `uint4` loads, `__noinline__ gf128_mul_rev_cold` epilogue, and even 10-wave (`130 MiB` = exact 5.0 tiles/sub-warp) load balance: **`666.29 -> 1,054.29 Gbps`** (**`+58.2%`**, **`96.63%`** of 0-HBM UB).
2. **SM4-GCM Batch Multi-Key Zero-Spill Shoup4 (`sm4_api_cuda.cu`)**: Added a dedicated uniform-length kernel `k_sm4_gcm_encrypt_batch_uniform` (`BS=192`, `64 KiB` LDS = `16 KiB sT[256][16] + 48 KiB 0-BC sM4[4][16][192]`):
   - Replaced `__constant__` 4-bit GF($2^{128}$) reduction table (which serialized 64-lane divergent lookups) with pure ALU `(rem<<28) ^ (rem<<27) ^ (rem<<26) ^ (rem<<21)`.
   - Eliminated all `__noinline__` calls taking `&rk[32]` to keep `rk[32]` strictly register-resident (zero HBM scratch spill).
   - Used a `#pragma unroll 1` 4-word outer Shoup4 loop (8 unrolled nibbles inner) to eliminate L1 instruction-cache thrashing (`+42%` jump from `285.7 -> 397.78 Gbps`), paired with exact 4-wave (`79,872 × 1024B = 78 MiB`) dispatch: **`130.67 -> 397.78 Gbps`** (**`3.04×`** over Karatsuba, **`97.88%`** of isolated looped-Shoup4 ceiling).
3. **SM3-HMAC & Full-Msg 128B Swizzled Cooperative Loader (`sm3_api_cuda.cu`)**: Upgraded `__MACACC__` `k_sm3_api_uniform_128b` to 16 KiB swizzled `uint4 s_blk[2][2][256]` 128B full-cacheline wave64 cooperative loads (4 blocks/AP = 8 waves/AP, 4× fewer LDS ops):
   - `SM3 Full-Msg Padded (1024B)`: `2,183.02 -> 2,263.83 Gbps`
   - `SM3-HMAC Shared-Key (1024B)`: `2,068.03 -> 2,148.50 Gbps` (`100.5%` of ideal 17/18 compression-count scaling)
   - `SM3-HMAC Multi-Key (1024B)`: `1,821.23 -> 1,943.25 Gbps` (`101.0%` of ideal 17/20 compression-count scaling)

---

## 3. Compliance, Stability Soak & CPU-Only Regression Verification

| Test Suite | Target / Build | Result | Verification Details |
| --- | --- | :---: | --- |
| `cpu_smoke` | MetaX C550 & CPU-only | **PASS** | Registry, SM3/SM3-HMAC/SM4/SM4-GCM/SM2 CPU reference & strict DER checks |
| `compliance_all` (`test_all`) | MetaX C550 | **PASS** | **41/41 PASS (0 SKIP, 0 FAIL)**: SM2 (7/7), SM3+HMAC (7/7), SM4+GCM (10/10, RFC 8998 + 256 KiB + 513-pkt RUP-safe batch), SM9 (17/17 incl. `w=26`, `GT26J`, $T_{13}$/$t_1=0$) |
| `v13_engineering` | MetaX C550 & CPU-only | **PASS** | `GpuWorkspace` lifecycle/reuse + SM4-GCM per-key cache switching, `DynamicDispatcher` P95/CSV/JSON, SM3-HMAC/SM4-GCM/SM2/SM9 async, 4-thread concurrency, 69-sym C99 ABI |
| `v13_stability_soak` | MetaX C550 | **PASS** | Multi-stream SM3+SM3-HMAC+SM4-CTR/GCM+SM2+SM9 verified every cycle; 0 steady-state pool allocs, 0 HBM leak |
| `baseline_comparator_controls` | MetaX C550 & CPU-only | **PASS** | 41/41 comparator integrity negative controls |
| `integration_demo` (`demo_guomi`) | MetaX C550 | **PASS** | End-to-end SM3, SM3-HMAC, SM4-CTR128/GCM, SM2+DER, SM9 IBS/IBE-KEM/KA integration |

---

## 4. Tier-1 & Tier-2 Device-Resident Benchmarks & First-Principles Roofline (`bench_all --runs 10`)

Raw verified records: [v13_2_bench_all_c550.jsonl](v13_2_bench_all_c550.jsonl) (**36/36 records `verified=true`, `runs=10`**).

### 4.1 Family & Composite Roofline Summary

| Algorithm Family | Operators | Avg % of Hardware UB | Min / Max % of UB | Strict $\le 100\%$ Check |
| --- | ---: | ---: | ---: | --- |
| **SM4 (CTR / ECB)** | 2 | **94.79%** | 94.73% / 94.86% | PASS |
| **SM4-GCM AEAD (`v13.2` new)** | 2 | **97.26%** | 96.63% / 97.88% | PASS |
| **SM3 (64B / Multi-Block)** | 2 | **93.93%** | 92.82% / 95.05% | PASS |
| **SM2** | 4 | **92.32%** | 88.23% / 96.06% | PASS |
| **SM9 Core (Tier-1)** | 7 | **94.98%** | 92.80% / 98.58% | PASS |
| **SM9 Schemes (Tier-2)** | 9 | **95.67%** | 93.62% / 98.16% | PASS |
| **24-Op Canonical Composite** | **24** | **94.69%** | **88.23% / 98.58%** | **24/24 PASS** |
| **26-Op Composite (+2 SM4-GCM)** | **26** | **94.89%** | **88.23% / 98.58%** | **26/26 PASS** |

### 4.2 Symmetric, Hash, MAC & AEAD Families (SM4, SM4-GCM, SM3, SM3-HMAC)

| Tier | Family | Operation | Kernel Path | Payload / Batch | Mean (ms) | p95 (ms) | Throughput | CV (%) | Hardware UB | % of UB |
| :---: | :--- | :--- | :--- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | SM4 | SM4-CTR (0-BC 32KB) | `0-BC-32KB` | 130 MiB (8.52M blks) | 0.517 | 0.523 | **2,108.41 Gbps** | 0.502% | 2,225.75 Gbps | **94.73%** |
| T1 | SM4 | SM4-ECB (0-BC 32KB) | `0-BC-32KB` | 130 MiB (8.52M blks) | 0.517 | 0.524 | **2,111.24 Gbps** | 0.611% | 2,225.75 Gbps | **94.86%** |
| T1 | SM4 | SM4-CTR (Bitsliced-32) | `BS32` | 130 MiB (8.52M blks) | 0.672 | 0.681 | **1,622.86 Gbps** | 0.545% | — *(alt path)* | — |
| T1 | SM4 | SM4-ECB (Bitsliced-32) | `BS32` | 130 MiB (8.52M blks) | 0.751 | 0.755 | **1,451.34 Gbps** | 0.359% | — *(alt path)* | — |
| T2 | SM4 | **SM4-GCM Single-Stream (AEAD)** | `T0BC-OptD-52KB` | 130 MiB random | 1.034 | 1.038 | **1,054.29 Gbps** | 0.152% | 1,091.02 Gbps | **96.63%** |
| T2 | SM4 | **SM4-GCM Batch (1024B)** | `Shoup4-0BC-64KB` | 78 MiB (79,872 msgs) | 1.645 | 1.674 | **397.78 Gbps** | 0.934% | 406.41 Gbps | **97.88%** |
| T1 | SM3 | SM3 64B-Block Batch | `64B-batch` | 64 MiB (1.05M blks) | 0.234 | 0.241 | **2,291.72 Gbps** | 1.563% | 2,468.98 Gbps | **92.82%** |
| T1 | SM3 | SM3 Multi-Block SoA | `SoA-1KiB-520MiB` | 520 MiB (8.52M blks) | 1.647 | 1.649 | **2,648.25 Gbps** | 0.069% | 2,786.21 Gbps | **95.05%** |
| T2 | SM3 | SM3 Full-Msg Padded (1024B) | `padded-1024B-256K` | 256 MiB (262,144 msgs) | 0.949 | 0.952 | **2,263.83 Gbps** | 0.212% | 2,622.32 Gbps *(0-LDS)* | **86.33%** |
| T2 | SM3 | **SM3-HMAC Shared-Key (1024B)** | `hmac-128B-256K` | 256 MiB (262,144 msgs) | 1.000 | 1.001 | **2,148.50 Gbps** | 0.167% | 2,476.63 Gbps *(0-LDS)* | **86.75%** |
| T2 | SM3 | **SM3-HMAC Multi-Key (1024B)** | `hmac-mk-128B-256K` | 256 MiB (262,144 msgs) | 1.105 | 1.108 | **1,943.25 Gbps** | 0.148% | 2,228.97 Gbps *(0-LDS)* | **87.18%** |

> **Note on SM3-HMAC scaling**: Relative to the `17`-compression `SM3 Full-Msg Padded (1024B)` kernel (`2,263.83 Gbps`), `SM3-HMAC Shared-Key` (`18` compressions, `2,148.50 Gbps`) and `SM3-HMAC Multi-Key` (`20` compressions, `1,943.25 Gbps`) achieve **100.5%** and **101.0%** of ideal compression-count scaling (zero HMAC wrapper overhead).

### 4.3 SM2 Elliptic Curve Operations (`w=24` Table = 5,124.00 MiB, Precomp = 127.76 ms)

| Operation | Batch $N$ | Mean (ms) | p95 (ms) | Throughput (op/s) | CV (%) | Hardware UB (op/s) | % of UB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SM2 Sign (`w=24+inv1d`) | 27,262,976 | 134.47 | 134.56 | **202,748,072.0** | 0.036% | 225,073,148.8 | **90.08%** |
| SM2 Fixed PMul ($[k]G$) | 27,262,976 | 160.44 | 160.56 | **169,927,345.7** | 0.060% | 192,604,006.2 | **88.23%** |
| SM2 Unknown PMul ($[k]P$) | 6,815,744 | 765.49 | 765.81 | **8,903,737.9** | 0.026% | 9,268,948.1 | **96.06%** |
| SM2 Verify (`0-inv`) | 3,407,872 | 398.47 | 398.68 | **8,552,449.1** | 0.029% | 9,009,628.9 | **94.93%** |

### 4.4 SM9 Tier-1 Core & Tier-2 Schemes (`G1-w26` 8,625.0 MiB, `G2-w26+J12` 11,795.3 MiB, `GT26J` 14,236.6 MiB)

| Tier | Operation | Path | Batch $N$ | Mean (ms) | Throughput (op/s) | CV (%) | Hardware UB (op/s) | % of UB |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | Optimal Ate Pairing | `Coop3` | 638,976 | 464.54 | **1,375,495.3** | 0.128% | 1,395,303.4 | **98.58%** |
| T1 | $G_1$ PM (GLV) | `GLV-L2w5` | 1,277,952 | 90.47 | **14,125,553.0** | 0.054% | 15,001,500.2 | **94.16%** |
| T1 | $G_1$ Fixed PM | `G1-w26` | 6,815,744 | 34.02 | **200,323,390.5** | 0.090% | 210,482,003.8 | **95.17%** |
| T1 | $G_2$ PM (GLS) | `GLS-G2JacW` | 1,277,952 | 241.19 | **5,298,578.4** | 0.098% | 5,709,392.0 | **92.80%** |
| T1 | $G_2$ Fixed PM | `G2-w26+J12` | 3,620,864 | 47.39 | **76,404,040.5** | 0.170% | 80,687,521.4 | **94.69%** |
| T1 | $G_T$ Exp (GLS) | `GLS-Booth5` | 638,976 | 190.11 | **3,361,030.9** | 0.800% | 3,537,318.7 | **95.02%** |
| T1 | $G_T$ Fixed Exp | `GT26J` | 2,555,904 | 78.09 | **32,730,960.5** | 0.253% | 34,660,843.6 | **94.43%** |
| T2 | SM9-IBS KeyGen | `G1-w26` | 6,815,744 | 38.32 | **177,857,584.9** | 0.156% | 188,509,707.8 | **94.35%** |
| T2 | SM9-IBS Sign | `GT26J` | 1,277,952 | 129.55 | **9,864,557.9** | 0.163% | 10,263,259.6 | **96.12%** |
| T2 | SM9-IBS Verify (cached $P_{\text{ver}}$) | `GT26J` | 638,976 | 489.78 | **1,304,618.9** | 0.099% | 1,331,699.4 | **97.97%** |
| T2 | SM9-IBS Verify (Full $H_1+P$) | `GT25+w22` | 638,976 | 504.85 | **1,265,676.3** | 0.093% | — *(from-ID)* | — |
| T2 | SM9-IBE KeyGen | `G2-w26+J12` | 3,620,864 | 50.08 | **72,307,880.3** | 0.245% | 77,237,448.1 | **93.62%** |
| T2 | SM9-IBE Encap (cached $Q_B$) | `GT26J` | 1,277,952 | 129.58 | **9,862,355.7** | 0.138% | 10,263,259.6 | **96.09%** |
| T2 | SM9-IBE Encap (Full $H_1+Q_B$) | `GT25+w22` | 1,277,952 | 149.10 | **8,571,216.6** | 0.216% | — *(from-ID)* | — |
| T2 | SM9-IBE Decap | `Coop3+KDF` | 638,976 | 467.79 | **1,365,951.8** | 0.071% | 1,391,568.7 | **98.16%** |
| T2 | SM9-KA KeyGen | `G2-w26+J12` | 3,620,864 | 50.00 | **72,411,904.6** | 0.148% | 77,237,448.1 | **93.75%** |
| T2 | SM9-KA MsgExch (cached $Q_B$) | `GLV-L2w5` | 1,277,952 | 90.38 | **14,139,423.9** | 0.052% | 15,001,500.2 | **94.25%** |
| T2 | SM9-KA MsgExch (Full $H_1+Q_B$) | `G1-w26` | 1,277,952 | 98.03 | **13,036,468.2** | 0.085% | — *(from-ID)* | — |
| T2 | SM9-KA SKeyGen | `GT26J` | 638,976 | 680.62 | **938,812.7** | 0.151% | 970,736.9 | **96.71%** |

---

## 5. Tier-3 Host-to-Host E2E, `GpuWorkspace` & Calibration (`v13.2`)

### 5.1 Tier-3 Host-to-Host Public API (`bench_e2e --runs 10`, 0 MiB Persistent Tables)

Raw verified records: [v13_2_bench_e2e_c550.jsonl](v13_2_bench_e2e_c550.jsonl) (**39/39 records `verified=true`, `runs=10`**).

| End-to-End Workload (Public API) | Batch $N$ | Median / p95 (ms) | $N=1$ Median (µs) | Throughput | CV (%) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| SM3 Full-Msg Padded (`1 KiB`) | `65,536 × 1 KiB` | `9.085 / 9.331` | `225.0` | **58.94 Gbps** | 0.903% |
| **SM3-HMAC Shared-Key (`1 KiB`)** | `65,536 × 1 KiB` | `9.102 / 9.131` | `234.0` | **58.99 Gbps** | 0.146% |
| **SM3-HMAC Multi-Key (`1 KiB`)** | `65,536 × 1 KiB` | `9.828 / 10.078` | `—` | **54.50 Gbps** | 0.841% |
| SM4-CTR128 Stream (`64 MiB`) | `4,194,304 blks` | `16.858 / 17.375` | `82.0` *(1 KiB)* | **31.75 Gbps** | 0.978% |
| SM4-ECB Standard (`64 MiB`) | `4,194,304 blks` | `16.835 / 16.864` | `80.0` *(1 KiB)* | **31.89 Gbps** | 0.139% |
| **SM4-GCM Single Encrypt (`64 MiB`)** | `4,194,304 blks` | `23.335 / 23.395` | `393.0` *(1 KiB)* | **23.01 Gbps** | 0.113% |
| **SM4-GCM Single Decrypt (`64 MiB`)** | `4,194,304 blks` | `23.308 / 23.420` | `383.0` *(1 KiB)* | **23.02 Gbps** | 0.181% |
| **SM4-GCM Batch Encrypt (`16 MiB`)** | `16,384 × 1 KiB` | `4.976 / 5.228` | `—` | **26.83 Gbps** | 1.635% |
| **SM4-GCM Batch Decrypt (`16 MiB`)** | `16,384 × 1 KiB` | `5.013 / 5.445` | `—` | **26.40 Gbps** | 3.442% |
| SM2 Msg Sign (raw 64B) / +DER | `4,096 × 64 B` | `2.090` / `2.352` | `1,630` / `1,627` | **1.95M / 1.74M op/s** | 0.87% / 1.20% |
| SM2 Msg Verify (raw 64B) / DER+ | `4,096 × 64 B` | `5.034` / `5.146` | `4,501` / `4,551` | **814.5K / 797.8K op/s** | 0.44% / 0.71% |
| SM9-IBS KeyGen / Sign / Verify | `1,024` | `11.75 / 62.05 / 99.24` | `5.15 / 73.2 / 109.0 ms` | **87.1K / 16.5K / 10.3K op/s** | 0.32%–0.78% |
| SM9-IBE Encap / Decap | `1,024` | `70.32 / 39.59` | `75.3 / 36.5 ms` | **14.56K / 25.90K op/s** | 0.43%–0.66% |
| SM9-KA MsgExch / SKeyGen (I/R) | `1,024` | `19.62 / 157.2 / 158.7` | `9.52 / 133.4 / 135.5 ms` | **52.2K / 6.51K / 6.45K op/s** | 0.24%–0.34% |

### 5.2 Paired `GpuWorkspace` Reuse (`bench_workspace --blocks 8`) & Calibration (`opensmx_calibrate`)

Raw records: [v13_2_workspace_c550.csv](v13_2_workspace_c550.csv) and [v13_2_calibration_c550.json](v13_2_calibration_c550.json).

| Workload | Streams | Legacy Median | `GpuWorkspace` Median | Paired Speedup (Range) | Workspace Throughput | Pool Allocs / MPK Hits |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: |
| `sm3_1kb` (`N=1,024`, 120 reps) | 1 | 35.30 ms | **26.72 ms** | **1.328×** (`1.31×–1.38×`) | 4.60M msg/s | `0` / — |
| `sm3_1kb` (`N=1,024`, 120 reps) | 4 | 160.31 ms | **28.90 ms** | **5.526×** (`5.46×–5.70×`) | **17.01M msg/s** | `0` / — |
| **`sm4_gcm_1m` (`1 MiB`, 40 reps)** | 1 | 40.77 ms | **28.79 ms** | **1.414×** (`1.40×–1.43×`) | 1,389 MiB/s | `0` / — |
| **`sm4_gcm_1m` (`1 MiB`, 40 reps)** | 4 | 59.76 ms | **30.85 ms** | **1.932×** (`1.83×–2.11×`) | **5,187 MiB/s** | `0` / — |
| `sm9_ibs_verify` (`N=64`, 10 reps) | 1 | 985.60 ms | **515.97 ms** | **1.909×** (`1.90×–1.92×`) | 1,240 op/s | `0` / `80` |
| `sm9_ibs_verify` (`N=64`, 10 reps) | 4 | 3,941.28 ms | **1,030.74 ms** | **3.824×** (`3.82×–3.83×`) | **2,484 op/s** | `0` / `320` |

Dynamic dispatcher calibration (`opensmx_calibrate --reps 7 --budget-us 1000`, `builtin_cpu_1t` vs `workspace_maca`):
- `sm3_hash` (`1 KiB`): GPU crossover at **`N=32`** (`max_batch(p95 <= 1000 µs) = 4,096`).
- `sm3_hmac` (`1 KiB`): GPU crossover at **`N=32`** (`max_batch(p95 <= 1000 µs) = 4,096`).
- `sm4_ctr` / `sm4_ecb` / **`sm4_gcm`** (`16B` blocks): GPU crossover at **`N=256`** (`max_batch(p95 <= 1000 µs) = 65,536` blocks = 1 MiB).
