# OpenSMX v13.2.0 — Huawei Ascend 910B2 (CANN 9.0.0) Optimization & Empirical Roofline Report

## 1. Platform Specification & Standalone Silicon Microbenchmark Ceilings

All measurements were collected on a bare-metal **Huawei Ascend 910B2** (`dav-2201` / Da Vinci v22.1) NPU under openEuler 24.03 (`aarch64`, Kunpeng-920 host CPU) using **CANN 9.0.0** (`bisheng` clang 15.0.5, `g++` 12.3.1, `-O3`).

### 1.1 Hardware Architectural Baselines

| Hardware Parameter / Microbenchmark | Measured Value | Notes |
| --- | --- | --- |
| Compute Architecture | `dav-2201` (48 AIV + 24 AIC @ 1.80 GHz) | 192 KiB Unified Buffer (UB) per AIV core; **48 AIV vector cores only (0% AIC matrix core usage)** |
| Memory Hierarchy | 64 GiB HBM2e + 192 MiB Shared L2 | L2-resident ECC/Pairing precomputation tables |
| HBM2e Device-to-Device Bandwidth | 1,322.3 GB/s | `DataCopy` streaming microbenchmark |
| HBM2e Read-Only Bandwidth | 1,752.8 GB/s | Multi-core read-only sweep |
| **Shared L2 Cache Bandwidth (192 MiB)** | **6,119.2 GB/s** | 127.5 GB/s per AIV core |
| AIV Vector `Mul` (`int32`) Throughput | 2,600.0 G ops/s | 48 AIV cores |
| Stream Kernel Launch Latency | 3.62 µs | Empty AIV kernel dispatch |

### 1.2 Standalone 48-AIV Cryptographic Silicon Ceilings (Roofline Inputs)

Every Upper Bound (UB) in Section 4 is computed strictly from isolated standalone microbenchmarks measured directly on Ascend 910B2 silicon (48 AIV cores, zero synthetic scaling factors):

- **SM4 Pure Compute & Mandatory Stage Floors (256 MiB, 48 AIV cores)**:
  - Pure 32-round `T4-Gather` (`TILE_BLKS=5632`, 0 HBM): `10.364 ms` (`207.20 Gbps`), plus mandatory 0-round `PIPE_V` formatting (`0.2988 ms` CTR / `0.3451 ms` ECB) and 512 MiB HBM floor (`0.4060 ms`) → `UB(SM4-CTR) = 194.01 Gbps`, `UB(SM4-ECB) = 193.20 Gbps`.
- **SM3 & SM3-HMAC (`v13.2` additions, 0-HBM `PIPE_V` Ceilings, 48 AIV cores)**:
  - Pure 64-round L2-W ring (`L=3072`, 0 HBM): **`290.83 Gbps`** (`1.8460 ms` / 64 MiB).
  - 64B-block 0-round `PIPE_V` + 2D MTE3 store (`0.2109 ms` / 64 MiB) → `UB(SM3 64B) = 261.01 Gbps`.
  - 1 KiB Full-Msg 0-round `PIPE_V` padding/transpose (`0.2068 ms` / 128 MiB):
    - `UB(SM3 Full-Msg 1K, 17 comp)` = **`260.01 Gbps`**
    - `UB(SM3-HMAC Shared-Key 1K, 18 comp)` = **`246.26 Gbps`**
    - `UB(SM3-HMAC Multi-Key 1K, 20 comp)` = **`222.69 Gbps`**
- **SM2 & SM9 `Fp256Engine v2` Isolated Primitives**: Unchanged from `v13.1` (`24,576`-lane wave across 48 AIVs; 32 MiB SM2 $w=16$ L2 table; 98.07 MiB SM9 $G_1/G_2/G_T$ L2 tables; 6-level tree batch inversion + 8-lane Binary EGCD).

---

## 2. `v13.2` Ascend C Backend Additions & Optimizations

Building on the `v13.1` CANN backend (`GUOMI_ENABLE_CANN=ON`, `BackendType::Cann`, isolated on the `CANN` branch), `v13.2.0` adds full **GB/T 36624 / RFC 8998 SM4-GCM AEAD** and **GB/T 33560-2026 SM3-HMAC** parity across C++17 sync/async APIs, `GpuWorkspace`, `DynamicDispatcher`, and the 69-symbol C99 ABI (`libopensmx_c.so.13.2.0`):

1. **SM3-HMAC Shared-Key & Multi-Key (`sm3_cann_kernels.asc.cpp`)**: Vectorized `L=3072` L2-W ring kernels (`k_sm3_hmac_shared_uniform_cann`, `k_sm3_hmac_multikey_uniform_cann`) achieving **`240.27 Gbps`** (`97.57%` UB) and **`215.98 Gbps`** (`96.99%` UB). Variable-length multi-core kernel (`k_sm3_hmac_var_cann`) pairs outputs in 2-message (64-byte cacheline) units to prevent non-coherent Da Vinci scalar L1D false sharing across AIV cores.
2. **SM4-GCM Single-Stream AEAD (`sm4_cann_kernels.asc.cpp`, `sm4_cann_api.cpp`)**: Combines 48-AIV `T4-Gather` CTR (`188.91 Gbps`, `11.37 ms` / 256 MiB) with a 48-AIV vectorized 64-bit GF($2^{128}$) GHASH kernel (`k_sm4_ghash_vec_cann`, `5.75 ms` / 256 MiB) writing 32B-aligned MTE3 DMA per-core partials (zero inter-core scalar L1D cacheline conflicts), achieving **`125.45 Gbps`** (CV `0.035%`) with full arbitrary IV/AAD/tag length and atomic RUP-safe decryption.
3. **SM4-GCM Batch Multi-Key (`sm4_cann_kernels.asc.cpp`)**: Upgraded `k_sm4_gcm_batch_uniform_cann` from scalar GM loops (`13.06 Gbps`) to **1-instruction 2D strided 32B MTE2/MTE3 `DataCopy` DMA** (`177 KiB` UB < `192 KiB`, 256-lane `UB-RK32` + vectorized Shoup4 Gather, MTE3 DMA tag store, exact 6-wave `73,728 × 1024B = 72 MiB` grid) and 64-msg cacheline-aligned chunking in `k_sm4_gcm_batch_var_cann`, delivering **`32.41 Gbps`** (**`2.48×` speedup**, CV `0.028%`) with RUP-safe batch decryption.

---

## 3. Compliance & Engineering Verification Summary

All **6/6 CTest** targets pass 100% on Ascend 910B2:

| Test Suite | Platform | Result | Details |
| --- | --- | :---: | --- |
| `cpu_smoke` | Ascend 910B2 & CPU-only | **PASS** | Registry, SM3/SM3-HMAC/SM4/SM4-GCM/SM2 CPU reference & strict DER checks |
| `compliance_all` (`test_all`) | Ascend 910B2 | **PASS** | **All internal GM/T 0002/0003/0004/0044 + GB/T 33560 SM3-HMAC + GB/T 36624 / RFC 8998 SM4-GCM checks PASS (0 FAIL)** |
| `v13_engineering` | Ascend 910B2 & CPU-only | **PASS** | `GpuWorkspace` reuse + SM4-GCM key-switch cache controls, `DynamicDispatcher` P95/CSV/JSON, SM3-HMAC/SM4-GCM/SM2/SM9 async, 4-thread concurrency, 69-sym C99 ABI |
| `v13_stability_soak` | Ascend 910B2 | **PASS** | 4 concurrent streams × SM3+SM3-HMAC+SM4-CTR/GCM+SM2+SM9 verified every cycle; 0 steady-state pool allocs, 0 HBM leak |
| `baseline_comparator_controls` | Ascend 910B2 & CPU-only | **PASS** | 41/41 comparator integrity negative controls |
| `integration_demo` (`demo_guomi`) | Ascend 910B2 | **PASS** | End-to-end SM3, SM3-HMAC, SM4-CTR128/GCM, SM2+DER, SM9 IBS/IBE-KEM/KA integration |

---

## 4. Tier-1 & Tier-2 Device-Resident Benchmarks & 48-AIV Roofline (`bench_all --runs 10`)

Raw verified records: [v13_2_bench_all_ascend910b2.jsonl](v13_2_bench_all_ascend910b2.jsonl) (**28/28 records `verified=true`, `runs=10`**).

### 4.1 Family & 26-Operator Measured-UB Composite Roofline Summary

| Algorithm Family | Operators | Avg % of 48-AIV UB | Min / Max % of UB | Strict $\le 100\%$ Check |
| --- | ---: | ---: | ---: | --- |
| **SM4 (CTR / ECB)** | 2 | **96.62%** | 95.87% / 97.37% | PASS |
| **SM3 & SM3-HMAC (`v13.2`)** | 5 | **96.77%** | 94.78% / 97.57% | PASS |
| **SM2** | 4 | **93.12%** | 88.17% / 97.66% | PASS |
| **SM9 Core (Tier-1)** | 7 | **95.91%** | 90.43% / 97.81% | PASS |
| **SM9 Schemes (Tier-2)** | 8 | **95.59%** | 90.20% / 97.40% | PASS |
| **24-Op `v13.1`-Compat Mean** | **24** | **95.46%** | **88.17% / 97.81%** | **24/24 PASS** |
| **26-Op Measured-UB Composite (+2 SM3-HMAC)** | **26** | **95.60%** | **88.17% / 97.81%** | **26/26 PASS** |

*(The 2 new SM4-GCM AEAD operators — Single-Stream `125.45 Gbps` and Batch Multi-Key `32.41 Gbps` [`2.48×` DMA speedup] — are reported as verified absolute throughput alongside the 26 standalone-UB operators above.)*

### 4.2 Symmetric, Hash, MAC & AEAD Families (SM4, SM4-GCM, SM3, SM3-HMAC)

| Tier | Family | Operation | Payload / Batch | Mean (ms) | p95 (ms) | Throughput | CV (%) | 48-AIV UB | % of UB |
| :---: | :--- | :--- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | SM4 | SM4-CTR (T4-Gather) | 256 MiB (16.78M blks) | 11.368 | 11.373 | **188.91 Gbps** | 0.044% | 194.01 Gbps | **97.37%** |
| T1 | SM4 | SM4-ECB (T4-Gather) | 256 MiB (16.78M blks) | 11.594 | 11.601 | **185.22 Gbps** | 0.044% | 193.20 Gbps | **95.87%** |
| T2 | SM4 | **SM4-GCM Single-Stream (AEAD)** | 256 MiB random | 17.119 | 17.128 | **125.45 Gbps** | 0.035% | — *(CTR 97.4% + VecGHASH)* | — |
| T2 | SM4 | **SM4-GCM Batch (1024B)** | 72 MiB (73,728 msgs) | 18.635 | 18.641 | **32.41 Gbps** | 0.028% | — *(2.48× vs scalar port)* | — |
| T1 | SM3 | SM3 64B-Block Batch | 64 MiB (1.05M blks) | 2.170 | 2.189 | **247.39 Gbps** | 0.460% | 261.01 Gbps | **94.78%** |
| T1 | SM3 | SM3 Multi-Block SoA | 396 MiB (6.49M blks) | 11.780 | 11.783 | **282.00 Gbps** | 0.042% | 290.83 Gbps | **96.96%** |
| T2 | SM3 | SM3 Full-Msg Padded (1024B) | 128 MiB (131,072 msgs) | 4.234 | 4.275 | **253.61 Gbps** | 0.531% | 260.01 Gbps | **97.54%** |
| T2 | SM3 | **SM3-HMAC Shared-Key (1024B)** | 128 MiB (131,072 msgs) | 4.469 | 4.484 | **240.27 Gbps** | 0.246% | 246.26 Gbps | **97.57%** |
| T2 | SM3 | **SM3-HMAC Multi-Key (1024B)** | 128 MiB (131,072 msgs) | 4.971 | 4.982 | **215.98 Gbps** | 0.129% | 222.69 Gbps | **96.99%** |

### 4.3 SM2 Elliptic Curve Operations (32.00 MiB $w=16$ L2 Table, Precomp = 118.68 ms)

| Operation | Batch $N$ | Mean (ms) | Throughput (op/s) | CV (%) | 48-AIV UB (op/s) | % of UB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SM2 Sign | 393,216 | 41.874 | **9,390,549.0** | 0.047% | 10,388,503.7 | **90.39%** |
| SM2 Fixed PMul ($[k]G$) | 393,216 | 42.457 | **9,261,502.5** | 0.053% | 10,503,955.7 | **88.17%** |
| SM2 Unknown PMul ($[k]P$) | 49,152 | 82.045 | **599,086.8** | 0.026% | 613,464.5 | **97.66%** |
| SM2 Verify (Zero-Inv) | 49,152 | 87.929 | **558,997.0** | 0.009% | 580,625.9 | **96.27%** |

### 4.4 SM9 Tier-1 Core & Tier-2 Schemes ($V=512$ L2-Resident: $G_1$=32.0 MiB, $G_2$=16.5 MiB, $G_T$=49.5 MiB)

| Tier | Operation | Batch $N$ | Mean (ms) | Throughput (op/s) | CV (%) | 48-AIV UB (op/s) | % of UB |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | Optimal Ate Pairing | 24,576 | 289.23 | **84,970.4** | 0.016% | 87,651.4 | **96.94%** |
| T1 | $G_1$ Fixed PM ($P_1$) | 98,304 | 13.43 | **7,322,124.3** | 0.019% | 8,096,613.8 | **90.43%** |
| T1 | $G_1$ PM (GLV) | 49,152 | 69.61 | **706,098.0** | 0.041% | 732,670.4 | **96.37%** |
| T1 | $G_2$ Fixed PM ($P_2$) | 98,304 | 41.05 | **2,394,775.2** | 0.009% | 2,448,326.5 | **97.81%** |
| T1 | $G_2$ PM (GLS) | 49,152 | 149.43 | **328,934.7** | 0.036% | 336,821.4 | **97.66%** |
| T1 | $G_T$ Fixed Exp ($g^k$) | 98,304 | 85.92 | **1,144,178.9** | 0.018% | 1,205,380.5 | **94.92%** |
| T1 | $G_T$ Exp (GLS) | 24,576 | 128.22 | **191,666.6** | 0.060% | 197,170.4 | **97.21%** |
| T2 | SM9-IBS KeyGen | 49,152 | 7.63 | **6,444,429.6** | 0.074% | 7,144,678.3 | **90.20%** |
| T2 | SM9-IBS Sign | 49,152 | 113.98 | **431,229.2** | 0.014% | 447,765.5 | **96.31%** |
| T2 | SM9-IBS Verify (cached $P$) | 24,576 | 313.49 | **78,396.2** | 0.028% | 81,131.6 | **96.63%** |
| T2 | SM9-IBS Verify (Full $H_1+P$) | 24,576 | 325.19 | **75,574.7** | 0.040% | 78,311.5 | **96.51%** |
| T2 | SM9-IBE KeyGen | 49,152 | 21.44 | **2,292,271.9** | 0.017% | 2,353,505.2 | **97.40%** |
| T2 | SM9-IBE Encap (cached $Q_B$) | 24,576 | 56.93 | **431,713.8** | 0.037% | 451,126.9 | **95.70%** |
| T2 | SM9-IBE Encap (Full $H_1+Q_B$) | 24,576 | 61.05 | **402,537.0** | 0.021% | 423,909.5 | **94.96%** |
| T2 | SM9-IBE Decap | 24,576 | 289.61 | **84,860.0** | 0.026% | 87,481.3 | **97.00%** |

---

## 5. Tier-3 Host-to-Host End-to-End, `GpuWorkspace` & Calibration (`v13.2`)

Raw verified records: [v13_2_bench_e2e_ascend910b2.jsonl](v13_2_bench_e2e_ascend910b2.jsonl) (**39/39 records `verified=true`, `runs=10`**), [v13_2_workspace_ascend910b2.csv](v13_2_workspace_ascend910b2.csv), [v13_2_calibration_ascend910b2.json](v13_2_calibration_ascend910b2.json).

### 5.1 Tier-3 Batch End-to-End Public APIs (Includes H2D/D2H, OS CSPRNG, Wire Codec)

| Operation | Batch $N$ | Median / p95 (ms) | Throughput | CV (%) |
| --- | ---: | ---: | ---: | ---: |
| SM3 Full-Msg Padded E2E (1 KiB, 64 MiB) | 65,536 | `7.61 / 8.61` | **69.23 Gbps** | 4.38% |
| **SM3-HMAC Shared-Key E2E (1 KiB, 64 MiB)** | 65,536 | `7.81 / 8.19` | **68.27 Gbps** | 1.71% |
| **SM3-HMAC Multi-Key E2E (1 KiB, 64 MiB)** | 65,536 | `11.22 / 14.32` | **46.37 Gbps** | 8.73% |
| SM4-CTR128 E2E (64 MiB) | 4,194,304 | `14.19 / 17.17` | **37.35 Gbps** | 9.20% |
| SM4-ECB E2E (64 MiB) | 4,194,304 | `13.69 / 14.35` | **39.40 Gbps** | 5.00% |
| **SM4-GCM Single Encrypt E2E (64 MiB)** | 4,194,304 | `16.21 / 19.16` | **32.55 Gbps** | 5.69% |
| **SM4-GCM Single Decrypt E2E (64 MiB)** | 4,194,304 | `16.12 / 16.25` | **33.28 Gbps** | 0.36% |
| **SM4-GCM Batch Encrypt E2E (16 MiB)** | 16,384 | `10.63 / 11.02` | **12.53 Gbps** | 1.98% |
| **SM4-GCM Batch Decrypt E2E (16 MiB)** | 16,384 | `11.06 / 14.07` | **11.82 Gbps** | 8.39% |
| SM2 Msg Sign (raw 64B) / +DER | 4,096 | `9.01` / `9.30` | **454.4K / 433.8K op/s** | 0.26% / 6.16% |
| SM2 Msg Verify (raw 64B) / DER+ | 4,096 | `47.23` / `47.48` | **86.5K / 85.6K op/s** | 0.62% / 1.40% |
| SM9-IBS KeyGen / Sign / Verify | 1,024 | `64.44 / 265.9 / 1,194` | **15.86K / 3,852 / 859.4 op/s** | 0.45%–1.19% |
| SM9-IBE Encap / Decap | 1,024 | `294.0 / 992.1` | **3,480 / 1,033 op/s** | 0.39%–0.50% |
| SM9-KA MsgExch / SKeyGen (I/R) | 1,024 | `125.3 / 1,733 / 1,735` | **8,164 / 591.8 / 591.7 op/s** | 0.23%–0.55% |

### 5.2 Paired `GpuWorkspace` Reuse (`bench_workspace --blocks 8`) & Calibration (`opensmx_calibrate`)

| Workload | Streams | Legacy Median | `GpuWorkspace` Median | Paired Speedup (Range) | Pool Allocs / MPK Hits |
| :--- | :---: | ---: | ---: | :---: | :---: |
| `sm3_1kb` (`N=1,024`, 120 reps) | 1 | 2,615.3 µs/batch | **1,791.3 µs/batch** | **1.460×** (`1.42×–1.53×`) | `0` / — |
| `sm3_1kb` (`N=1,024`, 120 reps) | 4 | 1,153,269 op/s | **1,565,736 op/s** | **1.369×** (`1.26×–1.46×`) | `0` / — |
| **`sm4_gcm_1m` (`1 MiB`, 40 reps)** | 1 | 3,215.5 µs/batch | **1,888.5 µs/batch** | **1.700×** (`1.44×–1.86×`) | `0` / — |
| **`sm4_gcm_1m` (`1 MiB`, 40 reps)** | 4 | 1,048 op/s | **1,694 op/s** | **1.610×** (`1.53×–1.71×`) | `0` / — |
| `sm9_ibs_verify` (`N=64`, 10 reps) | 1 | 1,168.2 ms/batch | **1,136.6 ms/batch** | **1.028×** (`1.02×–1.04×`) | `0` / `80` |
| `sm9_ibs_verify` (`N=64`, 10 reps) | 4 | 219 op/s | **225 op/s** | **1.030×** (`1.03×–1.03×`) | `0` / `320` |

Per-machine `DynamicDispatcher` crossovers (Kunpeng-920 1T CPU vs. Ascend 910B2):
- `sm3_hash` / **`sm3_hmac`** (`1 KiB`): crossover at **`N=32`**.
- `sm4_ctr` / `sm4_ecb` (`16B` blocks): crossover at **`N=1,024`** blocks (`max_batch(p95 <= 1000 µs) = 65,536`).
- **`sm4_gcm`** (`16B` blocks): crossover at **`N=256`** blocks (`max_batch(p95 <= 1000 µs) = 4,096`).
