# OpenSMX v13.1.1 — Huawei Ascend 910B2 (CANN 9.0.0) Adaptation & Benchmark Report

## 1. Platform Specification & Hardware Microbenchmark Ceilings

All measurements were collected on a bare-metal **Huawei Ascend 910B2** (`dav-2201` / Da Vinci v22.1) NPU under openEuler 24.03 (`aarch64`, Kunpeng-920 host CPU) using **CANN 9.0.0** (`bisheng` clang 15.0.5, `g++` 12.3.1, `-O3`).

| Hardware Parameter / Microbenchmark | Measured Value | Notes |
| --- | --- | --- |
| Compute Architecture | `dav-2201` (48 AIV + 24 AIC @ 1.80 GHz) | 192 KiB Unified Buffer (UB) per AIV core |
| Memory Hierarchy | 64 GiB HBM2e + 192 MiB Shared L2 | Zero host-side swap; L2-resident ECC/Pairing tables |
| HBM2e Device-to-Device Bandwidth | 1,322.3 GB/s | `DataCopy` streaming microbenchmark |
| HBM2e Read-Only Bandwidth | 1,752.8 GB/s | Multi-core read-only sweep |
| **Shared L2 Cache Bandwidth (192 MiB)** | **6,119.2 GB/s** | 127.5 GB/s per AIV core |
| AIV Vector `Mul` (`int32`) Throughput | 2,600.0 G ops/s | 48 AIV cores |
| AIV Vector `Muls` (`int32` × scalar) | 3,841.5 G ops/s | 48 AIV cores |
| AIC Cube INT8 Peak | 705.96 TOPS | Matrix engine |
| AIV Scalar `uint64` Multiply | 23.02 G ops/s | 48 AIV scalar pipes |
| Stream Kernel Launch Latency | 3.62 µs | Empty AIV kernel dispatch |

---

## 2. Ascend C Backend Architecture & Kernel Optimizations

OpenSMX's CANN backend (`GUOMI_ENABLE_CANN=ON`, `BackendType::Cann`) provides full parity with the CUDA backend across `opensmx_core`, `opensmx_sm4`, `opensmx_sm3`, `opensmx_sm2`, `opensmx_sm9`, `GpuWorkspace`, `DynamicDispatcher`, and the C99 ABI (`libopensmx_c.so`):

1. **SM4 (`src/backends/cann/sm4/`)**: 48-core AIV `T4-Gather` vectorized cipher using 4×256-entry precomputed $L_1 \circ S$ tables resident in UB (`Gather` + `Xor` across 256-bit SIMD lanes) for CTR128/CTR32 streaming and ECB.
2. **SM3 (`src/backends/cann/sm3/`)**: Vectorized multi-way SoA compression across 48 AIV cores (64B-block batch, multi-block SoA, and variable-length padded full-message batching).
3. **Shared 512-Lane Prime Field Engine (`src/backends/cann/common/fp256_vec.h`)**:
   - Radix-$2^{13}$ representation (20 non-negative limbs, $R = 2^{260}$) with $V = 512$ parallel field lanes per AIV core (24,576 lanes per wave across 48 cores) backed by a per-core L2-resident vector register file.
   - **Zero-Serial-Loop Parallel Carry/Reduction**: Eliminates 19-step serial carry chains (`PIPE_V` drain stalls dropped from 114–150 barriers down to 11–15 barriers per `Fp` add/sub/dbl/half) via biased parallel carry splits proven closed over $[0, 8252]$ (SM9) and $[15, 8207]$ (SM2).
   - **Zero-`DataCopy` Ping-Pong CIOS (`sm9_mul`) & Dedicated SOS Symmetric Squaring (`sm9_sqr`, `sm2_sqr`)**: Halves squaring `Mul` count (400 → 210) using the free `B` UB buffer and removes 760 KB/call UB shift copies.
4. **SM2 (`src/backends/cann/sm2/`)**: 32 MiB L2-resident $w=16$ signed XYZZ fixed-base table (built on-device in 127.2 ms), $w=4$ signed Jacobian unknown-base PMul, and zero-inversion batch verification with $p - n$ forgery guard and strict DER-to-bitmap parsing.
5. **SM9 (`src/backends/cann/sm9/`)**:
   - L2-resident tables: $G_1$ $w=16$ (32.00 MiB), $G_2$ 4D-GLS CVP $w=16$ (16.52 MiB), $G_T$ 4D-GLS CVP $w=16$ (49.55 MiB) — total 98.07 MiB fits inside the 192 MiB L2 cache.
   - **2-Mul Complex $\mathbb{F}_{p^2}$ Squaring** ($(a+b)(a-2b)+ab, 2ab$ for $u^2=-2$, cutting $\mathbb{F}_{p^2}$ squaring muls by 33%), fused linear field ops (`sm9_sub2`, `sm9_sub_dbl`, `sm9_neg_dbl`, `sm9_3a_sub_2b`, `sm9_3a_add_2b`), and **Karabina Compressed Cyclotomic Squaring** (12 $\mathbb{F}_p$ muls/step vs. 27) in Scott's final exponentiation (`v_fp12_exp_t_cyc`), with exact `g1 == 0` fallback and zero-conversion Mont-$2^{260}$ batched inversion.
   - Full GB/T 38635.2-2020 wire-format production APIs (IBS, IBE-KEM, KA) with per-workspace 128 KiB MPK cache slabs, order-13 twist subgroup rejection ($T_{13}$), and $t_1 \equiv 0 \pmod N$ guard.

---

## 3. Compliance & Engineering Verification Summary

All 6 CTest targets pass 100% on Ascend 910B2:

| Test Suite | Result | Details |
| --- | --- | --- |
| `cpu_smoke` | **PASS** | 5/5 registry, SM3/SM4/SM2 CPU reference & strict DER checks |
| `compliance_all` (`test_all`) | **PASS** | **33 PASS, 0 SKIP, 0 FAIL** (all 37 internal GM/T 0002/0003/0004/0044 checks, full 384B $e(P_1,P_2)$ & $g$, bilinearity, $T_{13}$ G2 subgroup rejection, $t_1=0$ rejection) |
| `v13_engineering` | **PASS** | 8/8 suites: `GpuWorkspace` lifecycle/reuse, `DynamicDispatcher` P95/CSV/JSON, SM3/SM4/SM2/SM9 workspace & async, SM2 DER-to-bitmap, SM9 MPK cache hits/misses, 4-thread multi-stream concurrency, C99 ABI |
| `v13_stability_soak` | **PASS** | 4 concurrent streams × SM3+SM4+SM2+SM9 verified every cycle; 0 steady-state pool allocs, 0 HBM leak |
| `baseline_comparator_controls` | **PASS** | Scope-safe comparator negative controls |
| `integration_demo` (`demo_guomi`) | **PASS** | End-to-end SM3, SM4-CTR128, SM2+DER, SM9 IBS/IBE-KEM/KA integration |

---

## 4. Tier-1 & Tier-2 Device-Resident Benchmark Results (`bench_all --runs 10`)

Raw verified records: [v13_1_bench_all_ascend910b2.jsonl](v13_1_bench_all_ascend910b2.jsonl) (24/24 records `verified=true`).

### 4.1 Symmetric & Hash Families (SM4 & SM3)

| Family | Operation | Payload / Batch | Mean (ms) | Median (ms) | p95 (ms) | Throughput | CV (%) | Verification |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| SM4 | SM4-CTR (T4-Gather) | 256 MiB (16.78M blks) | 12.107 | 12.106 | 12.110 | **177.38 Gbps** (22.17 GB/s) | 0.014% | CPU ref sampled PASS |
| SM4 | SM4-ECB (T4-Gather) | 256 MiB (16.78M blks) | 12.459 | 12.458 | 12.461 | **172.37 Gbps** (21.55 GB/s) | 0.010% | CPU ref sampled PASS |
| SM3 | SM3 Multi-Block SoA | 384 MiB (6.29M blks) | 15.827 | 15.827 | 15.828 | **203.52 Gbps** (397.51 MH/s) | 0.003% | CPU ref sampled PASS |
| SM3 | SM3 64B-Block Batch | 64 MiB (1.05M blks) | 2.930 | 2.929 | 2.943 | **183.23 Gbps** (357.87 MH/s) | 0.156% | CPU ref sampled PASS |
| SM3 | SM3 Full-Msg Padded (1 KiB) | 128 MiB (131,072 msgs) | 6.610 | 6.608 | 6.618 | **162.45 Gbps** (19.83 MH/s) | 0.070% | CPU ref sampled PASS |

### 4.2 SM2 Elliptic Curve Operations (32.00 MiB $w=16$ L2 Table, Precomp = 127.24 ms)

| Operation | Batch $N$ | Mean (ms) | Median (ms) | p95 (ms) | Throughput (op/s) | CV (%) | Post-Bench Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SM2 Sign | 393,216 | 112.81 | 112.80 | 112.86 | **3,485,594.8** | 0.025% | 49,152/49,152 verify + tamper |
| SM2 Fixed PMul ($[k]G$) | 393,216 | 112.20 | 112.20 | 112.21 | **3,504,552.1** | 0.005% | 32/32 direct NPU ref |
| SM2 Unknown PMul ($[k]P$) | 49,152 | 157.21 | 157.21 | 157.23 | **312,650.6** | 0.006% | 32/32 direct NPU ref |
| SM2 Verify (Zero-Inv) | 49,152 | 183.69 | 183.68 | 183.75 | **267,585.5** | 0.014% | 49,152/49,152 valid + tamper |

### 4.3 SM9 Tier-1 Core & Tier-2 Schemes ($V=512$ L2-Resident: $G_1$=32.0 MiB, $G_2$=16.5 MiB, $G_T$=49.5 MiB)

Precomputation times: $G_1$ $w=16$ = 117.3 ms, $G_2$ GLS-$w16$ = 124.6 ms, $G_T$ GLS-$w16$ = 225.2 ms.

| Tier | Operation | Batch $N$ | Mean (ms) | Median (ms) | p95 (ms) | Throughput (op/s) | CV (%) | Verification |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| T1 | Optimal Ate Pairing | 24,576 | 413.88 | 413.92 | 414.01 | **59,379.6** | 0.026% | 32/32 NPU scalar ref |
| T1 | $G_1$ Fixed PM ($P_1$) | 98,304 | 30.07 | 30.07 | 30.08 | **3,268,667.1** | 0.008% | 32/32 NPU scalar ref |
| T1 | $G_1$ PM (GLV) | 49,152 | 155.49 | 155.49 | 155.50 | **316,114.6** | 0.004% | 32/32 NPU scalar ref |
| T1 | $G_2$ Fixed PM ($P_2$) | 98,304 | 82.35 | 82.34 | 82.37 | **1,193,777.0** | 0.015% | 32/32 NPU scalar ref |
| T1 | $G_2$ PM (GLS) | 49,152 | 346.96 | 346.96 | 346.99 | **141,664.7** | 0.006% | 32/32 NPU scalar ref |
| T1 | $G_T$ Fixed Exp ($g^k$) | 98,304 | 261.26 | 261.26 | 261.29 | **376,269.5** | 0.005% | 32/32 NPU scalar ref |
| T1 | $G_T$ Exp (GLS) | 24,576 | 390.05 | 390.06 | 390.09 | **63,006.6** | 0.006% | 32/32 NPU scalar ref |
| T2 | SM9-IBS KeyGen | 49,152 | 25.38 | 25.38 | 25.38 | **1,936,818.1** | 0.004% | 32/32 NPU scalar ref |
| T2 | SM9-IBS Sign | 49,152 | 312.88 | 312.88 | 312.91 | **157,094.2** | 0.006% | 24,576/24,576 IBS verify |
| T2 | SM9-IBS Verify (cached $P$) | 24,576 | 528.18 | 528.18 | 528.35 | **46,529.5** | 0.027% | 24,576/24,576 valid |
| T2 | SM9-IBS Verify (Full $H_1+P$) | 24,576 | 569.93 | 569.93 | 570.16 | **43,120.7** | 0.022% | 24,576/24,576 valid |
| T2 | SM9-IBE KeyGen | 49,152 | 51.65 | 51.64 | 51.67 | **951,708.1** | 0.015% | 32/32 NPU scalar ref |
| T2 | SM9-IBE Encap (cached $Q_B$) | 24,576 | 156.67 | 156.67 | 156.69 | **156,860.0** | 0.008% | 24,576/24,576 bilateral |
| T2 | SM9-IBE Encap (Full $H_1+Q_B$) | 24,576 | 172.82 | 172.82 | 172.85 | **142,204.9** | 0.010% | 24,576/24,576 bilateral |
| T2 | SM9-IBE Decap | 24,576 | 427.10 | 427.09 | 427.15 | **57,542.1** | 0.008% | 24,576/24,576 bilateral |

---

## 5. Tier-3 Host-to-Host End-to-End, Workspace & Calibration Results

Raw verified records: [v13_1_bench_e2e_ascend910b2.jsonl](v13_1_bench_e2e_ascend910b2.jsonl) (30/30 records `verified=true`), [v13_1_workspace_ascend910b2.csv](v13_1_workspace_ascend910b2.csv), [v13_1_calibration_ascend910b2.json](v13_1_calibration_ascend910b2.json).

### 5.1 Tier-3 Batch End-to-End Public APIs (Includes H2D/D2H, OS CSPRNG, Wire Codec)

| Operation | Batch $N$ | Mean (ms) | p95 (ms) | Throughput | CV (%) | Verification |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SM3 Full-Msg Padded E2E (1 KiB, 64 MiB) | 65,536 | 9.50 | 9.68 | **56.49 Gbps** (6.90M op/s) | 1.05% | 65,536/65,536 CPU ref |
| SM4-CTR128 E2E (64 MiB) | 4,194,304 | 12.55 | 12.75 | **42.80 Gbps** | 0.87% | 64/64 CPU ref + roundtrip |
| SM4-ECB E2E (64 MiB) | 4,194,304 | 15.35 | 16.29 | **34.99 Gbps** | 3.09% | 64/64 CPU ref + roundtrip |
| SM2 Msg Sign E2E (raw 64B) | 4,096 | 14.47 | 14.60 | **283,061.4 op/s** (3.53 µs/item) | 0.67% | 4,096/4,096 verify + tamper |
| SM2 Msg Sign+DER E2E | 4,096 | 14.52 | 14.80 | **282,116.2 op/s** (3.55 µs/item) | 0.80% | 4,096/4,096 verify + DER rt |
| SM2 Msg Verify E2E (raw 64B) | 4,096 | 96.16 | 97.12 | **42,595.3 op/s** (23.48 µs/item) | 0.40% | 4,096/4,096 valid + tamper |
| SM2 Msg DER+Verify E2E | 4,096 | 96.74 | 98.06 | **42,341.6 op/s** (23.62 µs/item) | 0.77% | 4,096/4,096 valid + tamper |
| SM9-IBS KeyGen E2E (0 MB tbl) | 1,024 | 89.93 | 90.37 | **11,387.0 op/s** | 0.37% | 1,024/1,024 IBS verify |
| SM9-IBS Sign E2E (0 MB tbl) | 1,024 | 286.63 | 288.05 | **3,572.6 op/s** | 0.31% | 1,024/1,024 IBS verify |
| SM9-IBS Verify E2E (0 MB tbl) | 1,024 | 1,233.72 | 1,241.40 | **830.0 op/s** | 0.39% | 1,024/1,024 valid + tamper |
| SM9-IBE KEM Encap E2E (0 MB tbl) | 1,024 | 389.67 | 392.02 | **2,627.9 op/s** | 0.29% | 1,024/1,024 bilateral |
| SM9-IBE KEM Decap E2E (0 MB tbl) | 1,024 | 1,003.88 | 1,009.80 | **1,020.0 op/s** | 0.42% | 1,024/1,024 bilateral |
| SM9-KA MsgExch E2E (0 MB tbl) | 1,024 | 160.20 | 160.69 | **6,392.0 op/s** | 0.28% | 1,024/1,024 bilateral |
| SM9-KA SKeyGen Init/Resp E2E | 1,024 | 1,752.9 / 1,750.2 | 1,767.1 / 1,763.4 | **584.2 / 585.1 op/s** | 0.48% / 0.42% | 1,024/1,024 bilateral |

### 5.2 Paired `GpuWorkspace` vs. Legacy Synchronous API (`bench_workspace`) & Calibration Crossovers

- **SM3 1 KiB (`N=1024`, 1-stream)**: Legacy 4,186.0 µs/batch → `GpuWorkspace` **2,529.9 µs/batch** (**1.655×**, 0 steady-state allocs).
- **SM3 1 KiB (`N=1024`, 4-stream)**: Legacy 755,272 op/s → `GpuWorkspace` **1,529,195 op/s** (**2.075×**, 0 steady-state allocs).
- **SM9-IBS Verify (`N=64`, 1-stream / 4-stream)**: `GpuWorkspace` **1.057× / 1.055×** with 0 steady-state allocs and 30 / 120 MPK cache hits.
- **Per-Machine `DynamicDispatcher` Crossovers (Kunpeng-920 1T CPU vs. Ascend 910B2)**:
  - `sm3_hash` (1 KiB): crossover at **$N = 32$** (`max_batch` within 1 ms p95 = 512).
  - `sm4_ctr` / `sm4_ecb` (16B blocks): crossover at **$N = 4,096$ blocks (64 KiB)** (`max_batch` within 1 ms p95 = 16,384 blocks = 256 KiB).
