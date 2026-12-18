# OpenSMX v13.1.1 — Huawei Ascend 910B2 (CANN 9.0.0) Optimization & Empirical Roofline Report

## 1. Platform Specification & Standalone Silicon Microbenchmark Ceilings

All measurements were collected on a bare-metal **Huawei Ascend 910B2** (`dav-2201` / Da Vinci v22.1) NPU under openEuler 24.03 (`aarch64`, Kunpeng-920 host CPU) using **CANN 9.0.0** (`bisheng` clang 15.0.5, `g++` 12.3.1, `-O3`).

### 1.1 Hardware Architectural Baselines

| Hardware Parameter / Microbenchmark | Measured Value | Notes |
| --- | --- | --- |
| Compute Architecture | `dav-2201` (48 AIV + 24 AIC @ 1.80 GHz) | 192 KiB Unified Buffer (UB) per AIV core |
| Memory Hierarchy | 64 GiB HBM2e + 192 MiB Shared L2 | L2-resident ECC/Pairing precomputation tables |
| HBM2e Device-to-Device Bandwidth | 1,322.3 GB/s | `DataCopy` streaming microbenchmark |
| HBM2e Read-Only Bandwidth | 1,752.8 GB/s | Multi-core read-only sweep |
| **Shared L2 Cache Bandwidth (192 MiB)** | **6,119.2 GB/s** | 127.5 GB/s per AIV core |
| AIV Vector `Mul` (`int32`) Throughput | 2,600.0 G ops/s | 48 AIV cores |
| AIV Vector `Muls` (`int32` × scalar) | 3,841.5 G ops/s | 48 AIV cores |
| AIV Scalar `uint64` Multiply | 23.02 G ops/s | 48 AIV scalar pipes |
| Stream Kernel Launch Latency | 3.62 µs | Empty AIV kernel dispatch |

### 1.2 Standalone Cryptographic Silicon Ceilings (Roofline Inputs)

Every Upper Bound (UB) in Section 4 is computed strictly from isolated standalone microbenchmarks measured directly on the same Ascend 910B2 silicon (48 AIV cores, zero synthetic fudge factors):

- **SM4 Pure Compute & Mandatory Stage Floors (256 MiB, 48 AIV cores)**:
  - Pure 32-round `T4-Gather` (`TILE_BLKS=5632`, 0 HBM): `10.364 ms` (`207.20 Gbps`).
  - Mandatory 0-round `PIPE_V` formatting (0 HBM): CTR `0.2988 ms` (counter gen + bswap + interleave + XOR); ECB `0.3451 ms` (`GatherMask` de-interleave + `Gather` interleave).
  - Full-UB `TILE_BLKS=5632` (178/192 KiB UB) HBM floor (512 MiB @ 1,322.3 GB/s): `0.4060 ms` → `UB(SM4-CTR) = 194.01 Gbps`, `UB(SM4-ECB) = 193.20 Gbps`.
- **SM3 Pure Compute & Mandatory Stage Floors (0-HBM `PIPE_V` Ceilings, 48 AIV cores)**:
  - Pure 64-round L2-W ring (`L=3072`, 0 HBM): **`290.83 Gbps`** (`1.8460 ms`/64 MiB; 16/17-padded 1 KiB compute floor = `273.72 Gbps`).
  - 64B-block 0-round `PIPE_V` + L2-W 2D MTE3 store: `0.2109 ms`/64 MiB → `UB(SM3 64B) = 261.01 Gbps` (0-HBM).
  - 1 KiB Full-Msg 0-round `PIPE_V` padding/transpose: `0.2068 ms`/128 MiB → `UB(SM3 Full-Msg 1K) = 260.01 Gbps` (0-HBM).
- **`Fp256Engine v2` Isolated Primitives (µs per 24,576-op wave = 512 lanes × 48 AIV cores)**:
  - **SM2 $\mathbb{F}_p$**: `mul=11.150`, `sqr=9.939`, `add=2.590`, `sub=2.608`, `dbl=2.403`, `tpl=2.403`, `sel=1.412`, `copy=0.767`, `tree_inv=68.37`, `xyzz_madd_full=125.32`, `xyzz_madd_x=93.07`, `jac_dbl=109.49`, `jac_madd=146.02`, `decomp_w16=140.86`.
  - **SM9 $\mathbb{F}_p / \mathbb{F}_{p^2}$**: `mul=15.290`, `sqr=13.411`, `add=2.158`, `sub=2.354`, `dbl=1.953`, `neg=2.043`, `mul_small=1.965`, `mul_const=15.603`, `tree_inv=84.12`, isolated `fp2_mul=53.56`, isolated `fp2_sqr=36.32`, `g1_xyzz_madd=168.97`, `g1_jac_dbl=120.90`, `g1_jac_madd=189.74`, `g2_xyzz_madd=558.38`, `g2_jac_dbl=347.25`, `g2_jac_madd=597.95`.
  - **Isolated $\mathbb{F}_{p^{12}}$ / Pairing Building Blocks** (summed strictly from isolated $\mathbb{F}_p/\mathbb{F}_{p^2}$ operation counts — avoiding cold-L2 composite inflation): `fp12_mul=1,189.1`, `fp12_sqr_cyc=434.9`, `fp12_gsqr=840.7`, `fp12_sparse=808.8`, `karabina_pow2k(38)=10,550.0`, `fp12_frob1=164.2`, `fp12_inv=2,247.8`, `line_dbl=505.4`, `line_add=750.4`.
  - **Da Vinci Mandatory Non-Arithmetic Stages**: 48-core random L2 gather+unpack `g32m_rand=9.35`, `g16m_rand=15.84`, `g50m_rand=70.41`, per-core `aff8/aff16` gather `16.77`, `glv_decomp=233.97`, `gls_decomp=541.02`, `extract_slot=17.08`, 512-lane in-UB `Sm3Vec512` 2-block `136.32`.

---

## 2. Ascend C Backend Architecture & Phase A–D Optimizations

OpenSMX's CANN backend (`GUOMI_ENABLE_CANN=ON`, `BackendType::Cann`) provides full API and compliance parity with the CUDA backend across `opensmx_core`, `opensmx_sm4`, `opensmx_sm3`, `opensmx_sm2`, `opensmx_sm9`, `GpuWorkspace`, `DynamicDispatcher`, and the C99 ABI (`libopensmx_c.so`):

1. **SM4 v6 (`src/backends/cann/sm4/`)**: 48-core AIV `T4-Gather` vectorized cipher using full-UB `TILE_BLKS=5632` (`r=88` repeats, 178/192 KiB UB), precomputed 4×256-entry $L_1 \circ S$ tables in UB, vectorized CTR counter generation & `GatherMask` ECB de-interleaving (`189.10 Gbps` CTR / `185.36 Gbps` ECB).
2. **SM3 v3.2 (`src/backends/cann/sm3/`)**: Vectorized `L=3072` (`r=48`) AIV compression with L2-resident $W$ ring buffer, 2D strided MTE3 digest writeback, and zero-padding full-message vector batching (`282.31 Gbps` Multi-Block SoA / `253.32 Gbps` Full-Msg 1 KiB / `250.06 Gbps` 64B Batch).
3. **`Fp256Engine v2` Shared 512-Lane Prime Field Engine (`src/backends/cann/common/fp256_vec.h`, `u256_scalar.h`)**:
   - Radix-$2^{13}$ representation (20 non-negative limbs, $R = 2^{260}$) with $V = 512$ parallel field lanes per AIV core (24,576 lanes/wave across 48 cores) backed by a per-core L2-resident vector register file.
   - **Zero-Serial-Loop Parallel Carry/Reduction + Fused Linear Ops**: Eliminates 19-step serial carry chains (`PIPE_V` stalls cut 10×), with fused `sub_dbl`, `neg_dbl`, `3a_sub_2b`, `3a_add_2b`, zero-`DataCopy` ping-pong CIOS (`sm9_mul`), and dedicated symmetric SOS squaring (`sm9_sqr`, `sm2_sqr`).
   - **6-Level Vector Tree Batch Inversion + Scalar Binary EGCD**: Replaces 512-lane Fermat inversion (~1,850 µs) with a 6-level vectorized Montgomery product tree + 8-lane Binary EGCD (`68.37 µs` SM2 / `84.12 µs` SM9, >20× faster).
   - **Custom-Modulus Vector Engine (`set_custom_mod`)**: Runs `SM2_N` and `SM9_N` modular arithmetic directly inside the 512-lane vector engine for SM2 Sign and SM9 KeyGen/IBS Sign.
4. **SM2 v3 (`src/backends/cann/sm2/`)**: 32.00 MiB L2-resident $w=16$ signed XYZZ fixed-base table (built on-device in 115.29 ms), odd-swap slot alignment + direct window-0 unpack + fast-path `all_started` branch split, Demont-Before-Split epilogue, 64-lane cache-blocked $w=4$ signed Jacobian unknown-base PMul, and 100%-vectorized zero-inversion batch verification with $p - n$ forgery guard (`9.39M op/s` Sign, `9.27M op/s` Fixed PMul, `598.8K op/s` Unknown PMul, `559.3K op/s` Verify).
5. **SM9 Core v3 & Vectorized Tier-2 Schemes (`src/backends/cann/sm9/`)**:
   - L2-resident tables: $G_1$ $w=16$ (32.00 MiB), $G_2$ 4D-GLS CVP $w=16$ (16.52 MiB), $G_T$ 4D-GLS CVP $w=16$ (49.55 MiB) — total 98.07 MiB within the 192 MiB Shared L2.
   - **2-Mul Complex $\mathbb{F}_{p^2}$ Squaring** (for $u^2=-2$), **Karabina Compressed Cyclotomic Squaring** (`v_fp12_karabina_pow2k(38)`), **Demont-Before-Split** affine finalization across $G_1$/$G_2$ fixed/unknown kernels, and **64-lane cache-blocked** GLV/GLS digit writes.
   - **100%-in-UB 512-Lane Vector SM3 (`sm9_sm3_v512.h`) + 7 Vectorized Tier-2 Scheme Glue Kernels**: Eliminates all scalar SM3 / $\mathbb{F}_{p^{12}}$ / $G_1$ / $G_2$ / $\bmod N$ bottlenecks across IBS KeyGen, IBS Sign, IBS Verify, IBE KeyGen, IBE Encap, and IBE Decap, preserving full GB/T 38635.2-2020 wire compliance, $T_{13}$ subgroup rejection, and $t_1 \equiv 0 \pmod N$ guards.

---

## 3. Compliance & Engineering Verification Summary

All 6 CTest targets pass 100% on Ascend 910B2, plus 3/3 local CPU-only regression CTest targets:

| Test Suite | Platform | Result | Details |
| --- | --- | --- | --- |
| `cpu_smoke` | Ascend 910B2 & CPU-only | **PASS** | 5/5 registry, SM3/SM4/SM2 CPU reference & strict DER checks |
| `compliance_all` (`test_all`) | Ascend 910B2 | **PASS** | **33 PASS, 0 SKIP, 0 FAIL** (all 37 internal GM/T 0002/0003/0004/0044 checks, full 384B $e(P_1,P_2)$ & $g$, bilinearity, $T_{13}$ G2 subgroup rejection, $t_1=0$ rejection) |
| `v13_engineering` | Ascend 910B2 & CPU-only | **PASS** | 8/8 suites: `GpuWorkspace` lifecycle/reuse, `DynamicDispatcher` P95/CSV/JSON, SM3/SM4/SM2/SM9 workspace & async, SM2 DER-to-bitmap, SM9 MPK cache hits/misses, 4-thread multi-stream concurrency, C99 ABI |
| `v13_stability_soak` | Ascend 910B2 | **PASS** | 4 concurrent streams × SM3+SM4+SM2+SM9 verified every cycle; 0 steady-state pool allocs, 0 HBM leak |
| `baseline_comparator_controls` | Ascend 910B2 & CPU-only | **PASS** | Scope-safe comparator negative controls |
| `integration_demo` (`demo_guomi`) | Ascend 910B2 | **PASS** | End-to-end SM3, SM4-CTR128, SM2+DER, SM9 IBS/IBE-KEM/KA integration |

---

## 4. Tier-1 & Tier-2 Device-Resident Benchmarks & Honest Ascend 910B2 Roofline UB (`bench_all --runs 10`)

Raw verified records: [v13_1_bench_all_ascend910b2.jsonl](v13_1_bench_all_ascend910b2.jsonl) (**24/24 records `verified=true`, `runs=10`**).

### 4.1 Family & 24-Operator Composite Roofline Summary

| Algorithm Family | Operators | Avg % of Hardware UB | Min / Max % of UB | Strict $\le 100\%$ Check |
| --- | ---: | ---: | ---: | --- |
| **SM4** | 2 | **96.70%** | 95.94% / 97.47% | PASS |
| **SM3** | 3 | **96.77%** | 95.81% / 97.43% | PASS |
| **SM2** | 4 | **93.13%** | 88.21% / 97.61% | PASS |
| **SM9 Core (Tier-1)** | 7 | **95.88%** | 90.38% / 97.75% | PASS |
| **SM9 Schemes (Tier-2)** | 8 | **95.56%** | 90.22% / 97.40% | PASS |
| **SM9 Combined (All 15)** | 15 | **95.71%** | 90.22% / 97.75% | PASS |
| **24-Operator Composite** | **24** | **95.49%** | **88.21% / 97.75%** | **24/24 PASS** |

### 4.2 Symmetric & Hash Families (SM4 & SM3)

| Family | Operation | Payload / Batch | Mean (ms) | Median (ms) | p95 (ms) | Throughput | CV (%) | Hardware UB | % of UB | vs. Initial Port |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SM4 | SM4-CTR (T4-Gather) | 256 MiB (16.78M blks) | 11.357 | 11.357 | 11.358 | **189.10 Gbps** | 0.004% | 194.01 Gbps | **97.47%** | 1.07× |
| SM4 | SM4-ECB (T4-Gather) | 256 MiB (16.78M blks) | 11.586 | 11.586 | 11.591 | **185.36 Gbps** | 0.030% | 193.20 Gbps | **95.94%** | 1.08× |
| SM3 | SM3 64B-Block Batch | 64 MiB (1.05M blks) | 2.147 | 2.143 | 2.167 | **250.06 Gbps** | 0.438% | 261.01 Gbps | **95.81%** | 1.36× |
| SM3 | SM3 Multi-Block SoA | 396 MiB (6.49M blks) | 11.767 | 11.768 | 11.780 | **282.31 Gbps** | 0.082% | 290.83 Gbps | **97.07%** | 1.39× |
| SM3 | SM3 Full-Msg Padded (1 KiB) | 128 MiB (131,072 msgs) | 4.239 | 4.240 | 4.255 | **253.32 Gbps** | 0.326% | 260.01 Gbps | **97.43%** | 1.56× |

### 4.3 SM2 Elliptic Curve Operations (32.00 MiB $w=16$ L2 Table, Precomp = 115.29 ms)

| Operation | Batch $N$ | Mean (ms) | p95 (ms) | Throughput (op/s) | CV (%) | Hardware UB (op/s) | % of UB | vs. Initial Port | Post-Bench Check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SM2 Sign | 393,216 | 41.87 | 41.92 | **9,390,235.0** | 0.057% | 10,388,503.7 | **90.39%** | **2.69×** | 49,152/49,152 verify + tamper |
| SM2 Fixed PMul ($[k]G$) | 393,216 | 42.44 | 42.44 | **9,265,617.4** | 0.018% | 10,503,955.7 | **88.21%** | **2.64×** | 32/32 direct NPU ref |
| SM2 Unknown PMul ($[k]P$) | 49,152 | 82.08 | 82.12 | **598,804.6** | 0.022% | 613,464.5 | **97.61%** | **1.92×** | 32/32 direct NPU ref |
| SM2 Verify (Zero-Inv) | 49,152 | 87.89 | 87.90 | **559,258.2** | 0.004% | 580,625.9 | **96.32%** | **2.09×** | 49,152/49,152 valid + tamper |

### 4.4 SM9 Tier-1 Core & Tier-2 Schemes ($V=512$ L2-Resident: $G_1$=32.0 MiB, $G_2$=16.5 MiB, $G_T$=49.5 MiB)

Precomputation times: $G_1$ $w=16$ = 95.3 ms, $G_2$ GLS-$w16$ = 111.7 ms, $G_T$ GLS-$w16$ = 222.1 ms. Post-bench checks: IBS Verify 24,576/24,576 valid, IBE Bilateral $K_{\text{enc}}==K_{\text{dec}}$ 24,576/24,576, Core Ref 32/32 × 7.

| Tier | Operation | Batch $N$ | Mean (ms) | p95 (ms) | Throughput (op/s) | CV (%) | Hardware UB (op/s) | % of UB | vs. Initial Port |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | Optimal Ate Pairing | 24,576 | 289.19 | 289.28 | **84,981.4** | 0.025% | 87,651.4 | **96.95%** | **1.43×** |
| T1 | $G_1$ Fixed PM ($P_1$) | 98,304 | 13.43 | 13.50 | **7,317,859.8** | 0.193% | 8,096,613.8 | **90.38%** | **2.24×** |
| T1 | $G_1$ PM (GLV) | 49,152 | 69.49 | 69.54 | **707,330.7** | 0.045% | 732,670.4 | **96.54%** | **2.24×** |
| T1 | $G_2$ Fixed PM ($P_2$) | 98,304 | 41.08 | 41.14 | **2,393,260.3** | 0.057% | 2,448,326.5 | **97.75%** | **2.00×** |
| T1 | $G_2$ PM (GLS) | 49,152 | 149.40 | 149.45 | **328,988.5** | 0.028% | 336,821.4 | **97.67%** | **2.32×** |
| T1 | $G_T$ Fixed Exp ($g^k$) | 98,304 | 86.07 | 86.08 | **1,142,143.3** | 0.010% | 1,205,380.5 | **94.75%** | **3.04×** |
| T1 | $G_T$ Exp (GLS) | 24,576 | 128.34 | 128.50 | **191,486.2** | 0.053% | 197,170.4 | **97.12%** | **3.04×** |
| T2 | SM9-IBS KeyGen | 49,152 | 7.63 | 7.63 | **6,446,060.8** | 0.019% | 7,144,678.3 | **90.22%** | **3.33×** |
| T2 | SM9-IBS Sign | 49,152 | 114.05 | 114.06 | **430,984.3** | 0.011% | 447,765.5 | **96.25%** | **2.74×** |
| T2 | SM9-IBS Verify (cached $P$) | 24,576 | 313.45 | 313.52 | **78,405.6** | 0.016% | 81,131.6 | **96.64%** | **1.69×** |
| T2 | SM9-IBS Verify (Full $H_1+P$) | 24,576 | 325.24 | 325.32 | **75,562.4** | 0.018% | 78,311.5 | **96.49%** | **1.75×** |
| T2 | SM9-IBE KeyGen | 49,152 | 21.44 | 21.46 | **2,292,232.6** | 0.046% | 2,353,505.2 | **97.40%** | **2.41×** |
| T2 | SM9-IBE Encap (cached $Q_B$) | 24,576 | 56.95 | 56.96 | **431,550.9** | 0.013% | 451,126.9 | **95.66%** | **2.75×** |
| T2 | SM9-IBE Encap (Full $H_1+Q_B$) | 24,576 | 61.10 | 61.12 | **402,258.0** | 0.032% | 423,909.5 | **94.89%** | **2.83×** |
| T2 | SM9-IBE Decap | 24,576 | 289.93 | 289.99 | **84,764.8** | 0.011% | 87,481.3 | **96.89%** | **1.47×** |

---

## 5. Tier-3 Host-to-Host End-to-End, Workspace & Calibration Results

Raw verified records: [v13_1_bench_e2e_ascend910b2.jsonl](v13_1_bench_e2e_ascend910b2.jsonl) (**30/30 records `verified=true`, `runs=10`**), [v13_1_workspace_ascend910b2.csv](v13_1_workspace_ascend910b2.csv), [v13_1_calibration_ascend910b2.json](v13_1_calibration_ascend910b2.json).

### 5.1 Tier-3 Batch End-to-End Public APIs (Includes H2D/D2H, OS CSPRNG, Wire Codec)

| Operation | Batch $N$ | Mean (ms) | p95 (ms) | Throughput | CV (%) | Verification |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| SM3 Full-Msg Padded E2E (1 KiB, 64 MiB) | 65,536 | 7.09 | 7.17 | **75.75 Gbps** (9.25M op/s) | 0.50% | 65,536/65,536 CPU ref |
| SM4-CTR128 E2E (64 MiB) | 4,194,304 | 12.03 | 12.14 | **44.62 Gbps** | 0.60% | 64/64 CPU ref + roundtrip |
| SM4-ECB E2E (64 MiB) | 4,194,304 | 14.39 | 14.92 | **37.31 Gbps** | 2.53% | 64/64 CPU ref + roundtrip |
| SM2 Msg Sign E2E (raw 64B) | 4,096 | 9.41 | 11.28 | **435,057.2 op/s** (2.30 µs/item) | 7.44% | 4,096/4,096 verify + tamper |
| SM2 Msg Sign+DER E2E | 4,096 | 9.91 | 13.27 | **413,446.4 op/s** (2.42 µs/item) | 12.31% | 4,096/4,096 verify + DER rt |
| SM2 Msg Verify E2E (raw 64B) | 4,096 | 47.27 | 47.77 | **86,658.2 op/s** (11.54 µs/item) | 0.41% | 4,096/4,096 valid + tamper |
| SM2 Msg DER+Verify E2E | 4,096 | 47.53 | 49.36 | **86,173.7 op/s** (11.60 µs/item) | 1.38% | 4,096/4,096 valid + tamper |
| SM9-IBS KeyGen E2E (0 MB tbl) | 1,024 | 64.79 | 65.20 | **15,806.1 op/s** | 0.48% | 1,024/1,024 IBS verify |
| SM9-IBS Sign E2E (0 MB tbl) | 1,024 | 263.40 | 269.69 | **3,887.6 op/s** | 0.89% | 1,024/1,024 IBS verify |
| SM9-IBS Verify E2E (0 MB tbl) | 1,024 | 1,180.93 | 1,187.91 | **867.1 op/s** | 0.49% | 1,024/1,024 valid + tamper |
| SM9-IBE KEM Encap E2E (0 MB tbl) | 1,024 | 290.12 | 291.94 | **3,529.6 op/s** | 0.44% | 1,024/1,024 bilateral |
| SM9-IBE KEM Decap E2E (0 MB tbl) | 1,024 | 985.34 | 991.18 | **1,039.2 op/s** | 0.49% | 1,024/1,024 bilateral |
| SM9-KA MsgExch E2E (0 MB tbl) | 1,024 | 126.24 | 126.31 | **8,111.6 op/s** | 0.06% | 1,024/1,024 bilateral |
| SM9-KA SKeyGen Init/Resp E2E | 1,024 | 1,709.0 / 1,708.4 | 1,719.8 / 1,723.4 | **599.2 / 599.4 op/s** | 0.49% / 0.49% | 1,024/1,024 bilateral |

### 5.2 Paired `GpuWorkspace` vs. Legacy Synchronous API (`bench_workspace`) & Calibration Crossovers

- **SM3 1 KiB (`N=1024`, 1-stream)**: Legacy 2,716.2 µs/batch → `GpuWorkspace` **2,003.7 µs/batch** (**1.356×**, 0 steady-state allocs).
- **SM3 1 KiB (`N=1024`, 4-stream)**: Legacy 1,074,637 op/s → `GpuWorkspace` **1,407,695 op/s** (**1.310×**, 0 steady-state allocs).
- **SM9-IBS Verify (`N=64`, 1-stream / 4-stream)**: `GpuWorkspace` **1.032× / 1.031×** with 0 steady-state allocs and 30 / 120 MPK cache hits.
- **Per-Machine `DynamicDispatcher` Crossovers (Kunpeng-920 1T CPU vs. Ascend 910B2)**:
  - `sm3_hash` (1 KiB): crossover at **$N = 32$** (`max_batch` within 1 ms p95 = 128).
  - `sm4_ctr` / `sm4_ecb` (16B blocks): crossover at **$N = 1,024$ blocks (16 KiB)** (`max_batch` within 1 ms p95 = 16,384 blocks = 256 KiB).
