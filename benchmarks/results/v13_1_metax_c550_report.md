# OpenSMX v13.1.1 — MetaX C550 (MACA 3.10.2) Optimization & Empirical Roofline Report

## 1. Platform Specification & Standalone Silicon Microbenchmark Ceilings

All measurements were collected on a single **MetaX C550** (`xcore1002`) GPU under Ubuntu Linux (`x86_64`) using **MACA SDK 3.10.2** (`mxcc` LLVM-based MACA compiler with `-offload-arch native -O3 -std=c++17`, GCC 13.3.0, CMake + Ninja).

### 1.1 Hardware Architectural Baselines

| Hardware Parameter / Microbenchmark | Measured Value | Notes |
| --- | --- | --- |
| Compute Architecture | `xcore1002` (104 APs × 4 PEUs/AP @ 1.60 GHz) | Native wave64 execution, max 32 waves/AP (8/PEU), 512 VGPRs/PEU |
| Memory Hierarchy | 64 GiB HBM2e + 8.0 MiB Shared L2 + 32 KiB L1/AP | 128-byte cacheline granularity |
| HBM2e Read-Only Bandwidth | 1,612.45 GB/s | Multi-AP read-only streaming sweep |
| HBM2e Device-to-Device Copy (RW) | 1,408.71 GB/s | Streaming `uint4` copy (`1,395.02 GB/s` @ 520 MiB, `1,106.01 GB/s` @ 117 MiB) |
| Shared L2 Cache Read-Only Bandwidth (4 MiB) | 4,228.39 GB/s | L2-resident read-only microbenchmark |
| Empty Kernel Launch Latency | 4.268 µs | Null MACA kernel dispatch |

### 1.2 Standalone Cryptographic Silicon Ceilings (Roofline Inputs)

Every Upper Bound (UB) in Section 4 is derived strictly from isolated standalone microbenchmarks measured directly on the same MetaX C550 silicon (104 APs @ 1.60 GHz, zero synthetic scaling factors):

- **SM4 Pure Compute Floor (0-HBM, 104 APs)**:
  - 0-HBM 16-bank `1tbl-ILP2` `uint4×2` (`bs=512`): **`2,225.75 Gbps`** (`0.4410 ms` / 117 MiB payload; mandatory 117 MiB HBM RW copy floor = `0.2218 ms`, overlapped with compute).
- **SM3 Pure Compute & Stage Floors (104 APs)**:
  - 0-HBM pure ALU 64-round rolling compression (`92` VGPRs): **`2,786.21 Gbps`** (16/17-padded 1 KiB compute ceiling = `2,622.32 Gbps`).
  - Isolated direct-`__ldg` 64B-block kernel (64 MiB R + 32 MiB W; 0-round HBM floor = `0.0996 ms`): **`2,468.98 Gbps`**.
  - 1 KiB Full-Msg 0-round HBM floor (256 MiB R + 8 MiB W): `0.6694 ms` (`3,208.25 Gbps`).
- **SM2 Isolated Primitives & Stage Floors (104 APs, ns/op)**:
  - Field arithmetic (9×29 Comba `constexpr P0..P8`, native wave64 `__builtin_addc`/`__builtin_subc`): `fp_mul = 0.03414 ns` (`29.293 G/s`), `fp_sqr = 0.02984 ns` (`33.515 G/s`), `fn_mul = 0.03328 ns` (`30.046 G/s`), `fp_inv = 2.7281 ns` (`366.556 M/s`).
  - Point primitives: `xyzz_add_aff_aff = 0.2290 ns` (`4,366.74 M/s`), `xyzz_add_mixed = 0.3409 ns` (`2,933.32 M/s`), `xyzz_add_mixed_xonly = 0.2080 ns` (`4,807.51 M/s`), `sm2_dbl_w = 0.2882 ns` (`3,470.10 M/s`), `sm2_add_mixed_w = 0.3916 ns` (`2,553.62 M/s`).
  - Isolated stage floors: 10×64B random gather across 5.12 GiB table = **`3.947 ns`** (`253.353 M/s`, `162.1 GB/s` effective under 128B cacheline amplification); 0-ALU 10+1 gather + 128B write (`k_sm2_mem_floor<true>`) = **`4.547 ns`**; `k_sm2_sign_s2<16>` = **`0.496 ns`**; `k_sm2_fixed_s2<16>` = **`0.645 ns`** (`<32>` = `0.978 ns`); `k_sm2_precomp_w5_v8` = **`13.457 ns`**.
- **SM9 Isolated Primitives & Stage Floors (104 APs, ns/op)**:
  - Base/extension fields: `fp_mul = 0.03329 ns` (`30.043 G/s`), `fp_sqr = 0.03121 ns` (`32.044 G/s`), `fp_inv = 2.7638 ns` (`361.814 M/s`), `fp2_mul = 0.11669 ns` (`8.570 G/s`), `fp2_sqr = 0.08504 ns` (`11.759 G/s`), `fp4_sqr = 0.28273 ns` (`3.537 G/s`).
  - Curve & Coop3 extension arithmetic: `g1_xyzz_madd = 0.3513 ns` (`2,846.51 M/s`), `g1w_dbl = 0.2495 ns` (`4,007.71 M/s`), `g1w_madd = 0.4034 ns` (`2,478.77 M/s`), `g2_xyzz_madd = 1.1721 ns` (`853.14 M/s`), `g2w_dbl = 0.7530 ns` (`1,327.96 M/s`), `g2w_madd = 1.4381 ns` (`695.36 M/s`), `fp6_mul_c3 = 0.9810 ns` (`1,019.32 M/s`), `fp6_sqr_c3 = 0.7932 ns` (`1,260.65 M/s`), `fp12_mul_inl = 3.4539 ns` (`289.53 M/s`), `fp12_mul_ni = 3.5604 ns` (`280.87 M/s`), `fp12_sqr_cyc = 1.0709 ns` (`933.83 M/s`), `kara40_c2 = 26.911 ns` (`37.159 M/s`).
  - Isolated Pairing & stage floors: `miller_v6 = 416.67 ns` (`2.400 M/s`), `fe_easy_prep = 6.280 ns`, `fe_easy_inv = 1.220 ns`, `exp_t_p2<16> = 5.393 ns` (×3 = `16.18 ns`); decompositions `glv = 0.063 ns`, `gls = 1.367 ns`, `k_g2_pack_s10 = 0.156 ns`, `k_gt_cvp_pack_s10 = 0.184 ns`, `k_gt_gls_w5_decompose = 0.188 ns`; random table gathers: `G1` 8.63 GiB 10×64B = **`3.963 ns`** (`252.32 M/s`), `G2` 11.80 GiB 10×128B = **`7.919 ns`** (`126.28 M/s`), `GT` 13.90 GiB 3-lane 10×192B = **`4.085 ns`** (`244.78 M/s`, `470.0 GB/s`); isolated `S2` & precomp stages: `k_sm9_g1_xyzz_s2<16> = 0.788 ns` (`<32> = 1.170 ns`), `k_sm9_g2_xyzz_s2<16> = 2.772 ns`, `k_gt_torus_scale<16> = 2.947 ns`, `k_gt_torus_w26j_s1_coop3<true> = 25.720 ns` (`38.89 M/s`), `k_g1_pm_pre_w5_v8<1> = 13.004 ns`, `k_g2_pm_pre_s2<1> = 21.958 ns`.

---

## 2. MACA Backend Architecture & Microarchitectural Optimization Passes

The MetaX MACA backend is isolated on the dedicated `MACA` branch (`-DGUOMI_ENABLE_MACA=ON -DGUOMI_ENABLE_CUDA=OFF`, compiling via `mxcc -x maca -offload-arch native`) with zero impact on the default `main` CUDA/CPU build. A thin compatibility layer (`src/backends/cuda/maca_compat.cuh`) maps warp-32 cooperative sub-warp primitives onto `xcore1002` wave64 execution, while all kernel optimizations are guarded under `#if defined(__MACACC__)`:

1. **Wave64 Carry/Borrow Arithmetic (`sm2_dev.cuh`, `sm9_fp.cuh`)**: Replaced CUDA inline PTX `add.cc`/`addc`/`sub.cc`/`subc` with native `__builtin_addc`/`__builtin_subc` plus compiler barriers avoiding predicated `CSEL_B32` chains; retained `constexpr P0..P8` 9×29 Comba `fp_mul`/`fp_sqr`/`fn_mul` and added fast Comba `fp_from_mont` (`fp_mul(r, a, 1)`).
2. **SM4 16-Bank `1tbl-ILP2` (`sm4_cuda.cu`)**: Configured `bs=512` with 16-bank shared-memory T-table and `uint4×2` ILP2 streaming, reaching `2,125.55 Gbps` CTR / `2,124.73 Gbps` ECB (**95.5%** of the 0-HBM compute ceiling).
3. **SM3 92-VGPR Rolling Compression & Direct `__ldg` (`sm3_cuda.cu`, `sm3_api_cuda.cu`)**: Replaced inline PTX byte permutations with `__builtin_bswap32`, eliminated Early-2 register expansion (`92` VGPRs/lane → 16 waves/AP), removed redundant grid-stride loops in 64B and aligned-64B full-message kernels, and added a zero-SMEM direct `__ldg` `uint4` 64B path (`2,177 -> 2,358 Gbps`, `+8.3%`).
4. **SM9 Coop3 Register/Inlining Tuning & Persistent Grids (`sm9_v6_coop.cuh`, `sm9_cuda.cu`)**:
   - Force-inlined `fp12_sqr_cyc_coop3_val` (`+38.3%` squaring throughput), split `__noinline__ fp6_mul_coop3_ni` for `k_fe_easy_fin` / `k_exp_t_p3` / `k_fe_combine` (eliminating 384B ABI stack copies), and fully inlined `fp6_mul_coop3_val` inside `fp12_mul_coop3_in` for `GT Exp (GLS)` (**`1.84M -> 3.36M op/s` = `1.82×`**).
   - Scaled persistent grids to full `xcore1002` `maxBlk/AP` occupancy (`sms×8` for Coop3/Miller, `sms×16` for Karabina Coop2), boosting `Pairing` **`1.19×`** (`1.155M -> 1.377M op/s`) and `SM9-KA SKeyGen` **`1.37×`** (`686.7K -> 940.2K op/s`).
   - Replaced no-op `opensmx_prefetch_l1` calls with explicit register software pipelining (`pt_nxt` / `b_nxt`) in `k_sm9_g2_w26j_s1`, `k_gt_torus_w26j_s1_coop3`, and `k_g2_pm_loop_s1`.
   - Tuned batch-inversion tile factors via direct `xcore1002` silicon sweeps (`K=16` on `k_gt_torus_scale` [`2.947 ns` vs `5.452 ns` at `K=8`], `k_sm9_g1_xyzz_s2` [`0.788 ns`], `k_sm9_g2_xyzz_s2` [`2.772 ns`], and `k_sm2_fixed_s2` [`0.645 ns`]; `K=1` on `k_g2_pm_pre_s2` avoiding `2,816B` stack spill).

---

## 3. Compliance, Stability Soak & CPU-Only Regression Verification

| Test Suite | Target / Build | Result | Verification Details |
| --- | --- | :---: | --- |
| `cpu_smoke` | MetaX C550 & CPU-only | **PASS** | 5/5 registry, SM3/SM4/SM2 CPU reference & strict DER checks |
| `compliance_all` (`test_all`) | MetaX C550 | **PASS** | **37/37 PASS (0 SKIP, 0 FAIL)**: SM2 (7/7), SM3 (5/5), SM4 (8/8), SM9 (17/17 including full `w=22+w=26` G1/G2, `GT26J`, exact 384B $e(P_1,P_2)$ & $g$, $T_{13}$ G2 subgroup & $t_1=0$ rejection) |
| `v13_engineering` | MetaX C550 & CPU-only | **PASS** | 8/8 suites: `GpuWorkspace` lifecycle/reuse, `DynamicDispatcher` P95/CSV/JSON, SM3/SM4/SM2/SM9 workspace & async, SM2 DER-to-bitmap, SM9 MPK cache hits/misses, 4-thread multi-stream concurrency, C99 ABI |
| `v13_stability_soak` (`15s, 4 streams`) | MetaX C550 | **PASS** | `569` verified SM3+SM4+SM2+SM9 cycles (`p50 107.36 ms / p95 155.07 ms / p99 159.52 ms`), **0** steady-state pool allocs (`2,288` reuse hits, `569` MPK hits), `63,577.3 -> 63,577.3 MiB` free HBM |
| `baseline_comparator_controls` | MetaX C550 & CPU-only | **PASS** | 41/41 comparator integrity negative controls |
| `integration_demo` (`demo_guomi`) | MetaX C550 | **PASS** | End-to-end SM3, SM4-CTR128, SM2+DER, SM9 IBS/IBE-KEM/KA integration |
| Pure CPU-Only Regression (`build_cpu`) | `-DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_MACA=OFF` | **PASS** | **3/3 CTest PASS** (`cpu_smoke`, `v13_engineering`, `baseline_comparator_controls`) with zero MACA/CUDA headers |

---

## 4. Tier-1 & Tier-2 Device-Resident Benchmarks & First-Principles C550 Roofline UB (`bench_all --runs 10`)

Raw verified records: [v13_1_bench_all_c550.jsonl](v13_1_bench_all_c550.jsonl) (**32/32 records `verified=true`, `runs=10`**).

### 4.1 Family & 24-Operator Canonical Composite Roofline Summary

The canonical 24-operator deduplicated set matches the NVIDIA RTX 5060 Ti `v13.1` methodology identically (SM4: 2, SM3: 2, SM2: 4, SM9 Core: 7, SM9 Schemes: 9; Tier-2 `SM3 Full-Msg Padded 1 KiB` and `Full H1+P/QB` rows are also reported separately below):

| Algorithm Family | Operators | Avg % of Hardware UB | Min / Max % of UB | Strict $\le 100\%$ Check |
| --- | ---: | ---: | ---: | --- |
| **SM4** | 2 | **95.48%** | 95.46% / 95.50% | PASS |
| **SM3** | 2 | **95.47%** | 95.44% / 95.51% | PASS |
| **SM2** | 4 | **92.55%** | 88.52% / 96.22% | PASS |
| **SM9 Core (Tier-1)** | 7 | **95.12%** | 92.70% / 98.66% | PASS |
| **SM9 Schemes (Tier-2)** | 9 | **95.83%** | 93.79% / 98.26% | PASS |
| **SM9 Combined (All 16)** | 16 | **95.52%** | 92.70% / 98.66% | PASS |
| **24-Operator Composite** | **24** | **95.02%** | **88.52% / 98.66%** | **24/24 PASS** |

### 4.2 Symmetric & Hash Families (SM4 & SM3)

| Tier | Family | Operation | Payload / Batch | Mean (ms) | p95 (ms) | Throughput | CV (%) | Hardware UB | % of UB | vs. Pass-1 |
| :---: | :--- | :--- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | SM4 | SM4-CTR (0-BC 32KB) | 117 MiB (7.67M blks) | 0.462 | 0.468 | **2,125.55 Gbps** | 0.551% | 2,225.75 Gbps | **95.50%** | 1.00× |
| T1 | SM4 | SM4-ECB (0-BC 32KB) | 117 MiB (7.67M blks) | 0.462 | 0.466 | **2,124.73 Gbps** | 0.391% | 2,225.75 Gbps | **95.46%** | 1.00× |
| T1 | SM4 | SM4-CTR (Bitsliced-32) | 117 MiB (7.67M blks) | 0.608 | 0.613 | **1,614.94 Gbps** | 0.338% | — *(alt path)* | — | 1.01× |
| T1 | SM4 | SM4-ECB (Bitsliced-32) | 117 MiB (7.67M blks) | 0.679 | 0.683 | **1,446.25 Gbps** | 0.386% | — *(alt path)* | — | 1.00× |
| T1 | SM3 | SM3 64B-Block Batch | 64 MiB (1.05M blks) | 0.228 | 0.231 | **2,358.21 Gbps** | 0.595% | 2,468.98 Gbps | **95.51%** | **1.08×** |
| T1 | SM3 | SM3 Multi-Block SoA | 520 MiB (8.52M blks) | 1.640 | 1.642 | **2,659.03 Gbps** | 0.049% | 2,786.21 Gbps | **95.44%** | 1.02× |
| T2 | SM3 | SM3 Full-Msg Padded (1024B) | 256 MiB (262,144 msgs) | 0.903 | 0.908 | **2,378.94 Gbps** | 0.237% | 2,622.32 Gbps | **90.72%** | 1.03× |

### 4.3 SM2 Elliptic Curve Operations (`w=24` Table = 5,124.00 MiB, Precomp = 127.51 ms)

| Operation | Batch $N$ | Mean (ms) | p95 (ms) | Throughput (op/s) | CV (%) | Hardware UB (op/s) | % of UB | Post-Bench Check |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| SM2 Sign (`w=24+inv1d`) | 27,262,976 | 134.14 | 134.18 | **203,249,132.3** | 0.020% | 225,073,148.8 | **90.30%** | 3,407,872/3,407,872 verify + tamper |
| SM2 Fixed PMul ($[k]G$) | 27,262,976 | 159.91 | 160.01 | **170,491,585.3** | 0.042% | 192,604,006.2 | **88.52%** | 32/32 direct GPU ref |
| SM2 Unknown PMul ($[k]P$) | 6,815,744 | 764.23 | 764.55 | **8,918,476.5** | 0.023% | 9,268,948.1 | **96.22%** | 32/32 direct GPU ref |
| SM2 Verify (`0-inv`) | 3,407,872 | 397.52 | 397.68 | **8,572,937.0** | 0.032% | 9,009,628.9 | **95.15%** | 3,407,872/3,407,872 valid + tamper |

### 4.4 SM9 Tier-1 Core & Tier-2 Schemes (`G1-w26` 8,625.0 MiB, `G2-w26+J12` 11,795.3 MiB, `GT26J` 14,236.6 MiB)

Precomputation times: `G1-w26` = 406.82 ms, `G2-w26+J12` = 2,724.14 ms, `GT26J` = 4,482.73 ms. Post-bench checks: SM9-IBS `1,277,952/1,277,952` + tamper PASS; SM9-IBE KEM bilateral `1,277,952/1,277,952` PASS; SM9-KA bilateral `638,976/638,976` PASS; Core GPU ref 128–256/op × 7 PASS.

| Tier | Operation | Path | Batch $N$ | Mean (ms) | p95 (ms) | Throughput (op/s) | CV (%) | Hardware UB (op/s) | % of UB | vs. Pass-1 |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 | Optimal Ate Pairing | `Coop3` | 638,976 | 464.18 | 465.12 | **1,376,560.2** | 0.112% | 1,395,303.4 | **98.66%** | **1.19×** |
| T1 | $G_1$ PM (GLV) | `GLV-L2w5` | 1,277,952 | 90.17 | 90.31 | **14,173,056.8** | 0.097% | 15,001,500.2 | **94.48%** | 1.00× |
| T1 | $G_1$ Fixed PM | `G1-w26` | 6,815,744 | 33.95 | 34.07 | **200,729,061.2** | 0.172% | 210,482,003.8 | **95.37%** | 1.00× |
| T1 | $G_2$ PM (GLS) | `GLS-G2JacW` | 1,277,952 | 241.47 | 241.83 | **5,292,328.5** | 0.116% | 5,709,392.0 | **92.70%** | 0.98× |
| T1 | $G_2$ Fixed PM | `G2-w26+J12` | 3,620,864 | 47.31 | 47.41 | **76,533,938.4** | 0.110% | 80,687,521.4 | **94.85%** | 1.01× |
| T1 | $G_T$ Exp (GLS) | `GLS-Booth5` | 638,976 | 190.07 | 192.35 | **3,361,870.2** | 0.597% | 3,537,318.7 | **95.04%** | **1.82×** |
| T1 | $G_T$ Fixed Exp | `GT26J` | 2,555,904 | 77.84 | 78.34 | **32,833,767.6** | 0.402% | 34,660,843.6 | **94.73%** | 1.01× |
| T2 | SM9-IBS KeyGen | `G1-w26` | 6,815,744 | 38.29 | 38.38 | **178,015,751.6** | 0.121% | 188,509,707.8 | **94.43%** | 1.00× |
| T2 | SM9-IBS Sign | `GT26J` | 1,277,952 | 129.18 | 129.28 | **9,893,041.2** | 0.060% | 10,263,259.6 | **96.39%** | 1.00× |
| T2 | SM9-IBS Verify (cached $P_{\text{ver}}$) | `GT26J` | 638,976 | 489.22 | 490.35 | **1,306,104.5** | 0.146% | 1,331,699.4 | **98.08%** | **1.18×** |
| T2 | SM9-IBS Verify (Full $H_1+P$) | `GT25+w22` | 638,976 | 505.03 | 505.96 | **1,265,223.4** | 0.124% | — *(from-ID)* | — | **1.18×** |
| T2 | SM9-IBE KeyGen | `G2-w26+J12` | 3,620,864 | 49.98 | 50.10 | **72,439,719.0** | 0.111% | 77,237,448.1 | **93.79%** | 1.01× |
| T2 | SM9-IBE Encap (cached $Q_B$) | `GT26J` | 1,277,952 | 129.21 | 129.43 | **9,890,265.9** | 0.106% | 10,263,259.6 | **96.36%** | 1.00× |
| T2 | SM9-IBE Encap (Full $H_1+Q_B$) | `GT25+w22` | 1,277,952 | 147.67 | 148.20 | **8,654,091.1** | 0.239% | — *(from-ID)* | — | 1.01× |
| T2 | SM9-IBE Decap | `Coop3+KDF` | 638,976 | 467.32 | 468.24 | **1,367,311.8** | 0.122% | 1,391,568.7 | **98.26%** | **1.19×** |
| T2 | SM9-KA KeyGen | `G2-w26+J12` | 3,620,864 | 49.97 | 50.12 | **72,454,896.0** | 0.238% | 77,237,448.1 | **93.81%** | 1.01× |
| T2 | SM9-KA MsgExch (cached $Q_B$) | `GLV-L2w5` | 1,277,952 | 90.17 | 90.26 | **14,173,269.9** | 0.059% | 15,001,500.2 | **94.48%** | 1.00× |
| T2 | SM9-KA MsgExch (Full $H_1+Q_B$) | `G1-w26` | 1,277,952 | 97.75 | 97.88 | **13,074,161.7** | 0.101% | — *(from-ID)* | — | 1.00× |
| T2 | SM9-KA SKeyGen | `GT26J` | 638,976 | 679.63 | 681.37 | **940,180.1** | 0.124% | 970,736.9 | **96.85%** | **1.37×** |

---

## 5. Tier-3 Host-to-Host E2E, `GpuWorkspace` & Dynamic Calibration

### 5.1 Tier-3 Host-to-Host Public API (`bench_e2e --runs 10`, 0 MiB Persistent Tables)

Raw verified records: [v13_1_bench_e2e_c550.jsonl](v13_1_bench_e2e_c550.jsonl) (**30/30 records `verified=true`, `runs=10`**). Includes PCIe H2D/D2H, stream sync, and OS CSPRNG where applicable.

| End-to-End Workload (Public API) | Batch $N$ | Median / p95 (ms) | Amortized (µs) | $N=1$ Median (µs) | Throughput | CV (%) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| SM3 Full-Msg Padded (`1 KiB`) | `65,536 × 1 KiB` | `7.382 / 7.489` | `0.113` | `212.6` | **72.61 Gbps** | 0.497% |
| SM4-CTR128 Stream (`64 MiB`) | `4,194,304 blks` | `11.152 / 11.577` | `0.0027` | `77.8` *(1 KiB)* | **47.93 Gbps** | 1.206% |
| SM4-ECB Standard (`64 MiB`) | `4,194,304 blks` | `11.156 / 14.024` | `0.0028` | `76.6` *(1 KiB)* | **45.69 Gbps** | 10.207% |
| SM2 Msg Sign (raw 64B) | `4,096 × 64 B` | `2.136 / 2.245` | `0.521` | `1,609.0` | **1,918.3K op/s** | 2.627% |
| SM2 Msg Verify (raw 64B) | `4,096 × 64 B` | `4.997 / 5.194` | `1.224` | `4,496.0` | **817.1K op/s** | 1.302% |
| SM2 Msg Sign + DER (64B) | `4,096 × 64 B` | `2.296 / 2.309` | `0.561` | `1,609.0` | **1,783.5K op/s** | 0.375% |
| SM2 DER + Msg Verify (64B) | `4,096 × 64 B` | `5.045 / 5.085` | `1.233` | `4,496.0` | **810.9K op/s** | 0.356% |
| SM9-IBS KeyGen | `1,024` IDs | `11.806 / 11.839` | `11.516` | `5,145.0` | **86.84K op/s** | 0.420% |
| SM9-IBS Sign (`64B`) | `1,024 × 64 B` | `61.719 / 62.456` | `60.354` | `74,796.0` | **16.57K op/s** | 0.538% |
| SM9-IBS Verify (`64B`, incl. $G_2$) | `1,024 × 64 B` | `99.176 / 99.946` | `96.869` | `112,788.0` | **10.32K op/s** | 0.360% |
| SM9-IBE KEM Encap (`32B`) | `1,024` | `70.247 / 70.587` | `68.498` | `75,999.0` | **14.60K op/s** | 0.594% |
| SM9-IBE KEM Decap (`32B`, incl. $G_2$) | `1,024` | `39.570 / 39.745` | `38.672` | `36,519.0` | **25.86K op/s** | 0.199% |
| SM9-KA MsgExch | `1,024` IDs | `19.615 / 19.696` | `19.151` | `9,484.0` | **52.22K op/s** | 0.244% |
| SM9-KA SKeyGen (Initiator, $G_2$) | `1,024` | `157.012 / 157.963` | `153.446` | `133,563.0` | **6,517.0 op/s** | 0.381% |
| SM9-KA SKeyGen (Responder, $G_2$) | `1,024` | `158.557 / 159.214` | `154.771` | `135,711.0` | **6,461.1 op/s** | 0.253% |

### 5.2 Paired `GpuWorkspace` Reuse (`bench_workspace --blocks 8`) & Calibration (`opensmx_calibrate`)

Raw records: [v13_1_workspace_c550.csv](v13_1_workspace_c550.csv) and [v13_1_calibration_c550.json](v13_1_calibration_c550.json).

| Workload | Streams | Legacy Median | `GpuWorkspace` Median | Paired Speedup (Range) | Workspace Throughput | Pool Allocs / MPK Hits |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: |
| `sm3_1kb` (`N=1,024`, 120 reps) | 1 | 40.25 ms | **27.57 ms** | **1.46×** (`1.44×–1.66×`) | 4.46M msg/s | `0` / — |
| `sm3_1kb` (`N=1,024`, 120 reps) | 4 | 192.73 ms | **32.14 ms** | **5.98×** (`5.71×–6.11×`) | **15.29M msg/s** | `0` / — |
| `sm9_ibs_verify` (`N=64`, 10 reps) | 1 | 984.49 ms | **514.35 ms** | **1.91×** (`1.90×–1.92×`) | 1,244 op/s | `0` / `80` |
| `sm9_ibs_verify` (`N=64`, 10 reps) | 4 | 3,944.02 ms | **517.95 ms** | **7.61×** (`7.60×–7.65×`) | **4,943 op/s** | `0` / `320` |

Dynamic dispatcher calibration (`opensmx_calibrate --reps 7 --budget-us 1000`, `builtin_cpu_1t` vs `workspace_maca`):
- `sm3_hash` (`1 KiB`): GPU crossover at **`N=32`** (`130.7 µs` p95 vs `297.9 µs` CPU p95).
- `sm4_ctr` (`16B` blocks): GPU crossover at **`N=256`** (`max_batch(p95 <= 1000 µs) = 262,144`).
- `sm4_ecb` (`16B` blocks): GPU crossover at **`N=256`** (`max_batch(p95 <= 1000 µs) = 262,144`, `898.3 µs` p95 vs `54,017.7 µs` CPU p95).
