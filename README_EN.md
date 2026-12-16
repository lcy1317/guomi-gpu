# OpenSMX (`guomi-gpu`)

[简体中文](README.md) | **English**

High-performance C++17 and CUDA library for ISO/IEC- and GB/T-standardized ShangMi cryptographic primitives (**SM2 / SM3 / SM4 / SM9**), providing a CUDA GPU backend, always-compiled CPU reference helpers (`SM3`, `SM4` block/CTR init, `SM2` $Z_A$ and strict ITU-T X.690 DER codecs), and host-callable batch APIs (`OpenCL` / `KUDA` HAL stubs reserved and marked `[Planned]`).

- **Version**: `v12.2` (previous releases archived at tags [`v12.1`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.1) and [`v12.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.0)) · **License**: [MIT License](LICENSE.txt) ([`LICENSE`](LICENSE))
- **Verified Toolchains**:
  - `sm_120` (RTX 5060 Ti, 16 GB): **CUDA 13.2.78** + GCC 13.3 + CMake ≥ 3.18
  - `sm_89` (RTX 4090, 24 GB): **CUDA 12.9.86** + CMake ≥ 3.18 *(Note: CUDA 12.9.86 `ptxas` crashes compiling `sm9_api_cuda.cu` for `sm_120`; accordingly, default CMake selects `80;86;89;90` on CUDA `< 13.0` and `80;86;89;90;100;120` on CUDA `>= 13.0` unless `-DCMAKE_CUDA_ARCHITECTURES` is passed explicitly.)*
  - CPU-only (`-DGUOMI_ENABLE_CUDA=OFF`): links cleanly without the CUDA Toolkit and runs `test_cpu_smoke` via CTest.
- **Compliance & Interoperability**: `37` CTest-registered checks in `test_all` (`35` unconditional across all GPUs + `2` high-VRAM SM9 fixed-base table checks that explicitly report `PASS`/`FAIL`/`SKIP` with VRAM thresholds), `test_cpu_smoke`, `demo_guomi`, and `20` optional bidirectional [GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) interoperability and rejection tests.
- **Host-to-Host Tier-3 Highlights (RTX 5060 Ti, `v12.2`)**: **`6.96M op/s`** SM2 64B message signing (`N=4,096`, `0.59 ms` median batch, `0.144 µs` amortized, `294.7 µs` at `N=1`), **`4.58M op/s`** SM2 message verification, **`106.84 Gb/s`** padded 1 KiB SM3 (`N=65,536`), and paired 1 KiB SM3 GPU-vs-8-thread OpenSSL 3 crossover at **`N=256–512`** on an Intel Core Ultra 7 265K host.
- **12-GPU Matrix & Offline Dashboard**: 360 verified Tier-1/Tier-2 rows across 12 NVIDIA GPUs (`sm_86`, `sm_89`, `sm_100`, `sm_120`; unchanged Tier-1 CUDA kernels from `v12.0`) · **[Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)** · [Matrix CSV](benchmarks/results/guomi_v12_gpu_matrix.csv).

---

## 1. Quick Start

```bash
# 1. Verified GPU build (RTX 5060 Ti / sm_120 with CUDA 13.2.78)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc
cmake --build build -j$(nproc)

#    (Or on Ada sm_89 with CUDA 12.9.86: pass -DCMAKE_CUDA_ARCHITECTURES=89)
#    (Omitting -DCMAKE_CUDA_ARCHITECTURES defaults to 80;86;89;90 on CUDA <13.0
#     and 80;86;89;90;100;120 on CUDA >=13.0.)

# 2. Run CTest verification suite (cpu_smoke, compliance_all, integration_demo)
ctest --test-dir build --output-on-failure

# 3. Benchmarks with optional structured JSONL logging
./build/bench_all --runs 10 --json bench_all.jsonl
./build/bench_e2e --runs 10 --json bench_e2e.jsonl
./build/bench_e2e --cold sm2_keygen   # fresh-process cold start: sm3|sm4_ctr|sm4_ecb|sm2_keygen|sm9_{ibs,ibe,ka}_keygen
python3 scripts/compare_baselines.py --jsonl bench_all.jsonl --gpu-short "RTX 5060 Ti"

# 4. CPU-only reference build (zero CUDA dependency)
cmake -B build_cpu -DGUOMI_ENABLE_CUDA=OFF
cmake --build build_cpu -j$(nproc)
ctest --test-dir build_cpu --output-on-failure

# 5. (Optional) GmSSL 3.x interop (20 checks) & OpenSSL 3 paired CPU-vs-GPU crossover
cmake -B build -DGUOMI_GMSSL_DIR=/path/to/GmSSL -DGUOMI_BUILD_CROSSOVER_BENCH=ON
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
OMP_PROC_BIND=true OMP_PLACES="{0}:8:1" OMP_WAIT_POLICY=ACTIVE \
  ./build/bench_crossover --mode paired_sm3 --threads 8 --reps 11 --csv paired_sm3.csv
./build/bench_crossover --mode batch_sweep --reps 31 --csv batch_sweep.csv
```

---

## 2. Benchmarks & Methodology

Results are strictly separated across three measurement tiers:
- **Tier 1 (`bench_all`)**: Device-resident raw kernel throughput (no PCIe H2D/D2H; precomputed tables built before timing and reported separately).
- **Tier 2 (`bench_all`)**: Device-resident full standard flows (full SM3 padding, full SM9 `H1/H2/KDF`; separating cached public points from timed from-ID `Full H1+P/QB`).
- **Tier 3 (`bench_e2e`, `bench_crossover`)**: Host-to-host public C++17 API calls including PCIe H2D/D2H transfers, synchronization, and OS CSPRNG where applicable. Public API calls retain **zero persistent multi-GB benchmark tables across calls** (SM2 uses a 15.94 KiB compile-time comb table; SM9 allocates small transient per-call tables when `n >= 16/32` and frees them before returning). Input distinctness assertions, CPU reference cross-checks, and tamper-rejection checks execute strictly **outside** the timed window; DER encoding/decoding is timed only on explicit `+DER` / `DER+` rows.

### 2.1 RTX 5060 Ti Tier 3: Host-to-Host Public API (`v12.2`, 10 Steady Runs, Monotonic `steady_clock`)

| End-to-End Workload (Public API) | Batch Size ($N$) | Median / p95 (ms) | Amortized (µs/item) | Single-Item $N=1$ (µs) | Steady Throughput | CV |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **SM3 Full Padded** (`hash_messages_batch_cuda`) | `65,536 × 1 KiB` | `4.89 / 5.79` | `0.077` | `79.6` | **106.84 Gb/s** | `5.98%` |
| **SM4-CTR128** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M blk) | `9.67 / 9.83` | `0.0023` | `53.7` *(1 KiB)* | **55.65 Gb/s** | `0.99%` |
| **SM4-ECB** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M blk) | `9.57 / 9.75` | `0.0023` | `53.9` *(1 KiB)* | **55.98 Gb/s** | `0.68%` |
| **SM2 Msg Sign 64B (raw)** (`sign_messages_batch_cuda`) | `4,096 × 64 B` | `0.59 / 0.60` | `0.144` | `294.7` | **6,957,742 op/s** | `0.91%` |
| **SM2 Msg Verify 64B (raw)** (`verify_messages_batch_cuda`) | `4,096 × 64 B` | `0.89 / 0.92` | `0.218` | `755.9` | **4,577,001 op/s** | `1.24%` |
| **SM2 Msg Sign + DER** | `4,096 × 64 B` | `0.70 / 0.71` | `0.172` | `294.1` | **5,825,833 op/s** | `0.90%` |
| **SM2 DER + Msg Verify** | `4,096 × 64 B` | `0.93 / 0.94` | `0.228` | `757.3` | **4,393,849 op/s** | `0.51%` |
| **SM9-IBS KeyGen** | `1,024` distinct IDs | `1.16 / 1.17` | `1.134` | `694.5` | **882,069 op/s** | `0.48%` |
| **SM9-IBS Sign** | `1,024 × 64 B` | `8.67 / 8.70` | `8.471` | `9,444` | **118,055 op/s** | `0.13%` |
| **SM9-IBS Verify** *(incl. $G_2$ check)* | `1,024 × 64 B` | `14.50 / 14.59` | `14.178` | `15,373` | **70,534 op/s** | `0.29%` |
| **SM9-IBE KEM Encap** | `1,024` (32B key) | `9.00 / 9.03` | `8.791` | `9,515` | **113,755 op/s** | `0.19%` |
| **SM9-IBE KEM Decap** *(incl. $G_2$ check)* | `1,024` (32B key) | `5.82 / 5.83` | `5.683` | `5,913` | **175,956 op/s** | `0.09%` |
| **SM9-KA MsgExch** | `1,024` distinct IDs | `1.74 / 1.75` | `1.701` | `1,237` | **587,833 op/s** | `0.11%` |
| **SM9-KA SessionKey (Init / Resp, $G_2$)** | `1,024` (32B key) | `16.95 / 16.81` | `16.53 / 16.41` | `17.1 / 17.4 ms` | **60,484 / 60,931 op/s** | `0.70 / 0.10%` |

- **Fresh-Process Cold Starts (`./build/bench_e2e --cold <op>`, incl. CUDA context init, all PASS)**: `sm3` `85.87 ms` · `sm4_ctr` `86.98 ms` · `sm4_ecb` `85.88 ms` · `sm2_keygen` `94.06 ms` · `sm9_ibs_keygen` `115.92 ms` · `sm9_ibe_keygen` `120.77 ms` · `sm9_ka_keygen` `117.46 ms`.
- **Paired CPU-vs-GPU SM3 Crossover (`bench_crossover --mode paired_sm3`, 33 randomized trials on RTX 5060 Ti + Intel Core Ultra 7 265K, 8 pinned P-cores, `OMP_WAIT_POLICY=ACTIVE`, OpenSSL 3.0.13)**: 8-thread OpenSSL is faster for `N <= 256` (`67.5 µs` vs `112.9 µs` at `N=256`, GPU wins `0/33`); crossover occurs at `N=256–512` (`132.2 µs` GPU vs `137.9 µs` CPU at `N=512`, GPU wins `30/33`); at `N=1,024`, GPU wins `33/33` (`164.3 µs` vs `279.5 µs`, `1.70×`), peaking at `3.88×` (`N=8,192`) and `2.82×` vs 8-thread CPU (`21.2×` vs 1-thread CPU) at `N=65,536`. Raw CSV: [`benchmarks/results/v12_2_paired_sm3_5060ti.csv`](benchmarks/results/v12_2_paired_sm3_5060ti.csv).

### 2.2 Tier-1 Comparisons on RTX 3080 (10 GB, `sm_86`, 68 SMs)

The GAPS paper (*Cybersecurity* 2024, Table 3–4) evaluated SM9 primitives on an **RTX 3080 (10 GB, 68 SMs)**. On a 10 GB RTX 3080 (`< 11 GiB` VRAM), OpenSMX automatically executes **`G1 w=22`** (705 MiB), **`G2 w=22`** (768 MiB), **`GT25`** (4.51 GiB), and **`SM3 Multi-Block (425 MiB)`** (`68 × 1,280 × 5 × 1,024 B`). Table below separates **published literature values on the same GPU model** (GAPS Table 4) from **open-source baselines compiled and executed on the same RTX 3080 instance**:

| Tier-1 Operator (Actual RTX 3080 Path) | Reference Baseline (Scope) | **OpenSMX Measured (RTX 3080)** | Ratio | Latency (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SM9 Pairing `e(P1, P2)`** *(Coop3)* | 158,991.15 op/s *(GAPS T4, literature)* | **940,585 op/s** | **5.92×** | 222.09 | 0.340% |
| **SM9 G1 PM (GLV)** | 2,585,630.99 op/s *(GAPS T4, literature)* | **15,526,108 op/s** | **6.00×** | 26.91 | 0.098% |
| **SM9 G1 fixed PM (`w=22`, 705 MiB)** | 26,870,530.82 op/s *(GAPS T4, literature)* | **200,795,759 op/s** | **7.47×** | 11.79 | 1.468% |
| **SM9 G2 PM (GLS)** | 633,402.68 op/s *(GAPS T4, literature)* | **5,748,410 op/s** | **9.08×** | 72.68 | 0.047% |
| **SM9 G2 fixed PM (`w=22`, 768 MiB)** | 5,189,675.14 op/s *(GAPS T4, literature)* | **65,078,013 op/s** | **12.54×** | 27.82 | 3.319% |
| **SM9 GT Exp (GLS)** | 313,821.32 op/s *(GAPS T4, literature)* | **4,116,273 op/s** | **13.12×** | 50.75 | 0.347% |
| **SM9 GT fixed Exp (`GT25`, 4.51 GiB)** | 936,094.84 op/s *(GAPS T4, literature)* | **29,524,239 op/s** | **31.54×** | 30.66 | 0.516% |
| **SM2 Digest Sign (`w=24`, 5.00 GiB)** | 8,211,450.5 op/s *(gECC, same GPU)* | **296,674,005 op/s** | **36.13×** | 15.02 | 0.063% |
| **SM2 Fixed PMul (`w=24`)** | 8,279,557.5 op/s *(gECC, same GPU)* | **289,285,366 op/s** | **34.94×** | 15.41 | 0.071% |
| **SM2 Verify (`0-inv`)** | 3,081,098.4 op/s *(gECC, same GPU)* | **11,604,556 op/s** | **3.77×** | 48.00 | 0.722% |
| **SM2 Unknown PMul** | 4,615,493.8 op/s *(gECC, same GPU)* | **12,172,924 op/s** | **2.64×** | 91.52 | 0.331% |
| **SM3 Multi-Block (425 MiB)** | 252.01 Gbps *(firefrogliu, same GPU)* | **3,075.08 Gbps** | **12.20×** | 1.159 | 0.074% |
| **SM3 64B Block (64 MiB)** | 252.01 Gbps *(firefrogliu, same GPU)* | **2,700.51 Gbps** | **10.72×** | 0.199 | 0.566% |
| **SM4-CTR (0-BC 32KB)** | 1,203.32 Gbps *(caixianzhang CTR, same GPU)* | **1,763.24 Gbps** | **1.47×** | 0.526 | 0.107% |

> **Scope Notes**: (1) Tier-1 SM2 digest signing uses pre-generated device digests/nonces, a 5.00 GiB (5,124 MiB) `w=24` fixed table, and reused key-dependent inverses (see Section 2.1 for host-to-host message signing). (2) `caixianzhang/SM4-GCM` was benchmarked on its shared-memory SM4-CTR kernel (without GHASH). (3) Literature comparisons against GAPS Table 4 remain subject to differences in batching, table sizing, and GPU clocks.

### 2.3 RTX 5060 Ti Tier-1/Tier-2 Throughput & Empirical Roofline Reference (`v12.2`)

On our 16 GB RTX 5060 Ti (`sm_120`, CUDA 13.2.78), `bench_all --runs 10 --json benchmarks/results/v12_2_bench_all_5060ti.jsonl` executes `G1-w26` (8,625 MiB / 8.42 GiB), `G2-w26+J12` (11,795 MiB / 11.52 GiB), `GT26J` (14,237 MiB / 13.90 GiB), and 360 MiB SM3 Multi-Block, reproducing our `v12.0` matrix within `<= 0.51%` across all 30 operators (e.g., SM2 Sign `263.7M op/s`, SM2 Verify `11.28M op/s`, SM3 Multi-Block `2,836.4 Gbps`, SM4-CTR BS32 `1,493.9 Gbps`, SM9 Pairing `1.469M op/s`, G2 fixed PM `69.10M op/s`, GT fixed Exp `33.82M op/s`).

> **Empirical Roofline Note**: Earlier `v12.0` docs summarized a 24-operator selected subset against a custom empirical hardware roofline (`95.35%` mean on RTX 5060 Ti, excluding 6 of the 30 matrix rows: `SM3 Full-Msg Padded`, `SM4-CTR 0-BC`, `SM4-ECB BS32`, and the 3 `Full H1` SM9 rows). Note that revising the G2 PM calibration from `20.38e9 / 3,785` (`5.384M`) to `21.50e9 / 3,648` (`5.894M`) raised that nominal ceiling by `+9.46%`, so the roofline is best viewed as an internal engineering diagnostic rather than an external benchmark metric.

---

## 3. Single-GPU Measurements Across 12 NVIDIA GPU Models (`sm_86`–`sm_120`)

- **Full Dataset & Offline Dashboard**: **[Live Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)** · [360-Row Matrix CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [`docs/index.html`](docs/index.html)
- **Measurement Scope**: Collected on `v12.0` (identical Tier-1 CUDA kernels to `v12.2`) across 7 bare-metal machines and 5 cloud instances (`360/360` verified rows). Per-SM throughput varies by `1.21×–1.31×` across `sm_120` cards due to boost clocks, power limits, and memory bandwidth, and cross-host RTX 4090 retests showed ~9–13% spread on DRAM-bandwidth-bound kernels alongside +2–5% on compute-bound kernels.

| GPU Model | Environment | Arch / SMs / VRAM | SM3 Multi (same GPU) | SM4 Best (same GPU) | SM2 Digest Sign (same GPU) | SM2 Verify (same GPU) | SM9 Pairing | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | Vast.ai (340W) | `sm_86` · 68 · 10GB | **3,075.1 Gbps** (12.20×) | **1,763.2 Gbps** (1.47×) | **296.7M** (36.1×) | **11.60M** (3.77×) | **0.94M** (5.92× vs GAPS T4) | **0.91M** / `0.89M` |
| **RTX 4060 Ti** | Bare-Metal | `sm_89` · 34 · 8GB | **2,021.6 Gbps** (8.86×) | **995.9 Gbps** (1.16×) | **150.4M** (29.6×) | **7.38M** (4.11×) | **0.96M** | **0.90M** / `0.88M` |
| **RTX 4070 SUPER** | Bare-Metal | `sm_89` · 56 · 12GB | **3,227.1 Gbps** (9.09×) | **1,665.2 Gbps** (1.13×) | **274.0M** (27.1×) | **14.34M** (4.28×) | **1.84M** | **1.74M** / `1.70M` |
| **RTX 4080 SUPER** | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,805.1 Gbps** (9.93×) | **2,424.5 Gbps** (1.22×) | **362.6M** (26.1×) | **20.40M** (4.46×) | **2.55M** | **2.43M** / `2.36M` |
| **RTX 4090** | Bare-Metal | `sm_89` · 128 · 24GB | **6,813.9 Gbps** (12.30×) | **3,597.9 Gbps** (1.17×) | **537.9M** (32.1×) | **29.10M** (4.34×) | **3.80M** | **3.62M** / `3.50M` |
| **RTX 5060** | Bare-Metal | `sm_120` · 30 · 8GB | **2,146.7 Gbps** (7.17×) | **1,231.2 Gbps** (1.61×) | **224.0M** (39.9×) | **8.99M** (4.30×) | **1.18M** | **1.11M** / `1.08M` |
| **RTX 5060 Ti** | Bare-Metal | `sm_120` · 36 · 16GB | **2,843.1 Gbps** (8.12×) | **1,494.5 Gbps** (1.60×) | **265.0M** (35.7×) | **11.28M** (4.46×) | **1.47M** | **1.40M** / `1.36M` |
| **RTX 5070** | Vast.ai (200W) | `sm_120` · 48 · 12GB | **3,755.0 Gbps** (6.52×) | **2,056.6 Gbps** (1.63×) | **379.0M** (37.5×) | **15.21M** (4.16×) | **1.97M** | **1.87M** / `1.82M` |
| **RTX 5070 Ti** | Bare-Metal | `sm_120` · 70 · 16GB | **5,234.5 Gbps** (9.68×) | **2,813.2 Gbps** (1.62×) | **491.0M** (39.2×) | **20.89M** (4.68×) | **2.73M** | **2.57M** / `2.49M` |
| **RTX 5080** | Bare-Metal | `sm_120` · 84 · 16GB | **5,764.1 Gbps** (8.94×) | **3,221.6 Gbps** (1.56×) | **523.3M** (37.0×) | **23.56M** (4.84×) | **3.05M** | **2.85M** / `2.78M` |
| **RTX 5090** | Vast.ai (600W) | `sm_120` · 170 · 32GB | **11,066.4 Gbps** (11.98×) | **5,734.3 Gbps** (1.71×) | **1,022.2M** (40.8×) | **43.64M** (5.16×) | **5.61M** | **5.44M** / `5.13M` |
| **B200** | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,222.1 Gbps** (2.47×) | **4,648.1 Gbps** (1.81×) | **751.9M** (28.1×) | **24.03M** (2.99×) | **3.45M** | **3.29M** / `3.20M` |

---

## 4. Public C++ API, Backend Capability Matrix & Scope

### 4.1 Backend Capability Matrix

| Backend | Build Configuration | Callable Operations | Automated Verification | Status |
| :--- | :--- | :--- | :--- | :---: |
| `cuda` | `-DGUOMI_ENABLE_CUDA=ON` | Full SM2, SM3, SM4 (`CTR128`/`CTR32`, `ECB`), SM9 (`H1`, IBS, IBE-KEM, KA) batch APIs | `test_all` (37 checks), `demo_guomi`, `test_gmssl_interop` (20 checks) | **Implemented** |
| `cpu` | Always compiled (`ON`/`OFF`) | `sm3_cpu`, `sm4_set_key_cpu`, `sm4_ecb_block_cpu`, `sm4_ctr_init`, SM2 `compute_za_cpu`, `compute_msg_digest_cpu`, strict DER codecs | `test_cpu_smoke` (CTest) | **Reference Helpers** |
| `opencl` | Stub compiled | `is_available()` returns `false` | Stub probe in `test_all` | Planned |
| `kuda` | Stub compiled (`main`); experimental branch `KUDA` | `is_available()` returns `false` on `main` | Stub probe in `test_all` | Planned |

### 4.2 Safety Contracts & Known Limitations

- **Secret Zeroization**: Ephemeral host nonces (`h_k`, `h_r`), SM4 round keys (`rk_arg`), and device secret buffers (`CudaBuffer(..., true)`) are wrapped in RAII guards (`SecureZeroGuard`, `SecureByteVector`) so secrets are wiped on every normal and error exit path.
- **SM4 Streaming Atomicity & Concurrency**: Independent threads may concurrently operate on distinct `Sm4CtrState` instances; sharing a single `Sm4CtrState` requires external locking. On any argument error, counter overflow, or pre-D2H CUDA error, `sm4_ctr_crypt_cuda` leaves both `Sm4CtrState` and `out` (including in-place `in == out`) unmodified.
- **Side-Channel & Protocol Scope**: While `divsteps2` implements constant-time modular inversion, SM2 comb-table indexing and general GPU kernel execution have **not** been formally audited for constant-time execution or physical side-channel resistance. SM4-GCM/CCM (needed for full RFC 8998 TLS 1.3) and SM2 key exchange are not yet implemented.

---

## 5. License, Citation & References

- **License**: Released under the standard **[MIT License](LICENSE.txt)** (identical copy in [`LICENSE`](LICENSE)).
- **Recommended Citation**: If you use OpenSMX (`guomi-gpu`) in academic work or benchmarks, please cite this repository (`https://github.com/lcy1317/guomi-gpu`, release `v12.2`).

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Q. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO 22(3), Article 84, pp. 84:1–84:27 (2025). https://doi.org/10.1145/3736176
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES 2019(3), 340–398 (2019).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation 82(281), 555–579 (2013); K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO 2003, pp. 349–365.
5. Chinese National Standards: **GB/T 32905-2016** (SM3) · **GB/T 32907-2016** (SM4) · **GB/T 17964-2021** (Block Cipher Modes) · **GB/T 32918.2-2016** (SM2 Digital Signature) · **GB/T 38635.2-2020** (SM9).
