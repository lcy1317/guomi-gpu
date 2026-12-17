# OpenSMX (`guomi-gpu`)

[简体中文](README.md) | **English**

C++17 and CUDA library for ISO/IEC- and GB/T-standardized ShangMi cryptographic primitives (**SM2 / SM3 / SM4 / SM9**), providing a CUDA GPU backend, always-compiled CPU reference helpers (`SM3`, `SM4` block/CTR init, `SM2` $Z_A$ and strict ITU-T X.690 DER codecs), and host-callable batch APIs (`OpenCL` / `KUDA` HAL stubs reserved and marked `[Planned]`).

- **Version**: `v12.3` (previous releases archived at tags [`v12.2`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.2), [`v12.1`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.1), and [`v12.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.0)) · **License**: [MIT License](LICENSE.txt) ([`LICENSE`](LICENSE))
- **Verified Toolchains**:
  - `sm_120` (RTX 5060 Ti, 16 GB): **CUDA 13.2.78** + GCC 13.3 + CMake ≥ 3.18
  - `sm_89` (RTX 4090, 24 GB): **CUDA 12.9.86** + CMake ≥ 3.18 *(Note: CUDA 12.9.86 `ptxas` crashes compiling `sm9_api_cuda.cu` for `sm_120`; accordingly, default CMake selects `80;86;89;90` on CUDA `< 13.0` and `80;86;89;90;100;120` on CUDA `>= 13.0` unless `-DCMAKE_CUDA_ARCHITECTURES` is passed explicitly.)*
  - CPU-only (`-DGUOMI_ENABLE_CUDA=OFF`): links cleanly without the CUDA Toolkit and runs `cpu_smoke` and `baseline_comparator_controls` via CTest.
- **Compliance & Cross-Library Verification**: A CUDA build registers `cpu_smoke`, `baseline_comparator_controls` (13 negative/scope controls), `compliance_all`, and `integration_demo` in CTest by default; enabling optional suites adds `gmssl_interop` (`20` protocol interoperability, encoding, and rejection checks against [GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d)) and `openssl_diff` (independent OpenSSL 3.x differential suite across SM2, SM3, SM4, and SM9 $H_1$). Inside `compliance_all` (`test_all`), `37` internal checks execute (`7` SM2 + `5` SM3 + `8` SM4 + `17` SM9, including `2` VRAM-gated SM9 fixed-base table checks that explicitly report `PASS`/`SKIP`/`FAIL` tallies).
- **Host-to-Host Tier-3 Summary (RTX 5060 Ti, `v12.3`, 3-process median)**: **`6.77M op/s`** SM2 64B message signing (range `6.35M–6.79M`, `N=4,096`, `0.60 ms` median batch, `297.1 µs` at `N=1`), **`4.56M op/s`** SM2 verification, **`84.79 Gb/s`** padded 1 KiB SM3 (range `83.38–101.43 Gb/s`, `N=65,536`), and paired 1 KiB SM3 GPU-vs-8-thread OpenSSL 3 first median crossover at **`N=256–512`** on an Intel Core Ultra 7 265K host.
- **12-GPU Archived Matrix & Offline Dashboard**: 360 archived rows from `v12.0` (`204` Tier-1 primitive rows + `156` Tier-2 device-resident scheme rows across 12 NVIDIA GPUs, `sm_86`–`sm_120`) · **[Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)** · [Matrix CSV](benchmarks/results/guomi_v12_gpu_matrix.csv).

---

## 1. Quick Start

```bash
# 1. Verified GPU build (RTX 5060 Ti / sm_120 with CUDA 13.2.78)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc
cmake --build build -j$(nproc)

#    (On Ada sm_89 with CUDA 12.9.86: pass -DCMAKE_CUDA_ARCHITECTURES=89;
#     omitting -DCMAKE_CUDA_ARCHITECTURES defaults to 80;86;89;90 on CUDA <13.0
#     and 80;86;89;90;100;120 on CUDA >=13.0.)

# 2. Run CTest verification suite
ctest --test-dir build --output-on-failure

# 3. Benchmarks with structured JSONL logging (verification runs BEFORE JSONL commit;
#    non-zero exit on any verification mismatch or write/flush/close error)
./build/bench_all --runs 10 --json bench_all.jsonl
./build/bench_e2e --runs 10 --json bench_e2e.jsonl
./build/bench_e2e --cold sm2_keygen --json cold.jsonl  # sm3|sm4_ctr|sm4_ecb|sm2_keygen|sm9_{ibs,ibe,ka}_keygen
python3 scripts/compare_baselines.py --jsonl bench_all.jsonl --gpu-short "RTX 5060 Ti"

# 4. CPU-only reference build (zero CUDA dependency)
cmake -B build_cpu -DGUOMI_ENABLE_CUDA=OFF
cmake --build build_cpu -j$(nproc)
ctest --test-dir build_cpu --output-on-failure

# 5. (Optional) GmSSL 3.x interop, OpenSSL 3 differential test & 3-process paired SM3 crossover
#    Note: If Conda/venv injects older OpenSSL 1.1.x headers on PATH, configure in a fresh
#    build directory with a clean system PATH (CMake probes EVP_MD_fetch at configure time):
#    env -i PATH=/usr/bin:/bin:/usr/local/cuda-13.2/bin HOME="$HOME" \
cmake -B build_ext -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DGUOMI_GMSSL_DIR=/path/to/GmSSL \
      -DGUOMI_BUILD_CROSSOVER_BENCH=ON -DGUOMI_BUILD_OPENSSL_DIFF=ON
cmake --build build_ext -j$(nproc)
ctest --test-dir build_ext --output-on-failure

#    3-process paired SM3 crossover (1,287 rows; adjust OMP_PLACES core IDs to your host topology!)
export OMP_PROC_BIND=true OMP_PLACES="{0}:8:1" OMP_WAIT_POLICY=ACTIVE
./build_ext/bench_crossover --mode paired_sm3 --threads 8 --proc 1 --reps 11 --csv paired_sm3.csv
for p in 2 3; do
  ./build_ext/bench_crossover --mode paired_sm3 --threads 8 --proc "$p" --reps 11 \
    --csv paired_sm3.csv --append --no-header
done
python3 scripts/verify_paired_csv.py paired_sm3.csv

#    SM2 / SM9-IBS batch-latency sweep with per-call verification and raw sample CSV
./build_ext/bench_crossover --mode batch_sweep --reps 31 \
  --csv batch_sweep.csv --raw-csv batch_sweep_raw.csv
```

---

## 2. Benchmarks & Methodology

Results are separated across three measurement tiers:
- **Tier 1 (`bench_all`)**: Device-resident primitive throughput (no PCIe H2D/D2H; precomputed tables built before timing and reported separately).
- **Tier 2 (`bench_all`)**: Device-resident full standard flows (full SM3 padding, full SM9 `H1/H2/KDF`; separating cached public points from timed from-ID `Full H1+P/QB`).
- **Tier 3 (`bench_e2e`, `bench_crossover`)**: Host-to-host public C++17 API calls including PCIe H2D/D2H transfers, synchronization, and OS CSPRNG where applicable. Public API calls retain **zero persistent multi-GB benchmark tables across calls** (SM2 uses a 15.94 KiB compile-time comb table; SM9 allocates small transient per-call tables and frees them before return: IBS signing enables GT at `n >= 16`; IBS verification enables GT at `n >= 16` and P2 at `n >= 32`; IBE encapsulation enables GT at `n >= 16` and P1 at `n >= 32`). Verification executes strictly **outside** the timed window, and every JSONL record is committed **only after** verification completes, logging exact `verified`, `verify_method`, `n_checked`, `n_roundtrip_checked`, `tamper_checked`, and `includes_csprng`.

### 2.1 RTX 5060 Ti Tier 3: Host-to-Host Public API (`v12.3`, Median of 3 Independent Processes, 10 Steady Runs/Process)

All 90 per-process records (3 independent processes × 30 rows) are archived in [`benchmarks/results/v12_3_bench_e2e_5060ti.jsonl`](benchmarks/results/v12_3_bench_e2e_5060ti.jsonl). Throughput and amortized cost use each process's mean batch time; the `N=1` column reports median latency from a separate single-item workload. With 10 runs per process, nearest-rank p95 equals the sample maximum.

| End-to-End Workload (Public API) | Batch Size ($N$) | Med / p95 (ms) | Amort. (µs) | $N=1$ (µs) | 3-Proc Median Throughput (Range) | CV |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **SM3 Full Padded** (`hash_messages_batch_cuda`) | `65,536 × 1 KiB` | `6.30 / 6.51` | `0.097` | `79.4` | **84.79 Gb/s** *(83.38–101.43)* | `6.38%` |
| **SM4-CTR128** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M blk) | `11.44 / 11.64` | `0.0027` | `54.0` *(1 KiB)* | **46.68 Gb/s** *(46.51–53.72)* | `2.10%` |
| **SM4-ECB** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M blk) | `11.28 / 11.53` | `0.0027` | `53.3` *(1 KiB)* | **47.38 Gb/s** *(47.29–52.50)* | `1.40%` |
| **SM2 Msg Sign 64B (raw)** (`sign_messages_batch_cuda`) | `4,096 × 64 B` | `0.60 / 0.63` | `0.148` | `297.1` | **6.77M op/s** *(6.35M–6.79M)* | `1.77%` |
| **SM2 Msg Verify 64B (raw)** (`verify_messages_batch_cuda`) | `4,096 × 64 B` | `0.90 / 0.93` | `0.219` | `754.9` | **4.56M op/s** *(4.55M–4.56M)* | `1.49%` |
| **SM2 Msg Sign + DER** | `4,096 × 64 B` | `0.73 / 0.75` | `0.179` | `293.6` | **5.60M op/s** *(5.57M–5.68M)* | `1.25%` |
| **SM2 DER + Msg Verify** | `4,096 × 64 B` | `0.94 / 0.94` | `0.229` | `755.6` | **4.37M op/s** *(4.37M–4.38M)* | `0.39%` |
| **SM9-IBS KeyGen** | `1,024` distinct IDs | `1.16 / 1.18` | `1.137` | `693.0` | **879.8K op/s** *(877.3K–881.1K)* | `0.62%` |
| **SM9-IBS Sign** | `1,024 × 64 B` | `8.69 / 8.71` | `8.487` | `9,454.5` | **117.8K op/s** *(117.8K–117.9K)* | `0.11%` |
| **SM9-IBS Verify** *(incl. $G_2$ check)* | `1,024 × 64 B` | `14.50 / 14.63` | `14.174` | `15,343.4` | **70.6K op/s** *(70.5K–70.6K)* | `0.32%` |
| **SM9-IBE KEM Encap** | `1,024` (32B key) | `9.02 / 9.04` | `8.807` | `9,482.5` | **113.5K op/s** *(113.5K–113.6K)* | `0.15%` |
| **SM9-IBE KEM Decap** *(incl. $G_2$ check)* | `1,024` (32B key) | `5.82 / 5.85` | `5.686` | `5,915.5` | **175.9K op/s** *(175.8K–176.0K)* | `0.15%` |
| **SM9-KA MsgExch** | `1,024` distinct IDs | `1.74 / 1.75` | `1.702` | `1,238.1` | **587.4K op/s** *(586.5K–589.7K)* | `0.20%` |
| **SM9-KA SKeyGen (Initiator, $G_2$)** | `1,024` (32B key) | `16.99 / 17.16` | `16.555` | `17,150.2` | **60.4K op/s** *(60.3K–60.6K)* | `0.72%` |
| **SM9-KA SKeyGen (Responder, $G_2$)** | `1,024` (32B key) | `16.84 / 16.96` | `16.461` | `17,403.3` | **60.7K op/s** *(60.7K–60.8K)* | `0.28%` |

- **Fresh-Process Cold Starts (3 fresh processes per op, archived in [`benchmarks/results/v12_3_cold_5060ti.jsonl`](benchmarks/results/v12_3_cold_5060ti.jsonl), incl. CUDA context init, all PASS)**: `sm3` `87.54 ms` (`86.77–90.26`) · `sm4_ctr` `94.05 ms` (`91.58–94.28`) · `sm4_ecb` `93.41 ms` (`91.51–94.78`) · `sm2_keygen` `93.43 ms` (`92.49–104.58`) · `sm9_ibs_keygen` `120.81 ms` (`118.26–136.03`) · `sm9_ibe_keygen` `118.56 ms` (`118.36–119.83`) · `sm9_ka_keygen` `119.83 ms` (`118.19–120.22`).
- **Paired CPU-vs-GPU SM3 Crossover ([`benchmarks/results/v12_3_paired_sm3_5060ti.csv`](benchmarks/results/v12_3_paired_sm3_5060ti.csv), 1,287 rows = 3 processes × 13 batches × 11 reps × 3 methods on RTX 5060 Ti + Core Ultra 7 265K, 8 pinned P-cores `0–7`, `OMP_WAIT_POLICY=ACTIVE`, OpenSSL 3.0.13)**: Within each trial we divide CPU latency by GPU latency and report the median of the 33 paired ratios. 8-thread OpenSSL is faster for `N <= 256` (`68.8 µs` vs `114.5 µs` at `N=256`, GPU wins `0/33`); first median crossover occurs at **`N=256–512`** (`137.9 µs` GPU vs `148.0 µs` CPU at `N=512`, GPU wins `29/33`, median paired ratio `1.05×`); at `N >= 1,024`, GPU wins `33/33` (`1.61×` at `N=1,024`). The largest observed median paired speedup over 8-thread OpenSSL in this `v12.3` run was **`2.87×` at `N=8,192`** (`2.53×` vs 8-thread and `19.09×` vs 1-thread at `N=65,536`). Because pageable H2D transfers depend on host memory bandwidth and OS scheduling, SM3 T3 throughput on this host has spanned `83–107 Gb/s` across independent sessions.
- **Batch-Latency Sweep & SM9 Thresholds ([`benchmarks/results/v12_3_batch_sweep_5060ti.csv`](benchmarks/results/v12_3_batch_sweep_5060ti.csv) + raw per-call samples [`v12_3_batch_sweep_raw_5060ti.csv`](benchmarks/results/v12_3_batch_sweep_raw_5060ti.csv))**: SM2 64B signing rises from `297.2 µs` (`N=1`, p95 `307.3 µs`) to `596.2 µs` (`N=4,096`, p95 `604.1 µs`, `0.146 µs/msg` amortized). SM9-IBS signing drops from `10.19 ms` (`N=15`) to `8.54 ms` (`N=16`, `-16.2%`) upon activating the transient GT table at `n=16`, and remains flat across `N=31 -> 32` (`8.55 ms`).

### 2.2 Archived Tier-1 Comparisons on RTX 3080 (10 GB, `sm_86`, 68 SMs, `v12.0` Matrix)

The GAPS paper (*Cybersecurity* 2024, Table 3–4) evaluated SM9 primitives on an **RTX 3080 (10 GB, 68 SMs)**. On a 10 GB RTX 3080 (`< 11,264 MiB` total VRAM), OpenSMX automatically executes **`G1 w=22`** (705 MiB), **`G2 w=22`** (768 MiB), and **`GT25`** (4.51 GiB when `>= 6,500 MiB` = `6.35 GiB` free VRAM; otherwise `GT22`, 1.125 GiB). The table below comes from archived [`guomi_v12_gpu_matrix.csv`](benchmarks/results/guomi_v12_gpu_matrix.csv), separating **published literature values on the same GPU model** (GAPS Table 4) from **same-GPU measured open-source baselines**, and withholding ratios when workloads or cipher modes differ (such as 1 KiB `SM3 Multi-Block` vs raw 64B SM3 or `SM4-ECB` vs CTR):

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
| **SM3 64B Block (64 MiB)** | 252.01 Gbps *(firefrogliu 64B, same GPU)* | **2,700.51 Gbps** | **10.72×** | 0.199 | 0.566% |
| **SM3 Multi-Block (425 MiB)** | — *(1 KiB multi-block differs from 64B baseline)* | **3,075.08 Gbps** | — | 1.159 | 0.074% |
| **SM4-CTR (0-BC 32KB)** | 1,203.32 Gbps *(caixianzhang CTR, same GPU)* | **1,763.24 Gbps** | **1.47×** | 0.526 | 0.107% |

> **Scope Notes**: (1) Tier-1 SM2 digest signing uses pre-generated device digests/nonces, a 5.00 GiB (5,124 MiB) `w=24` fixed table, and reused key-dependent inverses (see Section 2.1 for host-to-host message signing). (2) `caixianzhang/SM4-GCM` was benchmarked on its shared-memory SM4-CTR kernel (without GHASH). (3) Historical third-party opponent commit hashes from the `v12.0` RTX 3080 campaign were not archived at that time; for fully replayable comparisons, use Section 2.1 and `bench_crossover`.

### 2.3 RTX 5060 Ti Tier-1/Tier-2 Rerun (`v12.3`)

On our 16 GB RTX 5060 Ti (`sm_120`, CUDA 13.2.78), `bench_all --runs 10 --json benchmarks/results/v12_3_bench_all_5060ti.jsonl` executes `G1-w26` (8,625 MiB / 8.42 GiB; threshold `>= 11,264 MiB` total VRAM), `G2-w26+J12` (11,795 MiB / 11.52 GiB; threshold `>= 13,200 MiB` / `12.89 GiB` free VRAM), `GT26J` (14,237 MiB / 13.90 GiB; threshold `>= 14,400 MiB` / `14.06 GiB` free VRAM), and 360 MiB SM3 Multi-Block, matching the archived `v12.0` matrix within `<= 0.84%` across all 30 common operators (e.g., SM2 Sign `266.5M op/s`, SM2 Verify `11.29M op/s`, SM3 Multi-Block `2,853.6 Gbps`, SM4-CTR BS32 `1,493.0 Gbps`, SM9 Pairing `1.476M op/s`, G2 fixed PM `69.42M op/s`, GT fixed Exp `34.00M op/s`).

---

## 3. Archived Single-GPU Measurements Across 12 NVIDIA GPU Models (`sm_86`–`sm_120`)

- **Full Dataset & Offline Dashboard**: **[Live Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)** · [360-Row Matrix CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [`docs/index.html`](docs/index.html)
- **Measurement Scope**: Archived from `v12.0` (`360` rows = `204` Tier-1 primitive rows + `156` Tier-2 device-resident scheme rows) across 7 bare-metal machines and 5 cloud instances. Per-SM throughput varies by `1.21×–1.31×` across `sm_120` cards due to boost clocks, power limits, and memory bandwidth, and cross-host RTX 4090 retests showed ~9–13% spread on DRAM-bandwidth-bound kernels alongside +2–5% on compute-bound kernels.

| GPU Model | Environment | Arch / SMs / VRAM | SM3 Multi | SM4-CTR Best | SM2 Digest Sign | SM2 Verify | SM9 Pairing | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | Vast.ai (340W) | `sm_86` · 68 · 10GB | **3,075.1 Gbps** | **1,763.2 Gbps** | **296.7M** | **11.60M** | **0.94M** | **0.91M** / `0.89M` |
| **RTX 4060 Ti** | Bare-Metal | `sm_89` · 34 · 8GB | **2,021.6 Gbps** | **995.9 Gbps** | **150.4M** | **7.38M** | **0.96M** | **0.90M** / `0.88M` |
| **RTX 4070 SUPER** | Bare-Metal | `sm_89` · 56 · 12GB | **3,227.1 Gbps** | **1,665.2 Gbps** | **274.0M** | **14.34M** | **1.84M** | **1.74M** / `1.70M` |
| **RTX 4080 SUPER** | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,805.1 Gbps** | **2,424.5 Gbps** | **362.6M** | **20.40M** | **2.55M** | **2.43M** / `2.36M` |
| **RTX 4090** | Bare-Metal | `sm_89` · 128 · 24GB | **6,813.9 Gbps** | **3,597.9 Gbps** | **537.9M** | **29.10M** | **3.80M** | **3.62M** / `3.50M` |
| **RTX 5060** | Bare-Metal | `sm_120` · 30 · 8GB | **2,146.7 Gbps** | **1,231.2 Gbps** | **224.0M** | **8.99M** | **1.18M** | **1.11M** / `1.08M` |
| **RTX 5060 Ti** | Bare-Metal | `sm_120` · 36 · 16GB | **2,843.1 Gbps** | **1,494.5 Gbps** | **265.0M** | **11.28M** | **1.47M** | **1.40M** / `1.36M` |
| **RTX 5070** | Vast.ai (200W) | `sm_120` · 48 · 12GB | **3,755.0 Gbps** | **2,056.6 Gbps** | **379.0M** | **15.21M** | **1.97M** | **1.87M** / `1.82M` |
| **RTX 5070 Ti** | Bare-Metal | `sm_120` · 70 · 16GB | **5,234.5 Gbps** | **2,813.2 Gbps** | **491.0M** | **20.89M** | **2.73M** | **2.57M** / `2.49M` |
| **RTX 5080** | Bare-Metal | `sm_120` · 84 · 16GB | **5,764.1 Gbps** | **3,221.6 Gbps** | **523.3M** | **23.56M** | **3.05M** | **2.85M** / `2.78M` |
| **RTX 5090** | Vast.ai (600W) | `sm_120` · 170 · 32GB | **11,066.4 Gbps** | **5,734.3 Gbps** | **1,022.2M** | **43.64M** | **5.61M** | **5.44M** / `5.13M` |
| **B200** | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,222.1 Gbps** | **4,648.1 Gbps** | **751.9M** | **24.03M** | **3.45M** | **3.29M** / `3.20M` |

---

## 4. Backend Capability Matrix, Standard Vectors & Safety Contracts

### 4.1 Backend Capability Matrix

| Backend | Build Configuration | Callable Operations | Automated Verification | Status |
| :--- | :--- | :--- | :--- | :---: |
| `cuda` | `-DGUOMI_ENABLE_CUDA=ON` | Full SM2, SM3, SM4 (`CTR128`/`CTR32`, `ECB`), SM9 (`H1`, IBS, IBE-KEM, KA) batch APIs | `test_all` (37 internal checks), `demo_guomi`, optional `gmssl_interop` (20 checks) & `openssl_diff` | **Implemented** |
| `cpu` | Always compiled (`ON`/`OFF`) | `sm3_cpu`, `sm4_set_key_cpu`, `sm4_ecb_block_cpu`, `sm4_ctr_init`, SM2 `compute_za_cpu[_checked]`, `compute_msg_digest_cpu[_checked]`, strict DER codecs | `test_cpu_smoke`, `baseline_comparator_controls` | **Reference Helpers** |
| `opencl` | Stub compiled | `is_available()` returns `false` | Stub probe in `test_all` | Planned |
| `kuda` | Stub compiled (`main`); experimental branch `KUDA` | `is_available()` returns `false` on `main` | Stub probe in `test_all` | Planned |

### 4.2 Test Vector Provenance, API Contracts & Known Limitations

- **Standard Test Vector Provenance**: SM3 uses **GB/T 32905-2016 Appendix A** Examples 1 (`"abc"`) and 2 (64B); SM4 uses **GB/T 32907-2016 Appendix A** Example 1 and the 1,000,000-iteration Example 2; SM2 uses **GB/T 32918.2-2016 / GB/T 32918.5-2017** (SM2P256V1 parameters and signature checks, cross-checked against OpenSSL 3 and GmSSL 3); SM9 uses **GB/T 38635.2-2020 / GM/T 0044.5-2016 Appendices A–D** (`e(P1, P2)`, `g = e(P1, P_pub_s)`, IBS, IBE-KEM, and KA reference vectors).
- **Buffer Ownership & Encoding Contracts**: Callers own and must allocate sufficient storage for all declared input spans and output arrays. SM2 public keys use raw 64-byte `x || y` (no `0x04` prefix), while SM9 $G_1$/$G_2$ points use `0x04`-prefixed 65-byte / 129-byte uncompressed encodings. DER-encoded SM2 signatures typically occupy 70–72 bytes (shorter when leading zeros are stripped under ITU-T X.690). SM9 `klen` accepts `1 <= klen <= INT_MAX` bounded by batch memory. `hash_messages_batch_cuda` checks required pointers, bit-length limits, and offset+length overflow; callers must ensure backing storage covers all declared spans. Always check call status before reading per-item validity flags.
- **Secret Zeroization & SM4 Atomicity**: Ephemeral host nonces, SM4 round keys, and device secret buffers are wrapped in RAII guards (`SecureZeroGuard`, `SecureByteVector`, `CudaBuffer(..., true)`) so secrets are wiped on normal and error exits. Distinct `Sm4CtrState` instances are thread-safe; on invalid arguments, counter overflow, or pre-D2H CUDA errors, `sm4_ctr_crypt_cuda` leaves both `Sm4CtrState` and `out` (including in-place `in == out`) unmodified.
- **Side-Channel & Protocol Scope**: General GPU kernel execution and SM2 comb-table indexing have **not** been formally evaluated for constant-time execution or physical side-channel resistance. Authenticated SM4-GCM/CCM (needed for full RFC 8998 TLS 1.3) and SM2 key exchange are not yet implemented.

---

## 5. License, Citation & References

- **License**: Released under the standard **[MIT License](LICENSE.txt)** (identical copy in [`LICENSE`](LICENSE)).
- **Recommended Citation**: If you use OpenSMX (`guomi-gpu`) in academic work or benchmarks, please cite this repository (`https://github.com/lcy1317/guomi-gpu`, release `v12.3`).

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Q. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO 22(3), Article 84, pp. 84:1–84:27 (2025). https://doi.org/10.1145/3736176
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES 2019(3), 340–398 (2019).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation 82(281), 555–579 (2013); K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO 2003, pp. 349–365.
5. Chinese National Standards: **GB/T 32905-2016** (SM3) · **GB/T 32907-2016** (SM4) · **GB/T 17964-2021** (Block Cipher Modes) · **GB/T 32918.2-2016 / 32918.5-2017** (SM2 Digital Signature) · **GB/T 38635.2-2020 / GM/T 0044.5-2016** (SM9).
