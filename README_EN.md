# OpenSMX (`guomi-gpu`)

[简体中文](README.md) | **English**

Modular C++17, C99, and CUDA batch cryptography library for ISO/IEC- and GB/T-standardized ShangMi algorithms (**SM2 / SM3 / SM4 / SM9**), featuring independently buildable per-algorithm components, standard CMake installation (`find_package(OpenSMX)`, `pkg-config`), a stable C99 ABI (`OpenSMX::c_api`), reusable multi-stream GPU workspaces (`GpuWorkspace`), a per-machine calibrated CPU/GPU dynamic dispatcher (`DynamicDispatcher`), and always-available CPU reference implementations (Huawei Ascend **910B2 / CANN** support is maintained on the dedicated [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) branch; MetaX **C550 / MACA** support is maintained on the dedicated [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) branch; `OpenCL` / `KUDA` HAL stubs remain reserved on `main` and marked `[Planned]`).

- **Version**: `v13.1.1` (modular engineering release: independently buildable components `OpenSMX::{core,sm2,sm3,sm4,sm9,c_api,opensmx}`, standard `cmake --install` / `find_package(OpenSMX 13.1)` / relocatable `pkg-config` exports, `49/49` installed C++ runtime declarations and `54/54` stable C99 ABI (`SOVERSION 1`) verified linkable, reusable multi-stream `GpuWorkspace` & async execution APIs, SM2 DER-to-bitmap batch verification, SM9 persistent master-public-key table caching, `DynamicDispatcher` with real CPU P95 & execution-path provenance + `opensmx_calibrate` CLI, paired `bench_workspace` runner, and multi-stream stability soak tests; previous releases archived at tags [`v13.1`](https://github.com/lcy1317/guomi-gpu/releases/tag/v13.1), [`v13.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v13.0), [`v12.5`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.5), down to [`v12.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.0)) · **License**: [MIT License](LICENSE.txt) ([`LICENSE`](LICENSE))
- **Verified Toolchains**:
  - `sm_120` (RTX 5060 Ti, 16 GB): **CUDA 13.2.78** + GCC 13.3 + CMake ≥ 3.18
  - `sm_89` (RTX 4090, 24 GB): **CUDA 12.9.86** + CMake ≥ 3.18 *(Note: CUDA 12.9.86 `ptxas` crashes compiling `sm9_api_cuda.cu` for `sm_120`; accordingly, default CMake selects `80;86;89;90` on CUDA `< 13.0` and `80;86;89;90;100;120` on CUDA `>= 13.0` unless `-DCMAKE_CUDA_ARCHITECTURES` is passed explicitly.)*
  - CPU-only (`-DGUOMI_ENABLE_CUDA=OFF`): links cleanly without the CUDA Toolkit and passes `cpu_smoke`, `v13_engineering`, and `baseline_comparator_controls` via CTest.
  - Huawei Ascend `dav-2201` (Ascend 910B2, 64 GiB HBM2e, dedicated [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) branch): **CANN 9.0.0** + `bisheng` + GCC 12.3.1 (openEuler 24.03 `aarch64`).
  - MetaX `xcore1002` (MetaX C550, 64 GiB HBM2e, dedicated [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) branch): **MACA 3.10.2** (`mxcc` `-offload-arch native`) + GCC 13.3 + Ninja (Ubuntu Linux `x86_64`). Default `main` remains a zero-CANN/zero-MACA native CUDA/CPU build.
- **Modular Packaging, Multi-Stream Reuse & Verification (`v13.1`)**:
  - **Independent Builds & 100% Linkable Installed Headers**: Building SM3-only (`-DGUOMI_ENABLE_SM3=ON -DGUOMI_ENABLE_SM2=OFF -DGUOMI_ENABLE_SM4=OFF -DGUOMI_ENABLE_SM9=OFF`) produces ~**`401 KiB`** (`libopensmx_core.a` + `libopensmx_sm3.a`) with **zero** SM2/SM4/SM9 or benchmark symbols verified via `nm`. [`tests/test_consumer_install.py`](tests/test_consumer_install.py) verifies all **`49/49`** non-inline declarations in installed `sm2.h`/`sm3.h`/`sm4.h`/`sm9.h` link cleanly, and verifies `libopensmx_c.so` exports an exact **`54/54`** match against installed `opensmx_c.h` with 0 leaked C++ symbols.
  - **Reusable Multi-Stream Workspace & Persistent Caching ([`benchmarks/results/v13_1_workspace_5060ti.csv`](benchmarks/results/v13_1_workspace_5060ti.csv), `bench_workspace`, 8 interleaved blocks, full per-call output verification)**: `GpuWorkspace` (dedicated `cudaStreamNonBlocking` per workspace + grow-only 256B-aligned device/pinned-host arenas + cached SM9 `P_pub_s`/`P_pub_e` tables, zero global `cudaDeviceSynchronize()`) yields on RTX 5060 Ti: SM3 (`N=1024 × 1 KiB`) **`1.49×`** single-stream (`199.1 -> 133.7 µs/batch`) and **`3.74×`** 4-stream (`6.04M -> 22.59M op/s`; note that multi-stream SM3 concurrency depends on host memory/PCIe topology and varies across platforms); SM9-IBS verify (`N=64`) **`2.11×`** single-stream (`14.61 -> 6.94 ms/batch`) and **`8.45×`** 4-stream (`4,383 -> 37,055 op/s`), reproducing persistent MPK cache gains reliably across machines. The local calibration profile is archived in [`benchmarks/results/v13_1_calibration_5060ti.json`](benchmarks/results/v13_1_calibration_5060ti.json).
  - **Compliance, Cross-Library & Stability Verification**: A full CUDA build registers `cpu_smoke`, `v13_engineering` (including 70 µs P95/provenance dispatch controls, malformed CSV/JSON rejection, and cross-machine metadata checks), `compliance_all` (`37` internal checks), `v13_stability_soak` (15s 4-stream soak completing `6,021` fully verified SM3+SM4+SM2+SM9 cycles at `p50 10.15 ms / p99 10.50 ms` with `0` steady-state workspace pool allocs, `0 bytes` sampled free VRAM net drop, and 16-lifecycle create/destroy churn check; exits `77` = CTest `Skipped` when no GPU is visible), `integration_demo`, and `baseline_comparator_controls` (41 integrity checks including Tier-1 payload-byte semantics); optional targets add `gmssl_interop` ([GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d), `20` checks) and `openssl_diff` (OpenSSL 3.x differential suite).
- **Host-to-Host Tier-3 Summary (RTX 5060 Ti, `v13.1`, 3-process median)**: **`6.88M op/s`** SM2 64B message signing (range `6.86M–6.90M`, `N=4,096`, `0.60 ms` median batch, `294.0 µs` at `N=1`), **`4.58M op/s`** SM2 verification, **`107.30 Gb/s`** padded 1 KiB SM3 (range `106.45–109.75 Gb/s`, `N=65,536`), and paired 1 KiB SM3 GPU-vs-8-thread OpenSSL 3 first median crossover at **`N=256–512`** (`33/33` GPU wins at `N=512`) peaking at **`4.22×`** (`N=16,384`) on an Intel Core Ultra 7 265K host.
- **14-Accelerator Matrix & Dual-Frontend Dashboard**: 360 verified rows across 12 NVIDIA GPUs (`sm_86`–`sm_120`; `204` Tier-1 primitive rows + `156` Tier-2 device-resident scheme rows, **all 12 GPUs freshly measured on `v13.1`**), **Huawei Ascend 910B2** (24 verified 10-run rows on the dedicated `CANN` branch, utilizing only the 48 AIV vector cores with 0% AIC matrix-core usage, **95.49%** 48-AIV empirical roofline mean), and **MetaX C550** (30 verified 10-run rows on the dedicated `MACA` branch, **95.02%** 24-operator first-principles silicon roofline mean — **14 accelerators / 414 verified rows** in the interactive dashboard) · **[Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)** · [NVIDIA 12-GPU Matrix CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [Ascend 910B2 Report (`CANN` branch)](https://github.com/lcy1317/guomi-gpu/blob/CANN/benchmarks/results/v13_1_ascend910b2_report.md) · [MetaX C550 Report (`MACA` branch)](https://github.com/lcy1317/guomi-gpu/blob/MACA/benchmarks/results/v13_1_metax_c550_report.md).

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

# 3. Benchmarks with structured JSONL logging (isolated per-run directory prevents stale
#    cold-start appends across reruns; non-zero exit on any verification or I/O error)
OUT_DIR=$(mktemp -d ./opensmx-run.XXXXXXXX)
./build/bench_all --runs 10 --json "$OUT_DIR/bench_all.jsonl"
#    3-process Tier-3 archive (90 rows = 3 x 30) and 3x7 fresh-process cold-start archive (21 rows):
for p in 1 2 3; do
  ./build/bench_e2e --runs 10 --json "$OUT_DIR/e2e_p${p}.jsonl"
  cat "$OUT_DIR/e2e_p${p}.jsonl" >> "$OUT_DIR/bench_e2e.jsonl"
  for op in sm3 sm4_ctr sm4_ecb sm2_keygen sm9_ibs_keygen sm9_ibe_keygen sm9_ka_keygen; do
    ./build/bench_e2e --cold "$op" --json "$OUT_DIR/cold.jsonl"
  done
done
python3 - "$OUT_DIR" <<'PY'
import collections, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for name, rows_n, pids_n in [("bench_all", 32, 1), ("bench_e2e", 90, 3), ("cold", 21, 21)]:
    rows = [json.loads(l) for l in (root / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    counts = collections.Counter((r["tier"], r["operation"]) for r in rows)
    assert len(rows) == rows_n and len({r["pid"] for r in rows}) == pids_n
    assert set(counts.values()) == {1 if rows_n == 32 else 3} and all(r["verified"] is True for r in rows)
    print(name, rows_n, pids_n, "PASS")
PY
# On other GPU models, pass the matching GPU short name (e.g., "RTX 4090")
python3 scripts/compare_baselines.py --jsonl "$OUT_DIR/bench_all.jsonl" --gpu-short "RTX 5060 Ti"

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

#    3-process paired SM3 crossover (1,287 rows; bind OpenMP threads to P-cores via OMP_PLACES without pinning CUDA driver threads via taskset)
export OMP_PROC_BIND=close OMP_PLACES="{0},{1},{2},{3},{4},{5},{6},{7}" OMP_WAIT_POLICY=ACTIVE
./build_ext/bench_crossover --mode paired_sm3 --threads 8 --proc 1 --reps 11 --csv paired_sm3.csv
for p in 2 3; do
  ./build_ext/bench_crossover --mode paired_sm3 --threads 8 --proc "$p" --reps 11 \
    --csv paired_sm3.csv --append --no-header
done
python3 scripts/verify_paired_csv.py paired_sm3.csv

#    SM2 / SM9-IBS batch-latency sweep with per-call verification and raw sample CSV
./build_ext/bench_crossover --mode batch_sweep --reps 31 \
  --csv batch_sweep.csv --raw-csv batch_sweep_raw.csv

# 6. Modular Component Builds, Standard Install, find_package(OpenSMX), pkg-config & Consumer Tests (v13.1)
#    6a. Build and install SM3-only (skips SM2/SM4/SM9 and all benchmark drivers)
cmake -B build_sm3 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/tmp/opensmx_sm3 \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DGUOMI_ENABLE_SM3=ON -DGUOMI_ENABLE_SM2=OFF -DGUOMI_ENABLE_SM4=OFF -DGUOMI_ENABLE_SM9=OFF \
      -DGUOMI_BUILD_TESTS=OFF -DGUOMI_BUILD_BENCHMARKS=OFF -DGUOMI_BUILD_EXAMPLES=OFF
cmake --build build_sm3 -j$(nproc) && cmake --install build_sm3

#    6b. Install all components + C99 ABI (exports OpenSMXConfig.cmake, opensmx.pc, opensmx-c.pc)
cmake --install build --prefix /tmp/opensmx_prefix
#    Direct pkg-config usage (export PKG_CONFIG_PATH first; both C++17 static and C99 shared work without --static):
#      export PKG_CONFIG_PATH=/tmp/opensmx_prefix/lib/pkgconfig
#      c++ -std=c++17 app.cpp $(pkg-config --cflags --libs opensmx)
#      cc  -std=c99   app.c   $(pkg-config --cflags --libs opensmx-c)

#    6c. End-to-end out-of-tree consumer suite (49/49 header linkage + 54/54 C99 ABI + SM3-only nm audit + pkg-config)
#        Auto-detects nvcc from build/CMakeCache.txt (or pass --cuda-compiler /path/to/nvcc)
python3 tests/test_consumer_install.py --cuda-arch 120 --build-dir build

#    6d. Per-machine CPU/GPU calibration, paired workspace benchmark & multi-stream stability soak
./build/opensmx_calibrate --reps 7 --budget-us 1000 --out opensmx_profile.json
./build/bench_workspace --blocks 8 --csv workspace_paired.csv
./build/test_stability_soak --seconds 15 --streams 4
```

### 1.1 Modular Components & External Integration (`v13.1`)

Downstream projects consume OpenSMX cleanly via `find_package(OpenSMX 13.1 REQUIRED COMPONENTS ...)` or `pkg-config` without compiling unused algorithms or benchmark drivers:

| CMake Target | Artifact | Provided Capabilities |
| :--- | :--- | :--- |
| `OpenSMX::core` | `libopensmx_core.a` | HAL, device query, `Status`/`VerifyCode`, `GpuWorkspace`, `DynamicDispatcher` core (zero algorithm dependencies) |
| `OpenSMX::sm3` | `libopensmx_sm3.a` | SM3 CPU reference, production CUDA API (sync/async), SM3 dynamic dispatch & live calibrator |
| `OpenSMX::sm4` | `libopensmx_sm4.a` | SM4-CTR/ECB CPU reference, production CUDA API (sync/async), SM4 dynamic dispatch & live calibrator |
| `OpenSMX::sm2` | `libopensmx_sm2.a` | SM2 keygen/sign/verify (sync/async), DER-to-bitmap batch verifier (`Valid=1` / `InvalidSig=0` / `InvalidDer=2`), $Z_A$ & DER codecs (links `OpenSMX::sm3`) |
| `OpenSMX::sm9` | `libopensmx_sm9.a` | SM9 `H1` / IBS / IBE-KEM / KA production CUDA APIs with persistent `GpuWorkspace` master-pubkey (`P_pub_s`/`P_pub_e`) caches |
| `OpenSMX::c_api` | `libopensmx_c.so` *(SOVERSION 1)* | Stable C99 ABI ([`include/guomi_gpu/opensmx_c.h`](include/guomi_gpu/opensmx_c.h)) exporting only `opensmx_*` symbols for C99/Rust/Go/Python FFI, plus `opensmx-c.pc` |
| `OpenSMX::opensmx` | INTERFACE umbrella | Aggregates all enabled C++ components (with backwards-compatible `guomi_gpu` target) |

---

## 2. Benchmarks & Methodology

Results are separated across three measurement tiers:
- **Tier 1 (`bench_all`)**: Device-resident primitive throughput (no PCIe H2D/D2H; precomputed tables built before timing and reported separately).
- **Tier 2 (`bench_all`)**: Device-resident full standard flows (full SM3 padding, full SM9 `H1/H2/KDF`; separating cached public points from timed from-ID `Full H1+P/QB`).
- **Tier 3 (`bench_e2e`, `bench_crossover`)**: Host-to-host public C++17 API calls including PCIe H2D/D2H transfers, synchronization, and OS CSPRNG where applicable. Public API calls retain **zero persistent multi-GB benchmark tables across calls** (SM2 uses a 15.94 KiB compile-time comb table; SM9 allocates small transient per-call tables and frees them before return: IBS signing enables GT at `n >= 16`; IBS verification enables GT at `n >= 16` and P2 at `n >= 32`; IBE encapsulation enables GT at `n >= 16` and P1 at `n >= 32`). Every benchmark directly verifies its timed output buffers **before** reuse or JSONL commit (including sampled GPU-reference checks on all SM2 PMul and SM9 Tier-1 primitives), recording exact `verified`, `verify_method`, `n_checked`, `n_attempted`, `n_roundtrip_checked`, `runs`, `checked_runs`, `tamper_checked`, and `includes_csprng` (`bench_e2e` verifies the final retained batch per process with `checked_runs=1`, whereas `bench_crossover` verifies every timed call).

### 2.1 RTX 5060 Ti Tier 3: Host-to-Host Public API (`v13.1`, Median of 3 Independent Processes, 10 Steady Runs/Process)

All 90 per-process records (3 independent processes × 30 rows) are archived in [`benchmarks/results/v13_1_bench_e2e_5060ti.jsonl`](benchmarks/results/v13_1_bench_e2e_5060ti.jsonl). Throughput and amortized cost use each process's mean batch time; the `N=1` column reports median latency from a separate single-item workload. With 10 runs per process, nearest-rank p95 equals the sample maximum.

| End-to-End Workload (Public API) | Batch Size ($N$) | Med / p95 (ms) | Amort. (µs) | $N=1$ (µs) | 3-Proc Median Throughput (Range) | CV |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **SM3 Full Padded** (`hash_messages_batch_cuda`) | `65,536 × 1 KiB` | `4.93 / 5.48` | `0.076` | `79.8` | **107.30 Gb/s** *(106.45–109.75)* | `4.17%` |
| **SM4-CTR128** (`sm4_ctr_crypt_cuda`) | `64 MiB` (4.19M blk) | `9.67 / 10.14` | `0.0023` | `53.6` *(1 KiB)* | **55.10 Gb/s** *(55.07–55.12)* | `1.81%` |
| **SM4-ECB** (`sm4_ecb_crypt_cuda`) | `64 MiB` (4.19M blk) | `9.63 / 9.79` | `0.0023` | `53.4` *(1 KiB)* | **55.65 Gb/s** *(55.34–55.89)* | `0.91%` |
| **SM2 Msg Sign 64B (raw)** (`sign_messages_batch_cuda`) | `4,096 × 64 B` | `0.60 / 0.61` | `0.145` | `294.0` | **6.88M op/s** *(6.86M–6.90M)* | `0.84%` |
| **SM2 Msg Verify 64B (raw)** (`verify_messages_batch_cuda`) | `4,096 × 64 B` | `0.90 / 0.92` | `0.219` | `746.1` | **4.58M op/s** *(4.57M–4.58M)* | `1.07%` |
| **SM2 Msg Sign + DER** | `4,096 × 64 B` | `0.72 / 0.72` | `0.174` | `294.5` | **5.75M op/s** *(5.71M–5.77M)* | `0.66%` |
| **SM2 DER + Msg Verify** | `4,096 × 64 B` | `0.93 / 0.94` | `0.228` | `750.9` | **4.39M op/s** *(4.37M–4.39M)* | `0.35%` |
| **SM9-IBS KeyGen** | `1,024` distinct IDs | `1.16 / 1.18` | `1.136` | `693.0` | **880.1K op/s** *(877.8K–880.9K)* | `0.50%` |
| **SM9-IBS Sign** | `1,024 × 64 B` | `8.68 / 8.70` | `8.482` | `9,480.1` | **117.9K op/s** *(117.9K–117.9K)* | `0.09%` |
| **SM9-IBS Verify** *(incl. $G_2$ check)* | `1,024 × 64 B` | `14.51 / 14.61` | `14.182` | `15,489.6` | **70.5K op/s** *(70.5K–70.6K)* | `0.32%` |
| **SM9-IBE KEM Encap** | `1,024` (32B key) | `9.01 / 9.03` | `8.799` | `9,430.6` | **113.6K op/s** *(113.6K–113.7K)* | `0.14%` |
| **SM9-IBE KEM Decap** *(incl. $G_2$ check)* | `1,024` (32B key) | `5.82 / 5.84` | `5.685` | `5,915.8` | **175.9K op/s** *(175.6K–175.9K)* | `0.12%` |
| **SM9-KA MsgExch** | `1,024` distinct IDs | `1.74 / 1.75` | `1.701` | `1,237.2` | **587.9K op/s** *(585.7K–588.5K)* | `0.11%` |
| **SM9-KA SKeyGen (Initiator, $G_2$)** | `1,024` (32B key) | `17.00 / 17.12` | `16.612` | `17,141.2` | **60.2K op/s** *(60.2K–60.6K)* | `0.42%` |
| **SM9-KA SKeyGen (Responder, $G_2$)** | `1,024` (32B key) | `16.87 / 16.94` | `16.469` | `17,399.2` | **60.7K op/s** *(60.6K–60.7K)* | `0.21%` |

- **Fresh-Process Cold Starts (3 fresh processes per op, archived in [`benchmarks/results/v13_1_cold_5060ti.jsonl`](benchmarks/results/v13_1_cold_5060ti.jsonl), incl. CUDA context init, all PASS)**: `sm3` `95.34 ms` (`92.33–96.28`) · `sm4_ctr` `85.77 ms` (`84.97–86.34`) · `sm4_ecb` `85.52 ms` (`85.17–85.70`) · `sm2_keygen` `91.15 ms` (`88.96–93.73`) · `sm9_ibs_keygen` `130.98 ms` (`116.39–133.31`) · `sm9_ibe_keygen` `134.13 ms` (`133.75–135.61`) · `sm9_ka_keygen` `134.60 ms` (`119.47–136.80`).
- **Paired CPU-vs-GPU SM3 Crossover ([`benchmarks/results/v13_1_paired_sm3_5060ti.csv`](benchmarks/results/v13_1_paired_sm3_5060ti.csv), 1,287 rows = 3 processes × 13 batches × 11 reps × 3 methods on RTX 5060 Ti + Core Ultra 7 265K, 8 P-core OpenMP threads `0–7` via `OMP_PROC_BIND=close`, `OMP_WAIT_POLICY=ACTIVE`, OpenSSL 3.0.13)**: Crossover brackets compare median CPU and GPU latencies; speedups report the median of the 33 within-trial `CPU_us / GPU_us` ratios. 8-thread OpenSSL is faster for `N <= 256` (`68.7 µs` vs `112.8 µs` at `N=256`, GPU wins `0/33`); first median crossover occurs at **`N=256–512`** (`132.5 µs` GPU vs `140.9 µs` CPU at `N=512`, GPU wins **`33/33`**, median paired ratio `1.06×`); at `N >= 512`, GPU wins `33/33` (`1.72×` at `N=1,024`). The largest observed median paired speedup over 8-thread OpenSSL in this `v13.1` dataset is **`4.22×` at `N=16,384`** (`1.02 ms` GPU vs `4.26 ms` CPU; `30.67×` vs 1-thread CPU), sustaining `2.95×` vs 8-thread (`21.63×` vs 1-thread) at `N=65,536`.
- **Batch-Latency Sweep & SM9 Thresholds ([`benchmarks/results/v13_1_batch_sweep_5060ti.csv`](benchmarks/results/v13_1_batch_sweep_5060ti.csv) + raw per-call samples [`v13_1_batch_sweep_raw_5060ti.csv`](benchmarks/results/v13_1_batch_sweep_raw_5060ti.csv))**: SM2 64B signing rises from `293.3 µs` (`N=1`, p95 `297.9 µs`) to `579.5 µs` (`N=4,096`, p95 `585.9 µs`, `0.14 µs/msg` amortized). SM9-IBS signing drops from `10.19 ms` (`N=15`) to `8.54 ms` (`N=16`, `-16.2%`) coinciding with transient GT table activation at `n=16`, and remains flat across `N=31 -> 32` (`8.55 ms`).

### 2.2 Tier-1 Comparisons on RTX 3080 (10 GB, `sm_86`, 68 SMs, `v13.1`)

The GAPS paper (*Cybersecurity* 2024, Table 3–4) evaluated SM9 primitives on an **RTX 3080 (10 GB, 68 SMs)**. On a 10 GB RTX 3080 (`< 11,264 MiB` total VRAM), OpenSMX automatically executes **`G1 w=22`** (705 MiB), **`G2 w=22`** (768 MiB), and **`GT25`** (4.51 GiB when `>= 6,500 MiB` = `6.35 GiB` free VRAM; otherwise `GT22`, 1.125 GiB). The table below comes from our `v13.1` matrix [`guomi_v12_gpu_matrix.csv`](benchmarks/results/guomi_v12_gpu_matrix.csv), separating **published literature values on the same GPU model** (GAPS Table 4) from **verified same-GPU-model open-source baselines**, and withholding ratios when workloads or cipher modes differ (such as 1 KiB `SM3 Multi-Block` vs raw 64B SM3 or `SM4-ECB` vs CTR):

| Tier-1 Operator (Actual RTX 3080 Path) | Reference Baseline (Scope) | **OpenSMX `v13.1` Measured (RTX 3080)** | Ratio | Latency (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SM9 Pairing `e(P1, P2)`** *(Coop3)* | 158,991.15 op/s *(GAPS T4, literature)* | **942,712 op/s** | **5.93×** | 221.59 | 0.271% |
| **SM9 G1 PM (GLV)** | 2,585,630.99 op/s *(GAPS T4, literature)* | **15,420,317 op/s** | **5.96×** | 27.09 | 0.057% |
| **SM9 G1 fixed PM (`w=22`, 705 MiB)** | 26,870,530.82 op/s *(GAPS T4, literature)* | **202,360,361 op/s** | **7.53×** | 11.70 | 1.184% |
| **SM9 G2 PM (GLS)** | 633,402.68 op/s *(GAPS T4, literature)* | **5,714,782 op/s** | **9.02×** | 73.11 | 0.056% |
| **SM9 G2 fixed PM (`w=22`, 768 MiB)** | 5,189,675.14 op/s *(GAPS T4, literature)* | **66,536,203 op/s** | **12.82×** | 27.21 | 2.874% |
| **SM9 GT Exp (GLS)** | 313,821.32 op/s *(GAPS T4, literature)* | **4,089,869 op/s** | **13.03×** | 51.08 | 0.083% |
| **SM9 GT fixed Exp (`GT25`, 4.51 GiB)** | 936,094.84 op/s *(GAPS T4, literature)* | **29,834,023 op/s** | **31.87×** | 30.34 | 0.046% |
| **SM2 Digest Sign (`w=24`, 5.00 GiB)** | 8,211,450.5 op/s *(gECC, same-model baseline)* | **294,918,880 op/s** | **35.92×** | 15.11 | 0.044% |
| **SM2 Fixed PMul (`w=24`)** | 8,279,557.5 op/s *(gECC, same-model baseline)* | **290,160,417 op/s** | **35.05×** | 15.36 | 0.017% |
| **SM2 Verify (`0-inv`)** | 3,081,098.4 op/s *(gECC, same-model baseline)* | **11,520,152 op/s** | **3.74×** | 48.35 | 0.931% |
| **SM2 Unknown PMul** | 4,615,493.8 op/s *(gECC, same-model baseline)* | **12,122,293 op/s** | **2.63×** | 91.91 | 0.221% |
| **SM3 64B Block (64 MiB)** | 252.01 Gbps *(firefrogliu 64B, same-model baseline)* | **2,748.20 Gbps** | **10.91×** | 0.195 | 0.572% |
| **SM3 Multi-Block (425 MiB)** | — *(1 KiB multi-block differs from 64B baseline)* | **3,186.53 Gbps** | — | 1.119 | 1.159% |
| **SM4-CTR (0-BC 32KB)** | 1,203.32 Gbps *(caixianzhang CTR, same-model baseline)* | **1,765.93 Gbps** | **1.47×** | 0.525 | 0.698% |

> **Scope Notes**: (1) Tier-1 SM2 digest signing uses pre-generated device digests/nonces, a 5.00 GiB (5,124 MiB) `w=24` fixed table, and reused key-dependent inverses (see Section 2.1 for host-to-host message signing). (2) `caixianzhang/SM4-GCM` was benchmarked on its shared-memory SM4-CTR kernel (without GHASH). (3) Historical third-party opponent commit hashes from the `v12.0` RTX 3080 campaign were not archived at that time; for fully replayable comparisons, use Section 2.1 and `bench_crossover`.

### 2.3 RTX 5060 Ti Tier-1/Tier-2 Rerun (`v13.1`)

On our 16 GB RTX 5060 Ti (`sm_120`, CUDA 13.2.78), `bench_all --runs 10 --json benchmarks/results/v13_1_bench_all_5060ti.jsonl` executes `G1-w26` (8,625 MiB / 8.42 GiB; threshold `>= 11,264 MiB` total VRAM), `G2-w26+J12` (11,795 MiB / 11.52 GiB; threshold `>= 13,200 MiB` / `12.89 GiB` free VRAM), `GT26J` (14,237 MiB / 13.90 GiB; threshold `>= 14,400 MiB` / `14.06 GiB` free VRAM), and 360 MiB SM3 Multi-Block, reproducing all 30 common archived `v12.0` matrix rows with a maximum absolute difference of **`0.77%`** (`30/30` within `0.77%`, `29/30` within `0.55%`; 24-op deduplicated empirical roofline mean **`95.32%`**, range `87.60%–99.19%`; e.g., SM2 Sign `264.9M op/s`, SM2 Verify `11.28M op/s`, SM3 64B `2,121.3 Gbps`, SM3 Multi-Block `2,837.7 Gbps`, SM4-CTR BS32 `1,495.0 Gbps`, SM9 Pairing `1.468M op/s`, G2 fixed PM `69.20M op/s`, GT fixed Exp `34.12M op/s`).

---

## 3. Single-GPU `v13.1` Measurements Across 12 NVIDIA GPU Models (`sm_86`–`sm_120`)

- **Full Dataset & Dual-Frontend Dashboard**: **[Live Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)** · [360-Row Matrix CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [`docs/index.html`](docs/index.html)
- **Measurement Scope**: **All 12 GPUs (`360` verified rows = `204` Tier-1 primitive rows + `156` Tier-2 device-resident scheme rows) are freshly measured on `v13.1`** across 7 bare-metal machines and 5 cloud instances. Per-SM throughput varies by `1.21×–1.31×` across `sm_120` cards due to boost clocks, power limits, and memory bandwidth, and cross-host RTX 4090 retests showed ~9–13% spread on DRAM-bandwidth-bound kernels alongside +2–5% on compute-bound kernels.

| GPU Model | Environment | Arch / SMs / VRAM | SM3 Multi | SM4-CTR Best | SM2 Digest Sign | SM2 Verify | SM9 Pairing | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | Vast.ai (320W) | `sm_86` · 68 · 10GB | **3,186.5 Gbps** | **1,765.9 Gbps** | **294.9M** | **11.52M** | **0.94M** | **0.91M** / `0.89M` |
| **RTX 4060 Ti** | Bare-Metal | `sm_89` · 34 · 8GB | **2,062.8 Gbps** | **1,007.6 Gbps** | **169.0M** | **8.47M** | **1.09M** | **1.04M** / `1.01M` |
| **RTX 4070 SUPER** | Bare-Metal | `sm_89` · 56 · 12GB | **3,220.2 Gbps** | **1,741.0 Gbps** | **274.3M** | **14.34M** | **1.84M** | **1.75M** / `1.71M` |
| **RTX 4080 SUPER** | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,823.2 Gbps** | **2,527.8 Gbps** | **359.5M** | **20.65M** | **2.61M** | **2.47M** / `2.41M` |
| **RTX 4090** | Bare-Metal | `sm_89` · 128 · 24GB | **6,897.8 Gbps** | **3,701.4 Gbps** | **531.9M** | **29.95M** | **3.92M** | **3.74M** / `3.58M` |
| **RTX 5060** | Bare-Metal | `sm_120` · 30 · 8GB | **2,155.4 Gbps** | **1,237.1 Gbps** | **223.4M** | **9.07M** | **1.18M** | **1.12M** / `1.08M` |
| **RTX 5060 Ti** | Bare-Metal | `sm_120` · 36 · 16GB | **2,837.7 Gbps** | **1,495.0 Gbps** | **264.9M** | **11.28M** | **1.47M** | **1.40M** / `1.35M` |
| **RTX 5070** | Vast.ai (180W) | `sm_120` · 48 · 12GB | **3,451.7 Gbps** | **1,950.4 Gbps** | **335.6M** | **14.07M** | **1.85M** | **1.74M** / `1.70M` |
| **RTX 5070 Ti** | Bare-Metal | `sm_120` · 70 · 16GB | **5,150.9 Gbps** | **2,825.9 Gbps** | **481.7M** | **20.61M** | **2.71M** | **2.54M** / `2.47M` |
| **RTX 5080** | Bare-Metal | `sm_120` · 84 · 16GB | **5,692.1 Gbps** | **3,205.9 Gbps** | **519.1M** | **23.23M** | **3.03M** | **2.84M** / `2.76M` |
| **RTX 5090** | Vast.ai (500W) | `sm_120` · 170 · 32GB | **10,596.3 Gbps** | **5,890.8 Gbps** | **868.5M** | **42.57M** | **5.74M** | **5.44M** / `5.23M` |
| **B200** | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,251.9 Gbps** | **4,531.6 Gbps** | **752.9M** | **24.02M** | **3.45M** | **3.29M** / `3.20M` |

### 3.1 Huawei Ascend 910B2 NPU (Dedicated `CANN` Branch · AIV Vector-Core Implementation)

- **Branch Isolation Policy**: The Huawei Ascend C / CANN backend is maintained on the dedicated [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) branch (providing API parity across C++17, multi-stream `GpuWorkspace`, `DynamicDispatcher`, and the C99 ABI), while `main` remains a zero-CANN native CUDA/CPU build. Both branches share the unified interactive dashboard ([`docs/index.html`](docs/index.html) / [Live Dashboard](https://lcy1317.github.io/guomi-gpu/#sec-ascend)).
- **Hardware Architecture & Matrix-Core (AIC) Scope**: Ascend 910B2 (`dav-2201` @ 1.80 GHz) features a decoupled Da Vinci architecture with **48 AI Vector (AIV) cores and 24 AI Cube (AIC) matrix cores**. The current `CANN` backend **executes exclusively on all 48 AIV vector cores and does not utilize the 24 AIC matrix cores (0% AIC utilization)**, because SM3/SM4 bitwise/table-lookup operations and SM2/SM9 256-bit exact modular arithmetic do not map directly onto FP16/BF16/INT8 systolic matrix units (offloading batched multi-precision partial products onto INT8 Cube units via Cube-Vector collaboration remains future work). Accordingly, the **95.49%** composite empirical roofline reported below measures **48-AIV vector-core utilization** calibrated strictly from isolated 48-AIV silicon ceilings (`2.60 TOPS` `int32` vector `Mul`, `6,119.2 GB/s` 192 MiB shared L2, `1,322.3 GB/s` 64 GiB HBM2e), rather than full-chip AIC+AIV matrix TDP load.
- **Build & Verification** (switch to `CANN` on an Ascend host with CANN 9.0.0 installed):

```bash
git checkout CANN
cmake -B build_cann -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_CANN=ON -DGUOMI_CANN_ARCH=dav-2201
cmake --build build_cann -j$(nproc)
ctest --test-dir build_cann --output-on-failure   # 6/6 CTest PASS (incl. 33/33 compliance & 4-stream soak)
```

- **Ascend 910B2 Summary (`v13.1.1` · CANN 9.0.0 · 48 AIV · 10-run means; full 24-op and Tier-3 report in [`v13_1_ascend910b2_report.md`](https://github.com/lcy1317/guomi-gpu/blob/CANN/benchmarks/results/v13_1_ascend910b2_report.md))**:
  - All 24 operators stay strictly `<= 97.75%` of isolated 48-AIV hardware ceilings with a **`95.49%`** composite mean (up to **`3.33×`** over the initial CANN port); CUDA same-GPU baseline ratios are deliberately not computed for the NPU:

| Family | Ops | Key Measured Throughput (48 AIV, 10-run Mean) | 48-AIV Hardware UB Mean (Range) |
| :--- | :---: | :--- | :---: |
| **SM4** | 2 | CTR **`189.10 Gbps`** (`97.47%`) · ECB **`185.36 Gbps`** (`95.94%`) | **96.70%** (`95.94%–97.47%`) |
| **SM3** | 3 | Multi-Block **`282.31 Gbps`** (`97.07%`) · 1 KiB Padded **`253.32 Gbps`** (`97.43%`) · 64B **`250.06 Gbps`** (`95.81%`) | **96.77%** (`95.81%–97.43%`) |
| **SM2** | 4 | Sign **`9.39M op/s`** (`90.39%`) · Fixed PMul **`9.27M`** (`88.21%`) · Unknown PMul **`598.8K`** (`97.61%`) · Verify **`559.3K`** (`96.32%`) | **93.13%** (`88.21%–97.61%`) |
| **SM9 Core** | 7 | Pairing **`84.98K op/s`** (`96.95%`) · `G1` Fix **`7.32M`** / GLV **`707.3K`** · `G2` Fix **`2.39M`** (`97.75%`) / GLS **`329.0K`** · `GT` Fix **`1.14M`** / GLS **`191.5K`** | **95.88%** (`90.38%–97.75%`) |
| **SM9 Schemes** | 8 | IBS KeyGen **`6.45M`** / Sign **`431.0K`** / Verify **`78.41K`** (`Full 75.56K`) · IBE KeyGen **`2.29M`** / Encap **`431.6K`** (`Full 402.3K`) / Decap **`84.76K`** | **95.56%** (`90.22%–97.40%`) |
| **Tier-3 E2E & Workspace** | 14 | 30/30 verified public APIs (SM3 1 KiB **`75.75 Gbps`**, SM4-CTR **`44.62 Gbps`**, SM2 Raw Sign **`435.1K op/s`**); `GpuWorkspace` SM3 1/4-stream **`1.356× / 1.310×`** (0 steady allocs); 4-stream soak 0 HBM leak | **95.49% Composite** (24 ops) |

### 3.2 MetaX C550 GPU (Dedicated `MACA` Branch · MACA 3.10.2)

- **Branch Isolation Policy**: The MetaX MACA GPU backend is maintained on the dedicated [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) branch (providing full API parity across C++17, all 30 Tier-1/Tier-2 operators, multi-stream `GpuWorkspace`, `DynamicDispatcher`, and the C99 ABI), while `main` remains a zero-MACA native CUDA/CPU build. All three branches share the unified interactive dashboard ([`docs/index.html`](docs/index.html) / [Live Dashboard](https://lcy1317.github.io/guomi-gpu/#sec-maca)).
- **Hardware Specification & First-Principles Roofline Methodology**: MetaX C550 (`xcore1002`) provides **104 APs (4 PEUs/AP @ 1.60 GHz, native wave64 execution)**, **8.0 MiB shared L2** (`4,228.39 GB/s` isolated read-only microbenchmark), and **64 GiB HBM2e** (`1,612.45 GB/s` read-only / `1,408.71 GB/s` device copy). Every Upper Bound (UB) across the 24-operator canonical deduplicated set below is derived strictly from standalone microbenchmarks measured directly on the same C550 silicon (zero synthetic scaling factors); all 24 operators stay strictly `<= 98.66%` UB with a **`95.02%`** composite mean (CUDA same-GPU baseline ratios are deliberately not computed for the MACA GPU).
- **Build & Verification** (switch to `MACA` on a MetaX host with MACA 3.10.2 installed):

```bash
git checkout MACA
cmake -B build_maca -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_MACA=ON
cmake --build build_maca -j$(nproc)
ctest --test-dir build_maca --output-on-failure   # 6/6 CTest PASS (incl. 37/37 compliance [0 SKIP] & 15s 4-stream soak)
```

- **MetaX C550 Summary (`v13.1.1` · MACA 3.10.2 · 104 APs · 10-run means; full 30-op and Tier-3 report in [`v13_1_metax_c550_report.md`](https://github.com/lcy1317/guomi-gpu/blob/MACA/benchmarks/results/v13_1_metax_c550_report.md))**:

| Family | Ops | Key Measured Throughput (104 APs, 10-run Mean) | First-Principles Hardware UB Mean (Range) |
| :--- | :---: | :--- | :---: |
| **SM4** | 2 *(+2 BS32)* | CTR **`2,125.55 Gbps`** (`95.50%`) · ECB **`2,124.73 Gbps`** (`95.46%`); BS32 CTR `1,614.94` / ECB `1,446.25 Gbps` | **95.48%** (`95.46%–95.50%`) |
| **SM3** | 2 *(+1 1KiB)* | 64B **`2,358.21 Gbps`** (`95.51%`, `1.08×`) · Multi-Block **`2,659.03 Gbps`** (`95.44%`) · 1 KiB Padded **`2,378.94 Gbps`** (`90.72%`) | **95.47%** (`95.44%–95.51%`) |
| **SM2** | 4 | Sign **`203.25M op/s`** (`90.30%`) · Fixed PMul **`170.49M`** (`88.52%`) · Unknown PMul **`8.92M`** (`96.22%`) · Verify **`8.57M`** (`95.15%`) | **92.55%** (`88.52%–96.22%`) |
| **SM9 Core** | 7 | Pairing **`1.377M op/s`** (`98.66%`, `1.19×`) · `G1` Fix **`200.73M`** / GLV **`14.17M`** · `G2` Fix **`76.53M`** / GLS **`5.29M`** · `GT` Fix **`32.83M`** / GLS **`3.36M`** (`95.04%`, `1.82×`) | **95.12%** (`92.70%–98.66%`) |
| **SM9 Schemes** | 9 *(+3 Full)* | IBS KeyGen **`178.02M`** / Sign **`9.89M`** / Verify **`1.306M`** (`Full 1.265M`) · IBE KeyGen **`72.44M`** / Encap **`9.89M`** (`Full 8.65M`) / Decap **`1.367M`** (`98.26%`) · KA KeyGen **`72.45M`** / MsgExch **`14.17M`** (`Full 13.07M`) / SKeyGen **`940.2K`** (`1.37×`) | **95.83%** (`93.79%–98.26%`) |
| **Tier-3 E2E & Workspace** | 30 | 30/30 verified public APIs (SM3 1 KiB **`72.61 Gbps`**, SM4-CTR **`47.93 Gbps`**, SM2 Raw Sign **`1.92M op/s`**, Verify **`817.1K op/s`**); `GpuWorkspace` SM3 1/4-stream **`1.46× / 5.98×`**, SM9-IBS Verify 1/4-stream **`1.91× / 7.61×`** (0 steady allocs); 15s 4-stream soak 569 cycles 0 HBM leak | **95.02% Composite** (24-op canonical) |

---

## 4. Backend Capability Matrix, Standard Vectors & Safety Contracts

### 4.1 Backend Capability Matrix

| Backend | Build Configuration | Callable Operations | Automated Verification | Status |
| :--- | :--- | :--- | :--- | :---: |
| `cuda` | `-DGUOMI_ENABLE_CUDA=ON` (default on `main`) | Full SM2 (incl. DER-to-bitmap verify), SM3, SM4 (`CTR128`/`CTR32`, `ECB`), SM9 (`H1`, IBS, IBE-KEM, KA) sync/async batch APIs, multi-stream `GpuWorkspace` & SM9 MPK cache, `OpenSMX::c_api` C99 ABI | `test_all` (37 checks), `test_v13_engineering`, `test_stability_soak`, `demo_guomi`, `test_consumer_install.py`, optional `gmssl_interop` (20 checks) & `openssl_diff` | **Implemented** |
| `cann` | Dedicated [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) branch (`-DGUOMI_ENABLE_CANN=ON -DGUOMI_ENABLE_CUDA=OFF`; absent on `main`) | Full SM2, SM3, SM4, SM9 (`H1`, IBS, IBE-KEM, KA) sync/async batch APIs, multi-stream `GpuWorkspace` & SM9 MPK cache, `OpenSMX::c_api` C99 ABI (**48 AIV vector cores only; 24 AIC matrix cores unused**) | `6/6` CTest PASS (`compliance_all` 33/33, 4-stream soak 0 HBM leak) + `3/3` CPU-only regression | **Implemented (`CANN` Branch)** |
| `maca` | Dedicated [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) branch (`-DGUOMI_ENABLE_MACA=ON -DGUOMI_ENABLE_CUDA=OFF`; absent on `main`) | Full SM2 (incl. DER-to-bitmap verify), SM3, SM4 (`CTR128`/`CTR32`, `ECB`), SM9 (`H1`, IBS, IBE-KEM, KA) sync/async batch APIs, multi-stream `GpuWorkspace` & SM9 MPK cache, `OpenSMX::c_api` C99 ABI | `6/6` CTest PASS (`compliance_all` 37/37 [0 SKIP], 15s 4-stream soak 569 cycles 0 HBM leak) + `3/3` CPU-only regression | **Implemented (`MACA` Branch)** |
| `cpu` | Always compiled (`ON`/`OFF`) | `sm3_cpu`, `hash_messages_batch_cpu`, `sm4_set_key_cpu`, `sm4_ecb_block_cpu`, `sm4_ctr_init`, `sm4_ctr_crypt_cpu`, `sm4_ecb_crypt_cpu`, SM2 `compute_za_cpu[_checked]`, `compute_msg_digest_cpu[_checked]`, strict DER codecs, `DynamicDispatcher` | `test_cpu_smoke`, `test_v13_engineering`, `baseline_comparator_controls` (41 checks) | **Reference Impl.** |
| `opencl` | Stub compiled | `is_available()` returns `false` | Stub probe in `test_all` | Planned |
| `kuda` | Stub compiled (`main`); experimental branch `KUDA` | `is_available()` returns `false` on `main` | Stub probe in `test_all` | Planned |

### 4.2 Test Vector Provenance, API Contracts & Known Limitations

- **Standard Test Vector Provenance**: SM3 uses **GB/T 32905-2016 Appendix A** Examples 1 (`"abc"`) and 2 (64B); SM4 uses **GB/T 32907-2016 Appendix A** Example 1 and the 1,000,000-iteration Example 2; SM2 uses **GB/T 32918.2-2016 / GB/T 32918.5-2017** (SM2P256V1 parameters and signature checks, cross-checked against OpenSSL 3 and GmSSL 3); SM9 uses **GB/T 38635.2-2020 / GM/T 0044.5-2016 Appendices A–D** (`e(P1, P2)`, `g = e(P1, P_pub_s)`, IBS, IBE-KEM, and KA reference vectors).
- **Buffer Ownership & Encoding Contracts**: Callers own and must allocate sufficient storage for all declared input spans and output arrays. SM2 public keys use raw 64-byte `x || y` (no `0x04` prefix), while SM9 $G_1$/$G_2$ points use `0x04`-prefixed 65-byte / 129-byte uncompressed encodings. DER-encoded SM2 signatures typically occupy 70–72 bytes (shorter when leading zeros are stripped under ITU-T X.690). SM9 `klen` accepts `1 <= klen <= INT_MAX` bounded by batch memory. `hash_messages_batch_cuda` checks required pointers, bit-length limits, and offset+length overflow; callers must ensure backing storage covers all declared spans. Always check call status before reading per-item validity flags.
- **Secret Zeroization & SM4 Atomicity**: Buffers marked as secret (ephemeral host nonces, SM4 round keys, and device secret buffers wrapped in `SecureZeroGuard`, `SecureByteVector`, and `CudaBuffer(..., true)`) are cleared on a best-effort basis during RAII cleanup on normal and error exits. Distinct `Sm4CtrState` instances are thread-safe; on invalid arguments, counter overflow, or pre-D2H CUDA errors, `sm4_ctr_crypt_cuda` leaves both `Sm4CtrState` and `out` (including in-place `in == out`) unmodified.
- **Side-Channel, Matrix-Core & Protocol Scope**: General GPU/NPU kernel execution and SM2 comb-table indexing have **not** been formally evaluated for constant-time execution or physical side-channel resistance. Authenticated SM4-GCM/CCM (needed for full RFC 8998 TLS 1.3) and SM2 key exchange are not yet implemented. On the `CANN` branch, the Ascend 910B2 backend currently utilizes only the 48 AIV vector cores and leaves the 24 AIC matrix cores unused.

---

## 5. License, Citation & References

- **License**: Released under the standard **[MIT License](LICENSE.txt)** (identical copy in [`LICENSE`](LICENSE)).
- **Recommended Citation**: If you use OpenSMX (`guomi-gpu`) in academic work or benchmarks, please cite this repository (`https://github.com/lcy1317/guomi-gpu`, release `v13.1.1`).

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Q. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO 22(3), Article 84, pp. 84:1–84:27 (2025). https://doi.org/10.1145/3736176
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES 2019(3), 340–398 (2019).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation 82(281), 555–579 (2013); K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO 2003, pp. 349–365.
5. Chinese National Standards: **GB/T 32905-2016** (SM3) · **GB/T 32907-2016** (SM4) · **GB/T 17964-2021** (Block Cipher Modes) · **GB/T 32918.2-2016 / 32918.5-2017** (SM2 Digital Signature) · **GB/T 38635.2-2020 / GM/T 0044.5-2016** (SM9).
