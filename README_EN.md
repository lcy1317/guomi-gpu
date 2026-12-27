# OpenSMX (`guomi-gpu`)

[简体中文](README.md) | **English**

Modular C++17, C99, and CUDA batch cryptography library for ISO/IEC- and GB/T-standardized ShangMi algorithms (**SM2 / SM3 / SM4 / SM9**), featuring independently buildable per-algorithm components, standard CMake installation (`find_package(OpenSMX)`, `pkg-config`), a stable C99 ABI (`OpenSMX::c_api`), reusable multi-stream GPU workspaces (`GpuWorkspace`), a per-machine calibrated CPU/GPU dynamic dispatcher (`DynamicDispatcher`), and always-available CPU reference implementations (Huawei Ascend **910B2 / CANN** support is maintained on the dedicated [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) branch; MetaX **C550 / MACA** support is maintained on the dedicated [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) branch; `OpenCL` / `KUDA` HAL stubs remain reserved on `main` and marked `[Planned]`).

- **Version**: `v14.3.0` (SM9 cyclic Karatsuba `Fp6`, x86-64 host public master pairing, 4-lane small-batch SM9 coop, SM 12.0 SM3-HMAC L2 prefetch & SM4 T4 1-bit pre-rotation: builds on `v14.2` with cyclic Karatsuba `fp6_mul_coop3_val` in **[`sm9_v6_coop.cuh`](src/backends/cuda/sm9/sm9_v6_coop.cuh)** (`GT fixed Exp` **`+5.55%`** to **`36.11M op/s`** [`92.72%` UB], `GT Exp (GLS)` **`+3.48%`** to **`3.57M op/s`** [`95.58%` UB], `SM9-KA SKeyGen` crossing 1M to **`1.005M op/s`** [`+1.78%`], `Pairing` **`+1.04%`** to **`1.484M op/s`** [`98.08%` UB], with all SM9 Tier-2 IBS/IBE flows up `+1.04%–+1.71%`), **x86-64 host public master pairing ([`sm9_public_pairing.cpp`](src/backends/cuda/sm9/sm9_public_pairing.cpp)) + 4-lane small-batch (`<= 1,024`) SM9 coop & staged GT table expansion + parallel KA pairings** (Tier-3 **IBE Encap `590.7K op/s`** = **`4.34×`** [`N=1` **`1.46 ms`** = **`5.03×`**], **IBS Sign `410.8K op/s`** = **`3.39×`** [`N=1` **`2.36 ms`** = **`3.55×`**], **IBS KeyGen `4.93M op/s`** = **`1.78×`** [`5.61×` vs `v13.2`], **KA SKeyGen `105.8K / 109.7K op/s`** = **`1.29× / 1.33×`** [`N=1` **`1.47× / 1.49×`**], **KA MsgExch `1.29M op/s`** = **`1.21×`**, **IBS Verify `124.2K op/s`** = **`1.10×`**), **SM 12.0 SM3-HMAC `prefetch.global.L2`** (Shared-Key **`+2.82%`** to **`2,397.45 Gbps`** = **`97.50%` UB**), and **SM4 T4 1-bit pre-rotation + loop prefetch** (`T4-ILP2` CTR/ECB **`+2.92% / +3.04%`** to **`1,496.1 / 1,495.1 Gbps`**, 44/46 regs, 0 spill); preserves `SOVERSION 1` C99 ABI (`71/71` C++ decls + `69/69` C99 symbols); strictly tightening KeyGen scalar prep (`12.5 -> 11.34 M-eq`) keeps all 29 RTX 5060 Ti operators within **`[91.13%, 99.90%]`** (`0` over `100%`) with **`95.91%`** 24-op mean, **`94.91%`** 5-op AEAD/MAC mean, and **`95.74%`** 29-op composite mean; previous releases at tags [`v14.2`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.2), [`v14.1`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.1), [`v14.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.0), [`v13.2`](https://github.com/lcy1317/guomi-gpu/releases/tag/v13.2) down to [`v12.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.0)) · **License**: [MIT License](LICENSE.txt) ([`LICENSE`](LICENSE))
- **Verified Toolchains**:
  - `sm_120` (RTX 5060 Ti, 16 GB): **CUDA 13.2.78** + GCC 13.3 + CMake ≥ 3.18
  - `sm_89` (RTX 4090, 24 GB): **CUDA 12.9.86** + CMake ≥ 3.18 *(Note: CUDA 12.9.86 `ptxas` crashes compiling `sm9_api_cuda.cu` for `sm_120`; accordingly, default CMake selects `80;86;89;90` on CUDA `< 13.0` and `80;86;89;90;100;120` on CUDA `>= 13.0` unless `-DCMAKE_CUDA_ARCHITECTURES` is passed explicitly.)*
  - CPU-only (`-DGUOMI_ENABLE_CUDA=OFF`): links cleanly without the CUDA Toolkit and passes `cpu_smoke`, `v13_engineering`, and `baseline_comparator_controls` via CTest.
  - Huawei Ascend `dav-2201` (Ascend 910B2, 64 GiB HBM2e, dedicated [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) branch): **CANN 9.0.0** + `bisheng` + GCC 12.3.1 (openEuler 24.03 `aarch64`).
  - MetaX `xcore1002` (MetaX C550, 64 GiB HBM2e, dedicated [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) branch): **MACA 3.10.2** (`mxcc` `-offload-arch native`) + GCC 13.3 + Ninja (Ubuntu Linux `x86_64`). Default `main` remains a zero-CANN/zero-MACA native CUDA/CPU build.
- **Modular Packaging, Multi-Stream Reuse & Verification (`v14.3`)**:
  - **Independent Builds & 100% Linkable Installed Headers**: Building SM3-only (`-DGUOMI_ENABLE_SM3=ON -DGUOMI_ENABLE_SM2=OFF -DGUOMI_ENABLE_SM4=OFF -DGUOMI_ENABLE_SM9=OFF`) maintains **zero** SM2/SM4/SM9 or benchmark symbols verified via `nm` (`15/15` SM3+HMAC declarations link cleanly). [`tests/test_consumer_install.py`](tests/test_consumer_install.py) verifies all **`71/71`** non-inline declarations in installed `sm2.h`/`sm3.h`/`sm4.h`/`sm9.h` link cleanly, and verifies `libopensmx_c.so.14.3.0` (`SOVERSION 1`) exports an exact **`69/69`** match against installed `opensmx_c.h` with 0 leaked C++ symbols.
  - **Reusable Multi-Stream Workspace & Persistent Caching ([`benchmarks/results/v14_3_workspace_5060ti.csv`](benchmarks/results/v14_3_workspace_5060ti.csv), `bench_workspace`, 8 interleaved blocks, full per-call output verification)**: `GpuWorkspace` (dedicated `cudaStreamNonBlocking` per workspace + grow-only 256B-aligned device/pinned-host arenas + per-key 76 KiB SM4-GCM GHASH/BS32 table cache + cached SM9 `P_pub_s`/`P_pub_e` tables, zero global `cudaDeviceSynchronize()`) yields on RTX 5060 Ti: SM3 (`N=1024 × 1 KiB`) **`1.54×`** single-stream (`181.6 -> 117.7 µs/batch`) and **`3.08×`** 4-stream (`7.06M -> 21.63M op/s`; multi-stream SM3 concurrency varies with host memory/PCIe topology); **SM4-GCM (`1 MiB` single-stream AEAD)** sustains **`290.2 µs/batch`** (**`2.42×`** faster than `v13.2` `701.1 µs`, **`1.54×`** paired vs legacy `450.2 µs`) and **`2.03×`** 4-stream (`3,115 -> 6,293 op/s`, `0` steady allocs); SM9-IBS verify (`N=64`) delivers **`1.25×`** single-stream (`8.68 -> 6.97 ms/batch`) and **`5.01×`** 4-stream (`7,375 -> 36,945 op/s`, with standalone legacy itself accelerated further by `v14.3` 4-lane coop and workspace still achieving first-verify MPK hits). The 5-op calibration profile is archived in [`benchmarks/results/v14_3_calibration_5060ti.json`](benchmarks/results/v14_3_calibration_5060ti.json).
  - **Compliance, Cross-Library & Stability Verification**: A full CUDA build registers `cpu_smoke`, `v13_engineering` (including SM2 DER boundary/overlap, `511/512/513` sign & tile/wave verify boundaries, SM3 `Packed32` multi-key pipelining, SM4 32 MiB+ chunk & uneven GCM partitions, and SM9 standalone host public pairing, 4-lane `1024/1025` boundary, KA peer-point rejection, master-key switch & first-verify MPK-hit assertions), `compliance_all` (**`41`** internal checks including RFC 8998 / Wycheproof / arbitrary IV·AAD·Tag·RUP guards), `v13_stability_soak` (4-stream multi-algorithm soak with `0` steady-state workspace pool allocs, `0 bytes` sampled free VRAM net drop, and 16-lifecycle create/destroy churn check; exits `77` = CTest `Skipped` when no GPU is visible), `integration_demo`, and `baseline_comparator_controls` (41 integrity checks including Tier-1/Tier-2 payload-byte semantics); optional targets add `gmssl_interop` ([GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d), **`24`** checks including bidirectional SM3-HMAC and SM4-GCM interop) and `openssl_diff` (OpenSSL 3.x differential suite including `EVP_MAC`, `EVP_sm4_gcm`, and dense batch GCM crossing the 2-stream overlap threshold).
- **Host-to-Host Tier-3 Summary (RTX 5060 Ti, `v14.3`)**: **`123.72 Gb/s`** padded 1 KiB SM3, **`121.67 Gb/s`** shared-key SM3-HMAC / **`116.41 Gb/s`** multi-key SM3-HMAC (`N=65,536 × 1 KiB`), **`63.54 Gb/s`** SM4-ECB (`64 MiB`), **`61.78 / 50.96 Gb/s`** single-stream SM4-GCM encrypt/decrypt (`64 MiB`), **`49.47 / 53.24 Gb/s`** batched multi-key SM4-GCM encrypt/decrypt (`16,384 × 1 KiB`), **`8.25M op/s`** SM2 64B raw signing (Sign+DER `7.80M op/s`, `N=1` `221 / 219 µs`), **`5.55M op/s`** SM2 verification (DER+Verify `5.45M op/s`, `N=1` `648 / 635 µs`), **`4.93M op/s`** SM9-IBS KeyGen (**`1.78×`** vs `v14.2` / **`5.61×`** vs `v13.2`, `N=1` `190 µs`), **`410.8K op/s`** SM9-IBS Sign (**`3.39×`** vs `v14.2`, `N=1` `2.36 ms` = **`3.55×`**), **`124.2K op/s`** SM9-IBS Verify (**`1.10×`** vs `v14.2`, `N=1` `8.51 ms`), **`590.7K op/s`** SM9-IBE Encap (**`4.34×`** vs `v14.2`, `N=1` `1.46 ms` = **`5.03×`**), **`1.29M op/s`** SM9-KA MsgExch (**`1.21×`**), **`105.8K / 109.7K op/s`** SM9-KA SKeyGen (**`1.29× / 1.33×`**, `N=1` `7.99 / 7.95 ms` = **`1.47× / 1.49×`**), and paired 1 KiB SM3 GPU-vs-8-thread OpenSSL 3 first median crossover at **`N=256–512`** (`33/33` GPU wins at `N=512`) peaking at **`4.22×`** (`N=16,384`) on an Intel Core Ultra 7 265K host.
- **14-Accelerator Matrix & Dual-Frontend Dashboard (RTX 5060 Ti `v14.3` · Other 13 Accelerators `v13.2`)**: 408 verified rows across 12 NVIDIA GPUs (`sm_86`–`sm_120`; `204` Tier-1 primitive rows + `204` Tier-2 device-resident scheme/AEAD/HMAC rows, with bare-metal **RTX 5060 Ti updated to `v14.3`** and the other 11 NVIDIA GPUs honestly retaining `v13.2`), **Huawei Ascend 910B2** (28 verified 10-run rows on the dedicated `CANN` branch `v13.2`, utilizing only the 48 AIV vector cores with 0% AIC matrix-core usage, **95.60%** 26-op measured-UB empirical roofline mean including SM3-HMAC `97.57% / 96.99%` UB plus SM4-GCM `125.45 / 32.41 Gbps`), and **MetaX C550** (34 verified 10-run rows on the dedicated `MACA` branch `v13.2`, **94.89%** 26-op first-principles silicon roofline mean with **97.26%** SM4-GCM mean — **14 accelerators / 470 verified rows** in the interactive dashboard) · **[Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)** · [NVIDIA 12-GPU Matrix CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [Ascend 910B2 Report (`CANN` branch)](https://github.com/lcy1317/guomi-gpu/blob/CANN/benchmarks/results/v13_2_ascend910b2_report.md) · [MetaX C550 Report (`MACA` branch)](https://github.com/lcy1317/guomi-gpu/blob/MACA/benchmarks/results/v13_2_metax_c550_report.md).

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
#    3-process Tier-3 archive (117 rows = 3 x 39) and 3x7 fresh-process cold-start archive (21 rows):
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
for name, rows_n, pids_n in [("bench_all", 36, 1), ("bench_e2e", 117, 3), ("cold", 21, 21)]:
    rows = [json.loads(l) for l in (root / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    counts = collections.Counter((r["tier"], r["operation"]) for r in rows)
    assert len(rows) == rows_n and len({r["pid"] for r in rows}) == pids_n
    assert set(counts.values()) == {1 if rows_n == 36 else 3} and all(r["verified"] is True for r in rows)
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

# 6. Modular Component Builds, Standard Install, find_package(OpenSMX), pkg-config & Consumer Tests (v14.2)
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

#    6c. End-to-end out-of-tree consumer suite (71/71 header linkage + 69/69 C99 ABI + SM3-only nm audit + pkg-config)
#        Auto-detects nvcc from build/CMakeCache.txt (or pass --cuda-compiler /path/to/nvcc)
python3 tests/test_consumer_install.py --cuda-arch 120 --build-dir build

#    6d. Per-machine CPU/GPU calibration, paired workspace benchmark & multi-stream stability soak
./build/opensmx_calibrate --reps 7 --budget-us 1000 --out opensmx_profile.json
./build/bench_workspace --blocks 8 --csv workspace_paired.csv
./build/test_stability_soak --seconds 15 --streams 4
```

### 1.1 Modular Components & External Integration (`v14.2`)

Downstream projects consume OpenSMX cleanly via `find_package(OpenSMX 14.2 REQUIRED COMPONENTS ...)` or `pkg-config` without compiling unused algorithms or benchmark drivers:

| CMake Target | Artifact | Provided Capabilities |
| :--- | :--- | :--- |
| `OpenSMX::core` | `libopensmx_core.a` | HAL, device query, `Status`/`VerifyCode`, `GpuWorkspace` (with SM4-GCM & SM9 table caches), `DynamicDispatcher` core (zero algorithm dependencies) |
| `OpenSMX::sm3` | `libopensmx_sm3.a` | SM3 + **SM3-HMAC** (single / shared-key batch / multi-key batch) CPU reference, production CUDA API (sync/async), dynamic dispatch & live calibrator |
| `OpenSMX::sm4` | `libopensmx_sm4.a` | SM4-CTR/ECB + **SM4-GCM AEAD** (single-stream arbitrary IV/AAD/Tag & batched multi-key RUP-safe decrypt) CPU reference, production CUDA API (sync/async), dynamic dispatch & live calibrator |
| `OpenSMX::sm2` | `libopensmx_sm2.a` | SM2 keygen/sign/verify (sync/async), DER-to-bitmap batch verifier (`Valid=1` / `InvalidSig=0` / `InvalidDer=2`), $Z_A$ & DER codecs (links `OpenSMX::sm3`) |
| `OpenSMX::sm9` | `libopensmx_sm9.a` | SM9 `H1` / IBS / IBE-KEM / KA production CUDA APIs with persistent `GpuWorkspace` master-pubkey (`P_pub_s`/`P_pub_e`) caches |
| `OpenSMX::c_api` | `libopensmx_c.so` *(SOVERSION 1)* | Stable C99 ABI ([`include/guomi_gpu/opensmx_c.h`](include/guomi_gpu/opensmx_c.h), `69` `opensmx_*` symbols including SM3-HMAC & SM4-GCM sync/workspace APIs) exporting 0 C++ symbols for C99/Rust/Go/Python FFI, plus `opensmx-c.pc` |
| `OpenSMX::opensmx` | INTERFACE umbrella | Aggregates all enabled C++ components (with backwards-compatible `guomi_gpu` target) |

---

## 2. Benchmarks & Methodology

Results are separated across three measurement tiers:
- **Tier 1 (`bench_all`)**: Device-resident primitive throughput (no PCIe H2D/D2H; precomputed tables built before timing and reported separately).
- **Tier 2 (`bench_all`)**: Device-resident full standard flows (full SM3 padding, full SM9 `H1/H2/KDF`; separating cached public points from timed from-ID `Full H1+P/QB`).
- **Tier 3 (`bench_e2e`, `bench_crossover`)**: Host-to-host public C++17 API calls including PCIe H2D/D2H transfers, synchronization, and OS CSPRNG where applicable. Public API calls retain **zero persistent multi-GB benchmark tables across calls**. Current builds include [two SM2 comb tables](scripts/generate_sm2_comb.py) (31.875 KiB total) and [public SM9 P1/P2 window tables](scripts/generate_sm9_window_bases.py) (59,456 bytes). Standalone SM9 calls can build master-key-dependent GT tables even for one request. Workspaces can reuse them across calls. After master public key validation, standalone IBS verification and KA session key generation can run independent pairings concurrently for up to 8,192 items. Pairing results use at most 6 MiB of extra storage. Larger batches and calls without space for the pairing buffer use the serial path. Section 2.3 below reports the `v14.3.0` RTX 5060 Ti archives. Every benchmark directly verifies its timed output buffers **before** reuse or JSONL commit (including sampled GPU-reference checks on all SM2 PMul and SM9 Tier-1 primitives), recording exact `verified`, `verify_method`, `n_checked`, `n_attempted`, `n_roundtrip_checked`, `runs`, `checked_runs`, `tamper_checked`, and `includes_csprng` (`bench_e2e` verifies the final retained batch per process with `checked_runs=1`, whereas `bench_crossover` verifies every timed call).
- **SM9 public master pairing** can run on the CPU for standalone IBS signing and for standalone IBE encapsulation of up to 8,192 items. This path requires an x86-64 host with `unsigned __int128` support and space for a temporary GT table. The GPU validates and decodes the public master key first. Each call uses variable-time host arithmetic for that one public pairing. The GPU builds the table and processes the individual requests. Tier 3 includes this host time. Workspaces and other configurations retain device-side pairing.
- **Small SM9 batches** of up to 1,024 items can use four GPU lanes per request in the standalone APIs for fixed P1 multiplication and table-based GT exponentiation. After input validation, key agreement computes the peer pairing and its scalar power as two parallel pairings. Larger batches retain one lane per request. Standalone signing and encapsulation build the temporary public GT table in parallel stages. Workspace caching is unchanged.
- **Public batch APIs**. On SM 12.0, SM2 verification evaluates both scalar multiplications in parallel when the batch fits in one group of 128 signatures per SM. After validating the master public key, standalone SM9 IBE encapsulation can generate ciphertext points while preparing the pairing table. Retries recompute the corresponding points with fresh randomness.
- **SM4 transfers**. For disjoint buffers of at least 32 MiB, standalone ECB and GCM encryption on a library-owned stream can download 16 MiB chunks using one additional host thread for the duration of the call. Single-message GCM decryption still verifies the tag before releasing plaintext. Batch GCM can split the transfers across two streams for disjoint, contiguous, equal-length payloads with at least 4,096 messages and 8 MiB in total. Caller-supplied streams retain their original ordering.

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

### 2.2 Tier-1 & AEAD/MAC Comparisons on RTX 3080 (10 GB, `sm_86`, 68 SMs, `v13.2`)

The GAPS paper (*Cybersecurity* 2024, Table 3–4) evaluated SM9 primitives on an **RTX 3080 (10 GB, 68 SMs)**. On a 10 GB RTX 3080 (`< 11,264 MiB` total VRAM), OpenSMX automatically executes **`G1 w=22`** (705 MiB), **`G2 w=22`** (768 MiB), and **`GT25`** (4.51 GiB when `>= 6,500 MiB` = `6.35 GiB` free VRAM; otherwise `GT22`, 1.125 GiB). The table below comes from our `v13.2` matrix [`guomi_v12_gpu_matrix.csv`](benchmarks/results/guomi_v12_gpu_matrix.csv) (Vast.ai Spain, 320W), separating **published literature values on the same GPU model** (GAPS Table 4) from **verified same-GPU-model open-source baselines**, and withholding ratios when workloads or cipher modes differ (such as 1 KiB `SM3 Multi-Block`, SM3-HMAC, and SM4-GCM):

| Operator (Actual RTX 3080 Path) | Reference Baseline (Scope) | **OpenSMX `v13.2` Measured (RTX 3080)** | Ratio | Latency (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SM9 Pairing `e(P1, P2)`** *(Coop3)* | 158,991.15 op/s *(GAPS T4, literature)* | **898,851 op/s** | **5.65×** | 232.40 | 0.060% |
| **SM9 G1 PM (GLV)** | 2,585,630.99 op/s *(GAPS T4, literature)* | **15,105,871 op/s** | **5.84×** | 27.66 | 0.057% |
| **SM9 G1 fixed PM (`w=22`, 705 MiB)** | 26,870,530.82 op/s *(GAPS T4, literature)* | **197,082,495 op/s** | **7.33×** | 12.01 | 0.050% |
| **SM9 G2 PM (GLS)** | 633,402.68 op/s *(GAPS T4, literature)* | **5,489,836 op/s** | **8.67×** | 76.10 | 0.046% |
| **SM9 G2 fixed PM (`w=22`, 768 MiB)** | 5,189,675.14 op/s *(GAPS T4, literature)* | **62,837,527 op/s** | **12.11×** | 28.81 | 11.504% |
| **SM9 GT Exp (GLS)** | 313,821.32 op/s *(GAPS T4, literature)* | **3,955,284 op/s** | **12.60×** | 52.81 | 1.490% |
| **SM9 GT fixed Exp (`GT25`, 4.51 GiB)** | 936,094.84 op/s *(GAPS T4, literature)* | **29,359,212 op/s** | **31.36×** | 30.83 | 0.152% |
| **SM2 Digest Sign (`w=24`, 5.00 GiB)** | 8,211,450.5 op/s *(gECC, same-model baseline)* | **289,101,904 op/s** | **35.21×** | 15.41 | 0.360% |
| **SM2 Fixed PMul (`w=24`)** | 8,279,557.5 op/s *(gECC, same-model baseline)* | **282,493,472 op/s** | **34.12×** | 15.78 | 0.089% |
| **SM2 Verify (`0-inv`)** | 3,081,098.4 op/s *(gECC, same-model baseline)* | **11,288,593 op/s** | **3.66×** | 49.35 | 0.578% |
| **SM2 Unknown PMul** | 4,615,493.8 op/s *(gECC, same-model baseline)* | **11,848,658 op/s** | **2.57×** | 94.03 | 0.364% |
| **SM3 64B Block (64 MiB)** | 252.01 Gbps *(firefrogliu 64B, same-model baseline)* | **2,713.14 Gbps** | **10.77×** | 0.198 | 0.662% |
| **SM3 Multi-Block (425 MiB)** | — *(1 KiB multi-block differs from 64B baseline)* | **3,056.20 Gbps** | — | 1.167 | 0.172% |
| **SM3-HMAC Shared / Multi (1 KiB)** *(T2)* | — *(no matched-scope CUDA HMAC baseline)* | **2,705.80 / 2,471.86 Gbps** | — | 0.794 / 0.869 | 1.854% / 0.465% |
| **SM4-CTR (0-BC 32KB)** | 1,203.32 Gbps *(caixianzhang CTR, same-model baseline)* | **1,722.17 Gbps** | **1.43×** | 0.538 | 0.287% |
| **SM4-GCM Single / Batch (AEAD)** *(T2)* | — *(includes GHASH; mode differs from CTR)* | **1,435.22 / 638.60 Gbps** | — | 0.646 / 0.841 | 1.184% / 0.161% |

> **Scope Notes**: (1) Tier-1 SM2 digest signing uses pre-generated device digests/nonces, a 5.00 GiB (5,124 MiB) `w=24` fixed table, and reused key-dependent inverses (see Section 2.1 for host-to-host message signing). (2) `caixianzhang/SM4-GCM` was benchmarked on its shared-memory SM4-CTR kernel (without GHASH). (3) Historical third-party opponent commit hashes from the `v12.0` RTX 3080 campaign were not archived at that time; for fully replayable comparisons, use Section 2.1 and `bench_crossover`.

### 2.3 RTX 5060 Ti `v14.3` Tier-1/Tier-2/Tier-3 Measurements & Recalibrated First-Principles Silicon Roofline

On our 16 GB RTX 5060 Ti (`sm_120`, 36 SMs, CUDA 13.2.78; isolated GDDR7 pure-read `423.21 GB/s`, pure-write `424.03 GB/s` → `1,694.49 Gbps` unidirectional combined bus limit, `.cs` R+W copy `385.81 GB/s` = `1,543.26 Gbps`, Parity-Split `R_SM9 = 21.50 Gmul/s` / `R_SM2 = 33.39 Gmul/s`), `bench_all --runs 10 --json benchmarks/results/v14_3_bench_all_5060ti.jsonl` (**36/36 verified**, including 100% `65,536/65,536` CPU reference + tamper checks on `SM4-GCM Batch`) and `bench_e2e --runs 10 --json benchmarks/results/v14_3_bench_e2e_5060ti.jsonl` (**39/39 verified**) confirm:

- **Recalibrated 29-Operator Silicon Roofline (All Strictly Within `[91.13%, 99.90%]`)**: `v14.3` retains the strictly tightened `v14.2` 0-HBM ceilings (SM4-CTR BS32 `1,702.94`, ECB BS32 `1,634.28`, GCM Single `1,423.64`, GCM Batch `843.11`, SM3 17/18/20-comp `2,603.65 / 2,458.88 / 2,213.08 Gbps`) and further tightens SM9 KeyGen scalar preparation from `12.5` down to **`11.34 M-eq`** (derived directly from the `5.403 Gcomp/s` SM3 compression wall plus Montgomery batch-64 inversion `7.96 + 3.38 = 11.34 M-eq`, corroborated by standalone `k_sm9_keygen_scalars<64,true>` at `1.969 ms = 11.96 M-eq`; `R_SM9 = 21.50 Gmul/s` verified valid via isolated `21.37 Gmul/s` probe). Under these strictly tightened ceilings, the **24 canonical operators rise to `95.91%`** [`91.13%–99.90%`] (`+0.56 pp` vs `v14.2`), the **5 AEAD/MAC operators rise to `94.91%`** [`91.70%–97.50%`] (`+0.49 pp`), and the **29-op composite mean reaches `95.74%`** (`+0.55 pp`, `0` operators over `100%`).
- **`v14.3` Microarchitectural & E2E Parallelism Upgrades (on top of `v14.0`–`v14.2`)**:
  - **SM9 [`sm9_v6_coop.cuh`](src/backends/cuda/sm9/sm9_v6_coop.cuh) Cyclic Karatsuba `fp6_mul_coop3_val`**: Each lane computes cyclic cross terms `(01, 12, 20)` and subtracts its own diagonal directly, eliminating redundant shuffles and ternary selects at identical `6 Fp2-mul` complexity — lifting **`GT fixed Exp` `+5.55%` to `36.11M op/s`** (`+4.88 pp` from `87.84%` to **`92.72%` UB**), **`GT Exp (GLS)` `+3.48%` to `3.57M op/s`** (`95.58%` UB), **`SM9-KA SKeyGen` past 1M to `1.005M op/s`** (`+1.78%`, `95.75%` UB), **`Pairing` `+1.04%` to `1.484M op/s`** (`98.08%` UB), and all SM9 Tier-2 IBS/IBE schemes by `+1.04%–+1.71%`.
  - **SM9 Host Public Master Pairing + 4-Lane Small-Batch (`<= 1,024`) Coop & Staged GT Table**: After GPU validation/decoding of the public master key, an x86-64 host performs the single public Optimal R-ate pairing ([`sm9_public_pairing.cpp`](src/backends/cuda/sm9/sm9_public_pairing.cpp), never touching secret keys/scalars), the GPU expands the 13×16 GT table in parallel stages and uses 4 cooperative lanes per request for fixed `P1` mul and GT exp, and KA computes both pairings concurrently — surging Tier-3 **SM9-IBE Encap `4.34×` to `590.7K op/s`** (`N=1` `1.46 ms` = **`5.03×`**), **IBS Sign `3.39×` to `410.8K op/s`** (`N=1` `2.36 ms` = **`3.55×`**), **IBS KeyGen `1.78×` to `4.93M op/s`** (`5.61×` vs `v13.2`), **KA SKeyGen `1.29× / 1.33×` to `105.8K / 109.7K op/s`** (`N=1` `1.47× / 1.49×`), **KA MsgExch `1.21×` to `1.29M op/s`**, and **IBS Verify `1.10×` to `124.2K op/s`**.
  - **SM 12.0 SM3-HMAC L2 Prefetch & SM4 T4 1-Bit Pre-Rotation**: In-bounds `prefetch.global.L2` on SM 12.0 shared-key HMAC lifts **`SM3-HMAC Shared-Key` `+2.82%` to `2,397.45 Gbps`** (**`97.50%` 0-HBM UB**); `Sm4T4` 1-bit pre-rotation + loop prefetch removes the byte-2 shift on 32-copy wide SMEM, lifting **`SM4-CTR / ECB (T4-ILP2)` `+2.92% / +3.04%` to `1,496.13 / 1,495.10 Gbps`** (44/46 regs, 0 spill) while 8-LOP3 `BS32` holds `1,624.71 / 1,587.96 Gbps` and `SM4-GCM Single / Batch` hold `1,305.53 / 781.30 Gbps`.

| `v14.3` Operator (RTX 5060 Ti, 10-run Mean) | Workload / Cost | Tier-1/2 Throughput *(vs v14.2)* | Latency (ms) / CV | Recalibrated 0-HBM / FpM UB | First-Principles `% of UB` | Tier-3 E2E (`bench_e2e`, $N=1$) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **SM3 Full-Msg Padded** *(T2)* | `256K × 1 KiB` (17 comp) | **2,500.02 Gbps** *(-0.61%)* | `0.859` / `0.56%` | `2,603.65 Gbps` *(0-HBM)* | **96.02%** | **123.72 Gb/s** (`71 µs`) |
| **SM3-HMAC Shared-Key** *(T2)* | `256K × 1 KiB` (18 comp) | **2,397.45 Gbps** *(**+2.82%**)* | `0.896` / `0.22%` | `2,458.88 Gbps` *(0-HBM)* | **97.50%** | **121.67 Gb/s** (`72 µs`) |
| **SM3-HMAC Multi-Key** *(T2)* | `256K × 1 KiB` (20 comp) | **2,139.42 Gbps** *(+0.08%)* | `1.004` / `0.16%` | `2,213.08 Gbps` *(0-HBM)* | **96.67%** | **116.41 Gb/s** (`—`) |
| **SM4-GCM Single-Stream AEAD** *(T2)* | `108 MiB` random payload | **1,305.53 Gbps** *(+0.25%)* | `0.694` / `1.52%` | `1,423.64 Gbps` *(0-HBM)* | **91.70%** | **61.78 / 50.96 Gb/s** enc/dec (`96 / 94 µs`) |
| **SM4-GCM Batch Multi-Key** *(T2)* | `65,536 × 1 KiB` distinct keys | **781.30 Gbps** *(+0.05%)* | `0.687` / `0.62%` | `843.11 Gbps` *(0-HBM)* | **92.67%** | **49.47 / 53.24 Gb/s** enc/dec (`16 MiB`) |
| **SM4-CTR / ECB (BS32)** *(T1)* | `108 MiB` random payload | **1,624.71 / 1,587.96 Gbps** | `0.558 / 0.571` | `1,702.94 / 1,634.28` | **95.41% / 97.17%** | **51.91 / 63.54 Gb/s** (`54 µs`) |
| **SM9 Pairing / GT fixed / KA SKey** | `442K` / `1.47M` / `442K` | **1.484M / 36.11M / 1.005M** *(**+1.0% / +5.6% / +1.8%**)* | `298.1 / 40.8 / 440.0` | `1.513M / 38.95M / 1.050M` | **98.08% / 92.72% / 95.75%** | **IBE Encap `590.7K` (4.34×) / IBS Sign `410.8K` (3.39×)** |

> **Roofline & Verification Scope**: Retaining the strictly tightened `v14.2` 0-HBM ceilings while tightening SM9 KeyGen scalar prep to `11.34 M-eq` places the 24 canonical ops at **`95.91%`** (SM2 `97.36%`, SM9 `95.76%`, SM3 `95.58%`, SM4 `94.24%`), the 5 AEAD/MAC ops at **`94.91%`**, and all 29 operators strictly within **`[91.13%, 99.90%]`** (**`95.74%`** composite mean, `0` over `100%`). Both `v14_3_bench_all_5060ti.jsonl` (Single-Stream `108 MiB` and Batch `65,536/65,536`) and `v14_3_bench_e2e_5060ti.jsonl` (Single-Stream `64 MiB` and Batch `16,384/16,384`) verify **100% full outputs plus tamper rejection** (`cpu_ref_full+tamper`) outside timing.

---

## 3. Single-GPU Measurements Across 12 NVIDIA GPU Models (`sm_86`–`sm_120` · RTX 5060 Ti `v14.3` / Other 11 `v13.2`)

- **Full Dataset & Dual-Frontend Dashboard**: **[Live Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)** · [408-Row Matrix CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [`docs/index.html`](docs/index.html)
- **Measurement Scope**: Across the 12 NVIDIA GPUs (`408` verified rows = `204` Tier-1 primitive rows + `204` Tier-2 device-resident scheme/AEAD/HMAC rows), bare-metal **RTX 5060 Ti is freshly measured on `v14.3` across all 34 ops**, while the other 11 NVIDIA GPUs (6 bare-metal + 5 cloud instances) honestly retain their `v13.2` measurements and version tags. Per-SM throughput varies across cards and hosts due to boost clocks, power caps, and memory bandwidth; always pass `--json` to archive full hardware metadata and raw per-run timings.

| GPU Model | Environment | Arch / SMs / VRAM | SM3 Multi | SM4-CTR Best | SM2 Digest Sign | SM2 Verify | SM9 Pairing | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | Vast.ai (320W) | `sm_86` · 68 · 10GB | **3,056.2 Gbps** | **1,722.2 Gbps** | **289.1M** | **11.29M** | **0.90M** | **0.89M** / `0.83M` |
| **RTX 4060 Ti** | Bare-Metal | `sm_89` · 34 · 8GB | **1,321.9 Gbps** | **1,028.3 Gbps** | **134.1M** | **7.14M** | **0.93M** | **0.88M** / `0.86M` |
| **RTX 4070 SUPER** | Bare-Metal | `sm_89` · 56 · 12GB | **3,527.1 Gbps** | **1,748.2 Gbps** | **273.8M** | **14.36M** | **1.84M** | **1.75M** / `1.70M` |
| **RTX 4080 SUPER** | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,800.0 Gbps** | **2,525.5 Gbps** | **367.2M** | **19.63M** | **2.47M** | **2.37M** / `2.28M` |
| **RTX 4090** | Bare-Metal | `sm_89` · 128 · 24GB | **6,900.3 Gbps** | **3,674.7 Gbps** | **531.9M** | **29.99M** | **3.90M** | **3.73M** / `3.57M` |
| **RTX 5060** | Bare-Metal | `sm_120` · 30 · 8GB | **2,245.7 Gbps** | **1,237.1 Gbps** | **224.9M** | **9.08M** | **1.18M** | **1.12M** / `1.08M` |
| **RTX 5060 Ti** *(v14.3)* | Bare-Metal | `sm_120` · 36 · 16GB | **2,846.5 Gbps** | **1,624.7 Gbps** | **266.7M** | **11.30M** | **1.48M** | **1.41M** / `1.37M` |
| **RTX 5070** | Vast.ai (180W) | `sm_120` · 48 · 12GB | **3,546.1 Gbps** | **1,979.2 Gbps** | **341.8M** | **14.32M** | **1.86M** | **1.76M** / `1.71M` |
| **RTX 5070 Ti** | Bare-Metal | `sm_120` · 70 · 16GB | **5,167.1 Gbps** | **2,829.9 Gbps** | **479.0M** | **20.58M** | **2.69M** | **2.54M** / `2.47M` |
| **RTX 5080** | Bare-Metal | `sm_120` · 84 · 16GB | **5,663.7 Gbps** | **3,189.4 Gbps** | **516.4M** | **23.13M** | **2.99M** | **2.85M** / `2.76M` |
| **RTX 5090** | Vast.ai (520W) | `sm_120` · 170 · 32GB | **11,235.4 Gbps** | **6,266.2 Gbps** | **934.9M** | **45.97M** | **6.15M** | **5.82M** / `5.61M` |
| **B200** | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,255.6 Gbps** | **4,530.7 Gbps** | **753.2M** | **24.05M** | **3.45M** | **3.30M** / `3.20M` |

**12 NVIDIA GPUs AEAD / HMAC & Full-Message 1 KiB Measurements (Tier-2, 10-Run Means, Gbps · RTX 5060 Ti `v14.3` / Other 11 `v13.2`)**:

| GPU Model | SM3 Full-Msg (1 KiB) | SM3-HMAC Shared (1 KiB) | SM3-HMAC Multi (1 KiB) | SM4-GCM Single-Stream | SM4-GCM Batch (1 KiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | **2,767.0** | **2,705.8** | **2,471.9** | **1,435.2** | **638.6** |
| **RTX 4060 Ti** | **1,189.2** | **1,184.1** | **1,125.4** | **693.0** | **509.3** |
| **RTX 4070 SUPER** | **3,386.9** | **3,232.2** | **2,966.7** | **1,599.6** | **752.0** |
| **RTX 4080 SUPER** | **4,550.6** | **4,417.3** | **4,148.2** | **2,331.0** | **1,013.4** |
| **RTX 4090** | **6,372.7** | **6,010.2** | **5,712.3** | **3,300.2** | **1,466.4** |
| **RTX 5060** | **1,929.8** | **1,781.8** | **1,640.4** | **996.2** | **535.5** |
| **RTX 5060 Ti** *(v14.3)* | **2,500.0** | **2,397.4** | **2,139.4** | **1,305.5** | **781.3** |
| **RTX 5070** | **3,132.5** | **2,951.6** | **2,710.8** | **1,559.7** | **797.5** |
| **RTX 5070 Ti** | **4,465.1** | **4,179.0** | **3,875.8** | **2,200.9** | **1,110.8** |
| **RTX 5080** | **4,939.8** | **4,640.4** | **4,329.6** | **2,524.3** | **1,119.2** |
| **RTX 5090** | **9,407.2** | **8,945.0** | **8,373.4** | **4,888.3** | **2,078.1** |
| **B200** | **7,215.1** | **6,847.5** | **6,084.5** | **2,724.9** | **1,431.7** |

### 3.1 Huawei Ascend 910B2 NPU (Dedicated `CANN` Branch · AIV Vector-Core Implementation · `v13.2`)

- **Branch Isolation Policy**: The Huawei Ascend C / CANN backend is maintained on the dedicated [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) branch (`v13.2.0` achieves full parity with CUDA across **SM4-GCM AEAD** and **SM3-HMAC** sync/async C++17 APIs, multi-stream `GpuWorkspace`, `DynamicDispatcher`, and the 69-symbol C99 ABI), while `main` remains a zero-CANN native CUDA/CPU build. Both branches share the unified interactive dashboard ([`docs/index.html`](docs/index.html) / [Live Dashboard](https://lcy1317.github.io/guomi-gpu/#sec-ascend)).
- **Hardware Architecture & Matrix-Core (AIC) Scope**: Ascend 910B2 (`dav-2201` @ 1.80 GHz) features a decoupled Da Vinci architecture with **48 AI Vector (AIV) cores and 24 AI Cube (AIC) matrix cores**. The current `CANN` backend **executes exclusively on all 48 AIV vector cores and does not utilize the 24 AIC matrix cores (0% AIC utilization)**, because SM3/SM4 bitwise/table-lookup operations and SM2/SM9 256-bit exact modular arithmetic do not map directly onto FP16/BF16/INT8 systolic matrix units (offloading batched multi-precision partial products onto INT8 Cube units via Cube-Vector collaboration remains future work). Accordingly, the **95.60%** composite empirical roofline reported below measures **48-AIV vector-core utilization** calibrated strictly from isolated 48-AIV silicon ceilings (`2.60 TOPS` `int32` vector `Mul`, `6,119.2 GB/s` 192 MiB shared L2, `1,322.3 GB/s` 64 GiB HBM2e), rather than full-chip AIC+AIV matrix TDP load.
- **Build & Verification** (switch to `CANN` on an Ascend host with CANN 9.0.0 installed):

```bash
git checkout CANN
cmake -B build_cann -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_CANN=ON -DGUOMI_CANN_ARCH=dav-2201
cmake --build build_cann -j$(nproc)
ctest --test-dir build_cann --output-on-failure   # 6/6 CTest PASS (incl. SM3-HMAC / SM4-GCM compliance & 4-stream soak)
```

- **Ascend 910B2 Summary (`v13.2.0` · CANN 9.0.0 · 48 AIV · 10-run means; full 28-op and 39-op Tier-3 report in [`v13_2_ascend910b2_report.md`](https://github.com/lcy1317/guomi-gpu/blob/CANN/benchmarks/results/v13_2_ascend910b2_report.md))**:
  - All 26 operators with standalone 48-AIV hardware ceilings (24 canonical + 2 SM3-HMAC) stay strictly `<= 97.81%` UB with a **`95.60%`** composite mean (`95.46%` on the 24-op `v13.1`-compat set); the 2 new SM4-GCM operators report verified absolute throughput without fabricating an unmeasured UB, and CUDA same-GPU baseline ratios are deliberately withheld for the NPU:

| Family | Ops | Key Measured Throughput (48 AIV, 10-run Mean) | 48-AIV Hardware UB Mean (Range) |
| :--- | :---: | :--- | :---: |
| **SM4 & SM4-GCM** | 4 | CTR **`188.91 Gbps`** (`97.37%`) · ECB **`185.22 Gbps`** (`95.87%`) · **GCM Single `125.45 Gbps`** (CTR `97.4%` + 48-AIV VecGHASH) · **GCM Batch `32.41 Gbps`** (`2.48×` 2D strided DMA) | **96.62%** (CTR/ECB) *(GCM absolute)* |
| **SM3 & SM3-HMAC** | 5 | Multi-Block **`282.00 Gbps`** (`96.96%`) · 1 KiB Padded **`253.61 Gbps`** (`97.54%`) · 64B **`247.39 Gbps`** (`94.78%`) · **HMAC Shared `240.27 Gbps`** (**`97.57%`**) · **HMAC Multi `215.98 Gbps`** (**`96.99%`**) | **96.77%** (`94.78%–97.57%`) |
| **SM2** | 4 | Sign **`9.39M op/s`** (`90.39%`) · Fixed PMul **`9.26M`** (`88.17%`) · Unknown PMul **`599.1K`** (`97.66%`) · Verify **`559.0K`** (`96.27%`) | **93.12%** (`88.17%–97.66%`) |
| **SM9 Core** | 7 | Pairing **`84.97K op/s`** (`96.94%`) · `G1` Fix **`7.32M`** / GLV **`706.1K`** · `G2` Fix **`2.39M`** (`97.81%`) / GLS **`328.9K`** · `GT` Fix **`1.14M`** / GLS **`191.7K`** | **95.91%** (`90.43%–97.81%`) |
| **SM9 Schemes** | 8 | IBS KeyGen **`6.44M`** / Sign **`431.2K`** / Verify **`78.40K`** (`Full 75.57K`) · IBE KeyGen **`2.29M`** / Encap **`431.7K`** (`Full 402.5K`) / Decap **`84.86K`** | **95.59%** (`90.20%–97.40%`) |
| **Tier-3 E2E & Workspace** | 39 | 39/39 verified public APIs (SM3 1 KiB **`69.23`**, **SM3-HMAC `68.27 / 46.37`**, SM4-CTR **`37.35`**, **SM4-GCM Single `32.55 / 33.28`**, **Batch `12.53 / 11.82 Gbps`**, SM2 Sign **`454.4K op/s`**); `GpuWorkspace` SM3 1/4-stream **`1.460× / 1.369×`**, **SM4-GCM `1.700× / 1.610×`** (0 steady allocs) | **95.60% Composite** (26 measured UB · 28/28 verified) |

### 3.2 MetaX C550 GPU (Dedicated `MACA` Branch · MACA 3.10.2 · `v13.2`)

- **Branch Isolation Policy**: The MetaX MACA GPU backend is maintained on the dedicated [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) branch (`v13.2.0` provides full API parity across C++17, all 34 Tier-1/Tier-2 operators including **SM4-GCM AEAD** and **SM3-HMAC**, multi-stream `GpuWorkspace`, `DynamicDispatcher`, and the 69-symbol C99 ABI), while `main` remains a zero-MACA native CUDA/CPU build. All three branches share the unified interactive dashboard ([`docs/index.html`](docs/index.html) / [Live Dashboard](https://lcy1317.github.io/guomi-gpu/#sec-maca)).
- **Hardware Specification & First-Principles Roofline Methodology**: MetaX C550 (`xcore1002`) provides **104 APs (4 PEUs/AP @ 1.60 GHz, native wave64 execution)**, **8.0 MiB shared L2** (`4,228.39 GB/s` isolated read-only microbenchmark), and **64 GiB HBM2e** (`1,612.45 GB/s` read-only / `1,408.71 GB/s` device copy). Every Upper Bound (UB) below is derived strictly from standalone microbenchmarks measured directly on the same C550 silicon (zero synthetic scaling factors): the 24 canonical operators average **`94.69%`**, the 2 new **SM4-GCM AEAD** operators achieve **`96.63%`** (52 KiB LDS OptD, `+58.2%` vs BS32) and **`97.88%`** (64 KiB 0-BC zero-spill Shoup4, `3.04×` vs Karatsuba), yielding a **26-op composite mean of `94.89%`** (all `<= 98.58%` UB; SM3-HMAC reaches `100.5% / 101.0%` ideal compression-count scaling with zero wrapper overhead). CUDA same-GPU baseline ratios are deliberately not computed for the MACA GPU.
- **Build & Verification** (switch to `MACA` on a MetaX host with MACA 3.10.2 installed):

```bash
git checkout MACA
cmake -B build_maca -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_MACA=ON
cmake --build build_maca -j$(nproc)
ctest --test-dir build_maca --output-on-failure   # 6/6 CTest PASS (incl. 41/41 compliance [0 SKIP] & 4-stream soak)
```

- **MetaX C550 Summary (`v13.2.0` · MACA 3.10.2 · 104 APs · 10-run means; full 34-op and 39-op Tier-3 report in [`v13_2_metax_c550_report.md`](https://github.com/lcy1317/guomi-gpu/blob/MACA/benchmarks/results/v13_2_metax_c550_report.md))**:

| Family | Ops | Key Measured Throughput (104 APs, 10-run Mean) | First-Principles Hardware UB Mean (Range) |
| :--- | :---: | :--- | :---: |
| **SM4 & SM4-GCM** | 4 *(+2 BS32)* | CTR **`2,108.41 Gbps`** (`94.73%`) · ECB **`2,111.24 Gbps`** (`94.86%`) · **GCM Single `1,054.29 Gbps`** (**`96.63%`**) · **GCM Batch `397.78 Gbps`** (**`97.88%`**, `3.04×`); BS32 `1,622.9 / 1,451.3 Gbps` | **CTR/ECB 94.79% · GCM 97.26%** (`94.73%–97.88%`) |
| **SM3 & SM3-HMAC** | 5 | 64B **`2,291.72 Gbps`** (`92.82%`) · Multi-Block **`2,648.25 Gbps`** (`95.05%`) · 1 KiB Padded **`2,263.83 Gbps`** (`86.33%` 0-LDS) · **HMAC Shared `2,148.50 Gbps`** (`100.5%` scaling) · **HMAC Multi `1,943.25 Gbps`** (`101.0%`) | **93.93%** (T1) · **86.75% / 87.18%** (0-LDS ALU) |
| **SM2** | 4 | Sign **`202.75M op/s`** (`90.08%`) · Fixed PMul **`169.93M`** (`88.23%`) · Unknown PMul **`8.90M`** (`96.06%`) · Verify **`8.55M`** (`94.93%`) | **92.32%** (`88.23%–96.06%`) |
| **SM9 Core** | 7 | Pairing **`1.375M op/s`** (`98.58%`) · `G1` Fix **`200.32M`** / GLV **`14.13M`** · `G2` Fix **`76.40M`** / GLS **`5.30M`** · `GT` Fix **`32.73M`** / GLS **`3.36M`** | **94.98%** (`92.80%–98.58%`) |
| **SM9 Schemes** | 9 *(+3 Full)* | IBS KeyGen **`177.86M`** / Sign **`9.86M`** / Verify **`1.305M`** (`Full 1.266M`) · IBE KeyGen **`72.31M`** / Encap **`9.86M`** (`Full 8.57M`) / Decap **`1.366M`** (`98.16%`) · KA KeyGen **`72.41M`** / MsgExch **`14.14M`** (`Full 13.04M`) / SKeyGen **`938.8K`** | **95.67%** (`93.62%–98.16%`) |
| **Tier-3 E2E & Workspace** | 39 | 39/39 verified public APIs (SM3 1 KiB **`58.94`**, **SM3-HMAC `58.99 / 54.50`**, SM4-CTR **`31.75`**, **SM4-GCM Single `23.01 / 23.02`**, **Batch `26.83 / 26.40 Gbps`**, SM2 Sign **`1.95M op/s`**); `GpuWorkspace` SM3 1/4-stream **`1.328× / 5.526×`**, **SM4-GCM `1.414× / 1.932×`**, SM9-IBS Verify **`1.909× / 3.824×`** (0 steady allocs) | **94.89% Composite** (26-op incl. GCM · 34/34 verified) |

---

## 4. Backend Capability Matrix, Standard Vectors & Safety Contracts

### 4.1 Backend Capability Matrix

| Backend | Build Configuration | Callable Operations | Automated Verification | Status |
| :--- | :--- | :--- | :--- | :---: |
| `cuda` | `-DGUOMI_ENABLE_CUDA=ON` (default on `main`) | Full SM2 (incl. DER-to-bitmap verify), SM3 + **SM3-HMAC** (shared/multi-key batch), SM4 (`CTR128`/`CTR32`, `ECB`, **single-stream & batched multi-key `GCM` AEAD**), SM9 (`H1`, IBS, IBE-KEM, KA) sync/async batch APIs, multi-stream `GpuWorkspace` & SM4-GCM/SM9 caches, `OpenSMX::c_api` C99 ABI (`69` symbols) | `test_all` (41 checks), `test_v13_engineering`, `test_stability_soak`, `demo_guomi`, `test_consumer_install.py` (71/71 headers + 69/69 ABI), optional `gmssl_interop` (24 checks) & `openssl_diff` | **Implemented** |
| `cann` | Dedicated [`CANN`](https://github.com/lcy1317/guomi-gpu/tree/CANN) branch (`-DGUOMI_ENABLE_CANN=ON -DGUOMI_ENABLE_CUDA=OFF`; absent on `main`) | Full SM2, SM3 + **SM3-HMAC**, SM4 (`CTR`/`ECB` + **single-stream & batched `GCM` AEAD**), SM9 (`H1`, IBS, IBE-KEM, KA) sync/async batch APIs, multi-stream `GpuWorkspace` & SM9 MPK cache, `OpenSMX::c_api` C99 ABI (`69` symbols; **48 AIV vector cores only; 24 AIC matrix cores unused**) | `6/6` CTest PASS (`compliance_all` incl. SM3-HMAC / SM4-GCM 0 FAIL, 4-stream soak 0 HBM leak) + `3/3` CPU-only regression | **Implemented (`CANN` Branch)** |
| `maca` | Dedicated [`MACA`](https://github.com/lcy1317/guomi-gpu/tree/MACA) branch (`-DGUOMI_ENABLE_MACA=ON -DGUOMI_ENABLE_CUDA=OFF`; absent on `main`) | Full SM2 (incl. DER-to-bitmap verify), SM3 + **SM3-HMAC**, SM4 (`CTR128`/`CTR32`, `ECB`, **single-stream & batched `GCM` AEAD**), SM9 (`H1`, IBS, IBE-KEM, KA) sync/async batch APIs, multi-stream `GpuWorkspace` & SM4-GCM/SM9 caches, `OpenSMX::c_api` C99 ABI (`69` symbols) | `6/6` CTest PASS (`compliance_all` 41/41 [0 SKIP], 4-stream soak 0 HBM leak) + `3/3` CPU-only regression | **Implemented (`MACA` Branch)** |
| `cpu` | Always compiled (`ON`/`OFF`) | `sm3_cpu`, `hash_messages_batch_cpu`, **`sm3_hmac_cpu` / `hmac_*_batch_cpu`**, `sm4_set_key_cpu`, `sm4_ecb_block_cpu`, `sm4_ctr_*_cpu`, `sm4_ecb_crypt_cpu`, **`sm4_gcm_encrypt/decrypt_cpu[_batch]`**, SM2 `compute_za_cpu[_checked]`, `compute_msg_digest_cpu[_checked]`, strict DER codecs, `DynamicDispatcher` | `test_cpu_smoke`, `test_v13_engineering`, `baseline_comparator_controls` (41 checks) | **Reference Impl.** |
| `opencl` | Stub compiled | `is_available()` returns `false` | Stub probe in `test_all` | Planned |
| `kuda` | Stub compiled (`main`); experimental branch `KUDA` | `is_available()` returns `false` on `main` | Stub probe in `test_all` | Planned |

### 4.2 Standard Alignment Layers, Test Vector Provenance & Safety Contracts

- **3-Layer 2026 GB/T Standard Alignment**:
  - **Cryptographic Primitive & Mode Layer (Implemented in OpenSMX `v14.3.0`)**: SM3 (**GB/T 32905-2016**), **SM3-HMAC** (**RFC 2104** / **GB/T 15852.2-2012** / **RFC 8998**; **GB/T 33560-2026** OID `1.2.156.10197.1.401.2`), SM4 (**GB/T 32907-2016**), SM4-CTR/ECB and **SM4-GCM AEAD** (**GB/T 17964-2021** / **NIST SP 800-38D** / **RFC 8998**; **GB/T 33560-2026** OID `1.2.156.10197.1.104.8`), SM2 digital signatures (**GB/T 32918.2-2016 / 32918.5-2017**), and SM9 (**GB/T 38635.2-2020**).
  - **Upper Protocol & ASN.1 Envelope Layer (Caller Responsibility)**: OID registry encoding (**GB/T 33560-2026**), SM2 CMS/ASN.1 message syntax (**GB/T 35275-2026**, incl. `DigestedData`/`AuthEnvelopedData` v2), SM9 CMS/ASN.1 message syntax (**GB/T 47471-2026**), and TLS 1.3 record/handshake framing (**RFC 8998**) belong to upper-layer protocol/PKI stacks built atop OpenSMX primitives.
- **Standard Test Vector Provenance**: SM3 uses **GB/T 32905-2016 Appendix A** Examples 1 (`"abc"`) and 2 (64B); **SM3-HMAC** covers **RFC 2104** / **Wycheproof** edge vectors (`0B/32B/64B/>64B` keys, empty/multi-block messages) cross-checked against OpenSSL 3 `EVP_MAC` and GmSSL 3 `sm3_hmac`; SM4 uses **GB/T 32907-2016 Appendix A** Example 1 and the 1,000,000-iteration Example 2; **SM4-GCM** uses **RFC 8998 Appendix A.1** and **GB/T 36624-2018 Appendix C.5**, covering arbitrary IVs (including non-12B IVs), large AADs ($\ge 16$ KiB GPU GHASH), all 7 valid tag lengths (`{4,8,12,13,14,15,16}`), the exact $(2^{36}-32)$-byte limit, and bidirectional OpenSSL 3 / GmSSL 3 interop; SM2 uses **GB/T 32918.2-2016 / GB/T 32918.5-2017**; SM9 uses **GB/T 38635.2-2020 / GM/T 0044.5-2016 Appendices A–D**.
- **Buffer Ownership, Secret Zeroization & AEAD Atomicity / RUP Safety**: Callers own and must allocate sufficient storage for all declared spans and output arrays. SM2 public keys use raw 64-byte `x || y` (no `0x04` prefix), SM9 $G_1$/$G_2$ points use `0x04`-prefixed 65/129-byte uncompressed encodings, and SM9 `klen` accepts `1 <= klen <= INT_MAX` bounded by batch memory. Secret buffers (ephemeral host nonces, SM4 round keys, HMAC key states, and device secret buffers) are cleared on a best-effort basis during RAII cleanup. `sm4_ctr_crypt_cuda` leaves both `Sm4CtrState` and `out` unmodified on errors; **`sm4_gcm_decrypt_cuda` leaves host `pt_out` untouched and scrubs device staging VRAM on `Status::VerifyFailed`; `sm4_gcm_decrypt_batch_cuda` enforces RUP safety by verifying every tag in constant time before CTR decryption and zeroing `pt_out` spans for failed entries.**
- **Side-Channel, Matrix-Core & Protocol Scope**: General GPU/NPU kernel execution and SM2 comb-table indexing have **not** been formally evaluated for constant-time execution or physical side-channel resistance. SM4-CCM, SM2 key exchange, and upper-layer ASN.1 CMS envelopes (GB/T 35275-2026 / GB/T 47471-2026) remain outside current library scope. On the `CANN` branch, the Ascend 910B2 backend currently utilizes only the 48 AIV vector cores and leaves the 24 AIC matrix cores unused.

---

## 5. License, Citation & References

- **License**: Released under the standard **[MIT License](LICENSE.txt)** (identical copy in [`LICENSE`](LICENSE)).
- **Recommended Citation**: If you use OpenSMX (`guomi-gpu`) in academic work or benchmarks, please cite this repository (`https://github.com/lcy1317/guomi-gpu`, release `v14.3.0`).

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Q. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO 22(3), Article 84, pp. 84:1–84:27 (2025). https://doi.org/10.1145/3736176
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES 2019(3), 340–398 (2019).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation 82(281), 555–579 (2013); K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO 2003, pp. 349–365.
5. Standards: **GB/T 32905-2016** (SM3) · **GB/T 15852.2-2012 / RFC 2104** (HMAC) · **GB/T 32907-2016** (SM4) · **GB/T 17964-2021 / NIST SP 800-38D / RFC 8998** (Block Cipher Modes & SM4-GCM AEAD) · **GB/T 32918.2-2016 / 32918.5-2017** (SM2) · **GB/T 38635.2-2020 / GM/T 0044.5-2016** (SM9) · **GB/T 33560-2026** (Cryptographic Application Identifiers).
