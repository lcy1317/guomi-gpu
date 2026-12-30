# OpenSMX (`guomi-gpu`)

[![OpenSMX CI](https://github.com/lcy1317/guomi-gpu/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lcy1317/guomi-gpu/actions/workflows/ci.yml)

[简体中文](README.md) | **English** · [Open-source comparisons](#open-source-comparisons)

Modular C++17, C99, and CUDA batch cryptography library for ISO/IEC- and GB/T-standardized ShangMi algorithms (**SM2 / SM3 / SM4 / SM9**), featuring independently buildable per-algorithm components, standard CMake installation (`find_package(OpenSMX)`, `pkg-config`), a stable C99 ABI (`OpenSMX::c_api`), reusable multi-stream GPU workspaces (`GpuWorkspace`), a per-machine calibrated CPU/GPU dynamic dispatcher (`DynamicDispatcher`), and always-available CPU reference implementations. The same source tree supports CUDA, Ascend CANN, MetaX MACA and [KUDA on Linux with NVIDIA GPUs](src/backends/kuda/README.md). See the [build matrix](docs/backends.md).

- **Version**: `v15.0.0` (SM9 folded Bernstein-Yang `mod_inv_divsteps` + 8-warp `k_miller_small<true>` + 6-lane 96-reg `k_small_sq40` + 2-lane `subgroup_dbl`, SM2 `sm_120` 4-role fused `k_sm2_sign_messages<128>` + 2 MiB per-context scrubbed `Sm2Temporary`, and optional `GUOMI_ENABLE_HOST_ASSIST` AVX2/GFNI/VPCLMULQDQ split for large pageable Tier-3 SM3/SM4 [default ON, disable via `-DGUOMI_ENABLE_HOST_ASSIST=OFF`, never used on Tier-1/2]: on Tier-1, **`G1 fixed PM`** climbs `+0.85%` to **`207.99M op/s`** (`97.32%` UB) and **`SM9-IBS KeyGen`** `+0.85%` to **`184.94M op/s`** (`96.19%` UB); under unchanged `v14.6` strictly tightened ceilings (`0` over `100%`, zero relaxation), **29-op composite UB rises to `95.97%`, 24-op canonical mean hits `96.00%`, and 5-op AEAD/MAC mean reaches `95.83%`** (`[91.31%, 99.06%]`, SM9 family crosses 96% at **`96.05%`**); pure-GPU Tier-3 lifts **SM2 Raw Sign `19.68M` (`1.27×`) / Sign+DER `16.11M` (`1.21×`)**, **SM2 Raw Verify `17.80M` (`1.18×`) / DER+Verify `16.91M` (`1.15×`)**, **SM9-IBE Decap `506.0K` (`1.17×`, `N=1` `2.03 ms` = `1.21×`)**, **SM9-IBS Verify `494.2K` (`1.10×`, `N=1` `1.95 ms` = `1.14×`)**, **SM9-KA SKeyGen `342.9K / 346.0K` (`1.06×`, `N=1` `2.19 / 2.18 ms` = `1.21×`)**, and **SM9-IBS KeyGen `6.59M` (`1.05×`)**; with default `GUOMI_ENABLE_HOST_ASSIST=ON` (20-thread Core Ultra 7 265K), large pageable **SM3 Full reaches `202.25 Gbps` (`OFF 159.72`) / SM3-HMAC `207.96 / 187.10 Gbps` (`OFF 162.53 / 142.11`)**, **SM4-ECB `199.44 Gbps` (`OFF 76.53`) / SM4-CTR `162.46 Gbps` (`OFF 68.94`) / SM4-GCM Single `137.20 / 133.32 Gbps` (`OFF 73.67 / 67.00`) / Batch `111.35 / 137.69 Gbps` (`OFF 61.20 / 61.84`)**; preserves `SOVERSION 1` C99 ABI (`71/71` C++ decls + `69/69` C99 symbols across all 6 SM archs); previous releases at tags [`v14.6`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.6), [`v14.5`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.5), [`v14.4`](https://github.com/lcy1317/guomi-gpu/releases/tag/v14.4) down to [`v12.0`](https://github.com/lcy1317/guomi-gpu/releases/tag/v12.0)) · **License**: [MIT License](LICENSE.txt) ([`LICENSE`](LICENSE))
- **Verified Toolchains**:
  - `sm_120` (RTX 5060 Ti, 16 GB): **CUDA 13.2.78** + GCC 13.3 + CMake ≥ 3.18
  - `sm_89` (RTX 4090, 24 GB): **CUDA 12.9.86** + CMake ≥ 3.18 *(Note: CUDA 12.9.86 `ptxas` crashes compiling `sm9_api_cuda.cu` for `sm_120`; accordingly, default CMake selects `80;86;89;90` on CUDA `< 13.0` and `80;86;89;90;100;120` on CUDA `>= 13.0` unless `-DCMAKE_CUDA_ARCHITECTURES` is passed explicitly.)*
  - CPU-only (`-DGUOMI_ENABLE_CUDA=OFF`): links cleanly without the CUDA Toolkit and passes `cpu_smoke`, `v13_engineering`, and `baseline_comparator_controls` via CTest.
  - Huawei Ascend `dav-2201` (Ascend 910B2, 64 GiB HBM2e): **CANN 9.0.0** + `bisheng` + GCC 12.3.1 (openEuler 24.03 `aarch64`).
  - MetaX `xcore1002` (MetaX C550, 64 GiB HBM2e): **MACA 3.10.2** (`mxcc` `-offload-arch native`) + GCC 13.3 + Ninja (Ubuntu Linux `x86_64`). Default CMake builds stay zero-CANN/zero-MACA native CUDA/CPU, with CANN and MACA enabled opt-in from the same source tree (see [`docs/backends.md`](docs/backends.md)).
- **Modular Packaging, Multi-Stream Reuse & Verification (`v15.0`)**:
  - **Independent Builds & 100% Linkable Installed Headers**: Building SM3-only (`-DGUOMI_ENABLE_SM3=ON -DGUOMI_ENABLE_SM2=OFF -DGUOMI_ENABLE_SM4=OFF -DGUOMI_ENABLE_SM9=OFF`) maintains **zero** SM2/SM4/SM9 or benchmark symbols verified via `nm` (`15/15` SM3+HMAC declarations link cleanly). [`tests/test_consumer_install.py`](tests/test_consumer_install.py) verifies all **`71/71`** non-inline declarations in installed `sm2.h`/`sm3.h`/`sm4.h`/`sm9.h` link cleanly, and verifies `libopensmx_c.so.15.0.0` (`SOVERSION 1`) exports an exact **`69/69`** match against installed `opensmx_c.h` with 0 leaked C++ symbols.
  - **Reusable Multi-Stream Workspace & Persistent Caching ([`benchmarks/results/v15_0_workspace_5060ti.csv`](benchmarks/results/v15_0_workspace_5060ti.csv), `bench_workspace`, 8 interleaved blocks, full per-call output verification)**: `GpuWorkspace` (dedicated `cudaStreamNonBlocking` per workspace + grow-only 256B-aligned device/pinned-host arenas + per-key 76 KiB SM4-GCM GHASH/BS32 table cache + cached SM9 `P_pub_s`/`P_pub_e` tables, zero global `cudaDeviceSynchronize()`) yields on RTX 5060 Ti: SM3 (`N=1024 × 1 KiB`) **`1.54×`** single-stream (`180.3 -> 117.2 µs/batch`) and **`3.10×`** 4-stream (`7.03M -> 21.78M op/s`; multi-stream SM3 concurrency varies with host memory/PCIe topology); **SM4-GCM (`1 MiB` single-stream AEAD)** sustains **`287.2 µs/batch`** (**`2.44×`** faster than `v13.2` `701.1 µs`, **`1.57×`** paired vs legacy `450.3 µs`) and **`2.06×`** 4-stream (`3,123 -> 6,447 op/s`, `0` steady allocs); for SM9-IBS verify (`N=64`), `v15.0`'s 8-warp `k_miller_small<true>` + 96-reg `k_small_sq40` further lowers standalone latency to `2.00 ms`, making single-stream workspace (`6.91 ms/batch`, retaining the 1-thread pairing path) `0.29×` vs standalone while **4-stream workspace still leads `1.14×`** (`32,838 -> 37,300 op/s`, `0` steady allocs, `320/320` MPK hits). The 5-op calibration profile is archived in [`benchmarks/results/v15_0_calibration_5060ti.json`](benchmarks/results/v15_0_calibration_5060ti.json).
  - **Compliance, Cross-Library & Stability Verification**: A full CUDA build registers `cpu_smoke`, `v13_engineering` (including SM2 sparse/empty span fallback, DER boundary/overlap, `511/512/513` & `2047/2048/2049` parallel CSPRNG boundaries, SM2 128–4,608 pubkey cache rotation & invalid-key rejection, SM3 `Packed32` multi-key pipelining & `>= 32 MiB` overlapping tail output checks, SM4 32 MiB+ full-duplex/segmented CTR32/CTR128 carry & exhaustion guards, dense `8,197 × 1 KiB` batch GCM tamper & rejected-record wipes, uneven GCM partitions plus `batch_workspace_size` overflow guards, SM9 30-pair cooperative block-boundary rejection bitmaps, KA `1..1024` vs `1025` 2-pass G1 overlap agreement, IBS/IBE master-key alternation & in-place switch checks, IBE decapsulation `2048/2049` cutoff & invalid tail-point/privkey exposure guards, plus first-verify MPK-hit assertions), `compliance_all` (**`41`** internal checks including RFC 8998 / Wycheproof / arbitrary IV·AAD·Tag·RUP guards), `v13_stability_soak` (4-stream multi-algorithm soak with `0` steady-state workspace pool allocs, `0 bytes` sampled free VRAM net drop, and 16-lifecycle create/destroy churn check; exits `77` = CTest `Skipped` when no GPU is visible), `integration_demo`, and `baseline_comparator_controls` (41 integrity checks including Tier-1/Tier-2 payload-byte semantics); optional targets add `gmssl_interop` ([GmSSL 3.x](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d), **`24`** checks including bidirectional SM3-HMAC and SM4-GCM interop) and `openssl_diff` (OpenSSL 3.x differential suite verified under both `GUOMI_ENABLE_HOST_ASSIST=ON` and `OFF`).
- **Host-to-Host Tier-3 Summary (RTX 5060 Ti + 20-thread Core Ultra 7 265K, `v15.0`; `OFF` = pure-CUDA `-DGUOMI_ENABLE_HOST_ASSIST=OFF` control)**: **`202.25 Gb/s`** padded 1 KiB SM3 (`OFF 159.72`), **`207.96 Gb/s`** shared-key SM3-HMAC (`OFF 162.53`) / **`187.10 Gb/s`** multi-key SM3-HMAC (`OFF 142.11`, `N=65,536 × 1 KiB`), **`162.46 Gb/s`** SM4-CTR128 (`OFF 68.94`, `64 MiB`), **`199.44 Gb/s`** SM4-ECB (`OFF 76.53`, `64 MiB`), **`137.20 / 133.32 Gb/s`** single-stream SM4-GCM encrypt/decrypt (`OFF 73.67 / 67.00`, `64 MiB`), **`111.35 / 137.69 Gb/s`** batched multi-key SM4-GCM encrypt/decrypt (`OFF 61.20 / 61.84`, `16,384 × 1 KiB`); SM2 & SM9 execute **strictly on GPU**: **`19.68M op/s`** SM2 64B raw signing (**`1.27×`**, Sign+DER **`16.11M op/s`** = **`1.21×`**, `N=1` `178 µs`), **`17.80M op/s`** SM2 verification (**`1.18×`**, DER+Verify **`16.91M op/s`** = **`1.15×`**, `N=1` `607 µs`), **`6.59M op/s`** SM9-IBS KeyGen (**`1.05×`**, `N=1` **`142 µs`**), **`911.2K op/s`** SM9-IBS Sign (`OFF 975.0K`, `N=1` `0.86 ms`), **`494.2K op/s`** SM9-IBS Verify (**`1.10×`**, `N=1` **`1.95 ms`** = **`1.14×`**), **`1.58M op/s`** SM9-IBE Encap (`1.02×`, `N=1` **`0.41 ms`**), **`506.0K op/s`** SM9-IBE Decap (**`1.17×`**, `N=1` **`2.03 ms`** = **`1.21×`**), **`4.30M op/s`** SM9-KA MsgExch (`1.03×`, `N=1` **`192 µs`**), **`342.9K / 346.0K op/s`** SM9-KA SKeyGen (**`1.06× / 1.06×`**, `N=1` **`2.19 / 2.18 ms`** = **`1.21× / 1.22×`**), and paired 1 KiB SM3 GPU-vs-8-thread OpenSSL 3 first median crossover at **`N=256–512`** (`33/33` GPU wins at `N=512`) peaking at **`4.22×`** (`N=16,384`) on an Intel Core Ultra 7 265K host.
- **14-Accelerator Matrix & Dual-Frontend Dashboard (All 12 NVIDIA GPUs `v15.0` · Ascend 910B2 / MetaX C550 `v13.2`)**: 408 verified rows across all **12 NVIDIA GPUs** (`sm_86`–`sm_120`; `204` Tier-1 primitive rows + `204` Tier-2 device-resident scheme/AEAD/HMAC rows — **all 12 freshly measured and verified on `v15.0`**, reaching **1,057.9M op/s** SM2 Sign, **12,085.4 Gbps** SM3 Multi-Block, and **6.57M op/s** Pairing on RTX 5090, and **5.89×–34.29×** [Pairing **6.00×**] vs GAPS Table 4 on an identical RTX 3080; full-fleet validation also caught and fixed a CUDA 13.2 `sm_86`/`sm_89` `ptxas` prologue stack-sinking codegen bug in `k_sm9_miller_v6`), **Huawei Ascend 910B2** (28 verified 10-run rows on the historical `CANN` `v13.2` build, utilizing only the 48 AIV vector cores with 0% AIC matrix-core usage, **95.60%** 26-op measured-UB empirical roofline mean including SM3-HMAC `97.57% / 96.99%` UB plus SM4-GCM `125.45 / 32.41 Gbps`), and **MetaX C550** (34 verified 10-run rows on the historical `MACA` `v13.2` build, **94.89%** 26-op first-principles silicon roofline mean with **97.26%** SM4-GCM mean — **14 accelerators / 470 verified rows** in the interactive dashboard) · **[Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)** · [NVIDIA 12-GPU Matrix CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [Ascend 910B2 historical report](benchmarks/results/v13_2_ascend910b2_report.md) · [MetaX C550 historical report](benchmarks/results/v13_2_metax_c550_report.md).

## Open-source comparisons

### Same-device measurements on 12 GPUs

[Interactive grid](docs/fleet.html) · [288 measured pairs](docs/fleet.csv) · [Fastest peer per workload](docs/fleet-best.csv) · [Per-GPU results, raw samples and reproduction](benchmarks/comparisons/fleet/README.md)

On 2026-12-28 we compared OpenSMX v15 with seven open-source projects on **seven bare-metal GPUs and five Vast.ai instance GPUs**. Each pair used the same GPU for 36 measured rounds with full output checks. For each workload on each GPU we selected the fastest measured peer and retained the OpenSMX timing from that pair. OpenSMX led in **154 of 156** such comparisons and **286 of 288** individual pairs.

| Device-resident workload | Fastest measured peer on all 12 GPUs | Ratio range | Median ratio |
|---|---|---:|---:|
| SM3 full digest, 65,536 × 1 KiB | GmSSL OpenCL | 1.69–5.03× | **3.31×** |
| SM4-ECB, 64 MiB | sunm1996/SM4cuda | 1.13–1.61× | **1.46×** |
| SM4-CTR32, 64 MiB | caixianzhang/SM4-GCM encryption kernel with big-endian adapter | 1.16–1.52× | **1.43×** |

OpenSMX led in all 192 device-resident pairs. Both losses came from the 108 MiB SM4-CTR32 host API on the RTX 4080 SUPER. Throughput relative to sydnash was 0.79× with host assist off and 0.70× with it on. A second host measured 1.55× and 1.56×. Removing the 810 MHz memory lock on the same bare-metal 4070 SUPER at 145 W raised full SM3 digest throughput from 239.89 to 2,896.62 Gb/s. The original grid and the [48 retest pairs](benchmarks/comparisons/fleet/README.md#显存解锁与换机复测) are reported separately.

### RTX 5060 Ti local study

[Interactive comparison](https://lcy1317.github.io/guomi-gpu/compare.html?lang=en) · [Local page](docs/compare.html) · [27 GPU comparisons](docs/compare-gpu.csv) · [All 163 measurements](docs/compare.csv) · [Revisions, raw samples and reproduction](benchmarks/comparisons/README.md)

We compared 10 external projects on one **RTX 5060 Ti 16 GB + Core Ultra 7 265K** host. Eight ran on the same GPU and three supplied CPU baselines. GmSSL ran on both. The ratio is OpenSMX throughput divided by the paired baseline throughput.

### Same-GPU comparisons

The fastest peer in each workload appears first. Each pair ran for 36 measured rounds with host assist off and full output checks against OpenSSL. SM3 hashes 65,536 independent 1 KiB messages. SM4 encrypts 64 MiB under one key. These timings cover device work only.

| GPU project | Workload | OpenSMX v15 | Peer | Ratio |
|---|---|---:|---:|---:|
| [guanzhi/GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) · OpenCL | SM3 full digest | 2,203.32 Gb/s | 585.47 Gb/s | 3.76× |
| [lwzhenglittle/triton-crypto-kernels](https://github.com/lwzhenglittle/triton-crypto-kernels/tree/958272eef7084aca21523e70ff2d73a2a87caaa4) · Triton/CUDA | SM3 full digest | 2,171.95 Gb/s | 484.78 Gb/s | 4.48× |
| [firefrogliu/sm3_gpu_cpu](https://github.com/firefrogliu/sm3_gpu_cpu/tree/f7bccb3340c159a23a344cfae2d9fb971a0ed771) · CUDA | SM3 full digest | 2,221.12 Gb/s | 348.09 Gb/s | 6.38× |
| [sunm1996/SM4cuda](https://github.com/sunm1996/SM4cuda/tree/1c6f79685ac9a1b082b89582153a80235afda610) · CUDA | SM4-ECB | 1,492.24 Gb/s | 928.30 Gb/s | 1.61× |
| [BESTICSP/SM4-CTR](https://github.com/BESTICSP/SM4-CTR/tree/f265433f88926d99e3c55311c4ab9c311d9cc2d2) · CUDA | SM4-ECB | 1,492.24 Gb/s | 53.74 Gb/s | 27.77× |
| [waderwu/guomi](https://github.com/waderwu/guomi/tree/0b78526ea42913a95ce4152ed6a59d01fd875f9d) · CUDA | SM4-ECB | 1,507.73 Gb/s | 24.92 Gb/s | 60.49× |
| [caixianzhang/SM4-GCM](https://github.com/caixianzhang/SM4-GCM/tree/b271885bcc42de2a965f8384025465828a9bc61a) · CUDA | SM4-CTR32 BE adapter | 1,504.21 Gb/s | 1,007.67 Gb/s | 1.49× |
| [guanzhi/GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) · OpenCL | SM4-CTR32 | 1,462.83 Gb/s | 55.35 Gb/s | 26.43× |
| [sydnash/sm4_cuda_ctr](https://github.com/sydnash/sm4_cuda_ctr/tree/e2d29f0869500518aaf62c4e5e3ce34f9e8ca576) · CUDA | SM4-CTR32 | 1,506.71 Gb/s | 54.85 Gb/s | 27.47× |

We wrote batch wrappers for the GmSSL SM3 device functions and firefrogliu. BESTICSP and sunm1996 have similar ECB kernels and share the same OpenSMX samples. The caixianzhang test times CTR32 encryption including byte-order conversion and excludes GCM authentication. After rebuilding six drivers, OpenSMX led all 18 [repeated comparisons](benchmarks/comparisons/rtx5060ti/repeat/). The largest relative change in the throughput ratio was 1.37%.

### Transfers and host APIs

| Reference | Workload and configuration | OpenSMX v15 | Reference rate | Ratio |
|---|---|---:|---:|---:|
| [guanzhi/GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) · OpenCL | SM3 full digest, 65,536 × 1 KiB with transfers | 114.09 Gb/s | 99.10 Gb/s | 1.15× |
| [lwzhenglittle/triton-crypto-kernels](https://github.com/lwzhenglittle/triton-crypto-kernels/tree/958272eef7084aca21523e70ff2d73a2a87caaa4) · Triton/CUDA | Same batch with PyTorch transfers | 130.23 Gb/s | 107.39 Gb/s | 1.21× |
| [firefrogliu/sm3_gpu_cpu](https://github.com/firefrogliu/sm3_gpu_cpu/tree/f7bccb3340c159a23a344cfae2d9fb971a0ed771) · CUDA | SM3 full digest, 65,536 × 1 KiB, shared copy harness | 130.38 Gb/s | 99.71 Gb/s | 1.31× |
| [guanzhi/GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) · OpenCL | SM4-CTR32, 64 MiB, preallocated, with transfers | 56.54 Gb/s | 28.40 Gb/s | 1.99× |
| [sydnash/sm4_cuda_ctr](https://github.com/sydnash/sm4_cuda_ctr/tree/e2d29f0869500518aaf62c4e5e3ce34f9e8ca576) · CUDA | SM4-CTR32, 64 MiB, host assist off | 64.02 Gb/s | 27.76 Gb/s | 2.31× |
| [OpenSSL 3.0.13](https://github.com/openssl/openssl/tree/openssl-3.0.13) · 20 CPU threads | SM2 digest verification, 65,536 items | 9,438,538/s | 92,242/s | 102.32× |
| [GmSSL](https://github.com/guanzhi/GmSSL/tree/24ae482701a7b124826c382fffc55c19f76d475d) · 20 CPU threads | SM4-GCM, 16,384 × 1 KiB, independent keys | 55.76 Gb/s | 6.47 Gb/s | 8.62× |
| [gmsm v0.45.7](https://github.com/emmansun/gmsm/tree/v0.45.7) · 20 Go workers | Same SM4-GCM input sequence | 55.15 Gb/s | 31.39 Gb/s | 1.76× |
| GmSSL · 20 CPU threads | SM9-IBS verification, fixed master public key, 1,024 items | 495,014/s | 1,436/s | 344.60× |
| OpenSSL · 1 CPU thread | SM3, 64 × 1 KiB, default build | 3.51 Gb/s | 4.09 Gb/s | 0.86× |

Each GCM comparison remeasured OpenSMX and checked every ciphertext and tag. The SM9 result includes reuse of a public pairing across the batch. A single CPU thread won the small SM3 case. [Archived references, literature and excluded checks](benchmarks/comparisons/README.md#references) are listed separately.

---

## 1. Quick Start

[GitHub Actions](https://github.com/lcy1317/guomi-gpu/actions/workflows/ci.yml) runs on pushes and pull requests and supports manual runs. The CPU job runs tests and checks the installed C99 and C++17 interfaces and published benchmark data. Three more jobs compile, link and verify native GPU code for all four algorithms with CUDA 12.9 (`sm_89`), CUDA 13.2 (`sm_120`) and KUDA (NVCC 13.2, `sm_120`). GPU runtime tests, performance measurements and MACA and CANN validation run separately on the corresponding hardware.

**CPU use by large host API calls**　The source tree enables `GUOMI_ENABLE_HOST_ASSIST` by default. On Linux x86-64, CUDA handles the first part of the workload while up to 19 CPU workers process a disjoint suffix. The worker count leaves one logical CPU for the caller. To reserve CPU capacity for other services, configure with `-DGUOMI_ENABLE_HOST_ASSIST=OFF`. This disables the SM3 and SM4 compute split. Device-resident Tier-1 and Tier-2 tests do not use it. Record the CPU, available cores and build switch when comparing Tier-3 host throughput. Section 2.3 below reports the `v15.0.0` measurements for both default `GUOMI_ENABLE_HOST_ASSIST=ON` (Intel Core Ultra 7 265K, 20 threads) and pure-CUDA `OFF` controls.

- SM3 uses AVX2 for at least 16,384 densely packed equal-length messages in pageable memory, each a multiple of 128 bytes and totaling at least 32 MiB. This covers hashes, shared-key HMAC and HMAC with densely packed 32-byte per-message keys.
- SM4 additionally requires GFNI, PCLMUL and VPCLMULQDQ. With disjoint input and output, the split can handle ECB, CTR and single-message GCM at 32 MiB and above. Packed GCM batches require at least 8 MiB and 4,096 equal-length records of 256 to 16,384 bytes each, in multiples of 128 bytes. Single-message decryption releases plaintext only after full tag verification. Batch decryption verifies each record and zeroes rejected outputs.
- Calls use the existing CUDA path when fewer than 10 logical CPUs are available, CPU instructions are missing or the worker pool is busy. Synchronous SM2 batch signing and verification can also reserve up to 2 MiB of scratch space per CUDA context on demand. The implementation clears the used space after each call. Explicit workspace APIs continue to use the supplied workspace.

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

### 1.1 Modular Components & External Integration (`v15.0`)

Downstream projects consume OpenSMX cleanly via `find_package(OpenSMX 15.0 REQUIRED COMPONENTS ...)` or `pkg-config` without compiling unused algorithms or benchmark drivers:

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
- **Tier 3 (`bench_e2e`, `bench_crossover`)**: Host-to-host public C++17 API calls including PCIe H2D/D2H transfers, synchronization, and OS CSPRNG where applicable. Public API calls retain **zero persistent multi-GB benchmark tables across calls**. Current builds include [two SM2 comb tables](scripts/generate_sm2_comb.py) (31.875 KiB total) and [public SM9 P1/P2 window tables](scripts/generate_sm9_window_bases.py) (59,456 bytes). With Python 3.8+ at build time CMake also generates a 1,472.5 KiB SM2 fixed-base table and a 264 KiB SM9 P1 table. Without Python the built-in tables remain available. Standalone SM9 calls can build master-key-dependent GT tables even for one request. Workspaces can reuse them across calls. After master public key validation, standalone IBS verification and KA session key generation can run independent pairings concurrently for up to 8,192 items. Pairing results use at most 6 MiB of extra storage. Larger batches and calls without space for the pairing buffer use the serial path. Section 2.3 below reports the `v15.0.0` RTX 5060 Ti archives. Every benchmark directly verifies its timed output buffers **before** reuse or JSONL commit (including sampled GPU-reference checks on all SM2 PMul and SM9 Tier-1 primitives), recording exact `verified`, `verify_method`, `n_checked`, `n_attempted`, `n_roundtrip_checked`, `runs`, `checked_runs`, `tamper_checked`, and `includes_csprng` (`bench_e2e` verifies the final retained batch per process with `checked_runs=1`, whereas `bench_crossover` verifies every timed call).
- **SM2 message signing and verification** send only a stride for packed, fixed-length IDs or messages. Packed variable-length data use one offset array. Sparse, overlapping or empty spans retain both offsets and lengths. Verification uses the same coordinate representation for point multiplication and the subsequent addition.
- **SM9 public master keys** can use an x86-64 CPU with `unsigned __int128` to compute the public pairing and a temporary 13×16 GT table. This applies to standalone IBS signing, IBE encapsulation of up to 8,192 items and the small verification and key agreement batches below. The IBS host path checks the public key encoding, coordinate bounds, curve equation and subgroup membership. Variable-time host arithmetic receives only public points. Each call rebuilds the table and includes that time in Tier 3.
- **Public master reuse in standalone SM9 calls**. On the host path above, each thread retains one validated signing master and one validated encryption master with their 384-byte pairing values. Each call validates the key and compares the full coordinates. Changing the key recomputes the pairing. GT tables are rebuilt for every call. KA message exchange and IBE encapsulation can also share a temporary G1 table within batches of up to 1,024 records. The cache excludes private keys, random scalars and protocol outputs. Measure consecutive calls with a single master separately from key rotation.
- **OS randomness for signatures and encapsulation** On Linux x86-64, SM2 message signing can overlap system randomness with uploads and hashing from 2,048 items. It starts up to 12 helpers on demand, subject to CPU affinity and batch size. The caller can take pending work. SM9 can sample in parallel from 512 items. Each scalar still uses independent rejection sampling. Temporary secrets are cleared at the end of the call.
- **Large transfers** On Linux x86-64 with AVX2, packed SM3 and HMAC uploads and disjoint SM4 CTR and GCM decryption buffers of at least 32 MiB can use three reusable helpers. The pool holds two 3 MiB staging areas, scrubbed before return. The executable can retain page registration. Already pinned buffers and calls that cannot claim the team use the existing transfer path.
- **Small SM9 pairings** cover standalone IBE decapsulation up to 2,048 items. With host public pairing available, they also cover IBS verification up to 2,048 items and KA session key generation up to 1,024 items (two pairings each). The [cooperative kernel](src/backends/cuda/sm9/sm9_small_pairing.cu) processes up to 30 pairs per block. One warp evaluates lines while three warps consume the previous result. Each call clears its additional temporary pool of less than 7.2 MiB before release. Larger batches and calls without enough device memory for the pool use the previous path. GT powers use one or two warps per group according to batch size and SM count. KA message generation can overlap the fixed product with public table construction for up to 1,024 items using up to 768 KiB of extra temporary device memory. Workspace caching is unchanged.
- **Public batch APIs** On SM 12.0, a single wave of 128 signatures per SM can overlap SM2 hashing and the two scalar multiplications. With CUDA 12.8+ and a unique context ID, batches of 128–4,608 items can allocate a public point table of up to 72 MiB on demand. It lives until context teardown, outside workspace statistics. The process tracks up to 32 context IDs. Unavailable slots, contention or insufficient memory fall back to ordinary multiplication. Every call validates each public key and compares the full point by position. Stable keys benefit most. A changed key uses ordinary multiplication and a repeat rebuilds its slot. Initial setup and key rotation can cost more. No signature, digest, private key or verification result is cached.
- **SM4 transfers** With disjoint buffers, standalone ECB and library-managed GCM encryption can pipeline uploads, processing and downloads in 2 MiB chunks from 32 MiB. Batched GCM keeps whole messages together for dense equal lengths, at least 4,096 messages and at least 8 MiB. Single-message GCM decryption authenticates before releasing plaintext. Caller-provided streams retain their ordering.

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

### 2.2 Tier-1 & AEAD/MAC Comparisons on RTX 3080 (10 GB, `sm_86`, 68 SMs, `v15.0`)

The GAPS paper (*Cybersecurity* 2024, Table 3–4) evaluated SM9 primitives on an **RTX 3080 (10 GB, 68 SMs)**. On a 10 GB RTX 3080 (`< 11,264 MiB` total VRAM), OpenSMX automatically executes **`G1 w=22`** (705 MiB), **`G2 w=22`** (768 MiB), and **`GT25`** (4.51 GiB when `>= 6,500 MiB` = `6.35 GiB` free VRAM; otherwise `GT22`, 1.125 GiB). The table below comes from our `v15.0` matrix [`guomi_v12_gpu_matrix.csv`](benchmarks/results/guomi_v12_gpu_matrix.csv) (Vast.ai Quebec, CA, 320W), separating **published literature values on the same GPU model** (GAPS Table 4) from **verified same-GPU-model open-source baselines**, and withholding ratios when workloads or cipher modes differ (such as 1 KiB `SM3 Multi-Block`, SM3-HMAC, and SM4-GCM):

| Operator (Actual RTX 3080 Path) | Reference Baseline (Scope) | **OpenSMX `v15.0` Measured (RTX 3080)** | Ratio | Latency (ms) | CV |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SM9 Pairing `e(P1, P2)`** *(Coop3)* | 158,991.15 op/s *(GAPS T4, literature)* | **953,873 op/s** | **6.00×** | 219.00 | 0.064% |
| **SM9 G1 PM (GLV)** | 2,585,630.99 op/s *(GAPS T4, literature)* | **15,234,623 op/s** | **5.89×** | 27.42 | 0.099% |
| **SM9 G1 fixed PM (`w=22`, 705 MiB)** | 26,870,530.82 op/s *(GAPS T4, literature)* | **198,329,864 op/s** | **7.38×** | 11.94 | 1.053% |
| **SM9 G2 PM (GLS)** | 633,402.68 op/s *(GAPS T4, literature)* | **4,848,194 op/s** | **7.65×** | 86.17 | 0.040% |
| **SM9 G2 fixed PM (`w=22`, 768 MiB)** | 5,189,675.14 op/s *(GAPS T4, literature)* | **60,977,510 op/s** | **11.75×** | 29.69 | 6.052% |
| **SM9 GT Exp (GLS)** | 313,821.32 op/s *(GAPS T4, literature)* | **4,060,065 op/s** | **12.94×** | 51.45 | 0.205% |
| **SM9 GT fixed Exp (`GT25`, 4.51 GiB)** | 936,094.84 op/s *(GAPS T4, literature)* | **32,098,784 op/s** | **34.29×** | 28.20 | 0.234% |
| **SM2 Digest Sign (`w=24`, 5.00 GiB)** | 8,211,450.5 op/s *(gECC, same-model baseline)* | **294,237,143 op/s** | **35.83×** | 15.15 | 0.070% |
| **SM2 Fixed PMul (`w=24`)** | 8,279,557.5 op/s *(gECC, same-model baseline)* | **284,310,764 op/s** | **34.34×** | 15.67 | 0.053% |
| **SM2 Verify (`0-inv`)** | 3,081,098.4 op/s *(gECC, same-model baseline)* | **11,319,903 op/s** | **3.67×** | 49.21 | 1.159% |
| **SM2 Unknown PMul** | 4,615,493.8 op/s *(gECC, same-model baseline)* | **11,869,773 op/s** | **2.57×** | 93.86 | 0.518% |
| **SM3 64B Block (64 MiB)** | 252.01 Gbps *(firefrogliu 64B, same-model baseline)* | **2,650.47 Gbps** | **10.52×** | 0.203 | 0.313% |
| **SM3 Multi-Block (425 MiB)** | — *(1 KiB multi-block differs from 64B baseline)* | **3,052.49 Gbps** | — | 1.168 | 2.333% |
| **SM3-HMAC Shared / Multi (1 KiB)** *(T2)* | — *(no matched-scope CUDA HMAC baseline)* | **2,672.23 / 2,391.28 Gbps** | — | 0.804 / 0.898 | 0.080% / 0.054% |
| **SM4-CTR (0-BC 32KB)** | 1,203.32 Gbps *(caixianzhang CTR, same-model baseline)* | **1,904.36 Gbps** | **1.58×** | 0.487 | 0.098% |
| **SM4-GCM Single / Batch (AEAD)** *(T2)* | — *(includes GHASH; mode differs from CTR)* | **1,516.88 / 780.31 Gbps** | — | 0.611 / 0.688 | 0.415% / 0.238% |

> **Scope Notes**: (1) Tier-1 SM2 digest signing uses pre-generated device digests/nonces, a 5.00 GiB (5,124 MiB) `w=24` fixed table, and reused key-dependent inverses (see Section 2.1 for host-to-host message signing). (2) `caixianzhang/SM4-GCM` was benchmarked on its shared-memory SM4-CTR kernel (without GHASH). (3) Historical third-party opponent commit hashes from the `v12.0` RTX 3080 campaign were not archived at that time; for fully replayable comparisons, use Section 2.1 and `bench_crossover`.

### 2.3 RTX 5060 Ti `v15.0` Tier-1/Tier-2/Tier-3 Measurements & Strict First-Principles Roofline

On our 16 GB RTX 5060 Ti (`sm_120`, 36 SMs, CUDA 13.2.78; host Intel Core Ultra 7 265K, 20 threads; live sustained median boost **`2,790 MHz`**, isolated GDDR7 pure-read `423.21 GB/s`, pure-write `424.03 GB/s` → `1,694.49 Gbps` unidirectional bus limit, `.cs` R+W copy `385.81 GB/s`; live paired `R_SM2 = 34.34 Gmul/s` and `2,790 MHz` `R_SM9 = 21.73 Gmul/s`), `bench_all --runs 10 --json benchmarks/results/v15_0_bench_all_5060ti.jsonl` (**36/36 verified**, strictly device-resident GPU execution without Host-Assist, including 100% `65,536/65,536` CPU reference + tamper checks on `SM4-GCM Batch`) and `bench_e2e --runs 10 --json benchmarks/results/v15_0_bench_e2e_5060ti.jsonl` (**39/39 verified**, with pure-CUDA `-DGUOMI_ENABLE_HOST_ASSIST=OFF` controls reported alongside) confirm:

- **29-Operator Silicon Roofline (Unchanged `v14.6` Strictly Tightened Ceilings; `0` over `100%`; 24-Op Hits `96.00%`)**: Every `v15.0` operator stays strictly under `v14.6`'s tightened ceilings (`[91.31%, 99.06%]`, zero relaxation). Folded Bernstein-Yang `mod_inv_divsteps` in `sm9_fp.cuh` lifts `G1 fixed PM` **`+0.85%` to `207.99M op/s`** (`97.32%` UB) and `SM9-IBS KeyGen` **`+0.85%` to `184.94M op/s`** (`96.19%` UB), carrying the **16-op SM9 family past 96% to `96.05%`**, the **24 canonical operators to `96.00%`** [`91.31%–98.67%`], the **5 AEAD/MAC operators to `95.83%`** [`91.54%–99.06%`], and the **29-op composite mean to `95.97%`**.
- **`v15.0` Microarchitectural & End-to-End Upgrades (on top of `v14.0`–`v14.6`)**:
  - **SM9 Folded `mod_inv_divsteps` + 8-Warp `k_miller_small<true>` + 6-Lane 96-Reg `k_small_sq40` + 2-Lane `subgroup_dbl`**: [sm9_fp.cuh](src/backends/cuda/sm9/sm9_fp.cuh) folds each Bernstein-Yang `swap-negate-add` step into one masked `±` update (bit-identical, lifting Tier-1 **`G1 fixed PM` `+0.85%` to `207.99M`** and **`IBS KeyGen` `+0.85%` to `184.94M`**); pure-GPU Tier-3 small-batch pairing uses 2 producer + 6 consumer warps (`k_miller_small<true>`) overlapping split line doubling with consumer `Fp12` squaring, 6-lane `k_small_sq40` (`96` regs / `0` spills), and 2-lane `subgroup_dbl` — lifting **SM9-IBE Decap `1.17×` to `506.0K op/s`** (`N=1` **`2.03 ms`** = `1.21×`), **SM9-IBS Verify `1.10×` to `494.2K`** (`N=1` **`1.95 ms`** = `1.14×`), **SM9-KA SKeyGen `1.06×` to `342.9K / 346.0K`** (`N=1` **`2.19 / 2.18 ms`** = `1.21× / 1.22×`), and **SM9-IBS KeyGen `1.05×` to `6.59M`**.
  - **SM2 `sm_120` 4-Role Fused `k_sm2_sign_messages<128>` + 2 MiB Per-Context `Sm2Temporary`**: [sm2_api_cuda.cu](src/backends/cuda/sm2/sm2_api_cuda.cu) overlaps key preparation, message digest, and low/high `[k]G` halves across 4 warp groups (`125` regs / `0` spills) and borrows a 2 MiB per-context scratch buffer wiped before release — lifting pure-GPU **SM2 Raw Sign `1.27×` to `19.68M op/s`** (`Sign+DER 16.11M` = `1.21×`) and **SM2 Raw Verify `1.18×` to `17.80M op/s`** (`DER+Verify 16.91M` = `1.15×`).
  - **SM3 / SM4 Optional `GUOMI_ENABLE_HOST_ASSIST` for Large Pageable Tier-3 (Default ON, Toggleable via `OFF`)**: [cuda_host_batch.h](src/core/cuda_host_batch.h), [sm3_host_avx2.cpp](src/backends/cuda/sm3/sm3_host_avx2.cpp) (8-way AVX2 SM3/HMAC), and [sm4_host_blocks.cpp](src/backends/cuda/sm4/sm4_host_blocks.cpp) (AVX2+GFNI affine S-box + VPCLMULQDQ 8-block GHASH, preserving tag-before-plaintext release on single GCM and per-record verification + zeroing on batch GCM) split disjoint suffixes on large pageable host batches — yielding on 20-thread Core Ultra 7 265K: **SM3 Full `202.25 Gbps` (`OFF 159.72`) / SM3-HMAC `207.96 / 187.10 Gbps` (`OFF 162.53 / 142.11`)**, **SM4-ECB `199.44 Gbps` (`OFF 76.53`) / SM4-CTR `162.46 Gbps` (`OFF 68.94`) / SM4-GCM Single `137.20 / 133.32 Gbps` (`OFF 73.67 / 67.00`) / Batch `111.35 / 137.69 Gbps` (`OFF 61.20 / 61.84`)**.

| `v15.0` Operator (RTX 5060 Ti, 10-run Mean) | Workload / Cost | Tier-1/2 Pure-GPU *(vs v14.6)* | Latency (ms) / CV | Strict UB (Unchanged `v14.6`) | First-Principles `% of UB` | Tier-3 E2E (`bench_e2e`, Default / `OFF` Control) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **SM2 Sign / Verify** *(T1)* | `9.44M` / `590K` (`w=24`) | **279.51M / 11.32M** *(-0.39% / +0.04%)* | `33.76 / 52.10` | `283.28M / 11.87M` | **98.67% / 95.37%** | **Sign `19.68M` (1.27×) / Ver `17.80M` (1.18×)** *(Pure GPU)* |
| **SM3 Full-Msg Padded** *(T2)* | `256K × 1 KiB` (17 comp) | **2,552.12 Gbps** *(+0.83%)* | `0.841` / `0.15%` | `2,603.65 Gbps` *(0-HBM)* | **98.02%** | **202.25 Gb/s** (`1.25×` · `OFF 159.72`, `N=1 71 µs`) |
| **SM3-HMAC Shared-Key** *(T2)* | `256K × 1 KiB` (18 comp) | **2,435.81 Gbps** *(-0.10%)* | `0.882` / `0.16%` | `2,458.88 Gbps` *(0-HBM)* | **99.06%** | **207.96 Gb/s** (`1.26×` · `OFF 162.53`, `N=1 72 µs`) |
| **SM3-HMAC Multi-Key** *(T2)* | `256K × 1 KiB` (20 comp) | **2,169.27 Gbps** *(+0.55%)* | `0.990` / `0.08%` | `2,213.08 Gbps` *(0-HBM)* | **98.02%** | **187.10 Gb/s** (`1.28×` · `OFF 142.11`) |
| **SM4-GCM Single-Stream AEAD** *(T2)* | `108 MiB` random payload | **1,303.14 Gbps** *(-0.10%)* | `0.695` / `0.68%` | `1,423.64 Gbps` *(0-HBM)* | **91.54%** | **137.20 / 133.32 Gb/s** enc/dec (`OFF 73.67 / 67.00`) |
| **SM4-GCM Batch Multi-Key** *(T2)* | `65,536 × 1 KiB` distinct keys | **780.03 Gbps** *(-0.46%)* | `0.688` / `0.46%` | `843.11 Gbps` *(0-HBM)* | **92.52%** | **111.35 / 137.69 Gb/s** enc/dec (`OFF 61.20 / 61.84`) |
| **SM4-CTR / ECB (BS32)** *(T1)* | `108 MiB` random payload | **1,624.13 / 1,584.69 Gbps** | `0.558 / 0.572` | `1,702.94 / 1,634.28` | **95.37% / 96.97%** | **162.46 / 199.44 Gb/s** (`OFF 68.94 / 76.53`) |
| **SM9 G1 Fix / G2 Fix / Pairing** | `4.72M` / `3.54M` / `442K` | **207.99M (+0.85%) / 72.73M / 1.532M** | `22.7 / 48.7 / 288.8` | `213.70M / 73.94M / 1.560M` | **97.32% / 98.36% / 98.20%** | **Decap `506K` (1.17×) / Ver `494K` (1.10×) / KA `4.30M`** *(Pure GPU)* |

> **Roofline & Verification Scope**: Evaluated strictly against unchanged `v14.6` ceilings at `2,790 MHz` (zero relaxation, `0` over `100%`), the 24 canonical ops hit **`96.00%`** (SM2 `96.72%`, SM3 5-op `96.63%` [2-op `94.02%`], SM9 `96.05%`, SM4 4-op `94.10%` [2-op `96.17%`]), the 5 AEAD/MAC ops reach **`95.83%`**, and all 29 operators lie strictly within **`[91.31%, 99.06%]`** (**`95.97%`** composite mean). Both `v15_0_bench_all_5060ti.jsonl` and `v15_0_bench_e2e_5060ti.jsonl` verify **100% full SM4-GCM outputs plus tamper rejection** (`cpu_ref_full+tamper`) outside timing.

---

## 3. Single-GPU Measurements Across 12 NVIDIA GPU Models (`sm_86`–`sm_120` · All 12 GPUs `v15.0`)

- **Full Dataset & Dual-Frontend Dashboard**: **[Live Interactive Dashboard](https://lcy1317.github.io/guomi-gpu/)** · [408-Row Matrix CSV](benchmarks/results/guomi_v12_gpu_matrix.csv) · [`docs/index.html`](docs/index.html)
- **Measurement Scope**: All **12 NVIDIA GPUs** (7 bare-metal + 5 cloud instances; `408` verified rows = `204` Tier-1 primitive rows + `204` Tier-2 device-resident scheme/AEAD/HMAC rows) are freshly measured and verified on **`v15.0`** across all 34 operators (incorporating the `sm_86`/`sm_89` `k_sm9_miller_v6` `ptxas` prologue stack-guard fix audited across all 6 CUDA architectures). Per-SM throughput varies across cards and hosts due to boost clocks, power caps, and memory bandwidth; always pass `--json` to archive full hardware metadata and raw per-run timings.

| GPU Model | Environment | Arch / SMs / VRAM | SM3 Multi | SM4-CTR Best | SM2 Digest Sign | SM2 Verify | SM9 Pairing | SM9-IBS Verify (cached / Full) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | Vast.ai (320W) | `sm_86` · 68 · 10GB | **3,052.5 Gbps** | **1,904.4 Gbps** | **294.2M** | **11.32M** | **0.95M** | **0.93M** / `0.91M` |
| **RTX 4060 Ti** | Bare-Metal | `sm_89` · 34 · 8GB | **1,326.2 Gbps** | **964.0 Gbps** | **127.6M** | **7.06M** | **0.93M** | **0.88M** / `0.86M` |
| **RTX 4070 SUPER** | Bare-Metal | `sm_89` · 56 · 12GB | **3,527.3 Gbps** | **1,726.8 Gbps** | **278.5M** | **14.40M** | **1.87M** | **1.78M** / `1.74M` |
| **RTX 4080 SUPER** | Vast.ai (320W) | `sm_89` · 80 · 16GB | **4,811.8 Gbps** | **2,522.8 Gbps** | **372.1M** | **18.95M** | **2.42M** | **2.31M** / `2.25M` |
| **RTX 4090** | Bare-Metal | `sm_89` · 128 · 24GB | **6,909.0 Gbps** | **3,628.2 Gbps** | **540.1M** | **30.08M** | **4.02M** | **3.85M** / `3.68M` |
| **RTX 5060** | Bare-Metal | `sm_120` · 30 · 8GB | **2,240.3 Gbps** | **1,354.3 Gbps** | **230.1M** | **9.08M** | **1.23M** | **1.16M** / `1.13M` |
| **RTX 5060 Ti** | Bare-Metal | `sm_120` · 36 · 16GB | **2,870.1 Gbps** | **1,624.1 Gbps** | **279.5M** | **11.32M** | **1.53M** | **1.45M** / `1.41M` |
| **RTX 5070** | Vast.ai (180W) | `sm_120` · 48 · 12GB | **3,571.6 Gbps** | **2,156.9 Gbps** | **352.9M** | **14.54M** | **1.96M** | **1.86M** / `1.80M` |
| **RTX 5070 Ti** | Bare-Metal | `sm_120` · 70 · 16GB | **5,198.2 Gbps** | **3,054.3 Gbps** | **492.5M** | **20.64M** | **2.83M** | **2.68M** / `2.59M` |
| **RTX 5080** | Bare-Metal | `sm_120` · 84 · 16GB | **5,721.7 Gbps** | **3,446.9 Gbps** | **546.5M** | **23.32M** | **3.16M** | **3.00M** / `2.90M` |
| **RTX 5090** | Vast.ai (575W) | `sm_120` · 170 · 32GB | **12,085.4 Gbps** | **5,876.3 Gbps** | **1,057.9M** | **47.63M** | **6.57M** | **6.26M** / `6.01M` |
| **B200** | Vast.ai (1000W) | `sm_100` · 148 · 178GB | **8,232.8 Gbps** | **4,924.9 Gbps** | **756.1M** | **24.03M** | **3.61M** | **3.45M** / `3.34M` |

**12 NVIDIA GPUs AEAD / HMAC & Full-Message 1 KiB Measurements (Tier-2, 10-Run Means, Gbps · All 12 GPUs `v15.0`)**:

| GPU Model | SM3 Full-Msg (1 KiB) | SM3-HMAC Shared (1 KiB) | SM3-HMAC Multi (1 KiB) | SM4-GCM Single-Stream | SM4-GCM Batch (1 KiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080** | **2,775.9** | **2,672.2** | **2,391.3** | **1,516.9** | **780.3** |
| **RTX 4060 Ti** | **1,250.1** | **1,140.2** | **1,200.6** | **660.6** | **632.6** |
| **RTX 4070 SUPER** | **3,386.8** | **3,253.4** | **2,962.6** | **1,549.5** | **877.1** |
| **RTX 4080 SUPER** | **4,520.5** | **4,332.6** | **4,031.0** | **2,260.8** | **1,364.4** |
| **RTX 4090** | **6,355.4** | **5,992.1** | **5,744.2** | **3,299.6** | **1,601.7** |
| **RTX 5060** | **1,940.1** | **1,830.6** | **1,648.9** | **1,065.9** | **647.5** |
| **RTX 5060 Ti** | **2,552.1** | **2,435.8** | **2,169.3** | **1,303.1** | **780.0** |
| **RTX 5070** | **3,182.7** | **3,070.8** | **2,667.9** | **1,682.0** | **1,044.8** |
| **RTX 5070 Ti** | **4,515.8** | **4,395.5** | **3,923.3** | **2,358.2** | **1,367.1** |
| **RTX 5080** | **4,996.3** | **4,864.3** | **4,390.1** | **2,734.0** | **1,502.1** |
| **RTX 5090** | **9,821.7** | **9,726.9** | **8,805.7** | **4,970.6** | **2,257.6** |
| **B200** | **7,181.3** | **6,824.6** | **6,027.8** | **2,993.5** | **1,708.9** |

### 3.1 Huawei Ascend 910B2 NPU (`CANN` historical baseline · AIV Vector-Core Implementation · `v13.2`)

- **Current implementation** CANN clears sensitive SM2 scratch space after signing and public key derivation. Repeated SM9 calls can reuse tables derived from a validated public key. See the [910B2 v15 and v13.2 comparison](benchmarks/results/v15_0_ascend910b2_report.md). The figures below describe the earlier v13.2 build.
- **Hardware Architecture & Matrix-Core (AIC) Scope**: Ascend 910B2 (`dav-2201` @ 1.80 GHz) features a decoupled Da Vinci architecture with **48 AI Vector (AIV) cores and 24 AI Cube (AIC) matrix cores**. The current `CANN` backend **executes exclusively on all 48 AIV vector cores and does not utilize the 24 AIC matrix cores (0% AIC utilization)**, because SM3/SM4 bitwise/table-lookup operations and SM2/SM9 256-bit exact modular arithmetic do not map directly onto FP16/BF16/INT8 systolic matrix units (offloading batched multi-precision partial products onto INT8 Cube units via Cube-Vector collaboration remains future work). Accordingly, the **95.60%** composite empirical roofline reported below measures **48-AIV vector-core utilization** calibrated strictly from isolated 48-AIV silicon ceilings (`2.60 TOPS` `int32` vector `Mul`, `6,119.2 GB/s` 192 MiB shared L2, `1,322.3 GB/s` 64 GiB HBM2e), rather than full-chip AIC+AIV matrix TDP load.
- **Build and test** with CANN 9.0.0 configured in the current shell.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -B build_cann -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_CANN=ON -DGUOMI_CANN_ARCH=dav-2201
cmake --build build_cann -j$(nproc)
ctest --test-dir build_cann --output-on-failure
```

- **Ascend 910B2 Summary (`v13.2.0` · CANN 9.0.0 · 48 AIV · 10-run means; full 28-op and 39-op Tier-3 report in [`v13_2_ascend910b2_report.md`](benchmarks/results/v13_2_ascend910b2_report.md))**:
  - All 26 operators with standalone 48-AIV hardware ceilings (24 canonical + 2 SM3-HMAC) stay strictly `<= 97.81%` UB with a **`95.60%`** composite mean (`95.46%` on the 24-op `v13.1`-compat set); the 2 new SM4-GCM operators report verified absolute throughput without fabricating an unmeasured UB, and CUDA same-GPU baseline ratios are deliberately withheld for the NPU:

| Family | Ops | Key Measured Throughput (48 AIV, 10-run Mean) | 48-AIV Hardware UB Mean (Range) |
| :--- | :---: | :--- | :---: |
| **SM4 & SM4-GCM** | 4 | CTR **`188.91 Gbps`** (`97.37%`) · ECB **`185.22 Gbps`** (`95.87%`) · **GCM Single `125.45 Gbps`** (CTR `97.4%` + 48-AIV VecGHASH) · **GCM Batch `32.41 Gbps`** (`2.48×` 2D strided DMA) | **96.62%** (CTR/ECB) *(GCM absolute)* |
| **SM3 & SM3-HMAC** | 5 | Multi-Block **`282.00 Gbps`** (`96.96%`) · 1 KiB Padded **`253.61 Gbps`** (`97.54%`) · 64B **`247.39 Gbps`** (`94.78%`) · **HMAC Shared `240.27 Gbps`** (**`97.57%`**) · **HMAC Multi `215.98 Gbps`** (**`96.99%`**) | **96.77%** (`94.78%–97.57%`) |
| **SM2** | 4 | Sign **`9.39M op/s`** (`90.39%`) · Fixed PMul **`9.26M`** (`88.17%`) · Unknown PMul **`599.1K`** (`97.66%`) · Verify **`559.0K`** (`96.27%`) | **93.12%** (`88.17%–97.66%`) |
| **SM9 Core** | 7 | Pairing **`84.97K op/s`** (`96.94%`) · `G1` Fix **`7.32M`** / GLV **`706.1K`** · `G2` Fix **`2.39M`** (`97.81%`) / GLS **`328.9K`** · `GT` Fix **`1.14M`** / GLS **`191.7K`** | **95.91%** (`90.43%–97.81%`) |
| **SM9 Schemes** | 8 | IBS KeyGen **`6.44M`** / Sign **`431.2K`** / Verify **`78.40K`** (`Full 75.57K`) · IBE KeyGen **`2.29M`** / Encap **`431.7K`** (`Full 402.5K`) / Decap **`84.86K`** | **95.59%** (`90.20%–97.40%`) |
| **Tier-3 E2E & Workspace** | 39 | 39/39 verified public APIs (SM3 1 KiB **`69.23`**, **SM3-HMAC `68.27 / 46.37`**, SM4-CTR **`37.35`**, **SM4-GCM Single `32.55 / 33.28`**, **Batch `12.53 / 11.82 Gbps`**, SM2 Sign **`454.4K op/s`**); `GpuWorkspace` SM3 1/4-stream **`1.460× / 1.369×`**, **SM4-GCM `1.700× / 1.610×`** (0 steady allocs) | **95.60% Composite** (26 measured UB · 28/28 verified) |

### 3.2 MetaX C550 GPU (`MACA` historical baseline · MACA 3.10.2 · `v13.2`)

- **Current implementation** MACA uses the v15 host GHASH reduction and the x86-64 SM9 public pairing implementation. See the [C550 v15 and v13.2 comparison](benchmarks/results/v15_0_c550_report.md). The figures below describe the earlier v13.2 build.
- **Hardware Specification & First-Principles Roofline Methodology**: MetaX C550 (`xcore1002`) provides **104 APs (4 PEUs/AP @ 1.60 GHz, native wave64 execution)**, **8.0 MiB shared L2** (`4,228.39 GB/s` isolated read-only microbenchmark), and **64 GiB HBM2e** (`1,612.45 GB/s` read-only / `1,408.71 GB/s` device copy). Every Upper Bound (UB) below is derived strictly from standalone microbenchmarks measured directly on the same C550 silicon (zero synthetic scaling factors): the 24 canonical operators average **`94.69%`**, the 2 new **SM4-GCM AEAD** operators achieve **`96.63%`** (52 KiB LDS OptD, `+58.2%` vs BS32) and **`97.88%`** (64 KiB 0-BC zero-spill Shoup4, `3.04×` vs Karatsuba), yielding a **26-op composite mean of `94.89%`** (all `<= 98.58%` UB; SM3-HMAC reaches `100.5% / 101.0%` ideal compression-count scaling with zero wrapper overhead). CUDA same-GPU baseline ratios are deliberately not computed for the MACA GPU.
- **Build and test** with MACA 3.10.2 configured in the current shell.

```bash
export PATH=/opt/maca/bin:$PATH
cmake -B build_maca -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGUOMI_ENABLE_CUDA=OFF -DGUOMI_ENABLE_MACA=ON
cmake --build build_maca -j$(nproc)
ctest --test-dir build_maca --output-on-failure
```

- **MetaX C550 Summary (`v13.2.0` · MACA 3.10.2 · 104 APs · 10-run means; full 34-op and 39-op Tier-3 report in [`v13_2_metax_c550_report.md`](benchmarks/results/v13_2_metax_c550_report.md))**:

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
| `cann` | `-DGUOMI_ENABLE_CANN=ON` | Full SM2, SM3 + **SM3-HMAC**, SM4 (`CTR`/`ECB` + **single-stream & batched `GCM` AEAD**), SM9 (`H1`, IBS, IBE-KEM, KA) sync/async batch APIs, multi-stream `GpuWorkspace` & SM9 MPK cache, `OpenSMX::c_api` C99 ABI (`69` symbols; **48 AIV vector cores only; 24 AIC matrix cores unused**) | `ctest`, `bench_all`, `bench_e2e` | Optional SDK |
| `maca` | `-DGUOMI_ENABLE_MACA=ON` | Full SM2 (incl. DER-to-bitmap verify), SM3 + **SM3-HMAC**, SM4 (`CTR128`/`CTR32`, `ECB`, **single-stream & batched `GCM` AEAD**), SM9 (`H1`, IBS, IBE-KEM, KA) sync/async batch APIs, multi-stream `GpuWorkspace` & SM4-GCM/SM9 caches, `OpenSMX::c_api` C99 ABI (`69` symbols) | `ctest`, `bench_all`, `bench_e2e` | Optional SDK |
| `cpu` | Always compiled (`ON`/`OFF`) | `sm3_cpu`, `hash_messages_batch_cpu`, **`sm3_hmac_cpu` / `hmac_*_batch_cpu`**, `sm4_set_key_cpu`, `sm4_ecb_block_cpu`, `sm4_ctr_*_cpu`, `sm4_ecb_crypt_cpu`, **`sm4_gcm_encrypt/decrypt_cpu[_batch]`**, SM2 `compute_za_cpu[_checked]`, `compute_msg_digest_cpu[_checked]`, strict DER codecs, `DynamicDispatcher` | `test_cpu_smoke`, `test_v13_engineering`, `baseline_comparator_controls` (41 checks) | **Reference Impl.** |
| `opencl` | Stub compiled | `is_available()` returns `false` | Stub probe in `test_all` | Planned |
| `kuda` | `-DGUOMI_ENABLE_KUDA=ON` | [v15 backend](src/backends/kuda/README.md) using libkuda to load and launch SM2, SM3, SM4 and SM9 kernels through the shared C99 and C++17 APIs and workspaces | `ctest`, `bench_all`, `bench_e2e` | Optional |

### 4.2 Standard Alignment Layers, Test Vector Provenance & Safety Contracts

- **3-Layer 2026 GB/T Standard Alignment**:
  - **Cryptographic Primitive & Mode Layer (Implemented in OpenSMX `v15.0.0`)**: SM3 (**GB/T 32905-2016**), **SM3-HMAC** (**RFC 2104** / **GB/T 15852.2-2012** / **RFC 8998**; **GB/T 33560-2026** OID `1.2.156.10197.1.401.2`), SM4 (**GB/T 32907-2016**), SM4-CTR/ECB and **SM4-GCM AEAD** (**GB/T 17964-2021** / **NIST SP 800-38D** / **RFC 8998**; **GB/T 33560-2026** OID `1.2.156.10197.1.104.8`), SM2 digital signatures (**GB/T 32918.2-2016 / 32918.5-2017**), and SM9 (**GB/T 38635.2-2020**).
  - **Upper Protocol & ASN.1 Envelope Layer (Caller Responsibility)**: OID registry encoding (**GB/T 33560-2026**), SM2 CMS/ASN.1 message syntax (**GB/T 35275-2026**, incl. `DigestedData`/`AuthEnvelopedData` v2), SM9 CMS/ASN.1 message syntax (**GB/T 47471-2026**), and TLS 1.3 record/handshake framing (**RFC 8998**) belong to upper-layer protocol/PKI stacks built atop OpenSMX primitives.
- **Standard Test Vector Provenance**: SM3 uses **GB/T 32905-2016 Appendix A** Examples 1 (`"abc"`) and 2 (64B); **SM3-HMAC** covers **RFC 2104** / **Wycheproof** edge vectors (`0B/32B/64B/>64B` keys, empty/multi-block messages) cross-checked against OpenSSL 3 `EVP_MAC` and GmSSL 3 `sm3_hmac`; SM4 uses **GB/T 32907-2016 Appendix A** Example 1 and the 1,000,000-iteration Example 2; **SM4-GCM** uses **RFC 8998 Appendix A.1** and **GB/T 36624-2018 Appendix C.5**, covering arbitrary IVs (including non-12B IVs), large AADs ($\ge 16$ KiB GPU GHASH), all 7 valid tag lengths (`{4,8,12,13,14,15,16}`), the exact $(2^{36}-32)$-byte limit, and bidirectional OpenSSL 3 / GmSSL 3 interop; SM2 uses **GB/T 32918.2-2016 / GB/T 32918.5-2017**; SM9 uses **GB/T 38635.2-2020 / GM/T 0044.5-2016 Appendices A–D**.
- **Buffer Ownership, Secret Zeroization & AEAD Atomicity / RUP Safety**: Callers own and must allocate sufficient storage for all declared spans and output arrays. SM2 public keys use raw 64-byte `x || y` (no `0x04` prefix), SM9 $G_1$/$G_2$ points use `0x04`-prefixed 65/129-byte uncompressed encodings, and SM9 `klen` accepts `1 <= klen <= INT_MAX` bounded by batch memory. Secret buffers (ephemeral host nonces, SM4 round keys, HMAC key states, and device secret buffers) are cleared on a best-effort basis during RAII cleanup. `sm4_ctr_crypt_cuda` preserves state on failure. Errors before the first download leave output untouched. A failed download may leave partial output. **`sm4_gcm_decrypt_cuda` leaves host `pt_out` untouched and scrubs device staging VRAM on `Status::VerifyFailed`; `sm4_gcm_decrypt_batch_cuda` enforces RUP safety by verifying every tag in constant time before CTR decryption and zeroing `pt_out` spans for failed entries.**
- **Side-Channel, Matrix-Core & Protocol Scope**: General GPU/NPU kernel execution and SM2 comb-table indexing have **not** been formally evaluated for constant-time execution or physical side-channel resistance. SM4-CCM, SM2 key exchange, and upper-layer ASN.1 CMS envelopes (GB/T 35275-2026 / GB/T 47471-2026) remain outside current library scope. The Ascend 910B2 backend currently utilizes only the 48 AIV vector cores and leaves the 24 AIC matrix cores unused.

---

## 5. License, Citation & References

- **License**: Released under the standard **[MIT License](LICENSE.txt)** (identical copy in [`LICENSE`](LICENSE)).
- **Recommended Citation**: If you use OpenSMX (`guomi-gpu`) in academic work or benchmarks, please cite this repository (`https://github.com/lcy1317/guomi-gpu`, release `v15.0.0`).

1. W. Xu, H. Ma, R. Zhang. *"GAPS: GPU-accelerated processing service for SM9."* Cybersecurity 7, 29 (2024). https://doi.org/10.1186/s42400-024-00217-9
2. Q. Xiong et al. *"gECC: A GPU-based high-throughput framework for Elliptic Curve Cryptography."* ACM TACO 22(3), Article 84, pp. 84:1–84:27 (2025). https://doi.org/10.1145/3736176
3. D. J. Bernstein, B.-Y. Yang. *"Fast constant-time gcd computation and modular inversion."* IACR TCHES 2019(3), 340–398 (2019).
4. K. Karabina. *"Squaring in Cyclotomic Subgroups."* Mathematics of Computation 82(281), 555–579 (2013); K. Rubin, A. Silverberg. *"Torus-Based Cryptography."* CRYPTO 2003, pp. 349–365.
5. Standards: **GB/T 32905-2016** (SM3) · **GB/T 15852.2-2012 / RFC 2104** (HMAC) · **GB/T 32907-2016** (SM4) · **GB/T 17964-2021 / NIST SP 800-38D / RFC 8998** (Block Cipher Modes & SM4-GCM AEAD) · **GB/T 32918.2-2016 / 32918.5-2017** (SM2) · **GB/T 38635.2-2020 / GM/T 0044.5-2016** (SM9) · **GB/T 33560-2026** (Cryptographic Application Identifiers).
