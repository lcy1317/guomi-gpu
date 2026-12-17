#!/usr/bin/env python3
"""
Regression test suite for scripts/compare_baselines.py and scripts/verify_paired_csv.py.
Exercises all 40 device-matching, single-source, verification-gating, numeric-consistency,
hardware-metadata, tier/unit/kernel-path equivalence, and paired-CSV integrity controls.
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CMP_SCRIPT = REPO_ROOT / "scripts" / "compare_baselines.py"
PAIRED_SCRIPT = REPO_ROOT / "scripts" / "verify_paired_csv.py"
MATRIX = REPO_ROOT / "benchmarks" / "results" / "guomi_v12_gpu_matrix.csv"
EXPECTED_SIZES = [1, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]


def run_cmp(jsonl_path: Path, extra_args):
    cmd = [sys.executable, str(CMP_SCRIPT), "--jsonl", str(jsonl_path), "--matrix-csv", str(MATRIX), *extra_args]
    return subprocess.run(cmd, text=True, capture_output=True)


def run_paired(csv_path: Path, extra_args=()):
    cmd = [sys.executable, str(PAIRED_SCRIPT), str(csv_path), *extra_args]
    return subprocess.run(cmd, text=True, capture_output=True)


def write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def count_ratios(text: str) -> int:
    return text.count("[same_model_matrix_baseline]") + text.count("[literature_same_model]")


def build_valid_paired_rows(procs=3, reps=11, threads=8):
    rows = [["gpu", "threads", "process", "batch", "rep", "position", "method", "us"]]
    mt = f"EVP{threads}"
    for p in range(1, procs + 1):
        for b in EXPECTED_SIZES:
            for r in range(reps):
                rows.append(["NVIDIA GeForce RTX 5060 Ti", str(threads), str(p), str(b), str(r), "0", "EVP1", f"{10.0 * b:.3f}"])
                rows.append(["NVIDIA GeForce RTX 5060 Ti", str(threads), str(p), str(b), str(r), "1", mt, f"{2.0 * b:.3f}"])
                rows.append(["NVIDIA GeForce RTX 5060 Ti", str(threads), str(p), str(b), str(r), "2", "GPU", f"{50.0 + 0.5 * b:.3f}"])
    return rows


def write_csv(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def main():
    base_sm2 = {
        "version": "v13.1",
        "gpu": "NVIDIA GeForce RTX 5060 Ti",
        "cc": "12.0",
        "sm_count": 36,
        "tier": "T1",
        "family": "SM2",
        "operation": "SM2 Sign",
        "kernel_path": "w=24+precomp-inv1d",
        "batch_size": 9437184,
        "n_checked": 589824,
        "n_attempted": 589824,
        "payload_bytes": 0,
        "verified": True,
        "runs": 10,
        "checked_runs": 1,
        "mean_ms": 35.7885,
        "p95_ms": 35.7885,
        "raw_ms": [35.7885] * 10,
        "throughput_ops": 9437184.0 / (35.7885 * 1e-3),
        "throughput_gbps": 0.0,
    }
    base_sm2_ver = dict(
        base_sm2,
        operation="SM2 Verify",
        kernel_path="w=24+w5-0inv",
        batch_size=589824,
        n_checked=589824,
        n_attempted=589824,
        mean_ms=10.50,
        p95_ms=10.50,
        raw_ms=[10.50] * 10,
        throughput_ops=589824.0 / (10.50 * 1e-3),
    )
    sm3_64_ms = 0.2535
    base_sm3_64 = {
        "version": "v13.1",
        "gpu": "NVIDIA GeForce RTX 5060 Ti",
        "cc": "12.0",
        "sm_count": 36,
        "tier": "T1",
        "family": "SM3",
        "operation": "SM3 64B",
        "kernel_path": "64B-batch",
        "batch_size": 1048576,
        "n_checked": 7,
        "n_attempted": 7,
        "payload_bytes": 67108864,
        "verified": True,
        "runs": 10,
        "checked_runs": 1,
        "mean_ms": sm3_64_ms,
        "p95_ms": sm3_64_ms,
        "raw_ms": [sm3_64_ms] * 10,
        "throughput_ops": 1048576.0 / (sm3_64_ms * 1e-3),
        "throughput_gbps": (67108864.0 * 8.0) / (sm3_64_ms * 1e6),
    }
    mb_ms = 1.195
    base_sm3_mb = dict(
        base_sm3_64,
        operation="SM3 Multi-Block",
        kernel_path="SoA-1KiB-405MiB",
        batch_size=6635520,
        n_checked=5,
        n_attempted=5,
        payload_bytes=424673280,
        mean_ms=mb_ms,
        p95_ms=mb_ms,
        raw_ms=[mb_ms] * 10,
        throughput_ops=6635520.0 / (mb_ms * 1e-3),
        throughput_gbps=(424673280.0 * 8.0) / (mb_ms * 1e6),
    )
    sm4_ms = 0.7185
    base_sm4_ctr = dict(
        base_sm3_64,
        family="SM4",
        operation="SM4-CTR (Bitsliced-32)",
        kernel_path="BS32",
        batch_size=8388608,
        n_checked=6,
        n_attempted=6,
        payload_bytes=134217728,
        mean_ms=sm4_ms,
        p95_ms=sm4_ms,
        raw_ms=[sm4_ms] * 10,
        throughput_ops=8388608.0 / (sm4_ms * 1e-3),
        throughput_gbps=(134217728.0 * 8.0) / (sm4_ms * 1e6),
    )
    base_sm4_ecb = dict(base_sm4_ctr, operation="SM4-ECB (Bitsliced-32)")
    host_ms = 5.025
    base_host = dict(
        base_sm3_64,
        tier="T3",
        operation="SM3 Full-Msg Padded E2E (1024B, 64 MiB)",
        kernel_path="host-public-api",
        batch_size=65536,
        n_checked=65536,
        n_attempted=65536,
        payload_bytes=67108864,
        mean_ms=host_ms,
        p95_ms=host_ms,
        raw_ms=[host_ms] * 10,
        throughput_ops=65536.0 / (host_ms * 1e-3),
        throughput_gbps=(67108864.0 * 8.0) / (host_ms * 1e6),
    )
    sm9_ms = 470.3
    base_sm9_3080 = {
        "version": "v13.1",
        "gpu": "NVIDIA GeForce RTX 3080",
        "cc": "8.6",
        "sm_count": 68,
        "tier": "T1",
        "family": "SM9 Core",
        "operation": "Pairing",
        "kernel_path": "Coop3",
        "batch_size": 442368,
        "n_checked": 256,
        "n_attempted": 256,
        "payload_bytes": 0,
        "verified": True,
        "runs": 10,
        "checked_runs": 1,
        "mean_ms": sm9_ms,
        "p95_ms": sm9_ms,
        "raw_ms": [sm9_ms] * 10,
        "throughput_ops": 442368.0 / (sm9_ms * 1e-3),
        "throughput_gbps": 0.0,
    }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # --- Part A: compare_baselines.py controls (21 cases) ---

        # 1. Native 5060 Ti with mixed eligible + non-eligible rows (SM3 Multi-Block & SM4-ECB must NOT get ratios!)
        p_nat = tmp / "native.jsonl"
        write_jsonl(p_nat, [base_sm2, base_sm3_64, base_sm3_mb, base_sm4_ctr, base_sm4_ecb])
        r = run_cmp(p_nat, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 0, f"native failed: {r.stderr}"
        assert count_ratios(r.stdout) == 3, f"expected 3 ratios, got {count_ratios(r.stdout)}:\n{r.stdout}"

        # 2-3. Wrong --gpu-short -> rc=2, 0 ratios
        for wrong_gpu in ("RTX 3080", "RTX 4090"):
            r = run_cmp(p_nat, ["--gpu-short", wrong_gpu])
            assert r.returncode == 2 and count_ratios(r.stdout) == 0, f"wrong {wrong_gpu}: rc={r.returncode}"

        # 4-5. Unknown GPU strict vs permissive
        r = run_cmp(p_nat, ["--gpu-short", "UNLISTED"])
        assert r.returncode == 2 and count_ratios(r.stdout) == 0
        r = run_cmp(p_nat, ["--gpu-short", "UNLISTED", "--allow-unknown-gpu"])
        assert r.returncode == 0 and count_ratios(r.stdout) == 0

        # 6. Host T3 JSONL -> rc=0, 0 ratios
        p_host = tmp / "host.jsonl"
        write_jsonl(p_host, [base_host])
        r = run_cmp(p_host, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 0 and count_ratios(r.stdout) == 0

        # 7. Unverified record -> rc=1, 0 ratios
        p_unv = tmp / "unverified.jsonl"
        write_jsonl(p_unv, [dict(base_sm2, verified=False)])
        r = run_cmp(p_unv, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 8. Mixed verified (1 valid + 1 unverified) -> MUST emit 0 ratio rows and rc=1!
        p_mixv = tmp / "mixed_verified.jsonl"
        write_jsonl(p_mixv, [base_sm2, dict(base_sm2_ver, verified=False)])
        r = run_cmp(p_mixv, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0, f"mixed_verified leaked ratio:\n{r.stdout}"

        # 9. String "true" for verified -> rc=1, 0 ratios
        p_vstr = tmp / "verified_string.jsonl"
        write_jsonl(p_vstr, [dict(base_sm2, verified="true")])
        r = run_cmp(p_vstr, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 10. Zero n_checked -> rc=1, 0 ratios
        p_zchk = tmp / "zero_checked.jsonl"
        write_jsonl(p_zchk, [dict(base_sm2, n_checked=0)])
        r = run_cmp(p_zchk, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 11. Partial n_checked < n_attempted -> rc=1, 0 ratios
        p_pchk = tmp / "partial_checked.jsonl"
        write_jsonl(p_pchk, [dict(base_sm2, n_checked=100, n_attempted=589824)])
        r = run_cmp(p_pchk, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 12. Unrelated synthetic kernel_path -> rc=0, 0 ratios
        p_path = tmp / "unrelated_path.jsonl"
        write_jsonl(p_path, [dict(base_sm2, kernel_path="synthetic")])
        r = run_cmp(p_path, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 0 and count_ratios(r.stdout) == 0 and "kernel_path mismatch" in r.stdout

        # 13. Missing throughput rate -> rc=1, 0 ratios (must NOT compute 0.00x!)
        p_mrate = tmp / "missing_rate.jsonl"
        write_jsonl(p_mrate, [{k: v for k, v in base_sm2.items() if k != "throughput_ops"}])
        r = run_cmp(p_mrate, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0 and "0.00x" not in r.stdout

        # 14. Inconsistent doubled throughput_ops vs batch_size/mean_ms -> rc=1, 0 ratios
        p_irate = tmp / "inconsistent_rate.jsonl"
        write_jsonl(p_irate, [dict(base_sm2, throughput_ops=2.0 * base_sm2["throughput_ops"])])
        r = run_cmp(p_irate, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 15. Altered batch_size=1 with high throughput_ops -> rc=1, 0 ratios
        p_abatch = tmp / "altered_batch.jsonl"
        write_jsonl(p_abatch, [dict(base_sm2, batch_size=1)])
        r = run_cmp(p_abatch, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 16. Wrong unit (Gbps on op/s baseline) -> rc=0, 0 ratios
        p_unit = tmp / "wrong_unit.jsonl"
        write_jsonl(p_unit, [dict(base_sm2, throughput_gbps=1.0, throughput_ops=0.0)])
        r = run_cmp(p_unit, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 0 and count_ratios(r.stdout) == 0 and "unit mismatch" in r.stdout

        # 17. Wrong tier (T2 on T1 SM2 Sign) -> rc=0, 0 ratios
        p_tier = tmp / "wrong_tier.jsonl"
        write_jsonl(p_tier, [dict(base_sm2, tier="T2")])
        r = run_cmp(p_tier, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 0 and count_ratios(r.stdout) == 0 and "tier mismatch" in r.stdout

        # 18. Mixed GPU sources in one JSONL -> rc=2, 0 ratios
        p_mix = tmp / "mixed.jsonl"
        write_jsonl(p_mix, [base_sm2, dict(base_sm2, gpu="NVIDIA GeForce RTX 4090", cc="8.9")])
        r = run_cmp(p_mix, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 2 and count_ratios(r.stdout) == 0

        # 19. Missing GPU field -> rc=2, 0 ratios
        p_nogpu = tmp / "missing_gpu.jsonl"
        write_jsonl(p_nogpu, [{k: v for k, v in base_sm2.items() if k != "gpu"}])
        r = run_cmp(p_nogpu, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 2 and count_ratios(r.stdout) == 0

        # 20. Literature same-model allowed on RTX 3080, omitted cross-GPU on RTX 5060 Ti
        p_3080 = tmp / "rtx3080_sm9.jsonl"
        write_jsonl(p_3080, [base_sm9_3080])
        r = run_cmp(p_3080, ["--gpu-short", "RTX 3080"])
        assert r.returncode == 0 and r.stdout.count("[literature_same_model]") == 1
        p_5060_sm9 = tmp / "rtx5060_sm9.jsonl"
        write_jsonl(p_5060_sm9, [dict(base_sm9_3080, gpu="NVIDIA GeForce RTX 5060 Ti", cc="12.0", sm_count=36)])
        r = run_cmp(p_5060_sm9, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 0 and count_ratios(r.stdout) == 0 and "cross-GPU literature" in r.stdout

        # 21. Auto-detect GPU when --gpu-short omitted
        r = run_cmp(p_nat, [])
        assert r.returncode == 0 and count_ratios(r.stdout) == 3

        # 22. Missing timing fields (mean_ms and raw_ms stripped) with doubled rate -> rc=1, 0 ratios
        p_notime = tmp / "missing_time_doubled.jsonl"
        write_jsonl(p_notime, [{k: v for k, v in dict(base_sm2, throughput_ops=2.0 * base_sm2["throughput_ops"]).items()
                                if k not in ("mean_ms", "raw_ms")}])
        r = run_cmp(p_notime, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 23. Missing batch_size on op/s record with doubled rate -> rc=1, 0 ratios
        p_nobatch = tmp / "missing_batch_doubled.jsonl"
        write_jsonl(p_nobatch, [{k: v for k, v in dict(base_sm2, throughput_ops=2.0 * base_sm2["throughput_ops"]).items()
                                 if k != "batch_size"}])
        r = run_cmp(p_nobatch, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 24. Missing payload_bytes on Gbps record with doubled rate -> rc=1, 0 ratios
        p_nopay = tmp / "missing_payload_doubled.jsonl"
        write_jsonl(p_nopay, [{k: v for k, v in dict(base_sm3_64, throughput_gbps=2.0 * base_sm3_64["throughput_gbps"]).items()
                               if k != "payload_bytes"}])
        r = run_cmp(p_nopay, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 25. Over-reported n_checked exceeding batch_size -> rc=1, 0 ratios
        p_over = tmp / "over_reported_counts.jsonl"
        write_jsonl(p_over, [dict(base_sm2, n_checked=base_sm2["batch_size"] + 100, n_attempted=base_sm2["batch_size"] + 100)])
        r = run_cmp(p_over, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 26. Zero checked_runs -> rc=1, 0 ratios
        p_cr0 = tmp / "no_checked_run.jsonl"
        write_jsonl(p_cr0, [dict(base_sm2, checked_runs=0)])
        r = run_cmp(p_cr0, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 27. checked_runs exceeding runs -> rc=1, 0 ratios
        p_crex = tmp / "excess_checked_run.jsonl"
        write_jsonl(p_crex, [dict(base_sm2, checked_runs=base_sm2["runs"] + 10)])
        r = run_cmp(p_crex, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 28. runs disagreeing with len(raw_ms) -> rc=1, 0 ratios
        p_iruns = tmp / "inconsistent_runs.jsonl"
        write_jsonl(p_iruns, [dict(base_sm2, runs=2)])
        r = run_cmp(p_iruns, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 29. p95_ms disagreeing with raw_ms nearest-rank p95 -> rc=1, 0 ratios
        p_ip95 = tmp / "inconsistent_p95.jsonl"
        write_jsonl(p_ip95, [dict(base_sm2, p95_ms=0.0)])
        r = run_cmp(p_ip95, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 30. Contradictory cc/sm_count for matched matrix GPU -> rc=1, 0 ratios
        p_hw = tmp / "wrong_cc_sm_count.jsonl"
        write_jsonl(p_hw, [dict(base_sm2, cc="8.6", sm_count=68)])
        r = run_cmp(p_hw, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 31. Non-finite string throughput ("NaN") -> rc=1, 0 ratios
        p_nanr = tmp / "rate_nonfinite.jsonl"
        write_jsonl(p_nanr, [dict(base_sm2, throughput_ops="NaN")])
        r = run_cmp(p_nanr, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0

        # 32. Doubled payload_bytes + throughput_gbps violating T1 bytes-per-unit semantics -> rc=1, 0 ratios
        p_dbl = tmp / "double_payload.jsonl"
        write_jsonl(p_dbl, [
            dict(base_sm3_64, payload_bytes=base_sm3_64["payload_bytes"] * 2, throughput_gbps=base_sm3_64["throughput_gbps"] * 2.0),
            dict(base_sm4_ctr, payload_bytes=base_sm4_ctr["payload_bytes"] * 2, throughput_gbps=base_sm4_ctr["throughput_gbps"] * 2.0),
        ])
        r = run_cmp(p_dbl, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 1 and count_ratios(r.stdout) == 0, f"double_payload was NOT rejected!\n{r.stdout}\n{r.stderr}"

        # --- Part B: verify_paired_csv.py controls (9 cases) ---

        valid_rows = build_valid_paired_rows()
        p_ok = tmp / "paired_ok.csv"
        write_csv(p_ok, valid_rows)
        r = run_paired(p_ok)
        assert r.returncode == 0 and r.stdout.startswith("PASS:"), f"paired native failed:\n{r.stdout}\n{r.stderr}"

        for bad_name, bad_val in [("nan", "nan"), ("inf", "inf"), ("zero", "0"), ("negative", "-10")]:
            rows = [row[:] for row in valid_rows]
            rows[1][-1] = bad_val
            p_bad = tmp / f"paired_{bad_name}.csv"
            write_csv(p_bad, rows)
            r = run_paired(p_bad)
            assert r.returncode != 0, f"paired_{bad_name} was NOT rejected!\n{r.stdout}"

        # Missing row
        rows = [row[:] for row in valid_rows[:-1]]
        p_miss = tmp / "paired_missing.csv"
        write_csv(p_miss, rows)
        assert run_paired(p_miss).returncode != 0

        # Duplicate row
        rows = [row[:] for row in valid_rows]
        rows[-1] = rows[1][:]
        p_dup = tmp / "paired_dup.csv"
        write_csv(p_dup, rows)
        assert run_paired(p_dup).returncode != 0

        # threads=1 and threads=0
        for bad_t in (1, 0):
            rows = build_valid_paired_rows(threads=bad_t)
            p_t = tmp / f"paired_threads{bad_t}.csv"
            write_csv(p_t, rows)
            r = run_paired(p_t)
            assert r.returncode != 0, f"paired_threads{bad_t} was NOT rejected!\n{r.stdout}"

    print("PASS: All 41 compare_baselines.py & verify_paired_csv.py integrity controls passed!")


if __name__ == "__main__":
    main()
