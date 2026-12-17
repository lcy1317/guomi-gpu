#!/usr/bin/env python3
"""
Regression test suite for scripts/compare_baselines.py.
Exercises all device-matching, single-source, verification-gating, tier, unit,
and workload-equivalence controls (13 cases).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "compare_baselines.py"
MATRIX = REPO_ROOT / "benchmarks" / "results" / "guomi_v12_gpu_matrix.csv"


def run_cmp(jsonl_path: Path, extra_args):
    cmd = [sys.executable, str(SCRIPT), "--jsonl", str(jsonl_path), "--matrix-csv", str(MATRIX), *extra_args]
    return subprocess.run(cmd, text=True, capture_output=True)


def write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def count_ratios(text: str) -> int:
    return text.count("[same_gpu_measured]") + text.count("[literature_same_model]")


def main():
    base_sm2 = {
        "version": "v12.3",
        "gpu": "NVIDIA GeForce RTX 5060 Ti",
        "cc": "12.0",
        "tier": "T1",
        "family": "SM2",
        "operation": "SM2 Sign",
        "kernel_path": "w=24+precomp-inv1d",
        "verified": True,
        "throughput_ops": 263693226.88,
        "throughput_gbps": 0.0,
    }
    base_sm3_64 = {
        "version": "v12.3",
        "gpu": "NVIDIA GeForce RTX 5060 Ti",
        "cc": "12.0",
        "tier": "T1",
        "family": "SM3",
        "operation": "SM3 64B",
        "kernel_path": "64B-batch",
        "verified": True,
        "throughput_ops": 4100000000.0,
        "throughput_gbps": 2117.91,
    }
    base_sm3_mb = dict(base_sm3_64, operation="SM3 Multi-Block", kernel_path="SoA-1KiB-405MiB", throughput_gbps=2843.06)
    base_sm4_ctr = dict(base_sm3_64, family="SM4", operation="SM4-CTR (Bitsliced-32)", kernel_path="BS32", throughput_gbps=1494.45)
    base_sm4_ecb = dict(base_sm3_64, family="SM4", operation="SM4-ECB (Bitsliced-32)", kernel_path="BS32", throughput_gbps=1424.29)
    base_host = dict(base_sm3_64, tier="T3", operation="SM3 Full-Msg Padded E2E (1024B, 64 MiB)", kernel_path="host-public-api", throughput_gbps=106.84)
    base_sm9_3080 = {
        "version": "v12.3",
        "gpu": "NVIDIA GeForce RTX 3080",
        "cc": "8.6",
        "tier": "T1",
        "family": "SM9 Core",
        "operation": "Pairing",
        "kernel_path": "Coop3",
        "verified": True,
        "throughput_ops": 940600.0,
        "throughput_gbps": 0.0,
    }

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. Native 5060 Ti with mixed eligible + non-eligible rows (SM3 Multi-Block & SM4-ECB must NOT get ratios!)
        p_nat = tmp / "native.jsonl"
        write_jsonl(p_nat, [base_sm2, base_sm3_64, base_sm3_mb, base_sm4_ctr, base_sm4_ecb])
        r = run_cmp(p_nat, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 0, f"native failed: {r.stderr}"
        assert count_ratios(r.stdout) == 3, f"expected 3 ratios (SM2 Sign, SM3 64B, SM4-CTR), got {count_ratios(r.stdout)}:\n{r.stdout}"

        # 2. Wrong --gpu-short (RTX 3080 on 5060 Ti JSONL) -> MUST reject (rc=2, 0 ratios)
        r = run_cmp(p_nat, ["--gpu-short", "RTX 3080"])
        assert r.returncode == 2 and count_ratios(r.stdout) == 0, f"wrong_3080 not rejected: rc={r.returncode}\n{r.stdout}\n{r.stderr}"

        # 3. Wrong --gpu-short (RTX 4090 on 5060 Ti JSONL) -> MUST reject (rc=2, 0 ratios)
        r = run_cmp(p_nat, ["--gpu-short", "RTX 4090"])
        assert r.returncode == 2 and count_ratios(r.stdout) == 0, f"wrong_4090 not rejected: rc={r.returncode}"

        # 4. Unknown GPU without --allow-unknown-gpu -> rc=2
        r = run_cmp(p_nat, ["--gpu-short", "UNLISTED"])
        assert r.returncode == 2 and count_ratios(r.stdout) == 0, f"unknown not rejected: rc={r.returncode}"

        # 5. Unknown GPU WITH --allow-unknown-gpu -> rc=0, 0 ratios
        r = run_cmp(p_nat, ["--gpu-short", "UNLISTED", "--allow-unknown-gpu"])
        assert r.returncode == 0 and count_ratios(r.stdout) == 0, f"permissive failed: rc={r.returncode}"

        # 6. Host T3 JSONL -> rc=0, 0 ratios
        p_host = tmp / "host.jsonl"
        write_jsonl(p_host, [base_host])
        r = run_cmp(p_host, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 0 and count_ratios(r.stdout) == 0, f"host failed: rc={r.returncode}"

        # 7. Unverified record -> MUST withhold ratio and exit non-zero!
        p_unv = tmp / "unverified.jsonl"
        write_jsonl(p_unv, [dict(base_sm2, verified=False)])
        r = run_cmp(p_unv, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode != 0 and count_ratios(r.stdout) == 0, f"unverified not rejected: rc={r.returncode}\n{r.stdout}"

        # 8. Wrong unit (Gbps on op/s baseline) -> 0 ratios
        p_unit = tmp / "wrong_unit.jsonl"
        write_jsonl(p_unit, [dict(base_sm2, throughput_gbps=1.0, throughput_ops=0.0)])
        r = run_cmp(p_unit, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 0 and count_ratios(r.stdout) == 0 and "unit mismatch" in r.stdout, f"wrong_unit failed:\n{r.stdout}"

        # 9. Wrong tier (T2 on T1 SM2 Sign) -> 0 ratios
        p_tier = tmp / "wrong_tier.jsonl"
        write_jsonl(p_tier, [dict(base_sm2, tier="T2")])
        r = run_cmp(p_tier, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 0 and count_ratios(r.stdout) == 0 and "tier mismatch" in r.stdout, f"wrong_tier failed:\n{r.stdout}"

        # 10. Mixed GPU sources in one JSONL -> rc=2, 0 ratios
        p_mix = tmp / "mixed.jsonl"
        write_jsonl(p_mix, [base_sm2, dict(base_sm2, gpu="NVIDIA GeForce RTX 4090", cc="8.9")])
        r = run_cmp(p_mix, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 2 and count_ratios(r.stdout) == 0, f"mixed_source not rejected: rc={r.returncode}"

        # 11. Missing GPU field -> rc=2, 0 ratios
        p_nogpu = tmp / "missing_gpu.jsonl"
        no_gpu = {k: v for k, v in base_sm2.items() if k != "gpu"}
        write_jsonl(p_nogpu, [no_gpu])
        r = run_cmp(p_nogpu, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 2 and count_ratios(r.stdout) == 0, f"missing_gpu not rejected: rc={r.returncode}"

        # 12. Literature same-model allowed on RTX 3080, omitted cross-GPU on RTX 5060 Ti
        p_3080 = tmp / "rtx3080_sm9.jsonl"
        write_jsonl(p_3080, [base_sm9_3080])
        r = run_cmp(p_3080, ["--gpu-short", "RTX 3080"])
        assert r.returncode == 0 and r.stdout.count("[literature_same_model]") == 1, f"rtx3080 lit failed:\n{r.stdout}"

        p_5060_sm9 = tmp / "rtx5060_sm9.jsonl"
        write_jsonl(p_5060_sm9, [dict(base_sm9_3080, gpu="NVIDIA GeForce RTX 5060 Ti", cc="12.0")])
        r = run_cmp(p_5060_sm9, ["--gpu-short", "RTX 5060 Ti"])
        assert r.returncode == 0 and count_ratios(r.stdout) == 0 and "cross-GPU literature" in r.stdout, f"5060 sm9 cross-gpu failed:\n{r.stdout}"

        # 13. Auto-detect GPU when --gpu-short omitted
        r = run_cmp(p_nat, [])
        assert r.returncode == 0 and count_ratios(r.stdout) == 3, f"auto-detect failed:\n{r.stdout}\n{r.stderr}"

    print("PASS: All 13 compare_baselines.py scope/integrity controls passed!")


if __name__ == "__main__":
    main()
