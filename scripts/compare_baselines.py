#!/usr/bin/env python3
"""
Compare structured JSONL benchmark output from `bench_all --json <file.jsonl>`
against pinned same-GPU measured baselines or published literature references
(e.g., GAPS Table 4 on RTX 3080).

Strictly refuses cross-scope ratios (such as Tier-2 device-resident SM9 schemes
against GAPS Table 2 host-to-host scheme requests) and explicitly labels whether
each baseline is same-GPU measured or a same-model literature value.
"""
import argparse
import csv
import json
from pathlib import Path


def load_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_matrix_baselines(csv_path: Path, gpu_short: str):
    baselines = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["short_name"] == gpu_short:
                base_str = r.get("baseline_throughput", "")
                ratio_str = r.get("speedup_vs_baseline_x", "")
                if not base_str or ratio_str in ("", "N/A"):
                    continue
                baselines[(r["algorithm_family"], r["operation"])] = {
                    "baseline": float(base_str),
                    "unit": r["unit"],
                    "source": r["baseline_source"],
                    "kind": "literature_same_model" if "GAPS" in r["baseline_source"] else "same_gpu_measured",
                }
    return baselines


def main():
    ap = argparse.ArgumentParser(description="Scope-safe baseline comparison from OpenSMX JSONL logs.")
    ap.add_argument("--jsonl", required=True, type=Path, help="Input JSONL from bench_all --json")
    ap.add_argument("--matrix-csv", type=Path,
                    default=Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "guomi_v12_gpu_matrix.csv",
                    help="Reference CSV containing matched-scope baselines")
    ap.add_argument("--gpu-short", required=True, help="Short GPU name in CSV (e.g., 'RTX 5060 Ti', 'RTX 3080')")
    args = ap.parse_args()

    records = load_jsonl(args.jsonl)
    baselines = load_matrix_baselines(args.matrix_csv, args.gpu_short)

    print(f"{'Tier':<4} {'Operation':<30} {'Path':<14} {'Measured':>14} {'Unit':<5} {'Baseline':>14} {'Ratio':>8}  Source (Scope)")
    print("-" * 124)
    for rec in records:
        fam = rec["family"]
        op = rec["operation"]
        unit = "Gbps" if rec["throughput_gbps"] > 0 else "op/s"
        val = rec["throughput_gbps"] if unit == "Gbps" else rec["throughput_ops"]
        b = baselines.get((fam, op))
        # Refuse cross-scope ratios on Tier-2 SM9 schemes or cross-GPU GAPS Table 4 comparisons
        if b is None or (fam == "SM9 Schemes"):
            print(f"{rec['tier']:<4} {op:<30} {rec['kernel_path']:<14} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  No matched-scope baseline")
        elif b["kind"] == "literature_same_model" and args.gpu_short != "RTX 3080":
            print(f"{rec['tier']:<4} {op:<30} {rec['kernel_path']:<14} {val:>14.2f} {unit:<5} {b['baseline']:>14.2f} {'crossGPU':>8}  {b['source']} [cross-GPU: ratio omitted]")
        else:
            ratio = val / b["baseline"]
            print(f"{rec['tier']:<4} {op:<30} {rec['kernel_path']:<14} {val:>14.2f} {unit:<5} {b['baseline']:>14.2f} {ratio:>7.2f}x  {b['source']} [{b['kind']}]")


if __name__ == "__main__":
    main()
