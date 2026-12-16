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
import sys
from pathlib import Path


def load_jsonl(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"JSONL input not found: {path}")
    rows = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{lineno}: {exc}") from exc
    if not rows:
        raise ValueError(f"JSONL input contains no benchmark records: {path}")
    return rows


def load_matrix_baselines(csv_path: Path, gpu_short: str):
    if not csv_path.exists():
        raise FileNotFoundError(f"Matrix CSV not found: {csv_path}")
    baselines = {}
    known_gpus = set()
    with csv_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sn = r.get("short_name", "").strip()
            if sn:
                known_gpus.add(sn)
            if sn != gpu_short:
                continue
            base_str = (r.get("baseline_throughput") or "").strip()
            ratio_str = (r.get("speedup_vs_baseline_x") or "").strip()
            # Reject empty or cross-scope rows (e.g., "N/A (cross-scope)")
            if not base_str or not ratio_str or ratio_str.upper().startswith("N/A"):
                continue
            base_val = float(base_str)
            if base_val <= 0.0:
                continue
            src = r["baseline_source"]
            baselines[(r["algorithm_family"], r["operation"])] = {
                "baseline": base_val,
                "unit": r["unit"],
                "source": src,
                "kind": "literature_same_model" if "GAPS" in src else "same_gpu_measured",
            }
    return baselines, sorted(known_gpus)


def main():
    ap = argparse.ArgumentParser(description="Scope-safe baseline comparison from OpenSMX JSONL logs.")
    ap.add_argument("--jsonl", required=True, type=Path, help="Input JSONL from bench_all --json")
    ap.add_argument("--matrix-csv", type=Path,
                    default=Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "guomi_v12_gpu_matrix.csv",
                    help="Reference CSV containing matched-scope baselines")
    ap.add_argument("--gpu-short", required=True, help="Short GPU name in CSV (e.g., 'RTX 5060 Ti', 'RTX 3080')")
    ap.add_argument("--allow-unknown-gpu", action="store_true",
                    help="Print measured values even if --gpu-short is not present in --matrix-csv")
    args = ap.parse_args()

    try:
        records = load_jsonl(args.jsonl)
        baselines, known_gpus = load_matrix_baselines(args.matrix_csv, args.gpu_short)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    if args.gpu_short not in known_gpus:
        msg = f"GPU '{args.gpu_short}' not found in {args.matrix_csv.name}. Known GPUs: {', '.join(known_gpus)}"
        if not args.allow_unknown_gpu:
            print(f"ERROR: {msg} (pass --allow-unknown-gpu to print raw measured values)", file=sys.stderr)
            sys.exit(2)
        print(f"WARNING: {msg}", file=sys.stderr)

    print(f"{'Tier':<5} {'Operation':<34} {'Path':<18} {'Measured':>14} {'Unit':<5} {'Baseline':>14} {'Ratio':>8}  Source (Scope)")
    print("-" * 134)
    for rec in records:
        tier = rec.get("tier", "?")
        fam = rec.get("family", "")
        op = rec.get("operation", "")
        kpath = rec.get("kernel_path", "")
        gbps = float(rec.get("throughput_gbps", 0.0))
        ops = float(rec.get("throughput_ops", 0.0))
        unit = "Gbps" if gbps > 0.0 else "op/s"
        val = gbps if unit == "Gbps" else ops

        if tier in ("T3", "T3_N1", "cold"):
            print(f"{tier:<5} {op:<34} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  Host-to-host {tier} (no Tier-1 baseline)")
            continue

        b = baselines.get((fam, op))
        # Refuse cross-scope ratios on Tier-2 SM9 schemes or cross-GPU GAPS Table 4 comparisons
        if b is None or fam == "SM9 Schemes":
            print(f"{tier:<5} {op:<34} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  No matched-scope baseline")
        elif b["kind"] == "literature_same_model" and args.gpu_short != "RTX 3080":
            print(f"{tier:<5} {op:<34} {kpath:<18} {val:>14.2f} {unit:<5} {b['baseline']:>14.2f} {'crossGPU':>8}  {b['source']} [cross-GPU: ratio omitted]")
        else:
            ratio = val / b["baseline"]
            print(f"{tier:<5} {op:<34} {kpath:<18} {val:>14.2f} {unit:<5} {b['baseline']:>14.2f} {ratio:>7.2f}x  {b['source']} [{b['kind']}]")


if __name__ == "__main__":
    main()
