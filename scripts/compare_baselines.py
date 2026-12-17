#!/usr/bin/env python3
"""
Scope-safe baseline comparison for OpenSMX structured JSONL benchmark output
(`bench_all --json <file.jsonl>`).

Guardrails enforced before computing any speedup ratio:
  1. Single-source integrity: every JSONL record must carry a non-empty `gpu`
     identity (and consistent `cc` when present); mixed-GPU files are rejected.
  2. Device identity matching: `--gpu-short` (when provided) must match the GPU
     recorded in the JSONL file (or be auto-resolved from the JSONL `gpu` field).
  3. Verification gating: records with `verified != true` never yield speedup
     ratios and trigger a non-zero exit code so failed runs cannot enter pass tallies.
  4. Tier, unit, and workload equivalence:
     - Ratios are computed ONLY for Tier-1 (`T1`) device-resident primitives whose
       unit (`Gbps` or `op/s`) and workload/mode strictly match the pinned baseline.
     - Cross-scope/cross-mode operations (e.g., Tier-3 host APIs, Tier-2 SM9 schemes,
       Tier-2 padded SM3 vs raw 64B SM3, SM3 1 KiB Multi-Block vs raw 64B SM3,
       SM4-ECB vs CTR-only kernel) print absolute measured values with an explicit
       `N/A (<reason>)` scope note instead of a misleading ratio.
     - Same-GPU measured baselines are explicitly separated from same-model
       literature references (e.g., GAPS Table 4 on RTX 3080).
"""
import argparse
import csv
import json
import sys
from pathlib import Path


# Strict workload-equivalence contract for each (algorithm_family, operation).
# Operations NOT listed here (or with eligible=False) only print absolute measured values.
WORKLOAD_POLICY = {
    # SM2 Tier-1 vs CGCL-codes/gECC (same-GPU measured)
    ("SM2", "SM2 Sign"):            {"tier": "T1", "unit": "op/s", "kind": "same_gpu_measured", "eligible": True},
    ("SM2", "SM2 Fixed PMul"):      {"tier": "T1", "unit": "op/s", "kind": "same_gpu_measured", "eligible": True},
    ("SM2", "SM2 Verify"):          {"tier": "T1", "unit": "op/s", "kind": "same_gpu_measured", "eligible": True},
    ("SM2", "SM2 Unknown PMul"):    {"tier": "T1", "unit": "op/s", "kind": "same_gpu_measured", "eligible": True},
    # SM3 Tier-1: ONLY 64B single-block compression matches firefrogliu/sm3_gpu_cpu raw 64B baseline.
    ("SM3", "SM3 64B"):             {"tier": "T1", "unit": "Gbps", "kind": "same_gpu_measured", "eligible": True},
    ("SM3", "SM3 Multi-Block"):     {"tier": "T1", "unit": "Gbps", "kind": "same_gpu_measured", "eligible": False,
                                     "reason": "workload differs (1 KiB multi-block SoA vs raw 64B baseline)"},
    ("SM3", "SM3 Full-Msg Padded (1024B)"): {"tier": "T2", "unit": "Gbps", "kind": "same_gpu_measured", "eligible": False,
                                     "reason": "scope differs (Tier-2 padded full-msg vs raw 64B baseline)"},
    # SM4 Tier-1: ONLY CTR kernels match caixianzhang/SM4-GCM CTR-only kernel; ECB is a different mode.
    ("SM4", "SM4-CTR (0-BC 32KB)"):     {"tier": "T1", "unit": "Gbps", "kind": "same_gpu_measured", "eligible": True},
    ("SM4", "SM4-CTR (Bitsliced-32)"):  {"tier": "T1", "unit": "Gbps", "kind": "same_gpu_measured", "eligible": True},
    ("SM4", "SM4-CTR (T4-ILP2)"):       {"tier": "T1", "unit": "Gbps", "kind": "same_gpu_measured", "eligible": True},
    ("SM4", "SM4-ECB (0-BC 32KB)"):     {"tier": "T1", "unit": "Gbps", "kind": "same_gpu_measured", "eligible": False,
                                         "reason": "mode differs (SM4-ECB vs CTR-only baseline)"},
    ("SM4", "SM4-ECB (Bitsliced-32)"):  {"tier": "T1", "unit": "Gbps", "kind": "same_gpu_measured", "eligible": False,
                                         "reason": "mode differs (SM4-ECB vs CTR-only baseline)"},
    ("SM4", "SM4-ECB (T4-ILP2)"):       {"tier": "T1", "unit": "Gbps", "kind": "same_gpu_measured", "eligible": False,
                                         "reason": "mode differs (SM4-ECB vs CTR-only baseline)"},
    # SM9 Tier-1 Core vs GAPS Table 4 (published literature on RTX 3080 ONLY!)
    ("SM9 Core", "Pairing"):        {"tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True},
    ("SM9 Core", "G1 PM (GLV)"):    {"tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True},
    ("SM9 Core", "G1 fixed PM"):    {"tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True},
    ("SM9 Core", "G2 PM (GLS)"):    {"tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True},
    ("SM9 Core", "G2 fixed PM"):    {"tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True},
    ("SM9 Core", "GT Exp (GLS)"):   {"tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True},
    ("SM9 Core", "GT fixed Exp"):   {"tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True},
}


def normalize_gpu_name(name: str) -> str:
    s = " ".join(name.strip().lower().split())
    for prefix in ("nvidia geforce ", "nvidia "):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s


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
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{lineno}")
            rows.append(obj)
    if not rows:
        raise ValueError(f"JSONL input contains no benchmark records: {path}")
    return rows


def load_matrix_metadata(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Matrix CSV not found: {csv_path}")
    baselines_by_gpu = {}
    short_to_full = {}
    full_norm_to_short = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sn = (r.get("short_name") or "").strip()
            gn = (r.get("gpu_name") or "").strip()
            if not sn:
                continue
            baselines_by_gpu.setdefault(sn, {})
            if gn:
                short_to_full[sn] = gn
                full_norm_to_short[normalize_gpu_name(gn)] = sn
            full_norm_to_short[normalize_gpu_name(sn)] = sn

            base_str = (r.get("baseline_throughput") or "").strip()
            ratio_str = (r.get("speedup_vs_baseline_x") or "").strip()
            if not base_str or not ratio_str or ratio_str.upper().startswith("N/A"):
                continue
            base_val = float(base_str)
            if base_val <= 0.0:
                continue
            key = (r["algorithm_family"].strip(), r["operation"].strip())
            baselines_by_gpu[sn][key] = {
                "baseline": base_val,
                "unit": r["unit"].strip(),
                "source": r["baseline_source"].strip(),
            }
    return baselines_by_gpu, short_to_full, full_norm_to_short


def validate_single_source_gpu(records):
    gpu_identities = set()
    gpu_names = set()
    for idx, rec in enumerate(records, 1):
        gpu = rec.get("gpu")
        if not isinstance(gpu, str) or not gpu.strip():
            raise ValueError(f"Record #{idx} ({rec.get('operation', '?')}) is missing required 'gpu' field")
        cc = str(rec.get("cc", "")).strip()
        gpu_names.add(gpu.strip())
        gpu_identities.add((gpu.strip(), cc))
    if len(gpu_identities) != 1:
        desc = ", ".join(f"{g} (cc={c or '?'})" for g, c in sorted(gpu_identities))
        raise ValueError(f"Mixed GPU sources in single JSONL input: {desc}")
    return next(iter(gpu_names))


def main():
    ap = argparse.ArgumentParser(description="Scope-safe baseline comparison from OpenSMX JSONL logs.")
    ap.add_argument("--jsonl", required=True, type=Path, help="Input JSONL from bench_all/bench_e2e --json")
    ap.add_argument("--matrix-csv", type=Path,
                    default=Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "guomi_v12_gpu_matrix.csv",
                    help="Reference CSV containing matched-scope baselines")
    ap.add_argument("--gpu-short", default=None,
                    help="Expected short GPU name in CSV (e.g., 'RTX 5060 Ti', 'RTX 3080'); verified against JSONL gpu field")
    ap.add_argument("--allow-unknown-gpu", action="store_true",
                    help="Print raw measured values if the GPU is not present in --matrix-csv")
    args = ap.parse_args()

    try:
        records = load_jsonl(args.jsonl)
        baselines_by_gpu, short_to_full, full_norm_to_short = load_matrix_metadata(args.matrix_csv)
        jsonl_gpu_raw = validate_single_source_gpu(records)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    known_gpus = sorted(baselines_by_gpu.keys())
    jsonl_norm = normalize_gpu_name(jsonl_gpu_raw)
    resolved_short = full_norm_to_short.get(jsonl_norm)

    if args.gpu_short is not None:
        if args.gpu_short not in baselines_by_gpu:
            msg = f"GPU '{args.gpu_short}' not found in {args.matrix_csv.name}. Known GPUs: {', '.join(known_gpus)}"
            if not args.allow_unknown_gpu:
                print(f"ERROR: {msg} (pass --allow-unknown-gpu to print raw measured values)", file=sys.stderr)
                sys.exit(2)
            print(f"WARNING: {msg}", file=sys.stderr)
            active_short = None
        else:
            expected_norm = normalize_gpu_name(short_to_full.get(args.gpu_short, args.gpu_short))
            if jsonl_norm != expected_norm and jsonl_norm != normalize_gpu_name(args.gpu_short):
                print(
                    f"ERROR: GPU mismatch: JSONL records device '{jsonl_gpu_raw}', "
                    f"but --gpu-short requested '{args.gpu_short}' ({short_to_full.get(args.gpu_short, args.gpu_short)}). "
                    f"Refusing cross-device baseline comparison.",
                    file=sys.stderr,
                )
                sys.exit(2)
            active_short = args.gpu_short
    else:
        if resolved_short is None:
            msg = f"JSONL GPU '{jsonl_gpu_raw}' not found in {args.matrix_csv.name}. Known GPUs: {', '.join(known_gpus)}"
            if not args.allow_unknown_gpu:
                print(f"ERROR: {msg} (pass --allow-unknown-gpu to print raw measured values)", file=sys.stderr)
                sys.exit(2)
            print(f"WARNING: {msg}", file=sys.stderr)
        active_short = resolved_short

    baselines = baselines_by_gpu.get(active_short, {}) if active_short else {}
    has_unverified = False

    print(f"Device: {jsonl_gpu_raw} (matched matrix entry: {active_short or 'NONE'})")
    print(f"{'Tier':<5} {'Operation':<36} {'Path':<18} {'Measured':>14} {'Unit':<5} {'Baseline':>14} {'Ratio':>8}  Scope / Notes")
    print("-" * 144)

    for rec in records:
        tier = str(rec.get("tier", "?")).strip()
        fam = str(rec.get("family", "")).strip()
        op = str(rec.get("operation", "")).strip()
        kpath = str(rec.get("kernel_path", "")).strip()
        gbps = float(rec.get("throughput_gbps", 0.0) or 0.0)
        ops = float(rec.get("throughput_ops", 0.0) or 0.0)
        unit = "Gbps" if gbps > 0.0 else "op/s"
        val = gbps if unit == "Gbps" else ops
        verified = rec.get("verified") is True

        if not verified:
            has_unverified = True
            print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  REJECTED [unverified record]")
            continue

        if tier in ("T3", "T3_N1", "cold"):
            print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  Host-to-host {tier} (no Tier-1 baseline)")
            continue

        policy = WORKLOAD_POLICY.get((fam, op))
        if fam == "SM9 Schemes" or policy is None:
            print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  No matched-scope baseline")
            continue

        if not policy["eligible"]:
            print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  Omitted [{policy['reason']}]")
            continue

        if tier != policy["tier"]:
            print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  Omitted [tier mismatch: got {tier}, expected {policy['tier']}]")
            continue

        b = baselines.get((fam, op))
        if b is None:
            print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  No matched-scope baseline")
            continue

        if unit != b["unit"] or unit != policy["unit"]:
            print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  Omitted [unit mismatch: measured {unit}, baseline {b['unit']}]")
            continue

        kind = policy["kind"]
        if kind == "literature_same_model" and active_short != policy.get("lit_gpu"):
            print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {b['baseline']:>14.2f} {'N/A':>8}  {b['source']} [cross-GPU literature: ratio omitted]")
            continue

        ratio = val / b["baseline"]
        print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {b['baseline']:>14.2f} {ratio:>7.2f}x  {b['source']} [{kind}]")

    if has_unverified:
        print("ERROR: One or more JSONL records had verified != true; ratio comparisons withheld.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
