#!/usr/bin/env python3
"""
Scope-safe baseline comparison for OpenSMX structured JSONL benchmark output
(`bench_all --json <file.jsonl>`).

Guardrails enforced before computing any speedup ratio:
  1. Single-source integrity: every JSONL record must carry a non-empty `gpu`
     identity (and consistent `cc` when present); mixed-GPU files are rejected.
  2. Device identity matching: `--gpu-short` (when provided) must match the GPU
     recorded in the JSONL file (or be auto-resolved from the JSONL `gpu` field).
  3. Two-pass verification & numeric integrity gating:
     - Every record in the file is validated BEFORE any ratio row is emitted.
     - `verified` must be strictly boolean `True` (strings such as `"true"` fail).
     - `n_checked` must be a positive integer (and `>= n_attempted` when present).
     - Throughput values must be finite positive numbers; when `raw_ms`, `mean_ms`,
       `batch_size`, or `payload_bytes` are present, reported rates are cross-checked
       against them to reject synthetic or altered records.
     - If ANY record in the file fails integrity gating, ZERO ratios are printed
       and the script exits non-zero.
  4. Tier, unit, kernel-path, and workload equivalence:
     - Ratios are computed ONLY for Tier-1 (`T1`) device-resident primitives whose
       unit (`Gbps` or `op/s`), kernel path, and workload/mode strictly match the
       pinned reference baseline.
     - Cross-scope/cross-mode operations (e.g., Tier-3 host APIs, Tier-2 SM9 schemes,
       Tier-2 padded SM3 vs raw 64B SM3, SM3 1 KiB Multi-Block vs raw 64B SM3,
       SM4-ECB vs CTR-only kernel) print absolute measured values with an explicit
       `N/A (<reason>)` scope note instead of a misleading ratio.
     - Same-model matrix reference baselines (`same_model_matrix_baseline`) are
       explicitly separated from same-model published literature references
       (`literature_same_model`, e.g., GAPS Table 4 on RTX 3080).
"""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path


# Strict workload-equivalence contract for each (algorithm_family, operation).
# Operations NOT listed here (or with eligible=False) only print absolute measured values.
WORKLOAD_POLICY = {
    # SM2 Tier-1 vs CGCL-codes/gECC (same-model matrix baseline)
    ("SM2", "SM2 Sign"): {
        "tier": "T1", "unit": "op/s", "kind": "same_model_matrix_baseline", "eligible": True,
        "allowed_paths": {"w=24+precomp-inv1d"},
    },
    ("SM2", "SM2 Fixed PMul"): {
        "tier": "T1", "unit": "op/s", "kind": "same_model_matrix_baseline", "eligible": True,
        "allowed_paths": {"w=24"},
    },
    ("SM2", "SM2 Verify"): {
        "tier": "T1", "unit": "op/s", "kind": "same_model_matrix_baseline", "eligible": True,
        "allowed_paths": {"w=24+w5-0inv"},
    },
    ("SM2", "SM2 Unknown PMul"): {
        "tier": "T1", "unit": "op/s", "kind": "same_model_matrix_baseline", "eligible": True,
        "allowed_paths": {"L2-w5"},
    },
    # SM3 Tier-1: ONLY 64B single-block compression matches firefrogliu/sm3_gpu_cpu raw 64B baseline.
    ("SM3", "SM3 64B"): {
        "tier": "T1", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": True,
        "allowed_paths": {"64B-batch"},
    },
    ("SM3", "SM3 Multi-Block"): {
        "tier": "T1", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": False,
        "reason": "workload differs (1 KiB multi-block SoA vs raw 64B baseline)",
    },
    ("SM3", "SM3 Full-Msg Padded (1024B)"): {
        "tier": "T2", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": False,
        "reason": "scope differs (Tier-2 padded full-msg vs raw 64B baseline)",
    },
    ("SM3", "SM3-HMAC Shared-Key (1024B)"): {
        "tier": "T2", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": False,
        "reason": "scope differs (Tier-2 SM3-HMAC RFC 2104 vs raw 64B SM3 baseline)",
    },
    ("SM3", "SM3-HMAC Multi-Key (1024B)"): {
        "tier": "T2", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": False,
        "reason": "scope differs (Tier-2 multi-key SM3-HMAC vs raw 64B SM3 baseline)",
    },
    # SM4 Tier-1: ONLY CTR kernels match caixianzhang/SM4-GCM CTR-only kernel; ECB is a different mode.
    ("SM4", "SM4-CTR (0-BC 32KB)"): {
        "tier": "T1", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": True,
        "allowed_paths": {"0-BC-32KB"},
    },
    ("SM4", "SM4-CTR (Bitsliced-32)"): {
        "tier": "T1", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": True,
        "allowed_paths": {"BS32"},
    },
    ("SM4", "SM4-CTR (T4-ILP2)"): {
        "tier": "T1", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": True,
        "allowed_paths": {"T4-ILP2"},
    },
    ("SM4", "SM4-ECB (0-BC 32KB)"): {
        "tier": "T1", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": False,
        "reason": "mode differs (SM4-ECB vs CTR-only baseline)",
    },
    ("SM4", "SM4-ECB (Bitsliced-32)"): {
        "tier": "T1", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": False,
        "reason": "mode differs (SM4-ECB vs CTR-only baseline)",
    },
    ("SM4", "SM4-ECB (T4-ILP2)"): {
        "tier": "T1", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": False,
        "reason": "mode differs (SM4-ECB vs CTR-only baseline)",
    },
    ("SM4", "SM4-GCM Single-Stream (AEAD)"): {
        "tier": "T2", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": False,
        "reason": "mode differs (Tier-2 SM4-GCM AEAD vs CTR-only baseline)",
    },
    ("SM4", "SM4-GCM Batch (1024B)"): {
        "tier": "T2", "unit": "Gbps", "kind": "same_model_matrix_baseline", "eligible": False,
        "reason": "mode differs (Tier-2 batched multi-key SM4-GCM vs CTR-only baseline)",
    },
    # SM9 Tier-1 Core vs GAPS Table 4 (published literature on RTX 3080 ONLY!)
    ("SM9 Core", "Pairing"): {
        "tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True,
        "allowed_paths": {"Coop3"},
    },
    ("SM9 Core", "G1 PM (GLV)"): {
        "tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True,
        "allowed_paths": {"GLV-L2w5"},
    },
    ("SM9 Core", "G1 fixed PM"): {
        "tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True,
        "allowed_paths": {"G1-w26", "G1-w22"},
    },
    ("SM9 Core", "G2 PM (GLS)"): {
        "tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True,
        "allowed_paths": {"GLS-G2JacW"},
    },
    ("SM9 Core", "G2 fixed PM"): {
        "tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True,
        "allowed_paths": {"G2-w26+J12", "G2-w22"},
    },
    ("SM9 Core", "GT Exp (GLS)"): {
        "tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True,
        "allowed_paths": {"GLS-Booth5"},
    },
    ("SM9 Core", "GT fixed Exp"): {
        "tier": "T1", "unit": "op/s", "kind": "literature_same_model", "lit_gpu": "RTX 3080", "eligible": True,
        "allowed_paths": {"GT26J", "GT25", "GT22"},
    },
}


def normalize_gpu_name(name: str) -> str:
    s = " ".join(name.strip().lower().split())
    for prefix in ("nvidia geforce ", "nvidia "):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s


def is_strict_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def parse_finite_nonneg(rec: dict, field: str, default=0.0):
    if field not in rec or rec[field] is None:
        return default, True
    v = rec[field]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 0.0, False
    fv = float(v)
    if not math.isfinite(fv) or fv < 0.0:
        return 0.0, False
    return fv, True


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
    hw_by_short = {}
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
            cc_s = (r.get("compute_cap") or "").strip()
            sm_s = (r.get("sm_count") or "").strip()
            if sn not in hw_by_short and cc_s and sm_s.isdigit():
                hw_by_short[sn] = {"cc": cc_s, "sm_count": int(sm_s)}

            base_str = (r.get("baseline_throughput") or "").strip()
            ratio_str = (r.get("speedup_vs_baseline_x") or "").strip()
            if not base_str or not ratio_str or ratio_str.upper().startswith("N/A"):
                continue
            base_val = float(base_str)
            if not math.isfinite(base_val) or base_val <= 0.0:
                continue
            key = (r["algorithm_family"].strip(), r["operation"].strip())
            baselines_by_gpu[sn][key] = {
                "baseline": base_val,
                "unit": r["unit"].strip(),
                "source": r["baseline_source"].strip(),
            }
    return baselines_by_gpu, short_to_full, full_norm_to_short, hw_by_short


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


def validate_record_integrity(rec: dict, idx: int, expected_hw=None):
    """Return a list of integrity error strings for a single record (empty list means valid)."""
    errs = []
    op = str(rec.get("operation", "?")).strip()
    fam = str(rec.get("family", "")).strip()
    tier = str(rec.get("tier", "?")).strip()
    policy = WORKLOAD_POLICY.get((fam, op))

    # 1. Strict boolean verified check
    if rec.get("verified") is not True:
        errs.append("unverified record (verified != true)")

    # 2. Hardware metadata consistency against matched matrix GPU (when available)
    if expected_hw is not None:
        if "cc" in rec and rec["cc"] is not None:
            cc_val = str(rec["cc"]).strip()
            if cc_val != expected_hw["cc"]:
                errs.append(f"cc={cc_val!r} disagrees with expected {expected_hw['cc']!r}")
        if "sm_count" in rec and rec["sm_count"] is not None:
            sm_val = rec["sm_count"]
            if not is_strict_int(sm_val) or sm_val != expected_hw["sm_count"]:
                errs.append(f"sm_count={sm_val!r} disagrees with expected {expected_hw['sm_count']}")

    # 3. Verification counts & run coverage checks
    nc = rec.get("n_checked")
    if "n_checked" in rec:
        if not is_strict_int(nc) or nc <= 0:
            errs.append(f"n_checked={nc!r} (must be positive integer)")
    elif policy is not None and policy.get("eligible") and tier == policy.get("tier"):
        errs.append("missing required n_checked on eligible record")

    na = rec.get("n_attempted")
    if "n_attempted" in rec:
        if not is_strict_int(na) or na <= 0:
            errs.append(f"n_attempted={na!r} (must be positive integer)")
        elif is_strict_int(nc) and nc != na:
            errs.append(f"n_checked ({nc}) != n_attempted ({na})")

    runs = rec.get("runs")
    if "runs" in rec and rec["runs"] is not None:
        if not is_strict_int(runs) or runs <= 0:
            errs.append(f"runs={runs!r} (must be positive integer)")

    checked_runs = rec.get("checked_runs")
    if "checked_runs" in rec and rec["checked_runs"] is not None:
        if not is_strict_int(checked_runs) or checked_runs <= 0:
            errs.append(f"checked_runs={checked_runs!r} (must be positive integer)")
        elif is_strict_int(runs) and runs > 0 and checked_runs > runs:
            errs.append(f"checked_runs ({checked_runs}) > runs ({runs})")

    # 4. Finite positive rate check
    gbps, ok_gbps = parse_finite_nonneg(rec, "throughput_gbps", 0.0)
    ops, ok_ops = parse_finite_nonneg(rec, "throughput_ops", 0.0)
    if not ok_gbps or not ok_ops:
        errs.append("non-finite or negative throughput field")
        return errs
    if gbps <= 0.0 and ops <= 0.0:
        errs.append("missing or non-positive throughput rate")
        return errs

    # Determine effective unit for rate consistency checks.
    # If an eligible record explicitly swaps unit (e.g., Gbps on an op/s policy), let Pass 2
    # report the scope-level unit mismatch unless the record itself is missing rates.
    unit = "Gbps" if gbps > 0.0 else "op/s"
    is_unit_mismatch = (policy is not None and unit != policy["unit"])

    # 5. Require timing data and cross-check raw_ms vs mean_ms, runs, and p95_ms
    mean_ms = None
    if "mean_ms" in rec and rec["mean_ms"] is not None:
        mv, ok_m = parse_finite_nonneg(rec, "mean_ms", 0.0)
        if not ok_m or mv <= 0.0:
            errs.append(f"invalid mean_ms={rec['mean_ms']!r}")
        else:
            mean_ms = mv

    parsed_raw = None
    if "raw_ms" in rec and rec["raw_ms"] is not None:
        raw = rec["raw_ms"]
        if not isinstance(raw, list) or len(raw) == 0:
            errs.append("raw_ms must be a non-empty list")
        else:
            parsed_raw = []
            for v in raw:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0.0:
                    errs.append("raw_ms contains non-finite or non-positive entry")
                    parsed_raw = None
                    break
                parsed_raw.append(float(v))
            if parsed_raw is not None:
                if is_strict_int(runs) and runs > 0 and len(parsed_raw) != runs:
                    errs.append(f"runs ({runs}) != len(raw_ms) ({len(parsed_raw)})")
                raw_mean = sum(parsed_raw) / len(parsed_raw)
                if mean_ms is not None and abs(mean_ms - raw_mean) / max(raw_mean, 1e-12) > 0.01:
                    errs.append(f"mean_ms ({mean_ms:.6f}) disagrees with raw_ms mean ({raw_mean:.6f})")
                elif mean_ms is None:
                    mean_ms = raw_mean

    if "p95_ms" in rec and rec["p95_ms"] is not None:
        pv, ok_p = parse_finite_nonneg(rec, "p95_ms", 0.0)
        if not ok_p or pv <= 0.0:
            errs.append(f"invalid p95_ms={rec['p95_ms']!r}")
        elif parsed_raw is not None:
            s_raw = sorted(parsed_raw)
            exp_p95 = s_raw[max(1, min(len(s_raw), int(math.ceil(0.95 * len(s_raw))))) - 1]
            if abs(pv - exp_p95) / max(exp_p95, 1e-12) > 0.01:
                errs.append(f"p95_ms ({pv:.6f}) disagrees with raw_ms p95 ({exp_p95:.6f})")

    if mean_ms is None:
        errs.append("missing timing fields (mean_ms or raw_ms required to verify throughput)")

    # 6. Validate sizing fields, check upper bound on n_checked/n_attempted, and recompute throughput
    bs = rec.get("batch_size")
    pb = rec.get("payload_bytes")
    valid_bs = is_strict_int(bs) and bs > 0
    valid_pb = is_strict_int(pb) and pb >= 0

    if "batch_size" in rec and rec["batch_size"] is not None and not valid_bs:
        errs.append(f"invalid batch_size={bs!r}")
    if "payload_bytes" in rec and rec["payload_bytes"] is not None and not valid_pb:
        errs.append(f"invalid payload_bytes={pb!r}")

    if valid_bs or (valid_pb and pb > 0):
        max_units = max(bs if valid_bs else 0, (pb // 16) if valid_pb else 0)
        if is_strict_int(nc) and nc > max_units:
            errs.append(f"n_checked ({nc}) exceeds workload capacity ({max_units})")
        if is_strict_int(na) and na > max_units:
            errs.append(f"n_attempted ({na}) exceeds workload capacity ({max_units})")

    if mean_ms is not None and not is_unit_mismatch:
        if unit == "op/s":
            if not valid_bs:
                errs.append("missing required batch_size for op/s throughput verification")
            else:
                exp_ops = float(bs) / (mean_ms * 1e-3)
                if abs(ops - exp_ops) / max(exp_ops, 1e-12) > 0.02:
                    errs.append(f"throughput_ops ({ops:.2f}) inconsistent with batch_size/mean_ms ({exp_ops:.2f})")
        elif unit == "Gbps":
            if not valid_pb or pb == 0:
                errs.append("missing or zero payload_bytes for Gbps throughput verification")
            else:
                op_name = str(rec.get("operation", ""))
                tier_name = str(rec.get("tier", ""))
                expected_bpu = None
                if tier_name == "T1":
                    if op_name in ("SM3 64B", "SM3 Multi-Block"):
                        expected_bpu = 64
                    elif op_name.startswith("SM4-"):
                        expected_bpu = 16
                elif tier_name == "T2":
                    if op_name in ("SM3 Full-Msg Padded (1024B)", "SM3-HMAC Shared-Key (1024B)",
                                   "SM3-HMAC Multi-Key (1024B)", "SM4-GCM Batch (1024B)"):
                        expected_bpu = 1024
                    elif op_name == "SM4-GCM Single-Stream (AEAD)":
                        expected_bpu = 16
                if expected_bpu is not None:
                    if not valid_bs:
                        errs.append(f"missing batch_size for {op_name} payload_bytes semantic check")
                    elif pb != bs * expected_bpu:
                        errs.append(
                            f"payload_bytes ({pb}) disagrees with batch_size*bytes_per_unit "
                            f"({bs}*{expected_bpu}={bs * expected_bpu}) for {op_name}"
                        )
                exp_gbps = (float(pb) * 8.0) / (mean_ms * 1e6)
                if abs(gbps - exp_gbps) / max(exp_gbps, 1e-12) > 0.02:
                    errs.append(f"throughput_gbps ({gbps:.4f}) inconsistent with payload_bytes/mean_ms ({exp_gbps:.4f})")
            if valid_bs and ops > 0.0:
                exp_ops = float(bs) / (mean_ms * 1e-3)
                if abs(ops - exp_ops) / max(exp_ops, 1e-12) > 0.02:
                    errs.append(f"throughput_ops ({ops:.2f}) inconsistent with batch_size/mean_ms ({exp_ops:.2f})")

    return errs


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
        baselines_by_gpu, short_to_full, full_norm_to_short, hw_by_short = load_matrix_metadata(args.matrix_csv)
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

    # Pass 1: Validate ALL records before printing ANY ratio rows (all-or-nothing integrity gate).
    expected_hw = hw_by_short.get(active_short) if active_short else None
    record_errors = {}
    for idx, rec in enumerate(records, 1):
        errs = validate_record_integrity(rec, idx, expected_hw=expected_hw)
        if errs:
            record_errors[idx] = errs

    baselines = baselines_by_gpu.get(active_short, {}) if active_short else {}
    print(f"Device: {jsonl_gpu_raw} (matched matrix entry: {active_short or 'NONE'})")
    print(f"{'Tier':<5} {'Operation':<36} {'Path':<18} {'Measured':>14} {'Unit':<5} {'Baseline':>14} {'Ratio':>8}  Scope / Notes")
    print("-" * 148)

    if record_errors:
        for idx, rec in enumerate(records, 1):
            tier = str(rec.get("tier", "?")).strip()
            op = str(rec.get("operation", "")).strip()
            kpath = str(rec.get("kernel_path", "")).strip()
            gbps, _ = parse_finite_nonneg(rec, "throughput_gbps", 0.0)
            ops, _ = parse_finite_nonneg(rec, "throughput_ops", 0.0)
            unit = "Gbps" if gbps > 0.0 else "op/s"
            val = gbps if unit == "Gbps" else ops
            if idx in record_errors:
                reason = "; ".join(record_errors[idx])
                print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  REJECTED [{reason}]")
            else:
                print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  Withheld [file failed integrity gate]")
        print(
            f"ERROR: {len(record_errors)} of {len(records)} JSONL records failed verification/integrity checks; "
            f"all ratio comparisons withheld.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Pass 2: All records passed integrity checks; apply strict scope, tier, unit, and kernel-path matching.
    for rec in records:
        tier = str(rec.get("tier", "?")).strip()
        fam = str(rec.get("family", "")).strip()
        op = str(rec.get("operation", "")).strip()
        kpath = str(rec.get("kernel_path", "")).strip()
        gbps, _ = parse_finite_nonneg(rec, "throughput_gbps", 0.0)
        ops, _ = parse_finite_nonneg(rec, "throughput_ops", 0.0)
        unit = "Gbps" if gbps > 0.0 else "op/s"
        val = gbps if unit == "Gbps" else ops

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

        allowed_paths = policy.get("allowed_paths")
        if allowed_paths is not None and kpath not in allowed_paths:
            print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  Omitted [kernel_path mismatch: got '{kpath}']")
            continue

        kind = policy["kind"]
        if kind == "literature_same_model" and active_short != policy.get("lit_gpu"):
            lit_b = baselines_by_gpu.get(policy.get("lit_gpu"), {}).get((fam, op))
            if lit_b is not None:
                print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {lit_b['baseline']:>14.2f} {'N/A':>8}  {lit_b['source']} [cross-GPU literature: ratio omitted]")
            else:
                print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  [cross-GPU literature: ratio omitted]")
            continue

        b = baselines.get((fam, op))
        if b is None:
            print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  No matched-scope baseline")
            continue

        if unit != b["unit"] or unit != policy["unit"]:
            print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {'—':>14} {'N/A':>8}  Omitted [unit mismatch: measured {unit}, baseline {b['unit']}]")
            continue

        ratio = val / b["baseline"]
        print(f"{tier:<5} {op:<36} {kpath:<18} {val:>14.2f} {unit:<5} {b['baseline']:>14.2f} {ratio:>7.2f}x  {b['source']} [{kind}]")


if __name__ == "__main__":
    main()
