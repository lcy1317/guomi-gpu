#!/usr/bin/env python3
"""
Validate a 3-process paired SM3 crossover CSV produced by `bench_crossover --mode paired_sm3`
and summarize per-batch median paired speedups (CPU_time / GPU_time per trial).
"""
import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EXPECTED_FIELDS = ["gpu", "threads", "process", "batch", "rep", "position", "method", "us"]
EXPECTED_SIZES = [1, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]


def nearest_rank_p95(vals):
    s = sorted(vals)
    idx = max(1, min(len(s), int(math.ceil(0.95 * len(s)))))
    return s[idx - 1]


def main():
    ap = argparse.ArgumentParser(description="Verify paired SM3 CSV completeness and summarize paired ratios.")
    ap.add_argument("csv_path", type=Path, help="Paired SM3 CSV path (e.g., paired_sm3.csv)")
    ap.add_argument("--expected-procs", type=int, default=3)
    ap.add_argument("--expected-reps", type=int, default=11)
    args = ap.parse_args()

    if not args.csv_path.exists():
        print(f"ERROR: CSV not found: {args.csv_path}", file=sys.stderr)
        sys.exit(2)

    gpus = set()
    threads_set = set()
    groups = defaultdict(list)
    by_batch_trial = defaultdict(lambda: defaultdict(dict))
    total_rows = 0

    with args.csv_path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if r.fieldnames != EXPECTED_FIELDS:
            print(f"ERROR: Unexpected CSV header {r.fieldnames} (expected {EXPECTED_FIELDS})", file=sys.stderr)
            sys.exit(1)
        for row in r:
            total_rows += 1
            if None in row or any(row[k] is None for k in EXPECTED_FIELDS):
                print(f"ERROR: Malformed row #{total_rows}: {row}", file=sys.stderr)
                sys.exit(1)
            try:
                gpu = row["gpu"].strip()
                t = int(row["threads"])
                p = int(row["process"])
                b = int(row["batch"])
                rep = int(row["rep"])
                pos = int(row["position"])
                m = row["method"].strip()
                us = float(row["us"])
            except ValueError as exc:
                print(f"ERROR: Non-numeric field at row #{total_rows}: {exc} ({row})", file=sys.stderr)
                sys.exit(1)
            if not gpu or t < 2 or not math.isfinite(us) or us <= 0.0:
                print(f"ERROR: Invalid row #{total_rows} (requires non-empty gpu, threads>=2, finite us>0): {row}", file=sys.stderr)
                sys.exit(1)
            gpus.add(gpu)
            threads_set.add(t)
            groups[(p, b, rep)].append((m, pos))
            by_batch_trial[b][(p, rep)][m] = us

    if len(gpus) != 1 or len(threads_set) != 1:
        print(f"ERROR: Mixed GPU ({gpus}) or threads ({threads_set}) in {args.csv_path}", file=sys.stderr)
        sys.exit(1)

    t_val = next(iter(threads_set))
    if t_val < 2:
        print(f"ERROR: threads must be >= 2 (got {t_val}) to distinguish multi-threaded EVP from EVP1", file=sys.stderr)
        sys.exit(1)

    mt_label = f"EVP{t_val}"
    expected_methods = sorted(["EVP1", mt_label, "GPU"])
    expected_rows = args.expected_procs * len(EXPECTED_SIZES) * args.expected_reps * 3
    if total_rows != expected_rows:
        print(f"ERROR: Row count mismatch: got {total_rows}, expected {expected_rows}", file=sys.stderr)
        sys.exit(1)

    for p in range(1, args.expected_procs + 1):
        for b in EXPECTED_SIZES:
            for rep in range(args.expected_reps):
                items = groups.get((p, b, rep), [])
                if sorted(m for m, _ in items) != expected_methods or sorted(pos for _, pos in items) != [0, 1, 2]:
                    print(f"ERROR: Incomplete randomized block at proc={p}, batch={b}, rep={rep}: {items}", file=sys.stderr)
                    sys.exit(1)

    print(f"PASS: Verified {total_rows} measurements ({len(groups)} complete randomized paired trials) on {next(iter(gpus))} (EVP1 vs {mt_label} vs GPU)")
    print(f"{'Batch':>7} | {'GPU med/p95 (us)':>18} | {mt_label + ' med/p95 (us)':>19} | {'GPU wins':>8} | {'Med paired vs ' + mt_label:>18} | {'Med paired vs EVP1':>18}")
    print("-" * 104)

    peak_b, peak_r = None, -1.0
    cross_bracket = None
    prev_b, prev_gpu_ge = None, None
    for b in EXPECTED_SIZES:
        trials = by_batch_trial[b]
        gpu_v = [d["GPU"] for d in trials.values()]
        mt_v  = [d[mt_label] for d in trials.values()]
        r_mt  = [d[mt_label] / d["GPU"] for d in trials.values()]
        r_1t  = [d["EVP1"] / d["GPU"] for d in trials.values()]
        wins  = sum(1 for d in trials.values() if d["GPU"] < d[mt_label])
        med_g, p95_g = statistics.median(gpu_v), nearest_rank_p95(gpu_v)
        med_m, p95_m = statistics.median(mt_v), nearest_rank_p95(mt_v)
        med_r_mt = statistics.median(r_mt)
        med_r_1t = statistics.median(r_1t)
        if med_r_mt > peak_r:
            peak_r, peak_b = med_r_mt, b
        cur_gpu_ge = med_g >= med_m
        if prev_gpu_ge is True and not cur_gpu_ge and cross_bracket is None:
            cross_bracket = (prev_b, b)
        prev_b, prev_gpu_ge = b, cur_gpu_ge
        print(f"{b:>7d} | {med_g:>8.1f} / {p95_g:>7.1f} | {med_m:>9.1f} / {p95_m:>7.1f} | {wins:>2d}/{len(trials):<5d} | {med_r_mt:>17.2f}x | {med_r_1t:>17.2f}x")

    print(f"\nFirst median crossover bracket vs {mt_label}: {cross_bracket}")
    print(f"Largest observed median paired speedup vs {mt_label}: {peak_r:.2f}x at N={peak_b}")


if __name__ == "__main__":
    main()
