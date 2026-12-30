#!/usr/bin/env python3
"""Recover the v15 bench_all records, or verify the exported CSV offline."""
import argparse
import csv
import io
import json
import math
import re
import statistics
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / 'results'
CSV = HERE / 'v15_fleet.csv'
LOCAL = 'NVIDIA GeForce RTX 5060 Ti'
EXTRAS = {'SM4-CTR (T4-ILP2)', 'SM4-ECB (T4-ILP2)'}
# Explicit projection keeps non-benchmark lines and process information out of the archive.
META = 'short_name source_env power_limit_w sm_arch cuda_runtime cuda_driver matrix_match unit throughput'.split()
FIELDS = (
    'version gpu cc sm_count vram_mib tier family operation kernel_path batch_size n_unique '
    'n_checked n_attempted n_roundtrip_checked payload_bytes table_mb precomp_ms '
    'includes_h2d_d2h includes_csprng verify_method tamper_checked verified runs checked_runs '
    'mean_ms median_ms p95_ms min_ms max_ms cv_pct throughput_ops throughput_gbps raw_ms'
).split()
TEXT = set('version gpu cc tier family operation kernel_path verify_method'.split())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_records(path):
    with path.open(encoding='utf-8', errors='replace') as f:
        records = [json.loads(line) for line in f if line.startswith('{') and '"verified"' in line]
    require(len(records) == 36 and len({r['gpu'] for r in records}) == 1, 'Expected one full 36-row run')
    return [{key: r[key] for key in FIELDS} for r in records]


def read_export():
    with CSV.open(newline='') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == META + FIELDS, 'Unexpected CSV header')
        return [{k: row[k] if k in TEXT else json.loads(row[k]) for k in FIELDS} for row in reader]


def check_values(r, ref):
    op = ref['operation']
    for key in FIELDS:
        require(type(r[key]) is type(ref[key]), f'{op}: unexpected field type for {key}')
    for key in ('tier', 'family', 'includes_h2d_d2h', 'includes_csprng', 'verify_method', 'tamper_checked'):
        require(r[key] == ref[key], f'{op}: unexpected {key}')
    require(r['version'] == 'v15.0' and r['verified'] and r['checked_runs'] == 1, f'{op}: verification')
    require(r['kernel_path'] in {ref['kernel_path'], 'G1-w22', 'G2-w22', 'GT25'}
            or (op == 'SM3 Multi-Block' and re.fullmatch(r'SoA-1KiB-\d{3}MiB', r['kernel_path'])),
            f'{op}: unexpected kernel label')
    n = r['batch_size']
    require(0 < r['n_checked'] <= r['n_attempted'] <= n and 0 < r['n_unique'] <= n
            and 0 <= r['n_roundtrip_checked'] <= n, f'{op}: invalid check counts')
    require(r['payload_bytes'] * ref['batch_size'] == ref['payload_bytes'] * n,
            f'{op}: unexpected payload per item')
    require(all(math.isfinite(r[k]) and r[k] >= 0 for k in ('vram_mib', 'precomp_ms', 'table_mb')),
            f'{op}: invalid resource metrics')
    samples = r['raw_ms']
    require(r['runs'] == len(samples) == 10 and all(math.isfinite(t) and t > 0 for t in samples),
            f'{op}: invalid raw samples')
    mean = statistics.mean(samples)
    # JSONL records times to six decimals and sample CV to four. The 10th order
    # statistic is the nearest-rank p95 for a ten-round measurement.
    for field, value in [('mean_ms', mean), ('median_ms', statistics.median(samples)),
                         ('p95_ms', max(samples)), ('min_ms', min(samples)), ('max_ms', max(samples))]:
        require(abs(r[field] - value) <= 1.01e-6, f'{op}: {field} differs from samples')
    require(abs(r['cv_pct'] - 100 * statistics.stdev(samples) / mean) <= 1e-4, f'{op}: sample CV')
    for field, expected in [('throughput_ops', n * 1000 / mean),
                            ('throughput_gbps', r['payload_bytes'] * 8e-6 / mean)]:
        require(math.isclose(r[field], expected, rel_tol=1e-7, abs_tol=5.1e-4), f'{op}: {field}')


def matches(value, printed):
    # Compare to half the final printed decimal place, including rounding ties.
    q = Decimal(printed)
    return abs(Decimal(str(value)) - q) <= Decimal('0.5').scaleb(q.as_tuple().exponent)


def render(rows, local):
    with (RESULTS / 'guomi_v12_gpu_matrix.csv').open(newline='') as f:
        matrix = list(csv.DictReader(f))
    listed = {(r['gpu_name'], r['operation']): r for r in matrix}
    cards = {r['gpu_name']: r for r in matrix}
    require(len(cards) == 12 and len(listed) == len(matrix) == 408, 'Unexpected historical matrix')
    ref = {r['operation']: r for r in local}
    by_key = {(r['gpu'], r['operation']): r for r in rows}
    target = {(gpu, op) for gpu in cards for op in ref}
    require(len(by_key) == len(rows) == 432 and set(by_key) == target, 'Missing or duplicate GPU/workload')
    require(target - set(listed) == {(g, op) for g in cards for op in EXTRAS}, 'Unexpected matrix coverage')
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(META + FIELDS)
    for gpu, card in cards.items():
        cap = re.search(r'\((\d+)W cap\)', card['vast_meta'])
        for op, reference in ref.items():
            r = by_key[gpu, op]
            check_values(r, reference)
            if gpu == LOCAL:
                require(r == reference, f'{op}: local reference differs')
            require(r['cc'] == card['compute_cap'] and r['sm_count'] == int(card['sm_count']),
                    f'{gpu}: device metadata')
            unit, rate = ('Gbps', r['throughput_gbps']) if r['payload_bytes'] else ('op/s', r['throughput_ops'])
            old = listed.get((gpu, op))
            if old:
                require(old['guomi_version'] == r['version'] and old['unit'] == unit
                        and old['algorithm_family'] == r['family'], f'{gpu} {op}: matrix identity')
                for key, value in [('v12_throughput', rate), ('v12_mean_ms', r['mean_ms']),
                                   ('v12_cv_pct', r['cv_pct'])]:
                    require(matches(value, old[key]), f'{gpu} {op}: mismatch in {key}')
            writer.writerow([card['short_name'], card['source_env'], cap.group(1) if cap else '',
                             card['sm_arch'], card['cuda_runtime'], card['cuda_driver'],
                             'true' if old else 'false', unit, rate] +
                            [r[k] if k in TEXT else json.dumps(r[k], allow_nan=False, separators=(',', ':'))
                             for k in FIELDS])
    return out.getvalue().encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, help='Directory containing the eleven archived v15 fleet logs')
    parser.add_argument('--check', action='store_true', help='Check the archive without writing')
    args = parser.parse_args()
    local = read_records(RESULTS / 'v15_0_bench_all_5060ti.jsonl')
    if args.logs:
        logs = sorted(args.logs.glob('*.log'))
        require(len(logs) == 11, 'Expected exactly eleven fleet logs')
        rows = local + [r for log in logs for r in read_records(log)]
    elif args.check:
        rows = read_export()
    else:
        parser.error('Use --check for offline validation or --logs DIRECTORY to regenerate')
    data = render(rows, local)
    if args.check:
        require(CSV.read_bytes() == data, 'Archived CSV does not match the checked data')
    else:
        CSV.write_bytes(data)
    print('PASS 12 GPUs, 432 records, 4320 timings, 408 matrix matches and 24 additional SM4 rows')


if __name__ == '__main__':
    main()
