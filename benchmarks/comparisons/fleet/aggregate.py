"""Validate per-board archives. Compare paired samples on one board only."""
import csv
from io import TextIOWrapper
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
CONFIG = [
    ('3080', 'RTX 3080', 'Vast.ai'),
    ('4060ti', 'RTX 4060 Ti', 'bare-metal'),
    ('4070s', 'RTX 4070 SUPER', 'bare-metal'),
    ('4080s', 'RTX 4080 SUPER', 'Vast.ai'),
    ('4090', 'RTX 4090', 'bare-metal'),
    ('5060', 'RTX 5060', 'bare-metal'),
    ('5060ti', 'RTX 5060 Ti', 'bare-metal'),
    ('5070', 'RTX 5070', 'Vast.ai'),
    ('5070ti', 'RTX 5070 Ti', 'bare-metal'),
    ('5080', 'RTX 5080', 'bare-metal'),
    ('5090', 'RTX 5090', 'Vast.ai'),
    ('b200', 'B200', 'Vast.ai'),
]
MODEL = {gpu: 'NVIDIA ' + ('' if gpu == 'B200' else 'GeForce ') + gpu for _, gpu, _ in CONFIG}
RECHECKS = [
    ('4070s-unlocked', 'RTX 4070 SUPER', 'bare-metal'),
    ('4080s-recheck', 'RTX 4080 SUPER', 'Vast.ai'),
]


def unpack(archive, target):
    """Accept only small text data files. No tar links, paths outside target or binaries."""
    seen = set()
    with tarfile.open(archive, 'r:gz') as tar:
        for item in tar:
            if item.isdir():
                continue
            path = Path(item.name)
            if (not item.isfile() or path.is_absolute() or '..' in path.parts or
                    path in seen or len(seen) >= 160 or not 0 <= item.size < 131072 or
                    (path.name != 'SHA256SUMS' and path.suffix not in {'.txt', '.log', '.csv'})):
                raise ValueError(f'Invalid sample entry in {archive.name}')
            seen.add(path)
            file = target / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(tar.extractfile(item).read())


def table(path):
    with path.open() as file:
        return list(csv.DictReader(file, skipinitialspace=True))


def board_data(slug, gpu):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        unpack(HERE / 'samples' / f'{slug}.tar.gz', root)
        info, = table(root / 'device.csv')
        if info['name'] != MODEL[gpu]:
            raise ValueError(f'Wrong board for {slug}')
        system = (root / 'system.txt').read_text()
        if (root / 'supplement').exists():
            for name in ('device.csv', 'SHA256SUMS'):
                if (root / 'supplement' / name).read_bytes() != (root / name).read_bytes():
                    raise ValueError(f'Mismatched OpenCL supplement for {gpu}')
        telem = table(root / 'telemetry.csv')
        if (root / 'supplement').exists():
            telem += table(root / 'supplement/telemetry.csv')
        if len(telem) < 2 or not all(r['utc'].endswith('Z') for r in telem):
            raise ValueError(f'Missing telemetry on {gpu}')
        cpu = re.search(r'^Model name:\s*(.+)$', system, re.M)
        cores = re.search(r'^CPUs available=(\d+)', system, re.M)
        def peak(field):
            values = [int(r[field]) for r in telem if r[field].isdigit()]
            return str(max(values)) if values else ''
        subprocess.run([sys.executable, HERE.parent / 'replay/validate.py', '--fleet', root],
                       cwd=root, check=True, stdout=subprocess.PIPE)
        results = table(root / 'summary.csv')
        return dict(driver=info['driver'], power_limit_w=info['power_limit_w'],
                    cuda_build='12.9', cpu=cpu.group(1).strip() if cpu else '',
                    logical_cpus=cores.group(1) if cores else '', pcie_gen_max=peak('pcie_gen'),
                    pcie_width_max=peak('pcie_width'), temp_max_c=peak('temp_c'),
                    memory_clock_max_mhz=peak('mem_mhz'),
                    archive=f'fleet/samples/{slug}.tar.gz'), results


def fleet(local, projects, build, config=CONFIG):
    # Use the 24 workloads shared with the distributed kit. Triton remains
    # on the dedicated 5060 Ti page with all 27 of its local comparisons.
    keys = ('baseline', 'algorithm', 'scope', 'binding', 'host_assist', 'batch', 'bytes_per_item')
    core = [{k: v for k, v in r.items() if not k.startswith('repeat_')}
            for r in local if r['device'] != 'CPU' and r['device'] != 'Triton/CUDA']
    def workload(r):
        return tuple(r[k] for k in keys)
    expected = {workload(row) for row in core}
    if len(expected) != 24:
        raise ValueError('Incomplete control matrix')
    rows = []
    for slug, gpu, env in config:
        if slug == '5060ti':
            meta = dict(driver='595.84', power_limit_w='180.00', cuda_build='13.2',
                        logical_cpus='20', pcie_gen_max='', pcie_width_max='', temp_max_c='',
                        memory_clock_max_mhz='',
                        cpu='Intel(R) Core(TM) Ultra 7 265K', archive='rtx5060ti/raw/')
            entries = core
        else:
            meta, entries = board_data(slug, gpu)
        if len(entries) != len(expected) or {workload(r) for r in entries} != expected:
            raise ValueError(f'Unequal workload coverage for {gpu}')
        for row in entries:
            project, revision, device = projects[row['baseline']]
            if int(row['samples']) != 36 or not math.isfinite(float(row['speedup'])):
                raise ValueError(f'Invalid measurements for {gpu}')
            data = dict(gpu=gpu, environment=env, **meta, project=project,
                        revision=revision, device=device, opensmx_commit=build)
            data.update({k: v for k, v in row.items() if k not in data and k != 'workers'})
            rows.append(data)
    return rows


def fastest(rows):
    # Preserve the timings of the actual pair, even when another trial is faster.
    winners = {}
    for row in rows:
        scope = 'resident' if row['scope'] == 'resident_be' else row['scope']
        key = (row['gpu'], row['environment'], scope, row['algorithm'], row['batch'],
               row['bytes_per_item'], row['host_assist'], row['binding'])
        if key not in winners or float(row['baseline_rate']) > float(winners[key]['baseline_rate']):
            winners[key] = row
    return list(winners.values())


def host_timings(rows):
    """Split the paired CTR32 host timings by process and launch order."""
    output = []
    for row in rows:
        if row['scope'] != 'public' or row['baseline'] != 'sydnash':
            continue
        source = HERE.parent / row['archive']
        size = int(row['bytes_per_item']) // 2**20
        prefix = 'assisted/' if row['host_assist'] == 'on' else ''
        pairs = []
        for trial in (1, 2, 3):
            name = f'{prefix}sm4-{size}m-{trial}.csv'
            if source.is_dir():
                records = table(source / name)
            else:
                with tarfile.open(source) as tar, TextIOWrapper(tar.extractfile('raw/' + name)) as f:
                    records = list(csv.DictReader(f))
            measured = {(int(r['round']), r['impl']): r for r in records
                        if r['mode'] == 'public' and r['phase'] == 'measured'}
            for i in range(12):
                own, peer = measured[i, 'opensmx_ctr32'], measured[i, 'sydnash']
                pairs.append((trial, int(own['position']), float(own['ms']), float(peer['ms'])))

        def summarize(group, samples):
            own = median(item[2] for item in samples)
            peer = median(item[3] for item in samples)
            if group == 'all' and abs(peer / own - float(row['speedup'])) > 1e-8:
                raise ValueError(f'Host times disagree with aggregate for {source}')
            output.append(dict(gpu=row['gpu'], archive=row['archive'], mib=size,
                               host_assist=row['host_assist'], group=group, pairs=len(samples),
                               opensmx_wins=sum(a < b for _, _, a, b in samples),
                               opensmx_ms=f'{own:.9f}', sydnash_ms=f'{peer:.9f}',
                               speedup=f'{peer / own:.9f}'))

        summarize('all', pairs)
        for trial in (1, 2, 3):
            summarize(f'process_{trial}', [item for item in pairs if item[0] == trial])
        for order, label in enumerate(('opensmx_first', 'opensmx_second')):
            summarize(label, [item for item in pairs if item[1] == order])
    return output


def outputs(rows, rechecks, render_csv):
    data = json.dumps(rows, ensure_ascii=True, separators=(',', ':'), allow_nan=False)
    extra = json.dumps(rechecks, ensure_ascii=True, separators=(',', ':'), allow_nan=False)
    return {'fleet.csv': render_csv(rows),
            'fleet-best.csv': render_csv(fastest(rows)),
            'fleet-recheck.csv': render_csv(rechecks),
            'fleet-ctr32.csv': render_csv(host_timings(rows + rechecks)),
            'fleet-data.js': '// Generated by benchmarks/comparisons/export.py\n'
                             'const fleetRechecks = ' + extra + ';\nconst fleetRows = ' + data + ';\n'}
