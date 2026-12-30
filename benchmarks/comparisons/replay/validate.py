#!/usr/bin/env python3
"""Validate and aggregate measured trials. Run from a directory containing raw/."""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import median
import argparse
import csv,json,math
if not __debug__: raise RuntimeError("Run without -O")
root=Path("raw")
model = 'NVIDIA GeForce RTX 5060 Ti'
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
def exact(values,want):
    assert sorted(values)==sorted(want),(values,want)
def good(x):
    x=float(x)
    assert math.isfinite(x) and x>0
    return x
def p95(v):return sorted(v)[math.ceil(.95*len(v))-1]
result=[]
def put(op,scope,assist,bind,n,b,vs,a,c,k,*,gpu_trials=False):
    assert len(a)==len(c)==k,(op,n,b,len(a),len(c))
    a=list(map(good,a)); c=list(map(good,c))
    t=median(a);s=median(c)
    f=n*b*8/1e6 if b else n*1000
    # GPU drivers emit the three trials in process order, 12 rounds per process.
    low = high = ''
    if gpu_trials:
        assert k == 36
        ratios = [median(c[j:j+12]) / median(a[j:j+12]) for j in (0, 12, 24)]
        low, high = min(ratios), max(ratios)
    result.append(dict(algorithm=op,scope=scope,host_assist=assist,binding=bind,batch=n,bytes_per_item=b or '',baseline=vs,
        samples=k,unit='Gb/s' if b else 'verify/s',opensmx_ms=t,baseline_ms=s,opensmx_p95_ms=p95(a),baseline_p95_ms=p95(c),
        opensmx_rate=f/t,baseline_rate=f/s,speedup=s/t,process_ratio_min=low,process_ratio_max=high))

def digest_trials(stem, token, baseline, marker=None):
    scopes = [('compress64', 1048576, 64), ('full1024', 65536, 1024), ('full1024_copy', 65536, 1024)]
    times = defaultdict(list)
    for i in (1, 2, 3):
        file = root / f'{stem}{i}.csv'
        records = read(file)
        assert len(records) == 36
        if marker:
            log = file.with_suffix('.log').read_text()
            assert marker in log
            if token == 'gmssl_cl':
                assert log.startswith(f'CUDA={model} sm=')
                assert f'OpenCL={model} bus=' in log
            else:
                assert log.startswith(f'{model}, torch ')
        for scope, n, b in scopes:
            rows = [r for r in records if r['scope'] == scope]
            exact([int(r['round']) for r in rows], range(12))
            exact([r['first'] for r in rows], [token, 'opensmx'] * 6)
            for r in rows:
                fields = ('trial', 'count', 'bytes', 'checked_bytes_per_impl', 'verified')
                assert tuple(int(r[k]) for k in fields) == (i, n, b, n * 32, 1)
                times[scope].append((r['opensmx_ms'], r['upstream_ms']))
    for scope, n, b in scopes:
        own, other = zip(*times[scope])
        put('SM3', scope, 'off', 'close', n, b, baseline, own, other, 36, gpu_trials=True)


def symmetric_trials(stem, algorithm, peers, modes, marker, folder='', assist='off'):
    """Require complete output checks and balanced execution orders within every run."""
    for mode, scope in modes.items():
        own = 'opensmx_ctr32' if mode == 'public' else 'opensmx_0bc'
        arms = [own, *peers]
        for mib in (64, 108):
            size = mib << 20
            times = defaultdict(list)
            for i in (1, 2, 3):
                file = root / folder / f'{stem}-{mib}m-{i}.csv'
                log = file.with_suffix('.log').read_text()
                assert marker in log, file
                if stem == 'gmssl-cl':
                    assert f'CUDA={model} sm=' in log
                    assert f'OpenCL={model} type=GPU' in log
                    assert f'trial={i} MiB={mib} warmups=4 runs=12' in log
                elif stem == 'sm4':
                    assert log.startswith(f'SM4-CTR32 {model}, sm=')
                    assert f', {mib} MiB, 4 warmups and 12 measured rounds' in log
                elif stem == 'cai':
                    assert log.startswith(f'SM4-CTR32 {model} {mib} MiB trial={i},')
                else:
                    assert log.startswith(f'SM4-ECB, {model} sm=')
                    assert f'trial={i} MiB={mib} warmups=4 runs=12' in log
                raw = read(file)
                assert set(r['mode'] for r in raw) == set(modes)
                rows = [r for r in raw if r['mode'] == mode]
                assert len(rows) == len(arms) * 16
                orders = Counter()
                for j in range(-4, 12):
                    group = [r for r in rows if int(r['round']) == j]
                    exact([r['impl'] for r in group], arms)
                    assert [int(r['position']) for r in group] == list(range(len(arms)))
                    if j >= 0:
                        orders[tuple(r['impl'] for r in group)] += 1
                    for r in group:
                        assert int(r['verified_bytes']) == int(r['payload_bytes']) == size
                        assert r['phase'] == ('measured' if j >= 0 else 'warmup')
                        assert abs(good(r['gbps']) - 8*size/1e6/good(r['ms'])) < .001
                        if j >= 0:
                            times[r['impl']].append(r['ms'])
                assert len(orders) == math.factorial(len(arms))
                assert set(orders.values()) == {12 // len(orders)}
            for peer in peers:
                baseline = 'GmSSL-CL' if peer == 'GmSSL_CL' else peer
                put(algorithm, scope, assist, 'free', 1, size, baseline, times[own], times[peer], 36,
                    gpu_trials=True)


def write_summary():
    with open('summary.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=result[0],lineterminator='\n')
        w.writeheader()
        for row in result:w.writerow({k:(f'{v:.9f}' if isinstance(v,float) else v) for k,v in row.items()})
    print('PASS',len(result),'comparisons')


def extra_gpu_trials(scopes=('TRITON', 'SM3_CL', 'SM4_CL')):
    if 'TRITON' in scopes:
        digest_trials('triton', 'triton', 'triton', 'SM3 Triton PASS')
    if 'SM3_CL' in scopes:
        digest_trials('gmssl_sm3_cl', 'gmssl_cl', 'GmSSL-CL', 'GmSSL OpenCL SM3 PASS')
    if 'SM4_CL' in scopes:
        symmetric_trials('gmssl-cl', 'SM4-CTR32', ['GmSSL_CL'], {'resident': 'resident', 'copy': 'copy'},
                     'SM4-CTR32 OpenCL PASS: every byte checked against OpenSSL.')
    ecb_pass = 'SM4-ECB PASS: every byte checked against OpenSSL.'
    symmetric_trials('ecb', 'SM4-ECB', ['BESTICSP', 'sunm1996'], {'resident':'resident'}, ecb_pass)
    symmetric_trials('waderwu', 'SM4-ECB', ['waderwu'], {'resident':'resident'}, ecb_pass)
    symmetric_trials('cai', 'SM4-CTR32', ['caixianzhang'], {'resident':'resident_be'},
                     'SM4-CTR32 BE adapter PASS: every byte checked against OpenSSL.')


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--extra-gpu-only', action='store_true', help='Check only the six additional GPU drivers')
parser.add_argument('--fleet', type=Path, help='Folder collected by fleet/measure.sh')
args = parser.parse_args()
if args.fleet:
    root = args.fleet / 'raw'
    info, = read(args.fleet / 'device.csv')
    model = info['name']
    assert model.startswith('NVIDIA ') and len(model) >= 10
    scopes = (args.fleet / 'scopes.txt').read_text().splitlines()
    assert scopes in (['CUDA'], ['CUDA', 'SM3_CL'], ['CUDA', 'SM4_CL'], ['CUDA', 'SM3_CL', 'SM4_CL'])
    for i in range(1, 4):
        assert (root / f'sm3-pair{i}.log').read_text().startswith(model + ', ')
elif args.extra_gpu_only:
    extra_gpu_trials()
    write_summary()
    raise SystemExit(0)

digest_trials('sm3-pair', 'firefrogliu', 'firefrogliu')
ctr_pass = 'All selected SM4-CTR scopes fully verified.'
symmetric_trials('sm4', 'SM4-CTR32', ['sydnash'], {'resident':'resident', 'public':'public'}, ctr_pass)
symmetric_trials('sm4', 'SM4-CTR32', ['sydnash'], {'public':'public'}, ctr_pass, 'assisted', 'on')
if args.fleet:
    extra_gpu_trials(scopes)
    assert len(result) == 17 + 3*('SM3_CL' in scopes) + 4*('SM4_CL' in scopes)
    write_summary()
    raise SystemExit(0)

# The original replay can be run alone. An extension run must include all six drivers.
if any(path.name.startswith(('ecb-', 'waderwu-', 'cai-', 'triton', 'gmssl')) for path in root.iterdir()):
    extra_gpu_trials()


def gcm(name, stem, timing):
    for n, b, t in [(1, 2**20, 1), (16384, 1024, 20)]:
        a, c = [], []
        for i in range(1, 4):
            f = root / f'{stem}{i}.csv'
            assert 'SM4-GCM PASS' in f.with_suffix('.log').read_text()
            records = read(f)
            assert len(records) == 20
            rs = [r for r in records if int(r['batch']) == n]
            exact([int(r['round']) for r in rs], range(10))
            exact([r['first'] for r in rs], ['OpenSMX', name]*5)
            for r in rs:
                fields = ('trial','payload_per_msg','threads','checked_bytes','checked_tag_bytes')
                assert tuple(int(r[k]) for k in fields) == (i, b, t, b*n, n*16)
                a.append(r['opensmx_ms'])
                c.append(r[timing])
        put('SM4-GCM', 'public', 'off', 'free', n, b, f'{name}_{t}t', a, c, 30)


gcm('GmSSL', 'gcm', 'gmssl_ms')
if any(root.glob('gmsm[1-3].*')):
    gcm('gmsm', 'gmsm', 'gmsm_ms')

D=defaultdict(lambda:defaultdict(dict))
for f in root.glob('sm2-*.csv'):
    assert 'ALL CHECKS PASSED' in f.with_suffix('.log').read_text()
    for r in read(f):
        n=int(r['batch']); k=int(r['pair']);x=D[n][r['implementation']]
        assert k not in x and n==int(r['verified_count'])==int(r['untimed_tamper_rejections'])*2
        x[k]=good(r['wall_ms'])
exact(D,[2,4,8,16,32,64,128,256,1024,4096,8192,65536])
for n in sorted(D):
    exact(D[n],['OpenSMX','OpenSSL_20t']+(['OpenSSL_1t'] if n<8192 else []))
    for v in D[n].values():exact(v,range(1,11))
    for base in sorted(D[n]):
        if base!='OpenSMX':put('SM2','digest_verify','off','free',n,0,base,D[n]['OpenSMX'].values(),D[n][base].values(),10)
D=defaultdict(dict)
for line in (root/'sm9.jsonl').read_text().splitlines():
    r=json.loads(line)
    n=r['batch_size'];p=r['mpk_pattern'];t=r['omp_threads']
    assert r['verified'] and r['tamper_checked'] and r['checked_items_per_run']==n and not r['host_assist']
    assert r['id_bytes']==12 and r['message_bytes']==64 and r['unique_ids']==r['unique_msgs']==n
    assert t not in D[n,p] and r['runs']==len(r['raw_ms']) and r['implementation'].startswith('OpenSMX' if not t else 'GmSSL')
    assert abs(median(r['raw_ms'])-r['median_ms'])<1e-5
    D[n,p][t]=r['raw_ms']
exact(D,[(1,'fixed'),(1,'alternating'),(64,'fixed'),(1024,'fixed')])
for (n,p),x in D.items():
    exact(x,[0,1] if n==1 else [0,1,20])
    for t in sorted(x):
        if t:put('SM9-IBS',p,'off','free',n,0,f'GmSSL_{t}t',x[0],x[t],21 if n==1 else 10)
for folder,assist,bind in [('unbound-gpu','off','free'),('unbound-hybrid','on','free'),('','off','close'),('assisted','on','close')]:
    f=root/folder
    assert (f/'crossover_check.txt').read_text().startswith('PASS: Verified 1287')
    rows=[]
    for i in range(1,4):
        part=read(f/f'crossover{i}.csv')
        assert len(part)==429 and all(int(r['process'])==i for r in part)
        rows.extend(part)
    trials=defaultdict(dict);D=defaultdict(lambda:defaultdict(list))
    for r in rows:
        n=int(r['batch']);idx=(n,int(r['process']),int(r['rep']))
        assert int(r['threads'])==20 and '5060 Ti' in r['gpu'] and int(r['position']) not in trials[idx]
        trials[idx][int(r['position'])]=r['method']
        D[n][r['method']].append(good(r['us'])/1000)
    exact(D,[1]+[2**i for i in range(5,17)])
    for n in sorted(D):
        for i in (1,2,3):
            for j in range(11):
                x=trials[n,i,j]
                exact(x,[0,1,2]);exact(x.values(),['GPU','EVP1','EVP20'])
        for t in [1,20]:
            put('SM3','public',assist,bind,n,1024,f'OpenSSL_{t}t',D[n]['GPU'],D[n][f'EVP{t}'],33)
write_summary()
