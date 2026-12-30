"""Portable same-device comparison of two SM3 kernels. Run one process per trial."""
import csv
import ctypes as ct
from pathlib import Path
import sys
import time

import numpy as np
import torch
import triton
from triton_crypto.primitives import sm3

ROOT = Path(__file__).resolve().parent
if Path(sm3.__file__).resolve() != ROOT / 'triton_crypto/primitives/sm3.py':
    raise ImportError('expected the pinned local triton_crypto implementation')

bridge = ct.CDLL(str(ROOT / 'triton_bridge.so'))
signature = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int]
bridge.opensmx_hash.argtypes, bridge.opensmx_hash.restype = signature, ct.c_int
bridge.reference.argtypes, bridge.reference.restype = signature, None

def run(scope, trial, sms, writer):
    raw = scope == 'compress64'
    with_copy = scope == 'full1024_copy'
    width = 64 if raw else 1024
    count = (64 << 20) // width
    msg = torch.empty((count, width), dtype=torch.uint8)
    host = torch.empty((count, 32), dtype=torch.uint8)
    oracle = torch.empty_like(host)
    bridge.reference(msg.data_ptr(), oracle.data_ptr(), count, width, trial)
    dev = torch.device('cuda:0')
    data = msg.to(dev)
    output = torch.empty_like(host, device=dev)

    # First use the upstream public API and require agreement with OpenSSL.
    # Its JIT compilation, allocations and dispatch warmup are not timed.
    upstream = sm3.sm3_hash_torch(data, device=dev, pre_padded=raw)
    if not np.array_equal(upstream.cpu().numpy(), oracle.numpy()):
        raise RuntimeError('Triton public API failed against OpenSSL')
    del upstream

    # Match the original BLOCK / num_warps and size-dependent padding
    # operations. Both runners reuse the same device input and output.
    # Only the 8-byte length constant, not the padded data, is prepared once.
    block = 128
    nblocks = 1 if raw else (width + 9 + 63) // 64
    padded = data if raw else torch.empty((count, nblocks * 64), dtype=torch.uint8, device=dev)
    length = torch.tensor(list((width * 8).to_bytes(8, 'big')), dtype=torch.uint8, device=dev)
    words = padded.view(torch.int32)
    digest = output.view(torch.int32)
    table = sm3._t_tensor(dev)
    grid = (triton.cdiv(count, block),)
    input_addr, output_addr = data.data_ptr(), output.data_ptr()

    def tck():
        if not raw:
            padded.zero_()
            padded[:, :width] = data
            padded[:, width] = 0x80
            padded[:, -8:] = length
        sm3._sm3_kernel[grid](table, words, digest, count, nblocks, NW=nblocks*16,
                             BLOCK=block, num_warps=4)

    def opensmx():
        status = bridge.opensmx_hash(input_addr, output_addr, count, width, sms)
        if status:
            raise RuntimeError(f'CUDA status {status}')

    arms = (opensmx, tck)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for rep in range(-4, 12):
        elapsed = [0.0, 0.0]
        first = (rep + 4 + trial) & 1
        for slot in range(2):
            side = first ^ slot
            output.fill_((rep + 10) * 3 + slot)
            torch.cuda.synchronize()
            if with_copy:
                t0 = time.perf_counter_ns()
                data.copy_(msg)
            else:
                start.record()
            arms[side]()
            if with_copy:
                host.copy_(output)
                elapsed[side] = (time.perf_counter_ns() - t0) / 1e6
            else:
                end.record()
                end.synchronize()
                elapsed[side] = start.elapsed_time(end)
                host.copy_(output)
            if not np.array_equal(host.numpy(), oracle.numpy()) or not elapsed[side] > 0:
                raise RuntimeError(f'check failed {scope} trial={trial} rep={rep} side={side}')
        if rep >= 0:
            writer.writerow([trial, scope, count, width, rep, ('opensmx', 'triton')[first],
                             *[f'{v:.9f}' for v in elapsed], count * 32, 1])
    print(f'{scope} PASS', file=sys.stderr, flush=True)

if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('1', '2', '3'):
        sys.exit('usage: python triton_pair.py TRIAL (1, 2 or 3)')
    trial = int(sys.argv[1])
    torch.cuda.set_device(0)
    if torch.cuda.current_stream().cuda_stream != 0:
        raise RuntimeError('expected the default CUDA stream')
    prop = torch.cuda.get_device_properties(0)
    print(f'{prop.name}, torch {torch.__version__}, triton {triton.__version__}, numpy {np.__version__}',
          file=sys.stderr, flush=True)
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow('trial scope count bytes round first opensmx_ms upstream_ms checked_bytes_per_impl verified'.split())
    scopes = ['full1024', 'full1024_copy']
    scopes.insert(0 if trial & 1 else 2, 'compress64')
    for scope in scopes:
        run(scope, trial, prop.multi_processor_count, w)
    print('SM3 Triton PASS', file=sys.stderr, flush=True)
