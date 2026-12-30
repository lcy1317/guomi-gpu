#!/usr/bin/env python3
"""Prepare two pinned ECB device kernels. Keep the upstream files out of the tree."""
import hashlib
from pathlib import Path
import subprocess
import sys

sources = (
    ('BESTICSP', 'SM4-CTR', 'f265433f88926d99e3c55311c4ab9c311d9cc2d2',
     'ae9cf489fd83f4967ec6c763e8d468888b8c87c247df91b0de7c0f1aace55005'),
    ('sunm1996', 'SM4cuda', '1c6f79685ac9a1b082b89582153a80235afda610',
     '471b99a8b9915336a8dead9602af5eba725504bfe4cd260e1cee161b246b70a7'),
)

if len(sys.argv) != 2:
    sys.exit('usage: prepare.py OUT_DIR')
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for owner, repo, commit, sha in sources:
    path = out / (owner + '-kernel.cu')
    if not path.exists():
        url = f'https://raw.githubusercontent.com/{owner}/{repo}/{commit}/kernel.cu'
        raw = subprocess.check_output(['curl', '-qfsSL', '--retry', '2', '--proto', '=https',
                                       '--proto-redir', '=https', url])
    else:
        raw = path.read_bytes()
    # Some mirrors recode GBK comments to UTF-8. Accept the exact pinned bytes only.
    if hashlib.sha256(raw).hexdigest() != sha:
        raw = raw.decode('utf-8').encode('gbk')
    if hashlib.sha256(raw).hexdigest() != sha:
        sys.exit(f'SHA256 mismatch for {owner}')
    path.write_bytes(raw)
    print(owner, commit, sha)
    source = raw.decode('gbk').replace('\r\n', '\n')
    # Keep the device routine and original ECB kernel, omitting the Windows
    # driver and host key schedule. All contenders share the same round keys.
    code = (source[source.index('typedef unsigned char muint8'):source.index('void SM4KeyExt')] +
            source[source.index('__global__  void SM4_encrypt_cuda_ecb'):
                   source.index('__global__  void SM4_encrypt_cuda_ctr')])
    code = code.replace('typedef unsigned long muint32;', 'typedef uint32_t muint32;')
    code = code.replace('__host__ __device__ void SM4Crypt', '__device__ void SM4Crypt')
    code += '\n#undef Rotl\n#undef L1\n#undef L2\n#undef S_box\n'
    (out / (owner + '.cuh')).write_text(code, encoding='utf-8')
