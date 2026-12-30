#!/usr/bin/env python3
"""Pin caixianzhang's encryption-only source and normalize just the CTR32 word."""
from pathlib import Path
import hashlib
import subprocess
import sys

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
revision = 'b271885bcc42de2a965f8384025465828a9bc61a'
root = f'https://raw.githubusercontent.com/caixianzhang/SM4-GCM/{revision}/%E4%BB%85%E5%8A%A0%E5%AF%86/'
for name, checksum in [
    ('sm4cuda.cu', '5a44b5bfebb78311e3a7cd68b327fdffc41102a2a364556b7bc307eda5f93924'),
    ('sm4cuda.cuh', 'd7cbec4e712532d4ad74cbcdce92f75dce453849939847125babf19ba7754697')
]:
    path = out / name
    raw = path.read_bytes() if path.exists() else subprocess.check_output(
        ['curl', '-qfsSL', '--retry', '2', '--proto', '=https', '--proto-redir', '=https', root + name])
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise SystemExit('Source checksum mismatch: ' + name)
    path.write_bytes(raw)

# Discard the upstream driver and unrelated authentication kernels.
source = (out / 'sm4cuda.cu').read_bytes().decode('gb18030').splitlines()
lines = source[:339] + source[703:845]
assert lines[-1] == '}' and 'void kernal_enc' in lines[339]
target = '*(uint32_t *)(tidCTR + 12) = '
if sum(target in line and not line.lstrip().startswith('//') for line in lines) != 1:
    raise ValueError('Unexpected counter layout')
for i, line in enumerate(lines):
    if line.strip().startswith(target):
        value = line.strip()[len(target):].removesuffix(';')
        # Original stores a native little-endian word. Match EVP CTR's big-endian bytes.
        lines[i] = target + '__byte_perm(' + value + ', 0, 0x0123);'
(out / 'ctr_be.cuh').write_text('\n'.join(lines) + '\n')
