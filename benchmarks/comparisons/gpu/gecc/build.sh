#!/usr/bin/env bash
set -euo pipefail
root=$(realpath "$1")
build=$(realpath "$2")
script=$(cd "$(dirname "$0")" && pwd)
sha=322c1c143d6a886747308f5b4d88603d6e30a48a
if [[ ! -f gecc.tar.gz ]]; then
    curl -qfsSL --max-time 60 --proto '=https' --proto-redir '=https' --output gecc.tar.gz "https://codeload.github.com/CGCL-codes/gECC/tar.gz/$sha"
fi
echo "06cac47562e6cd84ddc063a072e9e7f1df1f361ddbe96bf0459682242d866b7a  gecc.tar.gz" | sha256sum --check -
mkdir -p gecc
tar -xzf gecc.tar.gz --strip-components=1 --no-same-owner -C gecc
python3 gecc/scripts/constants_generator.py --out generated
nvcc -std=c++17 -arch=sm_120 -O3 -DOVERFLOW -DSPPARK_32 -DGECC_QAPW_OPT_COLUMN_MAJORED_INPUTS -DPERSISTENT_L2_CACHE \
  -Igecc/include -Igenerated -I"$root/include" "$script/gecc_check.cu" \
  "$build"/libopensmx_{sm2,sm3,core}.a -Xcompiler=-pthread -ldl -o gecc_check
