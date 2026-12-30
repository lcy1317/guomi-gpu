#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "${1:?supply OpenSMX source, build and output directories}")
build=$(realpath "${2:?OpenSMX build directory}")
out=${3:?output directory}
grep -qx 'GUOMI_ENABLE_HOST_ASSIST:BOOL=OFF' "$build/CMakeCache.txt"
python3 "$src/prepare.py" "$out"
"${CUDA_HOME:-/usr/local/cuda-13.2}/bin/nvcc" -arch=sm_120 -O3 -std=c++17 \
    -DGUOMI_ENABLE_SM4 -DGUOMI_ENABLE_CUDA -I"$repo/include" -I"$repo/src" -I"$out" \
    "$src/ecb_pair.cu" "$build/libopensmx_sm4.a" "$build/libopensmx_core.a" \
    -L/usr/lib/x86_64-linux-gnu -lcrypto -Xcompiler=-pthread -o "$out/ecb_pair"
