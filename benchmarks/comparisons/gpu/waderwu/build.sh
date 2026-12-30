#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "${1:?supply OpenSMX source, build and output directories}")
build=$(realpath "${2:?OpenSMX build directory}")
out=${3:?output directory}
grep -qx 'GUOMI_ENABLE_HOST_ASSIST:BOOL=OFF' "$build/CMakeCache.txt"
mkdir -p "$out"
cd "$out"
rev=0b78526ea42913a95ce4152ed6a59d01fd875f9d
for file in GPU_SM4.cu GPU_SM4.h; do
    if [[ ! -f $file ]]; then
        curl -qfsSL --retry 2 --proto '=https' --proto-redir '=https' \
            "https://raw.githubusercontent.com/waderwu/guomi/$rev/final/sm4/$file" -o "$file"
    fi
done
sha256sum --check - <<'SHA'
b69b6e752d5c8585067cedb4f94ebfd73ac4afd6d488299523f298aa272ea90c  GPU_SM4.cu
23e318466d56b3c9cfa4a68ec6b103803eb0f3b203a57236ee3a672bb56d58c3  GPU_SM4.h
SHA
"${CUDA_HOME:-/usr/local/cuda-13.2}/bin/nvcc" -arch=sm_120 -O3 -std=c++17 \
    -DGUOMI_ENABLE_SM4 -DGUOMI_ENABLE_CUDA -I"$repo/include" -I"$repo/src" -I"$PWD" \
    "$src/waderwu_pair.cu" "$build/libopensmx_sm4.a" "$build/libopensmx_core.a" \
    -L/usr/lib/x86_64-linux-gnu -lcrypto -Xcompiler=-pthread -o waderwu_pair
