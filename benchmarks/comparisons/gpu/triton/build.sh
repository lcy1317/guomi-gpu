#!/usr/bin/env bash
# Build into a fresh per-run directory. Requires the CUDA 13.2 toolkit.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "${1:?OpenSMX root required}")
build=$(realpath "${2:?OpenSMX Host Assist OFF build directory required}")
target=${3:?new benchmark output directory required}
rev=958272eef7084aca21523e70ff2d73a2a87caaa4
grep -qx 'GUOMI_ENABLE_HOST_ASSIST:BOOL=OFF' "$build/CMakeCache.txt"
if [[ -n "${TRITON_SM3_CACHE:-}" ]]; then
    TRITON_SM3_CACHE=$(realpath "$TRITON_SM3_CACHE")
fi
mkdir -- "$target"
cd "$target"
if [[ -z "${TRITON_SM3_CACHE:-}" ]]; then
    retry() {
        for n in 1 2 3; do
            if "$@"; then return 0; fi
            sleep "$n"
        done
        "$@"
    }
    git init -q upstream
    git -C upstream remote add origin https://github.com/lwzhenglittle/triton-crypto-kernels.git
    retry git -C upstream fetch --quiet --filter=blob:none --depth 1 origin "$rev"
    retry git -C upstream checkout "$rev" -- triton_crypto/{devices.py,_inputs.py,primitives/sm3.py}
    TRITON_SM3_CACHE="$PWD/upstream"
fi
# Use only the pinned SM3 files and their two helpers as a namespace package.
mkdir -p triton_crypto/primitives
cp "$TRITON_SM3_CACHE"/triton_crypto/{devices.py,_inputs.py} triton_crypto/
cp "$TRITON_SM3_CACHE"/triton_crypto/primitives/sm3.py triton_crypto/primitives/
sha256sum --check - <<'SHA'
37fefe13504a9ca26f76d79c15aa642436266cd83be972af6b4d7bf632b7227d  triton_crypto/_inputs.py
81839c56166ff5c23387e2eec1a4dddaea878b8573808f9d25f2ca6197531162  triton_crypto/devices.py
3d33e977ca70f9f9476429b1928d3157a97224ac9289f2670ffbb39061ad7c94  triton_crypto/primitives/sm3.py
SHA
cp "$src/triton_pair.py" .
"${CUDA_HOME:-/usr/local/cuda-13.2}/bin/nvcc" -O3 -arch=sm_120 -std=c++17 -shared \
    -Xcompiler=-fopenmp,-fPIC -DGUOMI_ENABLE_CUDA -DGUOMI_ENABLE_SM3 \
    -I"$repo/include" -I"$repo/src" "$src/triton_bridge.cu" \
    "$build"/libopensmx_{sm3,core}.a -L/usr/lib/x86_64-linux-gnu -lcrypto -o triton_bridge.so
