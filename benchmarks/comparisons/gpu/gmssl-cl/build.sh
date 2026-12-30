#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "${1:?OpenSMX source directory}")
build=$(realpath "${2:?OpenSMX build directory}")
gm=$(realpath "${3:?GmSSL 24ae482 source directory}")
lib=$(realpath "${4:?GmSSL static library path}")
out=${5:?output directory}
grep -qx 'GUOMI_ENABLE_HOST_ASSIST:BOOL=OFF' "$build/CMakeCache.txt"
mkdir -p "$out"
(
    cd "$gm"
    sha256sum --check - <<'SHA'
d15d272ea37769cfbb99e9490f38e849a53d62cdbb070b0e63daaaa62e6e36c0  src/sm4_cl.c
16ff5b65bd082a57f7dff9af20a7f8b654ed7634bc8f9c197bd69f3b11514bc6  src/cl.c
e461f9112273c7978aa88d9318db8abf1cf4d0a8ca53134a5caba456affca9be  src/cl.h
SHA
)
cd "$out"
cl_include=${OPENCL_INCLUDE:-/usr/include}
if [[ ! -f "$cl_include/CL/cl.h" ]]; then
    if [[ ! -f headers.deb ]]; then
        curl -qfsSL --retry 2 --proto '=https' --proto-redir '=https' \
            'https://archive.ubuntu.com/ubuntu/pool/universe/k/khronos-opencl-headers/opencl-c-headers_3.0~2023.12.14-1_all.deb' \
            -o headers.deb
    fi
    echo '38f4696aa506640cb6d1dfd343f7ec15e4a7d26229d6e262351546b3e0f2f27b  headers.deb' | sha256sum -c -
    dpkg-deb -x headers.deb headers
    cl_include="$PWD/headers/usr/include"
fi
flags=(-DENABLE_SM4_CL -DCL_TARGET_OPENCL_VERSION=120 -I"$cl_include" -I"$gm/include")
for f in cl sm4_cl; do
    gcc -O3 -std=gnu11 "${flags[@]}" -c "$gm/src/$f.c" -o "$f.o"
done
"${CUDA_HOME:-/usr/local/cuda-13.2}/bin/nvcc" -arch=sm_120 -O3 -std=c++17 \
    -DGUOMI_ENABLE_SM4 -DGUOMI_ENABLE_CUDA "${flags[@]}" -I"$repo/include" -I"$repo/src" \
    "$src/gmssl_cl_pair.cu" cl.o sm4_cl.o "$lib" "$build/libopensmx_sm4.a" "$build/libopensmx_core.a" \
    -L/usr/lib/x86_64-linux-gnu -lcrypto -l:libOpenCL.so.1 -Xcompiler=-pthread -o gmssl_cl_pair
