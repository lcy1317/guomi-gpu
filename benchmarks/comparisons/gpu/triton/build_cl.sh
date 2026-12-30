#!/usr/bin/env bash
# Build the SM3-only OpenCL harness from pinned GmSSL sources.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "${1:?OpenSMX source directory}")
build=$(realpath "${2:?Host Assist OFF build directory}")
gm=$(realpath "${3:?GmSSL 24ae482701a7b124826c382fffc55c19f76d475d source directory}")
out=${4:?output directory}
grep -qx 'GUOMI_ENABLE_HOST_ASSIST:BOOL=OFF' "$build/CMakeCache.txt"
(
    cd "$gm"
    sha256sum --check - <<'SHA'
2e2e3bbb04ed7f4d30dacc2d3bdeef1dc9f15889e5ecd10961ea12bbefa11b69  src/sm3_cl.c
e461f9112273c7978aa88d9318db8abf1cf4d0a8ca53134a5caba456affca9be  src/cl.h
SHA
)
mkdir -p "$out"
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
flags=(-DCL_TARGET_OPENCL_VERSION=120 -I"$cl_include")
gcc -O3 -std=gnu11 "${flags[@]}" -c "$gm/src/sm3_cl.c" -o sm3_cl.o
"${CUDA_HOME:-/usr/local/cuda-13.2}/bin/nvcc" -arch=sm_120 -O3 -std=c++17 \
    -DGUOMI_ENABLE_SM3 -DGUOMI_ENABLE_CUDA "${flags[@]}" -I"$repo/include" -I"$repo/src" \
    "$src/gmssl_sm3_cl.cu" sm3_cl.o "$build"/libopensmx_{sm3,core}.a \
    -L/usr/lib/x86_64-linux-gnu -lcrypto -l:libOpenCL.so.1 -Xcompiler=-fopenmp -o gmssl_sm3_cl
