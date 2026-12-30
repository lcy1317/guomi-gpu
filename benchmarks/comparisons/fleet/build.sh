#!/usr/bin/env bash
# Offline build for the same-device SM3/SM4 fleet measurements. The two input
# directories are the replay.sh upstream/ cache and gpu/run.sh GPU_SOURCE_CACHE.
# OPENCL_INCLUDE must contain CL/cl.h. Set WITH_OPENCL=0 to omit the CL drivers.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: $0 NEW_OUTPUT_DIRECTORY UPSTREAM_CACHE GPU_SOURCE_CACHE" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")/.." && pwd)
project=$(git -C "$src" rev-parse --show-toplevel)
base=$(realpath -e "$2")
extra=$(realpath -e "$3")
cuda=$(realpath -e "${CUDA_HOME:-/usr/local/cuda-12.9}")
clinc=$(realpath -e "${OPENCL_INCLUDE:-/usr/include}")
cl=${WITH_OPENCL:-1}
multi=${MULTI_GPU:-0}
[[ "$multi" == 0 || "$multi" == 1 ]]
[[ "$cl" == 0 || "$cl" == 1 ]]
if [[ "$cl" == 1 && ! -f "$clinc/CL/cl.h" ]]; then
    echo "Set OPENCL_INCLUDE or WITH_OPENCL=0." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES=""
export LC_ALL=C
mkdir -- "$1"
cd "$1"
mkdir repo
rev=33930e8da5ea956460b69a081cfc0a7d621d6123
git -C "$project" archive "$rev" | tar xf - -C repo
archs='86-real;89-real;100-real;120-real'
for kind in gpu hybrid; do
    assist=OFF
    if [[ $kind == hybrid ]]; then assist=ON; fi
    cmake -G "Unix Makefiles" -S repo -B "$kind" -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCUDAToolkit_ROOT="$cuda" \
          -DCMAKE_CUDA_ARCHITECTURES="$archs" -DCMAKE_BUILD_TYPE=Release \
          -DGUOMI_ENABLE_HOST_ASSIST="$assist" -DGUOMI_ENABLE_SM2=OFF -DGUOMI_ENABLE_SM9=OFF \
          -DGUOMI_BUILD_BENCHMARKS=OFF -DGUOMI_BUILD_TESTS=OFF -DGUOMI_BUILD_EXAMPLES=OFF \
          -DGUOMI_BUILD_TOOLS=OFF -DGUOMI_BUILD_C_API=OFF -DGUOMI_INSTALL=OFF
    cmake --build "$kind" --parallel 4 --target opensmx_sm4 opensmx_sm3
done
grep -q -- '-DOPENSMX_HOST_ASSIST' hybrid/CMakeFiles/opensmx_sm4.dir/flags.make
if grep -q -- '-DOPENSMX_HOST_ASSIST' gpu/CMakeFiles/opensmx_sm4.dir/flags.make; then
    echo 'Expected unassisted SM4 build' >&2
    exit 1
fi

mkdir bin upstream
cp "$base"/{sm3.cu,sm3.h,sm4_cuda.cu,sm4_cuda.h} upstream/
cp "$extra"/{BESTICSP-kernel.cu,sunm1996-kernel.cu,GPU_SM4.cu,GPU_SM4.h,sm4cuda.cu,sm4cuda.cuh} upstream/
(
    cd upstream
    sha256sum --check - <<'HASHES'
f12897d3839b02a872f0c0dee42868912492ca207ab4d1b3ada3441bb1234383  sm3.cu
4f147da2d532fb82107f7223ddbf565799c648b1e892450e8aff8baba98c6c03  sm3.h
927f3bc6e638b02a553629c38502d344ebbdfd9b5b7042f20900616e5abcc2ec  sm4_cuda.cu
30fdbfc996056adb17c3c771519d2400af0944a4c126c4a88df5fc430c0d6fcc  sm4_cuda.h
b69b6e752d5c8585067cedb4f94ebfd73ac4afd6d488299523f298aa272ea90c  GPU_SM4.cu
23e318466d56b3c9cfa4a68ec6b103803eb0f3b203a57236ee3a672bb56d58c3  GPU_SM4.h
HASHES
    sed '/^\/\/compare 256bit/,$d' sm3.cu > digest_only.cuh
)
python3 "$src/gpu/ecb/prepare.py" upstream
python3 "$src/gpu/caictr/prepare.py" upstream

if [[ $cl == 1 ]]; then
    cp "$base/gmssl.tar.gz" upstream/
    echo 'bc3ef40fd058b35b5f09534c9cd4500ca4d70dc6abe166e74f9ef22a29e108c6  upstream/gmssl.tar.gz' | sha256sum -c -
    tar -xzf upstream/gmssl.tar.gz --no-same-owner --no-same-permissions
    gm=GmSSL-24ae482701a7b124826c382fffc55c19f76d475d
    cmake -S "$gm" -B gm -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
    cmake --build gm --parallel 4 --target gmssl
    headers=(-I"$clinc" -I"$gm/include" -DCL_TARGET_OPENCL_VERSION=120)
    for name in cl sm4_cl sm3_cl; do
        gcc -std=gnu11 -O3 -DENABLE_SM4_CL "${headers[@]}" -c "$gm/src/$name.c" -o "$name.o"
    done
fi

# These drivers use decimal atoi for trial and size. With the Ubuntu 24.04
# headers it lowers to a C23 symbol unavailable on 22.04. Bind these decimal
# conversions to the pre-C23 libc function when linking the host executable.
gcc -std=c11 -O2 -c -x c -o decimal.o - <<'C'
#include <stdlib.h>
long __wrap___isoc23_strtol(const char *s, char **end, int base) {
    return strtol(s, end, base);
}
C

nv=("$cuda/bin/nvcc" -std=c++17 -O3 --threads 4 -DGUOMI_ENABLE_CUDA -Irepo/include -Irepo/src -Iupstream)
for sm in 86 89 100 120; do
    nv+=("-gencode=arch=compute_$sm,code=sm_$sm")
done
link=(decimal.o -Xlinker=--wrap=__isoc23_strtol -Xcompiler=-pthread -lcrypto)
compile_pairs() {
    "${nv[@]}" -DGUOMI_ENABLE_SM4 -c "$src/replay/syd_adapter.cu" -o syd_adapter.o
    "${nv[@]}" -DGUOMI_ENABLE_SM4 -c "$src/replay/sm4_pair.cu" -o sm4_pair.o
    "${nv[@]}" sm4_pair.o syd_adapter.o gpu/libopensmx_{sm4,core}.a "${link[@]}" -o bin/sm4_pair
    "${nv[@]}" sm4_pair.o syd_adapter.o hybrid/libopensmx_{sm4,core}.a "${link[@]}" -o bin/sm4_pair_assist
    "${nv[@]}" -DGUOMI_ENABLE_SM3 -Xcompiler=-fopenmp "$src/replay/sm3_pair.cu" \
        gpu/libopensmx_{sm3,core}.a "${link[@]}" -o bin/sm3_pair
}
compile_ciphers() {
    for pair in ecb/ecb_pair waderwu/waderwu_pair caictr/ctr_pair; do
        "${nv[@]}" -DGUOMI_ENABLE_SM4 "$src/gpu/$pair.cu" gpu/libopensmx_{sm4,core}.a \
            "${link[@]}" -o "bin/${pair#*/}"
    done
}
compile_cl() {
    local select=()
    if [[ $multi == 1 ]]; then
        g++ -O3 -std=c++17 -DCL_TARGET_OPENCL_VERSION=120 -I"$clinc" -I"$cuda/include" \
            -c "$src/fleet/select_device.cpp" -o select_device.o
        select=(select_device.o -Xlinker=--wrap=main -Xlinker=--wrap=gmssl_cl_get_gpu_device)
    fi
    "${nv[@]}" -DGUOMI_ENABLE_SM4 -DENABLE_SM4_CL "${headers[@]}" \
        "$src/gpu/gmssl-cl/gmssl_cl_pair.cu" "${select[@]}" cl.o sm4_cl.o gm/bin/libgmssl.a \
        gpu/libopensmx_{sm4,core}.a "${link[@]}" -l:libOpenCL.so.1 -o bin/gmssl_cl_pair
    "${nv[@]}" -DGUOMI_ENABLE_SM3 -Xcompiler=-fopenmp "${headers[@]}" \
        "$src/gpu/triton/gmssl_sm3_cl.cu" sm3_cl.o \
        gpu/libopensmx_{sm3,core}.a "${link[@]}" -l:libOpenCL.so.1 -o bin/gmssl_sm3_cl
}
pids=()
compile_pairs & pids+=($!)
compile_ciphers & pids+=($!)
if [[ $cl == 1 ]]; then compile_cl & pids+=($!); fi
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ $status != 0 ]]; then exit "$status"; fi

# Fail before packaging if an executable needs a newer glibc or libstdc++
# than a standard Ubuntu 22.04 runtime. Do not ship host dependencies.
dump=${CUOBJDUMP:-"$cuda/bin/cuobjdump"}
if [[ ! -x "$dump" ]]; then
    dump=$(command -v cuobjdump || true)
    if [[ -z $dump ]]; then
        echo 'Set CUOBJDUMP to the CUDA cuobjdump executable.' >&2
        exit 1
    fi
fi
for file in bin/*; do
    strip --strip-unneeded "$file"
    "$dump" --list-elf "$file" > "${file#bin/}.archs"
    for sm in 86 89 100 120; do
        grep -q "\\.sm_$sm\\.cubin$" "${file#bin/}.archs"
    done
    readelf --dyn-syms --wide "$file" > "${file#bin/}.symbols"
    if grep -E '@(GLIBC_2\.(3[6-9]|[4-9][0-9])|GLIBCXX_3\.4\.(3[1-9]|[4-9][0-9]))' "${file#bin/}.symbols"; then
        echo "Unsupported ABI in $file" >&2
        exit 1
    fi
done
sha256sum bin/* | tee SHA256SUMS
cp "$src/fleet/measure.sh" .
tar -cf - bin SHA256SUMS measure.sh | xz -7 -T1 > fleet.tar.xz
sha256sum fleet.tar.xz
