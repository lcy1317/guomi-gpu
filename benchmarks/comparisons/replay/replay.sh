#!/usr/bin/env bash
# Run with a new output directory so a failed build cannot overwrite earlier measurements.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && "$2" != build-only ) ]]; then
    echo "Usage: bash replay.sh NEW_OUTPUT_DIRECTORY [build-only]" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
project=$(git -C "$src" rev-parse --show-toplevel)
opensmx=33930e8da5ea956460b69a081cfc0a7d621d6123
gmssl=24ae482701a7b124826c382fffc55c19f76d475d
sm3=f7bccb3340c159a23a344cfae2d9fb971a0ed771
sm4=e2d29f0869500518aaf62c4e5e3ce34f9e8ca576
cuda=${CUDA_HOME:-/usr/local/cuda-13.2}
export PATH="$cuda/bin:/usr/bin:/bin:$PATH"
export LC_ALL=C
if [[ -n "${SOURCE_CACHE:-}" ]]; then SOURCE_CACHE=$(realpath "$SOURCE_CACHE"); fi
if [[ -n "${GMSSL_TAR:-}" ]]; then GMSSL_TAR=$(realpath "$GMSSL_TAR"); fi
mkdir -- "$1"
cd "$1"
mkdir repo upstream logs
git -C "$project" archive "$opensmx" | tar -xf - -C repo

# SHA-256 checks apply equally to downloaded files and offline cache entries.
fetch() {
    curl -qfsSL --retry 2 --proto '=https' --proto-redir '=https' --output "$1" "$2"
}
if [[ -n "${SOURCE_CACHE:-}" ]]; then
    cp "$SOURCE_CACHE"/{sm3.cu,sm3.h,sm4_cuda.cu,sm4_cuda.h} upstream/
else
    for ext in cu h; do
        fetch "upstream/sm3.$ext" "https://raw.githubusercontent.com/firefrogliu/sm3_gpu_cpu/$sm3/gpu_sm3/sm3.$ext"
        fetch "upstream/sm4_cuda.$ext" "https://raw.githubusercontent.com/sydnash/sm4_cuda_ctr/$sm4/sm4_cuda.$ext"
    done
fi
if [[ -n "${GMSSL_TAR:-}" ]]; then
    cp "$GMSSL_TAR" upstream/gmssl.tar.gz
else
    fetch upstream/gmssl.tar.gz "https://codeload.github.com/guanzhi/GmSSL/tar.gz/$gmssl"
fi
sha256sum --check - <<'SHA'
f12897d3839b02a872f0c0dee42868912492ca207ab4d1b3ada3441bb1234383  upstream/sm3.cu
4f147da2d532fb82107f7223ddbf565799c648b1e892450e8aff8baba98c6c03  upstream/sm3.h
927f3bc6e638b02a553629c38502d344ebbdfd9b5b7042f20900616e5abcc2ec  upstream/sm4_cuda.cu
30fdbfc996056adb17c3c771519d2400af0944a4c126c4a88df5fc430c0d6fcc  upstream/sm4_cuda.h
bc3ef40fd058b35b5f09534c9cd4500ca4d70dc6abe166e74f9ef22a29e108c6  upstream/gmssl.tar.gz
SHA
tar -xzf upstream/gmssl.tar.gz --no-same-owner --no-same-permissions
cmake -S "GmSSL-$gmssl" -B gm -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DENABLE_SM9=ON -DCMAKE_C_FLAGS_RELEASE="-O3 -march=native -DNDEBUG"
cmake --build gm --target gmssl --parallel "${JOBS:-4}"
for build in gpu hybrid; do
    assist=OFF
    if [[ $build == hybrid ]]; then assist=ON; fi
    cmake -S repo -B "$build" -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" \
        -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release -DGUOMI_ENABLE_HOST_ASSIST="$assist" \
        -DGUOMI_BUILD_CROSSOVER_BENCH=ON -DOPENSSL_ROOT_DIR=/usr
    grep -qx "GUOMI_ENABLE_HOST_ASSIST:BOOL=$assist" "$build/CMakeCache.txt"
    cmake --build "$build" --parallel "${JOBS:-4}" --target opensmx_sm3 opensmx_sm4
done
cmake --build gpu --parallel "${JOBS:-4}" --target bench_crossover
cxx=(-O3 -std=c++17 -Irepo/include -I"$cuda/include" -I"GmSSL-$gmssl/include")
runtime=(-L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcudart -lpthread -ldl)
# Only SM3 and SM4 use host assist. Reuse the same SM2 and SM9 libraries in both executables.
g++ -O3 -fopenmp gpu/CMakeFiles/bench_crossover.dir/benchmarks/bench_crossover.cpp.o -lcrypto \
    hybrid/libopensmx_sm4.a gpu/libopensmx_sm2.a hybrid/libopensmx_sm3.a gpu/libopensmx_sm9.a \
    hybrid/libopensmx_core.a "${runtime[@]}" -o hybrid/bench_crossover

g++ -O2 -std=c++17 -fopenmp "$src/sm2_fixture.cpp" -lcrypto -o sm2_fixture
g++ -O3 -std=c++17 -fopenmp "$src/sm2_cpu.cpp" -lcrypto -o sm2_cpu
g++ "${cxx[@]}" "$src/sm2_gpu.cpp" gpu/libopensmx_{sm2,sm3,core}.a "${runtime[@]}" -o sm2_gpu
g++ "${cxx[@]}" -fopenmp "$src/gcm.cpp" gpu/libopensmx_{sm4,core}.a \
    gm/bin/libgmssl.a "${runtime[@]}" -o gcm
g++ "${cxx[@]}" -march=native -fopenmp -c "$src/sm9_compare.cpp" -o sm9_compare.o
nv=(-arch=sm_120 -std=c++17 -O3)
nvcc "${nv[@]}" -Xcompiler=-fopenmp sm9_compare.o gm/bin/libgmssl.a \
    gpu/libopensmx_{sm9,sm3,core}.a -lgomp -ldl -lpthread -o sm9_compare
# Retain the original digest functions and license. sm3_pair.cu supplies the batch indexing.
sed '/^\/\/compare 256bit/,$d' upstream/sm3.cu > upstream/digest_only.cuh
nvcc "${nv[@]}" -Xcompiler=-fopenmp -DGUOMI_ENABLE_CUDA -DGUOMI_ENABLE_SM3 \
    -Iupstream -Irepo/include -Irepo/src "$src/sm3_pair.cu" gpu/libopensmx_{sm3,core}.a -lcrypto -o sm3_pair
nv+=(-DGUOMI_ENABLE_CUDA -DGUOMI_ENABLE_SM4)
nvcc "${nv[@]}" -Iupstream -c "$src/syd_adapter.cu" -o syd_adapter.o
nvcc "${nv[@]}" -Irepo/include -Irepo/src -c "$src/sm4_pair.cu" -o sm4_pair.o
for build in gpu hybrid; do
    nvcc "${nv[@]}" sm4_pair.o syd_adapter.o "$build"/libopensmx_{sm4,core}.a \
        -lcrypto -Xcompiler=-pthread -o "$build/sm4_pair"
done
if [[ ${WITH_GMSM:-1} == 1 ]]; then
    cp -R "$src/../gmsm" gmsm
    bash gmsm/build.sh "$PWD/repo" "$PWD/gpu"
fi
if [[ ${2:-} == build-only ]]; then exit 0; fi

export OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE CUDA_VISIBLE_DEVICES=0
unset OMP_PLACES OMP_PROC_BIND GOMP_CPU_AFFINITY
mkdir -p raw/{assisted,unbound-gpu,unbound-hybrid}
{
    date -Is
    uname -sm
    nvidia-smi --query-gpu=name,driver_version,memory.total,utilization.gpu,power.limit,temperature.gpu --format=csv
    nvcc --version
    openssl version
    g++ --version
    lscpu
} > logs/system.txt
# Each run generates fresh public inputs shared by all SM2 measurements.
OMP_NUM_THREADS=6 ./sm2_fixture ec-valid.bin 65536
sha256sum ec-valid.bin >logs/fixture.sha256

measure() {
    local stem=$1
    shift
    "$@" >"raw/$stem.csv" 2>"raw/$stem.log"
}
for i in 1 2 3; do
    OMP_PLACES=cores OMP_PROC_BIND=close measure "sm3-pair$i" ./sm3_pair "$i" 12
    for n in 64 108; do
        measure "sm4-${n}m-$i" ./gpu/sm4_pair "$n" 12 both
    done
    measure "gcm$i" ./gcm "$i" 10
done
./sm2_gpu raw/sm2-gpu.csv 256 4096 65536 2>raw/sm2-gpu.log
./sm2_cpu raw/sm2-cpu.csv 256 4096 2>raw/sm2-cpu.log
{
    ./sm9_compare 1 21 4 20 fixed
    ./sm9_compare 1 21 4 20 alternating
    ./sm9_compare 64 10 3 20 fixed
    ./sm9_compare 1024 10 3 20 fixed
} >raw/sm9.jsonl 2>raw/sm9.log

crossover() {
    local build=$1 out=$2 i=$3
    "./$build/bench_crossover" --mode paired_sm3 --threads 20 --reps 11 --proc "$i" \
        --csv "$out/crossover$i.csv" >"$out/crossover$i.log" 2>&1
    if (( i == 3 )); then
        awk 'NR == 1 || FNR > 1' "$out"/crossover{1,2,3}.csv |
            python3 repo/scripts/verify_paired_csv.py /dev/stdin > "$out/crossover_check.txt"
    fi
}
for i in 1 2 3; do OMP_PLACES=cores OMP_PROC_BIND=close crossover gpu raw "$i"; done
for i in 1 2 3; do OMP_PLACES=cores OMP_PROC_BIND=close crossover hybrid raw/assisted "$i"; done
sha256sum --check logs/fixture.sha256
./sm2_gpu raw/sm2-gpu-extra.csv 2 4 8 16 32 64 128 1024 8192 2>raw/sm2-gpu-extra.log
./sm2_cpu raw/sm2-cpu-extra.csv 2 4 8 16 32 64 128 1024 2>raw/sm2-cpu-extra.log
./sm2_cpu raw/sm2-cpu20.csv 8192 65536 2>raw/sm2-cpu20.log

export OMP_PROC_BIND=FALSE
for i in 1 2 3; do
    order=(gpu hybrid)
    if (( i == 2 )); then order=(hybrid gpu); fi
    for build in "${order[@]}"; do crossover "$build" "raw/unbound-$build" "$i"; done
done
for i in 1 2 3; do
    for n in 64 108; do
        measure "assisted/sm4-${n}m-$i" ./hybrid/sm4_pair "$n" 12 public
    done
done
if [[ ${WITH_GMSM:-1} == 1 ]]; then
    go version -m gmsm/gmsm_pair >logs/go.txt
    for i in 1 2 3; do measure "gmsm$i" ./gmsm/gmsm_pair "$i"; done
fi
python3 "$src/validate.py"
echo "Results in $PWD/summary.csv"
