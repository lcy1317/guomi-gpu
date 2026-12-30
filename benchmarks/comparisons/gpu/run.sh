#!/usr/bin/env bash
# Extend an existing replay.sh build. Use a fresh build for each new measurement.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && "$2" != build-only ) ]]; then
    echo "Usage: bash run.sh REPLAY_OUTPUT_DIRECTORY [build-only]" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -e "$1")
gm="$out/GmSSL-24ae482701a7b124826c382fffc55c19f76d475d"
lib="$out/gm/bin/libgmssl.a"
build="$out/gpu-extra"
raw="$out/raw"
if [[ ! -d "$out/repo" || ! -f "$out/gpu/CMakeCache.txt" || ! -d "$gm" || ! -f "$lib" ]]; then
    echo "Run benchmarks/comparisons/replay/replay.sh first." >&2
    exit 1
fi
mkdir -- "$build"

# The build scripts verify the same source hashes for cached and downloaded files.
if [[ -n ${GPU_SOURCE_CACHE:-} ]]; then
    mkdir "$build"/{ecb,waderwu,caictr}
    cp "$GPU_SOURCE_CACHE"/{BESTICSP,sunm1996}-kernel.cu "$build/ecb/"
    cp "$GPU_SOURCE_CACHE"/GPU_SM4.{cu,h} "$build/waderwu/"
    cp "$GPU_SOURCE_CACHE"/sm4cuda.{cu,cuh} "$build/caictr/"
fi
if [[ -n ${OPENCL_INCLUDE:-} ]]; then OPENCL_INCLUDE=$(realpath -e "$OPENCL_INCLUDE"); fi
if [[ -n ${TRITON_SM3_CACHE:-} ]]; then TRITON_SM3_CACHE=$(realpath -e "$TRITON_SM3_CACHE"); fi
base=("$out/repo" "$out/gpu")
for name in ecb waderwu caictr triton; do
    bash "$src/$name/build.sh" "${base[@]}" "$build/$name"
done
bash "$src/gmssl-cl/build.sh" "${base[@]}" "$gm" "$lib" "$build/gmssl-cl"
bash "$src/triton/build_cl.sh" "${base[@]}" "$gm" "$build/sm3-cl"
if [[ ${2:-} == build-only ]]; then exit 0; fi

export CUDA_VISIBLE_DEVICES=0 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
unset OMP_PLACES OMP_PROC_BIND GOMP_CPU_AFFINITY
mkdir -p "$raw"
set -o noclobber
measure() {
    local stem=$1
    shift
    "$@" >"$raw/$stem.csv" 2>"$raw/$stem.log"
}
for i in 1 2 3; do
    for n in 64 108; do
        measure "ecb-${n}m-$i" "$build/ecb/ecb_pair" "$n" "$i"
        measure "waderwu-${n}m-$i" "$build/waderwu/waderwu_pair" "$n" "$i"
        measure "cai-${n}m-$i" "$build/caictr/ctr_pair" "$n" "$i"
        measure "gmssl-cl-${n}m-$i" "$build/gmssl-cl/gmssl_cl_pair" "$n" "$i"
    done
    OMP_PLACES=cores OMP_PROC_BIND=close measure "triton$i" \
        "${TRITON_PYTHON:-python3}" -B "$build/triton/triton_pair.py" "$i"
    OMP_PLACES=cores OMP_PROC_BIND=close measure "gmssl_sm3_cl$i" "$build/sm3-cl/gmssl_sm3_cl" "$i"
done
echo "GPU trials in $raw"
# Preserve the original replay summary, even if validation fails.
cd "$build"
ln -s ../raw raw
if [[ -f "$raw/sm3-pair1.csv" ]]; then
    python3 "$src/../replay/validate.py"
else
    python3 "$src/../replay/validate.py" --extra-gpu-only
fi
echo "Results in $build/summary.csv"
