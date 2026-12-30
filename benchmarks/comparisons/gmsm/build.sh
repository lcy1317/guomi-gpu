#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "${1:?supply OpenSMX root and build directories}")
build=$(realpath "${2:?supply the Host Assist OFF build directory}")
cd "$(dirname "$0")"
cuda=${CUDA_HOME:-/usr/local/cuda-13.2}
grep -q '^GUOMI_ENABLE_HOST_ASSIST:BOOL=OFF$' "$build/CMakeCache.txt"
export CGO_ENABLED=1 GOWORK=off
export CGO_CXXFLAGS="-O3 -std=c++17 -I$src/include"
export CGO_LDFLAGS="-L$build -lopensmx_sm4 -lopensmx_core -L$cuda/lib64 -Wl,-rpath,$cuda/lib64 -lcudart -lpthread -ldl -lstdc++"
go mod download github.com/emmansun/gmsm
go mod verify
go build -mod=readonly -buildvcs=false -o gmsm_pair .
go version -m gmsm_pair
