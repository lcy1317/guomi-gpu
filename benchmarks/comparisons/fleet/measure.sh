#!/usr/bin/env bash
# Run from a private directory containing bin/ and SHA256SUMS. No system changes.
set -eu -o pipefail
export LC_ALL=C OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE CUDA_DEVICE_ORDER=PCI_BUS_ID
unset OMP_PLACES OMP_PROC_BIND GOMP_CPU_AFFINITY
device=${1:?nvidia-smi device index}
expected=${2:?expected model name}
[[ "$device" =~ ^[0-9]+$ ]]
umask 077
sha256sum --check --quiet SHA256SUMS
gpu() { nvidia-smi -i "$device" --query-gpu="$1" --format=csv,noheader,nounits; }
model=$(gpu name)
[[ "$model" = "$expected" ]] || { echo "Model mismatch $model"; exit 1; }
export CUDA_VISIBLE_DEVICES=$(gpu uuid)
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]]
apps() { nvidia-smi -i "$device" --query-compute-apps=process_name --format=csv,noheader; }
for i in 1 2 3; do
    [[ -z "$(apps)" && $(gpu utilization.gpu) -lt 12 ]] || { echo "Device in use"; exit 3; }
    sleep 1
done
mkdir raw raw/assisted
{
  echo "name,driver,compute_cap,vram_mib,power_limit_w"
  gpu name,driver_version,compute_cap,memory.total,power.limit
} > device.csv
{
  date -u +%FT%TZ
  lscpu | grep -E '^(Model name|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)):' || :
  echo "CPUs available=$(nproc)"
  getconf GNU_LIBC_VERSION
} > system.txt
fields=power.draw,temperature.gpu,utilization.gpu,clocks.sm,clocks.mem,memory.used,pcie.link.gen.current,pcie.link.width.current
echo "utc,power_w,temp_c,util_pct,sm_mhz,mem_mhz,mem_used_mib,pcie_gen,pcie_width" > telemetry.csv
observe() {
    while :;do
        echo "$(date -u +%FT%TZ),$(gpu "$fields")" >> telemetry.csv
        if [[ ${EXCLUSIVE_CONTAINER:-0} != 1 ]]; then
            # NVML may return "[Not Found]" for processes that have just exited.
            # Check each still-live process by the executable in this private kit.
            while read -r pid; do
                [[ $pid =~ ^[0-9]+$ ]] || continue
                exe=$(readlink "/proc/$pid/exe" || true)
                if [[ "$exe" != "$PWD/bin/"* && -d /proc/$pid ]]; then
                    touch contaminated
                    return
                fi
            done < <(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader)
        fi
        sleep 3
    done
}
observe &
observer=$!
trap 'kill "$observer" 2>/dev/null || true;wait "$observer" 2>/dev/null || true' EXIT
run() {
    local name=$1
    shift
    [[ ! -e contaminated ]] || { echo "Other GPU work detected";exit 3; }
    if ! timeout 100s "bin/$1" "${@:2}" >"raw/$name.csv" 2>"raw/$name.log";then
        echo "Failed $name"
        tail -3 "raw/$name.log" >&2
        return 1
    fi
}
for i in 1 2 3; do
    echo "CUDA $model $i"
    OMP_PLACES=cores OMP_PROC_BIND=close run "sm3-pair$i" sm3_pair "$i" 12
    for m in 64 108; do
        run "sm4-${m}m-$i" sm4_pair "$m" 12 both
        run "assisted/sm4-${m}m-$i" sm4_pair_assist "$m" 12 public
        run "ecb-${m}m-$i" ecb_pair "$m" "$i"
        run "waderwu-${m}m-$i" waderwu_pair "$m" "$i"
        run "cai-${m}m-$i" ctr_pair "$m" "$i"
    done
done
# OpenCL is optional. Only a complete set of verified trials is accepted.
echo CUDA > scopes.txt
if [[ -x bin/gmssl_sm3_cl && ${ENABLE_CL:-1} == 1 ]];then
    cl=1
    for i in 1 2 3;do
        OMP_PLACES=cores OMP_PROC_BIND=close run "gmssl_sm3_cl$i" gmssl_sm3_cl "$i" || { cl=0;break; }
    done
    if ((cl));then echo SM3_CL >> scopes.txt;fi
    if [[ ${ENABLE_CTR_CL:-1} == 1 ]];then
        cl=1
        for i in 1 2 3;do
            for m in 64 108;do
                run "gmssl-cl-${m}m-$i" gmssl_cl_pair "$m" "$i" || { cl=0;break 2; }
            done
        done
        if ((cl));then echo SM4_CL >> scopes.txt;fi
    fi
fi
[[ ! -e contaminated ]] || exit 3
date -u +%FT%TZ >> system.txt
echo "PASS $model"
tar -czf samples.tar.gz device.csv telemetry.csv system.txt SHA256SUMS scopes.txt raw
