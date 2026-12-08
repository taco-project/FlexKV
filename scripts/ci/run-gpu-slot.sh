#!/usr/bin/env bash
set -euo pipefail

# Runs on the assigned GPU host. The candidate archive arrives on stdin.
backend=$1
image=$2
slots_csv=$3
source_sha=$4
wait_seconds=$5
run_seconds=$6
max_jobs=$7
cuda_arch_list=$8

ci_root=/opt/flexkv-ci
mkdir -p "$ci_root/runs"
run_dir=$(mktemp -d "$ci_root/runs/${backend}-${source_sha:0:12}.XXXXXXXX")
container_id=
cleanup() {
    if [[ -n "$container_id" ]]; then
        docker rm -f "$container_id" >/dev/null 2>&1 || true
    fi
    rm -f -- "$run_dir/source.tar.gz"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

docker image inspect "$image" >/dev/null
mkdir "$run_dir/results"
cat > "$run_dir/source.tar.gz"
IFS=, read -r -a slots <<< "$slots_csv"
SECONDS=0
printf '[gpu-slot] Waiting up to %ss for %s GPU slots %s (commit=%s)\n' \
    "$wait_seconds" "$backend" "$slots_csv" "$source_sha"

slot=
while :; do
    for gpu in "${slots[@]}"; do
        # GPU 0 shares the legacy lock with already-running dispatchers.
        lock_path="$ci_root/ci-gpu-$gpu.lock"
        if [[ "$gpu" == 0 ]]; then
            lock_path="$ci_root/ci-gpu.lock"
        fi
        exec {slot_fd}>"$lock_path"
        if flock -n "$slot_fd"; then
            slot=$gpu
            break 2
        fi
        exec {slot_fd}>&-
    done
    if (( SECONDS >= wait_seconds )); then
        printf '[gpu-slot] Timed out after %ss waiting for a %s slot\n' "$SECONDS" "$backend" >&2
        exit 1
    fi
    sleep 2
done

gpu_wait_seconds=$SECONDS
if [[ "$backend" == cuda ]]; then
    device_args=(--gpus "device=$slot")
else
    # The MI308X partitioned host needs the render nodes for ROCr enumeration.
    # Restrict its runtime to this slot before HIP enumerates its logical GPU 0.
    device_args=(--device /dev/kfd -e "ROCR_VISIBLE_DEVICES=$slot" -e HIP_VISIBLE_DEVICES=0)
    for render_node in /dev/dri/renderD*; do
        device_args+=(--device "$render_node")
    done
fi

printf '[gpu-slot] Acquired %s GPU %s after %ss (results=%s)\n' \
    "$backend" "$slot" "$gpu_wait_seconds" "$run_dir"
SECONDS=0

container_id=$(docker create --pull never --init --network none --ipc private --shm-size 4g \
    --name "flexkv-ci-${backend}-slot-${slot}" \
    --label "flexkv.ci.commit=$source_sha" --label "flexkv.ci.slot=$slot" \
    "${device_args[@]}" \
    --mount "type=bind,src=$run_dir/source.tar.gz,dst=/ci-source.tar.gz,readonly" \
    --mount "type=bind,src=$run_dir/results,dst=/ci-results" \
    --mount "type=bind,src=$ci_root/third_party,dst=/ci-third-party,readonly" \
    -e FLEXKV_THIRD_PARTY_CACHE=/ci-third-party -e FLEXKV_PIP_NO_DEPS=1 \
    -e FLEXKV_ENABLE_METRICS=0 -e "FLEXKV_CI_SOURCE_SHA=$source_sha" \
    -e "FLEXKV_CI_GPU_SLOT=$slot" -e "MAX_JOBS=$max_jobs" \
    -e "TORCH_CUDA_ARCH_LIST=$cuda_arch_list" \
    --entrypoint bash "$image" -euo pipefail -c '
        mkdir -p /tmp/flexkv-ci/third_party
        tar -xzf /ci-source.tar.gz -C /tmp/flexkv-ci
        cd /tmp/flexkv-ci
        python3 scripts/ci/verify.py --tier 2 --strict-tier2 --backend "$1" \
            --evidence-out /ci-results/evidence.json --summary-out /ci-results/summary.md
    ' -- "$backend")

status=0
timeout -k 10s "${run_seconds}s" docker start --attach "$container_id" || status=$?
printf '[gpu-slot] Finished %s GPU %s (wait=%ss run=%ss exit=%s commit=%s)\n' \
    "$backend" "$slot" "$gpu_wait_seconds" "$SECONDS" "$status" "$source_sha"
exit "$status"
