#!/usr/bin/env bash
set -euo pipefail

# Dispatch one architecture check for the MR merge result to its GPU host.
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

: "${GPU_SSH_HOST:?Missing GPU_SSH_HOST}"
: "${GPU_IMAGE:?Missing GPU_IMAGE}"
: "${GPU_BACKEND:?Missing GPU_BACKEND (cuda|rocm)}"
: "${GPU_DEVICES:?Missing GPU_DEVICES (comma-separated list of host GPU indices)}"
: "${GPU_SSH_KEY_B64:?Missing Stream credential FLEXKV_GPU_CI_SSH_KEY_B64}"
GPU_SSH_PORT="${GPU_SSH_PORT:-22}"
GPU_SSH_USER="${GPU_SSH_USER:-root}"
GPU_LOCK_TIMEOUT_S="${GPU_LOCK_TIMEOUT_S:-900}"
GPU_RUN_TIMEOUT_S="${GPU_RUN_TIMEOUT_S:-600}"
GPU_MAX_JOBS="${GPU_MAX_JOBS:-16}"
GPU_CUDA_ARCH_LIST="${GPU_CUDA_ARCH_LIST:-9.0}"

if [[ ! "$GPU_BACKEND" =~ ^(cuda|rocm)$ ||
      ! "$GPU_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ ||
      ! "$GPU_LOCK_TIMEOUT_S" =~ ^[0-9]+$ ||
      ! "$GPU_RUN_TIMEOUT_S" =~ ^[1-9][0-9]*$ ]]; then
    printf '[gpu-dispatch] Invalid GPU backend, devices or timeout\n' >&2
    exit 2
fi

tmp_dir=$(mktemp -d)
key_file="$tmp_dir/id_ed25519"
cleanup() {
    rm -f -- "$key_file"
    rmdir -- "$tmp_dir"
}
trap cleanup EXIT
(umask 077; printf '%s' "$GPU_SSH_KEY_B64" | tr -d ' \r\n\t' | base64 -d > "$key_file")
unset GPU_SSH_KEY_B64
if ! head -n 1 "$key_file" | grep -q "BEGIN OPENSSH PRIVATE KEY"; then
    printf '[gpu-dispatch] Decoded credential is not an OpenSSH private key\n' >&2
    exit 1
fi

ssh_opts=(
    -i "$key_file"
    -p "$GPU_SSH_PORT"
    -o IdentitiesOnly=yes
    -o BatchMode=yes
    -o StrictHostKeyChecking=no
    -o UserKnownHostsFile=/dev/null
    -o ConnectTimeout=20
    -o ServerAliveInterval=15
    -o ServerAliveCountMax=4
)

source_sha=$(git rev-parse HEAD)
runner=$(cat scripts/ci/run-gpu-slot.sh)
printf -v remote_command '%q ' bash -c "$runner" -- "$GPU_BACKEND" "$GPU_IMAGE" \
    "$GPU_DEVICES" "$source_sha" "$GPU_LOCK_TIMEOUT_S" "$GPU_RUN_TIMEOUT_S" \
    "$GPU_MAX_JOBS" "$GPU_CUDA_ARCH_LIST"

printf '[gpu-dispatch] Sending %s to the %s pool (host slots %s)\n' "$source_sha" "$GPU_BACKEND" "$GPU_DEVICES"
git archive --format=tar.gz HEAD | ssh "${ssh_opts[@]}" "${GPU_SSH_USER}@${GPU_SSH_HOST}" "$remote_command"
