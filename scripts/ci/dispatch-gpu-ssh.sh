#!/usr/bin/env bash
set -euo pipefail

# Push-dispatch FlexKV Tier 2 GPU verification from a Stream cloud Linux runner
# into a fixed single-GPU persistent Docker container over SSH, serialized via
# flock so concurrent MRs never collide on GPU 0.

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

: "${GPU_SSH_HOST:?Missing GPU_SSH_HOST}"
: "${GPU_CONTAINER:?Missing GPU_CONTAINER}"
: "${GPU_BACKEND:?Missing GPU_BACKEND (cuda|rocm)}"
GPU_SSH_PORT="${GPU_SSH_PORT:-22}"
GPU_SSH_USER="${GPU_SSH_USER:-root}"
GPU_LOCK_TIMEOUT_S="${GPU_LOCK_TIMEOUT_S:-900}"
GPU_MAX_JOBS="${GPU_MAX_JOBS:-16}"
GPU_CUDA_ARCH_LIST="${GPU_CUDA_ARCH_LIST:-9.0}"

if [[ -z "${GPU_SSH_KEY_B64:-}" ]]; then
    printf '[gpu-dispatch] ERROR: GPU_SSH_KEY_B64 is empty (check Stream credential FLEXKV_GPU_CI_SSH_KEY_B64)\n' >&2
    exit 1
fi

tmp_dir=$(mktemp -d)
key_file="$tmp_dir/id_ed25519"
tar_file="$tmp_dir/flexkv-src.tar.gz"
cleanup() {
    rm -rf -- "$tmp_dir"
}
trap cleanup EXIT

# Decode base64 private key (strip whitespace/CR/LF before decoding)
printf '%s' "$GPU_SSH_KEY_B64" | tr -d ' \r\n\t' | base64 -d > "$key_file"
chmod 600 "$key_file"
if ! head -n 1 "$key_file" | grep -q "BEGIN OPENSSH PRIVATE KEY"; then
    printf '[gpu-dispatch] ERROR: Decoded GPU_SSH_KEY_B64 is not a valid OpenSSH private key\n' >&2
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
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=30
)

commit_sha=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")
run_id="mr-${commit_sha}-$$-$(date +%s)"
remote_tar="/tmp/flexkv-${run_id}.tar.gz"

printf '[gpu-dispatch] Packing MR checkout %s (excluding build/third_party)...\n' "$commit_sha"
tar -czf "$tar_file" \
    --exclude='./build' \
    --exclude='./build-*' \
    --exclude='./.pytest_cache' \
    --exclude='./third_party' \
    --exclude='*.so' \
    .
tar_size=$(wc -c < "$tar_file" | tr -d ' ')
printf '[gpu-dispatch] Uploading %s bytes to %s@%s:%s (%s, backend=%s)...\n' \
    "$tar_size" "$GPU_SSH_USER" "$GPU_SSH_HOST" "$GPU_SSH_PORT" "$GPU_CONTAINER" "$GPU_BACKEND"

# 1. Upload tarball without blocking on GPU lock
ssh "${ssh_opts[@]}" "${GPU_SSH_USER}@${GPU_SSH_HOST}" "cat > '$remote_tar'" < "$tar_file"

# 2. Acquire per-host GPU lock, extract into container workspace, run Tier 2, and clean up
printf '[gpu-dispatch] Waiting for GPU lock (timeout %ss) and running Tier 2 inside %s...\n' \
    "$GPU_LOCK_TIMEOUT_S" "$GPU_CONTAINER"

ssh "${ssh_opts[@]}" "${GPU_SSH_USER}@${GPU_SSH_HOST}" \
    "flock -w '$GPU_LOCK_TIMEOUT_S' /opt/flexkv-ci/ci-gpu.lock bash -s -- '$remote_tar' '$GPU_CONTAINER' '$GPU_BACKEND' '$GPU_MAX_JOBS' '$GPU_CUDA_ARCH_LIST'" <<'REMOTE_EOF'
set -euo pipefail
remote_tar="$1"
container="$2"
backend="$3"
max_jobs="$4"
cuda_arch_list="$5"
ws_host="/opt/flexkv-ci/workspaces/mr-run"

remote_cleanup() {
    rm -f -- "$remote_tar"
    docker exec "$container" bash -c 'pkill -9 -f "[s]glang.launch_server" || true' >/dev/null 2>&1 || true
}
trap remote_cleanup EXIT

if ! docker ps --format '{{.Names}}' | grep -qx "$container"; then
    printf '[gpu-dispatch] ERROR: Persistent container %s is not running on host\n' "$container" >&2
    exit 1
fi

rm -rf "$ws_host"
mkdir -p "$ws_host/third_party"
tar -xzf "$remote_tar" -C "$ws_host"
rm -f -- "$remote_tar"

docker exec -w /opt/flexkv-ci/workspaces/mr-run "$container" bash -c "
set -euo pipefail
git config --global --add safe.directory /opt/flexkv-ci/workspaces/mr-run || true
export FLEXKV_THIRD_PARTY_CACHE=/opt/flexkv-ci/third_party
export FLEXKV_PIP_NO_DEPS=1
export FLEXKV_ENABLE_METRICS=0
export MAX_JOBS='${max_jobs}'
export TORCH_CUDA_ARCH_LIST='${cuda_arch_list}'
python3 scripts/ci/verify.py \
  --tier 2 \
  --strict-tier2 \
  --backend '${backend}' \
  --evidence-out /opt/flexkv-ci/last-mr-evidence.json \
  --summary-out /opt/flexkv-ci/last-mr-summary.md
"
REMOTE_EOF
