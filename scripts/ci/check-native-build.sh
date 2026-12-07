#!/usr/bin/env bash
set -euo pipefail

# Dual-architecture native build verification (Tier 2).
# Validates real C++ / CUDA / ROCm extension compilation and importability.
#
# Usage:
#   scripts/ci/check-native-build.sh [--backend auto|cuda|rocm] [--metrics 0|1] [--wheel]

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

BACKEND="auto"
METRICS="${FLEXKV_ENABLE_METRICS:-0}"
BUILD_WHEEL=0
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backend) BACKEND="$2"; shift 2 ;;
        --metrics) METRICS="$2"; shift 2 ;;
        --wheel) BUILD_WHEEL=1; shift ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done

if [[ "$BACKEND" == "auto" ]]; then
    if command -v hipcc >/dev/null 2>&1; then
        BACKEND="rocm"
    elif command -v nvcc >/dev/null 2>&1; then
        BACKEND="cuda"
    else
        printf '[native-build] SKIPPED: neither hipcc nor nvcc found in PATH\n'
        exit 0
    fi
fi

export FLEXKV_ENABLE_METRICS="$METRICS"
export FLEXKV_PIP_NO_DEPS="${FLEXKV_PIP_NO_DEPS:-1}"

# Reuse host pre-cached third_party/{xxHash,spdlog} when available (avoids slow GitHub clones in CI)
if [[ -n "${FLEXKV_THIRD_PARTY_CACHE:-}" && -d "${FLEXKV_THIRD_PARTY_CACHE}" ]]; then
    mkdir -p third_party
    if [[ ! -f third_party/xxHash/xxhash.c && -d "$FLEXKV_THIRD_PARTY_CACHE/xxHash" ]]; then
        rm -rf third_party/xxHash
        ln -s "$FLEXKV_THIRD_PARTY_CACHE/xxHash" third_party/xxHash
    fi
    if [[ ! -d third_party/spdlog/include && -d "$FLEXKV_THIRD_PARTY_CACHE/spdlog" ]]; then
        rm -rf third_party/spdlog
        ln -s "$FLEXKV_THIRD_PARTY_CACHE/spdlog" third_party/spdlog
    fi
    if [[ -f third_party/xxHash/xxhash.c && -d third_party/spdlog/include ]]; then
        export FLEXKV_SKIP_SUBMODULE_UPDATE=1
    fi
fi

printf '[native-build] Backend=%s Metrics=%s Wheel=%s\n' "$BACKEND" "$METRICS" "$BUILD_WHEEL"

if [[ "$BACKEND" == "rocm" ]]; then
    command -v hipcc >/dev/null 2>&1 || {
        printf '[native-build] ERROR: --backend rocm requires hipcc in PATH\n' >&2
        exit 1
    }
    if [[ "$BUILD_WHEEL" == "1" ]]; then
        bash ./build.sh --rocm --release
    else
        bash ./build.sh --rocm --debug
    fi
elif [[ "$BACKEND" == "cuda" ]]; then
    command -v nvcc >/dev/null 2>&1 || {
        printf '[native-build] ERROR: --backend cuda requires nvcc in PATH\n' >&2
        exit 1
    }
    if [[ "$BUILD_WHEEL" == "1" ]]; then
        bash ./build.sh --release
    else
        bash ./build.sh --debug
    fi
else
    printf '[native-build] ERROR: unsupported backend "%s"\n' "$BACKEND" >&2
    exit 2
fi

if [[ "$BUILD_WHEEL" == "0" ]]; then
    printf '[native-build] Smoke-testing native flexkv.c_ext import and exported symbols...\n'
    "$PYTHON_BIN" - <<'PY'
import flexkv
import flexkv.c_ext as c_ext

required = ["Hasher", "gen_hashes", "CRadixTreeIndex", "transfer_kv_blocks"]
missing = [sym for sym in required if not hasattr(c_ext, sym)]
if missing:
    raise SystemExit(f"[native-build] FAILED: flexkv.c_ext missing symbols: {missing}")
print(
    f"[native-build] OK: flexkv={getattr(flexkv, '__version__', 'unknown')} "
    f"c_ext={getattr(c_ext, '__file__', 'builtin')} "
    f"layer_sharded={getattr(c_ext, 'supports_layer_sharded_kv', False)}"
)
PY
else
    ls -lh dist/*.whl
    printf '[native-build] OK: wheel build succeeded\n'
fi
