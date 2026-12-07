#!/usr/bin/env bash
set -euo pipefail

# Pure-CPU C++ compilation & unit test gate (Tier 0).
# Always compiles & runs C++ state-machine unit tests (e.g. test_layerwise_hsa_state.cpp),
# and when CMake + submodules are available, builds CPU CMake targets (xxhash, flexkv_logging, ctest).

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODE="${1:-auto}"  # auto | full | tests-only
BUILD_DIR="${FLEXKV_CPU_CPP_BUILD_DIR:-$REPO_ROOT/build-cpu-ci}"

# Reuse host pre-cached third_party/{xxHash,spdlog} when available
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
fi

has_submodules=0
if [[ -f third_party/xxHash/xxhash.c && -d third_party/spdlog/include ]]; then
    has_submodules=1
fi

if [[ "$MODE" != "tests-only" ]] && command -v cmake >/dev/null 2>&1 && [[ "$has_submodules" == "1" ]]; then
    printf '[cpp-cpu] Configuring CMake CPU targets + C++ unit tests...\n'
    cmake -S . -B "$BUILD_DIR" \
        -DFLEXKV_ENABLE_MONITORING=OFF \
        -DFLEXKV_BUILD_CPP_TESTS=ON
    printf '[cpp-cpu] Building xxhash, flexkv_logging, test_layerwise_hsa_state...\n'
    cmake --build "$BUILD_DIR" \
        --target xxhash flexkv_logging test_layerwise_hsa_state \
        --parallel 2
    printf '[cpp-cpu] Running ctest + test_layerwise_hsa_state...\n'
    (cd "$BUILD_DIR" && ctest --output-on-failure)
    "$BUILD_DIR/bin/test_layerwise_hsa_state"
    printf '[cpp-cpu] OK (CMake + ctest passed)\n'
    exit 0
fi

# Fallback (e.g. bare macOS / minimal host without cmake or submodules):
# compile and execute standalone C++17 state-machine unit tests directly.
CXX_BIN="${CXX:-c++}"
if ! command -v "$CXX_BIN" >/dev/null 2>&1; then
    printf '[cpp-cpu] ERROR: C++ compiler (%s) not found\n' "$CXX_BIN" >&2
    exit 1
fi

tmp_dir=$(mktemp -d)
trap 'rm -rf -- "$tmp_dir"' EXIT

printf '[cpp-cpu] Compiling tests/cpp/test_layerwise_hsa_state.cpp via %s...\n' "$CXX_BIN"
"$CXX_BIN" -std=c++17 -O2 -Wall -Wextra -pthread \
    -I"$REPO_ROOT/csrc" \
    "$REPO_ROOT/tests/cpp/test_layerwise_hsa_state.cpp" \
    -o "$tmp_dir/test_layerwise_hsa_state"
"$tmp_dir/test_layerwise_hsa_state"

# Syntax-check header-only pure-CPU C++17 state-machine headers.
printf '[cpp-cpu] Syntax-checking pure-CPU C++17 headers...\n'
printf '#include "layerwise_hsa_state.h"\n' | "$CXX_BIN" -x c++ -std=c++17 -fsyntax-only -I"$REPO_ROOT/csrc" -

printf '[cpp-cpu] OK (direct C++17 unit test + syntax checks passed)\n'
