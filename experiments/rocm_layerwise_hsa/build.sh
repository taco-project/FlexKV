#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
rocm_root="${ROCM_PATH:-/opt/rocm}"
"${rocm_root}/bin/hipcc" -O2 -shared -fPIC -std=c++17 hsa_layerwise.cpp \
  -L"${rocm_root}/lib" -lhsa-runtime64 -o libhsa_layerwise.so
