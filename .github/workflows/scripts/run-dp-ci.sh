#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ ${1:-} != hardware || $# != 1 ]]; then
    echo "Usage: FLEXKV_DP_SSD_ROOT=/path/on/ssd $0 hardware" >&2
    exit 2
fi
if [[ ! -d ${FLEXKV_DP_SSD_ROOT:-} || ! -w ${FLEXKV_DP_SSD_ROOT:-} ]]; then
    echo "Set FLEXKV_DP_SSD_ROOT to a writable test directory on a physical SSD." >&2
    exit 2
fi

root=$(cd "$(dirname "$0")/../../.." && pwd)
# Use the installed wheel or editable package even when invoked from the checkout.
timeout 10m python -I -m pytest -q --maxfail=1 -o pythonpath= "$root/tests/test_dp_lifecycle_hardware.py"
