#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from a clean directory so tests exercise the installed release wheel.
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
cd "${RUNNER_TEMP:?Set RUNNER_TEMP to a job-specific temporary directory}"
export PYTHONDONTWRITEBYTECODE=1
timeout --kill-after=30s 10m python "$scripts/dp_lifecycle.py" "${1:?Expected cpu, service or hardware}"
