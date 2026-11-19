#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    printf 'Usage: %s BASE_COMMIT [CANDIDATE_COMMIT]\n' "$0" >&2
    exit 2
fi

cd "$(git rev-parse --show-toplevel)"
base_commit=$(git rev-parse --verify --end-of-options "${1}^{commit}")
candidate_commit=$(git rev-parse --verify --end-of-options "${2:-HEAD}^{commit}")
check_dir=$(mktemp -d)
trap 'rm -rf -- "$check_dir"' EXIT

mkdir "$check_dir/base" "$check_dir/candidate"
git archive "$base_commit" | tar -x -C "$check_dir/base"
git archive "$candidate_commit" | tar -x -C "$check_dir/candidate"

# Compare both revisions using the candidate's policy and the same analyzer.
cp "$check_dir/candidate/ty.toml" "$check_dir/base/ty.toml"
baseline="$check_dir/baseline.json"
printf 'Generating the ty baseline from %s\n' "$base_commit"
(
    cd "$check_dir/base"
    ty check --baseline "$baseline" --update-baseline
)
printf 'Checking %s for new ty diagnostics\n' "$candidate_commit"
(
    cd "$check_dir/candidate"
    ty check --baseline "$baseline" --output-format concise
)
