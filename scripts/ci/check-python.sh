#!/usr/bin/env bash
set -euo pipefail

# Baseline-aware Python static gate (ty + ruff).
# Usage: check-python.sh BASE_COMMIT [CANDIDATE_COMMIT]
#
# Both ty and ruff compare BASE_COMMIT vs CANDIDATE_COMMIT under the candidate's
# policy files (ty.toml, pyproject.toml), so pre-existing debt never blocks MRs
# while newly introduced diagnostics fail immediately.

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
if [[ "${FLEXKV_CHECK_WORKTREE:-0}" == "1" ]]; then
    # Include uncommitted tracked + untracked source changes for local agent runs.
    python3 - "$PWD" "$check_dir/candidate" <<'PY'
import os, shutil, subprocess, sys
src, dst = sys.argv[1], sys.argv[2]
files = subprocess.check_output(
    ["git", "ls-files", "-co", "--exclude-standard"], cwd=src, text=True
).splitlines()
for rel in files:
    if not rel:
        continue
    s = os.path.join(src, rel)
    if not os.path.isfile(s):
        continue
    d = os.path.join(dst, rel)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    shutil.copy2(s, d)
PY
else
    git archive "$candidate_commit" | tar -x -C "$check_dir/candidate"
fi

# 1. ty baseline-diff check
cp "$check_dir/candidate/ty.toml" "$check_dir/base/ty.toml"
baseline="$check_dir/baseline.json"
printf '[ty] Generating baseline from %s\n' "$base_commit"
(
    cd "$check_dir/base"
    ty check --baseline "$baseline" --update-baseline
)
printf '[ty] Checking %s for new diagnostics\n' "$candidate_commit"
(
    cd "$check_dir/candidate"
    ty check --baseline "$baseline" --output-format concise
)

# 2. ruff baseline-diff check (runs when ruff is installed; required if FLEXKV_REQUIRE_RUFF=1)
if command -v ruff >/dev/null 2>&1; then
    cp "$check_dir/candidate/pyproject.toml" "$check_dir/base/pyproject.toml"
    ruff_cache="$check_dir/ruff_cache"
    printf '[ruff] Comparing diagnostics (%s -> %s)\n' "$base_commit" "$candidate_commit"
    base_json="$check_dir/ruff_base.json"
    cand_json="$check_dir/ruff_cand.json"
    (
        cd "$check_dir/base"
        ruff check --cache-dir "$ruff_cache" --output-format json flexkv scripts/ci || true
    ) > "$base_json"
    (
        cd "$check_dir/candidate"
        ruff check --cache-dir "$ruff_cache" --output-format json flexkv scripts/ci || true
    ) > "$cand_json"
    python3 - "$base_json" "$cand_json" <<'PY'
from collections import Counter
import json, sys

def load_counts(path):
    raw = open(path, encoding="utf-8").read().strip()
    if not raw:
        return Counter(), []
    items = json.loads(raw)
    counts = Counter()
    for it in items:
        rel = it.get("filename", "")
        for marker in ("/base/", "/candidate/"):
            if marker in rel:
                rel = rel.split(marker, 1)[1]
                break
        counts[(rel, it.get("code", ""))] += 1
    return counts, items

base_counts, _ = load_counts(sys.argv[1])
cand_counts, cand_items = load_counts(sys.argv[2])

regressions = []
for key, cand_n in sorted(cand_counts.items()):
    base_n = base_counts.get(key, 0)
    if cand_n > base_n:
        regressions.append((key[0], key[1], base_n, cand_n))

if regressions:
    print(f"[ruff] FAILED: {len(regressions)} new ruff diagnostic bucket(s) introduced:")
    reg_keys = {(f, c) for f, c, _, _ in regressions}
    for f, c, b, n in regressions:
        print(f"  + {f} [{c}]: {b} -> {n}")
    print("\nDetails:")
    shown = 0
    for it in cand_items:
        rel = it.get("filename", "")
        if "/candidate/" in rel:
            rel = rel.split("/candidate/", 1)[1]
        if (rel, it.get("code", "")) in reg_keys:
            loc = it.get("location", {})
            print(f"  {rel}:{loc.get('row', '?')}:{loc.get('column', '?')}: {it.get('code')} {it.get('message')}")
            shown += 1
            if shown >= 40:
                print("  ... (truncated)")
                break
    sys.exit(1)

print(f"[ruff] OK (0 new diagnostics; baseline total={sum(base_counts.values())}, candidate total={sum(cand_counts.values())})")
PY
elif [[ "${FLEXKV_REQUIRE_RUFF:-0}" == "1" ]]; then
    printf '[ruff] ERROR: ruff is required (FLEXKV_REQUIRE_RUFF=1) but not installed\n' >&2
    exit 1
else
    printf '[ruff] SKIPPED: ruff not found in PATH\n'
fi
