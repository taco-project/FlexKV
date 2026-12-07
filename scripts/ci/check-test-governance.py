#!/usr/bin/env python3
"""Deterministic test-suite governance gate (Tier 0, Lauren Tan L2 rule).

Prevents test drift and cross-test global state pollution:
  1. Verifies tests/ci_manifest.json stays 1:1 with tests/**/test_*.py on disk
     (no stale entries, no silently dropped new test files).
  2. Verifies newly added test files (relative to --base) declare an explicit
     pytest tier marker or are registered in tests/ci_manifest.json.
  3. Rejects unguarded top-level `sys.modules["flexkv..."] = ...` mutations in
     newly added or modified test files (must use monkeypatch or try/finally).
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import subprocess
import sys
from typing import Dict, List, Set

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "tests/ci_manifest.json"
VALID_TIERS = {
    "tier1_cpu",
    "tier1_cpu_isolated",
    "tier1_cpu_linux",
    "tier2_native_or_gpu",
    "tier2_mooncake",
    "tier2_vllm",
    "known_baseline_broken",
}
VALID_MARKERS = {
    "unit",
    "smoke",
    "state_machine",
    "linux_only",
    "native",
    "gpu",
    "e2e",
    "mooncake",
    "vllm",
}


def _changed_test_files(base_commit: str | None) -> List[str]:
    if not base_commit:
        return []
    try:
        out = subprocess.check_output(
            ["git", "diff", "--name-only", "--diff-filter=AM", base_commit, "--", "tests/"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        return []
    return [
        line.strip()
        for line in out.splitlines()
        if pathlib.Path(line).name.startswith("test_") and line.endswith(".py")
    ]


def _has_tier_marker(py_file: pathlib.Path) -> bool:
    text = py_file.read_text(encoding="utf-8", errors="ignore")
    return any(f"mark.{m}" in text for m in VALID_MARKERS)


def _has_unguarded_top_level_sys_modules_mutation(py_file: pathlib.Path) -> List[int]:
    """Detect top-level `sys.modules['flexkv...'] = ...` outside try/finally."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    bad_lines: List[int] = []

    def scan_stmts(stmts: List[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Try) and stmt.finalbody:
                # Guarded by try/finally restore block -> allowed.
                continue
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Attribute)
                        and isinstance(target.value.value, ast.Name)
                        and target.value.value.id == "sys"
                        and target.value.attr == "modules"
                        and isinstance(target.slice, ast.Constant)
                        and isinstance(target.slice.value, str)
                        and target.slice.value.startswith("flexkv")
                    ):
                        bad_lines.append(stmt.lineno)
            elif isinstance(stmt, ast.If):
                scan_stmts(stmt.body)
                scan_stmts(stmt.orelse)

    scan_stmts(tree.body)
    return bad_lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=None, help="Base commit for diff-scoped governance checks")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args()

    errors: List[str] = []
    warnings: List[str] = []

    if not MANIFEST_PATH.is_file():
        errors.append(f"Missing manifest: {MANIFEST_PATH}")
        manifest_tiers: Dict[str, List[str]] = {}
    else:
        raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest_tiers = raw.get("tiers", {})

    unknown_tiers = set(manifest_tiers.keys()) - VALID_TIERS
    if unknown_tiers:
        errors.append(f"Unknown tier keys in tests/ci_manifest.json: {sorted(unknown_tiers)}")

    seen: Dict[str, str] = {}
    for tier, files in manifest_tiers.items():
        for rel in files:
            if rel in seen:
                errors.append(f"Duplicate manifest entry `{rel}` in both `{seen[rel]}` and `{tier}`")
            seen[rel] = tier
            if not (REPO_ROOT / rel).is_file():
                errors.append(f"Stale manifest entry (file does not exist): `{rel}` in `{tier}`")

    disk_tests: Set[str] = {
        str(p.relative_to(REPO_ROOT)).replace("\\", "/")
        for p in (REPO_ROOT / "tests").rglob("test_*.py")
    }
    unregistered = sorted(disk_tests - set(seen.keys()))
    for rel in unregistered:
        if not _has_tier_marker(REPO_ROOT / rel):
            errors.append(
                f"Unclassified test file `{rel}`: add it to tests/ci_manifest.json "
                "and annotate with a pytest tier marker (e.g. pytestmark = pytest.mark.unit)"
            )
        else:
            errors.append(
                f"Test file `{rel}` has a pytest marker but is missing from tests/ci_manifest.json "
                "(register it so CI explicitly schedules or gates it)"
            )

    changed_tests = _changed_test_files(args.base)
    for rel in changed_tests:
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        if not _has_tier_marker(p):
            errors.append(
                f"Changed/added test `{rel}` lacks a pytest tier marker "
                f"(expected one of {sorted(VALID_MARKERS)})"
            )
        bad_lines = _has_unguarded_top_level_sys_modules_mutation(p)
        if bad_lines:
            errors.append(
                f"Changed/added test `{rel}` mutates sys.modules['flexkv...'] at module top level "
                f"(lines {bad_lines}) without try/finally; use monkeypatch or tests/flexkv_cpu_test_support.py"
            )

    summary = {
        "status": "passed" if not errors else "failed",
        "disk_test_files": len(disk_tests),
        "manifest_entries": len(seen),
        "tier_counts": {k: len(v) for k, v in sorted(manifest_tiers.items())},
        "changed_tests_checked": len(changed_tests),
        "warnings": warnings,
        "errors": errors,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        if errors:
            print(f"[governance] FAILED ({len(errors)} violation(s)):")
            for err in errors:
                print(f"  - {err}")
        else:
            print(
                f"[governance] OK ({len(disk_tests)} test files accounted for; "
                f"changed_checked={len(changed_tests)})"
            )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
