#!/usr/bin/env python3
"""Static integration & observability contract checks (Tier 0, zero GPU / zero external deps).

Guards against silent drift between:
  1. flexkv/integration/sglang/connector.py public contract methods;
  2. flexkv/integration/sglang/*.patch unified diff integrity & imported flexkv symbols;
  3. flexkv/metrics/ and flexkv/external/ observability & fault-injection exports.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re
import sys
from typing import Dict, List, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

REQUIRED_SGLANG_CONNECTOR_METHODS = {
    "lookup_kv",
    "retrieve_kv",
    "store_kv",
    "store_kv_many",
    "start_load_kv_layerwise",
    "flush_layerwise_loads",
    "drain_launched_loads",
    "release_pending",
    "sync_load_ready",
    "check_completed_stores",
    "wait_store",
    "prefetch_async",
    "cancel_prefetch",
    "register_layer_transfer_counter",
    "reset",
    "shutdown",
}

REQUIRED_OBSERVABILITY_EXPORTS: Dict[str, Set[str]] = {
    "flexkv/external/mooncake_fault_inject.py": {
        "inject_mooncake_fault",
        "is_mooncake_fault_inject_enabled",
        "reset_mooncake_fault_rng",
    },
    "flexkv/integration/sglang/layer_split.py": {
        "LayerSplitRegistration",
        "build_layer_split_registration",
    },
}

_IMPORT_RE = re.compile(r"^\+\s*from\s+(flexkv(?:\.[A-Za-z0-9_]+)+)\s+import\s+(.+)$")


def _module_file(module_name: str) -> pathlib.Path | None:
    rel = pathlib.Path(*module_name.split("."))
    py = REPO_ROOT / f"{rel}.py"
    if py.is_file():
        return py
    init_py = REPO_ROOT / rel / "__init__.py"
    if init_py.is_file():
        return init_py
    return None


def _defined_symbols(py_file: pathlib.Path) -> Set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    symbols: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    symbols.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                symbols.add(alias.asname or alias.name)
    return symbols


def check_sglang_connector_surface() -> List[str]:
    errors: List[str] = []
    connector_path = REPO_ROOT / "flexkv/integration/sglang/connector.py"
    if not connector_path.is_file():
        return [f"Missing {connector_path}"]
    tree = ast.parse(connector_path.read_text(encoding="utf-8"), filename=str(connector_path))
    methods: Set[str] = set()
    found_cls = False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "FlexKVConnector":
            found_cls = True
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.add(item.name)
    if not found_cls:
        return ["Class FlexKVConnector not found in flexkv/integration/sglang/connector.py"]
    missing = sorted(REQUIRED_SGLANG_CONNECTOR_METHODS - methods)
    if missing:
        errors.append(f"FlexKVConnector missing required public contract methods: {missing}")
    return errors


def check_sglang_patches() -> Tuple[List[str], int, int]:
    errors: List[str] = []
    patch_dir = REPO_ROOT / "flexkv/integration/sglang"
    patches = sorted(patch_dir.glob("*.patch"))
    if not patches:
        return ["No SGLang .patch files found under flexkv/integration/sglang/"], 0, 0

    checked_symbols = 0
    for patch_path in patches:
        text = patch_path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        has_hunk = any(line.startswith("@@ ") for line in lines)
        has_headers = any(line.startswith("--- ") for line in lines) and any(
            line.startswith("+++ ") for line in lines
        )
        if not (has_hunk and has_headers):
            errors.append(f"{patch_path.name}: invalid unified diff (missing ---/+++/@@ headers)")
            continue
        for lineno, line in enumerate(lines, 1):
            if line.startswith(("<<<<<<< ", ">>>>>>> ")):
                errors.append(f"{patch_path.name}:{lineno}: unresolved merge conflict marker")
            match = _IMPORT_RE.match(line)
            if not match:
                continue
            mod_name, raw_names = match.group(1), match.group(2)
            # Strip trailing comments or opening paren for single-line imports.
            raw_names = raw_names.split("#", 1)[0].strip()
            if raw_names.startswith("("):
                continue
            mod_file = _module_file(mod_name)
            if mod_file is None:
                errors.append(f"{patch_path.name}:{lineno}: imported module `{mod_name}` not found")
                continue
            defined = _defined_symbols(mod_file)
            for part in raw_names.split(","):
                part = part.strip()
                if not part or part == "*":
                    continue
                sym = part.split(" as ", 1)[0].strip()
                checked_symbols += 1
                if sym not in defined:
                    errors.append(
                        f"{patch_path.name}:{lineno}: symbol `{sym}` not found in `{mod_name}` ({mod_file.name})"
                    )
    return errors, len(patches), checked_symbols


def check_observability_exports() -> List[str]:
    errors: List[str] = []
    for rel, required in REQUIRED_OBSERVABILITY_EXPORTS.items():
        path = REPO_ROOT / rel
        if not path.is_file():
            errors.append(f"Missing observability/contract module: {rel}")
            continue
        defined = _defined_symbols(path)
        missing = sorted(required - defined)
        if missing:
            errors.append(f"{rel}: missing required exports {missing}")
    return errors


def main() -> int:
    errors: List[str] = []
    errors.extend(check_sglang_connector_surface())
    patch_errors, patch_count, symbol_count = check_sglang_patches()
    errors.extend(patch_errors)
    errors.extend(check_observability_exports())

    summary = {
        "status": "passed" if not errors else "failed",
        "sglang_connector_methods_checked": len(REQUIRED_SGLANG_CONNECTOR_METHODS),
        "sglang_patches_checked": patch_count,
        "patch_imported_symbols_checked": symbol_count,
        "errors": errors,
    }
    if "--json" in sys.argv:
        print(json.dumps(summary, indent=2))
    else:
        if errors:
            print(f"[contracts] FAILED ({len(errors)} violation(s)):")
            for err in errors:
                print(f"  - {err}")
        else:
            print(
                f"[contracts] OK (connector={len(REQUIRED_SGLANG_CONNECTOR_METHODS)} methods, "
                f"patches={patch_count}, patch_symbols={symbol_count})"
            )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
