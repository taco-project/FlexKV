#!/usr/bin/env python3
"""Static integration & observability contract checks (Tier 0, zero GPU / zero external deps).

Guards against silent drift between:
  1. flexkv/integration/sglang/connector.py public methods and caller argument shapes;
  2. flexkv/integration/sglang/*.patch unified diff integrity & imported flexkv symbols;
  3. flexkv/metrics/ and flexkv/external/ observability & fault-injection exports.
"""

from __future__ import annotations

import ast
from inspect import Parameter, Signature
import json
import pathlib
import re
import sys
from typing import Dict, List, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

# Each pair describes a caller's positional count (excluding self) and its keywords.
# Keep minimal calls as well as the forms used by the chunked prefetch patches and
# the lookup, store and layerwise callers covered by tests/test_sglang_*.py.
SGLANG_CONNECTOR_CALLS = {
    "lookup_kv": (
        (2, ()),
        (2, ("rid", "sglang_req_id", "namespace", "cpu_only", "release_prefetch_result")),
    ),
    "retrieve_kv": ((2, ()),),
    "store_kv": (
        (3, ()),
        (3, ("sglang_req_id", "namespace")),
        (3, ("owned_cpu_snapshot", "swa_indices", "prepared_remote_match")),
    ),
    "store_kv_many": ((1, ()),),
    "start_load_kv_layerwise": ((2, ()), (2, ("defer_launch",))),
    "flush_layerwise_loads": ((1, ()),),
    "drain_launched_loads": ((0, ()), (0, ("threshold",))),
    "release_pending": ((1, ()),),
    "sync_load_ready": ((1, ()),),
    "check_completed_stores": ((0, ()),),
    "wait_store": ((1, ()), (1, ("timeout",))),
    "prefetch_async": (
        (2, ()),
        (2, ("sglang_req_id",)),
        (2, ("sglang_req_id", "candidate_start_token")),
        (2, ("namespace",)),
    ),
    "pop_prefetch_loaded_span": ((1, ()),),
    "cancel_prefetch": ((1, ()),),
    "register_layer_transfer_counter": ((1, ()),),
    "reset": ((0, ()),),
    "shutdown": ((0, ()),),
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


def _signature_from_ast(args: ast.arguments) -> Signature:
    """Recover argument binding rules without importing FlexKV or evaluating defaults."""
    positional = args.posonlyargs + args.args
    defaults_start = len(positional) - len(args.defaults)
    parameters = [
        Parameter(
            arg.arg,
            Parameter.POSITIONAL_ONLY if index < len(args.posonlyargs) else Parameter.POSITIONAL_OR_KEYWORD,
            default=Parameter.empty if index < defaults_start else None,
        )
        for index, arg in enumerate(positional)
    ]
    if args.vararg:
        parameters.append(Parameter(args.vararg.arg, Parameter.VAR_POSITIONAL))
    parameters.extend(
        Parameter(arg.arg, Parameter.KEYWORD_ONLY, default=Parameter.empty if args.kw_defaults[index] is None else None)
        for index, arg in enumerate(args.kwonlyargs)
    )
    if args.kwarg:
        parameters.append(Parameter(args.kwarg.arg, Parameter.VAR_KEYWORD))
    return Signature(parameters)


def check_sglang_connector_surface(connector_path: pathlib.Path) -> List[str]:
    errors: List[str] = []
    if not connector_path.is_file():
        return [f"Missing {connector_path}"]
    tree = ast.parse(connector_path.read_text(encoding="utf-8"), filename=str(connector_path))
    connector = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FlexKVConnector"), None
    )
    if connector is None:
        return ["Class FlexKVConnector not found in flexkv/integration/sglang/connector.py"]
    methods = {
        method.name: method
        for method in connector.body
        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for name, call_patterns in SGLANG_CONNECTOR_CALLS.items():
        method = methods.get(name)
        if method is None:
            errors.append(f"FlexKVConnector missing required public contract method: {name}")
            continue
        if isinstance(method, ast.AsyncFunctionDef):
            errors.append(f"FlexKVConnector.{name} must support synchronous calls")
            continue
        signature = _signature_from_ast(method.args)
        for positional, keywords in call_patterns:
            try:
                signature.bind(*([None] * (positional + 1)), **dict.fromkeys(keywords))
            except TypeError as exc:
                call = ", ".join(["..."] * positional + [f"{key}=..." for key in keywords])
                errors.append(f"FlexKVConnector.{name}({call}) is incompatible: {exc}")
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
    errors.extend(check_sglang_connector_surface(REPO_ROOT / "flexkv/integration/sglang/connector.py"))
    patch_errors, patch_count, symbol_count = check_sglang_patches()
    errors.extend(patch_errors)
    errors.extend(check_observability_exports())

    summary = {
        "status": "passed" if not errors else "failed",
        "sglang_connector_methods_checked": len(SGLANG_CONNECTOR_CALLS),
        "sglang_connector_call_patterns_checked": sum(map(len, SGLANG_CONNECTOR_CALLS.values())),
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
                f"[contracts] OK (connector={summary['sglang_connector_methods_checked']} methods, "
                f"calls={summary['sglang_connector_call_patterns_checked']}, "
                f"patches={patch_count}, patch_symbols={symbol_count})"
            )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
