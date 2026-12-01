"""Source-level build regressions; these do not substitute native runtime tests."""

import ast
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _setup_function(name, **scope):
    module = ast.parse((ROOT / "setup.py").read_text())
    node = next(node for node in module.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {"os": os, "Path": Path, **scope}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "setup.py", "exec"), namespace)
    return namespace[name]


def _build_capabilities():
    module = ast.parse((ROOT / "setup.py").read_text())
    start = next(i for i, node in enumerate(module.body)
                 if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "enable_kernel_transfer"
                         for t in node.targets))
    end = next(i for i in range(start, len(module.body))
               if isinstance(module.body[i], ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "cpp_sources"
                       for t in module.body[i].targets))
    namespace = dict(os=os, _build_bool=_setup_function("_build_bool"),
                     enable_gds=False, enable_nvcomp=False)
    exec(compile(ast.Module(body=module.body[start:end], type_ignores=[]),
                 "setup.py", "exec"), namespace)
    return namespace


def test_default_build_keeps_native_capabilities(monkeypatch):
    for name in ("FLEXKV_ENABLE_KERNEL_TRANSFER", "FLEXKV_ENABLE_NVTX",
                 "FLEXKV_ENABLE_GDR", "FLEXKV_GDR_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", "")
    flags = _build_capabilities()
    assert flags["enable_kernel_transfer"] is True
    assert flags["enable_nvtx"] is True


def test_host_only_build_disables_kernels_and_nvtx(monkeypatch):
    monkeypatch.setenv("FLEXKV_ENABLE_KERNEL_TRANSFER", "0")
    for name in ("FLEXKV_ENABLE_NVTX", "FLEXKV_ENABLE_GDR", "FLEXKV_GDR_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    flags = _build_capabilities()
    assert flags["enable_kernel_transfer"] is False
    assert flags["enable_nvtx"] is False
