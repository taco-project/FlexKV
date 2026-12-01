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
    for name in ("FLEXKV_ENABLE_KERNEL_TRANSFER", "FLEXKV_ENABLE_NVTX"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", "")
    flags = _build_capabilities()
    assert flags["enable_kernel_transfer"] is True
    assert flags["enable_nvtx"] is True


def test_host_only_build_disables_kernels_and_nvtx(monkeypatch):
    monkeypatch.setenv("FLEXKV_ENABLE_KERNEL_TRANSFER", "0")
    monkeypatch.delenv("FLEXKV_ENABLE_NVTX", raising=False)
    flags = _build_capabilities()
    assert flags["enable_kernel_transfer"] is False
    assert flags["enable_nvtx"] is False


def _cythonized_sources():
    module = ast.parse((ROOT / "setup.py").read_text())
    lists = {}
    for node in ast.walk(module):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("python_files", "excluded_files")):
            lists[node.targets[0].id] = ast.literal_eval(node.value)
    included = {path for pattern in lists["python_files"] for path in ROOT.glob(pattern)}
    excluded = {path for pattern in lists["excluded_files"] for path in ROOT.glob(pattern)}
    return sorted(included - excluded)


def test_cythonized_modules_have_no_negative_integer_subscripts():
    directives = (ROOT / "setup.py").read_text()
    assert '"wraparound": False' in directives
    sources = _cythonized_sources()
    assert any(path.name == "connector.py" for path in sources)
    assert any(path.name == "kvtask.py" for path in sources)
    offenders = []
    for path in sources:
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.UnaryOp)
                    and isinstance(node.slice.op, ast.USub)):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}: {ast.unparse(node)}")
    assert offenders == []
