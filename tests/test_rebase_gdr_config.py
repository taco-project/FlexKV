"""Core GDR configuration contracts; native-extension availability is mocked."""

import ast
import importlib.util
import logging
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def gdr_modules(monkeypatch):
    """Load only configuration/runtime policy, without importing CUDA or torch."""
    def install(name, module):
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, leaf = name.rpartition(".")
        if parent:
            monkeypatch.setattr(sys.modules[parent], leaf, module, raising=False)
        return module

    for name in ("flexkv", "flexkv.common", "flexkv.transfer"):
        package = ModuleType(name)
        package.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        install(name, package)
    native = install("flexkv.c_ext", ModuleType("flexkv.c_ext"))
    native.gdr_compiled = lambda: False
    debug = install("flexkv.common.debug", ModuleType("flexkv.common.debug"))
    debug.flexkv_logger = logging.getLogger("flexkv-gdr-contract")
    put_trace = install("flexkv.transfer.put_trace", ModuleType("flexkv.transfer.put_trace"))
    put_trace.mark = Mock()
    loaded = {}
    for name in ("flexkv.common.platform", "flexkv.common.gdr_config",
                 "flexkv.transfer.gdr_owner", "flexkv.transfer.gdr_runtime"):
        spec = importlib.util.spec_from_file_location(
            name, ROOT.joinpath(*name.split(".")).with_suffix(".py"))
        module = install(name, importlib.util.module_from_spec(spec))
        spec.loader.exec_module(module)
        loaded[name] = module
    monkeypatch.setattr(loaded["flexkv.common.platform"], "kernel_transfer_built", lambda: True)
    monkeypatch.delenv("FLEXKV_GDR_CONFIG", raising=False)
    return SimpleNamespace(config=loaded["flexkv.common.gdr_config"],
                           runtime=loaded["flexkv.transfer.gdr_runtime"])


@pytest.fixture
def build_selection():
    """Evaluate setup's option block only; never import setup or invoke a build."""
    tree = ast.parse((ROOT / "setup.py").read_text())
    build_bool = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                      and node.name == "_build_bool")
    start = next(index for index, node in enumerate(tree.body)
                 if isinstance(node, ast.Assign) and any(
                     isinstance(target, ast.Name) and target.id == "enable_gdr"
                     for target in node.targets))
    end = next(index for index in range(start, len(tree.body))
               if isinstance(tree.body[index], ast.Expr)
               and isinstance(tree.body[index].value, ast.Call)
               and isinstance(tree.body[index].value.func, ast.Name)
               and tree.body[index].value.func.id == "print")
    code = compile(ast.Module(body=[build_bool, *tree.body[start:end]], type_ignores=[]),
                   "setup.py", "exec")

    def select(kernel, environment):
        scope = dict(os=SimpleNamespace(environ=environment),
                     enable_kernel_transfer=kernel, enable_gds=False, enable_nvcomp=False)
        exec(code, scope)
        return scope["enable_gdr"], scope["gdr_backend"]

    return select


def test_disabled_defaults_do_not_configure_worker(gdr_modules):
    config = gdr_modules.config.publish_gdr_config(None)
    assert config["enabled"] is False
    assert config["use_dedicated_gdr_thread"] is False
    assert "FLEXKV_GDR_CONFIG" not in os.environ
    group = Mock()
    gdr_modules.runtime.configure_worker_gdr(
        SimpleNamespace(_gdr_config=config, region_batch=group))
    group.configure_gdr.assert_not_called()


@pytest.mark.parametrize("kernel,backend", [(True, "native"), (False, "mapped")])
def test_build_backend_selection(build_selection, kernel, backend):
    assert build_selection(kernel, {}) == (False, backend)
    assert build_selection(kernel, {"FLEXKV_ENABLE_GDR": "1",
                                    "FLEXKV_GDR_BACKEND": backend}) == (True, backend)


@pytest.mark.parametrize("kernel,backend", [(False, "native"), (True, "mapped")])
def test_build_rejects_incompatible_backend(build_selection, kernel, backend):
    with pytest.raises(RuntimeError, match="GDR"):
        build_selection(kernel, {"FLEXKV_ENABLE_GDR": "1", "FLEXKV_GDR_BACKEND": backend})


def test_invalid_failure_policy_is_rejected(gdr_modules):
    with pytest.raises(ValueError, match="on_init_failure"):
        gdr_modules.config.parse_gdr_config(dict(h2d=dict(on_init_failure="ignore")))


@pytest.mark.parametrize("policy", ["original", "error"])
def test_missing_extension_obeys_failure_policy(gdr_modules, policy):
    config = gdr_modules.config.parse_gdr_config(dict(
        enabled=True, h2d=dict(path="gdr", on_init_failure=policy), d2h=dict(path="ce")))
    group = Mock()
    worker = SimpleNamespace(_gdr_config=config, region_batch=group)
    if policy == "error":
        with pytest.raises(RuntimeError, match="not built with GDR"):
            gdr_modules.runtime.configure_worker_gdr(worker)
        group.configure_gdr.assert_not_called()
    else:
        gdr_modules.runtime.configure_worker_gdr(worker)
        assert worker._gdr_config["h2d"]["path"] == "original"
        assert worker._gdr_config["d2h"]["path"] == "ce"
        group.configure_gdr.assert_called_once_with(worker._gdr_config)
        group.gdr_prepare_remote.assert_not_called()
