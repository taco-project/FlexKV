"""CPU-only contracts for process-synchronized config switches."""

import __future__
import ast
import os
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
SWITCH_ENV = ("FLEXKV_ENABLE_LAYERWISE_TRANSFER", "FLEXKV_REGION_BATCH")


def _apply_overrides():
    tree = ast.parse((ROOT / "flexkv/common/config.py").read_text())
    func = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == "update_default_config_from_user_config")
    start = next(i for i, node in enumerate(func.body) if isinstance(node, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "env_synced_switches" for t in node.targets))
    apply = ast.FunctionDef(name="apply", args=ast.arguments(
        posonlyargs=[], args=[ast.arg("user_config")], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=func.body[start:], decorator_list=[], returns=None, type_params=[])
    module = ast.fix_missing_locations(ast.Module(body=[apply], type_ignores=[]))
    global_config = SimpleNamespace(enable_layerwise_transfer=False, region_batch=True,
                                    use_ce_transfer_h2d=False)
    logger = Mock()
    namespace = dict(os=os, Enum=Enum, GLOBAL_CONFIG_FROM_ENV=global_config, flexkv_logger=logger)
    exec(compile(module, "config.py", "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace["apply"], global_config, logger


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (*SWITCH_ENV, "FLEXKV_USE_CE_TRANSFER_H2D"):
        monkeypatch.delenv(name, raising=False)


def test_only_region_config_is_written_back_for_spawned_processes():
    apply, global_config, _ = _apply_overrides()
    apply(SimpleNamespace(override_enable_layerwise_transfer=True, override_region_batch=False,
                          override_use_ce_transfer_h2d=True))
    assert global_config.enable_layerwise_transfer is False
    assert "FLEXKV_ENABLE_LAYERWISE_TRANSFER" not in os.environ
    assert global_config.region_batch is False
    assert os.environ["FLEXKV_REGION_BATCH"] == "0"
    # Other overrides keep the original in-process-only behaviour.
    assert global_config.use_ce_transfer_h2d is True
    assert "FLEXKV_USE_CE_TRANSFER_H2D" not in os.environ


@pytest.mark.parametrize("env_value", [None, "0", "1"])
@pytest.mark.parametrize("file_value", [True, False, "invalid"])
def test_layerwise_is_env_only(monkeypatch, env_value, file_value):
    if env_value is not None:
        monkeypatch.setenv("FLEXKV_ENABLE_LAYERWISE_TRANSFER", env_value)
    apply, global_config, _ = _apply_overrides()
    apply(SimpleNamespace(override_enable_layerwise_transfer=file_value))
    assert global_config.enable_layerwise_transfer is (env_value == "1")
    assert os.environ.get("FLEXKV_ENABLE_LAYERWISE_TRANSFER") == env_value


def test_explicit_region_env_wins_over_config_file_with_warning(monkeypatch):
    monkeypatch.setenv("FLEXKV_REGION_BATCH", "1")
    apply, global_config, logger = _apply_overrides()
    apply(SimpleNamespace(override_region_batch=False))
    assert global_config.region_batch is True
    assert os.environ["FLEXKV_REGION_BATCH"] == "1"
    assert "FLEXKV_REGION_BATCH" in logger.warning.call_args.args[0]
