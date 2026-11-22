"""Native constructor configuration without importing or wrapping SGLang."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from flexkv.integration.sglang.l2_config import (
    FLASH_DEFAULTS,
    Switch,
    configuration,
    uses_mooncake_prefetch,
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith("FLEXKV_L2_") or name == "FLEXKV_MOONCAKE_ASYNC_STORE_LOOKUP":
            monkeypatch.delenv(name)


def test_configuration_is_read_only_and_has_no_implicit_profile():
    before = dict(os.environ)
    assert not any(configuration().values())
    assert dict(os.environ) == before


def test_flash_profile_selects_accepted_features_without_mutating_environment(
    monkeypatch,
):
    monkeypatch.setenv("FLEXKV_L2_PROFILE", "dsv41")
    before = dict(os.environ)
    assert configuration() == {k: v == "1" for k, v in FLASH_DEFAULTS.items()}
    assert dict(os.environ) == before


def test_glm52_does_not_enable_flash_task_or_allocator_features(monkeypatch):
    monkeypatch.setenv("FLEXKV_L2_PROFILE", "glm52")
    assert not any(configuration().values())


@pytest.mark.parametrize("value", ["", "perhaps", "2", "/tmp/flag"])
def test_invalid_feature_values_are_rejected(monkeypatch, value):
    monkeypatch.setenv("FLEXKV_L2_CPU_SLOT", value)
    with pytest.raises(ValueError, match="boolean"):
        configuration()


def test_explicit_opt_out_is_honored(monkeypatch):
    monkeypatch.setenv("FLEXKV_L2_PROFILE", "dsv41")
    monkeypatch.setenv("FLEXKV_L2_ASYNC_RUNTIME", "0")
    values = configuration()
    assert not values["FLEXKV_L2_ASYNC_RUNTIME"]
    assert not values["FLEXKV_L2_ASYNC_STORE"]
    assert not values["FLEXKV_L2_ASYNC_BATCH_ENQUEUE"]


def test_mooncake_lookup_explicitly_selects_store_receipts(monkeypatch):
    monkeypatch.setenv("FLEXKV_L2_PROFILE", "dsv41")
    monkeypatch.setenv("FLEXKV_MOONCAKE_ASYNC_STORE_LOOKUP", "1")
    cache_config = NS(use_mooncake_store_backend=True, enable_chunked_prefetch=True)
    values = configuration(cache_config)
    assert values["FLEXKV_MOONCAKE_ASYNC_STORE_LOOKUP"]
    assert values["FLEXKV_L2_ASYNC_STORE"]
    assert values["FLEXKV_L2_ASYNC_BATCH_ENQUEUE"]
    assert not values["FLEXKV_L2_ASYNC_RUNTIME"]


@pytest.mark.parametrize("explicit_runtime_opt_in", [False, True])
def test_mooncake_chunked_prefetch_uses_its_own_owner(monkeypatch, explicit_runtime_opt_in):
    monkeypatch.setenv("FLEXKV_L2_PROFILE", "dsv41")
    if explicit_runtime_opt_in:
        monkeypatch.setenv("FLEXKV_L2_ASYNC_RUNTIME", "1")
    before = dict(os.environ)
    expected = configuration()
    cache_config = NS(use_mooncake_store_backend=True, enable_chunked_prefetch=True)
    expected.update(
        FLEXKV_L2_ASYNC_RUNTIME=False,
        FLEXKV_L2_ASYNC_STORE=False,
        FLEXKV_L2_ASYNC_BATCH_ENQUEUE=False,
    )
    assert configuration(cache_config) == expected
    assert dict(os.environ) == before


def engine_class():
    path = Path(__file__).resolve().parents[2] / "flexkv/kvtask.py"
    root = ast.parse(path.read_text())
    cls = next(
        n for n in root.body if isinstance(n, ast.ClassDef) and n.name == "KVTaskEngine"
    )
    start = next(n for n in cls.body if getattr(n, "name", None) == "start")
    node = ast.ClassDef(
        name="Engine",
        bases=[ast.Name(id="Base", ctx=ast.Load())],
        keywords=[],
        body=[start],
        decorator_list=[],
    )

    class Base:
        def start(self):
            self.started = True

    scope = {"Base": Base, "Switch": Switch, "uses_mooncake_prefetch": uses_mooncake_prefetch}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
            str(path),
            "exec",
        ),
        scope,
    )
    return scope["Engine"]


@pytest.mark.parametrize(
    "field", ["enable_remote", "enable_ssd", "use_mooncake_store_backend"]
)
def test_real_engine_start_rejects_l3_before_worker_allocation(monkeypatch, field):
    monkeypatch.setenv("FLEXKV_L2_PROFILE", "dsv41")
    e = engine_class()()
    e.cache_config = NS(**{field: True})
    e.started = False
    with pytest.raises(RuntimeError, match="CPU-only L2"):
        e.start()
    assert not e.started


def test_real_engine_start_selects_and_stops_the_native_cpu_owner(monkeypatch):
    monkeypatch.setenv("FLEXKV_L2_PROFILE", "dsv41")
    e = engine_class()()
    e.cache_config = NS()
    e._runtime = None
    e.transfer_handles = []
    e.start()
    try:
        assert e.started
        assert e._runtime.call(lambda: 42) == 42
        assert e._runtime.submit(lambda: 43).result(2) == 43
    finally:
        e._runtime.stop()
