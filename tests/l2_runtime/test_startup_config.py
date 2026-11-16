"""Startup contracts for the common wheel; no GPU or experiment files."""

import json
import os
from types import SimpleNamespace

import pytest

from flexkv.integration.sglang.l2_runtime.config import FLASH_DEFAULTS, Switch, configure
from flexkv.integration.sglang.l2_runtime.launch import detect_profile


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith("FLEXKV_L2_") or name == "FLEXKV_WHOLE_RESTORE_TAIL":
            monkeypatch.delenv(name)


def test_switch_snapshots_config_without_file_access(monkeypatch):
    monkeypatch.setenv("FLEXKV_L2_TEST", "1")
    value = Switch("FLEXKV_L2_TEST")
    monkeypatch.setenv("FLEXKV_L2_TEST", "0")
    assert value.exists() and not Switch("FLEXKV_L2_TEST").exists()


@pytest.mark.parametrize("value", ["", "perhaps", "2", "/tmp/flag"])
def test_boolean_rejects_paths_and_unknown_values(monkeypatch, value):
    monkeypatch.setenv("FLEXKV_L2_TEST", value)
    with pytest.raises(ValueError):
        Switch("FLEXKV_L2_TEST")


def test_glm52_keeps_flash_runtime_off():
    result = configure("glm52")
    assert not result["runtime_hooks"]
    assert result["whole_restore_tail"] == "1"
    assert not any(name in os.environ for name in FLASH_DEFAULTS)


def test_flash_preset_keeps_rejected_candidates_off():
    result = configure("dsv41")
    assert result["runtime_hooks"]
    assert all(os.environ[name] == value for name, value in FLASH_DEFAULTS.items())
    assert not Switch("FLEXKV_L2_CALLER_PRIORITY").exists()
    assert not Switch("FLEXKV_L2_GIL_SLICE").exists()
    assert not any("BENCHMARK" in name for name in result["features"])


def test_explicit_feature_override_is_kept(monkeypatch):
    monkeypatch.setenv("FLEXKV_L2_CPU_SLOT", "0")
    configure("dsv41")
    assert not Switch("FLEXKV_L2_CPU_SLOT").exists()


def test_bad_profile_is_rejected_before_hooks():
    with pytest.raises(ValueError):
        configure("unknown")


@pytest.mark.parametrize("model_type,expected", [("deepseek_v4", "dsv41"), ("hy4", "glm52")])
def test_launcher_reads_model_metadata(tmp_path, model_type, expected):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    assert detect_profile(["--model-path", str(tmp_path)]) == expected
    assert detect_profile(["--model-path=" + str(tmp_path)]) == expected


def test_launcher_does_not_guess_from_directory_name(tmp_path):
    with pytest.raises(ValueError):
        detect_profile(["--model-path", str(tmp_path / "deepseek-v4-name-only")])


def test_cache_contract_check_precedes_mutation():
    from flexkv.integration.sglang.l2_runtime.bootstrap import _cache

    class Cache:
        pass

    before = dict(Cache.__dict__)
    with pytest.raises(RuntimeError, match="paired SGLang"):
        _cache(SimpleNamespace(FlexKVHybridRadixCache=Cache))
    assert dict(Cache.__dict__) == before


@pytest.mark.parametrize("field", ["enable_remote", "enable_ssd", "use_mooncake_store_backend"])
def test_flash_l2_scope_is_checked_before_engine_start(monkeypatch, field):
    from flexkv.integration.sglang.l2_runtime.async_store import install_engine

    monkeypatch.setenv("FLEXKV_L2_ASYNC_RUNTIME", "1")
    started = []

    class Engine:
        cache_config = SimpleNamespace(**{field: True})

        def start(self):
            started.append(True)

        def shutdown(self):
            pass

        def _next_runtime_wakeup(self, poll):
            return poll

    install_engine(SimpleNamespace(KVTaskEngine=Engine))
    with pytest.raises(RuntimeError, match="CPU-only L2"):
        Engine().start()
    assert not started
