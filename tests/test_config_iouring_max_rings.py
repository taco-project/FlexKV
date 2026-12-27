"""FLEXKV_IOURING_MAX_RINGS must reach the config namespace and the tracer.

GLOBAL_CONFIG_FROM_ENV is built at import time, so the env override is checked
in a subprocess where the variable is set before ``flexkv`` is imported.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV

_READ_CONFIG = (
    "from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV as c;"
    "print(c.iouring_max_rings)"
)

_WRITE_TRACE = (
    "from flexkv.common.config import CacheConfig, ModelConfig;"
    "from flexkv.common.tracer import FlexKVTracer;"
    "tracer = FlexKVTracer();"
    "tracer.trace_config("
    "ModelConfig(num_layers=1, num_kv_heads=1, head_size=128, kv_dim=2),"
    "CacheConfig());"
    "tracer.flush()"
)


def _run_in_subprocess(code: str, env_extra: dict[str, str]) -> str:
    env = dict(os.environ)
    env.pop("FLEXKV_IOURING_MAX_RINGS", None)
    env.update(env_extra)
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout.strip()


def test_iouring_max_rings_defaults_to_auto() -> None:
    assert GLOBAL_CONFIG_FROM_ENV.iouring_max_rings == 0
    assert _run_in_subprocess(_READ_CONFIG, {}) == "0"


def test_iouring_max_rings_reads_env() -> None:
    assert _run_in_subprocess(_READ_CONFIG, {"FLEXKV_IOURING_MAX_RINGS": "7"}) == "7"


def test_tracer_header_records_iouring_max_rings(tmp_path) -> None:
    trace_path = tmp_path / "flexkv_trace.log"
    _run_in_subprocess(_WRITE_TRACE, {
        "FLEXKV_ENABLE_TRACE": "1",
        "FLEXKV_TRACE_FILE_PATH": str(trace_path),
        "FLEXKV_IOURING_MAX_RINGS": "7",
    })

    records = [
        json.loads(line) for line in
        trace_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    config_records = [r for r in records if r.get("event_type") == "config"]
    assert config_records, f"no config record in {trace_path}"
    assert config_records[0]["data"]["global_config"]["iouring_max_rings"] == 7
