"""Check fresh-process transfer defaults and independent direction overrides."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("hip_version", [None, "7.14"])
@pytest.mark.parametrize("h2d,d2h,expected", [
    (None, None, [False, False]),
    ("1", None, [True, False]),
    (None, "1", [False, True]),
    ("1", "1", [True, True]),
    ("0", "0", [False, False]),
])
def test_transfer_backend_defaults_and_overrides(hip_version, h2d, d2h, expected):
    env = os.environ.copy()
    for name, value in (("FLEXKV_USE_CE_TRANSFER_H2D", h2d),
                        ("FLEXKV_USE_CE_TRANSFER_D2H", d2h)):
        env.pop(name, None)
        if value is not None:
            env[name] = value
    code = f"""
import json
import torch
# Load the installed runtime before simulating its marker for config parsing.
import flexkv.common.memory_handle
torch.version.hip = {hip_version!r}
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV as config
print(json.dumps([config.use_ce_transfer_h2d, config.use_ce_transfer_d2h]))
"""
    output = subprocess.check_output(
        [sys.executable, "-c", code], env=env, text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert json.loads(output.strip().splitlines()[-1]) == expected
