from pathlib import Path
import shutil
import subprocess

import pytest


def test_native_failure_cancel_and_drain_state_machine(tmp_path):
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('requires a C++17 compiler')
    root = Path(__file__).parents[1]
    binary = tmp_path / 'hsa-state'
    subprocess.run([compiler, '-std=c++17', '-O2', '-pthread', '-Wall', '-Wextra',
                    '-Werror', '-I', str(root / 'csrc'),
                    str(root / 'tests/cpp/test_layerwise_hsa_state.cpp'),
                    '-o', str(binary)], check=True)
    result = subprocess.run([str(binary)], check=True, capture_output=True, text=True,
                            timeout=15)
    assert '9 HSA state-machine scenarios passed' in result.stdout
