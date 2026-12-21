"""Test layers are directories: ``unit/`` runs on CPU in CI, ``gpu/`` needs a
GPU, ``optional/`` needs an optional build or an external service. The marker
follows the directory, so ``pytest tests/unit`` and ``-m gpu`` agree."""
import pathlib

import pytest

_ROOT = pathlib.Path(__file__).parent
_LAYERS = ("unit", "gpu", "optional")


def pytest_collection_modifyitems(config, items):
    for item in items:
        try:
            layer = pathlib.Path(item.fspath).relative_to(_ROOT).parts[0]
        except ValueError:
            continue
        if layer in _LAYERS:
            item.add_marker(getattr(pytest.mark, layer))
