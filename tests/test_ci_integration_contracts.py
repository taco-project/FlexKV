import runpy
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]
CONNECTOR = ROOT / "flexkv/integration/sglang/connector.py"
CHECK_SURFACE = runpy.run_path(str(ROOT / "scripts/ci/check-integration-contracts.py"))[
    "check_sglang_connector_surface"
]


def test_repository_connector_accepts_ci_call_patterns():
    assert CHECK_SURFACE(CONNECTOR) == []


@pytest.mark.parametrize(
    ("signature", "invalid_call"),
    [
        ("self, rid: str, *, required: bool, timeout: float = 30.0", "wait_store(...)"),
        ("self, rid: str, duration: float = 30.0", "wait_store(..., timeout=...)"),
        ("self, rid: str, timeout: float = 30.0, /", "wait_store(..., timeout=...)"),
        ("self, rid: str, timeout: float = 30.0, *, extra: bool = False", None),
    ],
)
def test_wait_store_call_patterns_detect_signature_regressions(tmp_path, signature, invalid_call):
    candidate = tmp_path / CONNECTOR.name
    candidate.write_text(
        f"class FlexKVConnector:\n    def wait_store({signature}):\n        pass\n",
        encoding="utf-8",
    )

    errors = [error for error in CHECK_SURFACE(candidate) if error.startswith("FlexKVConnector.wait_store(")]
    if invalid_call is None:
        assert errors == []
    else:
        assert any(error.startswith(f"FlexKVConnector.{invalid_call} is incompatible:") for error in errors), errors
