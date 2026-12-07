from types import SimpleNamespace

import pytest

from flexkv.integration.sglang.dsv41_decode_l3_common import full_cache_identity
from flexkv.integration.sglang.weights_identity import CanonicalModelIdentityError


@pytest.fixture
def canonical(monkeypatch):
    monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_ID", "shared")
    monkeypatch.delenv("FLEXKV_CANONICAL_MODEL_REVISION", raising=False)
    monkeypatch.delenv("SGLANG_MODEL_WEIGHTS_DIGEST", raising=False)

    def identity(path, revision, digest=None):
        return full_cache_identity(
            [], "fp8_e4m3", SimpleNamespace(model_path=path, revision=revision),
            weights_digest_str=digest,
        )

    return identity


@pytest.mark.parametrize("revision", [
    "main", "MASTER", "HEAD", "Latest", "default", "dev", "nightly", "beta", "release",
    "refs/heads/experiment", "origin/main",
])
@pytest.mark.parametrize("explicit", [False, True])
def test_mutable_canonical_revision_requires_digest(canonical, monkeypatch, revision, explicit):
    if explicit:
        monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_REVISION", revision)
    with pytest.raises(CanonicalModelIdentityError, match="immutable"):
        canonical("model/a", revision)
    assert canonical("model/a", revision, "generation-a") != canonical("model/b", revision, "generation-b")


def test_explicit_checkpoint_overrides_loader_revision(canonical, monkeypatch):
    monkeypatch.setenv("FLEXKV_CANONICAL_MODEL_REVISION", "checkpoint-42")
    for digest in (None, "generation-a"):
        assert canonical("model/a", "main", digest) == canonical("model/b", None, digest)
    assert canonical("model/a", "main", "generation-a") != canonical("model/b", None, "generation-b")


def test_checkpoint_metadata_without_weights_does_not_back_mutable_revision(canonical, tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(CanonicalModelIdentityError, match="immutable"):
        canonical(str(tmp_path), "main")
    assert canonical(str(tmp_path), "a" * 40) == canonical("model/b", "a" * 40)
