"""Portable weight-generation identity for persisted KV. Used only at startup."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path


_HASH_VERSION = 2  # Recompute existing memos when the sampling scheme changes.
_FULL_HASH_LIMIT = 64 << 20
_SAMPLE_WINDOW = 1 << 20
_SAMPLE_COUNT = 32
_MAX_HEADER_BYTES = 16 << 20
_MUTABLE_REVISIONS = {"main", "master", "head", "latest", "default", "dev", "nightly", "beta", "release"}


class CanonicalModelIdentityError(ValueError):
    """A canonical model ID needs a weight generation or checkpoint revision."""


def resolve_canonical_model_identity(
    model_path: str | None,
    revision: str | None,
    *,
    weights_digest_str: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve cache-key identity after digesting weights at the original path."""
    canonical = os.getenv("FLEXKV_CANONICAL_MODEL_ID", "").strip()
    if not canonical:
        return model_path, revision
    checkpoint = os.getenv("FLEXKV_CANONICAL_MODEL_REVISION", "").strip() or (revision or "").strip()
    revision_name = checkpoint.casefold()
    if not weights_digest_str and (
        not checkpoint
        or revision_name in _MUTABLE_REVISIONS
        or revision_name.startswith(("refs/heads/", "refs/remotes/", "origin/"))
    ):
        raise CanonicalModelIdentityError(
            "FLEXKV_CANONICAL_MODEL_ID requires a weights digest or an immutable "
            "checkpoint revision. Set FLEXKV_CANONICAL_MODEL_REVISION to a unique "
            "value for these weights or supply the model revision."
        )
    return canonical, checkpoint or None


def _sha256(path):
    with path.open("rb") as source:
        return _hash_source(source, path.suffix, os.fstat(source.fileno()).st_size)


def _hash_source(source, suffix, size):
    digest = hashlib.sha256()
    digest.update(size.to_bytes(8, "little"))
    if size <= _FULL_HASH_LIMIT:
        for block in iter(lambda: source.read(4 << 20), b""):
            digest.update(block)
    else:
        if suffix == ".safetensors" and size > 8:
            header_size = source.read(8)
            header_len = int.from_bytes(header_size, "little")
            digest.update(header_size)
            digest.update(source.read(min(header_len, _MAX_HEADER_BYTES)))
        span = size - _SAMPLE_WINDOW
        for idx in range(_SAMPLE_COUNT):
            offset = (span * idx) // (_SAMPLE_COUNT - 1)
            source.seek(offset)
            digest.update(offset.to_bytes(8, "little"))
            digest.update(source.read(_SAMPLE_WINDOW))
    return digest.hexdigest()


def _signature(stat):
    return [_HASH_VERSION, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _shard_digest(path):
    # A flat checkpoint need not have a content-addressed index. In particular
    # replacing a shard may preserve both its filename and size. Hash its bytes
    # once per node and generation; ranks share the memo via the file lock.
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "flexkv/weight-digests"
    try:
        root.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(os.fsencode(path.resolve())).hexdigest()
        memo = (root / key).open("a+")
    except OSError:
        return _sha256(path)
    with memo, path.open("rb") as source:
        fcntl.flock(memo, fcntl.LOCK_EX)
        # Lustre path metadata may be stale until open. Hash the same inode
        # that supplied the memo signature and reject edits or replacement.
        stat = os.fstat(source.fileno())
        signature = _signature(stat)
        memo.seek(0)
        try:
            saved, digest = json.load(memo)
            if (saved == signature and isinstance(digest, str) and len(digest) == 64
                    and _signature(path.stat()) == signature):
                return digest
        except (ValueError, TypeError):
            pass
        digest = _hash_source(source, path.suffix, stat.st_size)
        if _signature(os.fstat(source.fileno())) != signature or _signature(path.stat()) != signature:
            raise RuntimeError(f"Weight shard changed during fingerprinting: {path}")
        memo.seek(0)
        memo.truncate()
        json.dump([signature, digest], memo)
        memo.flush()
        return digest


def weights_digest(model_path, *, draft=False):
    override = os.getenv("SGLANG_DRAFT_MODEL_WEIGHTS_DIGEST" if draft else "SGLANG_MODEL_WEIGHTS_DIGEST")
    if override and override.strip():
        return override.strip()
    if not model_path or not Path(model_path).is_dir():
        return None
    root = Path(model_path)
    manifest = {}
    shards = set()
    for index in sorted(root.glob("*.index.json")):
        data = index.read_bytes()
        manifest[index.name] = hashlib.sha256(data).hexdigest()
        shards.update((json.loads(data).get("weight_map") or {}).values())
    config = root / "config.json"
    if config.is_file():
        manifest[config.name] = _sha256(config)
    for pattern in ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf"):
        shards.update(p.name for p in root.glob(pattern))
    if not draft and not shards and os.getenv("FLEXKV_CANONICAL_MODEL_ID", "").strip():
        # Metadata alone does not identify which weights a canonical ID refers to.
        return None
    for name in sorted(shards):
        manifest[name] = _shard_digest(root / name)
    if not manifest:
        raise ValueError(f"No checkpoint metadata found in {root}. Set an explicit weights digest.")
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def draft_cache_identity(identity):
    """Bind the raw target and draft weight generations before fingerprinting their layout."""
    identity = dict(identity)
    for field, key, is_draft in (
        ("model_path", "weights_digest", False),
        ("speculative_draft_model_path", "draft_weights_digest", True),
    ):
        generation = weights_digest(identity.get(field), draft=is_draft)
        if generation is not None:
            identity[key] = generation
    if "model_path" in identity:
        model_path, revision = resolve_canonical_model_identity(
            identity["model_path"],
            identity.get("revision"),
            weights_digest_str=identity.get("weights_digest"),
        )
        if model_path != identity["model_path"] or revision != identity.get("revision"):
            identity.update(model_path=model_path, revision=revision)
    return identity
