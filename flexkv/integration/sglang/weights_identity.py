"""Portable weight-generation identity for persisted KV. Used only at startup."""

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


def _sha256(path):
    digest = hashlib.sha256()
    size = path.stat().st_size
    digest.update(size.to_bytes(8, "little"))
    with path.open("rb") as source:
        if size <= _FULL_HASH_LIMIT:
            for block in iter(lambda: source.read(4 << 20), b""):
                digest.update(block)
        else:
            if path.suffix == ".safetensors" and size > 8:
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
    with memo:
        fcntl.flock(memo, fcntl.LOCK_EX)
        stat = path.stat()
        signature = [_HASH_VERSION, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        memo.seek(0)
        try:
            saved, digest = json.load(memo)
            if saved == signature and isinstance(digest, str) and len(digest) == 64:
                return digest
        except (ValueError, TypeError):
            pass
        digest = _sha256(path)
        if path.stat().st_ctime_ns != stat.st_ctime_ns:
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
    for name in sorted(shards):
        manifest[name] = _shard_digest(root / name)
    if not manifest:
        raise ValueError(f"No checkpoint metadata found in {root}. Set an explicit weights digest.")
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
