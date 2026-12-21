"""radixshmem bootstrap logic with no radix-server: geometry, names, attach retries, SSD marker."""
import importlib
import json
import os
import sys
import uuid
from types import SimpleNamespace

import pytest
import torch

from flexkv.common.config import CacheConfig, ModelConfig, SWAPoolConfig
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.server import shm_radix_bootstrap as bootstrap
from flexkv.storage.allocator import SSDAllocator


def test_expected_geometry_mirrors_the_storage_layout_and_leaves_the_chunk_to_the_server():
    model = ModelConfig(num_layers=2, num_kv_heads=4, head_size=64, dtype=torch.float16)
    cache = CacheConfig(tokens_per_block=16, enable_cpu=True, num_cpu_blocks=64)
    cache.swa = SWAPoolConfig(enabled=True, num_slots=16, num_swa_layers=1,
                              bytes_per_token_per_layer=64, window_blocks=8)
    geo = bootstrap.expected_geometry(model, cache)
    # 2 layers x K,V x 16 tokens x 4 heads x 64 x fp16; SWA: 1 layer x 16 tokens x 64 B
    assert (geo.full_slot_bytes, geo.swa_slot_bytes, geo.swa_window_blocks) == (32768, 1024, 8)
    assert geo.slot_align == 1024 and geo.register_chunk_tokens == 0
    assert bootstrap.slot_align_for(12345) == 1 and bootstrap.slot_align_for(0, 8192) == 4096
    assert [bootstrap.register_chunk_blocks(t, b) for t, b in
            [(4096, 16), (4096, 4), (100, 64), (0, 16)]] == [256, 1024, 1, 0]


@pytest.fixture
def persistence(monkeypatch):
    try:
        import radixshmem  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "radixshmem", SimpleNamespace(RadixClient=None))
        monkeypatch.delitem(sys.modules, "flexkv.server.ssd_persistence", raising=False)
    return importlib.import_module("flexkv.server.ssd_persistence")


@pytest.mark.parametrize("boot_id", [None, "", "invalid", str(uuid.UUID(int=0))])
def test_an_unverifiable_boot_id_refuses_the_persistent_cache(persistence, tmp_path,
                                                              monkeypatch, boot_id):
    path = tmp_path / "boot_id"            # a stale slot hash must not survive a reboot
    if boot_id is not None:
        path.write_text(boot_id)
    monkeypatch.setattr(persistence, "_BOOT_ID_PATH", path)
    with pytest.raises(RuntimeError, match="boot ID"):
        persistence._read_boot_id()


@pytest.fixture
def fake_radixshmem(monkeypatch):
    calls = []
    fake = SimpleNamespace(Geometry=object, ServerNotReady=RuntimeError,
                           GeometryMismatch=type("GeometryMismatch", (Exception,), {}))

    def install(ctor):
        def radix_client(*args, **kwargs):
            calls.append(args)
            return ctor()
        fake.RadixClient = radix_client
    monkeypatch.setattr(bootstrap, "radixshmem", fake)
    monkeypatch.setattr(bootstrap.time, "sleep", lambda s: None)
    return install, calls


@pytest.mark.parametrize("exc,raised", [
    (TypeError("unexpected keyword argument 'endpoint'"), TypeError),   # a bug: at once
    (RuntimeError("INTERNAL: server is closed"), RuntimeError),         # a live server's answer
    (RuntimeError("UNAVAILABLE: failed to connect"), TimeoutError),     # nobody yet: retried
])
def test_attach_retries_only_while_nothing_answers(fake_radixshmem, exc, raised):
    install, calls = fake_radixshmem

    def ctor():
        raise exc
    install(ctor)
    with pytest.raises(raised):
        bootstrap.attach_radix_client("/x", timeout_s=0.2)
    assert (len(calls) > 1) == (raised is TimeoutError)


class _SSDIndex:  # the index-only SSD radix-server: index_id changes on every reset
    def __init__(self):
        self.name, self.uuid, self.generation, self.blocks = "/ssd", "u1", 0, 6

    def status(self):
        return SimpleNamespace(index_id=f"{self.uuid}.{self.generation}")

    def total_blocks(self):
        return self.blocks

    def reset(self):
        self.generation, self.blocks = self.generation + 1, 0

    def close(self):
        pass


def test_ssd_index_is_kept_only_while_it_describes_the_shared_files(tmp_path, monkeypatch):
    index = _SSDIndex()
    monkeypatch.setattr(bootstrap, "attach_ssd_index_client", lambda *a, **k: index)
    cache = CacheConfig(tokens_per_block=4, ssd_cache_dir=str(tmp_path))
    marker = bootstrap.ssd_marker_path(str(tmp_path))

    def claim(head_size=64):
        index.blocks = 6                    # what FlexKV wrote since the last claim
        layout = KVCacheLayout(type=KVCacheLayoutType.BLOCKFIRST, num_layer=2, num_block=8,
                               tokens_per_block=4, num_head=4, head_size=head_size, kv_dim=2)
        handle = SSDAllocator.allocate(layout, torch.float16, cache_dir=str(tmp_path),
                                       file_prefix=bootstrap.SSD_FILE_PREFIX, marker=marker)
        bootstrap.claim_ssd_files(cache, {"full": handle, "swa": None})
        return index.blocks

    assert claim() == 0                     # new files: the index is cleared
    assert json.load(open(marker))["index_id"] == "u1.1"
    assert claim() == 6                     # same files, same index: kept
    assert claim(head_size=32) == 0         # files laid out differently
    index.uuid = "u2"                       # the SSD radix-server restarted
    assert claim(head_size=32) == 0
    assert claim(head_size=32) == 6
    os.truncate(str(tmp_path / f"{bootstrap.SSD_FILE_PREFIX}_0_0.bin"), 1)
    assert claim(head_size=32) == 0         # a file changed under the marker: dropped
