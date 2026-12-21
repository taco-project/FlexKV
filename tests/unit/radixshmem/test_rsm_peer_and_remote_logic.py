"""Peer-SSD reader and mooncake-store match logic with fake transports, plus the
c_ext SSD round trip of DSv4.1-sized (512 B- but not 4 KiB-aligned) blocks."""
import mmap
import multiprocessing
import threading
import time
from itertools import chain, repeat
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from _support.env import requires_c_ext
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, SWAPoolConfig
from flexkv.common.pool import PoolId
from flexkv.external import mooncake_store_utils as mc
from flexkv.external.mooncake_store_keys import PoolKind, build_key
from flexkv.transfer.workers import peer_ssd_nixl


def test_a_reader_whose_endpoint_is_starting_fails_at_once_and_quietly():
    reader = peer_ssd_nixl.NixlRemoteSSDReader.__new__(peer_ssd_nixl.NixlRemoteSSDReader)
    reader._worker, reader._timeout = SimpleNamespace(num_layers=4), 30.0
    reader._ready, reader._not_ready_logged, reader._error = threading.Event(), -1e9, None
    t0 = time.monotonic()
    for _ in range(3):
        with pytest.raises(RuntimeError, match="still starting") as info:
            reader.read(1, PoolId.FULL_KV, torch.tensor([0]), torch.tensor([0]), 0, 4)
        assert info.value.quiet
    assert time.monotonic() - t0 < 1.0
    with pytest.raises(TimeoutError) as info:      # a peer that does not answer: a quiet miss
        with peer_ssd_nixl._peer_errors_expected("peer"):
            raise TimeoutError("did not answer a 1-block read in 30s")
    assert info.value.quiet


def _stuck_peer_write(fault, fatal):
    peer_ssd_nixl._WRITE_TIMEOUT_S = 0.1
    peer_ssd_nixl.flexkv_logger.critical = lambda *_: fatal.set()
    endpoint = Mock(block_bytes=1, slot_bytes=1, chunk_blocks=1)
    endpoint._done.return_value = False                   # NIXL never confirms the read
    if fault == "disk":
        endpoint._done.side_effect = chain([True], repeat(OSError("cannot poll disk transfer")))
    peer_ssd_nixl.NixlSSDEndpoint._write_chunks(endpoint, "sender", dict(src=[0], base=0),
                                                peer_ssd_nixl._Staging(1, 1), [(0, 0)])


@pytest.mark.parametrize("fault", ["network", "disk"])
def test_a_peer_write_that_cannot_drain_exits_the_worker(fault):
    """Its staging buffer may still be written into: the worker exits instead of reusing it."""
    ctx = multiprocessing.get_context("spawn")
    fatal = ctx.Event()
    child = ctx.Process(target=_stuck_peer_write, args=(fault, fatal))
    child.start()
    child.join(20)
    if child.is_alive():
        child.kill()
        child.join()
    assert child.exitcode == 1 and fatal.is_set()


def test_build_key_is_the_workers_key():
    assert build_key(123, PoolKind.KV) == "123_FlexKV"
    assert build_key("abc", PoolKind.SWA) == "abc_FlexKV_swa"


@pytest.mark.parametrize("kv,swa,expect", [
    ([1, 1, 1, 0, 1], None, (3, 3, 0)),                     # KV only: longest prefix
    ([1, 1, 1, 0, 1], [1, 0, 1, 0, 1], (3, 3, 3)),          # SWA at the KV prefix end
    ([1, 1, 1, 1, 1], [0, 1, 0, 0, 0], (2, 5, 2)),          # an inner SWA snapshot
    ([1, 1, 1, 0, 0], [0, 0, 0, 1, 1], (0, 3, 0)),          # SWA only past the KV prefix
])
def test_mooncake_joint_match(monkeypatch, kv, swa, expect):
    queried = []

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        def batch_exists(self, keys):           # longest existing prefix, as the store does
            queried.append(keys)
            return next((i for i, e in enumerate(kv) if not e), len(kv))

        def batch_exists_impl(self, keys):
            queried.append(keys)
            return kv + swa

    monkeypatch.setattr(mc.MooncakeStoreConfig, "from_file", lambda cfg: object())
    monkeypatch.setattr(mc, "MooncakeStoreClient", _Client)
    cfg = CacheConfig(tokens_per_block=4)
    if swa is not None:
        cfg.swa = SWAPoolConfig(enabled=True)
    seq = SequenceMeta(token_ids=np.arange(20, dtype=np.int64), tokens_per_block=4)
    result = mc.MooncakeStoreCacheEngine(cfg).match(seq)
    assert (result.num_matched_blocks, result.kv_matched_blocks, result.swa_hit_blocks) == expect
    keys = [build_key(str(h), PoolKind.KV) for h in seq.block_hashes]
    if swa is not None:
        keys += [build_key(str(h), PoolKind.SWA) for h in seq.block_hashes]
    assert queried == [keys]                     # one RPC, keyed as the worker writes


@requires_c_ext
def test_ssd_round_trip_of_unaligned_blocks(tmp_path):
    from flexkv import c_ext

    block, layers, n = 512 * 3265, 2, 8          # 1671680 B, two layers per block
    path = str(tmp_path / "unaligned.bin")
    with open(path, "wb") as f:
        f.truncate(block * n)
    bufs = [mmap.mmap(-1, block * n) for _ in range(2)]     # page-aligned bases
    src, dst = (torch.frombuffer(b, dtype=torch.uint8).view(n, block) for b in bufs)
    src.copy_(torch.randint(0, 256, (n, block), dtype=torch.uint8))
    ioctx = c_ext.SSDIOCTX({0: [path]}, 1, 0, 0)

    def xfer(cpu, ssd_ids, cpu_ids, is_read):
        c_ext.transfer_kv_blocks_ssd(
            ioctx, torch.arange(layers, dtype=torch.int32), cpu.data_ptr(),
            torch.tensor(ssd_ids, dtype=torch.int64), torch.tensor(cpu_ids, dtype=torch.int64),
            block // layers, 0, block // layers, 0, block // layers, block, is_read, n, kv_dim=1)

    xfer(src, list(range(n)), list(range(n)), False)
    xfer(dst, [5, 0, 7, 2], [0, 1, 2, 3], True)
    for i, s in enumerate([5, 0, 7, 2]):
        assert torch.equal(dst[i], src[s])
