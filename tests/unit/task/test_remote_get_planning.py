"""GET planning with a remote tier: Mooncake REMOTE2H is prefetch-only and its
staging is published (insert-after) only when the transfer lands."""
import threading
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest

from flexkv.cache.cache_engine import (
    CacheStrategy, GetTransferPlan, GlobalCacheEngine, resolve_get_cache_strategy)
from flexkv.cache.radixtree import MatchResult
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, assert_mooncake_prefetch_ready
from flexkv.common.transfer import DeviceType, TransferOpGraph, TransferType


def bare_engine(mooncake):
    engine = GlobalCacheEngine.__new__(GlobalCacheEngine)
    engine._cache_tree_lock = threading.RLock()
    engine.use_mooncake_store_backend = mooncake
    engine.index_accel = False
    engine._metrics_collector = None
    engine.cache_config = NS(enable_cpu=True, enable_ssd=False, enable_remote=True,
                             enable_kv_sharing=False, enable_p2p_cpu=False,
                             enable_p2p_ssd=False, tokens_per_block=1)
    return engine


def match(blocks=(), last_node=None):
    blocks = np.asarray(blocks, dtype=np.int64)
    return MatchResult(num_matched_blocks=len(blocks), last_node=last_node,
                       physical_blocks=blocks)


@pytest.mark.parametrize("mooncake", [False, True])
def test_remote_prefetch_defers_cpu_publication_until_remote2h_lands(mooncake):
    engine = bare_engine(mooncake)
    engine.cpu_cache_engine = MagicMock()
    engine.cpu_cache_engine.take.return_value = np.asarray([10, 11], dtype=np.int64)
    engine.ssd_cache_engine = None
    engine.remote_cache_engine = MagicMock()
    engine.match_cpu_ssd_remote = MagicMock(return_value=(
        match(last_node=MagicMock()), match(), match([20, 21], last_node=MagicMock())))
    plan = engine._get_impl_with_remote(
        request_id=1, sequence_meta=SequenceMeta(np.arange(32, dtype=np.int64), 16),
        block_mask_start=0, block_mask_end=2, gpu_block_ids=np.zeros(2, dtype=np.int64),
        temp_cache_strategy=NS(ignore_gpu=True, ignore_remote=False), dp_client_id=0)
    (remote2h,) = [op for op in plan.transfer_graph._op_map.values()
                   if op.transfer_type == TransferType.REMOTE2H]
    assert plan.finished_ops_ids == [remote2h.op_id]
    engine.cpu_cache_engine.insert.assert_not_called()
    (pending,) = plan.deferred_inserts
    assert pending.device_type == DeviceType.CPU
    # Only Mooncake reports a per-block success mask, consumed by its op callback.
    assert (pending.load_result is not None) is mooncake
    assert (remote2h.op_id in plan.op_callback_dict) is mooncake


@pytest.mark.parametrize("mooncake,strategy,ignore_remote", [
    (True, CacheStrategy(), True),  # compute GET under Mooncake: CPU/SSD only
    (True, CacheStrategy(ignore_gpu=True, ignore_gds=True), False),  # prefetch may pull
    (True, CacheStrategy(ignore_remote=True), True),
    (False, CacheStrategy(), False),
    (False, CacheStrategy(ignore_gpu=True), False),
])
def test_mooncake_compute_get_uses_cpu_ssd_planner(mooncake, strategy, ignore_remote):
    resolved = resolve_get_cache_strategy(mooncake, strategy)
    assert resolved.ignore_remote is ignore_remote
    for field in ("ignore_gpu", "ignore_gds", "ignore_ssd"):
        assert getattr(resolved, field) is getattr(strategy, field)
    if not mooncake:
        return
    engine = bare_engine(mooncake)
    engine.tokens_per_block, engine.cache_engines = 1, {}
    engine._check_input = lambda *a, **k: None
    engine.slot_mapping_to_block_ids = lambda slots, tpb: np.arange(len(slots))
    calls = []
    for name in ("cpu_ssd", "with_remote"):
        setattr(engine, f"_get_impl_{name}", lambda *args, name=name, **kw: (
            calls.append((name, args[5])) or GetTransferPlan.empty()))
    graph, mask, *_ = engine.get(request_id=1, token_ids=np.arange(4), token_mask=np.ones(4, bool),
                                 slot_mapping=np.arange(4), dp_client_id=0,
                                 temp_cache_strategy=strategy)
    assert calls == [("cpu_ssd" if ignore_remote else "with_remote", calls[0][1])]
    assert calls[0][1].ignore_remote is ignore_remote
    assert isinstance(graph, TransferOpGraph) and mask.shape == (4,)


def test_env_only_mooncake_enables_remote_and_requires_prefetch(tmp_path, monkeypatch):
    path = tmp_path / "mooncake.json"
    path.write_text("{}")
    monkeypatch.setenv("FLEXKV_USE_MOONCAKE_STORE_BACKEND", "1")
    monkeypatch.setenv("FLEXKV_MOONCAKE_STORE_CONFIG_PATH", str(path))
    cfg = CacheConfig()  # the FlexKVConfig default_factory path; once left remote off
    assert cfg.use_mooncake_store_backend and cfg.enable_remote
    with pytest.raises(RuntimeError, match="requires prefetch"):
        assert_mooncake_prefetch_ready(cfg, prefetch_enabled=False)
    assert_mooncake_prefetch_ready(cfg, prefetch_enabled=True)
    assert_mooncake_prefetch_ready(NS(use_mooncake_store_backend=False), prefetch_enabled=False)
