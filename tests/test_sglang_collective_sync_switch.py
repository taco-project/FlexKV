"""FLEXKV_ENABLE_COLLECTIVE_SYNC=0 on a deployment with more than one TP rank.

Only the sync leader runs a KVManager; a follower rank learns the leader's
lookup and store results through the cross-rank scatter. The switch must
therefore not turn the sync off when there is more than one attention TP, CP
or PP rank, or the follower always misses while the leader loads into the
same slots on every rank's GPU.
"""
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import flexkv.integration.sglang.connector as connector_module
from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV

pytestmark = pytest.mark.unit

PAGE = 16
LEADER_LOOKUP = (5, 64)  # the leader's (task id, hit tokens)


class _FollowerComm:
    """FlexKVComm as seen on attn TP rank 1 of 2: not the sync leader, and the
    leader's results arrive through scatter. needs_sync as comm.py computes it."""

    def __init__(self, rank_info, world_rank, **kwargs):
        model_config = rank_info.model_config
        self.pp_size = model_config.pp_size
        self.attn_tp_size = model_config.attn_tp_size
        self.attn_cp_size = model_config.attn_cp_size
        self.is_sync_leader = False
        self.should_send_slot_mapping_to_remote = False
        self.needs_sync = self.pp_size > 1 or self.attn_tp_size > 1 or self.attn_cp_size > 1
        self.scatters = []

    def all_reduce_min(self, value):
        return value

    def barrier(self):
        pass

    def scatter(self, tensor, *, channel, blocking=False):
        self.scatters.append(channel)
        return torch.tensor(LEADER_LOOKUP, dtype=torch.int64)


class _TPClient:
    def __init__(self, *args, **kwargs):
        pass

    def register_to_server(self, **kwargs):
        pass


def _make_follower(monkeypatch):
    monkeypatch.setattr(connector_module, "FlexKVComm", _FollowerComm)
    monkeypatch.setattr(connector_module, "KVTPClient", _TPClient)
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "enable_collective_sync", False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    # Keep __init__'s process-wide side effects out of the test session.
    monkeypatch.setattr(connector_module.signal, "signal", lambda *args: None)
    monkeypatch.setattr(connector_module.atexit, "register", lambda *args, **kwargs: None)
    monkeypatch.setenv("SGLANG_SCHEDULER_SHUTDOWN_WAIT_S", "1")
    monkeypatch.setenv("SGLANG_FLEXKV_SHUTDOWN_WAIT_S", "1")
    monkeypatch.delenv("FLEXKV_CONFIG_PATH", raising=False)
    monkeypatch.setenv("FLEXKV_CPU_CACHE_GB", "1")
    num_layers, heads_per_rank, head_dim, tp_size = 2, 2, 8, 2
    model_config = SimpleNamespace(
        num_hidden_layers=num_layers, head_dim=head_dim,
        num_key_value_heads=heads_per_rank * tp_size,
        get_total_num_kv_heads=lambda: heads_per_rank * tp_size,
        dtype=torch.bfloat16, hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]))
    server_args = SimpleNamespace(
        tp_size=tp_size, pp_size=1, dp_size=1, enable_dp_attention=False, nnodes=1, node_rank=0,
        attn_cp_size=1, kv_cache_dtype="auto", dist_init_addr=None,
        hicache_storage_prefetch_policy="best_effort")
    kvcache = SimpleNamespace(
        k_buffer=[torch.zeros(PAGE * 32, heads_per_rank, head_dim, dtype=torch.bfloat16)
                  for _ in range(num_layers)],
        v_buffer=[torch.zeros(PAGE * 32, heads_per_rank, head_dim, dtype=torch.bfloat16)
                  for _ in range(num_layers)])
    return connector_module.FlexKVConnector(
        sgl_model_config=model_config, server_args=server_args, page_size=PAGE, kvcache=kvcache,
        tp_rank=1, dp_rank=0, pp_rank=0, attn_cp_rank=0)


@pytest.fixture
def follower(monkeypatch):
    return _make_follower(monkeypatch)


def test_switch_does_not_turn_off_sync_with_several_ranks(follower):
    assert follower.kv_manager is None  # only the leader has one
    assert follower._sync_ctx.needs_sync


def test_follower_gets_the_leaders_lookup_result(follower):
    tokens = list(range(80))
    task_id, hit = follower.lookup_kv(tokens, np.ones(len(tokens), dtype=bool), rid="r")
    assert (task_id, hit) == LEADER_LOOKUP
    assert follower._sync_ctx.scatters  # the result came from the leader


def test_ignored_switch_is_reported(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger=connector_module.logger.name):
        _make_follower(monkeypatch)
    assert "FLEXKV_ENABLE_COLLECTIVE_SYNC=0 is ignored" in caplog.text
