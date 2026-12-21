"""SGLang's FlexKVConnector with KVManager and the cross-rank sync faked: what
SGLang imports, the config it derives, and the lookup/store/prefetch protocol."""
import importlib
import pickle
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import flexkv.integration.sglang.connector as connector_module
from flexkv.common.config import UserConfig
from flexkv.common.request import KVResponse, KVResponseStatus
from flexkv.integration.config import FlexKVConfig
from flexkv.integration.sglang.comm import FlexKVComm, FlexKVScatterChannel
from flexkv.integration.sglang.connector import FlexKVConnector

# The import lines of sglang's flexkv connector. `layerwise` is the old home of
# `layer_eventfd`; a rename surfaced in sglang as "FlexKV is not installed".
SGLANG_IMPORTS = [
    ("flexkv.common.request", "KVResponseStatus"),
    ("flexkv.common.storage", "KVCacheLayout"),
    ("flexkv.common.storage", "KVCacheLayoutType"),
    ("flexkv.integration.config", "FlexKVConfig"),
    ("flexkv.kvmanager", "KVManager"),
    ("flexkv.server.client", "KVTPClient"),
    ("flexkv.transfer.layerwise", "build_layerwise_eventfd_socket_path"),
    ("flexkv.transfer_manager", "TransferManagerOnRemote"),
]


@pytest.mark.parametrize("module,name", SGLANG_IMPORTS)
def test_sglang_import_surface(module, name):
    assert hasattr(importlib.import_module(module), name)


def _sglang_config(monkeypatch, architecture, legacy=False, swa_env=None):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    if swa_env is None:
        monkeypatch.delenv("FLEXKV_ENABLE_SWA_TRANSFER", raising=False)
    else:
        monkeypatch.setenv("FLEXKV_ENABLE_SWA_TRANSFER", swa_env)
    nsa = architecture == "DeepseekV32ForCausalLM"
    model = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[architecture] if architecture else []),
        num_hidden_layers=4, qk_nope_head_dim=128 if nsa else 448, qk_rope_head_dim=64,
        kv_lora_rank=512, index_head_dim=128, dtype=torch.bfloat16)
    if legacy:
        model.is_deepseek_v4_arch = True
    args = SimpleNamespace(tp_size=4, pp_size=1, dp_size=1, attn_dp_size=1, nnodes=1,
                           node_rank=0, attn_cp_size=1, kv_cache_dtype="fp8_e4m3")
    config = FlexKVConfig(user_config=UserConfig(cpu_cache_gb=1))
    config.post_init_from_sglang_config(model, args, page_size=256)
    return config


@pytest.mark.parametrize("architecture,legacy,swa_env,head_size", [
    ("DeepseekV4ForCausalLM", False, None, 512),
    ("DeepseekV4ForCausalLMNextN", False, "1", 512),
    (None, True, "0", 512),  # SGLang's removed is_deepseek_v4_arch flag
    ("DeepseekV32ForCausalLM", False, None, 656),  # NSA keeps its packed KV width
])
def test_dsv4_is_detected_by_architecture(monkeypatch, architecture, legacy, swa_env, head_size):
    config = _sglang_config(monkeypatch, architecture, legacy, swa_env)
    assert (config.model_config.head_size, config.model_config.kv_dim) == (head_size, 1)
    assert config.model_config.use_mla  # sglang reads it; derived from kv_dim, not settable
    with pytest.raises(AttributeError):
        config.model_config.use_mla = False
    if head_size == 656:
        assert config.cache_config.swa is None
        return
    assert config.cache_config.swa.bytes_per_token_per_layer == 585
    # FLEXKV_ENABLE_SWA_TRANSFER=0 turns the SWA data plane off; default on.
    assert config.cache_config.enable_swa_transfer is (swa_env != "0")


@pytest.mark.parametrize("physical,global_heads", [(8, 32), (1, 4), (1, 1)])
def test_registration_keeps_physical_and_global_kv_heads_apart(
        make_connector, physical, global_heads):
    c = make_connector(model_config=SimpleNamespace(kv_dim=2, num_kv_heads=global_heads),
                       rank_info=SimpleNamespace(num_layers_per_pp_stage=2),
                       page_size=16, tp_client=MagicMock(), _label="t")
    c._register_standard_to_server([torch.empty(160, physical, 128)] * 4)
    layout = c.tp_client.register_to_server.call_args.kwargs["kv_layout"]
    assert (layout.num_head, layout.num_kv_heads) == (physical, global_heads)


def test_duplicate_lookup_cancels_the_replaced_held_task(make_connector):
    c = make_connector()
    c.kv_manager.get_match.side_effect = [(41, np.ones(4, bool)), (42, np.ones(4, bool))]
    mask = torch.ones(4, dtype=torch.bool)
    assert c.lookup_kv([1, 2, 3, 4], mask, rid="same") == (41, 4)
    assert c.lookup_kv([1, 2, 3, 4], mask, rid="same") == (42, 4)
    c.kv_manager.cancel.assert_called_once_with([41])
    assert c._pending_lookups == {"same": 42}
    c.release_pending("same")
    assert c.kv_manager.cancel.call_args_list[-1].args == ([42],)
    assert not c._pending_lookups and not c._pending_lookup_contexts


def test_follower_store_tracks_the_leaders_task(make_connector):
    c = make_connector(leader=False, needs_sync=True, kv_manager=None)
    c._sync_ctx.scatter.return_value = {
        "rid": "r", "task_id": 17, "active": True, "slot_count": 4,
        "unmatched_count": 2, "unmatched_mask": [], "error": ""}
    assert c.store_kv("r", [1, 2, 3, 4], torch.arange(4)) == 17
    assert c._inflight_stores == {"r": 17}
    assert c._sync_ctx.scatter.call_args.kwargs == {"channel": FlexKVScatterChannel.STORE_START}

    c._sync_ctx.scatter.return_value = ["r"]
    assert c.check_completed_stores() == ["r"]
    assert not c._inflight_stores and not c._inflight_store_contexts
    assert c.sync_ready_store_rids(["ignored"]) == ["r"]
    assert c._sync_ctx.scatter.call_args.kwargs == {"channel": FlexKVScatterChannel.STORE_READY}


def test_leader_store_launches_only_unmatched_slots(make_connector):
    c = make_connector(_profile_store_stages=False)
    c.kv_manager.put_match.return_value = (17, np.array([True, False, True, False]))
    assert c.store_kv("r", [1, 2, 3, 4], torch.tensor([4, 5, 8, 9])) == 17
    launch = c.kv_manager.launch.call_args.kwargs
    assert launch["slot_mappings"][0].tolist() == [4, 8]
    assert launch["swa_slot_mappings"] == [None]


@pytest.mark.parametrize("waiter", ["check_completed_stores", "wait_store"])
def test_store_completes_only_when_its_graph_fully_drained(make_connector, waiter):
    c = make_connector(_inflight_stores={"r": 17})
    c.kv_manager.wait.side_effect = [{17: KVResponse(KVResponseStatus.TIMEOUT, 17, None)},
                                     {17: KVResponse(KVResponseStatus.SUCCESS, 17, None)}]
    poll = c.check_completed_stores if waiter == "check_completed_stores" else (
        lambda: ["r"] if c.wait_store("r", timeout=5.0) else [])
    assert poll() == [] and c._inflight_stores == {"r": 17}
    assert poll() == ["r"] and not c._inflight_stores
    assert all(call.kwargs["completely"] for call in c.kv_manager.wait.call_args_list)


def test_follower_reset_waits_for_the_leaders_store_drain(make_connector):
    c = make_connector(leader=False, needs_sync=True, _inflight_stores={"r": 17})
    c._sync_ctx.scatter.side_effect = [{"ok": True, "error": ""}] * 2
    c.reset()
    assert c._sync_ctx.scatter.call_args_list[1].kwargs == {
        "channel": FlexKVScatterChannel.STORE_RESET, "blocking": True}
    assert not c._inflight_stores


def test_prefetch_reports_planned_then_loaded_tokens(make_connector):
    c = make_connector()
    c.kv_manager.prefetch_async.return_value = (23, 256)  # legacy (task, planned) result
    assert c.prefetch_async("r", [1, 2, 3]) == 23
    assert c._prefetch_planned_tokens == {"r": 256}
    c.kv_manager.try_wait.return_value = {23: SimpleNamespace(
        status=KVResponseStatus.SUCCESS, return_mask=np.arange(256) < 192)}
    assert c.check_prefetch_progress("r") is True
    assert c.pop_prefetch_loaded_tokens("r") == 192  # a partial remote prefix
    assert c.pop_prefetch_loaded_tokens("r") == 0


def test_legacy_cancel_prefetch_cancels_lookup_and_prefetch_once(make_connector):
    c = make_connector(_pending_lookups={"r": 11}, _ongoing_prefetches={"r": 22},
                       _prefetch_planned_tokens={"r": 64})
    c.cancel_prefetch("r")
    c.cancel_prefetch("r")
    assert [call.args[0] for call in c.kv_manager.cancel.call_args_list] == [[11], [22]]


def test_namespace_reaches_lookup_store_and_prefetch(make_connector):
    c = make_connector()
    assert c.supports_cache_namespace
    c._chunked_prefetch, c._chunked_namespace_supported = True, False
    assert not c.supports_cache_namespace
    c._chunked_prefetch = False
    c.kv_manager.get_match.return_value = (-1, np.zeros(4, bool))
    c.kv_manager.put_match.return_value = (-1, np.zeros(4, bool))
    c.kv_manager.prefetch_async.return_value = (23, 4)
    ns = ['["sglang-cache-v1","adapter","salt"]']
    # SGLang hands token ids over as array('q').
    c.lookup_kv(array("q", [1, 2, 3, 4]), torch.ones(4, dtype=torch.bool), rid="r", namespace=ns)
    c.store_kv("r", [1, 2, 3, 4], torch.arange(4), namespace=ns)
    c.prefetch_async("r", [1, 2, 3, 4], namespace=ns)
    m = c.kv_manager
    for method in (m.get_match, m.put_match, m.prefetch_async):
        assert method.call_args.kwargs["namespace"] == ns


@pytest.mark.parametrize("chunked,launched", [(False, []), (True, []), (False, [7])])
def test_idle_drain_polls_without_blocking(make_connector, monkeypatch, chunked, launched):
    c = make_connector(_chunked_prefetch=chunked, _launched_load_tids=list(launched))
    c.kv_manager.wait.return_value = {}
    now = [100.0]
    monkeypatch.setattr(connector_module.time, "monotonic", lambda: now[0])
    for _ in range(100):
        c.drain_launched_loads()
    if launched:  # polled until fully complete, never dropped
        c.kv_manager.wait.assert_called_with([7], timeout=0.0, completely=True)
        assert c._launched_load_tids == [7]
        return
    c.kv_manager.wait.assert_not_called()
    # Chunked prefetch drains in its own runtime; otherwise one nudge per interval.
    assert c.kv_manager.try_wait.call_count == (0 if chunked else 1)
    now[0] += connector_module._IDLE_DRIVE_INTERVAL_S * 1.5
    c.drain_launched_loads()
    assert c.kv_manager.try_wait.call_count == (0 if chunked else 2)


class _Work:
    def __init__(self, error=None):
        self.waits, self.error = 0, error

    def wait(self, *args, **kwargs):
        assert not args and not kwargs, "reaper must use the process-group timeout"
        self.waits += 1
        if self.error:
            raise self.error


@pytest.mark.parametrize("n,drain,fail_at,left", [(0, 2, None, 0), (4, 2, None, 4),
                                                  (7, 2, None, 5), (5, 5, 1, 4)])
def test_async_send_reaper_drains_fifo_above_the_watermark(n, drain, fail_at, left):
    works = [_Work(RuntimeError("peer gone") if i == fail_at else None) for i in range(n)]
    comm = FlexKVComm.__new__(FlexKVComm)
    comm.__dict__.update(world_rank=0, _async_works=list(works), _reap_high=4,
                         _REAP_MAX_DRAIN=drain, _reap_calls=0, _reap_drained_total=0,
                         _reap_stuck_total=0)
    if fail_at is None:
        comm._reap_completed_async_works()
    else:  # a real communication error propagates; the failed work stays owned
        with pytest.raises(RuntimeError, match="peer gone"):
            comm._reap_completed_async_works()
    assert comm._async_works == works[n - left:]
    waited = n - left + (fail_at is not None)
    assert [w.waits for w in works] == [1] * waited + [0] * (n - waited)


def _lookup_comm(rank, pp_size, cp_size, tp_size):
    comm = FlexKVComm.__new__(FlexKVComm)
    stride = cp_size * tp_size
    pp_rank, stage_rank = divmod(rank, stride)
    cp_rank, tp_rank = divmod(stage_rank, tp_size)
    tp_start = pp_rank * stride + cp_rank * tp_size
    comm.__dict__.update(
        world_rank=rank, _world_cpu_group=None, pp_size=pp_size, _async_works=[],
        _reap_high=1024, _REAP_MAX_DRAIN=2, _reap_calls=0, _reap_drained_total=0,
        _reap_stuck_total=0, is_pp_stage_leader=cp_rank == tp_rank == 0,
        is_pp_leader=rank == 0, is_cp_leader=cp_rank == 0, is_tp_leader=tp_rank == 0,
        _pp_stage_leader_ranks=[stage * stride for stage in range(pp_size)],
        _cp_leader_ranks=[pp_rank * stride + cp * tp_size for cp in range(cp_size)]
        if cp_size > 1 else [],
        _tp_group_ranks=list(range(tp_start, tp_start + tp_size)) if tp_size > 1 else [])
    return comm


@pytest.mark.parametrize("blocking", [False, True])
@pytest.mark.parametrize("pp,cp,tp", [(1, 1, 4), (4, 1, 1), (2, 2, 2)])
def test_lookup_results_fan_out_as_a_fixed_tensor_without_pickle(monkeypatch, pp, cp, tp,
                                                                  blocking):
    """#373: lookup results travel as a CPU int64[2] whose buffer stays owned until sent."""
    monkeypatch.setattr(pickle, "dumps", lambda *a, **k: pytest.fail("pickled a lookup result"))
    world = pp * cp * tp
    comms = [_lookup_comm(rank, pp, cp, tp) for rank in range(world)]
    messages, sends, active = {}, [], [0]

    def isend(buffer, dst, tag, group):
        assert buffer.dtype == torch.int64 and buffer.numel() == 2
        messages[(active[0], dst, tag)] = buffer.clone()
        sends.append((_Work(), buffer, buffer.clone()))
        return sends[-1][0]

    def irecv(buffer, src, tag, group):
        buffer.copy_(messages.pop((src, active[0], tag)))
        return _Work()
    monkeypatch.setattr(torch.distributed, "isend", isend)
    monkeypatch.setattr(torch.distributed, "irecv", irecv)
    expected = ((1 << 63) - 1, 97280)
    for active[0], comm in enumerate(comms):
        value = torch.tensor(expected if active[0] == 0 else (-1, 0))
        result = comm.scatter(value, channel=FlexKVScatterChannel.LOOKUP_RESULT, blocking=blocking)
        assert result is value and result.tolist() == list(expected)
    assert not messages and len(sends) == world - 1
    assert sum(len(c._async_works) for c in comms) == (0 if blocking else len(sends))
    for work, buffer, snapshot in sends:  # sent buffers are not reused before they drain
        assert work.waits == int(blocking) and torch.equal(buffer, snapshot)


@pytest.mark.parametrize("value", [
    {"task_id": -1, "hit": 0}, torch.zeros(2, dtype=torch.int32), torch.zeros((1, 2)).long(),
    torch.arange(4)[::2], torch.empty(2, dtype=torch.int64, device="meta")])
def test_invalid_lookup_payload_is_rejected_before_transport(monkeypatch, value):
    monkeypatch.setattr(torch.distributed, "isend", lambda *a, **k: pytest.fail("sent"))
    with pytest.raises(TypeError, match="scatter protocol mismatch"):
        _lookup_comm(0, 1, 1, 2).scatter(value, channel=FlexKVScatterChannel.LOOKUP_RESULT)
    for base in (FlexKVComm._TAG_PP, FlexKVComm._TAG_CP, FlexKVComm._TAG_TP):
        tags = [FlexKVComm._scatter_tag(base, channel) for channel in FlexKVScatterChannel]
        assert len(tags) == len(set(tags))  # each channel has its own P2P tag
