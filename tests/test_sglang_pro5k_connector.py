"""GLM cache-adapter contracts exercised without a CUDA device."""
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from flexkv.common.request import KVResponse, KVResponseStatus
from flexkv.common.type import PutTokenRange
from flexkv.integration.sglang.comm import FlexKVLayerDoneCounter
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.prefetch.types import PrefetchTicketAdmission

pytestmark = pytest.mark.unit


def connector():
    c = FlexKVConnector.__new__(FlexKVConnector)
    c.page_size = 2
    c._label = "CPU"

    c.model_config = SimpleNamespace(pp_size=1, nnodes=1)
    c.rank_info = SimpleNamespace(pp_rank=0, dp_client_id=0)
    c.cache_config = SimpleNamespace(mamba=SimpleNamespace(enabled=True))
    c._sync_ctx = SimpleNamespace(is_sync_leader=True, is_pp_stage_leader=True,
                                  needs_sync=False, needs_sync_without_pp=False, pp_size=1,
                                  should_send_slot_mapping_to_remote=False)
    c._swa_kv_pool = None
    c._mamba_state_groups = [{}]
    c._mamba_num_gpu_slots = 32
    c.kv_manager = Mock()
    c._inflight_stores = {}
    c._inflight_store_contexts = {}
    c._pending_lookups = {"r": 9}
    c._pending_lookup_contexts = {}
    c._pending_retrieves = []
    c._prefetch_admissions = {}
    c._prefetch_sessions = {}
    c._log_cache_op = Mock()
    c._release_prefetch_result = Mock()
    return c


def test_async_store_preserves_snapshot_and_waits_for_confirmed_launch():
    c = connector()
    reserve, launch = Future(), Future()
    c.kv_manager.put_match_batch_async.return_value = reserve
    c.kv_manager.launch_async.return_value = launch
    slots = torch.tensor([4, 5, 8, 9])
    admission = c.submit_store_kv_batch([dict(
        rid="r", token_ids=[1, 2, 3, 4], kv_indices=slots, state_slot=17)])
    args, kwargs = c.kv_manager.put_match_batch_async.call_args
    assert args[0][0]["mamba_aware"]
    kwargs["validate_slots"]()
    slots.zero_()
    assert c.poll_store_kv_batch(admission) is None
    reserve.set_result([(9, PutTokenRange(2, 4, 4), True)])
    args = c.kv_manager.launch_async.call_args.kwargs
    assert args["mamba_slot_mappings"][0].tolist() == [17]
    assert args["slot_mappings"][0].tolist() == [8, 9]
    assert c.poll_store_kv_batch(admission) is None
    launch.set_result([9])
    assert c.poll_store_kv_batch(admission) == [9]
    assert c.poll_store_kv_batch(admission) == [9]
    assert c._inflight_stores == {"r": 9}


def test_deferred_restore_keeps_destination_until_dma_terminal():
    c = connector()
    c.defer_retrieve_wait = True
    c.kv_manager.launch.return_value = [9]
    assert c.retrieve_kv_launch("r", torch.tensor([12, 13]), state_slot=18)
    assert c.kv_manager.launch.call_args.kwargs["mamba_slot_mappings"][0].tolist() == [18]
    c.kv_manager.wait.return_value = {}
    with pytest.raises(RuntimeError, match="completely drained"):
        c.flush_pending_retrieves()
    with pytest.raises(RuntimeError, match="completely drained"):
        c.release_pending("r")
    c.kv_manager.wait.return_value = {9: KVResponse(KVResponseStatus.SUCCESS, 9, None)}
    assert c.flush_pending_retrieves() == 0
    assert c._pending_retrieves == []


def test_eventfd_batch_selection_keeps_next_producer_independent():
    counter = FlexKVLayerDoneCounter.__new__(FlexKVLayerDoneCounter)
    counter.num_layers = 1
    counter.num_counters = 2
    counter._forward_counter_id = None
    counter._sealed_batches = {}
    counter.consumer_index = 0
    counter._consumer_task_ids = [9]
    event = Mock(_wait_started=False, wait_remaining=[1],
                 _source_reuse_wait_active=False, _source_reuse_wait_failed=False)
    counter.events = [event, Mock(_wait_started=False, wait_remaining=[2])]
    first = counter.seal_producer()
    counter.consumer_index = 1
    counter._consumer_task_ids.extend([10, 11])
    second = counter.seal_producer()
    counter.activate_consumer(first)
    counter.wait_until(0)
    counter.activate_consumer(second)
    counter.events[1]._source_reuse_wait_failed = False
    counter.wait_until(0)
    assert [call.args for call in (counter.events[0].wait.call_args, counter.events[1].wait.call_args)] == [
        (0, 1), (0, 2)]
    assert counter._sealed_batches == {}


def test_prefetch_peek_and_stale_ticket_do_not_consume_new_result():
    c = connector()
    c._prefetch_loaded_spans = {"r": [(2, 6)]}
    c._prefetch_loaded_tokens = {"r": 4}
    c._prefetch_admissions["r"] = PrefetchTicketAdmission(12, "admitted")
    c.cancel_prefetch("r", ticket=10)
    assert c.observe_prefetch_admissions(["r"])["r"].ticket == 12
    assert c.peek_prefetch_loaded_span("r") == c.pop_prefetch_loaded_span("r") == (4, 2)
    assert c.peek_prefetch_loaded_span("r") == (0, None)


def test_embedded_relay_reports_each_stage_and_returns_child_completion():
    from flexkv.integration.sglang.pp_stage_relay import EmbeddedStageRelay

    c = connector()
    engine = Mock()
    engine.launch_pp_stage_load.return_value = 101
    engine.wait.return_value = {101: KVResponse(KVResponseStatus.SUCCESS, 101, None)}
    relay = EmbeddedStageRelay(engine, 0, 2)
    c._pp_identity = dict(endpoint=relay.endpoint, client_generation=0, server_instance_id=relay.instance)
    try:
        c._report_pp_stage_mapping(21, np.array([4, 5]), np.array([1]))
        c.rank_info.pp_rank = 1
        c._report_pp_stage_mapping(21, np.array([14, 15]), np.array([3]))
        # PUSH preserves order on the same channel. The child launch ACK fences the reports.
        pages = np.array([33, 2])
        c._report_pp_stage_mapping(22, np.array([14, 15]), np.array([3]), mamba_draft_gpu_blocks=pages)
        c.rank_info.pp_rank = 0
        c._report_pp_stage_mapping(22, np.array([4, 5]), np.array([1]))
        c.rank_info.pp_rank = 1
        tid = c._launch_pp_stage_load(25, np.array([6, 7]), np.array([8]), timeout=2,
                                      mamba_draft_gpu_blocks=pages)
        assert tid == 101
        assert c._wait_pp_stage_load([tid], timeout=2)[tid].status == KVResponseStatus.SUCCESS
        assert engine.launch_tasks.call_count == 2
        assert "mamba_draft_gpu_blocks" not in engine.launch_tasks.call_args_list[0].kwargs
        stage_args = engine.launch_tasks.call_args.kwargs
        np.testing.assert_array_equal(stage_args["mamba_draft_gpu_blocks"][0], pages)
        np.testing.assert_array_equal(engine.launch_pp_stage_load.call_args.kwargs["mamba_draft_gpu_blocks"], pages)
        assert stage_args["pp_slot_mappings"][0][1].tolist() == [14, 15]
        assert stage_args["pp_mamba_slot_mappings"][0][0].tolist() == [1]
    finally:
        for attr in ("_pp_stage_report_zmq", "_pp_stage_reply_zmq"):
            sock = getattr(c, attr, None)
            if sock is not None:
                sock.close(linger=0)
        relay.close()


def test_real_cpu_tensor_layouts_preserve_stage_local_full_index_and_state_ids():
    from flexkv.common.config import CacheConfig, ModelConfig, RankInfo
    from flexkv.integration.sglang.connector import _IndexerBufferGroup

    c = connector()
    c.model_config = ModelConfig(num_layers=8, num_kv_heads=1, head_size=8, kv_dim=1,
                                 dtype=torch.uint8, tp_size=1, pp_size=2, dp_size=1, cp_size=1, nnodes=1)
    c.model_config.freeze()
    c.rank_info = RankInfo(c.model_config, pp_rank=1, pp_start_layer=4, pp_end_layer=8)
    c.cache_config = CacheConfig(tokens_per_block=2, enable_cpu=True, num_cpu_blocks=16, _user_cpu_cache_gb=0.01)
    c.flexkv_config = SimpleNamespace(model_config=c.model_config)
    c._is_dsv4 = False
    c._attention_layer_ids = [4, 7]
    c._kvcache = SimpleNamespace(full_kv_pool=SimpleNamespace(index_kpool=2))
    states = [torch.zeros((8, 8), dtype=torch.float32) for _ in range(2)]
    c._mamba_state_groups = [dict(name="temporal", buffers=states, layer_ids=[5, 6])]
    c._sync_ctx.all_gather_pp = lambda local: [local, local]
    full = [torch.zeros((16, 1, 8), dtype=torch.uint8) for _ in range(2)]
    indexer = _IndexerBufferGroup((torch.zeros((8, 8), dtype=torch.uint8),), (1,), 2)
    c._configure_mamba_registration(full, indexer)
    c.tp_client = Mock()
    c._register_standard_to_server(full, indexer)
    registration = c.tp_client.register_to_server.call_args.kwargs
    assert [group.layer_indices for group in registration["layer_groups"]] == [[0, 3], [3]]
    assert registration["mamba_layer_groups"][0].layer_indices == [1, 2]
    assert [buf.data_ptr() for buf in registration["mamba_handles_per_group"][0]] == [
        buf.data_ptr() for buf in states]
    assert c.model_config.pp_stage_group_counts == (2, 2)


def test_seal_fences_each_state_layer_before_exposing_batch():
    c = connector()
    c.layer_done_counter = Mock()
    c.layer_done_counter.seal_producer.return_value = 2
    c.rank_info.pp_start_layer = 5
    c._mamba_state_groups = [dict(layer_ids=[6, 7]), dict(layer_ids=[7, 9])]
    assert c.seal_layerwise_batch() == 2
    assert [call.args for call in c.layer_done_counter.wait_sealed_layer.call_args_list] == [
        (2, 1), (2, 2), (2, 4)]


def test_pp_idle_accounts_for_admission_and_inflight_store():
    c = connector()
    assert not c.has_pending_store_operations()
    c._pending_store_batch = object()
    assert c.has_pending_store_operations()
    c._pending_store_batch = None
    c._inflight_stores["r"] = 8
    assert c.has_pending_store_operations()
    c._inflight_stores.clear()
    assert not c.has_pending_store_operations()


@pytest.mark.parametrize("cp,ring", [(1, False), (1, True), (2, False), (2, True)])
def test_glm_pp4_tail_registration_with_real_cpu_tensors(monkeypatch, cp, ring):
    from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, CacheConfig, ModelConfig, RankInfo

    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "kv_shared_across_ranks_mode", "sharded")
    monkeypatch.setenv("FLEXKV_MAMBA_DRAFT_TAIL", "1")
    stages, layouts = [], []

    def capture(layout):
        layouts.append(layout)
        raise StopIteration

    for rank in range(4):
        c = connector()
        start = 4 * rank
        c.model_config = ModelConfig(num_layers=16, num_kv_heads=1, head_size=8, kv_dim=1,
                                     dtype=torch.uint8, tp_size=2 // cp, cp_size=cp, pp_size=4)
        c.rank_info = RankInfo(c.model_config, pp_rank=rank, pp_start_layer=start, pp_end_layer=start + 4)
        c.cache_config = CacheConfig(tokens_per_block=2, enable_cpu=True, num_cpu_blocks=16, _user_cpu_cache_gb=0.01)
        c.flexkv_config = SimpleNamespace(model_config=c.model_config, server_recv_port="ipc:///test")
        c._is_dsv4 = False
        c._dsv4_state_groups = []
        c._pp_mamba_draft_cache = True
        c._attention_layer_ids = [start, start + 3]
        c._mamba_state_groups = [dict(name="temporal", layer_ids=[start + 1, start + 2],
                                      buffers=[torch.zeros(8, 8) for _ in range(2)])]
        pool = SimpleNamespace(
            kv_buffer=[torch.zeros(16, 1, 8, dtype=torch.uint8) for _ in range(2)],
            index_k_with_scale_buffer=[torch.zeros(8, 16, dtype=torch.uint8), torch.zeros(0, 16, dtype=torch.uint8)],
            skip_topk_layers=[False, True], index_kpool=2, page_size=2,
        )
        c._kvcache = SimpleNamespace(use_dsa=True, full_kv_pool=pool)
        c._draft_kv_pools = ()
        c._draft_cache_plan = None
        c._sync_ctx.pp_cpu_group = object()
        c._sync_ctx.needs_sync = True
        c._sync_ctx.all_reduce_min = int
        c._sync_ctx.all_gather_pp = capture
        full, indexer = c._resolve_kv_buffers(pool)
        if rank == 3:
            draft = SimpleNamespace(layer_num=1, page_size=2, kv_cache_layout="nhd",
                                    k_buffer=[torch.zeros(16, 1, 8, dtype=torch.uint8)],
                                    v_buffer=[torch.zeros(16, 1, 8, dtype=torch.uint8)],
                                    tp_replicated_draft_kv=True, flexkv_draft_window_tokens=4)
            if ring:
                draft.draft_ring_meta = SimpleNamespace(window_size=4)
                draft.dflash2_ring_format = '["torch.float8_e4m3fn","torch.uint8","nhd",2,4]'
            c._draft_kv_pools = (draft,)
            c._draft_cache_plan = c._build_local_draft_cache_plan(SimpleNamespace(), indexer)
            c._dsv4_layer_groups = c._draft_cache_plan.full_groups
        c._validate_pp_mamba_draft_cache()
        with pytest.raises(StopIteration):
            c._configure_mamba_registration(full, indexer)
        stages.append((c, full, indexer))

    namespaces = set()
    for rank, (c, full, indexer) in enumerate(stages):
        c._sync_ctx.all_gather_pp = lambda _: layouts
        c._configure_mamba_registration(full, indexer)
        assert c.model_config.pp_stage_num_layers == (4, 4, 4, 5)
        assert c.has_mamba_draft_tail == (rank == 3)
        assert c.cache_config.mamba.draft_ring == ring
        assert c.cache_config.mamba.snapshot_bytes == 4 * 2 * 2 * 8 * 4 + 4 * 16
        namespaces.add(c.cache_format_namespace)
        c.tp_client = Mock()
        if rank == 3:
            full = [b for g in c._dsv4_layer_groups for b in g["buffers"]]
        c._register_to_server(full, indexer)
        reg = c.tp_client.register_to_server.call_args.kwargs
        assert reg["layer_groups"] == c.model_config.pp_stage_layer_groups(rank)
        assert len(reg["mamba_handles_per_group"]) == (5 if rank == 3 else 1)
    assert len(namespaces) == 1
