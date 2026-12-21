"""FlexKV's vLLM connector on vLLM's own types (KVManager faked): layer groups and worker
registration, prefetch gating, PUT waits, failed GETs, SWA snapshots pinning blocks."""
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

pytest.importorskip("vllm", minversion="0.35.0", reason="needs vLLM >= 0.35.0: KVCacheGroup, "
                    "KVCacheTensor views, KVConnectorTransferResults")

from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheTensor, MLAAttentionSpec,
    create_kv_cache_views)
from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout  # noqa: E402
from vllm.v1.outputs import KVConnectorOutput  # noqa: E402

from flexkv.common.config import RankInfo, block_size_in_bytes_for_cache  # noqa: E402
from flexkv.common.request import KVResponseStatus  # noqa: E402
from flexkv.integration.config import FlexKVConfig, VllmKVGroup, VllmSWAGroups  # noqa: E402
from flexkv.integration.vllm import vllm_v1_adapter as adapter  # noqa: E402

G, NUM_BLOCKS = "model.layers", 16
WIDE_SPEC = AttentionSpec(block_size=16, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
NARROW_SPEC = AttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
WIDE, NARROW = WIDE_SPEC.page_size_bytes, NARROW_SPEC.page_size_bytes
BLOCK = 2 * WIDE + 2 * NARROW


def _gqa_config(mla_at=None):
    # One TP rank's four full-attention layers, pages alternating between two sizes.
    specs = {f"{G}.{i}.self_attn.attn": NARROW_SPEC if i % 2 else WIDE_SPEC for i in range(4)}
    if mla_at is not None:
        specs[f"{G}.{mla_at}.self_attn.attn"] = MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    wide, narrow = ([f"{G}.{i}.self_attn.attn" for i in ids] for ids in ((0, 2), (1, 3)))
    tensors = [KVCacheTensor(NUM_BLOCKS * BLOCK, wide, WIDE, BLOCK),  # blocks outermost
               KVCacheTensor(NUM_BLOCKS * BLOCK, narrow, NARROW, BLOCK, 2 * WIDE)]
    group = KVCacheGroup.from_layers(
        {name: FullAttentionManager.layer_config(spec) for name, spec in specs.items()})
    config = KVCacheConfig(num_blocks=NUM_BLOCKS, kv_cache_tensors=tensors,
                           kv_cache_groups=[group])
    config.kv_cache_layout = "BLHNC"
    return config


def _flexkv(config, tp_size=4):
    flexkv_config = FlexKVConfig()
    flexkv_config.model_config.tp_size = tp_size
    flexkv_config._configure_kv_layout_from_vllm_cache_config(config)
    return flexkv_config


def _register(flexkv_config, config):
    specs = config.kv_cache_groups[0].kv_cache_specs
    raw = torch.zeros(config.kv_cache_tensors[0].size, dtype=torch.int8)
    caches = {}
    for tensor in config.kv_cache_tensors:
        caches.update(zip(tensor.layers, create_kv_cache_views(
            raw, specs[tensor.layers[0]], config.num_blocks,
            VllmKVCacheLayout[config.kv_cache_layout], tensor, None), strict=True))
    connector = object.__new__(adapter.FlexKVWorkerConnector)
    connector.__dict__.update(flexkv_config=flexkv_config, enable_layerwise_transfer=False,
                              layerwise_counter_pool=None, tp_client=MagicMock())
    connector._register_layer_groups(caches, flexkv_config.vllm_kv_group, resume=False)
    return connector.tp_client.register_to_server.call_args.kwargs


def test_gqa_group_with_mixed_pages_gives_each_rank_its_heads():
    config = _gqa_config()
    flexkv_config = _flexkv(config)
    group, model = flexkv_config.vllm_kv_group, flexkv_config.model_config
    assert group.group_id == 0 and len(group.layer_names) == 4
    assert [(g.head_size, g.layer_indices, g.compress_ratio) for g in model.layer_groups] == [
        (WIDE, [0, 2], 16), (NARROW, [1, 3], 16)]
    assert (model.num_kv_heads, model.host_rank_copies) == (2 * 4, 4)
    assert block_size_in_bytes_for_cache(model, flexkv_config.cache_config) == 4 * BLOCK
    registration = _register(flexkv_config, config)
    assert [(lay.num_head, lay.head_size, lay.num_kv_heads, lay.kv_dim)
            for lay in registration["gpu_layouts"]] == [(2, WIDE // 2, 8, 1), (1, NARROW, 4, 1)]
    # Caches vLLM replicates on every rank, or led by MLA, are stored once.
    config.kv_tp_replicas = 4
    assert _flexkv(config).model_config.host_rank_copies == 1
    assert _flexkv(_gqa_config(mla_at=1)).model_config.host_rank_copies == 4
    with pytest.raises(ValueError, match="first layer is MLA"):
        _flexkv(_gqa_config(mla_at=0))


REQ, TASK, SNAPSHOT, PREFETCH = "req-0", 7, 11, 5


@pytest.fixture
def manager(monkeypatch):
    manager = MagicMock()
    manager.prefetch_async.return_value = PREFETCH
    manager.try_wait.return_value = {}
    manager.get_match.return_value = (9, np.zeros(32, dtype=bool))
    monkeypatch.setattr(adapter, "KVManager", MagicMock(return_value=manager))
    return manager


def _impl(role, config=None):
    impl = object.__new__(adapter.FlexKVConnectorV1Impl)
    config = config or FlexKVConfig()
    impl.__dict__.update(role=role, previous_scheduled_req_ids=set(), _bound_metadata=None,
                         connector=adapter.FlexKVSchedulerConnector(
                             config, RankInfo(model_config=config.model_config),
                             enable_layerwise_transfer=False)
                         if role == adapter.KVConnectorRole.SCHEDULER else None)
    return impl


def _request(num_tokens=40, reason=None, **fields):
    return SimpleNamespace(request_id=REQ, num_tokens=num_tokens, offload_kv_on_finish=False,
                           all_token_ids=list(range(num_tokens)), is_finished=lambda: bool(reason),
                           get_finished_reason=lambda: reason, **fields)


def _step(scheduler, num_computed=0, num_scheduled=0, block_ids=None):
    return scheduler.build_connector_meta(SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id=REQ, num_computed_tokens=num_computed)],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={REQ: num_scheduled}, preempted_req_ids=set(),
        new_block_ids_to_zero=None, finished_req_ids=set(),
        kv_connector_block_state=SimpleNamespace(get_block_ids=lambda req_id: block_ids)))


def test_prefetch_starts_on_arrival_and_gates_the_match(manager):
    scheduler = _impl(adapter.KVConnectorRole.SCHEDULER)
    connector = scheduler.connector
    connector.enable_prefetch = True
    request = _request()
    scheduler.on_new_request(request)
    assert list(manager.prefetch_async.call_args.kwargs["token_ids"]) == list(range(32))
    assert connector.get_num_new_matched_tokens(request, 16) == (None, False)
    manager.get_match.assert_not_called()
    manager.try_wait.return_value = {PREFETCH: SimpleNamespace()}
    assert connector.get_num_new_matched_tokens(request, 16) == (0, False)
    manager.get_match.assert_called_once()


def _put(task_id, launched_ago=0.0):
    task = adapter.FlexKVPutTask(task_id=task_id, request=SimpleNamespace(request_id=task_id),
                                 num_matched_tokens=0, num_unmatched_tokens=16)
    task.task_launch_time = time.perf_counter() - launched_ago
    return task


@pytest.mark.parametrize("wait_s,to_launch,launched_ago,waits", [
    (1.0, True, [], True), (0, True, [], False), (1.0, False, [0.5, 0.0], True),
    (1.0, False, [1.5, 0.0], False)])  # the oldest PUT is overdue
def test_vllm_waits_for_puts_to_free_blocks(manager, wait_s, to_launch, launched_ago, waits):
    scheduler = _impl(adapter.KVConnectorRole.SCHEDULER)
    connector = scheduler.connector
    connector.pending_free_wait_s = wait_s
    if to_launch:
        connector.tasks_to_launch[1] = _put(1)
    for i, ago in enumerate(launched_ago):
        connector.put_tasks[i] = [_put(i, ago)]
    assert scheduler.has_pending_block_frees() is waits


def test_failed_get_is_reported_by_the_workers_next_step(manager):
    scheduler, worker = (_impl(role) for role in adapter.KVConnectorRole)
    request = _request(num_tokens=33, reason=adapter.FinishReason.ABORT)
    scheduler.connector.req_id_to_task_dict[REQ] = TASK
    scheduler.connector.get_tasks[TASK] = [adapter.FlexKVGetTask(
        task_id=TASK, request=request, num_computed_tokens=0, num_new_matched_tokens=16)]
    manager.try_wait.return_value = {TASK: SimpleNamespace(status=KVResponseStatus.FAILED)}
    output = KVConnectorOutput()
    scheduler.update_connector_output(output)
    manager.try_wait.return_value = {}
    assert not output.finished_recving
    metadata = _step(scheduler)
    assert metadata.failed_recving == {REQ} and not _step(scheduler).failed_recving
    worker.bind_connector_metadata(metadata)
    assert worker.get_finished(set()) == (None, {REQ})


# A 200-token prompt: Full group 2 in 64-token blocks, two SWA groups in 32-token blocks.
BLOCK_IDS = ([20, 21, 22, 23, 24, 25, 26], [30, 31, 32, 33, 34, 35, 36], [10, 11, 12, 13])
WINDOW = [22, 23, 24, 25, 32, 33, 34, 35]


def test_prompt_end_snapshot_pins_its_blocks_until_it_lands(manager):
    config = FlexKVConfig()
    config.cache_config.tokens_per_block = 64
    config.vllm_kv_group = VllmKVGroup(2, ("layers.0.attn",), swa=VllmSWAGroups(
        group_ids=(0, 1), block_size=32, window_blocks=4, block_bytes=1024,
        region_layer_names=("layers.0.attn.swa_cache",)))
    scheduler = _impl(adapter.KVConnectorRole.SCHEDULER, config)
    blocks = [SimpleNamespace(block_id=i, ref_cnt=1) for i in range(40)]

    def add_refs(delta):
        return lambda bs: [setattr(b, "ref_cnt", b.ref_cnt + delta) for b in bs]
    scheduler.bind_kv_cache_manager(SimpleNamespace(block_pool=SimpleNamespace(
        blocks=blocks, null_block=blocks[0], touch=add_refs(1), free_blocks=add_refs(-1))))
    manager.put_match.return_value = (SNAPSHOT, np.ones(192, dtype=bool))
    manager.launch.side_effect = lambda task_ids, **kwargs: list(task_ids)
    request = _request(200, num_prompt_tokens=200, num_computed_tokens=0,
                       num_in_flight_tokens=0, num_stale_output_tokens=0)
    scheduler.on_new_request(request)
    pinned = [10, 11, 12] + WINDOW
    _step(scheduler, 0, 128, BLOCK_IDS)  # the snapshot point is in the next chunk
    _step(scheduler, 128, 72, BLOCK_IDS)
    assert [blocks[i].ref_cnt for i in pinned] == [2] * len(pinned)
    request.num_computed_tokens, request.num_in_flight_tokens = 200, 72
    scheduler.update_connector_output(KVConnectorOutput())
    manager.put_match.assert_not_called()  # the window is still being written
    request.num_in_flight_tokens = 0
    scheduler.update_connector_output(KVConnectorOutput())
    launch = manager.launch.call_args.kwargs
    assert list(launch["slot_mappings"][0][::64] // 64) == [10, 11, 12]
    assert list(launch["swa_slot_mappings"][0][::64] // 64) == WINDOW
    manager.try_wait.return_value = {SNAPSHOT: SimpleNamespace(status=KVResponseStatus.SUCCESS)}
    scheduler.update_connector_output(KVConnectorOutput())
    assert [blocks[i].ref_cnt for i in pinned] == [1] * len(pinned)
