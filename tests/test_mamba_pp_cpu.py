"""CPU-only unit tests for single-node PP adaptation of PoolId.MAMBA."""
import pytest
import torch

from flexkv.common.config import (
    CacheConfig,
    LayerGroupSpec,
    ModelConfig,
    configure_mamba_pool,
    recompute_cache_block_counts,
)

pytestmark = pytest.mark.unit


def _make_pp2_mamba_configs(stage_counts=(2, 2)):
    full_groups = [
        LayerGroupSpec(num_layers=2, num_kv_heads=2, head_size=64, layer_indices=[0, 2], dtype=torch.bfloat16),
        LayerGroupSpec(num_layers=2, num_kv_heads=2, head_size=64, layer_indices=[4, 6], dtype=torch.bfloat16),
    ]
    model_cfg = ModelConfig(
        num_layers=8,
        num_kv_heads=4,
        head_size=64,
        kv_dim=2,
        dtype=torch.bfloat16,
        tp_size=2,
        pp_size=2,
        dp_size=1,
        cp_size=1,
        nnodes=1,
        layer_groups=full_groups,
        pp_stage_group_counts=(1, 1),
        pp_stage_num_layers=(4, 4),
    )
    model_cfg.freeze()

    stage0_mamba = [
        LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=128, layer_indices=[1, 3], dtype=torch.bfloat16),
        LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=64, layer_indices=[1, 3], dtype=torch.float32),
    ][: stage_counts[0]]
    stage1_mamba = [
        LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=128, layer_indices=[5, 7], dtype=torch.bfloat16),
        LayerGroupSpec(num_layers=2, num_kv_heads=1, head_size=64, layer_indices=[5, 7], dtype=torch.float32),
    ][: stage_counts[1]]
    mamba_groups = stage0_mamba + stage1_mamba

    cache_cfg = CacheConfig(
        tokens_per_block=16,
        enable_cpu=True,
        num_cpu_blocks=64,
        _user_cpu_cache_gb=1.0,
        cpu_mamba_cache_ratio=0.1,
    )
    configure_mamba_pool(
        model_cfg,
        cache_cfg,
        mamba_groups,
        pp_stage_group_counts=stage_counts,
    )
    return model_cfg, cache_cfg, stage0_mamba, stage1_mamba


def test_configure_mamba_pool_pp2_and_recompute_idempotent():
    model_cfg, cache_cfg, s0, s1 = _make_pp2_mamba_configs((2, 2))
    mcfg = cache_cfg.mamba
    assert mcfg is not None and mcfg.enabled
    assert mcfg.has_pp_stage_layout
    assert mcfg.pp_stage_group_counts == (2, 2)
    assert mcfg.pp_stage_layer_groups(0) == s0
    assert mcfg.pp_stage_layer_groups(1) == s1

    expected_per_rank = sum(g.num_layers * g.num_kv_heads * g.head_size * g.dtype.itemsize for g in s0 + s1)
    assert mcfg.snapshot_bytes == model_cfg.tp_size * expected_per_rank

    # Idempotent recompute must preserve pp_stage_group_counts and slot counts
    changed = recompute_cache_block_counts(model_cfg, cache_cfg)
    assert not changed
    assert cache_cfg.mamba.pp_stage_group_counts == (2, 2)


def test_configure_mamba_pool_pp2_empty_stage():
    model_cfg, cache_cfg, s0, s1 = _make_pp2_mamba_configs((2, 0))
    mcfg = cache_cfg.mamba
    assert mcfg.pp_stage_layer_groups(0) == s0
    assert mcfg.pp_stage_layer_groups(1) == []


def test_mamba_pp2_rejects_bad_group_counts():
    model_cfg, cache_cfg, s0, s1 = _make_pp2_mamba_configs((2, 2))
    with pytest.raises(ValueError, match="Invalid Mamba pp_stage_group_counts"):
        configure_mamba_pool(model_cfg, cache_cfg, s0 + s1, pp_stage_group_counts=(2, 1))


def test_glm53_pp4_pp1_stage_local_full_and_indexer_mapping():
    """PP1 (global layers 11..21, DSA [11, 15, 19]) must map FULL + indexer to [0, 4, 8] in 11 buckets."""
    from flexkv.common.config import build_layer_member_map

    pp1_num_layers = 11
    pp1_start = 11
    global_dsa_ids = [11, 15, 19]
    indexer_raw_indices = [0, 1, 2]  # positions within full_kv_pool

    full_local = [i - pp1_start for i in global_dsa_ids]
    indexer_local = [global_dsa_ids[idx] - pp1_start for idx in indexer_raw_indices]
    assert full_local == [0, 4, 8]
    assert indexer_local == [0, 4, 8]

    full_specs = [
        LayerGroupSpec(
            num_layers=3, num_kv_heads=1, head_size=576,
            layer_indices=full_local, dtype=torch.float8_e4m3fn,
        ),
        LayerGroupSpec(
            num_layers=3, num_kv_heads=1, head_size=8448,
            layer_indices=indexer_local, compress_ratio=64, dtype=torch.uint8,
        ),
    ]
    member_map = build_layer_member_map(full_specs, pp1_num_layers)
    buckets = member_map.members
    assert len(buckets) == 11
    assert buckets[0] == ((0, 0), (1, 0))
    assert buckets[4] == ((0, 1), (1, 1))
    assert buckets[8] == ((0, 2), (1, 2))
    for i in range(11):
        if i not in (0, 4, 8):
            assert buckets[i] == ()

    # Global layer indices must be rejected strictly rather than silently expanding buckets.
    bad_specs = [
        LayerGroupSpec(
            num_layers=3, num_kv_heads=1, head_size=576,
            layer_indices=global_dsa_ids, dtype=torch.float8_e4m3fn,
        ),
    ]
    with pytest.raises(IndexError):
        build_layer_member_map(bad_specs, pp1_num_layers)


@pytest.mark.parametrize("lose_ack", [False, True])
def test_pp_load_children_share_generation_and_release_parent_after_both_stages(lose_ack):
    from types import SimpleNamespace
    import numpy as np
    from flexkv.cache.cache_engine import TransferPlanHandle
    from flexkv.common.pool import PoolId
    from flexkv.common.transfer import TransferOpGraph, TransferOp, TransferType
    from flexkv.kvtask import KVTask, KVTaskEngine, TaskStatus, TaskType
    from flexkv.server.request import DP_TASK_SEQUENCE_BITS, PP_STAGE_SEQUENCE_START

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.model_config = SimpleNamespace(pp_size=2)
    engine.cache_config = SimpleNamespace(tokens_per_block=4)
    engine.cache_engine = SimpleNamespace(slot_mapping_to_block_ids=lambda slots, stride: slots[::stride] // stride)
    submitted = []
    def submit(graphs):
        submitted.extend(graphs)
        if lose_ack and len(submitted) == 2:
            raise ConnectionError("ack lost after dispatch")

    engine.transfer_handles = [SimpleNamespace(submit_batch=submit, shutdown=lambda: None)]
    engine.graph_to_task = {}
    graph = TransferOpGraph.create_empty_graph()
    for pool in (PoolId.FULL_KV, PoolId.MAMBA):
        graph.add_transfer_op(TransferOp(
            graph.graph_id, TransferType.H2D, np.array([3]), np.array([-1]), pool_id=pool,
        ))
    parent_id = (7 << DP_TASK_SEQUENCE_BITS) | 19
    released = []
    plan = TransferPlanHandle(lambda: released.append("complete"), lambda: released.append("abort"))
    parent = KVTask(parent_id, TaskType.GET, -1, False, TaskStatus.UNREADY, np.arange(4),
                    np.arange(4), None, graph, np.ones(4, dtype=bool), plan, {}, dp_client_id=2)
    engine.tasks = {parent_id: parent}
    first_child = engine.launch_pp_stage_load(parent_id, 0, np.arange(4), np.array([10]))
    if lose_ack:
        with pytest.raises(ConnectionError, match="ack lost"):
            engine.launch_pp_stage_load(parent_id, 1, np.arange(4) + 8, np.array([11]))
        assert released == []
        second_child, = set(engine.tasks) - {first_child, parent_id}
    else:
        second_child = engine.launch_pp_stage_load(parent_id, 1, np.arange(4) + 8, np.array([11]))
    children = [first_child, second_child]
    assert len(set(children)) == 2
    for rank, (child, submitted_graph) in enumerate(zip(children, submitted, strict=True)):
        assert child >> DP_TASK_SEQUENCE_BITS == 7
        assert child & PP_STAGE_SEQUENCE_START
        assert engine.tasks[child].dp_client_id == 2
        assert [(op.target_pp_rank, op.dst_block_ids.tolist()) for op in submitted_graph._op_map.values()] == [
            (rank, [2 * rank]), (rank, [rank + 10]),
        ]
    engine.tasks[children[0]].callback()
    assert released == []
    engine.tasks[children[1]].callback.abort()
    assert parent.status == TaskStatus.FAILED
    assert released == ["abort"]


def test_store_batch_rolls_back_earlier_reservation_on_error():
    from types import SimpleNamespace
    import numpy as np
    from flexkv.kvtask import KVTaskEngine

    engine = KVTaskEngine.__new__(KVTaskEngine)
    engine.tasks = {}
    cancelled = []

    def reserve(*, task_id, **kwargs):
        if task_id == 8:
            raise ValueError("bad PUT member")
        engine.tasks[task_id] = SimpleNamespace(graph=SimpleNamespace(num_ops=1))
        return task_id, np.ones(4, dtype=bool)

    def cancel(task_id):
        cancelled.append(task_id)
        engine.tasks.pop(task_id, None)

    engine.put_match = reserve
    engine._cancel_task = cancel
    with pytest.raises(ValueError, match="bad PUT member"):
        engine.put_match_batch([dict(task_id=i, token_ids=np.arange(4)) for i in (7, 8)])
    assert cancelled == [7, 8]
    assert not engine.tasks
