"""Regression tests for GLM DSA page-packed indexer transfer geometry."""

from types import SimpleNamespace

import pytest
import torch

from flexkv.common.config import LayerGroupSpec
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.integration.sglang.connector import FlexKVConnector
from flexkv.server.client import KVTPClient
from flexkv.transfer.worker import _validate_multi_group_chunk_layout


pytestmark = pytest.mark.unit

PAGE_SIZE = 64
INDEX_HEAD_SIZE = 8448
MAIN_HEAD_SIZE = 576
NUM_LAYERS = 78
ACTIVE_INDEXER_LAYERS = [0, 1] + list(range(5, NUM_LAYERS, 4))


def _groups(compress_ratio: int):
    return [
        LayerGroupSpec(
            num_layers=NUM_LAYERS,
            num_kv_heads=1,
            head_size=MAIN_HEAD_SIZE,
            layer_indices=list(range(NUM_LAYERS)),
            compress_ratio=1,
            dtype=torch.bfloat16,
        ),
        LayerGroupSpec(
            num_layers=NUM_LAYERS,
            num_kv_heads=1,
            head_size=INDEX_HEAD_SIZE,
            layer_indices=list(range(NUM_LAYERS)),
            compress_ratio=compress_ratio,
            dtype=torch.uint8,
        ),
    ]


def test_connector_describes_one_indexer_row_per_page():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = PAGE_SIZE
    connector.rank_info = SimpleNamespace(num_layers_per_pp_stage=NUM_LAYERS)

    indexer_buffers = [
        torch.empty((1, INDEX_HEAD_SIZE), dtype=torch.uint8)
        for _ in range(NUM_LAYERS)
    ]
    group = connector._compact_indexer_buffers(
        indexer_buffers,
        [False] * NUM_LAYERS,
        layer_shard_enabled=False,
    )
    specs = connector._build_indexer_layer_group_specs(
        [torch.empty((1, 1, MAIN_HEAD_SIZE), dtype=torch.bfloat16)], group
    )

    assert specs[1].head_size == INDEX_HEAD_SIZE
    assert specs[1].compress_ratio == PAGE_SIZE


@pytest.mark.parametrize(
    ("kv_dtype", "expected_block_bytes"),
    [(torch.bfloat16, 2_976_512), (torch.float8_e4m3fn, 1_534_720)],
    ids=["bf16", "raw-fp8"],
)
def test_glm53_flash_dsa_subpool_registration(kv_dtype, expected_block_bytes):
    page_size = 256
    index_kpool = 4
    num_layers = 11
    kv_width = 512
    index_row_bytes = page_size // index_kpool * (128 + 4)
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = page_size
    connector.rank_info = SimpleNamespace(num_layers_per_pp_stage=num_layers)
    connector.model_config = SimpleNamespace(kv_dim=1, num_kv_heads=1)
    connector._label = "glm53-flash-dsa-subpool"
    registered = {}
    connector.tp_client = SimpleNamespace(register_to_server=registered.update)

    kv = [
        torch.empty((page_size, 1, kv_width), dtype=kv_dtype)
        for _ in range(num_layers)
    ]
    index = [
        torch.empty((1, index_row_bytes), dtype=torch.uint8) for _ in range(num_layers)
    ]
    index_group = connector._compact_indexer_buffers(
        index, [False] * num_layers, layer_shard_enabled=False
    )
    connector._register_standard_to_server(kv, index_group)

    main_layout, index_layout = registered["gpu_layouts"]
    specs = registered["layer_groups"]
    assert main_layout.tokens_per_block == page_size
    assert index_layout.tokens_per_block == 1
    assert specs[1].compress_ratio == page_size
    assert specs[1].head_size == index_layout.head_size == 8448
    assert specs[1].layer_indices == list(range(num_layers))
    _validate_multi_group_chunk_layout(
        specs[1].head_size,
        index_layout.head_size,
        group_index=1,
        group_tpb=page_size // specs[1].compress_ratio,
        layout_tpb=index_layout.tokens_per_block,
        head_size=specs[1].head_size,
        compress_ratio=specs[1].compress_ratio,
    )
    host_layout = KVCacheLayout(
        type=KVCacheLayoutType.BLOCKFIRST,
        num_layer=num_layers,
        num_block=1,
        tokens_per_block=page_size,
        num_head=1,
        head_size=kv_width,
        kv_dim=1,
        layer_groups=specs,
    )
    assert host_layout.get_block_stride() == expected_block_bytes


def test_stage_local_indexer_ids_follow_full_attention_layers():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = PAGE_SIZE
    connector.rank_info = SimpleNamespace(num_layers_per_pp_stage=7)
    indexers = [torch.empty((1, INDEX_HEAD_SIZE), dtype=torch.uint8) for _ in range(3)]
    group = connector._compact_indexer_buffers(indexers, [False, True, False], layer_shard_enabled=False)
    specs = connector._build_indexer_layer_group_specs(
        [torch.empty((1, 1, MAIN_HEAD_SIZE))], group, attention_layer_ids=[0, 3, 6]
    )
    assert specs[0].layer_indices == [0, 3, 6]
    assert specs[1].layer_indices == [0, 6]


def test_connector_compacts_hy4_skip_topk_indexer_group_for_ordinary_cp():
    skip_mask = [i not in ACTIVE_INDEXER_LAYERS for i in range(NUM_LAYERS)]
    buffers = [
        torch.empty(
            (0 if skip_mask[i] else 11, INDEX_HEAD_SIZE), dtype=torch.uint8
        )
        for i in range(NUM_LAYERS)
    ]

    group = FlexKVConnector._compact_indexer_buffers(
        buffers,
        skip_mask,
        # Ordinary CP keeps a complete cache pool on every CP rank.
        layer_shard_enabled=False,
    )

    assert group.logical_layer_count == NUM_LAYERS
    assert list(group.layer_indices) == ACTIVE_INDEXER_LAYERS
    assert len(group.buffers) == 21
    assert all(buffer.shape == (11, INDEX_HEAD_SIZE) for buffer in group.buffers)


def test_connector_rejects_indexer_dedup_with_cp_layer_split():
    with pytest.raises(RuntimeError, match="CP DSA cache layer split"):
        FlexKVConnector._compact_indexer_buffers(
            [torch.empty((1, INDEX_HEAD_SIZE), dtype=torch.uint8)],
            [False],
            layer_shard_enabled=True,
        )


def test_connector_compact_group_keeps_original_layer_member_ids():
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = PAGE_SIZE
    connector.rank_info = SimpleNamespace(num_layers_per_pp_stage=3)
    active0 = torch.empty((11, INDEX_HEAD_SIZE), dtype=torch.uint8)
    skipped = torch.empty((0, INDEX_HEAD_SIZE), dtype=torch.uint8)
    active2 = torch.empty((11, INDEX_HEAD_SIZE), dtype=torch.uint8)
    group = connector._compact_indexer_buffers(
        [active0, skipped, active2],
        [False, True, False],
        layer_shard_enabled=False,
    )

    specs = connector._build_indexer_layer_group_specs(
        [torch.empty((1, 1, MAIN_HEAD_SIZE), dtype=torch.bfloat16)], group
    )

    assert specs[0].layer_indices == [0, 1, 2]
    assert specs[1].num_layers == 2
    assert specs[1].layer_indices == [0, 2]


def test_tp_client_rejects_inconsistent_compact_group_registration():
    client = KVTPClient.__new__(KVTPClient)
    spec = LayerGroupSpec(
        num_layers=2,
        num_kv_heads=1,
        head_size=INDEX_HEAD_SIZE,
        layer_indices=[0, 2],
        compress_ratio=PAGE_SIZE,
        dtype=torch.uint8,
    )
    layout = KVCacheLayout(
        type=KVCacheLayoutType.LAYERFIRST,
        num_layer=1,
        num_block=11,
        tokens_per_block=1,
        num_head=1,
        head_size=INDEX_HEAD_SIZE,
        kv_dim=1,
        num_kv_heads=1,
    )

    with pytest.raises(ValueError, match="multi-group layer count mismatch"):
        client.register_to_server(
            kv_caches=[torch.empty((1, 1, MAIN_HEAD_SIZE))],
            kv_layout=layout,
            layer_groups=[spec],
            gpu_layouts=[layout],
            handles_per_group=[
                [torch.empty((11, INDEX_HEAD_SIZE), dtype=torch.uint8)]
            ],
        )


def test_connector_aliases_skip_topk_zero_row_indexer_buffers():
    active0 = torch.empty((11, INDEX_HEAD_SIZE), dtype=torch.uint8)
    skipped = torch.empty((0, INDEX_HEAD_SIZE), dtype=torch.uint8)
    active2 = torch.empty((11, INDEX_HEAD_SIZE), dtype=torch.uint8)

    resolved = FlexKVConnector._alias_empty_indexer_buffers(
        [active0, skipped, active2]
    )

    assert resolved == [active0, active0, active2]
    assert resolved[1].data_ptr() != 0


def test_connector_rejects_leading_skip_topk_placeholder():
    skipped = torch.empty((0, INDEX_HEAD_SIZE), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="leading skip-topk"):
        FlexKVConnector._alias_empty_indexer_buffers([skipped])


def test_corrected_glm_dsa_block_arithmetic():
    groups = _groups(PAGE_SIZE)
    layout = KVCacheLayout(
        type=KVCacheLayoutType.BLOCKFIRST,
        num_layer=NUM_LAYERS,
        num_block=1,
        tokens_per_block=PAGE_SIZE,
        num_head=1,
        head_size=MAIN_HEAD_SIZE,
        # GLM combined-KV stores one KV stream per group in this pool.
        kv_dim=1,
        layer_groups=groups,
    )
    # GLM combined-KV has kv_dim=1; the final factor is BF16 bytes.
    main = NUM_LAYERS * PAGE_SIZE * MAIN_HEAD_SIZE * 2
    indexer = NUM_LAYERS * INDEX_HEAD_SIZE
    assert main == 5_750_784
    assert indexer == 658_944
    assert layout.get_block_stride() == 6_409_728
    assert layout.kv_shape == torch.Size([1, 6_409_728])


def test_hy4_compact_indexer_block_arithmetic():
    groups = [
        LayerGroupSpec(
            num_layers=NUM_LAYERS,
            num_kv_heads=1,
            head_size=MAIN_HEAD_SIZE,
            layer_indices=list(range(NUM_LAYERS)),
            compress_ratio=1,
            dtype=torch.bfloat16,
        ),
        LayerGroupSpec(
            num_layers=len(ACTIVE_INDEXER_LAYERS),
            num_kv_heads=1,
            head_size=INDEX_HEAD_SIZE,
            layer_indices=ACTIVE_INDEXER_LAYERS,
            compress_ratio=PAGE_SIZE,
            dtype=torch.uint8,
        ),
    ]
    layout = KVCacheLayout(
        type=KVCacheLayoutType.BLOCKFIRST,
        num_layer=NUM_LAYERS,
        num_block=1,
        tokens_per_block=PAGE_SIZE,
        num_head=1,
        head_size=MAIN_HEAD_SIZE,
        kv_dim=1,
        layer_groups=groups,
    )

    main = NUM_LAYERS * PAGE_SIZE * MAIN_HEAD_SIZE * 2
    compact_indexer = len(ACTIVE_INDEXER_LAYERS) * INDEX_HEAD_SIZE
    assert compact_indexer == 177_408
    assert layout.get_block_stride() == 5_928_192
    assert layout.kv_shape == torch.Size([1, 5_928_192])


def test_old_ratio_1_geometry_is_rejected_before_transfer():
    with pytest.raises(ValueError, match="group_chunk=540672.*layout_chunk=8448"):
        _validate_multi_group_chunk_layout(
            PAGE_SIZE * INDEX_HEAD_SIZE,
            INDEX_HEAD_SIZE,
            group_index=1,
            group_tpb=PAGE_SIZE,
            layout_tpb=1,
            head_size=INDEX_HEAD_SIZE,
            compress_ratio=1,
        )


def test_corrected_geometry_passes_fail_fast_check():
    _validate_multi_group_chunk_layout(
        INDEX_HEAD_SIZE,
        INDEX_HEAD_SIZE,
        group_index=1,
        group_tpb=1,
        layout_tpb=1,
        head_size=INDEX_HEAD_SIZE,
        compress_ratio=PAGE_SIZE,
    )
