from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from flexkv.integration.sglang.connector import FlexKVConnector

_DICTS = (
    "_pending_lookups", "_pending_lookup_contexts", "_ongoing_prefetches", "_prefetch_contexts",
    "_prefetch_planned_tokens", "_prefetch_loaded_tokens", "_prefetch_sessions",
    "_prefetch_result_sessions", "_prefetch_loaded_spans", "_inflight_stores",
    "_inflight_store_contexts", "_inflight_loads", "_launched_load_contexts",
    "_prepared_layerwise_loads",
)


def make_connector(leader=True, needs_sync=False, **attrs):
    """A FlexKVConnector past __init__: KVManager and the cross-rank sync faked."""
    c = FlexKVConnector.__new__(FlexKVConnector)
    for name in _DICTS:
        setattr(c, name, {})
    c.__dict__.update(
        page_size=1, kv_manager=MagicMock(), _swa_kv_pool=None, _chunked_prefetch=False,
        _prefetch_enabled=True, _launched_load_tids=[], _completed_layerwise=[],
        _layerwise_batch_launch_error=None, layer_done_counter=None, enable_layerwise=False,
        _sync_ctx=SimpleNamespace(
            is_sync_leader=leader, needs_sync=needs_sync, world_rank=0, is_pp_active=False,
            should_send_slot_mapping_to_remote=False, is_cross_node_pp=False,
            scatter=MagicMock(), all_reduce_min=MagicMock(return_value=0)),
    )
    c.__dict__.update(attrs)
    return c


@pytest.fixture(name="make_connector")
def _make_connector():
    return make_connector
