from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flexkv.integration.sglang.connector import FlexKVConnector

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("fallback", [False, True])
def test_scheduler_reuses_only_the_committed_span_on_fallback(fallback):
    connector = FlexKVConnector.__new__(FlexKVConnector)
    handle = object()
    connector._prefetch_sessions = {"req": handle}
    connector._prefetch_result_sessions = {}
    connector._prefetch_loaded_tokens = {}
    connector._prefetch_loaded_spans = {}
    connector._sync_ctx = SimpleNamespace(is_sync_leader=True, needs_sync=False)
    snapshot = SimpleNamespace(
        terminal=False, fallback=fallback, lease_valid=True, loaded_tokens=4, l3_loaded_spans=((8, 12),),
    )
    connector.kv_manager = Mock(progress_prefetch=Mock(return_value={handle: snapshot}))
    assert connector._check_chunked_prefetch("req") is fallback
    assert connector._prefetch_result_sessions == ({"req": handle} if fallback else {})
    assert connector._prefetch_loaded_spans == ({"req": ((8, 12),)} if fallback else {})
    connector.kv_manager.release_prefetch.assert_not_called()
