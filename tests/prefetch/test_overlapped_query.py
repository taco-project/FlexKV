from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from flexkv.prefetch import planner as planner_module
from flexkv.prefetch.planner import MooncakeChunkPlanner
from flexkv.prefetch.types import PrefetchOptions

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("swa_aware", [False, True])
def test_query_progress_contains_a_confirmed_prefix_and_its_checkpoints(monkeypatch, swa_aware):
    next_window = Event()
    resume = Event()
    hashes = np.arange(300)
    planner = MooncakeChunkPlanner.__new__(MooncakeChunkPlanner)
    planner.block_size = 4
    planner.block_bytes = 16
    planner.swa_slot_bytes = 4
    planner.max_pinned_bytes = 1 << 20
    planner.cache = SimpleNamespace(
        remote_cache_engine=SimpleNamespace(_build_pool_key=lambda h, kind: (int(h), kind.name)),
        swa_op_constructor=SimpleNamespace(enabled=True),
    )
    monkeypatch.setattr(
        planner_module, "SequenceMeta",
        lambda *args, **kwargs: SimpleNamespace(num_blocks=len(hashes), block_hashes=hashes),
    )

    def exists(keys):
        if keys[0][0] == 256:
            next_window.set()
            assert resume.wait(timeout=5)
        return [int(kind == "KV" or hash_id in {127, 299}) for hash_id, kind in keys]

    planner._query_client = SimpleNamespace(
        batch_exists=lambda keys: sum(exists(keys)),
        batch_exists_impl=exists,
    )
    with ThreadPoolExecutor(max_workers=1) as planner.executor:
        context = planner.begin(np.arange(1200, dtype=np.int64), None, 0,
                                PrefetchOptions(overlap_exists=True, swa_aware=swa_aware))
        try:
            assert next_window.wait(timeout=5)
            assert not planner.metadata_done(context)
            assert planner.remote_match_tokens(context) == (512 if swa_aware else 1024)
            assert context.checkpoints == ((512,) if swa_aware else ())
        finally:
            resume.set()
        context.future.result(timeout=5)
        assert planner.remote_match_tokens(context) == 1200
        assert context.checkpoints == ((512, 1200) if swa_aware else ())
