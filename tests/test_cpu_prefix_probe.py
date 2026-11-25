"""Native metadata observations: no transfer worker, KV bytes, or GPU."""
# Native imports follow the optional-extension gate.
# ruff: noqa: E402

from collections import OrderedDict, deque
import threading

import numpy as np
import pytest
import torch

pytest.importorskip("flexkv.c_ext")

from flexkv.cache.cache_engine import GlobalCacheEngine
from flexkv.common.block import SequenceMeta
from flexkv.common.config import CacheConfig, ModelConfig, SWAPoolConfig
from flexkv.common.tracer import FlexKVTracer
from flexkv.kvmanager import KVManager
from flexkv.kvtask import KVTaskEngine
from flexkv.server.request import CpuPrefixProbeSpec

pytestmark = pytest.mark.unit
PAGE = 256
NAMESPACE = ["unit:cpu-probe"]


def engine(swa=False):
    config = CacheConfig(tokens_per_block=PAGE, num_cpu_blocks=1024,
                         enable_cpu=True, enable_ssd=False, enable_remote=False)
    if swa:
        config.swa = SWAPoolConfig(enabled=True, num_slots=16, num_swa_layers=1,
                                   bytes_per_token_per_layer=64)
        config.enable_swa_transfer = True
    model = ModelConfig(num_layers=4, num_kv_heads=1, head_size=576, kv_dim=1)
    # Construct real metadata/task state without starting TransferManager.
    result = KVTaskEngine.__new__(KVTaskEngine)
    result.model_config, result.cache_config = model, config
    result.cache_engine = GlobalCacheEngine(config, model)
    result.transfer_handles = []
    result.tasks, result.prefetch_tasks, result.graph_to_task = {}, {}, {}
    result.uncompleted_ops, result.uncompleted_op_results, result.uncompleted_graphs = {}, {}, {}
    result.required_completed_count = 0
    result.task_id_counter = 0
    result.task_id_lock = threading.Lock()
    result.running_tasks = 0
    result.max_inflight_prefetches = 0
    result._prefetch_queue = deque()
    result._runtime = None
    result._terminal_tasks = OrderedDict()
    result.tracer = FlexKVTracer()
    return result


def tokens(family=0):
    return np.random.default_rng(11313 + family).integers(0, 60000, size=4096, dtype=np.int64)


def insert(e, ids, ready=True):
    sequence = SequenceMeta(ids, PAGE, NAMESPACE)
    cpu = e.cache_engine.cpu_cache_engine
    match = cpu.match(sequence)
    blocks = cpu.take(num_required_blocks=sequence.num_blocks - match.num_matched_blocks)
    node = cpu.insert(sequence, blocks, is_ready=ready, match_result=match)
    return node, blocks


def spec(ids, begin=0, end=None, namespace=None, swa=False, page=PAGE):
    sequence = SequenceMeta(ids, page, NAMESPACE if namespace is None else namespace)
    return CpuPrefixProbeSpec(np.asarray(sequence.block_hashes, dtype=np.int64), begin,
                              sequence.num_blocks if end is None else end, page, swa)


def test_ranges_namespaces_and_empty_match_real_get():
    e, ids = engine(), tokens()
    insert(e, ids[:3072])
    queries = [spec(ids), spec(ids, begin=4), spec(ids, end=6), spec(ids, begin=12),
               spec(tokens(1)), spec(ids, namespace=["another-namespace"]), spec(ids, begin=16)]
    expected = [3072, 2048, 1536, 0, 0, 0, 0]
    hits, errors = e.peek_cpu_prefix_batch(queries)
    assert hits == expected and errors == [None] * len(queries)
    for i, (query, wanted) in enumerate(zip(queries, expected)):
        query_ids = tokens(1) if i == 4 else ids
        namespace = ["another-namespace"] if i == 5 else NAMESPACE
        mask = np.zeros(len(query_ids), dtype=bool)
        mask[query.block_start * PAGE:query.block_end * PAGE] = True
        task, matched = e.get_match(query_ids, token_mask=mask, cpu_only=True, namespace=namespace)
        assert int(matched.sum()) == wanted
        e.cancel_tasks([task])
    assert not e.tasks and not e.graph_to_task


def test_repeated_probe_creates_no_task_pin_or_cache_allocation():
    e, ids = engine(), tokens()
    node, _ = insert(e, ids[:3072])
    cpu = e.cache_engine.cpu_cache_engine
    before = (e.task_id_counter, cpu.mempool.num_free_blocks, node.get_lock_cnt())
    for _ in range(100):
        assert e.peek_cpu_prefix_batch([spec(ids)])[0] == [3072]
    assert before == (e.task_id_counter, cpu.mempool.num_free_blocks, node.get_lock_cnt())
    assert not e.tasks and not e.graph_to_task


def test_partial_invalid_items_do_not_erase_valid_observations():
    e, ids = engine(), tokens()
    insert(e, ids[:3072])
    invalid = [CpuPrefixProbeSpec(np.array([1.0]), 0, 1, PAGE),
               CpuPrefixProbeSpec(np.array([1], dtype=np.int64), True, 1, PAGE),
               CpuPrefixProbeSpec(np.array([1], dtype=np.int64), 0, 2, PAGE),
               spec(ids, page=128)]
    hits, errors = e.peek_cpu_prefix_batch([spec(ids), *invalid, spec(ids, begin=4)])
    assert hits == [3072, None, None, None, None, 2048]
    assert errors[0] is errors[-1] is None and all(errors[1:-1])
    assert not e.tasks and not e.graph_to_task


def test_unready_prefix_is_not_reported_as_available():
    e, ids = engine(), tokens()
    insert(e, ids[:2048], ready=False)
    assert e.peek_cpu_prefix_batch([spec(ids)])[0] == [0]


def test_observation_does_not_promote_lru_or_prevent_eviction():
    e = engine()
    _, older_blocks = insert(e, tokens()[:PAGE])
    insert(e, tokens(1)[:PAGE])
    for _ in range(20):
        assert e.peek_cpu_prefix_batch([spec(tokens()[:PAGE])])[0] == [PAGE]
    evicted = torch.empty(16, dtype=torch.int64)
    assert e.cache_engine.cpu_cache_engine.index.evict(evicted, 1) == 1
    assert int(evicted[0]) == int(older_blocks[0])


def test_swa_uses_exact_checkpoint_without_reserving_or_pinning():
    e, ids = engine(swa=True), tokens()
    cpu = e.cache_engine.cpu_cache_engine
    anchor, _ = insert(e, ids[:1024])
    cpu.index.set_swa(anchor, int(cpu._alloc_swa_slot()))
    insert(e, ids[:2048])
    before = (anchor.get_lock_cnt(), anchor.swa_lock_ref, cpu.swa_pool.num_used, cpu.mempool.num_free_blocks)
    queries = [spec(ids, swa=True), spec(ids, begin=2, swa=True), spec(ids, end=3, swa=True)]
    for _ in range(30):
        assert e.peek_cpu_prefix_batch(queries)[0] == [1024, 512, 0]
    assert before == (anchor.get_lock_cnt(), anchor.swa_lock_ref, cpu.swa_pool.num_used, cpu.mempool.num_free_blocks)
    assert not e.tasks and not e.graph_to_task
    for query, wanted in zip(queries, [1024, 512, 0]):
        mask = np.zeros(len(ids), dtype=bool)
        mask[query.block_start * PAGE:query.block_end * PAGE] = True
        task, matched = e.get_match(ids, token_mask=mask, cpu_only=True, namespace=NAMESPACE, swa_aware=True)
        assert int(matched.sum()) == wanted
        e.cancel_tasks([task])
    assert before == (anchor.get_lock_cnt(), anchor.swa_lock_ref, cpu.swa_pool.num_used, cpu.mempool.num_free_blocks)


def test_in_process_manager_uses_same_observation_api():
    e, ids = engine(), tokens()
    insert(e, ids[:1024])
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = False
    manager.kv_task_engine = e
    assert manager.peek_cpu_prefix_batch([spec(ids)]) == ([1024], [None])


def test_one_completion_sweep_per_batch():
    e, ids = engine(), tokens()
    insert(e, ids[:1024])
    calls = []
    original = e._update_tasks

    def update(timeout):
        calls.append(timeout)
        return original(timeout=timeout)

    e._update_tasks = update
    assert e.peek_cpu_prefix_batch([spec(ids)] * 8)[0] == [1024] * 8
    assert calls == [0]


def test_tokenizer_key_reaches_real_held_get_without_rehash(monkeypatch):
    from flexkv.common import block
    from flexkv.integration.sglang.connector import FlexKVConnector

    e, ids = engine(), tokens()
    node, _ = insert(e, ids[:3072])
    initial_pins = node.get_lock_cnt()
    counts = []
    gen = block.gen_hashes

    def count(token_ids, *args):
        counts.append(len(token_ids))
        return gen(token_ids, *args)

    monkeypatch.setattr(block, "gen_hashes", count)
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = PAGE
    prepared = connector.prepare_tokenizer_prefix(ids, NAMESPACE)
    connector.bind_tokenizer_prefix("r", prepared)
    assert e._probe_prepared_cpu_prefixes([prepared], False) == ([3072], [None])
    assert initial_pins == node.get_lock_cnt() and not e.tasks
    # A shorter reservation is valid for the same held GET admission path.
    task, matched = e.get_match(
        ids[:3072], cpu_only=True, namespace=NAMESPACE,
        prepared_prefix=connector._prepared_prefix_for("r"),
    )
    try:
        assert int(matched.sum()) == 3072 and node.get_lock_cnt() > initial_pins
        assert counts == [4096]
    finally:
        e.cancel_tasks([task])
    assert node.get_lock_cnt() == initial_pins


def test_connector_probe_tokenizer_prefixes_batches_submission():
    from unittest.mock import Mock
    from flexkv.integration.sglang.connector import FlexKVConnector

    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.page_size = PAGE
    connector._swa_kv_pool = Mock()
    manager = Mock(submit_cpu_prefix_probe=Mock(return_value="fut"))
    connector.kv_manager = manager
    p1 = connector.prepare_tokenizer_prefix(tokens(0), NAMESPACE)
    p2 = connector.prepare_tokenizer_prefix(tokens(1), NAMESPACE)
    assert connector.probe_tokenizer_prefixes([p1, p2]) == "fut"
    manager.submit_cpu_prefix_probe.assert_called_once_with([p1, p2], swa_aware=True)


@pytest.mark.parametrize("reuse", [False, True])
def test_retry_hash_observes_newly_published_blocks(monkeypatch, reuse):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from flexkv.integration.sglang.connector import FlexKVConnector
    from flexkv.common import block

    e, ids = engine(), tokens()
    monkeypatch.setattr(e, "_runtime", SimpleNamespace(is_owner=True))
    e._retry_prefix_cache = block.RetryPrefixCache(min_tokens=PAGE)
    monkeypatch.setattr("flexkv.kvtask.GLOBAL_CONFIG_FROM_ENV.reuse_retry_hash", reuse)
    manager = KVManager.__new__(KVManager)
    manager.server_client_mode = False
    manager.kv_task_engine = e
    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector.kv_manager = manager
    connector.page_size = PAGE
    connector._sync_ctx = SimpleNamespace(is_sync_leader=True, needs_sync=False)
    connector._swa_kv_pool = None
    connector._chunked_prefetch = True
    connector._pending_lookups = {}
    connector._pending_lookup_contexts = {}
    connector._log_cache_op = Mock()
    connector._release_prefetch_result = Mock()
    mask = np.ones_like(ids, dtype=np.bool_)
    _, hit = connector.lookup_kv(ids, mask, rid="r", namespace=NAMESPACE)
    assert hit == 0
    node, _ = insert(e, ids[:3072])
    pins = node.get_lock_cnt()
    calls = []
    original = block.gen_hashes

    def counted(token_ids, *args):
        calls.append(len(token_ids))
        return original(token_ids, *args)

    monkeypatch.setattr(block, "gen_hashes", counted)
    task, hit = connector.lookup_kv(ids, mask, rid="r", namespace=NAMESPACE)
    try:
        assert calls == ([] if reuse else [len(ids)])
        assert hit == 3072
        assert node.get_lock_cnt() > pins
    finally:
        e.cancel_tasks([task])
    assert node.get_lock_cnt() == pins
