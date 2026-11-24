from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace as NS

import numpy as np

from flexkv.common import block


def test_one_prepared_hash_covers_peek_and_shorter_get(monkeypatch):
    original = block.gen_hashes
    calls = []

    def count(tokens, *args):
        calls.append(len(tokens))
        return original(tokens, *args)

    monkeypatch.setattr(block, "gen_hashes", count)
    tokens = np.arange(16, dtype=np.int64)
    prepared = block.PreparedPrefix(tokens, 4, ("model", "scope"))
    entire = prepared.sequence()
    cut = prepared.match(tokens[:10], 4, ["model", "scope"])

    assert cut is not None
    assert cut.num_blocks == 2
    assert cut.namespace_id == entire.namespace_id
    assert np.shares_memory(cut.block_hashes, entire.block_hashes)
    assert prepared.match(tokens, 4, ["model", "scope"]) is entire
    assert prepared.match(tokens, 4, ["other"]) is None
    assert prepared.match(tokens - 1, 4, ["model", "scope"]) is None
    assert calls == [16]


def test_bootstrap_and_l2_share_one_hash_during_concurrent_first_use(monkeypatch):
    from flexkv.integration.sglang.connector import FlexKVConnector
    from flexkv.prefetch.types import PrefetchOptions

    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._sync_ctx = NS(is_sync_leader=True)
    connector._chunked_prefetch_options = PrefetchOptions(policy="timeout")
    connector._next_queued_prefetch_job_id = 0
    connector._swa_kv_pool = None
    connector.page_size = 4
    tokens = np.arange(40, dtype=np.int64)
    job = connector.make_queued_prefetch("r", tokens[:32], 0, ["salt"])
    job = connector.prepare_bootstrap_prefetch(job, tokens)
    entered, release = Event(), Event()
    calls = []
    gen = block.gen_hashes

    def counted(*args):
        calls.append(len(args[0]))
        entered.set()
        assert release.wait(3)
        return gen(*args)

    monkeypatch.setattr(block, "gen_hashes", counted)
    with ThreadPoolExecutor(2) as pool:
        connector.kv_manager = NS(
            supports_queued_cpu_prefix_probe=True,
            submit_cpu_prefix_probe=lambda prefixes, **kw: pool.submit(prefixes[0].sequence),
        )
        early = pool.submit(job.prepared_prefix.match, job.token_ids, 4, ["salt"])
        try:
            assert entered.wait(2)
            l2 = connector.submit_cpu_prefix_probe([("r", tokens, ["salt"])])
            assert connector._prepared_prefix_for("r") is job.prepared_prefix
        finally:
            release.set()
        assert np.shares_memory(early.result().block_hashes, l2.result().block_hashes)
    assert calls == [40]
    connector.release_prepared_cpu_prefix("r")
    assert connector._prepared_prefix_for("r") is None


def test_foreground_release_during_tokenizer_submit_survives():
    from concurrent.futures import Future
    from flexkv.integration.sglang.connector import FlexKVConnector

    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._queued_prefetch_future = None
    connector._queued_prefetch_releases = {1}

    def submit(candidates, releases):
        assert releases == {1}
        connector._queued_prefetch_releases.add(2)
        return Future()

    connector._queued_prefetch = NS(submit=submit)
    assert connector.submit_queued_prefetch([], ())
    assert connector._queued_prefetch_releases == {2}


def test_reused_request_id_cannot_probe_a_different_prepared_key():
    from concurrent.futures import Future
    from flexkv.integration.sglang.connector import FlexKVConnector

    connector = FlexKVConnector.__new__(FlexKVConnector)
    connector._sync_ctx = NS(is_sync_leader=True)
    connector.page_size, connector._swa_kv_pool = 4, None
    observed = []

    def submit(prefixes, **kwargs):
        observed.extend(prefixes)
        return Future()

    connector.kv_manager = NS(supports_queued_cpu_prefix_probe=True, submit_cpu_prefix_probe=submit)
    ids = np.arange(16)
    old = connector.prepare_tokenizer_prefix(ids, ["old"])
    connector.bind_tokenizer_prefix("r", old)
    connector.submit_cpu_prefix_probe([("r", ids, ["new"])])
    assert observed[0] is not old and observed[0].namespace == ("new",)
    assert old._sequence is None
