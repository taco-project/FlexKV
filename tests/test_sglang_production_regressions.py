"""SGLang connector regressions with deterministic task and rank outcomes."""

from concurrent.futures import Future
import errno
from threading import Lock
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from flexkv.common.block import gen_hashes
from flexkv.common.request import KVResponse, KVResponseStatus
from flexkv.integration.sglang import comm, connector as connector_module
from flexkv.integration.sglang.comm import FlexKVScatterChannel
from test_sglang_store_sync_prepare import leader


@pytest.mark.parametrize(
    "rank_matches, agreed",
    [
        ([(0, 65536, 65536), (0, None, 0)], (0, None, 0)),
        ([(32768, 65536, 65536), (32768, None, 32768)], (32768, None, 32768)),
        ([(32768, 65536, 65536)] * 2, (32768, 65536, 65536)),
        ([(32768, 65536, 65536), (0, 65536, 65536)], (0, None, 0)),
    ],
)
def test_device_prefix_and_swa_share_one_cp_vote(monkeypatch, rank_matches, agreed):
    group = object()
    for rank, local in enumerate(rank_matches):
        sync = object.__new__(comm.FlexKVComm)
        sync.needs_sync = True
        sync.attn_tp_size = sync.pp_size = 1
        sync.attn_cp_size = 2
        sync.attn_cp_cpu_group = group
        conn = leader()
        conn._sync_ctx = sync
        peer = torch.tensor([v or 0 for v in rank_matches[1 - rank]])

        def reduce(vote, *, op, group):
            assert group is sync.attn_cp_cpu_group and op == torch.distributed.ReduceOp.MIN
            torch.minimum(vote, torch.stack((peer, -peer)), out=vote)

        collective = Mock(side_effect=reduce)
        monkeypatch.setattr(comm.dist, "all_reduce", collective)
        assert conn.agree_device_prefix_match(*local, rid="r") == agreed
        collective.assert_called_once()


def test_eventfd_absence_only_fails_when_used(monkeypatch):
    monkeypatch.setattr(comm, "_libc", object())
    with pytest.raises(OSError, match="eventfd requires Linux") as error:
        comm.eventfd()
    assert error.value.errno == errno.ENOSYS


@pytest.mark.parametrize("raw", [[], [1, 2, 3], [1, 2, 3, 4, 0, 6, 7, 8]])
def test_invalid_swa_tail_is_rejected(raw):
    conn = leader()
    conn.page_size = 4
    with pytest.raises(ValueError, match="SWA slot mapping"):
        conn._mapped_swa_tail(torch.tensor(raw, dtype=torch.long))


def test_store_live_translation_uses_aligned_end_with_zero_full_d2h():
    conn = leader()
    conn.page_size = 4
    conn._swa_kv_pool = object()
    translate = Mock(side_effect=lambda slots: slots + 100)
    conn._kvcache = NS(translate_loc_from_full_to_swa=translate)
    conn.kv_manager.put_match.return_value = (17, np.zeros(8, dtype=bool))
    assert conn.store_kv("r", list(range(10)), torch.arange(20, 30)) == 17
    assert translate.call_args.args[0].tolist() == [24, 25, 26, 27]
    launch = conn.kv_manager.launch.call_args.kwargs
    assert launch["slot_mappings"][0].numel() == 0
    assert launch["swa_slot_mappings"][0].tolist() == [124, 125, 126, 127]


def test_store_with_swa_transfer_disabled_skips_live_mapping():
    conn = leader()
    conn.page_size = 4
    conn.cache_config = NS(enable_swa_transfer=False)
    conn._swa_kv_pool = object()
    conn._build_swa_slot_mapping = Mock(side_effect=AssertionError("unexpected live SWA mapping"))
    conn.kv_manager.put_match.return_value = (17, np.ones(8, dtype=bool))

    assert conn.store_kv("r", list(range(8)), torch.arange(20, 28)) == 17
    conn._build_swa_slot_mapping.assert_not_called()
    assert conn.kv_manager.launch.call_args.kwargs["swa_slot_mappings"] == [None]


def test_invalid_snapshot_cancels_reserved_put():
    conn = leader()
    conn.page_size = 4
    conn.kv_manager.put_match.return_value = (17, np.zeros(4, dtype=bool))
    with pytest.raises(RuntimeError, match="unmapped slot"):
        conn.store_kv("r", list(range(4)), torch.arange(4),
                      swa_indices=torch.tensor([0, 5, 6, 7]))
    conn.kv_manager.cancel.assert_called_once_with([17])
    conn.kv_manager.launch.assert_not_called()
    assert not conn._inflight_stores


def test_queued_failure_is_retired_and_releases_piggyback(monkeypatch):
    monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "0")
    conn = leader()
    conn._queued_prefetch_cmd_lock = Lock()
    conn._queued_prefetch_enabled = conn._chunked_prefetch = True
    conn._queued_prefetch_releases = set()
    conn._queued_prefetch_pending = {"pending": 10}
    conn._queued_prefetch_ready = {"ready": (11, object())}
    conn._prefetch_sessions = {}
    conn._prefetch_loaded_spans = {}
    conn._prefetch_loaded_tokens = {}
    conn.release_pending = Mock()

    failed, done, pending, new = Future(), Future(), Future(), Future()
    conn._queued_prefetch = NS(
        state=object(), batch_limit=8, submit=Mock(side_effect=[failed, done, pending, new]),
    )
    for job in range(1, 4):
        assert conn.submit_queued_prefetch([NS(job_id=job)], [])
    done.set_result(frozenset({2}))
    failed.set_exception(RuntimeError("command failed"))
    with pytest.raises(RuntimeError, match="command failed"):
        conn.observe_queued_prefetch()
    assert conn.inflight_queued_prefetch_job_ids == frozenset({2, 3})
    assert conn._queued_prefetch_future is done
    assert conn.observe_queued_prefetch()[1] == frozenset({2})
    assert conn.has_queued_prefetch_commands
    pending.set_result(frozenset({3}))

    conn._release_prefetch_result("ready")
    conn.cancel_prefetch("pending")
    assert not conn.has_queued_prefetch_commands
    assert conn.submit_queued_prefetch([NS(job_id=4)], [])
    assert conn._queued_prefetch.submit.call_args.args[1] == frozenset({10, 11})
    assert not conn._queued_prefetch_releases
    assert conn.observe_queued_prefetch()[1] == frozenset({3})
    assert conn.inflight_queued_prefetch_job_ids == frozenset({4})
    conn._queued_prefetch_future = None
    assert not conn.inflight_queued_prefetch_job_ids


def test_bounded_probe_reuses_bootstrap_hashes_without_replacing_remote_observation(monkeypatch):
    conn = leader()
    conn.page_size = 2
    conn._prepared_prefix_lock = Lock()
    conn.kv_manager.supports_queued_cpu_prefix_probe = True
    calls = []

    def count_hashes(tokens, *args):
        calls.append(len(tokens))
        return gen_hashes(tokens, *args)

    monkeypatch.setattr("flexkv.common.block.gen_hashes", count_hashes)
    tokens = np.arange(8)
    covering = conn.prepare_tokenizer_prefix(tokens, ["tenant"])
    covering.remote_observation = (8, True, 4, (4, 8))
    conn.bind_tokenizer_prefix("r", covering)
    conn.kv_manager.submit_cpu_prefix_probe.return_value = Future()
    conn.submit_cpu_prefix_probe([("r", tokens[:4], ["tenant"])])
    probe, = conn.kv_manager.submit_cpu_prefix_probe.call_args.args[0]
    assert not calls  # Scheduler/tokenizer submission never computes hashes.
    np.testing.assert_array_equal(probe.sequence().block_hashes, covering.sequence().block_hashes[:2])
    assert calls == [8]
    assert conn._prepared_prefix_for("r") is covering
    assert covering.remote_observation == (8, True, 4, (4, 8))
    conn.kv_manager.submit_cpu_prefix_probe.return_value = None
    conn.submit_cpu_prefix_probe([("r", tokens[:2], ["tenant"])])
    assert conn._prepared_prefix_for("r") is covering
    conn.release_prepared_cpu_prefix("r")
    assert conn._prepared_prefix_for("r") is None


@pytest.mark.parametrize("defer", [False, True])
def test_candidate_lookup_releases_only_on_consumption_when_requested(defer):
    conn = leader()
    conn._pending_lookups = {}
    conn._pending_lookup_contexts = {}
    conn._prefetch_result_sessions = {"r": "speculative-lease"}
    conn._release_prefetch_result = Mock(wraps=conn._release_prefetch_result)
    conn.kv_manager.get_match.return_value = (17, np.ones(4, dtype=bool))
    conn.kv_manager.wait.return_value = {17: KVResponse(KVResponseStatus.SUCCESS, 17, None)}
    kwargs = {"release_prefetch_result": False} if defer else {}
    assert conn.supports_deferred_prefetch_release
    assert conn.lookup_kv(list(range(4)), torch.ones(4, dtype=torch.bool), rid="r", **kwargs) == (17, 4)
    if defer:
        conn._release_prefetch_result.assert_not_called()
        conn.release_pending("r")  # Rejected admission discards only the held GET.
        assert conn._prefetch_result_sessions == {"r": "speculative-lease"}
        conn.kv_manager.release_prefetch.assert_not_called()
        conn.lookup_kv(list(range(4)), torch.ones(4, dtype=torch.bool), rid="r", **kwargs)
    else:
        conn._release_prefetch_result.assert_called_once_with("r")
        conn.kv_manager.release_prefetch.assert_called_once_with("speculative-lease")
    assert conn.retrieve_kv("r", torch.arange(4)) == 4
    conn.kv_manager.release_prefetch.assert_called_once_with("speculative-lease")
    assert not conn._prefetch_result_sessions


@pytest.mark.parametrize("status", [
    KVResponseStatus.SUCCESS, KVResponseStatus.TIMEOUT, KVResponseStatus.FAILED, None,
])
def test_retrieve_broadcasts_leader_outcome_to_followers(status, monkeypatch):
    if status is None:
        monkeypatch.setenv("FLEXKV_FAIL_OPEN_ON_CACHE_ERROR", "0")
    packets = []

    def send(outcome, *, channel):
        assert channel is FlexKVScatterChannel.LOAD_COMPLETION
        packets.append(outcome)
        return outcome

    lead, follow = leader(), leader()
    for conn in (lead, follow):
        conn._pending_lookups = {"r": 17}
        conn._pending_lookup_contexts = {}
        conn._sync_ctx.needs_sync = True
        conn._sync_ctx.all_reduce_min = lambda value: value
    lead._sync_ctx.scatter = send
    follow._sync_ctx.is_sync_leader = False
    follow._sync_ctx.scatter = lambda outcome, *, channel: packets.pop()
    slots = torch.arange(4)
    if status is None:
        lead.kv_manager.wait.side_effect = TimeoutError("backend wait raised")
    else:
        lead.kv_manager.wait.return_value = {17: KVResponse(status, 17, None)}
    if status in (None, KVResponseStatus.TIMEOUT):
        error = "backend wait raised" if status is None else "timeout without confirming H2D drain"
        for conn in (lead, follow):
            with pytest.raises(RuntimeError, match=error):
                conn.retrieve_kv("r", slots)
    else:
        expected = 4 if status is KVResponseStatus.SUCCESS else 0
        assert lead.retrieve_kv("r", slots) == follow.retrieve_kv("r", slots) == expected
    follow.kv_manager.launch.assert_not_called()
    assert not packets


def test_pp_sizing_calls_identical_collectives_and_finalizes_all_stages(monkeypatch):
    seen = []
    sentinel = (1 << 63) - 1

    def recompute(model, cache, *, reserve_cpu_swa):
        if reserve_cpu_swa:
            cache.num_cpu_blocks = 40
            cache.swa.num_slots = 5
        return reserve_cpu_swa

    monkeypatch.setattr(connector_module, "recompute_cache_block_counts", recompute)
    for active in (True, False):
        conn = leader()
        conn._is_dsv4 = active
        conn.model_config = NS(layer_groups=[object()] if active else None)
        conn.cache_config = NS(
            num_cpu_blocks=48, num_ssd_blocks=8 if active else 0, num_remote_blocks=0,
            enable_cpu=True, enable_swa_transfer=active,
            swa=NS(enabled=True, num_slots=7) if active else None,
            _block_counts_finalized=False,
        )
        calls = []
        conn._sync_ctx.needs_sync = True

        def reduce(value):
            calls.append(value)
            return (40, 8, sentinel, 5)[len(calls) - 1]

        conn._sync_ctx.all_reduce_min = reduce
        conn._apply_layer_groups_for_cache_sizing([], None)
        assert conn.cache_config._block_counts_finalized
        assert conn.cache_config.num_cpu_blocks == 40
        conn._apply_layer_groups_for_cache_sizing([], None)
        seen.append(calls)
    assert seen == [[40, 8, sentinel, 5], [48, sentinel, sentinel, sentinel]]
