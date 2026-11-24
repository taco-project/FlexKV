"""Initial prefix admission distinguishes retained leases from inflight credit."""

from concurrent.futures import Future
from threading import RLock
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from flexkv.prefetch.planner import MooncakeChunkPlanner, PrefetchContext
from flexkv.prefetch.types import PrefetchCapacityExhausted

pytestmark = pytest.mark.unit

MiB = 1024 * 1024


def planner_with_prefix(prefix_blocks=224):
    node = NS(parent=None, size=lambda: prefix_blocks)
    cpu = Mock()
    cpu.match.return_value = NS(num_ready_matched_blocks=prefix_blocks, last_ready_node=node)
    planner = MooncakeChunkPlanner.__new__(MooncakeChunkPlanner)
    planner.cache = NS(cpu_cache_engine=cpu, _cache_tree_lock=RLock())
    planner.engine = NS(_prefetch=NS(reserved_bytes=512 * MiB))
    planner.block_size = 1
    planner.block_bytes = 8 * MiB
    planner.swa_slot_bytes = 0
    planner.max_pinned_bytes = 2048 * MiB
    planner.pinned_bytes = 0
    tokens = list(range(prefix_blocks + 1))
    sequence = NS(token_ids=tokens, block_hashes=tokens)
    future = Future()
    future.set_result((sequence, len(tokens)))
    context = PrefetchContext(tokens=tokens, namespace=None, client_id=0, future=future)
    return planner, context, cpu


def test_initial_prefix_waits_for_peer_io_then_retries_same_context():
    planner, context, cpu = planner_with_prefix()
    # 1792 MiB resident prefix + 512 MiB peer reservation exceeds 2 GiB.
    assert planner.resolve(context) is None
    assert context.pinned_bytes == 0 and context.node is None
    assert not context.cancel_query.is_set()
    cpu.lock_node.assert_not_called()

    # A released peer drains and returns its reservation/result lease.
    planner.engine._prefetch.reserved_bytes = 0
    assert planner.resolve(context) == (224, 225)
    assert planner.pinned_bytes == context.pinned_bytes == 1792 * MiB
    cpu.lock_node.assert_called_once()
    planner.release(context)
    assert planner.pinned_bytes == 0


@pytest.mark.parametrize("reserved", [0, 512 * MiB])
def test_intrinsically_oversized_prefix_does_not_wait_for_peers(reserved):
    planner, context, cpu = planner_with_prefix(prefix_blocks=257)
    planner.engine._prefetch.reserved_bytes = reserved
    with pytest.raises(PrefetchCapacityExhausted):
        planner.resolve(context)
    assert context.pinned_bytes == 0
    cpu.lock_node.assert_not_called()


def test_retained_result_leases_are_not_treated_as_temporary_credit():
    planner, context, cpu = planner_with_prefix()
    planner.pinned_bytes = 512 * MiB
    with pytest.raises(PrefetchCapacityExhausted):
        planner.resolve(context)
    cpu.lock_node.assert_not_called()


def test_publication_keeps_boolean_capacity_fallback():
    planner, context, cpu = planner_with_prefix(prefix_blocks=257)
    context.sequence = context.future.result()[0]
    # Publication must keep its existing partial-prefix fallback, rather than
    # raising an admission exception after data has already entered the tree.
    assert planner._pin_prefix(context, 257, reserved_to_release=512 * MiB) is False
    cpu.lock_node.assert_not_called()


def test_cancelled_peer_keeps_credit_until_drain_then_prefix_admission_resumes():
    from test_coordinator import Backend, Clock, finish

    from flexkv.prefetch.coordinator import PrefetchCoordinator
    from flexkv.prefetch.types import PrefetchOptions

    planner, context, _ = planner_with_prefix()
    peer = object()

    class PrefixBackend(Backend):
        def begin(self, tokens, namespace, client_id, options):
            return peer if tokens == [-1] else context

        def resolve(self, ctx):
            return (0, 1) if ctx is peer else planner.resolve(ctx)

        def reserve(self, ctx, begin, target, options, available_bytes):
            chunk = super().reserve(ctx, begin, target, options, available_bytes)
            if chunk is not None:
                chunk.nbytes = (512 if ctx is peer else 8) * MiB
            return chunk

        def release(self, ctx):
            if ctx is context:
                planner.release(ctx)
            super().release(ctx)

    backend = PrefixBackend()
    coordinator = PrefetchCoordinator(backend, clock=Clock(), max_reserved_bytes=512 * MiB)
    planner.engine._prefetch = coordinator
    options = PrefetchOptions(chunk_max_blocks=1, max_inflight_chunks=1)
    owner = coordinator.start([-1], options)
    coordinator.tick()
    coordinator.release(owner)
    assert coordinator.reserved_bytes == 512 * MiB

    waiting = coordinator.start(context.tokens, options)
    coordinator.tick()
    assert not coordinator.snapshot(waiting).terminal
    assert context.node is None and context.pinned_bytes == 0
    assert len(backend.sent) == 1

    finish(coordinator, backend.sent[0])
    coordinator.tick()
    coordinator.tick()
    assert owner not in coordinator.sessions
    assert context.pinned_bytes == 1792 * MiB
    assert len(backend.sent) == 2
    finish(coordinator, backend.sent[1])
    coordinator.tick()
    assert coordinator.snapshot(waiting).terminal
    coordinator.release(waiting)
    assert planner.pinned_bytes == 0 and coordinator.reserved_bytes == 0


def test_small_l3_increment_finishes_before_pinning():
    planner, context, cpu = planner_with_prefix()
    context.min_load_tokens = 2
    assert planner.resolve(context) == (224, 224)
    cpu.lock_node.assert_not_called()


def test_prepared_hash_is_not_a_zero_block_hit_before_first_window():
    cpu = Mock()
    planner = MooncakeChunkPlanner.__new__(MooncakeChunkPlanner)
    planner.cache = NS(cpu_cache_engine=cpu, _cache_tree_lock=RLock())
    planner.block_size = 1
    future = Future()
    sequence = NS(token_ids=list(range(256)), block_hashes=list(range(256)))
    context = PrefetchContext(
        tokens=list(range(256)),
        namespace=None,
        client_id=0,
        future=future,
        sequence=sequence,
        min_load_tokens=1,
    )
    assert planner.remote_match_tokens(context) is None
    assert planner.resolve(context) is None
    cpu.match.assert_not_called()
    cpu.lock_node.assert_not_called()
