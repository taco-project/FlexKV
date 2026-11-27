"""Actual background threads and pipes; transfer bytes are tested separately."""

from concurrent.futures import Future, ThreadPoolExecutor
from queue import Queue
import socket
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from flexkv.prefetch.runtime import QueuedTransferHandle, TaskRuntime, WakeupSocket, on_runtime


class Engine:
    def __init__(self):
        self.transfer_handles = []
        self._prefetch = NS(tick=lambda: 0, sessions={}, reserved_bytes=0)
        self.owners = set()
        self.ticks = 0
        self.polling = True
        self._runtime = TaskRuntime(self)

    def _update_tasks(self, timeout):
        self.owners.add(threading.get_ident())
        self.ticks += 1

    def _reap_completed_tasks(self):
        pass

    def _next_runtime_wakeup(self, poll_s):
        return poll_s if self.polling else None

    @on_runtime
    def mutation(self):
        self.owners.add(threading.get_ident())
        return self.ticks


def test_single_owner_and_unpolled_completion_pump():
    engine = Engine()
    engine._runtime.start()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: engine.mutation(), range(200)))
        deadline = time.monotonic() + 2
        initial = engine.ticks
        while engine.ticks < initial + 2 and time.monotonic() < deadline:
            with engine._runtime.changed:
                engine._runtime.changed.wait(0.05)
        assert engine.ticks >= initial + 2
        assert engine.owners == {engine._runtime.thread.ident}
    finally:
        engine._runtime.stop()


def test_foreground_commands_pass_queued_puts_and_puts_keep_progress(monkeypatch):
    monkeypatch.setenv("FLEXKV_ASYNC_STORE_DISPATCH_BACKGROUND", "1")
    runtime = Engine()._runtime
    observed = []
    puts = [runtime.submit_background(observed.append, f"put-{i}") for i in range(3)]
    reads = [runtime.submit(observed.append, f"read-{i}") for i in range(16)]
    runtime.start()
    try:
        for future in reads + puts:
            future.result(timeout=2)
    finally:
        runtime.stop()

    assert observed[:8] == [*(f"read-{i}" for i in range(7)), "put-0"]
    assert [item for item in observed if item.startswith("read")] == [
        f"read-{i}" for i in range(16)
    ]
    assert [item for item in observed if item.startswith("put")] == [
        "put-0", "put-1", "put-2"
    ]


def test_paused_background_queue_cannot_block_foreground_rpc(monkeypatch):
    monkeypatch.delenv("FLEXKV_ASYNC_STORE_DISPATCH_BACKGROUND", raising=False)
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "5000")
    engine = Engine()
    runtime = engine._runtime
    background = runtime.background_commands
    assert background is not None
    limit = background.maxsize
    assert limit == runtime.commands.maxsize
    runtime.pause()
    runtime.start()
    try:
        observed = []
        puts = [runtime.submit_background(observed.append, i) for i in range(limit - 1)]
        # A PUT submitted from inside a foreground RPC must queue as well.
        puts.append(runtime.call(runtime.submit_background, observed.append, limit - 1))
        with ThreadPoolExecutor(max_workers=8) as pool:
            calls = [pool.submit(engine.mutation) for _ in range(16)]
            calls += [pool.submit(runtime.call, threading.get_ident) for _ in range(16)]
            assert all(f.result(timeout=1) >= 0 for f in calls)
        assert runtime.submit(lambda: 42).result(timeout=1) == 42
        assert runtime.is_paused()
        assert observed == [] and not any(f.done() for f in puts)
        runtime.resume()
        for future in puts:
            future.result(timeout=1)
        assert observed == list(range(limit))
        assert engine.owners == {runtime.thread.ident}
    finally:
        runtime.stop()


def test_pause_and_resume_do_not_wake_an_idle_runtime():
    engine = Engine()
    runtime = engine._runtime
    engine.polling = False
    runtime.wake.set = Mock(wraps=runtime.wake.set)
    runtime.start()
    try:
        runtime.pause()
        assert runtime.is_paused()
        runtime.resume()
        assert not runtime.is_paused()
        runtime.wake.set.assert_not_called()
    finally:
        runtime.stop()


def test_paused_idle_runtime_does_not_spin_on_pending_put_completion(monkeypatch):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "5000")
    engine = Engine()
    reader, writer = socket.socketpair()
    with reader, writer:
        reader.setblocking(False)
        runtime = engine._runtime
        engine.graph_to_task = {1: 1}
        runtime.wake = wake = WakeupSocket([reader])
        waiting = threading.Event()
        pump = Mock()
        reap = engine._reap_completed_tasks = Mock()

        def update(timeout):
            assert reader.recv(1) == b"x"
            pump()
            engine.polling = False

        original_wait = wake.wait

        def wait(timeout, *, transfer_completions=True):
            if not transfer_completions:
                assert timeout > 1
                waiting.set()
            return original_wait(timeout, transfer_completions=transfer_completions)

        engine._update_tasks = update
        wake.wait = wait
        writer.sendall(b"x")
        runtime.pause()
        runtime.start()
        try:
            assert waiting.wait(1)
            with runtime.changed:
                assert not runtime.changed.wait_for(lambda: pump.called, timeout=0.04)
            reap.assert_not_called()
            runtime.resume()
            with runtime.changed:
                assert runtime.changed.wait_for(lambda: pump.called, timeout=1)
            reap.assert_called_once()
        finally:
            runtime.stop()


def test_paused_active_prefetch_wakes_for_each_chunk_and_coalesces_timer(monkeypatch):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "5000")
    monkeypatch.delenv("FLEXKV_FORWARD_PAUSE_POLL_MS", raising=False)
    engine = Engine()
    runtime = engine._runtime
    reader, writer = socket.socketpair()
    with reader, writer:
        reader.setblocking(False)
        engine.transfer_handles = [NS(error=None, completion_reader=reader)]
        session = NS(reason=None, target=3, cursor=1, chunks=[1],
                     options=NS(max_inflight_chunks=1))
        engine._prefetch.sessions[1] = session
        timeouts = Queue()
        completed = False
        published = Queue()

        def update(timeout):
            nonlocal completed
            assert timeout == 0
            try:
                completed = reader.recv(1) == b"x"
            except BlockingIOError:
                completed = False

        def tick():
            if completed:
                session.cursor += 1
            return completed

        engine._update_tasks = update
        engine._prefetch.tick = tick
        engine._queued_prefetch = NS(
            publish=lambda: published.put(session.cursor) if completed else None
        )

        def watch():
            runtime.watch_transfer_completions()
            wake = runtime.wake
            assert isinstance(wake, WakeupSocket)
            original_wait = wake.wait

            def wait(timeout, *, transfer_completions=True):
                timeouts.put(timeout)
                # A long wait makes the test independent of the poll timer.
                return original_wait(2, transfer_completions=transfer_completions)

            wake.wait = wait

        runtime.pause()
        watch_ready = runtime.submit(watch)
        runtime.start()
        try:
            watch_ready.result(timeout=1)
            assert runtime.pause_poll_s == timeouts.get(timeout=1) == 0.025
            for cursor in (2, 3):
                writer.sendall(b"x")
                assert published.get(timeout=1) == cursor
                assert timeouts.get(timeout=1) == 0.025
            assert runtime.is_paused()
        finally:
            runtime.stop()


@pytest.mark.parametrize("fence", ["flush", "stop"])
def test_fence_releases_pause_and_drains_both_queues(monkeypatch, fence):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "5000")
    runtime = Engine()._runtime
    runtime.pause()
    observed = []
    jobs = [runtime.submit(observed.append, i) for i in range(80)]
    jobs += [runtime.submit_background(observed.append, -i) for i in range(1, 81)]
    runtime.start()
    try:
        with pytest.raises(RuntimeError, match="task owner"):
            runtime.submit(runtime.flush).result(timeout=1)
        getattr(runtime, fence)()
        assert not runtime.is_paused()
        assert all(f.done() and f.exception() is None for f in jobs)
        assert [i for i in observed if i >= 0] == list(range(80))
        assert [i for i in observed if i < 0] == list(range(-1, -81, -1))
    finally:
        runtime.stop()


@pytest.mark.parametrize("max_ms", ["0", "40"])
def test_paused_background_drains_without_explicit_resume(monkeypatch, max_ms):
    monkeypatch.setenv("FLEXKV_FORWARD_PAUSE_MAX_MS", max_ms)
    runtime = Engine()._runtime
    runtime.pause()
    assert runtime.is_paused() == (max_ms != "0")
    result = runtime.submit_background(lambda: 42)
    runtime.start()
    try:
        assert result.result(timeout=1) == 42
        assert not runtime.is_paused()
    finally:
        runtime.stop()


def test_runtime_failure_wakes_callers_and_retains_failure():
    engine = Engine()
    engine._prefetch.tick = lambda: (_ for _ in ()).throw(RuntimeError("injected"))
    engine._runtime.start()
    engine._runtime.thread.join(timeout=2)
    assert not engine._runtime.thread.is_alive()
    with pytest.raises(RuntimeError, match="retained"):
        engine.mutation()


def test_idle_runtime_sleeps_and_command_wakes_it():
    engine = Engine()
    engine.polling = False
    idle = threading.Event()
    original_wait = engine._runtime.wake.wait

    def wait(timeout):
        if timeout is None:
            idle.set()
        return original_wait(timeout)

    engine._runtime.wake.wait = wait
    engine._runtime.start()
    try:
        assert idle.wait(2)
        initial = engine.ticks
        # Several former 2ms polling periods must pass without another tick.
        with engine._runtime.changed:
            assert not engine._runtime.changed.wait_for(
                lambda: engine.ticks != initial, timeout=0.04)
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(engine.mutation).result(timeout=2) == initial
    finally:
        engine._runtime.stop()


def test_idle_runtime_drains_more_than_one_command_batch():
    engine = Engine()
    engine.polling = False
    futures = [Future() for _ in range(200)]
    for future in futures:
        engine._runtime.commands.put((future, lambda: 42, (), {}))
    engine._runtime.start()
    try:
        assert [future.result(timeout=2) for future in futures] == [42] * 200
    finally:
        engine._runtime.stop()


def test_stop_between_loop_entry_and_event_clear_does_not_sleep():
    engine = Engine()
    engine.polling = False
    original_clear = engine._runtime.wake.clear

    def clear():
        engine._runtime.stop()
        original_clear()

    engine._runtime.wake.clear = clear
    engine._runtime.start()
    try:
        engine._runtime.thread.join(timeout=2)
        assert not engine._runtime.thread.is_alive()
    finally:
        engine._runtime.stop()


def test_outbox_hides_blocked_send_and_serializes_writes():
    entered, unblock = threading.Event(), threading.Event()
    threads, received = set(), []

    class Handle:
        _handle = None

        def submit_batch(self, graphs):
            threads.add(threading.get_ident())
            entered.set()
            assert unblock.wait(2)
            received.extend(graphs)

        def shutdown(self):
            pass

    handle = QueuedTransferHandle(Handle())
    try:
        handle.submit_batch([1])
        assert entered.wait(2)
        handle.submit_batch([2])
        assert received == []
        unblock.set()
        handle.queue.join()
        assert received == [1, 2] and len(threads) == 1
    finally:
        unblock.set()
        handle.shutdown()
