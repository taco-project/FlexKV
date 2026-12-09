"""Single task-state/completion owner and bounded control-IPC outbox."""

from concurrent.futures import Future
from contextlib import suppress
from functools import wraps
from multiprocessing.connection import wait as wait_for_readers
import os
import queue
import socket
import threading
import time


def on_runtime(method=None, *, inline=False):
    def decorate(fn):
        if inline:
            fn._flexkv_inline_ok = True

        @wraps(fn)
        def call(self, *args, **kwargs):
            runtime = getattr(self, "_runtime", None)
            if runtime is not None and not runtime.is_owner:
                return runtime.call(fn, self, *args, **kwargs)
            if runtime is None:
                reap = getattr(self, "_reap_unlaunched_tasks", None)
                if reap is not None:
                    reap()
            return fn(self, *args, **kwargs)

        return call

    if method is not None:
        return decorate(method)
    return decorate


class WakeupSocket:
    """A selectable, coalescing notification. Only the owner drains it."""

    def __init__(self, readers=()):
        self._reader, self._writer = socket.socketpair()
        self._reader.setblocking(False)
        self._writer.setblocking(False)
        self._readers = (self._reader, *readers)
        self._closed = False

    def fileno(self):
        return self._reader.fileno()

    def set(self):
        if self._closed:
            return
        # A full socket is already readable; tolerate concurrent close.
        with suppress(BlockingIOError, OSError):
            self._writer.send(b"\0")

    def clear(self):
        if self._closed:
            return
        try:
            while self._reader.recv(65536):
                pass
        except (BlockingIOError, OSError):
            pass

    def wait(self, timeout, *, transfer_completions=True):
        if self._closed:
            return False
        readers = self._readers if transfer_completions else (self._reader,)
        return bool(wait_for_readers(readers, timeout))

    def close(self):
        if self._closed:
            return
        self._closed = True
        with suppress(OSError):
            self._reader.close()
        with suppress(OSError):
            self._writer.close()


class TaskRuntime:
    """Own engine state; callers wait on Futures without consuming result pipes.

    Watch local transfer result pipes together with submitted commands. The
    poll timer also advances metadata, deadlines and nonselectable handles.
    When idle, sleep until a command, a completion or a retained
    result expires, so a hot GPU cache does not pay for background polling.
    Each pass reserves at most one chunk/session to bound control work.
    """

    def __init__(self, engine, poll_s=0.002):
        self.engine = engine
        self.poll_s = poll_s
        # A full PUT queue must leave room for synchronous foreground RPCs.
        self.commands = queue.Queue(maxsize=1024)
        self.background_commands = (
            queue.Queue(maxsize=self.commands.maxsize)
            if os.getenv("FLEXKV_ASYNC_STORE_DISPATCH_BACKGROUND", "1") != "0"
            else None
        )
        self.max_pause_s = max(
            0.0, float(os.getenv("FLEXKV_FORWARD_PAUSE_MAX_MS", "500")) / 1000
        )
        self.pause_poll_s = max(
            poll_s, float(os.getenv("FLEXKV_FORWARD_PAUSE_POLL_MS", "25")) / 1000
        )
        self._paused = False
        self._pause_until = 0.0
        self.wake = threading.Event()
        self.changed = threading.Condition()
        self.stopping = False
        self.error = None
        self.state_lock = threading.Lock()
        self._gate = threading.Lock()
        self._inline_enabled = os.getenv("FLEXKV_INLINE_RUNTIME_CALL", "1") != "0"
        self._inline_owner_ident = None
        self._callers_waiting = 0
        self._cmd_seq = 0
        self._cmds_since_maint = 0
        self._last_maint_ts = time.monotonic()
        self.thread = threading.Thread(
            target=self._run, name="flexkv-task-control", daemon=True
        )

    @property
    def is_owner(self):
        if threading.current_thread() is self.thread:
            return True
        ident = self._inline_owner_ident
        return (
            ident is not None
            and self._gate.locked()
            and threading.get_ident() == ident
        )

    def can_run_inline(self):
        return (
            self._inline_enabled
            and not self.stopping
            and self.error is None
            and self.commands.empty()
            and not self._gate.locked()
        )

    def _latch_fatal(self, exc):
        with self.state_lock:
            if self.error is None:
                self.error = exc
            self.stopping = True
            if self._paused:
                self._resume_locked()
            self.wake.set()

    def start(self):
        self.thread.start()

    def pause(self):
        with self.state_lock:
            if self.stopping or not self.max_pause_s:
                return
            self._paused = True
            self._pause_until = time.monotonic() + self.max_pause_s
            callback = getattr(self.engine, "on_runtime_pause", None)
            if callback is not None:
                callback(self._pause_until)

    def _resume_locked(self):
        self._paused = False
        self._pause_until = 0.0
        callback = getattr(self.engine, "on_runtime_resume", None)
        if callback is not None:
            callback()

    def resume(self):
        with self.state_lock:
            if not self._paused:
                return
            self._resume_locked()
            coordinator = getattr(self.engine, "_prefetch", None)
            if (
                self._background_pending()
                or getattr(self.engine, "graph_to_task", None)
                or (coordinator is not None and coordinator.sessions)
            ):
                self.wake.set()

    def _pause_remaining(self):
        with self.state_lock:
            if not self._paused:
                return 0.0
            remaining = self._pause_until - time.monotonic()
            if remaining > 0:
                return remaining
            self._resume_locked()
            # A non-owner can observe expiry just before the owner waits.
            if not self.is_owner and self._background_pending():
                self.wake.set()
            return 0.0

    def is_paused(self):
        return self._pause_remaining() > 0

    def _background_pending(self):
        return (
            self.background_commands is not None
            and not self.background_commands.empty()
        )

    def flush(self, timeout=30):
        if self.is_owner:
            raise RuntimeError("Cannot fence queued commands from the task owner")
        deadline = time.monotonic() + timeout
        self.resume()
        submissions = (self.submit,)
        if self.background_commands is not None:
            submissions = (self.submit, self.submit_background)
        for submit in submissions:
            while True:
                try:
                    barrier = submit(lambda: None)
                except queue.Full:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("FlexKV task runtime fence timed out") from None
                    with self.changed:
                        self.changed.wait(min(remaining, self.poll_s))
                else:
                    break
            barrier.result(timeout=max(0, deadline - time.monotonic()))

    def watch_transfer_completions(self):
        """Enable readiness-driven I/O for the queued prefetch owner."""
        assert self.is_owner
        readers = [
            reader for handle in self.engine.transfer_handles
            if (reader := getattr(handle, "completion_reader", None)) is not None
        ]
        if readers and not isinstance(self.wake, WakeupSocket):
            with self.state_lock:
                wake = WakeupSocket(readers)
                if self.wake.is_set():
                    wake.set()
                self.wake = wake

    def notify(self):
        """Wake the owner after a metadata reply, including during transfer backpressure."""
        with self.state_lock:
            if not self.stopping:
                self.wake.set()

    def call(self, fn, *args, **kwargs):
        if self.is_owner:
            return fn(*args, **kwargs)
        inline_ok = self._inline_enabled and bool(getattr(fn, "_flexkv_inline_ok", False))
        if (
            inline_ok
            and not self.stopping
            and self.error is None
            and self.commands.empty()
            and self._gate.acquire(blocking=False)
        ):
            try:
                if self.error:
                    raise RuntimeError(
                        "FlexKV task runtime failed; inflight buffers retained"
                    ) from self.error
                if self.stopping:
                    raise RuntimeError("FlexKV task runtime is stopped")
                if self.commands.empty():
                    self._inline_owner_ident = threading.get_ident()
                    try:
                        result = fn(*args, **kwargs)
                        for handle in getattr(self.engine, "transfer_handles", ()):
                            if handle.error:
                                raise RuntimeError(
                                    "transfer submission failed; completion is uncertain"
                                ) from handle.error
                        queued_prefetch = getattr(self.engine, "_queued_prefetch", None)
                        need_notify = getattr(self.engine, "_inline_prefetch_completed", False)
                        if need_notify:
                            self.engine._inline_prefetch_completed = False
                        if queued_prefetch is not None:
                            coordinator = getattr(self.engine, "_prefetch", None)
                            if (
                                coordinator is not None
                                and ((coordinator.epoch, queued_prefetch._generation), coordinator.session_revision)
                                != queued_prefetch._published_revision
                            ):
                                queued_prefetch.publish()
                                need_notify = True
                        if need_notify:
                            self.notify()
                        return result
                    except BaseException as exc:
                        coord = getattr(self.engine, "_prefetch", None)
                        if (
                            not isinstance(exc, Exception)
                            or getattr(coord, "fatal_error", None) is not None
                            or any(
                                getattr(h, "error", None)
                                for h in getattr(self.engine, "transfer_handles", ())
                            )
                        ):
                            self._latch_fatal(exc)
                        raise
                    finally:
                        self._inline_owner_ident = None
                        with self.changed:
                            self.changed.notify_all()
            finally:
                self._gate.release()
        with self.state_lock:
            self._callers_waiting += 1
        try:
            return self.submit(fn, *args, **kwargs).result()
        finally:
            with self.state_lock:
                self._callers_waiting -= 1

    def submit(self, fn, *args, **kwargs):
        """Return an owned Future; background jobs never perform rank I/O."""
        return self._submit(self.commands, fn, args, kwargs)

    def submit_with_setup(self, setup, fn, *args):
        """Dispatch independent work once its owner command has inbox capacity."""
        return self._submit(self.commands, fn, args, {}, setup=setup)

    def submit_background(self, fn, *args, **kwargs):
        """Submit independent work after foreground RPCs, with bounded progress."""
        if self.background_commands is None:
            return self.submit(fn, *args, **kwargs)
        return self._submit(self.background_commands, fn, args, kwargs)

    def submit_background_with_setup(self, setup, fn, *args):
        if self.background_commands is None:
            return self.submit_with_setup(setup, fn, *args)
        return self._submit(self.background_commands, fn, args, {}, setup=setup)

    def _submit(self, commands, fn, args, kwargs, *, setup=None):
        future = Future()
        # Accepted commands may own setup state and must execute even when
        # their caller has given up waiting for the result.
        future.set_running_or_notify_cancel()
        if self.is_owner and commands is self.commands:
            try:
                if setup is not None:
                    setup()
                future.set_result(fn(*args, **kwargs))
            except Exception as exc:
                future.set_exception(exc)
            return future
        with self.state_lock:
            if self.error:
                raise RuntimeError(
                    "FlexKV task runtime failed; inflight buffers retained"
                ) from self.error
            if self.stopping:
                raise RuntimeError("FlexKV task runtime is stopped")
            if setup is not None:
                if commands.full() or (
                    commands is self.background_commands and self.commands.full()
                ):
                    raise queue.Full
                # Producers hold state_lock. The owner can only free capacity.
                setup()
            commands.put_nowait((future, fn, args, kwargs))
            self.wake.set()
        return future

    def _next_command(self, *, background_first=False):
        with self.state_lock:
            first, second = self.commands, self.background_commands
            if second is None or self._paused:
                return first.get_nowait()
            if background_first:
                first, second = second, first
            try:
                return first.get_nowait()
            except queue.Empty:
                return second.get_nowait()

    def _run(self):
        try:
            while True:
                served_caller = False
                wait_commands_only = False
                should_break = False
                should_continue = False
                timeout = 0.0
                with self._gate:
                    if self.error is not None:
                        raise self.error
                    try:
                        self.wake.clear()
                        self._pause_remaining()
                        executed = False
                        for index in range(64):
                            if index > 0 and self._callers_waiting > 0 and self.commands.empty():
                                break
                            try:
                                # Preserve 1-in-8 background fairness even under
                                # continuous multi-thread or 1-by-1 RPC load.
                                future, fn, args, kwargs = self._next_command(
                                    background_first=((self._cmd_seq + 1) & 7) == 0
                                )
                            except queue.Empty:
                                break
                            self._cmd_seq += 1
                            self._cmds_since_maint += 1
                            executed = True
                            try:
                                result = fn(*args, **kwargs)
                            except BaseException as exc:
                                future.set_exception(exc)
                                if not isinstance(exc, Exception):
                                    raise
                            else:
                                future.set_result(result)
                            if self._callers_waiting > 0:
                                served_caller = True
                        for handle in self.engine.transfer_handles:
                            if handle.error:
                                raise RuntimeError(
                                    "transfer submission failed; completion is uncertain"
                                ) from handle.error
                        if self.stopping:
                            if self.commands.empty() and not self._background_pending():
                                should_break = True
                            else:
                                should_continue = True
                        else:
                            coordinator = getattr(self.engine, "_prefetch", None)
                            active = coordinator.sessions.values() if coordinator is not None else ()
                            submitted = False
                            now_mono = time.monotonic()
                            defer_maint = (
                                (served_caller or self._callers_waiting > 0)
                                and self._cmds_since_maint < 16
                                and (now_mono - self._last_maint_ts) < 0.008
                            )
                            if not defer_maint and (
                                executed or active or not self.is_paused()
                            ):
                                self._cmds_since_maint = 0
                                self._last_maint_ts = now_mono
                                self.engine._update_tasks(timeout=0)
                                self.engine._reap_completed_tasks()
                                if coordinator is not None:
                                    submitted = coordinator.tick()
                                if hasattr(self.engine, "_inline_prefetch_completed"):
                                    self.engine._inline_prefetch_completed = False
                                queued_prefetch = getattr(self.engine, "_queued_prefetch", None)
                                if queued_prefetch is not None:
                                    queued_prefetch.publish()
                            with self.changed:
                                self.changed.notify_all()
                            # Compute runnable and wakeup timeout inside _gate so
                            # concurrent inline callers cannot mutate tasks,
                            # graph_to_task, or coordinator.sessions mid-iteration.
                            runnable = submitted and any(
                                s.reason is None
                                and s.target is not None
                                and s.cursor < s.target
                                and len(s.chunks) < s.options.max_inflight_chunks
                                for s in active
                            )
                            if self.stopping:
                                should_continue = True
                            else:
                                # A command batch is bounded above; pending commands must not
                                # sleep after their wake event was consumed at loop entry.
                                remaining = self._pause_remaining()
                                if (
                                    served_caller
                                    or self._callers_waiting > 0
                                    or getattr(coordinator, "_yielded_to_caller", False)
                                    or runnable
                                    or not self.commands.empty()
                                    or (not remaining and self._background_pending())
                                ):
                                    timeout = 0
                                elif remaining and not active:
                                    timeout = remaining
                                    wait_commands_only = True
                                elif remaining:
                                    next_wakeup = self.engine._next_runtime_wakeup(self.poll_s)
                                    timeout = remaining if next_wakeup is None else min(
                                        remaining, max(self.pause_poll_s, next_wakeup)
                                    )
                                else:
                                    timeout = self.engine._next_runtime_wakeup(self.poll_s)
                    finally:
                        pass
                if should_break:
                    break
                if should_continue:
                    continue
                if wait_commands_only:
                    # A retained PUT completion pipe can stay readable until
                    # we resume pumping tasks. Watch commands only here.
                    if isinstance(self.wake, WakeupSocket):
                        self.wake.wait(timeout, transfer_completions=False)
                    else:
                        self.wake.wait(timeout)
                    continue
                if served_caller or (timeout == 0 and self._callers_waiting > 0):
                    time.sleep(0)
                else:
                    self.wake.wait(timeout)
        except BaseException as exc:
            self.error = exc
        finally:
            with self.state_lock:
                self.stopping = True
                if self._paused:
                    self._resume_locked()
            while True:
                try:
                    future, _, _, _ = self._next_command()
                except queue.Empty:
                    break
                future.set_exception(RuntimeError("FlexKV task runtime stopped"))
            with self.changed:
                self.changed.notify_all()
            with self.state_lock:
                if isinstance(self.wake, WakeupSocket):
                    self.wake.close()

    def stop(self):
        with self.state_lock:
            if not self.stopping:
                self.stopping = True
                if self._paused:
                    self._resume_locked()
                self.wake.set()
        if not self.is_owner and self.thread.ident is not None:
            self.thread.join()


class QueuedTransferHandle:
    """One sender per existing handle. Queued graphs already count as inflight.

    The public handle's data graph and worker protocol are unchanged. A send
    exception is ambiguous: retain target buffers, surface unhealthy runtime,
    and never retry an operation that may already be running.
    """

    def __init__(self, handle, capacity=1024):
        self.closed = False
        self.original = handle
        self._handle = handle._handle
        self.queue = queue.Queue(maxsize=capacity)
        self.error = None
        self.thread = threading.Thread(
            target=self._run, name="flexkv-graph-submit", daemon=True
        )
        self.thread.start()

    def __getattr__(self, name):
        return getattr(self.original, name)

    def submit(self, graph, task_end_op_id=-1):
        self.queue.put_nowait(("submit", (graph,), {"task_end_op_id": task_end_op_id}))

    def submit_batch(self, graphs):
        self.queue.put_nowait(("submit_batch", (graphs,), {}))

    def _run(self):
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                name, args, kwargs = item
                getattr(self.original, name)(*args, **kwargs)
            except BaseException as exc:
                self.error = exc
                return
            finally:
                self.queue.task_done()

    def shutdown(self):
        # Caller has already drained all graphs. Never close a pipe under its
        # writer or free registered buffers on an uncertain-send failure.
        if self.closed:
            return
        if self.error:
            raise RuntimeError(
                "cannot shutdown an uncertain transfer handle"
            ) from self.error
        self.queue.put(None)
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError("transfer outbox did not drain")
        self.original.shutdown()
        self.closed = True
