"""Single task-state/completion owner and bounded control-IPC outbox."""

from concurrent.futures import Future
from functools import wraps
from multiprocessing.connection import wait as wait_for_readers
import os
import queue
import socket
import threading


def on_runtime(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        runtime = getattr(self, "_runtime", None)
        if runtime is not None and not runtime.is_owner:
            return runtime.call(method, self, *args, **kwargs)
        return method(self, *args, **kwargs)

    return call


class WakeupSocket:
    """A selectable, coalescing notification. Only the owner drains it."""

    def __init__(self, readers=()):
        self._reader, self._writer = socket.socketpair()
        self._reader.setblocking(False)
        self._writer.setblocking(False)
        self._readers = (self._reader, *readers)

    def fileno(self):
        return self._reader.fileno()

    def set(self):
        try:
            self._writer.send(b"\0")
        except BlockingIOError:
            pass  # A full socket is already readable.

    def clear(self):
        try:
            while self._reader.recv(65536):
                pass
        except BlockingIOError:
            pass

    def wait(self, timeout):
        return bool(wait_for_readers(self._readers, timeout))

    def close(self):
        self._reader.close()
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
        self.commands = queue.Queue(maxsize=1024)
        self.background_commands = (
            queue.Queue(maxsize=self.commands.maxsize)
            if os.getenv("FLEXKV_ASYNC_STORE_DISPATCH_BACKGROUND", "0") == "1"
            else None
        )
        self.wake = threading.Event()
        self.changed = threading.Condition()
        self.stopping = False
        self.error = None
        self.state_lock = threading.Lock()
        self.thread = threading.Thread(
            target=self._run, name="flexkv-task-control", daemon=True
        )

    @property
    def is_owner(self):
        return threading.current_thread() is self.thread

    def start(self):
        self.thread.start()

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
        return self.submit(fn, *args, **kwargs).result()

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

    def _submit(self, commands, fn, args, kwargs, *, setup=None):
        future = Future()
        if self.is_owner:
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
            if (
                self.background_commands is not None
                and self.commands.qsize() + self.background_commands.qsize()
                >= self.commands.maxsize
            ):
                raise queue.Full
            if setup is not None:
                if commands.full():
                    raise queue.Full
                # Producers hold state_lock. The owner can only free capacity.
                setup()
            commands.put_nowait((future, fn, args, kwargs))
            self.wake.set()
        return future

    def _next_command(self, *, background_first=False):
        first, second = self.commands, self.background_commands
        if second is None:
            return first.get_nowait()
        if background_first:
            first, second = second, first
        try:
            return first.get_nowait()
        except queue.Empty:
            return second.get_nowait()

    def _run(self):
        try:
            while not self.stopping:
                self.wake.clear()
                for index in range(64):
                    try:
                        # Foreground RPCs may pass accepted PUT jobs. Give an
                        # independent background job each eighth opportunity.
                        future, fn, args, kwargs = self._next_command(
                            background_first=index % 8 == 7
                        )
                    except queue.Empty:
                        break
                    try:
                        future.set_result(fn(*args, **kwargs))
                    except Exception as exc:
                        future.set_exception(exc)
                for handle in self.engine.transfer_handles:
                    if handle.error:
                        raise RuntimeError(
                            "transfer submission failed; completion is uncertain"
                        ) from handle.error
                self.engine._update_tasks(timeout=0)
                self.engine._reap_completed_tasks()
                coordinator = getattr(self.engine, "_prefetch", None)
                submitted = coordinator.tick() if coordinator is not None else False
                queued_prefetch = getattr(self.engine, "_queued_prefetch", None)
                if queued_prefetch is not None:
                    queued_prefetch.publish()
                with self.changed:
                    self.changed.notify_all()
                # Do not sleep while a second window slot can be filled. Once
                # the window is full, wait for completion/command, not busy-spin.
                active = (
                    coordinator.sessions.values() if coordinator is not None else ()
                )
                runnable = any(
                    s.reason is None
                    and s.target is not None
                    and s.cursor < s.target
                    and len(s.chunks) < s.options.max_inflight_chunks
                    for s in active
                )
                if self.stopping:
                    break
                # A command batch is bounded above; pending commands must not
                # sleep after their wake event was consumed at loop entry.
                if (
                    (runnable and submitted)
                    or not self.commands.empty()
                    or (
                        self.background_commands is not None
                        and not self.background_commands.empty()
                    )
                ):
                    timeout = 0
                else:
                    timeout = self.engine._next_runtime_wakeup(self.poll_s)
                self.wake.wait(timeout)
        except BaseException as exc:
            self.error = exc
        finally:
            with self.state_lock:
                self.stopping = True
            while True:
                try:
                    future, _, _, _ = self._next_command()
                except queue.Empty:
                    break
                future.set_exception(RuntimeError("FlexKV task runtime stopped"))
            with self.changed:
                self.changed.notify_all()
            if isinstance(self.wake, WakeupSocket):
                self.wake.close()

    def stop(self):
        with self.state_lock:
            if not self.stopping:
                self.stopping = True
                self.wake.set()
        if not self.is_owner:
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
