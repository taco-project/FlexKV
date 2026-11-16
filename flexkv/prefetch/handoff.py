"""One exclusive engine owner at a time; direct calls avoid per-GET thread RPC.

Only CPU store jobs use the bounded worker queue. Existing synchronous engine
calls execute on their caller while owning the same gate. Nested public calls
keep that ownership; no background completion pump races scheduler mutations.
"""

from concurrent.futures import Future
import queue
import threading


class HandoffRuntime:
    background_polling = False

    def __init__(self, engine):
        self.engine = engine
        self.commands = queue.Queue(maxsize=1024)
        self.changed = threading.Condition()
        self.state_lock = threading.Lock()
        self.gate = threading.Lock()
        self.permission = threading.Condition()
        self.paused = False
        self.prefer_callers = False
        self.callers_waiting = 0
        self.priority_yields = 0
        self.prioritized_calls = 0
        self.owner = None
        self.error = None
        self.stopping = False
        self.accepting = True
        self.thread = threading.Thread(
            target=self._run, name="flexkv-cpu-store-owner", daemon=True
        )

    @property
    def is_owner(self):
        return self.owner == threading.get_ident()

    def start(self):
        self.thread.start()

    def _check(self):
        if self.error:
            raise RuntimeError(
                "FlexKV CPU owner failed; source slots retained"
            ) from self.error
        if self.stopping:
            raise RuntimeError("FlexKV CPU owner is stopped")
        if not self.accepting and threading.current_thread() is not self.thread:
            raise RuntimeError("FlexKV CPU owner is closing")

    def call(self, fn, *args, **kwargs):
        if self.is_owner:
            return fn(*args, **kwargs)
        tracked = self.prefer_callers
        if tracked:
            with self.permission:
                self.callers_waiting += 1
                self.prioritized_calls += 1
        try:
            with self.gate:
                return self._execute_owned(fn, *args, **kwargs)
        finally:
            if tracked:
                with self.permission:
                    self.callers_waiting -= 1
                    self.permission.notify_all()

    def set_caller_priority(self, enabled):
        with self.permission:
            self.prefer_callers = bool(enabled)
            self.permission.notify_all()

    def _execute_owned(self, fn, *args, **kwargs):
        self._check()
        self.owner = threading.get_ident()
        try:
            return fn(*args, **kwargs)
        finally:
            self.owner = None
            with self.changed:
                self.changed.notify_all()

    def pause(self):
        with self.permission:
            self.paused = True

    def resume(self):
        with self.permission:
            self.paused = False
            self.permission.notify_all()

    def _queued_call(self, fn, *args, **kwargs):
        while True:
            with self.permission:
                self.permission.wait_for(
                    lambda: (
                        not self.paused
                        and (not self.prefer_callers or self.callers_waiting == 0)
                        or not self.accepting
                    )
                )
            with self.gate:
                with self.permission:
                    if self.accepting and (
                        self.paused or (self.prefer_callers and self.callers_waiting)
                    ):
                        self.priority_yields += 1
                        continue
                return self._execute_owned(fn, *args, **kwargs)

    def submit(self, fn, *args, **kwargs):
        future = Future()
        future.set_running_or_notify_cancel()
        with self.state_lock:
            self._check()
            if not self.accepting:
                raise RuntimeError("FlexKV CPU owner is closing")
            self.commands.put_nowait((future, fn, args, kwargs))
        return future

    def try_call(self, fn, *args, **kwargs):
        if self.is_owner:
            return (True, fn(*args, **kwargs))
        if not self.gate.acquire(blocking=False):
            return (False, None)
        try:
            self._check()
            self.owner = threading.get_ident()
            try:
                return (True, fn(*args, **kwargs))
            finally:
                self.owner = None
                with self.changed:
                    self.changed.notify_all()
        finally:
            self.gate.release()

    def _run(self):
        try:
            while True:
                command = self.commands.get()
                try:
                    if command is None:
                        return
                    future, fn, args, kwargs = command
                    try:
                        result = self._queued_call(fn, *args, **kwargs)
                    except Exception as exc:
                        future.set_exception(exc)
                    else:
                        future.set_result(result)
                finally:
                    self.commands.task_done()
        except BaseException as exc:
            self.error = exc
        finally:
            with self.state_lock:
                self.accepting = False
                self.stopping = True
            while True:
                try:
                    command = self.commands.get_nowait()
                except queue.Empty:
                    break
                try:
                    if command is not None:
                        command[0].set_exception(
                            RuntimeError(
                                "FlexKV CPU owner stopped; source slots retained"
                            )
                        )
                finally:
                    self.commands.task_done()
            with self.changed:
                self.changed.notify_all()

    def flush(self, timeout=30):
        if self.is_owner:
            raise RuntimeError("Cannot fence queued CPU jobs from their active owner")
        self.resume()
        self.submit(lambda: None).result(timeout=timeout)

    def stop(self):
        if self.is_owner:
            raise RuntimeError("Cannot stop the active CPU owner")
        with self.state_lock:
            if self.stopping:
                return
            self.accepting = False
        self.resume()
        self.commands.put(None, timeout=5)
        self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise TimeoutError("CPU owner did not stop; source slots retained")
        with self.gate:
            pass
