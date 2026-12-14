from __future__ import annotations

import threading
import weakref

from flexkv.common.debug import flexkv_logger
from flexkv.common.transfer import DeviceType, TransferType


class SSDRecovery:
    """Poll even when idle so the planner can release its old writer lock."""

    def __init__(self, planner):
        self.index_id = planner.ssd_cache_engine.client.info.index_id
        self.paused = False
        self.draining = False
        self.active = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, args=(weakref.ref(planner),),
                                        name="flexkv-ssd-index", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)

    def track(self, plan):
        if not plan.transfer_graph.num_ops:
            return
        for op in plan.transfer_graph._op_map.values():
            if op.transfer_type in (TransferType.H2DISK, TransferType.DISK2H):
                op.ssd_index_id = self.index_id
        # D2H can finish before the SSD write, so count the entire graph.
        self.active += 1
        plan.on_complete.append(self._done)
        plan.on_abort.append(self._done)

    def _done(self):
        self.active -= 1

    def _watch(self, ref):
        last_error = None
        while not self._stop.wait(0.2):
            planner = ref()
            if planner is None:
                return
            try:
                self._poll(planner)
                last_error = None
            except Exception as exc:
                if last_error != str(exc):
                    flexkv_logger.warning(f"SSD index unavailable, pausing cache requests: {exc}")
                    last_error = str(exc)
                self.paused = True
                self._stop.wait(1)
            finally:
                del planner

    def _poll(self, planner):
        old = planner.ssd_cache_engine
        if not self.draining:
            if old.client is None:
                self._stop.set()
                return
            changed = old.client.index_changed()
            with planner._cache_tree_lock:
                if not changed:
                    self.index_id = old.client.info.index_id
                    self.paused = False
                    return
                self.draining = self.paused = True
        with planner._cache_tree_lock:
            if self.active:
                return
            old.close()
        # Release the old mapping before Configure waits for the exclusive lock.
        fresh = planner._build_ssd_cache_engine(planner.cache_config, None)
        with planner._cache_tree_lock:
            if self._stop.is_set():
                fresh.close()
                return
            planner.ssd_cache_engine = planner.cache_engines[DeviceType.SSD] = fresh
            self.index_id = fresh.client.info.index_id
            self.draining = self.paused = False
            flexkv_logger.info(f"Reattached SSD index {fresh.shm_name} ({self.index_id})")
