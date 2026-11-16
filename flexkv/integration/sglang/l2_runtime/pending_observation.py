"""FCFS observations apply to requests still waiting after admission.

Only the observational refresh is deferred. Formal matches, held GETs, slot
allocation, admission, order and transfer calls remain in the native function.
Every normal early return still refreshes the surviving waiting queue. An
exception restores the scope without initiating a new collective.
"""

from .config import Switch

from functools import wraps
import os
from pathlib import Path

FLAG = Switch("FLEXKV_L2_PENDING_AFTER_ADMIT")


def install_cache(module):
    cls = module.FlexKVHybridRadixCache
    original = cls.refresh_pending_prefix_metrics

    @wraps(original)
    def refresh(self, waiting_queue):
        if getattr(self, "_l2_defer_pending_probe", False):
            self._l2_pending_probe_deferred = getattr(self, "_l2_pending_probe_deferred", 0) + 1
            return
        self._l2_pending_probe_requests = getattr(self, "_l2_pending_probe_requests", 0) + len(waiting_queue)
        return original(self, waiting_queue)

    refresh._pending_after_admit_probe = True
    cls.refresh_pending_prefix_metrics = refresh


def install_scheduler(module):
    cls = module.Scheduler
    original = cls._get_new_batch_prefill_raw

    @wraps(original)
    def get_new(self, *args, **kwargs):
        cache = self.tree_cache
        refresh = getattr(cache, "refresh_pending_prefix_metrics", None)
        if (
            not FLAG.exists()
            or self.server_args.schedule_policy != "fcfs"
            or (not getattr(refresh, "_pending_after_admit_probe", False))
        ):
            return original(self, *args, **kwargs)
        if getattr(cache, "_l2_defer_pending_probe", False):
            raise RuntimeError("Nested pending probe deferral")
        cache._l2_defer_pending_probe = True
        try:
            result = original(self, *args, **kwargs)
        finally:
            cache._l2_defer_pending_probe = False
        refresh(self.waiting_queue)
        cache._l2_pending_probe_after_admit = getattr(cache, "_l2_pending_probe_after_admit", 0) + 1
        return result

    cls._get_new_batch_prefill_raw = get_new
