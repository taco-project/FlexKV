"""PP1 receipt protocol: carry store-pending state on the existing work broadcast.

No added collective. Never infer a distributed decision from a local empty
queue. A newly created preparation may wait one scheduler iteration. Reset and
flush fences always use the original readiness protocol.
"""

from .config import Switch

from contextvars import ContextVar
from functools import wraps
import os
from pathlib import Path
import time
import weakref

FLAG = Switch("FLEXKV_L2_IDLE_STORE")
CACHE = None
ACTIVE = ContextVar("idle_store_receiver", default=None)
FRAME = "flexkv.idle-store.probe.v2"


def cache():
    return CACHE() if CACHE is not None else None


def supported(receiver, parallel, value):
    if value is None or parallel.enable_dp_attention or parallel.pp_size != 1:
        return False
    sync = value.flexkv_connector._sync_ctx
    return (
        sync.pp_size == 1
        and parallel.tp_size > 1
        and (parallel.tp_size == sync.attn_tp_size * sync.attn_cp_size)
        and (receiver.tp_group.ranks == list(range(parallel.tp_size)))
    )


def install_scheduler(module):
    original = module.Scheduler.__init__

    @wraps(original)
    def init(self, *args, **kwargs):
        global CACHE
        original(self, *args, **kwargs)
        value = self.tree_cache
        if hasattr(value, "flexkv_connector"):
            CACHE = weakref.ref(value)

    module.Scheduler.__init__ = init


def decode_frame(answer):
    if (
        type(answer) is not tuple
        or len(answer) != 4
        or answer[0] != FRAME
        or (type(answer[2]) is not bool)
        or (type(answer[3]) is not bool)
    ):
        raise RuntimeError("Invalid distributed store-pending announcement")
    return (answer[2], answer[3], answer[1])


def broadcast_work(payload, enabled, pending, rank, dist_group=None, src=0, force_cpu_device=True):
    """Stable wire in both toggle states; one existing header for empty work.

    0=disabled, -1=enabled/empty, -2=enabled/pending. Positive headers carry
    requests plus both mode bits. Only the leader reads the live selector.
    Every rank always decodes this same format, including during transitions.
    """
    import pickle
    import torch
    import torch.distributed as dist

    if not force_cpu_device:
        raise RuntimeError("Idle-store probe requires CPU work broadcast")
    leader = rank == src
    raw = None
    if leader:
        if not payload:
            code = (-2 if pending else -1) if enabled else 0
        else:
            raw = pickle.dumps((FRAME, payload, bool(enabled), bool(pending)))
            code = len(raw)
        header = torch.tensor([code], dtype=torch.long, device="cpu")
    else:
        header = torch.empty(1, dtype=torch.long, device="cpu")
    dist.broadcast(header, src=src, group=dist_group)
    code = int(header.item())
    if code <= 0:
        if code not in (0, -1, -2):
            raise RuntimeError("Invalid distributed store-pending header")
        return (code != 0, code == -2, [])
    if leader:
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    else:
        data = torch.empty(code, dtype=torch.uint8, device="cpu")
    dist.broadcast(data, src=src, group=dist_group)
    return decode_frame((FRAME, payload, bool(enabled), bool(pending)) if leader else pickle.loads(bytes(data.numpy())))


def install_receiver(module, transport=None):
    cls = module.SchedulerRequestReceiver
    original_recv = cls.recv_requests

    @wraps(original_recv)
    def recv(self, *args, **kwargs):
        value = cache()
        if value is not None:
            value._l2_store_pending = None
        return original_recv(self, *args, **kwargs)

    cls.recv_requests = recv
    original = cls._broadcast_reqs_across_ranks

    @wraps(original)
    def broadcast(self, *args, **kwargs):
        value = cache()
        if not supported(self, module.get_parallel(), value):
            return original(self, *args, **kwargs)
        token = ACTIVE.set((self, value))
        try:
            return original(self, *args, **kwargs)
        finally:
            ACTIVE.reset(token)

    cls._broadcast_reqs_across_ranks = broadcast
    original_wire = module.broadcast_pyobj

    @wraps(original_wire)
    def wire(payload, *args, **kwargs):
        context = ACTIVE.get()
        if context is None:
            return original_wire(payload, *args, **kwargs)
        (receiver, value) = context
        leader = receiver.tp_group.rank == 0
        enabled = FLAG.exists() if leader else False
        pending = bool(value._pending_store_copies) if leader else False
        (enabled, pending, answer) = (transport or broadcast_work)(payload, enabled, pending, *args, **kwargs)
        value._l2_store_enabled = enabled
        value._l2_store_pending = pending if enabled else None
        value._l2_store_announcements = getattr(value, "_l2_store_announcements", 0) + 1
        return answer

    module.broadcast_pyobj = wire


def install_cache(module):
    cls = module.FlexKVHybridRadixCache
    original = cls._launch_ready_store_copies

    @wraps(original)
    def launch(self, *args, **kwargs):
        if getattr(self, "_l2_store_pending", None) is False and (not getattr(self, "_l2_force_store_fence", False)):
            self._l2_store_skips = getattr(self, "_l2_store_skips", 0) + 1
            return
        self._l2_store_polls = getattr(self, "_l2_store_polls", 0) + 1
        return original(self, *args, **kwargs)

    cls._launch_ready_store_copies = launch
    original_fence = cls._fence_store_preparations

    @wraps(original_fence)
    def fence(self, *args, **kwargs):
        previous = getattr(self, "_l2_force_store_fence", False)
        self._l2_force_store_fence = True
        try:
            return original_fence(self, *args, **kwargs)
        finally:
            self._l2_force_store_fence = previous

    cls._fence_store_preparations = fence


def no_background_graphs(connector):
    manager = getattr(connector, "kv_manager", None)
    if manager is None or getattr(manager, "server_client_mode", None) is not False:
        return False
    engine = getattr(manager, "kv_task_engine", None)
    if engine is None or getattr(engine, "_runtime", None) is not None or hasattr(engine, "_prefetch"):
        return False
    graphs = getattr(engine, "graph_to_task", None)
    queued = getattr(engine, "_prefetch_queue", None)
    return type(graphs) is dict and (not graphs) and (queued is not None) and (not queued)


def install_connector(module):
    original = module.FlexKVConnector.drain_launched_loads

    @wraps(original)
    def drain(self, *args, **kwargs):
        if FLAG.exists() and (not self._launched_load_tids) and no_background_graphs(self):
            now = time.monotonic()
            previous = getattr(self, "_l2_last_idle_graph_poll", None)
            if previous is not None and now - previous < 1:
                self._l2_idle_graph_skips = getattr(self, "_l2_idle_graph_skips", 0) + 1
                return
            self._l2_last_idle_graph_poll = now
        return original(self, *args, **kwargs)

    module.FlexKVConnector.drain_launched_loads = drain
