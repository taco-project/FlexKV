"""Attach the accepted runtime helpers before SGLang creates its workers."""

import importlib
import importlib.abc
import importlib.machinery
import sys

from .config import configure

_profile = None
_status = None
_failure = None


def _engine(module):
    from . import async_store, compact_lookup
    from .config import Switch

    compact_lookup.FLAG = Switch("FLEXKV_L2_COMPACT_LOOKUP")
    async_store.install_engine(module)


def _connector(module):
    from . import async_store, compact_lookup, cpu_slots, idle_store

    cpu_slots.install_connector(module)
    idle_store.install_connector(module)
    async_store.install_connector(module)


def _cache(module):
    from . import async_store, batch_enqueue, compact_lookup
    from . import cpu_slots, idle_store, pending_observation, steady_slots

    cls = module.FlexKVHybridRadixCache
    required = (
        "_alloc_restore_slots",
        "_launch_ready_store_copies",
        "_fence_store_preparations",
        "refresh_pending_prefix_metrics",
    )
    if not all(hasattr(cls, name) for name in required):
        raise RuntimeError("Flash L2 runtime needs the paired SGLang adaptation and aligned-restore patch")
    idle_store.install_cache(module)
    cpu_slots.install_allocators()
    steady_slots.install_allocators()
    async_store.install_cache(module)
    batch_enqueue.install_cache(module)
    pending_observation.install_cache(module)
    compact_lookup.install_cache(module)


def _scheduler(module):
    from . import async_store, idle_store, pending_observation, steady_slots

    idle_store.install_scheduler(module)
    async_store.install_scheduler_phase(module)
    steady_slots.install_scheduler(module)
    pending_observation.install_scheduler(module)


def _receiver(module):
    from . import async_store, idle_store

    idle_store.install_receiver(module, transport=async_store.broadcast_work)
    async_store.install_poll_receiver(module)


_HOOKS = {
    "flexkv.kvtask": _engine,
    "flexkv.integration.sglang.connector": _connector,
    "sglang.srt.mem_cache.storage.flexkv.flexkv_hybrid_radix_cache": _cache,
    "sglang.srt.managers.scheduler": _scheduler,
    "sglang.srt.managers.scheduler_components.request_receiver": _receiver,
}


def _apply(module, callback):
    if not getattr(module, "_flexkv_l2_runtime_attached", False):
        callback(module)
        module._flexkv_l2_runtime_attached = True


class _Loader(importlib.abc.Loader):
    def __init__(self, original, callback):
        self.original, self.callback = original, callback

    def create_module(self, spec):
        create = getattr(self.original, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module):
        self.original.exec_module(module)
        _apply(module, self.callback)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        callback = _HOOKS.get(fullname)
        if callback is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader, callback)
        return spec


def install(profile):
    global _profile, _status, _failure
    if _failure is not None:
        raise RuntimeError("An earlier L2 runtime initialization failed; restart the interpreter") from _failure
    if _profile is not None:
        if profile != _profile:
            raise RuntimeError("An L2 runtime profile cannot change in a running interpreter")
        return _status
    _status = configure(profile)
    _profile = profile
    if profile == "glm52":
        return _status
    # Registration is opt-in via the launcher; ordinary SDK import is unchanged.
    sys.meta_path.insert(0, _Finder())
    for name, callback in _HOOKS.items():
        loaded = sys.modules.get(name)
        if loaded is not None:
            _apply(loaded, callback)
    try:
        importlib.import_module("flexkv.kvtask")
    except BaseException as error:
        _failure = error
        raise
    return _status
