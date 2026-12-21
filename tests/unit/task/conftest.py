"""A real KVTaskEngine whose transfer handles are in-memory completion queues."""
from types import SimpleNamespace as NS

import pytest

from flexkv.common.config import CacheConfig, ModelConfig
from task_fakes import TPB


def fake_transfer_handle():
    """Tests put CompletedOps in ``pending``; the next wait() returns them."""
    handle = NS(pending=[], start=lambda: None, shutdown=lambda: None, is_ready=lambda: True)
    handle.wait = lambda timeout: [handle.pending.pop(0) for _ in list(handle.pending)]
    return handle


@pytest.fixture
def make_engine(monkeypatch):
    import flexkv.kvtask as kvtask

    def make(num_handles=1, **cache_kwargs):
        handles = iter([fake_transfer_handle() for _ in range(num_handles)])
        monkeypatch.setattr(kvtask, "TransferManagerHandle", lambda *a, **k: next(handles))
        cache_kwargs.setdefault("num_cpu_blocks", 128)
        model = ModelConfig(num_layers=2, num_kv_heads=2, head_size=8)
        engine = kvtask.KVTaskEngine(model, CacheConfig(tokens_per_block=TPB, **cache_kwargs))
        engine.transfer_handles += [next(handles) for _ in range(num_handles - 1)]
        engine.required_completed_count = num_handles
        return engine

    return make
