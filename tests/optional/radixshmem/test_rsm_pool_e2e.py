"""KVManager on the radixshmem pool with real transfers: PUT lands in the
radix-server's CPU slots and FlexKV's SSD files; GET restores the bytes."""
import time
import uuid

import numpy as np

from _support.env import requires_c_ext, requires_cuda

TPB, BLOCKS = 16, 32


def _until(fn, timeout=120):
    deadline = time.monotonic() + timeout
    while not fn():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@requires_cuda()
@requires_c_ext
def test_get_restores_from_cpu_from_ssd_and_from_both(rsm_servers, tmp_path, monkeypatch):
    import torch

    from flexkv.common.config import CacheConfig, ModelConfig
    from flexkv.common.request import KVResponseStatus
    from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
    from flexkv.kvmanager import KVManager
    from flexkv.server.client import KVTPClient

    monkeypatch.setenv("FLEXKV_ENABLE_MPS", "0")
    model = ModelConfig(num_layers=4, num_kv_heads=4, head_size=64, dtype=torch.bfloat16)
    cfg = CacheConfig(tokens_per_block=TPB, enable_cpu=True, num_cpu_blocks=64,
                      enable_ssd=True, num_ssd_blocks=256, ssd_cache_dir=str(tmp_path))
    rsm_servers(model, cfg)
    manager = KVManager(model, cfg, server_recv_port=f"ipc:///tmp/rsm-e2e-{uuid.uuid4().hex}")
    manager.start()
    try:
        layout = KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST, num_layer=4, num_block=BLOCKS,
                               tokens_per_block=TPB, num_head=4, head_size=64, kv_dim=2)
        tensors = [torch.randn(tuple(layout.kv_shape[2:]), dtype=model.dtype, device="cuda")
                   for _ in range(model.num_layers * model.kv_dim)]
        expected = [t.clone() for t in tensors]
        KVTPClient(manager.gpu_register_port, dp_client_id=0, device_id=0).register_to_server(
            tensors, layout)
        _until(manager.is_ready, 180)
        tokens = slots = np.arange(BLOCKS * TPB, dtype=np.int64)

        def done(task):
            status = manager.wait(task, timeout=60, completely=True)[task].status
            assert status == KVResponseStatus.SUCCESS

        done(manager.put_async(tokens, slots))
        _until(lambda: manager.try_wait([]) is not None and not manager.has_running_graphs())
        for step in ("cpu", "ssd", "cpu+ssd"):
            if step != "cpu":
                manager._clear_cpu_cache()
            if step == "cpu+ssd":       # CPU [0, 8), SSD [8, 32)
                done(manager.put_async(tokens[:8 * TPB], slots[:8 * TPB]))
            for t in tensors:
                t.zero_()
            task, mask = manager.get_match(tokens)
            assert mask.all(), f"{step}: hit {int(mask.sum())}/{len(mask)} tokens"
            manager.launch(task, slots)
            done(task)
            torch.cuda.synchronize()
            assert all(torch.equal(t, e) for t, e in zip(tensors, expected)), step
    finally:
        manager.shutdown()
