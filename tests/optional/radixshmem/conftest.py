import contextlib
import os

import pytest


@pytest.fixture
def rsm_servers(monkeypatch):
    """start(model, cache): CPU (sized to the config) + SSD index radix-servers in-process."""
    radixshmem = pytest.importorskip("radixshmem", reason="radixshmem not on PYTHONPATH")
    if "index_id" not in getattr(radixshmem.NodeInfo, "__dataclass_fields__", {}):
        pytest.skip("radixshmem lacks NodeInfo.index_id, which FlexKV's SSD tier needs")
    from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
    from flexkv.server import shm_radix_bootstrap as bootstrap

    monkeypatch.setattr(bootstrap, "READY_TIMEOUT_S", 60.0)
    started, tag = [], os.getpid()

    def sweep(name):
        for suffix in ("", ".sock", "_data"):
            with contextlib.suppress(FileNotFoundError):
                os.remove(f"/dev/shm/{name.lstrip('/')}{suffix}")

    def start(model_config, cache_config):
        cpu_name, ssd_name = f"/rsmt_cpu{tag}_{len(started)}", f"/rsmt_ssd{tag}_{len(started)}"
        for key, value in (("RADIXSHMEM_SERVER_NAME", cpu_name),
                           ("RADIXSHMEM_SSD_SERVER_NAME", ssd_name), ("ENABLE_RADIXSHMEM", True)):
            monkeypatch.setenv(f"FLEXKV_{key}", str(int(value)) if value is True else value)
            monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, key.lower(), value)
        geo = bootstrap.expected_geometry(model_config, cache_config)
        swa_bytes = cache_config.swa.num_slots * geo.swa_slot_bytes if geo.has_swa else 0
        data_bytes = cache_config.num_cpu_blocks * geo.full_slot_bytes + swa_bytes
        for cfg in (radixshmem.ServerConfig(name=cpu_name, data_bytes=data_bytes, prefault=False,
                                            swa_ratio=swa_bytes / data_bytes),
                    radixshmem.ServerConfig(name=ssd_name)):
            sweep(cfg.name)
            started.append((cfg.name, radixshmem.RadixServer(cfg).start()))

    yield start
    for name, server in reversed(started):
        server.close()
        sweep(name)
