from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flexkv.common.transfer import TransferType, WorkerKey
from flexkv.external import mooncake_store_utils as msu
from tests.test_mooncake_p0_isolation_and_fallback import _import_native_dependent_modules

_, te_mod, _, _, _, _, _ = _import_native_dependent_modules()
from flexkv.integration.sglang import decode_l3_writer as dlw  # noqa: E402
from flexkv.integration.sglang import direct_l3_publisher as dlp  # noqa: E402


pytestmark = pytest.mark.unit


def test_check_server_respects_setup_timeout_env_override(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_SETUP_TIMEOUT_S", "0.5")
    client = object.__new__(msu.MooncakeStoreClient)
    client._config = msu.MooncakeStoreConfig(
        master_addr="etcd://127.0.0.1:2379", global_segment_size=0
    )
    now = [0.0]
    sleeps = []

    def fake_perf_counter():
        return now[0]

    def fake_sleep(sec):
        sleeps.append(sec)
        now[0] += sec

    monkeypatch.setattr(msu.time, "perf_counter", fake_perf_counter)
    monkeypatch.setattr(msu.time, "sleep", fake_sleep)
    monkeypatch.setattr(client, "_resolve_master_host", lambda deadline: None)
    monkeypatch.setattr(client, "_cluster_id", lambda: "mooncake_cluster")

    with pytest.raises(ValueError, match="Launch mooncake store server timeout"):
        client.check_server()

    assert sleeps == [pytest.approx(0.5)]


def test_resolve_setup_timeout_invalid_env_falls_back(monkeypatch):
    monkeypatch.setattr(msu, "SETUP_TIMEOUT", 42)
    monkeypatch.setenv("FLEXKV_MOONCAKE_SETUP_TIMEOUT_S", "not-a-number")
    assert msu._resolve_setup_timeout() == 42.0

    monkeypatch.setenv("FLEXKV_MOONCAKE_SETUP_TIMEOUT_S", "-5")
    assert msu._resolve_setup_timeout() == 42.0


def test_check_server_shares_budget_across_etcd_and_segments(monkeypatch):
    monkeypatch.setenv("FLEXKV_MOONCAKE_SETUP_TIMEOUT_S", "0.5")
    client = object.__new__(msu.MooncakeStoreClient)
    client._config = msu.MooncakeStoreConfig(
        master_addr="etcd://a:2379,b:2379,c:2379", global_segment_size=0,
    )
    monkeypatch.setattr(client, "_cluster_id", lambda: "test")
    now = [0.0]
    monkeypatch.setattr(msu.time, "perf_counter", lambda: now[0])
    etcd_timeouts = []
    metrics_timeouts = []

    def discover(endpoint, key, timeout_s):
        etcd_timeouts.append(timeout_s)
        now[0] += 0.2
        if len(etcd_timeouts) == 1:
            raise OSError("unreachable endpoint")
        return "master"

    def segments(url, *, timeout):
        metrics_timeouts.append(timeout)
        now[0] = 0.6
        return SimpleNamespace(status_code=200, text="remote segment")

    monkeypatch.setattr(msu, "_query_etcd_master_view", discover)
    monkeypatch.setattr(msu.requests, "get", segments)
    with pytest.raises(ValueError, match="Launch mooncake store server timeout"):
        client.check_server()
    assert etcd_timeouts == pytest.approx([0.5, 0.3])
    assert metrics_timeouts == pytest.approx([0.1])


def test_etcd_discovery_stops_at_deadline(monkeypatch):
    client = object.__new__(msu.MooncakeStoreClient)
    client._config = msu.MooncakeStoreConfig(master_addr="etcd://a:2379,b:2379")
    monkeypatch.setattr(client, "_cluster_id", lambda: "test")
    now = [0.0]
    monkeypatch.setattr(msu.time, "perf_counter", lambda: now[0])

    def timeout(endpoint, key, timeout_s):
        now[0] += timeout_s
        raise TimeoutError

    query = Mock(side_effect=timeout)
    monkeypatch.setattr(msu, "_query_etcd_master_view", query)
    assert client._resolve_master_host(deadline=0.5) is None
    query.assert_called_once()


@pytest.mark.parametrize("probe", ["etcd", "segments"])
def test_readiness_deadline_bounds_slow_http_body(monkeypatch, probe):
    budget_s = 0.35
    release_response = threading.Event()
    started_response = threading.Event()
    finished_response = threading.Event()
    ready_document = b'{"kvs":[]}' if probe == "etcd" else b"ready"

    class SlowProbeHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Keep the socket active while withholding the end of the body.
            self.send_response(200)
            padding_size = 80
            self.send_header("Content-Length", str(padding_size + len(ready_document)))
            self.end_headers()
            try:
                for sent in range(padding_size):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    started_response.set()
                    if release_response.wait(0.02):
                        self.wfile.write(b" " * (padding_size - sent - 1))
                        break
                self.wfile.write(ready_document)
            finally:
                finished_response.set()

        do_POST = do_GET

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), SlowProbeHandler) as server:
        serving = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        serving.start()
        try:
            address = f"127.0.0.1:{server.server_port}"
            client = object.__new__(msu.MooncakeStoreClient)
            client._config = msu.MooncakeStoreConfig(
                master_addr=f"etcd://{address}" if probe == "etcd" else address,
                master_metrics_port=server.server_port,
                global_segment_size=0,
            )
            monkeypatch.setattr(client, "_cluster_id", lambda: "test")
            monkeypatch.setenv("FLEXKV_MOONCAKE_SETUP_TIMEOUT_S", str(budget_s))
            monkeypatch.setenv("NO_PROXY", "127.0.0.1")

            started = time.monotonic()
            with pytest.raises(ValueError, match="Launch mooncake store server timeout"):
                client.check_server()
            elapsed = time.monotonic() - started

            assert started_response.is_set()
            assert not finished_response.is_set()
            assert elapsed < 1.0
        finally:
            release_response.set()
            if started_response.is_set():
                assert finished_response.wait(timeout=2.0)
            server.shutdown()
            serving.join()


@pytest.mark.parametrize("isolate", ["1", "0"])
@pytest.mark.parametrize("segment_gb", [0, 4])
def test_transfer_engine_kv_write_worker_preserves_configured_segment(
    monkeypatch, tmp_path, isolate, segment_gb,
):
    monkeypatch.setenv("FLEXKV_MOONCAKE_ISOLATE_RW_WORKERS", isolate)

    config_path = tmp_path / "mooncake-store.json"
    config_path.write_text(json.dumps(vars(msu.MooncakeStoreConfig(global_segment_size=segment_gb))))

    def fake_mooncake_worker(**kwargs):
        config = msu.MooncakeStoreConfig.from_file(
            kwargs["cache_config"], kwargs.get("override_global_segment_size")
        )
        return SimpleNamespace(
            worker_id=10,
            global_segment_size=config.global_segment_size,
            ready_event=SimpleNamespace(wait=lambda timeout=None: True),
            process=SimpleNamespace(is_alive=lambda: True, pid=10),
        )

    monkeypatch.setattr(
        te_mod.MooncakeStoreTransferWorker, "create_worker", staticmethod(fake_mooncake_worker)
    )
    monkeypatch.setattr(
        te_mod.GPUCPUTransferWorker,
        "create_worker",
        staticmethod(
            lambda **kwargs: SimpleNamespace(
                worker_id=1,
                ready_event=SimpleNamespace(wait=lambda timeout=None: True),
                process=SimpleNamespace(is_alive=lambda: True, pid=1),
            )
        ),
    )
    monkeypatch.setattr(te_mod.threading, "Thread", lambda target: SimpleNamespace(start=Mock()))

    wk = WorkerKey(dp_client_id=0, pp_rank=0)
    gpu_handle = SimpleNamespace(
        get_tensor_handle_list=lambda: [],
        kv_layout=SimpleNamespace(num_layer=1, layer_groups=None),
        dtype="uint8",
        gpu_device_id=0,
    )
    cpu_handle = SimpleNamespace(
        get_worker_tensor=lambda: "cpu_tensor",
        kv_layout=SimpleNamespace(num_layer=1, layer_groups=None),
        dtype="uint8",
    )

    te = object.__new__(te_mod.TransferEngine)
    te._running = False
    te.mp_ctx = SimpleNamespace()
    te.finished_ops_queue = SimpleNamespace()
    te.pin_buffer = SimpleNamespace(get_buffer=lambda: "pin_buf")
    te.model_config = SimpleNamespace(effective_tp_size_per_node=1, layer_groups=None)
    te.cache_config = SimpleNamespace(
        use_mooncake_store_backend=True,
        mooncake_store_config_path=str(config_path),
        enable_gds=False,
        enable_kv_sharing=False,
    )
    te._cache_config = te.cache_config
    te._cpu_handle = cpu_handle
    te._ssd_handle = None
    te._remote_handle = None
    te.gpu_handle_groups = {wk: [gpu_handle]}
    te._gpu_blocks_per_group = None
    te._gpu_layouts_per_group = None
    te._has_swa = False
    te._swa_gpu_handles = {}
    te._swa_cpu_handle = None
    te._swa_ssd_handle = None
    te._swa_remote_handle = None
    te._swa_layer_groups = None
    te._swa_gpu_blocks_per_group = None
    te._swa_gpu_layouts_per_group = None
    te._compressors = {"gpu_cpu": None, "gpu_cpu_tp": None, "cpu_ssd": None}
    te._scheduler_loop = lambda: None

    te._init_workers()

    kv_write = te._worker_map[TransferType.H2REMOTE]
    kv_read = te._worker_map[TransferType.REMOTE2H]
    assert kv_write.global_segment_size == segment_gb * 1024**3
    if isolate == "1":
        assert kv_read.global_segment_size == 0
    else:
        assert kv_read is kv_write


def test_decode_l3_writer_batch_exists_uses_bounded_metadata_rpc():
    calls = []

    class _BoundedClient:
        def batch_exists_impl(self, keys):
            return [1] * len(keys)

        def run_bounded_metadata_rpc(self, fn, *args):
            calls.append((fn, args))
            return True, fn(*args)

    writer = dlw.DecodeL3Writer.__new__(dlw.DecodeL3Writer)
    writer.client = _BoundedClient()
    assert writer._batch_exists(["k1", "k2"]) == [1, 1]
    assert len(calls) == 1

    class _TimeoutClient:
        def batch_exists_impl(self, keys):
            raise AssertionError("should be invoked through run_bounded_metadata_rpc")

        def run_bounded_metadata_rpc(self, fn, *args):
            return False, None

    writer.client = _TimeoutClient()
    with pytest.raises(TimeoutError):
        writer._batch_exists(["k1"])


def test_direct_l3_publisher_batch_exists_uses_bounded_metadata_rpc():
    calls = []

    class _ImplClient:
        def batch_exists_impl(self, keys):
            return [1, 0]

        def run_bounded_metadata_rpc(self, fn, *args):
            calls.append(("impl", args))
            return True, fn(*args)

    assert dlp._batch_exists(_ImplClient(), ["k1", "k2"]) == [1, 0]
    assert len(calls) == 1

    class _TimeoutImplClient:
        def batch_exists_impl(self, keys):
            return [1]

        def run_bounded_metadata_rpc(self, fn, *args):
            return False, None

    with pytest.raises(TimeoutError):
        dlp._batch_exists(_TimeoutImplClient(), ["k1"])

    class _LegacyClient:
        def batch_exists(self, keys):
            return 1

        def run_bounded_metadata_rpc(self, fn, *args):
            calls.append(("legacy", args))
            return True, fn(*args)

    assert dlp._batch_exists(_LegacyClient(), ["k1", "k2"]) == [1, 0]
    assert len(calls) == 2
