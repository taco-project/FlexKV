"""Registration geometry and lifetime contracts; no large allocations needed."""
import math

import pytest

from flexkv.transfer import host_buffer as hb


class Buffer:
    def __init__(self, size):
        self.size = size

    def data_ptr(self):
        return 0x10000000000

    def numel(self):
        return self.size

    def element_size(self):
        return 1


@pytest.fixture
def runtime(monkeypatch):
    registered, unregistered, published = [], [], []
    monkeypatch.delenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", raising=False)
    monkeypatch.setattr(hb, "_registered_chunk_bytes", {})

    def register(ptr, size, flags):
        registered.append((ptr.value, size.value))
        return 0

    def unregister(ptr):
        unregistered.append(ptr.value)
        return 0

    monkeypatch.setattr(hb, "_runtime_symbol", lambda cuda, hip:
                        unregister if "Unregister" in cuda else register)
    monkeypatch.setattr(hb, "_publish_host_buffer_chunks",
                        lambda *args: published.append(args))
    monkeypatch.setattr(hb, "_unpublish_host_buffer_chunks", lambda ptr: None)
    return registered, unregistered, published


@pytest.mark.parametrize("rocm,override,chunked", [
    (True, None, True), (True, "0", False), (False, None, False),
    (False, "1", True), (True, "0.5", True),
])
def test_registration_policy_preserves_block_boundaries_and_teardown(
        monkeypatch, runtime, rocm, override, chunked):
    monkeypatch.setattr(hb, "_is_rocm", lambda: rocm)
    if override is not None:
        monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", override)
    stride = 5928192  # main KV plus Index-K, 78/21 layers, page size 64
    tensor = Buffer(stride * 23183)
    hb.cudaHostRegister(tensor, align_bytes=stride)
    registered, unregistered, published = runtime
    assert sum(size for ptr, size in registered) == tensor.size
    assert len(registered) > 1 if chunked else len(registered) == 1
    if chunked:
        chunk = registered[0][1]
        assert chunk % math.lcm(stride, 4096) == 0
        limit = float(override or "1") * 1024**3
        assert chunk < limit
        assert all(ptr == tensor.data_ptr() + i * chunk
                   for i, (ptr, size) in enumerate(registered))
        assert published == [(tensor.data_ptr(), tensor.size, chunk)]
    else:
        assert registered == [(tensor.data_ptr(), tensor.size)]
        assert published == []
    # Changing the env after registration must not alter cleanup geometry.
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", "0.125")
    hb.cudaHostUnregister(tensor)
    assert unregistered == [ptr for ptr, size in registered]


def test_automatic_limit_fits_large_block_quantum(monkeypatch, runtime):
    monkeypatch.setattr(hb, "_is_rocm", lambda: True)
    stride = (1 << 30) + 4096
    tensor = Buffer(stride * 3)
    hb.cudaHostRegister(tensor, align_bytes=stride)
    assert [size for ptr, size in runtime[0]] == [stride] * 3
    hb.cudaHostUnregister(tensor)


def test_explicit_limit_below_quantum_is_rejected(monkeypatch, runtime):
    monkeypatch.setattr(hb, "_is_rocm", lambda: True)
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", "1")
    stride = (1 << 30) + 4096
    with pytest.raises(ValueError, match="smaller than register align quantum"):
        hb.cudaHostRegister(Buffer(stride * 3), align_bytes=stride)
    assert runtime[0] == []


def test_failed_address_table_publication_rolls_back_all_chunks(monkeypatch, runtime):
    monkeypatch.setattr(hb, "_is_rocm", lambda: True)

    def fail(*args):
        raise RuntimeError("device address table unavailable")

    monkeypatch.setattr(hb, "_publish_host_buffer_chunks", fail)
    with pytest.raises(RuntimeError, match="device address table unavailable"):
        hb.cudaHostRegister(Buffer(3 << 30), align_bytes=4096)
    assert runtime[1] == [ptr for ptr, size in runtime[0]]
    assert hb._registered_chunk_bytes == {}
