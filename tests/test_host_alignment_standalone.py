"""No-Torch registration geometry, rollback and metadata lifetime contracts."""

import ast
import ctypes
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_host():
    tree = ast.parse((ROOT / "flexkv/transfer/host_buffer.py").read_text())
    selected = {"host_register_align_bytes", "_align_cudahost_chunk_bytes", "_get_cudahost_chunk_bytes",
                "cudaHostRegister", "cudaHostUnregister", "_unregister_host_range"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in selected]
    for node in nodes:
        node.returns = None
        for arg in ast.walk(node):
            if isinstance(arg, ast.arg):
                arg.annotation = None
    driver = SimpleNamespace(cudaHostRegister=Mock(return_value=0), cudaHostUnregister=Mock(return_value=0))
    metadata = (Mock(), Mock())
    ns = dict(ctypes=ctypes, os=os, _FLEXKV_CUDAHOST_CHUNK_SAFETY_MARGIN_BYTES=4096,
              _get_cudart=lambda: driver, _get_cudahost_register_flags=lambda: 0,
              _host_region_api=lambda: metadata, _registered_ranges={},
              _registered_ranges_lock=threading.Lock(), flexkv_logger=Mock())
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "host_buffer.py", "exec"), ns)
    return ns, driver, metadata


@pytest.fixture
def host(monkeypatch):
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", str(64 / 1024**2))
    return load_host()


def buffer(size=128 * 1024):
    return SimpleNamespace(data_ptr=lambda: 0x100000, numel=lambda: size, element_size=lambda: 1)


@pytest.mark.parametrize("groups,itemsize,expected", [(None, 2, 12288), ([object()], 2, 6144),
                                                       (None, 1, 6144)])
def test_stride_unit_conversion(host, groups, itemsize, expected):
    ns, _, _ = host
    layout = SimpleNamespace(layer_groups=groups, get_block_stride=lambda: 6144)
    assert ns["host_register_align_bytes"](layout, SimpleNamespace(itemsize=itemsize)) == expected


@pytest.mark.parametrize("stride,expected", [(0, 60 * 1024), (4096, 60 * 1024),
                                              (24 * 1024, 48 * 1024), (6000, None)])
def test_lcm_chunk_geometry(host, stride, expected):
    ns, _, _ = host
    if expected is None:
        with pytest.raises(ValueError, match="register align quantum"):
            ns["_get_cudahost_chunk_bytes"](stride)
    else:
        assert ns["_get_cudahost_chunk_bytes"](stride) == expected


def test_aligned_metadata_is_reused_after_environment_change(host, monkeypatch):
    ns, driver, metadata = host
    tensor = buffer()
    ns["cudaHostRegister"](tensor, align_bytes=24 * 1024)
    metadata[0].assert_called_once_with(0x100000, 128 * 1024, 48 * 1024)
    assert [call.args[1].value for call in driver.cudaHostRegister.call_args_list] == [49152, 49152, 32768]
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", "0")
    ns["cudaHostUnregister"](tensor)
    assert [call.args[0].value for call in driver.cudaHostUnregister.call_args_list] == [
        0x100000, 0x100000 + 49152, 0x100000 + 98304]
    metadata[1].assert_called_once_with(0x100000)
    assert not ns["_registered_ranges"]


def test_cuda_failure_rolls_back_aligned_chunks_before_metadata(host):
    ns, driver, metadata = host
    driver.cudaHostRegister.side_effect = [0, 7]
    with pytest.raises(RuntimeError, match="offset=49152"):
        ns["cudaHostRegister"](buffer(), align_bytes=24 * 1024)
    assert driver.cudaHostUnregister.call_count == 1
    metadata[0].assert_not_called()
    assert not ns["_registered_ranges"]


def test_explicit_zero_preserves_whole_pool_registration(host, monkeypatch):
    ns, driver, metadata = host
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", "0")
    ns["cudaHostRegister"](buffer(), align_bytes=12345)
    assert driver.cudaHostRegister.call_count == 1
    metadata[0].assert_called_once_with(0x100000, 128 * 1024, 0)
