"""Host placement: CPU affinity of standalone FlexKV processes, NUMA spreading of the
CPU KV pool (real placement needs >= 2 NUMA nodes), and the NIXL view of a GPU chunk."""
import ctypes
import mmap
import os
from types import SimpleNamespace

import pytest
import torch

from flexkv.common import cpu_affinity, numa
from flexkv.common.cpu_affinity import ENV_CPUS, ENV_CPUS_PER_NODE, apply_configured_cpu_affinity
from flexkv.prefetch.runtime import TaskRuntime
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.storage import allocator as alloc
from flexkv.transfer.nixlutil import gpu_chunk_u8_view

MiB = 1 << 20


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(numa.ENV_ENABLE_NUMA_SPREAD, raising=False)
    monkeypatch.delenv(numa.ENV_NUMA_NODES, raising=False)
    monkeypatch.delenv(ENV_CPUS, raising=False)
    monkeypatch.delenv(ENV_CPUS_PER_NODE, raising=False)
    numa.get_spread_nodes.cache_clear()
    yield
    numa.get_spread_nodes.cache_clear()


def _layout(num_block=64, type=KVCacheLayoutType.BLOCKFIRST):
    return KVCacheLayout(type=type, num_layer=2, num_block=num_block, tokens_per_block=16,
                         num_head=2, head_size=64)


@pytest.mark.parametrize("enable,env,mems,cpu_nodes,arch,expected", [
    (None, None, [0, 1], {0, 1}, "x86_64", ()),  # off by default
    ("0", None, [0, 1], {0, 1}, "x86_64", ()),
    ("true", None, [0, 1], {0, 1}, "x86_64", "must be 0 or 1"),
    (" 1 ", None, [0, 1, 2], {0, 1}, "x86_64", (0, 1)),  # node 2: CXL memory, no CPUs
    ("1", None, [0], {0}, "x86_64", ()),
    ("1", "1-3", [0, 1, 2], {0, 1, 2}, "x86_64", (1, 2)),  # env within Mems_allowed
    ("1", " 2, 0-0 ,", [0, 1, 2], {0, 1}, "x86_64", (0, 2)),  # may pick memory-only nodes
    ("1", None, [0, 1], {0, 1}, "riscv64", ()),
    ("1", "0,a", [0, 1], {0, 1}, "x86_64", numa.ENV_NUMA_NODES),
])
def test_spread_node_selection(monkeypatch, enable, env, mems, cpu_nodes, arch, expected):
    for name, value in ((numa.ENV_ENABLE_NUMA_SPREAD, enable), (numa.ENV_NUMA_NODES, env)):
        if value is not None:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(numa, "_read_status_list", lambda key: list(mems))
    monkeypatch.setattr(numa, "node_cpus", lambda n: {n} if n in cpu_nodes else set())
    monkeypatch.setattr(numa.platform, "machine", lambda: arch)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            numa.get_spread_nodes()
    else:
        assert numa.get_spread_nodes() == expected


def test_no_regions_when_off_single_node_or_too_coarse():
    assert numa.plan_cpu_pool_numa_regions(1 << 30, 4096, 4096) == []  # flag off
    assert numa.plan_cpu_pool_numa_regions(1 << 30, 4096, 4096, (0,)) == []
    assert numa.plan_cpu_pool_numa_regions(0, 4096, 4096, (0, 1)) == []
    too_small = 4096 * numa._MIN_UNITS_PER_REGION * 2 - 1
    assert numa.plan_cpu_pool_numa_regions(too_small, 4096, 4096, (0, 1)) == []
    assert len(numa.plan_cpu_pool_numa_regions(too_small + 1, 4096, 4096, (0, 1))) == 2


def test_binding_covers_the_mapping_padding_and_reports_failure(monkeypatch):
    calls = []
    monkeypatch.setattr(numa, "bind_range", lambda a, n, node: calls.append((a, n, node)))
    assert numa.bind_cpu_pool(1000, [(0, 100, 0), (100, 100, 1)], 256, "t") is True
    assert calls == [(1000, 100, 0), (1100, 156, 1)]

    def eperm(*_):
        raise OSError(1, "EPERM")
    monkeypatch.setattr(numa, "bind_range", eperm)
    assert numa.bind_cpu_pool(0, [(0, 1, 0), (1, 1, 1)], 2, "t") is False


def test_flag_off_keeps_the_legacy_paths(monkeypatch):
    monkeypatch.setattr(numa, "_syscall", lambda *a: pytest.fail("NUMA syscall"))
    for name in ("populate_shmem_fd", "prefault_cpu_pool", "bind_cpu_pool"):
        monkeypatch.setattr(numa, name, lambda *a, **k: pytest.fail("NUMA path taken"))
    before = os.sched_getaffinity(0)
    numa.reset_inherited_numa_binding("test")
    assert os.sched_getaffinity(0) == before
    handle = alloc.CPUAllocator.allocate(_layout(), torch.bfloat16)
    assert handle.data.numel() == _layout().get_total_elements()
    assert not handle.data.is_shared()  # torch.empty, not the memfd pool

    from flexkv.transfer import backends
    monkeypatch.setattr(backends, "touch_pages", lambda *_: pytest.fail("touched pages"))
    backend = backends.MooncakeStoreBackend.__new__(backends.MooncakeStoreBackend)
    backend._cpu_buffer, backend.block_size_bytes = torch.empty(MiB, dtype=torch.uint8), 4096
    backend.cache_config = SimpleNamespace(hugepage_size_bytes=2 * MiB,
                                           mooncake_max_mr_size_bytes=1 << 40,
                                           mooncake_mr_split_policy="strict")
    assert backend._registration_regions(SimpleNamespace(mapped_size=None)) == [
        (backend._cpu_buffer.data_ptr(), MiB)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_numa_block_bytes_matches_the_worker_block_stride(dtype):
    from flexkv.transfer.workers.remote import CPURemoteTransferWorker
    layout = _layout()
    worker = CPURemoteTransferWorker.__new__(CPURemoteTransferWorker)
    worker.__dict__.update(has_multi_group=False, num_layers=2, kv_dim=layout.kv_dim,
                           num_kv_heads=layout.num_kv_heads, cpu_blocks=torch.empty(0),
                           cpu_layer_ptrs=torch.empty(0), cpu_blocks_mapped_size=None)
    assert alloc._numa_block_bytes(layout, dtype) == \
        worker._build_geometry(layout, dtype).cpu.block_stride
    multi = SimpleNamespace(type=KVCacheLayoutType.BLOCKFIRST, num_block=4,
                            layer_groups=[object()], get_block_stride=lambda: 12345)
    assert alloc._numa_block_bytes(multi, dtype) == 12345  # already bytes
    assert alloc._numa_block_bytes(_layout(8, KVCacheLayoutType.LAYERFIRST), dtype) == 1


def _real_spread_supported():
    nodes = [n for n in numa._read_status_list("Mems_allowed_list") if numa.node_cpus(n)]
    if len(nodes) < 2 or numa.platform.machine().lower() not in numa._SYSCALLS:
        return False
    page = mmap.mmap(-1, numa.PAGE_SIZE)
    try:
        numa.bind_range(ctypes.addressof(ctypes.c_char.from_buffer(page)), numa.PAGE_SIZE,
                        nodes[0])
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _real_spread_supported(), reason="needs >=2 NUMA nodes and mbind")
def test_spread_cpu_pool_lands_on_the_planned_nodes(monkeypatch):
    monkeypatch.setenv(numa.ENV_ENABLE_NUMA_SPREAD, "1")
    nodes = numa.get_spread_nodes()
    layout = _layout(num_block=1024)  # 64 MiB in bf16
    tensor = alloc.CPUAllocator.allocate(layout, torch.bfloat16).data
    assert tensor.is_shared()
    regions = numa.plan_cpu_pool_numa_regions(
        tensor.numel() * tensor.element_size(), alloc._numa_block_bytes(layout, torch.bfloat16),
        numa.PAGE_SIZE, nodes)
    assert len(regions) == len(nodes)
    for off, length, node in regions:
        addrs = [tensor.data_ptr() + off + k * (length // 16) for k in range(16)]
        numa.touch_pages(addrs)
        assert set(numa.query_page_nodes(addrs)) == {node}


def _chunk_view(tensor, block_id, block_stride, chunk):
    return gpu_chunk_u8_view(
        gpu_blocks=[tensor], gpu_block_type=0, num_layers=1, gpu_block_id=block_id, layer_id=0,
        kv_idx=0, gpu_kv_stride_b=block_stride, gpu_block_stride_b=block_stride,
        gpu_layer_stride_b=tensor.numel() * tensor.element_size(), chunk_size_b=chunk, kv_dim=1)


def test_nixl_chunk_view_aliases_noncontiguous_physical_storage():
    physical = torch.arange(3 * 4 * 2 * 6, dtype=torch.int16).view(3, 4, 2, 6)
    logical = physical.permute(0, 2, 1, 3)
    stride = 4 * 2 * 6 * 2
    first = physical[0].clone()
    view = _chunk_view(logical, 1, stride, stride)
    assert view.data_ptr() == logical.data_ptr() + stride
    view.zero_()
    assert torch.equal(physical[0], first) and not physical[1].any()
    with pytest.raises(ValueError, match="out of bounds"):
        _chunk_view(torch.zeros(1, 2, 3, 4, dtype=torch.float16), 1, 48, 1)


@pytest.mark.parametrize("spec,requested", [(None, {3, 7, 11, 15}), ("4-5", {4, 5}),
                                            ("9-4", None), ("1,-2", None), ("x", None)])
def test_cpu_affinity_binds_the_process_and_its_existing_threads(monkeypatch, spec, requested):
    monkeypatch.setenv(ENV_CPUS_PER_NODE, "1")  # the last core of each node; FLEXKV_CPUS wins
    if spec:
        monkeypatch.setenv(ENV_CPUS, spec)
    if requested is None:
        with pytest.raises(ValueError, match=ENV_CPUS):
            apply_configured_cpu_affinity("KVServer")
        return
    cpulists = {"node0": "0-3,8-11", "node1": "4-7,12-15"}
    read_text = cpu_affinity.Path.read_text
    monkeypatch.setattr(cpu_affinity.Path, "read_text", lambda path, *a, **k: (
        cpulists[path.parent.name] if path.name == "cpulist" else read_text(path, *a, **k)))
    monkeypatch.setattr(cpu_affinity, "_usable_nodes", lambda: [0, 1])
    monkeypatch.setattr(cpu_affinity, "_core_key", lambda cpu: ((cpu % 8) // 4, cpu % 4))
    effective, calls = requested - {5, 7, 15}, []  # what the cgroup lets it keep
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: calls.append((pid, cpus)))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: effective)
    listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda p: ["42", "123"] if p == "/proc/self/task"
                        else listdir(p))
    monkeypatch.setattr(cpu_affinity.threading, "get_native_id", lambda: 42)
    assert apply_configured_cpu_affinity("TransferManager")
    assert calls == [(0, requested), (123, effective)]


@pytest.mark.parametrize("setting", [ENV_CPUS, ENV_CPUS_PER_NODE])
def test_task_runtime_thread_keeps_the_host_affinity(monkeypatch, setting):
    monkeypatch.setenv(setting, "1")
    monkeypatch.setattr(cpu_affinity, "_tail_cpus", lambda count: {1})
    calls = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: calls.append(cpus))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {4, 5})
    runtime = TaskRuntime(SimpleNamespace(
        transfer_handles=[], _update_tasks=lambda **kwargs: None,
        _reap_completed_tasks=lambda: None, _next_runtime_wakeup=lambda poll_s: poll_s,
        _prefetch=SimpleNamespace(tick=lambda: False, sessions={})))
    runtime.start()
    try:
        assert runtime.call(os.sched_getaffinity, 0) == {4, 5} and calls == []
    finally:
        runtime.stop()
