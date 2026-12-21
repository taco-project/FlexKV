"""Byte correctness of the GPU<->CPU transfer kernels.

Each case fills the GPU with random bits, copies them to the CPU, checks the
CPU bytes against the layout the strides describe, zeroes the GPU, copies back
and compares every element.  The parameter space (shape x layout x rank-share
mode x engine x CE knobs x API x TP) is far too large for a full product, so
``CASES`` is an all-pairs cover of it, generated once with a fixed seed: every
value of every knob meets every value of every other knob at least once.
"""
import os
import random

import pytest
import torch

from _support.env import cuda_count, requires_c_ext, requires_cuda
from _support.eventfd_probe import Fds
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.transfer.region_batch import (
    RegionSpec,
    build_region_batch,
    make_requests,
    rank_share_mode,
)

pytestmark = [requires_cuda(), requires_c_ext]

DTYPE = torch.float16
ES = DTYPE.itemsize
LF, BF = "LAYERFIRST", "BLOCKFIRST"

# (layers, blocks, tokens_per_block, kv heads, head_dim); one kv head = MLA.
SHAPES = {
    "mla": (4, 8, 16, 1, 512),
    "mla-tpb1": (2, 4, 1, 1, 512),
    "dsv32": (61, 256, 16, 1, 576),  # 512 lora + 64 rope: not a power of two
    "mha": (4, 8, 16, 8, 128),
    "mha-tpb1": (2, 4, 1, 8, 128),
    "gqa": (4, 8, 16, 2, 128),  # one kv head per rank at TP2
    "qwen3.5": (15, 64, 16, 4, 256),  # widest head
    "llama70b": (80, 256, 16, 8, 128),
}

DIMS = dict(
    shape=list(SHAPES),
    kv_dim=[1, 2],
    tp=[1, 2],
    mode=["sharded", "all_write", "rank0_only", "layer_parallel", "rank_rotate",
          "bogus"],  # unknown names must degrade to sharded
    designated=[0, 1],
    layout=[LF, BF],
    api=["tp", "region", "layerwise"],
    ce=[False, True],
    path_opt=[False, True],
    memcpy2d=[False, True],
    threshold=[8, 2],
    pattern=["contiguous", "few_seg", "scattered"],
    gather_threads=[0, 1, 4, 8],
    gather_nt=[True, False],
    notify=["hostfunc", "polling"],
    lg=[1, 0],  # layers per layerwise request; 0 = all of them
)
DEFAULT = {name: values[0] for name, values in DIMS.items()}
DEFAULT.update(shape="mha", kv_dim=2, tp=2, ce=True, path_opt=True, gather_threads=4)


def _normalize(c):
    """Pin knobs the case does not read, so the cover does not count them."""
    _, blocks, _, heads, _ = SHAPES[c["shape"]]
    if heads > 1 or c["tp"] == 1:
        c["mode"] = "sharded"
    if c["mode"] != "rank0_only":
        c["designated"] = 0
    if not c["ce"]:
        c.update(path_opt=False, memcpy2d=False, gather_threads=4, gather_nt=True)
    if not c["ce"] or c["layout"] == BF:
        c["threshold"] = 8
    if c["api"] != "layerwise":
        c.update(notify="hostfunc", lg=1)
    if heads % c["tp"] and heads > 1:
        return None
    if c["pattern"] == "scattered" and blocks <= c["threshold"]:
        return None
    return c


def _all_pairs(dims, normalize, seed=2026, pool=1500):
    names = list(dims)
    rng = random.Random(seed)
    cands = {}
    for _ in range(pool):
        c = normalize({n: rng.choice(v) for n, v in dims.items()})
        if c is not None:
            cands[tuple(c[n] for n in names)] = c
    pairs = {k: {(i, k[i], j, k[j]) for i in range(len(k)) for j in range(i + 1, len(k))}
             for k in cands}
    todo = set().union(*pairs.values())
    chosen = []
    while todo:
        best = max(pairs, key=lambda k: len(pairs[k] & todo))
        chosen.append(cands[best])
        todo -= pairs[best]
    return chosen


CASES = _all_pairs(DIMS, _normalize)


def _case_id(c):
    engine = "ce" if c["ce"] else "sm"
    return (f"{c['shape']}-kv{c['kv_dim']}-tp{c['tp']}-{c['layout'][:2]}-{c['mode']}"
            f"-{c['api']}-{engine}-{c['pattern']}")


def _block_ids(pattern, n):
    """Permutations of range(n): 1, 4 and ~n contiguous runs."""
    ids = torch.arange(n, dtype=torch.int64)
    if pattern == "few_seg":
        q = n // 4
        ids = torch.cat([ids[:q], ids[2 * q:3 * q], ids[q:2 * q], ids[3 * q:]])
    elif pattern == "scattered":
        ids = torch.randperm(n, generator=torch.Generator().manual_seed(42))
    # The kernel reads the id list from the device through UVA.
    return ids.pin_memory()


class Rig:
    """GPU tensors, a CPU buffer and their strides, built the way the worker does.

    GPU is one tensor per layer per rank, LAYERFIRST, holding the rank's head
    slice; MLA ranks hold identical copies.  The CPU block holds every rank's
    slice back to back (``all_write`` instead gives each rank its own blocks).
    """

    def __init__(self, c, num_layers=None):
        self.c = c
        layers, self.blocks, self.tpb, self.heads, self.head_dim = SHAPES[c["shape"]]
        self.layers = num_layers or layers
        self.n = c["tp"]
        self.kv = c["kv_dim"]
        self.bf = c["layout"] == BF
        self.h = self.heads // self.n if self.heads > 1 else 1
        self.all_write = self.heads == 1 and self.n > 1 and c["mode"] == "all_write"
        self.gpu_layout = self._layout(LF, self.blocks, self.h)
        self.cpu_layout = self._layout(c["layout"], self.blocks, self.heads)
        cpu_blocks = self.blocks * self.n if self.all_write else self.blocks
        stride_layout = self._layout(c["layout"], cpu_blocks, self.heads)
        if self.heads > 1 and self.bf:
            stride_layout = stride_layout.div_head(self.n)
        block = self.cpu_layout.get_block_stride() * ES
        self.cpu_strides = dict(cpu_kv_stride=stride_layout.get_kv_stride() * ES,
                                cpu_layer_stride=stride_layout.get_layer_stride() * ES,
                                cpu_block_stride=block, cpu_tp_stride=block // self.n)
        shape = self._layout(c["layout"], cpu_blocks, self.heads).kv_shape
        self.cpu = torch.zeros(tuple(shape), dtype=DTYPE, pin_memory=True)
        self.gpu = []
        for r in range(self.n):
            if self.heads == 1 and r:
                self.gpu.append(self.gpu[0].to(f"cuda:{r}"))
                continue
            dims = (self.layers, self.kv, self.blocks, self.tpb, self.h, self.head_dim)
            bits = torch.randint(-2**15, 2**15 - 1, dims, dtype=torch.int16, device=f"cuda:{r}")
            self.gpu.append(bits.view(DTYPE))
        self.ref = [t.clone() for t in self.gpu]
        self.ids = _block_ids(c["pattern"], self.blocks)

    def _layout(self, kind, blocks, heads):
        return KVCacheLayout(type=KVCacheLayoutType[kind], num_layer=self.layers,
                             num_block=blocks, tokens_per_block=self.tpb, num_head=heads,
                             head_size=self.head_dim, kv_dim=self.kv, num_kv_heads=self.heads)

    def ce_kwargs(self):
        c = self.c
        return dict(ce_segment_threshold=c["threshold"], ce_path_opt=c["path_opt"],
                    ce_enable_memcpy2d=c["memcpy2d"], ce_gather_threads=c["gather_threads"],
                    ce_gather_nt=c["gather_nt"], is_blockfirst=self.bf, num_kv_heads=self.heads)

    def _gpu_geometry(self):
        g = self.gpu_layout
        return ([t[l].data_ptr() for t in self.gpu for l in range(self.layers)],
                [g.get_kv_stride() * ES] * self.n, [g.get_block_stride() * ES] * self.n,
                [g.get_layer_stride() * ES] * self.n, [g.get_chunk_size() * ES] * self.n)

    def tp_group(self):
        from flexkv import c_ext
        ptrs, kv, block, layer, chunk = self._gpu_geometry()
        return c_ext.TPTransferThreadGroup(
            num_gpus=self.n, gpu_block_ptrs_flat=ptrs, num_tensors_per_gpu=self.layers,
            cpu_blocks_ptr=self.cpu.data_ptr(), num_layers=self.layers,
            gpu_kv_strides_in_bytes=kv, gpu_block_strides_in_bytes=block,
            gpu_layer_strides_in_bytes=layer, gpu_chunk_sizes_in_bytes=chunk,
            gpu_device_ids=list(range(self.n)), enable_nvcomp=False, nvcomp_batch_size=0,
            nvcomp_data_type=0, **self.ce_kwargs())

    def tp_copy(self, group, h2d):
        s = self.cpu_strides
        group.tp_group_transfer(
            gpu_block_id_tensor=self.ids, cpu_block_id_tensor=self.ids,
            cpu_kv_stride_in_bytes=s["cpu_kv_stride"],
            cpu_layer_stride_in_bytes=s["cpu_layer_stride"],
            cpu_block_stride_in_bytes=s["cpu_block_stride"],
            cpu_tp_stride_in_bytes=s["cpu_tp_stride"], transfer_num_cta=4,
            is_host_to_device=h2d, use_ce_transfer=self.c["ce"], layer_id=0,
            layer_granularity=self.layers, kv_dim=self.kv, num_kv_heads=self.heads,
            kv_shared_across_ranks_mode=self.c["mode"], designated_rank=self.c["designated"])

    def spec(self, name="kv"):
        ptrs, kv, block, layer, chunk = self._gpu_geometry()
        return RegionSpec(name=name, cpu_ptr=self.cpu.data_ptr(), gpu_block_ptrs_flat=ptrs,
                          num_tensors_per_gpu=self.layers, gpu_kv_strides=kv,
                          gpu_block_strides=block, gpu_layer_strides=layer,
                          gpu_chunk_sizes=chunk, num_layers=self.layers, kv_dim=self.kv,
                          num_kv_heads=self.heads, **self.cpu_strides)

    def batch(self, rigs=None):
        rigs = rigs or [self]
        return build_region_batch([r.spec(f"region{i}") for i, r in enumerate(rigs)],
                                  list(range(self.n)), **self.ce_kwargs())

    def requests(self, h2d, num_regions=1, **kw):
        return make_requests(num_regions, self.ids, self.ids, h2d, transfer_num_cta=4,
                             use_ce_transfer=self.c["ce"],
                             share_mode=rank_share_mode(self.c["mode"]),
                             designated_rank=self.c["designated"], **kw)

    def layerwise_h2d(self):
        """Per-layer H2D with real eventfds: each milestone posts once per rank."""
        group = self.batch()
        step = self.c["lg"] or self.layers
        reqs = []
        for start in range(0, self.layers, step):
            req = self.requests(True, layer_id=start,
                                layer_granularity=min(step, self.layers - start))[0]
            req.milestone_layer = start
            reqs.append(req)
        with Fds(num_counters=1, tp_size=self.n, num_layers=self.layers) as fds:
            group.set_layer_eventfds(fds.tensor(), self.n, self.layers, self.c["notify"])
            group.submit_layerwise(reqs, [], 0)
            ok, err = group.wait_layer_completion(120.0)
            assert ok, err
            self.sync()
            for req in reqs:
                assert fds.units(req.milestone_layer) == [1] * self.n, req.milestone_layer
            del group

    def sync(self):
        for r in range(self.n):
            torch.cuda.synchronize(r)

    def zero_gpu(self):
        for t in self.gpu:
            t.zero_()
        self.sync()

    def check_cpu(self):
        """CPU = [block][rank slice][layer][kv] (BF) or [layer][kv][block][rank slice]."""
        slices = self.n if self.heads > 1 else 1
        dims = (self.tpb, self.h, self.head_dim)
        if self.bf:
            v = self.cpu.view(-1, slices, self.layers, self.kv, *dims)
            v = v.permute(1, 2, 3, 0, 4, 5, 6)
        else:
            v = self.cpu.view(self.layers, self.kv, -1, slices, *dims)
            v = v.permute(3, 0, 1, 2, 4, 5, 6)
        for r in range(self.n):
            if self.heads > 1:
                got = v[r]
            elif self.all_write:
                got = v[0, :, :, r * self.blocks:(r + 1) * self.blocks]
            else:
                got = v[0]
            want = self.ref[r].cpu()
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"rank {r}"

    def check_gpu(self):
        for r, (got, want) in enumerate(zip(self.gpu, self.ref)):
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), f"rank {r}"


def _skip_unrunnable(c):
    if cuda_count() < c["tp"]:
        pytest.skip(f"needs {c['tp']} GPUs")
    if not c["ce"] and os.environ.get("FLEXKV_TEST_SKIP_KERNEL"):
        pytest.skip("SM copy kernel disabled via FLEXKV_TEST_SKIP_KERNEL")


def _roundtrip(rig):
    api = rig.c["api"]
    if api == "region":
        group = rig.batch()
        group.submit(rig.requests(False), True)
    else:
        group = rig.tp_group()
        rig.tp_copy(group, h2d=False)
    rig.sync()
    rig.check_cpu()
    rig.zero_gpu()
    if api == "tp":
        rig.tp_copy(group, h2d=True)
    elif api == "region":
        group.submit(rig.requests(True), True)
    del group
    if api == "layerwise":
        rig.layerwise_h2d()
    rig.sync()
    rig.check_gpu()


@pytest.mark.parametrize("c", CASES, ids=[_case_id(c) for c in CASES])
def test_roundtrip(c):
    _skip_unrunnable(c)
    _roundtrip(Rig(c))


@pytest.mark.parametrize("layout,kv_dim,ce", [(LF, 1, False), (LF, 2, True),
                                              (BF, 1, True), (BF, 2, False)])
def test_region_batch_matches_per_group(layout, kv_dim, ce):
    """Two regions with different layer counts in one batch move exactly the
    bytes two separate TP groups move, and read every region back."""
    c = dict(DEFAULT, layout=layout, kv_dim=kv_dim, ce=ce)
    _skip_unrunnable(c)
    rigs = [Rig(c, num_layers=4), Rig(c, num_layers=2)]
    for r in rigs:
        group = r.tp_group()
        r.tp_copy(group, h2d=False)
        del group
    rigs[0].sync()
    expected = [r.cpu.clone() for r in rigs]
    for r in rigs:
        r.cpu.zero_()
    group = rigs[0].batch(rigs)
    group.submit(rigs[0].requests(False, num_regions=2), True)
    rigs[0].sync()
    for r, want in zip(rigs, expected):
        assert torch.equal(r.cpu.view(torch.int16), want.view(torch.int16))
        r.zero_gpu()
    group.submit(rigs[0].requests(True, num_regions=2), True)
    rigs[0].sync()
    for r in rigs:
        r.check_gpu()


@pytest.mark.parametrize("shape,layout,kv_dim,iouring,io_opt", [
    ("mla", LF, 1, 0, False), ("mla", BF, 2, 512, True),
    ("mha", BF, 2, 0, True), ("mha", LF, 1, 512, False)])
def test_ssd_read_feeds_layerwise_h2d(tmp_path, shape, layout, kv_dim, iouring, io_opt):
    """The engine's GET from SSD: a standalone DISK2H fills the CPU block,
    then per-layer H2D reads it."""
    from flexkv.c_ext import SSDIOCTX, transfer_kv_blocks_ssd
    c = dict(DEFAULT, shape=shape, layout=layout, kv_dim=kv_dim,
             tp=min(2, cuda_count()), api="layerwise")
    rig = Rig(c)
    group = rig.tp_group()
    rig.tp_copy(group, h2d=False)
    del group
    rig.sync()
    expected = rig.cpu.clone()

    path = tmp_path / "ssd.bin"
    with open(path, "wb") as f:
        os.truncate(f.fileno(), rig.cpu.numel() * ES)
    full = rig.cpu_layout
    ids = torch.arange(rig.blocks, dtype=torch.int64)
    kw = dict(ioctx=SSDIOCTX({0: [str(path)]}, 1, iouring, 0),
              cpu_layer_id_list=torch.arange(rig.layers, dtype=torch.int32),
              cpu_tensor_ptr=rig.cpu.data_ptr(), ssd_block_ids=ids, cpu_block_ids=ids,
              cpu_layer_stride_in_bytes=full.get_layer_stride() * ES,
              cpu_kv_stride_in_bytes=full.get_kv_stride() * ES,
              ssd_layer_stride_in_bytes=full.get_layer_stride() * ES,
              ssd_kv_stride_in_bytes=full.get_kv_stride() * ES,
              chunk_size_in_bytes=full.get_chunk_size() * ES,
              block_stride_in_bytes=full.get_block_stride() * ES,
              num_blocks_per_file=rig.blocks, round_robin=1, num_threads_per_device=4,
              kv_dim=kv_dim, ssd_io_opt=io_opt)
    transfer_kv_blocks_ssd(is_read=False, **kw)
    rig.cpu.zero_()
    transfer_kv_blocks_ssd(is_read=True, **kw)
    assert torch.equal(rig.cpu.view(torch.int16), expected.view(torch.int16))

    rig.zero_gpu()
    rig.layerwise_h2d()
    rig.check_gpu()


# ---- host memory the kernels read: hugepage-backed, registered in chunks ----

def test_hugepage_host_buffer_roundtrip(monkeypatch):
    from flexkv.storage.allocator import (DEFAULT_HUGE_PAGE_SIZE, alloc_hugepage_tensor,
                                          free_hugepage_tensor)
    from flexkv.transfer.host_buffer import cudaHostRegister, cudaHostUnregister
    # Chunked registration (#323): several registrations behind one buffer.
    monkeypatch.setenv("FLEXKV_CUDAHOST_CHUNK_SIZE_GB", str(1 / 1024))
    rig = Rig(dict(DEFAULT, tp=1, shape="qwen3.5", layout=BF))
    try:
        buf = alloc_hugepage_tensor(rig.cpu.numel(), DTYPE, DEFAULT_HUGE_PAGE_SIZE)
    except Exception as e:  # no hugepages reserved on this host
        pytest.skip(f"hugepage allocation failed: {e}")
    cudaHostRegister(buf)
    try:
        rig.cpu = buf.view(rig.cpu.shape)
        _roundtrip(rig)
    finally:
        cudaHostUnregister(buf)
        free_hugepage_tensor(buf)


@pytest.mark.parametrize("register_fails", [False, True])
def test_hugepage_host_buffer_falls_back_to_pinned(monkeypatch, register_fails):
    from flexkv.storage import allocator
    from flexkv.transfer import host_buffer
    live_before = set(allocator._live_hugepage_mappings)
    if register_fails:
        def refuse(tensor):
            raise RuntimeError("cudaHostRegister refused")
        monkeypatch.setattr(host_buffer, "cudaHostRegister", refuse)
    handle = host_buffer.allocate_host_buffer(
        1 << 20, torch.bfloat16, use_hugepage=True,
        hugepage_size_bytes=allocator.DEFAULT_HUGE_PAGE_SIZE)
    if not register_fails and not handle.is_hugepage:
        pytest.skip("no hugepages reserved on this host")
    assert handle.is_hugepage == handle.is_cuda_registered == (not register_fails)
    if register_fails:
        assert handle.tensor.is_pinned()
    handle.release()
    handle.release()
    assert not handle.is_hugepage and not handle.is_cuda_registered
    assert set(allocator._live_hugepage_mappings) == live_before


# ---- interleaved [block, kv, token, ...] pages ----

def test_layerwise_h2d_into_kv_interleaved_pages():
    """Recsys/HSTU pages are [block, kv, token, head, dim]: the GPU block pitch
    is 2*chunk, which memcpy2d must land in one CE hop."""
    from flexkv.transfer.template import gpu_strides_from_tensor
    layers, blocks, tpb, heads, dim = 8, 32, 32, 4, 64
    chunk = tpb * heads * dim * ES
    gpu = torch.zeros((layers, blocks, 2, tpb, heads, dim), dtype=DTYPE, device="cuda:0")
    per_layer = list(gpu.unbind(0))
    kv_s, blk_s, layer_s = gpu_strides_from_tensor(per_layer[0], tpb, ES, 2)
    assert blk_s == 2 * chunk
    cpu_layout = KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST, num_layer=layers,
                               num_block=blocks, tokens_per_block=tpb, num_head=heads,
                               head_size=dim, kv_dim=2, num_kv_heads=heads)
    cpu = torch.arange(cpu_layout.kv_shape.numel(), dtype=torch.int32).to(DTYPE)
    cpu = cpu.reshape(tuple(cpu_layout.kv_shape)).pin_memory()
    spec = RegionSpec(
        name="kv", cpu_ptr=cpu.data_ptr(),
        cpu_kv_stride=cpu_layout.get_kv_stride() * ES,
        cpu_layer_stride=cpu_layout.get_layer_stride() * ES,
        cpu_block_stride=cpu_layout.get_block_stride() * ES,
        cpu_tp_stride=cpu_layout.get_block_stride() * ES,
        gpu_block_ptrs_flat=[t.data_ptr() for t in per_layer], num_tensors_per_gpu=layers,
        gpu_kv_strides=[kv_s], gpu_block_strides=[blk_s], gpu_layer_strides=[layer_s],
        gpu_chunk_sizes=[chunk], num_layers=layers, kv_dim=2, num_kv_heads=heads)
    group = build_region_batch([spec], [0], ce_path_opt=True, ce_enable_memcpy2d=True,
                               num_kv_heads=heads)
    ids = torch.arange(blocks, dtype=torch.int64).pin_memory()
    reqs = []
    for layer in range(layers):
        req = make_requests(1, ids, ids, True, use_ce_transfer=True, layer_id=layer,
                            layer_granularity=1)[0]
        req.milestone_layer = layer
        reqs.append(req)
    with Fds(num_counters=1, tp_size=1, num_layers=layers) as fds:
        group.set_layer_eventfds(fds.tensor(), 1, layers, "hostfunc")
        group.submit_layerwise(reqs, [], 0)
        ok, err = group.wait_layer_completion(120.0)
        assert ok, err
        torch.cuda.synchronize()
        del group
    # CPU LAYERFIRST is [layer, kv, block, ...]; the GPU page is [block, kv, ...].
    assert torch.equal(gpu.cpu().transpose(1, 2), cpu)
