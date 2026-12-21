"""KVManager end to end: real TP client processes register GPU KV, and every
GET's bytes are checked against what the matching PUT wrote.

A block's bytes are a function of its own tokens (and of the rank, when ranks
hold different heads), so a block restored from the wrong tokens, rank, layer
or tier shows up as a byte mismatch.
"""
import contextlib
import itertools
import multiprocessing as mp
import os
import socket
import struct
import threading
import time

import pytest
import torch

from _support.env import cuda_count, requires_c_ext, requires_cuda
from _support.eventfd_probe import Fds
from flexkv.common.config import CacheConfig, LayerGroupSpec, ModelConfig
from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.request import KVResponseStatus
from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.kvmanager import KVManager

pytestmark = [requires_cuda(), requires_c_ext]

TPB, BLOCKS, PER_REQ = 16, 256, 16
STARTUP_S = 120
_PORTS = itertools.count()


def _main_layout(mc, num_blocks):
    layout = KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST, num_layer=mc.num_layers,
                           num_block=num_blocks, tokens_per_block=TPB,
                           num_head=mc.num_kv_heads, head_size=mc.head_size,
                           kv_dim=mc.kv_dim, num_kv_heads=mc.num_kv_heads)
    return layout.div_head(mc.tp_size) if mc.num_kv_heads > 1 else layout


def _tp_client(port, rank, mc, layout_kind, conn):
    """One TP rank: allocate GPU KV the way the framework does and register it."""
    from flexkv.server.client import KVTPClient
    try:
        dev = f"cuda:{rank}"
        layout = _main_layout(mc, BLOCKS)
        if layout_kind == "vllm-packed":  # [block, head, token, dim] view of [b, t, h, d]
            main = [torch.empty((BLOCKS, TPB, layout.num_head, layout.head_size),
                                dtype=mc.dtype, device=dev).permute(0, 2, 1, 3)
                    for _ in range(mc.num_layers)]
        elif layout_kind == "vllm-mla":
            main = [torch.empty((BLOCKS, TPB, layout.head_size), dtype=mc.dtype, device=dev)
                    for _ in range(mc.num_layers)]
        else:
            main = [torch.empty(tuple(layout.kv_shape[1:]), dtype=mc.dtype, device=dev)
                    for _ in range(mc.num_layers)]
        client = KVTPClient(port, dp_client_id=0, pp_rank=0, intra_client_id=rank,
                            device_id=rank)
        indexer = []
        if mc.layer_groups:
            g = mc.layer_groups[-1]
            tpb_g = TPB // g.compress_ratio
            indexer = [torch.empty((BLOCKS, tpb_g, g.head_size), dtype=g.dtype, device=dev)
                       for _ in range(g.num_layers)]
            idx_layout = KVCacheLayout(type=KVCacheLayoutType.LAYERFIRST,
                                       num_layer=g.num_layers, num_block=BLOCKS,
                                       tokens_per_block=tpb_g, num_head=1,
                                       head_size=g.head_size, kv_dim=1, num_kv_heads=1)
            client.register_to_server(kv_caches=main, kv_layout=layout,
                                      layer_groups=mc.layer_groups,
                                      gpu_layouts=[layout, idx_layout],
                                      handles_per_group=[main, indexer])
        else:
            client.register_to_server(main, layout)
        conn.send(([TensorSharedHandle(t) for t in main],
                   [TensorSharedHandle(t) for t in indexer]))
        conn.close()
        while True:
            time.sleep(1)
    except Exception:
        conn.send(None)
        raise


class Blocks:
    """Writes and checks per-block byte patterns in every rank's GPU KV."""

    def __init__(self, ranks, kv_dim, layout_kind, rank_specific):
        self.views = []  # per rank: tensors whose dim 0 is the block id, as bytes
        for main, indexer in ranks:
            if layout_kind == "layerfirst":
                main = [t[kv] for t in main for kv in range(kv_dim)]
            self.views.append([t.view(torch.uint8) for t in main + indexer])
        self.rank_specific = rank_specific
        self.weights = torch.arange(1, TPB + 1, dtype=torch.int64) * 31

    def _expected(self, tokens, blocks, rank, j, view):
        seeds = (tokens.view(-1, TPB) * self.weights).sum(1) % 1000003
        seeds = seeds + 131 * j + (977 * rank if self.rank_specific else 0)
        per_block = view[0].numel()
        vals = (seeds[:, None] + torch.arange(per_block)) % 251 + 1
        return vals.to(torch.uint8).view(len(blocks), *view.shape[1:]).to(view.device)

    def fill(self, tokens, blocks):
        for r, views in enumerate(self.views):
            for j, v in enumerate(views):
                v[blocks] = self._expected(tokens, blocks, r, j, v)

    def clear(self, blocks):
        for v in (v for views in self.views for v in views):
            v[blocks] = 0

    def check(self, tokens, mask, blocks):
        n = int(mask.sum()) // TPB
        for r, views in enumerate(self.views):
            for j, v in enumerate(views):
                want = self._expected(tokens[:n * TPB], blocks[:n], r, j, v)
                assert torch.equal(v[blocks[:n]], want), f"rank {r} tensor {j}"


@contextlib.contextmanager
def kv_session(mc, cc, layout_kind="layerfirst"):
    port = f"ipc:///tmp/flexkv_test_{os.getpid()}_{next(_PORTS)}"
    kvm = KVManager(model_config=mc, cache_config=cc, dp_client_id=0, server_recv_port=port)
    procs = []
    try:
        kvm.start()
        ctx = mp.get_context("spawn")
        ranks = []
        for rank in range(mc.tp_size):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_tp_client, daemon=True,
                               args=(kvm.gpu_register_port, rank, mc, layout_kind, child))
            proc.start()
            procs.append(proc)
            child.close()
            assert parent.poll(STARTUP_S), f"TP client {rank} did not register"
            handles = parent.recv()
            assert handles is not None, f"TP client {rank} failed"
            ranks.append(tuple([h.get_tensor() for h in hs] for hs in handles))
        deadline = time.monotonic() + STARTUP_S
        while not kvm.is_ready():
            assert all(p.is_alive() for p in procs), "a TP client died"
            assert time.monotonic() < deadline, "KVManager never became ready"
            time.sleep(0.2)
        yield kvm, Blocks(ranks, mc.kv_dim, layout_kind, mc.num_kv_heads > 1)
    finally:
        for proc in procs:
            proc.terminate()
            proc.join(5)
            if proc.is_alive():
                proc.kill()
        kvm.shutdown()


def _requests(seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [(torch.randint(0, 100, (PER_REQ * TPB,), generator=gen),
             torch.arange(i * PER_REQ, (i + 1) * PER_REQ))
            for i in range(BLOCKS // PER_REQ)]


def _slots(blocks):
    return (blocks.repeat_interleave(TPB) * TPB
            + torch.arange(TPB).repeat(len(blocks)))


def _ok(results):
    for res in results.values():
        assert res.status == KVResponseStatus.SUCCESS, res.status
    return results


def _put_all(kvm, data, reqs, namespace=None):
    # One at a time: a PUT larger than the free CPU blocks is truncated.
    for tokens, blocks in reqs:
        data.fill(tokens, blocks)
        put = kvm.put_async(token_ids=tokens, slot_mapping=_slots(blocks),
                            token_mask=None, namespace=namespace)
        _ok(kvm.wait([put], completely=True))
        data.clear(blocks)


def _get(kvm, data, tokens, blocks, namespace=None):
    task, _ = kvm.get_match(token_ids=tokens, token_mask=None, namespace=namespace)
    kvm.launch(task, _slots(blocks))
    mask = _ok(kvm.wait([task], completely=True))[task].return_mask
    data.check(tokens, mask, blocks)
    return int(mask.sum())


def _get_batch(kvm, data, reqs, layerwise=False, namespace=None):
    """One batched launch; returns the hit token count after checking bytes."""
    ids = [kvm.get_match(token_ids=t, token_mask=None, namespace=namespace)[0]
           for t, _ in reqs]
    kw = dict(layerwise_transfer=True) if layerwise else {}
    (batch_id,) = kvm.launch(task_ids=ids, slot_mappings=[_slots(b) for _, b in reqs],
                             as_batch=True, **kw)
    masks = _ok(kvm.wait(batch_id, completely=True))[batch_id].return_mask
    assert len(masks) == len(reqs)
    for (tokens, blocks), mask in zip(reqs, masks):
        data.check(tokens, mask, blocks)
    return sum(int(m.sum()) for m in masks)


def _mixed_workload(kvm, data, namespace=None):
    """PUT half, then GET those back while PUTting the rest, then a batched GET.
    Capacity always covers everything written, so every GET must fully hit."""
    reqs = _requests()
    half = len(reqs) // 2
    _put_all(kvm, data, reqs[:half], namespace)
    # A PUT shorter than one block stores nothing and must still succeed.
    short = kvm.put_async(token_ids=torch.randint(0, 100, (8,)), slot_mapping=_slots(
        torch.tensor([BLOCKS - 1]))[:8], token_mask=None, namespace=namespace)
    _ok(kvm.wait([short], completely=True))

    for (tokens, blocks), new in zip(reqs[:half], reqs[half:]):
        data.fill(*new)
        put = kvm.put_async(token_ids=new[0], slot_mapping=_slots(new[1]),
                            token_mask=None, namespace=namespace)
        assert _get(kvm, data, tokens, blocks, namespace) == len(tokens)
        _ok(kvm.wait([put], completely=True))
    for _, blocks in reqs:
        data.clear(blocks)
    # A batch's SSD hits are all staged into CPU at once: keep it under 64 blocks.
    picked = reqs[1:len(reqs):5]
    assert _get_batch(kvm, data, picked, namespace=namespace) == PER_REQ * TPB * len(picked)


def _configs(model, cache, ssd_dir=None):
    mc = dict(num_layers=4, num_kv_heads=8, head_size=128, dtype=torch.float16, kv_dim=2,
              tp_size=1, dp_size=1)
    cc = dict(tokens_per_block=TPB, enable_cpu=True, enable_ssd=False,
              enable_remote=False, num_cpu_blocks=1024)
    if cache == "ssd":  # CPU smaller than what is written: GETs read SSD
        cc.update(enable_ssd=True, num_cpu_blocks=64, num_ssd_blocks=1024,
                  ssd_cache_dir=[str(ssd_dir / "0"), str(ssd_dir / "1")])
    mc.update(model)
    return ModelConfig(**mc), CacheConfig(**cc)


FP8 = getattr(torch, "float8_e4m3fn", torch.uint8)
CASES = [  # (id, model overrides, cache tier, GPU layout, namespace)
    ("mha-tp2-ssd", dict(tp_size=2), "ssd", "layerfirst", None),
    ("fp32-ns", dict(dtype=torch.float32), "cpu", "layerfirst", ["tenant"]),
    ("mla-tp2-vllm-mla", dict(num_kv_heads=1, head_size=576, kv_dim=1, tp_size=2), "ssd",
     "vllm-mla", None),
    ("fp8-vllm-packed", dict(dtype=FP8, kv_dim=1, head_size=256), "cpu", "vllm-packed",
     None),
    ("nvfp4-ssd", dict(dtype=torch.uint8, num_kv_heads=4, head_size=36), "ssd",
     "layerfirst", None),
]


@pytest.mark.parametrize("model,cache,layout,namespace", [c[1:] for c in CASES],
                         ids=[c[0] for c in CASES])
def test_mixed_put_get(tmp_path, model, cache, layout, namespace):
    mc, cc = _configs(model, cache, tmp_path)
    if cuda_count() < mc.tp_size:
        pytest.skip(f"needs {mc.tp_size} GPUs")
    with kv_session(mc, cc, layout) as (kvm, data):
        _mixed_workload(kvm, data, namespace)


def _with_indexer(mc, ratio):
    layers = list(range(mc.num_layers))
    mc.layer_groups = [
        LayerGroupSpec(num_layers=mc.num_layers, num_kv_heads=mc.num_kv_heads,
                       head_size=mc.head_size, layer_indices=layers, dtype=mc.dtype),
        LayerGroupSpec(num_layers=mc.num_layers, num_kv_heads=1, head_size=64,
                       layer_indices=layers, dtype=torch.uint8, compress_ratio=ratio)]
    return mc


def _eventfd_client(path, layers, fds, done, errors):
    """sglang's side of the per-layer eventfd handshake."""
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        for _ in range(240):
            try:
                sock.connect(path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(0.5)
        sock.sendall(struct.pack("iiii", 0, 1, layers, fds.num_counters))
        for c in range(fds.num_counters):
            raw = struct.pack(f"{layers}i", *(fds.of(c, 0, l) for l in range(layers)))
            sock.sendmsg([struct.pack("i", c)], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, raw)])
        sock.settimeout(60)
        assert sock.recv(1) == b"\x01"
        done.set()
    except Exception as e:  # reported by the test thread
        errors.append(e)
    finally:
        sock.close()


# DSv4 form: MLA-shaped KV (one combined buffer, one kv head) plus a uint8
# indexer group whose block may hold fewer, compressed tokens.
@pytest.mark.parametrize("tp,ratio,cache,layerwise", [
    (2, 4, "ssd", False), (1, 1, "ssd", True), (1, 4, "cpu", True)])
def test_indexer_group_roundtrip(monkeypatch, tmp_path, tp, ratio, cache, layerwise):
    """Layerwise GETs go out as one fused batch (DISK2H + per-layer H2D) and
    must post each layer's eventfd exactly once."""
    from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
    if cuda_count() < tp:
        pytest.skip(f"needs {tp} GPUs")
    mc, cc = _configs(dict(num_kv_heads=1, head_size=512, kv_dim=1, tp_size=tp), cache,
                      tmp_path)
    _with_indexer(mc, ratio)
    with contextlib.ExitStack() as stack:
        if layerwise:
            path = str(tmp_path / "layer_eventfd.sock")
            monkeypatch.setenv("FLEXKV_ENABLE_LAYERWISE_TRANSFER", "1")
            monkeypatch.setenv("FLEXKV_LAYERWISE_EVENTFD_SOCKET", path)
            monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "enable_layerwise_transfer", True)
            fds = stack.enter_context(Fds(3, 1, mc.num_layers))
            done, errors = threading.Event(), []
            threading.Thread(target=_eventfd_client, daemon=True,
                             args=(path, mc.num_layers, fds, done, errors)).start()
        kvm, data = stack.enter_context(kv_session(mc, cc))
        if layerwise:
            assert done.wait(60) and not errors, errors
        reqs = _requests(seed=1)[:6]
        _put_all(kvm, data, reqs)  # 96 blocks: with 64 CPU blocks the first ones are SSD-only
        hits = _get_batch(kvm, data, reqs[:3], layerwise=layerwise)
        assert hits == 3 * PER_REQ * TPB
        if layerwise:
            for layer in range(mc.num_layers):
                assert sum(fds.units(layer, c)[0] for c in range(3)) == 1, layer


# ---- batch lifecycle and reset share one manager ----

@pytest.fixture(scope="module")
def default_session():
    with kv_session(*_configs({}, "cpu")) as session:
        yield session


def test_batched_put_and_get_lifecycle(default_session):
    """as_batch=True (aa74e39): sub-tasks are popped at merge time, waiting on
    one is NOTFOUND, the batch returns a per-sub-task mask list, and nothing
    leaks -- for PUT as well as GET."""
    kvm, data = default_session
    engine = kvm.kv_task_engine
    reqs = _requests(seed=2)[:4]
    for match in (kvm.put_match, kvm.get_match):
        if match == kvm.put_match:
            for tokens, blocks in reqs:
                data.fill(tokens, blocks)
        subs = [match(token_ids=t, token_mask=None)[0] for t, _ in reqs]
        launched = kvm.launch(subs, [_slots(b) for _, b in reqs], as_batch=True)
        assert len(launched) == 1 and launched[0] not in subs
        (batch_id,) = launched
        assert all(s not in engine.tasks for s in subs)
        assert kvm.wait([subs[0]], timeout=2.0)[subs[0]].status == KVResponseStatus.NOTFOUND
        masks = _ok(kvm.wait([batch_id], completely=True))[batch_id].return_mask
        assert isinstance(masks, list) and len(masks) == len(reqs)
        assert batch_id not in engine.tasks and batch_id not in engine.graph_to_task.values()
        if match == kvm.put_match:
            for _, blocks in reqs:
                data.clear(blocks)
    for (tokens, blocks), mask in zip(reqs, masks):
        assert int(mask.sum()) == len(tokens)
        data.check(tokens, mask, blocks)
    # engine.tasks is an ExpiringDict: keys() also lists its own attributes.
    assert [k for k in engine.tasks.keys() if isinstance(k, int)] == []
    assert len(engine.graph_to_task) == 0


def test_reset_clears_cache(default_session):
    """reset() (abd5c9f, RL weight updates): idempotent on an empty cache, and
    after a PUT it drops the prefix tree and frees the whole CPU mempool."""
    kvm, data = default_session
    kvm.reset()
    kvm.reset()
    tokens, blocks = _requests(seed=3)[0]
    data.fill(tokens, blocks)
    put = kvm.put_async(token_ids=tokens, slot_mapping=_slots(blocks), token_mask=None)
    _ok(kvm.wait([put], completely=True))
    # A matched GET must be launched (or cancelled) first: reset refuses to
    # run under in-flight tasks.
    assert _get(kvm, data, tokens, blocks) == len(tokens)
    kvm.reset()
    assert kvm.get_match(token_ids=tokens, token_mask=None)[1].sum() == 0
    mempool = kvm.kv_task_engine.cache_engine.cpu_cache_engine.mempool
    assert mempool.num_free_blocks == mempool.num_total_blocks


@pytest.mark.xfail(strict=True, reason=(
    "kvtask.merge_to_batch_kvtask concatenates every sub-task's token_ids, but a "
    "GET that matched nothing is already COMPLETED with token_ids=None"))
def test_batched_get_with_a_missed_sub_task(default_session):
    kvm, data = default_session
    hit, miss = _requests(seed=5)[:2]
    _put_all(kvm, data, [hit])
    assert _get_batch(kvm, data, [hit, miss]) == len(hit[0])


def test_reset_in_server_client_mode(monkeypatch):
    """reset() goes over ZMQ as a ResetRequest instead of erroring out."""
    from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV
    monkeypatch.setenv("FLEXKV_SERVER_CLIENT_MODE", "1")
    monkeypatch.setattr(GLOBAL_CONFIG_FROM_ENV, "server_client_mode", True, raising=False)
    with kv_session(*_configs({}, "cpu")) as (kvm, data):
        assert kvm.server_client_mode
        tokens, blocks = _requests(seed=4)[0]
        data.fill(tokens, blocks)
        put = kvm.put_async(token_ids=tokens, slot_mapping=_slots(blocks), token_mask=None)
        _ok(kvm.wait([put], completely=True))
        kvm.reset()
        assert kvm.get_match(token_ids=tokens, token_mask=None)[1].sum() == 0
