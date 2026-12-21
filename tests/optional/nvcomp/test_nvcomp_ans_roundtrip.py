"""ANS compress D2H + decompress H2D is bit-exact. Needs FlexKV built with nvCOMP."""
import pytest
import torch

from _support.env import requires_cuda

ext = pytest.importorskip("flexkv.c_ext", reason="needs flexkv.c_ext (build FlexKV)")
if not hasattr(ext, "ANSTransferContext"):
    pytest.skip("flexkv.c_ext built without nvCOMP", allow_module_level=True)

from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType as L  # noqa: E402
from flexkv.transfer.compression.ans import ans_utils  # noqa: E402


@requires_cuda()
@pytest.mark.parametrize("cpu_type,kv_dim,heads,head_dim,tpb",
                         [("BLOCKFIRST", 2, 8, 128, 8), ("LAYERFIRST", 1, 1, 576, 16)],
                         ids=["mha-blockfirst", "mla-layerfirst"])
def test_ans_roundtrip_is_bit_exact(cpu_type, kv_dim, heads, head_dim, tpb, layers=4, blocks=3):
    gpu = torch.randn((layers, kv_dim, blocks, tpb, heads, head_dim), dtype=torch.bfloat16,
                      device="cuda")
    original = gpu.clone()
    ptrs = torch.tensor([gpu[i].data_ptr() for i in range(layers)], dtype=torch.int64).pin_memory()
    kw = dict(num_layer=layers, num_block=blocks, tokens_per_block=tpb, num_head=heads,
              head_size=head_dim, kv_dim=kv_dim, num_kv_heads=heads)
    g, c = KVCacheLayout(type=L.LAYERFIRST, **kw), KVCacheLayout(type=L[cpu_type], **kw)
    cpu = torch.zeros(tuple(c.kv_shape), dtype=gpu.dtype).pin_memory()
    chunk = g.get_chunk_size() * 2
    ids = torch.arange(blocks, dtype=torch.int64).pin_memory()
    sizes = torch.zeros((blocks, layers, kv_dim), dtype=torch.uint32).pin_memory()
    dt = ans_utils.data_type(gpu.dtype)
    ctx = ext.ANSTransferContext(ans_utils.get_nvcomp_batch_size(chunk, data_type=dt)[0], chunk, dt)
    args = (ids, ptrs, *(2 * x for x in (g.get_kv_stride(), g.get_block_stride(),
                                         g.get_layer_stride())),
            ids, cpu, *(2 * x for x in (c.get_kv_stride(), c.get_layer_stride(),
                                        c.get_block_stride())),
            chunk, 0, layers, kv_dim, 0, sizes.data_ptr(), sizes.stride(0), sizes.stride(1))
    try:
        comp = ext.transfer_kv_blocks_ans_comp(ctx, *args)
        torch.cuda.synchronize()
        assert (sizes > 0).all() and comp == int(sizes.to(torch.int64).sum())
        gpu.zero_()
        assert ext.transfer_kv_blocks_ans_decomp(ctx, *args) == comp
        torch.cuda.synchronize()
    finally:
        ctx.destroy()
    assert torch.equal(gpu, original)
