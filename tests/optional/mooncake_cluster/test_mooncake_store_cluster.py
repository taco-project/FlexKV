"""Live mooncake-store: blocks published under the worker's keys are matched as a
prefix and read back byte-exact. Enable: FLEXKV_MOONCAKE_STORE_CONFIG_PATH=<json>."""
import os

import numpy as np
import pytest

pytest.importorskip("mooncake.store", reason="mooncake-store SDK not installed")
if not os.environ.get("FLEXKV_MOONCAKE_STORE_CONFIG_PATH"):
    pytest.skip("set FLEXKV_MOONCAKE_STORE_CONFIG_PATH to a mooncake-store client config",
                allow_module_level=True)
import torch  # noqa: E402

from flexkv.common.block import SequenceMeta  # noqa: E402
from flexkv.common.config import CacheConfig  # noqa: E402
from flexkv.external.mooncake_store_keys import PoolKind, build_key  # noqa: E402
from flexkv.external.mooncake_store_utils import (MooncakeStoreCacheEngine,  # noqa: E402
                                                  MooncakeStoreClient, MooncakeStoreConfig)

TPB, BLOCKS, BLOCK_BYTES = 16, 4, 16 * 2 * 64 * 2


def test_published_prefix_is_matched_and_read_back():
    cfg = CacheConfig(tokens_per_block=TPB, enable_cpu=True, enable_remote=True,
                      use_mooncake_store_backend=True, num_cpu_blocks=64, num_remote_blocks=128,
                      mooncake_store_config_path=os.environ["FLEXKV_MOONCAKE_STORE_CONFIG_PATH"])
    client = MooncakeStoreClient(MooncakeStoreConfig.from_file(cfg), query_only=False)
    buf = torch.zeros(BLOCKS * BLOCK_BYTES, dtype=torch.uint8)
    client.register_buffer(buf)
    try:
        ptrs = [buf.data_ptr() + i * BLOCK_BYTES for i in range(BLOCKS)]
        tokens = np.random.default_rng().integers(0, 1 << 30, BLOCKS * TPB, dtype=np.int64)
        seq = SequenceMeta(token_ids=tokens, tokens_per_block=TPB)
        keys = [build_key(h, PoolKind.KV) for h in seq.block_hashes]
        buf.view(BLOCKS, -1)[:] = torch.arange(100, 100 + BLOCKS, dtype=torch.uint8)[:, None]
        put = (0, 1, 3)                  # the prefix ends at the hole
        assert all(client.batch_put([keys[i] for i in put], [ptrs[i] for i in put],
                                    [BLOCK_BYTES] * 3))
        assert MooncakeStoreCacheEngine(cfg).match(seq).num_matched_blocks == 2
        buf.zero_()
        assert all(client.batch_get(keys[:2], ptrs[:2], [BLOCK_BYTES] * 2))
        assert buf.view(BLOCKS, -1).eq(torch.tensor([[100], [101], [0], [0]]).byte()).all()
    finally:
        client.unregister_buffer(buf)
