"""Mooncake backend: memory-region splitting of large HugePage pools (#275, #280)
and per-block results that always complete, never raise (#254)."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("flexkv.c_ext")

from flexkv.common.transfer import TransferType
from flexkv.external.mooncake_store_keys import PoolKind
from flexkv.transfer.backends import (
    MooncakeStoreBackend,
    _register_mooncake_regions,
    _split_mooncake_registration_regions,
    _unregister_mooncake_regions,
)
from flexkv.transfer.workers import CPURemoteTransferWorker
from flexkv.transfer.workers.runtime import TransferWorkerBase

HUGEPAGE, ALIGN, BASE = 2 << 20, 32 << 20, 0x80000000
BIG_BLOCK = 25_638_912


def _split(logical, mapped, block, max_mr, **kw):
    return _split_mooncake_registration_regions(
        base_ptr=BASE, logical_size=logical, mapped_size=mapped, block_size=block,
        max_mr_size=max_mr, size_alignment=ALIGN, pointer_alignment=HUGEPAGE, **kw)


def test_large_glm_pool_splits_into_two_aligned_regions():
    block, logical, mapped = 6_409_728, 847_564_743_168, 847_584_952_320
    regions = _split(logical, mapped, block, 512 << 30)
    assert regions == [(BASE, 420_067_934_208),
                       (BASE + 420_067_934_208, 427_517_018_112)]
    assert sum(size for _, size in regions) == mapped
    assert all(p % HUGEPAGE == 0 and s % ALIGN == 0 for p, s in regions)
    assert regions[0][1] % block == 0


@pytest.mark.parametrize("mapped_gib,expected_regions", [(8, 5), (700, 354)])
def test_block_boundary_policy_keeps_every_block_inside_one_mr(mapped_gib, expected_regions):
    mapped = mapped_gib << 30
    logical = (mapped // BIG_BLOCK) * BIG_BLOCK
    with pytest.raises(ValueError, match="cannot hold one aligned KV region"):
        _split(logical, mapped, BIG_BLOCK, 2 << 30)
    regions = _split(logical, mapped, BIG_BLOCK, 2 << 30, mr_split_policy="block_boundary")
    assert len(regions) == expected_regions
    assert sum(size for _, size in regions) == mapped
    assert all(size <= 2 << 30 for _, size in regions)
    assert all(size % BIG_BLOCK == 0 for _, size in regions[:-1])
    assert all((ptr - BASE) % BIG_BLOCK == 0 for ptr, _ in regions)
    with pytest.raises(ValueError, match="mr_split_policy"):
        _split(logical, mapped, BIG_BLOCK, 2 << 30, mr_split_policy="registration_aligned")


def test_partial_registration_rolls_back_and_unregister_is_reversed():
    regions = [(BASE, ALIGN), (BASE + ALIGN, ALIGN)]
    client = Mock()
    client.register_buffer.side_effect = [None, RuntimeError("injected")]
    with pytest.raises(RuntimeError, match="injected"):
        _register_mooncake_regions(client, regions)
    assert [c.args for c in client.register_buffer.call_args_list] == regions
    assert [c.args for c in client.unregister_buffer.call_args_list] == [(BASE,)]
    client.reset_mock()
    _unregister_mooncake_regions(client, regions)
    assert [c.args for c in client.unregister_buffer.call_args_list] == [(BASE + ALIGN,), (BASE,)]


def _run(results=None, error=None, keys_error=None, log_error=None):
    backend = object.__new__(MooncakeStoreBackend)
    backend.pool_kind = PoolKind.KV
    backend._keys_and_ptrs = Mock(side_effect=keys_error, return_value=(
        [100, 200, 300], [16, 16, 16], ["k0", "k1", "k2"]))
    backend.mooncake_client = Mock(**{"batch_get.side_effect": error,
                                      "batch_get.return_value": results})
    worker = object.__new__(CPURemoteTransferWorker)
    worker.worker_id = 0
    worker._backend = backend
    worker._log_transfer_performance = Mock(side_effect=log_error)
    ids = np.arange(3, dtype=np.int64)
    op = SimpleNamespace(transfer_op_id=17, transfer_graph_id=0,
                         transfer_type=TransferType.REMOTE2H, src_slot_id=-1, dst_slot_id=-1,
                         valid_block_num=3, src_block_ids=ids, dst_block_ids=ids)
    result = TransferWorkerBase._run_backend(worker, op)
    assert result.transfer_op_id == 17
    return result.block_results


def test_partial_result_keeps_non_contiguous_misses():
    assert _run([True, False, True]) == (True, False, True)


@pytest.mark.parametrize("kwargs", [
    dict(error=RuntimeError("get")), dict(keys_error=RuntimeError("keys")),
    dict(results=None), dict(results=[True, False]),
    dict(results=[True] * 3, log_error=RuntimeError("log")),
], ids=["sdk", "keys", "none", "short", "perf-log"])
def test_any_failure_completes_with_all_false(kwargs):
    assert _run(**kwargs) == (False, False, False)
