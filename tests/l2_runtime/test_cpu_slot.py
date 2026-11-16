from pathlib import Path
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("SGLang allocator receipt roundtrip requires a GPU", allow_module_level=True)

from types import SimpleNamespace as NS
import pytest
import torch
from flexkv.integration.sglang.l2_runtime import cpu_slots as probe

probe.install_allocators()


@pytest.fixture(autouse=True)
def enable(tmp_path):
    probe.FLAG = tmp_path / "on"
    probe.FLAG.touch()


def make(size=97280 + 4096):
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator as Paged
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator as SWA

    a = SWA.__new__(SWA)
    a.page_size = 256
    a.device = "cuda"
    a._swa_req_ring = False
    a._size_full = a._size_swa = size
    a.free_group = None
    a.swa_free_group = []
    a.swa_page_ids_group = []
    a.full_attn_allocator = Paged(size, 256, torch.float16, "cuda", None, True)
    a.swa_attn_allocator = Paged(size, 256, torch.float16, "cuda", None, True)
    a.full_to_swa_index_mapping = torch.zeros(size + 257, dtype=torch.int64, device="cuda")
    a.full_to_swa_index_mapping[-1] = -1
    mapping = a.full_to_swa_index_mapping
    a._kvcache = NS(
        full_to_swa_index_mapping=mapping, translate_loc_from_full_to_swa=lambda indices, table=mapping: table[indices]
    )
    return a


@pytest.mark.parametrize("prefix", [0, 256, 768])
@pytest.mark.parametrize("length", [256, 512, 97280])
def test_receipts_equal_actual_gpu_full_and_swa_after_other_allocations(prefix, length):
    a = make()
    if prefix:
        a.full_attn_allocator.alloc(prefix)
        a.swa_attn_allocator.alloc(512)
    slots = a.alloc_aligned_swa_tail(length, 256)
    (owner, version, full, swa) = slots._l2_cpu_slot_receipt
    assert owner() is slots and slots._version == version
    assert torch.equal(full, slots.cpu())
    assert torch.equal(swa, a.translate_loc_from_full_to_swa(slots).cpu()[-256:])
    a.free(slots)
    assert a.full_attn_allocator.available_size() == a._size_full - prefix
    assert a.swa_attn_allocator.available_size() == a._size_swa - (512 if prefix else 0)


def test_merged_free_pages_fall_back_then_clear_restores_receipts():
    a = make(512)
    first = a.alloc_aligned_swa_tail(512, 256)
    a.free(first)
    a.full_attn_allocator.merge_and_sort_free()
    a.swa_attn_allocator.merge_and_sort_free()
    second = a.alloc_aligned_swa_tail(512, 256)
    assert not hasattr(second, "_l2_cpu_slot_receipt")
    a.free(second)
    a.full_attn_allocator.clear()
    a.swa_attn_allocator.clear()
    third = a.alloc_aligned_swa_tail(512, 256)
    assert torch.equal(third.cpu(), third._l2_cpu_slot_receipt[2])


@pytest.mark.parametrize("change", ["inplace", "clone", "reorder"])
def test_modified_or_replaced_storage_is_rejected(change):
    a = make(512)
    p = a.full_attn_allocator
    if change == "inplace":
        p.free_pages.add_(0)
    elif change == "clone":
        p.free_pages = p.free_pages.clone()
    else:
        p.free_pages = p.free_pages.flip(0)
    assert probe.page_start(p, 2) is None
    result = a.alloc_aligned_swa_tail(512, 256)
    assert not hasattr(result, "_l2_cpu_slot_receipt")


def test_disabled_receipt_has_no_effect():
    probe.FLAG.unlink()
    a = make(512)
    result = a.alloc_aligned_swa_tail(512, 256)
    assert not hasattr(result, "_l2_cpu_slot_receipt")


def test_zero_tail_and_insufficient_capacity():
    a = make(512)
    result = a.alloc_aligned_swa_tail(512, 0)
    assert torch.equal(result.cpu(), result._l2_cpu_slot_receipt[2])
    assert result._l2_cpu_slot_receipt[3].count_nonzero() == 0
    assert a.alloc_aligned_swa_tail(256, 0) is None


def test_inference_tensors_without_mutation_clock_fall_back():
    with torch.inference_mode():
        a = make(512)
        result = a.alloc_aligned_swa_tail(512, 256)
        assert not hasattr(result, "_l2_cpu_slot_receipt")


def test_connector_uses_cpu_receipts_without_gpu_mapping_readback():
    import flexkv.integration.sglang.connector as module
    import flexkv.integration.sglang.batch_restore as batch

    probe.install_connector(module)
    a = make(4096)
    slots = a.alloc_aligned_swa_tail(512, 256)
    value = module.FlexKVConnector.__new__(module.FlexKVConnector)
    value.enable_layerwise = True
    value.layer_done_counter = object()
    value._batch_mapping_snapshots = True
    value._layerwise_batch_launch_error = None
    value._sync_ctx = NS(should_send_slot_mapping_to_remote=False)
    value._prepared_layerwise_loads = {}
    value._pending_lookups = {"test": 5}
    value._pop_context = lambda *args: None
    value._swa_kv_pool = object()
    value._kvcache = NS(translate_loc_from_full_to_swa=lambda *args: pytest.fail("GPU translation must not run"))
    assert value.start_load_kv_layerwise("test", slots, defer_launch=True) == (512, -1)
    member = value._prepared_layerwise_loads["test"]
    assert member.slot_mapping.device.type == member.swa_slot_mapping.device.type == "cpu"
    from unittest.mock import MagicMock

    value._to_cpu_int64 = MagicMock(side_effect=module.FlexKVConnector._to_cpu_int64)
    batch.snapshot_mappings(value, [member])
    value._to_cpu_int64.assert_not_called()
    assert torch.equal(member.slot_mapping, slots.cpu())
    assert torch.equal(member.swa_slot_mapping, a.translate_loc_from_full_to_swa(slots).cpu()[-256:])
    other = a.alloc_aligned_swa_tail(512, 256)
    gpu_member = module._PreparedLayerwiseLoad(6, -1, other, a.translate_loc_from_full_to_swa(other), None, 0)
    batch.snapshot_mappings(value, [member, gpu_member])
    assert torch.equal(gpu_member.slot_mapping, other.cpu())
    assert torch.equal(gpu_member.swa_slot_mapping, a.translate_loc_from_full_to_swa(other).cpu()[-256:])
    slots.add_(0)
    value._kvcache.translate_loc_from_full_to_swa = a.translate_loc_from_full_to_swa
    batch.snapshot_mappings(value, [member])
    assert torch.equal(member.slot_mapping, slots.cpu())
    assert torch.equal(member.swa_slot_mapping, a.translate_loc_from_full_to_swa(slots).cpu()[-256:])
