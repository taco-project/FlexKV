from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
import torch
from flexkv.integration.sglang.batch_restore import snapshot_mappings as snapshot_members


@pytest.mark.parametrize("sizes", [[1], [4, 7, 2], [97280] * 8])
@pytest.mark.parametrize("swa", [False, True])
def test_snapshots_preserve_all_full_indices_and_exact_swa_tail(sizes, swa):
    from flexkv.integration.sglang.connector import FlexKVConnector

    c = SimpleNamespace(
        _to_cpu_int64=MagicMock(side_effect=FlexKVConnector._to_cpu_int64),
        _mapped_swa_tail=FlexKVConnector._mapped_swa_tail,
    )
    members = []
    expected = []
    for n in sizes:
        full = torch.arange(n) + 100
        raw = torch.cat([torch.zeros(max(0, n - 2), dtype=torch.long), torch.arange(1, min(n, 2) + 1)]) if swa else None
        members.append(SimpleNamespace(slot_mapping=full, swa_slot_mapping=raw))
        expected.append((full.clone(), None if raw is None else FlexKVConnector._mapped_swa_tail(raw)))
    snapshot_members(c, members)
    assert c._to_cpu_int64.call_count == (2 if swa else 1)
    for member, (full, tail) in zip(members, expected, strict=True):
        assert torch.equal(member.slot_mapping, full)
        assert member.slot_mapping.device.type == "cpu"
        assert (member.swa_slot_mapping is None and tail is None) or torch.equal(member.swa_slot_mapping, tail)
    # Views must keep the snapshot alive after the function returns.
    assert torch.equal(members[0].slot_mapping, expected[0][0])


def test_invalid_shapes_leave_original_records_intact():
    c = SimpleNamespace(_to_cpu_int64=MagicMock())
    a = SimpleNamespace(slot_mapping=torch.ones(2), swa_slot_mapping=None)
    b = SimpleNamespace(slot_mapping=torch.ones(2, 2), swa_slot_mapping=None)
    old = a.slot_mapping
    with pytest.raises(RuntimeError):
        snapshot_members(c, [a, b])
    assert a.slot_mapping is old
    c._to_cpu_int64.assert_not_called()
