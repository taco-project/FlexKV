"""CPU geometry checks; no GPU runtime or optional FlexKV dependencies needed."""
import importlib.util
from pathlib import Path
import sys

import pytest

_path = Path(__file__).parents[1] / 'flexkv/transfer/hsa_layerwise.py'
_spec = importlib.util.spec_from_file_location('hsa_plan_under_test', _path)
planner = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = planner
_spec.loader.exec_module(planner)
Region = planner.LayerRegion


def plan(src, dst, *, regions=None, size=4096, chunk=1024, threshold=8):
    return planner.plan_rectangles(src, dst, regions or [Region(0, 0, 100000, 4096,
        64, 64, 256, 128)], 10000, size, chunk, threshold)


def test_split_registration_boundaries_and_exact_byte_coverage():
    rects, segments = plan(list(range(1, 12)), list(range(2, 13)))
    assert segments == 1
    assert [r[5] for r in rects] == [3, 4, 4]
    copied = []
    for r in rects:
        begin = r[1] - 10000
        assert begin // 1024 == (begin + (r[5] - 1) * r[3] + r[4] - 1) // 1024
        copied.extend((r[1] + i * r[3], r[0] + i * r[2], r[4]) for i in range(r[5]))
    assert copied == [(10000 + 128 + s * 256, 100000 + d * 64, 64)
                      for s, d in zip(range(1, 12), range(2, 13))]


def test_pool_and_offsets_over_two_gib():
    offset = (1 << 31) + 128
    regions = [Region(0, 0, 100000, 4096, 64, 64, 256, offset)]
    rects, _ = plan([0, 1], [0, 1], regions=regions, size=1 << 33, chunk=1 << 30)
    assert rects[0][1] == 10000 + offset
    assert rects[0][5] == 2


@pytest.mark.parametrize('src,dst', [([-1], [0]), ([0], [-1]), ([0], [0, 1]),
                                    ([0, 1], [1, 1]), ([16], [0]), ([0], [64])])
def test_invalid_ids_raise_before_fallback(src, dst):
    with pytest.raises(ValueError):
        plan(src, dst)


def test_fragmented_plan_uses_fallback_without_truncating_ids():
    with pytest.raises(planner.UnsupportedLayout, match='fragmentation_threshold'):
        plan([0, 2, 4], [0, 1, 2], threshold=2)


def test_large_contiguous_request_segments_fit_independent_hsa_budget():
    # Thirteen long request runs are not scattered individual blocks. Raising
    # the HSA budget preserves exactly the source/destination byte mapping.
    src = [i for request in range(13) for i in range(request * 32, request * 32 + 16)]
    dst = list(range(len(src)))
    regions = [Region(0, 0, 100000, 1 << 20, 64, 64, 256, 0)]
    with pytest.raises(planner.UnsupportedLayout, match='fragmentation_threshold'):
        plan(src, dst, regions=regions, size=1 << 20, chunk=1 << 20, threshold=8)
    rects, segments = plan(src, dst, regions=regions, size=1 << 20, chunk=1 << 20, threshold=64)
    assert segments == 13
    assert sum(r[4] * r[5] for r in rects) == len(src) * 64
    assert [(r[1] + j * r[3], r[0] + j * r[2]) for r in rects for j in range(r[5])] == [
        (10000 + s * 256, 100000 + d * 64) for s, d in zip(src, dst)]


def test_registration_boundary_inside_one_row_falls_back():
    with pytest.raises(planner.UnsupportedLayout, match='registration_boundary'):
        plan([0], [0], regions=[Region(0, 0, 100000, 4096, 64, 64, 256, 1000)])


def test_joint_discontinuities_and_multi_group_bytes():
    regions = [Region(0, 0, 100000, 4096, 64, 64, 256, 0),
               Region(2, 1, 200000, 4096, 32, 32, 256, 64)]
    rects, segments = plan([0, 1, 4], [1, 3, 4], regions=regions)
    assert segments == 3
    assert sum(r[4] * r[5] for r in rects) == 3 * (64 + 32)
    assert set((r[6], r[7]) for r in rects) == {(0, 0), (1, 2)}


def test_pointer_overflow_is_rejected():
    with pytest.raises(ValueError, match='overflow'):
        plan([0], [0], regions=[Region(0, 0, (1 << 64) - 1, 4096, 64, 64, 256, 0)])


def test_unsupported_first_region_cannot_hide_later_out_of_bounds():
    with pytest.raises(ValueError, match='allocation'):
        plan([1], [1], regions=[Region(0, 0, 100000, 4096, 64, 128, 256, 0),
                                Region(1, 0, 200000, 64, 64, 64, 256, 0)])
