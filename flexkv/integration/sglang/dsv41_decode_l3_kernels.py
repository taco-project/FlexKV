"""Bytewise page gathers and FULL scatters."""

import triton
import triton.language as tl


@triton.jit
def _gather_rows(
    rows,
    parts,
    capacities,
    tile_map,
    destination,
    page_valid,
    min_capacity,
    stride: tl.constexpr,
    TILE: tl.constexpr,
    HAS_VALID: tl.constexpr,
    COLUMNS: tl.constexpr = 0,
):
    flat_tile = tl.program_id(0)
    page = tl.program_id(1).to(tl.int64)
    tile = tile_map + (6 if COLUMNS else 4) * flat_tile
    part = tl.load(tile)
    tile_offset = tl.load(tile + 1)
    width = tl.load(tile + 2)
    dst_offset = tl.load(tile + 3)

    base = tl.load(parts + part).to(tl.pointer_type(tl.uint8))
    if COLUMNS:
        column = tl.load(tile + 4)
        src_stride = tl.load(tile + 5)
        row = tl.load(rows + page * COLUMNS + column).to(tl.int64)
        capacity = tl.load(capacities + column)
    else:
        src_stride = width
        row = tl.load(rows + page).to(tl.int64)
        capacity = tl.load(capacities + part)
    offset = tl.arange(0, TILE) + tile_offset
    in_bounds = offset < width
    valid = (row > 0) & (row < capacity)
    chunk = tl.load(base + row * src_stride + offset, mask=valid & in_bounds, other=0)
    dest = destination + page * stride + dst_offset
    tl.store(dest + offset, chunk, mask=in_bounds)
    if HAS_VALID and flat_tile == 0:
        if COLUMNS:
            # Only the host-validated short-window suffix can contain zero.
            row_ok = tl.load(rows + page * COLUMNS) > 0
            for i in tl.static_range(COLUMNS):
                index = tl.load(rows + page * COLUMNS + i)
                row_ok = row_ok & (index >= 0) & (index < tl.load(capacities + i))
        else:
            row_ok = (row > 0) & (row < min_capacity)
        tl.store(page_valid + page, row_ok.to(tl.uint8))


@triton.jit
def _scatter_rows(rows, parts, capacities, tile_map, source, stride: tl.constexpr, TILE: tl.constexpr):
    tile = tl.program_id(0)
    page = tl.program_id(1).to(tl.int64)
    part = tl.load(tile_map + 4 * tile)
    offset = tl.load(tile_map + 4 * tile + 1) + tl.arange(0, TILE)
    width = tl.load(tile_map + 4 * tile + 2)
    obj_offset = tl.load(tile_map + 4 * tile + 3)
    row = tl.load(rows + page).to(tl.int64)
    base = tl.load(parts + part).to(tl.pointer_type(tl.uint8))
    data = tl.load(source + page * stride + obj_offset + offset, mask=offset < width, other=0)
    tl.store(base + row * width + offset, data, mask=(row > 0) & (row < tl.load(capacities + part)) & (offset < width))
