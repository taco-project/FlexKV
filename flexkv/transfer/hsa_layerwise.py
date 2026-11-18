"""Opt-in ROCm layerwise L2 backend with explicit, synchronous ownership.

The worker retains host registrations, IPC tensors and block leases until run
returns. HSA publishes each layer on CPU acquire completion; later layers may
still be in flight. Unsupported layouts fall back before ANY submission.
"""
from dataclasses import dataclass
import os
import time


class UnsupportedLayout(Exception):
    """A valid transfer which must use the ordinary HIP backend."""


@dataclass(frozen=True)
class LayerRegion:
    layer: int
    rank: int
    dst: int
    dst_bytes: int
    width: int
    dst_pitch: int
    src_pitch: int
    src_offset: int


def plan_rectangles(src, dst, regions, host_base, host_bytes, chunk_bytes,
                    segment_threshold):
    """Pure integer geometry; validate the entire plan before handing it to HSA.

    Invalid IDs raise rather than falling through to an unchecked native path.
    Registration boundaries are relative to the original allocation, including
    group/layer offsets. Python integers keep >2-GiB pools from truncating.
    """
    if len(src) != len(dst) or any(i < 0 for i in (*src, *dst)):
        raise ValueError('HSA block IDs must be nonnegative and have equal length')
    if len(set(dst)) != len(dst):
        raise ValueError('HSA destination block IDs must be unique')
    if not src:
        raise UnsupportedLayout('empty_operation')
    max_src, max_dst = max(src), max(dst)
    segments = []
    first = 0
    for i in range(1, len(src)):
        if src[i] != src[i - 1] + 1 or dst[i] != dst[i - 1] + 1:
            segments.append((first, i - first))
            first = i
    segments.append((first, len(src) - first))
    if host_base <= 0 or host_bytes <= 0 or chunk_bytes <= 0:
        raise ValueError('HSA requires a registered host allocation')
    # Validate every region before an unsupported one can select fallback.
    for r in regions:
        if min(r.width, r.dst_pitch, r.src_pitch, r.dst) <= 0 or r.src_offset < 0:
            raise ValueError('invalid HSA region geometry')
        if ((max_dst * r.dst_pitch + r.width) > r.dst_bytes
                or r.src_offset + max_src * r.src_pitch + r.width > host_bytes):
            raise ValueError('HSA block ID exceeds its host or GPU allocation')
        if (r.dst + max_dst * r.dst_pitch + r.width > 0xffffffffffffffff
                or host_base + host_bytes > 0xffffffffffffffff):
            raise ValueError('HSA rectangle address overflow')
    if len(segments) > segment_threshold:
        raise UnsupportedLayout('fragmentation_threshold')
    rectangles = []
    for r in regions:
        if (r.width <= 0 or r.width != r.dst_pitch or r.width > r.src_pitch
                or r.width > 0xffffffff or r.src_offset < 0):
            raise UnsupportedLayout('strided_or_unsupported_region')
        for first, count in segments:
            done = 0
            while done < count:
                i = first + done
                offset = r.src_offset + src[i] * r.src_pitch
                available = min(chunk_bytes - offset % chunk_bytes, host_bytes - offset)
                if available < r.width:
                    raise UnsupportedLayout('row_crosses_registration_boundary')
                height = min(count - done, (available - r.width) // r.src_pitch + 1,
                             0xffffffff)
                rect = (r.dst + dst[i] * r.dst_pitch, host_base + offset,
                        r.dst_pitch, r.src_pitch, r.width, height, r.rank, r.layer)
                if (any(v < 0 or v > 0xffffffffffffffff for v in rect)
                        or rect[0] + (height - 1) * rect[2] + rect[4] > 0xffffffffffffffff
                        or rect[1] + (height - 1) * rect[3] + rect[4] > 0xffffffffffffffff):
                    raise ValueError('HSA rectangle address overflow')
                rectangles.append(rect)
                done += height
    if not rectangles:
        raise UnsupportedLayout('no_owned_layers')
    return rectangles, len(segments)


class HsaLayerwiseBackend:
    def __init__(self, cpu_blocks, tables, eventfds, ranks, layers, *,
                 segment_threshold, timeout_ms, kv_shared_across_ranks_mode="layer_sharded",
                 swa_pool=None):
        import torch
        from flexkv import c_ext
        from flexkv.transfer.host_buffer import registered_host_chunk_bytes

        if not torch.version.hip or not hasattr(c_ext, 'LayerwiseHsaTransfer'):
            raise UnsupportedLayout('not_a_rocm_build')
        if timeout_ms <= 0:
            raise ValueError('FLEXKV_ROCM_HSA_TIMEOUT_MS must be positive')
        if segment_threshold <= 0:
            raise ValueError('FLEXKV_ROCM_HSA_SEGMENT_THRESHOLD must be positive')
        if kv_shared_across_ranks_mode not in ('layer_sharded', 'sharded'):
            raise UnsupportedLayout('requires_layer_or_cp_sharded_layout')
        self.kv_shared_across_ranks_mode = kv_shared_across_ranks_mode
        self.cpu_blocks = cpu_blocks
        # Strong references are essential: these tensors own CUDA IPC mappings.
        self.gpu_tensors = tables['gpu_blocks_per_group_tensors']
        self.ranks, self.layers = ranks, layers
        self.timeout_ms, self.segment_threshold = timeout_ms, segment_threshold
        self.host_base = cpu_blocks.data_ptr()
        self.host_bytes = cpu_blocks.numel() * cpu_blocks.element_size()
        chunk = registered_host_chunk_bytes(self.host_base)
        if chunk is None:
            raise UnsupportedLayout('unregistered_host_pool')
        self.chunk_bytes = chunk or self.host_bytes
        if eventfds.numel():
            if eventfds.numel() % (ranks * layers):
                raise ValueError('invalid HSA layer eventfd dimensions')
            self.eventfds = eventfds.reshape(-1, ranks * layers).tolist()
        else:
            self.eventfds = [[-1] * (ranks * layers)]
        devices = [None] * ranks
        self.regions = self._build_regions(tables, devices)
        self.swa_pool = swa_pool
        self.swa_regions = []
        if swa_pool is not None:
            swa_cpu, swa_tables = swa_pool
            self.swa_gpu_tensors = swa_tables['gpu_blocks_per_group_tensors']
            self.swa_host_base = swa_cpu.data_ptr()
            self.swa_host_bytes = swa_cpu.numel() * swa_cpu.element_size()
            swa_chunk = registered_host_chunk_bytes(self.swa_host_base)
            if swa_chunk is None:
                raise UnsupportedLayout('unregistered_swa_host_pool')
            self.swa_chunk_bytes = swa_chunk or self.swa_host_bytes
            self.swa_regions = self._build_regions(swa_tables, devices)
        # Ranks without an owned layer are valid; use their empty CUDA tensor's
        # device, never assume logical rank equals physical GPU ordinal.
        for rank in range(ranks):
            if devices[rank] is None:
                devices[rank] = next((t.device.index for group in self.gpu_tensors
                    for t in group[rank] if t.is_cuda), None)
            if devices[rank] is None:
                raise UnsupportedLayout('rank_has_no_gpu_device')
        self.native = c_ext.LayerwiseHsaTransfer(devices)
        self.last_result = None
        self.operation_sequence = 0

    def _build_regions(self, tables, devices):
        regions = []
        ranks = self.ranks
        sharded = self.kv_shared_across_ranks_mode == 'sharded'
        if len(tables['layer_members']) != self.layers:
            raise UnsupportedLayout('inconsistent_original_layer_count')
        for layer, members in enumerate(tables['layer_members']):
            for gi, li in members:
                tensors = tables['gpu_blocks_per_group_tensors'][gi]
                if len(tensors) != ranks or any(len(row) != tables['group_num_layers'][gi] for row in tensors):
                    raise UnsupportedLayout('requires_one_tensor_per_local_layer')
                owners = [d for d in range(ranks) if tensors[d][li].numel()]
                if not owners or (not sharded and len(owners) != 1):
                    raise UnsupportedLayout('requires_one_owner_per_layer')
                for rank in owners:
                    tensor = tensors[rank][li]
                    if not tensor.is_cuda or not tensor.is_contiguous():
                        raise UnsupportedLayout('requires_contiguous_gpu_tensor')
                    if devices[rank] not in (None, tensor.device.index):
                        raise ValueError('multiple GPU devices assigned to one HSA rank')
                    devices[rank] = tensor.device.index
                    # Match the single-head CE path: `sharded` shares one
                    # canonical CPU KV view across CP ranks. It is not a
                    # per-TP-head partition, so the CPU rank offset is zero.
                    regions.append(LayerRegion(
                        layer, rank, tensor.data_ptr(), tensor.numel() * tensor.element_size(),
                        tables['group_gpu_chunk_sizes'][gi * ranks + rank],
                        tables['group_gpu_block_strides'][gi * ranks + rank],
                        tables['group_cpu_block_strides'][gi],
                        tables['group_cpu_offset_bytes'][gi]
                        + li * tables['group_h2d_cpu_layer_strides'][gi]))
        return regions

    def transfer(self, src, dst, counter_id, *, swa_src=None, swa_dst=None):
        import torch
        from flexkv.common.debug import flexkv_logger

        mappings = [(src, dst)]
        if swa_src is not None or swa_dst is not None:
            if swa_src is None or swa_dst is None or self.swa_pool is None:
                raise ValueError('HSA SWA mappings require a registered sidecar pool')
            mappings.append((swa_src, swa_dst))
        for source, destination in mappings:
            if (source.dtype != torch.int64 or destination.dtype != torch.int64
                    or source.device.type != 'cpu' or destination.device.type != 'cpu'
                    or source.ndim != 1 or destination.ndim != 1):
                raise ValueError('HSA block IDs must be one-dimensional CPU int64 tensors')
        if not 0 <= counter_id < len(self.eventfds):
            raise ValueError('HSA counter_id out of range')
        started_ns = time.monotonic_ns()
        try:
            rectangles, segments = [], 0
            if src.numel() or dst.numel():
                rectangles, segments = plan_rectangles(src.tolist(), dst.tolist(), self.regions,
                    self.host_base, self.host_bytes, self.chunk_bytes, self.segment_threshold)
            if swa_src is not None and (swa_src.numel() or swa_dst.numel()):
                sidecars, swa_segments = plan_rectangles(swa_src.tolist(), swa_dst.tolist(), self.swa_regions,
                    self.swa_host_base, self.swa_host_bytes, self.swa_chunk_bytes, self.segment_threshold)
                rectangles.extend(sidecars)
                segments += swa_segments
            if not rectangles:
                raise UnsupportedLayout('empty_operation')
            # Main KV and SWA are planned independently. Publish a layer only
            # after both have arrived, and submit its copies before later
            # layers so a late main-KV source cannot hold up early SWA fences.
            rectangles.sort(key=lambda rectangle: rectangle[7])
        except UnsupportedLayout as e:
            self.last_result = dict(backend='hip_layerwise', reason=str(e),
                segment_threshold=self.segment_threshold,
                planning_ms=(time.monotonic_ns() - started_ns) / 1e6)
            flexkv_logger.info(f'[XFER] backend=hip_layerwise fallback={e}')
            return False
        planned_ns = time.monotonic_ns()
        try:
            ready = self.native.run(rectangles, self.eventfds[counter_id], self.layers,
                                    self.timeout_ms)
        except Exception:
            self.last_result = {'backend': 'hsa_layerwise', 'status': 'failed_drained'}
            raise  # Never fall back after native submission.
        ended_ns = time.monotonic_ns()
        self.operation_sequence += 1
        self.last_result = dict(backend='hsa_layerwise', status='complete',
            pid=os.getpid(), op_index=self.operation_sequence,
            blocks=src.numel(), segments=segments, rectangles=len(rectangles),
            segment_threshold=self.segment_threshold,
            planning_ms=(planned_ns - started_ns) / 1e6,
            first_layer_ready_ms=(min(t for t in ready if t) - started_ns) / 1e6 if any(ready) else None,
            bytes=sum(r[4] * r[5] for r in rectangles), counter_id=counter_id,
            start_ns=started_ns, end_ns=ended_ns, notified_layers=sum(bool(t) for t in ready),
            ready_ns=ready, elapsed_ms=(ended_ns - started_ns) / 1e6)
        flexkv_logger.info('[XFER] ' + ' '.join(f'{k}={v}' for k, v in self.last_result.items()
                                               if k != 'ready_ns'))
        return True

    def cancel_current(self):
        self.native.cancel()

    def close(self):
        self.native.close()
