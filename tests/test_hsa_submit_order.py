"""An early layer must be consumable while a later main-KV copy is pending."""
import torch

from flexkv.transfer.hsa_layerwise import HsaLayerwiseBackend, LayerRegion


class FifoCopies:
    """Model each GPU's ordered DMA queue and the cross-GPU layer fence."""
    def run(self, rectangles, eventfds, layers, timeout_ms):
        self.rectangles = list(rectangles)
        clocks = [0, 0]
        self.ends = []
        ready = [0] * layers
        for rectangle in rectangles:
            rank, layer = rectangle[6:8]
            clocks[rank] += rectangle[4] * rectangle[5]
            self.ends.append(clocks[rank])
            ready[layer] = max(ready[layer], clocks[rank])
        self.ready = ready
        return ready


def test_main_indexer_and_swa_share_an_early_layer_fence():
    backend = HsaLayerwiseBackend.__new__(HsaLayerwiseBackend)
    backend.host_base = 0x100000
    backend.host_bytes = 65536
    backend.chunk_bytes = 65536
    backend.swa_host_base = 0x200000
    backend.swa_host_bytes = 65536
    backend.swa_chunk_bytes = 65536
    backend.swa_pool = object()
    backend.eventfds = [[-1] * 4]
    backend.layers = 2
    backend.timeout_ms = 1000
    backend.segment_threshold = 8
    backend.operation_sequence = 0
    backend.native = FifoCopies()
    backend.regions = []
    backend.swa_regions = []
    later_main = set()
    expected = set()
    for layer in range(2):
        for rank in range(2):
            # A large later main-KV source exposes the head-of-line wait if
            # all main sources are submitted before the early SWA sidecar.
            for group, width in enumerate([64 if layer == 0 else 512, 16]):
                destination = 0x1000000 + layer * 65536 + rank * 8192 + group * 2048
                region = LayerRegion(layer, rank, destination, 4096, width, width,
                                     1024, layer * 16384 + group * 4096)
                backend.regions.append(region)
                expected.add((destination, backend.host_base + region.src_offset, width))
                if layer == 1 and group == 0:
                    later_main.add(destination)
            destination = 0x2000000 + layer * 65536 + rank * 8192
            region = LayerRegion(layer, rank, destination, 4096, 8, 8, 1024,
                                 layer * 16384)
            backend.swa_regions.append(region)
            expected.add((destination, backend.swa_host_base + region.src_offset, 8))
    ids = torch.tensor([0], dtype=torch.int64)
    assert backend.transfer(ids, ids, 0, swa_src=ids, swa_dst=ids)
    submitted = backend.native.rectangles
    assert {(r[0], r[1], r[4]) for r in submitted} == expected
    assert len(submitted) == len(expected)
    later_main_end = min(end for r, end in zip(submitted, backend.native.ends)
                         if r[0] in later_main)
    assert backend.native.ready[0] < later_main_end
    assert backend.native.ready[1] > backend.native.ready[0]
