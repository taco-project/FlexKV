from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Tuple, Union, List, Optional, Any, Dict, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from flexkv.common.memory_handle import TensorSharedHandle

if TYPE_CHECKING:
    from flexkv.common.config import LayerGroupSpec


class AccessHandleType(Enum):
    TENSOR = auto()  # single tensor or tensor list
    FILE = auto()  # single file or file list
    TENSOR_HANDLE = auto()  # single tensor handle or tensor handle list
    GDS_MANAGER = auto()

# NOTE: GPU layout depends on the vLLM version's non-MLA KV cache shape:
#   vLLM <= 0.21: (kv, num_blocks, ...)  -> LAYERFIRST
#   vLLM >= 0.23: (num_blocks, kv, ...)  -> LAYERBLOCK
# CPU, SSD, remote layout should be the same, either LAYERFIRST or BLOCKFIRST.
class KVCacheLayoutType(Enum):
    LAYERFIRST = "LAYERFIRST"
    BLOCKFIRST = "BLOCKFIRST"
    LAYERBLOCK = "LAYERBLOCK"

@dataclass
class KVCacheLayout:
    type: KVCacheLayoutType
    num_layer: int
    num_block: int
    tokens_per_block: int
    num_head: int
    head_size: int
    kv_dim: int = 2
    num_kv_heads: int = 1
    _kv_shape: Optional[torch.Size] = None
    # Multi-group support: when set, the layout represents a heterogeneous block
    # where different layer groups have different (num_kv_heads, head_size).
    # Requires type == BLOCKFIRST (enforced in __post_init__).
    layer_groups: Optional[List[LayerGroupSpec]] = None
    # TP size: when > 1 and layer_groups is set, elements_per_block is scaled
    # so that each CPU/SSD block can hold data for all TP ranks.
    tp_size: int = 1

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KVCacheLayout):
            return NotImplemented
        return (self.type == other.type and
                self.num_layer == other.num_layer and
                self.num_block == other.num_block and
                self.tokens_per_block == other.tokens_per_block and
                self.num_head == other.num_head and
                self.head_size == other.head_size and
                self.kv_dim == other.kv_dim and
                self.num_kv_heads == other.num_kv_heads and
                self.layer_groups == other.layer_groups and
                self.tp_size == other.tp_size and
                self.kv_shape == other.kv_shape)

    @property
    def kv_shape(self) -> torch.Size:
        if self._kv_shape is None:
            self._compute_kv_shape()
        assert self._kv_shape is not None
        return self._kv_shape

    def __post_init__(self) -> None:
        self._validate_layout()
        self._compute_kv_shape()

    def _validate_layout(self) -> None:
        """Fail fast on unsupported layout combinations."""
        if self.layer_groups is not None and self.type != KVCacheLayoutType.BLOCKFIRST:
            raise ValueError(
                "Multi-group KVCacheLayout (layer_groups is set) only supports "
                f"BLOCKFIRST layout, got {self.type.value}. "
                "Heterogeneous layer groups pack per-group regions into a single "
                "block in byte-flat BLOCKFIRST order; LAYERFIRST/LAYERBLOCK are "
                "not defined for this mode."
            )

    def _compute_kv_shape(self) -> None:
        if self._kv_shape is None:
            if self.layer_groups is not None:
                assert self.type == KVCacheLayoutType.BLOCKFIRST, (
                    "multi-group layout requires BLOCKFIRST; "
                    "call _validate_layout() before _compute_kv_shape()"
                )
                # Multi-group: kv_shape's second dim is BYTES per block, not
                # element count.  Groups may carry different dtypes (e.g. bf16
                # main KV + uint8 indexer in DSv4), so we cannot factor out a
                # single dtype_size.  Each group contributes
                #   num_layers * kv_dim * tokens_per_block * num_kv_heads *
                #   head_size * dtype.itemsize
                # bytes.  kv_dim and tokens_per_block are taken from the layout
                # top level (uniform across groups in supported configs).
                # Groups describe the per-GPU geometry. Explicit TP replicas
                # occupy one host copy; other groups retain one slot per rank.
                if any(g.dtype is None for g in self.layer_groups):
                    raise ValueError(
                        "Multi-group KVCacheLayout requires LayerGroupSpec.dtype "
                        "to be set on every group (resolve None to ModelConfig.dtype "
                        "before constructing the layout)."
                    )
                # Per-group tokens_per_block after compression. The CPU/SSD block
                # only stores ``tpb_g`` compressed tokens per group, matching the
                # shrunk shape sglang allocates on the GPU for that group.
                for gi, g in enumerate(self.layer_groups):
                    if self.tokens_per_block % g.compress_ratio != 0:
                        raise ValueError(
                            f"KVCacheLayout: layer_groups[{gi}].compress_ratio="
                            f"{g.compress_ratio} does not divide tokens_per_block="
                            f"{self.tokens_per_block}. Choose a page_size that is a "
                            f"multiple of every group's compress_ratio."
                        )
                bytes_per_block = sum(
                    (1 if g.tp_replicated else self.tp_size) * g.num_layers * self.kv_dim *
                    (self.tokens_per_block // g.compress_ratio) *
                    g.num_kv_heads * g.head_size * g.dtype.itemsize
                    for g in self.layer_groups
                )
                self._kv_shape = torch.Size([self.num_block, bytes_per_block])
            elif self.type == KVCacheLayoutType.LAYERFIRST:  # for Layerwise transfer
                self._kv_shape = torch.Size([self.num_layer,
                                             self.kv_dim,
                                             self.num_block,
                                             self.tokens_per_block,
                                             self.num_head,
                                             self.head_size])
            elif self.type == KVCacheLayoutType.BLOCKFIRST:
                self._kv_shape = torch.Size([self.num_block,
                                             self.num_layer,
                                             self.kv_dim,
                                             self.tokens_per_block,
                                             self.num_head,
                                             self.head_size])
            elif self.type == KVCacheLayoutType.LAYERBLOCK:  # vLLM >= 0.23 non-MLA GPU layout
                self._kv_shape = torch.Size([self.num_layer,
                                             self.num_block,
                                             self.kv_dim,
                                             self.tokens_per_block,
                                             self.num_head,
                                             self.head_size])
            else:
                raise ValueError(f"Invalid KVCacheLayoutType: {self.type}")

    def div_block(self, num_chunks: int, padding: bool = False) -> KVCacheLayout:
        if padding:
            num_blocks = (self.num_block + num_chunks - 1) // num_chunks
        else:
            assert self.num_block % num_chunks == 0, \
                f"num_block {self.num_block} must be divisible by num_chunks {num_chunks}"
            num_blocks = self.num_block // num_chunks
        new_layout = KVCacheLayout(
            type=self.type,
            num_layer=self.num_layer,
            num_block=num_blocks,
            tokens_per_block=self.tokens_per_block,
            num_head=self.num_head,
            head_size=self.head_size,
            kv_dim=self.kv_dim,
            num_kv_heads=self.num_kv_heads,
            layer_groups=self.layer_groups,
            tp_size=self.tp_size,
        )
        return new_layout

    def div_layer(self, num_chunks: int) -> KVCacheLayout:
        assert self.num_layer % num_chunks == 0, \
            f"num_layer {self.num_layer} must be divisible by num_chunks {num_chunks}"
        new_layout = KVCacheLayout(
            type=self.type,
            num_layer=self.num_layer // num_chunks,
            num_block=self.num_block,
            tokens_per_block=self.tokens_per_block,
            num_head=self.num_head,
            head_size=self.head_size,
            kv_dim=self.kv_dim,
            num_kv_heads=self.num_kv_heads,
        )
        return new_layout

    def div_head(self, num_chunks: int) -> KVCacheLayout:
        assert self.num_head % num_chunks == 0, \
            f"num_head {self.num_head} must be divisible by num_chunks {num_chunks}"
        new_layout = KVCacheLayout(
            type=self.type,
            num_layer=self.num_layer,
            num_block=self.num_block,
            tokens_per_block=self.tokens_per_block,
            num_head=self.num_head // num_chunks,
            head_size=self.head_size,
            kv_dim=self.kv_dim,
            num_kv_heads=self.num_kv_heads,
        )
        return new_layout

    def get_chunk_size(self) -> int:
        if self.layer_groups is not None:
            raise ValueError("get_chunk_size() is not valid for multi-group layout; "
                             "use per-group strides instead")
        return self.tokens_per_block * self.num_head * self.head_size

    def get_layer_stride(self) -> int:
        if self.layer_groups is not None:
            raise ValueError("get_layer_stride() is not valid for multi-group layout; "
                             "use per-group strides instead")
        if self.type == KVCacheLayoutType.LAYERFIRST:
            return self.kv_shape[1:].numel()
        elif self.type == KVCacheLayoutType.BLOCKFIRST:
            return self.kv_shape[2:].numel()
        elif self.type == KVCacheLayoutType.LAYERBLOCK:
            return self.kv_shape[1:].numel()
        else:
            raise ValueError(f"Invalid KVCacheLayoutType: {self.type}")

    def get_block_stride(self) -> int:
        if self.layer_groups is not None:
            # For multi-group BLOCKFIRST, kv_shape is [num_block, bytes_per_block]
            # — the value is already in BYTES, do not multiply by dtype.itemsize.
            return self.kv_shape[1]
        if self.type == KVCacheLayoutType.LAYERFIRST:
            return self.kv_shape[3:].numel()
        elif self.type == KVCacheLayoutType.BLOCKFIRST:
            return self.kv_shape[1:].numel()
        elif self.type == KVCacheLayoutType.LAYERBLOCK:
            return self.kv_shape[2:].numel()
        else:
            raise ValueError(f"Invalid KVCacheLayoutType: {self.type}")

    def get_kv_stride(self) -> int:
        if self.layer_groups is not None:
            raise ValueError("get_kv_stride() is not valid for multi-group layout; "
                             "use per-group strides instead")
        if self.type == KVCacheLayoutType.LAYERFIRST:
            return self.kv_shape[2:].numel()
        elif self.type == KVCacheLayoutType.BLOCKFIRST:
            return self.kv_shape[3:].numel()
        elif self.type == KVCacheLayoutType.LAYERBLOCK:
            return self.kv_shape[3:].numel()
        else:
            raise ValueError(f"Invalid KVCacheLayoutType: {self.type}")

    def group_span(self, group: LayerGroupSpec) -> int:
        """Bytes to advance to the next group within this host layout."""
        copies = 1
        if not group.tp_replicated and any(g.tp_replicated for g in self.layer_groups or ()):
            copies = self.tp_size
        return (copies * group.num_layers * self.kv_dim * (self.tokens_per_block // group.compress_ratio)
                * group.num_kv_heads * group.head_size * group.dtype.itemsize)

    def group_region(self, group: LayerGroupSpec) -> tuple[int, int]:
        """Return (rank stride, packed span) in bytes for a BLOCKFIRST group.

        In a compact block each private group stores all ranks together. Shared
        groups occupy one copy. Legacy blocks keep their rank-major layout.
        """
        span = self.group_span(group)
        if group.tp_replicated:
            return 0, span
        if any(g.tp_replicated for g in self.layer_groups or ()):
            return span // self.tp_size, span
        return self.get_block_stride() // self.tp_size, span

    def get_group_strides(self) -> List[Dict[str, int]]:
        """Compute per-group stride info for multi-group BLOCKFIRST layout.

        Returns a list of dicts, one per group, each containing:
            - num_layers: number of layers in this group
            - offset_elements: element offset of this group within a block
            - layer_stride: elements per layer (kv_dim * tpb_g * num_kv_heads * head_size)
            - kv_stride: elements per KV half (tpb_g * num_kv_heads * head_size)
            - chunk_size: elements per K or V chunk (tpb_g * num_kv_heads * head_size)

        ``tpb_g = tokens_per_block // g.compress_ratio`` — compressed groups
        store only ``1/compress_ratio`` tokens per block in this group's region.
        """
        if self.layer_groups is None:
            raise ValueError("get_group_strides() requires layer_groups to be set")
        if self.type != KVCacheLayoutType.BLOCKFIRST:
            raise ValueError("get_group_strides() only supports BLOCKFIRST layout")
        if any(g.tp_replicated for g in self.layer_groups):
            raise ValueError("Use group_region for byte offsets in compact TP layouts")

        result = []
        offset = 0
        for g in self.layer_groups:
            tpb_g = self.tokens_per_block // g.compress_ratio
            chunk = tpb_g * g.num_kv_heads * g.head_size
            kv_stride = chunk  # tpb_g * num_kv_heads * head_size
            layer_stride = self.kv_dim * kv_stride
            group_elements = g.num_layers * layer_stride
            result.append({
                'num_layers': g.num_layers,
                'num_kv_heads': g.num_kv_heads,
                'head_size': g.head_size,
                'layer_indices': g.layer_indices,
                'offset_elements': offset,
                'layer_stride': layer_stride,
                'kv_stride': kv_stride,
                'chunk_size': chunk,
            })
            offset += group_elements
        return result

    def get_total_elements(self) -> int:
        return self.kv_shape.numel()

    def get_elements_per_block(self) -> int:
        return self.get_total_elements() // self.num_block


@dataclass
class StorageHandle:
    handle_type: AccessHandleType
    # The actual handle data
    data: Union[List[torch.Tensor],
                torch.Tensor,
                List[str],
                List[TensorSharedHandle],  # for shared gpu tensors
                Dict[int, List[str]]  # for ssd files: ssd_device_id -> file_paths
                ]
    kv_layout: KVCacheLayout
    dtype: torch.dtype
    # Optional metadata
    num_blocks_per_file: Optional[int] = None
    gpu_device_id: Optional[int] = None
    remote_config_custom: Optional[Dict[str, Any]] = None
    worker_data: Optional[Any] = None
    # Byte ranges whose preferred-node policy was installed by the allocator.
    numa_regions: Tuple[Tuple[int, int, int], ...] = ()

    def get_tensor_list(self) -> List[torch.Tensor]:
        assert isinstance(self.data, list), "handle data must be List[Tensor] or List[TensorWrapper]"
        if self.handle_type == AccessHandleType.TENSOR:
            assert all(isinstance(tensor, torch.Tensor) for tensor in self.data)
            return self.data  # type: ignore
        elif self.handle_type == AccessHandleType.TENSOR_HANDLE:
            from flexkv.common.memory_handle import TensorSharedHandle

            assert all(isinstance(x, TensorSharedHandle) for x in self.data), \
                "All elements must be TensorSharedHandle for TENSOR_HANDLE type"
            return [x.get_tensor() for x in self.data]  # type: ignore
        else:
            raise ValueError(f"Invalid handle type: {self.handle_type}, expected TENSOR or TENSOR_HANDLE")

    def get_tensor(self) -> torch.Tensor:
        assert isinstance(self.data, torch.Tensor), \
            "handle data must be torch.Tensor"
        if self.handle_type == AccessHandleType.TENSOR:
            return self.data
        else:
            raise ValueError(f"Invalid handle type: {self.handle_type}, expected TENSOR")

    def get_worker_tensor(self) -> Any:
        if self.worker_data is not None:
            return self.worker_data
        return self.get_tensor()

    def get_file_list(self) -> Union[List[str], Dict[int, List[str]]]:
        if self.handle_type == AccessHandleType.FILE:
            return self.data  # type: ignore
        else:
            raise ValueError(f"Invalid handle type: {self.handle_type}, expected FILE")

    def get_tensor_handle_list(self) -> List[TensorSharedHandle]:
        from flexkv.common.memory_handle import TensorSharedHandle

        assert isinstance(self.data, list) and \
                (all(isinstance(x, torch.Tensor) for x in self.data) or \
                all(isinstance(x, TensorSharedHandle) for x in self.data)), \
                "handle data must be List[Tensor] or List[TensorWrapper]"
        if self.handle_type == AccessHandleType.TENSOR_HANDLE:
            assert all(isinstance(x, TensorSharedHandle) for x in self.data), \
                "All elements must be TensorSharedHandle for TENSOR_HANDLE type"
            return self.data  # type: ignore
        elif self.handle_type == AccessHandleType.TENSOR:
            assert all(isinstance(x, torch.Tensor) for x in self.data), \
                "All elements must be torch.Tensor for TENSOR type"
            return [TensorSharedHandle(x) for x in self.data]  # type: ignore
        else:
            raise ValueError(f"Invalid handle type: {self.handle_type}, expected TENSOR_HANDLE or TENSOR")
