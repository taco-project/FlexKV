from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Dict, Optional, List, Tuple, Union

import torch
import hashlib
import math
from pathlib import Path

from flexkv.common.pool import PoolId
from flexkv.common.config import configure_mamba_pool

from flexkv.common.config import GLOBAL_CONFIG_FROM_ENV, CacheConfig, LayerGroupSpec, ModelConfig
from flexkv.common.debug import flexkv_logger
from flexkv.common.memory_handle import TensorSharedHandle
from flexkv.common.storage import StorageHandle, KVCacheLayout, KVCacheLayoutType
from flexkv.common.transfer import DeviceType
from flexkv.storage.allocator import (
    CPUAllocator,
    GPUAllocator,
    HugePageAllocator,
    RemoteAllocator,
    SSDAllocator,
)


def _resolve_layer_groups(
    layer_groups: Optional[List[LayerGroupSpec]],
    default_dtype: torch.dtype,
) -> Optional[List[LayerGroupSpec]]:
    """Fill in LayerGroupSpec.dtype=None with the model's default dtype.

    KVCacheLayout's multi-group byte math requires every group to carry an
    explicit dtype; this resolves the inheritance once at storage setup time
    so downstream code can assume g.dtype is set.
    """
    if layer_groups is None:
        return None
    resolved: List[LayerGroupSpec] = []
    for g in layer_groups:
        resolved.append(g if g.dtype is not None else replace(g, dtype=default_dtype))
    return resolved


def cpu_kv_layout(model_config: ModelConfig,
                  cache_config: CacheConfig,
                  num_layers_per_pp_stage: int) -> KVCacheLayout:
    layer_groups = _resolve_layer_groups(model_config.layer_groups, model_config.dtype)
    return KVCacheLayout(
        type=GLOBAL_CONFIG_FROM_ENV.cpu_layout_type,
        num_layer=num_layers_per_pp_stage,
        num_block=cache_config.num_cpu_blocks,
        tokens_per_block=cache_config.tokens_per_block,
        num_head=model_config.num_kv_heads_per_node,
        head_size=model_config.head_size,
        kv_dim=model_config.kv_dim,
        num_kv_heads=model_config.num_kv_heads,
        layer_groups=layer_groups,
        tp_size=model_config.effective_tp_size if cache_config.enable_mamba_transfer else model_config.tp_size,
    )


class StorageEngine:
    def _cpu_allocator(self) -> type[CPUAllocator] | type[HugePageAllocator]:
        if self._cache_config.use_hugepage_cpu_buffer:
            return HugePageAllocator
        return CPUAllocator

    @staticmethod
    def _budgeted_ssd_file_size(layout, dtype, cache_dir, max_file_size_gb):
        """Avoid SSDAllocator's padded final file for the shared Mamba budget.

        Both FULL and MAMBA use this policy only when Mamba is enabled. A
        divisor of blocks/device gives equal-sized files with no spare slots.
        """
        directories = [cache_dir] if isinstance(cache_dir, str) else cache_dir
        if layout.num_block % len(directories):
            raise ValueError("Mamba SSD blocks must be divisible by device count")
        blocks = layout.num_block // len(directories)
        block_bytes = layout.get_elements_per_block() * dtype.itemsize
        for directory in directories:
            existing = Path(directory)
            while not existing.exists():
                existing = existing.parent
            if SSDAllocator.get_file_size_limit(str(existing)) < blocks * block_bytes:
                raise ValueError("Insufficient SSD space for the budgeted Mamba/Full pool")
        cap = blocks if max_file_size_gb == -1 else min(
            blocks, int(max_file_size_gb * 1024 ** 3) // block_bytes)
        if cap < 1:
            raise ValueError("max_file_size_gb must fit one Mamba/Full block")
        if blocks % cap:
            cap = max(d for i in range(1, math.isqrt(blocks) + 1) if blocks % i == 0
                      for d in (i, blocks // i) if d <= cap)
        return cap * block_bytes / 1024 ** 3

    def __init__(self,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 num_layers_per_pp_stage: int,
                 swa_layer_groups: Optional[List[LayerGroupSpec]] = None,
                 mamba_layer_groups: Optional[List[LayerGroupSpec]] = None):
        """Initialize storage engine"""
        self._storage_handles: Dict[Tuple[DeviceType, int], StorageHandle] = {}
        # SWA dedicated GPU pool handles, physically isolated from the main-KV
        # _storage_handles so the SAME physical device_id can hold both a main-KV
        # GPU handle and an independent SWA GPU handle without key collision.
        self._swa_storage_handles: Dict[Tuple[DeviceType, int], StorageHandle] = {}
        self._model_config = model_config
        self._cache_config = cache_config

        self._mamba_storage_handles: Dict[Tuple[DeviceType, int], StorageHandle] = {}
        mamba_cfg = getattr(cache_config, "mamba", None)
        self._mamba_layer_groups = _resolve_layer_groups(
            mamba_layer_groups or (mamba_cfg.layer_groups if mamba_cfg else None), model_config.dtype)
        if mamba_cfg is not None and mamba_cfg.enabled and not self._mamba_layer_groups:
            raise ValueError("Enabled Mamba storage requires registered state groups")
        if self._mamba_layer_groups:
            configure_mamba_pool(model_config, cache_config, self._mamba_layer_groups,
                                 pp_stage_group_counts=mamba_cfg.pp_stage_group_counts if mamba_cfg else None)

        # Resolve per-group dtype inheritance in place so every downstream
        # consumer (KVCacheLayout byte math, worker stride computation,
        # TransferEngine) sees explicit dtypes.
        if self._model_config.layer_groups is not None:
            self._model_config.layer_groups = _resolve_layer_groups(
                self._model_config.layer_groups, self._model_config.dtype
            )
        self._swa_layer_groups = _resolve_layer_groups(
            swa_layer_groups, torch.uint8
        )
        if (
            self._swa_layer_groups is not None
            and GLOBAL_CONFIG_FROM_ENV.cpu_layout_type
            != KVCacheLayoutType.BLOCKFIRST
        ):
            raise ValueError(
                "SWA multi-group sidecars require FLEXKV_CPU_LAYOUT=BLOCKFIRST"
            )

        # For multi-group, the CPU/SSD/Remote buffer is sized in BYTES
        # (kv_shape[1] = bytes_per_block, summed with per-group dtype.itemsize),
        # so the underlying allocator must use uint8.  Single-group keeps its
        # native dtype.
        is_multi_group = self._model_config.layer_groups is not None
        buffer_dtype = torch.uint8 if is_multi_group else self._model_config.dtype

        if self._cache_config.enable_cpu:
            self._cpu_layout: Optional[KVCacheLayout] = cpu_kv_layout(
                self._model_config, self._cache_config, num_layers_per_pp_stage)
            self.allocate(
                device_type=DeviceType.CPU,
                layout=self._cpu_layout,
                dtype=buffer_dtype,
            )

        if self._cache_config.enable_ssd:
            if not GLOBAL_CONFIG_FROM_ENV.ssd_layout_type == self._cpu_layout.type:
                raise ValueError(f"SSD layout type must be the same as CPU layout type: {self._cpu_layout.type}")
            self._ssd_layout: Optional[KVCacheLayout] = KVCacheLayout(
                type=GLOBAL_CONFIG_FROM_ENV.ssd_layout_type,
                num_layer=num_layers_per_pp_stage,
                num_block=self._cache_config.num_ssd_blocks,
                tokens_per_block=self._cache_config.tokens_per_block,
                num_head=self._model_config.num_kv_heads_per_node,
                head_size=self._model_config.head_size,
                kv_dim=self._model_config.kv_dim,
                num_kv_heads=self._model_config.num_kv_heads,
                layer_groups=self._model_config.layer_groups,
                tp_size=model_config.effective_tp_size if self._mamba_layer_groups else model_config.tp_size,
            )
            self.allocate(
                device_type=DeviceType.SSD,
                layout=self._ssd_layout,
                dtype=buffer_dtype,
                cache_dir=self._cache_config.ssd_cache_dir,
                max_file_size_gb=GLOBAL_CONFIG_FROM_ENV.max_file_size_gb
            )

        if self._cache_config.enable_remote:
            if self._cache_config.use_mooncake_store_backend:
                flexkv_logger.info(
                    "[StorageEngine] mooncake-store backend: hot CPU buffer will be "
                    "registered directly (no separate contributed region)."
                )
            else:
                if not GLOBAL_CONFIG_FROM_ENV.remote_layout_type == self._cpu_layout.type:
                    raise ValueError(f"Remote layout type must be the same as CPU layout type: {self._cpu_layout.type}")
                self._remote_layout: Optional[KVCacheLayout] = KVCacheLayout(
                    type=GLOBAL_CONFIG_FROM_ENV.remote_layout_type,
                    num_layer=num_layers_per_pp_stage,
                    num_block=self._cache_config.num_remote_blocks,
                    tokens_per_block=self._cache_config.tokens_per_block,
                    num_head=self._model_config.num_kv_heads_per_node,
                    head_size=self._model_config.head_size,
                    kv_dim=self._model_config.kv_dim,
                    num_kv_heads=self._model_config.num_kv_heads,
                    layer_groups=self._model_config.layer_groups,
                    tp_size=model_config.effective_tp_size if self._mamba_layer_groups else model_config.tp_size,
                )
                self.allocate(
                    device_type=DeviceType.REMOTE,
                    layout=self._remote_layout,
                    dtype=buffer_dtype,
                    file_path=self._cache_config.remote_cache_path,
                    remote_config_custom = self._cache_config.remote_config_custom
                )

        # SWA pool allocate
        # Checkpoints occupy their own byte-packed, rank-sharded slot space.
        self._mamba_cpu_layout: Optional[KVCacheLayout] = None
        self._mamba_ssd_layout: Optional[KVCacheLayout] = None
        self._mamba_remote_layout: Optional[KVCacheLayout] = None
        if self._mamba_layer_groups is not None:
            mamba_cfg = cache_config.mamba
            for device_type, slots in ((DeviceType.CPU, mamba_cfg.num_cpu_slots),
                                       (DeviceType.SSD, mamba_cfg.num_ssd_slots),
                                       (DeviceType.REMOTE, mamba_cfg.num_remote_slots)):
                # Mooncake owns cluster capacity, not a local file/slot pool.
                if slots == 0:
                    continue
                layout = KVCacheLayout(
                    type=KVCacheLayoutType.BLOCKFIRST, num_layer=num_layers_per_pp_stage,
                    num_block=slots, tokens_per_block=1,
                    num_head=1, head_size=1, kv_dim=1, num_kv_heads=max(2, model_config.num_kv_heads),
                    layer_groups=self._mamba_layer_groups, tp_size=model_config.effective_tp_size,
                )
                if (layout.get_block_stride() != mamba_cfg.snapshot_bytes
                        or layout.get_total_elements() != slots * mamba_cfg.snapshot_bytes):
                    raise ValueError("Mamba allocation differs from accounted snapshot bytes")
                setattr(self, f"_mamba_{device_type.name.lower()}_layout", layout)
                kwargs = {}
                if device_type == DeviceType.CPU:
                    kwargs["pin_memory"] = mamba_cfg.pin_memory
                elif device_type == DeviceType.SSD:
                    kwargs.update(cache_dir=cache_config.ssd_cache_dir,
                                  max_file_size_gb=GLOBAL_CONFIG_FROM_ENV.max_file_size_gb)
                else:
                    paths = cache_config.remote_cache_path
                    kwargs.update(file_path=(paths + "_mamba" if isinstance(paths, str)
                                             else [path + "_mamba" for path in paths]),
                                  remote_config_custom=cache_config.remote_config_custom)
                self.allocate(device_type=device_type, layout=layout,
                              dtype=torch.uint8, pool_id=PoolId.MAMBA, **kwargs)

        self._swa_cpu_layout: Optional[KVCacheLayout] = None
        self._swa_ssd_layout: Optional[KVCacheLayout] = None
        self._swa_remote_layout: Optional[KVCacheLayout] = None
        swa_cfg = getattr(self._cache_config, "swa", None)
        if swa_cfg is not None and swa_cfg.enabled:
            # unified_kv_triton overrides the SWA page stride via
            # SWAPoolConfig.tokens_per_block (== swa_ring_size on the GPU
            # side). Standalone DSv4 / gemma leave it None and fall back to
            # the model-wide CacheConfig.tokens_per_block.
            swa_tokens_per_block = (
                swa_cfg.tokens_per_block
                if swa_cfg.tokens_per_block is not None
                else self._cache_config.tokens_per_block
            )
            if self._cache_config.enable_cpu:
                # uint8, num_head=1, kv_dim=1, num_kv_heads=1; per-token-per-layer bytes -> head_size.
                self._swa_cpu_layout = KVCacheLayout(
                    type=GLOBAL_CONFIG_FROM_ENV.cpu_layout_type,
                    num_layer=swa_cfg.num_swa_layers,
                    num_block=swa_cfg.num_slots,
                    tokens_per_block=swa_tokens_per_block,
                    num_head=1,
                    head_size=swa_cfg.bytes_per_token_per_layer,
                    kv_dim=1,
                    num_kv_heads=1,
                    layer_groups=self._swa_layer_groups,
                    tp_size=self._model_config.tp_size,
                )
                self.allocate(
                    device_type=DeviceType.CPU,
                    layout=self._swa_cpu_layout,
                    dtype=torch.uint8,
                    device_id=0,
                    raw_data=None,
                    is_swa=True,
                    pin_memory=swa_cfg.pin_memory,
                )


            if self._cache_config.enable_ssd and swa_cfg.num_ssd_slots > 0:
                if self._swa_cpu_layout is None:
                    raise ValueError("SWA SSD tier requires the SWA CPU tier")
                if not GLOBAL_CONFIG_FROM_ENV.ssd_layout_type == self._swa_cpu_layout.type:
                    raise ValueError(
                        f"SWA SSD layout type must match SWA CPU layout type: "
                        f"{self._swa_cpu_layout.type}"
                    )
                self._swa_ssd_layout = KVCacheLayout(
                    type=GLOBAL_CONFIG_FROM_ENV.ssd_layout_type,
                    num_layer=swa_cfg.num_swa_layers,
                    num_block=swa_cfg.num_ssd_slots,
                    tokens_per_block=swa_tokens_per_block,
                    num_head=1,
                    head_size=swa_cfg.bytes_per_token_per_layer,
                    kv_dim=1,
                    num_kv_heads=1,
                    layer_groups=self._swa_layer_groups,
                    tp_size=self._model_config.tp_size,
                )
                self.allocate(
                    device_type=DeviceType.SSD,
                    layout=self._swa_ssd_layout,
                    dtype=torch.uint8,
                    device_id=0,
                    raw_data=None,
                    is_swa=True,
                    cache_dir=self._cache_config.ssd_cache_dir,
                    max_file_size_gb=GLOBAL_CONFIG_FROM_ENV.max_file_size_gb,
                )

            if self._cache_config.enable_remote and swa_cfg.num_remote_slots > 0:
                if self._cache_config.use_mooncake_store_backend:
                    flexkv_logger.info(
                        "[StorageEngine] mooncake-store backend: hot SWA CPU buffer will be "
                        "registered directly (no separate contributed region)."
                    )
                else:
                    if self._swa_cpu_layout is None:
                        raise ValueError("SWA REMOTE tier requires the SWA CPU tier")
                    if not GLOBAL_CONFIG_FROM_ENV.remote_layout_type == self._swa_cpu_layout.type:
                        raise ValueError(
                            f"SWA Remote layout type must match SWA CPU layout type: "
                            f"{self._swa_cpu_layout.type}"
                        )
                    self._swa_remote_layout = KVCacheLayout(
                        type=GLOBAL_CONFIG_FROM_ENV.remote_layout_type,
                        num_layer=swa_cfg.num_swa_layers,
                        num_block=swa_cfg.num_remote_slots,
                        tokens_per_block=swa_tokens_per_block,
                        num_head=1,
                        head_size=swa_cfg.bytes_per_token_per_layer,
                        kv_dim=1,
                        num_kv_heads=1,
                        layer_groups=self._swa_layer_groups,
                        tp_size=self._model_config.tp_size,
                    )
                    swa_remote_path = self._cache_config.remote_cache_path
                    if isinstance(swa_remote_path, str):
                        swa_remote_path = swa_remote_path + "_swa"
                    elif isinstance(swa_remote_path, list):
                        swa_remote_path = [path + "_swa" for path in swa_remote_path]

                    self.allocate(
                        device_type=DeviceType.REMOTE,
                        layout=self._swa_remote_layout,
                        dtype=torch.uint8,
                        device_id=0,
                        raw_data=None,
                        is_swa=True,
                        file_path=swa_remote_path,
                        remote_config_custom=self._cache_config.remote_config_custom,
                    )


    def register_gpu_blocks(self,
                            gpu_blocks: List[TensorSharedHandle],
                            gpu_layout: KVCacheLayout,
                            device_id: int = 0,
                            dtype: torch.dtype = torch.float16) -> None:
        self.allocate(
            device_type=DeviceType.GPU,
            layout=gpu_layout,
            dtype=dtype,
            device_id=device_id,
            raw_data=gpu_blocks
        )

    def register_swa_gpu_blocks(self,
                                swa_blocks: List[TensorSharedHandle],
                                swa_layout: KVCacheLayout,
                                device_id: int = 0,
                                dtype: torch.dtype = torch.uint8) -> None:
        """Register the SWA dedicated GPU pool (channel B).

        Stored in the independent ``_swa_storage_handles`` dict (via
        ``is_swa=True``), keyed by the ORIGINAL physical ``device_id``. This
        physically isolates it from the main-KV GPU handle for the same device,
        so there is no key collision and no magic offset. Reuses the standard
        GPU allocate path (GPUAllocator.from_raw_data), which maps each
        TensorSharedHandle via CUDA IPC into the worker process.
        """
        self.allocate(
            device_type=DeviceType.GPU,
            layout=swa_layout,
            dtype=dtype,
            device_id=device_id,
            raw_data=swa_blocks,
            is_swa=True,
        )

    def get_swa_storage_handle(self, device_id: int = 0) -> StorageHandle:
        """Return the SWA dedicated GPU StorageHandle for a physical device."""
        return self.get_storage_handle(
            DeviceType.GPU, device_id, is_swa=True
        )

    def has_swa_storage_handle(self, device_id: int = 0) -> bool:
        return self.has_storage_handle(
            DeviceType.GPU, device_id, is_swa=True
        )

    def allocate(self,
                 device_type: DeviceType,
                 layout: KVCacheLayout,
                 dtype: torch.dtype,
                 device_id: int = 0,
                 raw_data: Optional[Union[List[TensorSharedHandle], List[str], str]] = None,
                 **kwargs: Any) -> bool:
        """
        Create and add an allocator for specified device.

        Args:
            device_type: Type of the device (CPU, GPU, SSD, REMOTE).
            layout: Layout of kv cache.
            dtype: Data type of tensors.
            device_id: Device ID (default 0).
            raw_data: Optional raw data to be used for initialization.
                      The expected type depends on ``device_type``:

                      * ``DeviceType.CPU``    – ``torch.Tensor``
                      * ``DeviceType.GPU``    – ``List[TensorSharedHandle]`` or
                                               ``List[torch.Tensor]``
                      * ``DeviceType.SSD``    – ``str`` or ``List[str]``
                        (file path(s) to existing SSD cache files)
                      * ``DeviceType.REMOTE`` – ``str`` or ``List[str]``
                        (remote file path(s))
            **kwargs: Additional arguments for specific allocator types
                     (e.g., pin_memory for CPU, file_path for Disk).

        Returns:
            bool: True if allocator created successfully, False if already exists.
        """
        # Route to the SWA-dedicated dict when is_swa=True so the same physical
        # device_id can hold both a main-KV and an SWA GPU handle without collision.
        is_swa = kwargs.get('is_swa', False)
        pool_id = kwargs.get('pool_id', PoolId.from_is_swa(is_swa))
        storage_handles = self._pool_handles(pool_id, is_swa)
        key = (device_type, device_id)
        if key in storage_handles:
            return False

        storage_handle: StorageHandle
        if device_type == DeviceType.CPU:
            cpu_allocator = self._cpu_allocator()
            pin_memory = kwargs.get('pin_memory', False)
            page_size_bytes = kwargs.get(
                'page_size_bytes',
                self._cache_config.hugepage_size_bytes,
            )
            if raw_data is not None:
                assert isinstance(raw_data, torch.Tensor), \
                    "raw_data for CPUAllocator must be Tensor"
                storage_handle = cpu_allocator.from_raw_data(
                    data=raw_data,  # type: ignore
                    layout=layout,
                    dtype=dtype,
                    pin_memory=pin_memory,
                    page_size_bytes=page_size_bytes,
                )
            else:
                storage_handle = cpu_allocator.allocate(
                    layout=layout,
                    dtype=dtype,
                    pin_memory=pin_memory,
                    page_size_bytes=page_size_bytes,
                )
        elif device_type == DeviceType.GPU:
            num_chunks = kwargs.get('num_chunks', 1)
            if raw_data is not None:
                assert isinstance(raw_data, list) and \
                    (all(isinstance(x, TensorSharedHandle) for x in raw_data) or \
                     all(isinstance(x, torch.Tensor) for x in raw_data)), \
                    "raw_data for GPUAllocator must be List[TensorSharedHandle] or List[Tensor]"
                storage_handle = GPUAllocator.from_raw_data(
                    data=raw_data,  # type: ignore
                    layout=layout,
                    dtype=dtype,
                    device_id=device_id
                )
            else:
                storage_handle = GPUAllocator.allocate(
                    layout=layout,
                    dtype=dtype,
                    num_chunks=num_chunks,
                    device_id=device_id
                )
        elif device_type == DeviceType.SSD:
            cache_dir = kwargs.get('cache_dir')
            max_file_size_gb = kwargs.get('max_file_size_gb', -1)
            if raw_data is not None:
                assert isinstance(raw_data, str) or \
                    (isinstance(raw_data, list) and all(isinstance(x, str) for x in raw_data)), \
                    "raw_data for SSDAllocator must be str or List[str]"
                storage_handle = SSDAllocator.from_raw_data(
                    data=raw_data,  # type: ignore
                    layout=layout,
                    dtype=dtype,
                )
            else:
                if not cache_dir:
                    raise ValueError("cache_dir is required for SSD allocator")
                server_recv_port = GLOBAL_CONFIG_FROM_ENV.server_recv_port
                hash_value = hashlib.md5(server_recv_port.encode()).hexdigest()
                rand_suffix = f"{hash_value[:6]}"
                file_prefix = f"flexkv_ssdcache_{rand_suffix}"
                # Physically separate the SWA SSD cache files from the main-KV
                # ones: without this, both share the same prefix (server_recv_port
                # is identical in-process) and overwrite each other on disk.
                if pool_id != PoolId.FULL_KV:
                    file_prefix = f"{file_prefix}_{pool_id.name.lower()}"
                if getattr(self._cache_config, "mamba", None) and self._cache_config.mamba.enabled:
                    max_file_size_gb = self._budgeted_ssd_file_size(layout, dtype, cache_dir, max_file_size_gb)
                storage_handle = SSDAllocator.allocate(
                    layout=layout,
                    dtype=dtype,
                    cache_dir=cache_dir,
                    file_prefix=file_prefix,
                    max_file_size_gb=max_file_size_gb
                )
        elif device_type == DeviceType.REMOTE:
            file_path = kwargs.get('file_path')
            remote_config_custom = kwargs.get('remote_config_custom')
            if raw_data is not None:
                if (isinstance(raw_data, str) or \
                    (isinstance(raw_data, list) and all(isinstance(x, str) for x in raw_data))):
                    if not isinstance(remote_config_custom, dict):
                        raise TypeError("remote_config_custom for RemoteAllocator.from_raw_data must be dict[str, Any]")
                    storage_handle = RemoteAllocator.from_raw_data(
                        data=raw_data,  # type: ignore
                        layout=layout,
                        dtype=dtype,
                        remote_config_custom=remote_config_custom
                    )
                else:
                    raise TypeError("raw_data for RemoteAllocator must be str or List[str]")
            else:
                if not file_path:
                    raise ValueError("file_path is required for remote allocator")
                if not isinstance(remote_config_custom, dict):
                    raise TypeError("remote_config_custom for RemoteAllocator must be dict[str, Any]")
                storage_handle = RemoteAllocator.allocate(
                    layout=layout,
                    dtype=dtype,
                    file_path=file_path,
                    remote_config_custom=remote_config_custom
                )
        else:
            raise ValueError(f"Unsupported device type: {device_type}")
        storage_handles[key] = storage_handle
        return True

    def _pool_handles(self, pool_id, is_swa):
        if pool_id is None:
            pool_id = PoolId.from_is_swa(is_swa)
        if is_swa and pool_id != PoolId.SWA:
            raise ValueError("conflicting storage pool selectors")
        if pool_id == PoolId.MAMBA:
            return self._mamba_storage_handles
        if pool_id == PoolId.SWA:
            return self._swa_storage_handles
        if pool_id == PoolId.FULL_KV:
            return self._storage_handles
        raise ValueError(f"Unknown storage pool {pool_id}")

    def register_mamba_gpu_blocks(self, mamba_blocks, mamba_layout, dtype, device_id=0):
        return self.allocate(device_type=DeviceType.GPU, layout=mamba_layout, dtype=dtype,
                             device_id=device_id, raw_data=mamba_blocks, pool_id=PoolId.MAMBA)

    def get_mamba_storage_handle(self, device_id=0):
        return self.get_storage_handle(DeviceType.GPU, device_id, pool_id=PoolId.MAMBA)

    def get_storage_handle(self,
                           device_type: DeviceType,
                           device_id: int = 0,
                           is_swa: bool = False,
                           pool_id: Optional[PoolId] = None) -> StorageHandle:
        """
        Get accessible handle for specified blocks.

        Args:
            device_type: Type of the device to get handle from.
            device_id: Device ID.
            is_swa: Whether to fetch from the SWA-dedicated handle dict.
        """
        storage_handles = self._pool_handles(pool_id, is_swa)
        key = (device_type, device_id)
        if key not in storage_handles:
            raise ValueError(
                f"Storage handle not found for device type: {device_type}, "
                f"device id: {device_id}, is_swa: {is_swa}"
            )
        return storage_handles[key]

    def has_storage_handle(self,
                           device_type: DeviceType,
                           device_id: int = 0,
                           is_swa: bool = False,
                           pool_id: Optional[PoolId] = None) -> bool:
        """
        Check if storage handle exists for given device type and id.

        Args:
            device_type: Type of the device.
            device_id: Device ID.
            is_swa: Whether to check the SWA-dedicated handle dict.
        """
        storage_handles = self._pool_handles(pool_id, is_swa)
        return (device_type, device_id) in storage_handles
