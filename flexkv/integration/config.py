
import json
import os
import numpy as np
import torch
import tempfile
from typing import TYPE_CHECKING, Optional, Sequence, Tuple
from dataclasses import dataclass, field, replace

from flexkv.common.debug import flexkv_logger
from flexkv.common.config import *

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, FullAttentionSpec
    from vllm.config import VllmConfig


logger = flexkv_logger


def _is_sglang_dsv4(config: object) -> bool:
    """Recognize current HF architecture metadata and the legacy SGLang flag."""
    if bool(getattr(config, "is_deepseek_v4_arch", False)):
        return True
    hf_config = getattr(config, "hf_config", config)
    architectures = getattr(hf_config, "architectures", None) or []
    return bool(architectures) and architectures[0] in (
        "DeepseekV4ForCausalLM",
        "DeepseekV4ForCausalLMNextN",
        "DeepseekV4ForCausalLMDSpark",
    )


def _dsv4_swa_transfer_enabled_from_env() -> bool:
    return bool(int(os.getenv("FLEXKV_ENABLE_SWA_TRANSFER", "1")))


def _resolve_vllm_dp_rank(parallel_config: object) -> int:
    """This engine's DP rank, as FlexKV needs it rather than as vLLM reports it.

    For non-MoE models vLLM runs each DP rank as a fully independent engine and
    resets that child's ``data_parallel_rank`` to 0, keeping the real rank only
    in ``data_parallel_index`` (vllm/v1/engine/core.py, "Non-MoE DP ranks are
    completely independent, so treat like DP=1"). FlexKV cannot follow suit: its
    per-engine identity ``dp_client_id = instance_id * dp_size + dp_rank`` is
    what keeps the DP engines of one node apart, so a collapsed rank makes all
    of them claim shm-radix bootstrap ownership, transfer-engine channel 0, the
    same gpu_register endpoint, and overlapping graph/op id ranges.

    ``FLEXKV_DP_RANK`` overrides both, for launchers that pin the rank
    themselves.
    """
    env_rank = os.environ.get("FLEXKV_DP_RANK")
    if env_rank:
        return int(env_rank)
    dp_index = getattr(parallel_config, "data_parallel_index", None)
    if dp_index is not None:
        return int(dp_index)
    return int(getattr(parallel_config, "data_parallel_rank", 0))


def _resolve_vllm_dp_size(parallel_config: object) -> int:
    """The node's DP width. Needs an env var: vLLM erases it in the children.

    The same non-MoE branch that collapses the rank also sets the child's
    ``data_parallel_size`` to 1, and unlike the rank it leaves no surviving copy
    anywhere in ``parallel_config``. FlexKV derives ``total_clients`` (the shared
    transfer engine's channel count and its expected GPU-registration count) and
    ``total_gpus`` (which gates clearing ``CUDA_VISIBLE_DEVICES`` in the TE
    subprocess so it can open every DP rank's IPC handles) from it, so a stale 1
    leaves the TE waiting for registrations that already arrived under a
    duplicate device id.

    Only ever raises the value, so single-engine and MoE setups -- where vLLM's
    own number is already right -- are untouched.
    """
    dp_size = int(getattr(parallel_config, "data_parallel_size", 1))
    env_size = os.environ.get("FLEXKV_DP_SIZE")
    if env_size and int(env_size) > dp_size:
        logger.info(
            f"[FlexKV vllm] dp_size {dp_size} -> {env_size} from FLEXKV_DP_SIZE "
            f"(vLLM resets data_parallel_size to 1 in non-MoE DP children)"
        )
        return int(env_size)
    return dp_size


def _is_nvfp4_dtype_str(dtype_str: Optional[str]) -> bool:
    """Return True if *dtype_str* selects the NVFP4 packed KV cache layout."""
    return isinstance(dtype_str, str) and dtype_str.lower() in ("nvfp4", "fp4", "e2m1")


def nvfp4_kv_cache_full_dim(head_size: int) -> int:
    """Packed last-dim size (in bytes / uint8 elements) for an NVFP4 KV cache.

    Mirrors vLLM's ``vllm.utils.torch_utils.nvfp4_kv_cache_full_dim``:
    each head packs ``head_size // 2`` bytes of fp4 data (2 fp4 values per byte)
    plus ``head_size // 16`` bytes of fp8 block scales (1 scale per 16 elements).
    """
    return head_size // 2 + head_size // 16


def _warn_nvfp4_unsupported_framework(dtype_str: Optional[str], framework: str) -> None:
    """Warn if NVFP4 KV cache is requested from a framework whose FlexKV adapter
    has not yet implemented physical KV layout discovery.

    The vLLM adapter asks the selected attention backend for its actual cache
    shape and mirrors the returned physical head count and width.  Until each
    framework exposes and verifies equivalent layout metadata, only warn here
    rather than silently produce a byte-misaligned CPU mirror.
    """
    if not _is_nvfp4_dtype_str(dtype_str):
        return
    # TODO(nvfp4): query and verify the framework's actual physical KV cache
    # shape, then populate ModelConfig.num_kv_heads/head_size from that shape.
    logger.warning(
        f"[FlexKV {framework}] kv_cache_dtype='{dtype_str}' (NVFP4) requested, but "
        f"the {framework} FlexKV adapter does NOT yet discover the physical "
        f"KV cache shape. The CPU/SSD mirror may be byte-misaligned with the "
        f"packed GPU tensor -> offload/reload correctness is NOT guaranteed. "
        f"NVFP4 is currently verified only through the vLLM adapter. "
        f"See TODO(nvfp4) in flexkv/integration/config.py."
    )


def _dsv4_swa_padded_bytes_per_token(swa_page_size: int,
                                     logical_bytes_per_token: int = 584) -> int:
    """Effective per-token byte width of the DSv4 SWA GPU buffer, INCLUDING the
    576-byte page-alignment padding that DeepSeekV4SingleKVPool.create_buffer
    applies.

    The GPU SWA buffer stores each page as
    ``bytes_per_page_padded = ceil_div(swa_page_size * 584, 576) * 576`` and the
    connector registers ``head_size = bytes_per_page_padded / swa_page_size``.
    For swa_page_size=256 this is 149760/256 = 585 (584 logical + 1B/token of
    spread padding). The FlexKV host SWA pool must use the SAME width so byte
    offsets line up with the GPU buffer stride. Requires the padded page bytes
    to divide evenly by swa_page_size (holds for typical DSv4 configs); raises
    otherwise so a mismatch fails loudly rather than shearing SWA KV silently.
    """
    non_padded = swa_page_size * logical_bytes_per_token
    padded = ((non_padded + 576 - 1) // 576) * 576
    if padded % swa_page_size != 0:
        raise ValueError(
            f"DSv4 SWA padded page bytes {padded} not divisible by "
            f"swa_page_size {swa_page_size}; cannot derive a per-token byte "
            f"width. Check swa_page_size / 576-alignment constants."
        )
    return padded // swa_page_size


@dataclass(frozen=True)
class VllmKVGroup:
    """The vLLM KV cache group FlexKV stores.

    ``cache_layer_names`` are all of its vLLM cache layers. A group whose
    layers keep pages of different sizes (DeepSeek-V4.1: compressed KV and
    indexer K at two compression ratios) is stored as
    ``ModelConfig.layer_groups``: ``group_layer_names[g]`` are the caches of
    layer group ``g``, and FlexKV layer ``i`` holds the caches of one model
    layer, named ``layer_names[i]`` after its attention cache, the name vLLM's
    attention waits on with ``wait_for_layer_load``. ``kv_shared_across_ranks``
    says every TP rank holds the same pages of the group. ``swa`` are the
    sliding-window groups a hit restores with it.
    """
    group_id: int
    cache_layer_names: Tuple[str, ...]
    num_blocks: int = 0
    layer_names: Tuple[str, ...] = ()
    group_layer_names: Tuple[Tuple[str, ...], ...] = ()
    kv_shared_across_ranks: bool = False
    swa: Optional["VllmSWAGroups"] = None


@dataclass(frozen=True)
class VllmSWAGroups:
    """Prefix-cacheable vLLM sliding-window KV cache groups (DeepSeek-V4.1
    without SWA bounded replay). A hit ending at token ``t`` needs each
    group's ``window_blocks`` blocks before ``t``; FlexKV snapshots them at a
    prompt's or an answer's end as pages, and at multiples of ``interval``.
    All groups share one block id space, and a block
    is one opaque ``block_bytes`` run in each region of the cache: the whole
    block of a block-outermost cache, or each layer region of a
    layer-outermost one, whose bytes ``region_layer_names``' views start. A
    layer-wise load lands region ``r`` with FlexKV layer ``r``, which the
    caches in it (``layer_regions``) wait for."""
    group_ids: Tuple[int, ...]
    block_size: int
    window_blocks: int
    block_bytes: int
    region_layer_names: Tuple[str, ...]
    layer_regions: Tuple[Tuple[str, int], ...] = ()
    interval: int = 0

    @property
    def window_tokens(self) -> int:
        return self.block_size * self.window_blocks

    @property
    def pages(self) -> int:
        return self.window_blocks * len(self.group_ids)

    def slot_mapping(self, block_ids: Sequence[Sequence[int]], end: int,
                     tokens_per_block: int, null_block: int) -> Optional[np.ndarray]:
        """The pages of a snapshot of the window before token ``end``, every
        group's blocks in turn, as a slot mapping in blocks of
        ``tokens_per_block``; None unless vLLM still holds them all."""
        stop = end // self.block_size
        ids = [b for g in self.group_ids
               for b in block_ids[g][max(stop - self.window_blocks, 0):stop]]
        if len(ids) != self.pages or null_block in ids:
            return None
        return np.array(ids, dtype=np.int64).repeat(tokens_per_block) * tokens_per_block


def _vllm_sliding_window(group) -> Optional[Tuple[int, int]]:
    """The block size and window of a vLLM sliding-window KV cache group."""
    params = getattr(getattr(group, "manager_config", None), "params", None)
    if params is not None:
        from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

        if isinstance(params, SlidingWindowManager.Params):
            return group.block_size, params.sliding_window
        return None
    if getattr(group, "kv_cache_spec", None) is None:
        return None
    from vllm.v1.kv_cache_interface import SlidingWindowSpec  # vLLM <= 0.34.0

    shapes = {(spec.block_size, spec.sliding_window)
              if isinstance(spec, SlidingWindowSpec) else None
              for spec in _vllm_layer_specs(group)}
    return shapes.pop() if len(shapes) == 1 else None


def vllm_swa_group_ids(kv_cache_config: "KVCacheConfig") -> Tuple[int, ...]:
    """The prefix-cacheable vLLM sliding-window KV cache groups FlexKV
    snapshots with the group it stores (DeepSeek-V4.1 without SWA bounded
    replay)."""
    groups = kv_cache_config.kv_cache_groups
    if len(groups) == 1:
        return ()
    return tuple(g for g in kv_cache_config.prefix_cacheable_group_ids
                 if _vllm_sliding_window(groups[g]))


def vllm_transfer_group_id(kv_cache_config: "KVCacheConfig") -> int:
    """The one vLLM KV cache group FlexKV stores: the only group, or with the
    hybrid KV cache manager the only prefix-cacheable one besides
    sliding-window ones. DeepSeek-V4.1's sliding-window and compressor-state
    groups are rebuilt by vLLM's SWA bounded replay after a prefix hit, so
    they need no store."""
    groups = kv_cache_config.kv_cache_groups
    if len(groups) == 1:
        return 0
    swa = vllm_swa_group_ids(kv_cache_config)
    cacheable = [g for g in kv_cache_config.prefix_cacheable_group_ids if g not in swa]
    if len(cacheable) != 1:
        raise ValueError(
            "FlexKV stores one prefix-cacheable vLLM KV cache group besides "
            f"sliding-window ones, but this model has {len(cacheable)} of "
            f"{len(groups)} groups; run vLLM with --disable-hybrid-kv-cache-manager")
    return cacheable[0]


def _vllm_layer_specs(group) -> list:
    """The KV cache specs of a vLLM KV cache group's layers."""
    specs = getattr(group, "kv_cache_specs", None)
    if specs is not None:
        return list(specs.values())
    from vllm.v1.kv_cache_interface import iter_layer_specs  # vLLM <= 0.34.0

    return list(iter_layer_specs(group.kv_cache_spec))


def _vllm_page_bytes(kv_cache_config: "KVCacheConfig") -> dict:
    """Bytes of one block of every vLLM cache layer, padding included."""
    layout = getattr(kv_cache_config, "kv_cache_layout", None)
    if layout is None:
        return {}
    from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

    block_outermost = VllmKVCacheLayout[layout].is_block_outermost
    pages = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        page = tensor.layer_stride if block_outermost else tensor.block_stride
        pages.update(dict.fromkeys(tensor.layers, page))
    return pages


@dataclass
class FlexKVConfig:
    enable_flexkv: bool = True

    #base config
    server_recv_port: str = ""

    gpu_register_port: str = ""

    # cache config
    cache_config: CacheConfig = field(default_factory=CacheConfig)

    # model config
    model_config: ModelConfig = field(default_factory=ModelConfig)

    # user configKV/flexkv/transfer/worker.py", line 1303, in _transfer_impl
    user_config: UserConfig = field(default_factory=UserConfig)

    # vLLM only: the KV cache group FlexKV stores (set from KVCacheConfig)
    vllm_kv_group: Optional[VllmKVGroup] = None

    def __post_init__(self):
        if self.server_recv_port == "":
            self.server_recv_port = GLOBAL_CONFIG_FROM_ENV.server_recv_port
        if self.gpu_register_port == "":
            self.gpu_register_port = self.server_recv_port + "_gpu_register"

    @staticmethod
    def resolve_sglang_dp(server_args: object) -> Tuple[int, bool]:
        """Return ``(dp_size, enable_dp_attention)`` in FlexKV's legacy meaning.

        Newer SGLang spells DP attention ``--attn-dp-size N``, which resolves
        to ``attn_dp_size=N, dp_size=1, enable_dp_attention=False``. Older
        SGLang spells it ``--dp-size N --enable-dp-attention``. FlexKV treats
        both as N DP shards with DP attention enabled. SGLang does not run DP
        attention inside replicas, so at most one of the two widths is > 1.
        """
        dp_size = max(1, int(getattr(server_args, "dp_size", 1) or 1))
        attn_dp_size = max(1, int(getattr(server_args, "attn_dp_size", 1) or 1))
        if attn_dp_size > 1:
            if dp_size > 1:
                raise ValueError(
                    "[FlexKV SGLang] dp_size and attn_dp_size cannot both be > 1 "
                    f"(dp_size={dp_size}, attn_dp_size={attn_dp_size})")
            return attn_dp_size, True
        return dp_size, bool(getattr(server_args, "enable_dp_attention", False))

    @staticmethod
    def get_sglang_node_local_dp_size(
        server_args: object,
    ) -> Optional[int]:
        """Return a safe node-local DP width for SGLang DP Attention.

        SGLang validates the composite TP/CP dimensions and assigns contiguous
        DP groups. With ``pp_size == 1``, groups are node-local exactly when
        ``dp_size`` is evenly divisible by ``nnodes``.

        ``None`` keeps the existing cross-node TP/PP topology unchanged.
        """
        dp_size, enable_dp_attention = FlexKVConfig.resolve_sglang_dp(server_args)
        pp_size = max(1, int(getattr(server_args, "pp_size", 1)))
        nnodes = max(1, int(getattr(server_args, "nnodes", 1)))

        if (
            not enable_dp_attention
            or dp_size == 1
            or nnodes == 1
            or pp_size != 1
            or dp_size % nnodes != 0
        ):
            return None
        return dp_size // nnodes

    def _resolve_dtype(
        self,
        framework_dtype_str: Optional[str],
        fallback_dtype: torch.dtype,
    ) -> None:
        """Resolve KV cache dtype with unified priority logic.

        Priority:
          1. User env-var / config (``user_config.kv_cache_dtype``) — highest
          2. Framework-reported dtype (``framework_dtype_str``, e.g. from
             sglang ``--kv-cache-dtype`` or vllm ``cache_dtype``)
          3. ``fallback_dtype`` — model weight dtype or hardcoded default

        Args:
            framework_dtype_str: dtype string from framework config (None or
                ``"auto"`` means not explicitly set).
            fallback_dtype: dtype to use when nothing else is available
                (typically model weight dtype).
        """
        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp8": torch.float8_e4m3fn,
            "float8": torch.float8_e4m3fn,
            "e4m3": torch.float8_e4m3fn,
            "fp8_e4m3": torch.float8_e4m3fn,
            # NVFP4: vLLM stores the packed fp4 data + fp8 block scales in a
            # single uint8 tensor, so FlexKV mirrors it as a 1-byte-per-element
            # buffer. The packed per-head element count is folded into head_size
            # elsewhere (see ``nvfp4_kv_cache_full_dim`` /
            # ``post_init_from_vllm_config``).
            "nvfp4": torch.uint8,
            "fp4": torch.uint8,
            "e2m1": torch.uint8,
            "fp4_e2m1": torch.uint8,
        }

        def _parse(s: str) -> torch.dtype:
            return dtype_map.get(s.lower(), torch.bfloat16)

        user_dtype_str = self.user_config.kv_cache_dtype

        # --- Priority 1: user explicit override ---
        if user_dtype_str is not None:
            resolved = _parse(user_dtype_str)
            self.model_config.dtype = resolved
            logger.info(f"[FlexKV] Using kv_cache_dtype from user_config: '{user_dtype_str}' -> {resolved}")
            return

        # --- Priority 2: framework config ---
        if framework_dtype_str is not None and framework_dtype_str != "auto":
            resolved = _parse(framework_dtype_str)
            self.model_config.dtype = resolved
            logger.info(f"[FlexKV] Using kv_cache_dtype from framework config: '{framework_dtype_str}' -> {resolved}")
            return

        # --- Priority 3: fallback ---
        self.model_config.dtype = fallback_dtype
        logger.warning(
            f"[FlexKV] No kv_cache_dtype from user/framework config, "
            f"falling back to {fallback_dtype}. "
            f"Set FLEXKV_KV_CACHE_DTYPE env var or pass --kv-cache-dtype to be explicit."
        )

    @classmethod
    def from_env(cls) -> 'FlexKVConfig':
        enable_flexkv = bool(int(os.getenv('ENABLE_FLEXKV', 1)))
        config_file_path = os.getenv('FLEXKV_CONFIG_PATH', None)
        if config_file_path is None:
            logger.info("No flexkv config file provided, please set FLEXKV_CONFIG_PATH environment variable.")
            logger.info("Loading flexkv config from environment variables.")
            user_config = load_user_config_from_env()
            return cls(enable_flexkv=enable_flexkv,
                       user_config=user_config)
        else:
            logger.info(f"Loading flexkv config from file: {config_file_path}")
            user_config = load_user_config_from_file(config_file_path)
            return cls(enable_flexkv=enable_flexkv,
                       user_config=user_config)

    def post_init_from_vllm_config(
        self,
        vllm_config: "VllmConfig",
        kv_cache_config: Optional["KVCacheConfig"] = None,
        ) -> RankInfo:
        parallel_config = vllm_config.parallel_config
        tp_rank = int(getattr(parallel_config, 'tensor_parallel_rank', 0))
        pp_rank = int(getattr(parallel_config, 'pipeline_parallel_rank', 0))
        dp_rank = _resolve_vllm_dp_rank(parallel_config)
        node_rank = int(getattr(parallel_config, 'node_rank', 0))
        self.cache_config.tokens_per_block = vllm_config.cache_config.block_size

        self.model_config.num_layers = vllm_config.model_config.get_num_layers(vllm_config.parallel_config)
        vllm_kv_cache_dtype = getattr(vllm_config.cache_config, 'cache_dtype', 'auto')
        self._resolve_dtype(
            framework_dtype_str=vllm_kv_cache_dtype if isinstance(vllm_kv_cache_dtype, str) else None,
            fallback_dtype=getattr(vllm_config.model_config, 'dtype', torch.bfloat16),
        )
        # kv_dim/num_kv_heads are derived from the physical tensor shape
        # (cache_shape ndim), not from framework MLA flags.
        self.model_config.tp_size = int(parallel_config.tensor_parallel_size)
        self.model_config.dp_size = _resolve_vllm_dp_size(parallel_config)
        self.model_config.pp_size = int(parallel_config.pipeline_parallel_size)
        # vLLM CP (context parallel) support: read cp_size from parallel_config.
        # Falls back to 1 if the attribute is not present (older vLLM versions).
        self.model_config.cp_size = max(1, int(getattr(parallel_config, 'context_parallel_size', 1)))
        self.model_config.attn_cp_size = self.model_config.cp_size
        self.model_config.nnodes = max(1, int(getattr(parallel_config, 'nnodes', 1)))

        effective_dtype_str = (
            self.user_config.kv_cache_dtype
            if self.user_config.kv_cache_dtype is not None
            else (vllm_kv_cache_dtype if isinstance(vllm_kv_cache_dtype, str) else None)
        )
        if vllm_config.model_config.is_deepseek_mla and _is_nvfp4_dtype_str(effective_dtype_str):
            logger.warning(
                "[FlexKV vllm] kv_cache_dtype='nvfp4' requested for a "
                "combined-KV model. vLLM MLA backends do NOT support nvfp4 "
                "KV cache now; if vLLM rejects this config, use fp8/fp8_ds_mla "
                "for MLA instead."
            )
        self._configure_kv_layout_from_vllm_backend(
            vllm_config, vllm_kv_cache_dtype, kv_cache_config)

        if self.model_config.pp_size > 1:
            from vllm.distributed.utils import get_pp_indices as vllm_get_pp_indices
            pp_start_layer, pp_end_layer = vllm_get_pp_indices(
                self.model_config.num_layers, pp_rank, self.model_config.pp_size
            )
        else:
            pp_start_layer = 0
            pp_end_layer = self.model_config.num_layers
        self.model_config.instance_num = int(GLOBAL_CONFIG_FROM_ENV.instance_num)
        instance_id = int(GLOBAL_CONFIG_FROM_ENV.instance_id)

        self.model_config.master_host = os.getenv("FLEXKV_MASTER_HOST", "localhost")
        self.model_config.master_ports = tuple(
            os.getenv("FLEXKV_MASTER_PORTS", "5556,5557,5558").split(",")
        )

        rank_info = RankInfo(
            model_config=self.model_config,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
            dp_rank=dp_rank,
            node_rank=node_rank,
            instance_id=instance_id,
            pp_start_layer=pp_start_layer,
            pp_end_layer=pp_end_layer,
            # LOCAL_RANK is only set for launchers that export it (e.g. ray or
            # torchrun).  The mp executor passes local_rank to the worker as a
            # constructor kwarg and does NOT export it, so this is -1 there and
            # RankInfo.__post_init__ falls back to deriving it from tp_rank.
            # FlexKVConnectorV1Impl overrides it with get_world_group().local_rank
            # on the worker side; do not rely on this value being correct.
            local_rank=int(os.environ.get('LOCAL_RANK', -1)),
        )

        update_default_config_from_user_config(rank_info, self.cache_config, self.user_config)
        self.server_recv_port = GLOBAL_CONFIG_FROM_ENV.server_recv_port
        self.gpu_register_port = self.server_recv_port + "_gpu_register"
        if GLOBAL_CONFIG_FROM_ENV.dp_direct:
            # Each DP rank has its own TransferEngine and so its own registration endpoint.
            self.gpu_register_port += f"_dp{rank_info.dp_client_id}"

        logger.info(f"[FlexKV vllm] {self.model_config}, {rank_info}")

        # Freeze model_config — no further mutations allowed
        self.model_config.freeze()
        return rank_info

    def _configure_kv_layout_from_vllm_backend(
        self,
        vllm_config: "VllmConfig",
        vllm_kv_cache_dtype: str,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ) -> None:
        """Populate FlexKV's storage layout from vLLM's physical cache shape.

        The backend reports the tensor shape for one TP rank.  FlexKV preserves
        its physical head count and width, then scales non-MLA head counts by TP
        so the CPU/SSD layout contains one contiguous slice for every rank.  MLA
        heads are replicated and remain a single implicit head.  This handles
        MLA 3D caches, packed 4D caches, and legacy split-K/V 5D caches,
        including replicated GQA heads and FlashInfer's NVFP4 ``2 * H`` axis.

        Args:
            vllm_config (VllmConfig): the vLLM config to read the backend from.
            vllm_kv_cache_dtype (str): vLLM's ``cache_config.cache_dtype``.

        Raises:
            ValueError: if the backend returns an unsupported cache shape.
        """
        if kv_cache_config is not None:
            self._configure_kv_layout_from_vllm_cache_config(kv_cache_config)
            return

        from vllm.distributed.kv_transfer.kv_connector.utils import (
            get_current_attn_backend,
        )
        from vllm.config import set_current_vllm_config

        requested_num_heads_per_rank = vllm_config.model_config.get_num_kv_heads(vllm_config.parallel_config)
        requested_head_size = vllm_config.model_config.get_head_size()

        with set_current_vllm_config(vllm_config): # for old vllm
            cache_shape = get_current_attn_backend(vllm_config).get_kv_cache_shape(
                1,
                self.cache_config.tokens_per_block,
                requested_num_heads_per_rank,
                requested_head_size,
                vllm_kv_cache_dtype,
            )

        # ┌──────────────────────────────────────────────────────────────────────────┐
        # │ kv_dim / num_kv_heads Orthogonal Assignment Table                        │
        # │                                                                          │
        # │ Scenario      │ kv_dim │ num_kv_heads │ Cross-rank │ Type                │
        # │               │        │              │  shared   │                     │
        # │ ──────────────┼────────┼──────────────┼───────────┼───────────────────── │
        # │ MLA           │   1    │      1       │    Yes    │ K/V combined + 1 head│
        # │ packed MHA    │   1    │      H       │    No     │ K/V combined + H heads│
        # │ plain MHA     │   2    │      H       │    No     │ K/V separate + H heads│
        # │                                                                          │
        # │ kv_dim: 1 = single KV region (K/V combined), 2 = K/V separated          │
        # │ num_kv_heads: 1 = shared across ranks (TP does not split heads),         │
        # │               >1 = per-rank independent (TP splits heads)                │
        # └──────────────────────────────────────────────────────────────────────────┘
        # Derive kv_dim/num_kv_heads from the physical tensor shape, not from
        # framework MLA flags.
        if len(cache_shape) == 3:
            # 3D: combined kv_buffer, single head (MLA, etc.)
            physical_num_heads_per_rank = 1
            physical_head_size = cache_shape[2]
            kv_dim = 1
        elif len(cache_shape) == 4:
            # packed MHA: K/V combined + multi head (kv_dim=1, num_kv_heads=H).
            # Standard packed K/V: (num_blocks, num_kv_heads, block_size, 2 * head_size).
            # FlashInfer NVFP4: (num_blocks, 2 * num_kv_heads, block_size, packed_head_size).
            # packed_head_size = head_size // 2 + head_size // 16.
            physical_num_heads_per_rank = cache_shape[1]
            physical_head_size = cache_shape[3]
            kv_dim = 1
        elif len(cache_shape) == 5:
            # plain MHA: K/V separate + multi head (kv_dim=2, num_kv_heads=H).
            # Standard split K/V: the K/V axis is dimension 0 or 1 and the
            # last dimension is head_size. NVFP4 uses the same layout type,
            # but the last dimension is packed_head_size.
            if cache_shape[0] != 2 and cache_shape[1] != 2: # for LAYERFIRST or LAYERBLOCK
                raise ValueError(
                    "Unsupported split-K/V vLLM cache shape: expected a "
                    f"K/V axis of size 2, got shape={cache_shape}"
                )
            physical_num_heads_per_rank = cache_shape[3]
            physical_head_size = cache_shape[4]
            kv_dim = 2
        else:
            raise ValueError(
                "Unsupported vLLM KV cache shape: expected 3, 4 or 5 "
                f"dimensions, got shape={cache_shape}"
            )

        self.model_config.num_kv_heads = physical_num_heads_per_rank
        # Combined-KV models (3D, kv_dim=1) use a single head shared across
        # ranks; multi-head backends (packed/plain MHA) scale by tp_size so
        # the CPU/SSD layout holds one contiguous slice per TP rank.
        if len(cache_shape) != 3:
            self.model_config.num_kv_heads *= self.model_config.tp_size
        self.model_config.head_size = physical_head_size
        self.model_config.kv_dim = kv_dim
        logger.info(
            f"[FlexKV vllm] physical KV layout from backend: "
            f"shape={cache_shape}, "
            f"num_kv_heads_per_rank={physical_num_heads_per_rank}, "
            f"total_storage_heads={self.model_config.num_kv_heads}, "
            f"head_size={physical_head_size}, kv_dim={kv_dim}"
        )

    def _configure_kv_layout_from_vllm_cache_config(
        self,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        """Populate the packed storage layout from vLLM resolved KV specs."""
        from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec

        group_id = vllm_transfer_group_id(kv_cache_config)
        group = kv_cache_config.kv_cache_groups[group_id]
        self.vllm_kv_group = VllmKVGroup(
            group_id, tuple(group.layer_names), kv_cache_config.num_blocks)
        pages = _vllm_page_bytes(kv_cache_config)
        if len({pages.get(name) for name in group.layer_names}) > 1:
            self._configure_vllm_layer_groups(kv_cache_config, group_id, pages)
            self._configure_vllm_swa_groups(kv_cache_config)
            return

        layouts = set()
        for spec in _vllm_layer_specs(group):
            if not isinstance(spec, AttentionSpec):
                raise ValueError(
                    "FlexKV only supports attention KV cache specs; got "
                    f"{type(spec).__name__}"
                )
            if spec.tokens_per_state != 1:
                raise ValueError(
                    "FlexKV does not support compressed vLLM KV states; "
                    f"tokens_per_state={spec.tokens_per_state}"
                )
            if (
                spec.page_size_padded is not None
                and spec.page_size_padded != spec.unpadded_page_size_bytes
            ):
                raise ValueError(
                    "FlexKV does not support padded vLLM KV pages; "
                    f"page_size_padded={spec.page_size_padded}, "
                    f"unpadded={spec.unpadded_page_size_bytes}"
                )

            element_size = torch.empty((), dtype=spec.dtype).element_size()
            if spec.state_content_size_bytes % element_size != 0:
                raise ValueError(
                    "vLLM KV state byte width is not divisible by its "
                    f"dtype size: bytes={spec.state_content_size_bytes}, "
                    f"dtype={spec.dtype}"
                )
            layouts.add(
                (
                    spec.num_heads,
                    spec.state_content_size_bytes // element_size,
                    spec.dtype,
                    spec.block_size,
                    isinstance(spec, MLAAttentionSpec),
                )
            )

        if len(layouts) != 1:
            raise ValueError(
                "FlexKV requires one uniform vLLM attention storage layout; "
                f"got {sorted(map(str, layouts))}"
            )

        physical_num_heads_per_rank, physical_head_size, dtype, block_size, kv_shared_across_ranks = layouts.pop()
        if block_size != self.cache_config.tokens_per_block:
            raise ValueError(
                "vLLM KV spec block size disagrees with cache config: "
                f"spec={block_size}, config={self.cache_config.tokens_per_block}"
            )
        if dtype != self.model_config.dtype:
            raise ValueError(
                "vLLM resolved KV dtype disagrees with FlexKV dtype: "
                f"spec={dtype}, flexkv={self.model_config.dtype}"
            )

        self.model_config.num_kv_heads = physical_num_heads_per_rank
        if not kv_shared_across_ranks:
            self.model_config.num_kv_heads *= self.model_config.tp_size
        self.model_config.head_size = physical_head_size
        # vLLM standardized [B, H, N, C] layout packs K/V in C.
        self.model_config.kv_dim = 1
        logger.info(
            f"[FlexKV vllm] physical KV layout from KVCacheConfig: "
            f"num_kv_heads_per_rank={physical_num_heads_per_rank}, "
            f"total_storage_heads={self.model_config.num_kv_heads}, "
            f"head_size={physical_head_size}, kv_dim=1, dtype={dtype}"
        )
        self._configure_vllm_swa_groups(kv_cache_config)

    def _configure_vllm_swa_groups(self, kv_cache_config: "KVCacheConfig") -> None:
        """Snapshot vLLM's sliding-window groups at prompt and answer ends, and
        at multiples of vLLM's prefix_cache_retention_interval, in an SWA pool
        whose slot holds every group's window blocks. A block is one opaque
        page per region of the cache that only its group uses: the whole
        block when blocks are outermost, each layer region when layers are,
        the groups' layers sharing the regions from the first."""
        group_ids = vllm_swa_group_ids(kv_cache_config)
        if not group_ids:
            return

        from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

        groups = [kv_cache_config.kv_cache_groups[g] for g in group_ids]
        shapes = {_vllm_sliding_window(g) for g in groups}
        tokens_per_block = self.cache_config.tokens_per_block
        layout = (VllmKVCacheLayout[kv_cache_config.kv_cache_layout]
                  if kv_cache_config.kv_cache_layout is not None else None)
        names = {name for g in groups for name in g.layer_names}
        tensors = kv_cache_config.kv_cache_tensors
        swa_tensors = [t for t in tensors if t.layers[0] in names]
        regions: Tuple[str, ...] = ()
        layer_regions: Tuple[Tuple[str, int], ...] = ()
        if layout is not None and layout.is_block_outermost:
            if len({t.block_stride for t in tensors}) == 1:
                regions = tuple(t.layers[0] for t in swa_tensors if t.offset == 0)[:1]
                layer_regions = tuple((name, 0) for name in sorted(names))
        elif (layout is not None and layout.is_layer_compact and layout.is_block_compact
                and len(swa_tensors) == len(groups) and all(t.offset == 0 for t in swa_tensors)
                and len({t.block_stride for t in swa_tensors}) == 1
                and max(len(t.layers) for t in swa_tensors)
                <= len(self.vllm_kv_group.cache_layer_names)):
            regions = tuple(max((t.layers for t in swa_tensors), key=len))
            layer_regions = tuple((name, i) for t in swa_tensors for i, name in enumerate(t.layers))
        if len(shapes) != 1 or not regions:
            raise NotImplementedError(
                "FlexKV snapshots vLLM sliding-window groups of one block size "
                "and window in a KV cache whose blocks or layers are outermost; "
                f"got {sorted(shapes)}, layout {kv_cache_config.kv_cache_layout}. "
                "Otherwise run vLLM with --disable-hybrid-kv-cache-manager")
        ((block_size, window),) = shapes
        block_bytes = swa_tensors[0].block_stride
        if tokens_per_block % block_size or block_bytes % tokens_per_block:
            raise NotImplementedError(
                f"FlexKV blocks of {tokens_per_block} tokens cannot hold vLLM "
                f"sliding-window blocks of {block_size} tokens and {block_bytes} B")
        retention = getattr(kv_cache_config, "prefix_cache_retention_interval", 0)
        interval = tokens_per_block if retention is None else retention
        swa = VllmSWAGroups(tuple(group_ids), block_size,
                            -(-(window - 1) // block_size), block_bytes, regions, layer_regions, interval)
        capacities = self.user_config.swa or {}
        if capacities.get("num_remote_slots", 0):
            raise NotImplementedError(
                "FlexKV snapshots vLLM sliding-window groups in the CPU and SSD tiers only")
        num_slots = capacities.get("num_cpu_slots", SWAPoolConfig.num_slots)
        self.cache_config.swa = SWAPoolConfig(
            enabled=True,
            num_slots=num_slots,
            num_ssd_slots=capacities.get(
                "num_ssd_slots", num_slots if self.user_config.ssd_cache_gb > 0 else 0),
            num_swa_layers=len(regions),
            bytes_per_token_per_layer=block_bytes // tokens_per_block,
            window_blocks=1,
            pages_per_slot=swa.pages,
        )
        self.cache_config.enable_swa_transfer = True
        self.vllm_kv_group = replace(self.vllm_kv_group, swa=swa)
        logger.info(
            f"[FlexKV vllm] snapshotting {len(group_ids)} sliding-window groups "
            f"{list(group_ids)}: {swa.window_blocks} blocks of {block_size} "
            f"tokens each ({swa.pages} pages of {block_bytes} B per snapshot), "
            f"{num_slots} CPU snapshots, interval {interval}")

    def _configure_vllm_layer_groups(
        self,
        kv_cache_config: "KVCacheConfig",
        group_id: int,
        pages: dict,
    ) -> None:
        """Store a vLLM KV cache group whose layers keep pages of different
        sizes, e.g. DeepSeek-V4.1's compressed KV and indexer K, as layer
        groups: one per vLLM KV cache tensor (its layers share one spec), each
        page one opaque row per block, padding included. FlexKV layer ``i`` is
        the ``i``-th model layer with caches in the group.

        A CPU/SSD block keeps one copy of a block's pages when every TP rank
        holds the same ones (vLLM's ``kv_tp_replicas``, or an MLA first layer),
        and one per rank otherwise. Of the group's specs only the first layer's
        decides, as the scheduler KVCacheConfig of vLLM <= 0.34.0 keeps no
        other, so both sides agree; the workers, which see every spec, refuse a group whose
        first layer is MLA while other caches differ across ranks.
        """
        from vllm.model_executor.models.utils import extract_layer_index
        from vllm.v1.kv_cache_interface import MLAAttentionSpec

        group = kv_cache_config.kv_cache_groups[group_id]
        specs = _vllm_layer_specs(group)
        first_spec = specs[0]
        replicated = (
            getattr(kv_cache_config, "kv_tp_replicas", 1) >= self.model_config.tp_size)
        kv_shared_across_ranks = replicated or isinstance(first_spec, MLAAttentionSpec)
        if kv_shared_across_ranks and not replicated and not all(
                isinstance(spec, MLAAttentionSpec) for spec in specs):
            raise ValueError(
                "FlexKV keeps one copy for every TP rank of a vLLM KV cache group "
                "whose first layer is MLA, the only layer the scheduler sees, but "
                "this group also has caches that differ across TP ranks")
        if self.model_config.pp_size != 1:
            raise ValueError(
                "FlexKV stores a vLLM KV cache group with mixed page sizes only "
                "with pipeline_parallel_size=1")

        # A model layer is named after its shortest cache name, the attention
        # layer the others (e.g. ``<attn>.indexer.k_cache``) hang off.
        layer_of = {}
        model_layers = {}
        layer_names = []
        for name in group.layer_names:
            model_layer = extract_layer_index(name)
            if model_layer not in model_layers:
                model_layers[model_layer] = len(layer_names)
                layer_names.append(name)
            index = model_layers[model_layer]
            if len(name) < len(layer_names[index]):
                layer_names[index] = name
            layer_of[name] = index

        tokens_per_block = first_spec.block_size
        layer_groups, group_layer_names = [], []
        for tensor in kv_cache_config.kv_cache_tensors:
            names = [name for name in tensor.layers if name in layer_of]
            if not names:
                continue
            layer_groups.append(LayerGroupSpec(
                num_layers=len(names),
                num_kv_heads=1,
                head_size=pages[names[0]],
                layer_indices=[layer_of[name] for name in names],
                dtype=torch.uint8,
                compress_ratio=tokens_per_block,
            ))
            group_layer_names.append(tuple(names))

        self.cache_config.tokens_per_block = tokens_per_block
        self.model_config.num_layers = len(layer_names)
        self.model_config.num_kv_heads = 1 if kv_shared_across_ranks else (
            getattr(first_spec, "num_heads", 1) * self.model_config.tp_size)
        self.model_config.head_size = layer_groups[0].head_size
        self.model_config.kv_dim = 1
        self.model_config.dtype = torch.uint8
        self.model_config.layer_groups = layer_groups
        self.vllm_kv_group = VllmKVGroup(
            group_id, tuple(group.layer_names), kv_cache_config.num_blocks,
            tuple(layer_names), tuple(group_layer_names), kv_shared_across_ranks)
        logger.info(
            f"[FlexKV vllm] KV cache group {group_id} as {len(layer_groups)} "
            f"layer groups over {len(layer_names)} layers, tokens_per_block="
            f"{tokens_per_block}, page bytes "
            f"{[g.head_size for g in layer_groups]}, "
            f"{self.model_config.host_rank_copies} host copies per block "
            f"(kv_shared_across_ranks={kv_shared_across_ranks}), "
            f"layers {layer_names}"
        )

    def post_init_from_sglang_config(
        self,
        sglang_config,
        server_args,
        page_size: int = 64,
        tp_rank: int = 0,
        pp_rank: int = 0,
        dp_rank: int = 0,
        attn_cp_rank: int = 0,
    ) -> RankInfo:
        """Populate ``self.model_config`` / ``self.cache_config`` from a
        sglang ModelConfig + ServerArgs and return the per-worker
        ``RankInfo``.

        See :meth:`post_init_from_vllm_config` for the rationale behind
        returning ``RankInfo`` instead of writing it to ``self``.

        Args:
            sglang_config: sglang.srt.configs.model_config.ModelConfig-like object
            server_args: sglang ServerArgs — source of tp_size, dp_size,
                nnodes, node_rank, enable_dp_attention, attn_cp_size,
                kv_cache_dtype,
                dist_init_addr
            page_size: KV block size (tokens per block) used by sglang
            tp_rank: physical tensor parallel rank (runtime, from process group)
            pp_rank: pipeline parallel rank (runtime, from process group)
            dp_rank: logical DP shard index for this worker.
                - plain DP (``enable_dp_attention=False``): the regular
                  ``dp_rank`` passed to the scheduler process (0, 1, …).
                - DP Attention (``enable_dp_attention=True``): auto-derived
                  from ``tp_rank`` via the same decomposition sglang uses
                  in ``compute_dp_attention_world_info``.  The caller may
                  pass ``None`` or 0; it will be overridden.
                In both cases this value is stored directly as
                ``RankInfo.dp_rank`` and ``ModelConfig.dp_size`` is set
                to the true ``sglang_dp_size`` so that
                ``dp_client_id = instance_id * dp_size + dp_rank`` is
                globally unique across all DP shards and instances.
            attn_cp_rank: sglang's ``attn_cp_rank`` — attention-level context
                parallel rank within the CP group.
        """
        # sglang uses attn_cp_rank; map to FlexKV's generic cp_rank here so
        # the rest of the function and all downstream code stays framework-agnostic.
        cp_rank = attn_cp_rank
        # Extract parallelism params from server_args
        sglang_tp_size = int(server_args.tp_size)  # raw sglang tp_size (composite)
        pp_size = int(server_args.pp_size)
        # Accepts both `--attn-dp-size N` and legacy `--dp-size N --enable-dp-attention`.
        sglang_dp_size, enable_dp_attention = self.resolve_sglang_dp(server_args)
        nnodes = server_args.nnodes
        node_rank = server_args.node_rank
        attn_cp_size = int(getattr(server_args, 'attn_cp_size', 1))
        kv_cache_dtype = getattr(server_args, 'kv_cache_dtype', None)
        local_dp_size = self.get_sglang_node_local_dp_size(server_args)

        if dp_rank is None and GLOBAL_CONFIG_FROM_ENV.enable_radixshmem and sglang_dp_size > 1:
            raise ValueError(
                "[FlexKV SGLang] radix_shmem with dp_size > 1 needs the scheduler's "
                "dp_rank; got None")
        dp_rank = 0 if dp_rank is None else int(dp_rank)
        cp_rank = 0 if cp_rank is None else int(cp_rank)
        if local_dp_size is not None:
            logger.info(
                "[FlexKV SGLang] Enabling node-local DP (one FlexKV instance per "
                "node): global_dp_size=%d, local_dp_size=%d, node_rank=%d",
                sglang_dp_size,
                local_dp_size,
                int(node_rank),
            )
        elif enable_dp_attention and sglang_dp_size > 1 and int(nnodes) > 1:
            logger.warning(
                "[FlexKV SGLang] Node-local DP is not available for this DP/PP "
                "placement; preserving the legacy cross-node path."
            )

        attn_dp_size = sglang_dp_size if enable_dp_attention else 1
        attn_tp_size = max(1, sglang_tp_size // (attn_dp_size * attn_cp_size))
        # attn_tp_rank: derived from physical tp_rank
        attn_tp_rank = int(tp_rank) % attn_tp_size

        if enable_dp_attention:
            # sglang's _flexkv_factory passes dp_rank=None (the factory does
            # not carry dp_rank on TreeCacheBuildContext).  Derive it from
            # tp_rank using the same formula as compute_dp_attention_world_info.
            dp_rank = int(tp_rank) // (attn_tp_size * attn_cp_size)

        # cache config: use page_size as tokens_per_block so that FlexKV's
        # CPU radix tree manages blocks at page granularity, ensuring that
        # hash generation, matching, insertion and eviction are all page-aligned.
        self.cache_config.tokens_per_block = page_size

        self.model_config.num_layers = int(getattr(sglang_config, "num_hidden_layers", 0))

        # Derive kv_dim from the physical KV buffer layout, not from
        # AttentionArch.MLA. Models with qk_nope_head_dim (MLA, etc.)
        # use a combined kv_buffer (K/V latent, no separate V) → kv_dim=1.
        # Plain MHA models (Llama, Qwen, etc.) lack qk_nope_head_dim and use
        # separate k_buffer/v_buffer → kv_dim=2.
        is_dsv4 = _is_sglang_dsv4(sglang_config)
        has_combined_kv = is_dsv4 or hasattr(sglang_config, "qk_nope_head_dim")

        if has_combined_kv:
            # Combined kv_buffer: K/V latent stored in a single buffer.
            # MLA with kv_lora_rank uses kv_lora_rank + qk_rope_head_dim;
            kv_lora_rank = int(getattr(sglang_config, "kv_lora_rank", 0))
            qk_rope_head_dim = int(getattr(sglang_config, "qk_rope_head_dim", 0))
            if is_dsv4:
                combined_head_size = int(sglang_config.qk_nope_head_dim) + qk_rope_head_dim
            elif kv_lora_rank > 0:
                # MLA (DeepSeek V2/V3, etc.)
                combined_head_size = kv_lora_rank + qk_rope_head_dim
            else:
                # MLA without kv_lora_rank: nope + rope
                qk_nope_head_dim = int(getattr(sglang_config, "qk_nope_head_dim", 0))
                combined_head_size = qk_nope_head_dim + qk_rope_head_dim
            self.model_config.num_kv_heads = 1
            self.model_config.head_size = int(combined_head_size)
            self.model_config.kv_dim = 1
        else:
            # Plain MHA: separate k_buffer / v_buffer.
            if hasattr(sglang_config, "get_total_num_kv_heads"):
                try:
                    self.model_config.num_kv_heads = int(sglang_config.get_total_num_kv_heads())
                except Exception:
                    self.model_config.num_kv_heads = int(getattr(sglang_config, "num_key_value_heads", 0))
            elif hasattr(sglang_config, "get_num_kv_heads"):
                try:
                    per_rank = int(sglang_config.get_num_kv_heads(sglang_tp_size))
                    self.model_config.num_kv_heads = per_rank * sglang_tp_size
                except Exception:
                    self.model_config.num_kv_heads = int(getattr(sglang_config, "num_key_value_heads", 0))
            else:
                self.model_config.num_kv_heads = int(getattr(sglang_config, "num_key_value_heads", 0))
            self.model_config.head_size = int(getattr(sglang_config, "head_dim", 0))
            self.model_config.kv_dim = 2

        # Resolve KV cache dtype via unified priority logic.
        self._resolve_dtype(
            framework_dtype_str=kv_cache_dtype,
            fallback_dtype=getattr(sglang_config, "dtype", torch.bfloat16),
        )
        # NVFP4 packed head_size fold is only implemented/verified for vLLM.
        _warn_nvfp4_unsupported_framework(
            self.user_config.kv_cache_dtype
            if self.user_config.kv_cache_dtype is not None else kv_cache_dtype,
            framework="sglang",
        )

        # DSv4 registers its physical widths per group, not as an NSA latent.
        if (
            not is_dsv4
            and has_combined_kv
            and getattr(sglang_config, "index_head_dim", None) is not None
        ):
            kv_lora_rank = int(getattr(sglang_config, "kv_lora_rank", 0))
            qk_rope_head_dim = int(getattr(sglang_config, "qk_rope_head_dim", 0))
            if self.model_config.dtype == torch.float8_e4m3fn:
                assert kv_lora_rank % 128 == 0, (
                    f"kv_lora_rank {kv_lora_rank} must be multiple of 128 "
                    "for NSA FP8 KV cache layout"
                )
                self.model_config.head_size = int(
                    kv_lora_rank
                    + kv_lora_rank // 128 * 4
                    + qk_rope_head_dim * torch.bfloat16.itemsize
                )

        # kv_dim/num_kv_heads above are derived from the physical KV buffer
        # layout (qk_nope_head_dim presence), not from AttentionArch.MLA.

        # Fill FlexKV parallel config.
        #
        # model_config.tp_size = attn_tp_size (innermost TP dimension).
        #   - plain DP:       attn_tp_size == sglang_tp_size  (dp is orthogonal)
        #   - DP Attention:   attn_tp_size == sglang_tp_size / (dp_size * cp_size)
        #
        # model_config.dp_size = sglang_dp_size in BOTH modes.
        #   - plain DP:       each dp shard is an independent process; dp_size
        #                     is the true number of DP shards so that dp_client_id
        #                     = instance_id * dp_size + dp_rank is globally unique.
        #   - DP Attention:   attn_dp_size == sglang_dp_size; same formula applies.
        #
        # FlexKV does not distinguish between "plain DP" and "DP Attention" —
        # both are represented as dp_size > 1 with each shard owning its own
        # KVManager (identified by dp_client_id).  The difference is only in
        # how sglang derives dp_rank (scheduler arg vs attn_dp_rank from tp_rank).
        self.model_config.tp_size = int(attn_tp_size)
        self.model_config.dp_size = int(sglang_dp_size)
        self.model_config.cp_size = int(attn_cp_size)
        self.model_config.attn_cp_size = int(attn_cp_size)
        self.model_config.pp_size = int(pp_size)

        if pp_size > 1:
            from sglang.srt.distributed.utils import get_pp_indices as sglang_get_pp_indices
            pp_start_layer, pp_end_layer = sglang_get_pp_indices(
                self.model_config.num_layers, pp_rank, self.model_config.pp_size
            )
        else:
            pp_start_layer = 0
            pp_end_layer = self.model_config.num_layers
        self.model_config.enable_dp_attention = bool(enable_dp_attention)
        self.model_config.nnodes = max(1, int(nnodes))
        self.model_config.local_dp_size = local_dp_size
        _dist_init_addr = getattr(server_args, 'dist_init_addr', None)
        if _dist_init_addr and int(nnodes) > 1:
            self.model_config.master_host = _dist_init_addr.split(":")[0]
        else:
            self.model_config.master_host = os.getenv("FLEXKV_MASTER_HOST", "localhost")
        self.model_config.master_ports = tuple(
            os.getenv("FLEXKV_MASTER_PORTS", "5556,5557,5558").split(",")
        )

        self.model_config.instance_num = int(GLOBAL_CONFIG_FROM_ENV.instance_num)
        instance_id = int(GLOBAL_CONFIG_FROM_ENV.instance_id)

        rank_info = RankInfo(
            model_config=self.model_config,
            tp_rank=attn_tp_rank,   # sglang attn_tp_rank = tp_rank % attn_tp_size
            pp_rank=pp_rank,
            dp_rank=dp_rank,        # sglang attn_dp_rank (already computed by scheduler)
            cp_rank=cp_rank,        # sglang attn_cp_rank
            node_rank=node_rank,
            instance_id=instance_id,
            pp_start_layer=pp_start_layer,
            pp_end_layer=pp_end_layer,
            # Use torch.cuda.current_device()
            # which reflects the physical GPU index set by sglang's worker launcher
            # via torch.cuda.set_device(gpu_id) before this point.
            local_rank=torch.cuda.current_device(),
        )
        update_default_config_from_user_config(rank_info, self.cache_config, self.user_config)

        # ---- SWA host pool config (DeepSeek V4 all-SWA models) ----
        # DSv4 stores its sliding-window KV in a dedicated paged pool. FlexKV's
        # SWA page size is cache_config.tokens_per_block (hard-asserted as 256 by
        # sglang model_runner_kv_cache_mixin), NOT the HF attention
        # sliding_window (128). The per-token byte size is hard-asserted to
        # 584 (qk_nope_head_dim fp8 448 + qk_rope_head_dim bf16 128 + scale 8)
        # in DeepSeekV4SingleKVPool. Without this config, cache_config.swa
        # stays None -> the cache engine never builds an SWA pool -> a SWA-aware
        # get finds no SWA, so SWA KV is never matched/reused for this all-SWA model.
        # Debug: log kv_dim derivation for verification
        flexkv_logger.info(
            f"[FlexKV SGLang] is_dsv4={is_dsv4}, "
            f"has_combined_kv={has_combined_kv}, "
            f"model_config.kv_dim={self.model_config.kv_dim}, "
            f"model_config.num_kv_heads={self.model_config.num_kv_heads}")
        if is_dsv4:
            # kv_dim=1 derived from qk_nope_head_dim (combined kv_buffer).
            # This block only handles SWA pool config and does not override kv_dim.
            swa_page_size = self.cache_config.tokens_per_block
            # bytes_per_token_per_layer MUST match the GPU SWA buffer's *padded*
            # per-token stride, not the logical 584. DeepSeekV4SingleKVPool packs
            # each page as bytes_per_page_padded = ceil_div(swa_page * 584, 576) *
            # 576 = ceil_div(256*584, 576)*576 = 149760, so the effective per-token
            # width the connector registers as head_size is 149760 / 256 = 585
            # (584 logical + 256B/page alignment padding spread over the tokens).
            # The FlexKV host SWA pool must use the SAME 585 so H2D/D2H byte offsets
            # line up with the GPU buffer stride; a 584 host layout would shear the
            # bytes by 1/token/page and corrupt the SWA KV. See connector
            # _register_to_server_dsv4 (swa_layout head_size)
            if self.cache_config.swa is None:
                swa_bytes_per_token = _dsv4_swa_padded_bytes_per_token(
                    swa_page_size, 584)
                self.cache_config.swa = SWAPoolConfig(
                    enabled=True,
                    num_swa_layers=self.model_config.num_layers,
                    bytes_per_token_per_layer=swa_bytes_per_token,
                    window_blocks=1,
                )
            swa_config = self.cache_config.swa
            capacities = self.user_config.swa or {}
            swa_config.num_slots = capacities.get("num_cpu_slots", swa_config.num_slots)
            swa_config.num_ssd_slots = capacities.get("num_ssd_slots", swa_config.num_ssd_slots)
            swa_config.num_remote_slots = capacities.get("num_remote_slots", swa_config.num_remote_slots)
            # With an SSD tier every PUT that reaches SSD also needs an SSD SWA
            # slot; with none, each such PUT fails before radix insert and
            # nothing is stored on CPU either. Default to the CPU slot count
            # rather than silently storing nothing.
            if (self.user_config.ssd_cache_gb > 0
                    and swa_config.num_ssd_slots == 0):
                if "num_ssd_slots" in capacities:
                    logger.warning(
                        "[FlexKV sglang] swa.num_ssd_slots=0 with the SSD tier "
                        "enabled: every PUT that reaches SSD will fail and "
                        "store nothing")
                else:
                    swa_config.num_ssd_slots = swa_config.num_slots
                    logger.warning(
                        "[FlexKV sglang] swa.num_ssd_slots unset with the SSD "
                        f"tier enabled; defaulting to num_cpu_slots="
                        f"{swa_config.num_slots}. Set swa.num_ssd_slots to "
                        "size the SSD SWA tier")
            # Gate the SWA data plane (byte movement) behind an env switch so it
            # can be turned off for A/B or if a byte-layout issue surfaces in
            # production, degrading cleanly to full-KV-only (all build_*_chain
            # become no-ops). Default ON for DSv4 (the SWA-native arch).
            self.cache_config.enable_swa_transfer = \
                _dsv4_swa_transfer_enabled_from_env()
            logger.info(
                f"[FlexKV sglang] Constructed SWAPoolConfig for DSv4: "
                f"swa_page_size={swa_page_size}, "
                f"num_swa_layers={self.model_config.num_layers}, "
                f"bytes_per_token_per_layer="
                f"{self.cache_config.swa.bytes_per_token_per_layer} (padded), "
                f"num_cpu_slots={self.cache_config.swa.num_slots}, "
                f"num_ssd_slots={self.cache_config.swa.num_ssd_slots}, "
                f"num_remote_slots={self.cache_config.swa.num_remote_slots}, "
                f"enable_swa_transfer={self.cache_config.enable_swa_transfer}"
            )

        logger.info(f"[FlexKV sglang] {self.model_config}, {rank_info}")

        # Freeze model_config — no further mutations allowed
        self.model_config.freeze()
        return rank_info

    def post_init_from_trt_config(
        self,
        config,
    ) -> RankInfo:
        mapping = config.mapping
        tp_rank = mapping.tp_rank
        node_rank = mapping.node_rank
        self.cache_config.tokens_per_block = config.tokens_per_block
        # Resolve KV cache dtype via unified priority logic.
        _pytorch_backend = getattr(config, 'pytorch_backend_config', None)
        trt_dtype_str = getattr(_pytorch_backend, 'kv_cache_dtype', 'auto') if _pytorch_backend else 'auto'
        self._resolve_dtype(
            framework_dtype_str=trt_dtype_str if isinstance(trt_dtype_str, str) else None,
            fallback_dtype=torch.bfloat16,
        )
        # NVFP4 packed head_size fold is only implemented/verified for vLLM.
        _warn_nvfp4_unsupported_framework(
            self.user_config.kv_cache_dtype
            if self.user_config.kv_cache_dtype is not None
            else (trt_dtype_str if isinstance(trt_dtype_str, str) else None),
            framework="trtllm",
        )

        # Set model config (parallel configs part).
        enable_attention_dp = bool(getattr(mapping, 'enable_attention_dp', False))
        if enable_attention_dp:
            self.model_config.tp_size = 1
            self.model_config.dp_size = int(mapping.tp_size)
            dp_rank = int(mapping.tp_rank)
        else:
            self.model_config.tp_size = int(mapping.tp_size)
            self.model_config.dp_size = int(getattr(mapping, 'dp_size', 1))
            dp_rank = 0
        self.model_config.enable_dp_attention = enable_attention_dp
        self.model_config.pp_size = int(getattr(mapping, 'pp_size', 1))
        pp_rank = int(getattr(mapping, 'pp_rank', 0))
        # TRT-LLM CP size: read from mapping.cp_size (available in TRT-LLM >= 0.15).
        # Falls back to 1 if not present.
        self.model_config.cp_size = max(1, int(getattr(mapping, 'cp_size', 1)))
        self.model_config.attn_cp_size = self.model_config.cp_size
        # TRT-LLM CP rank: read from mapping.cp_rank.
        cp_rank = int(getattr(mapping, 'cp_rank', 0))

        self.model_config.nnodes = max(1, getattr(mapping, 'nnodes', 1))
        # self.model_config (model configs part)
        try:
            model_path = getattr(config, 'hf_model_dir', None)
            from transformers import AutoConfig as HFAutoConfig
            hf_config = HFAutoConfig.from_pretrained(
                str(model_path),
                trust_remote_code=True
            )
            self.model_config.num_layers = hf_config.num_hidden_layers
            # ┌──────────────────────────────────────────────────────────────────────────┐
            # │ kv_dim / num_kv_heads Orthogonal Assignment Table                        │
            # │                                                                          │
            # │ Scenario      │ kv_dim │ num_kv_heads │ Cross-rank │ Type                │
            # │               │        │              │  shared   │                     │
            # │ ──────────────┼────────┼──────────────┼───────────┼───────────────────── │
            # │ MLA           │   1    │      1       │    Yes    │ K/V combined + 1 head│
            # │ packed MHA    │   1    │      H       │    No     │ K/V combined + H heads│
            # │ plain MHA     │   2    │      H       │    No     │ K/V separate + H heads│
            # │                                                                          │
            # │ kv_dim: 1 = single KV region (K/V combined), 2 = K/V separated          │
            # │ num_kv_heads: 1 = shared across ranks (TP does not split heads),         │
            # │               >1 = per-rank independent (TP splits heads)                │
            # └──────────────────────────────────────────────────────────────────────────┘
            # Derive kv_dim from the physical KV buffer layout, not from MLA
            # flags. Models with qk_nope_head_dim (MLA, etc.) use a
            # combined kv_buffer → kv_dim=1. Plain MHA → kv_dim=2.
            has_combined_kv = hasattr(hf_config, 'qk_nope_head_dim')
            if has_combined_kv:
                # Combined kv_buffer: K/V latent, single head.
                # MLA with kv_lora_rank uses kv_lora_rank + qk_rope_head_dim;
                kv_lora_rank = getattr(hf_config, 'kv_lora_rank', None)
                qk_rope_head_dim = getattr(hf_config, 'qk_rope_head_dim', 0)
                if kv_lora_rank is not None:
                    self.model_config.head_size = kv_lora_rank + qk_rope_head_dim
                else:
                    self.model_config.head_size = hf_config.qk_nope_head_dim + qk_rope_head_dim
                self.model_config.num_kv_heads = 1
                self.model_config.kv_dim = 1
            else:
                # plain MHA: K/V separate + multi head (kv_dim=2, num_kv_heads=H).
                if hasattr(hf_config, 'num_key_value_heads'):
                    assert hf_config.num_attention_heads != hf_config.num_key_value_heads, (
                        f"{hf_config.num_attention_heads=}, {hf_config.num_key_value_heads=}"
                    )
                    self.model_config.head_size = hf_config.head_dim
                    self.model_config.num_kv_heads = hf_config.num_key_value_heads
                else:
                    self.model_config.head_size = hf_config.hidden_size // hf_config.num_attention_heads
                    self.model_config.num_kv_heads = hf_config.num_attention_heads
                self.model_config.kv_dim = 2

        except Exception as e:
            flexkv_logger.error(f"Failed to load config from {model_path}: {e}")

        if self.model_config.pp_size > 1:
            layers_range = mapping.pp_layers(self.model_config.num_layers)
            pp_start_layer = layers_range[0]
            # Explicit last index: release builds cythonize this module with
            # wraparound=False, so ``layers_range[-1]`` on a list reads off the
            # front instead of folding to len - 1.
            pp_end_layer = layers_range[len(layers_range) - 1] + 1
        else:
            pp_start_layer = 0
            pp_end_layer = self.model_config.num_layers

        self.model_config.instance_num = int(GLOBAL_CONFIG_FROM_ENV.instance_num)
        instance_id = int(GLOBAL_CONFIG_FROM_ENV.instance_id)


        self.model_config.use_trtllm_subprocess = True
        self.model_config.trtllm_subprocess_host = os.getenv(
            "FLEXKV_TRT_SUBPROCESS_HOST", "localhost"
        )
        self.model_config.trtllm_subprocess_ports = tuple(
            os.getenv("FLEXKV_TRT_SUBPROCESS_PORTS", "6667,6668,6669").split(",")
        )
        # Multi-node master endpoint (used when nnodes > 1).
        self.model_config.master_host = os.getenv("FLEXKV_MASTER_HOST", "localhost")
        self.model_config.master_ports = tuple(
            os.getenv("FLEXKV_MASTER_PORTS", "5556,5557,5558").split(",")
        )

        rank_info = RankInfo(
            model_config=self.model_config,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
            dp_rank=dp_rank,
            cp_rank=cp_rank,
            node_rank=node_rank,
            instance_id=instance_id,
            pp_start_layer=pp_start_layer,
            pp_end_layer=pp_end_layer,
            local_rank=mapping.local_rank,
        )

        # Update cache config with user config after model config is initialized
        update_default_config_from_user_config(rank_info, self.cache_config, self.user_config)

        logger.info(f"[FlexKV TRT-LLM] {self.model_config}, {rank_info}")

        # Freeze model_config — no further mutations allowed
        self.model_config.freeze()
        return rank_info
