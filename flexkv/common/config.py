import os
import math
import json
import yaml
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from functools import cached_property
from typing import Optional, List, Tuple, Union, Dict, Any
from argparse import Namespace
import copy

import torch

from flexkv.common.storage import KVCacheLayout, KVCacheLayoutType
from flexkv.common.debug import flexkv_logger
from flexkv.prefetch.budget import DEFAULT_PREFETCH_MAX_PINNED_BYTES


DEFAULT_CPU_SWA_CACHE_RATIO = 0.2


def isolate_remote_worker_faults() -> bool:
    return os.getenv("FLEXKV_ISOLATE_REMOTE_WORKER_FAULTS", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def remote_worker_init_timeout_s() -> float:
    timeout = float(os.getenv("FLEXKV_REMOTE_WORKER_INIT_TIMEOUT_S", "30.0"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("FLEXKV_REMOTE_WORKER_INIT_TIMEOUT_S must be finite and positive")
    return timeout


def _is_rocm_runtime() -> bool:
    return bool(getattr(torch.version, "hip", None))


def assert_mooncake_prefetch_ready(cache_config, prefetch_enabled: bool) -> None:
    """M0 gate: mooncake REMOTE2H is prefetch-only.

    Serving stacks must enable prefetch (typically via enable_remote, which
    mooncake already implies) before compute GET. Call from connectors after
    computing ``prefetch_enabled``.
    """
    if (getattr(cache_config, "use_mooncake_store_backend", False)
            and not prefetch_enabled):
        raise RuntimeError(
            "use_mooncake_store_backend requires prefetch. "
            "So REMOTE2H runs in prefetch before compute GET."
        )


@dataclass
class LayerGroupSpec:
    """One group of layers sharing the same KV cache shape.

    ``layer_indices[k]`` is the *original layer id* (index into the full
    ``model_config.num_layers`` range) that this group's k-th local layer
    (local_id = k) maps to.  Multiple groups MAY share the same original
    layer id — this expresses heterogeneous KV at one transformer block
    (e.g. DSv4: main KV bf16 and indexer uint8 both attached to the same
    layer).

    Invariants (enforced by ``ModelConfig._validate_layer_groups``):

    * ``num_layers == len(layer_indices)``
    * ``layer_indices`` has no internal duplicates
    * every element of ``layer_indices`` is in ``[0, model_config.num_layers)``
    * original layers may be omitted when they have no cached state, and may
      appear in multiple groups when they have multiple cache members
    """
    num_layers: int
    num_kv_heads: int
    head_size: int
    layer_indices: List[int]
    # Per-group storage dtype. None = inherit ModelConfig.dtype.
    # Indexer groups use a different dtype (e.g. fp8/uint8) than main KV (bf16).
    dtype: Optional[torch.dtype] = None
    # Per-group KV compression along the tokens_per_block dimension. The CPU/SSD
    # block stores ``tokens_per_block // compress_ratio`` tokens worth of data
    # for this group (the GPU tensor sglang allocates is already compressed to
    # the same shrunk shape). ``1`` = uncompressed (legacy behavior). Used by
    # DSv4-style models where different layer roles compress at different ratios
    # (e.g. CSA at 4x, HCA at 128x). ``tokens_per_block % compress_ratio == 0``
    # is enforced when the KVCacheLayout is built.
    compress_ratio: int = 1
    # Round-robin GPU layer ownership. CPU blocks still contain the complete
    # logical group; zero-row GPU placeholders are never cache data.
    layer_shard_size: int = 1
    # A single host copy shared across ranks in a compact BLOCKFIRST block.
    tp_replicated: bool = False


@dataclass(frozen=True)
class LayerMemberMap:
    """Dense mapping from original layer id -> tuple of (group_idx, local_layer_id).

    ``members[i]`` is the tuple of ``(group_idx, local_layer_id)`` pairs for
    original layer ``i``, ordered by ascending ``group_idx`` (main KV before
    auxiliary groups like indexer).

    Examples:

      Single group (uniform model): every layer has 1 member.
        members = (((0, 0),), ((0, 1),), ..., ((0, N-1),))

      DSv4 (main + indexer share every layer): every layer has 2 members.
        members = (((0, 0), (1, 0)), ((0, 1), (1, 1)), ...)

      Alternating partition: each layer belongs to exactly one group.
        members = (((0, 0),), ((1, 0),), ((0, 1),), ((1, 1),), ...)
    """
    members: Tuple[Tuple[Tuple[int, int], ...], ...]

    @property
    def num_original_layers(self) -> int:
        return len(self.members)

    @property
    def total_members(self) -> int:
        return sum(len(m) for m in self.members)

    def members_of(self, original_layer_id: int) -> Tuple[Tuple[int, int], ...]:
        """Return ((group_idx, local_id), ...) for one original layer."""
        return self.members[original_layer_id]


def build_layer_member_map(
    layer_groups: List[LayerGroupSpec],
    num_original_layers: int,
) -> LayerMemberMap:
    """Construct a ``LayerMemberMap`` from ``layer_groups``.

    Members within one original layer are ordered by ascending ``group_idx``
    (i.e., the order in which groups appear in ``model_config.layer_groups``).
    By convention main KV should be group 0 so that on the stream it always
    fires before any auxiliary group (e.g., indexer).
    """
    buckets: List[List[Tuple[int, int]]] = [[] for _ in range(num_original_layers)]
    for gi, g in enumerate(layer_groups):
        for local_id, orig in enumerate(g.layer_indices):
            buckets[orig].append((gi, local_id))
    for b in buckets:
        b.sort(key=lambda x: x[0])
    return LayerMemberMap(members=tuple(tuple(b) for b in buckets))


@dataclass
class ModelConfig:
    num_layers: int = 1
    num_kv_heads: int = 1
    head_size: int = 1
    kv_dim: int = 2
    dtype: torch.dtype = torch.bfloat16

    # ------------------------------------------------------------------
    # Parallelism sizes (global, identical for every rank)
    # ------------------------------------------------------------------
    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1

    # ------------------------------------------------------------------
    # Attention-level parallel configs
    # ------------------------------------------------------------------
    # Compatibility flag retained for framework adapters. ``tp_size`` is the
    # normalized attention TP size and ``cp_size`` is represented separately.
    enable_dp_attention: bool = False
    # Compatibility mirror of cp_size for existing SGLang connector callers.
    attn_cp_size: int = 1
    # cp_size: context-parallel size (global), default 1.
    cp_size: int = 1

    # ------------------------------------------------------------------
    # Topology configs (global)
    # ------------------------------------------------------------------
    # nnodes: number of physical machines spanned by one replica
    nnodes: int = 1

    # Multi-node bootstrap: master node's IP for TransferManager rendezvous.
    # Bare host (no scheme); zmq sockets prepend ``tcp://`` at connect time.
    # Set this from the framework's own launch config (e.g. sglang's
    # ``--dist-init-addr``, TRT-LLM's launch script) so runtime layers
    # (TransferManager / KVTaskManager) never need to read env vars.
    master_host: str = "localhost"

    # Master endpoint ports (command, result, query). Set via integration
    # adapter when the launch script exposes a different port triple.
    master_ports: Tuple[str, str, str] = ("5556", "5557", "5558")

    # Whether KVTaskManager should run TransferManagerOnRemote in a
    # subprocess (currently only used by TRT-LLM to avoid MPI conflicts).
    # Set by the TRT-LLM adapter; default ``False`` for sglang/vllm.
    use_trtllm_subprocess: bool = False

    # Endpoint of that TRT-LLM subprocess TransferManagerOnRemote.
    # Only consulted when ``use_trtllm_subprocess`` is True.
    trtllm_subprocess_host: str = "localhost"
    trtllm_subprocess_ports: Tuple[str, str, str] = ("6667", "6668", "6669")

    # ------------------------------------------------------------------
    # Multi-instance deployment
    # ------------------------------------------------------------------
    instance_num: int = 1

    # ------------------------------------------------------------------
    # Heterogeneous KV cache layers (including Indexer-as-group)
    # ------------------------------------------------------------------
    # When None, all layers share the same (num_kv_heads, head_size, dtype).
    # When set, each group carries its own shape (and optionally its own dtype),
    # and token_size_in_bytes/num_cpu_blocks are computed by summing across groups.
    layer_groups: Optional[List[LayerGroupSpec]] = None

    # Single-node PP stage layout: when several PP stages share one node's
    # FlexKV, ``layer_groups`` is the concatenation of every local stage's
    # groups in pp_rank order, and these tuples record how many groups /
    # original layers each stage owns.
    pp_stage_group_counts: Optional[Tuple[int, ...]] = None
    pp_stage_num_layers: Optional[Tuple[int, ...]] = None

    # ------------------------------------------------------------------
    # Freeze mechanism: after post_init, ModelConfig must not be mutated
    # ------------------------------------------------------------------
    _frozen: bool = field(default=False, init=False, repr=False)

    def freeze(self) -> None:
        """Lock the config so that any subsequent __setattr__ raises an error."""
        if self.cp_size == 1 and self.attn_cp_size != 1:
            self.cp_size = self.attn_cp_size
        elif self.attn_cp_size == 1 and self.cp_size != 1:
            self.attn_cp_size = self.cp_size
        elif self.cp_size != self.attn_cp_size:
            raise ValueError(
                f"[ModelConfig] cp_size={self.cp_size} and "
                f"attn_cp_size={self.attn_cp_size} disagree"
            )
        # ---- Topology validation ----
        if self.total_gpus % self.nnodes != 0:
            raise ValueError(
                f"[ModelConfig] cannot derive gpus_per_node: "
                f"total_gpus={self.total_gpus} not divisible by nnodes={self.nnodes}"
            )
        if self.nnodes_per_pp_rank > 2:
            raise ValueError(
                f"[ModelConfig] only support 2-nodes TP for now, but got "
                f"nnodes_per_pp_rank={self.nnodes_per_pp_rank} "
                f"(tp_size={self.tp_size}, gpus_per_node={self.gpus_per_node})"
            )
        if self.instance_num < 1:
            raise ValueError(
                f"[ModelConfig] instance_num must be >= 1, got {self.instance_num}"
            )

        # ---- LayerGroup invariants ----
        self._validate_layer_groups()
        self._validate_pp_stage_layout()

        object.__setattr__(self, '_frozen', True)

    def _validate_pp_stage_layout(self) -> None:
        if self.pp_stage_group_counts is None and self.pp_stage_num_layers is None:
            return
        if self.pp_stage_group_counts is None or self.pp_stage_num_layers is None:
            raise ValueError(
                "[ModelConfig] pp_stage_group_counts and pp_stage_num_layers "
                "must be set together"
            )
        if self.pp_size <= 1 or self.nnodes != 1:
            raise ValueError(
                "[ModelConfig] pp_stage layout requires pp_size > 1 and nnodes == 1, "
                f"got pp_size={self.pp_size}, nnodes={self.nnodes}"
            )
        if len(self.pp_stage_group_counts) != self.pp_size:
            raise ValueError(
                f"[ModelConfig] len(pp_stage_group_counts)={len(self.pp_stage_group_counts)} "
                f"!= pp_size={self.pp_size}"
            )
        if len(self.pp_stage_num_layers) != self.pp_size:
            raise ValueError(
                f"[ModelConfig] len(pp_stage_num_layers)={len(self.pp_stage_num_layers)} "
                f"!= pp_size={self.pp_size}"
            )
        if not self.layer_groups:
            raise ValueError(
                "[ModelConfig] pp_stage_group_counts requires non-empty layer_groups"
            )
        if sum(self.pp_stage_group_counts) != len(self.layer_groups):
            raise ValueError(
                f"[ModelConfig] sum(pp_stage_group_counts)={sum(self.pp_stage_group_counts)} "
                f"!= len(layer_groups)={len(self.layer_groups)}"
            )
        if sum(self.pp_stage_num_layers) != self.num_layers:
            raise ValueError(
                f"[ModelConfig] sum(pp_stage_num_layers)={sum(self.pp_stage_num_layers)} "
                f"!= num_layers={self.num_layers}"
            )

    @property
    def has_pp_stage_layout(self) -> bool:
        return self.pp_stage_group_counts is not None

    def pp_stage_group_slice(self, pp_rank: int) -> slice:
        if self.pp_stage_group_counts is None:
            raise ValueError("pp_stage_group_slice() needs a PP stage layout")
        start = sum(self.pp_stage_group_counts[:pp_rank])
        end = start + self.pp_stage_group_counts[pp_rank]
        return slice(start, end)

    def pp_stage_layer_groups(self, pp_rank: int) -> List[LayerGroupSpec]:
        if self.layer_groups is None:
            raise ValueError("pp_stage_layer_groups() needs layer_groups")
        return list(self.layer_groups[self.pp_stage_group_slice(pp_rank)])

    def pp_stage_num_layers_of(self, pp_rank: int) -> int:
        if self.pp_stage_num_layers is None:
            raise ValueError("pp_stage_num_layers_of() needs a PP stage layout")
        return int(self.pp_stage_num_layers[pp_rank])

    def _validate_layer_groups(self) -> None:
        """Validate ``layer_groups`` against ``num_layers``.

        No-op when ``layer_groups`` is None (uniform model). Enforces:

        * ``g.num_layers == len(g.layer_indices)`` for every group.
        * No internal duplicate ``layer_indices`` within one group.
        * Every ``layer_indices`` entry lies in ``[0, num_layers)``.
        * ``g.compress_ratio >= 1`` for every group.

        Uncached layers (e.g. DSv4 layers 0/1 with ``compress_ratio == 0`` at
        the model level) simply do not appear in any group's ``layer_indices``
        and produce empty member lists in the resulting :class:`LayerMemberMap`;
        the union is therefore *not* required to cover every original layer.
        """
        if not self.layer_groups:
            return
        N = self.num_layers
        for gi, g in enumerate(self.layer_groups):
            if g.num_layers != len(g.layer_indices):
                raise ValueError(
                    f"[ModelConfig] layer_groups[{gi}].num_layers={g.num_layers} "
                    f"does not match len(layer_indices)={len(g.layer_indices)}"
                )
            if len(set(g.layer_indices)) != len(g.layer_indices):
                raise ValueError(
                    f"[ModelConfig] layer_groups[{gi}].layer_indices has duplicates: "
                    f"{g.layer_indices}"
                )
            if g.compress_ratio < 1:
                raise ValueError(
                    f"[ModelConfig] layer_groups[{gi}].compress_ratio must be >= 1, "
                    f"got {g.compress_ratio}"
                )
            if not isinstance(g.layer_shard_size, int) or g.layer_shard_size < 1:
                raise ValueError(
                    f"[ModelConfig] layer_groups[{gi}].layer_shard_size "
                    f"must be a positive integer, got {g.layer_shard_size}"
                )
            for orig in g.layer_indices:
                if not 0 <= orig < N:
                    raise ValueError(
                        f"[ModelConfig] layer_groups[{gi}] has out-of-range "
                        f"layer index {orig} (must be in [0, {N}))"
                    )

    @cached_property
    def layer_member_map(self) -> Optional[LayerMemberMap]:
        """CSR mapping from original layer id -> [(group_idx, local_id), ...].

        Returns ``None`` when ``layer_groups`` is not set (uniform model — the
        layerwise transfer path then uses the legacy single-group code path).
        Computed once on first access and cached in ``__dict__`` via
        ``functools.cached_property`` (write bypasses the frozen
        ``__setattr__``).
        """
        if not self.layer_groups:
            return None
        return build_layer_member_map(self.layer_groups, self.num_layers)

    def __setattr__(self, name: str, value) -> None:
        if name == '_frozen':
            return object.__setattr__(self, name, value)
        # ``layer_groups`` is a derived field that is sometimes discovered late
        # (e.g. DeepSeek V4 sub-pool layout is only known once SGLang has built
        # the GPU KV pools, which happens after FlexKVConfig.from_env()/post_init
        # have already called freeze()). Allow late assignment of this field
        # specifically so multi-group registration paths work.
        if name == 'layer_groups':
            return object.__setattr__(self, name, value)
        if getattr(self, '_frozen', False):
            raise AttributeError(
                f"ModelConfig is frozen — cannot set '{name}'. "
                f"All primitive fields must be set during post_init_from_*(), "
                f"after which freeze() is called.  Derived fields (effective_tp_size, "
                f"tp_size_per_node, cp_size_per_node, nnodes_per_pp_rank) are @property "
                f"and cannot be set at all."
            )
        object.__setattr__(self, name, value)

    # ------------------------------------------------------------------
    # Derived topology properties
    # ------------------------------------------------------------------
    @property
    def total_gpus(self) -> int:
        """Total GPU worker registration slots across all nodes for one FlexKV instance.

        Unified formula: dp_size × tp_size × cp_size × pp_size."""
        return self.dp_size * self.tp_size * self.cp_size * self.pp_size

    @property
    def total_clients(self) -> int:
        """Total number of DPClient endpoints across all instances."""
        return self.instance_num * self.dp_size

    @property
    def gpus_per_node(self) -> int:
        """GPU worker registration slots on this node (across all DP shards, PP stages and TP groups)."""
        return self.total_gpus // self.nnodes

    @property
    def nnodes_per_pp_rank(self) -> int:
        """Number of nodes spanned by one PP stage."""
        return max(self.nnodes // self.pp_size, 1)

    @property
    def nnodes_per_tp_group(self) -> int:
        """Number of nodes spanned by one TP group."""
        return self.nnodes_per_pp_rank

    @property
    def tp_size_per_node(self) -> int:
        """Number of TP ranks on this node within one TP group."""
        return max(1, self.tp_size // self.nnodes_per_pp_rank)

    @property
    def attn_dp_size(self) -> int:
        """Attention-level DP size (= dp_size when enable_dp_attention else 1)."""
        return max(1, self.dp_size) if self.enable_dp_attention else 1

    @property
    def attn_tp_size(self) -> int:
        """Compatibility alias for the normalized attention TP size."""
        return max(1, self.tp_size)

    @property
    def attn_tp_size_per_node(self) -> int:
        """Attention-level TP size per node."""
        return self.tp_size_per_node

    @property
    def attn_cp_size_per_node(self) -> int:
        """Compatibility alias for per-node context parallel size."""
        return self.cp_size_per_node

    @property
    def cp_size_per_node(self) -> int:
        """CP size on this node for a single PP stage.

        Used for multi-node scenarios where the CP group spans multiple nodes.
        """
        return max(1, self.cp_size // self.nnodes_per_pp_rank)

    @property
    def effective_tp_size(self) -> int:
        """Number of CPU block slices = tp_size × cp_size."""
        return max(1, self.tp_size) * max(1, self.cp_size)

    @property
    def effective_tp_size_per_node(self) -> int:
        """Per-node counterpart of :pyattr:`effective_tp_size`."""
        return self.tp_size_per_node * self.cp_size_per_node

    @property
    def num_kv_heads_per_node(self) -> int:
        """Number of KV heads visible to a single node."""
        if self.num_kv_heads == 1:
            return self.num_kv_heads
        return self.num_kv_heads * self.tp_size_per_node // max(1, self.tp_size)

    @property
    def bytes_per_token_per_layer(self) -> int:
        """Raw byte footprint of a single (layer, token) KV slot.

        NOTE: assumes uniform (num_kv_heads, head_size, dtype) across layers.
        Not meaningful when ``layer_groups`` is set — callers in that path must
        use ``token_size_in_bytes`` instead.
        """
        return self.num_kv_heads * self.head_size * self.kv_dim * self.dtype.itemsize

    @property
    def token_size_in_bytes(self) -> int:
        """Whole-model per-token KV footprint (bytes) across all layers/groups."""
        kv_dim = self.kv_dim
        if self.layer_groups:
            # The footprint counts a host copy per rank except for explicit replicas.
            # Each group may carry its own dtype (None = inherit ModelConfig.dtype),
            # so indexer-as-group (fp8/uint8) and main KV (bf16) sum correctly.
            # ``compress_ratio`` shrinks the per-token contribution. This
            # integer property is suitable for aggregate metrics; exact block
            # allocation must use block_size_in_bytes_for_cache so division is
            # applied to tokens_per_block before rounding.
            return sum(
                (1 if g.tp_replicated else self.tp_size)
                * (g.num_layers * g.num_kv_heads * g.head_size * kv_dim
                   * (g.dtype or self.dtype).itemsize // g.compress_ratio)
                for g in self.layer_groups
            )
        return self.num_layers * self.num_kv_heads * self.head_size * kv_dim * self.dtype.itemsize

    def __str__(self) -> str:
        layer_groups_str = (
            f", layer_groups={len(self.layer_groups)}groups"
            if self.layer_groups else ""
        )
        return (
            f"ModelConfig(num_layers={self.num_layers}, num_kv_heads={self.num_kv_heads}"
            f", head_size={self.head_size}, kv_dim={self.kv_dim}"
            f", dtype={self.dtype}"
            f", tp_size={self.tp_size}, pp_size={self.pp_size}, dp_size={self.dp_size}"
            f", cp_size={self.cp_size}"
            f", total_gpus={self.total_gpus}"
            f", nnodes={self.nnodes}, master_host={self.master_host!r}"
            f", instance_num={self.instance_num}"
            f"{layer_groups_str}"
        )


def uses_server_client_mode(model_config: ModelConfig) -> bool:
    return (
        model_config.dp_size > 1
        or model_config.instance_num > 1
        or GLOBAL_CONFIG_FROM_ENV.server_client_mode
    )


@dataclass(frozen=True)
class RankInfo:
    model_config: ModelConfig
    tp_rank: int = 0
    pp_rank: int = 0
    dp_rank: int = 0
    cp_rank: int = 0
    # Compatibility mirror for origin/main's SGLang-facing API.
    attn_cp_rank: int = 0
    node_rank: int = 0
    instance_id: int = 0
    pp_start_layer: int = 0
    pp_end_layer: int = -1
    local_rank: int = -1

    def __post_init__(self) -> None:
        if self.cp_rank == 0 and self.attn_cp_rank != 0:
            object.__setattr__(self, "cp_rank", self.attn_cp_rank)
        elif self.attn_cp_rank == 0 and self.cp_rank != 0:
            object.__setattr__(self, "attn_cp_rank", self.cp_rank)
        elif self.cp_rank != self.attn_cp_rank:
            raise ValueError(
                f"cp_rank={self.cp_rank} and attn_cp_rank={self.attn_cp_rank} disagree"
            )
        if self.local_rank < 0:
            model_config = self.model_config
            tp_cp_rank = (
                self.cp_rank * model_config.tp_size_per_node
                + self.tp_rank_per_node
            )
            if model_config.enable_dp_attention:
                local_rank = (
                    self.pp_rank_per_node
                    * model_config.cp_size_per_node
                    * model_config.tp_size_per_node
                    + tp_cp_rank
                )
            else:
                local_rank = (
                    (
                        self.dp_rank_per_node * self.pp_size_per_node
                        + self.pp_rank_per_node
                    )
                    * model_config.cp_size_per_node
                    * model_config.tp_size_per_node
                    + tp_cp_rank
                )
            object.__setattr__(self, "local_rank", local_rank)

    @property
    def tp_rank_per_node(self) -> int:
        """TP rank index within the local node (within one TP group)."""
        return self.tp_rank % self.model_config.tp_size_per_node

    @property
    def dp_client_id(self) -> int:
        """Flat DP route label: unique int across all instances.

        Equals ``instance_id * dp_size + dp_rank``. All transfer-engine
        routing (worker maps, NVTX labels, socket paths, server-side
        client registration) keys on this single int so the legacy
        ``(instance_id, dp_rank)`` tuple (DPRoutingKey) is no longer
        needed.
        """
        return self.instance_id * self.model_config.dp_size + self.dp_rank

    @property
    def attn_tp_rank(self) -> int:
        """Compatibility alias for the normalized attention TP rank."""
        return self.tp_rank

    @property
    def effective_tp_rank(self) -> int:
        """Effective tp-rank in the *data-plane* segmentation space.

        Each ``(cp_rank, tp_rank)`` pair owns a unique slice in the combined
        CP×TP segmentation space.
        """
        return self.cp_rank * max(1, self.model_config.tp_size) + self.tp_rank

    @property
    def intra_client_id(self) -> int:
        """Unique data-plane worker ID within one DP client."""
        return (
            self.pp_rank * self.model_config.effective_tp_size
            + self.effective_tp_rank
        )

    @property
    def pp_size_per_node(self) -> int:
        """Number of PP stages co-located on a single node."""
        model_config = self.model_config
        return max(model_config.pp_size // model_config.nnodes, 1)

    @property
    def pp_rank_per_node(self) -> int:
        """This rank's PP index *within* its node."""
        return self.pp_rank % self.pp_size_per_node

    @property
    def dp_size_per_node(self) -> int:
        """Number of DP replicas co-located on a single node."""
        model_config = self.model_config
        return max(
            1,
            model_config.gpus_per_node
            // (
                self.pp_size_per_node
                * model_config.tp_size_per_node
                * model_config.cp_size_per_node
            ),
        )

    @property
    def dp_rank_per_node(self) -> int:
        """This rank's DP index within its node."""
        return self.dp_rank % self.dp_size_per_node

    @property
    def num_layers_per_pp_stage(self) -> int:
        """Number of layers managed by this PP stage."""
        end = self.pp_end_layer if self.pp_end_layer >= 0 else self.model_config.num_layers
        return end - self.pp_start_layer

    @property
    def token_size_in_bytes_per_pp_stage(self) -> int:
        """Per-pp-stage token footprint (bytes) — rank-exact."""
        return (self.num_layers_per_pp_stage
                * self.model_config.bytes_per_token_per_layer)

    def __str__(self) -> str:
        """Human-readable summary of this rank including derived quantities.

        Equivalent to the retired ``FlexKVContext.describe_rank`` output
        (kept stable so log-grep patterns keep working).
        """
        return (
            f"RankInfo(tp_rank={self.tp_rank}, pp_rank={self.pp_rank}"
            f", dp_rank={self.dp_rank}, cp_rank={self.cp_rank}"
            f", node_rank={self.node_rank}, instance_id={self.instance_id}"
            f", local_rank={self.local_rank}, effective_tp_rank={self.effective_tp_rank}"
        )

@dataclass
class SWAPoolConfig:
    """Configuration for SWA (Sliding Window Attention) host pool(s).

    SWA is managed at PAGE granularity: one pool slot stores exactly one
    ``tokens_per_block`` page of SWA KV, and all SWA IO moves a whole page
    (one slot) at a time.
    """
    enabled: bool = False
    num_slots: int = 1024              # Number of CPU SWA pool slots
    num_ssd_slots: int = 0             # Number of SSD SWA pool slots (0 = no SSD SWA tier)
    num_remote_slots: int = 0          # Number of REMOTE SWA pool slots (0 = no REMOTE SWA tier)
    num_swa_layers: int = 61           # Number of SWA layers (all 61 for DSv4)
    bytes_per_token_per_layer: int = 584  # nope_fp8(448) + rope_bf16(128) + scale(8)
    # SWA page stride in tokens. ``None`` means "inherit
    # ``CacheConfig.tokens_per_block``" (the legacy/standalone default).
    # unified_kv_triton passes an explicit stride equal to
    # ``unified_kv_pool.swa_ring_size`` (= ``sliding_window + spec_extra``)
    # so the host SWA page geometry matches the GPU SWA ring stride.
    tokens_per_block: Optional[int] = None
    # True when the SWA page also carries heterogeneous sidecar groups (for
    # example DeepSeek-V4 attention/indexer compress states).
    multi_group: bool = False
    # Inferred by the framework adapter, including all SWA/state sidecars.
    snapshot_bytes: Optional[int] = None
    evict_ratio: float = 0.1           # Fraction of pool to evict when full
    pin_memory: bool = True            # Use pinned memory for async DMA

    def for_ssd_tier(self) -> "SWAPoolConfig":
        """Derive the SSD-tier SWA config (same slot geometry, num_ssd_slots slots).

        SSD SWA slots are not pinned host memory; pin_memory is forced off."""
        return replace(self, num_slots=self.num_ssd_slots, pin_memory=False)

    def for_remote_tier(self) -> "SWAPoolConfig":
        """Derive the REMOTE-tier SWA config (same slot geometry, num_remote_slots).

        REMOTE SWA slots are not pinned host memory; pin_memory is forced off."""
        return replace(self, num_slots=self.num_remote_slots, pin_memory=False)

    def for_cache_tier(self, device_type) -> Optional["SWAPoolConfig"]:
        """Return the SWA config this cache tier should own, or None.

        CPU uses the primary pool config. SSD and REMOTE use their tier-specific
        slot counts and are disabled when that tier's slot count is zero.
        """
        if not self.enabled:
            return None
        device_name = getattr(device_type, "name", str(device_type))
        if device_name == "CPU":
            return self
        if device_name == "SSD" and self.num_ssd_slots > 0:
            return self.for_ssd_tier()
        if device_name == "REMOTE" and self.num_remote_slots > 0:
            return self.for_remote_tier()
        return None


@dataclass
class MambaPoolConfig:
    """Independent immutable recurrent checkpoints; one slot is one snapshot."""
    enabled: bool = False
    num_cpu_slots: int = 0  # Zero selects capacity from cpu_mamba_cache_ratio.
    snapshot_bytes: Optional[int] = None  # All local TP slices, resolved at registration.
    rank_sharded: bool = True
    pin_memory: bool = True
    evict_ratio: float = 0.1
    layer_groups: Optional[List[LayerGroupSpec]] = None
    pp_stage_group_counts: Optional[Tuple[int, ...]] = None
    num_ssd_slots: int = 0  # Zero derives the CPU state share of the SSD budget.
    num_remote_slots: int = 0  # PCFS only; Mooncake capacity is cluster-managed.
    draft_tail_pages: int = 0  # Fixed tail window; zero keeps state-only checkpoints.
    draft_tail_fingerprint: str = ""  # Draft layout and weight identity.
    draft_ring: bool = False  # Draft GPU pages are request-local, not Full pages.
    # Preserve auto (zero) requests and the block_num REMOTE byte budget across
    # registration/recompute; resolved capacities must not become new inputs.
    _requested_slots: Optional[Tuple[int, int, int]] = field(default=None, init=False, repr=False)
    _remote_budget_bytes: Optional[int] = field(default=None, init=False, repr=False)

    def __post_init__(self):
        for name in ("num_cpu_slots", "num_ssd_slots", "num_remote_slots", "draft_tail_pages"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"mamba.{name} must be a non-negative integer")
        if not isinstance(self.draft_tail_fingerprint, str) or (
            self.draft_tail_pages and not self.draft_tail_fingerprint
        ):
            raise ValueError("Mamba draft tail requires a non-empty fingerprint")
        if not self.rank_sharded:
            raise ValueError("Mamba checkpoints must be rank_sharded")
        if not 0 < self.evict_ratio <= 1:
            raise ValueError("mamba.evict_ratio must be in (0, 1]")

    @property
    def has_pp_stage_layout(self) -> bool:
        return self.pp_stage_group_counts is not None

    def pp_stage_group_slice(self, pp_rank: int) -> slice:
        if self.pp_stage_group_counts is None:
            raise ValueError("MambaPoolConfig.pp_stage_group_slice() needs a PP stage layout")
        start = sum(self.pp_stage_group_counts[:pp_rank])
        end = start + self.pp_stage_group_counts[pp_rank]
        return slice(start, end)

    def pp_stage_layer_groups(self, pp_rank: int) -> List[LayerGroupSpec]:
        if self.layer_groups is None:
            raise ValueError("MambaPoolConfig.pp_stage_layer_groups() needs layer_groups")
        return list(self.layer_groups[self.pp_stage_group_slice(pp_rank)])

    def for_cache_tier(self, device_type) -> Optional["MambaPoolConfig"]:
        """Independent tier config; num_cpu_slots is the cache pool's capacity.

        A Mooncake REMOTE tier has no local slot allocator and returns None.
        Each call returns a separate config, including for CPU.
        """
        if not self.enabled:
            return None
        name = getattr(device_type, "name", str(device_type))
        slots = {"CPU": self.num_cpu_slots, "SSD": self.num_ssd_slots,
                 "REMOTE": self.num_remote_slots}.get(name, 0)
        if slots <= 0:
            return None
        return replace(self, num_cpu_slots=slots,
                       pin_memory=self.pin_memory if name == "CPU" else False)


@dataclass
class CacheConfig:
    tokens_per_block: int = 16
    eviction_policy: str = "lru"
    enable_cpu: bool = True
    enable_ssd: bool = False
    enable_gds: bool = False # Requires enable_ssd=True
    # When True with enable_gds, GPU<->SSD uses NIXL (GDS_MT) instead of cuFile GDS worker.
    enable_nixl: bool = False
    # Optional plugin dict for NixlAgentSession (see nixl README); only used if enable_nixl.
    nixl_extra_config: Optional[Dict[str, Any]] = None
    enable_remote: bool = False # used for indicating whether the 3rd-party remote storage is enabled
                                # has nothing to do with whether the p2p_cpu and p2p_ssd are supported
    enable_kv_sharing: bool = False # pcfs_sharing or p2p_cpu or p2p_ssd or p2p_3rd_remote
    enable_p2p_cpu: bool = False
    enable_p2p_ssd: bool = False
    enable_3rd_remote: bool = False

    # Assigned after Redis metadata initialization for distributed CPU/SSD.
    distributed_node_id: int = -1
    # CPU staging capacity for distributed SSD P2P copies.
    num_tmp_cpu_blocks: int = 500
    # When True, the main CPU KV cache is allocated from Linux HugePages via
    # ``mmap(MAP_HUGETLB)`` instead of regular CPU memory. Requires pre-reserved
    # huge pages on the host (see ``/proc/sys/vm/nr_hugepages``). Falls back
    # silently if allocation fails.
    use_hugepage_cpu_buffer: bool = False
    # When True, the temporary SSD->CPU staging buffer (used by PEER2CPUTransferWorker
    # under enable_p2p_ssd) is allocated from Linux HugePages via ``mmap(MAP_HUGETLB)``
    # instead of a pinned ``torch.empty``. Requires pre-reserved huge pages on the host
    # (see ``/proc/sys/vm/nr_hugepages``). Falls back silently if allocation fails.
    use_hugepage_tmp_buffer: bool = False
    hugepage_size_bytes: int = 2 * 1024 * 1024  # 2 MiB by default; set to 1<<30 for 1GiB
    # Maximum size accepted by one Mooncake external memory registration.
    # Keep the historical 512 GiB default; deployments with a smaller NIC or
    # transport limit (for example a 2 GiB limit) can override it.
    mooncake_max_mr_size_bytes: int = 512 * 1024 * 1024 * 1024
    # Mooncake external-MR split policy. ``strict`` preserves KV-block,
    # pointer, and size alignment. ``block_boundary`` keeps every KV block in
    # one MR while allowing derived MR pointers/sizes to be unaligned.
    mooncake_mr_split_policy: str = "strict"

    # mempool capacity configs
    num_cpu_blocks: int = 1000000
    num_ssd_blocks: int = 10000000
    num_remote_blocks: Optional[int] = None
    num_local_blocks: int = 1000000

    # ssd cache configs
    ssd_cache_dir: Optional[Union[str, List[str]]] = None

    # remote cache configs for cfs
    # todo: remove this in the future
    remote_cache_size_mode: str = "file_size"  # file_size or block_num
    remote_file_size: Optional[int] = None
    remote_file_num: Optional[int] = None
    remote_file_prefix: Optional[str] = None
    remote_cache_path: Optional[Union[str, List[str]]] = None
    remote_config_custom: Optional[Dict[str, Any]] = None

    # distributed zmq configs
    local_zmq_ip: str = "127.0.0.1"
    local_zmq_port: int = 5555
    # Redis configs (for KV sharing / metadata)
    redis_host: str = "127.0.0.1"
    redis_port: int = 6379
    local_ip: str = "127.0.0.1"
    redis_password: Optional[str] = None
    # TTL (seconds) for node:<id> key in Redis. Active nodes renew via heartbeat.
    # If a process crashes, the key auto-expires after this period.
    node_ttl_seconds: int = 30

    # Mooncake transfer engine config path (serialized via pickle to survive spawn subprocesses)
    mooncake_config_path: Optional[str] = None

    # Mooncake-store distributed KV cache backend (key-addressed; ≠ Transfer Engine P2P)
    use_mooncake_store_backend: bool = False
    mooncake_store_config_path: Optional[str] = None
    mooncake_store_pp_rank: int = 0
    mooncake_store_pp_size: int = 1
    mooncake_store_node_layer_start: int = 0
    mooncake_store_node_layer_end: int = 0
    mooncake_store_total_layers: int = 0
    mooncake_store_layout_version: str = ""

    # Stored for deferred recomputation when layer_groups become known
    _user_cpu_cache_gb: float = 0
    _user_ssd_cache_gb: float = 0
    # The framework has sized and aligned the pools before KVTaskEngine starts.
    _block_counts_finalized: bool = field(default=False, init=False)

    # SWA pool config (DeepSeek V4)
    swa: Optional['SWAPoolConfig'] = None

    # Gate for the SWA peer-op DATA-PLANE transfer (SWA_H2D/SWA_D2H ops built into
    # the transfer graph). Default False: the SWA control plane (node-mounted match /
    # capacity / lock) works regardless, but the actual async SWA byte transfer
    # requires the dedicated SWA transfer worker (data plane). Keep this False
    # until that worker is registered, otherwise SWA ops would hit "Unsupported
    # transfer type" in the transfer engine. Flip to True once the worker lands.
    enable_swa_transfer: bool = False
    mamba: Optional[MambaPoolConfig] = None
    enable_mamba_transfer: bool = False
    cpu_mamba_cache_ratio: float = 0.1

    enable_chunked_prefetch: bool = False
    prefetch_options: Optional[Dict[str, Any]] = None
    prefetch_max_sessions: int = 128
    prefetch_max_reserved_bytes: int = 512 * 1024 * 1024
    prefetch_max_pinned_bytes: int = DEFAULT_PREFETCH_MAX_PINNED_BYTES
    prefetch_result_ttl_s: float = 60.0
    cpu_swa_cache_ratio: float = DEFAULT_CPU_SWA_CACHE_RATIO

    def __post_init__(self):
        self.enable_kv_sharing = self.enable_p2p_cpu or \
            self.enable_p2p_ssd or self.enable_3rd_remote
        # Resolve mooncake flag from env BEFORE deriving enable_remote;
        # otherwise FLEXKV_USE_MOONCAKE_STORE_BACKEND=1 leaves enable_remote
        # False and trips the check below (FlexKVConfig default_factory path).
        self.use_mooncake_store_backend = self.use_mooncake_store_backend or bool(
            int(os.getenv('FLEXKV_USE_MOONCAKE_STORE_BACKEND', '0')))
        self.enable_remote = (self.enable_remote or self.enable_3rd_remote
                              or self.use_mooncake_store_backend)
        if self.use_mooncake_store_backend and self.mooncake_store_config_path is None:
            self.mooncake_store_config_path = os.getenv(
                'FLEXKV_MOONCAKE_STORE_CONFIG_PATH', None)
            if self.mooncake_store_config_path is None:
                raise ValueError(
                    "Mooncake store config path not found; set "
                    "mooncake_store_config_path or FLEXKV_MOONCAKE_STORE_CONFIG_PATH")

        if self.use_mooncake_store_backend and not self.enable_remote:
            raise ValueError(
                "use_mooncake_store_backend requires enable_remote "
                "(prefetch REMOTE2H path before compute GET)"
            )

    def __str__(self) -> str:
        return (
            f"CacheConfig(tokens_per_block={self.tokens_per_block}"
            f", enable_cpu={self.enable_cpu}, enable_ssd={self.enable_ssd}"
            f", enable_gds={self.enable_gds}, enable_remote={self.enable_remote}"
            f", enable_kv_sharing={self.enable_kv_sharing}"
            f", enable_p2p_cpu={self.enable_p2p_cpu}"
            f", enable_p2p_ssd={self.enable_p2p_ssd}"
            f", enable_3rd_remote={self.enable_3rd_remote}"
            f", num_cpu_blocks={self.num_cpu_blocks}"
            f", num_ssd_blocks={self.num_ssd_blocks})"
        )

GLOBAL_CONFIG_FROM_ENV: Namespace = Namespace(
    # Multi-instance configuration
    instance_num=int(os.getenv('FLEXKV_INSTANCE_NUM', 1)),
    instance_id=int(os.getenv('FLEXKV_INSTANCE_ID', 0)),

    # Metrics configuration
    ## Enable/disable metrics collection and HTTP server (shared by C++ and Python)
    enable_metrics=bool(int(os.getenv('FLEXKV_ENABLE_METRICS', 0))),
    ## Port for C++ metrics HTTP server (default: 8081)
    cpp_metrics_port=int(os.getenv('FLEXKV_CPP_METRICS_PORT', 8081)),
    ## Port for Python metrics HTTP server (default: 8080)
    py_metrics_port=int(os.getenv('FLEXKV_PY_METRICS_PORT', 8080)),

    use_mooncake_store_backend=bool(int(os.getenv('FLEXKV_USE_MOONCAKE_STORE_BACKEND', 0))),
    mooncake_store_config_path=os.getenv('FLEXKV_MOONCAKE_STORE_CONFIG_PATH', None),

    # Server-client mode configuration
    server_client_mode=bool(int(os.getenv('FLEXKV_SERVER_CLIENT_MODE', 0))),
    server_launch_mode=os.getenv('FLEXKV_SERVER_LAUNCH_MODE', 'embedded').lower(),
    server_recv_port=os.getenv('FLEXKV_SERVER_RECV_PORT', 'ipc:///tmp/flexkv_server'),

    index_accel=bool(int(os.getenv('FLEXKV_INDEX_ACCEL', 1))),
    cpu_layout_type=KVCacheLayoutType(os.getenv('FLEXKV_CPU_LAYOUT', 'BLOCKFIRST').upper()),
    ssd_layout_type=KVCacheLayoutType(os.getenv('FLEXKV_SSD_LAYOUT', 'BLOCKFIRST').upper()),
    remote_layout_type=KVCacheLayoutType(os.getenv('FLEXKV_REMOTE_LAYOUT', 'BLOCKFIRST').upper()),
    gds_layout_type=KVCacheLayoutType(os.getenv('FLEXKV_GDS_LAYOUT', 'BLOCKFIRST').upper()),

    enable_layerwise_transfer=bool(int(os.getenv('FLEXKV_ENABLE_LAYERWISE_TRANSFER', 0))),

    enable_collective_sync=bool(int(os.getenv('FLEXKV_ENABLE_COLLECTIVE_SYNC', 1))),

    # Classic CTA kernel is the default on CUDA and ROCm; env=1 opts into CE.
    use_ce_transfer_h2d=bool(int(os.getenv('FLEXKV_USE_CE_TRANSFER_H2D', '0'))),
    use_ce_transfer_d2h=bool(int(os.getenv('FLEXKV_USE_CE_TRANSFER_D2H', '0'))),
    transfer_num_cta_h2d=int(os.getenv('FLEXKV_TRANSFER_NUM_CTA_H2D', 4)),
    transfer_num_cta_d2h=int(os.getenv('FLEXKV_TRANSFER_NUM_CTA_D2H', 4)),

    transfer_segment_threshold=int(os.getenv('FLEXKV_TRANSFER_SEGMENT_THRESHOLD', 8)),
    ce_segment_threshold=int(os.getenv('FLEXKV_CE_SEGMENT_THRESHOLD', 8)),
    transfer_path_opt=bool(int(os.getenv('FLEXKV_TRANSFER_PATH_OPT', 1))),
    ce_path_opt=bool(int(os.getenv('FLEXKV_CE_PATH_OPT', 1))),
    ssd_io_opt=bool(int(os.getenv('FLEXKV_SSD_IO_OPT', 1))),

    enable_ce_memcpy2d=bool(int(os.getenv(
        'FLEXKV_ENABLE_CE_MEMCPY2D', '0' if _is_rocm_runtime() else '1'))),
    # Explicit ROCm-only opt-in. Deadline stops new submission, but accepted
    # copies must drain before their host/GPU blocks can be released.
    rocm_layerwise_hsa=bool(int(os.getenv('FLEXKV_ROCM_LAYERWISE_HSA', '0'))),
    # HSA submits rectangular SDMA copies directly. Its planning budget is
    # independent of the legacy CE gather/scatter dispatch threshold.
    rocm_hsa_segment_threshold=int(os.getenv('FLEXKV_ROCM_HSA_SEGMENT_THRESHOLD', '64')),
    rocm_hsa_timeout_ms=int(os.getenv('FLEXKV_ROCM_HSA_TIMEOUT_MS', '30000')),
    ce_gather_threads=int(os.getenv('FLEXKV_CE_GATHER_THREADS', 4)),
    # NT store (AVX-512/AVX2 streaming store) for scatter/gather
    ce_gather_nt=bool(int(os.getenv('FLEXKV_CE_GATHER_NT', 1))),

    iouring_entries=int(os.getenv('FLEXKV_IOURING_ENTRIES', 512)),
    iouring_flags=int(os.getenv('FLEXKV_IOURING_FLAGS', 0)),

    max_file_size_gb=float(os.getenv('FLEXKV_MAX_FILE_SIZE_GB', -1)),  # -1 means no limit

    evict_ratio=float(os.getenv('FLEXKV_EVICT_RATIO', 0)),
    evict_start_threshold=float(os.getenv('FLEXKV_EVICT_START_THRESHOLD', 1.0)),
    hit_reward_seconds=int(os.getenv('FLEXKV_HIT_REWARD_SECONDS', 0)),
    eviction_policy=os.getenv('FLEXKV_EVICTION_POLICY', 'lru'),
    slru_protected_threshold=int(os.getenv('FLEXKV_SLRU_PROTECTED_THRESHOLD', 2)),

    enable_mps=(bool(int(os.getenv('FLEXKV_ENABLE_MPS', 1)))
                and not _is_rocm_runtime()),

    enable_trace=bool(int(os.getenv('FLEXKV_ENABLE_TRACE', 0))),
    trace_file_path=os.getenv('FLEXKV_TRACE_FILE_PATH', './flexkv_trace.log'),
    trace_max_file_size_mb=int(os.getenv('FLEXKV_TRACE_MAX_FILE_SIZE_MB', 100)),
    trace_max_files=int(os.getenv('FLEXKV_TRACE_MAX_FILES', 5)),
    trace_flush_interval_ms=int(os.getenv('FLEXKV_TRACE_FLUSH_INTERVAL_MS', 1000)),

    # CE transfer tracing: structured JSONL logging of H2D/D2H strategy
    # selection. FLEXKV_CE_TRACE=1 enables C++ side logging (zero overhead
    # when 0). FLEXKV_CE_TRACE_FILE sets the output path.
    # FLEXKV_CE_TRACE_MAX_BLOCKS limits block-id array size (0 = no limit).
    ce_trace_enable=bool(int(os.getenv('FLEXKV_CE_TRACE', 0))),
    ce_trace_file=os.getenv('FLEXKV_CE_TRACE_FILE', './flexkv_ce_trace.jsonl'),
    ce_trace_max_blocks=int(os.getenv('FLEXKV_CE_TRACE_MAX_BLOCKS', 256)),
    enable_transfer_trace=bool(int(os.getenv('FLEXKV_TRANSFER_TRACE', 0))),

    lt_pool_initial_capacity=int(os.getenv('FLEXKV_LT_POOL_INITIAL_CAPACITY', 10000000)),
    refresh_batch_size=int(os.getenv('FLEXKV_REFRESH_BATCH_SIZE', 256)),
    rebuild_interval_ms=int(os.getenv('FLEXKV_REBUILD_INTERVAL_MS', 2000)),
    idle_sleep_ms=int(os.getenv('FLEXKV_IDLE_SLEEP_MS', 10)),
    lease_ttl_ms=int(os.getenv('FLEXKV_LEASE_TTL_MS', 30000)),
    safety_ttl_ms=int(os.getenv('FLEXKV_SAFETY_TTL_MS', 100)),
    renew_lease_ms=int(os.getenv('FLEXKV_RENEW_LEASE_MS', 4000)),
    reset_barrier_timeout_ms=int(os.getenv('FLEXKV_RESET_BARRIER_TIMEOUT_MS', 60000)),
    reset_barrier_poll_ms=int(os.getenv('FLEXKV_RESET_BARRIER_POLL_MS', 50)),

    nvcomp_batch_size=int(os.getenv('FLEXKV_NVCOMP_BATCH_SIZE', '0')),  # 0 = auto

    kv_shared_across_ranks_mode=os.getenv('FLEXKV_KV_SHARED_ACROSS_RANKS_MODE', 'sharded'),

    layerwise_notify_mode=os.getenv('FLEXKV_LAYERWISE_NOTIFY_MODE', 'hostfunc'),

    # Graceful shutdown timeout hierarchy (each layer waits for the next inner
    # layer plus a small buffer to avoid mid-unpin SIGKILL):
    #   sglang tokenizer wait   (SGLANG_SCHEDULER_SHUTDOWN_WAIT_S)  = 1200s
    #     > TM parent-side wait (FLEXKV_TRANSFER_MANAGER_SHUTDOWN_TIMEOUT_S) = 900s
    #       > per-worker wait   (FLEXKV_WORKER_SHUTDOWN_TIMEOUT_S)  = 600s
    # If you tune one, keep the ordering: worker < TM < scheduler-wait.
    worker_shutdown_timeout_s=float(os.getenv('FLEXKV_WORKER_SHUTDOWN_TIMEOUT_S', 600)),
    # Parent wait for TransferManager subprocess after sending shutdown command.
    # Must cover parallel worker unregister + a buffer over per-worker timeout.
    transfer_manager_shutdown_timeout_s=float(
        os.getenv('FLEXKV_TRANSFER_MANAGER_SHUTDOWN_TIMEOUT_S', 900)
    ),
)

@dataclass
class UserConfig:
    cpu_cache_gb: int = 16
    ssd_cache_gb: int = 0  # 0 means disable ssd
    ssd_cache_dir: Union[str, List[str]] = "./ssd_cache"
    enable_gds: bool = False
    enable_nixl: bool = False
    use_hugepage_cpu_buffer: bool = False
    use_hugepage_tmp_buffer: bool = False
    hugepage_size_bytes: int = 2 * 1024 * 1024
    mooncake_max_mr_size_bytes: int = 512 * 1024 * 1024 * 1024
    mooncake_mr_split_policy: str = "strict"
    enable_p2p_cpu: bool = False
    enable_p2p_ssd: bool = False
    enable_3rd_remote: bool = False
    use_mooncake_store_backend: bool = False
    mooncake_store_config_path: Optional[str] = None
    mooncake_store_pp_rank: int = 0
    mooncake_store_pp_size: int = 1
    mooncake_store_node_layer_start: int = 0
    mooncake_store_node_layer_end: int = 0
    mooncake_store_total_layers: int = 0
    mooncake_store_layout_version: str = ""

    # distributed zmq configs
    local_zmq_ip: Optional[str] = None
    local_zmq_port: Optional[int] = None
    # Redis configs (for KV sharing / metadata)
    redis_host: Optional[str] = None
    redis_port: Optional[int] = None
    local_ip: Optional[str] = None
    redis_password: Optional[str] = None
    node_ttl_seconds: Optional[int] = None
    # Override TRT's "auto": fp8/fp16/bf16/fp32 aliases, or packed nvfp4 (uint8).
    kv_cache_dtype: Optional[str] = None
    # DeepSeek-V4 SWA sidecar policy. Tri-state integer enum (breaking change:
    # bool True/False are no longer accepted):
    #   0 -> register nothing SWA-related (no SWA KV, no attention state,
    #        no indexer state). Suitable for unified_kv_triton where the GPU
    #        owns SWA entirely, or for A/B tests that skip FlexKV SWA I/O.
    #   1 -> register SWA KV only, skip attention/indexer compress-state
    #        sidecars.
    #   2 -> register SWA KV + attention state + indexer state (full sidecar).
    #   None (unset) -> normalized to 2 (preserve legacy default).
    # See _normalize_swa_multi_group() for the actual normalization.
    swa_multi_group: Optional[int] = None
    mamba: Optional[Dict[str, Any]] = None
    cpu_mamba_cache_ratio: float = 0.1

    enable_chunked_prefetch: bool = False
    prefetch_options: Optional[Dict[str, Any]] = None
    prefetch_max_sessions: int = 128
    prefetch_max_reserved_bytes: int = 512 * 1024 * 1024
    prefetch_max_pinned_bytes: int = DEFAULT_PREFETCH_MAX_PINNED_BYTES
    prefetch_result_ttl_s: float = 60.0
    cpu_swa_cache_ratio: float = DEFAULT_CPU_SWA_CACHE_RATIO

    # Standalone PCFS is a cold tier, not 3rd_remote distributed sharing.
    # None preserves an explicitly supplied CacheConfig value; JSON fields
    # must reach CacheConfig before deriving flags and validating capacity.
    enable_remote: Optional[bool] = None
    remote_cache_size_mode: Optional[str] = None
    remote_file_size: Optional[int] = None
    remote_file_num: Optional[int] = None
    remote_file_prefix: Optional[str] = None
    remote_cache_path: Optional[Union[str, List[str]]] = None
    remote_config_custom: Optional[Dict[str, Any]] = None
    num_remote_blocks: Optional[int] = None

    def __post_init__(self):
        if self.enable_remote is not None and type(self.enable_remote) is not bool:
            raise ValueError("enable_remote must be a boolean")
        if not 0 < self.cpu_mamba_cache_ratio < 1:
            raise ValueError("cpu_mamba_cache_ratio must be in (0, 1)")
        if self.cpu_cache_gb <= 0:
            raise ValueError(f"Invalid cpu_cache_gb: {self.cpu_cache_gb}")
        ratio = self.cpu_swa_cache_ratio
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 < ratio < 1:
            raise ValueError(f"cpu_swa_cache_ratio must be a number between 0 and 1 (exclusive), got {ratio!r}")
        if self.ssd_cache_gb < 0:
            raise ValueError(f"Invalid ssd_cache_gb: {self.ssd_cache_gb}")
        if self.ssd_cache_gb > 0 and self.ssd_cache_gb <= self.cpu_cache_gb:
            raise ValueError(f"Invalid ssd_cache_gb: {self.ssd_cache_gb}, "
                             f"must be greater than cpu_cache_gb: {self.cpu_cache_gb}.")
        if self.mooncake_max_mr_size_bytes <= 0:
            raise ValueError(
                "mooncake_max_mr_size_bytes must be positive, "
                f"got {self.mooncake_max_mr_size_bytes}"
            )
        if self.mooncake_mr_split_policy not in {"strict", "block_boundary"}:
            raise ValueError(
                "mooncake_mr_split_policy must be one of "
                "{'strict', 'block_boundary'}, got "
                f"{self.mooncake_mr_split_policy!r}"
            )
        if self.swa_multi_group is not None:
            # Breaking change: swa_multi_group is now an integer enum in {0, 1, 2}.
            # Reject bool explicitly (bool is a subclass of int in Python, so
            # this check MUST come before the int check).
            if isinstance(self.swa_multi_group, bool):
                raise ValueError(
                    "swa_multi_group has changed from bool semantics to an "
                    "int enum {0, 1, 2}. Please migrate: `true -> 2` (full "
                    "sidecar), `false -> 1` (SWA-only). "
                    f"got {self.swa_multi_group!r}"
                )
            if not isinstance(self.swa_multi_group, int):
                raise ValueError(
                    "swa_multi_group must be an int in {0, 1, 2} when "
                    f"configured, got {self.swa_multi_group!r} "
                    f"(type={type(self.swa_multi_group).__name__})"
                )
            if self.swa_multi_group not in (0, 1, 2):
                raise ValueError(
                    "swa_multi_group must be one of {0, 1, 2}, "
                    f"got {self.swa_multi_group!r}"
                )


def _normalize_swa_multi_group(value: Optional[int]) -> int:
    """Normalize a validated ``swa_multi_group`` enum value.

    - ``None`` (unset) -> ``2`` (preserve legacy default: full sidecar).
    - ``0`` / ``1`` / ``2`` -> unchanged.

    The caller MUST have already run the value through ``UserConfig`` (or
    perform equivalent type + range validation), otherwise this function
    passes through non-canonical values.
    """
    if value is None:
        return 2
    return int(value)

def parse_path_list(path_str: str) -> List[str]:
    paths = [p.strip() for p in path_str.split(';') if p.strip()]
    return paths

def _cpu_swa_cache_ratio_from_env() -> float:
    value = os.getenv('FLEXKV_CPU_SWA_CACHE_RATIO')
    if value is None:
        return DEFAULT_CPU_SWA_CACHE_RATIO
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"FLEXKV_CPU_SWA_CACHE_RATIO must be a number, got {value!r}") from exc


def load_user_config_from_file(config_file: str) -> UserConfig:
    # read json config file or yaml config file
    if config_file.endswith('.json'):
        with open(config_file) as f:
            config = json.load(f)
    elif config_file.endswith(('.yaml', '.yml')):
        with open(config_file) as f:
            config = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported config file extension: {config_file}")

    if 'ssd_cache_dir' in config:
        config['ssd_cache_dir'] = parse_path_list(config['ssd_cache_dir'])

    defined_fields = {f.name for f in fields(UserConfig)}
    known_config = {k: v for k, v in config.items() if k in defined_fields}
    extra_config = {k: v for k, v in config.items() if k not in defined_fields}
    if 'cpu_swa_cache_ratio' not in known_config:
        known_config['cpu_swa_cache_ratio'] = _cpu_swa_cache_ratio_from_env()

    user_config = UserConfig(**known_config)

    for key, value in extra_config.items():
        setattr(user_config, f"override_{key}", value)

    return user_config

def _parse_swa_multi_group_env(raw: Optional[str]) -> Optional[int]:
    """Parse ``FLEXKV_SWA_MULTI_GROUP`` env var into the tri-state int enum.

    Only ``"0"`` / ``"1"`` / ``"2"`` are accepted; ``None`` (unset) is passed
    through so the caller can fall back to the ``UserConfig`` default. Any
    other value (including legacy bool strings like ``"true"`` / ``"false"``)
    raises ``ValueError`` with a migration hint.
    """
    if raw is None:
        return None
    # Reject legacy bool strings and any non-canonical value up front so the
    # error surfaces at startup with a clear migration hint.
    if raw not in ("0", "1", "2"):
        raise ValueError(
            f"FLEXKV_SWA_MULTI_GROUP={raw!r} is invalid; must be one of "
            "{'0', '1', '2'} (bool 'true' / 'false' are no longer accepted; "
            "migrate as: 'true' -> '2', 'false' -> '1')"
        )
    return int(raw)


def load_user_config_from_env() -> UserConfig:
    swa_multi_group_env = os.getenv('FLEXKV_SWA_MULTI_GROUP')
    mamba_slots_env = os.getenv('FLEXKV_MAMBA_NUM_CPU_SLOTS')
    return UserConfig(
        mamba=({'num_cpu_slots': int(mamba_slots_env)} if mamba_slots_env is not None else None),
        cpu_mamba_cache_ratio=float(os.getenv('FLEXKV_CPU_MAMBA_CACHE_RATIO', '0.1')),
        enable_chunked_prefetch=bool(int(os.getenv('FLEXKV_ENABLE_CHUNKED_PREFETCH', 0))),
        prefetch_options=json.loads(os.getenv('FLEXKV_PREFETCH_OPTIONS', '{}')),
        prefetch_max_sessions=int(os.getenv('FLEXKV_PREFETCH_MAX_SESSIONS', 128)),
        prefetch_max_reserved_bytes=int(os.getenv('FLEXKV_PREFETCH_MAX_RESERVED_BYTES', 512 * 1024 * 1024)),
        prefetch_max_pinned_bytes=int(os.getenv(
            'FLEXKV_PREFETCH_MAX_PINNED_BYTES', DEFAULT_PREFETCH_MAX_PINNED_BYTES)),
        prefetch_result_ttl_s=float(os.getenv('FLEXKV_PREFETCH_RESULT_TTL_S', 60)),
        cpu_cache_gb=int(os.getenv('FLEXKV_CPU_CACHE_GB', 16)),
        cpu_swa_cache_ratio=_cpu_swa_cache_ratio_from_env(),
        ssd_cache_gb=int(os.getenv('FLEXKV_SSD_CACHE_GB', 0)),
        ssd_cache_dir=parse_path_list(os.getenv('FLEXKV_SSD_CACHE_DIR', "./flexkv_ssd")),
        enable_gds=(bool(int(os.getenv('FLEXKV_ENABLE_GDS', 0)))
                    and not _is_rocm_runtime()),
        enable_nixl=bool(int(os.getenv('FLEXKV_ENABLE_NIXL', 0))),
        use_hugepage_cpu_buffer=bool(int(os.getenv('FLEXKV_USE_HUGEPAGE_CPU_BUFFER', 0))),
        use_hugepage_tmp_buffer=bool(int(os.getenv('FLEXKV_USE_HUGEPAGE_TMP_BUFFER', 0))),
        hugepage_size_bytes=int(os.getenv('FLEXKV_HUGEPAGE_SIZE_BYTES', 2 * 1024 * 1024)),
        mooncake_max_mr_size_bytes=int(os.getenv(
            'FLEXKV_MOONCAKE_MAX_MR_SIZE_BYTES', 512 * 1024 * 1024 * 1024
        )),
        mooncake_mr_split_policy=os.getenv(
            'FLEXKV_MOONCAKE_MR_SPLIT_POLICY', 'strict'
        ),
        use_mooncake_store_backend=bool(int(os.getenv('FLEXKV_USE_MOONCAKE_STORE_BACKEND', 0))),
        mooncake_store_config_path=os.getenv('FLEXKV_MOONCAKE_STORE_CONFIG_PATH', None),
        kv_cache_dtype=os.getenv('FLEXKV_KV_CACHE_DTYPE', None),
        swa_multi_group=_parse_swa_multi_group_env(swa_multi_group_env),
    )

def convert_to_block_num(size_in_GB: float, block_size_in_bytes: int) -> int:
    return int(size_in_GB * 1024 * 1024 * 1024 / block_size_in_bytes)


def block_size_in_bytes_for_cache(
    model_config: ModelConfig,
    cache_config: CacheConfig,
    rank_info: Optional["RankInfo"] = None,
) -> int:
    """Bytes per CPU/SSD block for pool sizing.

    When ``layer_groups`` is set, sum exact per-group bytes after applying each
    group's block compression. Otherwise fall back to the uniform per-PP-stage
    estimate from ``rank_info``.
    """
    if model_config.layer_groups is not None:
        # Match KVCacheLayout._compute_kv_shape exactly.  Computing a rounded
        # per-token size first and multiplying it by tokens_per_block loses
        # bytes for compressed groups whenever the group contribution is not
        # divisible by compress_ratio.
        for gi, group in enumerate(model_config.layer_groups):
            if cache_config.tokens_per_block % group.compress_ratio != 0:
                raise ValueError(
                    f"layer_groups[{gi}].compress_ratio={group.compress_ratio} "
                    f"does not divide tokens_per_block="
                    f"{cache_config.tokens_per_block}"
                )
        return sum(
            (1 if getattr(group, "tp_replicated", False) else model_config.tp_size)
            * group.num_layers
            * model_config.kv_dim
            * (cache_config.tokens_per_block // group.compress_ratio)
            * group.num_kv_heads
            * group.head_size
            * (group.dtype or model_config.dtype).itemsize
            for group in model_config.layer_groups
        )
    if rank_info is None:
        raise ValueError(
            "rank_info is required when model_config.layer_groups is None")
    return rank_info.token_size_in_bytes_per_pp_stage * cache_config.tokens_per_block


def configure_mamba_pool(
    model_config: ModelConfig,
    cache_config: CacheConfig,
    layer_groups: List[LayerGroupSpec],
    pp_stage_group_counts: Optional[Tuple[int, ...]] = None,
) -> None:
    """Resolve independent state capacity from registered, actual tensor shapes.

    Mamba groups use tpb=1 and kv_dim=1; Full groups are deliberately untouched.
    Calling again is idempotent: the budget is never reduced in place.
    """
    if not layer_groups:
        raise ValueError("Mamba requires at least one registered state group")
    if (not cache_config.enable_cpu or cache_config.enable_gds or cache_config.enable_nixl
            or cache_config.enable_p2p_cpu or cache_config.enable_p2p_ssd
            or cache_config.enable_3rd_remote or cache_config.enable_kv_sharing
            or (cache_config.swa is not None and cache_config.swa.enabled)):
        raise ValueError("Mamba requires CPU staging without SWA/GDS/P2P/3rd_remote sharing")
    joint_cp = (
        model_config.pp_size > 1 and model_config.tp_size == 1
        and cache_config.mamba is not None and cache_config.mamba.draft_tail_pages > 0
        and (cache_config.mamba.draft_ring
             or (model_config.pp_size, model_config.cp_size) == (4, 2))
        and bool(model_config.layer_groups)
        and all(g.tp_replicated for g in model_config.layer_groups)
        and GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode == "sharded"
    )
    if model_config.nnodes != 1 or (model_config.cp_size != 1 and not joint_cp):
        raise ValueError("Mamba requires CP=nnodes=1 except single-node PP with a replicated joint draft tail")
    if pp_stage_group_counts is not None:
        counts_tuple = tuple(int(c) for c in pp_stage_group_counts)
        if (len(counts_tuple) != model_config.pp_size
                or any(c < 0 for c in counts_tuple)
                or sum(counts_tuple) != len(layer_groups)):
            raise ValueError(
                f"Invalid Mamba pp_stage_group_counts={counts_tuple} for "
                f"pp_size={model_config.pp_size}, len(layer_groups)={len(layer_groups)}"
            )
    else:
        counts_tuple = None
    if (model_config.num_kv_heads == 1 and model_config.tp_size > 1
            and GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode == "all_write"):
        raise ValueError("Mamba + MLA TP all_write is unsupported; use sharded or rank0_only")
    if (GLOBAL_CONFIG_FROM_ENV.enable_layerwise_transfer
            and cache_config.enable_remote
            and not cache_config.use_mooncake_store_backend):
        raise ValueError("Mamba layerwise remote restore is not supported; use CPU/SSD staging")
    for tier, enabled in (("cpu", True), ("ssd", cache_config.enable_ssd),
                          ("remote", cache_config.enable_remote)):
        if enabled and getattr(GLOBAL_CONFIG_FROM_ENV, f"{tier}_layout_type") != KVCacheLayoutType.BLOCKFIRST:
            raise ValueError(f"Mamba requires FLEXKV_{tier.upper()}_LAYOUT=BLOCKFIRST")
    if not 0 < cache_config.cpu_mamba_cache_ratio < 1:
        raise ValueError("cpu_mamba_cache_ratio must be in (0, 1)")
    for group in layer_groups:
        if (group.dtype is None or group.compress_ratio != 1 or group.num_layers <= 0
                or len(group.layer_indices) != group.num_layers
                or len(set(group.layer_indices)) != group.num_layers
                or any(i < 0 or i >= model_config.num_layers for i in group.layer_indices)
                or group.num_kv_heads <= 0 or group.head_size <= 0):
            raise ValueError("Invalid Mamba state group geometry/dtype")
        # The native GTensorHandler addresses rows in int64 units. Reject
        # shapes it cannot represent instead of truncating their byte stride.
        if (group.num_kv_heads * group.head_size * group.dtype.itemsize) % 8:
            raise ValueError("Mamba state rows must be 8-byte aligned for native transfer")
    cfg = cache_config.mamba or MambaPoolConfig()
    cfg.__post_init__()
    # Tail K/V groups already describe one whole page per region, expanded for
    # the window. Keep one copy of each; state retains one slice per TP rank.
    snapshot_bytes = sum(
        (1 if g.tp_replicated else model_config.effective_tp_size)
        * g.num_layers * g.num_kv_heads * g.head_size * g.dtype.itemsize
        for g in layer_groups
    )
    budget = int(cache_config._user_cpu_cache_gb * 1024 ** 3)
    if budget <= 0:
        raise ValueError("Mamba requires a positive cpu_cache_gb budget")
    full_bytes = block_size_in_bytes_for_cache(model_config, cache_config)
    requested = cfg._requested_slots or (cfg.num_cpu_slots, cfg.num_ssd_slots, cfg.num_remote_slots)
    slots = requested[0] or int(budget * cache_config.cpu_mamba_cache_ratio) // snapshot_bytes
    full_blocks = (budget - slots * snapshot_bytes) // full_bytes
    if slots < 1 or full_blocks < 1:
        raise ValueError("CPU budget must fit at least one Mamba slot and one Full KV block")

    def split_tier(tier: str, tier_budget: int, explicit_slots: int,
                   file_count: int) -> Tuple[int, int]:
        if tier_budget <= 0 or file_count <= 0:
            raise ValueError(f"Mamba {tier} requires a positive byte budget and file/device count")
        if explicit_slots and explicit_slots % file_count:
            raise ValueError(f"Mamba {tier} slots must be divisible by file/device count {file_count}")
        # The CPU's actual state fraction (including explicit slots) also
        # partitions cold-tier budgets. Round DOWN, never allocate padding.
        tier_slots = explicit_slots or ((tier_budget * slots // budget) // file_count * file_count)
        tier_full = ((tier_budget - tier_slots * snapshot_bytes) // full_bytes
                     // file_count * file_count)
        if tier_slots < file_count or tier_full < file_count:
            raise ValueError(f"{tier} budget must fit one Mamba slot and Full KV block per file/device")
        return tier_slots, tier_full

    ssd_slots, ssd_blocks = 0, cache_config.num_ssd_blocks
    if cache_config.enable_ssd:
        directories = cache_config.ssd_cache_dir
        device_count = 1 if isinstance(directories, str) and directories else len(directories or [])
        ssd_slots, ssd_blocks = split_tier(
            "SSD", int(cache_config._user_ssd_cache_gb * 1024 ** 3), requested[1], device_count)
    elif requested[1]:
        raise ValueError("mamba.num_ssd_slots requires enable_ssd")

    remote_slots, remote_blocks = 0, cache_config.num_remote_blocks
    remote_budget = cfg._remote_budget_bytes
    remote_paths = cache_config.remote_cache_path
    if cache_config.use_mooncake_store_backend:
        if requested[2]:
            raise ValueError("Mooncake Mamba capacity is cluster-managed; num_remote_slots must be 0")
    elif cache_config.enable_remote:
        file_count = cache_config.remote_file_num
        if file_count is not None and (type(file_count) is not int or file_count <= 0):
            raise ValueError("remote_file_num must be a positive integer")
        if remote_paths is None and cache_config.remote_file_prefix and file_count:
            remote_paths = [f"{cache_config.remote_file_prefix}_{i}" for i in range(file_count)]
        paths = [remote_paths] if isinstance(remote_paths, str) else remote_paths
        if not paths or any(not isinstance(path, str) or not path for path in paths):
            raise ValueError("Mamba PCFS requires remote_cache_path or remote_file_prefix/file_num")
        if len(set(paths)) != len(paths) or set(paths) & {path + "_mamba" for path in paths}:
            raise ValueError("Mamba PCFS paths must be unique and isolated from _mamba paths")
        if file_count is not None and (type(file_count) is not int or file_count != len(paths)):
            raise ValueError("remote_file_num must match remote_cache_path file count")
        file_count = len(paths)
        if cache_config.remote_cache_size_mode == "file_size":
            file_size = cache_config.remote_file_size
            if type(file_size) is not int or file_size <= 0:
                raise ValueError("Mamba PCFS remote_file_size must be positive bytes per file")
            # Historical remote_file_size is per PP-stage, per file, not
            # per layer or an extra per-pool allocation. Share that budget.
            remote_budget = file_size * file_count
        elif cache_config.remote_cache_size_mode == "block_num":
            if remote_budget is None:
                if type(remote_blocks) is not int or remote_blocks <= 0:
                    raise ValueError("Mamba PCFS block_num requires positive num_remote_blocks")
                remote_budget = remote_blocks * full_bytes
        else:
            raise ValueError("remote_cache_size_mode must be 'file_size' or 'block_num'")
        remote_slots, remote_blocks = split_tier("REMOTE", remote_budget, requested[2], file_count)
    elif requested[2]:
        raise ValueError("mamba.num_remote_slots requires enable_remote")

    cfg.enabled = True
    cfg._requested_slots = requested
    cfg._remote_budget_bytes = remote_budget
    cfg.num_cpu_slots, cfg.num_ssd_slots, cfg.num_remote_slots = slots, ssd_slots, remote_slots
    cfg.snapshot_bytes = snapshot_bytes
    cfg.layer_groups = layer_groups
    if counts_tuple is not None:
        cfg.pp_stage_group_counts = counts_tuple
    cache_config.mamba = cfg
    cache_config.enable_mamba_transfer = True
    cache_config.num_cpu_blocks = full_blocks
    cache_config.num_ssd_blocks = ssd_blocks
    cache_config.num_remote_blocks = remote_blocks
    cache_config.remote_cache_path = remote_paths
    if not getattr(cache_config, "_mooncake_layout_version_explicit", False):
        from flexkv.external.mooncake_store_keys import build_layout_fingerprint
        cache_config.mooncake_store_layout_version = build_layout_fingerprint(
            model_config, cache_config
        )


def recompute_cache_block_counts(
    model_config: ModelConfig,
    cache_config: CacheConfig,
    *,
    reserve_cpu_swa: bool = False,
) -> bool:
    """Recompute ``num_cpu_blocks`` / ``num_ssd_blocks`` from stored GB budgets.

    When requested, reserve the configured share of the CPU budget for complete SWA snapshots.
    No-op when ``layer_groups`` is unset (initial uniform estimate is final).
    Returns True if any block or SWA slot count changed.
    """
    if cache_config.mamba is not None and cache_config.mamba.enabled:
        def counts():
            return (cache_config.num_cpu_blocks, cache_config.num_ssd_blocks,
                    cache_config.num_remote_blocks, cache_config.mamba.num_cpu_slots,
                    cache_config.mamba.num_ssd_slots, cache_config.mamba.num_remote_slots)
        old_counts = counts()
        configure_mamba_pool(
            model_config,
            cache_config,
            cache_config.mamba.layer_groups,
            pp_stage_group_counts=cache_config.mamba.pp_stage_group_counts,
        )
        return old_counts != counts()
    if model_config.layer_groups is None:
        return False

    block_size_in_bytes = block_size_in_bytes_for_cache(
        model_config, cache_config)
    capacity_divisor = 1
    if (model_config.num_kv_heads == 1
            and GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode == "all_write"):
        capacity_divisor = max(
            1, model_config.effective_tp_size_per_node)

    changed = False

    if cache_config._user_cpu_cache_gb > 0:
        old_cpu = cache_config.num_cpu_blocks
        swa = cache_config.swa
        if reserve_cpu_swa and swa is not None and swa.enabled:
            if not swa.snapshot_bytes:
                raise ValueError("CPU SWA sizing requires registered snapshot geometry")
            cpu_budget_bytes = int(cache_config._user_cpu_cache_gb * 1024**3)
            slot_bytes = swa.snapshot_bytes * capacity_divisor
            swa_budget_bytes = int(cpu_budget_bytes * cache_config.cpu_swa_cache_ratio)
            num_swa_slots = swa_budget_bytes // slot_bytes
            swa_bytes = num_swa_slots * slot_bytes
            new_cpu = (cpu_budget_bytes - swa_bytes) // (block_size_in_bytes * capacity_divisor)
            if num_swa_slots == 0 or new_cpu == 0:
                raise ValueError(
                    "cpu_cache_gb and cpu_swa_cache_ratio must leave room for "
                    "at least one SWA snapshot and one FULL KV block")
            changed = num_swa_slots != swa.num_slots
            swa.num_slots = num_swa_slots
            flexkv_logger.info(
                f"CPU SWA budget: {swa_bytes} / {cpu_budget_bytes} B "
                f"(ratio={cache_config.cpu_swa_cache_ratio:g}, {num_swa_slots} slots, {slot_bytes} B/slot)")
        else:
            new_cpu = (
                convert_to_block_num(
                    cache_config._user_cpu_cache_gb, block_size_in_bytes)
                // capacity_divisor
            )
        if new_cpu != old_cpu:
            flexkv_logger.info(
                f"Recomputed num_cpu_blocks with layer_groups: "
                f"{old_cpu} -> {new_cpu} "
                f"(block_size={block_size_in_bytes} B)")
            cache_config.num_cpu_blocks = new_cpu
            changed = True

    if cache_config._user_ssd_cache_gb > 0:
        old_ssd = cache_config.num_ssd_blocks
        new_ssd = (
            convert_to_block_num(
                cache_config._user_ssd_cache_gb, block_size_in_bytes)
            // capacity_divisor
        )
        if new_ssd != old_ssd:
            flexkv_logger.info(
                f"Recomputed num_ssd_blocks with layer_groups: "
                f"{old_ssd} -> {new_ssd} "
                f"(block_size={block_size_in_bytes} B)")
            cache_config.num_ssd_blocks = new_ssd
            changed = True
            if (cache_config.num_ssd_blocks
                    % len(cache_config.ssd_cache_dir) != 0):
                cache_config.num_ssd_blocks = (
                    (cache_config.num_ssd_blocks
                     // len(cache_config.ssd_cache_dir) + 1)
                    * len(cache_config.ssd_cache_dir)
                )

    return changed


def update_default_config_from_user_config(rank_info: RankInfo,
                                           cache_config: CacheConfig,
                                           user_config: UserConfig) -> None:
    cache_config.cpu_mamba_cache_ratio = getattr(user_config, "cpu_mamba_cache_ratio", 0.1)
    if getattr(user_config, "mamba", None) is not None:
        cache_config.mamba = MambaPoolConfig(**user_config.mamba)
    cache_config.enable_chunked_prefetch = user_config.enable_chunked_prefetch
    cache_config.prefetch_options = user_config.prefetch_options
    cache_config.prefetch_max_sessions = user_config.prefetch_max_sessions
    cache_config.prefetch_max_reserved_bytes = user_config.prefetch_max_reserved_bytes
    cache_config.prefetch_max_pinned_bytes = user_config.prefetch_max_pinned_bytes
    cache_config.prefetch_result_ttl_s = user_config.prefetch_result_ttl_s
    block_size_in_bytes = block_size_in_bytes_for_cache(
        rank_info.model_config, cache_config, rank_info)

    assert user_config.cpu_cache_gb > 0
    assert user_config.ssd_cache_gb >= 0

    # MLA all_write mode: each logical KV block occupies N× physical space
    # on CPU/SSD (N GPUs each write a complete KV copy to distinct block slots).
    # To keep the physical memory budget (cpu_cache_gb / ssd_cache_gb) unchanged,
    # the logical block capacity must be divided by N.
    # This mirrors the C++ offset logic in tp_transfer_thread_group.cpp where
    # GPU i writes to cpu_startoff = i * chunk_size, requiring N slots per logical block.
    model_config = rank_info.model_config
    kv_shared_across_ranks_mode = GLOBAL_CONFIG_FROM_ENV.kv_shared_across_ranks_mode
    capacity_divisor = 1
    if model_config.num_kv_heads == 1 and kv_shared_across_ranks_mode == "all_write":
        num_gpus_per_node = model_config.effective_tp_size_per_node
        if num_gpus_per_node > 1:
            capacity_divisor = num_gpus_per_node
            flexkv_logger.info(
                f"[config] KV shared across ranks all_write mode: logical cpu/ssd capacity "
                f"÷{num_gpus_per_node} (each block occupies {num_gpus_per_node}× "
                f"physical space, total memory budget unchanged)"
            )

    # Store original GB values for deferred recomputation (when layer_groups become known)
    cache_config._user_cpu_cache_gb = user_config.cpu_cache_gb
    cache_config._user_ssd_cache_gb = user_config.ssd_cache_gb
    cache_config._block_counts_finalized = False
    cache_config.cpu_swa_cache_ratio = user_config.cpu_swa_cache_ratio

    cache_config.num_cpu_blocks = (
        convert_to_block_num(user_config.cpu_cache_gb, block_size_in_bytes)
        // capacity_divisor
    )
    cache_config.num_ssd_blocks = (
        convert_to_block_num(user_config.ssd_cache_gb, block_size_in_bytes)
        // capacity_divisor
    )

    flexkv_logger.info(
        f"[CacheConfig] GB->blocks conversion: "
        f"block_size={block_size_in_bytes} B; "
        f"cpu_cache_gb={user_config.cpu_cache_gb} -> num_cpu_blocks={cache_config.num_cpu_blocks}, "
        f"ssd_cache_gb={user_config.ssd_cache_gb} -> num_ssd_blocks={cache_config.num_ssd_blocks}"
    )

    cache_config.ssd_cache_dir = user_config.ssd_cache_dir
    cache_config.enable_ssd = user_config.ssd_cache_gb > 0
    cache_config.enable_gds = user_config.enable_gds
    cache_config.enable_nixl = user_config.enable_nixl
    cache_config.use_hugepage_cpu_buffer = user_config.use_hugepage_cpu_buffer
    cache_config.use_hugepage_tmp_buffer = user_config.use_hugepage_tmp_buffer
    cache_config.hugepage_size_bytes = user_config.hugepage_size_bytes
    cache_config.mooncake_max_mr_size_bytes = user_config.mooncake_max_mr_size_bytes
    cache_config.mooncake_mr_split_policy = user_config.mooncake_mr_split_policy
    cache_config.enable_p2p_cpu = user_config.enable_p2p_cpu
    cache_config.enable_p2p_ssd = user_config.enable_p2p_ssd
    cache_config.enable_3rd_remote = user_config.enable_3rd_remote
    for name in ("enable_remote", "remote_cache_size_mode", "remote_file_size",
                 "remote_file_num", "remote_file_prefix", "remote_cache_path",
                 "remote_config_custom", "num_remote_blocks"):
        value = getattr(user_config, name, None)
        if value is not None:
            setattr(cache_config, name, value)
    cache_config.use_mooncake_store_backend = user_config.use_mooncake_store_backend
    cache_config.mooncake_store_config_path = user_config.mooncake_store_config_path
    cache_config.mooncake_store_pp_rank = int(rank_info.pp_rank)
    cache_config.mooncake_store_pp_size = int(rank_info.model_config.pp_size)
    cache_config.mooncake_store_total_layers = int(rank_info.model_config.num_layers)
    if int(rank_info.model_config.nnodes) == 1:
        cache_config.mooncake_store_node_layer_start = 0
        cache_config.mooncake_store_node_layer_end = int(rank_info.model_config.num_layers)
    explicit_lv = str(getattr(user_config, "mooncake_store_layout_version", "") or "")
    if explicit_lv:
        cache_config.mooncake_store_layout_version = explicit_lv
        cache_config._mooncake_layout_version_explicit = True
    # Update derived flags after setting p2p and remote configs
    cache_config.enable_kv_sharing = (cache_config.enable_p2p_cpu or
                                      cache_config.enable_p2p_ssd or
                                      cache_config.enable_3rd_remote)
    cache_config.enable_remote = (getattr(cache_config, "enable_remote", False) or cache_config.enable_3rd_remote or
                                  cache_config.use_mooncake_store_backend)

    if cache_config.use_mooncake_store_backend:
        flexkv_logger.info(
            "Mooncake store: Full KV and sidecar REMOTE2H is prefetch-only; "
            "compute GET will force ignore_remote"
        )

    if cache_config.num_ssd_blocks % len(cache_config.ssd_cache_dir) != 0:
        cache_config.num_ssd_blocks = \
            (cache_config.num_ssd_blocks // len(cache_config.ssd_cache_dir) + 1) * len(cache_config.ssd_cache_dir)
        flexkv_logger.warning(f"num_ssd_blocks is not a multiple of num_ssd_devices, "
                              f"adjust num_ssd_blocks to {cache_config.num_ssd_blocks}")

    if not cache_config.enable_cpu:
        raise ValueError("enable_cpu must be True")
    # SSD and REMOTE are peer cold tiers under CPU (H2DISK vs H2REMOTE);
    # enabling remote does not require a local SSD mid-tier.
    if not cache_config.enable_cpu and not cache_config.enable_gds:
        raise ValueError("enable_gds must be True if enable_cpu is False")
    if cache_config.enable_gds and not cache_config.enable_ssd:
        raise ValueError("enable_ssd must be True if enable_gds is True")
    if cache_config.enable_kv_sharing and cache_config.enable_gds:
        raise ValueError(
            "enable_kv_sharing and enable_gds cannot be used at the same time"
        )

    if cache_config.enable_remote and not cache_config.use_mooncake_store_backend:
        if cache_config.remote_cache_path is None:
            if cache_config.remote_file_prefix is None:
                raise ValueError(
                    "remote_file_prefix must be provided when remote_cache_path is None"
                )
            if (cache_config.remote_file_num is None
                    or cache_config.remote_file_num <= 0):
                raise ValueError("remote_file_num must be a positive integer")
            cache_config.remote_cache_path = [
                f"{cache_config.remote_file_prefix}_{i}"
                for i in range(cache_config.remote_file_num)
            ]

        if cache_config.remote_cache_size_mode not in ("block_num", "file_size"):
            raise ValueError(
                f"remote_cache_size_mode must be 'block_num' or 'file_size', "
                f"got {cache_config.remote_cache_size_mode!r}"
            )

        if cache_config.remote_cache_size_mode == "file_size":
            if cache_config.remote_file_size is None:
                raise ValueError(
                    "remote_file_size must be set when remote_cache_size_mode == 'file_size'"
                )
            if (cache_config.remote_file_num is None
                    or cache_config.remote_file_num <= 0):
                raise ValueError("remote_file_num must be a positive integer")
            cache_config.num_remote_blocks = (
                cache_config.remote_file_size // block_size_in_bytes
                * cache_config.remote_file_num
            )
            flexkv_logger.info(
                f"num_remote_blocks derived from remote_file_size "
                f"(per-pp-stage, num_layers_per_pp_stage="
                f"{rank_info.num_layers_per_pp_stage}): "
                f"remote_file_size={cache_config.remote_file_size}, "
                f"remote_file_num={cache_config.remote_file_num}, "
                f"block_size_in_bytes={block_size_in_bytes} "
                f"-> num_remote_blocks={cache_config.num_remote_blocks}"
            )

        if (cache_config.num_remote_blocks is None
                or cache_config.num_remote_blocks <= 0):
            raise ValueError(
                "num_remote_blocks must be a positive integer "
                "(file_size mode: derived above from remote_file_size; "
                "block_num mode: set it explicitly)"
            )

    # Update distributed zmq and Redis configs if provided in user_config
    if user_config.local_zmq_ip is not None:
        cache_config.local_zmq_ip = user_config.local_zmq_ip
    if user_config.local_zmq_port is not None:
        cache_config.local_zmq_port = user_config.local_zmq_port
    if user_config.redis_host is not None:
        cache_config.redis_host = user_config.redis_host
    if user_config.redis_port is not None:
        cache_config.redis_port = user_config.redis_port
    if user_config.local_ip is not None:
        cache_config.local_ip = user_config.local_ip
    if user_config.redis_password is not None:
        cache_config.redis_password = user_config.redis_password
    if user_config.node_ttl_seconds is not None:
        cache_config.node_ttl_seconds = user_config.node_ttl_seconds

    global_config_attrs = set(vars(GLOBAL_CONFIG_FROM_ENV).keys())
    for attr_name in dir(user_config):
        if attr_name.startswith('override_'):
            global_attr_name = attr_name[9:]  # len('override_') = 9
            if global_attr_name in global_config_attrs:
                attr_value = getattr(user_config, attr_name)
                original_value = getattr(GLOBAL_CONFIG_FROM_ENV, global_attr_name)

                original_type = type(original_value)

                try:
                    if original_type is bool:
                        if isinstance(attr_value, str):
                            attr_value = attr_value.lower() in ('true', '1', 'yes')
                        else:
                            attr_value = bool(int(attr_value))
                    elif issubclass(original_type, Enum):  # KVCacheLayoutType
                        if isinstance(attr_value, str):
                            attr_value = original_type(attr_value.upper())
                        elif not isinstance(attr_value, original_type):
                            attr_value = original_type(attr_value)
                    else:
                        attr_value = original_type(attr_value)
                except (ValueError, TypeError) as e:
                    raise ValueError(f"Cannot convert config value '{attr_value}' to type {original_type.__name__} "
                                    f"for config '{global_attr_name}': {e}") from e

                setattr(GLOBAL_CONFIG_FROM_ENV, global_attr_name, attr_value)
                flexkv_logger.info(f"Override environment variable: {'FLEXKV_' + global_attr_name.upper()} "
                                   f"to {attr_value} from config file.")
            else:
                raise ValueError(f"Unknown config name: {global_attr_name} in config file, "
                                 f"available config names: {global_config_attrs}")


@dataclass
class MooncakeTransferEngineConfig:
    engine_ip: str
    engine_port: int
    metadata_backend: Union[str, None]
    metadata_server: str
    metadata_server_auth: str
    protocol: str
    device_name: str
    # redis_server: str
    # redis_db: int
    # redis_auth: str


    @staticmethod
    def from_file(file_path: str) -> "MooncakeTransferEngineConfig":
        """Load the config from a JSON file."""
        with open(file_path) as fin:
            config = json.load(fin)
        return MooncakeTransferEngineConfig.from_dict(config)


    @staticmethod
    def load_from_env(env_name: str) -> "MooncakeTransferEngineConfig":
        """Load config from a file specified in the environment variable."""
        config_file_path = os.getenv(env_name)
        if config_file_path is None:
            raise ValueError(
                "The environment variable 'MOONCAKE_CONFIG_PATH' is not set."
            )
        return MooncakeTransferEngineConfig.from_file(config_file_path)


    @staticmethod
    def from_dict(config: dict) -> "MooncakeTransferEngineConfig":
        """Load the config from a JSON file."""
        return MooncakeTransferEngineConfig(
            engine_ip=config.get("engine_ip", "127.0.0.1"),
            engine_port=config.get("engine_port", 5555),
            metadata_backend=config.get("metadata_backend", "redis"),
            metadata_server=config.get("metadata_server", "redis://127.0.0.1:6380"),
            metadata_server_auth=config.get("metadata_server_auth", "yourpass"),
            protocol=config.get("protocol", "rdma"),
            device_name=config.get("device_name", ""),
            # redis_server=config.get("redis_server", "redis://127.0.0.1:6379"),
            # redis_db=config.get("redis_db", 0),
            # redis_auth=config.get("redis_auth", "yourpass"),
        )
