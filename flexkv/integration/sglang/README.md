# Using FlexKV with SGLang

[中文文档](README_zh.md)

## Version compatibility

There are two different SGLang integration paths. Choose the one that matches
your model.

> Status last checked: August 26, 2026.

| Use case | SGLang version | Patch required? |
| --- | --- | --- |
| Standard models | SGLang `v0.5.16` or later, or a recent `main` | No |
| DeepSeek V4 | SGLang PR [#31781](https://github.com/sgl-project/sglang/pull/31781) plus the [radix-restore follow-up](https://github.com/XingLiu1/sglang/pull/3), pinned to commit [`2764e91`](https://github.com/XingLiu1/sglang/commit/2764e9198ec258a26be89bea633d432d18a5f926) | No local patch; use the pinned SGLang commit |

### Standard models: use upstream SGLang directly

The base FlexKV integration was merged into upstream SGLang by
[sglang#29701](https://github.com/sgl-project/sglang/pull/29701) and is included
in SGLang `v0.5.16` and later. Do **not** apply
`sglang_flexkv_connector.patch` to these versions.

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
git checkout v0.5.16  # or use a newer release/main
```

### DeepSeek V4: pin the unmerged SGLang adaptation

FlexKV's DeepSeek V4 support is present on FlexKV `main` (merged by
[FlexKV#225](https://github.com/taco-project/FlexKV/pull/225)), but the matching
SGLang adaptation has **not** been merged upstream yet. Until
[sglang#31781](https://github.com/sgl-project/sglang/pull/31781) is merged, fetch
the PR and pin the commit below instead of using an SGLang release or `main`
alone:

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
git fetch origin pull/31781/head
git remote add xingliu https://github.com/XingLiu1/sglang.git
git fetch xingliu fix/flexkv-radix-restore-ownership
git checkout -b flexkv-dsv4 2764e9198ec258a26be89bea633d432d18a5f926
```

The follow-up keeps layerwise restore ownership with the admitted request until
normal cache completion. This avoids attaching GPU slots to the radix tree
during pre-admission prefix lookup and prevents duplicate-prefix requests from
leaving a stale evictable leaf. The functionally identical pre-format commit
passed the focused tests on MI308X; the final pin only adds Black formatting.
Its preceding candidate also passed the reduced/full Day 675 crash
validation; that candidate differed only by a defensive check in generic
`radix_cache.py`, which was removed during final review. The full replay was not
repeated after that review-only removal.

Use this with the current public FlexKV `main` branch, or with this internal branch after the SGLang integration sync is merged:

```bash
git clone https://github.com/taco-project/FlexKV-internal.git
cd FlexKV-internal
git checkout master
```

The PR is still under development, so check its status before updating the
pinned SGLang commit. DeepSeek V4's unified-KV layout and `--enable-hisparse`
are not supported by that commit.

## Launch

After installing SGLang and FlexKV, create a FlexKV configuration file. For
example:

```yaml
# flexkv_config.yaml
cpu_cache_gb: 16
```

Launch SGLang with the built-in FlexKV backend:

```bash
python -m sglang.launch_server \
  --model-path <model> \
  --enable-flexkv \
  --flexkv-config-file /path/to/flexkv_config.yaml \
  # ... other SGLang arguments
```

The equivalent explicit backend option is
`--radix-cache-backend flexkv`. See SGLang's
[`flexkv/README.md`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/flexkv/README.md)
for detailed configuration and validation instructions.

## Integration boundary

The core FlexKV connector logic (`FlexKVComm` and `FlexKVConnector`) lives in
this directory:

| File | Description |
|------|-------------|
| `comm.py` | 3-axis (PP × CP × TP) cross-rank communication layer |
| `connector.py` | `FlexKVConnector` wrapping `KVManager` for SGLang |

SGLang's `storage/flexkv/__init__.py` dynamically loads the connector from
`flexkv.integration.sglang.connector` via `importlib`, so future FlexKV logic
changes typically only require updating the FlexKV repo.

Set `FLEXKV_ENABLE_COLLECTIVE_SYNC=0` to disable cross-rank sync
(scatter/barrier/all_reduce). In deployments without Pipeline Parallelism (PP),
disabling it reduces sync overhead and improves performance.

## About the patch in this directory

`sglang_flexkv_connector.patch` is retained only as a legacy reference for the
old pre-upstream integration. It is not required for supported SGLang releases,
and it must not be used for the DeepSeek V4 path above.

## DSA layer split

With SGLang `--enable-dsa-cache-layer-split`, FlexKV transfers each complete
KV page through its explicit layer owner (legacy pools use
`original_layer_id % CP`). It retains CP
registration identities and notifies every rank after each original layer
is restored. Non-owned buffers use explicit empty handles, without CUDA IPC
export. Only active Index-K layers are registered, with their original layer
IDs; this layout is independent of `FLEXKV_DEDUP_INDEXER_GROUP`.

The initial topology is one node, PP=1, attention TP=1 and CP>1 (SGLang
TP4/CP4 or TP8/CP8), single-head combined KV, with CPU-staged transfers.
Mixed attention TP×CP, multiple nodes, PP, GDS/NIXL and `all_write` fail before
registration. Update both Python and the native extension; the connector
checks the extension's layer-sharded capability before registration.

See [the Chinese guide](README_zh.md#dsa-layer-splitcp-按层切分) for launch flags.
`tests/test_dsa_layer_split_roundtrip.py` checks cross-process CP2/4/8
byte-exact roundtrips and per-rank completion notifications, with CE/SM and
hostfunc/polling. Model accuracy, performance and deployment acceptance
require separate evaluation.

Replicated NextN/MTP draft pools can join a layer-split target registration.
Each draft layer receives one transfer-only logical layer per CP replica,
owned by that rank. This preserves different rank-local bytes without changing
the model's GPU arena or inserting a broadcast into the model stream. A
78-layer target with one draft layer at CP4 has 82 transfer-layer IDs; it still
has one model draft layer. KV/indexer rows join existing physical groups when
their layout and ownership semantics match, or use sidecar groups within the
same cache entry. Host block sizing includes all replicas, and target/draft
completion counters drain every member before retiring the restore. The cache
format fingerprint includes the owner plan and replica topology.

This path uses the existing layer-sharded native ABI and host/remote pool,
with no separate draft index or storage budget. It requires ordinary replicated
MLA/DSA draft pools covering the target allocator's slot space. Fused/request
rings, draft SWA pools and independently layer-sharded draft pools remain
unsupported. `test_replicated_draft_roundtrip` checks distinct per-rank draft
bytes after slot poisoning, for packed/sidecar and whole/layerwise transfers.


### Read-only prefix observation

`pending_probe_plan(observed_times, interval=0.5)` makes the sync leader choose
which observations to refresh and shares that decision before any TP metadata
collective. All participating ranks must call the observation API together.
`peek_cpu_prefix_tokens(token_ids, token_mask, namespace=None)` queries only
local CPU metadata and releases the temporary matching task/pins. It does not
start a restore, query the remote Store or create per-request lookup ownership.
The return is page-aligned: `0` means a known miss; `None` means unavailable and
must not be interpreted as zero pending compute. The caller owns scheduling and
metric refresh policy. Run `pytest tests/test_sglang_read_only_prefix_probe.py`
in a configured FlexKV environment to exercise ownership and TP-message rules.


### DeepSeek V4.1 Flash on ROCm

The internal connector registers Flash c1/c2 KV pools, independent FP4 indexer
payload/scale groups, and paged SWA/state sidecars. Physical indexer blocks are
normalized to the full-KV page size. Per-request Flash states are not persistent
prefix data. A single ROCm wheel serves the two serving modes. The connector
reads `FLEXKV_SWA_MULTI_GROUP` when building the runtime configuration.

| SGLang KV layout | Runtime configuration | SDK registration |
| --- | --- | --- |
| Native paged SWA | `FLEXKV_SWA_MULTI_GROUP=2` | FULL and indexer groups plus paged SWA and eligible state sidecars |
| Encoder Replay RequestWindow | `FLEXKV_SWA_MULTI_GROUP=0` | FULL and indexer groups, with the SWA plane and its transfer disabled |

When the model has a request-private window and exposes no paged SWA pool, the
connector disables the SWA plane before registering any cache groups. SGLang
owns request-window replay, the final-only FULL publishing policy, and the
Mooncake Prefill-to-Decode tail handoff. The G16 integration keeps the early
CPU prefix probe and prepared-prefix reuse from FlexKV !17. The historical
`FLEXKV_SWA_MULTI_GROUP=1` value still selects
paged SWA without compressor sidecars.

The hybrid SGLang adapter may supply `store_kv(..., swa_indices=...)`: this is a
CPU int64 checkpoint-time translation with one entry per FULL token, including
unmapped zero entries. The connector applies the same PUT unmatched mask to
FULL and SWA before selecting the live SWA tail. Existing callers can omit the
argument and retain synchronous translation. Asynchronous mapping is supported
without PP; PP keeps the existing synchronous path.

`sync_ready_store_rids(..., require_all_ranks=True)` intersects the leader's
ready prefix with every rank's producer-stream fence. Source-node receipts must
remain live through D2H completion, including after a local `wait_store` or a
failed/timed-out wait. Only the synchronized completion sweep retires ownership.

The HSA layerwise backend, CE H2D, batch layerwise restore, and existing indexer
registration optimizations remain shared with HY4. This port changes no C++ ABI
and adds no requirement to disable HIP CP4 or TBO. CPU metadata observations are
opt-in; see `docs/design/cpu_prefix_observation.md`. Flash L3 and model-output
equivalence require separate validation.


Flash CP sharding also uses the opt-in HSA layerwise backend. For single-head shared
KV, every CP rank reads the canonical CPU region (rank offset zero), matching
the existing CE path; the `sharded` mode name does not imply per-TP-head offsets. Uniform layer-first SWA
and heterogeneous block-first SWA/state pools keep independent source mappings,
registration boundaries and pitches. The backend validates both complete plans
before submitting any rectangle, then publishes a layer only after its main,
indexer and SWA rectangles on all ranks have completed. Unsupported layouts or
fragmentation fall back to HIP before submission; native submission errors drain
and fail, without launching a second copy path. Existing HY4 layer-sharded plans
retain their original single-owner geometry. No C++ ABI change is needed.

## Draft-cache adapter contract

Pair a draft-aware SGLang adapter with a connector exposing
`supports_draft_cache = True`. The adapter forwards the ordered union of
packed and sidecar device pools, deduplicating by object identity; a distinct
sidecar must not be lost when packed pools are also present. Separate Mamba
draft state, fused/request-ring envelopes and unsupported sharded draft pools
are rejected rather than treated as target-only hits.

The SDK chooses physical packing and retains every active Index-K layer's
original logical ID. Skip-topk layers may be empty or alias an earlier active
buffer. Paged draft SWA must share the target mapping, page size and sufficient
physical capacity; two missing mappings are not a shared-slot contract. All
supported members use the existing cache entry, budget and completion path.

| SDK | Ordinary replicated MLA/DSA and paged DSpark SWA | DSA CP layer split |
| --- | --- | --- |
| Public FlexKV | Supported by the draft-aware grouped registration | Explicitly rejected: native per-layer owners are unavailable |
| FlexKV-internal | Supported by the draft-aware grouped registration | Single-node PP1, attention TP1, CP>1; ordinary replicated drafts, owner-aware native ABI required |

The public SGLang adapter retains its public namespace schema. Internal
`master_dev` and `main-20260922` adapters use `sglang:radix:v1` with JSON
extra-key/salt components and the optional draft-format prefix. Native ABI,
GPU transfer, full-model quality and production throughput remain separate
validation boundaries; a connector capability flag alone proves none of them.

### Prefetch byte budget

`prefetch_max_pinned_bytes` is the single configurable residency ceiling,
with a default of **137438953472 bytes (128 GiB)**. The existing environment
spelling is `FLEXKV_PREFETCH_MAX_PINNED_BYTES`. An explicit value is honored;
for example, an existing 2 GiB setting remains 2 GiB until removed or updated.
No request-count window or second byte-limit setting is introduced.

The effective budget is:

```text
min(prefetch_max_pinned_bytes,
    max(0, floor(actual Full-KV L2 block count / 2) - 1) * physical block bytes)
```

The half-pool bound is rounded down to whole blocks; one additional block is
left for foreground work. Backend and paired SGLang admission share
`resolve_prefetch_budget`. Sizing includes compressed groups, registered
SWA/state snapshots and all_write replicas, within the existing pool.

SGLang defaults to `timeout`; the example above selects it explicitly.
Standalone `PrefetchOptions` retains its `wait_complete` API default.
The backend pool's shared pin/reservation ledger counts in-flight and completed,
unconsumed data. The existing staging-byte limit separately bounds concurrent
transfers; completed blocks move to pin credit and later windows can refill.
Cancellation still drains, foreground GET references protect H2D sources, and
physical Full/SWA allocators retain backpressure.
