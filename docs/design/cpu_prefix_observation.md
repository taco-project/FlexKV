# Local CPU prefix observations

The pending-prefix observer estimates how much work is left in SGLang's waiting
queue. It does not need the GET plan and cache-node pin used for a restore.
`FlexKVConnector.peek_cpu_prefix_batch` provides this observation separately from
the existing admission and transfer APIs.

The paired SGLang adapter enables this path with
`FLEXKV_PENDING_PROBE_BATCH=1` on every scheduler rank; it is disabled by default.
It refreshes every due request in one pass, without a per-pass sampling cap.
The existing `pending_probe_plan` still chooses a common due list on the sync
leader. One probe RPC and one result manifest replace per-item GET/cancel calls.

The leader builds namespace-seeded cumulative hashes with `SequenceMeta` and
sends the signed-int64 index representation, page geometry, requested block
range, and SWA requirement. Server validation rejects invalid geometry or ranges
per item. Valid items in the same batch can still return an observation.

The task-runtime owner first publishes completed transfers once. Under the
cache-tree lock, the probe reads ready local Full-KV prefixes and, when requested,
the exact reusable SWA checkpoint. It uses `update_cache_info=False`: observing a
prefix does not promote Full-KV or SWA LRU. It creates no task, transfer graph,
cache-block allocation, pin, SWA reservation, or result lease. The returned
length is an observation; normal admission must validate and prepare its own GET.

This implementation supports local `CacheEngineAccel` without P2P hierarchy.
Other index configurations return unavailable observations. Before its first
batch request, `KVDPClient` discovers support through the existing isolated
`PrefetchControlRequest` envelope. An older server can reject that action using
its normal error response without receiving an unrecognized probe request class.
Support is cached for the client lifetime; a failed discovery reports unavailable
until the client is recreated. This discovery is separate from chunked-prefetch
capability and does not require chunked prefetch to be enabled.

Validation covers native GET parity, namespace and range isolation, unready
prefixes, partial errors, page-size mismatches, Full/SWA ownership, LRU eviction,
client negotiation, and rank manifests. The implementation is ported from
`1721adc7726fa1f0e7d4e200b01163f5c5314414`. Its CPU replay measurements are not
reproduced by this Flash integration change; live model performance must be
measured separately.

## DSV4.1 G16 integration

The G16 real 2P1D replay used this branch's prepared-prefix and queued
asynchronous CPU probe runtime changes at `f9373f12221c`. The image
used the same runtime patch. The companion
[SGLang !155](https://git.woa.com/taco/sglang/-/merge_requests/155)
contains the Prefill startup profile, CPU/NUMA settings and exact replay
configuration.

The companion profile sets `SGLANG_FLEXKV_EARLY_CPU_PEEK=1`,
`FLEXKV_L2_ADMISSION_PEEK=0`, `FLEXKV_PENDING_PROBE_BATCH=0`,
`FLEXKV_PREFILL_CAPACITY_PREFILTER=0` and
`FLEXKV_PREFILL_BATCH_STORE_VOTES=1`. SGLang disables its dependent batch
device-miss check when the capacity prefilter is disabled. The prefetch data
session cap is `FLEXKV_PREFETCH_DATA_CONCURRENCY=0`. The Mooncake GET
concurrency is 2. These two settings constrain different stages.

The measured G16 used `FLEXKV_PREFILL_CAPACITY_PREFILTER=1`. Its 4× score
window completed 16.88 requests/s with 230,532 new
Prefill tokens/s. The independent trace measured four-device idle
P95 at 228 ms for P0 and 293 ms for P1. The 180-second 2.75× score
after drain completed 15.65 requests/s with 241,591 new Prefill
tokens/s. G16 and its same-image G9 control use the same FlexKV
runtime. The G16 deployment uses NUMA-local CPU placement. The trace
windows show remaining admission and inter-step latency.
