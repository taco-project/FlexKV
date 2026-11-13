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
