# Chunked prefetch — API and lifecycle reference

Read the [Chinese implementation guide and sequence diagrams](chunked_prefetch.md) first.
This reference retains the detailed interface and ownership contracts.

When chunked prefetch is enabled, SGLang routes the configured `wait_complete`
policy to the original whole-task `prefetch_async` API and disables the chunk
runtime before creating KVManager.
`timeout`, `best_effort`, and `dynamic_etc` use the session API below. An explicit FlexKV policy
takes precedence over SGLang's policy argument. The explicit session API retains
its existing `wait_complete` support for direct callers; SGLang's whole-task
route does not use it. An external KVServer retains its own runtime configuration;
clients do not reconfigure an already running server. With the feature flag off,
SGLang always uses the original path; setting a timeout policy alone does not
enable chunking or deadline-based stopping.

## Scope and semantics

This opt-in implementation adds chunked policies to node-local Mooncake → CPU
prefetch, including Full+SWA checkpoint publication.
The existing prefetch API remains available. SSD, P2P, multi-node and TRT remote
mode are rejected when chunked prefetch is enabled. SWA requires the C++ radix
engine and registered SWA transfer buffers; multi-group state also requires the
adapter-inferred `SWAPoolConfig.snapshot_bytes` for reservation accounting. No GPU
kernel or graph submission protocol changes; Mooncake read results carry an
optional worker-side bandwidth sample.

| Policy | When admission stops | When the caller may consume the result |
| --- | --- | --- |
| `wait_complete` | All planned chunks claimed, or backend/capacity failure | All claimed graphs have reached terminal and publication has finished |
| `timeout` | Monotonic budget expires; checked again immediately before claim | After the claimed window drains |
| `best_effort` | Scheduler demand, when the request is considered for admission | After the claimed window drains |
| `dynamic_etc` | Queued scheduler chooses recompute, or the hard deadline expires | Queued admission can use the committed prefix while the claimed window drains |

`timeout` bounds admission, **not total response latency**. The sealed window
includes graphs in the local outbox, IPC pipe, transfer-manager queue, and worker.
There is no hard cancellation of an active transfer. A failed/uncertain sender
stops the runtime and retains buffers; retrying ambiguous submissions is forbidden.

Capacity exhaustion may produce an empty/partial result even for `wait_complete`.
Only a continuous, successfully published prefix can be returned. Out-of-order
completed chunks retain their allocation/credit until their preceding chunks are
resolved. A failed block closes the usable prefix; later chunks are drained and
recycled. Aborted requests may leave successfully fetched bytes in the cache.
Reset/shutdown discard unpublished inflight chunks.

Keep the model, weights, dtype, TP size, and KV layout consistent for a shared
Mooncake pool. The existing BLOCKFIRST payload is partitioned by TP, but its key
does not fingerprint that layout. H20 validation reproduced incorrect output
when TP2 consumed TP1-written KV. Use separate stores (or namespaces with the
direct API) when changing these settings; the SGLang adapter currently needs a
separate store because its foreground path does not propagate namespaces. This
implementation does not change the existing storage key format or transcode KV.

## Components and ownership

- `prefetch/types.py`: immutable, pickle-safe handles, options, capabilities, and snapshots.
- `prefetch/policy.py`: startup policy registry; frozen when the first coordinator starts.
- `prefetch/coordinator.py`: parent sessions, fair bounded admission, seal/drain,
  contiguous publication, leases, and terminal retention.
- `prefetch/planner.py`: async full-chain hashing/metadata query, lazy detached CPU
  allocation, one existing REMOTE2H graph per chunk, and existing deferred-insert commit.
- `prefetch/runtime.py`: a single owner thread for all task state/completions;
  one bounded sender outbox for each existing transfer handle.
- `kvtask.py`: dispatches foreground GET/PUT/match/launch/cancel and completions to
  that owner when enabled. Active tasks have no TTL; only terminal legacy results
  retain the old bounded expiry behavior.
- `kvmanager.py` / `server/*`: equivalent direct and server/client APIs; independent
  per-call local ZMQ control sockets, ownership checks, and nonblocking legacy wait
  registration so a pending wait does not prevent stop/progress RPCs.
- `integration/sglang/connector.py`: leader submits/progresses; ranks receive the
  same handle/terminal snapshot; a held foreground GET takes over the result lease.

The transfer handle still receives `submit_batch(List[TransferOpGraph])`. A
window of two chunks overlaps next-chunk planning/submission with current transfer;
multiple sessions' graphs can share a batch. This is the TBO-inspired pipeline
mechanism. An end-to-end speedup has not been established by the completed correctness tests.

The runtime polls existing non-selectable completion handles every 2 ms while
prefetch or a RUNNING graph is active, including asynchronous PUT tails. It fills
another window slot immediately when possible. Without active work it waits for
a command or the next retained-result expiry, avoiding idle polling beside TP0.
Commands wake it immediately; held GET plans do not require polling. Foreground planning remains
serialized by the owner; a long synchronous foreground operation or an in-flight
SDK metadata call is not preempted. Metadata hashing/query runs in its own executor
without the radix lock and stops between bounded query batches. SDK call latency
also affects shutdown of that executor.

## Interface

```python
import numpy as np
from flexkv.prefetch import PrefetchOptions

handle = manager.start_prefetch(
    np.asarray(full_token_ids, dtype=np.int64),
    PrefetchOptions(policy="timeout", timeout_budget_s=0.020,
                    chunk_max_blocks=32, max_inflight_chunks=2),
    namespace=["tenant", "model-version"],
)

# Non-consuming observations. Neither poll nor wait emits scheduler demand.
snapshot = manager.poll_prefetch([handle])[handle]
manager.notify_prefetch_demand([handle])  # best_effort seal; timeout checks its deadline
snapshot = manager.wait_prefetch(handle, timeout_s=5)
assert snapshot.terminal
# Obtain a held GET/match while this lease is valid before releasing it.
manager.release_prefetch(handle)
```

Other entry points: `prefetch_capabilities()`,
`progress_prefetch(handles, demand_handles=())`,
`stop_prefetch(handle, reason="request_abort")`.
`wait_prefetch()` timing out leaves the session active; explicitly stop/release to
abort. Direct `KVTaskEngine.start_prefetch()` additionally accepts `dp_client_id`.

Positions are absolute token offsets. `candidate_start_token` controls timeout
budget length; callers still provide the **full token chain**, not a sliced suffix.
Snapshots expose `planned_end_token`, `reusable_prefix_end_token`, `l3_loaded_spans`,
`submitted_chunks`, `sealed_submit_seq`, `inflight_chunks`, `inflight_bytes`, and
`lease_valid`. Planned hits are never reported as loaded tokens.

Handles carry a runtime epoch and monotonically increasing session ID. Active
records cannot expire. Terminal leases expire after 60 seconds by default; a
bounded lightweight tombstone then returns an empty `expired` result. Once that
bounded tombstone is evicted, old/unknown handles fail explicitly. Reset changes
the epoch. Release is idempotent. After releasing a lease the snapshot does not
promise continued residency; take a foreground held GET first.

Pin accounting covers entire locked nodes and ancestors, including a concurrently
published suffix beyond this session's boundary. Exact per-block compressed-group
bytes are used. Admission also accounts for staging that will become pinned. If a
concurrent larger node cannot fit the pin budget, new data can remain cached but
the session reports only its previously protected prefix.

## Configuration and SGLang

Default is disabled. Add to the existing FlexKV JSON configuration:

```json
{
  "enable_chunked_prefetch": true,
  "prefetch_options": {
    "policy": "best_effort",
    "chunk_max_blocks": 128,
    "max_inflight_chunks": 2,
    "timeout_base_s": 2.0,
    "timeout_per_ki_token_s": 0.1,
    "timeout_max_s": 30.0
  },
  "prefetch_max_sessions": 128,
  "prefetch_max_reserved_bytes": 536870912,
  "prefetch_max_pinned_bytes": 2147483648,
  "prefetch_result_ttl_s": 60
}
```

This is an additive fragment; retain the existing CPU capacity and Mooncake
connection configuration and set SSD capacity to zero. If loading config entirely
from environment, use `FLEXKV_ENABLE_CHUNKED_PREFETCH=1` and
`FLEXKV_PREFETCH_OPTIONS='{"policy":"timeout","timeout_budget_s":0.02}'`.
The four global limits also support `FLEXKV_PREFETCH_MAX_SESSIONS`,
`FLEXKV_PREFETCH_MAX_RESERVED_BYTES`, `FLEXKV_PREFETCH_MAX_PINNED_BYTES`, and
`FLEXKV_PREFETCH_RESULT_TTL_S`. A JSON config supplied through `FLEXKV_CONFIG_PATH`
takes precedence over these environment-backed UserConfig values.

Timeout budget is `min(max_s, base_s + per_ki_s * candidate_tokens / 1024)`;
`timeout_budget_s` overrides the formula. Configuration policy wins over SGLang's
`--hicache-storage-prefetch-policy` when both are supplied.

For queued PP=1 prefetch, `policy: "dynamic_etc"` enables RECS on the sync
leader and keeps this timeout as a hard safety deadline. The scheduler may call
`configure_recs_prefetch(prefill_throughput_tps=...)` and then
`update_recs_signals(gpu_queue_wait_s=..., h2d_bw_bps=..., pd_inflight_bytes=..., pd_bw_bps=...)`.
The prefill model also accepts `(linear, attention)` cost coefficients or a
callable `estimate_prefill_s(total_tokens, cached_tokens)` in seconds. Without
signals, RECS uses a linear prior of 80k tokens/s, a 4 GB/s storage prior, and no
H2D or P→D penalty. The scheduler can pass the backlog, bandwidth and
`pd_stall_s` of P→D transfers sharing the L3 network device. Both full and
partial reads pay the observed stall cost. The request's scheduler arrival
starts its TTFT budget. If the query covers a capacity-limited prefix, the
advisor includes prefill of the remaining input in its fetch estimate.
Unresolved metadata does not advertise an L3 target.

`enable_partial_fetch` permits proactive selection of a reusable prefix when
fetching it and recomputing the suffix is preferable to a full fetch or full
recompute. `slo_target_s` optionally constrains that choice; zero disables the
SLO constraint. The coordinator applies the chosen boundary via `cap_target`,
respecting block or SWA checkpoint alignment and already submitted work.
Set `FLEXKV_RECS_TRACE_FILE` to a writable JSONL path to asynchronously record
changes in RECS decisions and runtime signals on the sync leader.

`observed_l3_prefix_end(rid)` returns the replicated predicted absolute prefix
end while RECS waits, or the committed L3 prefix after fallback. It is a reporting
hint, not a cache lease or a substitute for foreground lookup. Fallback stops
new chunks and publishes the existing contiguous prefix without waiting for the
remaining DMA to drain. Detached buffers are retained until completion and then
discarded. `get_recs_metrics()` reports worker-native versus owner-visible read
bandwidth, reserved bytes, tail risk, and committed versus discarded reservation
bytes. Owner-visible bandwidth includes transfer queueing and completion delivery.

For experiments only, `FLEXKV_TEST_SIM_L3_BW_GBPS` paces completion visibility
at decimal GB/s. `FLEXKV_TEST_L3_STALL_PROB` and `FLEXKV_TEST_L3_STALL_MS`
delay the first chunk of selected sessions; selection is deterministic for a
fixed coordinator epoch and session ID. Neither hook slows or cancels actual DMA.

The SGLang changes are proposed in
[review PR XingLiu1/sglang#6](https://github.com/XingLiu1/sglang/pull/6),
head `c6b51c1b5c`, targeting `agent/flexkv-dsv4-main`. That branch is the source
of the upstream [FlexKV adaptation PR #31781](https://github.com/sgl-project/sglang/pull/31781).
The prefetch changes require review and are not yet incorporated into that
adaptation branch. Use the review PR head with this FlexKV version for testing.

The companion `flexkv/integration/sglang/sglang_chunked_prefetch.patch` is an
incremental patch against the adaptation branch at `5166ce06aa`. From that checkout, run
`git apply --check /path/to/sglang_chunked_prefetch.patch` followed by
`git apply /path/to/sglang_chunked_prefetch.patch`. Do not apply it again on the
review PR head, or directly on SGLang main. The separate upstream PR #38451 is
superseded by the branch-targeted review PR.

The adapter starts prefetch on queue entry without a foreground remote lookup,
emits demand at scheduler candidacy, propagates abort, and passes actual
L3-loaded spans to existing hit accounting. These hooks are independent of
`hicache_storage_backend`; no HiCache backend needs to be configured.
Chunked-mode foreground LOOKUP searches CPU only after prefetch stop-and-drain.

The first SGLang adapter version skips this optional prefetch for `extra_key` or
`cache_salt` requests because the existing foreground adapter has no consistent
namespace propagation. The direct FlexKV API supports namespaces. Dense MP mode
is the initial end-to-end acceptance target; layerwise mode shares the unchanged
H2D path but requires separate GPU acceptance.

## Chunk sizing and memory limits

`chunk_max_blocks` is the only chunk-size control. The former
`chunk_target_bytes` option was removed before release: remove it from older
experimental JSON files. The planner still computes actual Full KV and SWA/state
bytes and shrinks chunks to fit resource limits and checkpoint boundaries.
Removing the old 32 MiB target can increase actual chunk sizes; retune and rerun
latency/stop-tail measurements rather than carrying old performance results over.

The two byte limits are advanced per-instance safeguards, not duplicate size
controls or copied HiCache parameters. `prefetch_max_reserved_bytes` bounds
uncommitted staging across all sessions, including queued and out-of-order work.
`prefetch_max_pinned_bytes` bounds protected CPU prefixes and reserves room for all
staging to become pinned. Completed results may remain pinned after staging is
released, until foreground GET acquires its own reference or the result lease
expires. These are accounting limits within the existing CPU pool, not two extra
allocations. Pin accounting is conservative across overlapping session leases.

## Monitoring status

Existing Python/C++ exporters use `FLEXKV_ENABLE_METRICS=1`, with
`FLEXKV_PY_METRICS_PORT=8080` and `FLEXKV_CPP_METRICS_PORT=8081`. Both bind to
localhost in their own network namespace; scrape with a colocated agent.
SGLang request/queue/latency metrics require its own `--enable-metrics` flag.

The coordinator logs one `[FlexKV-Prefetch]` terminal record with policy, reason,
submitted/sealed counts, delivered L3 tokens, elapsed/drain milliseconds and error.
Enable INFO for the standard Python logger `flexkv.prefetch.coordinator` in the
application logging configuration. `FLEXKV_LOG_LEVEL` alone configures a different
logger. Per-session snapshots expose inflight counts/bytes and lease validity.

This PR does not add dedicated prefetch Prometheus series. Chunk completions are
routed to the coordinator before legacy transfer accounting, so existing transfer
or joint-prefetch counters must not be interpreted as complete chunked-prefetch
coverage. Metadata hits, CPU publication, H2D completion and model consumption are
distinct. Follow-up instrumentation should add terminal outcome/token counters,
elapsed/drain histograms, reserved/pinned/limit and inflight/state gauges, capacity
source counts and runtime health. Use bounded labels only; keep session/request
IDs and exception text in logs. See the [review document](chunked_prefetch_design_review.md#s9)
for monitoring boundaries and acceptance requirements.

## Failure and lifecycle contract

- Start/admission failure is synchronized across ranks and falls back to normal
  compute. Capability mismatch fails initialization explicitly.
- Progress/IPC uncertainty raises consistently across ranks. It must not be treated
  as successful prefetch, and no inflight slot is recycled on uncertainty.
- Cancel seals and detaches request-facing tracking, retaining the coordinator
  resource ledger until drain. A running legacy task similarly retains callbacks.
- Reset seals admission. If work is inflight, reset raises a draining/retry error;
  the caller retries after drain. The cache is cleared only at the drained boundary.
- Shutdown stops admission and waits for graphs (30-second control drain guard).
  Failure/timeout leaves registered buffers owned, rather than freeing them under
  a worker. Existing lower-level shutdown behavior is unchanged after successful drain.
- `[FlexKV-Prefetch]` terminal logs include epoch/session/policy/reason, submitted
  chunks, loaded tokens, elapsed time, and seal-to-terminal drain time. Snapshot
  fields provide per-session in-flight observability; a Prometheus exporter is
  not added in this first version.

## Validation

Run deterministic state-machine and native integration tests:

```bash
# Lightweight control tests also work without a GPU or native extension.
PYTHONPATH=.:tests:tests/prefetch python -m pytest --confcutdir=tests/prefetch tests/prefetch -q
# Native tests require a matching/importable flexkv.c_ext and runtime libraries.
# A skip means native coverage was NOT exercised.
```

Coverage includes three policies, deadline crossing during reserve, stop before
metadata resolves, missing/short/failed bitmaps, out-of-order terminal events,
resource caps, namespace chains, local-prefix/concurrent insertion, result expiry,
reset/abort, actual CPU slot bytes, actual interprocess graph/result pipes, control
thread drain without request polling, real ZMQ RPC concurrent with pending legacy
waits, DP ownership checks, and follower result consistency. SGLang contract tests
execute actual wrapper/scheduler method bodies with their GPU dependencies omitted;
they do not boot a serving process.

An opt-in real test is available in `tests/prefetch/test_gpu_mooncake.py`. Set
`FLEXKV_TEST_REAL_MOONCAKE=1` and `FLEXKV_MOONCAKE_STORE_CONFIG_PATH` only against
a dedicated test store. It uses real CUDA IPC, the existing worker, and Mooncake;
one fault-injection case force-removes a key in its own unique namespace after
metadata matching. The September 6 dense-path snapshot passed all 25 H20 cases, including window 1/2/4,
byte limits, every returned GPU element, unchanged suffix, inflight stop/drain,
missing remote data, concurrent GET, and allocator/pin cleanup. That snapshot
passed two consecutive complete GPU runs and 367 related regression cases.
SGLang Qwen3-0.6B TP1 passed all three policies (including queued best_effort);
TP2 passed full and timeout-partial restores against data written with the same
TP size. All compared generated token IDs matched cold-compute references.
These runs used Python debug modules with an optimized CUDA extension, not a
Cython release build; they do not establish a performance improvement or soak
qualification.

Before enabling in production, run a dedicated GPU + Mooncake environment with
both matching repository versions:

1. Seed a unique namespace via PUT and wait for full graph completion. Evict only
   that test engine's CPU cache; prove CPU miss + Mooncake hit before prefetch.
2. Exercise all policies at window 1/2/4, chunk sizes 8/32/128 blocks and several
   prompt lengths. For partial policies trigger demand/deadline while a chunk is
   inflight. Require a partial case and `submitted_after_seal == 0`.
3. Follow terminal result with held GET → H2D and compare every loaded KV element
   against seeded data; recompute the remaining tail and compare deterministic
   generated output with a no-prefetch baseline.
4. Repeat abort/reset, shared-prefix concurrency, Mooncake partial-read failures,
   and worker failure. Verify allocator/lock baselines after drain and no early
   terminal at any rank (TP/DP and layerwise each need acceptance).
5. Measure physical REMOTE2H/H2D, IPC submit latency, drain tail, GPU overlap,
   forward stretch, TTFT and throughput against disabled/whole-graph baselines.
   Repeat fixed workloads; report tier-hit proof and topology with results.

CPU tests alone do not establish GPU or transport correctness. The H20 runs above
provide that evidence for the stated configurations; performance and soak
acceptance remain separate.

## SWA checkpoint publication

With `PrefetchOptions.swa_aware=True`, metadata lookup checks Full and SWA keys.
The planner retains all complete checkpoint offsets and clamps the planned end to
the last one. A chunk ending at a checkpoint adds the existing SWA peer op to its
Full graph. Both completion payloads flow into the existing deferred publication
contract. An intermediate Full-only chunk may be cached without advancing the
reusable result. `l3_loaded_spans` is clipped to the last resident checkpoint.

Full and SWA have separate pins and accounting. Abort drains and may retain valid
cache entries; reset/shutdown discard unpublished staging. A failed or absent SWA
result cannot advance the usable checkpoint, even if every Full block succeeded.

The SGLang hybrid wrapper checks admission before allocating restore slots, keeps
an explicit request restore lease until normal cache insertion, and passes the
full hash-chain input and candidate offset to prefetch. Completed GPU-cache
entries and SWA eviction remain owned by the inner UnifiedRadixCache.

## September 7 validation update

The final Python sources passed 445 related regressions (9 Python-radix SWA
cases skipped), 29 SGLang contract/admission tests, all 25 real GPU/Mooncake
prefetch cases, and one existing FULL + SWA byte-exact GPU roundtrip.
GLM-5.2-FP8 and DeepSeek-V4-Flash-FP8 each passed 210 formal requests on H20
TP8: three policies, six C1 requests, and 32 requests at each of C8/C32 per
policy. Every complete 64-token output matched its measured zero-hit reference.
V4 exercised full and partial FULL + SWA/state checkpoints; both models exercised
immediate demand and queued remote loads. These were shared-prefix, single-round
bounded checks, not equal-cache-state performance comparisons or soak acceptance.

An early V4 16K formatting divergence also reproduced with native GPU prefix
reuse and FlexKV disabled; native and FlexKV output IDs were identical. The formal
corpus fixes only the initial output format, then measures a fresh cold reference
and retains the full output-ID comparison. GLM runs preceded the final capacity
classification, error-detail logging and API annotation changes; exact source
differences are retained in the run evidence. GPU teardown emitted a PyTorch CUDA
IPC warning; after process exit each GPU used 4 MiB at 0% utilization, and after
stopping the dedicated keeper/container all eight GPUs used 0 MiB with no GPU processes.

### RECS observability

SGLang exports `sglang:recs_*` through its scheduler `/metrics` endpoint. The
FlexKV owner records session outcomes on transitions and includes them in the
existing immutable queued snapshot; its existing metrics delta replicates the
snapshot to scheduler ranks. `full_fetch_sessions`, `partial_fetch_sessions`,
`fallback_sessions`, and `deadline_sessions` count sessions, not advisor polls.
A tightened cap adds only the incremental saved tokens. A deadline is not also
counted as a RECS fallback. A session can be counted as partial and later as
fallback if both transitions occurred.

Scheduler reporting samples snapshots periodically and updates prebound
Prometheus children there. Transfer bytes are classified as committed or wasted;
P-to-D gauges and reroutes come from the transfer-pressure snapshot. Cumulative
counter deltas are reset-aware. Scheduler IO yield is accumulated as plain
scalars and flushed with the periodic report. With metrics disabled, yield
accounting is skipped; none of the RECS advisor, coordinator tick or transfer
enqueue paths invokes a Prometheus client. Session transition accounting and the
reroute scalar still perform small amounts of CPU work; this is not a claim of
literally zero instruction overhead. Target-device performance and real P/D
metrics must be validated separately.

The scheduler series are `sglang:recs_l3_scheduler_visible_bw_bytes_per_s`,
`sglang:recs_l3_native_bw_bytes_per_s`, `sglang:recs_l3_reserved_bytes`,
`sglang:recs_l3_tail_excess_seconds`, `sglang:recs_l3_stall_ewma`,
`sglang:recs_l3_stalled_chunks`, `sglang:recs_l3_query_p90_seconds`,
`sglang:recs_l3_transfer_bytes_total` (`outcome=committed|wasted`),
`sglang:recs_prefetch_decisions_total` (`action=full_fetch|partial_fetch|seal_fallback|deadline`),
`sglang:recs_partial_fetch_saved_tokens_total`,
`sglang:recs_prefill_estimated_tok_per_s`,
`sglang:recs_prefill_attention_quad_ms_per_32k`, `sglang:recs_pd_inflight_bytes`,
`sglang:recs_pd_ewma_bw_bytes_per_s`, `sglang:recs_pd_stalled_shards`,
`sglang:recs_pd_max_shard_stall_seconds`, and `sglang:recs_pd_shard_reroutes_total`.
An active cap/fallback/deadline sample is visible on the next reporting interval;
labels identify scheduler instances and must not be summed across ranks without
considering replicated prefetch state.
