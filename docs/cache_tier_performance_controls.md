# Cache tier performance controls

[中文文档](cache_tier_performance_controls_zh.md) · [中文图解](cache_restore_optimizations_zh.md)

These opt-in controls bound remote read pressure and reduce SGLang control-message
overhead. Defaults retain serial Store reads, unrestricted data sessions within
the existing session/byte limits, and the legacy control framing.

| Environment variable | Default | Contract |
| --- | --- | --- |
| `FLEXKV_MOONCAKE_GET_CONCURRENCY` | `1` | 1–8 SDK Get calls per data client; query-only clients remain serial. |
| `FLEXKV_MOONCAKE_GET_MAX_INFLIGHT_BYTES` | `536870912` | Aggregate padded Get byte budget per client, required positive for parallel reads. |
| `FLEXKV_PREFETCH_DATA_CONCURRENCY` | `0` | Maximum sessions performing data I/O; 0 uses the existing unrestricted policy. Metadata admission and retained result leases still count against `max_sessions`. |
| `FLEXKV_CONTROL_INLINE_BYTES` | `0` | 0, 256, 512, 1024, or 4096; enable the same value on every rank. Enabled only for PP=1. |

## Remote reads: overlap within a byte budget

```mermaid
flowchart LR
    subgraph Before[Serial SDK batches]
        direction TB
        A1[Get batch 1] --> A2[Get batch 2] --> A3[Get batch 3]
    end
    subgraph After[Bounded rolling concurrency]
        direction TB
        W[Check padded-byte budget] --> B1[Get batch 1]
        W --> B2[Get batch 2]
        W --> B3[Get batch 3]
        B1 --> J[Completed call frees capacity]
        B2 --> J
        B3 --> J
        J --> N[Admit next pending call]
    end
    Before ~~~ After
```

Three batches illustrate overlap; they are not a measured timeline or the
configured concurrency. Parallel reads can overlap SDK wait time while keeping
in-flight padded bytes bounded. Data still moves from Store to CPU host cache,
then from CPU to GPU. This does not introduce a Store-to-GPU direct path.

With parallel reads enabled, each Get object's budget cost is `ceil(size / 4096) * 4096 + 8192`.
The configured concurrency is an upper bound. Actual concurrency is reduced when
necessary so that the largest object fits its share of the aggregate budget.
For example, eight 64 MiB objects under a 512 MiB budget use at most seven readers
because padding prevents eight from fitting. Objects exceeding the aggregate
budget are rejected before any read is submitted.

Each task stays within the aggregate budget divided by actual concurrency.
Small reads are distributed across workers by object count; SDK batches also
respect `max_get_batch_bytes`, which retains its independent raw-byte limit.
Completed tasks admit new work without waiting for slower peers, and results
are collected in input order. Concurrency and byte bounds cover all outer
callers sharing a client, whose `batch_get` calls remain serialized.
Serial reads retain the existing raw-byte batching behavior. A single oversized
object fails before SDK submission. Results preserve input order; short reads,
failed reads, and result-count mismatches do not become successful cache hits.
All accepted calls drain before an error escapes. Worker shutdown drains Get
calls before unregistering destination memory regions.

A session waiting for a peer's byte credits remains pending. Initial CPU prefix
pinning also waits when only outstanding I/O makes the pin budget insufficient;
a prefix that cannot fit alongside retained result leases stops immediately.
Chunk reservations take the permanent-capacity fallback when no outstanding
I/O holds credits. Data-session
slots remain occupied until all submitted graphs drain, including cancelled
sessions; finishing I/O does not drop the CPU result/pin lease.

The SDK budget is per data client. Coordinator `max_reserved_bytes`,
`max_sessions` and data-session slots are separate limits. Waiting for a peer's
temporary reservation should not be classified as a permanent capacity miss.

## Control messages and send-buffer lifetime

```mermaid
flowchart LR
    subgraph Legacy[Legacy short message]
        L[Send length] --> P[Send payload]
    end
    subgraph Inline[Inline short message]
        I[Send one fixed frame: length plus payload]
    end
    Legacy ~~~ Inline
```

Inline framing combines length and a small serialized object in one fixed-size
message. Larger objects use the fixed header followed by their payload. A leader
serializes once for its fan-out. Legacy and inline framing must not be mixed
within a rank group.

Inlining reduces send invocations for fitting objects; fixed-frame padding can
increase wire bytes.

```mermaid
flowchart LR
    Q[Pending send FIFO] -->|Above watermark| W[Wait for oldest Work]
    W --> R[Release completed buffers]
```

FIFO reaping applies to both framing modes. It bounds
retained sends using normal `Work.wait()` and propagates errors, avoiding short
timeout probes that can abort the shared Gloo transport.

## Validation

```sh
pytest tests/test_mooncake_bounded_io.py tests/test_mooncake_parallel_get.py tests/prefetch/test_coordinator.py tests/prefetch/test_prefix_admission.py
torchrun --standalone --nproc-per-node=4 tests/run_control_framing_distributed.py
```

The SDK tests use controlled thread functions. The distributed test uses real
four-rank CPU Gloo and checks legacy, 256-byte, and 1024-byte framing, including
large payloads and garbage collection while sends are pending. These checks do
not establish live RDMA, GPU/model correctness, or production acceptance.

Model-level validation and measurements must record the exact source heads,
workload, hardware, and matched native GPU-cache baseline. Data-path completion
and throughput do not establish model-output correctness.

## Admitted layerwise restore batches

```mermaid
flowchart LR
    subgraph Before[Before: launch per request]
        direction TB
        A[Request A] --> LA[Launch A] --> CA[Layer counter A]
        B[Request B] --> LB[Launch B] --> CB[Layer counter B]
    end
    subgraph After[After: launch the admitted set]
        direction TB
        PA[Prepare A] --> M[One merged launch]
        PB[Prepare B] --> M
        M --> C[One batch completion<br/>per layer]
    end
    Before ~~~ After
```

Lookup, destination mappings and per-request preflight still run for each
request. The merged part is the final launch and layer completion accounting.
Forward remains gated by each layer's completion; it does not consume a prefix
just because it was admitted.
The completion accounting is per consumer: each rank still has its own layer
wait/notification, now covering one merged task instead of separate requests.

Serving integrations can prepare each admitted request with
`start_load_kv_layerwise(..., defer_launch=True)` and call
`flush_layerwise_loads(request_keys)` once, before preparing the forward batch.
Immediate launch remains the default. The request keys must preserve the
integration's complete request identity, including retry/attempt information.

All ranks must agree on successful destination allocation with
`sync_load_ready(local_ready)` before entering a restore collective. A failed
vote requires successful peers to release their allocations and cancel their
held lookups. Integrations without this API retain their existing behavior.

Preparation retains the destination mappings and producer counter without
submitting DMA. Flush validates the same admitted members on every rank and
merges their transfers into one operation, with one completion signal per
layer. Cancel unlaunched members with `release_pending(request_key)`. An
unacknowledged launch retains ownership and rejects reset, because accepted
DMA may still be active.

The companion SGLang integration enables this protocol with
`FLEXKV_BATCH_LAYERWISE_RESTORE=1`; it defaults to off and falls back to
immediate launch when the connector lacks the batching API.

```sh
pytest tests/test_sglang_layerwise_batch.py tests/test_sglang_comm_async_reap.py
torchrun --standalone --nproc-per-node=4 tests/run_gloo_async_reap_distributed.py
```

## CE copies with chunked host registration

### Keep DMA inside registered ranges

```mermaid
flowchart LR
    subgraph Before[Before]
        direction TB
        O[DMA spans registrations] --> E[CUDA can reject it]
    end
    subgraph After[After]
        direction TB
        N[Split at actual boundaries] --> A[DMA inside range A]
        A --> B[DMA inside range B]
        B --> C[Same destination bytes]
    end
    Before ~~~ After
```

`FLEXKV_CUDAHOST_CHUNK_SIZE_GB` divides host registration into separate CUDA
allocations. CUDA can reject a DMA spanning those registrations, even when their
virtual addresses are adjacent. The CE path records the exact registration
base, size, and chunk size, then splits linear or pitched copies at those
boundaries. Pitched rows that cross a boundary are split within the row;
consecutive rows within one registration retain a single 2D copy.
Slices are submitted in order on the original stream.

This is the correctness prerequisite for chunked-registration CE copies; it is
not an independent throughput claim.

### Remove eligible H2D staging and transpose

```mermaid
flowchart LR
    subgraph Before[Before: staging and transpose]
        direction TB
        H1[CPU BlockFirst<br/>source] -->|H2D| T[GPU staging]
        T -->|D2D transpose| G1[GPU layer KV]
    end
    subgraph After[After: direct 2D H2D]
        direction TB
        H2[CPU rows<br/>for requested layer] -->|Pitched H2D| G2[GPU layer KV]
    end
    Before ~~~ After
```

Partial BlockFirst H2D transfers with a bounded number of contiguous runs use
direct pitched copies when 2D CE copies are enabled. This avoids a device staging
buffer and a D2D transpose. Full-block, D2H, and highly fragmented cases keep
their existing path selection.

The source pitch advances between CPU blocks; the copy width covers the
requested layer chunk. `FLEXKV_CE_PATH_OPT=1` and
`FLEXKV_ENABLE_CE_MEMCPY2D=1` are defaults, but CE H2D/D2H themselves remain
off by default. This route reduces staging/transpose work on eligible copies;
it does not reduce the logical KV payload.

Rebuild the native extension when updating this path. An older extension
rejects the chunked CE configuration before host registration. Unregister uses
the original chunk size even if the environment changes after registration.

A rejected CE copy drains previously submitted DMA before raising, including
work on peer ranks and earlier per-group streams in the transfer process's
device contexts. If CUDA cannot establish stream quiescence, the
transfer process terminates rather than reporting a recoverable failure that
would let the caller recycle blocks still in use.

```mermaid
flowchart TB
    E[Copy submission fails after accepted work] --> D[Drain worker device contexts]
    D -->|Quiescent| R[Report failure and allow ownership cleanup]
    D -->|Not established| X[Terminate transfer worker]
    U[Launch acknowledgement unknown] --> H[Retain mappings and reject reset]
```

Allocation failure before launch is different: the all-rank readiness vote
cancels the held lookup and frees only newly allocated peer slots. An unknown
launch acknowledgement retains ownership. These are completion and lifetime
protections, not automatic request recovery or steady-state speedups.

```sh
pytest tests/test_host_registration_metadata.py tests/test_host_registration_plan.py
pytest tests/test_ce_chunked_registration_cuda.py
```

The planner properties and mocked registration lifecycle run on CPU. The last
test requires CUDA and checks bytes in both directions, including pitched rows
that cross registrations and per-layer completion. These checks do not replace
model-level output validation.


## Scheduler-side prefetch cost estimation

`flexkv.prefetch.recs.RECSPrefetchAdvisor` is a scheduler-side decision API.
Build candidates in scheduler order with the ready local prefix, remaining
remote tokens and bytes, and the request's available SWA checkpoints. Pass
the queued GPU work and the competing P/D transfer load via
`update_runtime_signals`. `evaluate_batch` returns wait or recompute decisions
with a deadline and an optional page-aligned partial-fetch limit. The caller
owns the admission decision and the lifecycle of submitted reads.

`RobustStorageBandwidthTracker.record_chunk` uses scheduler-visible elapsed
time and bytes committed to the cache. Native bandwidth, read failures and
clean misses can be recorded separately. The tracker exposes the estimated
bandwidth and decaying stall risk as `StorageRuntimeMetrics`.

Serving integrations can adopt the advisor independently. Existing
`wait_complete`, `timeout`, and `best_effort` policies keep their existing calls.
