# Cache tier performance controls

These opt-in controls bound remote read pressure and reduce SGLang control-message
overhead. Defaults retain serial Store reads, unrestricted data sessions within
the existing session/byte limits, and the legacy control framing.

| Environment variable | Default | Contract |
| --- | --- | --- |
| `FLEXKV_MOONCAKE_GET_CONCURRENCY` | `1` | 1–8 SDK Get calls per data client; query-only clients remain serial. |
| `FLEXKV_MOONCAKE_GET_MAX_INFLIGHT_BYTES` | `536870912` | Aggregate padded Get byte budget per client, required positive for parallel reads. |
| `FLEXKV_PREFETCH_DATA_CONCURRENCY` | `0` | Maximum sessions performing data I/O; 0 uses the existing unrestricted policy. Metadata admission and retained result leases still count against `max_sessions`. |
| `FLEXKV_CONTROL_INLINE_BYTES` | `0` | 0, 256, 512, 1024, or 4096; enable the same value on every rank. Enabled only for PP=1. |

Each Get object's budget cost is `ceil(size / 4096) * 4096 + 8192`. Configured
concurrency is an upper bound: large objects reduce actual concurrency so that
each call fits an equal share of the aggregate budget. Small batches spread
objects across the available workers. As any read finishes, another batch can
start without waiting for its slow peers. Each call also respects internal's
existing **padded-byte** `max_get_batch_bytes` limit; this differs from public
FlexKV's raw-byte limit. Serial behavior is unchanged. A single oversized
object fails before SDK submission. Results preserve input order; short reads,
failed reads, and result-count mismatches do not become successful cache hits.
All accepted calls drain before an error escapes. Worker shutdown drains Get
calls before unregistering destination memory regions.

A session waiting for a peer's byte credits remains pending, including initial
CPU-prefix pinning and cancellation drain. A prefix whose retained leases
cannot fit even after all in-flight I/O drains remains a permanent capacity
miss. Data-session
slots remain occupied until all submitted graphs drain, including cancelled
sessions; finishing I/O does not drop the CPU result/pin lease.

Inline framing combines length and a small serialized object in one fixed-size
message. Larger objects use the fixed header followed by their payload. A leader
serializes once for its fan-out. Legacy and inline framing must not be mixed
within a rank group.

## Validation

```sh
pytest tests/test_mooncake_bounded_get.py tests/test_mooncake_parallel_get.py tests/prefetch/test_coordinator.py
torchrun --standalone --nproc-per-node=4 tests/run_control_framing_distributed.py
```

The SDK tests use controlled thread functions. The distributed test uses real
four-rank CPU Gloo and checks legacy, 256-byte, and 1024-byte framing, including
large payloads and garbage collection while sends are pending. These checks do
not establish live RDMA, GPU/model correctness, or production acceptance.

The associated r17 experiment combined these changes with SGLang restored-tail
admission and deployment tuning. For 35 concurrent requests, 102400 input tokens,
97280 cached tokens, 5120 new input tokens, and one output token, the aggregate
new-input throughput losses against FlexKV-disabled pure L1 were 0.755% for L2
and 2.784% for L3. They are combined-experiment measurements, not the isolated
effect of this change or a rerun of this branch head. Output-token comparison
remains unresolved (118 mismatches in 531 pairs), so model-output correctness
and production acceptance remain open.
