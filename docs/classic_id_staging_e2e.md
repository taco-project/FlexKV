# Classic and layerwise shared-op registration: single-P validation

Removing both registrations prevents migration of the shared operation pool from
pausing the transfer workers in this experiment. Updating only the classic worker
still leaves layerwise H2D exposed. Registered CPU KV pages remain a separate
source of queue pauses.

## Configuration and controls

Measured on 2026-09-20, with 8 MI308X GPUs, amdgpu 6.14.14, PyTorch
2.11.0+rocm7.14.0 / HIP 7.14.60850, HY4 FP8, TP8/CP8 interleave, CTA H2D/D2H,
layerwise H2D enabled, and `HSA_USERPTR_FOR_PAGED_MEM=0`.
The image's FlexKV startup check marks this driver unsupported; results describe
this diagnostic environment, not an upgraded production stack.

CPU KV used 64 GiB of ordinary shared memory; the shared op pool was 304 MiB.
`FLEXKV_CUDAHOST_CHUNK_SIZE_GB=1` aligned CPU KV chunks to 1,046,163,456 bytes.
The model image and native extension were fixed across all four runs. Source was
`85b8b2e`, including the earlier layerwise fix and NumPy staging optimization.
The [machine-readable measurements](validation/classic_id_staging_20260920.json)
include image/module hashes, registration counts, per-trial timings, migration
return codes, KFD events by worker role, and verification results.

| Arm | Classic shared-op registration | Layerwise shared-op registration |
| --- | --- | --- |
| A0 / A1 | Enabled | Enabled |
| B0 | Disabled; per-op pinned ID staging | Enabled |
| C0 | Disabled; per-op pinned ID staging | Disabled |

Run order was **A0, C0, B0, A1**. One pair of Cython-compiled modules provided
process-start experimental switches for these behaviors and startup address
metadata. These switches and instrumentation are not production changes. A is a
restored-registration control, not the untouched original image. Both workers'
op mappings were verified to refer to the same shared-memory inode.

Each trial flushed GPU cache, then concurrently submitted one known 8K L2 prefix
and an independent cold 8K request. We measured HTTP completion and separately
waited for the cold request's asynchronous `store complete success` log. Each
restore was checked for actual `load success`. Single-P fake bootstrap generated
one output token; a diagnostic SGLang change retained radix prefixes in this mode.

For injection, `move_pages(MPOL_MF_MOVE_ALL)` targeted the last unused op-pool
page, or the last unused CPU-KV-pool page, alternating NUMA nodes 0/1 for six
seconds. The requested interval after each syscall was 20 ms or 1 ms, with three
trials per target/interval. A1 repeated only controls and the dense op injection.
PID ownership, process identity, VMA and page-query status were checked. The op
page was faulted in without changing its value in all arms. No global compaction,
VM setting or hugepage-pool changes were made.

## Dense op-page migration: 1 ms interval

| Arm | Restore HTTP, s | Cold request to cache-ready, s | Max H2D worker, ms | KFD evictions: classic / layerwise |
| --- | ---: | ---: | ---: | ---: |
| A0: registrations retained | 6.216–7.923 | 6.239–7.944 | 5942.5 | 32 / 128 |
| B0: classic staging only | 6.243–7.926 | 6.264–7.947 | 5944.6 | 0 / 32 |
| C0: both fixes | 0.674–2.015 | 2.036–2.366 | 30.9 | 0 / 0 |
| A1: registrations restored | 6.255–7.935 | 6.275–7.956 | 5963.8 | 24 / 40 |

All six C0 op-injection windows, including the 20 ms interval, had zero KFD
evictions. In the dense windows approximately 5,400 page migrations per trial
actually succeeded. Thus the absence of stalls was not a failed injection.
Restoring registration reproduced the seconds-scale stalls.

KFD events are reported per GPU, not per independent incident. Restore events
marked `R` are retries, not completed restoration. Worker timing includes waiting
and synchronization; it is not DMA-only duration. In A/B dense trials D2H itself
was often only a few milliseconds because H2D delayed the request until injection
ended. Cache-ready latency captures that delay.

At the 20 ms interval, maximum classic D2H worker time was **59.0 ms in A0,
4.1 ms in B0, and 3.3 ms in C0**. Classic staging helps its own worker, while
layerwise removal is needed to address the remaining H2D exposure.

## Remaining exposure and performance limits

Dense migration attempts on a registered CPU KV page still caused 6–8 second
request/cache-ready latencies in every variant. For C0, restore HTTP was
6.238–7.907 seconds, cold request to cache-ready was 6.259–8.099 seconds, and
maximum H2D worker time was 5.936 seconds. This positive control demonstrates the
remaining registered-memory exposure.

Later no-injection control pairs reached cache-ready in 2.171–2.173 seconds in
A0 and 2.025–2.045 seconds in C0. These few pairs are not a throughput benchmark
or evidence that the small-block staging overhead is zero. The dedicated
[staging microbenchmark](classic_id_staging.md#reducing-shared-slot-preparation-overhead)
measured residual median overhead of 3.14 us H2D and 5.47 us D2H for TP8 CTA,
one block; those results remain applicable to that workload.

The first C0 restore, before any artificial injection, still had a **3.549-second
H2D interval with KFD events**. Its triggering page and caller were not traced.
We retain this observation instead of discarding it as warmup: natural stalls
and their frequency are not resolved by this experiment.

## Verification and acceptance boundary

- 106/106 generation requests returned HTTP 200; final health checks passed.
  All 51 restore requests had actual H2D load success, and all cold stores completed.
- Restored first-token text matched the corresponding cold seed in 51/51 checks.
  This limited 8K-input case does not resolve earlier 16K output/logprob
  discrepancies documented in the staging microbenchmark report.
- The compiled instrumented modules passed the existing 16 classic GPU
  correctness/device-selection/shutdown checks before this model run. The earlier
  layerwise change also has CTA/CE multigroup payload tests.
- All four accepted runs had exclusive GPU ownership. An earlier attempt on a
  different host was aborted when foreign GPU work appeared and excluded entirely.
  Task containers were stopped afterward; final GPU utilization was zero.
- No 240-second timeout or spontaneous SGLang exit was reproduced. This does not
  establish the unique cause of the original incident or production readiness.
  Full P/D, long outputs, natural soak, CUDA, compression-specific paths and the
  original 1.2-TiB CPU KV / 5.57-GiB op-pool capacity remain unvalidated here.

Rebuild and deploy **both** `worker` and `layerwise` modules to obtain the combined
behavior. Replacing only the classic worker extension leaves the B0 exposure.
Full request/server/KFD logs and the ownership-guarded runner are retained in the
`classic-staging-e2e/` experiment workspace; the compact measurements ship here
so the conclusions and their limits can be reviewed with the code.
