# Remove the unused layerwise SharedOpPool GPU registration

`LayerwiseTransferWorker.launch_transfer()` creates pinned block-ID tensors from
`WorkerLayerwiseTransferOp` arrays. Its native calls receive those tensors, not
views into `SharedOpPool`. Registering the shared op pool in this worker is
unnecessary. On ROCm, an invalidation of that registration can pause the worker's
GPU queues even though its H2D work never reads the invalidated buffer.

The change removes this registration from the layerwise constructor. KV pool
registration, per-operation pinned IDs, callbacks, eventfds and completion fences
remain in place. Classic transfer workers still register their shared op pool.

## MI308 validation, 2026-09-20

Environment: 8 MI308 GPUs, amdgpu 6.14.14, Linux 5.4.119; frozen FlexKV
`1.2.0+git8341035` image with native transfer library retained. Single P, TP8/CP8,
64 GiB ordinary CPU cache, FP8 main KV plus indexer group, HSA_USERPTR=0,
approximately 1-GiB registration chunks. SSD and remote cache were disabled.
Python worker modules had diagnostic registration logging and an ABA switch.

The candidate constructor completed 70/70 HTTP requests: 4K/16K/32K prompts,
repeated host restores, and four concurrent distinct/shared-prefix requests.
There were 45 successful H2D operations and seven successful D2H operations in
that baseline. Requests generated one token using a fake decode bootstrap; 58
responses were whitespace. This is cache-path validation, not generation-quality
or production soak acceptance.

For the ABA test, migration attempts targeted one page in the same 304-MiB
shared op-buffer mapping, approximately every millisecond for ten seconds per
trial. The process, model, request prefix and allocation stayed the same.

| Layerwise op registration | H2D worker times, seconds | Request times, seconds |
| --- | --- | --- |
| Registered, first arm | 3.8012 / 9.9182 / 9.9339 | 3.9188 / 10.0472 / 10.2386 |
| Unregistered | 0.0183 / 0.0188 / 0.0183 | 0.3232 / 0.3219 / 0.3241 |
| Registered again | 9.9301 / 0.3659 / 9.9381 | 10.1447 / 0.4964 / 10.2394 |

KFD eviction events for the H2D worker were observed in both registered arms and
none in the unregistered arm. Evictions continued for the classic worker sharing
the buffer in the unregistered arm. The actual HIP unregister returned success.
Some registered requests escaped between pauses; registration does not imply
that every overlapping request must take the full injection duration.

The migration syscall returned a positive unmigrated-page count and did not
update the initialized per-page status. These are invalidation attempts, not
proof of successful physical-page migration. KFD events establish queue eviction;
a bounded kernel trace also captured the injected range and migration call path.
The kernel trace overflowed under injection and is not used for event totals.

The patch was compiled with the release Cython directives. The real GPU test
`tests/test_layerwise_worker_block_id_staging.py` passed for CTA and CE using
that compiled module and the original compiled worker base. It verifies exact
restored bytes for two groups, four layers and three different source/destination
pairs, with poisoned shared-op IDs. The fixture lends local GPU tensors instead
of testing IPC transport. An initial single-group fixture encountered an existing
constructor argument mismatch in the frozen native interface; that path is not
counted as validated here.

## Limits

This removes one verified avoidable stall trigger. It does not eliminate USERPTR
invalidation of the actual KV pools or classic D2H workers, prove the cause of a
previous natural 240-second timeout, or validate CUDA, SSD, SWA, full-capacity
traffic and long-duration production behavior. It does not alter timeout or
request-recovery semantics.

## Combined classic and layerwise follow-up

The [combined single-P comparison](classic_id_staging_e2e.md) now includes classic
per-operation pinned ID staging and its NumPy copy optimization in the same
change. Apply both worker modules: leaving either shared-op registration in place
exposes that worker to migration-induced queue pauses. CPU KV registration
remains exposed, and full P/D and natural long-soak acceptance remain open.
