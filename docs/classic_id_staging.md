# Classic ROCm worker ID staging

Classic GPU/CPU workers previously registered the whole shared operation pool,
although a transfer only reads two short block-ID lists. Page invalidation in an
unused part of that registered pool can evict the worker's GPU queues.

On ROCm, `GPUCPUTransferWorker` and `tpGPUCPUTransferWorker` now leave this pool
unregistered. For each operation they copy source and destination IDs into one
owned pinned allocation, then pass its row views to the existing native path.
The live ID payload is `16 * valid_block_num` bytes (4 KiB for 256 blocks), plus
allocator overhead. The shared operation pool still exists in host memory.
CUDA keeps its existing registration path.

This prototype allocates per operation through PyTorch's pinned allocator; it
does not introduce a fixed reusable slab or overwrite a previous operation's
storage. Both views retain the allocation until the synchronous native transfer
returns. TP transfer waits for all worker futures. Transfer synchronization and
KV lifetime rules are unchanged. CPU KV registration and other worker types are
unchanged.

Use `HSA_USERPTR_FOR_PAGED_MEM=0` before initializing the ROCm runtime when
validating the intended runtime-pinned allocation path. This patch does not
change that process environment or eliminate other registered host allocations.

## Validation on 2026-09-20

MI308X, driver 6.14.14, PyTorch 2.11.0+rocm7.14.0, HIP 7.14.60850, HSA0.
Both baseline and candidate `worker.py` were Cython compiled with the repository's
release directives. Native `c_ext` was held fixed from the experiment image.

- 12 GPU correctness cases: single GPU, TP1 and TP2; CTA and CE; both CPU layouts.
  Permuted block IDs, shared/direct ID combinations, changing lengths, empty
  transfers, independent snapshots, round-trip payload and untouched-block checks.
- Four existing device-selection/shutdown tests also passed: 16 tests total.
- Normal-load ABBA: single GPU and TP8, 78 layers, 64 tokens/block, 656 bytes/token,
  1/8/64/256 blocks, both directions and both backends. Each process used eight
  warmups and forty measured operations. The shared op pool was 5.57 GiB.
- TP8 CTA single-block H2D/D2H had approximately 10/9 microseconds of extra worker
  latency (5.3%/14.5%). For 64/256 blocks, CTA changes were within +1.2%.
  This is worker-call timing including ID preparation, not service throughput or
  DMA-only time. Some CE results had process-to-process variability.
- Injecting page migration attempts into an unused page of a 304 MiB shared
  operation pool produced 52.7–54.7 ms transfer maxima and KFD eviction events in
  all eight baseline cases. All eight candidate cases passed payload checks,
  stayed below 0.7 ms, and had no observed KFD eviction/restore events.
  Baseline migration attempts did not report successful page movement; failed
  invalidation/revalidation is part of the observed trigger.

An additional ABBA with alternating NUMA nodes kept the candidate below 0.25 ms
while successfully moving the page between both nodes approximately 3,600 times
per case. Baseline maxima were 45–63 ms with queue eviction events.

A P-only HY4 FP8 TP8/CP8 integration run completed 38 requests, including seven
classic D2H stores and 25 layerwise H2D restores. Output consistency is a separate
open issue: initial candidate cold/restore first-token comparison matched 29/31;
a baseline control also showed mismatches (28/31). With matching logprob settings,
both baseline and candidate matched their own cold runs on 28/31 restores. Their
first-token texts matched each other on 34/38 requests; strict logprob consistency
also failed. These tiny P-only runs are not quality acceptance or evidence that
staging introduces the discrepancy. The cause remains unresolved.

The experiment removes one demonstrated trigger. It does not establish the root
cause of the original natural 240-second timeout or production PD stability.
Compression-specific paths and CUDA device execution were not validated here.
Detailed measurements and run scripts are retained in the adjacent experiment
workspace `classic-staging/`.
