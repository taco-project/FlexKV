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

## Reducing shared-slot preparation overhead

The shared-slot path now caches a CPU NumPy view of the operation pool and uses
`np.copyto` into each operation's independent pinned Tensor. `unbind(0)` returns
the ID views. This avoids source Tensor slicing and two PyTorch copy dispatches;
storage ownership and native synchronization remain unchanged. Direct-ID inputs
retain the previous path. No reusable staging slab is introduced.

A same-host three-version comparison on 2026-09-20 included both the registered
baseline and the first staging implementation. With CPU 0–15 / NUMA node 0 bound,
30 warmups and 400 samples per configuration, two processes per version:

| TP8 CTA, one block | Registered | Previous staging | NumPy staging |
|---|---:|---:|---:|
| H2D median | 171.98 us | 182.00 us | 175.12 us |
| D2H median | 56.79 us | 68.05 us | 62.26 us |

The added worker-call cost decreased from 10.02 to 3.14 us for H2D and from 11.26
to 5.47 us for D2H. Relative to registered baseline, residual median regressions
are 1.83% and 9.63%; this is not a zero-overhead path. P95 also improved compared
to previous staging. The wider unbound single/TP8, CTA/CE matrix and a focused
repeat are retained in the adjacent `classic-staging-opt/` experiment directory.

The compiled candidate passed the same 16 tests. Alternating NUMA migration of
an unused op-pool page kept all candidate cases below 0.28 ms without observed
KFD eviction/restore, versus 41.8–42.8 ms with eviction for registered baseline.
Existing full-model output-consistency and production-validation limits remain.

The optimized module also completed a 38-request P-only integration run with
seven D2H stores and 25 layerwise H2D restores. Cold/restore first-token comparison
matched 29/31, so the previously observed output-consistency issue remains open.

## Combined single-P page-migration validation

The later [single-P comparison](classic_id_staging_e2e.md) tested classic staging
and layerwise removal separately and together with the same compiled modules.
All 106 requests completed. Combined removal eliminated KFD evictions during
shared-op page migration; classic-only deployment retained the layerwise stall.
CPU KV page migration and an untraced natural first-restore tail still caused
seconds-scale delays. The new 8K/one-token checks do not supersede the output or
small-block performance limits above.
