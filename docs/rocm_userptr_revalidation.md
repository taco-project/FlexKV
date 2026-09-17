# ROCm USERPTR invalidation and long KV transfer waits

## What was observed

On 8 MI308 GPUs, TP8/CP8, a 128 GiB ordinary shared-memory CPU KV pool,
and the classic SM copy kernel, the 102400-token / 92.5% CPU-hit workload
produced 7 D2H calls above one second out of 49 calls. The longest was
21.987 seconds. There was no flush, reset, storage tier, or layer split.

Each slow D2H sync overlapped a KFD `USERPTR` queue eviction (trigger 1).
The sync returned within milliseconds of queue restoration. GPU event
envelopes for the longest wait were approximately 2.3–3.6 ms.
An isolated kernel trace also captured `khugepaged` attempting page migration
during compaction and entering `amdgpu_amdkfd_evict_userptr`.

The installed amdgpu 6.16.13 driver pauses the process's queues before
invalidating a USERPTR mapping. Its restore worker revalidates the invalid
buffer object and resumes queues only after the mappings are valid.
With whole-pool registration, a single-page invalidation can require
rebuilding a 128 GiB object. A page migration **attempt** can cause this
invalidation even when the page ultimately does not move.

This establishes the cause of this reproduced class of waits. It does not
identify every long transfer on every ROCm version, nor establish a firmware
defect. Keeping completion synchronization is necessary for correct KV reuse.

## Registration policy

ROCm now defaults to approximately 1 GiB per explicit host registration.
Chunk sizes respect `lcm(CPU block stride, 4096)` and each block stays inside
one registration. The automatic limit fits at least one alignment quantum.
Existing per-chunk device address tables handle non-linear HIP mappings.
Unregistration uses the actual registered geometry.

`FLEXKV_CUDAHOST_CHUNK_SIZE_GB` still overrides the policy. Explicit `0` selects
whole-pool registration. CUDA's default remains `0`. This bounds the work per
invalidated object; it does not prevent all page invalidation or guarantee
zero stalls under arbitrary host-memory pressure.

## Runtime defaults and regression checks

Both H2D and D2H default to the classic CTA kernel on ROCm and CUDA.
`FLEXKV_USE_CE_TRANSFER_H2D=1` and `FLEXKV_USE_CE_TRANSFER_D2H=1` opt into
CE independently. Existing explicit settings continue to override defaults.
Restart workers after changing registration or transfer settings.

```bash
PYTHONPATH=. pytest -q tests/test_host_registration_policy.py tests/test_transfer_backend_config.py
# Requires a ROCm GPU environment:
PYTHONPATH=. pytest -q tests/test_rocm_backend.py
```

The configuration tests import the real configuration in fresh processes
with simulated ROCm/non-ROCm markers and independent direction overrides.
They do not establish GPU correctness by themselves. The ROCm backend tests
exercise actual kernel transfers, mapped host addresses, and chunk boundaries.

The current master-based change passed 60 configuration, registration-policy,
related configuration/wiring, and backend-capability checks in a ROCm runtime
container with no GPU devices exposed. Capability imports reused the existing
native extension; no new GPU or full-model execution is claimed for this run.

## Prior integration validation

The MI308 measurements below were collected on FlexKV
`5f66041d1ba365b05da3c82572ea97d3f1bc2fd4` plus the identical host-registration
fix, with SGLang `65c7d84d795de90b5b1bc8760050e9357366a08f`.
That integration contains the layer-split work in
[PR #19](https://github.com/taco-project/FlexKV-internal/pull/19).
These are prior hardware results, not a full-model rerun of the current
`master`-based change. The general registration and default-selection fixes
do not depend on the layer-split implementation.

A controlled 128 GiB shared-pool FlexKV test used both transfer workers,
8 GPU owners, main KV and Index-K, without a model, storage tier, or flush.
Three single-page migration attempts produced D2H times of
8.172 / 7.083 / 7.021 s with whole-pool registration and
0.182 / 0.153 / 0.188 s with bounded registration. Both arms generated
USERPTR invalidations and passed boundary-page checks.
A separate nine-round run checked every transferred byte in both groups
and all layers, including H2D on all eight GPUs, and passed.
Existing PyTorch IPC refcount warnings at shutdown were retained; all child
exit codes were zero.

The same integration passed 18 policy/backend tests and 18 layer-split
roundtrip tests across CP2/CP4/CP8, SM/CE and plain/hostfunc/polling completion
paths. The latter checked non-monotonic pages across registration boundaries
and exactly one completion notification per rank/layer. Layer-split tests
remain part of the separate integration, not this standalone change.

## Standalone HIP reproduction

This variant requires no Python, PyTorch, FlexKV, model, CP, or layer split.
It registers the same 128 GiB ordinary memfd pool but copies only 8 MiB on
one visible GPU. All copied uint32 values are verified.

```bash
hipcc -O2 -std=c++17 --offload-arch=gfx942 tests/repro_rocm_userptr_pause.cpp -o userptr_pause
ROCR_VISIBLE_DEVICES=0 ./userptr_pause 128 0 3
ROCR_VISIBLE_DEVICES=0 ./userptr_pause 128 1024 3
```

Whole-pool registration: normal D2H 0.182 ms, then 7.252 / 6.538 / 5.501 s
under the three single-page invalidation attempts. With 128 registrations of
1 GiB: normal 0.188 ms, then 47.683 / 36.328 / 41.564 ms. All content checks
passed; both programs exited zero. The page migration attempts themselves
returned one unmoved page in both arms.

## Full workload regression and accuracy boundary

Without HIP preload/events or temporary worker probes, the same 102400-token,
92.5% CPU-hit, C1–4 workload completed 124/124 requests. D2H: 0/49 above one
second, maximum 147.7 ms. H2D: 0/115 above one second, maximum 478.1 ms.
The baseline had 1/49 long D2H (23.207 s); its diagnostic repeat had 7/49
(21.987 s maximum). Normal median wave latency changed by approximately
+0.22% to +0.29% relative to the uninstrumented baseline.

The one-token synthetic workload had two output changes between `.` and
`.\n` out of 124 identical request bodies. These remain distinct from the
transfer result; do not call full numerical determinism or production
accuracy accepted based on the performance run. An additional transfer test
checked every byte of all transferred pages across 9 D2H/H2D rounds and
three page invalidations on all 8 GPUs; all passed.

A sequential actual-prompt diagnostic reused 102336 prefix tokens, rather
than the performance workload's 94720. For the first differing input, all
792 per-rank/per-layer main-KV and Index-K SHA256 values matched before
eviction, after CPU restore, and after subsequent GPU reuse. The output
token also matched. Top-16 logprobs were not bitwise identical, including
CPU restore vs subsequent GPU reuse on identical physical prefix pages
(maximum common-token logprob difference 0.3896). This diagnostic failed its
strict logprob assertion; the second input's CPU test was not reached.
The second input's earlier cold/GPU-only comparison also changed the
punctuation token despite identical prefix hashes. The responsible compute
operation has not been isolated. These results establish the checked prefix
contents, not full numerical determinism or the cause of the original C3
output changes. GPU readbacks serialize work, so diagnostic timings are
excluded from performance results.
